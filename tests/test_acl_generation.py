"""Offline integration tests for ACL scheduling, compact logs and retries."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from core.llm.providers import LLMProvider
from experiments.acl.runner.acl_batch import load_config, run_batch, schedule


class Synthetic(LLMProvider):
    provider = "OpenAI"

    def __init__(self):
        super().__init__()
        self.n = 0
        self.fail = None
        self.inputs = []

    def _request(self, model, system_prompt, user_message, max_tokens, temperature,
                 schema, json_mode, effort=None):
        self.n += 1
        if self.fail == self.n:
            raise RuntimeError("Synthetic interruption")
        data = json.loads(user_message)
        self.inputs.append(data)
        if schema:
            text = json.dumps({"reviews": [dict(target=t, justification="Some reason",
                scores=dict.fromkeys(data["criteria"], 0.5)) for t in data["targets"]]})
        elif "feedback" in data:
            text = "Example brief"
        else:
            text = f"Action: pilot\nOpening reason {self.n}."
        self._parameters({"reasoning_effort": effort, "response_format": schema})
        self._response(None, text, "stop", {"prompt_tokens": 5, "completion_tokens": 4,
                                            "total_tokens": 9})
        return text


class BatchTests(unittest.TestCase):
    def test_streamlit_cli_share_mode_results(self):
        from streamlit.testing.v1 import AppTest
        from experiments.acl.runner import acl_batch
        with (patch.object(acl_batch, "STUDY_DIR", self.folder),
              patch.dict("os.environ", OPENAI_API_KEY="synthetic"),
              patch("experiments.acl.runner.protocol.get_provider", return_value=self.client)):
            app = AppTest.from_file(str(acl_batch.ROOT / "app/Main.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            app.number_input[0].set_value(1).run()
            app.button(key="acl_start").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(self.result()["status"], "complete", self.result()["failures"])
            self.assertEqual(app.selectbox(key="acl_result").value, "pilot-B01-M1-E0.json")
            companion = acl_batch.runs_dir("pilot") / "pilot-B01-M1-E0-measurement.json"
            companion.write_text('{"status":"running","source_hash":"test"}', encoding="utf-8")
            run_batch("pilot", assignment="M1", condition="E0", live=True, client=self.client)
            self.assertEqual(self.client.n, 11)
            companion.unlink()
            run_batch("production", assignment="M1", condition="E0", limit=1, live=True,
                      client=self.client)
            self.assertEqual(self.client.n, 22)
            self.assertEqual(sorted(p.name for p in self.folder.glob("*/runs/**/*.json")),
                             ["pilot-B01-M1-E0.json", "production-B01-M1-E0.json"])
            self.assertTrue((self.folder / "production/runs/B01/production-B01-M1-E0.json").exists())
            app.radio(key="acl_rounds").set_value(2).run()
            self.assertIn("production-B01-M1-E0.json", app.selectbox(key="acl_result").options)
            app.button(key="acl_start").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox(key="acl_result").value, "pilot-B01-M1-E0-R2.json")
            self.assertEqual(self.client.n, 28)
            with (patch.dict("os.environ", ANTHROPIC_API_KEY="test", GOOGLE_API_KEY="test", GEMINI_API_KEY="test"),
                  patch("experiments.acl.runner.measure_batch.run") as score):
                app.radio(key="acl_rounds").set_value("both").run()
                app.button(key="acl_start").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(score.call_count, 2)
                self.assertEqual(self.client.n, 28)
                app.checkbox(key="acl_reverse").check().run()
                self.assertFalse(app.exception)
                app.button(key="acl_start").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(score.call_count, 4)
                self.assertEqual(self.client.n, 28)
                self.assertEqual(app.selectbox(key="acl_result").value, "pilot-B01-M2-E0-R2.json")

    def test_paired_revision_and_resume(self):
        self.batch(live=True, condition="E0", rounds=2)
        self.assertEqual(self.client.n, 0)
        self.batch(live=True, condition="E0")
        original = next(self.folder.glob("*.json"))
        raw = original.read_bytes()
        self.client.fail = 14
        with self.assertRaises(RuntimeError):
            self.batch(live=True, condition="E0", rounds=2)
        self.batch(live=True, condition="E0", rounds=2, retry=True)
        self.assertEqual(self.client.n, 18)
        self.assertEqual(original.read_bytes(), raw)
        revised = json.loads(next(self.folder.glob("*-R2.json")).read_bytes())
        self.assertEqual(len(revised["transcript"]["revisions"]), 5)
        self.assertEqual(self.client.inputs[-1]["statements"], revised["transcript"]["revisions"])
        self.assertEqual(self.client.inputs[-1]["feedback"], self.client.inputs[10]["feedback"])
        for data in self.client.inputs[11:-1]:
            self.assertEqual(data, self.client.inputs[11])
            self.assertNotIn("scores", json.dumps(data))
            self.assertNotIn("Example brief", json.dumps(data))

    def test_parallel_panel_resume(self):
        from threading import Barrier
        gate = Barrier(2, timeout=5)
        roles = [r["name"] for r in load_config()["roles"]]
        class Panel(Synthetic):
            broken = True
            def _request(self, *args, **kwargs):
                if Panel.broken and args[1].startswith(tuple(roles[:2])):
                    gate.wait()
                    if args[1].startswith(roles[0]):
                        raise RuntimeError("interrupted")
                return super()._request(*args, **kwargs)
        def launch(retry):
            run_batch("pilot", assignment="M1", condition="E0", output=self.folder,
                      rounds=2, fresh=True, live=True, panel_workers=2, retry=retry)
        with (patch.dict("os.environ", OPENAI_API_KEY="test"),
              patch("experiments.acl.runner.protocol.get_provider", return_value=Panel()),
              redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                launch(False)
            self.assertEqual(list(self.result()["transcript"]["statements"]), roles[1:2])
            Panel.broken = False
            launch(True)
            out = self.result()
            self.assertEqual(len(out["calls"]), 17)
            self.assertEqual(list(out["transcript"]["statements"]), roles)
            self.assertEqual(list(out["transcript"]["revisions"]), roles)
            self.assertEqual([r["reviewer"] for r in out["transcript"]["reviews"]], [k for k in roles for _ in range(4)])

    def test_fresh_revision(self):
        self.batch(live=True, condition="E0", rounds=2, fresh=True)
        self.assertEqual(self.client.n, 16)
        self.assertIsNone(self.result()["setup"]["paired_with"])
        with self.assertRaisesRegex(ValueError, "Standalone"):
            self.batch(rounds="both", condition="E0")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.client = Synthetic()

    def batch(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            run_batch("pilot", assignment="M1", limit=1, output=self.folder,
                      client=self.client, **kwargs)

    def result(self):
        paths = list(self.folder.rglob("*.json"))
        self.assertEqual(len(paths), 1)
        return json.loads(paths[0].read_text(encoding="utf-8"))

    def test_schedule(self):
        cfg = load_config()
        rows = list(schedule(cfg, "production"))
        self.assertEqual(rows, list(schedule(cfg, "production")))
        self.assertEqual(len(set(r[0] for r in rows)), 180)
        for i in range(0, 180, 18):
            self.assertEqual(len({r[1:] for r in rows[i:i+18]}), 18)
        self.batch()
        self.assertFalse(list(self.folder.iterdir()))
        self.assertEqual(self.client.n, 0)

    def test_compact_and_skip(self):
        self.batch(live=True, condition="E2")
        first = self.result()
        self.assertEqual(len(first["transcript"]["reviews"]), 20)
        self.assertEqual(first["usage"]["total_tokens"], 99)
        self.assertEqual(len(first["calls"]), 11)
        self.assertEqual(first["calls"][5]["phase"], "peer_review")
        self.assertEqual(first["calls"][-1]["phase"], "brief")
        self.assertEqual(json.dumps(first).count("Opening reason 1."), 1)
        self.assertNotIn("response_format", json.dumps(first))
        self.batch(live=True, condition="E2")
        self.assertEqual(self.result(), first)
        self.assertEqual(self.client.n, 11)

    def test_failure_resume(self):
        self.client.fail = 8
        with self.assertRaises(RuntimeError):
            self.batch(live=True, condition="E0")
        before = self.result()
        self.assertEqual(before["status"], "failed")
        self.assertEqual(len(before["transcript"]["reviews"]), 8)
        with self.assertRaises(ValueError):
            self.batch(live=True, condition="E0")
        self.batch(live=True, condition="E0", retry=True)
        after = self.result()
        self.assertEqual(after["status"], "complete")
        self.assertEqual(before["transcript"]["statements"], after["transcript"]["statements"])
        self.assertEqual(len(after["calls"]), 12)
        self.assertEqual(len(after["failures"]), 1)
        self.assertEqual(self.client.n, 12)
