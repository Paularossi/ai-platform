"""Exercise actual Streamlit/Arrow rendering without model calls or database writes."""
import copy
from datetime import datetime
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
from streamlit.testing.v1 import AppTest

from app.table_frames import search_frame, score_frame
from core.llm.search import search_summary
from core.protocols.agent_zero_loop import run_agent_zero_experiment

ROOT = Path(__file__).resolve().parents[1]


class StreamlitRenderingTests(unittest.TestCase):
    def test_arrow_search_counts_mix_known_unknown_and_disabled(self):
        rows = search_summary(["known", "unknown", "google"], {
            "known": {"search_calls": 0, "output": [{"type": "web_search_call", "action": {
                "type": "open_page", "url": "https://example.org"}}]},
            "google": {"query_count": 2}})
        rows += search_summary(["disabled"], {}, enabled=False)
        table = pa.Table.from_pandas(search_frame(rows))
        self.assertEqual(table.column("Count").to_pylist(), ["0", "Not reported", "2", "Disabled"])
        self.assertEqual(table.column("Page opens").to_pylist()[0], "1")

    def test_arrow_partial_scores_remain_numeric_and_missing(self):
        frame = score_frame({"A": {"quality": 0.8}, "B": {"consensus": 0.6}}, {"A": 0.8})
        table = pa.Table.from_pandas(frame)
        self.assertEqual(table.column("quality").to_pylist(), [0.8, None])
        self.assertEqual(table.column("ECU earned").to_pylist(), [0.8, None])
        pa.Table.from_pandas(score_frame({}, {}))

    def make_result(self):
        cfg = {"task": {"description": "Rendering regression"},
               "web_search_enabled": True, "agent_zero": {"max_rounds": 1}}
        result = run_agent_zero_experiment(cfg, dry_run=True)
        r = result["rounds"][0]
        names = list(r["contributions"])
        r["web_search_enabled"] = True
        r["web_search"] = {names[0]: {"search_calls": 0, "output": []}}
        r["dimension_scores"][names[0]].pop(next(iter(r["dimension_scores"][names[0]])))
        r["ecu_earned_this_round"].pop(names[0])
        return cfg, result

    def test_completed_debate_renders_and_rerenders_with_partial_data(self):
        cfg, result = self.make_result()
        app = AppTest.from_file(str(ROOT / "app/pages/5_Run.py"), default_timeout=30)
        app.session_state["experiment_config"] = cfg
        app.session_state["az_result"] = result
        with self.assertNoLogs("streamlit.dataframe_util", level="INFO"):
            app.run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            app.run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertGreaterEqual(len(app.dataframe), 3)

    def test_live_callbacks_render_without_external_calls(self):
        cfg, result = self.make_result()
        app = AppTest.from_file(str(ROOT / "app/pages/5_Run.py"), default_timeout=30)
        app.session_state["experiment_config"] = cfg
        app.run()
        def fake_run(config, **kwargs):
            kwargs["on_init"](result["agent_zero_design"])
            kwargs["on_round"](result["rounds"][0])
            return copy.deepcopy(result)
        with patch("core.protocols.agent_zero_loop.run_agent_zero_experiment", side_effect=fake_run), \
             patch("core.db.ensure_schema"), patch("core.db.begin_experiment", return_value=1), \
             patch("core.db.save_experiment"), self.assertNoLogs("streamlit.dataframe_util", level="INFO"):
            app.button[0].click().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertEqual(app.session_state["az_result"]["ended_reason"], result["ended_reason"])

    def test_setup_and_main_navigation_render(self):
        for path in ("app/pages/1_Welcome.py", "app/Main.py"):
            with self.subTest(path=path):
                app = AppTest.from_file(str(ROOT / path), default_timeout=30).run()
                self.assertEqual(len(app.exception), 0, str(app.exception))

    def test_temperature_tracks_moderator_model_and_effort(self):
        app = AppTest.from_file(str(ROOT / "app/pages/1_Welcome.py"), default_timeout=30).run()
        app.selectbox(key="widget_provider").select("OpenAI").run()
        app.selectbox(key="widget_model").select("gpt-6.1-terra").run()
        for level in ("none", "medium", "none"):
            app.selectbox(key="az_effort_gpt-6.1-terra").select(level).run()
            self.assertFalse(app.exception)
            self.assertEqual(any(s.label == "Temperature" for s in app.slider), level == "none")
        app.selectbox(key="widget_model").select("gpt-6.2-sol").run()
        self.assertFalse(app.exception)
        self.assertFalse(any(s.label == "Temperature" for s in app.slider))

    def test_history_opens_saved_brief_without_database_access(self):
        entry = {"id": 1, "created_at": datetime(2026, 12, 2), "topic": "Saved test",
                 "az_model": "test-model", "num_rounds": 2, "ended_reason": "agent_zero_ended"}
        with patch("core.db.ensure_schema"), patch("core.db.list_debates", return_value=[entry]), \
             patch("core.db.get_debate_brief", return_value="Saved synthesis"), \
             patch("core.db.get_debate_calls", return_value=[]):
            app = AppTest.from_file(str(ROOT / "app/pages/6_History.py"), default_timeout=30).run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            app.button[0].click().run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            self.assertTrue(any("Saved synthesis" in x.value for x in app.markdown))
