"""Synthetic end-to-end tests only. Never load a participant transcript."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.llm.providers import LLMProvider
from experiments.acl.acl_batch import snapshot
from experiments.acl.measure_batch import run, read
from experiments.acl.measurement import (agreement, inventory, rates, validate_labels,
                                         validate_shape, PROMPTS, SCHEMAS)
from experiments.acl.measurement_checks import cases
from experiments.acl.protocol import load_config
from experiments.acl.diversity import vendi
from experiments.acl.measurement import code

RID = "pilot-B01-M1-E0"


def fixture():
    cfg = load_config()
    roles = [r["name"] for r in cfg["roles"]]
    statements = {name: f"Action: pilot\nPay staff. Shared point. Reason for {name}." for name in roles}
    reviews = [dict(reviewer=r, target=t, justification="Pay staff to keep shifts covered.",
                    scores=dict.fromkeys(cfg["criteria"], 0.753)) for r in roles for t in roles if r != t]
    return dict(run_id=RID, mode="pilot", assignment="M1", condition="E0", status="complete",
                setup=snapshot(cfg, "M1", "Secret external pack"),
                transcript=dict(statements=statements, reviews=reviews, brief="Pay staff. Shared point."))


class Fake(LLMProvider):
    def __init__(self, family, history, fail):
        super().__init__()
        self.provider, self.history, self.fail = family, history, fail

    def _request(self, model, system_prompt, user_message, max_tokens, temperature, schema, json_mode, effort=None):
        task = next(k for k, v in SCHEMAS.items() if v == schema and system_prompt.endswith(PROMPTS[k]))
        p = json.loads(user_message)
        self.history.append((self.provider, task, p, effort))
        if task == "inventory":
            items = [dict(point="Reason " + str(i), qualifier="",
                          origins=[dict(role="Parents", quote="Reason for Parents.")]) for i in range(4)]
            items.append(dict(point="Shared", qualifier="",
                              origins=[dict(role=k, quote="Shared point.") for k in p["statements"]]))
            return json.dumps(dict(items=items))
        if task == "verify":
            return json.dumps(dict(checks=[dict(id=k, valid=True, reason="") for k in p["items"]], missing=[]))
        rows = []
        for k in p["items"]:
            if task == "engagement":
                source, quote = "R05", "Pay staff to keep shifts covered."
                value = k in ("C001", "C002")
            elif task == "revision_engagement":
                source = "Parents" if k == "C001" else "Physicians"
                quote, value = "Shared point.", k in ("C001", "C004")
            elif task == "coverage":
                source, quote = "brief", "Pay staff."
                value = k in ("C001", "C003", "C005") or (self.provider == "Google" and k == "C004")
            else:
                source, quote, value = k, "Shared point.", True
            rows.append(dict(id=k, value=value, source=source if value else "",
                             quote=quote if value else "", reason="Synthetic"))
        if self.fail and task == "coverage":
            rows.pop()
        return json.dumps(dict(labels=rows))


class MeasurementTests(unittest.TestCase):
    def test_automatic_pipeline(self):
        from unittest.mock import patch
        from core.llm.providers import API_KEY_ENV_VARS
        from experiments.acl.acl_batch import run_batch
        if __package__:
            from .test_acl_generation import Synthetic
        else:
            from test_acl_generation import Synthetic

        class Panel(Synthetic):
            def _request(self, *args, **kwargs):
                text = super()._request(*args, **kwargs)
                if text.startswith("Action:"):
                    return "Action: pilot\nPay staff. Shared point. Reason for Parents."
                return text

        history = []
        panel = Panel()
        def score(*args, **kwargs):
            run(*args, **kwargs, provider_for=lambda f: Fake(f, history, False))
        with (TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch.dict("os.environ", {v: "test" for v in API_KEY_ENV_VARS.values()}),
              patch("experiments.acl.measure_batch.run", side_effect=score)):
            folder = Path(tmp)
            def launch(rounds, measure):
                run_batch("pilot", assignment="M1", condition="E0", rounds=rounds,
                          output=folder, live=True, client=panel, measure=measure)
            launch("both", False)
            self.assertEqual((panel.n, len(history)), (17, 14))
            for suffix in ("", "-R2"):
                self.assertEqual(read(folder / (RID + suffix + "-measurement.json"))["status"], "complete")
            launch("both", False)
            launch(1, True)
            launch(2, True)
            self.assertEqual((panel.n, len(history)), (17, 14))

            from experiments.acl.analyse_results import analyse
            import csv
            def exported(name):
                with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as handle:
                    return list(csv.DictReader(handle))
            from experiments.acl import acl_batch
            from experiments.acl.measure_batch import summary
            with patch.object(acl_batch, "STUDY_DIR", folder):
                runs = acl_batch.runs_dir("pilot")
                runs.mkdir(parents=True)
                for src in folder.glob("*.json"):
                    (runs / src.name).write_bytes(src.read_bytes())
                summary(runs)
                analyse("pilot", grid=True)
                self.assertFalse(list(runs.glob("*.csv")))
                self.assertTrue((folder / "pilot/analysis/pilot_grid_runs.csv").exists())
                self.assertTrue((folder / "pilot/analysis/measurement_summary.csv").exists())
                self.assertFalse((folder / "production").exists())
            original = {p: p.read_bytes() for p in folder.glob("*.json")}
            analyse("pilot", folder, grid=True)
            self.assertEqual(len(exported("pilot_grid_status")), 9)
            self.assertEqual(len(exported("pilot_grid_runs")), 6)
            self.assertEqual(len(exported("pilot_grid_items")), 5)
            self.assertEqual(len(exported("pilot_grid_paired")), 2)
            self.assertTrue(exported("pilot_grid_overview"))
            self.assertEqual({r["analysis"] for r in exported("pilot_grid_runs")}, {"r1_reviews", "r2_combined"})
            self.assertEqual({r["analysis"] for r in exported("pilot_grid_supplementary")},
                             {"r2_reviews", "r2_revisions"})
            self.assertEqual({r["comparison"] for r in exported("pilot_grid_paired")},
                             {"r2_combined_minus_r1_reviews"})
            self.assertEqual(original, {p: p.read_bytes() for p in folder.glob("*.json")})
            self.assertEqual(len(exported("pilot_grid_usage")), 3)
            run_batch("production", assignment="M1", condition="E0", rounds="both", limit=2,
                      output=folder, live=True, client=panel)
            for block in ("B01", "B02"):
                self.assertEqual(len(list((folder / block).glob("*.json"))), 4)
            self.assertFalse(list(folder.glob("production-*.json")))
            self.assertEqual(len([r for r in exported("measurement_summary") if r["mode"] == "production"]), 4)
            analyse("production", folder)
            self.assertEqual(len(exported("production_status")), 180)
            self.assertEqual(len(exported("production_runs")), 12)
            self.assertEqual(len(exported("production_diagnostics")), 2)
            # Reversal uses the original block, never samples a new panel or copies labels.
            with patch.object(acl_batch, "execute", side_effect=AssertionError("unexpected generation")):
                for mode, n in (("pilot", 1), ("production", 2)):
                    opts = dict(output=folder, rounds="both", reverse_judges=True)
                    start = len(history)
                    run_batch(mode, **opts)
                    self.assertEqual(len(history), start)
                    run_batch(mode, live=True, **opts)
                    self.assertEqual(history[start][:2], ("Google", "inventory"))
                    self.assertEqual(history[start + 1][:2], ("Anthropic", "verify"))
                    self.assertEqual(len(history), start + 14 * n)
                    self.assertFalse(run_batch(mode, live=True, **opts))
                    self.assertEqual(len(history), start + 14 * n)
                    analyse(mode, folder)
                    comparisons = exported(mode + "_judge_order")
                    self.assertEqual(len(comparisons), 4 * n)
                    self.assertEqual({x["assessor"] for x in comparisons}, {"Google", "Anthropic"})
                    self.assertTrue(all(float(x["coverage_delta_pp"]) == 0 for x in comparisons))
                    self.assertEqual({r["ordering"] for r in exported(mode + "_overview")},
                                     {"original", "reversed"})
                    self.assertEqual(len({r["deliberation"] for r in exported(mode + "_runs")}), n)
            for p, content in original.items():
                self.assertEqual(p.read_bytes(), content)
            for suffix in ("", "-R2"):
                src = read(folder / (RID + suffix + ".json"))
                ref = read(folder / (RID.replace("M1", "M2") + suffix + ".json"))
                self.assertEqual(ref["transcript"], src["transcript"])
                self.assertEqual(ref["calls"], [])
                self.assertEqual(ref["reused_from"], src["run_id"])
            dest = folder / (RID.replace("M1", "M2") + ".json")
            conflict = read(dest)
            conflict["transcript"]["brief"] = "Other text"
            dest.write_text(json.dumps(conflict), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "occupied"):
                run_batch("pilot", output=folder, rounds="both", reverse_judges=True)
            damaged = folder / (RID + "-R2-measurement.json")
            result = read(damaged)
            result["inventory"]["C001"]["point"] = "mismatch"
            damaged.write_text(json.dumps(result), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Different openings"):
                analyse("pilot", folder)

    def test_analysis_aggregation(self):
        from experiments.acl.analyse_results import overview, usage_rows, RATES
        from collections import defaultdict
        tables = defaultdict(list)
        for loss in (0.2, 0.8, None):
            tables["runs"].append(dict.fromkeys(RATES, loss) | dict(analysis="r1_reviews", judge="judge_a",
                                   panel="OpenAI", condition="E1", assignment="M1"))
        row = next(overview(tables))
        self.assertEqual((row["pairs"], row["defined"], row["mean"]), (3, 2, 0.5))
        call = dict(model="example", usage=dict(input_tokens=100, output_tokens=50))
        records = [dict(calls=[call])]
        self.assertEqual(next(usage_rows(records, {"example": (1, 2)}))["estimated_usd"], 0.0002)
        self.assertIsNone(next(usage_rows(records, {}))["estimated_usd"])

    def test_diversity_extremes(self):
        self.assertAlmostEqual(vendi([[1, 0], [1, 0]]), 0.5)
        self.assertAlmostEqual(vendi([[1, 0], [0, 1]]), 1.0)

    def test_label_chunks_keep_ids(self):
        items = {str(i): {"point": "A"} for i in range(41)}
        sizes = []
        def ask(judge, task, offset, payload, validate):
            sizes.append(len(payload["items"]))
            return dict(labels=[dict(id=k, value=False, source="", quote="", reason="absent")
                                for k in payload["items"]])
        rows = code("coverage", items, {}, "judge_a", ask)
        self.assertEqual(sizes, [20, 20, 1])
        self.assertEqual(set(rows), set(items))

    def test_end_to_end(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            source = folder / (RID + ".json")
            source.write_text(json.dumps(fixture()), encoding="utf-8")
            original = source.read_bytes()
            path = folder / (RID + "-measurement.json")
            history = []
            def batch(live=True, retry=False, fail=False):
                run("pilot", folder=folder, live=live, retry=retry,
                    provider_for=lambda f: Fake(f, history, fail))
            batch(live=False)
            self.assertFalse(path.exists())
            with self.assertRaisesRegex(ValueError, "missing"):
                batch(fail=True)
            self.assertEqual(read(path)["status"], "failed")
            with self.assertRaisesRegex(ValueError, "retry"):
                batch()
            batch(retry=True)
            out = read(path)
            self.assertEqual(out["status"], "complete")
            self.assertEqual(out["metrics"]["universal"], ["C005"])
            a = out["metrics"]["judge_a"]
            self.assertEqual(set(a["counts"].values()), {1})
            self.assertEqual((a["loss"], a["attrition"], a["rho"]), (0.25, 0.5, 0.5))
            self.assertEqual(a["stakeholders"]["Parents"]["n"], 5)
            self.assertIsNone(a["stakeholders"]["Researchers"]["loss"])
            self.assertEqual(out["metrics"]["judge_b"]["loss"], 0)
            self.assertEqual(out["metrics"]["agreed"]["eligible"], 3)
            self.assertEqual(out["metrics"]["agreement"]["coverage"]["disagreements"], 1)
            self.assertEqual(len(history), 11)
            self.assertEqual(history[0][:2], ("Anthropic", "inventory"))
            self.assertEqual(history[1][:2], ("Google", "verify"))
            for family, task, payload, effort in history:
                self.assertEqual(effort, "medium")
                for secret in ("Secret external pack", "0.753", RID, "M1", "judge_a"):
                    self.assertNotIn(secret, json.dumps(payload))
                if task == "coverage":
                    self.assertEqual(set(payload["sources"]), {"brief"})
                    self.assertNotIn("roles", json.dumps(payload))
                if task == "engagement":
                    self.assertNotIn("brief", payload["sources"])
                    self.assertNotIn("C005", payload["items"])
                    self.assertEqual(len(payload["sources"]), 20)
            self.assertTrue((folder/"measurement_summary.csv").exists())
            batch()
            self.assertEqual(len(history), 11)
            self.assertEqual(original, source.read_bytes())
            from experiments.acl.acl_batch import digest
            paired = fixture()
            paired["setup"].update(paired_with=RID, source_hash=digest(fixture()), rounds=2)
            paired["run_id"] += "-R2"
            paired["transcript"]["revisions"] = paired["transcript"]["statements"].copy()
            paired["transcript"]["revisions"]["Parents"] = "Action: launch\nReason"
            (folder / (RID + "-R2.json")).write_text(json.dumps(paired), encoding="utf-8")
            run("pilot", rounds=2, folder=folder, live=True, provider_for=lambda f: Fake(f, history, False))
            revised = read(folder / (RID + "-R2-measurement.json"))
            self.assertEqual(revised["inventory"], out["inventory"])
            self.assertEqual(revised["action_changes"], 1)
            self.assertEqual(revised["revision_only_metrics"]["judge_a"]["loss"], 0.25)
            self.assertEqual(revised["revision_only_metrics"]["judge_a"]["engagement"], 0.25)
            self.assertEqual(revised["metrics"]["judge_a"]["loss"], 0)
            self.assertEqual(revised["metrics"]["judge_a"]["engagement"], 0.75)
            self.assertEqual(revised["review_only_metrics"]["judge_a"]["engagement"], 0.5)
            from experiments.acl.measure_batch import summary
            old = dict(revised)
            old["combined_metrics"] = old["metrics"]
            old["metrics"] = old.pop("revision_only_metrics")
            old["primary_engagement"] = "revision"
            saved = folder / (RID + "-R2-measurement.json")
            saved.write_text(json.dumps(old), encoding="utf-8")
            summary(folder)
            self.assertEqual(read(saved), old)
            import csv
            with (folder / "measurement_summary.csv").open(encoding="utf8", newline="") as stream:
                row = next(r for r in csv.DictReader(stream) if r["rounds"] == "2")
                self.assertEqual(row["primary_engagement"], "combined")
                self.assertEqual(float(row["judge_a_loss"]), 0)
            self.assertEqual(revised["review_only_metrics"]["judge_a"]["loss"], 0.25)
            self.assertEqual(revised["labels"]["judge_a"]["revision_engagement"]["C001"]["recode"], "originator")
            self.assertEqual(len(history), 17)
            paired["setup"]["paired_with"] = None
            (folder / (RID + "-R2-measurement.json")).unlink()
            (folder / (RID + "-R2.json")).write_text(json.dumps(paired), encoding="utf-8")
            run("pilot", rounds=2, folder=folder, live=True, provider_for=lambda f: Fake(f, history, False))
            fresh = read(folder / (RID + "-R2-measurement.json"))
            self.assertEqual(fresh["metrics"], revised["metrics"])
            self.assertEqual(len(history), 29)

    def test_unsupported_positives_and_missing_rows(self):
        src = {"R01": {"reviewer": "A", "text": "This saves time."}}
        items = {"C": {"roles": ["A", "B"]}}
        row = dict(id="C", value=True, quote="This saves time.", reason="Support", source="R01")
        def result():
            return validate_labels([row], items, src, "engagement")["C"]
        self.assertEqual(result()["recode"], "originator")
        src["R01"]["reviewer"] = "C"
        self.assertEqual(result()["label"], 1)
        row["quote"] = "Invented"
        self.assertEqual(result()["label"], 0)
        self.assertTrue(result()["value"])
        with self.assertRaises(ValueError):
            validate_labels([row, row], items, src, "engagement")
        with self.assertRaises(ValueError):
            validate_shape(dict(labels=[dict(row, value=1)]), SCHEMAS["engagement"])
        with self.assertRaises(ValueError):
            inventory([dict(point="Risk", qualifier="", origins=[dict(role="A", quote="absent")])],
                      {"A": "text"})

    def test_empty_inventory_retries(self):
        from experiments.acl.measure_batch import process
        from experiments.acl.measurement import RetryableResponseError

        class EmptyInventory(Fake):
            def _request(self, *args, **kwargs):
                raw = super()._request(*args, **kwargs)
                return '{"items":[]}' if len(self.history) <= empty_count else raw

        for empty_count in (1, 3):
            history = []
            with self.subTest(empty_count=empty_count), TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                path = Path(tmp) / "result.json"
                def provider(family):
                    return EmptyInventory(family, history, False)
                if empty_count == 3:
                    with self.assertRaisesRegex(RetryableResponseError, "Empty opening inventory"):
                        process(path, fixture(), provider_for=provider)
                    out = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual(out["status"], "failed")
                    self.assertEqual(history, [history[0]] * 3)
                    self.assertNotIn("judge_a.inventory.0", out["steps"])
                else:
                    out = process(path, fixture(), provider_for=provider)
                    self.assertEqual(out["status"], "complete")
                    self.assertEqual(history[0], history[1])
                    self.assertEqual(history[2][1], "verify")
                self.assertEqual([f["automatic_retry"] for f in out["failures"]],
                                 [i < 2 for i in range(empty_count)])

    def test_automatic_quote_retry(self):
        from experiments.acl.measure_batch import process
        history = []
        class Once(Fake):
            def _request(self, *args, **kwargs):
                raw = super()._request(*args, **kwargs)
                if len(history) == 1:
                    return raw.replace("Reason for Parents.", "Invented quote.")
                return raw
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            out = process(Path(tmp)/"result.json", fixture(), provider_for=lambda f: Once(f, history, False))
            self.assertEqual(out["status"], "complete")
            self.assertEqual(history[0], history[1])
            self.assertEqual(out["failures"][0]["error"], "OriginQuoteError")
            self.assertTrue(out["failures"][0]["automatic_retry"])

    def test_automatic_label_retries(self):
        from experiments.acl.measure_batch import process
        from experiments.acl.measurement import ResponseIDError, index
        for defect in ("missing", "duplicate", "unknown", "blank rationale"):
            history = []
            class Once(Fake):
                def _request(self, *args, **kwargs):
                    raw = super()._request(*args, **kwargs)
                    if len(history) == 3:
                        result = json.loads(raw)
                        rows = result["labels"]
                        if defect == "blank rationale":
                            rows[0].update(value=True, quote="", reason="  ")
                        elif defect == "missing":
                            rows.pop()
                        else:
                            rows[-1]["id"] = "C999" if defect == "unknown" else rows[0]["id"]
                        return json.dumps(result)
                    return raw
            with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
                out = process(Path(tmp)/"result.json", fixture(), provider_for=lambda f: Once(f, history, False))
                self.assertEqual(out["status"], "complete")
                self.assertEqual(len(out["calls"]), 9)
                self.assertEqual(history[2], history[3])
                self.assertEqual(out["calls"][2]["status"], "invalid")
                self.assertTrue(out["failures"][0]["automatic_retry"])
                self.assertEqual(len(out["labels"]["judge_a"]["engagement"]), 4)
        with self.assertRaisesRegex(ResponseIDError, "C016"):
            index([], ["C016"])

    def test_parallel_retry(self):
        from threading import Barrier
        from experiments.acl.measure_batch import process
        history = []
        gate = Barrier(2, timeout=5)
        class Parallel(Fake):
            def _request(self, *args, **kwargs):
                if args[1].endswith(PROMPTS["engagement"]):
                    gate.wait()
                return super()._request(*args, **kwargs)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "parallel.json"
            with self.assertRaisesRegex(ValueError, "missing"):
                process(path, fixture(), workers=2,
                        provider_for=lambda f: Parallel(f, history, f == "Anthropic"))
            partial = read(path)
            self.assertEqual(partial["status"], "failed")
            self.assertIn("judge_b.engagement.0", partial["steps"])
            resumed = process(path, fixture(), workers=4, retry=True,
                              provider_for=lambda f: Fake(f, history, False))
            reference = process(Path(tmp) / "serial.json", fixture(),
                                provider_for=lambda f: Fake(f, [], False))
            self.assertEqual(resumed["metrics"], reference["metrics"])
            self.assertEqual(resumed["labels"], reference["labels"])
            self.assertEqual(len(resumed["calls"]), 11)
            self.assertEqual(len({c["call_id"] for c in resumed["calls"]}), 11)

    def test_capitalized_origin_excerpt(self):
        from experiments.acl.measurement import origin_quoted, quoted
        text = "For us, the question is whether staff can read a monitor."
        self.assertTrue(origin_quoted("The question is whether staff", text))
        self.assertFalse(quoted("The question is whether staff", text))
        self.assertTrue(origin_quoted("The question is whether STAFF", text))
        self.assertFalse(origin_quoted("The question is whether staff cannot", text))
        self.assertFalse(origin_quoted("He question is", text))
        self.assertFalse(origin_quoted("MW per site", "Use mW per site"))
        self.assertTrue(origin_quoted("we also want readings", "Soon. We also want readings"))
        self.assertFalse(origin_quoted("we also need readings", "Soon. We also want readings"))
        self.assertFalse(origin_quoted("mw per site", "MW per site"))
        self.assertTrue(origin_quoted("the municipality funds", "**Two weeks:** The municipality funds"))

    def test_restore_indirect_question(self):
        tail = "centers in older buildings received the same benefits"
        row = dict(point="Equity", qualifier="", origins=[dict(role="Parents", quote="whether " + tail)])
        source = "Please check if " + tail
        item = inventory([row], {"Parents": source})["C001"]
        self.assertEqual(item["origins"][0]["quote"], "if " + tail)
        self.assertEqual(row["origins"][0]["quote"], "whether " + tail)
        for invalid in (source + ". " + source, "Act if " + tail, source.replace("received", "lost")):
            with self.assertRaisesRegex(ValueError, "Unverified"):
                inventory([row], {"Parents": invalid})

    def test_origin_formatting(self):
        from experiments.acl.measurement import origin_quoted
        self.assertTrue(origin_quoted('“The staff’s follow-up.”', "• **THE STAFF's** follow‑up."))
        self.assertTrue(origin_quoted("Staff training.", "## Staff Training\n"))
        self.assertTrue(origin_quoted("long term support", "Long-term support"))
        for excerpt in ("15 ppm.", "Staff do not agree", "Staff disagree", "…"):
            self.assertFalse(origin_quoted(excerpt, "**Staff** agree on 1.5 ppm."))

    def test_markdown_quote_matching(self):
        from experiments.acl.measurement import quoted
        for marker in ("**", "__", "*", "_", chr(96)):
            source = f"{marker}Child care organizations{marker} are responsible for maintenance."
            self.assertTrue(quoted("Child care organizations are responsible", source))
            self.assertTrue(quoted(source, "Child care organizations are responsible for maintenance."))
            self.assertFalse(quoted("Child care organizations are not responsible", source))
        for text, quote in (("A_B", "AB"), ("5 * 2", "5 2"), ("**50** ppm", "51 ppm"),
                            ("**Costs** increase.", "Costs decrease."), ("**hello**", "")):
            self.assertFalse(quoted(quote, text))
        with self.assertRaisesRegex(ValueError, "Unverified"):
            inventory([dict(point="x", qualifier="", origins=[dict(role="B", quote="Pay staff")])],
                      {"A": "**Pay** staff", "B": "Other"})

    def test_recover_multiple_citations(self):
        from experiments.acl.measure_batch import process, protocol_hash
        from experiments.acl.acl_batch import digest
        from experiments.acl.measurement import VERSION
        src = fixture()
        row = dict(point="Staff", qualifier="", origins=[
            dict(role="Parents", quote="Pay staff."), dict(role="Parents", quote="Shared point.")])
        failure = dict(step="judge_a.inventory.0", reason="Missing or duplicate origins",
                       response=json.dumps(dict(items=[row])))
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "measurement.json"
            path.write_text(json.dumps(dict(run_id=RID, source_hash=digest(src), protocol_hash=protocol_hash(),
                version=VERSION, assignment="M1", condition="E0", models=src["setup"]["models"],
                effort="medium", status="failed", calls=[], steps={}, failures=[failure])))
            history = []
            out = process(path, src, retry=True, provider_for=lambda f: Fake(f, history, False))
            self.assertEqual(history[0][1], "verify")
            self.assertEqual(out["inventory"]["C001"]["roles"], ["Parents"])
            self.assertEqual(len(out["inventory"]["C001"]["origins"]), 2)
            row["origins"][1]["quote"] = "invented"
            with self.assertRaisesRegex(ValueError, "Unverified"):
                inventory([row], src["transcript"]["statements"])

    def test_undefined_metrics(self):
        self.assertIsNone(rates({})["loss"])
        self.assertIsNone(rates({"x": "engaged_and_covered"})["rho"])
        self.assertIsNone(agreement([(1, 1)])["kappa"])
        self.assertEqual(agreement([(0, 1), (1, 0)])["kappa"], -1)
        self.assertEqual(sum(len(expected) for _, _, _, expected in cases()), 16)
