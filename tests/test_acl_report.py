"""Synthetic checks for the offline production report."""
from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments.acl.analysis.analyse_results import analyse
from experiments.acl.analysis.report import paper_tables


def synthetic():
    t = defaultdict(list)
    t["counts"] = {}
    for block in (1, 2):
        for m in range(1, 7):
            for e in range(3):
                parent = f"B{block:02}-M{m if m % 2 else m-1}-E{e}"
                a,b = ("A","B") if m % 2 else ("B","A")
                base = dict(model_a=a, model_b=b, panel=("OpenAI", "Anthropic", "Google")[(m-1)//2],
                            condition=f"E{e}", block=f"B{block:02}", assignment=f"M{m}",
                            pair=f"B{block:02}-M{m}-E{e}", deliberation=parent,
                            ordering="original" if m % 2 else "reversed")
                t["diagnostics"].append(dict(base, opening_action_agreement=1 if e else .8,
                    revised_action_agreement=1, inventory=100, eligible=100, openings=5, r1_words_mean=200,
                    universal=0, disputed=1, missing=0, calls=4, failures=0, action_changes=0,
                    r1_over_limit=0, r2_over_limit=0, review_over_limit=0,
                    brief1_over_limit=0, brief2_over_limit=0))
                for judge in ("judge_a", "judge_b", "agreed"):
                    initial = (block + e + (m % 2)) / 10 if judge == "judge_a" else .65
                    for name, shift in (
                            ("r1_reviews", 0), ("r2_combined", -.05),
                            ("r2_reviews", .02),
                            ("r2_revisions", .07)):
                        loss = initial + shift
                        t["runs"].append(dict(base, analysis=name, judge=judge, loss=loss,
                            attrition=.8, engaged_omission=.8-loss, coverage=.2,
                            engagement=.8-loss, rho=loss/.8))
    return t


class ReportTests(unittest.TestCase):
    def test_orders_and_whole_block_contrasts(self):
        with TemporaryDirectory() as d:
            report = paper_tables(synthetic(), 2, Path(d))
        rows = {(r["group"], r["metric"]): r for r in report["results"]}
        main = rows["overall", "loss"]
        self.assertEqual((main["original_mean"], main["reversed_mean"]), (35, 25))
        self.assertEqual((main["original_low95"], main["original_high95"]), (30, 40))
        self.assertEqual(rows["overall", "E2_minus_E0"]["original_mean"], 20)
        self.assertEqual(rows["r2_combined_minus_r1_reviews", "loss"]["original_high95"], -5)
        self.assertEqual(rows["r2_reviews_minus_r1_reviews", "loss"]["original_mean"], 2)
        self.assertEqual(rows["r2_combined_minus_r2_reviews", "loss"]["original_mean"], -7)
        self.assertEqual(set(report), {"results", "groups", "checks", "judges"})
        groups = {r["group"]: r for r in report["groups"] if r["order"] == "original"}
        self.assertEqual(groups["unanimous"]["deliberations"], 12)
        self.assertEqual(groups["non-unanimous"]["opening_contributions"], 30)
        self.assertEqual(groups["E0"]["loss_pct"], 25)
        changes = {r["classifier"]: r["value"] for r in report["judges"]
                   if r["metric"] == "inventory_change"}
        self.assertEqual(changes, {"original_judge_a": 30, "original_judge_b": -40})
        self.assertEqual([r["value"] for r in report["checks"] if r["metric"] == "unanimous_with_loss"], [12, 12])


    def test_incomplete_or_unpaired_data_stop(self):
        t = synthetic()
        t["diagnostics"][0]["deliberation"] = "unmatched"
        with self.assertRaises(ValueError):
            paper_tables(t, 2, Path("."))
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            folder = Path(d)
            with self.assertRaises(ValueError):
                analyse("production", folder=folder, paper=True)
            self.assertFalse(list(folder.iterdir()))
