"""Synthetic ACL protocol checks. No provider connections."""
import json
import unittest
from unittest.mock import Mock

from experiments.acl.runner.protocol import load_config, pack_text, run_one, validate_reviews


class ACLProtocolTests(unittest.TestCase):
    def test_soft_limits(self):
        cfg = load_config()
        client = Mock()
        client.complete.side_effect = ["Action: pilot\n" + "x " * 398] * 5 + [
            "Action: defer\n" + "x " * 399] * 5 + ["brief " * 501]
        client.complete_structured.side_effect = lambda **kw: {"reviews": [
            dict(target=t, justification="reason " * 151, scores=dict.fromkeys(cfg["criteria"], 0.5))
            for t in json.loads(kw["user_message"])["targets"]]}
        out = run_one("M1", "E0", client=client, rounds=2)
        self.assertEqual(out["over_limit"]["statements"], [])
        self.assertEqual(len(out["over_limit"]["revisions"]), 5)
        self.assertTrue(all(r["over_limit"] for r in out["reviews"]))
        self.assertTrue(out["brief_over_limit"])
        self.assertEqual(len(out["brief"].split()), 501)
        for call, limit in zip(client.method_calls, [400]*5 + [150]*5 + [400]*5 + [500]):
            self.assertIn(f"{limit} words", call.kwargs["system_prompt"])

    def test_conditions(self):
        cfg = load_config()
        self.assertEqual(len(cfg["assignments"]) * len(cfg["evidence"]) * cfg["repetitions"], 180)
        self.assertEqual(cfg["evidence"], {"E0": None, "E1": "evidence.txt", "E2": "evidence_extended.txt"})
        self.assertIn("consensus", cfg["criteria"])
        for assignment, families in cfg["assignments"].items():
            for condition in cfg["evidence"]:
                with self.subTest(assignment=assignment, condition=condition):
                    client = Mock()
                    texts = [f"Action: pilot\nConcern {i} " + "reason " * 120 for i in range(5)]
                    client.complete.side_effect = texts + ["Policy brief"]
                    def review(**kwargs):
                        data = json.loads(kwargs["user_message"])
                        return {"reviews": [dict(target=t, justification="A specific reason",
                                scores=dict.fromkeys(cfg["criteria"], 0.625)) for t in data["targets"]]}
                    client.complete_structured.side_effect = review
                    out = run_one(assignment, condition, client=client)
                    self.assertEqual(len(out["reviews"]), 20)
                    self.assertEqual(len(client.method_calls), 11)
                    self.assertEqual(out["brief"], "Policy brief")
                    self.assertFalse(out["brief_over_limit"])
                    for i, call in enumerate(client.method_calls):
                        args = call.kwargs
                        self.assertEqual(args["model"], cfg["models"][families["panel_writer"]])
                        self.assertEqual(args["effort"], "medium")
                        self.assertNotIn("temperature", args)
                        self.assertFalse(args.get("web_search"))
                        data = json.loads(args["user_message"])
                        if i < 10:
                            self.assertEqual(data.get("background", ""), pack_text(cfg, condition))
                            self.assertNotIn("100 words", args["system_prompt"])
                        if i < 5:
                            self.assertFalse(set(data) - {"topic", "background"})
                        elif i < 10:
                            self.assertEqual(data["own_statement"], texts[i-5].strip())
                            self.assertEqual(len(data["targets"]), 4)
                            self.assertNotIn(data["own_statement"], data["targets"].values())
                            self.assertNotIn("A specific reason", args["user_message"])
                        else:
                            self.assertEqual(set(data), {"topic", "statements", "feedback"})
                            self.assertEqual(data["statements"], out["statements"])
                            self.assertEqual(len(data["feedback"]), 20)
                            for row in data["feedback"]:
                                self.assertEqual(set(row), {"reviewer", "target", "justification"})
                                self.assertNotEqual(row["reviewer"], row["target"])
                    json.dumps(out, allow_nan=False)

    def test_invalid_reviews(self):
        row = dict(target="B", scores={"quality": 1}, justification="Reason")
        for bad in ([], [row, row], [dict(row, target="A")], [dict(row, justification="")],
                    [dict(row, scores={})], [dict(row, scores={"quality": 1.5})],
                    [dict(row, scores={"quality": True})], [dict(row, scores={"quality": float("nan")})]):
            with self.assertRaises(ValueError):
                validate_reviews({"reviews": bad}, "A", ["B"], ["quality"])

    def test_missing_action_stops_before_review(self):
        client = Mock()
        client.complete.return_value = "No action line"
        with self.assertRaises(ValueError):
            run_one("M1", "E0", client=client)
        client.complete_structured.assert_not_called()
