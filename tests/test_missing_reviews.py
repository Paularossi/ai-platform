import json
import unittest
from unittest.mock import patch
from core.mechanisms.ecu import PeerReviewRound, EcuLedger, CoalitionTracker
from core.mechanisms.review_checks import unpack_peer_reviews
from core.state import PeerReviewOutput
from core.protocols.agent_zero_loop import run_agent_zero_experiment
from core.exports.html_export import run_to_html

DIMS = [{"name": "quality", "rubric": "quality"}, {"name": "consensus", "rubric": "agreement"}]

class MissingReviewTests(unittest.TestCase):
    def test_review_prompt_lists_targets_once_without_repeated_example(self):
        reviewer = PeerReviewRound(dimensions=[{**d, "label": d["name"]} for d in DIMS])
        prompt = reviewer.build_prompt("B", "own text", {"A": "first", "C": "second"}, 0)
        tail = prompt.split("The reviews array must contain exactly", 1)[1]
        self.assertIn("Review these targets exactly once, in this order: A, C.", tail)
        self.assertNotIn('"reviews":', tail)
        self.assertIn("Do not start a second pass", tail)

    def parse(self, value, strict=True):
        return PeerReviewRound(dimensions=DIMS).parse("B", 0, json.dumps(value), {"A": "text", "B": "text"}, strict=strict)

    def test_partial_scores_and_invalid_votes_are_independent(self):
        result = self.parse({"A": {"quality": 0.8, "consensus": None}, "importance_votes": {"quality": "bad"}})
        self.assertEqual(result.scores, {"A": {"quality": 0.8}})
        self.assertEqual(result.coalition_scores, {})
        self.assertEqual(result.importance_votes, {})
        self.assertTrue(result.validation_errors)
        for value in (True, "0.5", -1, 2, float("nan"), float("inf")):
            self.assertNotIn("quality", self.parse({"A": {"quality": value, "consensus": 0.7}}).scores["A"])

    def test_failed_parse_and_missing_target_do_not_fabricate_scores(self):
        reviewer = PeerReviewRound(dimensions=DIMS)
        result = reviewer.parse("B", 0, "broken JSON", {"A": "text"})
        self.assertEqual(result.scores, {})
        self.assertTrue(result.validation_errors)
        self.assertEqual(self.parse({}).scores, {})
        self.assertEqual(unpack_peer_reviews({"reviews": [{"agent": "A", "quality": 0.7}]}, ["A", "C"], False), {"A": {"quality": 0.7}})

    def test_dimension_specific_denominators(self):
        ledger = EcuLedger(["A", "B", "C", "D"], dimensions=DIMS)
        reviews = [PeerReviewOutput("B", 0, scores={"A": {"quality": 0.8, "consensus": 0.4}}),
                   PeerReviewOutput("C", 0, scores={"A": {"quality": 0.6}}), PeerReviewOutput("D", 0)]
        record = ledger.record_from_reviews("A", 0, "item", "text", reviews)
        self.assertAlmostEqual(record.aggregated_scores["quality"], 0.7)
        self.assertEqual(record.aggregated_scores["consensus"], 0.4)
        self.assertAlmostEqual(record.ecu_earned, 1.1)
        self.assertAlmostEqual(ledger.balances["A"], 1.1)

    def test_unavailable_rewards_sw_and_missing_agreement(self):
        ledger = EcuLedger(["A", "B"], dimensions=DIMS)
        reviews = [PeerReviewOutput("B", 0, scores={"A": {"quality": 0.8}})]
        record = ledger.record_from_reviews("A", 0, "item", "text", reviews)
        self.assertIsNone(record.ecu_earned)
        self.assertIsNone(record.to_dict()["ecu_earned"])
        self.assertEqual(ledger.balances["A"], 0)
        self.assertIsNone(ledger.record_social_welfare(0, reviews))
        self.assertEqual(ledger.mean_peer_scores(reviews), {"quality": 0.8})
        self.assertEqual(CoalitionTracker(threshold=0).find_coalition(reviews), [])
        self.assertEqual(ledger.record_from_reviews("A", 1, "item", "text", []).aggregated_scores, {})

    def test_partial_run_exports_and_coordinator_context(self):
        from core.agent_zero import AgentZero
        original = AgentZero.decide
        contexts = []
        def decide(agent, context, roster):
            contexts.append(context)
            return original(agent, context, roster)
        def review(agent, hub, cycle, reviewer, contributions, *args, **kwargs):
            dim = reviewer.dimensions[0]["name"]
            return PeerReviewOutput(agent.name, cycle, scores={name: {dim: 0.8} for name in contributions if name != agent.name})
        cfg = {"task": {"description": "Test"}, "agent_zero": {"max_rounds": 1}}
        with patch("core.protocols.agent_zero_loop.run_peer_review_for_agent", review), patch.object(AgentZero, "decide", decide):
            result = run_agent_zero_experiment(cfg, dry_run=True)
        self.assertIsNone(result["rounds"][0]["social_welfare"])
        self.assertEqual(result["rounds"][0]["ecu_earned_this_round"], {})
        self.assertTrue(result["rounds"][0]["review_coverage"])
        self.assertIn("Review coverage", contexts[0])
        self.assertNotIn("Valid reviews / expected reviews", run_to_html(result, cfg))
        json.dumps(result, allow_nan=False)

    def test_all_reviews_failed_run_is_serializable(self):
        def failed(agent, hub, cycle, *args, **kwargs):
            return PeerReviewOutput(agent.name, cycle, validation_errors=["API failure"])
        cfg = {"task": {"description": "Test"}, "agent_zero": {"max_rounds": 2}}
        with patch("core.protocols.agent_zero_loop.run_peer_review_for_agent", failed):
            result = run_agent_zero_experiment(cfg, dry_run=True)
        for entry in result["rounds"]:
            self.assertEqual(entry["ecu_earned_this_round"], {})
            self.assertIsNone(entry["social_welfare"])
            for coverage in entry["review_coverage"].values():
                self.assertTrue(all(count == 0 for count in coverage["valid_by_dimension"].values()))
        run_to_html(result, cfg)
        json.dumps(result, allow_nan=False)

    def test_conflicting_target_does_not_erase_other_reviews(self):
        value = {"reviews": [{"agent": "A", "quality": 0.8},
                             {"agent": "C", "quality": 0.6, "consensus": 0.7},
                             {"agent": "A", "quality": 0.4},
                             {"agent": "A", "quality": 0.8}],
                 "importance_votes": {"quality": 50, "consensus": 50}}
        unpacked = unpack_peer_reviews(value, ["A", "C"], True)
        review = PeerReviewRound(dimensions=DIMS).parse("B", 0, json.dumps(unpacked), {"A": "a", "C": "c"}, strict=True)
        self.assertNotIn("A", review.scores)
        self.assertEqual(review.scores["C"], {"quality": 0.6, "consensus": 0.7})
        self.assertEqual(review.importance_votes, value["importance_votes"])
        self.assertTrue(any("Conflicting duplicate" in issue for issue in review.validation_errors))
