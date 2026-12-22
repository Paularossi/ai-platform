"""Regression checks for the misleading provenance summaries found in the paper run."""
import json
import unittest
from unittest.mock import patch

from core.agent_zero import AgentZero
from core.llm.search import search_summary
from core.protocols.agent_zero_loop import run_agent_zero_experiment
from core.state import PeerReviewOutput
from core.exports.html_export import _search_table


class ExecutionEvidenceTests(unittest.TestCase):
    def test_page_open_is_visible_with_zero_searches(self):
        metadata = {"search_calls": 0, "output": [
            {"type": "web_search_call", "action": {"type": "open_page", "url": "https://example.org/paper"}}]}
        row = search_summary(["A"], {"A": metadata})[0]
        self.assertEqual(row["Count"], 0)
        self.assertEqual(row["Page opens"], 1)
        self.assertEqual(row["Opened URLs"], ["https://example.org/paper"])
        self.assertIn("https://example.org/paper", _search_table(["A"], {"A": metadata}))
        self.assertEqual(search_summary(["A"], {})[0]["Page opens"], "Not reported")

    def test_complete_second_round_preserves_incomplete_first_round(self):
        contexts = []
        def review(agent, hub, cycle, reviewer, contributions, *args, **kwargs):
            scores = {} if cycle == 0 else {
                name: {d["name"]: 0.8 for d in reviewer.dimensions}
                for name in contributions if name != agent.name}
            return PeerReviewOutput(agent.name, cycle, scores=scores)
        def decide(agent, context, roster):
            contexts.append(context)
            return {"reasoning": "Continue", "add_agents": [], "remove_agents": [],
                    "agent_instructions": {}, "end_debate": False, "final_brief": ""}
        cfg = {"task": {"description": "Test evidence"}, "agent_zero": {"max_rounds": 2}}
        with patch("core.protocols.agent_zero_loop.run_peer_review_for_agent", review), patch.object(AgentZero, "decide", decide):
            run_agent_zero_experiment(cfg, dry_run=True)
        marker = "Cumulative execution evidence (counts are not evidence of full-text verification):\n"
        evidence, _ = json.JSONDecoder().raw_decode(contexts[1].split(marker)[1])
        self.assertEqual([r["complete"] for r in evidence["review_coverage_by_round"]], [False, True])
        self.assertEqual(evidence["review_coverage_by_round"][0]["valid_dimension_scores"], 0)
