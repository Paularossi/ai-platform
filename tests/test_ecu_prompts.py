import unittest
from unittest.mock import Mock

from core.agent import _build_user_message
from core.hub import CommunicationHub
from core.protocols import build_ecu_info_str
from core.state import AgentOutput


class VisibilityTests(unittest.TestCase):
    def prompts(self, mode, visibility="Full history"):
        ledger = Mock(balances={"A": 8.25, "B": 4.75}, ecu_weights={"consensus": 6.0})
        ledger.balance_for.return_value = 8.25
        ledger.noisy_weights_for_cycle.return_value = {"consensus": 5.25}
        hub = CommunicationHub("x", {}, visibility, ["A", "B"], ledger, mode)
        for name, earned in [("A", 3.5), ("B", 2.25)]:
            hub.submit(AgentOutput(agent_name=name, cycle=1, contribution="Previous statement",
                                   ecu_scores={"consensus": 0.7}, ecu_earned=earned))
        packet = hub.build_context("A", 2)
        return packet, _build_user_message(packet), build_ecu_info_str(hub, 2, "A")

    def test_transparent_shows_balances_earnings_and_weights(self):
        packet, msg, review = self.prompts("transparent")
        self.assertEqual(packet.ecu_weights, {"consensus": 6.0})
        self.assertIn("A: 8.25, B: 4.75", msg)
        self.assertIn("[3.50 ecus]", msg)
        self.assertIn("[2.25 ecus]", msg)
        self.assertIn("Current quality weights: consensus=6.00", msg)
        self.assertIn("A: 8.250, B: 4.750", review)
        self.assertIn("Dimension weights: consensus=6.00", review)

    def test_semi_transparent_stays_personal(self):
        packet, msg, review = self.prompts("semi-transparent")
        self.assertEqual(packet.ecu_balances, {"A": 8.25})
        self.assertIn("[3.50 ecus]", msg)
        self.assertNotIn("[2.25 ecus]", msg)
        for prompt in (msg, review):
            self.assertIn("5.25", prompt)
            self.assertNotIn("4.75", prompt)
            self.assertNotIn("6.00", prompt)

    def test_opaque_hides_rewards_and_weights(self):
        for visibility in ("Full history", "Blind"):
            packet, msg, review = self.prompts("opaque", visibility)
            self.assertEqual(packet.ecu_balances, {})
            self.assertEqual(packet.ecu_weights, {})
            self.assertEqual(review, "")
            self.assertNotIn("ecu", msg.lower())
            self.assertNotIn("weights", msg.lower())
            self.assertEqual("consensus: 0.70" in msg, visibility != "Blind")
