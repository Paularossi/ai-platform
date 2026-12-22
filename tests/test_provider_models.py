"""Offline model selection and adapter checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from core.agent import Agent
from core.hub import ContextPacket
from core.llm.providers import PROVIDER_MODELS
from core.mechanisms.ecu import PeerReviewRound
from core.protocols import run_peer_review_for_agent
from core.agent_zero import _normalize_provider_model
from core.llm.providers import GoogleProvider, openai_options, uses_default_temperature


class ProviderModelTests(unittest.TestCase):
    def test_panel_effort_independent_of_moderator(self):
        reviewer = PeerReviewRound(dimensions=[{"name": "quality", "label": "Quality", "rubric": "quality"}])
        for provider, models in PROVIDER_MODELS.items():
            for model in models:
                with self.subTest(model=model):
                    agent = Agent({"name": "A", "provider": provider, "model": model},
                                  {"agent_zero": {"effort": "high"}})
                    with patch("core.agent.get_provider"), patch("core.agent.invoke", return_value="text") as call:
                        agent.call(ContextPacket("test", {}, [], 0, "A"))
                    self.assertEqual(call.call_args.kwargs["effort"], "medium")
                    with patch("core.llm.providers.get_provider"), patch("core.protocols.invoke", return_value={}) as review:
                        run_peer_review_for_agent(agent, Mock(ledger=None), 0, reviewer,
                                                  {"A": "text", "B": "other"}, "", {}, False, False)
                    self.assertEqual(review.call_args.kwargs["effort"], "medium")
        self.assertIsNone(Agent({"name": "A", "model": "gpt-4o"}, {}).effort)

    def test_panel_selection_preserves_new_models(self):
        for provider, models in {
            "OpenAI": ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"),
            "Anthropic": ("claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"),
            "Google": ("gemini-4-neon", "gemini-4-carbon", "gemini-helium"),
        }.items():
            self.assertCountEqual(PROVIDER_MODELS[provider], models)
            for model in models:
                with self.subTest(model=model):
                    self.assertEqual(_normalize_provider_model(provider, model), (provider, model))
                    self.assertTrue(uses_default_temperature(provider, model))

    def test_openai_effort_without_sampling(self):
        options = openai_options("gpt-6.2-sol", 32768, 0.7)
        self.assertNotIn("temperature", options)
        self.assertEqual(options["reasoning_effort"], "low")
        with self.assertRaises(ValueError):
            openai_options("gpt-6.2-sol", 32768, 0.7, "none")

    def test_temperature_requires_explicit_non_reasoning(self):
        for model in ("gpt-6-luna", "gpt-6.1-terra"):
            for effort in (None, "low", "medium", "high"):
                self.assertNotIn("temperature", openai_options(model, 32768, 0.7, effort))
            options = openai_options(model, 32768, 0.7, "none")
            self.assertEqual(options["temperature"], 0.7)
            self.assertEqual(options["reasoning_effort"], "none")

    def test_gemini_requests(self):
        provider = GoogleProvider()
        provider._client = Mock()
        generate = provider._client.models.generate_content
        part = SimpleNamespace(text='{"ok":true}')
        candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason="STOP")
        generate.return_value = SimpleNamespace(candidates=[candidate])
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        for model in ("gemini-4-neon", "gemini-4-carbon", "gemini-helium"):
            for mode in ("text", "review", "structured", "search"):
                with self.subTest(model=model, mode=mode):
                    if mode == "structured":
                        result = provider.complete_structured(model, "system", "user", schema, effort="medium")
                        self.assertEqual(result, {"ok": True})
                    else:
                        provider.complete(model, "system", "user", temperature=0.7,
                                          json_mode=mode == "review", web_search=mode == "search")
                    args = generate.call_args.kwargs
                    self.assertEqual(args["model"], model)
                    config = args["config"]
                    self.assertIsNone(config.temperature)
                    self.assertEqual(config.thinking_config.thinking_level.value,
                                     "MEDIUM" if mode == "structured" else "LOW")
                    self.assertEqual(bool(config.tools), mode == "search")
                    self.assertEqual(bool(config.response_mime_type), mode in ("review", "structured"))
