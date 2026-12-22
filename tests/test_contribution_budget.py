import unittest
from unittest.mock import Mock, patch
from core.agent import Agent
from core.hub import ContextPacket
from core.llm.providers import DEFAULT_OUTPUT_BUDGET, OpenAIProvider, anthropic_options, openai_options


class ContributionBudgetTests(unittest.TestCase):
    def test_contribution_requests_larger_budget_with_and_without_sources(self):
        for provider in ("OpenAI", "Anthropic", "Google"):
            for documents in ([], [{"name": "brief.md", "text": "Source text"}]):
                with self.subTest(provider=provider, documents=bool(documents)):
                    agent = Agent({"name": "Writer", "provider": provider, "model": "test"},
                                  {"shared_documents": documents})
                    packet = ContextPacket("test", {"topic": "Write a methods section"}, [], 0, "Writer")
                    with patch("core.agent.get_provider"), patch("core.agent.invoke", return_value="Complete contribution") as call:
                        output = agent.call(packet)
                    self.assertEqual(call.call_args.kwargs["max_tokens"], DEFAULT_OUTPUT_BUDGET)
                    self.assertEqual(output.contribution, "Complete contribution")
        self.assertEqual(openai_options("gpt-6.1-sol", DEFAULT_OUTPUT_BUDGET, 0)["max_completion_tokens"], DEFAULT_OUTPUT_BUDGET)
        self.assertEqual(anthropic_options("claude-sonnet-5-5", DEFAULT_OUTPUT_BUDGET, 0)["max_tokens"], DEFAULT_OUTPUT_BUDGET)

    def test_openai_incomplete_reason_retained(self):
        provider = OpenAIProvider()
        provider.reset_usage()
        provider._state.web_search = True
        response = Mock(output_text="Partial draft", status="incomplete", usage=None)
        response.model_dump.return_value = {"output": [], "incomplete_details": {"reason": "max_output_tokens"}}
        client = Mock()
        client.responses.create.return_value = response
        with patch.object(provider, "_get_client", return_value=client):
            with self.assertRaises(ValueError):
                provider._request("gpt-6.1-sol", "system", "user", DEFAULT_OUTPUT_BUDGET, 0, None, False)
        self.assertEqual(provider.get_last_response()["incomplete_details"], {"reason": "max_output_tokens"})

    def test_phase_defaults_use_shared_budget(self):
        import inspect
        from core.llm.providers import LLMProvider, effective_output_limit
        from core.protocols import run_peer_review_for_agent
        self.assertEqual(DEFAULT_OUTPUT_BUDGET, 32768)
        for method in (LLMProvider.complete, LLMProvider.complete_structured, run_peer_review_for_agent):
            self.assertEqual(inspect.signature(method).parameters["max_tokens"].default, DEFAULT_OUTPUT_BUDGET)
        for provider, model in (("Anthropic", "claude-sonnet-5-5"), ("Google", "gemini-3.8-flash")):
            self.assertEqual(effective_output_limit(provider, model, DEFAULT_OUTPUT_BUDGET), DEFAULT_OUTPUT_BUDGET)

    def test_anthropic_collects_large_streamed_response(self):
        from types import SimpleNamespace
        from core.llm.providers import AnthropicProvider
        provider = AnthropicProvider()
        provider.reset_usage()
        response = SimpleNamespace(content=[SimpleNamespace(type="text", text="Finished")],
                                   stop_reason="end_turn", usage=None)
        client = Mock()
        # A context manager returned by the SDK exposes get_final_message.
        from unittest.mock import MagicMock
        manager = MagicMock()
        manager.__enter__.return_value.get_final_message.return_value = response
        client.messages.stream.return_value = manager
        with patch.object(provider, "_get_client", return_value=client):
            text = provider._request("claude-sonnet-5-5", "system", "user", DEFAULT_OUTPUT_BUDGET, 0, None, False)
        self.assertEqual(text, "Finished")
        self.assertEqual(client.messages.stream.call_args.kwargs["max_tokens"], 32768)
        client.messages.create.assert_not_called()

    def test_anthropic_temperature_with_restricted_stream_signature(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from core.llm.providers import AnthropicProvider
        response = SimpleNamespace(content=[SimpleNamespace(type="text", text="Finished")],
                                   stop_reason="end_turn", usage=None)
        received = []
        def stream(*, model, system, messages, max_tokens, extra_body=None):
            received.append(extra_body)
            manager = MagicMock()
            manager.__enter__.return_value.get_final_message.return_value = response
            return manager
        provider = AnthropicProvider()
        client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
        for model, expected in (("claude-haiku-4-5", None),
                                ("claude-sonnet-5-5", None)):
            provider.reset_usage()
            with patch.object(provider, "_get_client", return_value=client):
                self.assertEqual(provider._request(model, "system", "user", DEFAULT_OUTPUT_BUDGET, 0.3, None, False), "Finished")
            self.assertEqual(received[-1], expected)
