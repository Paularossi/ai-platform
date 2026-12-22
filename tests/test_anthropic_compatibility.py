"""Offline checks for the SDK streaming signature and model temperature rules."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.llm.providers import AnthropicProvider, DEFAULT_OUTPUT_BUDGET


class AnthropicCompatibilityTests(unittest.TestCase):
    def test_all_call_modes_without_temperature_keyword(self):
        for model, expected in (("claude-haiku-4-5", None),
                                ("claude-sonnet-5-5", None),
                                ("claude-sonnet-5-6", None),
                                ("claude-haiku-5-5", None),
                                ("claude-opus-5-6", None)):
            for structured, search in ((False, False), (True, False), (False, True)):
                with self.subTest(model=model, structured=structured, search=search):
                    text = '{"answer":"Finished"}' if structured else "Finished"
                    response = SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                                               stop_reason="end_turn", usage=None)
                    received = []
                    # Intentionally matches the SDK without the removed keyword.
                    def stream(*, model, system, messages, max_tokens,
                               extra_body=None, output_config=None, tools=None):
                        if extra_body and "temperature" in extra_body:
                            raise ValueError("temperature: Extra inputs are not permitted")
                        received.append((extra_body, output_config, tools, max_tokens))
                        manager = MagicMock()
                        manager.__enter__.return_value.get_final_message.return_value = response
                        return manager
                    client = SimpleNamespace(messages=SimpleNamespace(stream=stream))
                    provider = AnthropicProvider()
                    schema = {"type": "object", "properties": {"answer": {"type": "string"}},
                              "required": ["answer"], "additionalProperties": False}
                    with patch.object(provider, "_get_client", return_value=client):
                        if structured:
                            result = provider.complete_structured(model, "system", "user", schema, temperature=0.3)
                            self.assertEqual(result, json.loads(text))
                        else:
                            self.assertEqual(provider.complete(model, "system", "user", temperature=0.3,
                                                               web_search=search), text)
                    body, config, tools, budget = received[0]
                    self.assertEqual(body, expected)
                    self.assertEqual(config, {"format": {"type": "json_schema", "schema": schema}} if structured else None)
                    self.assertEqual(bool(tools), search)
                    self.assertEqual(budget, DEFAULT_OUTPUT_BUDGET)
                    if structured and model in ("claude-sonnet-5-6", "claude-haiku-5-5", "claude-opus-5-6"):
                        with patch.object(provider, "_get_client", return_value=client):
                            provider.complete_structured(model, "system", "user", schema, effort="high")
                        self.assertEqual(received[-1][1], {**config, "effort": "high"})
                    self.assertEqual(provider.last_call["status"], "success")
                    if expected:
                        self.assertEqual(provider.last_call["parameters"]["temperature"], 0.3)
                    else:
                        self.assertNotIn("temperature", provider.last_call["parameters"])
