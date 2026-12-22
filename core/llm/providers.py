"""Provider adapters with consistent validation, token usage and request diagnostics."""
from __future__ import annotations

import json
import re
from threading import local

from core.llm.call_log import audit_call
from core.llm.usage import normalize_usage, _plain

# shared application allowance, thinking and visible output can share this budget
DEFAULT_OUTPUT_BUDGET = 32768

# The first model is also the fallback for an unrecognized panel model.
PROVIDER_MODELS = {
    "OpenAI": ["gpt-6-luna", "gpt-6.2-sol", "gpt-6.1-terra"], # gpt-6.3-astra is quite pricey
    "Anthropic": ["claude-sonnet-5-6", "claude-haiku-5-5", "claude-opus-5-6"], # claude-fable-5-2 is really pricey
    "Google": ["gemini-4-carbon", "gemini-helium", "gemini-4-neon"],
}
PROVIDERS = list(PROVIDER_MODELS)
API_KEY_ENV_VARS = {"OpenAI": "OPENAI_API_KEY", "Anthropic": "ANTHROPIC_API_KEY", "Google": "GOOGLE_API_KEY"}

# all models have default reasoning set to medium
NO_REASONING_MODELS = {"gpt-6-luna", "gpt-6.1-terra"}


def effort_options(provider, model):
    """Offer the common levels plus explicit non-reasoning where supported."""
    if model not in PROVIDER_MODELS.get(provider, ()):
        return ()
    levels = ("low", "medium", "high")
    return ("none", *levels) if model in NO_REASONING_MODELS else levels


def validate_effort(provider, model, effort):
    if effort is not None and effort not in effort_options(provider, model):
        raise ValueError(f"Unsupported reasoning effort {effort!r} for {provider}/{model}")


def uses_default_temperature(provider, model, effort=None):
    if provider == "OpenAI":
        # Only explicit opt-in enables sampling. Older Luna runs omitted it.
        if model in NO_REASONING_MODELS and effort == "none":
            return False
        return bool(re.match(r"(?:gpt-[5-9]|o[1-9])", model))
    if provider == "Anthropic":
        # Claude 5 rejects sampling parameters.
        return True
    return provider == "Google" and model.startswith(("gemini-3", "gemini-4-", "gemini-helium"))


def openai_options(model, max_tokens, temperature, effort=None):
    validate_effort("OpenAI", model, effort)
    options = {"max_completion_tokens": max_tokens}
    if uses_default_temperature("OpenAI", model):
        options["reasoning_effort"] = effort or ("none" if model.startswith("gpt-6-luna") else "low")
    if not uses_default_temperature("OpenAI", model, effort) and temperature is not None:
        options["temperature"] = temperature
    return options


def effective_output_limit(provider, model, requested):
    """One source for adapter limits and live-check cost previews."""
    floor = 0
    if provider == "Anthropic":
        floor = 8192 if model.startswith(("claude-sonnet-5-", "claude-opus-5-", "claude-haiku-5-")) else (
            4096 if model.startswith("claude-haiku-4-5") else 0)
    elif provider == "Google" and model.startswith(("gemini-4-", "gemini-helium")):
        floor = DEFAULT_OUTPUT_BUDGET
    elif provider == "Google" and model.startswith("gemini-3"):
        floor = 8192
    return max(requested, floor)


def anthropic_options(model, max_tokens, temperature):
    # Thinking and answer text share this limit. Keep adaptive thinking enabled.
    options = {"max_tokens": effective_output_limit("Anthropic", model, max_tokens)}
    if not uses_default_temperature("Anthropic", model):
        options["temperature"] = temperature
    return options


class LLMProvider:
    provider = ""

    def __init__(self):
        self._client = None
        self._state = local()

    def reset_usage(self):
        self._state.usage = normalize_usage(self.provider, None)
        self._state.response = {}
        self._state.last_call = None
        self._state.web_search = False

    def get_last_usage(self):
        return dict(getattr(self._state, "usage", normalize_usage(self.provider, None)))

    def get_last_response(self):
        return dict(getattr(self._state, "response", {}))

    @property
    def last_call(self):
        return getattr(self._state, "last_call", None)

    @last_call.setter
    def last_call(self, value):
        self._state.last_call = value

    def _parameters(self, options):
        self._state.response["parameters"] = options

    def _response(self, response, text, reason, usage, block_types=None):
        self._state.usage = normalize_usage(self.provider, usage)
        self._state.response.update(response=text, stop_reason=getattr(reason, "value", reason),
                                    response_id=getattr(response, "id", None) or getattr(response, "response_id", None),
                                    block_types=block_types or [])
        request_id = getattr(response, "_request_id", None)
        if request_id:
            self._state.response["request_id"] = request_id

    def _require_text(self, text, reason, accepted):
        if reason not in accepted:
            raise ValueError(f"Incomplete or blocked response: stop_reason={reason}. "
                             "The output limit includes any thinking tokens; inspect API call diagnostics.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Model returned no answer text: stop_reason={reason}. Inspect API call diagnostics.")

    @audit_call
    def complete(self, model, system_prompt, user_message, max_tokens=DEFAULT_OUTPUT_BUDGET, temperature=0.0, json_mode=False, web_search=False, effort=None):
        self._state.web_search = bool(web_search)
        return self._request(model, system_prompt, user_message, max_tokens, temperature, None, json_mode, effort)

    @audit_call
    def complete_structured(self, model, system_prompt, user_message, schema, max_tokens=DEFAULT_OUTPUT_BUDGET, temperature=0.0, effort=None):
        text = self._request(model, system_prompt, user_message, max_tokens, temperature, schema, True, effort)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("Structured response must be a JSON object")
        return parsed


class OpenAIProvider(LLMProvider):
    provider = "OpenAI"

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def _request(self, model, system_prompt, user_message, max_tokens, temperature, schema, json_mode, effort=None):
        options = openai_options(model, max_tokens, temperature, effort)
        if self._state.web_search:
            options["max_output_tokens"] = options.pop("max_completion_tokens")
            if "reasoning_effort" in options:
                options["reasoning"] = {"effort": options.pop("reasoning_effort")}
            options.update(tools=[{"type": "web_search"}], max_tool_calls=2,
                           include=["web_search_call.action.sources"])
            self._parameters(options)
            response = self._get_client().responses.create(
                model=model, instructions=system_prompt, input=user_message, **options)
            raw = _plain(response)
            self._response(response, response.output_text, response.status, getattr(response, "usage", None))
            self._state.response["incomplete_details"] = raw.get("incomplete_details")
            self._state.response["web_search"] = {"output": raw.get("output", []),
                "search_calls": sum(item.get("type") == "web_search_call" and
                    item.get("action", {}).get("type") == "search" for item in raw.get("output", []))}
            self._require_text(response.output_text, response.status, ("completed",))
            from core.llm.search import openai_text
            return openai_text(raw.get("output", [])) or response.output_text
        if schema is not None:
            options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "decision", "schema": schema, "strict": True}}
        self._parameters(options)
        response = self._get_client().chat.completions.create(
            model=model, messages=[{"role": "system", "content": system_prompt},
                                   {"role": "user", "content": user_message}], **options)
        choice = response.choices[0]
        text = choice.message.content or ""
        self._response(response, text, choice.finish_reason, getattr(response, "usage", None))
        if getattr(choice.message, "refusal", None):
            raise ValueError(f"Model refused: {choice.message.refusal}")
        self._require_text(text, choice.finish_reason, ("stop",))
        return text


class AnthropicProvider(LLMProvider):
    provider = "Anthropic"

    def _get_client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def _request(self, model, system_prompt, user_message, max_tokens, temperature, schema, json_mode, effort=None):
        validate_effort(self.provider, model, effort)
        options = anthropic_options(model, max_tokens, temperature)
        if effort:
            options["output_config"] = {"effort": effort}
        if self._state.web_search:
            options["tools"] = [{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}]
        native = (bool(re.match(r"claude-(?:sonnet|opus|haiku)-[5-9]", model))
                  or model.startswith(("claude-opus-4-7", "claude-opus-4-8"))
                  or model.startswith(("claude-haiku-4-5", "claude-sonnet-4-5", "claude-sonnet-4-6",
                                       "claude-opus-4-5", "claude-opus-4-6")))
        if schema is not None:
            if native:
                options.setdefault("output_config", {})["format"] = {"type": "json_schema", "schema": schema}
            else:
                # older models in saved configurations still support forced tools
                options["tools"] = [{"name": "submit_decision", "description": "Submit the decision.", "input_schema": schema}]
                options["tool_choice"] = {"type": "tool", "name": "submit_decision"}
        self._parameters(options)
        with self._get_client().messages.stream(model=model, system=system_prompt,
                messages=[{"role": "user", "content": user_message}], **options) as stream:
            response = stream.get_final_message()
        text = "".join(b.text for b in response.content if b.type == "text")
        if schema is not None and not native:
            blocks = [b.input for b in response.content if b.type == "tool_use"]
            if blocks:
                text = json.dumps(blocks[0])
        self._response(response, text, response.stop_reason, getattr(response, "usage", None),
                       [b.type for b in response.content])
        if self._state.web_search:
            blocks = _plain(response.content)
            self._state.response["web_search"] = {"content": blocks,
                "search_calls": ((_plain(getattr(response, "usage", None)) or {}).get("server_tool_use") or {}).get("web_search_requests")}
            from core.llm.search import anthropic_text
            text = anthropic_text(blocks)
        accepted = ("tool_use",) if schema is not None and not native else ("end_turn",)
        self._require_text(text, response.stop_reason, accepted)
        return text


class GoogleProvider(LLMProvider):
    provider = "Google"

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client()
        return self._client

    def _request(self, model, system_prompt, user_message, max_tokens, temperature, schema, json_mode, effort=None):
        validate_effort(self.provider, model, effort)
        from google.genai import types
        # Gemini shares the output cap between reasoning and answer text.
        # A 1500-token cap can end a contribution before any answer is emitted.
        options = {"max_output_tokens": effective_output_limit("Google", model, max_tokens)}
        if uses_default_temperature("Google", model):
            options["thinking_config"] = {"thinking_level":
                effort or ("minimal" if model.startswith("gemini-3.5-flash-lite") else "low")}
        else:
            options["temperature"] = temperature
        if self._state.web_search:
            options["tools"] = [{"google_search": {}}]
        if json_mode:
            options["response_mime_type"] = "application/json"
            if schema is None:
                # Preserve the existing peer-review safety configuration.
                options["safety_settings"] = [
                    {"category": category, "threshold": "BLOCK_NONE"}
                    for category in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                                     "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
                ]
        if schema is not None:
            options["response_json_schema"] = schema
        self._parameters(options)
        response = self._get_client().models.generate_content(model=model, contents=user_message,
            config=types.GenerateContentConfig(system_instruction=system_prompt, **options))
        candidates = response.candidates or []
        candidate = candidates[0] if candidates else None
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))
        reason = getattr(candidate, "finish_reason", "NO_CANDIDATES")
        self._response(response, text, reason, getattr(response, "usage_metadata", None))
        if self._state.web_search:
            metadata = _plain(getattr(candidate, "grounding_metadata", None)) or {}
            self._state.response["web_search"] = {"grounding_metadata": metadata,
                "query_count": len(metadata["web_search_queries"]) if metadata.get("web_search_queries") is not None else None}
            from core.llm.search import google_text
            text = google_text(text, metadata)
        self._require_text(text, reason, ("STOP",))
        return text


_registry = {}


def reset_provider(name):
    _registry.pop(name, None)


def get_provider(name):
    if name not in _registry:
        classes = {"OpenAI": OpenAIProvider, "Anthropic": AnthropicProvider, "Google": GoogleProvider}
        if name not in classes:
            raise ValueError(f"Unknown provider {name!r}; expected one of {PROVIDERS}")
        _registry[name] = classes[name]()
    return _registry[name]
