"""Local execution safeguards for ACL runs. These do not alter model inputs."""
import time

import httpx

from core.llm.call_log import invoke

DELAYS = (5, 15, 45)


def is_transient(exc):
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status is not None:
        # Quota, billing and authentication failures require user action.
        return status in (408, 500, 502, 503, 504, 529)
    if isinstance(exc, (httpx.RemoteProtocolError, httpx.NetworkError, httpx.TimeoutException,
                        ConnectionError, TimeoutError)):
        return True
    # SDK wrappers for transport failures can lack an HTTP status.
    return (type(exc).__module__.split(".")[0] in ("openai", "anthropic")
            and type(exc).__name__ in ("APIConnectionError", "APITimeoutError"))


def invoke_with_retry(provider, method, agent, phase, *args, **kwargs):
    for attempt in range(len(DELAYS) + 1):
        try:
            return invoke(provider, method, agent, phase, *args, **kwargs)
        except Exception as exc:
            if attempt == len(DELAYS) or not is_transient(exc):
                raise
            delay = DELAYS[attempt]
            print(f"{agent} {phase}: {type(exc).__name__}. Retry {attempt+1}/{len(DELAYS)} in {delay}s.",
                  flush=True)
            time.sleep(delay)
