"""
Generic hosted-LLM API client for the online narration engine (`--engine api`).

Provider-agnostic: ONE client, two request/response DIALECTS selected in config.yaml:

  * openai     — any OpenAI-compatible POST {base_url}/chat/completions
                 (OpenAI, Mistral, Groq, Together, DeepSeek, Fireworks, local vLLM / LM Studio, …).
                 Auth: `Authorization: Bearer <key>`.
  * anthropic  — Anthropic POST {base_url}/messages.
                 Auth: `x-api-key: <key>` + `anthropic-version`.

Switch providers by editing the llm.online block in config.yaml only — no code change. To add a
provider that fits neither shape, add a new dialect branch in generate() plus an extractor; nothing
else changes.

Non-streaming by design: one POST, parse the whole response. Simpler and more robust than streaming
for an autonomous batch of ~15 sub-phase calls; display UX is not needed for an unattended API run.

The API key is read from config (plaintext) or an environment variable; it is NEVER printed or
logged, and only the prompt is sent to the configured provider.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import httpx


class ApiError(RuntimeError):
    """A clean, user-facing failure of the online API engine (config, HTTP error, or bad response).

    Its message never contains the request headers (which carry the API key) — only the provider's
    status code and a truncated response body.
    """


# HTTP statuses worth retrying (rate limit + transient server errors).
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def _num(value, default, cast):
    """Coerce a config value to int/float, falling back to the default on a bad/missing type.

    Keeps a malformed numeric setting (e.g. max_tokens: 'lots') from crashing engine construction
    with a traceback before preflight can report anything.
    """
    try:
        return cast(value)
    except (TypeError, ValueError):
        return cast(default)


def _http_post(url: str, headers: dict, payload: dict, timeout) -> dict:
    """Single JSON POST returning parsed JSON. Isolated at module level so tests monkeypatch it.

    Raises httpx exceptions (incl. HTTPStatusError via raise_for_status); the caller
    (_request_with_retry) classifies and wraps them into ApiError.
    """
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        return resp.json()


def _raise_if_error_payload(data: dict, provider: str) -> None:
    """Some providers/gateways return HTTP 200 with an {"error": ...} body. Surface that message
    clearly instead of letting it fall through to a cryptic 'unexpected response shape'."""
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        msg = err.get("message") if isinstance(err, dict) else err
        raise ApiError(f"{provider} API returned an error: {msg}")


def _extract_openai_text(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as e:
        raise ApiError(f"Unexpected OpenAI-style response shape: {e}")


def _extract_anthropic_text(data: dict) -> str:
    try:
        parts = data["content"]
        return "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    except (KeyError, TypeError) as e:
        raise ApiError(f"Unexpected Anthropic response shape: {e}")


class ApiClient:
    """Reads the llm.online block and talks to the configured provider."""

    def __init__(self, config: dict, model_key: Optional[str] = None):
        online = (config.get("llm", {}) or {}).get("online", {}) or {}
        self.provider = online.get("provider") or online.get("dialect") or "openai"
        self.dialect = (online.get("dialect") or "openai").lower()
        self.base_url = (online.get("base_url") or "").rstrip("/")
        self.model = str(model_key or online.get("model") or "")     # --model overrides config
        # Numeric settings are coerced defensively (a malformed value must not crash engine build
        # before preflight) and clamped to sane bounds.
        self.max_tokens = max(1, _num(online.get("max_tokens"), 8192, int))
        self.temperature = _num(online.get("temperature"), 0.1, float)
        self.timeout = _num(online.get("timeout_seconds"), 600, float)
        self.max_retries = max(0, _num(online.get("max_retries"), 2, int))   # >=0: avoids range(0)/raise None
        # Opt-in structured output for the verify steps (OpenAI dialect only). Off by default so
        # providers that don't support response_format still work — the verify parser tolerates
        # loose JSON regardless.
        self.json_mode = bool(online.get("json_mode", False))
        # Key resolution: the env var named by api_key_env is preferred (keeps the key out of the
        # file), falling back to the plaintext api_key. Order matches the config.yaml comment.
        # Coerced to str so a YAML-numeric plaintext key can't become a non-string httpx header
        # value (which would TypeError at request time instead of failing cleanly).
        self.api_key = str(
            (os.environ.get(online["api_key_env"], "") if online.get("api_key_env") else "")
            or online.get("api_key")
            or ""
        )

    # ------------------------------------------------------------------
    def preflight(self) -> None:
        """Raise ApiError if the engine is not configured to run (checked before any sub-phase)."""
        if self.dialect not in ("openai", "anthropic"):
            raise ApiError(
                f"Unknown llm.online.dialect {self.dialect!r} (expected 'openai' or 'anthropic')."
            )
        if not self.base_url:
            raise ApiError("llm.online.base_url is not set in config.yaml.")
        if not self.base_url.startswith(("http://", "https://")):
            raise ApiError(
                f"llm.online.base_url must start with http:// or https:// (got {self.base_url!r})."
            )
        if not self.model:
            raise ApiError("llm.online.model is not set in config.yaml.")
        if not self.api_key:
            raise ApiError(
                "No API key for the online engine. Set llm.online.api_key in config.yaml, or set "
                "llm.online.api_key_env to the name of an environment variable holding the key."
            )

    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        phase_label: str = "",
        save_path: Optional[Path] = None,
        response_format: Optional[dict] = None,
    ) -> str:
        label = f"[{phase_label}]" if phase_label else ""
        print(f"\n  [api] {label} {self.provider}/{self.model} — prompt {len(prompt):,} chars")

        if self.dialect == "anthropic":
            url = f"{self.base_url}/messages"
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}],
            }
            data = self._request_with_retry(url, headers, payload, phase_label)
        else:  # openai-compatible
            url = f"{self.base_url}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "content-type": "application/json",
            }
            payload = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [{"role": "user", "content": prompt}],
            }
            if response_format is not None and self.json_mode:
                payload["response_format"] = {"type": "json_object"}
            data = self._request_with_retry(url, headers, payload, phase_label)

        _raise_if_error_payload(data, self.provider)   # HTTP 200 with an {"error": …} body
        result = (_extract_anthropic_text(data) if self.dialect == "anthropic"
                  else _extract_openai_text(data))
        self._warn_if_truncated(data)

        # An empty AUTHORING response (content filter, or finish_reason=length with no text) would
        # silently poison the pipeline — surface it. Verify/check calls may legitimately be short,
        # and the orchestrator already treats an empty verify as a (retryable) negative, so those
        # are not hard-failed here.
        is_check = "verify" in (phase_label or "").lower() or "check" in (phase_label or "").lower()
        if not result.strip() and not is_check:
            raise ApiError(
                f"{self.provider} returned empty content for [{phase_label}] — the response may have "
                f"hit a content filter or the output token cap. Try raising llm.online.max_tokens "
                f"(currently {self.max_tokens})."
            )

        if save_path is not None:
            Path(save_path).write_text(result, encoding="utf-8")
            print(f"  [api]   Saved -> {Path(save_path).name}")
        return result

    # ------------------------------------------------------------------
    def _warn_if_truncated(self, data: dict) -> None:
        """Non-fatal: warn if the provider stopped at the token cap (common on the long Phase A)."""
        if self.dialect == "anthropic":
            reason = data.get("stop_reason")
            truncated = reason == "max_tokens"
        else:
            try:
                reason = data["choices"][0].get("finish_reason")
            except (KeyError, IndexError, TypeError):
                reason = None
            truncated = reason == "length"
        if truncated:
            print(f"  [api]   WARNING: response truncated (reason={reason!r}); raise "
                  f"llm.online.max_tokens (currently {self.max_tokens}) for complete output.")

    # ------------------------------------------------------------------
    def _request_with_retry(self, url: str, headers: dict, payload: dict, phase_label: str) -> dict:
        """POST with bounded retry on transient failures; wrap all errors into a key-safe ApiError.

        Retries 429 / 5xx and network timeouts/connection errors up to max_retries with a short
        backoff. Non-retryable errors (401/403/400, bad response) fail immediately with the
        provider's status + a truncated body — never the request headers.
        """
        last = None
        for attempt in range(self.max_retries + 1):
            try:
                return _http_post(url, headers, payload, self.timeout)
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                body = (e.response.text or "")[:400]
                last = ApiError(f"{self.provider} API returned HTTP {status}: {body}")
                if status not in _RETRY_STATUS or attempt == self.max_retries:
                    raise last
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = ApiError(f"{self.provider} API request failed: {type(e).__name__}: {e}")
                if attempt == self.max_retries:
                    raise last
            except httpx.HTTPError as e:
                # Any other httpx error (e.g. InvalidURL, decoding) — not retryable, fail clean.
                raise ApiError(f"{self.provider} API request error: {type(e).__name__}: {e}")
            except ValueError as e:
                # resp.json() failed — provider returned a non-JSON body.
                raise ApiError(f"{self.provider} API returned a non-JSON response: {e}")
            # transient: back off (1s, 2s, 4s … capped) and retry
            delay = min(2 ** attempt, 8)
            print(f"  [api]   [{phase_label}] transient error, retry "
                  f"{attempt + 1}/{self.max_retries} in {delay}s…")
            time.sleep(delay)
        raise last  # pragma: no cover (loop always returns or raises)
