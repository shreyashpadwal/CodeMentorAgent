"""
utils.py — Shared LLM call utilities for Code Mentor Agent.

Provides:
    - ``call_groq``:       Async Groq call with retry-once logic + structured logging.
    - ``extract_json``:    Robust JSON extraction from raw LLM text.
    - ``strip_code_fences``: Remove markdown code fences from patcher output.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from groq import APIConnectionError, APIError, AsyncGroq, RateLimitError

logger = logging.getLogger(__name__)

# Errors that warrant a single retry (transient / network / rate-limit)
_RETRYABLE_ERRORS = (APIConnectionError, RateLimitError)


async def call_groq(
    client: AsyncGroq,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 2048,
    **kwargs: Any,
) -> tuple[str, dict[str, int]]:
    """Call the Groq Chat Completions API with retry-once logic.

    On a transient error (:class:`~groq.APIConnectionError` or
    :class:`~groq.RateLimitError`) the call is retried exactly once before
    the exception is propagated.  Non-retryable :class:`~groq.APIError`
    sub-classes are raised immediately.

    Usage and latency are emitted at ``DEBUG`` level so they appear in logs
    without polluting normal ``INFO`` output.

    Args:
        client:      Shared :class:`~groq.AsyncGroq` instance from
                     :mod:`app.config`.
        model:       Groq model string (e.g. ``GROQ_MODEL_SMALL``).
        messages:    OpenAI-style list of ``{"role": ..., "content": ...}``
                     dicts.
        temperature: Sampling temperature (0.0 = deterministic).
        max_tokens:  Maximum completion tokens to generate.
        **kwargs:    Extra keyword arguments forwarded to
                     ``client.chat.completions.create()``.

    Returns:
        A 2-tuple ``(content, usage)`` where *content* is the raw assistant
        reply string and *usage* is a dict with keys
        ``prompt_tokens``, ``completion_tokens``, ``total_tokens``.

    Raises:
        APIConnectionError: After one failed retry.
        RateLimitError:     After one failed retry.
        APIError:           Immediately for non-retryable API errors.
    """
    for attempt in range(2):   # attempt 0 = first try, attempt 1 = retry
        t0 = time.monotonic()
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
            latency_ms = (time.monotonic() - t0) * 1000

            content: str = response.choices[0].message.content or ""
            usage_obj = response.usage
            usage: dict[str, int] = {
                "prompt_tokens":     usage_obj.prompt_tokens     if usage_obj else 0,
                "completion_tokens": usage_obj.completion_tokens if usage_obj else 0,
                "total_tokens":      usage_obj.total_tokens      if usage_obj else 0,
            }

            logger.debug(
                "Groq ✓  model=%s  latency=%.0fms  "
                "prompt=%d  completion=%d  total=%d",
                model, latency_ms,
                usage["prompt_tokens"],
                usage["completion_tokens"],
                usage["total_tokens"],
            )
            return content, usage

        except _RETRYABLE_ERRORS as exc:
            if attempt == 0:
                logger.warning(
                    "Groq transient error (will retry once) — "
                    "model=%s  attempt=%d  error=%s",
                    model, attempt + 1, exc,
                )
                continue   # retry
            # Second attempt also failed
            logger.error(
                "Groq call failed after retry — model=%s  error=%s",
                model, exc,
            )
            raise

        except APIError as exc:
            logger.error(
                "Groq non-retryable API error — model=%s  error=%s",
                model, exc,
            )
            raise

    # Unreachable — satisfies the type checker
    raise RuntimeError("Unexpected exit from Groq retry loop.")


def extract_json(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from a raw LLM response string.

    Attempts extraction in three passes:

    1. Direct ``json.loads`` of the entire string.
    2. Content inside a fenced code block (e.g. ``\`\`\`json … \`\`\``).
    3. First ``{…}`` substring found anywhere in the text.

    Args:
        text: Raw assistant reply.

    Returns:
        Parsed dictionary.

    Raises:
        ValueError: If no valid JSON object can be found.
    """
    stripped = text.strip()

    # Pass 1 — direct parse
    try:
        result = json.loads(stripped)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # Pass 2 — inside markdown code fence
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", stripped)
    if fence_match:
        try:
            result = json.loads(fence_match.group(1))
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    # Pass 3 — first {...} blob in free text
    brace_match = re.search(r"\{[\s\S]*\}", stripped)
    if brace_match:
        try:
            result = json.loads(brace_match.group(0))
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"Could not extract a JSON object from LLM response. "
        f"First 400 chars: {text[:400]!r}"
    )


def strip_code_fences(text: str) -> str:
    """Remove markdown code fences from an LLM-generated code block.

    Handles both:
    - ``\`\`\`python\\n<code>\\n\`\`\```
    - ``\`\`\`\\n<code>\\n\`\`\```

    Falls back to returning *text* stripped of surrounding whitespace when
    no fence is detected.

    Args:
        text: Raw LLM output that may or may not be wrapped in code fences.

    Returns:
        Clean source code string with no fence markers.
    """
    stripped = text.strip()
    fence_match = re.match(
        r"^```[\w+#\-]*\n?([\s\S]*?)\n?```$",
        stripped,
        re.MULTILINE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return stripped
