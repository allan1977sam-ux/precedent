"""Adaption Labs LLM client wrapper with JSON fence stripping, retry, and usage logging."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any

from adaption import Adaption

from src import config

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


def strip_code_fences(text: str) -> str:
    """Remove surrounding markdown code fences from an LLM response."""
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_response_text(response: Any) -> str:
    """Extract text content from an Adaption Response object."""
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text

    parts: list[str] = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            text_val = getattr(content, "text", None)
            if isinstance(text_val, str):
                parts.append(text_val)
    return "".join(parts)


def _extract_tokens(response: Any) -> tuple[int, int]:
    """Safely extract (input_tokens, output_tokens) from response.usage."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    in_tok = getattr(usage, "input_tokens", 0) or 0
    out_tok = getattr(usage, "output_tokens", 0) or 0
    return int(in_tok), int(out_tok)


def _log_usage(
    prompt_name: str,
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    attempt: int,
) -> None:
    """Append non-secret usage metrics as a JSON line to llm_usage.log."""
    entry = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_name": prompt_name,
        "model": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": round(latency_ms, 2),
        "attempt": attempt,
    }
    config.USAGE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with config.USAGE_LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")


def get_client() -> Adaption:
    """Create an Adaption client configured from ADAPTION_API_KEY."""
    return Adaption(api_key=config.ADAPTION_API_KEY)


def call_llm(
    prompt_name: str,
    variables: dict[str, object],
    expect_json: bool = True,
) -> Any:
    """Render a prompt, invoke Adaption responses API, log usage, and optionally parse JSON."""
    prompt_text = config.render_prompt(prompt_name, variables)
    client = get_client()

    def _invoke(input_text: str, attempt: int) -> str:
        t0 = time.perf_counter()
        response = client.responses.create(
            model=config.MODEL_NAME,
            instructions=config.SYSTEM_GUARDRAIL,
            input=input_text,
            temperature=0,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        in_tok, out_tok = _extract_tokens(response)
        _log_usage(
            prompt_name=prompt_name,
            model_name=config.MODEL_NAME,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            attempt=attempt,
        )
        return _extract_response_text(response)

    raw_text = _invoke(prompt_text, attempt=1)
    if not expect_json:
        return raw_text.strip()

    cleaned = strip_code_fences(raw_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        retry_input = (
            f"{prompt_text}\n\n"
            "Your previous output was not valid JSON. Return ONLY valid JSON with no markdown or commentary."
        )
        retry_text = _invoke(retry_input, attempt=2)
        return json.loads(strip_code_fences(retry_text))
