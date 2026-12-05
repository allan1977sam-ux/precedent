"""Adaption Labs LLM client wrapper with JSON fence stripping, retry, and usage logging."""

from __future__ import annotations

import ast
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


def _balanced_slice(text: str, start: int, open_ch: str, close_ch: str) -> str | None:
    """Return balanced substring from start if closed, else None."""
    depth = 0
    in_string: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            continue

        if ch in ('"', "'"):
            in_string = ch
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _candidate_json_slices(text: str) -> list[str]:
    """Build candidate JSON slices, preferring earliest '['..last ']' before '{'..'}'."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(slice_str: str | None) -> None:
        if slice_str and slice_str not in seen:
            seen.add(slice_str)
            candidates.append(slice_str)

    arr_start = text.find("[")
    arr_end = text.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        _add(_balanced_slice(text, arr_start, "[", "]"))
        _add(text[arr_start : arr_end + 1])

    obj_start = text.find("{")
    obj_end = text.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        _add(_balanced_slice(text, obj_start, "{", "}"))
        _add(text[obj_start : obj_end + 1])

    return candidates


def _replace_json_literals_outside_strings(text: str) -> str:
    """Convert JSON true/false/null outside quoted strings to Python literals."""
    mapping = {"true": "True", "false": "False", "null": "None"}
    pattern = re.compile(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|\b(true|false|null)\b')
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else mapping[m.group(2)], text)


def _parse_json_lenient(raw_text: str) -> Any:
    """Parse JSON from LLM output, repairing fences, surrounding prose, and trailing commas."""
    cleaned = strip_code_fences(raw_text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as orig_err:
        candidates = _candidate_json_slices(cleaned)
        if not candidates:
            raise orig_err

        for candidate in candidates:
            repaired = re.sub(r",\s*([\]}])", r"\1", candidate)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                continue

        for candidate in candidates:
            repaired = re.sub(r",\s*([\]}])", r"\1", candidate)
            py_candidate = _replace_json_literals_outside_strings(repaired)
            try:
                parsed = ast.literal_eval(py_candidate)
            except Exception:
                continue
            if isinstance(parsed, (dict, list)):
                return parsed

        raise orig_err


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


def _is_transient_error(exc: Exception) -> bool:
    """Return True if an exception looks like a transient timeout, rate limit, or network error."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    keywords = (
        "timeout",
        "timed out",
        "rate limit",
        "ratelimit",
        "429",
        "connection",
        "temporarily",
        "overloaded",
        "502",
        "503",
        "504",
    )
    return any(kw in name or kw in msg for kw in keywords)


def get_client() -> tuple[Adaption, bool]:
    """Create an Adaption client with 120s timeout and max_retries=0, falling back if rejected."""
    try:
        return Adaption(api_key=config.ADAPTION_API_KEY, timeout=120.0, max_retries=0), False
    except TypeError:
        return Adaption(api_key=config.ADAPTION_API_KEY), True


def _create_response(client: Adaption, kwargs: dict[str, Any]):
    """Invoke client.responses.create, falling back cleanly if optional kwargs raise TypeError."""
    try:
        return client.responses.create(**kwargs)
    except TypeError:
        trimmed = dict(kwargs)
        trimmed.pop("max_output_tokens", None)
        try:
            return client.responses.create(**trimmed)
        except TypeError:
            trimmed.pop("timeout", None)
            return client.responses.create(**trimmed)


def call_llm(
    prompt_name: str,
    variables: dict[str, object],
    expect_json: bool = True,
) -> Any:
    """Render a prompt, invoke Adaption responses API, log usage, and optionally parse JSON."""
    prompt_text = config.render_prompt(prompt_name, variables)
    client, pass_timeout_on_call = get_client()
    max_retries = 2
    backoff_s = 2.0
    needs_json_hint = False

    for attempt in range(1, max_retries + 2):
        input_text = (
            f"{prompt_text}\n\n"
            "Your previous output was empty or not valid JSON. "
            "Return ONLY valid JSON with no markdown or commentary."
            if (expect_json and needs_json_hint)
            else prompt_text
        )
        t0 = time.perf_counter()
        try:
            kwargs: dict[str, Any] = {
                "model": config.MODEL_NAME,
                "instructions": config.SYSTEM_GUARDRAIL,
                "input": input_text,
                "temperature": 0,
                "max_output_tokens": 4096,
            }
            if pass_timeout_on_call:
                kwargs["timeout"] = 120.0
            response = _create_response(client, kwargs)
        except Exception as exc:
            if attempt <= max_retries and _is_transient_error(exc):
                time.sleep(backoff_s)
                continue
            raise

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
        raw_text = _extract_response_text(response)

        if not raw_text.strip():
            if attempt <= max_retries:
                needs_json_hint = True
                time.sleep(backoff_s)
                continue
            raise ValueError("LLM returned an empty response after retries.")

        if not expect_json:
            return raw_text.strip()

        try:
            return _parse_json_lenient(raw_text)
        except json.JSONDecodeError:
            if attempt <= max_retries:
                needs_json_hint = True
                time.sleep(backoff_s)
                continue
            raise
