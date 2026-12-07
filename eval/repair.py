"""Output parsing, deterministic JSON repair, and separate first-pass vs after-repair tracking."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Type

from pydantic import BaseModel, ValidationError


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


@dataclass
class ParseResult:
    first_pass_valid: bool
    after_repair_valid: bool
    parsed: BaseModel | None = None
    failure_category: str = "none"
    reasoning_tag_leakage: bool = False
    repair_steps: list[str] = field(default_factory=list)
    error_detail: str | None = None


def _extract_balanced_json(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return None


def _classify_error(exc: Exception, raw_text: str, leaked_think: bool) -> str:
    if not raw_text.strip():
        return "refusal_or_empty"
    if isinstance(exc, ValidationError):
        msg = str(exc)
        if "Value error" in msg or "Business rule" in msg:
            return "business_rule_violation"
        return "schema_break"
    if leaked_think:
        return "reasoning_tag_leakage"
    if "```" in raw_text:
        return "markdown_wrapper"
    return "schema_break"


def parse_and_validate(
    raw_text: str,
    output_schema: Type[BaseModel],
    reprompt_fn: Callable[[str], str] | None = None,
) -> ParseResult:
    """Validates raw model text cleanly in two explicit passes:
    1) First-pass strict JSON + Pydantic v2 validation without cleanup.
    2) Deterministic repair pass (strip <think>, code fences, trailing commas, JSON extraction,
       and optional validation-error re-prompt).
    """
    leaked_think = bool(_THINK_BLOCK_RE.search(raw_text) or "<think>" in raw_text.lower())

    # Pass 1: Strict first-pass validation
    try:
        parsed = output_schema.model_validate_json(raw_text.strip())
        return ParseResult(
            first_pass_valid=True,
            after_repair_valid=True,
            parsed=parsed,
            failure_category="none",
            reasoning_tag_leakage=leaked_think,
        )
    except Exception as first_exc:
        first_category = _classify_error(first_exc, raw_text, leaked_think)
        first_err = str(first_exc)

    # Pass 2: Deterministic repair pipeline
    candidate = raw_text.strip()
    steps: list[str] = []

    if _THINK_BLOCK_RE.search(candidate):
        candidate = _THINK_BLOCK_RE.sub("", candidate).strip()
        steps.append("strip_think_tags")
    elif "<think>" in candidate.lower():
        # Unclosed <think> block cutoff: look after last </think> if any
        idx = candidate.lower().rfind("</think>")
        if idx != -1:
            candidate = candidate[idx + len("</think>") :].strip()
            steps.append("strip_unclosed_think_tag")

    fence_match = _FENCE_RE.search(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()
        steps.append("strip_markdown_fence")

    balanced = _extract_balanced_json(candidate)
    if balanced and balanced != candidate:
        candidate = balanced
        steps.append("extract_json_object")

    fixed_commas = _TRAILING_COMMA_RE.sub(r"\1", candidate)
    if fixed_commas != candidate:
        candidate = fixed_commas
        steps.append("fix_trailing_commas")

    if steps:
        try:
            parsed = output_schema.model_validate_json(candidate)
            return ParseResult(
                first_pass_valid=False,
                after_repair_valid=True,
                parsed=parsed,
                failure_category=first_category,
                reasoning_tag_leakage=leaked_think,
                repair_steps=steps,
                error_detail=first_err,
            )
        except Exception as repair_exc:
            repair_err = str(repair_exc)
    else:
        repair_err = first_err

    # Optional Pass 2b: Single validation-error re-prompt retry
    if reprompt_fn is not None:
        steps.append("reprompt_with_validation_error")
        retry_raw = reprompt_fn(repair_err)
        retry_clean = _THINK_BLOCK_RE.sub("", retry_raw).strip()
        fm = _FENCE_RE.search(retry_clean)
        if fm:
            retry_clean = fm.group(1).strip()
        bal = _extract_balanced_json(retry_clean) or retry_clean
        bal = _TRAILING_COMMA_RE.sub(r"\1", bal)
        try:
            parsed = output_schema.model_validate_json(bal)
            return ParseResult(
                first_pass_valid=False,
                after_repair_valid=True,
                parsed=parsed,
                failure_category=first_category,
                reasoning_tag_leakage=leaked_think,
                repair_steps=steps,
                error_detail=first_err,
            )
        except Exception as final_exc:
            return ParseResult(
                first_pass_valid=False,
                after_repair_valid=False,
                parsed=None,
                failure_category=_classify_error(final_exc, retry_raw, leaked_think),
                reasoning_tag_leakage=leaked_think,
                repair_steps=steps,
                error_detail=str(final_exc),
            )

    return ParseResult(
        first_pass_valid=False,
        after_repair_valid=False,
        parsed=None,
        failure_category=first_category,
        reasoning_tag_leakage=leaked_think,
        repair_steps=steps,
        error_detail=repair_err,
    )
