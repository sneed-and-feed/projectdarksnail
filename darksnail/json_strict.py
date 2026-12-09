# SPDX-License-Identifier: CC0-1.0
"""
darksnail.json_strict: Clean-Room Strict RFC-8259 JSON Loader & Source-Span Provenance Checker.

Zero-dependency (Python stdlib only, zero PyTorch) utilities for receipt integrity,
long-context QA dataset loading, and literal extractive-span verification:

1. `strict_json_loads` / `strict_json_load`:
   - Enforces strict RFC-8259 grammar (`strict=True`),
   - Rejects non-standard IEEE constants (`NaN`, `Infinity`, `-Infinity`),
   - Rejects duplicate keys in any JSON object (`object_pairs_hook`),
   - Enforces bounded container nesting depth (`max_depth`, default 64) via a linear
     single-pass pre-scan that prevents Python `RecursionError` stack exhaustion,
   - Enforces strict UTF-8 decoding and optional UTF-8 BOM rejection.
2. `verify_source_span_provenance`:
   - Checks literal verbatim substring/offset provenance of a claimed extracted span
     against a source document and binds both with SHA-256 hex digests.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Tuple, Union


class StrictJSONError(ValueError):
    """Raised when input violates strict RFC-8259 JSON constraints."""


def _reject_nonstandard_constant(token: str) -> Any:
    raise StrictJSONError(f"Non-RFC-8259 JSON constant is forbidden: {token!r}")


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise StrictJSONError(f"Duplicate JSON object key is forbidden: {key!r}")
        obj[key] = val
    return obj


def _scan_json_nesting_depth(text: str, max_depth: int) -> int:
    """Linear single-pass lexical scanner enforcing `container_depth <= max_depth`."""
    depth = 0
    peak = 0
    in_string = False
    escaped = False

    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > peak:
                peak = depth
            if depth > max_depth:
                raise StrictJSONError(
                    f"JSON nesting depth {depth} exceeds maximum allowed depth {max_depth}"
                )
        elif ch == "}" or ch == "]":
            depth -= 1
            if depth < 0:
                raise StrictJSONError("Unbalanced closing JSON delimiter")

    return peak


def strict_json_loads(
    raw: Union[str, bytes, bytearray],
    *,
    max_depth: int = 64,
    allow_bom: bool = False,
) -> Any:
    """Parse JSON strictly according to RFC-8259.

    Rejects:
      - Duplicate keys inside any JSON object,
      - Non-standard constants (`NaN`, `Infinity`, `-Infinity`),
      - Nesting depth exceeding `max_depth` (default 64),
      - Invalid UTF-8 byte sequences or unescaped ASCII control characters,
      - Leading UTF-8 BOM unless `allow_bom=True`.
    """
    limit = int(max_depth)
    if limit < 1:
        raise ValueError(f"max_depth must be >= 1, got {max_depth}")

    if isinstance(raw, (bytes, bytearray)):
        try:
            text = bytes(raw).decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise StrictJSONError(f"Invalid UTF-8 in JSON payload: {exc}") from exc
    elif isinstance(raw, str):
        text = raw
    else:
        raise StrictJSONError(f"Expected str or bytes JSON input, got {type(raw).__name__}")

    if text.startswith("\ufeff"):
        if allow_bom:
            text = text[1:]
        else:
            raise StrictJSONError("UTF-8 BOM is forbidden in strict RFC-8259 JSON")

    _scan_json_nesting_depth(text, max_depth=limit)

    try:
        return json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
            strict=True,
        )
    except StrictJSONError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJSONError(f"Invalid RFC-8259 JSON: {exc}") from exc


def strict_json_load(
    fp: Any,
    *,
    max_depth: int = 64,
    allow_bom: bool = False,
) -> Any:
    """Read and parse a file-like object using `strict_json_loads`."""
    return strict_json_loads(fp.read(), max_depth=max_depth, allow_bom=allow_bom)


def verify_source_span_provenance(
    source_text: str,
    span_text: str,
    *,
    start: Optional[int] = None,
    end: Optional[int] = None,
    case_sensitive: bool = True,
) -> Dict[str, Any]:
    """Verifies literal verbatim source-span provenance of `span_text` inside `source_text`.

    - When `(start, end)` character offsets are supplied, checks bounds
      `0 <= start <= end <= len(source_text)` and verifies `source_text[start:end]`
      literally matches `span_text`.
    - When offsets are omitted, locates all exact non-overlapping literal occurrences
      of `span_text` inside `source_text`.
    - Attaches SHA-256 digests of both `source_text` and `span_text` for receipt auditing.
    """
    if not isinstance(source_text, str):
        raise TypeError(f"source_text must be str, got {type(source_text).__name__}")
    if not isinstance(span_text, str):
        raise TypeError(f"span_text must be str, got {type(span_text).__name__}")

    source_sha256 = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    span_sha256 = hashlib.sha256(span_text.encode("utf-8")).hexdigest()

    if not span_text:
        return {
            "verified": False,
            "mode": "explicit_offsets" if (start is not None or end is not None) else "literal_search",
            "start": start,
            "end": end,
            "occurrences": 0,
            "all_spans": [],
            "actual_slice": None,
            "source_sha256": source_sha256,
            "span_sha256": span_sha256,
            "reason": "empty_span",
        }

    if start is not None or end is not None:
        if start is None or end is None:
            return {
                "verified": False,
                "mode": "explicit_offsets",
                "start": start,
                "end": end,
                "occurrences": 0,
                "all_spans": [],
                "actual_slice": None,
                "source_sha256": source_sha256,
                "span_sha256": span_sha256,
                "reason": "incomplete_offsets",
            }
        s_idx = int(start)
        e_idx = int(end)
        if s_idx < 0 or e_idx < s_idx or e_idx > len(source_text):
            return {
                "verified": False,
                "mode": "explicit_offsets",
                "start": s_idx,
                "end": e_idx,
                "occurrences": 0,
                "all_spans": [],
                "actual_slice": None,
                "source_sha256": source_sha256,
                "span_sha256": span_sha256,
                "reason": "offsets_out_of_bounds",
            }
        actual = source_text[s_idx:e_idx]
        matched = (actual == span_text) if case_sensitive else (actual.lower() == span_text.lower())
        return {
            "verified": bool(matched),
            "mode": "explicit_offsets",
            "start": s_idx,
            "end": e_idx,
            "occurrences": 1 if matched else 0,
            "all_spans": [(s_idx, e_idx)] if matched else [],
            "actual_slice": actual,
            "source_sha256": source_sha256,
            "span_sha256": span_sha256,
            "reason": "ok" if matched else "offset_slice_mismatch",
        }

    haystack = source_text if case_sensitive else source_text.lower()
    needle = span_text if case_sensitive else span_text.lower()
    matches: List[Tuple[int, int]] = []
    pos = 0
    step = len(needle)
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        matches.append((idx, idx + step))
        pos = idx + step

    verified = len(matches) > 0
    first_s, first_e = matches[0] if verified else (None, None)
    return {
        "verified": verified,
        "mode": "literal_search",
        "start": first_s,
        "end": first_e,
        "occurrences": len(matches),
        "all_spans": matches,
        "actual_slice": source_text[first_s:first_e] if verified and first_s is not None and first_e is not None else None,
        "source_sha256": source_sha256,
        "span_sha256": span_sha256,
        "reason": "ok" if verified else "span_not_found_literally",
    }


__all__ = [
    "StrictJSONError",
    "strict_json_load",
    "strict_json_loads",
    "verify_source_span_provenance",
]
