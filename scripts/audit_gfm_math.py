#!/usr/bin/env python3
r"""
scripts/audit_gfm_math.py
Automated GFM / KaTeX Math Compliance Linter (Full 22-Rule Specification)
Enforces zero "Unable to render expression" errors and CommonMark parser collision immunity.

Covers all 22 Automated Invariant Checks from github-math-compliance/SKILL.md:
  1. Backtick math ($` or `$) adjacent to inline code spans.
  2. Markdown bold/italics/underscore wrapping math (**...$...**, *...$...*, _...$..._),
     table-row **bold** + $math$ co-occurrence (§2.B), and $...$ boundary whitespace (§1.A).
  3. KaTeX ligatures (\text{--}) in math mode.
  4. Raw '*', '<letter' HTML tag collision, or operators inside \mathbf{...} in math mode.
  5. Raw pipe '|' inside Markdown table math cells.
  6. Unclosed/odd '$' delimiters on a line or unclosed display math fences at EOF.
  7. LaTeX \hline in Markdown files (enforcing native GFM tables).
  8. Column-0 display math alignment, blank-line isolation, no mid-line $$, and
     display-math link collision ']\(' without separating '\,' (§1.B & §2.E).
  9. Multiple (>= 2) inline $...$ spans containing '_' on the same line or across a
     soft-wrapped multi-line paragraph (§2.F).
 10. List items beginning directly with inline math before a label.
 11. Disallowed \operatorname macro in GitHub KaTeX (use \mathrm).
 12. >= 4 spaces of leading indentation on prose lines after blank lines.
 13. Lie group / Lie algebra underscore subscripts (\mathrm{SL|GL|PSL|PGL|SU|SO|Sp|SE|O|U}_,
     \mathfrak{sl|gl|so|su|sp}_) or extensible \widetilde{\mathrm{...}} (§2.H).
 14. Outer parentheses ($...$) wrapping inline math that contains internal parentheses (§2.I).
 15. Unescaped scalable curly braces \left\{ or \right\} (use \left\lbrace / \right\rbrace) (§2.J).
 16. Brace-preceded font macro subscripts (\mathcal{X}_y, \mathrm{II}_{1,1}) and
     closing punctuation '}', ')', ']' immediately followed by '_' (§2.K & §2.N).
 17. Inline $math$ inside Markdown hyperlink anchor text [...](...) (§2.L).
 18. Prime-preceded subscripts (\bigotimes'_, \prod'_, f'_) (§2.M).
 19. Hyphen-preceded inline math (low-$x$) and CommonMark §6.2 flanking '_' / '*'
     cross-span emphasis collisions across '$' boundaries (single-line & multi-line paragraphs).
 20. Unescaped literal '&' inside \text{...} or \mathrm{...} in math mode (§2.O).
 21. Underscore '_' or '\textunderscore' inside \text{...} or \mathrm{...} in math mode (§2.P).
 22. Unsupported stmaryrd \llbracket or \rrbracket macros (use \lbrack\!\lbrack ... \rbrack\!\rbrack) (§2.Q).
"""

from __future__ import annotations

import os
import re
import sys
from typing import List, Sequence, Tuple

# Precompiled regexes for speed and precision
_INLINE_CODE_RE = re.compile(r"(`+)([^`]*?)\1")
_MARKDOWN_LINK_URL_RE = re.compile(r"(\[[^\]]*\])\(([^)\s$]*)\)")
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")
_UNESCAPED_DOLLAR_RE = re.compile(r"(?<!\\)\$")
_TEXT_ENDASH_RE = re.compile(r"\\text(?:rm|bf|normal|it)?\{--\}")
_MATHBF_INNER_RE = re.compile(r"\\mathbf\{([^{}]*)\}")
_MATHBF_OP_RE = re.compile(r"=|\+|-|\\pm|\\times|\\le|\\ge|\\approx|\\neq|\\sim|\\to|\\equiv")
_LIE_SUBSCRIPT_RE = re.compile(
    r"\\widetilde\{\\mathrm\{"
    r"|(?:\\tilde\{)?\\mathrm\{(?:SL|GL|PSL|PGL|SU|SO|Sp|SE|O|U)\}\}?_"
    r"|\\mathfrak\{(?:sl|gl|so|su|sp)\}_"
)
_FONT_BRACE_SUB_RE = re.compile(
    r"\\(?:mathcal|mathbb|mathbf|mathfrak|mathrm|text|vec|hat|bar|tilde|widetilde|widehat)\{[^}]+\}_"
)
_CLOSING_PUNCT_SUB_RE = re.compile(r".{0,12}[\}\)\]]_.{0,12}")
_PRIME_OP_SUB_RE = re.compile(r"\\(?:bigotimes|prod|coprod|bigoplus)'_|'_")
_AMP_IN_TEXT_RE = re.compile(r"\\(?:text|mathrm|textbf|textit)\{[^{}]*(?<!\\)&[^{}]*\}")
_UNDERSCORE_IN_TEXT_RE = re.compile(
    r"\\(?:text|mathrm|textbf|textit|texttt)\{[^{}]*(?:_|\\textunderscore)[^{}]*\}"
)
_STMARYRD_BRACKET_RE = re.compile(r"\\(?:llbracket|rrbracket)(?![a-zA-Z])")
_LIST_ITEM_START_RE = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+")
_TABLE_SEP_CELL_RE = re.compile(r"^\s*:?-{2,}:?\s*$")


def strip_inline_code_and_check_backtick_math(
    line: str, line_num: int, issues: List[Tuple[int, str]]
) -> Tuple[str, str]:
    """
    Checks Rule 1 ($` or `$) around inline code spans, then masks inline code spans
    with length-preserving 'C' characters so prose/subscript checks never trigger
    false positives on code identifiers such as `dict[k]_v` or `v4_triad`.
    Also produces a URL-masked variant so underscores/parens inside link targets do not misfire.
    """
    chars = list(line)
    reported_r1 = False
    for m in _INLINE_CODE_RE.finditer(line):
        start, end = m.start(), m.end()
        before_dollar = start > 0 and line[start - 1] == "$" and (start < 2 or line[start - 2] != "\\")
        after_dollar = end < len(line) and line[end] == "$"
        if (before_dollar or after_dollar) and not reported_r1:
            issues.append((line_num, "Rule 1: Backtick math found ($` or `$)"))
            reported_r1 = True
        for i in range(start, end):
            chars[i] = "C"

    line_no_code = "".join(chars)
    if not reported_r1 and ("$`" in line_no_code or "`$" in line_no_code):
        issues.append((line_num, "Rule 1: Backtick math found ($` or `$)"))

    line_no_code_no_url = _MARKDOWN_LINK_URL_RE.sub(
        lambda m: f"{m.group(1)}({'U' * len(m.group(2))})", line_no_code
    )
    return line_no_code, line_no_code_no_url


def check_math_expression_rules(
    expr: str,
    line_num: int,
    issues: List[Tuple[int, str]],
    is_display: bool,
    is_table_row: bool = False,
) -> None:
    """Runs KaTeX expression-level rules shared across inline and display math."""
    # Rule 2 (delimiter whitespace on inline math, SKILL.md §1.A)
    if not is_display and (
        expr.startswith(" ") or expr.startswith("\t") or expr.endswith(" ") or expr.endswith("\t")
    ):
        issues.append((line_num, "Rule 2: Leading or trailing whitespace inside inline '$...$' delimiters"))

    # Rule 3: \text{--} ligature
    if _TEXT_ENDASH_RE.search(expr):
        issues.append((line_num, r"Rule 3: \text{--} ligature in math (not expanded by KaTeX)"))

    # Rule 4: Raw '*', '<letter' HTML tag collision, and operators inside \mathbf{...}
    if re.search(r"(?<!\\)\*", expr):
        ctx = "display math" if is_display else "inline math"
        issues.append((line_num, f"Rule 4: Raw '*' inside {ctx} (use \\ast)"))
    if re.search(r"<[a-zA-Z]", expr):
        ctx = "display math" if is_display else "inline math"
        issues.append((line_num, f"Rule 4: Raw '<' followed by letter in {ctx} (use \\lt or \\langle)"))
    for inner in _MATHBF_INNER_RE.findall(expr):
        if _MATHBF_OP_RE.search(inner):
            issues.append((line_num, f"Rule 4: Operator inside \\mathbf{{{inner}}} crashes KaTeX"))

    # Rule 5: Raw or escaped '|' inside table math cell
    if is_table_row and not is_display:
        cleaned = re.sub(r"\\(?:mid|lvert|rvert|vert|lVert|rVert|Vert|parallel)", "", expr)
        if "|" in cleaned:
            issues.append((line_num, r"Rule 5: Pipe '|' inside table math cell (use \mid or \lvert...\rvert)"))

    # Rule 7: \hline
    if r"\hline" in expr:
        issues.append((line_num, r"Rule 7: \hline in math (use native GFM Markdown tables)"))

    # Rule 8e: Display-math link collision ']\(' without separating '\,' (SKILL.md §2.E)
    if is_display and re.search(r"\]\(", expr):
        issues.append(
            (line_num, r"Rule 8: Display-math link collision '](' without separating '\,' (SKILL.md §2.E)")
        )

    # Rule 11: \operatorname
    if r"\operatorname" in expr:
        issues.append((line_num, r"Rule 11: \operatorname is disallowed in GitHub KaTeX (use \mathrm)"))

    # Rule 13: Lie group / Lie algebra underscore subscripts or \widetilde{\mathrm{...}}
    if _LIE_SUBSCRIPT_RE.search(expr):
        issues.append(
            (
                line_num,
                r"Rule 13: Lie group/algebra underscore subscript or \widetilde{\mathrm{...}} "
                r"(use \mathrm{SL}(2, \mathbb{R}), \mathrm{SO}(6), \mathfrak{so}(C), \tilde{\mathrm{SL}})",
            )
        )

    # Rule 15: \left\{ or \right\}
    if r"\left\{" in expr or r"\right\}" in expr:
        issues.append((line_num, r"Rule 15: \left\{ or \right\} in math (use \left\lbrace and \right\rbrace)"))

    # Rule 16: Brace-preceded font macro subscript & closing-delimiter subscript
    if _FONT_BRACE_SUB_RE.search(expr):
        issues.append(
            (line_num, r"Rule 16: Brace-preceded font macro subscript (e.g. \mathcal{H}_F or \mathrm{II}_{1,1})")
        )
    if not is_display:
        for m16 in _CLOSING_PUNCT_SUB_RE.finditer(expr):
            issues.append(
                (line_num, f"Rule 16b: Closing brace/paren/bracket immediately followed by '_': '{m16.group(0)}'")
            )

    # Rule 18: Prime-preceded subscript
    if _PRIME_OP_SUB_RE.search(expr):
        issues.append((line_num, "Rule 18: Prime-preceded subscript '_ in math"))

    # Rule 20: Unescaped '&' inside \text{...} or \mathrm{...}
    if _AMP_IN_TEXT_RE.search(expr):
        issues.append((line_num, r"Rule 20: Unescaped literal '&' inside \text{...} or \mathrm{...}"))

    # Rule 21: '_' or '\textunderscore' inside \text{...} or \mathrm{...}
    if _UNDERSCORE_IN_TEXT_RE.search(expr):
        issues.append((line_num, r"Rule 21: '_' or '\textunderscore' inside \text{...} or \mathrm{...}"))

    # Rule 22: Unsupported stmaryrd \llbracket or \rrbracket
    if _STMARYRD_BRACKET_RE.search(expr):
        issues.append(
            (
                line_num,
                r"Rule 22: Unsupported stmaryrd \llbracket or \rrbracket macro "
                r"(use \lbrack\!\lbrack ... \rbrack\!\rbrack)",
            )
        )


def detect_commonmark_cross_span_collisions(text: str) -> List[Tuple[str, int, int]]:
    """
    Detects CommonMark §6.2 flanking '_' or '*' emphasis delimiter runs whose
    matched opener-closer span crosses at least one unescaped '$' math boundary.
    Works on both single lines and space-joined soft-wrapped multi-line paragraphs.
    """
    # Remove leading bullet marker (* , - , + , 1. ) so '* ' list marker is not an emphasis run
    cleaned = _LIST_ITEM_START_RE.sub(lambda m: " " * len(m.group(0)), text, count=1)
    dollar_positions = [m.start() for m in _UNESCAPED_DOLLAR_RE.finditer(cleaned)]
    if not dollar_positions:
        return []

    def is_punct(ch: str) -> bool:
        return not ch.isalnum() and not ch.isspace()

    # Extract contiguous runs of unescaped '_' or '*'
    runs: List[Tuple[int, int, str, bool, bool]] = []
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        if ch in ("_", "*") and (i == 0 or cleaned[i - 1] != "\\"):
            j = i
            while j < n and cleaned[j] == ch:
                j += 1
            prev_c = cleaned[i - 1] if i > 0 else " "
            next_c = cleaned[j] if j < n else " "
            prev_space = prev_c.isspace()
            next_space = next_c.isspace()
            prev_punct = is_punct(prev_c)
            next_punct = is_punct(next_c)

            left_flanking = (not next_space) and ((not next_punct) or prev_space or prev_punct)
            right_flanking = (not prev_space) and ((not prev_punct) or next_space or next_punct)

            if ch == "_":
                can_open = left_flanking and ((not right_flanking) or prev_punct)
                can_close = right_flanking and ((not left_flanking) or next_punct)
            else:
                can_open = left_flanking
                can_close = right_flanking

            runs.append((i, j - i, ch, can_open, can_close))
            i = j
        else:
            i += 1

    # Stack-based CommonMark opener/closer pairing
    stack: List[Tuple[int, int, str, bool, bool]] = []
    collisions: List[Tuple[str, int, int]] = []
    for pos, length, ch, can_open, can_close in runs:
        matched_idx = -1
        if can_close:
            for s_idx in range(len(stack) - 1, -1, -1):
                o_pos, o_len, o_ch, o_open, o_close = stack[s_idx]
                if o_ch != ch:
                    continue
                # CommonMark §6.2 Rule 9/10 multiple-of-3 rule when one side can both open & close
                if (o_open and o_close) or (can_open and can_close):
                    if (o_len + length) % 3 == 0 and (o_len % 3 != 0 or length % 3 != 0):
                        continue
                matched_idx = s_idx
                break

        if matched_idx >= 0:
            o_pos, o_len, o_ch, _, _ = stack[matched_idx]
            del stack[matched_idx:]
            if any(o_pos < d < pos for d in dollar_positions):
                collisions.append((o_ch * min(o_len, length), o_pos, pos))
        elif can_open:
            stack.append((pos, length, ch, can_open, can_close))

    return collisions


def is_table_separator_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    cells = stripped.strip("|").split("|")
    return bool(cells) and all(_TABLE_SEP_CELL_RE.match(c) for c in cells)


def find_violations(text: str) -> Tuple[List[Tuple[int, str]], int]:
    """
    Audits Markdown text against all 22 GFM/KaTeX compliance rules.
    Returns (issues, total_math_expr_count).
    """
    lines = [raw.rstrip("\r\n") for raw in text.splitlines()]
    issues: List[Tuple[int, str]] = []
    math_expr_count = 0

    in_code_block = False
    code_fence_marker = ""
    in_math_block = False
    math_block_start_line = 0
    in_dollar_math_block = False
    dollar_block_start_line = 0
    dollar_block_lines: List[Tuple[int, str]] = []

    # Active soft-wrapped paragraph buffer: list of (line_num, line_no_code, line_no_code_no_url)
    para_buffer: List[Tuple[int, str, str]] = []

    def flush_paragraph() -> None:
        if not para_buffer:
            return
        start_ln = para_buffer[0][0]
        end_ln = para_buffer[-1][0]
        joined_no_url = " ".join(item[2] for item in para_buffer)

        # Multi-line Rule 2d: _...$..._ emphasis wrapping math across soft-wrapped lines
        if len(para_buffer) > 1 and "$" in joined_no_url:
            masked_para = _INLINE_MATH_RE.sub("$M$", joined_no_url)
            for m_u in re.finditer(
                r"(?<![A-Za-z0-9_\\])_(?!\s|_)(.+?)(?<!\s|_|\\)_(?![A-Za-z0-9_])", masked_para
            ):
                if "$M$" in m_u.group(1):
                    issues.append(
                        (
                            start_ln,
                            f"Rule 2: Underscore emphasis '_..._' wraps inline math across lines {start_ln}-{end_ln}",
                        )
                    )
                    break

        # Multi-line Rule 9: >= 2 inline $...$ spans with '_' across soft-wrapped paragraph
        if len(para_buffer) > 1:
            per_line_u_counts = [
                sum(1 for m in _INLINE_MATH_RE.finditer(item[2]) if "_" in m.group(1))
                for item in para_buffer
            ]
            total_u_spans = sum(per_line_u_counts)
            # Only emit multi-line diagnostic if not already caught on a single line
            if total_u_spans >= 2 and max(per_line_u_counts) < 2:
                issues.append(
                    (
                        start_ln,
                        f"Rule 9: {total_u_spans} inline math spans with '_' across soft-wrapped paragraph "
                        f"(lines {start_ln}-{end_ln})",
                    )
                )

        # Rule 19: CommonMark §6.2 flanking '_' / '*' cross-span collision across paragraph
        if len(para_buffer) > 1:
            single_line_had_collision = any(
                bool(detect_commonmark_cross_span_collisions(item[2])) for item in para_buffer
            )
            if not single_line_had_collision:
                para_collisions = detect_commonmark_cross_span_collisions(joined_no_url)
                for delim, _, _ in para_collisions:
                    issues.append(
                        (
                            start_ln,
                            f"Rule 19: Cross-span CommonMark '{delim}' emphasis collision across '$' "
                            f"in soft-wrapped paragraph (lines {start_ln}-{end_ln})",
                        )
                    )
                    break

        para_buffer.clear()

    for idx, line in enumerate(lines):
        line_num = idx + 1
        stripped = line.strip()

        # 1. Fenced code and ```math blocks
        fence_match = re.match(r"^(\s*)(`{3,}|~{3,})(.*)$", line)
        if fence_match and not in_dollar_math_block:
            indent_str, fence_chars, info_str = fence_match.groups()
            info_clean = info_str.strip()

            if not in_code_block and not in_math_block:
                flush_paragraph()
                if fence_chars.startswith("`") and info_clean == "math":
                    in_math_block = True
                    math_block_start_line = line_num
                    code_fence_marker = fence_chars
                    math_expr_count += 1
                    if len(indent_str) > 0:
                        issues.append((line_num, "Rule 8: Indented ```math block (must start at Column 0)"))
                    if idx > 0 and lines[idx - 1].strip() != "" and not lines[idx - 1].lstrip().startswith(">"):
                        issues.append((line_num, "Rule 8: Missing blank line before ```math block"))
                else:
                    in_code_block = True
                    code_fence_marker = fence_chars
                continue

            elif in_math_block and info_clean == "" and fence_chars.startswith(code_fence_marker[0]) and len(fence_chars) >= len(code_fence_marker):
                in_math_block = False
                if len(indent_str) > 0:
                    issues.append((line_num, "Rule 8: Indented closing ``` for math block (must start at Column 0)"))
                if idx + 1 < len(lines) and lines[idx + 1].strip() != "" and not lines[idx + 1].lstrip().startswith(">"):
                    issues.append((line_num, "Rule 8: Missing blank line after closing ``` of math block"))
                code_fence_marker = ""
                continue

            elif in_code_block and info_clean == "" and fence_chars.startswith(code_fence_marker[0]) and len(fence_chars) >= len(code_fence_marker):
                in_code_block = False
                code_fence_marker = ""
                continue

        # Inside regular code fence: skip math linting
        if in_code_block:
            continue

        # Inside ```math fence: run display-math checks
        if in_math_block:
            check_math_expression_rules(line, line_num, issues, is_display=True)
            continue

        # 2. Display math via $$...$$ (Column-0 block or single-line Column-0 $$...$$)
        if stripped == "$$":
            flush_paragraph()
            if not in_dollar_math_block:
                in_dollar_math_block = True
                dollar_block_start_line = line_num
                dollar_block_lines = []
                math_expr_count += 1
                if not line.startswith("$$") and not line.lstrip().startswith(">"):
                    issues.append((line_num, "Rule 8: Indented opening '$$' block (must start at Column 0)"))
                if idx > 0 and lines[idx - 1].strip() != "" and not lines[idx - 1].lstrip().startswith(">"):
                    issues.append((line_num, "Rule 8: Missing blank line before '$$' display math block"))
            else:
                in_dollar_math_block = False
                if not line.startswith("$$") and not line.lstrip().startswith(">"):
                    issues.append((line_num, "Rule 8: Indented closing '$$' block (must start at Column 0)"))
                if idx + 1 < len(lines) and lines[idx + 1].strip() != "" and not lines[idx + 1].lstrip().startswith(">"):
                    issues.append((line_num, "Rule 8: Missing blank line after '$$' display math block"))
                dollar_block_lines = []
            continue

        if in_dollar_math_block:
            dollar_block_lines.append((line_num, line))
            check_math_expression_rules(line, line_num, issues, is_display=True)
            continue

        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4 and stripped.count("$$") == 2:
            flush_paragraph()
            math_expr_count += 1
            if not line.startswith("$$") and not line.lstrip().startswith(">"):
                issues.append((line_num, "Rule 8: Indented single-line '$$...$$' block (must start at Column 0)"))
            if idx > 0 and lines[idx - 1].strip() != "" and not lines[idx - 1].lstrip().startswith(">"):
                issues.append((line_num, "Rule 8: Missing blank line before '$$...$$' display math"))
            if idx + 1 < len(lines) and lines[idx + 1].strip() != "" and not lines[idx + 1].lstrip().startswith(">"):
                issues.append((line_num, "Rule 8: Missing blank line after '$$...$$' display math"))
            check_math_expression_rules(stripped[2:-2], line_num, issues, is_display=True)
            continue

        # Blank line flushes active paragraph
        if stripped == "":
            flush_paragraph()
            continue

        # Rule 12: >= 4 spaces leading indent after blank line (unintended indented code block)
        if idx > 0 and lines[idx - 1].strip() == "" and line.startswith("    ") and not _LIST_ITEM_START_RE.match(line):
            issues.append(
                (line_num, "Rule 12: >=4 spaces leading indent after blank line (triggers indented code block)")
            )

        # Strip inline backtick code spans first (checking Rule 1 along the way)
        line_no_code, line_no_code_no_url = strip_inline_code_and_check_backtick_math(line, line_num, issues)

        # Mid-line $$ in prose or table
        if "$$" in line_no_code:
            issues.append(
                (line_num, "Rule 8: Mid-line '$$' delimiter in prose/table (use Column-0 ```math block or '$...$')")
            )

        # Structural block boundaries for paragraph segmentation
        is_table_row = stripped.startswith("|")
        is_heading = bool(re.match(r"^#{1,6}\s", stripped))
        is_hr = bool(re.match(r"^(?:[-*_]\s*){3,}$", stripped))
        is_blockquote = stripped.startswith(">")
        is_html_block = stripped.startswith("<") and not stripped.startswith("<http")
        is_new_list_item = bool(_LIST_ITEM_START_RE.match(line))

        if is_table_row or is_heading or is_hr or is_blockquote or is_html_block:
            flush_paragraph()
        elif is_new_list_item:
            flush_paragraph()
            para_buffer.append((line_num, line_no_code, line_no_code_no_url))
        else:
            para_buffer.append((line_num, line_no_code, line_no_code_no_url))

        # Rule 7: \hline anywhere outside normal code blocks
        if r"\hline" in line_no_code:
            issues.append((line_num, r"Rule 7: \hline in Markdown file (use native GFM tables)"))

        # Rule 10: List item starts directly with inline math before a title/label
        if re.match(r"^\s*(?:\d+[.)]|[-*+])\s+\$(?!\$)", line_no_code):
            issues.append((line_num, "Rule 10: List item begins directly with inline math before label"))

        # Rule 17: Inline $math$ inside Markdown link anchor text [...](...)
        if re.search(r"\[[^\]]*(?<!\\)\$[^\]]*\]\([^)]*\)", line_no_code):
            issues.append((line_num, "Rule 17: Inline '$math$' inside Markdown link anchor text (use Unicode)"))

        # Rule 5 (cell split check): Raw pipe '|' splitting '$' across table cells
        if is_table_row and not is_table_separator_row(line_no_code) and "$" in line_no_code:
            # Mask escaped '\|' only for cell boundary check? No: even '\|' inside math in GFM tables is forbidden by SKILL.md §2.B
            cells = line_no_code.split("|")[1:-1]
            for cell in cells:
                if len(_UNESCAPED_DOLLAR_RE.findall(cell)) % 2 != 0:
                    issues.append(
                        (line_num, r"Rule 5: Raw pipe '|' inside table math cell (use \mid or \lvert...\rvert)")
                    )
                    break

        # Rule 6: Unclosed / odd number of unescaped '$' delimiters on line
        dollar_count = len(_UNESCAPED_DOLLAR_RE.findall(line_no_code))
        if dollar_count % 2 != 0:
            issues.append((line_num, f"Rule 6: Unclosed/odd number of '$' delimiters on line ({dollar_count} found)"))

        # Rule 2: Bold / Italic / Underscore emphasis wrapping math + Table-row **bold** + $math$
        if "$" in line_no_code and "**" not in ("",) and not is_table_separator_row(line_no_code):
            bold_spans = re.findall(r"\*\*((?:(?!\*\*).)+)\*\*", line_no_code)
            if any("$" in b for b in bold_spans) or ("**" in line_no_code and line_no_code.count("**") % 2 != 0):
                issues.append((line_num, "Rule 2: Markdown '**bold**' wrapping '$' math delimiter"))
            elif is_table_row and "**" in line_no_code:
                issues.append(
                    (
                        line_num,
                        "Rule 2b: Table row combines '**bold**' with '$math$' "
                        "(SKILL.md §2.B: remove '**' in table rows containing math)",
                    )
                )

            # Mask inline math interiors as '$M$' to test outer *...* and _..._ emphasis cleanly
            masked_math = _INLINE_MATH_RE.sub("$M$", line_no_code_no_url)
            masked_no_bullet = _LIST_ITEM_START_RE.sub("", masked_math, count=1).replace("**", "BB")
            for m_star in re.finditer(r"\*(?!\s)([^*]+?)(?<!\s)\*", masked_no_bullet):
                if "$M$" in m_star.group(1):
                    issues.append((line_num, "Rule 2: Markdown '*italic*' wrapping '$' math delimiter"))
                    break
            for m_under in re.finditer(
                r"(?<![A-Za-z0-9_\\])_(?!\s|_)(.+?)(?<!\s|_|\\)_(?![A-Za-z0-9_])", masked_math
            ):
                if "$M$" in m_under.group(1):
                    issues.append((line_num, "Rule 2: Markdown '_italic_' emphasis wrapping '$' math delimiter"))
                    break

        # Rule 14: Outer parentheses ($...$) wrapping inline math with internal parentheses
        for m14 in re.finditer(r"\(\$([^$]+)\$\)", line_no_code):
            if "(" in m14.group(1) or ")" in m14.group(1):
                issues.append(
                    (line_num, "Rule 14: Parenthesized math '($...$)' contains internal parentheses (use '$(...)$')")
                )

        # Rule 16b on prose outside code spans & URLs (e.g. closing delimiter before '_' outside math)
        if "$" in line_no_code_no_url:
            prose_outside_math = _INLINE_MATH_RE.sub("MATH", line_no_code_no_url)
            for m16p in _CLOSING_PUNCT_SUB_RE.finditer(prose_outside_math):
                issues.append(
                    (line_num, f"Rule 16b: Closing brace/paren/bracket immediately followed by '_': '{m16p.group(0)}'")
                )

        # Rule 19: Hyphen immediately preceding inline math + single-line cross-span emphasis collision
        if re.search(r"[a-zA-Z0-9]-\$(?!\$)", line_no_code):
            issues.append((line_num, "Rule 19: Hyphen immediately preceding inline math (e.g. low-$x$)"))

        line_collisions = detect_commonmark_cross_span_collisions(line_no_code_no_url)
        for delim, o_pos, c_pos in line_collisions:
            issues.append(
                (
                    line_num,
                    f"Rule 19: Cross-span CommonMark '{delim}' emphasis collision across '$' "
                    f"(cols {o_pos + 1}..{c_pos + 1})",
                )
            )
            break

        # Inline math expression checks + single-line Rule 9
        if "$" in line_no_code and dollar_count % 2 == 0:
            math_spans = [m.group(1) for m in _INLINE_MATH_RE.finditer(line_no_code)]
            math_expr_count += len(math_spans)
            underscore_spans = [s for s in math_spans if "_" in s]
            if len(underscore_spans) >= 2:
                issues.append(
                    (line_num, f"Rule 9: {len(underscore_spans)} inline math spans with '_' on same line")
                )
            for span in math_spans:
                check_math_expression_rules(
                    span, line_num, issues, is_display=False, is_table_row=is_table_row
                )

    flush_paragraph()

    if in_math_block:
        issues.append((math_block_start_line, "Rule 6: Unclosed ```math display block at end of file"))
    if in_dollar_math_block:
        issues.append((dollar_block_start_line, "Rule 6: Unclosed '$$' display math block at end of file"))

    if math_expr_count >= 800:
        issues.append((0, f"Budget Rule: Total math expression count {math_expr_count} >= 800 budget target"))

    return issues, math_expr_count


def audit_file(filepath: str) -> int:
    print(f"Auditing GFM KaTeX compliance (all 22 rules) for: {filepath}")
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        return 1

    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    issues, math_expr_count = find_violations(text)

    print(f"Total math expressions: {math_expr_count} (Target < 800, GitHub limit ~1,000)")
    if not issues:
        print("PASS: 0 KaTeX/GFM compliance issues detected across all 22 rules!")
        return 0
    else:
        print(f"FAILED: {len(issues)} compliance issues detected:")
        for l_num, desc in issues:
            print(f"  Line {l_num}: {desc}")
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    targets = args if args else ["README.md", "docs/INTEGRATION_GUIDE.md"]
    rc = 0
    for target in targets:
        rc |= audit_file(target)
    return rc


if __name__ == "__main__":
    sys.exit(main())
