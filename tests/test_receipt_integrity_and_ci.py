"""
Receipt Integrity, Zero-Path-Leak, Sidecar Digest, Live Arena Parity & CI Gate Tests.

Wave 2 Track D (`ci-gatekeeper`) automated verification suite for Project DarkSnail:
1. Scans ALL `results/*.json` and `results/baselines/*.json` (plus pinned baseline docs)
   for zero local filesystem path leaks (`Users/`, `[A-Z]:\\`, `[A-Z]:/`, `/home/`, `/content/`).
2. Validates the unified Wave 2 pinned-receipt schema (`schema_version`, `benchmark_suite`,
   `git_commit`, `timestamp_utc`, `execution_tier`, `environment`, `protocol`, `results`,
   `summary`) across all Wave 2 receipts (`external_oracle_parity_receipts.json`,
   `sparse_attention_external_baselines.json`, `arc3_external_baselines_summary.json`,
   `verified_block_sparse_summary.json`, and `arc1_external_baselines_summary.json` when present).
3. Verifies `checkpoints/router_sidecars/SHA256SUMS.txt` against actual `.safetensors`
   files on disk and cross-checks live `sparse_route_arena_size()` (`796,096` B, `align=64`)
   against `results/bcm2712_cache_receipts.json` and `results/verified_block_sparse_summary.json`.
4. Verifies BCM2712 cache simulator L3 full `4096`-set reset fix (`scripts/verify_bcm2712_cache.py`)
   including sequential determinism and `--no-write` safety.
5. Verifies `importlib.metadata.version("arc-agi")` / `importlib.metadata.version("arcengine")`
   pinning (guarding against stale `arcengine.__version__ == "0.1.0"`) and ensures
   `scripts/benchmark_block_sparse_gemma4.py` contains no synthetic/hardcoded speedup formula.
6. Verifies `.github/workflows/ci.yml` gates and `docs/PINNED_EXTERNAL_BASELINES.md` GFM/KaTeX
   compliance (`0` violations under `scripts/audit_gfm_math.py`).
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import sys
import tokenize
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pytest

from darksnail.json_strict import (
    StrictJSONError,
    strict_json_loads,
    verify_source_span_provenance,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
SIDECAR_DIR = REPO_ROOT / "checkpoints" / "router_sidecars"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PINNED_DOC_PATH = REPO_ROOT / "docs" / "PINNED_EXTERNAL_BASELINES.md"

EXPECTED_ARENA_SIZE_BYTES = 796_096
EXPECTED_ARENA_ALIGN_BYTES = 64
EXPECTED_L3_SETS = 4096

# Matches local filesystem path leaks without false-positiving on URLs like https://
LOCAL_PATH_LEAK_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])Users[/\\]"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[/\\]"
    r"|(?<![A-Za-z0-9_])/home/"
    r"|(?<![A-Za-z0-9_])/content/)"
)

UNIFIED_RECEIPT_REQUIRED_KEYS: Tuple[str, ...] = (
    "schema_version",
    "benchmark_suite",
    "git_commit",
    "timestamp_utc",
    "execution_tier",
    "environment",
    "protocol",
    "results",
    "summary",
)

WAVE2_REQUIRED_RECEIPTS: Tuple[str, ...] = (
    "external_oracle_parity_receipts.json",
    "sparse_attention_external_baselines.json",
    "arc3_external_baselines_summary.json",
    "verified_block_sparse_summary.json",
)


def _iter_all_result_jsons() -> List[Path]:
    files: List[Path] = []
    if RESULTS_DIR.is_dir():
        files.extend(sorted(RESULTS_DIR.glob("*.json")))
        baselines_dir = RESULTS_DIR / "baselines"
        if baselines_dir.is_dir():
            files.extend(sorted(baselines_dir.glob("*.json")))
    return files


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_git_lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 512:
        return False
    head = path.read_bytes()[:64]
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def _find_nested_key(obj: Any, candidate_keys: Sequence[str]) -> Optional[Any]:
    """Recursively locate the first non-None value matching any candidate key (case-insensitive)."""
    wanted = {k.lower() for k in candidate_keys}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in wanted and v is not None:
                return v
        for v in obj.values():
            found = _find_nested_key(v, candidate_keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_nested_key(item, candidate_keys)
            if found is not None:
                return found
    return None


def _strip_comments_and_docstrings(source: str) -> str:
    """Return executable code tokens (excluding comments and module/func/class docstrings)."""
    tree = ast.parse(source)
    docstring_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                for ln in range(doc_node.lineno, (doc_node.end_lineno or doc_node.lineno) + 1):
                    docstring_lines.add(ln)

    parts: List[str] = []
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    for tok_type, tok_str, start, _end, _line in tokens:
        if tok_type == tokenize.COMMENT:
            continue
        if tok_type == tokenize.STRING and start[0] in docstring_lines:
            continue
        parts.append(tok_str)
    return " ".join(parts)


# ==============================================================================
# 1. Zero Local Path Leaks & JSON Integrity Across All Result Receipts
# ==============================================================================


def test_path_leak_regex_detector_self_check() -> None:
    """Verify leak regex catches all forbidden local path prefixes without URL false positives."""
    must_catch = [
        r'"path": "C:\Users\alice\darksnail\results\out.json"',
        r'"path": "C:\\Users\\alice\\darksnail\\results\\out.json"',
        '"path": "C:/Users/alice/darksnail/results/out.json"',
        '"path": "D:/work/file.py"',
        '"path": "/Users/alice/project/data.json"',
        '"path": "Users/alice/project/data.json"',
        '"path": "/home/runner/work/projectdarksnail/file.json"',
        '"path": "/content/drive/MyDrive/darksnail"',
    ]
    for sample in must_catch:
        assert LOCAL_PATH_LEAK_RE.search(sample) is not None, f"Leak regex missed: {sample}"

    must_allow = [
        '"url": "https://github.com/sneed-and-feed/projectdarksnail"',
        '"url": "https://arxiv.org/abs/2603.24621"',
        '"target_binary": "rust/darksnail_sparse_rs/target/release/darksnail_sparse_rs.dll"',
        '"model_id": "google/gemma-4-31B-it"',
        '"note": "Designed for end users/researchers running offline"',
    ]
    for sample in must_allow:
        assert LOCAL_PATH_LEAK_RE.search(sample) is None, f"Leak regex false-positived on: {sample}"


def test_zero_local_path_leaks_across_all_results_json() -> None:
    """Scan ALL results/*.json and results/baselines/*.json for valid JSON and zero local path leaks."""
    json_files = _iter_all_result_jsons()
    assert len(json_files) >= 10, f"Expected >= 10 JSON receipts under results/, found {len(json_files)}"

    leaks: List[str] = []
    for path in json_files:
        raw = path.read_text(encoding="utf-8")
        # Must parse as strict RFC-8259 JSON (no duplicate keys, no NaN/Infinity, bounded depth)
        strict_json_loads(raw)
        for m in LOCAL_PATH_LEAK_RE.finditer(raw):
            snippet = raw[max(0, m.start() - 25) : min(len(raw), m.end() + 35)].replace("\n", " ")
            leaks.append(f"{path.relative_to(REPO_ROOT)}: matched '{m.group(0)}' in ...{snippet}...")
            break

    assert not leaks, "Local filesystem path leak(s) found in results JSON receipts:\n" + "\n".join(leaks)


# ==============================================================================
# 2. Unified Wave 2 Pinned-Receipt Schema Validation
# ==============================================================================


@pytest.mark.parametrize("receipt_name", WAVE2_REQUIRED_RECEIPTS)
def test_wave2_receipt_unified_schema(receipt_name: str) -> None:
    """Validate the unified Wave 2 pinned-receipt schema across all Wave 2 receipts."""
    receipt_path = RESULTS_DIR / receipt_name
    assert receipt_path.is_file(), f"Required Wave 2 receipt missing: results/{receipt_name}"

    raw = receipt_path.read_text(encoding="utf-8")
    assert LOCAL_PATH_LEAK_RE.search(raw) is None, f"Local path leak found in results/{receipt_name}"
    data = strict_json_loads(raw)
    assert isinstance(data, dict), f"Receipt results/{receipt_name} root must be a JSON object"

    missing = [k for k in UNIFIED_RECEIPT_REQUIRED_KEYS if k not in data]
    assert not missing, f"Receipt results/{receipt_name} missing unified schema key(s): {missing}"

    for str_key in ("schema_version", "benchmark_suite", "git_commit", "timestamp_utc", "execution_tier"):
        val = data[str_key]
        assert isinstance(val, str) and val.strip(), (
            f"Receipt results/{receipt_name} field '{str_key}' must be a non-empty string, got {val!r}"
        )

    assert re.fullmatch(r"[0-9a-fA-F]{7,40}", data["git_commit"].strip()), (
        f"Receipt results/{receipt_name} git_commit must be a 7-40 char hex SHA, got {data['git_commit']!r}"
    )
    assert isinstance(data["environment"], dict) and len(data["environment"]) > 0
    assert isinstance(data["protocol"], dict) and len(data["protocol"]) > 0
    assert isinstance(data["results"], (dict, list)) and len(data["results"]) > 0
    assert isinstance(data["summary"], dict) and len(data["summary"]) > 0


def test_optional_arc1_wave2_receipt_schema_if_present() -> None:
    """If results/arc1_external_baselines_summary.json is present, validate its unified schema too."""
    receipt_path = RESULTS_DIR / "arc1_external_baselines_summary.json"
    if not receipt_path.is_file():
        return
    raw = receipt_path.read_text(encoding="utf-8")
    assert LOCAL_PATH_LEAK_RE.search(raw) is None, "Local path leak in arc1_external_baselines_summary.json"
    data = strict_json_loads(raw)
    missing = [k for k in UNIFIED_RECEIPT_REQUIRED_KEYS if k not in data]
    assert not missing, f"arc1_external_baselines_summary.json missing unified schema key(s): {missing}"


# ==============================================================================
# 3. Router Sidecar SHA-256 Integrity & Live SparseRouteArena Footprint Parity
# ==============================================================================


def test_router_sidecar_sha256sums_integrity() -> None:
    """Verify checkpoints/router_sidecars/SHA256SUMS.txt matches actual sidecar files on disk."""
    sums_path = SIDECAR_DIR / "SHA256SUMS.txt"
    assert sums_path.is_file(), "Missing checkpoints/router_sidecars/SHA256SUMS.txt"

    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 3, f"Expected >= 3 sidecar entries in SHA256SUMS.txt, found {len(lines)}"

    parsed_entries: Dict[str, str] = {}
    for ln in lines:
        m = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(\S+)", ln)
        assert m is not None, f"Malformed SHA256SUMS.txt line: {ln!r}"
        digest, fname = m.group(1).lower(), m.group(2)
        parsed_entries[fname] = digest

    expected_v5 = "gemma4_31b_router_v5_dec2026.safetensors"
    assert expected_v5 in parsed_entries, f"SHA256SUMS.txt missing required sidecar: {expected_v5}"

    verified_count = 0
    for fname, expected_digest in parsed_entries.items():
        fpath = SIDECAR_DIR / fname
        if not fpath.is_file() or _is_git_lfs_pointer(fpath):
            continue
        actual_digest = _sha256_file(fpath)
        assert actual_digest == expected_digest, (
            f"SHA-256 mismatch for {fname}: expected {expected_digest}, got {actual_digest}"
        )
        verified_count += 1

    assert verified_count >= 1, (
        "Expected at least one present router sidecar .safetensors file verified against SHA256SUMS.txt"
    )


def test_live_sparse_route_arena_matches_bcm2712_cache_receipt() -> None:
    """Cross-check live sparse_route_arena_size() (796,096 B, align=64) against bcm2712_cache_receipts.json."""
    from darksnail._sparse_native import CSparseRouteArena, find_or_build_sparse_cdylib

    require_native = os.environ.get("DARKSNAIL_REQUIRE_NATIVE", "0") == "1"
    lib = find_or_build_sparse_cdylib()
    if require_native:
        assert lib is not None, "DARKSNAIL_REQUIRE_NATIVE=1 set, but darksnail_sparse_rs cdylib failed to load"

    ctypes_size = ctypes.sizeof(CSparseRouteArena)
    assert ctypes_size == EXPECTED_ARENA_SIZE_BYTES, (
        f"ctypes.sizeof(CSparseRouteArena)={ctypes_size}, expected {EXPECTED_ARENA_SIZE_BYTES}"
    )

    if lib is not None:
        live_size = int(lib.sparse_route_arena_size())
        live_align = int(lib.sparse_route_arena_align())
        assert live_size == EXPECTED_ARENA_SIZE_BYTES, (
            f"live sparse_route_arena_size()={live_size}, expected {EXPECTED_ARENA_SIZE_BYTES}"
        )
        assert live_align == EXPECTED_ARENA_ALIGN_BYTES, (
            f"live sparse_route_arena_align()={live_align}, expected {EXPECTED_ARENA_ALIGN_BYTES}"
        )
        assert live_size == ctypes_size
    else:
        live_size = ctypes_size
        live_align = EXPECTED_ARENA_ALIGN_BYTES

    bcm_path = RESULTS_DIR / "bcm2712_cache_receipts.json"
    assert bcm_path.is_file(), "Missing results/bcm2712_cache_receipts.json"
    bcm = strict_json_loads(bcm_path.read_text(encoding="utf-8"))

    assert bcm["bcm2712_cache_geometry"]["l3"]["sets"] == EXPECTED_L3_SETS
    ds_arena = bcm["arenas"]["darksnail"]
    assert ds_arena["arena_size_bytes"] == live_size == EXPECTED_ARENA_SIZE_BYTES
    assert ds_arena["arena_alignment_bytes"] == live_align == EXPECTED_ARENA_ALIGN_BYTES
    assert ds_arena["l3"]["misses"] == EXPECTED_ARENA_SIZE_BYTES // 64
    assert ds_arena["allocator_static_audit"]["dynamic_allocations_detected"] == 0
    assert bcm["summary"]["overall_verification_status"] == "PASS"


def test_live_sparse_route_arena_matches_verified_block_sparse_summary() -> None:
    """Cross-check live sparse_route_arena_size() (796,096 B, align=64) against verified_block_sparse_summary.json."""
    from darksnail._sparse_native import CSparseRouteArena, find_or_build_sparse_cdylib

    lib = find_or_build_sparse_cdylib()
    live_size = int(lib.sparse_route_arena_size()) if lib is not None else ctypes.sizeof(CSparseRouteArena)
    live_align = int(lib.sparse_route_arena_align()) if lib is not None else EXPECTED_ARENA_ALIGN_BYTES
    assert live_size == EXPECTED_ARENA_SIZE_BYTES
    assert live_align == EXPECTED_ARENA_ALIGN_BYTES

    summary_path = RESULTS_DIR / "verified_block_sparse_summary.json"
    assert summary_path.is_file(), "Missing results/verified_block_sparse_summary.json"
    summary = strict_json_loads(summary_path.read_text(encoding="utf-8"))

    arena_audit = summary["sparse_route_arena_audit"]
    assert arena_audit["size_bytes"] == live_size == EXPECTED_ARENA_SIZE_BYTES, (
        f"verified_block_sparse_summary.json stale arena size: {arena_audit['size_bytes']} != {live_size}"
    )
    assert arena_audit["alignment_bytes"] == live_align == EXPECTED_ARENA_ALIGN_BYTES
    assert arena_audit["size_bytes"] < arena_audit["size_limit_bytes"]


# ==============================================================================
# 4. BCM2712 L3 4096-Set Reset Regression & --no-write Safety
# ==============================================================================


def test_bcm2712_l3_reset_covers_all_4096_sets_and_no_write(tmp_path: Path) -> None:
    """Verify scripts/verify_bcm2712_cache.py resets all 4096 L3 sets deterministically and supports --no-write."""
    script_path = REPO_ROOT / "scripts" / "verify_bcm2712_cache.py"
    src = script_path.read_text(encoding="utf-8")

    assert "for s in 0..4096" in src, "Bcm2712Hierarchy::reset must cover all 4096 L3 sets"
    assert "for s in 0..2048" not in src, "Stale 0..2048 L3 reset bug must not be present"
    assert "796160" not in src, "Stale 796160 SparseRouteArena footprint must not be present"

    # Import script module and test deterministic sequential runs + write_output=False
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import verify_bcm2712_cache as v_bcm

    size_b, align_b, _src = v_bcm.resolve_live_darksnail_arena_layout()
    assert size_b == EXPECTED_ARENA_SIZE_BYTES
    assert align_b == EXPECTED_ARENA_ALIGN_BYTES

    fake_out = tmp_path / "should_not_exist.json"
    rec1 = v_bcm.verify_bcm2712_cache(
        num_references=200_000,
        output_path=str(fake_out),
        spoke_filter="darksnail",
        write_output=False,
    )
    assert not fake_out.exists(), "write_output=False must not create output file"

    rec2 = v_bcm.verify_bcm2712_cache(
        num_references=200_000,
        output_path=str(fake_out),
        spoke_filter="darksnail",
        write_output=False,
    )
    a1 = rec1["arenas"]["darksnail"]
    a2 = rec2["arenas"]["darksnail"]
    assert a1["arena_size_bytes"] == EXPECTED_ARENA_SIZE_BYTES
    # Identical L1/L2/L3 counters prove full 4096-set L3 reset leaves zero stale state between calls
    assert a1["l1d"] == a2["l1d"]
    assert a1["l2"] == a2["l2"]
    assert a1["l3"] == a2["l3"]


# ==============================================================================
# 5. ARC Metadata Pinning & Zero Synthetic Speedup Formula
# ==============================================================================


def test_live_arc_metadata_versions_not_stale() -> None:
    """When arc-agi/arcengine are installed, verify importlib.metadata reports non-stale versions."""
    try:
        live_arc_agi = importlib.metadata.version("arc-agi")
        live_arcengine = importlib.metadata.version("arcengine")
    except importlib.metadata.PackageNotFoundError:
        # On Python 3.11 CI runners without arc-agi (>=3.12), receipt-level check below still runs.
        return

    assert re.match(r"^\d+\.\d+\.\d+", live_arc_agi), f"Unexpected arc-agi metadata version: {live_arc_agi!r}"
    assert re.match(r"^\d+\.\d+\.\d+", live_arcengine), f"Unexpected arcengine metadata version: {live_arcengine!r}"
    assert live_arcengine != "0.1.0", (
        "importlib.metadata.version('arcengine') unexpectedly returned stale '0.1.0'"
    )


def test_arc_metadata_version_pinning_and_receipt_alignment() -> None:
    """Verify results/arc3_external_baselines_summary.json pins arc-agi/arcengine via importlib.metadata."""
    arc3_receipt_path = RESULTS_DIR / "arc3_external_baselines_summary.json"
    assert arc3_receipt_path.is_file(), "Missing results/arc3_external_baselines_summary.json"
    arc3_receipt = strict_json_loads(arc3_receipt_path.read_text(encoding="utf-8"))

    env_block = arc3_receipt.get("environment", {})
    pinned_arc_agi = _find_nested_key(env_block, ("arc-agi", "arc_agi", "arc_agi_version"))
    pinned_arcengine = _find_nested_key(env_block, ("arcengine", "arcengine_version"))

    assert isinstance(pinned_arc_agi, str) and re.match(r"^\d+\.\d+\.\d+", pinned_arc_agi), (
        f"arc3_external_baselines_summary.json must pin arc-agi semver via importlib.metadata, got {pinned_arc_agi!r}"
    )
    assert isinstance(pinned_arcengine, str) and re.match(r"^\d+\.\d+\.\d+", pinned_arcengine), (
        f"arc3_external_baselines_summary.json must pin arcengine semver via importlib.metadata, got {pinned_arcengine!r}"
    )
    assert pinned_arcengine != "0.1.0", (
        "arcengine version '0.1.0' is the stale hardcoded arcengine.__version__; must pin via importlib.metadata.version('arcengine')"
    )

    # Also verify the ARC-3 evaluation script uses importlib.metadata.version
    eval_script = REPO_ROOT / "scripts" / "evaluate_arc3_external_baselines.py"
    assert eval_script.is_file(), "Missing scripts/evaluate_arc3_external_baselines.py"
    eval_src = eval_script.read_text(encoding="utf-8")
    assert "importlib.metadata" in eval_src or "from importlib import metadata" in eval_src, (
        "scripts/evaluate_arc3_external_baselines.py must pin versions with importlib.metadata"
    )

    # When installed in the active Python environment, cross-check live metadata versions
    try:
        live_arc_agi = importlib.metadata.version("arc-agi")
        live_arcengine = importlib.metadata.version("arcengine")
    except importlib.metadata.PackageNotFoundError:
        live_arc_agi = None
        live_arcengine = None

    if live_arc_agi is not None and live_arcengine is not None:
        assert live_arcengine != "0.1.0"
        assert pinned_arc_agi == live_arc_agi, (
            f"Pinned arc-agi ({pinned_arc_agi}) != installed importlib.metadata.version('arc-agi') ({live_arc_agi})"
        )
        assert pinned_arcengine == live_arcengine, (
            f"Pinned arcengine ({pinned_arcengine}) != installed importlib.metadata.version('arcengine') ({live_arcengine})"
        )


def test_no_synthetic_speedup_formula_in_benchmark_block_sparse_gemma4() -> None:
    """Verify scripts/benchmark_block_sparse_gemma4.py uses real wall-clock timings, not analytical speedup."""
    bench_path = REPO_ROOT / "scripts" / "benchmark_block_sparse_gemma4.py"
    assert bench_path.is_file()
    raw_src = bench_path.read_text(encoding="utf-8")
    exec_tokens = _strip_comments_and_docstrings(raw_src)

    # Reject the removed analytical fake speedup formula (lines 336-338 of legacy script)
    assert "ideal_speedup" not in exec_tokens, (
        "Synthetic 'ideal_speedup' formula found in scripts/benchmark_block_sparse_gemma4.py"
    )
    assert not re.search(r"\*\s*0\.72\b", exec_tokens), (
        "Hardcoded '* 0.72' analytical speedup multiplier found in scripts/benchmark_block_sparse_gemma4.py"
    )
    assert "202368" not in exec_tokens, (
        "Stale 202368 SparseRouteArena size found in scripts/benchmark_block_sparse_gemma4.py"
    )

    # Require genuine high-resolution wall-clock timing
    assert ("perf_counter_ns" in exec_tokens) or ("perf_counter" in exec_tokens), (
        "scripts/benchmark_block_sparse_gemma4.py must measure real wall-clock time via time.perf_counter_ns"
    )


# ==============================================================================
# 6. CI Workflow & Documentation Compliance Gates
# ==============================================================================


def test_ci_workflow_contains_wave2_gates() -> None:
    """Verify .github/workflows/ci.yml installs scipy/networkx and enforces all Wave 2 gates."""
    assert CI_WORKFLOW_PATH.is_file(), "Missing .github/workflows/ci.yml"
    ci_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")

    required_snippets = [
        "scipy",
        "networkx",
        "scripts/verify_block_bridge_theorems.py",
        "DARKSNAIL_REQUIRE_NATIVE",
        "cargo build --release",
        "--no-write",
        "--smoke",
        "scripts/benchmark_external_oracles.py",
        "scripts/benchmark_sparse_attention_baselines.py",
        "tests/test_receipt_integrity_and_ci.py",
        "docs/PINNED_EXTERNAL_BASELINES.md",
    ]
    missing = [s for s in required_snippets if s not in ci_text]
    assert not missing, f".github/workflows/ci.yml missing required Wave 2 gate(s): {missing}"


def test_pinned_external_baselines_doc_gfm_math_and_zero_leaks() -> None:
    """Verify docs/PINNED_EXTERNAL_BASELINES.md passes 22-rule GFM/KaTeX audit with 0 violations, 0 leaks, and 0 Pending slots."""
    assert PINNED_DOC_PATH.is_file(), "Missing docs/PINNED_EXTERNAL_BASELINES.md"
    doc_text = PINNED_DOC_PATH.read_text(encoding="utf-8")
    assert LOCAL_PATH_LEAK_RE.search(doc_text) is None, "Local filesystem path leak in docs/PINNED_EXTERNAL_BASELINES.md"
    assert "Pending" not in doc_text, "Unfilled 'Pending' placeholder found in docs/PINNED_EXTERNAL_BASELINES.md"

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_gfm_math

    rc = audit_gfm_math.audit_file(str(PINNED_DOC_PATH))
    assert rc == 0, "docs/PINNED_EXTERNAL_BASELINES.md failed scripts/audit_gfm_math.py compliance check"


# ==============================================================================
# 7. Strict RFC-8259 JSON Loader & Source-Span Provenance Checker Gates
# ==============================================================================


def test_strict_json_loads_rejects_rfc8259_violations() -> None:
    """Verify strict_json_loads rejects duplicate keys, NaN/Infinity, excess nesting, and BOM."""
    assert strict_json_loads('{"a": 1, "b": [2, 3], "c": {"d": true}}') == {
        "a": 1,
        "b": [2, 3],
        "c": {"d": True},
    }

    # Duplicate keys (top-level and nested)
    with pytest.raises(StrictJSONError, match="Duplicate"):
        strict_json_loads('{"k": 1, "k": 2}')
    with pytest.raises(StrictJSONError, match="Duplicate"):
        strict_json_loads('{"outer": {"dup": true, "dup": false}}')

    # Non-RFC-8259 IEEE constants
    for bad_const in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '[1, NaN]'):
        with pytest.raises(StrictJSONError, match="constant"):
            strict_json_loads(bad_const)

    # Excess nesting depth (including pathological stack-bomb depth without RecursionError)
    deep_ok = "[" * 8 + "1" + "]" * 8
    assert strict_json_loads(deep_ok, max_depth=8) is not None
    with pytest.raises(StrictJSONError, match="nesting depth"):
        strict_json_loads("[" * 9 + "1" + "]" * 9, max_depth=8)
    with pytest.raises(StrictJSONError, match="nesting depth"):
        strict_json_loads("[" * 5000 + "1" + "]" * 5000, max_depth=64)

    # Braces inside string literals must NOT inflate nesting depth
    quoted_braces = '{"msg": "{{{{[[[[}}}}]]]]"}'
    assert strict_json_loads(quoted_braces, max_depth=1)["msg"] == "{{{{[[[[}}}}]]]]"

    # Reject raw UTF-8 BOM by default
    with pytest.raises(StrictJSONError, match="BOM"):
        strict_json_loads('\ufeff{"ok": true}')


def test_verify_source_span_provenance_literal_and_offsets() -> None:
    """Verify literal verbatim source-span provenance checking (both search and offset modes)."""
    from darksnail.longbench import verify_extractive_answer_provenance

    doc = (
        "The primary coordinate system used for the manifold calculation is spherical coordinates. "
        "The secret operative passcode is 'KRAKEN-7729'."
    )
    span = "spherical coordinates"
    res = verify_source_span_provenance(doc, span)
    assert res["verified"] is True
    assert res["occurrences"] == 1
    assert doc[res["start"] : res["end"]] == span
    assert len(res["source_sha256"]) == 64 and len(res["span_sha256"]) == 64

    # Explicit offset match and mismatch
    res_ok = verify_source_span_provenance(doc, span, start=res["start"], end=res["end"])
    assert res_ok["verified"] is True and res_ok["reason"] == "ok"

    res_bad_off = verify_source_span_provenance(doc, span, start=res["start"] + 1, end=res["end"])
    assert res_bad_off["verified"] is False and res_bad_off["reason"] == "offset_slice_mismatch"

    # Paraphrased / hallucinated span MUST NOT verify
    res_halluc = verify_source_span_provenance(doc, "cylindrical coordinates")
    assert res_halluc["verified"] is False and res_halluc["occurrences"] == 0

    # LongBench helper strips thinking traces before literal provenance check
    res_lb = verify_extractive_answer_provenance(
        doc, "<think>checking context...</think>\nspherical coordinates\nextra explanation"
    )
    assert res_lb["verified"] is True
    assert res_lb["actual_slice"] == "spherical coordinates"
