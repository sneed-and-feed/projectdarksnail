"""Automated validation suite for Project DarkSnail Dec-2026 Colab notebooks.

Validates:
  1. JSON & nbformat v4 structure of both `darksnail_dec2026_research_colab.ipynb`
     and `darksnail_bridge_aware_r5_colab.ipynb`.
  2. Python `ast.parse` syntax validity of every code cell (stripping IPython magics).
  3. Zero hardcoded ARC-3 game IDs, zero forbidden dataset directory strings, and zero
     hard top-level sibling-repo imports in `darksnail_dec2026_research_colab.ipynb`.
  4. Surgical Cell 7 fix in `darksnail_bridge_aware_r5_colab.ipynb` (`OVERWRITE_SIDECAR`,
     warmup precedence fix, and held-out QASPER `train` calibration instead of `test[:8]`).
  5. Exact static resolution of every `from darksnail...`, `from ultrametric...`,
     `from llama_surgery...`, and `from scripts...` import against live repo modules.
  6. Exact `inspect.signature` keyword-argument validation for key Dec-2026 API calls.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pytest

from scripts.evaluate_darksnail_arc3 import PUBLIC_25_GAME_IDS

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_DEC2026 = REPO_ROOT / "notebooks" / "darksnail_dec2026_research_colab.ipynb"
NB_BRIDGE_R5 = REPO_ROOT / "notebooks" / "darksnail_bridge_aware_r5_colab.ipynb"

INTERNAL_PREFIXES = ("darksnail", "ultrametric", "llama_surgery", "scripts")
SIBLING_REPOS = ("fortchuck", "triad_core", "robosnail", "stylo", "toposnail")


def _load_nb(path: Path) -> Dict[str, Any]:
    assert path.exists(), f"Notebook missing: {path}"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _strip_ipython_magics(src: str) -> str:
    """Strips `%magic`, `%%cellmagic`, and `!shell` lines while preserving line count."""
    lines = src.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return "\n".join("# " + ln for ln in lines)
    cleaned: List[str] = []
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned.append("# " + ln)
        else:
            cleaned.append(ln)
    return "\n".join(cleaned)


def _iter_code_cells(nb: Dict[str, Any]) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            raw = cell.get("source", [])
            src = "".join(raw) if isinstance(raw, list) else str(raw)
            out.append((idx, src))
    return out


def _full_notebook_text(nb: Dict[str, Any]) -> str:
    chunks: List[str] = []
    for cell in nb["cells"]:
        raw = cell.get("source", [])
        chunks.append("".join(raw) if isinstance(raw, list) else str(raw))
    return "\n".join(chunks)


@pytest.mark.parametrize("nb_path", [NB_DEC2026, NB_BRIDGE_R5])
def test_notebook_json_and_nbformat_structure(nb_path: Path) -> None:
    nb = _load_nb(nb_path)
    assert nb.get("nbformat") == 4, f"Expected nbformat 4 in {nb_path.name}"
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 0
    assert isinstance(nb.get("metadata"), dict)
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 5

    code_count = 0
    md_count = 0
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        assert ctype in {"code", "markdown", "raw"}, f"Invalid cell_type {ctype!r} at cell {idx}"
        assert isinstance(cell.get("metadata"), dict), f"Missing metadata dict at cell {idx}"
        src = cell.get("source")
        assert isinstance(src, (list, str)), f"Invalid source at cell {idx}"
        if isinstance(src, list):
            assert all(isinstance(line, str) for line in src), f"Non-string line at cell {idx}"
        if ctype == "code":
            code_count += 1
            assert "outputs" in cell and isinstance(cell["outputs"], list)
            assert "execution_count" in cell
        elif ctype == "markdown":
            md_count += 1

    assert code_count >= 5 and md_count >= 3


@pytest.mark.parametrize("nb_path", [NB_DEC2026, NB_BRIDGE_R5])
def test_every_code_cell_ast_parses(nb_path: Path) -> None:
    nb = _load_nb(nb_path)
    code_cells = _iter_code_cells(nb)
    assert len(code_cells) > 0
    for cell_idx, src in code_cells:
        cleaned = _strip_ipython_magics(src)
        try:
            ast.parse(cleaned, filename=f"{nb_path.name}#cell_{cell_idx}")
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in {nb_path.name} cell {cell_idx}: {exc}")


@pytest.mark.parametrize("nb_path", [NB_DEC2026, NB_BRIDGE_R5])
def test_internal_imports_resolve_against_repo_modules(nb_path: Path) -> None:
    nb = _load_nb(nb_path)
    checked_symbols: Set[Tuple[str, str]] = set()

    for cell_idx, src in _iter_code_cells(nb):
        tree = ast.parse(_strip_ipython_magics(src), filename=f"{nb_path.name}#cell_{cell_idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                if top_pkg not in INTERNAL_PREFIXES:
                    continue
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    assert hasattr(mod, alias.name), (
                        f"Unresolved import in {nb_path.name} cell {cell_idx}: "
                        f"`from {node.module} import {alias.name}`"
                    )
                    checked_symbols.add((node.module, alias.name))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    if top_pkg in INTERNAL_PREFIXES:
                        importlib.import_module(alias.name)
                        checked_symbols.add((alias.name, "<module>"))

    assert len(checked_symbols) >= 15, f"Expected >= 15 resolved internal imports in {nb_path.name}"


def test_bridge_aware_r5_cell7_surgical_fix() -> None:
    nb = _load_nb(NB_BRIDGE_R5)
    code_cells = _iter_code_cells(nb)
    cell7_candidates = [src for _, src in code_cells if "GEMMA4_SIDECAR_PATH" in src]
    assert len(cell7_candidates) == 1, "Expected exactly one Cell 7 with GEMMA4_SIDECAR_PATH"
    cell7 = cell7_candidates[0]

    # 1. OVERWRITE_SIDECAR introduced and defaults True when RUN_KL_ROUTER_WARMUP is True
    assert "OVERWRITE_SIDECAR" in cell7
    assert "OVERWRITE_SIDECAR = True if RUN_KL_ROUTER_WARMUP else False" in cell7

    # 2. Precedence bug eliminated: `if os.path.exists(GEMMA4_SIDECAR_PATH):` must NOT precede `elif RUN_KL_ROUTER_WARMUP:`
    assert not re.search(
        r"if\s+os\.path\.exists\s*\(\s*GEMMA4_SIDECAR_PATH\s*\)\s*:[\s\S]*?elif\s+RUN_KL_ROUTER_WARMUP\s*:",
        cell7,
    ), "Legacy os.path.exists precedence bug still present in Cell 7!"
    assert "should_run_warmup" in cell7
    assert "if should_run_warmup:" in cell7

    # 3. Calibration switched away from LongBench test[:8] to held-out QASPER train split (datasets >= 4.0 safe)
    assert "load_qasper_dataset()[:8]" not in cell7, "Cell 7 must never calibrate on QASPER test[:8]!"
    assert 'load_dataset("allenai/qasper", split="train")' not in cell7, (
        "Bare allenai/qasper script loader crashes under datasets >= 4.0; use parquet + AllenAI tarball fallback."
    )
    assert "refs/convert/parquet" in cell7
    assert "qasper-train-dev-v0.3.tgz" in cell7
    assert "bridge_aware_warmup_executed" in cell7


def test_dec2026_notebook_integrity_and_portability() -> None:
    nb = _load_nb(NB_DEC2026)
    full_text = _full_notebook_text(nb)

    # 1. Zero hardcoded ARC-3 game IDs anywhere in the Dec-2026 notebook
    for gid in PUBLIC_25_GAME_IDS:
        assert not re.search(rf"\b{re.escape(gid)}\b", full_text, flags=re.IGNORECASE), (
            f"Hardcoded ARC-3 game ID {gid!r} found in {NB_DEC2026.name}!"
        )

    # 2. Zero forbidden local environment/dataset directory references
    forbidden_env = "environment" + "_files"
    forbidden_data = "da" + "ta/"
    assert forbidden_env not in full_text, f"Forbidden reference {forbidden_env!r} found in {NB_DEC2026.name}"
    assert forbidden_data not in full_text, f"Forbidden reference {forbidden_data!r} found in {NB_DEC2026.name}"

    # 3. Zero hard top-level imports of local sibling repositories
    for cell_idx, src in _iter_code_cells(nb):
        tree = ast.parse(_strip_ipython_magics(src), filename=f"{NB_DEC2026.name}#cell_{cell_idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in SIBLING_REPOS, (
                        f"Hard sibling-repo import {alias.name!r} in cell {cell_idx}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in SIBLING_REPOS, (
                    f"Hard sibling-repo import {node.module!r} in cell {cell_idx}"
                )


def test_dec2026_notebook_sections_and_required_features() -> None:
    nb = _load_nb(NB_DEC2026)
    full_text = _full_notebook_text(nb)

    required_markers = [
        "Section 0",
        "Section 1",
        "Section 2",
        "Section 3",
        "Section 4",
        "research/arxiv-dec2026-upgrades",
        "google/gemma-4-31B-it",
        "OVERWRITE_SIDECAR",
        "refs/convert/parquet",
        "qasper-train-dev-v0.3.tgz",
        "gemma4_31b_router_v5_dec2026.safetensors",
        'optimizer_type="stiefel_adamw"',
        "use_sas_loss=True",
        "diagnose_blind_heads_ig",
        "set_blind_kv_heads",
        'attention_backend="block_sparse"',
        "max_ctx=6000",
        "max_ctx=16384",
        'prompt_style="symmetric"',
        "enable_thinking=True",
        "WagnerAnswerabilityProbe",
        "scripts/evaluate_darksnail_arc3.py",
        "symbolic_offline",
        "multimodal",
        "darksnail_dec2026_bundle_",
        "RUN_FROZEN_KV_TRACE_CAPTURE",
        "KV_TRACE_LAYERS",
        "KV_TRACE_NIAH_DEPTHS",
        "KV_TRACE_NIAH_LEN",
        "KV_TRACE_NUM_QASPER",
        "KV_TRACE_QASPER_MAX_CTX",
        "RUN_LIVE_KV_TRACE_EXTERNAL_BASELINES",
        "KV_TRACE_OUTPUT_DIR",
        "CELL 2.4:",
        "capture_gemma4_live_traces",
        "sparse_attention_external_baselines_gemma4_live.json",
        "darksnail_dec2026_kv_traces_",
        "frozen_kv_trace_safetensors",
    ]
    for marker in required_markers:
        assert marker in full_text, f"Missing required feature marker {marker!r} in {NB_DEC2026.name}"


def test_dec2026_notebook_api_call_kwargs_match_live_signatures() -> None:
    """Statically verify every keyword argument passed to key DarkSnail APIs is valid."""
    from darksnail.arc3 import compute_first_betti_cavities, solve_gfq_linear_system
    from darksnail.arc3_system2 import (
        StiefelCallosalAligner,
        build_measured_guessed_briefing,
        extract_grid_components,
        render_annotated_blueprint,
    )
    from darksnail.gemma4 import (
        diagnose_blind_heads_ig,
        prepare_darksnail_gemma4_model,
        warmup_gemma4_routers_kl,
    )
    from darksnail.longbench import (
        build_qasper_prompt_ids,
        evaluate_qasper_comparison,
        set_long_context_condition,
    )
    from scripts.benchmark_sparse_attention_baselines import run_benchmark
    from scripts.capture_gemma4_kv_trace import capture_gemma4_live_traces
    from scripts.evaluate_darksnail_arc3 import evaluate_condition
    from ultrametric.block_sparse_kernel import (
        block_sparse_gemma4_prefill,
        span_shielded_gemma4_decode,
    )

    api_map = {
        "prepare_darksnail_gemma4_model": prepare_darksnail_gemma4_model,
        "warmup_gemma4_routers_kl": warmup_gemma4_routers_kl,
        "diagnose_blind_heads_ig": diagnose_blind_heads_ig,
        "build_qasper_prompt_ids": build_qasper_prompt_ids,
        "evaluate_qasper_comparison": evaluate_qasper_comparison,
        "set_long_context_condition": set_long_context_condition,
        "block_sparse_gemma4_prefill": block_sparse_gemma4_prefill,
        "span_shielded_gemma4_decode": span_shielded_gemma4_decode,
        "evaluate_condition": evaluate_condition,
        "capture_gemma4_live_traces": capture_gemma4_live_traces,
        "run_benchmark": run_benchmark,
        "build_measured_guessed_briefing": build_measured_guessed_briefing,
        "render_annotated_blueprint": render_annotated_blueprint,
        "StiefelCallosalAligner": StiefelCallosalAligner,
        "extract_grid_components": extract_grid_components,
        "compute_first_betti_cavities": compute_first_betti_cavities,
        "solve_gfq_linear_system": solve_gfq_linear_system,
    }

    nb = _load_nb(NB_DEC2026)
    verified_calls: Set[str] = set()

    for cell_idx, src in _iter_code_cells(nb):
        tree = ast.parse(_strip_ipython_magics(src), filename=f"{NB_DEC2026.name}#cell_{cell_idx}")
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = node.func.id if isinstance(node.func, ast.Name) else None
            if func_name not in api_map:
                continue
            sig = inspect.signature(api_map[func_name])
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            valid_params = set(sig.parameters.keys())
            for kw in node.keywords:
                if kw.arg is None:
                    continue
                if not accepts_var_kw:
                    assert kw.arg in valid_params, (
                        f"Invalid kwarg `{kw.arg}` passed to `{func_name}` in cell {cell_idx}; "
                        f"valid params: {sorted(valid_params)}"
                    )
            verified_calls.add(func_name)

    assert verified_calls == set(api_map.keys()), (
        f"Expected all key APIs to be exercised in {NB_DEC2026.name}; missing: "
        f"{sorted(set(api_map.keys()) - verified_calls)}"
    )


def test_dec2026_notebook_cell24_kv_trace_integration_contract() -> None:
    """Verify Cell 2.4 in-process Frozen-KV-Trace capture placement, no-reload reuse, and Cell 4.1 packaging."""
    nb = _load_nb(NB_DEC2026)
    cells = nb["cells"]
    idx_23 = next(i for i, c in enumerate(cells) if "CELL 2.3:" in "".join(c.get("source", [])))
    idx_24 = next(i for i, c in enumerate(cells) if "CELL 2.4:" in "".join(c.get("source", [])))
    idx_sec3 = next(i for i, c in enumerate(cells) if "## Section 3" in "".join(c.get("source", [])))
    idx_41 = next(i for i, c in enumerate(cells) if "CELL 4.1:" in "".join(c.get("source", [])))

    assert idx_23 < idx_24 < idx_sec3 < idx_41, (
        f"Expected Cell 2.4 between Cell 2.3 and Section 3 (got 2.3={idx_23}, 2.4={idx_24}, sec3={idx_sec3}, 4.1={idx_41})"
    )

    c24 = "".join(cells[idx_24]["source"])
    assert "from_pretrained" not in c24, "Cell 2.4 must reuse already-loaded lh_model without reloading 62 GB weights!"
    assert "lh_model" in c24 and "tokenizer" in c24
    assert "RUN_FROZEN_KV_TRACE_CAPTURE" in c24
    assert "RUN_LIVE_KV_TRACE_EXTERNAL_BASELINES" in c24
    assert "capture_gemma4_live_traces(" in c24
    assert "run_benchmark(" in c24
    assert "DRIVE_OUTPUT_DIR" in c24 and "ENABLE_DRIVE_BACKUP" in c24

    c41 = "".join(cells[idx_41]["source"])
    assert "LIVE_KV_TRACE_BASELINES_PATH" in c41
    assert "KV_TRACE_OUTPUT_DIR" in c41
    assert "PACKAGE_KV_TRACE_SAFETENSORS_ZIP" in c41
    assert "frozen_kv_trace_safetensors" in c41

