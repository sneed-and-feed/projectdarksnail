# SPDX-License-Identifier: CC0-1.0
"""
Targeted Verification Suite for DarkSnail Hub P0 Fixes & Cross-Repo Bridges:
  1. darksnail_sparse_rs CC0-1.0 license alignment & C99/C++11 header surface.
  2. antenna.py & gemma4.py -> fortchuck.project_linear_box argument order, tuple
     unpacking, < 1e-12 float64 parity vs PyTorch bisection, and zero silent fallback.
  3. darksnail_sparse_rs arena-backed C-ABI (`apply_darksnail_block_bridge_arena_i32`),
     O(S log K) span-shield heap parity (including ties and chunked shield_k > 96).
  4. Pure-NumPy zero-PyTorch `darksnail.debias` (`debias_anisotropic_cone_np` fit/transform)
     standalone zero-torch subprocess verification and parity vs `AllButTheTopGramHook`.
  5. Clean-room Hopcroft/Moore DFA minimization (`minimize_fsa_hopcroft`) + BFS equivalence
     certificate (`verify_fsa_equivalence_bfs`) integrated into `TropicalStateLatchSheaf`,
     measuring exact state/rule reduction and verifying zero tropical path regression.
  6. Clean-room strict RFC-8259 JSON loader (`strict_json_loads`) and literal source-span
     provenance verification wired into `darksnail.longbench`.
"""

from __future__ import annotations

import ctypes
import importlib.util
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Tuple

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_local_fortchuck() -> Any:
    """Import fortchuck from installed environment or sibling ../fortchuck/python."""
    try:
        import fortchuck  # type: ignore[import-not-found]
        return fortchuck
    except ImportError:
        sibling_py = REPO_ROOT.parent / "fortchuck" / "python"
        if sibling_py.is_dir():
            if str(sibling_py) not in sys.path:
                sys.path.insert(0, str(sibling_py))
            import fortchuck  # type: ignore[import-not-found]
            return fortchuck
        pytest.skip("fortchuck not installed and sibling ../fortchuck/python not present")


# ==============================================================================
# 1. License & C-ABI Header Surface
# ==============================================================================


def test_darksnail_sparse_rs_license_cc0_and_c_header() -> None:
    cargo_toml = (REPO_ROOT / "rust" / "darksnail_sparse_rs" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'license = "CC0-1.0"' in cargo_toml
    assert 'license = "MIT"' not in cargo_toml

    header_path = REPO_ROOT / "rust" / "darksnail_sparse_rs" / "include" / "darksnail_sparse.h"
    assert header_path.is_file(), "Missing rust/darksnail_sparse_rs/include/darksnail_sparse.h"
    header = header_path.read_text(encoding="utf-8")
    assert "CC0-1.0" in header
    assert "796096" in header
    for sym in (
        "sparse_route_arena_size",
        "sparse_route_arena_align",
        "sparse_route_arena_init",
        "apply_morse_mad_gate_f32",
        "compute_knope_beltrami_salience_f32",
        "apply_darksnail_block_bridge_i32",
        "apply_darksnail_block_bridge_arena_i32",
        "benchmark_block_bridge_inplace",
    ):
        assert sym in header, f"Missing C-ABI symbol {sym} in darksnail_sparse.h"


# ==============================================================================
# 2. P0 antenna.py & gemma4.py -> fortchuck Exact Parity (< 1e-12) & No Fallback
# ==============================================================================


class TestFortchuckSimplexBoxParity:
    def test_antenna_project_simplex_box_uses_fortchuck_without_fallback_and_matches_bisection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fortchuck = _load_local_fortchuck()
        import darksnail.antenna as antenna

        calls: List[Tuple[int, float]] = []
        real_proj = fortchuck.project_linear_box

        class _FortchuckSpy:
            @staticmethod
            def project_linear_box(z, lower, upper, a, b, *, copy=True):
                out, nu = real_proj(z, lower, upper, a, b, copy=copy)
                calls.append((int(len(z)), float(b)))
                return out, nu

        rng = np.random.default_rng(20261209)
        test_cases = [
            (rng.standard_normal(16), 0.0, 1.0, 1.0),
            (rng.standard_normal(32) * 5.0, 0.01, 0.25, 2.3),
            (np.array([0.2, 0.8, 0.5, -0.3, 1.7], dtype=np.float64), 0.0, 0.6, 1.0),
            (np.array([-100.0, 100.0, 0.0, 12.5, -7.25], dtype=np.float64), 0.0, 1.0, 1.0),
            (np.array([4.2], dtype=np.float64), 0.0, 1.0, 1.0),
            (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), 0.25, 1.0, 1.0),  # all lower bound
            (np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), 0.0, 0.25, 1.0),  # all upper bound
        ]

        for z_arr, lo, hi, target_sum in test_cases:
            z_t = torch.from_numpy(z_arr.copy()).to(torch.float64)

            # Reference: pure PyTorch bisection fallback (_fortchuck = None)
            monkeypatch.setattr(antenna, "_fortchuck", None)
            w_bisect = antenna.project_simplex_box(z_t, lower=lo, upper=hi, target_sum=target_sum)

            # Active fortchuck path with fallback-poison guard on torch.clamp
            monkeypatch.setattr(antenna, "_fortchuck", _FortchuckSpy)
            before_calls = len(calls)

            def _forbid_fallback(*_args, **_kwargs):
                raise AssertionError("antenna.project_simplex_box silently fell back to PyTorch bisection!")

            monkeypatch.setattr(torch, "clamp", _forbid_fallback)
            w_fc = antenna.project_simplex_box(z_t, lower=lo, upper=hi, target_sum=target_sum)
            monkeypatch.undo()

            assert len(calls) == before_calls + 1, "fortchuck.project_linear_box was not called"
            assert w_fc.dtype == torch.float64
            max_err = float((w_fc - w_bisect).abs().max().item())
            assert max_err < 1e-12, f"Parity error {max_err:.3e} >= 1e-12 for lo={lo}, hi={hi}, b={target_sum}"
            assert abs(float(w_fc.sum().item()) - target_sum) < 1e-12
            assert float(w_fc.min().item()) >= lo - 1e-12
            assert float(w_fc.max().item()) <= hi + 1e-12

    def test_gemma4_project_simplex_box_uses_fortchuck_without_fallback_and_matches_bisection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fortchuck = _load_local_fortchuck()
        import darksnail.gemma4 as g4

        rng = np.random.default_rng(20261210)
        v_np = rng.standard_normal(24).astype(np.float64)
        v_t = torch.from_numpy(v_np.copy())

        # Reference via pure PyTorch bisection (temporarily hide fortchuck.project_linear_box)
        real_proj = fortchuck.project_linear_box
        monkeypatch.delattr(fortchuck, "project_linear_box")
        z_bisect = g4.project_simplex_box(v_t, lower=0.05, upper=0.75, target_sum=8.5)
        monkeypatch.undo()

        # Active fortchuck path with call spy + fallback poison
        call_count = 0

        def _spy(z, lower, upper, a, b, *, copy=True):
            nonlocal call_count
            call_count += 1
            return real_proj(z, lower, upper, a, b, copy=copy)

        monkeypatch.setattr(fortchuck, "project_linear_box", _spy)
        monkeypatch.setattr(
            torch,
            "clamp",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("gemma4 silently fell back!")),
        )
        z_fc = g4.project_simplex_box(v_t, lower=0.05, upper=0.75, target_sum=8.5)
        monkeypatch.undo()

        assert call_count == 1
        assert float((z_fc - z_bisect).abs().max().item()) < 1e-12


# ==============================================================================
# 3. darksnail_sparse_rs Arena C-ABI & O(S log K) Span Shield Parity
# ==============================================================================


class TestSparseNativeArenaAndHeapShield:
    def test_arena_bridge_and_span_shield_parity_at_max_s_and_chunked_k(self) -> None:
        from darksnail._sparse_native import (
            AlignedSparseRouteArena,
            MAX_NB,
            MAX_RB,
            MAX_S,
            MAX_SHIELD_TOKENS,
            apply_darksnail_block_bridge_arena_native,
            apply_darksnail_block_bridge_py,
            compute_span_shield_tokens_py,
            find_or_build_sparse_cdylib,
        )

        lib = find_or_build_sparse_cdylib()
        assert lib is not None, "Expected compiled darksnail_sparse_rs cdylib"

        B, H, RB, NB, S, max_count, local_blocks = 1, 2, MAX_RB, MAX_NB, MAX_S, 32, 1
        lists_init = torch.zeros((B, H, NB, max_count), dtype=torch.int32)
        counts_init = torch.zeros((B, H, NB), dtype=torch.int32)
        for h_i in range(H):
            for qb in range(NB):
                lists_init[0, h_i, qb, 0] = 0
                cnt = 1
                int_end = max(0, qb - local_blocks)
                if qb > local_blocks + 2 and qb < NB - 2:
                    lists_init[0, h_i, qb, cnt] = 2
                    cnt += 1
                for loc in range(int_end, qb + 1):
                    if loc != 0:
                        lists_init[0, h_i, qb, cnt] = loc
                        cnt += 1
                counts_init[0, h_i, qb] = cnt

        rng = np.random.default_rng(1337)
        # Include quantized ties so tie-breaking order is rigorously verified
        sal_np = np.round(rng.uniform(0.0, 5.0, size=(B, H, S)).astype(np.float32), 1)
        sal_np[0, 0, 2000] = 50.0
        sal_np[0, 0, 7000] = 50.0  # exact tie
        sal_np[0, 1, 11 * RB + 7] = 42.0
        sal_t = torch.from_numpy(sal_np)

        handle = AlignedSparseRouteArena(init_native=True)
        assert handle.address % 64 == 0

        # Standard shield_k = 96
        bl_arena, sh_arena = apply_darksnail_block_bridge_arena_native(
            lists_init,
            counts_init,
            max_count=max_count,
            RB=RB,
            S=S,
            local_blocks=local_blocks,
            token_salience=sal_t,
            bridge_k=4,
            shield_k=MAX_SHIELD_TOKENS,
            arena_handle=handle,
            return_shield=True,
            fallback_on_bounds=False,
        )
        bl_py = apply_darksnail_block_bridge_py(
            lists_init, counts_init, max_count=max_count, RB=RB, S=S,
            local_blocks=local_blocks, token_salience=sal_t, bridge_k=4,
        )
        sh_py = compute_span_shield_tokens_py(sal_t, local_blocks=local_blocks, RB=RB, shield_k=MAX_SHIELD_TOKENS)

        assert torch.equal(bl_arena.lists, bl_py.lists)
        assert torch.equal(bl_arena.counts, bl_py.counts)
        assert np.array_equal(sh_arena.numpy(), sh_py)
        assert handle.arena.shield_count == MAX_SHIELD_TOKENS
        assert np.array_equal(np.ctypeslib.as_array(handle.arena.shield_tokens), sh_py[0, 0])

        # Chunked shield_k = 140 (> MAX_SHIELD_TOKENS = 96) with zero stack spill
        _, sh_chunked = apply_darksnail_block_bridge_arena_native(
            lists_init,
            counts_init,
            max_count=max_count,
            RB=RB,
            S=S,
            local_blocks=local_blocks,
            token_salience=sal_t,
            bridge_k=4,
            shield_k=140,
            arena_handle=handle,
            return_shield=True,
            fallback_on_bounds=False,
        )
        sh_py_140 = compute_span_shield_tokens_py(sal_t, local_blocks=local_blocks, RB=RB, shield_k=140)
        assert np.array_equal(sh_chunked.numpy(), sh_py_140)

        # Defensive null check on C-ABI arena function
        assert int(lib.apply_darksnail_block_bridge_arena_i32(None, 1, 4, None, 0)) == -1


# ==============================================================================
# 4. Bridge 2: Pure-NumPy Zero-Torch debias_anisotropic_cone_np
# ==============================================================================


class TestPureNumpyAnisotropicConeDebias:
    def test_debias_module_imports_with_zero_pytorch_in_clean_subprocess(self) -> None:
        debias_path = REPO_ROOT / "darksnail" / "debias.py"
        code = (
            "import importlib.util, sys, numpy as np\n"
            f"spec = importlib.util.spec_from_file_location('debias_only', r'{debias_path}')\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "assert 'torch' not in sys.modules, 'torch leaked into standalone debias import'\n"
            "rng = np.random.default_rng(99)\n"
            "X = rng.standard_normal((48, 384)).astype(np.float32) + 3.0\n"
            "d = mod.AnisotropicConeDebiaser(num_pcs=2)\n"
            "mu, vk = d.fit(X)\n"
            "Y = d.transform(X)\n"
            "assert mu.shape == (384,) and vk.shape == (2, 384) and Y.shape == (48, 384)\n"
            "assert 'torch' not in sys.modules, 'torch leaked during fit/transform'\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"

    @pytest.mark.parametrize("num_pcs", [1, 2, 3])
    @pytest.mark.parametrize("shape", [(64, 384), (3, 32, 128)])
    def test_exact_parity_with_all_but_the_top_gram_hook(
        self, num_pcs: int, shape: Tuple[int, ...]
    ) -> None:
        from darksnail.debias import (
            AnisotropicConeDebiaser,
            debias_anisotropic_cone_np,
            fit_anisotropic_cone_np,
            transform_anisotropic_cone_np,
        )
        from darksnail.hooks import AllButTheTopGramHook

        rng = np.random.default_rng(20260404 + num_pcs + shape[-1])
        # Build strongly anisotropic cone embeddings (unit-scale isotropic noise + dominant cone axis)
        d = shape[-1]
        base = rng.standard_normal(shape).astype(np.float32) / np.sqrt(float(d))
        cone_axis = rng.standard_normal((d,)).astype(np.float32)
        cone_axis /= np.linalg.norm(cone_axis)
        X = base + 2.5 * cone_axis

        hook = AllButTheTopGramHook(num_pcs=num_pcs, power_iter_steps=8, eps=1e-8)
        h_pt, st_pt = hook.debias_anisotropic_cone(torch.from_numpy(X), num_pcs=num_pcs)
        h_np, st_np = debias_anisotropic_cone_np(X, num_pcs=num_pcs, power_iter_steps=8, eps=1e-8)

        assert h_np.shape == X.shape
        assert float(np.max(np.abs(h_pt.numpy() - h_np))) < 1e-5
        assert float(
            np.max(np.abs(st_pt["principal_components"].numpy() - st_np["principal_components"]))
        ) < 1e-5
        assert abs(st_pt["raw_mean_cosine"] - st_np["raw_mean_cosine"]) < 1e-5
        assert abs(st_pt["debiased_mean_cosine"] - st_np["debiased_mean_cosine"]) < 1e-5
        assert st_np["raw_mean_cosine"] > 0.75
        assert st_np["debiased_mean_cosine"] < 0.05
        assert st_np["unit_sphere_norm_error"] < 1e-5

        if len(shape) == 2:
            mu, vk = fit_anisotropic_cone_np(X, num_pcs=num_pcs, power_iter_steps=8, eps=1e-8)
            assert mu.shape == (d,)
            assert vk.shape == (num_pcs, d)
            y_tx = transform_anisotropic_cone_np(X, mu, vk, eps=1e-8)
            assert np.allclose(y_tx, h_np, atol=1e-6)

            # Verify AnisotropicConeDebiaser stateful fit/transform matches identically
            deb = AnisotropicConeDebiaser(num_pcs=num_pcs, power_iter_steps=8, eps=1e-8)
            mu2, vk2 = deb.fit(X)
            assert np.array_equal(mu, mu2) and np.array_equal(vk, vk2)
            assert np.allclose(deb.transform(X), h_np, atol=1e-6)

            # Held-out transform (out-of-sample 384-D MiniLM query vector)
            x_new = (rng.standard_normal((8, d)).astype(np.float32) * 0.25) + 2.0 * cone_axis
            y_new = deb.transform(x_new)
            assert y_new.shape == x_new.shape
            assert np.allclose(np.linalg.norm(y_new, axis=-1), 1.0, atol=1e-5)


# ==============================================================================
# 5. Bridge 3a: Clean-Room Hopcroft/Moore DFA Minimization + TropicalStateLatchSheaf
# ==============================================================================


class TestHopcroftFSAMinimizationAndLatchSheaf:
    def test_hopcroft_textbook_dfa_minimization_and_bfs_certificate(self) -> None:
        from darksnail.arc3 import minimize_fsa_hopcroft, verify_fsa_equivalence_bfs

        # Classic 6-state DFA with redundant symmetric states {B, C} and {D, E}, plus unreachable U
        states = ["A", "B", "C", "D", "E", "F", "U"]
        alphabet = ["0", "1"]
        transitions = {
            "A": {"0": "B", "1": "C"},
            "B": {"0": "A", "1": "D"},
            "C": {"0": "A", "1": "E"},
            "D": {"0": "E", "1": "F"},
            "E": {"0": "D", "1": "F"},
            "F": {"0": "F", "1": "F"},
            "U": {"0": "F", "1": "A"},
        }
        accepting = {"D", "E"}

        res = minimize_fsa_hopcroft(
            states,
            alphabet,
            transitions,
            initial_state="A",
            accepting_states=accepting,
            prune_unreachable=True,
            verify_equivalence=True,
        )
        assert res["original_state_count"] == 7
        assert res["minimized_state_count"] == 4  # {A}, {B, C}, {D, E}, {F}
        assert res["unreachable_states"] == ["U"]
        assert res["state_map"]["B"] == res["state_map"]["C"]
        assert res["state_map"]["D"] == res["state_map"]["E"]
        assert res["certificate"]["equivalent"] is True
        assert res["certificate"]["counterexample"] is None
        assert res["certificate"]["visited_pairs"] >= 4

        # Negative check: corrupting an accepting state causes BFS verifier to return shortest witness
        bad_acc = set(res["accepting_states"])
        bad_acc.add(res["initial_state"])
        bad_cert = verify_fsa_equivalence_bfs(
            transitions,
            res["transitions"],
            alphabet,
            initial_a="A",
            initial_b=res["initial_state"],
            accepting_a=accepting,
            accepting_b=bad_acc,
        )
        assert bad_cert["equivalent"] is False
        assert bad_cert["counterexample"] == []  # empty word immediately distinguishes A

        # Already-minimal mod-3 counter DFA stays 3 states
        mod3_t = {
            0: {"1": 1},
            1: {"1": 2},
            2: {"1": 0},
        }
        res_m3 = minimize_fsa_hopcroft([0, 1, 2], ["1"], mod3_t, initial_state=0, accepting_states={0})
        assert res_m3["minimized_state_count"] == 3
        assert res_m3["certificate"]["equivalent"] is True

    def test_tropical_state_latch_sheaf_hopcroft_reduction_preserves_paths_and_conjunctions(self) -> None:
        from darksnail.arc3 import TropicalStateLatchSheaf

        sheaf = TropicalStateLatchSheaf()
        # Construct a synthetic multi-switch latch graph with 3 redundant alias copies
        # of an "unlocked_blue" latch (`l_blue_a`, `l_blue_b`, `l_blue_c`) and 2 copies of
        # a terminal latch (`l_done_a`, `l_done_b`), plus a distinct `l_red` latch.
        for alias, done_alias in (("l_blue_a", "l_done_a"), ("l_blue_b", "l_done_b"), ("l_blue_c", "l_done_a")):
            sheaf.observe_single_latch_conductance(alias, 4, 1.0)
            sheaf.observe_single_latch_conductance(done_alias, 4, 1.0)
            sheaf.observe_single_latch_conductance(done_alias, 9, 1.0)
            sheaf.observe_transition("s_start", "s_mid", action_key=1, latch_prev="l_init", latch_next=alias, cost=1.0)
            sheaf.observe_transition("s_mid", "s_door", action_key=2, latch_prev=alias, latch_next=alias, cost=1.0)
            sheaf.observe_transition("s_door", "s_goal", action_key=3, latch_prev=alias, latch_next=done_alias, cost=1.5)

        # Distinct red latch unlocking color 7 instead of color 4 (must NOT merge with blue latches!)
        sheaf.observe_single_latch_conductance("l_red", 7, 1.0)
        sheaf.observe_transition("s_start", "s_red_room", action_key=4, latch_prev="l_init", latch_next="l_red", cost=1.0)

        # Capture pre-minimization tropical paths & unlocked colors
        path_before = sheaf.shortest_tropical_path("s_start", {"s_goal": 10.0}, start_latch="l_init")
        seq_c_before = sheaf.shortest_action_sequence(("s_mid", "l_blue_c"), ("s_goal", "l_done_a"))
        seq_b_before = sheaf.shortest_action_sequence(("s_mid", "l_blue_b"), ("s_goal", "l_done_b"))
        unlocked_blue_before = sheaf.get_unlocked_colors("l_blue_b")
        unlocked_red_before = sheaf.get_unlocked_colors("l_red")

        assert path_before is not None and path_before[0] == "s_goal" and path_before[1] == [1, 2, 3]
        assert seq_c_before == [2, 3]
        assert seq_b_before == [2, 3]

        # Run Hopcroft minimization in place and measure exact state/rule reduction
        report = sheaf.minimize_latch_fsa(in_place=True)
        assert report["certificate"]["equivalent"] is True
        assert report["original_latch_count"] == 7  # l_init, l_blue_{a,b,c}, l_done_{a,b}, l_red
        assert report["minimized_latch_count"] == 4  # l_init, {l_blue_*}, {l_done_*}, l_red
        assert report["minimized_node_count"] < report["original_node_count"]
        assert report["minimized_rule_count"] < report["original_rule_count"]
        assert report["state_map"]["l_blue_a"] == report["state_map"]["l_blue_b"] == report["state_map"]["l_blue_c"]
        assert report["state_map"]["l_done_a"] == report["state_map"]["l_done_b"]
        assert report["state_map"]["l_red"] != report["state_map"]["l_blue_a"]

        # Verify zero regression on tropical shortest paths & pre-quotient alias queries
        path_after = sheaf.shortest_tropical_path("s_start", {"s_goal": 10.0}, start_latch="l_init")
        seq_c_after = sheaf.shortest_action_sequence(("s_mid", "l_blue_c"), ("s_goal", "l_done_a"))
        seq_cross_after = sheaf.shortest_action_sequence(("s_mid", "l_blue_c"), ("s_goal", "l_done_b"))
        assert path_after == path_before
        assert seq_c_after == seq_c_before == [2, 3]
        assert seq_cross_after == [2, 3]  # cross-alias query succeeds via canonical quotient!
        assert sheaf.get_unlocked_colors("l_blue_b") == unlocked_blue_before == {4}
        assert sheaf.get_unlocked_colors("l_red") == unlocked_red_before == {7}

        # Verify order-2 conjunctions prevent unsound merges
        sheaf_o2 = TropicalStateLatchSheaf()
        sheaf_o2.observe_order2_conjunction("k1", "k2", edge_color=5, conductance=1.0)
        sheaf_o2.latch_states.add("k3")
        rep_o2 = sheaf_o2.minimize_latch_fsa(in_place=True)
        assert rep_o2["certificate"]["equivalent"] is True
        assert rep_o2["state_map"]["k1"] != rep_o2["state_map"]["k3"]
        assert sheaf_o2.query_order2_conductance(["k1", "k2"], edge_color=5) == 1.0


# ==============================================================================
# 6. Bridge 3b: LongBench Strict RFC-8259 & Source-Span Provenance
# ==============================================================================


def test_longbench_baseline_loader_and_niah_provenance() -> None:
    from darksnail.longbench import (
        HAYSTACK_BASE,
        NEEDLE_CONFIGS,
        load_v4_baseline_references,
        verify_extractive_answer_provenance,
    )

    refs = load_v4_baseline_references(repo_root=REPO_ROOT)
    assert isinstance(refs, dict) and len(refs) >= 1

    needle = NEEDLE_CONFIGS["banal"]["needle_key"]
    ans = NEEDLE_CONFIGS["banal"]["answer_target"]
    ctx = HAYSTACK_BASE + " " + needle + " " + HAYSTACK_BASE
    prov = verify_extractive_answer_provenance(ctx, ans)
    assert prov["verified"] is True
    assert ctx[prov["start"] : prov["end"]] == ans
