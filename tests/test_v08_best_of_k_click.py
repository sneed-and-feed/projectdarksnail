"""
Comprehensive Unit, Invariant, CI Fallback, Integration & Zero-Leakage Audit Suite for DarkSnail v0.8.0:
- Pillar 1: Greedy-Anchored Conditional Best-of-K (pass@K) Goal Decoding, Multi-Row _HFDSLBlockStopper,
  Zero Multi-Rule Dilution, Rejection Accounting & Zero-Stall Wake Gate.
- Pillar 2: ComponentClickDreamer Retroactive sync_clock_mask, _pix() need_pf=True + Border Clipping,
  Playfield-Scoped Sub-Domain Retrodiction, Strict Outside-B_pf Outlier Separation & Scoped predict_click.
- Pillar 3: Canonical (min, max) Commutative Binary Targets & VALID_GOAL_ROLES Role Ordering,
  Asymmetric @goal_sequence, family_weights={"goal_contact": 1.25} & Cumulative Verified Goal Counter.
- [CI-CRITICAL-2]: Pure-Python arcengine=None Fallback (ACTION4 & ACTION6).
- [GATE1-NOTE]: ARC3_INTEGRITY_MANIFEST Across All darksnail/arc3*.py + Sidecars, Scoped Wall-Clock
  Timer Audit, Cloud Run v0.8.0 Templates, GFM-Audited Docs, Lean Theorems 17a/17b, Notebook --dry-run,
  and Strict LF Line-Ending Hygiene.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from darksnail.arc3 import DarkSnailArc3Agent
from darksnail.arc3_system2 import (
    GOAL_DSL_KINDS,
    VALID_GOAL_ROLES,
    Arc3System2Bridge,
    ObservedTransition,
    _HFDSLBlockStopper,
    abstract_goal_rule_to_roles,
    eval_goal_predicate_distance,
    parse_dsl_hypotheses,
    verify_goal_predicate,
)
from darksnail.click_laws_v7 import ComponentClickDreamer
from darksnail.goal_distiller_v5 import (
    CrossLevelRelationalGoalDistiller,
    CrossResetPrefixTabu,
    StallGuidedBeamPlanner,
)
from darksnail.synthetic_pomdp_curriculum import (
    GOAL_MECHANIC_FAMILIES,
    generate_goal_dsl_curriculum,
)
from scripts.evaluate_darksnail_arc3 import (
    PUBLIC_25_GAME_IDS,
    _aggregate_v08_diagnostics,
    build_arg_parser,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# Lightweight Tokenizers & Multi-Sequence Stub VLMs
# ============================================================================


class _V08Tok:
    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 3
    chat_template = "dummy-chat"

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<unk>": 3,
            "<turn|>": 106,
            "\n": 108,
        }
        self._inv: Dict[int, str] = {v: k for k, v in self._vocab.items()}
        self.last_prompt: str = ""

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab)
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return int(self._vocab.get(tok, self.unk_token_id))

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        tokens: List[str] = []
        for ln_idx, ln in enumerate(str(text).split("\n")):
            if ln_idx > 0:
                tokens.append("\n")
            tokens.extend(t for t in ln.split(" ") if t)
        ids = [self._intern(t) for t in tokens]
        return ([2] + ids) if add_special_tokens else ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        skip = {0, 1, 2, 106} if skip_special_tokens else set()
        parts: List[str] = []
        for raw_i in ids:
            i = int(raw_i)
            if i in skip:
                continue
            tok = self._inv.get(i, "")
            if tok == "\n":
                parts.append("\n")
            else:
                if parts and parts[-1] != "\n":
                    parts.append(" ")
                parts.append(tok)
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        **kwargs: Any,
    ) -> str:
        chunks: List[str] = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        chunks.append(str(item.get("text", "")))
            else:
                chunks.append(str(content))
        out = "\n".join(chunks)
        self.last_prompt = out
        return out

    def __call__(
        self,
        text: str,
        return_tensors: Optional[str] = None,
        add_special_tokens: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.last_prompt = text
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


class _V08Processor:
    def __init__(self, tok: _V08Tok) -> None:
        self.tokenizer = tok

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> str:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        text: str,
        images: Any = None,
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        out = self.tokenizer(text, return_tensors=return_tensors)
        if images is not None:
            out["pixel_values"] = torch.ones((1, 3, 8, 8), dtype=torch.float32)
        return out


class _ScriptedBestOfKVLMStub(nn.Module):
    """Stub VLM supporting greedy 1-seq calls and batched num_return_sequences=(K-1) backup calls."""

    def __init__(self, tok: _V08Tok, responses_per_call: Sequence[Sequence[str]]) -> None:
        super().__init__()
        self._p = nn.Parameter(torch.zeros(1))
        self.tok = tok
        self.responses_per_call = [list(r) for r in responses_per_call]
        self.call_kwargs: List[Dict[str, Any]] = []

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
        bsz, seq = input_ids.shape
        return SimpleNamespace(logits=torch.zeros((bsz, seq, 128)), hidden_states=None)

    def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        idx = len(self.call_kwargs)
        n_ret = int(kwargs.get("num_return_sequences", 1))
        self.call_kwargs.append(
            {
                "do_sample": bool(kwargs.get("do_sample", False)),
                "num_return_sequences": n_ret,
                "temperature": kwargs.get("temperature"),
                "top_p": kwargs.get("top_p"),
                "top_k": kwargs.get("top_k"),
            }
        )
        texts = self.responses_per_call[min(idx, len(self.responses_per_call) - 1)]
        if len(texts) < n_ret:
            texts = texts + [texts[-1]] * (n_ret - len(texts))
        texts = texts[:n_ret]

        encoded = [self.tok.encode(t, add_special_tokens=False) + [self.tok.eos_token_id] for t in texts]
        max_len = max((len(e) for e in encoded), default=1)
        rows: List[torch.Tensor] = []
        base = input_ids[0]
        for seq in encoded:
            padded = seq + [self.tok.pad_token_id] * (max_len - len(seq))
            gen_t = torch.tensor(padded, dtype=torch.long, device=input_ids.device)
            rows.append(torch.cat([base, gen_t], dim=0))
        return torch.stack(rows, dim=0)


def _make_dual_clear_win_context() -> Tuple[np.ndarray, np.ndarray, List[ObservedTransition], List[Dict[str, Any]]]:
    """Synthetic win where BOTH color 5 and color 9 are cleared (color 3 untouched -> invalid)."""
    f_init = np.zeros((64, 64), dtype=np.int32)
    f_init[8:12, 8:12] = 2   # ego
    f_init[16:19, 16:19] = 5  # cleared target A
    f_init[28:31, 28:31] = 9  # cleared target B
    f_init[44:47, 44:47] = 3  # untouched distractor

    f_win = f_init.copy()
    f_win[16:19, 16:19] = 0
    f_win[28:31, 28:31] = 0

    trs = [ObservedTransition("s0", 4, "s1", prev_frame=f_init, next_frame=f_win, level_advanced=True)]
    prior_wins = [{"init_frame": f_init, "win_frame": f_win}]
    return f_init, f_win, trs, prior_wins


# ============================================================================
# Area 1: Pillar 1 — Greedy-Anchored Best-of-K, Multi-Row Stopper & Zero-Stall Gate
# ============================================================================


def test_v08_pillar1_best_of_k_rank0_early_exit_backup_hit_no_dilution_and_rejection_accounting():
    f_init, _f_win, trs, prior_wins = _make_dual_clear_win_context()

    # 1. Rank-0 Greedy Anchor Early Exit: valid Rank-0 rule -> 0 backup calls, exact greedy preservation!
    tok1 = _V08Tok()
    stub1 = _ScriptedBestOfKVLMStub(tok1, [["@goal_clear(color=5)\n"]])
    bridge1 = Arc3System2Bridge(
        lh_model=stub1,
        tokenizer=tok1,
        processor=_V08Processor(tok1),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    res1 = bridge1.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert len(stub1.call_kwargs) == 1, f"Rank-0 hit must early-exit without backup decode! calls={stub1.call_kwargs}"
    assert stub1.call_kwargs[0]["do_sample"] is False
    assert len(res1.verified_goal_rules) == 1
    assert res1.verified_goal_rules[0].params.get("color") == 5
    assert bridge1.best_of_k_backup_calls == 0
    assert bridge1.best_of_k_backup_hits == 0
    assert bridge1.last_best_of_k_selected_rank == 0
    assert bridge1.rejected_rules_count == 0

    # 2. Conditional K-1 Backup Hit with Zero Multi-Rule Dilution & Non-Inflated Rejection Accounting:
    #    Rank-0 outputs invalid @goal_clear(color=3) -> triggers K-1=3 backup:
    #      row 1: invalid @goal_clear(color=3)
    #      row 2: valid @goal_clear(color=5)
    #      row 3: valid @goal_clear(color=9)  <-- MUST NOT be unioned with row 2!
    tok2 = _V08Tok()
    stub2 = _ScriptedBestOfKVLMStub(
        tok2,
        [
            ["@goal_clear(color=3)\n"],
            [
                "@goal_clear(color=3)\n",
                "@goal_clear(color=5)\n",
                "@goal_clear(color=9)\n",
            ],
        ],
    )
    bridge2 = Arc3System2Bridge(
        lh_model=stub2,
        tokenizer=tok2,
        processor=_V08Processor(tok2),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    res2 = bridge2.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert len(stub2.call_kwargs) == 2
    assert stub2.call_kwargs[0]["do_sample"] is False and stub2.call_kwargs[0]["num_return_sequences"] == 1
    assert stub2.call_kwargs[1]["do_sample"] is True and stub2.call_kwargs[1]["num_return_sequences"] == 3
    # Zero multi-rule union dilution: ONLY first-verified row (row 2 -> color=5), NOT color=9!
    assert len(res2.verified_goal_rules) == 1, f"Multi-rule dilution detected: {res2.verified_goal_rules}"
    assert res2.verified_goal_rules[0].params.get("color") == 5
    assert bridge2.best_of_k_backup_calls == 1
    assert bridge2.best_of_k_backup_hits == 1
    assert bridge2.last_best_of_k_selected_rank == 2
    # Backup succeeded -> rejected_rules_count MUST NOT be inflated by K!
    assert bridge2.rejected_rules_count == 0, f"Backup success inflated rejected_rules_count={bridge2.rejected_rules_count}"
    assert bridge2.best_of_k_candidates_evaluated >= 3
    assert bridge2.best_of_k_candidates_rejected_total >= 2

    # 3. All-K Failure Rejection Accounting: rejected_rules_count increments ONLY by len(rank0_rejected) (1, NOT 4)!
    tok3 = _V08Tok()
    stub3 = _ScriptedBestOfKVLMStub(
        tok3,
        [
            ["@goal_clear(color=3)\n"],
            [
                "@goal_clear(color=3)\n",
                "@goal_clear(color=3)\n",
                "@goal_clear(color=3)\n",
            ],
        ],
    )
    bridge3 = Arc3System2Bridge(
        lh_model=stub3,
        tokenizer=tok3,
        processor=_V08Processor(tok3),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    res3 = bridge3.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert len(res3.verified_goal_rules) == 0
    assert bridge3.best_of_k_backup_calls == 1
    assert bridge3.best_of_k_backup_hits == 0
    assert bridge3.rejected_rules_count == 1, (
        f"Expected apples-to-apples Rank-0 rejection count (1), got {bridge3.rejected_rules_count}"
    )
    assert bridge3.best_of_k_candidates_evaluated == 4
    assert bridge3.best_of_k_candidates_rejected_total == 4

    # 4. Rank-0 Falsified Rule Triggers Conditional Backup & Selects Non-Falsified Alternative!
    tok4 = _V08Tok()
    stub4 = _ScriptedBestOfKVLMStub(
        tok4,
        [
            ["@goal_clear(color=5)\n"],  # valid on L1, but FALSIFIED!
            [
                "@goal_clear(color=5)\n",  # still falsified
                "@goal_clear(color=9)\n",  # valid & non-falsified -> selected!
                "@goal_clear(color=3)\n",
            ],
        ],
    )
    bridge4 = Arc3System2Bridge(
        lh_model=stub4,
        tokenizer=tok4,
        processor=_V08Processor(tok4),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    res4 = bridge4.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
        falsified_goal_rules=["@goal_clear(color=5)"],
    )
    assert len(stub4.call_kwargs) == 2
    assert len(res4.verified_goal_rules) == 1
    assert res4.verified_goal_rules[0].params.get("color") == 9
    assert bridge4.best_of_k_backup_hits == 1


def test_v08_pillar1_multimodal_batched_backup_valueerror_sequential_fallback():
    """[S2-HARDEN-1] Regression: multimodal num_return_sequences>1 ValueError falls back cleanly to 1-seq loop."""
    f_init, _f_win, trs, prior_wins = _make_dual_clear_win_context()
    tok = _V08Tok()

    class _MultimodalNoBatchStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._p = nn.Parameter(torch.zeros(1))
            self.seq_responses = [
                "@goal_clear(color=3)\n",  # Rank-0 greedy (invalid)
                "@goal_clear(color=3)\n",  # Sequential backup 1 (invalid)
                "@goal_clear(color=5)\n",  # Sequential backup 2 (valid -> selected!)
                "@goal_clear(color=9)\n",  # Sequential backup 3 (valid -> must not dilute!)
            ]
            self.seq_idx = 0
            self.batched_errors_raised = 0
            self.single_seq_sampled_calls = 0

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> SimpleNamespace:
            bsz, seq = input_ids.shape
            return SimpleNamespace(logits=torch.zeros((bsz, seq, 128)), hidden_states=None)

        def generate(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            n_ret = int(kwargs.get("num_return_sequences", 1))
            if n_ret > 1:
                self.batched_errors_raised += 1
                raise ValueError("Image features and image tokens do not match")
            if bool(kwargs.get("do_sample", False)):
                self.single_seq_sampled_calls += 1
            txt = self.seq_responses[min(self.seq_idx, len(self.seq_responses) - 1)]
            self.seq_idx += 1
            gen_ids = tok.encode(txt, add_special_tokens=False) + [tok.eos_token_id]
            gen_t = torch.tensor([gen_ids], dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, gen_t], dim=-1)

    stub = _MultimodalNoBatchStub()
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=_V08Processor(tok),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    res = bridge.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert stub.batched_errors_raised == 1
    assert stub.single_seq_sampled_calls == 3
    assert len(res.verified_goal_rules) == 1
    assert res.verified_goal_rules[0].params.get("color") == 5
    assert bridge.best_of_k_backup_calls == 1
    assert bridge.best_of_k_backup_hits == 1
    assert bridge.best_of_k_backup_fallbacks == 1
    assert bridge.best_of_k_generation_errors == 0
    assert res.diagnostics["best_of_k_backup_fallbacks"] == 1
    assert res.diagnostics["best_of_k_generation_errors"] == 0

    # Verify both counters surface through DarkSnailArc3Agent.get_v08_diagnostics() & _aggregate_v08_diagnostics()
    agent = DarkSnailArc3Agent(
        max_actions=20,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
        enable_v08_best_of_k_click=True,
        v08_best_of_k=4,
    )
    agent.system2_bridge = bridge
    d8 = agent.get_v08_diagnostics()
    assert d8["best_of_k_backup_fallbacks"] == 1
    assert d8["best_of_k_generation_errors"] == 0

    agg = _aggregate_v08_diagnostics(
        [
            {"v08_diagnostics": d8},
            {
                "v08_diagnostics": {
                    "best_of_k_backup_fallbacks": 2,
                    "best_of_k_generation_errors": 1,
                }
            },
        ]
    )
    assert agg["best_of_k_backup_fallbacks"] == 3
    assert agg["best_of_k_generation_errors"] == 1


def test_v08_pillar1_multirow_dsl_block_stopper():
    tok = _V08Tok()
    p_ids = tok.encode("PROMPT", add_special_tokens=False)
    p_len = len(p_ids)
    stopper = _HFDSLBlockStopper(tok, p_len=p_len)

    row0_done = p_ids + tok.encode("@goal_clear(color=5)\n\n", add_special_tokens=False)
    row1_partial = p_ids + tok.encode("@goal_contact(color_a=2", add_special_tokens=False)
    row2_eos = p_ids + tok.encode("@goal_merge", add_special_tokens=False) + [tok.eos_token_id]

    def _pad_batch(rows: List[List[int]]) -> torch.Tensor:
        ml = max(len(r) for r in rows)
        return torch.tensor([r + [999] * (ml - len(r)) for r in rows], dtype=torch.long)

    # Row 0 closed & Row 2 hit EOS, but Row 1 is mid-rule -> MUST NOT stop early!
    batch_incomplete = _pad_batch([row0_done, row1_partial, row2_eos])
    assert stopper(batch_incomplete, torch.zeros((3, 1))) is False
    assert stopper.triggered is False

    # Once Row 1 ALSO closes its DSL block -> stopper triggers True!
    row1_done = p_ids + tok.encode("@goal_contact(color_a=2, color_b=5)\n\n", add_special_tokens=False)
    batch_complete = _pad_batch([row0_done, row1_done, row2_eos])
    assert stopper(batch_complete, torch.zeros((3, 1))) is True
    assert stopper.triggered is True


def test_v08_pillar1_zero_stall_wake_gate():
    tok = _V08Tok()
    stub = _ScriptedBestOfKVLMStub(tok, [["@goal_clear(color=5)\n"]])
    agent = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        system2_policy="retrodiction_compiler",
        enable_jepa_sidecar=True,
        enable_vljepa_gate=True,
        enable_v05_stall_solver=True,
        enable_vlm_goal_dsl=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
        enable_v08_best_of_k_click=True,
        v08_best_of_k=4,
    )
    agent.lh_model = stub
    agent.lh_tokenizer = tok
    agent.gemma4_shell = SimpleNamespace(d_model=512)
    agent.system2_bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=_V08Processor(tok),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )

    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2
    f0[20:24, 20:24] = 5
    agent.current_game_id = "synthetic_zero_stall"
    agent.current_level = 1
    agent.level_step_count = 40
    # Force high ontology error & zero stall so pre-v0.8 would have fired an orphaned zero-stall wake!
    agent.v05_stall_active = False
    agent.steps_since_progress = 0
    agent.last_ontology_error = 1.0
    agent.steps_since_gemma4_call = 100

    obs = SimpleNamespace(
        frame=[f0],
        available_actions=[1, 2, 3, 4],
        levels_completed=1,
        state="NOT_FINISHED",
        game_id="synthetic_zero_stall",
    )
    agent.choose_action([], obs)
    assert len(stub.call_kwargs) == 0, "Zero-Stall Wake Gate failed to suppress non-stalled VLM wake!"
    d8 = agent.get_v08_diagnostics()
    assert d8["enable_v08_best_of_k_click"] is True
    assert d8["v08_best_of_k"] == 4
    assert d8["zero_stall_vlm_calls"] == 0

    # Once v05_stall_active becomes True, VLM wake fires normally!
    agent.v05_stall_active = True
    agent.steps_since_progress = 200
    agent.steps_since_gemma4_call = 100
    agent.choose_action([], obs)
    assert len(stub.call_kwargs) >= 1, "Expected VLM wake to fire when v05_stall_active=True!"
    assert agent.get_v08_diagnostics()["zero_stall_vlm_calls"] == 0


# ============================================================================
# Area 2: Pillar 2 — sync_clock_mask, Border Clipping & Playfield-Scoped Click Laws
# ============================================================================


def test_v08_pillar2_sync_clock_mask_retroactive_unpoisoning():
    # Component recolor 3 -> 6 -> 9 on playfield, poisoned on click 1 by a 64-px HUD clock tick
    # plus a clock-only click that must retroactively become noop=True!
    clock_mask = np.zeros((32, 32), dtype=bool)
    clock_mask[0:2, 0:32] = True  # 64-px exogenous HUD clock strip

    g0 = np.zeros((32, 32), dtype=np.int32)
    g0[8:12, 8:12] = 3    # component A
    g0[8:12, 18:22] = 3   # component B (unclicked!)
    g0[0:2, 0:32] = 12    # clock state 0

    g1_raw = g0.copy()
    g1_raw[8:12, 8:12] = 6
    g1_raw[0:2, 0:32] = 13  # clock ticked (+64 exogenous px!)

    g_clk_only_raw = g1_raw.copy()
    g_clk_only_raw[0:2, 0:32] = 14  # clock-only tick on empty click (no playfield change)

    g2_raw = g_clk_only_raw.copy()
    g2_raw[8:12, 8:12] = 9
    g2_raw[0:2, 0:32] = 15

    dreamer = ComponentClickDreamer(enable_v08_playfield_laws=True)
    # Early clicks arrive BEFORE splitter discovered clock_mask (stale unmasked diffs!)
    dreamer.observe_click(g0, 9, 9, g1_raw, raw_before=g0, raw_after=g1_raw, clock_mask=None)
    dreamer.observe_click(g1_raw, 25, 25, g_clk_only_raw, raw_before=g1_raw, raw_after=g_clk_only_raw, clock_mask=None)
    dreamer.observe_click(g_clk_only_raw, 9, 9, g2_raw, raw_before=g_clk_only_raw, raw_after=g2_raw, clock_mask=None)

    assert not dreamer.is_verified_for_game(), "Unmasked 64-px HUD clock noise should prevent induction before sync!"
    assert dreamer.clock_mask_resyncs == 0

    # Splitter discovers 64-px clock_mask -> sync_clock_mask retroactively re-masks history & induces law!
    resynced = dreamer.sync_clock_mask(clock_mask)
    assert resynced is True
    assert dreamer.clock_mask_resyncs == 1
    assert dreamer.is_verified_for_game(), "Expected sync_clock_mask to retroactively un-poison click law!"
    assert "component_recolor" in dreamer.get_diagnostics()["click_law_kinds"]

    # Calling sync_clock_mask with the same popcount is a fast no-op
    assert dreamer.sync_clock_mask(clock_mask) is False
    assert dreamer.clock_mask_resyncs == 1

    # Predict on UNCLICKED component B (18..21, 8..11) on masked grid
    g_test = g0.copy()
    g_test[clock_mask] = 0
    pred_b = dreamer.predict_click(g_test, 19, 9)
    assert pred_b is not None
    exp_b = g_test.copy()
    exp_b[8:12, 18:22] = 6
    assert np.array_equal(pred_b, exp_b)


def test_v08_pillar2_pix_border_clipping_and_need_pf():
    # Playfield interior rows 6..11, cols 6..11 filled with color 2 (toggles 2 <-> 5 in plus stencil),
    # surrounded by a STATIC BORDER WALL of the SAME color 2 at row 5 / row 12 / col 5 / col 12!
    # Edge clicks inside rows 6..11 NEVER toggle the same-colored border wall!
    base = np.zeros((20, 20), dtype=np.int32)
    base[5:13, 5:13] = 2  # interior [6..11, 6..11] + same-colored static wall on perimeter 5/12!
    pf = (6, 6, 11, 11)

    def _apply_clipped_plus(fr: np.ndarray, cx: int, cy: int) -> np.ndarray:
        out = fr.copy()
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if pf[0] <= ny <= pf[2] and pf[1] <= nx <= pf[3]:
                out[ny, nx] = 5 if int(out[ny, nx]) == 2 else 2
        return out

    f0 = base.copy()
    f1 = _apply_clipped_plus(f0, 6, 6)    # top-left corner of playfield (clips wall at row 5, col 5!)
    f2 = _apply_clipped_plus(f1, 11, 11)  # bottom-right corner of playfield (clips wall at row 12, col 12!)
    f3 = _apply_clipped_plus(f2, 8, 8)    # interior click completing all 4 cardinal offsets
    f4 = _apply_clipped_plus(f3, 8, 8)    # reverse toggle 5 -> 2

    d_v8 = ComponentClickDreamer(enable_v08_playfield_laws=True)
    for bef, (cx, cy), aft in ((f0, (6, 6), f1), (f1, (11, 11), f2), (f2, (8, 8), f3), (f3, (8, 8), f4)):
        d_v8.observe_click(bef, cx, cy, aft)

    assert d_v8.is_verified_for_game(), "Expected border-clipped (1,1) stencil_toggle to induce under v0.8!"
    assert "stencil_toggle" in d_v8.get_diagnostics()["click_law_kinds"]
    law = d_v8.active_laws[0]
    assert law.playfield_bbox == pf, f"Expected inferred playfield_bbox={pf}, got {law.playfield_bbox}"

    # Predict click on unclicked playfield edge (6, 9) -> MUST clip at col 5 (wall stays 2!)
    pred_edge = d_v8.predict_click(f4, 6, 9)
    assert pred_edge is not None
    assert np.array_equal(pred_edge, _apply_clipped_plus(f4, 6, 9))
    assert int(pred_edge[9, 5]) == 2, "Border clipping failed: prediction leaked onto static border wall!"
    # Click outside playfield_bbox returns None!
    assert d_v8.predict_click(f4, 5, 9) is None


def test_v08_pillar2_playfield_scoped_retrodiction_strict_outlier_separation_and_scoped_predict():
    # Playfield occupies rows 8..23, cols 8..23 with 3x3 components of color 3 -> 6 -> 9.
    # An external UI mode/reset button sits strictly OUTSIDE B_pf at (2, 2) and toggles a HUD bar at rows 1..3!
    g0 = np.zeros((32, 32), dtype=np.int32)
    g0[1:4, 1:4] = 11     # external UI button strictly outside playfield
    g0[8:11, 8:11] = 3    # tile A inside playfield
    g0[8:11, 16:19] = 3   # tile B inside playfield
    g0[16:19, 8:11] = 3   # tile C inside playfield
    g0[16:19, 16:19] = 3  # tile D inside playfield (unclicked!)

    g1 = g0.copy()
    g1[8:11, 8:11] = 6    # inlier 1: tile A 3 -> 6
    g2 = g1.copy()
    g2[8:11, 8:11] = 9    # inlier 2: tile A 6 -> 9
    g3 = g2.copy()
    g3[8:11, 16:19] = 6   # inlier 3: tile B 3 -> 6
    g4 = g3.copy()
    g4[16:19, 8:11] = 6   # inlier 4: tile C 3 -> 6
    # Outlier click STRICTLY OUTSIDE playfield at (2, 2) causing non-local HUD change!
    g5 = g4.copy()
    g5[1:4, 1:4] = 14
    g5[1:4, 24:30] = 14   # non-local external HUD bar diff!

    # Backward compatibility: enable_v08_playfield_laws=False rejects due to full-canvas outlier!
    d_v7 = ComponentClickDreamer(enable_v08_playfield_laws=False)
    for bef, (cx, cy), aft in (
        (g0, (9, 9), g1),
        (g1, (9, 9), g2),
        (g2, (17, 9), g3),
        (g3, (9, 17), g4),
        (g4, (2, 2), g5),
    ):
        d_v7.observe_click(bef, cx, cy, aft)
    assert not d_v7.is_verified_for_game(), "v0.7 mode must remain strict full-canvas when flag is False!"

    # v0.8.0 Playfield-Scoped Sub-Domain Retrodiction: 4/5 = 80% >= 75%, >= 3 inliers, outlier strictly outside B_pf!
    d_v8 = ComponentClickDreamer(enable_v08_playfield_laws=True)
    for bef, (cx, cy), aft in (
        (g0, (9, 9), g1),
        (g1, (9, 9), g2),
        (g2, (17, 9), g3),
        (g3, (9, 17), g4),
        (g4, (2, 2), g5),
    ):
        d_v8.observe_click(bef, cx, cy, aft)

    assert d_v8.is_verified_for_game(), "Expected playfield-scoped law induction with outside-B_pf outlier!"
    diag = d_v8.get_diagnostics()
    assert diag["playfield_scoped_laws_induced"] >= 1
    assert "component_recolor" in diag["click_law_kinds"]
    pf = d_v8.active_laws[0].playfield_bbox
    assert pf is not None

    # Scoped prediction: inside B_pf works pixel-exact; outside B_pf strictly returns None!
    pred_in = d_v8.predict_click(g5, 17, 17)  # unclicked tile D inside B_pf
    assert pred_in is not None
    exp_in = g5.copy()
    exp_in[16:19, 16:19] = 6
    assert np.array_equal(pred_in, exp_in)
    assert d_v8.predict_click(g5, 2, 2) is None, "Scoped predict_click must return None outside playfield_bbox!"

    # Strict Spatial Separation Invariant: a SINGLE failing click INSIDE B_pf immediately rejects the law!
    g_bad_inside = g5.copy()
    g_bad_inside[16:19, 16:19] = 15  # violates 3 -> 6 law strictly inside B_pf!
    d_v8.observe_click(g5, 17, 17, g_bad_inside)
    assert not d_v8.is_verified_for_game(), "Failing click strictly inside B_pf must reject candidate law!"


# ============================================================================
# Area 3: Pillar 3 — Canonical Commutative Curriculum, Family Weights & Cumulative Counter
# ============================================================================


def test_v08_pillar3_canonical_commutative_targets_role_ordering_and_asymmetric_sequence():
    commutative_fams = {
        "goal_contact",
        "goal_match_color_count",
        "goal_align_bbox",
        "goal_match_pattern",
    }
    train_eps = generate_goal_dsl_curriculum(n_episodes=160, seed=2026, split="train", include_role_variants=True)
    val_eps = generate_goal_dsl_curriculum(n_episodes=80, seed=2026, split="val", include_role_variants=True)

    n_lit_comm = 0
    n_role_comm = 0
    seq_color_pairs: List[Tuple[int, int]] = []
    for ep in train_eps + val_eps:
        rules = parse_dsl_hypotheses(ep.positive_dsl_completions[0])
        assert len(rules) == 1
        r = rules[0]
        if r.kind in commutative_fams:
            if "color_a" in r.params and "color_b" in r.params:
                n_lit_comm += 1
                assert int(r.params["color_a"]) <= int(r.params["color_b"]), (
                    f"Non-canonical literal order in {ep.episode_id}: {ep.positive_dsl_completions[0]}"
                )
            elif "role_a" in r.params and "role_b" in r.params:
                n_role_comm += 1
                ra, rb = str(r.params["role_a"]), str(r.params["role_b"])
                assert VALID_GOAL_ROLES.index(ra) <= VALID_GOAL_ROLES.index(rb), (
                    f"Non-canonical role order in {ep.episode_id}: {ep.positive_dsl_completions[0]}"
                )
        elif r.kind == "goal_sequence" and "first_color" in r.params and "then_color" in r.params:
            seq_color_pairs.append((int(r.params["first_color"]), int(r.params["then_color"])))

    assert n_lit_comm >= 40 and n_role_comm >= 40
    # Asymmetric @goal_sequence must preserve true temporal order (both first < then and first > then occur!)
    assert any(fc > tc for fc, tc in seq_color_pairs), (
        f"@goal_sequence appears over-canonicalized (zero first_color > then_color in {seq_color_pairs})!"
    )

    # Direct check of abstract_goal_rule_to_roles(..., canonicalize_symmetric=True) + order-symmetric inference
    g0 = np.zeros((64, 64), dtype=np.int32)
    g0[10:12, 10:12] = 4  # 4 px -> smaller movable -> avatar
    g0[30:35, 30:35] = 7  # 25 px -> larger static -> static_major/minor
    r_swapped = parse_dsl_hypotheses("@goal_contact(color_a=7, color_b=4)")[0]
    role_canon = abstract_goal_rule_to_roles(r_swapped, g0, moved_colors={4}, canonicalize_symmetric=True)
    assert role_canon is not None
    ra_c, rb_c = str(role_canon.params["role_a"]), str(role_canon.params["role_b"])
    assert VALID_GOAL_ROLES.index(ra_c) <= VALID_GOAL_ROLES.index(rb_c)

    # Inference remains symmetric: eval_goal_predicate_distance & verify_goal_predicate accept both orders!
    g_touch = np.zeros((64, 64), dtype=np.int32)
    g_touch[28:30, 30:32] = 4
    g_touch[30:35, 30:35] = 7
    r_asc = parse_dsl_hypotheses("@goal_contact(color_a=4, color_b=7)")[0]
    r_desc = parse_dsl_hypotheses("@goal_contact(color_a=7, color_b=4)")[0]
    assert eval_goal_predicate_distance(r_asc, g_touch) == eval_goal_predicate_distance(r_desc, g_touch) == 0.0
    trs_c = [ObservedTransition("c0", 2, "c1", prev_frame=g0, next_frame=g_touch, level_advanced=True)]
    ok_asc, _, _ = verify_goal_predicate(r_asc, trs_c, prior_win_transitions=[{"init_frame": g0, "win_frame": g_touch}])
    ok_desc, _, _ = verify_goal_predicate(r_desc, trs_c, prior_win_transitions=[{"init_frame": g0, "win_frame": g_touch}])
    assert ok_asc is True and ok_desc is True


def test_v08_pillar3_goal_contact_family_weights_and_uniform_val():
    train_eps = generate_goal_dsl_curriculum(
        n_episodes=640,
        seed=2026,
        split="train",
        include_role_variants=True,
        family_weights={"goal_contact": 1.25},
    )
    val_eps = generate_goal_dsl_curriculum(
        n_episodes=80,
        seed=2026,
        split="val",
        include_role_variants=True,
    )
    assert len(train_eps) == 640 and len(val_eps) == 80
    train_counts: Dict[str, int] = {}
    for ep in train_eps:
        train_counts[ep.mechanic_family] = train_counts.get(ep.mechanic_family, 0) + 1
    assert set(train_counts.keys()) == set(GOAL_MECHANIC_FAMILIES)
    other_max = max(v for k, v in train_counts.items() if k != "goal_contact")
    assert train_counts["goal_contact"] > other_max, (
        f"Expected goal_contact to be upweighted by 1.25x over other families: {train_counts}"
    )

    val_counts: Dict[str, int] = {}
    for ep in val_eps:
        val_counts[ep.mechanic_family] = val_counts.get(ep.mechanic_family, 0) + 1
    assert val_counts == {fam: 10 for fam in GOAL_MECHANIC_FAMILIES}, f"Held-out val not strictly uniform: {val_counts}"


def test_v08_pillar3_cumulative_verified_goal_counter_cli_and_aggregation():
    f_init, _f_win, trs, prior_wins = _make_dual_clear_win_context()
    tok = _V08Tok()
    stub = _ScriptedBestOfKVLMStub(tok, [["@goal_clear(color=5)\n"], ["@goal_clear(color=9)\n"]])
    bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=_V08Processor(tok),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    # Level 1 deliberation verifies color=5
    bridge.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 1, "step": 50, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert bridge.cumulative_verified_goal_rules_count == 1

    # reset_level_state() clears per-level verified_goal_rules but PRESERVES cumulative counter!
    bridge.reset_level_state()
    assert len(bridge.verified_goal_rules) == 0
    assert bridge.cumulative_verified_goal_rules_count == 1

    # Level 2 deliberation verifies distinct rule color=9 -> cumulative increments to 2
    bridge.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 2, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert bridge.cumulative_verified_goal_rules_count == 2

    # reset_game_state() clears cumulative counter & Best-of-K telemetry!
    bridge.reset_game_state()
    assert bridge.cumulative_verified_goal_rules_count == 0
    assert len(bridge.cumulative_verified_goal_sigs) == 0

    # CLI flags & _aggregate_v08_diagnostics
    parser = build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.enable_v08_best_of_k_click is False
    assert defaults.v08_best_of_k == 4
    enabled = parser.parse_args(["--enable-v08-best-of-k-click", "--v08-best-of-k", "4"])
    assert enabled.enable_v08_best_of_k_click is True and enabled.v08_best_of_k == 4

    agg = _aggregate_v08_diagnostics(
        [
            {
                "v08_diagnostics": {
                    "zero_stall_vlm_calls": 0,
                    "zero_stall_vlm_calls_suppressed": 15,
                    "best_of_k_backup_calls": 4,
                    "best_of_k_backup_hits": 2,
                    "best_of_k_candidates_evaluated": 14,
                    "best_of_k_candidates_rejected_total": 11,
                    "clock_mask_resyncs": 1,
                    "playfield_scoped_laws_induced": 1,
                    "verified_goal_rules_cumulative_count": 3,
                }
            },
            {
                "v08_diagnostics": {
                    "zero_stall_vlm_calls": 0,
                    "zero_stall_vlm_calls_suppressed": 6,
                    "best_of_k_backup_calls": 2,
                    "best_of_k_backup_hits": 1,
                    "best_of_k_candidates_evaluated": 8,
                    "best_of_k_candidates_rejected_total": 6,
                    "clock_mask_resyncs": 2,
                    "playfield_scoped_laws_induced": 1,
                    "verified_goal_rules_cumulative_count": 2,
                }
            },
        ]
    )
    assert agg["zero_stall_vlm_calls"] == 0
    assert agg["zero_stall_vlm_calls_suppressed"] == 21
    assert agg["best_of_k_backup_calls"] == 6
    assert agg["best_of_k_backup_hits"] == 3
    assert agg["clock_mask_resyncs"] == 3
    assert agg["playfield_scoped_laws_induced"] == 2
    assert agg["verified_goal_rules_cumulative_count"] == 5


# ============================================================================
# Area 4: [CI-CRITICAL-2] Pure-Python Fallback When arcengine Is Unavailable
# ============================================================================


def test_v08_ci_arcengine_none_fallback_action4_and_action6(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "arcengine", None)

    agent = DarkSnailArc3Agent(max_actions=20, seed=0)
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2
    f0[20:26, 20:26] = 5

    # Simple action: ACTION4 -> .value == 4
    obs4 = SimpleNamespace(
        frame=[f0],
        available_actions=[4],
        levels_completed=0,
        state="NOT_FINISHED",
        game_id="synthetic_ci_fallback",
    )
    act4 = agent.choose_action([], obs4)
    assert int(act4.value) == 4

    # Complex click action: ACTION6 -> .value == 6 and populated .action_data.x / .action_data.y
    obs6 = SimpleNamespace(
        frame=[f0],
        available_actions=[6],
        levels_completed=0,
        state="NOT_FINISHED",
        game_id="synthetic_ci_fallback",
    )
    act6_a = agent.choose_action([], obs6)
    assert int(act6_a.value) == 6
    assert hasattr(act6_a, "action_data")
    assert isinstance(act6_a.action_data.x, int) and 0 <= act6_a.action_data.x < 64
    assert isinstance(act6_a.action_data.y, int) and 0 <= act6_a.action_data.y < 64

    # Subsequent ACTION6 must return an independent instance (never aliasing/mutating prior action_data!)
    act6_b = agent.choose_action([], obs6)
    assert int(act6_b.value) == 6
    assert act6_a is not act6_b


# ============================================================================
# Area 5: [GATE1-NOTE] Integrity Manifest, Scoped Wall-Clock Audit, Templates, Docs, Lean & Dry-Run
# ============================================================================


def test_v08_gate1_integrity_manifest_and_scoped_wall_clock_timers():
    game_id_re = re.compile(
        r"""["'](""" + "|".join(re.escape(gid) for gid in PUBLIC_25_GAME_IDS) + r""")["']"""
    )

    arc3_modules = sorted((REPO_ROOT / "darksnail").glob("arc3*.py"))
    assert len(arc3_modules) >= 9, f"Expected all refactored darksnail/arc3*.py modules, got {[p.name for p in arc3_modules]}"
    sidecar_modules = [
        REPO_ROOT / "darksnail" / "click_laws_v7.py",
        REPO_ROOT / "darksnail" / "goal_distiller_v5.py",
        REPO_ROOT / "darksnail" / "macro_options_v6.py",
        REPO_ROOT / "darksnail" / "jepa_sidecar.py",
    ]
    for path in arc3_modules + sidecar_modules:
        assert path.is_file(), f"Missing core module: {path}"
        text = path.read_text(encoding="utf-8")
        ast.parse(text, filename=str(path))
        hits = game_id_re.findall(text)
        assert not hits, f"ARC3_INTEGRITY_MANIFEST violation: game IDs {hits} in {path.name}"
        assert "arc_agi_3_environments" not in text, (
            f"ARC3_INTEGRITY_MANIFEST violation: env dir referenced in {path.name}"
        )

    # Scoped banned wall-clock timer check (do NOT ban pre-existing d959112 timers in
    # macro_options_v6.py or arc3_{dreamer,perception,world_model,external_baselines,system2}.py)
    timer_checked_modules = [
        REPO_ROOT / "darksnail" / "click_laws_v7.py",
        REPO_ROOT / "darksnail" / "goal_distiller_v5.py",
        REPO_ROOT / "darksnail" / "arc3.py",
        REPO_ROOT / "darksnail" / "arc3_primitives.py",
        REPO_ROOT / "darksnail" / "arc3_sheaf.py",
        REPO_ROOT / "darksnail" / "arc3_neural.py",
        REPO_ROOT / "darksnail" / "arc3_agent.py",
    ]
    for path in timer_checked_modules:
        src = path.read_text(encoding="utf-8")
        for banned_timer in ("perf_counter", "monotonic", "time.time"):
            assert banned_timer not in src, f"Banned wall-clock timer {banned_timer!r} found in {path.name}!"


def test_v08_templates_docs_lean_notebook_sanitizer_and_dry_run(tmp_path: Path):
    # 1. Cloud Run v0.8.0 YAML templates: placeholders, zero secrets, ALLOW_GATE3_OVERRIDE='0'
    p1_path = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "job_v08_phase1.template.yaml"
    p2_path = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "job_v08_phase2.template.yaml"
    doc_path = REPO_ROOT / "docs" / "DARKSNAIL_V08_BEST_OF_K_CLICK.md"
    nb_path = REPO_ROOT / "notebooks" / "darksnail_v08_best_of_k_click_colab.ipynb"
    lean_path = REPO_ROOT / "formalization" / "OcclusionTriad.lean"
    this_test_path = REPO_ROOT / "tests" / "test_v08_best_of_k_click.py"

    for lf_path in (p1_path, p2_path, doc_path, nb_path, this_test_path):
        assert lf_path.is_file(), f"Missing v0.8.0 deliverable: {lf_path}"
        assert b"\r\n" not in lf_path.read_bytes(), f"CRLF detected in {lf_path.name}!"

    p1_txt = p1_path.read_text(encoding="utf-8")
    p2_txt = p2_path.read_text(encoding="utf-8")
    doc_txt = doc_path.read_text(encoding="utf-8")

    for name, txt in ((p1_path.name, p1_txt), (p2_path.name, p2_txt), (doc_path.name, doc_txt)):
        assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(iam\.gserviceaccount\.com|gmail\.com)", txt), (
            f"Potential real email leaked in {name}"
        )
        assert not re.search(r"hf_[A-Za-z0-9]{12,}", txt), f"Potential HF token leaked in {name}"
        assert not re.search(r"gs://(?!<BUCKET>(?:/|$))[^/\s\"']+", txt), f"Concrete GCS bucket leaked in {name}"

    for req in (
        "apiVersion: run.googleapis.com/v1",
        "kind: Job",
        "nvidia-rtx-pro-6000",
        "gcsfuse.run.googleapis.com",
        "maxRetries: 0",
        "timeoutSeconds: '10800'",
        "<PROJECT_ID>",
        "<PROJECT_NUMBER>",
        "<REGION>",
        "<BUCKET>",
    ):
        assert req in p1_txt and req in p2_txt, f"Missing {req!r} in v0.8.0 Cloud Run templates"
    assert re.search(r"name:\s*ALLOW_GATE3_OVERRIDE\s+value:\s*'0'", p1_txt)
    assert re.search(r"name:\s*ALLOW_GATE3_OVERRIDE\s+value:\s*'0'", p2_txt)
    assert '"RUN_GOAL_LORA_TRAIN":true' in p1_txt and '"LORA_STEPS":56' in p1_txt and '"GOAL_CONTACT_WEIGHT":1.25' in p1_txt
    assert '"RUN_GOAL_LORA_TRAIN":false' in p2_txt and '"RUN_EVAL_ARMS":true' in p2_txt and '"V08_BEST_OF_K":4' in p2_txt
    assert "<PHASE1_RUN>" in p2_txt and "v08-phase2" in p2_txt

    # 2. GFM/KaTeX 22-rule math compliance audit on docs/DARKSNAIL_V08_BEST_OF_K_CLICK.md
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_gfm_math

    assert audit_gfm_math.audit_file(str(doc_path)) == 0, "DARKSNAIL_V08_BEST_OF_K_CLICK.md failed GFM math audit!"

    # 3. Lean 4 Theorems 17a & 17b present with zero sorry
    lean_txt = lean_path.read_text(encoding="utf-8")
    assert "theorem greedy_anchored_best_of_k_sound_dominance" in lean_txt
    assert "theorem playfield_subgrid_retrodiction_invariance" in lean_txt
    assert not re.search(r"\bsorry\b", lean_txt), "Found 'sorry' in formalization/OcclusionTriad.lean!"

    # 4. Notebook JSON, AST, pure literals, Cell 7 fixes, receipt sanitizer & --dry-run
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) >= 14

    has_params_tag = False
    code_cells = 0
    full_parts: List[str] = []
    for idx, cell in enumerate(cells):
        raw_src = cell.get("source", [])
        src = "".join(raw_src) if isinstance(raw_src, list) else str(raw_src)
        full_parts.append(src)
        if cell.get("cell_type") == "code":
            code_cells += 1
            tree = ast.parse(src, filename=f"darksnail_v08_best_of_k_click_colab.ipynb#cell_{idx}")
            if "parameters" in (cell.get("metadata", {}).get("tags") or []):
                has_params_tag = True
                for node in tree.body:
                    if isinstance(node, ast.Assign):
                        assert isinstance(node.value, ast.Constant), f"Non-literal param in Cell {idx}: {ast.dump(node)}"
    assert code_cells == 7 and has_params_tag

    full_nb_text = "\n".join(full_parts)
    for tok_req in (
        "LORA_STEPS = 56",
        "GOAL_CONTACT_WEIGHT = 1.25",
        "V08_BEST_OF_K = 4",
        "ALLOW_GATE3_OVERRIDE = 0",
        "PRETRAINED_V08_LORA_PATH",
        "enable_v08_best_of_k_click",
        "sanitize_receipt_obj",
        "write_sanitized_json",
        "gs://<BUCKET>",
        "gemma4_arc3_v08_goal_dsl_stiefel_lora.safetensors",
        "v08_goal_lora_train_receipt.json",
        "v08_best_of_k_click_diagnostics.png",
        "max_lvl * 1.24",
        "{rv:.4f}%",
        'set_yscale("symlog", linthresh=5)',
        "0.90",
        "0.80",
        "0.15",
    ):
        assert tok_req in full_nb_text, f"v0.8.0 notebook missing required token: {tok_req}"

    runner = REPO_ROOT / "scripts" / "gcp_gpu_runner" / "run_headless_notebook.py"
    dry_out = tmp_path / "gcp_dry_run_v08"
    proc = subprocess.run(
        [
            sys.executable,
            str(runner),
            "--notebook",
            str(nb_path),
            "--model-dir",
            "/mnt/models/gemma-4-31B-it",
            "--output-dir",
            str(dry_out),
            "--gcs-upload",
            "gs://<BUCKET>/darksnail-runs/v08-dry-run",
            "--params-json",
            '{"SMOKE_TEST":false,"ARC3_SEED":0,"MAX_ACTIONS":1000,"RUN_GOAL_LORA_TRAIN":true,"RUN_EVAL_ARMS":false,"LORA_STEPS":56}',
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"v0.8.0 notebook --dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    dry_plan = json.loads(proc.stdout)
    assert dry_plan["parameters"]["RUN_GOAL_LORA_TRAIN"] is True
    assert dry_plan["parameters"]["LORA_STEPS"] == 56


# ============================================================================
# Area 6: DarkSnail v0.8.1 Surgical Hotfix Regression Tests ([V081-FIX-1..3] & [V081-HYGIENE])
# ============================================================================


def test_v081_fix2_sharp_logit_topk_diversity_dedup_and_win_grounded_gating():
    # 1. Sharp-logit (p_1 = 0.95) mathematical diversity proof:
    #    v0.8.0 (T=0.55, top_p=0.92) collapses nucleus to 1 token; v0.8.1 (T=1.10, top_k=12) retains >= 2 unique tokens!
    k_vocab = 12
    logits = torch.zeros(k_vocab, dtype=torch.float64)
    logits[1:] = float(np.log((0.05 / (k_vocab - 1)) / 0.95))
    p_base = torch.softmax(logits, dim=-1)
    assert abs(float(p_base[0]) - 0.95) < 1e-6

    # v0.8.0 nucleus (T=0.55, top_p=0.92): greedy token alone exceeds 0.92 -> collapses to 1 token
    p_v080 = torch.softmax(logits / 0.55, dim=-1)
    sorted_p, sorted_idx = torch.sort(p_v080, descending=True)
    cum_p = torch.cumsum(sorted_p, dim=-1)
    keep_mask = (cum_p - sorted_p) <= 0.92
    keep_mask[0] = True
    assert int(keep_mask.sum().item()) == 1, "Expected v0.8.0 T=0.55/top_p=0.92 to collapse to 1 token!"
    p_v080_masked = torch.zeros_like(p_v080)
    p_v080_masked[sorted_idx[keep_mask]] = sorted_p[keep_mask]
    p_v080_masked = p_v080_masked / p_v080_masked.sum()
    gen_a = torch.Generator().manual_seed(2026)
    draws_v080 = torch.multinomial(p_v080_masked, num_samples=64, replacement=True, generator=gen_a).tolist()
    assert len(set(draws_v080)) == 1

    # v0.8.1 non-collapsing top_k=12, T=1.10 (no top_p): retains all 12 tokens -> >= 2 unique draws
    p_v081 = torch.softmax(logits / 1.10, dim=-1)
    gen_b = torch.Generator().manual_seed(2026)
    draws_v081 = torch.multinomial(p_v081, num_samples=64, replacement=True, generator=gen_b).tolist()
    assert len(set(draws_v081)) >= 2, f"Expected T=1.10/top_k=12 diversity >= 2 unique tokens, got {set(draws_v081)}"

    # 2. Win-grounded gating: prior_win_transitions=[] (Level 1) MUST NOT run vacuous backup calls!
    f_init, _f_win, trs, prior_wins = _make_dual_clear_win_context()
    tok_l1 = _V08Tok()
    stub_l1 = _ScriptedBestOfKVLMStub(tok_l1, [["@goal_clear(color=3)\n"], ["@goal_clear(color=5)\n"] * 3])
    bridge_l1 = Arc3System2Bridge(
        lh_model=stub_l1,
        tokenizer=tok_l1,
        processor=_V08Processor(tok_l1),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    bridge_l1.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 0, "step": 25, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=[],
        goal_dsl_mode=True,
    )
    assert len(stub_l1.call_kwargs) == 1, "Level-1 call with prior_win_transitions=[] must not run Step-2 backup!"
    assert bridge_l1.best_of_k_backup_calls == 0

    # 3. Live Step-2 kwargs (temperature=1.10, top_k=12, no top_p) + duplicate skipping & unique counter!
    tok_bk = _V08Tok()
    stub_bk = _ScriptedBestOfKVLMStub(
        tok_bk,
        [
            ["@goal_clear(color=3)\n"],
            [
                "@goal_clear(color=3)\n",  # exact duplicate of Rank-0 -> skipped!
                "@goal_clear(color=3)\n",  # duplicate again -> skipped!
                "@goal_clear(color=5)\n",  # unique valid hit -> selected!
            ],
        ],
    )
    bridge_bk = Arc3System2Bridge(
        lh_model=stub_bk,
        tokenizer=tok_bk,
        processor=_V08Processor(tok_bk),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    res_bk = bridge_bk.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 1, "step": 100, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    assert len(stub_bk.call_kwargs) == 2
    bk_kw = stub_bk.call_kwargs[1]
    assert bk_kw["temperature"] == pytest.approx(1.10)
    assert bk_kw["top_k"] == 12
    assert bk_kw["top_p"] is None, f"v0.8.1 backup must omit top_p, got top_p={bk_kw['top_p']!r}"
    assert len(res_bk.verified_goal_rules) == 1
    assert res_bk.verified_goal_rules[0].params.get("color") == 5
    assert bridge_bk.best_of_k_unique_backup_candidates == 1
    assert res_bk.diagnostics["best_of_k_unique_backup_candidates"] == 1

    # Surface through agent.get_v08_diagnostics() and _aggregate_v08_diagnostics()
    ag = DarkSnailArc3Agent(
        max_actions=20,
        seed=0,
        enable_v05_stall_solver=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
        enable_v08_best_of_k_click=True,
        v08_best_of_k=4,
    )
    ag.system2_bridge = bridge_bk
    d8 = ag.get_v08_diagnostics()
    assert d8["best_of_k_unique_backup_candidates"] == 1
    agg = _aggregate_v08_diagnostics([{"v08_diagnostics": d8}, {"v08_diagnostics": {"best_of_k_unique_backup_candidates": 4}}])
    assert agg["best_of_k_unique_backup_candidates"] == 5


def test_v081_fix1_true_zero_progress_wake_gate_restores_l1_carryover_and_early_l2():
    f0 = np.zeros((64, 64), dtype=np.int32)
    f0[10:14, 10:14] = 2
    f0[20:24, 20:24] = 5

    def _make_agent_and_stub():
        tok = _V08Tok()
        stub = _ScriptedBestOfKVLMStub(tok, [["@goal_clear(color=5)\n"]])
        ag = DarkSnailArc3Agent(
            max_actions=60,
            seed=0,
            system2_policy="retrodiction_compiler",
            enable_jepa_sidecar=True,
            enable_vljepa_gate=True,
            enable_v05_stall_solver=True,
            enable_vlm_goal_dsl=True,
            enable_v06_macro_causal=True,
            enable_v07_falsification_click=True,
            enable_v08_best_of_k_click=True,
            v08_best_of_k=4,
        )
        ag.lh_model = stub
        ag.lh_tokenizer = tok
        ag.gemma4_shell = SimpleNamespace(d_model=512)
        ag.system2_bridge = Arc3System2Bridge(
            lh_model=stub,
            tokenizer=tok,
            processor=_V08Processor(tok),
            enable_dsl_generation=True,
            system2_mode="multimodal",
            system2_policy="retrodiction_compiler",
            goal_dsl_mode=True,
            goal_dsl_best_of_k=4,
        )
        return ag, stub

    # 1. steps_since_progress == 0 -> SUPPRESSED even when OPINE surprise/no-progress triggers wake!
    ag0, stub0 = _make_agent_and_stub()
    ag0.enable_vljepa_gate = False
    ag0.current_game_id = "syn_fix1_z"
    ag0.current_level = 1
    ag0.level_step_count = 30
    ag0.v05_stall_active = False
    ag0.steps_since_progress = 0
    ag0.consecutive_no_progress = 10  # triggers base wake_gate_ok=True so v0.8.1 zero-progress gate must suppress!
    ag0.last_ontology_error = 1.0
    ag0.steps_since_gemma4_call = 100
    obs_l2 = SimpleNamespace(frame=[f0], available_actions=[1, 2, 3, 4], levels_completed=1, state="NOT_FINISHED", game_id="syn_fix1_z")
    ag0.choose_action([], obs_l2)
    assert len(stub0.call_kwargs) == 0
    assert ag0.get_v08_diagnostics()["zero_stall_vlm_calls"] == 0
    assert ag0.get_v08_diagnostics()["zero_stall_vlm_calls_suppressed"] >= 1

    # 2. Level 1 (current_level == 0, v05_stall_active == False, steps_since_progress >= 1) -> ALLOWED for carryover!
    ag1, stub1 = _make_agent_and_stub()
    ag1.enable_vljepa_gate = False
    ag1.current_game_id = "syn_fix1_l1"
    ag1.current_level = 0
    ag1.level_step_count = 40
    ag1.world_model.register_state(f0, step_idx=0)  # already visited so steps_since_progress does not reset to 0
    ag1.v05_stall_active = False
    ag1.steps_since_progress = 25
    ag1.last_ontology_error = 1.0
    ag1.steps_since_gemma4_call = 100
    obs_l1 = SimpleNamespace(frame=[f0], available_actions=[1, 2, 3, 4], levels_completed=0, state="NOT_FINISHED", game_id="syn_fix1_l1")
    ag1.choose_action([], obs_l1)
    assert len(stub1.call_kwargs) >= 1, "v0.8.1 must allow Level-1 wake when steps_since_progress >= 1!"
    assert ag1.get_v08_diagnostics()["zero_stall_vlm_calls"] == 0

    # 3. Early Level 2 (current_level == 1, v05_stall_active == False, steps_since_progress >= 1) -> ALLOWED early!
    ag2, stub2 = _make_agent_and_stub()
    ag2.enable_vljepa_gate = False
    ag2.current_game_id = "syn_fix1_l2"
    ag2.current_level = 1
    ag2.level_step_count = 40
    ag2.world_model.register_state(f0, step_idx=0)
    ag2.v05_stall_active = False
    ag2.steps_since_progress = 25
    ag2.last_ontology_error = 1.0
    ag2.steps_since_gemma4_call = 100
    obs_l2_e = SimpleNamespace(frame=[f0], available_actions=[1, 2, 3, 4], levels_completed=1, state="NOT_FINISHED", game_id="syn_fix1_l2")
    ag2.choose_action([], obs_l2_e)
    assert len(stub2.call_kwargs) >= 1, "v0.8.1 must allow early Level-2 wake when steps_since_progress >= 1!"
    assert ag2.get_v08_diagnostics()["zero_stall_vlm_calls"] == 0


def test_v081_fix2_fix3_multiwin_backup_suppression_and_rank_aware_fusion_cap():
    f_init, f_win, trs, prior_wins = _make_dual_clear_win_context()

    # 1. Multi-win (n_prior_wins = 2, tu93-style) backup suppression in DarkSnailArc3Agent:
    #    When n_prior_wins >= 2 with unfalsified empirical predicates and _v05_steps_since_best_h < 120,
    #    deliberate_with_gemma4_system2 passes goal_dsl_best_of_k = 1 (0 Step-2 backup calls!).
    tok = _V08Tok()
    stub = _ScriptedBestOfKVLMStub(tok, [["@goal_clear(color=3)\n"], ["@goal_clear(color=5)\n"] * 3])
    ag = DarkSnailArc3Agent(
        max_actions=60,
        seed=0,
        system2_policy="retrodiction_compiler",
        enable_jepa_sidecar=True,
        enable_v05_stall_solver=True,
        enable_vlm_goal_dsl=True,
        enable_v06_macro_causal=True,
        enable_v07_falsification_click=True,
        enable_v08_best_of_k_click=True,
        v08_best_of_k=4,
    )
    ag.lh_model = stub
    ag.lh_tokenizer = tok
    ag.gemma4_shell = SimpleNamespace(d_model=512)
    ag.system2_bridge = Arc3System2Bridge(
        lh_model=stub,
        tokenizer=tok,
        processor=_V08Processor(tok),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    assert ag.v05_goal_distiller is not None
    ag.v05_goal_distiller.record_level_win(f_init, f_init, 4, f_win, level_idx=1, ego_colors={2})
    ag.v05_goal_distiller.record_level_win(f_init, f_init, 4, f_win, level_idx=2, ego_colors={2})
    ag.v05_goal_distiller.reset_level_reference(f_init, ego_colors={2})
    ag.current_level = 2
    ag._v05_steps_since_best_h = 40  # < 120 -> empirical distiller still active!
    ag.v05_stall_active = True

    ag.deliberate_with_gemma4_system2(
        cur_hash="s0",
        frame_2d=f_init,
        avail=[1, 2, 3, 4],
        candidate_actions=[(0.7, 4, None)],
        system2_policy="retrodiction_compiler",
    )
    assert len(stub.call_kwargs) == 1, "Multi-win active empirical distiller must suppress Step-2 backup (pass@1)!"
    assert ag.system2_bridge.best_of_k_backup_calls == 0

    # 2. Rank-aware & multi-win fusion cap (vlm_w = 0.35 vs 1.2) + selected_rank stamping on compiled VLM heuristics
    #    Verify selected_rank stamping via Arc3System2Bridge:
    tok_r0 = _V08Tok()
    bridge_r0 = Arc3System2Bridge(
        lh_model=_ScriptedBestOfKVLMStub(tok_r0, [["@goal_clear(color=5)\n"]]),
        tokenizer=tok_r0,
        processor=_V08Processor(tok_r0),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    bridge_r0.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 1, "step": 50, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    h_r0 = bridge_r0.get_executable_goal_heuristic()
    assert callable(h_r0) and int(getattr(h_r0, "selected_rank", -1)) == 0

    tok_r1 = _V08Tok()
    bridge_r1 = Arc3System2Bridge(
        lh_model=_ScriptedBestOfKVLMStub(tok_r1, [["@goal_clear(color=3)\n"], ["@goal_clear(color=5)\n"] * 3]),
        tokenizer=tok_r1,
        processor=_V08Processor(tok_r1),
        enable_dsl_generation=True,
        system2_mode="multimodal",
        system2_policy="retrodiction_compiler",
        goal_dsl_mode=True,
        goal_dsl_best_of_k=4,
    )
    bridge_r1.deliberate(
        grid_64x64=f_init,
        candidate_actions=[(0.7, 4, None)],
        state_summary={"level": 1, "step": 50, "state_hash": "s0"},
        recent_transitions=trs,
        prior_win_transitions=prior_wins,
        goal_dsl_mode=True,
    )
    h_r1 = bridge_r1.get_executable_goal_heuristic()
    assert callable(h_r1) and int(getattr(h_r1, "selected_rank", -1)) >= 1

    # Fusion weight check on f_win_c5_only (color 5 cleared -> VLM h=0.0; color 9 untouched -> rel h > 0):
    f_c5_only = f_init.copy()
    f_c5_only[16:19, 16:19] = 0
    # Distiller with 1 prior win (n_prior_wins = 1)
    dist1 = CrossLevelRelationalGoalDistiller(enable_role_predicates=False, enable_v07_predicates=True)
    f_only_c9 = f_init.copy()
    f_only_c9[28:31, 28:31] = 0  # L1 cleared ONLY color 9 -> on f_c5_only, rel_h == 1.0 while VLM(color=5) == 0.0!
    dist1.record_level_win(f_init, f_init, 4, f_only_c9, level_idx=1, ego_colors={2})
    dist1.reset_level_reference(f_init, ego_colors={2})
    dist1.score_goal_distance(f_init, state_hash="i1", ego_colors={2}, observe=True)
    beam1 = StallGuidedBeamPlanner(dist1, CrossResetPrefixTabu())
    rel_h = dist1.score_goal_distance(f_c5_only, state_hash="c5", ego_colors={2}, observe=False)
    assert rel_h == pytest.approx(1.0, abs=1e-5)

    # Case A: n_prior_wins=1, selected_rank=0 -> full vlm_w = 1.2 -> (1.0*1.0 + 1.2*0.0) / 2.2
    fused_r0_w1 = beam1.evaluate_fused_heuristic(
        f_c5_only, vlm_goal_heuristic=h_r0, vlm_init_scale=9.0, observe=False
    )
    assert fused_r0_w1 == pytest.approx(1.0 / 2.2, abs=1e-3)

    # Case B: n_prior_wins=1, selected_rank>=1 (backup hit) -> capped vlm_w = 0.35 -> (1.0*1.0 + 0.35*0.0) / 1.35
    fused_r1_w1 = beam1.evaluate_fused_heuristic(
        f_c5_only, vlm_goal_heuristic=h_r1, vlm_init_scale=9.0, observe=False
    )
    assert fused_r1_w1 == pytest.approx(1.0 / 1.35, abs=1e-3)

    # Case C: n_prior_wins=2, selected_rank=0 (multi-win empirical priority) -> capped vlm_w = 0.35 -> 1.0 / 1.35
    dist2 = CrossLevelRelationalGoalDistiller(enable_role_predicates=False, enable_v07_predicates=True)
    dist2.record_level_win(f_init, f_init, 4, f_only_c9, level_idx=1, ego_colors={2})
    dist2.record_level_win(f_init, f_init, 4, f_only_c9, level_idx=2, ego_colors={2})
    dist2.reset_level_reference(f_init, ego_colors={2})
    dist2.score_goal_distance(f_init, state_hash="i2", ego_colors={2}, observe=True)
    beam2 = StallGuidedBeamPlanner(dist2, CrossResetPrefixTabu())
    fused_r0_w2 = beam2.evaluate_fused_heuristic(
        f_c5_only, vlm_goal_heuristic=h_r0, vlm_init_scale=9.0, observe=False
    )
    assert fused_r0_w2 == pytest.approx(1.0 / 1.35, abs=1e-3)


def test_v081_hygiene_runner_receipt_gcs_auto_sanitization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from scripts.gcp_gpu_runner import run_headless_notebook as rhn

    fake_nb = tmp_path / "mini.ipynb"
    fake_nb.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}), encoding="utf-8")
    out_dir = tmp_path / "out"

    seen_upload_uris: List[str] = []

    def _fake_exec(input_nb: Path, output_nb: Path, **kwargs: Any) -> str:
        output_nb.write_text(input_nb.read_text(encoding="utf-8"), encoding="utf-8")
        return "papermill"

    def _fake_upload(local_dir: Path, gcs_uri: str) -> List[str]:
        seen_upload_uris.append(gcs_uri)
        return [f"{gcs_uri}/runner_receipt.json", f"{gcs_uri}/mini_executed.ipynb"]

    monkeypatch.setattr(rhn, "_execute_notebook", _fake_exec)
    monkeypatch.setattr(rhn, "_upload_directory_to_gcs", _fake_upload)

    real_uri = "gs://secret-real-bucket-999/darksnail-runs/v081-test"
    rc = rhn.main(
        [
            "--notebook",
            str(fake_nb),
            "--output-dir",
            str(out_dir),
            "--gcs-upload",
            real_uri,
        ]
    )
    assert rc == 0
    # Runtime upload MUST still use the real GCS URI
    assert seen_upload_uris == [real_uri]

    receipts = list(out_dir.glob("runner_receipt_*.json"))
    assert len(receipts) == 1
    raw_txt = receipts[0].read_text(encoding="utf-8")
    assert "secret-real-bucket-999" not in raw_txt, f"Concrete GCS bucket leaked in runner receipt:\n{raw_txt}"
    data = json.loads(raw_txt)
    assert data["gcs_upload"] == "gs://<BUCKET>/darksnail-runs/v081-test"
    assert data["uploaded_gcs_uris"] == [
        "gs://<BUCKET>/darksnail-runs/v081-test/runner_receipt.json",
        "gs://<BUCKET>/darksnail-runs/v081-test/mini_executed.ipynb",
    ]
