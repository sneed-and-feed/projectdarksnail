"""Unit & integration tests for darksnail.synthetic_pomdp_curriculum (Wave A Track 2)."""

from __future__ import annotations

import hashlib
import math
import re
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from darksnail.arc3_system2 import (
    ObservedTransition,
    estimate_token_count,
    parse_dsl_hypotheses,
    verify_hypothesis_retrodiction,
)
from darksnail.auto_finetune import (
    DEFAULT_FORBIDDEN_SPLIT_TOKENS,
    StiefelLoRAConfig,
    VerifierGatedAutoTuner,
    inject_stiefel_lora,
)
from darksnail.synthetic_pomdp_curriculum import (
    GRID_HEIGHT,
    GRID_WIDTH,
    MECHANIC_FAMILIES,
    SyntheticCurriculumEpisode,
    SyntheticGridPOMDPCurriculum,
    build_verifier_gated_curriculum_split,
    episodes_to_candidates,
    evaluate_dsl_completions_on_episodes,
)


# ============================================================================
# Lightweight Mock Tokenizer & Tiny CausalLM for CPU Integration Tests
# ============================================================================


class _ByteModTokenizer:
    """Fast deterministic character/byte-level tokenizer mapping into [1, vocab_size - 1]."""

    def __init__(self, vocab_size: int = 96):
        self.vocab_size = int(vocab_size)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = [(b % (self.vocab_size - 2)) + 2 for b in text.encode("utf-8")]
        if add_special_tokens:
            return [1] + ids
        return ids


class _TinySelfAttn(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h, dh = self.num_heads, self.head_dim
        q = self.q_proj(x).view(bsz, seq, h, dh).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq, h, dh).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq, h, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)
        causal = torch.triu(torch.ones((seq, seq), device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq, dim)
        return self.o_proj(out)


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.self_attn = _TinySelfAttn(d_model, num_heads=4)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 96, d_model: int = 32, num_layers: int = 2, seed: int = 7):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="llama",
            hidden_size=d_model,
            num_hidden_layers=num_layers,
            vocab_size=vocab_size,
        )
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.decoder_layers = nn.ModuleList([_TinyDecoderLayer(d_model) for _ in range(num_layers)])
        self.model = SimpleNamespace(layers=self.decoder_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        for layer in self.decoder_layers:
            h = layer(h)
        return SimpleNamespace(logits=self.lm_head(h))


def _grid_digest(grid: np.ndarray) -> str:
    return hashlib.blake2b(np.ascontiguousarray(grid, dtype=np.int32).tobytes(), digest_size=8).hexdigest()


# ============================================================================
# 1. Structural & Visual Contract Across All 5 Mechanic Families
# ============================================================================


@pytest.mark.parametrize("family", MECHANIC_FAMILIES)
def test_each_mechanic_family_structure_and_blueprint(family: str) -> None:
    gen = SyntheticGridPOMDPCurriculum(seed=20260404, split="train", render_blueprints=True)
    ep = gen.generate_episode(family, episode_idx=0)

    assert isinstance(ep, SyntheticCurriculumEpisode)
    assert ep.mechanic_family == family
    assert ep.split == "train"
    assert ep.source_tag == "synthetic_pomdp_train"

    # Grids: (64, 64) int32 in 0..15
    assert len(ep.frames) >= 4
    for frame in ep.frames:
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (GRID_HEIGHT, GRID_WIDTH)
        assert frame.dtype == np.int32
        assert int(frame.min()) >= 0
        assert int(frame.max()) <= 15

    # Real ObservedTransition records with exact pixel/color/bbox telemetry
    assert len(ep.transitions) == len(ep.frames) - 1
    for tr in ep.transitions:
        assert isinstance(tr, ObservedTransition)
        assert tr.prev_frame is not None and tr.prev_frame.shape == (64, 64)
        assert tr.next_frame is not None and tr.next_frame.shape == (64, 64)
        assert tr.delta_pixels == int(np.sum(tr.prev_frame != tr.next_frame))
        assert tr.color_deltas is not None and len(tr.color_deltas) == 16
        if tr.delta_pixels > 0:
            assert tr.changed_bbox is not None
            y0, x0, y1, x1 = tr.changed_bbox
            assert 0 <= y0 <= y1 < 64 and 0 <= x0 <= x1 < 64
        else:
            assert tr.changed_bbox is None

    # 256x256 RGB blueprint image rendered via render_annotated_blueprint
    assert isinstance(ep.blueprint_image, Image.Image)
    assert ep.blueprint_image.mode == "RGB"
    assert ep.blueprint_image.size == (256, 256)

    # Compact Arc3System2Bridge briefing text
    assert isinstance(ep.briefing_text, str) and len(ep.briefing_text) > 40
    assert ep.briefing_text.startswith("STATE ")
    assert "GOALS " in ep.briefing_text
    assert "CANDS\n" in ep.briefing_text
    assert "DSL:" in ep.briefing_text
    assert "Best[0-9]:" in ep.briefing_text
    assert estimate_token_count(ep.briefing_text) <= 400

    # Grounded vision margin ordering
    assert 0.0 <= ep.negative_vision_margin < ep.positive_vision_margin <= math.log(2.0)

    # Toggle render_blueprints=False stays snappy and returns None
    ep_fast = gen.generate_episode(family, episode_idx=1, render_blueprint=False)
    assert ep_fast.blueprint_image is None


# ============================================================================
# 2. 100% Positive Retrodiction Pass & 100% Hard-Negative Rejection
# ============================================================================


def test_100_percent_positive_verification_and_hard_negative_failure_all_families() -> None:
    splits = build_verifier_gated_curriculum_split(
        n_train=50,
        n_val=25,
        seed=20260404,
        render_blueprints=False,
    )
    all_episodes = splits["train"] + splits["val"]
    assert len(all_episodes) == 75

    family_counts: Dict[str, int] = {fam: 0 for fam in MECHANIC_FAMILIES}
    total_positives = 0
    total_negatives = 0

    for ep in all_episodes:
        family_counts[ep.mechanic_family] += 1
        assert len(ep.positive_dsl_completions) >= 1
        assert len(ep.hard_negative_dsl_completions) >= 2

        # Every positive completion must parse cleanly & pass strict retrodiction at 1.0
        for pos_text in ep.positive_dsl_completions:
            parsed = parse_dsl_hypotheses(pos_text)
            assert len(parsed) >= 1, f"Failed to parse positive DSL: {pos_text!r}"
            for rule in parsed:
                ok, acc, support = verify_hypothesis_retrodiction(
                    rule,
                    ep.transitions,
                    strict_retrodiction=True,
                )
                assert ok is True, f"Positive rule failed strict retrodiction ({ep.mechanic_family}): {rule.raw}"
                assert acc == pytest.approx(1.0), f"Positive acc != 1.0: {rule.raw}"
                assert support >= 1
            total_positives += 1

        # Every hard negative must parse as valid DSL and FAIL strict retrodiction
        for neg_text in ep.hard_negative_dsl_completions:
            parsed = parse_dsl_hypotheses(neg_text)
            assert len(parsed) >= 1, f"Hard negative was unparseable DSL: {neg_text!r}"
            any_failed = False
            for rule in parsed:
                ok, acc, _ = verify_hypothesis_retrodiction(
                    rule,
                    ep.transitions,
                    strict_retrodiction=True,
                )
                if not ok or acc < 1.0:
                    any_failed = True
            assert any_failed, f"Hard negative unexpectedly passed strict retrodiction ({ep.mechanic_family}): {neg_text!r}"
            total_negatives += 1

    # Balanced across all 5 families (50/5=10 train + 25/5=5 val = 15 per family)
    for fam, cnt in family_counts.items():
        assert cnt == 15, f"Unbalanced family count for {fam}: {cnt}"
    assert total_positives >= 150
    assert total_negatives >= 150


# ============================================================================
# 3. Zero-Leakage & Train/Val Disjointness Guarantees
# ============================================================================


def test_zero_leakage_and_train_val_disjointness() -> None:
    splits = build_verifier_gated_curriculum_split(
        n_train=40,
        n_val=20,
        seed=20260404,
        render_blueprints=False,
    )
    train_eps = splits["train"]
    val_eps = splits["val"]

    assert len(train_eps) == 40
    assert len(val_eps) == 20

    # Episode IDs are 100% unique and strictly disjoint
    train_ids = {ep.episode_id for ep in train_eps}
    val_ids = {ep.episode_id for ep in val_eps}
    assert len(train_ids) == 40
    assert len(val_ids) == 20
    assert train_ids.isdisjoint(val_ids)

    # Episode frame signatures (first + last frame hashes) are strictly disjoint
    train_sigs = {(_grid_digest(ep.frames[0]), _grid_digest(ep.frames[-1])) for ep in train_eps}
    val_sigs = {(_grid_digest(ep.frames[0]), _grid_digest(ep.frames[-1])) for ep in val_eps}
    assert train_sigs.isdisjoint(val_sigs)

    # Zero forbidden eval/test tokens in source_tag, split, or episode_id
    forbidden = {t.lower() for t in DEFAULT_FORBIDDEN_SPLIT_TOKENS}
    for ep in train_eps:
        assert ep.split == "train"
        assert ep.source_tag == "synthetic_pomdp_train"
        tokens = set(re.split(r"[^a-z0-9]+", f"{ep.source_tag} {ep.split} {ep.episode_id}".lower()))
        assert not (tokens & forbidden)

    for ep in val_eps:
        assert ep.split == "val"
        assert ep.source_tag == "synthetic_pomdp_val"
        tokens = set(re.split(r"[^a-z0-9]+", f"{ep.source_tag} {ep.split} {ep.episode_id}".lower()))
        assert not (tokens & forbidden)

    # Determinism check: identical seed reproduces bit-identical episodes
    splits_repeat = build_verifier_gated_curriculum_split(
        n_train=10,
        n_val=5,
        seed=20260404,
        render_blueprints=False,
    )
    for a, b in zip(train_eps[:10], splits_repeat["train"]):
        assert a.episode_id == b.episode_id
        assert a.positive_dsl_completions == b.positive_dsl_completions
        assert np.array_equal(a.frames[0], b.frames[0])
        assert np.array_equal(a.frames[-1], b.frames[-1])


# ============================================================================
# 4. End-to-End Integration with VerifierGatedAutoTuner & Held-Out Evaluator
# ============================================================================


def test_end_to_end_verifier_gated_autotuner_and_evaluator() -> None:
    splits = build_verifier_gated_curriculum_split(
        n_train=10,  # 2 per family across all 5 families
        n_val=5,     # 1 per family across all 5 families
        seed=991122,
        render_blueprints=False,
    )
    train_eps = splits["train"]
    val_eps = splits["val"]

    tokenizer = _ByteModTokenizer(vocab_size=96)

    # Convert train episodes (positives + hard negatives) & val episodes (positives only)
    train_candidates = episodes_to_candidates(
        train_eps,
        tokenizer,
        include_negatives=True,
        max_prompt_tokens=64,
    )
    val_candidates = episodes_to_candidates(
        val_eps,
        tokenizer,
        include_negatives=False,
        max_prompt_tokens=64,
    )

    expected_positives = sum(len(ep.positive_dsl_completions) for ep in train_eps)
    expected_negatives = sum(len(ep.hard_negative_dsl_completions) for ep in train_eps)
    assert len(train_candidates) == expected_positives + expected_negatives
    assert all(c.source_tag == "synthetic_pomdp_train" and c.split == "train" and c.game_id is None for c in train_candidates)
    assert all(c.source_tag == "synthetic_pomdp_val" and c.split == "val" and c.game_id is None for c in val_candidates)

    # Inject Stiefel-LoRA onto tiny mock CausalLM
    model = _TinyCausalLM(vocab_size=96, d_model=32, num_layers=2, seed=42)
    inject_stiefel_lora(
        model,
        StiefelLoRAConfig(
            rank=4,
            alpha=8.0,
            target_modules=("q_proj", "o_proj"),
            only_global_layers=False,
            adapter_dtype="float32",
            seed=2026,
        ),
    )

    base_weights_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not name.endswith(".lora_A") and not name.endswith(".lora_B")
    }

    tuner = VerifierGatedAutoTuner(model, lr=5e-2, lr_a=2e-2, strict_leakage_raise=True)

    # Verify strict vision-margin gating rejects ungrounded negatives even before retrodiction
    scored_vis = tuner.score_candidates(
        train_candidates,
        min_retrodiction_acc=1.0,
        min_vision_margin=0.10,
        strict_retrodiction=True,
    )
    assert sum(1 for sc in scored_vis if sc.accepted) == expected_positives
    assert sum(1 for sc in scored_vis if not sc.accepted) == expected_negatives
    assert all(
        "vision_margin_below_threshold" in sc.rejection_reason
        for sc in scored_vis
        if not sc.accepted
    )

    # Run multi-step Loop B fine-tuning with default min_vision_margin=0.0 so negatives hit retrodiction gate
    losses: List[float] = []
    for _ in range(4):
        receipt = tuner.tune_step(
            train_candidates,
            val_batch=val_candidates,
            beta_kl=0.02,
            min_retrodiction_acc=1.0,
            min_vision_margin=0.0,
            max_val_regression=0.5,
            strict_retrodiction=True,
        )
        assert receipt.updated is True
        assert receipt.rolled_back is False
        assert receipt.num_accepted == expected_positives
        assert receipt.num_rejected == expected_negatives
        assert receipt.num_leakage_blocked == 0
        assert receipt.max_stiefel_error <= 1e-5
        assert all(
            "failed_retrodiction" in sc.rejection_reason
            for sc in receipt.scored_candidates
            if not sc.accepted
        )
        losses.append(receipt.nll_loss)

    # Loss must strictly drop over training steps
    assert losses[-1] < losses[0], f"Expected NLL to drop, got {losses}"

    # Frozen base weights must remain bit-for-bit untouched
    for name, before in base_weights_before.items():
        after = dict(model.named_parameters())[name]
        assert torch.equal(before, after), f"Frozen base weight '{name}' was modified!"

    # Held-out validation evaluator: exact metrics on positives, negatives, and mixed generations
    pos_texts = [ep.positive_dsl_completions[0] for ep in val_eps]
    pos_metrics = evaluate_dsl_completions_on_episodes(val_eps, pos_texts, strict_retrodiction=True)
    assert pos_metrics["num_episodes"] == 5
    assert pos_metrics["parse_rate"] == pytest.approx(1.0)
    assert pos_metrics["verified_rule_rate"] == pytest.approx(1.0)
    assert pos_metrics["episode_clean_pass_rate"] == pytest.approx(1.0)
    assert pos_metrics["mean_retrodiction_acc"] == pytest.approx(1.0)
    assert set(pos_metrics["per_family"].keys()) == set(MECHANIC_FAMILIES)
    for fam in MECHANIC_FAMILIES:
        assert pos_metrics["per_family"][fam]["episode_clean_pass_rate"] == pytest.approx(1.0)

    neg_texts = [ep.hard_negative_dsl_completions[0] for ep in val_eps]
    neg_metrics = evaluate_dsl_completions_on_episodes(val_eps, neg_texts, strict_retrodiction=True)
    assert neg_metrics["parse_rate"] == pytest.approx(1.0)
    assert neg_metrics["verified_rule_rate"] == pytest.approx(0.0)
    assert neg_metrics["episode_clean_pass_rate"] == pytest.approx(0.0)

    # Mixed batch: 2 positive, 2 hard negative, 1 unparseable garbage -> exact fractions
    mixed_texts = [
        val_eps[0].positive_dsl_completions[0],
        val_eps[1].positive_dsl_completions[0],
        val_eps[2].hard_negative_dsl_completions[0],
        val_eps[3].hard_negative_dsl_completions[0],
        "no valid dsl rule here at all",
    ]
    mixed_metrics = evaluate_dsl_completions_on_episodes(val_eps, mixed_texts, strict_retrodiction=True)
    assert mixed_metrics["num_episodes"] == 5
    assert mixed_metrics["parse_rate"] == pytest.approx(4.0 / 5.0)
    assert mixed_metrics["episode_clean_pass_rate"] == pytest.approx(2.0 / 5.0)
    assert mixed_metrics["total_verified_rules"] >= 2
    assert mixed_metrics["total_rejected_rules"] >= 2
