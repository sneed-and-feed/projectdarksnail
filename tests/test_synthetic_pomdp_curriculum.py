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
    CandidateCompletion,
    DEFAULT_FORBIDDEN_SPLIT_TOKENS,
    StiefelLoRAConfig,
    VerifierGatedAutoTuner,
    inject_stiefel_lora,
)
from darksnail.synthetic_pomdp_curriculum import (
    DSL_SYSTEM_PROMPT,
    GRID_HEIGHT,
    GRID_WIDTH,
    MECHANIC_FAMILIES,
    SyntheticCurriculumEpisode,
    SyntheticGridPOMDPCurriculum,
    build_balanced_val_batches,
    build_verifier_gated_curriculum_split,
    encode_episode_prompt_ids,
    episodes_to_candidates,
    evaluate_dsl_completions_on_episodes,
    format_episode_prompt,
    merge_on_policy_and_offline_candidates,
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


# ============================================================================
# 5. DSL System Prompt, Chat-Template Formatting & Balanced Val Batches
# ============================================================================


class _MockChatTemplateTokenizer(_ByteModTokenizer):
    """Mock Gemma-4-style tokenizer exposing `chat_template` and `apply_chat_template`."""

    def __init__(self, vocab_size: int = 96, *, include_bos: bool = False, fail_template: bool = False):
        super().__init__(vocab_size=vocab_size)
        self.chat_template = "{{ messages[0]['content'] }}"
        self.bos_token = "<bos>" if include_bos else None
        self.fail_template = bool(fail_template)
        self.calls: List[dict] = []

    def apply_chat_template(
        self,
        messages: List[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        self.calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
            }
        )
        if self.fail_template:
            raise RuntimeError("simulated chat template failure")
        assert tokenize is False
        assert add_generation_prompt is True
        prefix = "<bos>" if self.bos_token else ""
        content = messages[0]["content"]
        return f"{prefix}<start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n"


def test_dsl_system_prompt_schema_and_zero_leakage() -> None:
    for predicate in ("@fluent", "@latch_guard", "@subgoal", "@spatial_focus"):
        assert predicate in DSL_SYSTEM_PROMPT

    assert "Output ONLY" in DSL_SYSTEM_PROMPT
    assert "integer IDs" in DSL_SYSTEM_PROMPT
    assert "A6(x,y)" in DSL_SYSTEM_PROMPT
    assert estimate_token_count(DSL_SYSTEM_PROMPT) <= 180

    # Zero forbidden split tokens or leaked ARC-3 game IDs
    forbidden = {t.lower() for t in DEFAULT_FORBIDDEN_SPLIT_TOKENS}
    prompt_tokens = set(re.split(r"[^a-z0-9]+", DSL_SYSTEM_PROMPT.lower()))
    assert not (prompt_tokens & forbidden)
    for leaked_id in ("ls20", "ft09", "vc33", "as66", "sp80", "lp85", "arc-agi-3", "arc3"):
        assert leaked_id not in DSL_SYSTEM_PROMPT.lower()


def test_format_episode_prompt_chat_template_and_fallback() -> None:
    gen = SyntheticGridPOMDPCurriculum(seed=20260404, split="val", render_blueprints=False)
    ep = gen.generate_episode("latch_guard", episode_idx=0)

    # 1. Mock chat-template tokenizer (Gemma-4-style turns)
    chat_tok = _MockChatTemplateTokenizer(vocab_size=96)
    prompt_chat = format_episode_prompt(ep, chat_tok)
    assert prompt_chat.startswith("<start_of_turn>user\n")
    assert prompt_chat.endswith("<end_of_turn>\n<start_of_turn>model\n")
    assert DSL_SYSTEM_PROMPT in prompt_chat
    assert ep.briefing_text in prompt_chat
    assert len(chat_tok.calls) == 1

    # Bit-identical between repeated calls (train vs eval parity)
    assert format_episode_prompt(ep, chat_tok) == prompt_chat

    # 2. Plain tokenizer without chat_template falls back to `f"{body}\nDSL Rules:\n"`
    plain_tok = _ByteModTokenizer(vocab_size=96)
    prompt_plain = format_episode_prompt(ep, plain_tok)
    assert prompt_plain == f"{DSL_SYSTEM_PROMPT}\n\n{ep.briefing_text}\nDSL Rules:\n"

    # 3. Failing apply_chat_template degrades gracefully to the same fallback
    failing_tok = _MockChatTemplateTokenizer(vocab_size=96, fail_template=True)
    prompt_fail = format_episode_prompt(ep, failing_tok)
    assert prompt_fail == f"{DSL_SYSTEM_PROMPT}\n\n{ep.briefing_text}\nDSL Rules:\n"

    # 4. Opt-out flags for legacy/raw briefing mode
    prompt_raw = format_episode_prompt(
        ep, chat_tok, include_dsl_instructions=False, use_chat_template=False
    )
    assert prompt_raw == ep.briefing_text

    # 5. BOS-token deduplication when apply_chat_template already emits `<bos>`
    bos_tok = _MockChatTemplateTokenizer(vocab_size=96, include_bos=True)
    cands = episodes_to_candidates([ep], bos_tok, include_negatives=False, max_prompt_tokens=2048)
    assert len(cands) == len(ep.positive_dsl_completions)
    expected_prompt_ids = bos_tok.encode(format_episode_prompt(ep, bos_tok), add_special_tokens=False)
    assert cands[0].prompt_ids.tolist() == expected_prompt_ids


def test_build_balanced_val_batches_spans_all_families_and_integrates_with_tuner() -> None:
    splits = build_verifier_gated_curriculum_split(
        n_train=10,
        n_val=20,  # 4 per family across all 5 families
        seed=20260405,
        render_blueprints=False,
    )
    train_eps = splits["train"]
    val_eps = splits["val"]

    chat_tok = _MockChatTemplateTokenizer(vocab_size=96)

    # Skewed input order: group all episodes by family to verify balanced per-family capping
    skewed_val = sorted(val_eps, key=lambda ep: ep.mechanic_family)
    val_batches = build_balanced_val_batches(
        skewed_val,
        chat_tok,
        max_per_family=2,
        max_prompt_tokens=64,
    )
    # 5 families * 2 per family = 10 balanced (1, T) tensors
    assert len(val_batches) == len(MECHANIC_FAMILIES) * 2
    for batch in val_batches:
        assert isinstance(batch, torch.Tensor)
        assert batch.dtype == torch.long
        assert batch.dim() == 2 and batch.shape[0] == 1 and batch.shape[1] >= 2

    # Verify each batch matches the exact (prompt_ids + positive_completion_ids) encoding
    expected_by_family: Dict[str, int] = {fam: 0 for fam in MECHANIC_FAMILIES}
    expected_seqs: List[List[int]] = []
    for ep in skewed_val:
        if expected_by_family[ep.mechanic_family] >= 2:
            continue
        p_ids = chat_tok.encode(format_episode_prompt(ep, chat_tok), add_special_tokens=True)[-64:]
        c_ids = chat_tok.encode(ep.positive_dsl_completions[0], add_special_tokens=False)
        expected_seqs.append(p_ids + c_ids)
        expected_by_family[ep.mechanic_family] += 1

    assert all(cnt == 2 for cnt in expected_by_family.values())
    assert [b.squeeze(0).tolist() for b in val_batches] == expected_seqs

    # Feed balanced multi-family val_batches directly into VerifierGatedAutoTuner.tune_step
    train_candidates = episodes_to_candidates(
        train_eps,
        chat_tok,
        include_negatives=True,
        max_prompt_tokens=64,
    )
    model = _TinyCausalLM(vocab_size=96, d_model=32, num_layers=2, seed=77)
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
    tuner = VerifierGatedAutoTuner(model, lr=2e-2, lr_a=1e-2, strict_leakage_raise=True)

    receipt = tuner.tune_step(
        train_candidates,
        val_batch=val_batches,
        beta_kl=0.02,
        min_retrodiction_acc=1.0,
        min_vision_margin=0.0,
        max_val_regression=0.05,
        strict_retrodiction=True,
    )
    assert receipt.val_loss_before is not None
    assert receipt.val_loss_after is not None
    assert receipt.updated is True
    assert receipt.rolled_back is False
    assert receipt.max_stiefel_error <= 1e-5


def test_evaluate_dsl_completions_format_content_split() -> None:
    """
    Tests `format_content_split` (arXiv:2612.25872) in `evaluate_dsl_completions_on_episodes`:
    cleanly separates format-only syntactic parsing (`format_parse_rate=1.0,
    content_clean_pass_given_parsed=0.0`) from genuine retrodiction-verified rules (`1.0 / 1.0`).
    """
    splits = build_verifier_gated_curriculum_split(
        n_train=0,
        n_val=5,
        seed=20261221,
        render_blueprints=False,
    )
    val_eps = splits["val"]
    assert len(val_eps) == 5

    # 1. Genuine verified rules -> format=1.0, content|parsed=1.0, e2e=1.0
    pos_texts = [ep.positive_dsl_completions[0] for ep in val_eps]
    pos_res = evaluate_dsl_completions_on_episodes(val_eps, pos_texts, strict_retrodiction=True)
    pos_split = pos_res["format_content_split"]
    assert pos_split["format_parse_rate"] == pytest.approx(1.0)
    assert pos_split["content_clean_pass_given_parsed"] == pytest.approx(1.0)
    assert pos_split["content_verified_rule_rate_given_parsed"] == pytest.approx(1.0)
    assert pos_split["end_to_end_clean_pass_rate"] == pytest.approx(1.0)

    # 2. Syntactically valid but semantically WRONG rules -> format=1.0, content|parsed=0.0, e2e=0.0
    neg_texts = [ep.hard_negative_dsl_completions[0] for ep in val_eps]
    neg_res = evaluate_dsl_completions_on_episodes(val_eps, neg_texts, strict_retrodiction=True)
    neg_split = neg_res["format_content_split"]
    assert neg_split["format_parse_rate"] == pytest.approx(1.0)
    assert neg_split["content_clean_pass_given_parsed"] == pytest.approx(0.0)
    assert neg_split["content_verified_rule_rate_given_parsed"] == pytest.approx(0.0)
    assert neg_split["end_to_end_clean_pass_rate"] == pytest.approx(0.0)

    # 3. Mixed: 2 verified, 2 parseable wrong, 1 unparseable -> format=0.8, content|parsed=0.5, e2e=0.4
    mixed_texts = [
        val_eps[0].positive_dsl_completions[0],
        val_eps[1].positive_dsl_completions[0],
        val_eps[2].hard_negative_dsl_completions[0],
        val_eps[3].hard_negative_dsl_completions[0],
        "this output contains no @rule syntax whatsoever",
    ]
    mixed_res = evaluate_dsl_completions_on_episodes(val_eps, mixed_texts, strict_retrodiction=True)
    mixed_split = mixed_res["format_content_split"]
    assert mixed_split["format_parse_rate"] == pytest.approx(4.0 / 5.0)
    assert mixed_split["content_clean_pass_given_parsed"] == pytest.approx(2.0 / 4.0)
    assert mixed_split["content_verified_rule_rate_given_parsed"] == pytest.approx(
        mixed_res["verified_rule_rate"]
    )
    assert mixed_split["end_to_end_clean_pass_rate"] == pytest.approx(2.0 / 5.0)

    # 4. Zero parseable outputs -> content_clean_pass_given_parsed safely returns 0.0 (no ZeroDivisionError)
    unparseable_res = evaluate_dsl_completions_on_episodes(
        val_eps, ["prose only"] * 5, strict_retrodiction=True
    )
    unp_split = unparseable_res["format_content_split"]
    assert unp_split["format_parse_rate"] == pytest.approx(0.0)
    assert unp_split["content_clean_pass_given_parsed"] == pytest.approx(0.0)
    assert unp_split["content_verified_rule_rate_given_parsed"] == pytest.approx(0.0)
    assert unp_split["end_to_end_clean_pass_rate"] == pytest.approx(0.0)

    # 5. Empty episode list -> all format_content_split metrics are 0.0
    empty_res = evaluate_dsl_completions_on_episodes([], [], strict_retrodiction=True)
    empty_split = empty_res["format_content_split"]
    assert empty_split == {
        "format_parse_rate": 0.0,
        "content_clean_pass_given_parsed": 0.0,
        "content_verified_rule_rate_given_parsed": 0.0,
        "end_to_end_clean_pass_rate": 0.0,
    }


def test_enable_thinking_head_tail_truncation_and_masked_val_labels() -> None:
    """
    Verifies Run 3 Loop B upgrades:
      1. `enable_thinking=False` is forwarded to Gemma-4-style `apply_chat_template`.
      2. `encode_episode_prompt_ids(..., preserve_head_tail=True)` keeps both leading
         header/system-prompt tokens and trailing model-turn tokens under tight budgets.
      3. `build_balanced_val_batches(..., mask_prompt_labels=True)` emits completion-only
         `-100`-masked label dicts that score cleanly in `VerifierGatedAutoTuner.tune_step`.
    """

    class _ThinkingChatTokenizer(_MockChatTemplateTokenizer):
        def apply_chat_template(
            self,
            messages: List[dict],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = True,
        ) -> str:
            self.calls.append(
                {
                    "messages": messages,
                    "tokenize": tokenize,
                    "add_generation_prompt": add_generation_prompt,
                    "enable_thinking": enable_thinking,
                }
            )
            prefix = "<bos>" if self.bos_token else ""
            think_tag = "<|thought|>" if enable_thinking else ""
            return (
                f"{prefix}<start_of_turn>user\n{messages[0]['content']}"
                f"<end_of_turn>\n<start_of_turn>model\n{think_tag}"
            )

    splits = build_verifier_gated_curriculum_split(
        n_train=5, n_val=10, seed=20260409, render_blueprints=False
    )
    ep = splits["val"][0]
    tok = _ThinkingChatTokenizer(vocab_size=96, include_bos=True)

    rendered = format_episode_prompt(ep, tok, enable_thinking=False)
    assert "<|thought|>" not in rendered
    assert tok.calls[-1]["enable_thinking"] is False

    # Head+tail preservation under tight token budget (64 < full prompt length)
    full_ids = tok.encode(rendered, add_special_tokens=False)
    assert len(full_ids) > 64
    bounded_ids = encode_episode_prompt_ids(
        ep, tok, max_prompt_tokens=64, enable_thinking=False, preserve_head_tail=True
    )
    assert len(bounded_ids) == 64
    assert bounded_ids[:32] == full_ids[:32]
    assert bounded_ids[-32:] == full_ids[-32:]

    # Masked balanced val batches: prompt tokens are -100, completion tokens match exact IDs
    masked_batches = build_balanced_val_batches(
        splits["val"],
        tok,
        max_per_family=1,
        max_prompt_tokens=64,
        enable_thinking=False,
        preserve_head_tail=True,
        mask_prompt_labels=True,
    )
    assert len(masked_batches) == len(MECHANIC_FAMILIES)
    for b in masked_batches:
        assert isinstance(b, dict)
        assert set(b.keys()) == {"input_ids", "labels"}
        inp = b["input_ids"]
        lbl = b["labels"]
        assert inp.shape == lbl.shape and inp.shape[0] == 1
        assert int((lbl[0, :64] == -100).all().item()) == 1
        assert int((lbl[0, 64:] == inp[0, 64:]).all().item()) == 1

    # End-to-end integration with VerifierGatedAutoTuner.evaluate_loss / tune_step
    train_cands = episodes_to_candidates(
        splits["train"],
        tok,
        include_negatives=True,
        max_prompt_tokens=64,
        enable_thinking=False,
        preserve_head_tail=True,
    )
    model = _TinyCausalLM(vocab_size=96, d_model=32, num_layers=2, seed=101)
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
    tuner = VerifierGatedAutoTuner(model, lr=2e-2, lr_a=1e-2, strict_leakage_raise=True)
    rec = tuner.tune_step(
        train_cands,
        val_batch=masked_batches,
        beta_kl=0.02,
        apex_neg_weight=0.25,
        use_asft_weighting=False,
        max_val_regression=0.5,
    )
    assert rec.updated is True
    assert rec.val_loss_before is not None and rec.val_loss_after is not None
    assert rec.val_loss_after < rec.val_loss_before


# ============================================================================
# 6. Weighted Training Curriculum & On-Policy/Offline Candidate Mixing
# ============================================================================


def test_weighted_family_curriculum_oversampling_and_uniform_val() -> None:
    """
    Verifies weighted training oversampling (`family_weights`) in
    `build_verifier_gated_curriculum_split` while keeping validation strictly uniform,
    disjoint, zero-leakage, and 100% strictly retrodiction-verified.
    """
    weights = {"latch_guard": 2.0, "spatial_focus_hud": 1.5}
    splits = build_verifier_gated_curriculum_split(
        n_train=70,
        n_val=25,
        seed=20260404,
        render_blueprints=False,
        family_weights=weights,
    )
    train_eps = splits["train"]
    val_eps = splits["val"]

    assert len(train_eps) == 70
    assert len(val_eps) == 25

    train_counts: Dict[str, int] = {fam: 0 for fam in MECHANIC_FAMILIES}
    val_counts: Dict[str, int] = {fam: 0 for fam in MECHANIC_FAMILIES}
    for ep in train_eps:
        train_counts[ep.mechanic_family] += 1
    for ep in val_eps:
        val_counts[ep.mechanic_family] += 1

    # Every family gets >= 1 in train; oversampled families strictly exceed baseline families
    assert all(cnt >= 1 for cnt in train_counts.values())
    assert sum(train_counts.values()) == 70
    for base_fam in ("fluent_conservation", "fluent_delta", "cavity_subgoal"):
        assert train_counts["latch_guard"] > train_counts["spatial_focus_hud"] > train_counts[base_fam]

    # Validation split remains strictly uniformly balanced (25 / 5 = 5 per family)
    for fam in MECHANIC_FAMILIES:
        assert val_counts[fam] == 5, f"Expected 5 val episodes for {fam}, got {val_counts[fam]}"

    # 100% unique IDs and strictly disjoint train/val IDs & frame hashes
    train_ids = {ep.episode_id for ep in train_eps}
    val_ids = {ep.episode_id for ep in val_eps}
    assert len(train_ids) == 70
    assert len(val_ids) == 25
    assert train_ids.isdisjoint(val_ids)

    train_sigs = {(_grid_digest(ep.frames[0]), _grid_digest(ep.frames[-1])) for ep in train_eps}
    val_sigs = {(_grid_digest(ep.frames[0]), _grid_digest(ep.frames[-1])) for ep in val_eps}
    assert train_sigs.isdisjoint(val_sigs)

    # 100% zero leakage + 100% strict positive verification & hard-negative rejection
    forbidden = {t.lower() for t in DEFAULT_FORBIDDEN_SPLIT_TOKENS}
    for ep in train_eps + val_eps:
        tokens = set(re.split(r"[^a-z0-9]+", f"{ep.source_tag} {ep.split} {ep.episode_id}".lower()))
        assert not (tokens & forbidden)
        for pos_text in ep.positive_dsl_completions:
            parsed = parse_dsl_hypotheses(pos_text)
            assert len(parsed) >= 1
            for rule in parsed:
                ok, acc, support = verify_hypothesis_retrodiction(
                    rule, ep.transitions, strict_retrodiction=True
                )
                assert ok is True and acc == pytest.approx(1.0) and support >= 1
        for neg_text in ep.hard_negative_dsl_completions:
            parsed = parse_dsl_hypotheses(neg_text)
            assert len(parsed) >= 1
            assert any(
                (not ok) or (acc < 1.0)
                for ok, acc, _ in (
                    verify_hypothesis_retrodiction(r, ep.transitions, strict_retrodiction=True)
                    for r in parsed
                )
            )

    # Extreme weights still guarantee >= 1 episode per family when n_train >= 5
    extreme = build_verifier_gated_curriculum_split(
        n_train=10,
        n_val=5,
        seed=20260404,
        render_blueprints=False,
        family_weights={"latch_guard": 100.0, "fluent_conservation": 0.01},
    )
    ext_counts: Dict[str, int] = {fam: 0 for fam in MECHANIC_FAMILIES}
    for ep in extreme["train"]:
        ext_counts[ep.mechanic_family] += 1
    assert sum(ext_counts.values()) == 10
    assert all(cnt >= 1 for cnt in ext_counts.values())
    assert ext_counts["latch_guard"] == 6

    # Invalid weights raise ValueError
    with pytest.raises(ValueError):
        build_verifier_gated_curriculum_split(
            n_train=10, n_val=5, render_blueprints=False, family_weights={"unknown_fam": 2.0}
        )
    with pytest.raises(ValueError):
        build_verifier_gated_curriculum_split(
            n_train=10, n_val=5, render_blueprints=False, family_weights={"latch_guard": 0.0}
        )


def test_merge_on_policy_and_offline_candidates_priority_dedup_and_zero_leakage() -> None:
    """
    Verifies `merge_on_policy_and_offline_candidates`:
      1. Exact `(prompt_ids_tuple, completion_text.strip())` deduplication.
      2. All unique on-policy candidates placed strictly FIRST (winners & real failures).
      3. Total negatives capped at `max_total_negatives` while preserving all unique positives.
      4. Zero-leakage preservation (excludes forbidden split/source_tag or non-None `game_id`).
      5. Clean end-to-end integration with `VerifierGatedAutoTuner.tune_step`.
    """
    splits = build_verifier_gated_curriculum_split(
        n_train=5,
        n_val=0,
        seed=20260410,
        render_blueprints=False,
    )
    train_eps = splits["train"]
    tok = _ByteModTokenizer(vocab_size=96)
    offline = episodes_to_candidates(
        train_eps,
        tok,
        include_negatives=True,
        max_prompt_tokens=64,
    )

    ep0 = train_eps[0]
    ep1 = train_eps[1]
    p0_ids = encode_episode_prompt_ids(ep0, tok, max_prompt_tokens=64, preserve_head_tail=False)
    p1_ids = encode_episode_prompt_ids(ep1, tok, max_prompt_tokens=64, preserve_head_tail=False)

    # On-policy winner duplicating offline positive (with extra whitespace to test .strip() dedup)
    on_policy_pos_dup = CandidateCompletion(
        prompt_ids=torch.tensor(p0_ids, dtype=torch.long),
        completion_ids=torch.tensor(tok.encode(ep0.positive_dsl_completions[0]), dtype=torch.long),
        completion_text=f"  {ep0.positive_dsl_completions[0]}  ",
        transitions=ep0.transitions,
        vision_margin=0.40,
        source_tag="synthetic_pomdp_train_on_policy",
        split="train",
        game_id=None,
    )
    # Real on-policy model failure (prefix/wrong-syntax failure)
    fail_text = "@fluent(color=c7, op=conserved, action=A3)"
    on_policy_fail_1 = CandidateCompletion(
        prompt_ids=torch.tensor(p1_ids, dtype=torch.long),
        completion_ids=torch.tensor(tok.encode(fail_text), dtype=torch.long),
        completion_text=fail_text,
        transitions=ep1.transitions,
        vision_margin=0.05,
        source_tag="synthetic_pomdp_train_on_policy",
        split="train",
        game_id=None,
    )
    # Exact duplicate of on-policy failure (should be deduplicated)
    on_policy_fail_dup = CandidateCompletion(
        prompt_ids=list(p1_ids),
        completion_ids=tok.encode(fail_text),
        completion_text=f" {fail_text}\n",
        transitions=ep1.transitions,
        vision_margin=0.05,
        source_tag="synthetic_pomdp_train_on_policy",
        split="train",
        game_id=None,
    )
    # Leakage-tagged candidates that MUST be excluded
    leak_split = CandidateCompletion(
        prompt_ids=p0_ids,
        completion_ids=tok.encode(ep0.positive_dsl_completions[0]),
        completion_text="@fluent(color=1, op=conserved, action=1)",
        transitions=ep0.transitions,
        vision_margin=0.5,
        source_tag="synthetic_pomdp_train",
        split="test",
        game_id=None,
    )
    leak_game = CandidateCompletion(
        prompt_ids=p0_ids,
        completion_ids=tok.encode(ep0.positive_dsl_completions[0]),
        completion_text="@fluent(color=2, op=conserved, action=1)",
        transitions=ep0.transitions,
        vision_margin=0.5,
        source_tag="synthetic_pomdp_train",
        split="train",
        game_id="ls20",
    )

    on_policy = [on_policy_pos_dup, on_policy_fail_1, on_policy_fail_dup, leak_split, leak_game]
    merged = merge_on_policy_and_offline_candidates(
        on_policy,
        offline,
        max_total_negatives=4,
    )

    # On-policy unique candidates come strictly FIRST
    assert merged[0] is on_policy_pos_dup
    assert merged[1] is on_policy_fail_1

    # Zero duplicate `(prompt_ids_tuple, completion_text.strip())` pairs
    keys = [
        (
            tuple(int(x) for x in (c.prompt_ids.tolist() if isinstance(c.prompt_ids, torch.Tensor) else c.prompt_ids)),
            c.completion_text.strip(),
        )
        for c in merged
    ]
    assert len(keys) == len(set(keys))

    # Zero leakage in merged output
    forbidden = {t.lower() for t in DEFAULT_FORBIDDEN_SPLIT_TOKENS}
    for cand in merged:
        assert cand.game_id is None
        toks = set(re.split(r"[^a-z0-9]+", f"{cand.source_tag} {cand.split}".lower()))
        assert not (toks & forbidden)

    # All unique positives preserved (same total as offline unique positives), negatives capped at 4
    expected_pos_count = sum(len(ep.positive_dsl_completions) for ep in train_eps)
    model = _TinyCausalLM(vocab_size=96, d_model=32, num_layers=2, seed=55)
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
    tuner = VerifierGatedAutoTuner(model, lr=2e-2, lr_a=1e-2, strict_leakage_raise=True)
    rec = tuner.tune_step(
        merged,
        beta_kl=0.02,
        apex_neg_weight=0.25,
        max_negatives=4,
        strict_retrodiction=True,
    )
    assert rec.updated is True
    assert rec.num_leakage_blocked == 0
    assert rec.num_accepted == expected_pos_count
    assert rec.num_rejected == 4

    # max_total_negatives=0 keeps only verified positives
    pos_only = merge_on_policy_and_offline_candidates(on_policy, offline, max_total_negatives=0)
    assert len(pos_only) == expected_pos_count
    assert pos_only[0] is on_policy_pos_dup

    with pytest.raises(ValueError):
        merge_on_policy_and_offline_candidates(on_policy, offline, max_total_negatives=-1)
