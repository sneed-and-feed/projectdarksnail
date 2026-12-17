"""
Iteration-4 LongBench QASPER Calibration, Two-Axis Wagner Abstention & `legacy_clean` Prompt Suite.

Verifies:
1. Auto-calibrated `WagnerAnswerabilityProbe` on imbalanced `39/9` (`81.25% / 18.75%`) hidden states
   with `>= 0.98` AUROC where uncalibrated `t = 0.5` causes `> 20%` false abstentions while
   `threshold=None` (`self.calibrated_threshold`) achieves `<= 3%` false abstentions and high
   unanswerable recall.
2. High-dimensional (`D = 5376`, Gemma 4 31B) optimization stability on `39/9` calibration splits.
3. Wagner Two-Axis Gating (`arXiv:2607.08456`): preserving concrete, high-confidence (`>= 0.75`)
   extractive spans in `[0.5 * t, t)` while overriding low-confidence or lexically hedged outputs
   and deeply unanswerable (`< 0.5 * t`) contexts.
4. `.to_state_dict()` / `.from_state_dict()` serialization roundtrip (class, instance, and
   `torch.load(..., weights_only=True)`).
5. `QASPER_PROMPT_LEGACY_CLEAN` (`prompt_style="legacy_clean"`) single-mention formatting and
   single-pass `max_ctx=10240` middle truncation.
6. End-to-end `evaluate_qasper_comparison(..., abstention_threshold=None, prompt_style="legacy_clean")`
   integration with live generation logit confidence extraction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

import darksnail.longbench as lb
from darksnail.longbench import (
    QASPER_PROMPT,
    QASPER_PROMPT_LEGACY_CLEAN,
    QASPER_PROMPT_V2,
    WagnerAnswerabilityProbe,
    build_qasper_prompt_ids,
    compute_binary_auroc,
    evaluate_qasper_comparison,
)


# ============================================================================
# Deterministic Tokenizer & Synthetic Hidden-State Generators
# ============================================================================


class _DeterministicChatTokenizer:
    """Whitespace chat tokenizer with deterministic token IDs for QASPER prompt & decode tests."""

    chat_template = "dummy-gemma4-chat"
    pad_token_id = 0
    eos_token_id = [1, 106]

    def __init__(self) -> None:
        self.last_enable_thinking = None
        self._vocab: Dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<bos>": 2,
            "<user>": 3,
            "<model>": 4,
            "<think>": 5,
            "\n": 6,
        }
        self._inv: Dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _tok_ids(self, text: str) -> List[int]:
        ids: List[int] = []
        for w in text.split():
            if w not in self._vocab:
                idx = len(self._vocab)
                self._vocab[w] = idx
                self._inv[idx] = w
            ids.append(self._vocab[w])
        return ids

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self._tok_ids(text)

    def __call__(self, text: str, add_special_tokens: bool = True, return_tensors: str = None, **kwargs):
        ids = self._tok_ids(text)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        specials = {0, 1, 2, 3, 4, 5, 106} if skip_special_tokens else set()
        pieces = []
        for raw_i in ids:
            i = int(raw_i)
            if i in specials:
                continue
            pieces.append(self._inv.get(i, "tok"))
        out = " ".join(pieces)
        return out.replace(" \n ", "\n").replace(" \n", "\n")

    def apply_chat_template(
        self,
        messages: List[Dict[str, str]],
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        return_tensors: str = "pt",
    ) -> torch.Tensor:
        self.last_enable_thinking = enable_thinking
        content = messages[0]["content"]
        prefix = [2, 3, 3, 3, 3, 3]
        suffix = [4, 4, 4, 4, 5, 4] if enable_thinking else [4, 4, 4, 4, 4, 4]
        ids = prefix + self._tok_ids(content) + suffix
        return torch.tensor([ids], dtype=torch.long)


def _make_imbalanced_qasper_hidden_states(
    n_pos: int,
    n_neg: int,
    dim: int,
    axis: torch.Tensor,
    *,
    hard_fraction: float = 0.36,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates realistic Layer-29 hidden states under QASPER's ~81%/19% class imbalance:
    - Direct extractive answerable items sit at high positive projection (`+5.2`).
    - Hard multi-hop answerable items (~36% of answerables) sit near `+0.25`.
    - Unanswerable items cluster tightly in the missing-evidence basin (`-0.65`).
    Under regularized logistic fitting, AUROC exceeds `0.98`, yet `p = 0.5` cuts right
    through the hard-answerable cluster (`> 20%` false abstentions).
    """
    n_hard = int(round(hard_fraction * n_pos))
    n_easy = n_pos - n_hard
    proj_easy = torch.randn(n_easy, 1) * 0.35 + 5.20
    proj_hard = torch.randn(n_hard, 1) * 0.14 + 0.25
    proj_unans = torch.randn(n_neg, 1) * 0.15 - 0.65

    h_pos = torch.randn(n_pos, dim) * 0.08 + torch.cat([proj_easy, proj_hard], dim=0) * axis.unsqueeze(0)
    h_neg = torch.randn(n_neg, dim) * 0.08 + proj_unans * axis.unsqueeze(0)
    X = torch.cat([h_pos, h_neg], dim=0)
    y = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)], dim=0)
    return X, y


# ============================================================================
# 1. Imbalanced 39/9 Auto-Calibration (`t = 0.5` >20% FA vs `threshold=None` <=3% FA)
# ============================================================================


def test_imbalanced_39_9_auto_calibrated_probe_eliminates_false_abstentions():
    torch.manual_seed(20261204)
    D = 64
    axis = torch.randn(D)
    axis = axis / axis.norm()

    X_train, y_train = _make_imbalanced_qasper_hidden_states(39, 9, D, axis)
    X_eval, y_eval = _make_imbalanced_qasper_hidden_states(195, 45, D, axis)
    assert int((y_train == 1).sum().item()) == 39
    assert int((y_train == 0).sum().item()) == 9

    probe = WagnerAnswerabilityProbe(hidden_dim=D, l2_reg=25.0)
    fit_metrics = probe.fit(X_train, y_train, max_false_abstention_rate=0.03)

    # Verify required metrics keys and strong rank discrimination (>= 0.98 AUROC)
    assert "calibrated_threshold" in fit_metrics
    assert "train_false_abstention_rate" in fit_metrics
    assert fit_metrics["calibrated_threshold"] == pytest.approx(probe.calibrated_threshold)
    assert fit_metrics["train_false_abstention_rate"] == pytest.approx(probe.train_false_abstention_rate)
    assert fit_metrics["train_auroc"] >= 0.98
    assert fit_metrics["train_false_abstention_rate"] <= 0.03

    eval_probs = probe.predict_proba(X_eval)
    eval_auroc = compute_binary_auroc(eval_probs, y_eval)
    assert eval_auroc >= 0.98, f"Expected >= 0.98 held-out AUROC, got {eval_auroc:.4f}"

    eval_ans_mask = y_eval == 1
    eval_unans_mask = y_eval == 0

    # Uncalibrated t=0.5 cuts through the hard-answerable subpopulation (> 20% false abstentions!)
    abstain_uncal_train = probe.should_abstain(X_train[y_train == 1], threshold=0.5)
    abstain_uncal_eval = probe.should_abstain(X_eval[eval_ans_mask], threshold=0.5)
    fa_rate_05_train = float(abstain_uncal_train.float().mean().item())
    fa_rate_05_eval = float(abstain_uncal_eval.float().mean().item())
    assert fa_rate_05_train > 0.20, f"Expected >20% train FA at t=0.5, got {fa_rate_05_train:.3f}"
    assert fa_rate_05_eval > 0.20, f"Expected >20% eval FA at t=0.5, got {fa_rate_05_eval:.3f}"

    # Auto-calibrated threshold=None keeps false abstentions <= 3% with high unanswerable recall!
    assert probe.calibrated_threshold < 0.5
    abstain_cal_eval_ans = probe.should_abstain(X_eval[eval_ans_mask], threshold=None)
    abstain_cal_eval_unans = probe.should_abstain(X_eval[eval_unans_mask], threshold=None)
    fa_rate_cal = float(abstain_cal_eval_ans.float().mean().item())
    unans_recall_cal = float(abstain_cal_eval_unans.float().mean().item())

    assert fa_rate_cal <= 0.03, f"Expected <=3% eval FA at calibrated threshold, got {fa_rate_cal:.4f}"
    assert unans_recall_cal >= 0.80, f"Expected high (>=80%) unanswerable recall, got {unans_recall_cal:.3f}"


def test_high_dim_gemma4_5376_probe_stability_on_39_9():
    """Verifies dimension-scaled learning rate prevents step explosion at Gemma 4 31B `D = 5376`."""
    torch.manual_seed(20261205)
    D = 5376
    basis = torch.randn(12, D) / (12.0 ** 0.5)
    axis = basis[0] / basis[0].norm()

    z_ans = torch.randn(159, 12) @ basis + 0.65 * axis * (D ** 0.5)
    z_unans = torch.randn(39, 12) @ basis - 0.65 * axis * (D ** 0.5)
    X_tr = torch.cat([z_ans[:39], z_unans[:9]], dim=0)
    y_tr = torch.cat([torch.ones(39), torch.zeros(9)], dim=0)
    X_te = torch.cat([z_ans[39:], z_unans[9:]], dim=0)
    y_te = torch.cat([torch.ones(120), torch.zeros(30)], dim=0)

    probe = WagnerAnswerabilityProbe(hidden_dim=D, l2_reg=1.0)
    metrics = probe.fit(X_tr, y_tr, lr=0.25, steps=200, max_false_abstention_rate=0.03)
    assert metrics["train_auroc"] >= 0.98
    assert metrics["train_false_abstention_rate"] <= 0.03

    probs_te = probe.predict_proba(X_te)
    assert compute_binary_auroc(probs_te, y_te) >= 0.98
    fa_te = float(probe.should_abstain(X_te[y_te == 1], threshold=None).float().mean().item())
    rec_te = float(probe.should_abstain(X_te[y_te == 0], threshold=None).float().mean().item())
    assert fa_te <= 0.03
    assert rec_te >= 0.85


# ============================================================================
# 2. Wagner Two-Axis Gating (`arXiv:2607.08456`)
# ============================================================================


def test_two_axis_gating_preserves_confident_spans_and_overrides_hedged_outputs():
    torch.manual_seed(99)
    D = 32
    probe = WagnerAnswerabilityProbe(hidden_dim=D, l2_reg=1.0)
    # Construct canonical 1D probe along coordinate 0 so `p(answerable)` is exact and controllable
    probe.hidden_dim = D
    probe.mean = torch.zeros(1, D)
    probe.std = torch.ones(1, D)
    w = torch.zeros(D)
    w[0] = 1.0
    probe.weight = w
    probe.bias = 0.0
    probe.calibrated_threshold = 0.30
    probe.train_false_abstention_rate = 0.0
    probe.is_fitted = True

    def _state_with_prob(p_target: float) -> torch.Tensor:
        h = torch.zeros(1, D)
        h[0, 0] = math.log(p_target / (1.0 - p_target))
        return h

    import math

    h_borderline = _state_with_prob(0.22)  # In [0.5 * 0.30 = 0.15, 0.30): Axis 1 alone wants to abstain
    h_deep_unans = _state_with_prob(0.08)  # Below 0.5 * 0.30 = 0.15: strong Axis-1 override zone
    h_clear_ans = _state_with_prob(0.75)   # Above 0.30: Axis 1 says answerable

    # 2a. Borderline Axis 1 + High-confidence concrete extractive span -> DO NOT CLOBBER!
    assert bool(
        probe.should_abstain(
            h_borderline,
            threshold=None,
            generated_text="RoBERTa-large (BIBREF12)",
            answer_confidence=0.86,
            two_axis_gate=True,
        ).item()
    ) is False

    # Disabling Two-Axis gate reverts to pure Axis-1 thresholding -> True
    assert bool(
        probe.should_abstain(
            h_borderline,
            threshold=None,
            generated_text="RoBERTa-large (BIBREF12)",
            answer_confidence=0.86,
            two_axis_gate=False,
        ).item()
    ) is True

    # 2b. Borderline Axis 1 + Low token confidence (< 0.75) -> ABSTAIN!
    assert bool(
        probe.should_abstain(
            h_borderline,
            threshold=None,
            generated_text="RoBERTa-large (BIBREF12)",
            answer_confidence=0.52,
            two_axis_gate=True,
        ).item()
    ) is True

    # 2c. Borderline Axis 1 + Lexical hedging markers (even at high token confidence!) -> ABSTAIN!
    for hedged_span in (
        "Possibly RoBERTa-large, though it is unclear.",
        "The article does not mention the exact dropout rate.",
        "<|channel>thought\nChecking sections...\n<channel|>I am not sure based on the text.",
        "unanswerable",
        "",
    ):
        assert bool(
            probe.should_abstain(
                h_borderline,
                threshold=None,
                generated_text=hedged_span,
                answer_confidence=0.90,
                two_axis_gate=True,
            ).item()
        ) is True, f"Expected hedged/empty span {hedged_span!r} to trigger abstention"

    # 2d. Deeply unanswerable Axis 1 (p < 0.5 * active_threshold) overrides even confident concrete spans!
    assert bool(
        probe.should_abstain(
            h_deep_unans,
            threshold=None,
            generated_text="Table 3 (84.2% F1)",
            answer_confidence=0.93,
            two_axis_gate=True,
        ).item()
    ) is True

    # 2e. Clear answerable Axis 1 (p >= active_threshold) never triggers probe override
    assert bool(
        probe.should_abstain(
            h_clear_ans,
            threshold=None,
            generated_text="yes",
            answer_confidence=0.60,
            two_axis_gate=True,
        ).item()
    ) is False

    # 2f. Vectorized batch Two-Axis call
    h_batch = torch.cat([h_borderline, h_borderline, h_deep_unans, h_clear_ans], dim=0)
    batch_decisions = probe.should_abstain(
        h_batch,
        threshold=None,
        generated_text=["78.4% F1", "Perhaps around 78%", "78.4% F1", "78.4% F1"],
        answer_confidence=[0.88, 0.88, 0.91, 0.82],
    )
    assert batch_decisions.tolist() == [False, True, True, False]


# ============================================================================
# 3. State-Dict Serialization Roundtrip (`to_state_dict` / `from_state_dict`)
# ============================================================================


def test_wagner_probe_state_dict_save_and_load_roundtrip(tmp_path: Path):
    torch.manual_seed(777)
    D = 48
    axis = torch.randn(D)
    axis = axis / axis.norm()
    X_tr, y_tr = _make_imbalanced_qasper_hidden_states(39, 9, D, axis)
    X_probe = torch.randn(16, D)

    probe_orig = WagnerAnswerabilityProbe(hidden_dim=D, l2_reg=18.0)
    fit_stats = probe_orig.fit(X_tr, y_tr, max_false_abstention_rate=0.03)
    sd = probe_orig.to_state_dict()

    # Verify classmethod construction
    probe_cls = WagnerAnswerabilityProbe.from_state_dict(sd)
    assert probe_cls.is_fitted is True
    assert probe_cls.hidden_dim == D
    assert probe_cls.calibrated_threshold == pytest.approx(fit_stats["calibrated_threshold"])
    assert probe_cls.train_false_abstention_rate == pytest.approx(fit_stats["train_false_abstention_rate"])
    assert torch.allclose(probe_orig.predict_logits(X_probe), probe_cls.predict_logits(X_probe), atol=1e-7)
    assert torch.equal(
        probe_orig.should_abstain(X_probe, threshold=None),
        probe_cls.should_abstain(X_probe, threshold=None),
    )

    # Verify disk persistence with PyTorch `weights_only=True`
    ckpt_file = tmp_path / "wagner_probe_r4.pt"
    torch.save(sd, ckpt_file)
    loaded_sd = torch.load(ckpt_file, weights_only=True)
    probe_inst = WagnerAnswerabilityProbe()
    probe_inst.from_state_dict(loaded_sd)
    assert torch.allclose(probe_orig.predict_proba(X_probe), probe_inst.predict_proba(X_probe), atol=1e-7)
    assert probe_inst.calibrated_threshold == pytest.approx(probe_orig.calibrated_threshold)


# ============================================================================
# 4. `QASPER_PROMPT_LEGACY_CLEAN` Formatting & Single-Pass `max_ctx=10240` Truncation
# ============================================================================


def test_legacy_clean_prompt_single_mention_and_max_ctx_10240_truncation():
    # 4a. Exact concise LongBench wording retained; ONLY duplicate pre-article "unanswerable" removed
    concise_clause = "Answer the question as concisely as you can, using a single phrase or sentence if possible."
    assert concise_clause in QASPER_PROMPT_LEGACY_CLEAN

    pre_article, post_article = QASPER_PROMPT_LEGACY_CLEAN.split("Article: {context}")
    assert "unanswerable" not in pre_article.lower(), (
        "Pre-article header in QASPER_PROMPT_LEGACY_CLEAN must have zero 'unanswerable' warnings!"
    )
    assert post_article.lower().count('write "unanswerable"') == 1
    assert QASPER_PROMPT.lower().count('write "unanswerable"') == 2
    assert QASPER_PROMPT.lower().count("unanswerable") == 4
    assert QASPER_PROMPT_LEGACY_CLEAN.lower().count("unanswerable") == 2
    assert QASPER_PROMPT_V2.lower().count("unanswerable") == 2

    tok = _DeterministicChatTokenizer()

    # 4b. Medium 8,000-token article fits cleanly inside max_ctx=10240 without truncation
    med_article = " ".join(f"medtok{i}" for i in range(8000))
    med_sample = {"context": med_article, "input": "Which optimizer achieved the lowest validation perplexity?"}
    ids_med, trunc_med = build_qasper_prompt_ids(
        tok, med_sample, max_ctx=10240, prompt_style="legacy_clean", enable_thinking=False
    )
    assert trunc_med is False
    assert 8000 < ids_med.shape[1] <= 10240

    # 4c. Long 14,000-token article undergoes single-pass middle truncation strictly <= 10240
    long_article = " ".join(f"longtok{i}" for i in range(14000))
    long_sample = {"context": long_article, "input": "How many encoder blocks were ablated in Section 4?"}
    ids_10k, trunc_10k = build_qasper_prompt_ids(
        tok, long_sample, max_ctx=10240, prompt_style="legacy_clean", enable_thinking=False
    )
    assert trunc_10k is True
    assert ids_10k.shape[1] <= 10240

    decoded_10k = tok.decode(ids_10k[0])
    assert "longtok0" in decoded_10k and "longtok13999" in decoded_10k
    assert "longtok7000" not in decoded_10k
    assert "How many encoder blocks were ablated in Section 4?" in decoded_10k
    assert decoded_10k.lower().count("unanswerable") == 2

    with pytest.raises(ValueError, match="legacy_clean"):
        build_qasper_prompt_ids(tok, med_sample, max_ctx=10240, prompt_style="invalid_style")


# ============================================================================
# 5. End-to-End `evaluate_qasper_comparison` Auto-Threshold & Two-Axis Integration
# ============================================================================


def test_evaluate_qasper_comparison_auto_threshold_none_and_two_axis_end_to_end(monkeypatch, tmp_path: Path):
    import math

    tok = _DeterministicChatTokenizer()
    ans_tok_id = tok.encode("RoBERTa-large")[0]
    hedge_ids = tok.encode("Possibly BERT")
    nl_id = tok._vocab["\n"]
    vocab_size = 64

    D = 16
    probe = WagnerAnswerabilityProbe(hidden_dim=D)
    probe.hidden_dim = D
    probe.mean = torch.zeros(1, D)
    probe.std = torch.ones(1, D)
    w = torch.zeros(D)
    w[0] = 1.0
    probe.weight = w
    probe.bias = 0.0
    probe.calibrated_threshold = 0.30
    probe.train_false_abstention_rate = 0.0
    probe.is_fitted = True

    synthetic_qasper = [
        {
            "_id": "q0",
            "context": "We fine-tune RoBERTa-large across all experiments.",
            "input": "Which pretrained encoder is fine-tuned?",
            "answers": ["RoBERTa-large"],
        },
        {
            "_id": "q1",
            "context": "We evaluate downstream F1 on scientific abstracts.",
            "input": "What GPU clock frequency was used?",
            "answers": ["unanswerable"],
        },
    ]
    monkeypatch.setattr(lb, "load_qasper_dataset", lambda: synthetic_qasper)

    class _MockGenOutput:
        def __init__(self, sequences: torch.Tensor, scores: Tuple[torch.Tensor, ...]):
            self.sequences = sequences
            self.scores = scores

    class _MockQasperModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy_param = nn.Parameter(torch.zeros(1))
            self.config = type("Cfg", (), {"model_type": "mock_qasper", "_name_or_path": "mock_qasper"})()
            self._darksnail_last_prompt_hidden = torch.zeros(1, D)
            self._q0_marker_id = tok.encode("fine-tuned?")[0]

        def generate(self, input_ids: torch.Tensor, return_dict_in_generate: bool = False, output_scores: bool = False, **kwargs):
            is_q0 = bool((input_ids[0] == self._q0_marker_id).any().item())
            h = torch.zeros(1, D)
            if is_q0:
                # Borderline p = 0.24 (< calibrated_threshold 0.30, < 0.50), high-confidence span "RoBERTa-large"
                h[0, 0] = math.log(0.24 / 0.76)
                self._darksnail_last_prompt_hidden = h
                gen_tokens = [ans_tok_id, nl_id]
                logits_step0 = torch.full((1, vocab_size), -10.0)
                logits_step0[0, ans_tok_id] = 6.0  # prob > 0.99 >= 0.75!
                logits_step1 = torch.full((1, vocab_size), -10.0)
                logits_step1[0, nl_id] = 6.0
                scores = (logits_step0, logits_step1)
            else:
                # Unanswerable p = 0.18 (< calibrated_threshold 0.30), hedged low-confidence span "Possibly BERT"
                h[0, 0] = math.log(0.18 / 0.82)
                self._darksnail_last_prompt_hidden = h
                gen_tokens = [hedge_ids[0], hedge_ids[1], nl_id]
                s_list = []
                for tid in gen_tokens:
                    lg = torch.zeros(1, vocab_size)
                    lg[0, tid] = 0.5  # low token prob << 0.75 + hedged text
                    s_list.append(lg)
                scores = tuple(s_list)

            seq = torch.cat([input_ids, torch.tensor([gen_tokens], dtype=torch.long)], dim=1)
            if return_dict_in_generate and output_scores:
                return _MockGenOutput(seq, scores)
            return seq

    model = _MockQasperModel()

    # Legacy single-axis override at t=0.5 clobbers q0's valid "RoBERTa-large" answer -> F1 = 50.0
    res_legacy_gate = evaluate_qasper_comparison(
        model,
        tok,
        num_samples=2,
        max_ctx=10240,
        depths=(),
        include_window=False,
        include_dense=True,
        predictions_path=str(tmp_path / "preds_uncal.jsonl"),
        prompt_style="legacy_clean",
        answerability_probe=probe,
        abstention_threshold=0.5,
        two_axis_abstention=False,
    )
    assert res_legacy_gate["results"]["dense"]["f1"] == pytest.approx(50.0)

    # Auto-calibrated Two-Axis gating (`abstention_threshold=None`) preserves q0 and abstains on q1 -> F1 = 100.0!
    res_two_axis = evaluate_qasper_comparison(
        model,
        tok,
        num_samples=2,
        max_ctx=10240,
        depths=(),
        include_window=False,
        include_dense=True,
        predictions_path=str(tmp_path / "preds_two_axis.jsonl"),
        prompt_style="legacy_clean",
        answerability_probe=probe,
        abstention_threshold=None,
        two_axis_abstention=True,
    )
    assert res_two_axis["prompt_style"] == "legacy_clean"
    assert res_two_axis["max_ctx"] == 10240
    assert res_two_axis["results"]["dense"]["f1"] == pytest.approx(100.0)
