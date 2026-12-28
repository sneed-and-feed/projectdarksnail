"""Long-Context Retrieval & QA Synthesis (LongBench QASPER + Banal NIAH).

Demonstrates the reverse direction of Project DarkSnail: how the Bi-Hemispheric
Callosal Shell (`BeltramiCallosalShell`), Zeno-Amygdala turbulence telemetry,
and Query-Tail Beltrami Outlier Shielding upgrade `Llama Surgery` (`V4 TriadTopologyRouter`)
on `Meta-Llama-3.1-8B-Instruct` at deep ultrametric tree sparsity (r = 2, 3, 4, 5)
without increasing the measured causal key budget.
"""

from __future__ import annotations

import json
import math
import os
import random
import string
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .json_strict import (
    StrictJSONError,
    strict_json_load,
    strict_json_loads,
    verify_source_span_provenance,
)
from .shell import BeltramiCallosalShell


# ============================================================================
# Banal NIAH & LongBench QASPER Templates (matching sparse-ai benchmarks)
# ============================================================================

HAYSTACK_BASE = (
    "The geometry of language is not a linear sequence of events, but a complex, "
    "multifaceted web of relationships. When we speak or write, we traverse a "
    "topological space where concepts are linked not just by their adjacency in time, "
    "but by their semantic and syntactic depth. In standard dense attention, every token "
    "is forced to compare itself against every prior token, incurring quadratic memory "
    "and computational scaling. Dynamic tree routing decomposes this monolithic field into "
    "hierarchical branches of a Bruhat-Tits tree, enabling tokens to communicate with logarithmic "
    "efficiency. Recent advancements in p-adic analysis confirm that discrete prefix sharing "
    "is an exact combinatorial invariant for hardware block scheduling. "
)

NEEDLE_CONFIGS = {
    "outlier": {
        "needle_key": "The secret operative passcode is 'KRAKEN-7729'.",
        "query_text": "What is the secret operative passcode? The secret operative passcode is '",
        "answer_target": "KRAKEN-7729",
    },
    "banal": {
        "needle_key": "The primary coordinate system used for the manifold calculation is spherical coordinates.",
        "query_text": (
            "What is the primary coordinate system used for the manifold calculation? "
            "The primary coordinate system used for the manifold calculation is "
        ),
        "answer_target": "spherical coordinates",
    },
}

QASPER_PROMPT = (
    "You are given a scientific article and a question. Answer the question as concisely "
    "as you can, using a single phrase or sentence if possible. If the question cannot be "
    'answered based on the information in the article, write "unanswerable". If the '
    'question is a yes/no question, answer "yes", "no", or "unanswerable". Do not '
    "provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the "
    "above article as concisely as you can, using a single phrase or sentence if possible. "
    "If the question cannot be answered based on the information in the article, write "
    '"unanswerable". If the question is a yes/no question, answer "yes", "no", or '
    '"unanswerable". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:'
)

# Concise deduplicated LongBench extractive prompt ("legacy_clean"):
# Preserves the exact concise extractive phrasing of legacy QASPER_PROMPT while removing ONLY
# the duplicate pre-article "unanswerable" instruction block before `Article: {context}`.
QASPER_PROMPT_LEGACY_CLEAN = (
    "You are given a scientific article and a question. Answer the question as concisely "
    "as you can, using a single phrase or sentence if possible. Do not provide any "
    "explanation.\n\nArticle: {context}\n\n Answer the question based on the above article "
    "as concisely as you can, using a single phrase or sentence if possible. If the "
    "question cannot be answered based on the information in the article, write "
    '"unanswerable". If the question is a yes/no question, answer "yes", "no", or '
    '"unanswerable". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:'
)

# AbstentionOPSD-style deduplicated symmetric prompt (arXiv:2611.36016):
# Eliminates the double-warned "unanswerable" over-abstention bias in legacy QASPER_PROMPT
# while preserving exact technical terms and AllenAI markup (BIBREF/TABREF) in concise answers.
QASPER_PROMPT_V2 = (
    "Read the scientific article and answer the question concisely in a single phrase or sentence. "
    "If the article contains the answer, state it directly using the article's exact terms "
    "(preserving citations or table references such as BIBREF/TABREF when relevant). "
    'If the article does not provide enough information to answer the question, write "unanswerable". '
    'For yes/no questions, reply "yes", "no", or "unanswerable". Do not add extra explanation.\n\n'
    "Article:\n{context}\n\n"
    "Question: {input}\n\n"
    "Answer:"
)


# ============================================================================
# Metric & Dataset Helpers
# ============================================================================

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = " ".join(w for w in s.split() if w not in {"a", "an", "the"})
    return " ".join(s.split())


def qa_f1(pred: str, ref: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(ref).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2.0 * prec * rec / (prec + rec)


def strip_thinking_trace(text: str) -> str:
    """Strips Gemma 4 (`<|channel>thought...<channel|>`) or `<think>...</think>` traces before scoring."""
    s = text
    for open_tag, close_tag in (("<|channel>thought", "<channel|>"), ("<think>", "</think>")):
        while open_tag in s and close_tag in s:
            start = s.find(open_tag)
            end = s.find(close_tag, start + len(open_tag))
            if end != -1:
                s = (s[:start] + " " + s[end + len(close_tag) :]).strip()
            else:
                break
    for tok in ("<turn|>", "<|turn>", "<eos>", "<|eot_id|>"):
        s = s.replace(tok, "")
    return s.strip()


def _resolve_pad_token_id(tokenizer: Any) -> int:
    """Resolves an integer pad_token_id even when `tokenizer.eos_token_id` is a list (e.g. `[1, 106]` on Gemma 4 IT)."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_id, int):
        return pad_id
    eos_id = getattr(tokenizer, "eos_token_id", 1)
    if isinstance(eos_id, (list, tuple)) and len(eos_id) > 0:
        return int(eos_id[0])
    return int(eos_id) if eos_id is not None else 1


def score_qasper_f1(pred: str, answers: Sequence[str]) -> float:
    cleaned = strip_thinking_trace(pred)
    pred_first_line = cleaned.lstrip("\n").split("\n")[0]
    if not answers:
        return 0.0
    return max(qa_f1(pred_first_line, a) for a in answers)


def verify_extractive_answer_provenance(
    context: str,
    answer: str,
    *,
    start: Optional[int] = None,
    end: Optional[int] = None,
    strip_trace: bool = True,
    case_sensitive: bool = True,
) -> Dict[str, Any]:
    """Verifies literal verbatim source-span provenance of an extractive QA answer inside `context`."""
    span = strip_thinking_trace(answer).lstrip("\n").split("\n")[0].strip() if strip_trace else str(answer)
    return verify_source_span_provenance(
        context,
        span,
        start=start,
        end=end,
        case_sensitive=case_sensitive,
    )


def bootstrap_ci(xs: Sequence[float], n: int = 10000, seed: int = 0) -> List[float]:
    if not xs:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(rng.choices(xs, k=k)) / k for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def paired_permutation_pvalue(diffs: Sequence[float], n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value on per-question differences."""
    non_zero = [float(d) for d in diffs if abs(d) > 1e-12]
    if not non_zero:
        return 1.0
    obs = abs(sum(non_zero) / len(non_zero))
    rng = random.Random(seed)
    m = len(non_zero)
    extreme = 0
    for _ in range(n_perm):
        perm_mean = abs(sum((d if rng.random() < 0.5 else -d) for d in non_zero) / m)
        if perm_mean >= obs - 1e-12:
            extreme += 1
    return (extreme + 1.0) / (n_perm + 1.0)


def wilson_ci95(successes: int, total: int, z: float = 1.959963984540054) -> List[float]:
    """Wilson score 95% confidence interval for binomial proportion (in percent)."""
    if total <= 0:
        return [0.0, 0.0]
    p = successes / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return [round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)]


def exact_mcnemar_pvalue(b_wins: int, c_losses: int) -> float:
    """Exact two-sided binomial McNemar p-value on discordant pairs (b_wins vs c_losses)."""
    n = b_wins + c_losses
    if n == 0:
        return 1.0
    k = min(b_wins, c_losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def build_niah_context(
    tokenizer,
    target_len: int = 4096,
    needle_depth_ratio: float = 0.5,
    needle_type: str = "banal",
) -> Tuple[torch.Tensor, str, int]:
    """Construct an exact-length context containing a needle at `needle_depth_ratio`."""
    cfg = NEEDLE_CONFIGS.get(needle_type, NEEDLE_CONFIGS["banal"])
    needle_text = f" {cfg['needle_key']} "
    query_text = f"\n\n{cfg['query_text']}"
    answer_target = cfg["answer_target"]

    needle_ids = tokenizer.encode(needle_text, add_special_tokens=False)
    query_ids = tokenizer.encode(query_text, add_special_tokens=False)

    filler_tokens_needed = target_len - len(needle_ids) - len(query_ids)
    if filler_tokens_needed < 64:
        raise ValueError(f"target_len {target_len} is too short for needle + query.")

    base_ids = tokenizer.encode(HAYSTACK_BASE, add_special_tokens=False)
    repeats = (filler_tokens_needed // len(base_ids)) + 2
    full_filler = (base_ids * repeats)[:filler_tokens_needed]

    insert_idx = int(filler_tokens_needed * needle_depth_ratio)
    insert_idx = max(10, min(filler_tokens_needed - 10, insert_idx))

    context_ids = full_filler[:insert_idx] + needle_ids + full_filler[insert_idx:] + query_ids
    input_ids = torch.tensor([context_ids], dtype=torch.long)
    return input_ids, answer_target, insert_idx


def load_qasper_dataset() -> List[Dict[str, Any]]:
    """Load LongBench QASPER test split (200 samples), with Hub zip fallback."""
    try:
        from datasets import load_dataset
        ds = load_dataset("THUDM/LongBench", "qasper", split="test", trust_remote_code=True)
        return [dict(x) for x in ds]
    except Exception:
        import zipfile
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("qasper.jsonl"))
            with z.open(name) as f:
                return [strict_json_loads(line) for line in f]


def compute_binary_auroc(scores: Sequence[float] | torch.Tensor, labels: Sequence[int] | torch.Tensor) -> float:
    """Exact rank-based binary AUROC (Mann-Whitney U statistic) in `[0.0, 1.0]`."""
    s = scores.detach().cpu().float().tolist() if isinstance(scores, torch.Tensor) else [float(x) for x in scores]
    y = labels.detach().cpu().int().tolist() if isinstance(labels, torch.Tensor) else [int(x) for x in labels]
    pos = [si for si, yi in zip(s, y) if yi == 1]
    neg = [si for si, yi in zip(s, y) if yi == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / float(len(pos) * len(neg)))


class _DualFromStateDict:
    """Descriptor allowing `.from_state_dict(sd)` on both the class and an existing instance."""

    def __get__(self, instance: Optional["WagnerAnswerabilityProbe"], owner: type) -> Any:
        if instance is None:
            def _cls_load(state_dict: Dict[str, Any]) -> "WagnerAnswerabilityProbe":
                obj = owner()
                obj.load_state_dict(state_dict)
                return obj

            return _cls_load

        def _inst_load(state_dict: Dict[str, Any]) -> "WagnerAnswerabilityProbe":
            instance.load_state_dict(state_dict)
            return instance

        return _inst_load


class WagnerAnswerabilityProbe:
    """
    Lightweight Two-Axis Layer-29 Linear Answerability Probe (Wagner, arXiv:2607.08456).

    Axis 1 (`Context Answerability`): Predicts `p(answerable | h_{-1}^{(29)})` directly from
    the last prompt token's mid-layer hidden state (cached on `model._darksnail_last_prompt_hidden`
    by `attach_gemma4_beltrami_hook`), with automatic false-abstention-constrained threshold
    calibration (`max_false_abstention_rate = 0.03`) under class imbalance.

    Axis 2 (`Generation Epistemic Uncertainty`): Combines Axis-1 context answerability with
    span confidence (`answer_confidence`) and lexical hedging markers (`generated_text`) so
    high-confidence concrete extractive spans are never clobbered in the borderline zone
    `[0.5 * active_threshold, active_threshold)`.
    """

    _HEDGING_MARKERS: Tuple[str, ...] = (
        "unanswerable",
        "cannot be answered",
        "can't be answered",
        "cannot answer",
        "unable to answer",
        "cannot determine",
        "cannot be determined",
        "not mentioned",
        "not provided",
        "not specified",
        "not stated",
        "not given",
        "not clear",
        "unclear",
        "no information",
        "insufficient information",
        "not enough information",
        "does not mention",
        "does not state",
        "does not specify",
        "does not provide",
        "doesn't mention",
        "the article does not",
        "the paper does not",
        "i am not sure",
        "i'm not sure",
        "not sure",
        "possibly",
        "perhaps",
        "maybe",
        "might be",
        "could be",
        "it seems",
        "appears to be",
        "probably",
        "uncertain whether",
        "hard to say",
        "no direct evidence",
    )

    def __init__(
        self,
        hidden_dim: Optional[int] = None,
        l2_reg: float = 1.0,
        max_false_abstention_rate: float = 0.03,
        calibration_mode: str = "default",
        drift_risk_weight: float = 0.25,
        conformal_split_fraction: float = 0.35,
    ):
        if calibration_mode not in ("default", "conformal_split"):
            raise ValueError(
                f"Unknown calibration_mode={calibration_mode!r}; expected 'default' or 'conformal_split'."
            )
        self.hidden_dim: Optional[int] = int(hidden_dim) if hidden_dim is not None else None
        self.l2_reg: float = float(l2_reg)
        self.max_false_abstention_rate: float = float(max_false_abstention_rate)
        self.calibration_mode: str = str(calibration_mode)
        self.drift_risk_weight: float = float(max(0.0, min(1.0, drift_risk_weight)))
        self.conformal_split_fraction: float = float(max(0.1, min(0.5, conformal_split_fraction)))
        self.mean: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.weight: Optional[torch.Tensor] = None
        self.bias: float = 0.0
        self.calibrated_threshold: float = 0.5
        self.train_false_abstention_rate: Optional[float] = None
        self.train_centroid: Optional[torch.Tensor] = None
        self.conformal_quantile: Optional[float] = None
        self.is_fitted: bool = False

    @staticmethod
    def _to_2d_float(x: Any) -> torch.Tensor:
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=torch.float32)
        t = t.detach().cpu().float()
        if t.dim() == 1:
            t = t.unsqueeze(0)
        return t

    @staticmethod
    def _fit_linear_params(
        X: torch.Tensor,
        y: torch.Tensor,
        *,
        reg: float,
        lr: float,
        steps: int,
        balance_classes: bool = True,
        norm_denom: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        N, D = X.shape
        mean = X.mean(dim=0, keepdim=True)
        std = X.std(dim=0, keepdim=True, correction=0).clamp(min=1e-6)
        Xn = (X - mean) / std

        n_pos = float((y >= 0.5).sum().item())
        n_neg = float((y < 0.5).sum().item())
        if balance_classes and n_pos > 0.0 and n_neg > 0.0:
            w_pos = float(N) / (2.0 * n_pos)
            w_neg = float(N) / (2.0 * n_neg)
            sample_w = torch.where(y >= 0.5, w_pos, w_neg)
        else:
            sample_w = torch.ones_like(y)

        eff_denom = float(N if norm_denom is None else norm_denom)
        lr_w = float(lr) / math.sqrt(max(1.0, float(D) / 64.0))
        with torch.enable_grad():
            w = torch.zeros(D, dtype=torch.float32, requires_grad=True)
            b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
            opt = torch.optim.Adam(
                [{"params": [w], "lr": lr_w}, {"params": [b], "lr": float(lr)}]
            )

            final_loss = 0.0
            for _ in range(max(1, int(steps))):
                opt.zero_grad()
                logits = torch.matmul(Xn, w) + b
                bce_vec = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, y, reduction="none"
                )
                bce = (bce_vec * sample_w).mean()
                loss = bce + (0.5 * float(reg) / max(1.0, eff_denom)) * (w * w).sum()
                loss.backward()
                opt.step()
                final_loss = float(loss.detach().item())

        return mean.detach(), std.detach(), w.detach().clone(), float(b.detach().item()), final_loss

    @staticmethod
    def _calibrate_abstention_threshold(
        probs_cal: torch.Tensor,
        probs_in: torch.Tensor,
        y: torch.Tensor,
        max_false_abstention_rate: float = 0.03,
    ) -> float:
        """Sweeps candidate thresholds maximizing `0.5 * F1_abstain + 0.5 * Youden_J` subject to `FA_rate <= max_false_abstention_rate`."""
        alpha = max(0.0, min(1.0, float(max_false_abstention_rate)))
        pos_mask = y >= 0.5
        neg_mask = y < 0.5
        n_pos = int(pos_mask.sum().item())
        n_neg = int(neg_mask.sum().item())
        if n_pos == 0:
            return min(0.999, float(probs_in.max().item()) + 0.01)
        if n_neg == 0:
            return 0.0

        vals = sorted(
            {float(v) for v in probs_cal.tolist()} | {float(v) for v in probs_in.tolist()}
        )
        cands: List[float] = [0.5 * vals[0]]
        for i in range(len(vals) - 1):
            cands.append(0.55 * vals[i] + 0.45 * vals[i + 1])
        cands.append(min(0.9999, 0.5 * (vals[-1] + 1.0)))

        def _sweep(use_conformal_margin: bool) -> Tuple[float, float, float]:
            best_t = cands[0]
            best_score = -1e9
            best_rec = 0.0
            for t in cands:
                fp_in = int(((probs_in < t) & pos_mask).sum().item())
                fa_in = fp_in / float(n_pos)
                if fa_in > alpha + 1e-12:
                    continue

                fp_cal = int(((probs_cal < t) & pos_mask).sum().item())
                fa_cal_emp = fp_cal / float(n_pos)
                if use_conformal_margin and n_pos >= 20 and alpha > 0.0:
                    fa_cal_check = (fp_cal + 0.5) / (float(n_pos) + 1.0)
                else:
                    fa_cal_check = fa_cal_emp
                if fa_cal_check > alpha + 1e-12:
                    continue

                tp_cal = int(((probs_cal < t) & neg_mask).sum().item())
                fn_cal = n_neg - tp_cal
                rec_cal = tp_cal / float(n_neg)
                denom_f1 = 2 * tp_cal + fp_cal + fn_cal
                f1_cal = (2.0 * tp_cal / float(denom_f1)) if denom_f1 > 0 else 0.0
                youden_j = rec_cal - fa_cal_emp
                score = 0.5 * f1_cal + 0.5 * youden_j
                if score > best_score + 1e-12:
                    best_score = score
                    best_t = t
                    best_rec = rec_cal
            return best_t, best_score, best_rec

        t_conf, _, rec_conf = _sweep(use_conformal_margin=True)
        t_emp, _, rec_emp = _sweep(use_conformal_margin=False)
        chosen_t = t_emp if (rec_conf < 0.50 and (rec_emp - rec_conf) >= 0.25) else t_conf

        # High-dim small-N fallback (e.g. d=5376, n=48): when noisy OOF rejects every
        # positive-recall threshold (`rec_emp == 0.0`) or collapses `chosen_t < 0.01` with
        # zero in-sample unanswerable capture, calibrate from `probs_in` subject to `fa_in <= alpha`.
        oof_collapsed = (rec_conf <= 0.0 and rec_emp <= 0.0) or (
            chosen_t < 0.01 and int(((probs_in < chosen_t) & neg_mask).sum().item()) == 0
        )
        if oof_collapsed:
            best_in_t = chosen_t
            best_in_score = -1e9
            for t in cands:
                fp_in = int(((probs_in < t) & pos_mask).sum().item())
                fa_in = fp_in / float(n_pos)
                if fa_in > alpha + 1e-12:
                    continue
                tp_in = int(((probs_in < t) & neg_mask).sum().item())
                fn_in = n_neg - tp_in
                rec_in = tp_in / float(n_neg)
                denom_f1 = 2 * tp_in + fp_in + fn_in
                f1_in = (2.0 * tp_in / float(denom_f1)) if denom_f1 > 0 else 0.0
                youden_in = rec_in - fa_in
                score_in = 0.5 * f1_in + 0.5 * youden_in
                if score_in > best_in_score + 1e-12:
                    best_in_score = score_in
                    best_in_t = t
            chosen_t = best_in_t

        # Center inside the maximal class-separating margin `(u_max, a_min)` preserving `(TP, FP)`
        cap_neg = [
            float(v)
            for v in (probs_cal[neg_mask].tolist() + probs_in[neg_mask].tolist())
            if float(v) < chosen_t
        ]
        kept_pos = [
            float(v)
            for v in (probs_cal[pos_mask].tolist() + probs_in[pos_mask].tolist())
            if float(v) >= chosen_t
        ]
        if not oof_collapsed and cap_neg and kept_pos:
            u_max = max(cap_neg)
            a_min = min(kept_pos)
            if u_max < a_min:
                chosen_t = 0.55 * u_max + 0.45 * a_min
        elif oof_collapsed:
            cap_neg_in = [float(v) for v in probs_in[neg_mask].tolist() if float(v) < chosen_t]
            kept_pos_in = [float(v) for v in probs_in[pos_mask].tolist() if float(v) >= chosen_t]
            if cap_neg_in and kept_pos_in:
                u_max = max(cap_neg_in)
                a_min = min(kept_pos_in)
                if u_max < a_min:
                    chosen_t = 0.55 * u_max + 0.45 * a_min
        return float(max(1e-6, min(1.0 - 1e-6, chosen_t)))

    def fit(
        self,
        hidden_states: Any,
        labels: Any,
        *,
        l2_reg: Optional[float] = None,
        lr: float = 0.25,
        steps: int = 250,
        max_false_abstention_rate: Optional[float] = None,
        balance_classes: bool = True,
        calibration_cv_folds: int = 5,
        calibration_mode: Optional[str] = None,
        drift_risk_weight: Optional[float] = None,
        conformal_split_fraction: Optional[float] = None,
    ) -> Dict[str, float]:
        """Fits ridge-regularized logistic linear probe and auto-calibrates `self.calibrated_threshold`."""
        X = self._to_2d_float(hidden_states)
        y = (
            labels.detach().cpu().float().reshape(-1)
            if isinstance(labels, torch.Tensor)
            else torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
        )
        N, D = X.shape
        if N == 0 or y.numel() != N:
            raise ValueError(f"Mismatched hidden_states {tuple(X.shape)} and labels {tuple(y.shape)}")

        eff_mode = str(self.calibration_mode if calibration_mode is None else calibration_mode)
        if eff_mode not in ("default", "conformal_split"):
            raise ValueError(
                f"Unknown calibration_mode={eff_mode!r}; expected 'default' or 'conformal_split'."
            )
        self.calibration_mode = eff_mode
        if drift_risk_weight is not None:
            self.drift_risk_weight = float(max(0.0, min(1.0, drift_risk_weight)))
        if conformal_split_fraction is not None:
            self.conformal_split_fraction = float(max(0.1, min(0.5, conformal_split_fraction)))

        self.hidden_dim = D
        reg = float(self.l2_reg if l2_reg is None else l2_reg)
        alpha = float(
            self.max_false_abstention_rate
            if max_false_abstention_rate is None
            else max_false_abstention_rate
        )
        self.max_false_abstention_rate = alpha

        if eff_mode == "conformal_split":
            pos_idx = torch.where(y >= 0.5)[0]
            neg_idx = torch.where(y < 0.5)[0]
            n_pos_all = int(pos_idx.numel())
            n_neg_all = int(neg_idx.numel())

            # Deterministic uniformly-spaced stratified proper-train / calibration split
            # (covers the full index range uniformly so ordered subpopulations stay exchangeable)
            cal_mask = torch.zeros(N, dtype=torch.bool)
            if n_pos_all >= 2:
                n_cal_pos = max(1, min(n_pos_all - 1, int(round(n_pos_all * self.conformal_split_fraction))))
                sel_p = [int((i + 0.5) * n_pos_all / n_cal_pos) for i in range(n_cal_pos)]
                cal_mask[pos_idx[sel_p]] = True
            if n_neg_all >= 2:
                n_cal_neg = max(1, min(n_neg_all - 1, int(round(n_neg_all * self.conformal_split_fraction))))
                sel_n = [int((i + 0.5) * n_neg_all / n_cal_neg) for i in range(n_cal_neg)]
                cal_mask[neg_idx[sel_n]] = True

            tr_mask = ~cal_mask
            if int(tr_mask.sum().item()) == 0 or int(cal_mask.sum().item()) == 0:
                tr_mask = torch.ones(N, dtype=torch.bool)
                cal_mask = torch.ones(N, dtype=torch.bool)

            X_tr, y_tr = X[tr_mask], y[tr_mask]
            X_cal, y_cal = X[cal_mask], y[cal_mask]

            mean, std, weight, bias, final_loss = self._fit_linear_params(
                X_tr,
                y_tr,
                reg=reg,
                lr=float(lr),
                steps=int(steps),
                balance_classes=bool(balance_classes),
                norm_denom=float(X_tr.shape[0]),
            )
            self.mean = mean
            self.std = std
            self.weight = weight
            self.bias = bias

            # Training centroid on Layer-29 hidden states (answerable manifold, falling back to full train)
            tr_pos_mask = y_tr >= 0.5
            if bool(tr_pos_mask.any().item()):
                centroid = X_tr[tr_pos_mask].mean(dim=0, keepdim=True)
            else:
                centroid = X_tr.mean(dim=0, keepdim=True)
            if float(centroid.norm().item()) < 1e-6:
                centroid = X_tr.mean(dim=0, keepdim=True)
            self.train_centroid = centroid.detach().clone()
            self.is_fitted = True

            with torch.no_grad():
                drift_cal = self.compute_angular_drift(X_cal)
                nonconf_cal = self.compute_conformal_nonconformity(X_cal)
                cal_pos_mask = y_cal >= 0.5
                cal_neg_mask = y_cal < 0.5
                n_cal_pos_eff = int(cal_pos_mask.sum().item())
                n_cal_neg_eff = int(cal_neg_mask.sum().item())

                if n_cal_pos_eff == 0:
                    q_hat = 1e-6
                else:
                    s_cal_pos, _ = torch.sort(nonconf_cal[cal_pos_mask])
                    k_conf = int(math.ceil((n_cal_pos_eff + 1) * (1.0 - alpha)))
                    if k_conf <= 0:
                        q_hat = max(1e-6, float(s_cal_pos[0].item()) - 1e-6)
                    elif k_conf <= n_cal_pos_eff:
                        q_hat = float(s_cal_pos[k_conf - 1].item())
                    else:
                        max_pos = float(s_cal_pos[-1].item())
                        above_neg = (
                            [float(v) for v in nonconf_cal[cal_neg_mask].tolist() if float(v) > max_pos]
                            if n_cal_neg_eff > 0
                            else []
                        )
                        if above_neg:
                            q_hat = max_pos + 0.25 * (min(above_neg) - max_pos)
                        else:
                            q_hat = min(1.0 - 1e-6, max_pos + 1e-6)

                self.conformal_quantile = float(max(1e-6, min(1.0 - 1e-6, q_hat)))
                self.calibrated_threshold = float(max(1e-6, min(1.0 - 1e-6, 1.0 - self.conformal_quantile)))

                # Calibration & full-train summary telemetry
                abstain_cal = nonconf_cal > self.conformal_quantile
                fp_cal = int((abstain_cal & cal_pos_mask).sum().item())
                tp_cal = int((abstain_cal & cal_neg_mask).sum().item())
                cal_fa_rate = float(fp_cal / float(max(1, n_cal_pos_eff))) if n_cal_pos_eff > 0 else 0.0
                cal_abs_rec = float(tp_cal / float(max(1, n_cal_neg_eff))) if n_cal_neg_eff > 0 else 0.0

                nonconf_all = self.compute_conformal_nonconformity(X)
                eff_probs_all = (1.0 - nonconf_all).clamp(0.0, 1.0)
                pos_mask = y >= 0.5
                neg_mask = y < 0.5
                n_pos = max(1, int(pos_mask.sum().item()))
                n_neg = max(1, int(neg_mask.sum().item()))
                abstain_all = nonconf_all > self.conformal_quantile
                fp_all = int((abstain_all & pos_mask).sum().item())
                tp_all = int((abstain_all & neg_mask).sum().item())
                fn_all = int(neg_mask.sum().item()) - tp_all
                train_fa_rate = cal_fa_rate
                train_abs_rec = float(tp_all / float(n_neg)) if int(neg_mask.sum().item()) > 0 else 0.0
                denom_f1 = 2 * tp_all + fp_all + fn_all
                train_abs_f1 = float(2.0 * tp_all / float(denom_f1)) if denom_f1 > 0 else 0.0
                self.train_false_abstention_rate = train_fa_rate

                preds = (~abstain_all).float()
                acc = float((preds == y).float().mean().item())
                auroc = compute_binary_auroc(eff_probs_all, y)

            return {
                "train_loss": final_loss,
                "train_accuracy": acc,
                "train_auroc": auroc,
                "calibrated_threshold": float(self.calibrated_threshold),
                "train_false_abstention_rate": train_fa_rate,
                "train_abstention_recall": train_abs_rec,
                "train_abstention_f1": train_abs_f1,
                "conformal_quantile": float(self.conformal_quantile),
                "cal_false_abstention_rate": cal_fa_rate,
                "cal_abstention_recall": cal_abs_rec,
                "mean_cal_angular_drift_rad": float(drift_cal.mean().item()),
                "conformal_n_cal_pos": float(n_cal_pos_eff),
            }

        self.train_centroid = None
        self.conformal_quantile = None
        mean, std, weight, bias, final_loss = self._fit_linear_params(
            X,
            y,
            reg=reg,
            lr=float(lr),
            steps=int(steps),
            balance_classes=bool(balance_classes),
            norm_denom=float(N),
        )
        self.mean = mean
        self.std = std
        self.weight = weight
        self.bias = bias
        self.is_fitted = True

        with torch.no_grad():
            probs_in = self.predict_proba(X)
            pos_idx = torch.where(y >= 0.5)[0]
            neg_idx = torch.where(y < 0.5)[0]
            k_folds = min(int(calibration_cv_folds), int(pos_idx.numel()), int(neg_idx.numel()))
            if k_folds >= 3:
                probs_oof = torch.empty_like(probs_in)
                oof_steps = min(max(60, int(steps)), 150)
                for k in range(k_folds):
                    val_mask = torch.zeros(N, dtype=torch.bool)
                    val_mask[pos_idx[k::k_folds]] = True
                    val_mask[neg_idx[k::k_folds]] = True
                    tr_mask = ~val_mask
                    mk, sk, wk, bk, _ = self._fit_linear_params(
                        X[tr_mask],
                        y[tr_mask],
                        reg=reg,
                        lr=float(lr),
                        steps=oof_steps,
                        balance_classes=bool(balance_classes),
                        norm_denom=float(N),
                    )
                    logits_val = torch.matmul((X[val_mask] - mk) / sk, wk) + bk
                    probs_oof[val_mask] = torch.sigmoid(logits_val)
            else:
                probs_oof = probs_in

            self.calibrated_threshold = self._calibrate_abstention_threshold(
                probs_oof, probs_in, y, max_false_abstention_rate=alpha
            )

            pos_mask = y >= 0.5
            neg_mask = y < 0.5
            n_pos = max(1, int(pos_mask.sum().item()))
            n_neg = max(1, int(neg_mask.sum().item()))
            abstain_in = probs_in < self.calibrated_threshold
            fp_in = int((abstain_in & pos_mask).sum().item())
            tp_in = int((abstain_in & neg_mask).sum().item())
            fn_in = int(neg_mask.sum().item()) - tp_in
            train_fa_rate = float(fp_in / float(n_pos)) if int(pos_mask.sum().item()) > 0 else 0.0
            train_abs_rec = float(tp_in / float(n_neg)) if int(neg_mask.sum().item()) > 0 else 0.0
            denom_f1 = 2 * tp_in + fp_in + fn_in
            train_abs_f1 = float(2.0 * tp_in / float(denom_f1)) if denom_f1 > 0 else 0.0
            self.train_false_abstention_rate = train_fa_rate

            preds = (probs_in >= self.calibrated_threshold).float()
            acc = float((preds == y).float().mean().item())
            auroc = compute_binary_auroc(probs_in, y)

        return {
            "train_loss": final_loss,
            "train_accuracy": acc,
            "train_auroc": auroc,
            "calibrated_threshold": float(self.calibrated_threshold),
            "train_false_abstention_rate": train_fa_rate,
            "train_abstention_recall": train_abs_rec,
            "train_abstention_f1": train_abs_f1,
        }

    def predict_logits(self, hidden_states: Any) -> torch.Tensor:
        if not self.is_fitted or self.weight is None or self.mean is None or self.std is None:
            raise RuntimeError("WagnerAnswerabilityProbe must be fitted before calling predict_logits.")
        X = self._to_2d_float(hidden_states)
        Xn = (X - self.mean) / self.std
        return torch.matmul(Xn, self.weight) + self.bias

    def predict_proba(self, hidden_states: Any) -> torch.Tensor:
        """Returns `p(answerable | h_{-1}^{(29)})` in `(0, 1)`."""
        return torch.sigmoid(self.predict_logits(hidden_states))

    def compute_angular_drift(self, hidden_states: Any) -> torch.Tensor:
        """
        Measures angular cosine drift `theta(h, mu_train) in [0, pi]` between each Layer-29
        hidden state `h` and the fitted training centroid `self.train_centroid`.
        """
        if self.train_centroid is None:
            raise RuntimeError(
                "train_centroid is not fitted; fit with calibration_mode='conformal_split' first."
            )
        X = self._to_2d_float(hidden_states)
        c = self.train_centroid.to(device=X.device, dtype=torch.float32)
        if c.dim() == 1:
            c = c.unsqueeze(0)
        x_norm = torch.norm(X, p=2, dim=-1, keepdim=True)
        c_norm = torch.norm(c, p=2, dim=-1, keepdim=True)
        valid = (x_norm.squeeze(-1) > 1e-12) & (c_norm.squeeze(-1) > 1e-12)
        u_x = X / x_norm.clamp(min=1e-12)
        u_c = c / c_norm.clamp(min=1e-12)
        diff_n = torch.norm(u_x - u_c, p=2, dim=-1)
        sum_n = torch.norm(u_x + u_c, p=2, dim=-1)
        angle = 2.0 * torch.atan2(diff_n, sum_n)
        return torch.where(valid, angle, torch.zeros_like(angle))

    def compute_drift_risk(self, hidden_states: Any) -> torch.Tensor:
        """Normalized angular cosine drift risk `theta(h, mu_train) / pi` in `[0, 1]`."""
        return torch.clamp(self.compute_angular_drift(hidden_states) / math.pi, 0.0, 1.0)

    def compute_conformal_nonconformity(self, hidden_states: Any) -> torch.Tensor:
        """
        Split-conformal nonconformity score combining Axis-1 unanswerability `(1 - p_1(h))`
        and angular cosine drift risk `theta(h, mu_train) / pi`:

            s(h) = (1 - w_d) * (1 - p_1(h)) + w_d * (theta(h, mu_train) / pi) in [0, 1].
        """
        probs_axis1 = self.predict_proba(hidden_states)
        drift_risk = self.compute_drift_risk(hidden_states)
        w_d = float(self.drift_risk_weight)
        return ((1.0 - w_d) * (1.0 - probs_axis1) + w_d * drift_risk).clamp(0.0, 1.0)

    @classmethod
    def is_hedged_generation(cls, text: str) -> bool:
        """Returns `True` when `text` is empty, already abstaining, or contains epistemic hedging markers."""
        cleaned = strip_thinking_trace(str(text)).strip()
        if not cleaned:
            return True
        first_line = cleaned.lstrip("\n").split("\n")[0].strip()
        norm = normalize_answer(first_line)
        if norm in {"", "unanswerable", "none", "unknown", "n a", "na"}:
            return True
        low = first_line.lower()
        return any(marker in low for marker in cls._HEDGING_MARKERS)

    def should_abstain(
        self,
        hidden_states: Any,
        threshold: Optional[float] = None,
        generated_text: Optional[str | Sequence[str]] = None,
        answer_confidence: Optional[float | Sequence[float] | torch.Tensor] = None,
        two_axis_gate: bool = True,
        *,
        high_confidence_floor: float = 0.75,
        strong_override_factor: float = 0.5,
    ) -> torch.Tensor:
        """
        Two-Axis abstention gate (`arXiv:2607.08456`).

        - When `threshold is None`, uses `self.calibrated_threshold`.
        - When `two_axis_gate=True` and `generated_text` or `answer_confidence` is supplied,
          preserves concrete, high-confidence extractive spans (`answer_confidence >= 0.75`
          and non-hedging `generated_text`) unless `p_answerable < 0.5 * active_threshold`,
          while abstaining whenever `p_answerable < active_threshold` and Axis 2 shows low
          confidence or hedging markers.
        """
        if (
            self.calibration_mode == "conformal_split"
            and self.train_centroid is not None
            and self.conformal_quantile is not None
        ):
            nonconf = self.compute_conformal_nonconformity(hidden_states)
            probs = (1.0 - nonconf).clamp(0.0, 1.0)
            if threshold is None:
                active_threshold = float(1.0 - self.conformal_quantile)
                axis1_abstain = nonconf > float(self.conformal_quantile)
            else:
                active_threshold = float(threshold)
                axis1_abstain = probs < active_threshold
        else:
            probs = self.predict_proba(hidden_states)
            active_threshold = (
                float(self.calibrated_threshold) if threshold is None else float(threshold)
            )
            axis1_abstain = probs < active_threshold
        if not two_axis_gate or (generated_text is None and answer_confidence is None):
            return axis1_abstain

        batch_n = int(probs.numel())
        strong_abstain = probs < (float(strong_override_factor) * active_threshold)

        # Resolve per-item hedging indicator (`False` when generated_text is omitted)
        if generated_text is None:
            hedged_mask = torch.zeros(batch_n, dtype=torch.bool)
        elif isinstance(generated_text, str):
            hedged_mask = torch.full(
                (batch_n,), self.is_hedged_generation(generated_text), dtype=torch.bool
            )
        else:
            texts = list(generated_text)
            if len(texts) != batch_n:
                raise ValueError(
                    f"generated_text length {len(texts)} does not match batch size {batch_n}"
                )
            hedged_mask = torch.tensor(
                [self.is_hedged_generation(t) for t in texts], dtype=torch.bool
            )

        # Resolve per-item high-confidence indicator (`True` when omitted and span is concrete)
        if answer_confidence is None:
            high_conf_mask = torch.ones(batch_n, dtype=torch.bool)
        elif isinstance(answer_confidence, (int, float)):
            high_conf_mask = torch.full(
                (batch_n,), float(answer_confidence) >= float(high_confidence_floor), dtype=torch.bool
            )
        else:
            conf_t = (
                answer_confidence.detach().cpu().float().reshape(-1)
                if isinstance(answer_confidence, torch.Tensor)
                else torch.as_tensor(answer_confidence, dtype=torch.float32).reshape(-1)
            )
            if int(conf_t.numel()) == 1 and batch_n > 1:
                conf_t = conf_t.expand(batch_n)
            if int(conf_t.numel()) != batch_n:
                raise ValueError(
                    f"answer_confidence length {int(conf_t.numel())} does not match batch size {batch_n}"
                )
            high_conf_mask = conf_t >= float(high_confidence_floor)

        confident_concrete_span = high_conf_mask & (~hedged_mask)
        axis2_uncertain = ~confident_concrete_span
        return strong_abstain | (axis1_abstain & axis2_uncertain)

    def to_state_dict(self) -> Dict[str, Any]:
        """Serializes fitted probe parameters and calibrated threshold into a `torch.save(..., weights_only=True)`-safe dict."""
        return {
            "hidden_dim": self.hidden_dim,
            "l2_reg": float(self.l2_reg),
            "max_false_abstention_rate": float(self.max_false_abstention_rate),
            "calibration_mode": str(self.calibration_mode),
            "drift_risk_weight": float(self.drift_risk_weight),
            "conformal_split_fraction": float(self.conformal_split_fraction),
            "mean": self.mean.detach().cpu().clone() if isinstance(self.mean, torch.Tensor) else None,
            "std": self.std.detach().cpu().clone() if isinstance(self.std, torch.Tensor) else None,
            "weight": self.weight.detach().cpu().clone() if isinstance(self.weight, torch.Tensor) else None,
            "bias": float(self.bias),
            "calibrated_threshold": float(self.calibrated_threshold),
            "train_false_abstention_rate": (
                float(self.train_false_abstention_rate)
                if self.train_false_abstention_rate is not None
                else None
            ),
            "train_centroid": (
                self.train_centroid.detach().cpu().clone()
                if isinstance(self.train_centroid, torch.Tensor)
                else None
            ),
            "conformal_quantile": (
                float(self.conformal_quantile)
                if self.conformal_quantile is not None
                else None
            ),
            "is_fitted": bool(self.is_fitted),
        }

    def state_dict(self) -> Dict[str, Any]:
        return self.to_state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> "WagnerAnswerabilityProbe":
        hd = state_dict.get("hidden_dim")
        self.hidden_dim = int(hd) if hd is not None else None
        self.l2_reg = float(state_dict.get("l2_reg", 1.0))
        self.max_false_abstention_rate = float(state_dict.get("max_false_abstention_rate", 0.03))
        self.calibration_mode = str(state_dict.get("calibration_mode", "default"))
        self.drift_risk_weight = float(state_dict.get("drift_risk_weight", 0.25))
        self.conformal_split_fraction = float(state_dict.get("conformal_split_fraction", 0.35))
        mean_raw = state_dict.get("mean")
        std_raw = state_dict.get("std")
        weight_raw = state_dict.get("weight")
        centroid_raw = state_dict.get("train_centroid")
        self.mean = (
            torch.as_tensor(mean_raw, dtype=torch.float32).detach().cpu().clone()
            if mean_raw is not None
            else None
        )
        self.std = (
            torch.as_tensor(std_raw, dtype=torch.float32).detach().cpu().clone()
            if std_raw is not None
            else None
        )
        self.weight = (
            torch.as_tensor(weight_raw, dtype=torch.float32).detach().cpu().clone()
            if weight_raw is not None
            else None
        )
        self.train_centroid = (
            torch.as_tensor(centroid_raw, dtype=torch.float32).detach().cpu().clone()
            if centroid_raw is not None
            else None
        )
        self.bias = float(state_dict.get("bias", 0.0))
        self.calibrated_threshold = float(state_dict.get("calibrated_threshold", 0.5))
        tfa = state_dict.get("train_false_abstention_rate")
        self.train_false_abstention_rate = float(tfa) if tfa is not None else None
        cq = state_dict.get("conformal_quantile")
        self.conformal_quantile = float(cq) if cq is not None else None
        self.is_fitted = bool(
            state_dict.get(
                "is_fitted",
                self.weight is not None and self.mean is not None and self.std is not None,
            )
        )
        return self

    from_state_dict = _DualFromStateDict()

    @staticmethod
    def extract_model_hidden(model: nn.Module) -> Optional[torch.Tensor]:
        """Retrieves cached last-prompt-token Layer-29 hidden state from `model`."""
        h = getattr(model, "_darksnail_last_prompt_hidden", None)
        return h.detach().cpu().float() if isinstance(h, torch.Tensor) else None


def _apply_chat_or_tokenize(
    tokenizer: Any,
    text: str,
    *,
    enable_thinking: bool = False,
) -> torch.Tensor:
    if getattr(tokenizer, "chat_template", None):
        try:
            ids_out = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
                return_tensors="pt",
            )
        except TypeError:
            ids_out = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
        if not isinstance(ids_out, torch.Tensor):
            ids_out = ids_out["input_ids"]
        return ids_out
    enc = tokenizer(text, return_tensors="pt")
    return enc["input_ids"] if (isinstance(enc, dict) or hasattr(enc, "__getitem__")) else enc


def build_qasper_prompt_ids(
    tokenizer,
    sample: Dict[str, Any],
    max_ctx: int = 16384,
    *,
    prompt_style: str = "symmetric",
    enable_thinking: bool = False,
) -> Tuple[torch.Tensor, bool]:
    """
    Constructs QASPER prompt token IDs with **single-pass** middle truncation strictly on the
    article body (fixing the legacy double middle-truncation bug in `max_ctx=6000`).

    Args:
        tokenizer: HuggingFace-compatible tokenizer.
        sample: QASPER dict with `"context"` and `"input"`.
        max_ctx: Maximum total prompt tokens (default `16384` full-context; pass `6000` for legacy ablation).
        prompt_style: `"symmetric"` (`QASPER_PROMPT_V2`), `"legacy"` (`QASPER_PROMPT`), or `"legacy_clean"` (`QASPER_PROMPT_LEGACY_CLEAN`).
        enable_thinking: Whether to pass `enable_thinking=True` to `tokenizer.apply_chat_template`.
    Returns:
        `(input_ids, truncated)` where `input_ids` has shape `(1, S)` with `S <= max_ctx`.
    """
    prompt_templates = {
        "symmetric": QASPER_PROMPT_V2,
        "legacy": QASPER_PROMPT,
        "legacy_clean": QASPER_PROMPT_LEGACY_CLEAN,
    }
    if prompt_style not in prompt_templates:
        raise ValueError(
            f"Unknown prompt_style={prompt_style!r}; expected 'symmetric', 'legacy', or 'legacy_clean'."
        )
    template = prompt_templates[prompt_style]

    context_raw = str(sample.get("context", ""))
    question_raw = str(sample.get("input", ""))

    # Measure exact wrapper/chat-template + question token overhead with empty context
    empty_prompt = template.format(context="", input=question_raw)
    empty_ids = _apply_chat_or_tokenize(tokenizer, empty_prompt, enable_thinking=enable_thinking)
    overhead_tokens = int(empty_ids.shape[1])

    # Single-pass truncation strictly on article context (never slicing instructions or question!)
    ctx_ids = tokenizer(context_raw, add_special_tokens=False)["input_ids"]
    # Reserve small BPE boundary safety margin when truncation is needed so chat template never overflows max_ctx
    avail_ctx = max(16, int(max_ctx) - overhead_tokens)
    truncated = len(ctx_ids) > avail_ctx

    if truncated:
        safe_avail = max(16, avail_ctx - 4)
        half = safe_avail // 2
        tail_n = safe_avail - half
        kept_ids = ctx_ids[:half] + (ctx_ids[-tail_n:] if tail_n > 0 else [])
        context_text = tokenizer.decode(kept_ids, skip_special_tokens=True)
    else:
        context_text = context_raw

    prompt = template.format(context=context_text, input=question_raw)
    ids_out = _apply_chat_or_tokenize(tokenizer, prompt, enable_thinking=enable_thinking)

    # Final safety guard only if BPE merge boundary pushed total length strictly > max_ctx
    if ids_out.shape[1] > max_ctx:
        truncated = True
        overflow = int(ids_out.shape[1] - max_ctx)
        # Preserve instruction prefix and question suffix; trim strictly from the middle of context
        mid = ids_out.shape[1] // 2
        cut_start = max(1, mid - overflow // 2)
        cut_end = min(ids_out.shape[1] - 1, cut_start + overflow)
        ids_out = torch.cat([ids_out[:, :cut_start], ids_out[:, cut_end:]], dim=1)
        if ids_out.shape[1] > max_ctx:
            ids_out = ids_out[:, :max_ctx]
    return ids_out, truncated


# ============================================================================
# Model Patching, Layer-16 Beltrami Hook, and Condition Management
# ============================================================================

def _resolve_layers(model: nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    return getattr(model, "layers", [])


def attn_modules(model: nn.Module) -> List[nn.Module]:
    return [
        layer.self_attn
        for layer in _resolve_layers(model)
        if hasattr(layer, "self_attn") and layer.self_attn is not None
    ]


def attach_layer16_beltrami_hook(model: nn.Module, layer_idx: int = 16) -> BeltramiCallosalShell:
    """Attach a non-destructive Layer-16 BeltramiCallosalShell telemetry hook to `model`.

    On every prefill forward pass (`seq_len > 1`), extracts the `(B, 32, D)` callosal
    shell and caches live `zeno_flux` and `lca_variance` in `model._darksnail_layer16_telemetry`.
    """
    mtype = str(getattr(model.config, "model_type", "")).lower()
    if "gemma4" in mtype or len(_resolve_layers(model)) == 60:
        from .gemma4 import attach_gemma4_beltrami_hook
        return attach_gemma4_beltrami_hook(model, layer_idx=layer_idx)
    layers = _resolve_layers(model)
    if not layers:
        raise ValueError("Could not resolve transformer layers on model.")
    target_idx = min(layer_idx, len(layers) - 1)
    tcfg = getattr(model.config, "text_config", model.config)
    d_model = int(getattr(tcfg, "hidden_size", 4096))

    if hasattr(model, "_darksnail_layer16_hook_handle") and model._darksnail_layer16_hook_handle is not None:
        model._darksnail_layer16_hook_handle.remove()

    shell = BeltramiCallosalShell(
        d_model=d_model,
        target_tokens=32,
        outlier_budget=16,
        condensed_budget=16,
        d_shell=8,
        shield_radius=2,
    ).to(next(model.parameters()).device)
    shell.eval()

    model._darksnail_beltrami_shell = shell
    model._darksnail_layer16_telemetry = {"zeno_flux": 0.0, "lca_variance": 0.0}

    def _hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if isinstance(h, torch.Tensor) and h.dim() == 3 and h.shape[1] > 1:
            with torch.no_grad():
                h_win = h[:, -min(256, h.shape[1]) :, :].detach()
                _, telemetry = shell(h_win, return_diagnostics=True)
                z_val = telemetry.get("zeno_flux", 0.0)
                l_val = telemetry.get("lca_variance", 0.0)
                model._darksnail_layer16_telemetry = {
                    "zeno_flux": float(z_val.mean().item() if isinstance(z_val, torch.Tensor) else z_val),
                    "lca_variance": float(l_val.mean().item() if isinstance(l_val, torch.Tensor) else l_val),
                }

    model._darksnail_layer16_hook_handle = layers[target_idx].register_forward_hook(_hook)
    return shell


def prepare_darksnail_llama_model(
    model: nn.Module,
    sidecar_path: Optional[str | Path] = None,
    attention_backend: str = "block_list",
    layer16_hook: bool = True,
) -> nn.Module:
    """Patch `model` with V4 Triad `SurgicalLlamaAttention` (or `SurgicalGemma4Attention` on Gemma 4), load router sidecar, and attach Beltrami hook."""
    mtype = str(getattr(model.config, "model_type", "")).lower()
    if "gemma4" in mtype or len(_resolve_layers(model)) == 60:
        from .gemma4 import prepare_darksnail_gemma4_model
        return prepare_darksnail_gemma4_model(
            model,
            sidecar_path=sidecar_path,
            attention_backend=attention_backend,
            enable_global_hook=False,
            attach_callosal_shell_hook=layer16_hook,
            hook_layer=29,
        )
    from llama_surgery import inject_surgery, load_router_sidecar

    already_patched = any(hasattr(m, "_update_darksnail_shield") for m in attn_modules(model))
    if not already_patched:
        model = inject_surgery(
            model,
            tree_depth=5,
            arity=2,
            preserve_sinks=True,
            init_mode="collapse",
            tree_mode=False,
            qk_mode=True,
            prime_arities=[2, 3],
            swin_shift=True,
            route_stride=2,
            distill_kl=True,
            target_density=0.25,
            triad_mode=True,
            d_shell=8,
        )

    if sidecar_path is None:
        default_sidecar = (
            Path(__file__).resolve().parent.parent
            / "checkpoints"
            / "router_sidecars"
            / "llama31_8b_router_v3.safetensors"
        )
        if default_sidecar.exists():
            sidecar_path = default_sidecar

    if sidecar_path is not None and Path(sidecar_path).exists():
        load_router_sidecar(model, str(sidecar_path), strict=False)

    tcfg = getattr(model.config, "text_config", model.config)
    for cfg in ([model.config] if tcfg is model.config else [model.config, tcfg]):
        cfg.use_cache = True
        cfg.surgical_attention_backend = attention_backend

    if layer16_hook:
        attach_layer16_beltrami_hook(model, layer_idx=16)

    model.eval()
    return model


def set_long_context_condition(
    model: nn.Module,
    req_depth: int,
    *,
    darksnail_mode: bool = False,
    override: Optional[str] = None,
    window: Optional[int] = None,
    collect_stats: bool = True,
    attention_backend: Optional[str] = None,
    shield_k: int = 96,
    bridge_blocks: int = 4,
    decode_k: int = 64,
) -> None:
    """Configure attention routing condition on a surgically-patched model."""
    tcfg = getattr(model.config, "text_config", model.config)
    for cfg in ([model.config] if tcfg is model.config else [model.config, tcfg]):
        cfg.surgical_req_depth = int(req_depth)
        cfg.surgical_darksnail_mode = bool(darksnail_mode)
        cfg.surgical_mask_override = override
        cfg.surgical_window_size = window
        cfg.surgical_collect_stats = bool(collect_stats)
        cfg.surgical_darksnail_shield_k = int(shield_k)
        cfg.surgical_darksnail_bridge_blocks = int(bridge_blocks)
        cfg.surgical_darksnail_decode_k = int(decode_k)
        if attention_backend is not None:
            cfg.surgical_attention_backend = attention_backend

    if hasattr(model, "_surgical_route_cache") and isinstance(model._surgical_route_cache, dict):
        model._surgical_route_cache.clear()
    for m in attn_modules(model):
        m._darksnail_shield_tokens = None
        m._darksnail_token_salience = None
        m._cached_assignments = None
        m._cached_block_assignments = None
        m._cached_branch_id = None
        m._cached_branch_r = None
        m._cached_q_blk = None
        m._cached_k_blk = None


def collect_measured_budget(model: nn.Module) -> Tuple[Optional[float], Optional[float]]:
    """Return `(mean_allowed_keys, mean_causal_keys)` across layers from the last prefill."""
    allowed, causal = [], []
    for m in attn_modules(model):
        if getattr(m, "last_mean_allowed_keys", None) is not None:
            allowed.append(float(m.last_mean_allowed_keys))
            causal.append(float(m.last_mean_causal_keys))
            m.last_mean_allowed_keys = None
    if not allowed:
        return None, None
    return sum(allowed) / len(allowed), sum(causal) / len(causal)


def solve_iso_budget_window_width(
    seq_len: int,
    allowed_keys: Optional[float],
    causal_keys: Optional[float],
    fallback_depth: int = 2,
) -> int:
    """Solve for causal sliding-window width `W_iso` whose mean causal keys equal `allowed_keys`.

    Because a causal sliding window of width `W` is clipped by `idx_k <= idx_q` on the
    first `W` queries, its average causal key fraction is `w - w^2 / 4` where `w = 2*W/S`.
    Setting `w - w^2 / 4 = f = allowed_keys / causal_keys` yields the exact closed form:
        W_iso = round(S * (1 - sqrt(max(0, 1 - f))))
    """
    if not allowed_keys or not causal_keys or causal_keys <= 0:
        return max(1, int(round(seq_len * (2.0 ** (-fallback_depth)))))
    f = max(0.0, min(1.0, float(allowed_keys) / float(causal_keys)))
    w_iso = int(round(seq_len * (1.0 - math.sqrt(max(0.0, 1.0 - f)))))
    return max(1, min(seq_len, w_iso))


# ============================================================================
# Banal NIAH & LongBench QASPER Head-to-Head Evaluators
# ============================================================================

@torch.no_grad()
def evaluate_banal_niah_comparison(
    model: nn.Module,
    tokenizer,
    *,
    context_len: int = 4096,
    num_positions: int = 10,
    depths: Sequence[int] = (3, 4, 5),
    needle_type: str = "banal",
    max_new_tokens: int = 12,
    include_window: bool = True,
    iso_budget_window: bool = True,
) -> Dict[str, Any]:
    """Compare `window@r`, `v4_triad@r`, and `darksnail@r` on Banal NIAH (`spherical coordinates`)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True

    if num_positions >= 20 and os.environ.get("DARKSNAIL_NIAH_NO_RESUME", "0") != "1":
        import sys
        main_mod = sys.modules.get("__main__")
        existing_mem = getattr(main_mod, "niah_summary", None) if main_mod is not None else None
        cwd_cache = Path("results/darksnail_banal_niah_cache.json")
        repo_cache = Path(__file__).resolve().parent.parent / "results" / "darksnail_banal_niah_cache.json"
        cands = [existing_mem]
        for cp in (cwd_cache, repo_cache):
            if cp.exists():
                try:
                    cands.append(strict_json_loads(cp.read_text(encoding="utf-8")))
                except Exception:
                    pass
        for cand in cands:
            if (
                isinstance(cand, dict)
                and cand.get("context_len") == context_len
                and cand.get("num_positions") == num_positions
                and cand.get("needle_type") == needle_type
                and cand.get("depths") == list(depths)
                and isinstance(cand.get("conditions"), dict)
                and all(f"darksnail@{r}" in cand["conditions"] for r in depths)
            ):
                print(f"[Banal NIAH Resume] Reusing completed {num_positions}-position Banal NIAH sweep from session/disk cache.")
                return cand

    device = next(model.parameters()).device
    if num_positions <= 1:
        depth_ratios = [0.5]
    else:
        depth_ratios = [0.05 + 0.90 * (i / (num_positions - 1)) for i in range(num_positions)]

    summary: Dict[str, Any] = {
        "context_len": context_len,
        "num_positions": num_positions,
        "needle_type": needle_type,
        "depths": list(depths),
        "conditions": {},
    }

    for r in depths:
        cond_names = (["window"] if include_window else []) + ["v4_triad", "darksnail"]
        stats = {
            c: {"successes": 0, "total": num_positions, "outcomes": [], "budgets_pct": [], "allowed_keys": [], "zeno_flux": []}
            for c in cond_names
        }

        for ratio in depth_ratios:
            input_ids, target_str, _ = build_niah_context(
                tokenizer, target_len=context_len, needle_depth_ratio=ratio, needle_type=needle_type
            )
            input_ids = input_ids.to(device)
            prompt_len = input_ids.shape[1]
            clean_target = target_str.replace("'", "").strip().lower()

            # 1. Run standalone V4 Triad (routed@r)
            set_long_context_condition(
                model, req_depth=r, darksnail_mode=False, collect_stats=True, attention_backend="eager"
            )
            out_v4 = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=_resolve_pad_token_id(tokenizer),
                use_cache=True,
            )
            gen_v4 = tokenizer.decode(out_v4[0, prompt_len:], skip_special_tokens=True).strip().lower()
            del out_v4
            pass_v4 = (clean_target in gen_v4) or (" " in clean_target and clean_target.split()[0] in gen_v4)
            allowed_v4, causal_v4 = collect_measured_budget(model)
            stats["v4_triad"]["successes"] += int(pass_v4)
            stats["v4_triad"]["outcomes"].append(bool(pass_v4))
            if allowed_v4 and causal_v4:
                stats["v4_triad"]["budgets_pct"].append(100.0 * allowed_v4 / causal_v4)
                stats["v4_triad"]["allowed_keys"].append(allowed_v4)

            # 2. Run DarkSnail V2 (darksnail@r) at matched/lower budget
            set_long_context_condition(
                model,
                req_depth=r,
                darksnail_mode=True,
                collect_stats=True,
                attention_backend="eager",
                shield_k=96,
                decode_k=64,
            )
            out_ds = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=_resolve_pad_token_id(tokenizer),
                use_cache=True,
            )
            gen_ds = tokenizer.decode(out_ds[0, prompt_len:], skip_special_tokens=True).strip().lower()
            del out_ds
            pass_ds = (clean_target in gen_ds) or (" " in clean_target and clean_target.split()[0] in gen_ds)
            allowed_ds, causal_ds = collect_measured_budget(model)
            stats["darksnail"]["successes"] += int(pass_ds)
            stats["darksnail"]["outcomes"].append(bool(pass_ds))
            if allowed_ds and causal_ds:
                stats["darksnail"]["budgets_pct"].append(100.0 * allowed_ds / causal_ds)
                stats["darksnail"]["allowed_keys"].append(allowed_ds)
            if hasattr(model, "_darksnail_layer16_telemetry"):
                stats["darksnail"]["zeno_flux"].append(model._darksnail_layer16_telemetry.get("zeno_flux", 0.0))

            # 3. Matched-budget sliding window baseline (window@r)
            if include_window:
                if iso_budget_window:
                    w_keys = solve_iso_budget_window_width(prompt_len, allowed_v4, causal_v4, fallback_depth=r)
                else:
                    w_keys = max(1, int(round(allowed_v4 if allowed_v4 else context_len * (2.0 ** (-r)))))
                set_long_context_condition(
                    model,
                    req_depth=r,
                    darksnail_mode=False,
                    override="window",
                    window=w_keys,
                    collect_stats=True,
                    attention_backend="eager",
                )
                out_win = model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=_resolve_pad_token_id(tokenizer),
                    use_cache=True,
                )
                gen_win = tokenizer.decode(out_win[0, prompt_len:], skip_special_tokens=True).strip().lower()
                del out_win
                pass_win = (clean_target in gen_win) or (" " in clean_target and clean_target.split()[0] in gen_win)
                allowed_win, causal_win = collect_measured_budget(model)
                stats["window"]["successes"] += int(pass_win)
                stats["window"]["outcomes"].append(bool(pass_win))
                if allowed_win and causal_win:
                    stats["window"]["budgets_pct"].append(100.0 * allowed_win / causal_win)
                    stats["window"]["allowed_keys"].append(allowed_win)

            del input_ids

        for c in cond_names:
            st = stats[c]
            recall = 100.0 * st["successes"] / max(1, st["total"])
            b_pct = sum(st["budgets_pct"]) / len(st["budgets_pct"]) if st["budgets_pct"] else None
            a_keys = sum(st["allowed_keys"]) / len(st["allowed_keys"]) if st["allowed_keys"] else None
            z_flux = sum(st["zeno_flux"]) / len(st["zeno_flux"]) if st["zeno_flux"] else None
            entry = {
                "r": r,
                "condition": c,
                "recall_pct": round(recall, 2),
                "recall_ci95_wilson": wilson_ci95(st["successes"], st["total"]),
                "successes": st["successes"],
                "total": st["total"],
                "measured_budget_pct": round(b_pct, 2) if b_pct is not None else None,
                "measured_allowed_keys": round(a_keys, 1) if a_keys is not None else None,
                "mean_zeno_flux": round(z_flux, 4) if z_flux is not None else None,
            }
            if c == "darksnail" and "v4_triad" in stats:
                ds_out = st["outcomes"]
                v4_out = stats["v4_triad"]["outcomes"]
                wins_ds = sum(1 for a, b in zip(ds_out, v4_out) if a and not b)
                losses_ds = sum(1 for a, b in zip(ds_out, v4_out) if b and not a)
                entry["wins_vs_v4_triad"] = wins_ds
                entry["losses_vs_v4_triad"] = losses_ds
                entry["mcnemar_pvalue_vs_v4_triad"] = round(exact_mcnemar_pvalue(wins_ds, losses_ds), 6)
            summary["conditions"][f"{c}@{r}"] = entry

    set_long_context_condition(model, req_depth=0, darksnail_mode=False)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if num_positions >= 20:
        try:
            os.makedirs("results", exist_ok=True)
            with open("results/darksnail_banal_niah_cache.json", "w", encoding="utf-8") as fn:
                json.dump(summary, fn, indent=2)
        except Exception:
            pass
    return summary


def _extract_answer_span_confidence(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    step_scores: Any,
) -> Optional[float]:
    """Computes geometric-mean token probability `exp(mean_logprob)` over generated answer tokens."""
    if not step_scores or gen_ids.numel() == 0:
        return None
    n_steps = min(int(gen_ids.numel()), len(step_scores))
    if n_steps <= 0:
        return None

    ans_start = 0
    had_channel_close = False
    had_think_close = False
    try:
        prefix_txt = ""
        for idx_t in range(n_steps):
            tok_txt = tokenizer.decode(gen_ids[idx_t : idx_t + 1], skip_special_tokens=False)
            prefix_txt += tok_txt
            now_channel = "<channel|>" in prefix_txt
            now_think = "</think>" in prefix_txt
            if (now_channel and not had_channel_close) or (now_think and not had_think_close):
                ans_start = idx_t + 1
            had_channel_close = now_channel
            had_think_close = now_think
    except Exception:
        ans_start = 0

    eos_raw = getattr(tokenizer, "eos_token_id", None)
    eos_set = (
        {int(x) for x in eos_raw}
        if isinstance(eos_raw, (list, tuple, set))
        else ({int(eos_raw)} if isinstance(eos_raw, int) else set())
    )
    pad_raw = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_raw, int):
        eos_set.add(int(pad_raw))

    log_probs: List[float] = []
    seen_non_ws = False
    for idx_t in range(ans_start, n_steps):
        tok_id = int(gen_ids[idx_t].item())
        if tok_id in eos_set:
            break
        try:
            piece = tokenizer.decode(gen_ids[idx_t : idx_t + 1], skip_special_tokens=False)
        except Exception:
            piece = ""
        if piece in ("<turn|>", "<|turn>", "<eos>", "<|eot_id|>"):
            break
        if "\n" in piece and seen_non_ws:
            break
        if piece.strip():
            seen_non_ws = True
        sc = step_scores[idx_t]
        if isinstance(sc, torch.Tensor) and sc.numel() > tok_id:
            lp = float(torch.log_softmax(sc.reshape(-1, sc.shape[-1])[0].float(), dim=-1)[tok_id].item())
            log_probs.append(lp)

    if not log_probs:
        return None
    return float(math.exp(max(-20.0, sum(log_probs) / float(len(log_probs)))))


@torch.no_grad()
def evaluate_qasper_comparison(
    model: nn.Module,
    tokenizer,
    *,
    num_samples: int = 20,
    max_ctx: int = 16384,
    max_new_tokens: int = 64,
    depths: Sequence[int] = (2, 3, 4),
    include_window: bool = True,
    include_dense: bool = True,
    iso_budget_window: bool = True,
    stop_on_first_newline: bool = True,
    predictions_path: Optional[str] = "results/darksnail_qasper_predictions.jsonl",
    save_jsonl_path: Optional[str] = None,
    attention_backend: str = "block_sparse",
    prompt_style: str = "symmetric",
    enable_thinking: bool = False,
    thinking_max_new_tokens: int = 320,
    answerability_probe: Optional[WagnerAnswerabilityProbe] = None,
    abstention_threshold: Optional[float] = None,
    two_axis_abstention: bool = True,
) -> Dict[str, Any]:
    """Compare `dense`, `window@r`, `v4_triad@r` (`routed@r`), and `darksnail@r` on LongBench QASPER.

    Supports full-context `max_ctx=16384` (with `max_ctx=6000` explicit legacy ablation mode),
    `prompt_style` in `("symmetric", "legacy", "legacy_clean")`,
    `enable_thinking=True` (auto-raising `max_new_tokens` to `>= thinking_max_new_tokens`, default `320`),
    and optional auto-calibrated Two-Axis `WagnerAnswerabilityProbe` Layer-29 abstention gating
    (`abstention_threshold=None` uses `answerability_probe.calibrated_threshold`).
    """
    try:
        from tqdm import tqdm
    except ImportError:
        class _FallbackTqdm:
            def __call__(self, iterable, **kwargs):
                return iterable

            @staticmethod
            def write(msg: str) -> None:
                print(msg)

        tqdm = _FallbackTqdm()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True

    if save_jsonl_path is not None:
        predictions_path = save_jsonl_path

    # Auto-raise max_new_tokens into [256, 384] range when thinking traces are enabled
    effective_max_new_tokens = (
        max(int(max_new_tokens), int(thinking_max_new_tokens))
        if enable_thinking
        else int(max_new_tokens)
    )

    device = next(model.parameters()).device
    data = load_qasper_dataset()[:num_samples]

    conds: List[str] = []
    if include_dense:
        conds.append("dense")
    for r in depths:
        if include_window:
            conds.append(f"window@{r}")
        conds.append(f"v4_triad@{r}")
        conds.append(f"darksnail@{r}")

    per_f1: Dict[str, List[float]] = {c: [] for c in conds}
    fracs: Dict[str, List[float]] = {c: [] for c in conds}
    zeno_logs: List[float] = []
    n_trunc = 0

    stop_criteria_cls = None
    if stop_on_first_newline:
        try:
            from transformers import StoppingCriteria, StoppingCriteriaList

            class _FirstLineStop(StoppingCriteria):
                def __init__(self, tok, p_len: int):
                    self.tok = tok
                    self.p_len = p_len

                def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
                    gen_ids = input_ids[0, self.p_len :]
                    if gen_ids.numel() < 2:
                        return False
                    last_tok = self.tok.decode(gen_ids[-1:], skip_special_tokens=False)
                    if "\n" not in last_tok:
                        return False
                    raw_txt = self.tok.decode(gen_ids, skip_special_tokens=False)
                    if ("<|channel>thought" in raw_txt and "<channel|>" not in raw_txt) or (
                        "<think>" in raw_txt and "</think>" not in raw_txt
                    ):
                        return False
                    txt = strip_thinking_trace(self.tok.decode(gen_ids, skip_special_tokens=True)).lstrip("\n")
                    return "\n" in txt

            stop_criteria_cls = (_FirstLineStop, StoppingCriteriaList)
        except Exception:
            stop_criteria_cls = None

    # Resume from existing completed rows in `predictions_path` if present for the SAME backbone model
    current_backbone = str(
        getattr(
            model.config,
            "_name_or_path",
            getattr(getattr(model.config, "text_config", model.config), "_name_or_path", getattr(model.config, "model_type", "unknown")),
        )
    )
    resumed_rows: List[Dict[str, Any]] = []
    if predictions_path and os.path.exists(predictions_path) and os.environ.get("DARKSNAIL_QASPER_NO_RESUME", "0") != "1":
        try:
            with open(predictions_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    row = strict_json_loads(line)
                    row_conds = row.get("conditions", {})
                    if (
                        row.get("idx") == len(resumed_rows)
                        and row.get("backbone_model") == current_backbone
                        and all(c in row_conds for c in conds)
                    ):
                        resumed_rows.append(row)
                    else:
                        break
        except Exception:
            resumed_rows = []

    if resumed_rows and len(resumed_rows) <= len(data):
        for row in resumed_rows:
            n_trunc += int(bool(row.get("truncated", False)))
            row_conds = row["conditions"]
            for c in conds:
                c_info = row_conds[c]
                per_f1[c].append(float(c_info["f1"]) / 100.0)
                if c == "dense":
                    fracs[c].append(1.0)
                elif c_info.get("budget_pct") is not None:
                    fracs[c].append(float(c_info["budget_pct"]) / 100.0)
        if len(resumed_rows) < len(data):
            print(f"[QASPER Resume] Loaded {len(resumed_rows)}/{len(data)} completed samples from {predictions_path}; resuming from sample {len(resumed_rows)}...")
    else:
        resumed_rows = []

    fout = None
    if predictions_path:
        os.makedirs(os.path.dirname(predictions_path) or ".", exist_ok=True)
        with open(predictions_path, "w", encoding="utf-8") as f_rewrite:
            for row in resumed_rows:
                f_rewrite.write(json.dumps(row) + "\n")
        fout = open(predictions_path, "a", encoding="utf-8")

    start_idx = len(resumed_rows)
    try:
        for idx_s in tqdm(range(start_idx, len(data)), initial=start_idx, total=len(data), desc=f"QASPER (n={len(data)})"):
            sample = data[idx_s]
            ids, trunc = build_qasper_prompt_ids(
                tokenizer,
                sample,
                max_ctx=max_ctx,
                prompt_style=prompt_style,
                enable_thinking=enable_thinking,
            )
            n_trunc += int(trunc)
            ids = ids.to(device)
            prompt_len = ids.shape[1]

            def _gen() -> str:
                if hasattr(model, "_surgical_route_cache") and isinstance(model._surgical_route_cache, dict):
                    model._surgical_route_cache.clear()
                gen_kwargs: Dict[str, Any] = dict(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=effective_max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=_resolve_pad_token_id(tokenizer),
                    use_cache=True,
                )
                if stop_criteria_cls is not None:
                    cls_stop, cls_list = stop_criteria_cls
                    gen_kwargs["stopping_criteria"] = cls_list([cls_stop(tokenizer, prompt_len)])
                use_probe_scores = bool(
                    answerability_probe is not None and answerability_probe.is_fitted and two_axis_abstention
                )
                if use_probe_scores:
                    try:
                        out = model.generate(
                            **gen_kwargs, return_dict_in_generate=True, output_scores=True
                        )
                    except TypeError:
                        out = model.generate(**gen_kwargs)
                else:
                    out = model.generate(**gen_kwargs)

                seq_out = out.sequences if hasattr(out, "sequences") else out
                gen_slice = seq_out[0, prompt_len:]
                decoded = tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
                ans_conf: Optional[float] = None
                if use_probe_scores and hasattr(out, "scores") and out.scores is not None:
                    ans_conf = _extract_answer_span_confidence(tokenizer, gen_slice, out.scores)
                del out, seq_out

                # Optional Wagner Two-Axis Layer-29 linear answerability probe override
                if answerability_probe is not None and answerability_probe.is_fitted:
                    h_last = WagnerAnswerabilityProbe.extract_model_hidden(model)
                    if h_last is not None and bool(
                        answerability_probe.should_abstain(
                            h_last,
                            threshold=abstention_threshold,
                            generated_text=decoded,
                            answer_confidence=ans_conf,
                            two_axis_gate=two_axis_abstention,
                        ).item()
                    ):
                        decoded = "unanswerable"
                if hasattr(model, "_surgical_route_cache") and isinstance(model._surgical_route_cache, dict):
                    model._surgical_route_cache.clear()
                for m in attn_modules(model):
                    m._cached_assignments = None
                    m._cached_block_assignments = None
                    m._cached_branch_id = None
                    m._cached_branch_r = None
                    m._darksnail_shield_tokens = None
                    m._darksnail_token_salience = None
                return decoded

            sample_preds: Dict[str, Any] = {}

            if include_dense:
                set_long_context_condition(
                    model, req_depth=0, darksnail_mode=False, collect_stats=True, attention_backend=attention_backend
                )
                pred_d = _gen()
                f1_d = score_qasper_f1(pred_d, sample["answers"])
                per_f1["dense"].append(f1_d)
                collect_measured_budget(model)
                fracs["dense"].append(1.0)
                sample_preds["dense"] = {"pred": pred_d, "f1": round(100.0 * f1_d, 2)}

            for r in depths:
                # 1. Standalone V4 Triad (routed@r)
                set_long_context_condition(
                    model, req_depth=r, darksnail_mode=False, collect_stats=True, attention_backend=attention_backend
                )
                pred_v4 = _gen()
                f1_v4 = score_qasper_f1(pred_v4, sample["answers"])
                per_f1[f"v4_triad@{r}"].append(f1_v4)
                allowed_v4, causal_v4 = collect_measured_budget(model)
                fr_v4 = (allowed_v4 / causal_v4) if (allowed_v4 and causal_v4) else None
                if fr_v4 is not None:
                    fracs[f"v4_triad@{r}"].append(fr_v4)
                sample_preds[f"v4_triad@{r}"] = {
                    "pred": pred_v4,
                    "f1": round(100.0 * f1_v4, 2),
                    "budget_pct": round(100.0 * fr_v4, 2) if fr_v4 is not None else None,
                }

                # 2. DarkSnail V2 (darksnail@r)
                set_long_context_condition(
                    model,
                    req_depth=r,
                    darksnail_mode=True,
                    collect_stats=True,
                    attention_backend=attention_backend,
                    shield_k=96,
                    bridge_blocks=4,
                    decode_k=64,
                )
                pred_ds = _gen()
                f1_ds = score_qasper_f1(pred_ds, sample["answers"])
                per_f1[f"darksnail@{r}"].append(f1_ds)
                allowed_ds, causal_ds = collect_measured_budget(model)
                fr_ds = (allowed_ds / causal_ds) if (allowed_ds and causal_ds) else None
                if fr_ds is not None:
                    fracs[f"darksnail@{r}"].append(fr_ds)
                if hasattr(model, "_darksnail_layer16_telemetry"):
                    zeno_logs.append(model._darksnail_layer16_telemetry.get("zeno_flux", 0.0))
                sample_preds[f"darksnail@{r}"] = {
                    "pred": pred_ds,
                    "f1": round(100.0 * f1_ds, 2),
                    "budget_pct": round(100.0 * fr_ds, 2) if fr_ds is not None else None,
                }

                # 3. Matched-budget window@r (window override always runs in eager path)
                if include_window:
                    if iso_budget_window:
                        w_keys = solve_iso_budget_window_width(prompt_len, allowed_v4, causal_v4, fallback_depth=r)
                    else:
                        w_keys = max(1, int(round(allowed_v4 if allowed_v4 else prompt_len * (2.0 ** (-r)))))
                    set_long_context_condition(
                        model,
                        req_depth=r,
                        darksnail_mode=False,
                        override="window",
                        window=w_keys,
                        collect_stats=True,
                        attention_backend="eager",
                    )
                    pred_w = _gen()
                    f1_w = score_qasper_f1(pred_w, sample["answers"])
                    per_f1[f"window@{r}"].append(f1_w)
                    allowed_w, causal_w = collect_measured_budget(model)
                    fr_w = (allowed_w / causal_w) if (allowed_w and causal_w) else None
                    if fr_w is not None:
                        fracs[f"window@{r}"].append(fr_w)
                    sample_preds[f"window@{r}"] = {
                        "pred": pred_w,
                        "f1": round(100.0 * f1_w, 2),
                        "budget_pct": round(100.0 * fr_w, 2) if fr_w is not None else None,
                    }

            del ids
            set_long_context_condition(model, req_depth=0, darksnail_mode=False, attention_backend=attention_backend)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if fout is not None:
                fout.write(
                    json.dumps(
                        {
                            "idx": idx_s,
                            "_id": sample.get("_id"),
                            "backbone_model": current_backbone,
                            "prompt_tokens": prompt_len,
                            "truncated": trunc,
                            "answers": sample["answers"],
                            "conditions": sample_preds,
                        }
                    )
                    + "\n"
                )
                fout.flush()

            if (idx_s + 1) % 10 == 0:
                live_str = " | ".join(
                    f"{c}: {100.0 * sum(v) / len(v):.1f}" for c, v in per_f1.items() if v
                )
                tqdm.write(f"  [{idx_s + 1}/{len(data)}] Running F1 -> {live_str}")
    finally:
        if fout is not None:
            fout.close()

    set_long_context_condition(model, req_depth=0, darksnail_mode=False, attention_backend=attention_backend)

    results: Dict[str, Any] = {}
    for c in conds:
        vals = per_f1[c]
        fr = fracs[c]
        results[c] = {
            "f1": round(100.0 * sum(vals) / max(1, len(vals)), 2),
            "f1_ci95": [round(100.0 * x, 2) for x in bootstrap_ci(vals)],
            "n": len(vals),
            "measured_budget_pct": round(100.0 * sum(fr) / len(fr), 2) if fr else None,
            "per_sample_f1": [round(100.0 * x, 2) for x in vals],
        }

    for r in depths:
        ds_c = f"darksnail@{r}"
        v4_c = f"v4_triad@{r}"
        win_c = f"window@{r}"
        if ds_c in per_f1 and v4_c in per_f1:
            diffs_v4 = [a - b for a, b in zip(per_f1[ds_c], per_f1[v4_c])]
            results[ds_c]["minus_v4_triad_f1"] = round(100.0 * sum(diffs_v4) / max(1, len(diffs_v4)), 2)
            results[ds_c]["minus_v4_triad_ci95"] = [round(100.0 * x, 2) for x in bootstrap_ci(diffs_v4)]
            results[ds_c]["minus_v4_triad_pvalue"] = round(paired_permutation_pvalue(diffs_v4), 6)
            results[ds_c]["wins_vs_v4_triad"] = sum(1 for d in diffs_v4 if d > 1e-6)
            results[ds_c]["losses_vs_v4_triad"] = sum(1 for d in diffs_v4 if d < -1e-6)
            results[ds_c]["ties_vs_v4_triad"] = sum(1 for d in diffs_v4 if abs(d) <= 1e-6)
        if ds_c in per_f1 and win_c in per_f1:
            diffs_w = [a - b for a, b in zip(per_f1[ds_c], per_f1[win_c])]
            results[ds_c]["minus_window_f1"] = round(100.0 * sum(diffs_w) / max(1, len(diffs_w)), 2)
            results[ds_c]["minus_window_ci95"] = [round(100.0 * x, 2) for x in bootstrap_ci(diffs_w)]
            results[ds_c]["minus_window_pvalue"] = round(paired_permutation_pvalue(diffs_w), 6)
        if ds_c in per_f1 and "dense" in per_f1:
            diffs_d = [a - b for a, b in zip(per_f1[ds_c], per_f1["dense"])]
            results[ds_c]["minus_dense_f1"] = round(100.0 * sum(diffs_d) / max(1, len(diffs_d)), 2)
            results[ds_c]["minus_dense_ci95"] = [round(100.0 * x, 2) for x in bootstrap_ci(diffs_d)]
            results[ds_c]["minus_dense_pvalue"] = round(paired_permutation_pvalue(diffs_d), 6)
        if v4_c in per_f1 and win_c in per_f1:
            diffs_v4_w = [a - b for a, b in zip(per_f1[v4_c], per_f1[win_c])]
            results[v4_c]["minus_window_f1"] = round(100.0 * sum(diffs_v4_w) / max(1, len(diffs_v4_w)), 2)
            results[v4_c]["minus_window_ci95"] = [round(100.0 * x, 2) for x in bootstrap_ci(diffs_v4_w)]

    return {
        "n_samples": len(data),
        "n_truncated": n_trunc,
        "max_ctx": int(max_ctx),
        "prompt_style": prompt_style,
        "enable_thinking": bool(enable_thinking),
        "effective_max_new_tokens": int(effective_max_new_tokens),
        "attention_backend": attention_backend,
        "depths": list(depths),
        "mean_layer16_zeno_flux": round(sum(zeno_logs) / len(zeno_logs), 4) if zeno_logs else None,
        "results": results,
    }


def load_v4_baseline_references(repo_root: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load the archived 200-sample QASPER and 50-position Banal NIAH V4 Triad baseline JSONs."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    qasper_path = root / "results" / "baselines" / "qasper_router_summary_block_list_v4_triad.json"
    niah_path = root / "results" / "baselines" / "niah_sweep_banal_v4_triad.json"
    out: Dict[str, Any] = {}
    if qasper_path.exists():
        with open(qasper_path, "r", encoding="utf-8") as f:
            out["qasper_v4_200"] = strict_json_load(f)
    if niah_path.exists():
        with open(niah_path, "r", encoding="utf-8") as f:
            out["banal_niah_v4_50"] = strict_json_load(f)
    return out

