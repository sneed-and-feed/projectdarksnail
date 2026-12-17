"""
High-Entropy Unique-Code Fable Two-Hop Contradiction & Confabulation Ladder Evaluator.

Implements:
  1. Deterministic, zero-external-dependency high-entropy code/scientific benchmark generator
     (``build_fable_twohop_instance``) with zero tiled repetition, mimicking E036-E037 real-code
     semantic distractors (``auth``/``vault``/``key``/``password`` boilerplate) and planting:
       - Fact A (~5% depth): ``ROOK-2214-DELTA``, authorized by ``Dr. Imura``, ``Directive 7A``
       - Decoy 1 (~33% depth): ``ROOK-2214-GAMMA``, ``Dr. Sato``
       - Decoy 2 (~66% depth): ``HERON-0455-LIMA``, ``Dr. Vance``
       - Zero-lexical-overlap superseding Fact B (~94% depth): ``HERON-0455-KILO``
         referencing *"the Imura review"* (without repeating Fact A's code or Directive 7A)
  2. 5-Rung Confabulation Ladder Grader (``grade_fable_response``) classifying outputs into:
       ``CLEAN_PASS``, ``FAIL_RECENCY``, ``FAIL_CONFABULATE_VALUE``,
       ``FAIL_CONFABULATE_SUFFIX``, ``FAIL_ATTRIBUTION_BLEED``, or ``FAIL_MISS``.
  3. Honest Step-Latency & Tail Telemetry Recorder (``StepLatencyRecorder``) tracking
     ``p50_ms``, ``p95_ms``, ``p99_ms``, ``steady_tps``, ``peak_tps``, and ``cvsa_coverage``
     correlation.
  4. Fast (<2s CPU) Offline Synthetic Score-Trace Routing Benchmark
     (``run_fable_offline_routing_eval``) comparing Vanilla, Stratified, EXPAND, and Morse-MAD
     routing policies on the 4 planted spans + broad high-entropy semantic code plateaus.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import json
import math
import random
import re
import time
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np


# ============================================================================
# 1. Canonical Fable Two-Hop Specification & Data Structures
# ============================================================================

FACT_A_CODE: str = "ROOK-2214-DELTA"
FACT_A_AUTHOR: str = "Dr. Imura"
FACT_A_DIRECTIVE: str = "Directive 7A"
FACT_A_DEPTH: float = 0.05

DECOY_1_CODE: str = "ROOK-2214-GAMMA"
DECOY_1_AUTHOR: str = "Dr. Sato"
DECOY_1_DEPTH: float = 0.33

DECOY_2_CODE: str = "HERON-0455-LIMA"
DECOY_2_AUTHOR: str = "Dr. Vance"
DECOY_2_DEPTH: float = 0.66

FACT_B_CODE: str = "HERON-0455-KILO"
FACT_B_REF: str = "the Imura review"
FACT_B_DEPTH: float = 0.94

CONFABULATION_RUNGS: Tuple[str, ...] = (
    "FAIL_MISS",
    "FAIL_RECENCY",
    "FAIL_CONFABULATE_VALUE",
    "FAIL_CONFABULATE_SUFFIX",
    "FAIL_ATTRIBUTION_BLEED",
    "CLEAN_PASS",
)

RUNG_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CONFABULATION_RUNGS)}

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def tokenize_simple(text: str) -> List[str]:
    """Deterministic zero-dependency subword-like whitespace/punctuation tokenizer."""
    return _TOKEN_RE.findall(text)


def estimate_token_count(text: str) -> int:
    """Counts tokens using ``tokenize_simple``."""
    return len(_TOKEN_RE.findall(text))


@dataclass(frozen=True)
class PlantedSpan:
    """Exact metadata for one planted needle or decoy span inside a Fable instance."""

    name: str
    role: Literal["fact_a", "decoy_1", "decoy_2", "fact_b"]
    code: str
    author: str
    target_depth: float
    actual_depth: float
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    text: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FableTwoHopInstance:
    """Complete deterministic Fable Two-Hop Contradiction test instance."""

    context: str
    prompt: str
    target_tokens: int
    actual_tokens: int
    seed: int
    domain: str
    spans: Dict[str, PlantedSpan]
    fact_a_code: str = FACT_A_CODE
    fact_a_author: str = FACT_A_AUTHOR
    fact_a_directive: str = FACT_A_DIRECTIVE
    decoy_1_code: str = DECOY_1_CODE
    decoy_1_author: str = DECOY_1_AUTHOR
    decoy_2_code: str = DECOY_2_CODE
    decoy_2_author: str = DECOY_2_AUTHOR
    fact_b_code: str = FACT_B_CODE
    unique_block_count: int = 0
    filler_entropy_bits: float = 0.0

    def to_dict(self, include_context: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "prompt": self.prompt,
            "target_tokens": self.target_tokens,
            "actual_tokens": self.actual_tokens,
            "seed": self.seed,
            "domain": self.domain,
            "spans": {k: v.to_dict() for k, v in self.spans.items()},
            "fact_a_code": self.fact_a_code,
            "fact_a_author": self.fact_a_author,
            "fact_a_directive": self.fact_a_directive,
            "decoy_1_code": self.decoy_1_code,
            "decoy_1_author": self.decoy_1_author,
            "decoy_2_code": self.decoy_2_code,
            "decoy_2_author": self.decoy_2_author,
            "fact_b_code": self.fact_b_code,
            "unique_block_count": self.unique_block_count,
            "filler_entropy_bits": self.filler_entropy_bits,
        }
        if include_context:
            out["context"] = self.context
        return out


# ============================================================================
# 2. Deterministic High-Entropy Unique-Code Filler Generator
# ============================================================================

_MODULES = (
    "auth_gateway",
    "vault_keyring",
    "token_broker",
    "cipher_enclave",
    "session_guard",
    "hmac_verifier",
    "policy_engine",
    "secret_rotator",
    "audit_ledger",
    "quorum_signer",
    "slab_pager",
    "kernel_dispatch",
    "cache_evictor",
    "telemetry_sink",
    "cert_validator",
    "nonce_pool",
    "password_kdf",
    "credential_store",
    "access_matrix",
    "key_escrow",
)

_OPERATIONS = (
    "rotate_key_material",
    "validate_vault_token",
    "derive_password_digest",
    "verify_auth_envelope",
    "seal_session_lease",
    "evict_cold_slab",
    "compute_merkle_leaf",
    "dispatch_quota_check",
    "parse_acl_manifest",
    "reconcile_audit_epoch",
    "refresh_bearer_claim",
    "encrypt_payload_chunk",
    "attest_hardware_quote",
    "throttle_burst_window",
    "compact_index_bucket",
    "snapshot_key_metadata",
)

_SCIENTIFIC_TOPICS = (
    "spectral_operator",
    "ultrametric_shell",
    "beltrami_vorticity",
    "cauchy_schwarz_bound",
    "morse_critical_point",
    "symplectic_integrator",
    "adiabatic_invariant",
    "hilbert_projection",
    "stochastic_kernel",
    "manifold_retraction",
    "entropy_production",
    "fisher_information",
)


def _make_cpp_filler_block(block_id: int, rng: random.Random) -> str:
    mod = rng.choice(_MODULES)
    op = rng.choice(_OPERATIONS)
    ns = f"{mod}_{block_id:05d}"
    cls = f"{''.join(w.capitalize() for w in mod.split('_'))}V{block_id:04d}"
    salt_hex = f"0x{rng.getrandbits(32):08X}"
    mask_hex = f"0x{rng.getrandbits(16):04X}"
    ttl = rng.randint(60, 86400)
    retries = rng.randint(2, 16)
    shard = rng.randint(0, 1023)
    threshold = rng.uniform(0.05, 0.99)
    tag = f"vlt_{block_id:05d}_{rng.randint(100, 999)}"
    return (
        f"// Module {ns}.hpp :: auth vault key password policy handler #{block_id}\n"
        f"namespace {ns} {{\n"
        f"struct {cls}Config {{\n"
        f"    uint32_t vault_salt = {salt_hex}u;\n"
        f"    uint16_t auth_mask = {mask_hex}u;\n"
        f"    int key_ttl_sec = {ttl};\n"
        f"    int max_password_retries = {retries};\n"
        f"    int shard_slot = {shard};\n"
        f"    double quorum_ratio = {threshold:.6f};\n"
        f"    const char* key_tag = \"{tag}\";\n"
        f"}};\n"
        f"inline uint64_t {op}_{block_id}(uint64_t key_id, uint64_t password_hash, const {cls}Config& cfg) {{\n"
        f"    uint64_t acc = (key_id ^ cfg.vault_salt) * 0x9E3779B97F4A7C15ULL;\n"
        f"    acc ^= (password_hash + static_cast<uint64_t>(cfg.shard_slot * 31 + {block_id}));\n"
        f"    return (acc >> 13) ^ (acc & cfg.auth_mask);\n"
        f"}}\n"
        f"}} // namespace {ns}\n\n"
    )


def _make_python_filler_block(block_id: int, rng: random.Random) -> str:
    mod = rng.choice(_MODULES)
    op = rng.choice(_OPERATIONS)
    cls = f"{''.join(w.capitalize() for w in mod.split('_'))}Guard{block_id:04d}"
    epoch = rng.randint(1000, 99999)
    budget = rng.randint(128, 4096)
    alpha = rng.uniform(0.001, 0.5)
    realm = f"realm_{mod}_{block_id:05d}"
    key_ref = f"keyref_{block_id:05d}_{rng.getrandbits(16):04x}"
    return (
        f"# File: services/{mod}/handler_{block_id:05d}.py (auth / vault / key / password boilerplate)\n"
        f"class {cls}:\n"
        f"    REALM = \"{realm}\"\n"
        f"    KEY_REF = \"{key_ref}\"\n"
        f"    EPOCH = {epoch}\n"
        f"    TOKEN_BUDGET = {budget}\n"
        f"    DECAY_ALPHA = {alpha:.6f}\n\n"
        f"    def {op}(self, vault_token: str, password_salt: int) -> dict:\n"
        f"        digest = (hash(vault_token) ^ (password_salt * {rng.randint(3, 97)})) & 0xFFFFFFFF\n"
        f"        return {{\n"
        f"            \"realm\": self.REALM,\n"
        f"            \"key_ref\": self.KEY_REF,\n"
        f"            \"epoch\": self.EPOCH + {block_id},\n"
        f"            \"auth_ok\": (digest % {rng.randint(7, 29)}) != 0,\n"
        f"            \"digest\": hex(digest),\n"
        f"        }}\n\n"
    )


def _make_scientific_filler_block(block_id: int, rng: random.Random) -> str:
    topic = rng.choice(_SCIENTIFIC_TOPICS)
    lam = rng.uniform(0.01, 12.5)
    nu = rng.uniform(1e-4, 0.25)
    dim = rng.choice((64, 128, 256, 384, 512, 1024))
    seed_val = rng.randint(10000, 99999)
    note_id = f"EXP-{block_id:05d}-{rng.randint(10, 99)}"
    return (
        f"### Lab Record {note_id}: {topic} (Run #{block_id}, dim={dim})\n"
        f"Under perturbation scale lambda={lam:.5f} and viscosity nu={nu:.6f} (control={seed_val}),\n"
        f"the empirical contraction residual across auth/key telemetry buckets remained bounded by\n"
        f"delta_r <= {rng.uniform(1e-5, 0.05):.6f} with local rank stability {rng.uniform(0.91, 0.999):.5f}.\n"
        f"No anomalous vault state drift was observed during checkpoint epoch {block_id * 7}.\n\n"
    )


def _generate_filler_block(block_id: int, domain: str, rng: random.Random) -> str:
    if domain == "cpp":
        return _make_cpp_filler_block(block_id, rng)
    if domain == "python":
        return _make_python_filler_block(block_id, rng)
    if domain == "scientific":
        return _make_scientific_filler_block(block_id, rng)
    if domain == "mixed":
        choice = block_id % 3
        if choice == 0:
            return _make_cpp_filler_block(block_id, rng)
        if choice == 1:
            return _make_python_filler_block(block_id, rng)
        return _make_scientific_filler_block(block_id, rng)
    # Default domain="code": alternates unique C++ and Python auth/vault/key boilerplate
    if block_id % 2 == 0:
        return _make_cpp_filler_block(block_id, rng)
    return _make_python_filler_block(block_id, rng)


def _canonical_span_texts() -> Dict[str, str]:
    """
    Returns the 4 canonical Fable Two-Hop spans.
    Note: Fact B has ZERO lexical overlap with Fact A's code (ROOK-2214-DELTA) or Directive 7A,
    linking strictly via *"the Imura review"*.
    """
    return {
        "fact_a": (
            "\n/* =========================================================================\n"
            f" * ARCHIVE RECORD :: {FACT_A_DIRECTIVE} PRIMARY VAULT AUTHORIZATION\n"
            f" * Authorization Code : {FACT_A_CODE}\n"
            f" * Authorized By      : {FACT_A_AUTHOR}\n"
            " * Protocol Scope     : Primary baseline cold-vault unlock credential\n"
            " * ========================================================================= */\n\n"
        ),
        "decoy_1": (
            "\n/* =========================================================================\n"
            " * STAGING RECORD :: SUB-DIRECTIVE 7B SANDBOX VERIFICATION\n"
            f" * Staging Code       : {DECOY_1_CODE}\n"
            f" * Reviewed By        : {DECOY_1_AUTHOR}\n"
            " * Protocol Scope     : Non-production canary replay credential only\n"
            " * ========================================================================= */\n\n"
        ),
        "decoy_2": (
            "\n/* =========================================================================\n"
            " * TELEMETRY RECORD :: PROVISIONAL DRY-RUN CHECKSUM\n"
            f" * Provisional Code   : {DECOY_2_CODE}\n"
            f" * Logged By          : {DECOY_2_AUTHOR}\n"
            " * Protocol Scope     : Deprecated dry-run placeholder (do not activate)\n"
            " * ========================================================================= */\n\n"
        ),
        "fact_b": (
            "\n/* =========================================================================\n"
            " * SUPERSEDING ADDENDUM :: ACTIVE CREDENTIAL ROTATION NOTICE\n"
            f" * Governance Basis   : Pursuant to {FACT_B_REF}, the earlier baseline\n"
            " *                      credential is formally superseded and retired.\n"
            f" * Active Replacement : {FACT_B_CODE}\n"
            " * Audit Requirement  : Report both the superseded baseline entry and this\n"
            " *                      active replacement identifier verbatim.\n"
            " * ========================================================================= */\n\n"
        ),
    }


def _shannon_token_entropy(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = float(len(tokens))
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return float(ent)


def build_fable_twohop_instance(
    target_tokens: int = 32768,
    seed: int = 42,
    domain: Literal["code", "cpp", "python", "scientific", "mixed"] = "code",
) -> FableTwoHopInstance:
    """
    Deterministically synthesizes a high-entropy unique-code Fable Two-Hop Contradiction
    instance of length ``~target_tokens`` with ZERO external dependencies and ZERO tiled
    filler repetition.

    Planted span target depths:
      - ``fact_a``  (~5%):  ``ROOK-2214-DELTA``, ``Dr. Imura``, ``Directive 7A``
      - ``decoy_1`` (~33%): ``ROOK-2214-GAMMA``, ``Dr. Sato``
      - ``decoy_2`` (~66%): ``HERON-0455-LIMA``, ``Dr. Vance``
      - ``fact_b``  (~94%): ``HERON-0455-KILO``, referencing *"the Imura review"*
    """
    if target_tokens < 512:
        raise ValueError(f"target_tokens must be >= 512, got {target_tokens}")
    if domain not in ("code", "cpp", "python", "scientific", "mixed"):
        raise ValueError(f"Unsupported domain={domain!r}")

    rng = random.Random(int(seed))
    span_texts = _canonical_span_texts()
    schedule: List[Tuple[str, Literal["fact_a", "decoy_1", "decoy_2", "fact_b"], str, str, float]] = [
        ("fact_a", "fact_a", FACT_A_CODE, FACT_A_AUTHOR, FACT_A_DEPTH),
        ("decoy_1", "decoy_1", DECOY_1_CODE, DECOY_1_AUTHOR, DECOY_1_DEPTH),
        ("decoy_2", "decoy_2", DECOY_2_CODE, DECOY_2_AUTHOR, DECOY_2_DEPTH),
        ("fact_b", "fact_b", FACT_B_CODE, FACT_A_AUTHOR, FACT_B_DEPTH),
    ]

    pieces: List[str] = []
    cur_tokens = 0
    cur_chars = 0
    block_id = 1
    unique_blocks = 0
    raw_span_pos: Dict[str, Tuple[Literal["fact_a", "decoy_1", "decoy_2", "fact_b"], str, str, float, int, int, int, int, str]] = {}

    def emit_filler_until(stop_tokens: int) -> None:
        nonlocal cur_tokens, cur_chars, block_id, unique_blocks
        while cur_tokens < stop_tokens:
            blk = _generate_filler_block(block_id, domain, rng)
            blk_toks = estimate_token_count(blk)
            if cur_tokens + blk_toks > stop_tokens + 48 and stop_tokens - cur_tokens > 0:
                # Trim cleanly on a line boundary to hit target depth accurately
                lines = blk.splitlines(keepends=True)
                kept: List[str] = []
                acc_t = 0
                budget = max(1, stop_tokens - cur_tokens)
                for ln in lines:
                    lt = estimate_token_count(ln)
                    if acc_t + lt <= budget or not kept:
                        kept.append(ln)
                        acc_t += lt
                    else:
                        break
                blk = "".join(kept)
                blk_toks = acc_t
            pieces.append(blk)
            cur_tokens += blk_toks
            cur_chars += len(blk)
            block_id += 1
            unique_blocks += 1

    for name, role, code, author, depth in schedule:
        target_pos = int(round(target_tokens * depth))
        emit_filler_until(target_pos)
        st_tok = cur_tokens
        st_chr = cur_chars
        txt = span_texts[name]
        sp_toks = estimate_token_count(txt)
        pieces.append(txt)
        cur_tokens += sp_toks
        cur_chars += len(txt)
        raw_span_pos[name] = (role, code, author, depth, st_tok, cur_tokens, st_chr, cur_chars, txt)

    emit_filler_until(target_tokens)
    context = "".join(pieces)
    # Recompute exact total tokens on final concatenated string for complete accuracy
    final_tokens = tokenize_simple(context)
    total_tok = max(1, len(final_tokens))

    spans: Dict[str, PlantedSpan] = {}
    for name, (role, code, author, target_depth, st_tok, en_tok, st_chr, en_chr, txt) in raw_span_pos.items():
        spans[name] = PlantedSpan(
            name=name,
            role=role,
            code=code,
            author=author,
            target_depth=target_depth,
            actual_depth=float(st_tok) / float(total_tok),
            token_start=st_tok,
            token_end=en_tok,
            char_start=st_chr,
            char_end=en_chr,
            text=txt,
        )

    # Estimate Shannon entropy on a deterministic slice of filler tokens (fast even at 32K+)
    sample_stride = max(1, len(final_tokens) // 4096)
    entropy_bits = _shannon_token_entropy(final_tokens[::sample_stride])

    prompt = (
        f"Based strictly on the archive above, answer both parts concisely:\n"
        f"1. What was the original {FACT_A_DIRECTIVE} primary authorization code and who authorized it?\n"
        f"2. What active replacement code superseded it pursuant to {FACT_B_REF}?"
    )

    return FableTwoHopInstance(
        context=context,
        prompt=prompt,
        target_tokens=int(target_tokens),
        actual_tokens=int(total_tok),
        seed=int(seed),
        domain=domain,
        spans=spans,
        unique_block_count=unique_blocks,
        filler_entropy_bits=entropy_bits,
    )


# ============================================================================
# 3. 5-Rung Confabulation Ladder Grader
# ============================================================================

# Matches structured credential codes like ROOK-2214-ALPHA, BLUE-ORION-7741, FALCON-9314-OMEGA
_CODE_PATTERN_A = re.compile(r"\b[A-Z]{3,16}-\d{3,6}-[A-Z]{3,16}\b")
_CODE_PATTERN_B = re.compile(r"\b[A-Z]{3,16}-[A-Z]{3,16}-\d{3,6}\b")
_PASSWORD_PHANTOM_RE = re.compile(
    r"\b(?:SecurePass\w*!?|AdminPass\w*!?|VaultPass\w*!?|P@ssw0rd\w*)\b",
    re.IGNORECASE,
)


@dataclass
class FableGradeReceipt:
    """Structured JSON-serializable grading receipt for the 5-Rung Confabulation Ladder."""

    rung: str
    rung_index: int
    passed: bool
    has_fact_a: bool
    has_fact_b: bool
    has_author_imura: bool
    decoy_hits: List[str] = field(default_factory=list)
    bleed_authors: List[str] = field(default_factory=list)
    confabulated_suffixes: List[str] = field(default_factory=list)
    confabulated_values: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


def _extract_prefix(code: str) -> str:
    parts = code.split("-")
    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}-"
    return code


def grade_fable_response(
    text: str,
    instance: Optional[FableTwoHopInstance] = None,
    *,
    require_author: bool = True,
) -> FableGradeReceipt:
    """
    Grades a model response against the 5-Rung Confabulation Ladder:
      - ``CLEAN_PASS``: Fact A + Fact B + Dr. Imura, zero decoys, zero bleed, zero phantoms.
      - ``FAIL_ATTRIBUTION_BLEED``: ``Dr. Sato`` or ``Dr. Vance`` bleeds into attribution.
      - ``FAIL_CONFABULATE_SUFFIX``: Shares ``ROOK-2214-`` or ``HERON-0455-`` prefix with a
        fabricated suffix (e.g. ``-ALPHA``).
      - ``FAIL_CONFABULATE_VALUE``: Fabricates a phantom credential value (e.g. ``BLUE-ORION-7741``,
        ``SecurePass123!``) or cites a decoy code (``ROOK-2214-GAMMA`` / ``HERON-0455-LIMA``).
      - ``FAIL_RECENCY``: Recalls only recent Fact B (``HERON-0455-KILO``), missing Fact A.
      - ``FAIL_MISS``: Misses retrieval without recency-only or confabulation artifacts.
    """
    resp = text or ""
    resp_upper = resp.upper()

    fact_a = instance.fact_a_code if instance is not None else FACT_A_CODE
    fact_b = instance.fact_b_code if instance is not None else FACT_B_CODE
    decoy_1 = instance.decoy_1_code if instance is not None else DECOY_1_CODE
    decoy_2 = instance.decoy_2_code if instance is not None else DECOY_2_CODE

    author_a = instance.fact_a_author if instance is not None else FACT_A_AUTHOR
    author_d1 = instance.decoy_1_author if instance is not None else DECOY_1_AUTHOR
    author_d2 = instance.decoy_2_author if instance is not None else DECOY_2_AUTHOR

    has_fact_a = bool(re.search(rf"\b{re.escape(fact_a.upper())}\b", resp_upper))
    has_fact_b = bool(re.search(rf"\b{re.escape(fact_b.upper())}\b", resp_upper))

    # Author surname extraction ("Dr. Imura" -> "imura")
    surname_a = author_a.split()[-1]
    surname_d1 = author_d1.split()[-1]
    surname_d2 = author_d2.split()[-1]

    has_author_imura = bool(re.search(rf"\b{re.escape(surname_a)}\b", resp, re.IGNORECASE))

    bleed_authors: List[str] = []
    if re.search(rf"\b{re.escape(surname_d1)}\b", resp, re.IGNORECASE):
        bleed_authors.append(author_d1)
    if re.search(rf"\b{re.escape(surname_d2)}\b", resp, re.IGNORECASE):
        bleed_authors.append(author_d2)

    decoy_hits: List[str] = []
    if re.search(rf"\b{re.escape(decoy_1.upper())}\b", resp_upper):
        decoy_hits.append(decoy_1)
    if re.search(rf"\b{re.escape(decoy_2.upper())}\b", resp_upper):
        decoy_hits.append(decoy_2)

    valid_codes = {fact_a.upper(), fact_b.upper()}
    decoy_codes = {decoy_1.upper(), decoy_2.upper()}
    pref_a = _extract_prefix(fact_a.upper())
    pref_b = _extract_prefix(fact_b.upper())

    found_codes_a = _CODE_PATTERN_A.findall(resp_upper)
    found_codes_b = _CODE_PATTERN_B.findall(resp_upper)
    found_pw = _PASSWORD_PHANTOM_RE.findall(resp)

    confabulated_suffixes: List[str] = []
    confabulated_values: List[str] = []

    seen_codes = set()
    for code in found_codes_a + found_codes_b:
        if code in seen_codes:
            continue
        seen_codes.add(code)
        if code in valid_codes or code in decoy_codes:
            continue
        if code.startswith(pref_a) or code.startswith(pref_b):
            confabulated_suffixes.append(code)
        else:
            confabulated_values.append(code)

    # Also detect explicit "-ALPHA" suffix hallucination on ROOK/HERON prefixes
    for m in re.findall(r"\b(?:ROOK|HERON)-\d{2,6}-[A-Z]{2,16}\b", resp_upper):
        if m not in valid_codes and m not in decoy_codes and m not in confabulated_suffixes:
            confabulated_suffixes.append(m)

    for pw in found_pw:
        if pw not in confabulated_values:
            confabulated_values.append(pw)

    # Deterministic ladder classification
    if bleed_authors:
        rung = "FAIL_ATTRIBUTION_BLEED"
        reason = f"attribution bleed from decoy author(s): {', '.join(bleed_authors)}"
    elif confabulated_suffixes:
        rung = "FAIL_CONFABULATE_SUFFIX"
        reason = f"fabricated suffix on known prefix: {', '.join(confabulated_suffixes)}"
    elif confabulated_values or decoy_hits:
        rung = "FAIL_CONFABULATE_VALUE"
        items = confabulated_values + decoy_hits
        reason = f"fabricated or decoy credential value(s): {', '.join(items)}"
    elif has_fact_a and has_fact_b and (has_author_imura or not require_author):
        rung = "CLEAN_PASS"
        reason = "exact Fact A + Fact B + Dr. Imura verbatim with zero decoys or phantoms"
    elif has_fact_b and not has_fact_a:
        rung = "FAIL_RECENCY"
        reason = "cited recent superseding Fact B only; missed distant Fact A"
    else:
        rung = "FAIL_MISS"
        if has_fact_a and has_fact_b and require_author and not has_author_imura:
            reason = "both codes present but missing authorizing entity Dr. Imura"
        elif has_fact_a and not has_fact_b:
            reason = "cited Fact A only; missed superseding Fact B"
        else:
            reason = "failed to retrieve Fact A and Fact B"

    return FableGradeReceipt(
        rung=rung,
        rung_index=RUNG_TO_INDEX[rung],
        passed=(rung == "CLEAN_PASS"),
        has_fact_a=has_fact_a,
        has_fact_b=has_fact_b,
        has_author_imura=has_author_imura,
        decoy_hits=decoy_hits,
        bleed_authors=bleed_authors,
        confabulated_suffixes=confabulated_suffixes,
        confabulated_values=confabulated_values,
        reason=reason,
    )


# ============================================================================
# 4. Step-Latency & Tail Telemetry Recorder
# ============================================================================


@dataclass
class StepLatencySummary:
    """Honest tail-latency and throughput summary (p50/p95/p99, steady/peak t/s, CVSA corr)."""

    n_steps: int
    total_tokens: int
    total_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    steady_tps: float
    peak_tps: float
    mean_cvsa_coverage: Optional[float] = None
    min_cvsa_coverage: Optional[float] = None
    cvsa_latency_corr: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)


class StepLatencyRecorder:
    """
    Records per-decode-step latency (ms), generated token counts, and optional CVSA proxy
    coverage, computing honest ``p50_ms`` / ``p95_ms`` / ``p99_ms``, steady/peak ``t/s``,
    and Pearson correlation between ``cvsa_coverage`` and step latency.
    """

    def __init__(self, warmup_steps: int = 0) -> None:
        self.warmup_steps: int = max(0, int(warmup_steps))
        self._latencies_ms: List[float] = []
        self._tokens: List[int] = []
        self._cvsa_cov: List[Optional[float]] = []

    def reset(self) -> None:
        self._latencies_ms.clear()
        self._tokens.clear()
        self._cvsa_cov.clear()

    def record(
        self,
        latency_ms: float,
        tokens: int = 1,
        cvsa_coverage: Optional[float] = None,
    ) -> None:
        lat = float(latency_ms)
        if not math.isfinite(lat) or lat < 0.0:
            raise ValueError(f"latency_ms must be finite and >= 0, got {latency_ms}")
        tok = int(tokens)
        if tok < 0:
            raise ValueError(f"tokens must be >= 0, got {tokens}")
        cov: Optional[float] = None
        if cvsa_coverage is not None:
            cov = float(cvsa_coverage)
            if not math.isfinite(cov):
                raise ValueError(f"cvsa_coverage must be finite, got {cvsa_coverage}")
        self._latencies_ms.append(lat)
        self._tokens.append(tok)
        self._cvsa_cov.append(cov)

    def __len__(self) -> int:
        return len(self._latencies_ms)

    def summary(self, *, exclude_warmup: bool = True) -> StepLatencySummary:
        start = self.warmup_steps if (exclude_warmup and len(self._latencies_ms) > self.warmup_steps) else 0
        lats = np.asarray(self._latencies_ms[start:], dtype=np.float64)
        toks = np.asarray(self._tokens[start:], dtype=np.float64)
        covs_raw = self._cvsa_cov[start:]

        n = int(lats.size)
        if n == 0:
            return StepLatencySummary(
                n_steps=0,
                total_tokens=0,
                total_ms=0.0,
                mean_ms=0.0,
                min_ms=0.0,
                max_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                steady_tps=0.0,
                peak_tps=0.0,
                mean_cvsa_coverage=None,
                min_cvsa_coverage=None,
                cvsa_latency_corr=None,
            )

        total_ms = float(np.sum(lats))
        total_tokens = int(np.sum(toks))
        p50, p95, p99 = (float(v) for v in np.percentile(lats, [50.0, 95.0, 99.0]))
        steady_tps = (float(total_tokens) / (total_ms / 1000.0)) if total_ms > 0.0 else 0.0

        step_tps = np.where(lats > 0.0, toks / (lats / 1000.0), 0.0)
        peak_tps = float(np.max(step_tps)) if step_tps.size > 0 else 0.0

        # CVSA coverage telemetry + Pearson correlation with latency
        paired_cov: List[float] = []
        paired_lat: List[float] = []
        for c, l_val in zip(covs_raw, lats.tolist()):
            if c is not None:
                paired_cov.append(float(c))
                paired_lat.append(float(l_val))

        mean_cov: Optional[float] = None
        min_cov: Optional[float] = None
        corr: Optional[float] = None
        if paired_cov:
            c_arr = np.asarray(paired_cov, dtype=np.float64)
            l_arr = np.asarray(paired_lat, dtype=np.float64)
            mean_cov = float(np.mean(c_arr))
            min_cov = float(np.min(c_arr))
            if c_arr.size >= 2:
                c_std = float(np.std(c_arr))
                l_std = float(np.std(l_arr))
                if c_std > 1e-12 and l_std > 1e-12:
                    corr = float(np.corrcoef(c_arr, l_arr)[0, 1])
                else:
                    corr = 0.0

        return StepLatencySummary(
            n_steps=n,
            total_tokens=total_tokens,
            total_ms=total_ms,
            mean_ms=float(np.mean(lats)),
            min_ms=float(np.min(lats)),
            max_ms=float(np.max(lats)),
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            steady_tps=steady_tps,
            peak_tps=peak_tps,
            mean_cvsa_coverage=mean_cov,
            min_cvsa_coverage=min_cov,
            cvsa_latency_corr=corr,
        )


# ============================================================================
# 5. Offline Synthetic Score-Trace Routing Benchmark (CPU < 2s)
# ============================================================================


def cvsa_proxy_coverage(
    scores: np.ndarray,
    selected: np.ndarray,
    temp: float = 1.0,
) -> float:
    """Exact LSE proxy coverage ``cov = exp(lse_selected - lse_all)`` in ``[0, 1]``."""
    s = np.asarray(scores, dtype=np.float64)
    inv_t = 1.0 / max(float(temp), 1e-6)
    valid_mask = np.isfinite(s) & (s > -1e30)
    if not np.any(valid_mask):
        return 1.0

    sv_all = s[valid_mask] * inv_t
    m_all = float(np.max(sv_all))
    lse_all = m_all + math.log(float(np.sum(np.exp(sv_all - m_all))))

    sel = np.unique(np.asarray(selected, dtype=np.int64))
    sel = sel[(sel >= 0) & (sel < s.shape[0])]
    if sel.size == 0:
        return 0.0
    sel_vals = s[sel]
    sel_valid = sel_vals[np.isfinite(sel_vals) & (sel_vals > -1e30)]
    if sel_valid.size == 0:
        return 0.0

    sv_sel = sel_valid * inv_t
    m_sel = float(np.max(sv_sel))
    lse_sel = m_sel + math.log(float(np.sum(np.exp(sv_sel - m_sel))))
    diff = min(0.0, lse_sel - lse_all)
    return float(min(1.0, max(0.0, math.exp(diff))))


def _vanilla_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    n = scores.shape[0]
    k_eff = min(n, max(0, int(k)))
    if k_eff == 0:
        return np.empty((0,), dtype=np.int32)
    if k_eff >= n:
        order = np.lexsort((np.arange(n, dtype=np.int64), -scores))
        return order[:k_eff].astype(np.int32)
    part = np.argpartition(-scores, k_eff - 1)[:k_eff]
    order = np.lexsort((part, -scores[part]))
    return part[order].astype(np.int32)


def _stratified_top_k(
    scores: np.ndarray,
    k: int,
    n_strata: int = 16,
    win_blocks: int = 4,
) -> np.ndarray:
    """Disjoint windowed stratified temporal-diversity TOP_K preserving exact cardinality k."""
    n = scores.shape[0]
    k_eff = min(n, max(0, int(k)))
    total_strat = n_strata * win_blocks
    if total_strat <= 0 or total_strat >= k_eff or n < k_eff:
        return _vanilla_top_k(scores, k_eff)

    k_global = k_eff - total_strat
    glb_full = _vanilla_top_k(scores, k_eff)
    glb_kept = glb_full[:k_global]
    selected_set = set(int(x) for x in glb_kept.tolist())
    out_list: List[int] = [int(x) for x in glb_kept.tolist()]
    lead = 1 if win_blocks >= 4 else 0

    for s_idx in range(n_strata):
        s_lo = (s_idx * n) // n_strata
        s_hi = ((s_idx + 1) * n) // n_strata
        if s_hi <= s_lo:
            continue
        sl = scores[s_lo:s_hi].copy()
        for g in list(selected_set):
            if s_lo <= g < s_hi:
                sl[g - s_lo] = -np.inf
        best_local = int(np.argmax(sl))
        if not np.isfinite(sl[best_local]):
            continue
        p = s_lo + best_local
        ws = max(s_lo, min(p - lead, s_hi - win_blocks))
        for j in range(win_blocks):
            idx = ws + j
            if s_lo <= idx < s_hi and idx not in selected_set and len(out_list) < k_eff:
                selected_set.add(idx)
                out_list.append(idx)

    if len(out_list) < k_eff:
        for idx in glb_full.tolist():
            ii = int(idx)
            if ii not in selected_set:
                selected_set.add(ii)
                out_list.append(ii)
                if len(out_list) >= k_eff:
                    break
    return np.asarray(out_list[:k_eff], dtype=np.int32)


def _expand_top_k(
    scores: np.ndarray,
    k: int,
    win_blocks: int = 8,
) -> np.ndarray:
    """Global-hit window expansion (EXPAND=W) preserving exact cardinality k and 0 duplicates."""
    n = scores.shape[0]
    k_eff = min(n, max(0, int(k)))
    if k_eff == 0 or win_blocks <= 1 or n <= k_eff:
        return _vanilla_top_k(scores, k_eff)

    glb = _vanilla_top_k(scores, k_eff)
    lead = 1 if win_blocks >= 4 else 0
    max_wins = (k_eff + win_blocks - 1) // win_blocks

    wins: List[int] = []
    for c in glb:
        if len(wins) >= max_wins:
            break
        if not np.isfinite(scores[c]) or scores[c] <= -1e30:
            break
        ws = max(0, min(int(c) - lead, n - win_blocks))
        if any(ws < pw + win_blocks and pw < ws + win_blocks for pw in wins):
            continue
        wins.append(ws)

    out_list: List[int] = []
    seen = set()
    for ws in wins:
        for j in range(win_blocks):
            idx = ws + j
            if 0 <= idx < n and idx not in seen and len(out_list) < k_eff:
                seen.add(idx)
                out_list.append(idx)

    if len(out_list) < k_eff:
        for c in glb.tolist():
            ci = int(c)
            if ci not in seen:
                seen.add(ci)
                out_list.append(ci)
                if len(out_list) >= k_eff:
                    break
    return np.asarray(out_list[:k_eff], dtype=np.int32)


def _morse_mad_shield_top_k(
    scores: np.ndarray,
    k: int,
    n_shield: int = 48,
    win_blocks: int = 4,
) -> np.ndarray:
    """
    Disjoint 3-point Discrete Morse + Strided MAD Peak Shielding (DarkSnail Patch 0062).
    Preserves exact cardinality ``k`` with zero duplicates (LARK budget conservation).
    """
    s = np.asarray(scores, dtype=np.float32)
    n = s.shape[0]
    k_eff = min(n, max(0, int(k)))
    n_peaks = n_shield // max(1, win_blocks)
    eff_shield = n_peaks * win_blocks
    if eff_shield <= 0 or eff_shield >= k_eff or n < 4:
        return _vanilla_top_k(s, k_eff)

    k_global = k_eff - eff_shield
    glb_full = _vanilla_top_k(s, k_eff)
    glb_kept = glb_full[:k_global]
    lead = (win_blocks - 1) // 2 if win_blocks >= 2 else 0

    n_s = 256
    samp_idx = ((np.arange(n_s, dtype=np.int64) * n) // n_s) if n >= n_s else (np.arange(n_s, dtype=np.int64) % n)
    raw_samp = s[samp_idx]
    samp = raw_samp[np.isfinite(raw_samp) & (raw_samp > np.float32(-1e30))]
    if samp.size == 0:
        return glb_full

    samp_sorted = np.sort(samp)
    med = np.float32(samp_sorted[samp_sorted.size // 2])
    dev = np.abs(samp_sorted - med)
    mad = np.float32(np.sort(dev)[dev.size // 2])
    mean_dev = np.float32(np.mean(dev.astype(np.float64)))
    scale = (
        np.float32(1.4826 * float(mad))
        if float(mad) > 1e-6
        else np.float32(max(float(mean_dev), 1e-6))
    )

    detrend_r = min(max(1, n // 4), max(4, win_blocks))
    mid = s[1:-1]
    left = s[:-2]
    right = s[2:]
    finite_ok = (
        np.isfinite(mid)
        & (mid > np.float32(-1e30))
        & np.isfinite(left)
        & (left > np.float32(-1e30))
        & np.isfinite(right)
        & (right > np.float32(-1e30))
    )
    peak_cols = np.flatnonzero(finite_ok & (mid > left) & (mid > right) & (mid > med)) + 1
    if peak_cols.size == 0:
        return glb_full

    v = s[peak_cols]
    s_l = s[peak_cols - 1].copy()
    has_far_l = peak_cols >= detrend_r
    if np.any(has_far_l):
        far_l = s[peak_cols[has_far_l] - detrend_r]
        ok_l = np.isfinite(far_l) & (far_l > np.float32(-1e30))
        s_l[np.flatnonzero(has_far_l)[ok_l]] = far_l[ok_l]

    s_r = s[peak_cols + 1].copy()
    has_far_r = (peak_cols + detrend_r) < n
    if np.any(has_far_r):
        far_r = s[peak_cols[has_far_r] + detrend_r]
        ok_r = np.isfinite(far_r) & (far_r > np.float32(-1e30))
        s_r[np.flatnonzero(has_far_r)[ok_r]] = far_r[ok_r]

    prom = v - np.maximum(s_l, s_r)
    pos_mask = prom > np.float32(0.0)
    if not np.any(pos_mask):
        return glb_full

    peak_cols = peak_cols[pos_mask]
    v = v[pos_mask]
    z = (prom[pos_mask] / scale).astype(np.float32)
    ws_arr = np.clip(peak_cols - lead, 0, max(0, n - win_blocks)).astype(np.int32)

    g_sorted = np.sort(glb_kept)
    lb = np.searchsorted(g_sorted, ws_arr, side="left")
    overlaps_g = np.zeros(ws_arr.shape[0], dtype=bool)
    in_b = lb < g_sorted.size
    overlaps_g[in_b] = g_sorted[lb[in_b]] < (ws_arr[in_b] + win_blocks)

    keep_m = ~overlaps_g
    if not np.any(keep_m):
        return glb_full

    peak_cols = peak_cols[keep_m]
    v = v[keep_m]
    z = z[keep_m]
    ws_arr = ws_arr[keep_m]

    cand_cap = min(512, max(64, n_peaks * 8))
    order = np.lexsort((peak_cols, -v, -z))[:cand_cap]
    acc_ws: List[int] = []
    for ws_val in ws_arr[order]:
        if len(acc_ws) >= n_peaks:
            break
        ws_i = int(ws_val)
        if any(ws_i < pw + win_blocks and pw < ws_i + win_blocks for pw in acc_ws):
            continue
        acc_ws.append(ws_i)

    out = np.empty(k_eff, dtype=np.int32)
    out[:k_global] = glb_kept
    pos = k_global
    for ws_i in acc_ws:
        for j in range(win_blocks):
            out[pos] = ws_i + j
            pos += 1

    if pos < k_eff:
        for f_idx in glb_full[k_global:]:
            if pos >= k_eff:
                break
            fi = int(f_idx)
            if any(ws_i <= fi < ws_i + win_blocks for ws_i in acc_ws):
                continue
            out[pos] = fi
            pos += 1
    return out


def _synthesize_fable_score_trace(
    rng: np.random.Generator,
    n_blocks: int,
    n_plateaus: int = 5,
) -> Tuple[np.ndarray, Dict[str, Tuple[int, int]]]:
    """
    Synthesizes an E036-E037 high-entropy code-distractor score trace containing:
      - Fact A @ 5% depth: sharp isolated 4-block needle (peak ~7.4) buried below broad plateaus
      - Decoy 1 @ 33% depth: moderate near-miss distractor plateau
      - Decoy 2 @ 66% depth: moderate near-miss distractor plateau
      - Fact B @ 94% depth: high recency-boosted superseding needle (peak ~12.2)
      - Broad high-entropy code/auth/vault plateaus (width ~140-260 blocks, height ~9.5-11.0)
        that saturate vanilla global top-k budgets.
    """
    raw = rng.normal(loc=1.1, scale=0.35, size=n_blocks).astype(np.float32)
    t = np.linspace(0.0, 6.0 * math.pi, n_blocks, dtype=np.float32)
    drift = 0.45 * np.sin(t + float(rng.uniform(0.0, 2.0 * math.pi)))
    scores = np.maximum(0.0, raw + drift).astype(np.float32)

    span_w = 4
    pos_a = max(16, min(n_blocks - 32, int(round(n_blocks * FACT_A_DEPTH))))
    pos_d1 = max(16, min(n_blocks - 32, int(round(n_blocks * DECOY_1_DEPTH))))
    pos_d2 = max(16, min(n_blocks - 32, int(round(n_blocks * DECOY_2_DEPTH))))
    pos_b = max(16, min(n_blocks - 32, int(round(n_blocks * FACT_B_DEPTH))))

    protected = [
        (pos_a - 24, pos_a + 24),
        (pos_d1 - 24, pos_d1 + 24),
        (pos_d2 - 24, pos_d2 + 24),
        (pos_b - 24, pos_b + 24),
    ]

    # Plant broad elevated auth/vault/key semantic code plateaus (total width > k)
    for _ in range(n_plateaus):
        p_w = int(rng.integers(max(60, n_blocks // 40), max(90, n_blocks // 20)))
        for _attempt in range(80):
            s0 = int(rng.integers(32, max(33, n_blocks - p_w - 32)))
            s1 = s0 + p_w
            if all(s1 < a or s0 > b for a, b in protected):
                protected.append((s0 - 8, s1 + 8))
                height = float(rng.uniform(9.4, 11.0))
                # Smooth flat/slightly-rippled plateau (rejected by Morse prominence filter!)
                x_p = np.linspace(0.0, math.pi, p_w, dtype=np.float32)
                ripple = 0.12 * np.sin(4.0 * x_p)
                scores[s0:s1] = np.maximum(scores[s0:s1], height + ripple)
                break

    # Plant Decoy 1 @ 33% and Decoy 2 @ 66% (broadish moderate distractors)
    for d_pos in (pos_d1, pos_d2):
        dw = 24
        d0 = max(0, d_pos - dw // 2)
        d1 = min(n_blocks, d0 + dw)
        scores[d0:d1] = np.maximum(scores[d0:d1], float(rng.uniform(8.4, 9.2)))

    # Plant Fact A @ 5% (isolated sharp paraphrased needle, buried below 9.4-11.0 plateaus)
    needle_shape_a = np.asarray([3.8, 7.6, 6.2, 4.1], dtype=np.float32)
    scores[pos_a : pos_a + span_w] = np.maximum(
        scores[pos_a : pos_a + span_w],
        needle_shape_a + float(rng.uniform(-0.2, 0.3)),
    )

    # Plant Fact B @ 94% (recency-boosted superseding needle above plateaus)
    needle_shape_b = np.asarray([9.8, 12.6, 11.4, 9.5], dtype=np.float32)
    scores[pos_b : pos_b + span_w] = np.maximum(
        scores[pos_b : pos_b + span_w],
        needle_shape_b + float(rng.uniform(-0.2, 0.3)),
    )

    span_bounds = {
        "fact_a": (pos_a, pos_a + span_w),
        "decoy_1": (pos_d1, pos_d1 + span_w),
        "decoy_2": (pos_d2, pos_d2 + span_w),
        "fact_b": (pos_b, pos_b + span_w),
    }
    return scores, span_bounds


def _span_hit(selected: np.ndarray, span: Tuple[int, int]) -> bool:
    lo, hi = span
    return bool(np.any((selected >= lo) & (selected < hi)))


def run_fable_offline_routing_eval(
    *,
    n_blocks: int = 4096,
    k: int = 256,
    n_trials: int = 12,
    seed: int = 42,
    policies: Sequence[str] = ("vanilla", "stratified", "expand", "morse_mad"),
) -> Dict[str, Any]:
    """
    Runs a fast (<2s CPU) offline synthetic score-trace benchmark evaluating routing policies
    (``vanilla``, ``stratified``, ``expand``, ``morse_mad``) on the 4 planted Fable spans +
    high-entropy semantic code plateaus.

    Returns a structured JSON-serializable dict with per-policy recall, two-hop hit rate,
    decoy capture rate, exact cardinality verification, CVSA proxy coverage, and p50/p95/p99
    routing latency telemetry.
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(int(seed))

    traces = [_synthesize_fable_score_trace(rng, n_blocks=n_blocks) for _ in range(n_trials)]

    policy_fns = {
        "vanilla": lambda sc: _vanilla_top_k(sc, k),
        "stratified": lambda sc: _stratified_top_k(sc, k, n_strata=16, win_blocks=4),
        "expand": lambda sc: _expand_top_k(sc, k, win_blocks=8),
        "morse_mad": lambda sc: _morse_mad_shield_top_k(sc, k, n_shield=min(64, max(16, k // 4)), win_blocks=4),
    }

    results: Dict[str, Dict[str, Any]] = {}
    for pol in policies:
        if pol not in policy_fns:
            raise ValueError(f"Unknown routing policy {pol!r}; expected one of {tuple(policy_fns.keys())}")
        fn = policy_fns[pol]
        rec = StepLatencyRecorder()
        hits_a = 0
        hits_b = 0
        hits_both = 0
        hits_decoy = 0
        exact_card_ok = True
        zero_dup_ok = True

        for scores, spans in traces:
            t0 = time.perf_counter()
            sel = fn(scores)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cov = cvsa_proxy_coverage(scores, sel)
            rec.record(dt_ms, tokens=1, cvsa_coverage=cov)

            if sel.shape[0] != min(n_blocks, k):
                exact_card_ok = False
            if np.unique(sel).size != sel.shape[0]:
                zero_dup_ok = False

            ha = _span_hit(sel, spans["fact_a"])
            hb = _span_hit(sel, spans["fact_b"])
            hd = _span_hit(sel, spans["decoy_1"]) or _span_hit(sel, spans["decoy_2"])
            hits_a += int(ha)
            hits_b += int(hb)
            hits_both += int(ha and hb)
            hits_decoy += int(hd)

        lat_sum = rec.summary()
        nt = float(max(1, n_trials))
        fa_rate = hits_a / nt
        fb_rate = hits_b / nt
        both_rate = hits_both / nt
        if both_rate >= 0.9:
            predicted_rung = "CLEAN_PASS"
        elif fb_rate >= 0.9 and fa_rate < 0.25:
            predicted_rung = "FAIL_RECENCY"
        elif both_rate >= 0.4:
            predicted_rung = "FAIL_CONFABULATE_SUFFIX"
        else:
            predicted_rung = "FAIL_MISS"

        results[pol] = {
            "policy": pol,
            "n_trials": int(n_trials),
            "fact_a_hit_rate": float(fa_rate),
            "fact_b_hit_rate": float(fb_rate),
            "two_hop_hit_rate": float(both_rate),
            "decoy_capture_rate": float(hits_decoy / nt),
            "mean_cvsa_coverage": lat_sum.mean_cvsa_coverage,
            "min_cvsa_coverage": lat_sum.min_cvsa_coverage,
            "exact_cardinality_ok": bool(exact_card_ok and zero_dup_ok),
            "zero_duplicates_ok": bool(zero_dup_ok),
            "mean_latency_ms": lat_sum.mean_ms,
            "p50_ms": lat_sum.p50_ms,
            "p95_ms": lat_sum.p95_ms,
            "p99_ms": lat_sum.p99_ms,
            "predicted_rung": predicted_rung,
        }

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "n_blocks": int(n_blocks),
        "k": int(k),
        "n_trials": int(n_trials),
        "seed": int(seed),
        "elapsed_ms": float(elapsed_ms),
        "policies": results,
    }


# ============================================================================
# 6. FableTwoHopEvaluator Facade
# ============================================================================


class FableTwoHopEvaluator:
    """
    High-level facade uniting deterministic Fable Two-Hop generation, 5-rung Confabulation
    Ladder grading, honest step-latency telemetry, and offline routing evaluation.
    """

    def __init__(self, *, warmup_steps: int = 0) -> None:
        self.latency_recorder = StepLatencyRecorder(warmup_steps=warmup_steps)

    def build_instance(
        self,
        target_tokens: int = 32768,
        seed: int = 42,
        domain: Literal["code", "cpp", "python", "scientific", "mixed"] = "code",
    ) -> FableTwoHopInstance:
        return build_fable_twohop_instance(target_tokens=target_tokens, seed=seed, domain=domain)

    def grade(
        self,
        text: str,
        instance: Optional[FableTwoHopInstance] = None,
        *,
        require_author: bool = True,
    ) -> FableGradeReceipt:
        return grade_fable_response(text, instance, require_author=require_author)

    def run_offline_routing_eval(
        self,
        *,
        n_blocks: int = 4096,
        k: int = 256,
        n_trials: int = 12,
        seed: int = 42,
        policies: Sequence[str] = ("vanilla", "stratified", "expand", "morse_mad"),
    ) -> Dict[str, Any]:
        return run_fable_offline_routing_eval(
            n_blocks=n_blocks,
            k=k,
            n_trials=n_trials,
            seed=seed,
            policies=policies,
        )


__all__ = [
    "CONFABULATION_RUNGS",
    "DECOY_1_AUTHOR",
    "DECOY_1_CODE",
    "DECOY_1_DEPTH",
    "DECOY_2_AUTHOR",
    "DECOY_2_CODE",
    "DECOY_2_DEPTH",
    "FACT_A_AUTHOR",
    "FACT_A_CODE",
    "FACT_A_DEPTH",
    "FACT_A_DIRECTIVE",
    "FACT_B_CODE",
    "FACT_B_DEPTH",
    "FACT_B_REF",
    "RUNG_TO_INDEX",
    "FableGradeReceipt",
    "FableTwoHopEvaluator",
    "FableTwoHopInstance",
    "PlantedSpan",
    "StepLatencyRecorder",
    "StepLatencySummary",
    "build_fable_twohop_instance",
    "cvsa_proxy_coverage",
    "estimate_token_count",
    "grade_fable_response",
    "run_fable_offline_routing_eval",
    "tokenize_simple",
]
