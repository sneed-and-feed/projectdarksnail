# Pinned External Oracles, Baselines & CI Verification Protocol (`v0.3.0` Wave 2)

Project DarkSnail: Bi-Hemispheric $\times$ Ultrametric Triad Synthesis for ARC-AGI & Gemma 4  
**External Pinning Specification, Benchmark Protocol & Verified Receipt Ledger**  
*Baseline Commit Anchor: `f838610` | Python Runtime: `3.12.13` (local CPU) / `3.11` (GitHub Actions CI)*  
*Native Rust Arena: `SparseRouteArena` (`796,096 B`, `align(64)`, `#![no_std]`, `0` dynamic heap allocations)*

---

## 1. Executive Summary & 4-Tier External Pinning Protocol

Prior DarkSnail evaluations relied predominantly on internal references (e.g., `masked_reference_attention`, `v4_triad@r`, `window@r`, `unshielded_greedy`, and `brain-ai` S2 fallbacks) and contained three concrete integrity defects identified during internal audit:

1. **Analytical Speedup Formula**: `scripts/benchmark_block_sparse_gemma4.py` previously reported a synthetic speedup (`ideal_speedup * 0.72`) rather than wall-clock timings via `time.perf_counter_ns`.
2. **Three-Way Rust Arena Footprint Mismatch**: `results/verified_block_sparse_summary.json` reported `202,368 B`, `results/bcm2712_cache_receipts.json` reported `796,160 B`, while the live `darksnail_sparse_rs` binary (`sparse_route_arena_size()`) and `ctypes.sizeof(CSparseRouteArena)` are exactly `796,096 B` (`align=64`).
3. **BCM2712 L3 Reset Truncation & CI Coverage Gaps**: `scripts/verify_bcm2712_cache.py` previously cleared L3 sets `0..2048` instead of all `4096` sets, and `.github/workflows/ci.yml` omitted `scipy`, `networkx`, `scripts/verify_block_bridge_theorems.py`, `DARKSNAIL_REQUIRE_NATIVE=1` enforcement, and automated receipt-integrity checks.

Wave 2 resolves every defect and establishes a reproducible **4-Tier External Pinning Protocol** cleanly separating what executes deterministically on local CPU today from what runs on Colab GPU later:

| Tier | Track & Scope | Execution Tier (CPU Now) | Colab GPU / Optional Extension | Primary Pinned Receipt |
| :--- | :--- | :--- | :--- | :--- |
| Tier 1 | Mathematical, topological, native Rust SIMD & attention external oracles (W2-A) | `cpu_pytorch_fallback` (`torch.nn.functional.scaled_dot_product_attention`, eager `flex_attention`, `scipy`, `networkx`, native `darksnail_sparse_rs`) | `gpu_triton` (`@triton.jit` block-sparse prefill & compiled `flex_attention` on CUDA) | `results/external_oracle_parity_receipts.json`<br>`results/verified_block_sparse_summary.json` |
| Tier 2 | Iso-budget sparse-attention & KV-cache external baselines (W2-B) | `cpu_frozen_kv_replay` (pure-PyTorch implementations + committed `v5_dec2026` router sidecar on Gemma-4-geometry p-RoPE traces) | `gpu_frozen_kv_capture` (non-invasive `google/gemma-4-31B-it` trace dump via `scripts/capture_gemma4_kv_trace.py` + optional `kvpress==0.5.5` cross-check) | `results/sparse_attention_external_baselines.json` |
| Tier 3 | Zero-leakage domain-agnostic ARC-AGI-3 & ARC-AGI-1 external baselines (W2-C) | `cpu_offline_arc3` (6 external agents on all 25 offline `arc_agi` games at `1000` & `2500` action budgets) + ARC-1 standalone-vs-S2 audit | Published GPU / API frontier leaderboard anchors (version- and date-pinned reference tables, never conflated with CPU-matched budgets) | `results/arc3_external_baselines_summary.json`<br>`results/arc1_external_baselines_summary.json` |
| Tier 4 | Receipt integrity, BCM2712 hardware cache audit & CI gatekeeping (W2-D) | `cpu_ci_gate` (`50,000,000`-ref BCM2712 cache verifier, `SHA256SUMS.txt` sidecar audit, zero-path-leak scanner, schema & native ABI gates) | Identical CI gate enforced on GitHub Actions `ubuntu-latest` with `cargo build --release` and `DARKSNAIL_REQUIRE_NATIVE=1` | `results/bcm2712_cache_receipts.json`<br>`tests/test_receipt_integrity_and_ci.py` |

### 1.1 Unified Pinned-Receipt Schema & Statistical Standards

Every Wave 2 receipt JSON enforces a common top-level contract validated automatically by `tests/test_receipt_integrity_and_ci.py`:

- **Required Header Keys**: `schema_version`, `benchmark_suite`, `git_commit` (7–40 hex SHA), `timestamp_utc` (ISO-8601 UTC), `execution_tier` (explicitly distinguishing CPU fallback vs. GPU Triton vs. offline replay), `environment` (OS, CPU, thread count, pinned package versions, sidecar SHA-256 digests, live native arena byte size), `protocol`, `results`, and `summary` (plus `paired_statistics` where head-to-head baselines are compared).
- **Timing Discipline**: All latency and speedup receipts use `time.perf_counter_ns` with `warmup >= 5` and `trials >= 30`, reporting `median_us`, `iqr_us`, `p95_us`, and genuine measured speedups. Analytical or hardcoded speedup multipliers are banned and statically rejected by CI.
- **Paired Non-Parametric Statistics**: Head-to-head comparisons report paired `scipy.stats.wilcoxon(zero_method="wilcox")` (two-sided and directional p-values), exact sign tests, and bootstrap 95% confidence intervals.
- **Zero Local Path Leaks**: Every file under `results/*.json`, `results/baselines/*.json`, and `docs/PINNED_EXTERNAL_BASELINES.md` is scanned to guarantee zero occurrences of local user-home directory paths, Windows drive-letter paths, Linux home prefixes, or Colab mount prefixes.
- **Strict Native Enforcement & RNG Hygiene**: Setting `DARKSNAIL_REQUIRE_NATIVE=1` forbids silent fallback to pure Python when native Rust C-ABI libraries are expected, and parity self-checks use isolated local RNG streams (`np.random.default_rng`, `torch.Generator`) without mutating global RNG state.

### 1.2 Frozen-KV-Trace Replay Protocol (CPU Now vs. Colab GPU Later)

To bridge local CPU verification and full-scale `google/gemma-4-31B-it` GPU evaluation with zero divergence in baseline logic, Tier 2 defines a versioned **Frozen-KV-Trace** bundle format (`.safetensors` tensor payload + SHA-256-verified JSON manifest):

- **Captured Per-Global-Layer Tensors**: `q`, `k`, `v`, `k_raw_log_norm`, optional `w_o_col_norms`, `position_ids`, `dense_out_fp32`, and `dense_lse_fp32`.
- **Pinned Trace Metadata**: `model_id`, `layer_idx` (from the 10 Gemma 4 global layers `[5, 11, 17, 23, 29, 35, 41, 47, 53, 59]`), `sm_scale = 1.0`, `prope_ratio = 0.25` (`d_rope = 128`, `d_nope = 384`, `D = 512`), `H_q = 32`, `H_kv = 4`, `attention_k_eq_v = True`, `route_block = 128`, `task`, and `needle_token_span`.
- **Two Capture Modes Sharing One Loader**:
  - *Local CPU Mode (`--synthetic-gemma4`)*: Generates deterministic Gemma-4-geometry p-RoPE needle-in-haystack and multi-needle traces immediately on CPU and routes them using the real committed `gemma4_31b_router_v5_dec2026.safetensors` sidecar.
  - *Colab GPU Mode (`scripts/capture_gemma4_kv_trace.py`)*: Attaches non-invasive forward hooks to `google/gemma-4-31B-it` global attention layers in a single GPU pass, dumping real traces that replay identically offline on CPU across all external baselines.
- **Optional End-to-End Tiny CPU Proxy Models** ($\le 1.5\text{B}$): For optional Hugging Face end-to-end text proxies without a 31B GPU, ungated `Qwen/Qwen3-0.6B` (28L, GQA 16Q:8KV, 32K context, QK-Norm, passing `enable_thinking=False`) and `Qwen/Qwen2.5-0.5B-Instruct` (no QK-Norm contrast for `Knorm`) are CI-safe Apache 2.0 proxies, while gated `google/gemma-3-270m-it` (18L, 5:1 local/global hybrid, QK-Norm) and `google/gemma-3-1b-it` (26L, 5:1 hybrid) are structurally faithful 5:1 local/global proxies when `HF_TOKEN` is supplied.

---

## 2. Pinned Runtime Environment, Sidecars & Dataset Manifests

### 2.1 Pinned Software Packages

| Package / Toolchain | Local `.venv` Version | GitHub Actions CI | Pinning Notes & Pitfalls |
| :--- | :--- | :--- | :--- |
| Python | `3.12.13` (Windows x64) | `3.11` (`ubuntu-latest`) | `arc-agi`/`arcengine` require Python $\ge 3.12$; receipt integrity gates still run on Python 3.11 CI |
| `torch` | `2.14.1+cpu` | CPU wheel | `F.scaled_dot_product_attention(..., enable_gqa=True)` and eager `flex_attention` verified on CPU (`HAS_TRITON=False`) |
| `scipy` | `1.18.1` | Installed via pip | Primary external oracle for `fft.dct`, `linalg`, `stats`, `sparse`, `optimize`, `ndimage` |
| `numpy` | `2.5.4` | Installed via pip | Exact fp64 reference arithmetic for native Rust SIMD checks |
| `networkx` | `3.7` | Installed via pip | External oracle for `pagerank` and `strongly_connected_components` |
| `safetensors` | `0.8.0` | Installed via pip | Router sidecars and Frozen-KV-Trace `.safetensors` serialization |
| `pytest` | `9.1.1` | Installed via pip | Zero silent skips; `DARKSNAIL_REQUIRE_NATIVE=1` enforced |
| `arc-agi` | `0.9.9` | Offline receipt gate | Pin via `importlib.metadata.version("arc-agi")` (no module `__version__` attribute; PyPI latest `0.9.10`) |
| `arcengine` | `0.9.3` | Offline receipt gate | Pin via `importlib.metadata.version("arcengine")`; **critical pitfall**: `arcengine.__version__` hardcodes stale `"0.1.0"` |
| `rustc` / `cargo` | `1.100.1` | Preinstalled on runner | Builds `#![no_std]` `darksnail_sparse_rs` (`cargo test && cargo build --release`) |
| `kvpress` (optional Colab) | Not installed locally | Optional `[baselines-hf]` | Pin `kvpress==0.5.5` + `transformers>=5.5.0` for Colab HF cross-checks; verify Gemma-4 `k_eq_v` hooks before trusting unmodified |

### 2.2 Committed Router Sidecar Integrity (`checkpoints/router_sidecars/SHA256SUMS.txt`)

All three router sidecar checkpoints are verified by streaming SHA-256 digest in `tests/test_receipt_integrity_and_ci.py`:

| Sidecar Filename | Size (Bytes) | Pinned SHA-256 Digest | Role |
| :--- | :--- | :--- | :--- |
| `gemma4_31b_router_v5_dec2026.safetensors` | `30,527,048` | `a2dd88bf8e69ef7ba9ba65a2b1a1b72fef4e0465e43bd6af8e37e1be7f2fda25` | Active Gemma 4 31B global-layer router (used live in Tier 2 CPU replay) |
| `gemma4_31b_router_v4.safetensors` | `85,381,064` | `f3f9b4cc217ac47df791872ffc7bf5d12abb464d82c226c12a651b80a4d5f5e2` | Prior V4 Gemma 4 31B router baseline |
| `llama31_8b_router_v3.safetensors` | `12,123,720` | `246f42cd90e174ca6b6315e7cf657f33a5d4846adc04bc52073d79e162ef79c5` | Llama 3.1 8B cross-architecture router |

### 2.3 Offline 25-Game ARC-AGI-3 Environment Manifest

All offline ARC-AGI-3 runs target `data/arc_agi_3_environments/<game4>/<hash8>/` explicitly (never `environment_files/{re86,sk48}`, which contains identical `.py` logic paired with older `metadata.json` digests `a20e067a24d8cafa` and `ef8c0ad34a49d4e8`):

- **Total Corpus**: 25 games, 183 levels, 17,135 total human `baseline_actions`, `64 x 64` 16-color frames.
- **Control Tags**: `keyboard_click` (13), `click` (7), `keyboard` (4), untagged `ft09` (1, `available_actions=[6]`). Six games expose `ACTION7` (Undo): `ar25`, `bp35`, `lf52`, `sb26`, `sk48`, `su15`.
- **Budget-Ceiling Discovery**: Six of the 25 games have total human `baseline_actions` strictly greater than `1000` (`dc22`: `1,228`; `lf52`: `1,339`; `m0r0`: `1,107`; `re86`: `1,255`; `sk48`: `1,070`; `wa30`: `1,843`). Consequently, even a 100% human oracle cannot finish all 25 games under `--max-actions 1000`. Wave 2 therefore enforces dual-budget reporting: `max_actions = 1000` (exact backward parity with prior DarkSnail receipts) alongside human-feasible `max_actions = 2500` (strictly exceeding `wa30`'s `1,843` human baseline without leaking `metadata.json` to any agent).

---

## 3. Tier 1: External Mathematical, Topological, Native Rust & Attention Oracles (W2-A)

### 3.1 Complete Primitive-to-Oracle Pinning Map

| DarkSnail Subsystem & Primitive | External Reference Oracle | Verification Scope & Pitfalls | Target Tolerance |
| :--- | :--- | :--- | :--- |
| Block-sparse prefill (`block_sparse_gemma4_prefill`, HiLS off/on) & `block_list_attention` | Stock `F.scaled_dot_product_attention(..., enable_gqa=True)` & eager `torch.nn.attention.flex_attention` | `S` in `{256, 640, 1024, 2048}`, `r` in `{2, 3, 4, 5}` (`S >= 640` exercises `NB >= 5` block bridge); `BlockMask.from_kv_blocks` MUST pass `mask_mod = lambda b, h, qi, ki: qi >= ki` to avoid dense diagonal blocks | `fp32 <= 1e-5`, `bf16 <= 1e-2` |
| Span-shielded decode (`span_shielded_gemma4_decode`: base, JSSA, CVSA, CertKV, KVFetch) | Stock `F.scaled_dot_product_attention` with explicit boolean/additive mask | Gemma-4 GQA geometry (`H_q=32, H_kv=4`), genuine `perf_counter_ns` latency comparison | `fp32 <= 1e-5`, `bf16 <= 1e-2` |
| Native Rust SIMD (`compute_knope_beltrami_salience_native`, `apply_morse_mad_gate_native`, `apply_darksnail_block_bridge_native`) | fp64 NumPy + `scipy.stats.median_abs_deviation` | Documents 256-strided sampling & upper-median `[128]` indexing; `perf_counter_ns` (`warmup >= 5, trials >= 30`); RNG state preserved | Exact index match (`100%`), `0.0` MAD residual, `perf_counter_ns` real speedup |
| DCT-II bases (`readout.py`, `gemma4.py`, `shell.py`) | `scipy.fft.dct` / `scipy.fft.dctn(..., type=2)` | 1D and 2D orthonormal type-II cosine transform parity | `fp32 <= 1e-6`, `fp64 <= 1e-12` |
| Lie-group, Stiefel & Triad operators (`step_rank2_so16_cayley_rotor`, `cayley_stiefel_step`, `SkewSymmetricTriadOperator`, `SlowFastTriadCascade`) | `scipy.linalg.solve` & `scipy.linalg.expm` | Exact angle $\theta = 2 \arctan(\alpha / 2)$ for rank-2 $\mathrm{SO}(16)$, $O(\tau^3)$ Stiefel convergence, orthogonality and spherical norm conservation | `fp64 <= 1e-13`, `fp32 <= 1e-5`, norm drift `<= 1e-8` |
| Robust statistics & evaluation metrics (`morse_mad_zscore`, `compute_binary_auroc`, `exact_mcnemar_pvalue`, `paired_permutation_pvalue`, `compute_marginal_wasserstein1_distance`) | `scipy.stats.median_abs_deviation`, `mannwhitneyu`, `binomtest`, `wilcoxon`, `wasserstein_distance` | Documents `1.4826` vs $1 / \Phi^{-1}(0.75)$ MAD Gaussian scaling | MAD `<= 3e-6`, exact / `<= 1e-12` |
| Graph, spectral, optimization & algebraic topology (`compute_topocompress_ppr_block_salience`, `project_simplex_box`, `compute_cobs_block_stats`, `compute_jssa_projection`, `hungarian_linear_assignment`, `compute_tarjan_scc`, `compute_first_betti_cavities`, `_connected_components_2d`, Petri/TiK/H1 projectors) | `scipy.sparse.csr_matrix` + `networkx.pagerank`, `scipy.optimize.brentq` / `linear_sum_assignment`, `scipy.linalg.svd` / `eigh` / `null_space` / `orth`, `scipy.sparse.csgraph.connected_components(connection="strong")` + `networkx.strongly_connected_components`, `scipy.ndimage.label` | Forces NumPy fallback on Hungarian solver to pin it directly against `linear_sum_assignment`; exact 2D connected component & Betti-1 cavity equality | PageRank `<= 1e-6`, Simplex `<= 1e-9`, Hungarian/Nullspace `<= 1e-12`, CC/SCC exact |

### 3.2 Verified Tier 1 Oracle Parity & Microbenchmark Summary

Verified from `results/external_oracle_parity_receipts.json` (`6 / 6` suites PASS in `24.869 s`, `execution_tier = cpu_pytorch_fallback`, `DARKSNAIL_REQUIRE_NATIVE=1`, `warmup = 5`, `trials = 30`) and `results/verified_block_sparse_summary.json` (`ALL_GATES_PASSED`, live `SparseRouteArena = 796,096 B`, `align = 64`, `r = 5` max global budget `30.94% < 35%`, zero synthetic speedup formulas):

| Oracle Gate | External Reference | Worst-Case Residual | Measured Latency / Speedup (`perf_counter_ns`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| Block-Sparse Prefill (`S` in `{256, 640, 1024, 2048}`, `r` in `{2..5}`, `16/16` cases; `12` with `NB >= 5` bridge) | `F.scaled_dot_product_attention(..., enable_gqa=True)` & eager `flex_attention` (`mask_mod: qi >= ki`) | `8.34e-7` vs SDPA fp32 (`3.58e-7` vs FlexAttention; `9.77e-4` bf16; `7.15e-7` HiLS ON; `100%` CSR exact; `4.47e-8` with causal `mask_mod` vs `2.92` without) | GeoMean `0.436x` vs C++ CPU SDPA (honest `cpu_pytorch_fallback`, no Triton) | PASS |
| Span-Shielded Decode (`S` in `{256..2048}`, base / JSSA / CVSA / CertKV / KVFetch) | `F.scaled_dot_product_attention` + `scipy.special.logsumexp` | `2.38e-7` fp32 (`8.94e-7` max SDPA parity in `verified_block_sparse_summary.json`) | `1.815x` (`6,186.25` vs `11,230.60 us` at `S=2048, D=256`); GeoMean `3.90x` at `32Q:4KV, D=512, S in {2048..6000}` | PASS |
| Native Rust SIMD (`darksnail_sparse_rs`, `S = 6000`, `796,096 B` arena, RNG isolated) | fp64 NumPy + `scipy.stats.median_abs_deviation` (256-strided `[128]` upper median documented) | Salience `5.96e-8` vs Py / `5.05e-8` vs fp64; Morse-MAD `0.0`; Block Bridge `100%` int exact (`Delta = -8192`) | Salience `5.39x` (`8,821.85` vs `47,572.35 us`), Morse-MAD `3.71x` (`70.15` vs `260.30 us`), Block Bridge `100.61x` (`82.45` vs `8,295.25 us`); GeoMean `12.63x` | PASS |
| DCT-II Bases (`readout.py`, `gemma4.py`, `shell.py`) | `scipy.fft.dct` / `dctn(..., type=2)` + `scipy.linalg.qr` | `1.41e-6` 1D / `1.05e-5` 2D / `7.71e-8` subspace projector | Correctness gate | PASS |
| Lie-Group, Stiefel & Triad (`arc3.py`, `gemma4.py`, `readout.py`) | `scipy.linalg.solve` & `scipy.linalg.expm` | `SO(16)` `2.22e-16` vs `solve` / `1.11e-16` vs `expm`; Stiefel `5.58e-8` (`O(tau^3)` ratios `[8.03, 8.144, 8.131]`); Triad orth `9.31e-9`; `SlowFast` sphere drift `0.0` | Correctness gate | PASS |
| Robust Stats & Metrics (`morse_mad_zscore`, AUROC, McNemar, permutation, Wasserstein-1) | `scipy.stats.median_abs_deviation`, `mannwhitneyu`, `binomtest`, `permutation_test`, `wilcoxon`, `wasserstein_distance` | MAD `3.69e-7` (`1.4826`) / `5.64e-6` (`scale="normal"`); AUROC `0.0`; McNemar `0.0`; Wasserstein `0.0` | Correctness gate | PASS |
| Graph, Spectral, Simplex, Hungarian, SCC, Betti-1, Petri/TiK/H1 | `scipy.sparse`, `networkx.pagerank`, `brentq`/`SLSQP`, `svd`/`eigh`/`null_space`, `linear_sum_assignment`, `csgraph`, `ndimage.label` | PPR `1.03e-8`; Simplex `5.30e-14`; SVD `2.66e-7` / JSSA `4.89e-7`; Hungarian `0.0`; SCC/CC/Betti-1 exact; Nullspace `<= 1.83e-15` | Correctness gate | PASS |

---

## 4. Tier 2: External Sparse-Attention & KV-Cache Baselines (W2-B)

### 4.1 Strict Zero-Strawman Budget-Matching Rules

1. **Prefill Exact Causal Pair Parity**: Every prefill baseline matches `ultrametric.block_sparse_kernel.compute_causal_budget(counts, S, R_B)` per `(layer, head)`, accounting exactly for diagonal half-blocks and the truncated tail block length $L_{\mathrm{tail}} = S - (NB - 1) R_B$. Block-sparse baselines (`Quest`, `MoBA`, `MInference-Block`, `XAttention-TopK`, `StreamingLLM-Block`, `Window`, `Exact-Mass Oracle`) are evaluated with exact row-matched counts per query block; adaptive methods are constrained by total causal pairs `<= B_causal`.
2. **Decode Exact Active-KV Parity**: Every decode baseline counts **all** attended KV entries (`sink + local + observation_window + heavy_hitters + shielded_spans`) toward $K_{\mathrm{active}} \le K_{\mathrm{DarkSnail}}$. Neither `SnapKV` observation windows nor `StreamingLLM` sink tokens are ever excluded from budget accounting.
3. **GQA Sharing Disclosure**: On Gemma 4 (`H_q = 32, H_kv = 4`), KV-group-shared selection (aggregating across the 8 query heads per KV head, delivering physical KV-memory and HBM bandwidth reduction) is evaluated and labeled separately from per-Q-head selection.
4. **Metadata & Training Disclosure**: Every method is explicitly tagged by `(training_free vs self_distilled)`, `(prefill vs decode)`, `(granularity)`, `(gqa_sharing)`, and `(aux_metadata_bytes)` (e.g., `Quest` stores $2D$ min/max bounds per page, `MoBA` stores $1D$ centroids, and DarkSnail `v5` uses a `30.5 MB` learned sidecar).

### 4.2 Canonical External Baselines & Gemma-4 Architectural Pitfalls

Let $\beta$ denote the attention logit scale (`1.0` on Gemma 4 global layers; $1/\sqrt{d}$ on standard transformers) and $R_B = 128$ denote DarkSnail's default route block size:

| Baseline | Primary Citation | Regime & Granularity | Core Mathematical Rule & Gemma-4 Pitfall Guard |
| :--- | :--- | :--- | :--- |
| `StreamingLLM` | Xiao et al., ICLR 2024 (`arXiv:2309.17453`) | Training-free; static sink + window (token & block `R_B=128`) | Retains initial sink tokens `{0..s-1}` ($s = 4$, or sink block `0`) union recent window `{t-w+1..t}` under strict total budget $B = s + w$. |
| `H2O` | Zhang et al., NeurIPS 2023 (`arXiv:2306.14048`) | Training-free; decode cumulative heavy hitters | Accumulates causal attention mass $C_j(t) = \sum_{\tau = j}^{t} \alpha_{\tau, j}$; keeps recent window plus top `K_hh` keys within total budget. |
| `TOVA` | Oren et al., EMNLP 2024 (`arXiv:2401.06104`) | Training-free; decode memoryless token eviction | Scores solely by last-query attention $s_j = \alpha_{t, j}$ (no historical accumulation; strictly distinct from `H2O`). |
| `SnapKV` | Li et al., NeurIPS 2024 (`arXiv:2404.14469`) | Training-free; decode observation window | Fixes observation window `w = 32` (counted inside budget), sums causal attention to prefix keys, applies 1D `max_pool1d` and `avg_pool1d` (`k = 7, pad = 3`), keeps top `B - w` prefix + `w` observation tokens. |
| `Knorm` | Devoto et al., EMNLP 2024 (`arXiv:2406.11430`) | Training-free; query-free decode | Scores $s_j = -\Vert k_j \Vert_2$ (retains lowest-norm keys). Gemma-4 pitfall: `k_norm` RMSNorm flattens key spheres; Tier 2 reports both `post-k_norm` (cached KV) and `pre-k_norm` (via `k_raw_log_norm`, connecting to `VestigeKV` `arXiv:2609.03949`). |
| `ExpectedAttention` | Devoto et al., Oct 2025 (`arXiv:2510.00636`) | Training-free; decode Gaussian MGF | Fits future query Gaussian $(\bar\mu_q, \bar\Sigma_q)$ and closed-form MGF score. Three Gemma-4 guards: uses $\beta = 1.0$, rotates only the 128 p-RoPE channels (`I` on 384 NoPE channels), and documents scale-free `v_norm` / `W_o` weighting. |
| `Quest` | Tang et al., ICML 2024 (`arXiv:2406.10774`) | Training-free; query-aware page/block (`R_B=128` & `R_B=16`) | Channel-wise min/max envelope upper bound on $\max_{j \in P_b} q^\top k_j$; evaluated both at iso-grid `R_B=128` and canonical page `R_B=16`. |
| `MoBA` | Lu et al., Feb 2025 (`arXiv:2502.13189`; `arXiv:2511.11571`) | Block-granular mean-key centroid routing (`R_B=128`) | Routes via block centroid $\bar k_b = \lvert P_b \rvert^{-1} \sum_{j \in P_b} k_j$; directly provides an empirical test of DarkSnail's Lean 4 `mean_pool_needle_attenuation` (`1/R_B`) theorem. |
| `MInference 1.0` | Jiang et al., NeurIPS 2024 (`arXiv:2407.02490`) | Training-free; prefill block-sparse & vertical-slash | Block-mean-pooled prefill scoring (`MeanPool(Q) MeanPool(K)^T`) plus optional vertical-slash `top-k_v` / `top-k_s` pattern. |
| `XAttention` | Xu et al., ICML 2025 (`arXiv:2503.16428`) | Training-free; prefill antidiagonal proxy (`S_str=8`) | Strided antidiagonal proxy attention with logit scaling $\beta / S_{\mathrm{str}}$, summed per block for row-matched top $k$ selection. |
| `Exact-Mass Oracle` | Upper-bound reference (`darksnail/gemma4.py`) | Oracle; prefill/decode upper bound | Selects exact top $k$ causal blocks by true dense attention mass at matched causal budget. |

For completeness, the closed-form `ExpectedAttention` MGF score and `Quest` channel-envelope upper bound are written explicitly at Column 0:

```math
\hat z_j = \exp\left(\beta \, \bar\mu_q^\top k_j + \frac{1}{2} \beta^2 \, k_j^\top \bar\Sigma_q k_j\right), \quad \hat a_j = \frac{\hat z_j}{\sum_m \hat z_m}
```

```math
S_{\mathrm{Quest}}(q, b) = \sum_{c=1}^{D} \max(q_c m_{b,c}, \; q_c M_{b,c}) \ge \max_{j \in P_b} q^\top k_j
```

**Trained / Adaptive Literature Context (Non-Drop-In / GPU Reference Tier)**: `SeerAttention` / `SeerAttention-R` (`arXiv:2410.13276`, `arXiv:2506.08889`, self-distilled `[Max, Min, Avg]` block gate — closest trained-gate peer to DarkSnail's sidecar), `NSA` (DeepSeek, `arXiv:2502.11089`, 3-branch end-to-end trained GQA-shared block sparsity), `FlexPrefill` (`arXiv:2502.20766`), `DuoAttention` (`arXiv:2410.10819`), `PyramidKV` (`arXiv:2406.02069`), `Ada-KV` (`arXiv:2407.11550`), and `CriticalKV` (`arXiv:2502.03805`), alongside Gemma 3/4 architecture and long-context lifecycle studies (`arXiv:2503.19786`, `arXiv:2607.02770`, `arXiv:2611.23035`, `arXiv:2501.18795`, `arXiv:2609.03949`, `arXiv:2611.21917`, `arXiv:2605.06763`, `arXiv:2508.11661`, `SCBench` `arXiv:2412.10319`, `RULER` `arXiv:2404.06654`, `LongBench v2` `arXiv:2412.15204`, `arXiv:2510.00231`).

### 4.3 Verified Tier 2 Sparse-Attention & KV-Cache Baseline Summary

Verified from `results/sparse_attention_external_baselines.json` (`4` deterministic Gemma-4-31B global-layer geometry traces at `H_q = 32, H_kv = 4, D = 512, d_rope = 128, d_nope = 384, sm_scale = 1.0, k_eq_v = True`, `S` in `{1024, 2048}`, layers `[5, 29, 41, 59]`, `1–3` needles $\times$ `4` depths `r` in `{2, 3, 4, 5}`, `n = 16` paired runs, `259.306 s` total CPU wall time; `all_budget_parity_verified = True`, `all_sdpa_parity_passed = True`, prefill max diff vs stock SDPA `1.91e-6`, decode max diff `9.24e-7`, real committed `gemma4_31b_router_v5_dec2026.safetensors` verified against `SHA256SUMS.txt`).

#### Prefill Block-Sparse Comparison (`kv_grouped`, `n = 16`, Exact `59.54%` Mean Causal Budget)

| Method | Regime & Granularity | Output Cosine | Mass Recall | Needle Capture | Paired Delta Needle vs. DarkSnail [95% CI] | Wilcoxon p (W/L/T) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `darksnail_v5` | Self-distilled (`block_128`, KV-shared) | `0.8245` | `0.6990` | `92.98%` | Reference baseline | Reference |
| `exact_mass_oracle` | Oracle (`block_128`) | `0.8288` | `0.7009` | `91.78%` | `+0.0120 [-0.0161, +0.0412]` | `0.4618` (`4/2/10`) |
| `quest_page16` | Training-free (`page_16`, `8x` metadata) | `0.8797` | `0.7269` | `100.00%` | `-0.0702 [-0.1464, -0.0106]` | `0.0422` (`0/5/11`) |
| `xattention_topk` | Training-free (`block_128`, `S_str=8`) | `0.8299` | `0.7006` | `84.20%` | `+0.0878 [+0.0078, +0.1636]` | `0.0363` (`8/2/6`) |
| `quest_block128` | Training-free (`block_128`) | `0.8253` | `0.6990` | `82.53%` | `+0.1046 [+0.0533, +0.1604]` | `0.0049` (`10/0/6`) |
| `minference_block` | Training-free (`block_128`) | `0.8303` | `0.7007` | `73.89%` | `+0.1909 [+0.1029, +0.2823]` | `0.0047` (`10/2/4`) |
| `moba` | Training-free (`block_128`, mean-key) | `0.8505` | `0.7171` | `69.07%` | `+0.2391 [+0.1535, +0.3180]` | `0.0011` (`14/2/0`) |
| `window` | Training-free (`block_128`, local) | `0.8253` | `0.6983` | `53.44%` | `+0.3954 [+0.2519, +0.5345]` | `0.0010` (`14/0/2`) |
| `streaming_llm_block` | Training-free (`block_128`, sink+local) | `0.8241` | `0.6987` | `36.50%` | `+0.5648 [+0.4794, +0.6461]` | `0.0004` (`16/0/0`) |

#### Decode KV-Compression Comparison (`kv_grouped`, `n = 16`, Strict Active KV Parity `<= 49.18%`)

| Method | Active KV (%) | Output Cosine | Mass Recall | Needle Capture | Paired Delta Needle vs. DarkSnail [95% CI] | Wilcoxon p (W/L/T) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `darksnail_v5` | `49.18%` | `0.7214` | `0.5005` | `100.00%` | Reference baseline | Reference |
| `exact_oracle_decode` | `48.32%` | `0.9365` | `0.6518` | `100.00%` | `+0.0000 [0.0000, 0.0000]` | `1.0000` (`0/0/16`) |
| `knorm_pre_norm_decode` | `48.32%` | `0.9115` | `0.4956` | `100.00%` | `+0.0000 [0.0000, 0.0000]` | `1.0000` (`0/0/16`) |
| `snapkv_maxpool_decode` | `48.32%` | `0.8181` | `0.5426` | `100.00%` | `+0.0000 [0.0000, 0.0000]` | `1.0000` (`0/0/16`) |
| `snapkv_avgpool_decode` | `48.32%` | `0.8158` | `0.5456` | `100.00%` | `+0.0000 [0.0000, 0.0000]` | `1.0000` (`0/0/16`) |
| `quest_decode_p16` | `47.66%` | `0.8005` | `0.5426` | `100.00%` | `+0.0000 [0.0000, 0.0000]` | `1.0000` (`0/0/16`) |
| `quest_decode_p128` | `45.41%` | `0.6758` | `0.4619` | `83.65%` | `+0.1635 [+0.0836, +0.2424]` | `0.0075` (`9/0/7`) |
| `expected_attention_decode` | `48.32%` | `0.8354` | `0.5074` | `80.90%` | `+0.1910 [+0.0900, +0.3183]` | `0.0020` (`12/0/4`) |
| `tova_decode` | `48.32%` | `0.8339` | `0.5117` | `79.83%` | `+0.2017 [+0.1043, +0.3052]` | `0.0115` (`8/0/8`) |
| `knorm_post_norm_decode` | `48.32%` | `0.8444` | `0.4831` | `47.99%` | `+0.5201 [+0.4631, +0.5790]` | `0.0004` (`16/0/0`) |
| `streaming_llm_decode` | `48.32%` | `0.6879` | `0.4822` | `38.56%` | `+0.6144 [+0.5084, +0.7151]` | `0.0004` (`16/0/0`) |
| `h2o_decode` | `48.32%` | `0.6794` | `0.4711` | `28.23%` | `+0.7177 [+0.6321, +0.7988]` | `0.0004` (`16/0/0`) |

**Key Empirical Findings (Honest Tradeoff Disclosure)**:
- At iso-grid `block_128`, `darksnail_v5` leads every training-free prefill baseline on needle capture (`92.98%` vs. `xattention_topk` `84.20%`, `quest_block128` `82.53%`, `minference_block` `73.89%`, and `moba` `69.07%` — directly confirming the Lean 4 `1/R_B` mean-pool dilution theorem) and outperforms iso-grid `quest_decode_p128` during decode on both needle capture (`+16.35 pp`, `p = 0.0075`) and output cosine (`0.7214` vs. `0.6758`).
- Comparing `knorm_pre_norm_decode` (`100.00%`) against `knorm_post_norm_decode` (`47.99%`) directly quantifies Gemma 4's QK-Norm flattening effect (`-52.01 pp`, `p = 0.0004`).
- Finer-granularity `page_16` and token-level methods (`quest_page16`, `snapkv`, `expected_attention`) achieve higher full-vector output cosine at the cost of non-128-block gather schedules or `8x` per-page min/max metadata overhead.

---

## 5. Tier 3: External ARC-AGI-3 & ARC-AGI-1 Baselines and Published Anchors (W2-C)

### 5.1 Official ARC-AGI-3 RHAE Metric & Strict Zero-Leakage Protocol

Following Chollet et al. (`arXiv:2603.24621`) and the installed `arc-agi==0.9.9` scorecard engine (`arc_agi/scorecard.py`), for a game with $L$ levels, human upper-median baseline counts and agent actions $(h_k, a_k)$ spent on level $k$ (where every `env.step`, including `GameAction.RESET` with `full_reset=False`, increments `actions` by `1`), completed levels earn:

```math
s_k = \min\left(115.0, \; 100 \cdot \left(\frac{h_k}{a_k}\right)^2\right)
```

Uncompleted levels earn `s_k = 0`. The linearly level-weighted game score with weights $w_k = k$ is:

```math
S_{\mathrm{game}} = \min\left(\frac{\sum_{k=1}^{L} k s_k}{\sum_{k=1}^{L} k}, \; 100 \cdot \frac{\sum_{k : s_k > 0} k}{\sum_{k=1}^{L} k}\right)
```

and the overall scorecard RHAE is the unweighted mean of $S_{\mathrm{game}}$ across all played games. Notice `arc-agi 0.9.9` does not apply a 5x hard-cutoff zeroing rule, and calling `full_reset=True` starts a second run where `EnvironmentScoreList.score = max(runs)`; Tier 3 explicitly forbids multi-run `full_reset=True` retries, enforces identical `available_actions` / `ACTION7` handling and per-game `seed + idx` schedules across all agents, and bans any read of `metadata.json` or `env._game` inside any agent.

### 5.2 Six Zero-Leakage Domain-Agnostic CPU External ARC-AGI-3 Baselines

| Agent Identifier | Literature / SDK Provenance | Policy Summary (Zero DarkSnail Modules, Zero `env._game` Cloning) |
| :--- | :--- | :--- |
| `SDKRandomAgent` | `arcprize/ARC-AGI-3-Agents` (`random_agent.py`) | Uniform random legal action over `available_actions \ {0}`, uniform `(x, y)` in `[0, 63]^2` for `ACTION6`, `RESET` only on `NOT_PLAYED`/`GAME_OVER`. |
| `BlindCyclicProbeAgent` | Liew (`arXiv:2605.25931`) | Zero-observation deterministic action cycling plus stride-8 `64 x 64` lattice click sweep for `ACTION6`; establishes the trivial-reachability floor. |
| `FrontierBFSRawAgent` | Vanilla Graph BFS + `scipy.ndimage.label` | Raw `blake2b` frame hashing, directed transition graph, shortest-path BFS to nearest untried `(state, action)` over 4-connected foreground component centroids. |
| `RudakovGraphExploreAgent` | Rudakov, Shock & Cowley (`arXiv:2512.24156`, `arc-agi-3-just-explore`) | Faithful CPU port adding domain-agnostic HUD/monotonic-pixel masking, rare-color/compact visual salience prioritization, and shortest-path frontier routing. |
| `TabularUCBExplorationAgent` | Count-Based Intrinsic RL (Strehl & Littman / Bellemare) | Online tabular Q-learning with novelty bonus $r_{\mathrm{int}}(s') = 1 / \sqrt{N(s')}$, extrinsic level `+10` / `GAME_OVER` `-1`, and UCB selection over `scipy.ndimage.label` centroids. |
| `EmpiricalDynaUCTAgent` | Zero-Leakage Learned-Model UCT/MCTS | Runs UCT rollouts (`c = sqrt(2)`) strictly inside the agent's empirically observed transition graph with novelty leaf values; never clones `env._game`. |

### 5.3 Verified Tier 3 ARC-AGI-3 CPU Results (25 Offline Games)

Verified from `results/arc3_external_baselines_summary.json` (`arc-agi == 0.9.9`, `arcengine == 0.9.3` via `importlib.metadata.version`, `data/arc_agi_3_environments` 25 games / 183 levels / 17,135 human baseline actions, strict single-run scorecard parity `len(runs) == 1` and `card_actions == actions_taken`, `637.903 s` total CPU wall time). Dual-budget human-feasible evaluation (`max_actions = 2500`) covers all 6 games whose human baseline exceeds `1000` actions (`dc22`, `lf52`, `m0r0`, `re86`, `sk48`, `wa30`; `47` levels total):

| Agent | `25g x 1k` Levels (`/183`, `%`) | Games Won (`/25`) | Official `arc-agi 0.9.9` RHAE (%) | Dual `6g x 2.5k` Levels (`/47`, RHAE) | Paired Wilcoxon 2-sided p vs. `darksnail_r4_v4_cpu` (Lvls / RHAE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `darksnail_r4_v4_cpu` (pinned) | `69 / 183` (`37.70%`) | `5 / 25` | `22.7440%` | Reference (`1000`-action parity) | Reference target |
| `darksnail_v030_cpu` (pinned) | `67 / 183` (`36.61%`) | `5 / 25` | `22.5867%` | Reference (`1000`-action parity) | vs. best ext `tabular_ucb`: `1.61e-5` / `2.63e-4` |
| `rudakov_graph_explore` | `8 / 183` (`4.37%`) | `0 / 25` | `0.1206%` | `2 / 47` (`0.0008%`) | `1.67e-4` (`18W/0L/7T`) / `1.79e-5` (`24W/0L/1T`) |
| `tabular_ucb_exploration` | `4 / 183` (`2.19%`) | `0 / 25` | `0.2762%` | `0 / 47` (`0.0000%`) | `1.60e-5` (`23W/0L/2T`) / `2.63e-4` (`23W/2L/0T`) |
| `sdk_random` | `4 / 183` (`2.19%`) | `0 / 25` | `0.2622%` | `0 / 47` (`0.0000%`) | `2.81e-5` (`22W/0L/3T`) / `3.98e-4` (`22W/3L/0T`) |
| `empirical_dyna_uct` | `3 / 183` (`1.64%`) | `0 / 25` | `0.0011%` | `1 / 47` (`0.0010%`) | `1.95e-5` (`23W/0L/2T`) / `1.22e-5` (`25W/0L/0T`) |
| `frontier_bfs_raw` | `1 / 183` (`0.55%`) | `0 / 25` | `0.0039%` | `0 / 47` (`0.0000%`) | `1.24e-5` (`24W/0L/1T`) / `1.21e-5` (`25W/0L/0T`) |
| `blind_cyclic_probe` | `1 / 183` (`0.55%`) | `0 / 25` | `0.0004%` | `0 / 47` (`0.0000%`) | `1.24e-5` (`24W/0L/1T`) / `1.21e-5` (`25W/0L/0T`) |

### 5.4 Published External ARC-AGI-3 Literature Anchors (With Split & Compute Caveats)

| System / Paper | Citation / Source | Split & Harness | Reported Score | Compute-Parity Caveat |
| :--- | :--- | :--- | :--- | :--- |
| Human Baseline | Chollet et al. (`arXiv:2603.24621`) | 25 public / 55 semi-private | `100.0%` RHAE (calibration groups `~76%` preview) | Upper-median first-time human players |
| Launch Frontier LLMs (Mar–Apr 2026) | `arXiv:2603.24621`, `arcprize.org` | Standard zero-shot harness | `< 1%` (Gemini 3.1 Pro `0.37%–0.42%`, Claude Opus 4.6 `0.20%–0.51%`, GPT-5.4 High `0.26%`, Grok 4.20 `0.00%`) | Frontier API LLMs without bespoke world-model scaffolding |
| `arc-agi-3-just-explore` | Rudakov, Shock & Cowley (`arXiv:2512.24156`) | 6-game Preview Challenge (Dec 2025) | Median `30 / 52` levels (3rd place private LB) | Pre-March-2026 6-game preview split; ported directly into Tier 3 CPU suite above |
| AERA (Qwen2.5-0.5B) | Liew (`arXiv:2605.25931`) | 25 public / 55 private games | `21.16%` RHAE (`4 / 25` won) public; `30%` RHAE private; random/no-explore `0.00%` | Small 0.5B epistemic agent; notes public games reward strong probing/BFS |
| Executable World-Model Coding Agents | Rodionov (`arXiv:2605.05138`, `arXiv:2607.15439`) | 25 public games | `32.58%–58.12%` mean RHAE (up to `15 / 25` won) | Frontier coding LLM API synthesis (not compute-matched to zero-LLM CPU) |
| Late-2026 Frontier Leaderboard (Jul–Nov 2026) | `arcprize.org/leaderboard` | Semi-private + provider coding harnesses | `30.16%–100.0%` (Claude Opus 5 / Sonnet 5.5 / Fable 5.2, Gemini 3.8 / 4 Carbon, GPT-6 / 6.2) | High-budget provider coding agents; not compute-matched to offline CPU |

### 5.5 ARC-AGI-1 Standalone-vs-S2 Audit & Published External Anchors (`fchollet/ARC-AGI`, 400 Public Eval, `pass@2`)

`scripts/audit_arc1_external_anchors.py` separates standalone DarkSnail TTA solves from coupled `brain-ai` S2 fallback predictions in `results/submission_darksnail_v2.json` vs. `results/baselines/submission_s2_adapted.json` and `submission_s1_zero_shot.json`, evaluates 4 live CPU-only zero-pretraining baselines on the exact 400-task public eval split (`6.7336 s` total CPU wall time, `ground_truth_verified_locally = True`), and embeds pinned external ARC-1 anchors in `results/arc1_external_baselines_summary.json`:

| Baseline / System | Provenance | Regime & Compute | 400 Public Eval (`pass@2`) | Notes / Exact McNemar vs. DarkSnail |
| :--- | :--- | :--- | :--- | :--- |
| `darksnail_v2_standalone_no_s2` | `results/arc1_external_baselines_summary.json` | CPU zero-pretraining TTA (input-copy fallback, zero S2 coupling) | `5.75%` (`23 / 400`, Wilson 95% CI `[3.86%, 8.48%]`) | Gate modified `35 / 400` tasks; `0` overlap with `brain_ai_s2_baseline` |
| `brain_ai_s2_baseline` | `results/baselines/submission_s2_adapted.json` | Internal `brain-ai` S2 baseline | `3.75%` (`15 / 400` strict; `4.125%` / `16.5` frac) | Disjoint from standalone DarkSnail (`23 + 15 = 38` coupled) |
| `darksnail_v2_coupled_plus_s2` | `results/darksnail_arc_evaluation_summary.json` | CPU DarkSnail TTA + `brain-ai` S2 fallback | `9.50%` (`38 / 400` strict) | Compare vs. S1 zero-shot (`0 / 400` strict, `0.125%` frac) |
| `hodel_style_cpu_dsl` (live CPU) | `scripts/audit_arc1_external_anchors.py` | Pure-Python CPU enumerative DSL (`3.85 s`) | `3.25%` (`13 / 400` strict) | vs. standalone: `16W/6L`, `p = 0.0525`; vs. coupled: `25W/0L`, `p = 5.96e-8` |
| `input_copy` / `d4_color_map` / `bbox_crop_cc_d4` (live CPU) | `scripts/audit_arc1_external_anchors.py` | Pure-Python CPU geometric/color floors (`0.02–1.73 s`) | `0.00%` (`0 / 400` each) | vs. standalone: `23W/0L`, `p = 2.38e-7` |
| `michaelhodel/arc-dsl` | Hodel (`github.com/michaelhodel/arc-dsl`) | CPU pure-Python ~160 grid DSL primitives | Program search library | Eval solvers absent (train only); standard DSL primitive base |
| `ARGA` | Xu, Khalil & Sanner (`arXiv:2210.09880`, AAAI 2023) | CPU Python object-graph Tabu DSL search | Object-centric subset (`160` tasks) | Open-source CPU symbolic baseline |
| `Icecuber` | Wind (`github.com/top-quarks/ARC-solution`) | C++ CPU brute-force DSL search | `30.8%–40.0%` (`129/419` default; up to `160/400` re-evals) | 1st Kaggle 2020 (`20.6%` private 100) |
| `CompressARC` | Liao & Gu (`arXiv:2512.06104`) | Zero-pretraining MDL, 76K params, RTX 4070 (~20m/task) | `20.0%–21.3%` | Closest methodological peer to zero-pretraining DarkSnail TTA |
| `HRM` / `TRM` | Wang et al. (`arXiv:2506.21734`) / Jolicoeur-Martineau (`arXiv:2510.04871`) | GPU recursive architectures (27M / 7M params) | `~40.3%` (HRM) / `40%–45%` (TRM) | Supervised/augmented GPU baselines |
| `Akyurek TTT` / `BARC` | `arXiv:2411.07279` / Li et al., ICLR 2025 (`arXiv:2411.02272`) | GPU TTT / 400K synthetic induction+transduction | `~53%` (TTT) / `56.75%` (BARC ensemble) | Average human anchor `~60.2%` |

---

## 6. Tier 4: BCM2712 Hardware Cache Audit, Receipt Integrity & CI Gatekeeping (W2-D)

### 6.1 Verified BCM2712 Cortex-A76 Cache Simulation & Static Allocator Audit

`scripts/verify_bcm2712_cache.py` was corrected in two respects:

1. **Full 4096-Set L3 Reset**: Fixed `Bcm2712Hierarchy::reset` to zero all `0..4096` sets (16 ways each) rather than `0..2048`, eliminating stale L3 tag/LRU carryover across sequential arena runs.
2. **Live `SparseRouteArena` Footprint Synchronization**: Synced the `darksnail` target directly to `lib.sparse_route_arena_size()` (`796,096 B`, `align(64)`, verified equal to `ctypes.sizeof(CSparseRouteArena)`), replacing the stale `796,160 B` constant.

Regenerated verified receipt (`results/bcm2712_cache_receipts.json`, `50,000,000` simulated references, zero local path leaks):

| Metric | Verified Value (`results/bcm2712_cache_receipts.json`) | Gate Threshold / Invariant | Status |
| :--- | :--- | :--- | :--- |
| Arena Struct & Live Footprint | `SparseRouteArena`, `796,096 B` (`777.44 KB`), `align(64)` | Exact match with `sparse_route_arena_size()` & `< 1.0 MB` | PASS |
| Cache Lines Occupied (`64 B` lines) | `12,439` | `796096 / 64 = 12439` exact | PASS |
| Simulated L1d (`64 KB`, 4-way, 256 sets) | `42,839,100` hits / `7,160,900` misses (`85.68%` hit rate) | Modeled BCM2712 Cortex-A76 geometry | PASS |
| Simulated L2 (`512 KB`, 8-way, 1024 sets) | `5,794,695` hits / `1,366,205` misses (`80.92%` hit rate) | Modeled BCM2712 Cortex-A76 geometry | PASS |
| Simulated L3 (`4.0 MB`, 16-way, 4096 sets) | `1,353,766` hits / `12,439` misses (`99.09%` hit rate) | Exact `12,439` compulsory cold misses, `0` steady-state capacity misses | PASS |
| Simulated LLd Miss Rate | `0.02488%` (`50.53M refs/s`, `0.9895 s` wall time) | `< 0.100%` target | PASS |
| Static PE/ELF Allocator Audit | `0` dynamic heap allocators imported (`malloc`/`free`/`realloc`/`calloc`/`__rust_alloc`) | `ZERO_DYNAMIC_ALLOCATIONS_VERIFIED` | PASS |

### 6.2 Automated CI Gate Matrix (`.github/workflows/ci.yml` & `tests/test_receipt_integrity_and_ci.py`)

Every push and pull request runs the following continuous gates on `ubuntu-latest`:

1. **Dependencies**: Installs CPU PyTorch plus `pytest`, `numpy`, `scipy`, `networkx`, `safetensors`, and `pillow`.
2. **GFM & KaTeX Math Audit**: Runs `scripts/audit_gfm_math.py` across all 8 documentation/preprint markdown files including `docs/PINNED_EXTERNAL_BASELINES.md` (must pass with `0` violations across all 22 rules).
3. **Lean 4 & Block-Bridge Theorem Verification**: Runs the static zero-`sorry`/`admit` Lean 4 AST gate on `formalization/OcclusionTriad.lean` and `formalization/BlockBridge.lean`, followed by `scripts/verify_block_bridge_theorems.py`.
4. **Native Rust Build & Unit Tests**: Runs `cargo test` and `cargo build --release` in `rust/darksnail_sparse_rs`, producing the native C-ABI library for downstream `DARKSNAIL_REQUIRE_NATIVE=1` gates.
5. **Wave 2 `--no-write --smoke` Gates**: Executes `scripts/verify_bcm2712_cache.py --spoke darksnail --refs 50000000 --no-write`, `scripts/benchmark_external_oracles.py --no-write --smoke`, `scripts/benchmark_sparse_attention_baselines.py --no-write --smoke`, `scripts/benchmark_block_sparse_gemma4.py --verify-parity --no-write --smoke`, and (when offline envs + Python $\ge 3.12$ SDK are present) `scripts/evaluate_arc3_external_baselines.py --no-write --smoke`.
6. **Receipt Integrity & Full Pytest Suite (`DARKSNAIL_REQUIRE_NATIVE=1`)**: Runs `pytest -v tests/test_receipt_integrity_and_ci.py`, full `pytest -v`, and `scripts/stress_adversarial.py`, enforcing zero path leaks across all `results/*.json` & `results/baselines/*.json`, unified Wave 2 receipt schemas, `SHA256SUMS.txt` sidecar verification, live `796,096 B` arena cross-checks, `importlib.metadata` ARC package pinning, and absence of synthetic speedup formulas.

### 6.3 Reproducibility Commands

```bash
# 1. Build native Rust SIMD arena (Linux/macOS/Windows)
cargo test --manifest-path rust/darksnail_sparse_rs/Cargo.toml
cargo build --release --manifest-path rust/darksnail_sparse_rs/Cargo.toml

# 2. Verify Lean 4 / numerical block-bridge theorems & BCM2712 cache simulation
python scripts/verify_block_bridge_theorems.py
python scripts/verify_bcm2712_cache.py --spoke darksnail --refs 50000000 --no-write

# 3. Run Wave 2 external oracle & baseline smoke gates (zero disk mutation)
DARKSNAIL_REQUIRE_NATIVE=1 python scripts/benchmark_external_oracles.py --no-write --smoke
DARKSNAIL_REQUIRE_NATIVE=1 python scripts/benchmark_block_sparse_gemma4.py --verify-parity --no-write --smoke
python scripts/benchmark_sparse_attention_baselines.py --no-write --smoke
python scripts/evaluate_arc3_external_baselines.py --no-write --smoke
python scripts/audit_arc1_external_anchors.py --no-write --smoke

# 4. Run receipt-integrity, GFM math & full native-enforced pytest suite
python scripts/audit_gfm_math.py docs/PINNED_EXTERNAL_BASELINES.md
DARKSNAIL_REQUIRE_NATIVE=1 pytest -v tests/test_receipt_integrity_and_ci.py
DARKSNAIL_REQUIRE_NATIVE=1 pytest -v
```

---

## 7. Pinned External Reference Registry

### Sparse Attention, KV-Cache Compression & Gemma 3/4 Architecture
- Xiao et al. (ICLR 2024), *Efficient Streaming Language Models with Attention Sinks* (`StreamingLLM`), `arXiv:2309.17453`.
- Zhang et al. (NeurIPS 2023), *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, `arXiv:2306.14048`.
- Oren et al. (EMNLP 2024), *Transformers are Multi-State RNNs* (`TOVA`), `arXiv:2401.06104`.
- Li et al. (NeurIPS 2024), *SnapKV: LLM Knows What You are Looking for Before Generation*, `arXiv:2404.14469`.
- Devoto et al. (EMNLP 2024), *A Simple and Effective L2 Norm-Based Strategy for KV Cache Compression* (`Knorm`), `arXiv:2406.11430`.
- Tang et al. (ICML 2024), *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*, `arXiv:2406.10774`.
- Jiang et al. (NeurIPS 2024), *MInference 1.0: Accelerating Pre-filling for Long-Context LLMs via Dynamic Sparse Attention*, `arXiv:2407.02490`.
- Devoto, Jeblick & Jegou / NVIDIA (Oct 2025), *Expected Attention* & `kvpress==0.5.5`, `arXiv:2510.00636`, `https://github.com/NVIDIA/kvpress`.
- Lu et al. / Moonshot (Feb & Nov 2025), *MoBA: Mixture of Block Attention for Long-Context LLMs*, `arXiv:2502.13189`, `arXiv:2511.11571`.
- Xu et al. / MIT Han Lab (ICML 2025), *XAttention: Block Sparse Attention with Antidiagonal Scoring*, `arXiv:2503.16428`.
- Gao et al. (2024–2025), *SeerAttention* & *SeerAttention-R*, `arXiv:2410.13276`, `arXiv:2506.08889`.
- DeepSeek-AI (Feb 2025), *Native Sparse Attention* (`NSA`), `arXiv:2502.11089`.
- Lai et al. (ICLR 2025 Oral), *FlexPrefill*, `arXiv:2502.20766`; Xiao et al., *DuoAttention*, `arXiv:2410.10819`; Cai et al., *PyramidKV*, `arXiv:2406.02069`; Feng et al., *Ada-KV*, `arXiv:2407.11550`; *CriticalKV*, `arXiv:2502.03805`.
- Gemma 3 (`arXiv:2503.19786`), Gemma 4 (`arXiv:2607.02770`), *Storing the Gemma 4 K=V Cache Once* (`arXiv:2611.23035`), *RNoPE* (`arXiv:2501.18795`), *VestigeKV* (`arXiv:2609.03949`), *16-pt IG Blind-Head Diagnostic* (`arXiv:2611.21917`), *Louver* (`arXiv:2605.06763`), *SamKV* (`arXiv:2508.11661`).
- Long-Context Lifecycle & Compression Evaluation: *RULER* (`arXiv:2404.06654`), *SCBench* (`arXiv:2412.10319`), *LongBench v2* (`arXiv:2412.15204`), *Pitfalls of KV Cache Compression* (`arXiv:2510.00231`).

### ARC-AGI-3 & ARC-AGI-1 Benchmarks and External Baselines
- Chollet et al. / ARC Prize Foundation (Mar/Apr 2026), *ARC-AGI-3: A New Challenge for Frontier Agentic Intelligence*, `arXiv:2603.24621`, `https://github.com/arcprize/ARC-AGI-3-Agents`, `https://github.com/arcprize/ARCEngine`.
- Rudakov, Shock & Cowley (Dec 2025), *Graph-Based Exploration for ARC-AGI-3 Interactive Reasoning Tasks*, `arXiv:2512.24156`, `https://github.com/dolphin-in-a-coma/arc-agi-3-just-explore`.
- Liew (May 2026), *Explore Before You Solve: The Speed-Depth Trade-off in Epistemic Agents for ARC-AGI-3*, `arXiv:2605.25931`.
- Rodionov (May–Aug 2026), *Executable World Models for ARC-AGI-3*, `arXiv:2605.05138`, `arXiv:2607.15439`, `https://github.com/astroseger/arc-3-agents-baseline1`; Wu, Passenger & Song (Oct 2026), `arXiv:2610.11450`.
- ARC-AGI-1 External Baselines: `fchollet/ARC-AGI`, Wind (`top-quarks/ARC-solution`, Icecuber), Hodel (`michaelhodel/arc-dsl`), Xu et al. (*ARGA*, AAAI 2023, `arXiv:2210.09880`), Liao & Gu (*CompressARC*, `arXiv:2512.06104`), Wang et al. (*HRM*, `arXiv:2506.21734`), Jolicoeur-Martineau (*TRM*, `arXiv:2510.04871`), Akyurek et al. (*TTT*, `arXiv:2411.07279`), Li et al. (*BARC*, ICLR 2025, `arXiv:2411.02272`).
