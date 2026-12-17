/**
 * @file darksnail_sparse.h
 * @brief C99/C++11 ABI Header for darksnail_sparse_rs (#![no_std] Rust Block-Sparse Router).
 *
 * Exposes the 64-byte-aligned static `SparseRouteArena` (796,096 B < 1.0 MB, zero heap
 * allocation) and all exported C-ABI symbols:
 *   - `sparse_route_arena_size`, `sparse_route_arena_align`, `sparse_route_arena_init`
 *   - `apply_morse_mad_gate_f32`
 *   - `compute_knope_beltrami_salience_f32`
 *   - `apply_darksnail_block_bridge_i32`
 *   - `apply_darksnail_block_bridge_arena_i32`
 *   - `benchmark_block_bridge_inplace`
 *
 * SPDX-License-Identifier: CC0-1.0
 */

#ifndef DARKSNAIL_SPARSE_H
#define DARKSNAIL_SPARSE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 64-byte cache-line alignment macros for C11, C++11, MSVC, GCC, and Clang */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define DARKSNAIL_SPARSE_ALIGN64 alignas(64)
  #define DARKSNAIL_SPARSE_STRUCT_ALIGN64 alignas(64)
  #define DARKSNAIL_SPARSE_MEMBER_ALIGN64
#elif defined(_MSC_VER)
  #define DARKSNAIL_SPARSE_ALIGN64 __declspec(align(64))
  #define DARKSNAIL_SPARSE_STRUCT_ALIGN64 __declspec(align(64))
  #define DARKSNAIL_SPARSE_MEMBER_ALIGN64
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define DARKSNAIL_SPARSE_ALIGN64 _Alignas(64)
  #if defined(__GNUC__) || defined(__clang__)
    #define DARKSNAIL_SPARSE_STRUCT_ALIGN64 __attribute__((aligned(64)))
    #define DARKSNAIL_SPARSE_MEMBER_ALIGN64
  #else
    #define DARKSNAIL_SPARSE_STRUCT_ALIGN64
    #define DARKSNAIL_SPARSE_MEMBER_ALIGN64 _Alignas(64)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define DARKSNAIL_SPARSE_ALIGN64 __attribute__((aligned(64)))
  #define DARKSNAIL_SPARSE_STRUCT_ALIGN64 __attribute__((aligned(64)))
  #define DARKSNAIL_SPARSE_MEMBER_ALIGN64
#else
  #define DARKSNAIL_SPARSE_ALIGN64
  #define DARKSNAIL_SPARSE_STRUCT_ALIGN64
  #define DARKSNAIL_SPARSE_MEMBER_ALIGN64
#endif

/* Compile-time static assertion helper for C11, C++11, and C99 fallback */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define DARKSNAIL_SPARSE_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define DARKSNAIL_SPARSE_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
  #define DARKSNAIL_SPARSE_SA_JOIN2(a, b) a##b
  #define DARKSNAIL_SPARSE_SA_JOIN(a, b) DARKSNAIL_SPARSE_SA_JOIN2(a, b)
  #define DARKSNAIL_SPARSE_STATIC_ASSERT(cond, msg) \
      typedef char DARKSNAIL_SPARSE_SA_JOIN(darksnail_sparse_sa_line_, __LINE__)[(cond) ? 1 : -1]
#endif

/* Static Geometry & Capacity Constants (matching rust/darksnail_sparse_rs/src/lib.rs) */
#define DARKSNAIL_SPARSE_MAX_B 1
#define DARKSNAIL_SPARSE_MAX_H 8
#define DARKSNAIL_SPARSE_MAX_NB 128
#define DARKSNAIL_SPARSE_MAX_RB 128
#define DARKSNAIL_SPARSE_MAX_S (DARKSNAIL_SPARSE_MAX_NB * DARKSNAIL_SPARSE_MAX_RB) /* 16384 */
#define DARKSNAIL_SPARSE_MAX_COUNT 64
#define DARKSNAIL_SPARSE_MAD_SAMPLES 256
#define DARKSNAIL_SPARSE_KNOPE_DIM 384
#define DARKSNAIL_SPARSE_MAX_SHIELD_TOKENS 96
#define DARKSNAIL_SPARSE_SPAN_SHIELD_RADIUS 6
#define DARKSNAIL_SPARSE_ARENA_SIZE_BYTES 796096
#define DARKSNAIL_SPARSE_ARENA_ALIGN_BYTES 64

/* Return status codes */
#define DARKSNAIL_SPARSE_OK 0
#define DARKSNAIL_SPARSE_ERR_NULL_OR_ALIGN (-1)
#define DARKSNAIL_SPARSE_ERR_BOUNDS (-2)

/**
 * @brief Allocation-free 64-byte-aligned static routing arena (796,096 B).
 *
 * Packed row layouts for arena-backed block bridge execution:
 *   - `lists`: `(b * h * nb * max_count)` int32 elements
 *   - `counts`: `(b * h * nb)` int32 elements
 *   - `s_blk`: `(b * h * nb)` float32 per-block salience maxima (populated on bridge run)
 *   - `s_tok`: `(b * h * s)` float32 token salience scores
 *   - `shield_tokens` / `shield_count`: top-K span shield indices for head 0
 */
typedef struct DARKSNAIL_SPARSE_STRUCT_ALIGN64 SparseRouteArena {
    DARKSNAIL_SPARSE_MEMBER_ALIGN64
    int32_t lists[DARKSNAIL_SPARSE_MAX_B * DARKSNAIL_SPARSE_MAX_H * DARKSNAIL_SPARSE_MAX_NB * DARKSNAIL_SPARSE_MAX_COUNT];
    int32_t counts[DARKSNAIL_SPARSE_MAX_B * DARKSNAIL_SPARSE_MAX_H * DARKSNAIL_SPARSE_MAX_NB];
    int32_t max_count;
    int32_t b;
    int32_t h;
    int32_t nb;
    int32_t s;
    int32_t rb;
    float s_blk[DARKSNAIL_SPARSE_MAX_B * DARKSNAIL_SPARSE_MAX_H * DARKSNAIL_SPARSE_MAX_NB];
    float s_tok[DARKSNAIL_SPARSE_MAX_B * DARKSNAIL_SPARSE_MAX_H * DARKSNAIL_SPARSE_MAX_S];
    float mad_scratchpad[DARKSNAIL_SPARSE_MAD_SAMPLES];
    float mad_val;
    float mad_floor;
    int32_t shield_tokens[DARKSNAIL_SPARSE_MAX_SHIELD_TOKENS];
    int32_t shield_count;
    uint8_t _pad[28];
} SparseRouteArena;

DARKSNAIL_SPARSE_STATIC_ASSERT(
    sizeof(SparseRouteArena) == DARKSNAIL_SPARSE_ARENA_SIZE_BYTES,
    "SparseRouteArena C ABI size must equal 796096 bytes"
);

/* ============================================================================
 * Arena Lifecycle & Introspection
 * ============================================================================ */

/** Returns `sizeof(SparseRouteArena)` (796,096 bytes). */
size_t sparse_route_arena_size(void);

/** Returns `alignof(SparseRouteArena)` (64 bytes). */
size_t sparse_route_arena_align(void);

/**
 * Zero-initializes a caller-owned, 64-byte-aligned `SparseRouteArena` in place
 * without constructing a 796 KiB temporary on the call stack.
 *
 * @return 0 on success, -1 if `arena` is NULL or not 64-byte aligned.
 */
int32_t sparse_route_arena_init(SparseRouteArena *arena);

/* ============================================================================
 * Core Signal & Salience Kernels
 * ============================================================================ */

/**
 * 3-point Discrete Morse strict extremum gate + 256-sample strided stack MAD z-score.
 * Supports both out-of-place (`signal != out_gated`) and in-place (`signal == out_gated`).
 * Optional outputs (`out_mask`, `scratchpad`, `out_median`, `out_mad`) may be NULL.
 *
 * @return Computed MAD value (0.0 on invalid inputs).
 */
float apply_morse_mad_gate_f32(
    const float *signal,
    int32_t s,
    float mad_floor,
    float z_threshold,
    float *out_gated,
    uint8_t *out_mask,
    float *scratchpad,
    float *out_median,
    float *out_mad
);

/**
 * Computes Beltrami exterior wedge jump salience + query-tail resonance on the
 * unrotated `d_nope` (fast SIMD path at 384-D with runtime-checked AVX2 / NEON / scalar)
 * plus deterministic 256-sample strided stack MAD floor.
 *
 * @return Computed MAD value (0.0 on invalid inputs).
 */
float compute_knope_beltrami_salience_f32(
    const float *k_nope,
    int32_t s,
    int32_t d_nope,
    const float *q_tail,
    int32_t w_q,
    float lambda_qt,
    float *out_salience,
    float *scratchpad,
    float *out_mad
);

/* ============================================================================
 * Block Bridge & O(S log K) Span Shield Entry Points
 * ============================================================================ */

/**
 * Executes top-K kernel_size=13 span shield (O(S log K) min-heap, < 3 KiB stack),
 * exact `NB - 2` interior re-targeting, and `NB - 1` one-for-one donor-to-tail slot
 * transfer in place on caller-owned `lists` and `counts`.
 *
 * @param shield_tokens_out Optional `(b * h * shield_k)` buffer (may be NULL).
 * @return 0 on success, -1 on NULL required pointer, -2 on invalid/out-of-bounds dims.
 */
int32_t apply_darksnail_block_bridge_i32(
    int32_t *lists,
    int32_t *counts,
    int32_t max_count,
    int32_t b,
    int32_t h,
    int32_t nb,
    int32_t rb,
    int32_t s,
    int32_t local_blocks,
    int32_t bridge_k,
    const float *token_salience,
    int32_t *shield_tokens_out,
    int32_t shield_k
);

/**
 * Arena-backed block bridge operating directly on `arena->lists`, `arena->counts`,
 * `arena->s_tok`, populating `arena->s_blk`, `arena->shield_tokens`, and `arena->shield_count`
 * with zero heap allocation and < 3 KiB stack footprint.
 *
 * @param arena             Caller-owned 64-byte-aligned arena with geometry & inputs populated.
 * @param local_blocks      Local causal block window radius.
 * @param bridge_k          Target number of bridged interior blocks for final block `NB - 1`.
 * @param shield_tokens_out Optional `(b * h * shield_k)` buffer for all heads (may be NULL).
 * @param shield_k          Number of top span-shield tokens to select (0 disables shield when
 *                          `shield_tokens_out` is NULL).
 * @return 0 on success, -1 if `arena` is NULL/misaligned, -2 on out-of-bounds geometry.
 */
int32_t apply_darksnail_block_bridge_arena_i32(
    SparseRouteArena *arena,
    int32_t local_blocks,
    int32_t bridge_k,
    int32_t *shield_tokens_out,
    int32_t shield_k
);

/** Benchmark wrapper around `apply_darksnail_block_bridge_i32` with black-box barriers. */
int32_t benchmark_block_bridge_inplace(
    int32_t *lists,
    int32_t *counts,
    int32_t max_count,
    int32_t b,
    int32_t h,
    int32_t nb,
    int32_t rb,
    int32_t s,
    int32_t local_blocks,
    int32_t bridge_k,
    const float *token_salience
);

#ifdef __cplusplus
}
#endif

#endif /* DARKSNAIL_SPARSE_H */
