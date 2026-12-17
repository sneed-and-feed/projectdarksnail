// SPDX-License-Identifier: CC0-1.0
#![cfg_attr(not(any(feature = "std", test)), no_std)]
#![allow(dead_code)]

#[cfg(all(not(feature = "std"), not(test)))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[cfg(all(not(feature = "std"), not(test), not(windows), not(target_arch = "wasm32")))]
#[no_mangle]
pub extern "C" fn rust_eh_personality() {}

#[cfg(any(feature = "std", test))]
extern crate std;

pub const MAX_B: usize = 1;
pub const MAX_H: usize = 8;
pub const MAX_NB: usize = 128;
pub const MAX_RB: usize = 128;
pub const MAX_S: usize = MAX_NB * MAX_RB; // 16384
pub const MAX_COUNT: usize = 64;
pub const MAD_SAMPLES: usize = 256;
pub const MAD_GAUSS_SCALE: f32 = 1.4826;
pub const KNOPE_DIM: usize = 384;
pub const MAX_SHIELD_TOKENS: usize = 96;
pub const SPAN_SHIELD_RADIUS: usize = 6;
pub const ARENA_SIZE_BYTES: usize = 796_096;
pub const ARENA_ALIGN_BYTES: usize = 64;

/// In-place zero-allocation Shell sort for small `#![no_std]` slices (e.g. 256-sample MAD).
#[inline(always)]
pub fn shell_sort_by<T, F>(slice: &mut [T], mut compare: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    let len = slice.len();
    let mut gap = len / 2;
    while gap > 0 {
        for i in gap..len {
            let mut j = i;
            while j >= gap && compare(&slice[j], &slice[j - gap]) == core::cmp::Ordering::Less {
                slice.swap(j, j - gap);
                j -= gap;
            }
        }
        gap /= 2;
    }
}

/// Strict total order for `(score, index)` top-K selection:
/// higher `score` wins (`f32::total_cmp`); ties break by smaller `index`.
#[inline(always)]
fn pair_is_better(a: (f32, i32), b: (f32, i32)) -> bool {
    match a.0.total_cmp(&b.0) {
        core::cmp::Ordering::Greater => true,
        core::cmp::Ordering::Less => false,
        core::cmp::Ordering::Equal => a.1 < b.1,
    }
}

#[inline(always)]
fn pair_is_worse(a: (f32, i32), b: (f32, i32)) -> bool {
    pair_is_better(b, a)
}

/// Sift up inside a min-heap whose root `heap[0]` is the worst element among the current top-K.
#[inline(always)]
fn topk_heap_sift_up(heap: &mut [(f32, i32)], mut idx: usize) {
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        if pair_is_worse(heap[idx], heap[parent]) {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

/// Sift down inside a min-heap whose root `heap[0]` is the worst element among the current top-K.
#[inline(always)]
fn topk_heap_sift_down(heap: &mut [(f32, i32)], mut idx: usize, len: usize) {
    loop {
        let left = (idx << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut worst = left;
        if right < len && pair_is_worse(heap[right], heap[left]) {
            worst = right;
        }
        if pair_is_worse(heap[worst], heap[idx]) {
            heap.swap(idx, worst);
            idx = worst;
        } else {
            break;
        }
    }
}

/// Push candidate `(score, idx)` into a bounded partial top-K min-heap (`heap.len() == k`).
#[inline(always)]
fn topk_heap_push(heap: &mut [(f32, i32)], heap_len: &mut usize, k: usize, cand: (f32, i32)) {
    if k == 0 {
        return;
    }
    if *heap_len < k {
        let pos = *heap_len;
        heap[pos] = cand;
        *heap_len = pos + 1;
        topk_heap_sift_up(heap, pos);
    } else if pair_is_better(cand, heap[0]) {
        heap[0] = cand;
        topk_heap_sift_down(heap, 0, k);
    }
}

/// Finalizes the top-K min-heap into best-first order in-place via O(K log K) heapsort.
#[inline(always)]
fn topk_heap_sort_descending(heap: &mut [(f32, i32)], len: usize) {
    let mut end = len;
    while end > 1 {
        end -= 1;
        heap.swap(0, end);
        topk_heap_sift_down(heap, 0, end);
    }
}

/// Fixed-capacity `O(1)`-memory monotonic deque for `kernel_size = 13` (radius 6) sliding-window max.
/// Stack footprint is 208 bytes (replaces the legacy 64 KiB `[f32; MAX_S]` stack buffer).
struct SlidingMax13 {
    vals: [f32; 16],
    idxs: [usize; 16],
    head: usize,
    tail: usize,
}

impl SlidingMax13 {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            vals: [0.0; 16],
            idxs: [0; 16],
            head: 0,
            tail: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, idx: usize, val: f32) {
        while self.tail > self.head {
            let back = self.vals[(self.tail - 1) & 15];
            if val >= back {
                self.tail -= 1;
            } else {
                break;
            }
        }
        let slot = self.tail & 15;
        self.vals[slot] = val;
        self.idxs[slot] = idx;
        self.tail += 1;
    }

    #[inline(always)]
    fn evict_before(&mut self, min_idx: usize) {
        while self.tail > self.head && self.idxs[self.head & 15] < min_idx {
            self.head += 1;
        }
    }

    #[inline(always)]
    fn current_max(&self) -> f32 {
        self.vals[self.head & 15]
    }
}

/// Allocation-free static routing arena with < 1.0 MB footprint (`796,096 B`) and 64-byte alignment.
#[repr(C, align(64))]
pub struct SparseRouteArena {
    pub lists: [i32; MAX_B * MAX_H * MAX_NB * MAX_COUNT],
    pub counts: [i32; MAX_B * MAX_H * MAX_NB],
    pub max_count: i32,
    pub b: i32,
    pub h: i32,
    pub nb: i32,
    pub s: i32,
    pub rb: i32,
    pub s_blk: [f32; MAX_B * MAX_H * MAX_NB],
    pub s_tok: [f32; MAX_B * MAX_H * MAX_S],
    pub mad_scratchpad: [f32; MAD_SAMPLES],
    pub mad_val: f32,
    pub mad_floor: f32,
    pub shield_tokens: [i32; MAX_SHIELD_TOKENS],
    pub shield_count: i32,
    pub _pad: [u8; 28],
}

// Static ABI invariants locked to BCM2712 cache receipts and darksnail_sparse.h
const _: () = assert!(core::mem::size_of::<SparseRouteArena>() == ARENA_SIZE_BYTES);
const _: () = assert!(core::mem::align_of::<SparseRouteArena>() == ARENA_ALIGN_BYTES);

impl SparseRouteArena {
    pub const fn new() -> Self {
        Self {
            lists: [0; MAX_B * MAX_H * MAX_NB * MAX_COUNT],
            counts: [0; MAX_B * MAX_H * MAX_NB],
            max_count: 0,
            b: 1,
            h: 1,
            nb: 0,
            s: 0,
            rb: MAX_RB as i32,
            s_blk: [0.0; MAX_B * MAX_H * MAX_NB],
            s_tok: [0.0; MAX_B * MAX_H * MAX_S],
            mad_scratchpad: [0.0; MAD_SAMPLES],
            mad_val: 0.0,
            mad_floor: 1e-6,
            shield_tokens: [0; MAX_SHIELD_TOKENS],
            shield_count: 0,
            _pad: [0; 28],
        }
    }

    /// Zero-initializes a caller-owned `SparseRouteArena` in-place without constructing a 796 KiB
    /// temporary on the call stack.
    ///
    /// # Safety
    /// `ptr` must be non-null, 64-byte aligned, and writable for `size_of::<SparseRouteArena>()` bytes.
    pub unsafe fn init_in_place(ptr: *mut Self) {
        core::ptr::write_bytes(ptr, 0, 1);
        (*ptr).b = 1;
        (*ptr).h = 1;
        (*ptr).rb = MAX_RB as i32;
        (*ptr).mad_floor = 1e-6;
    }

    /// Runs the 3-point Discrete Morse strict extremum gate `(v_t - v_{t-1})(v_t - v_{t+1}) > 0`
    /// with active MAD floor z-scoring in-place on `self.s_tok` for `head_idx`, populating
    /// `self.mad_scratchpad`, `self.mad_val`, and `self.mad_floor`.
    pub fn apply_morse_mad_gate(
        &mut self,
        head_idx: usize,
        s: usize,
        mad_floor: f32,
        z_threshold: f32,
    ) -> (f32, f32) {
        if head_idx >= MAX_H || s == 0 || s > MAX_S {
            return (0.0, 0.0);
        }
        let start = head_idx * MAX_S;
        let slice = &mut self.s_tok[start..(start + s)];
        let (median, mad) = compute_strided_stack_mad_256(slice, &mut self.mad_scratchpad);
        let floor_eff = if mad_floor > 0.0 && mad_floor.is_finite() {
            mad_floor
        } else {
            1e-6_f32
        };
        let sigma_mad = MAD_GAUSS_SCALE * mad;
        let denom = if sigma_mad > floor_eff { sigma_mad } else { floor_eff };
        self.mad_val = mad;
        self.mad_floor = denom;
        morse_mad_gate_inplace_slice(slice, median, denom, z_threshold);
        (median, mad)
    }
}

impl Default for SparseRouteArena {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Runtime x86_64 AVX2 Capability Detection (#![no_std], Atomic-Cached)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx2_runtime() -> bool {
    #[cfg(miri)]
    {
        false
    }
    #[cfg(all(not(miri), target_feature = "avx2"))]
    {
        true
    }
    #[cfg(all(not(miri), not(target_feature = "avx2")))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // 0 = unprobed, 1 = unavailable, 2 = AVX2 + OS YMM state available
        static AVX2_CACHE: AtomicU8 = AtomicU8::new(0);
        let state = AVX2_CACHE.load(Ordering::Relaxed);
        if state != 0 {
            return state == 2;
        }
        // SAFETY: CPUID + XGETBV probe verifies leaf >= 7 and OSXSAVE before reading XCR0.
        let supported = unsafe { probe_avx2_cpuid() };
        AVX2_CACHE.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
        supported
    }
}

#[cfg(all(target_arch = "x86_64", not(miri), not(target_feature = "avx2")))]
#[target_feature(enable = "xsave")]
unsafe fn read_xcr0() -> u64 {
    core::arch::x86_64::_xgetbv(0)
}

#[cfg(all(target_arch = "x86_64", not(miri), not(target_feature = "avx2")))]
unsafe fn probe_avx2_cpuid() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let leaf0 = __cpuid(0);
    if leaf0.eax < 7 {
        return false;
    }
    let leaf1 = __cpuid(1);
    let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let has_avx = (leaf1.ecx & (1 << 28)) != 0;
    if !(has_osxsave && has_avx) {
        return false;
    }
    // Verify OS saves/restores both XMM (bit 1) and YMM (bit 2) registers across context switches.
    let xcr0 = read_xcr0();
    if (xcr0 & 0b110) != 0b110 {
        return false;
    }
    let leaf7 = __cpuid_count(7, 0);
    (leaf7.ebx & (1 << 5)) != 0
}

// ============================================================================
// #![no_std] Math & SIMD Primitives
// ============================================================================

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub fn fast_sqrt_scalar_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f32::from_bits(0x0080_0000) {
        (x * 16777216.0f32, 1.0f32 / 4096.0f32)
    } else {
        (x, 1.0f32)
    };
    let mut guess = f32::from_bits((x_norm.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        guess = 0.5f32 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_sqrt_scalar_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18014398509481984.0f64, 1.0f64 / 134217728.0f64)
    } else {
        (x, 1.0f64)
    };
    let mut guess = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        guess = 0.5f64 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fast_sqrt_scalar_f32(x)
    }
}

#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fast_sqrt_scalar_f64(x)
    }
}

#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (x_norm, sub_exp) = if x < f32::from_bits(0x0080_0000) {
        (x * 8388608.0f32, -23i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127 + sub_exp;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0 + y2 * (1.0 / 11.0))))));
    ((exp as f64) * core::f64::consts::LN_2 + ln_m) as f32
}

/// Scalar 384-D dot product matching the exact 12x4x8 AVX2 reduction tree (0-ULP parity).
///
/// # Safety
/// Pointers `a` and `b` must point to at least 384 valid, initialized `f32` values.
#[inline]
pub unsafe fn dot_product_384_scalar(a: *const f32, b: *const f32) -> f32 {
    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];
    let mut acc2 = [0.0f32; 8];
    let mut acc3 = [0.0f32; 8];

    for i in 0..12 {
        let offset = i * 32;
        for lane in 0..8 {
            acc0[lane] += *a.add(offset + lane) * *b.add(offset + lane);
            acc1[lane] += *a.add(offset + 8 + lane) * *b.add(offset + 8 + lane);
            acc2[lane] += *a.add(offset + 16 + lane) * *b.add(offset + 16 + lane);
            acc3[lane] += *a.add(offset + 24 + lane) * *b.add(offset + 24 + lane);
        }
    }

    let mut total = [0.0f32; 8];
    for lane in 0..8 {
        total[lane] = (acc0[lane] + acc1[lane]) + (acc2[lane] + acc3[lane]);
    }
    let s0 = total[0] + total[4];
    let s1 = total[1] + total[5];
    let s2 = total[2] + total[6];
    let s3 = total[3] + total[7];
    (s0 + s1) + (s2 + s3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_product_384_avx2(a: *const f32, b: *const f32) -> f32 {
    use core::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    // 384 elements = 12 blocks of 32 (4 x 8 floats)
    for i in 0..12 {
        let offset = i * 32;
        let va0 = _mm256_loadu_ps(a.add(offset));
        let vb0 = _mm256_loadu_ps(b.add(offset));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va0, vb0));

        let va1 = _mm256_loadu_ps(a.add(offset + 8));
        let vb1 = _mm256_loadu_ps(b.add(offset + 8));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(va1, vb1));

        let va2 = _mm256_loadu_ps(a.add(offset + 16));
        let vb2 = _mm256_loadu_ps(b.add(offset + 16));
        acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(va2, vb2));

        let va3 = _mm256_loadu_ps(a.add(offset + 24));
        let vb3 = _mm256_loadu_ps(b.add(offset + 24));
        acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(va3, vb3));
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let total = _mm256_add_ps(sum01, sum23);

    let hi128 = _mm256_extractf128_ps(total, 1);
    let lo128 = _mm256_castps256_ps128(total);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sum64 = _mm_add_ps(sum128, shuf);
    let hi64 = _mm_movehl_ps(sum64, sum64);
    let res = _mm_add_ss(sum64, hi64);
    _mm_cvtss_f32(res)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn dot_product_384_neon(a: *const f32, b: *const f32) -> f32 {
    use core::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);

    for i in 0..24 {
        let offset = i * 16;
        let va0 = vld1q_f32(a.add(offset));
        let vb0 = vld1q_f32(b.add(offset));
        acc0 = vaddq_f32(acc0, vmulq_f32(va0, vb0));

        let va1 = vld1q_f32(a.add(offset + 4));
        let vb1 = vld1q_f32(b.add(offset + 4));
        acc1 = vaddq_f32(acc1, vmulq_f32(va1, vb1));

        let va2 = vld1q_f32(a.add(offset + 8));
        let vb2 = vld1q_f32(b.add(offset + 8));
        acc2 = vaddq_f32(acc2, vmulq_f32(va2, vb2));

        let va3 = vld1q_f32(a.add(offset + 12));
        let vb3 = vld1q_f32(b.add(offset + 12));
        acc3 = vaddq_f32(acc3, vmulq_f32(va3, vb3));
    }

    let sum01 = vaddq_f32(acc0, acc1);
    let sum23 = vaddq_f32(acc2, acc3);
    let total = vaddq_f32(sum01, sum23);
    vaddvq_f32(total)
}

/// Compute inner product between two 384-D vectors using runtime-checked AVX2 on x86_64,
/// NEON on AArch64, or tree-matched scalar fallback.
///
/// # Safety
/// Pointers `a` and `b` must point to at least 384 valid, initialized `f32` values.
#[inline(always)]
pub unsafe fn dot_product_384(a: *const f32, b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_runtime() {
            return dot_product_384_avx2(a, b);
        }
        dot_product_384_scalar(a, b)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        dot_product_384_neon(a, b)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        dot_product_384_scalar(a, b)
    }
}

/// Compute squared L2 norm of a 384-D vector.
///
/// # Safety
/// Pointer `a` must point to at least 384 valid, initialized `f32` values.
#[inline(always)]
pub unsafe fn norm_squared_384(a: *const f32) -> f32 {
    dot_product_384(a, a)
}

/// Deterministic 256-sample strided stack MAD calculation.
/// Given a raw salience array of length `s`, extracts 256 samples with stride = max(1, s / 256),
/// sorts them on the stack / scratchpad, computes median and MAD.
pub fn compute_strided_stack_mad_256(
    salience: &[f32],
    scratchpad: &mut [f32; MAD_SAMPLES],
) -> (f32, f32) {
    let s = salience.len();
    if s == 0 {
        return (0.0, 0.0);
    }
    let stride = if s >= MAD_SAMPLES { s / MAD_SAMPLES } else { 1 };
    for (i, item) in scratchpad.iter_mut().enumerate() {
        let idx = if s >= MAD_SAMPLES { i * stride } else { i % s };
        *item = salience[idx];
    }

    // Sort 256 samples in-place using shell_sort_by and total_cmp
    shell_sort_by(scratchpad, |a, b| a.total_cmp(b));
    let median = scratchpad[MAD_SAMPLES / 2];

    let mut dev = [0.0f32; MAD_SAMPLES];
    for (i, item) in dev.iter_mut().enumerate() {
        let diff = scratchpad[i] - median;
        *item = if diff < 0.0 { -diff } else { diff };
    }
    shell_sort_by(&mut dev, |a, b| a.total_cmp(b));
    let mad = dev[MAD_SAMPLES / 2];

    (median, mad)
}

/// Zero-allocation in-place 3-point Discrete Morse strict extremum gate with MAD z-score.
#[inline]
pub fn morse_mad_gate_inplace_slice(
    buf: &mut [f32],
    median: f32,
    denom: f32,
    z_threshold: f32,
) {
    let s = buf.len();
    if s == 0 {
        return;
    }
    if s < 3 {
        for item in buf.iter_mut() {
            *item = 0.0;
        }
        return;
    }
    let mut v_prev = buf[0];
    let mut v_curr = buf[1];
    buf[0] = 0.0;
    for t in 1..(s - 1) {
        let v_next = buf[t + 1];
        let d_minus = v_curr - v_prev;
        let d_plus = v_curr - v_next;
        let morse_prod = d_minus * d_plus;
        let z = (v_curr - median) / denom;
        if morse_prod > 0.0 && d_minus > 0.0 && z > z_threshold {
            buf[t] = z;
        } else {
            buf[t] = 0.0;
        }
        v_prev = v_curr;
        v_curr = v_next;
    }
    buf[s - 1] = 0.0;
}

/// C-ABI 3-point Discrete Morse strict extremum gate + 256-sample strided stack MAD z-score.
///
/// # Safety
/// `signal` and `out_gated` must point to valid buffers of at least `s` floats.
/// Optional pointers (`out_mask`, `scratchpad`, `out_median`, `out_mad`) may be null.
#[no_mangle]
pub unsafe extern "C" fn apply_morse_mad_gate_f32(
    signal: *const f32,
    s: i32,
    mad_floor: f32,
    z_threshold: f32,
    out_gated: *mut f32,
    out_mask: *mut u8,
    scratchpad: *mut f32,
    out_median: *mut f32,
    out_mad: *mut f32,
) -> f32 {
    if s <= 0 || signal.is_null() || out_gated.is_null() {
        return 0.0;
    }
    let s_usize = s as usize;

    let mut stack_scratch = [0.0f32; MAD_SAMPLES];
    let sig_slice = core::slice::from_raw_parts(signal, s_usize);
    let (median, mad) = compute_strided_stack_mad_256(sig_slice, &mut stack_scratch);

    if !scratchpad.is_null() {
        core::ptr::copy_nonoverlapping(stack_scratch.as_ptr(), scratchpad, MAD_SAMPLES);
    }
    if !out_median.is_null() {
        *out_median = median;
    }
    if !out_mad.is_null() {
        *out_mad = mad;
    }

    let floor_eff = if mad_floor > 0.0 && mad_floor.is_finite() {
        mad_floor
    } else {
        1e-6_f32
    };
    let sigma_mad = MAD_GAUSS_SCALE * mad;
    let denom = if sigma_mad > floor_eff { sigma_mad } else { floor_eff };

    if s_usize < 3 {
        for t in 0..s_usize {
            *out_gated.add(t) = 0.0;
            if !out_mask.is_null() {
                *out_mask.add(t) = 0;
            }
        }
        return mad;
    }

    let mut v_prev = *signal.add(0);
    let mut v_curr = *signal.add(1);
    *out_gated.add(0) = 0.0;
    if !out_mask.is_null() {
        *out_mask.add(0) = 0;
    }

    for t in 1..(s_usize - 1) {
        let v_next = *signal.add(t + 1);
        let d_minus = v_curr - v_prev;
        let d_plus = v_curr - v_next;
        let morse_prod = d_minus * d_plus;
        let z = (v_curr - median) / denom;
        if morse_prod > 0.0 && d_minus > 0.0 && z > z_threshold {
            *out_gated.add(t) = z;
            if !out_mask.is_null() {
                *out_mask.add(t) = 1;
            }
        } else {
            *out_gated.add(t) = 0.0;
            if !out_mask.is_null() {
                *out_mask.add(t) = 0;
            }
        }
        v_prev = v_curr;
        v_curr = v_next;
    }

    *out_gated.add(s_usize - 1) = 0.0;
    if !out_mask.is_null() {
        *out_mask.add(s_usize - 1) = 0;
    }

    mad
}

/// Computes Beltrami salience `||k_nope,t ^ k_nope,t-1||_2 + lambda_QT max_{q in Q_tail} <q_nope,q, k_nope,t>`
/// on 384-D subspace and deterministic 256-sample strided stack MAD floor.
///
/// # Safety
/// Pointers `k_nope` and `out_salience` must point to valid buffers of size `s * d_nope` and `s` floats.
#[no_mangle]
pub unsafe extern "C" fn compute_knope_beltrami_salience_f32(
    k_nope: *const f32,
    s: i32,
    d_nope: i32,
    q_tail: *const f32,
    w_q: i32,
    lambda_qt: f32,
    out_salience: *mut f32,
    scratchpad: *mut f32,
    out_mad: *mut f32,
) -> f32 {
    if s <= 0 || d_nope <= 0 || k_nope.is_null() || out_salience.is_null() {
        return 0.0;
    }
    let s_usize = s as usize;
    let d = d_nope as usize;
    let w = if w_q > 0 && !q_tail.is_null() { w_q as usize } else { 0 };

    let mut prev_norm_sq = 0.0f32;

    for t in 0..s_usize {
        let kt_ptr = k_nope.add(t * d);
        let curr_norm_sq = if d == KNOPE_DIM {
            norm_squared_384(kt_ptr)
        } else {
            let mut sum = 0.0f32;
            for i in 0..d {
                let v = *kt_ptr.add(i);
                sum += v * v;
            }
            sum
        };

        // 1. Exterior wedge norm ||k_t ^ k_{t-1}||_2
        let wedge_norm = if t == 0 {
            0.0f32
        } else {
            let kprev_ptr = k_nope.add((t - 1) * d);
            let dot = if d == KNOPE_DIM {
                dot_product_384(kt_ptr, kprev_ptr)
            } else {
                let mut sum = 0.0f32;
                for i in 0..d {
                    sum += *kt_ptr.add(i) * *kprev_ptr.add(i);
                }
                sum
            };
            let p1 = curr_norm_sq * prev_norm_sq;
            let p2 = dot * dot;
            let diff = core::hint::black_box(p1) - core::hint::black_box(p2);
            fast_sqrt_f32(diff)
        };
        prev_norm_sq = curr_norm_sq;

        // 2. Query tail resonance max_{q in Q_tail} <q_q, k_t>
        let mut tail_max = 0.0f32;
        if w > 0 {
            let mut first = true;
            for q in 0..w {
                let qq_ptr = q_tail.add(q * d);
                let dot = if d == KNOPE_DIM {
                    dot_product_384(qq_ptr, kt_ptr)
                } else {
                    let mut sum = 0.0f32;
                    for i in 0..d {
                        sum += *qq_ptr.add(i) * *kt_ptr.add(i);
                    }
                    sum
                };
                if first || dot > tail_max {
                    tail_max = dot;
                    first = false;
                }
            }
        }

        *out_salience.add(t) = wedge_norm + lambda_qt * tail_max;
    }

    // 3. 256-sample strided stack MAD floor
    let mut stack_scratch = [0.0f32; MAD_SAMPLES];
    let sal_slice = core::slice::from_raw_parts(out_salience, s_usize);
    let (_median, mad) = compute_strided_stack_mad_256(sal_slice, &mut stack_scratch);

    if !scratchpad.is_null() {
        core::ptr::copy_nonoverlapping(stack_scratch.as_ptr(), scratchpad, MAD_SAMPLES);
    }
    if !out_mad.is_null() {
        *out_mad = mad;
    }

    mad
}

// ============================================================================
// Stack-Safe O(S log K) Span Shield & Block Bridge Core
// ============================================================================

/// Selects the top-`sh_k` token indices in `1..masked_limit` ranked by `kernel_size=13`
/// (radius=6) sliding-window max of `row_sal[0..s_cnt]`, using O(1) sliding-window deque
/// (208 B) and a bounded 96-slot partial top-K binary min-heap (768 B) — eliminating the
/// legacy 192 KiB (`span_shield` + `token_pairs`) stack spill and $O(S^2)$ Shell-sort.
///
/// Writes `sh_k` elements (padding tail with `-1`) to `out_ptr` when non-null, and/or
/// writes up to `MAX_SHIELD_TOKENS` indices into `arena_shield` when provided.
unsafe fn select_span_shield_topk(
    row_sal: *const f32,
    s_cnt: usize,
    loc_blk: usize,
    rb_cnt: usize,
    sh_k: usize,
    out_ptr: *mut i32,
    mut arena_shield: Option<(&mut [i32; MAX_SHIELD_TOKENS], &mut i32)>,
) {
    if sh_k == 0 {
        if let Some((buf, cnt)) = arena_shield {
            *cnt = 0;
            for x in buf.iter_mut() {
                *x = -1;
            }
        }
        return;
    }

    let local_window = loc_blk.saturating_mul(rb_cnt);
    let masked_limit = if local_window > 0 && s_cnt > local_window {
        let lim = s_cnt - local_window;
        if lim > 1 { lim } else { 1 }
    } else {
        s_cnt
    };

    let avail = masked_limit.saturating_sub(1);
    let actual_k = sh_k.min(avail);

    if actual_k == 0 {
        if !out_ptr.is_null() {
            for k in 0..sh_k {
                *out_ptr.add(k) = -1;
            }
        }
        if let Some((buf, cnt)) = arena_shield {
            *cnt = 0;
            for x in buf.iter_mut() {
                *x = -1;
            }
        }
        return;
    }

    // Bounded 768 B min-heap handles standard sh_k <= MAX_SHIELD_TOKENS (96) in 1 single pass
    // and arbitrarily larger sh_k in exact 96-element chunks without any stack spill.
    let mut heap = [(0.0f32, 0i32); MAX_SHIELD_TOKENS];
    let mut written = 0usize;
    let mut has_cutoff = false;
    let mut cutoff = (0.0f32, 0i32);

    while written < actual_k {
        let chunk_k = (actual_k - written).min(MAX_SHIELD_TOKENS);
        let mut heap_len = 0usize;
        let mut deque = SlidingMax13::new();
        let mut pushed_right = 0usize;

        for t in 1..masked_limit {
            let left = t.saturating_sub(SPAN_SHIELD_RADIUS);
            let right_excl = (t + SPAN_SHIELD_RADIUS + 1).min(s_cnt);
            while pushed_right < right_excl {
                let val = *row_sal.add(pushed_right);
                // Guard NaN so finite entries stay monotonic; finite inputs never hit this branch.
                let clean_val = if val.is_nan() { f32::NEG_INFINITY } else { val };
                deque.push(pushed_right, clean_val);
                pushed_right += 1;
            }
            deque.evict_before(left);
            let cand = (deque.current_max(), t as i32);
            if has_cutoff && !pair_is_better(cutoff, cand) {
                continue;
            }
            topk_heap_push(&mut heap[..chunk_k], &mut heap_len, chunk_k, cand);
        }

        if heap_len == 0 {
            break;
        }
        topk_heap_sort_descending(&mut heap[..heap_len], heap_len);

        if !out_ptr.is_null() {
            for i in 0..heap_len {
                *out_ptr.add(written + i) = heap[i].1;
            }
        }
        if written == 0 {
            if let Some((ref mut buf, ref mut cnt)) = arena_shield {
                let copy_n = heap_len.min(MAX_SHIELD_TOKENS);
                for i in 0..copy_n {
                    buf[i] = heap[i].1;
                }
                for i in copy_n..MAX_SHIELD_TOKENS {
                    buf[i] = -1;
                }
                **cnt = copy_n as i32;
            }
        }

        cutoff = heap[heap_len - 1];
        has_cutoff = true;
        written += heap_len;
    }

    if !out_ptr.is_null() {
        for k in written..sh_k {
            *out_ptr.add(k) = -1;
        }
    }
}

/// Selects the top-`k` interior block indices in `1..int_end` by `blk_sal[blk]`,
/// returning them sorted in strictly ascending block order into `out_blocks[0..k]`.
#[inline]
fn select_top_interior_blocks(
    blk_sal: &[f32],
    int_end: usize,
    k: usize,
    out_blocks: &mut [i32; MAX_NB],
) -> usize {
    if k == 0 || int_end <= 1 {
        return 0;
    }
    let num_candidates = int_end - 1;
    let take_k = k.min(num_candidates).min(MAX_NB);
    let mut heap = [(0.0f32, 0i32); MAX_NB];
    let mut heap_len = 0usize;

    for blk_idx in 1..int_end {
        topk_heap_push(
            &mut heap[..take_k],
            &mut heap_len,
            take_k,
            (blk_sal[blk_idx], blk_idx as i32),
        );
    }

    for i in 0..heap_len {
        out_blocks[i] = heap[i].1;
    }
    // Sort selected `<= MAX_NB` block IDs ascending using simple insertion sort (fast for small k <= 64).
    for i in 1..heap_len {
        let key = out_blocks[i];
        let mut j = i;
        while j > 0 && out_blocks[j - 1] > key {
            out_blocks[j] = out_blocks[j - 1];
            j -= 1;
        }
        out_blocks[j] = key;
    }
    heap_len
}

/// Shared low-stack (< 3 KiB) block-bridge implementation backing both raw-pointer and arena C-ABI entry points.
#[allow(clippy::too_many_arguments)]
unsafe fn block_bridge_core(
    lists: *mut i32,
    counts: *mut i32,
    max_count: usize,
    b_cnt: usize,
    h_cnt: usize,
    nb_cnt: usize,
    rb_cnt: usize,
    s_cnt: usize,
    loc_blk: usize,
    b_k: usize,
    token_salience: *const f32,
    shield_tokens_out: *mut i32,
    sh_k: usize,
    compute_arena_shield: bool,
    mut arena_s_blk: Option<&mut [f32]>,
    mut arena_shield: Option<(&mut [i32; MAX_SHIELD_TOKENS], &mut i32)>,
) -> i32 {
    if nb_cnt <= loc_blk + 3 || max_count <= 2 {
        return 0;
    }

    let mut stack_blk_sal = [0.0f32; MAX_NB];
    let mut top_blocks = [0i32; MAX_NB];

    for b_i in 0..b_cnt {
        for h_i in 0..h_cnt {
            let head_linear = b_i * h_cnt + h_i;
            let row_offset_sal = head_linear * s_cnt;
            let row_sal = token_salience.add(row_offset_sal);

            // 1. O(S log K) span shield (kernel_size=13, radius=6) with bounded 768 B min-heap
            let want_head_shield =
                !shield_tokens_out.is_null() || (compute_arena_shield && head_linear == 0);
            if want_head_shield {
                let head_out_ptr = if !shield_tokens_out.is_null() {
                    shield_tokens_out.add(head_linear * sh_k)
                } else {
                    core::ptr::null_mut()
                };
                let head_arena_target = if head_linear == 0 {
                    arena_shield.as_deref_mut_pair()
                } else {
                    None
                };
                select_span_shield_topk(
                    row_sal,
                    s_cnt,
                    loc_blk,
                    rb_cnt,
                    sh_k,
                    head_out_ptr,
                    head_arena_target,
                );
            }

            // Aggregate token salience into block salience (uses arena.s_blk when available)
            let counts_row_offset = head_linear * nb_cnt;
            let blk_sal: &mut [f32] = match arena_s_blk.as_deref_mut() {
                Some(buf) if counts_row_offset + nb_cnt <= buf.len() => {
                    &mut buf[counts_row_offset..(counts_row_offset + nb_cnt)]
                }
                _ => &mut stack_blk_sal[..nb_cnt],
            };

            for (k, item) in blk_sal.iter_mut().take(nb_cnt).enumerate() {
                let t_start = k * rb_cnt;
                if t_start >= s_cnt {
                    *item = -1e30;
                    continue;
                }
                let t_end = (t_start + rb_cnt).min(s_cnt);
                let mut mx = *row_sal.add(t_start);
                for t in (t_start + 1)..t_end {
                    let v = *row_sal.add(t);
                    if v > mx {
                        mx = v;
                    }
                }
                *item = mx;
            }

            let lists_row_offset = head_linear * nb_cnt * max_count;

            // Step 2: Interior re-targeting on penultimate block NB - 2
            if nb_cnt >= loc_blk + 5 {
                let qb2 = nb_cnt - 2;
                let int_end2 = qb2 - loc_blk;
                let cnt2 = *counts.add(counts_row_offset + qb2) as usize;
                let n_loc2 = qb2 - int_end2 + 1;
                let n_int2 = if cnt2 > 1 + n_loc2 { cnt2 - 1 - n_loc2 } else { 0 };

                if n_int2 > 0 && int_end2 > 1 {
                    let sel = select_top_interior_blocks(blk_sal, int_end2, n_int2, &mut top_blocks);
                    let qb2_list = lists.add(lists_row_offset + qb2 * max_count);
                    for (i, &top) in top_blocks.iter().take(sel).enumerate() {
                        *qb2_list.add(1 + i) = top;
                    }
                }
            }

            // Step 3: Upgrade final question block qb = NB - 1
            let qb = nb_cnt - 1;
            let int_end = qb - loc_blk;
            if int_end <= 1 {
                continue;
            }
            let m_int = int_end - 1;
            let mut cnt = *counts.add(counts_row_offset + qb) as usize;
            let n_loc = qb - int_end + 1;
            let mut n_int = if cnt > 1 + n_loc { cnt - 1 - n_loc } else { 0 };
            let max_possible_int = if max_count > 1 + n_loc {
                max_count - 1 - n_loc
            } else {
                0
            };
            let target_int = n_int.max(b_k.min(m_int).min(max_possible_int));

            if target_int > n_int {
                let need = target_int - n_int;
                let mut donated = 0;

                let d_start = loc_blk + 2;
                let d_end = nb_cnt.saturating_sub(2);

                for d_qb in d_start..d_end {
                    if donated >= need {
                        break;
                    }
                    let mut d_cnt = *counts.add(counts_row_offset + d_qb) as usize;
                    let d_int_end = d_qb - loc_blk;
                    let d_n_loc = d_qb - d_int_end + 1;
                    let mut d_n_int = if d_cnt > 1 + d_n_loc {
                        d_cnt - 1 - d_n_loc
                    } else {
                        0
                    };

                    let d_list = lists.add(lists_row_offset + d_qb * max_count);
                    while d_n_int > 0 && donated < need && (cnt + 1) <= max_count {
                        for slot in 1..(d_cnt - 1) {
                            *d_list.add(slot) = *d_list.add(slot + 1);
                        }
                        *d_list.add(d_cnt - 1) = 0;
                        d_cnt -= 1;
                        d_n_int -= 1;
                        *counts.add(counts_row_offset + d_qb) = d_cnt as i32;

                        cnt += 1;
                        n_int += 1;
                        *counts.add(counts_row_offset + qb) = cnt as i32;
                        donated += 1;
                    }
                }
            }

            if n_int > 0 {
                let sel = select_top_interior_blocks(blk_sal, int_end, n_int, &mut top_blocks);
                let qb_list = lists.add(lists_row_offset + qb * max_count);
                *qb_list.add(0) = 0; // sink block
                for (i, &top) in top_blocks.iter().take(sel).enumerate() {
                    *qb_list.add(1 + i) = top;
                }
                for i in 0..n_loc {
                    *qb_list.add(1 + n_int + i) = (int_end + i) as i32;
                }
            }
        }
    }

    0
}

/// Small internal helper trait to reborrow `Option<(&mut [i32; MAX_SHIELD_TOKENS], &mut i32)>`.
trait ReborrowShieldPair {
    fn as_deref_mut_pair(&mut self) -> Option<(&mut [i32; MAX_SHIELD_TOKENS], &mut i32)>;
}

impl ReborrowShieldPair for Option<(&mut [i32; MAX_SHIELD_TOKENS], &mut i32)> {
    #[inline(always)]
    fn as_deref_mut_pair(&mut self) -> Option<(&mut [i32; MAX_SHIELD_TOKENS], &mut i32)> {
        match self {
            Some((buf, cnt)) => Some((&mut **buf, &mut **cnt)),
            None => None,
        }
    }
}

/// Executes top-K `kernel_size=13` span shield, exact `NB - 2` interior re-targeting,
/// and `NB - 1` one-for-one donor-to-tail slot transfer in-place on caller-owned BlockLists.
///
/// Uses bounded `< 3 KiB` stack scratch (zero 192 KiB stack spill) and `O(S log K)` heap top-K.
///
/// # Safety
/// `lists` must point to `b * h * nb * max_count` valid `i32` values.
/// `counts` must point to `b * h * nb` valid `i32` values.
/// `token_salience` must point to `b * h * s` valid `f32` values.
/// If `shield_tokens_out` is non-null, it must point to `b * h * shield_k` valid `i32` values.
#[no_mangle]
pub unsafe extern "C" fn apply_darksnail_block_bridge_i32(
    lists: *mut i32,
    counts: *mut i32,
    max_count: i32,
    b: i32,
    h: i32,
    nb: i32,
    rb: i32,
    s: i32,
    local_blocks: i32,
    bridge_k: i32,
    token_salience: *const f32,
    shield_tokens_out: *mut i32,
    shield_k: i32,
) -> i32 {
    if nb > MAX_NB as i32
        || s > MAX_S as i32
        || b <= 0
        || h <= 0
        || nb <= 0
        || rb <= 0
        || s <= 0
        || max_count <= 0
        || local_blocks < 0
        || bridge_k < 0
    {
        return -2;
    }
    if lists.is_null() || counts.is_null() || token_salience.is_null() {
        return -1;
    }
    let sh_k = if shield_k > 0 {
        shield_k as usize
    } else {
        MAX_SHIELD_TOKENS
    };
    block_bridge_core(
        lists,
        counts,
        max_count as usize,
        b as usize,
        h as usize,
        nb as usize,
        rb as usize,
        s as usize,
        local_blocks as usize,
        bridge_k as usize,
        token_salience,
        shield_tokens_out,
        sh_k,
        false,
        None,
        None,
    )
}

/// Zero-initializes a caller-owned `SparseRouteArena` in-place via C-ABI (zero stack spill).
/// Returns `0` on success, `-1` if `arena` is null or misaligned.
///
/// # Safety
/// `arena` must point to a valid, 64-byte aligned, writable `SparseRouteArena`.
#[no_mangle]
pub unsafe extern "C" fn sparse_route_arena_init(arena: *mut SparseRouteArena) -> i32 {
    if arena.is_null() || (arena as usize) % ARENA_ALIGN_BYTES != 0 {
        return -1;
    }
    SparseRouteArena::init_in_place(arena);
    0
}

/// Arena-backed C-ABI entry point executing the span shield + block bridge directly over
/// `arena->lists`, `arena->counts`, `arena->s_tok`, populating `arena->s_blk`,
/// `arena->shield_tokens`, and `arena->shield_count` with zero heap allocation and `< 3 KiB` stack.
///
/// Geometry (`b`, `h`, `nb`, `rb`, `s`, `max_count`) is read from `*arena`.
/// Packed row layouts inside `*arena`:
/// - `lists`: `(b * h * nb * max_count)` elements
/// - `counts`: `(b * h * nb)` elements
/// - `s_tok`: `(b * h * s)` elements
/// - `s_blk`: populated with `(b * h * nb)` block salience maxima
/// - `shield_tokens` / `shield_count`: populated for head 0 when `shield_k > 0`
///   (and if `shield_tokens_out` is non-null, all `b * h * eff_shield_k` head shields are written).
///
/// Returns `0` on success, `-1` on null/misaligned `arena`, `-2` on out-of-bounds geometry.
///
/// # Safety
/// `arena` must point to a valid, initialized, 64-byte aligned `SparseRouteArena`.
/// If `shield_tokens_out` is non-null, it must have capacity for `b * h * eff_shield_k` `i32`s.
#[no_mangle]
pub unsafe extern "C" fn apply_darksnail_block_bridge_arena_i32(
    arena: *mut SparseRouteArena,
    local_blocks: i32,
    bridge_k: i32,
    shield_tokens_out: *mut i32,
    shield_k: i32,
) -> i32 {
    if arena.is_null() || (arena as usize) % ARENA_ALIGN_BYTES != 0 {
        return -1;
    }
    let a = &mut *arena;
    if a.b <= 0
        || a.b > MAX_B as i32
        || a.h <= 0
        || a.h > MAX_H as i32
        || a.nb <= 0
        || a.nb > MAX_NB as i32
        || a.rb <= 0
        || a.rb > MAX_RB as i32
        || a.s <= 0
        || a.s > MAX_S as i32
        || a.max_count <= 0
        || a.max_count > MAX_COUNT as i32
        || local_blocks < 0
        || bridge_k < 0
    {
        return -2;
    }

    let b_cnt = a.b as usize;
    let h_cnt = a.h as usize;
    let nb_cnt = a.nb as usize;
    let rb_cnt = a.rb as usize;
    let s_cnt = a.s as usize;
    let mc = a.max_count as usize;
    let compute_arena_shield = shield_k > 0 || !shield_tokens_out.is_null();
    let eff_sh_k = if shield_k > 0 {
        shield_k as usize
    } else if !shield_tokens_out.is_null() {
        MAX_SHIELD_TOKENS
    } else {
        0
    };

    let lists_ptr = a.lists.as_mut_ptr();
    let counts_ptr = a.counts.as_mut_ptr();
    let tok_ptr = a.s_tok.as_ptr();

    block_bridge_core(
        lists_ptr,
        counts_ptr,
        mc,
        b_cnt,
        h_cnt,
        nb_cnt,
        rb_cnt,
        s_cnt,
        local_blocks as usize,
        bridge_k as usize,
        tok_ptr,
        shield_tokens_out,
        eff_sh_k,
        compute_arena_shield,
        Some(&mut a.s_blk[..]),
        Some((&mut a.shield_tokens, &mut a.shield_count)),
    )
}

/// Helper to get arena memory size (`796,096` B) for verification.
#[no_mangle]
pub extern "C" fn sparse_route_arena_size() -> usize {
    core::mem::size_of::<SparseRouteArena>()
}

/// Helper to get arena alignment (`64` B) for verification.
#[no_mangle]
pub extern "C" fn sparse_route_arena_align() -> usize {
    core::mem::align_of::<SparseRouteArena>()
}

/// Benchmark entry point with `core::hint::black_box` to prevent dead code elimination.
///
/// # Safety
/// `lists`, `counts`, and `token_salience` must point to valid initialized buffers matching arena geometry.
#[no_mangle]
pub unsafe extern "C" fn benchmark_block_bridge_inplace(
    lists: *mut i32,
    counts: *mut i32,
    max_count: i32,
    b: i32,
    h: i32,
    nb: i32,
    rb: i32,
    s: i32,
    local_blocks: i32,
    bridge_k: i32,
    token_salience: *const f32,
) -> i32 {
    let ret = apply_darksnail_block_bridge_i32(
        core::hint::black_box(lists),
        core::hint::black_box(counts),
        core::hint::black_box(max_count),
        core::hint::black_box(b),
        core::hint::black_box(h),
        core::hint::black_box(nb),
        core::hint::black_box(rb),
        core::hint::black_box(s),
        core::hint::black_box(local_blocks),
        core::hint::black_box(bridge_k),
        core::hint::black_box(token_salience),
        core::ptr::null_mut(),
        0,
    );
    core::hint::black_box(ret)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_size_and_alignment() {
        let size = core::mem::size_of::<SparseRouteArena>();
        let align = core::mem::align_of::<SparseRouteArena>();
        assert_eq!(size, ARENA_SIZE_BYTES, "Size {} != expected {}", size, ARENA_SIZE_BYTES);
        assert!(size < 1_048_576, "Size {} exceeds 1.0 MB limit", size);
        assert_eq!(align, 64, "Alignment {} is not 64 bytes", align);
        assert_eq!(size % 64, 0, "Size {} is not 64-byte aligned", size);
    }

    #[test]
    fn test_dot_product_384_simd_matches_scalar_bit_exact() {
        let mut a = [0.0f32; KNOPE_DIM];
        let mut b = [0.0f32; KNOPE_DIM];
        for i in 0..KNOPE_DIM {
            a[i] = (((i * 29 + 7) % 97) as f32 - 48.0) * 0.03125;
            b[i] = (((i * 41 + 13) % 89) as f32 - 44.0) * 0.03125;
        }
        unsafe {
            let d_simd = dot_product_384(a.as_ptr(), b.as_ptr());
            let d_scalar = dot_product_384_scalar(a.as_ptr(), b.as_ptr());
            assert_eq!(
                d_simd.to_bits(),
                d_scalar.to_bits(),
                "SIMD ({}) vs scalar ({}) diverged",
                d_simd,
                d_scalar
            );
        }
    }

    #[test]
    fn test_knope_wedge_and_mad() {
        let s = 1024;
        let mut k_nope = std::vec![0.0f32; s * KNOPE_DIM];
        for t in 0..s {
            for d in 0..KNOPE_DIM {
                k_nope[t * KNOPE_DIM + d] = ((t * 17 + d * 31) % 100) as f32 / 100.0;
            }
        }
        let mut q_tail = std::vec![0.0f32; 48 * KNOPE_DIM];
        for q in 0..48 {
            for d in 0..KNOPE_DIM {
                q_tail[q * KNOPE_DIM + d] = ((q * 13 + d * 7) % 100) as f32 / 100.0;
            }
        }

        let mut out_salience = std::vec![0.0f32; s];
        let mut scratchpad = [0.0f32; MAD_SAMPLES];
        let mut out_mad = 0.0f32;

        unsafe {
            let mad = compute_knope_beltrami_salience_f32(
                k_nope.as_ptr(),
                s as i32,
                KNOPE_DIM as i32,
                q_tail.as_ptr(),
                48,
                0.35,
                out_salience.as_mut_ptr(),
                scratchpad.as_mut_ptr(),
                &mut out_mad,
            );
            assert_eq!(mad, out_mad);
            assert!(mad > 0.0);
            assert!(out_salience[0] >= 0.0);
            assert!(out_salience[1] > 0.0);
        }
    }

    #[test]
    fn test_apply_darksnail_block_bridge() {
        let b = 1;
        let h = 4;
        let nb = 47; // for S = 6000 at RB = 128
        let rb = 128;
        let s = 6000;
        let max_count = 32;
        let local_blocks = 1;

        let mut lists = std::vec![0i32; MAX_B * MAX_H * MAX_NB * MAX_COUNT];
        let mut counts = std::vec![0i32; MAX_B * MAX_H * MAX_NB];
        let mut token_salience = std::vec![0.0f32; MAX_B * MAX_H * MAX_S];

        for h_i in 0..h {
            for q in 0..nb {
                let c_idx = h_i * nb + q;
                let l_offset = (h_i * nb + q) * max_count;
                lists[l_offset] = 0; // sink
                let mut cnt = 1;
                let int_end = q.saturating_sub(local_blocks);
                if q > local_blocks + 2 && q < nb - 2 {
                    lists[l_offset + cnt] = 2;
                    cnt += 1;
                }
                for loc in int_end..=q {
                    if loc != 0 {
                        lists[l_offset + cnt] = loc as i32;
                        cnt += 1;
                    }
                }
                counts[c_idx] = cnt as i32;
            }
        }

        for t in 0..s {
            for h_i in 0..h {
                token_salience[h_i * s + t] = ((t * 7) % 100) as f32 / 10.0;
            }
        }

        unsafe {
            let ret = apply_darksnail_block_bridge_i32(
                lists.as_mut_ptr(),
                counts.as_mut_ptr(),
                max_count as i32,
                b,
                h as i32,
                nb as i32,
                rb,
                s as i32,
                local_blocks as i32,
                4,
                token_salience.as_ptr(),
                core::ptr::null_mut(),
                0,
            );
            assert_eq!(ret, 0);
        }

        for h_i in 0..h {
            let qb = nb - 1;
            let cnt = counts[h_i * nb + qb] as usize;
            let l_offset = (h_i * nb + qb) * max_count;
            assert_eq!(lists[l_offset], 0);
            for i in 1..cnt {
                assert!(
                    lists[l_offset + i] > lists[l_offset + i - 1],
                    "Non-ascending block list at slot {}",
                    i
                );
            }
        }
    }

    #[test]
    fn test_span_shield_heap_matches_naive_sort_and_runs_on_tiny_stack() {
        // Run inside a thread with only a 64 KiB stack (legacy 192 KiB stack spill would overflow immediately!)
        let handle = std::thread::Builder::new()
            .name("tiny_stack_shield_test".into())
            .stack_size(64 * 1024)
            .spawn(|| {
                let b = 1usize;
                let h = 2usize;
                let nb = MAX_NB;
                let rb = MAX_RB;
                let s = MAX_S; // 16384
                let max_count = 32usize;
                let local_blocks = 1usize;
                let shield_k = MAX_SHIELD_TOKENS; // 96

                let mut lists = std::vec![0i32; b * h * nb * max_count];
                let mut counts = std::vec![0i32; b * h * nb];
                let mut token_salience = std::vec![0.0f32; b * h * s];
                let mut shield_out = std::vec![0i32; b * h * shield_k];

                for h_i in 0..h {
                    for q in 0..nb {
                        let c_idx = h_i * nb + q;
                        let l_offset = c_idx * max_count;
                        lists[l_offset] = 0;
                        let mut cnt = 1;
                        let int_end = q.saturating_sub(local_blocks);
                        if q > local_blocks + 2 && q < nb - 2 {
                            lists[l_offset + cnt] = 2;
                            cnt += 1;
                        }
                        for loc in int_end..=q {
                            if loc != 0 {
                                lists[l_offset + cnt] = loc as i32;
                                cnt += 1;
                            }
                        }
                        counts[c_idx] = cnt as i32;
                    }
                    for t in 0..s {
                        // Deliberate ties to verify exact ascending-index tie-breaking
                        token_salience[h_i * s + t] = (((t * 37 + h_i * 19) % 23) as f32) * 0.5;
                    }
                    token_salience[h_i * s + 1024] = 99.0;
                    token_salience[h_i * s + 5000] = 99.0; // exact tie with 1024
                    token_salience[h_i * s + 12345] = 42.5;
                }

                unsafe {
                    let ret = apply_darksnail_block_bridge_i32(
                        lists.as_mut_ptr(),
                        counts.as_mut_ptr(),
                        max_count as i32,
                        b as i32,
                        h as i32,
                        nb as i32,
                        rb as i32,
                        s as i32,
                        local_blocks as i32,
                        4,
                        token_salience.as_ptr(),
                        shield_out.as_mut_ptr(),
                        shield_k as i32,
                    );
                    assert_eq!(ret, 0);
                }

                // Compare against exact naive full-sort oracle on heap-allocated Vec
                let masked_limit = s - local_blocks * rb;
                for h_i in 0..h {
                    let row = &token_salience[(h_i * s)..((h_i + 1) * s)];
                    let mut pairs = std::vec::Vec::with_capacity(masked_limit - 1);
                    for t in 1..masked_limit {
                        let start = t.saturating_sub(6);
                        let end = (t + 7).min(s);
                        let mut mx = row[start];
                        for j in (start + 1)..end {
                            if row[j] > mx {
                                mx = row[j];
                            }
                        }
                        pairs.push((mx, t as i32));
                    }
                    pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let expected: std::vec::Vec<i32> = pairs.iter().take(shield_k).map(|p| p.1).collect();
                    let got = &shield_out[(h_i * shield_k)..((h_i + 1) * shield_k)];
                    assert_eq!(got, &expected[..], "Heap top-K shield mismatch for head {}", h_i);
                }
            })
            .expect("spawn tiny-stack test thread");
        handle.join().expect("tiny-stack thread must not overflow stack");
    }

    #[test]
    fn test_arena_backed_block_bridge_parity_and_bounds() {
        let b = 1usize;
        let h = 2usize;
        let nb = 48usize;
        let rb = 128usize;
        let s = nb * rb;
        let max_count = 32usize;
        let local_blocks = 1usize;
        let shield_k = 64usize;

        let mut arena = std::boxed::Box::new(SparseRouteArena::new());
        unsafe {
            assert_eq!(sparse_route_arena_init(&mut *arena), 0);
            assert_eq!(sparse_route_arena_init(core::ptr::null_mut()), -1);
            assert_eq!(
                apply_darksnail_block_bridge_arena_i32(core::ptr::null_mut(), 1, 4, core::ptr::null_mut(), 0),
                -1
            );
        }

        arena.b = b as i32;
        arena.h = h as i32;
        arena.nb = nb as i32;
        arena.rb = rb as i32;
        arena.s = s as i32;
        arena.max_count = max_count as i32;

        let mut raw_lists = std::vec![0i32; b * h * nb * max_count];
        let mut raw_counts = std::vec![0i32; b * h * nb];
        let mut raw_sal = std::vec![0.0f32; b * h * s];
        let mut raw_shield = std::vec![0i32; b * h * shield_k];
        let mut arena_shield_out = std::vec![0i32; b * h * shield_k];

        for h_i in 0..h {
            for q in 0..nb {
                let c_idx = h_i * nb + q;
                let l_offset = c_idx * max_count;
                raw_lists[l_offset] = 0;
                let mut cnt = 1;
                let int_end = q.saturating_sub(local_blocks);
                if q > local_blocks + 2 && q < nb - 2 {
                    raw_lists[l_offset + cnt] = 2;
                    cnt += 1;
                }
                for loc in int_end..=q {
                    if loc != 0 {
                        raw_lists[l_offset + cnt] = loc as i32;
                        cnt += 1;
                    }
                }
                raw_counts[c_idx] = cnt as i32;
            }
            for t in 0..s {
                raw_sal[h_i * s + t] = ((t * 17 + h_i * 11) % 73) as f32 / 10.0;
            }
            raw_sal[h_i * s + 7 * rb + 15] = 40.0;
        }

        arena.lists[..raw_lists.len()].copy_from_slice(&raw_lists);
        arena.counts[..raw_counts.len()].copy_from_slice(&raw_counts);
        arena.s_tok[..raw_sal.len()].copy_from_slice(&raw_sal);

        unsafe {
            let ret_raw = apply_darksnail_block_bridge_i32(
                raw_lists.as_mut_ptr(),
                raw_counts.as_mut_ptr(),
                max_count as i32,
                b as i32,
                h as i32,
                nb as i32,
                rb as i32,
                s as i32,
                local_blocks as i32,
                4,
                raw_sal.as_ptr(),
                raw_shield.as_mut_ptr(),
                shield_k as i32,
            );
            let ret_arena = apply_darksnail_block_bridge_arena_i32(
                &mut *arena,
                local_blocks as i32,
                4,
                arena_shield_out.as_mut_ptr(),
                shield_k as i32,
            );
            assert_eq!(ret_raw, 0);
            assert_eq!(ret_arena, 0);
        }

        assert_eq!(&arena.lists[..raw_lists.len()], &raw_lists[..]);
        assert_eq!(&arena.counts[..raw_counts.len()], &raw_counts[..]);
        assert_eq!(arena_shield_out, raw_shield);
        assert_eq!(arena.shield_count, shield_k as i32);
        assert_eq!(&arena.shield_tokens[..shield_k], &raw_shield[..shield_k]);
        assert_eq!(arena.s_blk[7], 40.0);

        // Out-of-bounds arena geometry returns -2
        arena.nb = (MAX_NB + 1) as i32;
        unsafe {
            assert_eq!(
                apply_darksnail_block_bridge_arena_i32(&mut *arena, 1, 4, core::ptr::null_mut(), 0),
                -2
            );
        }
    }

    #[test]
    fn test_apply_darksnail_block_bridge_nb_out_of_bounds() {
        let mut lists = [0i32; 16];
        let mut counts = [0i32; 16];
        let token_salience = [0.0f32; 16];

        unsafe {
            let ret_nb = apply_darksnail_block_bridge_i32(
                lists.as_mut_ptr(),
                counts.as_mut_ptr(),
                16,
                1,
                1,
                (MAX_NB + 1) as i32,
                128,
                1000,
                1,
                4,
                token_salience.as_ptr(),
                core::ptr::null_mut(),
                0,
            );
            assert_eq!(ret_nb, -2);

            let ret_s = apply_darksnail_block_bridge_i32(
                lists.as_mut_ptr(),
                counts.as_mut_ptr(),
                16,
                1,
                1,
                32,
                128,
                (MAX_S + 1) as i32,
                1,
                4,
                token_salience.as_ptr(),
                core::ptr::null_mut(),
                0,
            );
            assert_eq!(ret_s, -2);

            let ret_zero = apply_darksnail_block_bridge_i32(
                lists.as_mut_ptr(),
                counts.as_mut_ptr(),
                0,
                1,
                1,
                32,
                128,
                1000,
                1,
                4,
                token_salience.as_ptr(),
                core::ptr::null_mut(),
                0,
            );
            assert_eq!(ret_zero, -2);
        }
    }

    #[test]
    fn test_max_s_16384_block_bridge_succeeds() {
        let b = 1usize;
        let h = 2usize;
        let nb = MAX_NB; // 128
        let rb = MAX_RB; // 128
        let s = MAX_S; // 16384
        let max_count = 32usize;
        let local_blocks = 1usize;

        let mut lists = std::vec![0i32; b * h * nb * max_count];
        let mut counts = std::vec![0i32; b * h * nb];
        let mut token_salience = std::vec![0.0f32; b * h * s];

        for h_i in 0..h {
            for q in 0..nb {
                let c_idx = h_i * nb + q;
                let l_offset = c_idx * max_count;
                lists[l_offset] = 0;
                let mut cnt = 1;
                let int_end = q.saturating_sub(local_blocks);
                if q > local_blocks + 2 && q < nb - 2 {
                    lists[l_offset + cnt] = 2;
                    cnt += 1;
                }
                for loc in int_end..=q {
                    if loc != 0 {
                        lists[l_offset + cnt] = loc as i32;
                        cnt += 1;
                    }
                }
                counts[c_idx] = cnt as i32;
            }
            for t in 0..s {
                token_salience[h_i * s + t] = ((t * 13 + h_i * 7) % 101) as f32 / 10.0;
            }
            // Inject a clear needle spike inside block 10
            token_salience[h_i * s + 10 * rb + 42] = 50.0;
        }

        let total_before: i32 = counts.iter().sum();
        unsafe {
            let ret = apply_darksnail_block_bridge_i32(
                lists.as_mut_ptr(),
                counts.as_mut_ptr(),
                max_count as i32,
                b as i32,
                h as i32,
                nb as i32,
                rb as i32,
                s as i32,
                local_blocks as i32,
                4,
                token_salience.as_ptr(),
                core::ptr::null_mut(),
                0,
            );
            assert_eq!(ret, 0, "Expected ret=0 at full MAX_S=16384, MAX_NB=128");
        }
        let total_after: i32 = counts.iter().sum();
        assert_eq!(total_before, total_after, "Total block count must be conserved");

        // Verify block 10 was bridged into final query block NB - 1
        for h_i in 0..h {
            let qb = nb - 1;
            let cnt = counts[h_i * nb + qb] as usize;
            let l_offset = (h_i * nb + qb) * max_count;
            let mut found_10 = false;
            for i in 0..cnt {
                if lists[l_offset + i] == 10 {
                    found_10 = true;
                }
                if i > 0 {
                    assert!(lists[l_offset + i] > lists[l_offset + i - 1]);
                }
            }
            assert!(found_10, "Needle block 10 must be bridged into final block at S=16384");
        }
    }

    #[test]
    fn test_morse_mad_gate_rejects_ramps_and_steps_and_passes_peaks() {
        let s = 1024usize;
        // 1. Strictly increasing monotone ramp -> 0 gated output, 0 MAD on gated output
        let mut ramp = std::vec![0.0f32; s];
        for t in 0..s {
            ramp[t] = (t as f32) * 0.25 + 1.0;
        }
        let mut gated = std::vec![1.0f32; s];
        let mut mask = std::vec![1u8; s];
        let mut out_med = 0.0f32;
        let mut out_mad = 0.0f32;
        unsafe {
            apply_morse_mad_gate_f32(
                ramp.as_ptr(),
                s as i32,
                1e-6,
                0.0,
                gated.as_mut_ptr(),
                mask.as_mut_ptr(),
                core::ptr::null_mut(),
                &mut out_med,
                &mut out_mad,
            );
        }
        assert!(gated.iter().all(|&x| x == 0.0));
        assert!(mask.iter().all(|&m| m == 0));
        let mut scratch = [0.0f32; MAD_SAMPLES];
        let (_g_med, g_mad) = compute_strided_stack_mad_256(&gated, &mut scratch);
        assert_eq!(g_mad, 0.0);

        // 2. Monotone step function -> 0 gated output
        let mut step = std::vec![0.0f32; s];
        for t in (s / 2)..s {
            step[t] = 10.0;
        }
        unsafe {
            apply_morse_mad_gate_f32(
                step.as_ptr(),
                s as i32,
                1e-6,
                0.0,
                gated.as_mut_ptr(),
                mask.as_mut_ptr(),
                core::ptr::null_mut(),
                &mut out_med,
                &mut out_mad,
            );
        }
        assert!(gated.iter().all(|&x| x == 0.0));

        // 3. Constant baseline + isolated needle spike -> active mad_floor prevents div-by-zero & passes exact peak
        let mut spike = std::vec![2.0f32; s];
        spike[333] = 7.0;
        let floor = 0.5f32;
        unsafe {
            let mad = apply_morse_mad_gate_f32(
                spike.as_ptr(),
                s as i32,
                floor,
                0.0,
                gated.as_mut_ptr(),
                mask.as_mut_ptr(),
                core::ptr::null_mut(),
                &mut out_med,
                &mut out_mad,
            );
            assert_eq!(mad, 0.0);
        }
        assert_eq!(mask[333], 1);
        assert!((gated[333] - 10.0).abs() < 1e-6);
        for t in 0..s {
            if t != 333 {
                assert_eq!(gated[t], 0.0);
                assert_eq!(mask[t], 0);
            }
        }

        // 4. Arena method uses mad_floor cleanly
        let mut arena = std::boxed::Box::new(SparseRouteArena::new());
        for t in 0..s {
            arena.s_tok[t] = spike[t];
        }
        let (med_a, mad_a) = arena.apply_morse_mad_gate(0, s, floor, 0.0);
        assert_eq!(med_a, 2.0);
        assert_eq!(mad_a, 0.0);
        assert_eq!(arena.mad_floor, floor);
        assert!((arena.s_tok[333] - 10.0).abs() < 1e-6);
    }
}
