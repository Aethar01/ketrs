//! Amplitude types. The statevector engine is generic over [`Scalar`], so the
//! same kernels run on complex amplitudes or, for real circuits, on real
//! ones at half the memory, each in double or single precision.
//!
//! Gate matrices, coefficients and reductions (norms, probabilities,
//! expectation values) are computed in `f64` and converted, so single
//! precision only rounds the stored amplitudes and the arithmetic on them:
//! errors grow to about `1e-6` instead of `1e-15`.

use num_complex::{Complex32 as C32, Complex64 as C64};
use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};

/// Imaginary parts at most this large count as zero when converting to a
/// real type, absorbing rounding in values such as `cis(π)`.
const REAL_TOLERANCE: f64 = 1e-14;

/// A field of amplitudes the statevector engine can run on.
pub trait Scalar:
    Copy
    + Send
    + Sync
    + Debug
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + MulAssign
    + Sum
    + 'static
{
    /// Additive identity.
    const ZERO: Self;
    /// Multiplicative identity.
    const ONE: Self;
    /// Machine epsilon of the underlying real type, for tolerances.
    const EPSILON: f64;

    /// Convert a complex number, or `None` if this type can't represent it.
    fn from_complex(c: C64) -> Option<Self>;
    /// Widen to a complex number.
    fn to_complex(self) -> C64;
    /// Embed a real number.
    fn from_real(x: f64) -> Self;
    /// Complex conjugate (the identity for real types).
    fn conj(self) -> Self;
    /// `|z|²`.
    fn norm_sqr(self) -> f64;

    /// `(lo[k], hi[k]) ← m · (lo[k], hi[k])` for every `k`: the innermost
    /// loop of a general one-qubit gate. Types may override it with SIMD.
    #[inline]
    fn apply_pair(m: &[[Self; 2]; 2], lo: &mut [Self], hi: &mut [Self]) {
        for (a, b) in lo.iter_mut().zip(hi) {
            let (x, y) = (*a, *b);
            *a = m[0][0] * x + m[0][1] * y;
            *b = m[1][0] * x + m[1][1] * y;
        }
    }

    /// The same for a two-qubit gate: `m` applied to `(s[0][k], …,
    /// s[3][k])` for every `k`.
    #[inline]
    fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
        let [s0, s1, s2, s3] = s;
        let quads = s0.iter_mut().zip(s1.iter_mut()).zip(s2.iter_mut()).zip(s3);
        for (((a0, a1), a2), a3) in quads {
            let (v0, v1, v2, v3) = (*a0, *a1, *a2, *a3);
            *a0 = m[0][0] * v0 + m[0][1] * v1 + m[0][2] * v2 + m[0][3] * v3;
            *a1 = m[1][0] * v0 + m[1][1] * v1 + m[1][2] * v2 + m[1][3] * v3;
            *a2 = m[2][0] * v0 + m[2][1] * v1 + m[2][2] * v2 + m[2][3] * v3;
            *a3 = m[3][0] * v0 + m[3][1] * v1 + m[3][2] * v2 + m[3][3] * v3;
        }
    }

    /// Multiply every element of `s` by `f`.
    #[inline]
    fn scale_slice(s: &mut [Self], f: Self) {
        s.iter_mut().for_each(|a| *a *= f);
    }

    /// Multiply `s` elementwise by `factors`, of the same length.
    #[inline]
    fn mul_slices(s: &mut [Self], factors: &[Self]) {
        s.iter_mut().zip(factors).for_each(|(a, &f)| *a *= f);
    }

    /// Multiply `s` elementwise by `pattern` repeated, for diagonal gates
    /// on low qubits. `s.len()` is a multiple of `pattern.len()`.
    #[inline]
    fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
        for chunk in s.chunks_exact_mut(pattern.len()) {
            chunk.iter_mut().zip(pattern).for_each(|(a, &f)| *a *= f);
        }
    }

    /// [`apply_pair`](Self::apply_pair) on every pair `(s[i], s[i + stride])`
    /// of a block whose length is a multiple of `2·stride`: gates on low
    /// qubits, whose pairs are too short to hand out one run at a time.
    #[inline]
    fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
        for chunk in s.chunks_exact_mut(2 * stride) {
            let (lo, hi) = chunk.split_at_mut(stride);
            Self::apply_pair(m, lo, hi);
        }
    }

    /// [`apply_quad`](Self::apply_quad) on matching slices `lo` and `hi`
    /// (the high qubit clear and set) whose low qubit has stride `half`:
    /// every `(lo[i], lo[i + half], hi[i], hi[i + half])`. Lengths are
    /// multiples of `2·half`.
    #[inline]
    fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
        let pairs = lo
            .chunks_exact_mut(2 * half)
            .zip(hi.chunks_exact_mut(2 * half));
        for (l, h) in pairs {
            let (s00, s01) = l.split_at_mut(half);
            let (s10, s11) = h.split_at_mut(half);
            Self::apply_quad(m, [s00, s01, s10, s11]);
        }
    }
}

/// A complex amplitude type, which can hold any state or operator.
pub trait ComplexScalar: Scalar {}

impl ComplexScalar for C64 {}
impl ComplexScalar for C32 {}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: f64 = f64::EPSILON;

    fn from_complex(c: C64) -> Option<Self> {
        (c.im.abs() <= REAL_TOLERANCE).then_some(c.re)
    }
    fn to_complex(self) -> C64 {
        C64::new(self, 0.0)
    }
    fn from_real(x: f64) -> Self {
        x
    }
    fn conj(self) -> Self {
        self
    }
    fn norm_sqr(self) -> f64 {
        self * self
    }

    #[inline]
    fn apply_pair(m: &[[Self; 2]; 2], lo: &mut [Self], hi: &mut [Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_f64_avx2(m, lo, hi) };
            return;
        }
        fallback_apply_pair(m, lo, hi);
    }

    #[inline]
    fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_f64_avx2(m, s) };
            return;
        }
        fallback_apply_quad(m, s);
    }

    #[inline]
    fn scale_slice(s: &mut [Self], f: Self) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_f64_avx2(s, f) };
            return;
        }
        s.iter_mut().for_each(|a| *a *= f);
    }

    #[inline]
    fn mul_slices(s: &mut [Self], factors: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::mul_slices_f64_avx2(s, factors) };
            return;
        }
        s.iter_mut().zip(factors).for_each(|(a, &f)| *a *= f);
    }

    #[inline]
    fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma()
            && (pattern.len() == 2
                || ((4..=simd::MAX_PATTERN).contains(&pattern.len())
                    && pattern.len().is_multiple_of(4)))
            && s.len().is_multiple_of(pattern.len())
        {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_pattern_f64_avx2(s, pattern) };
            return;
        }
        fallback_scale_pattern(s, pattern);
    }

    #[inline]
    fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_strided_f64_avx2(m, s, stride) };
            return;
        }
        fallback_apply_pair_strided(m, s, stride);
    }

    #[inline]
    fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_strided_f64_avx2(m, lo, hi, half) };
            return;
        }
        fallback_apply_quad_strided(m, lo, hi, half);
    }
}

impl Scalar for C64 {
    const ZERO: Self = C64::new(0.0, 0.0);
    const ONE: Self = C64::new(1.0, 0.0);
    const EPSILON: f64 = f64::EPSILON;

    fn from_complex(c: C64) -> Option<Self> {
        Some(c)
    }
    fn to_complex(self) -> C64 {
        self
    }
    fn from_real(x: f64) -> Self {
        C64::new(x, 0.0)
    }
    fn conj(self) -> Self {
        C64::conj(&self)
    }
    fn norm_sqr(self) -> f64 {
        C64::norm_sqr(&self)
    }

    #[inline]
    fn apply_pair(m: &[[Self; 2]; 2], lo: &mut [Self], hi: &mut [Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_avx2(m, lo, hi) };
            return;
        }
        fallback_apply_pair(m, lo, hi);
    }

    #[inline]
    fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_avx2(m, s) };
            return;
        }
        fallback_apply_quad(m, s);
    }

    #[inline]
    fn scale_slice(s: &mut [Self], f: Self) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_avx2(s, f) };
            return;
        }
        s.iter_mut().for_each(|a| *a *= f);
    }

    #[inline]
    fn mul_slices(s: &mut [Self], factors: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::mul_slices_avx2(s, factors) };
            return;
        }
        s.iter_mut().zip(factors).for_each(|(a, &f)| *a *= f);
    }

    #[inline]
    fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma()
            && (2..=simd::MAX_PATTERN).contains(&pattern.len())
            && pattern.len().is_multiple_of(2)
            && s.len().is_multiple_of(pattern.len())
        {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_pattern_avx2(s, pattern) };
            return;
        }
        fallback_scale_pattern(s, pattern);
    }

    #[inline]
    fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_strided_avx2(m, s, stride) };
            return;
        }
        fallback_apply_pair_strided(m, s, stride);
    }

    #[inline]
    fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_strided_avx2(m, lo, hi, half) };
            return;
        }
        fallback_apply_quad_strided(m, lo, hi, half);
    }
}

impl Scalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: f64 = f32::EPSILON as f64;

    fn from_complex(c: C64) -> Option<Self> {
        (c.im.abs() <= REAL_TOLERANCE).then_some(c.re as f32)
    }
    fn to_complex(self) -> C64 {
        C64::new(self as f64, 0.0)
    }
    fn from_real(x: f64) -> Self {
        x as f32
    }
    fn conj(self) -> Self {
        self
    }
    fn norm_sqr(self) -> f64 {
        let x = self as f64;
        x * x
    }

    #[inline]
    fn apply_pair(m: &[[Self; 2]; 2], lo: &mut [Self], hi: &mut [Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_f32_avx2(m, lo, hi) };
            return;
        }
        fallback_apply_pair(m, lo, hi);
    }

    #[inline]
    fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_f32_avx2(m, s) };
            return;
        }
        fallback_apply_quad(m, s);
    }

    #[inline]
    fn scale_slice(s: &mut [Self], f: Self) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_f32_avx2(s, f) };
            return;
        }
        s.iter_mut().for_each(|a| *a *= f);
    }

    #[inline]
    fn mul_slices(s: &mut [Self], factors: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::mul_slices_f32_avx2(s, factors) };
            return;
        }
        s.iter_mut().zip(factors).for_each(|(a, &f)| *a *= f);
    }

    #[inline]
    fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma()
            && (pattern.len() == 2
                || pattern.len() == 4
                || ((8..=simd::MAX_PATTERN).contains(&pattern.len())
                    && pattern.len().is_multiple_of(8)))
            && s.len().is_multiple_of(pattern.len())
        {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_pattern_f32_avx2(s, pattern) };
            return;
        }
        fallback_scale_pattern(s, pattern);
    }

    #[inline]
    fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_strided_f32_avx2(m, s, stride) };
            return;
        }
        fallback_apply_pair_strided(m, s, stride);
    }

    #[inline]
    fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_strided_f32_avx2(m, lo, hi, half) };
            return;
        }
        fallback_apply_quad_strided(m, lo, hi, half);
    }
}

impl Scalar for C32 {
    const ZERO: Self = C32::new(0.0, 0.0);
    const ONE: Self = C32::new(1.0, 0.0);
    const EPSILON: f64 = f32::EPSILON as f64;

    fn from_complex(c: C64) -> Option<Self> {
        Some(C32::new(c.re as f32, c.im as f32))
    }
    fn to_complex(self) -> C64 {
        C64::new(self.re as f64, self.im as f64)
    }
    fn from_real(x: f64) -> Self {
        C32::new(x as f32, 0.0)
    }
    fn conj(self) -> Self {
        C32::conj(&self)
    }
    fn norm_sqr(self) -> f64 {
        self.to_complex().norm_sqr()
    }

    #[inline]
    fn apply_pair(m: &[[Self; 2]; 2], lo: &mut [Self], hi: &mut [Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_c32_avx2(m, lo, hi) };
            return;
        }
        fallback_apply_pair(m, lo, hi);
    }

    #[inline]
    fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_c32_avx2(m, s) };
            return;
        }
        fallback_apply_quad(m, s);
    }

    #[inline]
    fn scale_slice(s: &mut [Self], f: Self) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_c32_avx2(s, f) };
            return;
        }
        s.iter_mut().for_each(|a| *a *= f);
    }

    #[inline]
    fn mul_slices(s: &mut [Self], factors: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::mul_slices_c32_avx2(s, factors) };
            return;
        }
        s.iter_mut().zip(factors).for_each(|(a, &f)| *a *= f);
    }

    #[inline]
    fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma()
            && (pattern.len() == 2
                || ((4..=simd::MAX_PATTERN).contains(&pattern.len())
                    && pattern.len().is_multiple_of(4)))
            && s.len().is_multiple_of(pattern.len())
        {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::scale_pattern_c32_avx2(s, pattern) };
            return;
        }
        fallback_scale_pattern(s, pattern);
    }

    #[inline]
    fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_pair_strided_c32_avx2(m, s, stride) };
            return;
        }
        fallback_apply_pair_strided(m, s, stride);
    }

    #[inline]
    fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
        #[cfg(target_arch = "x86_64")]
        if simd::avx2_fma() {
            // SAFETY: the CPU supports AVX2 and FMA.
            unsafe { simd::apply_quad_strided_c32_avx2(m, lo, hi, half) };
            return;
        }
        fallback_apply_quad_strided(m, lo, hi, half);
    }
}

#[inline]
fn fallback_apply_pair<T: Scalar>(m: &[[T; 2]; 2], lo: &mut [T], hi: &mut [T]) {
    for (a, b) in lo.iter_mut().zip(hi) {
        let (x, y) = (*a, *b);
        *a = m[0][0] * x + m[0][1] * y;
        *b = m[1][0] * x + m[1][1] * y;
    }
}

#[inline]
fn fallback_apply_quad<T: Scalar>(m: &[[T; 4]; 4], s: [&mut [T]; 4]) {
    let [s0, s1, s2, s3] = s;
    let quads = s0.iter_mut().zip(s1.iter_mut()).zip(s2.iter_mut()).zip(s3);
    for (((a0, a1), a2), a3) in quads {
        let (v0, v1, v2, v3) = (*a0, *a1, *a2, *a3);
        *a0 = m[0][0] * v0 + m[0][1] * v1 + m[0][2] * v2 + m[0][3] * v3;
        *a1 = m[1][0] * v0 + m[1][1] * v1 + m[1][2] * v2 + m[1][3] * v3;
        *a2 = m[2][0] * v0 + m[2][1] * v1 + m[2][2] * v2 + m[2][3] * v3;
        *a3 = m[3][0] * v0 + m[3][1] * v1 + m[3][2] * v2 + m[3][3] * v3;
    }
}

#[inline]
fn fallback_scale_pattern<T: Scalar>(s: &mut [T], pattern: &[T]) {
    for chunk in s.chunks_exact_mut(pattern.len()) {
        chunk.iter_mut().zip(pattern).for_each(|(a, &f)| *a *= f);
    }
}

#[inline]
fn fallback_apply_pair_strided<T: Scalar>(m: &[[T; 2]; 2], s: &mut [T], stride: usize) {
    for chunk in s.chunks_exact_mut(2 * stride) {
        let (lo, hi) = chunk.split_at_mut(stride);
        fallback_apply_pair(m, lo, hi);
    }
}

#[inline]
fn fallback_apply_quad_strided<T: Scalar>(
    m: &[[T; 4]; 4],
    lo: &mut [T],
    hi: &mut [T],
    half: usize,
) {
    let pairs = lo
        .chunks_exact_mut(2 * half)
        .zip(hi.chunks_exact_mut(2 * half));
    for (l, h) in pairs {
        let (s00, s01) = l.split_at_mut(half);
        let (s10, s11) = h.split_at_mut(half);
        fallback_apply_quad(m, [s00, s01, s10, s11]);
    }
}

/// Hand-vectorised AVX2+FMA kernels, chosen at run time.
#[cfg(target_arch = "x86_64")]
mod simd {
    use num_complex::{Complex32 as C32, Complex64 as C64};
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    /// Whether the CPU has AVX2 and FMA (checked once).
    #[inline]
    pub(super) fn avx2_fma() -> bool {
        static DETECTED: OnceLock<bool> = OnceLock::new();
        *DETECTED.get_or_init(|| {
            std::env::var_os("KETRS_NO_SIMD").is_none()
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
        })
    }

    /// The longest pattern `scale_pattern_*_avx2` takes.
    pub(super) const MAX_PATTERN: usize = 16;

    // -----------------------------------------------------------------------
    // Complex64 (2 amplitudes per __m256d)
    // -----------------------------------------------------------------------

    /// `m · x` for two complex doubles `x` in one register and `m` given as
    /// `(re, re, re, re)` and `(im, im, im, im)`:
    /// `(re·x_re − im·x_im, re·x_im + im·x_re)` by one `fmaddsub`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn cmul(re: __m256d, im: __m256d, x: __m256d) -> __m256d {
        let swapped = _mm256_permute_pd::<0b0101>(x);
        _mm256_fmaddsub_pd(re, x, _mm256_mul_pd(im, swapped))
    }

    /// Broadcast the low (`HIGH = false`) or high complex double of `v`
    /// to both 128-bit lanes.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn broadcast_pd<const HIGH: bool>(v: __m256d) -> __m256d {
        if HIGH {
            _mm256_permute2f128_pd::<0x11>(v, v)
        } else {
            _mm256_permute2f128_pd::<0x00>(v, v)
        }
    }

    /// `(a, b)` as a register's `(re, re, re, re)` and `(im, im, im, im)`
    /// parts, `a` in the low half: one column of a matrix applied to
    /// adjacent complex double amplitudes.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn column(a: C64, b: C64) -> (__m256d, __m256d) {
        (
            _mm256_setr_pd(a.re, a.re, b.re, b.re),
            _mm256_setr_pd(a.im, a.im, b.im, b.im),
        )
    }

    /// [`Scalar::apply_pair`](super::Scalar::apply_pair) for complex
    /// doubles, two amplitudes per instruction.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_avx2(m: &[[C64; 2]; 2], lo: &mut [C64], hi: &mut [C64]) {
        let n = lo.len().min(hi.len());
        let split = |c: C64| (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im));
        let ((r00, i00), (r01, i01)) = (split(m[0][0]), split(m[0][1]));
        let ((r10, i10), (r11, i11)) = (split(m[1][0]), split(m[1][1]));
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr().cast::<f64>(), hi.as_mut_ptr().cast::<f64>());
        let mut k = 0;
        if m.iter().flatten().all(|c| c.im == 0.0) {
            // Real matrices (Ry, H) need no cross terms: half the work.
            while k + 2 <= n {
                // SAFETY: k + 2 <= n, Complex64 is two f64s with no padding.
                unsafe {
                    let x = _mm256_loadu_pd(lo_ptr.add(2 * k));
                    let y = _mm256_loadu_pd(hi_ptr.add(2 * k));
                    let a = _mm256_fmadd_pd(r01, y, _mm256_mul_pd(r00, x));
                    let b = _mm256_fmadd_pd(r11, y, _mm256_mul_pd(r10, x));
                    _mm256_storeu_pd(lo_ptr.add(2 * k), a);
                    _mm256_storeu_pd(hi_ptr.add(2 * k), b);
                }
                k += 2;
            }
        } else if m[0][0].im == 0.0 && m[1][1].im == 0.0 && m[0][1].re == 0.0 && m[1][0].re == 0.0 {
            // Real diagonal, imaginary off-diagonal (Rx, Y): `i t · y` is
            // `(−t y_im, t y_re)`, the swapped pair times `(−t, t)`.
            let imaginary = |t: f64| _mm256_setr_pd(-t, t, -t, t);
            let (t01, t10) = (imaginary(m[0][1].im), imaginary(m[1][0].im));
            while k + 2 <= n {
                // SAFETY: as above.
                unsafe {
                    let x = _mm256_loadu_pd(lo_ptr.add(2 * k));
                    let y = _mm256_loadu_pd(hi_ptr.add(2 * k));
                    let (xs, ys) = (
                        _mm256_permute_pd::<0b0101>(x),
                        _mm256_permute_pd::<0b0101>(y),
                    );
                    let a = _mm256_fmadd_pd(t01, ys, _mm256_mul_pd(r00, x));
                    let b = _mm256_fmadd_pd(t10, xs, _mm256_mul_pd(r11, y));
                    _mm256_storeu_pd(lo_ptr.add(2 * k), a);
                    _mm256_storeu_pd(hi_ptr.add(2 * k), b);
                }
                k += 2;
            }
        } else {
            while k + 2 <= n {
                // SAFETY: as above.
                unsafe {
                    let x = _mm256_loadu_pd(lo_ptr.add(2 * k));
                    let y = _mm256_loadu_pd(hi_ptr.add(2 * k));
                    let a = _mm256_add_pd(cmul(r00, i00, x), cmul(r01, i01, y));
                    let b = _mm256_add_pd(cmul(r10, i10, x), cmul(r11, i11, y));
                    _mm256_storeu_pd(lo_ptr.add(2 * k), a);
                    _mm256_storeu_pd(hi_ptr.add(2 * k), b);
                }
                k += 2;
            }
        }
        for k in k..n {
            let (x, y) = (lo[k], hi[k]);
            lo[k] = m[0][0] * x + m[0][1] * y;
            hi[k] = m[1][0] * x + m[1][1] * y;
        }
    }

    /// Inner loop of [`apply_quad_avx2`] for a known `is_real` matrix.
    ///
    /// # Safety
    /// Every pointer in `ptrs` must be valid for `2 * n` `f64` elements and
    /// mutually non-aliasing; the CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_quad_c64_inner(
        m: &[[C64; 4]; 4],
        ptrs: [*mut f64; 4],
        n: usize,
        is_real: bool,
    ) {
        let mut k = 0;
        if is_real {
            while k + 2 <= n {
                // SAFETY: k + 2 <= n for every slice.
                unsafe {
                    let v = ptrs.map(|p| _mm256_loadu_pd(p.add(2 * k)));
                    for (r, row) in m.iter().enumerate() {
                        let mut acc = _mm256_mul_pd(_mm256_set1_pd(row[0].re), v[0]);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(row[1].re), v[1], acc);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(row[2].re), v[2], acc);
                        acc = _mm256_fmadd_pd(_mm256_set1_pd(row[3].re), v[3], acc);
                        _mm256_storeu_pd(ptrs[r].add(2 * k), acc);
                    }
                }
                k += 2;
            }
        } else {
            // Separate real/imag FMA chains + addsub: 9 FP ops/row instead of 11,
            // with matrix broadcasts from L1 inside the row loop to avoid spills.
            while k + 2 <= n {
                // SAFETY: k + 2 <= n for every slice.
                unsafe {
                    let v = ptrs.map(|p| _mm256_loadu_pd(p.add(2 * k)));
                    let vs = v.map(|x| _mm256_permute_pd::<0b0101>(x));
                    for (r, row) in m.iter().enumerate() {
                        let mut re = _mm256_mul_pd(_mm256_set1_pd(row[0].re), v[0]);
                        let mut im = _mm256_mul_pd(_mm256_set1_pd(row[0].im), vs[0]);
                        re = _mm256_fmadd_pd(_mm256_set1_pd(row[1].re), v[1], re);
                        im = _mm256_fmadd_pd(_mm256_set1_pd(row[1].im), vs[1], im);
                        re = _mm256_fmadd_pd(_mm256_set1_pd(row[2].re), v[2], re);
                        im = _mm256_fmadd_pd(_mm256_set1_pd(row[2].im), vs[2], im);
                        re = _mm256_fmadd_pd(_mm256_set1_pd(row[3].re), v[3], re);
                        im = _mm256_fmadd_pd(_mm256_set1_pd(row[3].im), vs[3], im);
                        _mm256_storeu_pd(ptrs[r].add(2 * k), _mm256_addsub_pd(re, im));
                    }
                }
                k += 2;
            }
        }
        // SAFETY: remaining indices are below every slice's length.
        unsafe {
            for k in k..n {
                let v = ptrs.map(|p| C64::new(*p.add(2 * k), *p.add(2 * k + 1)));
                for (r, p) in ptrs.iter().enumerate() {
                    let out = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                    *p.add(2 * k) = out.re;
                    *p.add(2 * k + 1) = out.im;
                }
            }
        }
    }

    /// [`Scalar::apply_quad`](super::Scalar::apply_quad) for complex
    /// doubles.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_avx2(m: &[[C64; 4]; 4], s: [&mut [C64]; 4]) {
        let n = s.iter().map(|x| x.len()).min().unwrap_or(0);
        let ptrs = s.map(|x| x.as_mut_ptr().cast::<f64>());
        let is_real = m.iter().flatten().all(|c| c.im == 0.0);
        // SAFETY: slice pointers are valid for 2 * n f64s and disjoint.
        unsafe { apply_quad_c64_inner(m, ptrs, n, is_real) };
    }

    /// [`Scalar::scale_slice`](super::Scalar::scale_slice) for complex
    /// doubles.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_avx2(s: &mut [C64], f: C64) {
        let (re, im) = (_mm256_set1_pd(f.re), _mm256_set1_pd(f.im));
        let n = s.len();
        let ptr = s.as_mut_ptr().cast::<f64>();
        let mut k = 0;
        if f.im == 0.0 {
            while k + 2 <= n {
                // SAFETY: k + 2 <= n.
                unsafe {
                    let x = _mm256_loadu_pd(ptr.add(2 * k));
                    _mm256_storeu_pd(ptr.add(2 * k), _mm256_mul_pd(re, x));
                }
                k += 2;
            }
        } else {
            while k + 2 <= n {
                // SAFETY: k + 2 <= n.
                unsafe {
                    let x = _mm256_loadu_pd(ptr.add(2 * k));
                    _mm256_storeu_pd(ptr.add(2 * k), cmul(re, im, x));
                }
                k += 2;
            }
        }
        for a in &mut s[k..] {
            *a *= f;
        }
    }

    /// [`Scalar::mul_slices`](super::Scalar::mul_slices) for complex
    /// doubles.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mul_slices_avx2(s: &mut [C64], factors: &[C64]) {
        let n = s.len().min(factors.len());
        let (ptr, f_ptr) = (s.as_mut_ptr().cast::<f64>(), factors.as_ptr().cast::<f64>());
        let mut k = 0;
        while k + 2 <= n {
            // SAFETY: k + 2 <= n for both slices.
            unsafe {
                let f = _mm256_loadu_pd(f_ptr.add(2 * k));
                let (re, im) = (_mm256_movedup_pd(f), _mm256_permute_pd::<0b1111>(f));
                let x = _mm256_loadu_pd(ptr.add(2 * k));
                _mm256_storeu_pd(ptr.add(2 * k), cmul(re, im, x));
            }
            k += 2;
        }
        for (a, &f) in s[k..n].iter_mut().zip(&factors[k..n]) {
            *a *= f;
        }
    }

    /// [`Scalar::scale_pattern`](super::Scalar::scale_pattern) for complex
    /// doubles, with an even pattern of at most `MAX_PATTERN` factors held
    /// in registers and identity `(1, 1)` pairs skipped.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_pattern_avx2(s: &mut [C64], pattern: &[C64]) {
        let len = pattern.len();
        assert!(len.is_multiple_of(2) && len <= MAX_PATTERN && s.len().is_multiple_of(len));
        let mut active = [(0usize, _mm256_setzero_pd(), _mm256_setzero_pd()); MAX_PATTERN / 2];
        let mut n_active = 0;
        for j in 0..len / 2 {
            let (a, b) = (pattern[2 * j], pattern[2 * j + 1]);
            if a == C64::new(1.0, 0.0) && b == C64::new(1.0, 0.0) {
                continue;
            }
            let (re, im) = column(a, b);
            active[n_active] = (2 * j, re, im);
            n_active += 1;
        }
        if n_active == 0 {
            return;
        }
        let ptr = s.as_mut_ptr().cast::<f64>();
        for chunk in 0..s.len() / len {
            let base = chunk * len;
            for &(off, re, im) in &active[..n_active] {
                // SAFETY: amplitudes base + off and the next are in bounds,
                // as len divides s.len().
                unsafe {
                    let p = ptr.add(2 * (base + off));
                    _mm256_storeu_pd(p, cmul(re, im, _mm256_loadu_pd(p)));
                }
            }
        }
    }

    /// [`Scalar::apply_pair_strided`](super::Scalar::apply_pair_strided)
    /// for complex doubles. At stride 1 each pair fills one register.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_strided_avx2(m: &[[C64; 2]; 2], s: &mut [C64], stride: usize) {
        let is_real = m.iter().flatten().all(|c| c.im == 0.0);
        if stride > 1 {
            let split = |c: C64| (_mm256_set1_pd(c.re), _mm256_set1_pd(c.im));
            let ((r00, i00), (r01, i01)) = (split(m[0][0]), split(m[0][1]));
            let ((r10, i10), (r11, i11)) = (split(m[1][0]), split(m[1][1]));
            if is_real {
                for chunk in s.chunks_exact_mut(2 * stride) {
                    let (lo, hi) = chunk.split_at_mut(stride);
                    let (lo_ptr, hi_ptr) =
                        (lo.as_mut_ptr().cast::<f64>(), hi.as_mut_ptr().cast::<f64>());
                    let mut k = 0;
                    while k + 2 <= stride {
                        // SAFETY: k + 2 <= stride.
                        unsafe {
                            let x = _mm256_loadu_pd(lo_ptr.add(2 * k));
                            let y = _mm256_loadu_pd(hi_ptr.add(2 * k));
                            _mm256_storeu_pd(
                                lo_ptr.add(2 * k),
                                _mm256_fmadd_pd(r01, y, _mm256_mul_pd(r00, x)),
                            );
                            _mm256_storeu_pd(
                                hi_ptr.add(2 * k),
                                _mm256_fmadd_pd(r11, y, _mm256_mul_pd(r10, x)),
                            );
                        }
                        k += 2;
                    }
                    for k in k..stride {
                        let (x, y) = (lo[k], hi[k]);
                        lo[k] = m[0][0] * x + m[0][1] * y;
                        hi[k] = m[1][0] * x + m[1][1] * y;
                    }
                }
            } else if m[0][0].im == 0.0
                && m[1][1].im == 0.0
                && m[0][1].re == 0.0
                && m[1][0].re == 0.0
            {
                let imaginary = |t: f64| _mm256_setr_pd(-t, t, -t, t);
                let (t01, t10) = (imaginary(m[0][1].im), imaginary(m[1][0].im));
                for chunk in s.chunks_exact_mut(2 * stride) {
                    let (lo, hi) = chunk.split_at_mut(stride);
                    let (lo_ptr, hi_ptr) =
                        (lo.as_mut_ptr().cast::<f64>(), hi.as_mut_ptr().cast::<f64>());
                    let mut k = 0;
                    while k + 2 <= stride {
                        // SAFETY: k + 2 <= stride.
                        unsafe {
                            let x = _mm256_loadu_pd(lo_ptr.add(2 * k));
                            let y = _mm256_loadu_pd(hi_ptr.add(2 * k));
                            let (xs, ys) = (
                                _mm256_permute_pd::<0b0101>(x),
                                _mm256_permute_pd::<0b0101>(y),
                            );
                            _mm256_storeu_pd(
                                lo_ptr.add(2 * k),
                                _mm256_fmadd_pd(t01, ys, _mm256_mul_pd(r00, x)),
                            );
                            _mm256_storeu_pd(
                                hi_ptr.add(2 * k),
                                _mm256_fmadd_pd(t10, xs, _mm256_mul_pd(r11, y)),
                            );
                        }
                        k += 2;
                    }
                    for k in k..stride {
                        let (x, y) = (lo[k], hi[k]);
                        lo[k] = m[0][0] * x + m[0][1] * y;
                        hi[k] = m[1][0] * x + m[1][1] * y;
                    }
                }
            } else {
                for chunk in s.chunks_exact_mut(2 * stride) {
                    let (lo, hi) = chunk.split_at_mut(stride);
                    let (lo_ptr, hi_ptr) =
                        (lo.as_mut_ptr().cast::<f64>(), hi.as_mut_ptr().cast::<f64>());
                    let mut k = 0;
                    while k + 2 <= stride {
                        // SAFETY: k + 2 <= stride.
                        unsafe {
                            let x = _mm256_loadu_pd(lo_ptr.add(2 * k));
                            let y = _mm256_loadu_pd(hi_ptr.add(2 * k));
                            _mm256_storeu_pd(
                                lo_ptr.add(2 * k),
                                _mm256_add_pd(cmul(r00, i00, x), cmul(r01, i01, y)),
                            );
                            _mm256_storeu_pd(
                                hi_ptr.add(2 * k),
                                _mm256_add_pd(cmul(r10, i10, x), cmul(r11, i11, y)),
                            );
                        }
                        k += 2;
                    }
                    for k in k..stride {
                        let (x, y) = (lo[k], hi[k]);
                        lo[k] = m[0][0] * x + m[0][1] * y;
                        hi[k] = m[1][0] * x + m[1][1] * y;
                    }
                }
            }
            return;
        }
        let (c0, c1) = (column(m[0][0], m[1][0]), column(m[0][1], m[1][1]));
        let ptr = s.as_mut_ptr().cast::<f64>();
        if is_real {
            for k in 0..s.len() / 2 {
                // SAFETY: amplitudes 2k and 2k + 1 are in bounds.
                unsafe {
                    let v = _mm256_loadu_pd(ptr.add(4 * k));
                    let (x, y) = (broadcast_pd::<false>(v), broadcast_pd::<true>(v));
                    let out = _mm256_fmadd_pd(c1.0, y, _mm256_mul_pd(c0.0, x));
                    _mm256_storeu_pd(ptr.add(4 * k), out);
                }
            }
        } else {
            for k in 0..s.len() / 2 {
                // SAFETY: amplitudes 2k and 2k + 1 are in bounds.
                unsafe {
                    let v = _mm256_loadu_pd(ptr.add(4 * k));
                    let vs = _mm256_permute_pd::<0b0101>(v);
                    let (x, y) = (broadcast_pd::<false>(v), broadcast_pd::<true>(v));
                    let (xs, ys) = (broadcast_pd::<false>(vs), broadcast_pd::<true>(vs));
                    let re = _mm256_fmadd_pd(c1.0, y, _mm256_mul_pd(c0.0, x));
                    let im = _mm256_fmadd_pd(c1.1, ys, _mm256_mul_pd(c0.1, xs));
                    _mm256_storeu_pd(ptr.add(4 * k), _mm256_addsub_pd(re, im));
                }
            }
        }
    }

    /// [`Scalar::apply_quad_strided`](super::Scalar::apply_quad_strided)
    /// for complex doubles. At `half = 1` each half of a quad fills one
    /// register.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_strided_avx2(
        m: &[[C64; 4]; 4],
        lo: &mut [C64],
        hi: &mut [C64],
        half: usize,
    ) {
        let is_real = m.iter().flatten().all(|c| c.im == 0.0);
        if half > 1 {
            let pairs = lo
                .chunks_exact_mut(2 * half)
                .zip(hi.chunks_exact_mut(2 * half));
            for (l, h) in pairs {
                let (s00, s01) = l.split_at_mut(half);
                let (s10, s11) = h.split_at_mut(half);
                let ptrs = [s00, s01, s10, s11].map(|x| x.as_mut_ptr().cast::<f64>());
                // SAFETY: each quarter has length `half` and is disjoint.
                unsafe { apply_quad_c64_inner(m, ptrs, half, is_real) };
            }
            return;
        }
        let n = lo.len().min(hi.len()) / 2;
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr().cast::<f64>(), hi.as_mut_ptr().cast::<f64>());
        if is_real {
            let top: [__m256d; 4] = std::array::from_fn(|c| {
                _mm256_setr_pd(m[0][c].re, m[0][c].re, m[1][c].re, m[1][c].re)
            });
            let bot: [__m256d; 4] = std::array::from_fn(|c| {
                _mm256_setr_pd(m[2][c].re, m[2][c].re, m[3][c].re, m[3][c].re)
            });
            for k in 0..n {
                // SAFETY: amplitudes 2k and 2k + 1 of both slices are in bounds.
                unsafe {
                    let (l, h) = (
                        _mm256_loadu_pd(lo_ptr.add(4 * k)),
                        _mm256_loadu_pd(hi_ptr.add(4 * k)),
                    );
                    let v = [
                        broadcast_pd::<false>(l),
                        broadcast_pd::<true>(l),
                        broadcast_pd::<false>(h),
                        broadcast_pd::<true>(h),
                    ];
                    let lo_out = _mm256_fmadd_pd(
                        top[3],
                        v[3],
                        _mm256_fmadd_pd(
                            top[2],
                            v[2],
                            _mm256_fmadd_pd(top[1], v[1], _mm256_mul_pd(top[0], v[0])),
                        ),
                    );
                    let hi_out = _mm256_fmadd_pd(
                        bot[3],
                        v[3],
                        _mm256_fmadd_pd(
                            bot[2],
                            v[2],
                            _mm256_fmadd_pd(bot[1], v[1], _mm256_mul_pd(bot[0], v[0])),
                        ),
                    );
                    _mm256_storeu_pd(lo_ptr.add(4 * k), lo_out);
                    _mm256_storeu_pd(hi_ptr.add(4 * k), hi_out);
                }
            }
        } else {
            // Keep pre-packed columns in L1 stack arrays to avoid spilling 16 YMM registers.
            let top_re: [[f64; 4]; 4] =
                std::array::from_fn(|c| [m[0][c].re, m[0][c].re, m[1][c].re, m[1][c].re]);
            let top_im: [[f64; 4]; 4] =
                std::array::from_fn(|c| [m[0][c].im, m[0][c].im, m[1][c].im, m[1][c].im]);
            let bot_re: [[f64; 4]; 4] =
                std::array::from_fn(|c| [m[2][c].re, m[2][c].re, m[3][c].re, m[3][c].re]);
            let bot_im: [[f64; 4]; 4] =
                std::array::from_fn(|c| [m[2][c].im, m[2][c].im, m[3][c].im, m[3][c].im]);
            for k in 0..n {
                // SAFETY: amplitudes 2k and 2k + 1 of both slices are in bounds.
                unsafe {
                    let (l, h) = (
                        _mm256_loadu_pd(lo_ptr.add(4 * k)),
                        _mm256_loadu_pd(hi_ptr.add(4 * k)),
                    );
                    let (ls, hs) = (
                        _mm256_permute_pd::<0b0101>(l),
                        _mm256_permute_pd::<0b0101>(h),
                    );
                    let v = [
                        broadcast_pd::<false>(l),
                        broadcast_pd::<true>(l),
                        broadcast_pd::<false>(h),
                        broadcast_pd::<true>(h),
                    ];
                    let vs = [
                        broadcast_pd::<false>(ls),
                        broadcast_pd::<true>(ls),
                        broadcast_pd::<false>(hs),
                        broadcast_pd::<true>(hs),
                    ];
                    let mut re = _mm256_mul_pd(_mm256_loadu_pd(top_re[0].as_ptr()), v[0]);
                    let mut im = _mm256_mul_pd(_mm256_loadu_pd(top_im[0].as_ptr()), vs[0]);
                    for c in 1..4 {
                        re = _mm256_fmadd_pd(_mm256_loadu_pd(top_re[c].as_ptr()), v[c], re);
                        im = _mm256_fmadd_pd(_mm256_loadu_pd(top_im[c].as_ptr()), vs[c], im);
                    }
                    _mm256_storeu_pd(lo_ptr.add(4 * k), _mm256_addsub_pd(re, im));

                    let mut re = _mm256_mul_pd(_mm256_loadu_pd(bot_re[0].as_ptr()), v[0]);
                    let mut im = _mm256_mul_pd(_mm256_loadu_pd(bot_im[0].as_ptr()), vs[0]);
                    for c in 1..4 {
                        re = _mm256_fmadd_pd(_mm256_loadu_pd(bot_re[c].as_ptr()), v[c], re);
                        im = _mm256_fmadd_pd(_mm256_loadu_pd(bot_im[c].as_ptr()), vs[c], im);
                    }
                    _mm256_storeu_pd(hi_ptr.add(4 * k), _mm256_addsub_pd(re, im));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // f64 (4 amplitudes per __m256d)
    // -----------------------------------------------------------------------

    /// [`Scalar::apply_pair`](super::Scalar::apply_pair) for `f64`, four
    /// amplitudes per instruction.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_f64_avx2(m: &[[f64; 2]; 2], lo: &mut [f64], hi: &mut [f64]) {
        let n = lo.len().min(hi.len());
        let (m00, m01) = (_mm256_set1_pd(m[0][0]), _mm256_set1_pd(m[0][1]));
        let (m10, m11) = (_mm256_set1_pd(m[1][0]), _mm256_set1_pd(m[1][1]));
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr(), hi.as_mut_ptr());
        let mut k = 0;
        while k + 4 <= n {
            // SAFETY: k + 4 <= n for both slices.
            unsafe {
                let x = _mm256_loadu_pd(lo_ptr.add(k));
                let y = _mm256_loadu_pd(hi_ptr.add(k));
                _mm256_storeu_pd(
                    lo_ptr.add(k),
                    _mm256_fmadd_pd(m01, y, _mm256_mul_pd(m00, x)),
                );
                _mm256_storeu_pd(
                    hi_ptr.add(k),
                    _mm256_fmadd_pd(m11, y, _mm256_mul_pd(m10, x)),
                );
            }
            k += 4;
        }
        for k in k..n {
            let (x, y) = (lo[k], hi[k]);
            lo[k] = m[0][0] * x + m[0][1] * y;
            hi[k] = m[1][0] * x + m[1][1] * y;
        }
    }

    /// Inner loop of [`apply_quad_f64_avx2`].
    ///
    /// # Safety
    /// Every pointer in `ptrs` must be valid for `n` `f64` elements and
    /// mutually non-aliasing; the CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_quad_f64_inner(m: &[[f64; 4]; 4], ptrs: [*mut f64; 4], n: usize) {
        let mut k = 0;
        while k + 4 <= n {
            // SAFETY: k + 4 <= n for every slice.
            unsafe {
                let v = ptrs.map(|p| _mm256_loadu_pd(p.add(k)));
                for (r, row) in m.iter().enumerate() {
                    let mut acc = _mm256_mul_pd(_mm256_set1_pd(row[0]), v[0]);
                    acc = _mm256_fmadd_pd(_mm256_set1_pd(row[1]), v[1], acc);
                    acc = _mm256_fmadd_pd(_mm256_set1_pd(row[2]), v[2], acc);
                    acc = _mm256_fmadd_pd(_mm256_set1_pd(row[3]), v[3], acc);
                    _mm256_storeu_pd(ptrs[r].add(k), acc);
                }
            }
            k += 4;
        }
        // SAFETY: remaining indices are below every slice's length.
        unsafe {
            for k in k..n {
                let v = ptrs.map(|p| *p.add(k));
                for (r, p) in ptrs.iter().enumerate() {
                    *p.add(k) = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                }
            }
        }
    }

    /// [`Scalar::apply_quad`](super::Scalar::apply_quad) for `f64`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_f64_avx2(m: &[[f64; 4]; 4], s: [&mut [f64]; 4]) {
        let n = s.iter().map(|x| x.len()).min().unwrap_or(0);
        let ptrs = s.map(|x| x.as_mut_ptr());
        // SAFETY: slice pointers are valid for n f64s and disjoint.
        unsafe { apply_quad_f64_inner(m, ptrs, n) };
    }

    /// [`Scalar::scale_slice`](super::Scalar::scale_slice) for `f64`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_f64_avx2(s: &mut [f64], f: f64) {
        let vf = _mm256_set1_pd(f);
        let n = s.len();
        let ptr = s.as_mut_ptr();
        let mut k = 0;
        while k + 4 <= n {
            // SAFETY: k + 4 <= n.
            unsafe {
                let p = ptr.add(k);
                _mm256_storeu_pd(p, _mm256_mul_pd(vf, _mm256_loadu_pd(p)));
            }
            k += 4;
        }
        for a in &mut s[k..] {
            *a *= f;
        }
    }

    /// [`Scalar::mul_slices`](super::Scalar::mul_slices) for `f64`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mul_slices_f64_avx2(s: &mut [f64], factors: &[f64]) {
        let n = s.len().min(factors.len());
        let (ptr, f_ptr) = (s.as_mut_ptr(), factors.as_ptr());
        let mut k = 0;
        while k + 4 <= n {
            // SAFETY: k + 4 <= n for both slices.
            unsafe {
                let p = ptr.add(k);
                _mm256_storeu_pd(
                    p,
                    _mm256_mul_pd(_mm256_loadu_pd(p), _mm256_loadu_pd(f_ptr.add(k))),
                );
            }
            k += 4;
        }
        for (a, &f) in s[k..n].iter_mut().zip(&factors[k..n]) {
            *a *= f;
        }
    }

    /// [`Scalar::scale_pattern`](super::Scalar::scale_pattern) for `f64`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_pattern_f64_avx2(s: &mut [f64], pattern: &[f64]) {
        let len = pattern.len();
        let n = s.len();
        let ptr = s.as_mut_ptr();
        if len == 2 {
            let (a, b) = (pattern[0], pattern[1]);
            if a == 1.0 && b == 1.0 {
                return;
            }
            let vf = _mm256_setr_pd(a, b, a, b);
            let mut k = 0;
            while k + 4 <= n {
                // SAFETY: k + 4 <= n.
                unsafe {
                    let p = ptr.add(k);
                    _mm256_storeu_pd(p, _mm256_mul_pd(vf, _mm256_loadu_pd(p)));
                }
                k += 4;
            }
            for chunk in s[k..].as_chunks_mut::<2>().0 {
                chunk[0] *= a;
                chunk[1] *= b;
            }
            return;
        }
        assert!(len.is_multiple_of(4) && len <= MAX_PATTERN && n.is_multiple_of(len));
        let mut active = [(0usize, _mm256_setzero_pd()); MAX_PATTERN / 4];
        let mut n_active = 0;
        for j in 0..len / 4 {
            let slice = &pattern[4 * j..4 * j + 4];
            if slice == [1.0; 4] {
                continue;
            }
            // SAFETY: slice has length 4.
            let vf = unsafe { _mm256_loadu_pd(slice.as_ptr()) };
            active[n_active] = (4 * j, vf);
            n_active += 1;
        }
        if n_active == 0 {
            return;
        }
        for chunk in 0..n / len {
            let base = chunk * len;
            for &(off, vf) in &active[..n_active] {
                // SAFETY: base + off + 4 <= n.
                unsafe {
                    let p = ptr.add(base + off);
                    _mm256_storeu_pd(p, _mm256_mul_pd(vf, _mm256_loadu_pd(p)));
                }
            }
        }
    }

    /// [`Scalar::apply_pair_strided`](super::Scalar::apply_pair_strided)
    /// for `f64`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_strided_f64_avx2(
        m: &[[f64; 2]; 2],
        s: &mut [f64],
        stride: usize,
    ) {
        let n = s.len();
        let ptr = s.as_mut_ptr();
        if stride == 1 {
            let c0 = _mm256_setr_pd(m[0][0], m[1][0], m[0][0], m[1][0]);
            let c1 = _mm256_setr_pd(m[0][1], m[1][1], m[0][1], m[1][1]);
            let mut k = 0;
            while k + 4 <= n {
                // SAFETY: k + 4 <= n.
                unsafe {
                    let v = _mm256_loadu_pd(ptr.add(k));
                    let x = _mm256_movedup_pd(v);
                    let y = _mm256_permute_pd::<0b1111>(v);
                    _mm256_storeu_pd(ptr.add(k), _mm256_fmadd_pd(c1, y, _mm256_mul_pd(c0, x)));
                }
                k += 4;
            }
            while k + 2 <= n {
                let (x, y) = (s[k], s[k + 1]);
                s[k] = m[0][0] * x + m[0][1] * y;
                s[k + 1] = m[1][0] * x + m[1][1] * y;
                k += 2;
            }
            return;
        }
        if stride == 2 {
            let c0 = _mm256_setr_pd(m[0][0], m[0][0], m[1][0], m[1][0]);
            let c1 = _mm256_setr_pd(m[0][1], m[0][1], m[1][1], m[1][1]);
            for k in 0..n / 4 {
                // SAFETY: 4k + 4 <= n.
                unsafe {
                    let v = _mm256_loadu_pd(ptr.add(4 * k));
                    let x = broadcast_pd::<false>(v);
                    let y = broadcast_pd::<true>(v);
                    _mm256_storeu_pd(ptr.add(4 * k), _mm256_fmadd_pd(c1, y, _mm256_mul_pd(c0, x)));
                }
            }
            return;
        }
        let (m00, m01) = (_mm256_set1_pd(m[0][0]), _mm256_set1_pd(m[0][1]));
        let (m10, m11) = (_mm256_set1_pd(m[1][0]), _mm256_set1_pd(m[1][1]));
        for chunk in s.chunks_exact_mut(2 * stride) {
            let (lo, hi) = chunk.split_at_mut(stride);
            let (lo_ptr, hi_ptr) = (lo.as_mut_ptr(), hi.as_mut_ptr());
            let mut k = 0;
            while k + 4 <= stride {
                // SAFETY: k + 4 <= stride.
                unsafe {
                    let x = _mm256_loadu_pd(lo_ptr.add(k));
                    let y = _mm256_loadu_pd(hi_ptr.add(k));
                    _mm256_storeu_pd(
                        lo_ptr.add(k),
                        _mm256_fmadd_pd(m01, y, _mm256_mul_pd(m00, x)),
                    );
                    _mm256_storeu_pd(
                        hi_ptr.add(k),
                        _mm256_fmadd_pd(m11, y, _mm256_mul_pd(m10, x)),
                    );
                }
                k += 4;
            }
            for k in k..stride {
                let (x, y) = (lo[k], hi[k]);
                lo[k] = m[0][0] * x + m[0][1] * y;
                hi[k] = m[1][0] * x + m[1][1] * y;
            }
        }
    }

    /// [`Scalar::apply_quad_strided`](super::Scalar::apply_quad_strided)
    /// for `f64`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_strided_f64_avx2(
        m: &[[f64; 4]; 4],
        lo: &mut [f64],
        hi: &mut [f64],
        half: usize,
    ) {
        let n = lo.len().min(hi.len());
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr(), hi.as_mut_ptr());
        if half == 1 {
            let top: [__m256d; 4] =
                std::array::from_fn(|c| _mm256_setr_pd(m[0][c], m[1][c], m[0][c], m[1][c]));
            let bot: [__m256d; 4] =
                std::array::from_fn(|c| _mm256_setr_pd(m[2][c], m[3][c], m[2][c], m[3][c]));
            let mut k = 0;
            while k + 4 <= n {
                // SAFETY: k + 4 <= n for both slices.
                unsafe {
                    let l = _mm256_loadu_pd(lo_ptr.add(k));
                    let h = _mm256_loadu_pd(hi_ptr.add(k));
                    let v = [
                        _mm256_movedup_pd(l),
                        _mm256_permute_pd::<0b1111>(l),
                        _mm256_movedup_pd(h),
                        _mm256_permute_pd::<0b1111>(h),
                    ];
                    let lo_out = _mm256_fmadd_pd(
                        top[3],
                        v[3],
                        _mm256_fmadd_pd(
                            top[2],
                            v[2],
                            _mm256_fmadd_pd(top[1], v[1], _mm256_mul_pd(top[0], v[0])),
                        ),
                    );
                    let hi_out = _mm256_fmadd_pd(
                        bot[3],
                        v[3],
                        _mm256_fmadd_pd(
                            bot[2],
                            v[2],
                            _mm256_fmadd_pd(bot[1], v[1], _mm256_mul_pd(bot[0], v[0])),
                        ),
                    );
                    _mm256_storeu_pd(lo_ptr.add(k), lo_out);
                    _mm256_storeu_pd(hi_ptr.add(k), hi_out);
                }
                k += 4;
            }
            while k + 2 <= n {
                let v = [lo[k], lo[k + 1], hi[k], hi[k + 1]];
                let row =
                    |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                (lo[k], lo[k + 1], hi[k], hi[k + 1]) = (row(0), row(1), row(2), row(3));
                k += 2;
            }
            return;
        }
        if half == 2 {
            let top: [__m256d; 4] =
                std::array::from_fn(|c| _mm256_setr_pd(m[0][c], m[0][c], m[1][c], m[1][c]));
            let bot: [__m256d; 4] =
                std::array::from_fn(|c| _mm256_setr_pd(m[2][c], m[2][c], m[3][c], m[3][c]));
            for k in 0..n / 4 {
                // SAFETY: 4k + 4 <= n for both slices.
                unsafe {
                    let l = _mm256_loadu_pd(lo_ptr.add(4 * k));
                    let h = _mm256_loadu_pd(hi_ptr.add(4 * k));
                    let v = [
                        broadcast_pd::<false>(l),
                        broadcast_pd::<true>(l),
                        broadcast_pd::<false>(h),
                        broadcast_pd::<true>(h),
                    ];
                    let lo_out = _mm256_fmadd_pd(
                        top[3],
                        v[3],
                        _mm256_fmadd_pd(
                            top[2],
                            v[2],
                            _mm256_fmadd_pd(top[1], v[1], _mm256_mul_pd(top[0], v[0])),
                        ),
                    );
                    let hi_out = _mm256_fmadd_pd(
                        bot[3],
                        v[3],
                        _mm256_fmadd_pd(
                            bot[2],
                            v[2],
                            _mm256_fmadd_pd(bot[1], v[1], _mm256_mul_pd(bot[0], v[0])),
                        ),
                    );
                    _mm256_storeu_pd(lo_ptr.add(4 * k), lo_out);
                    _mm256_storeu_pd(hi_ptr.add(4 * k), hi_out);
                }
            }
            return;
        }
        let pairs = lo
            .chunks_exact_mut(2 * half)
            .zip(hi.chunks_exact_mut(2 * half));
        for (l, h) in pairs {
            let (s00, s01) = l.split_at_mut(half);
            let (s10, s11) = h.split_at_mut(half);
            let ptrs = [s00, s01, s10, s11].map(|x| x.as_mut_ptr());
            // SAFETY: each quarter has length `half` and is disjoint.
            unsafe { apply_quad_f64_inner(m, ptrs, half) };
        }
    }

    // -----------------------------------------------------------------------
    // Complex32 (4 amplitudes per __m256)
    // -----------------------------------------------------------------------

    /// `m · x` for four complex floats `x` in one register.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn cmul_ps(re: __m256, im: __m256, x: __m256) -> __m256 {
        let swapped = _mm256_permute_ps::<0xB1>(x);
        _mm256_fmaddsub_ps(re, x, _mm256_mul_ps(im, swapped))
    }

    /// Broadcast the low (`HIGH = false`) or high 128-bit lane of `v`.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn broadcast_ps<const HIGH: bool>(v: __m256) -> __m256 {
        if HIGH {
            _mm256_permute2f128_ps::<0x11>(v, v)
        } else {
            _mm256_permute2f128_ps::<0x00>(v, v)
        }
    }

    /// [`Scalar::apply_pair`](super::Scalar::apply_pair) for complex floats,
    /// four amplitudes per instruction.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_c32_avx2(m: &[[C32; 2]; 2], lo: &mut [C32], hi: &mut [C32]) {
        let n = lo.len().min(hi.len());
        let split = |c: C32| (_mm256_set1_ps(c.re), _mm256_set1_ps(c.im));
        let ((r00, i00), (r01, i01)) = (split(m[0][0]), split(m[0][1]));
        let ((r10, i10), (r11, i11)) = (split(m[1][0]), split(m[1][1]));
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr().cast::<f32>(), hi.as_mut_ptr().cast::<f32>());
        let mut k = 0;
        if m.iter().flatten().all(|c| c.im == 0.0) {
            while k + 4 <= n {
                // SAFETY: k + 4 <= n, Complex32 is two f32s with no padding.
                unsafe {
                    let x = _mm256_loadu_ps(lo_ptr.add(2 * k));
                    let y = _mm256_loadu_ps(hi_ptr.add(2 * k));
                    _mm256_storeu_ps(
                        lo_ptr.add(2 * k),
                        _mm256_fmadd_ps(r01, y, _mm256_mul_ps(r00, x)),
                    );
                    _mm256_storeu_ps(
                        hi_ptr.add(2 * k),
                        _mm256_fmadd_ps(r11, y, _mm256_mul_ps(r10, x)),
                    );
                }
                k += 4;
            }
        } else if m[0][0].im == 0.0 && m[1][1].im == 0.0 && m[0][1].re == 0.0 && m[1][0].re == 0.0 {
            let imaginary = |t: f32| _mm256_setr_ps(-t, t, -t, t, -t, t, -t, t);
            let (t01, t10) = (imaginary(m[0][1].im), imaginary(m[1][0].im));
            while k + 4 <= n {
                // SAFETY: as above.
                unsafe {
                    let x = _mm256_loadu_ps(lo_ptr.add(2 * k));
                    let y = _mm256_loadu_ps(hi_ptr.add(2 * k));
                    let (xs, ys) = (_mm256_permute_ps::<0xB1>(x), _mm256_permute_ps::<0xB1>(y));
                    _mm256_storeu_ps(
                        lo_ptr.add(2 * k),
                        _mm256_fmadd_ps(t01, ys, _mm256_mul_ps(r00, x)),
                    );
                    _mm256_storeu_ps(
                        hi_ptr.add(2 * k),
                        _mm256_fmadd_ps(t10, xs, _mm256_mul_ps(r11, y)),
                    );
                }
                k += 4;
            }
        } else {
            while k + 4 <= n {
                // SAFETY: as above.
                unsafe {
                    let x = _mm256_loadu_ps(lo_ptr.add(2 * k));
                    let y = _mm256_loadu_ps(hi_ptr.add(2 * k));
                    _mm256_storeu_ps(
                        lo_ptr.add(2 * k),
                        _mm256_add_ps(cmul_ps(r00, i00, x), cmul_ps(r01, i01, y)),
                    );
                    _mm256_storeu_ps(
                        hi_ptr.add(2 * k),
                        _mm256_add_ps(cmul_ps(r10, i10, x), cmul_ps(r11, i11, y)),
                    );
                }
                k += 4;
            }
        }
        for k in k..n {
            let (x, y) = (lo[k], hi[k]);
            lo[k] = m[0][0] * x + m[0][1] * y;
            hi[k] = m[1][0] * x + m[1][1] * y;
        }
    }

    /// Inner loop of [`apply_quad_c32_avx2`].
    ///
    /// # Safety
    /// Every pointer in `ptrs` must be valid for `2 * n` `f32` elements and
    /// mutually non-aliasing; the CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_quad_c32_inner(
        m: &[[C32; 4]; 4],
        ptrs: [*mut f32; 4],
        n: usize,
        is_real: bool,
    ) {
        let mut k = 0;
        if is_real {
            while k + 4 <= n {
                // SAFETY: k + 4 <= n for every slice.
                unsafe {
                    let v = ptrs.map(|p| _mm256_loadu_ps(p.add(2 * k)));
                    for (r, row) in m.iter().enumerate() {
                        let mut acc = _mm256_mul_ps(_mm256_set1_ps(row[0].re), v[0]);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(row[1].re), v[1], acc);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(row[2].re), v[2], acc);
                        acc = _mm256_fmadd_ps(_mm256_set1_ps(row[3].re), v[3], acc);
                        _mm256_storeu_ps(ptrs[r].add(2 * k), acc);
                    }
                }
                k += 4;
            }
        } else {
            while k + 4 <= n {
                // SAFETY: k + 4 <= n for every slice.
                unsafe {
                    let v = ptrs.map(|p| _mm256_loadu_ps(p.add(2 * k)));
                    let vs = v.map(|x| _mm256_permute_ps::<0xB1>(x));
                    for (r, row) in m.iter().enumerate() {
                        let mut re = _mm256_mul_ps(_mm256_set1_ps(row[0].re), v[0]);
                        let mut im = _mm256_mul_ps(_mm256_set1_ps(row[0].im), vs[0]);
                        re = _mm256_fmadd_ps(_mm256_set1_ps(row[1].re), v[1], re);
                        im = _mm256_fmadd_ps(_mm256_set1_ps(row[1].im), vs[1], im);
                        re = _mm256_fmadd_ps(_mm256_set1_ps(row[2].re), v[2], re);
                        im = _mm256_fmadd_ps(_mm256_set1_ps(row[2].im), vs[2], im);
                        re = _mm256_fmadd_ps(_mm256_set1_ps(row[3].re), v[3], re);
                        im = _mm256_fmadd_ps(_mm256_set1_ps(row[3].im), vs[3], im);
                        _mm256_storeu_ps(ptrs[r].add(2 * k), _mm256_addsub_ps(re, im));
                    }
                }
                k += 4;
            }
        }
        // SAFETY: remaining indices are below every slice's length.
        unsafe {
            for k in k..n {
                let v = ptrs.map(|p| C32::new(*p.add(2 * k), *p.add(2 * k + 1)));
                for (r, p) in ptrs.iter().enumerate() {
                    let out = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                    *p.add(2 * k) = out.re;
                    *p.add(2 * k + 1) = out.im;
                }
            }
        }
    }

    /// [`Scalar::apply_quad`](super::Scalar::apply_quad) for complex floats.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_c32_avx2(m: &[[C32; 4]; 4], s: [&mut [C32]; 4]) {
        let n = s.iter().map(|x| x.len()).min().unwrap_or(0);
        let ptrs = s.map(|x| x.as_mut_ptr().cast::<f32>());
        let is_real = m.iter().flatten().all(|c| c.im == 0.0);
        // SAFETY: slice pointers are valid for 2 * n f32s and disjoint.
        unsafe { apply_quad_c32_inner(m, ptrs, n, is_real) };
    }

    /// [`Scalar::scale_slice`](super::Scalar::scale_slice) for complex floats.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_c32_avx2(s: &mut [C32], f: C32) {
        let (re, im) = (_mm256_set1_ps(f.re), _mm256_set1_ps(f.im));
        let n = s.len();
        let ptr = s.as_mut_ptr().cast::<f32>();
        let mut k = 0;
        if f.im == 0.0 {
            while k + 4 <= n {
                // SAFETY: k + 4 <= n.
                unsafe {
                    let p = ptr.add(2 * k);
                    _mm256_storeu_ps(p, _mm256_mul_ps(re, _mm256_loadu_ps(p)));
                }
                k += 4;
            }
        } else {
            while k + 4 <= n {
                // SAFETY: k + 4 <= n.
                unsafe {
                    let p = ptr.add(2 * k);
                    _mm256_storeu_ps(p, cmul_ps(re, im, _mm256_loadu_ps(p)));
                }
                k += 4;
            }
        }
        for a in &mut s[k..] {
            *a *= f;
        }
    }

    /// [`Scalar::mul_slices`](super::Scalar::mul_slices) for complex floats.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mul_slices_c32_avx2(s: &mut [C32], factors: &[C32]) {
        let n = s.len().min(factors.len());
        let (ptr, f_ptr) = (s.as_mut_ptr().cast::<f32>(), factors.as_ptr().cast::<f32>());
        let mut k = 0;
        while k + 4 <= n {
            // SAFETY: k + 4 <= n for both slices.
            unsafe {
                let f = _mm256_loadu_ps(f_ptr.add(2 * k));
                let (re, im) = (_mm256_moveldup_ps(f), _mm256_movehdup_ps(f));
                let p = ptr.add(2 * k);
                _mm256_storeu_ps(p, cmul_ps(re, im, _mm256_loadu_ps(p)));
            }
            k += 4;
        }
        for (a, &f) in s[k..n].iter_mut().zip(&factors[k..n]) {
            *a *= f;
        }
    }

    /// [`Scalar::scale_pattern`](super::Scalar::scale_pattern) for complex
    /// floats, skipping identity blocks.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_pattern_c32_avx2(s: &mut [C32], pattern: &[C32]) {
        let len = pattern.len();
        let n = s.len();
        let ptr = s.as_mut_ptr().cast::<f32>();
        let one = C32::new(1.0, 0.0);
        if len == 2 {
            let (a, b) = (pattern[0], pattern[1]);
            if a == one && b == one {
                return;
            }
            let re = _mm256_setr_ps(a.re, a.re, b.re, b.re, a.re, a.re, b.re, b.re);
            let im = _mm256_setr_ps(a.im, a.im, b.im, b.im, a.im, a.im, b.im, b.im);
            let mut k = 0;
            while k + 4 <= n {
                // SAFETY: k + 4 <= n.
                unsafe {
                    let p = ptr.add(2 * k);
                    _mm256_storeu_ps(p, cmul_ps(re, im, _mm256_loadu_ps(p)));
                }
                k += 4;
            }
            for chunk in s[k..].as_chunks_mut::<2>().0 {
                chunk[0] *= a;
                chunk[1] *= b;
            }
            return;
        }
        assert!(len.is_multiple_of(4) && len <= MAX_PATTERN && n.is_multiple_of(len));
        let mut active = [(0usize, _mm256_setzero_ps(), _mm256_setzero_ps()); MAX_PATTERN / 4];
        let mut n_active = 0;
        for j in 0..len / 4 {
            let sl = &pattern[4 * j..4 * j + 4];
            if sl.iter().all(|&c| c == one) {
                continue;
            }
            let re = _mm256_setr_ps(
                sl[0].re, sl[0].re, sl[1].re, sl[1].re, sl[2].re, sl[2].re, sl[3].re, sl[3].re,
            );
            let im = _mm256_setr_ps(
                sl[0].im, sl[0].im, sl[1].im, sl[1].im, sl[2].im, sl[2].im, sl[3].im, sl[3].im,
            );
            active[n_active] = (4 * j, re, im);
            n_active += 1;
        }
        if n_active == 0 {
            return;
        }
        for chunk in 0..n / len {
            let base = chunk * len;
            for &(off, re, im) in &active[..n_active] {
                // SAFETY: base + off + 4 <= n.
                unsafe {
                    let p = ptr.add(2 * (base + off));
                    _mm256_storeu_ps(p, cmul_ps(re, im, _mm256_loadu_ps(p)));
                }
            }
        }
    }

    /// [`Scalar::apply_pair_strided`](super::Scalar::apply_pair_strided)
    /// for complex floats.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_strided_c32_avx2(
        m: &[[C32; 2]; 2],
        s: &mut [C32],
        stride: usize,
    ) {
        let is_real = m.iter().flatten().all(|c| c.im == 0.0);
        let n = s.len();
        let ptr = s.as_mut_ptr().cast::<f32>();
        if stride == 1 {
            let c0_re = _mm256_setr_ps(
                m[0][0].re, m[0][0].re, m[1][0].re, m[1][0].re, m[0][0].re, m[0][0].re, m[1][0].re,
                m[1][0].re,
            );
            let c1_re = _mm256_setr_ps(
                m[0][1].re, m[0][1].re, m[1][1].re, m[1][1].re, m[0][1].re, m[0][1].re, m[1][1].re,
                m[1][1].re,
            );
            let mut k = 0;
            if is_real {
                while k + 4 <= n {
                    // SAFETY: k + 4 <= n.
                    unsafe {
                        let v = _mm256_loadu_ps(ptr.add(2 * k));
                        let (x, y) = (_mm256_permute_ps::<0x44>(v), _mm256_permute_ps::<0xEE>(v));
                        _mm256_storeu_ps(
                            ptr.add(2 * k),
                            _mm256_fmadd_ps(c1_re, y, _mm256_mul_ps(c0_re, x)),
                        );
                    }
                    k += 4;
                }
            } else {
                let c0_im = _mm256_setr_ps(
                    m[0][0].im, m[0][0].im, m[1][0].im, m[1][0].im, m[0][0].im, m[0][0].im,
                    m[1][0].im, m[1][0].im,
                );
                let c1_im = _mm256_setr_ps(
                    m[0][1].im, m[0][1].im, m[1][1].im, m[1][1].im, m[0][1].im, m[0][1].im,
                    m[1][1].im, m[1][1].im,
                );
                while k + 4 <= n {
                    // SAFETY: k + 4 <= n.
                    unsafe {
                        let v = _mm256_loadu_ps(ptr.add(2 * k));
                        let (x, y) = (_mm256_permute_ps::<0x44>(v), _mm256_permute_ps::<0xEE>(v));
                        let (xs, ys) = (_mm256_permute_ps::<0x11>(v), _mm256_permute_ps::<0xBB>(v));
                        let re = _mm256_fmadd_ps(c1_re, y, _mm256_mul_ps(c0_re, x));
                        let im = _mm256_fmadd_ps(c1_im, ys, _mm256_mul_ps(c0_im, xs));
                        _mm256_storeu_ps(ptr.add(2 * k), _mm256_addsub_ps(re, im));
                    }
                    k += 4;
                }
            }
            while k + 2 <= n {
                let (x, y) = (s[k], s[k + 1]);
                s[k] = m[0][0] * x + m[0][1] * y;
                s[k + 1] = m[1][0] * x + m[1][1] * y;
                k += 2;
            }
            return;
        }
        if stride == 2 {
            let c0_re = _mm256_setr_ps(
                m[0][0].re, m[0][0].re, m[0][0].re, m[0][0].re, m[1][0].re, m[1][0].re, m[1][0].re,
                m[1][0].re,
            );
            let c1_re = _mm256_setr_ps(
                m[0][1].re, m[0][1].re, m[0][1].re, m[0][1].re, m[1][1].re, m[1][1].re, m[1][1].re,
                m[1][1].re,
            );
            if is_real {
                for k in 0..n / 4 {
                    // SAFETY: 4k + 4 <= n.
                    unsafe {
                        let v = _mm256_loadu_ps(ptr.add(8 * k));
                        let (x, y) = (broadcast_ps::<false>(v), broadcast_ps::<true>(v));
                        _mm256_storeu_ps(
                            ptr.add(8 * k),
                            _mm256_fmadd_ps(c1_re, y, _mm256_mul_ps(c0_re, x)),
                        );
                    }
                }
            } else {
                let c0_im = _mm256_setr_ps(
                    m[0][0].im, m[0][0].im, m[0][0].im, m[0][0].im, m[1][0].im, m[1][0].im,
                    m[1][0].im, m[1][0].im,
                );
                let c1_im = _mm256_setr_ps(
                    m[0][1].im, m[0][1].im, m[0][1].im, m[0][1].im, m[1][1].im, m[1][1].im,
                    m[1][1].im, m[1][1].im,
                );
                for k in 0..n / 4 {
                    // SAFETY: 4k + 4 <= n.
                    unsafe {
                        let v = _mm256_loadu_ps(ptr.add(8 * k));
                        let vs = _mm256_permute_ps::<0xB1>(v);
                        let (x, y) = (broadcast_ps::<false>(v), broadcast_ps::<true>(v));
                        let (xs, ys) = (broadcast_ps::<false>(vs), broadcast_ps::<true>(vs));
                        let re = _mm256_fmadd_ps(c1_re, y, _mm256_mul_ps(c0_re, x));
                        let im = _mm256_fmadd_ps(c1_im, ys, _mm256_mul_ps(c0_im, xs));
                        _mm256_storeu_ps(ptr.add(8 * k), _mm256_addsub_ps(re, im));
                    }
                }
            }
            return;
        }
        let split = |c: C32| (_mm256_set1_ps(c.re), _mm256_set1_ps(c.im));
        let ((r00, i00), (r01, i01)) = (split(m[0][0]), split(m[0][1]));
        let ((r10, i10), (r11, i11)) = (split(m[1][0]), split(m[1][1]));
        if is_real {
            for chunk in s.chunks_exact_mut(2 * stride) {
                let (lo, hi) = chunk.split_at_mut(stride);
                let (lo_ptr, hi_ptr) =
                    (lo.as_mut_ptr().cast::<f32>(), hi.as_mut_ptr().cast::<f32>());
                let mut k = 0;
                while k + 4 <= stride {
                    // SAFETY: k + 4 <= stride.
                    unsafe {
                        let x = _mm256_loadu_ps(lo_ptr.add(2 * k));
                        let y = _mm256_loadu_ps(hi_ptr.add(2 * k));
                        _mm256_storeu_ps(
                            lo_ptr.add(2 * k),
                            _mm256_fmadd_ps(r01, y, _mm256_mul_ps(r00, x)),
                        );
                        _mm256_storeu_ps(
                            hi_ptr.add(2 * k),
                            _mm256_fmadd_ps(r11, y, _mm256_mul_ps(r10, x)),
                        );
                    }
                    k += 4;
                }
                for k in k..stride {
                    let (x, y) = (lo[k], hi[k]);
                    lo[k] = m[0][0] * x + m[0][1] * y;
                    hi[k] = m[1][0] * x + m[1][1] * y;
                }
            }
        } else {
            for chunk in s.chunks_exact_mut(2 * stride) {
                let (lo, hi) = chunk.split_at_mut(stride);
                let (lo_ptr, hi_ptr) =
                    (lo.as_mut_ptr().cast::<f32>(), hi.as_mut_ptr().cast::<f32>());
                let mut k = 0;
                while k + 4 <= stride {
                    // SAFETY: k + 4 <= stride.
                    unsafe {
                        let x = _mm256_loadu_ps(lo_ptr.add(2 * k));
                        let y = _mm256_loadu_ps(hi_ptr.add(2 * k));
                        _mm256_storeu_ps(
                            lo_ptr.add(2 * k),
                            _mm256_add_ps(cmul_ps(r00, i00, x), cmul_ps(r01, i01, y)),
                        );
                        _mm256_storeu_ps(
                            hi_ptr.add(2 * k),
                            _mm256_add_ps(cmul_ps(r10, i10, x), cmul_ps(r11, i11, y)),
                        );
                    }
                    k += 4;
                }
                for k in k..stride {
                    let (x, y) = (lo[k], hi[k]);
                    lo[k] = m[0][0] * x + m[0][1] * y;
                    hi[k] = m[1][0] * x + m[1][1] * y;
                }
            }
        }
    }

    /// [`Scalar::apply_quad_strided`](super::Scalar::apply_quad_strided)
    /// for complex floats.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_strided_c32_avx2(
        m: &[[C32; 4]; 4],
        lo: &mut [C32],
        hi: &mut [C32],
        half: usize,
    ) {
        let is_real = m.iter().flatten().all(|c| c.im == 0.0);
        let n = lo.len().min(hi.len());
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr().cast::<f32>(), hi.as_mut_ptr().cast::<f32>());
        if half == 1 {
            let pack = |a: f32, b: f32| [a, a, b, b, a, a, b, b];
            let top_re: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[0][c].re, m[1][c].re));
            let bot_re: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[2][c].re, m[3][c].re));
            let mut k = 0;
            if is_real {
                let top = top_re.map(|a| unsafe { _mm256_loadu_ps(a.as_ptr()) });
                let bot = bot_re.map(|a| unsafe { _mm256_loadu_ps(a.as_ptr()) });
                while k + 4 <= n {
                    // SAFETY: k + 4 <= n for both slices.
                    unsafe {
                        let l = _mm256_loadu_ps(lo_ptr.add(2 * k));
                        let h = _mm256_loadu_ps(hi_ptr.add(2 * k));
                        let v = [
                            _mm256_permute_ps::<0x44>(l),
                            _mm256_permute_ps::<0xEE>(l),
                            _mm256_permute_ps::<0x44>(h),
                            _mm256_permute_ps::<0xEE>(h),
                        ];
                        let lo_out = _mm256_fmadd_ps(
                            top[3],
                            v[3],
                            _mm256_fmadd_ps(
                                top[2],
                                v[2],
                                _mm256_fmadd_ps(top[1], v[1], _mm256_mul_ps(top[0], v[0])),
                            ),
                        );
                        let hi_out = _mm256_fmadd_ps(
                            bot[3],
                            v[3],
                            _mm256_fmadd_ps(
                                bot[2],
                                v[2],
                                _mm256_fmadd_ps(bot[1], v[1], _mm256_mul_ps(bot[0], v[0])),
                            ),
                        );
                        _mm256_storeu_ps(lo_ptr.add(2 * k), lo_out);
                        _mm256_storeu_ps(hi_ptr.add(2 * k), hi_out);
                    }
                    k += 4;
                }
            } else {
                let top_im: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[0][c].im, m[1][c].im));
                let bot_im: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[2][c].im, m[3][c].im));
                while k + 4 <= n {
                    // SAFETY: k + 4 <= n for both slices.
                    unsafe {
                        let l = _mm256_loadu_ps(lo_ptr.add(2 * k));
                        let h = _mm256_loadu_ps(hi_ptr.add(2 * k));
                        let v = [
                            _mm256_permute_ps::<0x44>(l),
                            _mm256_permute_ps::<0xEE>(l),
                            _mm256_permute_ps::<0x44>(h),
                            _mm256_permute_ps::<0xEE>(h),
                        ];
                        let vs = [
                            _mm256_permute_ps::<0x11>(l),
                            _mm256_permute_ps::<0xBB>(l),
                            _mm256_permute_ps::<0x11>(h),
                            _mm256_permute_ps::<0xBB>(h),
                        ];
                        let mut re = _mm256_mul_ps(_mm256_loadu_ps(top_re[0].as_ptr()), v[0]);
                        let mut im = _mm256_mul_ps(_mm256_loadu_ps(top_im[0].as_ptr()), vs[0]);
                        for c in 1..4 {
                            re = _mm256_fmadd_ps(_mm256_loadu_ps(top_re[c].as_ptr()), v[c], re);
                            im = _mm256_fmadd_ps(_mm256_loadu_ps(top_im[c].as_ptr()), vs[c], im);
                        }
                        _mm256_storeu_ps(lo_ptr.add(2 * k), _mm256_addsub_ps(re, im));

                        let mut re = _mm256_mul_ps(_mm256_loadu_ps(bot_re[0].as_ptr()), v[0]);
                        let mut im = _mm256_mul_ps(_mm256_loadu_ps(bot_im[0].as_ptr()), vs[0]);
                        for c in 1..4 {
                            re = _mm256_fmadd_ps(_mm256_loadu_ps(bot_re[c].as_ptr()), v[c], re);
                            im = _mm256_fmadd_ps(_mm256_loadu_ps(bot_im[c].as_ptr()), vs[c], im);
                        }
                        _mm256_storeu_ps(hi_ptr.add(2 * k), _mm256_addsub_ps(re, im));
                    }
                    k += 4;
                }
            }
            while k + 2 <= n {
                let v = [lo[k], lo[k + 1], hi[k], hi[k + 1]];
                let row =
                    |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                (lo[k], lo[k + 1], hi[k], hi[k + 1]) = (row(0), row(1), row(2), row(3));
                k += 2;
            }
            return;
        }
        if half == 2 {
            let pack = |a: f32, b: f32| [a, a, a, a, b, b, b, b];
            let top_re: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[0][c].re, m[1][c].re));
            let bot_re: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[2][c].re, m[3][c].re));
            if is_real {
                let top = top_re.map(|a| unsafe { _mm256_loadu_ps(a.as_ptr()) });
                let bot = bot_re.map(|a| unsafe { _mm256_loadu_ps(a.as_ptr()) });
                for k in 0..n / 4 {
                    // SAFETY: 4k + 4 <= n for both slices.
                    unsafe {
                        let l = _mm256_loadu_ps(lo_ptr.add(8 * k));
                        let h = _mm256_loadu_ps(hi_ptr.add(8 * k));
                        let v = [
                            broadcast_ps::<false>(l),
                            broadcast_ps::<true>(l),
                            broadcast_ps::<false>(h),
                            broadcast_ps::<true>(h),
                        ];
                        let lo_out = _mm256_fmadd_ps(
                            top[3],
                            v[3],
                            _mm256_fmadd_ps(
                                top[2],
                                v[2],
                                _mm256_fmadd_ps(top[1], v[1], _mm256_mul_ps(top[0], v[0])),
                            ),
                        );
                        let hi_out = _mm256_fmadd_ps(
                            bot[3],
                            v[3],
                            _mm256_fmadd_ps(
                                bot[2],
                                v[2],
                                _mm256_fmadd_ps(bot[1], v[1], _mm256_mul_ps(bot[0], v[0])),
                            ),
                        );
                        _mm256_storeu_ps(lo_ptr.add(8 * k), lo_out);
                        _mm256_storeu_ps(hi_ptr.add(8 * k), hi_out);
                    }
                }
            } else {
                let top_im: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[0][c].im, m[1][c].im));
                let bot_im: [[f32; 8]; 4] = std::array::from_fn(|c| pack(m[2][c].im, m[3][c].im));
                for k in 0..n / 4 {
                    // SAFETY: 4k + 4 <= n for both slices.
                    unsafe {
                        let l = _mm256_loadu_ps(lo_ptr.add(8 * k));
                        let h = _mm256_loadu_ps(hi_ptr.add(8 * k));
                        let (ls, hs) = (_mm256_permute_ps::<0xB1>(l), _mm256_permute_ps::<0xB1>(h));
                        let v = [
                            broadcast_ps::<false>(l),
                            broadcast_ps::<true>(l),
                            broadcast_ps::<false>(h),
                            broadcast_ps::<true>(h),
                        ];
                        let vs = [
                            broadcast_ps::<false>(ls),
                            broadcast_ps::<true>(ls),
                            broadcast_ps::<false>(hs),
                            broadcast_ps::<true>(hs),
                        ];
                        let mut re = _mm256_mul_ps(_mm256_loadu_ps(top_re[0].as_ptr()), v[0]);
                        let mut im = _mm256_mul_ps(_mm256_loadu_ps(top_im[0].as_ptr()), vs[0]);
                        for c in 1..4 {
                            re = _mm256_fmadd_ps(_mm256_loadu_ps(top_re[c].as_ptr()), v[c], re);
                            im = _mm256_fmadd_ps(_mm256_loadu_ps(top_im[c].as_ptr()), vs[c], im);
                        }
                        _mm256_storeu_ps(lo_ptr.add(8 * k), _mm256_addsub_ps(re, im));

                        let mut re = _mm256_mul_ps(_mm256_loadu_ps(bot_re[0].as_ptr()), v[0]);
                        let mut im = _mm256_mul_ps(_mm256_loadu_ps(bot_im[0].as_ptr()), vs[0]);
                        for c in 1..4 {
                            re = _mm256_fmadd_ps(_mm256_loadu_ps(bot_re[c].as_ptr()), v[c], re);
                            im = _mm256_fmadd_ps(_mm256_loadu_ps(bot_im[c].as_ptr()), vs[c], im);
                        }
                        _mm256_storeu_ps(hi_ptr.add(8 * k), _mm256_addsub_ps(re, im));
                    }
                }
            }
            return;
        }
        let pairs = lo
            .chunks_exact_mut(2 * half)
            .zip(hi.chunks_exact_mut(2 * half));
        for (l, h) in pairs {
            let (s00, s01) = l.split_at_mut(half);
            let (s10, s11) = h.split_at_mut(half);
            let ptrs = [s00, s01, s10, s11].map(|x| x.as_mut_ptr().cast::<f32>());
            // SAFETY: each quarter has length `half` and is disjoint.
            unsafe { apply_quad_c32_inner(m, ptrs, half, is_real) };
        }
    }

    // -----------------------------------------------------------------------
    // f32 (8 amplitudes per __m256)
    // -----------------------------------------------------------------------

    /// [`Scalar::apply_pair`](super::Scalar::apply_pair) for `f32`, eight
    /// amplitudes per instruction.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_f32_avx2(m: &[[f32; 2]; 2], lo: &mut [f32], hi: &mut [f32]) {
        let n = lo.len().min(hi.len());
        let (m00, m01) = (_mm256_set1_ps(m[0][0]), _mm256_set1_ps(m[0][1]));
        let (m10, m11) = (_mm256_set1_ps(m[1][0]), _mm256_set1_ps(m[1][1]));
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr(), hi.as_mut_ptr());
        let mut k = 0;
        while k + 8 <= n {
            // SAFETY: k + 8 <= n for both slices.
            unsafe {
                let x = _mm256_loadu_ps(lo_ptr.add(k));
                let y = _mm256_loadu_ps(hi_ptr.add(k));
                _mm256_storeu_ps(
                    lo_ptr.add(k),
                    _mm256_fmadd_ps(m01, y, _mm256_mul_ps(m00, x)),
                );
                _mm256_storeu_ps(
                    hi_ptr.add(k),
                    _mm256_fmadd_ps(m11, y, _mm256_mul_ps(m10, x)),
                );
            }
            k += 8;
        }
        for k in k..n {
            let (x, y) = (lo[k], hi[k]);
            lo[k] = m[0][0] * x + m[0][1] * y;
            hi[k] = m[1][0] * x + m[1][1] * y;
        }
    }

    /// Inner loop of [`apply_quad_f32_avx2`].
    ///
    /// # Safety
    /// Every pointer in `ptrs` must be valid for `n` `f32` elements and
    /// mutually non-aliasing; the CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn apply_quad_f32_inner(m: &[[f32; 4]; 4], ptrs: [*mut f32; 4], n: usize) {
        let mut k = 0;
        while k + 8 <= n {
            // SAFETY: k + 8 <= n for every slice.
            unsafe {
                let v = ptrs.map(|p| _mm256_loadu_ps(p.add(k)));
                for (r, row) in m.iter().enumerate() {
                    let mut acc = _mm256_mul_ps(_mm256_set1_ps(row[0]), v[0]);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(row[1]), v[1], acc);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(row[2]), v[2], acc);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(row[3]), v[3], acc);
                    _mm256_storeu_ps(ptrs[r].add(k), acc);
                }
            }
            k += 8;
        }
        // SAFETY: remaining indices are below every slice's length.
        unsafe {
            for k in k..n {
                let v = ptrs.map(|p| *p.add(k));
                for (r, p) in ptrs.iter().enumerate() {
                    *p.add(k) = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                }
            }
        }
    }

    /// [`Scalar::apply_quad`](super::Scalar::apply_quad) for `f32`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_f32_avx2(m: &[[f32; 4]; 4], s: [&mut [f32]; 4]) {
        let n = s.iter().map(|x| x.len()).min().unwrap_or(0);
        let ptrs = s.map(|x| x.as_mut_ptr());
        // SAFETY: slice pointers are valid for n f32s and disjoint.
        unsafe { apply_quad_f32_inner(m, ptrs, n) };
    }

    /// [`Scalar::scale_slice`](super::Scalar::scale_slice) for `f32`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_f32_avx2(s: &mut [f32], f: f32) {
        let vf = _mm256_set1_ps(f);
        let n = s.len();
        let ptr = s.as_mut_ptr();
        let mut k = 0;
        while k + 8 <= n {
            // SAFETY: k + 8 <= n.
            unsafe {
                let p = ptr.add(k);
                _mm256_storeu_ps(p, _mm256_mul_ps(vf, _mm256_loadu_ps(p)));
            }
            k += 8;
        }
        for a in &mut s[k..] {
            *a *= f;
        }
    }

    /// [`Scalar::mul_slices`](super::Scalar::mul_slices) for `f32`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn mul_slices_f32_avx2(s: &mut [f32], factors: &[f32]) {
        let n = s.len().min(factors.len());
        let (ptr, f_ptr) = (s.as_mut_ptr(), factors.as_ptr());
        let mut k = 0;
        while k + 8 <= n {
            // SAFETY: k + 8 <= n for both slices.
            unsafe {
                let p = ptr.add(k);
                _mm256_storeu_ps(
                    p,
                    _mm256_mul_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(f_ptr.add(k))),
                );
            }
            k += 8;
        }
        for (a, &f) in s[k..n].iter_mut().zip(&factors[k..n]) {
            *a *= f;
        }
    }

    /// [`Scalar::scale_pattern`](super::Scalar::scale_pattern) for `f32`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn scale_pattern_f32_avx2(s: &mut [f32], pattern: &[f32]) {
        let len = pattern.len();
        let n = s.len();
        let ptr = s.as_mut_ptr();
        if len == 2 {
            let (a, b) = (pattern[0], pattern[1]);
            if a == 1.0 && b == 1.0 {
                return;
            }
            let vf = _mm256_setr_ps(a, b, a, b, a, b, a, b);
            let mut k = 0;
            while k + 8 <= n {
                // SAFETY: k + 8 <= n.
                unsafe {
                    let p = ptr.add(k);
                    _mm256_storeu_ps(p, _mm256_mul_ps(vf, _mm256_loadu_ps(p)));
                }
                k += 8;
            }
            for chunk in s[k..].as_chunks_mut::<2>().0 {
                chunk[0] *= a;
                chunk[1] *= b;
            }
            return;
        }
        if len == 4 {
            if pattern == [1.0; 4] {
                return;
            }
            let (a, b, c, d) = (pattern[0], pattern[1], pattern[2], pattern[3]);
            let vf = _mm256_setr_ps(a, b, c, d, a, b, c, d);
            let mut k = 0;
            while k + 8 <= n {
                // SAFETY: k + 8 <= n.
                unsafe {
                    let p = ptr.add(k);
                    _mm256_storeu_ps(p, _mm256_mul_ps(vf, _mm256_loadu_ps(p)));
                }
                k += 8;
            }
            for chunk in s[k..].as_chunks_mut::<4>().0 {
                for (x, &f) in chunk.iter_mut().zip(pattern) {
                    *x *= f;
                }
            }
            return;
        }
        assert!(len.is_multiple_of(8) && len <= MAX_PATTERN && n.is_multiple_of(len));
        let mut active = [(0usize, _mm256_setzero_ps()); MAX_PATTERN / 8];
        let mut n_active = 0;
        for j in 0..len / 8 {
            let slice = &pattern[8 * j..8 * j + 8];
            if slice == [1.0; 8] {
                continue;
            }
            // SAFETY: slice has length 8.
            let vf = unsafe { _mm256_loadu_ps(slice.as_ptr()) };
            active[n_active] = (8 * j, vf);
            n_active += 1;
        }
        if n_active == 0 {
            return;
        }
        for chunk in 0..n / len {
            let base = chunk * len;
            for &(off, vf) in &active[..n_active] {
                // SAFETY: base + off + 8 <= n.
                unsafe {
                    let p = ptr.add(base + off);
                    _mm256_storeu_ps(p, _mm256_mul_ps(vf, _mm256_loadu_ps(p)));
                }
            }
        }
    }

    /// [`Scalar::apply_pair_strided`](super::Scalar::apply_pair_strided)
    /// for `f32`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_pair_strided_f32_avx2(
        m: &[[f32; 2]; 2],
        s: &mut [f32],
        stride: usize,
    ) {
        let n = s.len();
        let ptr = s.as_mut_ptr();
        if stride == 1 {
            let c0 = _mm256_setr_ps(
                m[0][0], m[1][0], m[0][0], m[1][0], m[0][0], m[1][0], m[0][0], m[1][0],
            );
            let c1 = _mm256_setr_ps(
                m[0][1], m[1][1], m[0][1], m[1][1], m[0][1], m[1][1], m[0][1], m[1][1],
            );
            let mut k = 0;
            while k + 8 <= n {
                // SAFETY: k + 8 <= n.
                unsafe {
                    let v = _mm256_loadu_ps(ptr.add(k));
                    let x = _mm256_moveldup_ps(v);
                    let y = _mm256_movehdup_ps(v);
                    _mm256_storeu_ps(ptr.add(k), _mm256_fmadd_ps(c1, y, _mm256_mul_ps(c0, x)));
                }
                k += 8;
            }
            while k + 2 <= n {
                let (x, y) = (s[k], s[k + 1]);
                s[k] = m[0][0] * x + m[0][1] * y;
                s[k + 1] = m[1][0] * x + m[1][1] * y;
                k += 2;
            }
            return;
        }
        if stride == 2 {
            let c0 = _mm256_setr_ps(
                m[0][0], m[0][0], m[1][0], m[1][0], m[0][0], m[0][0], m[1][0], m[1][0],
            );
            let c1 = _mm256_setr_ps(
                m[0][1], m[0][1], m[1][1], m[1][1], m[0][1], m[0][1], m[1][1], m[1][1],
            );
            let mut k = 0;
            while k + 8 <= n {
                // SAFETY: k + 8 <= n.
                unsafe {
                    let v = _mm256_loadu_ps(ptr.add(k));
                    let x = _mm256_permute_ps::<0x44>(v);
                    let y = _mm256_permute_ps::<0xEE>(v);
                    _mm256_storeu_ps(ptr.add(k), _mm256_fmadd_ps(c1, y, _mm256_mul_ps(c0, x)));
                }
                k += 8;
            }
            for chunk in s[k..].as_chunks_mut::<4>().0 {
                let (lo, hi) = chunk.split_at_mut(2);
                for (a, b) in lo.iter_mut().zip(hi) {
                    let (x, y) = (*a, *b);
                    *a = m[0][0] * x + m[0][1] * y;
                    *b = m[1][0] * x + m[1][1] * y;
                }
            }
            return;
        }
        if stride == 4 {
            let c0 = _mm256_setr_ps(
                m[0][0], m[0][0], m[0][0], m[0][0], m[1][0], m[1][0], m[1][0], m[1][0],
            );
            let c1 = _mm256_setr_ps(
                m[0][1], m[0][1], m[0][1], m[0][1], m[1][1], m[1][1], m[1][1], m[1][1],
            );
            for k in 0..n / 8 {
                // SAFETY: 8k + 8 <= n.
                unsafe {
                    let v = _mm256_loadu_ps(ptr.add(8 * k));
                    let x = broadcast_ps::<false>(v);
                    let y = broadcast_ps::<true>(v);
                    _mm256_storeu_ps(ptr.add(8 * k), _mm256_fmadd_ps(c1, y, _mm256_mul_ps(c0, x)));
                }
            }
            return;
        }
        let (m00, m01) = (_mm256_set1_ps(m[0][0]), _mm256_set1_ps(m[0][1]));
        let (m10, m11) = (_mm256_set1_ps(m[1][0]), _mm256_set1_ps(m[1][1]));
        for chunk in s.chunks_exact_mut(2 * stride) {
            let (lo, hi) = chunk.split_at_mut(stride);
            let (lo_ptr, hi_ptr) = (lo.as_mut_ptr(), hi.as_mut_ptr());
            let mut k = 0;
            while k + 8 <= stride {
                // SAFETY: k + 8 <= stride.
                unsafe {
                    let x = _mm256_loadu_ps(lo_ptr.add(k));
                    let y = _mm256_loadu_ps(hi_ptr.add(k));
                    _mm256_storeu_ps(
                        lo_ptr.add(k),
                        _mm256_fmadd_ps(m01, y, _mm256_mul_ps(m00, x)),
                    );
                    _mm256_storeu_ps(
                        hi_ptr.add(k),
                        _mm256_fmadd_ps(m11, y, _mm256_mul_ps(m10, x)),
                    );
                }
                k += 8;
            }
            for k in k..stride {
                let (x, y) = (lo[k], hi[k]);
                lo[k] = m[0][0] * x + m[0][1] * y;
                hi[k] = m[1][0] * x + m[1][1] * y;
            }
        }
    }

    /// [`Scalar::apply_quad_strided`](super::Scalar::apply_quad_strided)
    /// for `f32`.
    ///
    /// # Safety
    /// The CPU must support AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn apply_quad_strided_f32_avx2(
        m: &[[f32; 4]; 4],
        lo: &mut [f32],
        hi: &mut [f32],
        half: usize,
    ) {
        let n = lo.len().min(hi.len());
        let (lo_ptr, hi_ptr) = (lo.as_mut_ptr(), hi.as_mut_ptr());
        if half == 1 {
            let top: [__m256; 4] = std::array::from_fn(|c| {
                _mm256_setr_ps(
                    m[0][c], m[1][c], m[0][c], m[1][c], m[0][c], m[1][c], m[0][c], m[1][c],
                )
            });
            let bot: [__m256; 4] = std::array::from_fn(|c| {
                _mm256_setr_ps(
                    m[2][c], m[3][c], m[2][c], m[3][c], m[2][c], m[3][c], m[2][c], m[3][c],
                )
            });
            let mut k = 0;
            while k + 8 <= n {
                // SAFETY: k + 8 <= n for both slices.
                unsafe {
                    let l = _mm256_loadu_ps(lo_ptr.add(k));
                    let h = _mm256_loadu_ps(hi_ptr.add(k));
                    let v = [
                        _mm256_moveldup_ps(l),
                        _mm256_movehdup_ps(l),
                        _mm256_moveldup_ps(h),
                        _mm256_movehdup_ps(h),
                    ];
                    let lo_out = _mm256_fmadd_ps(
                        top[3],
                        v[3],
                        _mm256_fmadd_ps(
                            top[2],
                            v[2],
                            _mm256_fmadd_ps(top[1], v[1], _mm256_mul_ps(top[0], v[0])),
                        ),
                    );
                    let hi_out = _mm256_fmadd_ps(
                        bot[3],
                        v[3],
                        _mm256_fmadd_ps(
                            bot[2],
                            v[2],
                            _mm256_fmadd_ps(bot[1], v[1], _mm256_mul_ps(bot[0], v[0])),
                        ),
                    );
                    _mm256_storeu_ps(lo_ptr.add(k), lo_out);
                    _mm256_storeu_ps(hi_ptr.add(k), hi_out);
                }
                k += 8;
            }
            while k + 2 <= n {
                let v = [lo[k], lo[k + 1], hi[k], hi[k + 1]];
                let row =
                    |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
                (lo[k], lo[k + 1], hi[k], hi[k + 1]) = (row(0), row(1), row(2), row(3));
                k += 2;
            }
            return;
        }
        if half == 2 {
            let top: [__m256; 4] = std::array::from_fn(|c| {
                _mm256_setr_ps(
                    m[0][c], m[0][c], m[1][c], m[1][c], m[0][c], m[0][c], m[1][c], m[1][c],
                )
            });
            let bot: [__m256; 4] = std::array::from_fn(|c| {
                _mm256_setr_ps(
                    m[2][c], m[2][c], m[3][c], m[3][c], m[2][c], m[2][c], m[3][c], m[3][c],
                )
            });
            let mut k = 0;
            while k + 8 <= n {
                // SAFETY: k + 8 <= n for both slices.
                unsafe {
                    let l = _mm256_loadu_ps(lo_ptr.add(k));
                    let h = _mm256_loadu_ps(hi_ptr.add(k));
                    let v = [
                        _mm256_permute_ps::<0x44>(l),
                        _mm256_permute_ps::<0xEE>(l),
                        _mm256_permute_ps::<0x44>(h),
                        _mm256_permute_ps::<0xEE>(h),
                    ];
                    let lo_out = _mm256_fmadd_ps(
                        top[3],
                        v[3],
                        _mm256_fmadd_ps(
                            top[2],
                            v[2],
                            _mm256_fmadd_ps(top[1], v[1], _mm256_mul_ps(top[0], v[0])),
                        ),
                    );
                    let hi_out = _mm256_fmadd_ps(
                        bot[3],
                        v[3],
                        _mm256_fmadd_ps(
                            bot[2],
                            v[2],
                            _mm256_fmadd_ps(bot[1], v[1], _mm256_mul_ps(bot[0], v[0])),
                        ),
                    );
                    _mm256_storeu_ps(lo_ptr.add(k), lo_out);
                    _mm256_storeu_ps(hi_ptr.add(k), hi_out);
                }
                k += 8;
            }
            for (l, h) in lo[k..n]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(hi[k..n].as_chunks_mut::<4>().0.iter_mut())
            {
                let (s00, s01) = l.split_at_mut(2);
                let (s10, s11) = h.split_at_mut(2);
                super::fallback_apply_quad(m, [s00, s01, s10, s11]);
            }
            return;
        }
        if half == 4 {
            let top: [__m256; 4] = std::array::from_fn(|c| {
                _mm256_setr_ps(
                    m[0][c], m[0][c], m[0][c], m[0][c], m[1][c], m[1][c], m[1][c], m[1][c],
                )
            });
            let bot: [__m256; 4] = std::array::from_fn(|c| {
                _mm256_setr_ps(
                    m[2][c], m[2][c], m[2][c], m[2][c], m[3][c], m[3][c], m[3][c], m[3][c],
                )
            });
            for k in 0..n / 8 {
                // SAFETY: 8k + 8 <= n for both slices.
                unsafe {
                    let l = _mm256_loadu_ps(lo_ptr.add(8 * k));
                    let h = _mm256_loadu_ps(hi_ptr.add(8 * k));
                    let v = [
                        broadcast_ps::<false>(l),
                        broadcast_ps::<true>(l),
                        broadcast_ps::<false>(h),
                        broadcast_ps::<true>(h),
                    ];
                    let lo_out = _mm256_fmadd_ps(
                        top[3],
                        v[3],
                        _mm256_fmadd_ps(
                            top[2],
                            v[2],
                            _mm256_fmadd_ps(top[1], v[1], _mm256_mul_ps(top[0], v[0])),
                        ),
                    );
                    let hi_out = _mm256_fmadd_ps(
                        bot[3],
                        v[3],
                        _mm256_fmadd_ps(
                            bot[2],
                            v[2],
                            _mm256_fmadd_ps(bot[1], v[1], _mm256_mul_ps(bot[0], v[0])),
                        ),
                    );
                    _mm256_storeu_ps(lo_ptr.add(8 * k), lo_out);
                    _mm256_storeu_ps(hi_ptr.add(8 * k), hi_out);
                }
            }
            return;
        }
        let pairs = lo
            .chunks_exact_mut(2 * half)
            .zip(hi.chunks_exact_mut(2 * half));
        for (l, h) in pairs {
            let (s00, s01) = l.split_at_mut(half);
            let (s10, s11) = h.split_at_mut(half);
            let ptrs = [s00, s01, s10, s11].map(|x| x.as_mut_ptr());
            // SAFETY: each quarter has length `half` and is disjoint.
            unsafe { apply_quad_f32_inner(m, ptrs, half) };
        }
    }
}

/// Convert a complex matrix entrywise, or `None` if any entry isn't
/// representable.
pub(crate) fn convert_matrix<T: Scalar, const N: usize>(m: &[[C64; N]; N]) -> Option<[[T; N]; N]> {
    let mut out = [[T::ZERO; N]; N];
    for (row_out, row) in out.iter_mut().zip(m) {
        for (o, &v) in row_out.iter_mut().zip(row) {
            *o = T::from_complex(v)?;
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_conversion_rejects_imaginary_parts() {
        assert_eq!(f64::from_complex(C64::new(2.0, 0.0)), Some(2.0));
        assert_eq!(
            f64::from_complex(C64::cis(std::f64::consts::PI)),
            Some(-1.0)
        );
        assert_eq!(f64::from_complex(C64::new(0.0, 1.0)), None);
    }

    fn assert_close<T: Scalar>(a: &[T], b: &[T], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            let diff = (x.to_complex() - y.to_complex()).norm();
            assert!(diff <= tol, "mismatch at {i}: {x:?} vs {y:?} (diff={diff})");
        }
    }

    fn check_scalar_kernels<T: Scalar>(
        m2s: &[[[T; 2]; 2]],
        m4s: &[[[T; 4]; 4]],
        vals: impl Fn(usize) -> T,
        tol: f64,
    ) {
        for &n in &[1, 2, 3, 4, 5, 7, 8, 13, 16, 19] {
            for m2 in m2s {
                let mut lo_a: Vec<T> = (0..n).map(|i| vals(i + 1)).collect();
                let mut hi_a: Vec<T> = (0..n).map(|i| vals(i + 100)).collect();
                let (mut lo_b, mut hi_b) = (lo_a.clone(), hi_a.clone());
                T::apply_pair(m2, &mut lo_a, &mut hi_a);
                fallback_apply_pair(m2, &mut lo_b, &mut hi_b);
                assert_close(&lo_a, &lo_b, tol);
                assert_close(&hi_a, &hi_b, tol);
            }
            for m4 in m4s {
                let mut a: [Vec<T>; 4] =
                    std::array::from_fn(|q| (0..n).map(|i| vals(i + q * 37)).collect());
                let mut b = a.clone();
                let [a0, a1, a2, a3] = &mut a;
                T::apply_quad(m4, [a0, a1, a2, a3]);
                let [b0, b1, b2, b3] = &mut b;
                fallback_apply_quad(m4, [b0, b1, b2, b3]);
                for q in 0..4 {
                    assert_close(&a[q], &b[q], tol);
                }
            }
            for f in [vals(7), T::from_real(-2.5), T::ONE] {
                let mut a: Vec<T> = (0..n).map(&vals).collect();
                let mut b = a.clone();
                T::scale_slice(&mut a, f);
                b.iter_mut().for_each(|x| *x *= f);
                assert_close(&a, &b, tol);
            }
            let mut a: Vec<T> = (0..n).map(&vals).collect();
            let mut b = a.clone();
            let factors: Vec<T> = (0..n).map(|i| vals(i + 50)).collect();
            T::mul_slices(&mut a, &factors);
            b.iter_mut().zip(&factors).for_each(|(x, &f)| *x *= f);
            assert_close(&a, &b, tol);
        }

        // Strided pair kernels across strides 1, 2, 4, 8 and small/large lengths.
        for &stride in &[1, 2, 4, 8] {
            for &chunks in &[1, 2, 3, 5] {
                let len = chunks * 2 * stride;
                for m2 in m2s {
                    let mut a: Vec<T> = (0..len).map(&vals).collect();
                    let mut b = a.clone();
                    T::apply_pair_strided(m2, &mut a, stride);
                    fallback_apply_pair_strided(m2, &mut b, stride);
                    assert_close(&a, &b, tol);
                }
            }
        }

        // Strided quad kernels across half 1, 2, 4, 8.
        for &half in &[1, 2, 4, 8] {
            for &chunks in &[1, 2, 3, 5] {
                let len = chunks * 2 * half;
                for m4 in m4s {
                    let mut lo_a: Vec<T> = (0..len).map(|i| vals(i + 3)).collect();
                    let mut hi_a: Vec<T> = (0..len).map(|i| vals(i + 71)).collect();
                    let (mut lo_b, mut hi_b) = (lo_a.clone(), hi_a.clone());
                    T::apply_quad_strided(m4, &mut lo_a, &mut hi_a, half);
                    fallback_apply_quad_strided(m4, &mut lo_b, &mut hi_b, half);
                    assert_close(&lo_a, &lo_b, tol);
                    assert_close(&hi_a, &hi_b, tol);
                }
            }
        }

        // Pattern scaling across lengths 2, 4, 8, 16 (including identity-heavy patterns).
        for &plen in &[2, 4, 8, 16] {
            let pat_full: Vec<T> = (0..plen).map(|i| vals(i + 11)).collect();
            let mut pat_sparse = vec![T::ONE; plen];
            pat_sparse[plen - 1] = vals(19);
            let pat_id = vec![T::ONE; plen];
            for pat in [&pat_full, &pat_sparse, &pat_id] {
                for &reps in &[1, 2, 3, 5] {
                    let len = reps * plen;
                    let mut a: Vec<T> = (0..len).map(&vals).collect();
                    let mut b = a.clone();
                    T::scale_pattern(&mut a, pat);
                    fallback_scale_pattern(&mut b, pat);
                    assert_close(&a, &b, tol);
                }
            }
        }
    }

    #[test]
    fn simd_kernels_match_scalar_fallbacks() {
        let c64_real2 = [
            [C64::new(0.6, 0.0), C64::new(0.8, 0.0)],
            [C64::new(-0.8, 0.0), C64::new(0.6, 0.0)],
        ];
        let c64_rx2 = [
            [C64::new(0.7, 0.0), C64::new(0.0, -0.5)],
            [C64::new(0.0, -0.5), C64::new(0.7, 0.0)],
        ];
        let c64_gen2 = [
            [C64::new(0.3, -0.4), C64::new(0.5, 0.6)],
            [C64::new(-0.2, 0.7), C64::new(0.1, -0.8)],
        ];
        let c64_real4: [[C64; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| C64::new(((r * 3 + c * 5) as f64 - 7.0) * 0.13, 0.0))
        });
        let c64_gen4: [[C64; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                C64::new(
                    ((r * 3 + c * 5) as f64 - 7.0) * 0.13,
                    ((r * 7) as f64 - (c * 2) as f64) * 0.09,
                )
            })
        });
        check_scalar_kernels(
            &[c64_real2, c64_rx2, c64_gen2],
            &[c64_real4, c64_gen4],
            |i| C64::new((i as f64 * 0.37).sin(), (i as f64 * 0.53).cos()),
            1e-12,
        );

        let f64_2 = [[0.6, 0.8], [-0.8, 0.6]];
        let f64_4: [[f64; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|c| ((r * 3 + c * 5) as f64 - 7.0) * 0.13));
        check_scalar_kernels(&[f64_2], &[f64_4], |i| (i as f64 * 0.37).sin(), 1e-12);

        let c32_real2 = [
            [C32::new(0.6, 0.0), C32::new(0.8, 0.0)],
            [C32::new(-0.8, 0.0), C32::new(0.6, 0.0)],
        ];
        let c32_rx2 = [
            [C32::new(0.7, 0.0), C32::new(0.0, -0.5)],
            [C32::new(0.0, -0.5), C32::new(0.7, 0.0)],
        ];
        let c32_gen2 = [
            [C32::new(0.3, -0.4), C32::new(0.5, 0.6)],
            [C32::new(-0.2, 0.7), C32::new(0.1, -0.8)],
        ];
        let c32_real4: [[C32; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| C32::new(((r * 3 + c * 5) as f32 - 7.0) * 0.13, 0.0))
        });
        let c32_gen4: [[C32; 4]; 4] = std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                C32::new(
                    ((r * 3 + c * 5) as f32 - 7.0) * 0.13,
                    ((r * 7) as f32 - (c * 2) as f32) * 0.09,
                )
            })
        });
        check_scalar_kernels(
            &[c32_real2, c32_rx2, c32_gen2],
            &[c32_real4, c32_gen4],
            |i| C32::new((i as f32 * 0.37).sin(), (i as f32 * 0.53).cos()),
            1e-5,
        );

        let f32_2 = [[0.6f32, 0.8], [-0.8, 0.6]];
        let f32_4: [[f32; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|c| ((r * 3 + c * 5) as f32 - 7.0) * 0.13));
        check_scalar_kernels(&[f32_2], &[f32_4], |i| (i as f32 * 0.37).sin(), 1e-5);
    }
}
