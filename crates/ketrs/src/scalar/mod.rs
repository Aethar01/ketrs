//! Amplitude types. The statevector engine is generic over [`Scalar`], so the
//! same kernels run on complex amplitudes or, for real circuits, on real
//! ones at half the memory, each in double or single precision.
//!
//! Gate matrices, coefficients and reductions (norms, probabilities,
//! expectation values) are computed in `f64` and converted, so single
//! precision only rounds the stored amplitudes and the arithmetic on them:
//! errors grow to about `1e-6` instead of `1e-15`.

#[cfg(target_arch = "x86_64")]
mod avx2_complex;
#[cfg(target_arch = "x86_64")]
mod avx2_real;

use num_complex::{Complex32 as C32, Complex64 as C64};
use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub};

/// Imaginary parts at most this large count as zero when converting to a
/// real type, absorbing rounding in values such as `cis(π)`.
const REAL_TOLERANCE: f64 = 1e-14;

/// The longest pattern `scale_pattern_*_avx2` takes.
#[cfg(target_arch = "x86_64")]
const MAX_PATTERN: usize = 16;

/// Whether the CPU has AVX2 and FMA (checked once).
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_fma() -> bool {
    use std::sync::OnceLock;
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        std::env::var_os("KETRS_NO_SIMD").is_none()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    })
}

/// Whether `len` is handled by an AVX2 `scale_pattern` kernel for a type that
/// fits `width` amplitudes per 256-bit register.
#[cfg(target_arch = "x86_64")]
#[inline]
fn valid_pattern_len(len: usize, width: usize) -> bool {
    (len == 2 && width >= 4)
        || (len == 4 && width >= 8)
        || ((width..=MAX_PATTERN).contains(&len) && len.is_multiple_of(width))
}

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
    /// Whether this scalar type can represent complex numbers.
    const IS_COMPLEX: bool;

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
        default_apply_pair(m, lo, hi);
    }

    /// The same for a two-qubit gate: `m` applied to `(s[0][k], …,
    /// s[3][k])` for every `k`.
    #[inline]
    fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
        default_apply_quad(m, s);
    }

    /// Multiply every element of `s` by `f`.
    #[inline]
    fn scale_slice(s: &mut [Self], f: Self) {
        default_scale_slice(s, f);
    }

    /// Multiply `s` elementwise by `factors`, of the same length.
    #[inline]
    fn mul_slices(s: &mut [Self], factors: &[Self]) {
        default_mul_slices(s, factors);
    }

    /// Multiply `s` elementwise by `pattern` repeated, for diagonal gates
    /// on low qubits. `s.len()` is a multiple of `pattern.len()`.
    #[inline]
    fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
        default_scale_pattern(s, pattern);
    }

    /// [`apply_pair`](Self::apply_pair) on every pair `(s[i], s[i + stride])`
    /// of a block whose length is a multiple of `2·stride`: gates on low
    /// qubits, whose pairs are too short to hand out one run at a time.
    #[inline]
    fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
        default_apply_pair_strided(m, s, stride);
    }

    /// [`apply_quad`](Self::apply_quad) on matching slices `lo` and `hi`
    /// (the high qubit clear and set) whose low qubit has stride `half`:
    /// every `(lo[i], lo[i + half], hi[i], hi[i + half])`. Lengths are
    /// multiples of `2·half`.
    #[inline]
    fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
        default_apply_quad_strided(m, lo, hi, half);
    }
}

/// A complex amplitude type, which can hold any state or operator.
pub trait ComplexScalar: Scalar {}

impl ComplexScalar for C64 {}
impl ComplexScalar for C32 {}

#[inline]
fn default_apply_pair<T: Scalar>(m: &[[T; 2]; 2], lo: &mut [T], hi: &mut [T]) {
    for (a, b) in lo.iter_mut().zip(hi) {
        let (x, y) = (*a, *b);
        *a = m[0][0] * x + m[0][1] * y;
        *b = m[1][0] * x + m[1][1] * y;
    }
}

#[inline]
fn default_apply_quad<T: Scalar>(m: &[[T; 4]; 4], s: [&mut [T]; 4]) {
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
fn default_scale_slice<T: Scalar>(s: &mut [T], f: T) {
    s.iter_mut().for_each(|a| *a *= f);
}

#[inline]
fn default_mul_slices<T: Scalar>(s: &mut [T], factors: &[T]) {
    s.iter_mut().zip(factors).for_each(|(a, &f)| *a *= f);
}

#[inline]
fn default_scale_pattern<T: Scalar>(s: &mut [T], pattern: &[T]) {
    for chunk in s.chunks_exact_mut(pattern.len()) {
        chunk.iter_mut().zip(pattern).for_each(|(a, &f)| *a *= f);
    }
}

#[inline]
fn default_apply_pair_strided<T: Scalar>(m: &[[T; 2]; 2], s: &mut [T], stride: usize) {
    for chunk in s.chunks_exact_mut(2 * stride) {
        let (lo, hi) = chunk.split_at_mut(stride);
        default_apply_pair(m, lo, hi);
    }
}

#[inline]
fn default_apply_quad_strided<T: Scalar>(m: &[[T; 4]; 4], lo: &mut [T], hi: &mut [T], half: usize) {
    let pairs = lo
        .chunks_exact_mut(2 * half)
        .zip(hi.chunks_exact_mut(2 * half));
    for (l, h) in pairs {
        let (s00, s01) = l.split_at_mut(half);
        let (s10, s11) = h.split_at_mut(half);
        default_apply_quad(m, [s00, s01, s10, s11]);
    }
}

/// Generate the seven AVX2+FMA-dispatched [`Scalar`] kernel overrides with
/// portable scalar fallbacks.
macro_rules! impl_avx2_dispatch {
    (
        module = $m:ident,
        width = $width:expr,
        apply_pair = $pair:ident,
        apply_quad = $quad:ident,
        scale_slice = $scale:ident,
        mul_slices = $mul:ident,
        scale_pattern = $pat:ident,
        apply_pair_strided = $pair_s:ident,
        apply_quad_strided = $quad_s:ident $(,)?
    ) => {
        #[inline]
        fn apply_pair(m: &[[Self; 2]; 2], lo: &mut [Self], hi: &mut [Self]) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$pair(m, lo, hi) };
                return;
            }
            default_apply_pair(m, lo, hi);
        }

        #[inline]
        fn apply_quad(m: &[[Self; 4]; 4], s: [&mut [Self]; 4]) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$quad(m, s) };
                return;
            }
            default_apply_quad(m, s);
        }

        #[inline]
        fn scale_slice(s: &mut [Self], f: Self) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$scale(s, f) };
                return;
            }
            default_scale_slice(s, f);
        }

        #[inline]
        fn mul_slices(s: &mut [Self], factors: &[Self]) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$mul(s, factors) };
                return;
            }
            default_mul_slices(s, factors);
        }

        #[inline]
        fn scale_pattern(s: &mut [Self], pattern: &[Self]) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma()
                && valid_pattern_len(pattern.len(), $width)
                && s.len().is_multiple_of(pattern.len())
            {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$pat(s, pattern) };
                return;
            }
            default_scale_pattern(s, pattern);
        }

        #[inline]
        fn apply_pair_strided(m: &[[Self; 2]; 2], s: &mut [Self], stride: usize) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$pair_s(m, s, stride) };
                return;
            }
            default_apply_pair_strided(m, s, stride);
        }

        #[inline]
        fn apply_quad_strided(m: &[[Self; 4]; 4], lo: &mut [Self], hi: &mut [Self], half: usize) {
            #[cfg(target_arch = "x86_64")]
            if avx2_fma() {
                // SAFETY: `avx2_fma()` verified CPU support for AVX2 and FMA.
                unsafe { $m::$quad_s(m, lo, hi, half) };
                return;
            }
            default_apply_quad_strided(m, lo, hi, half);
        }
    };
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: f64 = f64::EPSILON;
    const IS_COMPLEX: bool = false;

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

    impl_avx2_dispatch! {
        module = avx2_real,
        width = 4,
        apply_pair = apply_pair_f64_avx2,
        apply_quad = apply_quad_f64_avx2,
        scale_slice = scale_f64_avx2,
        mul_slices = mul_slices_f64_avx2,
        scale_pattern = scale_pattern_f64_avx2,
        apply_pair_strided = apply_pair_strided_f64_avx2,
        apply_quad_strided = apply_quad_strided_f64_avx2,
    }
}

impl Scalar for C64 {
    const ZERO: Self = C64::new(0.0, 0.0);
    const ONE: Self = C64::new(1.0, 0.0);
    const EPSILON: f64 = f64::EPSILON;
    const IS_COMPLEX: bool = true;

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

    impl_avx2_dispatch! {
        module = avx2_complex,
        width = 2,
        apply_pair = apply_pair_avx2,
        apply_quad = apply_quad_avx2,
        scale_slice = scale_avx2,
        mul_slices = mul_slices_avx2,
        scale_pattern = scale_pattern_avx2,
        apply_pair_strided = apply_pair_strided_avx2,
        apply_quad_strided = apply_quad_strided_avx2,
    }
}

impl Scalar for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const EPSILON: f64 = f32::EPSILON as f64;
    const IS_COMPLEX: bool = false;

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

    impl_avx2_dispatch! {
        module = avx2_real,
        width = 8,
        apply_pair = apply_pair_f32_avx2,
        apply_quad = apply_quad_f32_avx2,
        scale_slice = scale_f32_avx2,
        mul_slices = mul_slices_f32_avx2,
        scale_pattern = scale_pattern_f32_avx2,
        apply_pair_strided = apply_pair_strided_f32_avx2,
        apply_quad_strided = apply_quad_strided_f32_avx2,
    }
}

impl Scalar for C32 {
    const ZERO: Self = C32::new(0.0, 0.0);
    const ONE: Self = C32::new(1.0, 0.0);
    const EPSILON: f64 = f32::EPSILON as f64;
    const IS_COMPLEX: bool = true;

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

    impl_avx2_dispatch! {
        module = avx2_complex,
        width = 4,
        apply_pair = apply_pair_c32_avx2,
        apply_quad = apply_quad_c32_avx2,
        scale_slice = scale_c32_avx2,
        mul_slices = mul_slices_c32_avx2,
        scale_pattern = scale_pattern_c32_avx2,
        apply_pair_strided = apply_pair_strided_c32_avx2,
        apply_quad_strided = apply_quad_strided_c32_avx2,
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
                default_apply_pair(m2, &mut lo_b, &mut hi_b);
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
                default_apply_quad(m4, [b0, b1, b2, b3]);
                for q in 0..4 {
                    assert_close(&a[q], &b[q], tol);
                }
            }
            for f in [vals(7), T::from_real(-2.5), T::ONE] {
                let mut a: Vec<T> = (0..n).map(&vals).collect();
                let mut b = a.clone();
                T::scale_slice(&mut a, f);
                default_scale_slice(&mut b, f);
                assert_close(&a, &b, tol);
            }
            let mut a: Vec<T> = (0..n).map(&vals).collect();
            let mut b = a.clone();
            let factors: Vec<T> = (0..n).map(|i| vals(i + 50)).collect();
            T::mul_slices(&mut a, &factors);
            default_mul_slices(&mut b, &factors);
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
                    default_apply_pair_strided(m2, &mut b, stride);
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
                    default_apply_quad_strided(m4, &mut lo_b, &mut hi_b, half);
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
                    default_scale_pattern(&mut b, pat);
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
