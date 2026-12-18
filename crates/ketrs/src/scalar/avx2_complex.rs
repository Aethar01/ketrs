//! Hand-vectorised AVX2+FMA kernels for complex amplitudes (`Complex64` and `Complex32`).

use super::MAX_PATTERN;
use super::avx2_real::{broadcast_pd, broadcast_ps};
use num_complex::{Complex32 as C32, Complex64 as C64};
use std::arch::x86_64::*;

// ---------------------------------------------------------------------------
// Complex64 (2 amplitudes per __m256d)
// ---------------------------------------------------------------------------

/// `m · x` for two complex doubles `x` in one register and `m` given as
/// `(re, re, re, re)` and `(im, im, im, im)`:
/// `(re·x_re − im·x_im, re·x_im + im·x_re)` by one `fmaddsub`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn cmul(re: __m256d, im: __m256d, x: __m256d) -> __m256d {
    let swapped = _mm256_permute_pd::<0b0101>(x);
    _mm256_fmaddsub_pd(re, x, _mm256_mul_pd(im, swapped))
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
unsafe fn apply_quad_c64_inner(m: &[[C64; 4]; 4], ptrs: [*mut f64; 4], n: usize, is_real: bool) {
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

/// [`Scalar::apply_quad`](super::Scalar::apply_quad) for complex doubles.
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

/// [`Scalar::scale_slice`](super::Scalar::scale_slice) for complex doubles.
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
        for a in &mut s[k..] {
            *a *= f.re;
        }
        return;
    }
    while k + 2 <= n {
        // SAFETY: k + 2 <= n.
        unsafe {
            let x = _mm256_loadu_pd(ptr.add(2 * k));
            _mm256_storeu_pd(ptr.add(2 * k), cmul(re, im, x));
        }
        k += 2;
    }
    for a in &mut s[k..] {
        *a *= f;
    }
}

/// [`Scalar::mul_slices`](super::Scalar::mul_slices) for complex doubles.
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
        } else if m[0][0].im == 0.0 && m[1][1].im == 0.0 && m[0][1].re == 0.0 && m[1][0].re == 0.0 {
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
        let top: [__m256d; 4] =
            std::array::from_fn(|c| _mm256_setr_pd(m[0][c].re, m[0][c].re, m[1][c].re, m[1][c].re));
        let bot: [__m256d; 4] =
            std::array::from_fn(|c| _mm256_setr_pd(m[2][c].re, m[2][c].re, m[3][c].re, m[3][c].re));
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

// ---------------------------------------------------------------------------
// Complex32 (4 amplitudes per __m256)
// ---------------------------------------------------------------------------

/// `m · x` for four complex floats `x` in one register.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn cmul_ps(re: __m256, im: __m256, x: __m256) -> __m256 {
    let swapped = _mm256_permute_ps::<0xB1>(x);
    _mm256_fmaddsub_ps(re, x, _mm256_mul_ps(im, swapped))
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
unsafe fn apply_quad_c32_inner(m: &[[C32; 4]; 4], ptrs: [*mut f32; 4], n: usize, is_real: bool) {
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
        for a in &mut s[k..] {
            *a *= f.re;
        }
        return;
    }
    while k + 4 <= n {
        // SAFETY: k + 4 <= n.
        unsafe {
            let p = ptr.add(2 * k);
            _mm256_storeu_ps(p, cmul_ps(re, im, _mm256_loadu_ps(p)));
        }
        k += 4;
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
pub(super) unsafe fn apply_pair_strided_c32_avx2(m: &[[C32; 2]; 2], s: &mut [C32], stride: usize) {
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
                m[0][0].im, m[0][0].im, m[1][0].im, m[1][0].im, m[0][0].im, m[0][0].im, m[1][0].im,
                m[1][0].im,
            );
            let c1_im = _mm256_setr_ps(
                m[0][1].im, m[0][1].im, m[1][1].im, m[1][1].im, m[0][1].im, m[0][1].im, m[1][1].im,
                m[1][1].im,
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
                m[0][0].im, m[0][0].im, m[0][0].im, m[0][0].im, m[1][0].im, m[1][0].im, m[1][0].im,
                m[1][0].im,
            );
            let c1_im = _mm256_setr_ps(
                m[0][1].im, m[0][1].im, m[0][1].im, m[0][1].im, m[1][1].im, m[1][1].im, m[1][1].im,
                m[1][1].im,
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
            let (lo_ptr, hi_ptr) = (lo.as_mut_ptr().cast::<f32>(), hi.as_mut_ptr().cast::<f32>());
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
            let (lo_ptr, hi_ptr) = (lo.as_mut_ptr().cast::<f32>(), hi.as_mut_ptr().cast::<f32>());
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
            let top = top_re.map(|a| {
                // SAFETY: `a` is `[f32; 8]` (8 valid `f32` elements) and AVX2 is enabled.
                unsafe { _mm256_loadu_ps(a.as_ptr()) }
            });
            let bot = bot_re.map(|a| {
                // SAFETY: `a` is `[f32; 8]` (8 valid `f32` elements) and AVX2 is enabled.
                unsafe { _mm256_loadu_ps(a.as_ptr()) }
            });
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
            let row = |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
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
            let top = top_re.map(|a| {
                // SAFETY: `a` is `[f32; 8]` (8 valid `f32` elements) and AVX2 is enabled.
                unsafe { _mm256_loadu_ps(a.as_ptr()) }
            });
            let bot = bot_re.map(|a| {
                // SAFETY: `a` is `[f32; 8]` (8 valid `f32` elements) and AVX2 is enabled.
                unsafe { _mm256_loadu_ps(a.as_ptr()) }
            });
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
