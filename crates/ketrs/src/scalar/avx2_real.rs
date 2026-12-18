//! Hand-vectorised AVX2+FMA kernels for real amplitudes (`f64` and `f32`).

use super::{MAX_PATTERN, default_apply_quad};
use std::arch::x86_64::*;

/// Broadcast the low (`HIGH = false`) or high 128-bit lane of `v` (`__m256d`).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn broadcast_pd<const HIGH: bool>(v: __m256d) -> __m256d {
    if HIGH {
        _mm256_permute2f128_pd::<0x11>(v, v)
    } else {
        _mm256_permute2f128_pd::<0x00>(v, v)
    }
}

/// Broadcast the low (`HIGH = false`) or high 128-bit lane of `v` (`__m256`).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn broadcast_ps<const HIGH: bool>(v: __m256) -> __m256 {
    if HIGH {
        _mm256_permute2f128_ps::<0x11>(v, v)
    } else {
        _mm256_permute2f128_ps::<0x00>(v, v)
    }
}

// ---------------------------------------------------------------------------
// f64 (4 amplitudes per __m256d)
// ---------------------------------------------------------------------------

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
pub(super) unsafe fn apply_pair_strided_f64_avx2(m: &[[f64; 2]; 2], s: &mut [f64], stride: usize) {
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
            let row = |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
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

// ---------------------------------------------------------------------------
// f32 (8 amplitudes per __m256)
// ---------------------------------------------------------------------------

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
pub(super) unsafe fn apply_pair_strided_f32_avx2(m: &[[f32; 2]; 2], s: &mut [f32], stride: usize) {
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
            let row = |r: usize| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2] + m[r][3] * v[3];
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
            default_apply_quad(m, [s00, s01, s10, s11]);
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
