//! Scalar abstraction for real (`f64`) and complex (`Complex64`) qudit MPS/MPO
//! linear algebra, enabling a zero-overhead automatic `f64` fast path.

use crate::mps::linalg::{
    matmul, matmul_f64, matmul_seq, thin_qr, thin_qr_f64, thin_svd, thin_svd_f64,
};
use crate::scalar::Scalar;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;

/// Linear algebra primitives for `f64` and `Complex64` qudit MPS/MPO operations.
pub(crate) trait QuditScalar: Scalar + faer::traits::ComplexField {
    /// `a · b`.
    fn q_matmul(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// `a† · b`.
    fn q_matmul_adj_left(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// Sequential `a† · b` for callers already inside a Rayon parallel loop.
    fn q_matmul_adj_left_seq(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// Sequential `a · bᵀ` for callers already inside a Rayon parallel loop.
    fn q_matmul_trans_right_seq(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// `a* · bᵀ`.
    fn q_matmul_conj_left_trans_right(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// Sequential `a* · bᵀ` for callers already inside a Rayon parallel loop.
    fn q_matmul_conj_left_trans_right_seq(a: MatRef<'_, Self>, b: MatRef<'_, Self>) -> Mat<Self>;
    /// `dst = a · b` with explicit parallelism.
    fn q_matmul_into(dst: MatMut<'_, Self>, a: MatRef<'_, Self>, b: MatRef<'_, Self>, par: Par);
    /// Thin QR `a = Q R` (`Q` has orthonormal columns).
    fn q_thin_qr(a: MatRef<'_, Self>) -> (Mat<Self>, Mat<Self>);
    /// Thin LQ `a = L Q` (`Q` has orthonormal rows).
    fn q_thin_lq(a: MatRef<'_, Self>) -> (Mat<Self>, Mat<Self>);
    /// Thin SVD `a = U diag(s) V†`.
    fn q_thin_svd(a: MatRef<'_, Self>) -> (Mat<Self>, Vec<f64>, Mat<Self>);
    /// Multiply a scalar by an `f64`.
    fn scale_real(self, s: f64) -> Self;
    /// `dst[k] += coeff * src[k]` for a sparse MPO coefficient.
    fn mpo_axpy_slice(dst: &mut [Self], src: &[Self], coeff: C64, mpo_is_real: bool);
    /// Convert a `Mat<Self>` into a row-major `Vec<Self>`.
    fn mat_to_row_major(m: MatRef<'_, Self>) -> Vec<Self> {
        let mut out = Vec::with_capacity(m.nrows() * m.ncols());
        for i in 0..m.nrows() {
            for j in 0..m.ncols() {
                out.push(m[(i, j)]);
            }
        }
        out
    }
}

#[inline]
fn matmul_f64_seq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), b.ncols());
    faer_matmul(out.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    out
}

impl QuditScalar for f64 {
    #[inline]
    fn q_matmul(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        matmul_f64(a, b)
    }

    #[inline]
    fn q_matmul_adj_left(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        matmul_f64(a.transpose(), b)
    }

    #[inline]
    fn q_matmul_adj_left_seq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        matmul_f64_seq(a.transpose(), b)
    }

    #[inline]
    fn q_matmul_trans_right_seq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        matmul_f64_seq(a, b.transpose())
    }

    #[inline]
    fn q_matmul_conj_left_trans_right(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        matmul_f64(a, b.transpose())
    }

    #[inline]
    fn q_matmul_conj_left_trans_right_seq(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
        matmul_f64_seq(a, b.transpose())
    }

    #[inline]
    fn q_matmul_into(dst: MatMut<'_, f64>, a: MatRef<'_, f64>, b: MatRef<'_, f64>, par: Par) {
        faer_matmul(dst, Accum::Replace, a, b, 1.0, par);
    }

    #[inline]
    fn q_thin_qr(a: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
        thin_qr_f64(a)
    }

    #[inline]
    fn q_thin_lq(a: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
        let (q, r) = thin_qr_f64(a.transpose());
        (r.transpose().to_owned(), q.transpose().to_owned())
    }

    #[inline]
    fn q_thin_svd(a: MatRef<'_, f64>) -> (Mat<f64>, Vec<f64>, Mat<f64>) {
        thin_svd_f64(a)
    }

    #[inline]
    fn scale_real(self, s: f64) -> f64 {
        self * s
    }

    #[inline]
    fn mpo_axpy_slice(dst: &mut [f64], src: &[f64], coeff: C64, _mpo_is_real: bool) {
        let f = coeff.re;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d += f * s;
        }
    }
}

impl QuditScalar for C64 {
    #[inline]
    fn q_matmul(a: MatRef<'_, C64>, b: MatRef<'_, C64>) -> Mat<C64> {
        matmul(a, b)
    }

    #[inline]
    fn q_matmul_adj_left(a: MatRef<'_, C64>, b: MatRef<'_, C64>) -> Mat<C64> {
        matmul(a.adjoint(), b)
    }

    #[inline]
    fn q_matmul_adj_left_seq(a: MatRef<'_, C64>, b: MatRef<'_, C64>) -> Mat<C64> {
        matmul_seq(a.adjoint(), b)
    }

    #[inline]
    fn q_matmul_trans_right_seq(a: MatRef<'_, C64>, b: MatRef<'_, C64>) -> Mat<C64> {
        matmul_seq(a, b.transpose())
    }

    #[inline]
    fn q_matmul_conj_left_trans_right(a: MatRef<'_, C64>, b: MatRef<'_, C64>) -> Mat<C64> {
        matmul(a.conjugate(), b.transpose())
    }

    #[inline]
    fn q_matmul_conj_left_trans_right_seq(a: MatRef<'_, C64>, b: MatRef<'_, C64>) -> Mat<C64> {
        matmul_seq(a.conjugate(), b.transpose())
    }

    #[inline]
    fn q_matmul_into(dst: MatMut<'_, C64>, a: MatRef<'_, C64>, b: MatRef<'_, C64>, par: Par) {
        faer_matmul(dst, Accum::Replace, a, b, C64::new(1.0, 0.0), par);
    }

    #[inline]
    fn q_thin_qr(a: MatRef<'_, C64>) -> (Mat<C64>, Mat<C64>) {
        thin_qr(a)
    }

    #[inline]
    fn q_thin_lq(a: MatRef<'_, C64>) -> (Mat<C64>, Mat<C64>) {
        let (q, r) = thin_qr(a.adjoint().to_owned().as_ref());
        (r.adjoint().to_owned(), q.adjoint().to_owned())
    }

    #[inline]
    fn q_thin_svd(a: MatRef<'_, C64>) -> (Mat<C64>, Vec<f64>, Mat<C64>) {
        thin_svd(a)
    }

    #[inline]
    fn scale_real(self, s: f64) -> C64 {
        self * s
    }

    #[inline]
    fn mpo_axpy_slice(dst: &mut [C64], src: &[C64], coeff: C64, mpo_is_real: bool) {
        if mpo_is_real || coeff.im == 0.0 {
            let f = coeff.re;
            for (d, &s) in dst.iter_mut().zip(src) {
                d.re += f * s.re;
                d.im += f * s.im;
            }
        } else {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += coeff * s;
            }
        }
    }
}
