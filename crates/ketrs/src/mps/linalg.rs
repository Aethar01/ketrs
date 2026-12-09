//! Dense linear algebra for MPS tensors, with explicit parallelism.
//!
//! MPS matrices are mostly small (a few hundred rows at most), where
//! spawning threads costs more than it saves: DMRG ran 4× slower with faer's
//! default parallel settings. faer only offers that setting globally, so
//! these wrappers call its lower-level routines with a per-call choice:
//! sequential below [`PARALLEL_SIZE`], faer's global setting above.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::linalg::svd::{ComputeSvdVectors, SvdError, SvdParams, svd as faer_svd, svd_scratch};
use faer::traits::Conjugate;
use faer::{Accum, Conj, Mat, MatRef, Par, Side, Spec};
use num_complex::Complex64 as C64;

/// Matrices with at least this many entries (rows × columns of the larger
/// operand) use faer's global parallelism.
const PARALLEL_SIZE: usize = 256 * 256;

fn par(size: usize) -> Par {
    if size >= PARALLEL_SIZE {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    }
}

/// `a · b`. Either side may be a conjugated or transposed view.
pub(crate) fn matmul<L, R>(a: MatRef<'_, L>, b: MatRef<'_, R>) -> Mat<C64>
where
    L: Conjugate<Canonical = C64>,
    R: Conjugate<Canonical = C64>,
{
    let mut out = Mat::<C64>::zeros(a.nrows(), b.ncols());
    let flops = a.nrows() * a.ncols() * b.ncols();
    let par_mode = if flops >= 1 << 26 {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    faer_matmul(
        out.as_mut(),
        Accum::Replace,
        a,
        b,
        C64::new(1.0, 0.0),
        par_mode,
    );
    out
}

/// Matrices with at least this many entries are factorised by QR in
/// parallel. On six free cores faer's parallel QR took 35 ms on a 4800 × 256
/// matrix against 52 ms sequentially, and 189 against 385 ms at 9600 × 512;
/// at 1600 × 128 it was slower (3.8 against 2.3 ms on three threads), and
/// far slower when other processes shared the cores.
const QR_PARALLEL_SIZE: usize = 1 << 20;

/// The triangular factor `R` (`min(m, n) × n`) of `a = Q R`.
pub(crate) fn qr_r(a: MatRef<'_, C64>) -> Mat<C64> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let par = if m * n >= QR_PARALLEL_SIZE {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    let mut factors = a.to_owned();
    let block = recommended_block_size::<C64>(m, n);
    let mut coeffs = Mat::<C64>::zeros(block, k);
    let req = qr_in_place_scratch::<C64>(m, n, block, par, Default::default());
    let mut buffer = MemBuffer::new(req);
    qr_in_place(
        factors.as_mut(),
        coeffs.as_mut(),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    );
    Mat::from_fn(k, n, |i, j| {
        if i <= j {
            factors[(i, j)]
        } else {
            C64::new(0.0, 0.0)
        }
    })
}

/// Thin QR factorisation `a = Q R` (`Q` is `m × k`, `R` is `k × n` with
/// `k = min(m, n)`), running sequentially below [`QR_PARALLEL_SIZE`] so small
/// MPS matrices never pay faer's global thread-pool wakeup overhead.
pub(crate) fn thin_qr(a: MatRef<'_, C64>) -> (Mat<C64>, Mat<C64>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    if k == 0 {
        return (Mat::zeros(m, 0), Mat::zeros(0, n));
    }
    let par = if m * n >= QR_PARALLEL_SIZE {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    let mut factors = a.to_owned();
    let block = recommended_block_size::<C64>(m, n);
    let mut coeffs = Mat::<C64>::zeros(block, k);
    let req = qr_in_place_scratch::<C64>(m, n, block, par, Default::default());
    let mut buffer = MemBuffer::new(req);
    qr_in_place(
        factors.as_mut(),
        coeffs.as_mut(),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    );
    let r = Mat::from_fn(k, n, |i, j| {
        if i <= j {
            factors[(i, j)]
        } else {
            C64::new(0.0, 0.0)
        }
    });
    let mut q = Mat::<C64>::from_fn(m, k, |i, j| {
        if i == j {
            C64::new(1.0, 0.0)
        } else {
            C64::new(0.0, 0.0)
        }
    });
    let req_q = apply_block_householder_sequence_on_the_left_in_place_scratch::<C64>(m, block, k);
    let mut buf_q = MemBuffer::new(req_q);
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        factors.as_ref().subcols(0, k),
        coeffs.as_ref(),
        Conj::No,
        q.as_mut(),
        par,
        MemStack::new(&mut buf_q),
    );
    (q, r)
}

/// Eigendecomposition `a = U diag(λ) U†` of a Hermitian matrix (reading the
/// lower triangle), running sequentially for `n < 256` to avoid thread-pool
/// contention on small local/subspace matrices.
pub(crate) fn hermitian_evd(a: MatRef<'_, C64>) -> (Vec<f64>, Mat<C64>) {
    let n = a.nrows();
    debug_assert_eq!(n, a.ncols());
    if n == 0 {
        return (Vec::new(), Mat::zeros(0, 0));
    }
    let par = if n >= 1024 {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    let mut s = Diag::<C64>::zeros(n);
    let mut u = Mat::<C64>::zeros(n, n);
    let params = Default::default();
    let req = self_adjoint_evd_scratch::<C64>(n, ComputeEigenvectors::Yes, par, params);
    let mut buf = MemBuffer::new(req);
    self_adjoint_evd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut buf),
        params,
    )
    .expect("Hermitian eigendecomposition converges");
    let vals = (0..n).map(|k| s.column_vector()[k].re).collect();
    (vals, u)
}

/// Real symmetric eigendecomposition `a = U diag(λ) Uᵀ` (sequential for `n < 256`).
pub(crate) fn symmetric_evd_f64(a: MatRef<'_, f64>) -> (Vec<f64>, Mat<f64>) {
    let n = a.nrows();
    debug_assert_eq!(n, a.ncols());
    if n == 0 {
        return (Vec::new(), Mat::zeros(0, 0));
    }
    let par = if n >= 1024 {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    let mut s = Diag::<f64>::zeros(n);
    let mut u = Mat::<f64>::zeros(n, n);
    let params = Default::default();
    let req = self_adjoint_evd_scratch::<f64>(n, ComputeEigenvectors::Yes, par, params);
    let mut buf = MemBuffer::new(req);
    self_adjoint_evd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        par,
        MemStack::new(&mut buf),
        params,
    )
    .expect("symmetric eigendecomposition converges");
    let vals = (0..n).map(|k| s.column_vector()[k]).collect();
    (vals, u)
}

/// Orthonormal rows spanning the orthogonal complement of the row space of
/// `basis` (`b × n`, rows orthonormal): the last `n − b` columns of the
/// unitary factor of `basis† = Q R`, conjugate-transposed.
pub(crate) fn complement_rows(basis: MatRef<'_, C64>) -> Mat<C64> {
    let (b, n) = (basis.nrows(), basis.ncols());
    let rest = n.saturating_sub(b);
    if rest == 0 {
        return Mat::zeros(0, n);
    }
    let qr = basis.adjoint().qr();
    // Q [0; I], applying Q's reflections to the last columns of I only.
    let mut columns = Mat::<C64>::from_fn(n, rest, |i, j| {
        if i == b + j {
            C64::new(1.0, 0.0)
        } else {
            C64::new(0.0, 0.0)
        }
    });
    let blocks = qr.Q_coeff().nrows();
    let req = apply_block_householder_sequence_on_the_left_in_place_scratch::<C64>(n, blocks, rest);
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        qr.Q_basis(),
        qr.Q_coeff(),
        Conj::No,
        columns.as_mut(),
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(req)),
    );
    columns.adjoint().to_owned()
}

/// `(U, s, V)` of a thin SVD.
type Svd = (Mat<C64>, Vec<f64>, Mat<C64>);

/// `(U, s, V)` of a thin SVD, `U` only if asked for.
type MaybeLeftSvd = (Option<Mat<C64>>, Vec<f64>, Mat<C64>);

/// The thin SVD `a = U diag(s) V†`, with singular values in decreasing
/// order.
///
/// faer's divide-and-conquer SVD can fail on finite, rank-deficient
/// matrices, such as two-site tensors after a subspace expansion pads a bond
/// with directions of zero weight: it either stops with `NoConvergence` or
/// reports success with NaN singular vectors. Either is caught here, and the
/// SVD is retried with plain QR iteration, then on the triangular factor of
/// a QR decomposition, and last through the eigendecomposition of the
/// smaller Gram matrix, which loses the relative accuracy of singular values
/// below √ε of the largest (those are truncated anyway). Only non-finite
/// input panics.
pub(crate) fn thin_svd(a: MatRef<'_, C64>) -> Svd {
    if let Ok((Some(u), s, v)) = try_svd(a, Default::default(), true) {
        return (u, s, v);
    }
    assert!(
        all_finite(a),
        "MPS tensor has non-finite entries: the state has diverged"
    );
    let mut params = <SvdParams as faer::Auto<C64>>::auto();
    params.recursion_threshold = usize::MAX;
    if let Ok((Some(u), s, v)) = try_svd(a, params.into(), true) {
        return (u, s, v);
    }
    if let Some(out) = svd_via_qr(a) {
        return out;
    }
    svd_via_gram(a)
}

/// The singular values and right singular vectors `V` of `a`: the thin
/// SVD without `U`, which faer then doesn't compute (15–25% faster on
/// square matrices of a few hundred). Falls back as [`thin_svd`] does.
pub(crate) fn right_svd(a: MatRef<'_, C64>) -> (Vec<f64>, Mat<C64>) {
    if let Ok((_, s, v)) = try_svd(a, Default::default(), false) {
        return (s, v);
    }
    let (_, s, v) = thin_svd(a);
    (s, v)
}

fn try_svd(
    a: MatRef<'_, C64>,
    params: Spec<SvdParams, C64>,
    left: bool,
) -> Result<MaybeLeftSvd, SvdError> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    let par = par(m * n);
    let mut u = left.then(|| Mat::<C64>::zeros(m, k));
    let mut v = Mat::<C64>::zeros(n, k);
    let mut s = Diag::<C64>::zeros(k);
    let left_vectors = if left {
        ComputeSvdVectors::Thin
    } else {
        ComputeSvdVectors::No
    };
    let req = svd_scratch::<C64>(m, n, left_vectors, ComputeSvdVectors::Thin, par, params);
    let mut buffer = MemBuffer::new(req);
    faer_svd(
        a,
        s.as_mut(),
        u.as_mut().map(|u| u.as_mut()),
        Some(v.as_mut()),
        par,
        MemStack::new(&mut buffer),
        params,
    )?;
    let s: Vec<f64> = (0..k).map(|i| s.column_vector()[i].re).collect();
    let finite_u = u.as_ref().is_none_or(|u| all_finite(u.as_ref()));
    if !(s.iter().all(|x| x.is_finite()) && finite_u && all_finite(v.as_ref())) {
        return Err(SvdError::NoConvergence);
    }
    Ok((u, s, v))
}

/// SVD of the square triangular factor: `a = Q R` (tall) or `a† = Q R`
/// (wide), with the factor's singular vectors rotated back by `Q`.
fn svd_via_qr(a: MatRef<'_, C64>) -> Option<Svd> {
    if a.nrows() >= a.ncols() {
        let qr = a.qr();
        let (ur, s, v) = try_svd(qr.thin_R(), Default::default(), true).ok()?;
        let ur = ur.expect("left vectors");
        Some((matmul(qr.compute_thin_Q().as_ref(), ur.as_ref()), s, v))
    } else {
        let qr = a.adjoint().qr();
        let r = qr.thin_R().adjoint().to_owned();
        let (u, s, w) = try_svd(r.as_ref(), Default::default(), true).ok()?;
        let u = u.expect("left vectors");
        Some((u, s, matmul(qr.compute_thin_Q().as_ref(), w.as_ref())))
    }
}

fn svd_via_gram(a: MatRef<'_, C64>) -> Svd {
    let wide = a.nrows() < a.ncols();
    // b is the tall one of a and a†; b = U s V†.
    let b = if wide {
        a.adjoint().to_owned()
    } else {
        a.to_owned()
    };
    let gram = matmul(b.adjoint(), b.as_ref());
    let eig = gram
        .self_adjoint_eigen(Side::Lower)
        .expect("Hermitian eigendecomposition converges");
    let k = b.ncols();
    let order: Vec<usize> = (0..k).rev().collect(); // eigenvalues ascend
    let s: Vec<f64> = order
        .iter()
        .map(|&i| eig.S().column_vector()[i].re.max(0.0).sqrt())
        .collect();
    let v = Mat::<C64>::from_fn(k, k, |i, j| eig.U()[(i, order[j])]);
    // b V = U diag(s): orthonormalise its columns by QR rather than dividing
    // by s, which would blow up the directions with s ≈ 0. R is then
    // diagonal up to rounding, and its phases go into U.
    let bv = matmul(b.as_ref(), v.as_ref());
    let qr = bv.qr();
    let mut u = qr.compute_thin_Q();
    let r = qr.thin_R();
    for j in 0..k {
        let d = r[(j, j)];
        if d.norm() > 0.0 {
            let phase = d / d.norm();
            for i in 0..u.nrows() {
                u[(i, j)] *= phase;
            }
        }
    }
    if wide { (v, s, u) } else { (u, s, v) }
}

fn all_finite(a: MatRef<'_, C64>) -> bool {
    (0..a.ncols()).all(|j| (0..a.nrows()).all(|i| a[(i, j)].is_finite()))
}

/// Real `f64` matrix product `a · b`.
pub(crate) fn matmul_f64(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(a.nrows(), b.ncols());
    let flops = a.nrows() * a.ncols() * b.ncols();
    let par_mode = if flops >= 1 << 26 {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    faer_matmul(out.as_mut(), Accum::Replace, a, b, 1.0, par_mode);
    out
}

/// Real `f64` thin QR factorisation `a = Q R` (`Q` is `m × k`, `R` is
/// `k × n` with `k = min(m, n)`).
pub(crate) fn thin_qr_f64(a: MatRef<'_, f64>) -> (Mat<f64>, Mat<f64>) {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    if k == 0 {
        return (Mat::zeros(m, 0), Mat::zeros(0, n));
    }
    let par = if m * n >= QR_PARALLEL_SIZE {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    };
    let mut factors = a.to_owned();
    let block = recommended_block_size::<f64>(m, n);
    let mut coeffs = Mat::<f64>::zeros(block, k);
    let req = qr_in_place_scratch::<f64>(m, n, block, par, Default::default());
    let mut buffer = MemBuffer::new(req);
    qr_in_place(
        factors.as_mut(),
        coeffs.as_mut(),
        par,
        MemStack::new(&mut buffer),
        Default::default(),
    );
    let r = Mat::from_fn(k, n, |i, j| if i <= j { factors[(i, j)] } else { 0.0 });
    let mut q = Mat::<f64>::from_fn(m, k, |i, j| if i == j { 1.0 } else { 0.0 });
    let req_q = apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(m, block, k);
    let mut buf_q = MemBuffer::new(req_q);
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        factors.as_ref().subcols(0, k),
        coeffs.as_ref(),
        Conj::No,
        q.as_mut(),
        par,
        MemStack::new(&mut buf_q),
    );
    (q, r)
}

/// `(U, s, V)` of a real thin SVD.
type SvdF64 = (Mat<f64>, Vec<f64>, Mat<f64>);

/// Real `f64` thin SVD `a = U diag(s) Vᵀ` with singular values in decreasing
/// order and the same numerical fallbacks as [`thin_svd`].
pub(crate) fn thin_svd_f64(a: MatRef<'_, f64>) -> SvdF64 {
    if let Ok(out) = try_svd_f64(a, Default::default()) {
        return out;
    }
    assert!(
        all_finite_f64(a),
        "MPS tensor has non-finite entries: the state has diverged"
    );
    let mut params = <SvdParams as faer::Auto<f64>>::auto();
    params.recursion_threshold = usize::MAX;
    if let Ok(out) = try_svd_f64(a, params.into()) {
        return out;
    }
    if let Some(out) = svd_via_qr_f64(a) {
        return out;
    }
    svd_via_gram_f64(a)
}

fn try_svd_f64(a: MatRef<'_, f64>, params: Spec<SvdParams, f64>) -> Result<SvdF64, SvdError> {
    let (m, n) = (a.nrows(), a.ncols());
    let k = m.min(n);
    if k == 0 {
        return Ok((Mat::zeros(m, 0), Vec::new(), Mat::zeros(n, 0)));
    }
    let par = par(m * n);
    let mut u = Mat::<f64>::zeros(m, k);
    let mut v = Mat::<f64>::zeros(n, k);
    let mut s = Diag::<f64>::zeros(k);
    let req = svd_scratch::<f64>(
        m,
        n,
        ComputeSvdVectors::Thin,
        ComputeSvdVectors::Thin,
        par,
        params,
    );
    let mut buffer = MemBuffer::new(req);
    faer_svd(
        a,
        s.as_mut(),
        Some(u.as_mut()),
        Some(v.as_mut()),
        par,
        MemStack::new(&mut buffer),
        params,
    )?;
    let s: Vec<f64> = (0..k).map(|i| s.column_vector()[i]).collect();
    if !(s.iter().all(|x| x.is_finite())
        && all_finite_f64(u.as_ref())
        && all_finite_f64(v.as_ref()))
    {
        return Err(SvdError::NoConvergence);
    }
    Ok((u, s, v))
}

fn svd_via_qr_f64(a: MatRef<'_, f64>) -> Option<(Mat<f64>, Vec<f64>, Mat<f64>)> {
    if a.nrows() >= a.ncols() {
        let (q, r) = thin_qr_f64(a);
        let (ur, s, v) = try_svd_f64(r.as_ref(), Default::default()).ok()?;
        Some((matmul_f64(q.as_ref(), ur.as_ref()), s, v))
    } else {
        let (q, r) = thin_qr_f64(a.transpose());
        let rt = r.transpose().to_owned();
        let (u, s, w) = try_svd_f64(rt.as_ref(), Default::default()).ok()?;
        Some((u, s, matmul_f64(q.as_ref(), w.as_ref())))
    }
}

fn svd_via_gram_f64(a: MatRef<'_, f64>) -> (Mat<f64>, Vec<f64>, Mat<f64>) {
    let wide = a.nrows() < a.ncols();
    let b = if wide {
        a.transpose().to_owned()
    } else {
        a.to_owned()
    };
    let gram = matmul_f64(b.transpose(), b.as_ref());
    let (eigvals, eigvecs) = symmetric_evd_f64(gram.as_ref());
    let k = b.ncols();
    let order: Vec<usize> = (0..k).rev().collect();
    let s: Vec<f64> = order.iter().map(|&i| eigvals[i].max(0.0).sqrt()).collect();
    let v = Mat::<f64>::from_fn(k, k, |i, j| eigvecs[(i, order[j])]);
    let bv = matmul_f64(b.as_ref(), v.as_ref());
    let (mut u, r) = thin_qr_f64(bv.as_ref());
    for j in 0..k {
        if r[(j, j)] < 0.0 {
            for i in 0..u.nrows() {
                u[(i, j)] = -u[(i, j)];
            }
        }
    }
    if wide { (v, s, u) } else { (u, s, v) }
}

fn all_finite_f64(a: MatRef<'_, f64>) -> bool {
    (0..a.ncols()).all(|j| (0..a.nrows()).all(|i| a[(i, j)].is_finite()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(m: usize, n: usize, seed: u64) -> Mat<C64> {
        let mut x = seed;
        let mut next = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        Mat::from_fn(m, n, |_, _| C64::new(next(), next()))
    }

    fn check(a: &Mat<C64>, (u, s, v): (Mat<C64>, Vec<f64>, Mat<C64>), tol: f64) {
        let k = s.len();
        assert_eq!((u.ncols(), v.ncols()), (k, k));
        assert!(s.windows(2).all(|w| w[0] >= w[1]));
        let us = Mat::from_fn(u.nrows(), k, |i, j| u[(i, j)] * s[j]);
        let back = matmul(us.as_ref(), v.adjoint());
        let err = (0..a.nrows())
            .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
            .map(|(i, j)| (back[(i, j)] - a[(i, j)]).norm())
            .fold(0.0, f64::max);
        assert!(err < tol, "reconstruction error {err}");
        let uu = matmul(u.adjoint(), u.as_ref());
        let vv = matmul(v.adjoint(), v.as_ref());
        for i in 0..k {
            for j in 0..k {
                let id = if i == j { 1.0 } else { 0.0 };
                assert!((uu[(i, j)].re - id).abs() < tol && (vv[(i, j)].re - id).abs() < tol);
            }
        }
    }

    #[test]
    fn complement_rows_complete_an_orthonormal_basis() {
        for (b, n) in [(3, 10), (0, 4), (6, 6), (1, 2)] {
            let basis = random(n, b.max(1), (b * 31 + n) as u64)
                .qr()
                .compute_thin_Q()
                .adjoint()
                .to_owned();
            let basis = basis.as_ref().subrows(0, b);
            let rest = complement_rows(basis);
            assert_eq!((rest.nrows(), rest.ncols()), (n - b, n));
            // Together, a unitary: orthonormal rows, orthogonal to the basis.
            let gram = matmul(rest.as_ref(), rest.adjoint());
            let identity = Mat::<C64>::identity(n - b, n - b);
            assert!((gram - identity).norm_max() < 1e-12);
            assert!(b == 0 || matmul(rest.as_ref(), basis.adjoint()).norm_max() < 1e-12);
        }
    }

    #[test]
    fn right_svd_matches_the_thin_svd() {
        for (m, n) in [(30, 30), (40, 12), (12, 40)] {
            let a = random(m, n, (m * 13 + n) as u64);
            let (_, s_full, v_full) = thin_svd(a.as_ref());
            let (s, v) = right_svd(a.as_ref());
            assert_eq!(s, s_full);
            // Equal right singular vectors, as the SVD is the same one.
            assert!((v - v_full).norm_max() < 1e-12);
        }
    }

    #[test]
    fn qr_factor_is_triangular_with_the_same_gram_matrix() {
        // Tall (blocked), wide, and smaller than one block.
        for (m, n) in [(300, 40), (12, 30), (9, 5)] {
            let a = random(m, n, (m * 7 + n) as u64);
            let r = qr_r(a.as_ref());
            assert_eq!((r.nrows(), r.ncols()), (m.min(n), n));
            for i in 0..r.nrows() {
                for j in 0..i {
                    assert_eq!(r[(i, j)], C64::new(0.0, 0.0));
                }
            }
            let (want, got) = (
                matmul(a.adjoint(), a.as_ref()),
                matmul(r.adjoint(), r.as_ref()),
            );
            let diff = (want - got).norm_max();
            assert!(diff < 1e-11, "{m} × {n}: {diff}");
        }
    }

    #[test]
    fn svd_fallbacks_reconstruct_tall_and_wide_matrices() {
        for (m, n) in [(40, 12), (12, 40), (20, 20)] {
            let a = random(m, n, (m * 100 + n) as u64);
            check(&a, thin_svd(a.as_ref()), 1e-12);
            check(&a, svd_via_qr(a.as_ref()).unwrap(), 1e-12);
            check(&a, svd_via_gram(a.as_ref()), 1e-10);
        }
    }

    #[test]
    fn svd_fallbacks_handle_rank_deficient_matrices() {
        // Rank 5 with zero-padded rows and columns, as after an expansion.
        let (m, n, rank) = (48, 36, 5);
        let x = random(m - 8, rank, 7);
        let y = random(rank, n - 6, 8);
        let core = matmul(x.as_ref(), y.as_ref());
        let a = Mat::from_fn(m, n, |i, j| {
            if i < m - 8 && j < n - 6 {
                core[(i, j)]
            } else {
                C64::new(0.0, 0.0)
            }
        });
        check(&a, thin_svd(a.as_ref()), 1e-12);
        check(&a, svd_via_qr(a.as_ref()).unwrap(), 1e-12);
        check(&a, svd_via_gram(a.as_ref()), 1e-7);
    }

    #[test]
    fn real_qr_and_svd_reconstruct_tall_wide_and_rank_deficient_matrices() {
        let mut x = 19u64;
        let mut next = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for (m, n) in [(32, 12), (12, 32), (20, 20)] {
            let a = Mat::<f64>::from_fn(m, n, |_, _| next());
            let (q, r) = thin_qr_f64(a.as_ref());
            assert!((matmul_f64(q.as_ref(), r.as_ref()) - &a).norm_max() < 1e-12);
            let k = m.min(n);
            assert!(
                (matmul_f64(q.transpose(), q.as_ref()) - Mat::<f64>::identity(k, k)).norm_max()
                    < 1e-12
            );
            for (u, s, v) in [
                thin_svd_f64(a.as_ref()),
                svd_via_qr_f64(a.as_ref()).unwrap(),
                svd_via_gram_f64(a.as_ref()),
            ] {
                let us = Mat::from_fn(m, k, |i, j| u[(i, j)] * s[j]);
                assert!((matmul_f64(us.as_ref(), v.transpose()) - &a).norm_max() < 1e-10);
            }
        }
    }
}
