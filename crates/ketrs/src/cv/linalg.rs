//! Shared dense linear-algebra helpers (real & Hermitian Cholesky
//! factorisations, triangular solves, and Hermitian PD inversion) used across
//! CV simulation engines.

use faer::prelude::Solve;
use faer::{Mat, MatRef, Side};
use num_complex::Complex64 as C64;

/// Matrix dimension threshold above which Cholesky factorisations delegate to
/// blocked `faer` LLT.
const FAER_LLT_MIN_DIM: usize = 16;

/// Lower-triangular Cholesky factor `L` (`L L^T = A`) of a `dim × dim` real
/// symmetric positive-definite matrix (row-major).
///
/// Uses blocked `faer` LLT for `dim >= 16` and a tight scalar loop for smaller
/// matrices. Returns `None` if `A` is not strictly positive definite.
pub(crate) fn cholesky_real(a: &[f64], dim: usize) -> Option<Vec<f64>> {
    if dim >= FAER_LLT_MIN_DIM {
        let m = MatRef::from_row_major_slice(a, dim, dim);
        let llt = m.llt(Side::Lower).ok()?;
        let lf = llt.L();
        let mut l = vec![0.0; dim * dim];
        for i in 0..dim {
            let d = lf[(i, i)];
            if d <= 0.0 || !d.is_finite() {
                return None;
            }
            let row = i * dim;
            for j in 0..=i {
                l[row + j] = lf[(i, j)];
            }
        }
        return Some(l);
    }
    let mut l = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..i {
            let mut s = a[i * dim + j];
            for k in 0..j {
                s -= l[i * dim + k] * l[j * dim + k];
            }
            l[i * dim + j] = s / l[j * dim + j];
        }
        let mut diag = a[i * dim + i];
        for k in 0..i {
            let v = l[i * dim + k];
            diag -= v * v;
        }
        if diag <= 0.0 || !diag.is_finite() {
            return None;
        }
        l[i * dim + i] = diag.sqrt();
    }
    Some(l)
}

/// Lower-triangular Cholesky factor tolerating zero-variance (positive
/// semi-definite) rows with pivot tolerance `1e-14`.
pub(crate) fn cholesky_real_psd(a: &[f64], dim: usize) -> Vec<f64> {
    let mut l = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..i {
            let dj = l[j * dim + j];
            if dj <= 1e-14 {
                l[i * dim + j] = 0.0;
                continue;
            }
            let mut s = a[i * dim + j];
            for k in 0..j {
                s -= l[i * dim + k] * l[j * dim + k];
            }
            l[i * dim + j] = s / dj;
        }
        let mut diag = a[i * dim + i];
        for k in 0..i {
            let v = l[i * dim + k];
            diag -= v * v;
        }
        l[i * dim + i] = diag.max(0.0).sqrt();
    }
    l
}

/// Forward substitution `L y = b` into a caller-provided buffer `y` for a
/// row-major lower-triangular factor `L` (`dim × dim`).
#[inline]
pub(crate) fn forward_solve_into(l: &[f64], dim: usize, b: &[f64], y: &mut [f64]) {
    for i in 0..dim {
        let mut s = b[i];
        let row = i * dim;
        for j in 0..i {
            s -= l[row + j] * y[j];
        }
        y[i] = s / l[row + i];
    }
}

/// Forward substitution `L y = b` for a row-major lower-triangular factor `L`.
pub(crate) fn forward_solve_real(l: &[f64], dim: usize, b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; dim];
    forward_solve_into(l, dim, b, &mut y);
    y
}

/// Compute `‖L^{-1} b‖₂² = b^T (L L^T)^{-1} b` without heap allocation for
/// `dim <= 64`.
pub(crate) fn forward_solve_norm_sqr(l: &[f64], dim: usize, b: &[f64]) -> f64 {
    if dim <= 64 {
        let mut y = [0.0f64; 64];
        let mut sum = 0.0;
        for i in 0..dim {
            let mut s = b[i];
            let row = i * dim;
            for j in 0..i {
                s -= l[row + j] * y[j];
            }
            let yi = s / l[row + i];
            y[i] = yi;
            sum += yi * yi;
        }
        sum
    } else {
        let y = forward_solve_real(l, dim, b);
        y.iter().map(|v| v * v).sum()
    }
}

/// Lower-triangular Cholesky factor `L` (`L L† = A`) of a `dim × dim` complex
/// Hermitian positive-definite matrix (row-major).
///
/// Returns `None` if `A` is not strictly positive definite.
pub(crate) fn cholesky_herm(a: &[C64], dim: usize) -> Option<Vec<C64>> {
    let mut l = vec![C64::new(0.0, 0.0); dim * dim];
    for i in 0..dim {
        for j in 0..i {
            let mut s = a[i * dim + j];
            for k in 0..j {
                s -= l[i * dim + k] * l[j * dim + k].conj();
            }
            l[i * dim + j] = s / l[j * dim + j].re;
        }
        let mut diag = a[i * dim + i].re;
        for k in 0..i {
            diag -= l[i * dim + k].norm_sqr();
        }
        if diag <= 0.0 || !diag.is_finite() {
            return None;
        }
        l[i * dim + i] = C64::new(diag.sqrt(), 0.0);
    }
    Some(l)
}

/// Invert a Hermitian positive-definite matrix given its lower-triangular
/// Cholesky factor `L` (`L L† = A`).
pub(crate) fn invert_from_cholesky_herm(l: &[C64], dim: usize) -> Vec<C64> {
    // First compute L^{-1} (lower triangular).
    let mut linv = vec![C64::new(0.0, 0.0); dim * dim];
    for j in 0..dim {
        linv[j * dim + j] = C64::new(1.0 / l[j * dim + j].re, 0.0);
        for i in (j + 1)..dim {
            let mut s = C64::new(0.0, 0.0);
            for k in j..i {
                s -= l[i * dim + k] * linv[k * dim + j];
            }
            linv[i * dim + j] = s / l[i * dim + i].re;
        }
    }
    // A^{-1} = (L^{-1})† L^{-1}.
    let mut inv = vec![C64::new(0.0, 0.0); dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut s = C64::new(0.0, 0.0);
            for k in j..dim {
                s += linv[k * dim + i].conj() * linv[k * dim + j];
            }
            inv[i * dim + j] = s;
            inv[j * dim + i] = s.conj();
        }
    }
    inv
}

/// Compute `(log(sqrt(det A)), A^{-1})` for a `dim × dim` Hermitian
/// positive-definite matrix `A`, using blocked `faer` LLT for `dim >= 16`.
pub(crate) fn cholesky_logdet_and_invert_herm(a: &[C64], dim: usize) -> Option<(f64, Vec<C64>)> {
    if dim >= FAER_LLT_MIN_DIM {
        let m = MatRef::from_row_major_slice(a, dim, dim);
        let llt = m.llt(Side::Lower).ok()?;
        let lf = llt.L();
        let mut log_sqrt_det = 0.0;
        for i in 0..dim {
            let d = lf[(i, i)].re;
            if d <= 0.0 || !d.is_finite() {
                return None;
            }
            log_sqrt_det += d.ln();
        }
        let mut rhs = Mat::<C64>::from_fn(dim, dim, |i, j| {
            if i == j {
                C64::new(1.0, 0.0)
            } else {
                C64::new(0.0, 0.0)
            }
        });
        llt.solve_in_place(rhs.as_mut());
        let mut inv = vec![C64::new(0.0, 0.0); dim * dim];
        for i in 0..dim {
            let row = i * dim;
            for j in 0..dim {
                inv[row + j] = rhs[(i, j)];
            }
        }
        return Some((log_sqrt_det, inv));
    }
    let l = cholesky_herm(a, dim)?;
    let log_sqrt_det: f64 = (0..dim).map(|i| l[i * dim + i].re.ln()).sum();
    let inv = invert_from_cholesky_herm(&l, dim);
    Some((log_sqrt_det, inv))
}
