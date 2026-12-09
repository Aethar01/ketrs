//! Generalized local eigensolver (`H x = E N x`) and generalized time-evolution
//! solver (`i N dx/dt = H x`) for periodic-trace MPS.
//!
//! Because periodic MPS local environments have a non-identity Hermitian positive
//! semidefinite metric `N` (which may also be rank-deficient on gauge-redundant
//! or degenerate states like GHZ), both solvers:
//!
//! 1. Use a fast exact dense path for small local dimension (`dim ≤ DIRECT_DIM`),
//!    projecting strictly onto the positive range of `N` (`λ > null_tol * λ_max`)
//!    so null-space ghost eigenvalues are impossible.
//! 2. For larger dimensions:
//!    - Eigensolver: **Generalized Davidson** (subspace Rayleigh–Ritz) with
//!      canonical orthogonalization of the projected `N_V = V† N V`, optional
//!      CG preconditioning on `(N + η I) w = r`, and strict variational
//!      monotonicity (`E ≤ E(v0)`).
//!    - Time evolution: **N-inner-product Lanczos** with inner CG solve for
//!      `N w = H v_k`, full N-reorthogonalization, and exact tridiagonal matrix
//!      exponential `exp(-i T dt) e_1`, conserving both N-norm and energy.

use crate::error::Error;
use crate::mps::linalg::{hermitian_evd, matmul};
use crate::statevector::eigen::{EigenOptions, Ritz, lanczos_lowest_from};
use crate::statevector::evolve::krylov_evolve;
use crate::statevector::krylov::{LinearOperator, dot, norm};
use faer::Mat;
use num_complex::Complex64 as C64;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Local vector dimensions up to this threshold are solved directly via dense
/// eigendecomposition of `N` and projected `H`.
const DIRECT_DIM: usize = 96;

/// Relative null-space threshold for canonical orthogonalization of `N`.
const NULL_TOL: f64 = 1e-10;

/// Maximum Davidson subspace size before thick restart.
const DAVIDSON_MAX_SUBSPACE: usize = 36;

/// Vectors kept on a Davidson restart.
const DAVIDSON_RESTART_KEEP: usize = 6;

/// Solve `H x = E N x` for the lowest eigenpair in the positive range of `N`,
/// starting from `v0` (which must satisfy `v0† N v0 > 0`).
/// Returns `(ritz, init_energy)` where `init_energy` is `Some(v0† H v0 / v0† N v0)`
/// when evaluated (or `None` if `n_is_identity` skipped evaluating `v0† H v0`
/// or `v0` lies in `ker(N)`).
/// If `n_is_identity` is true, delegates directly to standard Lanczos.
pub(super) fn solve_generalized_lowest(
    h_op: &impl LinearOperator<C64>,
    n_op: &impl LinearOperator<C64>,
    v0: &[C64],
    n_is_identity: bool,
    n_diag: Option<&[f64]>,
    options: &EigenOptions,
    null_tol: f64,
) -> Result<(Ritz<C64>, Option<f64>), Error> {
    let dim = v0.len();
    if dim == 0 {
        return Err(Error::InvalidArgument("empty local vector".into()));
    }
    if n_is_identity {
        let mut u0 = v0.to_vec();
        let nrm = norm(&u0);
        if nrm > 0.0 {
            u0.iter_mut().for_each(|a| *a /= nrm);
        }
        let ritz = lanczos_lowest_from(h_op, &u0, &[], options)?;
        return Ok((ritz, None));
    }

    if dim <= DIRECT_DIM {
        return solve_direct(h_op, n_op, v0, null_tol);
    }

    solve_davidson(h_op, n_op, v0, n_diag, options, null_tol)
}

/// Exact dense generalized eigensolver via canonical orthogonalization of `N`.
fn solve_direct(
    h_op: &impl LinearOperator<C64>,
    n_op: &impl LinearOperator<C64>,
    v0: &[C64],
    null_tol: f64,
) -> Result<(Ritz<C64>, Option<f64>), Error> {
    let dim = v0.len();
    let mut h_mat = Mat::<C64>::zeros(dim, dim);
    let mut n_mat = Mat::<C64>::zeros(dim, dim);
    let mut e = vec![ZERO; dim];
    let mut col = vec![ZERO; dim];
    for j in 0..dim {
        e[j] = ONE;
        h_op.apply(&e, &mut col);
        for i in 0..dim {
            h_mat[(i, j)] = col[i];
        }
        n_op.apply(&e, &mut col);
        for i in 0..dim {
            n_mat[(i, j)] = col[i];
        }
        e[j] = ZERO;
    }
    // Symmetrise H and N.
    for i in 0..dim {
        for j in 0..=i {
            let hij = (h_mat[(i, j)] + h_mat[(j, i)].conj()) * 0.5;
            h_mat[(i, j)] = hij;
            h_mat[(j, i)] = hij.conj();
            let nij = (n_mat[(i, j)] + n_mat[(j, i)].conj()) * 0.5;
            n_mat[(i, j)] = nij;
            n_mat[(j, i)] = nij.conj();
        }
    }

    let (n_vals, n_u) = hermitian_evd(n_mat.as_ref());
    let max_n = n_vals.iter().copied().fold(0.0f64, f64::max);
    if max_n <= 0.0 {
        return Ok((
            Ritz {
                value: 0.0,
                vector: v0.to_vec(),
                converged: true,
            },
            None,
        ));
    }
    let thresh = null_tol.max(NULL_TOL) * max_n;
    let kept: Vec<usize> = n_vals
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > thresh)
        .map(|(k, _)| k)
        .collect();
    if kept.is_empty() {
        return Ok((
            Ritz {
                value: 0.0,
                vector: v0.to_vec(),
                converged: true,
            },
            None,
        ));
    }
    let r = kept.len();
    let x_mat = Mat::<C64>::from_fn(dim, r, |i, c| {
        let k = kept[c];
        n_u[(i, k)] / n_vals[k].sqrt()
    });
    let h_proj = matmul(
        x_mat.adjoint(),
        matmul(h_mat.as_ref(), x_mat.as_ref()).as_ref(),
    );
    let h_proj = Mat::<C64>::from_fn(r, r, |i, j| (h_proj[(i, j)] + h_proj[(j, i)].conj()) * 0.5);
    let (h_vals, h_u) = hermitian_evd(h_proj.as_ref());
    let e0 = h_vals[0];
    let mut vec = vec![ZERO; dim];
    for i in 0..dim {
        let mut acc = ZERO;
        for c in 0..r {
            acc += x_mat[(i, c)] * h_u[(c, 0)];
        }
        vec[i] = acc;
    }

    // Check against v0 energy using already-assembled h_mat / n_mat to guard against PWE noise.
    let mut n0 = 0.0f64;
    let mut h0 = 0.0f64;
    for i in 0..dim {
        let mut h_acc = ZERO;
        let mut n_acc = ZERO;
        for j in 0..dim {
            h_acc += h_mat[(i, j)] * v0[j];
            n_acc += n_mat[(i, j)] * v0[j];
        }
        let vi_conj = v0[i].conj();
        h0 += (vi_conj * h_acc).re;
        n0 += (vi_conj * n_acc).re;
    }
    let mut init_e = None;
    if n0 > thresh * norm(v0).powi(2) {
        let e_v0 = h0 / n0;
        init_e = Some(e_v0);
        if e0 > e_v0 + 1e-11 {
            let scale = 1.0 / n0.sqrt();
            let v0_norm: Vec<C64> = v0.iter().map(|&a| a * scale).collect();
            return Ok((
                Ritz {
                    value: e_v0,
                    vector: v0_norm,
                    converged: true,
                },
                init_e,
            ));
        }
    }

    Ok((
        Ritz {
            value: e0,
            vector: vec,
            converged: true,
        },
        init_e,
    ))
}

/// Matrix-free Generalized Davidson solver for `H x = E N x` with canonical
/// orthogonalization of the projected metric `N_V = V† N V`.
fn solve_davidson(
    h_op: &impl LinearOperator<C64>,
    n_op: &impl LinearOperator<C64>,
    v0: &[C64],
    n_diag: Option<&[f64]>,
    options: &EigenOptions,
    null_tol: f64,
) -> Result<(Ritz<C64>, Option<f64>), Error> {
    let dim = v0.len();
    let thresh_rel = null_tol.max(NULL_TOL);
    let max_iters = options.max_iterations.min(36);

    // Normalise initial vector in Euclidean norm.
    let mut v_init = v0.to_vec();
    let init_norm = norm(&v_init);
    if init_norm == 0.0 || !init_norm.is_finite() {
        return Err(Error::InvalidArgument("zero starting vector".into()));
    }
    v_init.iter_mut().for_each(|a| *a /= init_norm);

    let mut hv0 = vec![ZERO; dim];
    let mut nv0 = vec![ZERO; dim];
    h_op.apply(&v_init, &mut hv0);
    n_op.apply(&v_init, &mut nv0);
    let init_n_quad = dot(&v_init, &nv0).re;
    let init_h_quad = dot(&v_init, &hv0).re;
    let init_energy = (init_n_quad > 1e-15).then(|| init_h_quad / init_n_quad);

    let mut basis: Vec<Vec<C64>> = vec![v_init.clone()];
    let mut h_basis: Vec<Vec<C64>> = vec![hv0];
    let mut n_basis: Vec<Vec<C64>> = vec![nv0];

    let mut h_sub = Mat::<C64>::zeros(DAVIDSON_MAX_SUBSPACE, DAVIDSON_MAX_SUBSPACE);
    let mut n_sub = Mat::<C64>::zeros(DAVIDSON_MAX_SUBSPACE, DAVIDSON_MAX_SUBSPACE);
    h_sub[(0, 0)] = C64::new(init_h_quad, 0.0);
    n_sub[(0, 0)] = C64::new(init_n_quad, 0.0);
    let mut sub_filled = 1usize;

    let mut best_e = init_energy.unwrap_or(f64::INFINITY);
    let mut best_x = if init_n_quad > 1e-15 {
        let s = 1.0 / init_n_quad.sqrt();
        v_init.iter().map(|&a| a * s).collect()
    } else {
        v_init.clone()
    };
    let mut converged = false;

    for iter in 0..max_iters {
        let m = basis.len();
        // Incrementally fill only newly added columns `sub_filled .. m`.
        for col in sub_filled..m {
            for row in 0..col {
                let hij = dot(&basis[row], &h_basis[col]);
                h_sub[(row, col)] = hij;
                h_sub[(col, row)] = hij.conj();
                let nij = dot(&basis[row], &n_basis[col]);
                n_sub[(row, col)] = nij;
                n_sub[(col, row)] = nij.conj();
            }
            h_sub[(col, col)] = C64::new(dot(&basis[col], &h_basis[col]).re, 0.0);
            n_sub[(col, col)] = C64::new(dot(&basis[col], &n_basis[col]).re, 0.0);
        }
        sub_filled = m;

        let h_view = h_sub.as_ref().submatrix(0, 0, m, m);
        let n_view = n_sub.as_ref().submatrix(0, 0, m, m);

        let (n_vals, n_u) = hermitian_evd(n_view);
        let max_n = n_vals.iter().copied().fold(0.0f64, f64::max);
        if max_n <= 0.0 {
            break;
        }
        let kept: Vec<usize> = n_vals
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > thresh_rel * max_n)
            .map(|(k, _)| k)
            .collect();
        if kept.is_empty() {
            break;
        }
        let r = kept.len();
        let x_sub = Mat::<C64>::from_fn(m, r, |i, c| {
            let k = kept[c];
            n_u[(i, k)] / n_vals[k].sqrt()
        });
        let h_proj = matmul(
            x_sub.adjoint(),
            matmul(h_view, x_sub.as_ref()).as_ref(),
        );
        let h_proj =
            Mat::<C64>::from_fn(r, r, |i, j| (h_proj[(i, j)] + h_proj[(j, i)].conj()) * 0.5);
        let (h_vals, h_u) = hermitian_evd(h_proj.as_ref());

        let e_ritz = h_vals[0];
        let coeff: Vec<C64> = (0..m)
            .map(|i| {
                let mut acc = ZERO;
                for c in 0..r {
                    acc += x_sub[(i, c)] * h_u[(c, 0)];
                }
                acc
            })
            .collect();

        // Assemble x, Hx, Nx.
        let mut x = vec![ZERO; dim];
        let mut hx = vec![ZERO; dim];
        let mut nx = vec![ZERO; dim];
        for k in 0..m {
            let ck = coeff[k];
            if ck == ZERO {
                continue;
            }
            for j in 0..dim {
                x[j] += ck * basis[k][j];
                hx[j] += ck * h_basis[k][j];
                nx[j] += ck * n_basis[k][j];
            }
        }
        let prev_best_e = best_e;
        if e_ritz <= best_e {
            best_e = e_ritz;
            best_x = x.clone();
        }

        // Residual r = H x - E N x.
        let mut res = vec![ZERO; dim];
        for j in 0..dim {
            res[j] = hx[j] - C64::new(e_ritz, 0.0) * nx[j];
        }
        let res_norm = norm(&res);
        let scale = norm(&hx).max(e_ritz.abs() * norm(&nx)).max(1.0);
        if res_norm <= options.tolerance.max(1e-12) * scale
            || (iter >= 5
                && (prev_best_e - best_e).abs() <= 1e-12 * (best_e.abs() + 1.0)
                && res_norm <= 1e-4 * scale)
        {
            converged = true;
            break;
        }

        // Light Jacobi-preconditioned CG on (N + η I) w = res only when the
        // projected metric has noticeable spread; otherwise gauge-conditioned Ñ ≈ I already!
        let min_kept_n = kept
            .iter()
            .map(|&k| n_vals[k])
            .fold(f64::INFINITY, f64::min);
        let mut w = if max_n > 10.0 * min_kept_n {
            pcg_solve_reg(
                n_op,
                &res,
                n_diag,
                (1e-3 * max_n).max(thresh_rel * max_n),
                3,
                1e-2,
            )
        } else {
            res.clone()
        };

        // Two-pass Modified Gram-Schmidt against `basis`.
        for _ in 0..2 {
            for b in &basis {
                let proj = dot(b, &w);
                for j in 0..dim {
                    w[j] -= proj * b[j];
                }
            }
        }
        let w_norm = norm(&w);
        if w_norm <= 1e-13 * res_norm.max(1e-15) {
            // Try unpreconditioned residual if preconditioner collapsed.
            w = res;
            for _ in 0..2 {
                for b in &basis {
                    let proj = dot(b, &w);
                    for j in 0..dim {
                        w[j] -= proj * b[j];
                    }
                }
            }
            let w_norm2 = norm(&w);
            if w_norm2 <= 1e-13 {
                converged = true;
                break;
            }
            w.iter_mut().for_each(|a| *a /= w_norm2);
        } else {
            w.iter_mut().for_each(|a| *a /= w_norm);
        }

        let mut hw = vec![ZERO; dim];
        let mut nw = vec![ZERO; dim];
        h_op.apply(&w, &mut hw);
        n_op.apply(&w, &mut nw);

        // If w lies entirely inside ker(N), residual in range(N) has converged.
        if dot(&w, &nw).re <= thresh_rel * max_n * 0.1 {
            converged = true;
            break;
        }

        if iter + 1 >= max_iters {
            break;
        }

        if basis.len() >= DAVIDSON_MAX_SUBSPACE {
            // Thick restart: keep the lowest Ritz vectors + new direction `w`,
            // combining existing `h_basis`/`n_basis` linearly without re-applying
            // `h_op` or `n_op` unless MGS suffers severe cancellation.
            let keep_ritz = DAVIDSON_RESTART_KEEP.min(r);
            let mut new_basis: Vec<Vec<C64>> = Vec::with_capacity(keep_ritz + 1);
            let mut new_h_basis: Vec<Vec<C64>> = Vec::with_capacity(keep_ritz + 1);
            let mut new_n_basis: Vec<Vec<C64>> = Vec::with_capacity(keep_ritz + 1);
            for mode in 0..keep_ritz {
                let mut rv = vec![ZERO; dim];
                let mut hrv = vec![ZERO; dim];
                let mut nrv = vec![ZERO; dim];
                for i in 0..m {
                    let mut ci = ZERO;
                    for c in 0..r {
                        ci += x_sub[(i, c)] * h_u[(c, mode)];
                    }
                    if ci == ZERO {
                        continue;
                    }
                    for j in 0..dim {
                        rv[j] += ci * basis[i][j];
                        hrv[j] += ci * h_basis[i][j];
                        nrv[j] += ci * n_basis[i][j];
                    }
                }
                let raw_norm = norm(&rv);
                // Orthonormalise against previously added restart vectors,
                // carrying `hrv` and `nrv` along linearly.
                for _ in 0..2 {
                    for idx in 0..new_basis.len() {
                        let proj = dot(&new_basis[idx], &rv);
                        for j in 0..dim {
                            rv[j] -= proj * new_basis[idx][j];
                            hrv[j] -= proj * new_h_basis[idx][j];
                            nrv[j] -= proj * new_n_basis[idx][j];
                        }
                    }
                }
                let nrm = norm(&rv);
                if nrm > 1e-13 {
                    let inv = 1.0 / nrm;
                    rv.iter_mut().for_each(|a| *a *= inv);
                    if nrm < 1e-4 * raw_norm {
                        h_op.apply(&rv, &mut hrv);
                        n_op.apply(&rv, &mut nrv);
                    } else {
                        for j in 0..dim {
                            hrv[j] *= inv;
                            nrv[j] *= inv;
                        }
                    }
                    new_basis.push(rv);
                    new_h_basis.push(hrv);
                    new_n_basis.push(nrv);
                }
            }
            let raw_w_norm = norm(&w);
            for _ in 0..2 {
                for idx in 0..new_basis.len() {
                    let proj = dot(&new_basis[idx], &w);
                    for j in 0..dim {
                        w[j] -= proj * new_basis[idx][j];
                        hw[j] -= proj * new_h_basis[idx][j];
                        nw[j] -= proj * new_n_basis[idx][j];
                    }
                }
            }
            let wn = norm(&w);
            if wn > 1e-13 {
                let inv = 1.0 / wn;
                w.iter_mut().for_each(|a| *a *= inv);
                if wn < 1e-4 * raw_w_norm {
                    h_op.apply(&w, &mut hw);
                    n_op.apply(&w, &mut nw);
                } else {
                    for j in 0..dim {
                        hw[j] *= inv;
                        nw[j] *= inv;
                    }
                }
                new_basis.push(w);
                new_h_basis.push(hw);
                new_n_basis.push(nw);
            }
            basis = new_basis;
            h_basis = new_h_basis;
            n_basis = new_n_basis;
            sub_filled = 0;
        } else {
            basis.push(w);
            h_basis.push(hw);
            n_basis.push(nw);
        }
    }

    Ok((
        Ritz {
            value: best_e,
            vector: best_x,
            converged,
        },
        init_energy,
    ))
}

/// Solve `i N dx/dt = H x` for time `dt`, replacing `x` in place with
/// `exp(-i dt N^+ H) x`.
pub(super) fn evolve_generalized(
    h_op: &impl LinearOperator<C64>,
    n_op: &impl LinearOperator<C64>,
    x: &mut [C64],
    dt: f64,
    n_is_identity: bool,
    n_diag: Option<&[f64]>,
    null_tol: f64,
) -> Result<(), Error> {
    if dt == 0.0 || x.is_empty() {
        return Ok(());
    }
    if n_is_identity {
        return krylov_evolve(h_op, x, dt, true);
    }
    let dim = x.len();
    if dim <= DIRECT_DIM {
        return evolve_direct(h_op, n_op, x, dt, null_tol);
    }
    evolve_n_lanczos(h_op, n_op, x, dt, n_diag, null_tol)
}

/// Exact dense generalized evolution via canonical orthogonalization of `N`.
fn evolve_direct(
    h_op: &impl LinearOperator<C64>,
    n_op: &impl LinearOperator<C64>,
    x: &mut [C64],
    dt: f64,
    null_tol: f64,
) -> Result<(), Error> {
    let dim = x.len();
    let mut h_mat = Mat::<C64>::zeros(dim, dim);
    let mut n_mat = Mat::<C64>::zeros(dim, dim);
    let mut e = vec![ZERO; dim];
    let mut col = vec![ZERO; dim];
    for j in 0..dim {
        e[j] = ONE;
        h_op.apply(&e, &mut col);
        for i in 0..dim {
            h_mat[(i, j)] = col[i];
        }
        n_op.apply(&e, &mut col);
        for i in 0..dim {
            n_mat[(i, j)] = col[i];
        }
        e[j] = ZERO;
    }
    for i in 0..dim {
        for j in 0..=i {
            let hij = (h_mat[(i, j)] + h_mat[(j, i)].conj()) * 0.5;
            h_mat[(i, j)] = hij;
            h_mat[(j, i)] = hij.conj();
            let nij = (n_mat[(i, j)] + n_mat[(j, i)].conj()) * 0.5;
            n_mat[(i, j)] = nij;
            n_mat[(j, i)] = nij.conj();
        }
    }

    let (n_vals, n_u) = hermitian_evd(n_mat.as_ref());
    let max_n = n_vals.iter().copied().fold(0.0f64, f64::max);
    if max_n <= 0.0 {
        return Ok(());
    }
    let thresh = null_tol.max(NULL_TOL) * max_n;
    let kept: Vec<usize> = n_vals
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > thresh)
        .map(|(k, _)| k)
        .collect();
    if kept.is_empty() {
        return Ok(());
    }
    let r = kept.len();
    // X = U_kept D_kept^{-1/2}, Y = D_kept^{1/2} U_kept†.
    // On range(N): x_new = X exp(-i dt (X† H X)) (Y x).
    let x_mat = Mat::<C64>::from_fn(dim, r, |i, c| {
        let k = kept[c];
        n_u[(i, k)] / n_vals[k].sqrt()
    });
    let h_proj = matmul(
        x_mat.adjoint(),
        matmul(h_mat.as_ref(), x_mat.as_ref()).as_ref(),
    );
    let h_proj = Mat::<C64>::from_fn(r, r, |i, j| (h_proj[(i, j)] + h_proj[(j, i)].conj()) * 0.5);
    let (h_vals, h_u) = hermitian_evd(h_proj.as_ref());

    // c_in = Y x = D_kept^{1/2} U_kept† x.
    let mut c_in = vec![ZERO; r];
    for (c, &k) in kept.iter().enumerate() {
        let mut acc = ZERO;
        for i in 0..dim {
            acc += n_u[(i, k)].conj() * x[i];
        }
        c_in[c] = acc * n_vals[k].sqrt();
    }
    // Transform to H_proj eigenbasis, apply phases exp(-i E_j dt), transform back.
    let mut eig_coeff = vec![ZERO; r];
    for j in 0..r {
        let mut acc = ZERO;
        for c in 0..r {
            acc += h_u[(c, j)].conj() * c_in[c];
        }
        let phase = C64::cis(-h_vals[j] * dt);
        eig_coeff[j] = acc * phase;
    }
    let mut c_out = vec![ZERO; r];
    for c in 0..r {
        let mut acc = ZERO;
        for j in 0..r {
            acc += h_u[(c, j)] * eig_coeff[j];
        }
        c_out[c] = acc;
    }
    for i in 0..dim {
        let mut acc = ZERO;
        for c in 0..r {
            acc += x_mat[(i, c)] * c_out[c];
        }
        x[i] = acc;
    }
    Ok(())
}

/// Matrix-free Generalized Subspace Rayleigh–Ritz time-stepper for
/// `i N dx/dt = H x` (with Hermitian PSD, possibly rank-deficient `N`).
///
/// Builds a compact Euclidean-orthonormal subspace `V = [v_0, ..., v_{m-1}]`
/// starting from `v_0 = x / ‖x‖`, enriched by regularized preconditioned
/// Krylov directions `w ≈ (N + η I)^{-1} H v_k` (capped at 12 SPD CG steps so
/// rank-deficient `N` can never stall), and evolves the exact `m × m` projected
/// generalized system `(H_sub, N_sub)` via canonical orthogonalization of
/// `N_sub`. Preserves `x`'s `ker(N)` component, `N`-norm, and energy identically.
fn evolve_n_lanczos(
    h_op: &impl LinearOperator<C64>,
    n_op: &impl LinearOperator<C64>,
    x: &mut [C64],
    time: f64,
    n_diag: Option<&[f64]>,
    null_tol: f64,
) -> Result<(), Error> {
    let dim = x.len();
    let max_m = if null_tol > 1e-3 {
        12usize.min(dim)
    } else {
        20usize.min(dim)
    };
    let tol = if null_tol > 1e-5 {
        (0.05 * null_tol).clamp(1e-7, 1e-3)
    } else {
        1e-7
    };
    let thresh_rel = null_tol.max(NULL_TOL);
    let mut remaining = time;
    let mut substeps = 0;
    let max_substeps = 4usize;

    while remaining.abs() > 1e-15 && substeps < max_substeps {
        substeps += 1;
        let x_norm = norm(x);
        if x_norm <= 1e-30 {
            break;
        }
        let v0: Vec<C64> = x.iter().map(|&a| a / x_norm).collect();
        let mut hv0 = vec![ZERO; dim];
        let mut nv0 = vec![ZERO; dim];
        h_op.apply(&v0, &mut hv0);
        n_op.apply(&v0, &mut nv0);
        let n0_quad = dot(&v0, &nv0).re;
        if n0_quad <= 1e-30 {
            break;
        }
        // When PWE truncation makes `N` slightly indefinite (`null_tol > 1e-4`),
        // add a small SPD shift to the PCG preconditioner so CG never diverges.
        let prec_eta = if null_tol > 1e-4 {
            (0.05 * null_tol * n0_quad).max(1e-10)
        } else {
            (1e-10 * n0_quad).max(1e-14)
        };

        let mut basis: Vec<Vec<C64>> = Vec::with_capacity(max_m);
        let mut h_basis: Vec<Vec<C64>> = Vec::with_capacity(max_m);
        let mut n_basis: Vec<Vec<C64>> = Vec::with_capacity(max_m);
        basis.push(v0);
        h_basis.push(hv0);
        n_basis.push(nv0);

        let mut h_sub = Mat::<C64>::zeros(max_m, max_m);
        let mut n_sub = Mat::<C64>::zeros(max_m, max_m);
        h_sub[(0, 0)] = C64::new(dot(&basis[0], &h_basis[0]).re, 0.0);
        n_sub[(0, 0)] = C64::new(n0_quad, 0.0);

        let mut prev_delta: Option<Vec<C64>> = None;
        let mut chosen_dt = remaining;
        let mut chosen_delta: Option<Vec<C64>> = None;

        for k in 0..max_m {
            let m = basis.len();
            // Check convergence starting at m >= 3 (every step up to 6, then every 2).
            if m >= 3
                && (m <= 6 || m.is_multiple_of(2) || m == max_m)
                && let Some((delta_c, z0_norm)) =
                    subspace_generalized_expm(&h_sub, &n_sub, m, x_norm, remaining, thresh_rel)
            {
                if let Some(prev) = &prev_delta {
                    // N-norm difference ‖V(delta_c - [prev; 0])‖_N / ‖z0‖.
                    let mut diff_c = delta_c.clone();
                    for i in 0..prev.len() {
                        diff_c[i] -= prev[i];
                    }
                    let mut err_sq = 0.0f64;
                    for i in 0..m {
                        let mut acc = ZERO;
                        for j in 0..m {
                            acc += n_sub[(i, j)] * diff_c[j];
                        }
                        err_sq += (diff_c[i].conj() * acc).re;
                    }
                    let err = err_sq.max(0.0).sqrt() / z0_norm.max(1e-30);
                    if err <= tol {
                        chosen_dt = remaining;
                        chosen_delta = Some(delta_c);
                        break;
                    }
                }
                prev_delta = Some(delta_c);
            }
            if m == max_m {
                break;
            }

            // Leading Krylov directions `k = 0, 1` dominate `exp(-i dt N^+ H) v0`
            // by powers of `dt`, while higher `k` tolerate looser PCG precision.
            let (pcg_iters, pcg_tol) = if null_tol > 1e-4 {
                (6, 1e-3)
            } else if k == 0 {
                (20, 1e-9)
            } else if k == 1 {
                (14, 1e-7)
            } else {
                (8, 1e-5)
            };
            let mut w = pcg_solve_reg(n_op, &h_basis[k], n_diag, prec_eta, pcg_iters, pcg_tol);
            // Two-pass Modified Gram-Schmidt orthogonalization against `basis`.
            for _ in 0..2 {
                for v in &basis {
                    let proj = dot(v, &w);
                    for idx in 0..dim {
                        w[idx] -= proj * v[idx];
                    }
                }
            }
            let mut wn = norm(&w);
            if wn <= 1e-12 {
                // Fallback: try unpreconditioned residual H v_k directly.
                w.copy_from_slice(&h_basis[k]);
                for _ in 0..2 {
                    for v in &basis {
                        let proj = dot(v, &w);
                        for idx in 0..dim {
                            w[idx] -= proj * v[idx];
                        }
                    }
                }
                wn = norm(&w);
                if wn <= 1e-12 {
                    // Krylov subspace is invariant!
                    if let Some((delta_c, _)) =
                        subspace_generalized_expm(&h_sub, &n_sub, m, x_norm, remaining, thresh_rel)
                    {
                        chosen_dt = remaining;
                        chosen_delta = Some(delta_c);
                    }
                    break;
                }
            }
            let inv_wn = 1.0 / wn;
            w.iter_mut().for_each(|a| *a *= inv_wn);
            let mut hw = vec![ZERO; dim];
            let mut nw = vec![ZERO; dim];
            h_op.apply(&w, &mut hw);
            n_op.apply(&w, &mut nw);

            let new_idx = basis.len();
            for i in 0..new_idx {
                let hij = dot(&basis[i], &hw);
                h_sub[(i, new_idx)] = hij;
                h_sub[(new_idx, i)] = hij.conj();
                let nij = dot(&basis[i], &nw);
                n_sub[(i, new_idx)] = nij;
                n_sub[(new_idx, i)] = nij.conj();
            }
            h_sub[(new_idx, new_idx)] = C64::new(dot(&w, &hw).re, 0.0);
            n_sub[(new_idx, new_idx)] = C64::new(dot(&w, &nw).re, 0.0);
            basis.push(w);
            h_basis.push(hw);
            n_basis.push(nw);
        }

        let m = basis.len();
        let (dt, delta_c) = match chosen_delta {
            Some(dc) => (chosen_dt, dc),
            None => {
                // On the final allowed substep or when PWE metric noise limits
                // precision, take the full remaining `dt` cleanly.
                if substeps >= max_substeps || null_tol > 1e-4 {
                    let dc =
                        subspace_generalized_expm(&h_sub, &n_sub, m, x_norm, remaining, thresh_rel)
                            .map(|(dc, _)| dc)
                            .or(prev_delta)
                            .unwrap_or_else(|| vec![ZERO; m]);
                    (remaining, dc)
                } else {
                    let mut frac = 0.5;
                    let mut picked = None;
                    for _ in 0..2 {
                        let dt_try = remaining * frac;
                        if let (Some((dc_full, z0n)), Some((dc_prev, _))) = (
                            subspace_generalized_expm(
                                &h_sub, &n_sub, m, x_norm, dt_try, thresh_rel,
                            ),
                            subspace_generalized_expm(
                                &h_sub,
                                &n_sub,
                                m.saturating_sub(2).max(1),
                                x_norm,
                                dt_try,
                                thresh_rel,
                            ),
                        ) {
                            let mut diff_c = dc_full.clone();
                            for i in 0..dc_prev.len() {
                                diff_c[i] -= dc_prev[i];
                            }
                            let mut err_sq = 0.0f64;
                            for i in 0..m {
                                let mut acc = ZERO;
                                for j in 0..m {
                                    acc += n_sub[(i, j)] * diff_c[j];
                                }
                                err_sq += (diff_c[i].conj() * acc).re;
                            }
                            if err_sq.max(0.0).sqrt() / z0n.max(1e-30) <= tol {
                                picked = Some((dt_try, dc_full));
                                break;
                            }
                        }
                        frac *= 0.5;
                    }
                    picked.unwrap_or_else(|| {
                        let dc = subspace_generalized_expm(
                            &h_sub, &n_sub, m, x_norm, remaining, thresh_rel,
                        )
                        .map(|(dc, _)| dc)
                        .or(prev_delta)
                        .unwrap_or_else(|| vec![ZERO; m]);
                        (remaining, dc)
                    })
                }
            }
        };

        // Null-space-preserving incremental lift: x += V delta_c.
        for k in 0..delta_c.len() {
            let ck = delta_c[k];
            if ck == ZERO {
                continue;
            }
            for idx in 0..dim {
                x[idx] += ck * basis[k][idx];
            }
        }
        remaining -= dt;
    }
    Ok(())
}

/// Exact generalized subspace exponential for `i N_sub dc/dt = H_sub c` starting
/// from `c_0 = x_norm * e_0`. Returns `(delta_c, ‖z_0‖)` where
/// `delta_c = X_sub (z(dt) - z_0)` is the range-of-`N_sub` evolution increment.
fn subspace_generalized_expm(
    h_sub_full: &Mat<C64>,
    n_sub_full: &Mat<C64>,
    m: usize,
    x_norm: f64,
    dt: f64,
    thresh_rel: f64,
) -> Option<(Vec<C64>, f64)> {
    let n_sub = Mat::<C64>::from_fn(m, m, |i, j| n_sub_full[(i, j)]);
    let h_sub = Mat::<C64>::from_fn(m, m, |i, j| h_sub_full[(i, j)]);
    let (n_vals, n_u) = hermitian_evd(n_sub.as_ref());
    let max_n = n_vals.iter().copied().fold(0.0f64, f64::max);
    let min_n = n_vals.iter().copied().fold(f64::INFINITY, f64::min);
    if max_n <= 0.0 {
        return None;
    }
    // Project out modes below the safe PWE noise floor (capped at 0.1 * max_n
    // so an aggressive fixed `transfer_rank` still retains O(1) physical modes).
    let neg_floor = (-min_n).max(0.0) * 5.0;
    let thresh = (thresh_rel.min(0.1) * max_n).max(neg_floor);
    let kept: Vec<usize> = n_vals
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > thresh)
        .map(|(idx, _)| idx)
        .collect();
    if kept.is_empty() {
        return None;
    }
    let r = kept.len();
    let x_mat = Mat::<C64>::from_fn(m, r, |i, c| {
        let idx = kept[c];
        n_u[(i, idx)] / n_vals[idx].sqrt()
    });
    let h_proj = matmul(
        x_mat.adjoint(),
        matmul(h_sub.as_ref(), x_mat.as_ref()).as_ref(),
    );
    let h_proj = Mat::<C64>::from_fn(r, r, |i, j| (h_proj[(i, j)] + h_proj[(j, i)].conj()) * 0.5);
    let (h_vals, h_u) = hermitian_evd(h_proj.as_ref());

    // z_0 = Y_sub (x_norm * e_0) = D_kept^{1/2} U_kept† (x_norm * e_0).
    let mut z0 = vec![ZERO; r];
    let mut z0_sq = 0.0f64;
    for (c, &idx) in kept.iter().enumerate() {
        z0[c] = n_u[(0, idx)].conj() * (n_vals[idx].sqrt() * x_norm);
        z0_sq += z0[c].norm_sqr();
    }
    let z0_norm = z0_sq.sqrt();
    if z0_norm <= 1e-30 {
        return None;
    }

    // z(dt) = h_u exp(-i h_vals dt) h_u† z0.
    let mut eig_coeff = vec![ZERO; r];
    for j in 0..r {
        let mut acc = ZERO;
        for c in 0..r {
            acc += h_u[(c, j)].conj() * z0[c];
        }
        eig_coeff[j] = acc * C64::cis(-h_vals[j] * dt);
    }
    let mut dz = vec![ZERO; r];
    for c in 0..r {
        let mut acc = ZERO;
        for j in 0..r {
            acc += h_u[(c, j)] * eig_coeff[j];
        }
        dz[c] = acc - z0[c];
    }
    let mut delta_c = vec![ZERO; m];
    for i in 0..m {
        let mut acc = ZERO;
        for c in 0..r {
            acc += x_mat[(i, c)] * dz[c];
        }
        delta_c[i] = acc;
    }
    Some((delta_c, z0_norm))
}

/// Strictly SPD Jacobi-preconditioned Tikhonov-regularized Conjugate Gradients
/// for `(N + η I) w = rhs`, starting from the Jacobi guess `w_0 = D^{-1} rhs`.
fn pcg_solve_reg(
    n_op: &impl LinearOperator<C64>,
    rhs: &[C64],
    n_diag: Option<&[f64]>,
    eta: f64,
    max_iters: usize,
    tol: f64,
) -> Vec<C64> {
    let dim = rhs.len();
    let rhs_sq = dot(rhs, rhs).re;
    if rhs_sq == 0.0 {
        return vec![ZERO; dim];
    }

    // Cauchy–Schwarz Jacobi inverse diagonal for Hermitian PSD `N`:
    // Any entry with `diag[j] <= null_cut` satisfies `|N[i,j]| <= sqrt(null_cut * d_max)`
    // and lies in `ker(N)` — zero it out (`inv_d[j] = 0.0`) instead of amplifying it!
    // On active entries (`diag[j] > null_cut`), use exact `1 / (diag[j] + eta)` so
    // small physical modes (e.g. 1e-6) are preconditioned to O(1) for fast CG!
    let (inv_d, active_mask): (Vec<f64>, Option<Vec<bool>>) = match n_diag {
        Some(diag) if diag.len() == dim => {
            let d_max = diag.iter().copied().fold(0.0f64, f64::max);
            if d_max <= 0.0 {
                return vec![ZERO; dim];
            }
            let null_cut = (1e-10 * d_max).max(eta);
            let mut inv = Vec::with_capacity(dim);
            let mut mask = Vec::with_capacity(dim);
            let mut any_masked = false;
            for &d in diag {
                if d > null_cut {
                    inv.push(1.0 / (d + eta));
                    mask.push(true);
                } else {
                    inv.push(0.0);
                    mask.push(false);
                    any_masked = true;
                }
            }
            (inv, any_masked.then_some(mask))
        }
        _ => (vec![1.0 / (1.0 + eta); dim], None),
    };

    // Restrict RHS to active support (`P rhs`) so PCG operates strictly on
    // the non-null support of `N` without chasing `ker(N)` noise.
    let mut rhs_eff_sq = rhs_sq;
    if let Some(ref mask) = active_mask {
        rhs_eff_sq = 0.0;
        for j in 0..dim {
            if mask[j] {
                rhs_eff_sq += rhs[j].norm_sqr();
            }
        }
        if rhs_eff_sq == 0.0 {
            return vec![ZERO; dim];
        }
    }

    // Initial guess x_0 = M^{-1} rhs (exact in 1 matvec when Ñ is diagonal / ≈ I!).
    let mut x: Vec<C64> = (0..dim).map(|j| rhs[j] * inv_d[j]).collect();
    let mut ap = vec![ZERO; dim];
    n_op.apply(&x, &mut ap);
    let mut r = vec![ZERO; dim];
    let mut rr = 0.0f64;
    for j in 0..dim {
        if active_mask.as_ref().is_none_or(|m| m[j]) {
            let rj = rhs[j] - (ap[j] + C64::new(eta, 0.0) * x[j]);
            r[j] = rj;
            rr += rj.norm_sqr();
        }
    }
    if rr <= tol * tol * rhs_eff_sq {
        return x;
    }

    let mut z: Vec<C64> = (0..dim).map(|j| r[j] * inv_d[j]).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z).re;
    let mut best_r_sq = rr;
    let mut best_x = x.clone();

    for _ in 0..max_iters {
        n_op.apply(&p, &mut ap);
        for j in 0..dim {
            if active_mask.as_ref().is_none_or(|m| m[j]) {
                ap[j] += C64::new(eta, 0.0) * p[j];
            } else {
                ap[j] = ZERO;
            }
        }
        let pap = dot(&p, &ap).re;
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz / pap;
        let mut r_sq = 0.0f64;
        for j in 0..dim {
            x[j] += C64::new(alpha, 0.0) * p[j];
            r[j] -= C64::new(alpha, 0.0) * ap[j];
            r_sq += r[j].norm_sqr();
        }
        if r_sq < best_r_sq {
            best_r_sq = r_sq;
            best_x.copy_from_slice(&x);
        } else if r_sq > 1e2 * best_r_sq {
            // Indefinite metric caused CG to diverge: return best iterate.
            return best_x;
        }
        if r_sq <= tol * tol * rhs_eff_sq {
            break;
        }
        for j in 0..dim {
            z[j] = r[j] * inv_d[j];
        }
        let rz_new = dot(&r, &z).re;
        if rz_new <= 1e-30 || rz <= 1e-30 {
            break;
        }
        let beta = rz_new / rz;
        for j in 0..dim {
            p[j] = z[j] + C64::new(beta, 0.0) * p[j];
        }
        rz = rz_new;
    }
    best_x
}
