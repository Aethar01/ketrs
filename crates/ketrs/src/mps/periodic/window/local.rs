//! Gauge-conditioned local eigenproblem, local TDVP evolution, and exact
//! periodic `N`-norm pair polishing.

use super::ops::{LocalHamOp, LocalNormOp, PackedOp};
use super::projector::{BondMetricProjector, MAX_BOND_METRIC_DIM, SymMetricBlock};
use crate::error::Error;
use crate::mps::charges::{Charges, Label, Sectors};
use crate::mps::linalg::{matmul, thin_qr, thin_svd};
use crate::mps::periodic::dmrg::two_site_dense;
use crate::mps::periodic::solver::{evolve_generalized, solve_generalized_lowest};
use crate::mps::periodic::symmetric::{PeriodicLayout, PeriodicSymmetry};
use crate::mps::{Absorb, ONE, Tensor, ZERO};
use crate::statevector::eigen::{EigenOptions, Ritz};
use crate::statevector::krylov::{LinearOperator, dot, lanczos_lowest_stored, norm};
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;

/// Gauge-conditioned local problem `(H̃, Ñ)` on 1 or 2 sites.
pub(in crate::mps::periodic) struct LocalProblem {
    pub(in crate::mps::periodic) l_full: usize,
    pub(in crate::mps::periodic) r_full: usize,
    pub(in crate::mps::periodic) l_eff: usize,
    pub(in crate::mps::periodic) r_eff: usize,
    pub(super) phys: usize,
    pub(super) short_ring: bool,
    /// `G_L` (`l_full × l_eff`), maps gauge coords -> bond coords.
    pub(in crate::mps::periodic) g_l: Mat<C64>,
    /// `G_L^{-1}` (`l_eff × l_full`), maps bond coords -> gauge coords.
    pub(super) g_l_inv: Mat<C64>,
    /// `G_R` (`r_full × r_eff`), maps gauge coords -> bond coords.
    pub(in crate::mps::periodic) g_r: Mat<C64>,
    /// `G_R^{-1}` (`r_eff × r_full`), maps bond coords -> gauge coords.
    pub(super) g_r_inv: Mat<C64>,
    pub(super) layout: Option<PeriodicLayout>,
    pub(in crate::mps::periodic) left_eff_sec: Option<Sectors>,
    pub(in crate::mps::periodic) right_eff_sec: Option<Sectors>,
    pub(in crate::mps::periodic) n_is_identity: bool,
    pub(super) n_diag: Vec<f64>,
    pub(super) norm_op: LocalNormOp,
    pub(super) norm_terms: Vec<(Mat<C64>, Mat<C64>)>,
    pub(super) ham_op: LocalHamOp,
}

impl LocalProblem {
    /// Convert a full bond-coordinate tensor `(l_full, phys, r_full)` into
    /// gauge coordinates `(l_eff, phys, r_eff)`: `Θ̃ = G_L^{-1} Θ (G_R^{-1})^T`,
    /// then pack to compact vector if symmetric.
    pub(in crate::mps::periodic) fn to_solver_vec(&self, theta_full: &[C64]) -> Vec<C64> {
        let mut mid = vec![ZERO; self.l_eff * self.phys * self.r_full];
        // Left multiply by g_l_inv: (l_eff × l_full) * (l_full × (phys * r_full)).
        let t_mat = MatRef::from_row_major_slice(theta_full, self.l_full, self.phys * self.r_full);
        let prod_l = matmul(self.g_l_inv.as_ref(), t_mat);
        for i in 0..self.l_eff {
            for j in 0..self.phys * self.r_full {
                mid[i * self.phys * self.r_full + j] = prod_l[(i, j)];
            }
        }
        // Right multiply by g_r_inv^T: ((l_eff * phys) × r_full) * (r_full × r_eff).
        let mid_mat = MatRef::from_row_major_slice(&mid, self.l_eff * self.phys, self.r_full);
        let prod_r = matmul(mid_mat, self.g_r_inv.transpose());
        let mut dense = Vec::with_capacity(self.l_eff * self.phys * self.r_eff);
        for i in 0..self.l_eff * self.phys {
            for j in 0..self.r_eff {
                dense.push(prod_r[(i, j)]);
            }
        }
        match &self.layout {
            Some(layout) => layout.gather(&dense),
            None => dense,
        }
    }

    /// Unpack a solver vector back to dense gauge coordinates `(l_eff, phys, r_eff)`.
    pub(in crate::mps::periodic) fn unpack_gauge(&self, x: &[C64]) -> Vec<C64> {
        match &self.layout {
            Some(layout) => layout.scatter(x),
            None => x.to_vec(),
        }
    }

    /// Map a dense gauge-coordinate tensor `(l_eff, phys, r_eff)` back to full
    /// bond coordinates `(l_full, phys, r_full)`: `Θ = G_L Θ̃ G_R^T`.
    pub(in crate::mps::periodic) fn gauge_to_full(&self, theta_tilde: &[C64]) -> Vec<C64> {
        let t_mat = MatRef::from_row_major_slice(theta_tilde, self.l_eff, self.phys * self.r_eff);
        let prod_l = matmul(self.g_l.as_ref(), t_mat);
        let mut mid = Vec::with_capacity(self.l_full * self.phys * self.r_eff);
        for i in 0..self.l_full {
            for j in 0..self.phys * self.r_eff {
                mid.push(prod_l[(i, j)]);
            }
        }
        let mid_mat = MatRef::from_row_major_slice(&mid, self.l_full * self.phys, self.r_eff);
        let prod_r = matmul(mid_mat, self.g_r.transpose());
        let mut full = Vec::with_capacity(self.l_full * self.phys * self.r_full);
        for i in 0..self.l_full * self.phys {
            for j in 0..self.r_full {
                full.push(prod_r[(i, j)]);
            }
        }
        full
    }

    /// Wrap `ham_op` so it acts on compact symmetric vectors when `layout` is Some.
    pub(in crate::mps::periodic) fn ham_linear_op(&self) -> PackedOp<'_, LocalHamOp> {
        PackedOp {
            inner: &self.ham_op,
            layout: self.layout.as_ref(),
        }
    }

    /// Wrap `norm_op` so it acts on compact symmetric vectors when `layout` is Some.
    pub(in crate::mps::periodic) fn norm_linear_op(&self) -> PackedOp<'_, LocalNormOp> {
        PackedOp {
            inner: &self.norm_op,
            layout: self.layout.as_ref(),
        }
    }

    /// Solve the local generalized eigenproblem `H̃ x = E Ñ x` for the lowest
    /// eigenpair in the positive range of `Ñ`.
    ///
    /// When the per-physical-state bond metric dimension is small enough,
    /// diagonalises the bond metric `N_bond` directly once, strictly projects
    /// out `ker(Ñ)` (zero ghost eigenvalues, zero Krylov stagnation!), and runs
    /// standard Lanczos (or exact direct EVD when projected dim `≤ 12`) in
    /// `Ñ = I` coordinates. Above that threshold, uses matrix-free Generalized
    /// Davidson.
    pub(in crate::mps::periodic) fn solve_lowest(
        &self,
        v0: &[C64],
        options: &EigenOptions,
        null_tol: f64,
        cap_norm: bool,
    ) -> Result<(Ritz<C64>, Option<f64>), Error> {
        if self.n_is_identity {
            return self.solve_lowest_identity(v0, options, null_tol);
        }
        if let Some(proj) = BondMetricProjector::try_build(self, null_tol.max(1e-10)) {
            return self.solve_lowest_projected(&proj, v0, options, null_tol, cap_norm);
        }
        let (ritz, init_e) = solve_generalized_lowest(
            &self.ham_linear_op(),
            &self.norm_linear_op(),
            v0,
            false,
            Some(&self.n_diag),
            options,
            null_tol,
        )?;
        Ok((ritz, init_e))
    }

    fn solve_lowest_identity(
        &self,
        v0: &[C64],
        options: &EigenOptions,
        null_tol: f64,
    ) -> Result<(Ritz<C64>, Option<f64>), Error> {
        let dim = v0.len();
        #[cfg(feature = "gpu")]
        if self.layout.is_none()
            && let Some(gpu) = &self.ham_op.gpu
        {
            let u0 = normalized_seed(v0, dim);
            let ritz = gpu.lowest(&u0, options)?;
            return Ok((ritz, None));
        }
        if self.short_ring || dim <= 16 {
            let (ritz, init_e) = solve_generalized_lowest(
                &self.ham_linear_op(),
                &self.norm_linear_op(),
                v0,
                true,
                None,
                options,
                null_tol,
            )?;
            return Ok((ritz, init_e));
        }
        let nrm = norm(v0);
        let u0 = normalized_seed(v0, dim);
        let res = lanczos_lowest_stored(
            &self.ham_linear_op(),
            &u0,
            dim.min(options.max_iterations).clamp(1, 64),
            options.tolerance,
        );
        let e0 = (nrm > 0.0).then_some(res.initial_energy);
        Ok((
            Ritz {
                value: res.energy,
                vector: res.vector,
                converged: res.converged,
            },
            e0,
        ))
    }

    fn solve_lowest_projected(
        &self,
        proj: &BondMetricProjector,
        v0: &[C64],
        options: &EigenOptions,
        null_tol: f64,
        cap_norm: bool,
    ) -> Result<(Ritz<C64>, Option<f64>), Error> {
        let v0_norm = norm(v0).max(1.0);
        let (mut ritz, mut init_e) = proj.solve_lowest(self, v0, options)?;
        // On 2-site updates (which undergo Frobenius SVD truncation), back
        // off if inverting a near-null mode of `N_bond` inflated `‖θ̃‖_F`.
        // On 1-site updates there is zero truncation, so keep full accuracy!
        if cap_norm {
            let mut reg = null_tol.max(1e-10);
            for _ in 0..3 {
                let sol_norm = norm(&ritz.vector);
                if sol_norm <= 50.0 * v0_norm || reg >= 1e-4 {
                    break;
                }
                reg = (reg * 100.0).min(1e-4);
                let Some(proj_reg) = BondMetricProjector::try_build(self, reg) else {
                    break;
                };
                (ritz, init_e) = proj_reg.solve_lowest(self, v0, options)?;
            }
        }
        // When PWE truncation raised `null_tol` above exact machine-null
        // tolerance, modes dropped from `N_bond` can still have non-zero
        // weight under full `(H, N)`. Signal `None` so callers verify
        // monotonicity against the full operators.
        let exact_e0 = if null_tol > 1e-9 || !init_e.is_finite() {
            None
        } else {
            Some(init_e)
        };
        Ok((ritz, exact_e0))
    }

    /// Evolve `i Ñ dx/dt = H̃ x` in place for time `dt`. Uses exact bond-metric
    /// projection + standard `krylov_evolve` whenever `bond_dim ≤ MAX_BOND_METRIC_DIM`,
    /// falling back to Jacobi-preconditioned matrix-free `N`-inner-product Lanczos
    /// in `O(p D χ³)` for larger bonds.
    ///
    /// Returns the built [`BondMetricProjector`] (if any) so two-site TDVP can
    /// reuse it for exact `N`-norm pair polishing without recomputing `N_bond` EVD.
    pub(in crate::mps::periodic) fn evolve_local(
        &self,
        x: &mut [C64],
        dt: f64,
        null_tol: f64,
    ) -> Result<Option<BondMetricProjector>, Error> {
        if dt == 0.0 || x.is_empty() {
            return Ok(None);
        }
        if self.n_is_identity {
            #[cfg(feature = "gpu")]
            if self.layout.is_none()
                && let Some(gpu) = &self.ham_op.gpu
            {
                gpu.evolve(x, dt)?;
                return Ok(None);
            }
            evolve_generalized(
                &self.ham_linear_op(),
                &self.norm_linear_op(),
                x,
                dt,
                true,
                None,
                null_tol,
            )?;
            return Ok(None);
        }
        if let Some(proj) = BondMetricProjector::try_build(self, null_tol) {
            let x_norm = norm(x).max(1.0);
            let mut trial = x.to_vec();
            proj.evolve(self, &mut trial, dt)?;
            let mut reg = null_tol.max(1e-12);
            for _ in 0..3 {
                let t_norm = norm(&trial);
                if t_norm <= 1e4 * x_norm || reg >= 1e-4 {
                    break;
                }
                reg = (reg * 100.0).min(1e-4);
                let Some(proj_reg) = BondMetricProjector::try_build(self, reg) else {
                    break;
                };
                trial.copy_from_slice(x);
                proj_reg.evolve(self, &mut trial, dt)?;
            }
            x.copy_from_slice(&trial);
            return Ok(Some(proj));
        }
        evolve_generalized(
            &self.ham_linear_op(),
            &self.norm_linear_op(),
            x,
            dt,
            false,
            Some(&self.n_diag),
            null_tol,
        )?;
        Ok(None)
    }

    /// Polish a truncated two-site split `(a_full, b_full)` in the exact
    /// periodic `N`-norm (`min ‖Y (Ã B̃) - Y Θ̃‖_2^2`) via up to 2 sweeps of
    /// alternating minimum-norm least squares.
    ///
    /// Unweighted Frobenius SVD of `Θ̃` can waste rank on `ker(N_bond)` or
    /// `1/√λ`-amplified near-null modes, dropping physical `N`-norm weight.
    /// Polishing directly in the `Y`-metric (`N = Y† Y`) removes `ker(N)`
    /// contamination completely and restores exact norm conservation and
    /// optimal Hilbert-space truncation error for both dense and symmetric MPS.
    pub(in crate::mps::periodic) fn n_norm_polish_pair(
        &self,
        x_target: &[C64],
        (a_full, b_full): (&mut Tensor, &mut Tensor),
        sym_sites: Option<(&PeriodicSymmetry, usize, usize)>,
        absorb: Absorb,
        proj: &BondMetricProjector,
    ) -> bool {
        if self.n_is_identity || self.phys != 4 {
            return false;
        }
        if proj.proj_dim() > 4 * MAX_BOND_METRIC_DIM {
            return false;
        }
        let eval_err = |a: &Tensor, b: &Tensor| -> f64 {
            let theta = two_site_dense(a, b);
            let va = self.to_solver_vec(&theta);
            let diff: Vec<C64> = va.iter().zip(x_target).map(|(&u, &v)| u - v).collect();
            let mut nd = vec![ZERO; diff.len()];
            self.norm_linear_op().apply(&diff, &mut nd);
            dot(&diff, &nd).re.max(0.0)
        };
        let err0 = eval_err(a_full, b_full);
        if err0 <= 1e-16 {
            return false;
        }
        let z_target = proj.project_in(x_target);
        let k = a_full.right;
        if k == 0 {
            return false;
        }

        let (a_tilde, b_tilde) = self.pair_full_to_gauge(a_full, b_full);
        let (a_cand, b_cand) = match (proj, sym_sites) {
            (BondMetricProjector::Dense { y_mat, .. }, None) => {
                self.polish_pair_dense(y_mat.as_ref(), &z_target, a_tilde, b_tilde, absorb)
            }
            (BondMetricProjector::Symmetric { blocks, .. }, Some((sym, q1, q2))) => self
                .polish_pair_symmetric(
                    &SymPolishInput {
                        blocks,
                        sym,
                        q1,
                        q2,
                        z_target: &z_target,
                        absorb,
                    },
                    a_tilde,
                    b_tilde,
                ),
            _ => return false,
        };

        let err1 = eval_err(&a_cand, &b_cand);
        if err1.is_finite() && err1 < err0 {
            *a_full = a_cand;
            *b_full = b_cand;
            true
        } else {
            false
        }
    }

    /// Transform initial full-bond pair `(a_full, b_full)` into gauge
    /// coordinates `(a_tilde, b_tilde)`.
    fn pair_full_to_gauge(&self, a_full: &Tensor, b_full: &Tensor) -> (Mat<C64>, Mat<C64>) {
        let k = a_full.right;
        let (l_eff, r_eff, l_full, r_full) = (self.l_eff, self.r_eff, self.l_full, self.r_full);
        let mut a_tilde = Mat::<C64>::zeros(l_eff * 2, k);
        for p1 in 0..2 {
            let ap = Mat::<C64>::from_fn(l_full, k, |l, c| a_full.entry(l, p1, c));
            let prod = matmul(self.g_l_inv.as_ref(), ap.as_ref());
            for i in 0..l_eff {
                for c in 0..k {
                    a_tilde[(i * 2 + p1, c)] = prod[(i, c)];
                }
            }
        }
        let mut b_tilde = Mat::<C64>::zeros(k, 2 * r_eff);
        for p2 in 0..2 {
            let bp = Mat::<C64>::from_fn(k, r_full, |c, r| b_full.entry(c, p2, r));
            let prod = matmul(bp.as_ref(), self.g_r_inv.transpose());
            for c in 0..k {
                for j in 0..r_eff {
                    b_tilde[(c, p2 * r_eff + j)] = prod[(c, j)];
                }
            }
        }
        (a_tilde, b_tilde)
    }

    /// Map gauge-coordinate pair `(a_tilde, b_tilde)` back to full bond
    /// coordinates `(a_raw, b_raw)`.
    fn pair_gauge_to_full(&self, a_tilde: &Mat<C64>, b_tilde: &Mat<C64>) -> (Mat<C64>, Mat<C64>) {
        let cur_k = a_tilde.ncols();
        let (l_eff, r_eff, l_full, r_full) = (self.l_eff, self.r_eff, self.l_full, self.r_full);
        let mut a_raw = Mat::<C64>::zeros(l_full * 2, cur_k);
        for p1 in 0..2 {
            let ap = Mat::<C64>::from_fn(l_eff, cur_k, |i, al| a_tilde[(i * 2 + p1, al)]);
            let prod = matmul(self.g_l.as_ref(), ap.as_ref());
            for l in 0..l_full {
                for al in 0..cur_k {
                    a_raw[(l * 2 + p1, al)] = prod[(l, al)];
                }
            }
        }
        let mut b_raw = Mat::<C64>::zeros(cur_k, 2 * r_full);
        for p2 in 0..2 {
            let bp = Mat::<C64>::from_fn(cur_k, r_eff, |al, j| b_tilde[(al, p2 * r_eff + j)]);
            let prod = matmul(bp.as_ref(), self.g_r.transpose());
            for al in 0..cur_k {
                for r in 0..r_full {
                    b_raw[(al, p2 * r_full + r)] = prod[(al, r)];
                }
            }
        }
        (a_raw, b_raw)
    }

    /// Dense alternating least-squares `N`-norm pair polish.
    fn polish_pair_dense(
        &self,
        y_mat: MatRef<'_, C64>,
        z_target: &[C64],
        mut a_tilde: Mat<C64>,
        mut b_tilde: Mat<C64>,
        absorb: Absorb,
    ) -> (Tensor, Tensor) {
        let (l_eff, r_eff) = (self.l_eff, self.r_eff);
        let rk = y_mat.nrows();
        let mut cur_k = a_tilde.ncols();

        // Pre-reshape Y for B-step (`(rk * r_eff) × l_eff`) and A-step (`(rk * l_eff) × r_eff`).
        let y_for_b = Mat::<C64>::from_fn(rk * r_eff, l_eff, |row, i| {
            let c = row / r_eff;
            let j = row % r_eff;
            y_mat[(c, i * r_eff + j)]
        });
        let y_for_a = Mat::<C64>::from_fn(rk * l_eff, r_eff, |row, j| {
            let c = row / l_eff;
            let i = row % l_eff;
            y_mat[(c, i * r_eff + j)]
        });
        let rhs_b = Mat::<C64>::from_fn(2 * rk, 2, |row, p2| {
            let p1 = row / rk;
            let c = row % rk;
            z_target[(p1 * 2 + p2) * rk + c]
        });
        let rhs_a = Mat::<C64>::from_fn(2 * rk, 2, |row, p1| {
            let p2 = row / rk;
            let c = row % rk;
            z_target[(p1 * 2 + p2) * rk + c]
        });

        for _sweep in 0..2 {
            // Orthonormalize A before solving for B.
            if a_tilde.nrows() >= cur_k {
                let (q, _r_c) = thin_qr(a_tilde.as_ref());
                cur_k = q.ncols();
                a_tilde = q;
            }
            let res_b = dense_polish_b_step(
                y_for_b.as_ref(),
                rhs_b.as_ref(),
                a_tilde.as_ref(),
                &mut b_tilde,
                DensePolishDims {
                    l_eff,
                    r_eff,
                    rk,
                    cur_k,
                },
            );
            if res_b <= 1e-12 {
                break;
            }

            // Orthonormalize B before solving for A.
            if b_tilde.ncols() >= cur_k {
                let b_adj = b_tilde.adjoint().to_owned();
                let (q_adj, _r_adj) = thin_qr(b_adj.as_ref());
                cur_k = q_adj.ncols();
                b_tilde = q_adj.adjoint().to_owned();
            }
            let res_a = dense_polish_a_step(
                y_for_a.as_ref(),
                rhs_a.as_ref(),
                b_tilde.as_ref(),
                &mut a_tilde,
                DensePolishDims {
                    l_eff,
                    r_eff,
                    rk,
                    cur_k,
                },
            );
            if res_a <= 1e-12 {
                break;
            }
        }

        let (a_raw, b_raw) = self.pair_gauge_to_full(&a_tilde, &b_tilde);
        canonicalize_dense_pair(
            a_raw.as_ref(),
            b_raw.as_ref(),
            self.l_full,
            self.r_full,
            absorb,
        )
    }

    /// Block-sparse symmetric alternating least-squares `N`-norm pair polish.
    fn polish_pair_symmetric(
        &self,
        input: &SymPolishInput<'_>,
        mut a_tilde: Mat<C64>,
        mut b_tilde: Mat<C64>,
    ) -> (Tensor, Tensor) {
        let SymPolishInput {
            blocks,
            sym,
            q1,
            q2,
            z_target,
            absorb,
        } = *input;
        let left_sec = self.left_eff_sec.as_ref().unwrap();
        let right_sec = self.right_eff_sec.as_ref().unwrap();
        let mid_sec = &sym.bonds[q2];
        let k = a_tilde.ncols();
        let idx = SymPolishIndex::from_problem(self, sym, q1, q2, k);

        for _sweep in 0..2 {
            qr_sym_pair(
                &mut a_tilde,
                &mut b_tilde,
                left_sec,
                mid_sec,
                &idx.shift1,
                &sym.charges,
            );
            if sym_polish_b_step(&idx, blocks, z_target, &a_tilde, &mut b_tilde) <= 1e-12 {
                break;
            }

            lq_sym_pair(
                &mut a_tilde,
                &mut b_tilde,
                right_sec,
                mid_sec,
                &idx.shift2,
                &sym.charges,
            );
            if sym_polish_a_step(&idx, blocks, z_target, &mut a_tilde, &b_tilde) <= 1e-12 {
                break;
            }
        }

        let (mut a_raw, mut b_raw) = self.pair_gauge_to_full(&a_tilde, &b_tilde);
        let left_full_sec = sym.left_bond(q1);
        let right_full_sec = sym.right_bond(q2);
        match absorb {
            Absorb::Right => qr_sym_pair(
                &mut a_raw,
                &mut b_raw,
                left_full_sec,
                mid_sec,
                &idx.shift1,
                &sym.charges,
            ),
            Absorb::Left => lq_sym_pair(
                &mut a_raw,
                &mut b_raw,
                right_full_sec,
                mid_sec,
                &idx.shift2,
                &sym.charges,
            ),
        }
        (
            Tensor::from_matrix(a_raw.as_ref(), self.l_full, k),
            Tensor::from_matrix(b_raw.as_ref(), k, self.r_full),
        )
    }
}

fn normalized_seed(v0: &[C64], dim: usize) -> Vec<C64> {
    let nrm = norm(v0);
    if nrm > 0.0 {
        v0.iter().map(|&a| a / nrm).collect()
    } else {
        let mut u = vec![ZERO; dim];
        u[0] = ONE;
        u
    }
}

/// Dimensions for dense alternating least-squares pair-polish steps.
#[derive(Clone, Copy)]
struct DensePolishDims {
    l_eff: usize,
    r_eff: usize,
    rk: usize,
    cur_k: usize,
}

/// Inputs to [`LocalProblem::polish_pair_symmetric`].
#[derive(Clone, Copy)]
struct SymPolishInput<'a> {
    blocks: &'a [SymMetricBlock],
    sym: &'a PeriodicSymmetry,
    q1: usize,
    q2: usize,
    z_target: &'a [C64],
    absorb: Absorb,
}

/// Dense B-step: solve `min_B ‖M_A B - rhs_b‖_2^2` and return residual norm.
fn dense_polish_b_step(
    y_for_b: MatRef<'_, C64>,
    rhs_b: MatRef<'_, C64>,
    a_tilde: MatRef<'_, C64>,
    b_tilde: &mut Mat<C64>,
    dims: DensePolishDims,
) -> f64 {
    let DensePolishDims {
        l_eff,
        r_eff,
        rk,
        cur_k,
    } = dims;
    let mut m_a = Mat::<C64>::zeros(2 * rk, cur_k * r_eff);
    for p1 in 0..2 {
        let ap = Mat::<C64>::from_fn(l_eff, cur_k, |i, al| a_tilde[(i * 2 + p1, al)]);
        let prod = matmul(y_for_b, ap.as_ref()); // (rk * r_eff) × cur_k
        for c in 0..rk {
            for j in 0..r_eff {
                for al in 0..cur_k {
                    m_a[(p1 * rk + c, al * r_eff + j)] = prod[(c * r_eff + j, al)];
                }
            }
        }
    }
    let b_sol = min_norm_lstsq(m_a.as_ref(), rhs_b, 1e-12);
    let res_b = matmul(m_a.as_ref(), b_sol.as_ref()) - rhs_b;
    *b_tilde = Mat::<C64>::from_fn(cur_k, 2 * r_eff, |al, col| {
        let p2 = col / r_eff;
        let j = col % r_eff;
        b_sol[(al * r_eff + j, p2)]
    });
    res_b.norm_l2()
}

/// Dense A-step: solve `min_A ‖M_B A - rhs_a‖_2^2` and return residual norm.
fn dense_polish_a_step(
    y_for_a: MatRef<'_, C64>,
    rhs_a: MatRef<'_, C64>,
    b_tilde: MatRef<'_, C64>,
    a_tilde: &mut Mat<C64>,
    dims: DensePolishDims,
) -> f64 {
    let DensePolishDims {
        l_eff,
        r_eff,
        rk,
        cur_k,
    } = dims;
    let mut m_b = Mat::<C64>::zeros(2 * rk, l_eff * cur_k);
    for p2 in 0..2 {
        let bp_t = Mat::<C64>::from_fn(r_eff, cur_k, |j, al| b_tilde[(al, p2 * r_eff + j)]);
        let prod = matmul(y_for_a, bp_t.as_ref()); // (rk * l_eff) × cur_k
        for c in 0..rk {
            for i in 0..l_eff {
                for al in 0..cur_k {
                    m_b[(p2 * rk + c, i * cur_k + al)] = prod[(c * l_eff + i, al)];
                }
            }
        }
    }
    let a_sol = min_norm_lstsq(m_b.as_ref(), rhs_a, 1e-12);
    let res_a = matmul(m_b.as_ref(), a_sol.as_ref()) - rhs_a;
    *a_tilde = Mat::<C64>::from_fn(l_eff * 2, cur_k, |row, al| {
        let i = row / 2;
        let p1 = row % 2;
        a_sol[(i * cur_k + al, p1)]
    });
    res_a.norm_l2()
}

/// Restore strict canonical gauge on a dense pair `(a_raw, b_raw)`.
fn canonicalize_dense_pair(
    a_raw: MatRef<'_, C64>,
    b_raw: MatRef<'_, C64>,
    l_full: usize,
    r_full: usize,
    absorb: Absorb,
) -> (Tensor, Tensor) {
    match absorb {
        Absorb::Right => {
            let (q_l, r_c) = thin_qr(a_raw);
            let fk = q_l.ncols();
            let bf = matmul(r_c.as_ref(), b_raw);
            (
                Tensor::from_matrix(q_l.as_ref(), l_full, fk),
                Tensor::from_matrix(bf.as_ref(), fk, r_full),
            )
        }
        Absorb::Left => {
            let b_adj = b_raw.adjoint().to_owned();
            let (q_adj, r_adj) = thin_qr(b_adj.as_ref());
            let q_r = q_adj.adjoint().to_owned();
            let l_c = r_adj.adjoint().to_owned();
            let fk = q_r.nrows();
            let af = matmul(a_raw, l_c.as_ref());
            (
                Tensor::from_matrix(af.as_ref(), l_full, fk),
                Tensor::from_matrix(q_r.as_ref(), fk, r_full),
            )
        }
    }
}

/// Precomputed sector maps and allowed column tables for symmetric pair polish.
struct SymPolishIndex<'a> {
    left_sec: &'a Sectors,
    right_sec: &'a Sectors,
    mid_sec: &'a Sectors,
    charges: &'a Charges,
    r_eff: usize,
    k: usize,
    a_sec_map: Vec<usize>,
    r_sec_map: Vec<usize>,
    shift1: [Label; 2],
    shift2: [Label; 2],
    b_cols: [Vec<(usize, usize)>; 2],
    b_col_idx: [Vec<Option<usize>>; 2],
    a_cols: [Vec<(usize, usize)>; 2],
    a_col_idx: [Vec<Option<usize>>; 2],
}

impl<'a> SymPolishIndex<'a> {
    fn from_problem(
        problem: &'a LocalProblem,
        sym: &'a PeriodicSymmetry,
        q1: usize,
        q2: usize,
        k: usize,
    ) -> Self {
        let left_sec = problem.left_eff_sec.as_ref().unwrap();
        let right_sec = problem.right_eff_sec.as_ref().unwrap();
        let mid_sec = &sym.bonds[q2];
        let (l_eff, r_eff) = (problem.l_eff, problem.r_eff);
        let mut a_sec_map = vec![0usize; l_eff];
        for s in 0..left_sec.len() {
            for i in left_sec.range(s) {
                a_sec_map[i] = s;
            }
        }
        let mut r_sec_map = vec![0usize; r_eff];
        for s in 0..right_sec.len() {
            for j in right_sec.range(s) {
                r_sec_map[j] = s;
            }
        }
        let shift1 = [sym.site_shift(q1, 0), sym.site_shift(q1, 1)];
        let shift2 = [sym.site_shift(q2, 0), sym.site_shift(q2, 1)];

        let mut b_cols: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
        let mut b_col_idx: [Vec<Option<usize>>; 2] = [vec![None; k * r_eff], vec![None; k * r_eff]];
        for p2 in 0..2 {
            for sm in 0..mid_sec.len() {
                let q_r = sym.charges.add(mid_sec.label(sm), &shift2[p2]);
                let Some(sr) = right_sec.find(&q_r) else {
                    continue;
                };
                for al in mid_sec.range(sm) {
                    for j in right_sec.range(sr) {
                        let idx = b_cols[p2].len();
                        b_cols[p2].push((al, j));
                        b_col_idx[p2][al * r_eff + j] = Some(idx);
                    }
                }
            }
        }
        let mut a_cols: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
        let mut a_col_idx: [Vec<Option<usize>>; 2] = [vec![None; l_eff * k], vec![None; l_eff * k]];
        for p1 in 0..2 {
            for sl in 0..left_sec.len() {
                let q_m = sym.charges.add(left_sec.label(sl), &shift1[p1]);
                let Some(sm) = mid_sec.find(&q_m) else {
                    continue;
                };
                for i in left_sec.range(sl) {
                    for al in mid_sec.range(sm) {
                        let idx = a_cols[p1].len();
                        a_cols[p1].push((i, al));
                        a_col_idx[p1][i * k + al] = Some(idx);
                    }
                }
            }
        }
        SymPolishIndex {
            left_sec,
            right_sec,
            mid_sec,
            charges: &sym.charges,
            r_eff,
            k,
            a_sec_map,
            r_sec_map,
            shift1,
            shift2,
            b_cols,
            b_col_idx,
            a_cols,
            a_col_idx,
        }
    }

    fn mid_for_lp1(&self, ls: usize, p1: usize) -> Option<std::ops::Range<usize>> {
        let q = self.charges.add(self.left_sec.label(ls), &self.shift1[p1]);
        self.mid_sec.find(&q).map(|s| self.mid_sec.range(s))
    }

    fn mid_for_rp2(&self, rs: usize, p2: usize) -> Option<std::ops::Range<usize>> {
        let q = self.charges.sub(self.right_sec.label(rs), &self.shift2[p2]);
        self.mid_sec.find(&q).map(|s| self.mid_sec.range(s))
    }
}

/// QR-orthonormalize `a_mat` per middle sector and absorb `R` into `b_mat`,
/// preserving `mid_sec`.
fn qr_sym_pair(
    a_mat: &mut Mat<C64>,
    b_mat: &mut Mat<C64>,
    left_sec: &Sectors,
    mid_sec: &Sectors,
    shift1: &[Label; 2],
    charges: &Charges,
) {
    let b_cols = b_mat.ncols();
    for sm in 0..mid_sec.len() {
        let rm = mid_sec.range(sm);
        let dm = rm.len();
        let mut rows = Vec::new();
        for (p1, sh) in shift1.iter().enumerate() {
            let q_l = charges.sub(mid_sec.label(sm), sh);
            if let Some(sl) = left_sec.find(&q_l) {
                for l in left_sec.range(sl) {
                    rows.push(l * 2 + p1);
                }
            }
        }
        if rows.len() < dm || dm == 0 {
            continue;
        }
        let sub = Mat::<C64>::from_fn(rows.len(), dm, |r, c| a_mat[(rows[r], rm.start + c)]);
        let (q, rc) = thin_qr(sub.as_ref());
        for (r, &row) in rows.iter().enumerate() {
            for c in 0..dm {
                a_mat[(row, rm.start + c)] = q[(r, c)];
            }
        }
        let b_sub = Mat::<C64>::from_fn(dm, b_cols, |r, c| b_mat[(rm.start + r, c)]);
        let b_new = matmul(rc.as_ref(), b_sub.as_ref());
        for r in 0..dm {
            for c in 0..b_cols {
                b_mat[(rm.start + r, c)] = b_new[(r, c)];
            }
        }
    }
}

/// LQ-orthonormalize `b_mat` per middle sector and absorb `L` into `a_mat`,
/// preserving `mid_sec`.
fn lq_sym_pair(
    a_mat: &mut Mat<C64>,
    b_mat: &mut Mat<C64>,
    right_sec: &Sectors,
    mid_sec: &Sectors,
    shift2: &[Label; 2],
    charges: &Charges,
) {
    let r_dim = right_sec.dim();
    let a_rows = a_mat.nrows();
    for sm in 0..mid_sec.len() {
        let rm = mid_sec.range(sm);
        let dm = rm.len();
        let mut cols = Vec::new();
        for (p2, sh) in shift2.iter().enumerate() {
            let q_r = charges.add(mid_sec.label(sm), sh);
            if let Some(sr) = right_sec.find(&q_r) {
                for r in right_sec.range(sr) {
                    cols.push(p2 * r_dim + r);
                }
            }
        }
        if cols.len() < dm || dm == 0 {
            continue;
        }
        let sub_adj =
            Mat::<C64>::from_fn(cols.len(), dm, |r, c| b_mat[(rm.start + c, cols[r])].conj());
        let (q_adj, r_adj) = thin_qr(sub_adj.as_ref());
        let l_c = r_adj.adjoint().to_owned();
        for (c_idx, &col) in cols.iter().enumerate() {
            for r in 0..dm {
                b_mat[(rm.start + r, col)] = q_adj[(c_idx, r)].conj();
            }
        }
        let a_sub = Mat::<C64>::from_fn(a_rows, dm, |r, c| a_mat[(r, rm.start + c)]);
        let a_new = matmul(a_sub.as_ref(), l_c.as_ref());
        for r in 0..a_rows {
            for c in 0..dm {
                a_mat[(r, rm.start + c)] = a_new[(r, c)];
            }
        }
    }
}

/// Symmetric B-step decoupled per `p2`, returning combined residual norm.
fn sym_polish_b_step(
    idx: &SymPolishIndex<'_>,
    blocks: &[SymMetricBlock],
    z_target: &[C64],
    a_tilde: &Mat<C64>,
    b_tilde: &mut Mat<C64>,
) -> f64 {
    let r_eff = idx.r_eff;
    let mut res_b_sq = 0.0f64;
    b_tilde.fill(ZERO);
    for p2 in 0..2 {
        let nb = idx.b_cols[p2].len();
        let rk0 = blocks[p2].y_mat.nrows();
        let rk1 = blocks[2 + p2].y_mat.nrows();
        let nrows = rk0 + rk1;
        if nb == 0 || nrows == 0 {
            continue;
        }
        let mut m_a = Mat::<C64>::zeros(nrows, nb);
        let mut rhs = Mat::<C64>::zeros(nrows, 1);
        for p1 in 0..2 {
            let blk = &blocks[p1 * 2 + p2];
            let rkp = blk.y_mat.nrows();
            if rkp == 0 {
                continue;
            }
            let row_off = if p1 == 0 { 0 } else { rk0 };
            for c in 0..rkp {
                rhs[(row_off + c, 0)] = z_target[blk.offset + c];
            }
            for a_idx in 0..blk.compact.len() {
                let li = blk.l_idx[a_idx];
                let ri = blk.r_idx[a_idx];
                let Some(rm) = idx.mid_for_lp1(idx.a_sec_map[li], p1) else {
                    continue;
                };
                for al in rm {
                    let Some(col) = idx.b_col_idx[p2][al * r_eff + ri] else {
                        continue;
                    };
                    let av = a_tilde[(li * 2 + p1, al)];
                    if av != ZERO {
                        for c in 0..rkp {
                            m_a[(row_off + c, col)] += blk.y_mat[(c, a_idx)] * av;
                        }
                    }
                }
            }
        }
        let sol = min_norm_lstsq(m_a.as_ref(), rhs.as_ref(), 1e-12);
        let res = matmul(m_a.as_ref(), sol.as_ref()) - &rhs;
        res_b_sq += res.norm_l2().powi(2);
        for (col, &(al, j)) in idx.b_cols[p2].iter().enumerate() {
            b_tilde[(al, p2 * r_eff + j)] = sol[(col, 0)];
        }
    }
    res_b_sq.sqrt()
}

/// Symmetric A-step decoupled per `p1`, returning combined residual norm.
fn sym_polish_a_step(
    idx: &SymPolishIndex<'_>,
    blocks: &[SymMetricBlock],
    z_target: &[C64],
    a_tilde: &mut Mat<C64>,
    b_tilde: &Mat<C64>,
) -> f64 {
    let (r_eff, k) = (idx.r_eff, idx.k);
    let mut res_a_sq = 0.0f64;
    a_tilde.fill(ZERO);
    for p1 in 0..2 {
        let na = idx.a_cols[p1].len();
        let rk0 = blocks[p1 * 2].y_mat.nrows();
        let rk1 = blocks[p1 * 2 + 1].y_mat.nrows();
        let nrows = rk0 + rk1;
        if na == 0 || nrows == 0 {
            continue;
        }
        let mut m_b = Mat::<C64>::zeros(nrows, na);
        let mut rhs = Mat::<C64>::zeros(nrows, 1);
        for p2 in 0..2 {
            let blk = &blocks[p1 * 2 + p2];
            let rkp = blk.y_mat.nrows();
            if rkp == 0 {
                continue;
            }
            let row_off = if p2 == 0 { 0 } else { rk0 };
            for c in 0..rkp {
                rhs[(row_off + c, 0)] = z_target[blk.offset + c];
            }
            for a_idx in 0..blk.compact.len() {
                let li = blk.l_idx[a_idx];
                let ri = blk.r_idx[a_idx];
                let Some(rm) = idx.mid_for_rp2(idx.r_sec_map[ri], p2) else {
                    continue;
                };
                for al in rm {
                    let Some(col) = idx.a_col_idx[p1][li * k + al] else {
                        continue;
                    };
                    let bv = b_tilde[(al, p2 * r_eff + ri)];
                    if bv != ZERO {
                        for c in 0..rkp {
                            m_b[(row_off + c, col)] += blk.y_mat[(c, a_idx)] * bv;
                        }
                    }
                }
            }
        }
        let sol = min_norm_lstsq(m_b.as_ref(), rhs.as_ref(), 1e-12);
        let res = matmul(m_b.as_ref(), sol.as_ref()) - &rhs;
        res_a_sq += res.norm_l2().powi(2);
        for (col, &(i, al)) in idx.a_cols[p1].iter().enumerate() {
            a_tilde[(i * 2 + p1, al)] = sol[(col, 0)];
        }
    }
    res_a_sq.sqrt()
}

/// Minimum-norm least-squares solution `min ‖A X - B‖_F` via thin SVD pseudoinverse.
fn min_norm_lstsq(a: MatRef<'_, C64>, b: MatRef<'_, C64>, rcond: f64) -> Mat<C64> {
    let (u, s, v) = thin_svd(a);
    let s_max = s.iter().copied().fold(0.0f64, f64::max);
    if s_max <= 0.0 {
        return Mat::zeros(a.ncols(), b.ncols());
    }
    let thresh = rcond * s_max;
    let mut ub = matmul(u.adjoint(), b);
    for i in 0..s.len() {
        let inv = if s[i] > thresh { 1.0 / s[i] } else { 0.0 };
        for j in 0..ub.ncols() {
            ub[(i, j)] *= inv;
        }
    }
    matmul(v.as_ref(), ub.as_ref())
}
