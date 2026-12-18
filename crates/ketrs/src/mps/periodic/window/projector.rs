//! Canonical bond-metric orthogonaliser (`BondMetricProjector`) and projected
//! local Hamiltonian operator (`ProjectedHamOp`).

use super::local::LocalProblem;
use super::ops::LocalHamOp;
use super::{PackedScratch, ensure_len, with_packed_scratch};
use crate::error::Error;
use crate::mps::linalg::{hermitian_evd, matmul};
use crate::mps::periodic::symmetric::PeriodicLayout;
use crate::mps::{ONE, ZERO};
use crate::statevector::eigen::{EigenOptions, Ritz};
use crate::statevector::krylov::{
    LinearOperator, dot, krylov_expm_stored, lanczos_lowest_stored, norm,
};
use faer::Mat;
use num_complex::Complex64 as C64;

/// Maximum single-block bond metric dimension for direct `N_bond`
/// canonical orthogonalization on general rings (`χ ≤ 8` dense, or small
/// symmetric blocks; above this, `O(p D χ³)` Jacobi-preconditioned matrix-free
/// Davidson / subspace Rayleigh–Ritz runs so we never pay `O(χ⁶)` EVD cost).
pub(super) const MAX_BOND_METRIC_DIM: usize = 64;

/// On small rings (`n <= 12`) where `N_bond` is structurally rank-deficient
/// (`χ² > 2^{L_opp}`), allow direct bond-metric projection up to dim 256.
const SHORT_RING_BOND_METRIC_DIM: usize = 256;

/// Exact canonical orthogonaliser `X = U_kept D_kept^{-1/2}`, `Y = D_kept^{1/2} U_kept†`
/// of the bond metric `N_bond` (dense: shared across all `phys` states;
/// symmetric: block-diagonal per physical state `p`).
pub(in crate::mps::periodic) enum BondMetricProjector {
    Dense {
        l: usize,
        r: usize,
        phys: usize,
        /// `X` of shape `(l * r) × r_kept`.
        x_mat: Mat<C64>,
        /// `Y` of shape `r_kept × (l * r)`.
        y_mat: Mat<C64>,
    },
    Symmetric {
        r: usize,
        phys: usize,
        /// Per physical state `p`: `(compact_indices, l_indices, r_indices, X_p, Y_p, proj_offset)`.
        blocks: Vec<SymMetricBlock>,
        total_proj: usize,
    },
}

pub(in crate::mps::periodic) struct SymMetricBlock {
    pub(super) compact: Vec<usize>,
    pub(super) l_idx: Vec<usize>,
    pub(super) r_idx: Vec<usize>,
    pub(super) x_mat: Mat<C64>,
    pub(super) y_mat: Mat<C64>,
    pub(super) offset: usize,
}

impl BondMetricProjector {
    pub(super) fn try_build(prob: &LocalProblem, null_tol: f64) -> Option<Self> {
        let max_dim = if prob.short_ring {
            SHORT_RING_BOND_METRIC_DIM
        } else {
            MAX_BOND_METRIC_DIM
        };
        let thresh_rel = null_tol.max(1e-12);
        match &prob.layout {
            None => Self::try_build_dense(prob, thresh_rel, max_dim),
            Some(layout) => Self::try_build_symmetric(prob, layout, thresh_rel, max_dim),
        }
    }

    fn try_build_dense(prob: &LocalProblem, thresh_rel: f64, max_dim: usize) -> Option<Self> {
        let (l, r, phys) = (prob.l_eff, prob.r_eff, prob.phys);
        let m = l * r;
        if m == 0 || m > max_dim {
            return None;
        }
        // Build N_bond[(i, j), (i', j')] = Σ_μ L_μ[i, i'] R_μ[j, j'] in ONE GEMM!
        let k = prob.norm_terms.len();
        let mut a_mat = Mat::<C64>::zeros(l * l, k);
        let mut b_mat = Mat::<C64>::zeros(k, r * r);
        for (mu, (lm, rm)) in prob.norm_terms.iter().enumerate() {
            for i in 0..l {
                for ip in 0..l {
                    a_mat[(i * l + ip, mu)] = lm[(i, ip)];
                }
            }
            for j in 0..r {
                for jp in 0..r {
                    b_mat[(mu, j * r + jp)] = rm[(j, jp)];
                }
            }
        }
        let prod = matmul(a_mat.as_ref(), b_mat.as_ref()); // (l²) × (r²)
        let mut n_bond = Mat::<C64>::zeros(m, m);
        for i in 0..l {
            for j in 0..r {
                let row = i * r + j;
                for ip in 0..l {
                    for jp in 0..r {
                        let col = ip * r + jp;
                        if row >= col {
                            let v1 = prod[(i * l + ip, j * r + jp)];
                            let v2 = prod[(ip * l + i, jp * r + j)].conj();
                            let val = (v1 + v2) * 0.5;
                            n_bond[(row, col)] = val;
                            n_bond[(col, row)] = val.conj();
                        }
                    }
                }
            }
        }
        let (vals, u) = hermitian_evd(n_bond.as_ref());
        let max_n = vals.iter().copied().fold(0.0f64, f64::max);
        if max_n <= 0.0 {
            return None;
        }
        let thresh = thresh_rel * max_n;
        let kept: Vec<usize> = vals
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v > thresh)
            .map(|(idx, _)| idx)
            .collect();
        if kept.is_empty() {
            return None;
        }
        let rk = kept.len();
        let x_mat = Mat::<C64>::from_fn(m, rk, |row, c| {
            let idx = kept[c];
            u[(row, idx)] / vals[idx].sqrt()
        });
        let y_mat = Mat::<C64>::from_fn(rk, m, |c, col| {
            let idx = kept[c];
            u[(col, idx)].conj() * vals[idx].sqrt()
        });
        Some(BondMetricProjector::Dense {
            l,
            r,
            phys,
            x_mat,
            y_mat,
        })
    }

    fn try_build_symmetric(
        prob: &LocalProblem,
        layout: &PeriodicLayout,
        thresh_rel: f64,
        max_dim: usize,
    ) -> Option<Self> {
        let (r, phys) = (prob.r_eff, prob.phys);
        // Group compact indices by physical state `p ∈ 0..phys`.
        let mut by_p: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> =
            vec![(Vec::new(), Vec::new(), Vec::new()); phys];
        for &(s, _ds, offset, width) in &layout.rows {
            let rs = layout.left.range(s);
            for p in 0..phys {
                let Some((_, col0, t)) = layout.cols[s * phys + p] else {
                    continue;
                };
                let rt = layout.right.range(t);
                for (a, li) in rs.clone().enumerate() {
                    for (b, ri) in rt.clone().enumerate() {
                        by_p[p].0.push(offset + a * width + col0 + b);
                        by_p[p].1.push(li);
                        by_p[p].2.push(ri);
                    }
                }
            }
        }
        if by_p.iter().any(|b| b.0.len() > max_dim) {
            return None;
        }
        // EVD each physical block `N_p`.
        let mut evds: Vec<(Vec<f64>, Mat<C64>)> = Vec::with_capacity(phys);
        let mut max_n = 0.0f64;
        for (_, l_idx, r_idx) in &by_p {
            let mp = l_idx.len();
            if mp == 0 {
                evds.push((Vec::new(), Mat::zeros(0, 0)));
                continue;
            }
            let mut n_p = Mat::<C64>::zeros(mp, mp);
            for (lm, rm) in &prob.norm_terms {
                for a in 0..mp {
                    let (la, ra) = (l_idx[a], r_idx[a]);
                    for b in 0..=a {
                        let (lb, rb) = (l_idx[b], r_idx[b]);
                        let v1 = lm[(la, lb)] * rm[(ra, rb)];
                        let v2 = (lm[(lb, la)] * rm[(rb, ra)]).conj();
                        n_p[(a, b)] += (v1 + v2) * 0.5;
                    }
                }
            }
            for a in 0..mp {
                n_p[(a, a)] = C64::new(n_p[(a, a)].re, 0.0);
                for b in 0..a {
                    let v = n_p[(a, b)];
                    n_p[(b, a)] = v.conj();
                }
            }
            let (vals, u) = hermitian_evd(n_p.as_ref());
            for &v in &vals {
                max_n = max_n.max(v);
            }
            evds.push((vals, u));
        }
        if max_n <= 0.0 {
            return None;
        }
        let thresh = thresh_rel * max_n;
        let mut blocks = Vec::with_capacity(phys);
        let mut total_proj = 0;
        for ((compact, l_idx, r_idx), (vals, u)) in by_p.into_iter().zip(evds) {
            let mp = compact.len();
            let kept: Vec<usize> = vals
                .iter()
                .enumerate()
                .filter(|&(_, &v)| v > thresh)
                .map(|(idx, _)| idx)
                .collect();
            let rk = kept.len();
            let x_mat = Mat::<C64>::from_fn(mp, rk, |row, c| {
                let idx = kept[c];
                u[(row, idx)] / vals[idx].sqrt()
            });
            let y_mat = Mat::<C64>::from_fn(rk, mp, |c, col| {
                let idx = kept[c];
                u[(col, idx)].conj() * vals[idx].sqrt()
            });
            blocks.push(SymMetricBlock {
                compact,
                l_idx,
                r_idx,
                x_mat,
                y_mat,
                offset: total_proj,
            });
            total_proj += rk;
        }
        if total_proj == 0 {
            return None;
        }
        Some(BondMetricProjector::Symmetric {
            r,
            phys,
            blocks,
            total_proj,
        })
    }

    pub(super) fn proj_dim(&self) -> usize {
        match self {
            BondMetricProjector::Dense { phys, x_mat, .. } => phys * x_mat.ncols(),
            BondMetricProjector::Symmetric { total_proj, .. } => *total_proj,
        }
    }

    /// Map full/compact vector `v` into projected orthonormal coordinates `z = Y v`.
    pub(super) fn project_in(&self, v: &[C64]) -> Vec<C64> {
        match self {
            BondMetricProjector::Dense {
                l, r, phys, y_mat, ..
            } => {
                let m = l * r;
                let rk = y_mat.nrows();
                let mut v_mp = Mat::<C64>::zeros(m, *phys);
                for i in 0..*l {
                    for p in 0..*phys {
                        for j in 0..*r {
                            v_mp[(i * r + j, p)] = v[(i * phys + p) * r + j];
                        }
                    }
                }
                let z_mat = matmul(y_mat.as_ref(), v_mp.as_ref()); // rk × phys
                let mut out = vec![ZERO; phys * rk];
                for p in 0..*phys {
                    for c in 0..rk {
                        out[p * rk + c] = z_mat[(c, p)];
                    }
                }
                out
            }
            BondMetricProjector::Symmetric {
                blocks, total_proj, ..
            } => {
                let mut out = vec![ZERO; *total_proj];
                for blk in blocks {
                    let rk = blk.y_mat.nrows();
                    if rk == 0 {
                        continue;
                    }
                    let mp = blk.compact.len();
                    for c in 0..rk {
                        let mut acc = ZERO;
                        for a in 0..mp {
                            acc += blk.y_mat[(c, a)] * v[blk.compact[a]];
                        }
                        out[blk.offset + c] = acc;
                    }
                }
                out
            }
        }
    }

    /// Map projected coordinates `z` to a dense `(l, phys, r)` tensor `x = X z`.
    fn expand_to_dense(&self, z: &[C64], out: &mut [C64]) {
        match self {
            BondMetricProjector::Dense {
                l, r, phys, x_mat, ..
            } => {
                let rk = x_mat.ncols();
                let z_mat = Mat::<C64>::from_fn(rk, *phys, |c, p| z[p * rk + c]);
                let x_mp = matmul(x_mat.as_ref(), z_mat.as_ref()); // (l*r) × phys
                for i in 0..*l {
                    for p in 0..*phys {
                        for j in 0..*r {
                            out[(i * phys + p) * r + j] = x_mp[(i * r + j, p)];
                        }
                    }
                }
            }
            BondMetricProjector::Symmetric {
                r, phys, blocks, ..
            } => {
                out.fill(ZERO);
                for (p, blk) in blocks.iter().enumerate() {
                    let rk = blk.x_mat.ncols();
                    if rk == 0 {
                        continue;
                    }
                    let mp = blk.compact.len();
                    let zp = &z[blk.offset..][..rk];
                    for a in 0..mp {
                        let mut acc = ZERO;
                        for c in 0..rk {
                            acc += blk.x_mat[(a, c)] * zp[c];
                        }
                        out[(blk.l_idx[a] * phys + p) * r + blk.r_idx[a]] = acc;
                    }
                }
            }
        }
    }

    /// Map projected coordinates `z` back to solver (dense or compact) vector `x = X z`.
    fn expand_to_solver(&self, z: &[C64], solver_dim: usize) -> Vec<C64> {
        match self {
            BondMetricProjector::Dense { .. } => {
                let mut out = vec![ZERO; solver_dim];
                self.expand_to_dense(z, &mut out);
                out
            }
            BondMetricProjector::Symmetric { blocks, .. } => {
                let mut out = vec![ZERO; solver_dim];
                for blk in blocks {
                    let rk = blk.x_mat.ncols();
                    if rk == 0 {
                        continue;
                    }
                    let mp = blk.compact.len();
                    let zp = &z[blk.offset..][..rk];
                    for a in 0..mp {
                        let mut acc = ZERO;
                        for c in 0..rk {
                            acc += blk.x_mat[(a, c)] * zp[c];
                        }
                        out[blk.compact[a]] = acc;
                    }
                }
                out
            }
        }
    }

    /// Project a dense `(l, phys, r)` result `hx` by `X†`: `z_out = X† hx`.
    fn contract_from_dense(&self, hx: &[C64], out: &mut [C64]) {
        match self {
            BondMetricProjector::Dense {
                l, r, phys, x_mat, ..
            } => {
                let m = l * r;
                let rk = x_mat.ncols();
                let mut h_mp = Mat::<C64>::zeros(m, *phys);
                for i in 0..*l {
                    for p in 0..*phys {
                        for j in 0..*r {
                            h_mp[(i * r + j, p)] = hx[(i * phys + p) * r + j];
                        }
                    }
                }
                let z_mat = matmul(x_mat.adjoint(), h_mp.as_ref()); // rk × phys
                for p in 0..*phys {
                    for c in 0..rk {
                        out[p * rk + c] = z_mat[(c, p)];
                    }
                }
            }
            BondMetricProjector::Symmetric {
                r, phys, blocks, ..
            } => {
                out.fill(ZERO);
                for (p, blk) in blocks.iter().enumerate() {
                    let rk = blk.x_mat.ncols();
                    if rk == 0 {
                        continue;
                    }
                    let mp = blk.compact.len();
                    let out_p = &mut out[blk.offset..][..rk];
                    for a in 0..mp {
                        let hv = hx[(blk.l_idx[a] * phys + p) * r + blk.r_idx[a]];
                        if hv != ZERO {
                            for c in 0..rk {
                                out_p[c] += blk.x_mat[(a, c)].conj() * hv;
                            }
                        }
                    }
                }
            }
        }
    }

    pub(super) fn solve_lowest(
        &self,
        prob: &LocalProblem,
        v0: &[C64],
        options: &EigenOptions,
    ) -> Result<(Ritz<C64>, f64), Error> {
        let pdim = self.proj_dim();
        let dense_len = prob.l_eff * prob.phys * prob.r_eff;
        let op = ProjectedHamOp {
            proj: self,
            ham: &prob.ham_op,
            dense_len,
        };
        let z0_raw = self.project_in(v0);
        let z_norm = norm(&z0_raw);
        let z0: Vec<C64> = if z_norm > 0.0 {
            z0_raw.iter().map(|&a| a / z_norm).collect()
        } else {
            let mut u = vec![ZERO; pdim];
            u[0] = ONE;
            u
        };
        // For very small projected spaces (≤ 12), direct EVD is exact to 1e-15
        // and takes ≤ 12 matvecs. Above that, 1-pass full-reorthogonalization
        // Lanczos from `z0` (storing only ≤ 48 tiny projected vectors!) avoids
        // the 2-pass replay and ghost-copy slowdown of un-reorthogonalised
        // Lanczos, converging in ~5–18 matvecs!
        let (e0, z_sol, converged, init_e) = if pdim <= 12 {
            let h_mat = build_projected_dense_ham(&op, pdim);
            let init_e = if z_norm > 1e-7 {
                let mut acc = 0.0f64;
                for i in 0..pdim {
                    let mut row_acc = ZERO;
                    for j in 0..pdim {
                        row_acc += h_mat[(i, j)] * z0[j];
                    }
                    acc += (z0[i].conj() * row_acc).re;
                }
                acc
            } else {
                f64::INFINITY
            };
            let (vals, u) = hermitian_evd(h_mat.as_ref());
            let vec: Vec<C64> = (0..pdim).map(|i| u[(i, 0)]).collect();
            (vals[0], vec, true, init_e)
        } else {
            let res = lanczos_lowest_stored(
                &op,
                &z0,
                pdim.min(options.max_iterations).clamp(1, 64),
                options.tolerance,
            );
            let init_e = if z_norm > 1e-7 {
                res.initial_energy
            } else {
                f64::INFINITY
            };
            (res.energy, res.vector, res.converged, init_e)
        };
        // Preserve `v0`'s null-space component in `ker(Ñ)` ONLY when `v0` has
        // negligible weight in dropped positive modes of `N_bond` (otherwise
        // adding `alpha * v0` back would contaminate the solution with dropped
        // modes when `reg` was raised!).
        let vector = if z_norm > 1e-12 {
            let overlap = dot(&z0, &z_sol);
            let alpha = overlap / z_norm;
            let delta_z: Vec<C64> = z_sol
                .iter()
                .zip(&z0)
                .map(|(&s, &u)| s - overlap * u)
                .collect();
            let mut lifted = self.expand_to_solver(&delta_z, v0.len());
            for (dst, &v) in lifted.iter_mut().zip(v0) {
                *dst += alpha * v;
            }
            let mut nl = vec![ZERO; lifted.len()];
            prob.norm_linear_op().apply(&lifted, &mut nl);
            let nl_quad = dot(&lifted, &nl).re;
            if (nl_quad - 1.0).abs() <= 1e-6 {
                lifted
            } else {
                self.expand_to_solver(&z_sol, v0.len())
            }
        } else {
            self.expand_to_solver(&z_sol, v0.len())
        };
        Ok((
            Ritz {
                value: e0,
                vector,
                converged,
            },
            init_e,
        ))
    }

    pub(super) fn evolve(&self, prob: &LocalProblem, x: &mut [C64], dt: f64) -> Result<(), Error> {
        let pdim = self.proj_dim();
        let dense_len = prob.l_eff * prob.phys * prob.r_eff;
        let op = ProjectedHamOp {
            proj: self,
            ham: &prob.ham_op,
            dense_len,
        };
        let z0 = self.project_in(x);
        let mut z = z0.clone();
        if pdim <= 12 {
            let h_mat = build_projected_dense_ham(&op, pdim);
            let (vals, u) = hermitian_evd(h_mat.as_ref());
            let mut eig = vec![ZERO; pdim];
            for j in 0..pdim {
                let mut acc = ZERO;
                for i in 0..pdim {
                    acc += u[(i, j)].conj() * z[i];
                }
                eig[j] = acc * C64::cis(-vals[j] * dt);
            }
            for i in 0..pdim {
                let mut acc = ZERO;
                for j in 0..pdim {
                    acc += u[(i, j)] * eig[j];
                }
                z[i] = acc;
            }
        } else if krylov_expm_stored(&op, &mut z, dt, pdim.min(32), 1e-12).is_err() {
            z.copy_from_slice(&z0);
            krylov_expm_stored(&op, &mut z, dt, pdim.min(64), 1e-8)?;
        }
        // Incremental lift `x += X (z(dt) - z(0))`: preserves `ker(Ñ)` gauge
        // component so `x` changes smoothly by `O(dt)` with zero rank jump!
        let delta_z: Vec<C64> = z.iter().zip(&z0).map(|(&a, &b)| a - b).collect();
        let dx = self.expand_to_solver(&delta_z, x.len());
        for (dst, &d) in x.iter_mut().zip(&dx) {
            *dst += d;
        }
        Ok(())
    }
}

/// Explicitly build the small Hermitian projected Hamiltonian matrix `X† H̃ X`.
fn build_projected_dense_ham(op: &ProjectedHamOp<'_>, pdim: usize) -> Mat<C64> {
    let mut h_mat = Mat::<C64>::zeros(pdim, pdim);
    let mut e = vec![ZERO; pdim];
    let mut col = vec![ZERO; pdim];
    for j in 0..pdim {
        e[j] = ONE;
        op.apply(&e, &mut col);
        for i in 0..pdim {
            h_mat[(i, j)] = col[i];
        }
        e[j] = ZERO;
    }
    for i in 0..pdim {
        h_mat[(i, i)] = C64::new(h_mat[(i, i)].re, 0.0);
        for j in 0..i {
            let hij = (h_mat[(i, j)] + h_mat[(j, i)].conj()) * 0.5;
            h_mat[(i, j)] = hij;
            h_mat[(j, i)] = hij.conj();
        }
    }
    h_mat
}

struct ProjectedHamOp<'a> {
    proj: &'a BondMetricProjector,
    ham: &'a LocalHamOp,
    dense_len: usize,
}

impl LinearOperator<C64> for ProjectedHamOp<'_> {
    fn apply(&self, z: &[C64], out: &mut [C64]) {
        let len = self.dense_len;
        with_packed_scratch(|sc| {
            ensure_len(&mut sc.dense_in, len);
            ensure_len(&mut sc.dense_out, len);
            let PackedScratch {
                dense_in,
                dense_out,
            } = sc;
            self.proj.expand_to_dense(z, &mut dense_in[..len]);
            self.ham.apply(&dense_in[..len], &mut dense_out[..len]);
            self.proj.contract_from_dense(&dense_out[..len], out);
        });
    }
}
