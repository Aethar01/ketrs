//! Dense Pippan–White–Evertz transfer-matrix compression and randomized SVD.

use super::batch::{
    batch_mpo_transfer_left, batch_mpo_transfer_left_adjoint, batch_transfer_left_into,
    batch_transfer_right_into,
};
use super::compress_sym::{compress_mpo_transfer_symmetric, compress_string_transfer_symmetric};
use super::{CompressedTransfer, TransferCompression};
use crate::mps::linalg::{matmul, thin_qr, thin_svd};
use crate::mps::mpo::{Local, Mpo};
use crate::mps::periodic::symmetric::PeriodicSymmetry;
use crate::mps::{ONE, Tensor, ZERO};
use crate::util::splitmix64;
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;

/// Up to this squared bond dimension (`χ ≤ 8` on general rings), building the
/// opposite-half transfer matrix explicitly in one batched pass (`min_dim`
/// vectors) is both faster than multi-pass randomized SVD and exact to machine
/// precision. Above it, progressive Halko–Martinsson–Tropp randomized SVD runs
/// in pure `O(p L χ³)` unless exact mode (`transfer_rank == Some(0)`) is requested.
pub(super) const EXACT_TRANSFER_DIM: usize = 64;

/// On small rings (`n <= SHORT_RING_QUBITS`, e.g. `n <= 12`), the complement
/// transfer matrix has not yet decayed exponentially and `N_bond` can be
/// heavily rank-deficient (`χ² > 2^{L_opp}`), so exact SVD is kept up to
/// `SHORT_EXACT_TRANSFER_DIM` (`χ ≤ 16`) at negligible cost.
pub(super) const SHORT_RING_QUBITS: usize = 12;
pub(super) const SHORT_EXACT_TRANSFER_DIM: usize = 256;

/// Default maximum rank `p` for adaptive PWE compression when `transfer_rank`
/// is `None` and `min_dim > EXACT_TRANSFER_DIM`.
pub(super) const DEFAULT_MAX_PWE_RANK: usize = 24;

/// Progressive target ranks for adaptive randomized SVD: starts small (`p = 4`)
/// so gapped systems stop immediately once `σ_p / σ_1 ≤ transfer_cutoff`,
/// while multi-flux gauge rings can still extend past 24 if `σ_24 / σ_1 > 1e-3`.
const ADAPTIVE_RANK_STAGES: [usize; 6] = [4, 8, 16, DEFAULT_MAX_PWE_RANK, ADAPTIVE_HIGH_RANK, 48];

/// Maximum adaptive rank when singular values on a short critical complement
/// have not yet decayed below `1e-6`.
pub(super) const ADAPTIVE_HIGH_RANK: usize = 32;

/// Oversampling count for randomized SVD.
pub(super) const RSVD_OVERSAMPLE: usize = 8;

/// Compress the transfer matrix of a single operator string `ops` (one `Local`
/// per site of `opp`) across the complement sites `opp = [u_0, ..., u_{L-1}]`
/// (with `u_0 = w_L` and `u_{L-1} = w_0 - 1 mod n`).
///
/// The matrix `M` has rows `(γ', γ)` (dim `d_r²` at cut `u_0`) and columns
/// `(α', α)` (dim `d_l²` at cut `w_0`).
/// Applying `M` to a batch of column vectors `v` (`d_l²`) runs right-to-left
/// from `u_{L-1}` down to `u_0` using `batch_transfer_left`!
pub(in crate::mps::periodic) fn compress_string_transfer(
    tensors: &[Tensor],
    opp_sites: &[usize],
    seam_site: usize,
    ops: &[Local],
    scale: C64,
    comp: TransferCompression,
    sym: Option<&PeriodicSymmetry>,
) -> CompressedTransfer {
    debug_assert_eq!(opp_sites.len(), ops.len());
    if opp_sites.is_empty() {
        let d = tensors[seam_site].left;
        let mut ct = CompressedTransfer::identity(d);
        if scale != ONE {
            for m in &mut ct.left {
                *m *= faer::Scale(scale);
            }
        }
        return ct;
    }
    if let Some(sym) = sym {
        return compress_string_transfer_symmetric(tensors, opp_sites, ops, scale, comp, sym);
    }

    let d_r = tensors[opp_sites[0]].left;
    let d_l = tensors[*opp_sites.last().unwrap()].right;

    let apply = |v: &[C64], batch: usize| -> Vec<C64> {
        let mut cur = v.to_vec();
        let mut next = Vec::new();
        for (&site, &op) in opp_sites.iter().zip(ops).rev() {
            batch_transfer_left_into(&cur, batch, &tensors[site], &tensors[site], op, &mut next);
            std::mem::swap(&mut cur, &mut next);
        }
        if scale != ONE {
            cur.iter_mut().for_each(|z| *z *= scale);
        }
        cur
    };
    let apply_adj = |y: &[C64], batch: usize| -> Vec<C64> {
        let mut cur: Vec<C64> = y.iter().map(|z| (z * scale.conj()).conj()).collect();
        let mut next = Vec::new();
        for (&site, &op) in opp_sites.iter().zip(ops) {
            batch_transfer_right_into(&cur, batch, &tensors[site], &tensors[site], op, &mut next);
            std::mem::swap(&mut cur, &mut next);
        }
        cur.iter_mut().for_each(|z| *z = z.conj());
        cur
    };

    let short_opp = tensors.len() <= SHORT_RING_QUBITS;
    compress_linear_map(d_r, d_l, apply, apply_adj, comp, short_opp)
}

/// Compress the transfer matrix of an open-boundary MPO `mpo` defined on the
/// complement sites `opp_sites` (length `mpo.sites.len()`).
pub(in crate::mps::periodic) fn compress_mpo_transfer(
    tensors: &[Tensor],
    opp_sites: &[usize],
    mpo: &Mpo,
    comp: TransferCompression,
    sym: Option<&PeriodicSymmetry>,
) -> CompressedTransfer {
    debug_assert_eq!(opp_sites.len(), mpo.sites.len());
    if opp_sites.is_empty() {
        return CompressedTransfer {
            left: Vec::new(),
            right: Vec::new(),
            trunc_err: 0.0,
        };
    }
    if let Some(sym) = sym {
        return compress_mpo_transfer_symmetric(tensors, opp_sites, mpo, comp, sym);
    }

    let d_r = tensors[opp_sites[0]].left;
    let d_l = tensors[*opp_sites.last().unwrap()].right;

    let apply = |v: &[C64], batch: usize| -> Vec<C64> {
        let mut cur = vec![v.to_vec()]; // right boundary of MPO has 1 channel (DONE)
        for (&site, w_site) in opp_sites.iter().zip(&mpo.sites).rev() {
            cur = batch_mpo_transfer_left(&cur, batch, &tensors[site], w_site);
        }
        debug_assert_eq!(cur.len(), 1);
        cur.pop().unwrap()
    };
    let apply_adj = |y: &[C64], batch: usize| -> Vec<C64> {
        let mut cur = vec![y.to_vec()]; // left boundary of MPO has 1 channel (START)
        for (&site, w_site) in opp_sites.iter().zip(&mpo.sites) {
            cur = batch_mpo_transfer_left_adjoint(&cur, batch, &tensors[site], w_site);
        }
        debug_assert_eq!(cur.len(), 1);
        cur.pop().unwrap()
    };

    let short_opp = tensors.len() <= SHORT_RING_QUBITS;
    compress_linear_map(d_r, d_l, apply, apply_adj, comp, short_opp)
}

/// Core exact / progressive randomized SVD compressor for a matrix `M` of shape
/// `d_r² × d_l²`, returning `Σ_μ R_μ ⊗ L_μ` where
/// `M[row, col] = Σ_μ R_μ[row] * L_μ[col]`.
fn compress_linear_map(
    d_r: usize,
    d_l: usize,
    apply: impl Fn(&[C64], usize) -> Vec<C64>,
    apply_adj: impl Fn(&[C64], usize) -> Vec<C64>,
    comp: TransferCompression,
    short_opp: bool,
) -> CompressedTransfer {
    let m_rows = d_r * d_r;
    let n_cols = d_l * d_l;
    let min_dim = m_rows.min(n_cols);
    if min_dim == 0 {
        return CompressedTransfer {
            left: Vec::new(),
            right: Vec::new(),
            trunc_err: 0.0,
        };
    }

    let exact_dim = if short_opp {
        SHORT_EXACT_TRANSFER_DIM
    } else {
        EXACT_TRANSFER_DIM
    };
    let exact_mode = match comp.max_rank {
        Some(0) => true,
        Some(r) => {
            let oversample = r.clamp(4, RSVD_OVERSAMPLE);
            min_dim <= exact_dim || 4 * (r + oversample) >= min_dim
        }
        None => min_dim <= exact_dim,
    };
    let (u, s, v) = if exact_mode {
        if n_cols <= m_rows {
            // Apply to all n_cols standard basis vectors.
            let mut eye = vec![ZERO; n_cols * n_cols];
            for j in 0..n_cols {
                eye[j * n_cols + j] = ONE;
            }
            let cols = apply(&eye, n_cols);
            // cols[j * m_rows + i] = M[i, j].
            let mat = Mat::<C64>::from_fn(m_rows, n_cols, |i, j| cols[j * m_rows + i]);
            thin_svd(mat.as_ref())
        } else {
            // Apply adjoint to all m_rows standard basis vectors: M† has cols M†[:, i].
            let mut eye = vec![ZERO; m_rows * m_rows];
            for i in 0..m_rows {
                eye[i * m_rows + i] = ONE;
            }
            let rows_conj = apply_adj(&eye, m_rows);
            // rows_conj[i * n_cols + j] = (M†)[j, i] = conj(M[i, j]).
            let mat = Mat::<C64>::from_fn(m_rows, n_cols, |i, j| rows_conj[i * n_cols + j].conj());
            thin_svd(mat.as_ref())
        }
    } else if let Some(r) = comp.max_rank {
        let target = r.min(min_dim);
        let oversample = r.clamp(4, RSVD_OVERSAMPLE);
        let probe = (target + oversample).min(min_dim);
        randomized_svd(m_rows, n_cols, probe, &apply, &apply_adj)
    } else {
        // Progressive O(p L χ³) adaptive randomized SVD: grows 4 → 8 → 16 → 24
        // incrementally, stopping as soon as σ_p / σ_1 ≤ transfer_cutoff!
        randomized_svd_adaptive(m_rows, n_cols, &apply, &apply_adj, comp.cutoff, short_opp)
    };

    if s.is_empty() || s[0] == 0.0 {
        return CompressedTransfer {
            left: Vec::new(),
            right: Vec::new(),
            trunc_err: 0.0,
        };
    }

    let thresh = comp.cutoff * s[0];
    let keep = match comp.max_rank {
        Some(0) => s.iter().take_while(|&&sv| sv > thresh).count().max(1),
        Some(r) => s
            .iter()
            .take(r.min(s.len()))
            .take_while(|&&sv| sv > thresh)
            .count()
            .max(1),
        None => {
            let cap = if short_opp {
                ADAPTIVE_HIGH_RANK
            } else {
                DEFAULT_MAX_PWE_RANK
            };
            let mut k = s
                .iter()
                .take(cap.min(s.len()))
                .take_while(|&&sv| sv > thresh)
                .count()
                .max(1);
            if exact_mode && short_opp {
                let safe_floor = (1e-10 * s[0]).max(thresh);
                while k < s.len() && s[k] > safe_floor {
                    k += 1;
                }
            } else {
                // On multi-flux-sector gauge rings where transfer eigenvalues
                // haven't decayed by rank 24, keep modes above `1e-3 * s[0]`
                // (up to 48) so the periodic norm metric `Ñ` stays accurate.
                let flux_floor = (1e-3 * s[0]).max(thresh);
                while k < s.len().min(48) && s[k] > flux_floor {
                    k += 1;
                }
            }
            k
        }
    };
    let trunc_err = if keep < s.len() {
        s[keep] / s[0]
    } else if !exact_mode && s.len() < min_dim {
        *s.last().unwrap() / s[0]
    } else {
        0.0
    };

    // M[row, col] = Σ_μ u[row, μ] * s[μ] * conj(v[col, μ])
    // Put sqrt(s[μ]) on each side: R_μ[row] = sqrt(s[μ]) u[row, μ], L_μ[col] = sqrt(s[μ]) conj(v[col, μ]).
    let mut left = Vec::with_capacity(keep);
    let mut right = Vec::with_capacity(keep);
    for mu in 0..keep {
        let rt = s[mu].sqrt();
        let r_mat = Mat::<C64>::from_fn(d_r, d_r, |a, b| u[(a * d_r + b, mu)] * rt);
        let l_mat = Mat::<C64>::from_fn(d_l, d_l, |a, b| v[(a * d_l + b, mu)].conj() * rt);
        right.push(r_mat);
        left.push(l_mat);
    }
    CompressedTransfer {
        left,
        right,
        trunc_err,
    }
}

/// Progressive Halko–Martinsson–Tropp adaptive randomized SVD: starts at a
/// small probe (`target = 4`) and incrementally extends the orthonormal range
/// basis `Q` and projected matrix `B = Q† M` through `4 → 8 → 16 → 24`
/// (up to `ADAPTIVE_HIGH_RANK` on short complements), stopping as soon as
/// `σ_target / σ_0 ≤ cutoff` without recomputing earlier matvecs.
pub(super) fn randomized_svd_adaptive(
    m_rows: usize,
    n_cols: usize,
    apply: &impl Fn(&[C64], usize) -> Vec<C64>,
    apply_adj: &impl Fn(&[C64], usize) -> Vec<C64>,
    cutoff: f64,
    short_opp: bool,
) -> (Mat<C64>, Vec<f64>, Mat<C64>) {
    let min_dim = m_rows.min(n_cols);
    let stop_tol = cutoff.max(1e-12);
    let mut seed: u64 = 0x517C_C1B7_2722_0A95 ^ (m_rows as u64).wrapping_mul(31) ^ (n_cols as u64);
    let mut next_f64 = || {
        let z = splitmix64(seed);
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };

    let stages: &[usize] = if short_opp {
        &[4, 8, 16, DEFAULT_MAX_PWE_RANK, ADAPTIVE_HIGH_RANK]
    } else {
        &ADAPTIVE_RANK_STAGES
    };

    let mut qb_acc: Option<(Mat<C64>, Mat<C64>)> = None;
    let mut last_svd: Option<(Mat<C64>, Vec<f64>, Mat<C64>)> = None;

    for (stage_idx, &raw_target) in stages.iter().enumerate() {
        // Past DEFAULT_MAX_PWE_RANK on general rings, only grow further if the
        // transfer spectrum still has large O(10^-3) multi-flux modes.
        if !short_opp && raw_target > DEFAULT_MAX_PWE_RANK {
            let need_more = last_svd.as_ref().is_some_and(|(_, s, _)| {
                let prev = stages[stage_idx - 1];
                let floor = if raw_target >= 48 { 5e-3 } else { 1e-3 };
                s.len() >= prev && s[0] > 0.0 && s[prev - 1] > floor * s[0]
            });
            if !need_more {
                break;
            }
        }
        let target = raw_target.min(min_dim);
        let oversample = if target <= 4 {
            4
        } else {
            RSVD_OVERSAMPLE.min(target)
        };
        let desired_probe = (target + oversample).min(min_dim);
        let cur_k = qb_acc.as_ref().map_or(0, |(q, _)| q.ncols());
        let delta = desired_probe.saturating_sub(cur_k);

        if delta > 0 {
            let mut omega = vec![ZERO; delta * n_cols];
            for x in &mut omega {
                *x = C64::new(next_f64(), next_f64());
            }
            // Include the identity matrix as the first probe vector in stage 0
            // when square, guaranteeing the dominant fixed point is in span!
            if stage_idx == 0 {
                let d_l = (n_cols as f64).sqrt().round() as usize;
                if d_l * d_l == n_cols {
                    for x in &mut omega[..n_cols] {
                        *x = ZERO;
                    }
                    let inv = 1.0 / (d_l as f64).sqrt();
                    for a in 0..d_l {
                        omega[a * d_l + a] = C64::new(inv, 0.0);
                    }
                }
            }

            // Deflate `q_prev` out of a matrix `m_rows × cols` in two-pass MGS
            // so the power iteration targets the *deflated* operator
            // `M_defl = (I - Q_prev Q_prev†) M` and amplifies `σ_{k+1}, ...`
            // instead of re-collapsing onto the dominant modes `Q_prev`.
            let deflate_left = |mat: &mut Mat<C64>, q_prev: Option<MatRef<'_, C64>>| {
                if let Some(qp) = q_prev {
                    for _ in 0..2 {
                        let proj = matmul(qp.adjoint(), mat.as_ref());
                        *mat -= matmul(qp, proj.as_ref());
                    }
                }
            };

            // 1 deflated power iteration on the new block of `delta` vectors.
            let y0_raw = apply(&omega, delta);
            let mut y0_mat = Mat::<C64>::from_fn(m_rows, delta, |r, c| y0_raw[c * m_rows + r]);
            deflate_left(&mut y0_mat, qb_acc.as_ref().map(|(q, _)| q.as_ref()));
            let s0_ref = last_svd
                .as_ref()
                .and_then(|(_, s, _)| s.first().copied())
                .unwrap_or(0.0);
            let (u0, s0_vec, _) = thin_svd(y0_mat.as_ref());
            let s0_max = s0_vec.first().copied().unwrap_or(0.0);
            let keep0 = if s0_max > 1e-14 * s0_ref && s0_max > 0.0 {
                let floor = (1e-12 * s0_max).max(1e-14 * s0_ref);
                s0_vec.iter().take_while(|&&sv| sv > floor).count()
            } else {
                0
            };

            let (u_new, keep_new) = if keep0 == 0 {
                (Mat::zeros(m_rows, 0), 0)
            } else {
                let q0 = u0.as_ref().subcols(0, keep0).to_owned();
                let q0_batch = cols_to_batch(q0.as_ref());
                let z = apply_adj(&q0_batch, keep0);
                let qz = orthonormal_cols(&z, n_cols, keep0);
                let qz_batch = cols_to_batch(qz.as_ref());
                let y1 = apply(&qz_batch, qz.ncols());
                let mut q_new = Mat::<C64>::from_fn(m_rows, qz.ncols(), |r, c| y1[c * m_rows + r]);
                deflate_left(&mut q_new, qb_acc.as_ref().map(|(q, _)| q.as_ref()));

                // Orthonormalise `q_new`, dropping numerically exhausted directions.
                let (u_new, s_new, _) = thin_svd(q_new.as_ref());
                let s_max = s_new.first().copied().unwrap_or(0.0);
                let ref_scale = if s0_ref > 0.0 { s0_ref } else { s_max };
                let keep_new = if s_max > 1e-14 * ref_scale && s_max > 0.0 {
                    let floor = (1e-12 * s_max).max(1e-14 * ref_scale);
                    s_new.iter().take_while(|&&sv| sv > floor).count()
                } else {
                    0
                };
                (u_new, keep_new)
            };

            if keep_new > 0 {
                let q_ext = u_new.as_ref().subcols(0, keep_new).to_owned();
                let q_ext_batch = cols_to_batch(q_ext.as_ref());
                let bh_ext = apply_adj(&q_ext_batch, keep_new);
                let b_ext =
                    Mat::<C64>::from_fn(keep_new, n_cols, |i, j| bh_ext[i * n_cols + j].conj());

                qb_acc = Some(match qb_acc.take() {
                    None => (q_ext, b_ext),
                    Some((q_prev, b_prev)) => {
                        let k0 = q_prev.ncols();
                        let k_tot = k0 + keep_new;
                        let mut q_cat = Mat::<C64>::zeros(m_rows, k_tot);
                        q_cat.as_mut().subcols_mut(0, k0).copy_from(q_prev.as_ref());
                        q_cat
                            .as_mut()
                            .subcols_mut(k0, keep_new)
                            .copy_from(q_ext.as_ref());
                        let mut b_cat = Mat::<C64>::zeros(k_tot, n_cols);
                        b_cat.as_mut().subrows_mut(0, k0).copy_from(b_prev.as_ref());
                        b_cat
                            .as_mut()
                            .subrows_mut(k0, keep_new)
                            .copy_from(b_ext.as_ref());
                        (q_cat, b_cat)
                    }
                });
            }
        }

        let Some((ref q_mat, ref b_mat)) = qb_acc else {
            return (Mat::zeros(m_rows, 0), Vec::new(), Mat::zeros(n_cols, 0));
        };
        let (ub, s, v) = thin_svd(b_mat.as_ref());
        let decayed = s.is_empty()
            || s[0] == 0.0
            || (s.len() >= target && s[target - 1] <= stop_tol * s[0])
            || b_mat.nrows() >= min_dim;
        let exhausted = delta > 0 && q_mat.ncols() == cur_k;
        last_svd = Some((ub, s, v));
        if decayed || exhausted || target >= min_dim {
            break;
        }
    }

    let (ub, s, v) = last_svd.unwrap();
    let (q, _) = qb_acc.unwrap();
    let u = matmul(q.as_ref(), ub.as_ref());
    (u, s, v)
}

/// Matrix-free Halko–Martinsson–Tropp randomized SVD with 2 subspace power
/// iterations, costing `O(probe * matvec_cost)`.
pub(super) fn randomized_svd(
    m_rows: usize,
    n_cols: usize,
    probe: usize,
    apply: &impl Fn(&[C64], usize) -> Vec<C64>,
    apply_adj: &impl Fn(&[C64], usize) -> Vec<C64>,
) -> (Mat<C64>, Vec<f64>, Mat<C64>) {
    // Deterministic pseudo-random test matrix Ω of shape probe × n_cols (batch of probe vectors).
    let mut seed: u64 = 0x517C_C1B7_2722_0A95 ^ (m_rows as u64).wrapping_mul(31) ^ (n_cols as u64);
    let mut next_f64 = || {
        let z = splitmix64(seed);
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut omega = vec![ZERO; probe * n_cols];
    for x in &mut omega {
        *x = C64::new(next_f64(), next_f64());
    }
    // Include the identity matrix as the first probe vector when square,
    // guaranteeing the dominant fixed point is always in the span!
    let d_l = (n_cols as f64).sqrt().round() as usize;
    if d_l * d_l == n_cols && probe > 0 {
        for x in &mut omega[..n_cols] {
            *x = ZERO;
        }
        let inv = 1.0 / (d_l as f64).sqrt();
        for a in 0..d_l {
            omega[a * d_l + a] = C64::new(inv, 0.0);
        }
    }

    // Y = M Ω (probe vectors of length m_rows).
    let mut y = apply(&omega, probe);
    let mut q = orthonormal_cols(&y, m_rows, probe);

    // 1 power iteration (4 batched passes total): Z = M† Q, orth(Z), Y = M Z, orth(Y).
    {
        let q_batch = cols_to_batch(q.as_ref());
        let z = apply_adj(&q_batch, q.ncols());
        let qz = orthonormal_cols(&z, n_cols, q.ncols());
        let qz_batch = cols_to_batch(qz.as_ref());
        y = apply(&qz_batch, qz.ncols());
        q = orthonormal_cols(&y, m_rows, qz.ncols());
    }

    // B = Q† M  <=>  B† = M† Q (shape n_cols × k).
    let k = q.ncols();
    let q_batch = cols_to_batch(q.as_ref());
    let bh_batch = apply_adj(&q_batch, k);
    // B[i, j] = conj((M† Q)[j, i]) = conj(bh_batch[i * n_cols + j]).
    let b = Mat::<C64>::from_fn(k, n_cols, |i, j| bh_batch[i * n_cols + j].conj());
    let (ub, s, v) = thin_svd(b.as_ref());
    let u = matmul(q.as_ref(), ub.as_ref());
    (u, s, v)
}

fn orthonormal_cols(batch_vecs: &[C64], rows: usize, ncols: usize) -> Mat<C64> {
    let m = Mat::<C64>::from_fn(rows, ncols, |r, c| batch_vecs[c * rows + r]);
    thin_qr(m.as_ref()).0
}

fn cols_to_batch(q: MatRef<'_, C64>) -> Vec<C64> {
    let (rows, cols) = (q.nrows(), q.ncols());
    let mut out = vec![ZERO; cols * rows];
    for c in 0..cols {
        for r in 0..rows {
            out[c * rows + r] = q[(r, c)];
        }
    }
    out
}
