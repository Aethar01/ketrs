//! Exact periodic ring inner products and block-sparse symmetric ring norms.

use super::batch::batch_transfer_right_into;
use crate::mps::charges::{Label, Sectors};
use crate::mps::linalg::matmul;
use crate::mps::mpo::Local;
use crate::mps::periodic::symmetric::{PeriodicSiteBlocks, PeriodicSymmetry};
use crate::mps::{ONE, Tensor, ZERO};
use faer::MatRef;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::BTreeSet;

/// Exact periodic inner product `⟨bra|ket⟩ = Tr(T[0] T[1] ... T[n-1])`.
/// Starts at the bond with smallest `D_bra * D_ket`, costing `O(n χ_min² χ³)`.
pub(in crate::mps::periodic) fn exact_ring_inner(bra: &[Tensor], ket: &[Tensor]) -> C64 {
    let n = bra.len();
    debug_assert_eq!(n, ket.len());
    let start = (0..n)
        .min_by_key(|&i| bra[i].left * ket[i].left)
        .unwrap_or(0);
    let (d_bra, d_ket) = (bra[start].left, ket[start].left);
    let batch = d_bra * d_ket;
    // Basis of all (a, b) matrices E_{ab}.
    let mut state = vec![ZERO; batch * batch];
    for i in 0..batch {
        state[i * batch + i] = ONE;
    }
    let mut next = Vec::new();
    for step in 0..n {
        let q = (start + step) % n;
        batch_transfer_right_into(&state, batch, &bra[q], &ket[q], Local::I, &mut next);
        std::mem::swap(&mut state, &mut next);
    }
    let mut trace = ZERO;
    for i in 0..batch {
        trace += state[i * batch + i];
    }
    trace
}

/// Exact block-sparse squared norm `⟨ψ|ψ⟩` for a symmetric [`PeriodicMps`].
/// Decomposes the ring trace by conserved charge difference `Δq = s - s'`,
/// pruning any `Δq` not present on all `n` bonds.
pub(in crate::mps::periodic) fn exact_ring_norm_symmetric(
    tensors: &[Tensor],
    sym: &PeriodicSymmetry,
) -> f64 {
    let n = tensors.len();
    // Collect Δq present on bond 0, then intersect with every other bond.
    let deltas_on = |bond: &Sectors| -> BTreeSet<Label> {
        let mut set = BTreeSet::new();
        for sp in 0..bond.len() {
            for s in 0..bond.len() {
                set.insert(sym.charges.sub(bond.label(s), bond.label(sp)));
            }
        }
        set
    };
    let mut common = deltas_on(&sym.bonds[0]);
    for bond in &sym.bonds[1..n] {
        let here = deltas_on(bond);
        common.retain(|d| here.contains(d));
        if common.is_empty() {
            return 0.0;
        }
    }

    let total: C64 = common
        .into_iter()
        .collect::<Vec<_>>()
        .par_iter()
        .map(|delta| trace_delta_block(tensors, sym, delta))
        .sum();
    total.re
}

/// Trace of `T[0](I) ... T[n-1](I)` restricted to the charge-difference sector
/// `Δq = s - s'`.
fn trace_delta_block(tensors: &[Tensor], sym: &PeriodicSymmetry, delta: &Label) -> C64 {
    let n = tensors.len();
    // Sector pairs `(sp, s)` with `s - sp == delta` on each bond.
    let pairs_on = |bond: &Sectors| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for s in 0..bond.len() {
            let bra_l = sym.charges.sub(bond.label(s), delta);
            if let Some(sp) = bond.find(&bra_l) {
                out.push((sp, s));
            }
        }
        out
    };
    let bond_pairs: Vec<Vec<(usize, usize)>> = (0..n).map(|i| pairs_on(&sym.bonds[i])).collect();
    let bond_dims: Vec<usize> = (0..n)
        .map(|i| {
            bond_pairs[i]
                .iter()
                .map(|&(sp, s)| sym.bonds[i].size(sp) * sym.bonds[i].size(s))
                .sum()
        })
        .collect();
    let start = (0..n).min_by_key(|&i| bond_dims[i]).unwrap_or(0);
    let r = bond_dims[start];
    if r == 0 {
        return ZERO;
    }

    // Current batch of `r` ShiftedMatrix-like blocks, indexed by pair index `p_idx`
    // in `bond_pairs[cur]`: `mats[p_idx]` has shape `(r * d_sp) × d_s` row-major.
    let mut cur = start;
    let mut mats: Vec<Vec<C64>> = {
        let mut out = Vec::with_capacity(bond_pairs[start].len());
        let mut basis_idx = 0;
        for &(sp, s) in &bond_pairs[start] {
            let (dp, ds) = (sym.bonds[start].size(sp), sym.bonds[start].size(s));
            let mut m = vec![ZERO; r * dp * ds];
            for a in 0..dp {
                for b in 0..ds {
                    m[(basis_idx * dp + a) * ds + b] = ONE;
                    basis_idx += 1;
                }
            }
            out.push(m);
        }
        out
    };

    for _ in 0..n {
        let next = (cur + 1) % n;
        let sb =
            PeriodicSiteBlocks::new(&tensors[cur], &sym.bonds[cur], &sym.bonds[next], sym, cur);
        let next_pairs = &bond_pairs[next];
        let mut next_mats: Vec<Vec<C64>> = next_pairs
            .iter()
            .map(|&(tp, t)| vec![ZERO; r * sym.bonds[next].size(tp) * sym.bonds[next].size(t)])
            .collect();

        for (p_idx, &(sp, s)) in bond_pairs[cur].iter().enumerate() {
            let (dp, ds) = (sym.bonds[cur].size(sp), sym.bonds[cur].size(s));
            let x_mat = MatRef::from_row_major_slice(&mats[p_idx], r * dp, ds);
            for p in 0..2 {
                let (Some((tp, a_bra)), Some((t, a_ket))) = (sb.block(sp, p), sb.block(s, p))
                else {
                    continue;
                };
                let Ok(next_idx) = next_pairs.binary_search_by_key(&t, |pair| pair.1) else {
                    continue;
                };
                debug_assert_eq!(next_pairs[next_idx].0, tp);
                let (dtp, dt) = (sym.bonds[next].size(tp), sym.bonds[next].size(t));
                // tmp[(j, a), b] = Σ_c X[(j, a), c] A_ket[c, b]
                let tmp = matmul(x_mat, a_ket); // (r * dp) × dt
                // For each j, acc_j = A_bra† * tmp_j.
                // Permute tmp to dp × (r * dt) and do one matmul with A_bra† (dtp × dp).
                let cols = r * dt;
                let mut z = vec![ZERO; dp * cols];
                for j in 0..r {
                    for a in 0..dp {
                        for b in 0..dt {
                            z[a * cols + j * dt + b] = tmp[(j * dp + a, b)];
                        }
                    }
                }
                let w = matmul(a_bra.adjoint(), MatRef::from_row_major_slice(&z, dp, cols));
                let dst = &mut next_mats[next_idx];
                for bp in 0..dtp {
                    for j in 0..r {
                        let out_row = &mut dst[(j * dtp + bp) * dt..][..dt];
                        for b in 0..dt {
                            out_row[b] += w[(bp, j * dt + b)];
                        }
                    }
                }
            }
        }
        mats = next_mats;
        cur = next;
    }

    let mut trace = ZERO;
    let mut basis_idx = 0;
    for (p_idx, &(sp, s)) in bond_pairs[start].iter().enumerate() {
        let (dp, ds) = (sym.bonds[start].size(sp), sym.bonds[start].size(s));
        for a in 0..dp {
            for b in 0..ds {
                trace += mats[p_idx][(basis_idx * dp + a) * ds + b];
                basis_idx += 1;
            }
        }
    }
    trace
}
