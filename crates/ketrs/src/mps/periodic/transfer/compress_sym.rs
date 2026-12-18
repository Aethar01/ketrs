//! Block-sparse symmetric Pippan–White–Evertz transfer-matrix compression.

use super::batch::{
    batch_mpo_transfer_left, batch_mpo_transfer_left_adjoint, batch_transfer_left,
    batch_transfer_left_adjoint,
};
use super::compress::{
    ADAPTIVE_HIGH_RANK, DEFAULT_MAX_PWE_RANK, EXACT_TRANSFER_DIM, RSVD_OVERSAMPLE,
    SHORT_EXACT_TRANSFER_DIM, SHORT_RING_QUBITS, randomized_svd, randomized_svd_adaptive,
};
use super::{CompressedTransfer, TransferCompression};
use crate::mps::charges::{Charges, Label, Sectors};
use crate::mps::linalg::{matmul, thin_svd};
use crate::mps::mpo::{Local, Mpo, op_entry};
use crate::mps::periodic::symmetric::{PeriodicSiteBlocks, PeriodicSymmetry};
use crate::mps::{ONE, Tensor, ZERO};
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::BTreeSet;

type SymTransferMode = (f64, Mat<C64>, Mat<C64>);
type SurvivingDelta = Vec<Vec<(usize, usize)>>;

/// Shared read-only context for block-sparse string transfer steps along
/// `opp_sites`.
struct SymStringCtx<'a> {
    opp_bonds: &'a [&'a Sectors],
    site_blocks: &'a [PeriodicSiteBlocks<'a>],
    ops: &'a [Local],
    scale: C64,
}

/// Block-sparse symmetric compression of a single operator string across `opp_sites`.
/// Decomposes into independent `(Δq_R, Δq_L)` blocks where `Δq_L = Δq_R - δ_op`,
/// pruning any `Δq` that vanishes on an intermediate bond of `opp_sites` and
/// contracting each surviving block strictly within its charge sectors in parallel.
pub(super) fn compress_string_transfer_symmetric(
    tensors: &[Tensor],
    opp_sites: &[usize],
    ops: &[Local],
    scale: C64,
    comp: TransferCompression,
    sym: &PeriodicSymmetry,
) -> CompressedTransfer {
    let first_site = opp_sites[0];
    let last_site = *opp_sites.last().unwrap();
    let right_bond = sym.left_bond(first_site); // cut w_L
    let left_bond = sym.right_bond(last_site); // cut w_0
    let (d_r, d_l) = (right_bond.dim(), left_bond.dim());
    let l_opp = opp_sites.len();
    let short_opp = tensors.len() <= SHORT_RING_QUBITS;

    // On tiny rings (`n <= 12`), bond dimensions are small and dense-block
    // transfer has negligible cost while keeping exact canonical FP ordering.
    if short_opp {
        return compress_string_transfer_symmetric_short(tensors, opp_sites, ops, scale, comp, sym);
    }

    // Precompute per-site operator charge changes δ_q(op).
    let op_deltas: Vec<Label> = opp_sites
        .iter()
        .zip(ops)
        .map(|(&site, &op)| local_charge_change(site, op, &sym.charges))
        .collect();

    // Bonds along `opp_sites`: `opp_bonds[k]` is left of `opp_sites[k]` (`k < l_opp`),
    // and `opp_bonds[l_opp]` is right of `opp_sites[l_opp - 1]` (`left_bond`).
    let opp_bonds: Vec<&Sectors> = (0..l_opp)
        .map(|k| sym.left_bond(opp_sites[k]))
        .chain(std::iter::once(left_bond))
        .collect();

    let surviving = surviving_delta_chains(&opp_bonds, &op_deltas, &sym.charges);
    if surviving.is_empty() {
        return CompressedTransfer {
            left: Vec::new(),
            right: Vec::new(),
            trunc_err: 0.0,
        };
    }

    // Precompute PeriodicSiteBlocks once for all opp_sites (shared across Δq blocks!).
    let site_blocks: Vec<PeriodicSiteBlocks<'_>> = (0..l_opp)
        .map(|k| {
            let site = opp_sites[k];
            PeriodicSiteBlocks::new(&tensors[site], opp_bonds[k], opp_bonds[k + 1], sym, site)
        })
        .collect();
    let ctx = SymStringCtx {
        opp_bonds: &opp_bonds,
        site_blocks: &site_blocks,
        ops,
        scale,
    };

    let modes: Vec<SymTransferMode> = surviving
        .par_iter()
        .flat_map(|chain_pairs| {
            let l_idx = pair_basis_indices(left_bond, &chain_pairs[l_opp]);
            let r_idx = pair_basis_indices(right_bond, &chain_pairs[0]);
            let (nr, nl) = (r_idx.len(), l_idx.len());
            if nr == 0 || nl == 0 {
                return Vec::new();
            }

            let apply = |v: &[C64], batch: usize| {
                apply_sym_string_left(&ctx, chain_pairs, v, batch, nl, nr)
            };
            let apply_adj = |y: &[C64], batch: usize| {
                apply_sym_string_left_adjoint(&ctx, chain_pairs, y, batch, nl, nr)
            };

            let (u, s, v) = factor_subblock(nr, nl, &apply, &apply_adj, comp, short_opp);
            modes_from_subblock_svd(u.as_ref(), &s, v.as_ref(), &r_idx, &l_idx, d_r, d_l)
        })
        .collect();
    select_symmetric_modes(modes, comp, short_opp)
}

/// Dense-block symmetric string compression used for short rings (`n <= 12`).
fn compress_string_transfer_symmetric_short(
    tensors: &[Tensor],
    opp_sites: &[usize],
    ops: &[Local],
    scale: C64,
    comp: TransferCompression,
    sym: &PeriodicSymmetry,
) -> CompressedTransfer {
    let right_bond = sym.left_bond(opp_sites[0]);
    let left_bond = sym.right_bond(*opp_sites.last().unwrap());
    let (d_r, d_l) = (right_bond.dim(), left_bond.dim());
    let mut delta_op = sym.charges.zero();
    for (&site, &op) in opp_sites.iter().zip(ops) {
        let step = local_charge_change(site, op, &sym.charges);
        delta_op = sym.charges.add(&delta_op, &step);
    }
    let delta_pairs = collect_delta_pairs(left_bond, right_bond, &delta_op, &sym.charges);
    let mut modes: Vec<SymTransferMode> = Vec::new();
    for (dl, dr) in delta_pairs {
        let l_idx = delta_basis_indices(left_bond, &dl, &sym.charges);
        let r_idx = delta_basis_indices(right_bond, &dr, &sym.charges);
        let (nr, nl) = (r_idx.len(), l_idx.len());
        if nr == 0 || nl == 0 {
            continue;
        }
        let apply = |v: &[C64], batch: usize| -> Vec<C64> {
            let mut full = vec![ZERO; batch * d_l * d_l];
            for j in 0..batch {
                for (pos, &(a, b)) in l_idx.iter().enumerate() {
                    full[(j * d_l + a) * d_l + b] = v[j * nl + pos];
                }
            }
            for (&site, &op) in opp_sites.iter().zip(ops).rev() {
                full = batch_transfer_left(&full, batch, &tensors[site], &tensors[site], op);
            }
            let mut out = vec![ZERO; batch * nr];
            for j in 0..batch {
                for (pos, &(a, b)) in r_idx.iter().enumerate() {
                    out[j * nr + pos] = full[(j * d_r + a) * d_r + b] * scale;
                }
            }
            out
        };
        let apply_adj = |y: &[C64], batch: usize| -> Vec<C64> {
            let sc = scale.conj();
            let mut full = vec![ZERO; batch * d_r * d_r];
            for j in 0..batch {
                for (pos, &(a, b)) in r_idx.iter().enumerate() {
                    full[(j * d_r + a) * d_r + b] = y[j * nr + pos] * sc;
                }
            }
            for (&site, &op) in opp_sites.iter().zip(ops) {
                full =
                    batch_transfer_left_adjoint(&full, batch, &tensors[site], &tensors[site], op);
            }
            let mut out = vec![ZERO; batch * nl];
            for j in 0..batch {
                for (pos, &(a, b)) in l_idx.iter().enumerate() {
                    out[j * nl + pos] = full[(j * d_l + a) * d_l + b];
                }
            }
            out
        };
        let (u, s, v) = factor_subblock(nr, nl, &apply, &apply_adj, comp, true);
        modes.extend(modes_from_subblock_svd(
            u.as_ref(),
            &s,
            v.as_ref(),
            &r_idx,
            &l_idx,
            d_r,
            d_l,
        ));
    }
    select_symmetric_modes(modes, comp, true)
}

/// Collect surviving `Δq` sector-pair chains from `opp_bonds[l_opp]` back to
/// `opp_bonds[0]`, pruning any `Δq` that vanishes on an intermediate bond.
fn surviving_delta_chains(
    opp_bonds: &[&Sectors],
    op_deltas: &[Label],
    charges: &Charges,
) -> Vec<SurvivingDelta> {
    let l_opp = op_deltas.len();
    let left_bond = opp_bonds[l_opp];
    let pairs_for_delta = |bond: &Sectors, delta: &Label| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for s in 0..bond.len() {
            let bra_l = charges.sub(bond.label(s), delta);
            if let Some(sp) = bond.find(&bra_l) {
                out.push((sp, s));
            }
        }
        out
    };

    let mut surviving: Vec<SurvivingDelta> = Vec::new();
    let mut seen_dl: BTreeSet<Label> = BTreeSet::new();
    for sp in 0..left_bond.len() {
        for s in 0..left_bond.len() {
            let dl = charges.sub(left_bond.label(s), left_bond.label(sp));
            if !seen_dl.insert(dl.clone()) {
                continue;
            }
            // Walk right-to-left from `opp_bonds[l_opp]` to `opp_bonds[0]`.
            let mut cur_delta = dl;
            let mut chain_pairs: SurvivingDelta = vec![Vec::new(); l_opp + 1];
            chain_pairs[l_opp] = pairs_for_delta(opp_bonds[l_opp], &cur_delta);
            if chain_pairs[l_opp].is_empty() {
                continue;
            }
            let mut alive = true;
            for k in (0..l_opp).rev() {
                cur_delta = charges.add(&cur_delta, &op_deltas[k]);
                let ps = pairs_for_delta(opp_bonds[k], &cur_delta);
                if ps.is_empty() {
                    alive = false;
                    break;
                }
                chain_pairs[k] = ps;
            }
            if alive {
                surviving.push(chain_pairs);
            }
        }
    }
    surviving
}

/// Block-sparse right-to-left transfer: `opp_bonds[l_opp]` -> `opp_bonds[0]`.
fn apply_sym_string_left(
    ctx: &SymStringCtx<'_>,
    chain_pairs: &[Vec<(usize, usize)>],
    v: &[C64],
    batch: usize,
    nl: usize,
    nr: usize,
) -> Vec<C64> {
    let l_opp = ctx.ops.len();
    let left_bond = ctx.opp_bonds[l_opp];
    let right_bond = ctx.opp_bonds[0];
    let l_pairs = &chain_pairs[l_opp];
    let r_pairs = &chain_pairs[0];

    let mut cur_mats: Vec<Vec<C64>> = Vec::with_capacity(l_pairs.len());
    let mut off = 0usize;
    for &(sp, s) in l_pairs {
        let sz = left_bond.size(sp) * left_bond.size(s);
        let mut m = vec![ZERO; batch * sz];
        for j in 0..batch {
            m[j * sz..(j + 1) * sz].copy_from_slice(&v[j * nl + off..][..sz]);
        }
        cur_mats.push(m);
        off += sz;
    }

    for k in (0..l_opp).rev() {
        cur_mats = sym_string_step_left(ctx, chain_pairs, k, &cur_mats, batch);
    }

    let mut out = vec![ZERO; batch * nr];
    let mut out_off = 0usize;
    for (p_idx, &(sp, s)) in r_pairs.iter().enumerate() {
        let sz = right_bond.size(sp) * right_bond.size(s);
        let src = &cur_mats[p_idx];
        for j in 0..batch {
            let dst_slice = &mut out[j * nr + out_off..][..sz];
            let src_slice = &src[j * sz..(j + 1) * sz];
            if ctx.scale == ONE {
                dst_slice.copy_from_slice(src_slice);
            } else {
                for (d, &val) in dst_slice.iter_mut().zip(src_slice) {
                    *d = val * ctx.scale;
                }
            }
        }
        out_off += sz;
    }
    out
}

/// Single site right-to-left block-sparse transfer step for one `Δq` chain.
fn sym_string_step_left(
    ctx: &SymStringCtx<'_>,
    chain_pairs: &[Vec<(usize, usize)>],
    k: usize,
    cur_mats: &[Vec<C64>],
    batch: usize,
) -> Vec<Vec<C64>> {
    let (b_left, b_right) = (ctx.opp_bonds[k], ctx.opp_bonds[k + 1]);
    let sb = &ctx.site_blocks[k];
    let (left_p, right_p) = (&chain_pairs[k], &chain_pairs[k + 1]);
    let op = ctx.ops[k];
    let op_rows = [op_entry(op, 0), op_entry(op, 1)];
    let mut next_mats: Vec<Vec<C64>> = left_p
        .iter()
        .map(|&(sp, s)| vec![ZERO; batch * b_left.size(sp) * b_left.size(s)])
        .collect();
    for (p_idx, &(tp, t)) in right_p.iter().enumerate() {
        let (dtp, dt) = (b_right.size(tp), b_right.size(t));
        let x_mat = MatRef::from_row_major_slice(&cur_mats[p_idx], batch * dtp, dt);
        for (p_out, entry) in op_rows.iter().enumerate() {
            let Some((p_in, f)) = *entry else { continue };
            let (Some(s), Some(sp)) = (sb.left_of[t * 2 + p_in], sb.left_of[tp * 2 + p_out]) else {
                continue;
            };
            let Ok(out_idx) = left_p.binary_search_by_key(&s, |pair| pair.1) else {
                continue;
            };
            debug_assert_eq!(left_p[out_idx].0, sp);
            let (_, a_ket) = sb.block(s, p_in).unwrap();
            let (_, a_bra) = sb.block(sp, p_out).unwrap();
            let (dsp, ds) = (b_left.size(sp), b_left.size(s));
            // tmp[(j, bp), al] = Σ_b X[(j, bp), b] A_ket[al, b] -> (batch * dtp) × ds
            let tmp = matmul(x_mat, a_ket.transpose());
            let cols = batch * ds;
            let mut z = vec![ZERO; dtp * cols];
            for j in 0..batch {
                for bp in 0..dtp {
                    for al in 0..ds {
                        z[bp * cols + j * ds + al] = tmp[(j * dtp + bp, al)];
                    }
                }
            }
            let w = matmul(
                a_bra.conjugate(),
                MatRef::from_row_major_slice(&z, dtp, cols),
            );
            accumulate_batched_block(&mut next_mats[out_idx], w.as_ref(), batch, dsp, ds, f);
        }
    }
    next_mats
}

/// Adjoint: `conj(T_right(conj(Y)))` walking left-to-right `opp_bonds[0]` -> `opp_bonds[l_opp]`.
fn apply_sym_string_left_adjoint(
    ctx: &SymStringCtx<'_>,
    chain_pairs: &[Vec<(usize, usize)>],
    y: &[C64],
    batch: usize,
    nl: usize,
    nr: usize,
) -> Vec<C64> {
    let l_opp = ctx.ops.len();
    let left_bond = ctx.opp_bonds[l_opp];
    let right_bond = ctx.opp_bonds[0];
    let l_pairs = &chain_pairs[l_opp];
    let r_pairs = &chain_pairs[0];

    let mut cur_mats: Vec<Vec<C64>> = Vec::with_capacity(r_pairs.len());
    let mut off = 0usize;
    for &(sp, s) in r_pairs {
        let sz = right_bond.size(sp) * right_bond.size(s);
        let mut m = vec![ZERO; batch * sz];
        for j in 0..batch {
            let dst = &mut m[j * sz..(j + 1) * sz];
            let src = &y[j * nr + off..][..sz];
            if ctx.scale == ONE {
                for (d, &val) in dst.iter_mut().zip(src) {
                    *d = val.conj();
                }
            } else {
                for (d, &val) in dst.iter_mut().zip(src) {
                    *d = val.conj() * ctx.scale;
                }
            }
        }
        cur_mats.push(m);
        off += sz;
    }

    for k in 0..l_opp {
        cur_mats = sym_string_step_right(ctx, chain_pairs, k, &cur_mats, batch);
    }

    let mut out = vec![ZERO; batch * nl];
    let mut out_off = 0usize;
    for (p_idx, &(sp, s)) in l_pairs.iter().enumerate() {
        let sz = left_bond.size(sp) * left_bond.size(s);
        let src = &cur_mats[p_idx];
        for j in 0..batch {
            let dst_slice = &mut out[j * nl + out_off..][..sz];
            let src_slice = &src[j * sz..(j + 1) * sz];
            for (d, &val) in dst_slice.iter_mut().zip(src_slice) {
                *d = val.conj();
            }
        }
        out_off += sz;
    }
    out
}

/// Single site left-to-right block-sparse transfer step for one `Δq` chain.
fn sym_string_step_right(
    ctx: &SymStringCtx<'_>,
    chain_pairs: &[Vec<(usize, usize)>],
    k: usize,
    cur_mats: &[Vec<C64>],
    batch: usize,
) -> Vec<Vec<C64>> {
    let (b_left, b_right) = (ctx.opp_bonds[k], ctx.opp_bonds[k + 1]);
    let sb = &ctx.site_blocks[k];
    let (left_p, right_p) = (&chain_pairs[k], &chain_pairs[k + 1]);
    let op = ctx.ops[k];
    let op_rows = [op_entry(op, 0), op_entry(op, 1)];
    let mut next_mats: Vec<Vec<C64>> = right_p
        .iter()
        .map(|&(tp, t)| vec![ZERO; batch * b_right.size(tp) * b_right.size(t)])
        .collect();
    for (p_idx, &(sp, s)) in left_p.iter().enumerate() {
        let (dsp, ds) = (b_left.size(sp), b_left.size(s));
        let x_mat = MatRef::from_row_major_slice(&cur_mats[p_idx], batch * dsp, ds);
        for (p_out, entry) in op_rows.iter().enumerate() {
            let Some((p_in, f)) = *entry else { continue };
            let (Some((t, a_ket)), Some((tp, a_bra))) = (sb.block(s, p_in), sb.block(sp, p_out))
            else {
                continue;
            };
            let Ok(out_idx) = right_p.binary_search_by_key(&t, |pair| pair.1) else {
                continue;
            };
            debug_assert_eq!(right_p[out_idx].0, tp);
            let (dtp, dt) = (b_right.size(tp), b_right.size(t));
            let tmp = matmul(x_mat, a_ket); // (batch * dsp) × dt
            let cols = batch * dt;
            let mut z = vec![ZERO; dsp * cols];
            for j in 0..batch {
                for ap in 0..dsp {
                    for b in 0..dt {
                        z[ap * cols + j * dt + b] = tmp[(j * dsp + ap, b)];
                    }
                }
            }
            let w = matmul(a_bra.adjoint(), MatRef::from_row_major_slice(&z, dsp, cols));
            accumulate_batched_block(&mut next_mats[out_idx], w.as_ref(), batch, dtp, dt, f);
        }
    }
    next_mats
}

/// Accumulate `f * w[row, j * ncols + col]` into `dst[(j * nrows + row) * ncols + col]`.
fn accumulate_batched_block(
    dst: &mut [C64],
    w: MatRef<'_, C64>,
    batch: usize,
    nrows: usize,
    ncols: usize,
    f: C64,
) {
    if f == ONE {
        for row in 0..nrows {
            for j in 0..batch {
                let out_row = &mut dst[(j * nrows + row) * ncols..][..ncols];
                for col in 0..ncols {
                    out_row[col] += w[(row, j * ncols + col)];
                }
            }
        }
    } else {
        for row in 0..nrows {
            for j in 0..batch {
                let out_row = &mut dst[(j * nrows + row) * ncols..][..ncols];
                for col in 0..ncols {
                    out_row[col] += f * w[(row, j * ncols + col)];
                }
            }
        }
    }
}

/// Block-sparse symmetric compression of a charge-graded MPO across `opp_sites`.
/// The MPO's total charge change is `δ_mpo = channels[0][0]` (0 for `H_opp`, or
/// the crossing operator's definite charge change).
pub(super) fn compress_mpo_transfer_symmetric(
    tensors: &[Tensor],
    opp_sites: &[usize],
    mpo: &Mpo,
    comp: TransferCompression,
    sym: &PeriodicSymmetry,
) -> CompressedTransfer {
    let first_site = opp_sites[0];
    let last_site = *opp_sites.last().unwrap();
    let right_bond = sym.left_bond(first_site);
    let left_bond = sym.right_bond(last_site);
    let (d_r, d_l) = (right_bond.dim(), left_bond.dim());
    let short_opp = tensors.len() <= SHORT_RING_QUBITS;

    let delta_op = mpo
        .channels
        .as_ref()
        .map(|ch| ch[0][0].clone())
        .unwrap_or_else(|| sym.charges.zero());

    let delta_pairs = collect_delta_pairs(left_bond, right_bond, &delta_op, &sym.charges);

    let mut modes: Vec<SymTransferMode> = Vec::new();
    for (dl, dr) in delta_pairs {
        let l_idx = delta_basis_indices(left_bond, &dl, &sym.charges);
        let r_idx = delta_basis_indices(right_bond, &dr, &sym.charges);
        let (nr, nl) = (r_idx.len(), l_idx.len());
        if nr == 0 || nl == 0 {
            continue;
        }
        let apply = |v: &[C64], batch: usize| -> Vec<C64> {
            let mut full = vec![ZERO; batch * d_l * d_l];
            for j in 0..batch {
                for (pos, &(a, b)) in l_idx.iter().enumerate() {
                    full[(j * d_l + a) * d_l + b] = v[j * nl + pos];
                }
            }
            let mut cur = vec![full];
            for (&site, w_site) in opp_sites.iter().zip(&mpo.sites).rev() {
                cur = batch_mpo_transfer_left(&cur, batch, &tensors[site], w_site);
            }
            let res = &cur[0];
            let mut out = vec![ZERO; batch * nr];
            for j in 0..batch {
                for (pos, &(a, b)) in r_idx.iter().enumerate() {
                    out[j * nr + pos] = res[(j * d_r + a) * d_r + b];
                }
            }
            out
        };
        let apply_adj = |y: &[C64], batch: usize| -> Vec<C64> {
            let mut full = vec![ZERO; batch * d_r * d_r];
            for j in 0..batch {
                for (pos, &(a, b)) in r_idx.iter().enumerate() {
                    full[(j * d_r + a) * d_r + b] = y[j * nr + pos];
                }
            }
            let mut cur = vec![full];
            for (&site, w_site) in opp_sites.iter().zip(&mpo.sites) {
                cur = batch_mpo_transfer_left_adjoint(&cur, batch, &tensors[site], w_site);
            }
            let res = &cur[0];
            let mut out = vec![ZERO; batch * nl];
            for j in 0..batch {
                for (pos, &(a, b)) in l_idx.iter().enumerate() {
                    out[j * nl + pos] = res[(j * d_l + a) * d_l + b];
                }
            }
            out
        };
        let (u, s, v) = factor_subblock(nr, nl, &apply, &apply_adj, comp, short_opp);
        modes.extend(modes_from_subblock_svd(
            u.as_ref(),
            &s,
            v.as_ref(),
            &r_idx,
            &l_idx,
            d_r,
            d_l,
        ));
    }
    select_symmetric_modes(modes, comp, short_opp)
}

/// Collect unique `(Δq_L, Δq_R)` pairs with `Δq_R = Δq_L + delta_op` present on
/// both boundary bonds.
fn collect_delta_pairs(
    left_bond: &Sectors,
    right_bond: &Sectors,
    delta_op: &Label,
    charges: &Charges,
) -> Vec<(Label, Label)> {
    let mut delta_pairs: Vec<(Label, Label)> = Vec::new();
    let mut seen_dl: BTreeSet<Label> = BTreeSet::new();
    for sp in 0..left_bond.len() {
        for s in 0..left_bond.len() {
            let dl = charges.sub(left_bond.label(s), left_bond.label(sp));
            if seen_dl.insert(dl.clone()) {
                let dr = charges.add(&dl, delta_op);
                if bond_has_delta(right_bond, &dr, charges) {
                    delta_pairs.push((dl, dr));
                }
            }
        }
    }
    delta_pairs
}

/// Expand sector pairs `(sp, s)` into flat `(a, b)` basis index pairs on `bond`.
fn pair_basis_indices(bond: &Sectors, pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut idx = Vec::new();
    for &(sp, s) in pairs {
        for a in bond.range(sp) {
            for b in bond.range(s) {
                idx.push((a, b));
            }
        }
    }
    idx
}

/// Lift SVD triplets `(u, s, v)` of a `(Δq_R, Δq_L)` subblock into full
/// `(σ_μ, L_μ, R_μ)` boundary matrix pairs.
fn modes_from_subblock_svd(
    u: MatRef<'_, C64>,
    s: &[f64],
    v: MatRef<'_, C64>,
    r_idx: &[(usize, usize)],
    l_idx: &[(usize, usize)],
    d_r: usize,
    d_l: usize,
) -> Vec<SymTransferMode> {
    let mut out = Vec::with_capacity(s.len());
    for (mu, &sv) in s.iter().enumerate() {
        if sv == 0.0 {
            continue;
        }
        let rt = sv.sqrt();
        let mut r_mat = Mat::<C64>::zeros(d_r, d_r);
        for (pos, &(a, b)) in r_idx.iter().enumerate() {
            r_mat[(a, b)] = u[(pos, mu)] * rt;
        }
        let mut l_mat = Mat::<C64>::zeros(d_l, d_l);
        for (pos, &(a, b)) in l_idx.iter().enumerate() {
            l_mat[(a, b)] = v[(pos, mu)].conj() * rt;
        }
        out.push((sv, l_mat, r_mat));
    }
    out
}

fn factor_subblock(
    nr: usize,
    nl: usize,
    apply: &impl Fn(&[C64], usize) -> Vec<C64>,
    apply_adj: &impl Fn(&[C64], usize) -> Vec<C64>,
    comp: TransferCompression,
    short_opp: bool,
) -> (Mat<C64>, Vec<f64>, Mat<C64>) {
    let min_dim = nr.min(nl);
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
    if exact_mode {
        if nl <= nr {
            let mut eye = vec![ZERO; nl * nl];
            for j in 0..nl {
                eye[j * nl + j] = ONE;
            }
            let cols = apply(&eye, nl);
            let mat = Mat::<C64>::from_fn(nr, nl, |i, j| cols[j * nr + i]);
            thin_svd(mat.as_ref())
        } else {
            let mut eye = vec![ZERO; nr * nr];
            for i in 0..nr {
                eye[i * nr + i] = ONE;
            }
            let rows_conj = apply_adj(&eye, nr);
            let mat = Mat::<C64>::from_fn(nr, nl, |i, j| rows_conj[i * nl + j].conj());
            thin_svd(mat.as_ref())
        }
    } else if let Some(r) = comp.max_rank {
        let target = r.min(min_dim);
        let oversample = r.clamp(4, RSVD_OVERSAMPLE);
        let probe = (target + oversample).min(min_dim);
        randomized_svd(nr, nl, probe, apply, apply_adj)
    } else {
        randomized_svd_adaptive(nr, nl, apply, apply_adj, comp.cutoff, short_opp)
    }
}

fn select_symmetric_modes(
    mut modes: Vec<SymTransferMode>,
    comp: TransferCompression,
    short_opp: bool,
) -> CompressedTransfer {
    modes.sort_by(|a, b| b.0.total_cmp(&a.0));
    if modes.is_empty() || modes[0].0 == 0.0 {
        return CompressedTransfer {
            left: Vec::new(),
            right: Vec::new(),
            trunc_err: 0.0,
        };
    }
    let s0 = modes[0].0;
    let thresh = comp.cutoff * s0;
    let keep = match comp.max_rank {
        Some(0) => modes.iter().take_while(|m| m.0 > thresh).count().max(1),
        Some(r) => modes
            .iter()
            .take(r.min(modes.len()))
            .take_while(|m| m.0 > thresh)
            .count()
            .max(1),
        None => {
            let cap = if short_opp {
                ADAPTIVE_HIGH_RANK
            } else {
                DEFAULT_MAX_PWE_RANK
            };
            let mut k = modes
                .iter()
                .take(cap.min(modes.len()))
                .take_while(|m| m.0 > thresh)
                .count()
                .max(1);
            if short_opp {
                let safe_floor = (1e-10 * s0).max(thresh);
                while k < modes.len() && modes[k].0 > safe_floor {
                    k += 1;
                }
            } else {
                // On multi-flux-sector rings (e.g. lattice gauge theories) with
                // near-degenerate transfer eigenvalues across sectors, avoid
                // dropping large O(10^-3) modes already computed across Δq blocks.
                let flux_floor = (1e-3 * s0).max(thresh);
                while k < modes.len().min(64) && modes[k].0 > flux_floor {
                    k += 1;
                }
            }
            k
        }
    };
    let trunc_err = if keep < modes.len() {
        modes[keep].0 / s0
    } else {
        0.0
    };
    modes.truncate(keep);
    let mut left = Vec::with_capacity(keep);
    let mut right = Vec::with_capacity(keep);
    for (_, lm, rm) in modes {
        left.push(lm);
        right.push(rm);
    }
    CompressedTransfer {
        left,
        right,
        trunc_err,
    }
}

fn bond_has_delta(bond: &Sectors, delta: &[i64], charges: &Charges) -> bool {
    for s in 0..bond.len() {
        let bra_l = charges.sub(bond.label(s), delta);
        if bond.find(&bra_l).is_some() {
            return true;
        }
    }
    false
}

fn delta_basis_indices(bond: &Sectors, delta: &[i64], charges: &Charges) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for s in 0..bond.len() {
        let bra_l = charges.sub(bond.label(s), delta);
        if let Some(sp) = bond.find(&bra_l) {
            for a in bond.range(sp) {
                for b in bond.range(s) {
                    out.push((a, b));
                }
            }
        }
    }
    out
}

fn local_charge_change(q: usize, op: Local, charges: &Charges) -> Label {
    match op {
        Local::Lower => charges.sub(charges.site(q, 0), charges.site(q, 1)),
        Local::Raise => charges.sub(charges.site(q, 1), charges.site(q, 0)),
        _ => charges.zero(),
    }
}
