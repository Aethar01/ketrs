//! Batched single-site and MPO transfer-matrix contractions.

use super::{ensure_scratch, with_transfer_scratch};
use crate::mps::mpo::{Local, MpoSite, left_keyed, op_entry, right_keyed};
use crate::mps::{ONE, Tensor, ZERO};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

/// Apply a single-site transfer operator `T(B, A, op)` left-to-right to a batch
/// of `batch` matrices `X[j]` of shape `(l_bra × l_ket)`, stored consecutively
/// as `batch` row-major blocks (`data` length `batch * l_bra * l_ket`).
/// Writes `batch` row-major matrices of shape `(r_bra × r_ket)` into `out`.
pub(super) fn batch_transfer_right_into(
    x: &[C64],
    batch: usize,
    bra: &Tensor,
    ket: &Tensor,
    op: Local,
    out: &mut Vec<C64>,
) {
    let (lb, rb) = (bra.left, bra.right);
    let (lk, rk) = (ket.left, ket.right);
    debug_assert_eq!(x.len(), batch * lb * lk);
    let out_len = batch * rb * rk;
    out.resize(out_len, ZERO);
    if batch == 0 || lb == 0 || rb == 0 || lk == 0 || rk == 0 {
        out.fill(ZERO);
        return;
    }

    with_transfer_scratch(|sc| {
        // Step 1: Y[(j, α'), (p', β)] = Σ_α X[(j, α'), α] * ket[α, (p', β)]
        // Shape: (batch * lb) × (2 * rk)
        let y_len = batch * lb * 2 * rk;
        ensure_scratch(&mut sc.y, y_len);
        let y = &mut sc.y[..y_len];
        let x_mat = MatRef::from_row_major_slice(x, batch * lb, lk);
        faer_matmul(
            MatMut::from_row_major_slice_mut(y, batch * lb, 2 * rk),
            Accum::Replace,
            x_mat,
            ket.as_right_matrix(),
            ONE,
            par_for(batch * lb * lk * rk),
        );

        // Step 2: Apply local operator O[p, p'] and permute to Z[(α', p), (j, β)]
        // Shape: (lb * 2) × (batch * rk)
        let cols = batch * rk;
        let z_len = lb * 2 * cols;
        ensure_scratch(&mut sc.z, z_len);
        let z = &mut sc.z[..z_len];
        let op_rows = [op_entry(op, 0), op_entry(op, 1)];
        if op_rows[0].is_none() || op_rows[1].is_none() {
            z.fill(ZERO);
        }
        for (p_out, entry) in op_rows.iter().enumerate() {
            let Some((p_in, f)) = *entry else { continue };
            for j in 0..batch {
                let col_off = j * rk;
                for al in 0..lb {
                    let src = &y[((j * lb + al) * 2 + p_in) * rk..][..rk];
                    let dst = &mut z[(al * 2 + p_out) * cols + col_off..][..rk];
                    if f == ONE {
                        dst.copy_from_slice(src);
                    } else if f == C64::new(-1.0, 0.0) {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = -s;
                        }
                    } else {
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = f * s;
                        }
                    }
                }
            }
        }

        // Step 3: W[β', (j, β)] = Σ_{α', p} bra*[α', p, β'] Z[(α', p), (j, β)]
        // Shape: rb × (batch * rk)
        let w_len = rb * cols;
        ensure_scratch(&mut sc.w, w_len);
        let w = &mut sc.w[..w_len];
        faer_matmul(
            MatMut::from_row_major_slice_mut(w, rb, cols),
            Accum::Replace,
            bra.as_left_matrix().adjoint(),
            MatRef::from_row_major_slice(z, lb * 2, cols),
            ONE,
            par_for(rb * lb * cols),
        );

        // Transpose (β', j, β) -> (j, β', β).
        for bp in 0..rb {
            for j in 0..batch {
                let src = &w[bp * cols + j * rk..][..rk];
                let dst = &mut out[(j * rb + bp) * rk..][..rk];
                dst.copy_from_slice(src);
            }
        }
    });
}

/// Apply a single-site transfer operator `T(B, A, op)` left-to-right to a batch
/// of `batch` matrices `X[j]` of shape `(l_bra × l_ket)`, returning `batch`
/// row-major matrices of shape `(r_bra × r_ket)`.
pub(in crate::mps::periodic) fn batch_transfer_right(
    x: &[C64],
    batch: usize,
    bra: &Tensor,
    ket: &Tensor,
    op: Local,
) -> Vec<C64> {
    let mut out = Vec::new();
    batch_transfer_right_into(x, batch, bra, ket, op, &mut out);
    out
}

/// Apply a single-site transfer operator `T(B, A, op)` right-to-left to a batch
/// of `batch` matrices `X[j]` of shape `(r_bra × r_ket)`, writing the result
/// into `out`.
pub(in crate::mps::periodic) fn batch_transfer_left_into(
    x: &[C64],
    batch: usize,
    bra: &Tensor,
    ket: &Tensor,
    op: Local,
    out: &mut Vec<C64>,
) {
    let (lb, rb) = (bra.left, bra.right);
    let (lk, rk) = (ket.left, ket.right);
    debug_assert_eq!(x.len(), batch * rb * rk);
    let out_len = batch * lb * lk;
    out.resize(out_len, ZERO);
    if batch == 0 || lb == 0 || rb == 0 || lk == 0 || rk == 0 {
        out.fill(ZERO);
        return;
    }

    with_transfer_scratch(|sc| {
        // Step 1: Y[(j, β'), (α, p')] = Σ_β X[(j, β'), β] * A^T[β, (α, p')]
        let y_len = batch * rb * lk * 2;
        ensure_scratch(&mut sc.y, y_len);
        let y = &mut sc.y[..y_len];
        let x_mat = MatRef::from_row_major_slice(x, batch * rb, rk);
        faer_matmul(
            MatMut::from_row_major_slice_mut(y, batch * rb, lk * 2),
            Accum::Replace,
            x_mat,
            ket.as_left_matrix().transpose(),
            ONE,
            par_for(batch * rb * rk * lk),
        );

        // Step 2: Apply O[p, p'] and permute to Z[(p, β'), (j, α)]
        // Shape: (2 * rb) × (batch * lk)
        let cols = batch * lk;
        let z_len = 2 * rb * cols;
        ensure_scratch(&mut sc.z, z_len);
        let z = &mut sc.z[..z_len];
        let op_rows = [op_entry(op, 0), op_entry(op, 1)];
        if op_rows[0].is_none() || op_rows[1].is_none() {
            z.fill(ZERO);
        }
        for (p_out, entry) in op_rows.iter().enumerate() {
            let Some((p_in, f)) = *entry else { continue };
            for j in 0..batch {
                for bp in 0..rb {
                    let y_row = &y[(j * rb + bp) * lk * 2..][..lk * 2];
                    let dst = &mut z[(p_out * rb + bp) * cols + j * lk..][..lk];
                    if f == ONE {
                        for al in 0..lk {
                            dst[al] = y_row[al * 2 + p_in];
                        }
                    } else if f == C64::new(-1.0, 0.0) {
                        for al in 0..lk {
                            dst[al] = -y_row[al * 2 + p_in];
                        }
                    } else {
                        for al in 0..lk {
                            dst[al] = f * y_row[al * 2 + p_in];
                        }
                    }
                }
            }
        }

        // Step 3: W[α', (j, α)] = Σ_{p, β'} bra*[α', (p, β')] * Z[(p, β'), (j, α)]
        let w_len = lb * cols;
        ensure_scratch(&mut sc.w, w_len);
        let w = &mut sc.w[..w_len];
        faer_matmul(
            MatMut::from_row_major_slice_mut(w, lb, cols),
            Accum::Replace,
            bra.as_right_matrix().conjugate(),
            MatRef::from_row_major_slice(z, 2 * rb, cols),
            ONE,
            par_for(lb * rb * cols),
        );

        // Transpose (α', j, α) -> (j, α', α).
        for ap in 0..lb {
            for j in 0..batch {
                let src = &w[ap * cols + j * lk..][..lk];
                let dst = &mut out[(j * lb + ap) * lk..][..lk];
                dst.copy_from_slice(src);
            }
        }
    });
}

/// Apply a single-site transfer operator `T(B, A, op)` right-to-left to a batch
/// of `batch` matrices `X[j]` of shape `(r_bra × r_ket)`.
/// Computes `X'[j, α', α] = Σ_{β', β, p, p'} O[p, p'] B*[α', p, β'] X[j, β', β] A[α, p', β]`.
pub(in crate::mps::periodic) fn batch_transfer_left(
    x: &[C64],
    batch: usize,
    bra: &Tensor,
    ket: &Tensor,
    op: Local,
) -> Vec<C64> {
    let mut out = Vec::new();
    batch_transfer_left_into(x, batch, bra, ket, op, &mut out);
    out
}

/// Apply the **adjoint** of the right-to-left transfer map `T_left` (needed for
/// randomized SVD of `E_opp: cut_end -> cut_start`):
/// Given `Y[j, α', α]` at the left cut, compute
/// `X[j, β', β] = Σ_{α', α, p, p'} (O[p, p'])* B[α', p, β'] Y[j, α', α] A*[α, p', β]`.
/// By conjugation symmetry this equals `conj(batch_transfer_right(conj(Y), bra, ket, op))`.
pub(super) fn batch_transfer_left_adjoint(
    y: &[C64],
    batch: usize,
    bra: &Tensor,
    ket: &Tensor,
    op: Local,
) -> Vec<C64> {
    let y_conj: Vec<C64> = y.iter().map(|z| z.conj()).collect();
    let mut res = batch_transfer_right(&y_conj, batch, bra, ket, op);
    res.iter_mut().for_each(|z| *z = z.conj());
    res
}

fn par_for(work: usize) -> Par {
    if work >= 1 << 23 {
        faer::get_global_parallelism()
    } else {
        Par::Seq
    }
}

/// Apply an MPO site `w` right-to-left to a batch of `batch` multi-channel
/// matrices `X[ch][j]` (each `r × r`, stored as `Vec<Vec<C64>>` indexed by
/// MPO right channel `c`, each vec having `batch * r * r` elements).
pub(super) fn batch_mpo_transfer_left(
    x_by_chan: &[Vec<C64>],
    batch: usize,
    a: &Tensor,
    w: &MpoSite,
) -> Vec<Vec<C64>> {
    let (l, r) = (a.left, a.right);
    // Step 1: for each right channel c, multiply X[c] by A^T -> Y[c] of shape (batch * r) × (l * 2).
    let y_by_chan: Vec<Vec<C64>> = x_by_chan
        .par_iter()
        .map(|xc| {
            let mut y = vec![ZERO; batch * r * l * 2];
            if !xc.is_empty() && r > 0 && l > 0 {
                faer_matmul(
                    MatMut::from_row_major_slice_mut(&mut y, batch * r, l * 2),
                    Accum::Replace,
                    MatRef::from_row_major_slice(xc, batch * r, r),
                    a.as_left_matrix().transpose(),
                    ONE,
                    Par::Seq,
                );
            }
            y
        })
        .collect();

    let rows = left_keyed(w);
    let cols = batch * l;
    let bra_conj = a.as_right_matrix().conjugate();
    (0..w.left)
        .into_par_iter()
        .map(|a_ch| {
            let mut z = vec![ZERO; 2 * r * cols];
            let mut any = false;
            for p_out in 0..2 {
                let terms = &rows[a_ch * 2 + p_out];
                if terms.is_empty() {
                    continue;
                }
                any = true;
                for &(c, p_in, f) in terms {
                    let yc = &y_by_chan[c];
                    for j in 0..batch {
                        for bp in 0..r {
                            let y_row = &yc[(j * r + bp) * l * 2..][..l * 2];
                            let dst = &mut z[(p_out * r + bp) * cols + j * l..][..l];
                            for al in 0..l {
                                dst[al] += f * y_row[al * 2 + p_in];
                            }
                        }
                    }
                }
            }
            let mut out = vec![ZERO; batch * l * l];
            if !any || l == 0 || r == 0 || batch == 0 {
                return out;
            }
            let mut w_mat = vec![ZERO; l * cols];
            faer_matmul(
                MatMut::from_row_major_slice_mut(&mut w_mat, l, cols),
                Accum::Replace,
                bra_conj,
                MatRef::from_row_major_slice(&z, 2 * r, cols),
                ONE,
                Par::Seq,
            );
            for ap in 0..l {
                for j in 0..batch {
                    let src = &w_mat[ap * cols + j * l..][..l];
                    let dst = &mut out[(j * l + ap) * l..][..l];
                    dst.copy_from_slice(src);
                }
            }
            out
        })
        .collect()
}

/// Apply the adjoint of `batch_mpo_transfer_left` (left-to-right through MPO
/// site `w`) to `y_by_chan` (indexed by MPO left channel `a_ch`), returning
/// `x_by_chan` (indexed by MPO right channel `c`).
/// By exact conjugation symmetry:
/// `(T_mpo_left)† (Y) = conj( T_mpo_right(conj(Y)) )` where `T_mpo_right` uses
/// the same MPO entries `(a, b, op, coeff)` (not conjugated!).
pub(super) fn batch_mpo_transfer_left_adjoint(
    y_by_chan: &[Vec<C64>],
    batch: usize,
    a: &Tensor,
    w: &MpoSite,
) -> Vec<Vec<C64>> {
    let (l, r) = (a.left, a.right);
    // Conjugate inputs.
    let x_by_chan: Vec<Vec<C64>> = y_by_chan
        .par_iter()
        .map(|ya| {
            let conj_ya: Vec<C64> = ya.iter().map(|z| z.conj()).collect();
            let mut y = vec![ZERO; batch * l * 2 * r];
            if !conj_ya.is_empty() && l > 0 && r > 0 {
                faer_matmul(
                    MatMut::from_row_major_slice_mut(&mut y, batch * l, 2 * r),
                    Accum::Replace,
                    MatRef::from_row_major_slice(&conj_ya, batch * l, l),
                    a.as_right_matrix(),
                    ONE,
                    Par::Seq,
                );
            }
            y
        })
        .collect();

    let rows = right_keyed(w);
    let cols = batch * r;
    let bra_adj = a.as_left_matrix().adjoint();
    (0..w.right)
        .into_par_iter()
        .map(|b_ch| {
            let mut z = vec![ZERO; l * 2 * cols];
            let mut any = false;
            for p_out in 0..2 {
                let terms = &rows[b_ch * 2 + p_out];
                if terms.is_empty() {
                    continue;
                }
                any = true;
                for &(a_ch, p_in, f) in terms {
                    let xa = &x_by_chan[a_ch];
                    for j in 0..batch {
                        let col_off = j * r;
                        for al in 0..l {
                            let src = &xa[((j * l + al) * 2 + p_in) * r..][..r];
                            let dst = &mut z[(al * 2 + p_out) * cols + col_off..][..r];
                            for (d, &s) in dst.iter_mut().zip(src) {
                                *d += f * s;
                            }
                        }
                    }
                }
            }
            let mut out = vec![ZERO; batch * r * r];
            if !any || l == 0 || r == 0 || batch == 0 {
                return out;
            }
            let mut w_mat = vec![ZERO; r * cols];
            faer_matmul(
                MatMut::from_row_major_slice_mut(&mut w_mat, r, cols),
                Accum::Replace,
                bra_adj,
                MatRef::from_row_major_slice(&z, l * 2, cols),
                ONE,
                Par::Seq,
            );
            for bp in 0..r {
                for j in 0..batch {
                    let src = &w_mat[bp * cols + j * r..][..r];
                    let dst = &mut out[(j * r + bp) * r..][..r];
                    for (d, &s) in dst.iter_mut().zip(src) {
                        *d = s.conj();
                    }
                }
            }
            out
        })
        .collect()
}
