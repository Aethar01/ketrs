//! Exact cyclic-arc expectation value evaluation with antipodal cut caching.

use super::batch::{batch_transfer_left, batch_transfer_right};
use crate::error::Error;
use crate::mps::mpo::Local;
use crate::mps::{ONE, Tensor, ZERO};
use crate::observable::{Pauli, PauliSum};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

type ExpectationTerm = (usize, f64, Vec<(usize, Pauli)>);

/// Exact expectation values of many Pauli strings at once using prefix/suffix
/// transfer caches at cut `0` and (lazily) at the antipodal cut `n / 2`, so
/// local strings — including across the `(n - 1) → 0` seam — cost only their
/// cyclic span `O(w χ_cut² χ³)`.
pub(in crate::mps::periodic) fn exact_expectations(
    tensors: &[Tensor],
    norm_sqr: f64,
    observables: &[PauliSum],
) -> Result<Vec<f64>, Error> {
    let n = tensors.len();
    for o in observables {
        if o.min_qubits() > n {
            return Err(Error::QubitOutOfRange {
                qubit: o.min_qubits() - 1,
                n_qubits: n,
            });
        }
    }
    let mut out = vec![0.0; observables.len()];
    let mut terms: Vec<ExpectationTerm> = Vec::new();
    for (k, o) in observables.iter().enumerate() {
        for (c, s) in o.terms() {
            if s.weight() == 0 {
                out[k] += c;
            } else {
                terms.push((k, *c, s.ops().to_vec()));
            }
        }
    }
    if terms.is_empty() {
        return Ok(out);
    }

    let mid = n / 2;
    // Choose cut 0 or cut `mid` for each term to minimise cyclic span.
    let mut cut0_terms = Vec::new();
    let mut cutm_terms = Vec::new();
    for (idx, (_, _, ops)) in terms.iter().enumerate() {
        let span0 = ops.last().unwrap().0 - ops.first().unwrap().0 + 1;
        let spanm = cyclic_span(ops, mid, n);
        if spanm < span0 {
            cutm_terms.push(idx);
        } else {
            cut0_terms.push(idx);
        }
    }

    let mut values = vec![ZERO; terms.len()];
    if !cut0_terms.is_empty() {
        let (prefix, suffix) = build_ring_caches(tensors, 0);
        let results: Vec<(usize, C64)> = cut0_terms
            .par_iter()
            .map(|&idx| {
                let ops = &terms[idx].2;
                let (f, l) = (ops[0].0, ops.last().unwrap().0);
                let val = eval_arc(tensors, 0, f, l - f + 1, ops, &prefix, &suffix);
                (idx, val)
            })
            .collect();
        for (idx, val) in results {
            values[idx] = val;
        }
    }
    if !cutm_terms.is_empty() {
        let (prefix, suffix) = build_ring_caches(tensors, mid);
        let results: Vec<(usize, C64)> = cutm_terms
            .par_iter()
            .map(|&idx| {
                let ops = &terms[idx].2;
                let (start_off, span) = cyclic_arc(ops, mid, n);
                let val = eval_arc(tensors, mid, start_off, span, ops, &prefix, &suffix);
                (idx, val)
            })
            .collect();
        for (idx, val) in results {
            values[idx] = val;
        }
    }

    for (idx, &(k, coeff, _)) in terms.iter().enumerate() {
        out[k] += coeff * values[idx].re / norm_sqr;
    }
    Ok(out)
}

/// Cyclic offset `(q + n - cut) % n` range `[start_off, start_off + span - 1]`.
fn cyclic_arc(ops: &[(usize, Pauli)], cut: usize, n: usize) -> (usize, usize) {
    let mut lo = n;
    let mut hi = 0;
    for &(q, _) in ops {
        let off = (q + n - cut) % n;
        lo = lo.min(off);
        hi = hi.max(off);
    }
    (lo, hi - lo + 1)
}

fn cyclic_span(ops: &[(usize, Pauli)], cut: usize, n: usize) -> usize {
    cyclic_arc(ops, cut, n).1
}

/// Build prefix `P[k] = T[cut] ... T[cut+k-1]` (`k = 0..=n`) and suffix
/// `S[k] = T[cut+k] ... T[cut+n-1]` (`k = 0..=n`) for cut `cut`.
/// `P[k]` is stored as `batch = d_cut²` matrices of shape `(d_k × d_k)`.
/// `S[k]` is stored as `batch = d_cut²` matrices of shape `(d_k × d_k)` (where
/// row `j = (a, b)` of `S[k]` is column `j` of `T[cut+k] ... T[cut+n-1]`,
/// computed right-to-left from `I_{d_cut²}`).
fn build_ring_caches(tensors: &[Tensor], cut: usize) -> (Vec<Vec<C64>>, Vec<Vec<C64>>) {
    let n = tensors.len();
    let d0 = tensors[cut].left;
    let batch = d0 * d0;
    let mut eye = vec![ZERO; batch * batch];
    for i in 0..batch {
        eye[i * batch + i] = ONE;
    }
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(eye.clone());
    for step in 0..n {
        let q = (cut + step) % n;
        let next = batch_transfer_right(
            prefix.last().unwrap(),
            batch,
            &tensors[q],
            &tensors[q],
            Local::I,
        );
        prefix.push(next);
    }
    let mut suffix = vec![Vec::new(); n + 1];
    suffix[n] = eye;
    for step in (0..n).rev() {
        let q = (cut + step) % n;
        suffix[step] =
            batch_transfer_left(&suffix[step + 1], batch, &tensors[q], &tensors[q], Local::I);
    }
    (prefix, suffix)
}

/// Evaluate `Tr(P[start_off] * T[start_off..start_off+span](ops) * S[start_off+span])`.
fn eval_arc(
    tensors: &[Tensor],
    cut: usize,
    start_off: usize,
    span: usize,
    ops: &[(usize, Pauli)],
    prefix: &[Vec<C64>],
    suffix: &[Vec<C64>],
) -> C64 {
    let n = tensors.len();
    let d0 = tensors[cut].left;
    let batch = d0 * d0;
    let mut cur = prefix[start_off].clone();
    for step in 0..span {
        let q = (cut + start_off + step) % n;
        let p = ops
            .iter()
            .find(|&&(site, _)| site == q)
            .map_or(Local::I, |&(_, p)| Local::from(p));
        cur = batch_transfer_right(&cur, batch, &tensors[q], &tensors[q], p);
    }
    let end_s = &suffix[start_off + span];
    debug_assert_eq!(cur.len(), end_s.len());
    // `P[k][j, (γ', γ)] = (T[cut..cut+k])_{j, (γ', γ)}` and
    // `S[k][j, (γ', γ)] = (T[cut+k..cut+n])_{(γ', γ), j}` (from `batch_transfer_left`
    // applied to `E_j` at the right end), so
    // `Tr(X * S) = Σ_{j, γ', γ} X[j, γ', γ] * S[j, γ', γ]`.
    cur.iter().zip(end_s).map(|(&a, &b)| a * b).sum()
}
