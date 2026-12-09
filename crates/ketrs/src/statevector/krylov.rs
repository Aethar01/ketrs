//! Lanczos recurrence and vector helpers shared by the eigensolver and
//! Krylov time evolution.
//!
//! Reductions are summed in a fixed order (see [`chunked_sum`]), so rerunning
//! the recurrence from the same start vector reproduces it exactly. Callers
//! use that to rebuild a Krylov basis instead of storing it.

use super::hamiltonian::chunked_sum;
use super::kernels::{BLOCK, PARALLEL_THRESHOLD};
use crate::scalar::Scalar;
use rayon::prelude::*;
use std::ops::ControlFlow;

/// A Hermitian operator on vectors of amplitudes, such as a Pauli sum on the
/// full space or restricted to a symmetry sector.
pub(crate) trait LinearOperator<T>: Sync {
    /// `out = A x`.
    fn apply(&self, x: &[T], out: &mut [T]);
}

/// Reusable workspace vectors for [`recurrence_with_scratch`].
pub(crate) struct RecurrenceScratch<T> {
    v_prev: Vec<T>,
    v: Vec<T>,
    w: Vec<T>,
}

impl<T: Scalar> RecurrenceScratch<T> {
    pub(crate) fn new(dim: usize) -> Self {
        RecurrenceScratch {
            v_prev: vec![T::ZERO; dim],
            v: vec![T::ZERO; dim],
            w: vec![T::ZERO; dim],
        }
    }
}

/// Run the Lanczos recurrence from `v0`, calling `visit(k, vₖ, αₖ, βₖ)` at
/// each step. Stops when `visit` breaks, after `max_steps`, or when the
/// Krylov space closes.
pub(crate) fn recurrence<T: Scalar>(
    op: &impl LinearOperator<T>,
    v0: &[T],
    locked: &[&[T]],
    max_steps: usize,
    visit: impl FnMut(usize, &[T], f64, f64) -> ControlFlow<()>,
) {
    let mut scratch = RecurrenceScratch::new(v0.len());
    recurrence_with_scratch(op, v0, locked, max_steps, &mut scratch, visit);
}

/// As [`recurrence`], reusing `scratch` across outer calls.
pub(crate) fn recurrence_with_scratch<T: Scalar>(
    op: &impl LinearOperator<T>,
    v0: &[T],
    locked: &[&[T]],
    max_steps: usize,
    scratch: &mut RecurrenceScratch<T>,
    mut visit: impl FnMut(usize, &[T], f64, f64) -> ControlFlow<()>,
) {
    let dim = v0.len();
    debug_assert_eq!(scratch.v.len(), dim);
    scratch.v.copy_from_slice(v0);
    let mut beta_prev = 0.0;
    for k in 0..max_steps {
        op.apply(&scratch.v, &mut scratch.w);
        if !locked.is_empty() {
            orthogonalise(&mut scratch.w, locked);
        }
        let alpha = dot(&scratch.v, &scratch.w).to_complex().re;
        let (a, b) = (T::from_real(alpha), T::from_real(beta_prev));
        let first_step = beta_prev == 0.0;
        let beta = if locked.is_empty() {
            lanczos_update_and_norm(&mut scratch.w, &scratch.v, &scratch.v_prev, a, b, first_step)
        } else {
            lanczos_update(&mut scratch.w, &scratch.v, &scratch.v_prev, a, b, first_step);
            orthogonalise(&mut scratch.w, locked);
            norm(&scratch.w)
        };
        if visit(k, &scratch.v, alpha, beta).is_break() || beta == 0.0 {
            return;
        }
        // Shift: v_prev ← v, v ← w/β.
        std::mem::swap(&mut scratch.v_prev, &mut scratch.v);
        std::mem::swap(&mut scratch.v, &mut scratch.w);
        scale(&mut scratch.v, T::from_real(1.0 / beta));
        beta_prev = beta;
    }
}

fn lanczos_update<T: Scalar>(
    w: &mut [T],
    v: &[T],
    v_prev: &[T],
    a: T,
    b: T,
    first_step: bool,
) {
    if first_step {
        let step = |(wj, &vj): (&mut T, &T)| *wj = *wj - a * vj;
        if w.len() >= PARALLEL_THRESHOLD {
            w.par_iter_mut().zip(v).for_each(step);
        } else {
            w.iter_mut().zip(v).for_each(step);
        }
    } else {
        let step = |((wj, &vj), &vpj): ((&mut T, &T), &T)| *wj = *wj - a * vj - b * vpj;
        if w.len() >= PARALLEL_THRESHOLD {
            w.par_iter_mut().zip(v).zip(v_prev).for_each(step);
        } else {
            w.iter_mut().zip(v).zip(v_prev).for_each(step);
        }
    }
}

/// Fused `w ← w - a·v - b·v_prev` and deterministic `‖w‖₂` in one pass.
fn lanczos_update_and_norm<T: Scalar>(
    w: &mut [T],
    v: &[T],
    v_prev: &[T],
    a: T,
    b: T,
    first_step: bool,
) -> f64 {
    let chunk_sum = |wc: &mut [T], vc: &[T], vpc: &[T]| -> f64 {
        let mut s = 0.0;
        if first_step {
            for (wj, &vj) in wc.iter_mut().zip(vc) {
                let val = *wj - a * vj;
                *wj = val;
                s += val.norm_sqr();
            }
        } else {
            for ((wj, &vj), &vpj) in wc.iter_mut().zip(vc).zip(vpc) {
                let val = *wj - a * vj - b * vpj;
                *wj = val;
                s += val.norm_sqr();
            }
        }
        s
    };
    if w.len() < PARALLEL_THRESHOLD {
        return chunk_sum(w, v, v_prev).sqrt();
    }
    let parts: Vec<f64> = w
        .par_chunks_mut(BLOCK)
        .zip(v.par_chunks(BLOCK))
        .zip(v_prev.par_chunks(BLOCK))
        .map(|((wc, vc), vpc)| chunk_sum(wc, vc, vpc))
        .collect();
    parts.into_iter().sum::<f64>().sqrt()
}

pub(crate) fn dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    chunked_sum(a.len(), |r| r.map(|j| a[j].conj() * b[j]).sum::<T>())
}

pub(crate) fn norm<T: Scalar>(a: &[T]) -> f64 {
    chunked_sum(a.len(), |r| r.map(|j| a[j].norm_sqr()).sum::<f64>()).sqrt()
}

pub(crate) fn normalise<T: Scalar>(a: &mut [T]) {
    let inv = T::from_real(1.0 / norm(a));
    scale(a, inv);
}

/// Remove the components along each (orthonormal) `locked` vector.
///
/// Computes all projections `cᵢ = ⟨lᵢ|w⟩` and subtracts `Σ cᵢ lᵢ` in blocked
/// passes over `w`.
pub(crate) fn orthogonalise<T: Scalar>(w: &mut [T], locked: &[&[T]]) {
    if locked.is_empty() {
        return;
    }
    if locked.len() == 1 {
        let c = dot(locked[0], w);
        axpy(w, -c, locked[0]);
        return;
    }
    let coeffs: Vec<T> = if w.len() < PARALLEL_THRESHOLD {
        locked
            .iter()
            .map(|l| -l.iter().zip(w.iter()).map(|(&lj, &wj)| lj.conj() * wj).sum::<T>())
            .collect()
    } else {
        let n_chunks = w.len().div_ceil(BLOCK);
        let partial: Vec<Vec<T>> = (0..n_chunks)
            .into_par_iter()
            .map(|chunk_idx| {
                let start = chunk_idx * BLOCK;
                let end = (start + BLOCK).min(w.len());
                let wc = &w[start..end];
                locked
                    .iter()
                    .map(|l| {
                        l[start..end]
                            .iter()
                            .zip(wc)
                            .map(|(&lj, &wj)| lj.conj() * wj)
                            .sum::<T>()
                    })
                    .collect()
            })
            .collect();
        let mut cs = vec![T::ZERO; locked.len()];
        for part in partial {
            for (c, p) in cs.iter_mut().zip(part) {
                *c += p;
            }
        }
        for c in &mut cs {
            *c = -*c;
        }
        cs
    };
    let subtract_chunk = |offset: usize, dst: &mut [T]| {
        let len = dst.len();
        for (&c, l) in coeffs.iter().zip(locked) {
            let src = &l[offset..offset + len];
            for (wj, &lj) in dst.iter_mut().zip(src) {
                *wj += c * lj;
            }
        }
    };
    if w.len() >= PARALLEL_THRESHOLD {
        w.par_chunks_mut(BLOCK)
            .enumerate()
            .for_each(|(i, chunk)| subtract_chunk(i * BLOCK, chunk));
    } else {
        for (i, chunk) in w.chunks_mut(BLOCK).enumerate() {
            subtract_chunk(i * BLOCK, chunk);
        }
    }
}

/// `out ← Σₖ coeffs[k] · basis[k]` in a single cache-chunked pass over `out`.
pub(crate) fn combine_basis<T: Scalar>(out: &mut [T], coeffs: &[T], basis: &[Vec<T>]) {
    const CHUNK: usize = 1024;
    let fill = |offset: usize, dst: &mut [T]| {
        let len = dst.len();
        dst.fill(T::ZERO);
        for (&c, v) in coeffs.iter().zip(basis) {
            let src = &v[offset..offset + len];
            for (o, &s) in dst.iter_mut().zip(src) {
                *o += c * s;
            }
        }
    };
    if out.len() >= PARALLEL_THRESHOLD {
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(i, chunk)| fill(i * CHUNK, chunk));
    } else {
        for (i, chunk) in out.chunks_mut(CHUNK).enumerate() {
            fill(i * CHUNK, chunk);
        }
    }
}

/// A β this small relative to the matrix scale means the Krylov space has
/// closed: the Ritz pair is exact.
pub(crate) fn breakdown(alphas: &[f64]) -> f64 {
    let scale = alphas.iter().fold(1.0f64, |m, a| m.max(a.abs()));
    1e-13 * scale
}

/// `a ← s·a`; parallel only for long vectors, where it pays.
pub(crate) fn scale<T: Scalar>(a: &mut [T], s: T) {
    if a.len() >= PARALLEL_THRESHOLD {
        a.par_chunks_mut(BLOCK).for_each(|c| T::scale_slice(c, s));
    } else {
        T::scale_slice(a, s);
    }
}

/// `y ← y + c·x`; parallel only for long vectors.
pub(crate) fn axpy<T: Scalar>(y: &mut [T], c: T, x: &[T]) {
    if y.len() >= PARALLEL_THRESHOLD {
        y.par_iter_mut().zip(x).for_each(|(y, &x)| *y += c * x);
    } else {
        y.iter_mut().zip(x).for_each(|(y, &x)| *y += c * x);
    }
}
