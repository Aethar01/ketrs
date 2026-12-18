//! Torontonian and displaced Gaussian threshold probability kernels using
//! recursive `2 × 2` block Cholesky updates (Bulmer et al. 2022).

use super::super::linalg::{cholesky_herm, cholesky_real};
use super::HafScalar;
use crate::error::Error;
use faer::Mat;
use num_complex::Complex64 as C64;
use rayon::prelude::*;

/// Threshold in mode count `m` above which the recursive Cholesky torontonian
/// splits top levels across rayon tasks.
const TOR_PAR_MIN_MODES: usize = 10;

/// Torontonian of a `2m × 2m` row-major matrix `O` in `xxpp` ordering
/// (mode `i` owns indices `i` and `m + i`), matching The Walrus's `tor(O)`:
///
/// `tor(O) = Σ_{Z ⊆ [m]} (−1)^{m − |Z|} / √det(I − O_{(Z)})`.
pub fn torontonian(matrix: &[C64], n_modes: usize) -> Result<C64, Error> {
    let dim = 2 * n_modes;
    if matrix.len() != dim * dim {
        return Err(Error::InvalidArgument(format!(
            "torontonian expects {dim}×{dim} ({}) entries, got {}",
            dim * dim,
            matrix.len()
        )));
    }
    if n_modes == 0 {
        return Ok(C64::new(1.0, 0.0));
    }

    // Build M = I − O in interleaved mode ordering (0, m, 1, m+1, ...) so each
    // mode is a contiguous 2×2 block.
    let perm = |p: usize| -> usize {
        let mode = p / 2;
        if p.is_multiple_of(2) {
            mode
        } else {
            n_modes + mode
        }
    };
    let mut m_mat = vec![C64::new(0.0, 0.0); dim * dim];
    for i in 0..dim {
        let pi = perm(i);
        for j in 0..dim {
            let pj = perm(j);
            let mut val = -matrix[pi * dim + pj];
            if i == j {
                val += C64::new(1.0, 0.0);
            }
            m_mat[i * dim + j] = val;
        }
    }

    // Fast path 1: real symmetric positive-definite.
    if is_real_symmetric(&m_mat, dim) {
        let real_m: Vec<f64> = m_mat.iter().map(|z| z.re).collect();
        if let Some(val) = tor_cholesky(&real_m, n_modes) {
            return Ok(C64::new(val, 0.0));
        }
    }

    // Fast path 2: complex Hermitian positive-definite (all physical Gaussian
    // states have M = σ_Q⁻¹ Hermitian PD).
    if is_hermitian(&m_mat, dim)
        && let Some(val) = tor_cholesky(&m_mat, n_modes)
    {
        return Ok(C64::new(val, 0.0));
    }

    // General complex fallback: direct determinant per subset.
    Ok(tor_general(&m_mat, n_modes))
}

fn is_real_symmetric(m: &[C64], dim: usize) -> bool {
    for i in 0..dim {
        for j in i..dim {
            let a = m[i * dim + j];
            let b = m[j * dim + i];
            if a.im.abs() > 1e-12 || b.im.abs() > 1e-12 || (a.re - b.re).abs() > 1e-11 {
                return false;
            }
        }
    }
    true
}

fn is_hermitian(m: &[C64], dim: usize) -> bool {
    for i in 0..dim {
        if m[i * dim + i].im.abs() > 1e-12 {
            return false;
        }
        for j in (i + 1)..dim {
            let a = m[i * dim + j];
            let b = m[j * dim + i];
            if (a - b.conj()).norm() > 1e-11 {
                return false;
            }
        }
    }
    true
}

/// Scalar trait unifying real symmetric (`f64`) and complex Hermitian (`C64`)
/// recursive `2 × 2` block Cholesky torontonian kernels.
trait TorScalar: HafScalar {
    fn conj_val(self) -> Self;
    fn norm_sqr_val(self) -> f64;
    fn real_part(self) -> f64;
    fn from_real(x: f64) -> Self;
    fn is_pd(m_mat: &[Self], dim: usize) -> bool;
}

impl TorScalar for f64 {
    #[inline(always)]
    fn conj_val(self) -> Self {
        self
    }
    #[inline(always)]
    fn norm_sqr_val(self) -> f64 {
        self * self
    }
    #[inline(always)]
    fn real_part(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_real(x: f64) -> Self {
        x
    }
    fn is_pd(m_mat: &[Self], dim: usize) -> bool {
        cholesky_real(m_mat, dim).is_some()
    }
}

impl TorScalar for C64 {
    #[inline(always)]
    fn conj_val(self) -> Self {
        self.conj()
    }
    #[inline(always)]
    fn norm_sqr_val(self) -> f64 {
        self.norm_sqr()
    }
    #[inline(always)]
    fn real_part(self) -> f64 {
        self.re
    }
    #[inline(always)]
    fn from_real(x: f64) -> Self {
        C64::new(x, 0.0)
    }
    fn is_pd(m_mat: &[Self], dim: usize) -> bool {
        cholesky_herm(m_mat, dim).is_some()
    }
}

/// Immutable matrix context for recursive `2 × 2` block Cholesky torontonian.
struct TorMatrix<'a, T> {
    m_mat: &'a [T],
    dim: usize,
    n_modes: usize,
}

/// Mutable Cholesky workspace carried down a branch of the torontonian tree.
#[derive(Clone)]
struct TorState<T> {
    l: Vec<T>,
    inv_diag: Vec<f64>,
    active: Vec<usize>,
}

impl<T: TorScalar> TorState<T> {
    fn new(dim: usize, n_modes: usize) -> Self {
        TorState {
            l: vec![T::zero(); dim * dim],
            inv_diag: vec![0.0f64; dim],
            active: Vec::with_capacity(n_modes),
        }
    }
}

/// Real symmetric or complex Hermitian PD recursive `2 × 2` block Cholesky
/// torontonian. Returns `None` if `M` is not positive definite.
fn tor_cholesky<T: TorScalar>(m_mat: &[T], n_modes: usize) -> Option<f64> {
    let dim = 2 * n_modes;
    // Quick PD check on the full matrix (if M is PD, every principal submatrix is PD).
    if !T::is_pd(m_mat, dim) {
        return None;
    }

    let ctx = TorMatrix {
        m_mat,
        dim,
        n_modes,
    };
    let sign0 = if n_modes.is_multiple_of(2) { 1.0 } else { -1.0 };
    let val = if n_modes >= TOR_PAR_MIN_MODES {
        let par_depth = 5.min(n_modes - 2);
        let init = TorState::new(dim, n_modes);
        tor_par(&ctx, 0, &init, 1.0, sign0, par_depth)
    } else {
        let mut state = TorState::new(dim, n_modes);
        tor_seq(&ctx, 0, &mut state, 1.0, sign0)
    };
    Some(val)
}

fn tor_par<T: TorScalar>(
    ctx: &TorMatrix<'_, T>,
    mode: usize,
    state: &TorState<T>,
    inv_det: f64,
    sign: f64,
    par_depth: usize,
) -> f64 {
    if par_depth == 0 || mode == ctx.n_modes {
        let mut local = state.clone();
        return tor_seq(ctx, mode, &mut local, inv_det, sign);
    }

    let mut inc_state = state.clone();
    let inv_det_inc = extend_cholesky(ctx, &mut inc_state, mode, inv_det);
    inc_state.active.push(mode);

    let (a, b) = rayon::join(
        || tor_par(ctx, mode + 1, state, inv_det, sign, par_depth - 1),
        || tor_par(ctx, mode + 1, &inc_state, inv_det_inc, -sign, par_depth - 1),
    );
    a + b
}

fn tor_seq<T: TorScalar>(
    ctx: &TorMatrix<'_, T>,
    mode: usize,
    state: &mut TorState<T>,
    inv_det: f64,
    sign: f64,
) -> f64 {
    if mode == ctx.n_modes {
        return sign * inv_det;
    }
    let exc = tor_seq(ctx, mode + 1, state, inv_det, sign);
    let inv_det_inc = extend_cholesky(ctx, state, mode, inv_det);
    state.active.push(mode);
    let inc = tor_seq(ctx, mode + 1, state, inv_det_inc, -sign);
    state.active.pop();
    exc + inc
}

/// Extend lower-triangular Cholesky factor `state.l` (stride `ctx.dim`) and
/// reciprocal diagonals `state.inv_diag` by the two rows of `mode`, returning
/// updated `inv_det = 1 / ∏ L_ii`. Fuses the `row0`/`row1` sweeps to halve
/// reads of `L`.
#[inline]
fn extend_cholesky<T: TorScalar>(
    ctx: &TorMatrix<'_, T>,
    state: &mut TorState<T>,
    mode: usize,
    inv_det: f64,
) -> f64 {
    let dim = ctx.dim;
    let m_mat = ctx.m_mat;
    let l = &mut state.l;
    let inv_diag = &mut state.inv_diag;
    let active = &state.active;

    let p = 2 * active.len();
    let m0 = 2 * mode;
    let m1 = m0 + 1;
    let row0 = p * dim;
    let row1 = (p + 1) * dim;

    let mut norm0 = 0.0;
    let mut norm1 = 0.0;
    for (ai, &am) in active.iter().enumerate() {
        let am2 = 2 * am;
        for off in 0..2 {
            let c = 2 * ai + off;
            let mut s0 = m_mat[m0 * dim + am2 + off];
            let mut s1 = m_mat[m1 * dim + am2 + off];
            let crow = c * dim;
            for k in 0..c {
                let lck = l[crow + k].conj_val();
                s0 -= l[row0 + k] * lck;
                s1 -= l[row1 + k] * lck;
            }
            let inv_d = inv_diag[c];
            let v0 = s0.scale_f64(inv_d);
            let v1 = s1.scale_f64(inv_d);
            l[row0 + c] = v0;
            l[row1 + c] = v1;
            norm0 += v0.norm_sqr_val();
            norm1 += v1.norm_sqr_val();
        }
    }
    let d0 = (m_mat[m0 * dim + m0].real_part() - norm0).sqrt();
    let inv_d0 = 1.0 / d0;
    l[row0 + p] = T::from_real(d0);
    inv_diag[p] = inv_d0;

    // Entry (p + 1, p).
    let mut s = m_mat[m1 * dim + m0];
    for k in 0..p {
        s -= l[row1 + k] * l[row0 + k].conj_val();
    }
    let l10 = s.scale_f64(inv_d0);
    l[row1 + p] = l10;
    norm1 += l10.norm_sqr_val();
    let d1 = (m_mat[m1 * dim + m1].real_part() - norm1).sqrt();
    let inv_d1 = 1.0 / d1;
    l[row1 + p + 1] = T::from_real(d1);
    inv_diag[p + 1] = inv_d1;

    inv_det * (inv_d0 * inv_d1)
}

/// Fallback torontonian for arbitrary complex non-Hermitian / non-PD matrices.
fn tor_general(m_mat: &[C64], n_modes: usize) -> C64 {
    let dim = 2 * n_modes;
    let total = 1usize << n_modes;
    let eval = |mask: usize| -> C64 {
        let k = mask.count_ones() as usize;
        let sign = if (n_modes - k).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        if k == 0 {
            return C64::new(sign, 0.0);
        }
        let mut idxs = Vec::with_capacity(2 * k);
        for mode in 0..n_modes {
            if (mask >> mode) & 1 == 1 {
                idxs.push(2 * mode);
                idxs.push(2 * mode + 1);
            }
        }
        let sub = Mat::from_fn(2 * k, 2 * k, |r, c| m_mat[idxs[r] * dim + idxs[c]]);
        let det = sub.determinant();
        C64::new(sign, 0.0) / det.sqrt()
    };
    if total >= 256 {
        (0..total)
            .into_par_iter()
            .map(eval)
            .reduce(|| C64::new(0.0, 0.0), |a, b| a + b)
    } else {
        (0..total).map(eval).sum()
    }
}

/// Immutable displaced Gaussian problem data for recursive threshold Cholesky.
pub(crate) struct ThreshContext<'a> {
    pub(crate) m_mat: &'a [f64],
    pub(crate) mu: &'a [f64],
    pub(crate) dim: usize,
    pub(crate) n_modes: usize,
}

/// Scalar invariants `(1 / ∏ L_ii, ‖L⁻¹ μ‖²)` tracked along a threshold branch.
#[derive(Clone, Copy)]
pub(crate) struct ThreshAccum {
    pub(crate) inv_det: f64,
    pub(crate) quad: f64,
}

impl ThreshAccum {
    #[inline]
    fn leaf_value(self, sign: f64) -> f64 {
        sign * self.inv_det * (-0.25 * self.quad).exp()
    }
}

/// Owned Cholesky + displacement workspace for recursive threshold evaluation.
#[derive(Clone)]
struct ThreshState {
    l: Vec<f64>,
    inv_diag: Vec<f64>,
    w: Vec<f64>,
    active: Vec<usize>,
}

impl ThreshState {
    fn new(dim: usize, n_modes: usize) -> Self {
        ThreshState {
            l: vec![0.0f64; dim * dim],
            inv_diag: vec![0.0f64; dim],
            w: vec![0.0f64; dim],
            active: Vec::with_capacity(n_modes),
        }
    }

    #[inline]
    fn extend(&mut self, ctx: &ThreshContext<'_>, mode: usize, acc: ThreshAccum) -> ThreshAccum {
        let mut state = ThreshStateMut {
            l: &mut self.l,
            inv_diag: &mut self.inv_diag,
            w: &mut self.w,
            active: &mut self.active,
        };
        extend_cholesky_real_displaced(ctx, &mut state, mode, acc)
    }
}

/// Borrowed mutable Cholesky + displacement workspace for incremental callers.
pub(crate) struct ThreshStateMut<'a> {
    pub(crate) l: &'a mut [f64],
    pub(crate) inv_diag: &'a mut [f64],
    pub(crate) w: &'a mut [f64],
    pub(crate) active: &'a mut Vec<usize>,
}

impl ThreshStateMut<'_> {
    #[inline]
    fn extend(&mut self, ctx: &ThreshContext<'_>, mode: usize, acc: ThreshAccum) -> ThreshAccum {
        extend_cholesky_real_displaced(ctx, self, mode, acc)
    }
}

/// Threshold-detector probability `P(clicks)` for a Gaussian state with
/// `m_interleaved = (V + I) / 2` and `mu_interleaved` in interleaved ordering
/// `(x_0, p_0, x_1, p_1, ...)`, where modes have already been ordered so that
/// non-clicking modes occupy `0..n_zero` and clicking modes occupy
/// `n_zero..n_modes`.
///
/// Computes `Σ_{Z ⊆ S} (−1)^{|Z|} P_vac(S̄ ∪ Z)` using a single real recursive
/// `2 × 2` block Cholesky factorization that also tracks `‖L⁻¹ μ‖²`.
pub(crate) fn threshold_probability_real(
    m_mat: &[f64],
    mu: &[f64],
    n_modes: usize,
    n_zero: usize,
) -> f64 {
    let dim = 2 * n_modes;
    let ctx = ThreshContext {
        m_mat,
        mu,
        dim,
        n_modes,
    };
    let mut state = ThreshState::new(dim, n_modes);
    let mut acc = ThreshAccum {
        inv_det: 1.0,
        quad: 0.0,
    };

    // Factor the non-clicking modes once.
    for mode in 0..n_zero {
        acc = state.extend(&ctx, mode, acc);
        state.active.push(mode);
    }

    let n_clicks = n_modes - n_zero;
    if n_clicks == 0 {
        return acc.leaf_value(1.0);
    }

    if n_clicks >= TOR_PAR_MIN_MODES {
        let par_depth = 5.min(n_clicks - 2);
        thresh_par(&ctx, n_zero, &state, acc, 1.0, par_depth)
    } else {
        thresh_seq(&ctx, n_zero, &mut state, acc, 1.0)
    }
}

fn thresh_par(
    ctx: &ThreshContext<'_>,
    mode: usize,
    state: &ThreshState,
    acc: ThreshAccum,
    sign: f64,
    par_depth: usize,
) -> f64 {
    if par_depth == 0 || mode == ctx.n_modes {
        let mut local = state.clone();
        return thresh_seq(ctx, mode, &mut local, acc, sign);
    }

    let mut inc_state = state.clone();
    let acc_inc = inc_state.extend(ctx, mode, acc);
    inc_state.active.push(mode);

    let (a, b) = rayon::join(
        || thresh_par(ctx, mode + 1, state, acc, sign, par_depth - 1),
        || thresh_par(ctx, mode + 1, &inc_state, acc_inc, -sign, par_depth - 1),
    );
    a + b
}

fn thresh_seq(
    ctx: &ThreshContext<'_>,
    mode: usize,
    state: &mut ThreshState,
    acc: ThreshAccum,
    sign: f64,
) -> f64 {
    if mode == ctx.n_modes {
        return acc.leaf_value(sign);
    }
    let exc = thresh_seq(ctx, mode + 1, state, acc, sign);
    let acc_inc = state.extend(ctx, mode, acc);
    state.active.push(mode);
    let inc = thresh_seq(ctx, mode + 1, state, acc_inc, -sign);
    state.active.pop();
    exc + inc
}

fn thresh_partial_rec(
    ctx: &ThreshContext<'_>,
    state: &mut ThreshStateMut<'_>,
    clicks: &[usize],
    idx: usize,
    acc: ThreshAccum,
    sign: f64,
) -> f64 {
    if idx == clicks.len() {
        return acc.leaf_value(sign);
    }
    let exc = thresh_partial_rec(ctx, state, clicks, idx + 1, acc, sign);
    let mode = clicks[idx];
    let acc_inc = state.extend(ctx, mode, acc);
    state.active.push(mode);
    let inc = thresh_partial_rec(ctx, state, clicks, idx + 1, acc_inc, -sign);
    state.active.pop();
    exc + inc
}

/// Evaluate `Σ_{Z ⊆ clicks} (−1)^{|Z|} P_vac(zeros ∪ Z)` starting from a
/// pre-factored Cholesky factor in `state` (used by the incremental threshold
/// GBS chain-rule sampler).
pub(crate) fn threshold_from_partial_cholesky(
    ctx: &ThreshContext<'_>,
    state: &mut ThreshStateMut<'_>,
    clicks: &[usize],
    acc: ThreshAccum,
) -> f64 {
    thresh_partial_rec(ctx, state, clicks, 0, acc, 1.0)
}

#[inline]
pub(crate) fn extend_cholesky_real_displaced(
    ctx: &ThreshContext<'_>,
    state: &mut ThreshStateMut<'_>,
    mode: usize,
    acc: ThreshAccum,
) -> ThreshAccum {
    let m_mat = ctx.m_mat;
    let mu = ctx.mu;
    let dim = ctx.dim;
    let l = &mut *state.l;
    let inv_diag = &mut *state.inv_diag;
    let w = &mut *state.w;
    let active = &state.active;

    let p = 2 * active.len();
    let m0 = 2 * mode;
    let m1 = m0 + 1;
    let row0 = p * dim;
    let row1 = (p + 1) * dim;

    let mut norm0 = 0.0;
    let mut norm1 = 0.0;
    let mut dot_w0 = 0.0;
    let mut dot_w1 = 0.0;
    for (ai, &am) in active.iter().enumerate() {
        let am2 = 2 * am;
        for off in 0..2 {
            let c = 2 * ai + off;
            let mut s0 = m_mat[m0 * dim + am2 + off];
            let mut s1 = m_mat[m1 * dim + am2 + off];
            let crow = c * dim;
            for k in 0..c {
                let lck = l[crow + k];
                s0 -= l[row0 + k] * lck;
                s1 -= l[row1 + k] * lck;
            }
            let inv_d = inv_diag[c];
            let v0 = s0 * inv_d;
            let v1 = s1 * inv_d;
            l[row0 + c] = v0;
            l[row1 + c] = v1;
            norm0 += v0 * v0;
            norm1 += v1 * v1;
            let wc = w[c];
            dot_w0 += v0 * wc;
            dot_w1 += v1 * wc;
        }
    }
    let d0 = (m_mat[m0 * dim + m0] - norm0).max(0.0).sqrt();
    let inv_d0 = 1.0 / d0;
    l[row0 + p] = d0;
    inv_diag[p] = inv_d0;
    let wp0 = (mu[m0] - dot_w0) * inv_d0;
    w[p] = wp0;

    let mut s = m_mat[m1 * dim + m0];
    for k in 0..p {
        s -= l[row1 + k] * l[row0 + k];
    }
    let l10 = s * inv_d0;
    l[row1 + p] = l10;
    norm1 += l10 * l10;
    dot_w1 += l10 * wp0;
    let d1 = (m_mat[m1 * dim + m1] - norm1).max(0.0).sqrt();
    let inv_d1 = 1.0 / d1;
    l[row1 + p + 1] = d1;
    inv_diag[p + 1] = inv_d1;
    let wp1 = (mu[m1] - dot_w1) * inv_d1;
    w[p + 1] = wp1;

    ThreshAccum {
        inv_det: acc.inv_det * (inv_d0 * inv_d1),
        quad: acc.quad + wp0 * wp0 + wp1 * wp1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    #[test]
    fn torontonian_matches_general_formula() {
        let mut rng = StdRng::seed_from_u64(123);
        for n_modes in [1, 2, 3, 4] {
            let dim = 2 * n_modes;
            // Make a random Hermitian PD matrix M = A^H A + 0.5 I, then O = I - M.
            let mut g = Mat::<C64>::zeros(dim, dim);
            for i in 0..dim {
                for j in 0..dim {
                    g[(i, j)] = c(rng.random_range(-0.4..0.4), rng.random_range(-0.4..0.4));
                }
            }
            let m_herm = g.adjoint() * &g;
            let mut o_complex = vec![c(0.0, 0.0); dim * dim];
            let mut o_real = vec![c(0.0, 0.0); dim * dim];
            for i in 0..dim {
                for j in 0..dim {
                    let mij = m_herm[(i, j)] + if i == j { c(0.5, 0.0) } else { c(0.0, 0.0) };
                    let oij = if i == j { c(1.0, 0.0) - mij } else { -mij };
                    o_complex[i * dim + j] = oij;
                    o_real[i * dim + j] = c(oij.re, 0.0);
                }
            }
            // Compare fast Hermitian / real Cholesky path against general LU fallback.
            for o in [&o_complex, &o_real] {
                let got = torontonian(o, n_modes).unwrap();
                // Permute M = I - O to interleaved for tor_general.
                let perm = |p: usize| {
                    if p.is_multiple_of(2) {
                        p / 2
                    } else {
                        n_modes + p / 2
                    }
                };
                let mut m_inter = vec![c(0.0, 0.0); dim * dim];
                for i in 0..dim {
                    for j in 0..dim {
                        let v = -o[perm(i) * dim + perm(j)];
                        m_inter[i * dim + j] = if i == j { v + c(1.0, 0.0) } else { v };
                    }
                }
                let want = tor_general(&m_inter, n_modes);
                assert!(
                    (got - want).norm() < 1e-10,
                    "tor n={n_modes}: got {got}, want {want}"
                );
            }
        }
    }
}
