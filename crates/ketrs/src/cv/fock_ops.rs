//! Fast Fock-basis gate matrix builders using Miatto–Quesada recurrences and
//! cached padded quadrature eigendecompositions.
//!
//! Conventions match [`crate::cv`] (Strawberry Fields, ħ = 2):
//! `x̂ = a + a†`, `p̂ = −i(a − a†)`.

use super::fixed_n::{build_two_mode_blocks, build_two_mode_blocks_into};
use super::state::coherent_amplitudes_into_with_inv_sqrt;
use faer::{Mat, Side};
use num_complex::Complex64 as C64;
use rand::{Rng, RngCore};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Extra Fock levels used when exponentiating quadrature polynomials
/// (`P(s)`, `V(γ)`, `CX(s)`, `CZ(s)`) so truncation only distorts levels far
/// above `cutoff`.
const QUAD_PAD: usize = 60;

/// Precompute `sqrt(k)` and `1 / sqrt(k)` (with `inv_sqrt[0] = 0.0`) for `k = 0..=d`.
pub(crate) fn fock_sqrt_tables(d: usize) -> (Vec<f64>, Vec<f64>) {
    let sqrt_t: Vec<f64> = (0..=d).map(|k| (k as f64).sqrt()).collect();
    let inv_sqrt: Vec<f64> = (0..=d)
        .map(|k| if k == 0 { 0.0 } else { 1.0 / sqrt_t[k] })
        .collect();
    (sqrt_t, inv_sqrt)
}

/// Fill `mat` (`d × d`, row-major) with the displacement matrix
/// `D(α)_{n, k} = ⟨n|D(α)|k⟩` using precomputed `sqrt_t` and `inv_sqrt` tables
/// of length at least `d + 1`.
pub(crate) fn displacement_matrix_into(
    alpha: C64,
    d: usize,
    mat: &mut [C64],
    sqrt_t: &[f64],
    inv_sqrt: &[f64],
) {
    debug_assert!(mat.len() >= d * d);
    debug_assert!(sqrt_t.len() > d && inv_sqrt.len() > d);
    if d == 0 {
        return;
    }

    mat[0] = C64::new((-0.5 * alpha.norm_sqr()).exp(), 0.0);
    // Top row: D_{0, k} = (-α* / √k) D_{0, k-1}.
    let neg_conj = -alpha.conj();
    for k in 1..d {
        mat[k] = mat[k - 1] * neg_conj * inv_sqrt[k];
    }
    // Remaining rows: D_{n, 0} = (α / √n) D_{n-1, 0},
    // D_{n, k} = √(k/n) D_{n-1, k-1} + (α / √n) D_{n-1, k}.
    for (n, &inv_n) in inv_sqrt.iter().enumerate().take(d).skip(1) {
        let a_n = alpha * inv_n;
        let prev = (n - 1) * d;
        let row = n * d;
        mat[row] = mat[prev] * a_n;
        for k in 1..d {
            mat[row + k] = mat[prev + k - 1] * (sqrt_t[k] * inv_n) + mat[prev + k] * a_n;
        }
    }
}

/// Single-mode displacement matrix `D(α)_{n, k} = ⟨n|D(α)|k⟩` (`d × d`,
/// row-major) by the exact `O(d²)` Miatto–Quesada recurrence:
///
/// `D_{n, k} = √(k/n) D_{n-1, k-1} + (α / √n) D_{n-1, k}`.
pub(crate) fn displacement_matrix(alpha: C64, d: usize) -> Vec<C64> {
    let mut mat = vec![C64::new(0.0, 0.0); d * d];
    if d == 0 {
        return mat;
    }
    let (sqrt_t, inv_sqrt) = fock_sqrt_tables(d);
    displacement_matrix_into(alpha, d, &mut mat, &sqrt_t, &inv_sqrt);
    mat
}

/// Fill `mat` (`d × d`, row-major) with the squeezing matrix
/// `S(r e^{iφ})_{n, k} = ⟨n|S(z)|k⟩` using precomputed `sqrt_t` and `inv_sqrt`
/// tables of length at least `d + 1`.
pub(crate) fn squeezing_matrix_into(
    r: f64,
    phi: f64,
    d: usize,
    mat: &mut [C64],
    sqrt_t: &[f64],
    inv_sqrt: &[f64],
) {
    debug_assert!(mat.len() >= d * d);
    debug_assert!(sqrt_t.len() > d && inv_sqrt.len() > d);
    if d == 0 {
        return;
    }
    mat[..d * d].fill(C64::new(0.0, 0.0));

    let inv_ch = 1.0 / r.cosh();
    let th = r.tanh();
    let ratio_down = -C64::from_polar(th, phi); // -e^{iφ} tanh r
    let ratio_right = C64::from_polar(th, -phi); // +e^{-iφ} tanh r

    mat[0] = C64::new(inv_ch.sqrt(), 0.0);
    // Top row: only even k nonzero.
    for k in (2..d).step_by(2) {
        mat[k] = mat[k - 2] * ratio_right * (sqrt_t[k - 1] * inv_sqrt[k]);
    }
    // Row 1: S_{1, k} = (√k / cosh r) S_{0, k-1} (only odd k nonzero).
    if d > 1 {
        for k in (1..d).step_by(2) {
            mat[d + k] = mat[k - 1] * (sqrt_t[k] * inv_ch);
        }
    }
    // Rows n >= 2: only k with (n + k) even nonzero.
    for n in 2..d {
        let c1 = inv_sqrt[n] * inv_ch;
        let c2 = ratio_down * (sqrt_t[n - 1] * inv_sqrt[n]);
        let row = n * d;
        let prev1 = (n - 1) * d;
        let prev2 = (n - 2) * d;
        let k_start = n % 2;
        if k_start == 0 {
            mat[row] = mat[prev2] * c2;
        }
        let mut k = if k_start == 0 { 2 } else { 1 };
        while k < d {
            mat[row + k] = mat[prev1 + k - 1] * (sqrt_t[k] * c1) + mat[prev2 + k] * c2;
            k += 2;
        }
    }
}

/// Single-mode squeezing matrix `S(r e^{iφ})_{n, k} = ⟨n|S(z)|k⟩` (`d × d`,
/// row-major) by the exact `O(d²)` checkerboard-sparse recurrence:
///
/// `S_{n, k} = (√k / (√n cosh r)) S_{n-1, k-1} − e^{iφ} tanh r √((n−1)/n) S_{n-2, k}`.
pub(crate) fn squeezing_matrix(r: f64, phi: f64, d: usize) -> Vec<C64> {
    let mut mat = vec![C64::new(0.0, 0.0); d * d];
    if d == 0 {
        return mat;
    }
    let (sqrt_t, inv_sqrt) = fock_sqrt_tables(d);
    squeezing_matrix_into(r, phi, d, &mut mat, &sqrt_t, &inv_sqrt);
    mat
}

/// Extract the even (`d_even × d_even`) and odd (`d_odd × d_odd`) parity
/// subblocks of the checkerboard-sparse squeezing matrix `S(r e^{iφ})`.
pub(crate) fn squeezing_parity_blocks(r: f64, phi: f64, d: usize) -> (Vec<C64>, Vec<C64>) {
    let full = squeezing_matrix(r, phi, d);
    let d_even = d.div_ceil(2);
    let d_odd = d / 2;
    let mut u_even = vec![C64::new(0.0, 0.0); d_even * d_even];
    let mut u_odd = vec![C64::new(0.0, 0.0); d_odd * d_odd];
    for r_i in 0..d_even {
        let src_row = (2 * r_i) * d;
        let dst_row = r_i * d_even;
        for c_i in 0..d_even {
            u_even[dst_row + c_i] = full[src_row + 2 * c_i];
        }
    }
    for r_i in 0..d_odd {
        let src_row = (2 * r_i + 1) * d;
        let dst_row = r_i * d_odd;
        for c_i in 0..d_odd {
            u_odd[dst_row + c_i] = full[src_row + 2 * c_i + 1];
        }
    }
    (u_even, u_odd)
}

/// Fill pre-allocated `blocks` with photon-number-conserving `(s + 1) × (s + 1)`
/// blocks for `BS(θ, φ)` up to `s = 2 * (d - 1)`.
pub(crate) fn beam_splitter_blocks_into(
    theta: f64,
    phi: f64,
    d: usize,
    blocks: &mut Vec<Vec<C64>>,
    sqrt_t: &[f64],
) {
    let t = C64::new(theta.cos(), 0.0);
    let r = C64::from_polar(theta.sin(), phi);
    let u2 = [t, -r.conj(), r, t];
    build_two_mode_blocks_into(&u2, 2 * d.saturating_sub(1), blocks, sqrt_t);
}

/// Photon-number-conserving `(s + 1) × (s + 1)` blocks for `BS(θ, φ)` up to
/// `s = 2 * (d - 1)`. Entry `[out_a * (s + 1) + in_a]` is
/// `⟨out_a, s - out_a | BS(θ, φ) | in_a, s - in_a⟩`.
pub(crate) fn beam_splitter_blocks(theta: f64, phi: f64, d: usize) -> Vec<Vec<C64>> {
    let t = C64::new(theta.cos(), 0.0);
    let r = C64::from_polar(theta.sin(), phi);
    let u2 = [t, -r.conj(), r, t];
    build_two_mode_blocks(&u2, 2 * d.saturating_sub(1))
}

/// Fill pre-allocated `blocks` with the `2d - 1` photon-difference-conserving
/// blocks for `S₂(r e^{iφ})` on cutoff `d`.
pub(crate) fn two_mode_squeezing_blocks_into(
    r: f64,
    phi: f64,
    d: usize,
    blocks: &mut Vec<Vec<C64>>,
    sqrt_t: &[f64],
    inv_sqrt: &[f64],
) {
    if d == 0 {
        blocks.clear();
        return;
    }
    let zero = C64::new(0.0, 0.0);
    let n_blocks = 2 * d - 1;
    if blocks.len() != n_blocks {
        blocks.clear();
        blocks.reserve(n_blocks);
        for diff in -(d as isize - 1)..=(d as isize - 1) {
            let len = d - diff.unsigned_abs();
            blocks.push(vec![zero; len * len]);
        }
    }

    let inv_ch = 1.0 / r.cosh();
    let th = r.tanh();
    let neg_z_th = -C64::from_polar(th, phi); // -e^{iφ} tanh r
    let pos_zc_th = C64::from_polar(th, -phi); // +e^{-iφ} tanh r

    for (blk_idx, diff) in (-(d as isize - 1)..=(d as isize - 1)).enumerate() {
        let abs_d = diff.unsigned_abs();
        let len = d - abs_d;
        let oa = diff.max(0) as usize;
        let ob = (-diff).max(0) as usize;

        if blk_idx == 0 {
            let blk = &mut blocks[0];
            blk[0] = C64::new(inv_ch.powi((1 + abs_d) as i32), 0.0);
            for inp in 1..len {
                blk[inp] = blk[inp - 1] * pos_zc_th * (sqrt_t[inp + abs_d] * inv_sqrt[inp]);
            }
            continue;
        }

        let (head, tail) = blocks.split_at_mut(blk_idx);
        let prev_blk = &head[blk_idx - 1];
        let blk = &mut tail[0];

        blk[0] = C64::new(inv_ch.powi((1 + abs_d) as i32), 0.0);
        for inp in 1..len {
            blk[inp] = blk[inp - 1] * pos_zc_th * (sqrt_t[inp + abs_d] * inv_sqrt[inp]);
        }

        if len > 1 {
            let prev_diff = diff - 1;
            let prev_abs = prev_diff.unsigned_abs();
            let prev_len = d - prev_abs;
            let prev_oa = prev_diff.max(0) as usize;

            for out in 1..len {
                let ma = out + oa;
                let mb = out + ob;
                let c_prev = inv_sqrt[ma] * inv_ch;
                let c_same = neg_z_th * (sqrt_t[mb] * inv_sqrt[ma]);
                let row = out * len;
                let same_prev_row = (out - 1) * len;
                let prev_row = (ma - 1 - prev_oa) * prev_len;

                for inp in 0..len {
                    let na = inp + oa;
                    let mut val = blk[same_prev_row + inp] * c_same;
                    if na > 0 {
                        let prev_col = na - 1 - prev_oa;
                        val += prev_blk[prev_row + prev_col] * (sqrt_t[na] * c_prev);
                    }
                    blk[row + inp] = val;
                }
            }
        }
    }
}

/// Photon-difference-conserving blocks for two-mode squeezing `S₂(r e^{iφ})`
/// on cutoff `d`.
///
/// Returns `2d - 1` blocks indexed by `idx = (diff + d - 1) as usize` for
/// `diff = n_a - n_b ∈ [-(d - 1), d - 1]`. Block `diff` has size `len × len`
/// where `len = d - |diff|`, and entry `[out * len + inp]` is
/// `⟨out + oa, out + ob | S₂(z) | inp + oa, inp + ob⟩` with
/// `oa = max(diff, 0)`, `ob = max(-diff, 0)`.
pub(crate) fn two_mode_squeezing_blocks(r: f64, phi: f64, d: usize) -> Vec<Vec<C64>> {
    if d == 0 {
        return Vec::new();
    }
    let (sqrt_t, inv_sqrt) = fock_sqrt_tables(d);
    let mut blocks = Vec::new();
    two_mode_squeezing_blocks_into(r, phi, d, &mut blocks, &sqrt_t, &inv_sqrt);
    blocks
}

// ---------------------------------------------------------------------------
// Cached padded quadrature eigenbases for P(s), V(γ), CX(s), CZ(s)
// ---------------------------------------------------------------------------

pub(crate) struct QuadEigen {
    pub(crate) big: usize,
    /// Eigenvalues of `x̂ = a + a†` on `big` levels (real).
    pub(crate) evals: Vec<f64>,
    /// Top `d` rows of `x̂` eigenvectors (`d × big`, row-major, real).
    pub(crate) vx: Vec<f64>,
    /// Top `d` rows of `p̂` eigenvectors (`d × big`, row-major, complex:
    /// `p̂ = R(−π/2)† x̂ R(−π/2)` => `vp[n, k] = i^n * vx[n, k]`!).
    pub(crate) vp: Vec<C64>,
}

fn quad_eigen_cache() -> &'static Mutex<HashMap<usize, Arc<QuadEigen>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<QuadEigen>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn cached_quad_eigen(d: usize) -> Arc<QuadEigen> {
    if let Some(entry) = quad_eigen_cache().lock().unwrap().get(&d) {
        return Arc::clone(entry);
    }
    let big = d + QUAD_PAD;
    // Build real symmetric tridiagonal matrix for x̂ = a + a†.
    // Compute outside the cache lock because `self_adjoint_eigen` may use
    // rayon internally, which would deadlock if rayon workers block on the
    // mutex.
    let x = Mat::from_fn(big, big, |i, j| {
        if j == i + 1 {
            (j as f64).sqrt()
        } else if i == j + 1 {
            (i as f64).sqrt()
        } else {
            0.0
        }
    });
    let eig = x
        .self_adjoint_eigen(Side::Lower)
        .expect("tridiagonal x̂ eigensolver converges");
    let u = eig.U();
    let s = eig.S().column_vector();
    let evals: Vec<f64> = (0..big).map(|k| s[k]).collect();
    let mut vx = vec![0.0; d * big];
    let mut vp = vec![C64::new(0.0, 0.0); d * big];
    // Since R(π/2) x̂ R(-π/2) = p̂ with R(φ)|n⟩ = e^{iφn}|n⟩,
    // each x̂ eigenvector maps to a p̂ eigenvector via vp[n, k] = i^n * vx[n, k].
    let i_pows = [
        C64::new(1.0, 0.0),
        C64::new(0.0, 1.0),
        C64::new(-1.0, 0.0),
        C64::new(0.0, -1.0),
    ];
    for n in 0..d {
        let ph = i_pows[n % 4];
        for k in 0..big {
            let v = u[(n, k)];
            vx[n * big + k] = v;
            vp[n * big + k] = ph * v;
        }
    }
    let arc = Arc::new(QuadEigen { big, evals, vx, vp });
    let mut map = quad_eigen_cache().lock().unwrap();
    Arc::clone(map.entry(d).or_insert(arc))
}

/// Fill `out` (`d × d`, row-major) with `P(s) = exp(i s x̂² / 4)` using
/// precomputed `qe` and caller-owned `phases` scratch (`phases.len() >= qe.big`).
pub(crate) fn quadratic_phase_matrix_into(
    qe: &QuadEigen,
    s: f64,
    d: usize,
    phases: &mut [C64],
    out: &mut [C64],
) {
    for (p, &l) in phases[..qe.big].iter_mut().zip(&qe.evals) {
        *p = C64::from_polar(1.0, 0.25 * s * l * l);
    }
    x_diagonal_gate_into(qe, d, &phases[..qe.big], out);
}

/// Fill `out` (`d × d`, row-major) with `V(γ) = exp(i γ x̂³ / 6)` using
/// precomputed `qe` and caller-owned `phases` scratch (`phases.len() >= qe.big`).
pub(crate) fn cubic_phase_matrix_into(
    qe: &QuadEigen,
    gamma: f64,
    d: usize,
    phases: &mut [C64],
    out: &mut [C64],
) {
    for (p, &l) in phases[..qe.big].iter_mut().zip(&qe.evals) {
        *p = C64::from_polar(1.0, gamma * l * l * l / 6.0);
    }
    x_diagonal_gate_into(qe, d, &phases[..qe.big], out);
}

/// `P(s) = exp(i s x̂² / 4)` on `d` levels (`d × d`, row-major).
pub(crate) fn quadratic_phase_matrix(s: f64, d: usize) -> Vec<C64> {
    let qe = cached_quad_eigen(d);
    let mut phases = vec![C64::new(0.0, 0.0); qe.big];
    let mut out = vec![C64::new(0.0, 0.0); d * d];
    quadratic_phase_matrix_into(&qe, s, d, &mut phases, &mut out);
    out
}

/// `V(γ) = exp(i γ x̂³ / 6)` on `d` levels (`d × d`, row-major).
pub(crate) fn cubic_phase_matrix(gamma: f64, d: usize) -> Vec<C64> {
    let qe = cached_quad_eigen(d);
    let mut phases = vec![C64::new(0.0, 0.0); qe.big];
    let mut out = vec![C64::new(0.0, 0.0); d * d];
    cubic_phase_matrix_into(&qe, gamma, d, &mut phases, &mut out);
    out
}

fn x_diagonal_gate_into(qe: &QuadEigen, d: usize, phases: &[C64], out: &mut [C64]) {
    let big = qe.big;
    for i in 0..d {
        let ri = &qe.vx[i * big..(i + 1) * big];
        for j in i..d {
            let rj = &qe.vx[j * big..(j + 1) * big];
            let mut acc = C64::new(0.0, 0.0);
            for k in 0..big {
                acc += phases[k] * (ri[k] * rj[k]);
            }
            out[i * d + j] = acc;
            out[j * d + i] = acc;
        }
    }
}

/// `(2π)^{-1/4}` for Hermite-Gauss wavefunction normalisation (`ħ = 2`).
const HERMITE_NORM0: f64 = 0.6316187777460647;

/// Hermite-Gauss wavefunction values `ψ_n(q) = ⟨q|n⟩` for `n = 0..d` using
/// precomputed `sqrt_t` and `inv_sqrt` tables (`len > d`).
pub(crate) fn hermite_fock_wavefunctions_with_tables(
    q: f64,
    d: usize,
    out: &mut [f64],
    sqrt_t: &[f64],
    inv_sqrt: &[f64],
) {
    if d == 0 {
        return;
    }
    out[0] = HERMITE_NORM0 * (-0.25 * q * q).exp();
    if d == 1 {
        return;
    }
    out[1] = q * out[0];
    for n in 1..(d - 1) {
        out[n + 1] = (q * out[n] - sqrt_t[n] * out[n - 1]) * inv_sqrt[n + 1];
    }
}

/// Hermite-Gauss wavefunction values `ψ_n(q) = ⟨q|n⟩` for `n = 0..d` with
/// `ħ = 2` (so `x̂ = a + a†`, `ψ_0(q) = (2π)^{-1/4} exp(-q² / 4)`, and
/// `ψ_{n+1}(q) = (q ψ_n(q) − √n ψ_{n-1}(q)) / √(n + 1)`).
///
/// Verified: `∫ |ψ_0(q)|² dq = 1` and `⟨0|x̂|1⟩ = ∫ q ψ_0(q) ψ_1(q) dq = 1`.
pub(crate) fn hermite_fock_wavefunctions(q: f64, d: usize, out: &mut [f64]) {
    if d == 0 {
        return;
    }
    out[0] = HERMITE_NORM0 * (-0.25 * q * q).exp();
    if d == 1 {
        return;
    }
    out[1] = q * out[0];
    for n in 1..(d - 1) {
        let nf = n as f64;
        let np1 = (n + 1) as f64;
        out[n + 1] = (q * out[n] - nf.sqrt() * out[n - 1]) / np1.sqrt();
    }
}

/// Homodyne quadrature grid parameters `(q_max, n_grid, dq)` for cutoff `d`
/// (`ħ = 2`). Classical turning point of level `d` is `√(4d)`; margin `5.0`.
#[inline]
pub(crate) fn homodyne_grid_params(d: usize) -> (f64, usize, f64) {
    let q_max = (4.0 * (d as f64)).sqrt() + 5.0;
    let n_grid = (200 + 24 * d).min(2048);
    let dq = 2.0 * q_max / (n_grid as f64);
    (q_max, n_grid, dq)
}

#[inline]
fn homodyne_pdf_at(rho: &[C64], d: usize, psi: &[f64]) -> f64 {
    let mut pdf = 0.0;
    for n1 in 0..d {
        let p1 = psi[n1];
        let row = n1 * d;
        pdf += p1 * p1 * rho[row + n1].re;
        for n2 in (n1 + 1)..d {
            pdf += 2.0 * p1 * psi[n2] * rho[row + n2].re;
        }
    }
    pdf
}

/// Sample a homodyne quadrature outcome from a pre-rotated `d × d` reduced
/// density matrix `rho` using a precomputed `n_grid × d` Hermite-Gauss
/// wavefunction grid `psi_grid` and caller-owned `cdf` scratch.
pub(crate) fn sample_homodyne_from_rho_with_grid<R: RngCore + ?Sized>(
    rho: &[C64],
    d: usize,
    psi_grid: &[f64],
    cdf: &mut Vec<f64>,
    rng: &mut R,
) -> f64 {
    if d == 0 {
        return 0.0;
    }
    let (q_max, n_grid, dq) = homodyne_grid_params(d);
    cdf.clear();
    cdf.reserve(n_grid);
    let mut cum = 0.0;
    for g in 0..n_grid {
        let psi = &psi_grid[g * d..(g + 1) * d];
        cum += homodyne_pdf_at(rho, d, psi).max(0.0) * dq;
        cdf.push(cum);
    }
    let u = rng.random::<f64>() * cum;
    let idx = cdf.partition_point(|&c| c < u).min(n_grid - 1);
    let frac = rng.random::<f64>();
    -q_max + (idx as f64 + frac) * dq
}

/// Sample a homodyne outcome of `x̂ cos φ + p̂ sin φ` (`ħ = 2`) from a `d × d`
/// reduced density matrix `rho` on the unified `(200 + 24 * d).min(2048)` grid.
///
/// Pass `phi = 0.0` when the caller has already applied `R(−φ)` to the state
/// before tracing out `rho`.
pub(crate) fn sample_homodyne_from_rho<R: RngCore + ?Sized>(
    rho: &[C64],
    d: usize,
    phi: f64,
    rng: &mut R,
) -> f64 {
    if d == 0 {
        return 0.0;
    }
    let rotated;
    let rho_eff: &[C64] = if phi != 0.0 {
        let phases: Vec<C64> = (0..d)
            .map(|n| C64::from_polar(1.0, -phi * (n as f64)))
            .collect();
        let mut r = vec![C64::new(0.0, 0.0); d * d];
        for n1 in 0..d {
            let p1 = phases[n1];
            let row = n1 * d;
            r[row + n1] = rho[row + n1];
            for n2 in (n1 + 1)..d {
                let v = p1 * rho[row + n2] * phases[n2].conj();
                r[row + n2] = v;
                r[n2 * d + n1] = v.conj();
            }
        }
        rotated = r;
        &rotated
    } else {
        rho
    };

    let (q_max, n_grid, dq) = homodyne_grid_params(d);
    let (sqrt_t, inv_sqrt) = fock_sqrt_tables(d);
    let mut psi = vec![0.0f64; d];
    let mut cdf = Vec::with_capacity(n_grid);
    let mut cum = 0.0;
    for g in 0..n_grid {
        let q = -q_max + (g as f64 + 0.5) * dq;
        hermite_fock_wavefunctions_with_tables(q, d, &mut psi, &sqrt_t, &inv_sqrt);
        cum += homodyne_pdf_at(rho_eff, d, &psi).max(0.0) * dq;
        cdf.push(cum);
    }
    let u = rng.random::<f64>() * cum;
    let idx = cdf.partition_point(|&c| c < u).min(n_grid - 1);
    let frac = rng.random::<f64>();
    -q_max + (idx as f64 + frac) * dq
}

/// Sample a heterodyne outcome `α` from a `d × d` reduced density matrix `rho`
/// on the `80 × 80` Husimi Q-function grid centred at `⟨a⟩`, reusing
/// caller-owned `coh` / `cdf` scratch and precomputed `inv_sqrt` table.
pub(crate) fn sample_heterodyne_from_rho_with_scratch<R: RngCore + ?Sized>(
    rho: &[C64],
    d: usize,
    inv_sqrt: &[f64],
    coh: &mut Vec<C64>,
    cdf: &mut Vec<f64>,
    rng: &mut R,
) -> C64 {
    if d == 0 {
        return C64::new(0.0, 0.0);
    }
    let mean_n: f64 = (0..d).map(|n| (n as f64) * rho[n * d + n].re).sum();
    let mean_a: C64 = (1..d)
        .map(|n| rho[n * d + (n - 1)] * (n as f64).sqrt())
        .sum();
    let rad = (mean_n + (d as f64)).sqrt() + 4.0;
    let n_side = 80usize;
    let step = 2.0 * rad / (n_side as f64);

    coh.resize(d, C64::new(0.0, 0.0));
    cdf.clear();
    cdf.reserve(n_side * n_side);
    let mut cum = 0.0;
    for ix in 0..n_side {
        let re = mean_a.re - rad + (ix as f64 + 0.5) * step;
        for iy in 0..n_side {
            let im = mean_a.im - rad + (iy as f64 + 0.5) * step;
            let alpha = C64::new(re, im);
            coherent_amplitudes_into_with_inv_sqrt(alpha, coh, inv_sqrt);
            let mut val = 0.0;
            for n1 in 0..d {
                let c1 = coh[n1].conj();
                let row = n1 * d;
                val += (c1 * coh[n1]).re * rho[row + n1].re;
                for n2 in (n1 + 1)..d {
                    val += 2.0 * (c1 * rho[row + n2] * coh[n2]).re;
                }
            }
            cum += val.max(0.0);
            cdf.push(cum);
        }
    }
    let u = rng.random::<f64>() * cum;
    let cell = cdf.partition_point(|&c| c < u).min(n_side * n_side - 1);
    let ix = cell / n_side;
    let iy = cell % n_side;
    let re = mean_a.re - rad + (ix as f64 + rng.random::<f64>()) * step;
    let im = mean_a.im - rad + (iy as f64 + rng.random::<f64>()) * step;
    C64::new(re, im)
}

/// Sample a heterodyne outcome `α` from a `d × d` reduced density matrix `rho`
/// on the `80 × 80` Husimi Q-function grid centred at `⟨a⟩`.
pub(crate) fn sample_heterodyne_from_rho<R: RngCore + ?Sized>(
    rho: &[C64],
    d: usize,
    rng: &mut R,
) -> C64 {
    if d == 0 {
        return C64::new(0.0, 0.0);
    }
    let (_, inv_sqrt) = fock_sqrt_tables(d);
    let mut coh = vec![C64::new(0.0, 0.0); d];
    let mut cdf = Vec::new();
    sample_heterodyne_from_rho_with_scratch(rho, d, &inv_sqrt, &mut coh, &mut cdf, rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::ModeCircuit;
    use crate::cv::reference::FockReference;

    #[test]
    fn recurrence_gates_match_reference() {
        let d = 14;
        // Displacement
        let mut c = ModeCircuit::new(1);
        c.displace(0.6, 0.9, 0);
        let rf = FockReference::run(&c, d).unwrap();
        let dm = displacement_matrix(C64::from_polar(0.6, 0.9), d);
        for n in 0..d {
            assert!((dm[n * d] - rf.amplitude(&[n])).norm() < 1e-11);
        }

        // Squeezing
        let mut c = ModeCircuit::new(1);
        c.squeeze(0.45, -0.7, 0);
        let rf = FockReference::run(&c, d).unwrap();
        let sm = squeezing_matrix(0.45, -0.7, d);
        for n in 0..d {
            assert!((sm[n * d] - rf.amplitude(&[n])).norm() < 1e-11);
        }

        // Two-mode squeezing from |1, 0⟩ and |1, 1⟩
        let d2 = 10;
        let blocks = two_mode_squeezing_blocks(0.4, 0.8, d2);
        for (ia, ib) in [(0, 0), (1, 0), (0, 2), (1, 1), (2, 1)] {
            let mut c = ModeCircuit::new(2);
            c.set_input(0, crate::cv::ModeState::Fock(ia)).unwrap();
            c.set_input(1, crate::cv::ModeState::Fock(ib)).unwrap();
            c.two_mode_squeeze(0.4, 0.8, 0, 1);
            let rf = FockReference::run(&c, d2).unwrap();
            let diff = ia as isize - ib as isize;
            let idx = (diff + d2 as isize - 1) as usize;
            let oa = diff.max(0) as usize;
            let ob = (-diff).max(0) as usize;
            let len = d2 - diff.unsigned_abs();
            let inp = ia - oa;
            let blk = &blocks[idx];
            for out in 0..len {
                let got = blk[out * len + inp];
                let want = rf.amplitude(&[out + oa, out + ob]);
                assert!(
                    (got - want).norm() < 1e-10,
                    "S2 ({ia},{ib})->({},{}) diff={diff}: {got} vs {want}",
                    out + oa,
                    out + ob
                );
            }
        }
    }
}
