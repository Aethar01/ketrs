//! Exact boson sampling via Clifford & Clifford (2018 / 2020 Algorithm B) with
//! repeated-multiplicity mixed-radix Gray-code Glynn permanents, reusable
//! [`BosonSampler`], exact lossy sub-unitary dilation, classical
//! distinguishable-photon sampling, and Rust-side `min_photons` postselection.
//!
//! Complexity per indistinguishable sample for `N` photons in `m` modes:
//! `O(N 2^N + m N²)` in the collision-free worst case, dropping to
//! `O(∏ (r_i + 1))` when output modes or input modes have repeated photon
//! multiplicities `r_i`.

use crate::error::Error;
use faer::{Mat, Side};
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Minimum matrix size `n` for parallelising a single permanent over Gray-code chunks.
const PERM_PAR_MIN_N: usize = 16;

/// Minimum Gray-code half-grid size to parallelise a single step's permanent pass.
const GRID_PAR_MIN_STEPS: usize = 1 << 14;

/// Maximum Gray-code half-grid steps accepted before rejecting as computationally infeasible.
const MAX_GLYNN_GRID_STEPS: u128 = 1u128 << 56;

/// Relative amplitude-noise threshold (`f64::EPSILON * max_l1 > GLYNN_CANCEL_TOL * sqrt(sum_w)`)
/// beyond which catastrophic cancellation in compressed Glynn permanents returns `Err`.
/// Empirically accepts generalized HOM up to `n = 30` per mode (`ratio ≈ 6e-4`)
/// while rejecting `n >= 34` (`ratio >= 4e-2`) before parity corruption appears.
const GLYNN_CANCEL_TOL: f64 = 1e-3;

/// Minimum shot count for parallelising independent boson samples across threads.
const SAMPLE_PAR_MIN_SHOTS: usize = 4;

/// Tolerance for treating `U†U` as strictly unitary (`‖U†U − I‖_∞ ≤ tol`).
const UNITARY_TOL: f64 = 1e-9;

/// Tolerance for largest singular value squared of a physical contraction (`U†U ≼ I`).
const CONTRACTION_TOL: f64 = 1e-7;

/// Eigenvalue threshold for keeping a non-uniform loss dilation row in `I − Ũ†Ũ`.
const LOSS_ROW_TOL: f64 = 1e-12;

/// Options controlling [`BosonSampler::sample_with_options`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BosonSampleOptions {
    /// Per-photon input loss probability `∈ [0, 1]` before entering the
    /// interferometer (default `0.0`).
    pub input_loss: f64,
    /// Per-photon detector efficiency `∈ [0, 1]` at the output (default `1.0`).
    pub detector_efficiency: f64,
    /// If `true`, sample classical distinguishable photons in `O(N log m)` per
    /// shot instead of indistinguishable bosons (default `false`).
    pub distinguishable: bool,
    /// Optional postselection requiring at least `min_photons` detected output
    /// photons per shot.
    pub min_photons: Option<usize>,
}

impl Default for BosonSampleOptions {
    fn default() -> Self {
        BosonSampleOptions {
            input_loss: 0.0,
            detector_efficiency: 1.0,
            distinguishable: false,
            min_photons: None,
        }
    }
}

/// Reusable boson sampler that validates and preprocesses an `m × m` unitary
/// or lossy sub-unitary (`U†U ≼ I`) linear-optical transfer matrix once across
/// repeated sampling calls.
///
/// Indistinguishable sampling evaluates double-precision Glynn permanents; for
/// very high per-mode photon multiplicities (typically `n ≳ 30` photons in a
/// single mode) floating-point cancellation is detected and reported as
/// [`Error::NotConverged`]—use [`super::FixedNFockState`] or
/// [`super::WindowSampler`] for small-mode high-multiplicity circuits.
#[derive(Clone, Debug)]
pub struct BosonSampler {
    n_modes: usize,
    is_unitary: bool,
    /// Largest singular value squared `η_max = λ_max(U†U) ∈ [0, 1]`, factored
    /// out as uniform input survival before the isometric transfer matrix `W`.
    eta_max: f64,
    /// Number of rows in the isometric matrix `W = [Ũ; D_thin]` (`m + r`).
    w_rows: usize,
    /// Row-major `(m + r) × m` isometry `W` satisfying `W†W = I_m` (empty when
    /// `eta_max == 0`).
    w_mat: Vec<C64>,
    /// Per-input-mode survival probability `Σ_{i<m} |U[i, j]|²` in `[0, 1]`.
    col_survival: Vec<f64>,
    /// Lazily populated per-input-mode cumulative distribution of `|Ũ[i, j]|²`
    /// (`m` entries per column) for `O(N log m)` distinguishable sampling.
    col_cdfs: OnceLock<Vec<Vec<f64>>>,
}

impl BosonSampler {
    /// Validate an `n_modes × n_modes` row-major complex transfer matrix
    /// (`U†U ≼ I`) and build a reusable sampler.
    ///
    /// Unitary matrices (`U†U = I`) and uniformly lossy matrices
    /// (`U†U = η I`) require zero extra environment rows; non-uniformly lossy
    /// sub-unitaries (`U†U ≼ I`) are dilated automatically via the thin
    /// Hermitian square root of `I − Ũ†Ũ`.
    pub fn new(matrix: &[C64], n_modes: usize) -> Result<Self, Error> {
        let m = n_modes;
        if m == 0 {
            return Err(Error::InvalidArgument(
                "boson_sample requires at least one mode".into(),
            ));
        }
        if matrix.len() != m * m {
            return Err(Error::InvalidArgument(format!(
                "unitary on {m} modes needs {} entries, got {}",
                m * m,
                matrix.len()
            )));
        }
        if !matrix.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return Err(Error::InvalidArgument(
                "boson_sample matrix entries must be finite".into(),
            ));
        }

        // Compute Gram matrix G = U† U (faer GEMM for m >= 16, direct loop for small m).
        let mut g_flat = vec![C64::new(0.0, 0.0); m * m];
        if m >= 16 {
            let u_mat = Mat::from_fn(m, m, |r, c| matrix[r * m + c]);
            let g = u_mat.adjoint() * &u_mat;
            for i in 0..m {
                for j in 0..m {
                    g_flat[i * m + j] = g[(i, j)];
                }
            }
        } else {
            for r in 0..m {
                let row = &matrix[r * m..(r + 1) * m];
                for i in 0..m {
                    let ui = row[i].conj();
                    let g_row = &mut g_flat[i * m..(i + 1) * m];
                    for (dst, &uj) in g_row.iter_mut().zip(row) {
                        *dst += ui * uj;
                    }
                }
            }
        }

        let mut max_unitary_err = 0.0f64;
        for i in 0..m {
            for j in 0..m {
                let want = if i == j {
                    C64::new(1.0, 0.0)
                } else {
                    C64::new(0.0, 0.0)
                };
                let err = (g_flat[i * m + j] - want).norm();
                if !err.is_finite() {
                    return Err(Error::InvalidArgument(
                        "boson_sample matrix Gram product is not finite".into(),
                    ));
                }
                if err > max_unitary_err {
                    max_unitary_err = err;
                }
            }
        }

        let (is_unitary, eta_max, w_rows, w_mat) = if max_unitary_err <= UNITARY_TOL {
            (true, 1.0, m, matrix.to_vec())
        } else {
            // Check contraction U†U ≼ I via Hermitian eigendecomposition of G.
            let g_herm = Mat::from_fn(m, m, |r, c| {
                if r == c {
                    C64::new(g_flat[r * m + r].re, 0.0)
                } else {
                    0.5 * (g_flat[r * m + c] + g_flat[c * m + r].conj())
                }
            });
            let eig = g_herm.self_adjoint_eigen(Side::Lower).map_err(|_| {
                Error::NotConverged("failed to eigendecompose U†U in BosonSampler".into())
            })?;
            let evals = eig.S().column_vector();
            let evecs = eig.U();
            let mut lambda_max = f64::NEG_INFINITY;
            for i in 0..m {
                let lam = evals[i].re;
                if !lam.is_finite() {
                    return Err(Error::InvalidArgument(
                        "boson_sample matrix eigenvalues are not finite".into(),
                    ));
                }
                if lam > lambda_max {
                    lambda_max = lam;
                }
            }
            if lambda_max > 1.0 + CONTRACTION_TOL {
                return Err(Error::InvalidArgument(format!(
                    "boson_sample matrix is not unitary or sub-unitary (max singular value squared {lambda_max:.6} > 1)"
                )));
            }
            if lambda_max <= 1e-15 {
                (false, 0.0, m, Vec::new())
            } else {
                let eta_max = lambda_max.min(1.0);
                let inv_sqrt_eta = 1.0 / eta_max.sqrt();
                let mut loss_rows: Vec<Vec<C64>> = Vec::new();
                for j in 0..m {
                    let lam = evals[j].re.max(0.0);
                    let rem = 1.0 - (lam / eta_max);
                    if rem > LOSS_ROW_TOL {
                        let s = rem.sqrt();
                        let mut row = Vec::with_capacity(m);
                        for c in 0..m {
                            row.push(evecs[(c, j)].conj() * s);
                        }
                        loss_rows.push(row);
                    }
                }
                let w_rows = m + loss_rows.len();
                let mut w_mat = Vec::with_capacity(w_rows * m);
                for &z in matrix {
                    w_mat.push(z * inv_sqrt_eta);
                }
                for row in loss_rows {
                    w_mat.extend_from_slice(&row);
                }
                (false, eta_max, w_rows, w_mat)
            }
        };

        // Precompute per-column survival probabilities; distinguishable CDFs are built lazily.
        let mut col_survival = vec![0.0f64; m];
        for j in 0..m {
            let mut sum = 0.0;
            for i in 0..m {
                sum += matrix[i * m + j].norm_sqr();
            }
            col_survival[j] = sum.clamp(0.0, 1.0);
        }

        Ok(BosonSampler {
            n_modes: m,
            is_unitary,
            eta_max,
            w_rows,
            w_mat,
            col_survival,
            col_cdfs: OnceLock::new(),
        })
    }

    /// Number of optical modes `m`.
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Whether the stored transfer matrix is strictly unitary (`U†U = I`).
    pub fn is_unitary(&self) -> bool {
        self.is_unitary
    }

    /// Largest singular value squared `η_max = λ_max(U†U) ∈ [0, 1]`.
    pub fn max_transmission(&self) -> f64 {
        self.eta_max
    }

    /// Draw `shots` exact boson-sampling output occupation vectors with default
    /// options (indistinguishable photons, no extra input/detector loss).
    pub fn sample<R: Rng + ?Sized>(
        &self,
        input: &[usize],
        shots: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<usize>>, Error> {
        self.sample_with_options(input, shots, &BosonSampleOptions::default(), rng)
    }

    /// Draw `shots` output occupation vectors using `options` (supporting extra
    /// `input_loss`, `detector_efficiency`, `distinguishable` classical
    /// sampling, and Rust-side `min_photons` postselection).
    pub fn sample_with_options<R: Rng + ?Sized>(
        &self,
        input: &[usize],
        shots: usize,
        options: &BosonSampleOptions,
        rng: &mut R,
    ) -> Result<Vec<Vec<usize>>, Error> {
        let m = self.n_modes;
        if input.len() != m {
            return Err(Error::InvalidArgument(format!(
                "input has {} modes, expected {m}",
                input.len()
            )));
        }
        if !(options.input_loss.is_finite() && (0.0..=1.0).contains(&options.input_loss)) {
            return Err(Error::InvalidArgument(format!(
                "input_loss must be finite and in [0, 1], got {}",
                options.input_loss
            )));
        }
        if !(options.detector_efficiency.is_finite()
            && (0.0..=1.0).contains(&options.detector_efficiency))
        {
            return Err(Error::InvalidArgument(format!(
                "detector_efficiency must be finite and in [0, 1], got {}",
                options.detector_efficiency
            )));
        }

        let total_n: usize = input.iter().try_fold(0usize, |acc, &c| {
            acc.checked_add(c)
                .ok_or_else(|| Error::InvalidArgument("total photon count overflows usize".into()))
        })?;
        let k_min = options.min_photons.unwrap_or(0);
        if k_min > total_n {
            return Err(Error::InvalidArgument(format!(
                "min_photons ({k_min}) exceeds total input photons ({total_n})"
            )));
        }

        // Uniform survival factor η_eff = (1 - input_loss) * detector_efficiency * eta_max.
        let eta_eff = ((1.0 - options.input_loss) * options.detector_efficiency * self.eta_max)
            .clamp(0.0, 1.0);

        let max_detectable: usize = if eta_eff <= 0.0 {
            0
        } else {
            input
                .iter()
                .enumerate()
                .filter(|&(j, _)| self.col_survival[j] > 1e-15)
                .map(|(_, &c)| c)
                .sum()
        };
        if k_min > max_detectable {
            return Err(Error::InvalidArgument(format!(
                "survival probability is zero: at most {max_detectable} photons can reach the detectors, but min_photons = {k_min}"
            )));
        }

        if shots == 0 {
            return Ok(Vec::new());
        }
        if total_n == 0 || eta_eff <= 0.0 {
            return Ok(vec![vec![0; m]; shots]);
        }

        // Expanded list of input modes (one entry per input photon).
        let mut in_modes = Vec::with_capacity(total_n);
        for (mode, &count) in input.iter().enumerate() {
            for _ in 0..count {
                in_modes.push(mode);
            }
        }

        // Precompute exact truncated Binomial CDF for K ~ Binomial(total_n, eta_eff) | K >= k_min.
        let trunc_cdf = if eta_eff < 1.0 {
            Some(truncated_binomial_cdf(total_n, eta_eff, k_min))
        } else {
            None
        };
        let has_nonuniform_loss = self.w_rows > m;

        let draw_one = |local_rng: &mut StdRng,
                        sc: &mut BosonShotScratch,
                        par_single: bool|
         -> Result<Vec<usize>, Error> {
            let max_tries = if k_min > 0 && has_nonuniform_loss {
                if options.distinguishable || total_n <= 10 {
                    20_000
                } else if total_n <= 16 {
                    2_000
                } else {
                    1_000
                }
            } else {
                1
            };

            for _attempt in 0..max_tries {
                // Draw surviving input count K >= k_min and uniformly select K photons.
                let k_surv = match &trunc_cdf {
                    Some(cdf) => k_min + sample_from_cdf(cdf, local_rng),
                    None => total_n,
                };
                if k_surv == 0 {
                    return Ok(vec![0; m]);
                }

                // Partial Fisher-Yates shuffle to choose & randomly permute `k_surv` photons.
                if k_surv < total_n {
                    for i in 0..k_surv {
                        let j = local_rng.random_range(i..total_n);
                        sc.perm_modes.swap(i, j);
                    }
                } else {
                    sc.perm_modes.shuffle(local_rng);
                }

                let (occ, detected) = if options.distinguishable {
                    self.sample_distinguishable_once(&sc.perm_modes[..k_surv], local_rng)
                } else {
                    self.sample_indistinguishable_once(k_surv, local_rng, sc, par_single)?
                };

                if detected >= k_min {
                    return Ok(occ);
                }
            }

            Err(Error::NotConverged(format!(
                "postselection min_photons={k_min} failed after {max_tries} attempts \
                 (estimated acceptance rate < {:.2e})",
                1.0 / (max_tries as f64)
            )))
        };

        if shots >= SAMPLE_PAR_MIN_SHOTS {
            let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
            seeds
                .into_par_iter()
                .map_init(
                    || BosonShotScratch::new(&in_modes, self.w_rows),
                    |sc, seed| {
                        let mut local_rng = StdRng::seed_from_u64(seed);
                        draw_one(&mut local_rng, sc, false)
                    },
                )
                .collect()
        } else {
            let mut sc = BosonShotScratch::new(&in_modes, self.w_rows);
            let mut out = Vec::with_capacity(shots);
            for _ in 0..shots {
                let mut local_rng = StdRng::seed_from_u64(rng.random());
                out.push(draw_one(&mut local_rng, &mut sc, true)?);
            }
            Ok(out)
        }
    }

    fn distinguishable_cdfs(&self) -> &[Vec<f64>] {
        self.col_cdfs.get_or_init(|| {
            let m = self.n_modes;
            let mut cdfs = vec![vec![0.0f64; m]; m];
            if self.eta_max > 0.0 && !self.w_mat.is_empty() {
                for (j, cdf_col) in cdfs.iter_mut().enumerate() {
                    let mut cum = 0.0;
                    for (i, slot) in cdf_col.iter_mut().enumerate() {
                        cum += self.w_mat[i * m + j].norm_sqr();
                        *slot = cum;
                    }
                }
            }
            cdfs
        })
    }

    /// Exact `O(N log m)` classical distinguishable-photon draw for surviving
    /// input modes `active_in`.
    fn sample_distinguishable_once(
        &self,
        active_in: &[usize],
        rng: &mut StdRng,
    ) -> (Vec<usize>, usize) {
        let m = self.n_modes;
        let cdfs = self.distinguishable_cdfs();
        let mut occ = vec![0usize; m];
        let mut detected = 0usize;
        let has_nonuniform = self.w_rows > m;
        for &in_m in active_in {
            let cdf = &cdfs[in_m];
            let max_p = cdf[m - 1];
            if has_nonuniform {
                let u = rng.random::<f64>();
                if u >= max_p {
                    continue; // lost to non-uniform loss channel
                }
                let out_m = cdf.partition_point(|&c| c <= u).min(m - 1);
                occ[out_m] += 1;
                detected += 1;
            } else {
                let u = rng.random::<f64>() * max_p;
                let out_m = cdf.partition_point(|&c| c <= u).min(m - 1);
                occ[out_m] += 1;
                detected += 1;
            }
        }
        (occ, detected)
    }

    /// Exact Clifford & Clifford (2020 Algorithm B) indistinguishable draw on
    /// the `(m + r) × m` isometry `self.w_mat` for permuted surviving input
    /// modes `sc.perm_modes[..n]`.
    fn sample_indistinguishable_once(
        &self,
        n: usize,
        rng: &mut StdRng,
        sc: &mut BosonShotScratch,
        par_single: bool,
    ) -> Result<(Vec<usize>, usize), Error> {
        let m = self.n_modes;

        sc.sampled_rows.clear();

        // Step k = 1: p_i = |W[i, active_in[0]]|².
        let c_first = sc.perm_modes[0];
        let mut total_w = 0.0;
        for (i, w_slot) in sc.weights.iter_mut().enumerate() {
            let w = self.w_mat[i * m + c_first].norm_sqr();
            *w_slot = w;
            total_w += w;
        }
        if !total_w.is_finite() || total_w <= 0.0 {
            return Err(Error::NotConverged(format!(
                "boson sampling step 1 produced invalid total weight {total_w}"
            )));
        }
        let r0 = pick_discrete(&sc.weights, total_w, rng);
        sc.sampled_rows.push(r0);

        // Track unique output rows & multiplicities incrementally across steps.
        sc.unique_rows.clear();
        sc.row_mults.clear();
        sc.unique_rows.push(r0);
        sc.row_mults.push(1);

        // Track unique input columns & multiplicities incrementally across steps.
        sc.unique_cols.clear();
        sc.col_mults.clear();
        sc.unique_cols.push(c_first);
        sc.col_mults.push(1);

        // Steps k = 2..=n.
        for k in 2..=n {
            let next_in_mode = sc.perm_modes[k - 1];
            if let Some(pos) = sc.unique_cols.iter().position(|&c| c == next_in_mode) {
                sc.col_mults[pos] += 1;
            } else {
                sc.unique_cols.push(next_in_mode);
                sc.col_mults.push(1);
            }

            let p = sc.unique_cols.len();
            if p == 1 {
                // All k input columns are identical -> rank-1 matrix!
                // Output distribution for step k is simply |W[i, col0]|².
                let c0 = sc.unique_cols[0];
                let mut sum_w = 0.0;
                for (i, w_slot) in sc.weights.iter_mut().enumerate() {
                    let w = self.w_mat[i * m + c0].norm_sqr();
                    *w_slot = w;
                    sum_w += w;
                }
                if !sum_w.is_finite() || sum_w <= 0.0 {
                    return Err(Error::NotConverged(format!(
                        "boson sampling step {k} produced invalid total weight {sum_w}"
                    )));
                }
                let rk = pick_discrete(&sc.weights, sum_w, rng);
                sc.sampled_rows.push(rk);
                if let Some(pos) = sc.unique_rows.iter().position(|&r| r == rk) {
                    sc.row_mults[pos] += 1;
                } else {
                    sc.unique_rows.push(rk);
                    sc.row_mults.push(1);
                }
                continue;
            }

            // Build compressed `q × p` matrix `u_sub` where `q = unique_rows.len()`
            // and `p = unique_cols.len()`.
            sc.u_sub.clear();
            for &rm in &sc.unique_rows {
                let row_off = rm * m;
                for &cm in &sc.unique_cols {
                    sc.u_sub.push(self.w_mat[row_off + cm]);
                }
            }

            // Compute unique Laplace cofactors `cofactors_unique[0..p]` and their
            // Glynn L1 magnitudes using whichever side has smaller mixed-radix cost.
            simultaneous_laplace_permanents_compressed(
                &CompressedSubmatrix {
                    data: &sc.u_sub,
                    row_mults: &sc.row_mults,
                    col_mults: &sc.col_mults,
                    order: k,
                },
                &mut sc.cofactors_unique[..p],
                &mut sc.cofactors_l1[..p],
                &mut sc.laplace,
                par_single,
            )?;

            // p_i ∝ |Σ_{u=0}^{p-1} m_u * W[i, unique_cols[u]] * cofactors_unique[u]|².
            let mut max_l1 = 0.0f64;
            for (u, &mult) in sc.col_mults.iter().enumerate() {
                let mf = mult as f64;
                sc.cofactors_unique[u] *= mf;
                let l1_scaled = sc.cofactors_l1[u] * mf;
                if !l1_scaled.is_finite() || l1_scaled > max_l1 {
                    max_l1 = l1_scaled;
                }
            }
            let mut sum_w = 0.0;
            for (i, w_slot) in sc.weights.iter_mut().enumerate() {
                let row_off = i * m;
                let mut amp = C64::new(0.0, 0.0);
                for (u, &cm) in sc.unique_cols.iter().enumerate() {
                    amp += self.w_mat[row_off + cm] * sc.cofactors_unique[u];
                }
                let w = amp.norm_sqr();
                *w_slot = w;
                sum_w += w;
            }
            if !sum_w.is_finite()
                || sum_w <= 0.0
                || !max_l1.is_finite()
                || (f64::EPSILON * max_l1) > GLYNN_CANCEL_TOL * sum_w.sqrt()
            {
                return Err(Error::NotConverged(format!(
                    "boson sampling permanent lost floating-point precision at step {k} \
                     (sum_w={sum_w:.3e}, max_l1={max_l1:.3e}); use FixedNFockState or \
                     WindowSampler for high per-mode photon multiplicities"
                )));
            }
            let rk = pick_discrete(&sc.weights, sum_w, rng);
            sc.sampled_rows.push(rk);
            if let Some(pos) = sc.unique_rows.iter().position(|&r| r == rk) {
                sc.row_mults[pos] += 1;
            } else {
                sc.unique_rows.push(rk);
                sc.row_mults.push(1);
            }
        }

        let mut occ = vec![0usize; m];
        let mut detected = 0usize;
        for &row in &sc.sampled_rows {
            if row < m {
                occ[row] += 1;
                detected += 1;
            }
        }
        Ok((occ, detected))
    }
}

/// Exact permanent of an `n × n` row-major complex matrix via Glynn's formula
/// with Gray-code column-sum updates (`O(n 2^{n-1})`).
pub fn permanent(matrix: &[C64], n: usize) -> Result<C64, Error> {
    if matrix.len() != n * n {
        return Err(Error::InvalidArgument(format!(
            "permanent expects {n}×{n} ({}) entries, got {}",
            n * n,
            matrix.len()
        )));
    }
    match n {
        0 => Ok(C64::new(1.0, 0.0)),
        1 => Ok(matrix[0]),
        2 => Ok(matrix[0] * matrix[3] + matrix[1] * matrix[2]),
        _ => Ok(glynn_permanent(matrix, n)),
    }
}

/// Draw `shots` exact boson-sampling output occupation vectors from an `m × m`
/// row-major unitary or lossy sub-unitary (`U†U ≼ I`) `unitary` and Fock input
/// `input` using Clifford & Clifford (2018 / 2020 Algorithm B) with
/// repeated-multiplicity Glynn Gray-code Laplace permanents.
///
/// For repeated sampling calls with the same matrix, construct a [`BosonSampler`]
/// once to avoid re-validating the matrix on every call.
pub fn boson_sample<R: Rng + ?Sized>(
    unitary: &[C64],
    input: &[usize],
    shots: usize,
    rng: &mut R,
) -> Result<Vec<Vec<usize>>, Error> {
    let sampler = BosonSampler::new(unitary, input.len())?;
    sampler.sample(input, shots, rng)
}

/// Reusable scratch buffers for Laplace permanent passes inside a shot.
#[derive(Default)]
struct LaplaceScratch {
    two_buf: Vec<C64>,
    s: Vec<C64>,
    prefix: Vec<C64>,
    pow_full: Vec<C64>,
    pow_m1: Vec<C64>,
    t_mat: Vec<C64>,
    t_row_mults: Vec<usize>,
    non_unit: Vec<usize>,
}

/// Per-thread reusable scratch buffers hoisted across shots in [`BosonSampler`].
struct BosonShotScratch {
    perm_modes: Vec<usize>,
    sampled_rows: Vec<usize>,
    weights: Vec<f64>,
    unique_rows: Vec<usize>,
    row_mults: Vec<usize>,
    unique_cols: Vec<usize>,
    col_mults: Vec<usize>,
    cofactors_unique: Vec<C64>,
    cofactors_l1: Vec<f64>,
    u_sub: Vec<C64>,
    laplace: LaplaceScratch,
}

impl BosonShotScratch {
    fn new(in_modes: &[usize], w_rows: usize) -> Self {
        let n = in_modes.len();
        BosonShotScratch {
            perm_modes: in_modes.to_vec(),
            sampled_rows: Vec::with_capacity(n),
            weights: vec![0.0f64; w_rows],
            unique_rows: Vec::with_capacity(n),
            row_mults: Vec::with_capacity(n),
            unique_cols: Vec::with_capacity(n),
            col_mults: Vec::with_capacity(n),
            cofactors_unique: vec![C64::new(0.0, 0.0); n],
            cofactors_l1: vec![0.0f64; n],
            u_sub: Vec::with_capacity(n * n),
            laplace: LaplaceScratch::default(),
        }
    }
}

fn glynn_permanent(a: &[C64], n: usize) -> C64 {
    // Glynn's formula: perm(A) = 2^{-(n-1)} Σ_{δ_0=+1, δ_1..δ_{n-1} ∈ {±1}} (∏ δ_r) ∏_c (Σ_r δ_r A_{r, c}).
    let n_bits = n - 1;
    let total: usize = 1usize << n_bits;

    let two_a_re: Vec<f64> = a.iter().map(|z| z.re * 2.0).collect();
    let two_a_im: Vec<f64> = a.iter().map(|z| z.im * 2.0).collect();

    let eval_range = |start: usize, end: usize| -> C64 {
        let mut s_re_stack = [0.0f64; 64];
        let mut s_im_stack = [0.0f64; 64];
        let mut s_re_vec;
        let mut s_im_vec;
        let (s_re, s_im): (&mut [f64], &mut [f64]) = if n <= 64 {
            (&mut s_re_stack[..n], &mut s_im_stack[..n])
        } else {
            s_re_vec = vec![0.0f64; n];
            s_im_vec = vec![0.0f64; n];
            (&mut s_re_vec[..], &mut s_im_vec[..])
        };

        let mut gray = start ^ (start >> 1);
        let mut sign = if (gray.count_ones() as usize).is_multiple_of(2) {
            1.0f64
        } else {
            -1.0f64
        };
        for j in 0..n {
            s_re[j] = a[j].re;
            s_im[j] = a[j].im;
        }
        for r in 1..n {
            let bit = (gray >> (r - 1)) & 1;
            let row = &a[r * n..(r + 1) * n];
            if bit == 0 {
                for j in 0..n {
                    s_re[j] += row[j].re;
                    s_im[j] += row[j].im;
                }
            } else {
                for j in 0..n {
                    s_re[j] -= row[j].re;
                    s_im[j] -= row[j].im;
                }
            }
        }

        // Initial step `start`.
        let mut pr = sign;
        let mut pi = 0.0f64;
        for j in 0..n {
            let sr = s_re[j];
            let si = s_im[j];
            let nr = pr * sr - pi * si;
            let ni = pr * si + pi * sr;
            pr = nr;
            pi = ni;
        }
        let mut acc_re = pr;
        let mut acc_im = pi;

        // Remaining steps: fuse Gray-code `s ±= two_a` update with `prod *= s[j]`.
        for next in (start + 1)..end {
            let bit_idx = next.trailing_zeros() as usize;
            gray ^= 1usize << bit_idx;
            sign = -sign;
            let base = (bit_idx + 1) * n;
            let row_re = &two_a_re[base..base + n];
            let row_im = &two_a_im[base..base + n];
            let mut pr = sign;
            let mut pi = 0.0f64;
            if (gray >> bit_idx) & 1 == 1 {
                for j in 0..n {
                    let sr = s_re[j] - row_re[j];
                    let si = s_im[j] - row_im[j];
                    s_re[j] = sr;
                    s_im[j] = si;
                    let nr = pr * sr - pi * si;
                    let ni = pr * si + pi * sr;
                    pr = nr;
                    pi = ni;
                }
            } else {
                for j in 0..n {
                    let sr = s_re[j] + row_re[j];
                    let si = s_im[j] + row_im[j];
                    s_re[j] = sr;
                    s_im[j] = si;
                    let nr = pr * sr - pi * si;
                    let ni = pr * si + pi * sr;
                    pr = nr;
                    pi = ni;
                }
            }
            acc_re += pr;
            acc_im += pi;
        }
        C64::new(acc_re, acc_im)
    };

    let sum = if n >= PERM_PAR_MIN_N {
        let n_chunks = (rayon::current_num_threads() * 4).max(8).min(total);
        let chunk_sz = total.div_ceil(n_chunks);
        (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * chunk_sz;
                let end = (start + chunk_sz).min(total);
                if start < end {
                    eval_range(start, end)
                } else {
                    C64::new(0.0, 0.0)
                }
            })
            .reduce(|| C64::new(0.0, 0.0), |x, y| x + y)
    } else {
        eval_range(0, total)
    };

    sum * 0.5f64.powi(n_bits as i32)
}

// ---------------------------------------------------------------------------
// Repeated-multiplicity mixed-radix Gray-code Glynn permanents (Algorithm B)
// ---------------------------------------------------------------------------

#[inline]
fn cpow_usize(mut base: C64, mut exp: usize) -> C64 {
    match exp {
        0 => C64::new(1.0, 0.0),
        1 => base,
        2 => base * base,
        3 => base * base * base,
        _ => {
            let mut acc = C64::new(1.0, 0.0);
            while exp > 0 {
                if exp & 1 == 1 {
                    acc *= base;
                }
                exp >>= 1;
                if exp > 0 {
                    base *= base;
                }
            }
            acc
        }
    }
}

/// Build Pascal binomial rows `binom[i][d] = C(mults[i], d)` as `f64`.
fn build_binom_tables(mults: &[usize]) -> Vec<Vec<f64>> {
    mults
        .iter()
        .map(|&r| {
            let mut row = vec![1.0f64; r + 1];
            for d in 1..=r {
                row[d] = row[d - 1] * ((r - d + 1) as f64) / (d as f64);
            }
            row
        })
        .collect()
}

/// Decode step index `step` into Guan (1998) mixed-radix reflected Gray-code
/// state `(a, d, dir)` for upper bounds `mults[0..q]` (radices `mults[i] + 1`).
fn decode_mixed_gray(mut step: usize, mults: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<isize>) {
    let q = mults.len();
    let mut a = vec![0usize; q];
    for i in 0..q {
        let rad = mults[i] + 1;
        a[i] = step % rad;
        step /= rad;
    }
    let mut d = vec![0usize; q];
    let mut dir = vec![1isize; q];
    let mut higher_parity = 0usize;
    for i in (0..q).rev() {
        if higher_parity == 0 {
            d[i] = a[i];
            dir[i] = 1;
        } else {
            d[i] = mults[i] - a[i];
            dir[i] = -1;
        }
        higher_parity ^= d[i] & 1;
    }
    (a, d, dir)
}

/// Compute `(perm(M), l1)` for an `n × n` matrix represented in compressed form
/// `mat` (`q × p`, row-major) with row multiplicities `row_mults` (summing to
/// `n`) and column multiplicities `col_mults` (summing to `n`), iterating over
/// the row-multiplicity mixed-radix Gray code of half-size `⌊∏(r_i + 1) / 2⌋`.
fn glynn_permanent_compressed(
    mat: &[C64],
    row_mults: &[usize],
    col_mults: &[usize],
    n: usize,
    par_single: bool,
) -> Result<(C64, f64), Error> {
    if n == 0 {
        return Ok((C64::new(1.0, 0.0), 1.0));
    }
    let q = row_mults.len();
    let p = col_mults.len();
    debug_assert_eq!(mat.len(), q * p);

    if q == 1 {
        // Single row repeated n times: perm = n! ∏_u mat[0, u]^{col_mults[u]}.
        let mut fact = 1.0f64;
        for t in 2..=n {
            fact *= t as f64;
        }
        let mut prod = C64::new(fact, 0.0);
        for (u, &mu) in col_mults.iter().enumerate() {
            prod *= cpow_usize(mat[u], mu);
        }
        return Ok((prod, prod.norm()));
    }

    let total_u128: u128 = row_mults
        .iter()
        .fold(1u128, |acc, &r| acc.saturating_mul((r + 1) as u128));
    let half_u128 = total_u128 / 2;
    if half_u128 > MAX_GLYNN_GRID_STEPS || half_u128 > (usize::MAX as u128) {
        return Err(Error::InvalidArgument(format!(
            "boson sampling permanent grid ({half_u128} steps) exceeds computational limit"
        )));
    }
    let half = (half_u128 as usize).max(1);
    let binoms = build_binom_tables(row_mults);
    let non_unit: Vec<usize> = row_mults
        .iter()
        .enumerate()
        .filter(|&(_, &r)| r > 1)
        .map(|(i, _)| i)
        .collect();
    let two_m: Vec<C64> = mat.iter().map(|&z| z * 2.0).collect();

    let eval_range = |start: usize, end: usize| -> (C64, f64) {
        let (mut a, mut d, mut dir) = decode_mixed_gray(start, row_mults);
        let mut s = vec![C64::new(0.0, 0.0); p];
        let mut parity = 0usize;
        for i in 0..q {
            parity ^= d[i] & 1;
            let coeff = (row_mults[i] as f64) - 2.0 * (d[i] as f64);
            if coeff != 0.0 {
                let row = &mat[i * p..(i + 1) * p];
                for (su, &v) in s.iter_mut().zip(row) {
                    *su += v * coeff;
                }
            }
        }
        let mut sign = if parity == 0 { 1.0f64 } else { -1.0f64 };
        let mut binom_prod = 1.0f64;
        for &i in &non_unit {
            binom_prod *= binoms[i][d[i]];
        }

        let mut acc = C64::new(0.0, 0.0);
        let mut l1 = 0.0f64;
        for step in start..end {
            let mut prod = C64::new(sign * binom_prod, 0.0);
            for (u, &mu) in col_mults.iter().enumerate() {
                prod *= cpow_usize(s[u], mu);
            }
            acc += prod;
            l1 += prod.norm();

            if step + 1 < end {
                let mut idx = 0usize;
                while a[idx] == row_mults[idx] {
                    a[idx] = 0;
                    dir[idx] = -dir[idx];
                    idx += 1;
                }
                a[idx] += 1;
                let delta = dir[idx];
                d[idx] = (d[idx] as isize + delta) as usize;
                let row2 = &two_m[idx * p..(idx + 1) * p];
                if delta > 0 {
                    for (su, &v2) in s.iter_mut().zip(row2) {
                        *su -= v2;
                    }
                } else {
                    for (su, &v2) in s.iter_mut().zip(row2) {
                        *su += v2;
                    }
                }
                sign = -sign;
                if row_mults[idx] > 1 {
                    binom_prod = 1.0;
                    for &i in &non_unit {
                        binom_prod *= binoms[i][d[i]];
                    }
                }
            }
        }
        (acc, l1)
    };

    let (sum, l1) = if par_single && half >= GRID_PAR_MIN_STEPS {
        let n_chunks = (rayon::current_num_threads() * 4).max(8).min(half);
        let chunk_sz = half.div_ceil(n_chunks);
        (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * chunk_sz;
                let end = (start + chunk_sz).min(half);
                if start < end {
                    eval_range(start, end)
                } else {
                    (C64::new(0.0, 0.0), 0.0)
                }
            })
            .reduce(
                || (C64::new(0.0, 0.0), 0.0),
                |(x, lx), (y, ly)| (x + y, lx + ly),
            )
    } else {
        eval_range(0, half)
    };

    let scale = 0.5f64.powi((n - 1) as i32);
    Ok((sum * scale, l1 * scale))
}

/// Multiplicity-compressed rectangular submatrix for simultaneous Laplace
/// permanent cofactor evaluation.
struct CompressedSubmatrix<'a> {
    data: &'a [C64],
    row_mults: &'a [usize],
    col_mults: &'a [usize],
    order: usize,
}

/// Simultaneous computation of all `p` unique `(k-1) × (k-1)` Laplace
/// cofactors of the compressed `q × p` matrix `sub.data` (with row
/// multiplicities `sub.row_mults` summing to `k - 1` and column multiplicities
/// `sub.col_mults` summing to `k`, where `p >= 2` and `k >= 2`):
///
/// `out[u] = perm(B[:, [k] \ {col_in_group_u}])`, and `out_l1[u]` stores the
/// corresponding Glynn L1 term magnitude for numerical cancellation checks.
///
/// Automatically compares the mixed-radix Gray-code cost along rows vs along
/// transposed columns and executes the cheaper direction.
fn simultaneous_laplace_permanents_compressed(
    sub: &CompressedSubmatrix<'_>,
    out: &mut [C64],
    out_l1: &mut [f64],
    scratch: &mut LaplaceScratch,
    par_single: bool,
) -> Result<(), Error> {
    let CompressedSubmatrix {
        data: u_sub,
        row_mults,
        col_mults,
        order: k,
    } = *sub;
    let q = row_mults.len();
    let p = col_mults.len();
    debug_assert!(k >= 2 && p >= 2 && q >= 1);
    debug_assert_eq!(u_sub.len(), q * p);
    debug_assert_eq!(out.len(), p);
    debug_assert_eq!(out_l1.len(), p);

    if k == 2 {
        // q == 1, p == 2, row_mults == [1], col_mults == [1, 1].
        out[0] = u_sub[1];
        out[1] = u_sub[0];
        out_l1[0] = u_sub[1].norm();
        out_l1[1] = u_sub[0].norm();
        return Ok(());
    }

    // Estimate work along rows (simultaneous pass) vs along columns (p passes on transpose).
    let row_grid: u128 = row_mults
        .iter()
        .fold(1u128, |acc, &r| acc.saturating_mul((r + 1) as u128));
    let row_half = row_grid / 2;
    let row_work = row_half.saturating_mul(p as u128);

    let col_grid: u128 = col_mults
        .iter()
        .fold(1u128, |acc, &c| acc.saturating_mul((c + 1) as u128));
    let mut col_work = 0u128;
    for &cu in col_mults {
        // Removing 1 copy of unique column u changes its radix from (cu + 1) to cu.
        let sub_grid = (col_grid / ((cu + 1) as u128)).saturating_mul(cu as u128);
        col_work = col_work.saturating_add((sub_grid / 2).saturating_mul(q as u128));
    }

    // If column-side multiplicity compression is strictly cheaper, evaluate the
    // `p` unique cofactors via transposed compressed Glynn permanents!
    if col_work < row_work {
        for u in 0..p {
            scratch.t_mat.clear();
            scratch.t_row_mults.clear();
            for (v, &mv) in col_mults.iter().enumerate() {
                let eff = if v == u { mv - 1 } else { mv };
                if eff > 0 {
                    scratch.t_row_mults.push(eff);
                    for i in 0..q {
                        scratch.t_mat.push(u_sub[i * p + v]);
                    }
                }
            }
            let (val, l1) = glynn_permanent_compressed(
                &scratch.t_mat,
                &scratch.t_row_mults,
                row_mults,
                k - 1,
                par_single,
            )?;
            out[u] = val;
            out_l1[u] = l1;
        }
        return Ok(());
    }

    // Fast path when all row multiplicities are 1 and all column multiplicities
    // are 1 (classic collision-free binary Gray code with bit ops).
    if q == k - 1 && p == k {
        return simultaneous_laplace_permanents_binary(u_sub, k, out, out_l1, scratch, par_single);
    }

    if row_half > MAX_GLYNN_GRID_STEPS || row_half > (usize::MAX as u128) {
        return Err(Error::InvalidArgument(format!(
            "boson sampling permanent grid ({row_half} steps) exceeds computational limit"
        )));
    }

    // Row-compressed simultaneous mixed-radix Gray-code Laplace pass!
    let half = (row_half as usize).max(1);
    let binoms = build_binom_tables(row_mults);
    scratch.non_unit.clear();
    for (i, &r) in row_mults.iter().enumerate() {
        if r > 1 {
            scratch.non_unit.push(i);
        }
    }
    scratch.two_buf.clear();
    scratch.two_buf.extend(u_sub.iter().map(|&z| z * 2.0));
    let scale = 0.5f64.powi((k - 2) as i32);

    if par_single && half >= GRID_PAR_MIN_STEPS {
        let non_unit = &scratch.non_unit;
        let two_u = &scratch.two_buf;
        let eval_range = |start: usize, end: usize| -> (Vec<C64>, Vec<f64>) {
            let (mut a, mut d, mut dir) = decode_mixed_gray(start, row_mults);
            let mut s = vec![C64::new(0.0, 0.0); p];
            let mut pow_full = vec![C64::new(0.0, 0.0); p];
            let mut pow_m1 = vec![C64::new(0.0, 0.0); p];
            let mut prefix = vec![C64::new(0.0, 0.0); p];
            let mut local_out = vec![C64::new(0.0, 0.0); p];
            let mut local_l1 = vec![0.0f64; p];

            let mut parity = 0usize;
            for i in 0..q {
                parity ^= d[i] & 1;
                let coeff = (row_mults[i] as f64) - 2.0 * (d[i] as f64);
                if coeff != 0.0 {
                    let row = &u_sub[i * p..(i + 1) * p];
                    for (su, &v) in s.iter_mut().zip(row) {
                        *su += v * coeff;
                    }
                }
            }
            let mut sign = if parity == 0 { 1.0f64 } else { -1.0f64 };
            let mut binom_prod = 1.0f64;
            for &i in non_unit {
                binom_prod *= binoms[i][d[i]];
            }

            for step in start..end {
                for u in 0..p {
                    let mu = col_mults[u];
                    let pm1 = cpow_usize(s[u], mu - 1);
                    pow_m1[u] = pm1;
                    pow_full[u] = pm1 * s[u];
                }
                let mut pref = C64::new(sign * binom_prod, 0.0);
                for u in 0..p {
                    prefix[u] = pref;
                    pref *= pow_full[u];
                }
                let mut suf = C64::new(1.0, 0.0);
                for u in (0..p).rev() {
                    let term = prefix[u] * pow_m1[u] * suf;
                    local_out[u] += term;
                    local_l1[u] += term.norm();
                    suf *= pow_full[u];
                }

                if step + 1 < end {
                    let mut idx = 0usize;
                    while a[idx] == row_mults[idx] {
                        a[idx] = 0;
                        dir[idx] = -dir[idx];
                        idx += 1;
                    }
                    a[idx] += 1;
                    let delta = dir[idx];
                    d[idx] = (d[idx] as isize + delta) as usize;
                    let row2 = &two_u[idx * p..(idx + 1) * p];
                    if delta > 0 {
                        for (su, &v2) in s.iter_mut().zip(row2) {
                            *su -= v2;
                        }
                    } else {
                        for (su, &v2) in s.iter_mut().zip(row2) {
                            *su += v2;
                        }
                    }
                    sign = -sign;
                    if row_mults[idx] > 1 {
                        binom_prod = 1.0;
                        for &i in non_unit {
                            binom_prod *= binoms[i][d[i]];
                        }
                    }
                }
            }
            (local_out, local_l1)
        };

        let n_chunks = (rayon::current_num_threads() * 4).max(8).min(half);
        let chunk_sz = half.div_ceil(n_chunks);
        let (summed, l1_summed) = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * chunk_sz;
                let end = (start + chunk_sz).min(half);
                if start < end {
                    eval_range(start, end)
                } else {
                    (vec![C64::new(0.0, 0.0); p], vec![0.0f64; p])
                }
            })
            .reduce(
                || (vec![C64::new(0.0, 0.0); p], vec![0.0f64; p]),
                |(mut a, mut la), (b, lb)| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    for (x, y) in la.iter_mut().zip(lb) {
                        *x += y;
                    }
                    (a, la)
                },
            );
        for (dst, val) in out.iter_mut().zip(summed) {
            *dst = val * scale;
        }
        for (dst, val) in out_l1.iter_mut().zip(l1_summed) {
            *dst = val * scale;
        }
        return Ok(());
    }

    // Sequential path: reuse scratch buffers directly into `out` / `out_l1`.
    let zero = C64::new(0.0, 0.0);
    scratch.s.resize(p, zero);
    scratch.s[..p].fill(zero);
    scratch.pow_full.resize(p, zero);
    scratch.pow_m1.resize(p, zero);
    scratch.prefix.resize(p, zero);
    out.fill(zero);
    out_l1.fill(0.0);

    let (mut a, mut d, mut dir) = decode_mixed_gray(0, row_mults);
    let mut parity = 0usize;
    for i in 0..q {
        parity ^= d[i] & 1;
        let coeff = (row_mults[i] as f64) - 2.0 * (d[i] as f64);
        if coeff != 0.0 {
            let row = &u_sub[i * p..(i + 1) * p];
            for (su, &v) in scratch.s[..p].iter_mut().zip(row) {
                *su += v * coeff;
            }
        }
    }
    let mut sign = if parity == 0 { 1.0f64 } else { -1.0f64 };
    let mut binom_prod = 1.0f64;
    for &i in &scratch.non_unit {
        binom_prod *= binoms[i][d[i]];
    }

    for step in 0..half {
        for u in 0..p {
            let mu = col_mults[u];
            let pm1 = cpow_usize(scratch.s[u], mu - 1);
            scratch.pow_m1[u] = pm1;
            scratch.pow_full[u] = pm1 * scratch.s[u];
        }
        let mut pref = C64::new(sign * binom_prod, 0.0);
        for u in 0..p {
            scratch.prefix[u] = pref;
            pref *= scratch.pow_full[u];
        }
        let mut suf = C64::new(1.0, 0.0);
        for u in (0..p).rev() {
            let term = scratch.prefix[u] * scratch.pow_m1[u] * suf;
            out[u] += term;
            out_l1[u] += term.norm();
            suf *= scratch.pow_full[u];
        }

        if step + 1 < half {
            let mut idx = 0usize;
            while a[idx] == row_mults[idx] {
                a[idx] = 0;
                dir[idx] = -dir[idx];
                idx += 1;
            }
            a[idx] += 1;
            let delta = dir[idx];
            d[idx] = (d[idx] as isize + delta) as usize;
            let row2 = &scratch.two_buf[idx * p..(idx + 1) * p];
            if delta > 0 {
                for (su, &v2) in scratch.s[..p].iter_mut().zip(row2) {
                    *su -= v2;
                }
            } else {
                for (su, &v2) in scratch.s[..p].iter_mut().zip(row2) {
                    *su += v2;
                }
            }
            sign = -sign;
            if row_mults[idx] > 1 {
                binom_prod = 1.0;
                for &i in &scratch.non_unit {
                    binom_prod *= binoms[i][d[i]];
                }
            }
        }
    }

    for dst in out.iter_mut() {
        *dst *= scale;
    }
    for dst in out_l1.iter_mut() {
        *dst *= scale;
    }
    Ok(())
}

/// Specialised binary Gray-code simultaneous Laplace pass for collision-free
/// `(k - 1) × k` matrices (`row_mults == [1; k-1]`, `col_mults == [1; k]`).
fn simultaneous_laplace_permanents_binary(
    b: &[C64],
    k: usize,
    out: &mut [C64],
    out_l1: &mut [f64],
    scratch: &mut LaplaceScratch,
    par_single: bool,
) -> Result<(), Error> {
    let n_rows = k - 1;
    let n_bits = n_rows - 1; // = k - 2
    if n_bits >= 56 {
        return Err(Error::InvalidArgument(format!(
            "boson sampling binary permanent grid (2^{n_bits} steps) exceeds computational limit"
        )));
    }
    let total: usize = 1usize << n_bits;
    scratch.two_buf.clear();
    scratch.two_buf.extend(b.iter().map(|&z| z * 2.0));
    let scale = 0.5f64.powi(n_bits as i32);

    if par_single && k >= PERM_PAR_MIN_N {
        let two_b = &scratch.two_buf;
        let eval_range = |start: usize, end: usize| -> (Vec<C64>, Vec<f64>) {
            let mut s = vec![C64::new(0.0, 0.0); k];
            let mut prefix = vec![C64::new(0.0, 0.0); k];
            let mut local_out = vec![C64::new(0.0, 0.0); k];
            let mut local_l1 = vec![0.0f64; k];

            let mut gray = start ^ (start >> 1);
            let mut sign = if (gray.count_ones() as usize).is_multiple_of(2) {
                1.0f64
            } else {
                -1.0f64
            };
            s.copy_from_slice(&b[0..k]);
            for r in 1..n_rows {
                let bit = (gray >> (r - 1)) & 1;
                let row = &b[r * k..(r + 1) * k];
                if bit == 0 {
                    for (sj, &v) in s.iter_mut().zip(row) {
                        *sj += v;
                    }
                } else {
                    for (sj, &v) in s.iter_mut().zip(row) {
                        *sj -= v;
                    }
                }
            }

            // Initial step `start`.
            let mut p = C64::new(sign, 0.0);
            for j in 0..k {
                prefix[j] = p;
                p *= s[j];
            }
            let mut suf = C64::new(1.0, 0.0);
            for j in (0..k).rev() {
                let term = prefix[j] * suf;
                local_out[j] += term;
                local_l1[j] += term.norm();
                suf *= s[j];
            }

            // Remaining steps: fuse `s ±= two_b` with `prefix` pass.
            for next in (start + 1)..end {
                let bit_idx = next.trailing_zeros() as usize;
                gray ^= 1usize << bit_idx;
                sign = -sign;
                let row = &two_b[(bit_idx + 1) * k..(bit_idx + 2) * k];
                let mut p = C64::new(sign, 0.0);
                if (gray >> bit_idx) & 1 == 1 {
                    for j in 0..k {
                        let sj = s[j] - row[j];
                        s[j] = sj;
                        prefix[j] = p;
                        p *= sj;
                    }
                } else {
                    for j in 0..k {
                        let sj = s[j] + row[j];
                        s[j] = sj;
                        prefix[j] = p;
                        p *= sj;
                    }
                }
                let mut suf = C64::new(1.0, 0.0);
                for j in (0..k).rev() {
                    let term = prefix[j] * suf;
                    local_out[j] += term;
                    local_l1[j] += term.norm();
                    suf *= s[j];
                }
            }
            (local_out, local_l1)
        };

        let n_chunks = (rayon::current_num_threads() * 4).max(8).min(total);
        let chunk_sz = total.div_ceil(n_chunks);
        let (summed, l1_summed) = (0..n_chunks)
            .into_par_iter()
            .map(|c| {
                let start = c * chunk_sz;
                let end = (start + chunk_sz).min(total);
                if start < end {
                    eval_range(start, end)
                } else {
                    (vec![C64::new(0.0, 0.0); k], vec![0.0f64; k])
                }
            })
            .reduce(
                || (vec![C64::new(0.0, 0.0); k], vec![0.0f64; k]),
                |(mut a, mut la), (b, lb)| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    for (x, y) in la.iter_mut().zip(lb) {
                        *x += y;
                    }
                    (a, la)
                },
            );
        for (dst, val) in out.iter_mut().zip(summed) {
            *dst = val * scale;
        }
        for (dst, val) in out_l1.iter_mut().zip(l1_summed) {
            *dst = val * scale;
        }
        return Ok(());
    }

    // Sequential path: reuse scratch buffers with zero per-step allocations.
    let zero = C64::new(0.0, 0.0);
    scratch.s.resize(k, zero);
    scratch.prefix.resize(k, zero);
    let s = &mut scratch.s[..k];
    let prefix = &mut scratch.prefix[..k];
    let two_b = &scratch.two_buf;
    out.fill(zero);
    out_l1.fill(0.0);

    let mut gray = 0usize;
    let mut sign = 1.0f64;
    s.copy_from_slice(&b[0..k]);
    for r in 1..n_rows {
        let row = &b[r * k..(r + 1) * k];
        for (sj, &v) in s.iter_mut().zip(row) {
            *sj += v;
        }
    }

    // Step 0.
    let mut p = C64::new(sign, 0.0);
    for j in 0..k {
        prefix[j] = p;
        p *= s[j];
    }
    let mut suf = C64::new(1.0, 0.0);
    for j in (0..k).rev() {
        let term = prefix[j] * suf;
        out[j] += term;
        out_l1[j] += term.norm();
        suf *= s[j];
    }

    // Remaining steps: fuse `s ±= two_b` with `prefix` pass.
    for next in 1..total {
        let bit_idx = next.trailing_zeros() as usize;
        gray ^= 1usize << bit_idx;
        sign = -sign;
        let row = &two_b[(bit_idx + 1) * k..(bit_idx + 2) * k];
        let mut p = C64::new(sign, 0.0);
        if (gray >> bit_idx) & 1 == 1 {
            for j in 0..k {
                let sj = s[j] - row[j];
                s[j] = sj;
                prefix[j] = p;
                p *= sj;
            }
        } else {
            for j in 0..k {
                let sj = s[j] + row[j];
                s[j] = sj;
                prefix[j] = p;
                p *= sj;
            }
        }
        let mut suf = C64::new(1.0, 0.0);
        for j in (0..k).rev() {
            let term = prefix[j] * suf;
            out[j] += term;
            out_l1[j] += term.norm();
            suf *= s[j];
        }
    }

    for dst in out.iter_mut() {
        *dst *= scale;
    }
    for dst in out_l1.iter_mut() {
        *dst *= scale;
    }
    Ok(())
}

/// Overflow-free CDF of `Binomial(n, p)` conditioned on `K >= k_min`, indexed
/// by `k - k_min ∈ 0..=(n - k_min)`.
fn truncated_binomial_cdf(n: usize, p: f64, k_min: usize) -> Vec<f64> {
    let len = n - k_min + 1;
    let mut log_fact = vec![0.0f64; n + 1];
    for i in 1..=n {
        log_fact[i] = log_fact[i - 1] + (i as f64).ln();
    }
    let log_p = p.ln();
    let log_q = (1.0 - p).ln();

    let mut log_w = Vec::with_capacity(len);
    let mut max_lw = f64::NEG_INFINITY;
    for k in k_min..=n {
        let lw = log_fact[n] - log_fact[k] - log_fact[n - k]
            + (k as f64) * log_p
            + ((n - k) as f64) * log_q;
        if lw > max_lw {
            max_lw = lw;
        }
        log_w.push(lw);
    }

    let mut cdf = Vec::with_capacity(len);
    let mut acc = 0.0;
    for lw in log_w {
        acc += (lw - max_lw).exp();
        cdf.push(acc);
    }
    let inv = 1.0 / acc;
    for v in &mut cdf {
        *v *= inv;
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    cdf
}

#[inline]
fn sample_from_cdf(cdf: &[f64], rng: &mut StdRng) -> usize {
    let u = rng.random::<f64>();
    cdf.partition_point(|&c| c <= u).min(cdf.len() - 1)
}

#[inline]
fn pick_discrete<R: Rng + ?Sized>(weights: &[f64], total: f64, rng: &mut R) -> usize {
    let u = rng.random::<f64>() * total;
    let mut cum = 0.0;
    let last_nonzero = weights.iter().rposition(|&w| w > 0.0).unwrap_or(0);
    for (i, &w) in weights.iter().enumerate() {
        cum += w;
        if u < cum {
            return i;
        }
    }
    last_nonzero
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::{CvChannel, FixedNFockState, FockDensityMatrix, ModeCircuit, ModeState};
    use std::collections::HashMap;
    use std::f64::consts::FRAC_PI_4;

    fn sample_unitary_4() -> Vec<C64> {
        let m = 4;
        let mut u = vec![C64::new(0.0, 0.0); m * m];
        for i in 0..m {
            u[i * m + i] = C64::new(1.0, 0.0);
        }
        let apply_bs = |u: &mut [C64], a: usize, b: usize, theta: f64, phi: f64| {
            let t = C64::new(theta.cos(), 0.0);
            let r = C64::from_polar(theta.sin(), phi);
            for col in 0..m {
                let x = u[a * m + col];
                let y = u[b * m + col];
                u[a * m + col] = t * x - r.conj() * y;
                u[b * m + col] = r * x + t * y;
            }
        };
        apply_bs(&mut u, 0, 1, FRAC_PI_4, 0.3);
        apply_bs(&mut u, 2, 3, 0.6, -0.5);
        apply_bs(&mut u, 1, 2, 0.9, 0.7);
        apply_bs(&mut u, 0, 3, 0.4, -0.8);
        u
    }

    #[test]
    fn permanent_matches_small_analytic_and_ryser() {
        for (n, want) in [
            (0, 1.0),
            (1, 1.0),
            (2, 2.0),
            (3, 6.0),
            (4, 24.0),
            (5, 120.0),
        ] {
            let a = vec![C64::new(1.0, 0.0); n * n];
            let got = permanent(&a, n).unwrap();
            assert!((got - C64::new(want, 0.0)).norm() < 1e-10);
        }

        let mut rng = StdRng::seed_from_u64(17);
        let n = 5;
        let a: Vec<C64> = (0..n * n)
            .map(|_| C64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
            .collect();
        let got = permanent(&a, n).unwrap();
        let mut ryser = C64::new(0.0, 0.0);
        for subset in 1..(1usize << n) {
            let prod: C64 = (0..n)
                .map(|r| {
                    (0..n)
                        .filter(|&c| (subset >> c) & 1 == 1)
                        .map(|c| a[r * n + c])
                        .sum::<C64>()
                })
                .product();
            let sign = if (n - subset.count_ones() as usize).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            ryser += prod * sign;
        }
        assert!((got - ryser).norm() < 1e-10);
    }

    #[test]
    fn compressed_laplace_permanents_match_expanded_for_mixed_multiplicities() {
        let mut rng = StdRng::seed_from_u64(42);
        // Test combinations of even/odd row & column multiplicities so both
        // row-compressed and column-compressed branches are exercised.
        let cases: &[(&[usize], &[usize])] = &[
            (&[2, 2], &[2, 3]),
            (&[3, 1], &[1, 2, 2]),
            (&[1, 1, 2], &[3, 2]),
            (&[2, 1, 2], &[2, 2, 2]),
            (&[4], &[2, 3]),
            (&[1, 1, 1, 1], &[2, 3]),
        ];
        for &(row_m, col_m) in cases {
            let q = row_m.len();
            let p = col_m.len();
            let k: usize = col_m.iter().sum();
            assert_eq!(row_m.iter().sum::<usize>(), k - 1);

            let u_sub: Vec<C64> = (0..q * p)
                .map(|_| C64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
                .collect();
            let mut got = vec![C64::new(0.0, 0.0); p];
            let mut got_l1 = vec![0.0f64; p];
            let mut laplace_sc = LaplaceScratch::default();
            simultaneous_laplace_permanents_compressed(
                &CompressedSubmatrix {
                    data: &u_sub,
                    row_mults: row_m,
                    col_mults: col_m,
                    order: k,
                },
                &mut got,
                &mut got_l1,
                &mut laplace_sc,
                false,
            )
            .unwrap();

            // Compare each unique cofactor against expanded `permanent`.
            for (u, &got_u) in got.iter().enumerate().take(p) {
                let mut rows_exp = Vec::with_capacity(k - 1);
                for (i, &ri) in row_m.iter().enumerate() {
                    for _ in 0..ri {
                        rows_exp.push(i);
                    }
                }
                let mut cols_exp = Vec::with_capacity(k - 1);
                for (v, &cv) in col_m.iter().enumerate() {
                    let eff = if v == u { cv - 1 } else { cv };
                    for _ in 0..eff {
                        cols_exp.push(v);
                    }
                }
                let mut exp_mat = Vec::with_capacity((k - 1) * (k - 1));
                for &ri in &rows_exp {
                    for &cv in &cols_exp {
                        exp_mat.push(u_sub[ri * p + cv]);
                    }
                }
                let want = permanent(&exp_mat, k - 1).unwrap();
                assert!(
                    (got_u - want).norm() < 1e-10,
                    "row_m={row_m:?} col_m={col_m:?} u={u}: got={got_u} want={want}",
                );
            }
        }
    }

    #[test]
    fn boson_sampling_matches_exact_slos_distribution_tvd() {
        let u = sample_unitary_4();
        let sampler = BosonSampler::new(&u, 4).unwrap();
        assert!(sampler.is_unitary());
        assert_eq!(sampler.n_modes(), 4);

        let mut rng = StdRng::seed_from_u64(2026);
        // Collision-free, bunched, and single-mode multi-photon inputs.
        for input in [
            vec![1, 1, 1, 0],
            vec![2, 1, 0, 0],
            vec![3, 0, 0, 0],
            vec![2, 2, 0, 0],
        ] {
            let exact = FixedNFockState::from_passive_unitary(&input, &u).unwrap();
            let shots = 20_000;
            let samples = sampler.sample(&input, shots, &mut rng).unwrap();
            let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
            for s in samples {
                *counts.entry(s).or_insert(0) += 1;
            }
            let mut tvd = 0.0;
            for pat in exact.basis() {
                let p_exact = exact.probability(&pat).unwrap();
                let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
                tvd += (p_emp - p_exact).abs();
            }
            tvd *= 0.5;
            assert!(tvd < 0.02, "input={input:?} TVD={tvd}");
        }

        // Matrix with singular value > 1 is rejected.
        let bad = vec![
            C64::new(2.0, 0.0),
            C64::new(0.0, 0.0),
            C64::new(0.0, 0.0),
            C64::new(2.0, 0.0),
        ];
        assert!(boson_sample(&bad, &[1, 0], 10, &mut rng).is_err());
    }

    #[test]
    fn lossy_subunitary_and_postselection_match_density_matrix() {
        // Non-uniformly lossy 3×3 transfer matrix: mode-dependent input loss
        // diag(sqrt(0.9), sqrt(0.6), sqrt(0.4)) followed by a 3×3 unitary U.
        let m = 3;
        let mut c = ModeCircuit::new(m);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.set_input(2, ModeState::Fock(1)).unwrap();
        let etas = [0.9, 0.6, 0.4];
        for (i, &eta) in etas.iter().enumerate() {
            c.apply_channel(CvChannel::Loss { eta }, i).unwrap();
        }
        c.beam_splitter(0.7, 0.2, 0, 1)
            .beam_splitter(0.55, -0.4, 1, 2)
            .beam_splitter(0.4, 0.3, 0, 2);
        // Also add uniform detector efficiency 0.85 on all output modes.
        let det_eff = 0.85;
        for i in 0..m {
            c.apply_channel(CvChannel::Loss { eta: det_eff }, i)
                .unwrap();
        }
        let dm = FockDensityMatrix::from_circuit(&c, 4).unwrap();

        // Build the exact 3×3 sub-unitary U_sub = U * diag(sqrt(etas)).
        let mut u_sub = vec![C64::new(0.0, 0.0); m * m];
        for i in 0..m {
            u_sub[i * m + i] = C64::new(etas[i].sqrt(), 0.0);
        }
        let apply_bs = |u: &mut [C64], a: usize, b: usize, theta: f64, phi: f64| {
            let t = C64::new(theta.cos(), 0.0);
            let r = C64::from_polar(theta.sin(), phi);
            for col in 0..m {
                let x = u[a * m + col];
                let y = u[b * m + col];
                u[a * m + col] = t * x - r.conj() * y;
                u[b * m + col] = r * x + t * y;
            }
        };
        apply_bs(&mut u_sub, 0, 1, 0.7, 0.2);
        apply_bs(&mut u_sub, 1, 2, 0.55, -0.4);
        apply_bs(&mut u_sub, 0, 2, 0.4, 0.3);

        let sampler = BosonSampler::new(&u_sub, m).unwrap();
        assert!(!sampler.is_unitary());
        assert!((sampler.max_transmission() - 0.9).abs() < 1e-9);

        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(5150);
        let opts = BosonSampleOptions {
            detector_efficiency: det_eff,
            ..Default::default()
        };
        let samples = sampler
            .sample_with_options(&[1, 1, 1], shots, &opts, &mut rng)
            .unwrap();
        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for s in samples {
            *counts.entry([s[0], s[1], s[2]]).or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for n0 in 0..4 {
            for n1 in 0..4 {
                for n2 in 0..4 {
                    if n0 + n1 + n2 > 3 {
                        continue;
                    }
                    let p_exact = dm.probability(&[n0, n1, n2]).unwrap();
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / shots as f64;
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "lossy sub-unitary TVD={tvd}");

        // Postselection min_photons = 2 matches conditioned density matrix!
        let ps_opts = BosonSampleOptions {
            detector_efficiency: det_eff,
            min_photons: Some(2),
            ..Default::default()
        };
        let ps_samples = sampler
            .sample_with_options(&[1, 1, 1], 15_000, &ps_opts, &mut rng)
            .unwrap();
        let mut ps_counts: HashMap<[usize; 3], usize> = HashMap::new();
        for s in ps_samples {
            assert!(s.iter().sum::<usize>() >= 2);
            *ps_counts.entry([s[0], s[1], s[2]]).or_insert(0) += 1;
        }
        let mut norm_ge2 = 0.0;
        for n0 in 0..4 {
            for n1 in 0..4 {
                for n2 in 0..4 {
                    if (2..=3).contains(&(n0 + n1 + n2)) {
                        norm_ge2 += dm.probability(&[n0, n1, n2]).unwrap();
                    }
                }
            }
        }
        let mut ps_tvd = 0.0;
        for n0 in 0..4 {
            for n1 in 0..4 {
                for n2 in 0..4 {
                    if (2..=3).contains(&(n0 + n1 + n2)) {
                        let p_exact = dm.probability(&[n0, n1, n2]).unwrap() / norm_ge2;
                        let p_emp = (*ps_counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / 15_000.0;
                        ps_tvd += (p_emp - p_exact).abs();
                    }
                }
            }
        }
        ps_tvd *= 0.5;
        assert!(ps_tvd < 0.025, "postselected min_photons=2 TVD={ps_tvd}");

        // Impossible min_photons returns Err immediately (zero survival probability).
        let zero_opts = BosonSampleOptions {
            input_loss: 1.0,
            min_photons: Some(1),
            ..Default::default()
        };
        assert!(
            sampler
                .sample_with_options(&[1, 1, 1], 10, &zero_opts, &mut rng)
                .is_err()
        );
    }

    #[test]
    fn distinguishable_sampling_breaks_hom_interference_and_matches_exact() {
        // 50:50 beam splitter with |1, 1⟩:
        // Indistinguishable -> P(1, 1) = 0 (HOM); distinguishable -> P(1, 1) = 0.5, P(2, 0) = 0.25, P(0, 2) = 0.25.
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let u = vec![
            C64::new(s, 0.0),
            C64::new(-s, 0.0),
            C64::new(s, 0.0),
            C64::new(s, 0.0),
        ];
        let sampler = BosonSampler::new(&u, 2).unwrap();
        let mut rng = StdRng::seed_from_u64(99);
        let opts = BosonSampleOptions {
            distinguishable: true,
            ..Default::default()
        };
        let shots = 20_000;
        let samples = sampler
            .sample_with_options(&[1, 1], shots, &opts, &mut rng)
            .unwrap();
        let mut c20 = 0usize;
        let mut c11 = 0usize;
        let mut c02 = 0usize;
        for row in samples {
            match (row[0], row[1]) {
                (2, 0) => c20 += 1,
                (1, 1) => c11 += 1,
                (0, 2) => c02 += 1,
                other => panic!("unexpected outcome {other:?}"),
            }
        }
        let p20 = c20 as f64 / shots as f64;
        let p11 = c11 as f64 / shots as f64;
        let p02 = c02 as f64 / shots as f64;
        assert!((p20 - 0.25).abs() < 0.02, "p20={p20}");
        assert!((p11 - 0.50).abs() < 0.02, "p11={p11}");
        assert!((p02 - 0.25).abs() < 0.02, "p02={p02}");
    }

    #[test]
    fn high_multiplicity_hom_parity_and_cancellation_guard() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let u = vec![
            C64::new(s, 0.0),
            C64::new(-s, 0.0),
            C64::new(s, 0.0),
            C64::new(s, 0.0),
        ];
        let sampler = BosonSampler::new(&u, 2).unwrap();
        let mut rng = StdRng::seed_from_u64(1234);

        // Generalized HOM on [20, 20] and [28, 28]: every output must have even photon counts.
        for n_each in [20usize, 28usize] {
            let samples = sampler.sample(&[n_each, n_each], 100, &mut rng).unwrap();
            for row in samples {
                assert_eq!(row[0] + row[1], 2 * n_each);
                assert_eq!(row[0] % 2, 0, "generalized HOM parity violated: {row:?}");
            }
        }

        // Very high multiplicity [45, 45] triggers cancellation guard rather than
        // returning silently corrupted odd outputs or NaN fallbacks.
        assert!(sampler.sample(&[45, 45], 20, &mut rng).is_err());

        // Grid overflow (when both row and column grids exceed MAX_GLYNN_GRID_STEPS)
        // is rejected immediately without wrapping usize.
        let huge_rows = vec![1usize; 64];
        let mut huge_cols = vec![1usize; 63];
        huge_cols.push(2); // sums to 65, q=64, p=64, row_grid=2^64, col_grid=3*2^63
        let u_huge = vec![C64::new(0.1, 0.0); 64 * 64];
        let mut out = vec![C64::new(0.0, 0.0); 64];
        let mut out_l1 = vec![0.0; 64];
        let mut laplace_sc = LaplaceScratch::default();
        assert!(
            simultaneous_laplace_permanents_compressed(
                &CompressedSubmatrix {
                    data: &u_huge,
                    row_mults: &huge_rows,
                    col_mults: &huge_cols,
                    order: 65,
                },
                &mut out,
                &mut out_l1,
                &mut laplace_sc,
                false,
            )
            .is_err()
        );
    }
}
