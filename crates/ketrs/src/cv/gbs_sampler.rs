//! Exact Gaussian Boson Sampling (GBS) chain-rule samplers for both
//! photon-number-resolving (PNR) and threshold detectors, plus multiplexed
//! pseudo-PNR detector modeling.
//!
//! Algorithms:
//! - Threshold GBS (`sample_gbs_threshold`): Quesada–Arrazola (2020) chain rule
//!   in increasing single-mode click-probability order, using incremental real
//!   `2 × 2` block Cholesky updates (`O(|S|² 2^{|S|})` per step, zero extra
//!   branching for non-clicking modes).
//! - PNR GBS (`sample_gbs_pnr`): Quesada–Arrazola (2020) / Bulmer et al. (2022)
//!   heterodyne-conditioned pure-state chain rule. Pure states bypass the
//!   Williamson decomposition directly via a fast symplectic check
//!   `V Ω Vᵀ = Ω`. A single reverse-Cholesky (`U Uᵀ = T + I`) and inverse
//!   (`P = (T + I)⁻¹`) precompute all `m` conditional steps in `O(m³)` time
//!   and `O(m²)` memory, with automatic band-preserving ordering for banded
//!   covariances and exact connected-component pruning of the active loop
//!   hafnian submatrix at every step.

use super::gaussian::GaussianState;
use super::hafnian::{
    extend_cholesky_real_displaced, hermite_1mode_normalized,
    loop_hafnian_batch_normalized_unchecked, threshold_from_partial_cholesky,
};
use crate::error::Error;
use faer::linalg::solvers::Solve;
use faer::{Mat, Side};
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Binomial, Distribution, StandardNormal};
use rayon::prelude::*;

/// Minimum shot count for parallelising independent GBS samples across threads.
const GBS_PAR_MIN_SHOTS: usize = 4;

/// Minimum shot count for parallelising `pseudo_pnr` across threads.
const PSEUDO_PNR_PAR_MIN_SHOTS: usize = 256;

/// Maximum dense stamp-buffer size for `pseudo_pnr` (`4 Mi` entries = 16 MiB).
const PSEUDO_PNR_MAX_DENSE_DETECTORS: usize = 1 << 22;

/// Sparsity threshold for pruning near-zero entries in `U`, `P`, and `B`.
const GBS_SPARSE_TOL: f64 = 1e-14;

/// Draw `shots` exact threshold-detector click patterns (`Vec<bool>` of length
/// `state.n_modes()`) from any Gaussian state (pure, mixed, lossy, or
/// displaced) via the chain rule with incremental real recursive Cholesky.
pub fn sample_gbs_threshold<R: Rng + ?Sized>(
    state: &GaussianState,
    shots: usize,
    rng: &mut R,
) -> Result<Vec<Vec<bool>>, Error> {
    let m = state.n_modes();
    if shots == 0 {
        return Ok(Vec::new());
    }
    if m == 0 {
        return Ok(vec![Vec::new(); shots]);
    }

    // Order modes by increasing single-mode click probability so high-click
    // modes come last (keeps |S_k| small on early steps).
    // Uses exact 2×2 closed-form vacuum probability for each mode directly
    // from `cov` and `means` (no reduced-state allocation or Cholesky).
    let dim = 2 * m;
    let cov = state.cov();
    let means = state.means();
    let mut order: Vec<usize> = (0..m).collect();
    let click_probs: Vec<f64> = (0..m)
        .map(|i| {
            let a = 0.5 * (cov[i * dim + i] + 1.0);
            let b = 0.5 * cov[i * dim + (m + i)];
            let c = 0.5 * (cov[(m + i) * dim + (m + i)] + 1.0);
            let det = a * c - b * b;
            let p0 = if det > 0.0 && det.is_finite() {
                let mx = means[i];
                let mp = means[m + i];
                let quad = (c * mx * mx - 2.0 * b * mx * mp + a * mp * mp) / det;
                (-0.25 * quad).exp() / det.sqrt()
            } else {
                0.0
            };
            1.0 - p0
        })
        .collect();
    order.sort_by(|&a, &b| click_probs[a].total_cmp(&click_probs[b]));

    // Build interleaved M = (V + I) / 2 and μ in `order` once across all shots.
    let mut idx = Vec::with_capacity(dim);
    for &mode in &order {
        idx.push(mode);
        idx.push(m + mode);
    }
    let mut m_mat = vec![0.0; dim * dim];
    let mut mu_inter = vec![0.0; dim];
    for r in 0..dim {
        mu_inter[r] = means[idx[r]];
        for c in 0..dim {
            let mut v = 0.5 * cov[idx[r] * dim + idx[c]];
            if r == c {
                v += 0.5;
            }
            m_mat[r * dim + c] = v;
        }
    }

    struct ThresholdShotScratch {
        l: Vec<f64>,
        inv_diag: Vec<f64>,
        w: Vec<f64>,
        zeros: Vec<usize>,
        clicks: Vec<usize>,
        res_sorted: Vec<bool>,
    }
    impl ThresholdShotScratch {
        fn new(m: usize, dim: usize) -> Self {
            ThresholdShotScratch {
                l: vec![0.0; dim * dim],
                inv_diag: vec![0.0; dim],
                w: vec![0.0; dim],
                zeros: Vec::with_capacity(m),
                clicks: Vec::with_capacity(m),
                res_sorted: vec![false; m],
            }
        }
    }

    let draw_one = |local_rng: &mut StdRng, sc: &mut ThresholdShotScratch| -> Vec<bool> {
        sc.zeros.clear();
        sc.clicks.clear();
        let mut inv_det_z = 1.0f64;
        let mut quad_z = 0.0f64;
        let mut p_prev = 1.0f64;

        for (k, slot) in sc.res_sorted.iter_mut().enumerate() {
            // Tentatively extend the non-clicking Cholesky factor with mode `k`.
            let (id_try, q_try) = extend_cholesky_real_displaced(
                &m_mat,
                &mu_inter,
                dim,
                &mut sc.l,
                &mut sc.inv_diag,
                &mut sc.w,
                &sc.zeros,
                k,
                inv_det_z,
                quad_z,
            );
            sc.zeros.push(k);
            let p0 = threshold_from_partial_cholesky(
                &m_mat,
                &mu_inter,
                dim,
                &mut sc.l,
                &mut sc.inv_diag,
                &mut sc.w,
                &mut sc.zeros,
                &sc.clicks,
                id_try,
                q_try,
            )
            .clamp(0.0, p_prev);

            let u = local_rng.random::<f64>() * p_prev;
            if u < p0 {
                // Mode k did NOT click: keep the extended Cholesky factor!
                inv_det_z = id_try;
                quad_z = q_try;
                p_prev = p0.max(1e-300);
                *slot = false;
            } else {
                // Mode k clicked: revert `zeros` and add k to `clicks`.
                sc.zeros.pop();
                sc.clicks.push(k);
                p_prev = (p_prev - p0).max(1e-300);
                *slot = true;
            }
        }

        let mut out = vec![false; m];
        for (pos, &orig_mode) in order.iter().enumerate() {
            out[orig_mode] = sc.res_sorted[pos];
        }
        out
    };

    if shots >= GBS_PAR_MIN_SHOTS {
        let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
        Ok(seeds
            .into_par_iter()
            .map_init(
                || ThresholdShotScratch::new(m, dim),
                |sc, seed| {
                    let mut local_rng = StdRng::seed_from_u64(seed);
                    draw_one(&mut local_rng, sc)
                },
            )
            .collect())
    } else {
        let mut sc = ThresholdShotScratch::new(m, dim);
        let mut out = Vec::with_capacity(shots);
        for _ in 0..shots {
            let mut local_rng = StdRng::seed_from_u64(rng.random());
            out.push(draw_one(&mut local_rng, &mut sc));
        }
        Ok(out)
    }
}

/// Precomputed single-pass factorization data for all `m` PNR chain-rule steps.
///
/// Using interleaved mode ordering `(x_0, p_0, …, x_{m-1}, p_{m-1})`:
/// - `M = T + I = U Uᵀ` (upper-triangular reverse Cholesky `U`).
/// - `P = M⁻¹ = (T + I)⁻¹`: by the Schur-complement identity, the leading
///   `2(k+1) × 2(k+1)` block of `P` equals `(V_cond^{(k)} + I)⁻¹` for every
///   step `k = 0..m`.
/// - Therefore `B^{(k)}` is simply the leading `(k+1) × (k+1)` principal
///   submatrix of the single symmetric matrix `B`, and `γ_1^{(k)}[i]` is read
///   directly from `y = P_{AA} μ^{(k)}` via `y_{2i} + i y_{2i+1}`.
struct PnrPrecomp {
    /// Column-major upper-triangular `U` (`dim × dim`, column `c` stored at
    /// `u_cols[c * dim + r]` for `r <= c`).
    u_cols: Vec<f64>,
    /// First non-zero row index in column `c` of `U` (gives `O(b)` updates on
    /// banded covariances).
    u_col_first_row: Vec<usize>,
    /// Row-major symmetric precision matrix `P = (T + I)⁻¹` (`dim × dim`).
    p_mat: Vec<f64>,
    /// First and past-the-end non-zero column bounds per row of `P`.
    p_row_span: Vec<(usize, usize)>,
    /// Single symmetric `m × m` Bargmann/loop-hafnian matrix `B`.
    b_mat: Vec<C64>,
    /// Adjacency list of modes `j != i` with `|B[i, j]| > GBS_SPARSE_TOL` for
    /// exact connected-component pruning of the active submatrix.
    b_adj: Vec<Vec<usize>>,
}

/// Draw `shots` exact photon-number-resolving (PNR) GBS samples (`Vec<usize>`
/// of length `state.n_modes()`) from any Gaussian state (pure, mixed, lossy, or
/// displaced) via the Quesada–Arrazola (2020) heterodyne-conditioned pure-state
/// chain rule.
///
/// Pure states bypass the Williamson decomposition directly. Banded/local
/// Gaussian states preserve their natural banded mode ordering so the
/// reverse-Cholesky updates and active connected components stay narrow.
///
/// `max_photons` caps the per-mode photon number sampled at each step
/// (if `None`, chosen automatically from the state's maximum mode mean photon
/// number).
pub fn sample_gbs_pnr<R: Rng + ?Sized>(
    state: &GaussianState,
    max_photons: Option<usize>,
    shots: usize,
    rng: &mut R,
) -> Result<Vec<Vec<usize>>, Error> {
    let m = state.n_modes();
    if shots == 0 {
        return Ok(Vec::new());
    }
    if m == 0 {
        return Ok(vec![Vec::new(); shots]);
    }

    // Preserve natural mode order when the covariance is strictly product or
    // narrowly banded (keeps `U` banded and correlated modes adjacent);
    // otherwise sort by increasing mean photon number so early modes stay
    // mostly at 0 photons and hit the O(cutoff) 1-mode Hermite fast path.
    let mode_means: Vec<f64> = (0..m).map(|i| state.mean_photons(i)).collect();
    let bw = covariance_bandwidth(state.cov(), m);
    let preserve_banded_order = bw == 0 || (bw <= 8 && bw * 4 <= m);
    let mut order: Vec<usize> = (0..m).collect();
    if !preserve_banded_order {
        order.sort_by(|&a, &b| mode_means[a].total_cmp(&mode_means[b]));
    }

    let ordered_state = if preserve_banded_order {
        None
    } else {
        Some(state.reduced(&order)?)
    };
    let st = ordered_state.as_ref().unwrap_or(state);

    let max_nbar = mode_means.iter().copied().fold(0.0f64, f64::max);
    let cutoff = max_photons.unwrap_or_else(|| {
        ((max_nbar + 6.0 * (max_nbar + 1.0).sqrt() + 8.0).ceil() as usize).max(16)
    });

    // Decompose V = T + W where T is pure (T Ω Tᵀ = Ω) and W ≽ 0.
    // Fast symplectic check skips O(m³) Williamson decomposition on pure states.
    let dim = 2 * m;
    let (t_cov, w_chol) = if is_pure_covariance(st.cov(), m) {
        (st.cov().to_vec(), None)
    } else {
        let (t, w) = williamson_pure_decomposition(st.cov(), m)?;
        let lw = cholesky_real_psd(&w, dim);
        (t, Some(lw))
    };

    let base_mu_inter = xxpp_vec_to_interleaved(st.means(), m);
    let pre = build_pnr_precomp(&t_cov, m)?;

    // Keep inner batched loop hafnian eligible for work-stealing: small steps
    // stay sequential via `BATCH_PAR_MIN_WORK`, while rare heavy-tail outlier
    // shots can spread their large Glynn grid across idle worker cores.
    let inner_parallel = true;

    struct PnrShotScratch {
        mu_k: Vec<f64>,
        z_w: Vec<f64>,
        z_het: Vec<f64>,
        sampled: Vec<usize>,
        probs: Vec<f64>,
        active: Vec<usize>,
        bfs_queue: Vec<usize>,
        visited: Vec<u32>,
        visit_stamp: u32,
        b_sub: Vec<C64>,
        g_sub: Vec<C64>,
        fixed_rep: Vec<usize>,
    }
    impl PnrShotScratch {
        fn new(m: usize, dim: usize, cutoff: usize, has_w: bool) -> Self {
            PnrShotScratch {
                mu_k: vec![0.0; dim],
                z_w: if has_w { vec![0.0; dim] } else { Vec::new() },
                z_het: vec![0.0; dim],
                sampled: vec![0usize; m],
                probs: Vec::with_capacity(cutoff + 1),
                active: Vec::with_capacity(m),
                bfs_queue: Vec::with_capacity(m),
                visited: vec![0u32; m],
                visit_stamp: 0,
                b_sub: Vec::with_capacity(m * m),
                g_sub: Vec::with_capacity(m),
                fixed_rep: Vec::with_capacity(m),
            }
        }
    }

    let draw_one =
        |local_rng: &mut StdRng, sc: &mut PnrShotScratch| -> Result<Vec<usize>, Error> {
            // Step 0: draw pure displacement μ_shot = μ + L_W z_w (if mixed),
            // stored in interleaved mode order `(x_0, p_0, …, x_{m-1}, p_{m-1})`.
            sc.mu_k.copy_from_slice(&base_mu_inter);
            if let Some(lw) = &w_chol {
                for zi in &mut sc.z_w {
                    *zi = StandardNormal.sample(local_rng);
                }
                for mode in 0..m {
                    let mut add_x = 0.0;
                    let row_x = mode * dim;
                    for (c, &zc) in sc.z_w[..=mode].iter().enumerate() {
                        add_x += lw[row_x + c] * zc;
                    }
                    sc.mu_k[2 * mode] += add_x;

                    let p_row_idx = m + mode;
                    let mut add_p = 0.0;
                    let row_p = p_row_idx * dim;
                    for (c, &zc) in sc.z_w[..=p_row_idx].iter().enumerate() {
                        add_p += lw[row_p + c] * zc;
                    }
                    sc.mu_k[2 * mode + 1] += add_p;
                }
            }

            // Step 1: draw standard normal heterodyne innovations z[2..2m] for modes
            // 1..m, and form initial μ^{(0)} = μ_shot + U_{:, 2..2m} z[2..2m].
            for zi in &mut sc.z_het[2..] {
                *zi = StandardNormal.sample(local_rng);
            }
            for (c, &zc) in sc.z_het.iter().enumerate().skip(2) {
                let col_off = c * dim;
                let r_start = pre.u_col_first_row[c];
                for (r, slot) in sc.mu_k[r_start..=c].iter_mut().enumerate() {
                    *slot += pre.u_cols[col_off + r_start + r] * zc;
                }
            }

            // Step 2: sample n_0, ..., n_{m-1} sequentially.
            sc.sampled.fill(0);
            let mut n_prev = 0usize;

            for k in 0..m {
                // Moving from k-1 to k drops mode k from the conditioned suffix C:
                // subtract columns 2k and 2k+1 of U from mu_k in O(band).
                if k > 0 {
                    for c in [2 * k, 2 * k + 1] {
                        let zc = sc.z_het[c];
                        let col_off = c * dim;
                        let r_start = pre.u_col_first_row[c];
                        for (r, slot) in sc.mu_k[r_start..=c].iter_mut().enumerate() {
                            *slot -= pre.u_cols[col_off + r_start + r] * zc;
                        }
                    }
                }
                let a_dim = 2 * (k + 1);

                // Collect the connected component of mode `k` inside the active
                // set `{j < k : sampled[j] > 0} ∪ {k}` under `B`. Any disconnected
                // active component factors out of the loop hafnian identically and
                // cancels on normalisation.
                sc.active.clear();
                if n_prev == 0 {
                    sc.active.push(k);
                } else {
                    sc.visit_stamp = sc.visit_stamp.wrapping_add(1);
                    if sc.visit_stamp == 0 {
                        sc.visited.fill(0);
                        sc.visit_stamp = 1;
                    }
                    let stamp = sc.visit_stamp;
                    sc.bfs_queue.clear();
                    sc.visited[k] = stamp;
                    sc.bfs_queue.push(k);
                    let mut head = 0usize;
                    while head < sc.bfs_queue.len() {
                        let u = sc.bfs_queue[head];
                        head += 1;
                        sc.active.push(u);
                        for &v in &pre.b_adj[u] {
                            if v < k && sc.sampled[v] > 0 && sc.visited[v] != stamp {
                                sc.visited[v] = stamp;
                                sc.bfs_queue.push(v);
                            }
                        }
                    }
                    if sc.active.len() > 1 {
                        sc.active.sort_unstable();
                    }
                }

                sc.probs.clear();
                let mut sum_w = 0.0f64;

                if sc.active.len() == 1 {
                    // Fast path: 1-mode Hermite recurrence in O(cutoff).
                    let gamma_k = compute_gamma1_entry(&pre, dim, &sc.mu_k, a_dim, k);
                    let hs = hermite_1mode_normalized(pre.b_mat[k * m + k], gamma_k, cutoff);
                    for h in hs {
                        let w = h.norm_sqr();
                        sc.probs.push(w);
                        sum_w += w;
                    }
                } else {
                    // Batched active-mode normalized loop hafnian over `active`
                    // (sorted ascending, so variable mode `k` is last).
                    let ka = sc.active.len();
                    debug_assert_eq!(sc.active[ka - 1], k);
                    sc.b_sub.clear();
                    sc.g_sub.clear();
                    sc.fixed_rep.clear();
                    for &mr in &sc.active[..ka - 1] {
                        sc.fixed_rep.push(sc.sampled[mr]);
                    }
                    for &mr in &sc.active {
                        sc.g_sub.push(compute_gamma1_entry(&pre, dim, &sc.mu_k, a_dim, mr));
                        let row = mr * m;
                        for &mc in &sc.active {
                            sc.b_sub.push(pre.b_mat[row + mc]);
                        }
                    }
                    debug_assert_eq!(sc.b_sub.len(), ka * ka);
                    let hs = loop_hafnian_batch_normalized_unchecked(
                        &sc.b_sub,
                        &sc.g_sub,
                        &sc.fixed_rep,
                        cutoff,
                        inner_parallel,
                    );
                    for h in hs {
                        let w = h.norm_sqr();
                        sc.probs.push(w);
                        sum_w += w;
                    }
                }

                if !sum_w.is_finite() || sum_w <= 0.0 {
                    return Err(Error::NotConverged(format!(
                        "GBS PNR conditional distribution at mode {k} has invalid total weight {sum_w}"
                    )));
                }

                let u = local_rng.random::<f64>() * sum_w;
                let mut cum = 0.0;
                let last_nonzero = sc.probs.iter().rposition(|&w| w > 0.0).unwrap_or(0);
                let mut chosen = last_nonzero;
                for (nk, &w) in sc.probs.iter().enumerate() {
                    cum += w;
                    if u < cum {
                        chosen = nk;
                        break;
                    }
                }
                sc.sampled[k] = chosen;
                n_prev += chosen;
            }

            if preserve_banded_order {
                Ok(sc.sampled.clone())
            } else {
                let mut out = vec![0usize; m];
                for (pos, &orig_mode) in order.iter().enumerate() {
                    out[orig_mode] = sc.sampled[pos];
                }
                Ok(out)
            }
        };

    let has_w = w_chol.is_some();
    if shots >= GBS_PAR_MIN_SHOTS {
        let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
        seeds
            .into_par_iter()
            .map_init(
                || PnrShotScratch::new(m, dim, cutoff, has_w),
                |sc, seed| {
                    let mut local_rng = StdRng::seed_from_u64(seed);
                    draw_one(&mut local_rng, sc)
                },
            )
            .collect()
    } else {
        let mut sc = PnrShotScratch::new(m, dim, cutoff, has_w);
        let mut out = Vec::with_capacity(shots);
        for _ in 0..shots {
            let mut local_rng = StdRng::seed_from_u64(rng.random());
            out.push(draw_one(&mut local_rng, &mut sc)?);
        }
        Ok(out)
    }
}

/// Convert ideal photon-number samples into pseudo-PNR (multiplexed threshold
/// detector) click counts.
///
/// Each mode's `n` photons independently survive with detector efficiency
/// `efficiency ∈ [0, 1]` and are uniformly routed onto `n_detectors >= 1`
/// threshold detectors; the recorded outcome is the number of distinct
/// detectors that click (in `0..=n_detectors`).
pub fn pseudo_pnr<R: Rng + ?Sized>(
    samples: &[Vec<usize>],
    n_detectors: usize,
    efficiency: f64,
    rng: &mut R,
) -> Result<Vec<Vec<usize>>, Error> {
    if n_detectors == 0 {
        return Err(Error::InvalidArgument(
            "pseudo_pnr requires n_detectors >= 1".into(),
        ));
    }
    if !efficiency.is_finite() || !(0.0..=1.0).contains(&efficiency) {
        return Err(Error::InvalidArgument(format!(
            "pseudo_pnr efficiency must be in [0, 1], got {efficiency}"
        )));
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }

    let convert_shot = |row: &[usize],
                        local_rng: &mut StdRng,
                        seen: &mut Vec<u32>,
                        stamp: &mut u32,
                        sparse_bins: &mut Vec<usize>|
     -> Result<Vec<usize>, Error> {
        let mut out = Vec::with_capacity(row.len());
        for &n in row {
            out.push(pseudo_pnr_mode(
                n,
                n_detectors,
                efficiency,
                local_rng,
                seen,
                stamp,
                sparse_bins,
            )?);
        }
        Ok(out)
    };

    if samples.len() >= PSEUDO_PNR_PAR_MIN_SHOTS {
        let seeds: Vec<u64> = (0..samples.len()).map(|_| rng.random()).collect();
        samples
            .par_iter()
            .zip(seeds.into_par_iter())
            .map_init(
                || (Vec::<u32>::new(), 0u32, Vec::<usize>::new()),
                |(seen, stamp, sparse_bins), (row, seed)| {
                    let mut local_rng = StdRng::seed_from_u64(seed);
                    convert_shot(row, &mut local_rng, seen, stamp, sparse_bins)
                },
            )
            .collect()
    } else {
        let mut seen = Vec::new();
        let mut stamp = 0u32;
        let mut sparse_bins = Vec::new();
        let mut out = Vec::with_capacity(samples.len());
        for row in samples {
            let mut local_rng = StdRng::seed_from_u64(rng.random());
            out.push(convert_shot(
                row,
                &mut local_rng,
                &mut seen,
                &mut stamp,
                &mut sparse_bins,
            )?);
        }
        Ok(out)
    }
}

#[inline]
fn pseudo_pnr_mode<R: Rng + ?Sized>(
    n: usize,
    n_detectors: usize,
    efficiency: f64,
    rng: &mut R,
    seen: &mut Vec<u32>,
    stamp: &mut u32,
    sparse_bins: &mut Vec<usize>,
) -> Result<usize, Error> {
    if n == 0 || efficiency == 0.0 {
        return Ok(0);
    }
    let n_surv = if efficiency == 1.0 {
        n
    } else if n <= 32 {
        let mut s = 0usize;
        for _ in 0..n {
            if rng.random::<f64>() < efficiency {
                s += 1;
            }
        }
        s
    } else {
        let dist = Binomial::new(n as u64, efficiency).map_err(|e| {
            Error::InvalidArgument(format!("invalid pseudo_pnr binomial parameters: {e}"))
        })?;
        dist.sample(rng) as usize
    };
    if n_surv <= 1 {
        return Ok(n_surv);
    }
    if n_detectors == 1 {
        return Ok(1);
    }
    if n_detectors <= 64 {
        let full_mask: u64 = if n_detectors == 64 {
            u64::MAX
        } else {
            (1u64 << n_detectors) - 1
        };
        let mut mask = 0u64;
        for _ in 0..n_surv {
            let bin = rng.random_range(0..n_detectors);
            mask |= 1u64 << bin;
            if mask == full_mask {
                return Ok(n_detectors);
            }
        }
        Ok(mask.count_ones() as usize)
    } else if n_surv.saturating_mul(4) < n_detectors && n_surv <= PSEUDO_PNR_MAX_DENSE_DETECTORS {
        // Sparse regime: avoid allocating O(n_detectors) memory by sorting the
        // `n_surv` drawn detector indices directly.
        sparse_bins.clear();
        sparse_bins.reserve(n_surv);
        for _ in 0..n_surv {
            sparse_bins.push(rng.random_range(0..n_detectors));
        }
        sparse_bins.sort_unstable();
        let mut clicks = 1usize;
        for pair in sparse_bins.windows(2) {
            if pair[0] != pair[1] {
                clicks += 1;
            }
        }
        Ok(clicks)
    } else if n_detectors <= PSEUDO_PNR_MAX_DENSE_DETECTORS {
        if seen.len() < n_detectors {
            seen.resize(n_detectors, 0);
        }
        *stamp = stamp.wrapping_add(1);
        if *stamp == 0 {
            seen[..n_detectors].fill(0);
            *stamp = 1;
        }
        let s = *stamp;
        let mut clicks = 0usize;
        for _ in 0..n_surv {
            let bin = rng.random_range(0..n_detectors);
            if seen[bin] != s {
                seen[bin] = s;
                clicks += 1;
                if clicks == n_detectors {
                    return Ok(n_detectors);
                }
            }
        }
        Ok(clicks)
    } else {
        Err(Error::InvalidArgument(format!(
            "pseudo_pnr n_detectors={n_detectors} with {n_surv} surviving photons exceeds dense detector limit ({PSEUDO_PNR_MAX_DENSE_DETECTORS})"
        )))
    }
}

#[inline]
fn compute_gamma1_entry(
    pre: &PnrPrecomp,
    dim: usize,
    mu_k: &[f64],
    a_dim: usize,
    mode: usize,
) -> C64 {
    let rx = 2 * mode;
    let rp = rx + 1;
    let (xs, xe) = pre.p_row_span[rx];
    let xe = xe.min(a_dim);
    let mut yx = 0.0;
    if xs < xe {
        let row = &pre.p_mat[rx * dim + xs..rx * dim + xe];
        let mu_s = &mu_k[xs..xe];
        for (&p, &m_val) in row.iter().zip(mu_s.iter()) {
            yx += p * m_val;
        }
    }
    let (ps, pe) = pre.p_row_span[rp];
    let pe = pe.min(a_dim);
    let mut yp = 0.0;
    if ps < pe {
        let row = &pre.p_mat[rp * dim + ps..rp * dim + pe];
        let mu_s = &mu_k[ps..pe];
        for (&p, &m_val) in row.iter().zip(mu_s.iter()) {
            yp += p * m_val;
        }
    }
    C64::new(yx, yp)
}

fn xxpp_vec_to_interleaved(mu_xxpp: &[f64], m: usize) -> Vec<f64> {
    let mut out = vec![0.0; 2 * m];
    for i in 0..m {
        out[2 * i] = mu_xxpp[i];
        out[2 * i + 1] = mu_xxpp[m + i];
    }
    out
}

/// Fast `O(m³)` BLAS-3 check for pure Gaussian covariance: `V Ω Vᵀ = Ω`.
fn is_pure_covariance(cov: &[f64], m: usize) -> bool {
    if m == 0 {
        return true;
    }
    let dim = 2 * m;
    let mut v_max = 0.0f64;
    let v = Mat::from_fn(dim, dim, |r, c| {
        let val = cov[r * dim + c];
        let a = val.abs();
        if a > v_max {
            v_max = a;
        }
        val
    });
    if !v_max.is_finite() {
        return false;
    }
    // V * Ω in xxpp ordering: columns 0..m become -V[:, m..2m], columns m..2m become V[:, 0..m].
    let v_omega = Mat::from_fn(dim, dim, |r, c| {
        if c < m {
            -cov[r * dim + (m + c)]
        } else {
            cov[r * dim + (c - m)]
        }
    });
    let prod = &v_omega * v.transpose();
    let tol = 1e-9 * (1.0 + v_max * v_max).min(1e3);
    for r in 0..dim {
        for c in 0..dim {
            let want = if r < m && c == m + r {
                1.0
            } else if r >= m && c + m == r {
                -1.0
            } else {
                0.0
            };
            let err = (prod[(r, c)] - want).abs();
            if !err.is_finite() || err > tol {
                return false;
            }
        }
    }
    true
}

/// Mode bandwidth `max |i - j|` of the `2 × 2` mode blocks in `cov` (`xxpp`).
fn covariance_bandwidth(cov: &[f64], m: usize) -> usize {
    let dim = 2 * m;
    let mut bw = 0usize;
    for i in 0..m {
        for j in (i + 1 + bw)..m {
            let max_blk = cov[i * dim + j]
                .abs()
                .max(cov[i * dim + (m + j)].abs())
                .max(cov[(m + i) * dim + j].abs())
                .max(cov[(m + i) * dim + (m + j)].abs());
            if max_blk > 1e-13 {
                bw = j - i;
            }
        }
    }
    bw
}

/// Single `O(m³)` reverse-Cholesky + inverse precomputation for all `m` steps.
fn build_pnr_precomp(t_cov: &[f64], m: usize) -> Result<PnrPrecomp, Error> {
    let dim = 2 * m;
    let mut idx = Vec::with_capacity(dim);
    for mode in 0..m {
        idx.push(mode);
        idx.push(m + mode);
    }

    // Reversed interleaved matrix M_rev = J (T_inter + I) J.
    let m_rev = Mat::from_fn(dim, dim, |r, c| {
        let ir = dim - 1 - r;
        let ic = dim - 1 - c;
        let mut v = t_cov[idx[ir] * dim + idx[ic]];
        if ir == ic {
            v += 1.0;
        }
        v
    });

    let llt_rev = m_rev.llt(Side::Lower).map_err(|_| {
        Error::InvalidArgument("Gaussian covariance T + I is not positive definite".into())
    })?;
    let l_rev = llt_rev.L();

    // U = J L_rev J is upper triangular with U Uᵀ = T_inter + I.
    // Store U column-major for contiguous AXPY updates in `draw_one`.
    let mut u_cols = vec![0.0; dim * dim];
    let mut u_col_first_row = vec![0usize; dim];
    for c in 0..dim {
        let mut first = c;
        for r in 0..=c {
            let val = l_rev[(dim - 1 - r, dim - 1 - c)];
            u_cols[c * dim + r] = val;
            if val.abs() > GBS_SPARSE_TOL && r < first {
                first = r;
            }
        }
        u_col_first_row[c] = first;
    }

    // P = (T_inter + I)⁻¹ = J M_rev⁻¹ J via the same Cholesky factor!
    let mut inv_rev = Mat::<f64>::identity(dim, dim);
    llt_rev.solve_in_place(inv_rev.as_mut());

    let mut p_mat = vec![0.0; dim * dim];
    let mut p_row_span = vec![(0usize, 0usize); dim];
    for r in 0..dim {
        let mut min_c = dim;
        let mut max_c = 0usize;
        for c in 0..dim {
            let val =
                0.5 * (inv_rev[(dim - 1 - r, dim - 1 - c)] + inv_rev[(dim - 1 - c, dim - 1 - r)]);
            p_mat[r * dim + c] = val;
            if val.abs() > GBS_SPARSE_TOL {
                if c < min_c {
                    min_c = c;
                }
                if c + 1 > max_c {
                    max_c = c + 1;
                }
            }
        }
        p_row_span[r] = if min_c < max_c {
            (min_c, max_c)
        } else {
            (0, 0)
        };
    }

    // Extract symmetric B[i, j] = (P_{2i+1,2j+1} - P_{2i,2j}) - i (P_{2i,2j+1} + P_{2i+1,2j}).
    let mut b_mat = vec![C64::new(0.0, 0.0); m * m];
    let mut b_adj = vec![Vec::new(); m];
    for i in 0..m {
        for j in i..m {
            let pxx = p_mat[(2 * i) * dim + (2 * j)];
            let pxp = p_mat[(2 * i) * dim + (2 * j + 1)];
            let ppx = p_mat[(2 * i + 1) * dim + (2 * j)];
            let ppp = p_mat[(2 * i + 1) * dim + (2 * j + 1)];
            let val = C64::new(ppp - pxx, -(pxp + ppx));
            b_mat[i * m + j] = val;
            b_mat[j * m + i] = val;
            if i != j && val.norm() > GBS_SPARSE_TOL {
                b_adj[i].push(j);
                b_adj[j].push(i);
            }
        }
    }

    Ok(PnrPrecomp {
        u_cols,
        u_col_first_row,
        p_mat,
        p_row_span,
        b_mat,
        b_adj,
    })
}

/// Williamson pure-state decomposition `V = T + W` where `T = S S^T` is a pure
/// Gaussian covariance matrix (`det T = 1`) and `W = V - T ≽ 0`.
fn williamson_pure_decomposition(cov: &[f64], m: usize) -> Result<(Vec<f64>, Vec<f64>), Error> {
    let dim = 2 * m;
    let v_mat = Mat::from_fn(dim, dim, |r, c| cov[r * dim + c]);
    let eig = v_mat
        .self_adjoint_eigen(Side::Lower)
        .map_err(|_| Error::NotConverged("Williamson eigendecomposition failed".into()))?;
    let u = eig.U();
    let s = eig.S().column_vector();

    let u_sqrt = Mat::from_fn(dim, dim, |i, k| u[(i, k)] * s[k].max(1e-14).sqrt());
    let u_inv_sqrt = Mat::from_fn(dim, dim, |i, k| u[(i, k)] / s[k].max(1e-14).sqrt());
    let v_sqrt = &u_sqrt * u.transpose();
    let v_inv_sqrt = &u_inv_sqrt * u.transpose();

    // K = V^{-1/2} Ω V^{-1/2} (real skew-symmetric); H = i K is Hermitian with
    // eigenvalue pairs ±(1 / d_j).
    let v_inv_sqrt_omega = Mat::from_fn(dim, dim, |r, c| {
        if c < m {
            -v_inv_sqrt[(r, m + c)]
        } else {
            v_inv_sqrt[(r, c - m)]
        }
    });
    let k_real = &v_inv_sqrt_omega * &v_inv_sqrt;
    let h_herm = Mat::from_fn(dim, dim, |r, c| C64::new(0.0, k_real[(r, c)]));
    let heig = h_herm.self_adjoint_eigen(Side::Lower).map_err(|_| {
        Error::NotConverged("Williamson symplectic eigendecomposition failed".into())
    })?;
    let hu = heig.U();
    let hs = heig.S().column_vector();

    // |H| = Σ_{k=m}^{2m-1} 2 λ_k Re(w_k w_k†) = 2 (Re W_pos)(Re W_pos)ᵀ + 2 (Im W_pos)(Im W_pos)ᵀ.
    let w_re = Mat::from_fn(dim, m, |i, j| {
        let lam = hs[m + j].re.abs().min(1.0);
        hu[(i, m + j)].re * (2.0 * lam).sqrt()
    });
    let w_im = Mat::from_fn(dim, m, |i, j| {
        let lam = hs[m + j].re.abs().min(1.0);
        hu[(i, m + j)].im * (2.0 * lam).sqrt()
    });
    let abs_h = &w_re * w_re.transpose() + &w_im * w_im.transpose();

    let t_mat = &v_sqrt * &abs_h * &v_sqrt;
    let mut t_vec = vec![0.0; dim * dim];
    let mut w_vec = vec![0.0; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            let trc = 0.5 * (t_mat[(r, c)] + t_mat[(c, r)]);
            t_vec[r * dim + c] = trc;
            w_vec[r * dim + c] = cov[r * dim + c] - trc;
        }
    }
    Ok((t_vec, w_vec))
}

fn cholesky_real_psd(a: &[f64], dim: usize) -> Vec<f64> {
    let mut l = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..i {
            let dj = l[j * dim + j];
            if dj <= 1e-14 {
                l[i * dim + j] = 0.0;
                continue;
            }
            let mut s = a[i * dim + j];
            for k in 0..j {
                s -= l[i * dim + k] * l[j * dim + k];
            }
            l[i * dim + j] = s / dj;
        }
        let mut diag = a[i * dim + i];
        for k in 0..i {
            let v = l[i * dim + k];
            diag -= v * v;
        }
        l[i * dim + i] = diag.max(0.0).sqrt();
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::{CvChannel, ModeCircuit};
    use std::collections::HashMap;

    #[test]
    fn gbs_threshold_sampler_matches_exact_tvd_pure_and_mixed() {
        let mut c = ModeCircuit::new(3);
        c.squeeze(0.5, 0.2, 0)
            .squeeze(0.4, -0.5, 1)
            .squeeze(0.35, 0.8, 2)
            .beam_splitter(0.7, 0.3, 0, 1)
            .beam_splitter(0.6, -0.4, 1, 2)
            .displace(0.3, 0.5, 0);

        let pure = GaussianState::from_circuit(&c).unwrap();
        let mut mixed = pure.clone();
        mixed
            .apply_channel(
                &CvChannel::ThermalLoss {
                    eta: 0.75,
                    mean_photons: 0.2,
                },
                1,
            )
            .unwrap();

        let mut rng = StdRng::seed_from_u64(42);
        let shots = 20_000;
        for (name, st) in [("pure", &pure), ("mixed", &mixed)] {
            let samples = sample_gbs_threshold(st, shots, &mut rng).unwrap();
            let mut counts: HashMap<Vec<bool>, usize> = HashMap::new();
            for s in samples {
                *counts.entry(s).or_insert(0) += 1;
            }
            let mut tvd = 0.0;
            for mask in 0..8usize {
                let pat = vec![mask & 1 != 0, (mask >> 1) & 1 != 0, (mask >> 2) & 1 != 0];
                let p_exact = st.threshold_probability(&pat).unwrap();
                let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
                tvd += (p_emp - p_exact).abs();
            }
            tvd *= 0.5;
            assert!(tvd < 0.02, "GBS threshold ({name}) TVD={tvd}");
        }
    }

    #[test]
    fn gbs_pnr_sampler_matches_exact_tvd_pure_displaced_and_mixed() {
        // 3-mode squeezed + displaced + BS (pure) AND with thermal loss (mixed).
        let mut c = ModeCircuit::new(3);
        c.squeeze(0.45, 0.3, 0)
            .squeeze(0.35, -0.6, 1)
            .squeeze(0.3, 0.2, 2)
            .beam_splitter(0.65, 0.4, 0, 1)
            .beam_splitter(0.5, -0.3, 1, 2)
            .displace(0.35, -0.2, 0);

        let pure = GaussianState::from_circuit(&c).unwrap();
        assert!(is_pure_covariance(pure.cov(), 3));

        let mut mixed = pure.clone();
        mixed
            .apply_channel(
                &CvChannel::ThermalLoss {
                    eta: 0.7,
                    mean_photons: 0.25,
                },
                0,
            )
            .unwrap();
        assert!(!is_pure_covariance(mixed.cov(), 3));

        let mut rng = StdRng::seed_from_u64(99);
        let shots = 20_000;
        for (name, st) in [("pure", &pure), ("mixed", &mixed)] {
            let samples = sample_gbs_pnr(st, Some(10), shots, &mut rng).unwrap();
            let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
            for s in samples {
                *counts.entry(s).or_insert(0) += 1;
            }
            let mut tvd = 0.0;
            for n0 in 0..4 {
                for n1 in 0..4 {
                    for n2 in 0..4 {
                        let pat = vec![n0, n1, n2];
                        let p_exact = st.fock_probability(&pat).unwrap();
                        let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
                        tvd += (p_emp - p_exact).abs();
                    }
                }
            }
            tvd *= 0.5;
            assert!(tvd < 0.025, "GBS PNR ({name}) TVD={tvd}");
        }
    }

    #[test]
    fn gbs_pnr_banded_and_disconnected_fast_path_scales_to_many_modes() {
        // 24 modes of disconnected 2-mode squeezed pairs (bandwidth 1, pure):
        // connected-component pruning keeps every loop hafnian <= 2 modes!
        let m = 24;
        let mut c = ModeCircuit::new(m);
        for i in (0..m).step_by(2) {
            c.squeeze(0.55, 0.2, i)
                .squeeze(0.45, -0.4, i + 1)
                .beam_splitter(0.6, 0.15, i, i + 1);
        }
        let st = GaussianState::from_circuit(&c).unwrap();
        assert!(is_pure_covariance(st.cov(), m));
        assert_eq!(covariance_bandwidth(st.cov(), m), 1);

        let mut rng = StdRng::seed_from_u64(123);
        let shots = 4_000;
        let samples = sample_gbs_pnr(&st, Some(12), shots, &mut rng).unwrap();
        assert_eq!(samples.len(), shots);

        // Verify empirical mean photon number per mode matches exact Gaussian mean.
        for mode in 0..m {
            let emp_mean = samples.iter().map(|s| s[mode] as f64).sum::<f64>() / (shots as f64);
            let exact_mean = st.mean_photons(mode);
            assert!(
                (emp_mean - exact_mean).abs() < 0.08,
                "mode {mode}: emp={emp_mean} exact={exact_mean}"
            );
        }
    }

    #[test]
    fn pseudo_pnr_matches_exact_analytic_mean_and_edge_cases() {
        let mut rng = StdRng::seed_from_u64(77);
        let shots = 20_000;
        let input = vec![vec![0, 1, 4, 8]; shots];

        for &k in &[1usize, 4, 8, 80] {
            for &eta in &[0.0f64, 0.75, 1.0] {
                let res = pseudo_pnr(&input, k, eta, &mut rng).unwrap();
                assert_eq!(res.len(), shots);
                for (col, &n) in [0usize, 1, 4, 8].iter().enumerate() {
                    let mut sum = 0.0;
                    for row in &res {
                        assert!(row[col] <= k && row[col] <= n);
                        sum += row[col] as f64;
                    }
                    let emp = sum / (shots as f64);
                    let want = (k as f64) * (1.0 - (1.0 - eta / (k as f64)).powi(n as i32));
                    assert!(
                        (emp - want).abs() < 0.03,
                        "k={k} eta={eta} n={n}: emp={emp} want={want}"
                    );
                }
            }
        }

        // Sparse huge n_detectors and huge photon count run in O(1) without OOM.
        let huge = pseudo_pnr(&[vec![1_000_000_000]], 16, 0.5, &mut rng).unwrap();
        assert_eq!(huge[0][0], 16);
        let sparse = pseudo_pnr(&[vec![5]], 100_000_000, 1.0, &mut rng).unwrap();
        assert!(sparse[0][0] >= 1 && sparse[0][0] <= 5);

        // Invalid parameters rejected cleanly.
        assert!(pseudo_pnr(&input[..1], 0, 1.0, &mut rng).is_err());
        assert!(pseudo_pnr(&input[..1], 4, -0.1, &mut rng).is_err());
        assert!(pseudo_pnr(&input[..1], 4, 1.1, &mut rng).is_err());
        assert!(pseudo_pnr(&input[..1], 4, f64::NAN, &mut rng).is_err());
    }

    #[test]
    fn gbs_pnr_shallow_brickwall_banded_covariance_matches_means() {
        // Depth-2 brickwall interferometer with non-uniform squeezing has
        // genuine entanglement and bounded covariance bandwidth (bw <= 3).
        let m = 16;
        let mut c = ModeCircuit::new(m);
        for i in 0..m {
            c.squeeze(0.25 + 0.05 * ((i % 4) as f64), 0.3 * (i as f64), i);
        }
        for i in (0..m).step_by(2) {
            c.beam_splitter(0.55, 0.2, i, i + 1);
        }
        for i in (1..m - 1).step_by(2) {
            c.beam_splitter(0.45, -0.3, i, i + 1);
        }
        let st = GaussianState::from_circuit(&c).unwrap();
        let bw = covariance_bandwidth(st.cov(), m);
        assert!(
            (2..=3).contains(&bw),
            "expected banded bw in 2..=3, got {bw}"
        );

        let mut rng = StdRng::seed_from_u64(314);
        let shots = 2_000;
        let samples = sample_gbs_pnr(&st, Some(10), shots, &mut rng).unwrap();
        for mode in 0..m {
            let emp = samples.iter().map(|s| s[mode] as f64).sum::<f64>() / (shots as f64);
            let exact = st.mean_photons(mode);
            assert!(
                (emp - exact).abs() < 0.08,
                "brickwall mode {mode}: emp={emp} exact={exact}"
            );
        }
    }
}
