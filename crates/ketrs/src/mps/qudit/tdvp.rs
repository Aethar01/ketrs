//! 2-site TDVP and GSE-1-site TDVP for mixed-dimension [`QuditMps`].
//!
//! Implements the second-order symmetric projector-splitting integrator
//! (Haegeman et al., Phys. Rev. B 94, 165116, 2016) with:
//! - exact 0-site backward bond evolution `H_0` for 1-site TDVP,
//! - exact 1-site backward site evolution `H_1` for 2-site TDVP,
//! - stored-basis reorthogonalised Krylov matrix-exponential with automatic
//!   substepping for arbitrary time-step sizes,
//! - standalone [`QuditMps::tdvp_step`] for time-dependent ramps `H(t)` and
//!   convenience [`QuditMps::tdvp`] loop with initial Krylov GSE steps.

use super::effective::{
    EffectiveOneSite, EffectiveTwoSite, EffectiveZeroSite, Env, update_left, update_right,
};
use super::mpo::QuditMpo;
use super::scalar::QuditScalar;
use super::{
    Absorb, QuditMps, QuditStorage, SiteTensor, canonicalize_right_sites, compress_sites,
    enrich_krylov_sites, split_two_site, two_site_vector,
};
use crate::error::Error;
use crate::statevector::evolve::{STEP_TOLERANCE, krylov_covers, krylov_partial_step};
use crate::statevector::krylov::{LinearOperator, axpy, breakdown, dot, norm, scale};
use num_complex::Complex64 as C64;

const ZERO: C64 = C64::new(0.0, 0.0);

/// Settings for [`QuditMps::tdvp_step`].
#[derive(Clone, Debug)]
pub struct QuditTdvpStepOptions {
    /// Maximum bond dimension for 2-site TDVP splits / auto-GSE (default `64`).
    pub max_bond: usize,
    /// Discarded-weight SVD cutoff for 2-site TDVP splits (default `1e-10`).
    pub cutoff: f64,
    /// Maximum Krylov subspace dimension per local exponential (default `14`).
    pub krylov_dim: usize,
    /// Use 1-site TDVP with exact `H_0` backward bond evolution (`Some(true)`),
    /// 2-site TDVP (`Some(false)`), or auto-select (`None`: 2-site when
    /// `max(dims) <= 4`, 1-site when `max(dims) > 4`).
    pub one_site: Option<bool>,
    /// Whether to automatically run Krylov GSE enrichment before the step when
    /// any interior bond is below its capacity (`None` enables auto-GSE
    /// automatically when bonds are below capacity; `Some(false)` disables it).
    pub auto_gse: Option<bool>,
}

impl Default for QuditTdvpStepOptions {
    fn default() -> Self {
        QuditTdvpStepOptions {
            max_bond: 64,
            cutoff: 1e-10,
            krylov_dim: 14,
            one_site: None,
            auto_gse: None,
        }
    }
}

/// Settings for [`QuditMps::tdvp`].
#[derive(Clone, Debug)]
pub struct QuditTdvpOptions {
    /// Maximum bond dimension (default `64`).
    pub max_bond: usize,
    /// Discarded-weight SVD cutoff for 2-site TDVP splits (default `1e-10`).
    pub cutoff: f64,
    /// Number of initial steps that run Krylov GSE enrichment before evolving
    /// (`None` enriches automatically while bonds are still growing, up to 4
    /// steps, stopping early once a GSE step adds no new directions).
    pub gse_steps: Option<usize>,
    /// Krylov perturbation weight for GSE enrichment (default `1e-5`).
    pub gse_eps: f64,
    /// Maximum Krylov subspace dimension per local exponential (default `14`).
    pub krylov_dim: usize,
    /// Use GSE-1-site TDVP (`Some(true)`), 2-site TDVP (`Some(false)`), or
    /// auto-select (`None`: 2-site when `max(dims) <= 4`, GSE-1-site when
    /// `max(dims) > 4`).
    pub one_site: Option<bool>,
}

impl Default for QuditTdvpOptions {
    fn default() -> Self {
        QuditTdvpOptions {
            max_bond: 64,
            cutoff: 1e-10,
            gse_steps: None,
            gse_eps: 1e-5,
            krylov_dim: 14,
            one_site: None,
        }
    }
}

impl QuditMps {
    /// Perform a single symmetric second-order TDVP step `exp(-i H dt)` under
    /// `mpo`, updating `self` in place.
    ///
    /// Designed so callers can evolve under arbitrary time-dependent ramps `H(t)`
    /// without rebuilding external solver state.
    pub fn tdvp_step(
        &mut self,
        mpo: &QuditMpo,
        dt: f64,
        options: &QuditTdvpStepOptions,
    ) -> Result<(), Error> {
        self.check_mpo(mpo)?;
        validate_step_options(dt, options.max_bond, options.cutoff, options.krylov_dim)?;

        self.promote_to_complex();
        let QuditStorage::Complex(sites) = &mut self.storage else {
            unreachable!("promoted to complex");
        };
        let n = sites.len();
        let max_d = sites.iter().map(|s| s.phys).max().unwrap_or(1);
        let one_site = options.one_site.unwrap_or(max_d > 4);
        canonicalize_right_sites(sites, &mut self.center);
        if one_site && n > 1 {
            let cur_max = sites[..n - 1].iter().map(|s| s.right).max().unwrap_or(1);
            if cur_max > options.max_bond {
                compress_sites(sites, &mut self.center, options.max_bond, options.cutoff);
            }
        }
        // Auto-GSE when bonds are still below capacity (no-op once bonds saturate max_bond).
        if n > 1 {
            let should_gse = match options.auto_gse {
                Some(v) => v,
                None => bonds_below_cap(sites, options.max_bond),
            };
            if should_gse {
                enrich_krylov_sites(sites, &mut self.center, mpo, 1e-5, options.max_bond);
            }
        }
        let mut left_envs: Vec<Option<Env<C64>>> = vec![None; n];
        let mut right_envs: Vec<Option<Env<C64>>> = vec![None; n];
        left_envs[0] = Some(Env::boundary());
        right_envs[n - 1] = Some(Env::boundary());
        let is_real = mpo.is_real();
        for i in (1..n).rev() {
            let prev = right_envs[i].as_ref().expect("right env");
            right_envs[i - 1] = Some(update_right(prev, &sites[i], &mpo.sites[i], is_real));
        }

        let resolved = ResolvedStepOptions {
            max_bond: options.max_bond,
            cutoff: options.cutoff,
            krylov_dim: options.krylov_dim,
            one_site,
        };
        tdvp_sweep_c64(
            sites,
            &mut self.center,
            mpo,
            &mut left_envs,
            &mut right_envs,
            dt,
            &resolved,
        )
    }

    /// Evolve `self` by `exp(-i H t_max)` in `n_steps` symmetric second-order
    /// TDVP steps, running Krylov GSE enrichment automatically while bonds are
    /// growing (or for an explicit `options.gse_steps` count).
    pub fn tdvp(
        &mut self,
        mpo: &QuditMpo,
        t_max: f64,
        n_steps: usize,
        options: &QuditTdvpOptions,
    ) -> Result<(), Error> {
        self.check_mpo(mpo)?;
        if n_steps == 0 {
            return Err(Error::InvalidArgument(
                "tdvp requires at least one step".into(),
            ));
        }
        if !t_max.is_finite() {
            return Err(Error::InvalidArgument("t_max must be finite".into()));
        }
        if !(options.gse_eps >= 0.0 && options.gse_eps.is_finite()) {
            return Err(Error::InvalidArgument(
                "gse_eps must be finite and non-negative".into(),
            ));
        }
        let dt = t_max / n_steps as f64;
        validate_step_options(dt, options.max_bond, options.cutoff, options.krylov_dim)?;

        self.promote_to_complex();
        let QuditStorage::Complex(sites) = &mut self.storage else {
            unreachable!("promoted to complex");
        };
        let n = sites.len();
        let max_d = sites.iter().map(|s| s.phys).max().unwrap_or(1);
        let one_site = options.one_site.unwrap_or(max_d > 4);
        canonicalize_right_sites(sites, &mut self.center);
        if one_site && n > 1 {
            let cur_max = sites[..n - 1].iter().map(|s| s.right).max().unwrap_or(1);
            if cur_max > options.max_bond {
                compress_sites(sites, &mut self.center, options.max_bond, options.cutoff);
            }
        }

        let resolved = ResolvedStepOptions {
            max_bond: options.max_bond,
            cutoff: options.cutoff,
            krylov_dim: options.krylov_dim,
            one_site,
        };
        let is_real = mpo.is_real();
        let mut left_envs: Vec<Option<Env<C64>>> = vec![None; n];
        let mut right_envs: Vec<Option<Env<C64>>> = vec![None; n];
        left_envs[0] = Some(Env::boundary());
        right_envs[n - 1] = Some(Env::boundary());
        let mut right_stale = true;
        let mut auto_gse_active = options.gse_steps.is_none();

        for step in 0..n_steps {
            if n > 1 {
                let run_gse = match options.gse_steps {
                    Some(limit) => step < limit,
                    None => auto_gse_active && step < 4 && bonds_below_cap(sites, options.max_bond),
                };
                if run_gse {
                    let before_bonds: Vec<usize> = sites[..n - 1].iter().map(|s| s.right).collect();
                    enrich_krylov_sites(
                        sites,
                        &mut self.center,
                        mpo,
                        options.gse_eps,
                        options.max_bond,
                    );
                    let after_bonds: Vec<usize> = sites[..n - 1].iter().map(|s| s.right).collect();
                    if after_bonds != before_bonds {
                        right_stale = true;
                    } else if options.gse_steps.is_none() {
                        auto_gse_active = false;
                    }
                }
            }
            if right_stale {
                right_envs[n - 1] = Some(Env::boundary());
                for i in (1..n).rev() {
                    let prev = right_envs[i].as_ref().expect("right env");
                    right_envs[i - 1] = Some(update_right(prev, &sites[i], &mpo.sites[i], is_real));
                }
                right_stale = false;
            }
            tdvp_sweep_c64(
                sites,
                &mut self.center,
                mpo,
                &mut left_envs,
                &mut right_envs,
                dt,
                &resolved,
            )?;
        }
        Ok(())
    }
}

struct ResolvedStepOptions {
    max_bond: usize,
    cutoff: f64,
    krylov_dim: usize,
    one_site: bool,
}

fn bonds_below_cap<T>(sites: &[SiteTensor<T>], max_bond: usize) -> bool {
    let n = sites.len();
    if n <= 1 {
        return false;
    }
    let mut left_cap = vec![1usize; n + 1];
    for i in 0..n {
        left_cap[i + 1] = left_cap[i].saturating_mul(sites[i].phys).min(max_bond);
    }
    let mut right_cap = vec![1usize; n + 1];
    for i in (0..n).rev() {
        right_cap[i] = right_cap[i + 1].saturating_mul(sites[i].phys).min(max_bond);
    }
    (0..n - 1).any(|i| sites[i].right < left_cap[i + 1].min(right_cap[i + 1]))
}

fn validate_step_options(
    dt: f64,
    max_bond: usize,
    cutoff: f64,
    krylov_dim: usize,
) -> Result<(), Error> {
    if !dt.is_finite() {
        return Err(Error::InvalidArgument("dt must be finite".into()));
    }
    if max_bond == 0 {
        return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
    }
    if !(cutoff >= 0.0 && cutoff.is_finite()) {
        return Err(Error::InvalidArgument(
            "cutoff must be finite and non-negative".into(),
        ));
    }
    if krylov_dim < 2 {
        return Err(Error::InvalidArgument(
            "krylov_dim must be at least 2".into(),
        ));
    }
    Ok(())
}

/// Run one symmetric second-order TDVP sweep of duration `dt`, assuming `sites`
/// is right-canonical at center `0` and `right_envs[0..n]` are valid.
/// Leaves `sites` right-canonical at center `0` with `right_envs[0..n]` valid.
fn tdvp_sweep_c64(
    sites: &mut [SiteTensor<C64>],
    center: &mut Option<usize>,
    mpo: &QuditMpo,
    left_envs: &mut [Option<Env<C64>>],
    right_envs: &mut [Option<Env<C64>>],
    dt: f64,
    options: &ResolvedStepOptions,
) -> Result<(), Error> {
    let n = sites.len();
    let is_real = mpo.is_real();
    if dt == 0.0 {
        return Ok(());
    }
    if n == 1 {
        let l_env = left_envs[0].as_ref().expect("left boundary");
        let r_env = right_envs[0].as_ref().expect("right boundary");
        let op = EffectiveOneSite::new(l_env, r_env, &mpo.sites[0], is_real, 1, 1);
        krylov_expm(&op, &mut sites[0].data, dt, options.krylov_dim)?;
        *center = Some(0);
        return Ok(());
    }

    let half = 0.5 * dt;
    if options.one_site {
        // Right half-sweep: i = 0 .. n-1.
        for i in 0..n {
            let (l, r) = (sites[i].left, sites[i].right);
            let l_env = left_envs[i].as_ref().expect("left env");
            let r_env = right_envs[i].as_ref().expect("right env");
            let op = EffectiveOneSite::new(l_env, r_env, &mpo.sites[i], is_real, l, r);
            // At the rightmost site, combine the right and left half-steps into a full `dt`.
            let step_t = if i + 1 == n { dt } else { half };
            krylov_expm(&op, &mut sites[i].data, step_t, options.krylov_dim)?;

            if i + 1 < n {
                // QR: A[i] = Q * C.
                let (q, c_mat) = C64::q_thin_qr(sites[i].as_left_matrix());
                let k = q.ncols();
                sites[i] = SiteTensor {
                    left: l,
                    phys: sites[i].phys,
                    right: k,
                    data: C64::mat_to_row_major(q.as_ref()),
                };
                let l_prev = left_envs[i].as_ref().expect("left env");
                let l_next = update_left(l_prev, &sites[i], &mpo.sites[i], is_real);
                // Backward 0-site bond evolution of C by -dt/2.
                let r_env_bond = right_envs[i].as_ref().expect("right env");
                let op0 = EffectiveZeroSite::new(&l_next, r_env_bond);
                let mut c_vec = C64::mat_to_row_major(c_mat.as_ref());
                krylov_expm(&op0, &mut c_vec, -half, options.krylov_dim)?;
                let c_ref = faer::MatRef::from_row_major_slice(&c_vec, k, r);
                let next_prod = C64::q_matmul(c_ref, sites[i + 1].as_right_matrix());
                sites[i + 1] = SiteTensor {
                    left: k,
                    phys: sites[i + 1].phys,
                    right: sites[i + 1].right,
                    data: C64::mat_to_row_major(next_prod.as_ref()),
                };
                left_envs[i + 1] = Some(l_next);
                right_envs[i] = None;
            }
        }
        *center = Some(n - 1);

        // Left half-sweep: i = n-1 down to 1.
        for i in (1..n).rev() {
            let (l, r) = (sites[i].left, sites[i].right);
            // LQ: A[i] = C * Q_R.
            let (c_mat, q_r) = C64::q_thin_lq(sites[i].as_right_matrix());
            let k = q_r.nrows();
            sites[i] = SiteTensor {
                left: k,
                phys: sites[i].phys,
                right: r,
                data: C64::mat_to_row_major(q_r.as_ref()),
            };
            let r_prev = right_envs[i].as_ref().expect("right env");
            let r_next = update_right(r_prev, &sites[i], &mpo.sites[i], is_real);
            // Backward 0-site bond evolution of C by -dt/2.
            let l_env_bond = left_envs[i].as_ref().expect("left env");
            let op0 = EffectiveZeroSite::new(l_env_bond, &r_next);
            let mut c_vec = C64::mat_to_row_major(c_mat.as_ref());
            krylov_expm(&op0, &mut c_vec, -half, options.krylov_dim)?;
            let c_ref = faer::MatRef::from_row_major_slice(&c_vec, l, k);
            let prev_prod = C64::q_matmul(sites[i - 1].as_left_matrix(), c_ref);
            sites[i - 1] = SiteTensor {
                left: sites[i - 1].left,
                phys: sites[i - 1].phys,
                right: k,
                data: C64::mat_to_row_major(prev_prod.as_ref()),
            };
            right_envs[i - 1] = Some(r_next);
            left_envs[i] = None;

            // Evolve site i - 1 forward by dt/2.
            let (l_p, r_p) = (sites[i - 1].left, sites[i - 1].right);
            let l_env = left_envs[i - 1].as_ref().expect("left env");
            let r_env = right_envs[i - 1].as_ref().expect("right env");
            let op1 = EffectiveOneSite::new(l_env, r_env, &mpo.sites[i - 1], is_real, l_p, r_p);
            krylov_expm(&op1, &mut sites[i - 1].data, half, options.krylov_dim)?;
        }
        *center = Some(0);
    } else {
        // 2-site right half-sweep: i = 0 .. n-1.
        for i in 0..n - 1 {
            let (l, d1, d2, r) = (
                sites[i].left,
                sites[i].phys,
                sites[i + 1].phys,
                sites[i + 1].right,
            );
            let mut theta = two_site_vector(&sites[i], &sites[i + 1]);
            let l_env = left_envs[i].as_ref().expect("left env");
            let r_env = right_envs[i + 1].as_ref().expect("right env");
            let op2 = EffectiveTwoSite::new(
                l_env,
                r_env,
                &mpo.sites[i],
                &mpo.sites[i + 1],
                is_real,
                l,
                r,
            );
            krylov_expm(&op2, &mut theta, half, options.krylov_dim)?;
            let (left_t, right_t) = split_two_site(
                &theta,
                l,
                d1,
                d2,
                r,
                options.max_bond,
                options.cutoff,
                Absorb::Right,
            );
            sites[i] = left_t;
            sites[i + 1] = right_t;
            let l_prev = left_envs[i].as_ref().expect("left env");
            left_envs[i + 1] = Some(update_left(l_prev, &sites[i], &mpo.sites[i], is_real));

            if i + 1 < n - 1 {
                // Backward 1-site evolution of site i + 1 by -dt/2.
                let (l1, r1) = (sites[i + 1].left, sites[i + 1].right);
                let l_env1 = left_envs[i + 1].as_ref().expect("left env");
                let r_env1 = right_envs[i + 1].as_ref().expect("right env");
                let op1 = EffectiveOneSite::new(l_env1, r_env1, &mpo.sites[i + 1], is_real, l1, r1);
                krylov_expm(&op1, &mut sites[i + 1].data, -half, options.krylov_dim)?;
                right_envs[i + 1] = None;
            }
        }
        *center = Some(n - 1);

        // 2-site left half-sweep: i = n-2 down to 0.
        for i in (0..n - 1).rev() {
            let (l, d1, d2, r) = (
                sites[i].left,
                sites[i].phys,
                sites[i + 1].phys,
                sites[i + 1].right,
            );
            let mut theta = two_site_vector(&sites[i], &sites[i + 1]);
            let l_env = left_envs[i].as_ref().expect("left env");
            let r_env = right_envs[i + 1].as_ref().expect("right env");
            let op2 = EffectiveTwoSite::new(
                l_env,
                r_env,
                &mpo.sites[i],
                &mpo.sites[i + 1],
                is_real,
                l,
                r,
            );
            krylov_expm(&op2, &mut theta, half, options.krylov_dim)?;
            let (left_t, right_t) = split_two_site(
                &theta,
                l,
                d1,
                d2,
                r,
                options.max_bond,
                options.cutoff,
                Absorb::Left,
            );
            sites[i] = left_t;
            sites[i + 1] = right_t;
            let r_prev = right_envs[i + 1].as_ref().expect("right env");
            right_envs[i] = Some(update_right(
                r_prev,
                &sites[i + 1],
                &mpo.sites[i + 1],
                is_real,
            ));

            if i > 0 {
                // Backward 1-site evolution of site i by -dt/2.
                let (l1, r1) = (sites[i].left, sites[i].right);
                let l_env1 = left_envs[i].as_ref().expect("left env");
                let r_env1 = right_envs[i].as_ref().expect("right env");
                let op1 = EffectiveOneSite::new(l_env1, r_env1, &mpo.sites[i], is_real, l1, r1);
                krylov_expm(&op1, &mut sites[i].data, -half, options.krylov_dim)?;
                left_envs[i] = None;
            }
        }
        *center = Some(0);
    }

    Ok(())
}

/// Apply `vec ← exp(-i op dt) vec` using a stored, fully reorthogonalised
/// Lanczos basis of size up to `krylov_dim` with automatic adaptive substepping.
pub(crate) fn krylov_expm(
    op: &impl LinearOperator<C64>,
    vec: &mut [C64],
    dt: f64,
    krylov_dim: usize,
) -> Result<(), Error> {
    let dim = vec.len();
    if dt == 0.0 || dim == 0 {
        return Ok(());
    }
    let tolerance = STEP_TOLERANCE;
    let mut remaining = dt;
    let max_m = krylov_dim.max(2).min(dim);
    let mut w = vec![ZERO; dim];

    while remaining != 0.0 {
        let beta0 = norm(vec);
        if beta0 == 0.0 {
            break;
        }
        let mut v0 = vec.to_vec();
        scale(&mut v0, C64::new(1.0 / beta0, 0.0));

        if dim == 1 {
            op.apply(&v0, &mut w);
            let e = dot(&v0, &w).re;
            let phase = C64::cis(-e * remaining);
            vec[0] *= phase;
            break;
        }

        let mut basis: Vec<Vec<C64>> = Vec::with_capacity(max_m);
        basis.push(v0);
        let mut alphas: Vec<f64> = Vec::with_capacity(max_m);
        let mut betas: Vec<f64> = Vec::with_capacity(max_m);
        let mut covered: Option<Vec<C64>> = None;

        for k in 0..max_m {
            op.apply(&basis[k], &mut w);
            let alpha = dot(&basis[k], &w).re;
            alphas.push(alpha);

            axpy(&mut w, C64::new(-alpha, 0.0), &basis[k]);
            if k > 0 {
                axpy(&mut w, C64::new(-betas[k - 1], 0.0), &basis[k - 1]);
            }
            // Full modified Gram-Schmidt reorthogonalisation (two passes).
            for _ in 0..2 {
                for q in &basis {
                    let c = dot(q, &w);
                    axpy(&mut w, -c, q);
                }
            }
            let beta = norm(&w);
            let m = k + 1;
            let closed = beta <= breakdown(&alphas) || m == dim;
            if closed || m >= 3 || m == max_m {
                let residual = if closed { 0.0 } else { beta };
                covered = krylov_covers(&alphas, &betas, residual, remaining, tolerance);
                if covered.is_some() || closed || m == max_m {
                    if covered.is_none() {
                        betas.push(beta);
                    }
                    break;
                }
            }
            betas.push(beta);
            scale(&mut w, C64::new(1.0 / beta, 0.0));
            basis.push(w);
            w = vec![ZERO; dim];
        }

        let m = alphas.len();
        let (step_dt, y) = match covered {
            Some(y) => (remaining, y),
            None => krylov_partial_step(
                &alphas,
                &betas[..m - 1],
                betas[m - 1],
                remaining,
                dt,
                tolerance,
            )?,
        };

        scale(vec, ZERO);
        for (k, q) in basis.iter().enumerate() {
            axpy(vec, y[k] * beta0, q);
        }
        remaining = if step_dt == remaining {
            0.0
        } else {
            remaining - step_dt
        };
    }
    Ok(())
}
