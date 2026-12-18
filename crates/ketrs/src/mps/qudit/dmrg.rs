//! 2-site DMRG and GSE-1-site DMRG for mixed-dimension [`QuditMps`].
//!
//! Uses a stored-basis reorthogonalised Lanczos eigensolver (avoiding a second
//! replay pass) over the sparse parallel effective Hamiltonians in
//! [`super::effective`], with an automatic real `f64` fast-path whenever both
//! the MPS and MPO are real.

use super::effective::{
    EffectiveOneSite, EffectiveTwoSite, Env, HasScratch, expectation_raw, update_left, update_right,
};
use super::mpo::QuditMpo;
use super::{
    Absorb, QuditMps, QuditStorage, SiteTensor, SplitOptions, canonicalize_right_sites,
    compress_sites, enrich_krylov_sites, norm_sqr_sites, scale_site, split_two_site,
    two_site_vector,
};
use crate::error::Error;
use crate::statevector::krylov::lanczos_lowest_stored;

/// Default relative singular-value cutoff for orthogonal Krylov directions kept
/// during GSE enrichment inside DMRG.
const DMRG_GSE_EPS: f64 = 1e-5;

/// Settings for [`QuditMps::dmrg`].
#[derive(Clone, Debug)]
pub struct QuditDmrgOptions {
    /// Maximum bond dimension kept on any bond (default `64`).
    pub max_bond: usize,
    /// Discarded-weight SVD cutoff (default `1e-10`).
    pub cutoff: f64,
    /// Maximum number of full sweeps (left-to-right + right-to-left, default `8`).
    pub n_sweeps: usize,
    /// Stop once a post-GSE sweep changes the energy by less than this (default `1e-8`).
    pub tol: f64,
    /// Number of initial sweeps that run Krylov GSE enrichment before sweeping
    /// (`None` picks `2` automatically for multi-site chains).
    pub gse_sweeps: Option<usize>,
    /// Run GSE-1-site DMRG (`Some(true)`), 2-site DMRG (`Some(false)`), or
    /// auto-select (`None`: 2-site when `max(dims) <= 4`, GSE-1-site when
    /// `max(dims) > 4`).
    pub one_site: Option<bool>,
    /// Maximum Lanczos Krylov subspace dimension per local eigensolve (default `12`).
    pub krylov_dim: usize,
}

impl Default for QuditDmrgOptions {
    fn default() -> Self {
        QuditDmrgOptions {
            max_bond: 64,
            cutoff: 1e-10,
            n_sweeps: 8,
            tol: 1e-8,
            gse_sweeps: None,
            one_site: None,
            krylov_dim: 12,
        }
    }
}

/// Result of [`QuditMps::dmrg`].
#[derive(Clone, Debug)]
pub struct QuditDmrgResult {
    /// Final ground-state energy estimate.
    pub energy: f64,
    /// Energy at the end of each sweep.
    pub sweep_energies: Vec<f64>,
    /// Whether the energy change dropped below [`QuditDmrgOptions::tol`] after
    /// completing all GSE sweeps.
    pub converged: bool,
}

impl QuditMps {
    /// Find the ground state of `mpo` by 2-site DMRG (`options.one_site = false`)
    /// or GSE-1-site DMRG (`options.one_site = true`), updating `self` in place.
    ///
    /// When `gse_mpo` is `Some(g)`, `g` is used for the initial `options.gse_sweeps`
    /// global subspace expansion steps; otherwise `mpo` itself is used.
    /// Automatically dispatches to the real `f64` fast-path whenever `self`,
    /// `mpo`, and `gse_mpo` (if provided) are all real.
    pub fn dmrg(
        &mut self,
        mpo: &QuditMpo,
        options: &QuditDmrgOptions,
        gse_mpo: Option<&QuditMpo>,
    ) -> Result<QuditDmrgResult, Error> {
        self.check_mpo(mpo)?;
        if let Some(g) = gse_mpo {
            self.check_mpo(g)?;
        }
        if options.max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(options.cutoff >= 0.0 && options.cutoff.is_finite()) {
            return Err(Error::InvalidArgument(
                "cutoff must be finite and non-negative".into(),
            ));
        }
        if !(options.tol >= 0.0 && options.tol.is_finite()) {
            return Err(Error::InvalidArgument(
                "tol must be finite and non-negative".into(),
            ));
        }
        if options.krylov_dim == 0 {
            return Err(Error::InvalidArgument(
                "krylov_dim must be at least 1".into(),
            ));
        }

        let use_real = self.is_real() && mpo.is_real() && gse_mpo.is_none_or(|g| g.is_real());
        if !use_real {
            self.promote_to_complex();
        }
        match &mut self.storage {
            QuditStorage::Real(sites) => dmrg_impl(sites, &mut self.center, mpo, options, gse_mpo),
            QuditStorage::Complex(sites) => {
                dmrg_impl(sites, &mut self.center, mpo, options, gse_mpo)
            }
        }
    }
}

fn dmrg_impl<T: HasScratch>(
    sites: &mut Vec<SiteTensor<T>>,
    center: &mut Option<usize>,
    mpo: &QuditMpo,
    options: &QuditDmrgOptions,
    gse_mpo: Option<&QuditMpo>,
) -> Result<QuditDmrgResult, Error> {
    let n = sites.len();
    let is_real = mpo.is_real();
    let local_tol = (options.tol * 1e-2).clamp(1e-13, 1e-10);

    // Ensure right-canonical form and unit norm at site 0.
    canonicalize_right_sites(sites, center);
    let nrm = norm_sqr_sites(sites, *center).sqrt();
    if nrm == 0.0 {
        return Err(Error::InvalidArgument(
            "cannot run DMRG from a zero state".into(),
        ));
    }
    scale_site(&mut sites[0], 1.0 / nrm);

    if options.n_sweeps == 0 {
        let e = expectation_raw(sites, mpo).to_complex().re;
        return Ok(QuditDmrgResult {
            energy: e,
            sweep_energies: Vec::new(),
            converged: false,
        });
    }

    if n == 1 {
        // Single-site exact eigensolve via restarted Lanczos.
        let left = Env::<T>::boundary();
        let right = Env::<T>::boundary();
        let op = EffectiveOneSite::new(&left, &right, &mpo.sites[0], is_real, 1, 1);
        let mut energy = f64::INFINITY;
        let mut sweep_energies = Vec::new();
        let mut converged = false;
        let mut v = sites[0].data.clone();
        for _ in 0..options.n_sweeps {
            let res = lanczos_lowest_stored(&op, &v, options.krylov_dim, local_tol);
            let change = (energy - res.energy).abs();
            energy = res.energy;
            v = res.vector;
            sweep_energies.push(energy);
            if change < options.tol {
                converged = true;
                break;
            }
        }
        sites[0].data = v;
        *center = Some(0);
        return Ok(QuditDmrgResult {
            energy,
            sweep_energies,
            converged,
        });
    }

    // If starting bonds exceed max_bond, compress first.
    let cur_max = sites[..n - 1].iter().map(|s| s.right).max().unwrap_or(1);
    if cur_max > options.max_bond {
        compress_sites(sites, center, options.max_bond, options.cutoff);
        let nrm = norm_sqr_sites(sites, *center).sqrt();
        if nrm > 0.0 {
            scale_site(&mut sites[0], 1.0 / nrm);
        }
    }

    let enrich_mpo = gse_mpo.unwrap_or(mpo);
    let max_d = sites.iter().map(|s| s.phys).max().unwrap_or(1);
    let one_site = options.one_site.unwrap_or(max_d > 4);
    let gse_sweeps = options.gse_sweeps.unwrap_or(2);
    let mut left_envs: Vec<Option<Env<T>>> = vec![None; n];
    let mut right_envs: Vec<Option<Env<T>>> = vec![None; n];
    left_envs[0] = Some(Env::boundary());
    right_envs[n - 1] = Some(Env::boundary());
    let mut right_stale = true;

    let mut sweep_energies = Vec::with_capacity(options.n_sweeps);
    let mut energy = f64::INFINITY;
    let mut converged = false;

    for sweep in 0..options.n_sweeps {
        // GSE enrichment on the first `gse_sweeps` sweeps (cutoff = 0.0 during enrichment).
        if sweep < gse_sweeps {
            enrich_krylov_sites(sites, center, enrich_mpo, DMRG_GSE_EPS, options.max_bond);
            right_stale = true;
        }

        if right_stale {
            right_envs[n - 1] = Some(Env::boundary());
            for i in (1..n).rev() {
                let prev = right_envs[i].as_ref().expect("right env built");
                right_envs[i - 1] = Some(update_right(prev, &sites[i], &mpo.sites[i], is_real));
            }
            right_stale = false;
        }

        if one_site {
            // 1-site right half-sweep: i = 0 .. n-1.
            for i in 0..n {
                let (l, r) = (sites[i].left, sites[i].right);
                let l_env = left_envs[i].as_ref().expect("left env");
                let r_env = right_envs[i].as_ref().expect("right env");
                let op = EffectiveOneSite::new(l_env, r_env, &mpo.sites[i], is_real, l, r);
                let res = lanczos_lowest_stored(&op, &sites[i].data, options.krylov_dim, local_tol);
                energy = res.energy;
                sites[i].data = res.vector;

                if i + 1 < n {
                    // Thin QR: A[i] = Q * R, move center right.
                    let (q, r_mat) = T::q_thin_qr(sites[i].as_left_matrix());
                    let k = q.ncols();
                    sites[i] = SiteTensor {
                        left: l,
                        phys: sites[i].phys,
                        right: k,
                        data: T::mat_to_row_major(q.as_ref()),
                    };
                    let next_prod = T::q_matmul(r_mat.as_ref(), sites[i + 1].as_right_matrix());
                    sites[i + 1] = SiteTensor {
                        left: k,
                        phys: sites[i + 1].phys,
                        right: sites[i + 1].right,
                        data: T::mat_to_row_major(next_prod.as_ref()),
                    };
                    let l_prev = left_envs[i].as_ref().expect("left env");
                    left_envs[i + 1] = Some(update_left(l_prev, &sites[i], &mpo.sites[i], is_real));
                    right_envs[i] = None;
                }
            }
            *center = Some(n - 1);

            // 1-site left half-sweep: LQ site n-1 (already optimal), then solve i = n-2 ..= 0.
            {
                let i = n - 1;
                let (l_mat, q_r) = T::q_thin_lq(sites[i].as_right_matrix());
                let k = q_r.nrows();
                sites[i] = SiteTensor {
                    left: k,
                    phys: sites[i].phys,
                    right: sites[i].right,
                    data: T::mat_to_row_major(q_r.as_ref()),
                };
                let prev_prod = T::q_matmul(sites[i - 1].as_left_matrix(), l_mat.as_ref());
                sites[i - 1] = SiteTensor {
                    left: sites[i - 1].left,
                    phys: sites[i - 1].phys,
                    right: k,
                    data: T::mat_to_row_major(prev_prod.as_ref()),
                };
                let r_prev = right_envs[i].as_ref().expect("right env");
                right_envs[i - 1] = Some(update_right(r_prev, &sites[i], &mpo.sites[i], is_real));
                left_envs[i] = None;
            }
            for i in (0..n - 1).rev() {
                let (l, r) = (sites[i].left, sites[i].right);
                let l_env = left_envs[i].as_ref().expect("left env");
                let r_env = right_envs[i].as_ref().expect("right env");
                let op = EffectiveOneSite::new(l_env, r_env, &mpo.sites[i], is_real, l, r);
                let res = lanczos_lowest_stored(&op, &sites[i].data, options.krylov_dim, local_tol);
                energy = res.energy;
                sites[i].data = res.vector;

                if i > 0 {
                    let (l_mat, q_r) = T::q_thin_lq(sites[i].as_right_matrix());
                    let k = q_r.nrows();
                    sites[i] = SiteTensor {
                        left: k,
                        phys: sites[i].phys,
                        right: r,
                        data: T::mat_to_row_major(q_r.as_ref()),
                    };
                    let prev_prod = T::q_matmul(sites[i - 1].as_left_matrix(), l_mat.as_ref());
                    sites[i - 1] = SiteTensor {
                        left: sites[i - 1].left,
                        phys: sites[i - 1].phys,
                        right: k,
                        data: T::mat_to_row_major(prev_prod.as_ref()),
                    };
                    let r_prev = right_envs[i].as_ref().expect("right env");
                    right_envs[i - 1] =
                        Some(update_right(r_prev, &sites[i], &mpo.sites[i], is_real));
                    left_envs[i] = None;
                }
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
                let theta = two_site_vector(&sites[i], &sites[i + 1]);
                let l_env = left_envs[i].as_ref().expect("left env");
                let r_env = right_envs[i + 1].as_ref().expect("right env");
                let op = EffectiveTwoSite::new(
                    l_env,
                    r_env,
                    &mpo.sites[i],
                    &mpo.sites[i + 1],
                    is_real,
                    l,
                    r,
                );
                let res = lanczos_lowest_stored(&op, &theta, options.krylov_dim, local_tol);
                energy = res.energy;
                let (left_t, right_t) = split_two_site(
                    &res.vector,
                    (l, d1, d2, r),
                    SplitOptions {
                        max_bond: options.max_bond,
                        cutoff: options.cutoff,
                        absorb: Absorb::Right,
                    },
                );
                sites[i] = left_t;
                sites[i + 1] = right_t;
                let l_prev = left_envs[i].as_ref().expect("left env");
                left_envs[i + 1] = Some(update_left(l_prev, &sites[i], &mpo.sites[i], is_real));
                if i + 1 < n - 1 {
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
                let theta = two_site_vector(&sites[i], &sites[i + 1]);
                let l_env = left_envs[i].as_ref().expect("left env");
                let r_env = right_envs[i + 1].as_ref().expect("right env");
                let op = EffectiveTwoSite::new(
                    l_env,
                    r_env,
                    &mpo.sites[i],
                    &mpo.sites[i + 1],
                    is_real,
                    l,
                    r,
                );
                let res = lanczos_lowest_stored(&op, &theta, options.krylov_dim, local_tol);
                energy = res.energy;
                let (left_t, right_t) = split_two_site(
                    &res.vector,
                    (l, d1, d2, r),
                    SplitOptions {
                        max_bond: options.max_bond,
                        cutoff: options.cutoff,
                        absorb: Absorb::Left,
                    },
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
                    left_envs[i] = None;
                }
            }
            *center = Some(0);
        }

        let prev_e = sweep_energies.last().copied().unwrap_or(f64::INFINITY);
        sweep_energies.push(energy);
        if sweep >= gse_sweeps && (prev_e - energy).abs() < options.tol {
            converged = true;
            break;
        }
    }

    Ok(QuditDmrgResult {
        energy,
        sweep_energies,
        converged,
    })
}
