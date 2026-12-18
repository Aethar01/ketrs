//! Projective measurement, reset, dynamic circuit trajectories, exact
//! single-site probabilities, and parallel Ferris-Vidal sampling for [`QuditMps`].

use super::QuditMps;
use super::scalar::QuditScalar;
use super::statevector::{QuditTrajectoryEngine, TrajFlow, run_qudit_trajectory_body};
use super::tensor::{QuditStorage, SiteTensor, canonicalize_right_sites, move_center_sites};
use crate::circuit::Circuit;
use crate::error::Error;
use crate::util::splitmix64;
use faer::{Mat, MatRef};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

impl QuditMps {
    /// Projectively measure `site` in the computational basis `0..d_site`,
    /// collapsing and renormalising the MPS, and return the sampled outcome.
    pub fn measure_site(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        if site >= self.n_sites() {
            return Err(Error::QubitOutOfRange {
                qubit: site,
                n_qubits: self.n_sites(),
            });
        }
        match &mut self.storage {
            QuditStorage::Real(sites) => measure_site_typed(sites, &mut self.center, site, rng),
            QuditStorage::Complex(sites) => measure_site_typed(sites, &mut self.center, site, rng),
        }
    }

    /// Measure `site` and reset it to `|0⟩`, returning the measured outcome.
    pub fn reset_site(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        let outcome = self.measure_site(site, rng)?;
        if outcome != 0 {
            match &mut self.storage {
                QuditStorage::Real(sites) => swap_site_level_to_zero(&mut sites[site], outcome),
                QuditStorage::Complex(sites) => swap_site_level_to_zero(&mut sites[site], outcome),
            }
        }
        Ok(outcome)
    }

    /// Execute one stochastic trajectory of a dynamic circuit (supporting
    /// `measure`, `reset`, `assign`, `if_test`, `while_loop`, and `for_loop`),
    /// returning the final classical slot values.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        rng: &mut impl Rng,
    ) -> Result<Vec<u64>, Error> {
        if circuit.dims() != self.dims().as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match MPS dims {:?}",
                circuit.dims(),
                self.dims()
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        let mut clvals = vec![0u64; circuit.n_clbits()];
        let flow = run_qudit_trajectory_body(self, circuit, &mut clvals, rng)?;
        if !matches!(flow, TrajFlow::Normal) {
            return Err(Error::InvalidArgument(
                "break or continue used outside a loop".into(),
            ));
        }
        Ok(clvals)
    }

    /// Sample `shots` independent trajectories of a dynamic circuit in parallel.
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Vec<Vec<u64>>, Error> {
        if circuit.dims() != self.dims().as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match MPS dims {:?}",
                circuit.dims(),
                self.dims()
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        (0..shots)
            .into_par_iter()
            .map(|shot_idx| {
                let mut st = self.clone();
                let mut rng = StdRng::seed_from_u64(
                    seed.wrapping_add((shot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                st.run_trajectory(circuit, &mut rng)
            })
            .collect()
    }

    /// Exact single-site diagonal probabilities `p_i(s) = ⟨ψ|(|s⟩⟨s|_i)|ψ⟩ / ⟨ψ|ψ⟩`
    /// at every site `i = 0 .. n_sites`.
    pub fn local_probabilities(&self) -> Vec<Vec<f64>> {
        match &self.storage {
            QuditStorage::Real(sites) => local_probs_sites(sites, self.center),
            QuditStorage::Complex(sites) => local_probs_sites(sites, self.center),
        }
    }

    /// Exact parallel batched Ferris-Vidal sampling (`n_shots` independent
    /// configurations of length `n_sites`).
    pub fn sample(&self, n_shots: usize, seed: u64) -> Result<Vec<Vec<usize>>, Error> {
        if n_shots == 0 {
            return Ok(Vec::new());
        }
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return Err(Error::InvalidArgument(
                "cannot sample from a zero state".into(),
            ));
        }
        // Obtain right-canonical normalised sites (avoiding a full clone when
        // already right-canonical at center 0).
        if self.center == Some(0) {
            let inv_nrm = 1.0 / n2.sqrt();
            return Ok(match &self.storage {
                QuditStorage::Real(sites) => sample_right_canonical(sites, inv_nrm, n_shots, seed),
                QuditStorage::Complex(sites) => {
                    sample_right_canonical(sites, inv_nrm, n_shots, seed)
                }
            });
        }
        let mut copy = self.clone();
        copy.canonicalize_right();
        let inv_nrm = 1.0 / copy.norm();
        Ok(match &copy.storage {
            QuditStorage::Real(sites) => sample_right_canonical(sites, inv_nrm, n_shots, seed),
            QuditStorage::Complex(sites) => sample_right_canonical(sites, inv_nrm, n_shots, seed),
        })
    }
}

fn measure_site_typed<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    site: usize,
    rng: &mut impl Rng,
) -> Result<usize, Error> {
    move_center_sites(sites, center, site);
    let t = &mut sites[site];
    let d = t.phys;
    let l = t.left;
    let mut weights = vec![0.0f64; d];
    for lb in 0..l {
        for (p, w) in weights.iter_mut().enumerate() {
            *w += t.row_slice(lb, p).iter().map(|x| x.norm_sqr()).sum::<f64>();
        }
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Err(Error::InvalidArgument(
            "cannot measure a zero-norm MPS".into(),
        ));
    }
    let u = rng.random::<f64>() * total;
    let mut acc = 0.0;
    let mut outcome = d - 1;
    for (p, &w) in weights.iter().enumerate() {
        acc += w;
        if u < acc {
            outcome = p;
            break;
        }
    }
    let inv = T::from_real(1.0 / weights[outcome].sqrt());
    for lb in 0..l {
        for p in 0..d {
            let row = t.row_slice_mut(lb, p);
            if p == outcome {
                for x in row {
                    *x *= inv;
                }
            } else {
                for x in row {
                    *x = T::ZERO;
                }
            }
        }
    }
    Ok(outcome)
}

fn swap_site_level_to_zero<T: QuditScalar>(t: &mut SiteTensor<T>, outcome: usize) {
    let d = t.phys;
    let l = t.left;
    let r = t.right;
    for lb in 0..l {
        let base0 = (lb * d) * r;
        let base_o = (lb * d + outcome) * r;
        for rb in 0..r {
            t.data[base0 + rb] = t.data[base_o + rb];
            t.data[base_o + rb] = T::ZERO;
        }
    }
}

/// Exact single-site diagonal probabilities for every site in a single O(n d χ³) sweep.
fn local_probs_sites<T: QuditScalar>(
    sites: &[SiteTensor<T>],
    center: Option<usize>,
) -> Vec<Vec<f64>> {
    let n = sites.len();
    let mut owned;
    let rc_sites: &[SiteTensor<T>] = if center == Some(0) {
        sites
    } else {
        owned = sites.to_vec();
        let mut c = center;
        canonicalize_right_sites(&mut owned, &mut c);
        &owned
    };

    let total_n2: f64 = rc_sites[0].data.iter().map(|v| v.norm_sqr()).sum();
    if total_n2 == 0.0 {
        return rc_sites.iter().map(|s| vec![0.0; s.phys]).collect();
    }
    let inv_n2 = 1.0 / total_n2;

    let mut probs = Vec::with_capacity(n);
    // Sweep left-to-right carrying only the small QR factor R (never cloning all tensors).
    let mut carry = Mat::<T>::from_fn(1, 1, |_, _| T::ONE);
    for (i, site) in rc_sites.iter().enumerate() {
        let ac_mat = if i == 0 {
            site.as_right_matrix().to_owned()
        } else {
            T::q_matmul(carry.as_ref(), site.as_right_matrix())
        };
        let (l, d, r) = (ac_mat.nrows(), site.phys, site.right);
        let mut p_site = vec![0.0; d];
        for row in 0..l {
            for (p, p_val) in p_site.iter_mut().enumerate().take(d) {
                let mut sum = 0.0;
                let col0 = p * r;
                for c in 0..r {
                    sum += ac_mat[(row, col0 + c)].norm_sqr();
                }
                *p_val += sum;
            }
        }
        for v in &mut p_site {
            *v *= inv_n2;
        }
        probs.push(p_site);

        if i + 1 < n {
            let ac_rm = T::mat_to_row_major(ac_mat.as_ref());
            let ac_left = MatRef::from_row_major_slice(&ac_rm, l * d, r);
            let (_q, r_mat) = T::q_thin_qr(ac_left);
            carry = r_mat;
        }
    }
    probs
}

/// Parallel batched Ferris-Vidal exact sampling from right-canonical `sites`
/// (with `inv_nrm = 1 / ‖ψ‖` applied to site 0).
fn sample_right_canonical<T: QuditScalar>(
    sites: &[SiteTensor<T>],
    inv_nrm: f64,
    n_shots: usize,
    seed: u64,
) -> Vec<Vec<usize>> {
    let n = sites.len();
    let max_dr = sites.iter().map(|s| s.phys * s.right).max().unwrap_or(1);
    let max_d = sites.iter().map(|s| s.phys).max().unwrap_or(1);

    (0..n_shots)
        .into_par_iter()
        .map(|shot_idx| {
            // Deterministic per-shot SplitMix64 stream.
            let mut st = seed.wrapping_add((shot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ 0xBF58_476D_1CE4_E5B9;
            let mut next_u01 = || -> f64 {
                let z = splitmix64(st);
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                (z >> 11) as f64 / (1u64 << 53) as f64
            };

            let mut outcome = Vec::with_capacity(n);
            let mut v = vec![T::ONE.scale_real(inv_nrm)];
            let mut w = vec![T::ZERO; max_dr];
            let mut probs = vec![0.0f64; max_d];

            for s in sites {
                let (l, d, r) = (s.left, s.phys, s.right);
                let dr = d * r;
                w[..dr].fill(T::ZERO);
                // Stream sequentially through s.data: w[p, c] = Σ_row v[row] * A[row, p, c].
                for (row, &vr) in v.iter().enumerate().take(l) {
                    if vr == T::ZERO {
                        continue;
                    }
                    let a_slice = &s.data[row * dr..(row + 1) * dr];
                    for (dst, &av) in w[..dr].iter_mut().zip(a_slice) {
                        *dst += vr * av;
                    }
                }
                let mut total = 0.0;
                for p in 0..d {
                    let p_norm2: f64 = w[p * r..(p + 1) * r].iter().map(|x| x.norm_sqr()).sum();
                    probs[p] = p_norm2;
                    total += p_norm2;
                }
                let u = next_u01() * total;
                let mut acc = 0.0;
                let mut chosen = d - 1;
                for (p, &pr) in probs[..d].iter().enumerate() {
                    acc += pr;
                    if u < acc && pr > 0.0 {
                        chosen = p;
                        break;
                    }
                }
                outcome.push(chosen);
                let p_chosen = probs[chosen];
                let scale_v = if p_chosen > 0.0 {
                    1.0 / p_chosen.sqrt()
                } else {
                    1.0
                };
                v.clear();
                v.extend(
                    w[chosen * r..(chosen + 1) * r]
                        .iter()
                        .map(|&x| x.scale_real(scale_v)),
                );
            }
            outcome
        })
        .collect()
}

impl QuditTrajectoryEngine for QuditMps {
    fn run_unitary(&mut self, circuit: &Circuit) -> Result<(), Error> {
        self.run(circuit)?;
        Ok(())
    }

    fn measure_site_dyn(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        self.measure_site(site, rng)
    }

    fn reset_site_dyn(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        self.reset_site(site, rng)
    }
}
