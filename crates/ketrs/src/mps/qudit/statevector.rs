//! Exact dense mixed-dimension statevector engine (`QuditStatevector`).
//!
//! Runs the exact same unified [`Circuit`](crate::Circuit) and [`QuditMpo`]
//! descriptions as [`QuditMps`](super::QuditMps), letting users prototype on
//! exact dense simulation and scale up to MPS with a one-line backend switch.
//!
//! Basis ordering uses **little-endian mixed-radix** matching `Statevector`,
//! `Mps`, `HybridState`, and Qiskit: site `0` is least significant
//! (`index = p_0 + d_0 * (p_1 + d_1 * (p_2 + …))`).

use super::circuit::{QuditExecutor, dispatch_operation, qudit_rotation_deriv_generator};
use super::mpo::QuditMpo;
use super::scalar::QuditScalar;
use super::tdvp::krylov_expm;
use crate::circuit::{Binding, Circuit, Operation};
use crate::classical::{Instruction, Piece};
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::Pauli;
use crate::statevector::eigen::{EigenOptions, lanczos_lowest_from};
use crate::statevector::krylov::{LinearOperator, dot, norm};
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

/// Maximum Hilbert-space dimension allowed for dense `QuditStatevector`.
const MAX_STATEVECTOR_DIM: usize = 1 << 24;

#[derive(Clone, Debug)]
enum SvStorage {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

/// Exact dense mixed-dimension statevector on `n` sites with local dimensions
/// `dims = [d_0, d_1, …, d_{n-1}]`.
///
/// Automatically uses real `f64` storage when real and promotes to `Complex64`
/// only when complex amplitudes, gates, MPOs, or time evolution are applied.
#[derive(Clone, Debug)]
pub struct QuditStatevector {
    dims: Vec<usize>,
    storage: SvStorage,
}

impl QuditStatevector {
    /// Computational-basis product state `|indices[0], …, indices[n-1]⟩`.
    pub fn product_state(dims: &[usize], indices: &[usize]) -> Result<Self, Error> {
        let total = validate_dims(dims)?;
        if indices.len() != dims.len() {
            return Err(Error::InvalidArgument(format!(
                "dims length ({}) must match indices length ({})",
                dims.len(),
                indices.len()
            )));
        }
        let mut flat = 0usize;
        let mut stride = 1usize;
        for (i, (&d, &idx)) in dims.iter().zip(indices).enumerate() {
            if idx >= d {
                return Err(Error::InvalidArgument(format!(
                    "site {i} basis index {idx} out of range for dimension {d}"
                )));
            }
            flat += idx * stride;
            stride *= d;
        }
        let mut amps = vec![0.0f64; total];
        amps[flat] = 1.0;
        Ok(QuditStatevector {
            dims: dims.to_vec(),
            storage: SvStorage::Real(amps),
        })
    }

    /// Construct from complex amplitudes of length `∏ dims` (site 0 most
    /// significant). Uses real `f64` storage automatically if all imaginary
    /// parts are zero.
    pub fn from_amplitudes(dims: &[usize], amplitudes: Vec<C64>) -> Result<Self, Error> {
        let total = validate_dims(dims)?;
        if amplitudes.len() != total {
            return Err(Error::InvalidArgument(format!(
                "expected {total} amplitudes for dims {dims:?}, got {}",
                amplitudes.len()
            )));
        }
        if amplitudes.iter().all(|c| c.im == 0.0) {
            let real = amplitudes.into_iter().map(|c| c.re).collect();
            Ok(QuditStatevector {
                dims: dims.to_vec(),
                storage: SvStorage::Real(real),
            })
        } else {
            Ok(QuditStatevector {
                dims: dims.to_vec(),
                storage: SvStorage::Complex(amplitudes),
            })
        }
    }

    /// Construct from real `f64` amplitudes of length `∏ dims`.
    pub fn from_real_amplitudes(dims: &[usize], amplitudes: Vec<f64>) -> Result<Self, Error> {
        let total = validate_dims(dims)?;
        if amplitudes.len() != total {
            return Err(Error::InvalidArgument(format!(
                "expected {total} amplitudes for dims {dims:?}, got {}",
                amplitudes.len()
            )));
        }
        Ok(QuditStatevector {
            dims: dims.to_vec(),
            storage: SvStorage::Real(amplitudes),
        })
    }

    /// Run `circuit` starting from `|0, …, 0⟩`.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, Error> {
        let zeros = vec![0usize; circuit.n_sites()];
        let mut state = Self::product_state(circuit.dims(), &zeros)?;
        state.run(circuit)?;
        Ok(state)
    }

    /// Exact ground state `(energy, state)` of `mpo` via matrix-free Lanczos
    /// directly on the sparse MPO (never builds a dense `D × D` matrix).
    /// Automatically runs on the real `f64` fast-path when `mpo.is_real()`.
    pub fn ground_state(
        mpo: &QuditMpo,
        tol: f64,
        max_iterations: usize,
        seed: u64,
    ) -> Result<(f64, Self), Error> {
        let dims = mpo.site_dims();
        let total = validate_dims(&dims)?;
        if !(tol >= 0.0 && tol.is_finite()) {
            return Err(Error::InvalidArgument(
                "tol must be finite and non-negative".into(),
            ));
        }
        if max_iterations == 0 {
            return Err(Error::InvalidArgument(
                "max_iterations must be at least 1".into(),
            ));
        }
        let op = StatevectorMpoOp { mpo };
        let eigen_opts = EigenOptions {
            tolerance: tol,
            max_iterations,
            seed,
        };
        if mpo.is_real() {
            let v0 = random_unit_real(total, seed);
            let ritz = lanczos_lowest_from(&op, &v0, &[], &eigen_opts)?;
            let mut hx = vec![0.0f64; total];
            op.apply(&ritz.vector, &mut hx);
            let energy = dot(&ritz.vector, &hx);
            Ok((
                energy,
                QuditStatevector {
                    dims,
                    storage: SvStorage::Real(ritz.vector),
                },
            ))
        } else {
            let v0 = random_unit_complex(total, seed);
            let ritz = lanczos_lowest_from(&op, &v0, &[], &eigen_opts)?;
            let mut hx = vec![C64::new(0.0, 0.0); total];
            op.apply(&ritz.vector, &mut hx);
            let energy = dot(&ritz.vector, &hx).re;
            Ok((
                energy,
                QuditStatevector {
                    dims,
                    storage: SvStorage::Complex(ritz.vector),
                },
            ))
        }
    }

    /// The `k` lowest eigenstates of a Hermitian `mpo` in increasing energy, by
    /// matrix-free Lanczos with deflation (real `f64` fast-path when
    /// `mpo.is_real()`).
    pub fn lowest_eigenstates(
        mpo: &QuditMpo,
        k: usize,
        options: &EigenOptions,
    ) -> Result<Vec<crate::statevector::Eigenstate<Self>>, Error> {
        let dims = mpo.site_dims();
        let total = validate_dims(&dims)?;
        let op = StatevectorMpoOp { mpo };
        if mpo.is_real() {
            Ok(
                crate::statevector::eigen::lowest_eigenvectors(&op, total, k, options)?
                    .into_iter()
                    .map(|(energy, amps, residual)| crate::statevector::Eigenstate {
                        energy,
                        state: QuditStatevector {
                            dims: dims.clone(),
                            storage: SvStorage::Real(amps),
                        },
                        residual,
                    })
                    .collect(),
            )
        } else {
            Ok(
                crate::statevector::eigen::lowest_eigenvectors(&op, total, k, options)?
                    .into_iter()
                    .map(|(energy, amps, residual)| crate::statevector::Eigenstate {
                        energy,
                        state: QuditStatevector {
                            dims: dims.clone(),
                            storage: SvStorage::Complex(amps),
                        },
                        residual,
                    })
                    .collect(),
            )
        }
    }

    /// Apply every operation in `circuit` to this state in place.
    pub fn run(&mut self, circuit: &Circuit) -> Result<&mut Self, Error> {
        circuit.check_unitary()?;
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match state dims {:?}",
                circuit.dims(),
                self.dims
            )));
        }
        let dims = self.dims.clone();
        for op in circuit.ops() {
            dispatch_operation(op, &dims, self)?;
        }
        if circuit.global_phase() != 0.0 {
            self.scale_phase(circuit.global_phase());
        }
        Ok(self)
    }

    fn scale_phase(&mut self, phase: f64) {
        if phase == 0.0 {
            return;
        }
        let factor = C64::cis(phase);
        if factor.im.abs() < 1e-15 {
            match &mut self.storage {
                SvStorage::Real(v) => v.iter_mut().for_each(|x| *x *= factor.re),
                SvStorage::Complex(v) => v.iter_mut().for_each(|x| *x *= factor.re),
            }
        } else {
            let complex: Vec<C64> = match &self.storage {
                SvStorage::Real(v) => v.iter().map(|&x| C64::new(x, 0.0) * factor).collect(),
                SvStorage::Complex(v) => v.iter().map(|&x| x * factor).collect(),
            };
            self.storage = SvStorage::Complex(complex);
        }
    }

    /// Exact real-time evolution `|ψ⟩ ← exp(-i H time) |ψ⟩` via matrix-free
    /// Krylov exponentiation on `mpo`.
    pub fn evolve(&mut self, mpo: &QuditMpo, time: f64) -> Result<(), Error> {
        self.check_mpo(mpo)?;
        if !time.is_finite() {
            return Err(Error::InvalidArgument("time must be finite".into()));
        }
        if time == 0.0 {
            return Ok(());
        }
        self.promote_to_complex();
        let SvStorage::Complex(amps) = &mut self.storage else {
            unreachable!();
        };
        let op = StatevectorMpoOp { mpo };
        krylov_expm(&op, amps, time, 24)
    }

    /// Exact matrix-free `H |ψ⟩` returning a new `QuditStatevector`.
    pub fn apply_mpo(&self, mpo: &QuditMpo) -> Result<Self, Error> {
        self.check_mpo(mpo)?;
        let op = StatevectorMpoOp { mpo };
        match &self.storage {
            SvStorage::Real(v) if mpo.is_real() => {
                let mut out = vec![0.0f64; v.len()];
                op.apply(v, &mut out);
                Ok(QuditStatevector {
                    dims: self.dims.clone(),
                    storage: SvStorage::Real(out),
                })
            }
            SvStorage::Real(v) => {
                let vc: Vec<C64> = v.iter().map(|&x| C64::new(x, 0.0)).collect();
                let mut out = vec![C64::new(0.0, 0.0); vc.len()];
                op.apply(&vc, &mut out);
                Ok(QuditStatevector {
                    dims: self.dims.clone(),
                    storage: SvStorage::Complex(out),
                })
            }
            SvStorage::Complex(v) => {
                let mut out = vec![C64::new(0.0, 0.0); v.len()];
                op.apply(v, &mut out);
                Ok(QuditStatevector {
                    dims: self.dims.clone(),
                    storage: SvStorage::Complex(out),
                })
            }
        }
    }

    /// Exact complex expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation_complex(&self, mpo: &QuditMpo) -> Result<C64, Error> {
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return Err(Error::InvalidArgument(
                "cannot take expectation value of a zero state".into(),
            ));
        }
        let hpsi = self.apply_mpo(mpo)?;
        Ok(self.inner(&hpsi)? / n2)
    }

    /// Real part of `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation(&self, mpo: &QuditMpo) -> Result<f64, Error> {
        Ok(self.expectation_complex(mpo)?.re)
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.dims.len()
    }

    /// Per-site local Hilbert-space dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Total Hilbert-space dimension `∏ dims`.
    pub fn total_dim(&self) -> usize {
        match &self.storage {
            SvStorage::Real(v) => v.len(),
            SvStorage::Complex(v) => v.len(),
        }
    }

    /// Whether the statevector is currently stored in real `f64` form.
    pub fn is_real(&self) -> bool {
        matches!(self.storage, SvStorage::Real(_))
    }

    /// Complex amplitudes (length `∏ dims`, little-endian: site 0 least significant).
    pub fn amplitudes(&self) -> Vec<C64> {
        match &self.storage {
            SvStorage::Real(v) => v.iter().map(|&x| C64::new(x, 0.0)).collect(),
            SvStorage::Complex(v) => v.clone(),
        }
    }

    /// Real parts of the amplitudes (exact when `is_real()`).
    pub fn real_amplitudes(&self) -> Vec<f64> {
        match &self.storage {
            SvStorage::Real(v) => v.clone(),
            SvStorage::Complex(v) => v.iter().map(|c| c.re).collect(),
        }
    }

    /// Full basis-state probability distribution `|ψ_k|² / ⟨ψ|ψ⟩`.
    pub fn probabilities(&self) -> Vec<f64> {
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return vec![0.0; self.total_dim()];
        }
        let inv = 1.0 / n2;
        match &self.storage {
            SvStorage::Real(v) => v.iter().map(|x| x * x * inv).collect(),
            SvStorage::Complex(v) => v.iter().map(|c| c.norm_sqr() * inv).collect(),
        }
    }

    /// Exact single-site diagonal probabilities `p_i(s)` at every site.
    pub fn local_probabilities(&self) -> Vec<Vec<f64>> {
        let probs = self.probabilities();
        let n = self.dims.len();
        let mut out = Vec::with_capacity(n);
        let mut stride = 1usize;
        for &d in &self.dims {
            let mut p_site = vec![0.0f64; d];
            for (idx, &p) in probs.iter().enumerate() {
                p_site[(idx / stride) % d] += p;
            }
            out.push(p_site);
            stride *= d;
        }
        out
    }

    /// Draw `n_shots` exact computational-basis configurations of shape `(n_shots, n_sites)`.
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
        let probs = self.probabilities();
        let mut cdf = Vec::with_capacity(probs.len());
        let mut acc = 0.0;
        for p in probs {
            acc += p;
            cdf.push(acc);
        }
        let total = acc;
        let dims = &self.dims;
        let n = dims.len();
        Ok((0..n_shots)
            .into_par_iter()
            .map(|shot_idx| {
                let mut st = seed
                    .wrapping_add((shot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xBF58_476D_1CE4_E5B9;
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = (((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64) * total;
                let flat = cdf
                    .partition_point(|&c| c <= u)
                    .min(cdf.len().saturating_sub(1));
                let mut rem = flat;
                let mut cfg = vec![0usize; n];
                for i in 0..n {
                    cfg[i] = rem % dims[i];
                    rem /= dims[i];
                }
                cfg
            })
            .collect())
    }

    /// Exact squared norm `⟨ψ|ψ⟩`.
    pub fn norm_sqr(&self) -> f64 {
        match &self.storage {
            SvStorage::Real(v) => v.iter().map(|x| x * x).sum(),
            SvStorage::Complex(v) => v.iter().map(|c| c.norm_sqr()).sum(),
        }
    }

    /// Exact Euclidean norm `‖ψ‖`.
    pub fn norm(&self) -> f64 {
        self.norm_sqr().max(0.0).sqrt()
    }

    /// Exact inner product `⟨self | other⟩`.
    pub fn inner(&self, other: &Self) -> Result<C64, Error> {
        if self.dims != other.dims {
            return Err(Error::InvalidArgument(format!(
                "site dimension mismatch: {:?} vs {:?}",
                self.dims, other.dims
            )));
        }
        Ok(match (&self.storage, &other.storage) {
            (SvStorage::Real(a), SvStorage::Real(b)) => {
                C64::new(a.iter().zip(b).map(|(x, y)| x * y).sum(), 0.0)
            }
            (SvStorage::Complex(a), SvStorage::Complex(b)) => {
                a.iter().zip(b).map(|(x, y)| x.conj() * y).sum()
            }
            (SvStorage::Real(a), SvStorage::Complex(b)) => {
                a.iter().zip(b).map(|(&x, &y)| y * x).sum()
            }
            (SvStorage::Complex(a), SvStorage::Real(b)) => {
                a.iter().zip(b).map(|(&x, &y)| x.conj() * y).sum()
            }
        })
    }

    fn check_mpo(&self, mpo: &QuditMpo) -> Result<(), Error> {
        if mpo.site_dims() != self.dims {
            return Err(Error::InvalidArgument(format!(
                "state dims {:?} do not match MPO site_dims {:?}",
                self.dims,
                mpo.site_dims()
            )));
        }
        Ok(())
    }

    fn promote_to_complex(&mut self) {
        if let SvStorage::Real(v) = &self.storage {
            self.storage = SvStorage::Complex(v.iter().map(|&x| C64::new(x, 0.0)).collect());
        }
    }

    fn apply_one_site(&mut self, site: usize, matrix: &[C64]) {
        let d = self.dims[site];
        // Little-endian: sites < site are inner (fast), sites > site are outer (slow).
        let inner: usize = self.dims[..site].iter().product();
        let outer: usize = self.dims[site + 1..].iter().product();
        let gate_is_real = matrix.iter().all(|c| c.im == 0.0);
        if !gate_is_real {
            self.promote_to_complex();
        }
        match &mut self.storage {
            SvStorage::Real(amps) => {
                let m_re: Vec<f64> = matrix.iter().map(|c| c.re).collect();
                apply_one_site_slice(amps, outer, d, inner, &m_re);
            }
            SvStorage::Complex(amps) => {
                apply_one_site_slice(amps, outer, d, inner, matrix);
            }
        }
    }

    fn apply_two_site(&mut self, a: usize, b: usize, matrix: &[C64]) {
        let (da, db) = (self.dims[a], self.dims[b]);
        // Little-endian: higher site index has larger stride (outer in 2-site block).
        // `matrix` is in |p_a, p_b⟩ order; `apply_two_site_slice` expects |p_hi, p_lo⟩.
        let (lo, hi, mat) = if a > b {
            (b, a, matrix.to_vec())
        } else {
            // Reorder gate from |p_a, p_b⟩ to |p_b, p_a⟩ so hi = b > lo = a.
            let dim = da * db;
            let mut perm = vec![C64::new(0.0, 0.0); dim * dim];
            for pa_out in 0..da {
                for pb_out in 0..db {
                    for pa_in in 0..da {
                        for pb_in in 0..db {
                            let src = (pa_out * db + pb_out) * dim + (pa_in * db + pb_in);
                            let dst = (pb_out * da + pa_out) * dim + (pb_in * da + pa_in);
                            perm[dst] = matrix[src];
                        }
                    }
                }
            }
            (a, b, perm)
        };
        let gate_is_real = mat.iter().all(|c| c.im == 0.0);
        if !gate_is_real {
            self.promote_to_complex();
        }
        let d_lo = self.dims[lo];
        let d_hi = self.dims[hi];
        let inner: usize = self.dims[..lo].iter().product();
        let mid: usize = self.dims[lo + 1..hi].iter().product();
        let outer: usize = self.dims[hi + 1..].iter().product();
        match &mut self.storage {
            SvStorage::Real(amps) => {
                let m_re: Vec<f64> = mat.iter().map(|c| c.re).collect();
                apply_two_site_slice(amps, outer, d_hi, mid, d_lo, inner, &m_re);
            }
            SvStorage::Complex(amps) => {
                apply_two_site_slice(amps, outer, d_hi, mid, d_lo, inner, &mat);
            }
        }
    }

    /// Exact expectation value and adjoint gradient
    /// `(⟨ψ(θ)|H|ψ(θ)⟩, ∇_θ ⟨ψ(θ)|H|ψ(θ)⟩)` for a parametric unitary [`Circuit`]
    /// on arbitrary mixed dimensions, computed in a single forward + backward pass.
    pub fn expectation_gradient(
        &self,
        circuit: &Circuit,
        values: &[f64],
        mpo: &QuditMpo,
    ) -> Result<(f64, Vec<f64>), Error> {
        circuit.check_unitary()?;
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectation_gradient(&flat, values, mpo);
        }
        self.check_mpo(mpo)?;
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match state dims {:?}",
                circuit.dims(),
                self.dims
            )));
        }
        for op in circuit.ops() {
            if matches!(op, Operation::Evolve { .. }) {
                return Err(Error::InvalidArgument(
                    "expectation_gradient does not differentiate opaque MPO evolve() blocks; \
                     use trotter_evolution for differentiable time evolution"
                        .into(),
                ));
            }
        }
        let bound = circuit.bind(values)?;
        let mut psi = self.clone();
        psi.run(&bound)?;
        let mut lam = psi.apply_mpo(mpo)?;
        let energy = psi.inner(&lam)?.re;

        let mut bindings_by_op: Vec<Vec<Binding>> = vec![Vec::new(); bound.ops().len()];
        for &b in circuit.bindings() {
            bindings_by_op[b.op].push(b);
        }

        let dims = self.dims.clone();
        let mut grad = vec![0.0f64; circuit.n_parameters()];
        for (k, op) in bound.ops().iter().enumerate().rev() {
            if !bindings_by_op[k].is_empty() {
                let mut dpsi = psi.clone();
                apply_deriv_generator(&mut dpsi, op, &dims)?;
                let de = 2.0 * lam.inner(&dpsi)?.re;
                for b in &bindings_by_op[k] {
                    grad[b.parameter] += b.scale * de;
                }
            }
            let inv = op.inverse();
            dispatch_operation(&inv, &dims, &mut psi)?;
            dispatch_operation(&inv, &dims, &mut lam)?;
        }
        Ok((energy, grad))
    }

    /// Exact expectation values and Jacobian rows for multiple MPO observables
    /// in one forward pass and one shared backward uncomputation of `|ψ⟩`.
    pub fn expectations_gradient(
        &self,
        circuit: &Circuit,
        values: &[f64],
        mpos: &[&QuditMpo],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        if !circuit.is_unitary() {
            return Err(Error::InvalidArgument(
                "expectations_gradient requires a unitary circuit".into(),
            ));
        }
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectations_gradient(&flat, values, mpos);
        }
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match state dims {:?}",
                circuit.dims(),
                self.dims
            )));
        }
        for op in circuit.ops() {
            if matches!(op, Operation::Evolve { .. }) {
                return Err(Error::InvalidArgument(
                    "expectations_gradient does not differentiate opaque MPO evolve() blocks; \
                     use explicit rotations or Trotterised circuits"
                        .into(),
                ));
            }
        }
        let bound = circuit.bind(values)?;
        if mpos.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut psi = self.clone();
        psi.run(&bound)?;

        let mut energies = Vec::with_capacity(mpos.len());
        let mut lambdas = Vec::with_capacity(mpos.len());
        for &mpo in mpos {
            let lam = psi.apply_mpo(mpo)?;
            energies.push(psi.inner(&lam)?.re);
            lambdas.push(lam);
        }

        let mut bindings_by_op: Vec<Vec<Binding>> = vec![Vec::new(); bound.ops().len()];
        for &b in circuit.bindings() {
            bindings_by_op[b.op].push(b);
        }

        let dims = self.dims.clone();
        let mut grads = vec![vec![0.0f64; circuit.n_parameters()]; mpos.len()];
        for (k, op) in bound.ops().iter().enumerate().rev() {
            if !bindings_by_op[k].is_empty() {
                let mut dpsi = psi.clone();
                apply_deriv_generator(&mut dpsi, op, &dims)?;
                for (lam, grad) in lambdas.iter().zip(&mut grads) {
                    let de = 2.0 * lam.inner(&dpsi)?.re;
                    for b in &bindings_by_op[k] {
                        grad[b.parameter] += b.scale * de;
                    }
                }
            }
            let inv = op.inverse();
            dispatch_operation(&inv, &dims, &mut psi)?;
            for lam in &mut lambdas {
                dispatch_operation(&inv, &dims, lam)?;
            }
        }
        Ok((energies, grads))
    }

    /// Evaluate [`expectation_gradient`](Self::expectation_gradient) over a
    /// batch of parameter vectors in parallel.
    pub fn expectation_gradient_batch(
        &self,
        circuit: &Circuit,
        values_batch: &[&[f64]],
        mpo: &QuditMpo,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        use rayon::prelude::*;
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectation_gradient_batch(&flat, values_batch, mpo);
        }
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match statevector dims {:?}",
                circuit.dims(),
                self.dims
            )));
        }
        circuit.check_unitary()?;
        let results: Result<Vec<(f64, Vec<f64>)>, Error> = values_batch
            .par_iter()
            .map(|&vals| self.expectation_gradient(circuit, vals, mpo))
            .collect();
        let results = results?;
        let mut energies = Vec::with_capacity(results.len());
        let mut grads = Vec::with_capacity(results.len());
        for (e, g) in results {
            energies.push(e);
            grads.push(g);
        }
        Ok((energies, grads))
    }

    /// Evaluate [`expectations_gradient`](Self::expectations_gradient) over a
    /// batch of parameter vectors in parallel.
    #[allow(clippy::type_complexity)]
    pub fn expectations_gradient_batch(
        &self,
        circuit: &Circuit,
        values_batch: &[&[f64]],
        mpos: &[&QuditMpo],
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>), Error> {
        use rayon::prelude::*;
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectations_gradient_batch(&flat, values_batch, mpos);
        }
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match statevector dims {:?}",
                circuit.dims(),
                self.dims
            )));
        }
        circuit.check_unitary()?;
        let results: Result<Vec<(Vec<f64>, Vec<Vec<f64>>)>, Error> = values_batch
            .par_iter()
            .map(|&vals| self.expectations_gradient(circuit, vals, mpos))
            .collect();
        let results = results?;
        let mut energies = Vec::with_capacity(results.len());
        let mut grads = Vec::with_capacity(results.len());
        for (e, g) in results {
            energies.push(e);
            grads.push(g);
        }
        Ok((energies, grads))
    }

    /// Projectively measure `site` in the computational basis `0..d_site`,
    /// collapsing and renormalising the state, and return the sampled outcome.
    pub fn measure_site(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        if site >= self.dims.len() {
            return Err(Error::QubitOutOfRange {
                qubit: site,
                n_qubits: self.dims.len(),
            });
        }
        let d = self.dims[site];
        let stride: usize = self.dims[..site].iter().product();
        let mut weights = vec![0.0f64; d];
        match &self.storage {
            SvStorage::Real(v) => {
                for (idx, &a) in v.iter().enumerate() {
                    weights[(idx / stride) % d] += a * a;
                }
            }
            SvStorage::Complex(v) => {
                for (idx, &a) in v.iter().enumerate() {
                    weights[(idx / stride) % d] += a.norm_sqr();
                }
            }
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return Err(Error::InvalidArgument(
                "cannot measure a zero-norm state".into(),
            ));
        }
        let r = rng.random::<f64>() * total;
        let mut acc = 0.0;
        let mut outcome = d - 1;
        for (s, &w) in weights.iter().enumerate() {
            acc += w;
            if r < acc {
                outcome = s;
                break;
            }
        }
        let inv_norm = 1.0 / weights[outcome].sqrt();
        match &mut self.storage {
            SvStorage::Real(v) => {
                for (idx, a) in v.iter_mut().enumerate() {
                    if (idx / stride) % d == outcome {
                        *a *= inv_norm;
                    } else {
                        *a = 0.0;
                    }
                }
            }
            SvStorage::Complex(v) => {
                for (idx, a) in v.iter_mut().enumerate() {
                    if (idx / stride) % d == outcome {
                        *a *= inv_norm;
                    } else {
                        *a = C64::new(0.0, 0.0);
                    }
                }
            }
        }
        Ok(outcome)
    }

    /// Measure `site` and reset it to `|0⟩`, returning the measured outcome.
    pub fn reset_site(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        let outcome = self.measure_site(site, rng)?;
        if outcome != 0 {
            let d = self.dims[site];
            let shift_back = super::circuit::shift_matrix(d, -(outcome as isize));
            self.apply_one_site(site, &shift_back);
        }
        Ok(outcome)
    }

    /// Apply one stochastic quantum jump from a single-site Kraus channel
    /// `{K_m}` (`∑ K_m† K_m = I`, each `d_site × d_site` row-major), returning
    /// the index `m` of the sampled Kraus operator.
    pub fn apply_kraus(
        &mut self,
        site: usize,
        kraus: &[Vec<C64>],
        rng: &mut impl Rng,
    ) -> Result<usize, Error> {
        if site >= self.dims.len() {
            return Err(Error::QubitOutOfRange {
                qubit: site,
                n_qubits: self.dims.len(),
            });
        }
        let d = self.dims[site];
        if kraus.is_empty() {
            return Err(Error::InvalidArgument(
                "Kraus channel must have at least one operator".into(),
            ));
        }
        let mut candidates = Vec::with_capacity(kraus.len());
        let mut weights = Vec::with_capacity(kraus.len());
        for (k, mat) in kraus.iter().enumerate() {
            if mat.len() != d * d {
                return Err(Error::InvalidArgument(format!(
                    "Kraus operator {k} on site {site} (d={d}) expects {} entries, got {}",
                    d * d,
                    mat.len()
                )));
            }
            let mut next = self.clone();
            next.apply_one_site(site, mat);
            weights.push(next.norm_sqr());
            candidates.push(next);
        }
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return Err(Error::InvalidArgument(
                "Kraus channel annihilated the state".into(),
            ));
        }
        let r = rng.random::<f64>() * total;
        let mut acc = 0.0;
        let mut chosen = kraus.len() - 1;
        for (m, &w) in weights.iter().enumerate() {
            acc += w;
            if r < acc {
                chosen = m;
                break;
            }
        }
        let inv = 1.0 / weights[chosen].sqrt();
        let mut next = candidates.swap_remove(chosen);
        match &mut next.storage {
            SvStorage::Real(v) => v.iter_mut().for_each(|x| *x *= inv),
            SvStorage::Complex(v) => v.iter_mut().for_each(|x| *x *= inv),
        }
        *self = next;
        Ok(chosen)
    }

    /// Execute one stochastic trajectory of a dynamic circuit (supporting
    /// `measure`, `reset`, `assign`, `if_test`, `while_loop`, and `for_loop`
    /// on arbitrary mixed dimensions), returning the final classical slot values.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        rng: &mut impl Rng,
    ) -> Result<Vec<u64>, Error> {
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match state dims {:?}",
                circuit.dims(),
                self.dims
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

    /// Sample `shots` independent trajectories of a dynamic circuit in parallel,
    /// returning one classical outcome vector per shot.
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Vec<Vec<u64>>, Error> {
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match state dims {:?}",
                circuit.dims(),
                self.dims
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
}

/// Apply the derivative generator `-i G` (`dU/dθ = (-i G) U`) to `state` in place.
fn apply_deriv_generator(
    state: &mut QuditStatevector,
    op: &Operation,
    dims: &[usize],
) -> Result<(), Error> {
    let z = C64::new(0.0, 0.0);
    let i_unit = C64::new(0.0, 1.0);
    let gate_gen = |gate: &Gate| -> Result<[C64; 4], Error> {
        Ok(match gate {
            Gate::Rx(_) => [z, -0.5 * i_unit, -0.5 * i_unit, z],
            Gate::Ry(_) => [z, C64::new(-0.5, 0.0), C64::new(0.5, 0.0), z],
            Gate::Rz(_) => [-0.5 * i_unit, z, z, 0.5 * i_unit],
            Gate::Phase(_) => [z, z, z, i_unit],
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "gate {gate:?} is not parameterisable"
                )));
            }
        })
    };
    match op {
        Operation::Gate { gate, target } => {
            let g = gate_gen(gate)?;
            state.apply_one_site(*target, &g);
        }
        Operation::Controlled {
            gate,
            control,
            target,
        } => {
            let g = gate_gen(gate)?;
            let mut m = [z; 16];
            m[10] = g[0];
            m[11] = g[1];
            m[14] = g[2];
            m[15] = g[3];
            state.apply_two_site(*control, *target, &m);
        }
        Operation::PauliRotation { pauli, .. } => {
            for &(q, p) in pauli.ops() {
                let m = match p {
                    Pauli::I => [C64::new(1.0, 0.0), z, z, C64::new(1.0, 0.0)],
                    Pauli::X => [z, C64::new(1.0, 0.0), C64::new(1.0, 0.0), z],
                    Pauli::Y => [z, -i_unit, i_unit, z],
                    Pauli::Z => [C64::new(1.0, 0.0), z, z, C64::new(-1.0, 0.0)],
                };
                state.apply_one_site(q, &m);
            }
            state.promote_to_complex();
            if let SvStorage::Complex(v) = &mut state.storage {
                let factor = -0.5 * i_unit;
                v.iter_mut().for_each(|x| *x *= factor);
            }
        }
        Operation::QuditRotation { kind, sites, .. } => {
            let mat = qudit_rotation_deriv_generator(*kind, dims, sites);
            match *sites.as_slice() {
                [t] => state.apply_one_site(t, &mat),
                [a, b] => state.apply_two_site(a, b, &mat),
                _ => unreachable!("validated on insertion"),
            }
        }
        _ => {
            return Err(Error::InvalidArgument(format!(
                "operation {op:?} is not parameterisable"
            )));
        }
    }
    Ok(())
}

pub(crate) enum TrajFlow {
    Normal,
    Break,
    Continue,
}

pub(crate) trait QuditTrajectoryEngine {
    fn run_unitary(&mut self, circuit: &Circuit) -> Result<(), Error>;
    fn measure_site_dyn(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error>;
    fn reset_site_dyn(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error>;
}

impl QuditTrajectoryEngine for QuditStatevector {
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

pub(crate) fn run_qudit_trajectory_body<E: QuditTrajectoryEngine>(
    engine: &mut E,
    circuit: &Circuit,
    clvals: &mut [u64],
    rng: &mut impl Rng,
) -> Result<TrajFlow, Error> {
    const MAX_LOOP_PASSES: usize = 1_000_000;
    for piece in circuit.pieces() {
        match piece {
            Piece::Gates(run) => {
                if !run.is_empty() || run.global_phase() != 0.0 {
                    engine.run_unitary(&run)?;
                }
            }
            Piece::Instruction(inst) => match inst {
                Instruction::Measure { qubit, clbit } => {
                    let outcome = engine.measure_site_dyn(*qubit, rng)?;
                    clvals[*clbit] = outcome as u64;
                }
                Instruction::Reset { qubit } => {
                    let _ = engine.reset_site_dyn(*qubit, rng)?;
                }
                Instruction::Assign { clbit, value } => {
                    clvals[*clbit] = value.eval_values(clvals);
                }
                Instruction::IfElse {
                    condition,
                    then,
                    otherwise,
                } => {
                    let branch = if condition.holds_values(clvals) {
                        then
                    } else {
                        otherwise
                    };
                    let flow = run_qudit_trajectory_body(engine, branch, clvals, rng)?;
                    if !matches!(flow, TrajFlow::Normal) {
                        return Ok(flow);
                    }
                }
                Instruction::While { condition, body } => {
                    let mut passes = 0usize;
                    while condition.holds_values(clvals) {
                        passes += 1;
                        if passes > MAX_LOOP_PASSES {
                            return Err(Error::NotConverged(format!(
                                "while loop exceeded {MAX_LOOP_PASSES} passes"
                            )));
                        }
                        match run_qudit_trajectory_body(engine, body, clvals, rng)? {
                            TrajFlow::Normal | TrajFlow::Continue => {}
                            TrajFlow::Break => break,
                        }
                    }
                }
                Instruction::For { passes } => {
                    for body in passes {
                        match run_qudit_trajectory_body(engine, body, clvals, rng)? {
                            TrajFlow::Normal | TrajFlow::Continue => {}
                            TrajFlow::Break => break,
                        }
                    }
                }
                Instruction::Break => return Ok(TrajFlow::Break),
                Instruction::Continue => return Ok(TrajFlow::Continue),
            },
        }
    }
    Ok(TrajFlow::Normal)
}

fn validate_dims(dims: &[usize]) -> Result<usize, Error> {
    if dims.is_empty() {
        return Err(Error::InvalidArgument(
            "QuditStatevector requires at least one site".into(),
        ));
    }
    let mut total = 1usize;
    for (i, &d) in dims.iter().enumerate() {
        if d == 0 {
            return Err(Error::InvalidArgument(format!(
                "site {i} has dimension 0; dimensions must be >= 1"
            )));
        }
        total = total
            .checked_mul(d)
            .ok_or_else(|| Error::InvalidArgument("statevector dimension overflow".into()))?;
        if total > MAX_STATEVECTOR_DIM {
            return Err(Error::InvalidArgument(format!(
                "statevector dimension {total} exceeds limit {MAX_STATEVECTOR_DIM}"
            )));
        }
    }
    Ok(total)
}

fn apply_one_site_slice<T: QuditScalar>(
    amps: &mut [T],
    before: usize,
    d: usize,
    after: usize,
    u: &[T],
) {
    let block = d * after;
    let apply_block = |chunk: &mut [T]| {
        let mut tmp = vec![T::ZERO; d];
        for a in 0..after {
            for (p_out, slot) in tmp.iter_mut().enumerate().take(d) {
                let mut acc = T::ZERO;
                let row = p_out * d;
                for p_in in 0..d {
                    acc += u[row + p_in] * chunk[p_in * after + a];
                }
                *slot = acc;
            }
            for p_out in 0..d {
                chunk[p_out * after + a] = tmp[p_out];
            }
        }
    };
    if before * block >= 4096 && before >= 2 {
        amps.par_chunks_mut(block).for_each(apply_block);
    } else {
        amps.chunks_mut(block).for_each(apply_block);
    }
}

fn apply_two_site_slice<T: QuditScalar>(
    amps: &mut [T],
    before: usize,
    d_lo: usize,
    mid: usize,
    d_hi: usize,
    after: usize,
    u: &[T],
) {
    let stride_hi = after;
    let stride_mid = d_hi * after;
    let stride_lo = mid * stride_mid;
    let block = d_lo * stride_lo;
    let dim = d_lo * d_hi;

    let apply_block = |chunk: &mut [T]| {
        let mut inp = vec![T::ZERO; dim];
        let mut out = vec![T::ZERO; dim];
        for m in 0..mid {
            let m_off = m * stride_mid;
            for a in 0..after {
                let base = m_off + a;
                for p_lo in 0..d_lo {
                    let lo_off = p_lo * stride_lo + base;
                    for p_hi in 0..d_hi {
                        inp[p_lo * d_hi + p_hi] = chunk[lo_off + p_hi * stride_hi];
                    }
                }
                for (row, slot) in out.iter_mut().enumerate().take(dim) {
                    let mut acc = T::ZERO;
                    let r_off = row * dim;
                    for (col, &iv) in inp.iter().enumerate().take(dim) {
                        acc += u[r_off + col] * iv;
                    }
                    *slot = acc;
                }
                for p_lo in 0..d_lo {
                    let lo_off = p_lo * stride_lo + base;
                    for p_hi in 0..d_hi {
                        chunk[lo_off + p_hi * stride_hi] = out[p_lo * d_hi + p_hi];
                    }
                }
            }
        }
    };

    if before * block >= 4096 && before >= 2 {
        amps.par_chunks_mut(block).for_each(apply_block);
    } else {
        amps.chunks_mut(block).for_each(apply_block);
    }
}

/// Matrix-free linear operator applying a sparse [`QuditMpo`] directly to a
/// dense mixed-dimension statevector.
struct StatevectorMpoOp<'a> {
    mpo: &'a QuditMpo,
}

fn apply_mpo_statevector<T: QuditScalar>(mpo: &QuditMpo, x: &[T], out: &mut [T]) {
    let total = x.len();
    let is_real = mpo.is_real();
    let mut cur: Vec<T> = x.to_vec();
    // Little-endian mixed-radix: sweep sites n-1 down to 0 using `by_left`.
    // `outer_dim` tracks already-processed sites (i+1..n), `inner_dim` tracks
    // remaining sites (0..=i).
    let mut outer_dim = 1usize;
    let mut inner_dim = total;

    for site in mpo.sites.iter().rev() {
        let d = site.phys;
        let w_in = site.right;
        let w_out = site.left;
        let after = inner_dim / d;
        let mut next = vec![T::ZERO; outer_dim * d * w_out * after];
        let tab = &site.by_left;

        let cur_ref = &cur;
        let in_stride = w_in * d * after;
        let out_stride = d * w_out * after;
        let process_outer = |(o_idx, out_chunk): (usize, &mut [T])| {
            let cur_base = o_idx * in_stride;
            for &(a, p_out, start, end) in &tab.active {
                let dst = &mut out_chunk[(p_out as usize * w_out + a as usize) * after..][..after];
                for idx in start..end {
                    let b = tab.in_bond[idx] as usize;
                    let p_in = tab.p_in[idx] as usize;
                    let coeff = tab.coeff[idx];
                    let src = &cur_ref[cur_base + (b * d + p_in) * after..][..after];
                    T::mpo_axpy_slice(dst, src, coeff, is_real);
                }
            }
        };

        if outer_dim >= 4 && next.len() >= 4096 {
            next.par_chunks_mut(out_stride)
                .enumerate()
                .for_each(process_outer);
        } else {
            next.chunks_mut(out_stride)
                .enumerate()
                .for_each(process_outer);
        }

        cur = next;
        outer_dim *= d;
        inner_dim = after;
    }
    out.copy_from_slice(&cur);
}

impl LinearOperator<f64> for StatevectorMpoOp<'_> {
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        apply_mpo_statevector(self.mpo, x, out);
    }
}

impl LinearOperator<C64> for StatevectorMpoOp<'_> {
    fn apply(&self, x: &[C64], out: &mut [C64]) {
        apply_mpo_statevector(self.mpo, x, out);
    }
}

fn random_unit_real(dim: usize, seed: u64) -> Vec<f64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut v: Vec<f64> = (0..dim)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect();
    let nrm = norm(&v);
    if nrm > 0.0 {
        for x in &mut v {
            *x /= nrm;
        }
    } else if !v.is_empty() {
        v[0] = 1.0;
    }
    v
}

fn random_unit_complex(dim: usize, seed: u64) -> Vec<C64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut v: Vec<C64> = (0..dim).map(|_| C64::new(next(), next())).collect();
    let nrm = norm(&v);
    if nrm > 0.0 {
        for x in &mut v {
            *x /= nrm;
        }
    } else if !v.is_empty() {
        v[0] = C64::new(1.0, 0.0);
    }
    v
}

impl QuditExecutor for QuditStatevector {
    fn exec_one_site(&mut self, site: usize, matrix: &[C64]) -> Result<(), Error> {
        self.apply_one_site(site, matrix);
        Ok(())
    }

    fn exec_two_site(&mut self, a: usize, b: usize, matrix: &[C64]) -> Result<(), Error> {
        self.apply_two_site(a, b, matrix);
        Ok(())
    }

    fn exec_phase(&mut self, phase: f64) {
        self.scale_phase(phase);
    }

    fn exec_evolve(
        &mut self,
        mpo: &QuditMpo,
        time: f64,
        _steps: Option<usize>,
    ) -> Result<(), Error> {
        self.evolve(mpo, time)
    }
}
