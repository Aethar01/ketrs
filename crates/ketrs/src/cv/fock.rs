//! Universal cutoff Fock-space simulators:
//! - [`FockState`]: pure statevector (`cutoff^m` amplitudes) supporting all
//!   Gaussian and non-Gaussian gates, all 4 measurement types (homodyne,
//!   heterodyne, photon counting, threshold) with mid-circuit feed-forward,
//!   Monte Carlo noise trajectories, and exact truncation-error reporting.
//! - [`FockDensityMatrix`]: exact mixed-state density matrix (`cutoff^m × cutoff^m`)
//!   supporting thermal inputs, all gates, and exact CPTP CV noise channels
//!   (`Loss`, `ThermalLoss`, `Dephasing`, `AdditiveNoise`).

use super::circuit::{Measurement, ModeCircuit, ModeOp};
use super::fixed_n::givens_decompose;
use super::fock_ops::{
    QuadEigen, beam_splitter_blocks, cached_quad_eigen, cubic_phase_matrix, displacement_matrix,
    hermite_fock_wavefunctions, hermite_fock_wavefunctions_with_tables, quadratic_phase_matrix,
    squeezing_matrix, squeezing_parity_blocks, two_mode_squeezing_blocks,
};
use super::gate::{ModeGate, TwoModeGate};
use super::noise::{
    CvChannel, amp_kraus_diags, apply_amp_kraus_vec, apply_loss_kraus_vec, loss_kraus_diags,
};
use super::state::ModeState;
use crate::error::Error;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use std::sync::Arc;

/// Minimum statevector length for parallelising gate loops with rayon.
const PAR_MIN_LEN: usize = 4096;

/// Minimum shot count for parallelising multi-shot sampling.
const SAMPLE_PAR_MIN_SHOTS: usize = 64;

/// Universal cutoff Fock-space pure statevector (`cutoff^m` amplitudes).
///
/// Mode `0` is the least significant base-`cutoff` digit of an index, matching
/// the qubit side's ordering.
#[derive(Clone, Debug)]
pub struct FockState {
    n_modes: usize,
    cutoff: usize,
    amps: Vec<C64>,
}

impl FockState {
    /// Checked `cutoff^n_modes`.
    fn checked_dim(n_modes: usize, cutoff: usize) -> Result<usize, Error> {
        if cutoff == 0 {
            return Err(Error::InvalidArgument(
                "Fock cutoff must be at least 1".into(),
            ));
        }
        let mut dim = 1usize;
        for _ in 0..n_modes {
            dim = dim.checked_mul(cutoff).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "Fock Hilbert space dimension {cutoff}^{n_modes} overflows usize"
                ))
            })?;
        }
        Ok(dim)
    }

    /// The `n_modes`-mode vacuum `|0…0⟩` with Fock cutoff `cutoff`.
    pub fn vacuum(n_modes: usize, cutoff: usize) -> Result<Self, Error> {
        let dim = Self::checked_dim(n_modes, cutoff)?;
        let mut amps = vec![C64::new(0.0, 0.0); dim];
        amps[0] = C64::new(1.0, 0.0);
        Ok(FockState {
            n_modes,
            cutoff,
            amps,
        })
    }

    /// Build initial product state from pure `ModeState` inputs.
    fn from_inputs(inputs: &[ModeState], cutoff: usize) -> Result<Self, Error> {
        let n_modes = inputs.len();
        let dim = Self::checked_dim(n_modes, cutoff)?;
        let per_mode: Vec<Vec<C64>> = inputs
            .iter()
            .enumerate()
            .map(|(m, s)| {
                s.fock_amplitudes(cutoff).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "input on mode {m} is mixed ({s:?}); use FockDensityMatrix"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut amps = vec![C64::new(0.0, 0.0); dim];
        // Build tensor product iteratively: O(dim) instead of O(m * dim).
        amps[0] = C64::new(1.0, 0.0);
        let mut cur_len = 1usize;
        for pm in &per_mode {
            // Expand [0..cur_len] by outer product with `pm[0..cutoff]`.
            for n in (0..cutoff).rev() {
                let c_n = pm[n];
                let dst_off = n * cur_len;
                for i in 0..cur_len {
                    amps[dst_off + i] = amps[i] * c_n;
                }
            }
            cur_len *= cutoff;
        }
        Ok(FockState {
            n_modes,
            cutoff,
            amps,
        })
    }

    /// Run a bound, measurement-free circuit with Fock cutoff `cutoff`.
    pub fn from_circuit(circuit: &ModeCircuit, cutoff: usize) -> Result<Self, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if !circuit.is_unitary() {
            return Err(Error::InvalidArgument(
                "circuit has measurements or noise channels; use run_trajectory/sample_circuit (Python) or FockState::run/sample (Rust)".into(),
            ));
        }
        let mut state = Self::from_inputs(circuit.inputs(), cutoff)?;
        for op in circuit.ops() {
            state.apply_unitary_op(op, &[])?;
        }
        Ok(state)
    }

    /// Run one shot of a bound circuit (with arbitrary measurements and
    /// feed-forward), returning the final state and measurement results.
    pub fn run<R: Rng + ?Sized>(
        circuit: &ModeCircuit,
        cutoff: usize,
        rng: &mut R,
    ) -> Result<(Self, Vec<f64>), Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        let mut state = Self::from_inputs(circuit.inputs(), cutoff)?;
        let mut results = Vec::with_capacity(circuit.n_results());
        state.run_ops(circuit.ops(), &mut results, rng)?;
        Ok((state, results))
    }

    /// Apply every operation in a bound `circuit` to this state in place
    /// (ignoring the circuit's initial `set_input` states), returning any
    /// measurement results.
    pub fn apply_circuit<R: Rng + ?Sized>(
        &mut self,
        circuit: &ModeCircuit,
        rng: &mut R,
    ) -> Result<Vec<f64>, Error> {
        if circuit.n_modes() != self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} modes, expected {}",
                circuit.n_modes(),
                self.n_modes
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        let mut results = Vec::with_capacity(circuit.n_results());
        self.run_ops(circuit.ops(), &mut results, rng)?;
        Ok(results)
    }

    /// Sample `shots` independent measurement trajectories from a bound circuit.
    ///
    /// Runs the unitary prefix before the first measurement once; uses a
    /// single-CDF fast path when all measurements are terminal PNR / threshold
    /// on distinct modes.
    pub fn sample<R: Rng + ?Sized>(
        circuit: &ModeCircuit,
        cutoff: usize,
        shots: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if shots == 0 {
            return Ok(Vec::new());
        }
        let ops = circuit.ops();
        let first_stochastic = ops
            .iter()
            .position(|op| matches!(op, ModeOp::Measure { .. } | ModeOp::Channel { .. }))
            .unwrap_or(ops.len());

        let mut prefix = Self::from_inputs(circuit.inputs(), cutoff)?;
        for op in &ops[..first_stochastic] {
            prefix.apply_unitary_op(op, &[])?;
        }
        let suffix = &ops[first_stochastic..];
        if suffix.is_empty() {
            return Ok(vec![Vec::new(); shots]);
        }

        // Fast path: terminal PNR / threshold on distinct modes.
        if let Some(spec) = terminal_pnr_plan(suffix, prefix.n_modes) {
            return Ok(prefix.sample_terminal_pnr(&spec, shots, rng));
        }

        let n_res = circuit.n_results();
        if shots >= SAMPLE_PAR_MIN_SHOTS {
            let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
            seeds
                .into_par_iter()
                .map(|seed| {
                    let mut local_rng = StdRng::seed_from_u64(seed);
                    let mut st = prefix.clone();
                    let mut res = Vec::with_capacity(n_res);
                    st.run_ops(suffix, &mut res, &mut local_rng)?;
                    Ok(res)
                })
                .collect()
        } else {
            let mut out = Vec::with_capacity(shots);
            for _ in 0..shots {
                let mut st = prefix.clone();
                let mut res = Vec::with_capacity(n_res);
                st.run_ops(suffix, &mut res, rng)?;
                out.push(res);
            }
            Ok(out)
        }
    }

    fn run_ops<R: Rng + ?Sized>(
        &mut self,
        ops: &[ModeOp],
        results: &mut Vec<f64>,
        rng: &mut R,
    ) -> Result<(), Error> {
        for op in ops {
            match op {
                ModeOp::Measure {
                    mode, measurement, ..
                } => match *measurement {
                    Measurement::PhotonCount => {
                        let k = self.measure_photons(*mode, rng)?;
                        results.push(k as f64);
                    }
                    Measurement::Threshold => {
                        let c = self.measure_threshold(*mode, rng)?;
                        results.push(if c { 1.0 } else { 0.0 });
                    }
                    Measurement::Homodyne { phi } => {
                        let angle = phi.evaluate(results)?;
                        let q = self.measure_homodyne(*mode, angle, rng)?;
                        results.push(q);
                    }
                    Measurement::Heterodyne => {
                        let (re, im) = self.measure_heterodyne(*mode, rng)?;
                        results.push(re);
                        results.push(im);
                    }
                },
                ModeOp::Channel { channel, mode } => {
                    self.apply_channel(channel, *mode, rng)?;
                }
                other => self.apply_unitary_op(other, results)?,
            }
        }
        Ok(())
    }

    fn apply_unitary_op(&mut self, op: &ModeOp, results: &[f64]) -> Result<(), Error> {
        match op {
            ModeOp::Gate { gate, mode } => match *gate {
                ModeGate::Rotation { phi } => self.rotation(phi.evaluate(results)?, *mode),
                ModeGate::Displacement { r, phi } => {
                    self.displace(r.evaluate(results)?, phi.evaluate(results)?, *mode)
                }
                ModeGate::Squeezing { r, phi } => {
                    self.squeeze(r.evaluate(results)?, phi.evaluate(results)?, *mode)
                }
                ModeGate::QuadraticPhase { s } => self.quadratic_phase(s.evaluate(results)?, *mode),
                ModeGate::CubicPhase { gamma } => self.cubic_phase(gamma.evaluate(results)?, *mode),
                ModeGate::Kerr { kappa } => self.kerr(kappa.evaluate(results)?, *mode),
            },
            ModeOp::TwoModeGate { gate, modes } => {
                let [a, b] = *modes;
                match *gate {
                    TwoModeGate::BeamSplitter { theta, phi } => {
                        self.beam_splitter(theta.evaluate(results)?, phi.evaluate(results)?, a, b)
                    }
                    TwoModeGate::TwoModeSqueezing { r, phi } => {
                        self.two_mode_squeeze(r.evaluate(results)?, phi.evaluate(results)?, a, b)
                    }
                    TwoModeGate::ControlledX { s } => self.cx(s.evaluate(results)?, a, b),
                    TwoModeGate::ControlledZ { s } => self.cz(s.evaluate(results)?, a, b),
                    TwoModeGate::CrossKerr { kappa } => {
                        self.cross_kerr(kappa.evaluate(results)?, a, b)
                    }
                }
            }
            ModeOp::Passive { modes, matrix } => self.apply_passive(modes, matrix),
            ModeOp::Channel { .. } => Err(Error::InvalidArgument(
                "circuit has noise channels; use FockState::run, FockState::sample, or FockDensityMatrix::from_circuit".into(),
            )),
            ModeOp::Measure { .. } => Err(Error::InvalidArgument(
                "unexpected measurement in unitary execution".into(),
            )),
        }
    }

    // -----------------------------------------------------------------------
    // Accessors, error metrics, & observables
    // -----------------------------------------------------------------------

    /// Number of modes.
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Fock cutoff per mode.
    pub fn cutoff(&self) -> usize {
        self.cutoff
    }

    /// Raw amplitudes of length `cutoff^n_modes` (mode 0 least significant).
    pub fn amplitudes(&self) -> &[C64] {
        &self.amps
    }

    #[inline]
    fn stride(&self, mode: usize) -> usize {
        self.cutoff.pow(mode as u32)
    }

    #[inline]
    fn check_mode(&self, mode: usize) -> Result<(), Error> {
        if mode < self.n_modes {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "mode {mode} out of range for {} modes",
                self.n_modes
            )))
        }
    }

    #[inline]
    fn check_pair(&self, a: usize, b: usize) -> Result<(), Error> {
        self.check_mode(a)?;
        self.check_mode(b)?;
        if a == b {
            return Err(Error::InvalidArgument(format!(
                "mode {a} used more than once"
            )));
        }
        Ok(())
    }

    /// Index of occupation pattern `pattern` (mode 0 least significant).
    pub fn index(&self, pattern: &[usize]) -> Result<usize, Error> {
        if pattern.len() != self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "pattern has {} modes, expected {}",
                pattern.len(),
                self.n_modes
            )));
        }
        let mut idx = 0usize;
        let mut stride = 1usize;
        for &n in pattern {
            if n >= self.cutoff {
                return Err(Error::InvalidArgument(format!(
                    "photon number {n} exceeds cutoff {}",
                    self.cutoff
                )));
            }
            idx += n * stride;
            stride *= self.cutoff;
        }
        Ok(idx)
    }

    /// Amplitude `⟨pattern|ψ⟩`.
    pub fn amplitude(&self, pattern: &[usize]) -> Result<C64, Error> {
        Ok(self.amps[self.index(pattern)?])
    }

    /// Probability `|⟨pattern|ψ⟩|²`.
    pub fn probability(&self, pattern: &[usize]) -> Result<f64, Error> {
        Ok(self.amplitude(pattern)?.norm_sqr())
    }

    /// All basis probabilities `|c_i|²`.
    pub fn probabilities(&self) -> Vec<f64> {
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps.par_iter().map(|z| z.norm_sqr()).collect()
        } else {
            self.amps.iter().map(|z| z.norm_sqr()).collect()
        }
    }

    /// Squared norm `‖ψ‖²`. Deviations below `1.0` measure probability leaked
    /// above the Fock cutoff.
    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|z| z.norm_sqr()).sum()
    }

    /// Probability leaked outside the Fock cutoff: `(1 − ‖ψ‖²).max(0)`.
    pub fn truncation_error(&self) -> f64 {
        (1.0 - self.norm_sqr()).max(0.0)
    }

    /// Total probability mass sitting on the highest Fock level `cutoff - 1`
    /// of any mode, indicating proximity to truncation.
    pub fn boundary_weight(&self) -> f64 {
        let d = self.cutoff;
        if d <= 1 {
            return self.norm_sqr();
        }
        if self.n_modes == 0 {
            return 0.0;
        }
        if self.n_modes == 1 {
            return self.amps[d - 1].norm_sqr();
        }
        let top_stride = self.amps.len() / d;
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps
                .par_chunks_exact(top_stride)
                .enumerate()
                .map(|(n, slice)| {
                    if n == d - 1 {
                        slice.iter().map(|z| z.norm_sqr()).sum()
                    } else {
                        boundary_weight_rec(slice, self.n_modes - 1, d)
                    }
                })
                .sum()
        } else {
            boundary_weight_rec(&self.amps, self.n_modes, d)
        }
    }

    /// `⟨n̂⟩` on `mode`.
    pub fn mean_photons(&self, mode: usize) -> Result<f64, Error> {
        self.check_mode(mode)?;
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;
        let mut total = 0.0;
        for outer in 0..n_outer {
            let base = outer * block;
            for n in 1..d {
                let nf = n as f64;
                let off = base + n * stride;
                let w: f64 = self.amps[off..off + stride]
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum();
                total += nf * w;
            }
        }
        Ok(total)
    }

    /// `⟨a⟩` on `mode`.
    fn mean_a(&self, mode: usize) -> Result<C64, Error> {
        self.check_mode(mode)?;
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;
        let mut total = C64::new(0.0, 0.0);
        for outer in 0..n_outer {
            let base = outer * block;
            for n in 1..d {
                let s = (n as f64).sqrt();
                let hi = base + n * stride;
                let lo = hi - stride;
                let mut dot = C64::new(0.0, 0.0);
                for inner in 0..stride {
                    dot += self.amps[lo + inner].conj() * self.amps[hi + inner];
                }
                total += dot * s;
            }
        }
        Ok(total)
    }

    /// `⟨x̂⟩ = 2 Re⟨a⟩` on `mode`.
    pub fn mean_x(&self, mode: usize) -> Result<f64, Error> {
        Ok(2.0 * self.mean_a(mode)?.re)
    }

    /// `⟨p̂⟩ = 2 Im⟨a⟩` on `mode`.
    pub fn mean_p(&self, mode: usize) -> Result<f64, Error> {
        Ok(2.0 * self.mean_a(mode)?.im)
    }

    // -----------------------------------------------------------------------
    // Single-mode, two-mode, and multi-mode gates
    // -----------------------------------------------------------------------

    /// Rotation `R(φ) = exp(iφ n̂)` on `mode` (diagonal `O(d^m)`).
    pub fn rotation(&mut self, phi: f64, mode: usize) -> Result<(), Error> {
        self.check_mode(mode)?;
        if phi == 0.0 {
            return Ok(());
        }
        let phases: Vec<C64> = (0..self.cutoff)
            .map(|n| C64::from_polar(1.0, phi * (n as f64)))
            .collect();
        self.apply_diagonal_1(mode, &phases);
        Ok(())
    }

    /// Kerr `K(κ) = exp(iκ n̂²)` on `mode` (diagonal `O(d^m)`).
    pub fn kerr(&mut self, kappa: f64, mode: usize) -> Result<(), Error> {
        self.check_mode(mode)?;
        if kappa == 0.0 {
            return Ok(());
        }
        let phases: Vec<C64> = (0..self.cutoff)
            .map(|n| C64::from_polar(1.0, kappa * ((n * n) as f64)))
            .collect();
        self.apply_diagonal_1(mode, &phases);
        Ok(())
    }

    /// Displacement `D(r e^{iφ})` on `mode`.
    pub fn displace(&mut self, r: f64, phi: f64, mode: usize) -> Result<(), Error> {
        self.check_mode(mode)?;
        if r == 0.0 {
            return Ok(());
        }
        let u = displacement_matrix(C64::from_polar(r, phi), self.cutoff);
        self.apply_dense_1(mode, &u);
        Ok(())
    }

    /// Squeezing `S(r e^{iφ})` on `mode`.
    pub fn squeeze(&mut self, r: f64, phi: f64, mode: usize) -> Result<(), Error> {
        self.check_mode(mode)?;
        if r == 0.0 {
            return Ok(());
        }
        if self.cutoff >= 4 {
            let (u_even, u_odd) = squeezing_parity_blocks(r, phi, self.cutoff);
            self.apply_parity_1(mode, &u_even, &u_odd);
        } else {
            let u = squeezing_matrix(r, phi, self.cutoff);
            self.apply_dense_1(mode, &u);
        }
        Ok(())
    }

    /// Quadratic phase `P(s)` on `mode`.
    pub fn quadratic_phase(&mut self, s: f64, mode: usize) -> Result<(), Error> {
        self.check_mode(mode)?;
        if s == 0.0 {
            return Ok(());
        }
        let u = quadratic_phase_matrix(s, self.cutoff);
        self.apply_dense_1(mode, &u);
        Ok(())
    }

    /// Cubic phase `V(γ)` on `mode`.
    pub fn cubic_phase(&mut self, gamma: f64, mode: usize) -> Result<(), Error> {
        self.check_mode(mode)?;
        if gamma == 0.0 {
            return Ok(());
        }
        let u = cubic_phase_matrix(gamma, self.cutoff);
        self.apply_dense_1(mode, &u);
        Ok(())
    }

    /// Cross-Kerr `CK(κ) = exp(iκ n̂_a n̂_b)` on `(a, b)` (diagonal `O(d^m)`).
    pub fn cross_kerr(&mut self, kappa: f64, a: usize, b: usize) -> Result<(), Error> {
        self.check_pair(a, b)?;
        if kappa == 0.0 || self.cutoff <= 1 {
            return Ok(());
        }
        let d = self.cutoff;
        let sa = self.stride(a);
        let sb = self.stride(b);
        let phases: Vec<C64> = (0..d * d)
            .map(|ij| {
                let (na, nb) = (ij / d, ij % d);
                C64::from_polar(1.0, kappa * ((na * nb) as f64))
            })
            .collect();
        let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let mid_stride = s_lo * d;
        let n_mid = s_hi / mid_stride;
        let one = C64::new(1.0, 0.0);
        let apply_hi_chunk = |n_hi: usize, chunk: &mut [C64]| {
            if n_hi == 0 {
                return;
            }
            let row = n_hi * d;
            if s_lo == 1 {
                for mid in 0..n_mid {
                    let base = mid * mid_stride;
                    for n_lo in 1..d {
                        let ph = phases[row + n_lo];
                        if ph != one {
                            chunk[base + n_lo] *= ph;
                        }
                    }
                }
            } else {
                for mid in 0..n_mid {
                    let base = mid * mid_stride;
                    for n_lo in 1..d {
                        let ph = phases[row + n_lo];
                        if ph != one {
                            let off = base + n_lo * s_lo;
                            for z in &mut chunk[off..off + s_lo] {
                                *z *= ph;
                            }
                        }
                    }
                }
            }
        };
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps
                .par_chunks_exact_mut(s_hi)
                .enumerate()
                .for_each(|(idx, chunk)| apply_hi_chunk(idx % d, chunk));
        } else {
            for (idx, chunk) in self.amps.chunks_exact_mut(s_hi).enumerate() {
                apply_hi_chunk(idx % d, chunk);
            }
        }
        Ok(())
    }

    /// Beam splitter `BS(θ, φ)` on `(a, b)` using exact photon-number-conserving
    /// `(s + 1) × (s + 1)` blocks (`O(d^{m+1})` instead of `O(d^{m+2})`).
    pub fn beam_splitter(&mut self, theta: f64, phi: f64, a: usize, b: usize) -> Result<(), Error> {
        self.check_pair(a, b)?;
        if theta == 0.0 {
            return Ok(());
        }
        let blocks = beam_splitter_blocks(theta, phi, self.cutoff);
        self.apply_sum_conserving_2(a, b, &blocks);
        Ok(())
    }

    /// Two-mode squeezing `S₂(r e^{iφ})` on `(a, b)` using exact
    /// photon-difference-conserving blocks (`O(d^{m+1})` instead of `O(d^{m+2})`).
    pub fn two_mode_squeeze(&mut self, r: f64, phi: f64, a: usize, b: usize) -> Result<(), Error> {
        self.check_pair(a, b)?;
        if r == 0.0 {
            return Ok(());
        }
        let blocks = two_mode_squeezing_blocks(r, phi, self.cutoff);
        self.apply_diff_conserving_2(a, b, &blocks);
        Ok(())
    }

    /// `CX(s) = exp(−i s x̂_a p̂_b / 2)` on `(a, b)` via factored padded
    /// quadrature eigenbases (`O(d^{m-2} · d · big²)`).
    pub fn cx(&mut self, s: f64, a: usize, b: usize) -> Result<(), Error> {
        self.check_pair(a, b)?;
        if s == 0.0 {
            return Ok(());
        }
        self.apply_quad_product_2(a, b, s, true);
        Ok(())
    }

    /// `CZ(s) = exp(i s x̂_a x̂_b / 2)` on `(a, b)` via factored padded
    /// quadrature eigenbases.
    pub fn cz(&mut self, s: f64, a: usize, b: usize) -> Result<(), Error> {
        self.check_pair(a, b)?;
        if s == 0.0 {
            return Ok(());
        }
        self.apply_quad_product_2(a, b, s, false);
        Ok(())
    }

    /// Passive linear-optics unitary `U` on `modes`, decomposed via exact
    /// Givens rotations into `O(k²)` sparse 2-mode blocks + `k` rotations.
    pub fn apply_passive(&mut self, modes: &[usize], matrix: &[C64]) -> Result<(), Error> {
        let k = modes.len();
        if matrix.len() != k * k {
            return Err(Error::InvalidArgument(format!(
                "passive block on {k} modes needs {} entries, got {}",
                k * k,
                matrix.len()
            )));
        }
        for (i, &m) in modes.iter().enumerate() {
            self.check_mode(m)?;
            if modes[..i].contains(&m) {
                return Err(Error::InvalidArgument(format!(
                    "mode {m} used more than once"
                )));
            }
        }
        if k == 0 {
            return Ok(());
        }
        if k == 1 {
            return self.rotation(matrix[0].arg(), modes[0]);
        }
        let (ops, diag_phases) = givens_decompose(matrix, k);
        for (i, &phi) in diag_phases.iter().enumerate() {
            if phi.abs() > 1e-15 {
                self.rotation(phi, modes[i])?;
            }
        }
        for (i, j, u2) in ops.into_iter().rev() {
            let blocks = super::fixed_n::build_two_mode_blocks(&u2, 2 * (self.cutoff - 1));
            self.apply_sum_conserving_2(modes[i], modes[j], &blocks);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Fast Fock gate application kernels
    // -----------------------------------------------------------------------

    fn apply_diagonal_1(&mut self, mode: usize, phases: &[C64]) {
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps.par_chunks_exact_mut(block).for_each(|chunk| {
                for (n, &ph) in phases.iter().enumerate() {
                    if ph != C64::new(1.0, 0.0) {
                        for z in &mut chunk[n * stride..(n + 1) * stride] {
                            *z *= ph;
                        }
                    }
                }
            });
        } else {
            for chunk in self.amps.chunks_exact_mut(block) {
                for (n, &ph) in phases.iter().enumerate() {
                    if ph != C64::new(1.0, 0.0) {
                        for z in &mut chunk[n * stride..(n + 1) * stride] {
                            *z *= ph;
                        }
                    }
                }
            }
        }
    }

    fn apply_dense_1(&mut self, mode: usize, u: &[C64]) {
        const TILE_COLS: usize = 64;
        const STRIDE_TILE: usize = 256;
        let d = self.cutoff;
        if d == 0 {
            return;
        }
        let stride = self.stride(mode);
        let block = stride * d;
        let one = C64::new(1.0, 0.0);
        let zero = C64::new(0.0, 0.0);
        let u_mat = MatRef::from_row_major_slice(u, d, d);

        if stride == 1 {
            let n_cols = self.amps.len() / d;
            if n_cols <= 2 {
                let mut tmp = vec![zero; d];
                for chunk in self.amps.chunks_exact_mut(d) {
                    tmp.copy_from_slice(chunk);
                    for (r, out_slot) in chunk.iter_mut().enumerate() {
                        let row = &u[r * d..(r + 1) * d];
                        let mut acc = zero;
                        for (&m, &v) in row.iter().zip(&tmp) {
                            acc += m * v;
                        }
                        *out_slot = acc;
                    }
                }
                return;
            }
            let tile_elems = d * TILE_COLS;
            let apply_tile = |buf: &mut Vec<C64>, chunk: &mut [C64]| {
                let cols = chunk.len() / d;
                let in_mat = MatRef::from_column_major_slice(chunk, d, cols);
                let out_mat = MatMut::from_column_major_slice_mut(&mut buf[..chunk.len()], d, cols);
                faer_matmul(out_mat, Accum::Replace, u_mat, in_mat, one, Par::Seq);
                chunk.copy_from_slice(&buf[..chunk.len()]);
            };
            if self.amps.len() >= PAR_MIN_LEN && n_cols > TILE_COLS {
                self.amps
                    .par_chunks_mut(tile_elems)
                    .for_each_init(|| vec![zero; tile_elems], apply_tile);
            } else {
                let mut buf = vec![zero; d * n_cols.min(TILE_COLS)];
                for chunk in self.amps.chunks_mut(tile_elems) {
                    apply_tile(&mut buf, chunk);
                }
            }
            return;
        }

        let n_outer = self.amps.len() / block;
        if n_outer == 1 && self.amps.len() >= PAR_MIN_LEN {
            let mut out = vec![zero; block];
            let in_mat = MatRef::from_row_major_slice(&self.amps, d, stride);
            let out_mat = MatMut::from_row_major_slice_mut(&mut out, d, stride);
            faer_matmul(
                out_mat,
                Accum::Replace,
                u_mat,
                in_mat,
                one,
                faer::get_global_parallelism(),
            );
            self.amps.copy_from_slice(&out);
            return;
        }

        let apply_block = |buf: &mut Vec<C64>, chunk: &mut [C64]| {
            if stride <= STRIDE_TILE {
                let in_mat = MatRef::from_row_major_slice(chunk, d, stride);
                let out_mat = MatMut::from_row_major_slice_mut(&mut buf[..block], d, stride);
                faer_matmul(out_mat, Accum::Replace, u_mat, in_mat, one, Par::Seq);
                chunk.copy_from_slice(&buf[..block]);
            } else {
                for c0 in (0..stride).step_by(STRIDE_TILE) {
                    let cols = (stride - c0).min(STRIDE_TILE);
                    let in_mat = MatRef::from_row_major_slice(chunk, d, stride).subcols(c0, cols);
                    let out_mat = MatMut::from_row_major_slice_mut(&mut buf[..d * cols], d, cols);
                    faer_matmul(out_mat, Accum::Replace, u_mat, in_mat, one, Par::Seq);
                    for r in 0..d {
                        chunk[r * stride + c0..r * stride + c0 + cols]
                            .copy_from_slice(&buf[r * cols..(r + 1) * cols]);
                    }
                }
            }
        };

        let buf_len = d * stride.min(STRIDE_TILE);
        if self.amps.len() >= PAR_MIN_LEN && n_outer >= 2 {
            self.amps
                .par_chunks_exact_mut(block)
                .for_each_init(|| vec![zero; buf_len], apply_block);
        } else {
            let mut buf = vec![zero; buf_len];
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_block(&mut buf, chunk);
            }
        }
    }

    /// Apply a checkerboard-parity-preserving 1-mode gate (e.g. squeezing)
    /// from its `d_even × d_even` and `d_odd × d_odd` subblocks (~2× fewer FLOPs).
    fn apply_parity_1(&mut self, mode: usize, u_even: &[C64], u_odd: &[C64]) {
        const TILE_COLS: usize = 64;
        const STRIDE_TILE: usize = 256;
        let d = self.cutoff;
        let d_even = d.div_ceil(2);
        let d_odd = d / 2;
        let stride = self.stride(mode);
        let block = stride * d;
        let one = C64::new(1.0, 0.0);
        let zero = C64::new(0.0, 0.0);
        let ue_mat = MatRef::from_row_major_slice(u_even, d_even, d_even);
        let uo_mat = MatRef::from_row_major_slice(u_odd, d_odd, d_odd);

        if stride == 1 {
            let n_cols = self.amps.len() / d;
            let tile_elems = d * TILE_COLS;
            let scratch_len = d_even * n_cols.min(TILE_COLS);
            let apply_tile = |(in_buf, out_buf): &mut (Vec<C64>, Vec<C64>), chunk: &mut [C64]| {
                let cols = chunk.len() / d;
                // Even parity levels
                for c in 0..cols {
                    let src = &chunk[c * d..(c + 1) * d];
                    let dst = &mut in_buf[c * d_even..(c + 1) * d_even];
                    for r in 0..d_even {
                        dst[r] = src[2 * r];
                    }
                }
                {
                    let in_m =
                        MatRef::from_column_major_slice(&in_buf[..d_even * cols], d_even, cols);
                    let out_m = MatMut::from_column_major_slice_mut(
                        &mut out_buf[..d_even * cols],
                        d_even,
                        cols,
                    );
                    faer_matmul(out_m, Accum::Replace, ue_mat, in_m, one, Par::Seq);
                }
                for c in 0..cols {
                    let src = &out_buf[c * d_even..(c + 1) * d_even];
                    let dst = &mut chunk[c * d..(c + 1) * d];
                    for r in 0..d_even {
                        dst[2 * r] = src[r];
                    }
                }
                // Odd parity levels
                if d_odd > 0 {
                    for c in 0..cols {
                        let src = &chunk[c * d..(c + 1) * d];
                        let dst = &mut in_buf[c * d_odd..(c + 1) * d_odd];
                        for r in 0..d_odd {
                            dst[r] = src[2 * r + 1];
                        }
                    }
                    {
                        let in_m =
                            MatRef::from_column_major_slice(&in_buf[..d_odd * cols], d_odd, cols);
                        let out_m = MatMut::from_column_major_slice_mut(
                            &mut out_buf[..d_odd * cols],
                            d_odd,
                            cols,
                        );
                        faer_matmul(out_m, Accum::Replace, uo_mat, in_m, one, Par::Seq);
                    }
                    for c in 0..cols {
                        let src = &out_buf[c * d_odd..(c + 1) * d_odd];
                        let dst = &mut chunk[c * d..(c + 1) * d];
                        for r in 0..d_odd {
                            dst[2 * r + 1] = src[r];
                        }
                    }
                }
            };
            if self.amps.len() >= PAR_MIN_LEN && n_cols > TILE_COLS {
                self.amps.par_chunks_mut(tile_elems).for_each_init(
                    || {
                        (
                            vec![zero; d_even * TILE_COLS],
                            vec![zero; d_even * TILE_COLS],
                        )
                    },
                    apply_tile,
                );
            } else {
                let mut scratch = (vec![zero; scratch_len], vec![zero; scratch_len]);
                for chunk in self.amps.chunks_mut(tile_elems) {
                    apply_tile(&mut scratch, chunk);
                }
            }
            return;
        }

        let n_outer = self.amps.len() / block;
        if n_outer == 1 && self.amps.len() >= PAR_MIN_LEN {
            let par = faer::get_global_parallelism();
            let mut out = vec![zero; d_even * stride];
            {
                let in_e = MatRef::from_row_major_slice_with_stride(
                    &self.amps,
                    d_even,
                    stride,
                    2 * stride,
                );
                let out_e = MatMut::from_row_major_slice_mut(&mut out, d_even, stride);
                faer_matmul(out_e, Accum::Replace, ue_mat, in_e, one, par);
            }
            for r in 0..d_even {
                self.amps[(2 * r) * stride..(2 * r + 1) * stride]
                    .copy_from_slice(&out[r * stride..(r + 1) * stride]);
            }
            if d_odd > 0 {
                {
                    let in_o = MatRef::from_row_major_slice_with_stride(
                        &self.amps[stride..],
                        d_odd,
                        stride,
                        2 * stride,
                    );
                    let out_o =
                        MatMut::from_row_major_slice_mut(&mut out[..d_odd * stride], d_odd, stride);
                    faer_matmul(out_o, Accum::Replace, uo_mat, in_o, one, par);
                }
                for r in 0..d_odd {
                    self.amps[(2 * r + 1) * stride..(2 * r + 2) * stride]
                        .copy_from_slice(&out[r * stride..(r + 1) * stride]);
                }
            }
            return;
        }

        let apply_block = |buf: &mut Vec<C64>, chunk: &mut [C64]| {
            for c0 in (0..stride).step_by(STRIDE_TILE) {
                let cols = (stride - c0).min(STRIDE_TILE);
                {
                    let in_e =
                        MatRef::from_row_major_slice_with_stride(chunk, d_even, stride, 2 * stride)
                            .subcols(c0, cols);
                    let out_e =
                        MatMut::from_row_major_slice_mut(&mut buf[..d_even * cols], d_even, cols);
                    faer_matmul(out_e, Accum::Replace, ue_mat, in_e, one, Par::Seq);
                }
                for r in 0..d_even {
                    chunk[(2 * r) * stride + c0..(2 * r) * stride + c0 + cols]
                        .copy_from_slice(&buf[r * cols..(r + 1) * cols]);
                }
                if d_odd > 0 {
                    {
                        let in_o = MatRef::from_row_major_slice_with_stride(
                            &chunk[stride..],
                            d_odd,
                            stride,
                            2 * stride,
                        )
                        .subcols(c0, cols);
                        let out_o =
                            MatMut::from_row_major_slice_mut(&mut buf[..d_odd * cols], d_odd, cols);
                        faer_matmul(out_o, Accum::Replace, uo_mat, in_o, one, Par::Seq);
                    }
                    for r in 0..d_odd {
                        chunk[(2 * r + 1) * stride + c0..(2 * r + 1) * stride + c0 + cols]
                            .copy_from_slice(&buf[r * cols..(r + 1) * cols]);
                    }
                }
            }
        };

        let buf_len = d_even * stride.min(STRIDE_TILE);
        if self.amps.len() >= PAR_MIN_LEN && n_outer >= 2 {
            self.amps
                .par_chunks_exact_mut(block)
                .for_each_init(|| vec![zero; buf_len], apply_block);
        } else {
            let mut buf = vec![zero; buf_len];
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_block(&mut buf, chunk);
            }
        }
    }

    /// Apply a photon-number-conserving 2-mode gate on `(a, b)` from its
    /// `(s + 1) × (s + 1)` blocks (`s = 0..=2(d - 1)`).
    fn apply_sum_conserving_2(&mut self, a: usize, b: usize, blocks: &[Vec<C64>]) {
        let d = self.cutoff;
        if d <= 1 {
            return;
        }
        let sa = self.stride(a);
        let sb = self.stride(b);
        let packed = PackedSumBlocks::from_blocks(blocks, d);
        let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let outer_stride = s_hi * d;
        let n_outer = self.amps.len() / outer_stride;
        let scratch_len = d * s_lo.min(SECTOR_TILE);
        let zero = C64::new(0.0, 0.0);
        if self.amps.len() >= PAR_MIN_LEN && n_outer >= 2 {
            self.amps.par_chunks_exact_mut(outer_stride).for_each_init(
                || (vec![zero; scratch_len], Vec::with_capacity(d)),
                |(scratch, nz), chunk| {
                    apply_sum_conserving_2_packed(chunk, d, sa, sb, &packed, scratch, nz);
                },
            );
        } else {
            let mut scratch = vec![zero; scratch_len];
            let mut nz = Vec::with_capacity(d);
            apply_sum_conserving_2_packed(
                &mut self.amps,
                d,
                sa,
                sb,
                &packed,
                &mut scratch,
                &mut nz,
            );
        }
    }

    /// Apply a photon-difference-conserving 2-mode gate on `(a, b)` from its
    /// `2d - 1` blocks (`diff = n_a - n_b ∈ [-(d - 1), d - 1]`).
    fn apply_diff_conserving_2(&mut self, a: usize, b: usize, blocks: &[Vec<C64>]) {
        let d = self.cutoff;
        if d == 0 {
            return;
        }
        let sa = self.stride(a);
        let sb = self.stride(b);
        let packed = PackedDiffBlocks::from_blocks(blocks);
        let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let outer_stride = s_hi * d;
        let n_outer = self.amps.len() / outer_stride;
        let scratch_len = d * s_lo.min(SECTOR_TILE);
        let zero = C64::new(0.0, 0.0);
        if self.amps.len() >= PAR_MIN_LEN && n_outer >= 2 {
            self.amps.par_chunks_exact_mut(outer_stride).for_each_init(
                || (vec![zero; scratch_len], Vec::with_capacity(d)),
                |(scratch, nz), chunk| {
                    apply_diff_conserving_2_packed(chunk, d, sa, sb, &packed, scratch, nz);
                },
            );
        } else {
            let mut scratch = vec![zero; scratch_len];
            let mut nz = Vec::with_capacity(d);
            apply_diff_conserving_2_packed(
                &mut self.amps,
                d,
                sa,
                sb,
                &packed,
                &mut scratch,
                &mut nz,
            );
        }
    }

    /// Apply `CX(s)` (`is_cx = true`) or `CZ(s)` (`is_cx = false`) on `(a, b)`
    /// using the cached padded quadrature eigenbases:
    /// `M' = W_a (Φ ⊙ (W_a† M W_b*)) W_b^T`.
    fn apply_quad_product_2(&mut self, a: usize, b: usize, s: f64, is_cx: bool) {
        let d = self.cutoff;
        let sa = self.stride(a);
        let sb = self.stride(b);
        let qe = cached_quad_eigen(d);
        let bases = QuadBases::new(&qe, d, is_cx);
        let big = bases.big;
        let sign = if is_cx { -0.5 * s } else { 0.5 * s };
        let phi_mat = Mat::from_fn(big, big, |k, l| {
            C64::from_polar(1.0, sign * qe.evals[k] * qe.evals[l])
        });
        let s_hi = sa.max(sb);
        let outer_stride = s_hi * d;
        let n_outer = self.amps.len() / outer_stride;
        if self.amps.len() >= PAR_MIN_LEN && n_outer >= 2 {
            self.amps.par_chunks_exact_mut(outer_stride).for_each_init(
                || QuadScratch::new(d, big),
                |qs, chunk| {
                    apply_quad_factored_with_phi(chunk, d, sa, sb, &bases, &phi_mat, qs);
                },
            );
        } else {
            let mut qs = QuadScratch::new(d, big);
            apply_quad_factored_with_phi(&mut self.amps, d, sa, sb, &bases, &phi_mat, &mut qs);
        }
    }

    // -----------------------------------------------------------------------
    // Measurements (destructive, reset measured mode to vacuum)
    // -----------------------------------------------------------------------

    /// Destructive photon-number measurement on `mode`: samples `k`, projects
    /// onto `|k⟩`, resets `mode` to vacuum `|0⟩`, and returns `k`.
    pub fn measure_photons<R: Rng + ?Sized>(
        &mut self,
        mode: usize,
        rng: &mut R,
    ) -> Result<usize, Error> {
        self.check_mode(mode)?;
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;

        let mut probs = vec![0.0f64; d];
        for outer in 0..n_outer {
            let base = outer * block;
            for (n, p_slot) in probs.iter_mut().enumerate() {
                let off = base + n * stride;
                *p_slot += self.amps[off..off + stride]
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum::<f64>();
            }
        }
        let outcome = sample_index(&probs, rng);
        let inv_norm = if probs[outcome] > 0.0 {
            1.0 / probs[outcome].sqrt()
        } else {
            0.0
        };

        // Move slice `n = outcome` to `n = 0` and zero all other levels.
        for outer in 0..n_outer {
            let base = outer * block;
            let src = base + outcome * stride;
            for inner in 0..stride {
                let v = self.amps[src + inner] * inv_norm;
                self.amps[base + inner] = v;
            }
            for n in 1..d {
                let off = base + n * stride;
                self.amps[off..off + stride].fill(C64::new(0.0, 0.0));
            }
        }
        Ok(outcome)
    }

    /// Destructive threshold measurement on `mode` (exact trajectory
    /// unraveling).
    pub fn measure_threshold<R: Rng + ?Sized>(
        &mut self,
        mode: usize,
        rng: &mut R,
    ) -> Result<bool, Error> {
        Ok(self.measure_photons(mode, rng)? > 0)
    }

    /// Destructive homodyne measurement of `x̂ cos φ + p̂ sin φ` on `mode`.
    /// Samples `q` from the exact marginal quadrature PDF on a fine grid,
    /// conditions the remaining modes on `⟨q|`, and resets `mode` to vacuum.
    pub fn measure_homodyne<R: Rng + ?Sized>(
        &mut self,
        mode: usize,
        phi: f64,
        rng: &mut R,
    ) -> Result<f64, Error> {
        self.check_mode(mode)?;
        if phi != 0.0 {
            self.rotation(-phi, mode)?;
        }
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;

        // Compute the reduced 1-mode density matrix ρ_m (d × d) of `mode`
        // so evaluating p(q) = ψ(q)^T ρ_m ψ(q) costs only O(d²) per grid point!
        let mut rho_m = Vec::new();
        reduced_mode_rho_into(&self.amps, d, stride, &mut rho_m);

        // Classical turning point of level d is √(4d) (for ħ = 2); add margin 5.
        let q_max = (4.0 * (d as f64)).sqrt() + 5.0;
        let n_grid = (200 + 24 * d).min(2048);
        let dq = 2.0 * q_max / (n_grid as f64);

        let mut psi = vec![0.0f64; d];
        let mut cdf = Vec::with_capacity(n_grid);
        let mut cum = 0.0;
        for g in 0..n_grid {
            let q = -q_max + (g as f64 + 0.5) * dq;
            hermite_fock_wavefunctions(q, d, &mut psi);
            let mut pdf = 0.0;
            for n1 in 0..d {
                let p1 = psi[n1];
                pdf += p1 * p1 * rho_m[n1 * d + n1].re;
                for n2 in (n1 + 1)..d {
                    pdf += 2.0 * p1 * psi[n2] * rho_m[n1 * d + n2].re;
                }
            }
            cum += pdf.max(0.0) * dq;
            cdf.push(cum);
        }
        let u = rng.random::<f64>() * cum;
        let idx = cdf.partition_point(|&c| c < u).min(n_grid - 1);
        let frac = rng.random::<f64>();
        let outcome = -q_max + (idx as f64 + frac) * dq;

        // Project onto ⟨outcome| on `mode` and reset `mode` to vacuum.
        hermite_fock_wavefunctions(outcome, d, &mut psi);
        let mut norm_sqr = 0.0;
        for outer in 0..n_outer {
            let base = outer * block;
            for inner in 0..stride {
                let mut acc = C64::new(0.0, 0.0);
                for (n, &w) in psi.iter().enumerate() {
                    acc += self.amps[base + n * stride + inner] * w;
                }
                self.amps[base + inner] = acc;
                norm_sqr += acc.norm_sqr();
            }
            for n in 1..d {
                let off = base + n * stride;
                self.amps[off..off + stride].fill(C64::new(0.0, 0.0));
            }
        }
        if norm_sqr > 0.0 {
            let inv = 1.0 / norm_sqr.sqrt();
            for outer in 0..n_outer {
                let base = outer * block;
                for z in &mut self.amps[base..base + stride] {
                    *z *= inv;
                }
            }
        }
        Ok(outcome)
    }

    /// Destructive heterodyne measurement on `mode`, returning `(Re α, Im α)`.
    /// Samples `α` via exact Husimi Q-function radial/2D rejection sampling,
    /// conditions on `⟨α|`, and resets `mode` to vacuum.
    pub fn measure_heterodyne<R: Rng + ?Sized>(
        &mut self,
        mode: usize,
        rng: &mut R,
    ) -> Result<(f64, f64), Error> {
        self.check_mode(mode)?;
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;

        // Reduced density matrix ρ_m of `mode`.
        let mut rho_m = Vec::new();
        reduced_mode_rho_into(&self.amps, d, stride, &mut rho_m);

        // Proposal distribution: 2D Gaussian centred at ⟨α⟩ with variance
        // σ² = max(1, 0.5 * (⟨n⟩ + 1)) -> covers the support of Q(α) tightly.
        // For exact sampling over the bounded support of cutoff `d`, compute
        // Q(α) on a polar / Cartesian grid around ⟨α⟩ with radius √d + 4.
        let mean_n: f64 = (0..d).map(|n| (n as f64) * rho_m[n * d + n].re).sum();
        let mean_a: C64 = (1..d)
            .map(|n| rho_m[n * d + (n - 1)] * (n as f64).sqrt())
            .sum();
        let rad = (mean_n + (d as f64)).sqrt() + 4.0;
        let n_side = 80usize;
        let step = 2.0 * rad / (n_side as f64);

        let mut coh = vec![C64::new(0.0, 0.0); d];
        let mut cdf = Vec::with_capacity(n_side * n_side);
        let mut cum = 0.0;
        for ix in 0..n_side {
            let re = mean_a.re - rad + (ix as f64 + 0.5) * step;
            for iy in 0..n_side {
                let im = mean_a.im - rad + (iy as f64 + 0.5) * step;
                let alpha = C64::new(re, im);
                coherent_vec(alpha, &mut coh);
                // ⟨α|ρ_m|α⟩ = Σ_{n1, n2} coh[n1]* rho_m[n1, n2] coh[n2]
                let mut val = 0.0;
                for n1 in 0..d {
                    let c1 = coh[n1].conj();
                    val += (c1 * coh[n1]).re * rho_m[n1 * d + n1].re;
                    for n2 in (n1 + 1)..d {
                        val += 2.0 * (c1 * rho_m[n1 * d + n2] * coh[n2]).re;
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
        let alpha = C64::new(re, im);

        // Project onto ⟨α| and reset `mode` to vacuum.
        coherent_vec(alpha, &mut coh);
        let mut norm_sqr = 0.0;
        for outer in 0..n_outer {
            let base = outer * block;
            for inner in 0..stride {
                let mut acc = C64::new(0.0, 0.0);
                for (n, &cn) in coh.iter().enumerate() {
                    acc += cn.conj() * self.amps[base + n * stride + inner];
                }
                self.amps[base + inner] = acc;
                norm_sqr += acc.norm_sqr();
            }
            for n in 1..d {
                let off = base + n * stride;
                self.amps[off..off + stride].fill(C64::new(0.0, 0.0));
            }
        }
        if norm_sqr > 0.0 {
            let inv = 1.0 / norm_sqr.sqrt();
            for outer in 0..n_outer {
                let base = outer * block;
                for z in &mut self.amps[base..base + stride] {
                    *z *= inv;
                }
            }
        }
        Ok((re, im))
    }

    // -----------------------------------------------------------------------
    // Monte Carlo quantum trajectories for opt-in CV noise
    // -----------------------------------------------------------------------

    /// Apply one stochastic Kraus / unraveling jump of `channel` on `mode`
    /// (for Monte Carlo quantum trajectories on pure statevectors).
    pub fn apply_channel<R: Rng + ?Sized>(
        &mut self,
        channel: &CvChannel,
        mode: usize,
        rng: &mut R,
    ) -> Result<(), Error> {
        self.check_mode(mode)?;
        channel.validate()?;
        match *channel {
            CvChannel::Loss { eta } => self.apply_loss_trajectory(mode, eta, rng),
            CvChannel::ThermalLoss { eta, mean_photons } => {
                // Exact decomposition: ThermalLoss(η, n̄) = Amp(g) ∘ Loss(η / g)
                // with g = 1 + (1 - η) n̄.
                let g = 1.0 + (1.0 - eta) * mean_photons;
                self.apply_loss_trajectory(mode, eta / g, rng);
                if g > 1.0 + 1e-15 {
                    self.apply_amp_trajectory(mode, g, rng);
                }
            }
            CvChannel::Dephasing { sigma } => {
                if sigma > 0.0 {
                    let z: f64 = StandardNormal.sample(rng);
                    self.rotation(sigma * z, mode)?;
                }
            }
            CvChannel::AdditiveNoise { variance } => {
                if variance > 0.0 {
                    // Add N(0, variance) to both x and p => Δα = ½(dx + i dp).
                    let sd = variance.sqrt();
                    let zx: f64 = StandardNormal.sample(rng);
                    let zp: f64 = StandardNormal.sample(rng);
                    let alpha = C64::new(0.5 * sd * zx, 0.5 * sd * zp);
                    self.displace(alpha.norm(), alpha.arg(), mode)?;
                }
            }
        }
        Ok(())
    }

    fn apply_loss_trajectory<R: Rng + ?Sized>(&mut self, mode: usize, eta: f64, rng: &mut R) {
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let ops = loss_kraus_diags(d, eta);
        let mut mode_probs = vec![0.0f64; d];
        mode_photon_probs_par(&self.amps, d, stride, &mut mode_probs);
        let mut probs = vec![0.0f64; d];
        for (l, diag) in ops.iter().enumerate() {
            let mut p = 0.0;
            for (n, &w) in diag.iter().enumerate() {
                p += w * w * mode_probs[n + l];
            }
            probs[l] = p;
        }
        let chosen = sample_index(&probs, rng);
        let inv = if probs[chosen] > 0.0 {
            1.0 / probs[chosen].sqrt()
        } else {
            0.0
        };
        let diag = &ops[chosen];
        let zero = C64::new(0.0, 0.0);
        let apply_chunk = |chunk: &mut [C64]| {
            for (n, &w) in diag.iter().enumerate() {
                let sw = w * inv;
                let dst_off = n * stride;
                if sw == 0.0 {
                    chunk[dst_off..dst_off + stride].fill(zero);
                } else if chosen == 0 {
                    for z in &mut chunk[dst_off..dst_off + stride] {
                        *z *= sw;
                    }
                } else {
                    let src_off = (n + chosen) * stride;
                    for i in 0..stride {
                        chunk[dst_off + i] = chunk[src_off + i] * sw;
                    }
                }
            }
            if chosen > 0 {
                chunk[(d - chosen) * stride..block].fill(zero);
            }
        };
        if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / block >= 2 {
            self.amps.par_chunks_exact_mut(block).for_each(apply_chunk);
        } else {
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_chunk(chunk);
            }
        }
    }

    fn apply_amp_trajectory<R: Rng + ?Sized>(&mut self, mode: usize, g: f64, rng: &mut R) {
        let d = self.cutoff;
        let stride = self.stride(mode);
        let block = stride * d;
        let ops = amp_kraus_diags(d, g);
        let mut mode_probs = vec![0.0f64; d];
        mode_photon_probs_par(&self.amps, d, stride, &mut mode_probs);
        let mut probs = vec![0.0f64; d];
        for (l, diag) in ops.iter().enumerate() {
            let mut p = 0.0;
            for (n, &w) in diag.iter().enumerate() {
                p += w * w * mode_probs[n];
            }
            probs[l] = p;
        }
        let chosen = sample_index(&probs, rng);
        let inv = if probs[chosen] > 0.0 {
            1.0 / probs[chosen].sqrt()
        } else {
            0.0
        };
        let diag = &ops[chosen];
        let zero = C64::new(0.0, 0.0);
        let apply_chunk = |chunk: &mut [C64]| {
            for (n, &w) in diag.iter().enumerate().rev() {
                let sw = w * inv;
                let dst_off = (n + chosen) * stride;
                if sw == 0.0 {
                    chunk[dst_off..dst_off + stride].fill(zero);
                } else if chosen == 0 {
                    for z in &mut chunk[dst_off..dst_off + stride] {
                        *z *= sw;
                    }
                } else {
                    let src_off = n * stride;
                    for i in 0..stride {
                        chunk[dst_off + i] = chunk[src_off + i] * sw;
                    }
                }
            }
            if chosen > 0 {
                chunk[..chosen * stride].fill(zero);
            }
        };
        if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / block >= 2 {
            self.amps.par_chunks_exact_mut(block).for_each(apply_chunk);
        } else {
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_chunk(chunk);
            }
        }
    }

    fn sample_terminal_pnr<R: Rng + ?Sized>(
        &self,
        spec: &[(usize, bool)],
        shots: usize,
        rng: &mut R,
    ) -> Vec<Vec<f64>> {
        let d = self.cutoff;
        let dim = self.amps.len();
        let mut cdf = Vec::with_capacity(dim);
        let mut acc = 0.0;
        for z in &self.amps {
            acc += z.norm_sqr();
            cdf.push(acc);
        }
        let total = acc;
        let strides: Vec<usize> = spec.iter().map(|&(m, _)| self.stride(m)).collect();
        let draw_one = |r: f64| -> Vec<f64> {
            let idx = cdf.partition_point(|&c| c <= r * total).min(dim - 1);
            spec.iter()
                .zip(&strides)
                .map(|(&(_, is_thresh), &s)| {
                    let occ = (idx / s) % d;
                    if is_thresh {
                        if occ > 0 { 1.0 } else { 0.0 }
                    } else {
                        occ as f64
                    }
                })
                .collect()
        };
        if shots >= SAMPLE_PAR_MIN_SHOTS {
            let us: Vec<f64> = (0..shots).map(|_| rng.random::<f64>()).collect();
            us.into_par_iter().map(draw_one).collect()
        } else {
            (0..shots).map(|_| draw_one(rng.random::<f64>())).collect()
        }
    }
}

// ---------------------------------------------------------------------------
// FockDensityMatrix: exact mixed-state cutoff Fock density matrix
// ---------------------------------------------------------------------------

/// Mixed-state cutoff Fock density matrix (`dim × dim`, row-major, where
/// `dim = cutoff^n_modes`).
///
/// Supports thermal inputs, all Gaussian and non-Gaussian gates, and exact
/// CPTP noise channels (`Loss`, `ThermalLoss`, `Dephasing`, `AdditiveNoise`).
#[derive(Clone, Debug)]
pub struct FockDensityMatrix {
    n_modes: usize,
    cutoff: usize,
    dim: usize,
    rho: Vec<C64>,
}

impl FockDensityMatrix {
    /// Vacuum density matrix `|0…0⟩⟨0…0|` on `n_modes` modes with Fock cutoff
    /// `cutoff`.
    pub fn vacuum(n_modes: usize, cutoff: usize) -> Result<Self, Error> {
        let dim = FockState::checked_dim(n_modes, cutoff)?;
        let entries = dim.checked_mul(dim).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "FockDensityMatrix dimension {dim}×{dim} overflows usize"
            ))
        })?;
        let mut rho = vec![C64::new(0.0, 0.0); entries];
        rho[0] = C64::new(1.0, 0.0);
        Ok(FockDensityMatrix {
            n_modes,
            cutoff,
            dim,
            rho,
        })
    }

    /// Construct `|ψ⟩⟨ψ|` from a pure [`FockState`].
    pub fn from_state(state: &FockState) -> Self {
        let dim = state.amps.len();
        let mut rho = vec![C64::new(0.0, 0.0); dim * dim];
        for r in 0..dim {
            let ar = state.amps[r];
            for c in 0..dim {
                rho[r * dim + c] = ar * state.amps[c].conj();
            }
        }
        FockDensityMatrix {
            n_modes: state.n_modes,
            cutoff: state.cutoff,
            dim,
            rho,
        }
    }

    /// Run a bound, measurement-free circuit (including thermal inputs) on a
    /// cutoff Fock density matrix.
    pub fn from_circuit(circuit: &ModeCircuit, cutoff: usize) -> Result<Self, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if circuit.has_measurements() {
            return Err(Error::InvalidArgument(
                "FockDensityMatrix::from_circuit requires a measurement-free circuit".into(),
            ));
        }
        let n_modes = circuit.n_modes();
        let dim = FockState::checked_dim(n_modes, cutoff)?;
        let entries = dim.checked_mul(dim).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "FockDensityMatrix dimension {dim}×{dim} overflows usize"
            ))
        })?;

        // Build tensor product of 1-mode input density matrices.
        let mode_rhos: Vec<Vec<C64>> = circuit
            .inputs()
            .iter()
            .map(|s| single_mode_rho(s, cutoff))
            .collect();

        let mut rho = vec![C64::new(0.0, 0.0); entries];
        let mut strides = vec![1usize; n_modes];
        for m in 1..n_modes {
            strides[m] = strides[m - 1] * cutoff;
        }
        for r in 0..dim {
            for c in 0..dim {
                let mut prod = C64::new(1.0, 0.0);
                for m in 0..n_modes {
                    let rm = (r / strides[m]) % cutoff;
                    let cm = (c / strides[m]) % cutoff;
                    prod *= mode_rhos[m][rm * cutoff + cm];
                    if prod.re == 0.0 && prod.im == 0.0 {
                        break;
                    }
                }
                rho[r * dim + c] = prod;
            }
        }

        let mut dm = FockDensityMatrix {
            n_modes,
            cutoff,
            dim,
            rho,
        };
        for op in circuit.ops() {
            dm.apply_op(op)?;
        }
        Ok(dm)
    }

    /// Apply every operation in a bound, measurement-free `circuit` to this
    /// density matrix in place (ignoring the circuit's initial `set_input`
    /// states).
    pub fn apply_circuit(&mut self, circuit: &ModeCircuit) -> Result<(), Error> {
        if circuit.n_modes() != self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} modes, expected {}",
                circuit.n_modes(),
                self.n_modes
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if circuit.has_measurements() {
            return Err(Error::InvalidArgument(
                "FockDensityMatrix requires a measurement-free circuit".into(),
            ));
        }
        for op in circuit.ops() {
            self.apply_op(op)?;
        }
        Ok(())
    }

    fn apply_op(&mut self, op: &ModeOp) -> Result<(), Error> {
        match op {
            ModeOp::Gate { .. } | ModeOp::TwoModeGate { .. } | ModeOp::Passive { .. } => {
                let compiled = CompiledDensityOp::compile(op, self.n_modes, self.cutoff)?;
                if matches!(compiled, CompiledDensityOp::Identity) {
                    return Ok(());
                }
                let dim = self.dim;
                let d = self.cutoff;
                let zero = C64::new(0.0, 0.0);
                let scratch_len = compiled.scratch_len(dim, d);
                let mut tmp = vec![zero; dim * dim];
                let use_par = dim * dim >= PAR_MIN_LEN && dim >= 4;

                // Step 1: apply U to each column c of ρ -> store transposed as row c of tmp.
                if use_par {
                    let rho = &self.rho;
                    tmp.par_chunks_exact_mut(dim).enumerate().for_each_init(
                        || (vec![zero; scratch_len], Vec::with_capacity(d), None),
                        |(scratch, nz, qs), (c, tmp_row)| {
                            for r in 0..dim {
                                tmp_row[r] = rho[r * dim + c];
                            }
                            compiled.apply(tmp_row, d, scratch, nz, qs);
                        },
                    );
                } else {
                    let mut scratch = vec![zero; scratch_len];
                    let mut nz = Vec::with_capacity(d);
                    let mut qs = None;
                    for (c, tmp_row) in tmp.chunks_exact_mut(dim).enumerate() {
                        for r in 0..dim {
                            tmp_row[r] = self.rho[r * dim + c];
                        }
                        compiled.apply(tmp_row, d, &mut scratch, &mut nz, &mut qs);
                    }
                }

                // Step 2: apply U to each column r of (U ρ)† -> gives column r of (U ρ U†)†.
                if use_par {
                    let tmp_ref = &tmp;
                    self.rho
                        .par_chunks_exact_mut(dim)
                        .enumerate()
                        .for_each_init(
                            || (vec![zero; scratch_len], Vec::with_capacity(d), None),
                            |(scratch, nz, qs), (r, rho_row)| {
                                for c in 0..dim {
                                    rho_row[c] = tmp_ref[c * dim + r].conj();
                                }
                                compiled.apply(rho_row, d, scratch, nz, qs);
                                for z in rho_row.iter_mut() {
                                    *z = z.conj();
                                }
                            },
                        );
                } else {
                    let mut scratch = vec![zero; scratch_len];
                    let mut nz = Vec::with_capacity(d);
                    let mut qs = None;
                    for (r, rho_row) in self.rho.chunks_exact_mut(dim).enumerate() {
                        for c in 0..dim {
                            rho_row[c] = tmp[c * dim + r].conj();
                        }
                        compiled.apply(rho_row, d, &mut scratch, &mut nz, &mut qs);
                        for z in rho_row.iter_mut() {
                            *z = z.conj();
                        }
                    }
                }
                Ok(())
            }
            ModeOp::Channel { channel, mode } => self.apply_channel(channel, *mode),
            ModeOp::Measure { .. } => Err(Error::InvalidArgument(
                "measurements are not supported in FockDensityMatrix::from_circuit".into(),
            )),
        }
    }

    /// Apply an exact CPTP CV noise channel on `mode`.
    pub fn apply_channel(&mut self, channel: &CvChannel, mode: usize) -> Result<(), Error> {
        if mode >= self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "mode {mode} out of range for {} modes",
                self.n_modes
            )));
        }
        channel.validate()?;
        match *channel {
            CvChannel::Loss { eta } => self.apply_loss_exact(mode, eta),
            CvChannel::ThermalLoss { eta, mean_photons } => {
                let g = 1.0 + (1.0 - eta) * mean_photons;
                self.apply_loss_exact(mode, eta / g);
                if g > 1.0 + 1e-15 {
                    self.apply_amp_exact(mode, g);
                }
            }
            CvChannel::Dephasing { sigma } => {
                if sigma == 0.0 || self.cutoff <= 1 {
                    return Ok(());
                }
                let d = self.cutoff;
                let stride = d.pow(mode as u32);
                let block = stride * d;
                let dim = self.dim;
                let n_outer = dim / block;
                let factor = -0.5 * sigma * sigma;
                // Precompute d × d dephasing damping table once.
                let mut damp = vec![1.0f64; d * d];
                for nr in 0..d {
                    for nc in 0..d {
                        if nr != nc {
                            let diff = (nr as f64) - (nc as f64);
                            damp[nr * d + nc] = (factor * diff * diff).exp();
                        }
                    }
                }
                let apply_row = |r: usize, row: &mut [C64]| {
                    let nr = (r % block) / stride;
                    let d_row = &damp[nr * d..(nr + 1) * d];
                    for oc in 0..n_outer {
                        let c_base = oc * block;
                        for (nc, &f) in d_row.iter().enumerate() {
                            if nc != nr {
                                let off = c_base + nc * stride;
                                for z in &mut row[off..off + stride] {
                                    *z *= f;
                                }
                            }
                        }
                    }
                };
                if dim * dim >= PAR_MIN_LEN && dim >= 4 {
                    self.rho
                        .par_chunks_exact_mut(dim)
                        .enumerate()
                        .for_each(|(r, row)| apply_row(r, row));
                } else {
                    for (r, row) in self.rho.chunks_exact_mut(dim).enumerate() {
                        apply_row(r, row);
                    }
                }
            }
            CvChannel::AdditiveNoise { variance } => {
                if variance > 0.0 {
                    let g = 1.0 + 0.5 * variance;
                    self.apply_loss_exact(mode, 1.0 / g);
                    self.apply_amp_exact(mode, g);
                }
            }
        }
        Ok(())
    }

    fn apply_loss_exact(&mut self, mode: usize, eta: f64) {
        let d = self.cutoff;
        let stride = d.pow(mode as u32);
        let block = stride * d;
        let dim = self.dim;
        let n_outer = dim / block;
        let ops = loss_kraus_diags(d, eta);
        let mut out = vec![C64::new(0.0, 0.0); dim * dim];
        let rho = &self.rho;
        let apply_row = |r: usize, out_row: &mut [C64]| {
            let nr = (r % block) / stride;
            for (l, diag) in ops.iter().enumerate().take(d - nr) {
                let wr = diag[nr];
                if wr == 0.0 {
                    continue;
                }
                let src_row = &rho[(r + l * stride) * dim..(r + l * stride + 1) * dim];
                for oc in 0..n_outer {
                    let c_base = oc * block;
                    for (nc, &wc) in diag.iter().enumerate() {
                        let w = wr * wc;
                        if w == 0.0 {
                            continue;
                        }
                        let dst_off = c_base + nc * stride;
                        let src_off = dst_off + l * stride;
                        let src_s = &src_row[src_off..src_off + stride];
                        let dst_s = &mut out_row[dst_off..dst_off + stride];
                        for (y, &x) in dst_s.iter_mut().zip(src_s) {
                            *y += x * w;
                        }
                    }
                }
            }
        };
        if dim * dim >= PAR_MIN_LEN && dim >= 4 {
            out.par_chunks_exact_mut(dim)
                .enumerate()
                .for_each(|(r, out_row)| apply_row(r, out_row));
        } else {
            for (r, out_row) in out.chunks_exact_mut(dim).enumerate() {
                apply_row(r, out_row);
            }
        }
        self.rho = out;
    }

    fn apply_amp_exact(&mut self, mode: usize, g: f64) {
        let d = self.cutoff;
        let stride = d.pow(mode as u32);
        let block = stride * d;
        let dim = self.dim;
        let n_outer = dim / block;
        let ops = amp_kraus_diags(d, g);
        let mut out = vec![C64::new(0.0, 0.0); dim * dim];
        let rho = &self.rho;
        let apply_row = |r: usize, out_row: &mut [C64]| {
            let nr = (r % block) / stride;
            for (l, diag) in ops.iter().enumerate().take(nr + 1) {
                let wr = diag[nr - l];
                if wr == 0.0 {
                    continue;
                }
                let src_row = &rho[(r - l * stride) * dim..(r - l * stride + 1) * dim];
                for oc in 0..n_outer {
                    let c_base = oc * block;
                    for (src_nc, &wc) in diag.iter().enumerate() {
                        let w = wr * wc;
                        if w == 0.0 {
                            continue;
                        }
                        let src_off = c_base + src_nc * stride;
                        let dst_off = src_off + l * stride;
                        let src_s = &src_row[src_off..src_off + stride];
                        let dst_s = &mut out_row[dst_off..dst_off + stride];
                        for (y, &x) in dst_s.iter_mut().zip(src_s) {
                            *y += x * w;
                        }
                    }
                }
            }
        };
        if dim * dim >= PAR_MIN_LEN && dim >= 4 {
            out.par_chunks_exact_mut(dim)
                .enumerate()
                .for_each(|(r, out_row)| apply_row(r, out_row));
        } else {
            for (r, out_row) in out.chunks_exact_mut(dim).enumerate() {
                apply_row(r, out_row);
            }
        }
        self.rho = out;
    }

    /// Number of modes.
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Fock cutoff per mode.
    pub fn cutoff(&self) -> usize {
        self.cutoff
    }

    /// Hilbert space dimension `cutoff^n_modes`.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Density matrix entries (`dim × dim`, row-major).
    pub fn matrix(&self) -> &[C64] {
        &self.rho
    }

    /// Trace `Tr(ρ)`.
    pub fn trace(&self) -> f64 {
        (0..self.dim).map(|i| self.rho[i * self.dim + i].re).sum()
    }

    /// Probability leaked outside the Fock cutoff: `(1 − Tr(ρ)).max(0)`.
    pub fn truncation_error(&self) -> f64 {
        (1.0 - self.trace()).max(0.0)
    }

    /// Purity `Tr(ρ²)`.
    pub fn purity(&self) -> f64 {
        // Since ρ is Hermitian, Tr(ρ²) = Σ_{r, c} |ρ_{r, c}|².
        self.rho.iter().map(|z| z.norm_sqr()).sum()
    }

    /// Diagonal Fock-basis probabilities `ρ_{ii}`.
    pub fn probabilities(&self) -> Vec<f64> {
        (0..self.dim)
            .map(|i| self.rho[i * self.dim + i].re.max(0.0))
            .collect()
    }

    /// Probability `⟨pattern|ρ|pattern⟩`.
    pub fn probability(&self, pattern: &[usize]) -> Result<f64, Error> {
        if pattern.len() != self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "pattern has {} modes, expected {}",
                pattern.len(),
                self.n_modes
            )));
        }
        let mut idx = 0usize;
        let mut stride = 1usize;
        for &n in pattern {
            if n >= self.cutoff {
                return Err(Error::InvalidArgument(format!(
                    "photon number {n} exceeds cutoff {}",
                    self.cutoff
                )));
            }
            idx += n * stride;
            stride *= self.cutoff;
        }
        Ok(self.rho[idx * self.dim + idx].re.max(0.0))
    }

    /// Mean photon number `Tr(n̂ ρ)` on `mode`.
    pub fn mean_photons(&self, mode: usize) -> Result<f64, Error> {
        if mode >= self.n_modes {
            return Err(Error::InvalidArgument("mode out of range".into()));
        }
        let d = self.cutoff;
        let stride = d.pow(mode as u32);
        let mut total = 0.0;
        for i in 0..self.dim {
            let n = (i / stride) % d;
            if n > 0 {
                total += (n as f64) * self.rho[i * self.dim + i].re;
            }
        }
        Ok(total)
    }

    fn mean_a(&self, mode: usize) -> Result<C64, Error> {
        if mode >= self.n_modes {
            return Err(Error::InvalidArgument("mode out of range".into()));
        }
        let d = self.cutoff;
        let stride = d.pow(mode as u32);
        let mut total = C64::new(0.0, 0.0);
        for i in 0..self.dim {
            let n = (i / stride) % d;
            if n > 0 {
                // Tr(a ρ) = Σ ⟨n-1|a|n⟩ ⟨n|ρ|n-1⟩ = Σ √n ρ[i, i - stride]
                total += self.rho[i * self.dim + (i - stride)] * (n as f64).sqrt();
            }
        }
        Ok(total)
    }

    /// `⟨x̂⟩` on `mode`.
    pub fn mean_x(&self, mode: usize) -> Result<f64, Error> {
        Ok(2.0 * self.mean_a(mode)?.re)
    }

    /// `⟨p̂⟩` on `mode`.
    pub fn mean_p(&self, mode: usize) -> Result<f64, Error> {
        Ok(2.0 * self.mean_a(mode)?.im)
    }
}

// ---------------------------------------------------------------------------
// Crate-internal buffer-reusing Fock kernels (used by WindowSampler)
// ---------------------------------------------------------------------------

/// Packed block storage for a block-diagonal 2-mode Fock gate.
/// Uses purely real entries when all block elements have zero imaginary part
/// (e.g. `BS(θ, 0)` or `S₂(r, 0)`), cutting FLOPs and memory in half.
pub(crate) enum PackedBlockData {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

/// Contiguous packed active subblocks for a photon-number-conserving 2-mode
/// gate (`BS(θ, φ)` or Givens rotation) on cutoff `d`.
pub(crate) struct PackedSumBlocks {
    /// Active `count × count` subblocks for `s = 1..=2(d - 1)` in row-major order.
    pub(crate) data: PackedBlockData,
    /// `offsets[s - 1]` is the starting index in `data` for sector `s`.
    pub(crate) offsets: Vec<usize>,
}

impl PackedSumBlocks {
    /// Pack `(s + 1) × (s + 1)` blocks from `beam_splitter_blocks` /
    /// `build_two_mode_blocks` down to only the active `lo..=hi` Fock range.
    pub(crate) fn from_blocks(blocks: &[Vec<C64>], d: usize) -> Self {
        let mut packed = PackedSumBlocks {
            data: PackedBlockData::Complex(Vec::new()),
            offsets: Vec::new(),
        };
        packed.repack_from(blocks, d, true);
        packed
    }

    /// Repack `blocks` into `self`, reusing allocated storage when possible.
    /// When `allow_real` is `false`, keeps `Complex` storage without reallocating
    /// (used for reusable per-worker dynamic gate buffers).
    pub(crate) fn repack_from(&mut self, blocks: &[Vec<C64>], d: usize, allow_real: bool) {
        let max_s = 2 * d.saturating_sub(1);
        let mut total = 0usize;
        if self.offsets.len() != max_s {
            self.offsets.clear();
            self.offsets.reserve(max_s);
            for s in 1..=max_s {
                self.offsets.push(total);
                let lo = s.saturating_sub(d - 1);
                let hi = s.min(d - 1);
                let count = hi - lo + 1;
                total += count * count;
            }
        } else if let Some(&last_off) = self.offsets.last() {
            total = last_off + 1; // last sector s = 2(d-1) has count = 1
        }

        let mut buf = match std::mem::replace(&mut self.data, PackedBlockData::Complex(Vec::new()))
        {
            PackedBlockData::Complex(mut v) => {
                v.clear();
                v.reserve(total);
                v
            }
            PackedBlockData::Real(_) => Vec::with_capacity(total),
        };
        let mut all_real = allow_real;
        for (s, blk) in blocks.iter().enumerate().take(max_s + 1).skip(1) {
            let s1 = s + 1;
            let lo = s.saturating_sub(d - 1);
            let hi = s.min(d - 1);
            for out_na in lo..=hi {
                let row = out_na * s1;
                for &z in &blk[row + lo..=row + hi] {
                    if all_real && z.im != 0.0 {
                        all_real = false;
                    }
                    buf.push(z);
                }
            }
        }
        self.data = if all_real {
            PackedBlockData::Real(buf.into_iter().map(|z| z.re).collect())
        } else {
            PackedBlockData::Complex(buf)
        };
    }
}

/// Contiguous packed blocks for a photon-difference-conserving 2-mode gate
/// (`S₂(r e^{iφ})`) on cutoff `d`.
pub(crate) struct PackedDiffBlocks {
    /// Concatenated `len × len` blocks for `diff = -(d - 1)..=(d - 1)`.
    pub(crate) data: PackedBlockData,
    /// `offsets[idx]` is the starting index in `data` for block `idx`.
    pub(crate) offsets: Vec<usize>,
}

impl PackedDiffBlocks {
    /// Pack the `2d - 1` blocks returned by `two_mode_squeezing_blocks`.
    pub(crate) fn from_blocks(blocks: &[Vec<C64>]) -> Self {
        let mut packed = PackedDiffBlocks {
            data: PackedBlockData::Complex(Vec::new()),
            offsets: Vec::new(),
        };
        packed.repack_from(blocks, true);
        packed
    }

    /// Repack `blocks` into `self`, reusing allocated storage when possible.
    pub(crate) fn repack_from(&mut self, blocks: &[Vec<C64>], allow_real: bool) {
        let mut total = 0usize;
        if self.offsets.len() != blocks.len() {
            self.offsets.clear();
            self.offsets.reserve(blocks.len());
            for blk in blocks {
                self.offsets.push(total);
                total += blk.len();
            }
        } else if let (Some(&last_off), Some(last_blk)) = (self.offsets.last(), blocks.last()) {
            total = last_off + last_blk.len();
        }
        let mut buf = match std::mem::replace(&mut self.data, PackedBlockData::Complex(Vec::new()))
        {
            PackedBlockData::Complex(mut v) => {
                v.clear();
                v.reserve(total);
                v
            }
            PackedBlockData::Real(_) => Vec::with_capacity(total),
        };
        let mut all_real = allow_real;
        for blk in blocks {
            for &z in blk {
                if all_real && z.im != 0.0 {
                    all_real = false;
                }
                buf.push(z);
            }
        }
        self.data = if all_real {
            PackedBlockData::Real(buf.into_iter().map(|z| z.re).collect())
        } else {
            PackedBlockData::Complex(buf)
        };
    }
}

/// Maximum Fock cutoff for pre-contracting static `CX(s)` / `CZ(s)` into a
/// dense `(d²) × (d²)` matrix (at `d = 12`, `d⁴ = 20,736` entries ≈ 330 KB).
pub(crate) const QUAD_DENSE_MAX_CUTOFF: usize = 12;

/// Parameter-independent real quadrature eigenbasis matrices for `CX(s)` or `CZ(s)`,
/// shared across all gates of the same family in a compiled plan.
///
/// Since `vp[n, k] = i^n * vx[n, k]`, keeping `vx` real and folding the diagonal
/// `i^n` / `(-i)^n` phase factors into the `d × d` load/store turns all four
/// `faer` matmuls into real `f64` GEMMs (2× fewer FLOPs and 4× less basis memory).
pub(crate) struct QuadBases {
    pub(crate) big: usize,
    is_cx: bool,
    vx: Mat<f64>,
    vx_t: Mat<f64>,
}

impl QuadBases {
    pub(crate) fn new(qe: &QuadEigen, d: usize, is_cx: bool) -> Self {
        let big = qe.big;
        let vx = Mat::from_fn(d, big, |r, c| qe.vx[r * big + c]);
        let vx_t = vx.transpose().to_owned();
        QuadBases {
            big,
            is_cx,
            vx,
            vx_t,
        }
    }
}

/// Factored `W_a (Φ ⊙ (W_a† M W_b*)) W_b^T` representation for `CX(s)` / `CZ(s)`.
pub(crate) struct FactoredQuadProduct2 {
    bases: Arc<QuadBases>,
    phi_mat: Mat<C64>,
}

/// Precompiled quadrature-product operator for static `CX(s)` / `CZ(s)`.
pub(crate) enum PrecompiledQuadProduct2 {
    /// Pre-contracted `(d²) × (d²)` row-major matrix indexed by `na * d + nb`.
    Dense(Vec<C64>),
    /// Factored `W_a (Φ ⊙ (W_a† M W_b*)) W_b^T` representation for larger `d`.
    Factored(Box<FactoredQuadProduct2>),
}

impl PrecompiledQuadProduct2 {
    pub(crate) fn new(
        qe: &QuadEigen,
        bases: Option<Arc<QuadBases>>,
        d: usize,
        s: f64,
        is_cx: bool,
    ) -> Self {
        let big = qe.big;
        let sign = if is_cx { -0.5 * s } else { 0.5 * s };
        if d <= QUAD_DENSE_MAX_CUTOFF {
            let d2 = d * d;
            let mut u = vec![C64::new(0.0, 0.0); d2 * d2];
            let mut phi_row = vec![C64::new(0.0, 0.0); big];
            let mut tmp = vec![C64::new(0.0, 0.0); d * big];
            let mut bk = vec![C64::new(0.0, 0.0); d * d];
            for k in 0..big {
                let ek = qe.evals[k];
                for (p, &el) in phi_row.iter_mut().zip(&qe.evals) {
                    *p = C64::from_polar(1.0, sign * ek * el);
                }
                // tmp[nb, l] = W_b[nb, l] * exp(i * sign * ek * evals[l])
                for nb in 0..d {
                    let dst = &mut tmp[nb * big..(nb + 1) * big];
                    if is_cx {
                        let wb_row = &qe.vp[nb * big..(nb + 1) * big];
                        for l in 0..big {
                            dst[l] = wb_row[l] * phi_row[l];
                        }
                    } else {
                        let wb_row = &qe.vx[nb * big..(nb + 1) * big];
                        for l in 0..big {
                            dst[l] = phi_row[l] * wb_row[l];
                        }
                    }
                }
                // B_k[nb, mb] = sum_l tmp[nb, l] * W_b[mb, l]^*
                for nb in 0..d {
                    let t_row = &tmp[nb * big..(nb + 1) * big];
                    for mb in 0..d {
                        let mut acc = C64::new(0.0, 0.0);
                        if is_cx {
                            let wb_row = &qe.vp[mb * big..(mb + 1) * big];
                            for l in 0..big {
                                acc += t_row[l] * wb_row[l].conj();
                            }
                        } else {
                            let wb_row = &qe.vx[mb * big..(mb + 1) * big];
                            for l in 0..big {
                                acc += t_row[l] * wb_row[l];
                            }
                        }
                        bk[nb * d + mb] = acc;
                    }
                }
                // Accumulate U += (vx[:, k] vx[:, k]^T) ⊗ B_k
                for na in 0..d {
                    let vna = qe.vx[na * big + k];
                    if vna == 0.0 {
                        continue;
                    }
                    for ma in 0..d {
                        let a_wt = vna * qe.vx[ma * big + k];
                        if a_wt == 0.0 {
                            continue;
                        }
                        for nb in 0..d {
                            let u_row = (na * d + nb) * d2 + ma * d;
                            let b_row = nb * d;
                            for mb in 0..d {
                                u[u_row + mb] += bk[b_row + mb] * a_wt;
                            }
                        }
                    }
                }
            }
            return PrecompiledQuadProduct2::Dense(u);
        }

        let bases = bases.unwrap_or_else(|| Arc::new(QuadBases::new(qe, d, is_cx)));
        Self::new_factored(qe, bases, s, is_cx)
    }

    pub(crate) fn new_factored(qe: &QuadEigen, bases: Arc<QuadBases>, s: f64, is_cx: bool) -> Self {
        let big = qe.big;
        let sign = if is_cx { -0.5 * s } else { 0.5 * s };
        let phi_mat = Mat::from_fn(big, big, |k, l| {
            C64::from_polar(1.0, sign * qe.evals[k] * qe.evals[l])
        });
        PrecompiledQuadProduct2::Factored(Box::new(FactoredQuadProduct2 { bases, phi_mat }))
    }
}

/// Reusable real/complex scratch matrices for applying `CX(s)` / `CZ(s)`
/// without per-call heap allocation.
pub(crate) struct QuadScratch {
    m_re: Mat<f64>,
    m_im: Mat<f64>,
    t1_re: Mat<f64>,
    t1_im: Mat<f64>,
    t2_re: Mat<f64>,
    t2_im: Mat<f64>,
    t3_re: Mat<f64>,
    t3_im: Mat<f64>,
    out_re: Mat<f64>,
    out_im: Mat<f64>,
    phi_mat: Mat<C64>,
}

impl QuadScratch {
    pub(crate) fn new(d: usize, big: usize) -> Self {
        QuadScratch {
            m_re: Mat::zeros(d, d),
            m_im: Mat::zeros(d, d),
            t1_re: Mat::zeros(big, d),
            t1_im: Mat::zeros(big, d),
            t2_re: Mat::zeros(big, big),
            t2_im: Mat::zeros(big, big),
            t3_re: Mat::zeros(d, big),
            t3_im: Mat::zeros(d, big),
            out_re: Mat::zeros(d, d),
            out_im: Mat::zeros(d, d),
            phi_mat: Mat::zeros(big, big),
        }
    }
}

/// Reusable scratch buffers for homodyne measurement projection.
#[derive(Default)]
pub(crate) struct HomodyneScratch {
    rho_m: Vec<C64>,
    psi: Vec<f64>,
    cdf: Vec<f64>,
    rot_phases: Vec<C64>,
}

/// Reusable scratch buffers for heterodyne measurement projection.
#[derive(Default)]
pub(crate) struct HeterodyneScratch {
    rho_m: Vec<C64>,
    coh: Vec<C64>,
    cdf: Vec<f64>,
}

/// Apply a diagonal 1-mode gate (`phases.len() == d`) sequentially in-place.
pub(crate) fn apply_diagonal_1_slice(amps: &mut [C64], d: usize, stride: usize, phases: &[C64]) {
    let one = C64::new(1.0, 0.0);
    if stride == 1 {
        for chunk in amps.chunks_exact_mut(d) {
            for (z, &ph) in chunk.iter_mut().zip(phases) {
                if ph != one {
                    *z *= ph;
                }
            }
        }
        return;
    }
    let block = stride * d;
    for chunk in amps.chunks_exact_mut(block) {
        for (n, &ph) in phases.iter().enumerate() {
            if ph != one {
                for z in &mut chunk[n * stride..(n + 1) * stride] {
                    *z *= ph;
                }
            }
        }
    }
}

/// Apply a dense 1-mode gate (`u` row-major `d × d`) sequentially using
/// caller-owned `scratch` (`scratch.len() >= d * stride`).
pub(crate) fn apply_dense_1_slice(
    amps: &mut [C64],
    d: usize,
    stride: usize,
    u: &[C64],
    scratch: &mut [C64],
) {
    let zero = C64::new(0.0, 0.0);
    if stride == 1 {
        let tmp = &mut scratch[..d];
        for chunk in amps.chunks_exact_mut(d) {
            let mut first_nz = d;
            let mut last_nz = 0usize;
            for (c, &z) in chunk.iter().enumerate() {
                tmp[c] = z;
                if z.re != 0.0 || z.im != 0.0 {
                    if first_nz == d {
                        first_nz = c;
                    }
                    last_nz = c;
                }
            }
            if first_nz == d {
                continue;
            }
            let x_slice = &tmp[first_nz..=last_nz];
            for (r, out_slot) in chunk.iter_mut().enumerate() {
                let row = &u[r * d + first_nz..=r * d + last_nz];
                let mut acc = zero;
                for (&m, &v) in row.iter().zip(x_slice) {
                    acc += m * v;
                }
                *out_slot = acc;
            }
        }
    } else {
        let block = d * stride;
        let out = &mut scratch[..block];
        for chunk in amps.chunks_exact_mut(block) {
            if !chunk.iter().any(|z| z.re != 0.0 || z.im != 0.0) {
                continue;
            }
            out.fill(zero);
            for r in 0..d {
                let dst = &mut out[r * stride..(r + 1) * stride];
                let u_row = &u[r * d..(r + 1) * d];
                for (c, &uc) in u_row.iter().enumerate() {
                    if uc.re == 0.0 && uc.im == 0.0 {
                        continue;
                    }
                    let src = &chunk[c * stride..(c + 1) * stride];
                    for (y, &x) in dst.iter_mut().zip(src) {
                        *y += uc * x;
                    }
                }
            }
            chunk.copy_from_slice(out);
        }
    }
}

/// Apply a diagonal Cross-Kerr gate (`phases` row-major `d × d`) sequentially;
/// iterates tile bases directly and skips `na == 0` and `nb == 0` (phase 1).
pub(crate) fn apply_cross_kerr_slice(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    phases: &[C64],
) {
    if d <= 1 {
        return;
    }
    let one = C64::new(1.0, 0.0);
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;
    if s_lo == 1 {
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base0 = o_base + mid * mid_stride;
                for na in 1..d {
                    let a_off = base0 + na * sa;
                    let row = na * d;
                    for nb in 1..d {
                        let ph = phases[row + nb];
                        if ph != one {
                            amps[a_off + nb * sb] *= ph;
                        }
                    }
                }
            }
        }
        return;
    }
    for outer in 0..n_outer {
        let o_base = outer * outer_stride;
        for mid in 0..n_mid {
            let base0 = o_base + mid * mid_stride;
            for na in 1..d {
                let a_off = base0 + na * sa;
                let row = na * d;
                for nb in 1..d {
                    let ph = phases[row + nb];
                    if ph != one {
                        let off = a_off + nb * sb;
                        for z in &mut amps[off..off + s_lo] {
                            *z *= ph;
                        }
                    }
                }
            }
        }
    }
}

/// Scalar element of a packed 2-mode Fock block (`f64` or `C64`), allowing a
/// single monomorphized kernel for both real and complex blocks.
trait BlockElem: Copy {
    fn is_zero(self) -> bool;
    fn mac(self, v: C64, ar: &mut f64, ai: &mut f64);
}

impl BlockElem for f64 {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline(always)]
    fn mac(self, v: C64, ar: &mut f64, ai: &mut f64) {
        *ar += self * v.re;
        *ai += self * v.im;
    }
}

impl BlockElem for C64 {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    #[inline(always)]
    fn mac(self, v: C64, ar: &mut f64, ai: &mut f64) {
        *ar += self.re * v.re - self.im * v.im;
        *ai += self.re * v.im + self.im * v.re;
    }
}

/// 4-row unrolled matrix-vector multiply on `[first_nz..=last_nz]` with
/// pre-sliced rows so the inner loop has no per-element bounds checks.
/// Note: on the final write of a sector, `out_idx.wrapping_add_signed(step)`
/// may wrap below 0 when `step < 0`, which is safe because the wrapped value
/// is never dereferenced.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn matvec_4x<T: BlockElem>(
    blk: &[T],
    count: usize,
    buf_in: &[C64],
    first_nz: usize,
    last_nz: usize,
    amps: &mut [C64],
    start: usize,
    step: isize,
) {
    let x = &buf_in[first_nz..=last_nz];
    let n_nz = x.len();
    let mut out = 0usize;
    let mut out_idx = start;
    while out + 4 <= count {
        let r0 = &blk[out * count + first_nz..out * count + first_nz + n_nz];
        let r1 = &blk[(out + 1) * count + first_nz..(out + 1) * count + first_nz + n_nz];
        let r2 = &blk[(out + 2) * count + first_nz..(out + 2) * count + first_nz + n_nz];
        let r3 = &blk[(out + 3) * count + first_nz..(out + 3) * count + first_nz + n_nz];
        let (mut a0r, mut a0i) = (0.0f64, 0.0f64);
        let (mut a1r, mut a1i) = (0.0f64, 0.0f64);
        let (mut a2r, mut a2i) = (0.0f64, 0.0f64);
        let (mut a3r, mut a3i) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            r0[i].mac(v, &mut a0r, &mut a0i);
            r1[i].mac(v, &mut a1r, &mut a1i);
            r2[i].mac(v, &mut a2r, &mut a2i);
            r3[i].mac(v, &mut a3r, &mut a3i);
        }
        amps[out_idx] = C64::new(a0r, a0i);
        out_idx = out_idx.wrapping_add_signed(step);
        amps[out_idx] = C64::new(a1r, a1i);
        out_idx = out_idx.wrapping_add_signed(step);
        amps[out_idx] = C64::new(a2r, a2i);
        out_idx = out_idx.wrapping_add_signed(step);
        amps[out_idx] = C64::new(a3r, a3i);
        out_idx = out_idx.wrapping_add_signed(step);
        out += 4;
    }
    while out < count {
        let r0 = &blk[out * count + first_nz..out * count + first_nz + n_nz];
        let (mut a0r, mut a0i) = (0.0f64, 0.0f64);
        for (&m0, &v) in r0.iter().zip(x) {
            m0.mac(v, &mut a0r, &mut a0i);
        }
        amps[out_idx] = C64::new(a0r, a0i);
        out_idx = out_idx.wrapping_add_signed(step);
        out += 1;
    }
}

/// Register-blocked linear combination of `nz_indices.len()` contiguous slices
/// of length `s_lo` in `scratch`, writing once into `dst[..s_lo]`.
#[inline(always)]
fn axpy_tiled<T: BlockElem>(
    row: &[T],
    nz_indices: &[usize],
    scratch: &[C64],
    dst: &mut [C64],
    s_lo: usize,
) {
    let mut i0 = 0usize;
    while i0 + 4 <= s_lo {
        let mut ar = [0.0f64; 4];
        let mut ai = [0.0f64; 4];
        for (k, &inp) in nz_indices.iter().enumerate() {
            let m = row[inp];
            if m.is_zero() {
                continue;
            }
            let src = &scratch[k * s_lo + i0..k * s_lo + i0 + 4];
            for j in 0..4 {
                m.mac(src[j], &mut ar[j], &mut ai[j]);
            }
        }
        for j in 0..4 {
            dst[i0 + j] = C64::new(ar[j], ai[j]);
        }
        i0 += 4;
    }
    for (off, out_slot) in dst[i0..s_lo].iter_mut().enumerate() {
        let i = i0 + off;
        let (mut ar, mut ai) = (0.0f64, 0.0f64);
        for (k, &inp) in nz_indices.iter().enumerate() {
            let m = row[inp];
            if m.is_zero() {
                continue;
            }
            m.mac(scratch[k * s_lo + i], &mut ar, &mut ai);
        }
        *out_slot = C64::new(ar, ai);
    }
}

/// Apply one sector (`count × count` block `blk`) at `start` with element
/// stride `step`, either scalar (`s_lo == 1`) or contiguous slice (`s_lo > 1`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_sector_1<T: BlockElem>(
    amps: &mut [C64],
    start: usize,
    step: isize,
    count: usize,
    blk: &[T],
    buf_in: &mut [C64],
) {
    let mut first_nz = count;
    let mut last_nz = 0usize;
    let mut idx = start;
    for (i, slot) in buf_in.iter_mut().enumerate().take(count) {
        let v = amps[idx];
        *slot = v;
        if v.re != 0.0 || v.im != 0.0 {
            if first_nz == count {
                first_nz = i;
            }
            last_nz = i;
        }
        idx = idx.wrapping_add_signed(step);
    }
    if first_nz < count {
        matvec_4x(blk, count, buf_in, first_nz, last_nz, amps, start, step);
    }
}

/// Tile width over inner contiguous slice `s_lo` in 2-mode block-sparse gates,
/// keeping per-thread scratch L1-resident and loading each block once per tile.
const SECTOR_TILE: usize = 64;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn apply_sector_strided<T: BlockElem>(
    amps: &mut [C64],
    start: usize,
    step: isize,
    count: usize,
    s_lo: usize,
    blk: &[T],
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    for i_base in (0..s_lo).step_by(SECTOR_TILE) {
        let tile = (s_lo - i_base).min(SECTOR_TILE);
        nz_indices.clear();
        let mut idx = start;
        for i in 0..count {
            let slice = &amps[idx + i_base..idx + i_base + tile];
            if slice.iter().any(|z| z.re != 0.0 || z.im != 0.0) {
                let dst_off = nz_indices.len() * tile;
                scratch[dst_off..dst_off + tile].copy_from_slice(slice);
                nz_indices.push(i);
            }
            idx = idx.wrapping_add_signed(step);
        }
        if nz_indices.is_empty() {
            continue;
        }
        let mut out_idx = start;
        for out in 0..count {
            let row = &blk[out * count..(out + 1) * count];
            let dst = &mut amps[out_idx + i_base..out_idx + i_base + tile];
            axpy_tiled(row, nz_indices, scratch, dst, tile);
            out_idx = out_idx.wrapping_add_signed(step);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sum_sweep<T: BlockElem>(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    data: &[T],
    offsets: &[usize],
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;
    let max_s = 2 * (d - 1);
    let step = sa as isize - sb as isize;

    if s_lo == 1 {
        let buf_in = &mut scratch[..d];
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for s in 1..=max_s {
                    let lo = s.saturating_sub(d - 1);
                    let hi = s.min(d - 1);
                    let count = hi - lo + 1;
                    let start = base + lo * sa + (s - lo) * sb;
                    let blk = &data[offsets[s - 1]..];
                    apply_sector_1(amps, start, step, count, blk, buf_in);
                }
            }
        }
    } else {
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for s in 1..=max_s {
                    let lo = s.saturating_sub(d - 1);
                    let hi = s.min(d - 1);
                    let count = hi - lo + 1;
                    let start = base + lo * sa + (s - lo) * sb;
                    let blk = &data[offsets[s - 1]..];
                    apply_sector_strided(amps, start, step, count, s_lo, blk, scratch, nz_indices);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_diff_sweep<T: BlockElem>(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    data: &[T],
    offsets: &[usize],
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;
    let step = (sa + sb) as isize;
    let n_blocks = 2 * d - 1;

    if s_lo == 1 {
        let buf_in = &mut scratch[..d];
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for (blk_idx, &blk_off) in offsets.iter().enumerate().take(n_blocks) {
                    let diff = blk_idx as isize - (d as isize - 1);
                    let oa = diff.max(0) as usize;
                    let ob = (-diff).max(0) as usize;
                    let len = d - diff.unsigned_abs();
                    let start = base + oa * sa + ob * sb;
                    let blk = &data[blk_off..];
                    apply_sector_1(amps, start, step, len, blk, buf_in);
                }
            }
        }
    } else {
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for (blk_idx, &blk_off) in offsets.iter().enumerate().take(n_blocks) {
                    let diff = blk_idx as isize - (d as isize - 1);
                    let oa = diff.max(0) as usize;
                    let ob = (-diff).max(0) as usize;
                    let len = d - diff.unsigned_abs();
                    let start = base + oa * sa + ob * sb;
                    let blk = &data[blk_off..];
                    apply_sector_strided(amps, start, step, len, s_lo, blk, scratch, nz_indices);
                }
            }
        }
    }
}

/// Apply a precompiled photon-number-conserving 2-mode gate sequentially
/// without heap allocations.
pub(crate) fn apply_sum_conserving_2_packed(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    blocks: &PackedSumBlocks,
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    if d <= 1 {
        return;
    }
    match &blocks.data {
        PackedBlockData::Real(data) => {
            apply_sum_sweep(amps, d, sa, sb, data, &blocks.offsets, scratch, nz_indices);
        }
        PackedBlockData::Complex(data) => {
            apply_sum_sweep(amps, d, sa, sb, data, &blocks.offsets, scratch, nz_indices);
        }
    }
}

/// Apply a precompiled photon-difference-conserving 2-mode gate sequentially
/// without heap allocations.
pub(crate) fn apply_diff_conserving_2_packed(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    blocks: &PackedDiffBlocks,
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    if d == 0 {
        return;
    }
    match &blocks.data {
        PackedBlockData::Real(data) => {
            apply_diff_sweep(amps, d, sa, sb, data, &blocks.offsets, scratch, nz_indices);
        }
        PackedBlockData::Complex(data) => {
            apply_diff_sweep(amps, d, sa, sb, data, &blocks.offsets, scratch, nz_indices);
        }
    }
}

/// Apply a factored quadrature-product operator `W_a (Φ ⊙ (W_a† M W_b*)) W_b^T`
/// using precomputed real `vx` / `vx_t` bases and `phi_mat` (zero heap allocations,
/// real GEMMs for 2× fewer FLOPs).
#[allow(clippy::too_many_arguments)]
fn apply_quad_factored_with_phi(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    bases: &QuadBases,
    phi_mat: &Mat<C64>,
    qs: &mut QuadScratch,
) {
    let big = bases.big;
    let is_cx = bases.is_cx;
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;

    for outer in 0..n_outer {
        let o_base = outer * outer_stride;
        for mid in 0..n_mid {
            let base0 = o_base + mid * mid_stride;
            for inner in 0..s_lo {
                let base = base0 + inner;
                let mut any_nz = false;
                if is_cx {
                    // Fold (-i)^nb into M columns so W_b* = diag((-i)^n) * vx becomes real vx.
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        match nb & 3 {
                            0 => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = v.re;
                                    qs.m_im[(na, nb)] = v.im;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                            1 => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = v.im;
                                    qs.m_im[(na, nb)] = -v.re;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                            2 => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = -v.re;
                                    qs.m_im[(na, nb)] = -v.im;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                            _ => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = -v.im;
                                    qs.m_im[(na, nb)] = v.re;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                        }
                    }
                } else {
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        for na in 0..d {
                            let v = amps[b_off + na * sa];
                            qs.m_re[(na, nb)] = v.re;
                            qs.m_im[(na, nb)] = v.im;
                            any_nz |= v.re != 0.0 || v.im != 0.0;
                        }
                    }
                }
                if !any_nz {
                    continue;
                }
                // T1 = vx^T * M (real × complex -> 2 real GEMMs)
                faer_matmul(
                    qs.t1_re.as_mut(),
                    Accum::Replace,
                    bases.vx_t.as_ref(),
                    qs.m_re.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.t1_im.as_mut(),
                    Accum::Replace,
                    bases.vx_t.as_ref(),
                    qs.m_im.as_ref(),
                    1.0,
                    Par::Seq,
                );
                // T2 = T1 * vx (2 real GEMMs)
                faer_matmul(
                    qs.t2_re.as_mut(),
                    Accum::Replace,
                    qs.t1_re.as_ref(),
                    bases.vx.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.t2_im.as_mut(),
                    Accum::Replace,
                    qs.t1_im.as_ref(),
                    bases.vx.as_ref(),
                    1.0,
                    Par::Seq,
                );
                // T2 = Φ ⊙ T2 (column-major sweep for cache locality)
                for l in 0..big {
                    for k in 0..big {
                        let p = phi_mat[(k, l)];
                        let tr = qs.t2_re[(k, l)];
                        let ti = qs.t2_im[(k, l)];
                        qs.t2_re[(k, l)] = tr * p.re - ti * p.im;
                        qs.t2_im[(k, l)] = tr * p.im + ti * p.re;
                    }
                }
                // T3 = vx * T2 (2 real GEMMs)
                faer_matmul(
                    qs.t3_re.as_mut(),
                    Accum::Replace,
                    bases.vx.as_ref(),
                    qs.t2_re.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.t3_im.as_mut(),
                    Accum::Replace,
                    bases.vx.as_ref(),
                    qs.t2_im.as_ref(),
                    1.0,
                    Par::Seq,
                );
                // Out = T3 * vx^T (2 real GEMMs)
                faer_matmul(
                    qs.out_re.as_mut(),
                    Accum::Replace,
                    qs.t3_re.as_ref(),
                    bases.vx_t.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.out_im.as_mut(),
                    Accum::Replace,
                    qs.t3_im.as_ref(),
                    bases.vx_t.as_ref(),
                    1.0,
                    Par::Seq,
                );
                if is_cx {
                    // Fold i^nb back onto Out columns for W_b^T = vx^T * diag(i^n).
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        match nb & 3 {
                            0 => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(qs.out_re[(na, nb)], qs.out_im[(na, nb)]);
                                }
                            }
                            1 => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(-qs.out_im[(na, nb)], qs.out_re[(na, nb)]);
                                }
                            }
                            2 => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(-qs.out_re[(na, nb)], -qs.out_im[(na, nb)]);
                                }
                            }
                            _ => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(qs.out_im[(na, nb)], -qs.out_re[(na, nb)]);
                                }
                            }
                        }
                    }
                } else {
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        for na in 0..d {
                            amps[b_off + na * sa] =
                                C64::new(qs.out_re[(na, nb)], qs.out_im[(na, nb)]);
                        }
                    }
                }
            }
        }
    }
}

/// Apply a precompiled `CX(s)` or `CZ(s)` operator sequentially using reusable
/// scratch buffers (`scratch.len() >= d * d` for `Dense`, `qs` for `Factored`).
pub(crate) fn apply_quad_product_2_slice(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    op: &PrecompiledQuadProduct2,
    scratch: &mut [C64],
    qs: &mut Option<QuadScratch>,
) {
    match op {
        PrecompiledQuadProduct2::Dense(u) => {
            let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
            let mid_stride = s_lo * d;
            let outer_stride = s_hi * d;
            let n_mid = s_hi / mid_stride;
            let n_outer = amps.len() / outer_stride;
            let d2 = d * d;
            let buf_in = &mut scratch[..d2];
            let zero = C64::new(0.0, 0.0);
            for outer in 0..n_outer {
                let o_base = outer * outer_stride;
                for mid in 0..n_mid {
                    let base0 = o_base + mid * mid_stride;
                    for inner in 0..s_lo {
                        let base = base0 + inner;
                        let mut first_nz = d2;
                        let mut last_nz = 0usize;
                        for na in 0..d {
                            let a_off = base + na * sa;
                            let row = na * d;
                            for nb in 0..d {
                                let v = amps[a_off + nb * sb];
                                let idx = row + nb;
                                buf_in[idx] = v;
                                if v.re != 0.0 || v.im != 0.0 {
                                    if first_nz == d2 {
                                        first_nz = idx;
                                    }
                                    last_nz = idx;
                                }
                            }
                        }
                        if first_nz == d2 {
                            continue;
                        }
                        let x_slice = &buf_in[first_nz..=last_nz];
                        for na in 0..d {
                            let a_off = base + na * sa;
                            for nb in 0..d {
                                let u_off = (na * d + nb) * d2;
                                let u_row = &u[u_off + first_nz..=u_off + last_nz];
                                let mut acc = zero;
                                for (&m, &v) in u_row.iter().zip(x_slice) {
                                    acc += m * v;
                                }
                                amps[a_off + nb * sb] = acc;
                            }
                        }
                    }
                }
            }
        }
        PrecompiledQuadProduct2::Factored(f) => {
            let qs = qs.get_or_insert_with(|| QuadScratch::new(d, f.bases.big));
            apply_quad_factored_with_phi(amps, d, sa, sb, &f.bases, &f.phi_mat, qs);
        }
    }
}

/// Apply a dynamic (feed-forward) `CX(s)` or `CZ(s)` gate using precompiled
/// `qe` and `bases` and writing `Φ` into `qs.phi_mat` without allocating or
/// locking any mutex.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_quad_product_2_dynamic_slice(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    qe: &QuadEigen,
    bases: &QuadBases,
    s: f64,
    is_cx: bool,
    qs: &mut Option<QuadScratch>,
) {
    let big = bases.big;
    let qs = qs.get_or_insert_with(|| QuadScratch::new(d, big));
    let mut phi_mat = std::mem::replace(&mut qs.phi_mat, Mat::new());
    let sign = if is_cx { -0.5 * s } else { 0.5 * s };
    for k in 0..big {
        let ek = qe.evals[k];
        for l in 0..big {
            phi_mat[(k, l)] = C64::from_polar(1.0, sign * ek * qe.evals[l]);
        }
    }
    apply_quad_factored_with_phi(amps, d, sa, sb, bases, &phi_mat, qs);
    qs.phi_mat = phi_mat;
}

/// Sample an index from unnormalised non-negative weights `probs`, falling back
/// to the last positive entry on floating-point rounding.
#[inline]
fn sample_index<R: Rng + ?Sized>(probs: &[f64], rng: &mut R) -> usize {
    let total: f64 = probs.iter().sum();
    let u = rng.random::<f64>() * total;
    let mut cum = 0.0;
    let last_nonzero = probs.iter().rposition(|&p| p > 0.0).unwrap_or(0);
    for (k, &p) in probs.iter().enumerate() {
        cum += p;
        if u < cum {
            return k;
        }
    }
    last_nonzero
}

/// Compute per-level marginal photon-number probabilities `probs[0..d]` for the
/// mode at `stride`.
#[inline]
fn mode_photon_probs(src: &[C64], d: usize, stride: usize, probs: &mut [f64]) {
    let probs = &mut probs[..d];
    probs.fill(0.0);
    let block = stride * d;
    let n_outer = src.len() / block;
    if stride == 1 {
        for outer in 0..n_outer {
            let base = outer * d;
            for (n, p_slot) in probs.iter_mut().enumerate() {
                *p_slot += src[base + n].norm_sqr();
            }
        }
    } else {
        for outer in 0..n_outer {
            let base = outer * block;
            for (n, p_slot) in probs.iter_mut().enumerate() {
                let off = base + n * stride;
                *p_slot += src[off..off + stride]
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum::<f64>();
            }
        }
    }
}

/// Fused destructive photon-number measurement + drop of the measured mode
/// directly from `src` (`len`) into `dst` (`len / d`).
pub(crate) fn measure_photons_and_drop<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    probs: &mut [f64],
    rng: &mut R,
) -> usize {
    let block = stride * d;
    let n_outer = src.len() / block;
    mode_photon_probs(src, d, stride, probs);
    let outcome = sample_index(&probs[..d], rng);
    let inv_norm = if probs[outcome] > 0.0 {
        1.0 / probs[outcome].sqrt()
    } else {
        0.0
    };

    if stride == 1 {
        for (outer, y) in dst[..n_outer].iter_mut().enumerate() {
            *y = src[outer * d + outcome] * inv_norm;
        }
    } else {
        for outer in 0..n_outer {
            let src_off = outer * block + outcome * stride;
            let dst_off = outer * stride;
            let s_slice = &src[src_off..src_off + stride];
            let d_slice = &mut dst[dst_off..dst_off + stride];
            for (y, &x) in d_slice.iter_mut().zip(s_slice) {
                *y = x * inv_norm;
            }
        }
    }
    outcome
}

fn reduced_mode_rho_into(amps: &[C64], d: usize, stride: usize, rho_m: &mut Vec<C64>) {
    let zero = C64::new(0.0, 0.0);
    rho_m.resize(d * d, zero);
    rho_m.fill(zero);
    if stride == 1 {
        for v in amps.chunks_exact(d) {
            for n1 in 0..d {
                let c1 = v[n1];
                if c1.re == 0.0 && c1.im == 0.0 {
                    continue;
                }
                let row = n1 * d;
                for n2 in n1..d {
                    rho_m[row + n2] += c1 * v[n2].conj();
                }
            }
        }
    } else {
        let block = stride * d;
        let n_outer = amps.len() / block;
        for outer in 0..n_outer {
            let base = outer * block;
            for n1 in 0..d {
                let s1 = &amps[base + n1 * stride..base + (n1 + 1) * stride];
                for n2 in n1..d {
                    let s2 = &amps[base + n2 * stride..base + (n2 + 1) * stride];
                    let mut acc = zero;
                    for i in 0..stride {
                        acc += s1[i] * s2[i].conj();
                    }
                    rho_m[n1 * d + n2] += acc;
                }
            }
        }
    }
    for n1 in 0..d {
        for n2 in (n1 + 1)..d {
            rho_m[n2 * d + n1] = rho_m[n1 * d + n2].conj();
        }
    }
}

/// Precompute the Hermite-Gauss wavefunction grid (`n_grid × d`, row-major)
/// used by homodyne sampling on cutoff `d`.
pub(crate) fn precompute_homodyne_grid(d: usize, sqrt_t: &[f64], inv_sqrt: &[f64]) -> Vec<f64> {
    let q_max = (4.0 * (d as f64)).sqrt() + 5.0;
    let n_grid = (200 + 24 * d).min(2048);
    let dq = 2.0 * q_max / (n_grid as f64);
    let mut table = vec![0.0f64; n_grid * d];
    for g in 0..n_grid {
        let q = -q_max + (g as f64 + 0.5) * dq;
        hermite_fock_wavefunctions_with_tables(
            q,
            d,
            &mut table[g * d..(g + 1) * d],
            sqrt_t,
            inv_sqrt,
        );
    }
    table
}

/// Fused destructive homodyne measurement + drop of the measured mode from
/// `amps` (`len`) into `dst` (`len / d`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn measure_homodyne_and_drop<R: Rng + ?Sized>(
    amps: &mut [C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    rot_phases: Option<&[C64]>,
    dynamic_phi: Option<f64>,
    psi_grid: &[f64],
    sqrt_t: &[f64],
    inv_sqrt: &[f64],
    hs: &mut HomodyneScratch,
    rng: &mut R,
) -> f64 {
    if let Some(phases) = rot_phases {
        apply_diagonal_1_slice(amps, d, stride, phases);
    } else if let Some(phi) = dynamic_phi
        && phi != 0.0
    {
        hs.rot_phases.clear();
        for n in 0..d {
            hs.rot_phases.push(C64::from_polar(1.0, -phi * (n as f64)));
        }
        apply_diagonal_1_slice(amps, d, stride, &hs.rot_phases);
    }

    let block = stride * d;
    let n_outer = amps.len() / block;
    reduced_mode_rho_into(amps, d, stride, &mut hs.rho_m);

    let q_max = (4.0 * (d as f64)).sqrt() + 5.0;
    let n_grid = (200 + 24 * d).min(2048);
    let dq = 2.0 * q_max / (n_grid as f64);

    hs.psi.resize(d, 0.0);
    hs.cdf.clear();
    hs.cdf.reserve(n_grid);
    let mut cum = 0.0;
    for g in 0..n_grid {
        let psi = &psi_grid[g * d..(g + 1) * d];
        let mut pdf = 0.0;
        for n1 in 0..d {
            let p1 = psi[n1];
            let row = n1 * d;
            pdf += p1 * p1 * hs.rho_m[row + n1].re;
            for n2 in (n1 + 1)..d {
                pdf += 2.0 * p1 * psi[n2] * hs.rho_m[row + n2].re;
            }
        }
        cum += pdf.max(0.0) * dq;
        hs.cdf.push(cum);
    }
    let u = rng.random::<f64>() * cum;
    let idx = hs.cdf.partition_point(|&c| c < u).min(n_grid - 1);
    let frac = rng.random::<f64>();
    let outcome = -q_max + (idx as f64 + frac) * dq;

    hermite_fock_wavefunctions_with_tables(outcome, d, &mut hs.psi, sqrt_t, inv_sqrt);
    let out_len = n_outer * stride;
    let mut norm_sqr = 0.0;
    for outer in 0..n_outer {
        let base = outer * block;
        let dst_off = outer * stride;
        for inner in 0..stride {
            let mut acc = C64::new(0.0, 0.0);
            for (n, &w) in hs.psi.iter().enumerate() {
                acc += amps[base + n * stride + inner] * w;
            }
            dst[dst_off + inner] = acc;
            norm_sqr += acc.norm_sqr();
        }
    }
    if norm_sqr > 0.0 {
        let inv = 1.0 / norm_sqr.sqrt();
        for z in &mut dst[..out_len] {
            *z *= inv;
        }
    }
    outcome
}

/// Fused destructive heterodyne measurement + drop of the measured mode from
/// `src` (`len`) into `dst` (`len / d`).
pub(crate) fn measure_heterodyne_and_drop<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    inv_sqrt: &[f64],
    hs: &mut HeterodyneScratch,
    rng: &mut R,
) -> (f64, f64) {
    let block = stride * d;
    let n_outer = src.len() / block;
    reduced_mode_rho_into(src, d, stride, &mut hs.rho_m);

    let mean_n: f64 = (0..d).map(|n| (n as f64) * hs.rho_m[n * d + n].re).sum();
    let mean_a: C64 = (1..d)
        .map(|n| hs.rho_m[n * d + (n - 1)] * (n as f64).sqrt())
        .sum();
    let rad = (mean_n + (d as f64)).sqrt() + 4.0;
    let n_side = 80usize;
    let step = 2.0 * rad / (n_side as f64);

    hs.coh.resize(d, C64::new(0.0, 0.0));
    hs.cdf.clear();
    hs.cdf.reserve(n_side * n_side);
    let mut cum = 0.0;
    for ix in 0..n_side {
        let re = mean_a.re - rad + (ix as f64 + 0.5) * step;
        for iy in 0..n_side {
            let im = mean_a.im - rad + (iy as f64 + 0.5) * step;
            let alpha = C64::new(re, im);
            coherent_vec_with_inv_sqrt(alpha, &mut hs.coh, inv_sqrt);
            let mut val = 0.0;
            for n1 in 0..d {
                let c1 = hs.coh[n1].conj();
                val += (c1 * hs.coh[n1]).re * hs.rho_m[n1 * d + n1].re;
                for n2 in (n1 + 1)..d {
                    val += 2.0 * (c1 * hs.rho_m[n1 * d + n2] * hs.coh[n2]).re;
                }
            }
            cum += val.max(0.0);
            hs.cdf.push(cum);
        }
    }
    let u = rng.random::<f64>() * cum;
    let cell = hs.cdf.partition_point(|&c| c < u).min(n_side * n_side - 1);
    let ix = cell / n_side;
    let iy = cell % n_side;
    let re = mean_a.re - rad + (ix as f64 + rng.random::<f64>()) * step;
    let im = mean_a.im - rad + (iy as f64 + rng.random::<f64>()) * step;
    let alpha = C64::new(re, im);

    coherent_vec_with_inv_sqrt(alpha, &mut hs.coh, inv_sqrt);
    let out_len = n_outer * stride;
    let mut norm_sqr = 0.0;
    for outer in 0..n_outer {
        let base = outer * block;
        let dst_off = outer * stride;
        for inner in 0..stride {
            let mut acc = C64::new(0.0, 0.0);
            for (n, &cn) in hs.coh.iter().enumerate() {
                acc += cn.conj() * src[base + n * stride + inner];
            }
            dst[dst_off + inner] = acc;
            norm_sqr += acc.norm_sqr();
        }
    }
    if norm_sqr > 0.0 {
        let inv = 1.0 / norm_sqr.sqrt();
        for z in &mut dst[..out_len] {
            *z *= inv;
        }
    }
    (re, im)
}

/// Apply one Monte Carlo trajectory jump of a precomputed pure-loss channel
/// from `src` into `dst` (same length) in a single probability pass + one
/// fused scaled Kraus pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_loss_kraus_precompiled<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    kraus: &[Vec<f64>],
    probs: &mut [f64],
    mode_probs: &mut [f64],
    rng: &mut R,
) {
    mode_photon_probs(src, d, stride, mode_probs);
    let probs = &mut probs[..d];
    for (l, diag) in kraus.iter().enumerate() {
        let mut p = 0.0;
        for (n, &w) in diag.iter().enumerate() {
            p += w * w * mode_probs[n + l];
        }
        probs[l] = p;
    }
    let chosen = sample_index(probs, rng);
    let inv = if probs[chosen] > 0.0 {
        1.0 / probs[chosen].sqrt()
    } else {
        0.0
    };
    apply_loss_kraus_vec(src, dst, d, stride, chosen, &kraus[chosen], inv);
}

/// Apply one Monte Carlo trajectory jump of a precomputed amplifier channel
/// from `src` into `dst` (same length) in a single probability pass + one
/// fused scaled Kraus pass.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_amp_kraus_precompiled<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    kraus: &[Vec<f64>],
    probs: &mut [f64],
    mode_probs: &mut [f64],
    rng: &mut R,
) {
    mode_photon_probs(src, d, stride, mode_probs);
    let probs = &mut probs[..d];
    for (l, diag) in kraus.iter().enumerate() {
        let mut p = 0.0;
        for (n, &w) in diag.iter().enumerate() {
            p += w * w * mode_probs[n];
        }
        probs[l] = p;
    }
    let chosen = sample_index(probs, rng);
    let inv = if probs[chosen] > 0.0 {
        1.0 / probs[chosen].sqrt()
    } else {
        0.0
    };
    apply_amp_kraus_vec(src, dst, d, stride, chosen, &kraus[chosen], inv);
}

fn coherent_vec_with_inv_sqrt(alpha: C64, out: &mut [C64], inv_sqrt: &[f64]) {
    if out.is_empty() {
        return;
    }
    out[0] = C64::new((-0.5 * alpha.norm_sqr()).exp(), 0.0);
    for n in 1..out.len() {
        out[n] = out[n - 1] * alpha * inv_sqrt[n];
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/// Precompiled unitary operator applied across all columns and rows of a
/// [`FockDensityMatrix`] without recomputing gate matrices or allocating per column.
enum CompiledDensityOp {
    Identity,
    Diagonal1 {
        stride: usize,
        phases: Vec<C64>,
    },
    Dense1 {
        stride: usize,
        u: Vec<C64>,
    },
    CrossKerr {
        sa: usize,
        sb: usize,
        phases: Vec<C64>,
    },
    Sum2 {
        sa: usize,
        sb: usize,
        blocks: PackedSumBlocks,
    },
    Diff2 {
        sa: usize,
        sb: usize,
        blocks: PackedDiffBlocks,
    },
    Quad2 {
        sa: usize,
        sb: usize,
        op: PrecompiledQuadProduct2,
    },
    Seq(Vec<CompiledDensityOp>),
}

impl CompiledDensityOp {
    fn check_mode(n_modes: usize, mode: usize) -> Result<(), Error> {
        if mode < n_modes {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "mode {mode} out of range for {n_modes} modes"
            )))
        }
    }

    fn check_pair(n_modes: usize, a: usize, b: usize) -> Result<(), Error> {
        Self::check_mode(n_modes, a)?;
        Self::check_mode(n_modes, b)?;
        if a == b {
            return Err(Error::InvalidArgument(format!(
                "mode {a} used more than once"
            )));
        }
        Ok(())
    }

    fn compile(op: &ModeOp, n_modes: usize, d: usize) -> Result<Self, Error> {
        let stride_of = |m: usize| d.pow(m as u32);
        match op {
            ModeOp::Gate { gate, mode } => {
                Self::check_mode(n_modes, *mode)?;
                let stride = stride_of(*mode);
                match *gate {
                    ModeGate::Rotation { phi } => {
                        let phi = phi.evaluate(&[])?;
                        if phi == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let phases = (0..d)
                            .map(|n| C64::from_polar(1.0, phi * (n as f64)))
                            .collect();
                        Ok(Self::Diagonal1 { stride, phases })
                    }
                    ModeGate::Kerr { kappa } => {
                        let kappa = kappa.evaluate(&[])?;
                        if kappa == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let phases = (0..d)
                            .map(|n| C64::from_polar(1.0, kappa * ((n * n) as f64)))
                            .collect();
                        Ok(Self::Diagonal1 { stride, phases })
                    }
                    ModeGate::Displacement { r, phi } => {
                        let r = r.evaluate(&[])?;
                        let phi = phi.evaluate(&[])?;
                        if r == 0.0 {
                            return Ok(Self::Identity);
                        }
                        Ok(Self::Dense1 {
                            stride,
                            u: displacement_matrix(C64::from_polar(r, phi), d),
                        })
                    }
                    ModeGate::Squeezing { r, phi } => {
                        let r = r.evaluate(&[])?;
                        let phi = phi.evaluate(&[])?;
                        if r == 0.0 {
                            return Ok(Self::Identity);
                        }
                        Ok(Self::Dense1 {
                            stride,
                            u: squeezing_matrix(r, phi, d),
                        })
                    }
                    ModeGate::QuadraticPhase { s } => {
                        let s = s.evaluate(&[])?;
                        if s == 0.0 {
                            return Ok(Self::Identity);
                        }
                        Ok(Self::Dense1 {
                            stride,
                            u: quadratic_phase_matrix(s, d),
                        })
                    }
                    ModeGate::CubicPhase { gamma } => {
                        let gamma = gamma.evaluate(&[])?;
                        if gamma == 0.0 {
                            return Ok(Self::Identity);
                        }
                        Ok(Self::Dense1 {
                            stride,
                            u: cubic_phase_matrix(gamma, d),
                        })
                    }
                }
            }
            ModeOp::TwoModeGate { gate, modes } => {
                let [a, b] = *modes;
                Self::check_pair(n_modes, a, b)?;
                let sa = stride_of(a);
                let sb = stride_of(b);
                match *gate {
                    TwoModeGate::BeamSplitter { theta, phi } => {
                        let theta = theta.evaluate(&[])?;
                        let phi = phi.evaluate(&[])?;
                        if theta == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let raw = beam_splitter_blocks(theta, phi, d);
                        Ok(Self::Sum2 {
                            sa,
                            sb,
                            blocks: PackedSumBlocks::from_blocks(&raw, d),
                        })
                    }
                    TwoModeGate::TwoModeSqueezing { r, phi } => {
                        let r = r.evaluate(&[])?;
                        let phi = phi.evaluate(&[])?;
                        if r == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let raw = two_mode_squeezing_blocks(r, phi, d);
                        Ok(Self::Diff2 {
                            sa,
                            sb,
                            blocks: PackedDiffBlocks::from_blocks(&raw),
                        })
                    }
                    TwoModeGate::ControlledX { s } => {
                        let s = s.evaluate(&[])?;
                        if s == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let qe = cached_quad_eigen(d);
                        Ok(Self::Quad2 {
                            sa,
                            sb,
                            op: PrecompiledQuadProduct2::new(&qe, None, d, s, true),
                        })
                    }
                    TwoModeGate::ControlledZ { s } => {
                        let s = s.evaluate(&[])?;
                        if s == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let qe = cached_quad_eigen(d);
                        Ok(Self::Quad2 {
                            sa,
                            sb,
                            op: PrecompiledQuadProduct2::new(&qe, None, d, s, false),
                        })
                    }
                    TwoModeGate::CrossKerr { kappa } => {
                        let kappa = kappa.evaluate(&[])?;
                        if kappa == 0.0 {
                            return Ok(Self::Identity);
                        }
                        let phases = (0..d * d)
                            .map(|ij| {
                                let (na, nb) = (ij / d, ij % d);
                                C64::from_polar(1.0, kappa * ((na * nb) as f64))
                            })
                            .collect();
                        Ok(Self::CrossKerr { sa, sb, phases })
                    }
                }
            }
            ModeOp::Passive { modes, matrix } => {
                let k = modes.len();
                if matrix.len() != k * k {
                    return Err(Error::InvalidArgument(format!(
                        "passive block on {k} modes needs {} entries, got {}",
                        k * k,
                        matrix.len()
                    )));
                }
                for (i, &m) in modes.iter().enumerate() {
                    Self::check_mode(n_modes, m)?;
                    if modes[..i].contains(&m) {
                        return Err(Error::InvalidArgument(format!(
                            "mode {m} used more than once"
                        )));
                    }
                }
                if k == 0 {
                    return Ok(Self::Identity);
                }
                if k == 1 {
                    let phi = matrix[0].arg();
                    if phi == 0.0 {
                        return Ok(Self::Identity);
                    }
                    let phases = (0..d)
                        .map(|n| C64::from_polar(1.0, phi * (n as f64)))
                        .collect();
                    return Ok(Self::Diagonal1 {
                        stride: stride_of(modes[0]),
                        phases,
                    });
                }
                let (ops, diag_phases) = givens_decompose(matrix, k);
                let mut steps = Vec::with_capacity(k + ops.len());
                for (i, &phi) in diag_phases.iter().enumerate() {
                    if phi.abs() > 1e-15 {
                        let phases = (0..d)
                            .map(|n| C64::from_polar(1.0, phi * (n as f64)))
                            .collect();
                        steps.push(Self::Diagonal1 {
                            stride: stride_of(modes[i]),
                            phases,
                        });
                    }
                }
                for (i, j, u2) in ops.into_iter().rev() {
                    let raw = super::fixed_n::build_two_mode_blocks(&u2, 2 * (d - 1));
                    steps.push(Self::Sum2 {
                        sa: stride_of(modes[i]),
                        sb: stride_of(modes[j]),
                        blocks: PackedSumBlocks::from_blocks(&raw, d),
                    });
                }
                Ok(if steps.is_empty() {
                    Self::Identity
                } else {
                    Self::Seq(steps)
                })
            }
            _ => Err(Error::InvalidArgument(
                "expected unitary op for FockDensityMatrix".into(),
            )),
        }
    }

    fn scratch_len(&self, dim: usize, d: usize) -> usize {
        match self {
            Self::Identity | Self::Diagonal1 { .. } | Self::CrossKerr { .. } => 0,
            Self::Dense1 { stride, .. } => d * stride,
            Self::Sum2 { sa, sb, .. } | Self::Diff2 { sa, sb, .. } => {
                d * (*sa).min(*sb).min(SECTOR_TILE)
            }
            Self::Quad2 { .. } => (d * d).min(dim),
            Self::Seq(steps) => steps
                .iter()
                .map(|s| s.scratch_len(dim, d))
                .max()
                .unwrap_or(0),
        }
    }

    fn apply(
        &self,
        amps: &mut [C64],
        d: usize,
        scratch: &mut [C64],
        nz: &mut Vec<usize>,
        qs: &mut Option<QuadScratch>,
    ) {
        match self {
            Self::Identity => {}
            Self::Diagonal1 { stride, phases } => {
                apply_diagonal_1_slice(amps, d, *stride, phases);
            }
            Self::Dense1 { stride, u } => {
                apply_dense_1_slice(amps, d, *stride, u, scratch);
            }
            Self::CrossKerr { sa, sb, phases } => {
                apply_cross_kerr_slice(amps, d, *sa, *sb, phases);
            }
            Self::Sum2 { sa, sb, blocks } => {
                apply_sum_conserving_2_packed(amps, d, *sa, *sb, blocks, scratch, nz);
            }
            Self::Diff2 { sa, sb, blocks } => {
                apply_diff_conserving_2_packed(amps, d, *sa, *sb, blocks, scratch, nz);
            }
            Self::Quad2 { sa, sb, op } => {
                apply_quad_product_2_slice(amps, d, *sa, *sb, op, scratch, qs);
            }
            Self::Seq(steps) => {
                for step in steps {
                    step.apply(amps, d, scratch, nz, qs);
                }
            }
        }
    }
}

/// Structured stride recursion for `boundary_weight`: visits only indices with
/// at least one mode at `d - 1` (zero div/mod, zero cancellation).
fn boundary_weight_rec(amps: &[C64], n_modes: usize, d: usize) -> f64 {
    if n_modes == 1 {
        return amps[d - 1].norm_sqr();
    }
    let sub_len = amps.len() / d;
    let mut total: f64 = amps[(d - 1) * sub_len..].iter().map(|z| z.norm_sqr()).sum();
    for n in 0..(d - 1) {
        total += boundary_weight_rec(&amps[n * sub_len..(n + 1) * sub_len], n_modes - 1, d);
    }
    total
}

/// Parallelised 1-mode marginal photon-number distribution for `FockState`.
fn mode_photon_probs_par(src: &[C64], d: usize, stride: usize, probs: &mut [f64]) {
    let block = stride * d;
    let n_outer = src.len() / block;
    if src.len() >= PAR_MIN_LEN && n_outer >= 4 {
        let reduced = src
            .par_chunks_exact(block)
            .fold(
                || vec![0.0f64; d],
                |mut acc, chunk| {
                    if stride == 1 {
                        for (n, p_slot) in acc.iter_mut().enumerate() {
                            *p_slot += chunk[n].norm_sqr();
                        }
                    } else {
                        for (n, p_slot) in acc.iter_mut().enumerate() {
                            let off = n * stride;
                            *p_slot += chunk[off..off + stride]
                                .iter()
                                .map(|z| z.norm_sqr())
                                .sum::<f64>();
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0f64; d],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            );
        probs[..d].copy_from_slice(&reduced);
    } else {
        mode_photon_probs(src, d, stride, probs);
    }
}

fn coherent_vec(alpha: C64, out: &mut [C64]) {
    if out.is_empty() {
        return;
    }
    out[0] = C64::new((-0.5 * alpha.norm_sqr()).exp(), 0.0);
    for n in 1..out.len() {
        out[n] = out[n - 1] * alpha / (n as f64).sqrt();
    }
}

fn single_mode_rho(state: &ModeState, cutoff: usize) -> Vec<C64> {
    let mut rho = vec![C64::new(0.0, 0.0); cutoff * cutoff];
    match *state {
        ModeState::Thermal { mean_photons } if mean_photons > 0.0 => {
            let p0 = 1.0 / (mean_photons + 1.0);
            let ratio = mean_photons / (mean_photons + 1.0);
            let mut p = p0;
            for n in 0..cutoff {
                rho[n * cutoff + n] = C64::new(p, 0.0);
                p *= ratio;
            }
        }
        _ => {
            let c = state.fock_amplitudes(cutoff).unwrap();
            for r in 0..cutoff {
                for col in 0..cutoff {
                    rho[r * cutoff + col] = c[r] * c[col].conj();
                }
            }
        }
    }
    rho
}

fn terminal_pnr_plan(suffix: &[ModeOp], n_modes: usize) -> Option<Vec<(usize, bool)>> {
    let mut seen = vec![false; n_modes];
    let mut spec = Vec::with_capacity(suffix.len());
    for op in suffix {
        let ModeOp::Measure {
            mode, measurement, ..
        } = op
        else {
            return None;
        };
        if seen[*mode] {
            return None;
        }
        seen[*mode] = true;
        match measurement {
            Measurement::PhotonCount => spec.push((*mode, false)),
            Measurement::Threshold => spec.push((*mode, true)),
            _ => return None,
        }
    }
    Some(spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::GaussianState;
    use crate::cv::reference::FockReference;
    use std::f64::consts::FRAC_PI_4;

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{a} vs {b} (diff {})", (a - b).abs());
    }

    fn close_c(a: C64, b: C64, tol: f64) {
        assert!((a - b).norm() < tol, "{a} vs {b}");
    }

    #[test]
    fn universal_fock_circuit_matches_reference() {
        // Exercises every gate family: Gaussian + non-Gaussian (Kerr, CrossKerr, CubicPhase).
        let mut c = ModeCircuit::new(2);
        c.set_input(
            0,
            ModeState::Cat {
                r: 0.7,
                phi: 0.2,
                parity: 0.0,
            },
        )
        .unwrap()
        .set_input(1, ModeState::Fock(1))
        .unwrap()
        .squeeze(0.25, 0.4, 0)
        .displace(0.3, -0.5, 1)
        .beam_splitter(0.6, 0.3, 0, 1)
        .two_mode_squeeze(0.2, -0.7, 0, 1)
        .kerr(0.35, 0)
        .cross_kerr(-0.25, 0, 1)
        .quadratic_phase(0.2, 0)
        .cubic_phase(0.05, 1)
        .cx(0.2, 0, 1)
        .cz(-0.15, 0, 1)
        .rotation(0.5, 0);

        let d = 16;
        let st = FockState::from_circuit(&c, d).unwrap();
        let rf = FockReference::run(&c, d).unwrap();
        assert!(
            st.truncation_error() < 1e-4,
            "trunc={}",
            st.truncation_error()
        );
        for (a, b) in st
            .amplitudes()
            .iter()
            .zip((0..d * d).map(|idx| rf.amplitude(&[idx % d, idx / d])))
        {
            close_c(*a, b, 1e-9);
        }
        for m in 0..2 {
            close(st.mean_x(m).unwrap(), rf.mean_x(m), 1e-9);
            close(st.mean_p(m).unwrap(), rf.mean_p(m), 1e-9);
            close(st.mean_photons(m).unwrap(), rf.mean_photons(m), 1e-9);
        }
    }

    #[test]
    fn fock_gaussian_cross_check_with_noise() {
        // Displaced squeezed state + thermal loss + additive noise:
        // cross-check FockDensityMatrix against exact GaussianState!
        let mut c = ModeCircuit::new(1);
        c.squeeze(0.35, 0.4, 0).displace(0.5, -0.3, 0);

        let mut g = GaussianState::from_circuit(&c).unwrap();
        let mut dm = FockDensityMatrix::from_circuit(&c, 28).unwrap();
        assert!(dm.truncation_error() < 1e-9);

        let th = CvChannel::ThermalLoss {
            eta: 0.7,
            mean_photons: 0.4,
        };
        let add = CvChannel::AdditiveNoise { variance: 0.3 };
        g.apply_channel(&th, 0).unwrap();
        g.apply_channel(&add, 0).unwrap();
        dm.apply_channel(&th, 0).unwrap();
        dm.apply_channel(&add, 0).unwrap();

        assert!(dm.truncation_error() < 1e-6);
        close(dm.mean_x(0).unwrap(), g.mean_x(0), 1e-5);
        close(dm.mean_p(0).unwrap(), g.mean_p(0), 1e-5);
        close(dm.mean_photons(0).unwrap(), g.mean_photons(0), 1e-5);
        close(dm.purity(), g.purity(), 1e-5);
        for n in 0..6 {
            close(
                dm.probability(&[n]).unwrap(),
                g.fock_probability(&[n]).unwrap(),
                1e-5,
            );
        }

        // Dephasing kills off-diagonals and preserves diagonal photon distribution.
        let before = dm.probabilities();
        dm.apply_channel(&CvChannel::Dephasing { sigma: 0.8 }, 0)
            .unwrap();
        let after = dm.probabilities();
        for (a, b) in before.iter().zip(&after) {
            close(*a, *b, 1e-12);
        }
        // Coherent mean decays by exp(-σ² / 2).
        close(
            dm.mean_x(0).unwrap(),
            g.mean_x(0) * (-0.5 * 0.8f64.powi(2)).exp(),
            1e-5,
        );
    }

    #[test]
    fn fock_trajectories_match_density_matrix() {
        let mut c = ModeCircuit::new(1);
        c.set_input(0, ModeState::Fock(2)).unwrap();
        let ch = CvChannel::ThermalLoss {
            eta: 0.6,
            mean_photons: 0.3,
        };
        let mut dm = FockDensityMatrix::from_circuit(&c, 16).unwrap();
        dm.apply_channel(&ch, 0).unwrap();
        let want_n = dm.mean_photons(0).unwrap();

        let mut rng = StdRng::seed_from_u64(101);
        let shots = 4000;
        let mut sum_n = 0.0;
        for _ in 0..shots {
            let mut st = FockState::from_circuit(&c, 16).unwrap();
            st.apply_channel(&ch, 0, &mut rng).unwrap();
            sum_n += st.mean_photons(0).unwrap();
        }
        close(sum_n / shots as f64, want_n, 0.04);
    }

    #[test]
    fn fock_homodyne_and_heterodyne_match_gaussian_moments() {
        let mut c = ModeCircuit::new(1);
        c.squeeze(0.4, 0.2, 0).displace(0.6, -0.5, 0);
        let g = GaussianState::from_circuit(&c).unwrap();

        let mut c_hom = c.clone();
        c_hom.measure_homodyne(0.3, 0);
        let mut rng = StdRng::seed_from_u64(77);
        let hom = FockState::sample(&c_hom, 24, 3000, &mut rng).unwrap();
        let mean_q: f64 = hom.iter().map(|r| r[0]).sum::<f64>() / hom.len() as f64;
        let want_q = g.mean_x(0) * 0.3f64.cos() + g.mean_p(0) * 0.3f64.sin();
        close(mean_q, want_q, 0.06);

        let mut c_het = c.clone();
        c_het.measure_heterodyne(0);
        let het = FockState::sample(&c_het, 20, 2000, &mut rng).unwrap();
        let mean_re: f64 = het.iter().map(|r| r[0]).sum::<f64>() / het.len() as f64;
        let mean_im: f64 = het.iter().map(|r| r[1]).sum::<f64>() / het.len() as f64;
        close(mean_re, 0.5 * g.mean_x(0), 0.06);
        close(mean_im, 0.5 * g.mean_p(0), 0.06);
    }

    #[test]
    fn fock_pnr_and_feedforward_match_fixed_n() {
        let mut c = ModeCircuit::new(2);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        let m0 = c.measure_photons(0);
        c.displace(0.25 * m0, 0.0, 1);
        let mut rng = StdRng::seed_from_u64(9);
        let (st, res) = FockState::run(&c, 12, &mut rng).unwrap();
        assert!(res[0] == 0.0 || res[0] == 2.0);
        if res[0] == 2.0 {
            // Mode 1 was |0⟩, displaced by 0.5 -> coherent |0.5⟩ with mean_x = 1.0!
            close(st.mean_x(1).unwrap(), 1.0, 1e-8);
        } else {
            // Mode 1 was |2⟩, displaced by 0.0 -> Fock |2⟩ with mean_photons = 2.0!
            close(st.mean_photons(1).unwrap(), 2.0, 1e-8);
        }
    }

    #[test]
    fn packed_and_slice_kernels_match_fock_state_exact() {
        use super::super::fock_ops::fock_sqrt_tables;

        fn random_state(n_modes: usize, d: usize, seed: u64) -> FockState {
            let mut rng = StdRng::seed_from_u64(seed);
            let dim = d.pow(n_modes as u32);
            let mut amps: Vec<C64> = (0..dim)
                .map(|_| C64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                .collect();
            let norm: f64 = amps.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            for z in &mut amps {
                *z /= norm;
            }
            FockState {
                n_modes,
                cutoff: d,
                amps,
            }
        }

        // Test d = 1, 2, 5 (Dense CX/CZ) and d = 13 (Factored CX/CZ) across all
        // ordered slot pairs (a, b) covering sa < sb, sa > sb, s_lo == 1, s_lo > 1,
        // and both real and complex blocks!
        for &(n_modes, d) in &[(3usize, 1usize), (3, 2), (3, 5), (2, 13)] {
            let base = random_state(n_modes, d, 100 + d as u64);
            let dim = base.amps.len();
            let mut scratch = vec![C64::new(0.0, 0.0); dim];
            let mut nz = Vec::with_capacity(d);
            let (sqrt_t, inv_sqrt) = fock_sqrt_tables(d.max(2 * d.saturating_sub(1)));

            // 1-mode diagonal + dense across every slot
            for slot in 0..n_modes {
                let stride = d.pow(slot as u32);

                let mut want = base.clone();
                want.rotation(0.73, slot).unwrap();
                let mut got = base.amps.clone();
                let phases: Vec<C64> = (0..d)
                    .map(|n| C64::from_polar(1.0, 0.73 * (n as f64)))
                    .collect();
                apply_diagonal_1_slice(&mut got, d, stride, &phases);
                for (a, b) in got.iter().zip(&want.amps) {
                    close_c(*a, *b, 1e-12);
                }

                let mut want = base.clone();
                want.squeeze(0.31, -0.45, slot).unwrap();
                let mut got = base.amps.clone();
                let u = squeezing_matrix(0.31, -0.45, d);
                apply_dense_1_slice(&mut got, d, stride, &u, &mut scratch);
                for (a, b) in got.iter().zip(&want.amps) {
                    close_c(*a, *b, 1e-12);
                }
            }

            // 2-mode gates across every ordered pair (a, b)
            for a in 0..n_modes {
                for b in 0..n_modes {
                    if a == b {
                        continue;
                    }
                    let sa = d.pow(a as u32);
                    let sb = d.pow(b as u32);

                    // Real and complex BeamSplitter
                    for &(theta, phi) in &[(0.57, 0.0), (0.63, 0.85)] {
                        let mut want = base.clone();
                        want.beam_splitter(theta, phi, a, b).unwrap();
                        let mut got = base.amps.clone();
                        let packed =
                            PackedSumBlocks::from_blocks(&beam_splitter_blocks(theta, phi, d), d);
                        apply_sum_conserving_2_packed(
                            &mut got,
                            d,
                            sa,
                            sb,
                            &packed,
                            &mut scratch,
                            &mut nz,
                        );
                        for (x, y) in got.iter().zip(&want.amps) {
                            close_c(*x, *y, 1e-12);
                        }
                    }

                    // Real and complex TwoModeSqueezing
                    for &(r, phi) in &[(0.28, 0.0), (0.24, -0.7)] {
                        let mut want = base.clone();
                        want.two_mode_squeeze(r, phi, a, b).unwrap();
                        let mut got = base.amps.clone();
                        let packed =
                            PackedDiffBlocks::from_blocks(&two_mode_squeezing_blocks(r, phi, d));
                        apply_diff_conserving_2_packed(
                            &mut got,
                            d,
                            sa,
                            sb,
                            &packed,
                            &mut scratch,
                            &mut nz,
                        );
                        for (x, y) in got.iter().zip(&want.amps) {
                            close_c(*x, *y, 1e-12);
                        }
                    }

                    // Cross-Kerr
                    let mut want = base.clone();
                    want.cross_kerr(-0.37, a, b).unwrap();
                    let mut got = base.amps.clone();
                    let ck: Vec<C64> = (0..d * d)
                        .map(|ij| C64::from_polar(1.0, -0.37 * ((ij / d) * (ij % d)) as f64))
                        .collect();
                    apply_cross_kerr_slice(&mut got, d, sa, sb, &ck);
                    for (x, y) in got.iter().zip(&want.amps) {
                        close_c(*x, *y, 1e-12);
                    }

                    // CX and CZ (Dense for d <= 12, Factored for d == 13)
                    let qe = cached_quad_eigen(d);
                    for &is_cx in &[true, false] {
                        let mut want = base.clone();
                        if is_cx {
                            want.cx(0.22, a, b).unwrap();
                        } else {
                            want.cz(-0.19, a, b).unwrap();
                        }
                        let s = if is_cx { 0.22 } else { -0.19 };
                        let op = PrecompiledQuadProduct2::new(&qe, None, d, s, is_cx);
                        let mut got = base.amps.clone();
                        let mut qs = None;
                        apply_quad_product_2_slice(&mut got, d, sa, sb, &op, &mut scratch, &mut qs);
                        for (x, y) in got.iter().zip(&want.amps) {
                            close_c(*x, *y, 1e-12);
                        }
                    }
                }
            }

            // Fused measurements (PNR, Homodyne, Heterodyne) and Kraus channels
            // with matched RNG seeds against FockState!
            let psi_grid = precompute_homodyne_grid(d, &sqrt_t, &inv_sqrt);
            let mut probs = vec![0.0; d];
            let mut mode_probs = vec![0.0; d];
            let mut hom_s = HomodyneScratch::default();
            let mut het_s = HeterodyneScratch::default();
            for slot in 0..n_modes {
                let stride = d.pow(slot as u32);
                let block = stride * d;
                let n_outer = dim / block;

                // Helper to extract n_slot == 0 slice from FockState after measurement
                let drop_zero = |amps: &[C64]| -> Vec<C64> {
                    let mut out = Vec::with_capacity(dim / d);
                    for outer in 0..n_outer {
                        let b = outer * block;
                        out.extend_from_slice(&amps[b..b + stride]);
                    }
                    out
                };

                // PNR
                let mut want = base.clone();
                let mut r1 = StdRng::seed_from_u64(500 + slot as u64);
                let mut r2 = StdRng::seed_from_u64(500 + slot as u64);
                let kw = want.measure_photons(slot, &mut r1).unwrap();
                let kg = measure_photons_and_drop(
                    &base.amps,
                    &mut scratch[..dim / d],
                    d,
                    stride,
                    &mut probs,
                    &mut r2,
                );
                assert_eq!(kg, kw);
                for (x, y) in scratch[..dim / d].iter().zip(drop_zero(&want.amps)) {
                    close_c(*x, y, 1e-12);
                }

                // Homodyne (non-zero phi)
                let mut want = base.clone();
                let mut got_src = base.amps.clone();
                let mut r1 = StdRng::seed_from_u64(600 + slot as u64);
                let mut r2 = StdRng::seed_from_u64(600 + slot as u64);
                let qw = want.measure_homodyne(slot, 0.35, &mut r1).unwrap();
                let rot: Vec<C64> = (0..d)
                    .map(|n| C64::from_polar(1.0, -0.35 * (n as f64)))
                    .collect();
                let qg = measure_homodyne_and_drop(
                    &mut got_src,
                    &mut scratch[..dim / d],
                    d,
                    stride,
                    Some(&rot),
                    None,
                    &psi_grid,
                    &sqrt_t,
                    &inv_sqrt,
                    &mut hom_s,
                    &mut r2,
                );
                close(qg, qw, 1e-12);
                for (x, y) in scratch[..dim / d].iter().zip(drop_zero(&want.amps)) {
                    close_c(*x, y, 1e-12);
                }

                // Heterodyne (skip d == 13 for speed; covered at d = 1, 2, 5)
                if d <= 5 {
                    let mut want = base.clone();
                    let mut r1 = StdRng::seed_from_u64(700 + slot as u64);
                    let mut r2 = StdRng::seed_from_u64(700 + slot as u64);
                    let (rw, iw) = want.measure_heterodyne(slot, &mut r1).unwrap();
                    let (rg, ig) = measure_heterodyne_and_drop(
                        &base.amps,
                        &mut scratch[..dim / d],
                        d,
                        stride,
                        &inv_sqrt,
                        &mut het_s,
                        &mut r2,
                    );
                    close(rg, rw, 1e-12);
                    close(ig, iw, 1e-12);
                    for (x, y) in scratch[..dim / d].iter().zip(drop_zero(&want.amps)) {
                        close_c(*x, y, 1e-12);
                    }
                }

                // Loss (eta in {0.0, 0.4, 1.0}) and Amplifier (g in {1.0, 1.7})
                for &eta in &[0.0f64, 0.4, 1.0] {
                    let mut want = base.clone();
                    let mut r1 = StdRng::seed_from_u64(800 + slot as u64);
                    let mut r2 = StdRng::seed_from_u64(800 + slot as u64);
                    want.apply_loss_trajectory(slot, eta, &mut r1);
                    let kraus = loss_kraus_diags(d, eta);
                    apply_loss_kraus_precompiled(
                        &base.amps,
                        &mut scratch,
                        d,
                        stride,
                        &kraus,
                        &mut probs,
                        &mut mode_probs,
                        &mut r2,
                    );
                    for (x, y) in scratch.iter().zip(&want.amps) {
                        close_c(*x, *y, 1e-12);
                    }
                }
                for &g in &[1.0f64, 1.7] {
                    let mut want = base.clone();
                    let mut r1 = StdRng::seed_from_u64(900 + slot as u64);
                    let mut r2 = StdRng::seed_from_u64(900 + slot as u64);
                    want.apply_amp_trajectory(slot, g, &mut r1);
                    let kraus = amp_kraus_diags(d, g);
                    apply_amp_kraus_precompiled(
                        &base.amps,
                        &mut scratch,
                        d,
                        stride,
                        &kraus,
                        &mut probs,
                        &mut mode_probs,
                        &mut r2,
                    );
                    for (x, y) in scratch.iter().zip(&want.amps) {
                        close_c(*x, *y, 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_fock_and_density_matrix_paths_match_exact() {
        // 4 modes with d = 8 => 8^4 = 4096 == PAR_MIN_LEN: exercises all parallel
        // FockState gate paths (dense_1, parity_1, sum_2, diff_2, quad_2, cross_kerr,
        // boundary_weight, loss/amp trajectories) against GaussianState!
        let mut c = ModeCircuit::new(4);
        c.squeeze(0.25, 0.3, 0)
            .displace(0.2, -0.4, 1)
            .squeeze(0.2, -0.5, 2)
            .displace(0.15, 0.6, 3)
            .beam_splitter(0.4, 0.25, 0, 1)
            .two_mode_squeeze(0.15, -0.3, 1, 2)
            .cx(0.2, 0, 2)
            .cz(-0.15, 1, 3)
            .beam_splitter(0.35, 0.0, 2, 3);

        let st = FockState::from_circuit(&c, 8).unwrap();
        let g = GaussianState::from_circuit(&c).unwrap();
        assert!(st.truncation_error() < 1e-3);
        for m in 0..4 {
            close(st.mean_x(m).unwrap(), g.mean_x(m), 1e-2);
            close(st.mean_p(m).unwrap(), g.mean_p(m), 1e-2);
            close(st.mean_photons(m).unwrap(), g.mean_photons(m), 1e-2);
        }

        // Verify boundary_weight matches naive div/mod definition on 4096-element state.
        let d = 8usize;
        let naive_bw: f64 = st
            .amplitudes()
            .iter()
            .enumerate()
            .filter(|&(mut idx, _)| {
                for _ in 0..4 {
                    if idx % d == d - 1 {
                        return true;
                    }
                    idx /= d;
                }
                false
            })
            .map(|(_, z)| z.norm_sqr())
            .sum();
        close(st.boundary_weight(), naive_bw, 1e-13);

        // Verify parallel cross_kerr on all stride orderings.
        let mut st_ck = st.clone();
        st_ck.cross_kerr(0.45, 0, 2).unwrap();
        st_ck.cross_kerr(-0.45, 2, 0).unwrap();
        for (a, b) in st.amplitudes().iter().zip(st_ck.amplitudes()) {
            close_c(*a, *b, 1e-13);
        }

        // Verify parallel FockDensityMatrix (2 modes, d = 8 => dim = 64, dim^2 = 4096 >= PAR_MIN_LEN)
        // matches FockState::from_circuit + GaussianState noise channels!
        let mut c2 = ModeCircuit::new(2);
        c2.squeeze(0.25, 0.2, 0)
            .displace(0.3, -0.3, 1)
            .beam_splitter(0.5, 0.4, 0, 1)
            .cx(0.2, 0, 1)
            .cz(-0.15, 1, 0)
            .cross_kerr(0.3, 0, 1);
        let pure = FockState::from_circuit(&c2, 8).unwrap();
        let mut dm = FockDensityMatrix::from_circuit(&c2, 8).unwrap();
        let want_dm = FockDensityMatrix::from_state(&pure);
        for (a, b) in dm.matrix().iter().zip(want_dm.matrix()) {
            close_c(*a, *b, 1e-11);
        }
        // Apply thermal loss + dephasing on parallel 64×64 density matrix.
        let before_probs = dm.probabilities();
        dm.apply_channel(&CvChannel::Dephasing { sigma: 0.5 }, 1)
            .unwrap();
        for (a, b) in before_probs.iter().zip(dm.probabilities()) {
            close(*a, b, 1e-12);
        }
        dm.apply_channel(
            &CvChannel::ThermalLoss {
                eta: 0.7,
                mean_photons: 0.15,
            },
            0,
        )
        .unwrap();
        assert!((dm.trace() - pure.norm_sqr()).abs() < 5e-2);
    }
}
