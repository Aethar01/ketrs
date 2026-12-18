use super::super::circuit::{Measurement, ModeCircuit, ModeOp, terminal_pnr_plan};
use super::super::fixed_n::{build_two_mode_blocks, givens_decompose};
use super::super::fock_ops::{
    beam_splitter_blocks, cached_quad_eigen, cubic_phase_matrix, displacement_matrix,
    hermite_fock_wavefunctions, quadratic_phase_matrix, sample_heterodyne_from_rho,
    sample_homodyne_from_rho, squeezing_matrix, squeezing_parity_blocks, two_mode_squeezing_blocks,
};
use super::super::gate::{ModeGate, TwoModeGate};
use super::super::noise::{CvChannel, amp_kraus_diags, loss_kraus_diags};
use super::super::state::{ModeState, coherent_amplitudes};
use super::PAR_MIN_LEN;
use super::kernels::{
    PackedDiffBlocks, PackedSumBlocks, QuadBases, QuadScratch, SECTOR_TILE,
    apply_diff_conserving_2_packed, apply_quad_factored_with_phi, apply_sum_conserving_2_packed,
    mode_photon_probs, reduced_mode_rho_into, sample_index,
};
use crate::error::Error;
use crate::util::try_run_shots;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rand::Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;

/// Minimum shot count for parallelising multi-shot sampling.
const SAMPLE_PAR_MIN_SHOTS: usize = 64;

/// Universal cutoff Fock-space pure statevector (`cutoff^m` amplitudes).
///
/// Mode `0` is the least significant base-`cutoff` digit of an index, matching
/// the qubit side's ordering.
#[derive(Clone, Debug)]
pub struct FockState {
    pub(super) n_modes: usize,
    pub(super) cutoff: usize,
    pub(super) amps: Vec<C64>,
}

impl FockState {
    /// Checked `cutoff^n_modes`.
    pub(super) fn checked_dim(n_modes: usize, cutoff: usize) -> Result<usize, Error> {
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
        try_run_shots(shots, SAMPLE_PAR_MIN_SHOTS, rng, |local_rng| {
            let mut st = prefix.clone();
            let mut res = Vec::with_capacity(n_res);
            st.run_ops(suffix, &mut res, local_rng)?;
            Ok(res)
        })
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
            let blocks = build_two_mode_blocks(&u2, 2 * (self.cutoff - 1));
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

        let outcome = sample_homodyne_from_rho(&rho_m, d, 0.0, rng);

        // Project onto ⟨outcome| on `mode` and reset `mode` to vacuum.
        let mut psi = vec![0.0f64; d];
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

        let alpha = sample_heterodyne_from_rho(&rho_m, d, rng);

        // Project onto ⟨α| and reset `mode` to vacuum.
        let coh = coherent_amplitudes(alpha, d);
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
        Ok((alpha.re, alpha.im))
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
                let (loss_eta, amp_gain) = CvChannel::thermal_loss_params(eta, mean_photons);
                self.apply_loss_trajectory(mode, loss_eta, rng);
                if let Some(g) = amp_gain {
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

    pub(super) fn apply_loss_trajectory<R: Rng + ?Sized>(
        &mut self,
        mode: usize,
        eta: f64,
        rng: &mut R,
    ) {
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

    pub(super) fn apply_amp_trajectory<R: Rng + ?Sized>(
        &mut self,
        mode: usize,
        g: f64,
        rng: &mut R,
    ) {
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
