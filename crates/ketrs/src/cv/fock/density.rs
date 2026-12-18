use super::super::circuit::{ModeCircuit, ModeOp};
use super::super::fixed_n::{build_two_mode_blocks, givens_decompose};
use super::super::fock_ops::{
    beam_splitter_blocks, cached_quad_eigen, cubic_phase_matrix, displacement_matrix,
    quadratic_phase_matrix, squeezing_matrix, two_mode_squeezing_blocks,
};
use super::super::gate::{ModeGate, TwoModeGate};
use super::super::noise::{CvChannel, amp_kraus_diags, loss_kraus_diags};
use super::super::state::ModeState;
use super::PAR_MIN_LEN;
use super::kernels::{
    PackedDiffBlocks, PackedSumBlocks, PrecompiledQuadProduct2, QuadScratch, SECTOR_TILE,
    apply_cross_kerr_slice, apply_dense_1_slice, apply_diagonal_1_slice,
    apply_diff_conserving_2_packed, apply_quad_product_2_slice, apply_sum_conserving_2_packed,
};
use super::state::FockState;
use crate::error::Error;
use num_complex::Complex64 as C64;
use rayon::prelude::*;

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
            .collect::<Result<Vec<_>, _>>()?;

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
                let (loss_eta, amp_gain) = CvChannel::thermal_loss_params(eta, mean_photons);
                self.apply_loss_exact(mode, loss_eta);
                if let Some(g) = amp_gain {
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

    fn rotation_phases(phi: f64, d: usize) -> Vec<C64> {
        (0..d)
            .map(|n| C64::from_polar(1.0, phi * (n as f64)))
            .collect()
    }

    fn compile(op: &ModeOp, n_modes: usize, d: usize) -> Result<Self, Error> {
        match op {
            ModeOp::Gate { gate, mode } => Self::compile_one_mode_gate(gate, *mode, n_modes, d),
            ModeOp::TwoModeGate { gate, modes } => {
                Self::compile_two_mode_gate(gate, *modes, n_modes, d)
            }
            ModeOp::Passive { modes, matrix } => Self::compile_passive(modes, matrix, n_modes, d),
            _ => Err(Error::InvalidArgument(
                "expected unitary op for FockDensityMatrix".into(),
            )),
        }
    }

    fn compile_one_mode_gate(
        gate: &ModeGate,
        mode: usize,
        n_modes: usize,
        d: usize,
    ) -> Result<Self, Error> {
        Self::check_mode(n_modes, mode)?;
        let stride = d.pow(mode as u32);
        match *gate {
            ModeGate::Rotation { phi } => {
                let phi = phi.evaluate(&[])?;
                if phi == 0.0 {
                    return Ok(Self::Identity);
                }
                Ok(Self::Diagonal1 {
                    stride,
                    phases: Self::rotation_phases(phi, d),
                })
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

    fn compile_two_mode_gate(
        gate: &TwoModeGate,
        modes: [usize; 2],
        n_modes: usize,
        d: usize,
    ) -> Result<Self, Error> {
        let [a, b] = modes;
        Self::check_pair(n_modes, a, b)?;
        let sa = d.pow(a as u32);
        let sb = d.pow(b as u32);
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
            TwoModeGate::ControlledX { s } | TwoModeGate::ControlledZ { s } => {
                let s = s.evaluate(&[])?;
                if s == 0.0 {
                    return Ok(Self::Identity);
                }
                let is_cx = matches!(*gate, TwoModeGate::ControlledX { .. });
                let qe = cached_quad_eigen(d);
                Ok(Self::Quad2 {
                    sa,
                    sb,
                    op: PrecompiledQuadProduct2::new(&qe, None, d, s, is_cx),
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

    fn compile_passive(
        modes: &[usize],
        matrix: &[C64],
        n_modes: usize,
        d: usize,
    ) -> Result<Self, Error> {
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
            return Ok(Self::Diagonal1 {
                stride: d.pow(modes[0] as u32),
                phases: Self::rotation_phases(phi, d),
            });
        }
        let (ops, diag_phases) = givens_decompose(matrix, k);
        let mut steps = Vec::with_capacity(k + ops.len());
        for (i, &phi) in diag_phases.iter().enumerate() {
            if phi.abs() > 1e-15 {
                steps.push(Self::Diagonal1 {
                    stride: d.pow(modes[i] as u32),
                    phases: Self::rotation_phases(phi, d),
                });
            }
        }
        for (i, j, u2) in ops.into_iter().rev() {
            let raw = build_two_mode_blocks(&u2, 2 * (d - 1));
            steps.push(Self::Sum2 {
                sa: d.pow(modes[i] as u32),
                sb: d.pow(modes[j] as u32),
                blocks: PackedSumBlocks::from_blocks(&raw, d),
            });
        }
        Ok(if steps.is_empty() {
            Self::Identity
        } else {
            Self::Seq(steps)
        })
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

fn single_mode_rho(state: &ModeState, cutoff: usize) -> Result<Vec<C64>, Error> {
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
            let c = state.fock_amplitudes(cutoff).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "FockDensityMatrix cannot represent input state {state:?}"
                ))
            })?;
            for r in 0..cutoff {
                for col in 0..cutoff {
                    rho[r * cutoff + col] = c[r] * c[col].conj();
                }
            }
        }
    }
    Ok(rho)
}
