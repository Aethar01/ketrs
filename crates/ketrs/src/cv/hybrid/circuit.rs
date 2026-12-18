//! Hybrid qubit–qumode circuit representation (`HybridOp`, `HybridCircuit`)
//! and builder / parameter-binding methods.

use super::super::arg::{Arg, Measured};
use super::super::noise::CvChannel;
use super::super::state::ModeState;
use crate::density::Channel;
use crate::error::Error;
use crate::parameter::Parameter;
use num_complex::Complex64 as C64;
use std::f64::consts::FRAC_1_SQRT_2;

/// One operation in a [`HybridCircuit`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum HybridOp {
    /// Arbitrary single-qubit unitary `[[u00, u01], [u10, u11]]` on `qubit`.
    Qubit1 {
        /// Qubit index.
        qubit: usize,
        /// `2 × 2` row-major unitary matrix.
        u: [[C64; 2]; 2],
    },
    /// Parametric / feed-forward qubit phase gate `P(λ)` on `qubit`.
    QubitP {
        /// Phase angle `λ`.
        lam: Arg,
        /// Qubit index.
        qubit: usize,
    },
    /// Parametric / feed-forward qubit `Rx(θ)` on `qubit`.
    QubitRx {
        /// Rotation angle `θ`.
        theta: Arg,
        /// Qubit index.
        qubit: usize,
    },
    /// Parametric / feed-forward qubit `Ry(θ)` on `qubit`.
    QubitRy {
        /// Rotation angle `θ`.
        theta: Arg,
        /// Qubit index.
        qubit: usize,
    },
    /// Parametric / feed-forward qubit `Rz(θ)` on `qubit`.
    QubitRz {
        /// Rotation angle `θ`.
        theta: Arg,
        /// Qubit index.
        qubit: usize,
    },
    /// Qubit CNOT (`CX`) with `control` and `target`.
    QubitCx {
        /// Control qubit.
        control: usize,
        /// Target qubit.
        target: usize,
    },
    /// Qubit `CZ` on `(a, b)`.
    QubitCz {
        /// First qubit.
        a: usize,
        /// Second qubit.
        b: usize,
    },
    /// Qubit `SWAP` on `(a, b)`.
    QubitSwap {
        /// First qubit.
        a: usize,
        /// Second qubit.
        b: usize,
    },
    /// Qumode phase rotation `R(φ) = exp(i φ n̂)`.
    Rotation {
        /// Angle `φ`.
        phi: Arg,
        /// Mode index.
        mode: usize,
    },
    /// Qumode displacement `D(r e^{iφ})`.
    Displacement {
        /// Magnitude `r`.
        r: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// Mode index.
        mode: usize,
    },
    /// Qumode squeezing `S(r e^{iφ})`.
    Squeezing {
        /// Magnitude `r`.
        r: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// Mode index.
        mode: usize,
    },
    /// Qumode quadratic phase `P(s)`.
    QuadraticPhase {
        /// Shear `s`.
        s: Arg,
        /// Mode index.
        mode: usize,
    },
    /// Qumode cubic phase `V(γ)`.
    CubicPhase {
        /// Coupling `γ`.
        gamma: Arg,
        /// Mode index.
        mode: usize,
    },
    /// Qumode Kerr `K(κ) = exp(i κ n̂²)`.
    Kerr {
        /// Kerr strength `κ`.
        kappa: Arg,
        /// Mode index.
        mode: usize,
    },
    /// Selective Number-dependent Arbitrary Phase `Σ_n e^{i θ_n} |n⟩⟨n|`.
    Snap {
        /// Per-Fock-level phases `θ_n` (levels past `phases.len()` get phase `0`).
        phases: Vec<f64>,
        /// Mode index.
        mode: usize,
    },
    /// Two-mode beam splitter `BS(θ, φ)` on `(a, b)`.
    BeamSplitter {
        /// Angle `θ`.
        theta: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// First mode.
        a: usize,
        /// Second mode.
        b: usize,
    },
    /// Two-mode squeezing `S₂(r e^{iφ})` on `(a, b)`.
    TwoModeSqueezing {
        /// Magnitude `r`.
        r: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// First mode.
        a: usize,
        /// Second mode.
        b: usize,
    },
    /// Two-mode `CX(s)` on `(a, b)`.
    ModeCx {
        /// Gain `s`.
        s: Arg,
        /// Control mode.
        a: usize,
        /// Target mode.
        b: usize,
    },
    /// Two-mode `CZ(s)` on `(a, b)`.
    ModeCz {
        /// Gain `s`.
        s: Arg,
        /// First mode.
        a: usize,
        /// Second mode.
        b: usize,
    },
    /// Two-mode cross-Kerr `CK(κ) = exp(i κ n̂_a n̂_b)` on `(a, b)`.
    CrossKerr {
        /// Coupling `κ`.
        kappa: Arg,
        /// First mode.
        a: usize,
        /// Second mode.
        b: usize,
    },
    /// Passive linear-optics unitary `U` on `modes`.
    Passive {
        /// Target modes.
        modes: Vec<usize>,
        /// `k × k` row-major unitary matrix.
        matrix: Vec<C64>,
    },
    /// Conditional displacement `|0⟩⟨0|_q ⊗ D(+α)_m + |1⟩⟨1|_q ⊗ D(−α)_m`,
    /// where `α = r e^{iφ}`.
    ConditionalDisplacement {
        /// Magnitude `r`.
        r: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// Control qubit.
        qubit: usize,
        /// Target mode.
        mode: usize,
    },
    /// Conditional rotation (dispersive shift) `exp(i θ Z_q n̂_m) = |0⟩⟨0| ⊗ R(+θ) + |1⟩⟨1| ⊗ R(−θ)`.
    ConditionalRotation {
        /// Rotation angle `θ` (`π/2` gives conditional parity up to a local mode rotation `R(π/2)`).
        theta: Arg,
        /// Control qubit.
        qubit: usize,
        /// Target mode.
        mode: usize,
    },
    /// Conditional squeezing `|0⟩⟨0|_q ⊗ S(+z)_m + |1⟩⟨1|_q ⊗ S(−z)_m`,
    /// where `z = r e^{iφ}`.
    ConditionalSqueezing {
        /// Magnitude `r`.
        r: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// Control qubit.
        qubit: usize,
        /// Target mode.
        mode: usize,
    },
    /// Conditional SNAP `exp(i Z_q Σ_n θ_n |n⟩⟨n|_m)`.
    ConditionalSnap {
        /// Per-Fock-level phases `θ_n`.
        phases: Vec<f64>,
        /// Control qubit.
        qubit: usize,
        /// Target mode.
        mode: usize,
    },
    /// Conditional beam splitter `|0⟩⟨0|_q ⊗ BS(+θ, φ)_{a,b} + |1⟩⟨1|_q ⊗ BS(−θ, φ)_{a,b}`.
    ConditionalBeamSplitter {
        /// Angle `θ`.
        theta: Arg,
        /// Phase `φ`.
        phi: Arg,
        /// Control qubit.
        qubit: usize,
        /// First mode.
        a: usize,
        /// Second mode.
        b: usize,
    },
    /// Jaynes–Cummings interaction `exp(−i θ (e^{iφ} σ_+ a + e^{-iφ} σ_- a†))`,
    /// with `|0⟩ = |g⟩`, `|1⟩ = |e⟩`, `σ_+ = |1⟩⟨0|`.
    JaynesCummings {
        /// Coupling angle `θ = g t`.
        theta: Arg,
        /// Coupling phase `φ`.
        phi: Arg,
        /// Qubit index.
        qubit: usize,
        /// Mode index.
        mode: usize,
    },
    /// Anti-Jaynes–Cummings interaction `exp(−i θ (e^{iφ} σ_+ a† + e^{-iφ} σ_- a))`.
    AntiJaynesCummings {
        /// Coupling angle `θ = g t`.
        theta: Arg,
        /// Coupling phase `φ`.
        phi: Arg,
        /// Qubit index.
        qubit: usize,
        /// Mode index.
        mode: usize,
    },
    /// Single-mode continuous-variable CPTP noise channel on `mode`.
    ModeChannel {
        /// The CV noise channel.
        channel: CvChannel,
        /// Mode index.
        mode: usize,
    },
    /// Qubit CPTP Kraus channel on `qubits`.
    QubitChannel {
        /// The qubit Kraus channel.
        channel: Channel,
        /// Target qubit indices.
        qubits: Vec<usize>,
    },
    /// Projective computational-basis (Z) measurement on `qubit`.
    MeasureQubit {
        /// Qubit index.
        qubit: usize,
    },
    /// Destructive photon-number measurement on `mode` (resets mode to vacuum).
    MeasurePhotons {
        /// Mode index.
        mode: usize,
    },
    /// Destructive threshold measurement on `mode` (`0` or `1`, resets mode to vacuum).
    MeasureThreshold {
        /// Mode index.
        mode: usize,
    },
    /// Destructive homodyne measurement of `x̂ cos φ + p̂ sin φ` on `mode`.
    MeasureHomodyne {
        /// Quadrature angle `φ`.
        phi: Arg,
        /// Mode index.
        mode: usize,
    },
}

impl HybridOp {
    fn map_args(&self, f: impl Fn(Arg) -> Arg) -> HybridOp {
        match self {
            HybridOp::QubitP { lam, qubit } => HybridOp::QubitP {
                lam: f(*lam),
                qubit: *qubit,
            },
            HybridOp::QubitRx { theta, qubit } => HybridOp::QubitRx {
                theta: f(*theta),
                qubit: *qubit,
            },
            HybridOp::QubitRy { theta, qubit } => HybridOp::QubitRy {
                theta: f(*theta),
                qubit: *qubit,
            },
            HybridOp::QubitRz { theta, qubit } => HybridOp::QubitRz {
                theta: f(*theta),
                qubit: *qubit,
            },
            HybridOp::Rotation { phi, mode } => HybridOp::Rotation {
                phi: f(*phi),
                mode: *mode,
            },
            HybridOp::Displacement { r, phi, mode } => HybridOp::Displacement {
                r: f(*r),
                phi: f(*phi),
                mode: *mode,
            },
            HybridOp::Squeezing { r, phi, mode } => HybridOp::Squeezing {
                r: f(*r),
                phi: f(*phi),
                mode: *mode,
            },
            HybridOp::QuadraticPhase { s, mode } => HybridOp::QuadraticPhase {
                s: f(*s),
                mode: *mode,
            },
            HybridOp::CubicPhase { gamma, mode } => HybridOp::CubicPhase {
                gamma: f(*gamma),
                mode: *mode,
            },
            HybridOp::Kerr { kappa, mode } => HybridOp::Kerr {
                kappa: f(*kappa),
                mode: *mode,
            },
            HybridOp::BeamSplitter { theta, phi, a, b } => HybridOp::BeamSplitter {
                theta: f(*theta),
                phi: f(*phi),
                a: *a,
                b: *b,
            },
            HybridOp::TwoModeSqueezing { r, phi, a, b } => HybridOp::TwoModeSqueezing {
                r: f(*r),
                phi: f(*phi),
                a: *a,
                b: *b,
            },
            HybridOp::ModeCx { s, a, b } => HybridOp::ModeCx {
                s: f(*s),
                a: *a,
                b: *b,
            },
            HybridOp::ModeCz { s, a, b } => HybridOp::ModeCz {
                s: f(*s),
                a: *a,
                b: *b,
            },
            HybridOp::CrossKerr { kappa, a, b } => HybridOp::CrossKerr {
                kappa: f(*kappa),
                a: *a,
                b: *b,
            },
            HybridOp::ConditionalDisplacement {
                r,
                phi,
                qubit,
                mode,
            } => HybridOp::ConditionalDisplacement {
                r: f(*r),
                phi: f(*phi),
                qubit: *qubit,
                mode: *mode,
            },
            HybridOp::ConditionalRotation { theta, qubit, mode } => HybridOp::ConditionalRotation {
                theta: f(*theta),
                qubit: *qubit,
                mode: *mode,
            },
            HybridOp::ConditionalSqueezing {
                r,
                phi,
                qubit,
                mode,
            } => HybridOp::ConditionalSqueezing {
                r: f(*r),
                phi: f(*phi),
                qubit: *qubit,
                mode: *mode,
            },
            HybridOp::ConditionalBeamSplitter {
                theta,
                phi,
                qubit,
                a,
                b,
            } => HybridOp::ConditionalBeamSplitter {
                theta: f(*theta),
                phi: f(*phi),
                qubit: *qubit,
                a: *a,
                b: *b,
            },
            HybridOp::JaynesCummings {
                theta,
                phi,
                qubit,
                mode,
            } => HybridOp::JaynesCummings {
                theta: f(*theta),
                phi: f(*phi),
                qubit: *qubit,
                mode: *mode,
            },
            HybridOp::AntiJaynesCummings {
                theta,
                phi,
                qubit,
                mode,
            } => HybridOp::AntiJaynesCummings {
                theta: f(*theta),
                phi: f(*phi),
                qubit: *qubit,
                mode: *mode,
            },
            HybridOp::MeasureHomodyne { phi, mode } => HybridOp::MeasureHomodyne {
                phi: f(*phi),
                mode: *mode,
            },
            other => other.clone(),
        }
    }
}

/// A hybrid circuit acting on `n_qubits` qubits and `n_modes` qumodes.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct HybridCircuit {
    n_qubits: usize,
    n_modes: usize,
    mode_inputs: Vec<ModeState>,
    ops: Vec<HybridOp>,
    n_parameters: usize,
    n_results: usize,
}

impl HybridCircuit {
    /// Create a hybrid circuit with `n_qubits` qubits starting in `|0…0⟩` and
    /// `n_modes` qumodes starting in vacuum `|0…0⟩`.
    pub fn new(n_qubits: usize, n_modes: usize) -> Self {
        HybridCircuit {
            n_qubits,
            n_modes,
            mode_inputs: vec![ModeState::Vacuum; n_modes],
            ops: Vec::new(),
            n_parameters: 0,
            n_results: 0,
        }
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// Number of qumodes.
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Number of free circuit parameters.
    pub fn n_parameters(&self) -> usize {
        self.n_parameters
    }

    /// Number of measurement results produced per shot.
    pub fn n_results(&self) -> usize {
        self.n_results
    }

    /// Allocate a new free [`Parameter`] on this circuit.
    pub fn parameter(&mut self) -> Parameter {
        let p = Parameter(self.n_parameters);
        self.n_parameters += 1;
        p
    }

    /// Allocate `n` free [`Parameter`]s on this circuit.
    pub fn parameters(&mut self, n: usize) -> Vec<Parameter> {
        (0..n).map(|_| self.parameter()).collect()
    }

    /// Bind all `n_parameters()` parameters to `values`, returning a new
    /// parameter-free `HybridCircuit`.
    pub fn bind(&self, values: &[f64]) -> Result<HybridCircuit, Error> {
        if values.len() != self.n_parameters {
            return Err(Error::InvalidArgument(format!(
                "expected {} parameter values, got {}",
                self.n_parameters,
                values.len()
            )));
        }
        for (i, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "parameter {i} value {v} is not finite"
                )));
            }
        }
        Ok(HybridCircuit {
            n_qubits: self.n_qubits,
            n_modes: self.n_modes,
            mode_inputs: self.mode_inputs.clone(),
            ops: self
                .ops
                .iter()
                .map(|op| op.map_args(|a| a.bind(values)))
                .collect(),
            n_parameters: 0,
            n_results: self.n_results,
        })
    }

    /// Initial state of each qumode.
    pub fn mode_inputs(&self) -> &[ModeState] {
        &self.mode_inputs
    }

    /// Operations in program order.
    pub fn ops(&self) -> &[HybridOp] {
        &self.ops
    }

    /// Whether the circuit contains any noise channel operations.
    pub fn has_channels(&self) -> bool {
        self.ops.iter().any(|op| {
            matches!(
                op,
                HybridOp::ModeChannel { .. } | HybridOp::QubitChannel { .. }
            )
        })
    }

    /// Whether the circuit has no measurements and no noise channels.
    pub fn is_unitary(&self) -> bool {
        self.n_results == 0 && !self.has_channels()
    }

    fn check_arg(&self, arg: Arg) -> Result<Arg, Error> {
        match arg {
            Arg::Value(v) if !v.is_finite() => Err(Error::InvalidArgument(format!(
                "argument {v} is not finite"
            ))),
            Arg::Parameter {
                parameter,
                scale,
                offset,
            } => {
                if parameter.0 >= self.n_parameters {
                    return Err(Error::InvalidArgument(format!(
                        "parameter index {} out of range ({} parameters)",
                        parameter.0, self.n_parameters
                    )));
                }
                if !scale.is_finite() || !offset.is_finite() {
                    return Err(Error::InvalidArgument(
                        "parameter scale and offset must be finite".into(),
                    ));
                }
                Ok(arg)
            }
            Arg::Result {
                result,
                scale,
                offset,
            } => {
                if result.0 >= self.n_results {
                    return Err(Error::InvalidArgument(format!(
                        "measurement result {} has not been measured yet",
                        result.0
                    )));
                }
                if !scale.is_finite() || !offset.is_finite() {
                    return Err(Error::InvalidArgument(
                        "feed-forward scale and offset must be finite".into(),
                    ));
                }
                Ok(arg)
            }
            Arg::Value(_) => Ok(arg),
        }
    }

    /// Set the initial pure state of qumode `mode`.
    pub fn set_mode_input(&mut self, mode: usize, state: ModeState) -> Result<&mut Self, Error> {
        if mode >= self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "mode {mode} out of range for {} modes",
                self.n_modes
            )));
        }
        state.validate()?;
        if !state.is_pure() {
            return Err(Error::InvalidArgument(
                "HybridCircuit supports pure qumode inputs".into(),
            ));
        }
        self.mode_inputs[mode] = state;
        Ok(self)
    }

    fn check_q(&self, q: usize) -> Result<(), Error> {
        if q < self.n_qubits {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "qubit {q} out of range for {} qubits",
                self.n_qubits
            )))
        }
    }

    fn check_q_pair(&self, a: usize, b: usize) -> Result<(), Error> {
        self.check_q(a)?;
        self.check_q(b)?;
        if a == b {
            return Err(Error::InvalidArgument(format!(
                "qubit {a} used more than once"
            )));
        }
        Ok(())
    }

    fn check_m(&self, m: usize) -> Result<(), Error> {
        if m < self.n_modes {
            Ok(())
        } else {
            Err(Error::InvalidArgument(format!(
                "mode {m} out of range for {} modes",
                self.n_modes
            )))
        }
    }

    fn check_m_pair(&self, a: usize, b: usize) -> Result<(), Error> {
        self.check_m(a)?;
        self.check_m(b)?;
        if a == b {
            return Err(Error::InvalidArgument(format!(
                "mode {a} used more than once"
            )));
        }
        Ok(())
    }

    // --- Qubit gates ---

    /// Hadamard `H` on `qubit`.
    pub fn h(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let s = C64::new(FRAC_1_SQRT_2, 0.0);
        self.ops.push(HybridOp::Qubit1 {
            qubit,
            u: [[s, s], [s, -s]],
        });
        Ok(self)
    }

    /// Pauli `X` on `qubit`.
    pub fn x(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let z = C64::new(0.0, 0.0);
        let o = C64::new(1.0, 0.0);
        self.ops.push(HybridOp::Qubit1 {
            qubit,
            u: [[z, o], [o, z]],
        });
        Ok(self)
    }

    /// Pauli `Y` on `qubit`.
    pub fn y(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let z = C64::new(0.0, 0.0);
        let i = C64::new(0.0, 1.0);
        self.ops.push(HybridOp::Qubit1 {
            qubit,
            u: [[z, -i], [i, z]],
        });
        Ok(self)
    }

    /// Pauli `Z` on `qubit`.
    pub fn z(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let z = C64::new(0.0, 0.0);
        let o = C64::new(1.0, 0.0);
        self.ops.push(HybridOp::Qubit1 {
            qubit,
            u: [[o, z], [z, -o]],
        });
        Ok(self)
    }

    /// Phase gate `S = diag(1, i)` on `qubit`.
    pub fn s(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.p(std::f64::consts::FRAC_PI_2, qubit)
    }

    /// `S† = diag(1, −i)` on `qubit`.
    pub fn sdg(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.p(-std::f64::consts::FRAC_PI_2, qubit)
    }

    /// `T = diag(1, e^{iπ/4})` on `qubit`.
    pub fn t(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.p(std::f64::consts::FRAC_PI_4, qubit)
    }

    /// `T† = diag(1, e^{−iπ/4})` on `qubit`.
    pub fn tdg(&mut self, qubit: usize) -> Result<&mut Self, Error> {
        self.p(-std::f64::consts::FRAC_PI_4, qubit)
    }

    /// Phase gate `P(λ) = diag(1, e^{iλ})` on `qubit`.
    pub fn p(&mut self, lam: impl Into<Arg>, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let lam = self.check_arg(lam.into())?;
        self.ops.push(HybridOp::QubitP { lam, qubit });
        Ok(self)
    }

    /// `Rx(θ) = exp(−i θ X / 2)` on `qubit`.
    pub fn rx(&mut self, theta: impl Into<Arg>, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let theta = self.check_arg(theta.into())?;
        self.ops.push(HybridOp::QubitRx { theta, qubit });
        Ok(self)
    }

    /// `Ry(θ) = exp(−i θ Y / 2)` on `qubit`.
    pub fn ry(&mut self, theta: impl Into<Arg>, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let theta = self.check_arg(theta.into())?;
        self.ops.push(HybridOp::QubitRy { theta, qubit });
        Ok(self)
    }

    /// `Rz(θ) = exp(−i θ Z / 2)` on `qubit`.
    pub fn rz(&mut self, theta: impl Into<Arg>, qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        let theta = self.check_arg(theta.into())?;
        self.ops.push(HybridOp::QubitRz { theta, qubit });
        Ok(self)
    }

    /// Arbitrary `2 × 2` unitary on `qubit`.
    pub fn qubit_unitary(&mut self, u: [[C64; 2]; 2], qubit: usize) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.ops.push(HybridOp::Qubit1 { qubit, u });
        Ok(self)
    }

    /// Qubit CNOT (`CX`) from `control` to `target`.
    pub fn cx_qubit(&mut self, control: usize, target: usize) -> Result<&mut Self, Error> {
        self.check_q_pair(control, target)?;
        self.ops.push(HybridOp::QubitCx { control, target });
        Ok(self)
    }

    /// Qubit `CZ` on `(a, b)`.
    pub fn cz_qubit(&mut self, a: usize, b: usize) -> Result<&mut Self, Error> {
        self.check_q_pair(a, b)?;
        self.ops.push(HybridOp::QubitCz { a, b });
        Ok(self)
    }

    /// Qubit `SWAP` on `(a, b)`.
    pub fn swap_qubit(&mut self, a: usize, b: usize) -> Result<&mut Self, Error> {
        self.check_q_pair(a, b)?;
        self.ops.push(HybridOp::QubitSwap { a, b });
        Ok(self)
    }

    // --- Qumode gates ---

    /// Qumode rotation `R(φ)` on `mode`.
    pub fn rotation(&mut self, phi: impl Into<Arg>, mode: usize) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::Rotation { phi, mode });
        Ok(self)
    }

    /// Qumode displacement `D(r e^{iφ})` on `mode`.
    pub fn displace(
        &mut self,
        r: impl Into<Arg>,
        phi: impl Into<Arg>,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        let r = self.check_arg(r.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::Displacement { r, phi, mode });
        Ok(self)
    }

    /// Qumode squeezing `S(r e^{iφ})` on `mode`.
    pub fn squeeze(
        &mut self,
        r: impl Into<Arg>,
        phi: impl Into<Arg>,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        let r = self.check_arg(r.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::Squeezing { r, phi, mode });
        Ok(self)
    }

    /// Qumode quadratic phase `P(s)` on `mode`.
    pub fn quadratic_phase(&mut self, s: impl Into<Arg>, mode: usize) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        let s = self.check_arg(s.into())?;
        self.ops.push(HybridOp::QuadraticPhase { s, mode });
        Ok(self)
    }

    /// Qumode cubic phase `V(γ)` on `mode`.
    pub fn cubic_phase(&mut self, gamma: impl Into<Arg>, mode: usize) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        let gamma = self.check_arg(gamma.into())?;
        self.ops.push(HybridOp::CubicPhase { gamma, mode });
        Ok(self)
    }

    /// Qumode Kerr `K(κ)` on `mode`.
    pub fn kerr(&mut self, kappa: impl Into<Arg>, mode: usize) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        let kappa = self.check_arg(kappa.into())?;
        self.ops.push(HybridOp::Kerr { kappa, mode });
        Ok(self)
    }

    /// Selective Number-dependent Arbitrary Phase `SNAP(phases)` on `mode`.
    pub fn snap(&mut self, phases: Vec<f64>, mode: usize) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        self.ops.push(HybridOp::Snap { phases, mode });
        Ok(self)
    }

    /// Beam splitter `BS(θ, φ)` on modes `(a, b)`.
    pub fn beam_splitter(
        &mut self,
        theta: impl Into<Arg>,
        phi: impl Into<Arg>,
        a: usize,
        b: usize,
    ) -> Result<&mut Self, Error> {
        self.check_m_pair(a, b)?;
        let theta = self.check_arg(theta.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::BeamSplitter { theta, phi, a, b });
        Ok(self)
    }

    /// Two-mode squeezing `S₂(r e^{iφ})` on modes `(a, b)`.
    pub fn two_mode_squeeze(
        &mut self,
        r: impl Into<Arg>,
        phi: impl Into<Arg>,
        a: usize,
        b: usize,
    ) -> Result<&mut Self, Error> {
        self.check_m_pair(a, b)?;
        let r = self.check_arg(r.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::TwoModeSqueezing { r, phi, a, b });
        Ok(self)
    }

    /// Two-mode `CX(s)` on modes `(a, b)`.
    pub fn cx_mode(&mut self, s: impl Into<Arg>, a: usize, b: usize) -> Result<&mut Self, Error> {
        self.check_m_pair(a, b)?;
        let s = self.check_arg(s.into())?;
        self.ops.push(HybridOp::ModeCx { s, a, b });
        Ok(self)
    }

    /// Two-mode `CZ(s)` on modes `(a, b)`.
    pub fn cz_mode(&mut self, s: impl Into<Arg>, a: usize, b: usize) -> Result<&mut Self, Error> {
        self.check_m_pair(a, b)?;
        let s = self.check_arg(s.into())?;
        self.ops.push(HybridOp::ModeCz { s, a, b });
        Ok(self)
    }

    /// Cross-Kerr `CK(κ)` on modes `(a, b)`.
    pub fn cross_kerr(
        &mut self,
        kappa: impl Into<Arg>,
        a: usize,
        b: usize,
    ) -> Result<&mut Self, Error> {
        self.check_m_pair(a, b)?;
        let kappa = self.check_arg(kappa.into())?;
        self.ops.push(HybridOp::CrossKerr { kappa, a, b });
        Ok(self)
    }

    /// Passive linear-optics unitary `U` on `modes`.
    pub fn passive(&mut self, modes: Vec<usize>, matrix: Vec<C64>) -> Result<&mut Self, Error> {
        let k = modes.len();
        if matrix.len() != k * k {
            return Err(Error::InvalidArgument(format!(
                "passive block on {k} modes needs {} entries, got {}",
                k * k,
                matrix.len()
            )));
        }
        for (i, &m) in modes.iter().enumerate() {
            self.check_m(m)?;
            if modes[..i].contains(&m) {
                return Err(Error::InvalidArgument(format!(
                    "mode {m} used more than once"
                )));
            }
        }
        self.ops.push(HybridOp::Passive { modes, matrix });
        Ok(self)
    }

    // --- Hybrid qubit–qumode gates ---

    /// Conditional displacement `|0⟩⟨0|_q ⊗ D(+r e^{iφ})_m + |1⟩⟨1|_q ⊗ D(−r e^{iφ})_m`.
    pub fn conditional_displace(
        &mut self,
        r: impl Into<Arg>,
        phi: impl Into<Arg>,
        qubit: usize,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m(mode)?;
        let r = self.check_arg(r.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::ConditionalDisplacement {
            r,
            phi,
            qubit,
            mode,
        });
        Ok(self)
    }

    /// Conditional rotation `exp(i θ Z_q n̂_m)`.
    pub fn conditional_rotation(
        &mut self,
        theta: impl Into<Arg>,
        qubit: usize,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m(mode)?;
        let theta = self.check_arg(theta.into())?;
        self.ops
            .push(HybridOp::ConditionalRotation { theta, qubit, mode });
        Ok(self)
    }

    /// Conditional squeezing `|0⟩⟨0|_q ⊗ S(+r e^{iφ})_m + |1⟩⟨1|_q ⊗ S(−r e^{iφ})_m`.
    pub fn conditional_squeeze(
        &mut self,
        r: impl Into<Arg>,
        phi: impl Into<Arg>,
        qubit: usize,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m(mode)?;
        let r = self.check_arg(r.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::ConditionalSqueezing {
            r,
            phi,
            qubit,
            mode,
        });
        Ok(self)
    }

    /// Conditional SNAP `exp(i Z_q Σ_n θ_n |n⟩⟨n|_m)`.
    pub fn conditional_snap(
        &mut self,
        phases: Vec<f64>,
        qubit: usize,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m(mode)?;
        self.ops.push(HybridOp::ConditionalSnap {
            phases,
            qubit,
            mode,
        });
        Ok(self)
    }

    /// Conditional beam splitter `|0⟩⟨0|_q ⊗ BS(+θ, φ)_{a,b} + |1⟩⟨1|_q ⊗ BS(−θ, φ)_{a,b}`.
    pub fn conditional_beam_splitter(
        &mut self,
        theta: impl Into<Arg>,
        phi: impl Into<Arg>,
        qubit: usize,
        a: usize,
        b: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m_pair(a, b)?;
        let theta = self.check_arg(theta.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::ConditionalBeamSplitter {
            theta,
            phi,
            qubit,
            a,
            b,
        });
        Ok(self)
    }

    /// Jaynes–Cummings gate `exp(−i θ (e^{iφ} σ_+ a + e^{-iφ} σ_- a†))`.
    pub fn jaynes_cummings(
        &mut self,
        theta: impl Into<Arg>,
        phi: impl Into<Arg>,
        qubit: usize,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m(mode)?;
        let theta = self.check_arg(theta.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::JaynesCummings {
            theta,
            phi,
            qubit,
            mode,
        });
        Ok(self)
    }

    /// Anti-Jaynes–Cummings gate `exp(−i θ (e^{iφ} σ_+ a† + e^{-iφ} σ_- a))`.
    pub fn anti_jaynes_cummings(
        &mut self,
        theta: impl Into<Arg>,
        phi: impl Into<Arg>,
        qubit: usize,
        mode: usize,
    ) -> Result<&mut Self, Error> {
        self.check_q(qubit)?;
        self.check_m(mode)?;
        let theta = self.check_arg(theta.into())?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::AntiJaynesCummings {
            theta,
            phi,
            qubit,
            mode,
        });
        Ok(self)
    }

    // --- Noise channels ---

    /// Apply a single-mode continuous-variable CPTP [`CvChannel`] on `mode`.
    pub fn apply_channel(&mut self, channel: CvChannel, mode: usize) -> Result<&mut Self, Error> {
        self.check_m(mode)?;
        channel.validate()?;
        self.ops.push(HybridOp::ModeChannel { channel, mode });
        Ok(self)
    }

    /// Apply a qubit CPTP Kraus [`Channel`] on `qubits`.
    pub fn apply_qubit_channel(
        &mut self,
        channel: Channel,
        qubits: Vec<usize>,
    ) -> Result<&mut Self, Error> {
        if qubits.len() != channel.n_qubits() {
            return Err(Error::InvalidArgument(format!(
                "channel acts on {} qubits, got {}",
                channel.n_qubits(),
                qubits.len()
            )));
        }
        for (i, &q) in qubits.iter().enumerate() {
            self.check_q(q)?;
            if qubits[..i].contains(&q) {
                return Err(Error::InvalidArgument(format!(
                    "qubit {q} used more than once"
                )));
            }
        }
        self.ops.push(HybridOp::QubitChannel { channel, qubits });
        Ok(self)
    }

    // --- Measurements ---

    /// Projective computational-basis measurement on `qubit`, returning its
    /// [`Measured`] handle for feed-forward.
    pub fn measure_qubit(&mut self, qubit: usize) -> Result<Measured, Error> {
        self.check_q(qubit)?;
        self.ops.push(HybridOp::MeasureQubit { qubit });
        let slot = Measured(self.n_results);
        self.n_results += 1;
        Ok(slot)
    }

    /// Destructive photon-number measurement on `mode`, returning its
    /// [`Measured`] handle for feed-forward.
    pub fn measure_photons(&mut self, mode: usize) -> Result<Measured, Error> {
        self.check_m(mode)?;
        self.ops.push(HybridOp::MeasurePhotons { mode });
        let slot = Measured(self.n_results);
        self.n_results += 1;
        Ok(slot)
    }

    /// Destructive threshold measurement on `mode`, returning its [`Measured`]
    /// handle for feed-forward.
    pub fn measure_threshold(&mut self, mode: usize) -> Result<Measured, Error> {
        self.check_m(mode)?;
        self.ops.push(HybridOp::MeasureThreshold { mode });
        let slot = Measured(self.n_results);
        self.n_results += 1;
        Ok(slot)
    }

    /// Destructive homodyne measurement of `x̂ cos φ + p̂ sin φ` on `mode`,
    /// returning its [`Measured`] handle for feed-forward.
    pub fn measure_homodyne(
        &mut self,
        phi: impl Into<Arg>,
        mode: usize,
    ) -> Result<Measured, Error> {
        self.check_m(mode)?;
        let phi = self.check_arg(phi.into())?;
        self.ops.push(HybridOp::MeasureHomodyne { phi, mode });
        let slot = Measured(self.n_results);
        self.n_results += 1;
        Ok(slot)
    }
}
