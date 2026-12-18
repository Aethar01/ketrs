//! Quantum computer simulation backend.
//!
//! Qubit ordering follows Qiskit: qubit 0 is the least significant bit of a
//! basis-state index, so on three qubits `|q2 q1 q0⟩ = |001⟩` is index 1.
//!
//! ## Architecture
//!
//! Write a circuit once and choose the simulation engine that fits your regime:
//!
//! - **Discrete circuits ([`Circuit`]):** default qubits (`d = 2`) or mixed
//!   local dimensions (`dims = [d_0, d_1, …]`).
//!   - Qubit SIMD/GPU engines: [`Statevector`], [`RealStatevector`],
//!     [`Statevector32`], [`RealStatevector32`], `GpuStatevector` (`gpu`
//!     feature), [`SectorStatevector`], [`DensityMatrix`], [`Mps`], and
//!     [`PeriodicMps`].
//!   - Native mixed-dimension engines: [`QuditStatevector`] and [`QuditMps`]
//!     with physics-agnostic [`Operator`] and sparse [`QuditMpo`]; lower any
//!     mixed-dimension circuit to pure qubits with [`Circuit::to_qubit_circuit`].
//! - **Continuous-variable circuits ([`cv::ModeCircuit`], ħ = 2):** run
//!   automatically through [`cv::run_cv`] / [`cv::sample_cv`] (backed by
//!   [`cv::plan_circuit`]), or pick an engine directly ([`cv::GaussianState`],
//!   [`cv::GaussianMixture`], [`cv::FixedNFockState`], [`cv::FockState`],
//!   [`cv::FockDensityMatrix`], [`cv::BosonicMps`], [`cv::WindowSampler`],
//!   `cv::GpuFockState`).
//! - **Qubit–qumode hybrids ([`cv::HybridCircuit`], [`cv::HybridState`]):**
//!   mixed-radix `2^{n_q} · d^{n_m}` statevectors with parameters, feed-forward,
//!   CPTP noise channels, and zero-copy conversion to [`QuditStatevector`].
//!
//! ```
//! use ketrs::{Circuit, Statevector};
//!
//! let mut bell = Circuit::new(2);
//! bell.h(0).cx(0, 1);
//!
//! let state = Statevector::from_circuit(&bell);
//! let probs = state.probabilities();
//! assert!((probs[0] - 0.5).abs() < 1e-12);
//! assert!((probs[3] - 0.5).abs() < 1e-12);
//! ```

pub mod circuit;
pub mod classical;
pub mod cv;
pub mod density;
mod error;
pub mod estimate;
mod fusion;
pub mod gate;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod library;
pub mod mps;
pub mod observable;
pub mod operator;
pub mod optimize;
pub mod parameter;
pub mod qasm;
pub mod scalar;
pub mod sector;
pub mod sparse;
pub mod stabilizer;
pub mod statevector;
mod trajectory;
mod util;

pub use circuit::{Circuit, Operation, QuditRotationKind};
pub use classical::{BinaryOp, Condition, Expr, Instruction};
pub use density::{Channel, DensityMatrix, NoiseModel};
pub use error::Error;
pub use estimate::ResourceEstimate;
pub use gate::Gate;
#[cfg(feature = "gpu")]
pub use gpu::{GpuContext, GpuPrecision, GpuStatevector};
pub use mps::{
    Charge, DmrgOptions, DmrgResult, LocalChain, Mps, MpsOptions, PeriodicMps, QuditDmrgOptions,
    QuditDmrgResult, QuditMpo, QuditMpoDenseSite, QuditMpoEntry, QuditMpoRealSite, QuditMps,
    QuditMpsRealSite, QuditMpsSite, QuditStatevector, QuditTdvpOptions, QuditTdvpStepOptions,
};
pub use num_complex::{Complex32, Complex64};
pub use observable::{Pauli, PauliString, PauliSum};
pub use operator::{Encoding, Operator};
pub use optimize::{Basis, OptimizationLevel, OptimizeOptions};
pub use parameter::{Angle, Parameter};
pub use scalar::{ComplexScalar, Scalar};
pub use sector::{
    RealSectorStatevector, RealSectorStatevector32, SectorBasis, SectorState, SectorStatevector,
    SectorStatevector32,
};
pub use sparse::SparseOperator;
pub use stabilizer::StabilizerState;
pub use statevector::{DenseState, RealStatevector, RealStatevector32, Statevector, Statevector32};
