//! Qubit–qumode hybrid (mixed-radix) statevector simulator.
//!
//! Combines `n_qubits` two-level qubits (radix 2, least-significant bits
//! `0..n_qubits`, matching Qiskit / `ketrs::Statevector`) with `n_modes`
//! bosonic qumodes at Fock cutoff `d` (digits `0..n_modes` above the qubit
//! register):
//!
//! `index = qubit_bits + (1 << n_qubits) * Σ_{m} n_m · d^m`.
//!
//! Because qubit indices occupy the contiguous low bits and qumode strides
//! sit above them, every pure-qubit gate runs across contiguous `2^{n_q}`
//! slices, every pure-qumode gate vectorises across `2^{n_q}`, and all
//! native cQED hybrid gates — Jaynes–Cummings, anti-Jaynes–Cummings,
//! conditional displacement, conditional rotation/parity, conditional
//! squeezing, SNAP, conditional SNAP, and conditional beam splitter — run
//! analytically without matrix exponentiation.

mod circuit;
mod kernels;
mod state;

pub use circuit::{HybridCircuit, HybridOp};
pub use state::HybridState;

/// Minimum statevector length to parallelise gate loops across rayon threads.
const PAR_MIN_LEN: usize = 4096;
