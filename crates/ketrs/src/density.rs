//! Mixed states as density matrices, and noise as quantum channels.
//!
//! An `n`-qubit density matrix ρ is stored as a `2n`-qubit statevector
//! `vec(ρ)` with `vec(ρ)[i + 2ⁿ j] = ρᵢⱼ`: row index on qubits `0..n`,
//! column index on `n..2n`. A gate `U` acts as `ρ → UρU†`, which on
//! `vec(ρ)` is `U` on the low qubits and `U*` on the high ones, so circuits
//! run on the statevector engine with all its fusion, tiling and
//! parallelism. A channel with Kraus operators `Kₖ`, `ρ → Σ Kₖ ρ Kₖ†`, is
//! the superoperator `Σ Kₖ ⊗ Kₖ*` on the row and column copies of its
//! qubits. Memory is that of a statevector on twice as many qubits.

use crate::circuit::{Circuit, Operation};
use crate::classical::{Instruction, Piece};
use crate::error::Error;
use crate::fusion::{LocalMatrix, local_matrix_stack};
use crate::gate::Gate;
use crate::observable::{Pauli, PauliString, PauliSum};
use crate::statevector::hamiltonian::{GroupedPauliSum, Imaginary, diagonal_entry};
use crate::statevector::{Statevector, Step};
use crate::trajectory::{self, BitKey, Trajectory};
use num_complex::Complex64 as C64;
use rand::Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Density matrix element count (`dim²`) above which element-wise operations
/// run in parallel.
const DENSITY_PARALLEL_THRESHOLD: usize = 1 << 14;
/// Row count (`dim`) above which `expectation` runs in parallel.
const EXPECTATION_PARALLEL_DIM: usize = 1 << 8;
/// Tile side length for cache-blocked square matrix transposes.
const TRANSPOSE_TILE: usize = 32;

/// A quantum channel on `k` qubits, given by Kraus operators: `ρ → Σ Kᵢ ρ
/// Kᵢ†`, with `Σ Kᵢ† Kᵢ = 1`. Matrices are `2^k × 2^k`, row-major, with
/// basis index bit `b` for the channel's `b`-th qubit (Qiskit's order).
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    n_qubits: usize,
    kraus: Vec<Vec<C64>>,
}

impl Channel {
    /// A channel from its Kraus operators, each a list of rows. Fails
    /// unless they are square, of one power-of-two size, and trace
    /// preserving to `1e-10`.
    pub fn from_kraus(kraus: Vec<Vec<Vec<C64>>>) -> Result<Self, Error> {
        let dim = kraus.first().map_or(0, Vec::len);
        if dim == 0 || !dim.is_power_of_two() {
            return Err(Error::InvalidArgument(
                "Kraus operators must be square with a power-of-two size".into(),
            ));
        }
        let mut flat = Vec::with_capacity(kraus.len());
        for k in &kraus {
            if k.len() != dim || k.iter().any(|row| row.len() != dim) {
                return Err(Error::InvalidArgument(
                    "Kraus operators must all have the same square shape".into(),
                ));
            }
            flat.push(k.iter().flatten().copied().collect::<Vec<_>>());
        }
        // Σ K†K = 1.
        for r in 0..dim {
            for c in 0..dim {
                let sum: C64 = flat
                    .iter()
                    .map(|k| {
                        (0..dim)
                            .map(|m| k[m * dim + r].conj() * k[m * dim + c])
                            .sum::<C64>()
                    })
                    .sum();
                let want = if r == c { ONE } else { ZERO };
                let err = (sum - want).norm();
                if err.is_nan() || err > 1e-10 {
                    return Err(Error::InvalidArgument(
                        "Kraus operators are not trace preserving (Σ K†K ≠ 1)".into(),
                    ));
                }
            }
        }
        Ok(Channel {
            n_qubits: dim.trailing_zeros() as usize,
            kraus: flat,
        })
    }

    /// A mixture of Pauli strings on `n_qubits` qubits: `ρ → Σ pₚ P ρ P`,
    /// with the identity taking the remaining probability.
    pub fn pauli(n_qubits: usize, terms: &[(PauliString, f64)]) -> Result<Self, Error> {
        let total: f64 = terms.iter().map(|(_, p)| p).sum();
        if terms.iter().any(|&(_, p)| p < 0.0) || total > 1.0 + 1e-12 {
            return Err(Error::InvalidArgument(
                "Pauli probabilities must be non-negative and sum to at most 1".into(),
            ));
        }
        let mut kraus = vec![scaled(
            &pauli_matrix(n_qubits, &PauliString::identity()),
            (1.0 - total).max(0.0),
        )];
        for (string, p) in terms {
            if string.min_qubits() > n_qubits {
                return Err(Error::InvalidArgument(format!(
                    "{string:?} is wider than {n_qubits} qubits"
                )));
            }
            kraus.push(scaled(&pauli_matrix(n_qubits, string), *p));
        }
        Ok(Channel { n_qubits, kraus })
    }

    /// Depolarizing noise on `n_qubits` qubits, as in Qiskit Aer's
    /// `depolarizing_error`: `ρ → (1 − p) ρ + p · 1/2ⁿ`, for `p` in `[0, 4ⁿ/(4ⁿ − 1)]`.
    pub fn depolarizing(p: f64, n_qubits: usize) -> Result<Self, Error> {
        let d2 = 1usize << (2 * n_qubits);
        // Every non-identity Pauli with probability p/4ⁿ.
        let each = p / d2 as f64;
        let terms: Vec<(PauliString, f64)> = (1..d2)
            .map(|k| {
                let ops = (0..n_qubits).map(|q| {
                    (
                        q,
                        [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z][k >> (2 * q) & 3],
                    )
                });
                (PauliString::new(ops).expect("distinct qubits"), each)
            })
            .collect();
        Self::pauli(n_qubits, &terms)
    }

    /// Bit flip: X with probability `p`.
    pub fn bit_flip(p: f64) -> Result<Self, Error> {
        Self::pauli(1, &[(PauliString::from_label("X")?, p)])
    }

    /// Phase flip: Z with probability `p`.
    pub fn phase_flip(p: f64) -> Result<Self, Error> {
        Self::pauli(1, &[(PauliString::from_label("Z")?, p)])
    }

    /// Amplitude damping (energy relaxation): `|1⟩` decays to `|0⟩` with
    /// probability `γ`.
    pub fn amplitude_damping(gamma: f64) -> Result<Self, Error> {
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(Error::InvalidArgument(format!(
                "amplitude damping parameter {gamma} must lie in [0, 1]"
            )));
        }
        let c = |x: f64| C64::new(x, 0.0);
        Self::from_kraus(vec![
            vec![vec![ONE, ZERO], vec![ZERO, c((1.0 - gamma).sqrt())]],
            vec![vec![ZERO, c(gamma.sqrt())], vec![ZERO, ZERO]],
        ])
    }

    /// Phase damping (pure dephasing): off-diagonal elements shrink by
    /// `√(1 − λ)`.
    pub fn phase_damping(lambda: f64) -> Result<Self, Error> {
        if !lambda.is_finite() || !(0.0..=1.0).contains(&lambda) {
            return Err(Error::InvalidArgument(format!(
                "phase damping parameter {lambda} must lie in [0, 1]"
            )));
        }
        let c = |x: f64| C64::new(x, 0.0);
        Self::from_kraus(vec![
            vec![vec![ONE, ZERO], vec![ZERO, c((1.0 - lambda).sqrt())]],
            vec![vec![ZERO, ZERO], vec![ZERO, c(lambda.sqrt())]],
        ])
    }

    /// Number of qubits the channel acts on.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// The channel as a mixture of unitaries `(pᵢ, Uᵢ)`, if every Kraus
    /// operator is one scaled (`Kᵢ†Kᵢ = pᵢ·1`), as for Pauli channels.
    /// Terms with `pᵢ = 0` are dropped.
    pub(crate) fn as_mixture(&self) -> Option<Vec<(f64, Vec<C64>)>> {
        let dim = 1 << self.n_qubits;
        let mut terms = Vec::new();
        for k in &self.kraus {
            let p = (0..dim).map(|m| k[m * dim].norm_sqr()).sum::<f64>();
            for r in 0..dim {
                for c in 0..dim {
                    let kk: C64 = (0..dim)
                        .map(|m| k[m * dim + r].conj() * k[m * dim + c])
                        .sum();
                    let want = if r == c { p } else { 0.0 };
                    if (kk - want).norm() > 1e-12 {
                        return None;
                    }
                }
            }
            if p > 1e-15 {
                terms.push((p, scaled(k, 1.0 / p)));
            }
        }
        Some(terms)
    }

    /// If every Kraus operator is proportional to a Pauli string, return the
    /// probability distribution `(p, paulis)` where `paulis[q]` acts on local
    /// qubit `q`. Returns `None` for non-Pauli channels (e.g. amplitude damping).
    pub(crate) fn as_pauli_mixture(&self) -> Option<Vec<(f64, Vec<Pauli>)>> {
        let mixture = self.as_mixture()?;
        let n = self.n_qubits;
        let dim = 1usize << n;
        let mut out = Vec::with_capacity(mixture.len());
        for (p, u) in mixture {
            // Find the unique non-zero entry in column 0 to determine the X mask.
            let mut x_mask = None;
            let mut phase0 = ZERO;
            for r in 0..dim {
                if u[r * dim].norm() > 1e-10 {
                    if x_mask.is_some() {
                        return None;
                    }
                    x_mask = Some(r);
                    phase0 = u[r * dim];
                }
            }
            let x_mask = x_mask?;
            if (phase0.norm() - 1.0).abs() > 1e-10 {
                return None;
            }
            // Determine Z mask from relative signs on basis states `1 << q`.
            let mut z_mask = 0usize;
            for q in 0..n {
                let col = 1usize << q;
                let row = col ^ x_mask;
                let ratio = u[row * dim + col] / phase0;
                if (ratio - ONE).norm() < 1e-10 {
                    // z bit = 0
                } else if (ratio + ONE).norm() < 1e-10 {
                    z_mask |= 1usize << q;
                } else {
                    return None;
                }
            }
            // Verify every matrix entry matches `phase0 * (-1)^|col & z_mask| * delta_{row, col ^ x_mask}`.
            for col in 0..dim {
                let expected_row = col ^ x_mask;
                let sign = if (col & z_mask).count_ones() % 2 == 1 {
                    -phase0
                } else {
                    phase0
                };
                for row in 0..dim {
                    let want = if row == expected_row { sign } else { ZERO };
                    if (u[row * dim + col] - want).norm() > 1e-10 {
                        return None;
                    }
                }
            }
            let paulis = (0..n)
                .map(|q| {
                    let x = (x_mask >> q) & 1 != 0;
                    let z = (z_mask >> q) & 1 != 0;
                    match (x, z) {
                        (false, false) => Pauli::I,
                        (true, false) => Pauli::X,
                        (false, true) => Pauli::Z,
                        (true, true) => Pauli::Y,
                    }
                })
                .collect();
            out.push((p, paulis));
        }
        Some(out)
    }

    /// The Kraus operators, each `2^k × 2^k` row-major.
    pub fn kraus(&self) -> &[Vec<C64>] {
        &self.kraus
    }

    /// `Σ K ⊗ K*` as a `4^k × 4^k` matrix on (row qubits, column qubits),
    /// basis index `r + 2^k c`.
    fn superoperator(&self) -> Vec<C64> {
        let dim = 1 << self.n_qubits;
        let big = dim * dim;
        let mut s = vec![ZERO; big * big];
        for k in &self.kraus {
            for (r_out, c_out, r_in, c_in) in (0..dim).flat_map(|a| {
                (0..dim).flat_map(move |b| {
                    (0..dim).flat_map(move |c| (0..dim).map(move |d| (a, b, c, d)))
                })
            }) {
                s[(r_out + dim * c_out) * big + r_in + dim * c_in] +=
                    k[r_out * dim + r_in] * k[c_out * dim + c_in].conj();
            }
        }
        s
    }
}

fn scaled(m: &[C64], p: f64) -> Vec<C64> {
    m.iter().map(|&x| x * p.sqrt()).collect()
}

/// Out-of-place transpose of a `dim × dim` matrix: `out[r * dim + c] = src[c * dim + r]`.
/// Cache-blocked and parallelised across row stripes for large dimensions.
fn transpose_square(src: &[C64], dim: usize) -> Vec<C64> {
    let mut dst = vec![ZERO; dim * dim];
    if dim <= TRANSPOSE_TILE {
        for r in 0..dim {
            let row = &mut dst[r * dim..(r + 1) * dim];
            for (c, o) in row.iter_mut().enumerate() {
                *o = src[c * dim + r];
            }
        }
        return dst;
    }
    let transpose_stripe = |stripe_idx: usize, stripe: &mut [C64]| {
        let r0 = stripe_idx * TRANSPOSE_TILE;
        let rows = stripe.len() / dim;
        for c0 in (0..dim).step_by(TRANSPOSE_TILE) {
            let cols = (dim - c0).min(TRANSPOSE_TILE);
            for dr in 0..rows {
                let r = r0 + dr;
                let dst_row = &mut stripe[dr * dim + c0..dr * dim + c0 + cols];
                for dc in 0..cols {
                    dst_row[dc] = src[(c0 + dc) * dim + r];
                }
            }
        }
    };
    let stripe_elems = TRANSPOSE_TILE * dim;
    if dim * dim >= DENSITY_PARALLEL_THRESHOLD {
        dst.par_chunks_mut(stripe_elems)
            .enumerate()
            .for_each(|(idx, stripe)| transpose_stripe(idx, stripe));
    } else {
        for (idx, stripe) in dst.chunks_mut(stripe_elems).enumerate() {
            transpose_stripe(idx, stripe);
        }
    }
    dst
}

/// The matrix of `string` on `n_qubits` qubits.
fn pauli_matrix(n_qubits: usize, string: &PauliString) -> Vec<C64> {
    let dim = 1 << n_qubits;
    let m = string.masks();
    let mut out = vec![ZERO; dim * dim];
    for col in 0..dim {
        // P|col⟩ = iⁿʸ (−1)^|col ∧ z| |col ⊕ x⟩.
        let sign = if m.z_sign(col) { -1.0 } else { 1.0 };
        out[(col ^ m.x) * dim + col] = m.y_phase() * sign;
    }
    out
}

/// Noise applied after every gate: `one_qubit` on each qubit of a gate
/// that isn't a two-qubit gate with `two_qubit` set, and `two_qubit` on
/// the pair of a two-qubit gate; and readout error on measurements.
#[derive(Clone, Debug, Default)]
pub struct NoiseModel {
    /// A one-qubit channel after every gate, on each of its qubits.
    pub one_qubit: Option<Channel>,
    /// A two-qubit channel after every two-qubit gate.
    pub two_qubit: Option<Channel>,
    /// `[P(read 1 | 0), P(read 0 | 1)]`: the chance that a measurement
    /// records the wrong bit (the state collapses to the true outcome).
    /// Used by noisy trajectories and noisy density-matrix sampling.
    pub readout: Option<[f64; 2]>,
}

impl NoiseModel {
    /// The channels after `op`, each with the qubits it acts on.
    pub(crate) fn channels_after(&self, op: &Operation) -> Vec<(&Channel, Vec<usize>)> {
        let qubits = op.qubits();
        match (&self.two_qubit, qubits.len()) {
            (Some(channel), 2) => vec![(channel, qubits)],
            _ => match &self.one_qubit {
                Some(channel) => qubits.iter().map(|&q| (channel, vec![q])).collect(),
                None => Vec::new(),
            },
        }
    }

    /// Fail unless the readout probabilities are probabilities.
    pub(crate) fn check(&self) -> Result<(), Error> {
        if let Some(p) = self.readout
            && p.iter().any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(Error::InvalidArgument(format!(
                "readout error probabilities {p:?} must lie in [0, 1]"
            )));
        }
        Ok(())
    }
}

/// A mixed state of `n` qubits as a density matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityMatrix {
    n_qubits: usize,
    /// `vec(ρ)` on `2n` qubits.
    vec: Statevector,
}

impl DensityMatrix {
    /// `|0…0⟩⟨0…0|`.
    ///
    /// # Panics
    /// If `2 * n_qubits >= usize::BITS as usize`.
    pub fn zero(n_qubits: usize) -> Self {
        let doubled = n_qubits
            .checked_mul(2)
            .filter(|&d| d < usize::BITS as usize)
            .expect("density matrix dimension overflows usize");
        DensityMatrix {
            n_qubits,
            vec: Statevector::zero(doubled),
        }
    }

    /// Run a unitary `circuit` starting from `|0…0⟩⟨0…0|`.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, Error> {
        circuit.check_qubit_only("DensityMatrix")?;
        circuit.check_unitary()?;
        let mut dm = DensityMatrix::zero(circuit.n_qubits());
        dm.run(circuit)?;
        Ok(dm)
    }

    /// Run `circuit` with `noise` after every gate, starting from `|0…0⟩⟨0…0|`.
    pub fn from_noisy_circuit(circuit: &Circuit, noise: &NoiseModel) -> Result<Self, Error> {
        circuit.check_qubit_only("DensityMatrix")?;
        circuit.check_unitary()?;
        let mut dm = DensityMatrix::zero(circuit.n_qubits());
        dm.run_noisy(circuit, noise)?;
        Ok(dm)
    }

    /// The pure state `|ψ⟩⟨ψ|`.
    pub fn from_statevector(psi: &Statevector) -> Self {
        let a = psi.amplitudes();
        let dim = a.len();
        let mut amps = vec![ZERO; dim * dim];
        let fill_col = |j: usize, col: &mut [C64]| {
            let aj_conj = a[j].conj();
            for (o, &ai) in col.iter_mut().zip(a) {
                *o = ai * aj_conj;
            }
        };
        if dim * dim >= DENSITY_PARALLEL_THRESHOLD {
            amps.par_chunks_exact_mut(dim)
                .enumerate()
                .for_each(|(j, col)| fill_col(j, col));
        } else {
            for (j, col) in amps.chunks_exact_mut(dim).enumerate() {
                fill_col(j, col);
            }
        }
        DensityMatrix {
            n_qubits: psi.n_qubits(),
            vec: Statevector::from_amplitudes(amps).expect("power of two"),
        }
    }

    /// A density matrix from its elements, row-major (`rho[i·2ⁿ + j] =
    /// ρᵢⱼ`). Not checked for being Hermitian, positive or of unit trace.
    pub fn from_matrix(n_qubits: usize, rho: &[C64]) -> Result<Self, Error> {
        let dim = 1usize << n_qubits;
        if rho.len() != dim * dim {
            return Err(Error::InvalidLength(rho.len()));
        }
        let amps = transpose_square(rho, dim);
        Ok(DensityMatrix {
            n_qubits,
            vec: Statevector::from_amplitudes(amps)?,
        })
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    fn dim(&self) -> usize {
        1 << self.n_qubits
    }

    /// `ρᵢⱼ`.
    pub fn element(&self, i: usize, j: usize) -> C64 {
        self.vec.amplitudes()[i + self.dim() * j]
    }

    /// The matrix, row-major: `out[i·2ⁿ + j] = ρᵢⱼ`.
    pub fn to_matrix(&self) -> Vec<C64> {
        transpose_square(self.vec.amplitudes(), self.dim())
    }

    /// `Tr ρ`.
    pub fn trace(&self) -> f64 {
        (0..self.dim()).map(|i| self.element(i, i).re).sum()
    }

    /// `Tr ρ²`: 1 for pure states, `1/2ⁿ` for the maximally mixed one.
    pub fn purity(&self) -> f64 {
        self.vec.norm_sqr()
    }

    /// Measurement probability of each basis state: the diagonal.
    pub fn probabilities(&self) -> Vec<f64> {
        (0..self.dim()).map(|i| self.element(i, i).re).collect()
    }

    /// `⟨ψ|ρ|ψ⟩`, the fidelity with a pure state.
    pub fn fidelity(&self, psi: &Statevector) -> Result<f64, Error> {
        if psi.n_qubits() != self.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits,
                found: psi.n_qubits(),
            });
        }
        let a = psi.amplitudes();
        let dim = self.dim();
        let amps = self.vec.amplitudes();
        let col_contrib = |j: usize, col: &[C64]| -> f64 {
            let mut acc = ZERO;
            for (&ai, &rij) in a.iter().zip(col) {
                acc += ai.conj() * rij;
            }
            (acc * a[j]).re
        };
        let sum: f64 = if dim * dim >= DENSITY_PARALLEL_THRESHOLD {
            let parts: Vec<f64> = amps
                .par_chunks_exact(dim)
                .enumerate()
                .map(|(j, col)| col_contrib(j, col))
                .collect();
            parts.into_iter().sum()
        } else {
            amps.chunks_exact(dim)
                .enumerate()
                .map(|(j, col)| col_contrib(j, col))
                .sum()
        };
        Ok(sum)
    }

    /// `Tr(ρH)` for a Hermitian `observable`.
    pub fn expectation(&self, observable: &PauliSum) -> Result<f64, Error> {
        let grouped = GroupedPauliSum::<C64>::new(observable, self.n_qubits, Imaginary::Reject)?;
        let amps = self.vec.amplitudes();
        let dim = self.dim();
        // Tr(ρP) = Σₖ c(k) ρ_{k, k⊕x}, with P|k⟩ = c(k)|k ⊕ x⟩.
        let row_term = |k: usize| -> f64 {
            let d = diagonal_entry(&grouped.diagonal, k);
            let mut acc = amps[k + dim * k] * d;
            for g in &grouped.groups {
                acc += g.coefficient(k) * amps[k + dim * (k ^ g.x)];
            }
            acc.re
        };
        let sum: f64 = if dim >= EXPECTATION_PARALLEL_DIM {
            const CHUNK: usize = 64;
            let n_chunks = dim.div_ceil(CHUNK);
            let parts: Vec<f64> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let start = c * CHUNK;
                    let end = (start + CHUNK).min(dim);
                    (start..end).map(row_term).sum::<f64>()
                })
                .collect();
            parts.into_iter().sum()
        } else {
            (0..dim).map(row_term).sum()
        };
        Ok(sum)
    }

    /// `Tr(ρHᵢ)` for every observable in `observables`.
    pub fn expectations(&self, observables: &[PauliSum]) -> Result<Vec<f64>, Error> {
        observables
            .iter()
            .map(|obs| self.expectation(obs))
            .collect()
    }

    /// Draw `shots` basis-state indices from the diagonal.
    pub fn sample(&self, shots: usize, rng: &mut impl Rng) -> Vec<usize> {
        if shots == 0 {
            return Vec::new();
        }
        let cumulative: Vec<f64> = self
            .probabilities()
            .iter()
            .scan(0.0, |acc, p| {
                *acc += p.max(0.0);
                Some(*acc)
            })
            .collect();
        let Some(&total) = cumulative.last() else {
            return Vec::new();
        };
        (0..shots)
            .map(|_| {
                let r = rng.random::<f64>() * total;
                cumulative
                    .partition_point(|&c| c <= r)
                    .min(cumulative.len() - 1)
            })
            .collect()
    }

    /// As [`sample`](Self::sample), tallied into bitstring counts (`qubit 0` rightmost).
    pub fn sample_counts(&self, shots: usize, rng: &mut impl Rng) -> BTreeMap<String, usize> {
        let n = self.n_qubits;
        let mut raw = BTreeMap::new();
        for index in self.sample(shots, rng) {
            *raw.entry(index).or_insert(0) += 1;
        }
        raw.into_iter()
            .map(|(index, count)| (format!("{index:0n$b}"), count))
            .collect()
    }

    /// Weights `(weight_of_1, total_weight)` for measuring `qubit`.
    fn qubit_weights(&self, qubit: usize) -> Result<(f64, f64), Error> {
        if qubit >= self.n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit,
                n_qubits: self.n_qubits,
            });
        }
        let dim = self.dim();
        let bit = 1usize << qubit;
        let (mut one, mut total) = (0.0, 0.0);
        for i in 0..dim {
            let p = self.element(i, i).re.max(0.0);
            total += p;
            if i & bit != 0 {
                one += p;
            }
        }
        Ok((one, total))
    }

    /// Project `ρ → P_b ρ P_b / Tr(P_b ρ)` for `qubit` and `outcome`.
    fn collapse(&mut self, qubit: usize, outcome: bool, (one, total): (f64, f64)) {
        let dim = self.dim();
        let bit = 1usize << qubit;
        let prob = if outcome { one } else { total - one };
        let inv = if prob > 0.0 { 1.0 / prob } else { 0.0 };
        let amps = self.vec.amplitudes_mut();
        for j in 0..dim {
            let j_match = (j & bit != 0) == outcome;
            let col = &mut amps[j * dim..(j + 1) * dim];
            if !j_match {
                col.fill(ZERO);
            } else {
                for (i, v) in col.iter_mut().enumerate() {
                    if (i & bit != 0) == outcome {
                        *v *= inv;
                    } else {
                        *v = ZERO;
                    }
                }
            }
        }
    }

    /// Probability that measuring `qubit` gives 1.
    pub fn probability_one(&self, qubit: usize) -> Result<f64, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        Ok(if total > 0.0 { one / total } else { 0.0 })
    }

    /// Measure `qubit` in the computational basis, collapsing `ρ`.
    pub fn measure(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<bool, Error> {
        let weights = self.qubit_weights(qubit)?;
        let outcome = rng.random::<f64>() * weights.1 < weights.0;
        self.collapse(qubit, outcome, weights);
        Ok(outcome)
    }

    /// Measure `qubit` and reset it to `|0⟩⟨0|`.
    pub fn reset(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<(), Error> {
        if self.measure(qubit, rng)? {
            let mut flip = Circuit::new(self.n_qubits);
            flip.x(qubit);
            self.run(&flip)?;
        }
        Ok(())
    }

    /// Run a circuit (which may include measurements, resets, and classical
    /// control flow) following one random history, optionally with `noise`.
    /// Returns the final classical bits.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        noise: Option<&NoiseModel>,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        circuit.check_qubit_only("DensityMatrix")?;
        match noise {
            None => trajectory::run_trajectory(self, circuit, rng),
            Some(noise) => {
                noise.check()?;
                let mut noisy = NoisyDensityMatrixReadout {
                    state: std::mem::replace(self, DensityMatrix::zero(0)),
                    noise,
                };
                let res = trajectory::run_trajectory(&mut noisy, circuit, rng);
                *self = noisy.state;
                res
            }
        }
    }

    /// Run `circuit` from this density matrix `shots` times, returning
    /// bitstring counts (`bit 0` rightmost) for any number of classical bits.
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        circuit.check_qubit_only("DensityMatrix")?;
        trajectory::sample_circuit(self, circuit, shots, rng)
    }

    /// Run `circuit` from this density matrix `shots` times with `noise`
    /// (including readout error), returning bitstring counts (`bit 0` rightmost)
    /// for any number of classical bits.
    pub fn sample_noisy(
        &self,
        circuit: &Circuit,
        noise: &NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        circuit.check_qubit_only("DensityMatrix")?;
        noise.check()?;
        if noise.readout.is_none() {
            let noisy = NoisyDensityMatrix {
                state: self.clone(),
                noise,
            };
            return trajectory::sample_circuit(&noisy, circuit, shots, rng);
        }
        // Fast path for static circuits (gates followed only by terminal
        // measurements/assignments): evolve `ρ` once, then sample + apply readout flips.
        let pieces = circuit.pieces();
        let (leading_gates, tail_pieces) = match pieces.first() {
            Some(Piece::Gates(g)) => (Some(g), &pieces[1..]),
            _ => (None, pieces.as_slice()),
        };
        let is_tail_only = tail_pieces.iter().all(|p| {
            matches!(
                p,
                Piece::Instruction(Instruction::Measure { .. } | Instruction::Assign { .. })
            )
        });
        if is_tail_only {
            if circuit.n_qubits() != self.n_qubits {
                return Err(Error::QubitCountMismatch {
                    expected: self.n_qubits,
                    found: circuit.n_qubits(),
                });
            }
            if circuit.n_parameters() > 0 {
                return Err(Error::InvalidArgument(format!(
                    "circuit has {} unbound parameters; call bind first",
                    circuit.n_parameters()
                )));
            }
            let mut rho = self.clone();
            if let Some(gates) = leading_gates {
                rho.run_noisy(gates, noise)?;
            }
            let [p10, p01] = noise.readout.unwrap();
            let n_clbits = circuit.n_clbits();
            let samples = rho.sample(shots, rng);
            let mut clbits = vec![false; n_clbits];
            let mut key_counts: BTreeMap<BitKey, usize> = BTreeMap::new();
            for basis in samples {
                clbits.fill(false);
                for piece in tail_pieces {
                    match piece {
                        Piece::Instruction(Instruction::Measure { qubit, clbit }) => {
                            let mut bit = (basis >> *qubit) & 1 != 0;
                            let flip = if bit { p01 } else { p10 };
                            if flip > 0.0 && rng.random::<f64>() < flip {
                                bit = !bit;
                            }
                            clbits[*clbit] = bit;
                        }
                        Piece::Instruction(Instruction::Assign { clbit, value }) => {
                            clbits[*clbit] = value.holds(&clbits);
                        }
                        _ => unreachable!(),
                    }
                }
                *key_counts.entry(BitKey::from_clbits(&clbits)).or_insert(0) += 1;
            }
            return Ok(key_counts
                .into_iter()
                .map(|(k, v)| (k.to_bitstring(n_clbits), v))
                .collect());
        }
        // Dynamic circuit with readout error: run per-shot noisy trajectories on ρ.
        let noisy = NoisyDensityMatrixReadout {
            state: self.clone(),
            noise,
        };
        trajectory::sample_circuit(&noisy, circuit, shots, rng)
    }

    /// Apply every gate of `circuit` (unitary, bound, of the same width):
    /// `ρ → UρU†`.
    pub fn run(&mut self, circuit: &Circuit) -> Result<(), Error> {
        self.check(circuit)?;
        let mut doubled = Circuit::new(2 * self.n_qubits);
        for op in circuit.ops() {
            if let Operation::Repeat { body, count } = op {
                let mut inner = Circuit::new(2 * self.n_qubits);
                push_doubled_ops(&mut inner, body, self.n_qubits)?;
                doubled.push(Operation::Repeat {
                    body: std::sync::Arc::new(inner),
                    count: *count,
                })?;
            } else {
                doubled.push(op.clone())?;
                doubled.push(conjugate(op, self.n_qubits))?;
            }
        }
        self.vec.run(&doubled)
    }

    /// Run `circuit` with `noise` after every gate. A gate on one or two
    /// qubits and its noise are applied together, as one superoperator.
    pub fn run_noisy(&mut self, circuit: &Circuit, noise: &NoiseModel) -> Result<(), Error> {
        self.check(circuit)?;
        let n = self.n_qubits;
        let mut steps = Vec::new();
        for op in circuit.ops() {
            if let Operation::Repeat { body, count } = op {
                if !steps.is_empty() {
                    self.vec.apply_steps(&steps)?;
                    steps.clear();
                }
                for _ in 0..*count {
                    self.run_noisy(body, noise)?;
                }
                continue;
            }
            let channels = noise.channels_after(op);
            match local_matrix_stack(op) {
                Some(LocalMatrix::One(q, u)) if !channels.is_empty() => {
                    let flat = [u[0][0], u[0][1], u[1][0], u[1][1]];
                    steps.push(superoperator_step(
                        &noisy_gate(&flat, &[q], &channels),
                        &[q],
                        n,
                    ));
                }
                Some(LocalMatrix::Two(local, u)) if !channels.is_empty() => {
                    let flat: [C64; 16] = std::array::from_fn(|idx| u[idx / 4][idx % 4]);
                    steps.push(superoperator_step(
                        &noisy_gate(&flat, &local, &channels),
                        &local,
                        n,
                    ));
                }
                _ => {
                    steps.push(Step::Gate(Box::new(op.clone())));
                    steps.push(Step::Gate(Box::new(conjugate(op, n))));
                    for (channel, on) in channels {
                        steps.push(superoperator_step(channel, &on, n));
                    }
                }
            }
        }
        self.vec.apply_steps(&steps)
    }

    /// Apply `channel` to `qubits` (as many as it acts on, distinct).
    pub fn apply_channel(&mut self, channel: &Channel, qubits: &[usize]) -> Result<(), Error> {
        if qubits.len() != channel.n_qubits {
            return Err(Error::InvalidArgument(format!(
                "a {}-qubit channel applied to {} qubits",
                channel.n_qubits,
                qubits.len()
            )));
        }
        for (k, &q) in qubits.iter().enumerate() {
            if q >= self.n_qubits {
                return Err(Error::QubitOutOfRange {
                    qubit: q,
                    n_qubits: self.n_qubits,
                });
            }
            if qubits[..k].contains(&q) {
                return Err(Error::DuplicateQubit(q));
            }
        }
        let step = superoperator_step(channel, qubits, self.n_qubits);
        self.vec.apply_steps(&[step])
    }

    fn check(&self, circuit: &Circuit) -> Result<(), Error> {
        circuit.check_qubit_only("DensityMatrix")?;
        circuit.check_unitary()?;
        if circuit.n_qubits() != self.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits,
                found: circuit.n_qubits(),
            });
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        Ok(())
    }
}

/// `channel` on `qubits` of an `n`-qubit density matrix: its superoperator
/// on the row copies of the qubits, then the column copies.
fn superoperator_step(channel: &Channel, qubits: &[usize], n: usize) -> Step {
    Step::Matrix {
        qubits: qubits
            .iter()
            .copied()
            .chain(qubits.iter().map(|q| q + n))
            .collect(),
        matrix: channel.superoperator(),
    }
}

/// The gate `u` on `qubits` followed by `channels` (each on some of those
/// qubits), as one channel on `qubits`: Kraus operators `Kₙ ⋯ K₁ u` for
/// every choice of one Kraus operator per channel.
fn noisy_gate(u: &[C64], qubits: &[usize], channels: &[(&Channel, Vec<usize>)]) -> Channel {
    let dim = 1 << qubits.len();
    let mut kraus: Vec<Vec<C64>> = vec![u.to_vec()];
    for (channel, on) in channels {
        // Positions of the channel's qubits among the gate's.
        let bits: Vec<usize> = on
            .iter()
            .map(|q| {
                qubits
                    .iter()
                    .position(|g| g == q)
                    .expect("noise on the gate's qubits")
            })
            .collect();
        let local = |i: usize| {
            bits.iter()
                .enumerate()
                .fold(0, |acc, (b, &p)| acc | (i >> p & 1) << b)
        };
        let rest = |i: usize| bits.iter().fold(i, |acc, &p| acc & !(1 << p));
        let mut next = Vec::with_capacity(kraus.len() * channel.kraus.len());
        for k in channel.kraus() {
            let small = 1 << on.len();
            for before in &kraus {
                // (K on `on`, identity elsewhere) · before.
                let mut product = vec![ZERO; dim * dim];
                for r in 0..dim {
                    for m in 0..dim {
                        if rest(r) != rest(m) {
                            continue;
                        }
                        let entry = k[local(r) * small + local(m)];
                        if entry == ZERO {
                            continue;
                        }
                        for c in 0..dim {
                            product[r * dim + c] += entry * before[m * dim + c];
                        }
                    }
                }
                next.push(product);
            }
        }
        kraus = next;
    }
    Channel {
        n_qubits: qubits.len(),
        kraus,
    }
}

/// `op*` on the qubits `shift` higher: `U*` for the column side of `UρU†`.
fn conjugate(op: &Operation, shift: usize) -> Operation {
    let conj2 = |m: [[C64; 2]; 2]| m.map(|row| row.map(|x| x.conj()));
    match op {
        Operation::Gate { gate, target } => Operation::Gate {
            gate: Gate::Unitary(conj2(gate.matrix())),
            target: target + shift,
        },
        Operation::Controlled {
            gate,
            control,
            target,
        } => Operation::Controlled {
            gate: Gate::Unitary(conj2(gate.matrix())),
            control: control + shift,
            target: target + shift,
        },
        Operation::Swap(a, b) => Operation::Swap(a + shift, b + shift),
        Operation::MultiControlled {
            gate,
            controls,
            target,
        } => Operation::MultiControlled {
            gate: Gate::Unitary(conj2(gate.matrix())),
            controls: controls.iter().map(|c| c + shift).collect(),
            target: target + shift,
        },
        Operation::ControlledSwap { controls, a, b } => Operation::ControlledSwap {
            controls: controls.iter().map(|c| c + shift).collect(),
            a: a + shift,
            b: b + shift,
        },
        Operation::Unitary2 { matrix, qubits } => Operation::Unitary2 {
            matrix: Box::new(matrix.map(|row| row.map(|x| x.conj()))),
            qubits: [qubits[0] + shift, qubits[1] + shift],
        },
        Operation::PauliRotation { pauli, theta } => {
            // (e^{-iθP/2})* = e^{iθP*/2}, and P* = (−1)^{#Y} P.
            let n_y = pauli.ops().iter().filter(|&&(_, p)| p == Pauli::Y).count();
            let shifted = PauliString::new(pauli.ops().iter().map(|&(q, p)| (q + shift, p)))
                .expect("distinct qubits");
            Operation::PauliRotation {
                pauli: shifted,
                theta: if n_y % 2 == 1 { *theta } else { -*theta },
            }
        }
        Operation::QuditUnitary1 { .. }
        | Operation::QuditUnitary2 { .. }
        | Operation::QuditRotation { .. }
        | Operation::Evolve { .. }
        | Operation::Repeat { .. } => {
            unreachable!("rejected by check_qubit_only or handled via push_doubled_ops")
        }
    }
}

fn push_doubled_ops(doubled: &mut Circuit, circuit: &Circuit, n: usize) -> Result<(), Error> {
    for op in circuit.ops() {
        if let Operation::Repeat { body, count } = op {
            let mut inner = Circuit::new(2 * n);
            push_doubled_ops(&mut inner, body, n)?;
            doubled.push(Operation::Repeat {
                body: std::sync::Arc::new(inner),
                count: *count,
            })?;
        } else {
            doubled.push(op.clone())?;
            doubled.push(conjugate(op, n))?;
        }
    }
    Ok(())
}

impl Trajectory for DensityMatrix {
    fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    fn state_bytes(&self) -> usize {
        self.vec
            .amplitudes()
            .len()
            .saturating_mul(std::mem::size_of::<C64>())
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.run(gates)
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        DensityMatrix::qubit_weights(self, qubit)
    }

    fn collapse(&mut self, qubit: usize, outcome: bool, weights: (f64, f64)) -> Result<(), Error> {
        if qubit >= self.n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit,
                n_qubits: self.n_qubits,
            });
        }
        DensityMatrix::collapse(self, qubit, outcome, weights);
        Ok(())
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        for &q in qubits {
            if q >= self.n_qubits {
                return Err(Error::QubitOutOfRange {
                    qubit: q,
                    n_qubits: self.n_qubits,
                });
            }
        }
        Ok(self
            .sample(shots, rng)
            .into_iter()
            .map(|basis| {
                qubits
                    .iter()
                    .enumerate()
                    .fold(0u64, |acc, (k, &q)| acc | (((basis >> q) as u64 & 1) << k))
            })
            .collect())
    }
}

/// Deterministic noisy density-matrix evolution (no readout flips), so
/// `sample_circuit` shares every distinct measurement history once.
#[derive(Clone)]
struct NoisyDensityMatrix<'a> {
    state: DensityMatrix,
    noise: &'a NoiseModel,
}

impl Trajectory for NoisyDensityMatrix<'_> {
    const DETERMINISTIC: bool = true;

    fn n_qubits(&self) -> usize {
        self.state.n_qubits
    }

    fn state_bytes(&self) -> usize {
        self.state.state_bytes()
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.state.run_noisy(gates, self.noise)
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.state.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        self.state.qubit_weights(qubit)
    }

    fn collapse(&mut self, qubit: usize, outcome: bool, weights: (f64, f64)) -> Result<(), Error> {
        Trajectory::collapse(&mut self.state, qubit, outcome, weights)
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        Trajectory::sample_qubits(&mut self.state, shots, qubits, rng)
    }
}

/// Per-shot noisy density-matrix trajectory for dynamic circuits with readout error.
#[derive(Clone)]
struct NoisyDensityMatrixReadout<'a> {
    state: DensityMatrix,
    noise: &'a NoiseModel,
}

impl Trajectory for NoisyDensityMatrixReadout<'_> {
    const DETERMINISTIC: bool = false;

    fn n_qubits(&self) -> usize {
        self.state.n_qubits
    }

    fn state_bytes(&self) -> usize {
        self.state.state_bytes()
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.state.run_noisy(gates, self.noise)
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.state.measure(qubit, rng)
    }

    fn record<R: Rng>(&self, outcome: bool, rng: &mut R) -> bool {
        match self.noise.readout {
            Some(p) if rng.random::<f64>() < p[outcome as usize] => !outcome,
            _ => outcome,
        }
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        self.state.qubit_weights(qubit)
    }

    fn collapse(&mut self, qubit: usize, outcome: bool, weights: (f64, f64)) -> Result<(), Error> {
        Trajectory::collapse(&mut self.state, qubit, outcome, weights)
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        Trajectory::sample_qubits(&mut self.state, shots, qubits, rng)
    }
}
