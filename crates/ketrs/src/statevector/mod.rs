//! Dense statevector simulation.
//!
//! Stores all `2ⁿ` amplitudes. [`Statevector`] uses complex amplitudes
//! (16 bytes each, so 28 qubits needs 4 GiB); [`RealStatevector`] uses `f64`
//! at half the memory and time for circuits whose gates are all real.

pub(crate) mod eigen;
pub(crate) mod evolve;
pub(crate) mod gradient;
pub(crate) mod hamiltonian;
pub(crate) mod kernels;
pub(crate) mod krylov;
mod measure;
pub(crate) mod noise;
pub(crate) mod shots;
mod sparse;

pub use eigen::{EigenOptions, Eigenstate};

use crate::circuit::{Circuit, Operation};
use crate::error::Error;
use crate::scalar::Scalar;
use kernels::{PairOp, Prepared, QuadOp};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::borrow::Cow;

/// Circuits are partly fused (see [`Circuit::fused_where`]) before running
/// on states at least this large. Below it the state fits in cache and the
/// specialised kernels beat fused generic matrices.
const FUSION_MIN_QUBITS: usize = 16;

/// Whether to fuse circuits on `n_qubits`. From `GATHER_MIN_QUBITS`, tiles
/// take gates on any few qubits, so fusing saves no passes over memory,
/// and it hides diagonal gates, which tiles take on any qubits.
fn fuses(n_qubits: usize) -> bool {
    (FUSION_MIN_QUBITS..kernels::GATHER_MIN_QUBITS).contains(&n_qubits)
}

/// A pure state on `n` qubits, stored as `2ⁿ` amplitudes of type `T`.
///
/// Usually named through [`Statevector`] or [`RealStatevector`].
#[derive(Clone, Debug, PartialEq)]
pub struct DenseState<T: Scalar> {
    n_qubits: usize,
    amps: Vec<T>,
}

/// A step for [`DenseState::apply_steps`].
pub(crate) enum Step {
    /// A gate.
    Gate(Box<Operation>),
    /// Any `2^m × 2^m` row-major matrix on `qubits`, basis bit `k` for
    /// `qubits[k]`.
    Matrix {
        qubits: Vec<usize>,
        matrix: Vec<C64>,
    },
}

/// A statevector with complex amplitudes; runs any circuit.
pub type Statevector = DenseState<C64>;

/// A statevector with real amplitudes. Runs circuits whose gates are all
/// real (e.g. H, X, Z, Ry, CX, CZ, SWAP, Pauli rotations with an odd number
/// of Y factors) at half the memory of [`Statevector`].
pub type RealStatevector = DenseState<f64>;

/// [`Statevector`] in single precision: half the memory, and errors of
/// about `1e-6` instead of `1e-15`.
pub type Statevector32 = DenseState<num_complex::Complex32>;

/// [`RealStatevector`] in single precision: a quarter of the memory of
/// [`Statevector`].
pub type RealStatevector32 = DenseState<f32>;

impl<T: Scalar> DenseState<T> {
    /// The all-zero state `|0…0⟩`.
    pub fn zero(n_qubits: usize) -> Self {
        Self::basis(n_qubits, 0)
    }

    /// The computational basis state with the given index.
    ///
    /// # Panics
    /// If `index >= 2^n_qubits`.
    pub fn basis(n_qubits: usize, index: usize) -> Self {
        let dim = 1usize << n_qubits;
        assert!(
            index < dim,
            "basis index {index} out of range for {n_qubits} qubits"
        );
        let mut amps = vec![T::ZERO; dim];
        amps[index] = T::ONE;
        DenseState { n_qubits, amps }
    }

    /// Wrap existing amplitudes. The length must be a power of two; the
    /// vector is not normalised.
    pub fn from_amplitudes(amps: Vec<T>) -> Result<Self, Error> {
        if !amps.len().is_power_of_two() {
            return Err(Error::InvalidLength(amps.len()));
        }
        Ok(DenseState {
            n_qubits: amps.len().trailing_zeros() as usize,
            amps,
        })
    }

    /// Run `circuit` on `|0…0⟩`. Fails with [`Error::NotReal`] if `T` can't
    /// represent one of its operations.
    pub fn try_from_circuit(circuit: &Circuit) -> Result<Self, Error> {
        let mut state = Self::zero(circuit.n_qubits());
        state.run(circuit)?;
        Ok(state)
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// The amplitudes, indexed by basis state.
    pub fn amplitudes(&self) -> &[T] {
        &self.amps
    }

    /// Take ownership of the amplitudes.
    pub fn into_amplitudes(self) -> Vec<T> {
        self.amps
    }

    /// Measurement probabilities `|ψᵢ|²` for each basis state.
    pub fn probabilities(&self) -> Vec<f64> {
        if self.amps.len() >= kernels::PARALLEL_THRESHOLD {
            self.amps.par_iter().map(|a| a.norm_sqr()).collect()
        } else {
            self.amps.iter().map(|a| a.norm_sqr()).collect()
        }
    }

    /// The squared norm `⟨ψ|ψ⟩`.
    pub fn norm_sqr(&self) -> f64 {
        hamiltonian::chunked_sum(self.amps.len(), |range| {
            self.amps[range].iter().map(|a| a.norm_sqr()).sum::<f64>()
        })
    }

    /// The inner product `⟨self|other⟩`.
    pub fn inner(&self, other: &Self) -> Result<T, Error> {
        self.check_same_width(other)?;
        Ok(hamiltonian::chunked_sum(self.amps.len(), |range| {
            self.amps[range.clone()]
                .iter()
                .zip(&other.amps[range])
                .map(|(a, b)| a.conj() * *b)
                .sum::<T>()
        }))
    }

    /// Add a qubit in `|0⟩` as the new most significant qubit: the state
    /// becomes `|0⟩ ⊗ |ψ⟩`, keeping every existing qubit's index.
    pub fn add_qubit(&mut self) {
        self.amps.resize(2 * self.amps.len(), T::ZERO);
        self.n_qubits += 1;
    }

    pub(crate) fn amplitudes_mut(&mut self) -> &mut [T] {
        &mut self.amps
    }

    /// Apply one operation.
    pub fn apply(&mut self, op: &Operation) -> Result<(), Error> {
        if let Operation::Repeat { body, count } = op {
            if *count == 0 {
                return Ok(());
            }
            let compiled = compile_circuit::<T>(body, self.n_qubits)?;
            for _ in 0..*count {
                run_compiled(&mut self.amps, &compiled);
            }
            return Ok(());
        }
        op.validate(self.n_qubits)?;
        Prepared::new(op)?.apply(&mut self.amps);
        Ok(())
    }

    /// Apply every operation in `circuit`, which must have the same width.
    /// Nothing is applied if an operation can't be represented in `T`.
    pub fn run(&mut self, circuit: &Circuit) -> Result<(), Error> {
        if circuit.has_repeats() {
            let compiled = compile_circuit::<T>(circuit, self.n_qubits)?;
            run_compiled(&mut self.amps, &compiled);
            return Ok(());
        }
        circuit.check_qubit_only("Statevector")?;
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
        let phase = T::from_complex(C64::cis(circuit.global_phase())).ok_or_else(|| {
            Error::NotReal(format!(
                "global phase {} is not real",
                circuit.global_phase()
            ))
        })?;
        // Circuit operations are validated on insertion, so only the width
        // needed checking.
        let prepared = compile_flat_circuit::<T>(circuit, self.n_qubits)?;
        kernels::run(&mut self.amps, &prepared);
        if phase != T::ONE {
            scale_amps(&mut self.amps, phase);
        }
        Ok(())
    }

    /// Apply `steps` in order, gates and arbitrary matrices alike, through
    /// the tiled kernels (so runs of them on few qubits share passes over
    /// memory).
    pub(crate) fn apply_steps(&mut self, steps: &[Step]) -> Result<(), Error> {
        let not_real = || Error::NotReal("matrix has complex entries".into());
        let prepared = steps
            .iter()
            .map(|step| match step {
                Step::Gate(op) => Prepared::new(op),
                Step::Matrix { qubits, matrix } => match qubits[..] {
                    [target] => {
                        assert_eq!(matrix.len(), 4);
                        let m = [[matrix[0], matrix[1]], [matrix[2], matrix[3]]];
                        Ok(Prepared::Pair {
                            op: PairOp::new(&m).ok_or_else(not_real)?,
                            target,
                        })
                    }
                    [q0, q1] => {
                        assert_ne!(q0, q1, "distinct qubits required for 2-qubit matrix");
                        assert_eq!(matrix.len(), 16);
                        let m: [[C64; 4]; 4] =
                            std::array::from_fn(|r| std::array::from_fn(|c| matrix[r * 4 + c]));
                        Ok(Prepared::Quad {
                            op: QuadOp::new(&m).ok_or_else(not_real)?,
                            q0,
                            q1,
                        })
                    }
                    _ => {
                        let matrix = matrix
                            .iter()
                            .map(|&c| T::from_complex(c))
                            .collect::<Option<Vec<T>>>()
                            .ok_or_else(not_real)?;
                        Ok(Prepared::dense(qubits, &matrix))
                    }
                },
            })
            .collect::<Result<Vec<_>, _>>()?;
        kernels::run(&mut self.amps, &prepared);
        Ok(())
    }

    fn check_qubit(&self, qubit: usize) -> Result<(), Error> {
        if qubit >= self.n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit,
                n_qubits: self.n_qubits,
            });
        }
        Ok(())
    }

    fn check_same_width(&self, other: &Self) -> Result<(), Error> {
        if self.n_qubits != other.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits,
                found: other.n_qubits,
            });
        }
        Ok(())
    }
}

/// `circuit` with each swap made by relabelling the qubits of everything
/// after it, followed by the swaps that put the qubits back: at most one
/// per qubit, never more than the circuit had, and they join batches of
/// other gates wherever they fit. The global phase is left out. Circuits
/// without swaps are borrowed as they are.
fn relabel_swaps(circuit: &Circuit) -> Cow<'_, Circuit> {
    if !circuit
        .ops()
        .iter()
        .any(|op| matches!(op, Operation::Swap(..)))
    {
        return Cow::Borrowed(circuit);
    }
    let n = circuit.n_qubits();
    // Logical qubit q is held in physical qubit at[q]; holder is inverse.
    let mut at: Vec<usize> = (0..n).collect();
    let mut holder = at.clone();
    let mut out = Circuit::new(n);
    let push = |out: &mut Circuit, op: Operation| {
        out.push(op).expect("a permutation of valid qubits");
    };
    for op in circuit.ops() {
        match *op {
            Operation::Swap(a, b) => {
                at.swap(a, b);
                (holder[at[a]], holder[at[b]]) = (a, b);
            }
            _ => push(&mut out, op.remapped(&at)),
        }
    }
    for p in 0..n {
        let q = holder[p];
        if q != p {
            // Move logical p into physical p, and q to where p was.
            let from = at[p];
            push(&mut out, Operation::Swap(p, from));
            (at[q], holder[from]) = (from, q);
            (at[p], holder[p]) = (p, p);
        }
    }
    Cow::Owned(out)
}

fn prepare<T: Scalar>(ops: &[Operation]) -> Result<Vec<Prepared<T>>, Error> {
    ops.iter().map(Prepared::new).collect()
}

fn scale_amps<T: Scalar>(amps: &mut [T], phase: T) {
    if amps.len() >= kernels::PARALLEL_THRESHOLD {
        amps.par_chunks_mut(kernels::BLOCK)
            .for_each(|chunk| T::scale_slice(chunk, phase));
    } else {
        T::scale_slice(amps, phase);
    }
}

fn compile_flat_circuit<T: Scalar>(
    circuit: &Circuit,
    n_qubits: usize,
) -> Result<Vec<Prepared<T>>, Error> {
    let circuit = relabel_swaps(circuit);
    let prepared = if fuses(n_qubits) {
        let k =
            kernels::cache_block_qubits::<T>().min(n_qubits.saturating_sub(kernels::SPLIT_QUBITS));
        let fused = circuit.fused_where(|op| op.max_qubit() >= k);
        prepare(fused.ops())?
    } else {
        prepare(circuit.ops())?
    };
    Ok(fuse_single_qubit(prepared, n_qubits))
}

enum CompiledChunk<T> {
    Flat(Vec<Prepared<T>>),
    Repeat {
        body: CompiledCircuit<T>,
        count: u64,
    },
}

struct CompiledCircuit<T> {
    chunks: Vec<CompiledChunk<T>>,
    phase: T,
}

fn compile_circuit<T: Scalar>(
    circuit: &Circuit,
    n_qubits: usize,
) -> Result<CompiledCircuit<T>, Error> {
    circuit.check_qubit_only("Statevector")?;
    circuit.check_unitary()?;
    if circuit.n_qubits() != n_qubits {
        return Err(Error::QubitCountMismatch {
            expected: n_qubits,
            found: circuit.n_qubits(),
        });
    }
    if circuit.n_parameters() > 0 {
        return Err(Error::InvalidArgument(format!(
            "circuit has {} unbound parameters; call bind first",
            circuit.n_parameters()
        )));
    }
    let phase = T::from_complex(C64::cis(circuit.global_phase())).ok_or_else(|| {
        Error::NotReal(format!(
            "global phase {} is not real",
            circuit.global_phase()
        ))
    })?;
    let mut chunks = Vec::new();
    let mut flat = Circuit::new(n_qubits);
    for op in circuit.ops() {
        match op {
            Operation::Repeat { body, count } => {
                if !flat.is_empty() {
                    chunks.push(CompiledChunk::Flat(compile_flat_circuit::<T>(
                        &flat, n_qubits,
                    )?));
                    flat = Circuit::new(n_qubits);
                }
                if *count > 0 {
                    let compiled_body = compile_circuit::<T>(body, n_qubits)?;
                    chunks.push(CompiledChunk::Repeat {
                        body: compiled_body,
                        count: *count,
                    });
                }
            }
            _ => {
                flat.push(op.clone())?;
            }
        }
    }
    if !flat.is_empty() {
        chunks.push(CompiledChunk::Flat(compile_flat_circuit::<T>(
            &flat, n_qubits,
        )?));
    }
    Ok(CompiledCircuit { chunks, phase })
}

fn run_compiled<T: Scalar>(amps: &mut [T], compiled: &CompiledCircuit<T>) {
    for chunk in &compiled.chunks {
        match chunk {
            CompiledChunk::Flat(prepared) => kernels::run(amps, prepared),
            CompiledChunk::Repeat { body, count } => {
                for _ in 0..*count {
                    run_compiled(amps, body);
                }
            }
        }
    }
    if compiled.phase != T::ONE {
        scale_amps(amps, compiled.phase);
    }
}

/// Merge consecutive single-qubit `Prepared::Pair` operations acting on the
/// same qubit (when no intervening operation touches that qubit).
fn fuse_single_qubit<T: Scalar>(ops: Vec<Prepared<T>>, n_qubits: usize) -> Vec<Prepared<T>> {
    if ops.len() < 2 || n_qubits == 0 {
        return ops;
    }
    let mut out: Vec<Prepared<T>> = Vec::with_capacity(ops.len());
    let mut last_pair: Vec<Option<usize>> = vec![None; n_qubits];
    for op in ops {
        match op {
            Prepared::Pair { op: pair, target } => {
                if let Some(idx) = last_pair[target]
                    && let Prepared::Pair { op: prev, .. } = &mut out[idx]
                {
                    *prev = prev.compose(&pair);
                    continue;
                }
                last_pair[target] = Some(out.len());
                out.push(Prepared::Pair { op: pair, target });
            }
            other => {
                let mut mask = other.qubit_mask();
                while mask != 0 {
                    let q = mask.trailing_zeros() as usize;
                    last_pair[q] = None;
                    mask &= mask - 1;
                }
                out.push(other);
            }
        }
    }
    out
}

/// Infallible and fallible `from_circuit` for the complex and real types.
macro_rules! from_circuit {
    (complex: $($t:ty),*; real: $($r:ty),*) => {
        $(impl DenseState<$t> {
            /// Run `circuit` on `|0…0⟩`.
            ///
            /// # Panics
            /// If `circuit` has unbound parameters, non-unitary instructions
            /// (measurements, resets, or classical control flow), qudit sites,
            /// or unsupported operations such as MPO evolution; use
            /// [`try_from_circuit`](Self::try_from_circuit) to get an error
            /// instead.
            pub fn from_circuit(circuit: &Circuit) -> Self {
                Self::try_from_circuit(circuit).unwrap_or_else(|e| panic!("{e}"))
            }
        })*
        $(impl DenseState<$r> {
            /// Run `circuit` on `|0…0⟩`, or fail with [`Error::NotReal`] if
            /// it contains a complex gate.
            pub fn from_circuit(circuit: &Circuit) -> Result<Self, Error> {
                Self::try_from_circuit(circuit)
            }
        })*
    };
}

from_circuit!(complex: C64, num_complex::Complex32; real: f64, f32);
