//! Simulation restricted to a symmetry sector.
//!
//! When every operation conserves the Hamming weight of some sets of qubits
//! (particle number, the number of each spin, a charge, …) the state stays in
//! the subspace with fixed weights. [`SectorState`] stores only that
//! subspace: at half filling of `n` qubits that is `C(n, n/2)` amplitudes
//! rather than `2ⁿ`, about 5.7× fewer at 20 qubits and 6.9× at 30.
//!
//! Circuits are fused first, so a hopping term written as `XX` and `YY`
//! rotations on the same pair becomes one conserving two-qubit block. Every
//! operation is then checked, and one that would leave the sector is
//! rejected with [`Error::BreaksSymmetry`] before anything is applied.
//! Hamiltonians are checked the same way, and their eigenstates and time
//! evolution are computed within the sector.

mod basis;

pub use basis::SectorBasis;

use crate::circuit::{Circuit, Operation};
use crate::error::Error;
use crate::fusion::{LocalMatrix, local_matrix_stack};
use crate::observable::{PauliMasks, PauliSum};
use crate::scalar::{ComplexScalar, Scalar};
use crate::statevector::DenseState;
use crate::statevector::eigen::{EigenOptions, Eigenstate, lowest_eigenvectors};
use crate::statevector::evolve::{BASIS_MEMORY, KRYLOV_MAX, apply_phase, krylov_evolve};
use crate::statevector::hamiltonian::{
    DiagonalStorage, Group, GroupedPauliSum, Imaginary, chunked_sum, diagonal_entry,
};
use crate::statevector::krylov::{LinearOperator, dot, scale};
use basis::SegmentStates;
use num_complex::{Complex32 as C32, Complex64 as C64};
use rand::Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Matrix entries this small that would leave the sector are taken as
/// rounding error from fusion and dropped.
const LEAK_TOLERANCE: f64 = 1e-12;

/// Sector dimension above which segment operations run in parallel.
const SECTOR_PARALLEL_THRESHOLD: usize = 1 << 11;

/// Minimum amplitudes per parallel recursive segment task.
const SECTOR_CHUNK_THRESHOLD: usize = 1 << 10;

/// Sector dimension above which lightweight vector ops (`probabilities`,
/// `to_dense`) run in parallel.
const VECTOR_PARALLEL_THRESHOLD: usize = 1 << 14;

/// Maximum distinct Z-mask bits in a sector group for compact LUT compilation.
const MAX_LUT_BITS: usize = 8;

/// Maximum support bits enumerated directly by the fast conservation check
/// before falling back to a segment scan for an exotic group.
const MAX_FAST_CHECK_BITS: usize = 14;

/// Maximum memory spent precomputing per-`(segment, group)` lookup entries.
const SEGMENT_TABLE_BYTES: usize = 64 << 20;

/// A pure state within a symmetry sector, stored as one amplitude per
/// sector basis state (in [`SectorBasis`] order).
#[derive(Clone, Debug)]
pub struct SectorState<T: Scalar> {
    basis: Arc<SectorBasis>,
    amps: Vec<T>,
}

/// A complex statevector within a sector.
pub type SectorStatevector = SectorState<C64>;

/// A real statevector within a sector.
pub type RealSectorStatevector = SectorState<f64>;

/// A complex statevector within a sector, in single precision.
pub type SectorStatevector32 = SectorState<C32>;

/// A real statevector within a sector, in single precision.
pub type RealSectorStatevector32 = SectorState<f32>;

impl<T: Scalar> SectorState<T> {
    /// The computational basis state `state` (a full `n`-qubit index), which
    /// must be in the sector.
    pub fn basis_state(basis: Arc<SectorBasis>, state: usize) -> Result<Self, Error> {
        let position = basis.index(state).ok_or_else(|| {
            Error::InvalidArgument(format!("basis state {state:b} is not in the sector"))
        })?;
        let mut amps = vec![T::ZERO; basis.dim()];
        amps[position] = T::ONE;
        Ok(SectorState { basis, amps })
    }

    /// Run a sector-conserving `circuit` starting from computational basis
    /// state `state` inside `basis`.
    pub fn from_circuit(
        basis: Arc<SectorBasis>,
        state: usize,
        circuit: &Circuit,
    ) -> Result<Self, Error> {
        let mut s = Self::basis_state(basis, state)?;
        s.run(circuit)?;
        Ok(s)
    }

    /// The part of `state` inside the sector (not renormalised).
    pub fn from_dense(basis: Arc<SectorBasis>, state: &DenseState<T>) -> Result<Self, Error> {
        if state.n_qubits() != basis.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: basis.n_qubits(),
                found: state.n_qubits(),
            });
        }
        let full = state.amplitudes();
        let mut amps = vec![T::ZERO; basis.dim()];
        for_each_segment_mut(&basis, &mut amps, |_, _, states, out| {
            for (o, j) in out.iter_mut().zip(states.iter()) {
                *o = full[j];
            }
        });
        Ok(SectorState { basis, amps })
    }

    /// The same state as a full statevector.
    pub fn to_dense(&self) -> DenseState<T> {
        let mut full = vec![T::ZERO; 1 << self.basis.n_qubits()];
        let low_size = 1usize << self.basis.low_bits();
        if full.len() >= VECTOR_PARALLEL_THRESHOLD && self.amps.len() >= SECTOR_PARALLEL_THRESHOLD {
            let basis = &self.basis;
            let amps = &self.amps;
            full.par_chunks_exact_mut(low_size)
                .enumerate()
                .for_each(|(h, dst)| {
                    if let Some((start, lows)) = basis.segment_for_high(h) {
                        for (k, &l) in lows.iter().enumerate() {
                            dst[l as usize] = amps[start + k];
                        }
                    }
                });
        } else {
            for (start, states) in self.basis.segments() {
                for (k, j) in states.iter().enumerate() {
                    full[j] = self.amps[start + k];
                }
            }
        }
        DenseState::from_amplitudes(full).expect("length is a power of two")
    }

    /// The sector this state lives in.
    pub fn basis(&self) -> &Arc<SectorBasis> {
        &self.basis
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.basis.n_qubits()
    }

    /// The amplitudes, in sector order; [`SectorBasis::state`] gives the
    /// basis state of each.
    pub fn amplitudes(&self) -> &[T] {
        &self.amps
    }

    /// The squared norm.
    pub fn norm_sqr(&self) -> f64 {
        chunked_sum(self.amps.len(), |r| {
            r.map(|j| self.amps[j].norm_sqr()).sum::<f64>()
        })
    }

    /// Measurement probability of each sector basis state, in sector order.
    pub fn probabilities(&self) -> Vec<f64> {
        if self.amps.len() >= VECTOR_PARALLEL_THRESHOLD {
            self.amps.par_iter().map(|a| a.norm_sqr()).collect()
        } else {
            self.amps.iter().map(|a| a.norm_sqr()).collect()
        }
    }

    /// `⟨self|other⟩`; both must be in the same sector.
    pub fn inner(&self, other: &Self) -> Result<T, Error> {
        self.check_same_sector(other)?;
        Ok(dot(&self.amps, &other.amps))
    }

    /// Draw `shots` full basis-state indices from the Born distribution.
    pub fn sample(&self, shots: usize, rng: &mut impl Rng) -> Vec<usize> {
        if shots == 0 {
            return Vec::new();
        }
        let cumulative: Vec<f64> = self
            .amps
            .iter()
            .scan(0.0, |acc, a| {
                *acc += a.norm_sqr();
                Some(*acc)
            })
            .collect();
        let Some(&total) = cumulative.last() else {
            return Vec::new();
        };
        (0..shots)
            .map(|_| {
                let r = rng.random::<f64>() * total;
                let position = cumulative
                    .partition_point(|&c| c <= r)
                    .min(cumulative.len() - 1);
                self.basis.state(position)
            })
            .collect()
    }

    /// As [`sample`](Self::sample), tallied into bitstring counts (`qubit 0` rightmost).
    pub fn sample_counts(&self, shots: usize, rng: &mut impl Rng) -> BTreeMap<String, usize> {
        let n = self.n_qubits();
        let mut raw = BTreeMap::new();
        for j in self.sample(shots, rng) {
            *raw.entry(j).or_insert(0) += 1;
        }
        raw.into_iter()
            .map(|(index, count)| (format!("{index:0n$b}"), count))
            .collect()
    }

    /// Apply `circuit`, which must conserve the sector. It is fused first,
    /// then checked; nothing is applied if any operation would leave the
    /// sector ([`Error::BreaksSymmetry`]) or isn't representable in `T`.
    pub fn run(&mut self, circuit: &Circuit) -> Result<(), Error> {
        circuit.check_qubit_only("SectorStatevector")?;
        circuit.check_unitary()?;
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        if circuit.has_repeats() {
            enum CompiledSectorChunk<T> {
                Flat(Vec<SectorOp<T>>),
                Repeat {
                    body: CompiledSectorCircuit<T>,
                    count: u64,
                },
            }
            struct CompiledSectorCircuit<T> {
                chunks: Vec<CompiledSectorChunk<T>>,
                phase: T,
                needs_scratch: bool,
            }
            fn compile_sector<T: Scalar>(
                circuit: &Circuit,
                basis: &SectorBasis,
            ) -> Result<CompiledSectorCircuit<T>, Error> {
                circuit.check_qubit_only("SectorState")?;
                circuit.check_unitary()?;
                if circuit.n_qubits() != basis.n_qubits() {
                    return Err(Error::QubitCountMismatch {
                        expected: basis.n_qubits(),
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
                let mut needs_scratch = false;
                let mut flat = Circuit::new(basis.n_qubits());
                let compile_flat = |flat: &Circuit| -> Result<(Vec<SectorOp<T>>, bool), Error> {
                    let ops = flat
                        .fused()
                        .ops()
                        .iter()
                        .map(|op| SectorOp::new(op, basis))
                        .collect::<Result<Vec<_>, _>>()?;
                    let scratch = ops.iter().any(|op| {
                        matches!(op, SectorOp::Local { .. } | SectorOp::PauliPair { .. })
                    });
                    Ok((ops, scratch))
                };
                for op in circuit.ops() {
                    if let Operation::Repeat { body, count } = op {
                        if !flat.is_empty() {
                            let (ops, sc) = compile_flat(&flat)?;
                            needs_scratch |= sc;
                            chunks.push(CompiledSectorChunk::Flat(ops));
                            flat = Circuit::new(basis.n_qubits());
                        }
                        if *count > 0 {
                            let sub = compile_sector::<T>(body, basis)?;
                            needs_scratch |= sub.needs_scratch;
                            chunks.push(CompiledSectorChunk::Repeat {
                                body: sub,
                                count: *count,
                            });
                        }
                    } else {
                        flat.push(op.clone())?;
                    }
                }
                if !flat.is_empty() {
                    let (ops, sc) = compile_flat(&flat)?;
                    needs_scratch |= sc;
                    chunks.push(CompiledSectorChunk::Flat(ops));
                }
                Ok(CompiledSectorCircuit {
                    chunks,
                    phase,
                    needs_scratch,
                })
            }
            fn run_compiled_sector<T: Scalar>(
                compiled: &CompiledSectorCircuit<T>,
                basis: &SectorBasis,
                amps: &mut Vec<T>,
                scratch: &mut Vec<T>,
            ) {
                for chunk in &compiled.chunks {
                    match chunk {
                        CompiledSectorChunk::Flat(ops) => {
                            for op in ops {
                                op.apply(basis, amps, scratch);
                            }
                        }
                        CompiledSectorChunk::Repeat { body, count } => {
                            for _ in 0..*count {
                                run_compiled_sector(body, basis, amps, scratch);
                            }
                        }
                    }
                }
                if compiled.phase != T::ONE {
                    scale(amps, compiled.phase);
                }
            }
            let compiled = compile_sector::<T>(circuit, &self.basis)?;
            let mut scratch = if compiled.needs_scratch {
                vec![T::ZERO; self.amps.len()]
            } else {
                Vec::new()
            };
            run_compiled_sector(&compiled, &self.basis, &mut self.amps, &mut scratch);
            return Ok(());
        }
        let phase = T::from_complex(C64::cis(circuit.global_phase())).ok_or_else(|| {
            Error::NotReal(format!(
                "global phase {} is not real",
                circuit.global_phase()
            ))
        })?;
        let ops = circuit
            .fused()
            .ops()
            .iter()
            .map(|op| SectorOp::new(op, &self.basis))
            .collect::<Result<Vec<_>, _>>()?;
        let needs_scratch = ops
            .iter()
            .any(|op| matches!(op, SectorOp::Local { .. } | SectorOp::PauliPair { .. }));
        let mut scratch = if needs_scratch {
            vec![T::ZERO; self.amps.len()]
        } else {
            Vec::new()
        };
        for op in &ops {
            op.apply(&self.basis, &mut self.amps, &mut scratch);
        }
        if phase != T::ONE {
            scale(&mut self.amps, phase);
        }
        Ok(())
    }

    /// `⟨ψ|H|ψ⟩`. Terms that leave the sector contribute nothing and are
    /// skipped, so `H` need not conserve the symmetry here.
    pub fn expectation(&self, observable: &PauliSum) -> Result<f64, Error> {
        let op = SectorPauliSum::<T>::new(
            &self.basis,
            observable,
            Imaginary::Skip,
            DiagonalStorage::Inline,
            SymmetryCheck::Skip,
        )?;
        Ok(op.expectation(&self.amps))
    }

    /// `⟨ψ|Hᵢ|ψ⟩` for every observable in `observables`.
    pub fn expectations(&self, observables: &[PauliSum]) -> Result<Vec<f64>, Error> {
        observables
            .iter()
            .map(|obs| self.expectation(obs))
            .collect()
    }

    /// `H|ψ⟩`; `H` must conserve the sector.
    pub fn apply_pauli_sum(&self, hamiltonian: &PauliSum) -> Result<Self, Error> {
        let op = SectorPauliSum::<T>::new(
            &self.basis,
            hamiltonian,
            Imaginary::Reject,
            DiagonalStorage::Inline,
            SymmetryCheck::Enforce,
        )?;
        let mut out = vec![T::ZERO; self.amps.len()];
        op.apply(&self.amps, &mut out);
        Ok(SectorState {
            basis: self.basis.clone(),
            amps: out,
        })
    }

    /// The `k` lowest eigenstates of `hamiltonian` within `basis`, which it
    /// must conserve, by Lanczos iteration with deflation.
    pub fn lowest_eigenstates(
        basis: Arc<SectorBasis>,
        hamiltonian: &PauliSum,
        k: usize,
        options: &EigenOptions,
    ) -> Result<Vec<Eigenstate<Self>>, Error> {
        let op = SectorPauliSum::<T>::new(
            &basis,
            hamiltonian,
            Imaginary::Reject,
            DiagonalStorage::Tabulated,
            SymmetryCheck::Enforce,
        )?;
        Ok(lowest_eigenvectors(&op, basis.dim(), k, options)?
            .into_iter()
            .map(|(energy, amps, residual)| Eigenstate {
                energy,
                state: SectorState {
                    basis: basis.clone(),
                    amps,
                },
                residual,
            })
            .collect())
    }

    fn check_same_sector(&self, other: &Self) -> Result<(), Error> {
        let same = Arc::ptr_eq(&self.basis, &other.basis)
            || (self.basis.n_qubits() == other.basis.n_qubits()
                && self.basis.constraints() == other.basis.constraints());
        if same {
            Ok(())
        } else {
            Err(Error::InvalidArgument(
                "states are in different sectors".into(),
            ))
        }
    }
}

impl<T: ComplexScalar> SectorState<T> {
    /// Evolve by `exp(-iHt)` within the sector, which `H` must conserve.
    /// See [`Statevector::evolve`](crate::Statevector::evolve).
    pub fn evolve(&mut self, hamiltonian: &PauliSum, time: f64) -> Result<(), Error> {
        let mut grouped =
            GroupedPauliSum::<T>::new(hamiltonian, self.basis.n_qubits(), Imaginary::Reject)?;
        let mut shift = 0.0;
        grouped.diagonal.retain(|&(z, c)| {
            if z == 0 {
                shift += c;
                false
            } else {
                true
            }
        });
        if !grouped.diagonal.is_empty() || !grouped.groups.is_empty() {
            let op = SectorPauliSum::<T>::from_grouped(
                &self.basis,
                grouped,
                DiagonalStorage::Tabulated,
                SymmetryCheck::Enforce,
            )?;
            let store = (KRYLOV_MAX + 3)
                .saturating_mul(self.amps.len())
                .saturating_mul(std::mem::size_of::<T>())
                <= BASIS_MEMORY;
            krylov_evolve(&op, &mut self.amps, time, store)?;
        }
        apply_phase(&mut self.amps, shift * time);
        Ok(())
    }
}

/// Call `f(segment index, first position, states, amplitudes)` for each segment
/// of the sector, in parallel above [`SECTOR_PARALLEL_THRESHOLD`] without
/// allocating a per-call segment table.
fn for_each_segment_mut<T: Send>(
    basis: &SectorBasis,
    amps: &mut [T],
    f: impl Fn(usize, usize, SegmentStates<'_>, &mut [T]) + Sync,
) {
    let n_segs = basis.n_segments();
    if amps.len() < SECTOR_PARALLEL_THRESHOLD || n_segs <= 1 {
        let mut rest = amps;
        for seg_idx in 0..n_segs {
            let (start, states) = basis.segment(seg_idx);
            let (head, tail) = rest.split_at_mut(states.len());
            f(seg_idx, start, states, head);
            rest = tail;
        }
        return;
    }
    par_segments_rec(basis, 0, n_segs, amps, &f);
}

fn par_segments_rec<T: Send>(
    basis: &SectorBasis,
    seg_lo: usize,
    seg_hi: usize,
    slice: &mut [T],
    f: &(impl Fn(usize, usize, SegmentStates<'_>, &mut [T]) + Sync),
) {
    let count = seg_hi - seg_lo;
    if count == 0 {
        return;
    }
    if count == 1 || slice.len() < SECTOR_CHUNK_THRESHOLD {
        let mut rest = slice;
        for seg_idx in seg_lo..seg_hi {
            let (start, states) = basis.segment(seg_idx);
            let (head, tail) = rest.split_at_mut(states.len());
            f(seg_idx, start, states, head);
            rest = tail;
        }
        return;
    }
    let mid = seg_lo + count / 2;
    let base = basis.segment_start(seg_lo);
    let mid_start = basis.segment_start(mid);
    let (left, right) = slice.split_at_mut(mid_start - base);
    rayon::join(
        || par_segments_rec(basis, seg_lo, mid, left, f),
        || par_segments_rec(basis, mid, seg_hi, right, f),
    );
}

/// The value of `qubits` in basis state `j`: bit `t` is `qubits[t]`.
#[inline]
fn local(j: usize, qubits: &[usize]) -> usize {
    qubits
        .iter()
        .enumerate()
        .fold(0, |acc, (t, &q)| acc | ((j >> q) & 1) << t)
}

/// Basis state `j` with `qubits` set to the local configuration `c`.
#[inline]
fn with_local(j: usize, qubits: &[usize], c: usize) -> usize {
    qubits
        .iter()
        .enumerate()
        .fold(j, |acc, (t, &q)| (acc & !(1 << q)) | ((c >> t) & 1) << q)
}

/// An operation in the form its sector kernel needs.
enum SectorOp<T> {
    /// Multiply by `d[local configuration]`, in place.
    Diagonal { qubits: Vec<usize>, d: Vec<T> },
    /// `out_j = Σ_c rows[r(j)][c] ψ_{j with qubits = c}`, over the allowed,
    /// non-zero entries only.
    Local {
        qubits: Vec<usize>,
        rows: Vec<Vec<(usize, T)>>,
    },
    /// A diagonal Pauli rotation: `plus` or `minus` by the parity of `j ∧ z`.
    PauliPhase { z: usize, plus: T, minus: T },
    /// A Pauli rotation that flips only unconstrained qubits.
    PauliPair {
        masks: PauliMasks,
        cos: T,
        factor: T,
    },
}

impl<T: Scalar> SectorOp<T> {
    fn new(op: &Operation, basis: &SectorBasis) -> Result<Self, Error> {
        let breaks = || Error::BreaksSymmetry(format!("{op:?} leaves the sector"));
        let not_real =
            || Error::NotReal(format!("{op:?} has complex entries; use a complex state"));
        if op.is_multi_controlled() {
            return Err(Error::InvalidArgument(
                "sector states don't support multi-controlled operations yet".into(),
            ));
        }
        if let Some(lm) = local_matrix_stack(op) {
            let build = |qubits: &[usize],
                         dim: usize,
                         entry: &dyn Fn(usize, usize) -> C64|
             -> Result<Self, Error> {
                let mut rows = vec![Vec::new(); dim];
                for (r, row) in rows.iter_mut().enumerate() {
                    for c in 0..dim {
                        let v = entry(r, c);
                        if !basis.allows(qubits, r, c) {
                            if v.norm() > LEAK_TOLERANCE {
                                return Err(breaks());
                            }
                        } else if v != C64::new(0.0, 0.0) {
                            row.push((c, T::from_complex(v).ok_or_else(not_real)?));
                        }
                    }
                }
                let diagonal = rows
                    .iter()
                    .enumerate()
                    .all(|(r, row)| row.iter().all(|&(c, _)| c == r));
                let qubits = qubits.to_vec();
                Ok(if diagonal {
                    let d = rows
                        .iter()
                        .map(|row| row.first().map_or(T::ZERO, |&(_, v)| v))
                        .collect();
                    SectorOp::Diagonal { qubits, d }
                } else {
                    SectorOp::Local { qubits, rows }
                })
            };
            return match lm {
                LocalMatrix::One(q, m) => build(&[q], 2, &|r, c| m[r][c]),
                LocalMatrix::Two(qs, m) => build(&qs, 4, &|r, c| m[r][c]),
            };
        }
        let Operation::PauliRotation { pauli, theta } = op else {
            unreachable!("operations on more than two qubits are Pauli rotations")
        };
        let masks = pauli.masks();
        let (sin, cos) = (theta / 2.0).sin_cos();
        if masks.x == 0 {
            return Ok(SectorOp::PauliPhase {
                z: masks.z,
                plus: T::from_complex(C64::cis(-theta / 2.0)).ok_or_else(not_real)?,
                minus: T::from_complex(C64::cis(theta / 2.0)).ok_or_else(not_real)?,
            });
        }
        if basis.constraints().iter().any(|&(m, _)| m & masks.x != 0) {
            return Err(breaks());
        }
        Ok(SectorOp::PauliPair {
            masks,
            cos: T::from_real(cos),
            factor: T::from_complex(C64::new(0.0, -sin) * masks.y_phase()).ok_or_else(not_real)?,
        })
    }

    /// Apply to `amps`, using `scratch` (same length) for gathers.
    fn apply(&self, basis: &SectorBasis, amps: &mut Vec<T>, scratch: &mut Vec<T>) {
        match self {
            SectorOp::Diagonal { qubits, d } => {
                for_each_segment_mut(basis, amps, |_, _, states, out| {
                    for (a, j) in out.iter_mut().zip(states.iter()) {
                        *a *= d[local(j, qubits)];
                    }
                })
            }
            SectorOp::PauliPhase { z, plus, minus } => {
                for_each_segment_mut(basis, amps, |_, _, states, out| {
                    for (a, j) in out.iter_mut().zip(states.iter()) {
                        *a *= if (j & z).count_ones() % 2 == 1 {
                            *minus
                        } else {
                            *plus
                        };
                    }
                })
            }
            SectorOp::Local { qubits, rows } => {
                let psi = &amps[..];
                for_each_segment_mut(basis, scratch, |_, start, states, out| {
                    for (k, (o, j)) in out.iter_mut().zip(states.iter()).enumerate() {
                        let r = local(j, qubits);
                        let mut acc = T::ZERO;
                        for &(c, v) in &rows[r] {
                            let amp = if c == r {
                                psi[start + k]
                            } else {
                                psi[basis.index_unchecked(with_local(j, qubits, c))]
                            };
                            acc += v * amp;
                        }
                        *o = acc;
                    }
                });
                std::mem::swap(amps, scratch);
            }
            SectorOp::PauliPair { masks, cos, factor } => {
                let psi = &amps[..];
                for_each_segment_mut(basis, scratch, |_, start, states, out| {
                    for (k, (o, j)) in out.iter_mut().zip(states.iter()).enumerate() {
                        let i = j ^ masks.x;
                        let f = if masks.z_sign(i) { -*factor } else { *factor };
                        *o = *cos * psi[start + k] + f * psi[basis.index_unchecked(i)];
                    }
                });
                std::mem::swap(amps, scratch);
            }
        }
    }
}

/// Compact coefficient representation of a sector Pauli group, factored into
/// high-half and low-half Z-mask bits so segment-invariant high-half state is
/// resolved once per segment.
enum SectorGroupCoeff<T> {
    /// Constant coefficient independent of `i`.
    Const(T),
    /// Single term `(z_hi, z_lo, c)`.
    SingleTerm { z_hi: usize, z_lo: usize, c: T },
    /// Compact LUT indexed by `(hi_idx << k_lo) | lo_idx`, where `hi_idx` is
    /// constant across a segment and `lo_idx` extracts `k_lo` bits from `l'`.
    Lut {
        hi_shifts: [u8; MAX_LUT_BITS],
        hi_len: u8,
        lo_shifts: [u8; MAX_LUT_BITS],
        lo_len: u8,
        /// Precomputed bit masks for fast `lo_len == 1` or `2` dispatch.
        lo_m0: usize,
        lo_m1: usize,
        lut: Vec<T>,
    },
    /// Fallback when `|z_union| > MAX_LUT_BITS` with multiple terms.
    General(Vec<(usize, T)>),
}

struct CompiledSectorGroup<T> {
    x_hi: usize,
    x_lo: usize,
    coeff: SectorGroupCoeff<T>,
}

impl<T: Scalar> CompiledSectorGroup<T> {
    fn from_group(group: Group<T>, low_bits: usize) -> Self {
        let low_mask = (1usize << low_bits) - 1;
        let x_hi = group.x >> low_bits;
        let x_lo = group.x & low_mask;
        let z_union = group.terms.iter().fold(0usize, |acc, &(z, _)| acc | z);
        let coeff = if z_union == 0 {
            let sum = group.terms.iter().map(|&(_, c)| c).sum();
            SectorGroupCoeff::Const(sum)
        } else if group.terms.len() == 1 {
            let (z, c) = group.terms[0];
            SectorGroupCoeff::SingleTerm {
                z_hi: z >> low_bits,
                z_lo: z & low_mask,
                c,
            }
        } else {
            let k = z_union.count_ones() as usize;
            if k <= MAX_LUT_BITS {
                let mut lo_shifts = [0u8; MAX_LUT_BITS];
                let mut lo_len = 0usize;
                let mut rem = z_union & low_mask;
                while rem != 0 {
                    lo_shifts[lo_len] = rem.trailing_zeros() as u8;
                    rem &= rem - 1;
                    lo_len += 1;
                }
                let mut hi_shifts = [0u8; MAX_LUT_BITS];
                let mut hi_len = 0usize;
                let mut rem = z_union >> low_bits;
                while rem != 0 {
                    hi_shifts[hi_len] = rem.trailing_zeros() as u8;
                    rem &= rem - 1;
                    hi_len += 1;
                }
                let size = 1usize << k;
                let mut lut = Vec::with_capacity(size);
                for idx in 0..size {
                    let mut i_masked = 0usize;
                    for (b, &sh) in lo_shifts[..lo_len].iter().enumerate() {
                        if (idx >> b) & 1 != 0 {
                            i_masked |= 1usize << sh;
                        }
                    }
                    for (b, &sh) in hi_shifts[..hi_len].iter().enumerate() {
                        if (idx >> (lo_len + b)) & 1 != 0 {
                            i_masked |= 1usize << (sh as usize + low_bits);
                        }
                    }
                    lut.push(group.coefficient(i_masked));
                }
                let lo_m0 = if lo_len >= 1 {
                    1usize << lo_shifts[0]
                } else {
                    0
                };
                let lo_m1 = if lo_len >= 2 {
                    1usize << lo_shifts[1]
                } else {
                    0
                };
                SectorGroupCoeff::Lut {
                    hi_shifts,
                    hi_len: hi_len as u8,
                    lo_shifts,
                    lo_len: lo_len as u8,
                    lo_m0,
                    lo_m1,
                    lut,
                }
            } else {
                SectorGroupCoeff::General(group.terms)
            }
        };
        CompiledSectorGroup { x_hi, x_lo, coeff }
    }

    /// Resolve segment-invariant high-half data for segment high half `h`.
    /// Returns `None` if `h' = h ^ x_hi` has no states in the sector or if the
    /// group coefficient is identically zero across the entire segment.
    #[inline]
    fn resolve_segment(
        &self,
        basis: &SectorBasis,
        h: usize,
        group_idx: u32,
    ) -> Option<SegmentGroup> {
        let h_prime = h ^ self.x_hi;
        let (target_offset, target_class) = basis.high_info(h_prime)?;
        let meta = match &self.coeff {
            SectorGroupCoeff::Const(c) => {
                if *c == T::ZERO {
                    return None;
                }
                SegmentMeta::Const
            }
            SectorGroupCoeff::SingleTerm { z_hi, .. } => SegmentMeta::SingleTerm {
                flip_sign: (h_prime & *z_hi).count_ones() & 1 != 0,
            },
            SectorGroupCoeff::Lut {
                hi_shifts,
                hi_len,
                lo_len,
                lut,
                ..
            } => {
                let mut hi_idx = 0usize;
                for (b, &sh) in hi_shifts[..*hi_len as usize].iter().enumerate() {
                    hi_idx |= ((h_prime >> sh) & 1) << b;
                }
                let base = hi_idx << (*lo_len as usize);
                if *lo_len == 0 && lut[base] == T::ZERO {
                    return None;
                }
                SegmentMeta::LutBase(base as u32)
            }
            SectorGroupCoeff::General(_) => SegmentMeta::GeneralHigh(h_prime as u32),
        };
        Some(SegmentGroup {
            group_idx,
            target_class,
            meta,
            target_offset,
        })
    }
}

/// Segment-invariant high-half metadata for one active `(segment, group)` pair.
#[derive(Clone, Copy)]
enum SegmentMeta {
    /// Constant group coefficient (no per-segment metadata needed).
    Const,
    /// High-half Z parity for [`SectorGroupCoeff::SingleTerm`].
    SingleTerm { flip_sign: bool },
    /// Base index `hi_idx << lo_len` into [`SectorGroupCoeff::Lut::lut`].
    LutBase(u32),
    /// Target high half `h' = h ^ x_hi` for [`SectorGroupCoeff::General`].
    GeneralHigh(u32),
}

/// Precomputed high-half lookup entry for one active `(segment, group)` pair.
#[derive(Clone, Copy)]
struct SegmentGroup {
    group_idx: u32,
    target_class: u32,
    meta: SegmentMeta,
    target_offset: usize,
}

/// Precomputed active `(segment, group)` entries in CSR layout over segments.
struct SegmentGroupTable {
    offsets: Vec<usize>,
    entries: Vec<SegmentGroup>,
}

/// Fast conservation check for a grouped Pauli sum on `basis`.
///
/// For any group `g`, whether `(i ⊕ x)` leaves the sector depends only on
/// `i & (x & constrained_mask)`, and `|c_g(i)|` depends only on
/// `i & z_diff` where `z_diff = ⋃ (z_t ^ ⋂ z_s)` (the common Z bits only
/// contribute an overall sign `±1`). Enumerating the joint support bits is
/// exact and `O(1)` for local and Jordan-Wigner Hamiltonians.
fn check_sector_conservation<T: Scalar>(
    basis: &SectorBasis,
    groups: &[Group<T>],
) -> Result<(), Error> {
    let constraints = basis.constraints();
    let constrained_mask = constraints.iter().fold(0usize, |acc, &(m, _)| acc | m);
    for g in groups {
        let x_c = g.x & constrained_mask;
        if x_c == 0 {
            continue;
        }
        let z_common = g.terms.iter().fold(usize::MAX, |acc, &(z, _)| acc & z);
        let z_diff = g
            .terms
            .iter()
            .fold(0usize, |acc, &(z, _)| acc | (z ^ z_common));
        let support = x_c | z_diff;
        let k = support.count_ones() as usize;
        if k <= MAX_FAST_CHECK_BITS {
            let mut bit_masks = [0usize; MAX_FAST_CHECK_BITS];
            let mut rem = support;
            let mut pos = 0;
            while rem != 0 {
                let bit = 1usize << rem.trailing_zeros();
                bit_masks[pos] = bit;
                rem ^= bit;
                pos += 1;
            }
            let free: Vec<usize> = constraints
                .iter()
                .map(|&(m, _)| (m & !support).count_ones() as usize)
                .collect();
            let touched: Vec<(usize, usize)> = constraints
                .iter()
                .filter_map(|&(m, _)| {
                    let xm = g.x & m;
                    (xm != 0).then_some((xm, xm.count_ones() as usize))
                })
                .collect();
            for idx in 0..(1usize << k) {
                let mut a = 0usize;
                for (b, &bm) in bit_masks[..k].iter().enumerate() {
                    if (idx >> b) & 1 != 0 {
                        a |= bm;
                    }
                }
                // Check if `a` leaks out of the sector.
                let leaks_weight = touched
                    .iter()
                    .any(|&(xm, xm_cnt)| 2 * (a & xm).count_ones() as usize != xm_cnt);
                if !leaks_weight {
                    continue;
                }
                // Check if any state in the sector realizes `a` on `support`.
                let realizable = constraints.iter().zip(&free).all(|(&(m, w), &fr)| {
                    let fixed = (a & m).count_ones() as usize;
                    fixed <= w && w - fixed <= fr
                });
                if !realizable {
                    continue;
                }
                if g.coefficient(a).to_complex().norm() > LEAK_TOLERANCE {
                    return Err(Error::BreaksSymmetry(
                        "the Hamiltonian does not conserve the sector".into(),
                    ));
                }
            }
        } else {
            let leaks = (0..basis.n_segments()).into_par_iter().any(|s| {
                let (_, states) = basis.segment(s);
                states.iter().any(|i| {
                    !basis.contains(i ^ g.x)
                        && g.coefficient(i).to_complex().norm() > LEAK_TOLERANCE
                })
            });
            if leaks {
                return Err(Error::BreaksSymmetry(
                    "the Hamiltonian does not conserve the sector".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Whether to verify that a Pauli sum maps the sector into itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SymmetryCheck {
    /// Skip conservation checking (valid for expectation values, where leaking terms vanish).
    Skip,
    /// Fail with [`Error::BreaksSymmetry`] unless `H` maps the sector into itself.
    Enforce,
}

/// A Pauli sum acting on sector vectors.
struct SectorPauliSum<'a, T> {
    basis: &'a SectorBasis,
    diagonal: Vec<(usize, f64)>,
    groups: Vec<CompiledSectorGroup<T>>,
    /// Precomputed active `(segment, group)` lookups, when within memory budget.
    seg_groups: Option<SegmentGroupTable>,
    /// The diagonal per sector position, when tabulated.
    table: Option<Vec<f64>>,
}

impl<'a, T: Scalar> SectorPauliSum<'a, T> {
    /// With [`SymmetryCheck::Enforce`], fail with [`Error::BreaksSymmetry`]
    /// unless `H` maps the sector into itself.
    fn new(
        basis: &'a SectorBasis,
        hamiltonian: &PauliSum,
        imaginary: Imaginary,
        storage: DiagonalStorage,
        check: SymmetryCheck,
    ) -> Result<Self, Error> {
        let grouped = GroupedPauliSum::<T>::new(hamiltonian, basis.n_qubits(), imaginary)?;
        Self::from_grouped(basis, grouped, storage, check)
    }

    fn from_grouped(
        basis: &'a SectorBasis,
        grouped: GroupedPauliSum<T>,
        storage: DiagonalStorage,
        check: SymmetryCheck,
    ) -> Result<Self, Error> {
        if check == SymmetryCheck::Enforce {
            check_sector_conservation(basis, &grouped.groups)?;
        }
        let tabulate_diagonal = storage == DiagonalStorage::Tabulated;
        let low_bits = basis.low_bits();
        let groups: Vec<CompiledSectorGroup<T>> = grouped
            .groups
            .into_iter()
            .map(|g| CompiledSectorGroup::from_group(g, low_bits))
            .collect();
        let n_segs = basis.n_segments();
        let est_bytes = n_segs
            .saturating_mul(groups.len())
            .saturating_mul(std::mem::size_of::<SegmentGroup>());
        let seg_groups = (tabulate_diagonal
            && !groups.is_empty()
            && est_bytes <= SEGMENT_TABLE_BYTES)
            .then(|| {
                let mut offsets = Vec::with_capacity(n_segs + 1);
                let mut entries = Vec::new();
                offsets.push(0);
                for s in 0..n_segs {
                    let h = basis.segment_high(s);
                    for (g_idx, g) in groups.iter().enumerate() {
                        if let Some(sg) = g.resolve_segment(basis, h, g_idx as u32) {
                            entries.push(sg);
                        }
                    }
                    offsets.push(entries.len());
                }
                SegmentGroupTable { offsets, entries }
            });
        let table = (tabulate_diagonal && grouped.diagonal.len() > 1).then(|| {
            let mut table = vec![0.0; basis.dim()];
            for_each_segment_mut(basis, &mut table, |_, _, states, out| {
                for (d, j) in out.iter_mut().zip(states.iter()) {
                    *d = diagonal_entry(&grouped.diagonal, j);
                }
            });
            table
        });
        Ok(SectorPauliSum {
            basis,
            diagonal: grouped.diagonal,
            groups,
            seg_groups,
            table,
        })
    }

    /// Inner traversal for [`for_each_segment_group_term`](Self::for_each_segment_group_term),
    /// specialized per coefficient kernel so the hot loop stays monomorphized.
    #[inline(always)]
    fn scan_segment_group<U>(
        &self,
        sg: SegmentGroup,
        lows: &[u32],
        items: impl IntoIterator<Item = U>,
        psi: &[T],
        mut coeff_at: impl FnMut(usize) -> T,
        mut visit: impl FnMut(U, T),
    ) {
        let x_lo = self.groups[sg.group_idx as usize].x_lo;
        let target_offset = sg.target_offset;
        let target_class = sg.target_class;
        let low_class = self.basis.low_class();
        let rank = self.basis.rank();
        for (item, &l) in items.into_iter().zip(lows) {
            let lp = (l as usize) ^ x_lo;
            if low_class[lp] == target_class {
                visit(item, coeff_at(lp) * psi[target_offset + rank[lp] as usize]);
            }
        }
    }

    /// Visit every active `(item, term)` produced by `(sg, lows)` on `psi`,
    /// where `items` is zipped 1:1 with `lows` and `term = coeff * psi[target_idx]`.
    #[inline]
    fn for_each_segment_group_term<U>(
        &self,
        sg: SegmentGroup,
        lows: &[u32],
        items: impl IntoIterator<Item = U>,
        psi: &[T],
        visit: impl FnMut(U, T),
    ) {
        let group = &self.groups[sg.group_idx as usize];
        match (&group.coeff, sg.meta) {
            (SectorGroupCoeff::Const(c), SegmentMeta::Const) => {
                let c = *c;
                self.scan_segment_group(sg, lows, items, psi, |_| c, visit);
            }
            (
                SectorGroupCoeff::SingleTerm { z_lo, c, .. },
                SegmentMeta::SingleTerm { flip_sign },
            ) => {
                let c_eff = if flip_sign { -*c } else { *c };
                let z_lo = *z_lo;
                if z_lo == 0 {
                    self.scan_segment_group(sg, lows, items, psi, |_| c_eff, visit);
                } else {
                    self.scan_segment_group(
                        sg,
                        lows,
                        items,
                        psi,
                        |lp| {
                            if (lp & z_lo).count_ones() & 1 != 0 {
                                -c_eff
                            } else {
                                c_eff
                            }
                        },
                        visit,
                    );
                }
            }
            (
                SectorGroupCoeff::Lut {
                    lo_shifts,
                    lo_len,
                    lo_m0,
                    lo_m1,
                    lut,
                    ..
                },
                SegmentMeta::LutBase(base),
            ) => {
                let base = base as usize;
                match *lo_len {
                    0 => {
                        let c = lut[base];
                        self.scan_segment_group(sg, lows, items, psi, |_| c, visit);
                    }
                    1 => {
                        let sub = &lut[base..base + 2];
                        let m0 = *lo_m0;
                        self.scan_segment_group(
                            sg,
                            lows,
                            items,
                            psi,
                            |lp| sub[((lp & m0) != 0) as usize],
                            visit,
                        );
                    }
                    2 => {
                        let sub = &lut[base..base + 4];
                        let (m0, m1) = (*lo_m0, *lo_m1);
                        self.scan_segment_group(
                            sg,
                            lows,
                            items,
                            psi,
                            |lp| {
                                let idx = (((lp & m0) != 0) as usize)
                                    | ((((lp & m1) != 0) as usize) << 1);
                                sub[idx]
                            },
                            visit,
                        );
                    }
                    n => {
                        let sub = &lut[base..base + (1usize << n)];
                        let sh = &lo_shifts[..n as usize];
                        self.scan_segment_group(
                            sg,
                            lows,
                            items,
                            psi,
                            |lp| {
                                let mut idx = 0usize;
                                for (b, &s) in sh.iter().enumerate() {
                                    idx |= ((lp >> s) & 1) << b;
                                }
                                sub[idx]
                            },
                            visit,
                        );
                    }
                }
            }
            (SectorGroupCoeff::General(terms), SegmentMeta::GeneralHigh(h_prime)) => {
                let high_shifted = (h_prime as usize) << self.basis.low_bits();
                self.scan_segment_group(
                    sg,
                    lows,
                    items,
                    psi,
                    |lp| {
                        let i = high_shifted | lp;
                        terms
                            .iter()
                            .map(|&(z, c)| if (i & z).count_ones() & 1 != 0 { -c } else { c })
                            .sum::<T>()
                    },
                    visit,
                );
            }
            _ => unreachable!("SegmentMeta variant always matches SectorGroupCoeff"),
        }
    }

    /// Visit every active [`SegmentGroup`] for segment `seg_idx`.
    #[inline]
    fn for_each_segment_group(&self, seg_idx: usize, mut f: impl FnMut(SegmentGroup)) {
        if let Some(table) = &self.seg_groups {
            let range = table.offsets[seg_idx]..table.offsets[seg_idx + 1];
            for &sg in &table.entries[range] {
                f(sg);
            }
        } else {
            let h = self.basis.segment_high(seg_idx);
            for (g_idx, g) in self.groups.iter().enumerate() {
                if let Some(sg) = g.resolve_segment(self.basis, h, g_idx as u32) {
                    f(sg);
                }
            }
        }
    }

    /// Accumulate one active `(segment, group)` pair into `out`.
    #[inline]
    fn apply_segment_group(&self, sg: SegmentGroup, lows: &[u32], psi: &[T], out: &mut [T]) {
        self.for_each_segment_group_term(sg, lows, out.iter_mut(), psi, |o, term| {
            *o += term;
        });
    }

    /// Contribution of segment `seg_idx` to `⟨ψ|H|ψ⟩`.
    fn segment_expectation(&self, seg_idx: usize, psi: &[T]) -> f64 {
        let (start, states) = self.basis.segment(seg_idx);
        let lows = states.lows();
        let seg_psi = &psi[start..start + lows.len()];
        let mut sum = 0.0f64;
        if let Some(table) = &self.table {
            for (&d, &p) in table[start..start + lows.len()].iter().zip(seg_psi) {
                sum += d * p.norm_sqr();
            }
        } else if !self.diagonal.is_empty() {
            for (j, &p) in states.iter().zip(seg_psi) {
                sum += diagonal_entry(&self.diagonal, j) * p.norm_sqr();
            }
        }
        let re_term = |a: T, b: T| -> f64 {
            let (ac, bc) = (a.to_complex(), b.to_complex());
            ac.re * bc.re + ac.im * bc.im
        };
        self.for_each_segment_group(seg_idx, |sg| {
            self.for_each_segment_group_term(sg, lows, seg_psi.iter().copied(), psi, |pj, term| {
                sum += re_term(pj, term);
            });
        });
        sum
    }

    fn expectation(&self, psi: &[T]) -> f64 {
        let n_segs = self.basis.n_segments();
        if self.basis.dim() < SECTOR_PARALLEL_THRESHOLD || n_segs <= 1 {
            return (0..n_segs).map(|s| self.segment_expectation(s, psi)).sum();
        }
        // Per-segment sums, added in order so the result is reproducible.
        let parts: Vec<f64> = (0..n_segs)
            .into_par_iter()
            .map(|s| self.segment_expectation(s, psi))
            .collect();
        parts.into_iter().sum()
    }
}

impl<T: Scalar> LinearOperator<T> for SectorPauliSum<'_, T> {
    fn apply(&self, psi: &[T], out: &mut [T]) {
        for_each_segment_mut(self.basis, out, |seg_idx, start, states, out| {
            let lows = states.lows();
            if let Some(table) = &self.table {
                for ((o, &d), &p) in out
                    .iter_mut()
                    .zip(&table[start..start + lows.len()])
                    .zip(&psi[start..start + lows.len()])
                {
                    *o = T::from_real(d) * p;
                }
            } else if self.diagonal.is_empty() {
                out.fill(T::ZERO);
            } else {
                for ((o, j), &p) in out
                    .iter_mut()
                    .zip(states.iter())
                    .zip(&psi[start..start + lows.len()])
                {
                    *o = T::from_real(diagonal_entry(&self.diagonal, j)) * p;
                }
            }
            self.for_each_segment_group(seg_idx, |sg| {
                self.apply_segment_group(sg, lows, psi, out);
            });
        });
    }
}
