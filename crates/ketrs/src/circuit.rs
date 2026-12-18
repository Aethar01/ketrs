//! Backend-independent circuit representation.

use crate::classical::{Expr, Instruction};
use crate::error::Error;
use crate::gate::{Gate, Matrix2, Matrix4, adjoint};
use crate::mps::qudit::QuditMpo;
use crate::mps::qudit::circuit as qudit_gates;
use crate::observable::{Pauli, PauliString, PauliSum};
use crate::parameter::{Angle, Parameter};
use num_complex::Complex64 as C64;
use std::sync::Arc;

/// Parameterisable rotation family on mixed-dimension qudit sites (`d != 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QuditRotationKind {
    /// Spin-`s` rotation `exp(-i θ S_x)` (`s = (d - 1)/2`).
    Rx,
    /// Spin-`s` rotation `exp(-i θ S_y)` (`s = (d - 1)/2`).
    Ry,
    /// Spin-`s` rotation `exp(-i θ S_z)` (`s = (d - 1)/2`).
    Rz,
    /// Single-site diagonal phase `|j⟩ → exp(i θ j) |j⟩`.
    Phase,
    /// Two-site controlled phase `|a, b⟩ → exp(i θ a b) |a, b⟩`.
    CPhase,
}

/// One step of a circuit.
#[derive(Clone, Debug, PartialEq)]
pub enum Operation {
    /// A single-qubit gate.
    Gate {
        /// The gate.
        gate: Gate,
        /// Qubit it acts on.
        target: usize,
    },
    /// A single-qubit gate applied only when `control` is `|1⟩`.
    Controlled {
        /// The gate applied to `target`.
        gate: Gate,
        /// Control qubit.
        control: usize,
        /// Target qubit.
        target: usize,
    },
    /// A single-qubit gate applied to `target` where every one of
    /// `controls` is `|1⟩` (any number, including none). Toffoli is `X` with
    /// two controls.
    MultiControlled {
        /// The gate applied to `target`.
        gate: Gate,
        /// Control qubits.
        controls: Vec<usize>,
        /// Target qubit.
        target: usize,
    },
    /// Exchange two qubits.
    Swap(usize, usize),
    /// Exchange `a` and `b` where every one of `controls` is `|1⟩` (any
    /// number); Fredkin is one control.
    ControlledSwap {
        /// Control qubits.
        controls: Vec<usize>,
        /// First qubit exchanged.
        a: usize,
        /// Second qubit exchanged.
        b: usize,
    },
    /// An arbitrary two-qubit unitary.
    ///
    /// The matrix basis index is `2·b₁ + b₀`, where `bᵢ` is the value of
    /// `qubits[i]`, matching Qiskit's `UnitaryGate` on `[q0, q1]`.
    Unitary2 {
        /// The 4×4 matrix.
        matrix: Box<Matrix4>,
        /// The qubits, least significant first.
        qubits: [usize; 2],
    },
    /// `exp(-iθ/2 · P)` for a Pauli string `P` on any number of qubits, as
    /// in Qiskit's `rzz` or `PauliEvolutionGate` (which uses `θ = 2t`).
    ///
    /// Simulated directly rather than as a CNOT ladder, since
    /// `exp(-iθ/2·P) = cos(θ/2) I − i sin(θ/2) P`.
    PauliRotation {
        /// The Pauli string `P`.
        pauli: PauliString,
        /// The rotation angle θ.
        theta: f64,
    },
    /// Arbitrary single-qudit unitary on `target`, stored row-major as `d × d`.
    QuditUnitary1 {
        /// Target site index.
        target: usize,
        /// Row-major `d × d` unitary matrix.
        matrix: Vec<C64>,
    },
    /// Arbitrary two-qudit unitary on `sites = [a, b]` (`a != b`), stored
    /// row-major as `(d_a · d_b) × (d_a · d_b)` in tensor basis order
    /// `|p_a, p_b⟩` (index `p_a · d_b + p_b`).
    QuditUnitary2 {
        /// The two sites `[a, b]` (`a` most significant in the gate matrix).
        sites: [usize; 2],
        /// Row-major `(d_a · d_b) × (d_a · d_b)` unitary matrix.
        matrix: Vec<C64>,
    },
    /// Parameterisable qudit rotation (`Rx`, `Ry`, `Rz`, `Phase`, or `CPhase`)
    /// on 1 or 2 sites. On qubit (`d = 2`) sites, native `Gate` / `Controlled`
    /// variants are emitted instead.
    QuditRotation {
        /// Rotation family.
        kind: QuditRotationKind,
        /// Target site `[site]` (1-site) or `[control, target]` (`CPhase`).
        sites: Vec<usize>,
        /// Rotation angle θ.
        theta: f64,
    },
    /// Continuous-time Hamiltonian evolution `exp(-i H time)` under a
    /// [`QuditMpo`].
    Evolve {
        /// Hamiltonian MPO whose `dims` match the circuit.
        mpo: QuditMpo,
        /// Evolution time `t`.
        time: f64,
        /// Optional TDVP step count hint for [`QuditMps`](crate::QuditMps);
        /// `None` chooses automatically.
        steps: Option<usize>,
    },
    /// A unitary subcircuit repeated `count` times. Created automatically by
    /// [`Circuit::repeat`] and high-step [`Circuit::pauli_evolution`] so deep
    /// repeated circuits stay `O(1)` in memory and resource estimation while
    /// executing transparently on every backend.
    Repeat {
        /// The unitary subcircuit body (same `dims` as the enclosing circuit).
        body: Arc<Circuit>,
        /// Number of repetitions (`>= 1`).
        count: u64,
    },
}

/// Stack-backed iterator over the qubit/site indices an [`Operation`] acts on.
///
/// Allocates on the heap only for [`Operation::Repeat`], whose body may touch
/// an arbitrary deduplicated set of sites; all other operations iterate with
/// zero heap allocations.
#[derive(Clone, Debug)]
pub(crate) enum QubitIter<'a> {
    /// A borrowed prefix slice (empty for 1q/2q ops) followed by `0..=2` inline
    /// trailing sites.
    SliceAndInline {
        slice: &'a [usize],
        inline: [usize; 2],
        inline_pos: u8,
        inline_len: u8,
    },
    /// Sites from a [`PauliString`]'s `(qubit, Pauli)` slice.
    Pauli(&'a [(usize, Pauli)]),
    /// Contiguous range `0..n` (for [`Operation::Evolve`]).
    Range(std::ops::Range<usize>),
    /// Deduplicated site list for [`Operation::Repeat`].
    Owned(std::vec::IntoIter<usize>),
}

impl QubitIter<'_> {
    /// Whether `q` appears in the remaining sites of this iterator.
    #[inline]
    pub(crate) fn contains(&self, q: usize) -> bool {
        match self {
            QubitIter::SliceAndInline {
                slice,
                inline,
                inline_pos,
                inline_len,
            } => {
                slice.contains(&q)
                    || inline[*inline_pos as usize..*inline_len as usize].contains(&q)
            }
            QubitIter::Pauli(ops) => ops.iter().any(|&(p, _)| p == q),
            QubitIter::Range(r) => r.contains(&q),
            QubitIter::Owned(iter) => iter.as_slice().contains(&q),
        }
    }
}

impl Iterator for QubitIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        match self {
            QubitIter::SliceAndInline {
                slice,
                inline,
                inline_pos,
                inline_len,
            } => {
                if let Some((&first, rest)) = slice.split_first() {
                    *slice = rest;
                    Some(first)
                } else if *inline_pos < *inline_len {
                    let q = inline[*inline_pos as usize];
                    *inline_pos += 1;
                    Some(q)
                } else {
                    None
                }
            }
            QubitIter::Pauli(ops) => {
                let (&(q, _), rest) = ops.split_first()?;
                *ops = rest;
                Some(q)
            }
            QubitIter::Range(r) => r.next(),
            QubitIter::Owned(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len();
        (n, Some(n))
    }
}

impl ExactSizeIterator for QubitIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            QubitIter::SliceAndInline {
                slice,
                inline_pos,
                inline_len,
                ..
            } => slice.len() + usize::from(*inline_len - *inline_pos),
            QubitIter::Pauli(ops) => ops.len(),
            QubitIter::Range(r) => r.len(),
            QubitIter::Owned(iter) => iter.len(),
        }
    }
}

impl std::iter::FusedIterator for QubitIter<'_> {}

impl Operation {
    /// Stack-backed iterator over the qubits/sites this operation acts on.
    pub(crate) fn qubits_iter(&self) -> QubitIter<'_> {
        let fixed1 = |q: usize| QubitIter::SliceAndInline {
            slice: &[],
            inline: [q, 0],
            inline_pos: 0,
            inline_len: 1,
        };
        let fixed2 = |a: usize, b: usize| QubitIter::SliceAndInline {
            slice: &[],
            inline: [a, b],
            inline_pos: 0,
            inline_len: 2,
        };
        match self {
            Operation::Gate { target, .. } | Operation::QuditUnitary1 { target, .. } => {
                fixed1(*target)
            }
            Operation::Controlled {
                control, target, ..
            } => fixed2(*control, *target),
            Operation::Swap(a, b) => fixed2(*a, *b),
            Operation::Unitary2 { qubits, .. } => fixed2(qubits[0], qubits[1]),
            Operation::QuditUnitary2 { sites, .. } => fixed2(sites[0], sites[1]),
            Operation::PauliRotation { pauli, .. } => QubitIter::Pauli(pauli.ops()),
            Operation::MultiControlled {
                controls, target, ..
            } => QubitIter::SliceAndInline {
                slice: controls.as_slice(),
                inline: [*target, 0],
                inline_pos: 0,
                inline_len: 1,
            },
            Operation::ControlledSwap { controls, a, b } => QubitIter::SliceAndInline {
                slice: controls.as_slice(),
                inline: [*a, *b],
                inline_pos: 0,
                inline_len: 2,
            },
            Operation::QuditRotation { sites, .. } => QubitIter::SliceAndInline {
                slice: sites.as_slice(),
                inline: [0, 0],
                inline_pos: 0,
                inline_len: 0,
            },
            Operation::Evolve { mpo, .. } => QubitIter::Range(0..mpo.n_sites()),
            Operation::Repeat { body, .. } => {
                let mut seen = vec![false; body.n_qubits()];
                for op in body.ops() {
                    for q in op.qubits_iter() {
                        if q < seen.len() {
                            seen[q] = true;
                        }
                    }
                }
                let qs: Vec<usize> = seen
                    .into_iter()
                    .enumerate()
                    .filter_map(|(q, used)| used.then_some(q))
                    .collect();
                QubitIter::Owned(qs.into_iter())
            }
        }
    }

    /// The qubits this operation acts on.
    pub fn qubits(&self) -> Vec<usize> {
        self.qubits_iter().collect()
    }

    /// Whether this operation is one of the specialized `d = 2` qubit variants
    /// (including `Swap`, which works for any equal-dimension pair).
    pub(crate) fn is_qubit_op(&self) -> bool {
        match self {
            Operation::QuditUnitary1 { .. }
            | Operation::QuditUnitary2 { .. }
            | Operation::QuditRotation { .. }
            | Operation::Evolve { .. } => false,
            Operation::Repeat { body, .. } => body.is_qubit_only(),
            _ => true,
        }
    }

    /// Whether the operation is a multi-controlled one, which engines
    /// apply directly rather than as a matrix.
    pub(crate) fn is_multi_controlled(&self) -> bool {
        matches!(
            self,
            Operation::MultiControlled { .. } | Operation::ControlledSwap { .. }
        )
    }

    /// The operation in its plainest form: multi-controlled ones with at
    /// most one control (or swaps with none) as the ordinary operation.
    pub(crate) fn simplified(self) -> Operation {
        match self {
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => match controls[..] {
                [] => Operation::Gate { gate, target },
                [control] => Operation::Controlled {
                    gate,
                    control,
                    target,
                },
                _ => Operation::MultiControlled {
                    gate,
                    controls,
                    target,
                },
            },
            Operation::ControlledSwap { controls, a, b } if controls.is_empty() => {
                Operation::Swap(a, b)
            }
            op => op,
        }
    }

    /// Simplify `self` in place (see [`simplified`](Self::simplified)),
    /// returning whether the operation changed.
    pub(crate) fn simplify_in_place(&mut self) -> bool {
        let simplifiable = matches!(
            self,
            Operation::MultiControlled { controls, .. } if controls.len() <= 1
        ) || matches!(
            self,
            Operation::ControlledSwap { controls, .. } if controls.is_empty()
        );
        if !simplifiable {
            return false;
        }
        let prev = std::mem::replace(self, Operation::Swap(0, 0));
        *self = prev.simplified();
        true
    }

    /// A controlled swap as `CX(b, a)`, `X` on `b` controlled by `controls`
    /// and `a`, then `CX(b, a)` again.
    pub(crate) fn controlled_swap_parts(controls: &[usize], a: usize, b: usize) -> [Operation; 3] {
        let cx = Operation::Controlled {
            gate: Gate::X,
            control: b,
            target: a,
        };
        let middle = Operation::MultiControlled {
            gate: Gate::X,
            controls: controls.iter().copied().chain([a]).collect(),
            target: b,
        };
        [cx.clone(), middle, cx]
    }

    /// The operation as gates on at most two qubits, for engines that only
    /// take those. Multi-controlled gates use Barenco et al.'s recursion
    /// (Phys. Rev. A 52, 1995, lemma 7.5) with `V² = U`: `C(V)` from the
    /// last control, `Cᵏ⁻¹(X)` onto it, `C(V†)`, `Cᵏ⁻¹(X)`, `Cᵏ⁻¹(V)`. Exact,
    /// with `(3ᵏ − 1)/2` two-qubit gates for `k ≥ 1` controls.
    pub(crate) fn decompose(&self, out: &mut Vec<Operation>) {
        match self {
            Operation::ControlledSwap { controls, a, b } => {
                for part in Operation::controlled_swap_parts(controls, *a, *b) {
                    part.decompose(out);
                }
            }
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => match controls.as_slice() {
                [] => out.push(Operation::Gate {
                    gate: *gate,
                    target: *target,
                }),
                [control] => out.push(Operation::Controlled {
                    gate: *gate,
                    control: *control,
                    target: *target,
                }),
                [rest @ .., last] => {
                    let v = sqrt_2x2(&gate.matrix());
                    let flip = Operation::MultiControlled {
                        gate: Gate::X,
                        controls: rest.to_vec(),
                        target: *last,
                    };
                    let parts = [
                        Operation::Controlled {
                            gate: Gate::Unitary(v),
                            control: *last,
                            target: *target,
                        },
                        flip.clone(),
                        Operation::Controlled {
                            gate: Gate::Unitary(adjoint(&v)),
                            control: *last,
                            target: *target,
                        },
                        flip,
                        Operation::MultiControlled {
                            gate: Gate::Unitary(v),
                            controls: rest.to_vec(),
                            target: *target,
                        },
                    ];
                    for part in parts {
                        part.decompose(out);
                    }
                }
            },
            _ => out.push(self.clone()),
        }
    }

    /// The same operation with each qubit `q` moved to `map[q]`, a
    /// permutation of at least as many qubits as it uses.
    pub(crate) fn remapped(&self, map: &[usize]) -> Operation {
        let m = |q: &usize| map[*q];
        match self {
            Operation::Gate { gate, target } => Operation::Gate {
                gate: *gate,
                target: m(target),
            },
            Operation::Controlled {
                gate,
                control,
                target,
            } => Operation::Controlled {
                gate: *gate,
                control: m(control),
                target: m(target),
            },
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => Operation::MultiControlled {
                gate: *gate,
                controls: controls.iter().map(m).collect(),
                target: m(target),
            },
            Operation::Swap(a, b) => Operation::Swap(m(a), m(b)),
            Operation::ControlledSwap { controls, a, b } => Operation::ControlledSwap {
                controls: controls.iter().map(m).collect(),
                a: m(a),
                b: m(b),
            },
            Operation::Unitary2 { matrix, qubits } => Operation::Unitary2 {
                matrix: matrix.clone(),
                qubits: qubits.map(|q| map[q]),
            },
            Operation::PauliRotation { pauli, theta } => Operation::PauliRotation {
                pauli: pauli.remap(map).expect("map covers every qubit"),
                theta: *theta,
            },
            Operation::QuditUnitary1 { target, matrix } => Operation::QuditUnitary1 {
                target: m(target),
                matrix: matrix.clone(),
            },
            Operation::QuditUnitary2 { sites, matrix } => Operation::QuditUnitary2 {
                sites: sites.map(|q| map[q]),
                matrix: matrix.clone(),
            },
            Operation::QuditRotation { kind, sites, theta } => Operation::QuditRotation {
                kind: *kind,
                sites: sites.iter().map(m).collect(),
                theta: *theta,
            },
            Operation::Evolve { mpo, time, steps } => Operation::Evolve {
                mpo: mpo.clone(),
                time: *time,
                steps: *steps,
            },
            Operation::Repeat { body, count } => {
                let mut remapped = body.empty_like();
                for op in body.ops() {
                    remapped.ops.push(op.remapped(map));
                }
                remapped.bindings = body.bindings.clone();
                Operation::Repeat {
                    body: Arc::new(remapped),
                    count: *count,
                }
            }
        }
    }

    /// The highest qubit index this operation acts on, or 0 if it acts on
    /// none (an identity Pauli rotation, which is a global phase).
    pub fn max_qubit(&self) -> usize {
        match self {
            Operation::Gate { target, .. } | Operation::QuditUnitary1 { target, .. } => *target,
            Operation::Controlled {
                control, target, ..
            } => *control.max(target),
            Operation::Swap(a, b) => *a.max(b),
            Operation::Unitary2 { qubits, .. } => qubits[0].max(qubits[1]),
            Operation::QuditUnitary2 { sites, .. } => sites[0].max(sites[1]),
            Operation::QuditRotation { sites, .. } => sites.iter().copied().max().unwrap_or(0),
            Operation::PauliRotation { pauli, .. } => pauli.min_qubits().saturating_sub(1),
            Operation::Evolve { mpo, .. } => mpo.n_sites().saturating_sub(1),
            Operation::Repeat { body, .. } => body
                .ops()
                .iter()
                .map(Operation::max_qubit)
                .max()
                .unwrap_or(0),
            Operation::MultiControlled { .. } | Operation::ControlledSwap { .. } => {
                self.qubits_iter().max().unwrap_or(0)
            }
        }
    }

    /// Check that every qubit is in range and none is repeated.
    pub fn validate(&self, n_qubits: usize) -> Result<(), Error> {
        let mut iter = self.qubits_iter();
        let Some(q0) = iter.next() else {
            return Ok(());
        };
        if q0 >= n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit: q0,
                n_qubits,
            });
        }
        let Some(q1) = iter.next() else {
            return Ok(());
        };
        if q1 >= n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit: q1,
                n_qubits,
            });
        }
        if q1 == q0 {
            return Err(Error::DuplicateQubit(q1));
        }
        let mut seen = [0usize; 16];
        seen[0] = q0;
        seen[1] = q1;
        let mut len = 2usize;
        let mut overflow = Vec::new();
        for q in iter {
            if q >= n_qubits {
                return Err(Error::QubitOutOfRange { qubit: q, n_qubits });
            }
            if seen[..len].contains(&q) || overflow.contains(&q) {
                return Err(Error::DuplicateQubit(q));
            }
            if len < seen.len() {
                seen[len] = q;
                len += 1;
            } else {
                overflow.push(q);
            }
        }
        Ok(())
    }

    /// Check that every site index is valid and matches the site dimensions
    /// `dims`.
    pub fn validate_dims(&self, dims: &[usize]) -> Result<(), Error> {
        self.validate(dims.len())?;
        match self {
            Operation::Gate { .. }
            | Operation::Controlled { .. }
            | Operation::MultiControlled { .. }
            | Operation::ControlledSwap { .. }
            | Operation::Unitary2 { .. }
            | Operation::PauliRotation { .. } => {
                for q in self.qubits_iter() {
                    if dims[q] != 2 {
                        return Err(Error::InvalidArgument(format!(
                            "qubit operation on site {q} requires dimension 2, got {}",
                            dims[q]
                        )));
                    }
                }
            }
            Operation::Swap(a, b) => {
                if dims[*a] != dims[*b] {
                    return Err(Error::InvalidArgument(format!(
                        "swap requires equal site dimensions, got dims[{a}]={} and dims[{b}]={}",
                        dims[*a], dims[*b]
                    )));
                }
            }
            Operation::QuditUnitary1 { target, matrix } => {
                let d = dims[*target];
                if matrix.len() != d * d {
                    return Err(Error::InvalidArgument(format!(
                        "single-site unitary on site {target} (d={d}) expects {} entries, got {}",
                        d * d,
                        matrix.len()
                    )));
                }
            }
            Operation::QuditUnitary2 { sites, matrix } => {
                let da = dims[sites[0]];
                let db = dims[sites[1]];
                let n = da * db;
                if matrix.len() != n * n {
                    return Err(Error::InvalidArgument(format!(
                        "two-site unitary on sites ({}, {}) (dims {da}, {db}) expects {} entries, got {}",
                        sites[0],
                        sites[1],
                        n * n,
                        matrix.len()
                    )));
                }
            }
            Operation::QuditRotation { kind, sites, theta } => {
                if !theta.is_finite() {
                    return Err(Error::InvalidArgument(
                        "rotation angle must be finite".into(),
                    ));
                }
                let expected = match kind {
                    QuditRotationKind::CPhase => 2,
                    _ => 1,
                };
                if sites.len() != expected {
                    return Err(Error::InvalidArgument(format!(
                        "{kind:?} expects {expected} site(s), got {}",
                        sites.len()
                    )));
                }
            }
            Operation::Evolve { mpo, time, .. } => {
                if !time.is_finite() {
                    return Err(Error::InvalidArgument(
                        "evolution time must be finite".into(),
                    ));
                }
                if mpo.site_dims().as_slice() != dims {
                    return Err(Error::InvalidArgument(format!(
                        "MPO dims {:?} do not match circuit dims {:?}",
                        mpo.site_dims(),
                        dims
                    )));
                }
            }
            Operation::Repeat { body, count } => {
                if *count == 0 {
                    return Err(Error::InvalidArgument(
                        "repeat count must be at least 1".into(),
                    ));
                }
                if !body.is_unitary() {
                    return Err(Error::InvalidArgument("repeat body must be unitary".into()));
                }
                if body.dims() != dims {
                    return Err(Error::InvalidArgument(format!(
                        "repeat body dims {:?} do not match circuit dims {:?}",
                        body.dims(),
                        dims
                    )));
                }
            }
        }
        Ok(())
    }

    /// Return the rotation angle of a parametrisable operation, if any.
    pub(crate) fn angle(&self) -> Option<f64> {
        match self {
            Operation::Gate { gate, .. }
            | Operation::Controlled { gate, .. }
            | Operation::MultiControlled { gate, .. } => match *gate {
                Gate::Rx(v) | Gate::Ry(v) | Gate::Rz(v) | Gate::Phase(v) => Some(v),
                _ => None,
            },
            Operation::PauliRotation { theta, .. } | Operation::QuditRotation { theta, .. } => {
                Some(*theta)
            }
            _ => None,
        }
    }

    /// Return a copy of this operation with its rotation angle replaced by `value`.
    pub(crate) fn with_angle(&self, value: f64) -> Operation {
        let mut op = self.clone();
        op.set_angle(value);
        op
    }

    /// Replace the rotation angle of a parametrisable operation.
    pub(crate) fn set_angle(&mut self, value: f64) {
        match self {
            Operation::Gate { gate, .. }
            | Operation::Controlled { gate, .. }
            | Operation::MultiControlled { gate, .. } => {
                *gate = match gate {
                    Gate::Rx(_) => Gate::Rx(value),
                    Gate::Ry(_) => Gate::Ry(value),
                    Gate::Rz(_) => Gate::Rz(value),
                    Gate::Phase(_) => Gate::Phase(value),
                    _ => unreachable!("only rotations take parameters"),
                }
            }
            Operation::PauliRotation { theta, .. } | Operation::QuditRotation { theta, .. } => {
                *theta = value
            }
            _ => unreachable!("only rotations take parameters"),
        }
    }

    /// Lowercase operation name used by resource estimation and gate counts.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Operation::Gate { gate, .. } => match gate {
                Gate::H => "h",
                Gate::X => "x",
                Gate::Y => "y",
                Gate::Z => "z",
                Gate::S => "s",
                Gate::Sdg => "sdg",
                Gate::T => "t",
                Gate::Tdg => "tdg",
                Gate::Rx(_) => "rx",
                Gate::Ry(_) => "ry",
                Gate::Rz(_) => "rz",
                Gate::Phase(_) => "p",
                Gate::U { .. } => "u",
                Gate::Unitary(_) => "unitary",
            },
            Operation::Controlled { gate, .. } => match gate {
                Gate::X => "cx",
                Gate::Y => "cy",
                Gate::Z => "cz",
                Gate::H => "ch",
                Gate::Rx(_) => "crx",
                Gate::Ry(_) => "cry",
                Gate::Rz(_) => "crz",
                Gate::Phase(_) => "cp",
                _ => "cu",
            },
            Operation::MultiControlled { gate, controls, .. } => match (gate, controls.len()) {
                (Gate::X, 2) => "ccx",
                (Gate::X, _) => "mcx",
                (Gate::Phase(_), _) => "mcp",
                _ => "multi_controlled",
            },
            Operation::Swap(..) => "swap",
            Operation::ControlledSwap { controls, .. } => {
                if controls.len() == 1 {
                    "cswap"
                } else {
                    "controlled_swap"
                }
            }
            Operation::Unitary2 { .. } => "unitary2",
            Operation::PauliRotation { pauli, .. } => match pauli.ops() {
                [(_, Pauli::X), (_, Pauli::X)] => "rxx",
                [(_, Pauli::Y), (_, Pauli::Y)] => "ryy",
                [(_, Pauli::Z), (_, Pauli::Z)] => "rzz",
                [(_, Pauli::Z), (_, Pauli::X)] | [(_, Pauli::X), (_, Pauli::Z)] => "rzx",
                _ => "pauli_rotation",
            },
            Operation::QuditUnitary1 { .. } => "qudit_unitary1",
            Operation::QuditUnitary2 { .. } => "qudit_unitary2",
            Operation::QuditRotation { kind, .. } => match kind {
                QuditRotationKind::Rx => "rx",
                QuditRotationKind::Ry => "ry",
                QuditRotationKind::Rz => "rz",
                QuditRotationKind::Phase => "p",
                QuditRotationKind::CPhase => "cp",
            },
            Operation::Evolve { .. } => "evolve",
            Operation::Repeat { .. } => "repeat",
        }
    }

    /// The inverse operation.
    pub fn inverse(&self) -> Operation {
        match self {
            Operation::Gate { gate, target } => Operation::Gate {
                gate: gate.inverse(),
                target: *target,
            },
            Operation::Controlled {
                gate,
                control,
                target,
            } => Operation::Controlled {
                gate: gate.inverse(),
                control: *control,
                target: *target,
            },
            Operation::Swap(a, b) => Operation::Swap(*a, *b),
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => Operation::MultiControlled {
                gate: gate.inverse(),
                controls: controls.clone(),
                target: *target,
            },
            Operation::ControlledSwap { .. } => self.clone(),
            Operation::Unitary2 { matrix, qubits } => Operation::Unitary2 {
                matrix: Box::new(adjoint::<4>(matrix)),
                qubits: *qubits,
            },
            Operation::PauliRotation { pauli, theta } => Operation::PauliRotation {
                pauli: pauli.clone(),
                theta: -theta,
            },
            Operation::QuditUnitary1 { target, matrix } => Operation::QuditUnitary1 {
                target: *target,
                matrix: adjoint_flat(matrix),
            },
            Operation::QuditUnitary2 { sites, matrix } => Operation::QuditUnitary2 {
                sites: *sites,
                matrix: adjoint_flat(matrix),
            },
            Operation::QuditRotation { kind, sites, theta } => Operation::QuditRotation {
                kind: *kind,
                sites: sites.clone(),
                theta: -*theta,
            },
            Operation::Evolve { mpo, time, steps } => Operation::Evolve {
                mpo: mpo.clone(),
                time: -*time,
                steps: *steps,
            },
            Operation::Repeat { body, count } => Operation::Repeat {
                body: Arc::new(body.inverse()),
                count: *count,
            },
        }
    }
}

/// A sequence of operations on a register of qubits (`d = 2`, the default) or
/// mixed-dimension qudits (`dims = [d_0, d_1, …]`).
///
/// Write one circuit and run it on any compatible engine:
/// - Pure-qubit circuits (`dims == [2; n]`) run on `Statevector`,
///   `GpuStatevector`, `Mps`, `DensityMatrix`, `Circuit::optimize`, and
///   OpenQASM 3 export, as well as `QuditStatevector` and `QuditMps`.
/// - Mixed-dimension circuits run natively on `QuditStatevector` and
///   `QuditMps`, or compile to a pure-qubit circuit via
///   [`to_qubit_circuit`](Circuit::to_qubit_circuit) for qubit backends and
///   hardware export.
///
/// Builder methods take arguments in Qiskit's order (angle first, then
/// control, then target) and panic on invalid sites. Use [`Circuit::push`]
/// for a fallible version.
///
/// A circuit also carries a global phase `e^{iφ}`, as in Qiskit, so that
/// circuits differing only by phase (such as `Rz` and `P`) simulate exactly.
///
/// Rotation angles may depend on [`Parameter`]s (see [`Circuit::parameter`]).
/// A circuit with parameters must be [`bind`](Circuit::bind)-ed to values
/// before it is simulated.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Circuit {
    dims: Vec<usize>,
    ops: Vec<Operation>,
    global_phase: f64,
    n_parameters: usize,
    /// Which operation angles depend on parameters, in operation order.
    bindings: Vec<Binding>,
    n_clbits: usize,
    /// Measurements, resets and classical control, each placed before the
    /// gate at its position (`len()` for the end), in order.
    instructions: Vec<(usize, Instruction)>,
}

/// Operation `op`'s angle is `scale·values[parameter] + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Binding {
    pub op: usize,
    pub parameter: usize,
    pub scale: f64,
    pub offset: f64,
}

impl Circuit {
    /// An empty circuit on `n_qubits` qubits (`d = 2` on every site).
    pub fn new(n_qubits: usize) -> Self {
        Circuit {
            dims: vec![2; n_qubits],
            ..Default::default()
        }
    }

    /// An empty circuit on `n_qubits` qubits (`d = 2` on every site) and
    /// `n_clbits` classical bits.
    pub fn with_clbits(n_qubits: usize, n_clbits: usize) -> Self {
        Circuit {
            dims: vec![2; n_qubits],
            n_clbits,
            ..Default::default()
        }
    }

    /// An empty circuit with per-site local Hilbert-space dimensions `dims`.
    pub fn from_dims(dims: Vec<usize>) -> Result<Self, Error> {
        Self::from_dims_with_clbits(dims, 0)
    }

    /// An empty circuit with per-site local dimensions `dims` and `n_clbits`
    /// classical bits.
    pub fn from_dims_with_clbits(dims: Vec<usize>, n_clbits: usize) -> Result<Self, Error> {
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has dimension 0; dimensions must be >= 1"
                )));
            }
        }
        Ok(Circuit {
            dims,
            n_clbits,
            ..Default::default()
        })
    }

    /// Per-site local Hilbert-space dimensions `[d_0, d_1, …]`.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Number of sites (qubits or qudits) in the register.
    pub fn n_sites(&self) -> usize {
        self.dims.len()
    }

    /// Local dimension of `site`, or an error if out of range.
    pub fn site_dim(&self, site: usize) -> Result<usize, Error> {
        self.dims.get(site).copied().ok_or(Error::QubitOutOfRange {
            qubit: site,
            n_qubits: self.dims.len(),
        })
    }

    /// Whether every site in the register is a qubit (`d = 2`).
    pub fn is_qubit(&self) -> bool {
        self.dims.iter().all(|&d| d == 2)
    }

    /// Whether every site is a qubit (`d = 2`) and every operation (including
    /// inside nested control-flow blocks) is a discrete qubit operation.
    pub fn is_qubit_only(&self) -> bool {
        self.check_qubit_only("Circuit").is_ok()
    }

    /// Check that this circuit uses only qubit (`d = 2`) sites and discrete
    /// qubit operations, returning a descriptive error for qubit-only engines.
    pub(crate) fn check_qubit_only(&self, engine: &str) -> Result<(), Error> {
        if !self.is_qubit() {
            return Err(Error::InvalidArgument(format!(
                "{engine} requires qubit (d=2) sites, got dims {:?}; \
                 run on a mixed-dimension engine (Statevector/MPS in Python; \
                 QuditStatevector/QuditMps in Rust) or lower with to_qubit_circuit()",
                self.dims
            )));
        }
        for op in &self.ops {
            if let Operation::Repeat { body, .. } = op {
                body.check_qubit_only(engine)?;
                continue;
            }
            if let Operation::Evolve { .. } = op {
                return Err(Error::InvalidArgument(format!(
                    "{engine} does not execute continuous-time MPO evolve() operations; \
                     run on Statevector/MPS (Python) or QuditStatevector/QuditMps (Rust)"
                )));
            }
            if !op.is_qubit_op() {
                return Err(Error::InvalidArgument(format!(
                    "{engine} requires qubit operations; \
                     run on a mixed-dimension engine or lower with to_qubit_circuit()"
                )));
            }
        }
        for (_, inst) in &self.instructions {
            match inst {
                Instruction::IfElse {
                    then, otherwise, ..
                } => {
                    then.check_qubit_only(engine)?;
                    otherwise.check_qubit_only(engine)?;
                }
                Instruction::While { body, .. } => body.check_qubit_only(engine)?,
                Instruction::For { passes } => {
                    for p in passes {
                        p.check_qubit_only(engine)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Number of classical bits.
    #[must_use]
    pub fn n_clbits(&self) -> usize {
        self.n_clbits
    }

    /// The measurements, resets and classical control, each with the number
    /// of gates before it.
    pub fn instructions(&self) -> &[(usize, Instruction)] {
        &self.instructions
    }

    /// Whether the circuit is only gates: no measurement, reset or
    /// classical control. Engines' `run` methods need this.
    pub fn is_unitary(&self) -> bool {
        self.instructions.is_empty()
    }

    /// An error for engines that run only unitary circuits.
    pub(crate) fn check_unitary(&self) -> Result<(), Error> {
        if self.is_unitary() {
            return Ok(());
        }
        Err(Error::InvalidArgument(
            "circuit has measurements, resets or classical control; run it with \
             run_trajectory or sample_circuit"
                .into(),
        ))
    }

    /// Gates `from..to` as their own circuit (same qubits, bits and
    /// parameters, no instructions or global phase).
    pub(crate) fn slice(&self, from: usize, to: usize) -> Circuit {
        Circuit {
            dims: self.dims.clone(),
            ops: self.ops[from..to].to_vec(),
            global_phase: 0.0,
            n_parameters: self.n_parameters,
            bindings: self
                .bindings
                .iter()
                .filter(|b| (from..to).contains(&b.op))
                .map(|b| Binding {
                    op: b.op - from,
                    ..*b
                })
                .collect(),
            n_clbits: self.n_clbits,
            instructions: Vec::new(),
        }
    }

    /// Append a measurement, reset or classical control after checking its
    /// qubits and bits.
    pub fn push_instruction(&mut self, instruction: Instruction) -> Result<&mut Self, Error> {
        let n_qubits = self.dims.len();
        let qubit_ok = |q: usize| {
            if q < n_qubits {
                Ok(())
            } else {
                Err(Error::QubitOutOfRange { qubit: q, n_qubits })
            }
        };
        let clbit_ok = |c: usize| {
            if c < self.n_clbits {
                Ok(())
            } else {
                Err(Error::InvalidArgument(format!(
                    "classical bit {c} out of range for {} bits",
                    self.n_clbits
                )))
            }
        };
        match &instruction {
            Instruction::Measure { qubit, clbit } => {
                qubit_ok(*qubit)?;
                clbit_ok(*clbit)?;
            }
            Instruction::Reset { qubit } => qubit_ok(*qubit)?,
            Instruction::Assign { clbit, value } => {
                clbit_ok(*clbit)?;
                value.validate(self.n_clbits)?;
            }
            Instruction::IfElse {
                condition,
                then,
                otherwise,
            } => {
                condition.validate(self.n_clbits)?;
                for body in [then, otherwise] {
                    self.check_block(body)?;
                }
            }
            Instruction::While { condition, body } => {
                condition.validate(self.n_clbits)?;
                self.check_block(body)?;
            }
            Instruction::For { passes } => {
                for body in passes {
                    self.check_block(body)?;
                }
            }
            Instruction::Break | Instruction::Continue => {}
        }
        self.instructions.push((self.ops.len(), instruction));
        Ok(self)
    }

    /// A branch or loop body must have this circuit's sites, at most its
    /// classical bits, and at most its parameters.
    fn check_block(&self, body: &Circuit) -> Result<(), Error> {
        if body.dims != self.dims || body.n_clbits > self.n_clbits {
            return Err(Error::InvalidArgument(
                "a block must have the circuit's sites and at most its classical bits".into(),
            ));
        }
        if body.n_parameters > self.n_parameters {
            return Err(Error::InvalidArgument(format!(
                "a block references {} parameters, but the enclosing circuit has only {}",
                body.n_parameters, self.n_parameters
            )));
        }
        Ok(())
    }

    fn add_instruction(&mut self, instruction: Instruction) -> &mut Self {
        if let Err(e) = self.push_instruction(instruction) {
            panic!("invalid instruction: {e}");
        }
        self
    }

    /// Measure `qubit` into classical bit `clbit`.
    pub fn measure(&mut self, qubit: usize, clbit: usize) -> &mut Self {
        self.add_instruction(Instruction::Measure { qubit, clbit })
    }

    /// Measure every qubit `q` into classical bit `q`, adding classical bits
    /// if there are fewer than qubits.
    pub fn measure_all(&mut self) -> &mut Self {
        let n = self.dims.len();
        self.n_clbits = self.n_clbits.max(n);
        for q in 0..n {
            self.measure(q, q);
        }
        self
    }

    /// Set classical bit `clbit` to whether `value` (a
    /// [`Condition`](crate::Condition) or any [`Expr`]) is nonzero, as
    /// `c[clbit] = value;` in OpenQASM 3.
    pub fn assign(&mut self, clbit: usize, value: impl Into<Expr>) -> &mut Self {
        self.add_instruction(Instruction::Assign {
            clbit,
            value: value.into(),
        })
    }

    /// Measure `qubit` and set it to `|0⟩`.
    pub fn reset(&mut self, qubit: usize) -> &mut Self {
        self.add_instruction(Instruction::Reset { qubit })
    }

    /// Run `then` if `condition` (a [`Condition`](crate::Condition) or
    /// any [`Expr`]) holds, else `otherwise` (or nothing). The branches use
    /// the same qubits and classical bits as this circuit.
    pub fn if_test(
        &mut self,
        condition: impl Into<Expr>,
        then: Circuit,
        otherwise: Option<Circuit>,
    ) -> &mut Self {
        let otherwise = otherwise.unwrap_or_else(|| Circuit {
            dims: self.dims.clone(),
            n_clbits: self.n_clbits,
            ..Default::default()
        });
        self.add_instruction(Instruction::IfElse {
            condition: condition.into(),
            then: Box::new(then),
            otherwise: Box::new(otherwise),
        })
    }

    /// Run `body` while `condition` holds. The body uses the same qubits and
    /// classical bits as this circuit, and normally measures into the bits
    /// the condition reads.
    pub fn while_loop(&mut self, condition: impl Into<Expr>, body: Circuit) -> &mut Self {
        self.add_instruction(Instruction::While {
            condition: condition.into(),
            body: Box::new(body),
        })
    }

    /// Run each circuit of `passes` in turn, as a `for` loop whose bodies
    /// may [`break_loop`](Self::break_loop) or
    /// [`continue_loop`](Self::continue_loop). Each pass uses the same
    /// qubits and classical bits as this circuit.
    pub fn for_loop(&mut self, passes: Vec<Circuit>) -> &mut Self {
        self.add_instruction(Instruction::For { passes })
    }

    /// Leave the innermost enclosing loop. Only valid inside a loop body
    /// (possibly within `if_test` branches there); running it anywhere
    /// else is an error.
    pub fn break_loop(&mut self) -> &mut Self {
        self.add_instruction(Instruction::Break)
    }

    /// Go on to the innermost enclosing loop's next pass (re-testing a
    /// `while` loop's condition). Only valid inside a loop body.
    pub fn continue_loop(&mut self) -> &mut Self {
        self.add_instruction(Instruction::Continue)
    }

    /// Create a new parameter. Its index is the position of its value in
    /// [`bind`](Self::bind).
    pub fn parameter(&mut self) -> Parameter {
        self.n_parameters += 1;
        Parameter(self.n_parameters - 1)
    }

    /// Create `n` new parameters.
    pub fn parameters(&mut self, n: usize) -> Vec<Parameter> {
        (0..n).map(|_| self.parameter()).collect()
    }

    /// Number of parameters; [`bind`](Self::bind) takes this many values.
    #[must_use]
    pub fn n_parameters(&self) -> usize {
        self.n_parameters
    }

    /// The parameter-dependent angles, in operation order.
    pub(crate) fn bindings(&self) -> &[Binding] {
        &self.bindings
    }

    /// A circuit with the same width, phase and parameters but no
    /// operations.
    pub(crate) fn empty_like(&self) -> Circuit {
        Circuit {
            dims: self.dims.clone(),
            global_phase: self.global_phase,
            n_parameters: self.n_parameters,
            n_clbits: self.n_clbits,
            ..Default::default()
        }
    }

    /// Append a valid operation, keeping all its parameter bindings if any.
    pub(crate) fn push_with_bindings(
        &mut self,
        op: Operation,
        bindings: impl IntoIterator<Item = Binding>,
    ) {
        op.validate_dims(&self.dims)
            .expect("operation uses the circuit's sites");
        let idx = self.ops.len();
        for b in bindings {
            self.bindings.push(Binding { op: idx, ..b });
        }
        self.ops.push(op);
    }

    /// The same circuit with every parameter replaced by its value.
    pub fn bind(&self, values: &[f64]) -> Result<Circuit, Error> {
        if values.len() != self.n_parameters {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} parameters, got {} values",
                self.n_parameters,
                values.len()
            )));
        }
        debug_assert!(
            self.bindings.is_sorted_by_key(|b| b.op),
            "Circuit bindings must be sorted by operation index"
        );
        let mut ops = self.ops.clone();
        let mut i = 0;
        while i < self.bindings.len() {
            let op_idx = self.bindings[i].op;
            let mut angle = 0.0;
            while i < self.bindings.len() && self.bindings[i].op == op_idx {
                let b = &self.bindings[i];
                angle += b.scale * values[b.parameter] + b.offset;
                i += 1;
            }
            ops[op_idx].set_angle(angle);
        }
        for op in &mut ops {
            if let Operation::Repeat { body, count } = op
                && body.n_parameters() > 0
            {
                if body.n_parameters() > values.len() {
                    return Err(Error::InvalidArgument(format!(
                        "repeat body expects {} parameters, got {}",
                        body.n_parameters(),
                        values.len()
                    )));
                }
                let bound_body = body.bind(&values[..body.n_parameters()])?;
                *op = Operation::Repeat {
                    body: Arc::new(bound_body),
                    count: *count,
                };
            }
        }
        // Branches share the parameters, by index.
        let instructions = self
            .instructions
            .iter()
            .map(|(position, instruction)| {
                let instruction = match instruction {
                    Instruction::IfElse {
                        condition,
                        then,
                        otherwise,
                    } => Instruction::IfElse {
                        condition: condition.clone(),
                        then: Box::new(then.bind(&values[..then.n_parameters])?),
                        otherwise: Box::new(otherwise.bind(&values[..otherwise.n_parameters])?),
                    },
                    Instruction::While { condition, body } => Instruction::While {
                        condition: condition.clone(),
                        body: Box::new(body.bind(&values[..body.n_parameters])?),
                    },
                    Instruction::For { passes } => Instruction::For {
                        passes: passes
                            .iter()
                            .map(|body| body.bind(&values[..body.n_parameters]))
                            .collect::<Result<_, _>>()?,
                    },
                    other => other.clone(),
                };
                Ok((*position, instruction))
            })
            .collect::<Result<_, Error>>()?;
        Ok(Circuit {
            dims: self.dims.clone(),
            ops,
            global_phase: self.global_phase,
            n_parameters: 0,
            bindings: Vec::new(),
            n_clbits: self.n_clbits,
            instructions,
        })
    }

    /// Number of sites (qubits or qudits).
    #[must_use]
    pub fn n_qubits(&self) -> usize {
        self.dims.len()
    }

    /// The operations, in order.
    pub fn ops(&self) -> &[Operation] {
        &self.ops
    }

    /// The global phase φ, in radians.
    pub fn global_phase(&self) -> f64 {
        self.global_phase
    }

    /// Set the global phase φ, in radians.
    pub fn set_global_phase(&mut self, phase: f64) -> &mut Self {
        self.global_phase = phase;
        self
    }

    /// Number of operations.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the circuit has no operations.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Append an operation after checking its sites and dimensions.
    pub fn push(&mut self, op: Operation) -> Result<&mut Self, Error> {
        op.validate_dims(&self.dims)?;
        if let Operation::Repeat { body, .. } = &op {
            body.check_unitary()?;
            self.n_parameters = self.n_parameters.max(body.n_parameters());
            self.n_clbits = self.n_clbits.max(body.n_clbits());
        }
        self.ops.push(op);
        Ok(self)
    }

    /// Whether this circuit (or any nested block) contains [`Operation::Repeat`]
    /// nodes.
    pub fn has_repeats(&self) -> bool {
        if self
            .ops
            .iter()
            .any(|op| matches!(op, Operation::Repeat { .. }))
        {
            return true;
        }
        self.instructions.iter().any(|(_, inst)| match inst {
            Instruction::IfElse {
                then, otherwise, ..
            } => then.has_repeats() || otherwise.has_repeats(),
            Instruction::While { body, .. } => body.has_repeats(),
            Instruction::For { passes } => passes.iter().any(Circuit::has_repeats),
            _ => false,
        })
    }

    /// Return a unitary circuit that applies `self` `count` times, stored in
    /// `O(1)` space via [`Operation::Repeat`] without copying gates.
    pub fn repeat(&self, count: u64) -> Result<Circuit, Error> {
        self.check_unitary()?;
        if count == 0 {
            let mut empty = self.empty_like();
            empty.global_phase = 0.0;
            return Ok(empty);
        }
        if count == 1 {
            return Ok(self.clone());
        }
        if self.ops.is_empty() {
            let mut empty = self.empty_like();
            empty.global_phase = self.global_phase * count as f64;
            return Ok(empty);
        }
        // Collapse nested repeats when counts fit in u64: (U^a)^b = U^(a*b).
        if self.ops.len() == 1
            && self.global_phase == 0.0
            && let Operation::Repeat { body, count: inner } = &self.ops[0]
            && let Some(total) = inner.checked_mul(count)
        {
            let mut out = self.empty_like();
            out.global_phase = 0.0;
            out.ops.push(Operation::Repeat {
                body: Arc::clone(body),
                count: total,
            });
            return Ok(out);
        }
        let mut out = self.empty_like();
        out.global_phase = 0.0;
        out.ops.push(Operation::Repeat {
            body: Arc::new(self.clone()),
            count,
        });
        Ok(out)
    }

    /// Recursively expand every [`Operation::Repeat`] into a flat [`Circuit`].
    ///
    /// Fails if the expanded operation count exceeds `10_000_000` to prevent
    /// accidental out-of-memory expansion of large FTQC circuits; use
    /// [`estimate_resources`](Self::estimate_resources) on repeated circuits
    /// directly instead.
    pub fn flatten(&self) -> Result<Circuit, Error> {
        const MAX_FLAT_OPS: usize = 10_000_000;
        if !self.has_repeats() {
            return Ok(self.clone());
        }
        let mut out = self.empty_like();
        out.global_phase = self.global_phase;
        let mut bindings_by_op: Vec<Vec<Binding>> = vec![Vec::new(); self.ops.len()];
        for &b in &self.bindings {
            bindings_by_op[b.op].push(b);
        }
        let mut inst_iter = self.instructions.iter().peekable();
        for (k, op) in self.ops.iter().enumerate() {
            while let Some((_, inst)) = inst_iter.next_if(|(at, _)| *at <= k) {
                let pos = out.ops.len();
                let flat_inst = match inst {
                    Instruction::IfElse {
                        condition,
                        then,
                        otherwise,
                    } => Instruction::IfElse {
                        condition: condition.clone(),
                        then: Box::new(then.flatten()?),
                        otherwise: Box::new(otherwise.flatten()?),
                    },
                    Instruction::While { condition, body } => Instruction::While {
                        condition: condition.clone(),
                        body: Box::new(body.flatten()?),
                    },
                    Instruction::For { passes } => Instruction::For {
                        passes: passes
                            .iter()
                            .map(Circuit::flatten)
                            .collect::<Result<_, _>>()?,
                    },
                    other => other.clone(),
                };
                out.instructions.push((pos, flat_inst));
            }
            if let Operation::Repeat { body, count } = op {
                if *count == 0 {
                    continue;
                }
                let flat_body = body.flatten()?;
                let body_len = flat_body.ops.len();
                if body_len == 0 {
                    out.global_phase += flat_body.global_phase * (*count as f64);
                    continue;
                }
                let added = (body_len as u128).saturating_mul(*count as u128);
                if (out.ops.len() as u128).saturating_add(added) > MAX_FLAT_OPS as u128 {
                    return Err(Error::InvalidArgument(format!(
                        "flattening circuit would produce more than {MAX_FLAT_OPS} operations; \
                         keep it repeated or run estimate_resources()"
                    )));
                }
                for _ in 0..*count {
                    out.extend(&flat_body)?;
                }
            } else {
                let op_bindings = std::mem::take(&mut bindings_by_op[k]);
                out.push_with_bindings(op.clone(), op_bindings);
            }
        }
        for (_, inst) in inst_iter {
            let pos = out.ops.len();
            let flat_inst = match inst {
                Instruction::IfElse {
                    condition,
                    then,
                    otherwise,
                } => Instruction::IfElse {
                    condition: condition.clone(),
                    then: Box::new(then.flatten()?),
                    otherwise: Box::new(otherwise.flatten()?),
                },
                Instruction::While { condition, body } => Instruction::While {
                    condition: condition.clone(),
                    body: Box::new(body.flatten()?),
                },
                Instruction::For { passes } => Instruction::For {
                    passes: passes
                        .iter()
                        .map(Circuit::flatten)
                        .collect::<Result<_, _>>()?,
                },
                other => other.clone(),
            };
            out.instructions.push((pos, flat_inst));
        }
        Ok(out)
    }

    /// Append every operation of `other`, which must have the same site
    /// dimensions. Consecutive identical [`Operation::Repeat`] blocks coalesce
    /// automatically.
    pub fn extend(&mut self, other: &Circuit) -> Result<&mut Self, Error> {
        if other.dims.len() != self.dims.len() {
            return Err(Error::QubitCountMismatch {
                expected: self.dims.len(),
                found: other.dims.len(),
            });
        }
        if other.dims != self.dims {
            return Err(Error::InvalidArgument(format!(
                "cannot extend circuit with dims {:?} by circuit with dims {:?}",
                self.dims, other.dims
            )));
        }
        // Coalesce consecutive identical Repeat blocks when no instructions intervene.
        if other.instructions.is_empty()
            && other.ops.len() == 1
            && other.global_phase == 0.0
            && other.bindings.is_empty()
            && self
                .instructions
                .last()
                .is_none_or(|(pos, _)| *pos < self.ops.len())
            && let (
                Some(Operation::Repeat {
                    body: prev_body,
                    count: prev_count,
                }),
                Operation::Repeat {
                    body: next_body,
                    count: next_count,
                },
            ) = (self.ops.last_mut(), &other.ops[0])
            && (Arc::ptr_eq(prev_body, next_body) || **prev_body == **next_body)
        {
            *prev_count = prev_count
                .checked_add(*next_count)
                .ok_or_else(|| Error::InvalidArgument("repeat count overflowed u64".into()))?;
            self.n_clbits = self.n_clbits.max(other.n_clbits);
            self.n_parameters = self.n_parameters.max(other.n_parameters);
            return Ok(self);
        }
        let start = self.ops.len();
        self.n_clbits = self.n_clbits.max(other.n_clbits);
        self.instructions.extend(
            other
                .instructions
                .iter()
                .map(|(position, instruction)| (position + start, instruction.clone())),
        );
        self.ops.extend_from_slice(&other.ops);
        self.global_phase += other.global_phase;
        // Parameters are shared by index.
        self.n_parameters = self.n_parameters.max(other.n_parameters);
        self.bindings.extend(other.bindings.iter().map(|b| Binding {
            op: b.op + start,
            ..*b
        }));
        Ok(self)
    }

    /// The circuit that undoes this one.
    ///
    /// # Panics
    /// If the circuit has measurements, resets or classical control, which
    /// can't be undone.
    #[must_use]
    pub fn inverse(&self) -> Circuit {
        assert!(self.is_unitary(), "only unitary circuits can be inverted");
        let last = self.ops.len().saturating_sub(1);
        Circuit {
            dims: self.dims.clone(),
            ops: self.ops.iter().rev().map(Operation::inverse).collect(),
            global_phase: -self.global_phase,
            n_parameters: self.n_parameters,
            n_clbits: self.n_clbits,
            instructions: Vec::new(),
            bindings: self
                .bindings
                .iter()
                .rev()
                .map(|b| Binding {
                    op: last - b.op,
                    parameter: b.parameter,
                    scale: -b.scale,
                    offset: -b.offset,
                })
                .collect(),
        }
    }

    /// The circuit as an OpenQASM 3 program; see [`qasm::dumps`](crate::qasm::dumps).
    pub fn to_qasm(&self) -> Result<String, Error> {
        crate::qasm::dumps(self)
    }

    /// This circuit applied only where every one of `controls` is `|1⟩`,
    /// as in Qiskit's `QuantumCircuit.control` but on qubits of the same
    /// register. Gates and swaps gain the controls; Pauli rotations keep
    /// their basis changes and CX ladders and control only the central
    /// `Rz`; the global phase becomes a controlled phase. Parameters carry
    /// over.
    ///
    /// Fails for circuits with measurements or classical control, and for
    /// controls the circuit acts on or out of range.
    pub fn control(&self, controls: &[usize]) -> Result<Circuit, Error> {
        self.check_qubit_only("Circuit::control")?;
        self.check_unitary()?;
        let n_qubits = self.dims.len();
        for (i, &c) in controls.iter().enumerate() {
            if c >= n_qubits {
                return Err(Error::QubitOutOfRange { qubit: c, n_qubits });
            }
            if controls[..i].contains(&c) {
                return Err(Error::DuplicateQubit(c));
            }
        }
        let Some((&last, rest)) = controls.split_last() else {
            return Ok(self.clone());
        };
        let mut out = Circuit::with_clbits(n_qubits, self.n_clbits);
        out.n_parameters = self.n_parameters;
        let with =
            |extra: &[usize]| -> Vec<usize> { controls.iter().chain(extra).copied().collect() };
        // A phase on |1…1⟩ of the controls.
        let phase = |angle: f64| Operation::MultiControlled {
            gate: Gate::Phase(angle),
            controls: rest.to_vec(),
            target: last,
        };
        // Where each operation's angle ends up, and its factor there.
        let mut angle_at = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            if let Some(q) = op.qubits_iter().find(|q| controls.contains(q)) {
                return Err(Error::DuplicateQubit(q));
            }
            let controlled =
                |gate: &Gate, extra: &[usize], target: usize| Operation::MultiControlled {
                    gate: *gate,
                    controls: with(extra),
                    target,
                };
            angle_at.push((out.ops.len(), 1.0));
            match op {
                Operation::Gate { gate, target } => out.ops.push(controlled(gate, &[], *target)),
                Operation::Controlled {
                    gate,
                    control,
                    target,
                } => out.ops.push(controlled(gate, &[*control], *target)),
                Operation::MultiControlled {
                    gate,
                    controls: inner,
                    target,
                } => out.ops.push(controlled(gate, inner, *target)),
                Operation::Swap(a, b) => out.ops.push(Operation::ControlledSwap {
                    controls: with(&[]),
                    a: *a,
                    b: *b,
                }),
                Operation::ControlledSwap {
                    controls: inner,
                    a,
                    b,
                } => out.ops.push(Operation::ControlledSwap {
                    controls: with(inner),
                    a: *a,
                    b: *b,
                }),
                Operation::PauliRotation { pauli, theta } if pauli.ops().is_empty() => {
                    // exp(-iθ/2), a global phase, becomes P(-θ/2).
                    angle_at.last_mut().expect("pushed above").1 = -0.5;
                    out.ops.push(phase(-theta / 2.0));
                }
                Operation::PauliRotation { pauli, theta } => {
                    let parts = decompose_pauli_rotation(pauli, *theta);
                    let centre = parts
                        .iter()
                        .position(|p| {
                            matches!(
                                p,
                                Operation::Gate {
                                    gate: Gate::Rz(_),
                                    ..
                                }
                            )
                        })
                        .expect("decomposition has an Rz");
                    angle_at.last_mut().expect("pushed above").0 = out.ops.len() + centre;
                    for (k, part) in parts.into_iter().enumerate() {
                        out.ops.push(match part {
                            Operation::Gate { gate, target } if k == centre => {
                                controlled(&gate, &[], target)
                            }
                            other => other,
                        });
                    }
                }
                Operation::Unitary2 { matrix, qubits } => {
                    let mut parts = Circuit::new(n_qubits);
                    parts.ops = decompose_unitary2(matrix, *qubits);
                    out.ops.extend(parts.control(controls)?.ops);
                }
                Operation::Repeat { body, count } => {
                    let controlled_body = body.control(controls)?;
                    out.ops.push(Operation::Repeat {
                        body: Arc::new(controlled_body),
                        count: *count,
                    });
                }
                Operation::QuditUnitary1 { .. }
                | Operation::QuditUnitary2 { .. }
                | Operation::QuditRotation { .. }
                | Operation::Evolve { .. } => {
                    unreachable!("rejected by check_qubit_only")
                }
            }
        }
        out.bindings = self
            .bindings
            .iter()
            .map(|b| {
                let (op, factor) = angle_at[b.op];
                Binding {
                    op,
                    parameter: b.parameter,
                    scale: factor * b.scale,
                    offset: factor * b.offset,
                }
            })
            .collect();
        if self.global_phase != 0.0 {
            out.ops.push(phase(self.global_phase));
        }
        out.ops = out.ops.into_iter().map(Operation::simplified).collect();
        Ok(out)
    }

    pub(crate) fn add(&mut self, op: Operation) -> &mut Self {
        if let Err(e) = op.validate_dims(&self.dims) {
            panic!("invalid operation {op:?}: {e}");
        }
        self.ops.push(op);
        self
    }

    /// Append a rotation whose angle is `angle`; `make` builds the
    /// operation for a numeric angle.
    fn add_rotation(
        &mut self,
        angle: impl Into<Angle>,
        make: impl FnOnce(f64) -> Operation,
    ) -> &mut Self {
        match angle.into() {
            Angle::Value(v) => self.add(make(v)),
            Angle::Linear {
                parameter,
                scale,
                offset,
            } => {
                assert!(
                    parameter.0 < self.n_parameters,
                    "parameter {} does not belong to this circuit",
                    parameter.0
                );
                self.add(make(offset));
                self.bindings.push(Binding {
                    op: self.ops.len() - 1,
                    parameter: parameter.0,
                    scale,
                    offset,
                });
                self
            }
            Angle::LinearSum { terms, offset } => {
                for &(parameter, _) in &terms {
                    assert!(
                        parameter.0 < self.n_parameters,
                        "parameter {} does not belong to this circuit",
                        parameter.0
                    );
                }
                self.add(make(offset));
                let op_idx = self.ops.len() - 1;
                for (i, (parameter, scale)) in terms.into_iter().enumerate() {
                    self.bindings.push(Binding {
                        op: op_idx,
                        parameter: parameter.0,
                        scale,
                        offset: if i == 0 { offset } else { 0.0 },
                    });
                }
                self
            }
        }
    }

    fn gate_rotation(
        &mut self,
        angle: impl Into<Angle>,
        q: usize,
        gate: fn(f64) -> Gate,
    ) -> &mut Self {
        self.add_rotation(angle, |v| Operation::Gate {
            gate: gate(v),
            target: q,
        })
    }

    fn controlled_rotation(
        &mut self,
        angle: impl Into<Angle>,
        control: usize,
        target: usize,
        gate: fn(f64) -> Gate,
    ) -> &mut Self {
        self.add_rotation(angle, |v| Operation::Controlled {
            gate: gate(v),
            control,
            target,
        })
    }

    /// Apply a single-qubit gate.
    pub fn gate(&mut self, gate: Gate, target: usize) -> &mut Self {
        self.add(Operation::Gate { gate, target })
    }

    /// `gate` on `target` where every qubit in `controls` is `|1⟩`.
    ///
    /// # Panics
    /// If a qubit is out of range or repeated (controls included); use
    /// [`push`](Self::push) with [`Operation::MultiControlled`] for an
    /// error instead.
    pub fn multi_controlled(&mut self, gate: Gate, controls: &[usize], target: usize) -> &mut Self {
        self.add(Operation::MultiControlled {
            gate,
            controls: controls.to_vec(),
            target,
        })
    }

    /// `X` on `target` where every qubit in `controls` is `|1⟩`.
    pub fn mcx(&mut self, controls: &[usize], target: usize) -> &mut Self {
        self.multi_controlled(Gate::X, controls, target)
    }

    /// Toffoli: `X` on `target` where `a` and `b` are both `|1⟩`.
    pub fn ccx(&mut self, a: usize, b: usize, target: usize) -> &mut Self {
        self.mcx(&[a, b], target)
    }

    /// Exchange `a` and `b` where every qubit in `controls` is `|1⟩`.
    pub fn controlled_swap(&mut self, controls: &[usize], a: usize, b: usize) -> &mut Self {
        self.add(Operation::ControlledSwap {
            controls: controls.to_vec(),
            a,
            b,
        })
    }

    /// Fredkin: exchange `a` and `b` where `control` is `|1⟩`.
    pub fn cswap(&mut self, control: usize, a: usize, b: usize) -> &mut Self {
        self.controlled_swap(&[control], a, b)
    }

    /// Apply a controlled single-qubit gate.
    pub fn controlled(&mut self, gate: Gate, control: usize, target: usize) -> &mut Self {
        self.add(Operation::Controlled {
            gate,
            control,
            target,
        })
    }

    /// Hadamard (for `d = 2`) or single-qudit discrete Fourier transform
    /// `F_{jk} = exp(2πi j k / d) / √d`.
    pub fn h(&mut self, q: usize) -> &mut Self {
        if self.dims.get(q) == Some(&2) {
            self.gate(Gate::H, q)
        } else {
            self.dft(q)
        }
    }
    /// Pauli X (for `d = 2`) or cyclic shift `|j⟩ → |(j + 1) mod d⟩`.
    pub fn x(&mut self, q: usize) -> &mut Self {
        if self.dims.get(q) == Some(&2) {
            self.gate(Gate::X, q)
        } else {
            self.shift(q, 1)
        }
    }
    /// Pauli Y.
    pub fn y(&mut self, q: usize) -> &mut Self {
        self.gate(Gate::Y, q)
    }
    /// Pauli Z (for `d = 2`) or clock gate `|j⟩ → exp(2πi j / d) |j⟩`.
    pub fn z(&mut self, q: usize) -> &mut Self {
        if self.dims.get(q) == Some(&2) {
            self.gate(Gate::Z, q)
        } else {
            self.clock(q, 1)
        }
    }
    /// S gate.
    pub fn s(&mut self, q: usize) -> &mut Self {
        self.gate(Gate::S, q)
    }
    /// S† gate.
    pub fn sdg(&mut self, q: usize) -> &mut Self {
        self.gate(Gate::Sdg, q)
    }
    /// T gate.
    pub fn t(&mut self, q: usize) -> &mut Self {
        self.gate(Gate::T, q)
    }
    /// T† gate.
    pub fn tdg(&mut self, q: usize) -> &mut Self {
        self.gate(Gate::Tdg, q)
    }
    fn single_site_rotation(
        &mut self,
        angle: impl Into<Angle>,
        q: usize,
        gate: fn(f64) -> Gate,
        kind: QuditRotationKind,
    ) -> &mut Self {
        let angle = angle.into();
        if self.dims.get(q) == Some(&2) {
            self.gate_rotation(angle, q, gate)
        } else {
            self.add_rotation(angle, |theta| Operation::QuditRotation {
                kind,
                sites: vec![q],
                theta,
            })
        }
    }

    /// X rotation `exp(-i θ S_x)` (`s = (d - 1)/2`, matching `RX(θ)` for `d = 2`).
    /// Accepts [`Parameter`] angles on both qubit and qudit sites.
    pub fn rx(&mut self, theta: impl Into<Angle>, q: usize) -> &mut Self {
        self.single_site_rotation(theta, q, Gate::Rx, QuditRotationKind::Rx)
    }
    /// Y rotation `exp(-i θ S_y)` (`s = (d - 1)/2`, matching `RY(θ)` for `d = 2`).
    /// Accepts [`Parameter`] angles on both qubit and qudit sites.
    pub fn ry(&mut self, theta: impl Into<Angle>, q: usize) -> &mut Self {
        self.single_site_rotation(theta, q, Gate::Ry, QuditRotationKind::Ry)
    }
    /// Z rotation `exp(-i θ S_z)` (`s = (d - 1)/2`, matching `RZ(θ)` for `d = 2`).
    /// Accepts [`Parameter`] angles on both qubit and qudit sites.
    pub fn rz(&mut self, theta: impl Into<Angle>, q: usize) -> &mut Self {
        self.single_site_rotation(theta, q, Gate::Rz, QuditRotationKind::Rz)
    }
    /// Phase gate `|j⟩ → exp(i λ j) |j⟩` (matches `P(λ)` for `d = 2`).
    /// Accepts [`Parameter`] angles on both qubit and qudit sites.
    pub fn p(&mut self, lambda: impl Into<Angle>, q: usize) -> &mut Self {
        self.single_site_rotation(lambda, q, Gate::Phase, QuditRotationKind::Phase)
    }
    /// Generic single-qubit rotation.
    pub fn u(&mut self, theta: f64, phi: f64, lambda: f64, q: usize) -> &mut Self {
        self.gate(Gate::U { theta, phi, lambda }, q)
    }
    /// Arbitrary single-qubit unitary.
    pub fn unitary(&mut self, matrix: Matrix2, q: usize) -> &mut Self {
        self.gate(Gate::Unitary(matrix), q)
    }

    /// Controlled X / CNOT (for `d = 2`) or controlled cyclic shift
    /// `|a, b⟩ → |a, (b + a) mod d_target⟩`.
    pub fn cx(&mut self, control: usize, target: usize) -> &mut Self {
        if self.dims.get(control) == Some(&2) && self.dims.get(target) == Some(&2) {
            self.controlled(Gate::X, control, target)
        } else {
            self.cshift(control, target, 1)
        }
    }
    /// Controlled Y.
    pub fn cy(&mut self, control: usize, target: usize) -> &mut Self {
        self.controlled(Gate::Y, control, target)
    }
    /// Controlled Z (for `d = 2`) or generalized `CZ`
    /// `|a, b⟩ → exp(2πi a b / max(d_a, d_b)) |a, b⟩`.
    pub fn cz(&mut self, control: usize, target: usize) -> &mut Self {
        if self.dims.get(control) == Some(&2) && self.dims.get(target) == Some(&2) {
            self.controlled(Gate::Z, control, target)
        } else {
            let da = self.site_dim(control).expect("control out of range");
            let db = self.site_dim(target).expect("target out of range");
            let matrix = qudit_gates::cz_matrix(da, db);
            self.add(Operation::QuditUnitary2 {
                sites: [control, target],
                matrix,
            })
        }
    }
    /// Controlled phase `|a, b⟩ → exp(i λ a b) |a, b⟩` (matches `CP(λ)` for `d = 2`).
    /// Accepts [`Parameter`] angles on both qubit and qudit sites.
    pub fn cp(&mut self, lambda: impl Into<Angle>, control: usize, target: usize) -> &mut Self {
        let angle = lambda.into();
        if self.dims.get(control) == Some(&2) && self.dims.get(target) == Some(&2) {
            self.controlled_rotation(angle, control, target, Gate::Phase)
        } else {
            self.add_rotation(angle, |theta| Operation::QuditRotation {
                kind: QuditRotationKind::CPhase,
                sites: vec![control, target],
                theta,
            })
        }
    }
    /// Controlled X rotation.
    pub fn crx(&mut self, theta: impl Into<Angle>, control: usize, target: usize) -> &mut Self {
        self.controlled_rotation(theta, control, target, Gate::Rx)
    }
    /// Controlled Y rotation.
    pub fn cry(&mut self, theta: impl Into<Angle>, control: usize, target: usize) -> &mut Self {
        self.controlled_rotation(theta, control, target, Gate::Ry)
    }
    /// Controlled Z rotation.
    pub fn crz(&mut self, theta: impl Into<Angle>, control: usize, target: usize) -> &mut Self {
        self.controlled_rotation(theta, control, target, Gate::Rz)
    }
    /// Swap two qubits.
    pub fn swap(&mut self, a: usize, b: usize) -> &mut Self {
        self.add(Operation::Swap(a, b))
    }
    /// `exp(-iθ/2 · P)`; see [`Operation::PauliRotation`]. A fixed rotation
    /// by the identity string only changes the global phase, so it is added
    /// there.
    pub fn pauli_rotation(&mut self, theta: impl Into<Angle>, pauli: PauliString) -> &mut Self {
        let theta = theta.into();
        if let (Angle::Value(v), 0) = (&theta, pauli.weight()) {
            self.global_phase -= v / 2.0;
            return self;
        }
        self.add_rotation(theta, |theta| Operation::PauliRotation { pauli, theta })
    }

    fn two_qubit_rotation(
        &mut self,
        theta: impl Into<Angle>,
        pa: Pauli,
        a: usize,
        pb: Pauli,
        b: usize,
    ) -> &mut Self {
        match PauliString::new([(a, pa), (b, pb)]) {
            Ok(pauli) => self.pauli_rotation(theta, pauli),
            Err(e) => panic!("invalid rotation on qubits {a}, {b}: {e}"),
        }
    }
    /// `exp(-iθ/2 · X⊗X)`.
    pub fn rxx(&mut self, theta: impl Into<Angle>, a: usize, b: usize) -> &mut Self {
        self.two_qubit_rotation(theta, Pauli::X, a, Pauli::X, b)
    }
    /// `exp(-iθ/2 · Y⊗Y)`.
    pub fn ryy(&mut self, theta: impl Into<Angle>, a: usize, b: usize) -> &mut Self {
        self.two_qubit_rotation(theta, Pauli::Y, a, Pauli::Y, b)
    }
    /// `exp(-iθ/2 · Z⊗Z)`.
    pub fn rzz(&mut self, theta: impl Into<Angle>, a: usize, b: usize) -> &mut Self {
        self.two_qubit_rotation(theta, Pauli::Z, a, Pauli::Z, b)
    }
    /// `exp(-iθ/2 · Z_a X_b)`, as Qiskit's `rzx` on `[a, b]`.
    pub fn rzx(&mut self, theta: impl Into<Angle>, a: usize, b: usize) -> &mut Self {
        self.two_qubit_rotation(theta, Pauli::Z, a, Pauli::X, b)
    }

    /// Append a product-formula approximation of `exp(-iHt)`: `steps`
    /// repetitions of a Trotter–Suzuki formula of the given `order`.
    ///
    /// Order 1 is Lie–Trotter, applying each term in turn; order 2 is the
    /// symmetric Strang splitting; higher even orders use Suzuki's recursion
    /// `S₂ₖ(t) = S₂ₖ₋₂(pt)² S₂ₖ₋₂((1−4p)t) S₂ₖ₋₂(pt)²`,
    /// `p = 1/(4 − 4^{1/(2k−1)})`.
    ///
    /// Terms are applied in the order given, except that each run of
    /// consecutive, mutually commuting terms is rearranged into layers on
    /// disjoint qubits: a chain `Z₀Z₁, Z₁Z₂, Z₂Z₃, …` becomes the even
    /// bonds, then the odd ones. That leaves every step's unitary exactly
    /// unchanged, but lets engines apply each layer at once (the MPS engine
    /// runs disjoint bonds in parallel) instead of as a staircase.
    pub fn pauli_evolution(
        &mut self,
        hamiltonian: &PauliSum,
        time: f64,
        steps: usize,
        order: usize,
    ) -> Result<&mut Self, Error> {
        if order == 0 || (order > 1 && order % 2 == 1) {
            return Err(Error::InvalidArgument(format!(
                "Trotter order must be 1 or even, got {order}"
            )));
        }
        if steps == 0 {
            return Err(Error::InvalidArgument(
                "Trotter steps must be at least 1".into(),
            ));
        }
        let n_qubits = self.dims.len();
        for (_, string) in hamiltonian.terms() {
            for q in string.qubits() {
                if q >= n_qubits {
                    return Err(Error::QubitOutOfRange { qubit: q, n_qubits });
                }
                if self.dims[q] != 2 {
                    return Err(Error::InvalidArgument(format!(
                        "pauli_evolution requires qubit (d=2) sites, got dims[{q}]={}",
                        self.dims[q]
                    )));
                }
            }
        }
        let terms = commuting_layers(hamiltonian.terms(), n_qubits);
        let dt = time / steps as f64;
        // Keep small Trotter circuits flat so cross-step optimization can merge
        // half-angle boundaries; automatically compress large step counts into
        // one O(1) Repeat block.
        const AUTO_REPEAT_STEPS: usize = 32;
        if steps > AUTO_REPEAT_STEPS {
            let mut step = Circuit::from_dims(self.dims.clone())?;
            step.product_formula(&terms, dt, order);
            if !step.is_empty() || step.global_phase != 0.0 {
                self.ops.push(Operation::Repeat {
                    body: Arc::new(step),
                    count: steps as u64,
                });
            }
        } else {
            for _ in 0..steps {
                self.product_formula(&terms, dt, order);
            }
        }
        Ok(self)
    }

    fn product_formula(&mut self, terms: &[(f64, PauliString)], dt: f64, order: usize) {
        // exp(-i c t P) is a rotation by θ = 2ct.
        match order {
            1 => {
                for (c, p) in terms {
                    self.pauli_rotation(2.0 * c * dt, p.clone());
                }
            }
            2 => {
                let Some(((c_last, p_last), rest)) = terms.split_last() else {
                    return;
                };
                for (c, p) in rest {
                    self.pauli_rotation(c * dt, p.clone());
                }
                self.pauli_rotation(2.0 * c_last * dt, p_last.clone());
                for (c, p) in rest.iter().rev() {
                    self.pauli_rotation(c * dt, p.clone());
                }
            }
            _ => {
                let p = 1.0 / (4.0 - 4f64.powf(1.0 / (order as f64 - 1.0)));
                for scale in [p, p, 1.0 - 4.0 * p, p, p] {
                    self.product_formula(terms, scale * dt, order - 2);
                }
            }
        }
    }

    /// Arbitrary two-qubit unitary; see [`Operation::Unitary2`] for ordering.
    pub fn unitary2(&mut self, matrix: Matrix4, q0: usize, q1: usize) -> &mut Self {
        self.add(Operation::Unitary2 {
            matrix: Box::new(matrix),
            qubits: [q0, q1],
        })
    }
}

/// Conjugate transpose of a flat row-major `d × d` square matrix.
fn adjoint_flat(matrix: &[C64]) -> Vec<C64> {
    let d = matrix.len().isqrt();
    debug_assert_eq!(d * d, matrix.len());
    let mut inv = vec![C64::new(0.0, 0.0); matrix.len()];
    for i in 0..d {
        for j in 0..d {
            inv[i * d + j] = matrix[j * d + i].conj();
        }
    }
    inv
}

/// `exp(-iθ/2 · P)` as basis changes, a CX parity ladder along `order` and one
/// central `Rz`: `P = V Z…Z V†` with `V = H` for X and `V = S H` for Y.
pub(crate) fn decompose_pauli_rotation_ordered(
    order: &[(usize, Pauli)],
    theta: f64,
) -> Vec<Operation> {
    let mut before = Vec::new();
    let mut after = Vec::new();
    for &(q, p) in order {
        let gate = |gate| Operation::Gate { gate, target: q };
        match p {
            Pauli::X => {
                before.push(gate(Gate::H));
                after.push(gate(Gate::H));
            }
            Pauli::Y => {
                before.extend([gate(Gate::Sdg), gate(Gate::H)]);
                after.extend([gate(Gate::H), gate(Gate::S)]);
            }
            Pauli::Z | Pauli::I => {}
        }
    }
    let ladder: Vec<Operation> = order
        .windows(2)
        .map(|w| Operation::Controlled {
            gate: Gate::X,
            control: w[0].0,
            target: w[1].0,
        })
        .collect();
    let last = order.last().expect("weight above zero").0;
    let mut out = before;
    out.extend(ladder.iter().cloned());
    out.push(Operation::Gate {
        gate: Gate::Rz(theta),
        target: last,
    });
    out.extend(ladder.into_iter().rev());
    out.extend(after);
    out
}

/// `exp(-iθ/2 · P)` as basis changes, a CX parity ladder and one `Rz`:
/// `P = V Z…Z V†` with `V = H` for X and `V = S H` for Y.
pub(crate) fn decompose_pauli_rotation(pauli: &PauliString, theta: f64) -> Vec<Operation> {
    decompose_pauli_rotation_ordered(pauli.ops(), theta)
}

/// A two-qubit unitary (index `2·b₁ + b₀` for `qubits = [q₀, q₁]`) as
/// gates on at most two qubits: Givens rotations on pairs of basis states
/// adjacent in Gray order (`00, 01, 11, 10`, so each pair differs in one
/// bit) reduce it to a diagonal, column by column. Each rotation is then a
/// single-qubit gate controlled by the other qubit (negated by `X`s when
/// that bit is 0), and the diagonal is two phases, a controlled phase and
/// a global phase (an identity Pauli rotation).
pub(crate) fn decompose_unitary2(matrix: &Matrix4, qubits: [usize; 2]) -> Vec<Operation> {
    const GRAY: [usize; 4] = [0, 1, 3, 2];
    let mut m = *matrix;
    // Each rotation G on rows (r0, r1), so that G_K ⋯ G_1 · U = D.
    let mut rotations = Vec::new();
    for (j, &col) in GRAY.iter().enumerate().take(3) {
        for k in (j + 1..4).rev() {
            let (r0, r1) = (GRAY[k - 1], GRAY[k]);
            let (a, b) = (m[r0][col], m[r1][col]);
            let norm = (a.norm_sqr() + b.norm_sqr()).sqrt();
            if b.norm() < 1e-15 * norm.max(1.0) {
                continue;
            }
            let g = [[a.conj() / norm, b.conj() / norm], [-b / norm, a / norm]];
            let (x, y) = (m[r0], m[r1]);
            m[r0] = std::array::from_fn(|c| g[0][0] * x[c] + g[0][1] * y[c]);
            m[r1] = std::array::from_fn(|c| g[1][0] * x[c] + g[1][1] * y[c]);
            rotations.push((r0, r1, g));
        }
    }
    let d: [C64; 4] = std::array::from_fn(|i| m[i][i]);
    let phase = d[0].arg();
    let mut out = vec![
        // exp(-iθ/2) with θ = -2·phase.
        Operation::PauliRotation {
            pauli: PauliString::identity(),
            theta: -2.0 * phase,
        },
        Operation::Gate {
            gate: Gate::Phase((d[1] / d[0]).arg()),
            target: qubits[0],
        },
        Operation::Gate {
            gate: Gate::Phase((d[2] / d[0]).arg()),
            target: qubits[1],
        },
        Operation::Controlled {
            gate: Gate::Phase((d[3] * d[0] / (d[1] * d[2])).arg()),
            control: qubits[0],
            target: qubits[1],
        },
    ];
    // U = G_1† ⋯ G_K† · D: D first, then G_K†, …, G_1†.
    for (r0, r1, g) in rotations.into_iter().rev() {
        let bit = (r0 ^ r1).trailing_zeros() as usize;
        let (target, control) = (qubits[bit], qubits[1 - bit]);
        let negated = r0 >> (1 - bit) & 1 == 0;
        // In the target's own basis, |0⟩ first.
        let g = if r0 >> bit & 1 == 0 {
            g
        } else {
            [[g[1][1], g[1][0]], [g[0][1], g[0][0]]]
        };
        let flip = Operation::Gate {
            gate: Gate::X,
            target: control,
        };
        if negated {
            out.push(flip.clone());
        }
        out.push(Operation::Controlled {
            gate: Gate::Unitary(adjoint(&g)),
            control,
            target,
        });
        if negated {
            out.push(flip);
        }
    }
    out
}

/// A square root of a 2×2 unitary: by Cayley–Hamilton,
/// `(M + sI)² = (tr M + 2s) M` with `s² = det M`, choosing the sign of `s`
/// that keeps `tr M + 2s` away from zero.
fn sqrt_2x2(m: &Matrix2) -> Matrix2 {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let trace = m[0][0] + m[1][1];
    let mut s = det.sqrt();
    if (trace + 2.0 * s).norm() < (trace - 2.0 * s).norm() {
        s = -s;
    }
    let t = (trace + 2.0 * s).sqrt();
    [
        [(m[0][0] + s) / t, m[0][1] / t],
        [m[1][0] / t, (m[1][1] + s) / t],
    ]
}

/// A Hamiltonian term `(coefficient, string)`.
type Term = (f64, PauliString);

/// `terms` with each run of consecutive, mutually commuting terms
/// rearranged into layers of terms on disjoint qubits, each term in the
/// first layer it fits. Products over a run are unchanged exactly.
fn commuting_layers(terms: &[(f64, PauliString)], n_qubits: usize) -> Vec<(f64, PauliString)> {
    let mut out = Vec::with_capacity(terms.len());
    let mut rest = terms;
    while !rest.is_empty() {
        let mut run = 1;
        while run < rest.len()
            && rest[..run]
                .iter()
                .all(|(_, p)| p.commutes_with(&rest[run].1))
        {
            run += 1;
        }
        // Each layer's used qubits and terms.
        let mut layers: Vec<(Vec<bool>, Vec<&Term>)> = Vec::new();
        for term in &rest[..run] {
            let fits = |used: &[bool]| term.1.qubits().all(|q| !used[q]);
            let layer = match layers.iter().position(|(used, _)| fits(used)) {
                Some(layer) => layer,
                None => {
                    layers.push((vec![false; n_qubits], Vec::new()));
                    layers.len() - 1
                }
            };
            for q in term.1.qubits() {
                layers[layer].0[q] = true;
            }
            layers[layer].1.push(term);
        }
        out.extend(
            layers
                .into_iter()
                .flat_map(|(_, terms)| terms.into_iter().cloned()),
        );
        rest = &rest[run..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_rejects_bad_qubits() {
        let mut c = Circuit::new(2);
        assert_eq!(
            c.push(Operation::Gate {
                gate: Gate::H,
                target: 2
            }),
            Err(Error::QubitOutOfRange {
                qubit: 2,
                n_qubits: 2
            })
        );
        assert_eq!(c.push(Operation::Swap(1, 1)), Err(Error::DuplicateQubit(1)));
        assert!(c.is_empty());
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn builder_panics_on_bad_qubit() {
        Circuit::new(1).cx(0, 1);
    }

    #[test]
    fn inverse_reverses_and_inverts() {
        let mut c = Circuit::new(2);
        c.s(0).cx(0, 1);
        let inv = c.inverse();
        assert_eq!(
            inv.ops(),
            &[
                Operation::Controlled {
                    gate: Gate::X,
                    control: 0,
                    target: 1
                },
                Operation::Gate {
                    gate: Gate::Sdg,
                    target: 0
                },
            ]
        );
    }
}
