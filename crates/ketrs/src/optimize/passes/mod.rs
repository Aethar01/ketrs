//! Unitary circuit optimization passes.

mod cancel;
mod cnot_gf2;
mod dag;
mod kak_peephole;
mod templates;

pub(super) use self::cancel::{
    canonicalize_and_remove_identities, commutative_cancellation, merge_and_cancel_adjacent,
    optimize_1q_runs,
};
pub(super) use self::cnot_gf2::{reduce_gf2_gaussian, reduce_gf2_greedy};
pub(super) use self::kak_peephole::two_qubit_peephole_kak;
pub(super) use self::templates::{clifford_and_template_rewrites, conjugate_1q_clifford};

use crate::circuit::{Binding, Circuit, Operation};
use crate::gate::Gate;
use crate::observable::Pauli;
use crate::optimize::Basis;
use crate::optimize::commute::op_is_diagonal;
use crate::optimize::kak::mat4_is_real;
use crate::optimize::one_qubit::{gate_is_real, phase_is_real, wrap_pi};

/// Parameter binding attached directly to a node (without an op index):
/// `Σ scaleᵢ·pᵢ + offset`.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ParamBinding {
    /// Sorted `(parameter, scale)` pairs with nonzero scales.
    pub(super) terms: Vec<(usize, f64)>,
    pub(super) offset: f64,
}

impl ParamBinding {
    fn from_terms(
        terms: impl IntoIterator<Item = (usize, f64)>,
        offset: f64,
        tol: f64,
    ) -> Option<Self> {
        let mut combined: Vec<(usize, f64)> = terms.into_iter().collect();
        combined.sort_by_key(|&(p, _)| p);
        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(combined.len());
        let mut i = 0;
        while i < combined.len() {
            let p = combined[i].0;
            let mut sum = combined[i].1;
            let mut max_abs = sum.abs();
            let mut count = 1usize;
            i += 1;
            while i < combined.len() && combined[i].0 == p {
                sum += combined[i].1;
                max_abs = max_abs.max(combined[i].1.abs());
                count += 1;
                i += 1;
            }
            // Only drop tiny residuals caused by cancellation of multiple terms
            // (or exact zeros), so legitimately small scales are preserved.
            let cancelled = (count > 1 && sum.abs() <= tol * max_abs.max(1.0)) || sum == 0.0;
            if !cancelled {
                merged.push((p, sum));
            }
        }
        if merged.is_empty() {
            None
        } else {
            Some(ParamBinding {
                terms: merged,
                offset,
            })
        }
    }

    pub(super) fn scaled(&self, factor: f64) -> Self {
        ParamBinding {
            terms: self.terms.iter().map(|&(p, s)| (p, factor * s)).collect(),
            offset: factor * self.offset,
        }
    }

    fn with_added_offset(&self, delta: f64) -> Self {
        ParamBinding {
            terms: self.terms.clone(),
            offset: self.offset + delta,
        }
    }

    fn add(&self, other: &Self, tol: f64) -> Option<Self> {
        Self::from_terms(
            self.terms
                .iter()
                .copied()
                .chain(other.terms.iter().copied()),
            self.offset + other.offset,
            tol,
        )
    }

    /// Merge two linear rotation expressions `(va, ba)` and `(vb, bb)`,
    /// returning `(constant_angle, combined_binding)`.
    ///
    /// When `combined_binding` is `Some(b)`, `constant_angle == b.offset`.
    /// When `combined_binding` is `None`, `constant_angle` is the unwrapped sum
    /// of the constant parts.
    pub(super) fn merge_angles(
        va: f64,
        ba: Option<&Self>,
        vb: f64,
        bb: Option<&Self>,
        tol: f64,
    ) -> (f64, Option<Self>) {
        match (ba, bb) {
            (None, None) => (va + vb, None),
            (Some(a), None) => {
                let merged = a.with_added_offset(vb);
                (merged.offset, Some(merged))
            }
            (None, Some(b)) => {
                let merged = b.with_added_offset(va);
                (merged.offset, Some(merged))
            }
            (Some(a), Some(b)) => match a.add(b, tol) {
                Some(merged) => (merged.offset, Some(merged)),
                None => (a.offset + b.offset, None),
            },
        }
    }

    pub(super) fn is_zero(&self, tol: f64) -> bool {
        self.terms.iter().all(|&(_, s)| s.abs() <= tol)
    }

    fn to_bindings(&self) -> Vec<Binding> {
        self.terms
            .iter()
            .enumerate()
            .map(|(i, &(parameter, scale))| Binding {
                op: 0,
                parameter,
                scale,
                offset: if i == 0 { self.offset } else { 0.0 },
            })
            .collect()
    }
}

/// One operation in a unitary segment, with optional parameter binding.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Node {
    pub(super) op: Operation,
    pub(super) binding: Option<ParamBinding>,
}

/// A unitary circuit represented as a flat list of nodes plus global phase.
#[derive(Clone, Debug)]
pub(super) struct Segment {
    pub(super) n_qubits: usize,
    pub(super) n_parameters: usize,
    pub(super) n_clbits: usize,
    pub(super) nodes: Vec<Node>,
    pub(super) global_phase: f64,
}

impl Segment {
    pub(super) fn from_circuit(circuit: &Circuit) -> Self {
        let mut terms_of: Vec<Vec<(usize, f64)>> = vec![Vec::new(); circuit.len()];
        let mut offset_of: Vec<f64> = vec![0.0; circuit.len()];
        for b in circuit.bindings() {
            terms_of[b.op].push((b.parameter, b.scale));
            offset_of[b.op] += b.offset;
        }
        let binding_of = terms_of.into_iter().zip(offset_of).map(|(terms, offset)| {
            if terms.is_empty() {
                None
            } else {
                ParamBinding::from_terms(terms, offset, 0.0)
            }
        });
        let nodes = circuit
            .ops()
            .iter()
            .cloned()
            .zip(binding_of)
            .map(|(mut op, binding)| {
                if let Some(ref b) = binding {
                    op.set_angle(b.offset);
                }
                Node { op, binding }
            })
            .collect();
        Segment {
            n_qubits: circuit.n_qubits(),
            n_parameters: circuit.n_parameters(),
            n_clbits: circuit.n_clbits(),
            nodes,
            global_phase: circuit.global_phase(),
        }
    }

    pub(super) fn into_circuit(self) -> Circuit {
        let mut out = Circuit::with_clbits(self.n_qubits, self.n_clbits);
        out.set_global_phase(wrap_pi(self.global_phase));
        for _ in 0..self.n_parameters {
            out.parameter();
        }
        for node in self.nodes {
            let bindings = node
                .binding
                .as_ref()
                .map(ParamBinding::to_bindings)
                .unwrap_or_default();
            out.push_with_bindings(node.op, bindings);
        }
        out
    }

    /// Whether every operation and the global phase are representable in
    /// `RealStatevector`.
    pub(super) fn is_real(&self, tol: f64) -> bool {
        if !phase_is_real(self.global_phase, tol) {
            return false;
        }
        self.nodes
            .iter()
            .all(|n| op_is_real(&n.op, n.binding.is_some(), tol))
    }

    /// `(out_of_basis, weighted_multi_qubit_count, total_ops, depth)` cost tuple.
    ///
    /// Under [`Basis::Cx`], weight-`w` `PauliRotation`s (`w >= 2`), `Swap`s,
    /// `Unitary2`s, and non-`X` `Controlled` gates are counted as out-of-basis
    /// and weighted by their actual CNOT cost (`2*(w-1)` for `PauliRotation`).
    pub(super) fn cost(&self, basis: Basis) -> (usize, usize, usize, usize) {
        let mut out_of_basis = 0;
        let mut multi = 0;
        let mut depths = vec![0usize; self.n_qubits];
        for n in &self.nodes {
            let qs = n.op.qubits_iter();
            if matches!(n.op, Operation::Unitary2 { .. }) {
                out_of_basis += 1;
            } else if basis == Basis::Cx {
                match &n.op {
                    Operation::PauliRotation { pauli, .. } if pauli.weight() >= 2 => {
                        out_of_basis += 1;
                    }
                    Operation::Swap(..) => {
                        out_of_basis += 1;
                    }
                    Operation::Controlled { gate, .. }
                        if n.binding.is_none() && !matches!(gate, Gate::X) =>
                    {
                        out_of_basis += 1;
                    }
                    Operation::MultiControlled { .. } | Operation::ControlledSwap { .. }
                        if n.binding.is_none() =>
                    {
                        out_of_basis += 1;
                    }
                    _ => {}
                }
            }
            match &n.op {
                Operation::PauliRotation { pauli, .. } if pauli.weight() >= 2 => {
                    multi += if basis == Basis::Cx {
                        2 * (pauli.weight() - 1)
                    } else {
                        1
                    };
                }
                Operation::Swap(..) if basis == Basis::Cx => {
                    multi += 3;
                }
                _ if qs.len() >= 2 => {
                    multi += 1;
                }
                _ => {}
            }
            let d = qs.clone().map(|q| depths[q]).max().unwrap_or(0) + 1;
            for q in qs {
                depths[q] = d;
            }
        }
        let depth = depths.into_iter().max().unwrap_or(0);
        (out_of_basis, multi, self.nodes.len(), depth)
    }
}

fn op_is_real(op: &Operation, is_param: bool, tol: f64) -> bool {
    match op {
        Operation::Gate { gate, .. }
        | Operation::Controlled { gate, .. }
        | Operation::MultiControlled { gate, .. } => {
            if is_param {
                matches!(gate, Gate::Ry(_))
            } else {
                gate_is_real(gate, tol)
            }
        }
        Operation::Swap(..) | Operation::ControlledSwap { .. } => true,
        Operation::Unitary2 { matrix, .. } => mat4_is_real(matrix, tol),
        Operation::PauliRotation { pauli, theta } => {
            // exp(-i θ/2 P) = cos(θ/2) I - i sin(θ/2) P is real iff P has an
            // odd number of Ys (so -i P is real), or θ is a multiple of 2π.
            let n_y = pauli.ops().iter().filter(|&&(_, p)| p == Pauli::Y).count();
            if n_y % 2 == 1 {
                true
            } else if is_param {
                false
            } else {
                (theta / 2.0).sin().abs() <= tol
            }
        }
        Operation::QuditUnitary1 { .. }
        | Operation::QuditUnitary2 { .. }
        | Operation::QuditRotation { .. }
        | Operation::Evolve { .. }
        | Operation::Repeat { .. } => false,
    }
}

/// Immediate previous live node touching `q` before `idx`.
fn prev_on(nodes: &[Option<Node>], idx: usize, q: usize) -> Option<usize> {
    (0..idx).rev().find(|&k| {
        nodes[k]
            .as_ref()
            .is_some_and(|n| n.op.qubits_iter().contains(q))
    })
}

/// Immediate next live node touching `q` after `idx`.
fn next_on(nodes: &[Option<Node>], idx: usize, q: usize) -> Option<usize> {
    (idx + 1..nodes.len()).find(|&k| {
        nodes[k]
            .as_ref()
            .is_some_and(|n| n.op.qubits_iter().contains(q))
    })
}

/// Check if a 1q/2q op is a diagonal gate whose qubits are all in `subset`.
pub(super) fn is_diagonal_on_subset(node: &Node, subset: &[bool], tol: f64) -> bool {
    if !op_is_diagonal(&node.op, node.binding.is_some(), tol) {
        return false;
    }
    node.op.qubits_iter().all(|q| subset[q])
}
