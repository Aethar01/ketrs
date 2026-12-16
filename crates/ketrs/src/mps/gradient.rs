//! Parameter-shift gradients on [`Mps`].
//!
//! Every parametric gate supported by [`Circuit`] satisfies an analytical
//! parameter-shift identity in the exact (untruncated) limit:
//!
//! - Uncontrolled `Rx`, `Ry`, `Rz`, `Phase`, arbitrary `PauliRotation`, and
//!   (multi-)controlled `Phase` have two distinct generator eigenvalues and
//!   use the two-point rule at `±π/2`.
//! - (Multi-)controlled `Rx`, `Ry`, `Rz` have three generator eigenvalues
//!   `{0, ±½}` and use the four-point rule at `±π/2` and `±3π/2`.
//!
//! When SVD truncation (`max_bond` / `cutoff`) is active, truncation is
//! nonlinear in the state, so the shift rule is approximate to the truncation
//! level and gate grouping between parametric operations may differ slightly
//! from a whole-circuit [`Mps::run`].
//!
//! Prefix snapshots are processed in bounded chunks so peak memory stays
//! `O(chunk × MPS)` rather than growing linearly with the number of parametric
//! gates, while keeping shifted tail evaluations parallel across Rayon threads.

use super::{Mps, layers};
use crate::circuit::{Circuit, Operation};
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::PauliSum;
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, SQRT_2};

const THREE_FRAC_PI_2: f64 = 3.0 * FRAC_PI_2;
const FOUR_TERM_W1: f64 = (2.0 + SQRT_2) / 8.0;
const FOUR_TERM_W2: f64 = -(2.0 - SQRT_2) / 8.0;

/// Maximum number of prefix MPS snapshots held simultaneously before flushing
/// their shifted tail evaluations, bounding memory on deep parametric circuits.
const SNAPSHOT_CHUNK: usize = 32;

/// Exact `(shift, weight)` pairs for `∂⟨H⟩/∂a = Σ weight · ⟨H⟩(a + shift)`.
fn shift_rule(op: &Operation) -> Result<Vec<(f64, f64)>, Error> {
    match op {
        Operation::Gate {
            gate: Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::Phase(_),
            ..
        }
        | Operation::Controlled {
            gate: Gate::Phase(_),
            ..
        }
        | Operation::MultiControlled {
            gate: Gate::Phase(_),
            ..
        }
        | Operation::PauliRotation { .. } => Ok(vec![(FRAC_PI_2, 0.5), (-FRAC_PI_2, -0.5)]),
        Operation::Controlled {
            gate: Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_),
            ..
        }
        | Operation::MultiControlled {
            gate: Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_),
            ..
        } => Ok(vec![
            (FRAC_PI_2, FOUR_TERM_W1),
            (-FRAC_PI_2, -FOUR_TERM_W1),
            (THREE_FRAC_PI_2, FOUR_TERM_W2),
            (-THREE_FRAC_PI_2, -FOUR_TERM_W2),
        ]),
        _ => Err(Error::InvalidArgument(
            "operation is not differentiable via parameter-shift on Mps".into(),
        )),
    }
}

/// Apply a slice of operations to `mps` using fused two-qubit layers.
fn run_slice(mps: &mut Mps, ops: &[Operation]) {
    if ops.is_empty() {
        return;
    }
    let mut sub = Circuit::new(mps.n_qubits());
    for op in ops {
        sub.push(op.clone())
            .expect("validated operation belongs to circuit");
    }
    let mut steps = Vec::new();
    for op in sub.fused().ops() {
        layers::steps(op, &mut steps);
    }
    mps.run_layers(&steps);
}

struct Snapshot {
    op_idx: usize,
    mps: Mps,
    terms: Vec<(usize, f64)>,
    rule: Vec<(f64, f64)>,
}

fn flush_chunk(
    snapshots: &mut Vec<Snapshot>,
    ops: &[Operation],
    observables: &[&PauliSum],
    gradients: &mut [Vec<f64>],
) -> Result<(), Error> {
    if snapshots.is_empty() {
        return Ok(());
    }
    struct ShiftJob<'a> {
        snap_idx: usize,
        shift: f64,
        weight: f64,
        op_idx: usize,
        terms: &'a [(usize, f64)],
    }
    let mut jobs = Vec::new();
    for (snap_idx, snap) in snapshots.iter().enumerate() {
        for &(shift, weight) in &snap.rule {
            jobs.push(ShiftJob {
                snap_idx,
                shift,
                weight,
                op_idx: snap.op_idx,
                terms: &snap.terms,
            });
        }
    }

    struct ShiftContribution<'a> {
        weight: f64,
        terms: &'a [(usize, f64)],
        vals: Vec<f64>,
    }

    let contributions: Result<Vec<ShiftContribution<'_>>, Error> = jobs
        .par_iter()
        .map(|job| {
            let mut mps = snapshots[job.snap_idx].mps.clone();
            let base_angle = ops[job.op_idx].angle().ok_or_else(|| {
                Error::InvalidArgument("parametric op missing rotation angle".into())
            })?;
            let shifted_op = ops[job.op_idx].with_angle(base_angle + job.shift);
            mps.apply_unchecked(&shifted_op);
            run_slice(&mut mps, &ops[job.op_idx + 1..]);
            let vals: Result<Vec<f64>, Error> = observables
                .iter()
                .map(|&obs| mps.expectation(obs))
                .collect();
            Ok(ShiftContribution {
                weight: job.weight,
                terms: job.terms,
                vals: vals?,
            })
        })
        .collect();

    for c in contributions? {
        for (grad, val) in gradients.iter_mut().zip(c.vals) {
            let contrib = c.weight * val;
            for &(param, scale) in c.terms {
                grad[param] += scale * contrib;
            }
        }
    }
    snapshots.clear();
    Ok(())
}

impl Mps {
    /// `⟨ψ(θ)|H|ψ(θ)⟩` and its parameter-shift gradient, where `ψ(θ)` is
    /// `circuit` bound to `parameters` applied to this MPS (which is unchanged).
    ///
    /// Exact when no SVD truncation occurs; approximate to the truncation
    /// error when `max_bond` / `cutoff` truncates singular values.
    pub fn expectation_gradient(
        &self,
        circuit: &Circuit,
        parameters: &[f64],
        observable: &PauliSum,
    ) -> Result<(f64, Vec<f64>), Error> {
        let (mut vals, mut grads) =
            self.expectations_gradient(circuit, parameters, &[observable])?;
        Ok((vals.pop().unwrap(), grads.pop().unwrap()))
    }

    /// `⟨ψ(θ)|Hᵢ|ψ(θ)⟩` and its gradient row `∂⟨Hᵢ⟩/∂θ` for every observable
    /// `Hᵢ` in `observables`, reusing every shifted MPS across all observables.
    ///
    /// Exact when no SVD truncation occurs; approximate to the truncation
    /// error when `max_bond` / `cutoff` truncates singular values.
    pub fn expectations_gradient(
        &self,
        circuit: &Circuit,
        parameters: &[f64],
        observables: &[&PauliSum],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        self.require_dense("expectation_gradient")?;
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectations_gradient(&flat, parameters, observables);
        }
        circuit.check_qubit_only("Mps")?;
        circuit.check_unitary()?;
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        let bound = circuit.bind(parameters)?;
        if observables.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }

        // Group bindings by op index.
        let ops = bound.ops();
        let mut bindings_by_op: Vec<Vec<(usize, f64)>> = vec![Vec::new(); ops.len()];
        for b in circuit.bindings() {
            bindings_by_op[b.op].push((b.parameter, b.scale));
        }

        let mut gradients = vec![vec![0.0; parameters.len()]; observables.len()];
        let mut prefix = self.clone();
        let mut chunk: Vec<Snapshot> = Vec::with_capacity(SNAPSHOT_CHUNK);
        let mut seg_start = 0usize;

        for (k, op) in ops.iter().enumerate() {
            if !bindings_by_op[k].is_empty() {
                run_slice(&mut prefix, &ops[seg_start..k]);
                let rule = shift_rule(op)?;
                let terms = std::mem::take(&mut bindings_by_op[k]);
                chunk.push(Snapshot {
                    op_idx: k,
                    mps: prefix.clone(),
                    terms,
                    rule,
                });
                if chunk.len() >= SNAPSHOT_CHUNK {
                    flush_chunk(&mut chunk, ops, observables, &mut gradients)?;
                }
                prefix.apply_unchecked(op);
                seg_start = k + 1;
            }
        }
        run_slice(&mut prefix, &ops[seg_start..]);
        flush_chunk(&mut chunk, ops, observables, &mut gradients)?;

        let values: Result<Vec<f64>, Error> = observables
            .iter()
            .map(|&obs| prefix.expectation(obs))
            .collect();
        Ok((values?, gradients))
    }

    /// Evaluate [`expectation_gradient`](Self::expectation_gradient) over a
    /// batch of parameter vectors in parallel.
    pub fn expectation_gradient_batch(
        &self,
        circuit: &Circuit,
        parameters_batch: &[&[f64]],
        observable: &PauliSum,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectation_gradient_batch(&flat, parameters_batch, observable);
        }
        circuit.check_qubit_only("Mps")?;
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        circuit.check_unitary()?;
        let results: Result<Vec<(f64, Vec<f64>)>, Error> = parameters_batch
            .par_iter()
            .map(|&params| self.expectation_gradient(circuit, params, observable))
            .collect();
        let results = results?;
        let mut values = Vec::with_capacity(results.len());
        let mut grads = Vec::with_capacity(results.len());
        for (v, g) in results {
            values.push(v);
            grads.push(g);
        }
        Ok((values, grads))
    }

    /// Evaluate [`expectations_gradient`](Self::expectations_gradient) over a
    /// batch of parameter vectors in parallel.
    #[allow(clippy::type_complexity)]
    pub fn expectations_gradient_batch(
        &self,
        circuit: &Circuit,
        parameters_batch: &[&[f64]],
        observables: &[&PauliSum],
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>), Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectations_gradient_batch(&flat, parameters_batch, observables);
        }
        circuit.check_qubit_only("Mps")?;
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        circuit.check_unitary()?;
        let results: Result<Vec<(Vec<f64>, Vec<Vec<f64>>)>, Error> = parameters_batch
            .par_iter()
            .map(|&params| self.expectations_gradient(circuit, params, observables))
            .collect();
        let results = results?;
        let mut values = Vec::with_capacity(results.len());
        let mut grads = Vec::with_capacity(results.len());
        for (v, g) in results {
            values.push(v);
            grads.push(g);
        }
        Ok((values, grads))
    }
}
