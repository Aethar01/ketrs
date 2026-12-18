//! Fault-tolerant (Clifford+T) resource estimation for quantum circuits.
//!
//! [`Circuit::estimate_resources`] estimates logical qubit count, exact +
//! synthesized T-count, T-depth, Toffoli count, Clifford count, continuous
//! rotation count, measurements, resets, and logical gate breakdowns in time
//! proportional to the compressed circuit DAG (memoized over repeated
//! subroutines created by [`Circuit::repeat`], [`Circuit::pauli_evolution`],
//! and [`Circuit::control`]).
//!
//! # Cost model
//!
//! - **Exact Cliffords** (`H`, `X`, `Y`, `Z`, `S`, `Sdg`, `CX`, `CY`, `CZ`,
//!   `SWAP`, and rotations by multiples of `π/2`): 0 T gates.
//! - **Exact Clifford+T** (`T`, `Tdg`, and rotations by odd multiples of `π/4`):
//!   1 T gate, T-depth 1.
//! - **Continuous rotations** (arbitrary angles, or unbound parametric gates):
//!   Ross–Selinger (arXiv:1403.2975) typical T-count estimate
//!   `ceil(3 · log2(1 / eps) + 11)` T gates and T-depth per non-Clifford axial
//!   rotation.
//! - **Toffoli / `CCX` / `CCZ` / Fredkin (`CSWAP`)**: 1 Toffoli = 7 T gates,
//!   T-depth 3 (ancilla-free Amy et al. 2013 decomposition).
//! - **Multi-controlled `X`/`Z` with `k ≥ 3` controls**: `2k − 3` Toffolis
//!   (standard clean-ancilla ladder; `logical_qubits` counts data qubits only
//!   and excludes up to `k − 2` temporary clean ancillas).
//! - **Repeated subroutines**: `t_depth` multiplies the body's T-depth by the
//!   repeat count, which is a conservative upper bound when consecutive
//!   iterations could overlap on disjoint qubits.
//! - **Control flow**: `IfElse` reports the worst-case (maximum) branch;
//!   `While` reports one body pass; `For` sums all passes.

use crate::circuit::{Circuit, Operation, decompose_unitary2};
use crate::classical::{Instruction, Piece};
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::Pauli;
use crate::optimize::{exact_eighth_turn, zyz_decompose};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

const ANGLE_TOL: f64 = 1e-12;
const TOFFOLI_T_COUNT: u64 = 7;
const TOFFOLI_T_DEPTH: u64 = 3;
const TOFFOLI_CLIFFORD_COUNT: u64 = 9;

/// Fault-tolerant (Clifford+T) resource estimate for a [`Circuit`].
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceEstimate {
    /// Number of logical qubits in the circuit.
    pub logical_qubits: usize,
    /// Total estimated T + T† gate count (exact T/T†, Toffoli decompositions,
    /// and Ross–Selinger synthesis bounds for continuous rotations at `eps`).
    pub t_count: u64,
    /// Estimated T-depth (critical-path layers of T/T† gates).
    pub t_depth: u64,
    /// Number of Toffoli (`CCX` / `CCZ` / `CSWAP` / multi-controlled)
    /// equivalents.
    pub toffoli_count: u64,
    /// Estimated Clifford gate count (including Clifford gates in decomposed
    /// multi-qubit gates and Pauli rotations).
    pub clifford_count: u64,
    /// Number of non-Clifford continuous axial rotations synthesized at `eps`.
    pub rotation_count: u64,
    /// Number of measurement instructions.
    pub measurement_count: u64,
    /// Number of reset instructions.
    pub reset_count: u64,
    /// Total logical gate operations (expanding repeats arithmetically).
    pub total_gates: u64,
    /// Logical gate and instruction counts by lowercase name.
    pub gate_counts: BTreeMap<String, u64>,
    /// Per-rotation synthesis accuracy `eps` used for continuous rotations.
    pub eps: f64,
}

/// Ross–Selinger typical T-count estimate for a single axial rotation to
/// accuracy `eps`.
#[inline]
fn ross_selinger_t_count(eps: f64) -> u64 {
    (3.0 * (-eps.log2()) + 11.0).ceil().max(1.0) as u64
}

#[derive(Clone, Default)]
struct Summary {
    t_count: u64,
    t_depth: u64,
    toffoli_count: u64,
    clifford_count: u64,
    rotation_count: u64,
    measurement_count: u64,
    reset_count: u64,
    total_gates: u64,
    gate_counts: BTreeMap<String, u64>,
    touched_qubits: Vec<usize>,
}

struct Estimator {
    t_rot: u64,
    memo: HashMap<usize, Summary>,
}

impl Estimator {
    fn new(eps: f64) -> Self {
        Self {
            t_rot: ross_selinger_t_count(eps),
            memo: HashMap::new(),
        }
    }

    fn estimate_circuit(&mut self, circuit: &Circuit) -> Summary {
        let n = circuit.n_qubits();
        let mut s = Summary::default();
        let mut t_depths = vec![0u64; n];
        let mut touched = vec![false; n];

        let mut is_param = vec![false; circuit.ops().len()];
        for b in circuit.bindings() {
            if b.op < is_param.len() {
                is_param[b.op] = true;
            }
        }

        if circuit.is_unitary() {
            for (k, op) in circuit.ops().iter().enumerate() {
                self.account_op(op, is_param[k], &mut s, &mut t_depths, &mut touched);
            }
        } else {
            let mut op_offset = 0usize;
            for piece in circuit.pieces() {
                match piece {
                    Piece::Gates(run) => {
                        for op in run.ops() {
                            let param = op_offset < is_param.len() && is_param[op_offset];
                            op_offset += 1;
                            self.account_op(op, param, &mut s, &mut t_depths, &mut touched);
                        }
                    }
                    Piece::Instruction(inst) => {
                        self.account_instruction(inst, &mut s, &mut t_depths, &mut touched);
                    }
                }
            }
        }

        s.t_depth = t_depths.into_iter().max().unwrap_or(0);
        s.touched_qubits = touched
            .into_iter()
            .enumerate()
            .filter_map(|(q, hit)| hit.then_some(q))
            .collect();
        s
    }

    fn estimate_memoized(&mut self, body: &Arc<Circuit>) -> Summary {
        let key = Arc::as_ptr(body) as usize;
        if let Some(cached) = self.memo.get(&key) {
            return cached.clone();
        }
        let summary = self.estimate_circuit(body);
        self.memo.insert(key, summary.clone());
        summary
    }

    fn account_instruction(
        &mut self,
        inst: &Instruction,
        s: &mut Summary,
        t_depths: &mut [u64],
        touched: &mut [bool],
    ) {
        match inst {
            Instruction::Measure { qubit, .. } => {
                s.measurement_count = s.measurement_count.saturating_add(1);
                add_count(&mut s.gate_counts, "measure", 1);
                if *qubit < touched.len() {
                    touched[*qubit] = true;
                }
            }
            Instruction::Reset { qubit } => {
                s.reset_count = s.reset_count.saturating_add(1);
                add_count(&mut s.gate_counts, "reset", 1);
                if *qubit < touched.len() {
                    touched[*qubit] = true;
                }
            }
            Instruction::Assign { .. } => {
                add_count(&mut s.gate_counts, "assign", 1);
            }
            Instruction::Break => {
                add_count(&mut s.gate_counts, "break", 1);
            }
            Instruction::Continue => {
                add_count(&mut s.gate_counts, "continue", 1);
            }
            Instruction::IfElse {
                then, otherwise, ..
            } => {
                add_count(&mut s.gate_counts, "if_else", 1);
                let a = self.estimate_circuit(then);
                let b = self.estimate_circuit(otherwise);
                s.t_count = s.t_count.saturating_add(a.t_count.max(b.t_count));
                s.toffoli_count = s
                    .toffoli_count
                    .saturating_add(a.toffoli_count.max(b.toffoli_count));
                s.clifford_count = s
                    .clifford_count
                    .saturating_add(a.clifford_count.max(b.clifford_count));
                s.rotation_count = s
                    .rotation_count
                    .saturating_add(a.rotation_count.max(b.rotation_count));
                s.measurement_count = s
                    .measurement_count
                    .saturating_add(a.measurement_count.max(b.measurement_count));
                s.reset_count = s
                    .reset_count
                    .saturating_add(a.reset_count.max(b.reset_count));
                s.total_gates = s
                    .total_gates
                    .saturating_add(a.total_gates.max(b.total_gates));
                for (name, &c) in &a.gate_counts {
                    let rhs = b.gate_counts.get(name).copied().unwrap_or(0);
                    add_count(&mut s.gate_counts, name, c.max(rhs));
                }
                for (name, &c) in &b.gate_counts {
                    if !a.gate_counts.contains_key(name) {
                        add_count(&mut s.gate_counts, name, c);
                    }
                }
                let max_d = a.t_depth.max(b.t_depth);
                let cur = t_depths.iter().copied().max().unwrap_or(0);
                if max_d > 0 {
                    t_depths.fill(cur.saturating_add(max_d));
                }
                for &q in a.touched_qubits.iter().chain(&b.touched_qubits) {
                    if q < touched.len() {
                        touched[q] = true;
                    }
                }
            }
            Instruction::While { body, .. } => {
                add_count(&mut s.gate_counts, "while_loop", 1);
                let sub = self.estimate_circuit(body);
                merge_repeated(s, t_depths, touched, &sub, 1);
            }
            Instruction::For { passes } => {
                add_count(&mut s.gate_counts, "for_loop", 1);
                for pass in passes {
                    let sub = self.estimate_circuit(pass);
                    merge_repeated(s, t_depths, touched, &sub, 1);
                }
            }
        }
    }

    fn account_op(
        &mut self,
        op: &Operation,
        is_param: bool,
        s: &mut Summary,
        t_depths: &mut [u64],
        touched: &mut [bool],
    ) {
        if let Operation::Repeat { body, count } = op {
            if *count == 0 {
                return;
            }
            let sub = self.estimate_memoized(body);
            merge_repeated(s, t_depths, touched, &sub, *count);
            return;
        }

        s.total_gates = s.total_gates.saturating_add(1);
        add_count(&mut s.gate_counts, op.name(), 1);

        for q in op.qubits_iter() {
            if q < touched.len() {
                touched[q] = true;
            }
        }

        match op {
            Operation::Gate { gate, target } => {
                let (t, td, c, r) = self.cost_1q_gate(gate, is_param);
                s.t_count = s.t_count.saturating_add(t);
                s.clifford_count = s.clifford_count.saturating_add(c);
                s.rotation_count = s.rotation_count.saturating_add(r);
                t_depths[*target] = t_depths[*target].saturating_add(td);
            }
            Operation::Controlled {
                gate,
                control,
                target,
            } => {
                self.account_controlled(gate, *control, *target, is_param, s, t_depths);
            }
            Operation::Swap(a, b) => {
                s.clifford_count = s.clifford_count.saturating_add(3);
                t_depths.swap(*a, *b);
            }
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => {
                let k = controls.len();
                match k {
                    0 => {
                        let (t, td, c, r) = self.cost_1q_gate(gate, is_param);
                        s.t_count = s.t_count.saturating_add(t);
                        s.clifford_count = s.clifford_count.saturating_add(c);
                        s.rotation_count = s.rotation_count.saturating_add(r);
                        t_depths[*target] = t_depths[*target].saturating_add(td);
                    }
                    1 => {
                        self.account_controlled(gate, controls[0], *target, is_param, s, t_depths);
                    }
                    _ => {
                        let qs: Vec<usize> = controls
                            .iter()
                            .copied()
                            .chain(std::iter::once(*target))
                            .collect();
                        let base = qs.iter().map(|&q| t_depths[q]).max().unwrap_or(0);
                        match gate {
                            Gate::X | Gate::Z => {
                                let tofs = (2 * k - 3) as u64;
                                let extra_c = if matches!(gate, Gate::Z) { 2 } else { 0 };
                                s.toffoli_count = s.toffoli_count.saturating_add(tofs);
                                s.t_count = s
                                    .t_count
                                    .saturating_add(tofs.saturating_mul(TOFFOLI_T_COUNT));
                                s.clifford_count = s.clifford_count.saturating_add(
                                    tofs.saturating_mul(TOFFOLI_CLIFFORD_COUNT) + extra_c,
                                );
                                let next =
                                    base.saturating_add(tofs.saturating_mul(TOFFOLI_T_DEPTH));
                                for &q in &qs {
                                    t_depths[q] = next;
                                }
                            }
                            _ => {
                                // Compute/uncompute control parity with 2*(k-1) Toffolis
                                // plus one controlled-`gate`.
                                let tofs = (2 * (k - 1)) as u64;
                                s.toffoli_count = s.toffoli_count.saturating_add(tofs);
                                s.t_count = s
                                    .t_count
                                    .saturating_add(tofs.saturating_mul(TOFFOLI_T_COUNT));
                                s.clifford_count = s
                                    .clifford_count
                                    .saturating_add(tofs.saturating_mul(TOFFOLI_CLIFFORD_COUNT));
                                let mut next =
                                    base.saturating_add(tofs.saturating_mul(TOFFOLI_T_DEPTH));
                                for &q in &qs {
                                    t_depths[q] = next;
                                }
                                let prev_td = t_depths[*target];
                                self.account_controlled(
                                    gate,
                                    controls[k - 1],
                                    *target,
                                    is_param,
                                    s,
                                    t_depths,
                                );
                                next = t_depths[*target].max(prev_td);
                                for &q in &qs {
                                    t_depths[q] = t_depths[q].max(next);
                                }
                            }
                        }
                    }
                }
            }
            Operation::ControlledSwap { controls, a, b } => {
                let k = controls.len();
                if k == 0 {
                    s.clifford_count = s.clifford_count.saturating_add(3);
                    t_depths.swap(*a, *b);
                } else {
                    let tofs = (2 * k - 1) as u64;
                    s.toffoli_count = s.toffoli_count.saturating_add(tofs);
                    s.t_count = s
                        .t_count
                        .saturating_add(tofs.saturating_mul(TOFFOLI_T_COUNT));
                    s.clifford_count = s
                        .clifford_count
                        .saturating_add(tofs.saturating_mul(TOFFOLI_CLIFFORD_COUNT) + 2);
                    let qs: Vec<usize> = controls.iter().copied().chain([*a, *b]).collect();
                    let next = qs
                        .iter()
                        .map(|&q| t_depths[q])
                        .max()
                        .unwrap_or(0)
                        .saturating_add(tofs.saturating_mul(TOFFOLI_T_DEPTH));
                    for &q in &qs {
                        t_depths[q] = next;
                    }
                }
            }
            Operation::PauliRotation { pauli, theta } => {
                let ops = pauli.ops();
                if ops.is_empty() {
                    return;
                }
                let mut basis_cliffords = 0u64;
                for &(_, p) in ops {
                    match p {
                        Pauli::X => basis_cliffords += 2,
                        Pauli::Y => basis_cliffords += 4,
                        Pauli::I | Pauli::Z => {}
                    }
                }
                let cx_count = (2 * (ops.len() - 1)) as u64;
                let (t, td, c_rot, r) = self.cost_axial_angle(*theta, is_param, false);
                s.t_count = s.t_count.saturating_add(t);
                s.clifford_count = s
                    .clifford_count
                    .saturating_add(basis_cliffords + cx_count + c_rot);
                s.rotation_count = s.rotation_count.saturating_add(r);
                if td > 0 || ops.len() >= 2 {
                    let next = ops
                        .iter()
                        .map(|&(q, _)| t_depths[q])
                        .max()
                        .unwrap_or(0)
                        .saturating_add(td);
                    for &(q, _) in ops {
                        t_depths[q] = next;
                    }
                }
            }
            Operation::Unitary2 { matrix, qubits } => {
                // Exact decomposition into 1Q + controlled gates; avoid double-counting
                // `total_gates` and `gate_counts` since `unitary2` was already recorded.
                let mut sub = Summary::default();
                for part in decompose_unitary2(matrix, *qubits) {
                    self.account_op(&part, false, &mut sub, t_depths, touched);
                }
                s.t_count = s.t_count.saturating_add(sub.t_count);
                s.toffoli_count = s.toffoli_count.saturating_add(sub.toffoli_count);
                s.clifford_count = s.clifford_count.saturating_add(sub.clifford_count);
                s.rotation_count = s.rotation_count.saturating_add(sub.rotation_count);
            }
            Operation::QuditUnitary1 { .. }
            | Operation::QuditUnitary2 { .. }
            | Operation::QuditRotation { .. }
            | Operation::Evolve { .. }
            | Operation::Repeat { .. } => {
                unreachable!("rejected by check_qubit_only or handled above")
            }
        }
    }

    /// Cost `(t_count, t_depth, clifford_count, rotation_count)` for an axial
    /// rotation `Rz(theta)` (or `Rx`/`Ry` if `non_z_axis`).
    fn cost_axial_angle(
        &self,
        theta: f64,
        is_param: bool,
        non_z_axis: bool,
    ) -> (u64, u64, u64, u64) {
        let basis_c = if non_z_axis { 2 } else { 0 };
        if is_param {
            return (self.t_rot, self.t_rot, basis_c, 1);
        }
        match exact_eighth_turn(theta, ANGLE_TOL) {
            Some(0) => (0, 0, 0, 0),
            Some(2 | 4 | 6) => (0, 0, 1, 0),
            Some(1 | 7) => (1, 1, basis_c, 0),
            Some(3 | 5) => (1, 1, basis_c + 1, 0),
            _ => (self.t_rot, self.t_rot, basis_c, 1),
        }
    }

    /// Cost `(t_count, t_depth, clifford_count, rotation_count)` for a 1Q gate.
    fn cost_1q_gate(&self, gate: &Gate, is_param: bool) -> (u64, u64, u64, u64) {
        match *gate {
            Gate::H | Gate::X | Gate::Y | Gate::Z | Gate::S | Gate::Sdg => (0, 0, 1, 0),
            Gate::T | Gate::Tdg => (1, 1, 0, 0),
            Gate::Rz(a) | Gate::Phase(a) => self.cost_axial_angle(a, is_param, false),
            Gate::Rx(a) | Gate::Ry(a) => self.cost_axial_angle(a, is_param, true),
            Gate::U { theta, phi, lambda } => self.cost_zyz(theta, phi, lambda),
            Gate::Unitary(m) => {
                let (theta, phi, lambda, _) = zyz_decompose(&m, ANGLE_TOL);
                self.cost_zyz(theta, phi, lambda)
            }
        }
    }

    fn cost_zyz(&self, theta: f64, phi: f64, lambda: f64) -> (u64, u64, u64, u64) {
        let (t1, td1, c1, r1) = self.cost_axial_angle(lambda, false, false);
        let (t2, td2, c2, r2) = self.cost_axial_angle(theta, false, true);
        let (t3, td3, c3, r3) = self.cost_axial_angle(phi, false, false);
        (t1 + t2 + t3, td1 + td2 + td3, c1 + c2 + c3, r1 + r2 + r3)
    }

    fn account_controlled(
        &self,
        gate: &Gate,
        control: usize,
        target: usize,
        is_param: bool,
        s: &mut Summary,
        t_depths: &mut [u64],
    ) {
        let sync = |t_depths: &mut [u64], td: u64| {
            let next = t_depths[control].max(t_depths[target]).saturating_add(td);
            t_depths[control] = next;
            t_depths[target] = next;
        };
        match *gate {
            Gate::X | Gate::Y | Gate::Z => {
                s.clifford_count = s.clifford_count.saturating_add(1);
                sync(t_depths, 0);
            }
            Gate::H => {
                // CH = Sdg(t) H(t) Tdg(t) CX(c,t) T(t) H(t) S(t)
                s.t_count = s.t_count.saturating_add(2);
                s.clifford_count = s.clifford_count.saturating_add(5);
                sync(t_depths, 2);
            }
            Gate::S | Gate::Sdg => {
                // CS = T(c) T(t) CX(c,t) Tdg(t) CX(c,t)
                s.t_count = s.t_count.saturating_add(3);
                s.clifford_count = s.clifford_count.saturating_add(2);
                sync(t_depths, 2);
            }
            Gate::T | Gate::Tdg => {
                // CT = CPhase(±π/4) -> 3 rotations of ±π/8
                s.t_count = s.t_count.saturating_add(3 * self.t_rot);
                s.clifford_count = s.clifford_count.saturating_add(2);
                s.rotation_count = s.rotation_count.saturating_add(3);
                sync(t_depths, 2 * self.t_rot);
            }
            Gate::Phase(a) => {
                if !is_param {
                    match exact_eighth_turn(a, ANGLE_TOL) {
                        Some(0) => return,
                        Some(4) => {
                            // CPhase(π) = CZ
                            s.clifford_count = s.clifford_count.saturating_add(1);
                            sync(t_depths, 0);
                            return;
                        }
                        Some(2 | 6) => {
                            // CPhase(±π/2) = CS / CSdg
                            s.t_count = s.t_count.saturating_add(3);
                            s.clifford_count = s.clifford_count.saturating_add(2);
                            sync(t_depths, 2);
                            return;
                        }
                        _ => {}
                    }
                }
                let (t, td, c, r) = self.cost_axial_angle(a * 0.5, is_param, false);
                s.t_count = s.t_count.saturating_add(3 * t);
                s.clifford_count = s.clifford_count.saturating_add(2 + 3 * c);
                s.rotation_count = s.rotation_count.saturating_add(3 * r);
                sync(t_depths, 2 * td);
            }
            Gate::Rx(a) | Gate::Ry(a) | Gate::Rz(a) => {
                let non_z = !matches!(gate, Gate::Rz(_));
                let (t, td, c, r) = self.cost_axial_angle(a * 0.5, is_param, non_z);
                s.t_count = s.t_count.saturating_add(2 * t);
                s.clifford_count = s.clifford_count.saturating_add(2 + 2 * c);
                s.rotation_count = s.rotation_count.saturating_add(2 * r);
                sync(t_depths, 2 * td);
            }
            Gate::U { theta, phi, lambda } => {
                let (t, td, c, r) =
                    self.cost_controlled_zyz(theta, phi, lambda, (phi + lambda) * 0.5);
                s.t_count = s.t_count.saturating_add(t);
                s.clifford_count = s.clifford_count.saturating_add(c);
                s.rotation_count = s.rotation_count.saturating_add(r);
                sync(t_depths, td);
            }
            Gate::Unitary(m) => {
                let (theta, phi, lambda, gamma_u) = zyz_decompose(&m, ANGLE_TOL);
                let gamma = gamma_u + (phi + lambda) * 0.5;
                let (t, td, c, r) = self.cost_controlled_zyz(theta, phi, lambda, gamma);
                s.t_count = s.t_count.saturating_add(t);
                s.clifford_count = s.clifford_count.saturating_add(c);
                s.rotation_count = s.rotation_count.saturating_add(r);
                sync(t_depths, td);
            }
        }
    }

    fn cost_controlled_zyz(
        &self,
        theta: f64,
        phi: f64,
        lambda: f64,
        gamma: f64,
    ) -> (u64, u64, u64, u64) {
        // Barenco ABC decomposition:
        // Rz((lambda-phi)/2)(t) CX(c,t) Rz(-(phi+lambda)/2)(t) Ry(-theta/2)(t) CX(c,t) Ry(theta/2)(t) Rz(phi)(t) P(gamma)(c)
        let (t1, td1, c1, r1) = self.cost_axial_angle((lambda - phi) * 0.5, false, false);
        let (t2, td2, c2, r2) = self.cost_axial_angle(-(phi + lambda) * 0.5, false, false);
        let (t3, td3, c3, r3) = self.cost_axial_angle(-theta * 0.5, false, true);
        let (t4, td4, c4, r4) = self.cost_axial_angle(theta * 0.5, false, true);
        let (t5, td5, c5, r5) = self.cost_axial_angle(phi, false, false);
        let (tg, tdg, cg, rg) = self.cost_axial_angle(gamma, false, false);
        let target_td = td1 + td2 + td3 + td4 + td5;
        (
            t1 + t2 + t3 + t4 + t5 + tg,
            target_td.max(tdg),
            2 + c1 + c2 + c3 + c4 + c5 + cg,
            r1 + r2 + r3 + r4 + r5 + rg,
        )
    }
}

fn add_count(map: &mut BTreeMap<String, u64>, name: &str, amount: u64) {
    if amount == 0 {
        return;
    }
    let entry = map.entry(name.to_string()).or_insert(0);
    *entry = entry.saturating_add(amount);
}

fn merge_repeated(
    dst: &mut Summary,
    t_depths: &mut [u64],
    touched: &mut [bool],
    sub: &Summary,
    count: u64,
) {
    if count == 0 {
        return;
    }
    dst.t_count = dst
        .t_count
        .saturating_add(sub.t_count.saturating_mul(count));
    dst.toffoli_count = dst
        .toffoli_count
        .saturating_add(sub.toffoli_count.saturating_mul(count));
    dst.clifford_count = dst
        .clifford_count
        .saturating_add(sub.clifford_count.saturating_mul(count));
    dst.rotation_count = dst
        .rotation_count
        .saturating_add(sub.rotation_count.saturating_mul(count));
    dst.measurement_count = dst
        .measurement_count
        .saturating_add(sub.measurement_count.saturating_mul(count));
    dst.reset_count = dst
        .reset_count
        .saturating_add(sub.reset_count.saturating_mul(count));
    dst.total_gates = dst
        .total_gates
        .saturating_add(sub.total_gates.saturating_mul(count));
    for (name, &c) in &sub.gate_counts {
        add_count(&mut dst.gate_counts, name, c.saturating_mul(count));
    }
    if sub.t_depth > 0 {
        let base = sub
            .touched_qubits
            .iter()
            .filter_map(|&q| t_depths.get(q).copied())
            .max()
            .unwrap_or(0);
        let next = base.saturating_add(sub.t_depth.saturating_mul(count));
        for &q in &sub.touched_qubits {
            if q < t_depths.len() {
                t_depths[q] = next;
            }
        }
    }
    for &q in &sub.touched_qubits {
        if q < touched.len() {
            touched[q] = true;
        }
    }
}

impl Circuit {
    /// Estimate fault-tolerant Clifford+T resources for this circuit without
    /// simulating or flattening repeated subroutines.
    ///
    /// `eps` is the per-rotation synthesis precision (`0 < eps < 1`, typically
    /// `1e-10`). Unbound parametric gates are counted as general continuous
    /// rotations.
    pub fn estimate_resources(&self, eps: f64) -> Result<ResourceEstimate, Error> {
        if !(eps.is_finite() && eps > 0.0 && eps < 1.0) {
            return Err(Error::InvalidArgument(format!(
                "eps must be finite and in (0, 1), got {eps}"
            )));
        }
        self.check_qubit_only("estimate_resources")?;
        let mut estimator = Estimator::new(eps);
        let summary = estimator.estimate_circuit(self);
        Ok(ResourceEstimate {
            logical_qubits: self.n_qubits(),
            t_count: summary.t_count,
            t_depth: summary.t_depth,
            toffoli_count: summary.toffoli_count,
            clifford_count: summary.clifford_count,
            rotation_count: summary.rotation_count,
            measurement_count: summary.measurement_count,
            reset_count: summary.reset_count,
            total_gates: summary.total_gates,
            gate_counts: summary.gate_counts,
            eps,
        })
    }
}
