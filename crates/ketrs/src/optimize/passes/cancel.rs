//! Identity removal, canonicalization, adjacent & commutation-aware
//! cancellation/merging, and single-qubit run consolidation passes.

use super::{Node, ParamBinding, Segment};
use crate::circuit::Operation;
use crate::gate::{Gate, Matrix2, Matrix4};
use crate::observable::{Pauli, PauliString};
use crate::optimize::commute::ops_commute;
use crate::optimize::kak::op_matrix4_on;
use crate::optimize::one_qubit::{
    mat2_identity_phase, mat2_mul, op_matrix2, simplify_trivial_1q, synthesize_1q, wrap_2pi,
    wrap_pi,
};
use num_complex::Complex64 as C64;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

/// Outcome of a single canonicalization stage on a node.
enum CanonStep {
    /// Continue passing the node through later stages.
    Keep { changed: bool },
    /// Node was already dropped or emitted into `out`.
    Done { changed: bool },
}

/// Normalize a single operation, simplifying trivial identities, canonical
/// qubit orderings, weight-0/1 Pauli rotations, and trivial controlled gates.
pub(in crate::optimize) fn canonicalize_and_remove_identities(seg: &mut Segment, tol: f64) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(seg.nodes.len());

    for mut node in std::mem::take(&mut seg.nodes) {
        // Zero-scale parameter binding is actually a constant angle.
        if let Some(ref b) = node.binding
            && b.is_zero(tol)
        {
            node.op.set_angle(b.offset);
            node.binding = None;
            changed = true;
        }

        // Simplify MultiControlled with 0/1 controls and ControlledSwap with 0 controls.
        if node.op.simplify_in_place() {
            changed = true;
        }

        if canonicalize_qubit_order(&mut node.op) {
            changed = true;
        }

        match simplify_pauli_rotation_node(&mut node, &mut seg.global_phase, &mut out, tol) {
            CanonStep::Done { changed: c } => {
                changed |= c;
                continue;
            }
            CanonStep::Keep { changed: c } => {
                changed |= c;
            }
        }

        // Simplify fixed 1-qubit gates.
        if node.binding.is_none()
            && let Operation::Gate { gate, target } = node.op
            && let Some((simplified, phase)) = simplify_trivial_1q(&gate, tol)
        {
            seg.global_phase += phase;
            changed = true;
            if let Some(g) = simplified {
                out.push(Node {
                    op: Operation::Gate { gate: g, target },
                    binding: None,
                });
            }
            continue;
        }

        // Simplify fixed Controlled / MultiControlled / Unitary2 that equal e^{iφ} I.
        if node.binding.is_none()
            && simplify_identity_phase_op(&node.op, &mut seg.global_phase, &mut out, tol)
        {
            changed = true;
            continue;
        }

        out.push(node);
    }

    seg.nodes = out;
    seg.global_phase = wrap_pi(seg.global_phase);
    changed
}

/// Canonicalize symmetric qubit orders so inverses and merges match.
fn canonicalize_qubit_order(op: &mut Operation) -> bool {
    let mut changed = false;
    match op {
        Operation::Swap(a, b) => {
            if *a > *b {
                std::mem::swap(a, b);
                changed = true;
            }
        }
        Operation::ControlledSwap { controls, a, b } => {
            let mut sorted = controls.clone();
            sorted.sort_unstable();
            if sorted != *controls {
                *controls = sorted;
                changed = true;
            }
            if *a > *b {
                std::mem::swap(a, b);
                changed = true;
            }
        }
        Operation::MultiControlled {
            gate,
            controls,
            target,
        } => {
            // For symmetric phase gates (Z, Phase, S, Sdg, T, Tdg), all
            // qubits are interchangeable: sort controls + target together.
            if is_symmetric_phase_gate(gate) {
                let mut all = controls.clone();
                all.push(*target);
                all.sort_unstable();
                let new_target = all.pop().unwrap();
                if all != *controls || new_target != *target {
                    *controls = all;
                    *target = new_target;
                    changed = true;
                }
            } else {
                let mut sorted = controls.clone();
                sorted.sort_unstable();
                if sorted != *controls {
                    *controls = sorted;
                    changed = true;
                }
            }
        }
        Operation::Controlled {
            gate,
            control,
            target,
        } if is_symmetric_phase_gate(gate) && *control > *target => {
            std::mem::swap(control, target);
            changed = true;
        }
        _ => {}
    }
    changed
}

fn is_symmetric_phase_gate(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::Phase(_)
    )
}

/// Simplify weight-0, weight-1, and trivial fixed-angle `PauliRotation` nodes.
fn simplify_pauli_rotation_node(
    node: &mut Node,
    global_phase: &mut f64,
    out: &mut Vec<Node>,
    tol: f64,
) -> CanonStep {
    let Operation::PauliRotation { pauli, theta } = &node.op else {
        return CanonStep::Keep { changed: false };
    };

    if pauli.ops().is_empty() && node.binding.is_none() {
        *global_phase -= *theta / 2.0;
        return CanonStep::Done { changed: true };
    }

    if let &[(target, p)] = pauli.ops() {
        let gate = match p {
            Pauli::I => {
                if node.binding.is_none() {
                    *global_phase -= *theta / 2.0;
                    return CanonStep::Done { changed: true };
                }
                out.push(node.clone());
                return CanonStep::Done { changed: false };
            }
            Pauli::X => Gate::Rx(*theta),
            Pauli::Y => Gate::Ry(*theta),
            Pauli::Z => Gate::Rz(*theta),
        };
        node.op = Operation::Gate { gate, target };
        return CanonStep::Keep { changed: true };
    }

    if node.binding.is_some() {
        return CanonStep::Keep { changed: false };
    }

    let w = wrap_2pi(*theta);
    if w.abs() <= tol {
        return CanonStep::Done { changed: true };
    }
    if (w.abs() - TAU).abs() <= tol {
        *global_phase += PI;
        return CanonStep::Done { changed: true };
    }
    // exp(-i (±π)/2 P) = ∓i P -> single-qubit Paulis!
    let pi_phase = if (w - PI).abs() <= tol {
        Some(-FRAC_PI_2)
    } else if (w + PI).abs() <= tol {
        Some(FRAC_PI_2)
    } else {
        None
    };
    if let Some(dp) = pi_phase {
        *global_phase += dp;
        for &(q, p) in pauli.ops() {
            if let Some(g) = pauli_to_gate(p) {
                out.push(Node {
                    op: Operation::Gate { gate: g, target: q },
                    binding: None,
                });
            }
        }
        return CanonStep::Done { changed: true };
    }

    CanonStep::Keep { changed: false }
}

/// Simplify a fixed `Controlled`, `MultiControlled`, or `Unitary2` whose target
/// unitary equals `e^{iφ} I`. Returns `true` if handled.
fn simplify_identity_phase_op(
    op: &Operation,
    global_phase: &mut f64,
    out: &mut Vec<Node>,
    tol: f64,
) -> bool {
    match op {
        Operation::Controlled {
            gate,
            control,
            target: _,
        } => {
            let Some(phi) = mat2_identity_phase(&gate.matrix(), tol) else {
                return false;
            };
            if phi.abs() > tol {
                let (g, gp) = synthesize_1q(&Gate::Phase(phi).matrix(), tol);
                *global_phase += gp;
                if let Some(g) = g {
                    out.push(Node {
                        op: Operation::Gate {
                            gate: g,
                            target: *control,
                        },
                        binding: None,
                    });
                }
            }
            true
        }
        Operation::MultiControlled {
            gate,
            controls,
            target: _,
        } => {
            let Some(phi) = mat2_identity_phase(&gate.matrix(), tol) else {
                return false;
            };
            if phi.abs() > tol {
                let mut cs = controls.clone();
                cs.sort_unstable();
                match cs.pop() {
                    None => *global_phase += phi,
                    Some(last) => {
                        let phase_gate = if (phi.abs() - PI).abs() <= tol {
                            Gate::Z
                        } else {
                            Gate::Phase(phi)
                        };
                        let simplified = Operation::MultiControlled {
                            gate: phase_gate,
                            controls: cs,
                            target: last,
                        }
                        .simplified();
                        out.push(Node {
                            op: simplified,
                            binding: None,
                        });
                    }
                }
            }
            true
        }
        Operation::Unitary2 { matrix, .. } => {
            let Some(phase) = mat4_identity_phase(matrix, tol) else {
                return false;
            };
            *global_phase += phase;
            true
        }
        _ => false,
    }
}

fn mat4_identity_phase(m: &Matrix4, tol: f64) -> Option<f64> {
    let p = m[0][0];
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            let want = if r == c { p } else { C64::new(0.0, 0.0) };
            if (v - want).norm() > tol {
                return None;
            }
        }
    }
    let phase = wrap_pi(p.arg());
    Some(if phase.abs() <= tol { 0.0 } else { phase })
}

fn pauli_to_gate(p: Pauli) -> Option<Gate> {
    match p {
        Pauli::I => None,
        Pauli::X => Some(Gate::X),
        Pauli::Y => Some(Gate::Y),
        Pauli::Z => Some(Gate::Z),
    }
}

/// Outcome of trying to combine two adjacent (or commuted-adjacent) nodes `a`
/// followed by `b` (`b · a` in matrix order).
enum CombineResult {
    /// Cannot combine.
    None,
    /// Cancel completely, adding `phase` to `global_phase`.
    Cancel(f64),
    /// Replace both with a single node, adding `phase` to `global_phase`.
    Merge(Node, f64),
}

/// Try to cancel or merge `a` followed by `b` acting on the same qubits.
fn try_combine(a: &Node, b: &Node, tol: f64) -> CombineResult {
    // Same-axis rotations (works for BOTH fixed and parametric on the same parameter!).
    if let Some(res) = try_combine_rotations(a, b, tol) {
        return res;
    }

    // Parametric nodes that didn't merge as rotations cannot be combined via matrices.
    if a.binding.is_some() || b.binding.is_some() {
        return CombineResult::None;
    }

    // Fixed single-qubit gates on the same qubit: check exact inverse.
    if let (
        Operation::Gate {
            gate: ga,
            target: ta,
        },
        Operation::Gate {
            gate: gb,
            target: tb,
        },
    ) = (&a.op, &b.op)
        && ta == tb
    {
        let prod = mat2_mul(&gb.matrix(), &ga.matrix());
        if let Some(phase) = mat2_identity_phase(&prod, tol) {
            return CombineResult::Cancel(phase);
        }
    }

    match (&a.op, &b.op) {
        (Operation::Swap(a0, a1), Operation::Swap(b0, b1))
            if (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0) =>
        {
            CombineResult::Cancel(0.0)
        }
        (
            Operation::ControlledSwap {
                controls: ca,
                a: a0,
                b: a1,
            },
            Operation::ControlledSwap {
                controls: cb,
                a: b0,
                b: b1,
            },
        ) if same_qubit_set(ca, cb) && ((a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0)) => {
            CombineResult::Cancel(0.0)
        }
        (
            Operation::Controlled {
                gate: ga,
                control: ca,
                target: ta,
            },
            Operation::Controlled {
                gate: gb,
                control: cb,
                target: tb,
            },
        ) => try_combine_controlled((ga, *ca, *ta), (gb, *cb, *tb), tol),
        (
            Operation::MultiControlled {
                gate: ga,
                controls: ca,
                target: ta,
            },
            Operation::MultiControlled {
                gate: gb,
                controls: cb,
                target: tb,
            },
        ) => try_combine_multi_controlled((ga, ca, *ta), (gb, cb, *tb), tol),
        (
            Operation::Unitary2 {
                matrix: ma,
                qubits: qa,
            },
            Operation::Unitary2 {
                matrix: _,
                qubits: qb,
            },
        ) if (qa[0] == qb[0] && qa[1] == qb[1]) || (qa[0] == qb[1] && qa[1] == qb[0]) => {
            try_combine_unitary2(ma, *qa, &b.op, tol)
        }
        _ => CombineResult::None,
    }
}

fn try_combine_controlled(
    a: (&Gate, usize, usize),
    b: (&Gate, usize, usize),
    tol: f64,
) -> CombineResult {
    let (ga, ca, ta) = a;
    let (gb, cb, tb) = b;

    // Symmetric CZ / CP / CS / CT with swapped control & target.
    if ca == tb
        && ta == cb
        && let (Some(la), Some(lb)) = (phase_angle(ga), phase_angle(gb))
    {
        let sum = wrap_pi(la + lb);
        if sum.abs() <= tol {
            return CombineResult::Cancel(0.0);
        }
        let gate = phase_gate_from_angle(sum, tol);
        let (c, t) = if ca < ta { (ca, ta) } else { (ta, ca) };
        return CombineResult::Merge(
            Node {
                op: Operation::Controlled {
                    gate,
                    control: c,
                    target: t,
                },
                binding: None,
            },
            0.0,
        );
    }

    if ca != cb || ta != tb {
        return CombineResult::None;
    }

    let prod = mat2_mul(&gb.matrix(), &ga.matrix());
    if let Some(phi) = mat2_identity_phase(&prod, tol) {
        if phi.abs() <= tol {
            return CombineResult::Cancel(0.0);
        }
        // Controlled(e^{iφ} I, c, t) = Phase(φ, c)!
        let (g, gp) = synthesize_1q(&Gate::Phase(phi).matrix(), tol);
        return match g {
            None => CombineResult::Cancel(gp),
            Some(gate) => CombineResult::Merge(
                Node {
                    op: Operation::Gate { gate, target: ca },
                    binding: None,
                },
                gp,
            ),
        };
    }

    // Merge two Controlled gates on the same (control, target) into one!
    let (syn, gp) = synthesize_1q(&prod, tol);
    let gate = if gp.abs() <= tol {
        syn.unwrap_or(Gate::Unitary(prod))
    } else {
        // Non-zero phase on controlled gate: keep exact matrix via Gate::Unitary
        // so Controlled(Unitary(prod)) is 1 2q op instead of 2.
        Gate::Unitary(prod)
    };
    CombineResult::Merge(
        Node {
            op: Operation::Controlled {
                gate,
                control: ca,
                target: ta,
            },
            binding: None,
        },
        0.0,
    )
}

fn try_combine_multi_controlled(
    a: (&Gate, &[usize], usize),
    b: (&Gate, &[usize], usize),
    tol: f64,
) -> CombineResult {
    let (ga, ca, ta) = a;
    let (gb, cb, tb) = b;

    if ta == tb && same_qubit_set(ca, cb) {
        let prod = mat2_mul(&gb.matrix(), &ga.matrix());
        if let Some(phi) = mat2_identity_phase(&prod, tol) {
            if phi.abs() <= tol {
                return CombineResult::Cancel(0.0);
            }
            let mut cs = ca.to_vec();
            cs.sort_unstable();
            return match cs.pop() {
                None => CombineResult::Cancel(phi),
                Some(last) => {
                    let gate = phase_gate_from_angle(phi, tol);
                    let op = Operation::MultiControlled {
                        gate,
                        controls: cs,
                        target: last,
                    }
                    .simplified();
                    CombineResult::Merge(Node { op, binding: None }, 0.0)
                }
            };
        }
        let (syn, gp) = synthesize_1q(&prod, tol);
        let gate = if gp.abs() <= tol {
            syn.unwrap_or(Gate::Unitary(prod))
        } else {
            Gate::Unitary(prod)
        };
        let mut cs = ca.to_vec();
        cs.sort_unstable();
        return CombineResult::Merge(
            Node {
                op: Operation::MultiControlled {
                    gate,
                    controls: cs,
                    target: ta,
                },
                binding: None,
            },
            0.0,
        );
    }

    // Symmetric MultiControlled phase gates (e.g. CCZ with permuted qubits).
    if let (Some(la), Some(lb)) = (phase_angle(ga), phase_angle(gb)) {
        let mut qa = ca.to_vec();
        qa.push(ta);
        let mut qb = cb.to_vec();
        qb.push(tb);
        if same_qubit_set(&qa, &qb) {
            let sum = wrap_pi(la + lb);
            if sum.abs() <= tol {
                return CombineResult::Cancel(0.0);
            }
            qa.sort_unstable();
            let last = qa.pop().unwrap();
            return CombineResult::Merge(
                Node {
                    op: Operation::MultiControlled {
                        gate: phase_gate_from_angle(sum, tol),
                        controls: qa,
                        target: last,
                    }
                    .simplified(),
                    binding: None,
                },
                0.0,
            );
        }
    }

    CombineResult::None
}

fn try_combine_unitary2(ma: &Matrix4, qa: [usize; 2], b_op: &Operation, tol: f64) -> CombineResult {
    let mb_aligned = op_matrix4_on(b_op, qa);
    let mut prod = [[C64::new(0.0, 0.0); 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            for k in 0..4 {
                prod[r][c] += mb_aligned[r][k] * ma[k][c];
            }
        }
    }
    match mat4_identity_phase(&prod, tol) {
        Some(phase) => CombineResult::Cancel(phase),
        None => CombineResult::None,
    }
}

fn phase_angle(g: &Gate) -> Option<f64> {
    match *g {
        Gate::Z => Some(PI),
        Gate::S => Some(FRAC_PI_2),
        Gate::Sdg => Some(-FRAC_PI_2),
        Gate::T => Some(PI / 4.0),
        Gate::Tdg => Some(-PI / 4.0),
        Gate::Phase(l) => Some(l),
        _ => None,
    }
}

fn phase_gate_from_angle(angle: f64, tol: f64) -> Gate {
    let w = wrap_pi(angle);
    if (w.abs() - PI).abs() <= tol {
        Gate::Z
    } else if (w - FRAC_PI_2).abs() <= tol {
        Gate::S
    } else if (w + FRAC_PI_2).abs() <= tol {
        Gate::Sdg
    } else if (w - PI / 4.0).abs() <= tol {
        Gate::T
    } else if (w + PI / 4.0).abs() <= tol {
        Gate::Tdg
    } else {
        Gate::Phase(w)
    }
}

fn same_qubit_set(a: &[usize], b: &[usize]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_unstable();
    sb.sort_unstable();
    sa == sb
}

/// Rotation family for merging fixed & parametric same-axis rotations.
#[derive(Clone, PartialEq, Eq)]
enum RotKind {
    Rx(usize),
    Ry(usize),
    Rz(usize),
    Phase(usize),
    CRx(usize, usize),
    CRy(usize, usize),
    CRz(usize, usize),
    CP(usize, usize), // canonicalized (min, max)
    Pauli(PauliString),
}

impl RotKind {
    fn is_phase_period_2pi(&self) -> bool {
        matches!(self, RotKind::Phase(_) | RotKind::CP(_, _))
    }

    fn build(&self, angle: f64) -> Operation {
        match self {
            RotKind::Rx(q) => Operation::Gate {
                gate: Gate::Rx(angle),
                target: *q,
            },
            RotKind::Ry(q) => Operation::Gate {
                gate: Gate::Ry(angle),
                target: *q,
            },
            RotKind::Rz(q) => Operation::Gate {
                gate: Gate::Rz(angle),
                target: *q,
            },
            RotKind::Phase(q) => Operation::Gate {
                gate: Gate::Phase(angle),
                target: *q,
            },
            RotKind::CRx(c, t) => Operation::Controlled {
                gate: Gate::Rx(angle),
                control: *c,
                target: *t,
            },
            RotKind::CRy(c, t) => Operation::Controlled {
                gate: Gate::Ry(angle),
                control: *c,
                target: *t,
            },
            RotKind::CRz(c, t) => Operation::Controlled {
                gate: Gate::Rz(angle),
                control: *c,
                target: *t,
            },
            RotKind::CP(c, t) => Operation::Controlled {
                gate: Gate::Phase(angle),
                control: *c,
                target: *t,
            },
            RotKind::Pauli(p) => Operation::PauliRotation {
                pauli: p.clone(),
                theta: angle,
            },
        }
    }
}

/// Extract `(RotKind, fixed_angle, extra_global_phase)` from a node if it is
/// a rotation (fixed or parametric).
fn as_rotation(node: &Node) -> Option<(RotKind, f64, f64)> {
    match &node.op {
        Operation::Gate { gate, target } => match *gate {
            Gate::Rx(v) => Some((RotKind::Rx(*target), v, 0.0)),
            Gate::Ry(v) => Some((RotKind::Ry(*target), v, 0.0)),
            Gate::Rz(v) => Some((RotKind::Rz(*target), v, 0.0)),
            Gate::Phase(v) => Some((RotKind::Phase(*target), v, 0.0)),
            Gate::X if node.binding.is_none() => Some((RotKind::Rx(*target), PI, FRAC_PI_2)),
            Gate::Y if node.binding.is_none() => Some((RotKind::Ry(*target), PI, FRAC_PI_2)),
            Gate::Z if node.binding.is_none() => Some((RotKind::Phase(*target), PI, 0.0)),
            Gate::S if node.binding.is_none() => Some((RotKind::Phase(*target), FRAC_PI_2, 0.0)),
            Gate::Sdg if node.binding.is_none() => Some((RotKind::Phase(*target), -FRAC_PI_2, 0.0)),
            Gate::T if node.binding.is_none() => Some((RotKind::Phase(*target), PI / 4.0, 0.0)),
            Gate::Tdg if node.binding.is_none() => Some((RotKind::Phase(*target), -PI / 4.0, 0.0)),
            _ => None,
        },
        Operation::Controlled {
            gate,
            control,
            target,
        } => match *gate {
            Gate::Rx(v) => Some((RotKind::CRx(*control, *target), v, 0.0)),
            Gate::Ry(v) => Some((RotKind::CRy(*control, *target), v, 0.0)),
            Gate::Rz(v) => Some((RotKind::CRz(*control, *target), v, 0.0)),
            Gate::Phase(v) => {
                let (c, t) = if control < target {
                    (*control, *target)
                } else {
                    (*target, *control)
                };
                Some((RotKind::CP(c, t), v, 0.0))
            }
            Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg if node.binding.is_none() => {
                let (c, t) = if control < target {
                    (*control, *target)
                } else {
                    (*target, *control)
                };
                Some((RotKind::CP(c, t), phase_angle(gate).unwrap(), 0.0))
            }
            _ => None,
        },
        Operation::PauliRotation { pauli, theta } => {
            Some((RotKind::Pauli(pauli.clone()), *theta, 0.0))
        }
        _ => None,
    }
}

fn try_combine_rotations(a: &Node, b: &Node, tol: f64) -> Option<CombineResult> {
    let (mut ka, va, mut pa) = as_rotation(a)?;
    let (mut kb, vb, mut pb) = as_rotation(b)?;

    // Allow Rz and Phase on the same qubit to merge (Phase(λ) = e^{iλ/2} Rz(λ))!
    match (&ka, &kb) {
        (RotKind::Rz(qa), RotKind::Phase(qb)) if qa == qb && b.binding.is_none() => {
            kb = RotKind::Rz(*qb);
            pb += vb / 2.0;
        }
        (RotKind::Phase(qa), RotKind::Rz(qb)) if qa == qb && a.binding.is_none() => {
            ka = RotKind::Rz(*qa);
            pa += va / 2.0;
        }
        _ => {}
    }

    if ka != kb {
        return None;
    }

    let extra_phase = pa + pb;
    let (total, combined_binding) =
        ParamBinding::merge_angles(va, a.binding.as_ref(), vb, b.binding.as_ref(), tol);

    if let Some(binding) = combined_binding {
        let op = ka.build(binding.offset);
        return Some(CombineResult::Merge(
            Node {
                op,
                binding: Some(binding),
            },
            extra_phase,
        ));
    }

    // Both fixed (or parametric parts cancelled out).
    if ka.is_phase_period_2pi() {
        let w = wrap_pi(total);
        if w.abs() <= tol {
            return Some(CombineResult::Cancel(extra_phase));
        }
        let op = match ka {
            RotKind::Phase(q) => Operation::Gate {
                gate: phase_gate_from_angle(w, tol),
                target: q,
            },
            RotKind::CP(c, t) => Operation::Controlled {
                gate: phase_gate_from_angle(w, tol),
                control: c,
                target: t,
            },
            _ => unreachable!(),
        };
        Some(CombineResult::Merge(
            Node { op, binding: None },
            extra_phase,
        ))
    } else {
        let w = wrap_2pi(total);
        if w.abs() <= tol {
            return Some(CombineResult::Cancel(extra_phase));
        }
        if (w.abs() - TAU).abs() <= tol {
            return match ka {
                // Controlled(-I) = Z on control!
                RotKind::CRx(c, _) | RotKind::CRy(c, _) | RotKind::CRz(c, _) => {
                    Some(CombineResult::Merge(
                        Node {
                            op: Operation::Gate {
                                gate: Gate::Z,
                                target: c,
                            },
                            binding: None,
                        },
                        extra_phase,
                    ))
                }
                _ => Some(CombineResult::Cancel(extra_phase + PI)),
            };
        }
        // Clean single-qubit synthesis if it became a named gate (e.g. Rz(π) -> Z).
        let op = ka.build(w);
        if let Operation::Gate { gate, target } = op {
            let (syn, gp) = synthesize_1q(&gate.matrix(), tol);
            return match syn {
                None => Some(CombineResult::Cancel(extra_phase + gp)),
                Some(g) => Some(CombineResult::Merge(
                    Node {
                        op: Operation::Gate { gate: g, target },
                        binding: None,
                    },
                    extra_phase + gp,
                )),
            };
        }
        Some(CombineResult::Merge(
            Node { op, binding: None },
            extra_phase,
        ))
    }
}

/// Pass: cancel adjacent inverses and merge adjacent same-axis rotations
/// (respecting qubit dependencies in O(N)).
pub(in crate::optimize) fn merge_and_cancel_adjacent(seg: &mut Segment, tol: f64) -> bool {
    let mut changed = false;
    let mut nodes: Vec<Option<Node>> = Vec::with_capacity(seg.nodes.len());
    let mut last_on: Vec<Option<usize>> = vec![None; seg.n_qubits];

    for node in std::mem::take(&mut seg.nodes) {
        let qs = node.op.qubits_iter();
        // Check if every qubit of `node` currently points to the same live predecessor.
        let same_pred = qs
            .clone()
            .next()
            .and_then(|q0| last_on[q0])
            .filter(|&p| qs.clone().all(|q| last_on[q] == Some(p)));

        if let Some(prev_idx) = same_pred
            && let Some(prev_node) = &nodes[prev_idx]
        {
            match try_combine(prev_node, &node, tol) {
                CombineResult::Cancel(phase) => {
                    seg.global_phase += phase;
                    nodes[prev_idx] = None;
                    // Recompute last_on for affected qubits by scanning backward.
                    recompute_last_on(&nodes, qs, &mut last_on);
                    changed = true;
                    continue;
                }
                CombineResult::Merge(merged, phase) => {
                    seg.global_phase += phase;
                    let old_qs = if prev_node.op.qubits_iter().eq(merged.op.qubits_iter()) {
                        None
                    } else {
                        Some(prev_node.op.qubits())
                    };
                    nodes[prev_idx] = Some(merged);
                    if let Some(old_qs) = old_qs {
                        recompute_last_on(&nodes, old_qs, &mut last_on);
                    }
                    changed = true;
                    continue;
                }
                CombineResult::None => {}
            }
        }

        let idx = nodes.len();
        for q in qs {
            last_on[q] = Some(idx);
        }
        nodes.push(Some(node));
    }

    seg.nodes = nodes.into_iter().flatten().collect();
    seg.global_phase = wrap_pi(seg.global_phase);
    changed
}

fn recompute_last_on(
    nodes: &[Option<Node>],
    qubits: impl IntoIterator<Item = usize>,
    last_on: &mut [Option<usize>],
) {
    for q in qubits {
        last_on[q] = None;
        for (idx, maybe) in nodes.iter().enumerate().rev() {
            if let Some(n) = maybe
                && n.op.qubits_iter().contains(q)
            {
                last_on[q] = Some(idx);
                break;
            }
        }
    }
}

/// Pass: consolidate maximal runs of fixed 1-qubit gates on each qubit into
/// 0 or 1 minimal canonical gate.
pub(in crate::optimize) fn optimize_1q_runs(seg: &mut Segment, tol: f64) -> bool {
    let n = seg.n_qubits;
    let mut changed = false;
    let mut out: Vec<Option<Node>> = Vec::with_capacity(seg.nodes.len());

    // Per-qubit active run: (first_slot_in_out, accumulated_matrix, count).
    let mut run: Vec<Option<(usize, Matrix2, usize)>> = vec![None; n];

    for node in std::mem::take(&mut seg.nodes) {
        if node.binding.is_none()
            && let Some((q, m)) = op_matrix2(&node.op)
        {
            if let Some((_, acc, count)) = &mut run[q] {
                *acc = mat2_mul(&m, acc);
                *count += 1;
                changed = true;
            } else {
                let slot = out.len();
                out.push(Some(node));
                run[q] = Some((slot, m, 1));
            }
            continue;
        }

        // Flush any qubit touched by this non-1q / parametric op.
        for q in node.op.qubits_iter() {
            changed |= flush_1q_run(q, &mut run, &mut out, &mut seg.global_phase, tol);
        }
        out.push(Some(node));
    }

    for q in 0..n {
        changed |= flush_1q_run(q, &mut run, &mut out, &mut seg.global_phase, tol);
    }

    seg.nodes = out.into_iter().flatten().collect();
    seg.global_phase = wrap_pi(seg.global_phase);
    changed
}

fn flush_1q_run(
    q: usize,
    run: &mut [Option<(usize, Matrix2, usize)>],
    out: &mut [Option<Node>],
    global_phase: &mut f64,
    tol: f64,
) -> bool {
    let Some((slot, mat, count)) = run[q].take() else {
        return false;
    };
    let needs_synth = count > 1
        || matches!(
            out[slot].as_ref().map(|n| &n.op),
            Some(Operation::Gate {
                gate: Gate::Unitary(_) | Gate::U { .. },
                ..
            })
        );
    if !needs_synth {
        return false;
    }

    let (syn, phase) = synthesize_1q(&mat, tol);
    match syn {
        None => {
            *global_phase += phase;
            out[slot] = None;
            true
        }
        Some(gate) => {
            let existing_is_u = matches!(
                out[slot].as_ref().map(|n| &n.op),
                Some(Operation::Gate {
                    gate: Gate::U { .. },
                    ..
                })
            );
            // Avoid floating-point oscillation replacing a single U gate with another U gate.
            if count == 1 && existing_is_u && matches!(gate, Gate::U { .. }) {
                return false;
            }
            let new_op = Operation::Gate { gate, target: q };
            if count > 1 || out[slot].as_ref().map(|n| &n.op) != Some(&new_op) {
                *global_phase += phase;
                out[slot] = Some(Node {
                    op: new_op,
                    binding: None,
                });
                true
            } else {
                false
            }
        }
    }
}

/// Pass: commutation-aware cancellation and rotation merging.
///
/// For each operation `i`, scans forward across commuting operations on its
/// qubits to find a matching inverse or mergeable rotation `j`. Moving `i`
/// forward to `j` is provably valid whenever `i` commutes with every live
/// operation between `i` and `j` that shares a qubit with `i` (since ops on
/// disjoint qubits trivially commute!).
pub(in crate::optimize) fn commutative_cancellation(seg: &mut Segment, tol: f64) -> bool {
    let mut changed = false;
    let len = seg.nodes.len();
    if len < 2 {
        return false;
    }

    // Build per-qubit occurrence lists so we only inspect ops sharing a qubit.
    let mut nodes: Vec<Option<Node>> = seg.nodes.drain(..).map(Some).collect();
    let mut wire: Vec<Vec<usize>> = vec![Vec::new(); seg.n_qubits];
    for (idx, maybe) in nodes.iter().enumerate() {
        if let Some(n) = maybe {
            for q in n.op.qubits_iter() {
                wire[q].push(idx);
            }
        }
    }

    // Track cursor position in each wire to avoid rescanning past `i`.
    let mut cursor = vec![0usize; seg.n_qubits];

    for i in 0..len {
        let Some(node_i) = nodes[i].clone() else {
            continue;
        };
        let qs_i = node_i.op.qubits();
        let i_param = node_i.binding.is_some();
        if qs_i.is_empty() {
            continue;
        }

        // Advance each qubit's cursor to `i`.
        for &q in &qs_i {
            while cursor[q] < wire[q].len() && wire[q][cursor[q]] <= i {
                cursor[q] += 1;
            }
        }

        // Walk forward in increasing index order over the union of wires in `qs_i`.
        let mut ptrs: Vec<usize> = qs_i.iter().map(|&q| cursor[q]).collect();
        let mut last_checked = i;

        loop {
            // Find the smallest next index across `qs_i`.
            let mut next_j = usize::MAX;
            for (k, &q) in qs_i.iter().enumerate() {
                while ptrs[k] < wire[q].len() && nodes[wire[q][ptrs[k]]].is_none() {
                    ptrs[k] += 1;
                }
                if ptrs[k] < wire[q].len() {
                    next_j = next_j.min(wire[q][ptrs[k]]);
                }
            }
            if next_j == usize::MAX {
                break;
            }
            // Advance all pointers sitting at `next_j`.
            for (k, &q) in qs_i.iter().enumerate() {
                if ptrs[k] < wire[q].len() && wire[q][ptrs[k]] == next_j {
                    ptrs[k] += 1;
                }
            }
            if next_j == last_checked {
                continue;
            }
            last_checked = next_j;

            let Some(node_j) = &nodes[next_j] else {
                continue;
            };
            let j_param = node_j.binding.is_some();

            // First check if `node_i` and `node_j` can combine (cancel or merge)!
            // Because `node_i` commuted with every live op in `(i, next_j)` sharing
            // a qubit with `node_i`, moving `node_i` directly in front of `node_j`
            // is 100% sound!
            match try_combine(&node_i, node_j, tol) {
                CombineResult::Cancel(phase) => {
                    seg.global_phase += phase;
                    nodes[i] = None;
                    nodes[next_j] = None;
                    changed = true;
                    break;
                }
                CombineResult::Merge(merged, phase) => {
                    // Only commit a merge if qubit support didn't grow unexpectedly
                    // (it's placed at `next_j`, which already holds `node_j`).
                    debug_assert!(
                        merged
                            .op
                            .qubits_iter()
                            .all(|q| node_j.op.qubits_iter().contains(q))
                    );
                    seg.global_phase += phase;
                    nodes[i] = None;
                    nodes[next_j] = Some(merged);
                    changed = true;
                    break;
                }
                CombineResult::None => {}
            }

            // Can `node_i` commute past `node_j`?
            if !ops_commute(&node_i.op, &node_j.op, i_param, j_param, tol) {
                break;
            }
        }
    }

    seg.nodes = nodes.into_iter().flatten().collect();
    seg.global_phase = wrap_pi(seg.global_phase);
    changed
}
