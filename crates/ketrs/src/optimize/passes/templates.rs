//! Swap network, local Clifford/phase-gadget template, Pauli-rotation
//! conjugation, and Clifford Pauli-pushing rewrite passes.

use super::cnot_gf2::optimize_cnot_subcircuits;
use super::{Node, ParamBinding, Segment, next_on, prev_on};
use crate::circuit::Operation;
use crate::gate::Gate;
use crate::observable::{Pauli, PauliString};
use crate::optimize::one_qubit::{as_rz_and_phase, wrap_2pi, wrap_pi};
use crate::optimize::{Basis, OptimizationLevel};
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, PI};

/// Pass: Clifford, phase-gadget, swap, and multi-qubit template rewrites.
pub(in crate::optimize) fn clifford_and_template_rewrites(
    seg: &mut Segment,
    level: OptimizationLevel,
    basis: Basis,
    keep_real: bool,
    tol: f64,
) -> bool {
    let mut changed = false;

    // 1. Push 1q gates past SWAPs when it exposes adjacent SWAP cancellation,
    //    and simplify contiguous SWAP networks into minimal transpositions.
    if simplify_swap_networks(seg) {
        changed = true;
    }

    // 2. Local Clifford / phase-gadget templates on per-qubit windows.
    if apply_local_templates(seg, basis, keep_real, tol) {
        changed = true;
    }

    // 3. Level 3 multi-qubit optimizations:
    if level == OptimizationLevel::Level3 {
        // 3a. Clifford conjugation of Pauli rotations (C P C† -> P', saves 2 gates!).
        if conjugate_pauli_rotations(seg, keep_real) {
            changed = true;
        }
        // 3b. Clifford Pauli pushing (X/Z through CX/CZ to cancel on the other side).
        if push_paulis_through_cliffords(seg) {
            changed = true;
        }
        // 3c. 3-qubit CNOT bridge/triangle reductions & GF(2) CNOT subcircuit optimization!
        if optimize_cnot_subcircuits(seg) {
            changed = true;
        }
    }

    changed
}

fn is_fixed_gate(nodes: &[Option<Node>], idx: usize, expected: Gate, q: usize) -> bool {
    matches!(
        nodes[idx].as_ref(),
        Some(Node {
            op: Operation::Gate { gate, target },
            binding: None,
        }) if *gate == expected && *target == q
    )
}

/// Simplify contiguous runs of SWAP gates into the minimal number of
/// transpositions (`n - cycles`), and push 1-qubit gates across a SWAP when
/// another SWAP on the same pair immediately follows (`SWAP G(a) SWAP -> G(b)`).
fn simplify_swap_networks(seg: &mut Segment) -> bool {
    let mut changed = cancel_sandwiched_swaps(seg);
    changed |= collapse_contiguous_swaps(seg);
    changed
}

/// Cancel `SWAP(a, b) · (1q gates on a/b) · SWAP(a, b)` by remapping `a <-> b`.
fn cancel_sandwiched_swaps(seg: &mut Segment) -> bool {
    let n_ops = seg.nodes.len();
    if n_ops < 2 {
        return false;
    }
    let mut changed = false;
    let mut nodes: Vec<Option<Node>> = seg.nodes.drain(..).map(Some).collect();
    for i in 0..n_ops {
        let Some(&Operation::Swap(a, b)) = nodes[i].as_ref().map(|n| &n.op) else {
            continue;
        };
        // Walk forward on wires {a, b}: collect 1q gates on a or b until hitting
        // either a matching Swap(a, b) or a blocker.
        let mut middle_1q = Vec::new();
        let mut matched = None;
        for (j, maybe) in nodes.iter().enumerate().skip(i + 1) {
            let Some(nj) = maybe else { continue };
            let qs = nj.op.qubits_iter();
            if !qs.contains(a) && !qs.contains(b) {
                continue;
            }
            if matches!(nj.op, Operation::Swap(x, y) if (x == a && y == b) || (x == b && y == a)) {
                matched = Some(j);
                break;
            }
            if qs.len() == 1 {
                middle_1q.push(j);
            } else {
                break;
            }
        }
        if let Some(j) = matched {
            // Cancel both SWAPs and swap a <-> b on all intervening 1q ops!
            nodes[i] = None;
            nodes[j] = None;
            let mut map: Vec<usize> = (0..seg.n_qubits).collect();
            map.swap(a, b);
            for m in middle_1q {
                if let Some(nm) = &mut nodes[m] {
                    nm.op = nm.op.remapped(&map);
                }
            }
            changed = true;
        }
    }
    seg.nodes = nodes.into_iter().flatten().collect();
    changed
}

/// Collapse any contiguous run of >= 2 pure SWAP gates into minimal transpositions.
fn collapse_contiguous_swaps(seg: &mut Segment) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(seg.nodes.len());
    let mut i = 0;
    while i < seg.nodes.len() {
        if !matches!(seg.nodes[i].op, Operation::Swap(..)) {
            out.push(seg.nodes[i].clone());
            i += 1;
            continue;
        }
        let start = i;
        while i < seg.nodes.len() && matches!(seg.nodes[i].op, Operation::Swap(..)) {
            i += 1;
        }
        let run_len = i - start;
        if run_len < 2 {
            out.push(seg.nodes[start].clone());
            continue;
        }
        // Compute net permutation of the swap run.
        let mut perm: Vec<usize> = (0..seg.n_qubits).collect();
        for node in &seg.nodes[start..i] {
            if let Operation::Swap(a, b) = node.op {
                perm.swap(a, b);
            }
        }
        // Decompose `perm` into minimal swaps (`n - cycles`).
        let mut cur: Vec<usize> = (0..seg.n_qubits).collect();
        let mut pos: Vec<usize> = (0..seg.n_qubits).collect();
        let mut minimal = Vec::new();
        for q in 0..seg.n_qubits {
            let want = perm[q];
            if cur[q] != want {
                let p = pos[want];
                let (lo, hi) = if q < p { (q, p) } else { (p, q) };
                minimal.push(Node {
                    op: Operation::Swap(lo, hi),
                    binding: None,
                });
                let old_q = cur[q];
                cur.swap(q, p);
                pos[want] = q;
                pos[old_q] = p;
            }
        }
        if minimal.len() < run_len {
            out.extend(minimal);
            changed = true;
        } else {
            out.extend_from_slice(&seg.nodes[start..i]);
        }
    }
    seg.nodes = out;
    changed
}

/// Apply local Clifford & phase-gadget rewrites on the DAG:
/// - `H(t) CX(c, t) H(t)` -> `CZ(c, t)` (in `Basis::Native`)
/// - `H(c) H(t) CX(c, t) H(c) H(t)` -> `CX(t, c)`
/// - `CX(c, t) Rz(θ, t) CX(c, t)` -> `Rzz(θ, c, t)` (in `Basis::Native`, fixed OR parametric!)
/// - `CX(c, t) Rx(θ, c) CX(c, t)` -> `Rxx(θ, c, t)` (in `Basis::Native`, fixed OR parametric!)
/// - `CX(c, t) Rz(π, t) CX(c, t)` -> `Z(c) Z(t)` + phase `-π/2` (even in `Basis::Cx`!)
fn apply_local_templates(seg: &mut Segment, basis: Basis, keep_real: bool, tol: f64) -> bool {
    let n_ops = seg.nodes.len();
    if n_ops < 3 {
        return false;
    }

    let mut nodes: Vec<Option<Node>> = seg.nodes.drain(..).map(Some).collect();
    let mut changed = false;

    for i in 0..n_ops {
        let Some(Node {
            op:
                Operation::Controlled {
                    gate: Gate::X,
                    control: c,
                    target: t,
                },
            binding: None,
        }) = nodes[i]
        else {
            continue;
        };

        // Template 1: H(c) H(t) CX(c, t) H(c) H(t) -> CX(t, c).
        if let (Some(pc), Some(pt), Some(nc), Some(nt)) = (
            prev_on(&nodes, i, c),
            prev_on(&nodes, i, t),
            next_on(&nodes, i, c),
            next_on(&nodes, i, t),
        ) && is_fixed_gate(&nodes, pc, Gate::H, c)
            && is_fixed_gate(&nodes, pt, Gate::H, t)
            && is_fixed_gate(&nodes, nc, Gate::H, c)
            && is_fixed_gate(&nodes, nt, Gate::H, t)
        {
            nodes[pc] = None;
            nodes[pt] = None;
            nodes[nc] = None;
            nodes[nt] = None;
            nodes[i] = Some(Node {
                op: Operation::Controlled {
                    gate: Gate::X,
                    control: t,
                    target: c,
                },
                binding: None,
            });
            changed = true;
            continue;
        }

        // Template 2: H(t) CX(c, t) H(t) -> CZ(c, t) (Native basis).
        if basis == Basis::Native
            && let (Some(pt), Some(nt)) = (prev_on(&nodes, i, t), next_on(&nodes, i, t))
            && is_fixed_gate(&nodes, pt, Gate::H, t)
            && is_fixed_gate(&nodes, nt, Gate::H, t)
        {
            nodes[pt] = None;
            nodes[nt] = None;
            let (lo, hi) = if c < t { (c, t) } else { (t, c) };
            nodes[i] = Some(Node {
                op: Operation::Controlled {
                    gate: Gate::Z,
                    control: lo,
                    target: hi,
                },
                binding: None,
            });
            changed = true;
            continue;
        }

        // Template 3: CX(c, t) · Rz(θ, t) · CX(c, t) -> Rzz(θ, c, t) (in Native, !keep_real).
        // Also works for fixed Phase(λ, t) (adds λ/2 to global phase) and parametric Rz!
        if !keep_real
            && let (Some(nc), Some(nt)) = (next_on(&nodes, i, c), next_on(&nodes, i, t))
            && let Some(mid) = nodes[nt].clone()
            && let Some(nt2) = next_on(&nodes, nt, t)
            && nc == nt2
            && is_fixed_cx(&nodes, nc, c, t)
            && let Some((theta, extra_phase, binding)) = extract_rz_info(&mid, t, tol)
        {
            // Even in Basis::Cx, if theta == ±π (fixed), replace with Z(c) Z(t)!
            if binding.is_none() && (wrap_pi(theta).abs() - PI).abs() <= tol {
                let sign = if wrap_2pi(theta) > 0.0 { -1.0 } else { 1.0 };
                seg.global_phase += extra_phase + sign * FRAC_PI_2;
                nodes[i] = Some(Node {
                    op: Operation::Gate {
                        gate: Gate::Z,
                        target: c,
                    },
                    binding: None,
                });
                nodes[nt] = Some(Node {
                    op: Operation::Gate {
                        gate: Gate::Z,
                        target: t,
                    },
                    binding: None,
                });
                nodes[nc] = None;
                changed = true;
                continue;
            }
            if basis == Basis::Native {
                seg.global_phase += extra_phase;
                let pauli =
                    PauliString::new([(c, Pauli::Z), (t, Pauli::Z)]).expect("distinct qubits");
                nodes[i] = None;
                nodes[nt] = Some(Node {
                    op: Operation::PauliRotation { pauli, theta },
                    binding,
                });
                nodes[nc] = None;
                changed = true;
                continue;
            }
        }

        // Template 4: CX(c, t) · Rx(θ, c) · CX(c, t) -> Rxx(θ, c, t) (in Native, !keep_real).
        if basis == Basis::Native
            && !keep_real
            && let (Some(nc), Some(nt)) = (next_on(&nodes, i, c), next_on(&nodes, i, t))
            && let Some(mid) = nodes[nc].clone()
            && let Some(nc2) = next_on(&nodes, nc, c)
            && nt == nc2
            && is_fixed_cx(&nodes, nt, c, t)
            && let Operation::Gate {
                gate: Gate::Rx(theta),
                target,
            } = mid.op
            && target == c
        {
            let pauli = PauliString::new([(c, Pauli::X), (t, Pauli::X)]).expect("distinct qubits");
            nodes[i] = None;
            nodes[nc] = Some(Node {
                op: Operation::PauliRotation { pauli, theta },
                binding: mid.binding,
            });
            nodes[nt] = None;
            changed = true;
            continue;
        }
    }

    seg.nodes = nodes.into_iter().flatten().collect();
    seg.global_phase = wrap_pi(seg.global_phase);
    changed
}

fn is_fixed_cx(nodes: &[Option<Node>], idx: usize, c: usize, t: usize) -> bool {
    matches!(
        nodes[idx],
        Some(Node {
            op: Operation::Controlled {
                gate: Gate::X,
                control,
                target,
            },
            binding: None,
        }) if control == c && target == t
    )
}

fn extract_rz_info(node: &Node, t: usize, tol: f64) -> Option<(f64, f64, Option<ParamBinding>)> {
    match (&node.op, &node.binding) {
        (
            Operation::Gate {
                gate: Gate::Rz(v),
                target,
            },
            b,
        ) if *target == t => Some((*v, 0.0, b.clone())),
        (
            Operation::Gate {
                gate: Gate::Phase(v),
                target,
            },
            None,
        ) if *target == t => Some((*v, *v / 2.0, None)),
        (Operation::Gate { gate, target }, None) if *target == t => {
            as_rz_and_phase(gate, tol).map(|(ang, ph)| (ang, ph, None))
        }
        _ => None,
    }
}

/// Level 3 pass: conjugate a `PauliRotation` by matching single-qubit Clifford
/// gates `C(q)` on both sides: `C(q) · exp(-i θ/2 P) · C†(q) = exp(-i (±θ)/2 P')`!
/// Saves 2 gates per match (works for both fixed and parametric rotations).
fn conjugate_pauli_rotations(seg: &mut Segment, keep_real: bool) -> bool {
    let n_ops = seg.nodes.len();
    if n_ops < 3 {
        return false;
    }
    let mut nodes: Vec<Option<Node>> = seg.nodes.drain(..).map(Some).collect();
    let mut changed = false;

    for i in 0..n_ops {
        let Some(Node {
            op: Operation::PauliRotation { pauli, theta },
            binding,
        }) = nodes[i].clone()
        else {
            continue;
        };
        if pauli.weight() < 2 {
            continue;
        }

        let mut ops_vec: Vec<(usize, Pauli)> = pauli.ops().to_vec();
        let mut cur_theta = theta;
        let mut cur_binding = binding;
        let mut any_here = false;

        for entry in &mut ops_vec {
            let (q, p) = *entry;
            let (Some(prev_idx), Some(next_idx)) = (prev_on(&nodes, i, q), next_on(&nodes, i, q))
            else {
                continue;
            };
            let (Some(pn), Some(nn)) = (&nodes[prev_idx], &nodes[next_idx]) else {
                continue;
            };
            if pn.binding.is_some() || nn.binding.is_some() {
                continue;
            }
            let (
                Operation::Gate {
                    gate: gp,
                    target: tp,
                },
                Operation::Gate {
                    gate: gn,
                    target: tn,
                },
            ) = (&pn.op, &nn.op)
            else {
                continue;
            };
            if *tp != q || *tn != q {
                continue;
            }

            // Matrix order: gn · exp(-i θ/2 P) · gp = exp(-i θ/2 (gn P gp))
            // when gn == gp†!
            if *gp != gn.inverse() {
                continue;
            }
            let Some((new_p, sign)) = conjugate_1q_clifford(*gn, p) else {
                continue;
            };
            if keep_real {
                // Only accept if parity of Y count stays odd (keeps rotation real).
                let old_y = usize::from(p == Pauli::Y);
                let new_y = usize::from(new_p == Pauli::Y);
                if old_y != new_y {
                    continue;
                }
            }
            entry.1 = new_p;
            if sign < 0.0 {
                cur_theta = -cur_theta;
                if let Some(b) = &mut cur_binding {
                    *b = b.scaled(-1.0);
                }
            }
            nodes[prev_idx] = None;
            nodes[next_idx] = None;
            any_here = true;
            changed = true;
        }

        if any_here {
            let new_pauli = PauliString::new(ops_vec).expect("same distinct qubits");
            nodes[i] = Some(Node {
                op: Operation::PauliRotation {
                    pauli: new_pauli,
                    theta: cur_theta,
                },
                binding: cur_binding,
            });
        }
    }

    seg.nodes = nodes.into_iter().flatten().collect();
    changed
}

/// Conjugate a single-qubit Pauli `p` by a single-qubit Clifford `gate`:
/// returns `Some((p', sign))` such that `gate · p · gate† = sign · p'`,
/// or `None` if `gate` is not one of `{H, S, Sdg, X, Y, Z}`.
pub(in crate::optimize) fn conjugate_1q_clifford(gate: Gate, p: Pauli) -> Option<(Pauli, f64)> {
    Some(match gate {
        Gate::H => match p {
            Pauli::X => (Pauli::Z, 1.0),
            Pauli::Y => (Pauli::Y, -1.0),
            Pauli::Z => (Pauli::X, 1.0),
            Pauli::I => (Pauli::I, 1.0),
        },
        // S · P · S†: S X S† = Y, S Y S† = -X, S Z S† = Z.
        Gate::S => match p {
            Pauli::X => (Pauli::Y, 1.0),
            Pauli::Y => (Pauli::X, -1.0),
            Pauli::Z => (Pauli::Z, 1.0),
            Pauli::I => (Pauli::I, 1.0),
        },
        // S† · P · S: S† X S = -Y, S† Y S = X, S† Z S = Z.
        Gate::Sdg => match p {
            Pauli::X => (Pauli::Y, -1.0),
            Pauli::Y => (Pauli::X, 1.0),
            Pauli::Z => (Pauli::Z, 1.0),
            Pauli::I => (Pauli::I, 1.0),
        },
        Gate::X => match p {
            Pauli::X => (Pauli::X, 1.0),
            Pauli::Y => (Pauli::Y, -1.0),
            Pauli::Z => (Pauli::Z, -1.0),
            Pauli::I => (Pauli::I, 1.0),
        },
        Gate::Y => match p {
            Pauli::X => (Pauli::X, -1.0),
            Pauli::Y => (Pauli::Y, 1.0),
            Pauli::Z => (Pauli::Z, -1.0),
            Pauli::I => (Pauli::I, 1.0),
        },
        Gate::Z => match p {
            Pauli::X => (Pauli::X, -1.0),
            Pauli::Y => (Pauli::Y, -1.0),
            Pauli::Z => (Pauli::Z, 1.0),
            Pauli::I => (Pauli::I, 1.0),
        },
        _ => return None,
    })
}

/// Level 3 pass: push single-qubit Paulis across `CX` / `CZ` when doing so
/// cancels a matching Pauli on the other side:
/// - `X(c) CX(c, t) X(c)` -> `CX(c, t) X(t)`
/// - `Z(t) CX(c, t) Z(t)` -> `CX(c, t) Z(c)`
/// - `X(a) CZ(a, b) X(a)` -> `CZ(a, b) Z(b)`
fn push_paulis_through_cliffords(seg: &mut Segment) -> bool {
    let n_ops = seg.nodes.len();
    if n_ops < 3 {
        return false;
    }
    let mut nodes: Vec<Option<Node>> = seg.nodes.drain(..).map(Some).collect();
    let mut extras: Vec<(usize, Node)> = Vec::new();
    let mut changed = false;

    for i in 0..n_ops {
        let Some(Node { op, binding: None }) = nodes[i].clone() else {
            continue;
        };
        match op {
            Operation::Controlled {
                gate: Gate::X,
                control: c,
                target: t,
            } => {
                // X(c) CX(c, t) X(c) -> CX(c, t) X(t)
                changed |=
                    try_push_pauli_pair(&mut nodes, i, (Gate::X, c), (Gate::X, t), &mut extras);
                // Z(t) CX(c, t) Z(t) -> CX(c, t) Z(c)
                changed |=
                    try_push_pauli_pair(&mut nodes, i, (Gate::Z, t), (Gate::Z, c), &mut extras);
            }
            Operation::Controlled {
                gate: Gate::Z,
                control: a,
                target: b,
            } => {
                // X(a) CZ(a, b) X(a) -> CZ(a, b) Z(b)
                changed |=
                    try_push_pauli_pair(&mut nodes, i, (Gate::X, a), (Gate::Z, b), &mut extras);
                // X(b) CZ(a, b) X(b) -> CZ(a, b) Z(a)
                changed |=
                    try_push_pauli_pair(&mut nodes, i, (Gate::X, b), (Gate::Z, a), &mut extras);
            }
            _ => {}
        }
    }

    if !changed {
        seg.nodes = nodes.into_iter().flatten().collect();
        return false;
    }

    let mut by_after: HashMap<usize, Vec<Node>> = HashMap::new();
    for (idx, n) in extras {
        by_after.entry(idx).or_default().push(n);
    }
    let mut out = Vec::with_capacity(n_ops);
    for (i, maybe) in nodes.into_iter().enumerate() {
        if let Some(n) = maybe {
            out.push(n);
        }
        if let Some(more) = by_after.remove(&i) {
            out.extend(more);
        }
    }
    seg.nodes = out;
    true
}

fn try_push_pauli_pair(
    nodes: &mut [Option<Node>],
    i: usize,
    flank: (Gate, usize),
    emit: (Gate, usize),
    extras: &mut Vec<(usize, Node)>,
) -> bool {
    let (expected, q) = flank;
    let (emit_gate, emit_target) = emit;
    if let (Some(prev), Some(next)) = (prev_on(nodes, i, q), next_on(nodes, i, q))
        && is_fixed_gate(nodes, prev, expected, q)
        && is_fixed_gate(nodes, next, expected, q)
    {
        nodes[prev] = None;
        nodes[next] = None;
        extras.push((
            i,
            Node {
                op: Operation::Gate {
                    gate: emit_gate,
                    target: emit_target,
                },
                binding: None,
            },
        ));
        true
    } else {
        false
    }
}
