//! DAG-based two-qubit peephole consolidation and exact KAK resynthesis.

use super::dag::CircuitDag;
use super::{Node, Segment};
use crate::circuit::Operation;
use crate::gate::{Gate, Matrix4};
use crate::optimize::Basis;
use crate::optimize::kak::{kron2, op_matrix4_on, synthesize_2q};
use crate::optimize::one_qubit::{I2, wrap_pi};
use num_complex::Complex64 as C64;
use std::collections::HashSet;

/// Pass: DAG-based two-qubit peephole consolidation & exact KAK synthesis.
///
/// Collects maximal convex blocks on pairs of qubits `{a, b}` (skipping over
/// gates on disjoint qubits via the DAG), computes each block's exact 4×4
/// unitary, synthesizes the optimal circuit via KAK, and replaces the block
/// whenever the synthesized form strictly improves `(n_2q, total_ops)`.
pub(in crate::optimize) fn two_qubit_peephole_kak(
    seg: &mut Segment,
    basis: Basis,
    keep_real: bool,
    tol: f64,
) -> bool {
    let n_ops = seg.nodes.len();
    if n_ops == 0 {
        return false;
    }

    let dag = CircuitDag::build(&seg.nodes, seg.n_qubits);

    // Map each original node to its super-node group id (initially none).
    let mut group_of: Vec<Option<usize>> = vec![None; n_ops];
    let mut groups: Vec<Vec<Node>> = Vec::new();
    let mut group_min_idx: Vec<usize> = Vec::new();
    let mut any_changed = false;

    for seed in 0..n_ops {
        if group_of[seed].is_some() {
            continue;
        }
        let Some((a, b)) = eligible_seed_pair(&seg.nodes[seed]) else {
            continue;
        };

        let members = grow_2q_block(&seg.nodes, &dag, &group_of, seed, [a, b]);
        let stats = BlockStats::compute(&seg.nodes, &members, basis);
        if !stats.is_worth_synthesizing() {
            continue;
        }

        let pair = [a, b];
        let u = block_unitary4(&seg.nodes, &members, pair);
        let Some((synth_ops, synth_phase)) = synthesize_2q(&u, pair, basis, keep_real, tol) else {
            continue;
        };

        let synth_2q = synth_ops
            .iter()
            .filter(|op| op.qubits_iter().len() == 2)
            .count();
        let synth_total = synth_ops.len();
        if stats.is_improved_by(synth_2q, synth_total) {
            let gid = groups.len();
            group_min_idx.push(members[0]);
            for &idx in &members {
                group_of[idx] = Some(gid);
            }
            groups.push(
                synth_ops
                    .into_iter()
                    .map(|op| Node { op, binding: None })
                    .collect(),
            );
            seg.global_phase += synth_phase;
            any_changed = true;
        }
    }

    if !any_changed {
        return false;
    }

    seg.nodes = dag.reassemble(&seg.nodes, group_of, groups, group_min_idx);
    seg.global_phase = wrap_pi(seg.global_phase);
    true
}

fn eligible_seed_pair(node: &Node) -> Option<(usize, usize)> {
    if node.binding.is_some() || node.op.is_multi_controlled() {
        return None;
    }
    let mut qs = node.op.qubits_iter();
    if qs.len() != 2 {
        return None;
    }
    let a = qs.next()?;
    let b = qs.next()?;
    Some(if a < b { (a, b) } else { (b, a) })
}

fn is_eligible_1q(node: &Node, q: usize) -> bool {
    if node.binding.is_some() || node.op.is_multi_controlled() {
        return false;
    }
    let mut qs = node.op.qubits_iter();
    qs.len() == 1 && qs.next() == Some(q)
}

fn is_eligible_2q_on(node: &Node, a: usize, b: usize) -> bool {
    if node.binding.is_some() || node.op.is_multi_controlled() {
        return false;
    }
    let mut qs = node.op.qubits_iter();
    if qs.len() != 2 {
        return false;
    }
    let (Some(q0), Some(q1)) = (qs.next(), qs.next()) else {
        return false;
    };
    (q0 == a && q1 == b) || (q0 == b && q1 == a)
}

/// Grow a maximal convex block on `{a, b}` around `seed` in `dag`, returning
/// its member indices sorted in original circuit order.
fn grow_2q_block(
    nodes: &[Node],
    dag: &CircuitDag,
    group_of: &[Option<usize>],
    seed: usize,
    pair: [usize; 2],
) -> Vec<usize> {
    let [a, b] = pair;
    let mut members = vec![seed];
    let mut in_block = HashSet::new();
    in_block.insert(seed);

    let (mut first_a, mut last_a) = (seed, seed);
    let (mut first_b, mut last_b) = (seed, seed);

    // Grow forward.
    loop {
        while let Some(nx) = dag.next_of(last_a, a)
            && group_of[nx].is_none()
            && !in_block.contains(&nx)
            && is_eligible_1q(&nodes[nx], a)
        {
            in_block.insert(nx);
            members.push(nx);
            last_a = nx;
        }
        while let Some(nx) = dag.next_of(last_b, b)
            && group_of[nx].is_none()
            && !in_block.contains(&nx)
            && is_eligible_1q(&nodes[nx], b)
        {
            in_block.insert(nx);
            members.push(nx);
            last_b = nx;
        }
        if let (Some(na), Some(nb)) = (dag.next_of(last_a, a), dag.next_of(last_b, b))
            && na == nb
            && group_of[na].is_none()
            && !in_block.contains(&na)
            && is_eligible_2q_on(&nodes[na], a, b)
        {
            in_block.insert(na);
            members.push(na);
            last_a = na;
            last_b = na;
        } else {
            break;
        }
    }

    // Grow backward.
    loop {
        while let Some(pr) = dag.prev_of(first_a, a)
            && group_of[pr].is_none()
            && !in_block.contains(&pr)
            && is_eligible_1q(&nodes[pr], a)
        {
            in_block.insert(pr);
            members.push(pr);
            first_a = pr;
        }
        while let Some(pr) = dag.prev_of(first_b, b)
            && group_of[pr].is_none()
            && !in_block.contains(&pr)
            && is_eligible_1q(&nodes[pr], b)
        {
            in_block.insert(pr);
            members.push(pr);
            first_b = pr;
        }
        if let (Some(pa), Some(pb)) = (dag.prev_of(first_a, a), dag.prev_of(first_b, b))
            && pa == pb
            && group_of[pa].is_none()
            && !in_block.contains(&pa)
            && is_eligible_2q_on(&nodes[pa], a, b)
        {
            in_block.insert(pa);
            members.push(pa);
            first_a = pa;
            first_b = pa;
        } else {
            break;
        }
    }

    members.sort_unstable();
    members
}

/// Multiply the exact 4×4 unitary of all nodes in `members` on `pair`.
fn block_unitary4(nodes: &[Node], members: &[usize], pair: [usize; 2]) -> Matrix4 {
    let mut u = kron2(&I2, &I2);
    for &idx in members {
        let m = op_matrix4_on(&nodes[idx].op, pair);
        let mut next_u = [[C64::new(0.0, 0.0); 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                for k in 0..4 {
                    next_u[r][c] += m[r][k] * u[k][c];
                }
            }
        }
        u = next_u;
    }
    u
}

struct BlockStats {
    orig_has_unitary2: bool,
    needs_cx_rebasis: bool,
    orig_2q: usize,
    orig_total: usize,
}

impl BlockStats {
    fn compute(nodes: &[Node], members: &[usize], basis: Basis) -> Self {
        let orig_has_unitary2 = members
            .iter()
            .any(|&idx| matches!(nodes[idx].op, Operation::Unitary2 { .. }));
        let orig_2q = members
            .iter()
            .filter(|&&idx| nodes[idx].op.qubits_iter().len() == 2)
            .count();
        let orig_total = members.len();
        let needs_cx_rebasis = basis == Basis::Cx
            && members.iter().any(|&idx| {
                let op = &nodes[idx].op;
                op.qubits_iter().len() == 2
                    && !matches!(op, Operation::Controlled { gate: Gate::X, .. })
            });
        Self {
            orig_has_unitary2,
            needs_cx_rebasis,
            orig_2q,
            orig_total,
        }
    }

    /// A single in-basis 2q gate surrounded by 1q gates cannot decrease its
    /// 2q gate count via local KAK (local 1q gates preserve Weyl coordinates).
    fn is_worth_synthesizing(&self) -> bool {
        self.orig_2q > 1 || self.orig_has_unitary2 || self.needs_cx_rebasis
    }

    fn is_improved_by(&self, synth_2q: usize, synth_total: usize) -> bool {
        self.orig_has_unitary2
            || (self.needs_cx_rebasis && synth_2q <= 3)
            || (synth_2q < self.orig_2q)
            || (synth_2q == self.orig_2q && synth_total < self.orig_total)
    }
}
