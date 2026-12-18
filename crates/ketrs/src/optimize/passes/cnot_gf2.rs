//! Pure-CNOT subcircuit optimization and GF(2) linear reversible synthesis.

use super::dag::CircuitDag;
use super::{Node, Segment};
use crate::circuit::Operation;
use crate::gate::Gate;
use std::collections::HashMap;

/// Level 3 pass: optimize contiguous pure-CNOT subcircuits using GF(2) linear
/// algebra! Captures 3-qubit bridges (`CX(a,b) CX(b,c) CX(a,b) -> CX(b,c) CX(a,c)`),
/// parity cancellations, and multi-qubit CNOT network reductions that 2-qubit
/// peephole optimization cannot see.
pub(super) fn optimize_cnot_subcircuits(seg: &mut Segment) -> bool {
    let n_ops = seg.nodes.len();
    if n_ops < 3 {
        return false;
    }

    let mut visited = vec![false; n_ops];
    let mut group_of: Vec<Option<usize>> = vec![None; n_ops];
    let mut groups: Vec<Vec<Node>> = Vec::new();
    let mut group_min_idx: Vec<usize> = Vec::new();
    let mut any_changed = false;

    for seed in 0..n_ops {
        if visited[seed] || !is_cx(&seg.nodes[seed]) {
            continue;
        }
        let (members, mut active_qubits) =
            grow_cnot_block(&seg.nodes, &visited, seg.n_qubits, seed);

        if members.len() < 3 {
            visited[seed] = true;
            continue;
        }

        active_qubits.sort_unstable();
        let mat = build_gf2_matrix(&seg.nodes, &members, &active_qubits);

        if let Some(synth) = synthesize_gf2_cnot(&mat, &active_qubits, members.len()) {
            let gid = groups.len();
            group_min_idx.push(members[0]);
            for &m in &members {
                visited[m] = true;
                group_of[m] = Some(gid);
            }
            groups.push(
                synth
                    .into_iter()
                    .map(|(c, t)| Node {
                        op: Operation::Controlled {
                            gate: Gate::X,
                            control: c,
                            target: t,
                        },
                        binding: None,
                    })
                    .collect(),
            );
            any_changed = true;
        } else {
            for &m in &members {
                visited[m] = true;
            }
        }
    }

    if !any_changed {
        return false;
    }

    let dag = CircuitDag::build(&seg.nodes, seg.n_qubits);
    seg.nodes = dag.reassemble(&seg.nodes, group_of, groups, group_min_idx);
    true
}

fn is_cx(n: &Node) -> bool {
    matches!(
        n,
        Node {
            op: Operation::Controlled { gate: Gate::X, .. },
            binding: None,
        }
    )
}

/// Grow a convex pure-CX block forward from `seed` over at most 16 qubits.
///
/// Tracks per-qubit `blocked_qubit[q]` (whether a non-CX or already-visited op
/// has touched `q` since the block started); any CX whose qubits are both
/// unblocked and connected to the active qubit set joins the block, and any op
/// touching a blocked qubit propagates the block to all its qubits to preserve
/// convexity.
fn grow_cnot_block(
    nodes: &[Node],
    visited: &[bool],
    n_qubits: usize,
    seed: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut members = Vec::new();
    let mut active_qubits: Vec<usize> = Vec::new();
    let mut blocked_qubit = vec![false; n_qubits];

    for (j, node) in nodes.iter().enumerate().skip(seed) {
        let qs = node.op.qubits_iter();
        if visited[j] || qs.clone().any(|q| blocked_qubit[q]) {
            for q in qs {
                blocked_qubit[q] = true;
            }
            continue;
        }
        if is_cx(node) {
            let new_qs = qs.clone().filter(|q| !active_qubits.contains(q)).count();
            if active_qubits.len() + new_qs <= 16 {
                // Only join if connected to existing active qubits (or seed).
                if members.is_empty() || qs.clone().any(|q| active_qubits.contains(&q)) {
                    for q in qs {
                        if !active_qubits.contains(&q) {
                            active_qubits.push(q);
                        }
                    }
                    members.push(j);
                    continue;
                }
            } else {
                for q in qs {
                    blocked_qubit[q] = true;
                }
            }
        } else if qs.clone().any(|q| active_qubits.contains(&q)) {
            // Non-CX touching an active qubit blocks all its qubits.
            for q in qs {
                blocked_qubit[q] = true;
            }
        }
    }

    (members, active_qubits)
}

/// Build the GF(2) linear map `M` (`row[t] ^= row[c]` for each `CX(c, t)`).
fn build_gf2_matrix(nodes: &[Node], members: &[usize], active_qubits: &[usize]) -> Vec<u64> {
    let k = active_qubits.len();
    let q_to_local: HashMap<usize, usize> = active_qubits
        .iter()
        .enumerate()
        .map(|(idx, &q)| (q, idx))
        .collect();
    let mut mat: Vec<u64> = (0..k).map(|i| 1u64 << i).collect();
    for &m in members {
        if let Operation::Controlled {
            control, target, ..
        } = nodes[m].op
        {
            let lc = q_to_local[&control];
            let lt = q_to_local[&target];
            mat[lt] ^= mat[lc];
        }
    }
    mat
}

/// Synthesize a GF(2) invertible matrix `mat` into a sequence of `(control, target)`
/// CNOTs, returning `Some(seq)` only if `seq.len() < max_cnots`.
fn synthesize_gf2_cnot(
    mat: &[u64],
    qubits: &[usize],
    max_cnots: usize,
) -> Option<Vec<(usize, usize)>> {
    // Identity check -> 0 CNOTs!
    if is_gf2_identity(mat) {
        return Some(Vec::new());
    }

    // Try reducing M to I (and also M^{-1} to I) with greedy row operations.
    let mut best: Option<Vec<(usize, usize)>> = None;
    let mut best_len = max_cnots;

    if let Some(ops) = reduce_gf2_greedy(mat, best_len) {
        // Reversing row ops that reduce M to I yields M!
        let seq: Vec<(usize, usize)> = ops
            .into_iter()
            .rev()
            .map(|(c, t)| (qubits[c], qubits[t]))
            .collect();
        best_len = seq.len();
        best = Some(seq);
    }

    // Also try reducing M^{-1} to I: those row ops in FORWARD order yield M!
    if let Some(inv) = invert_gf2(mat)
        && let Some(ops) = reduce_gf2_greedy(&inv, best_len)
    {
        let seq: Vec<(usize, usize)> = ops
            .into_iter()
            .map(|(c, t)| (qubits[c], qubits[t]))
            .collect();
        if seq.len() < best_len {
            best = Some(seq);
        }
    }

    // Verify exactness on small sanity check (fast: O(k + len)).
    #[cfg(debug_assertions)]
    if let Some(ref seq) = best {
        let mut check: Vec<u64> = (0..mat.len()).map(|i| 1u64 << i).collect();
        for &(c, t) in seq {
            let lc = qubits.iter().position(|&q| q == c).unwrap();
            let lt = qubits.iter().position(|&q| q == t).unwrap();
            check[lt] ^= check[lc];
        }
        debug_assert_eq!(check, mat, "GF(2) CNOT synthesis mismatch");
    }

    best
}

#[inline]
fn is_gf2_identity(m: &[u64]) -> bool {
    m.iter().enumerate().all(|(i, &r)| r == (1u64 << i))
}

fn gaussian_eliminate_gf2(m: &mut [u64], ops: &mut Vec<(usize, usize)>, limit: usize) -> bool {
    let k = m.len();
    for col in 0..k {
        if ops.len() >= limit {
            return false;
        }
        let bit = 1u64 << col;
        if m[col] & bit == 0 {
            // Find row > col (or any row != col if needed) with `bit` set and XOR into `col`.
            let Some(src) = (col + 1..k)
                .find(|&r| m[r] & bit != 0)
                .or_else(|| (0..col).find(|&r| m[r] & bit != 0))
            else {
                return false;
            };
            m[col] ^= m[src];
            ops.push((src, col));
        }
        for r in 0..k {
            if r != col && m[r] & bit != 0 {
                if ops.len() >= limit {
                    return false;
                }
                m[r] ^= m[col];
                ops.push((col, r));
            }
        }
    }
    is_gf2_identity(m) && ops.len() < limit
}

/// Reduce `mat` (`k <= 64`) to `I` using row operations `row[t] ^= row[c]`,
/// returning the sequence of `(c, t)` pairs if strictly fewer than `limit`.
pub(in crate::optimize) fn reduce_gf2_greedy(
    mat: &[u64],
    limit: usize,
) -> Option<Vec<(usize, usize)>> {
    let k = mat.len();
    let mut m = mat.to_vec();
    let mut ops = Vec::new();
    if is_gf2_identity(&m) {
        return (ops.len() < limit).then_some(ops);
    }

    if k <= 16 {
        // Phase 1: greedy weight-reducing row ops (often solves small/sparse circuits
        // like 3-qubit bridges and near-identity networks optimally in 1–2 steps!).
        while !is_gf2_identity(&m) && ops.len() < limit {
            let mut best_op: Option<(usize, usize)> = None;
            let mut best_gain: i32 = 0;

            for t in 0..k {
                let old_dist = (m[t] ^ (1u64 << t)).count_ones() as i32;
                if old_dist == 0 {
                    continue;
                }
                for c in 0..k {
                    if c == t {
                        continue;
                    }
                    let new_row = m[t] ^ m[c];
                    let new_dist = (new_row ^ (1u64 << t)).count_ones() as i32;
                    let gain = old_dist - new_dist;
                    if gain > best_gain {
                        best_gain = gain;
                        best_op = Some((c, t));
                    }
                }
            }

            if let Some((c, t)) = best_op {
                m[t] ^= m[c];
                ops.push((c, t));
            } else {
                break;
            }
        }

        if is_gf2_identity(&m) {
            return (ops.len() < limit).then_some(ops);
        }
    }

    // Phase 2: fallback to Gaussian elimination (with diagonal pivot fixing) to finish.
    gaussian_eliminate_gf2(&mut m, &mut ops, limit).then_some(ops)
}

/// Reduce an invertible GF(2) matrix (`k <= 64`) to `I` via Gaussian elimination.
pub(in crate::optimize) fn reduce_gf2_gaussian(mat: &[u64]) -> Option<Vec<(usize, usize)>> {
    let mut m = mat.to_vec();
    let mut ops = Vec::new();
    if is_gf2_identity(&m) {
        return Some(ops);
    }
    gaussian_eliminate_gf2(&mut m, &mut ops, usize::MAX).then_some(ops)
}

fn invert_gf2(mat: &[u64]) -> Option<Vec<u64>> {
    let k = mat.len();
    let mut a = mat.to_vec();
    let mut inv: Vec<u64> = (0..k).map(|i| 1u64 << i).collect();
    for col in 0..k {
        let bit = 1u64 << col;
        let pivot = (col..k).find(|&r| a[r] & bit != 0)?;
        a.swap(col, pivot);
        inv.swap(col, pivot);
        for r in 0..k {
            if r != col && a[r] & bit != 0 {
                a[r] ^= a[col];
                inv[r] ^= inv[col];
            }
        }
    }
    Some(inv)
}
