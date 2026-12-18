use super::super::arg::Arg;
use super::super::circuit::{ModeCircuit, ModeOp};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Build a semantics-preserving topological execution order over `circuit.ops()`
/// that pulls operations and measurements as early as mode and classical
/// feed-forward dependencies allow in order to minimize peak simultaneous active
/// window width `W`.
///
/// Guarantees:
/// - Every pair of operations sharing a mode stays in its exact original order.
/// - Every operation with an `Arg::Result` dependency runs strictly after the
///   measurement producing that result slot.
/// - Never increases peak window width compared to the original circuit order.
pub(super) fn schedule_for_liveness(circuit: &ModeCircuit) -> Vec<usize> {
    let m = circuit.n_modes();
    let ops = circuit.ops();
    let n = ops.len();
    if n <= 1 {
        return (0..n).collect();
    }

    let op_modes: Vec<Vec<usize>> = ops.iter().map(ModeOp::modes).collect();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0usize; n];
    let mut last_op_on_mode: Vec<Option<usize>> = vec![None; m];
    let mut producer_of_result: Vec<Option<usize>> = vec![None; circuit.n_results()];

    let add_edge = |from: usize, to: usize, succ: &mut [Vec<usize>], in_deg: &mut [usize]| {
        if !succ[from].contains(&to) {
            succ[from].push(to);
            in_deg[to] += 1;
        }
    };

    for (idx, op) in ops.iter().enumerate() {
        for &mode in &op_modes[idx] {
            if let Some(prev) = last_op_on_mode[mode] {
                add_edge(prev, idx, &mut succ, &mut in_deg);
            }
            last_op_on_mode[mode] = Some(idx);
        }
        for arg in op.args() {
            if let Arg::Result { result, .. } = arg
                && let Some(prod) = producer_of_result.get(result.index()).copied().flatten()
            {
                add_edge(prod, idx, &mut succ, &mut in_deg);
            }
        }
        if let ModeOp::Measure {
            measurement,
            result,
            ..
        } = op
        {
            for slot in *result..(*result + measurement.n_results()) {
                if slot < producer_of_result.len() {
                    producer_of_result[slot] = Some(idx);
                }
            }
        }
    }

    let op_frees_any: Vec<bool> = ops
        .iter()
        .enumerate()
        .map(|(idx, op)| {
            matches!(op, ModeOp::Measure { .. })
                || op_modes[idx]
                    .iter()
                    .any(|&mode| last_op_on_mode[mode] == Some(idx))
        })
        .collect();

    // Priority tier (smaller executes earlier):
    //   0: all touched modes already active AND frees at least one mode (strict shrink)
    //   1: all touched modes already active (zero growth)
    //   2: activates at least one new mode (tie-broken by original op index)
    // Because every mode has a strict total order in the DAG, at most one ready
    // operation can touch any given mode, so an operation's tier cannot change
    // while it waits in the ready heap.
    let tier_of = |u: usize, active: &[bool]| -> u8 {
        if op_modes[u].iter().any(|&mode| !active[mode]) {
            2
        } else if op_frees_any[u] {
            0
        } else {
            1
        }
    };

    let mut active = vec![false; m];
    let mut heap: BinaryHeap<Reverse<(u8, usize)>> = BinaryHeap::with_capacity(n);
    for (u, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            heap.push(Reverse((tier_of(u, &active), u)));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, u))) = heap.pop() {
        order.push(u);
        for &mode in &op_modes[u] {
            active[mode] = true;
        }
        if let ModeOp::Measure { mode, .. } = ops[u] {
            active[mode] = false;
        } else {
            for &mode in &op_modes[u] {
                if last_op_on_mode[mode] == Some(u) {
                    active[mode] = false;
                }
            }
        }
        for &v in &succ[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                heap.push(Reverse((tier_of(v, &active), v)));
            }
        }
    }

    debug_assert_eq!(order.len(), n);

    let orig_order: Vec<usize> = (0..n).collect();
    if window_width_for_order(m, ops, &order) <= window_width_for_order(m, ops, &orig_order) {
        order
    } else {
        orig_order
    }
}

pub(super) fn window_width_for_order(n_modes: usize, ops: &[ModeOp], order: &[usize]) -> usize {
    let last_use = compute_last_use_scheduled(n_modes, ops, order);
    let mut active = vec![false; n_modes];
    let mut cur = 0usize;
    let mut max_w = 0usize;

    for (step, &orig_idx) in order.iter().enumerate() {
        let op = &ops[orig_idx];
        for mode in op.modes() {
            if !active[mode] {
                active[mode] = true;
                cur += 1;
                max_w = max_w.max(cur);
            }
        }
        if let ModeOp::Measure { mode, .. } = *op {
            if active[mode] {
                active[mode] = false;
                cur -= 1;
            }
        } else {
            for mode in op.modes() {
                if last_use[mode] == Some(step) && active[mode] {
                    active[mode] = false;
                    cur -= 1;
                }
            }
        }
    }
    max_w
}

pub(super) fn compute_last_use_scheduled(
    n_modes: usize,
    ops: &[ModeOp],
    order: &[usize],
) -> Vec<Option<usize>> {
    let mut last = vec![None; n_modes];
    for (step, &orig_idx) in order.iter().enumerate() {
        for mode in ops[orig_idx].modes() {
            last[mode] = Some(step);
        }
    }
    last
}

#[inline]
pub(super) fn slot_of(active: &[usize], global_mode: usize) -> usize {
    active
        .iter()
        .position(|&m| m == global_mode)
        .expect("mode must be active")
}
