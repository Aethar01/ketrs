//! Per-qubit doubly-linked DAG and Kahn's topological reassembly.

use super::Node;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Per-qubit doubly-linked DAG over a segment's nodes, supporting contracted
/// topological reassembly after replacing convex sub-blocks.
pub(super) struct CircuitDag {
    prev: Vec<Vec<(usize, Option<usize>)>>,
    next: Vec<Vec<(usize, Option<usize>)>>,
}

impl CircuitDag {
    pub(super) fn build(nodes: &[Node], n_qubits: usize) -> Self {
        let n_ops = nodes.len();
        let mut prev = Vec::with_capacity(n_ops);
        let mut next: Vec<Vec<(usize, Option<usize>)>> = Vec::with_capacity(n_ops);
        let mut last_on: Vec<Option<usize>> = vec![None; n_qubits];

        for (i, node) in nodes.iter().enumerate() {
            let qs = node.op.qubits_iter();
            let mut p = Vec::with_capacity(qs.len());
            let mut nx = Vec::with_capacity(qs.len());
            for q in qs {
                p.push((q, last_on[q]));
                nx.push((q, None));
                if let Some(prev_idx) = last_on[q] {
                    for (pq, link) in &mut next[prev_idx] {
                        if *pq == q {
                            *link = Some(i);
                            break;
                        }
                    }
                }
                last_on[q] = Some(i);
            }
            prev.push(p);
            next.push(nx);
        }

        Self { prev, next }
    }

    pub(super) fn prev_of(&self, idx: usize, q: usize) -> Option<usize> {
        self.prev[idx]
            .iter()
            .find(|&&(qq, _)| qq == q)
            .and_then(|&(_, p)| p)
    }

    pub(super) fn next_of(&self, idx: usize, q: usize) -> Option<usize> {
        self.next[idx]
            .iter()
            .find(|&&(qq, _)| qq == q)
            .and_then(|&(_, n)| n)
    }

    /// Assign singleton groups to untouched nodes, contract the DAG onto
    /// groups, and emit nodes in Kahn's topological order (tie-broken by
    /// earliest original node index).
    pub(super) fn reassemble(
        &self,
        orig_nodes: &[Node],
        mut group_of: Vec<Option<usize>>,
        mut groups: Vec<Vec<Node>>,
        mut group_min_idx: Vec<usize>,
    ) -> Vec<Node> {
        for (idx, g) in group_of.iter_mut().enumerate() {
            if g.is_none() {
                let gid = groups.len();
                *g = Some(gid);
                group_min_idx.push(idx);
                groups.push(vec![orig_nodes[idx].clone()]);
            }
        }

        let n_groups = groups.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
        let mut indeg = vec![0usize; n_groups];

        for (u_idx, links) in self.next.iter().enumerate() {
            let gu = group_of[u_idx].unwrap();
            for &(_, maybe_v) in links {
                if let Some(v_idx) = maybe_v {
                    let gv = group_of[v_idx].unwrap();
                    if gu != gv && !adj[gu].contains(&gv) {
                        adj[gu].push(gv);
                        indeg[gv] += 1;
                    }
                }
            }
        }

        let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
        for g in 0..n_groups {
            if indeg[g] == 0 {
                heap.push(Reverse((group_min_idx[g], g)));
            }
        }

        let mut out = Vec::with_capacity(orig_nodes.len());
        let mut visited = 0;
        while let Some(Reverse((_, g))) = heap.pop() {
            visited += 1;
            out.extend(std::mem::take(&mut groups[g]));
            for &v in &adj[g] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    heap.push(Reverse((group_min_idx[v], v)));
                }
            }
        }
        debug_assert_eq!(visited, n_groups, "contracted DAG must remain acyclic");
        out
    }
}
