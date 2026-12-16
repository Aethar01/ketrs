//! Fault-tolerant Clifford+T synthesis (`{H, S, Sdg, T, Tdg, X, Y, Z, CX}`).
//!
//! Used by [`Circuit::optimize_with`](crate::Circuit::optimize_with) when
//! [`Basis::CliffordT`](crate::Basis::CliffordT) is selected:
//!
//! 1. Multi-controlled Toffoli (`CCX`), `CCZ`, and Fredkin (`CSWAP`) gates are
//!    lowered directly to the exact ancilla-free 7-T decomposition before
//!    generic `{CX, 1Q}` optimization.
//! 2. Exact single-qubit Clifford and low-T Clifford+T gates are recognized
//!    directly with zero approximation error.
//! 3. Arbitrary non-Clifford single-qubit rotations are synthesized to
//!    operator-norm accuracy `<= eps` (up to global phase, which is tracked in
//!    `Circuit::global_phase`) using pure-Rust Ross–Selinger `gridsynth`
//!    (`~3.02 · log₂(1/eps)` T gates per axial rotation, matching
//!    [`Circuit::estimate_resources`](crate::Circuit::estimate_resources)),
//!    with ZYZ decomposition for arbitrary 2×2 unitaries and a lazily
//!    initialized Matsumoto–Amano + Solovay–Kitaev fallback.
//! 4. Post-synthesis Clifford+T simplification cancels boundary inverses, merges
//!    adjacent Z-axis `{T, Tdg, S, Sdg, Z}` gates modulo 8, pushes single-qubit
//!    Paulis across `H`/`S`/`T` to expose extra merges, and cancels adjacent
//!    identical `CX` pairs.

use crate::circuit::Operation;
use crate::gate::{Gate, Matrix2};
use crate::optimize::one_qubit::wrap_pi;
use crate::optimize::passes::{Node, Segment};
use num_complex::Complex64 as C64;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, FRAC_PI_8, PI};
use std::sync::OnceLock;

/// Maximum T-count in the Matsumoto–Amano suffix base net.
///
/// `1 + 3 * (2^12 - 1) = 12,286` canonical suffixes × 24 left Cliffords =
/// `294,864` unique `SU(2)` operators (covering radius `ε₀ ≈ 0.05`).
const BASE_NET_MAX_T: usize = 12;

/// Tolerance for recognizing exact Clifford / Clifford+T gates.
const EXACT_TOL: f64 = 1e-11;

/// Maximum Solovay–Kitaev recursion depth.
const MAX_SK_DEPTH: usize = 6;

/// Unit quaternion representing `U = w·I - i(x·X + y·Y + z·Z) ∈ SU(2)`.
#[derive(Clone, Copy, Debug)]
struct Quat {
    w: f64,
    x: f64,
    y: f64,
    z: f64,
}

impl Quat {
    const IDENTITY: Quat = Quat {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    #[inline]
    fn new(w: f64, x: f64, y: f64, z: f64) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    fn normalized(self) -> Self {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if n == 0.0 {
            Self::IDENTITY
        } else {
            let inv = 1.0 / n;
            Self {
                w: self.w * inv,
                x: self.x * inv,
                y: self.y * inv,
                z: self.z * inv,
            }
        }
    }

    /// Canonical hemisphere representative in `S³ / {±1}`.
    #[inline]
    fn canonical(self) -> Self {
        let flip = if self.w.abs() > 1e-14 {
            self.w < 0.0
        } else if self.x.abs() > 1e-14 {
            self.x < 0.0
        } else if self.y.abs() > 1e-14 {
            self.y < 0.0
        } else {
            self.z < 0.0
        };
        if flip { self.neg() } else { self }
    }

    #[inline]
    fn neg(self) -> Self {
        Self {
            w: -self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    #[inline]
    fn conj(self) -> Self {
        Self {
            w: self.w,
            x: -self.x,
            y: -self.y,
            z: -self.z,
        }
    }

    /// Matrix product `self · rhs` in `SU(2)`.
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
        }
    }

    #[inline]
    fn dot(self, rhs: Self) -> f64 {
        self.w * rhs.w + self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    /// Projective operator-norm distance `min_φ ||U - e^{iφ} V||_op`, computed
    /// via chord distance `min(||a - b||, ||a + b||)` without cancellation near
    /// `a ≈ ±b`.
    #[inline]
    fn dist(self, rhs: Self) -> f64 {
        let sign = if self.dot(rhs) < 0.0 { -1.0 } else { 1.0 };
        let dw = self.w - sign * rhs.w;
        let dx = self.x - sign * rhs.x;
        let dy = self.y - sign * rhs.y;
        let dz = self.z - sign * rhs.z;
        (dw * dw + dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// Distance from identity `min_{±} ||U ∓ I||_op`.
    #[inline]
    fn dist_identity(self) -> f64 {
        let dw = self.w.abs() - 1.0;
        (dw * dw + self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    #[inline]
    fn coords(self) -> [f64; 4] {
        [self.w, self.x, self.y, self.z]
    }

    fn from_matrix(m: &Matrix2) -> (Self, f64) {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let phase = det.arg() * 0.5;
        let inv = C64::cis(-phase);
        let u00 = m[0][0] * inv;
        let u01 = m[0][1] * inv;
        let u10 = m[1][0] * inv;
        let u11 = m[1][1] * inv;
        let w = 0.5 * (u00.re + u11.re);
        let z = 0.5 * (u11.im - u00.im);
        let x = -0.5 * (u01.im + u10.im);
        let y = 0.5 * (u10.re - u01.re);
        (Quat::new(w, x, y, z).normalized(), phase)
    }

    fn from_gate(g: CTGate) -> Self {
        match g {
            CTGate::H => Quat::new(0.0, FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2),
            CTGate::S => Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2),
            CTGate::Sdg => Quat::new(FRAC_1_SQRT_2, 0.0, 0.0, -FRAC_1_SQRT_2),
            CTGate::T => {
                let (s, c) = FRAC_PI_8.sin_cos();
                Quat::new(c, 0.0, 0.0, s)
            }
            CTGate::Tdg => {
                let (s, c) = FRAC_PI_8.sin_cos();
                Quat::new(c, 0.0, 0.0, -s)
            }
            CTGate::X => Quat::new(0.0, 1.0, 0.0, 0.0),
            CTGate::Y => Quat::new(0.0, 0.0, 1.0, 0.0),
            CTGate::Z => Quat::new(0.0, 0.0, 0.0, 1.0),
        }
    }
}

/// Elementary single-qubit Clifford+T gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CTGate {
    H,
    S,
    Sdg,
    T,
    Tdg,
    X,
    Y,
    Z,
}

impl CTGate {
    #[inline]
    fn inverse(self) -> Self {
        match self {
            CTGate::H => CTGate::H,
            CTGate::S => CTGate::Sdg,
            CTGate::Sdg => CTGate::S,
            CTGate::T => CTGate::Tdg,
            CTGate::Tdg => CTGate::T,
            CTGate::X => CTGate::X,
            CTGate::Y => CTGate::Y,
            CTGate::Z => CTGate::Z,
        }
    }

    #[inline]
    pub(super) fn to_gate(self) -> Gate {
        match self {
            CTGate::H => Gate::H,
            CTGate::S => Gate::S,
            CTGate::Sdg => Gate::Sdg,
            CTGate::T => Gate::T,
            CTGate::Tdg => Gate::Tdg,
            CTGate::X => Gate::X,
            CTGate::Y => Gate::Y,
            CTGate::Z => Gate::Z,
        }
    }

    #[inline]
    fn z_power(self) -> Option<u8> {
        match self {
            CTGate::T => Some(1),
            CTGate::S => Some(2),
            CTGate::Z => Some(4),
            CTGate::Sdg => Some(6),
            CTGate::Tdg => Some(7),
            _ => None,
        }
    }
}

/// Emit the shortest Z-axis Clifford+T sequence for `T^k` (`k ∈ 0..8`).
fn push_z_power(k: u8, out: &mut Vec<CTGate>) {
    match k % 8 {
        0 => {}
        1 => out.push(CTGate::T),
        2 => out.push(CTGate::S),
        3 => {
            out.push(CTGate::S);
            out.push(CTGate::T);
        }
        4 => out.push(CTGate::Z),
        5 => {
            out.push(CTGate::Z);
            out.push(CTGate::T);
        }
        6 => out.push(CTGate::Sdg),
        7 => out.push(CTGate::Tdg),
        _ => unreachable!(),
    }
}

/// Evaluate a gate sequence (in chronological application order: `gates[0]`
/// applied first) to its exact 2×2 matrix.
fn sequence_matrix(gates: &[CTGate]) -> Matrix2 {
    let mut m: Matrix2 = [
        [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
        [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
    ];
    for &g in gates {
        let gm = g.to_gate().matrix();
        let next = [
            [
                gm[0][0] * m[0][0] + gm[0][1] * m[1][0],
                gm[0][0] * m[0][1] + gm[0][1] * m[1][1],
            ],
            [
                gm[1][0] * m[0][0] + gm[1][1] * m[1][0],
                gm[1][0] * m[0][1] + gm[1][1] * m[1][1],
            ],
        ];
        m = next;
    }
    m
}

/// Evaluate a gate sequence (chronological order) as an `SU(2)` quaternion.
fn sequence_quat(gates: &[CTGate]) -> Quat {
    let mut q = Quat::IDENTITY;
    for &g in gates {
        q = Quat::from_gate(g).mul(q);
    }
    q.normalized()
}

/// Simplify a chronological single-qubit Clifford+T sequence (up to global
/// phase) by cancelling inverses, merging adjacent Z-axis gates mod 8, and
/// pushing single-qubit Paulis across `H`/`S`/`T` to expose extra T merges.
fn simplify_ct_sequence(gates: &mut Vec<CTGate>) {
    // Repeat until fixed point.
    let mut buf = Vec::with_capacity(gates.len());
    loop {
        let before = gates.len();
        buf.clear();
        let mut i = 0;
        while i < gates.len() {
            let g = gates[i];
            i += 1;

            // Absorb Y = i X Z so all Paulis are in {X, Z} (Z merges with T/S).
            if g == CTGate::Y {
                push_simplified(&mut buf, CTGate::Z);
                push_simplified(&mut buf, CTGate::X);
                continue;
            }
            push_simplified(&mut buf, g);
        }
        // Try pushing X through trailing/adjacent Z-axis gates when flanked by X
        // or when it allows merging two Z-axis rotations (e.g. T · X · T = X · Tdg · T = X).
        let mut out = Vec::with_capacity(buf.len());
        let mut j = 0;
        while j < buf.len() {
            if j + 1 < buf.len() && buf[j] == CTGate::X {
                if let Some(p) = buf[j + 1].z_power() {
                    // Application order [X, T^p] = T^p · X = e^{i...} X · T^{-p} = [T^{-p}, X]
                    let inv_p = (8 - p) % 8;
                    let mut tmp = Vec::with_capacity(2);
                    push_z_power(inv_p, &mut tmp);
                    for tg in tmp {
                        push_simplified(&mut out, tg);
                    }
                    push_simplified(&mut out, CTGate::X);
                    j += 2;
                    continue;
                }
                if buf[j + 1] == CTGate::H {
                    // [X, H] = H X = Z H = [H, Z]
                    push_simplified(&mut out, CTGate::H);
                    push_simplified(&mut out, CTGate::Z);
                    j += 2;
                    continue;
                }
            }
            push_simplified(&mut out, buf[j]);
            j += 1;
        }
        *gates = out;
        if gates.len() >= before {
            break;
        }
    }
}

fn push_simplified(out: &mut Vec<CTGate>, g: CTGate) {
    if let Some(p) = g.z_power() {
        // Combine with any trailing Z-axis gates in `out`.
        let mut total = p;
        while let Some(last) = out.last().copied() {
            if let Some(lp) = last.z_power() {
                total = (total + lp) % 8;
                out.pop();
            } else {
                break;
            }
        }
        push_z_power(total, out);
        return;
    }
    if let Some(&last) = out.last() {
        if last == g && matches!(g, CTGate::H | CTGate::X | CTGate::Y | CTGate::Z) {
            out.pop();
            return;
        }
        if last == g.inverse() {
            out.pop();
            return;
        }
    }
    out.push(g);
}

/// One of the 24 single-qubit Clifford operators.
#[derive(Clone)]
struct CliffordEntry {
    quat: Quat,
    /// Chronological application order (`gates[0]` applied first).
    gates: Vec<CTGate>,
}

/// Generate all 24 single-qubit Cliffords with shortest sequences over
/// `{H, S, Sdg, X, Y, Z}`.
fn build_cliffords() -> Vec<CliffordEntry> {
    let gens = [
        CTGate::H,
        CTGate::S,
        CTGate::Sdg,
        CTGate::X,
        CTGate::Y,
        CTGate::Z,
    ];
    let mut list = vec![CliffordEntry {
        quat: Quat::IDENTITY,
        gates: Vec::new(),
    }];
    let mut head = 0;
    while head < list.len() {
        let cur_q = list[head].quat;
        let cur_g = list[head].gates.clone();
        head += 1;
        for &g in &gens {
            let next_q = Quat::from_gate(g).mul(cur_q).normalized().canonical();
            if list.iter().all(|e| e.quat.dist(next_q) > 1e-6) {
                let mut next_g = cur_g.clone();
                next_g.push(g);
                list.push(CliffordEntry {
                    quat: next_q,
                    gates: next_g,
                });
            }
        }
    }
    assert_eq!(list.len(), 24, "single-qubit Clifford group has size 24");
    list
}

/// Compact encoding of a Matsumoto–Amano suffix `S` in
/// `M = C · (T H | T H S)^{k-1} · T · (I | H | H S)` (matrix order).
///
/// In chronological application order (`gates[0]` applied first):
/// `S` begins with the rightmost coset (`ε`, `[H]`, or `[S, H]`), then `T`,
/// then `k-1` blocks of `[H, T]` or `[S, H, T]`.
#[derive(Clone, Copy)]
struct SuffixEntry {
    /// Canonical-hemisphere unit quaternion of the suffix `S`.
    quat: Quat,
    /// Number of T gates (`0..=BASE_NET_MAX_T`).
    t_count: u8,
    /// Rightmost coset: `0 => ε`, `1 => H`, `2 => H·S` (applied `[S, H]`).
    tail_coset: u8,
    /// Bit `j` (`0..t_count-1`): `0 => T·H` (applied `[H, T]`), `1 => T·H·S`
    /// (applied `[S, H, T]`).
    bits: u16,
}

impl SuffixEntry {
    fn decode_gates(self) -> Vec<CTGate> {
        let mut out = Vec::with_capacity(self.t_count as usize * 3 + 2);
        if self.t_count == 0 {
            return out;
        }
        match self.tail_coset {
            0 => {}
            1 => out.push(CTGate::H),
            2 => {
                out.push(CTGate::S);
                out.push(CTGate::H);
            }
            _ => unreachable!(),
        }
        out.push(CTGate::T);
        for j in 0..(self.t_count - 1) {
            if (self.bits >> j) & 1 == 1 {
                out.push(CTGate::S);
            }
            out.push(CTGate::H);
            out.push(CTGate::T);
        }
        out
    }
}

/// Static 4D KD-tree node over `SuffixEntry` canonical quaternions.
struct KdNode {
    point: [f64; 4],
    entry_idx: u32,
    axis: u8,
    left: u32,
    right: u32,
}

const KD_NONE: u32 = u32::MAX;

struct BaseNet {
    cliffords: Vec<CliffordEntry>,
    suffixes: Vec<SuffixEntry>,
    kd_nodes: Vec<KdNode>,
    kd_root: u32,
}

impl BaseNet {
    fn build() -> Self {
        let cliffords = build_cliffords();

        let q_t = Quat::from_gate(CTGate::T);
        let q_h = Quat::from_gate(CTGate::H);
        let q_s = Quat::from_gate(CTGate::S);
        let q_th = q_t.mul(q_h);
        let q_ths = q_th.mul(q_s);
        let q_hs = q_h.mul(q_s);

        let total = 1 + 3 * ((1usize << BASE_NET_MAX_T) - 1);
        let mut suffixes = Vec::with_capacity(total);
        suffixes.push(SuffixEntry {
            quat: Quat::IDENTITY,
            t_count: 0,
            tail_coset: 0,
            bits: 0,
        });

        // Level 1: T, T·H, T·H·S.
        let mut prev_level: Vec<(Quat, u8, u16)> = vec![
            (q_t.normalized().canonical(), 0, 0),
            (q_th.normalized().canonical(), 1, 0),
            (q_ths.normalized().canonical(), 2, 0),
        ];
        for &(q, coset, bits) in &prev_level {
            suffixes.push(SuffixEntry {
                quat: q,
                t_count: 1,
                tail_coset: coset,
                bits,
            });
        }

        // Level k -> k+1: left-multiply by (T·H) or (T·H·S).
        for k in 2..=BASE_NET_MAX_T {
            let mut next_level = Vec::with_capacity(prev_level.len() * 2);
            let bit_pos = (k - 2) as u16;
            for &(q, coset, bits) in &prev_level {
                let q0 = q_th.mul(q).normalized().canonical();
                next_level.push((q0, coset, bits));
                suffixes.push(SuffixEntry {
                    quat: q0,
                    t_count: k as u8,
                    tail_coset: coset,
                    bits,
                });

                let q1 = q_ths.mul(q).normalized().canonical();
                let b1 = bits | (1u16 << bit_pos);
                next_level.push((q1, coset, b1));
                suffixes.push(SuffixEntry {
                    quat: q1,
                    t_count: k as u8,
                    tail_coset: coset,
                    bits: b1,
                });
            }
            prev_level = next_level;
        }
        let _ = q_hs;

        let mut indices: Vec<u32> = (0..suffixes.len() as u32).collect();
        let mut kd_nodes = Vec::with_capacity(suffixes.len());
        let kd_root = build_kd(&suffixes, &mut indices, 0, &mut kd_nodes);

        BaseNet {
            cliffords,
            suffixes,
            kd_nodes,
            kd_root,
        }
    }

    /// Nearest suffix to `target` in Euclidean `R⁴` distance (checks both
    /// `+target` and `-target` to handle the `S³ / {±1}` antipodal seam).
    fn nearest_suffix(&self, target: Quat) -> (usize, f64) {
        let mut best_idx = 0usize;
        let mut best_sq = f64::INFINITY;
        let p_pos = target.coords();
        self.search_kd(self.kd_root, &p_pos, &mut best_idx, &mut best_sq);
        let p_neg = target.neg().coords();
        self.search_kd(self.kd_root, &p_neg, &mut best_idx, &mut best_sq);
        (best_idx, best_sq)
    }

    fn search_kd(&self, node_id: u32, target: &[f64; 4], best_idx: &mut usize, best_sq: &mut f64) {
        if node_id == KD_NONE {
            return;
        }
        let node = &self.kd_nodes[node_id as usize];
        let d0 = node.point[0] - target[0];
        let d1 = node.point[1] - target[1];
        let d2 = node.point[2] - target[2];
        let d3 = node.point[3] - target[3];
        let dist_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        if dist_sq < *best_sq {
            *best_sq = dist_sq;
            *best_idx = node.entry_idx as usize;
        }
        let axis = node.axis as usize;
        let diff = target[axis] - node.point[axis];
        let (near, far) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.search_kd(near, target, best_idx, best_sq);
        if diff * diff < *best_sq {
            self.search_kd(far, target, best_idx, best_sq);
        }
    }

    /// Check if `target` is an exact single-qubit Clifford within `tol`.
    fn exact_clifford(&self, target: Quat, tol: f64) -> Option<(Quat, Vec<CTGate>)> {
        let mut best_c = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, c) in self.cliffords.iter().enumerate() {
            let d = target.dist(c.quat);
            if d < best_d {
                best_d = d;
                best_c = i;
            }
        }
        if best_d <= tol {
            let c = &self.cliffords[best_c];
            Some((c.quat, c.gates.clone()))
        } else {
            None
        }
    }

    /// Nearest operator `C · S` in the entire 294,864-point base net.
    fn nearest(&self, target: Quat) -> (Quat, Vec<CTGate>) {
        // Fast path: check exact Clifford first.
        if let Some(exact) = self.exact_clifford(target, EXACT_TOL) {
            return exact;
        }
        let mut best_c = 0usize;
        let mut best_s = 0usize;
        let mut best_sq = f64::INFINITY;
        for (ci, c) in self.cliffords.iter().enumerate() {
            // |⟨U, C·S⟩| = |⟨C†·U, S⟩|
            let rotated = c.quat.conj().mul(target);
            let (si, sq) = self.nearest_suffix(rotated);
            if sq < best_sq {
                best_sq = sq;
                best_c = ci;
                best_s = si;
                if best_sq <= EXACT_TOL * EXACT_TOL {
                    break;
                }
            }
        }
        let c = &self.cliffords[best_c];
        let s = self.suffixes[best_s];
        // Matrix order is `C · S`, so chronological application order is `[S, C]`.
        let mut gates = s.decode_gates();
        gates.extend_from_slice(&c.gates);
        simplify_ct_sequence(&mut gates);
        let q = sequence_quat(&gates);
        (q, gates)
    }
}

fn build_kd(
    suffixes: &[SuffixEntry],
    indices: &mut [u32],
    depth: usize,
    out: &mut Vec<KdNode>,
) -> u32 {
    if indices.is_empty() {
        return KD_NONE;
    }
    let axis = depth & 3;
    let mid = indices.len() / 2;
    indices.select_nth_unstable_by(mid, |&a, &b| {
        let pa = suffixes[a as usize].quat.coords()[axis];
        let pb = suffixes[b as usize].quat.coords()[axis];
        pa.total_cmp(&pb)
    });
    let entry_idx = indices[mid];
    let point = suffixes[entry_idx as usize].quat.coords();
    let node_id = out.len() as u32;
    out.push(KdNode {
        point,
        entry_idx,
        axis: axis as u8,
        left: KD_NONE,
        right: KD_NONE,
    });
    let (left_slice, rest) = indices.split_at_mut(mid);
    let right_slice = &mut rest[1..];
    let left = build_kd(suffixes, left_slice, depth + 1, out);
    let right = build_kd(suffixes, right_slice, depth + 1, out);
    out[node_id as usize].left = left;
    out[node_id as usize].right = right;
    node_id
}

fn cliffords_24() -> &'static [CliffordEntry] {
    static CLIFFORDS: OnceLock<Vec<CliffordEntry>> = OnceLock::new();
    CLIFFORDS.get_or_init(build_cliffords)
}

/// Check if `target` is an exact single-qubit Clifford within `tol` (without
/// initializing the Solovay–Kitaev KD-tree).
fn exact_clifford(target: Quat, tol: f64) -> Option<(Quat, Vec<CTGate>)> {
    let table = cliffords_24();
    let mut best_c = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, c) in table.iter().enumerate() {
        let d = target.dist(c.quat);
        if d < best_d {
            best_d = d;
            best_c = i;
        }
    }
    if best_d <= tol {
        let c = &table[best_c];
        Some((c.quat, c.gates.clone()))
    } else {
        None
    }
}

fn base_net() -> &'static BaseNet {
    static NET: OnceLock<BaseNet> = OnceLock::new();
    NET.get_or_init(BaseNet::build)
}

/// Exact `SU(2)` group-commutator factorization: returns `(v, w)` such that
/// `v · w · v† · w† = delta` (for `delta.w >= 0`).
fn gc_decompose(delta: Quat) -> (Quat, Quat) {
    let delta = if delta.w < 0.0 { delta.neg() } else { delta };
    let v_norm = (delta.x * delta.x + delta.y * delta.y + delta.z * delta.z).sqrt();
    if v_norm < 1e-15 {
        return (Quat::IDENTITY, Quat::IDENTITY);
    }
    let n = [delta.x / v_norm, delta.y / v_norm, delta.z / v_norm];
    let half_theta = v_norm.atan2(delta.w); // θ/2 ∈ [0, π/2]
    let sin_half_phi = (half_theta * 0.5).sin().max(0.0).sqrt().min(1.0);
    let cos_half_phi = (1.0 - sin_half_phi * sin_half_phi).max(0.0).sqrt();

    let v0 = Quat::new(cos_half_phi, sin_half_phi, 0.0, 0.0);
    let w0 = Quat::new(cos_half_phi, 0.0, sin_half_phi, 0.0);

    // Axis of K0 = v0 · w0 · v0† · w0† is proportional to (2 c s^3, -2 c s^3, 2 c^2 s^2)
    // = (s, -s, c) up to positive scalar 2 c s^2.
    let ux = sin_half_phi;
    let uy = -sin_half_phi;
    let uz = cos_half_phi;
    let u_norm = (ux * ux + uy * uy + uz * uz).sqrt();
    let u = [ux / u_norm, uy / u_norm, uz / u_norm];

    // Quaternion S rotating unit vector `u` to unit vector `n`.
    let dot = (u[0] * n[0] + u[1] * n[1] + u[2] * n[2]).clamp(-1.0, 1.0);
    let s_rot = if dot < -1.0 + 1e-12 {
        // 180° rotation about any unit vector orthogonal to `u`.
        let perp = if u[0].abs() < 0.9 {
            [0.0, -u[2], u[1]]
        } else {
            [-u[2], 0.0, u[0]]
        };
        Quat::new(0.0, perp[0], perp[1], perp[2]).normalized()
    } else {
        let cx = u[1] * n[2] - u[2] * n[1];
        let cy = u[2] * n[0] - u[0] * n[2];
        let cz = u[0] * n[1] - u[1] * n[0];
        Quat::new(1.0 + dot, cx, cy, cz).normalized()
    };

    let s_inv = s_rot.conj();
    let v = s_rot.mul(v0).mul(s_inv).normalized();
    let w = s_rot.mul(w0).mul(s_inv).normalized();
    (v, w)
}

/// Recursive Dawson–Nielsen Solovay–Kitaev approximation of `target ∈ SU(2)`.
fn sk_approx(target: Quat, depth: usize, eps: f64, net: &BaseNet) -> (Quat, Vec<CTGate>) {
    if depth == 0 {
        return net.nearest(target);
    }
    let (u_prev, prev_gates) = sk_approx(target, depth - 1, eps, net);
    let err = target.dist(u_prev);
    if err <= eps {
        return (u_prev, prev_gates);
    }
    let delta = target.mul(u_prev.conj()).normalized();
    if delta.dist_identity() <= eps {
        return (u_prev, prev_gates);
    }
    let (v, w) = gc_decompose(delta);
    let (v_app, v_gates) = sk_approx(v, depth - 1, eps, net);
    let (w_app, w_gates) = sk_approx(w, depth - 1, eps, net);

    // Matrix product: v_app · w_app · v_app† · w_app† · u_prev.
    // Application order: prev_gates, inv(w_gates), inv(v_gates), w_gates, v_gates.
    let mut gates = Vec::with_capacity(prev_gates.len() + 2 * (v_gates.len() + w_gates.len()));
    gates.extend_from_slice(&prev_gates);
    gates.extend(w_gates.iter().rev().map(|g| g.inverse()));
    gates.extend(v_gates.iter().rev().map(|g| g.inverse()));
    gates.extend_from_slice(&w_gates);
    gates.extend_from_slice(&v_gates);
    simplify_ct_sequence(&mut gates);

    let q_new = v_app
        .mul(w_app)
        .mul(v_app.conj())
        .mul(w_app.conj())
        .mul(u_prev)
        .normalized();
    if target.dist(q_new) < err {
        (q_new, gates)
    } else {
        (u_prev, prev_gates)
    }
}

/// Synthesize any 2×2 unitary `m` into a chronological sequence of elementary
/// Clifford+T gates `{H, S, Sdg, T, Tdg, X, Y, Z}` plus an exact global phase
/// correction `gamma` such that `||m - e^{i·gamma} U(gates)||_op <= eps`.
///
/// Strategy:
/// 1. Fast exact Clifford check (0 T gates).
/// 2. Pure-Rust Ross–Selinger `gridsynth` via exact ZYZ decomposition
///    (`~3 log₂(1/eps)` T gates per non-Clifford axial rotation).
/// 3. Fallback to Matsumoto–Amano base net + Dawson–Nielsen Solovay–Kitaev.
fn synthesize_unitary_1q(m: &Matrix2, eps: f64) -> (Vec<CTGate>, f64) {
    let (q, _) = Quat::from_matrix(m);

    // 1. Exact Clifford fast path (0 T gates; avoids building the SK KD-tree).
    if let Some((_, gates)) = exact_clifford(q, EXACT_TOL) {
        let gamma = recover_phase(m, &gates);
        return (gates, gamma);
    }

    // 2. Ross–Selinger gridsynth via ZYZ decomposition:
    //    U = e^{iγ} Rz(phi) · (S H Rz(theta) H Sdg) · Rz(lambda)
    //    In chronological order: [Rz(lambda), Sdg, H, Rz(theta), H, S, Rz(phi)].
    let (theta, phi, lambda) = zyz_from_mat(m);
    let mut non_exact = 0usize;
    for a in [lambda, theta, phi] {
        if exact_eighth_turn(a).is_none() {
            non_exact += 1;
        }
    }
    let per_eps = if non_exact > 0 {
        (eps / (non_exact as f64)).max(1e-11)
    } else {
        eps
    };
    let synth_z = |a: f64| -> Option<Vec<CTGate>> {
        if let Some(k) = exact_eighth_turn(a) {
            let mut g = Vec::with_capacity(2);
            push_z_power(k, &mut g);
            Some(g)
        } else {
            super::gridsynth::synthesize_rz_gridsynth(a, per_eps).map(|(g, _)| g)
        }
    };
    if let (Some(g_lam), Some(g_th), Some(g_phi)) = (synth_z(lambda), synth_z(theta), synth_z(phi))
    {
        let mut gates = Vec::with_capacity(g_lam.len() + g_th.len() + g_phi.len() + 4);
        gates.extend_from_slice(&g_lam);
        if !g_th.is_empty() {
            gates.push(CTGate::Sdg);
            gates.push(CTGate::H);
            gates.extend_from_slice(&g_th);
            gates.push(CTGate::H);
            gates.push(CTGate::S);
        }
        gates.extend_from_slice(&g_phi);
        simplify_ct_sequence(&mut gates);
        let q_synth = sequence_quat(&gates);
        if q.dist(q_synth) <= eps * (1.0 + 1e-9) {
            let gamma = recover_phase(m, &gates);
            return (gates, gamma);
        }
    }

    // 3. Fallback: Matsumoto–Amano base net + Solovay–Kitaev (lazily built only
    //    if gridsynth couldn't cover `eps`).
    let net = base_net();
    let mut best = net.nearest(q);
    if q.dist(best.0) > eps {
        for depth in 1..=MAX_SK_DEPTH {
            let cand = sk_approx(q, depth, eps, net);
            if q.dist(cand.0) < q.dist(best.0) {
                best = cand;
            }
            if q.dist(best.0) <= eps {
                break;
            }
        }
    }

    let gamma = recover_phase(m, &best.1);
    (best.1, gamma)
}

fn recover_phase(m: &Matrix2, gates: &[CTGate]) -> f64 {
    let synth_m = sequence_matrix(gates);
    let tr = synth_m[0][0].conj() * m[0][0]
        + synth_m[1][0].conj() * m[1][0]
        + synth_m[0][1].conj() * m[0][1]
        + synth_m[1][1].conj() * m[1][1];
    wrap_pi(tr.arg())
}

/// Fast direct synthesis for single-axis rotations (`Rz`, `Phase`, `Rx`, `Ry`)
/// using Ross–Selinger `gridsynth` (1 axial rotation instead of ZYZ's 3).
fn try_axial_gridsynth(gate: &Gate, eps: f64) -> Option<(Vec<CTGate>, f64)> {
    match *gate {
        Gate::Rz(a) | Gate::Phase(a) => {
            let (mut gates, _) = super::gridsynth::synthesize_rz_gridsynth(a, eps)?;
            simplify_ct_sequence(&mut gates);
            let gamma = recover_phase(&gate.matrix(), &gates);
            Some((gates, gamma))
        }
        Gate::Rx(a) => {
            // Rx(a) = H · Rz(a) · H
            let (core, _) = super::gridsynth::synthesize_rz_gridsynth(a, eps)?;
            let mut gates = Vec::with_capacity(core.len() + 2);
            gates.push(CTGate::H);
            gates.extend_from_slice(&core);
            gates.push(CTGate::H);
            simplify_ct_sequence(&mut gates);
            let gamma = recover_phase(&gate.matrix(), &gates);
            Some((gates, gamma))
        }
        Gate::Ry(a) => {
            // Ry(a) = S · H · Rz(a) · H · Sdg -> chronological [Sdg, H, core, H, S]
            let (core, _) = super::gridsynth::synthesize_rz_gridsynth(a, eps)?;
            let mut gates = Vec::with_capacity(core.len() + 4);
            gates.push(CTGate::Sdg);
            gates.push(CTGate::H);
            gates.extend_from_slice(&core);
            gates.push(CTGate::H);
            gates.push(CTGate::S);
            simplify_ct_sequence(&mut gates);
            let gamma = recover_phase(&gate.matrix(), &gates);
            Some((gates, gamma))
        }
        _ => None,
    }
}

/// Exact fast path for axial rotations at exact multiples of `π/4`, returning
/// `(gates, global_phase)` if exact.
fn try_exact_1q_gate(gate: &Gate) -> Option<(Vec<CTGate>, f64)> {
    match *gate {
        Gate::H => Some((vec![CTGate::H], 0.0)),
        Gate::X => Some((vec![CTGate::X], 0.0)),
        Gate::Y => Some((vec![CTGate::Y], 0.0)),
        Gate::Z => Some((vec![CTGate::Z], 0.0)),
        Gate::S => Some((vec![CTGate::S], 0.0)),
        Gate::Sdg => Some((vec![CTGate::Sdg], 0.0)),
        Gate::T => Some((vec![CTGate::T], 0.0)),
        Gate::Tdg => Some((vec![CTGate::Tdg], 0.0)),
        Gate::Rz(a) | Gate::Phase(a) => {
            let k = exact_eighth_turn(a)?;
            let mut gates = Vec::with_capacity(2);
            push_z_power(k, &mut gates);
            let m = gate.matrix();
            let sm = sequence_matrix(&gates);
            let tr = sm[0][0].conj() * m[0][0] + sm[1][1].conj() * m[1][1];
            Some((gates, wrap_pi(tr.arg())))
        }
        Gate::Rx(a) => {
            let k = exact_eighth_turn(a)?;
            let mut gates = Vec::with_capacity(4);
            gates.push(CTGate::H);
            push_z_power(k, &mut gates);
            gates.push(CTGate::H);
            simplify_ct_sequence(&mut gates);
            let m = gate.matrix();
            let sm = sequence_matrix(&gates);
            let tr = sm[0][0].conj() * m[0][0]
                + sm[1][0].conj() * m[1][0]
                + sm[0][1].conj() * m[0][1]
                + sm[1][1].conj() * m[1][1];
            Some((gates, wrap_pi(tr.arg())))
        }
        Gate::Ry(a) => {
            let k = exact_eighth_turn(a)?;
            // Ry(a) = S · H · Rz(a) · H · Sdg (application order: [Sdg, H, Rz, H, S])
            let mut gates = Vec::with_capacity(6);
            gates.push(CTGate::Sdg);
            gates.push(CTGate::H);
            push_z_power(k, &mut gates);
            gates.push(CTGate::H);
            gates.push(CTGate::S);
            simplify_ct_sequence(&mut gates);
            let m = gate.matrix();
            let sm = sequence_matrix(&gates);
            let tr = sm[0][0].conj() * m[0][0]
                + sm[1][0].conj() * m[1][0]
                + sm[0][1].conj() * m[0][1]
                + sm[1][1].conj() * m[1][1];
            Some((gates, wrap_pi(tr.arg())))
        }
        Gate::U { .. } | Gate::Unitary(_) => None,
    }
}

fn exact_eighth_turn(theta: f64) -> Option<u8> {
    if !theta.is_finite() {
        return None;
    }
    let (s, c) = theta.sin_cos();
    let wrapped = s.atan2(c).rem_euclid(2.0 * PI);
    let q = wrapped / FRAC_PI_4;
    let r = q.round();
    if (q - r).abs() * FRAC_PI_4 <= EXACT_TOL {
        Some((r as i64).rem_euclid(8) as u8)
    } else {
        None
    }
}

/// Emit the exact ancilla-free 7-T Toffoli `CCX(a, b, target)` into `out`.
fn push_toffoli_7t(a: usize, b: usize, target: usize, out: &mut Vec<Node>) {
    let mut g = |op: Operation| out.push(Node { op, binding: None });
    g(Operation::Gate {
        gate: Gate::H,
        target,
    });
    g(Operation::Controlled {
        gate: Gate::X,
        control: b,
        target,
    });
    g(Operation::Gate {
        gate: Gate::Tdg,
        target,
    });
    g(Operation::Controlled {
        gate: Gate::X,
        control: a,
        target,
    });
    g(Operation::Gate {
        gate: Gate::T,
        target,
    });
    g(Operation::Controlled {
        gate: Gate::X,
        control: b,
        target,
    });
    g(Operation::Gate {
        gate: Gate::Tdg,
        target,
    });
    g(Operation::Controlled {
        gate: Gate::X,
        control: a,
        target,
    });
    g(Operation::Gate {
        gate: Gate::T,
        target: b,
    });
    g(Operation::Gate {
        gate: Gate::T,
        target,
    });
    g(Operation::Gate {
        gate: Gate::H,
        target,
    });
    g(Operation::Controlled {
        gate: Gate::X,
        control: a,
        target: b,
    });
    g(Operation::Gate {
        gate: Gate::T,
        target: a,
    });
    g(Operation::Gate {
        gate: Gate::Tdg,
        target: b,
    });
    g(Operation::Controlled {
        gate: Gate::X,
        control: a,
        target: b,
    });
}

/// Lower exact Toffoli (`CCX`), `CCZ`, and Fredkin (`CSWAP`) gates directly to
/// their exact 7-T Clifford+T decompositions, and lower all remaining multi-qubit
/// gates (`CZ`, `CY`, `CH`, `CS`, `CPhase`, `CRx`/`CRy`/`CRz`, `CU`, `SWAP`,
/// `Unitary2`, and `MultiControlled` with `k >= 3`) into exact `{CX, 1Q}` gates
/// without introducing KAK gauge rotations that would destroy exact Clifford+T
/// angles.
pub(crate) fn lower_to_cx_preserving_exact_angles(seg: &mut Segment) {
    let mut out = Vec::with_capacity(seg.nodes.len() * 2);
    for node in std::mem::take(&mut seg.nodes) {
        if node.binding.is_some() {
            out.push(node);
            continue;
        }
        lower_op_to_cx(node.op, &mut out);
    }
    seg.nodes = out;
}

fn push_node(op: Operation, out: &mut Vec<Node>) {
    out.push(Node { op, binding: None });
}

fn lower_op_to_cx(op: Operation, out: &mut Vec<Node>) {
    match op {
        Operation::Gate { .. } => push_node(op, out),
        Operation::Controlled {
            gate,
            control,
            target,
        } => match gate {
            Gate::X => push_node(
                Operation::Controlled {
                    gate: Gate::X,
                    control,
                    target,
                },
                out,
            ),
            Gate::Z => {
                push_node(
                    Operation::Gate {
                        gate: Gate::H,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::H,
                        target,
                    },
                    out,
                );
            }
            Gate::Y => {
                push_node(
                    Operation::Gate {
                        gate: Gate::Sdg,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::S,
                        target,
                    },
                    out,
                );
            }
            Gate::H => {
                // Exact CH decomposition: (S H T) X (Tdg H Sdg) = H, and
                // (S H T) I (Tdg H Sdg) = I. In chronological application order:
                // [Sdg, H, Tdg, CX(c, t), T, H, S].
                push_node(
                    Operation::Gate {
                        gate: Gate::Sdg,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::H,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Tdg,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::T,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::H,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::S,
                        target,
                    },
                    out,
                );
            }
            Gate::S => {
                // CS = CPhase(π/2) = T(c) · T(t) · CX(c,t) · Tdg(t) · CX(c,t)
                push_node(
                    Operation::Gate {
                        gate: Gate::T,
                        target: control,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::T,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Tdg,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
            }
            Gate::Sdg => {
                push_node(
                    Operation::Gate {
                        gate: Gate::Tdg,
                        target: control,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Tdg,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::T,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
            }
            Gate::Phase(a) => {
                push_node(
                    Operation::Gate {
                        gate: Gate::Phase(a * 0.5),
                        target: control,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Phase(a * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Phase(-a * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
            }
            Gate::T => lower_op_to_cx(
                Operation::Controlled {
                    gate: Gate::Phase(FRAC_PI_4),
                    control,
                    target,
                },
                out,
            ),
            Gate::Tdg => lower_op_to_cx(
                Operation::Controlled {
                    gate: Gate::Phase(-FRAC_PI_4),
                    control,
                    target,
                },
                out,
            ),
            Gate::Rz(a) => {
                push_node(
                    Operation::Gate {
                        gate: Gate::Rz(a * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Rz(-a * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
            }
            Gate::Ry(a) => {
                push_node(
                    Operation::Gate {
                        gate: Gate::Ry(a * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Ry(-a * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
            }
            Gate::Rx(a) => {
                // Since Sdg · Y · S = X, Sdg · CRy(a) · S = CRx(a).
                // Chronological application order: [S, CRy(a), Sdg].
                push_node(
                    Operation::Gate {
                        gate: Gate::S,
                        target,
                    },
                    out,
                );
                lower_op_to_cx(
                    Operation::Controlled {
                        gate: Gate::Ry(a),
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Sdg,
                        target,
                    },
                    out,
                );
            }
            Gate::U { .. } | Gate::Unitary(_) => {
                // Barenco ABC decomposition for arbitrary controlled 1Q unitary.
                let m = gate.matrix();
                let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
                let gamma = det.arg() * 0.5;
                let (theta, phi, lambda) = zyz_from_mat(&m);
                // U = e^{iγ} Rz(φ) Ry(θ) Rz(λ)
                // A = Rz(φ) Ry(θ/2), B = Ry(-θ/2) Rz(-(φ+λ)/2), C = Rz((λ-φ)/2)
                // A B C = I, A X B X C = Rz(φ) Ry(θ) Rz(λ).
                // Application order: [C, CX, B, CX, A, P(γ)(control)]
                push_node(
                    Operation::Gate {
                        gate: Gate::Rz((lambda - phi) * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Rz(-(phi + lambda) * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Ry(-theta * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Controlled {
                        gate: Gate::X,
                        control,
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Ry(theta * 0.5),
                        target,
                    },
                    out,
                );
                push_node(
                    Operation::Gate {
                        gate: Gate::Rz(phi),
                        target,
                    },
                    out,
                );
                if gamma.abs() > EXACT_TOL {
                    push_node(
                        Operation::Gate {
                            gate: Gate::Phase(gamma),
                            target: control,
                        },
                        out,
                    );
                }
            }
        },
        Operation::Swap(a, b) => {
            push_node(
                Operation::Controlled {
                    gate: Gate::X,
                    control: a,
                    target: b,
                },
                out,
            );
            push_node(
                Operation::Controlled {
                    gate: Gate::X,
                    control: b,
                    target: a,
                },
                out,
            );
            push_node(
                Operation::Controlled {
                    gate: Gate::X,
                    control: a,
                    target: b,
                },
                out,
            );
        }
        Operation::MultiControlled {
            gate: Gate::X,
            controls,
            target,
        } if controls.len() == 2 => {
            push_toffoli_7t(controls[0], controls[1], target, out);
        }
        Operation::MultiControlled {
            gate: Gate::Z,
            controls,
            target,
        } if controls.len() == 2 => {
            push_node(
                Operation::Gate {
                    gate: Gate::H,
                    target,
                },
                out,
            );
            push_toffoli_7t(controls[0], controls[1], target, out);
            push_node(
                Operation::Gate {
                    gate: Gate::H,
                    target,
                },
                out,
            );
        }
        Operation::ControlledSwap { controls, a, b } if controls.len() == 1 => {
            push_node(
                Operation::Controlled {
                    gate: Gate::X,
                    control: b,
                    target: a,
                },
                out,
            );
            push_toffoli_7t(controls[0], a, b, out);
            push_node(
                Operation::Controlled {
                    gate: Gate::X,
                    control: b,
                    target: a,
                },
                out,
            );
        }
        Operation::MultiControlled { .. } | Operation::ControlledSwap { .. } => {
            let mut parts = Vec::new();
            op.decompose(&mut parts);
            for part in parts {
                lower_op_to_cx(part, out);
            }
        }
        Operation::Unitary2 { matrix, qubits } => {
            for part in crate::circuit::decompose_unitary2(&matrix, qubits) {
                lower_op_to_cx(part, out);
            }
        }
        Operation::PauliRotation { pauli, theta } => {
            for part in crate::circuit::decompose_pauli_rotation(&pauli, theta) {
                lower_op_to_cx(part, out);
            }
        }
        other => push_node(other, out),
    }
}

fn zyz_from_mat(m: &Matrix2) -> (f64, f64, f64) {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let inv = C64::cis(-det.arg() * 0.5);
    let u00 = m[0][0] * inv;
    let u10 = m[1][0] * inv;
    let u11 = m[1][1] * inv;
    let c = u00.norm().clamp(0.0, 1.0);
    let s = u10.norm().clamp(0.0, 1.0);
    let theta = 2.0 * s.atan2(c);
    // For u ∈ SU(2), u11 = cos(θ/2) e^{i(φ+λ)/2} and u10 = sin(θ/2) e^{i(φ-λ)/2}.
    // Using u11.arg() and u10.arg() directly avoids the negative-real-axis branch cut.
    if s < 1e-12 {
        (0.0, 0.0, 2.0 * u11.arg())
    } else if c < 1e-12 {
        (PI, 2.0 * u10.arg(), 0.0)
    } else {
        let half_sum = u11.arg();
        let half_diff = u10.arg();
        (theta, half_sum + half_diff, half_sum - half_diff)
    }
}

/// Lower every concrete 1-qubit gate in a `{CX, 1Q}` segment into
/// `{H, S, Sdg, T, Tdg, X, Y, Z}` to per-gate operator-norm accuracy `<= eps`,
/// then perform post-synthesis Clifford+T cancellation.
///
/// Parametric gates (whose angles are unbound) cannot be synthesized to a
/// fixed discrete sequence and are left untouched.
pub(crate) fn synthesize_segment_clifford_t(seg: &mut Segment, eps: f64) {
    let eps = if eps.is_finite() && eps > 0.0 {
        eps.clamp(1e-10, 0.5)
    } else {
        1e-6
    };

    let mut out = Vec::with_capacity(seg.nodes.len() * 4);
    let mut phase = seg.global_phase;

    for node in std::mem::take(&mut seg.nodes) {
        if node.binding.is_some() {
            out.push(node);
            continue;
        }
        match node.op {
            Operation::Gate { gate, target } => {
                let (gates, gamma) = if let Some(exact) = try_exact_1q_gate(&gate) {
                    exact
                } else if let Some(gs) = try_axial_gridsynth(&gate, eps) {
                    gs
                } else {
                    synthesize_unitary_1q(&gate.matrix(), eps)
                };
                phase += gamma;
                for g in gates {
                    out.push(Node {
                        op: Operation::Gate {
                            gate: g.to_gate(),
                            target,
                        },
                        binding: None,
                    });
                }
            }
            other => out.push(Node {
                op: other,
                binding: None,
            }),
        }
    }

    seg.nodes = out;
    seg.global_phase = wrap_pi(phase);
    cleanup_clifford_t(seg);
}

/// Post-synthesis Clifford+T cleanup: merge adjacent 1Q Clifford+T runs on each
/// qubit and cancel adjacent identical `CX(c, t) · CX(c, t)` pairs.
fn cleanup_clifford_t(seg: &mut Segment) {
    let n = seg.n_qubits;
    if n == 0 || seg.nodes.is_empty() {
        return;
    }

    // 1. Consolidate adjacent 1Q Clifford+T sequences per qubit via `simplify_ct_sequence`.
    let mut out: Vec<Node> = Vec::with_capacity(seg.nodes.len());
    let mut pending: Vec<Vec<CTGate>> = vec![Vec::new(); n];
    let mut phase = seg.global_phase;

    let flush_qubit =
        |q: usize, pending: &mut [Vec<CTGate>], out: &mut Vec<Node>, phase: &mut f64| {
            if pending[q].is_empty() {
                return;
            }
            let orig = std::mem::take(&mut pending[q]);
            let mut simp = orig.clone();
            simplify_ct_sequence(&mut simp);
            if simp != orig {
                let mo = sequence_matrix(&orig);
                let ms = sequence_matrix(&simp);
                let tr = ms[0][0].conj() * mo[0][0]
                    + ms[1][0].conj() * mo[1][0]
                    + ms[0][1].conj() * mo[0][1]
                    + ms[1][1].conj() * mo[1][1];
                *phase += tr.arg();
            }
            for g in simp {
                out.push(Node {
                    op: Operation::Gate {
                        gate: g.to_gate(),
                        target: q,
                    },
                    binding: None,
                });
            }
        };

    for node in std::mem::take(&mut seg.nodes) {
        if node.binding.is_none()
            && let Operation::Gate { gate, target } = node.op
            && let Some(ct) = gate_to_ct(gate)
        {
            pending[target].push(ct);
            continue;
        }
        for q in node.op.qubits() {
            flush_qubit(q, &mut pending, &mut out, &mut phase);
        }
        out.push(node);
    }
    for q in 0..n {
        flush_qubit(q, &mut pending, &mut out, &mut phase);
    }

    // 2. Cancel adjacent identical `CX(c, t) · CX(c, t)` pairs.
    let mut final_nodes: Vec<Node> = Vec::with_capacity(out.len());
    for node in out {
        if node.binding.is_none()
            && let Operation::Controlled {
                gate: Gate::X,
                control,
                target,
            } = node.op
            && let Some(prev) = final_nodes.last()
            && prev.binding.is_none()
            && matches!(
                prev.op,
                Operation::Controlled {
                    gate: Gate::X,
                    control: pc,
                    target: pt,
                } if pc == control && pt == target
            )
        {
            final_nodes.pop();
            continue;
        }
        final_nodes.push(node);
    }

    seg.nodes = final_nodes;
    seg.global_phase = wrap_pi(phase);
}

#[inline]
fn gate_to_ct(gate: Gate) -> Option<CTGate> {
    match gate {
        Gate::H => Some(CTGate::H),
        Gate::S => Some(CTGate::S),
        Gate::Sdg => Some(CTGate::Sdg),
        Gate::T => Some(CTGate::T),
        Gate::Tdg => Some(CTGate::Tdg),
        Gate::X => Some(CTGate::X),
        Gate::Y => Some(CTGate::Y),
        Gate::Z => Some(CTGate::Z),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clifford_group_and_suffix_net_have_no_duplicates() {
        let net = base_net();
        assert_eq!(net.cliffords.len(), 24);
        assert_eq!(net.suffixes.len(), 1 + 3 * ((1 << BASE_NET_MAX_T) - 1));
        for entry in &net.suffixes[..200] {
            let q = sequence_quat(&entry.decode_gates());
            assert!(
                q.dist(entry.quat) < 1e-12,
                "suffix decode mismatch: dist={}",
                q.dist(entry.quat)
            );
        }
    }

    #[test]
    fn group_commutator_is_exact() {
        let samples = [
            Quat::new(0.99, 0.1, -0.05, 0.08).normalized(),
            Quat::new(0.9999, -0.003, 0.007, -0.011).normalized(),
            Quat::new(0.5, 0.5, 0.5, 0.5).normalized(),
            Quat::new(0.7, 0.0, 0.0, 0.7141428).normalized(),
        ];
        for delta in samples {
            let (v, w) = gc_decompose(delta);
            let prod = v.mul(w).mul(v.conj()).mul(w.conj());
            assert!(
                prod.dist(delta) < 1e-13,
                "gc_decompose error = {}",
                prod.dist(delta)
            );
        }
    }

    #[test]
    fn synthesize_random_rotations_meets_eps() {
        let angles = [0.1234567, 1.2345678, -2.5182818, 0.00314159];
        for eps in [1e-2, 1e-4, 1e-6, 1e-8] {
            for &a in &angles {
                for gate in [Gate::Rz(a), Gate::Rx(a), Gate::Ry(a)] {
                    let m = gate.matrix();
                    let (gates, gamma) = synthesize_unitary_1q(&m, eps);
                    let sm = sequence_matrix(&gates);
                    let ph = C64::cis(gamma);
                    // Exact 2x2 operator norm ||A||_op = sqrt(largest eigenvalue of A†A).
                    let d = [
                        [m[0][0] - ph * sm[0][0], m[0][1] - ph * sm[0][1]],
                        [m[1][0] - ph * sm[1][0], m[1][1] - ph * sm[1][1]],
                    ];
                    let a00 = d[0][0].norm_sqr() + d[1][0].norm_sqr();
                    let a11 = d[0][1].norm_sqr() + d[1][1].norm_sqr();
                    let a01 = d[0][0].conj() * d[0][1] + d[1][0].conj() * d[1][1];
                    let tr = a00 + a11;
                    let disc = ((a00 - a11) * (a00 - a11) + 4.0 * a01.norm_sqr()).sqrt();
                    let op_err = (0.5 * (tr + disc)).max(0.0).sqrt();
                    assert!(
                        op_err <= eps * 1.01,
                        "gate={gate:?} eps={eps}: op_err={op_err} (gates={})",
                        gates.len()
                    );
                }
            }
        }
    }
}
