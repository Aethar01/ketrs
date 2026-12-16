//! Stabilizer (Clifford) quantum circuit simulation.
//!
//! By the Gottesman–Knill theorem, any circuit composed of Clifford gates
//! (`H`, `S`, `Sdg`, `X`, `Y`, `Z`, `SX`, `SXdg`, `CX`, `CY`, `CZ`, `SWAP`,
//! and Clifford-angle rotations / Pauli rotations), computational-basis
//! measurements, resets, classical control flow, and Pauli noise can be
//! simulated in `O(n²)` bits of memory and `O(n / 64)` word operations per
//! gate.
//!
//! [`StabilizerState`] stores the `2n`-row Aaronson–Gottesman CHP tableau
//! (rows `0..n` destabilizers, rows `n..2n` stabilizers) in **column-major**
//! `u64`-packed form so both Clifford gates and projective measurements run
//! 64 rows at a time. Static Clifford circuits with Pauli noise automatically
//! dispatch `sample_circuit` / `sample_noisy` through a 256-shot SIMD-packed
//! Pauli-frame sampler (`frame.rs`).

mod frame;

use crate::circuit::{Circuit, Operation};
use crate::density::NoiseModel;
use crate::error::Error;
use crate::gate::{Gate, Matrix2};
use crate::observable::{Pauli, PauliString, PauliSum};
use crate::statevector::Statevector;
use crate::trajectory::{self, Trajectory};
use num_complex::Complex64 as C64;
use rand::Rng;
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, TAU};

/// `(x_bits, z_bits)` bit vectors describing a Pauli string on `n` qubits.
pub(crate) type PauliBits = (Vec<bool>, Vec<bool>);

/// Tolerance for recognizing Clifford rotation angles and unitaries.
const CLIFFORD_TOL: f64 = 1e-10;

/// A single-qubit Pauli with a sign in `{+1, -1, +i, -i}` (encoded as `i^phase`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SignedPauli {
    x: bool,
    z: bool,
    /// Exponent of `i` modulo 4 (so `0 => +1`, `1 => +i`, `2 => -1`, `3 => -i`).
    phase: u8,
}

/// Bit-packed column-major Aaronson–Gottesman stabilizer tableau on `n` qubits.
///
/// Rows `0..n` hold the destabilizer generators and rows `n..2n` hold the
/// stabilizer generators. For qubit column `q`, bit `row % 64` of
/// `x[q][row / 64]` and `z[q][row / 64]` encodes the Pauli on qubit `q` in
/// row `row`, and bit `row % 64` of `r[row / 64]` is `1` when row `row` has
/// phase `-1` (all generators are Hermitian with phase `±1`).
#[derive(Clone, Debug)]
pub struct StabilizerState {
    n_qubits: usize,
    row_words: usize,
    /// `x[q]` has length `row_words`; bit `row` is the X bit of row `row` on qubit `q`.
    x: Vec<Vec<u64>>,
    /// `z[q]` has length `row_words`; bit `row` is the Z bit of row `row` on qubit `q`.
    z: Vec<Vec<u64>>,
    /// Sign bits for all `2 * n_qubits` rows (`0` = `+1`, `1` = `-1`).
    r: Vec<u64>,
}

impl StabilizerState {
    /// The `|0…0⟩` stabilizer state on `n_qubits` qubits.
    pub fn zero(n_qubits: usize) -> Self {
        let n_rows = 2 * n_qubits;
        let row_words = n_rows.div_ceil(64);
        let mut x = vec![vec![0u64; row_words]; n_qubits];
        let mut z = vec![vec![0u64; row_words]; n_qubits];
        let r = vec![0u64; row_words];
        // Destabilizer i = +X_i (row i), Stabilizer i = +Z_i (row n + i).
        for q in 0..n_qubits {
            x[q][q / 64] |= 1u64 << (q % 64);
            let s_row = n_qubits + q;
            z[q][s_row / 64] |= 1u64 << (s_row % 64);
        }
        StabilizerState {
            n_qubits,
            row_words,
            x,
            z,
            r,
        }
    }

    /// Run a unitary Clifford `circuit` from `|0…0⟩`.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, Error> {
        let mut state = Self::zero(circuit.n_qubits());
        state.run(circuit)?;
        Ok(state)
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    #[inline]
    fn check_qubit(&self, q: usize) -> Result<(), Error> {
        if q >= self.n_qubits {
            Err(Error::QubitOutOfRange {
                qubit: q,
                n_qubits: self.n_qubits,
            })
        } else {
            Ok(())
        }
    }

    #[inline]
    fn get_bit(col: &[u64], row: usize) -> bool {
        (col[row / 64] >> (row % 64)) & 1 != 0
    }

    #[inline]
    fn set_bit(col: &mut [u64], row: usize, val: bool) {
        let mask = 1u64 << (row % 64);
        if val {
            col[row / 64] |= mask;
        } else {
            col[row / 64] &= !mask;
        }
    }

    /// Apply Hadamard `H` on qubit `q`.
    pub(crate) fn apply_h(&mut self, q: usize) {
        let n = self.row_words;
        let xq = &self.x[q][..n];
        let zq = &self.z[q][..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= xq[w] & zq[w];
        }
        std::mem::swap(&mut self.x[q], &mut self.z[q]);
    }

    /// Apply phase gate `S` on qubit `q`.
    pub(crate) fn apply_s(&mut self, q: usize) {
        let n = self.row_words;
        let xq = &self.x[q][..n];
        let zq = &mut self.z[q][..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= xq[w] & zq[w];
            zq[w] ^= xq[w];
        }
    }

    /// Apply inverse phase gate `S†` on qubit `q`.
    pub(crate) fn apply_sdg(&mut self, q: usize) {
        let n = self.row_words;
        let xq = &self.x[q][..n];
        let zq = &mut self.z[q][..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            zq[w] ^= xq[w];
            r[w] ^= xq[w] & zq[w];
        }
    }

    /// Apply Pauli `X` on qubit `q`.
    pub(crate) fn apply_x(&mut self, q: usize) {
        let n = self.row_words;
        let zq = &self.z[q][..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= zq[w];
        }
    }

    /// Apply Pauli `Z` on qubit `q`.
    pub(crate) fn apply_z(&mut self, q: usize) {
        let n = self.row_words;
        let xq = &self.x[q][..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= xq[w];
        }
    }

    /// Apply Pauli `Y` on qubit `q`.
    pub(crate) fn apply_y(&mut self, q: usize) {
        let n = self.row_words;
        let xq = &self.x[q][..n];
        let zq = &self.z[q][..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= xq[w] ^ zq[w];
        }
    }

    /// Apply `√X` on qubit `q` (`H · S · H` up to global phase).
    pub(crate) fn apply_sx(&mut self, q: usize) {
        self.apply_h(q);
        self.apply_s(q);
        self.apply_h(q);
    }

    /// Apply `√X†` on qubit `q` (`H · S† · H` up to global phase).
    pub(crate) fn apply_sxdg(&mut self, q: usize) {
        self.apply_h(q);
        self.apply_sdg(q);
        self.apply_h(q);
    }

    /// Apply `CX(control, target)`.
    pub(crate) fn apply_cx(&mut self, control: usize, target: usize) {
        debug_assert_ne!(control, target);
        let n = self.row_words;
        let (xc, xt) = borrow_two_mut(&mut self.x, control, target);
        let (zc, zt) = borrow_two_mut(&mut self.z, control, target);
        let xc = &xc[..n];
        let xt = &mut xt[..n];
        let zc = &mut zc[..n];
        let zt = &zt[..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= (xc[w] & zt[w]) & (xt[w] ^ zc[w] ^ !0u64);
            xt[w] ^= xc[w];
            zc[w] ^= zt[w];
        }
    }

    /// Apply `CZ(a, b)`.
    pub(crate) fn apply_cz(&mut self, a: usize, b: usize) {
        debug_assert_ne!(a, b);
        let n = self.row_words;
        let xa = &self.x[a][..n];
        let xb = &self.x[b][..n];
        let (za, zb) = borrow_two_mut(&mut self.z, a, b);
        let za = &mut za[..n];
        let zb = &mut zb[..n];
        let r = &mut self.r[..n];
        for w in 0..n {
            r[w] ^= (xa[w] & xb[w]) & (za[w] ^ zb[w]);
            za[w] ^= xb[w];
            zb[w] ^= xa[w];
        }
    }

    /// Apply `CY(control, target) = S(target) · CX(control, target) · S†(target)`.
    pub(crate) fn apply_cy(&mut self, control: usize, target: usize) {
        self.apply_sdg(target);
        self.apply_cx(control, target);
        self.apply_s(target);
    }

    /// Apply `SWAP(a, b)` in `O(1)` via column pointer swaps.
    pub(crate) fn apply_swap(&mut self, a: usize, b: usize) {
        if a != b {
            self.x.swap(a, b);
            self.z.swap(a, b);
        }
    }

    /// Apply a Clifford `PauliRotation` `exp(-i θ/2 · P)` where `θ = k · π/2`.
    fn apply_clifford_pauli_rotation(&mut self, pauli: &PauliString, quarter_turns: i64) {
        let q = quarter_turns.rem_euclid(4);
        if q == 0 || pauli.ops().is_empty() {
            return;
        }
        if q == 2 {
            // exp(-i π/2 P) = -i P -> apply Pauli P directly (global phase ignored).
            for &(qubit, p) in pauli.ops() {
                match p {
                    Pauli::I => {}
                    Pauli::X => self.apply_x(qubit),
                    Pauli::Y => self.apply_y(qubit),
                    Pauli::Z => self.apply_z(qubit),
                }
            }
            return;
        }
        // q == 1 (+π/2): exp(-i π/4 P) = (I - i P)/√2.
        // q == 3 (-π/2): exp(+i π/4 P) = (I + i P)/√2.
        // Conjugate P into Z on the last qubit of its support using local basis
        // changes + a CNOT ladder, apply S (for +π/2) or Sdg (for -π/2), then undo.
        let ops = pauli.ops();
        for &(qubit, p) in ops {
            match p {
                Pauli::X => self.apply_h(qubit),
                Pauli::Y => {
                    self.apply_sdg(qubit);
                    self.apply_h(qubit);
                }
                Pauli::Z | Pauli::I => {}
            }
        }
        for pair in ops.windows(2) {
            self.apply_cx(pair[0].0, pair[1].0);
        }
        let last = ops.last().expect("non-empty").0;
        if q == 1 {
            self.apply_s(last);
        } else {
            self.apply_sdg(last);
        }
        for pair in ops.windows(2).rev() {
            self.apply_cx(pair[0].0, pair[1].0);
        }
        for &(qubit, p) in ops {
            match p {
                Pauli::X => self.apply_h(qubit),
                Pauli::Y => {
                    self.apply_h(qubit);
                    self.apply_s(qubit);
                }
                Pauli::Z | Pauli::I => {}
            }
        }
    }

    /// Apply a single-qubit Clifford gate recognized from its 2×2 matrix.
    fn apply_clifford_matrix2(&mut self, m: &Matrix2, q: usize) -> Result<(), Error> {
        verify_unitary2(m)?;
        let x_img = conjugate_pauli_by_u(m, Pauli::X)?;
        let z_img = conjugate_pauli_by_u(m, Pauli::Z)?;
        // Determine the single-qubit Clifford from (X -> x_img, Z -> z_img).
        // Every single-qubit Clifford factors as Pauli * {I, S} * {I, H, H S, H Sdg}
        // or equivalently: first align Z-axis, then X-axis, then signs.
        // Here we directly apply the 64-wide symplectic update on column `q`!
        let (x_to_x, x_to_z, x_neg) = (x_img.x, x_img.z, x_img.phase == 2);
        let (z_to_x, z_to_z, z_neg) = (z_img.x, z_img.z, z_img.phase == 2);
        // Compute Y image = -i * (U X U†)(U Z U†) = i * (U Z U†)(U X U†)?
        // Better: Y = i X Z, so U Y U† = i (U X U†)(U Z U†).
        let y_img = mul_signed_pauli(
            SignedPauli {
                x: false,
                z: false,
                phase: 1,
            },
            mul_signed_pauli(x_img, z_img),
        );
        if y_img.phase != 0 && y_img.phase != 2 {
            return Err(Error::InvalidArgument(
                "single-qubit unitary is not a Clifford gate".into(),
            ));
        }
        let y_neg = y_img.phase == 2;
        let x_neg_mask = if x_neg { !0u64 } else { 0u64 };
        let z_neg_mask = if z_neg { !0u64 } else { 0u64 };
        let y_neg_mask = if y_neg { !0u64 } else { 0u64 };

        let xq = &mut self.x[q];
        let zq = &mut self.z[q];
        let r = &mut self.r;
        for w in 0..self.row_words {
            let ox = xq[w];
            let oz = zq[w];
            let only_x = ox & !oz;
            let only_z = !ox & oz;
            let both_y = ox & oz;
            r[w] ^= (only_x & x_neg_mask) | (only_z & z_neg_mask) | (both_y & y_neg_mask);
            let nx = (if x_to_x { ox } else { 0 }) ^ (if z_to_x { oz } else { 0 });
            let nz = (if x_to_z { ox } else { 0 }) ^ (if z_to_z { oz } else { 0 });
            xq[w] = nx;
            zq[w] = nz;
        }
        Ok(())
    }

    /// Apply a single [`Operation`], failing if it is not a Clifford operation.
    pub fn apply(&mut self, op: &Operation) -> Result<(), Error> {
        if !op.is_qubit_op() {
            return Err(Error::InvalidArgument(
                "StabilizerState requires qubit (d = 2) Clifford operations".into(),
            ));
        }
        op.validate(self.n_qubits)?;
        match op {
            Operation::Gate { gate, target } => self.apply_gate(gate, *target),
            Operation::Controlled {
                gate,
                control,
                target,
            } => self.apply_controlled(gate, *control, *target),
            Operation::Swap(a, b) => {
                self.apply_swap(*a, *b);
                Ok(())
            }
            Operation::PauliRotation { pauli, theta } => {
                if pauli.ops().is_empty() {
                    if !theta.is_finite() {
                        return Err(Error::InvalidArgument(
                            "PauliRotation angle must be finite".into(),
                        ));
                    }
                    return Ok(());
                }
                let qt = clifford_quarter_turns(*theta).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "non-Clifford PauliRotation angle {theta}; StabilizerState requires multiples of π/2"
                    ))
                })?;
                self.apply_clifford_pauli_rotation(pauli, qt);
                Ok(())
            }
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => match controls.as_slice() {
                [] => self.apply_gate(gate, *target),
                &[c] => self.apply_controlled(gate, c, *target),
                _ => Err(Error::InvalidArgument(
                    "multi-controlled gates with >= 2 controls are non-Clifford".into(),
                )),
            },
            Operation::ControlledSwap { controls, a, b } if controls.is_empty() => {
                self.apply_swap(*a, *b);
                Ok(())
            }
            Operation::Repeat { body, count } => {
                body.check_qubit_only("StabilizerState")?;
                body.check_unitary()?;
                if body.n_parameters() > 0 {
                    return Err(Error::InvalidArgument(format!(
                        "circuit has {} unbound parameters; call bind first",
                        body.n_parameters()
                    )));
                }
                if body.n_qubits() != self.n_qubits {
                    return Err(Error::QubitCountMismatch {
                        expected: self.n_qubits,
                        found: body.n_qubits(),
                    });
                }
                for _ in 0..*count {
                    for inner in body.ops() {
                        self.apply(inner)?;
                    }
                }
                Ok(())
            }
            _ => Err(Error::InvalidArgument(format!(
                "operation {op:?} is not supported by StabilizerState (Clifford gates only)"
            ))),
        }
    }

    fn apply_gate(&mut self, gate: &Gate, target: usize) -> Result<(), Error> {
        match *gate {
            Gate::H => {
                self.apply_h(target);
                Ok(())
            }
            Gate::X => {
                self.apply_x(target);
                Ok(())
            }
            Gate::Y => {
                self.apply_y(target);
                Ok(())
            }
            Gate::Z => {
                self.apply_z(target);
                Ok(())
            }
            Gate::S => {
                self.apply_s(target);
                Ok(())
            }
            Gate::Sdg => {
                self.apply_sdg(target);
                Ok(())
            }
            Gate::T | Gate::Tdg => Err(Error::InvalidArgument(
                "T / Tdg is a non-Clifford gate and cannot run on StabilizerState".into(),
            )),
            Gate::Rx(theta) => {
                let qt = clifford_quarter_turns(theta).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "non-Clifford Rx({theta}); StabilizerState requires multiples of π/2"
                    ))
                })?;
                match qt.rem_euclid(4) {
                    0 => {}
                    1 => self.apply_sx(target),
                    2 => self.apply_x(target),
                    3 => self.apply_sxdg(target),
                    _ => unreachable!(),
                }
                Ok(())
            }
            Gate::Ry(theta) => {
                let qt = clifford_quarter_turns(theta).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "non-Clifford Ry({theta}); StabilizerState requires multiples of π/2"
                    ))
                })?;
                match qt.rem_euclid(4) {
                    0 => {}
                    1 => {
                        // Ry(π/2): Z -> X, X -> -Z, Y -> Y (equivalent to H · Z).
                        self.apply_z(target);
                        self.apply_h(target);
                    }
                    2 => self.apply_y(target),
                    3 => {
                        // Ry(-π/2): Z -> -X, X -> Z, Y -> Y (equivalent to Z · H).
                        self.apply_h(target);
                        self.apply_z(target);
                    }
                    _ => unreachable!(),
                }
                Ok(())
            }
            Gate::Rz(theta) | Gate::Phase(theta) => {
                let qt = clifford_quarter_turns(theta).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "non-Clifford Z/Phase rotation ({theta}); StabilizerState requires multiples of π/2"
                    ))
                })?;
                match qt.rem_euclid(4) {
                    0 => {}
                    1 => self.apply_s(target),
                    2 => self.apply_z(target),
                    3 => self.apply_sdg(target),
                    _ => unreachable!(),
                }
                Ok(())
            }
            Gate::U { .. } | Gate::Unitary(_) => {
                self.apply_clifford_matrix2(&gate.matrix(), target)
            }
        }
    }

    fn apply_controlled(
        &mut self,
        gate: &Gate,
        control: usize,
        target: usize,
    ) -> Result<(), Error> {
        match *gate {
            Gate::X => {
                self.apply_cx(control, target);
                Ok(())
            }
            Gate::Y => {
                self.apply_cy(control, target);
                Ok(())
            }
            Gate::Z => {
                self.apply_cz(control, target);
                Ok(())
            }
            Gate::Phase(theta) => {
                // CPhase(0) = I, CPhase(π) = CZ; other angles are non-Clifford.
                let qt = clifford_quarter_turns(theta);
                match qt.map(|k| k.rem_euclid(4)) {
                    Some(0) => Ok(()),
                    Some(2) => {
                        self.apply_cz(control, target);
                        Ok(())
                    }
                    _ => Err(Error::InvalidArgument(format!(
                        "non-Clifford CPhase({theta}); only multiples of π are Clifford"
                    ))),
                }
            }
            _ => Err(Error::InvalidArgument(format!(
                "controlled {gate:?} is not a Clifford gate"
            ))),
        }
    }

    /// Run a unitary bound Clifford `circuit` in place.
    pub fn run(&mut self, circuit: &Circuit) -> Result<(), Error> {
        circuit.check_qubit_only("StabilizerState")?;
        circuit.check_unitary()?;
        if circuit.n_qubits() != self.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits,
                found: circuit.n_qubits(),
            });
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        for op in circuit.ops() {
            self.apply(op)?;
        }
        Ok(())
    }

    /// Multiply row `pivot` into every row whose bit is set in `mask` (bit-parallel
    /// across 64 rows per word). Every masked row must commute with `pivot`.
    fn rowmult_masked(&mut self, pivot: usize, mask: &[u64]) {
        const STACK_WORDS: usize = 32; // up to 1024 qubits with zero heap allocation
        let mut lo_stack = [0u64; STACK_WORDS];
        let mut hi_stack = [0u64; STACK_WORDS];
        let mut lo_heap;
        let mut hi_heap;
        let rw = self.row_words;
        let (lo, hi): (&mut [u64], &mut [u64]) = if rw <= STACK_WORDS {
            (&mut lo_stack[..rw], &mut hi_stack[..rw])
        } else {
            lo_heap = vec![0u64; rw];
            hi_heap = vec![0u64; rw];
            (&mut lo_heap[..rw], &mut hi_heap[..rw])
        };
        let mask = &mask[..rw];
        let pivot_r_mask = if Self::get_bit(&self.r, pivot) {
            !0u64
        } else {
            0u64
        };

        for j in 0..self.n_qubits {
            let px = Self::get_bit(&self.x[j], pivot);
            let pz = Self::get_bit(&self.z[j], pivot);
            if !px && !pz {
                continue;
            }
            let xj = &mut self.x[j][..rw];
            let zj = &mut self.z[j][..rw];
            match (px, pz) {
                (true, false) => {
                    for w in 0..rw {
                        let m = mask[w];
                        if m == 0 {
                            continue;
                        }
                        let tx = xj[w];
                        let tz = zj[w];
                        let pos = tz & tx & m;
                        let neg = tz & !tx & m;
                        hi[w] ^= lo[w] & pos;
                        lo[w] ^= pos;
                        lo[w] ^= neg;
                        hi[w] ^= lo[w] & neg;
                        xj[w] = tx ^ m;
                    }
                }
                (false, true) => {
                    for w in 0..rw {
                        let m = mask[w];
                        if m == 0 {
                            continue;
                        }
                        let tx = xj[w];
                        let tz = zj[w];
                        let pos = tx & !tz & m;
                        let neg = tx & tz & m;
                        hi[w] ^= lo[w] & pos;
                        lo[w] ^= pos;
                        lo[w] ^= neg;
                        hi[w] ^= lo[w] & neg;
                        zj[w] = tz ^ m;
                    }
                }
                (true, true) => {
                    for w in 0..rw {
                        let m = mask[w];
                        if m == 0 {
                            continue;
                        }
                        let tx = xj[w];
                        let tz = zj[w];
                        let pos = !tx & tz & m;
                        let neg = tx & !tz & m;
                        hi[w] ^= lo[w] & pos;
                        lo[w] ^= pos;
                        lo[w] ^= neg;
                        hi[w] ^= lo[w] & neg;
                        xj[w] = tx ^ m;
                        zj[w] = tz ^ m;
                    }
                }
                (false, false) => unreachable!(),
            }
        }

        let r = &mut self.r[..rw];
        for w in 0..rw {
            debug_assert_eq!(lo[w] & mask[w], 0, "rowmult_masked requires commuting rows");
            r[w] ^= (pivot_r_mask ^ hi[w]) & mask[w];
        }
    }

    /// Find the first stabilizer row `p` in `n..2n` with `x[q][p] == 1`, if any.
    fn find_anticommuting_stabilizer(&self, q: usize) -> Option<usize> {
        let n = self.n_qubits;
        let xq = &self.x[q];
        let start_word = n / 64;
        let start_bit = n % 64;
        for (w, &word_raw) in xq.iter().enumerate().skip(start_word) {
            let mut word = word_raw;
            if w == start_word {
                word &= !0u64 << start_bit;
            }
            let end_row = (w + 1) * 64;
            if end_row > 2 * n {
                let valid = 2 * n - w * 64;
                word &= (1u64 << valid) - 1;
            }
            if word != 0 {
                return Some(w * 64 + word.trailing_zeros() as usize);
            }
        }
        None
    }

    /// Compute the sign bit (`false` => `+1`, `true` => `-1`) of the product
    /// of commuting stabilizer rows `n + i` for every destabilizer index `i`
    /// set in `destab_mask[0..n]`, using word-level bit scans.
    fn stabilizer_product_sign(&self, destab_mask: &[u64]) -> bool {
        let n = self.n_qubits;
        let mut selected: Vec<usize> = Vec::new();
        let n_destab_words = n.div_ceil(64);
        for (w, &raw) in destab_mask.iter().take(n_destab_words).enumerate() {
            let mut word = raw;
            if (w + 1) * 64 > n {
                word &= (1u64 << (n - w * 64)) - 1;
            }
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                selected.push(n + w * 64 + bit);
                word &= word - 1;
            }
        }
        if selected.is_empty() {
            return false;
        }
        let mut phase_mod4: u8 = 0;
        for &s in &selected {
            if Self::get_bit(&self.r, s) {
                phase_mod4 = (phase_mod4 + 2) & 3;
            }
        }
        // Build a bitmask of selected stabilizer rows to skip empty columns in O(words).
        let mut sel_mask = vec![0u64; self.row_words];
        for &s in &selected {
            Self::set_bit(&mut sel_mask, s, true);
        }
        for j in 0..n {
            let xj = &self.x[j];
            let zj = &self.z[j];
            let touches = (0..self.row_words).any(|w| ((xj[w] | zj[w]) & sel_mask[w]) != 0);
            if !touches {
                continue;
            }
            let (mut ax, mut az) = (false, false);
            for &s in &selected {
                let sx = Self::get_bit(xj, s);
                let sz = Self::get_bit(zj, s);
                if !sx && !sz {
                    continue;
                }
                phase_mod4 = (phase_mod4 + pauli_mul_phase(sx, sz, ax, az)) & 3;
                ax ^= sx;
                az ^= sz;
            }
        }
        debug_assert!(phase_mod4 == 0 || phase_mod4 == 2);
        phase_mod4 == 2
    }

    /// Compute the deterministic Z-measurement outcome on `qubit` (caller must
    /// ensure no stabilizer has `x[qubit] == 1`).
    fn deterministic_outcome(&self, qubit: usize) -> bool {
        // Z_q = ± ∏_{i ∈ 0..n : x[i, q] == 1} s_{i + n}.
        self.stabilizer_product_sign(&self.x[qubit])
    }

    /// Project a random measurement on `qubit` (with anticommuting stabilizer
    /// pivot `p`) onto `outcome`, returning the pre-collapse pivot stabilizer
    /// Pauli string `(x_vec, z_vec)` for Pauli-frame propagation.
    fn collapse_random(&mut self, qubit: usize, p: usize, outcome: bool) -> (Vec<bool>, Vec<bool>) {
        let n = self.n_qubits;
        // Save pre-collapse pivot stabilizer `old_s_p` before modifying row `p`.
        let mut old_x = Vec::with_capacity(n);
        let mut old_z = Vec::with_capacity(n);
        for j in 0..n {
            old_x.push(Self::get_bit(&self.x[j], p));
            old_z.push(Self::get_bit(&self.z[j], p));
        }

        // Mask every row i != p and i != p - n that has x[i, qubit] == 1.
        let mut mask = self.x[qubit].clone();
        // Zero out any trailing unused bits above 2*n.
        let rem = (2 * n) % 64;
        if rem != 0 && self.row_words > 0 {
            mask[self.row_words - 1] &= (1u64 << rem) - 1;
        }
        Self::set_bit(&mut mask, p, false);
        Self::set_bit(&mut mask, p - n, false);
        self.rowmult_masked(p, &mask);

        // Move old row `p` into its paired destabilizer `p - n`, and set row `p`
        // to `(-1)^outcome Z_qubit`.
        let d = p - n;
        let p_r = Self::get_bit(&self.r, p);
        Self::set_bit(&mut self.r, d, p_r);
        Self::set_bit(&mut self.r, p, outcome);
        for j in 0..n {
            Self::set_bit(&mut self.x[j], d, old_x[j]);
            Self::set_bit(&mut self.z[j], d, old_z[j]);
            Self::set_bit(&mut self.x[j], p, false);
            Self::set_bit(&mut self.z[j], p, j == qubit);
        }
        (old_x, old_z)
    }

    /// Measure `qubit` in the computational basis, collapsing the tableau in place.
    pub fn measure(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<bool, Error> {
        self.check_qubit(qubit)?;
        if let Some(p) = self.find_anticommuting_stabilizer(qubit) {
            let outcome: bool = rng.random();
            self.collapse_random(qubit, p, outcome);
            Ok(outcome)
        } else {
            Ok(self.deterministic_outcome(qubit))
        }
    }

    /// Measure `qubit`, forcing any random outcome to `false` and returning
    /// `(outcome, Option<(old_x, old_z)>)` where `Some(...)` indicates the
    /// measurement was random (used by the Pauli-frame sampler).
    pub(crate) fn measure_reference(
        &mut self,
        qubit: usize,
    ) -> Result<(bool, Option<PauliBits>), Error> {
        self.check_qubit(qubit)?;
        if let Some(p) = self.find_anticommuting_stabilizer(qubit) {
            let old = self.collapse_random(qubit, p, false);
            Ok((false, Some(old)))
        } else {
            Ok((self.deterministic_outcome(qubit), None))
        }
    }

    /// Reset `qubit` to `|0⟩`.
    pub fn reset(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<(), Error> {
        if self.measure(qubit, rng)? {
            self.apply_x(qubit);
        }
        Ok(())
    }

    /// Exact probability of measuring `1` on `qubit` (`0.0`, `0.5`, or `1.0`).
    pub fn probability_one(&self, qubit: usize) -> Result<f64, Error> {
        self.check_qubit(qubit)?;
        if self.find_anticommuting_stabilizer(qubit).is_some() {
            Ok(0.5)
        } else if self.deterministic_outcome(qubit) {
            Ok(1.0)
        } else {
            Ok(0.0)
        }
    }

    /// Exact expectation value `⟨ψ|P|ψ⟩` for a single Pauli string (`-1.0`,
    /// `0.0`, or `+1.0`).
    pub fn expectation_pauli(&self, pauli: &PauliString) -> Result<f64, Error> {
        if pauli.min_qubits() > self.n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit: pauli.min_qubits() - 1,
                n_qubits: self.n_qubits,
            });
        }
        if pauli.ops().is_empty() {
            return Ok(1.0);
        }
        let n = self.n_qubits;
        // Check if P anticommutes with any stabilizer s_i (row n + i):
        // parity of Σ_{q ∈ supp(P)} (x_P[q] & z_s[q]) ^ (z_P[q] & x_s[q]).
        let mut anticomm = vec![0u64; self.row_words];
        for &(q, p) in pauli.ops() {
            let px = matches!(p, Pauli::X | Pauli::Y);
            let pz = matches!(p, Pauli::Z | Pauli::Y);
            for (w, ac) in anticomm.iter_mut().enumerate() {
                if px {
                    *ac ^= self.z[q][w];
                }
                if pz {
                    *ac ^= self.x[q][w];
                }
            }
        }
        // If any stabilizer bit (rows n..2n) is set in `anticomm`, ⟨P⟩ = 0.
        let start_word = n / 64;
        let start_bit = n % 64;
        for (w, &raw) in anticomm.iter().enumerate().skip(start_word) {
            let mut word = raw;
            if w == start_word {
                word &= !0u64 << start_bit;
            }
            if (w + 1) * 64 > 2 * n {
                word &= (1u64 << (2 * n - w * 64)) - 1;
            }
            if word != 0 {
                return Ok(0.0);
            }
        }
        // Otherwise P = ± ∏_{i ∈ 0..n : d_i anticommutes with P} s_{i+n}.
        Ok(if self.stabilizer_product_sign(&anticomm) {
            -1.0
        } else {
            1.0
        })
    }

    /// Exact expectation value `⟨ψ|H|ψ⟩` for a [`PauliSum`].
    pub fn expectation(&self, observable: &PauliSum) -> Result<f64, Error> {
        let mut total = 0.0;
        for (coeff, string) in observable.terms() {
            total += coeff * self.expectation_pauli(string)?;
        }
        Ok(total)
    }

    /// Exact expectation values `⟨ψ|Hᵢ|ψ⟩` for every [`PauliSum`] in `observables`.
    pub fn expectations(&self, observables: &[PauliSum]) -> Result<Vec<f64>, Error> {
        observables
            .iter()
            .map(|obs| self.expectation(obs))
            .collect()
    }

    fn format_row(&self, row: usize) -> String {
        let mut s = String::with_capacity(self.n_qubits + 1);
        s.push(if Self::get_bit(&self.r, row) {
            '-'
        } else {
            '+'
        });
        // Qubit 0 is rightmost, matching ketrs Pauli label convention.
        for q in (0..self.n_qubits).rev() {
            let x = Self::get_bit(&self.x[q], row);
            let z = Self::get_bit(&self.z[q], row);
            s.push(match (x, z) {
                (false, false) => 'I',
                (true, false) => 'X',
                (false, true) => 'Z',
                (true, true) => 'Y',
            });
        }
        s
    }

    /// The `n` signed stabilizer generators (e.g. `["+XX", "+ZZ"]`), qubit 0 rightmost.
    pub fn stabilizers(&self) -> Vec<String> {
        (self.n_qubits..2 * self.n_qubits)
            .map(|row| self.format_row(row))
            .collect()
    }

    /// The `n` signed destabilizer generators, qubit 0 rightmost.
    pub fn destabilizers(&self) -> Vec<String> {
        (0..self.n_qubits).map(|row| self.format_row(row)).collect()
    }

    /// Convert this stabilizer state into an exact [`Statevector`] (up to
    /// global phase). Fails for `n_qubits > 24`.
    pub fn to_statevector(&self) -> Result<Statevector, Error> {
        let n = self.n_qubits;
        if n > 24 {
            return Err(Error::InvalidArgument(format!(
                "to_statevector supports at most 24 qubits, got {n}"
            )));
        }
        if n == 0 {
            return Ok(Statevector::zero(0));
        }

        // Extract the `n` stabilizer rows as dense (x, z, r) rows and row-reduce
        // the X block to find independent X-pivots and pure-Z constraints.
        let mut rx: Vec<Vec<bool>> = (n..2 * n)
            .map(|row| (0..n).map(|q| Self::get_bit(&self.x[q], row)).collect())
            .collect();
        let mut rz: Vec<Vec<bool>> = (n..2 * n)
            .map(|row| (0..n).map(|q| Self::get_bit(&self.z[q], row)).collect())
            .collect();
        let mut rr: Vec<bool> = (n..2 * n).map(|row| Self::get_bit(&self.r, row)).collect();

        let mul_rows = |dst: usize,
                        src: usize,
                        rx: &mut [Vec<bool>],
                        rz: &mut [Vec<bool>],
                        rr: &mut [bool]| {
            let mut phase_mod4: u8 = if rr[src] { 2 } else { 0 };
            if rr[dst] {
                phase_mod4 = (phase_mod4 + 2) & 3;
            }
            for j in 0..n {
                let (sx, sz) = (rx[src][j], rz[src][j]);
                let (dx, dz) = (rx[dst][j], rz[dst][j]);
                phase_mod4 = (phase_mod4 + pauli_mul_phase(sx, sz, dx, dz)) & 3;
                rx[dst][j] = dx ^ sx;
                rz[dst][j] = dz ^ sz;
            }
            debug_assert!(phase_mod4 == 0 || phase_mod4 == 2);
            rr[dst] = phase_mod4 == 2;
        };

        let mut rank = 0usize;
        for col in 0..n {
            if let Some(piv) = (rank..n).find(|&row| rx[row][col]) {
                rx.swap(rank, piv);
                rz.swap(rank, piv);
                rr.swap(rank, piv);
                for row in 0..n {
                    if row != rank && rx[row][col] {
                        mul_rows(row, rank, &mut rx, &mut rz, &mut rr);
                    }
                }
                rank += 1;
            }
        }

        // Rows `rank..n` are pure Z stabilizers `(-1)^{rr[i]} Z^{rz[i]}`.
        // Row-reduce their Z part to solve `rz[i] · x = rr[i] (mod 2)` for a seed basis state `x0`.
        let mut z_rank = rank;
        let mut z_pivots: Vec<(usize, usize)> = Vec::new();
        for col in 0..n {
            if let Some(piv) = (z_rank..n).find(|&row| rz[row][col]) {
                rz.swap(z_rank, piv);
                rr.swap(z_rank, piv);
                for row in rank..n {
                    if row != z_rank && rz[row][col] {
                        for j in 0..n {
                            rz[row][j] ^= rz[z_rank][j];
                        }
                        rr[row] ^= rr[z_rank];
                    }
                }
                z_pivots.push((z_rank, col));
                z_rank += 1;
            }
        }
        let mut x0 = 0usize;
        for &(row, col) in &z_pivots {
            if rr[row] {
                x0 |= 1usize << col;
            }
        }

        // Start from |x0⟩ and apply `(I + s_i) / √2` for each X-pivot stabilizer `0..rank`.
        let dim = 1usize << n;
        let mut amps = vec![C64::new(0.0, 0.0); dim];
        amps[x0] = C64::new(1.0, 0.0);
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

        for i in 0..rank {
            let mut x_mask = 0usize;
            let mut z_mask = 0usize;
            let mut n_y = 0usize;
            for j in 0..n {
                if rx[i][j] {
                    x_mask |= 1usize << j;
                }
                if rz[i][j] {
                    z_mask |= 1usize << j;
                }
                if rx[i][j] && rz[i][j] {
                    n_y += 1;
                }
            }
            let y_phase = [
                C64::new(1.0, 0.0),
                C64::new(0.0, 1.0),
                C64::new(-1.0, 0.0),
                C64::new(0.0, -1.0),
            ][n_y % 4];
            let base_sign = if rr[i] { -y_phase } else { y_phase };
            let zero = C64::new(0.0, 0.0);

            for a in 0..dim {
                let b = a ^ x_mask;
                if a >= b {
                    continue;
                }
                let (va, vb) = (amps[a], amps[b]);
                if va == zero && vb == zero {
                    continue;
                }
                let sign_a = if (a & z_mask).count_ones() % 2 == 1 {
                    -base_sign
                } else {
                    base_sign
                };
                let sign_b = if (b & z_mask).count_ones() % 2 == 1 {
                    -base_sign
                } else {
                    base_sign
                };
                amps[a] = (va + vb * sign_b) * inv_sqrt2;
                amps[b] = (vb + va * sign_a) * inv_sqrt2;
            }
        }
        Statevector::from_amplitudes(amps)
    }

    /// Draw `shots` computational-basis bitstring samples (`u64`, qubit 0 LSB)
    /// without mutating this state. Requires `n_qubits <= 64`.
    pub fn sample(&self, shots: usize, rng: &mut impl Rng) -> Result<Vec<u64>, Error> {
        if self.n_qubits > 64 {
            return Err(Error::InvalidArgument(format!(
                "sample packs basis indices into u64 and requires at most 64 qubits, got {}",
                self.n_qubits
            )));
        }
        let qubits: Vec<usize> = (0..self.n_qubits).collect();
        self.sample_qubits_readonly(shots, &qubits, rng)
    }

    /// Sample `qubits` from `self` `shots` times (packing `qubits[k]` into bit `k`).
    pub(crate) fn sample_qubits_readonly<R: Rng>(
        &self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        if qubits.len() > 64 {
            return Err(Error::InvalidArgument(format!(
                "sample_qubits packs at most 64 qubits into u64, got {}",
                qubits.len()
            )));
        }
        let mut out = Vec::with_capacity(shots);
        if shots == 0 {
            return Ok(out);
        }
        // Single reference collapse + 64-shot Pauli-frame sampling!
        let mut ref_state = self.clone();
        let mut ref_outcomes = Vec::with_capacity(qubits.len());
        let mut random_flips: Vec<(usize, Vec<bool>, Vec<bool>)> = Vec::new();
        for (k, &q) in qubits.iter().enumerate() {
            let (bit, rand_op) = ref_state.measure_reference(q)?;
            ref_outcomes.push(bit);
            if let Some((ox, oz)) = rand_op {
                random_flips.push((k, ox, oz));
            }
        }
        let mut ref_packed = 0u64;
        for (k, &bit) in ref_outcomes.iter().enumerate() {
            if bit {
                ref_packed |= 1u64 << k;
            }
        }
        if random_flips.is_empty() {
            out.resize(shots, ref_packed);
            return Ok(out);
        }
        // Propagate 64 shots at a time through the recorded random flips.
        let mut remaining = shots;
        let mut fx = vec![0u64; self.n_qubits];
        while remaining > 0 {
            let chunk = remaining.min(64);
            fx.fill(0);
            let mut meas_words = vec![0u64; qubits.len()];
            let mut rf_idx = 0usize;
            for (k, &q) in qubits.iter().enumerate() {
                if rf_idx < random_flips.len() && random_flips[rf_idx].0 == k {
                    let rbits: u64 = rng.random();
                    let (_, ref ox, _) = random_flips[rf_idx];
                    for (j, &has_x) in ox.iter().enumerate() {
                        if has_x {
                            fx[j] ^= rbits;
                        }
                    }
                    rf_idx += 1;
                }
                let base_mask = if ref_outcomes[k] { !0u64 } else { 0u64 };
                meas_words[k] = base_mask ^ fx[q];
            }
            for s in 0..chunk {
                let mut val = 0u64;
                for (k, &mw) in meas_words.iter().enumerate() {
                    if (mw >> s) & 1 != 0 {
                        val |= 1u64 << k;
                    }
                }
                out.push(val);
            }
            remaining -= chunk;
        }
        Ok(out)
    }

    /// Run `circuit` (which may include measurements, resets, and classical
    /// control flow) following one random history. Returns the classical bits.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        circuit.check_qubit_only("StabilizerState")?;
        trajectory::run_trajectory(self, circuit, rng)
    }

    /// Run `circuit` with Pauli `noise` following one random history.
    pub fn run_noisy_trajectory(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        circuit.check_qubit_only("StabilizerState")?;
        noise.check()?;
        let prepared = frame::PreparedPauliNoise::new(noise)?;
        let mut noisy = NoisyStabilizer {
            state: std::mem::replace(self, StabilizerState::zero(0)),
            noise: prepared,
        };
        let res = trajectory::run_trajectory(&mut noisy, circuit, rng);
        *self = noisy.state;
        res
    }

    /// Run `circuit` from this state `shots` times, counting final classical
    /// bit outcomes (classical bit 0 least significant).
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<u64, usize>, Error> {
        circuit.check_qubit_only("StabilizerState")?;
        if frame::is_static_clifford_circuit(circuit) {
            return frame::sample_pauli_frame(self, circuit, None, shots, rng);
        }
        trajectory::sample_circuit(self, circuit, shots, rng)
    }

    /// As [`sample_circuit`](Self::sample_circuit), returning bitstring keys
    /// (bit 0 rightmost) for any number of classical bits.
    pub fn sample_circuit_counts(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        circuit.check_qubit_only("StabilizerState")?;
        if frame::is_static_clifford_circuit(circuit) {
            return frame::sample_pauli_frame_counts(self, circuit, None, shots, rng);
        }
        trajectory::sample_circuit_counts(self, circuit, shots, rng)
    }

    /// Run `circuit` from this state `shots` times with Pauli `noise`,
    /// dispatching static circuits through the 256-shot SIMD Pauli-frame
    /// sampler and dynamic circuits through noisy trajectories.
    pub fn sample_noisy(
        &self,
        circuit: &Circuit,
        noise: &NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<u64, usize>, Error> {
        circuit.check_qubit_only("StabilizerState")?;
        noise.check()?;
        let prepared = frame::PreparedPauliNoise::new(noise)?;
        if frame::is_static_clifford_circuit(circuit) {
            return frame::sample_pauli_frame(self, circuit, Some(&prepared), shots, rng);
        }
        let noisy = NoisyStabilizer {
            state: self.clone(),
            noise: prepared,
        };
        trajectory::sample_circuit(&noisy, circuit, shots, rng)
    }

    /// As [`sample_noisy`](Self::sample_noisy), returning bitstring keys
    /// (bit 0 rightmost) for any number of classical bits.
    pub fn sample_noisy_counts(
        &self,
        circuit: &Circuit,
        noise: &NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        circuit.check_qubit_only("StabilizerState")?;
        noise.check()?;
        let prepared = frame::PreparedPauliNoise::new(noise)?;
        if frame::is_static_clifford_circuit(circuit) {
            return frame::sample_pauli_frame_counts(self, circuit, Some(&prepared), shots, rng);
        }
        let noisy = NoisyStabilizer {
            state: self.clone(),
            noise: prepared,
        };
        trajectory::sample_circuit_counts(&noisy, circuit, shots, rng)
    }
}

impl Trajectory for StabilizerState {
    fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    fn state_bytes(&self) -> usize {
        (2 * self.n_qubits + 1) * self.row_words * std::mem::size_of::<u64>()
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.run(gates)
    }

    fn flip_qubit(&mut self, qubit: usize) -> Result<(), Error> {
        self.check_qubit(qubit)?;
        self.apply_x(qubit);
        Ok(())
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        Ok((self.probability_one(qubit)?, 1.0))
    }

    fn collapse(
        &mut self,
        qubit: usize,
        outcome: bool,
        (one, _total): (f64, f64),
    ) -> Result<(), Error> {
        self.check_qubit(qubit)?;
        if let Some(p) = self.find_anticommuting_stabilizer(qubit) {
            self.collapse_random(qubit, p, outcome);
            Ok(())
        } else {
            let det = one > 0.5;
            if det != outcome {
                return Err(Error::InvalidArgument(
                    "cannot collapse stabilizer state onto zero-probability outcome".into(),
                ));
            }
            Ok(())
        }
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        self.sample_qubits_readonly(shots, qubits, rng)
    }
}

/// Stabilizer state wrapped with Pauli noise for dynamic-circuit trajectories.
#[derive(Clone)]
struct NoisyStabilizer {
    state: StabilizerState,
    noise: frame::PreparedPauliNoise,
}

impl Trajectory for NoisyStabilizer {
    const DETERMINISTIC: bool = false;

    fn n_qubits(&self) -> usize {
        self.state.n_qubits()
    }

    fn state_bytes(&self) -> usize {
        self.state.state_bytes()
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.state.run(gates)
    }

    fn run_gates_in<R: Rng>(&mut self, gates: &Circuit, rng: &mut R) -> Result<(), Error> {
        gates.check_qubit_only("StabilizerState")?;
        gates.check_unitary()?;
        if gates.n_qubits() != self.state.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.state.n_qubits,
                found: gates.n_qubits(),
            });
        }
        if gates.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                gates.n_parameters()
            )));
        }
        for op in gates.ops() {
            if let Operation::Repeat { body, count } = op {
                for _ in 0..*count {
                    self.run_gates_in(body, rng)?;
                }
                continue;
            }
            self.state.apply(op)?;
            self.noise.apply_after_op(&mut self.state, op, rng);
        }
        Ok(())
    }

    fn flip_qubit(&mut self, qubit: usize) -> Result<(), Error> {
        self.state.flip_qubit(qubit)
    }

    fn record<R: Rng>(&self, outcome: bool, rng: &mut R) -> bool {
        if let Some([p01, p10]) = self.noise.readout {
            let flip = if outcome { p10 } else { p01 };
            outcome ^ (rng.random::<f64>() < flip)
        } else {
            outcome
        }
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.state.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        self.state.qubit_weights(qubit)
    }

    fn collapse(&mut self, qubit: usize, outcome: bool, weights: (f64, f64)) -> Result<(), Error> {
        self.state.collapse(qubit, outcome, weights)
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        self.state.sample_qubits_readonly(shots, qubits, rng)
    }
}

/// Borrow two distinct mutable elements from a slice.
#[inline]
fn borrow_two_mut<T>(slice: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    assert_ne!(a, b);
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        (&mut left[a], &mut right[0])
    } else {
        let (left, right) = slice.split_at_mut(a);
        (&mut right[0], &mut left[b])
    }
}

/// Phase exponent (mod 4) of multiplying single-qubit Pauli `(ax, az)` on the
/// left of `(bx, bz)`: `P_a * P_b = i^phase * P_{a^b}`.
#[inline]
fn pauli_mul_phase(ax: bool, az: bool, bx: bool, bz: bool) -> u8 {
    match (ax, az, bx, bz) {
        (true, false, true, true) => 1,  // X Y = +i Z
        (true, false, false, true) => 3, // X Z = -i Y
        (false, true, true, false) => 1, // Z X = +i Y
        (false, true, true, true) => 3,  // Z Y = -i X
        (true, true, false, true) => 1,  // Y Z = +i X
        (true, true, true, false) => 3,  // Y X = -i Z
        _ => 0,
    }
}

fn mul_signed_pauli(a: SignedPauli, b: SignedPauli) -> SignedPauli {
    let extra = pauli_mul_phase(a.x, a.z, b.x, b.z);
    SignedPauli {
        x: a.x ^ b.x,
        z: a.z ^ b.z,
        phase: (a.phase + b.phase + extra) & 3,
    }
}

/// If `theta` is an integer multiple of `π/2` within `CLIFFORD_TOL`, return `k mod 4`.
pub(crate) fn clifford_quarter_turns(theta: f64) -> Option<i64> {
    if !theta.is_finite() || theta.abs() > (1i64 << 50) as f64 {
        return None;
    }
    let reduced = theta.rem_euclid(TAU);
    let q = (reduced / FRAC_PI_2).round();
    if (reduced - q * FRAC_PI_2).abs() <= CLIFFORD_TOL {
        Some((q as i64).rem_euclid(4))
    } else {
        None
    }
}

/// Verify that a 2×2 matrix `u` is unitary (`u u† = I`) within `CLIFFORD_TOL`.
pub(crate) fn verify_unitary2(u: &Matrix2) -> Result<(), Error> {
    let udag = crate::gate::adjoint(u);
    for (r, row) in u.iter().enumerate() {
        for c in 0..2 {
            let entry = row[0] * udag[0][c] + row[1] * udag[1][c];
            let want = if r == c {
                C64::new(1.0, 0.0)
            } else {
                C64::new(0.0, 0.0)
            };
            if (entry - want).norm() > CLIFFORD_TOL {
                return Err(Error::InvalidArgument(
                    "single-qubit matrix is not unitary (cannot be a Clifford gate)".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Compute `U P U†` for a non-identity Pauli `p` and verify it equals `±Q` for
/// some non-identity single-qubit Pauli `Q`.
fn conjugate_pauli_by_u(u: &Matrix2, p: Pauli) -> Result<SignedPauli, Error> {
    let pm: Matrix2 = match p {
        Pauli::I => [
            [C64::new(1.0, 0.0), C64::new(0.0, 0.0)],
            [C64::new(0.0, 0.0), C64::new(1.0, 0.0)],
        ],
        Pauli::X => Gate::X.matrix(),
        Pauli::Y => Gate::Y.matrix(),
        Pauli::Z => Gate::Z.matrix(),
    };
    let udag = crate::gate::adjoint(u);
    let mul = |a: &Matrix2, b: &Matrix2| -> Matrix2 {
        std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c]))
    };
    let conj = mul(&mul(u, &pm), &udag);
    let candidates = [
        (true, false, Pauli::X),
        (true, true, Pauli::Y),
        (false, true, Pauli::Z),
    ];
    for (x, z, cand) in candidates {
        let cm = match cand {
            Pauli::X => Gate::X.matrix(),
            Pauli::Y => Gate::Y.matrix(),
            Pauli::Z => Gate::Z.matrix(),
            Pauli::I => unreachable!(),
        };
        for (phase, sign) in [(0u8, 1.0), (2u8, -1.0)] {
            let ok = (0..2)
                .all(|r| (0..2).all(|c| (conj[r][c] - cm[r][c] * sign).norm() <= CLIFFORD_TOL));
            if ok {
                return Ok(SignedPauli { x, z, phase });
            }
        }
    }
    Err(Error::InvalidArgument(
        "single-qubit unitary is not a Clifford gate".into(),
    ))
}
