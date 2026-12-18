//! Matrix product state (MPS) simulation.
//!
//! The state is a chain of tensors `A[q]` of shape `(χ_left, 2, χ_right)`,
//! one per qubit, with amplitudes `ψ(b₀ … bₙ₋₁) = A[0][b₀] ⋯ A[n−1][bₙ₋₁]`.
//! Memory and time grow with the bond dimension χ rather than `2ⁿ`, so
//! weakly entangled states of hundreds of qubits are cheap, and capping χ
//! trades accuracy for speed in a controlled way.
//!
//! The chain is kept in mixed canonical form around an orthogonality centre:
//! tensors to its left are left-orthonormal and to its right
//! right-orthonormal. A two-qubit gate on neighbours moves the centre there
//! by QR steps, contracts both tensors with the gate, and splits them again
//! by SVD, keeping at most `max_bond` singular values and dropping any whose
//! discarded weight is below `cutoff`. Gates on distant qubits are routed
//! with swaps, and Pauli rotations on more than two qubits are decomposed
//! exactly. Running a Trotter circuit is therefore TEBD; circuits are fused
//! first, so each neighbouring pair costs one SVD per layer, and gates on
//! disjoint bonds run in parallel, in Hastings' form of TEBD.

mod blocks;
mod charges;
mod dmrg;
mod effective;
mod envs;
mod expand;
#[cfg(feature = "gpu")]
mod gpu;
mod gradient;
mod layers;
pub(crate) mod linalg;
mod measure;
mod mpo;
mod periodic;
pub mod qudit;
mod symmetric;
mod symmetric_expand;
mod tdvp;

use linalg::{matmul, thin_qr, thin_svd};

pub use charges::Charge;
pub use dmrg::{DmrgOptions, DmrgResult};
pub use periodic::PeriodicMps;
pub use qudit::{
    LocalChain, QuditDmrgOptions, QuditDmrgResult, QuditMpo, QuditMpoDenseSite, QuditMpoEntry,
    QuditMpoRealSite, QuditMps, QuditMpsRealSite, QuditMpsSite, QuditStatevector, QuditTdvpOptions,
    QuditTdvpStepOptions,
};
pub use symmetric::MAX_CHARGE_LEAK;

use crate::circuit::{Circuit, Operation};
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::{Pauli, PauliString, PauliSum};
use crate::statevector::shots::pack;
use crate::trajectory::{self, Trajectory};
use crate::util::splitmix64;
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;
use rand::Rng;
use std::collections::BTreeMap;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// The smallest probability [`Mps::project`] renormalises: below it the
/// outcome is numerically impossible.
pub const MIN_PROJECTION: f64 = 1e-12;

/// Which side of a split takes the singular values (and the centre).
#[derive(Clone, Copy)]
enum Absorb {
    Left,
    Right,
}

/// Batched multi-observable expectation values and parameter gradients:
/// `(values[batch][observable], gradients[batch][observable][param])`.
pub type ExpectationsGradientBatch = (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>);

/// Truncation settings for [`Mps`].
#[derive(Clone, Copy, Debug)]
pub struct MpsOptions {
    /// Most singular values kept on any bond.
    pub max_bond: usize,
    /// Singular values are dropped while the discarded weight
    /// `Σ s²_dropped / Σ s²` stays at most this.
    pub cutoff: f64,
}

impl Default for MpsOptions {
    fn default() -> Self {
        MpsOptions {
            max_bond: 64,
            cutoff: 1e-14,
        }
    }
}

/// One site tensor, stored row-major as `data[(l·2 + p)·right + r]`.
#[derive(Clone, Debug)]
struct Tensor {
    left: usize,
    right: usize,
    data: Vec<C64>,
}

impl Tensor {
    /// The tensor as a `(left·2) × right` matrix.
    fn as_left_matrix(&self) -> MatRef<'_, C64> {
        MatRef::from_row_major_slice(&self.data, self.left * 2, self.right)
    }

    /// The tensor as a `left × (2·right)` matrix.
    fn as_right_matrix(&self) -> MatRef<'_, C64> {
        MatRef::from_row_major_slice(&self.data, self.left, 2 * self.right)
    }

    /// The contiguous slice of length `right` for left bond index `l` and
    /// physical state `p`.
    #[inline]
    fn row_slice(&self, l: usize, p: usize) -> &[C64] {
        &self.data[(2 * l + p) * self.right..][..self.right]
    }

    /// Mutable slice of length `right` for left bond index `l` and physical
    /// state `p`.
    #[inline]
    fn row_slice_mut(&mut self, l: usize, p: usize) -> &mut [C64] {
        let start = (2 * l + p) * self.right;
        &mut self.data[start..start + self.right]
    }

    /// Single tensor entry `(l, p, r)`.
    #[inline]
    fn entry(&self, l: usize, p: usize, r: usize) -> C64 {
        self.data[(2 * l + p) * self.right + r]
    }

    fn from_matrix(m: MatRef<'_, C64>, left: usize, right: usize) -> Tensor {
        debug_assert_eq!(m.nrows() * m.ncols(), left * 2 * right);
        let mut data = Vec::with_capacity(m.nrows() * m.ncols());
        for i in 0..m.nrows() {
            for j in 0..m.ncols() {
                data.push(m[(i, j)]);
            }
        }
        Tensor { left, right, data }
    }

    fn from_adjoint_matrix(m: MatRef<'_, C64>, left: usize, right: usize) -> Tensor {
        debug_assert_eq!(m.nrows() * m.ncols(), left * 2 * right);
        let (rows, cols) = (m.ncols(), m.nrows());
        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(m[(j, i)].conj());
            }
        }
        Tensor { left, right, data }
    }
}

/// A pure state of `n` qubits as a matrix product state.
#[derive(Clone, Debug)]
pub struct Mps {
    tensors: Vec<Tensor>,
    /// The orthogonality centre.
    center: usize,
    options: MpsOptions,
    /// Total discarded weight from truncations so far: roughly the lost
    /// fidelity, `1 − |⟨ψ_exact|ψ⟩|²`, while it is small.
    truncation_error: f64,
    /// The charges and bond sectors of a symmetric MPS.
    symmetry: Option<symmetric::Symmetry>,
    /// The GPU that runs TDVP and DMRG sweeps, if any.
    #[cfg(feature = "gpu")]
    gpu: Option<GpuHandle>,
}

/// A GPU context held by an [`Mps`].
#[cfg(feature = "gpu")]
#[derive(Clone)]
pub(super) struct GpuHandle(pub(super) std::sync::Arc<crate::gpu::GpuContext>);

#[cfg(feature = "gpu")]
impl std::fmt::Debug for GpuHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("GpuHandle")
            .field(&self.0.device_name())
            .finish()
    }
}

impl Mps {
    /// The all-zero state on `n_qubits` qubits.
    pub fn zero(n_qubits: usize, options: MpsOptions) -> Self {
        Self::basis(n_qubits, &vec![false; n_qubits], options)
    }

    /// The product state with qubit `q` in `|bits[q]⟩`.
    pub fn basis(n_qubits: usize, bits: &[bool], options: MpsOptions) -> Self {
        assert_eq!(bits.len(), n_qubits, "one bit per qubit");
        assert!(n_qubits > 0, "an MPS needs at least one qubit");
        assert!(options.max_bond > 0, "max_bond must be at least 1");
        let tensors = bits
            .iter()
            .map(|&b| Tensor {
                left: 1,
                right: 1,
                data: if b { vec![ZERO, ONE] } else { vec![ONE, ZERO] },
            })
            .collect();
        Mps {
            tensors,
            center: 0,
            options,
            truncation_error: 0.0,
            symmetry: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// A random normalised MPS with bonds of up to `bond` (capped by what
    /// the qubits can support), in canonical form. A generic starting point
    /// for [`dmrg`](Self::dmrg).
    pub fn random(n_qubits: usize, bond: usize, seed: u64, options: MpsOptions) -> Self {
        assert!(n_qubits > 0 && bond > 0, "need at least one qubit and bond");
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut uniform = move || {
            let z = splitmix64(state);
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };
        // Bond q (between q and q+1) can't exceed 2^min(q+1, n-q-1).
        let cap = |q: usize| -> usize {
            let side = (q + 1).min(n_qubits - q - 1).min(30);
            bond.min(1 << side)
        };
        let tensors = (0..n_qubits)
            .map(|q| {
                let left = if q == 0 { 1 } else { cap(q - 1) };
                let right = if q + 1 == n_qubits { 1 } else { cap(q) };
                let data = (0..left * 2 * right)
                    .map(|_| C64::new(uniform(), uniform()))
                    .collect();
                Tensor { left, right, data }
            })
            .collect();
        let mut mps = Mps {
            tensors,
            center: n_qubits - 1,
            options,
            truncation_error: 0.0,
            symmetry: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        };
        mps.move_center(0);
        let norm = mps.norm_sqr().sqrt();
        if norm > 0.0 {
            mps.tensors[0].data.iter_mut().for_each(|a| *a /= norm);
        }
        mps
    }

    /// Run `circuit` on `|0…0⟩`.
    pub fn from_circuit(circuit: &Circuit, options: MpsOptions) -> Result<Self, Error> {
        let mut mps = Self::zero(circuit.n_qubits(), options);
        mps.run(circuit)?;
        Ok(mps)
    }

    fn raw_tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    fn from_raw_tensors(tensors: Vec<Tensor>, options: MpsOptions) -> Self {
        let n = tensors.len();
        Mps {
            tensors,
            center: n - 1,
            options,
            truncation_error: 0.0,
            symmetry: None,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.tensors.len()
    }

    /// The truncation settings.
    pub fn options(&self) -> MpsOptions {
        self.options
    }

    /// Change the truncation settings for later gates.
    pub fn set_options(&mut self, options: MpsOptions) {
        assert!(options.max_bond > 0, "max_bond must be at least 1");
        self.options = options;
    }

    /// Run [`tdvp`](Self::tdvp) and [`dmrg`](Self::dmrg) on `gpu`, or on
    /// the CPU with `None` (the default).
    ///
    /// The sweeps keep their environments in GPU memory and apply the
    /// effective Hamiltonians there, with the Krylov and Lanczos
    /// recurrences, which is nearly all of their work; the tensors, SVDs and
    /// subspace expansion stay on the CPU, so results agree with the CPU's
    /// up to rounding. It pays from bond dimensions of a few tens upwards.
    /// Fails if the GPU lacks 64-bit floats or buffer device addresses
    /// ([`GpuContext::supports_mps`](crate::gpu::GpuContext::supports_mps)).
    /// Clones share the GPU.
    ///
    /// GPU memory: a sweep keeps about one environment per site (it frees
    /// those it has moved past), each `D χ² × 16` bytes for MPO bond
    /// dimension `D` and bond dimension `χ`, so up to `16 n D χ²` bytes at
    /// full bonds. With 402 qubits, `D ≈ 30` and `χ = 256` that is about
    /// 13 GB; a long-range MPO with `D ≈ 100` needs over three times as
    /// much. A GPU used by this process alone may be overcommitted (the
    /// driver moves idle buffers to system memory, slowly); with other
    /// processes on it, an allocation past the driver's budget fails with
    /// an error rather than losing the device in every process.
    ///
    /// An MPS with charges (see [`with_charges`](Self::with_charges)) keeps
    /// its block-sparse environments on the GPU too, with every block
    /// product of a contraction in one dispatch. Its blocks are small, so
    /// the GPU only pays from large bonds: on an RX 9060 XT, with a lattice
    /// gauge theory's 49 or 101 charges, it matched six CPU threads at bond
    /// dimension 256 (194 qubits; 1.3× faster with 402) and was 1.6× faster
    /// at 512, but 2× slower at 64 to 128, where each Krylov step is a few
    /// tens of microseconds of GPU work.
    #[cfg(feature = "gpu")]
    pub fn set_gpu(
        &mut self,
        gpu: Option<std::sync::Arc<crate::gpu::GpuContext>>,
    ) -> Result<(), Error> {
        if let Some(ctx) = &gpu
            && !ctx.supports_mps()
        {
            return Err(Error::Gpu(format!(
                "{} can't run MPS sweeps: they need 64-bit floats and buffer device addresses",
                ctx.device_name()
            )));
        }
        self.gpu = gpu.map(GpuHandle);
        Ok(())
    }

    /// The GPU set by [`set_gpu`](Self::set_gpu), if any.
    #[cfg(feature = "gpu")]
    pub fn gpu(&self) -> Option<&std::sync::Arc<crate::gpu::GpuContext>> {
        self.gpu.as_ref().map(|g| &g.0)
    }

    /// Bond dimension between each pair of neighbouring qubits.
    pub fn bond_dimensions(&self) -> Vec<usize> {
        self.tensors[..self.tensors.len() - 1]
            .iter()
            .map(|t| t.right)
            .collect()
    }

    /// Total discarded weight from truncation so far.
    pub fn truncation_error(&self) -> f64 {
        self.truncation_error
    }

    /// `⟨ψ|ψ⟩`, the squared norm of the centre tensor.
    pub fn norm_sqr(&self) -> f64 {
        self.tensors[self.center]
            .data
            .iter()
            .map(|a| a.norm_sqr())
            .sum()
    }

    /// Apply every operation in `circuit`, which must have the same width
    /// and no unbound parameters.
    pub fn run(&mut self, circuit: &Circuit) -> Result<(), Error> {
        self.require_dense("running gates")?;
        circuit.check_qubit_only("Mps")?;
        circuit.check_unitary()?;
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        if circuit.has_repeats() {
            let mut flat = Circuit::new(self.n_qubits());
            for op in circuit.ops() {
                match op {
                    Operation::Repeat { body, count } => {
                        if !flat.is_empty() {
                            self.run(&flat)?;
                            flat = Circuit::new(self.n_qubits());
                        }
                        if *count == 0 {
                            continue;
                        }
                        if !body.has_repeats() {
                            body.check_qubit_only("Mps")?;
                            body.check_unitary()?;
                            if body.n_qubits() != self.n_qubits() {
                                return Err(Error::QubitCountMismatch {
                                    expected: self.n_qubits(),
                                    found: body.n_qubits(),
                                });
                            }
                            if body.n_parameters() > 0 {
                                return Err(Error::InvalidArgument(format!(
                                    "circuit has {} unbound parameters; call bind first",
                                    body.n_parameters()
                                )));
                            }
                            let mut steps = Vec::new();
                            for inner in body.fused().ops() {
                                layers::steps(inner, &mut steps);
                            }
                            let body_phase = if body.global_phase() != 0.0 {
                                Some(C64::cis(body.global_phase()))
                            } else {
                                None
                            };
                            for _ in 0..*count {
                                self.run_layers(&steps);
                                if let Some(phase) = body_phase {
                                    self.tensors[self.center]
                                        .data
                                        .iter_mut()
                                        .for_each(|a| *a *= phase);
                                }
                            }
                        } else {
                            for _ in 0..*count {
                                self.run(body)?;
                            }
                        }
                    }
                    _ => {
                        flat.push(op.clone())?;
                    }
                }
            }
            if !flat.is_empty() {
                self.run(&flat)?;
            }
            if circuit.global_phase() != 0.0 {
                let phase = C64::cis(circuit.global_phase());
                self.tensors[self.center]
                    .data
                    .iter_mut()
                    .for_each(|a| *a *= phase);
            }
            return Ok(());
        }
        let mut steps = Vec::new();
        for op in circuit.fused().ops() {
            layers::steps(op, &mut steps);
        }
        self.run_layers(&steps);
        if circuit.global_phase() != 0.0 {
            let phase = C64::cis(circuit.global_phase());
            self.tensors[self.center]
                .data
                .iter_mut()
                .for_each(|a| *a *= phase);
        }
        Ok(())
    }

    /// Apply one operation.
    pub fn apply(&mut self, op: &Operation) -> Result<(), Error> {
        self.require_dense("applying gates")?;
        if let Operation::Repeat { body, count } = op {
            if *count == 0 {
                return Ok(());
            }
            if !body.has_repeats() {
                body.check_qubit_only("Mps")?;
                body.check_unitary()?;
                if body.n_qubits() != self.n_qubits() {
                    return Err(Error::QubitCountMismatch {
                        expected: self.n_qubits(),
                        found: body.n_qubits(),
                    });
                }
                if body.n_parameters() > 0 {
                    return Err(Error::InvalidArgument(format!(
                        "circuit has {} unbound parameters; call bind first",
                        body.n_parameters()
                    )));
                }
                let mut steps = Vec::new();
                for inner in body.fused().ops() {
                    layers::steps(inner, &mut steps);
                }
                let body_phase = if body.global_phase() != 0.0 {
                    Some(C64::cis(body.global_phase()))
                } else {
                    None
                };
                for _ in 0..*count {
                    self.run_layers(&steps);
                    if let Some(phase) = body_phase {
                        self.tensors[self.center]
                            .data
                            .iter_mut()
                            .for_each(|a| *a *= phase);
                    }
                }
            } else {
                for _ in 0..*count {
                    self.run(body)?;
                }
            }
            return Ok(());
        }
        if !op.is_qubit_op() {
            return Err(Error::InvalidArgument(
                "Mps requires qubit (d=2) operations; use QuditMps".into(),
            ));
        }
        op.validate(self.n_qubits())?;
        self.apply_unchecked(op);
        Ok(())
    }

    fn apply_unchecked(&mut self, op: &Operation) {
        let mut steps = Vec::new();
        layers::steps(op, &mut steps);
        for step in steps {
            match step {
                layers::Step::Site(q, m) => self.apply_1q(q, m),
                layers::Step::Bond(i, m) => self.apply_adjacent(i, &m),
            }
        }
    }

    /// Apply a single-qubit matrix. Unitary on the physical index, so the
    /// canonical form is unchanged.
    fn apply_1q(&mut self, q: usize, m: [[C64; 2]; 2]) {
        let t = &mut self.tensors[q];
        let r = t.right;
        for l in 0..t.left {
            for k in 0..r {
                let (i0, i1) = (2 * l * r + k, (2 * l + 1) * r + k);
                let (a0, a1) = (t.data[i0], t.data[i1]);
                t.data[i0] = m[0][0] * a0 + m[0][1] * a1;
                t.data[i1] = m[1][0] * a0 + m[1][1] * a1;
            }
        }
    }

    /// Apply `m` (bit 0 = site `i`, bit 1 = site `i+1`) to neighbouring sites
    /// by contraction and truncated SVD. Leaves the centre at `i + 1`.
    fn apply_adjacent(&mut self, i: usize, m: &[[C64; 4]; 4]) {
        self.move_center(i);
        let right = self.tensors[i + 1].right;
        let theta = matmul(
            self.tensors[i].as_left_matrix(),
            self.tensors[i + 1].as_right_matrix(),
        );
        let gated = layers::apply_bond_matrix(&theta, m, right);
        self.split(i, gated.as_ref(), Absorb::Right);
    }

    /// Split a two-site tensor `theta` (rows `(l, p)`, columns `(q, r)`) back
    /// into sites `i` and `i + 1` by truncated SVD. The singular values go
    /// to the side named by `absorb`, which becomes the centre.
    fn split(&mut self, i: usize, theta: MatRef<'_, C64>, absorb: Absorb) {
        if self.symmetry.is_some() {
            return self.split_symmetric(i, theta, absorb);
        }
        let (left, right) = (theta.nrows() / 2, theta.ncols() / 2);
        let (u, s, v) = thin_svd(theta);
        let total: f64 = s.iter().map(|x| x * x).sum();
        let keep = self.bond_to_keep(&s, total);
        let kept: f64 = s[..keep].iter().map(|x| x * x).sum();
        if total > 0.0 {
            self.truncation_error += (total - kept) / total;
        }
        // Keep the norm: rescale the kept singular values.
        let rescale = if kept > 0.0 {
            (total / kept).sqrt()
        } else {
            1.0
        };
        let weight = |k: usize| C64::new(s[k] * rescale, 0.0);

        let (s_left, s_right) = match absorb {
            Absorb::Left => (true, false),
            Absorb::Right => (false, true),
        };
        let mut left_data = Vec::with_capacity(left * 2 * keep);
        for r in 0..left * 2 {
            for c in 0..keep {
                left_data.push(if s_left {
                    u[(r, c)] * weight(c)
                } else {
                    u[(r, c)]
                });
            }
        }
        let mut right_data = Vec::with_capacity(keep * 2 * right);
        for r in 0..keep {
            let w = if s_right { weight(r) } else { ONE };
            for c in 0..2 * right {
                let vh = v[(c, r)].conj();
                right_data.push(if s_right { w * vh } else { vh });
            }
        }
        self.tensors[i] = Tensor {
            left,
            right: keep,
            data: left_data,
        };
        self.tensors[i + 1] = Tensor {
            left: keep,
            right,
            data: right_data,
        };
        self.center = if s_left { i } else { i + 1 };
    }

    /// How many singular values to keep: as few as the cutoff allows, at
    /// most `max_bond`, at least one.
    fn bond_to_keep(&self, s: &[f64], total: f64) -> usize {
        keep_count(s, total, &self.options)
    }

    /// Move the orthogonality centre to `target`, one site at a time, by
    /// SVD: the site keeps the orthonormal factor and the rest moves on.
    fn move_center(&mut self, target: usize) {
        if self.symmetry.is_some() {
            while self.center < target {
                self.shift_right();
            }
            while self.center > target {
                self.shift_left_exact();
            }
            return;
        }
        while self.center < target {
            let i = self.center;
            let left = self.tensors[i].left;
            // A = Q R: keep Q, carry R right.
            let (q, r) = thin_qr(self.tensors[i].as_left_matrix());
            let k = q.ncols();
            self.tensors[i] = Tensor::from_matrix(q.as_ref(), left, k);
            let next = &self.tensors[i + 1];
            let next_right = next.right;
            let merged = matmul(r.as_ref(), next.as_right_matrix());
            self.tensors[i + 1] = Tensor::from_matrix(merged.as_ref(), k, next_right);
            self.center += 1;
        }
        while self.center > target {
            let i = self.center;
            let right = self.tensors[i].right;
            // A† = Q R => A = R† Q†: keep Q†, carry R† left.
            let adj = self.tensors[i].as_right_matrix().adjoint().to_owned();
            let (q_adj, r_adj) = thin_qr(adj.as_ref());
            let k = q_adj.ncols();
            self.tensors[i] = Tensor::from_adjoint_matrix(q_adj.as_ref(), k, right);
            let prev = &self.tensors[i - 1];
            let prev_left = prev.left;
            let merged = matmul(prev.as_left_matrix(), r_adj.adjoint());
            self.tensors[i - 1] = Tensor::from_matrix(merged.as_ref(), prev_left, k);
            self.center -= 1;
        }
    }

    /// The amplitude of the basis state `bits` (one per qubit).
    pub fn amplitude(&self, bits: &[bool]) -> C64 {
        assert_eq!(bits.len(), self.n_qubits(), "one bit per qubit");
        let mut row = vec![ONE];
        for (t, &b) in self.tensors.iter().zip(bits) {
            let p = b as usize;
            row = (0..t.right)
                .map(|r| (0..t.left).map(|l| row[l] * t.entry(l, p, r)).sum())
                .collect();
        }
        row[0]
    }

    /// The full `2ⁿ` statevector, with qubit 0 as the least significant bit.
    /// Only for small `n`.
    pub fn to_amplitudes(&self) -> Vec<C64> {
        assert!(self.n_qubits() <= 30, "too many qubits to expand");
        // rows[index of qubits so far][bond]
        let mut rows: Vec<Vec<C64>> = vec![vec![ONE]];
        for (q, t) in self.tensors.iter().enumerate() {
            let mut next = vec![Vec::new(); rows.len() * 2];
            for (idx, row) in rows.iter().enumerate() {
                for p in 0..2 {
                    next[idx | p << q] = (0..t.right)
                        .map(|r| (0..t.left).map(|l| row[l] * t.entry(l, p, r)).sum())
                        .collect();
                }
            }
            rows = next;
        }
        rows.into_iter().map(|r| r[0]).collect()
    }

    /// Convert this qubit MPS (`d = 2` on every site) into a general [`QuditMps`]
    /// preserving all site tensors and truncation settings.
    pub fn to_qudit_mps(&self) -> Result<QuditMps, Error> {
        let dense = if self.charges().is_some() {
            self.to_dense()
        } else {
            self.clone()
        };
        let sites: Vec<QuditMpsSite> = dense
            .tensors
            .into_iter()
            .map(|t| QuditMpsSite {
                left: t.left,
                phys: 2,
                right: t.right,
                data: t.data,
            })
            .collect();
        let mut q = QuditMps::from_tensors(sites)?;
        q.set_truncation(self.options.max_bond, self.options.cutoff)?;
        Ok(q)
    }

    /// `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`. Each term is contracted only over the sites
    /// between it and the orthogonality centre.
    pub fn expectation(&self, observable: &PauliSum) -> Result<f64, Error> {
        if observable.min_qubits() > self.n_qubits() {
            return Err(Error::QubitOutOfRange {
                qubit: observable.min_qubits() - 1,
                n_qubits: self.n_qubits(),
            });
        }
        let norm = self.norm_sqr();
        if norm == 0.0 {
            return Ok(0.0);
        }
        Ok(observable
            .terms()
            .iter()
            .map(|(c, s)| c * self.expectation_string(s).re)
            .sum::<f64>()
            / norm)
    }

    /// `⟨ψ|P|ψ⟩` (unnormalised), using the canonical form: sites outside
    /// the window from the string to the centre contract to the identity.
    fn expectation_string(&self, string: &PauliString) -> C64 {
        let ops = string.ops();
        let (first, last) = match (ops.first(), ops.last()) {
            (Some(&(f, _)), Some(&(l, _))) => (f, l),
            _ => return C64::new(self.norm_sqr(), 0.0),
        };
        let (start, end) = (first.min(self.center), last.max(self.center));
        let dim = self.tensors[start].left;
        let mut env = Mat::<C64>::identity(dim, dim);
        let mut next_op = ops.iter().peekable();
        for (site, tensor) in self.tensors.iter().enumerate().take(end + 1).skip(start) {
            let pauli = next_op
                .next_if(|&&(q, _)| q == site)
                .map_or(Pauli::I, |&(_, p)| p);
            env = transfer(&env, tensor, pauli);
        }
        (0..env.nrows()).map(|i| env[(i, i)]).sum()
    }

    /// Draw `shots` basis states (qubit 0 as the least significant bit) by
    /// sequential conditional sampling, `O(n χ²)` per shot. Moves the
    /// centre, which doesn't change the state.
    pub fn sample(&mut self, shots: usize, rng: &mut impl Rng) -> Vec<usize> {
        assert!(
            self.n_qubits() <= usize::BITS as usize,
            "too many qubits to index"
        );
        self.sample_bits(shots, rng)
            .into_iter()
            .map(|bits| {
                bits.iter()
                    .enumerate()
                    .fold(0, |acc, (q, &b)| acc | (b as usize) << q)
            })
            .collect()
    }

    /// Draw `shots` samples of every qubit, as one bit per qubit: works for
    /// chains of any length.
    pub fn sample_bits(&mut self, shots: usize, rng: &mut impl Rng) -> Vec<Vec<bool>> {
        self.move_center(0);
        let norm = self.norm_sqr();
        let init_scale = if norm > 0.0 { 1.0 / norm.sqrt() } else { 0.0 };
        (0..shots)
            .map(|_| {
                // With everything right of the centre right-orthonormal, the
                // marginal of each next qubit is the norm of the projected row.
                let mut row = vec![C64::new(init_scale, 0.0)];
                let mut bits = Vec::with_capacity(self.n_qubits());
                for t in &self.tensors {
                    let project = |p: usize| -> Vec<C64> {
                        (0..t.right)
                            .map(|r| (0..t.left).map(|l| row[l] * t.entry(l, p, r)).sum())
                            .collect()
                    };
                    let zero = project(0);
                    let p0: f64 = zero.iter().map(|a| a.norm_sqr()).sum();
                    let p1 = (1.0 - p0).max(0.0);
                    let one_out = rng.random::<f64>() * (p0 + p1) >= p0;
                    let (chosen, prob) = if one_out {
                        (project(1), p1)
                    } else {
                        (zero, p0)
                    };
                    bits.push(one_out);
                    row = if prob > 0.0 {
                        let scale = 1.0 / prob.sqrt();
                        chosen.into_iter().map(|a| a * scale).collect()
                    } else {
                        chosen
                    };
                }
                bits
            })
            .collect()
    }

    /// Probability that measuring `qubit` gives 1.
    pub fn probability_one(&mut self, qubit: usize) -> Result<f64, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        Ok(if total > 0.0 { one / total } else { 0.0 })
    }

    /// Measure `qubit`, collapsing the state. Returns the outcome.
    pub fn measure(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<bool, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        let outcome = rng.random::<f64>() * total < one;
        self.project_centre(qubit, outcome, one, total);
        Ok(outcome)
    }

    /// Measure `qubit` and reset it to `|0⟩`.
    pub fn reset(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<(), Error> {
        if self.measure(qubit, rng)? {
            self.apply(&Operation::Gate {
                gate: Gate::X,
                target: qubit,
            })?;
        }
        Ok(())
    }

    /// Project `qubit` onto `outcome` (apply `|b⟩⟨b|`) and renormalise,
    /// returning the probability that outcome had: a measurement whose
    /// result is chosen rather than drawn, for post-selection. The state
    /// stays in canonical form, with its centre at `qubit`.
    ///
    /// Errors, leaving the state unchanged (though its centre may have
    /// moved), if the probability is below [`MIN_PROJECTION`], where there
    /// is nothing left to renormalise.
    pub fn project(&mut self, qubit: usize, outcome: bool) -> Result<f64, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        let weight = if outcome { one } else { total - one };
        let probability = weight / total;
        if probability.is_nan() || probability < MIN_PROJECTION {
            return Err(Error::InvalidArgument(format!(
                "qubit {qubit} is {} with probability {probability:.1e}, too small to project onto",
                u8::from(outcome)
            )));
        }
        self.project_centre(qubit, outcome, one, total);
        Ok(probability)
    }

    /// [`project`](Self::project) onto each `(qubit, outcome)` in turn,
    /// returning their joint probability. Errors, leaving the state
    /// unchanged, if any step would.
    pub fn project_all(&mut self, outcomes: &[(usize, bool)]) -> Result<f64, Error> {
        let mut projected = self.clone();
        let mut probability = 1.0;
        for &(qubit, outcome) in outcomes {
            probability *= projected.project(qubit, outcome)?;
        }
        *self = projected;
        Ok(probability)
    }

    /// With the centre at `qubit` and its weights `(one, total)`, project
    /// its physical index onto `outcome` and renormalise; the rest stays
    /// orthonormal.
    fn project_centre(&mut self, qubit: usize, outcome: bool, one: f64, total: f64) {
        let weight = if outcome { one } else { total - one };
        let scale = if weight > 0.0 {
            (total / weight).sqrt()
        } else {
            0.0
        };
        let t = &mut self.tensors[qubit];
        let r = t.right;
        for (i, a) in t.data.iter_mut().enumerate() {
            let bit = (i / r) % 2 == 1;
            *a = if bit == outcome { *a * scale } else { ZERO };
        }
    }

    /// `(weight with qubit = 1, total weight)`, moving the centre there.
    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        if qubit >= self.n_qubits() {
            return Err(Error::QubitOutOfRange {
                qubit,
                n_qubits: self.n_qubits(),
            });
        }
        self.move_center(qubit);
        let t = &self.tensors[qubit];
        let r = t.right;
        let (mut one, mut total) = (0.0, 0.0);
        for (i, a) in t.data.iter().enumerate() {
            let w = a.norm_sqr();
            total += w;
            if (i / r) % 2 == 1 {
                one += w;
            }
        }
        Ok((one, total))
    }

    /// Run `circuit`, including measurements, resets and classical
    /// control, following one random history. Returns the classical bits.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        trajectory::run_trajectory(self, circuit, rng)
    }

    /// Run `circuit` from this state `shots` times, returning bitstring counts
    /// (`bit 0` rightmost) for any number of classical bits; see
    /// [`DenseState::sample_circuit`](crate::DenseState::sample_circuit).
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        trajectory::sample_circuit(self, circuit, shots, rng)
    }

    /// Run `circuit` (which may measure, reset, and branch) following one
    /// noisy trajectory on this MPS with `noise` after every gate and on every
    /// measurement's readout. Returns the classical bits.
    pub fn run_noisy(
        &mut self,
        circuit: &Circuit,
        noise: &crate::density::NoiseModel,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        self.require_dense("noisy trajectories")?;
        circuit.check_qubit_only("Mps")?;
        noise.check()?;
        let mut noisy = NoisyMps {
            state: self.clone(),
            noise: crate::statevector::noise::PreparedNoise::new(noise),
        };
        let res = trajectory::run_trajectory(&mut noisy, circuit, rng)?;
        *self = noisy.state;
        Ok(res)
    }

    /// Run `circuit` from this MPS `shots` times with `noise`, returning
    /// bitstring counts (`bit 0` rightmost) for any number of classical bits.
    pub fn sample_noisy(
        &self,
        circuit: &Circuit,
        noise: &crate::density::NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        self.require_dense("noisy trajectories")?;
        circuit.check_qubit_only("Mps")?;
        noise.check()?;
        let noisy = NoisyMps {
            state: self.clone(),
            noise: crate::statevector::noise::PreparedNoise::new(noise),
        };
        trajectory::sample_circuit(&noisy, circuit, shots, rng)
    }

    /// Apply a general (possibly non-unitary) 2-qubit matrix `m` (bit 0 = `q0`,
    /// bit 1 = `q1`) to this dense MPS, routing non-adjacent sites with swaps.
    fn apply_2q_matrix(&mut self, q0: usize, q1: usize, m: &[[C64; 4]; 4]) {
        const SWAP: [[C64; 4]; 4] = [
            [ONE, ZERO, ZERO, ZERO],
            [ZERO, ZERO, ONE, ZERO],
            [ZERO, ONE, ZERO, ZERO],
            [ZERO, ZERO, ZERO, ONE],
        ];
        let (lo, hi, mat) = if q0 < q1 {
            (q0, q1, *m)
        } else {
            let perm = |idx: usize| ((idx & 1) << 1) | (idx >> 1);
            let mut swapped = [[ZERO; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    swapped[perm(r)][perm(c)] = m[r][c];
                }
            }
            (q1, q0, swapped)
        };
        for s in (lo + 1..hi).rev() {
            self.apply_adjacent(s, &SWAP);
        }
        self.apply_adjacent(lo, &mat);
        for s in lo + 1..hi {
            self.apply_adjacent(s, &SWAP);
        }
    }

    /// Exact 1-qubit reduced density matrix at `q` after moving centre there.
    fn rdm_1q(&mut self, q: usize) -> [C64; 4] {
        self.move_center(q);
        let t = &self.tensors[q];
        let (mut r00, mut r11, mut r01) = (0.0, 0.0, ZERO);
        for l in 0..t.left {
            for (&a0, &a1) in t.row_slice(l, 0).iter().zip(t.row_slice(l, 1)) {
                r00 += a0.norm_sqr();
                r11 += a1.norm_sqr();
                r01 += a0 * a1.conj();
            }
        }
        [C64::new(r00, 0.0), r01, r01.conj(), C64::new(r11, 0.0)]
    }

    /// Apply a general 2-qubit Kraus channel on `(q0, q1)` (bit 0 = `q0`,
    /// bit 1 = `q1`) by sampling one Kraus operator from the exact 2-qubit RDM.
    fn apply_2q_kraus(&mut self, q0: usize, q1: usize, kraus: &[Vec<C64>], rng: &mut impl Rng) {
        const SWAP: [[C64; 4]; 4] = [
            [ONE, ZERO, ZERO, ZERO],
            [ZERO, ZERO, ONE, ZERO],
            [ZERO, ONE, ZERO, ZERO],
            [ZERO, ZERO, ZERO, ONE],
        ];
        let (lo, hi, flipped) = if q0 < q1 {
            (q0, q1, false)
        } else {
            (q1, q0, true)
        };
        for s in (lo + 1..hi).rev() {
            self.apply_adjacent(s, &SWAP);
        }
        self.move_center(lo);
        let right = self.tensors[lo + 1].right;
        let left = self.tensors[lo].left;
        let theta = matmul(
            self.tensors[lo].as_left_matrix(),
            self.tensors[lo + 1].as_right_matrix(),
        );
        // Compute 4×4 RDM in (bit 0 = q0, bit 1 = q1) order.
        let mut rho = [ZERO; 16];
        for l in 0..left {
            for r in 0..right {
                let mut v = [ZERO; 4];
                for p in 0..2 {
                    for q in 0..2 {
                        let idx = if flipped { q + 2 * p } else { p + 2 * q };
                        v[idx] = theta[(2 * l + p, q * right + r)];
                    }
                }
                for a in 0..4 {
                    for b in 0..4 {
                        rho[a * 4 + b] += v[a] * v[b].conj();
                    }
                }
            }
        }
        let probs: Vec<f64> = kraus
            .iter()
            .map(|k| crate::statevector::noise::expectation(k, &rho))
            .collect();
        let idx = crate::statevector::noise::choose_index(&probs, rng);
        if probs[idx] > 0.0 {
            let inv = 1.0 / probs[idx].sqrt();
            let mut m = [[ZERO; 4]; 4];
            let perm = |x: usize| {
                if flipped {
                    ((x & 1) << 1) | (x >> 1)
                } else {
                    x
                }
            };
            for r in 0..4 {
                for c in 0..4 {
                    m[perm(r)][perm(c)] = kraus[idx][r * 4 + c] * inv;
                }
            }
            let gated = layers::apply_bond_matrix(&theta, &m, right);
            self.split(lo, gated.as_ref(), Absorb::Right);
        }
        for s in lo + 1..hi {
            self.apply_adjacent(s, &SWAP);
        }
    }

    /// Tally `shots` bitstring samples (`qubit 0` rightmost) for chains of any length.
    pub fn sample_counts(&mut self, shots: usize, rng: &mut impl Rng) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for bits in self.sample_bits(shots, rng) {
            let mut key = String::with_capacity(bits.len());
            for &b in bits.iter().rev() {
                key.push(if b { '1' } else { '0' });
            }
            *counts.entry(key).or_insert(0) += 1;
        }
        counts
    }

    /// TEBD: evolve by `steps` Trotter–Suzuki steps of the given order (see
    /// [`Circuit::pauli_evolution`]) for `exp(-iHt)`.
    pub fn tebd(
        &mut self,
        hamiltonian: &PauliSum,
        time: f64,
        steps: usize,
        order: usize,
    ) -> Result<(), Error> {
        let mut circuit = Circuit::new(self.n_qubits());
        circuit.pauli_evolution(hamiltonian, time, steps, order)?;
        self.run(&circuit)
    }
}

impl Trajectory for Mps {
    fn n_qubits(&self) -> usize {
        self.tensors.len()
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.run(gates)
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        Mps::qubit_weights(self, qubit)
    }

    fn collapse(
        &mut self,
        qubit: usize,
        outcome: bool,
        (one, total): (f64, f64),
    ) -> Result<(), Error> {
        // `qubit_weights` left the centre at `qubit`, and cloning keeps it.
        self.project_centre(qubit, outcome, one, total);
        Ok(())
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
        Ok(self
            .sample_bits(shots, rng)
            .into_iter()
            .map(|bits| pack(qubits, |q| bits[q]))
            .collect())
    }
}

/// An MPS following noisy quantum trajectories.
#[derive(Clone)]
struct NoisyMps<'a> {
    state: Mps,
    noise: crate::statevector::noise::PreparedNoise<'a>,
}

impl Trajectory for NoisyMps<'_> {
    const DETERMINISTIC: bool = false;

    fn n_qubits(&self) -> usize {
        self.state.tensors.len()
    }

    fn state_bytes(&self) -> usize {
        self.state
            .tensors
            .iter()
            .map(|t| t.data.len() * std::mem::size_of::<C64>())
            .sum()
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.state.run(gates)
    }

    fn run_gates_in<R: Rng>(&mut self, gates: &Circuit, rng: &mut R) -> Result<(), Error> {
        use crate::statevector::noise::{
            Prepared, choose, choose_index, expectation as kraus_prob,
        };
        for op in gates.ops() {
            if let Operation::Repeat { body, count } = op {
                for _ in 0..*count {
                    self.run_gates_in(body, rng)?;
                }
                continue;
            }
            self.state.apply(op)?;
            for (channel, qubits) in self.noise.model.channels_after(op) {
                match self.noise.prepared(channel) {
                    Prepared::Mixture(terms) => {
                        if let Some(u) = choose(terms, |(p, _)| *p, rng).1.as_ref() {
                            match *qubits.as_slice() {
                                [q] => self.state.apply_1q(q, [[u[0], u[1]], [u[2], u[3]]]),
                                [q0, q1] => {
                                    let mut m = [[ZERO; 4]; 4];
                                    for r in 0..4 {
                                        for c in 0..4 {
                                            m[r][c] = u[r * 4 + c];
                                        }
                                    }
                                    self.state.apply_2q_matrix(q0, q1, &m);
                                }
                                _ => {
                                    return Err(Error::InvalidArgument(format!(
                                        "unsupported {}-qubit noise channel",
                                        qubits.len()
                                    )));
                                }
                            }
                        }
                    }
                    Prepared::Kraus(kraus) => match *qubits.as_slice() {
                        [q] => {
                            let rho = self.state.rdm_1q(q);
                            let probs: Vec<f64> =
                                kraus.iter().map(|k| kraus_prob(k, &rho)).collect();
                            let idx = choose_index(&probs, rng);
                            if probs[idx] > 0.0 {
                                let inv = 1.0 / probs[idx].sqrt();
                                let k = &kraus[idx];
                                self.state.apply_1q(
                                    q,
                                    [[k[0] * inv, k[1] * inv], [k[2] * inv, k[3] * inv]],
                                );
                            }
                        }
                        [q0, q1] => self.state.apply_2q_kraus(q0, q1, kraus, rng),
                        _ => {
                            return Err(Error::InvalidArgument(format!(
                                "unsupported {}-qubit noise channel",
                                qubits.len()
                            )));
                        }
                    },
                }
            }
        }
        if gates.global_phase() != 0.0 {
            let phase = C64::cis(gates.global_phase());
            self.state.tensors[self.state.center]
                .data
                .iter_mut()
                .for_each(|a| *a *= phase);
        }
        Ok(())
    }

    fn record<R: Rng>(&self, outcome: bool, rng: &mut R) -> bool {
        match self.noise.model.readout {
            Some(p) if rng.random::<f64>() < p[outcome as usize] => !outcome,
            _ => outcome,
        }
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.state.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        Mps::qubit_weights(&mut self.state, qubit)
    }

    fn collapse(
        &mut self,
        qubit: usize,
        outcome: bool,
        (one, total): (f64, f64),
    ) -> Result<(), Error> {
        self.state.project_centre(qubit, outcome, one, total);
        Ok(())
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
        Trajectory::sample_qubits(&mut self.state, shots, qubits, rng)
    }
}

/// `env' = Σ A†[p] O[p][p'] env A[p']`, the transfer step of
/// `⟨ψ|O|ψ⟩` through one site.
fn transfer(env: &Mat<C64>, t: &Tensor, pauli: Pauli) -> Mat<C64> {
    // x[(l, p'), r'] = Σ_l' env[l, l'] A[l', p', r']
    let a = t.as_right_matrix();
    let x = matmul(env.as_ref(), a); // left × (2·right), columns (p', r')
    let r = t.right;
    let o = pauli_matrix(pauli);
    // y[(l, p), r'] = Σ_p' O[p][p'] x[l, (p', r')]
    let y = Mat::<C64>::from_fn(t.left * 2, r, |row, col| {
        let (l, p) = (row / 2, row % 2);
        o[p][0] * x[(l, col)] + o[p][1] * x[(l, r + col)]
    });
    matmul(t.as_left_matrix().adjoint(), y.as_ref())
}

/// How many of the singular values `s` (in decreasing order, with
/// `Σ s² = total`) to keep: as few as `options.cutoff` allows, at most
/// `options.max_bond`, at least one.
fn keep_count(s: &[f64], total: f64, options: &MpsOptions) -> usize {
    let mut keep = s.len();
    let mut discarded = 0.0;
    while keep > 1 {
        let next = discarded + s[keep - 1] * s[keep - 1];
        if next > options.cutoff * total {
            break;
        }
        discarded = next;
        keep -= 1;
    }
    keep.min(options.max_bond).max(1)
}

fn pauli_matrix(p: Pauli) -> [[C64; 2]; 2] {
    match p {
        Pauli::I => Gate::Phase(0.0).matrix(),
        Pauli::X => Gate::X.matrix(),
        Pauli::Y => Gate::Y.matrix(),
        Pauli::Z => Gate::Z.matrix(),
    }
}

fn swap_matrix() -> [[C64; 4]; 4] {
    let mut m = [[ZERO; 4]; 4];
    for (r, c) in [(0, 0), (1, 2), (2, 1), (3, 3)] {
        m[r][c] = ONE;
    }
    m
}
