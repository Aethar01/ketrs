//! Mixed-dimension qudit gate constructors and exact binary-encoding qubit
//! lowering on [`Circuit`].
//!
//! Qubits are the `d = 2` default of [`Circuit`]; mixed-dimension circuits
//! created with [`Circuit::from_dims`] use the same builder API (`x`, `z`, `h`,
//! `rx`, `ry`, `rz`, `p`, `cx`, `cz`, `cp`, `swap`) plus qudit-native helpers
//! (`shift`, `clock`, `dft`, `cshift`, `qudit_unitary`, `two_site_unitary`,
//! `set_basis`, `evolve`).
//!
//! Mixed-dimension circuits run natively on [`QuditStatevector`](super::QuditStatevector)
//! and [`QuditMps`](super::QuditMps) with zero qubit-padding overhead, and can
//! also be lowered to a pure-qubit [`Circuit`] via [`Circuit::to_qubit_circuit`]
//! for qubit engines (`Statevector`, `GpuStatevector`, `Mps`, `DensityMatrix`),
//! `Circuit::optimize`, and OpenQASM 3 / hardware export.

use super::mpo::QuditMpo;
use crate::circuit::{Circuit, Operation, QuditRotationKind, decompose_pauli_rotation};
use crate::error::Error;
use crate::gate::{Gate, Matrix2, Matrix4, adjoint};
use crate::mps::linalg::{hermitian_evd, symmetric_evd_f64};
use crate::observable::Pauli;
use crate::operator::Encoding;
use faer::Mat;
use num_complex::Complex64 as C64;
use std::f64::consts::TAU;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

fn snap_real_imag(z: C64) -> C64 {
    let re = if z.re.abs() < 1e-15 { 0.0 } else { z.re };
    let im = if z.im.abs() < 1e-15 { 0.0 } else { z.im };
    C64::new(re, im)
}

/// Number of qubits needed to binary-encode a local Hilbert space of dimension `d`.
pub(crate) fn qubits_for_dim(d: usize) -> usize {
    if d <= 1 {
        0
    } else {
        (usize::BITS - (d - 1).leading_zeros()) as usize
    }
}

/// Cyclic shift matrix `X^k |j⟩ = |(j + k) mod d⟩`.
pub(crate) fn shift_matrix(d: usize, k: isize) -> Vec<C64> {
    let shift = k.rem_euclid(d as isize) as usize;
    let mut m = vec![ZERO; d * d];
    for j in 0..d {
        m[((j + shift) % d) * d + j] = ONE;
    }
    m
}

/// Clock matrix `Z^k |j⟩ = exp(2πi k j / d) |j⟩`.
pub(crate) fn clock_matrix(d: usize, k: isize) -> Vec<C64> {
    let mut m = vec![ZERO; d * d];
    for j in 0..d {
        let phase = TAU * (k as f64) * (j as f64) / (d as f64);
        m[j * d + j] = snap_real_imag(C64::cis(phase));
    }
    m
}

/// Discrete Fourier transform `F_{jk} = exp(2πi j k / d) / √d`.
pub(crate) fn dft_matrix(d: usize) -> Vec<C64> {
    let inv_sqrt = 1.0 / (d as f64).sqrt();
    let mut m = vec![ZERO; d * d];
    for j in 0..d {
        for k in 0..d {
            let phase = TAU * (j * k) as f64 / (d as f64);
            m[j * d + k] = snap_real_imag(C64::cis(phase) * inv_sqrt);
        }
    }
    m
}

/// Spin-`s` rotation `exp(-i θ S_x)` (`s = (d - 1)/2`).
pub(crate) fn spin_rx_matrix(d: usize, theta: f64) -> Result<Vec<C64>, Error> {
    if !theta.is_finite() {
        return Err(Error::InvalidArgument("theta must be finite".into()));
    }
    let s = (d as f64 - 1.0) / 2.0;
    let mut sx = Mat::<f64>::zeros(d, d);
    for k in 0..d.saturating_sub(1) {
        let mv = s - (k as f64 + 1.0);
        let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
        sx[(k, k + 1)] = c;
        sx[(k + 1, k)] = c;
    }
    let (vals, vecs) = symmetric_evd_f64(sx.as_ref());
    let mut m = vec![ZERO; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut acc = ZERO;
            for k in 0..d {
                acc += C64::cis(-theta * vals[k]) * (vecs[(i, k)] * vecs[(j, k)]);
            }
            m[i * d + j] = snap_real_imag(acc);
        }
    }
    Ok(m)
}

/// Spin-`s` rotation `exp(-i θ S_y)` (`s = (d - 1)/2`), strictly real orthogonal.
pub(crate) fn spin_ry_matrix(d: usize, theta: f64) -> Result<Vec<C64>, Error> {
    if !theta.is_finite() {
        return Err(Error::InvalidArgument("theta must be finite".into()));
    }
    let s = (d as f64 - 1.0) / 2.0;
    let mut sy = Mat::<C64>::zeros(d, d);
    for k in 0..d.saturating_sub(1) {
        let mv = s - (k as f64 + 1.0);
        let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
        sy[(k, k + 1)] = C64::new(0.0, -c);
        sy[(k + 1, k)] = C64::new(0.0, c);
    }
    let (vals, vecs) = hermitian_evd(sy.as_ref());
    let mut m = vec![ZERO; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut acc = ZERO;
            for k in 0..d {
                acc += vecs[(i, k)] * C64::cis(-theta * vals[k]) * vecs[(j, k)].conj();
            }
            m[i * d + j] = C64::new(acc.re, 0.0);
        }
    }
    Ok(m)
}

/// Spin-`s` rotation `exp(-i θ S_z)` (`s = (d - 1)/2`).
pub(crate) fn spin_rz_matrix(d: usize, theta: f64) -> Result<Vec<C64>, Error> {
    if !theta.is_finite() {
        return Err(Error::InvalidArgument("theta must be finite".into()));
    }
    let s = (d as f64 - 1.0) / 2.0;
    let mut m = vec![ZERO; d * d];
    for j in 0..d {
        let mz = s - j as f64;
        m[j * d + j] = snap_real_imag(C64::cis(-theta * mz));
    }
    Ok(m)
}

/// Diagonal phase gate `|j⟩ → exp(i λ j) |j⟩`.
pub(crate) fn phase_matrix(d: usize, lambda: f64) -> Result<Vec<C64>, Error> {
    if !lambda.is_finite() {
        return Err(Error::InvalidArgument("lambda must be finite".into()));
    }
    let mut m = vec![ZERO; d * d];
    for j in 0..d {
        m[j * d + j] = snap_real_imag(C64::cis(lambda * j as f64));
    }
    Ok(m)
}

/// Controlled cyclic shift `|a, b⟩ → |a, (b + k a) mod d_b⟩`.
pub(crate) fn cshift_matrix(da: usize, db: usize, k: isize) -> Vec<C64> {
    let n = da * db;
    let mut m = vec![ZERO; n * n];
    for a in 0..da {
        for b in 0..db {
            let b_out = (b as isize + k * a as isize).rem_euclid(db as isize) as usize;
            m[(a * db + b_out) * n + (a * db + b)] = ONE;
        }
    }
    m
}

/// Generalized controlled-Z `|a, b⟩ → exp(2πi a b / max(d_a, d_b)) |a, b⟩`.
pub(crate) fn cz_matrix(da: usize, db: usize) -> Vec<C64> {
    let n = da * db;
    let d_ref = da.max(db) as f64;
    let mut m = vec![ZERO; n * n];
    for a in 0..da {
        for b in 0..db {
            let idx = a * db + b;
            let phase = TAU * (a * b) as f64 / d_ref;
            m[idx * n + idx] = snap_real_imag(C64::cis(phase));
        }
    }
    m
}

/// Generalized controlled-phase `|a, b⟩ → exp(i λ a b) |a, b⟩`.
pub(crate) fn cphase_matrix(da: usize, db: usize, lambda: f64) -> Result<Vec<C64>, Error> {
    if !lambda.is_finite() {
        return Err(Error::InvalidArgument("lambda must be finite".into()));
    }
    let n = da * db;
    let mut m = vec![ZERO; n * n];
    for a in 0..da {
        for b in 0..db {
            let idx = a * db + b;
            m[idx * n + idx] = snap_real_imag(C64::cis(lambda * (a * b) as f64));
        }
    }
    Ok(m)
}

/// Generator matrix `-i G` such that `d/dθ U(θ) = (-i G) U(θ)` for a
/// [`QuditRotationKind`] on `sites`.
pub(crate) fn qudit_rotation_deriv_generator(
    kind: QuditRotationKind,
    dims: &[usize],
    sites: &[usize],
) -> Vec<C64> {
    match kind {
        QuditRotationKind::Rx => {
            let d = dims[sites[0]];
            let s = (d as f64 - 1.0) / 2.0;
            let mut m = vec![ZERO; d * d];
            for k in 0..d.saturating_sub(1) {
                let mv = s - (k as f64 + 1.0);
                let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
                m[k * d + (k + 1)] = C64::new(0.0, -c);
                m[(k + 1) * d + k] = C64::new(0.0, -c);
            }
            m
        }
        QuditRotationKind::Ry => {
            let d = dims[sites[0]];
            let s = (d as f64 - 1.0) / 2.0;
            let mut m = vec![ZERO; d * d];
            for k in 0..d.saturating_sub(1) {
                let mv = s - (k as f64 + 1.0);
                let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
                m[k * d + (k + 1)] = C64::new(-c, 0.0);
                m[(k + 1) * d + k] = C64::new(c, 0.0);
            }
            m
        }
        QuditRotationKind::Rz => {
            let d = dims[sites[0]];
            let s = (d as f64 - 1.0) / 2.0;
            let mut m = vec![ZERO; d * d];
            for j in 0..d {
                let mz = s - j as f64;
                m[j * d + j] = C64::new(0.0, -mz);
            }
            m
        }
        QuditRotationKind::Phase => {
            let d = dims[sites[0]];
            let mut m = vec![ZERO; d * d];
            for j in 0..d {
                m[j * d + j] = C64::new(0.0, j as f64);
            }
            m
        }
        QuditRotationKind::CPhase => {
            let da = dims[sites[0]];
            let db = dims[sites[1]];
            let n = da * db;
            let mut m = vec![ZERO; n * n];
            for a in 0..da {
                for b in 0..db {
                    let idx = a * db + b;
                    m[idx * n + idx] = C64::new(0.0, (a * b) as f64);
                }
            }
            m
        }
    }
}

/// Evaluate the matrix of a [`QuditRotationKind`] at angle `theta`.
pub(crate) fn qudit_rotation_matrix(
    kind: QuditRotationKind,
    dims: &[usize],
    sites: &[usize],
    theta: f64,
) -> Result<Vec<C64>, Error> {
    match kind {
        QuditRotationKind::Rx => spin_rx_matrix(dims[sites[0]], theta),
        QuditRotationKind::Ry => spin_ry_matrix(dims[sites[0]], theta),
        QuditRotationKind::Rz => spin_rz_matrix(dims[sites[0]], theta),
        QuditRotationKind::Phase => phase_matrix(dims[sites[0]], theta),
        QuditRotationKind::CPhase => cphase_matrix(dims[sites[0]], dims[sites[1]], theta),
    }
}

fn vec_to_matrix2(v: &[C64]) -> Matrix2 {
    [[v[0], v[1]], [v[2], v[3]]]
}

fn vec_to_matrix4(v: &[C64]) -> Matrix4 {
    std::array::from_fn(|r| std::array::from_fn(|c| v[r * 4 + c]))
}

impl Circuit {
    /// Generalized Pauli-X / cyclic shift `X^k |j⟩ = |(j + k) mod d⟩`.
    /// On a qubit (`d = 2`) with odd `k`, emits a native `Gate::X`.
    pub fn shift(&mut self, site: usize, k: isize) -> &mut Self {
        let d = self.site_dim(site).expect("site out of range");
        if d == 2 {
            if k.rem_euclid(2) == 1 {
                return self.gate(Gate::X, site);
            }
            return self;
        }
        let matrix = shift_matrix(d, k);
        self.add(Operation::QuditUnitary1 {
            target: site,
            matrix,
        })
    }

    /// Generalized Pauli-Z / clock gate `Z^k |j⟩ = exp(2πi k j / d) |j⟩`.
    /// On a qubit (`d = 2`) with odd `k`, emits a native `Gate::Z`.
    pub fn clock(&mut self, site: usize, k: isize) -> &mut Self {
        let d = self.site_dim(site).expect("site out of range");
        if d == 2 {
            if k.rem_euclid(2) == 1 {
                return self.gate(Gate::Z, site);
            }
            return self;
        }
        let matrix = clock_matrix(d, k);
        self.add(Operation::QuditUnitary1 {
            target: site,
            matrix,
        })
    }

    /// Single-site discrete Fourier transform `F_{jk} = exp(2πi j k / d) / √d`.
    /// Reduces to native Hadamard `Gate::H` on a qubit (`d = 2`).
    pub fn dft(&mut self, site: usize) -> &mut Self {
        let d = self.site_dim(site).expect("site out of range");
        if d == 2 {
            return self.gate(Gate::H, site);
        }
        let matrix = dft_matrix(d);
        self.add(Operation::QuditUnitary1 {
            target: site,
            matrix,
        })
    }

    /// Controlled cyclic shift `|a, b⟩ → |a, (b + k a) mod d_target⟩`.
    /// Reduces to native `CX` when both sites have `d = 2` and `k` is odd.
    pub fn cshift(&mut self, control: usize, target: usize, k: isize) -> &mut Self {
        let da = self.site_dim(control).expect("control out of range");
        let db = self.site_dim(target).expect("target out of range");
        if control == target {
            panic!("invalid operation: site {control} used more than once");
        }
        if da == 2 && db == 2 {
            if k.rem_euclid(2) == 1 {
                return self.controlled(Gate::X, control, target);
            }
            return self;
        }
        let matrix = cshift_matrix(da, db, k);
        self.add(Operation::QuditUnitary2 {
            sites: [control, target],
            matrix,
        })
    }

    /// Arbitrary single-site unitary `matrix` (row-major `d × d`) on `site`.
    /// Emits `Gate::Unitary` when `d = 2`, or [`Operation::QuditUnitary1`]
    /// for general `d`.
    pub fn qudit_unitary(&mut self, matrix: Vec<C64>, site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        if matrix.len() != d * d {
            return Err(Error::InvalidArgument(format!(
                "single-site unitary on site {site} (d={d}) expects {} entries, got {}",
                d * d,
                matrix.len()
            )));
        }
        if d == 2 {
            self.push(Operation::Gate {
                gate: Gate::Unitary(vec_to_matrix2(&matrix)),
                target: site,
            })
        } else {
            self.push(Operation::QuditUnitary1 {
                target: site,
                matrix,
            })
        }
    }

    /// Arbitrary two-site unitary `matrix` on `(a, b)` (`a != b`), stored
    /// row-major as `(d_a · d_b) × (d_a · d_b)` in tensor basis order
    /// `|p_a, p_b⟩` (index `p_a · d_b + p_b`).
    ///
    /// When both sites are qubits (`d_a = d_b = 2`), emits a native
    /// [`Operation::Unitary2`] on `[b, a]` (whose Qiskit basis index
    /// `2·p_a + p_b` matches `|p_a, p_b⟩` identically).
    pub fn two_site_unitary(
        &mut self,
        matrix: Vec<C64>,
        a: usize,
        b: usize,
    ) -> Result<&mut Self, Error> {
        let da = self.site_dim(a)?;
        let db = self.site_dim(b)?;
        if a == b {
            return Err(Error::DuplicateQubit(a));
        }
        let n = da * db;
        if matrix.len() != n * n {
            return Err(Error::InvalidArgument(format!(
                "two-site unitary on ({a}, {b}) (dims {da}, {db}) expects {} entries, got {}",
                n * n,
                matrix.len()
            )));
        }
        if da == 2 && db == 2 {
            self.push(Operation::Unitary2 {
                matrix: Box::new(vec_to_matrix4(&matrix)),
                qubits: [b, a],
            })
        } else {
            self.push(Operation::QuditUnitary2 {
                sites: [a, b],
                matrix,
            })
        }
    }

    /// Prepare the computational basis state `|indices[0], …, indices[n-1]⟩`
    /// from `|0, …, 0⟩` by applying single-site shift gates (`X` for `d = 2`).
    pub fn set_basis(&mut self, indices: &[usize]) -> Result<&mut Self, Error> {
        if indices.len() != self.n_sites() {
            return Err(Error::InvalidArgument(format!(
                "basis length ({}) must match site count ({})",
                indices.len(),
                self.n_sites()
            )));
        }
        for (i, (&idx, &d)) in indices.iter().zip(self.dims()).enumerate() {
            if idx >= d {
                return Err(Error::InvalidArgument(format!(
                    "site {i} basis index {idx} out of range for dimension {d}"
                )));
            }
        }
        for (i, &idx) in indices.iter().enumerate() {
            if idx > 0 {
                self.shift(i, idx as isize);
            }
        }
        Ok(self)
    }

    /// Append continuous-time Hamiltonian evolution `exp(-i H time)` under a
    /// [`QuditMpo`]. Runs via exact Krylov on
    /// [`QuditStatevector`](super::QuditStatevector) and TDVP on
    /// [`QuditMps`](super::QuditMps).
    pub fn evolve(
        &mut self,
        mpo: QuditMpo,
        time: f64,
        steps: Option<usize>,
    ) -> Result<&mut Self, Error> {
        self.push(Operation::Evolve { mpo, time, steps })
    }

    /// Qubit indices assigned to each site by [`to_qubit_circuit`](Self::to_qubit_circuit).
    ///
    /// Site `i` with local dimension `d_i` gets `k_i = ceil(log2(d_i))`
    /// consecutive qubits (`0` qubits when `d_i == 1`), listed LSB-first so
    /// basis state `|j⟩` (`0 ≤ j < d_i`) maps to bit `r` of `j` on qubit
    /// `layout[i][r]`.
    pub fn qubit_layout(&self) -> Vec<Vec<usize>> {
        let mut layout = Vec::with_capacity(self.n_sites());
        let mut next = 0usize;
        for &d in self.dims() {
            let k = qubits_for_dim(d);
            layout.push((next..next + k).collect());
            next += k;
        }
        layout
    }

    /// Compile this mixed-dimension circuit into an exact pure-qubit
    /// (`d = 2`) [`Circuit`] via binary encoding (`Encoding::Binary`).
    ///
    /// See [`to_qubit_circuit_with`](Self::to_qubit_circuit_with) to choose
    /// between [`Encoding::Binary`] and [`Encoding::Gray`].
    pub fn to_qubit_circuit(&self) -> Result<Circuit, Error> {
        self.to_qubit_circuit_with(Encoding::Binary)
    }

    /// Compile this mixed-dimension circuit into an exact pure-qubit
    /// (`d = 2`) [`Circuit`] using `encoding` (`Encoding::Binary` or
    /// `Encoding::Gray`).
    ///
    /// Each site `i` of dimension `d_i` is encoded into `k_i = ceil(log2(d_i))`
    /// qubits (see [`qubit_layout`](Self::qubit_layout)), mapping basis state
    /// `|j⟩` to bitstring `encoding.encode(j)` (LSB first). Unused basis states
    /// are padded with identity so the physical subspace is strictly invariant.
    ///
    /// The resulting pure-qubit circuit can be optimized with
    /// [`Circuit::optimize`], exported to OpenQASM 3 with [`Circuit::to_qasm`]
    /// for hardware execution, or simulated on `Statevector`, `GpuStatevector`,
    /// `Mps`, and `DensityMatrix`.
    ///
    /// Fails if the circuit contains continuous-time [`Operation::Evolve`]
    /// blocks (use [`Circuit::trotter_evolution`] or
    /// [`Operator::trotter_qubit_circuit`](crate::Operator::trotter_qubit_circuit)
    /// to discretize Hamiltonian evolution first) or measurements/resets on
    /// non-qubit sites.
    pub fn to_qubit_circuit_with(&self, encoding: Encoding) -> Result<Circuit, Error> {
        if self.is_qubit() && self.ops().iter().all(Operation::is_qubit_op) {
            return Ok(self.clone());
        }
        if !self.is_unitary() {
            return Err(Error::InvalidArgument(
                "to_qubit_circuit currently requires a unitary circuit (no mid-circuit \
                 measurements, resets, or classical control on mixed-dimension registers)"
                    .into(),
            ));
        }

        let layout = self.qubit_layout();
        let total_qubits: usize = layout.iter().map(Vec::len).sum();
        let mut out = Circuit::with_clbits(total_qubits, self.n_clbits());
        out.set_global_phase(self.global_phase());
        for _ in 0..self.n_parameters() {
            out.parameter();
        }

        // Single-qubit remapping table for sites that have d_i == 2.
        let single_map: Vec<usize> = layout
            .iter()
            .map(|qs| qs.first().copied().unwrap_or(0))
            .collect();

        // Map bindings by op index so parameterised qubit gates carry over.
        let mut bindings_by_op: Vec<Vec<crate::circuit::Binding>> =
            vec![Vec::new(); self.ops().len()];
        for &b in self.bindings() {
            bindings_by_op[b.op].push(b);
        }

        for (op_idx, op) in self.ops().iter().enumerate() {
            let op_bindings = std::mem::take(&mut bindings_by_op[op_idx]);
            match op {
                Operation::Gate { .. }
                | Operation::Controlled { .. }
                | Operation::MultiControlled { .. }
                | Operation::ControlledSwap { .. }
                | Operation::Unitary2 { .. }
                | Operation::PauliRotation { .. } => {
                    out.push_with_bindings(op.remapped(&single_map), op_bindings);
                }
                Operation::Swap(a, b) => {
                    let qa = &layout[*a];
                    let qb = &layout[*b];
                    debug_assert_eq!(qa.len(), qb.len());
                    for (&x, &y) in qa.iter().zip(qb.iter()) {
                        out.push(Operation::Swap(x, y))?;
                    }
                }
                Operation::QuditUnitary1 { target, matrix } => {
                    let d = self.dims()[*target];
                    let phys: Vec<usize> = (0..d).map(|j| encoding.encode(j)).collect();
                    let phase = lower_subspace_unitary(&mut out, &layout[*target], &phys, matrix)?;
                    if phase != 0.0 {
                        let gp = out.global_phase() + phase;
                        out.set_global_phase(gp);
                    }
                }
                Operation::QuditUnitary2 {
                    sites: [a, b],
                    matrix,
                } => {
                    let da = self.dims()[*a];
                    let db = self.dims()[*b];
                    let kb = layout[*b].len();
                    let mut qs = Vec::with_capacity(kb + layout[*a].len());
                    qs.extend_from_slice(&layout[*b]);
                    qs.extend_from_slice(&layout[*a]);
                    let mut phys = Vec::with_capacity(da * db);
                    for pa in 0..da {
                        let ea = encoding.encode(pa);
                        for pb in 0..db {
                            phys.push((ea << kb) | encoding.encode(pb));
                        }
                    }
                    let phase = lower_subspace_unitary(&mut out, &qs, &phys, matrix)?;
                    if phase != 0.0 {
                        let gp = out.global_phase() + phase;
                        out.set_global_phase(gp);
                    }
                }
                Operation::QuditRotation { kind, sites, theta } => {
                    if !op_bindings.is_empty() {
                        return Err(Error::InvalidArgument(
                            "to_qubit_circuit requires bound parameters on qudit rotations; call \
                             bind() first"
                                .into(),
                        ));
                    }
                    let matrix = qudit_rotation_matrix(*kind, self.dims(), sites, *theta)?;
                    let phase = match *sites.as_slice() {
                        [target] => {
                            let d = self.dims()[target];
                            let phys: Vec<usize> = (0..d).map(|j| encoding.encode(j)).collect();
                            lower_subspace_unitary(&mut out, &layout[target], &phys, &matrix)?
                        }
                        [a, b] => {
                            let da = self.dims()[a];
                            let db = self.dims()[b];
                            let kb = layout[b].len();
                            let mut qs = Vec::with_capacity(kb + layout[a].len());
                            qs.extend_from_slice(&layout[b]);
                            qs.extend_from_slice(&layout[a]);
                            let mut phys = Vec::with_capacity(da * db);
                            for pa in 0..da {
                                let ea = encoding.encode(pa);
                                for pb in 0..db {
                                    phys.push((ea << kb) | encoding.encode(pb));
                                }
                            }
                            lower_subspace_unitary(&mut out, &qs, &phys, &matrix)?
                        }
                        _ => unreachable!("validated on insertion"),
                    };
                    if phase != 0.0 {
                        let gp = out.global_phase() + phase;
                        out.set_global_phase(gp);
                    }
                }
                Operation::Evolve { .. } => {
                    return Err(Error::InvalidArgument(
                        "cannot lower continuous-time MPO evolve() directly to discrete qubit \
                         gates; use trotter_evolution or Operator::trotter_qubit_circuit"
                            .into(),
                    ));
                }
                Operation::Repeat { body, count } => {
                    let lowered = body.to_qubit_circuit_with(encoding)?;
                    out.push(Operation::Repeat {
                        body: std::sync::Arc::new(lowered),
                        count: *count,
                    })?;
                }
            }
        }

        Ok(out)
    }
}

/// Emit exact qubit gates implementing a unitary `u_phys` on the physical basis
/// states `phys` (encoded as bit-indices on `qs`, LSB first), acting as identity
/// on all remaining `2^m - phys.len()` padded states. Returns any global phase
/// adjustment (only nonzero when `qs` is empty).
fn lower_subspace_unitary(
    out: &mut Circuit,
    qs: &[usize],
    phys: &[usize],
    u_phys: &[C64],
) -> Result<f64, Error> {
    let m = qs.len();
    let n = phys.len();
    if m == 0 {
        return Ok(if n == 1 { u_phys[0].arg() } else { 0.0 });
    }
    if m == 1 {
        let mut mat = [[ZERO; 2]; 2];
        mat[0][0] = ONE;
        mat[1][1] = ONE;
        for (r, &pr) in phys.iter().enumerate() {
            for (c, &pc) in phys.iter().enumerate() {
                mat[pr][pc] = u_phys[r * n + c];
            }
        }
        out.push(Operation::Gate {
            gate: Gate::Unitary(mat),
            target: qs[0],
        })?;
        return Ok(0.0);
    }
    if m == 2 {
        let mut mat = [[ZERO; 4]; 4];
        for (i, row) in mat.iter_mut().enumerate() {
            row[i] = ONE;
        }
        for (r, &pr) in phys.iter().enumerate() {
            for (c, &pc) in phys.iter().enumerate() {
                mat[pr][pc] = u_phys[r * n + c];
            }
        }
        out.push(Operation::Unitary2 {
            matrix: Box::new(mat),
            qubits: [qs[0], qs[1]],
        })?;
        return Ok(0.0);
    }

    // General m >= 3: exact two-level Givens decomposition on the physical
    // subspace `phys`, leaving all padded indices untouched as identity.
    // Find G_L ... G_1 U = D  ==>  U = G_1† ... G_L† D.
    let mut work = u_phys.to_vec();
    let mut rotations: Vec<(usize, usize, Matrix2)> = Vec::new();
    for c in 0..n {
        for r in (c + 1)..n {
            let a = work[c * n + c];
            let b = work[r * n + c];
            let norm = (a.norm_sqr() + b.norm_sqr()).sqrt();
            if b.norm() <= 1e-14 * norm.max(1.0) {
                continue;
            }
            let g: Matrix2 = [[a.conj() / norm, b.conj() / norm], [-b / norm, a / norm]];
            for k in c..n {
                let x = work[c * n + k];
                let y = work[r * n + k];
                work[c * n + k] = g[0][0] * x + g[0][1] * y;
                work[r * n + k] = g[1][0] * x + g[1][1] * y;
            }
            rotations.push((phys[c], phys[r], adjoint(&g)));
        }
    }

    // 1. Diagonal phases D on each physical basis state.
    for (c, &idx) in phys.iter().enumerate() {
        let phi = work[c * n + c].arg();
        if phi.abs() > 1e-14 {
            emit_basis_phase(out, qs, idx, phi)?;
        }
    }

    // 2. Two-level unitaries G_L†, ..., G_1† in execution order.
    for (idx0, idx1, v) in rotations.into_iter().rev() {
        emit_two_level_unitary(out, qs, idx0, idx1, v)?;
    }

    Ok(0.0)
}

/// Apply phase `exp(i phi)` exclusively to basis state `|idx⟩` on `qs` (LSB first).
fn emit_basis_phase(out: &mut Circuit, qs: &[usize], idx: usize, phi: f64) -> Result<(), Error> {
    let m = qs.len();
    debug_assert!(m >= 2);
    for (bit, &q) in qs.iter().enumerate() {
        if (idx >> bit) & 1 == 0 {
            out.push(Operation::Gate {
                gate: Gate::X,
                target: q,
            })?;
        }
    }
    let controls = qs[..m - 1].to_vec();
    let target = qs[m - 1];
    out.push(Operation::MultiControlled {
        gate: Gate::Phase(phi),
        controls,
        target,
    })?;
    for (bit, &q) in qs.iter().enumerate() {
        if (idx >> bit) & 1 == 0 {
            out.push(Operation::Gate {
                gate: Gate::X,
                target: q,
            })?;
        }
    }
    Ok(())
}

/// Apply a `2 × 2` unitary `v` exclusively on the 2D subspace spanned by
/// `(|idx0⟩, |idx1⟩)` on `qs` (LSB first) using a Gray-code path of single-bit
/// steps.
fn emit_two_level_unitary(
    out: &mut Circuit,
    qs: &[usize],
    idx0: usize,
    idx1: usize,
    v: Matrix2,
) -> Result<(), Error> {
    debug_assert_ne!(idx0, idx1);
    let m = qs.len();
    let mut path = vec![idx0];
    let mut cur = idx0;
    let diff = idx0 ^ idx1;
    for bit in 0..m {
        if (diff >> bit) & 1 == 1 {
            cur ^= 1 << bit;
            path.push(cur);
        }
    }
    debug_assert_eq!(*path.last().unwrap(), idx1);
    let steps = path.len() - 1;

    // Move |idx0⟩ along the Gray path to path[steps - 1] (1 bit away from idx1).
    for s in 0..(steps - 1) {
        emit_gray_bit_flip(out, qs, path[s], path[s + 1])?;
    }

    // Apply oriented `v` on the final 1-bit pair (path[steps - 1], idx1).
    let prev = path[steps - 1];
    let target_bit = (prev ^ idx1).trailing_zeros() as usize;
    let v_oriented = if (prev >> target_bit) & 1 == 0 {
        v
    } else {
        [[v[1][1], v[1][0]], [v[0][1], v[0][0]]]
    };
    emit_controlled_1q_on_mask(out, qs, prev, target_bit, Gate::Unitary(v_oriented))?;

    // Uncompute the Gray path swaps in reverse order.
    for s in (0..(steps - 1)).rev() {
        emit_gray_bit_flip(out, qs, path[s], path[s + 1])?;
    }
    Ok(())
}

/// Swap two basis states `a` and `b` differing in exactly one bit.
fn emit_gray_bit_flip(out: &mut Circuit, qs: &[usize], a: usize, b: usize) -> Result<(), Error> {
    let target_bit = (a ^ b).trailing_zeros() as usize;
    emit_controlled_1q_on_mask(out, qs, a, target_bit, Gate::X)
}

/// Apply `gate` to `qs[target_bit]` controlled on all other qubits of `qs`
/// matching the bit pattern of `mask`.
fn emit_controlled_1q_on_mask(
    out: &mut Circuit,
    qs: &[usize],
    mask: usize,
    target_bit: usize,
    gate: Gate,
) -> Result<(), Error> {
    let mut controls = Vec::with_capacity(qs.len() - 1);
    let mut flipped = Vec::new();
    for (bit, &q) in qs.iter().enumerate() {
        if bit == target_bit {
            continue;
        }
        controls.push(q);
        if (mask >> bit) & 1 == 0 {
            flipped.push(q);
            out.push(Operation::Gate {
                gate: Gate::X,
                target: q,
            })?;
        }
    }
    out.push(
        Operation::MultiControlled {
            gate,
            controls,
            target: qs[target_bit],
        }
        .simplified(),
    )?;
    for q in flipped {
        out.push(Operation::Gate {
            gate: Gate::X,
            target: q,
        })?;
    }
    Ok(())
}

/// Backend hooks for executing any [`Operation`] of a unified [`Circuit`].
pub(crate) trait QuditExecutor {
    fn exec_one_site(&mut self, site: usize, matrix: &[C64]) -> Result<(), Error>;
    fn exec_two_site(&mut self, a: usize, b: usize, matrix: &[C64]) -> Result<(), Error>;
    fn exec_phase(&mut self, phase: f64);
    fn exec_evolve(&mut self, mpo: &QuditMpo, time: f64, steps: Option<usize>)
    -> Result<(), Error>;
}

/// Dispatch any [`Operation`] from a unified [`Circuit`] into primitive
/// single-site unitaries, two-site unitaries (tensor order `|p_a, p_b⟩`),
/// global phases, or continuous-time MPO evolutions. Shared by
/// [`QuditStatevector`](super::QuditStatevector) and [`QuditMps`](super::QuditMps).
pub(crate) fn dispatch_operation<E: QuditExecutor>(
    op: &Operation,
    dims: &[usize],
    exec: &mut E,
) -> Result<(), Error> {
    match op {
        Operation::Gate { gate, target } => {
            let m = gate.matrix();
            let flat = [m[0][0], m[0][1], m[1][0], m[1][1]];
            exec.exec_one_site(*target, &flat)
        }
        Operation::Controlled {
            gate,
            control,
            target,
        } => {
            let m = gate.matrix();
            let mut flat = [ZERO; 16];
            flat[0] = ONE;
            flat[5] = ONE;
            flat[10] = m[0][0];
            flat[11] = m[0][1];
            flat[14] = m[1][0];
            flat[15] = m[1][1];
            exec.exec_two_site(*control, *target, &flat)
        }
        Operation::Swap(a, b) => {
            let d = dims[*a];
            debug_assert_eq!(d, dims[*b]);
            let n = d * d;
            let mut flat = vec![ZERO; n * n];
            for pa in 0..d {
                for pb in 0..d {
                    flat[(pb * d + pa) * n + (pa * d + pb)] = ONE;
                }
            }
            exec.exec_two_site(*a, *b, &flat)
        }
        Operation::Unitary2 { matrix, qubits } => {
            // Unitary2 index is `2 * b(q1) + b(q0)`, which is tensor order `|p_{q1}, p_{q0}⟩`.
            let mut flat = [ZERO; 16];
            for r in 0..4 {
                for c in 0..4 {
                    flat[r * 4 + c] = matrix[r][c];
                }
            }
            exec.exec_two_site(qubits[1], qubits[0], &flat)
        }
        Operation::PauliRotation { pauli, theta } => {
            let ops = pauli.ops();
            if ops.is_empty() {
                exec.exec_phase(-theta / 2.0);
                Ok(())
            } else if ops.len() == 1 {
                let (q, p) = ops[0];
                let gate = match p {
                    Pauli::I => {
                        exec.exec_phase(-theta / 2.0);
                        return Ok(());
                    }
                    Pauli::X => Gate::Rx(*theta),
                    Pauli::Y => Gate::Ry(*theta),
                    Pauli::Z => Gate::Rz(*theta),
                };
                let m = gate.matrix();
                let flat = [m[0][0], m[0][1], m[1][0], m[1][1]];
                exec.exec_one_site(q, &flat)
            } else {
                for part in decompose_pauli_rotation(pauli, *theta) {
                    dispatch_operation(&part, dims, exec)?;
                }
                Ok(())
            }
        }
        Operation::MultiControlled { .. } | Operation::ControlledSwap { .. } => {
            let mut parts = Vec::new();
            op.decompose(&mut parts);
            for part in parts {
                dispatch_operation(&part, dims, exec)?;
            }
            Ok(())
        }
        Operation::QuditUnitary1 { target, matrix } => exec.exec_one_site(*target, matrix),
        Operation::QuditUnitary2 { sites, matrix } => {
            exec.exec_two_site(sites[0], sites[1], matrix)
        }
        Operation::QuditRotation { kind, sites, theta } => {
            let matrix = qudit_rotation_matrix(*kind, dims, sites, *theta)?;
            match *sites.as_slice() {
                [target] => exec.exec_one_site(target, &matrix),
                [a, b] => exec.exec_two_site(a, b, &matrix),
                _ => unreachable!("validated on insertion"),
            }
        }
        Operation::Evolve { mpo, time, steps } => exec.exec_evolve(mpo, *time, *steps),
        Operation::Repeat { body, count } => {
            for _ in 0..*count {
                for inner in body.ops() {
                    dispatch_operation(inner, dims, exec)?;
                }
                if body.global_phase() != 0.0 {
                    exec.exec_phase(body.global_phase());
                }
            }
            Ok(())
        }
    }
}
