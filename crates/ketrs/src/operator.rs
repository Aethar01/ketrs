//! General physics-agnostic linear [`Operator`] over discrete registers of
//! qubits (`d = 2`) or mixed-dimension qudits (`dims = [d_0, d_1, …]`).
//!
//! An [`Operator`] describes *what* acts on a register — from local tensor-product
//! terms, a qubit [`PauliSum`], a [`QuditMpo`], or a [`SparseOperator`] — while
//! compiling lazily to whichever representation an engine needs:
//! - norm-balanced sparse [`QuditMpo`] for MPS (`dmrg`, `tdvp`, `expectation`),
//! - matrix-free application for exact statevectors,
//! - binary- or Gray-encoded [`PauliSum`] (via exact factorized fast
//!   Walsh–Hadamard decomposition) for Trotterization, `Circuit::optimize`,
//!   `GpuStatevector`, and qubit hardware export.

use crate::circuit::Circuit;
use crate::error::Error;
use crate::mps::linalg::hermitian_evd;
use crate::mps::qudit::circuit::qubits_for_dim;
use crate::mps::{LocalChain, QuditMpo};
use crate::observable::{Pauli, PauliString, PauliSum};
use crate::sparse::SparseOperator;
use faer::Mat;
use num_complex::Complex64 as C64;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// Mapping from a `d`-level computational basis `{0, …, d - 1}` to bitstrings
/// on `ceil(log2(d))` qubits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// Standard binary encoding `j ↦ j`.
    #[default]
    Binary,
    /// Reflected binary Gray code `j ↦ j ^ (j >> 1)`. Adjacent basis levels
    /// `|j⟩ ↔ |j + 1⟩` differ in a single bit, reducing Pauli weight and CX
    /// count for ladder, spin-`S`, and tridiagonal operators.
    Gray,
}

impl Encoding {
    /// Encode computational basis index `j` as a qubit bitstring integer.
    #[inline]
    pub fn encode(self, j: usize) -> usize {
        match self {
            Encoding::Binary => j,
            Encoding::Gray => j ^ (j >> 1),
        }
    }

    /// Decode a qubit bitstring integer back to the computational basis index.
    #[inline]
    pub fn decode(self, mut code: usize) -> usize {
        match self {
            Encoding::Binary => code,
            Encoding::Gray => {
                let mut mask = code >> 1;
                while mask != 0 {
                    code ^= mask;
                    mask >>= 1;
                }
                code
            }
        }
    }
}

#[derive(Clone, Debug)]
enum OperatorRepr {
    Terms {
        dims: Vec<usize>,
        one_site: Vec<(usize, Vec<C64>)>,
        chains: Vec<LocalChain>,
        cached_mpo: OnceLock<QuditMpo>,
    },
    Pauli {
        n_qubits: usize,
        sum: PauliSum,
        cached_mpo: OnceLock<QuditMpo>,
    },
    Mpo(QuditMpo),
    Sparse(SparseOperator),
}

/// A general linear operator on a register of qubits (`d = 2`) or
/// mixed-dimension qudits (`dims`).
///
/// Use an `Operator` for expectation values, operator application, exact time
/// evolution, ground states (DMRG / Lanczos), and Trotterized qubit hardware
/// compilation.
#[derive(Clone, Debug)]
pub struct Operator {
    repr: OperatorRepr,
}

impl Operator {
    /// Construct an operator from local 1-site matrices and multi-site product
    /// chains `coeff * ⊗_k O_{site_k}` on a register with local dimensions `dims`.
    pub fn from_terms(
        dims: Vec<usize>,
        one_site: Vec<(usize, Vec<C64>)>,
        chains: Vec<LocalChain>,
    ) -> Result<Self, Error> {
        if dims.is_empty() {
            return Err(Error::InvalidArgument(
                "Operator requires at least one site".into(),
            ));
        }
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has dimension 0; dimensions must be >= 1"
                )));
            }
        }
        let n = dims.len();
        for &(site, ref mat) in &one_site {
            if site >= n {
                return Err(Error::QubitOutOfRange {
                    qubit: site,
                    n_qubits: n,
                });
            }
            let d = dims[site];
            if mat.len() != d * d {
                return Err(Error::InvalidArgument(format!(
                    "1-site operator on site {site} (d={d}) expects {} entries, got {}",
                    d * d,
                    mat.len()
                )));
            }
            if mat.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
                return Err(Error::InvalidArgument(
                    "operator matrix entries must be finite".into(),
                ));
            }
        }
        for chain in &chains {
            if !chain.coeff.re.is_finite() || !chain.coeff.im.is_finite() {
                return Err(Error::InvalidArgument(
                    "chain coefficient must be finite".into(),
                ));
            }
            for &(site, ref mat) in &chain.ops {
                if site >= n {
                    return Err(Error::QubitOutOfRange {
                        qubit: site,
                        n_qubits: n,
                    });
                }
                let d = dims[site];
                if mat.len() != d * d {
                    return Err(Error::InvalidArgument(format!(
                        "chain operator on site {site} (d={d}) expects {} entries, got {}",
                        d * d,
                        mat.len()
                    )));
                }
                if mat.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
                    return Err(Error::InvalidArgument(
                        "operator matrix entries must be finite".into(),
                    ));
                }
            }
        }
        Ok(Operator {
            repr: OperatorRepr::Terms {
                dims,
                one_site,
                chains,
                cached_mpo: OnceLock::new(),
            },
        })
    }

    /// Wrap a qubit [`PauliSum`] on `n_qubits` qubits (`dims = [2; n_qubits]`).
    pub fn from_pauli_sum(sum: PauliSum, n_qubits: usize) -> Result<Self, Error> {
        if n_qubits == 0 {
            return Err(Error::InvalidArgument(
                "Operator requires at least one site".into(),
            ));
        }
        if sum.min_qubits() > n_qubits {
            return Err(Error::InvalidArgument(format!(
                "PauliSum requires at least {} qubits, got {n_qubits}",
                sum.min_qubits()
            )));
        }
        Ok(Operator {
            repr: OperatorRepr::Pauli {
                n_qubits,
                sum,
                cached_mpo: OnceLock::new(),
            },
        })
    }

    /// Wrap a pre-built [`QuditMpo`].
    pub fn from_mpo(mpo: QuditMpo) -> Self {
        Operator {
            repr: OperatorRepr::Mpo(mpo),
        }
    }

    /// Wrap a qubit [`SparseOperator`].
    pub fn from_sparse(sparse: SparseOperator) -> Self {
        Operator {
            repr: OperatorRepr::Sparse(sparse),
        }
    }

    /// Per-site local Hilbert-space dimensions `[d_0, d_1, …]`.
    pub fn dims(&self) -> Vec<usize> {
        match &self.repr {
            OperatorRepr::Terms { dims, .. } => dims.clone(),
            OperatorRepr::Pauli { n_qubits, .. } => vec![2; *n_qubits],
            OperatorRepr::Mpo(mpo) => mpo.site_dims(),
            OperatorRepr::Sparse(sp) => vec![2; sp.n_qubits()],
        }
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        match &self.repr {
            OperatorRepr::Terms { dims, .. } => dims.len(),
            OperatorRepr::Pauli { n_qubits, .. } => *n_qubits,
            OperatorRepr::Mpo(mpo) => mpo.n_sites(),
            OperatorRepr::Sparse(sp) => sp.n_qubits(),
        }
    }

    /// Whether every site is a qubit (`d = 2`).
    pub fn is_qubit(&self) -> bool {
        self.dims().into_iter().all(|d| d == 2)
    }

    /// Whether all matrix entries are real.
    pub fn is_real(&self) -> bool {
        match &self.repr {
            OperatorRepr::Terms {
                one_site, chains, ..
            } => {
                one_site
                    .iter()
                    .all(|(_, m)| m.iter().all(|c| c.im.abs() <= 1e-14))
                    && chains.iter().all(|ch| {
                        ch.coeff.im.abs() <= 1e-14
                            && ch
                                .ops
                                .iter()
                                .all(|(_, m)| m.iter().all(|c| c.im.abs() <= 1e-14))
                    })
            }
            OperatorRepr::Pauli { sum, .. } => sum.terms().iter().all(|(_, p)| {
                let n_y = p.ops().iter().filter(|&&(_, pa)| pa == Pauli::Y).count();
                n_y % 2 == 0
            }),
            OperatorRepr::Mpo(mpo) => mpo.is_real(),
            OperatorRepr::Sparse(_) => false,
        }
    }

    /// Borrow the underlying [`PauliSum`] if constructed from one.
    pub fn as_pauli_sum(&self) -> Option<&PauliSum> {
        match &self.repr {
            OperatorRepr::Pauli { sum, .. } => Some(sum),
            _ => None,
        }
    }

    /// Borrow the underlying [`SparseOperator`] if constructed from one.
    pub fn as_sparse(&self) -> Option<&SparseOperator> {
        match &self.repr {
            OperatorRepr::Sparse(sp) => Some(sp),
            _ => None,
        }
    }

    /// Qubit layout assigned to each site when compiling to a qubit [`PauliSum`].
    pub fn qubit_layout(&self) -> Vec<Vec<usize>> {
        let mut layout = Vec::with_capacity(self.n_sites());
        let mut next = 0usize;
        for d in self.dims() {
            let k = qubits_for_dim(d);
            layout.push((next..next + k).collect());
            next += k;
        }
        layout
    }

    /// Compile this operator to a norm-balanced, sparse [`QuditMpo`].
    pub fn to_mpo(&self, compress_tol: f64, max_bond: Option<usize>) -> Result<QuditMpo, Error> {
        match &self.repr {
            OperatorRepr::Terms {
                dims,
                one_site,
                chains,
                ..
            } => QuditMpo::from_local_terms(dims, one_site, chains, compress_tol, max_bond),
            OperatorRepr::Pauli { n_qubits, sum, .. } => {
                pauli_sum_to_mpo(sum, *n_qubits, compress_tol, max_bond)
            }
            OperatorRepr::Mpo(mpo) => {
                if compress_tol > 0.0 || max_bond.is_some() {
                    mpo.compress(compress_tol, max_bond)
                } else {
                    Ok(mpo.clone())
                }
            }
            OperatorRepr::Sparse(_) => Err(Error::InvalidArgument(
                "cannot compile an arbitrary SparseOperator into an MPO; construct from local \
                 terms or PauliSum"
                    .into(),
            )),
        }
    }

    /// Borrow (or lazily compile and cache) a default sparse [`QuditMpo`]
    /// (`compress_tol = 1e-12`, unbounded bond dimension).
    pub fn mpo(&self) -> Result<&QuditMpo, Error> {
        match &self.repr {
            OperatorRepr::Terms {
                dims,
                one_site,
                chains,
                cached_mpo,
            } => {
                if let Some(m) = cached_mpo.get() {
                    return Ok(m);
                }
                let built = QuditMpo::from_local_terms(dims, one_site, chains, 1e-12, None)?;
                let _ = cached_mpo.set(built);
                Ok(cached_mpo.get().expect("just set"))
            }
            OperatorRepr::Pauli {
                n_qubits,
                sum,
                cached_mpo,
            } => {
                if let Some(m) = cached_mpo.get() {
                    return Ok(m);
                }
                let built = pauli_sum_to_mpo(sum, *n_qubits, 1e-12, None)?;
                let _ = cached_mpo.set(built);
                Ok(cached_mpo.get().expect("just set"))
            }
            OperatorRepr::Mpo(mpo) => Ok(mpo),
            OperatorRepr::Sparse(_) => Err(Error::InvalidArgument(
                "cannot compile an arbitrary SparseOperator into an MPO; construct from local \
                 terms or PauliSum"
                    .into(),
            )),
        }
    }

    /// Expand this operator into a dense `(D, D)` matrix in little-endian
    /// mixed-radix order (matching [`Statevector`](crate::Statevector) and Qiskit).
    pub fn to_dense_matrix(&self) -> Result<(usize, Vec<C64>), Error> {
        self.mpo()?.to_dense_matrix()
    }

    /// Expand this operator into a dense `(D, D)` matrix in big-endian
    /// `kron(O_0, O_1, …)` order.
    pub fn to_dense_matrix_msb(&self) -> Result<(usize, Vec<C64>), Error> {
        self.mpo()?.to_dense_matrix_msb()
    }

    /// Compile this Hermitian operator to a qubit [`PauliSum`] using `encoding`
    /// (`Encoding::Binary` or `Encoding::Gray`).
    ///
    /// Each `d_i`-level site is embedded into `k_i = ceil(log2(d_i))` qubits
    /// padded with zeros on unused states `d_i ≤ j < 2^{k_i}`, so the physical
    /// subspace is strictly block-diagonal with zero leakage under `exp(-iHt)`
    /// and exact eigenvalues.
    ///
    /// Uses an exact factorized fast Walsh–Hadamard transform (FWHT) per site
    /// in each local term (`O(k · 4^k)` per site), scaling to arbitrarily long
    /// chains without ever forming a full `2^N × 2^N` matrix.
    pub fn to_pauli_sum(&self, encoding: Encoding) -> Result<PauliSum, Error> {
        self.to_pauli_sum_with_tol(encoding, 1e-12)
    }

    /// Like [`to_pauli_sum`](Self::to_pauli_sum), dropping Pauli terms with
    /// magnitude `≤ tol`.
    pub fn to_pauli_sum_with_tol(&self, encoding: Encoding, tol: f64) -> Result<PauliSum, Error> {
        if !(tol >= 0.0 && tol.is_finite()) {
            return Err(Error::InvalidArgument(
                "tol must be finite and non-negative".into(),
            ));
        }
        match &self.repr {
            OperatorRepr::Pauli { sum, .. } => Ok(sum.clone()),
            OperatorRepr::Terms {
                dims,
                one_site,
                chains,
                ..
            } => terms_to_pauli_sum(dims, one_site, chains, encoding, tol),
            OperatorRepr::Mpo(_) => Err(Error::InvalidArgument(
                "cannot decompose an opaque QuditMpo into a PauliSum without local terms; \
                 construct via Operator::from_terms so local term structure is preserved"
                    .into(),
            )),
            OperatorRepr::Sparse(_) => Err(Error::InvalidArgument(
                "cannot decompose an opaque SparseOperator into a PauliSum; construct via \
                 Operator::from_terms or Operator::from_pauli_sum"
                    .into(),
            )),
        }
    }

    /// Build a Trotterized pure-qubit [`Circuit`] approximating `exp(-i H time)`
    /// via `to_pauli_sum(encoding)` + `Circuit::pauli_evolution`.
    ///
    /// The resulting circuit can be optimized with `Circuit::optimize(level=3, basis="cx")`
    /// and exported directly to OpenQASM 3 / Qiskit for qubit hardware execution.
    pub fn trotter_qubit_circuit(
        &self,
        time: f64,
        steps: usize,
        order: usize,
        encoding: Encoding,
    ) -> Result<Circuit, Error> {
        let pauli_sum = self.to_pauli_sum(encoding)?;
        let total_qubits: usize = self.qubit_layout().iter().map(Vec::len).sum();
        let mut circ = Circuit::new(total_qubits);
        circ.pauli_evolution(&pauli_sum, time, steps, order)?;
        Ok(circ)
    }
}

/// Convert a qubit [`PauliSum`] to a compressed [`QuditMpo`].
fn pauli_sum_to_mpo(
    sum: &PauliSum,
    n_qubits: usize,
    compress_tol: f64,
    max_bond: Option<usize>,
) -> Result<QuditMpo, Error> {
    let dims = vec![2; n_qubits];
    let mut one_site: Vec<(usize, Vec<C64>)> = Vec::new();
    let mut chains: Vec<LocalChain> = Vec::new();
    let pauli_mat = |p: Pauli| -> Vec<C64> {
        match p {
            Pauli::I => vec![ONE, ZERO, ZERO, ONE],
            Pauli::X => vec![ZERO, ONE, ONE, ZERO],
            Pauli::Y => vec![ZERO, C64::new(0.0, -1.0), C64::new(0.0, 1.0), ZERO],
            Pauli::Z => vec![ONE, ZERO, ZERO, -ONE],
        }
    };
    for &(coeff, ref ps) in sum.terms() {
        let ops = ps.ops();
        if ops.is_empty() {
            let mut m = vec![ZERO; 4];
            m[0] = C64::new(coeff, 0.0);
            m[3] = C64::new(coeff, 0.0);
            one_site.push((0, m));
        } else if ops.len() == 1 {
            let (q, p) = ops[0];
            let m = pauli_mat(p).into_iter().map(|v| v * coeff).collect();
            one_site.push((q, m));
        } else {
            chains.push(LocalChain {
                coeff: C64::new(coeff, 0.0),
                ops: ops.iter().map(|&(q, p)| (q, pauli_mat(p))).collect(),
            });
        }
    }
    QuditMpo::from_local_terms(&dims, &one_site, &chains, compress_tol, max_bond)
}

/// Decompose a single `d × d` matrix `mat` (encoded on `qubits` via `encoding`,
/// padded with `0` on unused states `d ≤ j < 2^k`) into sparse Pauli strings
/// `(ops_on_qubits, coeff)` using an exact in-place fast Walsh–Hadamard
/// transform (`O(k · 4^k)`).
fn site_matrix_to_paulis(
    d: usize,
    mat: &[C64],
    qubits: &[usize],
    encoding: Encoding,
    tol: f64,
) -> Vec<(Vec<(usize, Pauli)>, C64)> {
    let k = qubits.len();
    if k == 0 {
        let c = mat[0];
        return if c.norm() > tol {
            vec![(Vec::new(), c)]
        } else {
            Vec::new()
        };
    }
    let dim_q = 1usize << k;
    // Embed M into dim_q x dim_q via `encoding` (zero-padded on unused states).
    let mut a = vec![ZERO; dim_q * dim_q];
    let enc: Vec<usize> = (0..d).map(|j| encoding.encode(j)).collect();
    for r in 0..d {
        let er = enc[r];
        for c in 0..d {
            a[er * dim_q + enc[c]] = mat[r * d + c];
        }
    }

    let inv_dim = 1.0 / (dim_q as f64);
    let mut out = Vec::new();
    let mut v = vec![ZERO; dim_q];

    for x in 0..dim_q {
        for (u, slot) in v.iter_mut().enumerate() {
            *slot = a[u * dim_q + (u ^ x)];
        }
        // In-place Walsh-Hadamard transform of length `dim_q = 2^k`.
        let mut step = 1usize;
        while step < dim_q {
            let chunk = step << 1;
            let mut base = 0;
            while base < dim_q {
                for j in 0..step {
                    let u0 = v[base + j];
                    let u1 = v[base + j + step];
                    v[base + j] = u0 + u1;
                    v[base + j + step] = u0 - u1;
                }
                base += chunk;
            }
            step = chunk;
        }
        for (z, &vh) in v.iter().enumerate() {
            // Multiply by i^{popcount(x & z)} / 2^k.
            let ny = (x & z).count_ones() & 3;
            let i_pow = match ny {
                0 => ONE,
                1 => C64::new(0.0, 1.0),
                2 => -ONE,
                _ => C64::new(0.0, -1.0),
            };
            let coeff = vh * i_pow * inv_dim;
            if coeff.norm() <= tol {
                continue;
            }
            let mut ops = Vec::new();
            for (bit, &q) in qubits.iter().enumerate() {
                let xb = (x >> bit) & 1;
                let zb = (z >> bit) & 1;
                let p = match (xb, zb) {
                    (0, 0) => continue,
                    (1, 0) => Pauli::X,
                    (0, 1) => Pauli::Z,
                    _ => Pauli::Y,
                };
                ops.push((q, p));
            }
            out.push((ops, coeff));
        }
    }
    out
}

/// Multiply two row-major `d × d` matrices `a * b`.
fn matmul_local(d: usize, a: &[C64], b: &[C64]) -> Vec<C64> {
    let mut out = vec![ZERO; d * d];
    for i in 0..d {
        for k in 0..d {
            let aik = a[i * d + k];
            if aik == ZERO {
                continue;
            }
            for j in 0..d {
                out[i * d + j] += aik * b[k * d + j];
            }
        }
    }
    out
}

/// Compile local terms into a Hermitian qubit [`PauliSum`] using `encoding`.
fn terms_to_pauli_sum(
    dims: &[usize],
    one_site: &[(usize, Vec<C64>)],
    chains: &[LocalChain],
    encoding: Encoding,
    tol: f64,
) -> Result<PauliSum, Error> {
    let mut layout = Vec::with_capacity(dims.len());
    let mut next = 0usize;
    for &d in dims {
        let k = qubits_for_dim(d);
        layout.push((next..next + k).collect::<Vec<usize>>());
        next += k;
    }

    let mut accum: BTreeMap<Vec<(usize, Pauli)>, C64> = BTreeMap::new();

    // Combine 1-site operators on the same site first so fewer FWHTs run.
    let mut one_by_site: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
    for (site, mat) in one_site {
        let d = dims[*site];
        let entry = one_by_site
            .entry(*site)
            .or_insert_with(|| vec![ZERO; d * d]);
        for (dst, &src) in entry.iter_mut().zip(mat) {
            *dst += src;
        }
    }
    for (site, mat) in one_by_site {
        for (ops, c) in site_matrix_to_paulis(dims[site], &mat, &layout[site], encoding, tol) {
            *accum.entry(ops).or_insert(ZERO) += c;
        }
    }

    // Decompose each multi-site chain by factoring per site.
    for chain in chains {
        if chain.coeff.norm() <= tol {
            continue;
        }
        // Collapse any duplicate sites within the chain by matrix multiplication.
        let mut by_site: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
        for (site, mat) in &chain.ops {
            let d = dims[*site];
            match by_site.get_mut(site) {
                Some(prev) => *prev = matmul_local(d, prev, mat),
                None => {
                    by_site.insert(*site, mat.clone());
                }
            }
        }
        let mut current: Vec<(Vec<(usize, Pauli)>, C64)> = vec![(Vec::new(), chain.coeff)];
        for (site, mat) in by_site {
            let local_paulis =
                site_matrix_to_paulis(dims[site], &mat, &layout[site], encoding, tol);
            if local_paulis.is_empty() {
                current.clear();
                break;
            }
            let mut next_terms = Vec::with_capacity(current.len() * local_paulis.len());
            for (prefix_ops, prefix_c) in &current {
                for (local_ops, local_c) in &local_paulis {
                    let prod = prefix_c * local_c;
                    if prod.norm() <= tol {
                        continue;
                    }
                    let mut combined = prefix_ops.clone();
                    combined.extend_from_slice(local_ops);
                    next_terms.push((combined, prod));
                }
            }
            current = next_terms;
        }
        for (mut ops, c) in current {
            ops.sort_unstable_by_key(|&(q, _)| q);
            *accum.entry(ops).or_insert(ZERO) += c;
        }
    }

    let max_coeff = accum.values().map(|c| c.norm()).fold(0.0f64, f64::max);
    let imag_tol = 1e-9 * max_coeff.max(1.0);
    let mut sum = PauliSum::new();
    for (ops, c) in accum {
        if c.im.abs() > imag_tol {
            return Err(Error::InvalidArgument(format!(
                "to_pauli_sum requires a Hermitian operator, but Pauli term {ops:?} has imaginary \
                 coefficient {:.3e}i",
                c.im
            )));
        }
        if c.re.abs() > tol {
            let ps = PauliString::new(ops)?;
            sum.add(c.re, ps);
        }
    }
    Ok(sum)
}

/// Matrix exponential `exp(-i * dt * H)` for a small Hermitian matrix `H` (`n × n`).
fn expm_hermitian(n: usize, h: &[C64], dt: f64) -> Result<Vec<C64>, Error> {
    let mut mat = Mat::<C64>::zeros(n, n);
    let mut max_herm_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let hij = h[i * n + j];
            let hji = h[j * n + i];
            max_herm_err = max_herm_err.max((hij - hji.conj()).norm());
            mat[(i, j)] = (hij + hji.conj()) * 0.5;
        }
    }
    let scale = h.iter().map(|c| c.norm()).fold(0.0f64, f64::max).max(1.0);
    if max_herm_err > 1e-8 * scale {
        return Err(Error::InvalidArgument(format!(
            "trotter_evolution requires Hermitian local terms (max asymmetry {max_herm_err:.3e})"
        )));
    }
    let (vals, vecs) = hermitian_evd(mat.as_ref());
    let mut u = vec![ZERO; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = ZERO;
            for k in 0..n {
                acc += vecs[(i, k)] * C64::cis(-dt * vals[k]) * vecs[(j, k)].conj();
            }
            u[i * n + j] = acc;
        }
    }
    Ok(u)
}

impl Circuit {
    /// Append a Trotter–Suzuki product formula for `exp(-i op * time)` (`steps`
    /// steps of `order` 1, 2, or any higher even Suzuki order).
    ///
    /// - On pure-qubit circuits (`self.is_qubit()` and `op.is_qubit()`),
    ///   lowers via [`PauliSum`] and [`Circuit::pauli_evolution`] (supports
    ///   arbitrary multi-qubit terms).
    /// - On mixed-dimension circuits, exponentiates each 1-site and 2-site local
    ///   term natively into exact mixed-dimension gates (which run natively on
    ///   `QuditStatevector` / `QuditMps` and lower to qubits via
    ///   [`to_qubit_circuit_with`](Circuit::to_qubit_circuit_with)). For
    ///   `>= 3`-site mixed-dimension terms targeting qubit hardware, use
    ///   [`Operator::trotter_qubit_circuit`].
    pub fn trotter_evolution(
        &mut self,
        op: &Operator,
        time: f64,
        steps: usize,
        order: usize,
    ) -> Result<&mut Self, Error> {
        if !time.is_finite() {
            return Err(Error::InvalidArgument(
                "evolution time must be finite".into(),
            ));
        }
        if order == 0 || (order > 1 && order % 2 == 1) {
            return Err(Error::InvalidArgument(format!(
                "Trotter order must be 1 or even, got {order}"
            )));
        }
        if steps == 0 {
            return Err(Error::InvalidArgument(
                "Trotter steps must be at least 1".into(),
            ));
        }
        if op.dims().as_slice() != self.dims() {
            return Err(Error::InvalidArgument(format!(
                "operator dims {:?} do not match circuit dims {:?}",
                op.dims(),
                self.dims()
            )));
        }
        if self.is_qubit() {
            let ps = op.to_pauli_sum(Encoding::Binary)?;
            return self.pauli_evolution(&ps, time, steps, order);
        }

        // Mixed-dimension native 1-/2-site Trotterization.
        let OperatorRepr::Terms {
            dims,
            one_site,
            chains,
            ..
        } = &op.repr
        else {
            return Err(Error::InvalidArgument(
                "mixed-dimension trotter_evolution requires an Operator built via \
                 Operator::from_terms"
                    .into(),
            ));
        };

        // Group local terms into 1-site Hermitian matrices and 2-site Hermitian matrices.
        enum LocalTerm {
            One(usize, usize, Vec<C64>),
            Two(usize, usize, usize, Vec<C64>),
        }
        let mut local_terms: Vec<LocalTerm> = Vec::new();
        let mut one_map: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
        for (site, mat) in one_site {
            let d = dims[*site];
            let entry = one_map.entry(*site).or_insert_with(|| vec![ZERO; d * d]);
            for (dst, &src) in entry.iter_mut().zip(mat) {
                *dst += src;
            }
        }
        for (site, mat) in one_map {
            local_terms.push(LocalTerm::One(site, dims[site], mat));
        }

        let mut two_map: BTreeMap<(usize, usize), Vec<C64>> = BTreeMap::new();
        for chain in chains {
            let mut by_site: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
            for (site, mat) in &chain.ops {
                let d = dims[*site];
                match by_site.get_mut(site) {
                    Some(prev) => *prev = matmul_local(d, prev, mat),
                    None => {
                        by_site.insert(*site, mat.clone());
                    }
                }
            }
            let sites: Vec<usize> = by_site.keys().copied().collect();
            match sites.as_slice() {
                [] => {
                    let gp = self.global_phase() - chain.coeff.re * time;
                    self.set_global_phase(gp);
                }
                &[s] => {
                    let d = dims[s];
                    let m = by_site[&s].iter().map(|&v| v * chain.coeff).collect();
                    local_terms.push(LocalTerm::One(s, d, m));
                }
                &[a, b] => {
                    let da = dims[a];
                    let db = dims[b];
                    let n = da * db;
                    let ma = &by_site[&a];
                    let mb = &by_site[&b];
                    let entry = two_map.entry((a, b)).or_insert_with(|| vec![ZERO; n * n]);
                    for ia in 0..da {
                        for ja in 0..da {
                            let va = ma[ia * da + ja] * chain.coeff;
                            if va == ZERO {
                                continue;
                            }
                            for ib in 0..db {
                                for jb in 0..db {
                                    entry[(ia * db + ib) * n + (ja * db + jb)] +=
                                        va * mb[ib * db + jb];
                                }
                            }
                        }
                    }
                }
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "native mixed-dimension trotter_evolution supports 1- and 2-site terms \
                         (found {}-site term on {sites:?}); use Operator::trotter_qubit_circuit \
                         to Trotterize arbitrary multi-site terms onto qubits",
                        sites.len()
                    )));
                }
            }
        }
        for ((a, b), mat) in two_map {
            local_terms.push(LocalTerm::Two(a, b, dims[a] * dims[b], mat));
        }

        fn apply_suzuki(
            circ: &mut Circuit,
            terms: &[LocalTerm],
            dt: f64,
            order: usize,
        ) -> Result<(), Error> {
            let emit = |c: &mut Circuit, t: &LocalTerm, step_dt: f64| -> Result<(), Error> {
                match t {
                    LocalTerm::One(site, d, h) => {
                        let u = expm_hermitian(*d, h, step_dt)?;
                        c.qudit_unitary(u, *site)?;
                    }
                    LocalTerm::Two(a, b, n, h) => {
                        let u = expm_hermitian(*n, h, step_dt)?;
                        c.two_site_unitary(u, *a, *b)?;
                    }
                }
                Ok(())
            };
            match order {
                1 => {
                    for t in terms {
                        emit(circ, t, dt)?;
                    }
                }
                2 => {
                    let Some((last, rest)) = terms.split_last() else {
                        return Ok(());
                    };
                    for t in rest {
                        emit(circ, t, 0.5 * dt)?;
                    }
                    emit(circ, last, dt)?;
                    for t in rest.iter().rev() {
                        emit(circ, t, 0.5 * dt)?;
                    }
                }
                _ => {
                    let p = 1.0 / (4.0 - 4f64.powf(1.0 / (order as f64 - 1.0)));
                    for scale in [p, p, 1.0 - 4.0 * p, p, p] {
                        apply_suzuki(circ, terms, scale * dt, order - 2)?;
                    }
                }
            }
            Ok(())
        }

        let dt = time / steps as f64;
        for _ in 0..steps {
            apply_suzuki(self, &local_terms, dt, order)?;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mps::qudit::QuditStatevector;
    use crate::statevector::Statevector;

    fn spin_z(d: usize) -> Vec<C64> {
        let s = (d as f64 - 1.0) / 2.0;
        let mut m = vec![ZERO; d * d];
        for j in 0..d {
            m[j * d + j] = C64::new(s - j as f64, 0.0);
        }
        m
    }

    fn spin_x(d: usize) -> Vec<C64> {
        let s = (d as f64 - 1.0) / 2.0;
        let mut m = vec![ZERO; d * d];
        for k in 0..d.saturating_sub(1) {
            let mv = s - (k as f64 + 1.0);
            let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
            m[k * d + (k + 1)] = C64::new(c, 0.0);
            m[(k + 1) * d + k] = C64::new(c, 0.0);
        }
        m
    }

    #[test]
    fn gray_encoding_round_trips_and_adjacent_differ_by_one_bit() {
        for j in 0..32usize {
            let g = Encoding::Gray.encode(j);
            assert_eq!(Encoding::Gray.decode(g), j);
            if j > 0 {
                let prev = Encoding::Gray.encode(j - 1);
                assert_eq!((g ^ prev).count_ones(), 1);
            }
        }
    }

    #[test]
    fn operator_to_pauli_sum_binary_and_gray_match_native_evolution() {
        let dims = vec![2, 3, 5]; // 1 + 2 + 3 = 6 qubits
        let op = Operator::from_terms(
            dims.clone(),
            vec![(0, spin_z(2)), (1, spin_x(3)), (2, spin_z(5))],
            vec![
                LocalChain {
                    coeff: C64::new(0.7, 0.0),
                    ops: vec![(0, spin_x(2)), (1, spin_z(3))],
                },
                LocalChain {
                    coeff: C64::new(-0.5, 0.0),
                    ops: vec![(0, spin_x(2)), (1, spin_x(3)), (2, spin_x(5))],
                },
            ],
        )
        .unwrap();

        let mpo = op.mpo().unwrap();
        let mut sv_native = QuditStatevector::product_state(&dims, &[1, 1, 2]).unwrap();
        let e_native = sv_native.expectation(mpo).unwrap();
        sv_native.evolve(mpo, 0.3).unwrap();
        let amps_native = sv_native.amplitudes();

        for encoding in [Encoding::Binary, Encoding::Gray] {
            let ps = op.to_pauli_sum(encoding).unwrap();
            let q_init = encoding.encode(1) | (encoding.encode(1) << 1) | (encoding.encode(2) << 3);
            let mut sv_q = Statevector::basis(6, q_init);
            let e_q = sv_q.expectation(&ps).unwrap();
            assert!(
                (e_q - e_native).abs() < 1e-11,
                "{encoding:?} expectation mismatch: {e_q} vs {e_native}"
            );
            sv_q.evolve(&ps, 0.3).unwrap();

            // Check exact amplitude agreement across all 30 physical states and 0 on padded states.
            let mut padded_w = 0.0;
            for q_idx in 0..(1usize << 6) {
                let p0 = encoding.decode(q_idx & 1);
                let p1 = encoding.decode((q_idx >> 1) & 3);
                let p2 = encoding.decode((q_idx >> 3) & 7);
                if p0 < dims[0] && p1 < dims[1] && p2 < dims[2] {
                    let le = p0 + dims[0] * (p1 + dims[1] * p2);
                    assert!(
                        (sv_q.amplitudes()[q_idx] - amps_native[le]).norm() < 1e-10,
                        "{encoding:?} amplitude mismatch at ({p0},{p1},{p2})"
                    );
                } else {
                    padded_w += sv_q.amplitudes()[q_idx].norm_sqr();
                }
            }
            assert!(
                padded_w < 1e-22,
                "{encoding:?} leaked into padded states: {padded_w}"
            );
        }

        // Trotterized qubit circuit converges to exact evolution too.
        let trotter = op
            .trotter_qubit_circuit(0.3, 12, 2, Encoding::Gray)
            .unwrap();
        let mut init_c = Circuit::from_dims(dims.clone()).unwrap();
        init_c.set_basis(&[1, 1, 2]).unwrap();
        let mut full = init_c.to_qubit_circuit_with(Encoding::Gray).unwrap();
        full.extend(&trotter).unwrap();
        let sv_trotter = Statevector::from_circuit(&full);
        let mut max_diff = 0.0f64;
        for p0 in 0..dims[0] {
            for p1 in 0..dims[1] {
                for p2 in 0..dims[2] {
                    let q_idx = Encoding::Gray.encode(p0)
                        | (Encoding::Gray.encode(p1) << 1)
                        | (Encoding::Gray.encode(p2) << 3);
                    let le = p0 + dims[0] * (p1 + dims[1] * p2);
                    max_diff =
                        max_diff.max((sv_trotter.amplitudes()[q_idx] - amps_native[le]).norm());
                }
            }
        }
        assert!(max_diff < 1e-4, "Gray Trotter error {max_diff}");
    }

    #[test]
    fn circuit_native_mixed_dim_trotter_matches_exact() {
        let dims = vec![2, 3, 4];
        let op = Operator::from_terms(
            dims.clone(),
            vec![(0, spin_z(2)), (1, spin_x(3)), (2, spin_z(4))],
            vec![
                LocalChain {
                    coeff: C64::new(0.6, 0.0),
                    ops: vec![(0, spin_x(2)), (1, spin_z(3))],
                },
                LocalChain {
                    coeff: C64::new(-0.4, 0.0),
                    ops: vec![(1, spin_x(3)), (2, spin_x(4))],
                },
            ],
        )
        .unwrap();

        let mut sv_exact = QuditStatevector::product_state(&dims, &[0, 1, 2]).unwrap();
        sv_exact.evolve(op.mpo().unwrap(), 0.25).unwrap();

        let mut circ = Circuit::from_dims(dims.clone()).unwrap();
        circ.set_basis(&[0, 1, 2]).unwrap();
        circ.trotter_evolution(&op, 0.25, 10, 2).unwrap();
        let sv_trotter = QuditStatevector::from_circuit(&circ).unwrap();

        let err: f64 = sv_exact
            .amplitudes()
            .iter()
            .zip(sv_trotter.amplitudes().iter())
            .map(|(a, b)| (a - b).norm_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(err < 1e-4, "native mixed-dim Trotter error: {err}");
    }
}
