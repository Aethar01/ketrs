//! Python bindings for `Operator`, `QuditMpo`, and shared mixed-dimension helpers.

use super::{PyCircuit, PyPauliSum, PySparseOperator, to_py_err};
use ketrs::{
    Complex64 as C64, Encoding, LocalChain, Operator, QuditMpo, QuditMpoDenseSite,
    QuditMpoRealSite, QuditMps, QuditMpsRealSite, QuditMpsSite, QuditStatevector,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence, PyTuple};

/// Parse `"binary"` or `"gray"` encoding name.
pub(crate) fn parse_encoding(name: &str) -> PyResult<Encoding> {
    match name.to_ascii_lowercase().as_str() {
        "binary" => Ok(Encoding::Binary),
        "gray" => Ok(Encoding::Gray),
        _ => Err(PyValueError::new_err(format!(
            "encoding must be 'binary' or 'gray', got {name:?}"
        ))),
    }
}

/// Anything that compiles to a [`QuditMpo`]: a `QuditMpo` or an `Operator`.
#[derive(FromPyObject)]
pub(crate) enum MpoOrOp {
    Mpo(PyQuditMpo),
    Op(PyOperator),
}

impl MpoOrOp {
    pub(crate) fn into_mpo(self, py: Python<'_>) -> PyResult<QuditMpo> {
        match self {
            MpoOrOp::Mpo(m) => Ok(m.inner),
            MpoOrOp::Op(o) => py.detach(|| o.inner.mpo().cloned()).map_err(to_py_err),
        }
    }
}

/// Scalar coefficient accepted from Python (`int`, `float`, or `complex`).
#[derive(FromPyObject)]
enum ScalarArg {
    Real(f64),
    Complex(C64),
}

impl ScalarArg {
    fn into_c64(self) -> C64 {
        match self {
            ScalarArg::Real(x) => C64::new(x, 0.0),
            ScalarArg::Complex(c) => c,
        }
    }
}

/// Extract a 2D NumPy array (`float64` or `complex128`) as row-major `Vec<C64>`.
pub(crate) fn extract_2d_c64(obj: &Bound<'_, PyAny>, expected_d: usize) -> PyResult<Vec<C64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        if shape[0] != expected_d || shape[1] != expected_d {
            return Err(PyValueError::new_err(format!(
                "expected ({expected_d}, {expected_d}) operator matrix, got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(expected_d * expected_d);
        for i in 0..expected_d {
            for j in 0..expected_d {
                out.push(C64::new(view[[i, j]], 0.0));
            }
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, C64>>() {
        let shape = arr.shape();
        if shape[0] != expected_d || shape[1] != expected_d {
            return Err(PyValueError::new_err(format!(
                "expected ({expected_d}, {expected_d}) operator matrix, got ({}, {})",
                shape[0], shape[1]
            )));
        }
        let view = arr.as_array();
        let mut out = Vec::with_capacity(expected_d * expected_d);
        for i in 0..expected_d {
            for j in 0..expected_d {
                out.push(view[[i, j]]);
            }
        }
        return Ok(out);
    }
    // Fallback: convert via numpy.asarray(obj, dtype=np.complex128).
    let py = obj.py();
    let np = py.import("numpy")?;
    let c128 = np.getattr("complex128")?;
    let converted = np.call_method1("asarray", (obj, c128))?;
    let arr: PyReadonlyArray2<'_, C64> = converted.extract()?;
    let shape = arr.shape();
    if shape[0] != expected_d || shape[1] != expected_d {
        return Err(PyValueError::new_err(format!(
            "expected ({expected_d}, {expected_d}) operator matrix, got ({}, {})",
            shape[0], shape[1]
        )));
    }
    let view = arr.as_array();
    let mut out = Vec::with_capacity(expected_d * expected_d);
    for i in 0..expected_d {
        for j in 0..expected_d {
            out.push(view[[i, j]]);
        }
    }
    Ok(out)
}

/// Extract a 4D NumPy array `(wL, wR, d, d)` into either real or complex site data.
enum RawMpoSite {
    Real(QuditMpoRealSite),
    Complex(QuditMpoDenseSite),
}

fn extract_mpo_site(obj: &Bound<'_, PyAny>) -> PyResult<RawMpoSite> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray4<'_, f64>>() {
        let s = arr.shape();
        if s[2] != s[3] {
            return Err(PyValueError::new_err(format!(
                "MPO tensor physical dimensions must be equal, got ({}, {})",
                s[2], s[3]
            )));
        }
        let view = arr.as_array();
        let mut data = Vec::with_capacity(s[0] * s[1] * s[2] * s[3]);
        for a in 0..s[0] {
            for b in 0..s[1] {
                for p in 0..s[2] {
                    for q in 0..s[3] {
                        data.push(view[[a, b, p, q]]);
                    }
                }
            }
        }
        return Ok(RawMpoSite::Real(QuditMpoRealSite {
            left: s[0],
            right: s[1],
            phys: s[2],
            data,
        }));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray4<'_, C64>>() {
        let s = arr.shape();
        if s[2] != s[3] {
            return Err(PyValueError::new_err(format!(
                "MPO tensor physical dimensions must be equal, got ({}, {})",
                s[2], s[3]
            )));
        }
        let view = arr.as_array();
        let mut data = Vec::with_capacity(s[0] * s[1] * s[2] * s[3]);
        for a in 0..s[0] {
            for b in 0..s[1] {
                for p in 0..s[2] {
                    for q in 0..s[3] {
                        data.push(view[[a, b, p, q]]);
                    }
                }
            }
        }
        return Ok(RawMpoSite::Complex(QuditMpoDenseSite {
            left: s[0],
            right: s[1],
            phys: s[2],
            data,
        }));
    }
    let py = obj.py();
    let np = py.import("numpy")?;
    let c128 = np.getattr("complex128")?;
    let converted = np.call_method1("asarray", (obj, c128))?;
    let arr: PyReadonlyArray4<'_, C64> = converted.extract()?;
    let s = arr.shape();
    if s[2] != s[3] {
        return Err(PyValueError::new_err(format!(
            "MPO tensor physical dimensions must be equal, got ({}, {})",
            s[2], s[3]
        )));
    }
    let view = arr.as_array();
    let mut data = Vec::with_capacity(s[0] * s[1] * s[2] * s[3]);
    for a in 0..s[0] {
        for b in 0..s[1] {
            for p in 0..s[2] {
                for q in 0..s[3] {
                    data.push(view[[a, b, p, q]]);
                }
            }
        }
    }
    Ok(RawMpoSite::Complex(QuditMpoDenseSite {
        left: s[0],
        right: s[1],
        phys: s[2],
        data,
    }))
}

fn build_mpo_from_py_tensors(tensors: &Bound<'_, PySequence>) -> PyResult<QuditMpo> {
    let n = tensors.len()?;
    let mut raw = Vec::with_capacity(n);
    let mut all_real = true;
    for i in 0..n {
        let item = tensors.get_item(i)?;
        let site = extract_mpo_site(&item)?;
        if matches!(site, RawMpoSite::Complex(_)) {
            all_real = false;
        }
        raw.push(site);
    }
    if all_real {
        let real_sites = raw
            .into_iter()
            .map(|r| match r {
                RawMpoSite::Real(s) => s,
                RawMpoSite::Complex(_) => unreachable!(),
            })
            .collect();
        QuditMpo::from_real_tensors(real_sites).map_err(to_py_err)
    } else {
        let dense_sites = raw
            .into_iter()
            .map(|r| match r {
                RawMpoSite::Complex(s) => s,
                RawMpoSite::Real(s) => QuditMpoDenseSite {
                    left: s.left,
                    right: s.right,
                    phys: s.phys,
                    data: s.data.into_iter().map(|v| C64::new(v, 0.0)).collect(),
                },
            })
            .collect();
        QuditMpo::from_dense_tensors(dense_sites).map_err(to_py_err)
    }
}

/// Extract a 3D NumPy array `(chi_L, d, chi_R)` into either real or complex MPS site data.
enum RawMpsSite {
    Real(QuditMpsRealSite),
    Complex(QuditMpsSite),
}

fn extract_mps_site(obj: &Bound<'_, PyAny>) -> PyResult<RawMpsSite> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let s = arr.shape();
        let view = arr.as_array();
        let mut data = Vec::with_capacity(s[0] * s[1] * s[2]);
        for l in 0..s[0] {
            for p in 0..s[1] {
                for r in 0..s[2] {
                    data.push(view[[l, p, r]]);
                }
            }
        }
        return Ok(RawMpsSite::Real(QuditMpsRealSite {
            left: s[0],
            phys: s[1],
            right: s[2],
            data,
        }));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, C64>>() {
        let s = arr.shape();
        let view = arr.as_array();
        let mut data = Vec::with_capacity(s[0] * s[1] * s[2]);
        for l in 0..s[0] {
            for p in 0..s[1] {
                for r in 0..s[2] {
                    data.push(view[[l, p, r]]);
                }
            }
        }
        return Ok(RawMpsSite::Complex(QuditMpsSite {
            left: s[0],
            phys: s[1],
            right: s[2],
            data,
        }));
    }
    let py = obj.py();
    let np = py.import("numpy")?;
    let c128 = np.getattr("complex128")?;
    let converted = np.call_method1("asarray", (obj, c128))?;
    let arr: PyReadonlyArray3<'_, C64> = converted.extract()?;
    let s = arr.shape();
    let view = arr.as_array();
    let mut data = Vec::with_capacity(s[0] * s[1] * s[2]);
    for l in 0..s[0] {
        for p in 0..s[1] {
            for r in 0..s[2] {
                data.push(view[[l, p, r]]);
            }
        }
    }
    Ok(RawMpsSite::Complex(QuditMpsSite {
        left: s[0],
        phys: s[1],
        right: s[2],
        data,
    }))
}

pub(crate) fn build_mps_from_py_tensors(tensors: &Bound<'_, PySequence>) -> PyResult<QuditMps> {
    let n = tensors.len()?;
    let mut raw = Vec::with_capacity(n);
    let mut all_real = true;
    for i in 0..n {
        let item = tensors.get_item(i)?;
        let site = extract_mps_site(&item)?;
        if matches!(site, RawMpsSite::Complex(_)) {
            all_real = false;
        }
        raw.push(site);
    }
    if all_real {
        let real_sites = raw
            .into_iter()
            .map(|r| match r {
                RawMpsSite::Real(s) => s,
                RawMpsSite::Complex(_) => unreachable!(),
            })
            .collect();
        QuditMps::from_real_tensors(real_sites).map_err(to_py_err)
    } else {
        let sites = raw
            .into_iter()
            .map(|r| match r {
                RawMpsSite::Complex(s) => s,
                RawMpsSite::Real(s) => QuditMpsSite {
                    left: s.left,
                    phys: s.phys,
                    right: s.right,
                    data: s.data.into_iter().map(|v| C64::new(v, 0.0)).collect(),
                },
            })
            .collect();
        QuditMps::from_tensors(sites).map_err(to_py_err)
    }
}

/// Parse `one_site_ops` from Python:
/// - `dict[int, ndarray]`
/// - sequence of `(site, ndarray)` 2-tuples
/// - sequence of length `n` of `None | ndarray`
fn parse_one_site_ops(obj: &Bound<'_, PyAny>, dims: &[usize]) -> PyResult<Vec<(usize, Vec<C64>)>> {
    let n = dims.len();
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            if v.is_none() {
                continue;
            }
            let site: usize = k.extract()?;
            if site >= n {
                return Err(PyValueError::new_err(format!(
                    "one_site_ops site {site} out of range for {n} sites"
                )));
            }
            out.push((site, extract_2d_c64(&v, dims[site])?));
        }
        return Ok(out);
    }
    let seq = obj.cast::<PySequence>()?;
    let len = seq.len()?;
    if len == 0 {
        return Ok(Vec::new());
    }
    // Check if the first non-None item is a 2-tuple `(site, matrix)`.
    let mut is_pair_list = false;
    for i in 0..len {
        let item = seq.get_item(i)?;
        if item.is_none() {
            continue;
        }
        if let Ok(tup) = item.cast::<PyTuple>()
            && tup.len() == 2
            && tup.get_item(0)?.extract::<usize>().is_ok()
        {
            is_pair_list = true;
        }
        break;
    }
    if is_pair_list {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let item = seq.get_item(i)?;
            let tup = item.cast::<PyTuple>()?;
            if tup.len() != 2 {
                return Err(PyValueError::new_err(
                    "expected (site, matrix) 2-tuple in one_site_ops",
                ));
            }
            let site: usize = tup.get_item(0)?.extract()?;
            if site >= n {
                return Err(PyValueError::new_err(format!(
                    "one_site_ops site {site} out of range for {n} sites"
                )));
            }
            out.push((site, extract_2d_c64(&tup.get_item(1)?, dims[site])?));
        }
        Ok(out)
    } else {
        if len != n {
            return Err(PyValueError::new_err(format!(
                "one_site_ops sequence must have length {n} (or be (site, matrix) tuples), got {len}"
            )));
        }
        let mut out = Vec::new();
        for (site, &d) in dims.iter().enumerate() {
            let item = seq.get_item(site)?;
            if !item.is_none() {
                out.push((site, extract_2d_c64(&item, d)?));
            }
        }
        Ok(out)
    }
}

/// Parse one chain from Python:
/// - `(coeff, [(site, op), ...])`
/// - `[(site, op), ...]`
/// - `(start_site, [op_0, op_1, ...])`
/// - `(coeff, start_site, [op_0, op_1, ...])`
fn parse_local_chain(item: &Bound<'_, PyAny>, dims: &[usize]) -> PyResult<LocalChain> {
    let n = dims.len();
    let parse_pairs = |seq: &Bound<'_, PySequence>| -> PyResult<Vec<(usize, Vec<C64>)>> {
        let len = seq.len()?;
        let mut ops = Vec::with_capacity(len);
        for i in 0..len {
            let entry = seq.get_item(i)?;
            let tup = entry.cast::<PyTuple>()?;
            if tup.len() != 2 {
                return Err(PyValueError::new_err(
                    "expected (site, op_matrix) pair inside local_chain",
                ));
            }
            let site: usize = tup.get_item(0)?.extract()?;
            if site >= n {
                return Err(PyValueError::new_err(format!(
                    "local_chain site {site} out of range for {n} sites"
                )));
            }
            ops.push((site, extract_2d_c64(&tup.get_item(1)?, dims[site])?));
        }
        Ok(ops)
    };
    let parse_contiguous =
        |start: usize, seq: &Bound<'_, PySequence>| -> PyResult<Vec<(usize, Vec<C64>)>> {
            let len = seq.len()?;
            if start + len > n {
                return Err(PyValueError::new_err(format!(
                    "contiguous local_chain starting at {start} with length {len} exceeds {n} sites"
                )));
            }
            let mut ops = Vec::with_capacity(len);
            for k in 0..len {
                let site = start + k;
                let mat = seq.get_item(k)?;
                ops.push((site, extract_2d_c64(&mat, dims[site])?));
            }
            Ok(ops)
        };

    if let Ok(tup) = item.cast::<PyTuple>() {
        if tup.len() == 3 {
            // (coeff, start_site, [op_0, ...])
            let coeff = tup.get_item(0)?.extract::<ScalarArg>()?.into_c64();
            let start: usize = tup.get_item(1)?.extract()?;
            let ops_obj = tup.get_item(2)?;
            let ops_seq = ops_obj.cast::<PySequence>()?;
            return Ok(LocalChain {
                coeff,
                ops: parse_contiguous(start, ops_seq)?,
            });
        }
        if tup.len() == 2 {
            let first = tup.get_item(0)?;
            let second = tup.get_item(1)?;
            if let Ok(ops_seq) = second.cast::<PySequence>() {
                // Distinguish (coeff, [(site, op), ...]) from (start_site, [op_0, ...]).
                let is_pair_seq = if ops_seq.len()? > 0 {
                    let head = ops_seq.get_item(0)?;
                    head.cast::<PyTuple>().is_ok_and(|t| {
                        t.len() == 2 && t.get_item(0).and_then(|x| x.extract::<usize>()).is_ok()
                    })
                } else {
                    true
                };
                if is_pair_seq {
                    let coeff = first.extract::<ScalarArg>()?.into_c64();
                    return Ok(LocalChain {
                        coeff,
                        ops: parse_pairs(ops_seq)?,
                    });
                } else {
                    let start: usize = first.extract()?;
                    return Ok(LocalChain {
                        coeff: C64::new(1.0, 0.0),
                        ops: parse_contiguous(start, ops_seq)?,
                    });
                }
            }
        }
    }

    // Fallback: list/sequence of `(site, op)` pairs with implicit coeff = 1.0.
    let seq = item.cast::<PySequence>()?;
    Ok(LocalChain {
        coeff: C64::new(1.0, 0.0),
        ops: parse_pairs(seq)?,
    })
}

/// General physics-agnostic linear operator over discrete registers of qubits
/// (`d = 2`) or mixed-dimension qudits (`dims = [d_0, d_1, ...]`).
///
/// Compiles lazily to whatever representation an engine needs:
/// - norm-balanced sparse `MPO` for `MPS` (`dmrg`, `tdvp`, `expectation`),
/// - matrix-free application for `Statevector`,
/// - binary- or Gray-encoded `PauliSum` for Trotterization and hardware export.
#[pyclass(name = "Operator", module = "ketrs", frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct PyOperator {
    pub(crate) inner: Operator,
}

#[pymethods]
impl PyOperator {
    /// Construct an `Operator` from local 1-site matrices and multi-site chains
    /// on a register with local dimensions `dims`.
    #[staticmethod]
    #[pyo3(signature = (dims, one_site_ops=None, local_chains=None))]
    fn from_terms(
        dims: Vec<usize>,
        one_site_ops: Option<&Bound<'_, PyAny>>,
        local_chains: Option<&Bound<'_, PySequence>>,
    ) -> PyResult<Self> {
        let h1 = match one_site_ops {
            Some(obj) => parse_one_site_ops(obj, &dims)?,
            None => Vec::new(),
        };
        let chains = match local_chains {
            Some(seq) => {
                let len = seq.len()?;
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    out.push(parse_local_chain(&seq.get_item(i)?, &dims)?);
                }
                out
            }
            None => Vec::new(),
        };
        Ok(PyOperator {
            inner: Operator::from_terms(dims, h1, chains).map_err(to_py_err)?,
        })
    }

    /// Wrap a qubit `PauliSum` as an `Operator` on `n_qubits` sites (defaults to
    /// `pauli_sum.n_qubits`).
    #[staticmethod]
    #[pyo3(signature = (pauli_sum, n_qubits=None))]
    fn from_pauli_sum(pauli_sum: PyRef<'_, PyPauliSum>, n_qubits: Option<usize>) -> PyResult<Self> {
        let n = n_qubits.unwrap_or_else(|| pauli_sum.inner.min_qubits().max(1));
        Ok(PyOperator {
            inner: Operator::from_pauli_sum(pauli_sum.inner.clone(), n).map_err(to_py_err)?,
        })
    }

    /// Wrap a pre-built `MPO` as an `Operator`.
    #[staticmethod]
    fn from_mpo(mpo: PyRef<'_, PyQuditMpo>) -> Self {
        PyOperator {
            inner: Operator::from_mpo(mpo.inner.clone()),
        }
    }

    /// Wrap a qubit `SparseOperator` as an `Operator`.
    #[staticmethod]
    fn from_sparse(sparse: PyRef<'_, PySparseOperator>) -> Self {
        PyOperator {
            inner: Operator::from_sparse((*sparse.inner).clone()),
        }
    }

    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.inner.dims()
    }

    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    #[getter]
    fn is_qubit(&self) -> bool {
        self.inner.is_qubit()
    }

    #[getter]
    fn is_real(&self) -> bool {
        self.inner.is_real()
    }

    /// Qubit layout assigned to each site when compiling to a qubit `PauliSum`.
    fn qubit_layout(&self) -> Vec<Vec<usize>> {
        self.inner.qubit_layout()
    }

    /// Compile this operator to a norm-balanced, sparse `MPO`.
    #[pyo3(signature = (compress_tol=1e-12, max_bond=None))]
    fn to_mpo(
        &self,
        py: Python<'_>,
        compress_tol: f64,
        max_bond: Option<usize>,
    ) -> PyResult<PyQuditMpo> {
        let op = &self.inner;
        let mpo = py
            .detach(|| op.to_mpo(compress_tol, max_bond))
            .map_err(to_py_err)?;
        Ok(PyQuditMpo { inner: mpo })
    }

    /// Compile this Hermitian operator to a qubit `PauliSum` via exact
    /// factorized fast Walsh-Hadamard decomposition (`encoding="binary"` or `"gray"`).
    #[pyo3(signature = (encoding="binary", tol=1e-12))]
    fn to_pauli_sum(&self, py: Python<'_>, encoding: &str, tol: f64) -> PyResult<PyPauliSum> {
        let enc = parse_encoding(encoding)?;
        let op = &self.inner;
        let sum = py
            .detach(|| op.to_pauli_sum_with_tol(enc, tol))
            .map_err(to_py_err)?;
        Ok(PyPauliSum { inner: sum })
    }

    /// Expand this operator into a dense `(D, D)` NumPy matrix (`order="lsb"`
    /// default, matching `Statevector` and Qiskit; pass `order="msb"` for
    /// forward `np.kron(O_0, O_1, ...)` order).
    #[pyo3(signature = (order="lsb"))]
    fn to_matrix<'py>(&self, py: Python<'py>, order: &str) -> PyResult<Bound<'py, PyAny>> {
        let mpo = self.inner.mpo().map_err(to_py_err)?;
        mpo_to_py_matrix(py, mpo, order)
    }

    /// Build a Trotterized pure-qubit `Circuit` approximating `exp(-i H time)`
    /// via `to_pauli_sum(encoding)` + `pauli_evolution`.
    #[pyo3(signature = (time, steps=1, order=2, encoding="binary"))]
    fn trotter_qubit_circuit(
        &self,
        py: Python<'_>,
        time: f64,
        steps: usize,
        order: usize,
        encoding: &str,
    ) -> PyResult<PyCircuit> {
        let enc = parse_encoding(encoding)?;
        let op = &self.inner;
        let circ = py
            .detach(|| op.trotter_qubit_circuit(time, steps, order, enc))
            .map_err(to_py_err)?;
        Ok(PyCircuit { inner: circ })
    }

    fn __repr__(&self) -> String {
        format!(
            "Operator(dims={:?}, is_real={})",
            self.inner.dims(),
            self.inner.is_real()
        )
    }
}

/// An open-boundary mixed-dimension Matrix Product Operator (`MPO`).
///
/// Each site `i` acts on a local Hilbert space of dimension `d_i` (which may
/// vary arbitrarily across sites). Nonzero entries are stored sparsely so
/// effective Hamiltonian contractions skip zero MPO blocks.
#[pyclass(name = "MPO", module = "ketrs", frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct PyQuditMpo {
    pub(crate) inner: QuditMpo,
}

#[pymethods]
impl PyQuditMpo {
    /// Construct an `MPO` from a sequence of per-site 4D NumPy arrays of
    /// shape `(wL, wR, d_i, d_i)` (`float64` or `complex128`).
    #[new]
    fn new(tensors: &Bound<'_, PySequence>) -> PyResult<Self> {
        Ok(PyQuditMpo {
            inner: build_mpo_from_py_tensors(tensors)?,
        })
    }

    /// Construct an `MPO` from per-site 4D NumPy arrays `(wL, wR, d_i, d_i)`.
    #[staticmethod]
    fn from_tensors(tensors: &Bound<'_, PySequence>) -> PyResult<Self> {
        Self::new(tensors)
    }

    /// Build a compressed, norm-balanced `MPO` from single-site operators
    /// and multi-site operator chains.
    ///
    /// - `dims`: sequence of local dimensions `[d_0, d_1, …]`.
    /// - `one_site_ops`: optional `dict[int, ndarray]`, list of `(site, matrix)`
    ///   pairs, or length-`n` list of `ndarray | None`.
    /// - `local_chains`: optional sequence of multi-site terms, each given as
    ///   `(coeff, [(site, op), …])`, `[(site, op), …]`, `(start_site, [op_0, …])`,
    ///   or `(coeff, start_site, [op_0, …])`.
    /// - `compress_tol`: relative singular-value cutoff for QR+SVD compression
    ///   (default `1e-12`).
    /// - `max_bond`: optional hard cap on MPO bond dimension.
    #[staticmethod]
    #[pyo3(signature = (dims, one_site_ops=None, local_chains=None, compress_tol=1e-12, max_bond=None))]
    fn from_local_terms(
        py: Python<'_>,
        dims: Vec<usize>,
        one_site_ops: Option<&Bound<'_, PyAny>>,
        local_chains: Option<&Bound<'_, PySequence>>,
        compress_tol: f64,
        max_bond: Option<usize>,
    ) -> PyResult<Self> {
        let h1 = match one_site_ops {
            Some(obj) => parse_one_site_ops(obj, &dims)?,
            None => Vec::new(),
        };
        let chains = match local_chains {
            Some(seq) => {
                let len = seq.len()?;
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    out.push(parse_local_chain(&seq.get_item(i)?, &dims)?);
                }
                out
            }
            None => Vec::new(),
        };
        let inner = py
            .detach(|| QuditMpo::from_local_terms(&dims, &h1, &chains, compress_tol, max_bond))
            .map_err(to_py_err)?;
        Ok(PyQuditMpo { inner })
    }

    /// Return a norm-balanced QR+SVD compressed copy of this MPO.
    #[pyo3(signature = (tol=1e-12, max_bond=None))]
    fn compress(&self, py: Python<'_>, tol: f64, max_bond: Option<usize>) -> PyResult<Self> {
        let mpo = &self.inner;
        let compressed = py
            .detach(|| mpo.compress(tol, max_bond))
            .map_err(to_py_err)?;
        Ok(PyQuditMpo { inner: compressed })
    }

    /// Number of sites in the chain.
    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    /// Local Hilbert-space dimension `d_i` of every site.
    #[getter]
    fn site_dims(&self) -> Vec<usize> {
        self.inner.site_dims()
    }

    /// Alias for `site_dims` (matching `Circuit.dims`, `Statevector.dims`, `MPS.dims`, `Operator.dims`).
    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.inner.site_dims()
    }

    /// Interior MPO bond dimensions (length `n_sites - 1`).
    #[getter]
    fn bond_dims(&self) -> Vec<usize> {
        self.inner.bond_dims()
    }

    /// Alias for `bond_dims` (matching `MPS.bond_dimensions`).
    #[getter]
    fn bond_dimensions(&self) -> Vec<usize> {
        self.inner.bond_dims()
    }

    /// Maximum interior MPO bond dimension.
    #[getter]
    fn max_bond(&self) -> usize {
        self.inner.max_bond()
    }

    /// Whether every stored MPO entry is strictly real (`im == 0`).
    #[getter]
    fn is_real(&self) -> bool {
        self.inner.is_real()
    }

    /// Total number of stored nonzero entries across all sites.
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Materialise per-site dense 4D NumPy arrays `(wL, wR, d_i, d_i)`
    /// (`float64` if `is_real`, else `complex128`).
    fn to_tensors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        if self.inner.is_real() {
            for t in self.inner.to_real_tensors() {
                let arr =
                    PyArray1::from_vec(py, t.data).reshape([t.left, t.right, t.phys, t.phys])?;
                list.append(arr)?;
            }
        } else {
            for t in self.inner.to_dense_tensors() {
                let arr =
                    PyArray1::from_vec(py, t.data).reshape([t.left, t.right, t.phys, t.phys])?;
                list.append(arr)?;
            }
        }
        Ok(list)
    }

    /// Expand the MPO into a dense `(D, D)` NumPy matrix (`order="lsb"` default,
    /// matching `Statevector` and Qiskit; pass `order="msb"` for forward
    /// `np.kron(O_0, O_1, ...)` order).
    #[pyo3(signature = (order="lsb"))]
    fn to_matrix<'py>(&self, py: Python<'py>, order: &str) -> PyResult<Bound<'py, PyAny>> {
        mpo_to_py_matrix(py, &self.inner, order)
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    fn __len__(&self) -> usize {
        self.inner.n_sites()
    }

    fn __repr__(&self) -> String {
        format!(
            "MPO(n_sites={}, max_bond={}, is_real={}, nnz={})",
            self.inner.n_sites(),
            self.inner.max_bond(),
            self.inner.is_real(),
            self.inner.nnz()
        )
    }
}

fn mpo_to_py_matrix<'py>(
    py: Python<'py>,
    mpo: &QuditMpo,
    order: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let (dim, data) = match order.to_ascii_lowercase().as_str() {
        "lsb" => py.detach(|| mpo.to_dense_matrix()).map_err(to_py_err)?,
        "msb" => py.detach(|| mpo.to_dense_matrix_msb()).map_err(to_py_err)?,
        _ => {
            return Err(PyValueError::new_err(format!(
                "order must be 'lsb' or 'msb', got {order:?}"
            )));
        }
    };
    if mpo.is_real() {
        let real_data: Vec<f64> = data.into_iter().map(|c| c.re).collect();
        let arr = PyArray1::from_vec(py, real_data).reshape([dim, dim])?;
        Ok(arr.into_any())
    } else {
        let arr = PyArray1::from_vec(py, data).reshape([dim, dim])?;
        Ok(arr.into_any())
    }
}

pub(crate) fn extract_kraus_list(
    kraus: &Bound<'_, PySequence>,
    d: usize,
) -> PyResult<Vec<Vec<C64>>> {
    let len = kraus.len()?;
    let mut mats = Vec::with_capacity(len);
    for i in 0..len {
        mats.push(extract_2d_c64(&kraus.get_item(i)?, d)?);
    }
    Ok(mats)
}

pub(crate) fn qudit_clval_counts<'py>(
    py: Python<'py>,
    rows: Vec<Vec<u64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut counts: std::collections::BTreeMap<Vec<u64>, usize> = std::collections::BTreeMap::new();
    for row in rows {
        *counts.entry(row).or_insert(0) += 1;
    }
    let dict = PyDict::new(py);
    for (vals, count) in counts {
        let key = PyTuple::new(py, vals)?;
        dict.set_item(key, count)?;
    }
    Ok(dict)
}

pub(crate) fn extract_qudit_sv_from_amplitudes(
    dims: &[usize],
    amplitudes: &Bound<'_, PyAny>,
) -> PyResult<QuditStatevector> {
    if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, f64>>() {
        let data = arr.as_array().iter().copied().collect();
        return QuditStatevector::from_real_amplitudes(dims, data).map_err(to_py_err);
    }
    if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, C64>>() {
        let data = arr.as_array().iter().copied().collect();
        return QuditStatevector::from_amplitudes(dims, data).map_err(to_py_err);
    }
    let py = amplitudes.py();
    let np = py.import("numpy")?;
    let c128 = np.getattr("complex128")?;
    let converted = np.call_method1("asarray", (amplitudes, c128))?;
    let arr: PyReadonlyArray1<'_, C64> = converted.extract()?;
    let data = arr.as_array().iter().copied().collect();
    QuditStatevector::from_amplitudes(dims, data).map_err(to_py_err)
}

pub(crate) fn qudit_samples_to_array<'py>(
    py: Python<'py>,
    shots: Vec<Vec<usize>>,
    n_sites: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let n_shots = shots.len();
    let mut flat = Vec::with_capacity(n_shots * n_sites);
    for row in shots {
        for val in row {
            flat.push(val as i64);
        }
    }
    PyArray1::from_vec(py, flat).reshape([n_shots, n_sites])
}

pub(crate) fn qudit_mps_to_py_tensors<'py>(
    py: Python<'py>,
    mps: &QuditMps,
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    if mps.is_real() {
        for s in mps.to_real_tensors() {
            let arr = PyArray1::from_vec(py, s.data).reshape([s.left, s.phys, s.right])?;
            list.append(arr)?;
        }
    } else {
        for s in mps.to_tensors() {
            let arr = PyArray1::from_vec(py, s.data).reshape([s.left, s.phys, s.right])?;
            list.append(arr)?;
        }
    }
    Ok(list)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyOperator>()?;
    m.add_class::<PyQuditMpo>()
}
