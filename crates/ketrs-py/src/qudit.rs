//! Python bindings for mixed-dimension `QuditMps` and `QuditMpo`.

use super::{PyCircuit, PyPauliSum, PySparseOperator, to_py_err};
use ketrs::{
    Complex64 as C64, Encoding, LocalChain, Operator, QuditDmrgOptions, QuditMpo,
    QuditMpoDenseSite, QuditMpoRealSite, QuditMps, QuditMpsRealSite, QuditMpsSite,
    QuditStatevector, QuditTdvpOptions, QuditTdvpStepOptions,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence, PyTuple};
use rand::SeedableRng;
use rand::rngs::StdRng;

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
    pub(crate) fn into_mpo(self) -> PyResult<QuditMpo> {
        match self {
            MpoOrOp::Mpo(m) => Ok(m.inner),
            MpoOrOp::Op(o) => o.inner.mpo().cloned().map_err(to_py_err),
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
/// - norm-balanced sparse `QuditMpo` for `MPS` (`dmrg`, `tdvp`, `expectation`),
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

    /// Wrap a pre-built `QuditMpo` as an `Operator`.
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

    /// Compile this operator to a norm-balanced, sparse `QuditMpo`.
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

/// An open-boundary mixed-dimension Matrix Product Operator (MPO).
///
/// Each site `i` acts on a local Hilbert space of dimension `d_i` (which may
/// vary arbitrarily across sites). Nonzero entries are stored sparsely so
/// effective Hamiltonian contractions skip zero MPO blocks.
#[pyclass(name = "QuditMpo", module = "ketrs", frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct PyQuditMpo {
    pub(crate) inner: QuditMpo,
}

#[pymethods]
impl PyQuditMpo {
    /// Construct a `QuditMpo` from a sequence of per-site 4D NumPy arrays of
    /// shape `(wL, wR, d_i, d_i)` (`float64` or `complex128`).
    #[new]
    fn new(tensors: &Bound<'_, PySequence>) -> PyResult<Self> {
        Ok(PyQuditMpo {
            inner: build_mpo_from_py_tensors(tensors)?,
        })
    }

    /// Construct a `QuditMpo` from per-site 4D NumPy arrays `(wL, wR, d_i, d_i)`.
    #[staticmethod]
    fn from_tensors(tensors: &Bound<'_, PySequence>) -> PyResult<Self> {
        Self::new(tensors)
    }

    /// Build a compressed, norm-balanced `QuditMpo` from single-site operators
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

    /// Interior MPO bond dimensions (length `n_sites - 1`).
    #[getter]
    fn bond_dims(&self) -> Vec<usize> {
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
        let mpo = &self.inner;
        let (dim, data) = match order.to_ascii_lowercase().as_str() {
            "lsb" => py.detach(|| mpo.to_dense_matrix()).map_err(to_py_err)?,
            "msb" => py.detach(|| mpo.to_dense_matrix_msb()).map_err(to_py_err)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "order must be 'lsb' or 'msb', got {order:?}"
                )));
            }
        };
        if self.inner.is_real() {
            let real_data: Vec<f64> = data.into_iter().map(|c| c.re).collect();
            let arr = PyArray1::from_vec(py, real_data).reshape([dim, dim])?;
            Ok(arr.into_any())
        } else {
            let arr = PyArray1::from_vec(py, data).reshape([dim, dim])?;
            Ok(arr.into_any())
        }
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
            "QuditMpo(n_sites={}, max_bond={}, is_real={}, nnz={})",
            self.inner.n_sites(),
            self.inner.max_bond(),
            self.inner.is_real(),
            self.inner.nnz()
        )
    }
}

/// An open-boundary mixed-dimension Matrix Product State (MPS).
///
/// Supports arbitrary per-site local Hilbert-space dimensions `dims`, automatic
/// real `f64` fast-path for real states and Hamiltonians, 2-site and GSE-1-site
/// DMRG, 2-site and GSE-1-site TDVP (including `tdvp_step` for time-dependent
/// ramps), Stoudenmire-White zip-up `apply_mpo`, Krylov GSE (`enrich_krylov`),
/// exact single-site probabilities, and parallel Ferris-Vidal sampling.
#[pyclass(name = "QuditMps", module = "ketrs")]
#[derive(Clone)]
pub(crate) struct PyQuditMps {
    inner: QuditMps,
}

#[pymethods]
impl PyQuditMps {
    /// Construct a `QuditMps` from per-site 3D NumPy arrays of shape
    /// `(chi_L, d_i, chi_R)` (`float64` or `complex128`).
    #[new]
    fn new(tensors: &Bound<'_, PySequence>) -> PyResult<Self> {
        Ok(PyQuditMps {
            inner: build_mps_from_py_tensors(tensors)?,
        })
    }

    /// Construct a `QuditMps` from per-site 3D NumPy arrays `(chi_L, d_i, chi_R)`.
    #[staticmethod]
    fn from_tensors(tensors: &Bound<'_, PySequence>) -> PyResult<Self> {
        Self::new(tensors)
    }

    /// Computational-basis product state `|indices[0], …, indices[n-1]⟩` with
    /// local dimensions `dims`.
    #[staticmethod]
    #[pyo3(signature = (dims, indices, max_bond=64, cutoff=1e-12))]
    fn product_state(
        dims: Vec<usize>,
        indices: Vec<usize>,
        max_bond: usize,
        cutoff: f64,
    ) -> PyResult<Self> {
        let mut inner = QuditMps::product_state(&dims, &indices).map_err(to_py_err)?;
        inner.set_truncation(max_bond, cutoff).map_err(to_py_err)?;
        Ok(PyQuditMps { inner })
    }

    /// Run `circuit` starting from `|0, …, 0⟩` on the MPS engine.
    #[staticmethod]
    #[pyo3(signature = (circuit, max_bond=64, cutoff=1e-12))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        max_bond: usize,
        cutoff: f64,
    ) -> PyResult<Self> {
        let circ = &circuit.inner;
        let inner = py
            .detach(|| QuditMps::from_circuit(circ, max_bond, cutoff))
            .map_err(to_py_err)?;
        Ok(PyQuditMps { inner })
    }

    /// Apply every operation in `circuit` to this MPS in place.
    fn run<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let circ = &circuit.inner;
        let mps = &mut slf.inner;
        py.detach(|| mps.run(circ)).map_err(to_py_err)?;
        Ok(slf)
    }

    /// Random normalised `QuditMps` in right-canonical form with bond dimension
    /// up to `bond`.
    #[staticmethod]
    #[pyo3(signature = (dims, bond=8, seed=0, real=true))]
    fn random(dims: Vec<usize>, bond: usize, seed: u64, real: bool) -> PyResult<Self> {
        Ok(PyQuditMps {
            inner: QuditMps::random(&dims, bond, seed, real).map_err(to_py_err)?,
        })
    }

    /// Number of sites in the chain.
    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    /// Local Hilbert-space dimension `d_i` at every site.
    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.inner.dims()
    }

    /// Interior bond dimensions (length `n_sites - 1`).
    #[getter]
    fn bond_dims(&self) -> Vec<usize> {
        self.inner.bond_dims()
    }

    /// Maximum interior bond dimension.
    #[getter]
    fn max_bond(&self) -> usize {
        self.inner.max_bond()
    }

    /// Whether this MPS is stored in real `f64` form.
    #[getter]
    fn is_real(&self) -> bool {
        self.inner.is_real()
    }

    /// Export per-site 3D NumPy arrays `(chi_L, d_i, chi_R)` (`float64` if
    /// `is_real`, else `complex128`).
    fn to_tensors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        if self.inner.is_real() {
            for t in self.inner.to_real_tensors() {
                let arr = PyArray1::from_vec(py, t.data).reshape([t.left, t.phys, t.right])?;
                list.append(arr)?;
            }
        } else {
            for t in self.inner.to_tensors() {
                let arr = PyArray1::from_vec(py, t.data).reshape([t.left, t.phys, t.right])?;
                list.append(arr)?;
            }
        }
        Ok(list)
    }

    /// Expand to a 1D NumPy statevector (site 0 most significant, for small chains).
    fn to_statevector<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let mps = &self.inner;
        let data = py.detach(|| mps.to_statevector()).map_err(to_py_err)?;
        if self.inner.is_real() {
            let real_data: Vec<f64> = data.into_iter().map(|c| c.re).collect();
            Ok(PyArray1::from_vec(py, real_data).into_any())
        } else {
            Ok(PyArray1::from_vec(py, data).into_any())
        }
    }

    /// Return a deep copy of this MPS.
    fn copy(&self) -> Self {
        self.clone()
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Euclidean norm `‖ψ‖`.
    fn norm(&self) -> f64 {
        self.inner.norm()
    }

    /// Squared norm `⟨ψ|ψ⟩`.
    fn norm_sqr(&self) -> f64 {
        self.inner.norm_sqr()
    }

    /// Exact inner product `⟨self | other⟩`.
    fn inner(&self, py: Python<'_>, other: PyRef<'_, PyQuditMps>) -> PyResult<C64> {
        let (a, b) = (&self.inner, &other.inner);
        py.detach(|| a.inner(b)).map_err(to_py_err)
    }

    /// Exact superposition `c1 |self⟩ + c2 |other⟩`, optionally normalised.
    #[pyo3(signature = (other, c1=ScalarArg::Real(1.0), c2=ScalarArg::Real(1.0), normalize=true))]
    fn add_superposition(
        &self,
        py: Python<'_>,
        other: PyRef<'_, PyQuditMps>,
        c1: ScalarArg,
        c2: ScalarArg,
        normalize: bool,
    ) -> PyResult<Self> {
        let (a, b) = (&self.inner, &other.inner);
        let (c1, c2) = (c1.into_c64(), c2.into_c64());
        let out = py
            .detach(|| a.add_superposition(b, c1, c2, normalize))
            .map_err(to_py_err)?;
        Ok(PyQuditMps { inner: out })
    }

    /// Compress the MPS in place to bond dimension `<= max_bond` and discarded
    /// weight `<= cutoff`, leaving it right-canonical at site 0.
    #[pyo3(signature = (max_bond, cutoff=0.0))]
    fn compress(&mut self, py: Python<'_>, max_bond: usize, cutoff: f64) -> PyResult<()> {
        let mps = &mut self.inner;
        py.detach(|| mps.compress(max_bond, cutoff))
            .map_err(to_py_err)
    }

    /// Put the MPS into right-canonical form (center at site 0) in place.
    fn canonicalize_right(&mut self, py: Python<'_>) {
        let mps = &mut self.inner;
        py.detach(|| mps.canonicalize_right());
    }

    /// Real part of `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    fn expectation(&self, py: Python<'_>, mpo: PyRef<'_, PyQuditMpo>) -> PyResult<f64> {
        let (mps, h) = (&self.inner, &mpo.inner);
        py.detach(|| mps.expectation(h)).map_err(to_py_err)
    }

    /// Complex expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    fn expectation_complex(&self, py: Python<'_>, mpo: PyRef<'_, PyQuditMpo>) -> PyResult<C64> {
        let (mps, h) = (&self.inner, &mpo.inner);
        py.detach(|| mps.expectation_complex(h)).map_err(to_py_err)
    }

    /// Exact single-site diagonal probabilities `p_i(s)` at every site.
    fn local_probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let mps = &self.inner;
        let probs = py.detach(|| mps.local_probabilities());
        let list = PyList::empty(py);
        for p in probs {
            list.append(PyArray1::from_vec(py, p))?;
        }
        Ok(list)
    }

    /// Exact parallel batched Ferris-Vidal sampling returning an `int64` array
    /// of shape `(n_shots, n_sites)`.
    #[pyo3(signature = (n_shots, seed=0))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        n_shots: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let mps = &self.inner;
        let n_sites = mps.n_sites();
        let shots = py.detach(|| mps.sample(n_shots, seed)).map_err(to_py_err)?;
        let mut flat = Vec::with_capacity(n_shots * n_sites);
        for row in shots {
            for val in row {
                flat.push(val as i64);
            }
        }
        PyArray1::from_vec(py, flat).reshape([n_shots, n_sites])
    }

    /// Apply `mpo` via Stoudenmire-White zip-up SVD on a right-canonical MPS.
    #[pyo3(signature = (mpo, max_bond=None, cutoff=0.0))]
    fn apply_mpo(
        &self,
        py: Python<'_>,
        mpo: PyRef<'_, PyQuditMpo>,
        max_bond: Option<usize>,
        cutoff: f64,
    ) -> PyResult<Self> {
        let (mps, h) = (&self.inner, &mpo.inner);
        let max_bond = max_bond.unwrap_or_else(|| mps.max_bond_cap());
        let out = py
            .detach(|| mps.apply_mpo(h, max_bond, cutoff))
            .map_err(to_py_err)?;
        Ok(PyQuditMps { inner: out })
    }

    /// Global Krylov subspace expansion (GSE) in place up to `max_bond`.
    #[pyo3(signature = (mpo, eps=1e-5, max_bond=None))]
    fn enrich_krylov(
        &mut self,
        py: Python<'_>,
        mpo: PyRef<'_, PyQuditMpo>,
        eps: f64,
        max_bond: Option<usize>,
    ) -> PyResult<()> {
        let (mps, h) = (&mut self.inner, &mpo.inner);
        let max_bond = max_bond.unwrap_or_else(|| mps.max_bond_cap());
        py.detach(|| mps.enrich_krylov(h, eps, max_bond))
            .map_err(to_py_err)
    }

    /// Run 2-site DMRG (`one_site=False`), GSE-1-site DMRG (`one_site=True`),
    /// or auto-selected DMRG (`one_site=None`: 2-site for `max(dims) <= 4`,
    /// GSE-1-site for `max(dims) > 4`), updating this MPS in place.
    /// Returns `(energy, sweep_energies, converged)`.
    #[pyo3(signature = (
        mpo,
        max_bond=None,
        cutoff=None,
        n_sweeps=8,
        tol=1e-8,
        gse_mpo=None,
        gse_sweeps=None,
        one_site=None,
        krylov_dim=12,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn dmrg(
        &mut self,
        py: Python<'_>,
        mpo: PyRef<'_, PyQuditMpo>,
        max_bond: Option<usize>,
        cutoff: Option<f64>,
        n_sweeps: usize,
        tol: f64,
        gse_mpo: Option<PyRef<'_, PyQuditMpo>>,
        gse_sweeps: Option<usize>,
        one_site: Option<bool>,
        krylov_dim: usize,
    ) -> PyResult<(f64, Vec<f64>, bool)> {
        let mps = &mut self.inner;
        let opts = QuditDmrgOptions {
            max_bond: max_bond.unwrap_or_else(|| mps.max_bond_cap()),
            cutoff: cutoff.unwrap_or(1e-10),
            n_sweeps,
            tol,
            gse_sweeps,
            one_site,
            krylov_dim,
        };
        let h = &mpo.inner;
        let g = gse_mpo.as_ref().map(|x| &x.inner);
        let res = py.detach(|| mps.dmrg(h, &opts, g)).map_err(to_py_err)?;
        Ok((res.energy, res.sweep_energies, res.converged))
    }

    /// Perform a single symmetric second-order TDVP step `exp(-i H dt)` in place.
    /// When `one_site=None`, auto-selects 2-site (`max(dims) <= 4`) or 1-site
    /// (`max(dims) > 4`). When `auto_gse=None`, enriches automatically if bonds
    /// are still below capacity.
    #[pyo3(signature = (mpo, dt, max_bond=None, cutoff=None, krylov_dim=14, one_site=None, auto_gse=None))]
    #[allow(clippy::too_many_arguments)]
    fn tdvp_step(
        &mut self,
        py: Python<'_>,
        mpo: PyRef<'_, PyQuditMpo>,
        dt: f64,
        max_bond: Option<usize>,
        cutoff: Option<f64>,
        krylov_dim: usize,
        one_site: Option<bool>,
        auto_gse: Option<bool>,
    ) -> PyResult<()> {
        let (mps, h) = (&mut self.inner, &mpo.inner);
        let opts = QuditTdvpStepOptions {
            max_bond: max_bond.unwrap_or_else(|| mps.max_bond_cap()),
            cutoff: cutoff.unwrap_or(1e-10),
            krylov_dim,
            one_site,
            auto_gse,
        };
        py.detach(|| mps.tdvp_step(h, dt, &opts)).map_err(to_py_err)
    }

    /// Evolve in place by `exp(-i H t_max)` in `n_steps` symmetric second-order
    /// TDVP steps, automatically selecting 2-site vs GSE-1-site and expanding
    /// bonds while growing unless overridden.
    #[pyo3(signature = (
        mpo,
        t_max,
        n_steps,
        max_bond=None,
        cutoff=None,
        gse_steps=None,
        gse_eps=1e-5,
        krylov_dim=14,
        one_site=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn tdvp(
        &mut self,
        py: Python<'_>,
        mpo: PyRef<'_, PyQuditMpo>,
        t_max: f64,
        n_steps: usize,
        max_bond: Option<usize>,
        cutoff: Option<f64>,
        gse_steps: Option<usize>,
        gse_eps: f64,
        krylov_dim: usize,
        one_site: Option<bool>,
    ) -> PyResult<()> {
        let (mps, h) = (&mut self.inner, &mpo.inner);
        let opts = QuditTdvpOptions {
            max_bond: max_bond.unwrap_or_else(|| mps.max_bond_cap()),
            cutoff: cutoff.unwrap_or(1e-10),
            gse_steps,
            gse_eps,
            krylov_dim,
            one_site,
        };
        py.detach(|| mps.tdvp(h, t_max, n_steps, &opts))
            .map_err(to_py_err)
    }

    fn __len__(&self) -> usize {
        self.inner.n_sites()
    }

    fn __repr__(&self) -> String {
        format!(
            "QuditMps(n_sites={}, max_bond={}, is_real={})",
            self.inner.n_sites(),
            self.inner.max_bond(),
            self.inner.is_real()
        )
    }
}

/// Exact dense mixed-dimension statevector engine sharing `Circuit` and
/// `QuditMpo` with `QuditMps`.
#[pyclass(name = "QuditStatevector", module = "ketrs")]
#[derive(Clone)]
pub(crate) struct PyQuditStatevector {
    inner: QuditStatevector,
}

#[pymethods]
impl PyQuditStatevector {
    /// Run `circuit` on the exact dense mixed-dimension statevector engine.
    #[staticmethod]
    fn from_circuit(py: Python<'_>, circuit: PyRef<'_, PyCircuit>) -> PyResult<Self> {
        let circ = &circuit.inner;
        let inner = py
            .detach(|| QuditStatevector::from_circuit(circ))
            .map_err(to_py_err)?;
        Ok(PyQuditStatevector { inner })
    }

    /// Computational-basis product state `|indices[0], …, indices[n-1]⟩`.
    #[staticmethod]
    fn product_state(dims: Vec<usize>, indices: Vec<usize>) -> PyResult<Self> {
        Ok(PyQuditStatevector {
            inner: QuditStatevector::product_state(&dims, &indices).map_err(to_py_err)?,
        })
    }

    /// Construct from a 1D NumPy amplitude vector of length `∏ dims`.
    #[staticmethod]
    fn from_amplitudes(dims: Vec<usize>, amplitudes: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, f64>>() {
            let data = arr.as_array().iter().copied().collect();
            return Ok(PyQuditStatevector {
                inner: QuditStatevector::from_real_amplitudes(&dims, data).map_err(to_py_err)?,
            });
        }
        if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, C64>>() {
            let data = arr.as_array().iter().copied().collect();
            return Ok(PyQuditStatevector {
                inner: QuditStatevector::from_amplitudes(&dims, data).map_err(to_py_err)?,
            });
        }
        let py = amplitudes.py();
        let np = py.import("numpy")?;
        let c128 = np.getattr("complex128")?;
        let converted = np.call_method1("asarray", (amplitudes, c128))?;
        let arr: PyReadonlyArray1<'_, C64> = converted.extract()?;
        let data = arr.as_array().iter().copied().collect();
        Ok(PyQuditStatevector {
            inner: QuditStatevector::from_amplitudes(&dims, data).map_err(to_py_err)?,
        })
    }

    /// Exact ground state `(energy, state)` of `mpo` via matrix-free Lanczos.
    #[staticmethod]
    #[pyo3(signature = (mpo, tol=1e-12, max_iterations=500, seed=0))]
    fn ground_state(
        py: Python<'_>,
        mpo: PyRef<'_, PyQuditMpo>,
        tol: f64,
        max_iterations: usize,
        seed: u64,
    ) -> PyResult<(f64, Self)> {
        let h = &mpo.inner;
        let (energy, inner) = py
            .detach(|| QuditStatevector::ground_state(h, tol, max_iterations, seed))
            .map_err(to_py_err)?;
        Ok((energy, PyQuditStatevector { inner }))
    }

    /// Apply every operation in `circuit` to this statevector in place.
    fn run<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let circ = &circuit.inner;
        let sv = &mut slf.inner;
        py.detach(|| sv.run(circ)).map_err(to_py_err)?;
        Ok(slf)
    }

    /// Exact real-time evolution `exp(-i H time) |ψ⟩` via matrix-free Krylov.
    fn evolve(&mut self, py: Python<'_>, mpo: PyRef<'_, PyQuditMpo>, time: f64) -> PyResult<()> {
        let (sv, h) = (&mut self.inner, &mpo.inner);
        py.detach(|| sv.evolve(h, time)).map_err(to_py_err)
    }

    /// Exact matrix-free `H |ψ⟩`.
    fn apply_mpo(&self, py: Python<'_>, mpo: PyRef<'_, PyQuditMpo>) -> PyResult<Self> {
        let (sv, h) = (&self.inner, &mpo.inner);
        let out = py.detach(|| sv.apply_mpo(h)).map_err(to_py_err)?;
        Ok(PyQuditStatevector { inner: out })
    }

    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    #[getter]
    fn is_real(&self) -> bool {
        self.inner.is_real()
    }

    /// Amplitude vector (`float64` if `is_real`, else `complex128`).
    fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        if self.inner.is_real() {
            PyArray1::from_vec(py, self.inner.real_amplitudes()).into_any()
        } else {
            PyArray1::from_vec(py, self.inner.amplitudes()).into_any()
        }
    }

    /// Alias for `amplitudes()` matching `QuditMps.to_statevector()`.
    fn to_statevector<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        self.amplitudes(py)
    }

    /// Full basis-state probability distribution.
    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.inner.probabilities())
    }

    /// Exact single-site diagonal probabilities `p_i(s)` at every site.
    fn local_probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for p in self.inner.local_probabilities() {
            list.append(PyArray1::from_vec(py, p))?;
        }
        Ok(list)
    }

    /// Draw `n_shots` exact computational-basis samples of shape `(n_shots, n_sites)`.
    #[pyo3(signature = (n_shots, seed=0))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        n_shots: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let sv = &self.inner;
        let n_sites = sv.n_sites();
        let shots = py.detach(|| sv.sample(n_shots, seed)).map_err(to_py_err)?;
        let mut flat = Vec::with_capacity(n_shots * n_sites);
        for row in shots {
            for val in row {
                flat.push(val as i64);
            }
        }
        PyArray1::from_vec(py, flat).reshape([n_shots, n_sites])
    }

    /// Real part of `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` (accepts `QuditMpo` or `Operator`).
    fn expectation(&self, py: Python<'_>, mpo: MpoOrOp) -> PyResult<f64> {
        let h = mpo.into_mpo()?;
        let sv = &self.inner;
        py.detach(|| sv.expectation(&h)).map_err(to_py_err)
    }

    /// Complex expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` (accepts `QuditMpo` or `Operator`).
    fn expectation_complex(&self, py: Python<'_>, mpo: MpoOrOp) -> PyResult<C64> {
        let h = mpo.into_mpo()?;
        let sv = &self.inner;
        py.detach(|| sv.expectation_complex(&h)).map_err(to_py_err)
    }

    /// Exact expectation value and adjoint gradient `(⟨ψ(θ)|H|ψ(θ)⟩, ∇_θ E)`
    /// for a parametric `Circuit` and `QuditMpo` or `Operator`.
    fn expectation_gradient<'py>(
        &self,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        parameters: Vec<f64>,
        observable: MpoOrOp,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let h = observable.into_mpo()?;
        let circ = &circuit.inner;
        let sv = &self.inner;
        let (val, grad) = py
            .detach(|| sv.expectation_gradient(circ, &parameters, &h))
            .map_err(to_py_err)?;
        Ok((val, PyArray1::from_vec(py, grad)))
    }

    /// Projectively measure `site`, collapsing the state, and return the outcome `0..d-1`.
    #[pyo3(signature = (site, seed=None))]
    fn measure(&mut self, site: usize, seed: Option<u64>) -> PyResult<usize> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.measure_site(site, &mut rng).map_err(to_py_err)
    }

    /// Measure `site` and reset it to `|0⟩`, returning the measured outcome.
    #[pyo3(signature = (site, seed=None))]
    fn reset(&mut self, site: usize, seed: Option<u64>) -> PyResult<usize> {
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner.reset_site(site, &mut rng).map_err(to_py_err)
    }

    /// Apply one stochastic jump from a single-site `d × d` Kraus channel.
    #[pyo3(signature = (site, kraus, seed=None))]
    fn apply_kraus(
        &mut self,
        site: usize,
        kraus: &Bound<'_, PySequence>,
        seed: Option<u64>,
    ) -> PyResult<usize> {
        let d = *self
            .inner
            .dims()
            .get(site)
            .ok_or_else(|| PyValueError::new_err(format!("site {site} out of range")))?;
        let mats = extract_kraus_list(kraus, d)?;
        let mut rng = match seed {
            Some(s) => StdRng::seed_from_u64(s),
            None => StdRng::from_os_rng(),
        };
        self.inner
            .apply_kraus(site, &mats, &mut rng)
            .map_err(to_py_err)
    }

    /// Sample `shots` dynamic trajectories of `circuit`, returning counts keyed
    /// by classical outcome tuple.
    #[pyo3(signature = (circuit, shots, seed=0))]
    fn sample_circuit<'py>(
        &self,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        shots: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let circ = &circuit.inner;
        let sv = &self.inner;
        let rows = py
            .detach(|| sv.sample_circuit(circ, shots, seed))
            .map_err(to_py_err)?;
        qudit_clval_counts(py, rows)
    }

    fn norm(&self) -> f64 {
        self.inner.norm()
    }

    fn norm_sqr(&self) -> f64 {
        self.inner.norm_sqr()
    }

    fn inner(&self, other: PyRef<'_, PyQuditStatevector>) -> PyResult<C64> {
        self.inner.inner(&other.inner).map_err(to_py_err)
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
            "QuditStatevector(dims={:?}, is_real={})",
            self.inner.dims(),
            self.inner.is_real()
        )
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
    m.add_class::<PyQuditMpo>()?;
    m.add_class::<PyQuditMps>()?;
    m.add_class::<PyQuditStatevector>()
}
