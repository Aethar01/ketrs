//! Python bindings for ketrs, exposed as the `ketrs._ketrs` extension module.
//!
//! The Python-facing API mirrors the Rust one; `python/ketrs` re-exports it.

/// Counts of arbitrary-width bitstrings as a Python dict.
fn clbit_string_counts(
    py: Python<'_>,
    counts: std::collections::BTreeMap<String, usize>,
) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    for (bits, count) in counts {
        dict.set_item(bits, count)?;
    }
    Ok(dict)
}

/// Select an override RNG seeded from `seed`, or reuse the engine's RNG.
pub(crate) fn pick_rng<'a>(
    engine_rng: &'a mut StdRng,
    seed: Option<u64>,
    local: &'a mut Option<StdRng>,
) -> &'a mut StdRng {
    match seed {
        Some(sd) => local.insert(StdRng::seed_from_u64(sd)),
        None => engine_rng,
    }
}

/// Clone an engine's RNG, or re-seed it when `seed` is provided.
pub(crate) fn copy_rng(rng: &StdRng, seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => rng.clone(),
    }
}

/// Run a detached bitstring-count sampler with `pick_rng` and format the
/// resulting counts as a Python dict.
pub(crate) fn sample_counts_dict<'py, F>(
    py: Python<'py>,
    engine_rng: &mut StdRng,
    seed: Option<u64>,
    f: F,
) -> PyResult<Bound<'py, PyDict>>
where
    F: FnOnce(&mut StdRng) -> Result<std::collections::BTreeMap<String, usize>, Error> + Send,
{
    let mut local_rng = None;
    let rng = pick_rng(engine_rng, seed, &mut local_rng);
    let counts = py.detach(|| f(rng)).py_err()?;
    clbit_string_counts(py, counts)
}

/// Run `$body` with `$s` bound to the state of whatever dtype `$state`
/// holds, for a dtype enum `$kind` (`State` or the sector `Kind`).
macro_rules! dispatch {
    ($kind:ident, $state:expr, $s:ident => $body:expr) => {
        match $state {
            $kind::Complex($s) => $body,
            $kind::Real($s) => $body,
            $kind::Complex32($s) => $body,
            $kind::Real32($s) => $body,
        }
    };
}

/// Run `$body` on a complex dtype of `$kind` (`State` or sector `Kind`),
/// rejecting real dtypes with a `ValueError` for `evolve`.
macro_rules! dispatch_complex {
    ($kind:ident, $state:expr, $s:ident => $body:expr) => {
        match $state {
            $kind::Complex($s) => $body,
            $kind::Complex32($s) => $body,
            $kind::Real(_) | $kind::Real32(_) => Err(PyValueError::new_err(
                "exp(-iHt) is complex; evolve needs dtype='complex' or 'complex64'",
            )),
        }
    };
}

/// Like `dispatch!`, wrapping the result in the same dtype of enum `$to`.
macro_rules! convert {
    ($from:ident => $to:ident, $state:expr, $s:ident => $body:expr) => {
        match $state {
            $from::Complex($s) => $to::Complex($body),
            $from::Real($s) => $to::Real($body),
            $from::Complex32($s) => $to::Complex32($body),
            $from::Real32($s) => $to::Real32($body),
        }
    };
}

/// Run `$body` on two states of the same dtype, or fail.
macro_rules! same_dtype {
    ($kind:ident, $a:expr, $b:expr, ($x:ident, $y:ident) => $body:expr) => {
        match ($a, $b) {
            ($kind::Complex($x), $kind::Complex($y)) => $body,
            ($kind::Real($x), $kind::Real($y)) => $body,
            ($kind::Complex32($x), $kind::Complex32($y)) => $body,
            ($kind::Real32($x), $kind::Real32($y)) => $body,
            _ => return Err(PyValueError::new_err("states have different dtypes")),
        }
    };
}

/// Build a `$kind` of `dtype`, evaluating `$body` with `$t` naming the
/// amplitude type.
macro_rules! by_dtype {
    ($kind:ident, $dtype:expr, $t:ident => $body:expr) => {
        match $dtype {
            DType::Complex => {
                type $t = ketrs::Complex64;
                $kind::Complex($body)
            }
            DType::Real => {
                type $t = f64;
                $kind::Real($body)
            }
            DType::Complex32 => {
                type $t = ketrs::Complex32;
                $kind::Complex32($body)
            }
            DType::Real32 => {
                type $t = f32;
                $kind::Real32($body)
            }
        }
    };
}

mod cv;
mod density;
mod error;
#[cfg(feature = "gpu")]
mod gpu;
mod mps;
mod numpy_ext;
mod qudit;
mod sector;
mod stabilizer;

pub(crate) use error::{IntoPyResult, to_py_err};
pub(crate) use numpy_ext::is_writeable;

use ketrs::SectorState;
use ketrs::statevector::EigenOptions;
use ketrs::{
    Angle, Basis, BinaryOp, Condition, Expr, Instruction, OptimizationLevel, OptimizeOptions,
    Parameter, ResourceEstimate,
};
use ketrs::{
    Circuit, Complex32, Complex64 as C64, DenseState, Error, Gate, Operation, Operator, Pauli,
    PauliString, PauliSum, QuditMpo, QuditStatevector, RealStatevector, RealStatevector32, Scalar,
    SparseOperator, Statevector, Statevector32,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PySequence, PyString, PyTuple};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sector::Kind as SectorKind;
use sector::{PySectorBasis, PySectorStatevector};
use std::sync::Arc;

/// Flatten a `rows × cols` matrix into a 2-D NumPy array.
pub(crate) fn matrix_to_array2<'py>(
    py: Python<'py>,
    rows_data: Vec<Vec<f64>>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = rows_data.len();
    let mut flat = Vec::with_capacity(rows * cols);
    for row in rows_data {
        flat.extend(row);
    }
    PyArray1::from_vec(py, flat).reshape([rows, cols])
}

/// Flatten a `b × m × p` gradient tensor into a 3-D NumPy array.
pub(crate) fn grads_to_array3<'py>(
    py: Python<'py>,
    grads: Vec<Vec<Vec<f64>>>,
    n_obs: usize,
    n_params: usize,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let batch = grads.len();
    let mut flat = Vec::with_capacity(batch * n_obs * n_params);
    for item in grads {
        for row in item {
            flat.extend(row);
        }
    }
    PyArray1::from_vec(py, flat).reshape([batch, n_obs, n_params])
}

/// Either a single 1-D parameter vector `(p,)` or a 2-D batch `(b, p)`.
pub(crate) enum ParamsInput {
    Single(Vec<f64>),
    Batch(Vec<Vec<f64>>),
}

/// Extract either a 1-D `(p,)` parameter vector or a 2-D `(b, p)` batch from a
/// NumPy array or Python sequence, validating that the trailing dimension
/// matches `expected_cols` (including for empty `(0, p)` batches).
pub(crate) fn extract_params_input(
    obj: &Bound<'_, PyAny>,
    expected_cols: usize,
) -> PyResult<ParamsInput> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let vals = arr.as_array().to_vec();
        if vals.len() != expected_cols {
            return Err(PyValueError::new_err(format!(
                "circuit has {expected_cols} parameters, got {}",
                vals.len()
            )));
        }
        return Ok(ParamsInput::Single(vals));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        if cols != expected_cols {
            return Err(PyValueError::new_err(format!(
                "circuit has {expected_cols} parameters, got batch with {cols} columns"
            )));
        }
        let out = if cols == 0 {
            vec![Vec::new(); rows]
        } else if arr.is_c_contiguous()
            && let Ok(slice) = arr.as_slice()
        {
            slice.chunks_exact(cols).map(<[f64]>::to_vec).collect()
        } else {
            arr.as_array()
                .rows()
                .into_iter()
                .map(|row| row.to_vec())
                .collect()
        };
        return Ok(ParamsInput::Batch(out));
    }
    // Any other array-like with `.ndim` (e.g. float32 / int64 NumPy array).
    if let Ok(ndim_obj) = obj.getattr("ndim")
        && let Ok(ndim) = ndim_obj.extract::<usize>()
    {
        return match ndim {
            1 => {
                let vals = obj.call_method0("tolist")?.extract::<Vec<f64>>()?;
                if vals.len() != expected_cols {
                    return Err(PyValueError::new_err(format!(
                        "circuit has {expected_cols} parameters, got {}",
                        vals.len()
                    )));
                }
                Ok(ParamsInput::Single(vals))
            }
            2 => {
                let shape: (usize, usize) = obj.getattr("shape")?.extract()?;
                if shape.1 != expected_cols {
                    return Err(PyValueError::new_err(format!(
                        "circuit has {expected_cols} parameters, got batch with {} columns",
                        shape.1
                    )));
                }
                let rows = obj.call_method0("tolist")?.extract::<Vec<Vec<f64>>>()?;
                Ok(ParamsInput::Batch(rows))
            }
            _ => Err(PyValueError::new_err(format!(
                "expected 1-D (p,) or 2-D (b, p) parameter array, got {ndim}-D"
            ))),
        };
    }
    // Plain Python sequence (rejecting str/bytes): inspect element 0 to distinguish 1-D vs 2-D.
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "parameters must be a 1-D (p,) or 2-D (b, p) sequence or ndarray of floats",
        ));
    }
    let seq = obj.cast::<PySequence>()?;
    let len = seq.len()?;
    if len == 0 {
        if expected_cols == 0 {
            return Ok(ParamsInput::Single(Vec::new()));
        }
        return Err(PyValueError::new_err(format!(
            "circuit has {expected_cols} parameters, got 0"
        )));
    }
    let first = seq.get_item(0)?;
    let is_2d = first.is_instance_of::<PyList>()
        || first.is_instance_of::<PyTuple>()
        || first
            .getattr("ndim")
            .and_then(|n| n.extract::<usize>())
            .is_ok_and(|n| n >= 1);
    if is_2d {
        let rows = obj.extract::<Vec<Vec<f64>>>()?;
        for row in &rows {
            if row.len() != expected_cols {
                return Err(PyValueError::new_err(format!(
                    "circuit has {expected_cols} parameters, got {} values",
                    row.len()
                )));
            }
        }
        Ok(ParamsInput::Batch(rows))
    } else {
        let vals = obj.extract::<Vec<f64>>()?;
        if vals.len() != expected_cols {
            return Err(PyValueError::new_err(format!(
                "circuit has {expected_cols} parameters, got {}",
                vals.len()
            )));
        }
        Ok(ParamsInput::Single(vals))
    }
}

/// A circuit parameter, or an affine combination `Σ scaleᵢ·θᵢ + offset`, as
/// made by `Circuit.parameter()` and arithmetic such as `2 * a - 0.5 * b + 0.1`.
#[pyclass(name = "Parameter", module = "ketrs", frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct PyParameter {
    pub(crate) expr: Angle,
}

/// Operand accepted by `Parameter` addition/subtraction: a float or another
/// `Parameter`.
#[derive(FromPyObject)]
enum ParamOrFloat {
    Float(f64),
    Param(PyParameter),
}

impl ParamOrFloat {
    fn into_angle(self) -> Angle {
        match self {
            ParamOrFloat::Float(v) => Angle::Value(v),
            ParamOrFloat::Param(p) => p.expr,
        }
    }
}

impl PyParameter {
    pub(crate) fn from_param(parameter: Parameter) -> Self {
        PyParameter {
            expr: Angle::from(parameter),
        }
    }

    pub(crate) fn angle(&self) -> Angle {
        self.expr.clone()
    }
}

#[pymethods]
impl PyParameter {
    /// Position of this parameter's value in `Circuit.bind` (single-parameter
    /// expressions only).
    #[getter]
    fn index(&self) -> PyResult<usize> {
        match &self.expr {
            Angle::Linear { parameter, .. } => Ok(parameter.index()),
            Angle::Value(_) => Err(PyValueError::new_err(
                "constant parameter expression has no single index; inspect `.terms`",
            )),
            Angle::LinearSum { .. } => Err(PyValueError::new_err(
                "multi-parameter expression has no single index; inspect `.terms`",
            )),
        }
    }
    /// Multiplier on the parameter (single-parameter expressions only).
    #[getter]
    fn scale(&self) -> PyResult<f64> {
        match &self.expr {
            Angle::Linear { scale, .. } => Ok(*scale),
            Angle::Value(_) => Ok(0.0),
            Angle::LinearSum { .. } => Err(PyValueError::new_err(
                "multi-parameter expression has no single scale; inspect `.terms`",
            )),
        }
    }
    /// Constant offset added to the linear expression.
    #[getter]
    fn offset(&self) -> f64 {
        self.expr.offset()
    }
    /// All `(parameter_index, scale)` terms sorted by parameter index.
    #[getter]
    fn terms(&self) -> Vec<(usize, f64)> {
        self.expr
            .terms()
            .into_iter()
            .map(|(p, s)| (p.index(), s))
            .collect()
    }
    fn __mul__(&self, k: f64) -> Self {
        PyParameter {
            expr: self.expr.clone() * k,
        }
    }
    fn __rmul__(&self, k: f64) -> Self {
        self.__mul__(k)
    }
    fn __truediv__(&self, k: f64) -> PyResult<Self> {
        if k == 0.0 {
            return Err(PyZeroDivisionError::new_err("division by zero"));
        }
        Ok(PyParameter {
            expr: self.expr.clone() / k,
        })
    }
    fn __add__(&self, other: ParamOrFloat) -> Self {
        PyParameter {
            expr: self.expr.clone() + other.into_angle(),
        }
    }
    fn __radd__(&self, other: ParamOrFloat) -> Self {
        PyParameter {
            expr: other.into_angle() + self.expr.clone(),
        }
    }
    fn __sub__(&self, other: ParamOrFloat) -> Self {
        PyParameter {
            expr: self.expr.clone() - other.into_angle(),
        }
    }
    fn __rsub__(&self, other: ParamOrFloat) -> Self {
        PyParameter {
            expr: other.into_angle() - self.expr.clone(),
        }
    }
    fn __neg__(&self) -> Self {
        PyParameter {
            expr: -self.expr.clone(),
        }
    }
    fn __repr__(&self) -> String {
        match &self.expr {
            Angle::Value(v) => format!("{v}"),
            Angle::Linear {
                parameter,
                scale,
                offset,
            } => format!("{scale}·θ{} + {offset}", parameter.index()),
            Angle::LinearSum { terms, offset } => {
                let parts: Vec<String> = terms
                    .iter()
                    .map(|(p, s)| format!("{s}·θ{}", p.index()))
                    .collect();
                format!("{} + {offset}", parts.join(" + "))
            }
        }
    }
}

/// Classical bits for a condition: one index or a list.
#[derive(FromPyObject)]
enum Clbits {
    One(usize),
    Many(Vec<usize>),
}

impl Clbits {
    fn into_vec(self) -> Vec<usize> {
        match self {
            Clbits::One(c) => vec![c],
            Clbits::Many(cs) => cs,
        }
    }
}

const MAX_EXPR_DEPTH: usize = 256;

/// A classical expression from nested tuples (see `Circuit.if_expr`).
fn parse_expr(obj: &Bound<'_, PyAny>) -> PyResult<Expr> {
    parse_expr_depth(obj, 0)
}

fn parse_expr_depth(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<Expr> {
    if depth > MAX_EXPR_DEPTH {
        return Err(PyValueError::new_err(format!(
            "classical expression exceeds maximum nesting depth ({MAX_EXPR_DEPTH})"
        )));
    }
    let bad = || {
        PyValueError::new_err(format!(
            "expected an expression tuple such as ('bit', 0) or ('and', a, b), got {obj}"
        ))
    };
    let tuple = obj.cast::<PyTuple>().map_err(|_| bad())?;
    let tag: String = tuple.get_item(0).map_err(|_| bad())?.extract()?;
    let arg = |k: usize| tuple.get_item(k).map_err(|_| bad());
    let sub = |k: usize| {
        arg(k)
            .and_then(|e| parse_expr_depth(&e, depth + 1))
            .map(Box::new)
    };
    Ok(match (tag.as_str(), tuple.len()) {
        ("bit", 2) => Expr::Bit(arg(1)?.extract()?),
        ("register", 2) => Expr::Register(arg(1)?.extract()?),
        ("value", 2) => Expr::Value(arg(1)?.extract()?),
        ("not", 2) => Expr::Not(sub(1)?),
        ("bit_not", 3) => Expr::BitNot {
            value: sub(1)?,
            width: arg(2)?.extract()?,
        },
        (op, 3) => {
            let op = match op {
                "and" => BinaryOp::And,
                "or" => BinaryOp::Or,
                "bit_and" => BinaryOp::BitAnd,
                "bit_or" => BinaryOp::BitOr,
                "bit_xor" => BinaryOp::BitXor,
                "==" => BinaryOp::Equal,
                "!=" => BinaryOp::NotEqual,
                "<" => BinaryOp::Less,
                "<=" => BinaryOp::LessEqual,
                ">" => BinaryOp::Greater,
                ">=" => BinaryOp::GreaterEqual,
                _ => return Err(bad()),
            };
            Expr::Binary {
                op,
                left: sub(1)?,
                right: sub(2)?,
            }
        }
        _ => return Err(bad()),
    })
}

/// A rotation angle argument: a number or a `Parameter`.
#[derive(FromPyObject)]
enum AngleArg {
    Value(f64),
    Parameter(PyParameter),
}

impl AngleArg {
    fn angle(&self) -> Angle {
        match self {
            AngleArg::Value(v) => Angle::Value(*v),
            AngleArg::Parameter(p) => p.angle(),
        }
    }
}

/// Constructor spec for `Circuit`: either an `int` qubit count (`d = 2` default)
/// or a sequence of per-site local dimensions `dims`.
#[derive(FromPyObject)]
enum CircuitSpec {
    Count(usize),
    Dims(Vec<usize>),
}

/// A quantum circuit on qubits (`d = 2`, default) or mixed-dimension qudits
/// (`dims = [d_0, d_1, ...]`). Builder methods return the circuit, so calls chain.
#[pyclass(name = "Circuit", module = "ketrs", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyCircuit {
    pub(crate) inner: Circuit,
}

impl PyCircuit {
    fn push(mut slf: PyRefMut<'_, Self>, op: Operation) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.push(op).map_err(to_py_err)?;
        Ok(slf)
    }

    fn gate(slf: PyRefMut<'_, Self>, gate: Gate, target: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::push(slf, Operation::Gate { gate, target })
    }

    fn controlled(
        slf: PyRefMut<'_, Self>,
        gate: Gate,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::push(
            slf,
            Operation::Controlled {
                gate,
                control,
                target,
            },
        )
    }

    /// Check `qubits` and `angle` so the Rust builder `build` can't panic,
    /// then run it.
    fn rotation<'py>(
        mut slf: PyRefMut<'py, Self>,
        angle: &AngleArg,
        qubits: &[usize],
        allow_qudit: bool,
        build: impl FnOnce(&mut Circuit, Angle),
    ) -> PyResult<PyRefMut<'py, Self>> {
        let n_qubits = slf.inner.n_qubits();
        let mut all_qubit = true;
        for (i, &q) in qubits.iter().enumerate() {
            if q >= n_qubits {
                return Err(to_py_err(Error::QubitOutOfRange { qubit: q, n_qubits }));
            }
            if qubits[..i].contains(&q) {
                return Err(to_py_err(Error::DuplicateQubit(q)));
            }
            if slf.inner.dims()[q] != 2 {
                all_qubit = false;
                if !allow_qudit {
                    return Err(PyValueError::new_err(format!(
                        "operation on site {q} requires qubit dimension 2, got {}",
                        slf.inner.dims()[q]
                    )));
                }
            }
        }
        let angle = angle.angle();
        let terms = angle.terms();
        if !terms.is_empty() {
            if !all_qubit && !allow_qudit {
                return Err(PyValueError::new_err(
                    "parametric angles are not supported for this operation on qudit sites",
                ));
            }
            for (parameter, _) in &terms {
                if parameter.index() >= slf.inner.n_parameters() {
                    return Err(PyValueError::new_err(
                        "parameter does not belong to this circuit",
                    ));
                }
            }
        } else if let Angle::Value(v) = angle
            && !all_qubit
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("rotation angle must be finite"));
        }
        build(&mut slf.inner, angle);
        Ok(slf)
    }
}

/// Fault-tolerant (Clifford+T) resource estimate returned by
/// `Circuit.estimate_resources(eps=1e-10)`.
#[pyclass(name = "ResourceEstimate", module = "ketrs", frozen, eq)]
#[derive(Clone, PartialEq)]
struct PyResourceEstimate {
    inner: ResourceEstimate,
}

#[pymethods]
impl PyResourceEstimate {
    #[getter]
    fn logical_qubits(&self) -> usize {
        self.inner.logical_qubits
    }
    #[getter]
    fn t_count(&self) -> u64 {
        self.inner.t_count
    }
    #[getter]
    fn t_depth(&self) -> u64 {
        self.inner.t_depth
    }
    #[getter]
    fn toffoli_count(&self) -> u64 {
        self.inner.toffoli_count
    }
    #[getter]
    fn clifford_count(&self) -> u64 {
        self.inner.clifford_count
    }
    #[getter]
    fn rotation_count(&self) -> u64 {
        self.inner.rotation_count
    }
    #[getter]
    fn measurement_count(&self) -> u64 {
        self.inner.measurement_count
    }
    #[getter]
    fn reset_count(&self) -> u64 {
        self.inner.reset_count
    }
    #[getter]
    fn total_gates(&self) -> u64 {
        self.inner.total_gates
    }
    #[getter]
    fn gate_counts(&self) -> std::collections::BTreeMap<String, u64> {
        self.inner.gate_counts.clone()
    }
    #[getter]
    fn eps(&self) -> f64 {
        self.inner.eps
    }
    fn __repr__(&self) -> String {
        format!(
            "ResourceEstimate(logical_qubits={}, t_count={}, t_depth={}, toffoli_count={}, \
             clifford_count={}, rotation_count={}, total_gates={}, eps={:e})",
            self.inner.logical_qubits,
            self.inner.t_count,
            self.inner.t_depth,
            self.inner.toffoli_count,
            self.inner.clifford_count,
            self.inner.rotation_count,
            self.inner.total_gates,
            self.inner.eps,
        )
    }
}

#[pymethods]
impl PyCircuit {
    /// A circuit on `n_qubits` qubits (default `d = 2` per site) or mixed-dimension
    /// sites `dims`, with optional `n_clbits` classical bits.
    #[new]
    #[pyo3(signature = (n_qubits=None, n_clbits=0, *, dims=None))]
    fn new(
        n_qubits: Option<CircuitSpec>,
        n_clbits: usize,
        dims: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let inner = match (n_qubits, dims) {
            (Some(CircuitSpec::Count(n)), None) => Circuit::with_clbits(n, n_clbits),
            (Some(CircuitSpec::Dims(d)), None) | (None, Some(d)) => {
                Circuit::from_dims_with_clbits(d, n_clbits).map_err(to_py_err)?
            }
            (None, None) => {
                return Err(PyValueError::new_err(
                    "Circuit requires either n_qubits (int) or dims (sequence of ints)",
                ));
            }
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass either positional n_qubits/dims or keyword dims=, not both",
                ));
            }
        };
        Ok(PyCircuit { inner })
    }

    /// Create an empty mixed-dimension circuit with per-site local dimensions `dims`.
    #[staticmethod]
    #[pyo3(signature = (dims, n_clbits=0))]
    fn from_dims(dims: Vec<usize>, n_clbits: usize) -> PyResult<Self> {
        Ok(PyCircuit {
            inner: Circuit::from_dims_with_clbits(dims, n_clbits).map_err(to_py_err)?,
        })
    }

    /// Number of sites (alias of `n_qubits`).
    #[getter]
    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    /// Per-site local Hilbert-space dimensions `[d_0, d_1, ...]`.
    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.inner.dims().to_vec()
    }

    /// Whether every site is a qubit (`d = 2`).
    #[getter]
    fn is_qubit(&self) -> bool {
        self.inner.is_qubit()
    }

    /// Qubit indices assigned to each site by `to_qubit_circuit()`.
    fn qubit_layout(&self) -> Vec<Vec<usize>> {
        self.inner.qubit_layout()
    }

    /// Compile this mixed-dimension circuit into an exact pure-qubit (`d = 2`)
    /// `Circuit` via `encoding="binary"` (default) or `encoding="gray"`, ready
    /// for qubit engines, `optimize(basis="cx")`, and OpenQASM 3 / hardware export.
    #[pyo3(signature = (encoding="binary"))]
    fn to_qubit_circuit(&self, encoding: &str) -> PyResult<Self> {
        let enc = qudit::parse_encoding(encoding)?;
        Ok(PyCircuit {
            inner: self.inner.to_qubit_circuit_with(enc).map_err(to_py_err)?,
        })
    }

    #[getter]
    fn n_clbits(&self) -> usize {
        self.inner.n_clbits()
    }

    /// Whether the circuit is only gates (no measurement, reset or
    /// classical control).
    #[getter]
    fn is_unitary(&self) -> bool {
        self.inner.is_unitary()
    }

    /// Measure `qubit` into classical bit `clbit`.
    fn measure(
        mut slf: PyRefMut<'_, Self>,
        qubit: usize,
        clbit: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner
            .push_instruction(Instruction::Measure { qubit, clbit })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Measure every qubit `q` into classical bit `q`, adding classical bits
    /// if needed.
    fn measure_all(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.inner.measure_all();
        slf
    }

    /// Measure `qubit` and set it to |0⟩.
    fn reset(mut slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner
            .push_instruction(Instruction::Reset { qubit })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Run `then` if the classical bits `clbits` (one index, or a list with
    /// the least significant first) hold `value`, else `otherwise`. Branches
    /// are circuits on the same qubits and classical bits.
    #[pyo3(signature = (clbits, value, then, otherwise=None))]
    fn if_test<'py>(
        mut slf: PyRefMut<'py, Self>,
        clbits: Clbits,
        value: u64,
        then: PyRef<'_, PyCircuit>,
        otherwise: Option<PyRef<'_, PyCircuit>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let otherwise = match otherwise {
            Some(c) => c.inner.clone(),
            None => Circuit::from_dims_with_clbits(slf.inner.dims().to_vec(), slf.inner.n_clbits())
                .map_err(to_py_err)?,
        };
        let condition = Condition {
            clbits: clbits.into_vec(),
            value,
        };
        slf.inner
            .push_instruction(Instruction::IfElse {
                condition: condition.into(),
                then: Box::new(then.inner.clone()),
                otherwise: Box::new(otherwise),
            })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Run `then` if the classical expression `condition` is nonzero, else
    /// `otherwise`. Expressions are nested tuples: `("bit", c)`,
    /// `("register", [c0, c1, …])` (least significant first),
    /// `("value", v)`, `("not", e)`, `("bit_not", e, width)`, and
    /// `(op, a, b)` for op in `and or bit_and bit_or bit_xor == != < <= > >=`.
    #[pyo3(signature = (condition, then, otherwise=None))]
    fn if_expr<'py>(
        mut slf: PyRefMut<'py, Self>,
        condition: &Bound<'_, PyAny>,
        then: PyRef<'_, PyCircuit>,
        otherwise: Option<PyRef<'_, PyCircuit>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let otherwise = match otherwise {
            Some(c) => c.inner.clone(),
            None => Circuit::from_dims_with_clbits(slf.inner.dims().to_vec(), slf.inner.n_clbits())
                .map_err(to_py_err)?,
        };
        slf.inner
            .push_instruction(Instruction::IfElse {
                condition: parse_expr(condition)?,
                then: Box::new(then.inner.clone()),
                otherwise: Box::new(otherwise),
            })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Set classical bit `clbit` to whether the classical expression `value`
    /// (see `if_expr`) is nonzero.
    fn assign<'py>(
        mut slf: PyRefMut<'py, Self>,
        clbit: usize,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.inner
            .push_instruction(Instruction::Assign {
                clbit,
                value: parse_expr(value)?,
            })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Run `body` while the classical expression `condition` (see
    /// `if_expr`) is nonzero, testing before each pass. Runs that loop a
    /// million times raise.
    fn while_loop<'py>(
        mut slf: PyRefMut<'py, Self>,
        condition: &Bound<'_, PyAny>,
        body: PyRef<'_, PyCircuit>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.inner
            .push_instruction(Instruction::While {
                condition: parse_expr(condition)?,
                body: Box::new(body.inner.clone()),
            })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Run each circuit of `passes` in turn: a `for` loop whose bodies may
    /// `break_loop` or `continue_loop` (loops without either can simply be
    /// appended pass by pass).
    fn for_loop<'py>(
        mut slf: PyRefMut<'py, Self>,
        passes: Vec<PyRef<'_, PyCircuit>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let passes = passes.iter().map(|p| p.inner.clone()).collect();
        slf.inner
            .push_instruction(Instruction::For { passes })
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Leave the innermost enclosing loop (valid only inside a loop body).
    fn break_loop(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner
            .push_instruction(Instruction::Break)
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Go on to the innermost enclosing loop's next pass.
    fn continue_loop(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner
            .push_instruction(Instruction::Continue)
            .map_err(to_py_err)?;
        Ok(slf)
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    #[getter]
    fn global_phase(&self) -> f64 {
        self.inner.global_phase()
    }

    #[setter]
    fn set_global_phase(&mut self, phase: f64) {
        self.inner.set_global_phase(phase);
    }

    fn copy(&self) -> Self {
        self.clone()
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    fn __deepcopy__(&self, memo: &Bound<'_, PyAny>) -> Self {
        let _ = memo;
        self.clone()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        if self.inner.is_qubit() {
            format!(
                "Circuit(n_qubits={}, n_clbits={}, ops={}, instructions={})",
                self.inner.n_qubits(),
                self.inner.n_clbits(),
                self.inner.len(),
                self.inner.instructions().len()
            )
        } else {
            format!(
                "Circuit(dims={:?}, ops={})",
                self.inner.dims(),
                self.inner.len()
            )
        }
    }

    /// Create a new parameter, usable as any rotation angle (also as
    /// `2 * a - 0.5 * b + 0.1` and similar).
    fn parameter(&mut self) -> PyParameter {
        PyParameter::from_param(self.inner.parameter())
    }

    /// Create `n` new parameters.
    fn parameters(&mut self, n: usize) -> Vec<PyParameter> {
        (0..n).map(|_| self.parameter()).collect()
    }

    /// Number of parameters; `bind` takes this many values.
    #[getter]
    fn n_parameters(&self) -> usize {
        self.inner.n_parameters()
    }

    /// The circuit with each parameter replaced by its value.
    fn bind(&self, values: Vec<f64>) -> PyResult<Self> {
        Ok(PyCircuit {
            inner: self.inner.bind(&values).map_err(to_py_err)?,
        })
    }

    /// The circuit that undoes this one.
    fn inverse(&self) -> Self {
        PyCircuit {
            inner: self.inner.inverse(),
        }
    }

    /// Circuit depth: the longest path through operations sharing qubits.
    /// With `two_qubit_only=True`, counts only multi-qubit operations (same as
    /// `two_qubit_depth()`).
    #[pyo3(signature = (two_qubit_only=false))]
    fn depth(&self, two_qubit_only: bool) -> usize {
        if two_qubit_only {
            self.inner.two_qubit_depth()
        } else {
            self.inner.depth()
        }
    }

    /// Circuit depth considering only multi-qubit operations (single-qubit
    /// gates contribute 0; undecomposed weight-`w` Pauli rotations contribute
    /// their ladder depth `2*(w - 1)`).
    fn two_qubit_depth(&self) -> usize {
        self.inner.two_qubit_depth()
    }

    /// Gate and instruction counts keyed by lowercase name (e.g. `"cx"`, `"rz"`, `"u"`).
    fn gate_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (name, count) in self.inner.gate_counts() {
            dict.set_item(name, count)?;
        }
        Ok(dict)
    }

    /// Return a losslessly optimized equivalent circuit.
    ///
    /// - `level`: 0 (no-op), 1 (identity removal, adjacent cancellation and
    ///   1-qubit consolidation), 2 (default: commutation cancellation, local
    ///   Clifford/swap rewrites, exact two-qubit KAK synthesis, and smart
    ///   Pauli-gadget lowering under `basis="cx"`), or 3 (heavy: multi-qubit
    ///   Clifford/Pauli propagation, Pauli-rotation conjugation, and GF(2)
    ///   CNOT subcircuit optimization).
    /// - `basis`: `"native"` (default, uses ketrs's full standard gate set),
    ///   `"cx"` (lowers two-qubit gates and Pauli rotations to `{CX, 1q}`),
    ///   or `"clifford+t"` (synthesizes into `{H, S, Sdg, T, Tdg, X, Y, Z, CX}`
    ///   to per-rotation operator-norm precision `eps`).
    /// - `tolerance`: numerical tolerance for equivalence checks (default `1e-12`).
    /// - `remove_diagonal_before_measure`: remove diagonal gates immediately
    ///   before measurement/reset at level ≥ 2 (default `True`).
    /// - `preserve_real`: keep real circuits runnable on `dtype="real"`.
    ///   `None` (default) preserves realness under `basis="native"` and allows
    ///   general complex `{U, CX}` synthesis under `basis="cx"`.
    /// - `eps`: target per-gate operator-norm accuracy in `[1e-10, 0.5]` for
    ///   `basis="clifford+t"` (default `1e-6`). Uses pure-Rust Ross–Selinger
    ///   `gridsynth` (`~3.02 · log₂(1/eps)` T gates per axial rotation, matching
    ///   `estimate_resources()`), with a lazily initialized Solovay–Kitaev fallback.
    #[pyo3(signature = (level=2, basis="native", tolerance=1e-12, remove_diagonal_before_measure=true, preserve_real=None, eps=1e-6))]
    #[allow(clippy::too_many_arguments)]
    fn optimize(
        &self,
        py: Python<'_>,
        level: u8,
        basis: &str,
        tolerance: f64,
        remove_diagonal_before_measure: bool,
        preserve_real: Option<bool>,
        eps: f64,
    ) -> PyResult<Self> {
        let level = OptimizationLevel::try_from(level).map_err(to_py_err)?;
        let basis = match basis {
            "native" => Basis::Native,
            "cx" => Basis::Cx,
            "clifford+t" | "clifford_t" => {
                if !(eps.is_finite() && (1e-10..=0.5).contains(&eps)) {
                    return Err(PyValueError::new_err(format!(
                        "eps for clifford+t synthesis must be finite and in [1e-10, 0.5], got {eps}"
                    )));
                }
                Basis::CliffordT { eps }
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "basis must be 'native', 'cx', or 'clifford+t', got {basis:?}"
                )));
            }
        };
        let options = OptimizeOptions {
            level,
            basis,
            tolerance,
            remove_diagonal_before_measure,
            preserve_real,
        };
        let inner = py.detach(|| self.inner.optimize_with(&options));
        Ok(PyCircuit { inner })
    }

    /// Repeat this unitary circuit `count` times in O(1) memory using an
    /// internal compressed repeat block.
    fn repeat(&self, count: i64) -> PyResult<Self> {
        if count < 0 {
            return Err(PyValueError::new_err(format!(
                "repeat count must be non-negative, got {count}"
            )));
        }
        Ok(PyCircuit {
            inner: self.inner.repeat(count as u64).map_err(to_py_err)?,
        })
    }

    fn __mul__(&self, count: i64) -> PyResult<Self> {
        self.repeat(count)
    }

    fn __rmul__(&self, count: i64) -> PyResult<Self> {
        self.repeat(count)
    }

    fn __pow__(&self, count: i64, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "Circuit power does not support modulo",
            ));
        }
        if count < 0 {
            if !self.inner.is_unitary() {
                return Err(PyValueError::new_err(
                    "negative circuit power requires a unitary circuit",
                ));
            }
            let abs = count.unsigned_abs();
            let inv = self.inner.inverse();
            Ok(PyCircuit {
                inner: inv.repeat(abs).map_err(to_py_err)?,
            })
        } else {
            Ok(PyCircuit {
                inner: self.inner.repeat(count as u64).map_err(to_py_err)?,
            })
        }
    }

    /// Expand any internal compressed repeat blocks into a flat circuit.
    fn flatten(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.flatten()).map_err(to_py_err)?;
        Ok(PyCircuit { inner })
    }

    /// Estimate fault-tolerant Clifford+T resources (logical qubits, T-count,
    /// T-depth, Toffoli count, Clifford count, rotation count) without
    /// simulating or flattening repeated subroutines.
    #[pyo3(signature = (eps=1e-10))]
    fn estimate_resources(&self, py: Python<'_>, eps: f64) -> PyResult<PyResourceEstimate> {
        let inner = py
            .detach(|| self.inner.estimate_resources(eps))
            .map_err(to_py_err)?;
        Ok(PyResourceEstimate { inner })
    }

    /// The circuit as an OpenQASM 3 program (qubits `q`, bits `c`,
    /// parameters `input float[64] p0;` …), readable by `from_qasm` and by
    /// Qiskit's `qasm3.loads`.
    fn to_qasm(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| self.inner.to_qasm()).py_err()
    }

    /// This circuit applied only where every one of `controls` (qubits it
    /// doesn't act on) is `|1⟩`. Parameters carry over.
    fn control(&self, py: Python<'_>, controls: Vec<usize>) -> PyResult<Self> {
        let inner = py.detach(|| self.inner.control(&controls)).py_err()?;
        Ok(PyCircuit { inner })
    }

    /// Append every operation of `other`, which must have the same width.
    fn extend<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: PyRef<'_, PyCircuit>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.inner.extend(&other.inner).map_err(to_py_err)?;
        Ok(slf)
    }

    fn h(mut slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(qubit).map_err(to_py_err)?;
        slf.inner.h(qubit);
        Ok(slf)
    }
    fn x(mut slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(qubit).map_err(to_py_err)?;
        slf.inner.x(qubit);
        Ok(slf)
    }
    fn y(slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::gate(slf, Gate::Y, qubit)
    }
    fn z(mut slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(qubit).map_err(to_py_err)?;
        slf.inner.z(qubit);
        Ok(slf)
    }
    /// Generalized Pauli-X / cyclic shift `X^k |j⟩ = |(j + k) mod d⟩`.
    #[pyo3(signature = (site, k=1))]
    fn shift(mut slf: PyRefMut<'_, Self>, site: usize, k: isize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(site).map_err(to_py_err)?;
        slf.inner.shift(site, k);
        Ok(slf)
    }
    /// Generalized Pauli-Z / clock gate `Z^k |j⟩ = exp(2πi k j / d) |j⟩`.
    #[pyo3(signature = (site, k=1))]
    fn clock(mut slf: PyRefMut<'_, Self>, site: usize, k: isize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(site).map_err(to_py_err)?;
        slf.inner.clock(site, k);
        Ok(slf)
    }
    /// Single-site discrete Fourier transform (reduces to Hadamard for `d = 2`).
    fn dft(mut slf: PyRefMut<'_, Self>, site: usize) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(site).map_err(to_py_err)?;
        slf.inner.dft(site);
        Ok(slf)
    }
    /// Prepare computational basis state `|indices[0], …, indices[n-1]⟩` from `|0…0⟩`.
    fn set_basis(mut slf: PyRefMut<'_, Self>, indices: Vec<usize>) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.set_basis(&indices).map_err(to_py_err)?;
        Ok(slf)
    }
    fn s(slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::gate(slf, Gate::S, qubit)
    }
    fn sdg(slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::gate(slf, Gate::Sdg, qubit)
    }
    fn t(slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::gate(slf, Gate::T, qubit)
    }
    fn tdg(slf: PyRefMut<'_, Self>, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::gate(slf, Gate::Tdg, qubit)
    }
    fn rx(slf: PyRefMut<'_, Self>, theta: AngleArg, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &theta, &[qubit], true, |c, a| {
            c.rx(a, qubit);
        })
    }
    fn ry(slf: PyRefMut<'_, Self>, theta: AngleArg, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &theta, &[qubit], true, |c, a| {
            c.ry(a, qubit);
        })
    }
    fn rz(slf: PyRefMut<'_, Self>, theta: AngleArg, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &theta, &[qubit], true, |c, a| {
            c.rz(a, qubit);
        })
    }
    fn p(slf: PyRefMut<'_, Self>, lam: AngleArg, qubit: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &lam, &[qubit], true, |c, a| {
            c.p(a, qubit);
        })
    }
    fn u(
        slf: PyRefMut<'_, Self>,
        theta: f64,
        phi: f64,
        lam: f64,
        qubit: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let gate = Gate::U {
            theta,
            phi,
            lambda: lam,
        };
        Self::gate(slf, gate, qubit)
    }
    /// Arbitrary single-site unitary (`d × d` array or nested sequence).
    fn unitary<'py>(
        mut slf: PyRefMut<'py, Self>,
        matrix: &Bound<'py, PyAny>,
        qubit: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let d = slf.inner.site_dim(qubit).py_err()?;
        if d == 2 {
            let m2 = numpy_ext::extract_matrix2(matrix)?;
            return Self::gate(slf, Gate::Unitary(m2), qubit);
        }
        let data = numpy_ext::extract_2d_c64(matrix, d)?;
        slf.inner.qudit_unitary(data, qubit).py_err()?;
        Ok(slf)
    }

    fn cx(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(control).map_err(to_py_err)?;
        slf.inner.site_dim(target).map_err(to_py_err)?;
        if control == target {
            return Err(to_py_err(Error::DuplicateQubit(control)));
        }
        slf.inner.cx(control, target);
        Ok(slf)
    }
    /// Generalized controlled cyclic shift `|c, t⟩ → |c, (t + k·c) mod d_t⟩`.
    #[pyo3(signature = (control, target, k=1))]
    fn cshift(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        target: usize,
        k: isize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(control).map_err(to_py_err)?;
        slf.inner.site_dim(target).map_err(to_py_err)?;
        if control == target {
            return Err(to_py_err(Error::DuplicateQubit(control)));
        }
        slf.inner.cshift(control, target, k);
        Ok(slf)
    }
    fn cy(slf: PyRefMut<'_, Self>, control: usize, target: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::controlled(slf, Gate::Y, control, target)
    }
    fn cz(
        mut slf: PyRefMut<'_, Self>,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.site_dim(control).map_err(to_py_err)?;
        slf.inner.site_dim(target).map_err(to_py_err)?;
        if control == target {
            return Err(to_py_err(Error::DuplicateQubit(control)));
        }
        slf.inner.cz(control, target);
        Ok(slf)
    }
    fn cp(
        slf: PyRefMut<'_, Self>,
        lam: AngleArg,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &lam, &[control, target], true, |c, a| {
            c.cp(a, control, target);
        })
    }
    /// Alias for `cp(lam, control, target)`.
    fn cphase(
        slf: PyRefMut<'_, Self>,
        lam: AngleArg,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::cp(slf, lam, control, target)
    }
    fn crx(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &theta, &[control, target], false, |c, a| {
            c.crx(a, control, target);
        })
    }
    fn cry(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &theta, &[control, target], false, |c, a| {
            c.cry(a, control, target);
        })
    }
    fn crz(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::rotation(slf, &theta, &[control, target], false, |c, a| {
            c.crz(a, control, target);
        })
    }
    /// Controlled arbitrary single-qubit unitary (`2 × 2` array or nested sequence).
    fn cunitary<'py>(
        slf: PyRefMut<'py, Self>,
        matrix: &Bound<'py, PyAny>,
        control: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let m2 = numpy_ext::extract_matrix2(matrix)?;
        Self::controlled(slf, Gate::Unitary(m2), control, target)
    }
    fn swap(slf: PyRefMut<'_, Self>, a: usize, b: usize) -> PyResult<PyRefMut<'_, Self>> {
        Self::push(slf, Operation::Swap(a, b))
    }
    /// Toffoli: `X` on `target` when both controls are `|1⟩`.
    fn ccx(
        slf: PyRefMut<'_, Self>,
        control1: usize,
        control2: usize,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::mcx(slf, vec![control1, control2], target)
    }
    /// `X` on `target` when every one of `controls` is `|1⟩`.
    fn mcx(
        slf: PyRefMut<'_, Self>,
        controls: Vec<usize>,
        target: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::push(
            slf,
            Operation::MultiControlled {
                gate: Gate::X,
                controls,
                target,
            },
        )
    }
    /// An arbitrary single-qubit unitary (`2 × 2` array or nested sequence) on
    /// `target`, applied when every one of `controls` is `|1⟩`.
    fn multi_controlled<'py>(
        slf: PyRefMut<'py, Self>,
        matrix: &Bound<'py, PyAny>,
        controls: Vec<usize>,
        target: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let m2 = numpy_ext::extract_matrix2(matrix)?;
        Self::push(
            slf,
            Operation::MultiControlled {
                gate: Gate::Unitary(m2),
                controls,
                target,
            },
        )
    }
    /// Controlled-SWAP (Fredkin): swap `a` and `b` when `control` (an `int`
    /// or sequence of control qubits) is all `|1⟩`.
    fn cswap<'py>(
        slf: PyRefMut<'py, Self>,
        control: &Bound<'py, PyAny>,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let controls: Vec<usize> = if let Ok(c) = control.extract::<usize>() {
            vec![c]
        } else {
            control.extract::<Vec<usize>>()?
        };
        Self::push(slf, Operation::ControlledSwap { controls, a, b })
    }
    /// `exp(-iθ/2 · P)` for the Pauli string `label` (rightmost character on
    /// the first qubit). Without `qubits`, character `k` from the right acts
    /// on qubit `k`; otherwise it acts on `qubits[k]`.
    #[pyo3(signature = (theta, label, qubits=None))]
    fn pauli_rotation<'py>(
        slf: PyRefMut<'py, Self>,
        theta: AngleArg,
        label: &str,
        qubits: Option<Vec<usize>>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mut pauli = PauliString::from_label(label).map_err(to_py_err)?;
        if let Some(map) = qubits {
            if map.len() != label.chars().count() {
                return Err(PyValueError::new_err(format!(
                    "label {label:?} has {} characters but {} qubits were given",
                    label.chars().count(),
                    map.len()
                )));
            }
            pauli = pauli.remap(&map).map_err(to_py_err)?;
        }
        let qubits: Vec<usize> = pauli.qubits().collect();
        Self::rotation(slf, &theta, &qubits, false, |c, a| {
            c.pauli_rotation(a, pauli);
        })
    }
    /// `exp(-iθ/2 · X⊗X)`.
    fn rxx(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::pauli_rotation(slf, theta, "XX", Some(vec![a, b]))
    }
    /// `exp(-iθ/2 · Y⊗Y)`.
    fn ryy(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::pauli_rotation(slf, theta, "YY", Some(vec![a, b]))
    }
    /// `exp(-iθ/2 · Z⊗Z)`.
    fn rzz(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        Self::pauli_rotation(slf, theta, "ZZ", Some(vec![a, b]))
    }
    /// `exp(-iθ/2 · Z_a X_b)`, as Qiskit's `rzx` on `[a, b]`.
    fn rzx(
        slf: PyRefMut<'_, Self>,
        theta: AngleArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'_, Self>> {
        // Label characters run from the last qubit to the first.
        Self::pauli_rotation(slf, theta, "XZ", Some(vec![a, b]))
    }

    /// Append `steps` repetitions of a Trotter–Suzuki formula for
    /// `exp(-iHt)`: order 1 (Lie–Trotter), 2 (symmetric), or any higher even
    /// order by Suzuki's recursion. Terms are applied in the order given.
    #[pyo3(signature = (hamiltonian, time, steps=1, order=1))]
    fn pauli_evolution<'py>(
        mut slf: PyRefMut<'py, Self>,
        hamiltonian: Observable,
        time: f64,
        steps: usize,
        order: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let sum = hamiltonian.into_sum()?;
        slf.inner
            .pauli_evolution(&sum, time, steps, order)
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Arbitrary two-qubit unitary (`4 × 4` array or nested sequence). The
    /// matrix basis index is `2·b(q1) + b(q0)`, as for Qiskit's `UnitaryGate`
    /// on `[q0, q1]`.
    fn unitary2<'py>(
        slf: PyRefMut<'py, Self>,
        matrix: &Bound<'py, PyAny>,
        q0: usize,
        q1: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let m4 = numpy_ext::extract_matrix4(matrix)?;
        Self::push(
            slf,
            Operation::Unitary2 {
                matrix: Box::new(m4),
                qubits: [q0, q1],
            },
        )
    }

    /// Arbitrary two-site unitary on `(a, b)` of shape `(d_a * d_b, d_a * d_b)`
    /// in tensor basis order `|p_a, p_b⟩`.
    fn two_site_unitary<'py>(
        mut slf: PyRefMut<'py, Self>,
        matrix: &Bound<'py, PyAny>,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let da = slf.inner.site_dim(a).py_err()?;
        let db = slf.inner.site_dim(b).py_err()?;
        let data = numpy_ext::extract_2d_c64(matrix, da * db)?;
        slf.inner.two_site_unitary(data, a, b).py_err()?;
        Ok(slf)
    }

    /// Append a Trotter–Suzuki product formula for `exp(-i op * time)` (`steps`
    /// steps of `order` 1, 2, or higher even order). Accepts an `Operator`,
    /// `PauliSum`, Pauli label, or `(label, coeff)` list.
    #[pyo3(signature = (operator, time, steps=1, order=2))]
    fn trotter_evolution<'py>(
        mut slf: PyRefMut<'py, Self>,
        operator: Observable,
        time: f64,
        steps: usize,
        order: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let n = slf.inner.n_sites();
        let op = match operator {
            Observable::Op(o) => o.inner,
            Observable::Mpo(m) => Operator::from_mpo(m.inner),
            other => Operator::from_pauli_sum(other.into_sum()?, n).map_err(to_py_err)?,
        };
        slf.inner
            .trotter_evolution(&op, time, steps, order)
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Append continuous-time Hamiltonian evolution `exp(-i H time)` under an
    /// `MPO` or `Operator`.
    #[pyo3(signature = (mpo, time, steps=None))]
    fn evolve<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        mpo: qudit::MpoOrOp,
        time: f64,
        steps: Option<usize>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let m = mpo.into_mpo(py)?;
        slf.inner.evolve(m, time, steps).map_err(to_py_err)?;
        Ok(slf)
    }
}

/// A real linear combination of Pauli strings, such as a Hamiltonian.
#[pyclass(name = "PauliSum", module = "ketrs", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyPauliSum {
    pub(crate) inner: PauliSum,
}

#[pymethods]
impl PyPauliSum {
    /// Build from `(label, coefficient)` pairs, like Qiskit's
    /// `SparsePauliOp.from_list`. The rightmost label character is qubit 0.
    #[new]
    fn new(terms: Vec<(String, f64)>) -> PyResult<Self> {
        let inner =
            PauliSum::from_list(terms.iter().map(|(l, c)| (l.as_str(), *c))).map_err(to_py_err)?;
        Ok(PyPauliSum { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.terms().len()
    }

    fn __repr__(&self) -> String {
        format!("PauliSum(terms={})", self.inner.terms().len())
    }

    /// One more than the highest qubit any term acts on.
    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.min_qubits()
    }

    /// `(label, coefficient)` pairs, with labels padded to `n_qubits`
    /// characters (default: the smallest width that fits).
    #[pyo3(signature = (n_qubits=None))]
    fn to_list(&self, n_qubits: Option<usize>) -> PyResult<Vec<(String, f64)>> {
        let n = n_qubits.unwrap_or(self.inner.min_qubits());
        if n < self.inner.min_qubits() {
            return Err(PyValueError::new_err(format!(
                "terms need {} qubits, got {n}",
                self.inner.min_qubits()
            )));
        }
        Ok(self
            .inner
            .terms()
            .iter()
            .map(|(c, string)| {
                let mut label = vec!['I'; n];
                for &(q, p) in string.ops() {
                    label[n - 1 - q] = match p {
                        Pauli::I => 'I',
                        Pauli::X => 'X',
                        Pauli::Y => 'Y',
                        Pauli::Z => 'Z',
                    };
                }
                (label.into_iter().collect(), *c)
            })
            .collect())
    }

    /// Merge repeated strings and drop terms with |coefficient| ≤ `tolerance`.
    #[pyo3(signature = (tolerance=0.0))]
    fn simplify(&self, tolerance: f64) -> Self {
        PyPauliSum {
            inner: self.inner.simplify(tolerance),
        }
    }

    /// Σ|cₖ|, an upper bound on the spectral norm.
    fn coefficient_norm(&self) -> f64 {
        self.inner.coefficient_norm()
    }
}

/// A Hermitian operator stored as a sparse matrix in the computational
/// basis (row and column `i` are basis state `i`, qubit 0 the least
/// significant bit).
///
/// For operators that are sparse as matrices but long as Pauli sums, such as
/// hops whose amplitude depends on the whole configuration.
/// `Statevector.expectation`, `apply_operator` and `evolve` accept one in
/// place of a `PauliSum`.
#[pyclass(name = "SparseOperator", module = "ketrs", frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct PySparseOperator {
    pub(crate) inner: Arc<SparseOperator>,
}

#[pymethods]
impl PySparseOperator {
    /// Build from CSR arrays on `n_qubits` qubits: row `i` holds
    /// `data[indptr[i]:indptr[i+1]]` in columns `indices[indptr[i]:indptr[i+1]]`.
    /// Repeated entries are summed. Raises `ValueError` unless the matrix is
    /// Hermitian.
    #[new]
    fn new(
        py: Python<'_>,
        n_qubits: usize,
        indptr: PyReadonlyArray1<'_, i64>,
        indices: PyReadonlyArray1<'_, i64>,
        data: PyReadonlyArray1<'_, C64>,
    ) -> PyResult<Self> {
        let to_usize = |a: &PyReadonlyArray1<'_, i64>, name: &str| -> PyResult<Vec<usize>> {
            a.as_array()
                .iter()
                .map(|&v| {
                    usize::try_from(v)
                        .map_err(|_| PyValueError::new_err(format!("{name} has a negative entry")))
                })
                .collect()
        };
        let indptr = to_usize(&indptr, "indptr")?;
        let indices = to_usize(&indices, "indices")?;
        let data = data.as_array().to_vec();
        let inner = py
            .detach(|| SparseOperator::from_csr(n_qubits, indptr, indices, data))
            .map_err(to_py_err)?;
        Ok(PySparseOperator {
            inner: Arc::new(inner),
        })
    }

    /// Build from any SciPy sparse matrix or array (anything with
    /// `tocsr()`), or a dense 2-D NumPy array, whose size is a power of two.
    #[staticmethod]
    fn from_scipy(py: Python<'_>, matrix: &Bound<'_, PyAny>) -> PyResult<Self> {
        let csr = if matrix.hasattr("tocsr")? {
            matrix.call_method0("tocsr")?
        } else {
            py.import("scipy.sparse")?
                .call_method1("csr_matrix", (matrix,))?
        };
        let shape: (usize, usize) = csr.getattr("shape")?.extract()?;
        if shape.0 != shape.1 || !shape.0.is_power_of_two() {
            return Err(PyValueError::new_err(format!(
                "matrix must be square with a power-of-two size, got {shape:?}"
            )));
        }
        let n_qubits = shape.0.trailing_zeros() as usize;
        let as_type = |name: &str, dtype: &str| -> PyResult<Bound<'_, PyAny>> {
            csr.getattr(name)?.call_method1("astype", (dtype,))
        };
        let indptr = as_type("indptr", "int64")?;
        let indices = as_type("indices", "int64")?;
        let data = as_type("data", "complex128")?;
        Self::new(
            py,
            n_qubits,
            indptr.extract()?,
            indices.extract()?,
            data.extract()?,
        )
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    /// Number of stored entries.
    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    /// Whether every entry is real.
    #[getter]
    fn is_real(&self) -> bool {
        self.inner.is_real()
    }

    fn __repr__(&self) -> String {
        format!(
            "SparseOperator(n_qubits={}, nnz={})",
            self.inner.n_qubits(),
            self.inner.nnz()
        )
    }
}

/// Anything `Statevector` and `MPS` accept as an observable / Hamiltonian.
#[derive(FromPyObject)]
enum Observable {
    Sum(PyPauliSum),
    Sparse(PySparseOperator),
    Op(qudit::PyOperator),
    Mpo(qudit::PyQuditMpo),
    Label(String),
    List(Vec<(String, f64)>),
}

impl Observable {
    fn into_sum(self) -> PyResult<PauliSum> {
        match self {
            Observable::Sparse(_) => Err(PyValueError::new_err(
                "a SparseOperator is accepted only by Statevector.expectation, \
                 apply_operator and evolve; use a PauliSum here",
            )),
            Observable::Op(o) => {
                if let Some(s) = o.inner.as_pauli_sum() {
                    Ok(s.clone())
                } else {
                    Err(PyValueError::new_err(
                        "Operator is not a qubit PauliSum; pass a PauliSum or call to_pauli_sum()",
                    ))
                }
            }
            Observable::Mpo(_) => Err(PyValueError::new_err("expected a PauliSum here, got MPO")),
            Observable::Sum(s) => Ok(s.inner),
            Observable::Label(label) => PauliString::from_label(&label)
                .map(PauliSum::from)
                .map_err(to_py_err),
            Observable::List(terms) => Ok(PyPauliSum::new(terms)?.inner),
        }
    }

    fn into_mpo(self, py: Python<'_>, dims: &[usize]) -> PyResult<QuditMpo> {
        match self {
            Observable::Mpo(m) => Ok(m.inner),
            Observable::Op(o) => py.detach(|| o.inner.mpo().cloned()).map_err(to_py_err),
            Observable::Sum(s) => {
                if dims.iter().all(|&d| d == 2) {
                    let n = dims.len();
                    py.detach(|| {
                        Operator::from_pauli_sum(s.inner, n).and_then(|o| o.to_mpo(1e-12, None))
                    })
                    .map_err(to_py_err)
                } else {
                    Err(PyValueError::new_err(
                        "PauliSum requires qubit (d=2) sites; use Operator or MPO for \
                         mixed-dimension states",
                    ))
                }
            }
            Observable::Label(label) => {
                let sum = PauliString::from_label(&label)
                    .map(PauliSum::from)
                    .map_err(to_py_err)?;
                Observable::Sum(PyPauliSum { inner: sum }).into_mpo(py, dims)
            }
            Observable::List(terms) => {
                let sum = PyPauliSum::new(terms)?;
                Observable::Sum(sum).into_mpo(py, dims)
            }
            Observable::Sparse(_) => Err(PyValueError::new_err(
                "SparseOperator is only supported on pure-qubit Statevector",
            )),
        }
    }
}

/// Either a single observable or a sequence of observables.
///
/// A non-empty sequence of `(label, coeff)` pairs (`[("ZZ", 1.0), ("XI", 0.5)]`)
/// is parsed as a single `PauliSum` observable; any other sequence (including
/// `[]`, `["ZZ", "XI"]`, `[h0, h1]`, or `[[("ZZ", 1.0)]]`) is treated as a
/// batch of observables.
pub(crate) enum ObservableInput {
    Single(Observable),
    Many(Vec<Observable>),
}

impl<'a, 'py> pyo3::FromPyObject<'a, 'py> for ObservableInput {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(s) = obj.extract::<PyPauliSum>() {
            return Ok(ObservableInput::Single(Observable::Sum(s)));
        }
        if let Ok(sp) = obj.extract::<PySparseOperator>() {
            return Ok(ObservableInput::Single(Observable::Sparse(sp)));
        }
        if let Ok(op) = obj.extract::<qudit::PyOperator>() {
            return Ok(ObservableInput::Single(Observable::Op(op)));
        }
        if let Ok(mpo) = obj.extract::<qudit::PyQuditMpo>() {
            return Ok(ObservableInput::Single(Observable::Mpo(mpo)));
        }
        if let Ok(label) = obj.extract::<String>() {
            return Ok(ObservableInput::Single(Observable::Label(label)));
        }
        if obj.is_instance_of::<PyBytes>() {
            return Err(PyTypeError::new_err(
                "expected an Observable (PauliSum, SparseOperator, Operator, MPO, str, \
                 [(label, coeff), ...]) or a sequence of observables",
            ));
        }
        // Single-pass sequence extraction (never double-iterates one-shot iterators).
        let items: Vec<Bound<'py, PyAny>> = if let Ok(seq) = obj.cast::<PySequence>() {
            let n = seq.len()?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(seq.get_item(i)?);
            }
            out
        } else if obj.getattr("ndim").is_ok() {
            // Support 1-D NumPy arrays of observable labels / objects (e.g. np.array(["ZZ", "XI"])).
            let as_list = obj.call_method0("tolist")?;
            let seq = as_list.cast::<PySequence>()?;
            let n = seq.len()?;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(seq.get_item(i)?);
            }
            out
        } else {
            return Err(PyTypeError::new_err(
                "expected an Observable (PauliSum, SparseOperator, Operator, MPO, str, \
                 [(label, coeff), ...]) or a sequence of observables",
            ));
        };

        // Check if non-empty sequence of `(label, real_coeff)` pairs -> single PauliSum.
        if !items.is_empty() {
            let mut terms = Vec::with_capacity(items.len());
            let mut all_pairs = true;
            for item in &items {
                if let Ok(pair) = item.cast::<PySequence>()
                    && !item.is_instance_of::<PyString>()
                    && !item.is_instance_of::<PyBytes>()
                    && pair.len().ok() == Some(2)
                    && let Ok(lbl) = pair.get_item(0).and_then(|v| v.extract::<String>())
                    && let Ok(c_obj) = pair.get_item(1)
                    && !c_obj.is_instance_of::<PyBool>()
                    && let Ok(c) = c_obj.extract::<f64>()
                {
                    terms.push((lbl, c));
                } else {
                    all_pairs = false;
                    break;
                }
            }
            if all_pairs {
                return Ok(ObservableInput::Single(Observable::List(terms)));
            }
        }

        let mut many = Vec::with_capacity(items.len());
        for item in items {
            let obs = item.extract::<Observable>().map_err(|_| {
                PyTypeError::new_err(
                    "expected an Observable (PauliSum, SparseOperator, Operator, MPO, str, \
                     [(label, coeff), ...]) or a sequence of observables",
                )
            })?;
            many.push(obs);
        }
        Ok(ObservableInput::Many(many))
    }
}

/// Internal helper for `ketrs.jax` / `ketrs.torch` so Python bridges classify
/// single vs multi-observable inputs with the exact same `ObservableInput`
/// rules as Rust (`None` for a single observable, `Some(m)` for `m` observables).
#[pyfunction]
fn _observable_count(observable: ObservableInput) -> Option<usize> {
    match observable {
        ObservableInput::Single(_) => None,
        ObservableInput::Many(v) => Some(v.len()),
    }
}

fn rng_from_seed(seed: Option<u64>) -> StdRng {
    match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_os_rng(),
    }
}

/// The amplitude type behind a Python `Statevector`.
#[derive(Clone)]
enum State {
    Complex(Statevector),
    Real(RealStatevector),
    Complex32(Statevector32),
    Real32(RealStatevector32),
}

#[derive(Clone, Copy, PartialEq)]
enum DType {
    Complex,
    Real,
    Complex32,
    Real32,
}

impl DType {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "complex" | "complex128" => Ok(DType::Complex),
            "real" | "float64" => Ok(DType::Real),
            "complex64" => Ok(DType::Complex32),
            "float32" => Ok(DType::Real32),
            _ => Err(PyValueError::new_err(format!(
                "dtype must be 'complex', 'real', 'complex64' or 'float32', got {name:?}"
            ))),
        }
    }

    /// The numpy name of each dtype.
    fn name(self) -> &'static str {
        match self {
            DType::Complex => "complex128",
            DType::Real => "float64",
            DType::Complex32 => "complex64",
            DType::Real32 => "float32",
        }
    }
}

impl State {
    fn dtype(&self) -> DType {
        match self {
            State::Complex(_) => DType::Complex,
            State::Real(_) => DType::Real,
            State::Complex32(_) => DType::Complex32,
            State::Real32(_) => DType::Real32,
        }
    }
}

/// Amplitude arrays accepted by `Statevector.from_amplitudes`.
#[derive(FromPyObject)]
enum Amplitudes<'py> {
    Complex(PyReadonlyArray1<'py, C64>),
    Real(PyReadonlyArray1<'py, f64>),
    Complex32(PyReadonlyArray1<'py, Complex32>),
    Real32(PyReadonlyArray1<'py, f32>),
}

/// Internal storage behind the unified Python `Statevector`.
/// Pure-qubit (`d = 2`) states stay on the SIMD `DenseState<T>` fast path;
/// mixed-dimension registers (or MPO operations) use `QuditStatevector`.
#[derive(Clone)]
pub(crate) enum SvInner {
    Qubit(State),
    Qudit(QuditStatevector),
}

impl SvInner {
    fn dims(&self) -> Vec<usize> {
        match self {
            SvInner::Qubit(s) => vec![2; dispatch!(State, s, x => x.n_qubits())],
            SvInner::Qudit(q) => q.dims().to_vec(),
        }
    }

    fn is_real(&self) -> bool {
        match self {
            SvInner::Qubit(s) => matches!(s, State::Real(_) | State::Real32(_)),
            SvInner::Qudit(q) => q.is_real(),
        }
    }

    fn dtype_name(&self) -> &'static str {
        match self {
            SvInner::Qubit(s) => s.dtype().name(),
            SvInner::Qudit(q) => {
                if q.is_real() {
                    "float64"
                } else {
                    "complex128"
                }
            }
        }
    }

    /// Convert a pure-qubit `State` into an exact little-endian `QuditStatevector`.
    fn to_qudit(&self) -> QuditStatevector {
        match self {
            SvInner::Qudit(q) => q.clone(),
            SvInner::Qubit(State::Real(s)) => {
                let dims = vec![2; s.n_qubits()];
                QuditStatevector::from_real_amplitudes(&dims, s.amplitudes().to_vec())
                    .expect("valid qubit state")
            }
            SvInner::Qubit(State::Real32(s)) => {
                let dims = vec![2; s.n_qubits()];
                let amps: Vec<f64> = s.amplitudes().iter().map(|&x| f64::from(x)).collect();
                QuditStatevector::from_real_amplitudes(&dims, amps).expect("valid qubit state")
            }
            SvInner::Qubit(State::Complex(s)) => {
                let dims = vec![2; s.n_qubits()];
                QuditStatevector::from_amplitudes(&dims, s.amplitudes().to_vec())
                    .expect("valid qubit state")
            }
            SvInner::Qubit(State::Complex32(s)) => {
                let dims = vec![2; s.n_qubits()];
                let amps: Vec<C64> = s
                    .amplitudes()
                    .iter()
                    .map(|c| C64::new(f64::from(c.re), f64::from(c.im)))
                    .collect();
                QuditStatevector::from_amplitudes(&dims, amps).expect("valid qubit state")
            }
        }
    }

    fn promote_to_qudit(&mut self) -> &mut QuditStatevector {
        if matches!(self, SvInner::Qubit(_)) {
            let q = self.to_qudit();
            *self = SvInner::Qudit(q);
        }
        match self {
            SvInner::Qudit(q) => q,
            SvInner::Qubit(_) => unreachable!(),
        }
    }
}

/// A pure state on `n` qubits (`d = 2`, default) or mixed-dimension qudits
/// (`dims = [d_0, d_1, ...]`). Basis ordering is little-endian mixed-radix
/// (site 0 is least significant, matching Qiskit).
///
/// Pure-qubit states run on the SIMD-optimised `d = 2` kernels (`dtype="complex"`,
/// `"real"`, `"complex64"`, or `"float32"`). Mixed-dimension states (and
/// continuous-time MPO evolutions) run natively on the mixed-radix kernel with
/// automatic real `float64` fast-path.
#[pyclass(name = "Statevector", module = "ketrs")]
struct PyStatevector {
    state: SvInner,
    rng: StdRng,
}

impl PyStatevector {
    pub(crate) fn wrap(state: State, rng: StdRng) -> Self {
        PyStatevector {
            state: SvInner::Qubit(state),
            rng,
        }
    }

    pub(crate) fn wrap_qudit(state: QuditStatevector, rng: StdRng) -> Self {
        PyStatevector {
            state: SvInner::Qudit(state),
            rng,
        }
    }

    fn expectation_one(&self, py: Python<'_>, observable: Observable) -> PyResult<f64> {
        match &self.state {
            SvInner::Qudit(q) => {
                let mpo = observable.into_mpo(py, q.dims())?;
                py.detach(|| q.expectation(&mpo)).map_err(to_py_err)
            }
            SvInner::Qubit(state) => match observable {
                Observable::Sparse(op) => {
                    let op = &op.inner;
                    dispatch!(State, state, s => py.detach(|| s.expectation_sparse(op)))
                        .map_err(to_py_err)
                }
                Observable::Mpo(mpo) => {
                    let h = &mpo.inner;
                    py.detach(|| self.state.to_qudit().expectation(h))
                        .map_err(to_py_err)
                }
                Observable::Op(op) => {
                    if let Some(sum) = op.inner.as_pauli_sum() {
                        dispatch!(State, state, s => py.detach(|| s.expectation(sum)))
                            .map_err(to_py_err)
                    } else if let Some(sp) = op.inner.as_sparse() {
                        dispatch!(State, state, s => py.detach(|| s.expectation_sparse(sp)))
                            .map_err(to_py_err)
                    } else {
                        py.detach(|| {
                            let q = self.state.to_qudit();
                            let h = op.inner.mpo()?;
                            q.expectation(h)
                        })
                        .map_err(to_py_err)
                    }
                }
                other => {
                    let sum = other.into_sum()?;
                    dispatch!(State, state, s => py.detach(|| s.expectation(&sum)))
                        .map_err(to_py_err)
                }
            },
        }
    }
}

fn check_statevector_qubits(n: usize) -> PyResult<()> {
    if n >= usize::BITS as usize {
        return Err(PyValueError::new_err(format!(
            "n_qubits ({n}) is too large for a dense Statevector (statevector dimension overflow)"
        )));
    }
    Ok(())
}

#[pymethods]
impl PyStatevector {
    /// The all-zero state `|0…0⟩` on `n_qubits` qubits (default `d = 2`) or
    /// mixed-dimension sites `dims`.
    #[new]
    #[pyo3(signature = (n_qubits=None, seed=None, dtype="complex", *, dims=None))]
    fn new(
        py: Python<'_>,
        n_qubits: Option<CircuitSpec>,
        seed: Option<u64>,
        dtype: &str,
        dims: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        let dt = DType::parse(dtype)?;
        let inner = match (n_qubits, dims) {
            (Some(CircuitSpec::Count(n)), None) => {
                check_statevector_qubits(n)?;
                SvInner::Qubit(by_dtype!(State, dt, T => py.detach(|| DenseState::<T>::zero(n))))
            }
            (Some(CircuitSpec::Dims(d)), None) | (None, Some(d)) => {
                if d.iter().all(|&x| x == 2) {
                    let n = d.len();
                    check_statevector_qubits(n)?;
                    SvInner::Qubit(
                        by_dtype!(State, dt, T => py.detach(|| DenseState::<T>::zero(n))),
                    )
                } else {
                    if dt != DType::Complex {
                        return Err(PyValueError::new_err(format!(
                            "mixed-dimension Statevector currently supports dtype='complex128' only, got '{}'",
                            dt.name()
                        )));
                    }
                    let zeros = vec![0usize; d.len()];
                    SvInner::Qudit(
                        py.detach(|| QuditStatevector::product_state(&d, &zeros))
                            .map_err(to_py_err)?,
                    )
                }
            }
            (None, None) => {
                return Err(PyValueError::new_err(
                    "Statevector requires either n_qubits (int) or dims (sequence of ints)",
                ));
            }
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass either positional n_qubits/dims or keyword dims=, not both",
                ));
            }
        };
        Ok(PyStatevector {
            state: inner,
            rng: rng_from_seed(seed),
        })
    }

    /// Run `circuit` on `|0…0⟩` (dispatches automatically between the SIMD
    /// qubit engine and the native mixed-dimension engine), optionally
    /// following a noisy trajectory under `noise`.
    #[staticmethod]
    #[pyo3(signature = (circuit, seed=None, dtype="complex", noise=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        seed: Option<u64>,
        dtype: &str,
        noise: Option<PyRef<'_, density::PyNoiseModel>>,
    ) -> PyResult<Self> {
        let dt = DType::parse(dtype)?;
        let circ = &circuit.inner;
        let mut rng = rng_from_seed(seed);
        if circ.is_qubit_only() {
            check_statevector_qubits(circ.n_qubits())?;
            if let Some(noise) = noise {
                let nm = &noise.inner;
                let state = by_dtype!(State, dt, T => py
                    .detach(|| {
                        let mut st = DenseState::<T>::zero(circ.n_qubits());
                        st.run_noisy(circ, nm, &mut rng)?;
                        Ok::<_, ketrs::Error>(st)
                    })
                    .map_err(to_py_err)?);
                return Ok(Self::wrap(state, rng));
            }
            let state = by_dtype!(State, dt, T => py
                .detach(|| DenseState::<T>::try_from_circuit(circ))
                .map_err(to_py_err)?);
            Ok(Self::wrap(state, rng))
        } else {
            if noise.is_some() {
                return Err(PyValueError::new_err(
                    "NoiseModel is only supported on qubit (d=2) states and circuits",
                ));
            }
            if dt != DType::Complex {
                return Err(PyValueError::new_err(format!(
                    "mixed-dimension Statevector currently supports dtype='complex128' only, got '{}'",
                    dt.name()
                )));
            }
            let sv = py
                .detach(|| QuditStatevector::from_circuit(circ))
                .map_err(to_py_err)?;
            Ok(Self::wrap_qudit(sv, rng))
        }
    }

    /// Computational-basis product state `|indices[0], …, indices[n-1]⟩` for
    /// arbitrary per-site dimensions `dims`.
    #[staticmethod]
    #[pyo3(signature = (dims, indices, seed=None))]
    fn product_state(
        py: Python<'_>,
        dims: Vec<usize>,
        indices: Vec<usize>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        if !dims.is_empty() && dims.iter().all(|&d| d == 2) {
            check_statevector_qubits(dims.len())?;
            if indices.len() != dims.len() {
                return Err(PyValueError::new_err(format!(
                    "expected {} basis indices, got {}",
                    dims.len(),
                    indices.len()
                )));
            }
            let mut circ = Circuit::new(dims.len());
            for (q, &idx) in indices.iter().enumerate() {
                if idx >= 2 {
                    return Err(PyValueError::new_err(format!(
                        "site {q} index {idx} out of range for dimension 2"
                    )));
                }
                if idx == 1 {
                    circ.x(q);
                }
            }
            let state = State::Complex(py.detach(|| Statevector::from_circuit(&circ)));
            return Ok(Self::wrap(state, rng_from_seed(seed)));
        }
        let sv = py
            .detach(|| QuditStatevector::product_state(&dims, &indices))
            .map_err(to_py_err)?;
        Ok(Self::wrap_qudit(sv, rng_from_seed(seed)))
    }

    /// Wrap a 1-D amplitude array. For pure-qubit states (`dims=None` or all
    /// `d = 2`), length must be a power of two and dtype sets the state's dtype.
    /// For mixed dimensions, pass `dims=[d_0, d_1, ...]`.
    #[staticmethod]
    #[pyo3(signature = (amplitudes, seed=None, dims=None))]
    fn from_amplitudes<'py>(
        py: Python<'py>,
        amplitudes: &Bound<'py, PyAny>,
        seed: Option<u64>,
        dims: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        macro_rules! build_state {
            ($arr:expr, $state_ty:ty, $variant:ident, $expected:expr) => {{
                let len = $arr.len();
                if let Some((exp, ref d)) = $expected {
                    if len != exp {
                        return Err(PyValueError::new_err(format!(
                            "expected {exp} amplitudes for dims {d:?}, got {len}"
                        )));
                    }
                }
                let vec = match $arr.as_slice() {
                    Ok(s) if !is_writeable(&$arr) => py.detach(|| s.to_vec()),
                    Ok(s) => s.to_vec(),
                    Err(_) => $arr.as_array().to_vec(),
                };
                State::$variant(
                    py.detach(|| <$state_ty>::from_amplitudes(vec))
                        .map_err(to_py_err)?,
                )
            }};
        }
        let expected = if let Some(dims) = dims {
            if dims.is_empty() || !dims.iter().all(|&d| d == 2) {
                let sv = numpy_ext::extract_qudit_sv_from_amplitudes(py, &dims, amplitudes)?;
                return Ok(Self::wrap_qudit(sv, rng_from_seed(seed)));
            }
            let exp = 1usize
                .checked_shl(dims.len() as u32)
                .ok_or_else(|| PyValueError::new_err("statevector dimension overflow"))?;
            Some((exp, dims))
        } else {
            None
        };
        let amps: Amplitudes<'py> = match amplitudes.extract() {
            Ok(a) => a,
            Err(_) => {
                let np = py.import("numpy")?;
                let c128 = np.getattr("complex128")?;
                let converted = np.call_method1("asarray", (amplitudes, c128))?;
                Amplitudes::Complex(converted.extract()?)
            }
        };
        let state = match amps {
            Amplitudes::Complex(a) => build_state!(a, Statevector, Complex, expected),
            Amplitudes::Real(a) => build_state!(a, RealStatevector, Real, expected),
            Amplitudes::Complex32(a) => build_state!(a, Statevector32, Complex32, expected),
            Amplitudes::Real32(a) => build_state!(a, RealStatevector32, Real32, expected),
        };
        Ok(Self::wrap(state, rng_from_seed(seed)))
    }

    /// Exact ground state `(energy, Statevector)` of an observable (`PauliSum`,
    /// `SparseOperator`, `Operator`, `MPO`, Pauli label, or term list) via
    /// matrix-free Lanczos.
    #[staticmethod]
    #[pyo3(signature = (operator, tol=1e-12, max_iterations=500, seed=0))]
    fn ground_state(
        py: Python<'_>,
        operator: Observable,
        tol: f64,
        max_iterations: usize,
        seed: u64,
    ) -> PyResult<(f64, Self)> {
        let opts = EigenOptions {
            tolerance: tol,
            max_iterations,
            seed,
        };
        match operator {
            Observable::Mpo(mpo) => {
                let (energy, sv) = py
                    .detach(|| {
                        QuditStatevector::ground_state(&mpo.inner, tol, max_iterations, seed)
                    })
                    .map_err(to_py_err)?;
                Ok((energy, Self::wrap_qudit(sv, rng_from_seed(Some(seed)))))
            }
            Observable::Op(op) => {
                if op.inner.is_qubit()
                    && let Some(sp) = op.inner.as_sparse()
                {
                    let found = py
                        .detach(|| Statevector::lowest_eigenstates_sparse(sp, 1, &opts))
                        .map_err(to_py_err)?;
                    let e = found
                        .into_iter()
                        .next()
                        .ok_or_else(|| PyValueError::new_err("no eigenstate found"))?;
                    Ok((
                        e.energy,
                        Self::wrap(State::Complex(e.state), rng_from_seed(Some(seed))),
                    ))
                } else if op.inner.is_qubit()
                    && let Some(sum) = op.inner.as_pauli_sum()
                {
                    let n = op.inner.n_sites();
                    let found = py
                        .detach(|| Statevector::lowest_eigenstates(sum, n, 1, &opts))
                        .map_err(to_py_err)?;
                    let e = found
                        .into_iter()
                        .next()
                        .ok_or_else(|| PyValueError::new_err("no eigenstate found"))?;
                    Ok((
                        e.energy,
                        Self::wrap(State::Complex(e.state), rng_from_seed(Some(seed))),
                    ))
                } else {
                    let (energy, sv) = py
                        .detach(|| {
                            let mpo = op.inner.mpo()?;
                            QuditStatevector::ground_state(mpo, tol, max_iterations, seed)
                        })
                        .map_err(to_py_err)?;
                    Ok((energy, Self::wrap_qudit(sv, rng_from_seed(Some(seed)))))
                }
            }
            Observable::Sparse(sp) => {
                let found = py
                    .detach(|| Statevector::lowest_eigenstates_sparse(&sp.inner, 1, &opts))
                    .map_err(to_py_err)?;
                let e = found
                    .into_iter()
                    .next()
                    .ok_or_else(|| PyValueError::new_err("no eigenstate found"))?;
                Ok((
                    e.energy,
                    Self::wrap(State::Complex(e.state), rng_from_seed(Some(seed))),
                ))
            }
            other => {
                let sum = other.into_sum()?;
                let n = sum.min_qubits();
                if n == 0 {
                    return Err(PyValueError::new_err(
                        "cannot infer n_qubits from an empty or identity-only Hamiltonian; \
                         use lowest_eigenstates(H, n_qubits=...) instead",
                    ));
                }
                let found = py
                    .detach(|| Statevector::lowest_eigenstates(&sum, n, 1, &opts))
                    .map_err(to_py_err)?;
                let e = found
                    .into_iter()
                    .next()
                    .ok_or_else(|| PyValueError::new_err("no eigenstate found"))?;
                Ok((
                    e.energy,
                    Self::wrap(State::Complex(e.state), rng_from_seed(Some(seed))),
                ))
            }
        }
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        match &self.state {
            SvInner::Qubit(s) => dispatch!(State, s, x => x.n_qubits()),
            SvInner::Qudit(q) => q.n_sites(),
        }
    }

    #[getter]
    fn n_sites(&self) -> usize {
        self.n_qubits()
    }

    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.state.dims()
    }

    #[getter]
    fn is_real(&self) -> bool {
        self.state.is_real()
    }

    /// `"complex128"`, `"float64"`, `"complex64"` or `"float32"`.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.state.dtype_name()
    }

    #[pyo3(signature = (seed=None))]
    fn copy(&self, py: Python<'_>, seed: Option<u64>) -> Self {
        PyStatevector {
            state: py.detach(|| self.state.clone()),
            rng: copy_rng(&self.rng, seed),
        }
    }

    fn __copy__(&self, py: Python<'_>) -> Self {
        self.copy(py, None)
    }

    fn __deepcopy__(&self, py: Python<'_>, memo: &Bound<'_, PyAny>) -> Self {
        let _ = memo;
        self.copy(py, None)
    }

    fn __repr__(&self) -> String {
        match &self.state {
            SvInner::Qubit(_) => format!(
                "Statevector(n_qubits={}, dtype={})",
                self.n_qubits(),
                self.dtype()
            ),
            SvInner::Qudit(q) => {
                format!("Statevector(dims={:?}, dtype={})", q.dims(), self.dtype())
            }
        }
    }

    /// Apply `circuit`, which must have matching site dimensions. Dynamic
    /// circuits with measurements, resets, or classical control follow one
    /// random trajectory and return the classical outcomes; unitary circuits
    /// return None.
    #[pyo3(signature = (circuit, noise=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        noise: Option<PyRef<'_, density::PyNoiseModel>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let circ = &circuit.inner;
        let needs_qudit = matches!(self.state, SvInner::Qudit(_)) || !circ.is_qubit_only();
        if needs_qudit {
            if noise.is_some() {
                return Err(PyValueError::new_err(
                    "NoiseModel trajectories require qubit (d=2) circuits; use apply_channel() \
                     for mixed-dimension single-site channels",
                ));
            }
            let q = self.state.promote_to_qudit();
            if circ.is_unitary() {
                py.detach(|| q.run(circ)).map_err(to_py_err)?;
                return Ok(None);
            }
            let rng = &mut self.rng;
            let vals = py
                .detach(|| q.run_trajectory(circ, rng))
                .map_err(to_py_err)?;
            return Ok(Some(vals.into_iter().map(|v| v as usize).collect()));
        }
        let SvInner::Qubit(ref mut state) = self.state else {
            unreachable!()
        };
        if let Some(noise) = noise {
            let (noise, rng) = (&noise.inner, &mut self.rng);
            let bits = dispatch!(State, state, s => py.detach(|| s.run_noisy(circ, noise, rng)))
                .map_err(to_py_err)?;
            return Ok((!circ.is_unitary()).then(|| bits.into_iter().map(usize::from).collect()));
        }
        if circ.is_unitary() {
            dispatch!(State, state, s => py.detach(|| s.run(circ))).map_err(to_py_err)?;
            return Ok(None);
        }
        let rng = &mut self.rng;
        let bits = dispatch!(State, state, s => py.detach(|| s.run_trajectory(circ, rng)))
            .map_err(to_py_err)?;
        Ok(Some(bits.into_iter().map(usize::from).collect()))
    }

    /// Run `circuit` from this state `shots` times and count the final
    /// classical outcomes. Returns `dict[str, int]` (bitstrings) for qubit
    /// states and `dict[tuple[int, ...], int]` for mixed-dimension states.
    #[pyo3(signature = (circuit, shots, noise=None, seed=None))]
    fn sample_circuit<'py>(
        &mut self,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        shots: usize,
        noise: Option<PyRef<'_, density::PyNoiseModel>>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let circ = &circuit.inner;
        if matches!(self.state, SvInner::Qudit(_)) || !circ.is_qubit_only() {
            if noise.is_some() {
                return Err(PyValueError::new_err(
                    "NoiseModel is only supported on qubit (d=2) states and circuits",
                ));
            }
            let q = self.state.to_qudit();
            let sd: u64 = seed.unwrap_or_else(|| self.rng.random());
            let rows = py.detach(|| q.sample_circuit(circ, shots, sd)).py_err()?;
            return qudit::tuple_counts(py, rows);
        }
        let Self { state, rng } = self;
        let SvInner::Qubit(state) = state else {
            unreachable!()
        };
        let noise_ref = noise.as_ref().map(|n| &n.inner);
        sample_counts_dict(py, rng, seed, |r| match noise_ref {
            Some(nm) => dispatch!(State, state, s => s.sample_noisy(circ, nm, shots, r)),
            None => dispatch!(State, state, s => s.sample_circuit(circ, shots, r)),
        })
    }

    /// A copy of the amplitudes, as an array of the state's dtype.
    fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match &self.state {
            SvInner::Qubit(s) => {
                dispatch!(State, s, x => PyArray1::from_slice(py, x.amplitudes()).into_any())
            }
            SvInner::Qudit(q) => {
                if q.is_real() {
                    PyArray1::from_vec(py, q.real_amplitudes()).into_any()
                } else {
                    PyArray1::from_vec(py, q.amplitudes()).into_any()
                }
            }
        }
    }

    /// Measurement probability of each basis state.
    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let probs = match &self.state {
            SvInner::Qubit(s) => dispatch!(State, s, x => py.detach(|| x.probabilities())),
            SvInner::Qudit(q) => py.detach(|| q.probabilities()),
        };
        PyArray1::from_vec(py, probs)
    }

    /// Exact single-site diagonal probabilities `p_i(s)` at every site.
    fn local_probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows: Vec<Vec<f64>> = match &self.state {
            SvInner::Qudit(q) => py.detach(|| q.local_probabilities()),
            SvInner::Qubit(s) => py
                .detach(|| {
                    let n = dispatch!(State, s, x => x.n_qubits());
                    let mut out = Vec::with_capacity(n);
                    for q in 0..n {
                        let p1 = dispatch!(State, s, x => x.probability_one(q))?;
                        out.push(vec![(1.0 - p1).max(0.0), p1]);
                    }
                    Ok::<_, ketrs::Error>(out)
                })
                .map_err(to_py_err)?,
        };
        let list = PyList::empty(py);
        for p in rows {
            list.append(PyArray1::from_vec(py, p))?;
        }
        Ok(list)
    }

    fn norm_sqr(&self, py: Python<'_>) -> f64 {
        match &self.state {
            SvInner::Qubit(s) => py.detach(|| {
                dispatch!(State, s, x => x
                    .amplitudes()
                    .iter()
                    .map(|a| a.to_complex().norm_sqr())
                    .sum::<f64>())
            }),
            SvInner::Qudit(q) => py.detach(|| q.norm_sqr()),
        }
    }

    fn norm(&self, py: Python<'_>) -> f64 {
        self.norm_sqr(py).max(0.0).sqrt()
    }

    /// `⟨self|other⟩`.
    fn inner(&self, py: Python<'_>, other: PyRef<'_, PyStatevector>) -> PyResult<C64> {
        let (a, b) = (&self.state, &other.state);
        match (a, b) {
            (SvInner::Qubit(a), SvInner::Qubit(b)) => same_dtype!(State, a, b, (x, y) => {
                py.detach(|| x.inner(y)).map(Scalar::to_complex).map_err(to_py_err)
            }),
            (SvInner::Qudit(a), SvInner::Qudit(b)) => py.detach(|| a.inner(b)).map_err(to_py_err),
            (a, b) => py
                .detach(|| a.to_qudit().inner(&b.to_qudit()))
                .map_err(to_py_err),
        }
    }

    /// `⟨ψ|H|ψ⟩` for a single observable (returns `float`) or a sequence of
    /// observables (returns 1-D `ndarray` of shape `(m,)`).
    ///
    /// Each observable may be a `PauliSum`, `SparseOperator`, `Operator`,
    /// `MPO`, a Pauli label such as `"ZZ"`, or a list of `(label, coeff)` pairs.
    fn expectation(&self, py: Python<'_>, observable: ObservableInput) -> PyResult<Py<PyAny>> {
        match observable {
            ObservableInput::Single(obs) => Ok(self
                .expectation_one(py, obs)?
                .into_pyobject(py)?
                .into_any()
                .unbind()),
            ObservableInput::Many(obs_list) => {
                if let SvInner::Qubit(ref state) = self.state {
                    let all_pauli = obs_list.iter().all(|o| {
                        !matches!(o, Observable::Sparse(_) | Observable::Mpo(_))
                            && !matches!(o, Observable::Op(op) if op.inner.as_pauli_sum().is_none())
                    });
                    if all_pauli {
                        let sums: Vec<PauliSum> = obs_list
                            .into_iter()
                            .map(Observable::into_sum)
                            .collect::<PyResult<_>>()?;
                        let vals =
                            dispatch!(State, state, s => py.detach(|| s.expectations(&sums)))
                                .map_err(to_py_err)?;
                        return Ok(PyArray1::from_vec(py, vals).into_any().unbind());
                    }
                }
                let mut vals = Vec::with_capacity(obs_list.len());
                for obs in obs_list {
                    vals.push(self.expectation_one(py, obs)?);
                }
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// Complex expectation value `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩` for a single observable
    /// (`complex`) or sequence of observables (`ndarray[(m,), complex128]`).
    fn expectation_complex(
        &self,
        py: Python<'_>,
        observable: ObservableInput,
    ) -> PyResult<Py<PyAny>> {
        let dims = self.state.dims();
        match observable {
            ObservableInput::Single(obs) => {
                let mpo = obs.into_mpo(py, &dims)?;
                let val = py
                    .detach(|| self.state.to_qudit().expectation_complex(&mpo))
                    .map_err(to_py_err)?;
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(obs_list) => {
                let mpos: Vec<QuditMpo> = obs_list
                    .into_iter()
                    .map(|o| o.into_mpo(py, &dims))
                    .collect::<PyResult<_>>()?;
                let vals = py
                    .detach(|| {
                        let q = self.state.to_qudit();
                        mpos.iter()
                            .map(|mpo| q.expectation_complex(mpo))
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// Apply any linear operator (`PauliSum`, `SparseOperator`, `Operator`, or
    /// `MPO`) to this state, returning `O|ψ⟩`.
    fn apply_operator(&self, py: Python<'_>, operator: Observable) -> PyResult<Self> {
        match &self.state {
            SvInner::Qudit(q) => {
                let mpo = operator.into_mpo(py, q.dims())?;
                let out = py.detach(|| q.apply_mpo(&mpo)).map_err(to_py_err)?;
                Ok(Self::wrap_qudit(out, self.rng.clone()))
            }
            SvInner::Qubit(state) => match operator {
                Observable::Sparse(op) => {
                    let op = &op.inner;
                    let next = convert!(State => State, state, s => {
                        py.detach(|| s.apply_sparse(op)).map_err(to_py_err)?
                    });
                    Ok(Self::wrap(next, self.rng.clone()))
                }
                Observable::Mpo(mpo) => {
                    let out = py
                        .detach(|| self.state.to_qudit().apply_mpo(&mpo.inner))
                        .map_err(to_py_err)?;
                    Ok(Self::wrap_qudit(out, self.rng.clone()))
                }
                Observable::Op(op) => {
                    if let Some(sum) = op.inner.as_pauli_sum() {
                        let next = convert!(State => State, state, s => {
                            py.detach(|| s.apply_pauli_sum(sum)).map_err(to_py_err)?
                        });
                        Ok(Self::wrap(next, self.rng.clone()))
                    } else if let Some(sp) = op.inner.as_sparse() {
                        let next = convert!(State => State, state, s => {
                            py.detach(|| s.apply_sparse(sp)).map_err(to_py_err)?
                        });
                        Ok(Self::wrap(next, self.rng.clone()))
                    } else {
                        let out = py
                            .detach(|| {
                                let q = self.state.to_qudit();
                                let h = op.inner.mpo()?;
                                q.apply_mpo(h)
                            })
                            .map_err(to_py_err)?;
                        Ok(Self::wrap_qudit(out, self.rng.clone()))
                    }
                }
                other => {
                    let sum = other.into_sum()?;
                    let next = convert!(State => State, state, s => {
                        py.detach(|| s.apply_pauli_sum(&sum)).map_err(to_py_err)?
                    });
                    Ok(Self::wrap(next, self.rng.clone()))
                }
            },
        }
    }

    /// Evolve by `exp(-iHt)` exactly (to machine precision) via Krylov.
    /// Accepts `PauliSum`, `SparseOperator`, `Operator`, or `MPO`.
    fn evolve(&mut self, py: Python<'_>, hamiltonian: Observable, time: f64) -> PyResult<()> {
        match &mut self.state {
            SvInner::Qudit(q) => {
                let mpo = hamiltonian.into_mpo(py, q.dims())?;
                py.detach(|| q.evolve(&mpo, time)).py_err()
            }
            SvInner::Qubit(state) => match hamiltonian {
                Observable::Sparse(op) => {
                    let op = &op.inner;
                    dispatch_complex!(State, state, s => {
                        py.detach(|| s.evolve_sparse(op, time)).py_err()
                    })
                }
                Observable::Mpo(mpo) => {
                    let q = self.state.promote_to_qudit();
                    py.detach(|| q.evolve(&mpo.inner, time)).py_err()
                }
                Observable::Op(op) => {
                    if let Some(sum) = op.inner.as_pauli_sum() {
                        dispatch_complex!(State, state, s => {
                            py.detach(|| s.evolve(sum, time)).py_err()
                        })
                    } else if let Some(sp) = op.inner.as_sparse() {
                        dispatch_complex!(State, state, s => {
                            py.detach(|| s.evolve_sparse(sp, time)).py_err()
                        })
                    } else {
                        let mpo = py.detach(|| op.inner.mpo().cloned()).py_err()?;
                        let q = self.state.promote_to_qudit();
                        py.detach(|| q.evolve(&mpo, time)).py_err()
                    }
                }
                other => {
                    let sum = other.into_sum()?;
                    dispatch_complex!(State, state, s => {
                        py.detach(|| s.evolve(&sum, time)).py_err()
                    })
                }
            },
        }
    }

    /// `⟨ψ(θ)|H|ψ(θ)⟩` and its exact adjoint gradient.
    ///
    /// Automatically dispatches to the multi-observable and/or parallel batched
    /// adjoint paths when given a sequence of observables or a 2-D `(b, p)`
    /// parameter batch:
    /// - 1-D `(p,)` + single observable → `(float, ndarray[(p,)])`
    /// - 1-D `(p,)` + `m` observables → `(ndarray[(m,)], ndarray[(m, p)])`
    /// - 2-D `(b, p)` + single observable → `(ndarray[(b,)], ndarray[(b, p)])`
    /// - 2-D `(b, p)` + `m` observables → `(ndarray[(b, m)], ndarray[(b, m, p)])`
    fn expectation_gradient(
        &self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        parameters: &Bound<'_, PyAny>,
        observable: ObservableInput,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let circ = &circuit.inner;
        let n_params = circ.n_parameters();
        let params = extract_params_input(parameters, n_params)?;
        let is_qudit_obs = |o: &Observable| {
            matches!(o, Observable::Mpo(_))
                || matches!(o, Observable::Op(op) if op.inner.as_pauli_sum().is_none())
        };
        match (params, observable) {
            (ParamsInput::Single(p), ObservableInput::Single(obs)) => {
                let use_qudit = matches!(self.state, SvInner::Qudit(_))
                    || !circ.is_qubit_only()
                    || is_qudit_obs(&obs);
                let (value, gradient) = if use_qudit {
                    let dims = self.state.dims();
                    let mpo = obs.into_mpo(py, &dims)?;
                    py.detach(|| self.state.to_qudit().expectation_gradient(circ, &p, &mpo))
                        .map_err(to_py_err)?
                } else {
                    let SvInner::Qubit(ref state) = self.state else {
                        unreachable!()
                    };
                    let sum = obs.into_sum()?;
                    dispatch!(State, state, s => py.detach(|| s.expectation_gradient(circ, &p, &sum)))
                        .map_err(to_py_err)?
                };
                Ok((
                    value.into_pyobject(py)?.into_any().unbind(),
                    PyArray1::from_vec(py, gradient).into_any().unbind(),
                ))
            }
            (ParamsInput::Single(p), ObservableInput::Many(obs_list)) => {
                let use_qudit = matches!(self.state, SvInner::Qudit(_))
                    || !circ.is_qubit_only()
                    || obs_list.iter().any(is_qudit_obs);
                let (values, grads) = if use_qudit {
                    let dims = self.state.dims();
                    let mpos: Vec<QuditMpo> = obs_list
                        .into_iter()
                        .map(|o| o.into_mpo(py, &dims))
                        .collect::<PyResult<_>>()?;
                    let mpo_refs: Vec<&QuditMpo> = mpos.iter().collect();
                    py.detach(|| {
                        self.state
                            .to_qudit()
                            .expectations_gradient(circ, &p, &mpo_refs)
                    })
                    .map_err(to_py_err)?
                } else {
                    let SvInner::Qubit(ref state) = self.state else {
                        unreachable!()
                    };
                    let sums: Vec<PauliSum> = obs_list
                        .into_iter()
                        .map(Observable::into_sum)
                        .collect::<PyResult<_>>()?;
                    let sum_refs: Vec<&PauliSum> = sums.iter().collect();
                    dispatch!(State, state, s => py.detach(|| s.expectations_gradient(circ, &p, &sum_refs)))
                        .map_err(to_py_err)?
                };
                Ok((
                    PyArray1::from_vec(py, values).into_any().unbind(),
                    matrix_to_array2(py, grads, n_params)?.into_any().unbind(),
                ))
            }
            (ParamsInput::Batch(batch), ObservableInput::Single(obs)) => {
                let batch_refs: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
                let use_qudit = matches!(self.state, SvInner::Qudit(_))
                    || !circ.is_qubit_only()
                    || is_qudit_obs(&obs);
                let (values, grads) = if use_qudit {
                    let dims = self.state.dims();
                    let mpo = obs.into_mpo(py, &dims)?;
                    py.detach(|| {
                        self.state
                            .to_qudit()
                            .expectation_gradient_batch(circ, &batch_refs, &mpo)
                    })
                    .map_err(to_py_err)?
                } else {
                    let SvInner::Qubit(ref state) = self.state else {
                        unreachable!()
                    };
                    let sum = obs.into_sum()?;
                    dispatch!(State, state, s => {
                        py.detach(|| s.expectation_gradient_batch(circ, &batch_refs, &sum))
                    })
                    .map_err(to_py_err)?
                };
                Ok((
                    PyArray1::from_vec(py, values).into_any().unbind(),
                    matrix_to_array2(py, grads, n_params)?.into_any().unbind(),
                ))
            }
            (ParamsInput::Batch(batch), ObservableInput::Many(obs_list)) => {
                let n_obs = obs_list.len();
                let batch_refs: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
                let use_qudit = matches!(self.state, SvInner::Qudit(_))
                    || !circ.is_qubit_only()
                    || obs_list.iter().any(is_qudit_obs);
                let (values, grads) = if use_qudit {
                    let dims = self.state.dims();
                    let mpos: Vec<QuditMpo> = obs_list
                        .into_iter()
                        .map(|o| o.into_mpo(py, &dims))
                        .collect::<PyResult<_>>()?;
                    let mpo_refs: Vec<&QuditMpo> = mpos.iter().collect();
                    py.detach(|| {
                        self.state.to_qudit().expectations_gradient_batch(
                            circ,
                            &batch_refs,
                            &mpo_refs,
                        )
                    })
                    .map_err(to_py_err)?
                } else {
                    let SvInner::Qubit(ref state) = self.state else {
                        unreachable!()
                    };
                    let sums: Vec<PauliSum> = obs_list
                        .into_iter()
                        .map(Observable::into_sum)
                        .collect::<PyResult<_>>()?;
                    let sum_refs: Vec<&PauliSum> = sums.iter().collect();
                    dispatch!(State, state, s => {
                        py.detach(|| s.expectations_gradient_batch(circ, &batch_refs, &sum_refs))
                    })
                    .map_err(to_py_err)?
                };
                Ok((
                    matrix_to_array2(py, values, n_obs)?.into_any().unbind(),
                    grads_to_array3(py, grads, n_obs, n_params)?
                        .into_any()
                        .unbind(),
                ))
            }
        }
    }

    /// Gradient of a real loss L of the output of `circuit`:
    /// `dL/dθ = 2 Re⟨λ|∂ψ/∂θ⟩`.
    #[staticmethod]
    fn adjoint_gradient<'py>(
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        parameters: Vec<f64>,
        final_state: PyRef<'_, PyStatevector>,
        cotangent: PyRef<'_, PyStatevector>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let circ = &circuit.inner;
        let (SvInner::Qubit(f_state), SvInner::Qubit(c_state)) =
            (&final_state.state, &cotangent.state)
        else {
            return Err(PyValueError::new_err(
                "adjoint_gradient requires qubit Statevector states; use expectation_gradient \
                 for mixed-dimension circuits",
            ));
        };
        let gradient = same_dtype!(State, f_state, c_state, (f, c) => {
            py.detach(|| DenseState::adjoint_gradient(circ, &parameters, f, c))
        })
        .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, gradient))
    }

    /// Probability that measuring `qubit` gives 1.
    fn probability_one(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
        match &self.state {
            SvInner::Qubit(s) => {
                dispatch!(State, s, x => py.detach(|| x.probability_one(qubit))).map_err(to_py_err)
            }
            SvInner::Qudit(q) => {
                let probs = py.detach(|| q.local_probabilities());
                let p_site = probs
                    .get(qubit)
                    .ok_or_else(|| PyValueError::new_err(format!("site {qubit} out of range")))?;
                Ok(*p_site.get(1).unwrap_or(&0.0))
            }
        }
    }

    /// Draw `shots` samples without changing the state. Returns a 1-D integer
    /// array of basis indices for qubit states, or a 2-D `(shots, n_sites)`
    /// `int64` configuration array for mixed-dimension states.
    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Self { state, rng } = self;
        match state {
            SvInner::Qubit(s) => {
                let mut local_rng = None;
                let r = pick_rng(rng, seed, &mut local_rng);
                let samples = dispatch!(State, s, x => py.detach(|| x.sample(shots, r)));
                Ok(PyArray1::from_vec(py, samples).into_any())
            }
            SvInner::Qudit(q) => {
                let sd = seed.unwrap_or_else(|| rng.random());
                let n_sites = q.n_sites();
                let cfg = py.detach(|| q.sample(shots, sd)).py_err()?;
                Ok(qudit::qudit_samples_to_array(py, cfg, n_sites)?.into_any())
            }
        }
    }

    /// Counts keyed by bitstring (for qubit states, most significant qubit first)
    /// or by outcome tuple `(p_0, ..., p_{n-1})` (for mixed-dimension states).
    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let Self { state, rng } = self;
        match state {
            SvInner::Qubit(s) => sample_counts_dict(py, rng, seed, |r| {
                Ok(dispatch!(State, s, x => x.sample_counts(shots, r)))
            }),
            SvInner::Qudit(q) => {
                let sd: u64 = seed.unwrap_or_else(|| rng.random());
                let cfgs = py.detach(|| q.sample(shots, sd)).py_err()?;
                qudit::tuple_counts(py, cfgs)
            }
        }
    }

    /// Measure `site`, collapsing the state. Returns `0..d_site - 1`.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<usize> {
        let Self { state, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        match state {
            SvInner::Qubit(s) => {
                let one = dispatch!(State, s, x => py.detach(|| x.measure(qubit, r)))
                    .map_err(to_py_err)?;
                Ok(usize::from(one))
            }
            SvInner::Qudit(q) => py.detach(|| q.measure_site(qubit, r)).map_err(to_py_err),
        }
    }

    /// Measure every site, collapsing to a basis state. Returns its flat index.
    #[pyo3(signature = (seed=None))]
    fn measure_all(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<usize> {
        let Self { state, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        match state {
            SvInner::Qubit(s) => Ok(dispatch!(State, s, x => py.detach(|| x.measure_all(r)))),
            SvInner::Qudit(q) => py
                .detach(|| {
                    let dims = q.dims().to_vec();
                    let mut idx = 0usize;
                    let mut stride = 1usize;
                    for (site, &d) in dims.iter().enumerate() {
                        let outcome = q.measure_site(site, r)?;
                        idx += outcome * stride;
                        stride *= d;
                    }
                    Ok(idx)
                })
                .map_err(to_py_err),
        }
    }

    /// Measure `site` and reset it to `|0⟩`.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let Self { state, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        match state {
            SvInner::Qubit(s) => {
                dispatch!(State, s, x => py.detach(|| x.reset(qubit, r))).map_err(to_py_err)
            }
            SvInner::Qudit(q) => py
                .detach(|| q.reset_site(qubit, r))
                .map(|_| ())
                .map_err(to_py_err),
        }
    }

    /// Apply one stochastic quantum jump from a `Channel` (for qubit states)
    /// or a sequence of single-site `d × d` Kraus matrices on `qubits` (an
    /// `int` site or sequence of qubit indices), returning the sampled Kraus
    /// index `m`.
    fn apply_channel(
        &mut self,
        py: Python<'_>,
        channel: &Bound<'_, PyAny>,
        qubits: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let sites: Vec<usize> = if let Ok(q) = qubits.extract::<usize>() {
            vec![q]
        } else {
            qubits.extract::<Vec<usize>>()?
        };
        if let Ok(ch) = channel.extract::<PyRef<'_, density::PyChannel>>() {
            let ch_ref = &ch.inner;
            if let SvInner::Qubit(ref mut state) = self.state {
                let rng = &mut self.rng;
                return dispatch!(State, state, s => py.detach(|| s.apply_channel(ch_ref, &sites, rng)))
                    .map_err(to_py_err);
            }
            return Err(PyValueError::new_err(
                "Channel is only supported on qubit (d=2) Statevectors; pass a sequence of \
                 d × d Kraus matrices for mixed-dimension sites",
            ));
        }
        if sites.len() != 1 {
            return Err(PyValueError::new_err(
                "a sequence of raw Kraus matrices acts on a single site; pass a Channel for \
                 multi-qubit channels",
            ));
        }
        let site = sites[0];
        let kraus = channel.cast::<PySequence>()?;
        let q = self.state.promote_to_qudit();
        let d = *q
            .dims()
            .get(site)
            .ok_or_else(|| PyValueError::new_err(format!("site {site} out of range")))?;
        let mats = qudit::extract_kraus_list(kraus, d)?;
        let rng = &mut self.rng;
        py.detach(|| q.apply_kraus(site, &mats, rng))
            .map_err(to_py_err)
    }
}

/// An eigenpair from `lowest_eigenstates`.
#[pyclass(name = "Eigenstate", module = "ketrs", get_all)]
struct PyEigenstate {
    /// The eigenvalue, as the Rayleigh quotient ⟨x|H|x⟩.
    energy: f64,
    /// The normalised eigenvector: a `Statevector`, or a
    /// `SectorStatevector` when solved within a sector.
    state: Py<PyAny>,
    /// ‖Hx − Ex‖, measured directly.
    residual: f64,
}

#[pymethods]
impl PyEigenstate {
    fn __repr__(&self) -> String {
        format!(
            "Eigenstate(energy={}, residual={:.1e})",
            self.energy, self.residual
        )
    }
}

/// Optionally lower a mixed-dimension circuit to pure qubits when `encoding` is
/// supplied (`"binary"` or `"gray"`). When `encoding` is `None`, borrows `circ`
/// as-is so qubit-only engines keep their explicit safety error.
pub(crate) fn maybe_lower_circuit<'a>(
    circ: &'a Circuit,
    encoding: Option<&str>,
) -> PyResult<std::borrow::Cow<'a, Circuit>> {
    match encoding {
        None => Ok(std::borrow::Cow::Borrowed(circ)),
        Some(enc) => {
            if circ.is_qubit_only() {
                // Validate the encoding string even on pure-qubit circuits so
                // typos don't silently pass.
                let _ = qudit::parse_encoding(enc)?;
                Ok(std::borrow::Cow::Borrowed(circ))
            } else {
                let encoding = qudit::parse_encoding(enc)?;
                let lowered = circ.to_qubit_circuit_with(encoding).map_err(to_py_err)?;
                Ok(std::borrow::Cow::Owned(lowered))
            }
        }
    }
}

/// The `k` lowest eigenstates of `hamiltonian`, in increasing energy, by
/// matrix-free Lanczos iteration with deflation. Degenerate eigenvalues appear
/// once per independent eigenvector.
///
/// Accepts `PauliSum`, `SparseOperator`, `Operator`, `MPO`, a Pauli string, or
/// a list of `(label, coefficient)` pairs. `n_qubits` is inferred automatically
/// from `hamiltonian` (or `sector`) when omitted.
///
/// With `sector`, solve within that `SectorBasis`, which `hamiltonian` must
/// conserve: far less memory and time when a symmetry applies.
#[pyfunction]
#[pyo3(signature = (hamiltonian, n_qubits=None, k=1, dtype="complex", tolerance=1e-9, max_iterations=1000, seed=0, sector=None))]
#[allow(clippy::too_many_arguments)]
fn lowest_eigenstates(
    py: Python<'_>,
    hamiltonian: Observable,
    n_qubits: Option<usize>,
    k: usize,
    dtype: &str,
    tolerance: f64,
    max_iterations: usize,
    seed: u64,
    sector: Option<PyRef<'_, PySectorBasis>>,
) -> PyResult<Vec<PyEigenstate>> {
    let options = EigenOptions {
        tolerance,
        max_iterations,
        seed,
    };

    // Mixed-dimension (or explicit MPO) path when no qubit symmetry sector is given.
    let qudit_mpo = match &hamiltonian {
        Observable::Mpo(mpo) if sector.is_none() => Some(mpo.inner.clone()),
        Observable::Op(op)
            if sector.is_none()
                && (!op.inner.is_qubit()
                    || (op.inner.as_pauli_sum().is_none() && op.inner.as_sparse().is_none())) =>
        {
            Some(py.detach(|| op.inner.mpo().cloned()).map_err(to_py_err)?)
        }
        _ => None,
    };
    if let Some(mpo) = qudit_mpo {
        if let Some(n) = n_qubits
            && n != mpo.n_sites()
        {
            return Err(PyValueError::new_err(format!(
                "n_qubits={n} does not match operator width {}",
                mpo.n_sites()
            )));
        }
        let found = py
            .detach(|| QuditStatevector::lowest_eigenstates(&mpo, k, &options))
            .map_err(to_py_err)?;
        return found
            .into_iter()
            .map(|e| {
                Ok(PyEigenstate {
                    energy: e.energy,
                    residual: e.residual,
                    state: Py::new(py, PyStatevector::wrap_qudit(e.state, rng_from_seed(None)))?
                        .into_any(),
                })
            })
            .collect();
    }

    // SparseOperator path (direct or wrapped in Operator) when no sector is given.
    let sparse_op: Option<std::sync::Arc<SparseOperator>> = match &hamiltonian {
        Observable::Sparse(sp) if sector.is_none() => Some(sp.inner.clone()),
        Observable::Op(op) if sector.is_none() => {
            op.inner.as_sparse().cloned().map(std::sync::Arc::new)
        }
        _ => None,
    };
    if let Some(sp) = sparse_op {
        if let Some(n) = n_qubits
            && n != sp.n_qubits()
        {
            return Err(PyValueError::new_err(format!(
                "n_qubits={n} does not match SparseOperator width {}",
                sp.n_qubits()
            )));
        }
        let found = match DType::parse(dtype)? {
            DType::Complex => eigenstates_sparse(py, &sp, k, &options, State::Complex)?,
            DType::Real => eigenstates_sparse(py, &sp, k, &options, State::Real)?,
            DType::Complex32 => eigenstates_sparse(py, &sp, k, &options, State::Complex32)?,
            DType::Real32 => eigenstates_sparse(py, &sp, k, &options, State::Real32)?,
        };
        return found
            .into_iter()
            .map(|(energy, residual, state)| {
                Ok(PyEigenstate {
                    energy,
                    residual,
                    state: Py::new(py, PyStatevector::wrap(state, rng_from_seed(None)))?.into_any(),
                })
            })
            .collect();
    }

    let inferred_from_op = match &hamiltonian {
        Observable::Op(op) => Some(op.inner.n_sites()),
        Observable::Mpo(mpo) => Some(mpo.inner.n_sites()),
        Observable::Sparse(sp) => Some(sp.inner.n_qubits()),
        _ => None,
    };
    let sum = hamiltonian.into_sum()?;
    let n_qubits = match (n_qubits, sector.as_ref(), inferred_from_op) {
        (Some(n), _, _) => n,
        (None, Some(sec), _) => sec.inner.n_qubits(),
        (None, None, Some(n)) => n,
        (None, None, None) => {
            let n = sum.min_qubits();
            if n == 0 {
                return Err(PyValueError::new_err(
                    "cannot infer n_qubits from an empty or identity-only Hamiltonian; pass n_qubits explicitly",
                ));
            }
            n
        }
    };

    if let Some(sector) = sector {
        let basis = sector.inner.clone();
        if basis.n_qubits() != n_qubits {
            return Err(PyValueError::new_err(
                "sector has a different number of qubits",
            ));
        }
        let found = by_dtype!(SectorKind, DType::parse(dtype)?, T => py
            .detach(|| SectorState::<T>::lowest_eigenstates(basis, &sum, k, &options))
            .map_err(to_py_err)?);
        let found: Vec<(f64, f64, PySectorStatevector)> = sector::eigenstates(found);
        return found
            .into_iter()
            .map(|(energy, residual, state)| {
                Ok(PyEigenstate {
                    energy,
                    residual,
                    state: Py::new(py, state)?.into_any(),
                })
            })
            .collect();
    }
    let found = match DType::parse(dtype)? {
        DType::Complex => eigenstates(py, &sum, n_qubits, k, &options, State::Complex)?,
        DType::Real => eigenstates(py, &sum, n_qubits, k, &options, State::Real)?,
        DType::Complex32 => eigenstates(py, &sum, n_qubits, k, &options, State::Complex32)?,
        DType::Real32 => eigenstates(py, &sum, n_qubits, k, &options, State::Real32)?,
    };
    found
        .into_iter()
        .map(|(energy, residual, state)| {
            Ok(PyEigenstate {
                energy,
                residual,
                state: Py::new(py, PyStatevector::wrap(state, rng_from_seed(None)))?.into_any(),
            })
        })
        .collect()
}

/// `DenseState::<T>::lowest_eigenstates_sparse`, each state wrapped by `wrap`.
fn eigenstates_sparse<T: Scalar>(
    py: Python<'_>,
    op: &SparseOperator,
    k: usize,
    options: &EigenOptions,
    wrap: fn(DenseState<T>) -> State,
) -> PyResult<Vec<(f64, f64, State)>> {
    Ok(py
        .detach(|| DenseState::<T>::lowest_eigenstates_sparse(op, k, options))
        .map_err(to_py_err)?
        .into_iter()
        .map(|e| (e.energy, e.residual, wrap(e.state)))
        .collect())
}

/// `DenseState::<T>::lowest_eigenstates`, each state wrapped by `wrap`.
fn eigenstates<T: Scalar>(
    py: Python<'_>,
    sum: &PauliSum,
    n_qubits: usize,
    k: usize,
    options: &EigenOptions,
    wrap: fn(DenseState<T>) -> State,
) -> PyResult<Vec<(f64, f64, State)>> {
    Ok(py
        .detach(|| DenseState::<T>::lowest_eigenstates(sum, n_qubits, k, options))
        .map_err(to_py_err)?
        .into_iter()
        .map(|e| (e.energy, e.residual, wrap(e.state)))
        .collect())
}

/// Read an OpenQASM 3 (or 2) program into a `Circuit`: registers, inputs
/// (as parameters, in declaration order), the standard gates, `gate`
/// definitions and `def` subroutines, `inv`/`ctrl`/`negctrl`/`pow`
/// modifiers, measurement, reset, `if`, `while` and `for`. Errors name the
/// line.
#[pyfunction]
fn from_qasm(py: Python<'_>, source: &str) -> PyResult<PyCircuit> {
    let inner = py.detach(|| ketrs::qasm::parse(source)).py_err()?;
    Ok(PyCircuit { inner })
}

/// The name of the GPU ketrs would use, or None: this build has no GPU
/// support (build with the `gpu` feature to enable it).
#[cfg(not(feature = "gpu"))]
#[pyfunction]
fn gpu_device() -> Option<String> {
    None
}

/// The quantum Fourier transform, built as in Qiskit's `QFT`.
#[pyfunction]
fn qft(n_qubits: usize) -> PyCircuit {
    PyCircuit {
        inner: ketrs::library::qft(n_qubits),
    }
}

/// Prepares `(|0…0⟩ + |1…1⟩)/√2`.
#[pyfunction]
fn ghz(n_qubits: usize) -> PyCircuit {
    PyCircuit {
        inner: ketrs::library::ghz(n_qubits),
    }
}

/// Safe without the GIL: there's no shared mutable state outside objects
/// (whose borrows PyO3 checks), and `GpuStatevector` stays on its thread.
#[pymodule(gil_used = false)]
fn _ketrs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<PyCircuit>()?;
    m.add_class::<PyResourceEstimate>()?;
    m.add_class::<PyParameter>()?;
    m.add_class::<PyPauliSum>()?;
    m.add_class::<PySparseOperator>()?;
    m.add_class::<PyStatevector>()?;
    m.add_class::<PyEigenstate>()?;
    m.add_class::<PySectorBasis>()?;
    m.add_class::<PySectorStatevector>()?;
    mps::register(m)?;
    qudit::register(m)?;
    density::register(m)?;
    stabilizer::register(m)?;
    cv::register(m)?;
    #[cfg(feature = "gpu")]
    gpu::register(m)?;
    #[cfg(not(feature = "gpu"))]
    m.add_function(wrap_pyfunction!(gpu_device, m)?)?;
    m.add_function(wrap_pyfunction!(lowest_eigenstates, m)?)?;
    m.add_function(wrap_pyfunction!(from_qasm, m)?)?;
    m.add_function(wrap_pyfunction!(qft, m)?)?;
    m.add_function(wrap_pyfunction!(ghz, m)?)?;
    m.add_function(wrap_pyfunction!(_observable_count, m)?)?;
    Ok(())
}
