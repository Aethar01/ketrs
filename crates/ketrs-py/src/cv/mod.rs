//! Python bindings for continuous-variable (qumode) circuits, Gaussian states,
//! and hafnian / torontonian kernels.

use crate::{PyParameter, is_writeable, to_py_err};
use ketrs::Complex64 as C64;
use ketrs::cv::{Arg, CvState};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use std::borrow::Cow;

/// Expands to a single `#[pymethods] impl $ty { ... }` block combining custom
/// methods with generated chainable gate wrappers and an optional `passive`
/// unitary method.
///
/// PyO3 requires all methods for a `#[pyclass]` to live in one `#[pymethods]`
/// block (without the `multiple-pymethods` feature), and `#[pymethods]` runs
/// before inner declarative macros expand. Wrapping the `impl` block here
/// deduplicates repetitive gate/passive boilerplate across CV backends.
macro_rules! cv_pymethods {
    (
        impl $ty:ty {
            $($custom:tt)*
        }
        $(
            sync_gates: {
                $(
                    $(#[$sg_meta:meta])*
                    $sg_name:ident($($sg_arg:ident : $sg_ty:ty),* $(,)?);
                )*
            }
        )?
        $(
            cv_arg_gates: {
                $(
                    $(#[$cg_meta:meta])*
                    $cg_name:ident($($cg_val:ident),+ ; $($cg_idx:ident),+);
                )*
            }
        )?
        $(
            detached_gates: {
                $(
                    $(#[$dg_meta:meta])*
                    $dg_name:ident($($dg_arg:ident : $dg_ty:ty),* $(,)?);
                )*
            }
        )?
        $(
            passive_detached: $(#[$p_meta:meta])* fn $passive_fn:ident;
        )?
    ) => {
        #[pymethods]
        impl $ty {
            $($custom)*

            $($(
                $(#[$sg_meta])*
                fn $sg_name(
                    mut slf: PyRefMut<'_, Self>,
                    $($sg_arg: $sg_ty,)*
                ) -> PyResult<PyRefMut<'_, Self>> {
                    slf.inner.$sg_name($($sg_arg,)*).map_err(crate::to_py_err)?;
                    Ok(slf)
                }
            )*)?

            $($(
                $(#[$cg_meta])*
                fn $cg_name(
                    mut slf: PyRefMut<'_, Self>,
                    $($cg_val: super::CvArg,)+
                    $($cg_idx: usize,)+
                ) -> PyResult<PyRefMut<'_, Self>> {
                    slf.inner
                        .$cg_name($($cg_val.to_arg(),)+ $($cg_idx,)+)
                        .map_err(crate::to_py_err)?;
                    Ok(slf)
                }
            )*)?

            $($(
                $(#[$dg_meta])*
                fn $dg_name<'py>(
                    mut slf: PyRefMut<'py, Self>,
                    py: Python<'py>,
                    $($dg_arg: $dg_ty,)*
                ) -> PyResult<PyRefMut<'py, Self>> {
                    let inner = &mut slf.inner;
                    py.detach(|| inner.$dg_name($($dg_arg,)*))
                        .map_err(crate::to_py_err)?;
                    Ok(slf)
                }
            )*)?

            $(
                $(#[$p_meta])*
                fn $passive_fn<'py>(
                    mut slf: PyRefMut<'py, Self>,
                    py: Python<'py>,
                    modes: Vec<usize>,
                    matrix: super::Matrix2C<'_>,
                ) -> PyResult<PyRefMut<'py, Self>> {
                    let inner = &mut slf.inner;
                    super::apply_passive_detached(py, &modes, &matrix, |m, u| {
                        inner.apply_passive(m, u)
                    })?;
                    Ok(slf)
                }
            )?
        }
    };
}

mod circuit;
mod fock;
mod gaussian;
mod hybrid;
mod mps;
mod plan;
mod sampling;

use circuit::PyMeasured;

fn warn_if_auto_truncated(
    py: Python<'_>,
    context: &str,
    cutoff: usize,
    trunc_err: f64,
    tol: f64,
) -> PyResult<()> {
    if trunc_err > tol {
        let msg = format!(
            "{context}: auto-estimated cutoff={cutoff} left truncation error {trunc_err:.2e} \
             (exceeding tolerance {tol:.1e}); pass a larger explicit cutoff="
        );
        let msg = std::ffi::CString::new(msg).expect("no NUL bytes");
        PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &msg, 1)?;
    }
    Ok(())
}

fn warn_cv_state_if_auto_truncated(
    py: Python<'_>,
    context: &str,
    state: &CvState,
    tol: f64,
) -> PyResult<()> {
    match state {
        CvState::Fock(s) => {
            let err = py.detach(|| s.truncation_error());
            warn_if_auto_truncated(py, context, s.cutoff(), err, tol)
        }
        CvState::FockDensityMatrix(dm) => {
            let err = (1.0 - py.detach(|| dm.trace())).max(0.0);
            warn_if_auto_truncated(py, context, dm.cutoff(), err, tol)
        }
        CvState::BosonicMps(mps) => {
            let err = mps.truncation_error();
            warn_if_auto_truncated(py, context, mps.cutoff(), err, tol)
        }
        CvState::Gaussian(_) | CvState::GaussianMixture(_) | CvState::FixedN(_) => Ok(()),
        _ => Ok(()),
    }
}

/// Flatten a `nrows × ncols` table of sample rows into a single contiguous buffer.
fn flatten_rows<T: Copy>(rows: Vec<Vec<T>>, nrows: usize, ncols: usize) -> Vec<T> {
    if nrows == 1 && rows.len() == 1 && rows[0].len() == ncols {
        return rows.into_iter().next().unwrap_or_default();
    }
    let mut flat = Vec::with_capacity(nrows * ncols);
    for row in rows {
        flat.extend_from_slice(&row);
    }
    flat
}

/// Detach from the GIL to run a sampler returning `shots × cols` rows, flatten
/// them, and wrap the result as a 2-D NumPy array of shape `(shots, cols)`.
fn sample_rows_to_pyarray2<'py, T, F>(
    py: Python<'py>,
    shots: usize,
    cols: usize,
    f: F,
) -> PyResult<Bound<'py, PyArray2<T>>>
where
    T: Copy + Send + numpy::Element,
    F: FnOnce() -> Result<Vec<Vec<T>>, ketrs::Error> + Send,
{
    let flat = py
        .detach(|| {
            let rows = f()?;
            Ok::<_, ketrs::Error>(flatten_rows(rows, shots, cols))
        })
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, flat).reshape([shots, cols])
}

/// Detach from the GIL to apply a circuit in place, returning `None` when
/// `n_results == 0` or a 1-D `float64` array of measurement results otherwise.
fn run_circuit_in_place<'py, F>(
    py: Python<'py>,
    n_results: usize,
    f: F,
) -> PyResult<Option<Bound<'py, PyArray1<f64>>>>
where
    F: FnOnce() -> Result<Vec<f64>, ketrs::Error> + Send,
{
    let results = py.detach(f).map_err(to_py_err)?;
    if n_results == 0 {
        Ok(None)
    } else {
        Ok(Some(PyArray1::from_vec(py, results)))
    }
}

/// Validate a `k × k` passive unitary matrix against `modes` and apply it with
/// the GIL released.
fn apply_passive_detached<F>(
    py: Python<'_>,
    modes: &[usize],
    matrix: &Matrix2C<'_>,
    apply: F,
) -> PyResult<()>
where
    F: FnOnce(&[usize], &[C64]) -> Result<(), ketrs::Error> + Send,
{
    let (mat, k) = matrix.as_square_slice()?;
    if k != modes.len() {
        return Err(PyValueError::new_err(format!(
            "passive block on {} modes got a {k}×{k} matrix",
            modes.len()
        )));
    }
    let mat_slice: &[C64] = &mat;
    py.detach(|| apply(modes, mat_slice)).map_err(to_py_err)
}

/// Validate a `k × k` passive unitary matrix against `modes_len` and return an
/// owned row-major buffer.
fn extract_passive_vec(modes_len: usize, matrix: &Matrix2C<'_>) -> PyResult<Vec<C64>> {
    let (mat, k) = matrix.to_square_vec()?;
    if k != modes_len {
        return Err(PyValueError::new_err(format!(
            "passive block on {modes_len} modes got a {k}×{k} matrix"
        )));
    }
    Ok(mat)
}

/// A real CV gate argument: a float, a single-parameter `Parameter`, or a
/// `Measured` slot.
enum CvArg {
    Value(f64),
    Parameter(Arg),
    Measured(PyMeasured),
}

impl<'a, 'py> pyo3::FromPyObject<'a, 'py> for CvArg {
    type Error = PyErr;

    fn extract(obj: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(v) = obj.extract::<f64>() {
            return Ok(CvArg::Value(v));
        }
        if let Ok(p) = obj.extract::<PyParameter>() {
            return match p.angle() {
                ketrs::Angle::Value(v) => Ok(CvArg::Value(v)),
                ketrs::Angle::Linear {
                    parameter,
                    scale,
                    offset,
                } => Ok(CvArg::Parameter(Arg::from(ketrs::Angle::Linear {
                    parameter,
                    scale,
                    offset,
                }))),
                ketrs::Angle::LinearSum { .. } => Err(PyValueError::new_err(
                    "CV gate arguments support at most one parameter per expression",
                )),
            };
        }
        if let Ok(m) = obj.extract::<PyMeasured>() {
            return Ok(CvArg::Measured(m));
        }
        Err(PyValueError::new_err(
            "expected a float, Parameter, or Measured argument",
        ))
    }
}

impl CvArg {
    fn to_arg(&self) -> Arg {
        match self {
            CvArg::Value(v) => Arg::Value(*v),
            CvArg::Parameter(a) => *a,
            CvArg::Measured(m) => m.arg(),
        }
    }
}

/// A 2D real or complex array converted to a row-major `Vec<C64>`.
#[derive(FromPyObject)]
enum Matrix2C<'py> {
    Complex(PyReadonlyArray2<'py, C64>),
    Real(PyReadonlyArray2<'py, f64>),
    Nested(Vec<Vec<C64>>),
}

impl Matrix2C<'_> {
    fn as_square_slice(&self) -> PyResult<(Cow<'_, [C64]>, usize)> {
        match self {
            Matrix2C::Complex(arr) => {
                let shape = arr.shape();
                if shape[0] != shape[1] {
                    return Err(PyValueError::new_err(format!(
                        "expected a square matrix, got {}×{}",
                        shape[0], shape[1]
                    )));
                }
                if arr.is_c_contiguous()
                    && let Ok(slice) = arr.as_slice()
                {
                    let cow = if is_writeable(arr) {
                        Cow::Owned(slice.to_vec())
                    } else {
                        Cow::Borrowed(slice)
                    };
                    return Ok((cow, shape[0]));
                }
                let a = arr.as_array();
                let mut out = Vec::with_capacity(shape[0] * shape[1]);
                for row in a.rows() {
                    out.extend(row.iter().copied());
                }
                Ok((Cow::Owned(out), shape[0]))
            }
            Matrix2C::Real(arr) => {
                let shape = arr.shape();
                if shape[0] != shape[1] {
                    return Err(PyValueError::new_err(format!(
                        "expected a square matrix, got {}×{}",
                        shape[0], shape[1]
                    )));
                }
                let out = if arr.is_c_contiguous()
                    && let Ok(slice) = arr.as_slice()
                {
                    slice.iter().map(|&x| C64::new(x, 0.0)).collect()
                } else {
                    let a = arr.as_array();
                    let mut out = Vec::with_capacity(shape[0] * shape[1]);
                    for row in a.rows() {
                        out.extend(row.iter().map(|&x| C64::new(x, 0.0)));
                    }
                    out
                };
                Ok((Cow::Owned(out), shape[0]))
            }
            Matrix2C::Nested(rows) => {
                let n = rows.len();
                let mut out = Vec::with_capacity(n * n);
                for row in rows {
                    if row.len() != n {
                        return Err(PyValueError::new_err("matrix rows must have equal length"));
                    }
                    out.extend_from_slice(row);
                }
                Ok((Cow::Owned(out), n))
            }
        }
    }

    fn to_square_vec(&self) -> PyResult<(Vec<C64>, usize)> {
        let (cow, n) = self.as_square_slice()?;
        Ok((cow.into_owned(), n))
    }
}

/// A 1D real or complex vector converted to `Vec<C64>`.
#[derive(FromPyObject)]
enum Vec1C<'py> {
    Complex(PyReadonlyArray1<'py, C64>),
    Real(PyReadonlyArray1<'py, f64>),
    List(Vec<C64>),
}

impl Vec1C<'_> {
    fn as_slice(&self) -> Cow<'_, [C64]> {
        match self {
            Vec1C::Complex(a) => {
                if a.is_c_contiguous()
                    && let Ok(s) = a.as_slice()
                {
                    if is_writeable(a) {
                        Cow::Owned(s.to_vec())
                    } else {
                        Cow::Borrowed(s)
                    }
                } else {
                    Cow::Owned(a.as_array().to_vec())
                }
            }
            Vec1C::Real(a) => {
                let v = if let Ok(s) = a.as_slice() {
                    s.iter().map(|&x| C64::new(x, 0.0)).collect()
                } else {
                    a.as_array().iter().map(|&x| C64::new(x, 0.0)).collect()
                };
                Cow::Owned(v)
            }
            Vec1C::List(v) => Cow::Borrowed(v.as_slice()),
        }
    }

    fn to_vec(&self) -> Vec<C64> {
        self.as_slice().into_owned()
    }
}

/// A 2D float64 array converted to a row-major `Vec<f64>`.
#[derive(FromPyObject)]
enum Matrix2F<'py> {
    Array(PyReadonlyArray2<'py, f64>),
    Nested(Vec<Vec<f64>>),
}

impl Matrix2F<'_> {
    fn as_square_slice(&self) -> PyResult<(Cow<'_, [f64]>, usize)> {
        match self {
            Matrix2F::Array(arr) => {
                let shape = arr.shape();
                if shape[0] != shape[1] {
                    return Err(PyValueError::new_err(format!(
                        "expected a square matrix, got {}×{}",
                        shape[0], shape[1]
                    )));
                }
                if arr.is_c_contiguous()
                    && let Ok(slice) = arr.as_slice()
                {
                    let cow = if is_writeable(arr) {
                        Cow::Owned(slice.to_vec())
                    } else {
                        Cow::Borrowed(slice)
                    };
                    return Ok((cow, shape[0]));
                }
                let a = arr.as_array();
                let mut out = Vec::with_capacity(shape[0] * shape[1]);
                for row in a.rows() {
                    out.extend(row.iter().copied());
                }
                Ok((Cow::Owned(out), shape[0]))
            }
            Matrix2F::Nested(rows) => {
                let n = rows.len();
                let mut out = Vec::with_capacity(n * n);
                for row in rows {
                    if row.len() != n {
                        return Err(PyValueError::new_err("matrix rows must have equal length"));
                    }
                    out.extend_from_slice(row);
                }
                Ok((Cow::Owned(out), n))
            }
        }
    }

    fn to_square_vec(&self) -> PyResult<(Vec<f64>, usize)> {
        let (cow, n) = self.as_square_slice()?;
        Ok((cow.into_owned(), n))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    circuit::register(m)?;
    gaussian::register(m)?;
    fock::register(m)?;
    mps::register(m)?;
    plan::register(m)?;
    hybrid::register(m)?;
    sampling::register(m)?;
    Ok(())
}
