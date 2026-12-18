//! Shared NumPy array extraction and layout helpers.

use crate::error::IntoPyResult;
use ketrs::gate::{Matrix2, Matrix4};
use ketrs::{
    Complex64 as C64, QuditMpoDenseSite, QuditMpoRealSite, QuditMpsRealSite, QuditMpsSite,
    QuditStatevector,
};
use numpy::ndarray::Dimension;
use numpy::{
    Ix1, Ix3, Ix4, PyReadonlyArray, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Returns whether a NumPy array has the `NPY_ARRAY_WRITEABLE` flag set.
///
/// Only arrays without this flag may be borrowed across `py.detach`; writable
/// arrays must be copied while holding the GIL to avoid concurrent mutation
/// from another Python thread.
///
/// Note: `numpy 0.30` does not expose `is_writeable()` on `PyUntypedArrayMethods`.
pub(crate) fn is_writeable<T: numpy::Element, D: Dimension>(
    arr: &PyReadonlyArray<'_, T, D>,
) -> bool {
    // SAFETY: `arr` holds a valid, GIL-bound `PyArrayObject` pointer; reading
    // its `flags` field matches `numpy::PyUntypedArrayMethods::is_c_contiguous`.
    unsafe {
        (*numpy::npyffi::_PyArray_GET_ITEM_DATA(arr.as_array_ptr().cast_const())).flags
            & numpy::npyffi::NPY_ARRAY_WRITEABLE
            != 0
    }
}

/// Copy a NumPy array into a C-contiguous row-major `Vec<T>`, taking the
/// contiguous slice fast path whenever possible.
fn to_c_vec<T: Copy + numpy::Element, D: Dimension>(arr: &PyReadonlyArray<'_, T, D>) -> Vec<T> {
    if arr.is_c_contiguous()
        && let Ok(slice) = arr.as_slice()
    {
        return slice.to_vec();
    }
    arr.as_array().iter().copied().collect()
}

/// Convert a `float64` NumPy array into a C-contiguous row-major `Vec<C64>`.
fn f64_to_c64_vec<D: Dimension>(arr: &PyReadonlyArray<'_, f64, D>) -> Vec<C64> {
    if arr.is_c_contiguous()
        && let Ok(slice) = arr.as_slice()
    {
        return slice.iter().map(|&x| C64::new(x, 0.0)).collect();
    }
    arr.as_array().iter().map(|&x| C64::new(x, 0.0)).collect()
}

fn asarray_c128<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = obj.py();
    let np = py.import("numpy")?;
    let c128 = np.getattr("complex128")?;
    np.call_method1("asarray", (obj, c128))
}

/// Extracted row-major array data preserving `float64` when possible.
enum RealOrComplex<const N: usize> {
    Real { shape: [usize; N], data: Vec<f64> },
    Complex { shape: [usize; N], data: Vec<C64> },
}

fn extract_nd_real_or_complex<const N: usize, D: Dimension + 'static>(
    obj: &Bound<'_, PyAny>,
    validate: impl FnOnce(&[usize]) -> PyResult<()>,
) -> PyResult<RealOrComplex<N>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray<'_, f64, D>>() {
        let shape = arr.shape();
        validate(shape)?;
        let shape: [usize; N] = shape.try_into().expect("matched array rank");
        return Ok(RealOrComplex::Real {
            shape,
            data: to_c_vec(&arr),
        });
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray<'_, C64, D>>() {
        let shape = arr.shape();
        validate(shape)?;
        let shape: [usize; N] = shape.try_into().expect("matched array rank");
        return Ok(RealOrComplex::Complex {
            shape,
            data: to_c_vec(&arr),
        });
    }
    let converted = asarray_c128(obj)?;
    let arr: PyReadonlyArray<'_, C64, D> = converted.extract()?;
    let shape = arr.shape();
    validate(shape)?;
    let shape: [usize; N] = shape.try_into().expect("matched array rank");
    Ok(RealOrComplex::Complex {
        shape,
        data: to_c_vec(&arr),
    })
}

fn check_square_2d_shape(shape: &[usize], expected_d: usize) -> PyResult<()> {
    if shape[0] != expected_d || shape[1] != expected_d {
        return Err(PyValueError::new_err(format!(
            "expected ({expected_d}, {expected_d}) operator matrix, got ({}, {})",
            shape[0], shape[1]
        )));
    }
    Ok(())
}

/// Extract a 2D NumPy array or nested sequence as row-major `Vec<C64>`.
pub(crate) fn extract_2d_c64(obj: &Bound<'_, PyAny>, expected_d: usize) -> PyResult<Vec<C64>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        check_square_2d_shape(arr.shape(), expected_d)?;
        return Ok(f64_to_c64_vec(&arr));
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, C64>>() {
        check_square_2d_shape(arr.shape(), expected_d)?;
        return Ok(to_c_vec(&arr));
    }
    let converted = asarray_c128(obj)?;
    let arr: PyReadonlyArray2<'_, C64> = converted.extract()?;
    check_square_2d_shape(arr.shape(), expected_d)?;
    Ok(to_c_vec(&arr))
}

/// Extract a `2 × 2` complex matrix from a NumPy array or nested sequence.
pub(crate) fn extract_matrix2(obj: &Bound<'_, PyAny>) -> PyResult<Matrix2> {
    if !obj.is_instance_of::<PyUntypedArray>()
        && let Ok(m2) = obj.extract::<Matrix2>()
    {
        return Ok(m2);
    }
    let v = extract_2d_c64(obj, 2)?;
    Ok([[v[0], v[1]], [v[2], v[3]]])
}

/// Extract a `4 × 4` complex matrix from a NumPy array or nested sequence.
pub(crate) fn extract_matrix4(obj: &Bound<'_, PyAny>) -> PyResult<Matrix4> {
    if !obj.is_instance_of::<PyUntypedArray>()
        && let Ok(m4) = obj.extract::<Matrix4>()
    {
        return Ok(m4);
    }
    let v = extract_2d_c64(obj, 4)?;
    Ok([
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[8], v[9], v[10], v[11]],
        [v[12], v[13], v[14], v[15]],
    ])
}

/// Extracted 4D MPO site tensor `(wL, wR, d, d)`.
pub(crate) enum RawMpoSite {
    Real(QuditMpoRealSite),
    Complex(QuditMpoDenseSite),
}

/// Extract a 4D NumPy array `(wL, wR, d, d)` into real or complex site data.
pub(crate) fn extract_mpo_site(obj: &Bound<'_, PyAny>) -> PyResult<RawMpoSite> {
    match extract_nd_real_or_complex::<4, Ix4>(obj, |s| {
        if s[2] != s[3] {
            return Err(PyValueError::new_err(format!(
                "MPO tensor physical dimensions must be equal, got ({}, {})",
                s[2], s[3]
            )));
        }
        Ok(())
    })? {
        RealOrComplex::Real { shape, data } => Ok(RawMpoSite::Real(QuditMpoRealSite {
            left: shape[0],
            right: shape[1],
            phys: shape[2],
            data,
        })),
        RealOrComplex::Complex { shape, data } => Ok(RawMpoSite::Complex(QuditMpoDenseSite {
            left: shape[0],
            right: shape[1],
            phys: shape[2],
            data,
        })),
    }
}

/// Extracted 3D MPS site tensor `(chi_L, d, chi_R)`.
pub(crate) enum RawMpsSite {
    Real(QuditMpsRealSite),
    Complex(QuditMpsSite),
}

/// Extract a 3D NumPy array `(chi_L, d, chi_R)` into real or complex MPS site data.
pub(crate) fn extract_mps_site(obj: &Bound<'_, PyAny>) -> PyResult<RawMpsSite> {
    match extract_nd_real_or_complex::<3, Ix3>(obj, |_| Ok(()))? {
        RealOrComplex::Real { shape, data } => Ok(RawMpsSite::Real(QuditMpsRealSite {
            left: shape[0],
            phys: shape[1],
            right: shape[2],
            data,
        })),
        RealOrComplex::Complex { shape, data } => Ok(RawMpsSite::Complex(QuditMpsSite {
            left: shape[0],
            phys: shape[1],
            right: shape[2],
            data,
        })),
    }
}

/// Extract a 1D amplitude array into a [`QuditStatevector`] (real `f64` fast path
/// when given a `float64` array).
pub(crate) fn extract_qudit_sv_from_amplitudes(
    py: Python<'_>,
    dims: &[usize],
    amplitudes: &Bound<'_, PyAny>,
) -> PyResult<QuditStatevector> {
    match extract_nd_real_or_complex::<1, Ix1>(amplitudes, |_| Ok(()))? {
        RealOrComplex::Real { data, .. } => py
            .detach(|| QuditStatevector::from_real_amplitudes(dims, data))
            .py_err(),
        RealOrComplex::Complex { data, .. } => py
            .detach(|| QuditStatevector::from_amplitudes(dims, data))
            .py_err(),
    }
}
