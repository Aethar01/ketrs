//! Matrix-function kernels, boson/GBS sampling, pseudo-PNR, time-bin
//! interferometers, and sliding-window CV sampling bindings.

use super::circuit::{PyModeCircuit, PyModeState};
use super::gaussian::PyGaussianState;
use super::{Matrix2C, Vec1C, sample_rows_to_pyarray2};
use crate::{rng_from_seed, to_py_err};
use ketrs::Complex64 as C64;
#[cfg(feature = "gpu")]
use ketrs::cv::permanent_gpu as rust_permanent_gpu;
use ketrs::cv::{
    BosonSampleOptions, BosonSampler, ModeState, TbiMeasure, TbiOptions, WindowSampler,
    estimate_cutoff, hafnian as rust_hafnian, hafnian_repeated as rust_hafnian_repeated,
    loop_hafnian as rust_loop_hafnian, loop_hafnian_batch as rust_loop_hafnian_batch,
    loop_hafnian_repeated as rust_loop_hafnian_repeated, permanent as rust_permanent,
    pseudo_pnr as rust_pseudo_pnr, sample_gbs_pnr as rust_sample_gbs_pnr,
    sample_gbs_threshold as rust_sample_gbs_threshold,
    time_bin_interferometer as rust_time_bin_interferometer,
    time_bin_unitary as rust_time_bin_unitary, torontonian as rust_torontonian,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use std::borrow::Cow;

fn extract_diag<'a>(a: &[C64], n: usize, diag: Option<&'a Vec1C<'_>>) -> Cow<'a, [C64]> {
    match diag {
        Some(v) => v.as_slice(),
        None => Cow::Owned((0..n).map(|i| a[i * n + i]).collect()),
    }
}

/// Hafnian (or loop hafnian when `loop=True`) of a square symmetric matrix.
#[pyfunction]
#[pyo3(signature = (matrix, r#loop=false))]
fn hafnian(py: Python<'_>, matrix: Matrix2C<'_>, r#loop: bool) -> PyResult<C64> {
    let (a, n) = matrix.as_square_slice()?;
    let a: &[C64] = &a;
    if r#loop {
        py.detach(|| {
            let diag: Vec<C64> = (0..n).map(|i| a[i * n + i]).collect();
            rust_loop_hafnian(a, &diag, n)
        })
        .map_err(to_py_err)
    } else {
        py.detach(|| rust_hafnian(a, n)).map_err(to_py_err)
    }
}

/// Loop hafnian of a square symmetric matrix with optional explicit loop weights `diag`.
#[pyfunction]
#[pyo3(signature = (matrix, diag=None))]
fn loop_hafnian(py: Python<'_>, matrix: Matrix2C<'_>, diag: Option<Vec1C<'_>>) -> PyResult<C64> {
    let (a, n) = matrix.as_square_slice()?;
    let a: &[C64] = &a;
    let d = extract_diag(a, n, diag.as_ref());
    let d: &[C64] = &d;
    py.detach(|| rust_loop_hafnian(a, d, n)).map_err(to_py_err)
}

/// Hafnian (or loop hafnian) of a symmetric matrix with repeated rows/columns.
#[pyfunction]
#[pyo3(signature = (matrix, repeats, r#loop=false, diag=None))]
fn hafnian_repeated(
    py: Python<'_>,
    matrix: Matrix2C<'_>,
    repeats: Vec<usize>,
    r#loop: bool,
    diag: Option<Vec1C<'_>>,
) -> PyResult<C64> {
    let (a, m) = matrix.as_square_slice()?;
    if repeats.len() != m {
        return Err(PyValueError::new_err(format!(
            "matrix is {m}×{m}, got {} repeat counts",
            repeats.len()
        )));
    }
    let a: &[C64] = &a;
    if r#loop || diag.is_some() {
        let d = extract_diag(a, m, diag.as_ref());
        let d: &[C64] = &d;
        py.detach(|| rust_loop_hafnian_repeated(a, d, &repeats))
            .map_err(to_py_err)
    } else {
        py.detach(|| rust_hafnian_repeated(a, &repeats))
            .map_err(to_py_err)
    }
}

/// Batched loop hafnian for repeat counts `0..=cutoff` on the last mode.
///
/// `matrix` is an `m × m` (`m >= 1`) symmetric matrix, `fixed_repeats` gives
/// the repeat counts for modes `0..m - 1`, and `diag` specifies loop weights
/// (defaulting to the diagonal of `matrix`). Returns a 1-D `complex128` array
/// of shape `(cutoff + 1,)` where `out[nk] == hafnian_repeated(matrix,
/// [*fixed_repeats, nk], loop=True, diag=diag)`.
#[pyfunction]
#[pyo3(signature = (matrix, fixed_repeats, cutoff, diag=None))]
fn loop_hafnian_batch<'py>(
    py: Python<'py>,
    matrix: Matrix2C<'_>,
    fixed_repeats: Vec<usize>,
    cutoff: usize,
    diag: Option<Vec1C<'_>>,
) -> PyResult<Bound<'py, PyArray1<C64>>> {
    let (a, m) = matrix.as_square_slice()?;
    if m == 0 {
        return Err(PyValueError::new_err(
            "loop_hafnian_batch requires at least a 1×1 matrix, got 0×0",
        ));
    }
    if fixed_repeats.len() + 1 != m {
        return Err(PyValueError::new_err(format!(
            "matrix is {m}×{m}, expected {} fixed repeat counts (m - 1), got {}",
            m - 1,
            fixed_repeats.len()
        )));
    }
    let a: &[C64] = &a;
    let d = extract_diag(a, m, diag.as_ref());
    let d: &[C64] = &d;
    let out = py
        .detach(|| rust_loop_hafnian_batch(a, d, &fixed_repeats, cutoff))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

/// Torontonian of a `2m × 2m` matrix `O` in `xxpp` ordering.
#[pyfunction]
fn torontonian(py: Python<'_>, matrix: Matrix2C<'_>) -> PyResult<C64> {
    let (a, dim) = matrix.as_square_slice()?;
    if dim % 2 != 0 {
        return Err(PyValueError::new_err(format!(
            "torontonian expects an even-sized 2m×2m matrix, got {dim}×{dim}"
        )));
    }
    let a: &[C64] = &a;
    py.detach(|| rust_torontonian(a, dim / 2))
        .map_err(to_py_err)
}

/// Exact permanent of a square matrix via Glynn's Gray-code formula.
#[pyfunction]
fn permanent(py: Python<'_>, matrix: Matrix2C<'_>) -> PyResult<C64> {
    let (a, n) = matrix.as_square_slice()?;
    let a: &[C64] = &a;
    py.detach(|| rust_permanent(a, n)).map_err(to_py_err)
}

/// Exact double-precision permanent of a square matrix on the Vulkan GPU.
#[cfg(feature = "gpu")]
#[pyfunction]
fn permanent_gpu(py: Python<'_>, matrix: Matrix2C<'_>) -> PyResult<C64> {
    let ctx = py.detach(crate::gpu::context)?;
    let (a, n) = matrix.as_square_slice()?;
    let a: &[C64] = &a;
    py.detach(|| rust_permanent_gpu(&ctx, a, n))
        .map_err(to_py_err)
}

/// Sliding-window sampler for local / streaming CV circuits (e.g. time-bin loops).
#[pyclass(name = "WindowSampler", module = "ketrs.cv", frozen)]
pub(crate) struct PyWindowSampler;

#[pymethods]
impl PyWindowSampler {
    /// Peak simultaneous active mode count `W` required by `circuit`.
    #[staticmethod]
    fn max_window_width(circuit: PyRef<'_, PyModeCircuit>) -> usize {
        WindowSampler::max_window_width(&circuit.inner)
    }

    /// Sample `shots` independent measurement trajectories using the sliding
    /// window cutoff Fock engine, returning shape `(shots, n_results)`.
    #[staticmethod]
    #[pyo3(signature = (circuit, shots, cutoff=None, seed=None))]
    fn sample<'py>(
        py: Python<'py>,
        circuit: PyRef<'_, PyModeCircuit>,
        shots: usize,
        cutoff: Option<usize>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let circ = &circuit.inner;
        let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
        let mut rng = rng_from_seed(seed);
        sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
            WindowSampler::sample(circ, cutoff, shots, &mut rng)
        })
    }
}

/// Reusable boson sampler that validates and preprocesses an `m × m` unitary
/// or lossy sub-unitary (`U†U ≼ I`) linear-optical transfer matrix once across
/// repeated sampling calls.
#[pyclass(name = "BosonSampler", module = "ketrs.cv", frozen)]
pub(crate) struct PyBosonSampler {
    inner: BosonSampler,
}

#[pymethods]
impl PyBosonSampler {
    #[new]
    fn new(py: Python<'_>, unitary: Matrix2C<'_>) -> PyResult<Self> {
        let (u, m) = unitary.as_square_slice()?;
        let u: &[C64] = &u;
        let inner = py.detach(|| BosonSampler::new(u, m)).map_err(to_py_err)?;
        Ok(PyBosonSampler { inner })
    }

    #[getter]
    fn n_modes(&self) -> usize {
        self.inner.n_modes()
    }

    #[getter]
    fn is_unitary(&self) -> bool {
        self.inner.is_unitary()
    }

    #[getter]
    fn max_transmission(&self) -> f64 {
        self.inner.max_transmission()
    }

    /// Draw `shots` output occupation vectors of shape `(shots, n_modes)`.
    #[pyo3(signature = (input, shots, seed=None, *, input_loss=0.0, detector_efficiency=1.0, distinguishable=false, min_photons=None))]
    #[allow(clippy::too_many_arguments)]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        input: Vec<usize>,
        shots: usize,
        seed: Option<u64>,
        input_loss: f64,
        detector_efficiency: f64,
        distinguishable: bool,
        min_photons: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<usize>>> {
        let m = self.inner.n_modes();
        let opts = BosonSampleOptions {
            input_loss,
            detector_efficiency,
            distinguishable,
            min_photons,
        };
        let mut rng = rng_from_seed(seed);
        sample_rows_to_pyarray2(py, shots, m, || {
            self.inner
                .sample_with_options(&input, shots, &opts, &mut rng)
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "BosonSampler(n_modes={}, is_unitary={}, max_transmission={:.4})",
            self.inner.n_modes(),
            self.inner.is_unitary(),
            self.inner.max_transmission()
        )
    }
}

/// Exact boson sampling via Clifford & Clifford (2018 / 2020 Algorithm B) with
/// repeated-multiplicity Glynn Gray-code Laplace permanents. Returns shape `(shots, m)`.
///
/// Accepts both unitary (`U†U = I`) and lossy sub-unitary (`U†U ≼ I`) transfer
/// matrices, plus optional `input_loss`, `detector_efficiency`, `distinguishable`
/// classical sampling, and `min_photons` postselection.
#[pyfunction]
#[pyo3(signature = (unitary, input, shots, seed=None, *, input_loss=0.0, detector_efficiency=1.0, distinguishable=false, min_photons=None))]
#[allow(clippy::too_many_arguments)]
fn boson_sample<'py>(
    py: Python<'py>,
    unitary: Matrix2C<'_>,
    input: Vec<usize>,
    shots: usize,
    seed: Option<u64>,
    input_loss: f64,
    detector_efficiency: f64,
    distinguishable: bool,
    min_photons: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<usize>>> {
    let (u, m) = unitary.as_square_slice()?;
    if m != input.len() {
        return Err(PyValueError::new_err(format!(
            "input has {} modes, got a {m}×{m} unitary",
            input.len()
        )));
    }
    let opts = BosonSampleOptions {
        input_loss,
        detector_efficiency,
        distinguishable,
        min_photons,
    };
    let mut rng = rng_from_seed(seed);
    let u: &[C64] = &u;
    sample_rows_to_pyarray2(py, shots, m, || {
        let sampler = BosonSampler::new(u, m)?;
        sampler.sample_with_options(&input, shots, &opts, &mut rng)
    })
}

/// Exact PNR Gaussian Boson Sampling from a `GaussianState`, shape `(shots, n_modes)`.
#[pyfunction]
#[pyo3(signature = (state, shots, max_photons=None, seed=None))]
fn sample_gbs_pnr<'py>(
    py: Python<'py>,
    state: PyRef<'_, PyGaussianState>,
    shots: usize,
    max_photons: Option<usize>,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyArray2<usize>>> {
    let inner = &state.inner;
    let m = inner.n_modes();
    let mut rng = rng_from_seed(seed);
    sample_rows_to_pyarray2(py, shots, m, || {
        rust_sample_gbs_pnr(inner, max_photons, shots, &mut rng)
    })
}

/// Exact threshold-detector Gaussian Boson Sampling from a `GaussianState`, shape `(shots, n_modes)`.
#[pyfunction]
#[pyo3(signature = (state, shots, seed=None))]
fn sample_gbs_threshold<'py>(
    py: Python<'py>,
    state: PyRef<'_, PyGaussianState>,
    shots: usize,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let inner = &state.inner;
    let m = inner.n_modes();
    let mut rng = rng_from_seed(seed);
    sample_rows_to_pyarray2(py, shots, m, || {
        rust_sample_gbs_threshold(inner, shots, &mut rng)
    })
}

fn extract_photon_samples(samples: &Bound<'_, PyAny>) -> PyResult<(Vec<Vec<usize>>, usize)> {
    const MAX_EXACT_FLOAT_INT: f64 = 9_007_199_254_740_992.0; // 2^53

    if samples.extract::<PyReadonlyArray2<'_, bool>>().is_ok() {
        return Err(PyValueError::new_err(
            "pseudo_pnr samples must be integer photon counts, not bool",
        ));
    }
    macro_rules! try_uint_array {
        ($ty:ty) => {
            if let Ok(arr) = samples.extract::<PyReadonlyArray2<'_, $ty>>() {
                let view = arr.as_array();
                let (rows, cols) = view.dim();
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let mut row = Vec::with_capacity(cols);
                    for c in 0..cols {
                        let v = usize::try_from(view[(r, c)]).map_err(|_| {
                            PyValueError::new_err(format!(
                                "photon count at ({r}, {c}) overflows usize"
                            ))
                        })?;
                        row.push(v);
                    }
                    out.push(row);
                }
                return Ok((out, cols));
            }
        };
    }
    macro_rules! try_int_array {
        ($ty:ty) => {
            if let Ok(arr) = samples.extract::<PyReadonlyArray2<'_, $ty>>() {
                let view = arr.as_array();
                let (rows, cols) = view.dim();
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let mut row = Vec::with_capacity(cols);
                    for c in 0..cols {
                        let v = view[(r, c)];
                        if v < 0 {
                            return Err(PyValueError::new_err(format!(
                                "photon count at ({r}, {c}) must be non-negative, got {v}"
                            )));
                        }
                        row.push(v as usize);
                    }
                    out.push(row);
                }
                return Ok((out, cols));
            }
        };
    }
    try_uint_array!(usize);
    try_uint_array!(u64);
    try_uint_array!(u32);
    try_uint_array!(u16);
    try_uint_array!(u8);
    try_int_array!(i64);
    try_int_array!(i32);
    try_int_array!(i16);
    try_int_array!(i8);
    if let Ok(arr) = samples.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let v = view[(r, c)];
                if !v.is_finite()
                    || v < 0.0
                    || v > MAX_EXACT_FLOAT_INT
                    || (v - v.round()).abs() > 1e-9
                {
                    return Err(PyValueError::new_err(format!(
                        "photon count at ({r}, {c}) must be a non-negative integer <= 2^53, got {v}"
                    )));
                }
                row.push(v.round() as usize);
            }
            out.push(row);
        }
        return Ok((out, cols));
    }
    if let Ok(arr) = samples.extract::<PyReadonlyArray2<'_, f32>>() {
        let view = arr.as_array();
        let (rows, cols) = view.dim();
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                let v = view[(r, c)] as f64;
                if !v.is_finite() || v < 0.0 || v > 16_777_216.0 || (v - v.round()).abs() > 1e-6 {
                    return Err(PyValueError::new_err(format!(
                        "photon count at ({r}, {c}) must be a non-negative integer, got {v}"
                    )));
                }
                row.push(v.round() as usize);
            }
            out.push(row);
        }
        return Ok((out, cols));
    }
    let py_rows: Vec<Vec<Bound<'_, PyAny>>> = samples.extract()?;
    let cols = py_rows.first().map_or(0, Vec::len);
    let mut rows = Vec::with_capacity(py_rows.len());
    for (r, py_row) in py_rows.into_iter().enumerate() {
        if py_row.len() != cols {
            return Err(PyValueError::new_err(format!(
                "row {r} length {} does not match expected width {cols}",
                py_row.len()
            )));
        }
        let mut row = Vec::with_capacity(cols);
        for (c, item) in py_row.into_iter().enumerate() {
            if item.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "photon count at ({r}, {c}) must be an integer, not bool"
                )));
            }
            row.push(item.extract::<usize>()?);
        }
        rows.push(row);
    }
    Ok((rows, cols))
}

/// Convert ideal photon-number samples into multiplexed pseudo-PNR click counts,
/// shape `(shots, n_modes)`.
#[pyfunction]
#[pyo3(signature = (samples, n_detectors, efficiency=1.0, seed=None))]
fn pseudo_pnr<'py>(
    py: Python<'py>,
    samples: &Bound<'py, PyAny>,
    n_detectors: usize,
    efficiency: f64,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyArray2<usize>>> {
    let (in_rows, cols) = extract_photon_samples(samples)?;
    let n_shots = in_rows.len();
    let mut rng = rng_from_seed(seed);
    sample_rows_to_pyarray2(py, n_shots, cols, || {
        rust_pseudo_pnr(&in_rows, n_detectors, efficiency, &mut rng)
    })
}

/// Build a multi-loop time-bin interferometer `ModeCircuit`.
#[pyfunction]
#[pyo3(signature = (
    n_modes,
    loop_lengths,
    thetas,
    loop_phases=None,
    bs_loss=0.0,
    input_loss=0.0,
    detector_efficiency=1.0,
    input_state=None,
    measure=Some("photons"),
))]
#[allow(clippy::too_many_arguments)]
fn time_bin_interferometer(
    n_modes: usize,
    loop_lengths: Vec<usize>,
    thetas: Vec<f64>,
    loop_phases: Option<Vec<f64>>,
    bs_loss: f64,
    input_loss: f64,
    detector_efficiency: f64,
    input_state: Option<Vec<Bound<'_, PyAny>>>,
    measure: Option<&str>,
) -> PyResult<PyModeCircuit> {
    let parsed_inputs = match input_state {
        None => None,
        Some(items) => {
            let mut vec = Vec::with_capacity(items.len());
            for item in items {
                if item.is_instance_of::<PyBool>() {
                    return Err(PyValueError::new_err(
                        "input_state entries must be ModeState or non-negative int, not bool",
                    ));
                }
                if let Ok(st) = item.extract::<PyRef<'_, PyModeState>>() {
                    vec.push(st.inner.clone());
                } else if let Ok(n) = item.extract::<usize>() {
                    vec.push(ModeState::Fock(n));
                } else {
                    return Err(PyValueError::new_err(
                        "input_state entries must be ModeState or non-negative int",
                    ));
                }
            }
            Some(vec)
        }
    };
    let meas = match measure {
        None => TbiMeasure::None,
        Some(name) => TbiMeasure::parse(name).map_err(to_py_err)?,
    };
    let opts = TbiOptions {
        loop_phases: loop_phases.as_deref(),
        bs_loss,
        input_loss,
        detector_efficiency,
        input_state: parsed_inputs.as_deref(),
        measure: meas,
    };
    let inner =
        rust_time_bin_interferometer(n_modes, &loop_lengths, &thetas, &opts).map_err(to_py_err)?;
    Ok(PyModeCircuit { inner })
}

/// Compute the `n_modes × n_modes` unitary or lossy contraction transfer matrix
/// of a multi-loop time-bin interferometer.
#[pyfunction]
#[pyo3(signature = (
    n_modes,
    loop_lengths,
    thetas,
    loop_phases=None,
    bs_loss=0.0,
    input_loss=0.0,
    detector_efficiency=1.0,
))]
#[allow(clippy::too_many_arguments)]
fn time_bin_unitary<'py>(
    py: Python<'py>,
    n_modes: usize,
    loop_lengths: Vec<usize>,
    thetas: Vec<f64>,
    loop_phases: Option<Vec<f64>>,
    bs_loss: f64,
    input_loss: f64,
    detector_efficiency: f64,
) -> PyResult<Bound<'py, PyArray2<C64>>> {
    let opts = TbiOptions {
        loop_phases: loop_phases.as_deref(),
        bs_loss,
        input_loss,
        detector_efficiency,
        input_state: None,
        measure: TbiMeasure::None,
    };
    let mat = py
        .detach(|| rust_time_bin_unitary(n_modes, &loop_lengths, &thetas, &opts))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, mat).reshape([n_modes, n_modes])
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyWindowSampler>()?;
    m.add_class::<PyBosonSampler>()?;
    #[cfg(feature = "gpu")]
    m.add_function(wrap_pyfunction!(permanent_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(hafnian, m)?)?;
    m.add_function(wrap_pyfunction!(loop_hafnian, m)?)?;
    m.add_function(wrap_pyfunction!(hafnian_repeated, m)?)?;
    m.add_function(wrap_pyfunction!(loop_hafnian_batch, m)?)?;
    m.add_function(wrap_pyfunction!(torontonian, m)?)?;
    m.add_function(wrap_pyfunction!(permanent, m)?)?;
    m.add_function(wrap_pyfunction!(boson_sample, m)?)?;
    m.add_function(wrap_pyfunction!(pseudo_pnr, m)?)?;
    m.add_function(wrap_pyfunction!(sample_gbs_pnr, m)?)?;
    m.add_function(wrap_pyfunction!(sample_gbs_threshold, m)?)?;
    m.add_function(wrap_pyfunction!(time_bin_interferometer, m)?)?;
    m.add_function(wrap_pyfunction!(time_bin_unitary, m)?)?;
    Ok(())
}
