//! Automatic CV backend planner bindings: `CvPlan`, `plan_circuit`, `run_cv`,
//! and `sample_cv`.

use super::circuit::PyModeCircuit;
use super::fock::{PyFixedNFockState, PyFockDensityMatrix, PyFockState};
use super::gaussian::{PyGaussianMixture, PyGaussianState};
use super::mps::PyBosonicMps;
use super::{sample_rows_to_pyarray2, warn_cv_state_if_auto_truncated};
use crate::{rng_from_seed, to_py_err};
use ketrs::cv::{
    CvBackend, CvPlan, CvState, PlanOptions, plan_circuit as rust_plan_circuit,
    run_cv as rust_run_cv, sample_cv as rust_sample_cv,
};
use numpy::PyArray2;
use pyo3::prelude::*;

fn parse_plan_options(
    cutoff: Option<usize>,
    max_bond: usize,
    tolerance: f64,
    sampling: bool,
    prefer_backend: Option<&str>,
) -> PyResult<PlanOptions> {
    let prefer = match prefer_backend {
        Some(name) => Some(CvBackend::parse(name).map_err(to_py_err)?),
        None => None,
    };
    Ok(PlanOptions {
        cutoff,
        max_bond,
        tolerance,
        sampling,
        prefer_backend: prefer,
    })
}

fn wrap_cv_state(py: Python<'_>, state: CvState, seed: Option<u64>) -> PyResult<Py<PyAny>> {
    match state {
        CvState::Gaussian(inner) => Ok(Py::new(
            py,
            PyGaussianState {
                inner,
                rng: rng_from_seed(seed),
            },
        )?
        .into_any()),
        CvState::GaussianMixture(inner) => Ok(Py::new(
            py,
            PyGaussianMixture {
                inner,
                rng: rng_from_seed(seed),
            },
        )?
        .into_any()),
        CvState::FixedN(inner) => Ok(Py::new(
            py,
            PyFixedNFockState {
                inner,
                rng: rng_from_seed(seed),
            },
        )?
        .into_any()),
        CvState::Fock(inner) => Ok(Py::new(
            py,
            PyFockState {
                inner,
                rng: rng_from_seed(seed),
            },
        )?
        .into_any()),
        CvState::FockDensityMatrix(inner) => {
            Ok(Py::new(py, PyFockDensityMatrix { inner })?.into_any())
        }
        CvState::BosonicMps(inner) => Ok(Py::new(
            py,
            PyBosonicMps {
                inner,
                rng: rng_from_seed(seed),
            },
        )?
        .into_any()),
        _ => Err(pyo3::exceptions::PyValueError::new_err(
            "unsupported CV state variant",
        )),
    }
}

/// Output of `plan_circuit`: selected CV backend, rationale, and parameters.
#[pyclass(name = "CvPlan", module = "ketrs.cv", frozen)]
pub(crate) struct PyCvPlan {
    inner: CvPlan,
}

#[pymethods]
impl PyCvPlan {
    #[getter]
    fn backend(&self) -> &'static str {
        self.inner.backend.as_str()
    }

    #[getter]
    fn reason(&self) -> &str {
        &self.inner.reason
    }

    #[getter]
    fn cutoff(&self) -> Option<usize> {
        self.inner.cutoff
    }

    #[getter]
    fn max_bond(&self) -> Option<usize> {
        self.inner.max_bond
    }

    #[getter]
    fn window_width(&self) -> Option<usize> {
        self.inner.window_width
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }

    /// Execute a measurement-free `ModeCircuit` using this plan, returning the
    /// planned state object (`GaussianState`, `GaussianMixture`, `FixedNFockState`,
    /// `FockState`, `FockDensityMatrix`, or `BosonicMps`).
    #[pyo3(signature = (circuit, seed=None))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        circuit: PyRef<'_, PyModeCircuit>,
        seed: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let circ = &circuit.inner;
        let state = py.detach(|| self.inner.run(circ)).map_err(to_py_err)?;
        if !self.inner.has_explicit_cutoff() {
            warn_cv_state_if_auto_truncated(py, "CvPlan.run", &state, self.inner.tolerance)?;
        }
        wrap_cv_state(py, state, seed)
    }

    /// Sample `shots` trajectories from `circuit` using this plan, returning
    /// shape `(shots, n_results)`.
    #[pyo3(signature = (circuit, shots, seed=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        circuit: PyRef<'_, PyModeCircuit>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let circ = &circuit.inner;
        let mut rng = rng_from_seed(seed);
        sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
            self.inner.sample(circ, shots, &mut rng)
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "CvPlan(backend={:?}, cutoff={:?}, max_bond={:?}, window_width={:?}, reason={:?})",
            self.inner.backend.as_str(),
            self.inner.cutoff,
            self.inner.max_bond,
            self.inner.window_width,
            self.inner.reason
        )
    }
}

/// Choose the fastest appropriate CV backend for `circuit` (always overridable
/// via `prefer_backend`).
#[pyfunction]
#[pyo3(signature = (circuit, cutoff=None, max_bond=64, tolerance=1e-6, sampling=false, prefer_backend=None))]
fn plan_circuit(
    circuit: PyRef<'_, PyModeCircuit>,
    cutoff: Option<usize>,
    max_bond: usize,
    tolerance: f64,
    sampling: bool,
    prefer_backend: Option<&str>,
) -> PyResult<PyCvPlan> {
    let opts = parse_plan_options(cutoff, max_bond, tolerance, sampling, prefer_backend)?;
    Ok(PyCvPlan {
        inner: rust_plan_circuit(&circuit.inner, &opts),
    })
}

/// Automatically plan and execute a measurement-free `ModeCircuit`, returning
/// the simulated CV state object (`GaussianState`, `GaussianMixture`,
/// `FixedNFockState`, `FockState`, `FockDensityMatrix`, or `BosonicMps`).
#[pyfunction]
#[pyo3(signature = (circuit, *, cutoff=None, max_bond=64, tolerance=1e-6, prefer_backend=None, seed=None))]
fn run_cv(
    py: Python<'_>,
    circuit: PyRef<'_, PyModeCircuit>,
    cutoff: Option<usize>,
    max_bond: usize,
    tolerance: f64,
    prefer_backend: Option<&str>,
    seed: Option<u64>,
) -> PyResult<Py<PyAny>> {
    let opts = parse_plan_options(cutoff, max_bond, tolerance, false, prefer_backend)?;
    let circ = &circuit.inner;
    let state = py.detach(|| rust_run_cv(circ, &opts)).map_err(to_py_err)?;
    if cutoff.is_none() {
        warn_cv_state_if_auto_truncated(py, "run_cv", &state, tolerance)?;
    }
    wrap_cv_state(py, state, seed)
}

/// Automatically plan and sample `shots` trajectories from a `ModeCircuit`,
/// returning shape `(shots, n_results)`.
#[pyfunction]
#[pyo3(signature = (circuit, shots, *, cutoff=None, max_bond=64, tolerance=1e-6, prefer_backend=None, seed=None))]
#[allow(clippy::too_many_arguments)]
fn sample_cv<'py>(
    py: Python<'py>,
    circuit: PyRef<'_, PyModeCircuit>,
    shots: usize,
    cutoff: Option<usize>,
    max_bond: usize,
    tolerance: f64,
    prefer_backend: Option<&str>,
    seed: Option<u64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let opts = parse_plan_options(cutoff, max_bond, tolerance, true, prefer_backend)?;
    let circ = &circuit.inner;
    let mut rng = rng_from_seed(seed);
    sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
        rust_sample_cv(circ, shots, &opts, &mut rng)
    })
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCvPlan>()?;
    m.add_function(wrap_pyfunction!(plan_circuit, m)?)?;
    m.add_function(wrap_pyfunction!(run_cv, m)?)?;
    m.add_function(wrap_pyfunction!(sample_cv, m)?)?;
    Ok(())
}
