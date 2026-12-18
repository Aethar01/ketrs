//! Fock-space CV simulator bindings: `FixedNFockState`, `FockState`,
//! `FockDensityMatrix`, and (with `gpu` feature) `GpuFockState`.

use super::circuit::{PyCvChannel, PyModeCircuit};
use super::{Matrix2C, run_circuit_in_place, sample_rows_to_pyarray2, warn_if_auto_truncated};
use crate::{rng_from_seed, to_py_err};
use ketrs::Complex64 as C64;
#[cfg(feature = "gpu")]
use ketrs::cv::GpuFockState;
use ketrs::cv::{FixedNFockState, FockDensityMatrix, FockState, estimate_cutoff};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::rngs::StdRng;

/// Exact photon-number-conserving (fixed-N) Fock-space simulator in the
/// `C(m + N - 1, N)` basis.
#[pyclass(name = "FixedNFockState", module = "ketrs.cv")]
pub(crate) struct PyFixedNFockState {
    pub(super) inner: FixedNFockState,
    pub(super) rng: StdRng,
}

cv_pymethods! {
    impl PyFixedNFockState {
        /// Dimension `C(m + N - 1, N)` of the `m`-mode `N`-photon subspace.
        #[staticmethod]
        fn basis_dim(n_modes: usize, n_photons: usize) -> usize {
            FixedNFockState::basis_dim(n_modes, n_photons)
        }

        /// Construct the single Fock basis state `|pattern[0], …, pattern[m−1]⟩`.
        #[staticmethod]
        #[pyo3(signature = (pattern, seed=None))]
        fn from_fock(py: Python<'_>, pattern: Vec<usize>, seed: Option<u64>) -> PyResult<Self> {
            let inner = py
                .detach(|| FixedNFockState::from_fock(&pattern))
                .map_err(to_py_err)?;
            Ok(PyFixedNFockState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Compute `U |input⟩` for an `m × m` passive unitary `U` via the recursive
        /// cache-optimal SLOS pass.
        #[staticmethod]
        #[pyo3(signature = (input, unitary, seed=None))]
        fn from_passive_unitary(
            py: Python<'_>,
            input: Vec<usize>,
            unitary: Matrix2C<'_>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let (u, m) = unitary.as_square_slice()?;
            if m != input.len() {
                return Err(PyValueError::new_err(format!(
                    "input has {} modes, got a {m}×{m} unitary",
                    input.len()
                )));
            }
            let u: &[C64] = &u;
            let inner = py
                .detach(|| FixedNFockState::from_passive_unitary(&input, u))
                .map_err(to_py_err)?;
            Ok(PyFixedNFockState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Run a bound, measurement-free photon-number-conserving `ModeCircuit`.
        #[staticmethod]
        #[pyo3(signature = (circuit, seed=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyModeCircuit>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let circ = &circuit.inner;
            let inner = py
                .detach(|| FixedNFockState::from_circuit(circ))
                .map_err(to_py_err)?;
            Ok(PyFixedNFockState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Apply `circuit`'s operations to this state in place. Returns `None` if
        /// measurement-free, or a 1-D `float64` array of measurement results.
        fn run<'py>(
            &mut self,
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
        ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
            let circ = &circuit.inner;
            let Self { inner, rng } = self;
            run_circuit_in_place(py, circ.n_results(), || inner.apply_circuit(circ, rng))
        }

        /// Run one shot of a bound photon-number-conserving circuit from its
        /// `set_input` states with PNR / threshold measurements and feed-forward.
        #[staticmethod]
        #[pyo3(signature = (circuit, seed=None))]
        fn run_trajectory<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            seed: Option<u64>,
        ) -> PyResult<(Self, Bound<'py, PyArray1<f64>>)> {
            let circ = &circuit.inner;
            let mut rng = rng_from_seed(seed);
            let (inner, results) = py
                .detach(|| FixedNFockState::run(circ, &mut rng))
                .map_err(to_py_err)?;
            Ok((
                PyFixedNFockState { inner, rng },
                PyArray1::from_vec(py, results),
            ))
        }

        /// Sample `shots` independent measurement outcomes, shape `(shots, n_results)`.
        #[staticmethod]
        #[pyo3(signature = (circuit, shots, seed=None))]
        fn sample_circuit<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            shots: usize,
            seed: Option<u64>,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let circ = &circuit.inner;
            let mut rng = rng_from_seed(seed);
            sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
                FixedNFockState::sample(circ, shots, &mut rng)
            })
        }

        #[getter]
        fn n_modes(&self) -> usize {
            self.inner.n_modes()
        }

        #[getter]
        fn n_photons(&self) -> usize {
            self.inner.n_photons()
        }

        #[getter]
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<C64>> {
            PyArray1::from_slice(py, self.inner.amplitudes())
        }

        fn basis(&self, py: Python<'_>) -> Vec<Vec<usize>> {
            py.detach(|| self.inner.basis())
        }

        fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            let probs = py.detach(|| self.inner.probabilities());
            PyArray1::from_vec(py, probs)
        }

        fn amplitude(&self, pattern: Vec<usize>) -> PyResult<C64> {
            self.inner.amplitude(&pattern).map_err(to_py_err)
        }

        fn probability(&self, pattern: Vec<usize>) -> PyResult<f64> {
            self.inner.probability(&pattern).map_err(to_py_err)
        }

        fn mean_photons(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_photons(mode))
                .map_err(to_py_err)
        }

        fn measure_photons(&mut self, py: Python<'_>, mode: usize) -> PyResult<usize> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_photons(mode, rng))
                .map_err(to_py_err)
        }

        fn measure_threshold(&mut self, py: Python<'_>, mode: usize) -> PyResult<bool> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_threshold(mode, rng))
                .map_err(to_py_err)
        }

        fn __repr__(&self) -> String {
            format!(
                "FixedNFockState(n_modes={}, n_photons={}, dim={})",
                self.inner.n_modes(),
                self.inner.n_photons(),
                self.inner.dim()
            )
        }
    }
    detached_gates: {
        rotation(phi: f64, mode: usize);
        kerr(kappa: f64, mode: usize);
        cross_kerr(kappa: f64, a: usize, b: usize);
        beam_splitter(theta: f64, phi: f64, a: usize, b: usize);
    }
    passive_detached: fn passive;
}

/// Universal cutoff Fock-space statevector (`cutoff^n_modes` amplitudes).
#[pyclass(name = "FockState", module = "ketrs.cv")]
pub(crate) struct PyFockState {
    pub(super) inner: FockState,
    pub(super) rng: StdRng,
}

cv_pymethods! {
    impl PyFockState {
        #[new]
        #[pyo3(signature = (n_modes, cutoff, seed=None))]
        fn new(py: Python<'_>, n_modes: usize, cutoff: usize, seed: Option<u64>) -> PyResult<Self> {
            let inner = py
                .detach(|| FockState::vacuum(n_modes, cutoff))
                .map_err(to_py_err)?;
            Ok(PyFockState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None, seed=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyModeCircuit>,
            cutoff: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let circ = &circuit.inner;
            let auto = cutoff.is_none();
            let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
            let inner = py
                .detach(|| FockState::from_circuit(circ, cutoff))
                .map_err(to_py_err)?;
            if auto {
                let err = py.detach(|| inner.truncation_error());
                warn_if_auto_truncated(py, "FockState.from_circuit", cutoff, err, 1e-6)?;
            }
            Ok(PyFockState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Apply `circuit`'s operations to this state in place. Returns `None` if
        /// measurement-free, or a 1-D `float64` array of measurement results.
        fn run<'py>(
            &mut self,
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
        ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
            let circ = &circuit.inner;
            let Self { inner, rng } = self;
            run_circuit_in_place(py, circ.n_results(), || inner.apply_circuit(circ, rng))
        }

        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None, seed=None))]
        fn run_trajectory<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            cutoff: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<(Self, Bound<'py, PyArray1<f64>>)> {
            let circ = &circuit.inner;
            let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
            let mut rng = rng_from_seed(seed);
            let (inner, results) = py
                .detach(|| FockState::run(circ, cutoff, &mut rng))
                .map_err(to_py_err)?;
            Ok((PyFockState { inner, rng }, PyArray1::from_vec(py, results)))
        }

        #[staticmethod]
        #[pyo3(signature = (circuit, shots, cutoff=None, seed=None))]
        fn sample_circuit<'py>(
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
                FockState::sample(circ, cutoff, shots, &mut rng)
            })
        }

        #[getter]
        fn n_modes(&self) -> usize {
            self.inner.n_modes()
        }

        #[getter]
        fn cutoff(&self) -> usize {
            self.inner.cutoff()
        }

        fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<C64>> {
            PyArray1::from_slice(py, self.inner.amplitudes())
        }

        fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            let probs = py.detach(|| self.inner.probabilities());
            PyArray1::from_vec(py, probs)
        }

        fn amplitude(&self, pattern: Vec<usize>) -> PyResult<C64> {
            self.inner.amplitude(&pattern).map_err(to_py_err)
        }

        fn probability(&self, pattern: Vec<usize>) -> PyResult<f64> {
            self.inner.probability(&pattern).map_err(to_py_err)
        }

        fn norm_sqr(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.norm_sqr())
        }

        #[getter]
        fn truncation_error(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.truncation_error())
        }

        fn boundary_weight(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.boundary_weight())
        }

        fn mean_photons(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_photons(mode))
                .map_err(to_py_err)
        }

        fn mean_x(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_x(mode)).map_err(to_py_err)
        }

        fn mean_p(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_p(mode)).map_err(to_py_err)
        }

        /// Apply one stochastic quantum-trajectory jump of `channel` on `mode`.
        fn apply_channel<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
            channel: PyCvChannel,
            mode: usize,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let Self { inner, rng } = &mut *slf;
            py.detach(|| inner.apply_channel(&channel.inner, mode, rng))
                .map_err(to_py_err)?;
            Ok(slf)
        }

        fn measure_photons(&mut self, py: Python<'_>, mode: usize) -> PyResult<usize> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_photons(mode, rng))
                .map_err(to_py_err)
        }

        fn measure_threshold(&mut self, py: Python<'_>, mode: usize) -> PyResult<bool> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_threshold(mode, rng))
                .map_err(to_py_err)
        }

        fn measure_homodyne(&mut self, py: Python<'_>, phi: f64, mode: usize) -> PyResult<f64> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_homodyne(mode, phi, rng))
                .map_err(to_py_err)
        }

        fn measure_heterodyne(&mut self, py: Python<'_>, mode: usize) -> PyResult<(f64, f64)> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_heterodyne(mode, rng))
                .map_err(to_py_err)
        }

        fn __repr__(&self) -> String {
            format!(
                "FockState(n_modes={}, cutoff={})",
                self.inner.n_modes(),
                self.inner.cutoff()
            )
        }
    }
    detached_gates: {
        rotation(phi: f64, mode: usize);
        displace(r: f64, phi: f64, mode: usize);
        squeeze(r: f64, phi: f64, mode: usize);
        quadratic_phase(s: f64, mode: usize);
        cubic_phase(gamma: f64, mode: usize);
        kerr(kappa: f64, mode: usize);
        beam_splitter(theta: f64, phi: f64, a: usize, b: usize);
        two_mode_squeeze(r: f64, phi: f64, a: usize, b: usize);
        cx(s: f64, a: usize, b: usize);
        cz(s: f64, a: usize, b: usize);
        cross_kerr(kappa: f64, a: usize, b: usize);
    }
    passive_detached: fn passive;
}

/// Mixed-state cutoff Fock density matrix (`cutoff^m × cutoff^m`).
#[pyclass(name = "FockDensityMatrix", module = "ketrs.cv")]
pub(crate) struct PyFockDensityMatrix {
    pub(super) inner: FockDensityMatrix,
}

#[pymethods]
impl PyFockDensityMatrix {
    #[new]
    fn new(py: Python<'_>, n_modes: usize, cutoff: usize) -> PyResult<Self> {
        let inner = py
            .detach(|| FockDensityMatrix::vacuum(n_modes, cutoff))
            .map_err(to_py_err)?;
        Ok(PyFockDensityMatrix { inner })
    }

    #[staticmethod]
    fn from_state(py: Python<'_>, state: PyRef<'_, PyFockState>) -> Self {
        let s = &state.inner;
        let inner = py.detach(|| FockDensityMatrix::from_state(s));
        PyFockDensityMatrix { inner }
    }

    #[staticmethod]
    #[pyo3(signature = (circuit, cutoff=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyModeCircuit>,
        cutoff: Option<usize>,
    ) -> PyResult<Self> {
        let circ = &circuit.inner;
        let auto = cutoff.is_none();
        let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
        let inner = py
            .detach(|| FockDensityMatrix::from_circuit(circ, cutoff))
            .map_err(to_py_err)?;
        if auto {
            let err = (1.0 - py.detach(|| inner.trace())).max(0.0);
            warn_if_auto_truncated(py, "FockDensityMatrix.from_circuit", cutoff, err, 1e-6)?;
        }
        Ok(PyFockDensityMatrix { inner })
    }

    /// Apply a bound, measurement-free `ModeCircuit` to this density matrix in place.
    fn run(&mut self, py: Python<'_>, circuit: PyRef<'_, PyModeCircuit>) -> PyResult<()> {
        let (dm, circ) = (&mut self.inner, &circuit.inner);
        py.detach(|| dm.apply_circuit(circ)).map_err(to_py_err)
    }

    #[getter]
    fn n_modes(&self) -> usize {
        self.inner.n_modes()
    }

    #[getter]
    fn cutoff(&self) -> usize {
        self.inner.cutoff()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    /// Return the density matrix as a 2-D complex NumPy array.
    fn to_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<C64>>> {
        let dim = self.inner.dim();
        PyArray1::from_slice(py, self.inner.matrix()).reshape([dim, dim])
    }

    fn trace(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.trace())
    }

    #[getter]
    fn truncation_error(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.truncation_error())
    }

    fn purity(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.purity())
    }

    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let probs = py.detach(|| self.inner.probabilities());
        PyArray1::from_vec(py, probs)
    }

    fn probability(&self, pattern: Vec<usize>) -> PyResult<f64> {
        self.inner.probability(&pattern).map_err(to_py_err)
    }

    fn mean_photons(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
        py.detach(|| self.inner.mean_photons(mode))
            .map_err(to_py_err)
    }

    fn mean_x(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
        py.detach(|| self.inner.mean_x(mode)).map_err(to_py_err)
    }

    fn mean_p(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
        py.detach(|| self.inner.mean_p(mode)).map_err(to_py_err)
    }

    fn apply_channel<'py>(
        mut slf: PyRefMut<'py, Self>,
        py: Python<'py>,
        channel: PyCvChannel,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let inner = &mut slf.inner;
        py.detach(|| inner.apply_channel(&channel.inner, mode))
            .map_err(to_py_err)?;
        Ok(slf)
    }

    fn __repr__(&self) -> String {
        format!(
            "FockDensityMatrix(n_modes={}, cutoff={}, dim={})",
            self.inner.n_modes(),
            self.inner.cutoff(),
            self.inner.dim()
        )
    }
}

/// Cutoff Fock statevector resident in Vulkan GPU VRAM (double precision).
#[cfg(feature = "gpu")]
#[pyclass(name = "GpuFockState", module = "ketrs.cv", unsendable)]
pub(crate) struct PyGpuFockState {
    pub(super) inner: GpuFockState,
}

#[cfg(feature = "gpu")]
cv_pymethods! {
    impl PyGpuFockState {
        /// Vacuum state `|0…0⟩` on `n_modes` modes with Fock cutoff `cutoff` in GPU VRAM.
        #[new]
        fn new(py: Python<'_>, n_modes: usize, cutoff: usize) -> PyResult<Self> {
            let ctx = py.detach(crate::gpu::context)?;
            let inner = py
                .detach(|| GpuFockState::vacuum(&ctx, n_modes, cutoff))
                .map_err(to_py_err)?;
            Ok(PyGpuFockState { inner })
        }

        /// Run a bound, measurement-free `ModeCircuit` completely on the GPU in one batch.
        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyModeCircuit>,
            cutoff: Option<usize>,
        ) -> PyResult<Self> {
            let ctx = py.detach(crate::gpu::context)?;
            let circ = &circuit.inner;
            let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
            let inner = py
                .detach(|| GpuFockState::from_circuit(&ctx, circ, cutoff))
                .map_err(to_py_err)?;
            Ok(PyGpuFockState { inner })
        }

        /// Apply a bound, measurement-free `ModeCircuit` to this VRAM state in one batch.
        fn run(&mut self, py: Python<'_>, circuit: PyRef<'_, PyModeCircuit>) -> PyResult<()> {
            let circ = &circuit.inner;
            let inner = &mut self.inner;
            py.detach(|| inner.run(circ)).map_err(to_py_err)
        }

        #[getter]
        fn n_modes(&self) -> usize {
            self.inner.n_modes()
        }

        #[getter]
        fn cutoff(&self) -> usize {
            self.inner.cutoff()
        }

        fn amplitudes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<C64>>> {
            let v = py.detach(|| self.inner.amplitudes()).map_err(to_py_err)?;
            Ok(PyArray1::from_vec(py, v))
        }

        fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
            let v = py
                .detach(|| self.inner.probabilities())
                .map_err(to_py_err)?;
            Ok(PyArray1::from_vec(py, v))
        }

        fn norm_sqr(&self, py: Python<'_>) -> PyResult<f64> {
            py.detach(|| self.inner.norm_sqr()).map_err(to_py_err)
        }

        #[getter]
        fn truncation_error(&self, py: Python<'_>) -> PyResult<f64> {
            py.detach(|| self.inner.truncation_error())
                .map_err(to_py_err)
        }

        fn mean_photons(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_photons(mode))
                .map_err(to_py_err)
        }

        fn __repr__(&self) -> String {
            format!(
                "GpuFockState(n_modes={}, cutoff={})",
                self.inner.n_modes(),
                self.inner.cutoff()
            )
        }
    }
    detached_gates: {
        rotation(phi: f64, mode: usize);
        displace(r: f64, phi: f64, mode: usize);
        squeeze(r: f64, phi: f64, mode: usize);
        quadratic_phase(s: f64, mode: usize);
        cubic_phase(gamma: f64, mode: usize);
        kerr(kappa: f64, mode: usize);
        beam_splitter(theta: f64, phi: f64, a: usize, b: usize);
        two_mode_squeeze(r: f64, phi: f64, a: usize, b: usize);
        cx(s: f64, a: usize, b: usize);
        cz(s: f64, a: usize, b: usize);
        cross_kerr(kappa: f64, a: usize, b: usize);
    }
    passive_detached: fn passive;
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFixedNFockState>()?;
    m.add_class::<PyFockState>()?;
    m.add_class::<PyFockDensityMatrix>()?;
    #[cfg(feature = "gpu")]
    m.add_class::<PyGpuFockState>()?;
    Ok(())
}
