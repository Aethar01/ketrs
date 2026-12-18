//! Gaussian state and linear-combination-of-Gaussians (LCG) bindings:
//! `GaussianState` and `GaussianMixture`.

use super::circuit::{PyCvChannel, PyModeCircuit};
use super::{Matrix2F, run_circuit_in_place, sample_rows_to_pyarray2};
use crate::{rng_from_seed, to_py_err};
use ketrs::cv::{
    GaussianMixture, GaussianState, MixtureOptions, sample_gbs_pnr as rust_sample_gbs_pnr,
    sample_gbs_threshold as rust_sample_gbs_threshold,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::rngs::StdRng;

/// Exact Gaussian state simulator in the quadrature covariance representation
/// (`xxpp` ordering, `ħ = 2`).
#[pyclass(name = "GaussianState", module = "ketrs.cv")]
pub(crate) struct PyGaussianState {
    pub(super) inner: GaussianState,
    pub(super) rng: StdRng,
}

cv_pymethods! {
    impl PyGaussianState {
        /// Vacuum state `|0…0⟩` on `n_modes` modes.
        #[new]
        #[pyo3(signature = (n_modes, seed=None))]
        fn new(n_modes: usize, seed: Option<u64>) -> Self {
            PyGaussianState {
                inner: GaussianState::vacuum(n_modes),
                rng: rng_from_seed(seed),
            }
        }

        /// Construct from `xxpp` quadrature `means` (length `2m`) and symmetric
        /// covariance matrix `cov` (`2m × 2m`, `ħ = 2`).
        #[staticmethod]
        #[pyo3(signature = (means, cov, seed=None))]
        fn from_moments(
            py: Python<'_>,
            means: Vec<f64>,
            cov: Matrix2F<'_>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let (cov_vec, _) = cov.to_square_vec()?;
            let inner = py
                .detach(|| GaussianState::from_moments(means, cov_vec))
                .map_err(to_py_err)?;
            Ok(PyGaussianState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Run a bound, measurement-free Gaussian `ModeCircuit`.
        #[staticmethod]
        #[pyo3(signature = (circuit, seed=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyModeCircuit>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let circ = &circuit.inner;
            let inner = py
                .detach(|| GaussianState::from_circuit(circ))
                .map_err(to_py_err)?;
            Ok(PyGaussianState {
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

        /// Run one shot of a bound Gaussian `ModeCircuit` from its `set_input`
        /// states (with homodyne/heterodyne measurements and feed-forward),
        /// returning `(state, results)`.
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
                .detach(|| GaussianState::run(circ, &mut rng))
                .map_err(to_py_err)?;
            Ok((
                PyGaussianState { inner, rng },
                PyArray1::from_vec(py, results),
            ))
        }

        /// Sample `shots` independent measurement trajectories from a bound
        /// Gaussian `ModeCircuit`, returning an array of shape `(shots, n_results)`.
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
                GaussianState::sample(circ, shots, &mut rng)
            })
        }

        #[getter]
        fn n_modes(&self) -> usize {
            self.inner.n_modes()
        }

        /// Quadrature mean vector `(x_0, …, x_{m−1}, p_0, …, p_{m−1})`.
        fn means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            PyArray1::from_slice(py, self.inner.means())
        }

        /// `2m × 2m` symmetric covariance matrix in `xxpp` ordering.
        fn cov<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let dim = 2 * self.inner.n_modes();
            PyArray1::from_slice(py, self.inner.cov()).reshape([dim, dim])
        }

        /// `⟨x̂⟩` on `mode`.
        fn mean_x(&self, mode: usize) -> PyResult<f64> {
            if mode >= self.inner.n_modes() {
                return Err(PyValueError::new_err("mode out of range"));
            }
            Ok(self.inner.mean_x(mode))
        }

        /// `⟨p̂⟩` on `mode`.
        fn mean_p(&self, mode: usize) -> PyResult<f64> {
            if mode >= self.inner.n_modes() {
                return Err(PyValueError::new_err("mode out of range"));
            }
            Ok(self.inner.mean_p(mode))
        }

        /// Mean photon number `⟨n̂⟩` on `mode`.
        fn mean_photons(&self, mode: usize) -> PyResult<f64> {
            if mode >= self.inner.n_modes() {
                return Err(PyValueError::new_err("mode out of range"));
            }
            Ok(self.inner.mean_photons(mode))
        }

        /// State purity `Tr(ρ²) = 1 / √det(V)`.
        fn purity(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.purity())
        }

        /// Marginal Gaussian state on `modes`.
        fn reduced(&self, modes: Vec<usize>) -> PyResult<Self> {
            Ok(PyGaussianState {
                inner: self.inner.reduced(&modes).map_err(to_py_err)?,
                rng: rng_from_seed(None),
            })
        }

        /// Wigner function `W(x, p)` at phase-space coordinates `(x, p)`.
        fn wigner(&self, py: Python<'_>, x: Vec<f64>, p: Vec<f64>) -> PyResult<f64> {
            py.detach(|| self.inner.wigner(&x, &p)).map_err(to_py_err)
        }

        /// Probability of observing vacuum on all modes.
        fn vacuum_probability(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.vacuum_probability())
        }

        /// Exact photon-number probability `P(n_0, …, n_{m−1})` via loop hafnians.
        fn fock_probability(&self, py: Python<'_>, pattern: Vec<usize>) -> PyResult<f64> {
            let inner = &self.inner;
            py.detach(|| inner.fock_probability(&pattern))
                .map_err(to_py_err)
        }

        /// Exact threshold-detector probability `P(clicks)` via recursive Cholesky.
        fn threshold_probability(&self, py: Python<'_>, clicks: Vec<bool>) -> PyResult<f64> {
            let inner = &self.inner;
            py.detach(|| inner.threshold_probability(&clicks))
                .map_err(to_py_err)
        }

        /// Apply a `2k × 2k` real symplectic matrix on `modes` (`xxpp` ordering) in place.
        fn symplectic<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
            modes: Vec<usize>,
            matrix: Matrix2F<'_>,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let (mat, d) = matrix.as_square_slice()?;
            if d != 2 * modes.len() {
                return Err(PyValueError::new_err(format!(
                    "symplectic block on {} modes expects a {1}×{1} matrix, got {d}×{d}",
                    modes.len(),
                    2 * modes.len()
                )));
            }
            let mat_slice: &[f64] = &mat;
            let inner = &mut slf.inner;
            py.detach(|| inner.apply_symplectic(&modes, mat_slice))
                .map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply a pure-loss channel with energy transmissivity `eta ∈ [0, 1]` on `mode`.
        fn loss(mut slf: PyRefMut<'_, Self>, mode: usize, eta: f64) -> PyResult<PyRefMut<'_, Self>> {
            slf.inner.apply_loss(mode, eta).map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply a thermal-loss channel on `mode`.
        fn thermal_loss(
            mut slf: PyRefMut<'_, Self>,
            mode: usize,
            eta: f64,
            mean_photons: f64,
        ) -> PyResult<PyRefMut<'_, Self>> {
            slf.inner
                .apply_thermal_loss(mode, eta, mean_photons)
                .map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply isotropic Gaussian additive noise (`V → V + variance · I₂`) on `mode`.
        fn additive_noise(
            mut slf: PyRefMut<'_, Self>,
            mode: usize,
            variance: f64,
        ) -> PyResult<PyRefMut<'_, Self>> {
            slf.inner
                .apply_additive_noise(mode, variance)
                .map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply a Gaussian `CvChannel` on `mode`.
        fn apply_channel(
            mut slf: PyRefMut<'_, Self>,
            channel: PyCvChannel,
            mode: usize,
        ) -> PyResult<PyRefMut<'_, Self>> {
            slf.inner
                .apply_channel(&channel.inner, mode)
                .map_err(to_py_err)?;
            Ok(slf)
        }

        /// Destructive homodyne measurement of `x̂ cos φ + p̂ sin φ` on `mode`.
        fn measure_homodyne(&mut self, phi: f64, mode: usize) -> PyResult<f64> {
            self.inner
                .measure_homodyne(mode, phi, &mut self.rng)
                .map_err(to_py_err)
        }

        /// Postselect homodyne measurement on `mode` onto `outcome`, returning its density.
        fn postselect_homodyne(&mut self, phi: f64, outcome: f64, mode: usize) -> PyResult<f64> {
            self.inner
                .postselect_homodyne(mode, phi, outcome)
                .map_err(to_py_err)
        }

        /// Destructive heterodyne measurement on `mode`, returning `(Re α, Im α)`.
        fn measure_heterodyne(&mut self, mode: usize) -> PyResult<(f64, f64)> {
            self.inner
                .measure_heterodyne(mode, &mut self.rng)
                .map_err(to_py_err)
        }

        /// Postselect heterodyne measurement on `mode` onto `(re, im)`, returning its density.
        fn postselect_heterodyne(&mut self, re: f64, im: f64, mode: usize) -> PyResult<f64> {
            self.inner
                .postselect_heterodyne(mode, re, im)
                .map_err(to_py_err)
        }

        /// Draw `shots` exact photon-number-resolving (PNR) GBS samples, shape `(shots, n_modes)`.
        #[pyo3(signature = (shots, max_photons=None))]
        fn sample_pnr<'py>(
            &mut self,
            py: Python<'py>,
            shots: usize,
            max_photons: Option<usize>,
        ) -> PyResult<Bound<'py, PyArray2<usize>>> {
            let Self { inner, rng } = self;
            let m = inner.n_modes();
            sample_rows_to_pyarray2(py, shots, m, || {
                rust_sample_gbs_pnr(inner, max_photons, shots, rng)
            })
        }

        /// Draw `shots` exact threshold-detector GBS click patterns, shape `(shots, n_modes)`.
        fn sample_threshold<'py>(
            &mut self,
            py: Python<'py>,
            shots: usize,
        ) -> PyResult<Bound<'py, PyArray2<bool>>> {
            let Self { inner, rng } = self;
            let m = inner.n_modes();
            sample_rows_to_pyarray2(py, shots, m, || rust_sample_gbs_threshold(inner, shots, rng))
        }

        fn __repr__(&self) -> String {
            format!("GaussianState(n_modes={})", self.inner.n_modes())
        }
    }
    sync_gates: {
        /// Apply rotation `R(φ)` in place.
        rotation(phi: f64, mode: usize);
        /// Apply displacement `D(r e^{iφ})` in place.
        displace(r: f64, phi: f64, mode: usize);
        /// Apply squeezing `S(r e^{iφ})` in place.
        squeeze(r: f64, phi: f64, mode: usize);
        /// Apply quadratic phase `P(s)` in place.
        quadratic_phase(s: f64, mode: usize);
        /// Apply beam splitter `BS(θ, φ)` on `(a, b)` in place.
        beam_splitter(theta: f64, phi: f64, a: usize, b: usize);
        /// Apply two-mode squeezing `S₂(r e^{iφ})` on `(a, b)` in place.
        two_mode_squeeze(r: f64, phi: f64, a: usize, b: usize);
        /// Apply `CX(s)` on `(a, b)` in place.
        cx(s: f64, a: usize, b: usize);
        /// Apply `CZ(s)` on `(a, b)` in place.
        cz(s: f64, a: usize, b: usize);
    }
    passive_detached:
        /// Apply passive linear-optics unitary `U` on `modes` in place.
        fn passive;
}

/// Linear-combination-of-Gaussians (Bourassa et al. 2021) simulator for
/// Gaussian circuits on cat, GKP, Fock, and Gaussian inputs.
#[pyclass(name = "GaussianMixture", module = "ketrs.cv")]
pub(crate) struct PyGaussianMixture {
    pub(super) inner: GaussianMixture,
    pub(super) rng: StdRng,
}

fn make_mixture_options(prune_tol: f64, merge_tol: f64, fock_step: f64) -> MixtureOptions {
    MixtureOptions {
        prune_tol,
        merge_tol,
        fock_step,
    }
}

cv_pymethods! {
    impl PyGaussianMixture {
        /// Vacuum state `|0…0⟩` on `n_modes` modes.
        #[new]
        #[pyo3(signature = (n_modes, prune_tol=1e-6, merge_tol=1e-9, fock_step=1e-3, seed=None))]
        fn new(
            n_modes: usize,
            prune_tol: f64,
            merge_tol: f64,
            fock_step: f64,
            seed: Option<u64>,
        ) -> Self {
            PyGaussianMixture {
                inner: GaussianMixture::vacuum(
                    n_modes,
                    make_mixture_options(prune_tol, merge_tol, fock_step),
                ),
                rng: rng_from_seed(seed),
            }
        }

        /// Run a bound, measurement-free Gaussian `ModeCircuit` on cat, GKP, Fock,
        /// or Gaussian inputs.
        #[staticmethod]
        #[pyo3(signature = (circuit, prune_tol=1e-6, merge_tol=1e-9, fock_step=1e-3, seed=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyModeCircuit>,
            prune_tol: f64,
            merge_tol: f64,
            fock_step: f64,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let circ = &circuit.inner;
            let opts = make_mixture_options(prune_tol, merge_tol, fock_step);
            let inner = py
                .detach(|| GaussianMixture::from_circuit(circ, opts))
                .map_err(to_py_err)?;
            Ok(PyGaussianMixture {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Apply `circuit`'s operations to this mixture in place. Returns `None` if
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

        /// Run one shot of a bound Gaussian `ModeCircuit` from its `set_input`
        /// states (with homodyne/heterodyne measurements and feed-forward),
        /// returning `(state, results)`.
        #[staticmethod]
        #[pyo3(signature = (circuit, prune_tol=1e-6, merge_tol=1e-9, fock_step=1e-3, seed=None))]
        fn run_trajectory<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            prune_tol: f64,
            merge_tol: f64,
            fock_step: f64,
            seed: Option<u64>,
        ) -> PyResult<(Self, Bound<'py, PyArray1<f64>>)> {
            let circ = &circuit.inner;
            let opts = make_mixture_options(prune_tol, merge_tol, fock_step);
            let mut rng = rng_from_seed(seed);
            let (inner, results) = py
                .detach(|| GaussianMixture::run(circ, opts, &mut rng))
                .map_err(to_py_err)?;
            Ok((
                PyGaussianMixture { inner, rng },
                PyArray1::from_vec(py, results),
            ))
        }

        /// Sample `shots` independent measurement trajectories from a bound
        /// Gaussian `ModeCircuit`, returning shape `(shots, n_results)`.
        #[staticmethod]
        #[pyo3(signature = (circuit, shots, prune_tol=1e-6, merge_tol=1e-9, fock_step=1e-3, seed=None))]
        fn sample_circuit<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            shots: usize,
            prune_tol: f64,
            merge_tol: f64,
            fock_step: f64,
            seed: Option<u64>,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let circ = &circuit.inner;
            let opts = make_mixture_options(prune_tol, merge_tol, fock_step);
            let mut rng = rng_from_seed(seed);
            sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
                GaussianMixture::sample(circ, opts, shots, &mut rng)
            })
        }

        #[getter]
        fn n_modes(&self) -> usize {
            self.inner.n_modes()
        }

        #[getter]
        fn n_terms(&self) -> usize {
            self.inner.n_terms()
        }

        #[getter]
        fn error_bound(&self) -> f64 {
            self.inner.error_bound()
        }

        /// Evaluate the Wigner function `W(x, p)`.
        fn wigner(&self, py: Python<'_>, x: Vec<f64>, p: Vec<f64>) -> PyResult<f64> {
            py.detach(|| self.inner.wigner(&x, &p)).map_err(to_py_err)
        }

        /// Marginal homodyne probability density `p(q)` of `x̂_mode cos φ + p̂_mode sin φ`.
        fn homodyne_pdf(&self, py: Python<'_>, phi: f64, q: f64, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.homodyne_pdf(mode, phi, q))
                .map_err(to_py_err)
        }

        fn mean_x(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_x(mode)).map_err(to_py_err)
        }

        fn mean_p(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_p(mode)).map_err(to_py_err)
        }

        fn mean_photons(&self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            py.detach(|| self.inner.mean_photons(mode))
                .map_err(to_py_err)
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

        fn measure_homodyne(&mut self, py: Python<'_>, phi: f64, mode: usize) -> PyResult<f64> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_homodyne(mode, phi, rng))
                .map_err(to_py_err)
        }

        fn postselect_homodyne(
            &mut self,
            py: Python<'_>,
            phi: f64,
            outcome: f64,
            mode: usize,
        ) -> PyResult<f64> {
            let inner = &mut self.inner;
            py.detach(|| inner.postselect_homodyne(mode, phi, outcome))
                .map_err(to_py_err)
        }

        fn measure_heterodyne(&mut self, py: Python<'_>, mode: usize) -> PyResult<(f64, f64)> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_heterodyne(mode, rng))
                .map_err(to_py_err)
        }

        fn postselect_heterodyne(
            &mut self,
            py: Python<'_>,
            re: f64,
            im: f64,
            mode: usize,
        ) -> PyResult<f64> {
            let inner = &mut self.inner;
            py.detach(|| inner.postselect_heterodyne(mode, re, im))
                .map_err(to_py_err)
        }

        fn __repr__(&self) -> String {
            format!(
                "GaussianMixture(n_modes={}, n_terms={}, error_bound={:.2e})",
                self.inner.n_modes(),
                self.inner.n_terms(),
                self.inner.error_bound()
            )
        }
    }
    detached_gates: {
        rotation(phi: f64, mode: usize);
        displace(r: f64, phi: f64, mode: usize);
        squeeze(r: f64, phi: f64, mode: usize);
        quadratic_phase(s: f64, mode: usize);
        beam_splitter(theta: f64, phi: f64, a: usize, b: usize);
        two_mode_squeeze(r: f64, phi: f64, a: usize, b: usize);
        cx(s: f64, a: usize, b: usize);
        cz(s: f64, a: usize, b: usize);
    }
    passive_detached: fn passive;
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGaussianState>()?;
    m.add_class::<PyGaussianMixture>()?;
    Ok(())
}
