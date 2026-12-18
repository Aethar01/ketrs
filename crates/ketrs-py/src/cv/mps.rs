//! Bosonic Matrix Product State (`BosonicMps`) Python bindings.

use super::circuit::PyModeCircuit;
use super::{run_circuit_in_place, sample_rows_to_pyarray2, warn_if_auto_truncated};
use crate::mps::PyMps;
use crate::{rng_from_seed, to_py_err};
use ketrs::Complex64 as C64;
use ketrs::cv::{BosonicMps, BosonicMpsOptions, estimate_cutoff};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use rand::rngs::StdRng;

/// Bosonic Matrix Product State simulator for large, weakly entangled CV circuits.
#[pyclass(name = "BosonicMps", module = "ketrs.cv")]
pub(crate) struct PyBosonicMps {
    pub(super) inner: BosonicMps,
    pub(super) rng: StdRng,
}

cv_pymethods! {
    impl PyBosonicMps {
        /// Vacuum state `|0…0⟩` on `n_modes` modes with Fock cutoff `cutoff`.
        #[new]
        #[pyo3(signature = (n_modes, cutoff, max_bond=64, cutoff_tol=1e-10, seed=None))]
        fn new(
            n_modes: usize,
            cutoff: usize,
            max_bond: usize,
            cutoff_tol: f64,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let opts = BosonicMpsOptions {
                max_bond,
                cutoff_tol,
            };
            Ok(PyBosonicMps {
                inner: BosonicMps::vacuum(n_modes, cutoff, opts).map_err(to_py_err)?,
                rng: rng_from_seed(seed),
            })
        }

        /// Run a bound, measurement-free `ModeCircuit` in the Bosonic MPS representation.
        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None, max_bond=64, cutoff_tol=1e-10, seed=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyModeCircuit>,
            cutoff: Option<usize>,
            max_bond: usize,
            cutoff_tol: f64,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let circ = &circuit.inner;
            let auto = cutoff.is_none();
            let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
            let opts = BosonicMpsOptions {
                max_bond,
                cutoff_tol,
            };
            let inner = py
                .detach(|| BosonicMps::from_circuit(circ, cutoff, opts))
                .map_err(to_py_err)?;
            if auto {
                let err = inner.truncation_error();
                warn_if_auto_truncated(py, "BosonicMps.from_circuit", cutoff, err, 1e-6)?;
            }
            Ok(PyBosonicMps {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Apply `circuit`'s operations to this MPS in place. Returns `None` if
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

        /// Run one shot of a bound `ModeCircuit` from its `set_input` states with
        /// measurements & feed-forward.
        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None, max_bond=64, cutoff_tol=1e-10, seed=None))]
        fn run_trajectory<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            cutoff: Option<usize>,
            max_bond: usize,
            cutoff_tol: f64,
            seed: Option<u64>,
        ) -> PyResult<(Self, Bound<'py, PyArray1<f64>>)> {
            let circ = &circuit.inner;
            let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
            let opts = BosonicMpsOptions {
                max_bond,
                cutoff_tol,
            };
            let mut rng = rng_from_seed(seed);
            let (inner, results) = py
                .detach(|| BosonicMps::run(circ, cutoff, opts, &mut rng))
                .map_err(to_py_err)?;
            Ok((PyBosonicMps { inner, rng }, PyArray1::from_vec(py, results)))
        }

        /// Sample `shots` independent measurement trajectories, returning shape `(shots, n_results)`.
        #[staticmethod]
        #[pyo3(signature = (circuit, shots, cutoff=None, max_bond=64, cutoff_tol=1e-10, seed=None))]
        fn sample_circuit<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyModeCircuit>,
            shots: usize,
            cutoff: Option<usize>,
            max_bond: usize,
            cutoff_tol: f64,
            seed: Option<u64>,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let circ = &circuit.inner;
            let cutoff = cutoff.unwrap_or_else(|| estimate_cutoff(circ));
            let opts = BosonicMpsOptions {
                max_bond,
                cutoff_tol,
            };
            let mut rng = rng_from_seed(seed);
            sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
                BosonicMps::sample(circ, cutoff, opts, shots, &mut rng)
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

        #[getter]
        fn bond_dimensions(&self) -> Vec<usize> {
            self.inner.bond_dims()
        }

        #[getter]
        fn max_bond_dim(&self) -> usize {
            self.inner.max_bond_dim()
        }

        fn norm_sqr(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.norm_sqr())
        }

        #[getter]
        fn truncation_error(&self) -> f64 {
            self.inner.truncation_error()
        }

        fn amplitude(&self, py: Python<'_>, pattern: Vec<usize>) -> PyResult<C64> {
            py.detach(|| self.inner.amplitude(&pattern))
                .map_err(to_py_err)
        }

        fn probability(&self, py: Python<'_>, pattern: Vec<usize>) -> PyResult<f64> {
            py.detach(|| self.inner.probability(&pattern))
                .map_err(to_py_err)
        }

        fn mean_photons(&mut self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            let inner = &mut self.inner;
            py.detach(|| inner.mean_photons(mode)).map_err(to_py_err)
        }

        fn mean_x(&mut self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            let inner = &mut self.inner;
            py.detach(|| inner.mean_x(mode)).map_err(to_py_err)
        }

        fn mean_p(&mut self, py: Python<'_>, mode: usize) -> PyResult<f64> {
            let inner = &mut self.inner;
            py.detach(|| inner.mean_p(mode)).map_err(to_py_err)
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

        /// Convert this bosonic MPS into a unified `MPS` (`dims = [cutoff] * n_modes`)
        /// for DMRG, TDVP, sparse MPO expectations, zip-up `apply_mpo`, and sampling.
        fn to_mps(&self, py: Python<'_>) -> PyResult<PyMps> {
            let q = py.detach(|| self.inner.to_qudit_mps()).map_err(to_py_err)?;
            Ok(PyMps::wrap_qudit(q, self.rng.clone()))
        }

        /// Construct a `BosonicMps` from a uniform-dimension `MPS`.
        #[staticmethod]
        #[pyo3(signature = (mps, max_bond=64, cutoff_tol=1e-10, seed=None))]
        fn from_mps(
            py: Python<'_>,
            mps: PyRef<'_, PyMps>,
            max_bond: usize,
            cutoff_tol: f64,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let opts = BosonicMpsOptions {
                max_bond,
                cutoff_tol,
            };
            let mps_ref: &PyMps = &mps;
            let inner = py.detach(|| {
                let q = mps_ref.as_qudit_clone()?;
                BosonicMps::from_qudit_mps(&q, opts).map_err(to_py_err)
            })?;
            Ok(PyBosonicMps {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        fn __repr__(&self) -> String {
            format!(
                "BosonicMps(n_modes={}, cutoff={}, max_bond_dim={}, trunc={:.2e})",
                self.inner.n_modes(),
                self.inner.cutoff(),
                self.inner.max_bond_dim(),
                self.inner.truncation_error()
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
    m.add_class::<PyBosonicMps>()?;
    Ok(())
}
