//! Hybrid qubit–qumode circuit and statevector bindings: `HybridCircuit` and
//! `HybridState`.

use super::circuit::{PyCvChannel, PyMeasured, PyModeState};
use super::{
    CvArg, Matrix2C, extract_passive_vec, run_circuit_in_place, sample_rows_to_pyarray2,
    warn_if_auto_truncated,
};
use crate::density::PyChannel;
use crate::{PyParameter, PyStatevector, rng_from_seed, to_py_err};
use ketrs::Complex64 as C64;
use ketrs::cv::{HybridCircuit, HybridState, estimate_hybrid_cutoff};
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use rand::rngs::StdRng;

/// Hybrid circuit acting on `n_qubits` qubits and `n_modes` qumodes.
#[pyclass(name = "HybridCircuit", module = "ketrs.cv", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyHybridCircuit {
    pub(super) inner: HybridCircuit,
}

cv_pymethods! {
    impl PyHybridCircuit {
        #[new]
        fn new(n_qubits: usize, n_modes: usize) -> Self {
            PyHybridCircuit {
                inner: HybridCircuit::new(n_qubits, n_modes),
            }
        }

        #[getter]
        fn n_qubits(&self) -> usize {
            self.inner.n_qubits()
        }

        #[getter]
        fn n_modes(&self) -> usize {
            self.inner.n_modes()
        }

        #[getter]
        fn n_parameters(&self) -> usize {
            self.inner.n_parameters()
        }

        #[getter]
        fn n_results(&self) -> usize {
            self.inner.n_results()
        }

        #[getter]
        fn is_unitary(&self) -> bool {
            self.inner.is_unitary()
        }

        /// Allocate a free circuit `Parameter`.
        fn parameter(&mut self) -> PyParameter {
            PyParameter::from_param(self.inner.parameter())
        }

        /// Allocate `n` free circuit `Parameter`s.
        fn parameters(&mut self, n: usize) -> Vec<PyParameter> {
            self.inner
                .parameters(n)
                .into_iter()
                .map(PyParameter::from_param)
                .collect()
        }

        /// Return a bound copy of this circuit with all parameters replaced by `values`.
        fn bind(&self, values: Vec<f64>) -> PyResult<Self> {
            Ok(PyHybridCircuit {
                inner: self.inner.bind(&values).map_err(to_py_err)?,
            })
        }

        fn set_mode_input<'py>(
            mut slf: PyRefMut<'py, Self>,
            mode: usize,
            state: PyModeState,
        ) -> PyResult<PyRefMut<'py, Self>> {
            slf.inner
                .set_mode_input(mode, state.inner)
                .map_err(to_py_err)?;
            Ok(slf)
        }

        fn passive<'py>(
            mut slf: PyRefMut<'py, Self>,
            modes: Vec<usize>,
            matrix: Matrix2C<'_>,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let mat = extract_passive_vec(modes.len(), &matrix)?;
            slf.inner.passive(modes, mat).map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply a single-mode continuous-variable `CvChannel` on `mode`.
        fn apply_channel(
            mut slf: PyRefMut<'_, Self>,
            channel: PyCvChannel,
            mode: usize,
        ) -> PyResult<PyRefMut<'_, Self>> {
            slf.inner
                .apply_channel(channel.inner, mode)
                .map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply a qubit Kraus `Channel` on `qubits`.
        fn apply_qubit_channel<'py>(
            mut slf: PyRefMut<'py, Self>,
            channel: PyRef<'py, PyChannel>,
            qubits: Vec<usize>,
        ) -> PyResult<PyRefMut<'py, Self>> {
            slf.inner
                .apply_qubit_channel(channel.inner.clone(), qubits)
                .map_err(to_py_err)?;
            Ok(slf)
        }

        fn measure_qubit(&mut self, qubit: usize) -> PyResult<PyMeasured> {
            let m = self.inner.measure_qubit(qubit).map_err(to_py_err)?;
            Ok(PyMeasured::from_slot(m))
        }

        fn measure_photons(&mut self, mode: usize) -> PyResult<PyMeasured> {
            let m = self.inner.measure_photons(mode).map_err(to_py_err)?;
            Ok(PyMeasured::from_slot(m))
        }

        fn measure_threshold(&mut self, mode: usize) -> PyResult<PyMeasured> {
            let m = self.inner.measure_threshold(mode).map_err(to_py_err)?;
            Ok(PyMeasured::from_slot(m))
        }

        fn measure_homodyne(&mut self, phi: CvArg, mode: usize) -> PyResult<PyMeasured> {
            let m = self
                .inner
                .measure_homodyne(phi.to_arg(), mode)
                .map_err(to_py_err)?;
            Ok(PyMeasured::from_slot(m))
        }

        fn __repr__(&self) -> String {
            format!(
                "HybridCircuit(n_qubits={}, n_modes={}, ops={})",
                self.inner.n_qubits(),
                self.inner.n_modes(),
                self.inner.ops().len()
            )
        }
    }
    sync_gates: {
        h(qubit: usize);
        x(qubit: usize);
        y(qubit: usize);
        z(qubit: usize);
        s(qubit: usize);
        sdg(qubit: usize);
        t(qubit: usize);
        tdg(qubit: usize);
        cx_qubit(control: usize, target: usize);
        cz_qubit(a: usize, b: usize);
        swap_qubit(a: usize, b: usize);
        snap(phases: Vec<f64>, mode: usize);
        conditional_snap(phases: Vec<f64>, qubit: usize, mode: usize);
    }
    cv_arg_gates: {
        p(lam; qubit);
        rx(theta; qubit);
        ry(theta; qubit);
        rz(theta; qubit);
        rotation(phi; mode);
        displace(r, phi; mode);
        squeeze(r, phi; mode);
        quadratic_phase(s; mode);
        cubic_phase(gamma; mode);
        kerr(kappa; mode);
        beam_splitter(theta, phi; a, b);
        two_mode_squeeze(r, phi; a, b);
        cx_mode(s; a, b);
        cz_mode(s; a, b);
        cross_kerr(kappa; a, b);
        conditional_displace(r, phi; qubit, mode);
        conditional_rotation(theta; qubit, mode);
        conditional_squeeze(r, phi; qubit, mode);
        conditional_beam_splitter(theta, phi; qubit, a, b);
        #[pyo3(signature = (theta, phi, qubit, mode))]
        jaynes_cummings(theta, phi; qubit, mode);
        #[pyo3(signature = (theta, phi, qubit, mode))]
        anti_jaynes_cummings(theta, phi; qubit, mode);
    }
}

/// Mixed-radix statevector simulator on `n_qubits` qubits and `n_modes` qumodes.
#[pyclass(name = "HybridState", module = "ketrs.cv")]
pub(crate) struct PyHybridState {
    pub(super) inner: HybridState,
    pub(super) rng: StdRng,
}

cv_pymethods! {
    impl PyHybridState {
        #[new]
        #[pyo3(signature = (n_qubits, n_modes, cutoff, seed=None))]
        fn new(
            py: Python<'_>,
            n_qubits: usize,
            n_modes: usize,
            cutoff: usize,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let inner = py
                .detach(|| HybridState::new(n_qubits, n_modes, cutoff))
                .map_err(to_py_err)?;
            Ok(PyHybridState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None, seed=None))]
        fn from_circuit(
            py: Python<'_>,
            circuit: PyRef<'_, PyHybridCircuit>,
            cutoff: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<Self> {
            let circ = &circuit.inner;
            let auto = cutoff.is_none();
            let cutoff = cutoff.unwrap_or_else(|| estimate_hybrid_cutoff(circ));
            let inner = py
                .detach(|| HybridState::from_circuit(circ, cutoff))
                .map_err(to_py_err)?;
            if auto {
                let err = (1.0 - py.detach(|| inner.norm_sqr())).max(0.0);
                warn_if_auto_truncated(py, "HybridState.from_circuit", cutoff, err, 1e-6)?;
            }
            Ok(PyHybridState {
                inner,
                rng: rng_from_seed(seed),
            })
        }

        /// Apply `circuit`'s operations to this hybrid state in place. Returns `None`
        /// if measurement-free, or a 1-D `float64` array of measurement results.
        fn run<'py>(
            &mut self,
            py: Python<'py>,
            circuit: PyRef<'_, PyHybridCircuit>,
        ) -> PyResult<Option<Bound<'py, PyArray1<f64>>>> {
            let circ = &circuit.inner;
            let Self { inner, rng } = self;
            run_circuit_in_place(py, circ.n_results(), || inner.apply_circuit(circ, rng))
        }

        #[staticmethod]
        #[pyo3(signature = (circuit, cutoff=None, seed=None))]
        fn run_trajectory<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyHybridCircuit>,
            cutoff: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<(Self, Bound<'py, PyArray1<f64>>)> {
            let circ = &circuit.inner;
            let cutoff = cutoff.unwrap_or_else(|| estimate_hybrid_cutoff(circ));
            let mut rng = rng_from_seed(seed);
            let (inner, results) = py
                .detach(|| HybridState::run(circ, cutoff, &mut rng))
                .map_err(to_py_err)?;
            Ok((
                PyHybridState { inner, rng },
                PyArray1::from_vec(py, results),
            ))
        }

        #[staticmethod]
        #[pyo3(signature = (circuit, shots, cutoff=None, seed=None))]
        fn sample_circuit<'py>(
            py: Python<'py>,
            circuit: PyRef<'_, PyHybridCircuit>,
            shots: usize,
            cutoff: Option<usize>,
            seed: Option<u64>,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let circ = &circuit.inner;
            let cutoff = cutoff.unwrap_or_else(|| estimate_hybrid_cutoff(circ));
            let mut rng = rng_from_seed(seed);
            sample_rows_to_pyarray2(py, shots, circ.n_results(), || {
                HybridState::sample(circ, cutoff, shots, &mut rng)
            })
        }

        #[getter]
        fn n_qubits(&self) -> usize {
            self.inner.n_qubits()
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

        fn amplitude(&self, qubit_bits: usize, pattern: Vec<usize>) -> PyResult<C64> {
            self.inner
                .amplitude(qubit_bits, &pattern)
                .map_err(to_py_err)
        }

        fn probability(&self, qubit_bits: usize, pattern: Vec<usize>) -> PyResult<f64> {
            self.inner
                .probability(qubit_bits, &pattern)
                .map_err(to_py_err)
        }

        fn norm_sqr(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.norm_sqr())
        }

        #[getter]
        fn truncation_error(&self, py: Python<'_>) -> f64 {
            py.detach(|| self.inner.truncation_error())
        }

        fn qubit_prob_one(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
            py.detach(|| self.inner.qubit_prob_one(qubit))
                .map_err(to_py_err)
        }

        fn qubit_z(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
            py.detach(|| self.inner.qubit_z(qubit)).map_err(to_py_err)
        }

        fn qubit_x(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
            py.detach(|| self.inner.qubit_x(qubit)).map_err(to_py_err)
        }

        fn qubit_y(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
            py.detach(|| self.inner.qubit_y(qubit)).map_err(to_py_err)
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

        fn snap<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
            phases: Vec<f64>,
            mode: usize,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let inner = &mut slf.inner;
            py.detach(|| inner.snap(&phases, mode)).map_err(to_py_err)?;
            Ok(slf)
        }

        fn conditional_snap<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
            phases: Vec<f64>,
            qubit: usize,
            mode: usize,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let inner = &mut slf.inner;
            py.detach(|| inner.conditional_snap(&phases, qubit, mode))
                .map_err(to_py_err)?;
            Ok(slf)
        }

        fn measure_qubit(&mut self, py: Python<'_>, qubit: usize) -> PyResult<bool> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_qubit(qubit, rng))
                .map_err(to_py_err)
        }

        fn postselect_qubit(&mut self, py: Python<'_>, qubit: usize, outcome: bool) -> PyResult<f64> {
            let inner = &mut self.inner;
            py.detach(|| inner.postselect_qubit(qubit, outcome))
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

        fn measure_homodyne(&mut self, py: Python<'_>, phi: f64, mode: usize) -> PyResult<f64> {
            let Self { inner, rng } = self;
            py.detach(|| inner.measure_homodyne(mode, phi, rng))
                .map_err(to_py_err)
        }

        /// Apply one stochastic jump of a single-mode `CvChannel` on `mode`.
        fn apply_channel<'py>(
            mut slf: PyRefMut<'py, Self>,
            py: Python<'py>,
            channel: PyCvChannel,
            mode: usize,
        ) -> PyResult<PyRefMut<'py, Self>> {
            let PyHybridState { inner, rng } = &mut *slf;
            py.detach(|| inner.apply_channel(&channel.inner, mode, rng))
                .map_err(to_py_err)?;
            Ok(slf)
        }

        /// Apply one stochastic jump of a qubit Kraus `Channel` on `qubits`,
        /// returning the sampled Kraus operator index.
        fn apply_qubit_channel(
            &mut self,
            py: Python<'_>,
            channel: PyRef<'_, PyChannel>,
            qubits: Vec<usize>,
        ) -> PyResult<usize> {
            let Self { inner, rng } = self;
            let ch = &channel.inner;
            py.detach(|| inner.apply_qubit_channel(ch, &qubits, rng))
                .map_err(to_py_err)
        }

        /// Convert to a unified mixed-dimension `Statevector` with
        /// `dims = [2, …, 2, cutoff, …, cutoff]`.
        fn to_statevector(&self, py: Python<'_>) -> PyResult<PyStatevector> {
            let sv = py
                .detach(|| self.inner.to_qudit_statevector())
                .map_err(to_py_err)?;
            Ok(PyStatevector::wrap_qudit(sv, self.rng.clone()))
        }

        fn __repr__(&self) -> String {
            format!(
                "HybridState(n_qubits={}, n_modes={}, cutoff={})",
                self.inner.n_qubits(),
                self.inner.n_modes(),
                self.inner.cutoff()
            )
        }
    }
    detached_gates: {
        h(qubit: usize);
        x(qubit: usize);
        y(qubit: usize);
        z(qubit: usize);
        s(qubit: usize);
        sdg(qubit: usize);
        t(qubit: usize);
        tdg(qubit: usize);
        p(lam: f64, qubit: usize);
        rx(theta: f64, qubit: usize);
        ry(theta: f64, qubit: usize);
        rz(theta: f64, qubit: usize);
        cx_qubit(control: usize, target: usize);
        cz_qubit(a: usize, b: usize);
        swap_qubit(a: usize, b: usize);
        rotation(phi: f64, mode: usize);
        displace(r: f64, phi: f64, mode: usize);
        squeeze(r: f64, phi: f64, mode: usize);
        quadratic_phase(s: f64, mode: usize);
        cubic_phase(gamma: f64, mode: usize);
        kerr(kappa: f64, mode: usize);
        beam_splitter(theta: f64, phi: f64, a: usize, b: usize);
        two_mode_squeeze(r: f64, phi: f64, a: usize, b: usize);
        cx_mode(s: f64, a: usize, b: usize);
        cz_mode(s: f64, a: usize, b: usize);
        cross_kerr(kappa: f64, a: usize, b: usize);
        conditional_displace(r: f64, phi: f64, qubit: usize, mode: usize);
        conditional_rotation(theta: f64, qubit: usize, mode: usize);
        conditional_squeeze(r: f64, phi: f64, qubit: usize, mode: usize);
        conditional_beam_splitter(theta: f64, phi: f64, qubit: usize, a: usize, b: usize);
        jaynes_cummings(theta: f64, phi: f64, qubit: usize, mode: usize);
        anti_jaynes_cummings(theta: f64, phi: f64, qubit: usize, mode: usize);
    }
    passive_detached: fn passive;
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHybridCircuit>()?;
    m.add_class::<PyHybridState>()?;
    Ok(())
}
