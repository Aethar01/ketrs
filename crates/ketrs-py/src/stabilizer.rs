//! Python bindings for [`StabilizerState`].

use super::{
    IntoPyResult, Observable, ObservableInput, PyCircuit, PyStatevector, State, copy_rng, pick_rng,
    rng_from_seed, sample_counts_dict, to_py_err,
};
use crate::density::PyNoiseModel;
use ketrs::StabilizerState;
use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;

/// Bit-packed stabilizer (Clifford) quantum state simulator.
///
/// Scales to thousands of qubits (`O(n²)` bits of memory, `O(n / 64)` word
/// operations per Clifford gate). Static Clifford circuits with Pauli noise
/// automatically dispatch `sample_circuit` through a 256-shot SIMD-packed
/// Pauli-frame sampler.
#[pyclass(name = "StabilizerState", module = "ketrs")]
pub(crate) struct PyStabilizerState {
    inner: StabilizerState,
    rng: StdRng,
}

#[pymethods]
impl PyStabilizerState {
    /// Create the `|0…0⟩` stabilizer state on `n_qubits` qubits.
    #[new]
    #[pyo3(signature = (n_qubits, seed=None))]
    fn new(py: Python<'_>, n_qubits: usize, seed: Option<u64>) -> Self {
        PyStabilizerState {
            inner: py.detach(|| StabilizerState::zero(n_qubits)),
            rng: rng_from_seed(seed),
        }
    }

    /// Run a bound Clifford `circuit` from `|0…0⟩`, optionally following a
    /// noisy trajectory under Pauli `noise`.
    #[staticmethod]
    #[pyo3(signature = (circuit, seed=None, noise=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        seed: Option<u64>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
    ) -> PyResult<Self> {
        let circ = &circuit.inner;
        let mut rng = rng_from_seed(seed);
        let inner = match noise {
            Some(noise) => {
                let nm = &noise.inner;
                py.detach(|| {
                    let mut st = StabilizerState::zero(circ.n_qubits());
                    st.run_noisy(circ, nm, &mut rng)?;
                    Ok::<_, ketrs::Error>(st)
                })
                .map_err(to_py_err)?
            }
            None => py
                .detach(|| StabilizerState::from_circuit(circ))
                .map_err(to_py_err)?,
        };
        Ok(PyStabilizerState { inner, rng })
    }

    /// Number of qubits.
    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    /// Independent copy of this stabilizer state.
    #[pyo3(signature = (seed=None))]
    fn copy(&self, py: Python<'_>, seed: Option<u64>) -> Self {
        PyStabilizerState {
            inner: py.detach(|| self.inner.clone()),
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

    /// Apply a bound Clifford `circuit` in place, optionally with Pauli
    /// `noise`. Dynamic circuits return classical bits; unitary circuits
    /// return None.
    #[pyo3(signature = (circuit, noise=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let state = &mut self.inner;
        let circ = &circuit.inner;
        if let Some(noise) = noise {
            let (nm, rng) = (&noise.inner, &mut self.rng);
            let bits = py
                .detach(|| state.run_noisy(circ, nm, rng))
                .map_err(to_py_err)?;
            return Ok((!circ.is_unitary()).then(|| bits.into_iter().map(usize::from).collect()));
        }
        if circ.is_unitary() {
            py.detach(|| state.run(circ)).map_err(to_py_err)?;
            return Ok(None);
        }
        let rng = &mut self.rng;
        let bits = py
            .detach(|| state.run_trajectory(circ, rng))
            .map_err(to_py_err)?;
        Ok(Some(bits.into_iter().map(usize::from).collect()))
    }

    /// Measure `qubit` in the computational basis, collapsing in place. Returns `0` or `1`.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<usize> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let one = py.detach(|| inner.measure(qubit, r)).map_err(to_py_err)?;
        Ok(usize::from(one))
    }

    /// Reset `qubit` to `|0⟩`.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        py.detach(|| inner.reset(qubit, r)).map_err(to_py_err)
    }

    /// Exact probability of measuring `1` on `qubit` (`0.0`, `0.5`, or `1.0`).
    fn probability_one(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
        py.detach(|| self.inner.probability_one(qubit))
            .map_err(to_py_err)
    }

    /// Exact expectation value `⟨ψ|H|ψ⟩` for a single observable (`float`) or
    /// a sequence of observables (`ndarray[(m,)]`).
    fn expectation(&self, py: Python<'_>, observable: ObservableInput) -> PyResult<Py<PyAny>> {
        let state = &self.inner;
        match observable {
            ObservableInput::Single(obs) => {
                let sum = obs.into_sum()?;
                let val = py.detach(|| state.expectation(&sum)).map_err(to_py_err)?;
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(obs_list) => {
                let sums: Vec<_> = obs_list
                    .into_iter()
                    .map(Observable::into_sum)
                    .collect::<PyResult<_>>()?;
                let vals = py.detach(|| state.expectations(&sums)).map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// The `n` signed stabilizer generators (qubit 0 rightmost).
    fn stabilizers(&self, py: Python<'_>) -> Vec<String> {
        py.detach(|| self.inner.stabilizers())
    }

    /// The `n` signed destabilizer generators (qubit 0 rightmost).
    fn destabilizers(&self, py: Python<'_>) -> Vec<String> {
        py.detach(|| self.inner.destabilizers())
    }

    /// Convert to an exact `Statevector` (up to global phase; `n_qubits <= 24`).
    fn to_statevector(&self, py: Python<'_>) -> PyResult<PyStatevector> {
        let state = &self.inner;
        let sv = py.detach(|| state.to_statevector()).map_err(to_py_err)?;
        Ok(PyStatevector::wrap(State::Complex(sv), self.rng.clone()))
    }

    /// Draw `shots` computational-basis bitstring indices (`n_qubits <= usize::BITS`).
    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        if self.inner.n_qubits() > usize::BITS as usize {
            return Err(PyValueError::new_err(format!(
                "sampling is limited to {} qubits",
                usize::BITS
            )));
        }
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let samples = py
            .detach(|| {
                inner
                    .sample(shots, r)
                    .map(|v| v.into_iter().map(|x| x as usize).collect::<Vec<usize>>())
            })
            .py_err()?;
        Ok(PyArray1::from_vec(py, samples))
    }

    /// Draw `shots` computational-basis bitstrings as a `{bitstring: count}` dict
    /// (qubit 0 rightmost). Works for arbitrary qubit counts via the 256-shot
    /// SIMD Pauli-frame sampler.
    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let Self { inner, rng } = self;
        sample_counts_dict(py, rng, seed, |r| inner.sample_counts(shots, r))
    }

    /// Run `circuit` `shots` times from this state (unchanged), optionally with
    /// Pauli `noise`, returning `{bitstring: count}` (classical bit 0 rightmost)
    /// for any number of classical bits.
    #[pyo3(signature = (circuit, shots, noise=None, seed=None))]
    fn sample_circuit<'py>(
        &mut self,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        shots: usize,
        noise: Option<PyRef<'_, PyNoiseModel>>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let Self { inner, rng } = self;
        let (state, circ) = (&*inner, &circuit.inner);
        let noise_ref = noise.as_ref().map(|n| &n.inner);
        sample_counts_dict(py, rng, seed, |r| match noise_ref {
            Some(nm) => state.sample_noisy(circ, nm, shots, r),
            None => state.sample_circuit(circ, shots, r),
        })
    }

    fn __repr__(&self) -> String {
        format!("StabilizerState(n_qubits={})", self.inner.n_qubits())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStabilizerState>()?;
    Ok(())
}
