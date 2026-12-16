//! Python bindings for [`StabilizerState`].

use super::{
    Observable, ObservableInput, PyCircuit, PyStatevector, State, clbit_counts,
    clbit_string_counts, rng_from_seed, to_py_err,
};
use crate::density::PyNoiseModel;
use ketrs::StabilizerState;
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;
use std::collections::BTreeMap;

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
    fn new(n_qubits: usize, seed: Option<u64>) -> Self {
        PyStabilizerState {
            inner: StabilizerState::zero(n_qubits),
            rng: rng_from_seed(seed),
        }
    }

    /// Run a unitary bound Clifford `circuit` from `|0…0⟩`.
    #[staticmethod]
    #[pyo3(signature = (circuit, seed=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let circ = &circuit.inner;
        let inner = py
            .detach(|| StabilizerState::from_circuit(circ))
            .map_err(to_py_err)?;
        Ok(PyStabilizerState {
            inner,
            rng: rng_from_seed(seed),
        })
    }

    /// Number of qubits.
    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    /// Independent copy of this stabilizer state.
    #[pyo3(signature = (seed=None))]
    fn copy(&self, seed: Option<u64>) -> Self {
        let rng = match seed {
            Some(s) => rng_from_seed(Some(s)),
            None => self.rng.clone(),
        };
        PyStabilizerState {
            inner: self.inner.clone(),
            rng,
        }
    }

    fn __copy__(&self) -> Self {
        self.copy(None)
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.copy(None)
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
                .detach(|| state.run_noisy_trajectory(circ, nm, rng))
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

    /// Measure `qubit` in the computational basis, collapsing in place.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, qubit: usize, seed: Option<u64>) -> PyResult<bool> {
        let mut local_rng;
        let rng = match seed {
            Some(s) => {
                local_rng = rng_from_seed(Some(s));
                &mut local_rng
            }
            None => &mut self.rng,
        };
        self.inner.measure(qubit, rng).map_err(to_py_err)
    }

    /// Reset `qubit` to `|0⟩`.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let mut local_rng;
        let rng = match seed {
            Some(s) => {
                local_rng = rng_from_seed(Some(s));
                &mut local_rng
            }
            None => &mut self.rng,
        };
        self.inner.reset(qubit, rng).map_err(to_py_err)
    }

    /// Exact probability of measuring `1` on `qubit` (`0.0`, `0.5`, or `1.0`).
    fn probability_one(&self, qubit: usize) -> PyResult<f64> {
        self.inner.probability_one(qubit).map_err(to_py_err)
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
    fn stabilizers(&self) -> Vec<String> {
        self.inner.stabilizers()
    }

    /// The `n` signed destabilizer generators (qubit 0 rightmost).
    fn destabilizers(&self) -> Vec<String> {
        self.inner.destabilizers()
    }

    /// Convert to an exact `Statevector` (up to global phase; `n_qubits <= 24`).
    fn to_statevector(&self, py: Python<'_>) -> PyResult<PyStatevector> {
        let state = &self.inner;
        let sv = py.detach(|| state.to_statevector()).map_err(to_py_err)?;
        Ok(PyStatevector::wrap(State::Complex(sv), self.rng.clone()))
    }

    /// Draw `shots` computational-basis bitstring indices (`n_qubits <= 64`).
    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let mut local_rng;
        let rng = match seed {
            Some(s) => {
                local_rng = rng_from_seed(Some(s));
                &mut local_rng
            }
            None => &mut self.rng,
        };
        let state = &self.inner;
        let samples = py.detach(|| state.sample(shots, rng)).map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, samples))
    }

    /// Draw `shots` computational-basis bitstrings as a `{bitstring: count}` dict.
    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut local_rng;
        let rng = match seed {
            Some(s) => {
                local_rng = rng_from_seed(Some(s));
                &mut local_rng
            }
            None => &mut self.rng,
        };
        let state = &self.inner;
        let n = state.n_qubits();
        let counts = py
            .detach(|| -> Result<BTreeMap<u64, usize>, ketrs::Error> {
                let mut map = BTreeMap::new();
                for s in state.sample(shots, rng)? {
                    *map.entry(s).or_insert(0) += 1;
                }
                Ok(map)
            })
            .map_err(to_py_err)?;
        clbit_counts(py, counts, n)
    }

    /// Run `circuit` (which may measure, reset, and branch) following one random
    /// history, optionally with Pauli `noise`. Returns the classical bits.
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
        let mut local_rng;
        let rng = match seed {
            Some(s) => {
                local_rng = rng_from_seed(Some(s));
                &mut local_rng
            }
            None => &mut self.rng,
        };
        let state = &self.inner;
        let circ = &circuit.inner;
        let noise_ref = noise.as_ref().map(|n| &n.inner);
        let counts = py
            .detach(|| match noise_ref {
                Some(nm) => state.sample_noisy_counts(circ, nm, shots, rng),
                None => state.sample_circuit_counts(circ, shots, rng),
            })
            .map_err(to_py_err)?;
        clbit_string_counts(py, counts)
    }

    fn __repr__(&self) -> String {
        format!("StabilizerState(n_qubits={})", self.inner.n_qubits())
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStabilizerState>()?;
    Ok(())
}
