//! Python bindings for density matrices and noise.

use super::{
    Observable, ObservableInput, PyCircuit, PyStatevector, State, SvInner, copy_rng, is_writeable,
    maybe_lower_circuit, pick_rng, rng_from_seed, sample_counts_dict, to_py_err,
};
use ketrs::{Channel, Complex64 as C64, DensityMatrix, NoiseModel, PauliString};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;
use std::borrow::Cow;

/// A quantum channel given by Kraus operators, applied to chosen qubits of
/// a `DensityMatrix` (or after gates, through a `NoiseModel`).
#[pyclass(name = "Channel", module = "ketrs", frozen)]
pub(crate) struct PyChannel {
    pub(crate) inner: Channel,
}

#[pymethods]
impl PyChannel {
    /// A channel from Kraus operators (square complex arrays of one
    /// power-of-two size, with Σ K†K = 1). Basis index bit b is the
    /// channel's b-th qubit, as in Qiskit.
    #[staticmethod]
    fn from_kraus(kraus: Vec<PyReadonlyArray2<'_, C64>>) -> PyResult<Self> {
        let ops = kraus
            .iter()
            .map(|k| {
                let a = k.as_array();
                a.rows().into_iter().map(|row| row.to_vec()).collect()
            })
            .collect();
        Ok(PyChannel {
            inner: Channel::from_kraus(ops).map_err(to_py_err)?,
        })
    }

    /// Depolarizing noise, as Qiskit Aer's `depolarizing_error(p, n)`:
    /// ρ → (1 − p) ρ + p · I/2ⁿ.
    #[staticmethod]
    #[pyo3(signature = (p, n_qubits=1))]
    fn depolarizing(p: f64, n_qubits: usize) -> PyResult<Self> {
        Self::wrap(Channel::depolarizing(p, n_qubits))
    }

    /// A mixture of Pauli strings, given as `[(label, probability), …]`;
    /// the identity takes the remaining probability.
    #[staticmethod]
    fn pauli(n_qubits: usize, terms: Vec<(String, f64)>) -> PyResult<Self> {
        let terms = terms
            .iter()
            .map(|(label, p)| Ok((PauliString::from_label(label).map_err(to_py_err)?, *p)))
            .collect::<PyResult<Vec<_>>>()?;
        Self::wrap(Channel::pauli(n_qubits, &terms))
    }

    /// X with probability `p`.
    #[staticmethod]
    fn bit_flip(p: f64) -> PyResult<Self> {
        Self::wrap(Channel::bit_flip(p))
    }

    /// Z with probability `p`.
    #[staticmethod]
    fn phase_flip(p: f64) -> PyResult<Self> {
        Self::wrap(Channel::phase_flip(p))
    }

    /// |1⟩ decays to |0⟩ with probability `gamma`.
    #[staticmethod]
    fn amplitude_damping(gamma: f64) -> PyResult<Self> {
        Self::wrap(Channel::amplitude_damping(gamma))
    }

    /// Off-diagonal elements shrink by √(1 − λ).
    #[staticmethod]
    fn phase_damping(lam: f64) -> PyResult<Self> {
        Self::wrap(Channel::phase_damping(lam))
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    /// The Kraus operators as 2-D arrays.
    fn kraus<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyArray2<C64>>>> {
        let dim = 1 << self.inner.n_qubits();
        self.inner
            .kraus()
            .iter()
            .map(|k| PyArray1::from_slice(py, k).reshape([dim, dim]))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Channel(n_qubits={}, kraus={})",
            self.inner.n_qubits(),
            self.inner.kraus().len()
        )
    }
}

impl PyChannel {
    fn wrap(channel: Result<Channel, ketrs::Error>) -> PyResult<Self> {
        Ok(PyChannel {
            inner: channel.map_err(to_py_err)?,
        })
    }
}

/// Noise after every gate: `one_qubit` (a 1-qubit `Channel`) on each qubit
/// of a gate, except that two-qubit gates get `two_qubit` on the pair when
/// it is given. `readout = (p10, p01)` gives the chances that a measurement
/// records 1 for outcome 0 and 0 for outcome 1. Supported by
/// `DensityMatrix`, `Statevector`, `MPS`, `GpuStatevector`, and
/// `StabilizerState` (`run` / `from_circuit` / `sample_circuit` with `noise=`).
#[pyclass(name = "NoiseModel", module = "ketrs", frozen)]
pub(crate) struct PyNoiseModel {
    pub(crate) inner: NoiseModel,
}

#[pymethods]
impl PyNoiseModel {
    #[new]
    #[pyo3(signature = (one_qubit=None, two_qubit=None, readout=None))]
    fn new(
        one_qubit: Option<PyRef<'_, PyChannel>>,
        two_qubit: Option<PyRef<'_, PyChannel>>,
        readout: Option<(f64, f64)>,
    ) -> PyResult<Self> {
        let check = |c: &Option<PyRef<'_, PyChannel>>, k: usize| match c {
            Some(c) if c.inner.n_qubits() != k => Err(PyValueError::new_err(format!(
                "expected a {k}-qubit channel, got {} qubits",
                c.inner.n_qubits()
            ))),
            _ => Ok(()),
        };
        check(&one_qubit, 1)?;
        check(&two_qubit, 2)?;
        if let Some((a, b)) = readout
            && !((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b))
        {
            return Err(PyValueError::new_err(
                "readout error probabilities must lie in [0, 1]",
            ));
        }
        Ok(PyNoiseModel {
            inner: NoiseModel {
                one_qubit: one_qubit.map(|c| c.inner.clone()),
                two_qubit: two_qubit.map(|c| c.inner.clone()),
                readout: readout.map(|(a, b)| [a, b]),
            },
        })
    }
}

fn check_density_qubits(n_qubits: usize) -> PyResult<()> {
    if n_qubits.saturating_mul(2) >= usize::BITS as usize {
        return Err(PyValueError::new_err(format!(
            "n_qubits ({n_qubits}) is too large for a DensityMatrix (dimension overflow)"
        )));
    }
    Ok(())
}

/// A mixed state of `n` qubits as a density matrix: twice the qubits of a
/// statevector in memory. Runs unitary circuits, channels, and circuits
/// with a noise model after every gate.
#[pyclass(name = "DensityMatrix", module = "ketrs")]
pub(crate) struct PyDensityMatrix {
    inner: DensityMatrix,
    rng: StdRng,
}

#[pymethods]
impl PyDensityMatrix {
    /// |0…0⟩⟨0…0| on `n_qubits` qubits.
    #[new]
    #[pyo3(signature = (n_qubits, seed=None))]
    fn new(py: Python<'_>, n_qubits: &Bound<'_, PyAny>, seed: Option<u64>) -> PyResult<Self> {
        let n = if let Ok(n) = n_qubits.extract::<usize>() {
            n
        } else if n_qubits.extract::<Vec<usize>>().is_ok() {
            return Err(PyValueError::new_err(
                "DensityMatrix supports qubits (d=2) only; pass an integer n_qubits or use \
                 DensityMatrix.from_circuit(circuit, encoding='binary')",
            ));
        } else {
            n_qubits.extract::<usize>()?
        };
        check_density_qubits(n)?;
        Ok(PyDensityMatrix {
            inner: py.detach(|| DensityMatrix::zero(n)),
            rng: rng_from_seed(seed),
        })
    }

    /// Run `circuit` on `|0…0⟩⟨0…0|`, optionally applying `noise` after every gate.
    ///
    /// Pass `encoding="binary"` or `"gray"` to lower a mixed-dimension circuit
    /// to pure qubits automatically.
    #[staticmethod]
    #[pyo3(signature = (circuit, seed=None, noise=None, encoding=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        seed: Option<u64>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
        encoding: Option<&str>,
    ) -> PyResult<Self> {
        let circ = maybe_lower_circuit(&circuit.inner, encoding)?;
        check_density_qubits(circ.n_qubits())?;
        let inner = match noise {
            Some(noise) => {
                let n = &noise.inner;
                py.detach(|| DensityMatrix::from_noisy_circuit(&circ, n))
                    .map_err(to_py_err)?
            }
            None => py
                .detach(|| DensityMatrix::from_circuit(&circ))
                .map_err(to_py_err)?,
        };
        Ok(PyDensityMatrix {
            inner,
            rng: rng_from_seed(seed),
        })
    }

    /// |ψ⟩⟨ψ| for a complex statevector.
    #[staticmethod]
    #[pyo3(signature = (state, seed=None))]
    fn from_statevector(
        py: Python<'_>,
        state: PyRef<'_, PyStatevector>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let SvInner::Qubit(State::Complex(psi)) = &state.state else {
            return Err(PyValueError::new_err(
                "density matrices are built from complex128 qubit statevectors",
            ));
        };
        check_density_qubits(psi.n_qubits())?;
        Ok(PyDensityMatrix {
            inner: py.detach(|| DensityMatrix::from_statevector(psi)),
            rng: rng_from_seed(seed),
        })
    }

    /// A density matrix from a square complex array (not checked for being
    /// a valid state).
    #[staticmethod]
    #[pyo3(signature = (matrix, seed=None))]
    fn from_matrix(
        py: Python<'_>,
        matrix: PyReadonlyArray2<'_, C64>,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let dim = matrix.shape()[0];
        if matrix.shape()[1] != dim || !dim.is_power_of_two() {
            return Err(PyValueError::new_err(
                "expected a square array with a power-of-two size",
            ));
        }
        let n_qubits = dim.trailing_zeros() as usize;
        let rho: Cow<'_, [C64]> = if matrix.is_c_contiguous()
            && let Ok(slice) = matrix.as_slice()
        {
            if is_writeable(&matrix) {
                Cow::Owned(slice.to_vec())
            } else {
                Cow::Borrowed(slice)
            }
        } else {
            Cow::Owned(matrix.as_array().iter().copied().collect())
        };
        let inner = py
            .detach(|| DensityMatrix::from_matrix(n_qubits, &rho))
            .map_err(to_py_err)?;
        Ok(PyDensityMatrix {
            inner,
            rng: rng_from_seed(seed),
        })
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    fn __repr__(&self) -> String {
        format!("DensityMatrix(n_qubits={})", self.inner.n_qubits())
    }

    /// Independent copy of this density matrix.
    #[pyo3(signature = (seed=None))]
    fn copy(&self, py: Python<'_>, seed: Option<u64>) -> Self {
        PyDensityMatrix {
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

    /// Apply `circuit` in place (`ρ → UρU†`), optionally with `noise` after
    /// every gate. Dynamic circuits (measurements/resets/control flow) return
    /// the classical bits; unitary circuits return None.
    #[pyo3(signature = (circuit, noise=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let (rho, circ) = (&mut self.inner, &circuit.inner);
        if circ.is_unitary() {
            match noise {
                Some(noise) => {
                    let n = &noise.inner;
                    py.detach(|| rho.run_noisy(circ, n)).map_err(to_py_err)?;
                }
                None => py.detach(|| rho.run(circ)).map_err(to_py_err)?,
            }
            return Ok(None);
        }
        let rng = &mut self.rng;
        let noise_ref = noise.as_ref().map(|n| &n.inner);
        let bits = py
            .detach(|| rho.run_trajectory(circ, noise_ref, rng))
            .map_err(to_py_err)?;
        Ok(Some(bits.into_iter().map(usize::from).collect()))
    }

    /// Run `circuit` from this density matrix `shots` times (optionally with
    /// `noise`, including readout error) and return `{bitstring: count}`
    /// (classical bit 0 rightmost) for any number of classical bits.
    /// Leaves this state unchanged.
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
        let (rho, circ) = (&*inner, &circuit.inner);
        let noise_ref = noise.as_ref().map(|n| &n.inner);
        sample_counts_dict(py, rng, seed, |r| match noise_ref {
            Some(nm) => rho.sample_noisy(circ, nm, shots, r),
            None => rho.sample_circuit(circ, shots, r),
        })
    }

    /// Apply `channel` to `qubits`.
    fn apply_channel(
        &mut self,
        py: Python<'_>,
        channel: PyRef<'_, PyChannel>,
        qubits: Vec<usize>,
    ) -> PyResult<()> {
        let (rho, ch) = (&mut self.inner, &channel.inner);
        py.detach(|| rho.apply_channel(ch, &qubits))
            .map_err(to_py_err)
    }

    /// The matrix as a 2-D complex array.
    fn to_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<C64>>> {
        check_density_qubits(self.inner.n_qubits())?;
        let dim = 1usize << self.inner.n_qubits();
        let mat = py.detach(|| self.inner.to_matrix());
        PyArray1::from_vec(py, mat).reshape([dim, dim])
    }

    /// Measurement probability of each basis state.
    fn probabilities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let probs = py.detach(|| self.inner.probabilities());
        PyArray1::from_vec(py, probs)
    }

    /// `Tr(ρH)` for a single observable (`float`) or a sequence of observables
    /// (`ndarray[(m,)]`). Accepts `PauliSum`, labels, or `(label, coeff)` pairs.
    fn expectation(&self, py: Python<'_>, observable: ObservableInput) -> PyResult<Py<PyAny>> {
        match observable {
            ObservableInput::Single(obs) => {
                let sum = obs.into_sum()?;
                let val = py
                    .detach(|| self.inner.expectation(&sum))
                    .map_err(to_py_err)?;
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(obs_list) => {
                let sums: Vec<_> = obs_list
                    .into_iter()
                    .map(Observable::into_sum)
                    .collect::<PyResult<_>>()?;
                let vals = py
                    .detach(|| self.inner.expectations(&sums))
                    .map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// Tr ρ.
    fn trace(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.trace())
    }

    /// Tr ρ².
    fn purity(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.purity())
    }

    /// ⟨ψ|ρ|ψ⟩ for a complex statevector.
    fn fidelity(&self, py: Python<'_>, state: PyRef<'_, PyStatevector>) -> PyResult<f64> {
        let SvInner::Qubit(State::Complex(psi)) = &state.state else {
            return Err(PyValueError::new_err(
                "expected a complex128 qubit statevector",
            ));
        };
        py.detach(|| self.inner.fidelity(psi)).map_err(to_py_err)
    }

    /// Probability that measuring `qubit` gives 1.
    fn probability_one(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
        py.detach(|| self.inner.probability_one(qubit))
            .map_err(to_py_err)
    }

    /// Measure `qubit` in the computational basis, collapsing `ρ`. Returns `0` or `1`.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<usize> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let one = py.detach(|| inner.measure(qubit, r)).map_err(to_py_err)?;
        Ok(usize::from(one))
    }

    /// Measure `qubit` and reset it to `|0⟩⟨0|`.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        py.detach(|| inner.reset(qubit, r)).map_err(to_py_err)
    }

    /// Draw `shots` basis-state indices without modifying the density matrix.
    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> Bound<'py, PyArray1<usize>> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let samples = py.detach(|| inner.sample(shots, r));
        PyArray1::from_vec(py, samples)
    }

    /// Counts of `shots` measurements of every qubit, as bitstrings with
    /// qubit 0 rightmost.
    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let Self { inner, rng } = self;
        sample_counts_dict(py, rng, seed, |r| Ok(inner.sample_counts(shots, r)))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyChannel>()?;
    m.add_class::<PyNoiseModel>()?;
    m.add_class::<PyDensityMatrix>()
}
