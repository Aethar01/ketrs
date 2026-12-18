//! Python bindings for GPU statevectors.

use super::density::PyNoiseModel;
use super::{
    IntoPyResult, Observable, ObservableInput, ParamsInput, PyCircuit, PyStatevector, State,
    copy_rng, extract_params_input, grads_to_array3, is_writeable, matrix_to_array2,
    maybe_lower_circuit, pick_rng, rng_from_seed, sample_counts_dict, to_py_err,
};
use ketrs::{
    Circuit, Complex32 as C32, Complex64 as C64, GpuContext, GpuPrecision, GpuStatevector, PauliSum,
};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

/// One GPU context per process, created on first use.
pub(crate) fn context() -> PyResult<Arc<GpuContext>> {
    static CONTEXT: OnceLock<Result<Arc<GpuContext>, String>> = OnceLock::new();
    CONTEXT
        .get_or_init(|| GpuContext::new().map_err(|e| e.to_string()))
        .clone()
        .map_err(PyRuntimeError::new_err)
}

/// The precision for `dtype`: `"complex"` / `"complex128"`, `"complex64"`,
/// `"real"` / `"float64"`, `"float32"`, or `None` for the GPU's best complex
/// precision.
fn precision(ctx: &GpuContext, dtype: Option<&str>) -> PyResult<GpuPrecision> {
    match dtype {
        None if ctx.supports_f64() => Ok(GpuPrecision::Double),
        None => Ok(GpuPrecision::Single),
        Some("complex" | "complex128") => Ok(GpuPrecision::Double),
        Some("complex64") => Ok(GpuPrecision::Single),
        Some("real" | "float64") => Ok(GpuPrecision::RealDouble),
        Some("float32") => Ok(GpuPrecision::RealSingle),
        Some(other) => Err(PyValueError::new_err(format!(
            "GPU dtype must be 'complex128', 'complex64', 'float64' ('real'), or 'float32', got {other:?}"
        ))),
    }
}

/// The name of the GPU ketrs would use, or None if there is no Vulkan GPU.
#[pyfunction]
fn gpu_device(py: Python<'_>) -> Option<String> {
    py.detach(|| context().ok().map(|ctx| ctx.device_name().to_owned()))
}

/// A statevector in GPU memory, simulated with Vulkan compute on any NVIDIA,
/// AMD, Intel, or Apple Silicon GPU. Needs only the system's Vulkan driver.
///
/// Supports the same four dtypes as CPU `Statevector`:
/// - `"complex128"` (`"complex"`): 16 B/amp (needs 64-bit floats; default where supported)
/// - `"complex64"`: 8 B/amp, works on any GPU
/// - `"float64"` (`"real"`): 8 B/amp, real circuits only (needs 64-bit floats)
/// - `"float32"`: 4 B/amp, real circuits only, works on any GPU
#[pyclass(name = "GpuStatevector", module = "ketrs", unsendable)]
struct PyGpuStatevector {
    inner: GpuStatevector,
    rng: StdRng,
}

#[pymethods]
impl PyGpuStatevector {
    /// `|0…0⟩` on `n_qubits` qubits. States larger than one GPU buffer are
    /// split across multiple buffers automatically (bounded only by VRAM).
    #[new]
    #[pyo3(signature = (n_qubits, seed=None, dtype=None))]
    fn new(
        py: Python<'_>,
        n_qubits: usize,
        seed: Option<u64>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let ctx = py.detach(context)?;
        let precision = precision(&ctx, dtype)?;
        let inner = py
            .detach(|| GpuStatevector::zero_with_precision(&ctx, n_qubits, precision))
            .map_err(to_py_err)?;
        Ok(PyGpuStatevector {
            inner,
            rng: rng_from_seed(seed),
        })
    }

    /// Run `circuit` on `|0…0⟩`, optionally following a noisy trajectory under `noise`.
    ///
    /// Pass `encoding="binary"` or `"gray"` to lower a mixed-dimension circuit
    /// to pure qubits automatically.
    #[staticmethod]
    #[pyo3(signature = (circuit, seed=None, dtype=None, noise=None, encoding=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        seed: Option<u64>,
        dtype: Option<&str>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
        encoding: Option<&str>,
    ) -> PyResult<Self> {
        let circ = maybe_lower_circuit(&circuit.inner, encoding)?;
        let ctx = py.detach(context)?;
        let precision = precision(&ctx, dtype)?;
        let circ_ref: &Circuit = &circ;
        let mut rng = rng_from_seed(seed);
        let noise_ref = noise.as_ref().map(|n| &n.inner);
        let inner = py
            .detach(|| {
                let mut state =
                    GpuStatevector::zero_with_precision(&ctx, circ_ref.n_qubits(), precision)?;
                match noise_ref {
                    Some(nm) => {
                        state.run_noisy(circ_ref, nm, &mut rng)?;
                    }
                    None => state.run(circ_ref)?,
                }
                Ok::<_, ketrs::Error>(state)
            })
            .map_err(to_py_err)?;
        Ok(PyGpuStatevector { inner, rng })
    }

    /// Upload a 1-D amplitude array (`complex128`, `complex64`, `float64`, or
    /// `float32`) whose length is a power of two.
    ///
    /// When `dtype` is omitted, inferred from the array's dtype (narrowing
    /// `complex128`/`float64` to single precision automatically if the GPU
    /// lacks 64-bit floats).
    #[staticmethod]
    #[pyo3(signature = (amplitudes, seed=None, dtype=None))]
    fn from_amplitudes(
        py: Python<'_>,
        amplitudes: &Bound<'_, PyAny>,
        seed: Option<u64>,
        dtype: Option<&str>,
    ) -> PyResult<Self> {
        let ctx = py.detach(context)?;
        if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, C64>>() {
            let amps: Cow<'_, [C64]> = match arr.as_slice() {
                Ok(slice) if !is_writeable(&arr) => Cow::Borrowed(slice),
                Ok(slice) => Cow::Owned(slice.to_vec()),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            };
            let prec = precision(&ctx, dtype)?;
            let inner = py
                .detach(|| GpuStatevector::from_amplitudes_with_precision(&ctx, &amps, prec))
                .map_err(to_py_err)?;
            return Ok(PyGpuStatevector {
                inner,
                rng: rng_from_seed(seed),
            });
        }
        if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, C32>>() {
            let raw: Cow<'_, [C32]> = match arr.as_slice() {
                Ok(slice) if !is_writeable(&arr) => Cow::Borrowed(slice),
                Ok(slice) => Cow::Owned(slice.to_vec()),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            };
            let prec = match dtype {
                None => GpuPrecision::Single,
                Some(_) => precision(&ctx, dtype)?,
            };
            let inner = py
                .detach(|| {
                    let amps: Vec<C64> = raw
                        .iter()
                        .map(|c| C64::new(c.re as f64, c.im as f64))
                        .collect();
                    GpuStatevector::from_amplitudes_with_precision(&ctx, &amps, prec)
                })
                .map_err(to_py_err)?;
            return Ok(PyGpuStatevector {
                inner,
                rng: rng_from_seed(seed),
            });
        }
        if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, f64>>() {
            let amps: Cow<'_, [f64]> = match arr.as_slice() {
                Ok(slice) if !is_writeable(&arr) => Cow::Borrowed(slice),
                Ok(slice) => Cow::Owned(slice.to_vec()),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            };
            let prec = match dtype {
                None if ctx.supports_f64() => GpuPrecision::RealDouble,
                None => GpuPrecision::RealSingle,
                Some(_) => precision(&ctx, dtype)?,
            };
            let inner = py
                .detach(|| GpuStatevector::from_real_amplitudes_with_precision(&ctx, &amps, prec))
                .map_err(to_py_err)?;
            return Ok(PyGpuStatevector {
                inner,
                rng: rng_from_seed(seed),
            });
        }
        if let Ok(arr) = amplitudes.extract::<PyReadonlyArray1<'_, f32>>() {
            let raw: Cow<'_, [f32]> = match arr.as_slice() {
                Ok(slice) if !is_writeable(&arr) => Cow::Borrowed(slice),
                Ok(slice) => Cow::Owned(slice.to_vec()),
                Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
            };
            let prec = match dtype {
                None => GpuPrecision::RealSingle,
                Some(_) => precision(&ctx, dtype)?,
            };
            let inner = py
                .detach(|| {
                    let amps: Vec<f64> = raw.iter().map(|&v| v as f64).collect();
                    GpuStatevector::from_real_amplitudes_with_precision(&ctx, &amps, prec)
                })
                .map_err(to_py_err)?;
            return Ok(PyGpuStatevector {
                inner,
                rng: rng_from_seed(seed),
            });
        }
        Err(PyValueError::new_err(
            "amplitudes must be a 1-D float32, float64, complex64, or complex128 NumPy array",
        ))
    }

    /// `"complex128"`, `"complex64"`, `"float64"`, or `"float32"`.
    #[getter]
    fn dtype(&self) -> &'static str {
        match self.inner.precision() {
            GpuPrecision::Double => "complex128",
            GpuPrecision::Single => "complex64",
            GpuPrecision::RealDouble => "float64",
            GpuPrecision::RealSingle => "float32",
        }
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    /// The GPU this state lives on.
    #[getter]
    fn device(&self) -> String {
        self.inner.context().device_name().to_owned()
    }

    fn __repr__(&self) -> String {
        format!(
            "GpuStatevector(n_qubits={}, dtype={}, device={:?})",
            self.inner.n_qubits(),
            self.dtype(),
            self.inner.context().device_name()
        )
    }

    /// Apply `circuit`, which must have the same width, optionally with a
    /// `NoiseModel` (quantum trajectory). Dynamic circuits return classical
    /// bits; unitary circuits return None.
    #[pyo3(signature = (circuit, noise=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let (state, circ) = (&mut self.inner, &circuit.inner);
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

    /// Run `circuit` from this state `shots` times (optionally with `noise`)
    /// and count the final classical bits, as bitstrings with bit 0 rightmost
    /// (as in Qiskit's counts). Works for any number of classical bits.
    /// The state itself is unchanged.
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

    /// Download the amplitudes in the state's native dtype (`complex128`,
    /// `complex64`, `float64`, or `float32`), matching CPU `Statevector`.
    fn amplitudes(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.precision() {
            GpuPrecision::Double => {
                let amps = py.detach(|| self.inner.amplitudes()).map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, amps).into_any().unbind())
            }
            GpuPrecision::Single => {
                let amps = py
                    .detach(|| self.inner.amplitudes_c32())
                    .map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, amps).into_any().unbind())
            }
            GpuPrecision::RealDouble => {
                let amps = py
                    .detach(|| self.inner.amplitudes_real())
                    .map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, amps).into_any().unbind())
            }
            GpuPrecision::RealSingle => {
                let amps = py
                    .detach(|| self.inner.amplitudes_f32())
                    .map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, amps).into_any().unbind())
            }
        }
    }

    /// Download into a CPU `Statevector`, preserving the active dtype.
    #[pyo3(signature = (seed=None))]
    fn to_statevector(&self, py: Python<'_>, seed: Option<u64>) -> PyResult<PyStatevector> {
        let state = match self.inner.precision() {
            GpuPrecision::Double => State::Complex(
                py.detach(|| self.inner.to_statevector())
                    .map_err(to_py_err)?,
            ),
            GpuPrecision::Single => State::Complex32(
                py.detach(|| self.inner.to_statevector32())
                    .map_err(to_py_err)?,
            ),
            GpuPrecision::RealDouble => State::Real(
                py.detach(|| self.inner.to_real_statevector())
                    .map_err(to_py_err)?,
            ),
            GpuPrecision::RealSingle => State::Real32(
                py.detach(|| self.inner.to_real_statevector32())
                    .map_err(to_py_err)?,
            ),
        };
        Ok(PyStatevector::wrap(state, rng_from_seed(seed)))
    }

    /// `⟨ψ|H|ψ⟩` on the GPU for a single observable (`float`) or a sequence of
    /// observables (`ndarray[(m,)]`). Only partial sums are downloaded.
    fn expectation(&mut self, py: Python<'_>, observable: ObservableInput) -> PyResult<Py<PyAny>> {
        let state = &mut self.inner;
        match observable {
            ObservableInput::Single(obs) => {
                let sum = obs.into_sum()?;
                let val = py.detach(|| state.expectation(&sum)).map_err(to_py_err)?;
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(obs_list) => {
                let sums: Vec<PauliSum> = obs_list
                    .into_iter()
                    .map(Observable::into_sum)
                    .collect::<PyResult<_>>()?;
                let vals = py.detach(|| state.expectations(&sums)).map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// Evolve by exp(-iHt) exactly (Krylov time-stepping) on the GPU,
    /// needing room for three more statevectors.
    fn evolve(&mut self, py: Python<'_>, hamiltonian: Observable, time: f64) -> PyResult<()> {
        let sum = hamiltonian.into_sum()?;
        let state = &mut self.inner;
        py.detach(|| state.evolve(&sum, time)).map_err(to_py_err)
    }

    /// Apply a linear operator on the GPU, returning `H|ψ⟩` as a new `GpuStatevector`.
    fn apply_operator(&mut self, py: Python<'_>, operator: Observable) -> PyResult<Self> {
        let sum = operator.into_sum()?;
        let state = &mut self.inner;
        let applied = py
            .detach(|| state.apply_pauli_sum(&sum))
            .map_err(to_py_err)?;
        Ok(PyGpuStatevector {
            inner: applied,
            rng: self.rng.clone(),
        })
    }

    /// Return a copy of this state on the same GPU.
    #[pyo3(signature = (seed=None))]
    fn copy(&self, py: Python<'_>, seed: Option<u64>) -> PyResult<Self> {
        let state = &self.inner;
        let cloned = py.detach(|| state.try_clone()).py_err()?;
        Ok(PyGpuStatevector {
            inner: cloned,
            rng: copy_rng(&self.rng, seed),
        })
    }

    fn __copy__(&self, py: Python<'_>) -> PyResult<Self> {
        self.copy(py, None)
    }

    fn __deepcopy__(&self, py: Python<'_>, memo: &Bound<'_, PyAny>) -> PyResult<Self> {
        let _ = memo;
        self.copy(py, None)
    }

    /// `⟨ψ(θ)|H|ψ(θ)⟩` and its exact adjoint gradient on the GPU.
    ///
    /// Accepts 1-D `(p,)` or 2-D `(b, p)` parameters and a single observable or
    /// a sequence of `m` observables:
    /// - `(p,)` + single → `(float, ndarray[(p,)])`
    /// - `(p,)` + `m` observables → `(ndarray[(m,)], ndarray[(m, p)])`
    /// - `(b, p)` + single → `(ndarray[(b,)], ndarray[(b, p)])`
    /// - `(b, p)` + `m` observables → `(ndarray[(b, m)], ndarray[(b, m, p)])`
    fn expectation_gradient(
        &self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        parameters: &Bound<'_, PyAny>,
        observable: ObservableInput,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (state, circ) = (&self.inner, &circuit.inner);
        let n_params = circ.n_parameters();
        let params = extract_params_input(parameters, n_params)?;
        match (params, observable) {
            (ParamsInput::Single(p), ObservableInput::Single(obs)) => {
                let sum = obs.into_sum()?;
                let (value, gradient) = py
                    .detach(|| state.expectation_gradient(circ, &p, &sum))
                    .map_err(to_py_err)?;
                Ok((
                    value.into_pyobject(py)?.into_any().unbind(),
                    PyArray1::from_vec(py, gradient).into_any().unbind(),
                ))
            }
            (ParamsInput::Single(p), ObservableInput::Many(obs_list)) => {
                let sums: Vec<PauliSum> = obs_list
                    .into_iter()
                    .map(Observable::into_sum)
                    .collect::<PyResult<_>>()?;
                let sum_refs: Vec<&PauliSum> = sums.iter().collect();
                let (values, grads) = py
                    .detach(|| state.expectations_gradient(circ, &p, &sum_refs))
                    .map_err(to_py_err)?;
                Ok((
                    PyArray1::from_vec(py, values).into_any().unbind(),
                    matrix_to_array2(py, grads, n_params)?.into_any().unbind(),
                ))
            }
            (ParamsInput::Batch(batch), ObservableInput::Single(obs)) => {
                let batch_refs: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
                let sum = obs.into_sum()?;
                let (values, grads) = py
                    .detach(|| state.expectation_gradient_batch(circ, &batch_refs, &sum))
                    .map_err(to_py_err)?;
                Ok((
                    PyArray1::from_vec(py, values).into_any().unbind(),
                    matrix_to_array2(py, grads, n_params)?.into_any().unbind(),
                ))
            }
            (ParamsInput::Batch(batch), ObservableInput::Many(obs_list)) => {
                let n_obs = obs_list.len();
                let batch_refs: Vec<&[f64]> = batch.iter().map(Vec::as_slice).collect();
                let sums: Vec<PauliSum> = obs_list
                    .into_iter()
                    .map(Observable::into_sum)
                    .collect::<PyResult<_>>()?;
                let sum_refs: Vec<&PauliSum> = sums.iter().collect();
                let (values, grads) = py
                    .detach(|| state.expectations_gradient_batch(circ, &batch_refs, &sum_refs))
                    .map_err(to_py_err)?;
                Ok((
                    matrix_to_array2(py, values, n_obs)?.into_any().unbind(),
                    grads_to_array3(py, grads, n_obs, n_params)?
                        .into_any()
                        .unbind(),
                ))
            }
        }
    }

    /// Gradient of a real loss of the output of `circuit` on the GPU; see
    /// `Statevector.adjoint_gradient`.
    #[staticmethod]
    fn adjoint_gradient<'py>(
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        parameters: Vec<f64>,
        final_state: PyRef<'_, PyGpuStatevector>,
        cotangent: PyRef<'_, PyGpuStatevector>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (circ, f, c) = (&circuit.inner, &final_state.inner, &cotangent.inner);
        let gradient = py
            .detach(|| GpuStatevector::adjoint_gradient(circ, &parameters, f, c))
            .map_err(to_py_err)?;
        Ok(PyArray1::from_vec(py, gradient))
    }

    /// `⟨ψ|ψ⟩`, computed on the GPU.
    fn norm_sqr(&mut self, py: Python<'_>) -> PyResult<f64> {
        let state = &mut self.inner;
        py.detach(|| state.norm_sqr()).map_err(to_py_err)
    }

    /// Probability that measuring `qubit` gives 1, computed on the GPU.
    fn probability_one(&mut self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
        let state = &mut self.inner;
        py.detach(|| state.probability_one(qubit))
            .map_err(to_py_err)
    }

    /// Measure `qubit`, collapsing the state on the GPU. Returns `0` or `1`.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<usize> {
        let (state, rng) = (&mut self.inner, &mut self.rng);
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let one = py.detach(|| state.measure(qubit, r)).map_err(to_py_err)?;
        Ok(usize::from(one))
    }

    /// Measure `qubit` and reset it to `|0⟩` on the GPU.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let (state, rng) = (&mut self.inner, &mut self.rng);
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        py.detach(|| state.reset(qubit, r)).map_err(to_py_err)
    }

    /// Draw `shots` basis-state indices on the GPU, without changing the
    /// state; only the sampled blocks of amplitudes are downloaded.
    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        let (state, rng) = (&mut self.inner, &mut self.rng);
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let samples = py.detach(|| state.sample(shots, r)).py_err()?;
        Ok(PyArray1::from_vec(py, samples))
    }

    /// Counts keyed by bitstring, most significant qubit first.
    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (state, rng) = (&mut self.inner, &mut self.rng);
        sample_counts_dict(py, rng, seed, |r| state.sample_counts(shots, r))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyGpuStatevector>()?;
    m.add_function(wrap_pyfunction!(gpu_device, m)?)
}
