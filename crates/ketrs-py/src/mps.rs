//! Python bindings for matrix product states.

use super::density::PyNoiseModel;
use super::{
    CircuitSpec, Observable, ObservableInput, ParamsInput, PyCircuit, PyStatevector, State,
    clbit_string_counts, extract_params_input, grads_to_array3, matrix_to_array2,
    maybe_lower_circuit, pick_rng, qudit, rng_from_seed, to_py_err,
};
use ketrs::{
    Charge, Complex64 as C64, DmrgOptions, Mps, MpsOptions, PauliSum, PeriodicMps,
    QuditDmrgOptions, QuditMps, QuditStatevector, QuditTdvpOptions, QuditTdvpStepOptions,
    Statevector,
};
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence, PyTuple};
use rand::Rng;
use rand::rngs::StdRng;

/// Internal storage behind the unified Python `MPS`.
/// Pure-qubit (`d = 2`) chains run on the specialised `Mps` (charges, Vulkan
/// FP64 GPU sweeps, TEBD); mixed-dimension chains and general `MPO`
/// operations run on `QuditMps`.
#[derive(Clone)]
enum MpsInner {
    Qubit(Mps),
    Qudit(QuditMps),
}

impl MpsInner {
    fn dims(&self) -> Vec<usize> {
        match self {
            MpsInner::Qubit(m) => vec![2; m.n_qubits()],
            MpsInner::Qudit(q) => q.dims(),
        }
    }

    fn promote_to_qudit(&mut self) -> PyResult<&mut QuditMps> {
        if let MpsInner::Qubit(m) = self {
            let q = m.to_qudit_mps().map_err(to_py_err)?;
            *self = MpsInner::Qudit(q);
        }
        match self {
            MpsInner::Qudit(q) => Ok(q),
            MpsInner::Qubit(_) => unreachable!(),
        }
    }

    fn as_qudit_clone(&self) -> PyResult<QuditMps> {
        match self {
            MpsInner::Qudit(q) => Ok(q.clone()),
            MpsInner::Qubit(m) => m.to_qudit_mps().map_err(to_py_err),
        }
    }
}

/// A matrix product state on `n` qubits (`d = 2`, default) or mixed-dimension
/// qudits (`dims = [d_0, d_1, ...]`). Memory and time grow with bond dimension
/// rather than `∏ d_i`.
///
/// Pure-qubit chains use the specialised `d = 2` kernel (conserved `U(1)`/`Z_n`
/// charges, TEBD, Vulkan FP64 GPU sweeps). Mixed-dimension chains and general
/// `Operator`/`MPO` solvers automatically run on the sparse-MPO qudit
/// engine with automatic real `f64` fast-path and auto 2-site vs GSE-1-site
/// DMRG/TDVP.
#[pyclass(name = "MPS", module = "ketrs")]
pub(crate) struct PyMps {
    inner: MpsInner,
    rng: StdRng,
}

impl PyMps {
    pub(crate) fn wrap_qudit(inner: QuditMps, rng: StdRng) -> Self {
        PyMps {
            inner: MpsInner::Qudit(inner),
            rng,
        }
    }

    pub(crate) fn as_qudit_clone(&self) -> PyResult<QuditMps> {
        self.inner.as_qudit_clone()
    }
}

/// A conserved additive charge for `MPS.with_charges`: U(1), or Z_n
/// (added modulo n), with a value for each qubit state. A basis state's
/// charge is the sum of its qubits' values.
///
/// Particle number on n qubits is `Charge.weights([1] * n)`, its parity
/// `Charge.modulo(2, [(0, 1)] * n)`, and `2 S^z` is
/// `Charge.u1([(1, -1)] * n)`.
#[pyclass(name = "Charge", module = "ketrs", frozen, from_py_object)]
#[derive(Clone)]
struct PyCharge {
    inner: Charge,
}

#[pymethods]
impl PyCharge {
    /// A U(1) charge with `values[q] = (value of |0⟩, value of |1⟩)` for
    /// each qubit q.
    #[staticmethod]
    fn u1(values: Vec<(i64, i64)>) -> Self {
        PyCharge {
            inner: Charge::u1(values.into_iter().map(|(a, b)| [a, b]).collect()),
        }
    }

    /// A Z_n charge (n ≥ 1), values as for `u1`, added modulo n.
    #[staticmethod]
    fn modulo(n: u32, values: Vec<(i64, i64)>) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("Z_n needs n ≥ 1"));
        }
        Ok(PyCharge {
            inner: Charge::modulo(n, values.into_iter().map(|(a, b)| [a, b]).collect()),
        })
    }

    /// A U(1) charge counting `weights[q]` for each qubit q in |1⟩.
    #[staticmethod]
    fn weights(weights: Vec<i64>) -> Self {
        PyCharge {
            inner: Charge::weights(weights),
        }
    }

    /// n for a Z_n charge, None for U(1).
    #[getter]
    fn modulus(&self) -> Option<u32> {
        self.inner.modulus()
    }

    /// `(value of |0⟩, value of |1⟩)` for each qubit.
    #[getter]
    fn values(&self) -> Vec<(i64, i64)> {
        self.inner.values().iter().map(|v| (v[0], v[1])).collect()
    }

    fn __repr__(&self) -> String {
        let kind = match self.inner.modulus() {
            Some(n) => format!("Z_{n}"),
            None => "U(1)".into(),
        };
        format!("Charge({kind}, {} qubits)", self.inner.values().len())
    }
}

/// A bond's sectors: `(charges of the qubits to its left, dimension)`.
type BondSectors = Vec<(Vec<i64>, usize)>;

fn options(max_bond: usize, cutoff: f64) -> PyResult<MpsOptions> {
    if max_bond == 0 {
        return Err(PyValueError::new_err("max_bond must be at least 1"));
    }
    Ok(MpsOptions { max_bond, cutoff })
}

/// Basis configuration given as a Qiskit-style bitstring (qubit 0 rightmost),
/// a little-endian integer index, or a per-site index sequence `[p_0, …, p_{n-1}]`.
#[derive(FromPyObject)]
enum BasisState {
    Bitstring(String),
    Index(usize),
    Indices(Vec<usize>),
}

impl BasisState {
    fn bits(&self, n: usize) -> PyResult<Vec<bool>> {
        match self {
            BasisState::Bitstring(s) => {
                if s.len() != n || !s.chars().all(|c| c == '0' || c == '1') {
                    return Err(PyValueError::new_err(format!("expected {n} binary digits")));
                }
                Ok(s.chars().rev().map(|c| c == '1').collect())
            }
            BasisState::Index(i) => {
                if n < usize::BITS as usize && *i >> n != 0 {
                    return Err(PyValueError::new_err("index out of range"));
                }
                Ok((0..n)
                    .map(|q| q < usize::BITS as usize && i >> q & 1 == 1)
                    .collect())
            }
            BasisState::Indices(v) => {
                if v.len() != n {
                    return Err(PyValueError::new_err(format!("expected {n} site indices")));
                }
                v.iter()
                    .enumerate()
                    .map(|(q, &p)| match p {
                        0 => Ok(false),
                        1 => Ok(true),
                        _ => Err(PyValueError::new_err(format!(
                            "site {q} index {p} out of range for dimension 2"
                        ))),
                    })
                    .collect()
            }
        }
    }

    fn site_indices(&self, dims: &[usize]) -> PyResult<Vec<usize>> {
        let n = dims.len();
        match self {
            BasisState::Indices(v) => {
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "expected {n} site indices, got {}",
                        v.len()
                    )));
                }
                for (i, (&p, &d)) in v.iter().zip(dims.iter()).enumerate() {
                    if p >= d {
                        return Err(PyValueError::new_err(format!(
                            "site {i} index {p} out of range for dimension {d}"
                        )));
                    }
                }
                Ok(v.clone())
            }
            BasisState::Index(idx) => {
                let mut rem = *idx;
                let mut out = Vec::with_capacity(n);
                for &d in dims {
                    out.push(rem % d);
                    rem /= d;
                }
                if rem != 0 {
                    return Err(PyValueError::new_err("index out of range"));
                }
                Ok(out)
            }
            BasisState::Bitstring(_) => {
                if !dims.iter().all(|&d| d == 2) {
                    return Err(PyValueError::new_err(
                        "bitstring basis states require qubit (d=2) sites; pass a list of site \
                         indices [p_0, ...] or integer index",
                    ));
                }
                Ok(self.bits(n)?.into_iter().map(usize::from).collect())
            }
        }
    }
}

/// The qubits of `MPS.project`: one qubit, or `(qubit, outcome)` pairs.
#[derive(FromPyObject)]
enum Projection {
    One(usize),
    Many(Vec<(usize, u8)>),
}

#[pymethods]
impl PyMps {
    /// `|0…0⟩` on `n_qubits` qubits (default `d = 2`) or mixed-dimension sites `dims`.
    #[new]
    #[pyo3(signature = (n_qubits=None, max_bond=64, cutoff=1e-14, seed=None, *, dims=None, gpu=false))]
    fn new(
        py: Python<'_>,
        n_qubits: Option<CircuitSpec>,
        max_bond: usize,
        cutoff: f64,
        seed: Option<u64>,
        dims: Option<Vec<usize>>,
        gpu: bool,
    ) -> PyResult<Self> {
        let opts = options(max_bond, cutoff)?;
        let inner = match (n_qubits, dims) {
            (Some(CircuitSpec::Count(n)), None) => {
                if n == 0 {
                    return Err(PyValueError::new_err("an MPS needs at least one qubit"));
                }
                MpsInner::Qubit(Mps::zero(n, opts))
            }
            (Some(CircuitSpec::Dims(d)), None) | (None, Some(d)) => {
                if d.is_empty() {
                    return Err(PyValueError::new_err("an MPS needs at least one site"));
                }
                if d.iter().all(|&x| x == 2) {
                    MpsInner::Qubit(Mps::zero(d.len(), opts))
                } else {
                    let zeros = vec![0usize; d.len()];
                    let mut q = QuditMps::product_state(&d, &zeros).map_err(to_py_err)?;
                    q.set_truncation(max_bond, cutoff).map_err(to_py_err)?;
                    MpsInner::Qudit(q)
                }
            }
            (None, None) => {
                return Err(PyValueError::new_err(
                    "MPS requires either n_qubits (int) or dims (sequence of ints)",
                ));
            }
            (Some(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "pass either positional n_qubits/dims or keyword dims=, not both",
                ));
            }
        };
        let mut mps = PyMps {
            inner,
            rng: rng_from_seed(seed),
        };
        if gpu {
            mps.set_gpu(py, true)?;
        }
        Ok(mps)
    }

    /// Run `circuit` on `|0…0⟩` (dispatches automatically between the qubit
    /// `Mps` fast path and the mixed-dimension `QuditMps` engine), optionally
    /// following a noisy trajectory under `noise`.
    #[staticmethod]
    #[pyo3(signature = (circuit, max_bond=64, cutoff=1e-14, seed=None, *, gpu=false, noise=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        max_bond: usize,
        cutoff: f64,
        seed: Option<u64>,
        gpu: bool,
        noise: Option<PyRef<'_, PyNoiseModel>>,
    ) -> PyResult<Self> {
        let opts = options(max_bond, cutoff)?;
        let circ = &circuit.inner;
        let mut rng = rng_from_seed(seed);
        let inner = if circ.is_qubit_only() {
            if let Some(noise) = noise {
                let nm = &noise.inner;
                let m = py
                    .detach(|| {
                        let mut mps = Mps::zero(circ.n_qubits(), opts);
                        mps.run_noisy(circ, nm, &mut rng)?;
                        Ok::<_, ketrs::Error>(mps)
                    })
                    .map_err(to_py_err)?;
                MpsInner::Qubit(m)
            } else {
                MpsInner::Qubit(
                    py.detach(|| Mps::from_circuit(circ, opts))
                        .map_err(to_py_err)?,
                )
            }
        } else {
            if noise.is_some() {
                return Err(PyValueError::new_err(
                    "NoiseModel is only supported on qubit (d=2) MPS and circuits",
                ));
            }
            MpsInner::Qudit(
                py.detach(|| QuditMps::from_circuit(circ, max_bond, cutoff))
                    .map_err(to_py_err)?,
            )
        };
        let mut mps = PyMps { inner, rng };
        if gpu {
            mps.set_gpu(py, true)?;
        }
        Ok(mps)
    }

    /// Computational-basis product state `|indices[0], …, indices[n-1]⟩` for
    /// arbitrary per-site dimensions `dims`.
    #[staticmethod]
    #[pyo3(signature = (dims, indices, max_bond=64, cutoff=1e-12, seed=None, *, gpu=false))]
    fn product_state(
        py: Python<'_>,
        dims: Vec<usize>,
        indices: Vec<usize>,
        max_bond: usize,
        cutoff: f64,
        seed: Option<u64>,
        gpu: bool,
    ) -> PyResult<Self> {
        let opts = options(max_bond, cutoff)?;
        if !dims.is_empty() && dims.iter().all(|&d| d == 2) {
            if indices.len() != dims.len() {
                return Err(PyValueError::new_err(format!(
                    "expected {} basis indices, got {}",
                    dims.len(),
                    indices.len()
                )));
            }
            let mut circ = ketrs::Circuit::new(dims.len());
            for (q, &idx) in indices.iter().enumerate() {
                if idx >= 2 {
                    return Err(PyValueError::new_err(format!(
                        "site {q} index {idx} out of range for dimension 2"
                    )));
                }
                if idx == 1 {
                    circ.x(q);
                }
            }
            let mps = Mps::from_circuit(&circ, opts).map_err(to_py_err)?;
            let mut out = PyMps {
                inner: MpsInner::Qubit(mps),
                rng: rng_from_seed(seed),
            };
            if gpu {
                out.set_gpu(py, true)?;
            }
            return Ok(out);
        }
        let mut q = QuditMps::product_state(&dims, &indices).map_err(to_py_err)?;
        q.set_truncation(max_bond, cutoff).map_err(to_py_err)?;
        let mut out = PyMps {
            inner: MpsInner::Qudit(q),
            rng: rng_from_seed(seed),
        };
        if gpu {
            out.set_gpu(py, true)?;
        }
        Ok(out)
    }

    /// Construct from per-site 3D NumPy tensors `(chi_L, d_i, chi_R)`.
    #[staticmethod]
    #[pyo3(signature = (tensors, seed=None))]
    fn from_tensors(tensors: &Bound<'_, PySequence>, seed: Option<u64>) -> PyResult<Self> {
        let q = qudit::build_mps_from_py_tensors(tensors)?;
        Ok(PyMps {
            inner: MpsInner::Qudit(q),
            rng: rng_from_seed(seed),
        })
    }

    /// A random normalised MPS with bonds up to `bond`. Accepts either
    /// `n_qubits` (`int`) or mixed-dimension `dims` (`Sequence[int]`).
    #[staticmethod]
    #[pyo3(signature = (n_qubits, bond=8, seed=0, max_bond=64, cutoff=1e-14, real=true, *, gpu=false))]
    #[allow(clippy::too_many_arguments)]
    fn random(
        py: Python<'_>,
        n_qubits: CircuitSpec,
        bond: usize,
        seed: u64,
        max_bond: usize,
        cutoff: f64,
        real: bool,
        gpu: bool,
    ) -> PyResult<Self> {
        if bond == 0 {
            return Err(PyValueError::new_err("need at least one bond"));
        }
        let opts = options(max_bond, cutoff)?;
        let inner = match n_qubits {
            CircuitSpec::Count(n) => {
                if n == 0 {
                    return Err(PyValueError::new_err("need at least one qubit"));
                }
                MpsInner::Qubit(py.detach(|| Mps::random(n, bond, seed, opts)))
            }
            CircuitSpec::Dims(dims) => {
                if dims.is_empty() {
                    return Err(PyValueError::new_err("need at least one site"));
                }
                if dims.iter().all(|&d| d == 2) {
                    let n = dims.len();
                    MpsInner::Qubit(py.detach(|| Mps::random(n, bond, seed, opts)))
                } else {
                    let mut q = py
                        .detach(|| QuditMps::random(&dims, bond, seed, real))
                        .map_err(to_py_err)?;
                    q.set_truncation(max_bond, cutoff).map_err(to_py_err)?;
                    MpsInner::Qudit(q)
                }
            }
        };
        let mut out = PyMps {
            inner,
            rng: rng_from_seed(Some(seed)),
        };
        if gpu {
            out.set_gpu(py, true)?;
        }
        Ok(out)
    }

    /// Find the ground state of `hamiltonian` (`PauliSum`, `Operator`,
    /// `MPO`, Pauli label, or term list) by DMRG. Returns
    /// `(energy, sweep_energies, converged)`.
    #[pyo3(signature = (
        hamiltonian,
        max_bond=64,
        cutoff=1e-12,
        max_sweeps=20,
        tolerance=1e-10,
        noise=1e-4,
        noise_decay=0.1,
        gse_mpo=None,
        gse_sweeps=None,
        one_site=None,
        krylov_dim=12,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn dmrg(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        max_bond: usize,
        cutoff: f64,
        max_sweeps: usize,
        tolerance: f64,
        noise: f64,
        noise_decay: f64,
        gse_mpo: Option<qudit::MpoOrOp>,
        gse_sweeps: Option<usize>,
        one_site: Option<bool>,
        krylov_dim: usize,
    ) -> PyResult<(f64, Vec<f64>, bool)> {
        options(max_bond, cutoff)?;
        let use_qudit = matches!(self.inner, MpsInner::Qudit(_))
            || matches!(hamiltonian, Observable::Mpo(_))
            || matches!(&hamiltonian, Observable::Op(o) if o.inner.as_pauli_sum().is_none())
            || gse_mpo.is_some()
            || one_site.is_some();
        if use_qudit {
            let dims = self.inner.dims();
            let mpo = hamiltonian.into_mpo(py, &dims)?;
            let gse_h = match gse_mpo {
                Some(g) => Some(g.into_mpo(py)?),
                None => None,
            };
            let q = self.inner.promote_to_qudit()?;
            let opts = QuditDmrgOptions {
                max_bond,
                cutoff,
                n_sweeps: max_sweeps,
                tol: tolerance,
                gse_sweeps,
                one_site,
                krylov_dim,
            };
            let res = py
                .detach(|| q.dmrg(&mpo, &opts, gse_h.as_ref()))
                .map_err(to_py_err)?;
            return Ok((res.energy, res.sweep_energies, res.converged));
        }
        if !(noise >= 0.0 && noise.is_finite() && (0.0..=1.0).contains(&noise_decay)) {
            return Err(PyValueError::new_err(
                "noise must be finite and non-negative, and noise_decay in [0, 1]",
            ));
        }
        let sum = hamiltonian.into_sum()?;
        let opts = DmrgOptions {
            max_bond,
            cutoff,
            max_sweeps,
            tolerance,
            noise,
            noise_decay,
            ..DmrgOptions::default()
        };
        let MpsInner::Qubit(ref mut mps) = self.inner else {
            unreachable!()
        };
        let result = py.detach(|| mps.dmrg(&sum, &opts)).map_err(to_py_err)?;
        if result.unconverged_solves > 0 {
            let message = format!(
                "{} two-site Lanczos solves did not reach their tolerance in 1000 \
                 iterations; DMRG went on with their best Ritz pairs",
                result.unconverged_solves
            );
            let message = std::ffi::CString::new(message).expect("no NUL bytes");
            PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &message, 1)?;
        }
        Ok((result.energy, result.sweep_energies, result.converged))
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        match &self.inner {
            MpsInner::Qubit(m) => m.n_qubits(),
            MpsInner::Qudit(q) => q.n_sites(),
        }
    }

    #[getter]
    fn n_sites(&self) -> usize {
        self.n_qubits()
    }

    #[getter]
    fn dims(&self) -> Vec<usize> {
        self.inner.dims()
    }

    #[getter]
    fn is_real(&self) -> bool {
        match &self.inner {
            MpsInner::Qubit(_) => false,
            MpsInner::Qudit(q) => q.is_real(),
        }
    }

    /// Bond dimension between each pair of neighbouring sites.
    #[getter]
    fn bond_dimensions(&self) -> Vec<usize> {
        match &self.inner {
            MpsInner::Qubit(m) => m.bond_dimensions(),
            MpsInner::Qudit(q) => q.bond_dims(),
        }
    }

    /// Total discarded weight from truncation: roughly the lost fidelity.
    #[getter]
    fn truncation_error(&self) -> f64 {
        match &self.inner {
            MpsInner::Qubit(m) => m.truncation_error(),
            MpsInner::Qudit(_) => 0.0,
        }
    }

    #[getter]
    fn gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            match &self.inner {
                MpsInner::Qubit(m) => m.gpu().is_some(),
                MpsInner::Qudit(_) => false,
            }
        }
        #[cfg(not(feature = "gpu"))]
        false
    }

    #[setter]
    fn set_gpu(&mut self, py: Python<'_>, enabled: bool) -> PyResult<()> {
        match &mut self.inner {
            MpsInner::Qubit(m) => {
                #[cfg(feature = "gpu")]
                {
                    let ctx = if enabled {
                        Some(py.detach(super::gpu::context)?)
                    } else {
                        None
                    };
                    py.detach(|| m.set_gpu(ctx)).map_err(to_py_err)
                }
                #[cfg(not(feature = "gpu"))]
                if enabled {
                    let _ = (m, py);
                    Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "ketrs was built without GPU support (the `gpu` feature)",
                    ))
                } else {
                    let _ = py;
                    Ok(())
                }
            }
            MpsInner::Qudit(_) => {
                let _ = py;
                if enabled {
                    Err(PyValueError::new_err(
                        "GPU MPS sweeps are currently only implemented for qubit (d=2) MPS",
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }

    #[getter]
    fn max_bond(&self) -> usize {
        match &self.inner {
            MpsInner::Qubit(m) => m.options().max_bond,
            MpsInner::Qudit(q) => q.max_bond_cap(),
        }
    }

    #[setter]
    fn set_max_bond(&mut self, max_bond: usize) -> PyResult<()> {
        match &mut self.inner {
            MpsInner::Qubit(m) => {
                let cutoff = m.options().cutoff;
                m.set_options(options(max_bond, cutoff)?);
                Ok(())
            }
            MpsInner::Qudit(q) => {
                let cutoff = q.cutoff();
                q.set_truncation(max_bond, cutoff).map_err(to_py_err)
            }
        }
    }

    #[getter]
    fn cutoff(&self) -> f64 {
        match &self.inner {
            MpsInner::Qubit(m) => m.options().cutoff,
            MpsInner::Qudit(q) => q.cutoff(),
        }
    }

    #[setter]
    fn set_cutoff(&mut self, cutoff: f64) -> PyResult<()> {
        match &mut self.inner {
            MpsInner::Qubit(m) => {
                let max_bond = m.options().max_bond;
                m.set_options(options(max_bond, cutoff)?);
                Ok(())
            }
            MpsInner::Qudit(q) => {
                let max_bond = q.max_bond_cap();
                q.set_truncation(max_bond, cutoff).map_err(to_py_err)
            }
        }
    }

    fn norm(&self, py: Python<'_>) -> f64 {
        self.norm_sqr(py).max(0.0).sqrt()
    }

    fn norm_sqr(&self, py: Python<'_>) -> f64 {
        match &self.inner {
            MpsInner::Qubit(m) => py.detach(|| m.norm_sqr()),
            MpsInner::Qudit(q) => py.detach(|| q.norm_sqr()),
        }
    }

    #[pyo3(signature = (seed=None))]
    fn copy(&self, seed: Option<u64>) -> Self {
        PyMps {
            inner: self.inner.clone(),
            rng: match seed {
                Some(_) => rng_from_seed(seed),
                None => self.rng.clone(),
            },
        }
    }

    fn __copy__(&self) -> Self {
        self.copy(None)
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.copy(None)
    }

    #[pyo3(signature = (qubits, outcome=None))]
    fn project(
        &mut self,
        py: Python<'_>,
        qubits: Projection,
        outcome: Option<u8>,
    ) -> PyResult<f64> {
        let MpsInner::Qubit(ref mut m) = self.inner else {
            return Err(PyValueError::new_err(
                "project() is currently only implemented for qubit (d=2) MPS",
            ));
        };
        let bit = |b: u8| match b {
            0 | 1 => Ok(b == 1),
            _ => Err(PyValueError::new_err("an outcome must be 0 or 1")),
        };
        let outcomes = match (qubits, outcome) {
            (Projection::One(qubit), Some(b)) => vec![(qubit, bit(b)?)],
            (Projection::Many(pairs), None) => pairs
                .into_iter()
                .map(|(qubit, b)| Ok((qubit, bit(b)?)))
                .collect::<PyResult<_>>()?,
            (Projection::One(_), None) => {
                return Err(PyValueError::new_err(
                    "project(qubit, outcome) needs an outcome",
                ));
            }
            (Projection::Many(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "give either project(qubit, outcome) or project([(qubit, outcome), ...])",
                ));
            }
        };
        py.detach(|| m.project_all(&outcomes)).map_err(to_py_err)
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            MpsInner::Qubit(m) => {
                let max = m.bond_dimensions().into_iter().max().unwrap_or(1);
                let charges = match m.total_charge() {
                    Some(total) => format!(", charges={total:?}"),
                    None => String::new(),
                };
                format!(
                    "MPS(n_qubits={}, max bond in use={max}, truncation_error={:.1e}{charges})",
                    m.n_qubits(),
                    m.truncation_error()
                )
            }
            MpsInner::Qudit(q) => format!(
                "MPS(dims={:?}, bond_dims={:?}, is_real={})",
                q.dims(),
                q.bond_dims(),
                q.is_real()
            ),
        }
    }

    /// This state as a symmetric MPS with definite `charges` (a list of
    /// `Charge`), as a new MPS.
    ///
    /// Each bond's basis is split into charge sectors. DMRG and TDVP then run
    /// on block-sparse tensors within the state's sector, with a
    /// Hamiltonian that must conserve every charge (ValueError otherwise,
    /// naming terms that don't); that saves time and memory roughly in
    /// proportion to the number of sectors per bond. Product states convert
    /// exactly; a general state is projected onto its largest sector and
    /// truncated as `max_bond` and `cutoff` say, and ValueError is raised if
    /// more than 1e-8 of its weight lies outside it. Gates can't be run on a
    /// symmetric MPS: see `to_dense`. Expectations, sampling, `project` and
    /// `copy` work as usual.
    fn with_charges(&self, py: Python<'_>, charges: Vec<PyCharge>) -> PyResult<Self> {
        let MpsInner::Qubit(ref m) = self.inner else {
            return Err(PyValueError::new_err(
                "with_charges() is only implemented for qubit (d=2) MPS",
            ));
        };
        let charges: Vec<Charge> = charges.into_iter().map(|c| c.inner).collect();
        let inner = py.detach(|| m.with_charges(&charges)).map_err(to_py_err)?;
        Ok(PyMps {
            inner: MpsInner::Qubit(inner),
            rng: self.rng.clone(),
        })
    }

    /// The same state without charges, as a new MPS that gates can run on.
    fn to_dense(&self, py: Python<'_>) -> Self {
        match &self.inner {
            MpsInner::Qubit(m) => PyMps {
                inner: MpsInner::Qubit(py.detach(|| m.to_dense())),
                rng: self.rng.clone(),
            },
            MpsInner::Qudit(_) => self.copy(None),
        }
    }

    #[getter]
    fn charges(&self) -> Option<Vec<PyCharge>> {
        match &self.inner {
            MpsInner::Qubit(m) => m
                .charges()
                .map(|cs| cs.iter().map(|c| PyCharge { inner: c.clone() }).collect()),
            MpsInner::Qudit(_) => None,
        }
    }

    #[getter]
    fn total_charge(&self) -> Option<Vec<i64>> {
        match &self.inner {
            MpsInner::Qubit(m) => m.total_charge(),
            MpsInner::Qudit(_) => None,
        }
    }

    fn bond_sectors(&self, bond: usize) -> PyResult<Option<BondSectors>> {
        let MpsInner::Qubit(ref m) = self.inner else {
            return Ok(None);
        };
        if bond + 1 >= m.n_qubits() {
            return Err(PyValueError::new_err(format!("no bond {bond}")));
        }
        Ok(m.bond_sectors(bond))
    }

    /// Apply `circuit`, which must have matching site dimensions, optionally
    /// with a `NoiseModel` (quantum trajectory on qubit MPS). Dynamic circuits
    /// follow one random trajectory and return classical outcomes; unitary
    /// circuits return None.
    #[pyo3(signature = (circuit, noise=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        noise: Option<PyRef<'_, PyNoiseModel>>,
    ) -> PyResult<Option<Vec<usize>>> {
        let circ = &circuit.inner;
        let needs_qudit = matches!(self.inner, MpsInner::Qudit(_)) || !circ.is_qubit_only();
        if needs_qudit {
            if noise.is_some() {
                return Err(PyValueError::new_err(
                    "NoiseModel trajectories require qubit (d=2) MPS and circuits",
                ));
            }
            let q = self.inner.promote_to_qudit()?;
            if circ.is_unitary() {
                py.detach(|| q.run(circ)).map_err(to_py_err)?;
                return Ok(None);
            }
            let rng = &mut self.rng;
            let vals = py
                .detach(|| q.run_trajectory(circ, rng))
                .map_err(to_py_err)?;
            return Ok(Some(vals.into_iter().map(|v| v as usize).collect()));
        }
        let MpsInner::Qubit(ref mut mps) = self.inner else {
            unreachable!()
        };
        if let Some(noise) = noise {
            let (nm, rng) = (&noise.inner, &mut self.rng);
            let bits = py
                .detach(|| mps.run_noisy(circ, nm, rng))
                .map_err(to_py_err)?;
            return Ok((!circ.is_unitary()).then(|| bits.into_iter().map(usize::from).collect()));
        }
        if circ.is_unitary() {
            py.detach(|| mps.run(circ)).map_err(to_py_err)?;
            return Ok(None);
        }
        let rng = &mut self.rng;
        let bits = py
            .detach(|| mps.run_trajectory(circ, rng))
            .map_err(to_py_err)?;
        Ok(Some(bits.into_iter().map(usize::from).collect()))
    }

    /// Run `circuit` from this state `shots` times (optionally with `noise`)
    /// and count final classical outcomes. Returns `dict[str, int]`
    /// (bitstrings, arbitrary number of classical bits) for qubit MPS and
    /// `dict[tuple[int, ...], int]` for mixed-dimension MPS.
    #[pyo3(signature = (circuit, shots, noise=None, seed=None))]
    fn sample_circuit<'py>(
        &mut self,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        shots: usize,
        noise: Option<PyRef<'_, PyNoiseModel>>,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let circ = &circuit.inner;
        if matches!(self.inner, MpsInner::Qudit(_)) || !circ.is_qubit_only() {
            if noise.is_some() {
                return Err(PyValueError::new_err(
                    "NoiseModel is only supported on qubit (d=2) MPS and circuits",
                ));
            }
            let q = self.inner.as_qudit_clone()?;
            let sd: u64 = seed.unwrap_or_else(|| self.rng.random());
            let rows = py
                .detach(|| q.sample_circuit(circ, shots, sd))
                .map_err(to_py_err)?;
            return qudit::qudit_clval_counts(py, rows);
        }
        let MpsInner::Qubit(ref mps) = self.inner else {
            unreachable!()
        };
        let mut local_rng = None;
        let rng = pick_rng(&mut self.rng, seed, &mut local_rng);
        let counts = match noise {
            Some(noise) => {
                let nm = &noise.inner;
                py.detach(|| mps.sample_noisy(circ, nm, shots, rng))
            }
            None => py.detach(|| mps.sample_circuit(circ, shots, rng)),
        }
        .map_err(to_py_err)?;
        clbit_string_counts(py, counts)
    }

    /// TEBD: `steps` Trotter–Suzuki steps of the given order for exp(-iHt).
    #[pyo3(signature = (hamiltonian, time, steps=1, order=2))]
    fn tebd(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        time: f64,
        steps: usize,
        order: usize,
    ) -> PyResult<()> {
        let MpsInner::Qubit(ref mut mps) = self.inner else {
            return Err(PyValueError::new_err(
                "tebd() is for qubit (d=2) MPS; use tdvp() or Circuit.trotter_evolution() for \
                 mixed-dimension chains",
            ));
        };
        let sum = hamiltonian.into_sum()?;
        py.detach(|| mps.tebd(&sum, time, steps, order))
            .map_err(to_py_err)
    }

    /// Evolve by `exp(-iHt)` with `steps` steps of TDVP. Accepts `PauliSum`,
    /// `Operator`, `MPO`, Pauli label, or term list.
    #[pyo3(signature = (
        hamiltonian,
        time,
        steps=1,
        max_bond=None,
        cutoff=None,
        gse_steps=None,
        gse_eps=1e-5,
        krylov_dim=14,
        one_site=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn tdvp(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        time: f64,
        steps: usize,
        max_bond: Option<usize>,
        cutoff: Option<f64>,
        gse_steps: Option<usize>,
        gse_eps: f64,
        krylov_dim: usize,
        one_site: Option<bool>,
    ) -> PyResult<()> {
        let use_qudit = matches!(self.inner, MpsInner::Qudit(_))
            || matches!(hamiltonian, Observable::Mpo(_))
            || matches!(&hamiltonian, Observable::Op(o) if o.inner.as_pauli_sum().is_none())
            || one_site.is_some()
            || gse_steps.is_some();
        if use_qudit {
            let dims = self.inner.dims();
            let mpo = hamiltonian.into_mpo(py, &dims)?;
            let q = self.inner.promote_to_qudit()?;
            let opts = QuditTdvpOptions {
                max_bond: max_bond.unwrap_or_else(|| q.max_bond_cap()),
                cutoff: cutoff.unwrap_or_else(|| q.cutoff()),
                gse_steps,
                gse_eps,
                krylov_dim,
                one_site,
            };
            return py
                .detach(|| q.tdvp(&mpo, time, steps, &opts))
                .map_err(to_py_err);
        }
        let sum = hamiltonian.into_sum()?;
        let MpsInner::Qubit(ref mut mps) = self.inner else {
            unreachable!()
        };
        let prev_opts = if max_bond.is_some() || cutoff.is_some() {
            let prev = mps.options();
            let override_opts = options(
                max_bond.unwrap_or(prev.max_bond),
                cutoff.unwrap_or(prev.cutoff),
            )?;
            mps.set_options(override_opts);
            Some(prev)
        } else {
            None
        };
        let res = py.detach(|| mps.tdvp(&sum, time, steps)).map_err(to_py_err);
        if let Some(prev) = prev_opts {
            mps.set_options(prev);
        }
        res
    }

    /// Single TDVP step `exp(-i H dt)` (for time-dependent ramps `H(t)`).
    #[pyo3(signature = (
        hamiltonian,
        dt,
        max_bond=None,
        cutoff=None,
        krylov_dim=14,
        one_site=None,
        auto_gse=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn tdvp_step(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        dt: f64,
        max_bond: Option<usize>,
        cutoff: Option<f64>,
        krylov_dim: usize,
        one_site: Option<bool>,
        auto_gse: Option<bool>,
    ) -> PyResult<()> {
        let dims = self.inner.dims();
        let mpo = hamiltonian.into_mpo(py, &dims)?;
        let q = self.inner.promote_to_qudit()?;
        let opts = QuditTdvpStepOptions {
            max_bond: max_bond.unwrap_or_else(|| q.max_bond_cap()),
            cutoff: cutoff.unwrap_or_else(|| q.cutoff()),
            krylov_dim,
            one_site,
            auto_gse,
        };
        py.detach(|| q.tdvp_step(&mpo, dt, &opts))
            .map_err(to_py_err)
    }

    /// `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` for a single observable (`float`) or a sequence of
    /// observables (`ndarray[(m,)]`, evaluated in a single batched sweep on
    /// qubit MPS). Accepts `PauliSum`, `Operator`, `MPO`, label, or
    /// `(label, coeff)` list.
    fn expectation(&self, py: Python<'_>, observable: ObservableInput) -> PyResult<Py<PyAny>> {
        match observable {
            ObservableInput::Single(obs) => {
                let val = match &self.inner {
                    MpsInner::Qudit(q) => {
                        let mpo = obs.into_mpo(py, &q.dims())?;
                        py.detach(|| q.expectation(&mpo)).map_err(to_py_err)?
                    }
                    MpsInner::Qubit(mps) => match obs {
                        Observable::Mpo(mpo) => {
                            let q = py.detach(|| self.inner.as_qudit_clone())?;
                            py.detach(|| q.expectation(&mpo.inner)).map_err(to_py_err)?
                        }
                        Observable::Op(op) => {
                            if let Some(sum) = op.inner.as_pauli_sum() {
                                py.detach(|| mps.expectation(sum)).map_err(to_py_err)?
                            } else {
                                let q = py.detach(|| self.inner.as_qudit_clone())?;
                                py.detach(|| {
                                    let mpo = op.inner.mpo()?;
                                    q.expectation(mpo)
                                })
                                .map_err(to_py_err)?
                            }
                        }
                        other => {
                            let sum = other.into_sum()?;
                            py.detach(|| mps.expectation(&sum)).map_err(to_py_err)?
                        }
                    },
                };
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(observables) => {
                let vals = match &self.inner {
                    MpsInner::Qubit(mps) => {
                        let needs_qudit = observables.iter().any(|obs| {
                            matches!(obs, Observable::Mpo(_))
                                || matches!(obs, Observable::Op(o) if o.inner.as_pauli_sum().is_none())
                        });
                        if !needs_qudit {
                            let sums = observables
                                .into_iter()
                                .map(Observable::into_sum)
                                .collect::<PyResult<Vec<_>>>()?;
                            py.detach(|| mps.expectations(&sums)).map_err(to_py_err)?
                        } else {
                            let q = py.detach(|| self.inner.as_qudit_clone())?;
                            let dims = q.dims();
                            let mut out = Vec::with_capacity(observables.len());
                            for obs in observables {
                                let mpo = obs.into_mpo(py, &dims)?;
                                out.push(py.detach(|| q.expectation(&mpo)).map_err(to_py_err)?);
                            }
                            out
                        }
                    }
                    MpsInner::Qudit(q) => {
                        let dims = q.dims();
                        let mut out = Vec::with_capacity(observables.len());
                        for obs in observables {
                            let mpo = obs.into_mpo(py, &dims)?;
                            out.push(py.detach(|| q.expectation(&mpo)).map_err(to_py_err)?);
                        }
                        out
                    }
                };
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// Complex expectation value `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩` for a single observable
    /// (`complex`) or a sequence of observables (`ndarray[(m,), complex128]`).
    fn expectation_complex(
        &self,
        py: Python<'_>,
        observable: ObservableInput,
    ) -> PyResult<Py<PyAny>> {
        let q = py.detach(|| self.inner.as_qudit_clone())?;
        let dims = q.dims();
        match observable {
            ObservableInput::Single(obs) => {
                let mpo = obs.into_mpo(py, &dims)?;
                let val = py
                    .detach(|| q.expectation_complex(&mpo))
                    .map_err(to_py_err)?;
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(obs_list) => {
                let mpos: Vec<_> = obs_list
                    .into_iter()
                    .map(|o| o.into_mpo(py, &dims))
                    .collect::<PyResult<_>>()?;
                let vals = py
                    .detach(|| {
                        mpos.iter()
                            .map(|mpo| q.expectation_complex(mpo))
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// `⟨ψ(θ)|H|ψ(θ)⟩` and its parameter-shift gradient, where `ψ(θ)` is
    /// `circuit` bound to `parameters` applied to this MPS (which is unchanged).
    ///
    /// Automatically dispatches to multi-observable and/or parallel batched
    /// evaluation when given a sequence of observables or a 2-D `(b, p)` batch:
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
        let MpsInner::Qubit(ref mps) = self.inner else {
            return Err(PyValueError::new_err(
                "expectation_gradient on MPS currently requires a qubit (d = 2) MPS",
            ));
        };
        let circ = &circuit.inner;
        let n_params = circ.n_parameters();
        let params = extract_params_input(parameters, n_params)?;
        match (params, observable) {
            (ParamsInput::Single(p), ObservableInput::Single(obs)) => {
                let sum = obs.into_sum()?;
                let (value, gradient) = py
                    .detach(|| mps.expectation_gradient(circ, &p, &sum))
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
                    .detach(|| mps.expectations_gradient(circ, &p, &sum_refs))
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
                    .detach(|| mps.expectation_gradient_batch(circ, &batch_refs, &sum))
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
                    .detach(|| mps.expectations_gradient_batch(circ, &batch_refs, &sum_refs))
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

    /// Exact single-site diagonal probabilities `p_i(s)` at every site.
    fn local_probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let rows = py.detach(|| {
            let q = self.inner.as_qudit_clone()?;
            Ok::<_, PyErr>(q.local_probabilities())
        })?;
        let list = PyList::empty(py);
        for p in rows {
            list.append(PyArray1::from_vec(py, p))?;
        }
        Ok(list)
    }

    /// Apply any linear operator (`PauliSum`, `Operator`, `MPO`, Pauli label,
    /// or term list) via Stoudenmire-White zip-up contraction, returning `O|ψ⟩`.
    #[pyo3(signature = (operator, max_bond=None, cutoff=0.0))]
    fn apply_operator(
        &self,
        py: Python<'_>,
        operator: Observable,
        max_bond: Option<usize>,
        cutoff: f64,
    ) -> PyResult<Self> {
        let q = py.detach(|| self.inner.as_qudit_clone())?;
        let h = operator.into_mpo(py, &q.dims())?;
        let mb = max_bond.unwrap_or_else(|| q.max_bond_cap());
        let out = py
            .detach(|| q.apply_mpo(&h, mb, cutoff))
            .map_err(to_py_err)?;
        Ok(PyMps {
            inner: MpsInner::Qudit(out),
            rng: self.rng.clone(),
        })
    }

    /// Krylov global subspace expansion (zero state perturbation).
    #[pyo3(signature = (mpo, eps=1e-5, max_bond=None))]
    fn enrich_krylov(
        &mut self,
        py: Python<'_>,
        mpo: qudit::MpoOrOp,
        eps: f64,
        max_bond: Option<usize>,
    ) -> PyResult<()> {
        let h = mpo.into_mpo(py)?;
        let q = self.inner.promote_to_qudit()?;
        let mb = max_bond.unwrap_or_else(|| q.max_bond_cap());
        py.detach(|| q.enrich_krylov(&h, eps, mb))
            .map_err(to_py_err)
    }

    /// Return site tensors as a list of 3D NumPy arrays `(chi_L, d_i, chi_R)`.
    fn to_tensors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let q = py.detach(|| self.inner.as_qudit_clone())?;
        qudit::qudit_mps_to_py_tensors(py, &q)
    }

    /// Compress the MPS in place to bond dimension `<= max_bond` and cutoff.
    #[pyo3(signature = (max_bond, cutoff=0.0))]
    fn compress(&mut self, py: Python<'_>, max_bond: usize, cutoff: f64) -> PyResult<()> {
        let q = self.inner.promote_to_qudit()?;
        py.detach(|| q.compress(max_bond, cutoff))
            .map_err(to_py_err)
    }

    /// Bring the MPS into right-canonical form (orthogonality center at site 0).
    fn canonicalize_right(&mut self, py: Python<'_>) -> PyResult<()> {
        let q = self.inner.promote_to_qudit()?;
        py.detach(|| q.canonicalize_right());
        Ok(())
    }

    /// Inner product `⟨self|other⟩`.
    fn inner(&self, py: Python<'_>, other: PyRef<'_, PyMps>) -> PyResult<C64> {
        let (a_inner, b_inner) = (&self.inner, &other.inner);
        py.detach(|| {
            let a = a_inner.as_qudit_clone()?;
            let b = b_inner.as_qudit_clone()?;
            a.inner(&b).map_err(to_py_err)
        })
    }

    /// Form the direct-sum superposition `c1 * self + c2 * other` (optionally normalised).
    #[pyo3(signature = (other, c1=C64::new(1.0, 0.0), c2=C64::new(1.0, 0.0), normalize=true))]
    fn add_superposition(
        &self,
        py: Python<'_>,
        other: PyRef<'_, PyMps>,
        c1: C64,
        c2: C64,
        normalize: bool,
    ) -> PyResult<Self> {
        let (a_inner, b_inner) = (&self.inner, &other.inner);
        let out = py.detach(|| {
            let a = a_inner.as_qudit_clone()?;
            let b = b_inner.as_qudit_clone()?;
            a.add_superposition(&b, c1, c2, normalize)
                .map_err(to_py_err)
        })?;
        Ok(PyMps {
            inner: MpsInner::Qudit(out),
            rng: self.rng.clone(),
        })
    }

    /// The amplitude of a basis state, given as a Qiskit-style bitstring
    /// (qubit 0 rightmost), a little-endian integer index, or a list of site
    /// indices `[p_0, …, p_{n-1}]`.
    fn amplitude(&self, py: Python<'_>, state: BasisState) -> PyResult<C64> {
        match &self.inner {
            MpsInner::Qubit(m) => {
                let bits = state.bits(m.n_qubits())?;
                Ok(py.detach(|| m.amplitude(&bits)))
            }
            MpsInner::Qudit(q) => {
                let idxs = state.site_indices(&q.dims())?;
                py.detach(|| q.amplitude(&idxs)).map_err(to_py_err)
            }
        }
    }

    /// The full `Statevector` (exact expansion).
    fn to_statevector(&self, py: Python<'_>) -> PyResult<PyStatevector> {
        match &self.inner {
            MpsInner::Qubit(m) => {
                if m.n_qubits() > 30 {
                    return Err(PyValueError::new_err("too many qubits to expand"));
                }
                let state = py
                    .detach(|| Statevector::from_amplitudes(m.to_amplitudes()))
                    .map_err(to_py_err)?;
                Ok(PyStatevector::wrap(State::Complex(state), self.rng.clone()))
            }
            MpsInner::Qudit(q) => {
                let dims = q.dims();
                let sv = py
                    .detach(|| {
                        let amps = q.to_statevector()?;
                        QuditStatevector::from_amplitudes(&dims, amps)
                    })
                    .map_err(to_py_err)?;
                Ok(PyStatevector::wrap_qudit(sv, self.rng.clone()))
            }
        }
    }

    /// Draw `shots` samples. Returns a 1-D array of basis indices for qubit MPS
    /// (`<= 64` qubits), or a 2-D `(shots, n_sites)` `int64` array via parallel
    /// Ferris-Vidal sampling for mixed-dimension MPS.
    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Self { inner, rng } = self;
        match inner {
            MpsInner::Qubit(m) => {
                if m.n_qubits() > usize::BITS as usize {
                    return Err(PyValueError::new_err("sampling is limited to 64 qubits"));
                }
                let mut local_rng;
                let rng = match seed {
                    Some(sd) => {
                        local_rng = rand::SeedableRng::seed_from_u64(sd);
                        &mut local_rng
                    }
                    None => rng,
                };
                let samples = py.detach(|| m.sample(shots, rng));
                Ok(PyArray1::from_vec(py, samples).into_any())
            }
            MpsInner::Qudit(q) => {
                let sd = seed.unwrap_or_else(|| rng.random());
                let n_sites = q.n_sites();
                let cfgs = py.detach(|| q.sample(shots, sd)).map_err(to_py_err)?;
                Ok(qudit::qudit_samples_to_array(py, cfgs, n_sites)?.into_any())
            }
        }
    }

    /// Probability that measuring `qubit`/site gives 1.
    fn probability_one(&mut self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
        match &mut self.inner {
            MpsInner::Qubit(m) => py.detach(|| m.probability_one(qubit)).map_err(to_py_err),
            MpsInner::Qudit(q) => {
                let probs = py.detach(|| q.local_probabilities());
                let p_site = probs
                    .get(qubit)
                    .ok_or_else(|| PyValueError::new_err(format!("site {qubit} out of range")))?;
                Ok(*p_site.get(1).unwrap_or(&0.0))
            }
        }
    }

    /// Measure `qubit`/site in the computational basis, collapsing the MPS. Returns `0..d-1`.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<usize> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        match inner {
            MpsInner::Qubit(m) => {
                let one = py.detach(|| m.measure(qubit, r)).map_err(to_py_err)?;
                Ok(usize::from(one))
            }
            MpsInner::Qudit(q) => py.detach(|| q.measure_site(qubit, r)).map_err(to_py_err),
        }
    }

    /// Measure `qubit`/site and reset it to `|0⟩`.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        match inner {
            MpsInner::Qubit(m) => py.detach(|| m.reset(qubit, r)).map_err(to_py_err),
            MpsInner::Qudit(q) => py
                .detach(|| q.reset_site(qubit, r))
                .map(|_| ())
                .map_err(to_py_err),
        }
    }

    /// Counts keyed by bitstring (for qubit MPS, arbitrary length) or outcome
    /// tuple (for mixed-dimension MPS).
    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let Self { inner, rng } = self;
        match inner {
            MpsInner::Qubit(m) => {
                let mut local_rng = None;
                let r = pick_rng(rng, seed, &mut local_rng);
                let counts = py.detach(|| m.sample_counts(shots, r));
                clbit_string_counts(py, counts)
            }
            MpsInner::Qudit(q) => {
                let sd: u64 = seed.unwrap_or_else(|| rng.random());
                let cfgs = py.detach(|| q.sample(shots, sd)).map_err(to_py_err)?;
                let mut counts: std::collections::BTreeMap<Vec<usize>, usize> =
                    std::collections::BTreeMap::new();
                for c in cfgs {
                    *counts.entry(c).or_insert(0) += 1;
                }
                let dict = PyDict::new(py);
                for (cfg, count) in counts {
                    dict.set_item(PyTuple::new(py, cfg)?, count)?;
                }
                Ok(dict)
            }
        }
    }
}

/// A periodic-trace matrix product state (`pMPS`) on a closed ring of qubits:
/// `ψ(b₀ … bₙ₋₁) = Tr(A[0][b₀] ⋯ A[n−1][bₙ₋₁])`.
///
/// Preserves cutwidth 1 and translation symmetry across the `(n - 1, 0)` seam,
/// with fast `O(p D χ³)` Pippan–White–Evertz transfer-matrix compression for
/// periodic DMRG, TDVP, and TEBD, and exact conserved `U(1)` / `Z_n` charges
/// via `with_charges`.
#[pyclass(name = "PeriodicMPS", module = "ketrs")]
struct PyPeriodicMps {
    inner: PeriodicMps,
    rng: StdRng,
}

#[pymethods]
impl PyPeriodicMps {
    /// `|0…0⟩` on a periodic ring of `n_qubits` qubits.
    #[new]
    #[pyo3(signature = (n_qubits, max_bond=64, cutoff=1e-14, transfer_rank=None, transfer_cutoff=1e-12, seed=None, *, gpu=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n_qubits: usize,
        max_bond: usize,
        cutoff: f64,
        transfer_rank: Option<usize>,
        transfer_cutoff: f64,
        seed: Option<u64>,
        gpu: bool,
    ) -> PyResult<Self> {
        if n_qubits == 0 {
            return Err(PyValueError::new_err(
                "a PeriodicMPS needs at least one qubit",
            ));
        }
        if !(transfer_cutoff >= 0.0 && transfer_cutoff.is_finite()) {
            return Err(PyValueError::new_err(
                "transfer_cutoff must be finite and non-negative",
            ));
        }
        let mut inner = PeriodicMps::zero(n_qubits, options(max_bond, cutoff)?);
        inner.set_transfer_rank(transfer_rank);
        inner.set_transfer_cutoff(transfer_cutoff);
        let mut pmps = PyPeriodicMps {
            inner,
            rng: rng_from_seed(seed),
        };
        if gpu {
            pmps.set_gpu(py, true)?;
        }
        Ok(pmps)
    }

    /// Run `circuit` on `|0…0⟩` on the periodic ring.
    ///
    /// Pass `encoding="binary"` or `"gray"` to lower a mixed-dimension circuit
    /// to pure qubits automatically.
    #[staticmethod]
    #[pyo3(signature = (circuit, max_bond=64, cutoff=1e-14, seed=None, *, gpu=false, encoding=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        max_bond: usize,
        cutoff: f64,
        seed: Option<u64>,
        gpu: bool,
        encoding: Option<&str>,
    ) -> PyResult<Self> {
        let opts = options(max_bond, cutoff)?;
        let circ = maybe_lower_circuit(&circuit.inner, encoding)?;
        let mut pmps = PyPeriodicMps {
            inner: py
                .detach(|| PeriodicMps::from_circuit(&circ, opts))
                .map_err(to_py_err)?,
            rng: rng_from_seed(seed),
        };
        if gpu {
            pmps.set_gpu(py, true)?;
        }
        Ok(pmps)
    }

    /// Wrap an open-boundary `MPS` as a `PeriodicMPS` with seam bond dimension 1.
    #[staticmethod]
    fn from_mps(py: Python<'_>, mps: PyRef<'_, PyMps>) -> PyResult<Self> {
        let MpsInner::Qubit(ref inner) = mps.inner else {
            return Err(PyValueError::new_err(
                "PeriodicMPS.from_mps requires a qubit (d=2) MPS",
            ));
        };
        let inner = py.detach(|| PeriodicMps::from_mps(inner));
        Ok(PyPeriodicMps {
            inner,
            rng: mps.rng.clone(),
        })
    }

    /// A random normalised periodic MPS with bond dimension `bond` on every
    /// ring bond (including the `(n - 1, 0)` seam bond).
    #[staticmethod]
    #[pyo3(signature = (n_qubits, bond=4, seed=0, max_bond=64, cutoff=1e-14, *, gpu=false))]
    fn random(
        py: Python<'_>,
        n_qubits: usize,
        bond: usize,
        seed: u64,
        max_bond: usize,
        cutoff: f64,
        gpu: bool,
    ) -> PyResult<Self> {
        if n_qubits == 0 || bond == 0 {
            return Err(PyValueError::new_err("need at least one qubit and bond"));
        }
        let opts = options(max_bond, cutoff)?;
        let mut pmps = PyPeriodicMps {
            inner: py.detach(|| PeriodicMps::random(n_qubits, bond, seed, opts)),
            rng: rng_from_seed(Some(seed)),
        };
        if gpu {
            pmps.set_gpu(py, true)?;
        }
        Ok(pmps)
    }

    /// Find the ground state of `hamiltonian` on the periodic ring by two-site
    /// periodic DMRG. Returns `(energy, sweep_energies, converged)`.
    #[pyo3(signature = (
        hamiltonian,
        max_bond=64,
        cutoff=1e-12,
        max_sweeps=20,
        tolerance=1e-10,
        noise=1e-4,
        noise_decay=0.1,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn dmrg(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        max_bond: usize,
        cutoff: f64,
        max_sweeps: usize,
        tolerance: f64,
        noise: f64,
        noise_decay: f64,
    ) -> PyResult<(f64, Vec<f64>, bool)> {
        options(max_bond, cutoff)?;
        if !(noise >= 0.0 && noise.is_finite() && (0.0..=1.0).contains(&noise_decay)) {
            return Err(PyValueError::new_err(
                "noise must be finite and non-negative, and noise_decay in [0, 1]",
            ));
        }
        let sum = hamiltonian.into_sum()?;
        let opts = DmrgOptions {
            max_bond,
            cutoff,
            max_sweeps,
            tolerance,
            noise,
            noise_decay,
            ..DmrgOptions::default()
        };
        let pmps = &mut self.inner;
        let result = py.detach(|| pmps.dmrg(&sum, &opts)).map_err(to_py_err)?;
        if result.unconverged_solves > 0 {
            let message = format!(
                "{} periodic local solves did not reach their tolerance; DMRG went on with their best Ritz pairs",
                result.unconverged_solves
            );
            let message = std::ffi::CString::new(message).expect("no NUL bytes");
            PyErr::warn(py, &py.get_type::<PyRuntimeWarning>(), &message, 1)?;
        }
        Ok((result.energy, result.sweep_energies, result.converged))
    }

    /// Evolve by `exp(-iHt)` with `steps` second-order steps of periodic two-site TDVP.
    #[pyo3(signature = (hamiltonian, time, steps=1))]
    fn tdvp(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        time: f64,
        steps: usize,
    ) -> PyResult<()> {
        let sum = hamiltonian.into_sum()?;
        let pmps = &mut self.inner;
        py.detach(|| pmps.tdvp(&sum, time, steps))
            .map_err(to_py_err)
    }

    /// Periodic TEBD: `steps` Trotter–Suzuki steps of the given order for `exp(-iHt)`.
    #[pyo3(signature = (hamiltonian, time, steps=1, order=2))]
    fn tebd(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        time: f64,
        steps: usize,
        order: usize,
    ) -> PyResult<()> {
        let sum = hamiltonian.into_sum()?;
        let pmps = &mut self.inner;
        py.detach(|| pmps.tebd(&sum, time, steps, order))
            .map_err(to_py_err)
    }

    /// Apply unitary `circuit` on the periodic ring.
    fn run(&mut self, py: Python<'_>, circuit: PyRef<'_, PyCircuit>) -> PyResult<()> {
        let (pmps, circ) = (&mut self.inner, &circuit.inner);
        py.detach(|| pmps.run(circ)).map_err(to_py_err)
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits()
    }

    /// Bond dimension of every ring bond (length `n_qubits`, with the last
    /// entry being the `(n - 1, 0)` seam bond).
    #[getter]
    fn bond_dimensions(&self) -> Vec<usize> {
        self.inner.bond_dimensions()
    }

    #[getter]
    fn truncation_error(&self) -> f64 {
        self.inner.truncation_error()
    }

    /// Whether `dmrg` and `tdvp` local effective operators run on the GPU
    /// (default False). Needs a build with the `gpu` feature and a Vulkan GPU
    /// supporting 64-bit floats and buffer device addresses.
    #[getter]
    fn gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        return self.inner.gpu().is_some();
        #[cfg(not(feature = "gpu"))]
        false
    }

    #[setter]
    fn set_gpu(&mut self, py: Python<'_>, enabled: bool) -> PyResult<()> {
        #[cfg(feature = "gpu")]
        {
            let ctx = if enabled {
                Some(py.detach(super::gpu::context)?)
            } else {
                None
            };
            py.detach(|| self.inner.set_gpu(ctx)).map_err(to_py_err)
        }
        #[cfg(not(feature = "gpu"))]
        if enabled {
            let _ = py;
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "ketrs was built without GPU support (the `gpu` feature)",
            ))
        } else {
            let _ = py;
            Ok(())
        }
    }

    #[getter]
    fn max_bond(&self) -> usize {
        self.inner.options().max_bond
    }

    #[setter]
    fn set_max_bond(&mut self, max_bond: usize) -> PyResult<()> {
        let cutoff = self.inner.options().cutoff;
        self.inner.set_options(options(max_bond, cutoff)?);
        Ok(())
    }

    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.options().cutoff
    }

    #[setter]
    fn set_cutoff(&mut self, cutoff: f64) -> PyResult<()> {
        let max_bond = self.inner.options().max_bond;
        self.inner.set_options(options(max_bond, cutoff)?);
        Ok(())
    }

    /// PWE opposite-half transfer-matrix rank cap (`None` = adaptive, `0` = exact).
    #[getter]
    fn transfer_rank(&self) -> Option<usize> {
        self.inner.transfer_rank()
    }

    #[setter]
    fn set_transfer_rank(&mut self, rank: Option<usize>) {
        self.inner.set_transfer_rank(rank);
    }

    /// Relative singular-value cutoff for PWE transfer-matrix compression.
    #[getter]
    fn transfer_cutoff(&self) -> f64 {
        self.inner.transfer_cutoff()
    }

    #[setter]
    fn set_transfer_cutoff(&mut self, cutoff: f64) -> PyResult<()> {
        if !(cutoff >= 0.0 && cutoff.is_finite()) {
            return Err(PyValueError::new_err(
                "transfer_cutoff must be finite and non-negative",
            ));
        }
        self.inner.set_transfer_cutoff(cutoff);
        Ok(())
    }

    fn norm_sqr(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.norm_sqr())
    }

    fn normalize(&mut self, py: Python<'_>) {
        py.detach(|| self.inner.normalize());
    }

    /// Exact periodic trace inner product `⟨self|other⟩`.
    fn inner(&self, py: Python<'_>, other: PyRef<'_, PyPeriodicMps>) -> PyResult<C64> {
        let (a, b) = (&self.inner, &other.inner);
        py.detach(|| a.inner(b)).map_err(to_py_err)
    }

    /// Exact expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩` for a single observable
    /// (`float`) or a sequence of observables (`ndarray[(m,)]`, evaluated in a
    /// single batched sweep).
    fn expectation(&self, py: Python<'_>, observable: ObservableInput) -> PyResult<Py<PyAny>> {
        let pmps = &self.inner;
        match observable {
            ObservableInput::Single(obs) => {
                let sum = obs.into_sum()?;
                let val = py.detach(|| pmps.expectation(&sum)).map_err(to_py_err)?;
                Ok(val.into_pyobject(py)?.into_any().unbind())
            }
            ObservableInput::Many(observables) => {
                let sums = observables
                    .into_iter()
                    .map(Observable::into_sum)
                    .collect::<PyResult<Vec<_>>>()?;
                let vals = py.detach(|| pmps.expectations(&sums)).map_err(to_py_err)?;
                Ok(PyArray1::from_vec(py, vals).into_any().unbind())
            }
        }
    }

    /// Exact amplitude `Tr(A[0][b₀] ⋯ A[n−1][bₙ₋₁])` of a basis state.
    fn amplitude(&self, py: Python<'_>, state: BasisState) -> PyResult<C64> {
        let bits = state.bits(self.inner.n_qubits())?;
        Ok(py.detach(|| self.inner.amplitude(&bits)))
    }

    /// Expand to a full `Statevector`; at most 24 qubits.
    fn to_statevector(&self, py: Python<'_>) -> PyResult<PyStatevector> {
        if self.inner.n_qubits() > 24 {
            return Err(PyValueError::new_err("too many qubits to expand"));
        }
        let state = py
            .detach(|| Statevector::from_amplitudes(self.inner.to_amplitudes()))
            .map_err(to_py_err)?;
        Ok(PyStatevector::wrap(State::Complex(state), self.rng.clone()))
    }

    /// Convert to a symmetric `PeriodicMPS` with conserved `charges`.
    fn with_charges(&self, py: Python<'_>, charges: Vec<PyCharge>) -> PyResult<Self> {
        let charges: Vec<Charge> = charges.into_iter().map(|c| c.inner).collect();
        let inner = py
            .detach(|| self.inner.with_charges(&charges))
            .map_err(to_py_err)?;
        Ok(PyPeriodicMps {
            inner,
            rng: self.rng.clone(),
        })
    }

    /// The same state without charges, as a dense `PeriodicMPS`.
    fn to_dense(&self, py: Python<'_>) -> Self {
        PyPeriodicMps {
            inner: py.detach(|| self.inner.to_dense()),
            rng: self.rng.clone(),
        }
    }

    #[getter]
    fn charges(&self) -> Option<Vec<PyCharge>> {
        self.inner
            .charges()
            .map(|cs| cs.iter().map(|c| PyCharge { inner: c.clone() }).collect())
    }

    #[getter]
    fn total_charge(&self) -> Option<Vec<i64>> {
        self.inner.total_charge()
    }

    /// The sectors of ring bond `bond` (between `bond` and `(bond + 1) % n`),
    /// where `bond = n - 1` is the periodic seam bond.
    fn bond_sectors(&self, bond: usize) -> PyResult<Option<BondSectors>> {
        if bond >= self.inner.n_qubits() {
            return Err(PyValueError::new_err(format!("no bond {bond}")));
        }
        Ok(self.inner.bond_sectors(bond))
    }

    #[pyo3(signature = (qubits, outcome=None))]
    fn project(
        &mut self,
        py: Python<'_>,
        qubits: Projection,
        outcome: Option<u8>,
    ) -> PyResult<f64> {
        let bit = |b: u8| match b {
            0 | 1 => Ok(b == 1),
            _ => Err(PyValueError::new_err("an outcome must be 0 or 1")),
        };
        let outcomes = match (qubits, outcome) {
            (Projection::One(qubit), Some(b)) => vec![(qubit, bit(b)?)],
            (Projection::Many(pairs), None) => pairs
                .into_iter()
                .map(|(qubit, b)| Ok((qubit, bit(b)?)))
                .collect::<PyResult<_>>()?,
            (Projection::One(_), None) => {
                return Err(PyValueError::new_err(
                    "project(qubit, outcome) needs an outcome",
                ));
            }
            (Projection::Many(_), Some(_)) => {
                return Err(PyValueError::new_err(
                    "give either project(qubit, outcome) or project([(qubit, outcome), ...])",
                ));
            }
        };
        py.detach(|| self.inner.project_all(&outcomes))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (shots, seed=None))]
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        if self.inner.n_qubits() > usize::BITS as usize {
            return Err(PyValueError::new_err("sampling is limited to 64 qubits"));
        }
        let Self { inner, rng } = self;
        let mut local_rng;
        let r = match seed {
            Some(sd) => {
                local_rng = rng_from_seed(Some(sd));
                &mut local_rng
            }
            None => rng,
        };
        let samples = py.detach(|| inner.sample(shots, r));
        Ok(PyArray1::from_vec(py, samples))
    }

    /// Probability that measuring `qubit` gives 1.
    fn probability_one(&self, py: Python<'_>, qubit: usize) -> PyResult<f64> {
        py.detach(|| self.inner.probability_one(qubit))
            .map_err(to_py_err)
    }

    /// Measure `qubit` in the computational basis, collapsing the ring MPS. Returns `0` or `1`.
    #[pyo3(signature = (qubit, seed=None))]
    fn measure(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<usize> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let one = py.detach(|| inner.measure(qubit, r)).map_err(to_py_err)?;
        Ok(usize::from(one))
    }

    /// Measure `qubit` and reset it to `|0⟩`.
    #[pyo3(signature = (qubit, seed=None))]
    fn reset(&mut self, py: Python<'_>, qubit: usize, seed: Option<u64>) -> PyResult<()> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        py.detach(|| inner.reset(qubit, r)).map_err(to_py_err)
    }

    #[pyo3(signature = (shots, seed=None))]
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let Self { inner, rng } = self;
        let mut local_rng = None;
        let r = pick_rng(rng, seed, &mut local_rng);
        let counts = py.detach(|| inner.sample_counts(shots, r));
        clbit_string_counts(py, counts)
    }

    #[pyo3(signature = (seed=None))]
    fn copy(&self, seed: Option<u64>) -> Self {
        PyPeriodicMps {
            inner: self.inner.clone(),
            rng: match seed {
                Some(_) => rng_from_seed(seed),
                None => self.rng.clone(),
            },
        }
    }

    fn __copy__(&self) -> Self {
        self.copy(None)
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.copy(None)
    }

    fn __repr__(&self) -> String {
        let max = self.inner.bond_dimensions().into_iter().max().unwrap_or(1);
        let seam = self.inner.bond_dimensions().last().copied().unwrap_or(1);
        let charges = match self.inner.total_charge() {
            Some(total) => format!(", charges={total:?}"),
            None => String::new(),
        };
        format!(
            "PeriodicMPS(n_qubits={}, max_bond={max}, seam_bond={seam}, truncation_error={:.1e}{charges})",
            self.inner.n_qubits(),
            self.inner.truncation_error()
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCharge>()?;
    m.add_class::<PyMps>()?;
    m.add_class::<PyPeriodicMps>()
}
