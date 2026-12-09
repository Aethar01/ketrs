//! Python bindings for matrix product states.

use super::{Observable, PyCircuit, PyStatevector, State, clbit_counts, rng_from_seed, to_py_err};
use ketrs::{Charge, Complex64 as C64, DmrgOptions, Mps, MpsOptions, PeriodicMps, Statevector};
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::rngs::StdRng;

/// A matrix product state: memory and time grow with the bond dimension
/// rather than 2ⁿ, so weakly entangled states of hundreds of qubits are
/// cheap. Each bond keeps at most `max_bond` singular values, dropping any
/// whose discarded weight stays below `cutoff`; `truncation_error` reports
/// the total discarded weight.
#[pyclass(name = "MPS", module = "ketrs")]
struct PyMps {
    inner: Mps,
    rng: StdRng,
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

/// Bits per qubit from a Qiskit-style bitstring (qubit 0 rightmost) or an
/// integer index.
#[derive(FromPyObject)]
enum BasisState {
    Bitstring(String),
    Index(usize),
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
    /// `|0…0⟩` on `n_qubits` qubits.
    #[new]
    #[pyo3(signature = (n_qubits, max_bond=64, cutoff=1e-14, seed=None))]
    fn new(n_qubits: usize, max_bond: usize, cutoff: f64, seed: Option<u64>) -> PyResult<Self> {
        if n_qubits == 0 {
            return Err(PyValueError::new_err("an MPS needs at least one qubit"));
        }
        Ok(PyMps {
            inner: Mps::zero(n_qubits, options(max_bond, cutoff)?),
            rng: rng_from_seed(seed),
        })
    }

    /// Run `circuit` on `|0…0⟩`.
    #[staticmethod]
    #[pyo3(signature = (circuit, max_bond=64, cutoff=1e-14, seed=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        max_bond: usize,
        cutoff: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let opts = options(max_bond, cutoff)?;
        let circ = &circuit.inner;
        Ok(PyMps {
            inner: py
                .detach(|| Mps::from_circuit(circ, opts))
                .map_err(to_py_err)?,
            rng: rng_from_seed(seed),
        })
    }

    /// A random normalised MPS with bonds up to `bond`: a generic starting
    /// point for `dmrg`.
    #[staticmethod]
    #[pyo3(signature = (n_qubits, bond=8, seed=0, max_bond=64, cutoff=1e-14))]
    fn random(
        py: Python<'_>,
        n_qubits: usize,
        bond: usize,
        seed: u64,
        max_bond: usize,
        cutoff: f64,
    ) -> PyResult<Self> {
        if n_qubits == 0 || bond == 0 {
            return Err(PyValueError::new_err("need at least one qubit and bond"));
        }
        let opts = options(max_bond, cutoff)?;
        Ok(PyMps {
            inner: py.detach(|| Mps::random(n_qubits, bond, seed, opts)),
            rng: rng_from_seed(Some(seed)),
        })
    }

    /// Find the ground state of `hamiltonian` by two-site DMRG, starting
    /// from this state and replacing it. Returns
    /// `(energy, sweep_energies, converged)`.
    ///
    /// DMRG keeps the symmetries the start shares with H; start from
    /// `MPS.random` for the true ground state, or from a state in the sector
    /// you want.
    ///
    /// `noise` is the strength of the noise in the first sweep. Each split
    /// widens its bond, at zero weight, with the strongest directions that
    /// the terms of H reaching past the two sites would add. That lets
    /// terms on more than two qubits act, such as a four-qubit hop on a
    /// product state, where plain two-site DMRG stalls. `noise` is
    /// multiplied by `noise_decay` each sweep and switched off once it is
    /// below `cutoff` or once a sweep with it changes the energy by less
    /// than `tolerance`. `converged` is only reported after a sweep without
    /// it. `noise=0` gives plain two-site DMRG.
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
        let mps = &mut self.inner;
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
        self.inner.n_qubits()
    }

    /// Bond dimension between each pair of neighbouring qubits.
    #[getter]
    fn bond_dimensions(&self) -> Vec<usize> {
        self.inner.bond_dimensions()
    }

    /// Total discarded weight from truncation: roughly the lost fidelity.
    #[getter]
    fn truncation_error(&self) -> f64 {
        self.inner.truncation_error()
    }

    /// Whether `tdvp` and `dmrg` run on the GPU (default False). Setting it
    /// True keeps their environments in GPU memory and applies the
    /// effective Hamiltonians there, with the Krylov and Lanczos
    /// recurrences, nearly all of a sweep's work; tensors, SVDs and the
    /// subspace expansion stay on the CPU, so results match the CPU's up to
    /// rounding. Worth it from bond dimensions of a few tens. Needs a build
    /// with the `gpu` feature and a GPU with 64-bit floats. GPU memory is up
    /// to 16·n·D·χ² bytes (n qubits, MPO bond D, bond χ): about 13 GB for
    /// 402 qubits at D ≈ 30 and χ = 256, over three times that for a
    /// long-range MPO with D ≈ 100. Alone on a GPU, a sweep may overcommit it
    /// (slowly); sharing it with other processes, running out raises
    /// ValueError ("not enough GPU memory") rather than losing the device.
    /// An MPS with charges (see `with_charges`) runs its block-sparse sweeps
    /// on the GPU too, which pays only for large bonds: on an RX 9060 XT
    /// about as fast as six CPU threads at bond dimension 256, 1.6× faster at
    /// 512, and 2× slower at 64 to 128.
    #[getter]
    fn gpu(&self) -> bool {
        #[cfg(feature = "gpu")]
        return self.inner.gpu().is_some();
        #[cfg(not(feature = "gpu"))]
        false
    }

    #[setter]
    fn set_gpu(&mut self, enabled: bool) -> PyResult<()> {
        #[cfg(feature = "gpu")]
        {
            let ctx = if enabled {
                Some(super::gpu::context()?)
            } else {
                None
            };
            self.inner.set_gpu(ctx).map_err(to_py_err)
        }
        #[cfg(not(feature = "gpu"))]
        if enabled {
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "ketrs was built without GPU support (the `gpu` feature)",
            ))
        } else {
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

    fn norm_sqr(&self, py: Python<'_>) -> f64 {
        py.detach(|| self.inner.norm_sqr())
    }

    /// An independent copy: tensors, settings, the `gpu` flag and the random
    /// generator, so a copy draws the same samples as the original unless
    /// given a new `seed`. Cheap next to recomputing a state, e.g. to
    /// prepare several states from one DMRG ground state.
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

    /// Project onto a measurement outcome and renormalise, returning its
    /// probability: `project(qubit, outcome)` applies `|b⟩⟨b|` to one qubit,
    /// and `project([(qubit, outcome), ...])` to several in turn, returning
    /// their joint probability. Unlike `run` with a measurement, the outcome
    /// is chosen rather than drawn, for post-selection. The state stays in
    /// canonical form. Raises ValueError, leaving the state unchanged, if
    /// the probability is about zero (below 1e-12).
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

    fn __repr__(&self) -> String {
        let max = self.inner.bond_dimensions().into_iter().max().unwrap_or(1);
        let charges = match self.inner.total_charge() {
            Some(total) => format!(", charges={total:?}"),
            None => String::new(),
        };
        format!(
            "MPS(n_qubits={}, max bond in use={max}, truncation_error={:.1e}{charges})",
            self.inner.n_qubits(),
            self.inner.truncation_error()
        )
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
        let charges: Vec<Charge> = charges.into_iter().map(|c| c.inner).collect();
        let inner = py
            .detach(|| self.inner.with_charges(&charges))
            .map_err(to_py_err)?;
        Ok(PyMps {
            inner,
            rng: self.rng.clone(),
        })
    }

    /// The same state without charges, as a new MPS that gates can run on.
    fn to_dense(&self, py: Python<'_>) -> Self {
        PyMps {
            inner: py.detach(|| self.inner.to_dense()),
            rng: self.rng.clone(),
        }
    }

    /// The charges of a symmetric MPS (see `with_charges`), or None.
    #[getter]
    fn charges(&self) -> Option<Vec<PyCharge>> {
        self.inner
            .charges()
            .map(|cs| cs.iter().map(|c| PyCharge { inner: c.clone() }).collect())
    }

    /// The value of each charge on a symmetric MPS, or None.
    #[getter]
    fn total_charge(&self) -> Option<Vec<i64>> {
        self.inner.total_charge()
    }

    /// The sectors of the bond between qubits `bond` and `bond + 1` of a
    /// symmetric MPS, as `(charges of the qubits to its left, dimension)`
    /// pairs, or None without charges.
    fn bond_sectors(&self, bond: usize) -> PyResult<Option<BondSectors>> {
        if bond + 1 >= self.inner.n_qubits() {
            return Err(PyValueError::new_err(format!("no bond {bond}")));
        }
        Ok(self.inner.bond_sectors(bond))
    }

    /// Apply `circuit`, which must have the same width. A circuit with
    /// measurements, resets or classical control follows one random history
    /// (using this state's generator) and returns its classical bits;
    /// otherwise this returns None.
    fn run(
        &mut self,
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
    ) -> PyResult<Option<Vec<usize>>> {
        let (mps, circ) = (&mut self.inner, &circuit.inner);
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

    /// Run `circuit` from this state `shots` times and count the final
    /// classical bits, as bitstrings with bit 0 rightmost (as in Qiskit's
    /// counts). The state itself is unchanged.
    fn sample_circuit<'py>(
        &mut self,
        py: Python<'py>,
        circuit: PyRef<'_, PyCircuit>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (mps, circ) = (&self.inner, &circuit.inner);
        let rng = &mut self.rng;
        let counts = py
            .detach(|| mps.sample_circuit(circ, shots, rng))
            .map_err(to_py_err)?;
        clbit_counts(py, counts, circ.n_clbits())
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
        let sum = hamiltonian.into_sum()?;
        let mps = &mut self.inner;
        py.detach(|| mps.tebd(&sum, time, steps, order))
            .map_err(to_py_err)
    }

    /// Evolve by exp(-iHt) with `steps` steps of two-site TDVP, for
    /// Hamiltonians of any range (TEBD routes long-range terms with swaps).
    /// While bonds are below `max_bond`, each step first enlarges them with
    /// the directions of H|ψ⟩ (a global subspace expansion), so terms on
    /// many qubits act even from a product state.
    #[pyo3(signature = (hamiltonian, time, steps=1))]
    fn tdvp(
        &mut self,
        py: Python<'_>,
        hamiltonian: Observable,
        time: f64,
        steps: usize,
    ) -> PyResult<()> {
        let sum = hamiltonian.into_sum()?;
        let mps = &mut self.inner;
        py.detach(|| mps.tdvp(&sum, time, steps)).map_err(to_py_err)
    }

    /// `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    fn expectation(&self, py: Python<'_>, observable: Observable) -> PyResult<f64> {
        let sum = observable.into_sum()?;
        let mps = &self.inner;
        py.detach(|| mps.expectation(&sum)).map_err(to_py_err)
    }

    /// `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩` for each of `observables` (each anything
    /// `expectation` takes), as a list, sharing the work: each Pauli
    /// string is contracted only over its own span, from environments built
    /// by one sweep from the orthogonality centre, strings with a common
    /// start share their contraction, and strings run in parallel. For many
    /// local observables on a long chain this is far faster than separate
    /// `expectation` calls, which each contract from the string to the
    /// centre. With charges, strings of `I` and `Z` are contracted block by
    /// block.
    fn expectations(&self, py: Python<'_>, observables: Vec<Observable>) -> PyResult<Vec<f64>> {
        let sums = observables
            .into_iter()
            .map(Observable::into_sum)
            .collect::<PyResult<Vec<_>>>()?;
        let mps = &self.inner;
        py.detach(|| mps.expectations(&sums)).map_err(to_py_err)
    }

    /// The amplitude of a basis state, given as a Qiskit-style bitstring
    /// (qubit 0 rightmost) or an integer index.
    fn amplitude(&self, py: Python<'_>, state: BasisState) -> PyResult<C64> {
        let bits = state.bits(self.inner.n_qubits())?;
        Ok(py.detach(|| self.inner.amplitude(&bits)))
    }

    /// The full statevector; at most 30 qubits.
    fn to_statevector(&self, py: Python<'_>) -> PyResult<PyStatevector> {
        if self.inner.n_qubits() > 30 {
            return Err(PyValueError::new_err("too many qubits to expand"));
        }
        let state = py
            .detach(|| Statevector::from_amplitudes(self.inner.to_amplitudes()))
            .map_err(to_py_err)?;
        Ok(PyStatevector::wrap(State::Complex(state), self.rng.clone()))
    }

    /// Draw `shots` basis-state indices; at most 64 qubits.
    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        self.check_indexable()?;
        let Self { inner, rng } = self;
        let samples = py.detach(|| inner.sample(shots, rng));
        Ok(PyArray1::from_vec(py, samples))
    }

    /// Counts keyed by bitstring, most significant qubit first.
    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.check_indexable()?;
        let n = self.inner.n_qubits();
        let Self { inner, rng } = self;
        let counts = py.detach(|| inner.sample_counts(shots, rng));
        let dict = PyDict::new(py);
        for (index, count) in counts {
            dict.set_item(format!("{index:0n$b}"), count)?;
        }
        Ok(dict)
    }
}

impl PyMps {
    fn check_indexable(&self) -> PyResult<()> {
        if self.inner.n_qubits() > usize::BITS as usize {
            return Err(PyValueError::new_err("sampling is limited to 64 qubits"));
        }
        Ok(())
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
    #[pyo3(signature = (n_qubits, max_bond=64, cutoff=1e-14, transfer_rank=None, transfer_cutoff=1e-12, seed=None))]
    fn new(
        n_qubits: usize,
        max_bond: usize,
        cutoff: f64,
        transfer_rank: Option<usize>,
        transfer_cutoff: f64,
        seed: Option<u64>,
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
        Ok(PyPeriodicMps {
            inner,
            rng: rng_from_seed(seed),
        })
    }

    /// Run `circuit` on `|0…0⟩` on the periodic ring.
    #[staticmethod]
    #[pyo3(signature = (circuit, max_bond=64, cutoff=1e-14, seed=None))]
    fn from_circuit(
        py: Python<'_>,
        circuit: PyRef<'_, PyCircuit>,
        max_bond: usize,
        cutoff: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
        let opts = options(max_bond, cutoff)?;
        let circ = &circuit.inner;
        Ok(PyPeriodicMps {
            inner: py
                .detach(|| PeriodicMps::from_circuit(circ, opts))
                .map_err(to_py_err)?,
            rng: rng_from_seed(seed),
        })
    }

    /// Wrap an open-boundary `MPS` as a `PeriodicMPS` with seam bond dimension 1.
    #[staticmethod]
    fn from_mps(py: Python<'_>, mps: PyRef<'_, PyMps>) -> Self {
        let m = &mps.inner;
        let inner = py.detach(|| PeriodicMps::from_mps(m));
        PyPeriodicMps {
            inner,
            rng: mps.rng.clone(),
        }
    }

    /// A random normalised periodic MPS with bond dimension `bond` on every
    /// ring bond (including the `(n - 1, 0)` seam bond).
    #[staticmethod]
    #[pyo3(signature = (n_qubits, bond=4, seed=0, max_bond=64, cutoff=1e-14))]
    fn random(
        py: Python<'_>,
        n_qubits: usize,
        bond: usize,
        seed: u64,
        max_bond: usize,
        cutoff: f64,
    ) -> PyResult<Self> {
        if n_qubits == 0 || bond == 0 {
            return Err(PyValueError::new_err("need at least one qubit and bond"));
        }
        let opts = options(max_bond, cutoff)?;
        Ok(PyPeriodicMps {
            inner: py.detach(|| PeriodicMps::random(n_qubits, bond, seed, opts)),
            rng: rng_from_seed(Some(seed)),
        })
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
    fn set_gpu(&mut self, enabled: bool) -> PyResult<()> {
        #[cfg(feature = "gpu")]
        {
            let ctx = if enabled {
                Some(super::gpu::context()?)
            } else {
                None
            };
            self.inner.set_gpu(ctx).map_err(to_py_err)
        }
        #[cfg(not(feature = "gpu"))]
        if enabled {
            Err(pyo3::exceptions::PyRuntimeError::new_err(
                "ketrs was built without GPU support (the `gpu` feature)",
            ))
        } else {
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

    fn normalise(&mut self, py: Python<'_>) {
        py.detach(|| self.inner.normalise());
    }

    /// Exact periodic trace inner product `⟨self|other⟩`.
    fn inner(&self, py: Python<'_>, other: PyRef<'_, PyPeriodicMps>) -> PyResult<C64> {
        let (a, b) = (&self.inner, &other.inner);
        py.detach(|| a.inner(b)).map_err(to_py_err)
    }

    /// Exact expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    fn expectation(&self, py: Python<'_>, observable: Observable) -> PyResult<f64> {
        let sum = observable.into_sum()?;
        let pmps = &self.inner;
        py.detach(|| pmps.expectation(&sum)).map_err(to_py_err)
    }

    /// Exact batched expectation values `⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩` for every observable.
    fn expectations(&self, py: Python<'_>, observables: Vec<Observable>) -> PyResult<Vec<f64>> {
        let sums = observables
            .into_iter()
            .map(Observable::into_sum)
            .collect::<PyResult<Vec<_>>>()?;
        let pmps = &self.inner;
        py.detach(|| pmps.expectations(&sums)).map_err(to_py_err)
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

    fn sample<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyArray1<usize>>> {
        if self.inner.n_qubits() > usize::BITS as usize {
            return Err(PyValueError::new_err("sampling is limited to 64 qubits"));
        }
        let Self { inner, rng } = self;
        let samples = py.detach(|| inner.sample(shots, rng));
        Ok(PyArray1::from_vec(py, samples))
    }

    fn sample_counts<'py>(
        &mut self,
        py: Python<'py>,
        shots: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if self.inner.n_qubits() > usize::BITS as usize {
            return Err(PyValueError::new_err("sampling is limited to 64 qubits"));
        }
        let n = self.inner.n_qubits();
        let Self { inner, rng } = self;
        let counts = py.detach(|| inner.sample_counts(shots, rng));
        let dict = PyDict::new(py);
        for (index, count) in counts {
            dict.set_item(format!("{index:0n$b}"), count)?;
        }
        Ok(dict)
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
