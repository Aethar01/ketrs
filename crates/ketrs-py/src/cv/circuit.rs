//! Continuous-variable circuit IR types: `Measured`, `ModeState`, `CvChannel`,
//! and `ModeCircuit`.

use super::{CvArg, Matrix2C, Vec1C, extract_passive_vec};
use crate::{PyParameter, to_py_err};
use ketrs::cv::{
    Arg, CvChannel, Measured, Measurement, ModeCircuit, ModeGate, ModeOp, ModeState, TwoModeGate,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A measurement result slot, or a linear form `scale·m + offset` of one,
/// returned by `ModeCircuit.measure_*` for feed-forward gate arguments.
#[pyclass(name = "Measured", module = "ketrs.cv", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub(crate) struct PyMeasured {
    result: Measured,
    scale: f64,
    offset: f64,
}

impl PyMeasured {
    pub(super) fn from_slot(result: Measured) -> Self {
        PyMeasured {
            result,
            scale: 1.0,
            offset: 0.0,
        }
    }

    pub(super) fn arg(&self) -> Arg {
        Arg::Result {
            result: self.result,
            scale: self.scale,
            offset: self.offset,
        }
    }

    fn with(&self, scale: f64, offset: f64) -> Self {
        PyMeasured {
            result: self.result,
            scale,
            offset,
        }
    }
}

#[pymethods]
impl PyMeasured {
    /// Position of this measurement in a shot's result vector.
    #[getter]
    fn index(&self) -> usize {
        self.result.index()
    }
    #[getter]
    fn scale(&self) -> f64 {
        self.scale
    }
    #[getter]
    fn offset(&self) -> f64 {
        self.offset
    }
    fn __mul__(&self, k: f64) -> Self {
        self.with(self.scale * k, self.offset * k)
    }
    fn __rmul__(&self, k: f64) -> Self {
        self.__mul__(k)
    }
    fn __truediv__(&self, k: f64) -> Self {
        self.__mul__(1.0 / k)
    }
    fn __add__(&self, k: f64) -> Self {
        self.with(self.scale, self.offset + k)
    }
    fn __radd__(&self, k: f64) -> Self {
        self.__add__(k)
    }
    fn __sub__(&self, k: f64) -> Self {
        self.__add__(-k)
    }
    fn __rsub__(&self, k: f64) -> Self {
        self.with(-self.scale, k - self.offset)
    }
    fn __neg__(&self) -> Self {
        self.__mul__(-1.0)
    }
    fn __repr__(&self) -> String {
        format!("{}·m{} + {}", self.scale, self.result.index(), self.offset)
    }
}

/// A single-mode input state for [`ModeCircuit.set_input`].
#[pyclass(name = "ModeState", module = "ketrs.cv", frozen, from_py_object)]
#[derive(Clone)]
pub(crate) struct PyModeState {
    pub(super) inner: ModeState,
}

#[pymethods]
impl PyModeState {
    /// Vacuum state `|0⟩`.
    #[staticmethod]
    fn vacuum() -> Self {
        PyModeState {
            inner: ModeState::Vacuum,
        }
    }

    /// Fock state `|n⟩`.
    #[staticmethod]
    fn fock(n: usize) -> Self {
        PyModeState {
            inner: ModeState::Fock(n),
        }
    }

    /// Coherent state `|α⟩ = D(α)|0⟩` with `α = r e^{iφ}`.
    #[staticmethod]
    #[pyo3(signature = (r, phi=0.0))]
    fn coherent(r: f64, phi: f64) -> Self {
        PyModeState {
            inner: ModeState::Coherent { r, phi },
        }
    }

    /// Squeezed vacuum `S(r e^{iφ})|0⟩`.
    #[staticmethod]
    #[pyo3(signature = (r, phi=0.0))]
    fn squeezed(r: f64, phi: f64) -> Self {
        PyModeState {
            inner: ModeState::Squeezed { r, phi },
        }
    }

    /// Thermal state with mean photon number `mean_photons ≥ 0`.
    #[staticmethod]
    fn thermal(mean_photons: f64) -> Self {
        PyModeState {
            inner: ModeState::Thermal { mean_photons },
        }
    }

    /// Cat state `∝ |α⟩ + e^{iπp}|−α⟩` with `α = r e^{iφ}` and `parity = p`.
    #[staticmethod]
    #[pyo3(signature = (r, phi=0.0, parity=0.0))]
    fn cat(r: f64, phi: f64, parity: f64) -> Self {
        PyModeState {
            inner: ModeState::Cat { r, phi, parity },
        }
    }

    /// Finite-energy square GKP qubit `cos(θ/2)|0_ε⟩ + e^{iφ} sin(θ/2)|1_ε⟩`
    /// (`ħ = 2`, grid spacing `√(2π)`, squeezing `-10 log10(tanh ε)` dB).
    #[staticmethod]
    #[pyo3(signature = (epsilon, theta=0.0, phi=0.0))]
    fn gkp(epsilon: f64, theta: f64, phi: f64) -> Self {
        PyModeState {
            inner: ModeState::Gkp {
                epsilon,
                theta,
                phi,
            },
        }
    }

    /// Arbitrary normalised superposition of Fock states `Σ c_n |n⟩`.
    #[staticmethod]
    fn fock_vector(amplitudes: Vec1C<'_>) -> Self {
        PyModeState {
            inner: ModeState::FockVector(amplitudes.to_vec()),
        }
    }

    #[getter]
    fn is_gaussian(&self) -> bool {
        self.inner.is_gaussian()
    }

    #[getter]
    fn is_pure(&self) -> bool {
        self.inner.is_pure()
    }

    #[getter]
    fn is_fock(&self) -> bool {
        self.inner.is_fock()
    }

    fn __repr__(&self) -> String {
        format!("ModeState({:?})", self.inner)
    }
}

/// A single-mode continuous-variable noise channel (`ħ = 2`).
#[pyclass(name = "CvChannel", module = "ketrs.cv", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub(crate) struct PyCvChannel {
    pub(super) inner: CvChannel,
}

#[pymethods]
impl PyCvChannel {
    /// Pure photon loss with energy transmissivity `eta ∈ [0, 1]`.
    #[staticmethod]
    fn loss(eta: f64) -> PyResult<Self> {
        let ch = CvChannel::Loss { eta };
        ch.validate().map_err(to_py_err)?;
        Ok(PyCvChannel { inner: ch })
    }

    /// Thermal loss with transmissivity `eta ∈ [0, 1]` and bath `mean_photons ≥ 0`.
    #[staticmethod]
    fn thermal_loss(eta: f64, mean_photons: f64) -> PyResult<Self> {
        let ch = CvChannel::ThermalLoss { eta, mean_photons };
        ch.validate().map_err(to_py_err)?;
        Ok(PyCvChannel { inner: ch })
    }

    /// Phase damping (dephasing) with angle standard deviation `sigma ≥ 0`.
    #[staticmethod]
    fn dephasing(sigma: f64) -> PyResult<Self> {
        let ch = CvChannel::Dephasing { sigma };
        ch.validate().map_err(to_py_err)?;
        Ok(PyCvChannel { inner: ch })
    }

    /// Isotropic Gaussian additive noise adding `variance ≥ 0` to `V_xx` and `V_pp`.
    #[staticmethod]
    fn additive_noise(variance: f64) -> PyResult<Self> {
        let ch = CvChannel::AdditiveNoise { variance };
        ch.validate().map_err(to_py_err)?;
        Ok(PyCvChannel { inner: ch })
    }

    fn __repr__(&self) -> String {
        format!("CvChannel({:?})", self.inner)
    }
}

/// A continuous-variable (qumode) circuit with Strawberry Fields conventions
/// (`ħ = 2`, `x̂ = a + a†`, `p̂ = −i(a − a†)`).
#[pyclass(name = "ModeCircuit", module = "ketrs.cv", from_py_object)]
#[derive(Clone)]
pub(crate) struct PyModeCircuit {
    pub(super) inner: ModeCircuit,
}

impl PyModeCircuit {
    fn push_op(mut slf: PyRefMut<'_, Self>, op: ModeOp) -> PyResult<PyRefMut<'_, Self>> {
        slf.inner.push(op).map_err(to_py_err)?;
        Ok(slf)
    }
}

#[pymethods]
impl PyModeCircuit {
    /// A circuit on `n_modes` modes, all starting in the vacuum.
    #[new]
    fn new(n_modes: usize) -> Self {
        PyModeCircuit {
            inner: ModeCircuit::new(n_modes),
        }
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
    fn is_gaussian(&self) -> bool {
        self.inner.is_gaussian()
    }

    #[getter]
    fn is_passive(&self) -> bool {
        self.inner.is_passive()
    }

    #[getter]
    fn conserves_photons(&self) -> bool {
        self.inner.conserves_photons()
    }

    #[getter]
    fn is_unitary(&self) -> bool {
        self.inner.is_unitary()
    }

    /// Create a new circuit parameter.
    fn parameter(&mut self) -> PyParameter {
        PyParameter::from_param(self.inner.parameter())
    }

    /// Create `n` new circuit parameters.
    fn parameters(&mut self, n: usize) -> Vec<PyParameter> {
        self.inner
            .parameters(n)
            .into_iter()
            .map(PyParameter::from_param)
            .collect()
    }

    /// Return a new circuit with all parameters replaced by `values`.
    fn bind(&self, values: Vec<f64>) -> PyResult<Self> {
        Ok(PyModeCircuit {
            inner: self.inner.bind(&values).map_err(to_py_err)?,
        })
    }

    /// Set `mode`'s initial state.
    fn set_input<'py>(
        mut slf: PyRefMut<'py, Self>,
        mode: usize,
        state: PyModeState,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.inner.set_input(mode, state.inner).map_err(to_py_err)?;
        Ok(slf)
    }

    /// Rotation `R(φ)`.
    fn rotation<'py>(
        slf: PyRefMut<'py, Self>,
        phi: CvArg,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::Gate {
                gate: ModeGate::Rotation { phi: phi.to_arg() },
                mode,
            },
        )
    }

    /// Displacement `D(r e^{iφ})`.
    fn displace<'py>(
        slf: PyRefMut<'py, Self>,
        r: CvArg,
        phi: CvArg,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::Gate {
                gate: ModeGate::Displacement {
                    r: r.to_arg(),
                    phi: phi.to_arg(),
                },
                mode,
            },
        )
    }

    /// Squeezing `S(r e^{iφ})`.
    fn squeeze<'py>(
        slf: PyRefMut<'py, Self>,
        r: CvArg,
        phi: CvArg,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::Gate {
                gate: ModeGate::Squeezing {
                    r: r.to_arg(),
                    phi: phi.to_arg(),
                },
                mode,
            },
        )
    }

    /// Quadratic phase `P(s)`.
    fn quadratic_phase<'py>(
        slf: PyRefMut<'py, Self>,
        s: CvArg,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::Gate {
                gate: ModeGate::QuadraticPhase { s: s.to_arg() },
                mode,
            },
        )
    }

    /// Cubic phase `V(γ)` (non-Gaussian).
    fn cubic_phase<'py>(
        slf: PyRefMut<'py, Self>,
        gamma: CvArg,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::Gate {
                gate: ModeGate::CubicPhase {
                    gamma: gamma.to_arg(),
                },
                mode,
            },
        )
    }

    /// Kerr `K(κ)` (non-Gaussian).
    fn kerr<'py>(
        slf: PyRefMut<'py, Self>,
        kappa: CvArg,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::Gate {
                gate: ModeGate::Kerr {
                    kappa: kappa.to_arg(),
                },
                mode,
            },
        )
    }

    /// Beam splitter `BS(θ, φ)` on `(a, b)`.
    fn beam_splitter<'py>(
        slf: PyRefMut<'py, Self>,
        theta: CvArg,
        phi: CvArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::TwoModeGate {
                gate: TwoModeGate::BeamSplitter {
                    theta: theta.to_arg(),
                    phi: phi.to_arg(),
                },
                modes: [a, b],
            },
        )
    }

    /// Two-mode squeezing `S₂(r e^{iφ})` on `(a, b)`.
    fn two_mode_squeeze<'py>(
        slf: PyRefMut<'py, Self>,
        r: CvArg,
        phi: CvArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::TwoModeGate {
                gate: TwoModeGate::TwoModeSqueezing {
                    r: r.to_arg(),
                    phi: phi.to_arg(),
                },
                modes: [a, b],
            },
        )
    }

    /// `CX(s)` with control `a` and target `b`.
    fn cx<'py>(
        slf: PyRefMut<'py, Self>,
        s: CvArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::TwoModeGate {
                gate: TwoModeGate::ControlledX { s: s.to_arg() },
                modes: [a, b],
            },
        )
    }

    /// `CZ(s)` on `(a, b)`.
    fn cz<'py>(
        slf: PyRefMut<'py, Self>,
        s: CvArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::TwoModeGate {
                gate: TwoModeGate::ControlledZ { s: s.to_arg() },
                modes: [a, b],
            },
        )
    }

    /// Cross-Kerr `CK(κ)` on `(a, b)` (non-Gaussian).
    fn cross_kerr<'py>(
        slf: PyRefMut<'py, Self>,
        kappa: CvArg,
        a: usize,
        b: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        Self::push_op(
            slf,
            ModeOp::TwoModeGate {
                gate: TwoModeGate::CrossKerr {
                    kappa: kappa.to_arg(),
                },
                modes: [a, b],
            },
        )
    }

    /// Linear-optics unitary block `U` on `modes` (`α → U α`).
    fn passive<'py>(
        mut slf: PyRefMut<'py, Self>,
        modes: Vec<usize>,
        matrix: Matrix2C<'_>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let mat = extract_passive_vec(modes.len(), &matrix)?;
        slf.inner.passive(&modes, mat).map_err(to_py_err)?;
        Ok(slf)
    }

    /// Apply a single-mode CPTP noise channel (`CvChannel`) on `mode`.
    fn apply_channel<'py>(
        mut slf: PyRefMut<'py, Self>,
        channel: PyCvChannel,
        mode: usize,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.inner
            .apply_channel(channel.inner, mode)
            .map_err(to_py_err)?;
        Ok(slf)
    }

    /// Destructive homodyne measurement of `x̂ cos φ + p̂ sin φ` on `mode`.
    fn measure_homodyne(&mut self, phi: CvArg, mode: usize) -> PyResult<PyMeasured> {
        let m = self
            .inner
            .try_measure(Measurement::Homodyne { phi: phi.to_arg() }, mode)
            .map_err(to_py_err)?;
        Ok(PyMeasured::from_slot(m))
    }

    /// Destructive measurement of `x̂` on `mode`.
    fn measure_x(&mut self, mode: usize) -> PyResult<PyMeasured> {
        self.measure_homodyne(CvArg::Value(0.0), mode)
    }

    /// Destructive measurement of `p̂` on `mode`.
    fn measure_p(&mut self, mode: usize) -> PyResult<PyMeasured> {
        self.measure_homodyne(CvArg::Value(std::f64::consts::FRAC_PI_2), mode)
    }

    /// Destructive heterodyne measurement on `mode`, returning `(re, im)` slots.
    fn measure_heterodyne(&mut self, mode: usize) -> PyResult<(PyMeasured, PyMeasured)> {
        if mode >= self.inner.n_modes() {
            return Err(PyValueError::new_err(format!(
                "mode {mode} out of range for {} modes",
                self.inner.n_modes()
            )));
        }
        let (re, im) = self.inner.measure_heterodyne(mode);
        Ok((PyMeasured::from_slot(re), PyMeasured::from_slot(im)))
    }

    /// Destructive photon-number measurement on `mode`.
    fn measure_photons(&mut self, mode: usize) -> PyResult<PyMeasured> {
        let m = self
            .inner
            .try_measure(Measurement::PhotonCount, mode)
            .map_err(to_py_err)?;
        Ok(PyMeasured::from_slot(m))
    }

    /// Destructive threshold measurement on `mode` (0 or 1).
    fn measure_threshold(&mut self, mode: usize) -> PyResult<PyMeasured> {
        let m = self
            .inner
            .try_measure(Measurement::Threshold, mode)
            .map_err(to_py_err)?;
        Ok(PyMeasured::from_slot(m))
    }

    fn __repr__(&self) -> String {
        format!(
            "ModeCircuit(n_modes={}, ops={}, n_results={})",
            self.inner.n_modes(),
            self.inner.ops().len(),
            self.inner.n_results()
        )
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMeasured>()?;
    m.add_class::<PyModeState>()?;
    m.add_class::<PyModeCircuit>()?;
    m.add_class::<PyCvChannel>()?;
    Ok(())
}
