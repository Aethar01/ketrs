//! Automatic backend planner for continuous-variable ([`ModeCircuit`]) circuits.
//!
//! Inspects a circuit's input states, gates, measurements, mode count, and
//! liveness window width to pick the fastest exact or controlled-accuracy
//! engine, while always allowing callers to override the choice explicitly.

use super::boson_sampling::boson_sample;
use super::circuit::{Measurement, ModeCircuit, ModeOp};
use super::fixed_n::{FixedNFockState, fuse_passive_op};
use super::fock::{FockDensityMatrix, FockState};
use super::gate::{ModeGate, TwoModeGate};
use super::gaussian::GaussianState;
use super::gbs_sampler::{sample_gbs_pnr, sample_gbs_threshold};
use super::hybrid::{HybridCircuit, HybridOp};
use super::mixture::{GaussianMixture, MixtureOptions};
use super::mps::{BosonicMps, BosonicMpsOptions};
use super::state::ModeState;
use super::window::WindowSampler;
use crate::error::Error;
use num_complex::Complex64 as C64;
use rand::Rng;

/// Maximum dense cutoff-Fock Hilbert dimension (`d^m`) before the planner
/// switches from [`CvBackend::Fock`] to [`CvBackend::BosonicMps`].
const MAX_DENSE_FOCK_DIM: usize = 1 << 18; // 262,144 amplitudes (~4 MiB)

/// Maximum fixed-N Hilbert dimension `C(m + N - 1, N)` before the planner
/// prefers [`CvBackend::BosonSampler`] over [`CvBackend::FixedN`] for
/// sampling workloads.
const MAX_FIXED_N_SAMPLING_DIM: usize = 200_000;

/// Maximum sliding-window width `W` for which [`CvBackend::WindowSampler`]
/// is automatically selected for streaming circuits with mid-circuit
/// measurements.
const MAX_AUTO_WINDOW_WIDTH: usize = 4;

/// Maximum initial Gaussian-mixture term count for automatic selection of
/// [`CvBackend::GaussianMixture`].
const MAX_AUTO_MIXTURE_TERMS: usize = 65_536;

/// Continuous-variable simulation backend selectable by the planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CvBackend {
    /// Exact covariance-matrix Gaussian simulator (`GaussianState`).
    Gaussian,
    /// Linear-combination-of-Gaussians simulator (`GaussianMixture`, Bourassa et al.).
    GaussianMixture,
    /// Exact photon-number-conserving SLOS / Fock simulator (`FixedNFockState`).
    FixedN,
    /// Exact Clifford & Clifford boson sampler (`boson_sample`).
    BosonSampler,
    /// Exact Quesada–Arrazola GBS chain-rule sampler (`sample_gbs_pnr` / `sample_gbs_threshold`).
    GbsSampler,
    /// Sliding-window Fock sampler (`WindowSampler`) for local / time-bin circuits.
    WindowSampler,
    /// Universal cutoff Fock statevector (`FockState`).
    Fock,
    /// Exact cutoff Fock density matrix (`FockDensityMatrix`) for mixed inputs / noisy circuits.
    FockDensityMatrix,
    /// Bosonic Matrix Product State (`BosonicMps`) for large 1D / weakly entangled circuits.
    BosonicMps,
}

impl CvBackend {
    /// Short lowercase identifier matching the Python API.
    pub fn as_str(self) -> &'static str {
        match self {
            CvBackend::Gaussian => "gaussian",
            CvBackend::GaussianMixture => "gaussian_mixture",
            CvBackend::FixedN => "fixed_n",
            CvBackend::BosonSampler => "boson_sampler",
            CvBackend::GbsSampler => "gbs_sampler",
            CvBackend::WindowSampler => "window_sampler",
            CvBackend::Fock => "fock",
            CvBackend::FockDensityMatrix => "fock_density_matrix",
            CvBackend::BosonicMps => "bosonic_mps",
        }
    }

    /// Parse a backend name (case-insensitive).
    pub fn parse(name: &str) -> Result<Self, Error> {
        match name.to_ascii_lowercase().as_str() {
            "gaussian" => Ok(CvBackend::Gaussian),
            "gaussian_mixture" | "mixture" | "lcg" => Ok(CvBackend::GaussianMixture),
            "fixed_n" | "slos" => Ok(CvBackend::FixedN),
            "boson_sampler" | "boson" => Ok(CvBackend::BosonSampler),
            "gbs_sampler" | "gbs" => Ok(CvBackend::GbsSampler),
            "window_sampler" | "window" => Ok(CvBackend::WindowSampler),
            "fock" => Ok(CvBackend::Fock),
            "fock_density_matrix" | "density_matrix" | "dm" => Ok(CvBackend::FockDensityMatrix),
            "bosonic_mps" | "mps" => Ok(CvBackend::BosonicMps),
            _ => Err(Error::InvalidArgument(format!(
                "unknown CV backend {name:?}; expected one of gaussian, gaussian_mixture, \
                 fixed_n, boson_sampler, gbs_sampler, window_sampler, fock, \
                 fock_density_matrix, bosonic_mps"
            ))),
        }
    }
}

/// Options controlling automatic CV backend planning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanOptions {
    /// Fock cutoff `d` for Fock / MPS / Window backends (`None` picks a default
    /// from the circuit's inputs).
    pub cutoff: Option<usize>,
    /// Maximum bond dimension for [`CvBackend::BosonicMps`] (default `64`).
    pub max_bond: usize,
    /// Target accuracy tolerance for approximate backends (default `1e-6`).
    pub tolerance: f64,
    /// Whether the caller intends to draw samples rather than inspect full state
    /// amplitudes or moments (enables `BosonSampler`, `GbsSampler`, `WindowSampler`).
    pub sampling: bool,
    /// Optional explicit override: when `Some`, always choose this backend.
    pub prefer_backend: Option<CvBackend>,
}

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            cutoff: None,
            max_bond: 64,
            tolerance: 1e-6,
            sampling: false,
            prefer_backend: None,
        }
    }
}

/// Output of [`plan_circuit`]: the chosen backend, rationale, and recommended
/// truncation parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CvPlan {
    /// Selected simulation backend.
    pub backend: CvBackend,
    /// Human-readable explanation of why this backend was chosen.
    pub reason: String,
    /// Recommended Fock cutoff (if the chosen backend uses one).
    pub cutoff: Option<usize>,
    /// Recommended MPS bond dimension (if `BosonicMps` was chosen).
    pub max_bond: Option<usize>,
    /// Active causal window width (reported for `WindowSampler` and local/time-bin
    /// `GbsSampler` circuits).
    pub window_width: Option<usize>,
}

/// Polymorphic CV state produced by [`CvPlan::run`] and [`run_cv`].
#[derive(Clone, Debug)]
pub enum CvState {
    /// Exact covariance-matrix Gaussian state.
    Gaussian(GaussianState),
    /// Linear-combination-of-Gaussians mixture.
    GaussianMixture(GaussianMixture),
    /// Photon-number-conserving fixed-N Fock state.
    FixedN(FixedNFockState),
    /// Dense cutoff Fock statevector.
    Fock(FockState),
    /// Cutoff Fock density matrix.
    FockDensityMatrix(FockDensityMatrix),
    /// Bosonic Matrix Product State.
    BosonicMps(BosonicMps),
}

impl CvPlan {
    /// Execute a measurement-free [`ModeCircuit`] on the planned state backend.
    ///
    /// Sampling-only plans (`BosonSampler`, `GbsSampler`, `WindowSampler`)
    /// cannot return a state object; use [`CvPlan::sample`] or re-plan with
    /// `sampling: false`.
    pub fn run(&self, circuit: &ModeCircuit) -> Result<CvState, Error> {
        let cutoff = self.cutoff.unwrap_or_else(|| estimate_cutoff(circuit));
        let max_bond = self.max_bond.unwrap_or(64);
        match self.backend {
            CvBackend::Gaussian => Ok(CvState::Gaussian(GaussianState::from_circuit(circuit)?)),
            CvBackend::GaussianMixture => Ok(CvState::GaussianMixture(
                GaussianMixture::from_circuit(circuit, MixtureOptions::default())?,
            )),
            CvBackend::FixedN => Ok(CvState::FixedN(FixedNFockState::from_circuit(circuit)?)),
            CvBackend::Fock => Ok(CvState::Fock(FockState::from_circuit(circuit, cutoff)?)),
            CvBackend::FockDensityMatrix => Ok(CvState::FockDensityMatrix(
                FockDensityMatrix::from_circuit(circuit, cutoff)?,
            )),
            CvBackend::BosonicMps => Ok(CvState::BosonicMps(BosonicMps::from_circuit(
                circuit,
                cutoff,
                BosonicMpsOptions {
                    max_bond,
                    ..BosonicMpsOptions::default()
                },
            )?)),
            CvBackend::BosonSampler | CvBackend::GbsSampler | CvBackend::WindowSampler => {
                Err(Error::InvalidArgument(format!(
                    "planned backend {:?} is a sampling-only backend; call plan.sample(circuit, shots) \
                     or plan_circuit(circuit, sampling=false)",
                    self.backend.as_str()
                )))
            }
        }
    }

    /// Draw `shots` measurement samples from `circuit` using the planned backend.
    ///
    /// Returns `shots` rows, each of length `circuit.n_results()`.
    pub fn sample<R: Rng + ?Sized>(
        &self,
        circuit: &ModeCircuit,
        shots: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if shots == 0 {
            return Ok(Vec::new());
        }
        let cutoff = self.cutoff.unwrap_or_else(|| estimate_cutoff(circuit));
        let max_bond = self.max_bond.unwrap_or(64);
        match self.backend {
            CvBackend::Gaussian => GaussianState::sample(circuit, shots, rng),
            CvBackend::GaussianMixture => {
                GaussianMixture::sample(circuit, MixtureOptions::default(), shots, rng)
            }
            CvBackend::FixedN => FixedNFockState::sample(circuit, shots, rng),
            CvBackend::Fock => FockState::sample(circuit, cutoff, shots, rng),
            CvBackend::BosonicMps => BosonicMps::sample(
                circuit,
                cutoff,
                BosonicMpsOptions {
                    max_bond,
                    ..BosonicMpsOptions::default()
                },
                shots,
                rng,
            ),
            CvBackend::WindowSampler => WindowSampler::sample(circuit, cutoff, shots, rng),
            CvBackend::GbsSampler => sample_planned_gbs(circuit, shots, rng),
            CvBackend::BosonSampler => sample_planned_boson(circuit, shots, rng),
            CvBackend::FockDensityMatrix => sample_planned_fock_dm(circuit, cutoff, shots, rng),
        }
    }
}

/// Automatically plan and execute a measurement-free [`ModeCircuit`].
pub fn run_cv(circuit: &ModeCircuit, options: &PlanOptions) -> Result<CvState, Error> {
    let mut opts = *options;
    opts.sampling = false;
    let plan = plan_circuit(circuit, &opts);
    plan.run(circuit)
}

/// Automatically plan and sample `shots` trajectories from a [`ModeCircuit`].
pub fn sample_cv<R: Rng + ?Sized>(
    circuit: &ModeCircuit,
    shots: usize,
    options: &PlanOptions,
    rng: &mut R,
) -> Result<Vec<Vec<f64>>, Error> {
    let mut opts = *options;
    opts.sampling = true;
    let plan = plan_circuit(circuit, &opts);
    plan.sample(circuit, shots, rng)
}

fn split_terminal_fock_measurements(
    circuit: &ModeCircuit,
) -> Result<(ModeCircuit, Vec<(usize, bool)>), Error> {
    let ops = circuit.ops();
    let first_meas = ops
        .iter()
        .position(|op| matches!(op, ModeOp::Measure { .. }))
        .unwrap_or(ops.len());
    let mut meas = Vec::new();
    for op in &ops[first_meas..] {
        match op {
            ModeOp::Measure {
                measurement: Measurement::PhotonCount,
                mode,
                ..
            } => meas.push((*mode, false)),
            ModeOp::Measure {
                measurement: Measurement::Threshold,
                mode,
                ..
            } => meas.push((*mode, true)),
            _ => {
                return Err(Error::InvalidArgument(
                    "planned sampler requires terminal photon-number or threshold measurements"
                        .into(),
                ));
            }
        }
    }
    let mut prefix = ModeCircuit::new(circuit.n_modes());
    for (mode, st) in circuit.inputs().iter().enumerate() {
        prefix.set_input(mode, st.clone())?;
    }
    for op in &ops[..first_meas] {
        prefix.push(op.clone())?;
    }
    Ok((prefix, meas))
}

fn sample_planned_gbs<R: Rng + ?Sized>(
    circuit: &ModeCircuit,
    shots: usize,
    rng: &mut R,
) -> Result<Vec<Vec<f64>>, Error> {
    let (prefix, meas) = split_terminal_fock_measurements(circuit)?;
    if meas.is_empty() {
        return Ok(vec![Vec::new(); shots]);
    }
    let state = GaussianState::from_circuit(&prefix)?;
    let all_threshold = meas.iter().all(|&(_, is_thresh)| is_thresh);
    if all_threshold {
        let clicks = sample_gbs_threshold(&state, shots, rng)?;
        Ok(clicks
            .into_iter()
            .map(|row| {
                meas.iter()
                    .map(|&(mode, _)| if row[mode] { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect())
    } else {
        let counts = sample_gbs_pnr(&state, None, shots, rng)?;
        Ok(counts
            .into_iter()
            .map(|row| {
                meas.iter()
                    .map(|&(mode, is_thresh)| {
                        if is_thresh {
                            if row[mode] > 0 { 1.0 } else { 0.0 }
                        } else {
                            row[mode] as f64
                        }
                    })
                    .collect()
            })
            .collect())
    }
}

fn sample_planned_boson<R: Rng + ?Sized>(
    circuit: &ModeCircuit,
    shots: usize,
    rng: &mut R,
) -> Result<Vec<Vec<f64>>, Error> {
    let (prefix, meas) = split_terminal_fock_measurements(circuit)?;
    if meas.is_empty() {
        return Ok(vec![Vec::new(); shots]);
    }
    let m = circuit.n_modes();
    let mut input = Vec::with_capacity(m);
    for st in circuit.inputs() {
        match *st {
            ModeState::Vacuum => input.push(0),
            ModeState::Fock(n) => input.push(n),
            _ => {
                return Err(Error::InvalidArgument(
                    "BosonSampler requires Vacuum or Fock inputs".into(),
                ));
            }
        }
    }
    let mut u = vec![C64::new(0.0, 0.0); m * m];
    for i in 0..m {
        u[i * m + i] = C64::new(1.0, 0.0);
    }
    for op in prefix.ops() {
        fuse_passive_op(&mut u, m, op)?;
    }
    let samples = boson_sample(&u, &input, shots, rng)?;
    Ok(samples
        .into_iter()
        .map(|row| {
            meas.iter()
                .map(|&(mode, is_thresh)| {
                    if is_thresh {
                        if row[mode] > 0 { 1.0 } else { 0.0 }
                    } else {
                        row[mode] as f64
                    }
                })
                .collect()
        })
        .collect())
}

fn sample_planned_fock_dm<R: Rng + ?Sized>(
    circuit: &ModeCircuit,
    cutoff: usize,
    shots: usize,
    rng: &mut R,
) -> Result<Vec<Vec<f64>>, Error> {
    let (prefix, meas) = split_terminal_fock_measurements(circuit)?;
    if meas.is_empty() {
        return Ok(vec![Vec::new(); shots]);
    }
    let dm = FockDensityMatrix::from_circuit(&prefix, cutoff)?;
    let probs = dm.probabilities();
    let total: f64 = probs.iter().sum();
    if total <= 0.0 {
        return Err(Error::InvalidArgument(
            "FockDensityMatrix has zero trace".into(),
        ));
    }
    let mut cdf = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in &probs {
        acc += p.max(0.0) / total;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    let n_modes = circuit.n_modes();
    let mut strides = vec![1usize; n_modes];
    for i in 1..n_modes {
        strides[i] = strides[i - 1] * cutoff;
    }
    let mut out = Vec::with_capacity(shots);
    for _ in 0..shots {
        let r: f64 = rng.random();
        let idx = cdf.partition_point(|&c| c < r).min(probs.len() - 1);
        let row = meas
            .iter()
            .map(|&(mode, is_thresh)| {
                let n = (idx / strides[mode]) % cutoff;
                if is_thresh {
                    if n > 0 { 1.0 } else { 0.0 }
                } else {
                    n as f64
                }
            })
            .collect();
        out.push(row);
    }
    Ok(out)
}

/// Choose the fastest appropriate CV engine for `circuit`.
///
/// The automatic choice follows `PLAN.md` and can always be overridden via
/// [`PlanOptions::prefer_backend`]:
/// 1. Pure Gaussian circuits → [`CvBackend::Gaussian`] (or [`CvBackend::GbsSampler`]
///    when sampling terminal PNR/threshold measurements).
/// 2. Gaussian gates + non-Gaussian inputs (cat, GKP, Fock) without PNR/threshold
///    measurements → [`CvBackend::GaussianMixture`].
/// 3. Passive linear optics with Fock inputs → [`CvBackend::BosonSampler`] for
///    large sampling problems, else [`CvBackend::FixedN`].
/// 4. Number-conserving circuits (passive + Kerr/CrossKerr) with Fock inputs →
///    [`CvBackend::FixedN`].
/// 5. Streaming / local circuits with small liveness window width →
///    [`CvBackend::WindowSampler`].
/// 6. Universal non-Gaussian circuits → [`CvBackend::Fock`] when `d^m` fits in
///    memory, else [`CvBackend::BosonicMps`].
pub fn plan_circuit(circuit: &ModeCircuit, options: &PlanOptions) -> CvPlan {
    let m = circuit.n_modes();
    let cutoff = options.cutoff.unwrap_or_else(|| estimate_cutoff(circuit));

    if let Some(backend) = options.prefer_backend {
        return CvPlan {
            backend,
            reason: format!("explicitly overridden to {}", backend.as_str()),
            cutoff: matches!(
                backend,
                CvBackend::Fock
                    | CvBackend::FockDensityMatrix
                    | CvBackend::BosonicMps
                    | CvBackend::WindowSampler
            )
            .then_some(cutoff),
            max_bond: (backend == CvBackend::BosonicMps).then_some(options.max_bond),
            window_width: (backend == CvBackend::WindowSampler)
                .then(|| WindowSampler::max_window_width(circuit)),
        };
    }

    let ops = circuit.ops();
    let inputs = circuit.inputs();
    let all_gaussian_inputs = inputs.iter().all(ModeState::is_gaussian);
    let all_fock_inputs = inputs.iter().all(ModeState::is_fock);
    let all_pure_inputs = inputs.iter().all(ModeState::is_pure);
    let has_channels = ops.iter().any(|op| matches!(op, ModeOp::Channel { .. }));
    let all_lcg_inputs = inputs
        .iter()
        .all(|s| !matches!(s, ModeState::FockVector(_)));

    let all_gaussian_gates = ops.iter().all(|op| match op {
        ModeOp::Gate { gate, .. } => gate.is_gaussian(),
        ModeOp::TwoModeGate { gate, .. } => gate.is_gaussian(),
        ModeOp::Channel { .. } => op.is_gaussian(),
        ModeOp::Passive { .. } | ModeOp::Measure { .. } => true,
    });

    let has_pnr_or_thresh = ops.iter().any(|op| {
        matches!(
            op,
            ModeOp::Measure {
                measurement: Measurement::PhotonCount | Measurement::Threshold,
                ..
            }
        )
    });
    let has_hom_or_het = ops.iter().any(|op| {
        matches!(
            op,
            ModeOp::Measure {
                measurement: Measurement::Homodyne { .. } | Measurement::Heterodyne,
                ..
            }
        )
    });
    let has_measurements = has_pnr_or_thresh || has_hom_or_het;
    let terminal_measurements_only = has_measurements && {
        let first_m = ops
            .iter()
            .position(|op| matches!(op, ModeOp::Measure { .. }))
            .unwrap_or(ops.len());
        ops[first_m..]
            .iter()
            .all(|op| matches!(op, ModeOp::Measure { .. }))
    };

    // 1. Pure Gaussian circuits (homodyne/heterodyne or unitary) -> GaussianState;
    //    Gaussian + terminal PNR/threshold sampling -> GbsSampler (reporting
    //    narrow causal window width for local / time-bin circuits).
    if all_gaussian_inputs && all_gaussian_gates {
        if has_pnr_or_thresh && !has_hom_or_het && terminal_measurements_only && options.sampling {
            if m > 1 {
                let width = WindowSampler::max_window_width(circuit);
                if width < m && width <= MAX_AUTO_WINDOW_WIDTH {
                    return CvPlan {
                        backend: CvBackend::GbsSampler,
                        reason: format!(
                            "local/time-bin Gaussian circuit on {m} modes with causal window width {width} (GBS PNR/threshold sampling)"
                        ),
                        cutoff: None,
                        max_bond: None,
                        window_width: Some(width),
                    };
                }
            }
            return CvPlan {
                backend: CvBackend::GbsSampler,
                reason: "Gaussian circuit with terminal PNR/threshold sampling".into(),
                cutoff: None,
                max_bond: None,
                window_width: None,
            };
        }
        if !has_pnr_or_thresh {
            return CvPlan {
                backend: CvBackend::Gaussian,
                reason: "all inputs, gates, and measurements are Gaussian".into(),
                cutoff: None,
                max_bond: None,
                window_width: None,
            };
        }
    }

    // 2. Photon-number-conserving circuits with Fock inputs -> WindowSampler
    //    (narrow causal window on large sampling workloads), FixedN, or BosonSampler.
    if all_fock_inputs && circuit.conserves_photons() && !has_hom_or_het {
        let total_n: usize = inputs
            .iter()
            .map(|s| match *s {
                ModeState::Fock(n) => n,
                _ => 0,
            })
            .sum();
        let dim = super::fixed_n::FixedNFockState::basis_dim(m, total_n);
        if options.sampling && has_measurements && m > 1 && dim > MAX_FIXED_N_SAMPLING_DIM {
            let width = WindowSampler::max_window_width(circuit);
            if width < m && width <= MAX_AUTO_WINDOW_WIDTH {
                return CvPlan {
                    backend: CvBackend::WindowSampler,
                    reason: format!(
                        "streaming Fock circuit on {m} modes has narrow causal window width {width} (N={total_n})"
                    ),
                    cutoff: None,
                    max_bond: None,
                    window_width: Some(width),
                };
            }
        }
        if options.sampling
            && circuit.is_passive()
            && terminal_measurements_only
            && dim > MAX_FIXED_N_SAMPLING_DIM
        {
            return CvPlan {
                backend: CvBackend::BosonSampler,
                reason: format!(
                    "passive Fock sampling with large subspace C({m}+{total_n}-1, {total_n}) = {dim}"
                ),
                cutoff: None,
                max_bond: None,
                window_width: None,
            };
        }
        if dim <= 2_000_000 {
            return CvPlan {
                backend: CvBackend::FixedN,
                reason: format!("photon-number-conserving Fock circuit (N={total_n}, dim={dim})"),
                cutoff: None,
                max_bond: None,
                window_width: None,
            };
        }
        if options.sampling && circuit.is_passive() && terminal_measurements_only {
            return CvPlan {
                backend: CvBackend::BosonSampler,
                reason: format!("passive Fock sampling (m={m}, N={total_n})"),
                cutoff: None,
                max_bond: None,
                window_width: None,
            };
        }
    }

    // 3. Gaussian gates + non-Gaussian inputs (cat / GKP / Fock) without PNR/threshold.
    if all_gaussian_gates && !all_gaussian_inputs && all_lcg_inputs && !has_pnr_or_thresh {
        let est_terms = estimate_lcg_terms(inputs, options.tolerance);
        if est_terms <= MAX_AUTO_MIXTURE_TERMS {
            return CvPlan {
                backend: CvBackend::GaussianMixture,
                reason: format!("Gaussian circuit on non-Gaussian inputs (~{est_terms} LCG terms)"),
                cutoff: None,
                max_bond: None,
                window_width: None,
            };
        }
    }

    // 4. Local / streaming pure-input circuits with mid-circuit measurements -> WindowSampler.
    if options.sampling && all_pure_inputs && has_measurements && m > 1 {
        let width = WindowSampler::max_window_width(circuit);
        if width < m && width <= MAX_AUTO_WINDOW_WIDTH {
            return CvPlan {
                backend: CvBackend::WindowSampler,
                reason: format!(
                    "streaming circuit on {m} modes has narrow active window width {width}"
                ),
                cutoff: Some(cutoff),
                max_bond: None,
                window_width: Some(width),
            };
        }
    }

    // 5. Non-Gaussian circuits with mixed inputs or inline noise channels:
    //    FockState::sample handles pure-input sampling trajectories with channels;
    //    exact state evolution or mixed inputs require FockDensityMatrix (BosonicMps
    //    does not support mixed inputs or noise channels).
    if !all_pure_inputs || has_channels {
        if options.sampling && all_pure_inputs {
            return CvPlan {
                backend: CvBackend::Fock,
                reason: format!(
                    "noisy non-Gaussian sampling circuit uses FockState trajectories ({cutoff}^{m} amplitudes)"
                ),
                cutoff: Some(cutoff),
                max_bond: None,
                window_width: None,
            };
        }
        return CvPlan {
            backend: CvBackend::FockDensityMatrix,
            reason: format!(
                "non-Gaussian circuit with mixed inputs or noise channels requires FockDensityMatrix (dim={cutoff}^{m})"
            ),
            cutoff: Some(cutoff),
            max_bond: None,
            window_width: None,
        };
    }

    // 6. Universal pure non-Gaussian: dense FockState if d^m fits, else BosonicMps.
    let fock_dim = (cutoff as u128).checked_pow(m as u32);
    if fock_dim.is_some_and(|dim| dim <= MAX_DENSE_FOCK_DIM as u128) {
        CvPlan {
            backend: CvBackend::Fock,
            reason: format!(
                "universal non-Gaussian circuit fits in dense Fock state ({cutoff}^{m} amplitudes)"
            ),
            cutoff: Some(cutoff),
            max_bond: None,
            window_width: None,
        }
    } else {
        CvPlan {
            backend: CvBackend::BosonicMps,
            reason: format!(
                "non-Gaussian circuit ({cutoff}^{m} > {MAX_DENSE_FOCK_DIM}) exceeds dense Fock budget; using BosonicMps"
            ),
            cutoff: Some(cutoff),
            max_bond: Some(options.max_bond),
            window_width: None,
        }
    }
}

/// Estimate a conservative default Fock cutoff `d` from a [`ModeCircuit`]'s
/// inputs and displacement / squeezing gates.
pub fn estimate_cutoff(circuit: &ModeCircuit) -> usize {
    let mut d = estimate_input_cutoff(circuit.inputs());
    let mut r_disp = 0.0f64;
    let mut r_sq = 0.0f64;
    for op in circuit.ops() {
        match op {
            ModeOp::Gate {
                gate: ModeGate::Displacement { r, .. },
                ..
            } => {
                if let Ok(v) = r.evaluate(&[]) {
                    r_disp += v.abs();
                }
            }
            ModeOp::Gate {
                gate: ModeGate::Squeezing { r, .. },
                ..
            } => {
                if let Ok(v) = r.evaluate(&[]) {
                    r_sq += v.abs();
                }
            }
            ModeOp::TwoModeGate {
                gate: TwoModeGate::TwoModeSqueezing { r, .. },
                ..
            } => {
                if let Ok(v) = r.evaluate(&[]) {
                    r_sq += v.abs();
                }
            }
            _ => {}
        }
    }
    if r_disp > 0.0 {
        let need = ((r_disp * r_disp + 5.0 * r_disp + 8.0).ceil() as usize).clamp(12, 128);
        d = d.max(need);
    }
    if r_sq > 0.0 {
        let nbar = r_sq.min(3.0).sinh().powi(2);
        let need = ((6.0 * nbar + 12.0).ceil() as usize).clamp(12, 128);
        d = d.max(need);
    }
    d
}

/// Estimate a conservative default Fock cutoff `d` for a [`HybridCircuit`].
pub fn estimate_hybrid_cutoff(circuit: &HybridCircuit) -> usize {
    let mut d = estimate_input_cutoff(circuit.mode_inputs());
    let mut r_disp = 0.0f64;
    let mut r_sq = 0.0f64;
    for op in circuit.ops() {
        match op {
            HybridOp::Displacement { r, .. } | HybridOp::ConditionalDisplacement { r, .. } => {
                if let Ok(v) = r.evaluate(&[]) {
                    r_disp += v.abs();
                }
            }
            HybridOp::Squeezing { r, .. }
            | HybridOp::TwoModeSqueezing { r, .. }
            | HybridOp::ConditionalSqueezing { r, .. } => {
                if let Ok(v) = r.evaluate(&[]) {
                    r_sq += v.abs();
                }
            }
            HybridOp::Snap { phases, .. } | HybridOp::ConditionalSnap { phases, .. } => {
                d = d.max(phases.len() + 4);
            }
            _ => {}
        }
    }
    if r_disp > 0.0 {
        let need = ((r_disp * r_disp + 5.0 * r_disp + 8.0).ceil() as usize).clamp(12, 128);
        d = d.max(need);
    }
    if r_sq > 0.0 {
        let nbar = r_sq.min(3.0).sinh().powi(2);
        let need = ((6.0 * nbar + 12.0).ceil() as usize).clamp(12, 128);
        d = d.max(need);
    }
    d
}

fn estimate_input_cutoff(inputs: &[ModeState]) -> usize {
    let mut d = 12usize;
    for st in inputs {
        let need = match st {
            ModeState::Vacuum => 8,
            ModeState::Fock(n) => (*n + 6).max(8),
            ModeState::Coherent { r, .. } | ModeState::Cat { r, .. } => {
                ((r * r + 5.0 * r.abs() + 8.0).ceil() as usize).max(12)
            }
            ModeState::Squeezed { r, .. } => {
                let nbar = r.sinh().powi(2);
                ((6.0 * nbar + 12.0).ceil() as usize).max(12)
            }
            ModeState::Thermal { mean_photons } => {
                ((6.0 * mean_photons + 12.0).ceil() as usize).max(12)
            }
            ModeState::Gkp { epsilon, .. } => {
                ((5.0 / epsilon.max(0.05)).ceil() as usize).clamp(24, 128)
            }
            ModeState::FockVector(v) => v.len().max(8),
        };
        d = d.max(need);
    }
    d
}

fn estimate_lcg_terms(inputs: &[ModeState], tol: f64) -> usize {
    let mut prod = 1usize;
    for st in inputs {
        let k = match *st {
            ModeState::Vacuum
            | ModeState::Coherent { .. }
            | ModeState::Squeezed { .. }
            | ModeState::Thermal { .. }
            | ModeState::Fock(0) => 1,
            ModeState::Cat { .. } => 4,
            ModeState::Fock(n) => match super::mixture::fock_lcg_term_count(n, tol) {
                Some(t) => t,
                None => return usize::MAX,
            },
            ModeState::Gkp { epsilon, .. } => {
                let peaks = (((14.0 / (0.5 * std::f64::consts::PI * epsilon.tanh()))
                    .sqrt()
                    .ceil()) as usize)
                    .max(3);
                // Conservative upper bound on pruned pairwise terms per mode.
                (peaks * peaks).max(9)
            }
            ModeState::FockVector(_) => return usize::MAX,
        };
        prod = prod.saturating_mul(k);
    }
    prod
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn planner_routes_each_circuit_class() {
        // 1. Gaussian circuit -> Gaussian
        let mut g = ModeCircuit::new(6);
        g.squeeze(0.5, 0.0, 0).beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        assert_eq!(
            plan_circuit(&g, &PlanOptions::default()).backend,
            CvBackend::Gaussian
        );

        // 2. Gaussian + terminal PNR sampling -> GbsSampler
        let mut gbs = g.clone();
        for m in 0..6 {
            gbs.measure_photons(m);
        }
        assert_eq!(
            plan_circuit(
                &gbs,
                &PlanOptions {
                    sampling: true,
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::GbsSampler
        );

        // 3. Gaussian gates + cat/GKP inputs -> GaussianMixture
        let mut cat_c = ModeCircuit::new(2);
        cat_c
            .set_input(
                0,
                ModeState::Cat {
                    r: 2.0,
                    phi: 0.0,
                    parity: 0.0,
                },
            )
            .unwrap()
            .beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        assert_eq!(
            plan_circuit(&cat_c, &PlanOptions::default()).backend,
            CvBackend::GaussianMixture
        );

        // 4. Passive Fock -> FixedN (small) and BosonSampler (large sampling)
        let mut hom = ModeCircuit::new(4);
        hom.set_input(0, ModeState::Fock(1)).unwrap();
        hom.set_input(1, ModeState::Fock(1)).unwrap();
        hom.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        assert_eq!(
            plan_circuit(&hom, &PlanOptions::default()).backend,
            CvBackend::FixedN
        );

        // Dense multi-layer 20-mode passive interferometer (irreducible W = 20) -> BosonSampler
        let mut big_bs = ModeCircuit::new(20);
        for i in 0..8 {
            big_bs.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..19 {
            big_bs.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
        }
        for i in (0..19).rev() {
            big_bs.beam_splitter(0.6, 0.2, i, i + 1);
        }
        for i in 0..20 {
            big_bs.measure_photons(i);
        }
        assert_eq!(
            plan_circuit(
                &big_bs,
                &PlanOptions {
                    sampling: true,
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::BosonSampler
        );

        // Loop-by-loop single-loop and 2-loop Fock TBIs with terminal measurements
        // automatically collapse via causal liveness scheduling to WindowSampler!
        let mut tbi_1 = ModeCircuit::new(32);
        for i in 0..16 {
            tbi_1.set_input(2 * i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..31 {
            tbi_1.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
        }
        for i in 0..32 {
            tbi_1.measure_photons(i);
        }
        let plan_tbi1 = plan_circuit(
            &tbi_1,
            &PlanOptions {
                sampling: true,
                ..Default::default()
            },
        );
        assert_eq!(plan_tbi1.backend, CvBackend::WindowSampler);
        assert_eq!(plan_tbi1.window_width, Some(2));

        let mut tbi_12 = ModeCircuit::new(32);
        for i in 0..16 {
            tbi_12.set_input(2 * i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..31 {
            tbi_12.beam_splitter(0.6, 0.1, i, i + 1);
        }
        for i in 0..30 {
            tbi_12.beam_splitter(0.7, -0.2, i, i + 2);
        }
        for i in 0..32 {
            tbi_12.measure_photons(i);
        }
        let plan_tbi12 = plan_circuit(
            &tbi_12,
            &PlanOptions {
                sampling: true,
                ..Default::default()
            },
        );
        assert_eq!(plan_tbi12.backend, CvBackend::WindowSampler);
        assert_eq!(plan_tbi12.window_width, Some(4));

        // Lossy loop-by-loop Fock TBI also discovers W = 2 -> WindowSampler.
        let mut tbi_lossy = ModeCircuit::new(24);
        for i in 0..24 {
            tbi_lossy.set_input(i, ModeState::Fock(1)).unwrap();
            tbi_lossy
                .apply_channel(crate::cv::CvChannel::Loss { eta: 0.85 }, i)
                .unwrap();
        }
        for i in 0..23 {
            tbi_lossy.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
        }
        for i in 0..24 {
            tbi_lossy.measure_photons(i);
        }
        let plan_lossy = plan_circuit(
            &tbi_lossy,
            &PlanOptions {
                sampling: true,
                ..Default::default()
            },
        );
        assert_eq!(plan_lossy.backend, CvBackend::WindowSampler);
        assert_eq!(plan_lossy.window_width, Some(2));

        // 5. Streaming time-bin loop with non-Gaussian Kerr -> WindowSampler
        let mut loop_c = ModeCircuit::new(20);
        for i in 0..20 {
            loop_c
                .set_input(i, ModeState::Coherent { r: 0.5, phi: 0.0 })
                .unwrap();
        }
        for i in 0..19 {
            loop_c.kerr(0.2, i).beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
            loop_c.measure_photons(i);
        }
        loop_c.measure_photons(19);
        assert_eq!(
            plan_circuit(
                &loop_c,
                &PlanOptions {
                    sampling: true,
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::WindowSampler
        );

        // 6. Universal non-Gaussian: small -> Fock, large -> BosonicMps
        let mut small_ng = ModeCircuit::new(3);
        small_ng
            .squeeze(0.3, 0.0, 0)
            .kerr(0.4, 0)
            .beam_splitter(0.5, 0.0, 0, 1);
        assert_eq!(
            plan_circuit(
                &small_ng,
                &PlanOptions {
                    cutoff: Some(12),
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::Fock
        );

        let mut large_ng = ModeCircuit::new(12);
        for i in 0..12 {
            large_ng.squeeze(0.3, 0.0, i).kerr(0.4, i);
        }
        for i in 0..11 {
            large_ng.beam_splitter(0.5, 0.0, i, i + 1);
        }
        assert_eq!(
            plan_circuit(
                &large_ng,
                &PlanOptions {
                    cutoff: Some(10),
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::BosonicMps
        );

        // 7. Explicit override always wins
        assert_eq!(
            plan_circuit(
                &g,
                &PlanOptions {
                    prefer_backend: Some(CvBackend::BosonicMps),
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::BosonicMps
        );

        // 8. Mixed inputs + non-Gaussian gate -> FockDensityMatrix (not FockState)
        let mut th_kerr = ModeCircuit::new(1);
        th_kerr
            .set_input(0, ModeState::Thermal { mean_photons: 0.5 })
            .unwrap()
            .kerr(0.3, 0);
        assert_eq!(
            plan_circuit(&th_kerr, &PlanOptions::default()).backend,
            CvBackend::FockDensityMatrix
        );

        // 9. Large circuit with inline non-Gaussian channel never routes to BosonicMps
        let mut big_noisy = ModeCircuit::new(12);
        for i in 0..12 {
            big_noisy
                .apply_channel(crate::cv::CvChannel::Dephasing { sigma: 0.1 }, i)
                .unwrap();
        }
        assert_eq!(
            plan_circuit(&big_noisy, &PlanOptions::default()).backend,
            CvBackend::FockDensityMatrix
        );
        assert_eq!(
            plan_circuit(
                &big_noisy,
                &PlanOptions {
                    sampling: true,
                    ..Default::default()
                }
            )
            .backend,
            CvBackend::Fock
        );

        // 10. Huge Fock circuit does not wrap basis_dim into FixedN
        let mut huge_fock = ModeCircuit::new(200);
        for i in 0..200 {
            huge_fock.set_input(i, ModeState::Fock(1)).unwrap();
        }
        huge_fock.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        assert_ne!(
            plan_circuit(&huge_fock, &PlanOptions::default()).backend,
            CvBackend::FixedN
        );

        // 11. Local Gaussian TBI with non-uniform squeezing routes to GbsSampler and reports window_width=2
        let sq_inputs: Vec<ModeState> = (0..16)
            .map(|i| ModeState::Squeezed {
                r: 0.25 + 0.05 * ((i % 4) as f64),
                phi: if i % 2 == 0 { 0.0 } else { 0.4 },
            })
            .collect();
        let gbs_tbi = crate::cv::time_bin_interferometer(
            16,
            &[1],
            &[0.6; 15],
            &crate::cv::TbiOptions {
                input_state: Some(&sq_inputs),
                measure: crate::cv::TbiMeasure::Photons,
                ..Default::default()
            },
        )
        .unwrap();
        let plan_gbs_tbi = plan_circuit(
            &gbs_tbi,
            &PlanOptions {
                sampling: true,
                ..Default::default()
            },
        );
        assert_eq!(plan_gbs_tbi.backend, CvBackend::GbsSampler);
        assert_eq!(plan_gbs_tbi.window_width, Some(2));
    }
}
