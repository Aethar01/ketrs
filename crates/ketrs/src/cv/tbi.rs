//! Multi-loop time-bin interferometer (TBI) circuit and transfer-matrix builders.
//!
//! A multi-loop TBI on `n_modes` time bins with delay loop lengths
//! `loop_lengths = [L_0, L_1, …]` applies, for each loop `L` in order, a
//! cascade of variable beam splitters `BS(θ, φ)` on mode pairs `(i, i + L)`
//! for `i = 0 .. (n_modes - L)`.
//!
//! Both [`time_bin_interferometer`] (producing a [`ModeCircuit`] that
//! [`super::WindowSampler`] automatically schedules to minimal causal width)
//! and [`time_bin_unitary`] (producing the exact `n_modes × n_modes` unitary or
//! lossy contraction matrix for [`super::BosonSampler`]) share identical gate,
//! phase, and loss conventions.

use super::circuit::ModeCircuit;
use super::noise::CvChannel;
use super::state::ModeState;
use crate::error::Error;
use num_complex::Complex64 as C64;

/// Terminal measurement appended to every mode by [`time_bin_interferometer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TbiMeasure {
    /// No terminal measurements (useful for state inspection or further gates).
    None,
    /// Photon-number-resolving measurement (`measure_photons`) on every mode.
    #[default]
    Photons,
    /// Threshold (click / no-click) measurement (`measure_threshold`) on every mode.
    Threshold,
}

impl TbiMeasure {
    /// Parse a measurement mode name (`"photons"`, `"pnr"`, `"threshold"`, `"none"`).
    pub fn parse(name: &str) -> Result<Self, Error> {
        name.parse()
    }
}

impl std::fmt::Display for TbiMeasure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            TbiMeasure::None => "none",
            TbiMeasure::Photons => "photons",
            TbiMeasure::Threshold => "threshold",
        };
        f.write_str(s)
    }
}

impl std::str::FromStr for TbiMeasure {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name.to_ascii_lowercase().as_str() {
            "none" => Ok(TbiMeasure::None),
            "photons" | "pnr" => Ok(TbiMeasure::Photons),
            "threshold" => Ok(TbiMeasure::Threshold),
            _ => Err(Error::InvalidArgument(format!(
                "unknown TBI measurement {name:?}; expected \"photons\", \"threshold\", or \"none\""
            ))),
        }
    }
}

/// Optional phases, optical losses, input states, and terminal measurements for
/// [`time_bin_interferometer`] and [`time_bin_unitary`].
#[derive(Clone, Debug)]
pub struct TbiOptions<'a> {
    /// Beam-splitter phases `φ`: `None` (all zero), one phase per loop
    /// (`len == loop_lengths.len()`), or one phase per beam splitter
    /// (`len == total_bs`).
    pub loop_phases: Option<&'a [f64]>,
    /// Per-beam-splitter insertion loss probability in `[0, 1]` applied equally
    /// to both output ports of each beam splitter (transmission `1 - bs_loss`).
    pub bs_loss: f64,
    /// Uniform per-mode input loss probability in `[0, 1]` applied before the
    /// first loop (transmission `1 - input_loss`).
    pub input_loss: f64,
    /// Uniform per-mode detector efficiency in `[0, 1]` applied after the last
    /// loop (default `1.0`).
    pub detector_efficiency: f64,
    /// Optional per-mode input states (`len == n_modes`, defaults to vacuum).
    /// Ignored by [`time_bin_unitary`].
    pub input_state: Option<&'a [ModeState]>,
    /// Terminal measurement appended to modes `0..n_modes` (default
    /// [`TbiMeasure::Photons`]). Ignored by [`time_bin_unitary`].
    pub measure: TbiMeasure,
}

impl Default for TbiOptions<'_> {
    fn default() -> Self {
        TbiOptions {
            loop_phases: None,
            bs_loss: 0.0,
            input_loss: 0.0,
            detector_efficiency: 1.0,
            input_state: None,
            measure: TbiMeasure::Photons,
        }
    }
}

fn validate_tbi_args(
    n_modes: usize,
    loop_lengths: &[usize],
    thetas: &[f64],
    opts: &TbiOptions<'_>,
) -> Result<Vec<f64>, Error> {
    if n_modes == 0 {
        return Err(Error::InvalidArgument(
            "time_bin_interferometer requires n_modes >= 1".into(),
        ));
    }
    let mut total_bs = 0usize;
    for (idx, &l) in loop_lengths.iter().enumerate() {
        if l == 0 || l >= n_modes {
            return Err(Error::InvalidArgument(format!(
                "loop_lengths[{idx}] = {l} must satisfy 1 <= L < n_modes ({n_modes})"
            )));
        }
        total_bs += n_modes - l;
    }
    if thetas.len() != total_bs {
        return Err(Error::InvalidArgument(format!(
            "expected {total_bs} beam-splitter angles for n_modes={n_modes} and \
             loop_lengths={loop_lengths:?}, got {}",
            thetas.len()
        )));
    }
    for (i, &t) in thetas.iter().enumerate() {
        if !t.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "thetas[{i}] = {t} must be finite"
            )));
        }
    }

    let phis = match opts.loop_phases {
        None => vec![0.0; total_bs],
        Some(phases) => {
            for (i, &p) in phases.iter().enumerate() {
                if !p.is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "loop_phases[{i}] = {p} must be finite"
                    )));
                }
            }
            if phases.len() == total_bs {
                phases.to_vec()
            } else if phases.len() == loop_lengths.len() {
                let mut expanded = Vec::with_capacity(total_bs);
                for (&l, &phi) in loop_lengths.iter().zip(phases.iter()) {
                    expanded.extend(std::iter::repeat_n(phi, n_modes - l));
                }
                expanded
            } else {
                return Err(Error::InvalidArgument(format!(
                    "loop_phases length {} must equal loop_lengths.len() ({}) or total beam splitters ({total_bs})",
                    phases.len(),
                    loop_lengths.len()
                )));
            }
        }
    };

    for (name, val) in [
        ("bs_loss", opts.bs_loss),
        ("input_loss", opts.input_loss),
        ("detector_efficiency", opts.detector_efficiency),
    ] {
        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
            return Err(Error::InvalidArgument(format!(
                "{name} must be finite and in [0, 1], got {val}"
            )));
        }
    }

    Ok(phis)
}

/// Build a multi-loop time-bin interferometer [`ModeCircuit`].
///
/// Operations are emitted loop-by-loop (`(0, L), (1, L+1), …`). When sampled
/// with [`super::WindowSampler`], the causal liveness scheduler automatically
/// intersperses loops and pulls measurements forward to the minimal active
/// window width (e.g. `W = 2` for `loop_lengths = [1]`, `W = 4` for `[1, 2]`).
pub fn time_bin_interferometer(
    n_modes: usize,
    loop_lengths: &[usize],
    thetas: &[f64],
    opts: &TbiOptions<'_>,
) -> Result<ModeCircuit, Error> {
    let phis = validate_tbi_args(n_modes, loop_lengths, thetas, opts)?;

    let mut circuit = ModeCircuit::new(n_modes);
    if let Some(inputs) = opts.input_state {
        if inputs.len() != n_modes {
            return Err(Error::InvalidArgument(format!(
                "input_state length {} does not match n_modes {n_modes}",
                inputs.len()
            )));
        }
        for (mode, st) in inputs.iter().enumerate() {
            circuit.set_input(mode, st.clone())?;
        }
    }

    if opts.input_loss > 0.0 {
        let eta = 1.0 - opts.input_loss;
        for mode in 0..n_modes {
            circuit.apply_channel(CvChannel::Loss { eta }, mode)?;
        }
    }

    let mut bs_idx = 0usize;
    let bs_eta = 1.0 - opts.bs_loss;
    for &l in loop_lengths {
        for i in 0..(n_modes - l) {
            let a = i;
            let b = i + l;
            circuit.beam_splitter(thetas[bs_idx], phis[bs_idx], a, b);
            if opts.bs_loss > 0.0 {
                circuit.apply_channel(CvChannel::Loss { eta: bs_eta }, a)?;
                circuit.apply_channel(CvChannel::Loss { eta: bs_eta }, b)?;
            }
            bs_idx += 1;
        }
    }

    if opts.detector_efficiency < 1.0 {
        let eta = opts.detector_efficiency;
        for mode in 0..n_modes {
            circuit.apply_channel(CvChannel::Loss { eta }, mode)?;
        }
    }

    match opts.measure {
        TbiMeasure::None => {}
        TbiMeasure::Photons => {
            for mode in 0..n_modes {
                circuit.measure_photons(mode);
            }
        }
        TbiMeasure::Threshold => {
            for mode in 0..n_modes {
                circuit.measure_threshold(mode);
            }
        }
    }

    Ok(circuit)
}

/// Compute the row-major `n_modes × n_modes` transfer matrix `U` of a
/// multi-loop time-bin interferometer.
///
/// When `bs_loss == 0`, `input_loss == 0`, and `detector_efficiency == 1`, `U`
/// is unitary (`U†U = I`). With nonzero optical loss or imperfect detection,
/// `U` is the exact lossy sub-unitary contraction (`U†U ≼ I`) accepted directly
/// by [`super::BosonSampler`].
pub fn time_bin_unitary(
    n_modes: usize,
    loop_lengths: &[usize],
    thetas: &[f64],
    opts: &TbiOptions<'_>,
) -> Result<Vec<C64>, Error> {
    let phis = validate_tbi_args(n_modes, loop_lengths, thetas, opts)?;

    let mut u = vec![C64::new(0.0, 0.0); n_modes * n_modes];
    let in_amp = (1.0 - opts.input_loss).sqrt();
    for i in 0..n_modes {
        u[i * n_modes + i] = C64::new(in_amp, 0.0);
    }

    let bs_amp = (1.0 - opts.bs_loss).sqrt();
    let mut bs_idx = 0usize;
    for &l in loop_lengths {
        for i in 0..(n_modes - l) {
            let a = i;
            let b = i + l;
            let theta = thetas[bs_idx];
            let phi = phis[bs_idx];
            let t = theta.cos();
            let r = C64::from_polar(theta.sin(), phi);
            let r_conj = r.conj();
            let row_a = a * n_modes;
            let row_b = b * n_modes;
            for c in 0..n_modes {
                let ua = u[row_a + c];
                let ub = u[row_b + c];
                let mut na = ua * t - ub * r_conj;
                let mut nb = ua * r + ub * t;
                if opts.bs_loss > 0.0 {
                    na *= bs_amp;
                    nb *= bs_amp;
                }
                u[row_a + c] = na;
                u[row_b + c] = nb;
            }
            bs_idx += 1;
        }
    }

    if opts.detector_efficiency < 1.0 {
        let det_amp = opts.detector_efficiency.sqrt();
        for z in &mut u {
            *z *= det_amp;
        }
    }

    Ok(u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::{BosonSampler, FixedNFockState, GaussianState, WindowSampler, sample_gbs_pnr};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::collections::HashMap;

    #[test]
    fn tbi_lossless_circuit_matches_unitary_and_fixed_n() {
        let n_modes = 5;
        let loops = [1, 2];
        // total_bs = (5-1) + (5-2) = 7
        let thetas = [0.6, 0.9, 0.4, 1.1, 0.7, 0.5, 0.8];
        let loop_phases = [0.2, -0.35];
        let inputs = vec![
            ModeState::Fock(1),
            ModeState::Fock(1),
            ModeState::Vacuum,
            ModeState::Fock(1),
            ModeState::Vacuum,
        ];
        let opts = TbiOptions {
            loop_phases: Some(&loop_phases),
            input_state: Some(&inputs),
            measure: TbiMeasure::None,
            ..Default::default()
        };

        let circ = time_bin_interferometer(n_modes, &loops, &thetas, &opts).unwrap();
        let u = time_bin_unitary(n_modes, &loops, &thetas, &opts).unwrap();

        let st_circ = FixedNFockState::from_circuit(&circ).unwrap();
        let mut st_u = FixedNFockState::from_fock(&[1, 1, 0, 1, 0]).unwrap();
        let modes: Vec<usize> = (0..n_modes).collect();
        st_u.apply_passive(&modes, &u).unwrap();

        for (a, b) in st_circ.amplitudes().iter().zip(st_u.amplitudes().iter()) {
            assert!((a - b).norm() < 1e-12, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn tbi_lossy_window_sampler_matches_boson_sampler_distribution() {
        let n_modes = 4;
        let loops = [1, 2];
        // total_bs = 3 + 2 = 5
        let thetas = [0.7, 0.5, 0.9, 0.6, 0.8];
        let phases = [0.1, -0.2, 0.3, -0.4, 0.25];
        let inputs = vec![
            ModeState::Fock(1),
            ModeState::Fock(1),
            ModeState::Fock(1),
            ModeState::Vacuum,
        ];
        let opts = TbiOptions {
            loop_phases: Some(&phases),
            bs_loss: 0.12,
            input_loss: 0.08,
            detector_efficiency: 0.9,
            input_state: Some(&inputs),
            measure: TbiMeasure::Photons,
        };

        let circ = time_bin_interferometer(n_modes, &loops, &thetas, &opts).unwrap();
        let u = time_bin_unitary(n_modes, &loops, &thetas, &opts).unwrap();
        let bs = BosonSampler::new(&u, n_modes).unwrap();
        assert!(!bs.is_unitary());

        let mut rng_w = StdRng::seed_from_u64(11);
        let mut rng_b = StdRng::seed_from_u64(22);
        let shots = 20_000;

        let win_samples = WindowSampler::sample(&circ, 4, shots, &mut rng_w).unwrap();
        let bs_samples = bs.sample(&[1, 1, 1, 0], shots, &mut rng_b).unwrap();

        let mut cw: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in win_samples {
            let pat: Vec<usize> = row.into_iter().map(|v| v.round() as usize).collect();
            *cw.entry(pat).or_insert(0) += 1;
        }
        let mut cb: HashMap<Vec<usize>, usize> = HashMap::new();
        for pat in bs_samples {
            *cb.entry(pat).or_insert(0) += 1;
        }

        let mut keys: Vec<Vec<usize>> = cw.keys().cloned().collect();
        for k in cb.keys() {
            if !cw.contains_key(k) {
                keys.push(k.clone());
            }
        }
        let mut tvd = 0.0;
        for k in keys {
            let pw = (*cw.get(&k).unwrap_or(&0) as f64) / (shots as f64);
            let pb = (*cb.get(&k).unwrap_or(&0) as f64) / (shots as f64);
            tvd += (pw - pb).abs();
        }
        tvd *= 0.5;
        assert!(
            tvd < 0.025,
            "lossy TBI WindowSampler vs BosonSampler TVD={tvd}"
        );
    }

    #[test]
    fn tbi_squeezed_gbs_and_auto_window_width() {
        let n_modes = 12;
        let loops = [1];
        let thetas = vec![0.6; n_modes - 1];
        let inputs: Vec<ModeState> = (0..n_modes)
            .map(|i| ModeState::Squeezed {
                r: if i % 2 == 0 { 0.45 } else { 0.0 },
                phi: 0.0,
            })
            .collect();
        let circ_meas = time_bin_interferometer(
            n_modes,
            &loops,
            &thetas,
            &TbiOptions {
                input_state: Some(&inputs),
                measure: TbiMeasure::Photons,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(WindowSampler::max_window_width(&circ_meas), 2);

        let circ_gbs = time_bin_interferometer(
            n_modes,
            &loops,
            &thetas,
            &TbiOptions {
                input_state: Some(&inputs),
                measure: TbiMeasure::None,
                ..Default::default()
            },
        )
        .unwrap();
        let st = GaussianState::from_circuit(&circ_gbs).unwrap();
        let mut rng = StdRng::seed_from_u64(5);
        let shots = sample_gbs_pnr(&st, Some(10), 200, &mut rng).unwrap();
        assert_eq!(shots.len(), 200);
        assert_eq!(shots[0].len(), n_modes);
    }

    #[test]
    fn tbi_validates_inputs() {
        assert!(time_bin_interferometer(0, &[], &[], &TbiOptions::default()).is_err());
        assert!(time_bin_interferometer(4, &[0], &[0.5; 4], &TbiOptions::default()).is_err());
        assert!(time_bin_interferometer(4, &[4], &[], &TbiOptions::default()).is_err());
        assert!(time_bin_interferometer(4, &[1], &[0.5, 0.5], &TbiOptions::default()).is_err());
        assert!(
            time_bin_interferometer(
                4,
                &[1],
                &[0.5; 3],
                &TbiOptions {
                    loop_phases: Some(&[0.1, 0.2]),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            time_bin_unitary(
                4,
                &[1],
                &[0.5; 3],
                &TbiOptions {
                    bs_loss: 1.5,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
