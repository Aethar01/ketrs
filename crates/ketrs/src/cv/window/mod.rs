//! Sliding-window (active-mode) exact trajectory sampler for local and
//! streaming CV circuits (e.g. time-bin loops, delay-line interferometers, and
//! 1D photonic chains).
//!
//! Performs static liveness analysis over [`ModeCircuit`] so each mode is
//! allocated into the active register only when first touched and freed
//! immediately upon destructive measurement (which resets it to vacuum) or
//! after its last operation. Memory and per-shot cost scale with `cutoff^W`
//! where `W` is the peak simultaneous active window width, rather than
//! `cutoff^n_modes`.

mod fixed_n;
mod general;
mod markov;
mod schedule;

use super::circuit::ModeCircuit;
use crate::error::Error;
use fixed_n::CompiledFixedNWindowPlan;
use general::{CompiledWindowPlan, WindowWorkspace};
use markov::CompiledMarkovPlan;
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use schedule::{schedule_for_liveness, window_width_for_order};

/// Minimum shot count for parallelising independent window trajectories.
pub(super) const WINDOW_PAR_MIN_SHOTS: usize = 32;

#[inline]
pub(super) fn norm_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Sliding-window sampler for local / streaming CV circuits.
pub struct WindowSampler;

impl WindowSampler {
    /// Peak number of simultaneously active modes `W` needed to simulate
    /// `circuit` with the causal sliding-window schedule.
    ///
    /// Automatically reorders commuting operations and pulls measurements as
    /// early as mode and classical feed-forward dependencies allow, minimizing
    /// peak simultaneous live modes while preserving exact circuit semantics.
    pub fn max_window_width(circuit: &ModeCircuit) -> usize {
        let order = schedule_for_liveness(circuit);
        window_width_for_order(circuit.n_modes(), circuit.ops(), &order)
    }

    /// Sample `shots` independent measurement trajectories from a bound
    /// `ModeCircuit` using the sliding-window engine.
    ///
    /// Automatically applies causal liveness scheduling to minimize the active
    /// window width while preserving original measurement result column order.
    /// Dispatches passive product-Fock circuits to an exact cutoff-free Markov
    /// kernel, multi-loop number-conserving Fock circuits to an exact dynamic
    /// fixed-`N` active-sector kernel (both of which ignore `cutoff` and return
    /// untruncated photon numbers), and general CV circuits to the precompiled
    /// cutoff Fock engine.
    pub fn sample<R: Rng + ?Sized>(
        circuit: &ModeCircuit,
        cutoff: usize,
        shots: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if cutoff == 0 {
            return Err(Error::InvalidArgument(
                "Fock cutoff must be at least 1".into(),
            ));
        }
        // Validate all inputs are pure.
        for (m, s) in circuit.inputs().iter().enumerate() {
            if !s.is_pure() {
                return Err(Error::InvalidArgument(format!(
                    "WindowSampler requires pure inputs, mode {m} is {s:?}"
                )));
            }
        }

        if shots == 0 {
            return Ok(Vec::new());
        }

        let order = schedule_for_liveness(circuit);

        // Fast path 1: exact scalar product-Fock / classical-Markov execution
        // (zero Fock-cutoff truncation, O(S) per beam splitter).
        if let Some(markov_plan) = CompiledMarkovPlan::try_compile(circuit, &order)? {
            return markov_plan.sample(shots, rng);
        }

        // Fast path 2: exact fixed-N active sector for multi-loop number-conserving
        // Fock circuits (including pure photon loss & dephasing, zero cutoff error).
        if let Some(fixed_n_plan) = CompiledFixedNWindowPlan::try_compile(circuit, &order)? {
            return fixed_n_plan.sample(shots, rng);
        }

        let input_amps: Vec<Vec<C64>> = circuit
            .inputs()
            .iter()
            .enumerate()
            .map(|(m, s)| {
                s.fock_amplitudes(cutoff).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "WindowSampler requires pure inputs, mode {m} is {s:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let plan = CompiledWindowPlan::compile(circuit, &order, cutoff, input_amps)?;

        if shots >= WINDOW_PAR_MIN_SHOTS {
            let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
            let min_len = (shots / (4 * rayon::current_num_threads())).max(1);
            seeds
                .into_par_iter()
                .with_min_len(min_len)
                .map_init(
                    || WindowWorkspace::new(&plan),
                    |ws, seed| {
                        let mut local_rng = StdRng::seed_from_u64(seed);
                        plan.run_shot(ws, &mut local_rng)
                    },
                )
                .collect()
        } else {
            let mut ws = WindowWorkspace::new(&plan);
            let mut out = Vec::with_capacity(shots);
            for _ in 0..shots {
                let mut local_rng = StdRng::seed_from_u64(rng.random());
                out.push(plan.run_shot(&mut ws, &mut local_rng)?);
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::arg::Arg;
    use super::super::circuit::ModeOp;
    use super::super::gate::TwoModeGate;
    use super::super::noise::CvChannel;
    use super::general::CompiledOp;
    use super::markov::{BsPmfScratch, bs_fock_pmf};
    use super::*;
    use crate::cv::{FixedNFockState, ModeState};
    use std::collections::HashMap;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn time_bin_loop_window_width_is_two() {
        // 100-mode time-bin loop (single delay line): only 2 modes ever live at once!
        let m = 100;
        let mut c = ModeCircuit::new(m);
        for i in 0..m {
            c.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..(m - 1) {
            c.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
            c.measure_photons(i);
        }
        c.measure_photons(m - 1);

        assert_eq!(WindowSampler::max_window_width(&c), 2);

        let mut rng = StdRng::seed_from_u64(42);
        let samples = WindowSampler::sample(&c, 8, 50, &mut rng).unwrap();
        assert_eq!(samples.len(), 50);

        // Inline loss channels inside ModeCircuit keep window width == 2 and
        // match exact expected photon survival η = 0.7!
        let mut noisy = ModeCircuit::new(10);
        for i in 0..10 {
            noisy.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..9 {
            noisy
                .apply_channel(crate::cv::CvChannel::Loss { eta: 0.7 }, i)
                .unwrap();
            noisy.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
            noisy.measure_photons(i);
        }
        noisy
            .apply_channel(crate::cv::CvChannel::Loss { eta: 0.7 }, 9)
            .unwrap();
        noisy.measure_photons(9);
        assert_eq!(WindowSampler::max_window_width(&noisy), 2);
        let n_samples = WindowSampler::sample(&noisy, 8, 400, &mut rng).unwrap();
        let mean_total: f64 = n_samples.iter().map(|r| r.iter().sum::<f64>()).sum::<f64>() / 400.0;
        // Analytic recurrence for loss η = 0.7 before each 50:50 BS:
        // m_0 = 1, d_i = m_{i+1} = 0.5 * (η * m_i + 1) for i < 9, d_9 = η * m_9.
        let mut m_cur = 1.0f64;
        let mut exact_total = 0.0f64;
        for _ in 0..9 {
            let next = 0.5 * (0.7 * m_cur + 1.0);
            exact_total += next;
            m_cur = next;
        }
        exact_total += 0.7 * m_cur;
        assert!(
            (mean_total - exact_total).abs() < 0.25,
            "expected ~{exact_total:.4} surviving photons, got {mean_total:.4}"
        );
        for row in &samples {
            assert_eq!(row.len(), m);
            // Total photons conserved across all 100 time bins (small cutoff leakage possible
            // only if >= 8 photons bunch into one bin, astronomically rare for 50:50 chain).
            let sum: f64 = row.iter().sum();
            assert!((sum - m as f64).abs() < 1e-9, "sum={sum}");
        }
    }

    #[test]
    fn window_sampler_matches_exact_fixed_n_tvd() {
        // 4-mode nearest-neighbour chain with 4 photons -> window width 2!
        let mut c = ModeCircuit::new(4);
        for i in 0..4 {
            c.set_input(i, ModeState::Fock(1)).unwrap();
        }
        c.beam_splitter(0.6, 0.2, 0, 1);
        c.measure_photons(0);
        c.beam_splitter(0.8, -0.4, 1, 2);
        c.measure_photons(1);
        c.beam_splitter(0.5, 0.7, 2, 3);
        c.measure_photons(2);
        c.measure_photons(3);

        assert_eq!(WindowSampler::max_window_width(&c), 2);

        // Build exact unitary version (measurements at the end commute since
        // no later gate touches a measured mode!).
        let mut c_unitary = ModeCircuit::new(4);
        for i in 0..4 {
            c_unitary.set_input(i, ModeState::Fock(1)).unwrap();
        }
        c_unitary
            .beam_splitter(0.6, 0.2, 0, 1)
            .beam_splitter(0.8, -0.4, 1, 2)
            .beam_splitter(0.5, 0.7, 2, 3);
        let exact = FixedNFockState::from_circuit(&c_unitary).unwrap();

        let mut rng = StdRng::seed_from_u64(7);
        let shots = 30_000;
        let samples = WindowSampler::sample(&c, 6, shots, &mut rng).unwrap();
        let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples {
            let pat: Vec<usize> = row.into_iter().map(|x| x as usize).collect();
            *counts.entry(pat).or_insert(0) += 1;
        }

        let mut tvd = 0.0;
        for pat in exact.basis() {
            let p_exact = exact.probability(&pat).unwrap();
            let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
            tvd += (p_emp - p_exact).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "WindowSampler TVD={tvd}");
    }

    #[test]
    fn precompiled_all_static_gates_and_passive_match_fock_state() {
        use crate::cv::FockState;

        // 3-mode circuit (W = 3) exercising EVERY static gate family, real &
        // complex 2-mode blocks on both (0,1) [s_lo=1] and (1,2) [s_lo=d],
        // and a 3-mode Passive unitary block.
        let mut c_unitary = ModeCircuit::new(3);
        c_unitary
            .set_input(0, ModeState::Fock(1))
            .unwrap()
            .set_input(1, ModeState::Coherent { r: 0.35, phi: -0.4 })
            .unwrap()
            .set_input(2, ModeState::Squeezed { r: 0.25, phi: 0.3 })
            .unwrap()
            // Identity-parameter gates (must preserve liveness & no-op cleanly)
            .rotation(0.0, 0)
            .displace(0.0, 0.5, 1)
            .beam_splitter(0.0, 0.0, 0, 1)
            // Real BS on (0,1) [s_lo=1] and (1,2) [s_lo=d]
            .beam_splitter(0.45, 0.0, 0, 1)
            .beam_splitter(0.35, 0.0, 1, 2)
            // Complex BS on (0,1) and (1,2)
            .beam_splitter(0.3, 0.6, 0, 1)
            .beam_splitter(0.25, -0.5, 1, 2)
            // Real and complex TMS on (0,1) and (1,2)
            .two_mode_squeeze(0.15, 0.0, 0, 1)
            .two_mode_squeeze(0.12, 0.7, 1, 2)
            // Single-mode static gates (diagonal + dense)
            .rotation(0.4, 0)
            .kerr(0.25, 1)
            .displace(0.2, 0.3, 2)
            .squeeze(0.15, -0.4, 0)
            .quadratic_phase(0.18, 1)
            .cubic_phase(0.04, 2)
            // Remaining two-mode static gates: CrossKerr, CX, CZ
            .cross_kerr(-0.3, 0, 2)
            .cx(0.12, 0, 1)
            .cz(-0.1, 1, 2);

        // 3x3 DFT unitary as a ModeOp::Passive block
        let s3 = 1.0 / 3.0f64.sqrt();
        let w = C64::from_polar(1.0, std::f64::consts::TAU / 3.0);
        let dft3 = vec![
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            w * s3,
            w * w * s3,
            C64::new(s3, 0.0),
            w * w * s3,
            w * s3,
        ];
        c_unitary.passive(&[0, 1, 2], dft3).unwrap();
        // Also 1-mode passive block
        c_unitary
            .passive(&[1], vec![C64::from_polar(1.0, 0.37)])
            .unwrap();

        let d = 10;
        let exact = FockState::from_circuit(&c_unitary, d).unwrap();
        assert!(exact.truncation_error() < 1e-2);

        let mut c_meas = c_unitary.clone();
        c_meas.measure_photons(0);
        c_meas.measure_photons(1);
        c_meas.measure_photons(2);

        assert_eq!(WindowSampler::max_window_width(&c_meas), 3);

        let mut rng = StdRng::seed_from_u64(1234);
        let shots = 8_000;
        let samples = WindowSampler::sample(&c_meas, d, shots, &mut rng).unwrap();
        assert_eq!(samples.len(), shots);

        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for row in samples {
            let pat = [row[0] as usize, row[1] as usize, row[2] as usize];
            *counts.entry(pat).or_insert(0) += 1;
        }

        let norm = exact.norm_sqr();
        let mut tvd = 0.0;
        for n0 in 0..d {
            for n1 in 0..d {
                for n2 in 0..d {
                    let p_exact = exact.probability(&[n0, n1, n2]).unwrap() / norm;
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / (shots as f64);
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.03, "all-static-gates TVD={tvd}");
    }

    #[test]
    fn dynamic_feedforward_gates_and_homodyne_match_fock_state() {
        use crate::cv::FockState;

        // Measure mode 0 (HOM bunched 0 or 2 photons), feed forward into
        // dynamic displacement, rotation, Kerr, squeezing, BS, TMS, CrossKerr,
        // CX, CZ, and dynamic homodyne angle!
        let mut c = ModeCircuit::new(3);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        let m0 = c.measure_photons(0);
        // Feed-forward on remaining modes (1, 2):
        c.displace(0.25 * m0, 0.1 * m0, 1);
        c.rotation(0.15 * m0, 1);
        c.kerr(0.05 * m0, 1);
        c.squeeze(0.1 * m0, 0.0, 2);
        c.quadratic_phase(0.05 * m0, 2);
        c.cubic_phase(0.01 * m0, 2);
        c.beam_splitter(0.2 * m0, 0.1, 1, 2);
        c.two_mode_squeeze(0.08 * m0, 0.0, 1, 2);
        c.cross_kerr(0.05 * m0, 1, 2);
        c.cx(0.05 * m0, 1, 2);
        c.cz(0.05 * m0, 1, 2);
        c.measure_photons(1);
        c.measure_homodyne(0.25 * m0 + 0.1, 2);

        let d = 8;
        let shots = 400;
        let mut rng_w = StdRng::seed_from_u64(55);
        let mut rng_f = StdRng::seed_from_u64(99);
        let w_samples = WindowSampler::sample(&c, d, shots, &mut rng_w).unwrap();
        let f_samples = FockState::sample(&c, d, shots, &mut rng_f).unwrap();

        assert_eq!(w_samples.len(), shots);
        for col in 0..3 {
            let mw: f64 = w_samples.iter().map(|r| r[col]).sum::<f64>() / shots as f64;
            let mf: f64 = f_samples.iter().map(|r| r[col]).sum::<f64>() / shots as f64;
            assert!(
                (mw - mf).abs() < 0.18,
                "feedforward col {col}: window={mw:.4} vs fock={mf:.4}"
            );
        }
    }

    #[test]
    fn inline_all_cv_channels_match_density_matrix() {
        use crate::cv::{CvChannel, FockDensityMatrix};

        let mut c_dm = ModeCircuit::new(2);
        c_dm.set_input(0, ModeState::Fock(2)).unwrap();
        c_dm.set_input(1, ModeState::Coherent { r: 0.6, phi: 0.2 })
            .unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.75 }, 0)
            .unwrap();
        c_dm.apply_channel(
            CvChannel::ThermalLoss {
                eta: 0.8,
                mean_photons: 0.3,
            },
            1,
        )
        .unwrap();
        c_dm.apply_channel(CvChannel::Dephasing { sigma: 0.5 }, 1)
            .unwrap();
        c_dm.apply_channel(CvChannel::AdditiveNoise { variance: 0.25 }, 0)
            .unwrap();
        c_dm.beam_splitter(0.5, 0.2, 0, 1);

        let d = 14;
        let dm = FockDensityMatrix::from_circuit(&c_dm, d).unwrap();
        let want_n0 = dm.mean_photons(0).unwrap();
        let want_n1 = dm.mean_photons(1).unwrap();
        let want_x0 = dm.mean_x(0).unwrap();

        let mut c_pnr = c_dm.clone();
        c_pnr.measure_photons(0);
        c_pnr.measure_photons(1);

        let mut rng = StdRng::seed_from_u64(314);
        let shots = 4_000;
        let samples = WindowSampler::sample(&c_pnr, d, shots, &mut rng).unwrap();
        let got_n0: f64 = samples.iter().map(|r| r[0]).sum::<f64>() / shots as f64;
        let got_n1: f64 = samples.iter().map(|r| r[1]).sum::<f64>() / shots as f64;
        assert!(
            (got_n0 - want_n0).abs() < 0.08,
            "mode 0 mean_n: got {got_n0:.4}, want {want_n0:.4}"
        );
        assert!(
            (got_n1 - want_n1).abs() < 0.08,
            "mode 1 mean_n: got {got_n1:.4}, want {want_n1:.4}"
        );

        let mut c_hom = c_dm.clone();
        c_hom.measure_homodyne(0.0, 0);
        c_hom.measure_photons(1);
        let hom_samples = WindowSampler::sample(&c_hom, d, 3_000, &mut rng).unwrap();
        let got_x0: f64 = hom_samples.iter().map(|r| r[0]).sum::<f64>() / 3_000.0;
        assert!(
            (got_x0 - want_x0).abs() < 0.12,
            "mode 0 mean_x: got {got_x0:.4}, want {want_x0:.4}"
        );
    }

    #[test]
    fn all_four_measurement_types_match_exact_moments() {
        use crate::cv::GaussianState;

        // 4 independent squeezed-displaced modes measured sequentially with
        // all 4 detectors so the sliding window stays at width W = 1.
        let mut c_g = ModeCircuit::new(4);
        let mut c = ModeCircuit::new(4);
        for m in 0..4 {
            let phi_sq = 0.2 * (m as f64);
            let phi_d = -0.3 + 0.15 * (m as f64);
            c_g.squeeze(0.35, phi_sq, m).displace(0.55, phi_d, m);
            c.squeeze(0.35, phi_sq, m).displace(0.55, phi_d, m);
            match m {
                0 => {
                    c.measure_photons(0);
                }
                1 => {
                    c.measure_threshold(1);
                }
                2 => {
                    c.measure_homodyne(0.4, 2);
                }
                3 => {
                    c.measure_heterodyne(3);
                }
                _ => unreachable!(),
            }
        }
        let g = GaussianState::from_circuit(&c_g).unwrap();

        assert_eq!(WindowSampler::max_window_width(&c), 1);

        let mut rng = StdRng::seed_from_u64(808);
        let shots = 3_000;
        let samples = WindowSampler::sample(&c, 16, shots, &mut rng).unwrap();
        assert_eq!(samples.len(), shots);
        assert!(samples.iter().all(|r| r.len() == 5));

        let mean_n0: f64 = samples.iter().map(|r| r[0]).sum::<f64>() / shots as f64;
        let click_p1: f64 = samples.iter().map(|r| r[1]).sum::<f64>() / shots as f64;
        let mean_q2: f64 = samples.iter().map(|r| r[2]).sum::<f64>() / shots as f64;
        let mean_re3: f64 = samples.iter().map(|r| r[3]).sum::<f64>() / shots as f64;
        let mean_im3: f64 = samples.iter().map(|r| r[4]).sum::<f64>() / shots as f64;

        let want_n0 = g.mean_photons(0);
        // Exact vacuum probability on mode 1 via single-mode GaussianState:
        let mut c1 = ModeCircuit::new(1);
        c1.squeeze(0.35, 0.2, 0).displace(0.55, -0.15, 0);
        let p0_m1 = GaussianState::from_circuit(&c1)
            .unwrap()
            .fock_probability(&[0])
            .unwrap();
        let want_q2 = g.mean_x(2) * 0.4f64.cos() + g.mean_p(2) * 0.4f64.sin();

        assert!((mean_n0 - want_n0).abs() < 0.08, "{mean_n0} vs {want_n0}");
        assert!(
            (click_p1 - (1.0 - p0_m1)).abs() < 0.04,
            "{click_p1} vs {}",
            1.0 - p0_m1
        );
        assert!((mean_q2 - want_q2).abs() < 0.08, "{mean_q2} vs {want_q2}");
        assert!(
            (mean_re3 - 0.5 * g.mean_x(3)).abs() < 0.08,
            "{mean_re3} vs {}",
            0.5 * g.mean_x(3)
        );
        assert!(
            (mean_im3 - 0.5 * g.mean_p(3)).abs() < 0.08,
            "{mean_im3} vs {}",
            0.5 * g.mean_p(3)
        );
    }

    #[test]
    fn mode_reuse_after_destructive_measurement_resets_to_vacuum() {
        // Mode 0 starts in |2⟩, is measured (always 2, resets to |0⟩), then
        // reused with a displacement D(0.7) -> mean photon number must be |0.7|² = 0.49
        // (NOT |2⟩ displaced!), and measured again.
        let mut c = ModeCircuit::new(2);
        c.set_input(0, ModeState::Fock(2)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.measure_photons(0);
        // Mode 0 is now fresh vacuum |0⟩; interfere with mode 1 (|1⟩) on 50:50 BS!
        c.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        c.measure_photons(0);
        c.measure_photons(1);
        // Reuse mode 0 a second time: displace vacuum by 0.7 and measure PNR.
        c.displace(0.7, 0.0, 0);
        c.measure_photons(0);

        assert_eq!(WindowSampler::max_window_width(&c), 2);

        let mut rng = StdRng::seed_from_u64(42);
        let shots = 2_000;
        let samples = WindowSampler::sample(&c, 10, shots, &mut rng).unwrap();
        for row in &samples {
            assert_eq!(row.len(), 4);
            // First measurement always sees the initial |2⟩.
            assert_eq!(row[0], 2.0);
            // After reset to |0⟩, BS with |1⟩ conserves 1 photon total!
            assert_eq!(row[1] + row[2], 1.0);
        }
        let mean_reused: f64 = samples.iter().map(|r| r[3]).sum::<f64>() / shots as f64;
        assert!(
            (mean_reused - 0.49).abs() < 0.05,
            "reused mode mean_n={mean_reused:.4}, expected 0.49"
        );
    }

    #[test]
    fn edge_cases_and_validation() {
        let mut rng = StdRng::seed_from_u64(1);

        // Empty circuit
        let empty = ModeCircuit::new(3);
        assert_eq!(WindowSampler::max_window_width(&empty), 0);
        let res = WindowSampler::sample(&empty, 4, 10, &mut rng).unwrap();
        assert_eq!(res.len(), 10);
        assert!(res.iter().all(Vec::is_empty));

        // Zero shots
        let res0 = WindowSampler::sample(&empty, 4, 0, &mut rng).unwrap();
        assert!(res0.is_empty());

        // cutoff == 0 rejected
        assert!(WindowSampler::sample(&empty, 0, 1, &mut rng).is_err());

        // Mixed input rejected
        let mut mixed = ModeCircuit::new(1);
        mixed
            .set_input(0, ModeState::Thermal { mean_photons: 0.5 })
            .unwrap();
        assert!(WindowSampler::sample(&mixed, 4, 1, &mut rng).is_err());

        // Zero-temperature thermal state is pure vacuum and succeeds
        let mut zero_th = ModeCircuit::new(1);
        zero_th
            .set_input(0, ModeState::Thermal { mean_photons: 0.0 })
            .unwrap();
        zero_th.measure_photons(0);
        let res_th = WindowSampler::sample(&zero_th, 1, 5, &mut rng).unwrap();
        assert_eq!(res_th, vec![vec![0.0]; 5]);

        // Unmeasured modes retired together on a two-mode gate + truncated Fock input
        let mut c_retire = ModeCircuit::new(3);
        c_retire.set_input(0, ModeState::Fock(1)).unwrap();
        c_retire.set_input(1, ModeState::Fock(1)).unwrap();
        c_retire.set_input(2, ModeState::Fock(1)).unwrap();
        c_retire.beam_splitter(FRAC_PI_4, 0.0, 0, 1); // both 0 and 1 retired here!
        c_retire.measure_photons(2);
        let res_r = WindowSampler::sample(&c_retire, 4, 10, &mut rng).unwrap();
        assert_eq!(res_r, vec![vec![1.0]; 10]);

        // Deterministic reproducibility (both sequential < 32 and parallel >= 32)
        let mut c_det = ModeCircuit::new(4);
        for i in 0..4 {
            c_det.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..3 {
            c_det.beam_splitter(0.6, 0.2, i, i + 1);
            c_det.measure_photons(i);
        }
        c_det.measure_photons(3);

        for &n_shots in &[10usize, 64usize] {
            let mut r1 = StdRng::seed_from_u64(999);
            let mut r2 = StdRng::seed_from_u64(999);
            let s1 = WindowSampler::sample(&c_det, 6, n_shots, &mut r1).unwrap();
            let s2 = WindowSampler::sample(&c_det, 6, n_shots, &mut r2).unwrap();
            assert_eq!(s1, s2);
        }

        // Truncated Fock input in the dense path (`AppendZero`: Fock(10) with cutoff = 4
        // paired with a non-Fock Coherent input so the dense cutoff Fock engine runs).
        let mut c_trunc = ModeCircuit::new(2);
        c_trunc.set_input(0, ModeState::Fock(10)).unwrap();
        c_trunc
            .set_input(1, ModeState::Coherent { r: 0.4, phi: 0.0 })
            .unwrap();
        c_trunc.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        c_trunc.measure_photons(0);
        c_trunc.measure_photons(1);
        let res_trunc = WindowSampler::sample(&c_trunc, 4, 5, &mut rng).unwrap();
        assert_eq!(res_trunc, vec![vec![0.0, 0.0]; 5]);

        // cutoff == 1 with two-mode gates (BS, TMS, CrossKerr, CX, CZ)
        let mut c_d1 = ModeCircuit::new(2);
        c_d1.beam_splitter(0.5, 0.2, 0, 1)
            .two_mode_squeeze(0.3, 0.1, 1, 0)
            .cross_kerr(0.4, 1, 0)
            .cx(0.2, 1, 0)
            .cz(0.2, 0, 1);
        c_d1.measure_photons(0);
        c_d1.measure_photons(1);
        let res_d1 = WindowSampler::sample(&c_d1, 1, 4, &mut rng).unwrap();
        assert_eq!(res_d1, vec![vec![0.0, 0.0]; 4]);

        // Deduplicated general input reused across multiple modes + Loss(0), Loss(1),
        // ThermalLoss(0, 0.5)
        let mut c_ch = ModeCircuit::new(3);
        let sq = ModeState::Squeezed { r: 0.3, phi: 0.1 };
        c_ch.set_input(0, sq.clone()).unwrap();
        c_ch.set_input(1, sq).unwrap();
        c_ch.set_input(2, ModeState::Fock(2)).unwrap();
        c_ch.apply_channel(CvChannel::Loss { eta: 0.0 }, 2).unwrap();
        c_ch.apply_channel(CvChannel::Loss { eta: 1.0 }, 0).unwrap();
        c_ch.apply_channel(
            CvChannel::ThermalLoss {
                eta: 0.0,
                mean_photons: 0.5,
            },
            1,
        )
        .unwrap();
        c_ch.measure_photons(2);
        c_ch.measure_photons(0);
        c_ch.measure_photons(1);
        let res_ch = WindowSampler::sample(&c_ch, 8, 20, &mut rng).unwrap();
        // Mode 2 went through complete loss (eta = 0) -> always 0 photons!
        assert!(res_ch.iter().all(|r| r[0] == 0.0));

        // Workspace size overflow (`usize` overflow AND `isize::MAX` byte limit)
        // in the dense cutoff Fock path returns Err instead of panicking.
        // Use a Coherent input on mode 0 and a forward+backward sweep so all
        // modes are irreducibly live simultaneously (W = m even after scheduling).
        let mut c_big = ModeCircuit::new(20);
        c_big
            .set_input(0, ModeState::Coherent { r: 0.3, phi: 0.0 })
            .unwrap();
        for i in 0..19 {
            c_big.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in (0..19).rev() {
            c_big.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in 0..20 {
            c_big.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c_big), 20);
        assert!(WindowSampler::sample(&c_big, 16, 1, &mut rng).is_err());

        // 4^29 = 2^58 fits in usize and 2 * 16 * 2^58 = 2^63 fits in usize
        // without overflow, but exceeds isize::MAX (2^63 - 1).
        let mut c_oom = ModeCircuit::new(29);
        c_oom
            .set_input(0, ModeState::Coherent { r: 0.3, phi: 0.0 })
            .unwrap();
        for i in 0..28 {
            c_oom.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in (0..28).rev() {
            c_oom.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in 0..29 {
            c_oom.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c_oom), 29);
        assert!(WindowSampler::sample(&c_oom, 4, 1, &mut rng).is_err());
    }

    #[test]
    fn compiled_plan_exact_amplitudes_nonsequential_order_and_reversed_pairs() {
        use crate::cv::FockState;

        // 4-mode unitary circuit touching modes in order [2, 0, 3, 1] with
        // reversed two-mode pairs (sa > sb), deduplicated Passive blocks, and
        // static Factored CX/CZ tested separately at d = 14.
        let mut c = ModeCircuit::new(4);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Coherent { r: 0.3, phi: 0.2 })
            .unwrap();
        c.set_input(2, ModeState::Squeezed { r: 0.2, phi: -0.3 })
            .unwrap();
        c.set_input(3, ModeState::Coherent { r: 0.3, phi: 0.2 })
            .unwrap();

        // First touch order: 2, 0, 3, 1 -> local slots: 2->0, 0->1, 3->2, 1->3.
        c.beam_splitter(0.5, 0.25, 2, 0)
            .beam_splitter(0.4, 0.0, 3, 2) // reversed local slots (2, 0) -> sa > sb!
            .two_mode_squeeze(0.15, 0.3, 1, 0) // local slots (3, 1) -> sa > sb!
            .cross_kerr(0.2, 3, 1)
            .cx(0.1, 1, 2)
            .cz(-0.1, 3, 0);

        let s3 = 1.0 / 3.0f64.sqrt();
        let w = C64::from_polar(1.0, std::f64::consts::TAU / 3.0);
        let dft3 = vec![
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            w * s3,
            w * w * s3,
            C64::new(s3, 0.0),
            w * w * s3,
            w * s3,
        ];
        // Apply identical Passive block twice to exercise Givens deduplication!
        c.passive(&[3, 0, 2], dft3.clone()).unwrap();
        c.passive(&[3, 0, 2], dft3).unwrap();

        let d = 5;
        let exact = FockState::from_circuit(&c, d).unwrap();
        let input_amps: Vec<Vec<C64>> = c
            .inputs()
            .iter()
            .map(|s| s.fock_amplitudes(d).unwrap())
            .collect();
        let orig_order: Vec<usize> = (0..c.ops().len()).collect();
        let mut plan = CompiledWindowPlan::compile(&c, &orig_order, d, input_amps).unwrap();
        // Verify deduplication: 2 identical general inputs (modes 1 and 3) -> 1 entry.
        assert_eq!(plan.input_states.len(), 2);
        // Remove Retire ops so the final 4-mode state remains in `ws.amps`.
        plan.ops
            .retain(|op| !matches!(op, CompiledOp::Retire { .. }));
        let mut ws = WindowWorkspace::new(&plan);
        let mut rng = StdRng::seed_from_u64(0);
        let _ = plan.run_shot(&mut ws, &mut rng).unwrap();

        // Slot permutation: local slot [0, 1, 2, 3] == global mode [2, 0, 3, 1].
        for g0 in 0..d {
            for g1 in 0..d {
                for g2 in 0..d {
                    for g3 in 0..d {
                        let want = exact.amplitude(&[g0, g1, g2, g3]).unwrap();
                        let local_idx = g2 + g0 * d + g3 * d * d + g1 * d * d * d;
                        let got = ws.amps[local_idx];
                        assert!(
                            (got - want).norm() < 1e-12,
                            "mismatch at [{g0},{g1},{g2},{g3}]: {got} vs {want}"
                        );
                    }
                }
            }
        }

        // Also test static Factored CX/CZ at d = 14 (> QUAD_DENSE_MAX_CUTOFF = 12).
        let mut c14 = ModeCircuit::new(2);
        c14.set_input(0, ModeState::Fock(1)).unwrap();
        c14.set_input(1, ModeState::Coherent { r: 0.4, phi: 0.1 })
            .unwrap();
        c14.cx(0.2, 1, 0).cz(-0.15, 0, 1);
        let d14 = 14;
        let exact14 = FockState::from_circuit(&c14, d14).unwrap();
        let in14: Vec<Vec<C64>> = c14
            .inputs()
            .iter()
            .map(|s| s.fock_amplitudes(d14).unwrap())
            .collect();
        let orig_order14: Vec<usize> = (0..c14.ops().len()).collect();
        let mut plan14 = CompiledWindowPlan::compile(&c14, &orig_order14, d14, in14).unwrap();
        plan14
            .ops
            .retain(|op| !matches!(op, CompiledOp::Retire { .. }));
        let mut ws14 = WindowWorkspace::new(&plan14);
        let _ = plan14.run_shot(&mut ws14, &mut rng).unwrap();
        // First touched by cx(1, 0): local slot 0 = global mode 1, local slot 1 = global mode 0!
        for g0 in 0..d14 {
            for g1 in 0..d14 {
                let want = exact14.amplitude(&[g0, g1]).unwrap();
                let got = ws14.amps[g1 + g0 * d14];
                assert!(
                    (got - want).norm() < 1e-12,
                    "d=14 mismatch at [{g0},{g1}]: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn bs_fock_pmf_matches_fixed_n_and_handles_large_n_without_overflow() {
        let mut ws = BsPmfScratch::default();
        let mut pmf = Vec::new();
        let thetas = [
            0.0,
            1e-7,
            0.25,
            FRAC_PI_4,
            1.1,
            std::f64::consts::FRAC_PI_2 - 1e-7,
            std::f64::consts::FRAC_PI_2,
        ];

        // Exact agreement with FixedNFockState across all small/medium (n_a, n_b).
        for &theta in &thetas {
            let (sv, cv) = theta.sin_cos();
            let t = cv * cv;
            let r = sv * sv;
            for n_a in 0..=8 {
                for n_b in 0..=8 {
                    let s = n_a + n_b;
                    bs_fock_pmf(n_a, n_b, t, r, &mut pmf, &mut ws);
                    assert_eq!(pmf.len(), s + 1);
                    let sum: f64 = pmf.iter().sum();
                    assert!((sum - 1.0).abs() < 1e-12, "sum={sum}");

                    let mut st = FixedNFockState::from_fock(&[n_a, n_b]).unwrap();
                    st.beam_splitter(theta, 0.37, 0, 1).unwrap();
                    for (k, &p) in pmf.iter().enumerate() {
                        let want = st.probability(&[k, s - k]).unwrap();
                        assert!(
                            (p - want).abs() < 1e-11,
                            "theta={theta} ({n_a},{n_b}) k={k}: got={p} want={want}",
                        );
                    }
                }
            }
        }

        // Large photon counts (n_a, n_b up to 120): exact normalization, symmetry,
        // and mean photon number E[k] = n_a * T + n_b * R without overflow/NaN!
        for &(n_a, n_b) in &[(50, 50), (100, 100), (120, 1), (1, 120), (80, 35)] {
            for &theta in &[0.05, 0.4, FRAC_PI_4, 1.3] {
                let (sv, cv) = theta.sin_cos();
                let t = cv * cv;
                let r = sv * sv;
                let s = n_a + n_b;
                bs_fock_pmf(n_a, n_b, t, r, &mut pmf, &mut ws);
                assert!(pmf.iter().all(|p| p.is_finite() && *p >= 0.0));
                let sum: f64 = pmf.iter().sum();
                assert!((sum - 1.0).abs() < 1e-11, "sum={sum}");
                let mean_k: f64 = pmf.iter().enumerate().map(|(k, &p)| k as f64 * p).sum();
                let want_mean = n_a as f64 * t + n_b as f64 * r;
                assert!(
                    (mean_k - want_mean).abs() < 1e-9,
                    "({n_a},{n_b}) theta={theta}: mean={mean_k} want={want_mean}"
                );
                // Symmetry: P(k | n_a, n_b, theta) == P(S - k | n_b, n_a, theta).
                let mut pmf_rev = Vec::new();
                bs_fock_pmf(n_b, n_a, t, r, &mut pmf_rev, &mut ws);
                for k in 0..=s {
                    assert!(
                        (pmf[k] - pmf_rev[s - k]).abs() < 1e-10,
                        "sym mismatch at ({n_a},{n_b}) theta={theta} k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn markov_fast_path_detection_and_exact_no_cutoff_truncation() {
        // 1. Single-loop TBI with photon counts >> cutoff (exact, no truncation!).
        let mut c = ModeCircuit::new(4);
        c.set_input(0, ModeState::Fock(10)).unwrap();
        c.set_input(1, ModeState::Fock(8)).unwrap();
        c.set_input(2, ModeState::Fock(7)).unwrap();
        c.set_input(3, ModeState::Fock(5)).unwrap();
        c.beam_splitter(0.6, 0.3, 0, 1).rotation(0.5, 0);
        c.measure_photons(0);
        c.beam_splitter(FRAC_PI_4, -0.2, 1, 2);
        c.measure_photons(1);
        c.beam_splitter(0.9, 0.1, 2, 3);
        c.measure_photons(2);
        c.measure_photons(3);

        assert!(
            CompiledMarkovPlan::try_compile(&c, &schedule_for_liveness(&c))
                .unwrap()
                .is_some()
        );

        // Even with cutoff = 2 (far below 30 total photons!), Markov path is exact.
        let mut rng = StdRng::seed_from_u64(12345);
        let samples = WindowSampler::sample(&c, 2, 200, &mut rng).unwrap();
        assert_eq!(samples.len(), 200);
        for row in &samples {
            assert_eq!(row.len(), 4);
            assert_eq!(row.iter().sum::<f64>(), 30.0);
        }

        // 2. Two coherent beam splitters on the same pair (Mach-Zehnder) MUST NOT
        //    use the Markov path because relative phases interfere!
        let mut mz = ModeCircuit::new(2);
        mz.set_input(0, ModeState::Fock(1)).unwrap();
        mz.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        mz.rotation(std::f64::consts::PI, 0);
        mz.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        mz.measure_photons(0);
        mz.measure_photons(1);
        assert!(
            CompiledMarkovPlan::try_compile(&mz, &schedule_for_liveness(&mz))
                .unwrap()
                .is_none()
        );
        let mz_samples = WindowSampler::sample(&mz, 4, 20, &mut rng).unwrap();
        // Destructive interference returns the photon to mode 0 every time.
        assert!(mz_samples.iter().all(|r| r == &[1.0, 0.0]));

        // 3. True multi-loop circuit (triangle BS(0,1), BS(1,2), BS(0,2)) MUST NOT
        //    use the Markov path because mode 0 cannot collapse before BS(1,2).
        let mut multi = ModeCircuit::new(3);
        multi.set_input(0, ModeState::Fock(1)).unwrap();
        multi.set_input(1, ModeState::Fock(1)).unwrap();
        multi.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        multi.beam_splitter(FRAC_PI_4, 0.0, 1, 2);
        multi.beam_splitter(FRAC_PI_4, 0.0, 0, 2);
        multi.measure_photons(0);
        multi.measure_photons(1);
        multi.measure_photons(2);
        assert!(
            CompiledMarkovPlan::try_compile(&multi, &schedule_for_liveness(&multi))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn markov_lossy_and_threshold_feedforward_match_exact() {
        use crate::cv::{CvChannel, FockDensityMatrix, FockState};

        // Lossy 3-mode single-loop TBI with loss before AND after BS, compared
        // against exact FockDensityMatrix full joint distribution (TVD).
        let mut c_dm = ModeCircuit::new(3);
        c_dm.set_input(0, ModeState::Fock(2)).unwrap();
        c_dm.set_input(1, ModeState::Fock(1)).unwrap();
        c_dm.set_input(2, ModeState::Fock(2)).unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.8 }, 0).unwrap();
        c_dm.beam_splitter(0.65, 0.4, 0, 1);
        c_dm.apply_channel(CvChannel::Loss { eta: 0.75 }, 0)
            .unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.85 }, 1)
            .unwrap();
        c_dm.beam_splitter(0.9, -0.3, 1, 2);
        c_dm.apply_channel(CvChannel::Loss { eta: 0.7 }, 1).unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.9 }, 2).unwrap();

        let d = 6;
        let dm = FockDensityMatrix::from_circuit(&c_dm, d).unwrap();

        // Interleaved measurements matching the same CPTP map (measurement on mode 0
        // commutes with subsequent ops on modes 1, 2).
        let mut c_mk = ModeCircuit::new(3);
        c_mk.set_input(0, ModeState::Fock(2)).unwrap();
        c_mk.set_input(1, ModeState::Fock(1)).unwrap();
        c_mk.set_input(2, ModeState::Fock(2)).unwrap();
        c_mk.apply_channel(CvChannel::Loss { eta: 0.8 }, 0).unwrap();
        c_mk.beam_splitter(0.65, 0.4, 0, 1);
        c_mk.apply_channel(CvChannel::Loss { eta: 0.75 }, 0)
            .unwrap();
        c_mk.apply_channel(CvChannel::Loss { eta: 0.85 }, 1)
            .unwrap();
        c_mk.measure_photons(0);
        c_mk.beam_splitter(0.9, -0.3, 1, 2);
        c_mk.apply_channel(CvChannel::Loss { eta: 0.7 }, 1).unwrap();
        c_mk.apply_channel(CvChannel::Loss { eta: 0.9 }, 2).unwrap();
        c_mk.measure_photons(1);
        c_mk.measure_photons(2);

        assert!(
            CompiledMarkovPlan::try_compile(&c_mk, &schedule_for_liveness(&c_mk))
                .unwrap()
                .is_some()
        );

        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(777);
        let samples = WindowSampler::sample(&c_mk, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for row in samples {
            *counts
                .entry([row[0] as usize, row[1] as usize, row[2] as usize])
                .or_insert(0) += 1;
        }

        let mut tvd = 0.0;
        for n0 in 0..d {
            for n1 in 0..d {
                for n2 in 0..d {
                    let p_exact = dm.probability(&[n0, n1, n2]).unwrap();
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / shots as f64;
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "lossy Markov TVD={tvd}");

        // Threshold + dynamic feed-forward BS angle compared against FockState.
        let mut c_ff = ModeCircuit::new(3);
        c_ff.set_input(0, ModeState::Fock(2)).unwrap();
        c_ff.set_input(1, ModeState::Fock(1)).unwrap();
        c_ff.set_input(2, ModeState::Fock(1)).unwrap();
        c_ff.beam_splitter(0.7, 0.2, 0, 1);
        let m0 = c_ff.measure_threshold(0);
        c_ff.beam_splitter(0.4 * m0 + 0.3, 0.1, 1, 2);
        c_ff.measure_photons(1);
        c_ff.measure_photons(2);
        assert!(
            CompiledMarkovPlan::try_compile(&c_ff, &schedule_for_liveness(&c_ff))
                .unwrap()
                .is_some()
        );

        let ff_shots = 8_000;
        let mut r_w = StdRng::seed_from_u64(11);
        let mut r_f = StdRng::seed_from_u64(22);
        let s_w = WindowSampler::sample(&c_ff, 2, ff_shots, &mut r_w).unwrap();
        let s_f = FockState::sample(&c_ff, 6, ff_shots, &mut r_f).unwrap();
        for col in 0..3 {
            let mw: f64 = s_w.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            let mf: f64 = s_f.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            assert!(
                (mw - mf).abs() < 0.06,
                "threshold-FF col {col}: markov={mw:.4} vs fock={mf:.4}"
            );
        }
    }

    #[test]
    fn fixed_n_window_multi_loop_matches_exact_fixed_n_and_no_cutoff_error() {
        // Multi-loop TBI (loops = [1, 2]) on 6 modes with interleaved measurements:
        // loop 1 couples (i, i+1), loop 2 couples (i, i+2). Mode i is measured as
        // soon as its loop-2 BS finishes -> peak active window width W = 4!
        let m = 6;
        let mut c_unitary = ModeCircuit::new(m);
        let mut c_stream = ModeCircuit::new(m);
        for i in 0..m {
            let n_in = if i % 2 == 0 { 1 } else { 0 };
            if n_in > 0 {
                c_unitary.set_input(i, ModeState::Fock(n_in)).unwrap();
                c_stream.set_input(i, ModeState::Fock(n_in)).unwrap();
            }
        }
        // Build unitary circuit loop-by-loop.
        for i in 0..(m - 1) {
            let th = 0.4 + 0.15 * (i as f64);
            let ph = 0.2 - 0.1 * (i as f64);
            c_unitary.beam_splitter(th, ph, i, i + 1);
        }
        for i in 0..(m - 2) {
            let th = 0.55 + 0.12 * (i as f64);
            let ph = -0.3 + 0.17 * (i as f64);
            c_unitary.beam_splitter(th, ph, i, i + 2);
        }
        // Build equivalent causally interleaved streaming circuit:
        // Mode i finishes loop-1 BS(i, i+1) once i+1 enters; then loop-2 BS(i-2, i)
        // can run once i has finished loop-1 BS(i, i+1) and i-2 finished loop-1 BS(i-2, i-1).
        for i in 0..(m - 1) {
            let th1 = 0.4 + 0.15 * (i as f64);
            let ph1 = 0.2 - 0.1 * (i as f64);
            c_stream.beam_splitter(th1, ph1, i, i + 1);
            if i >= 2 {
                let j = i - 2;
                let th2 = 0.55 + 0.12 * (j as f64);
                let ph2 = -0.3 + 0.17 * (j as f64);
                c_stream.beam_splitter(th2, ph2, j, j + 2);
                c_stream.measure_photons(j);
            }
        }
        // Final loop-2 BS on (m - 3, m - 1) and remaining measurements.
        {
            let j = m - 3;
            let th2 = 0.55 + 0.12 * (j as f64);
            let ph2 = -0.3 + 0.17 * (j as f64);
            c_stream.beam_splitter(th2, ph2, j, j + 2);
            c_stream.measure_photons(j);
        }
        c_stream.measure_photons(m - 2);
        c_stream.measure_photons(m - 1);

        assert_eq!(WindowSampler::max_window_width(&c_stream), 4);
        let ord_stream = schedule_for_liveness(&c_stream);
        assert!(
            CompiledMarkovPlan::try_compile(&c_stream, &ord_stream)
                .unwrap()
                .is_none()
        );
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_stream, &ord_stream)
                .unwrap()
                .is_some()
        );

        let exact = FixedNFockState::from_circuit(&c_unitary).unwrap();
        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(2027);
        // Even with cutoff = 2 (< total 3 photons!), FixedN window path is exact!
        let samples = WindowSampler::sample(&c_stream, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples {
            let pat: Vec<usize> = row.into_iter().map(|x| x as usize).collect();
            assert_eq!(pat.iter().sum::<usize>(), 3);
            *counts.entry(pat).or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for pat in exact.basis() {
            let p_exact = exact.probability(&pat).unwrap();
            let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
            tvd += (p_emp - p_exact).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "multi-loop FixedN window TVD={tvd}");
    }

    #[test]
    fn fixed_n_window_kerr_passive_loss_dephasing_and_feedforward_match_exact() {
        use crate::cv::{CvChannel, FockDensityMatrix, FockState};

        // 1. 3-mode number-conserving circuit with Kerr, CrossKerr, Rotation,
        //    3-mode Passive block, Loss, and Dephasing vs FockDensityMatrix.
        let mut c = ModeCircuit::new(3);
        c.set_input(0, ModeState::Fock(2)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.set_input(2, ModeState::Fock(1)).unwrap();
        c.beam_splitter(0.6, 0.2, 0, 1)
            .kerr(0.35, 0)
            .cross_kerr(-0.4, 0, 2)
            .beam_splitter(0.5, -0.3, 1, 2)
            .rotation(0.4, 2);
        let s3 = 1.0 / 3.0f64.sqrt();
        let w = C64::from_polar(1.0, std::f64::consts::TAU / 3.0);
        let dft3 = vec![
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            w * s3,
            w * w * s3,
            C64::new(s3, 0.0),
            w * w * s3,
            w * s3,
        ];
        c.passive(&[0, 1, 2], dft3).unwrap();
        c.apply_channel(CvChannel::Loss { eta: 0.75 }, 0).unwrap();
        c.apply_channel(CvChannel::Dephasing { sigma: 0.4 }, 1)
            .unwrap();
        c.beam_splitter(0.45, 0.1, 0, 2);
        c.apply_channel(CvChannel::Loss { eta: 0.85 }, 2).unwrap();

        let d = 5;
        let dm = FockDensityMatrix::from_circuit(&c, d).unwrap();
        assert!(dm.truncation_error() < 1e-12);

        let mut c_meas = c.clone();
        c_meas.measure_photons(0);
        c_meas.measure_photons(1);
        c_meas.measure_photons(2);
        let ord_meas = schedule_for_liveness(&c_meas);
        assert!(
            CompiledMarkovPlan::try_compile(&c_meas, &ord_meas)
                .unwrap()
                .is_none()
        );
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_meas, &ord_meas)
                .unwrap()
                .is_some()
        );

        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(404);
        // Cutoff = 2 proves FixedN path ignores cutoff and has zero truncation!
        let samples = WindowSampler::sample(&c_meas, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for row in samples {
            *counts
                .entry([row[0] as usize, row[1] as usize, row[2] as usize])
                .or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for n0 in 0..d {
            for n1 in 0..d {
                for n2 in 0..d {
                    let p_exact = dm.probability(&[n0, n1, n2]).unwrap();
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / shots as f64;
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "FixedN window noisy/Kerr/Passive TVD={tvd}");

        // 2. Dynamic feed-forward + threshold + complete loss (eta = 0) vs FockState.
        let mut c_ff = ModeCircuit::new(3);
        c_ff.set_input(0, ModeState::Fock(2)).unwrap();
        c_ff.set_input(1, ModeState::Fock(1)).unwrap();
        c_ff.set_input(2, ModeState::Fock(1)).unwrap();
        c_ff.beam_splitter(0.6, 0.2, 0, 1);
        c_ff.beam_splitter(0.5, -0.1, 1, 2);
        let m0 = c_ff.measure_threshold(0);
        c_ff.rotation(0.3 * m0, 1)
            .kerr(0.2 * m0, 1)
            .cross_kerr(0.15 * m0, 1, 2)
            .beam_splitter(0.4 * m0 + 0.25, 0.1 * m0, 1, 2);
        c_ff.measure_photons(1);
        c_ff.measure_photons(2);
        let ord_ff = schedule_for_liveness(&c_ff);
        assert!(
            CompiledMarkovPlan::try_compile(&c_ff, &ord_ff)
                .unwrap()
                .is_none()
        );
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_ff, &ord_ff)
                .unwrap()
                .is_some()
        );

        let ff_shots = 8_000;
        let mut rw = StdRng::seed_from_u64(71);
        let mut rf = StdRng::seed_from_u64(72);
        let sw = WindowSampler::sample(&c_ff, 2, ff_shots, &mut rw).unwrap();
        let sf = FockState::sample(&c_ff, 6, ff_shots, &mut rf).unwrap();
        for col in 0..3 {
            let mw: f64 = sw.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            let mf: f64 = sf.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            assert!(
                (mw - mf).abs() < 0.06,
                "FixedN FF col {col}: window={mw:.4} vs fock={mf:.4}"
            );
        }

        // 3. Complete loss (eta = 0) on an entangled mode in a 3-mode FixedN sector
        //    leaves that mode with 0 photons while preserving remaining mode norms.
        let mut c_zero_eta = ModeCircuit::new(3);
        c_zero_eta.set_input(0, ModeState::Fock(2)).unwrap();
        c_zero_eta.set_input(1, ModeState::Fock(1)).unwrap();
        c_zero_eta.beam_splitter(0.6, 0.0, 0, 1);
        c_zero_eta.beam_splitter(0.7, 0.0, 1, 2);
        c_zero_eta
            .apply_channel(CvChannel::Loss { eta: 0.0 }, 1)
            .unwrap();
        c_zero_eta.measure_photons(0);
        c_zero_eta.measure_photons(1);
        c_zero_eta.measure_photons(2);
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_zero_eta, &schedule_for_liveness(&c_zero_eta))
                .unwrap()
                .is_some()
        );
        let sz = WindowSampler::sample(&c_zero_eta, 2, 100, &mut rw).unwrap();
        assert!(sz.iter().all(|r| r[1] == 0.0 && r[0] + r[2] <= 3.0));
    }

    #[test]
    fn causal_scheduler_collapses_loop_by_loop_tbis_and_preserves_column_order() {
        // 1. Loop-by-loop single-loop TBI (m = 64, loops = [1]) with terminal
        //    measurements at the end collapses from W = 64 -> W = 2 AND hits Markov!
        let m = 64;
        let mut c1 = ModeCircuit::new(m);
        for i in 0..m {
            c1.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..(m - 1) {
            c1.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
        }
        for i in 0..m {
            c1.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c1), 2);
        let ord1 = schedule_for_liveness(&c1);
        assert!(
            CompiledMarkovPlan::try_compile(&c1, &ord1)
                .unwrap()
                .is_some()
        );

        // 2. Loop-by-loop 2-loop TBI (m = 64, loops = [1, 2]) collapses from W = 64 -> W = 4!
        let mut c12 = ModeCircuit::new(m);
        for i in 0..m {
            c12.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..(m - 1) {
            c12.beam_splitter(0.6, 0.1, i, i + 1);
        }
        for i in 0..(m - 2) {
            c12.beam_splitter(0.7, -0.2, i, i + 2);
        }
        for i in 0..m {
            c12.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c12), 4);
        let ord12 = schedule_for_liveness(&c12);
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c12, &ord12)
                .unwrap()
                .is_some()
        );

        // 3. Loop-by-loop non-unit-stride TBI (m = 24, loops = [2, 3]) collapses to W = 6!
        let mut c23 = ModeCircuit::new(24);
        for i in 0..22 {
            c23.beam_splitter(0.5, 0.0, i, i + 2);
        }
        for i in 0..21 {
            c23.beam_splitter(0.5, 0.0, i, i + 3);
        }
        for i in 0..24 {
            c23.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c23), 6);

        // 4. Out-of-order terminal measurements preserve original result column order
        //    across ALL THREE engines (Markov, FixedN, Dense)!
        let mut c_rev = ModeCircuit::new(5);
        c_rev.set_input(0, ModeState::Fock(2)).unwrap();
        c_rev.set_input(1, ModeState::Fock(1)).unwrap();
        c_rev.set_input(3, ModeState::Fock(1)).unwrap();
        for i in 0..4 {
            c_rev.beam_splitter(0.4 + 0.15 * i as f64, 0.2, i, i + 1);
        }
        let exact_rev = FixedNFockState::from_circuit(&c_rev).unwrap();
        // Measure in scrambled order [4, 2, 0, 3, 1]:
        let meas_order = [4usize, 2, 0, 3, 1];
        for &mode in &meas_order {
            c_rev.measure_photons(mode);
        }
        assert_eq!(WindowSampler::max_window_width(&c_rev), 2);
        let shots = 20_000;
        let mut rng = StdRng::seed_from_u64(31337);
        let samples = WindowSampler::sample(&c_rev, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples {
            // Map result columns back to mode order [0..5] via `meas_order`.
            let mut pat = vec![0usize; 5];
            for (col, &mode) in meas_order.iter().enumerate() {
                pat[mode] = row[col] as usize;
            }
            *counts.entry(pat).or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for pat in exact_rev.basis() {
            let p_exact = exact_rev.probability(&pat).unwrap();
            let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / shots as f64;
            tvd += (p_emp - p_exact).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "scrambled Markov TVD={tvd}");

        // Same scrambled-measurement check on a 2-loop FixedN circuit (W = 4)
        let mut c_rev2 = ModeCircuit::new(5);
        c_rev2.set_input(0, ModeState::Fock(1)).unwrap();
        c_rev2.set_input(2, ModeState::Fock(1)).unwrap();
        c_rev2.set_input(4, ModeState::Fock(1)).unwrap();
        for i in 0..4 {
            c_rev2.beam_splitter(0.55, 0.2, i, i + 1);
        }
        for i in 0..3 {
            c_rev2.beam_splitter(0.65, -0.3, i, i + 2);
        }
        let exact_rev2 = FixedNFockState::from_circuit(&c_rev2).unwrap();
        for &mode in &meas_order {
            c_rev2.measure_photons(mode);
        }
        assert_eq!(WindowSampler::max_window_width(&c_rev2), 4);
        let samples2 = WindowSampler::sample(&c_rev2, 2, shots, &mut rng).unwrap();
        let mut counts2: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples2 {
            let mut pat = vec![0usize; 5];
            for (col, &mode) in meas_order.iter().enumerate() {
                pat[mode] = row[col] as usize;
            }
            *counts2.entry(pat).or_insert(0) += 1;
        }
        let mut tvd2 = 0.0;
        for pat in exact_rev2.basis() {
            let p_exact = exact_rev2.probability(&pat).unwrap();
            let p_emp = (*counts2.get(&pat).unwrap_or(&0) as f64) / shots as f64;
            tvd2 += (p_emp - p_exact).abs();
        }
        tvd2 *= 0.5;
        assert!(tvd2 < 0.02, "scrambled FixedN TVD={tvd2}");

        // 5. Dense path with non-commuting ops + classical feed-forward + out-of-order
        //    mixed measurement types (Heterodyne + Homodyne + PNR) matches FockState!
        use crate::cv::FockState;
        let mut c_ff = ModeCircuit::new(4);
        c_ff.set_input(0, ModeState::Coherent { r: 0.4, phi: 0.2 })
            .unwrap();
        c_ff.set_input(1, ModeState::Fock(1)).unwrap();
        c_ff.set_input(2, ModeState::Coherent { r: 0.3, phi: -0.1 })
            .unwrap();
        c_ff.set_input(3, ModeState::Fock(1)).unwrap();
        c_ff.beam_splitter(0.5, 0.1, 0, 1);
        c_ff.kerr(0.3, 1); // non-commuting with following BS(1, 2)
        c_ff.beam_splitter(0.6, -0.2, 1, 2);
        let m0 = c_ff.measure_photons(0);
        // Feed-forward from m0 into mode 3 (disjoint from modes 1, 2!)
        c_ff.displace(0.2 * m0, 0.0, 3);
        c_ff.beam_splitter(0.4, 0.3, 2, 3);
        // Out-of-order measurements including heterodyne (2 slots!) and dynamic homodyne
        let _het3 = c_ff.measure_heterodyne(3);
        c_ff.measure_homodyne(0.2 * m0 + 0.1, 1);
        c_ff.measure_photons(2);

        // Mode 0 frees before mode 2 enters, mode 1 frees before mode 3 enters -> W <= 3!
        assert!(WindowSampler::max_window_width(&c_ff) <= 3);
        let ff_shots = 3_000;
        let mut rw = StdRng::seed_from_u64(501);
        let mut rf = StdRng::seed_from_u64(502);
        let sw = WindowSampler::sample(&c_ff, 8, ff_shots, &mut rw).unwrap();
        let sf = FockState::sample(&c_ff, 8, ff_shots, &mut rf).unwrap();
        assert!(sw.iter().all(|r| r.len() == 5));
        for col in 0..5 {
            let mw: f64 = sw.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            let mf: f64 = sf.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            assert!(
                (mw - mf).abs() < 0.09,
                "scheduled dense FF col {col}: window={mw:.4} vs fock={mf:.4}"
            );
        }
    }

    #[test]
    fn fixed_n_window_handles_disjoint_peak_n_and_peak_w_and_rejects_nonfinite_ff() {
        // M1 regression: 100 photons in a 2-mode prefix followed by a 20-mode
        // passive block with only 3 photons. C(20+100-1, 100) overflows usize,
        // yet the actual sectors C(2+100-1, 100)=101 and C(20+3-1, 3)=1540 are tiny!
        let mut c = ModeCircuit::new(22);
        c.set_input(0, ModeState::Fock(100)).unwrap();
        c.beam_splitter(0.7, 0.1, 0, 1);
        c.measure_photons(0);
        c.measure_photons(1);
        c.set_input(2, ModeState::Fock(1)).unwrap();
        c.set_input(3, ModeState::Fock(1)).unwrap();
        c.set_input(4, ModeState::Fock(1)).unwrap();
        let modes: Vec<usize> = (2..22).collect();
        let mut eye = vec![C64::new(0.0, 0.0); 20 * 20];
        for i in 0..20 {
            eye[i * 20 + i] = C64::new(1.0, 0.0);
        }
        c.passive(&modes, eye).unwrap();
        for m in 2..22 {
            c.measure_photons(m);
        }
        let mut rng = StdRng::seed_from_u64(707);
        let samples = WindowSampler::sample(&c, 4, 8, &mut rng).unwrap();
        assert_eq!(samples.len(), 8);
        for row in samples {
            assert_eq!((row[0] + row[1]).round() as usize, 100);
            let tail_sum: usize = row[2..].iter().map(|&v| v.round() as usize).sum();
            assert_eq!(tail_sum, 3);
        }

        // L1 regression: non-finite feed-forward scale is rejected by circuit builder.
        let mut c_inf = ModeCircuit::new(2);
        c_inf.set_input(0, ModeState::Fock(1)).unwrap();
        let m0 = c_inf.measure_photons(0);
        assert!(
            c_inf
                .push(ModeOp::TwoModeGate {
                    gate: TwoModeGate::BeamSplitter {
                        theta: m0 * f64::INFINITY,
                        phi: Arg::Value(0.0),
                    },
                    modes: [0, 1],
                })
                .is_err()
        );
    }
}
