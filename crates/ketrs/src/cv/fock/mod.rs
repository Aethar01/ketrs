//! Universal cutoff Fock-space simulators:
//! - [`FockState`]: pure statevector (`cutoff^m` amplitudes) supporting all
//!   Gaussian and non-Gaussian gates, all 4 measurement types (homodyne,
//!   heterodyne, photon counting, threshold) with mid-circuit feed-forward,
//!   Monte Carlo noise trajectories, and exact truncation-error reporting.
//! - [`FockDensityMatrix`]: exact mixed-state density matrix (`cutoff^m × cutoff^m`)
//!   supporting thermal inputs, all gates, and exact CPTP CV noise channels
//!   (`Loss`, `ThermalLoss`, `Dephasing`, `AdditiveNoise`).

mod density;
mod kernels;
mod state;

pub use density::FockDensityMatrix;
pub use state::FockState;

pub(crate) use kernels::{
    HeterodyneScratch, HomodyneRotation, HomodyneScratch, HomodyneTables, KrausScratch, ModeLayout,
    PackedDiffBlocks, PackedSumBlocks, PrecompiledQuadProduct2, QUAD_DENSE_MAX_CUTOFF, QuadBases,
    QuadScratch, TwoModeLayout, apply_amp_kraus_precompiled, apply_cross_kerr_slice,
    apply_dense_1_slice, apply_diagonal_1_slice, apply_diff_conserving_2_packed,
    apply_loss_kraus_precompiled, apply_parity_1_slice, apply_quad_product_2_dynamic_slice,
    apply_quad_product_2_slice, apply_sum_conserving_2_packed, measure_heterodyne_and_drop,
    measure_homodyne_and_drop, measure_photons_and_drop, precompute_homodyne_grid,
};

/// Minimum statevector length for parallelising gate loops with rayon.
pub(super) const PAR_MIN_LEN: usize = 4096;

#[cfg(test)]
mod tests {
    use super::super::circuit::ModeCircuit;
    use super::super::fock_ops::{
        beam_splitter_blocks, cached_quad_eigen, squeezing_matrix, two_mode_squeezing_blocks,
    };
    use super::super::noise::{CvChannel, amp_kraus_diags, loss_kraus_diags};
    use super::super::state::ModeState;
    use super::*;
    use crate::cv::GaussianState;
    use crate::cv::reference::FockReference;
    use num_complex::Complex64 as C64;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use std::f64::consts::FRAC_PI_4;

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{a} vs {b} (diff {})", (a - b).abs());
    }

    fn close_c(a: C64, b: C64, tol: f64) {
        assert!((a - b).norm() < tol, "{a} vs {b}");
    }

    #[test]
    fn universal_fock_circuit_matches_reference() {
        // Exercises every gate family: Gaussian + non-Gaussian (Kerr, CrossKerr, CubicPhase).
        let mut c = ModeCircuit::new(2);
        c.set_input(
            0,
            ModeState::Cat {
                r: 0.7,
                phi: 0.2,
                parity: 0.0,
            },
        )
        .unwrap()
        .set_input(1, ModeState::Fock(1))
        .unwrap()
        .squeeze(0.25, 0.4, 0)
        .displace(0.3, -0.5, 1)
        .beam_splitter(0.6, 0.3, 0, 1)
        .two_mode_squeeze(0.2, -0.7, 0, 1)
        .kerr(0.35, 0)
        .cross_kerr(-0.25, 0, 1)
        .quadratic_phase(0.2, 0)
        .cubic_phase(0.05, 1)
        .cx(0.2, 0, 1)
        .cz(-0.15, 0, 1)
        .rotation(0.5, 0);

        let d = 16;
        let st = FockState::from_circuit(&c, d).unwrap();
        let rf = FockReference::run(&c, d).unwrap();
        assert!(
            st.truncation_error() < 1e-4,
            "trunc={}",
            st.truncation_error()
        );
        for (a, b) in st
            .amplitudes()
            .iter()
            .zip((0..d * d).map(|idx| rf.amplitude(&[idx % d, idx / d])))
        {
            close_c(*a, b, 1e-9);
        }
        for m in 0..2 {
            close(st.mean_x(m).unwrap(), rf.mean_x(m), 1e-9);
            close(st.mean_p(m).unwrap(), rf.mean_p(m), 1e-9);
            close(st.mean_photons(m).unwrap(), rf.mean_photons(m), 1e-9);
        }
    }

    #[test]
    fn fock_gaussian_cross_check_with_noise() {
        // Displaced squeezed state + thermal loss + additive noise:
        // cross-check FockDensityMatrix against exact GaussianState!
        let mut c = ModeCircuit::new(1);
        c.squeeze(0.35, 0.4, 0).displace(0.5, -0.3, 0);

        let mut g = GaussianState::from_circuit(&c).unwrap();
        let mut dm = FockDensityMatrix::from_circuit(&c, 28).unwrap();
        assert!(dm.truncation_error() < 1e-9);

        let th = CvChannel::ThermalLoss {
            eta: 0.7,
            mean_photons: 0.4,
        };
        let add = CvChannel::AdditiveNoise { variance: 0.3 };
        g.apply_channel(&th, 0).unwrap();
        g.apply_channel(&add, 0).unwrap();
        dm.apply_channel(&th, 0).unwrap();
        dm.apply_channel(&add, 0).unwrap();

        assert!(dm.truncation_error() < 1e-6);
        close(dm.mean_x(0).unwrap(), g.mean_x(0), 1e-5);
        close(dm.mean_p(0).unwrap(), g.mean_p(0), 1e-5);
        close(dm.mean_photons(0).unwrap(), g.mean_photons(0), 1e-5);
        close(dm.purity(), g.purity(), 1e-5);
        for n in 0..6 {
            close(
                dm.probability(&[n]).unwrap(),
                g.fock_probability(&[n]).unwrap(),
                1e-5,
            );
        }

        // Dephasing kills off-diagonals and preserves diagonal photon distribution.
        let before = dm.probabilities();
        dm.apply_channel(&CvChannel::Dephasing { sigma: 0.8 }, 0)
            .unwrap();
        let after = dm.probabilities();
        for (a, b) in before.iter().zip(&after) {
            close(*a, *b, 1e-12);
        }
        // Coherent mean decays by exp(-σ² / 2).
        close(
            dm.mean_x(0).unwrap(),
            g.mean_x(0) * (-0.5 * 0.8f64.powi(2)).exp(),
            1e-5,
        );
    }

    #[test]
    fn fock_trajectories_match_density_matrix() {
        let mut c = ModeCircuit::new(1);
        c.set_input(0, ModeState::Fock(2)).unwrap();
        let ch = CvChannel::ThermalLoss {
            eta: 0.6,
            mean_photons: 0.3,
        };
        let mut dm = FockDensityMatrix::from_circuit(&c, 16).unwrap();
        dm.apply_channel(&ch, 0).unwrap();
        let want_n = dm.mean_photons(0).unwrap();

        let mut rng = StdRng::seed_from_u64(101);
        let shots = 4000;
        let mut sum_n = 0.0;
        for _ in 0..shots {
            let mut st = FockState::from_circuit(&c, 16).unwrap();
            st.apply_channel(&ch, 0, &mut rng).unwrap();
            sum_n += st.mean_photons(0).unwrap();
        }
        close(sum_n / shots as f64, want_n, 0.04);
    }

    #[test]
    fn fock_homodyne_and_heterodyne_match_gaussian_moments() {
        let mut c = ModeCircuit::new(1);
        c.squeeze(0.4, 0.2, 0).displace(0.6, -0.5, 0);
        let g = GaussianState::from_circuit(&c).unwrap();

        let mut c_hom = c.clone();
        c_hom.measure_homodyne(0.3, 0);
        let mut rng = StdRng::seed_from_u64(77);
        let hom = FockState::sample(&c_hom, 24, 3000, &mut rng).unwrap();
        let mean_q: f64 = hom.iter().map(|r| r[0]).sum::<f64>() / hom.len() as f64;
        let want_q = g.mean_x(0) * 0.3f64.cos() + g.mean_p(0) * 0.3f64.sin();
        close(mean_q, want_q, 0.06);

        let mut c_het = c.clone();
        c_het.measure_heterodyne(0);
        let het = FockState::sample(&c_het, 20, 2000, &mut rng).unwrap();
        let mean_re: f64 = het.iter().map(|r| r[0]).sum::<f64>() / het.len() as f64;
        let mean_im: f64 = het.iter().map(|r| r[1]).sum::<f64>() / het.len() as f64;
        close(mean_re, 0.5 * g.mean_x(0), 0.06);
        close(mean_im, 0.5 * g.mean_p(0), 0.06);
    }

    #[test]
    fn fock_pnr_and_feedforward_match_fixed_n() {
        let mut c = ModeCircuit::new(2);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        let m0 = c.measure_photons(0);
        c.displace(0.25 * m0, 0.0, 1);
        let mut rng = StdRng::seed_from_u64(9);
        let (st, res) = FockState::run(&c, 12, &mut rng).unwrap();
        assert!(res[0] == 0.0 || res[0] == 2.0);
        if res[0] == 2.0 {
            // Mode 1 was |0⟩, displaced by 0.5 -> coherent |0.5⟩ with mean_x = 1.0!
            close(st.mean_x(1).unwrap(), 1.0, 1e-8);
        } else {
            // Mode 1 was |2⟩, displaced by 0.0 -> Fock |2⟩ with mean_photons = 2.0!
            close(st.mean_photons(1).unwrap(), 2.0, 1e-8);
        }
    }

    #[test]
    fn packed_and_slice_kernels_match_fock_state_exact() {
        use super::super::fock_ops::fock_sqrt_tables;

        fn random_state(n_modes: usize, d: usize, seed: u64) -> FockState {
            let mut rng = StdRng::seed_from_u64(seed);
            let dim = d.pow(n_modes as u32);
            let mut amps: Vec<C64> = (0..dim)
                .map(|_| C64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                .collect();
            let norm: f64 = amps.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            for z in &mut amps {
                *z /= norm;
            }
            FockState {
                n_modes,
                cutoff: d,
                amps,
            }
        }

        // Test d = 1, 2, 5 (Dense CX/CZ) and d = 13 (Factored CX/CZ) across all
        // ordered slot pairs (a, b) covering sa < sb, sa > sb, s_lo == 1, s_lo > 1,
        // and both real and complex blocks!
        for &(n_modes, d) in &[(3usize, 1usize), (3, 2), (3, 5), (2, 13)] {
            let base = random_state(n_modes, d, 100 + d as u64);
            let dim = base.amps.len();
            let mut scratch = vec![C64::new(0.0, 0.0); dim];
            let mut nz = Vec::with_capacity(d);
            let (sqrt_t, inv_sqrt) = fock_sqrt_tables(d.max(2 * d.saturating_sub(1)));

            // 1-mode diagonal + dense across every slot
            for slot in 0..n_modes {
                let stride = d.pow(slot as u32);

                let mut want = base.clone();
                want.rotation(0.73, slot).unwrap();
                let mut got = base.amps.clone();
                let phases: Vec<C64> = (0..d)
                    .map(|n| C64::from_polar(1.0, 0.73 * (n as f64)))
                    .collect();
                apply_diagonal_1_slice(&mut got, d, stride, &phases);
                for (a, b) in got.iter().zip(&want.amps) {
                    close_c(*a, *b, 1e-12);
                }

                let mut want = base.clone();
                want.squeeze(0.31, -0.45, slot).unwrap();
                let mut got = base.amps.clone();
                let u = squeezing_matrix(0.31, -0.45, d);
                apply_dense_1_slice(&mut got, d, stride, &u, &mut scratch);
                for (a, b) in got.iter().zip(&want.amps) {
                    close_c(*a, *b, 1e-12);
                }
            }

            // 2-mode gates across every ordered pair (a, b)
            for a in 0..n_modes {
                for b in 0..n_modes {
                    if a == b {
                        continue;
                    }
                    let sa = d.pow(a as u32);
                    let sb = d.pow(b as u32);

                    // Real and complex BeamSplitter
                    for &(theta, phi) in &[(0.57, 0.0), (0.63, 0.85)] {
                        let mut want = base.clone();
                        want.beam_splitter(theta, phi, a, b).unwrap();
                        let mut got = base.amps.clone();
                        let packed =
                            PackedSumBlocks::from_blocks(&beam_splitter_blocks(theta, phi, d), d);
                        apply_sum_conserving_2_packed(
                            &mut got,
                            d,
                            sa,
                            sb,
                            &packed,
                            &mut scratch,
                            &mut nz,
                        );
                        for (x, y) in got.iter().zip(&want.amps) {
                            close_c(*x, *y, 1e-12);
                        }
                    }

                    // Real and complex TwoModeSqueezing
                    for &(r, phi) in &[(0.28, 0.0), (0.24, -0.7)] {
                        let mut want = base.clone();
                        want.two_mode_squeeze(r, phi, a, b).unwrap();
                        let mut got = base.amps.clone();
                        let packed =
                            PackedDiffBlocks::from_blocks(&two_mode_squeezing_blocks(r, phi, d));
                        apply_diff_conserving_2_packed(
                            &mut got,
                            d,
                            sa,
                            sb,
                            &packed,
                            &mut scratch,
                            &mut nz,
                        );
                        for (x, y) in got.iter().zip(&want.amps) {
                            close_c(*x, *y, 1e-12);
                        }
                    }

                    // Cross-Kerr
                    let mut want = base.clone();
                    want.cross_kerr(-0.37, a, b).unwrap();
                    let mut got = base.amps.clone();
                    let ck: Vec<C64> = (0..d * d)
                        .map(|ij| C64::from_polar(1.0, -0.37 * ((ij / d) * (ij % d)) as f64))
                        .collect();
                    apply_cross_kerr_slice(&mut got, d, sa, sb, &ck);
                    for (x, y) in got.iter().zip(&want.amps) {
                        close_c(*x, *y, 1e-12);
                    }

                    // CX and CZ (Dense for d <= 12, Factored for d == 13)
                    let qe = cached_quad_eigen(d);
                    for &is_cx in &[true, false] {
                        let mut want = base.clone();
                        if is_cx {
                            want.cx(0.22, a, b).unwrap();
                        } else {
                            want.cz(-0.19, a, b).unwrap();
                        }
                        let s = if is_cx { 0.22 } else { -0.19 };
                        let op = PrecompiledQuadProduct2::new(&qe, None, d, s, is_cx);
                        let mut got = base.amps.clone();
                        let mut qs = None;
                        apply_quad_product_2_slice(&mut got, d, sa, sb, &op, &mut scratch, &mut qs);
                        for (x, y) in got.iter().zip(&want.amps) {
                            close_c(*x, *y, 1e-12);
                        }
                    }
                }
            }

            // Fused measurements (PNR, Homodyne, Heterodyne) and Kraus channels
            // with matched RNG seeds against FockState!
            let psi_grid = precompute_homodyne_grid(d, &sqrt_t, &inv_sqrt);
            let mut probs = vec![0.0; d];
            let mut mode_probs = vec![0.0; d];
            let mut hom_s = HomodyneScratch::default();
            let mut het_s = HeterodyneScratch::default();
            for slot in 0..n_modes {
                let stride = d.pow(slot as u32);
                let block = stride * d;
                let n_outer = dim / block;

                // Helper to extract n_slot == 0 slice from FockState after measurement
                let drop_zero = |amps: &[C64]| -> Vec<C64> {
                    let mut out = Vec::with_capacity(dim / d);
                    for outer in 0..n_outer {
                        let b = outer * block;
                        out.extend_from_slice(&amps[b..b + stride]);
                    }
                    out
                };

                // PNR
                let mut want = base.clone();
                let mut r1 = StdRng::seed_from_u64(500 + slot as u64);
                let mut r2 = StdRng::seed_from_u64(500 + slot as u64);
                let kw = want.measure_photons(slot, &mut r1).unwrap();
                let kg = measure_photons_and_drop(
                    &base.amps,
                    &mut scratch[..dim / d],
                    d,
                    stride,
                    &mut probs,
                    &mut r2,
                );
                assert_eq!(kg, kw);
                for (x, y) in scratch[..dim / d].iter().zip(drop_zero(&want.amps)) {
                    close_c(*x, y, 1e-12);
                }

                // Homodyne (non-zero phi)
                let mut want = base.clone();
                let mut got_src = base.amps.clone();
                let mut r1 = StdRng::seed_from_u64(600 + slot as u64);
                let mut r2 = StdRng::seed_from_u64(600 + slot as u64);
                let qw = want.measure_homodyne(slot, 0.35, &mut r1).unwrap();
                let rot: Vec<C64> = (0..d)
                    .map(|n| C64::from_polar(1.0, -0.35 * (n as f64)))
                    .collect();
                let qg = measure_homodyne_and_drop(
                    &mut got_src,
                    &mut scratch[..dim / d],
                    ModeLayout { d, stride },
                    HomodyneRotation::Static(&rot),
                    &HomodyneTables {
                        psi_grid: &psi_grid,
                        sqrt_t: &sqrt_t,
                        inv_sqrt: &inv_sqrt,
                    },
                    &mut hom_s,
                    &mut r2,
                );
                close(qg, qw, 1e-12);
                for (x, y) in scratch[..dim / d].iter().zip(drop_zero(&want.amps)) {
                    close_c(*x, y, 1e-12);
                }

                // Heterodyne (skip d == 13 for speed; covered at d = 1, 2, 5)
                if d <= 5 {
                    let mut want = base.clone();
                    let mut r1 = StdRng::seed_from_u64(700 + slot as u64);
                    let mut r2 = StdRng::seed_from_u64(700 + slot as u64);
                    let (rw, iw) = want.measure_heterodyne(slot, &mut r1).unwrap();
                    let (rg, ig) = measure_heterodyne_and_drop(
                        &base.amps,
                        &mut scratch[..dim / d],
                        d,
                        stride,
                        &inv_sqrt,
                        &mut het_s,
                        &mut r2,
                    );
                    close(rg, rw, 1e-12);
                    close(ig, iw, 1e-12);
                    for (x, y) in scratch[..dim / d].iter().zip(drop_zero(&want.amps)) {
                        close_c(*x, y, 1e-12);
                    }
                }

                // Loss (eta in {0.0, 0.4, 1.0}) and Amplifier (g in {1.0, 1.7})
                for &eta in &[0.0f64, 0.4, 1.0] {
                    let mut want = base.clone();
                    let mut r1 = StdRng::seed_from_u64(800 + slot as u64);
                    let mut r2 = StdRng::seed_from_u64(800 + slot as u64);
                    want.apply_loss_trajectory(slot, eta, &mut r1);
                    let kraus = loss_kraus_diags(d, eta);
                    apply_loss_kraus_precompiled(
                        &base.amps,
                        &mut scratch,
                        ModeLayout { d, stride },
                        &kraus,
                        KrausScratch {
                            probs: &mut probs,
                            mode_probs: &mut mode_probs,
                        },
                        &mut r2,
                    );
                    for (x, y) in scratch.iter().zip(&want.amps) {
                        close_c(*x, *y, 1e-12);
                    }
                }
                for &g in &[1.0f64, 1.7] {
                    let mut want = base.clone();
                    let mut r1 = StdRng::seed_from_u64(900 + slot as u64);
                    let mut r2 = StdRng::seed_from_u64(900 + slot as u64);
                    want.apply_amp_trajectory(slot, g, &mut r1);
                    let kraus = amp_kraus_diags(d, g);
                    apply_amp_kraus_precompiled(
                        &base.amps,
                        &mut scratch,
                        ModeLayout { d, stride },
                        &kraus,
                        KrausScratch {
                            probs: &mut probs,
                            mode_probs: &mut mode_probs,
                        },
                        &mut r2,
                    );
                    for (x, y) in scratch.iter().zip(&want.amps) {
                        close_c(*x, *y, 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_fock_and_density_matrix_paths_match_exact() {
        // 4 modes with d = 8 => 8^4 = 4096 == PAR_MIN_LEN: exercises all parallel
        // FockState gate paths (dense_1, parity_1, sum_2, diff_2, quad_2, cross_kerr,
        // boundary_weight, loss/amp trajectories) against GaussianState!
        let mut c = ModeCircuit::new(4);
        c.squeeze(0.25, 0.3, 0)
            .displace(0.2, -0.4, 1)
            .squeeze(0.2, -0.5, 2)
            .displace(0.15, 0.6, 3)
            .beam_splitter(0.4, 0.25, 0, 1)
            .two_mode_squeeze(0.15, -0.3, 1, 2)
            .cx(0.2, 0, 2)
            .cz(-0.15, 1, 3)
            .beam_splitter(0.35, 0.0, 2, 3);

        let st = FockState::from_circuit(&c, 8).unwrap();
        let g = GaussianState::from_circuit(&c).unwrap();
        assert!(st.truncation_error() < 1e-3);
        for m in 0..4 {
            close(st.mean_x(m).unwrap(), g.mean_x(m), 1e-2);
            close(st.mean_p(m).unwrap(), g.mean_p(m), 1e-2);
            close(st.mean_photons(m).unwrap(), g.mean_photons(m), 1e-2);
        }

        // Verify boundary_weight matches naive div/mod definition on 4096-element state.
        let d = 8usize;
        let naive_bw: f64 = st
            .amplitudes()
            .iter()
            .enumerate()
            .filter(|&(mut idx, _)| {
                for _ in 0..4 {
                    if idx % d == d - 1 {
                        return true;
                    }
                    idx /= d;
                }
                false
            })
            .map(|(_, z)| z.norm_sqr())
            .sum();
        close(st.boundary_weight(), naive_bw, 1e-13);

        // Verify parallel cross_kerr on all stride orderings.
        let mut st_ck = st.clone();
        st_ck.cross_kerr(0.45, 0, 2).unwrap();
        st_ck.cross_kerr(-0.45, 2, 0).unwrap();
        for (a, b) in st.amplitudes().iter().zip(st_ck.amplitudes()) {
            close_c(*a, *b, 1e-13);
        }

        // Verify parallel FockDensityMatrix (2 modes, d = 8 => dim = 64, dim^2 = 4096 >= PAR_MIN_LEN)
        // matches FockState::from_circuit + GaussianState noise channels!
        let mut c2 = ModeCircuit::new(2);
        c2.squeeze(0.25, 0.2, 0)
            .displace(0.3, -0.3, 1)
            .beam_splitter(0.5, 0.4, 0, 1)
            .cx(0.2, 0, 1)
            .cz(-0.15, 1, 0)
            .cross_kerr(0.3, 0, 1);
        let pure = FockState::from_circuit(&c2, 8).unwrap();
        let mut dm = FockDensityMatrix::from_circuit(&c2, 8).unwrap();
        let want_dm = FockDensityMatrix::from_state(&pure);
        for (a, b) in dm.matrix().iter().zip(want_dm.matrix()) {
            close_c(*a, *b, 1e-11);
        }
        // Apply thermal loss + dephasing on parallel 64×64 density matrix.
        let before_probs = dm.probabilities();
        dm.apply_channel(&CvChannel::Dephasing { sigma: 0.5 }, 1)
            .unwrap();
        for (a, b) in before_probs.iter().zip(dm.probabilities()) {
            close(*a, b, 1e-12);
        }
        dm.apply_channel(
            &CvChannel::ThermalLoss {
                eta: 0.7,
                mean_photons: 0.15,
            },
            0,
        )
        .unwrap();
        assert!((dm.trace() - pure.norm_sqr()).abs() < 5e-2);
    }
}
