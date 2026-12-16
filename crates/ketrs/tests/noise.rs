//! Noisy statevector trajectories, checked against density matrices.

use ketrs::{Channel, Circuit, DensityMatrix, NoiseModel, Statevector};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn layered(n: usize) -> Circuit {
    let mut circ = Circuit::new(n);
    for layer in 0..2 {
        for q in 0..n {
            circ.ry(0.4 + 0.3 * (q + layer) as f64, q)
                .rz(0.2 * q as f64, q);
        }
        for q in 0..n - 1 {
            circ.cx(q, q + 1);
        }
    }
    circ.ccx(0, 1, n - 1).ryy(0.5, 0, 2);
    circ.set_global_phase(0.3);
    circ
}

/// Average the final probabilities of `trajectories` noisy runs.
fn average_probabilities(circ: &Circuit, noise: &NoiseModel, trajectories: usize) -> Vec<f64> {
    let n = circ.n_qubits();
    let mut rng = StdRng::seed_from_u64(5);
    let mut total = vec![0.0; 1 << n];
    for _ in 0..trajectories {
        let mut psi = Statevector::zero(n);
        psi.run_noisy(circ, noise, &mut rng).unwrap();
        assert!((psi.norm_sqr() - 1.0).abs() < 1e-10);
        for (t, a) in total.iter_mut().zip(psi.amplitudes()) {
            *t += a.norm_sqr() / trajectories as f64;
        }
    }
    total
}

#[test]
fn trajectories_average_to_the_density_matrix() {
    // A Pauli mixture (sampled up front), a damping channel (sampled from
    // the state), and both.
    let models = [
        NoiseModel {
            one_qubit: Some(Channel::depolarizing(0.05, 1).unwrap()),
            two_qubit: Some(Channel::depolarizing(0.1, 2).unwrap()),
            ..Default::default()
        },
        NoiseModel {
            one_qubit: Some(Channel::amplitude_damping(0.1).unwrap()),
            ..Default::default()
        },
        NoiseModel {
            one_qubit: Some(Channel::phase_damping(0.2).unwrap()),
            two_qubit: Some(Channel::depolarizing(0.08, 2).unwrap()),
            ..Default::default()
        },
    ];
    let circ = layered(4);
    for noise in &models {
        let mut rho = DensityMatrix::zero(4);
        rho.run_noisy(&circ, noise).unwrap();
        let got = average_probabilities(&circ, noise, 4000);
        for (i, (g, w)) in got.iter().zip(rho.probabilities()).enumerate() {
            // Each average has standard error below 0.008.
            assert!((g - w).abs() < 0.025, "{noise:?}: P({i}) {g} vs {w}");
        }
    }
}

#[test]
fn noiseless_trajectories_are_exact() {
    let circ = layered(5);
    let mut psi = Statevector::zero(5);
    psi.run_noisy(&circ, &NoiseModel::default(), &mut StdRng::seed_from_u64(1))
        .unwrap();
    let want = Statevector::from_circuit(&circ);
    for (a, b) in psi.amplitudes().iter().zip(want.amplitudes()) {
        assert!((a - b).norm() < 1e-12);
    }
}

#[test]
fn readout_error_flips_recorded_bits() {
    let mut circ = Circuit::with_clbits(2, 2);
    circ.x(0).measure(0, 0).measure(1, 1);
    let noise = NoiseModel {
        readout: Some([0.1, 0.25]),
        ..Default::default()
    };
    let shots = 20_000;
    let counts = Statevector::zero(2)
        .sample_noisy(&circ, &noise, shots, &mut StdRng::seed_from_u64(2))
        .unwrap();
    let freq = |bits: &str| *counts.get(bits).unwrap_or(&0) as f64 / shots as f64;
    // Qubit 0 is 1 (read 0 with 0.25), qubit 1 is 0 (read 1 with 0.1).
    for (bits, want) in [
        ("01", 0.75 * 0.9),
        ("00", 0.25 * 0.9),
        ("11", 0.75 * 0.1),
        ("10", 0.025),
    ] {
        assert!(
            (freq(bits) - want).abs() < 0.015,
            "{bits}: {} vs {want}",
            freq(bits)
        );
    }
    // Probabilities outside [0, 1] are refused.
    let bad = NoiseModel {
        readout: Some([0.0, 1.5]),
        ..Default::default()
    };
    assert!(
        Statevector::zero(2)
            .sample_noisy(&circ, &bad, 1, &mut StdRng::seed_from_u64(0))
            .is_err()
    );
}

#[test]
fn noise_follows_classical_control() {
    // Bit-flip noise on the X gate inside a branch: the branch's outcome
    // reads 1 with probability 1 − p.
    let p = 0.2;
    let mut circ = Circuit::with_clbits(2, 2);
    circ.x(0).measure(0, 0);
    let mut then = Circuit::with_clbits(2, 2);
    then.x(1);
    circ.if_test(ketrs::Expr::Bit(0), then, None);
    circ.measure(1, 1);
    let noise = NoiseModel {
        one_qubit: Some(Channel::bit_flip(p).unwrap()),
        ..Default::default()
    };
    let shots = 20_000;
    let counts = Statevector::zero(2)
        .sample_noisy(&circ, &noise, shots, &mut StdRng::seed_from_u64(3))
        .unwrap();
    let freq = |bits: &str| *counts.get(bits).unwrap_or(&0) as f64 / shots as f64;
    // First flip lands with 1 − p; if so, the second with 1 − p.
    let want = [
        ("11", (1.0 - p) * (1.0 - p)),
        ("01", (1.0 - p) * p),
        ("00", p),
    ];
    for (bits, w) in want {
        assert!(
            (freq(bits) - w).abs() < 0.015,
            "{bits}: {} vs {w}",
            freq(bits)
        );
    }
    // Same dynamic noisy circuit on DensityMatrix::sample_noisy.
    let dm_counts = DensityMatrix::zero(2)
        .sample_noisy(&circ, &noise, shots, &mut StdRng::seed_from_u64(4))
        .unwrap();
    for (bits, w) in want {
        let got = *dm_counts.get(bits).unwrap_or(&0) as f64 / shots as f64;
        assert!((got - w).abs() < 0.015, "DM {bits}: {got} vs {w}");
    }
}

#[test]
fn mps_and_gpu_noisy_trajectories_match_density_matrix() {
    let mut circ = Circuit::with_clbits(2, 2);
    circ.ry(0.9, 0)
        .cx(0, 1)
        .ry(0.5, 1)
        .measure(0, 0)
        .measure(1, 1);

    let noise = NoiseModel {
        one_qubit: Some(Channel::amplitude_damping(0.18).unwrap()),
        two_qubit: Some(Channel::depolarizing(0.12, 2).unwrap()),
        ..Default::default()
    };

    let mut pure_circ = Circuit::new(2);
    pure_circ.ry(0.9, 0).cx(0, 1).ry(0.5, 1);
    let mut rho = DensityMatrix::zero(2);
    rho.run_noisy(&pure_circ, &noise).unwrap();
    let want = rho.probabilities();

    let shots = 1500;
    let mps_counts = ketrs::Mps::zero(2, ketrs::MpsOptions::default())
        .sample_noisy(&circ, &noise, shots, &mut StdRng::seed_from_u64(11))
        .unwrap();
    for (idx, &w) in want.iter().enumerate() {
        let key = format!("{idx:02b}");
        let got = *mps_counts.get(&key).unwrap_or(&0) as f64 / shots as f64;
        assert!(
            (got - w).abs() < 0.045,
            "MPS noisy P({key}) = {got:.4} vs {w:.4}"
        );
    }

    let dm_counts = DensityMatrix::zero(2)
        .sample_noisy(&circ, &noise, shots, &mut StdRng::seed_from_u64(12))
        .unwrap();
    for (idx, &w) in want.iter().enumerate() {
        let key = format!("{idx:02b}");
        let got = *dm_counts.get(&key).unwrap_or(&0) as f64 / shots as f64;
        assert!(
            (got - w).abs() < 0.045,
            "DM noisy P({key}) = {got:.4} vs {w:.4}"
        );
    }

    #[cfg(feature = "gpu")]
    if let Ok(ctx) = ketrs::GpuContext::new()
        && let Ok(gpu) = ketrs::gpu::GpuStatevector::zero_with_precision(
            &ctx,
            2,
            ketrs::gpu::GpuPrecision::Single,
        )
    {
        let gpu_counts = gpu
            .sample_noisy(&circ, &noise, shots, &mut StdRng::seed_from_u64(13))
            .unwrap();
        for (idx, &w) in want.iter().enumerate() {
            let key = format!("{idx:02b}");
            let got = *gpu_counts.get(&key).unwrap_or(&0) as f64 / shots as f64;
            assert!(
                (got - w).abs() < 0.045,
                "GPU noisy P({key}) = {got:.4} vs {w:.4}"
            );
        }
    }
}

#[test]
fn wide_clbits_over_64_across_engines() {
    // 70-round repeated measurement on 2 qubits (n_clbits = 70 > 64).
    let rounds = 70;
    let mut circ = Circuit::with_clbits(2, rounds);
    for r in 0..rounds {
        circ.reset(0).x(0).measure(0, r);
    }
    let all_ones = "1".repeat(rounds);

    let sv_counts = Statevector::zero(2)
        .sample_circuit(&circ, 8, &mut StdRng::seed_from_u64(1))
        .unwrap();
    assert_eq!(sv_counts.get(&all_ones), Some(&8));

    let dm_counts = DensityMatrix::zero(2)
        .sample_circuit(&circ, 8, &mut StdRng::seed_from_u64(7))
        .unwrap();
    assert_eq!(dm_counts.get(&all_ones), Some(&8));

    let mps_counts = ketrs::Mps::zero(2, ketrs::MpsOptions::default())
        .sample_circuit(&circ, 8, &mut StdRng::seed_from_u64(2))
        .unwrap();
    assert_eq!(mps_counts.get(&all_ones), Some(&8));

    let stab_counts = ketrs::StabilizerState::zero(2)
        .sample_circuit(&circ, 32, &mut StdRng::seed_from_u64(3))
        .unwrap();
    assert_eq!(stab_counts.get(&all_ones), Some(&32));

    // 100-qubit GHZ on StabilizerState & Mps with all 100 qubits sampled (>64q).
    let n = 100;
    let mut ghz = Circuit::with_clbits(n, n);
    ghz.h(0);
    for q in 0..n - 1 {
        ghz.cx(q, q + 1);
    }
    let mut ghz_mps = ketrs::Mps::from_circuit(&ghz, ketrs::MpsOptions::default()).unwrap();
    let mps_wide = ghz_mps.sample_counts(64, &mut StdRng::seed_from_u64(8));
    assert_eq!(mps_wide.values().sum::<usize>(), 64);
    assert!(
        mps_wide
            .keys()
            .all(|k| k.len() == n && (k.chars().all(|c| c == '0') || k.chars().all(|c| c == '1')))
    );

    let stab_wide = ketrs::StabilizerState::from_circuit(&ghz)
        .unwrap()
        .sample_counts(256, &mut StdRng::seed_from_u64(9))
        .unwrap();
    assert_eq!(stab_wide.values().sum::<usize>(), 256);
    assert!(
        stab_wide
            .keys()
            .all(|k| k.len() == n && (k.chars().all(|c| c == '0') || k.chars().all(|c| c == '1')))
    );

    ghz.measure_all();
    let ghz_counts = ketrs::StabilizerState::zero(n)
        .sample_circuit(&ghz, 512, &mut StdRng::seed_from_u64(4))
        .unwrap();
    assert_eq!(ghz_counts.values().sum::<usize>(), 512);
    for key in ghz_counts.keys() {
        assert_eq!(key.len(), n);
        assert!(key.chars().all(|c| c == '0') || key.chars().all(|c| c == '1'));
    }

    let noise = NoiseModel {
        readout: Some([0.05, 0.05]),
        ..Default::default()
    };
    let noisy_counts = ketrs::StabilizerState::zero(n)
        .sample_noisy(&ghz, &noise, 512, &mut StdRng::seed_from_u64(5))
        .unwrap();
    assert_eq!(noisy_counts.values().sum::<usize>(), 512);
    assert!(noisy_counts.keys().all(|k| k.len() == n));

    #[cfg(feature = "gpu")]
    if let Ok(ctx) = ketrs::GpuContext::new()
        && let Ok(gpu) = ketrs::gpu::GpuStatevector::zero_with_precision(
            &ctx,
            2,
            ketrs::gpu::GpuPrecision::Single,
        )
    {
        let gpu_counts = gpu
            .sample_circuit(&circ, 8, &mut StdRng::seed_from_u64(6))
            .unwrap();
        assert_eq!(gpu_counts.get(&all_ones), Some(&8));
    }
}
