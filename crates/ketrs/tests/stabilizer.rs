//! Tests for [`StabilizerState`] cross-checked against [`Statevector`] and
//! [`DensityMatrix`], plus large-qubit scaling and Pauli-frame noisy sampling.

use ketrs::{
    Channel, Circuit, DensityMatrix, Gate, NoiseModel, Pauli, PauliString, PauliSum,
    StabilizerState, Statevector,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::f64::consts::{FRAC_PI_2, PI};

fn random_clifford_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut c = Circuit::new(n);
    for _ in 0..depth {
        for q in 0..n {
            match rng.random_range(0..12) {
                0 => {
                    c.h(q);
                }
                1 => {
                    c.s(q);
                }
                2 => {
                    c.sdg(q);
                }
                3 => {
                    c.x(q);
                }
                4 => {
                    c.y(q);
                }
                5 => {
                    c.z(q);
                }
                6 => {
                    c.rx(FRAC_PI_2, q);
                }
                7 => {
                    c.rx(-FRAC_PI_2, q);
                }
                8 => {
                    c.ry(FRAC_PI_2, q);
                }
                9 => {
                    c.ry(-FRAC_PI_2, q);
                }
                10 => {
                    c.rz(FRAC_PI_2, q);
                }
                _ => {
                    c.p(PI, q);
                }
            }
        }
        if n >= 2 {
            let a = rng.random_range(0..n);
            let mut b = rng.random_range(0..n - 1);
            if b >= a {
                b += 1;
            }
            match rng.random_range(0..6) {
                0 => {
                    c.cx(a, b);
                }
                1 => {
                    c.cz(a, b);
                }
                2 => {
                    c.cy(a, b);
                }
                3 => {
                    c.swap(a, b);
                }
                4 => {
                    c.rzz(FRAC_PI_2, a, b);
                }
                _ => {
                    c.rxx(-FRAC_PI_2, a, b);
                }
            }
        }
    }
    c
}

#[test]
fn random_clifford_circuits_match_statevector_exactly() {
    for n in [1, 2, 4, 6] {
        for seed in 0..8 {
            let circ = random_clifford_circuit(n, 8, seed * 17 + n as u64);
            let sv = Statevector::from_circuit(&circ);
            let stab = StabilizerState::from_circuit(&circ).unwrap();

            // Check probabilities and to_statevector fidelity == 1.0 (up to global phase).
            let stab_sv = stab.to_statevector().unwrap();
            let overlap: ketrs::Complex64 = sv
                .amplitudes()
                .iter()
                .zip(stab_sv.amplitudes())
                .map(|(a, b)| a.conj() * b)
                .sum();
            assert!(
                (overlap.norm() - 1.0).abs() < 1e-11,
                "n={n} seed={seed}: fidelity = {}",
                overlap.norm()
            );

            // Check single-qubit probabilities and random Pauli string expectations.
            for q in 0..n {
                let p_sv = sv.probability_one(q).unwrap();
                let p_st = stab.probability_one(q).unwrap();
                assert!(
                    (p_sv - p_st).abs() < 1e-11,
                    "n={n} seed={seed} q={q}: p_sv={p_sv} vs p_st={p_st}"
                );
            }

            let mut rng = StdRng::seed_from_u64(1000 + seed);
            let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
            let mut sum = PauliSum::new();
            for _ in 0..10 {
                let ops: Vec<(usize, Pauli)> = (0..n)
                    .map(|q| (q, paulis[rng.random_range(0..4)]))
                    .collect();
                let ps = PauliString::new(ops).unwrap();
                let mut single = PauliSum::new();
                single.add(1.0, ps.clone());
                let e_sv = sv.expectation(&single).unwrap();
                let e_st = stab.expectation_pauli(&ps).unwrap();
                assert!(
                    (e_sv - e_st).abs() < 1e-11,
                    "n={n} seed={seed} ps={ps:?}: e_sv={e_sv} vs e_st={e_st}"
                );
                sum.add(rng.random_range(-1.0..1.0), ps);
            }
            assert!(
                (sv.expectation(&sum).unwrap() - stab.expectation(&sum).unwrap()).abs() < 1e-10
            );
        }
    }
}

#[test]
fn non_clifford_and_non_pauli_noise_rejected() {
    let mut c_t = Circuit::new(1);
    c_t.t(0);
    assert!(StabilizerState::from_circuit(&c_t).is_err());

    let mut c_rx = Circuit::new(1);
    c_rx.rx(0.3, 0);
    assert!(StabilizerState::from_circuit(&c_rx).is_err());

    let mut c_ccx = Circuit::new(3);
    c_ccx.ccx(0, 1, 2);
    assert!(StabilizerState::from_circuit(&c_ccx).is_err());

    // Non-unitary hyperbolic matrix cosh(t)I + sinh(t)Y preserves X and Z under
    // U P U†, so must be explicitly rejected by unitarity validation.
    let mut c_hyp = Circuit::new(1);
    c_hyp.unitary(
        [
            [
                ketrs::Complex64::new(1.25, 0.0),
                ketrs::Complex64::new(0.0, -0.75),
            ],
            [
                ketrs::Complex64::new(0.0, 0.75),
                ketrs::Complex64::new(1.25, 0.0),
            ],
        ],
        0,
    );
    assert!(StabilizerState::from_circuit(&c_hyp).is_err());

    // Non-Pauli channel (amplitude damping) rejected on StabilizerState.
    let mut c = Circuit::with_clbits(1, 1);
    c.h(0).measure(0, 0);
    let noise = NoiseModel {
        one_qubit: Some(Channel::amplitude_damping(0.1).unwrap()),
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(0);
    assert!(
        StabilizerState::zero(1)
            .sample_noisy(&c, &noise, 100, &mut rng)
            .is_err()
    );
}

#[test]
fn noisy_pauli_frame_matches_density_matrix() {
    // 3-qubit circuit with entanglement, mid-circuit reset, and terminal measurements.
    let mut circ = Circuit::with_clbits(3, 3);
    circ.h(0)
        .cx(0, 1)
        .s(1)
        .cz(1, 2)
        .h(2)
        .rzz(FRAC_PI_2, 0, 2)
        .measure_all();

    let noise = NoiseModel {
        one_qubit: Some(Channel::depolarizing(0.05, 1).unwrap()),
        two_qubit: Some(Channel::depolarizing(0.10, 2).unwrap()),
        readout: Some([0.04, 0.06]),
    };

    let mut unit_part = Circuit::new(3);
    unit_part
        .h(0)
        .cx(0, 1)
        .s(1)
        .cz(1, 2)
        .h(2)
        .rzz(FRAC_PI_2, 0, 2);
    let mut dm = DensityMatrix::zero(3);
    dm.run_noisy(&unit_part, &noise).unwrap();
    let raw_probs = dm.probabilities();
    // Apply asymmetric readout confusion matrix [p01, p10] to each qubit.
    let [p01, p10] = noise.readout.unwrap();
    let mut exact_probs = [0.0; 8];
    for (true_state, &p_state) in raw_probs.iter().enumerate() {
        for (obs, slot) in exact_probs.iter_mut().enumerate() {
            let mut prob = p_state;
            for q in 0..3 {
                let t = (true_state >> q) & 1;
                let o = (obs >> q) & 1;
                prob *= match (t, o) {
                    (0, 0) => 1.0 - p01,
                    (0, 1) => p01,
                    (1, 0) => p10,
                    (1, 1) => 1.0 - p10,
                    _ => unreachable!(),
                };
            }
            *slot += prob;
        }
    }

    let shots = 40_000;
    let mut rng = StdRng::seed_from_u64(42);
    let counts = StabilizerState::zero(3)
        .sample_noisy(&circ, &noise, shots, &mut rng)
        .unwrap();

    for (state_idx, &want) in exact_probs.iter().enumerate() {
        let key = format!("{state_idx:03b}");
        let got = *counts.get(&key).unwrap_or(&0) as f64 / shots as f64;
        let se = (want * (1.0 - want) / shots as f64).sqrt().max(1e-3);
        assert!(
            (got - want).abs() < 4.5 * se,
            "state {key}: got={got:.4}, want={want:.4}, se={se:.4}"
        );
    }
}

#[test]
fn mid_circuit_reset_and_dynamic_teleportation() {
    // Bell pair + Reset(0) collapses qubit 1 to maximally mixed (50/50) while q0 is |0⟩.
    let mut reset_circ = Circuit::with_clbits(2, 2);
    reset_circ
        .h(0)
        .cx(0, 1)
        .reset(0)
        .measure(0, 0)
        .measure(1, 1);
    let mut rng = StdRng::seed_from_u64(7);
    let counts = StabilizerState::zero(2)
        .sample_circuit(&reset_circ, 4000, &mut rng)
        .unwrap();
    // bit 0 must always be 0; bit 1 is ~50/50 (keys "00" and "10").
    assert_eq!(*counts.get("01").unwrap_or(&0), 0);
    assert_eq!(*counts.get("11").unwrap_or(&0), 0);
    let c00 = *counts.get("00").unwrap_or(&0);
    let c10 = *counts.get("10").unwrap_or(&0);
    assert_eq!(c00 + c10, 4000);
    assert!((c00 as f64 - 2000.0).abs() < 150.0);

    // Clifford teleportation of |1⟩ with dynamic if_test corrections.
    let mut tele = Circuit::with_clbits(3, 3);
    tele.x(0)
        .h(1)
        .cx(1, 2)
        .cx(0, 1)
        .h(0)
        .measure(0, 0)
        .measure(1, 1);
    let mut fix_x = Circuit::with_clbits(3, 3);
    fix_x.x(2);
    let mut fix_z = Circuit::with_clbits(3, 3);
    fix_z.z(2);
    tele.if_test(
        ketrs::Condition {
            clbits: vec![1],
            value: 1,
        },
        fix_x,
        None,
    );
    tele.if_test(
        ketrs::Condition {
            clbits: vec![0],
            value: 1,
        },
        fix_z,
        None,
    );
    tele.measure(2, 2);

    let counts = StabilizerState::zero(3)
        .sample_circuit(&tele, 1000, &mut rng)
        .unwrap();
    let total_ones: usize = counts
        .iter()
        .filter(|(bits, _)| bits.starts_with('1'))
        .map(|(_, &c)| c)
        .sum();
    assert_eq!(total_ones, 1000, "teleported |1⟩ must always read 1");
}

#[test]
fn large_1000_qubit_ghz_stabilizer_scales_cleanly() {
    let n = 1000;
    let ghz = ketrs::library::ghz(n);
    let stab = StabilizerState::from_circuit(&ghz).unwrap();
    assert_eq!(stab.probability_one(0).unwrap(), 0.5);
    assert_eq!(stab.probability_one(n - 1).unwrap(), 0.5);

    // Z_0 Z_{n-1} = +1, X_0 X_1 ... X_{n-1} = +1, Z_0 = 0.
    let zz = PauliString::new([(0, Pauli::Z), (n - 1, Pauli::Z)]).unwrap();
    let all_x = PauliString::new((0..n).map(|q| (q, Pauli::X))).unwrap();
    let z0 = PauliString::new([(0, Pauli::Z)]).unwrap();
    assert_eq!(stab.expectation_pauli(&zz).unwrap(), 1.0);
    assert_eq!(stab.expectation_pauli(&all_x).unwrap(), 1.0);
    assert_eq!(stab.expectation_pauli(&z0).unwrap(), 0.0);

    // Measuring qubit 0 collapses all 1000 qubits to match qubit 0.
    let mut stab2 = stab.clone();
    let mut rng = StdRng::seed_from_u64(123);
    let outcome = stab2.measure(0, &mut rng).unwrap();
    let expected_z = if outcome { -1.0 } else { 1.0 };
    assert_eq!(
        stab2
            .expectation_pauli(&PauliString::new([(n - 1, Pauli::Z)]).unwrap())
            .unwrap(),
        expected_z
    );

    // Unitary gate recognition: Gate::U(π/2, 0, π) == H, and random-phase Unitary + Y PauliRotation.
    let mut u_circ = Circuit::new(3);
    u_circ.gate(
        Gate::U {
            theta: FRAC_PI_2,
            phi: 0.0,
            lambda: PI,
        },
        0,
    );
    let phase = ketrs::Complex64::cis(0.73);
    let phased_s = Gate::S.matrix().map(|row| row.map(|v| v * phase));
    u_circ.unitary(phased_s, 0);
    let xy_z = PauliString::new([(0, Pauli::X), (1, Pauli::Y), (2, Pauli::Z)]).unwrap();
    u_circ.pauli_rotation(FRAC_PI_2, xy_z);
    let st_u = StabilizerState::from_circuit(&u_circ).unwrap();
    let sv_u = Statevector::from_circuit(&u_circ);
    let overlap: ketrs::Complex64 = sv_u
        .amplitudes()
        .iter()
        .zip(st_u.to_statevector().unwrap().amplitudes())
        .map(|(a, b)| a.conj() * b)
        .sum();
    assert!((overlap.norm() - 1.0).abs() < 1e-11);

    // Static circuit with Clifford gates AFTER mid-circuit measure and reset (exercises old_s_p propagation).
    let mut mid = Circuit::with_clbits(2, 2);
    mid.h(0)
        .cx(0, 1)
        .measure(0, 0)
        .h(0)
        .cx(0, 1)
        .reset(0)
        .h(1)
        .measure(1, 1);
    let mut r1 = StdRng::seed_from_u64(99);
    let mut r2 = StdRng::seed_from_u64(101);
    let c_stab = StabilizerState::zero(2)
        .sample_circuit(&mid, 20_000, &mut r1)
        .unwrap();
    let c_sv = Statevector::zero(2)
        .sample_circuit(&mid, 20_000, &mut r2)
        .unwrap();
    for bits in 0..4u64 {
        let key = format!("{bits:02b}");
        let p_stab = *c_stab.get(&key).unwrap_or(&0) as f64 / 20_000.0;
        let p_sv = *c_sv.get(&key).unwrap_or(&0) as f64 / 20_000.0;
        assert!(
            (p_stab - p_sv).abs() < 0.025,
            "mid-circuit bits={key}: stab={p_stab:.4} vs sv={p_sv:.4}"
        );
    }
}
