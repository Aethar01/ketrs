//! Integration tests for automatic compressed repeat subroutines,
//! fault-tolerant resource estimation, and `Basis::CliffordT` synthesis.

use ketrs::{
    Basis, Channel, Circuit, DensityMatrix, Expr, Gate, Instruction, Mps, MpsOptions, NoiseModel,
    Operation, OptimizationLevel, OptimizeOptions, Pauli, PauliString, PauliSum, PeriodicMps,
    QuditStatevector, SectorBasis, SectorStatevector, StabilizerState, Statevector,
};
use num_complex::Complex64 as C64;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::time::Instant;

fn assert_states_close(a: &[C64], b: &[C64], tol: f64) {
    assert_eq!(a.len(), b.len());
    let max_diff = a
        .iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff <= tol,
        "statevector mismatch: max |a - b| = {max_diff:.3e} > tol {tol:.3e}"
    );
}

fn assert_only_clifford_t(circuit: &Circuit) {
    for op in circuit.ops() {
        match op {
            Operation::Gate { gate, .. } => assert!(
                matches!(
                    gate,
                    Gate::H
                        | Gate::S
                        | Gate::Sdg
                        | Gate::T
                        | Gate::Tdg
                        | Gate::X
                        | Gate::Y
                        | Gate::Z
                ),
                "unexpected 1Q gate in Clifford+T output: {gate:?}"
            ),
            Operation::Controlled { gate: Gate::X, .. } => {}
            Operation::Repeat { body, .. } => assert_only_clifford_t(body),
            other => panic!("unexpected operation in Clifford+T output: {other:?}"),
        }
    }
}

#[test]
fn repeat_execution_parity_across_backends_and_transforms() {
    // Non-Clifford circuit with global phase, parameters, inverse, control, and nesting.
    let mut step = Circuit::new(3);
    let a = step.parameter();
    let b = step.parameter();
    step.rx(a, 0)
        .ry(b, 1)
        .cx(0, 1)
        .rzz(a - b * 0.5, 1, 2)
        .rz(0.37, 2);
    step.set_global_phase(0.19);

    let rep = step.repeat(7).unwrap();
    assert_eq!(rep.len(), 1, "repeat(7) should stay O(1) compressed");

    // Nested repeat: (step^3)^4 == step^12
    let nested = step.repeat(3).unwrap().repeat(4).unwrap();
    let mut flat12 = Circuit::new(3);
    let fa = flat12.parameter();
    let fb = flat12.parameter();
    for _ in 0..12 {
        flat12
            .rx(fa, 0)
            .ry(fb, 1)
            .cx(0, 1)
            .rzz(fa - fb * 0.5, 1, 2)
            .rz(0.37, 2);
        let gp = flat12.global_phase() + 0.19;
        flat12.set_global_phase(gp);
    }

    let vals = [0.41, -0.73];
    let bound_nested = nested.bind(&vals).unwrap();
    let bound_flat = flat12.bind(&vals).unwrap();

    // Statevector parity (exact amplitudes including global phase).
    let sv_nested = Statevector::from_circuit(&bound_nested);
    let sv_flat = Statevector::from_circuit(&bound_flat);
    assert_states_close(sv_nested.amplitudes(), sv_flat.amplitudes(), 1e-12);

    // MPS parity.
    let mps_nested = Mps::from_circuit(&bound_nested, MpsOptions::default()).unwrap();
    let mps_flat = Mps::from_circuit(&bound_flat, MpsOptions::default()).unwrap();
    assert_states_close(
        &mps_nested.to_amplitudes(),
        &mps_flat.to_amplitudes(),
        1e-12,
    );

    // DensityMatrix parity (noiseless and noisy).
    let dm_nested = DensityMatrix::from_circuit(&bound_nested).unwrap();
    let dm_flat = DensityMatrix::from_circuit(&bound_flat).unwrap();
    assert_states_close(&dm_nested.to_matrix(), &dm_flat.to_matrix(), 1e-12);

    let noise = NoiseModel {
        one_qubit: Some(Channel::depolarizing(0.02, 1).unwrap()),
        ..Default::default()
    };
    let dmn_nested = DensityMatrix::from_noisy_circuit(&bound_nested, &noise).unwrap();
    let dmn_flat = DensityMatrix::from_noisy_circuit(&bound_flat, &noise).unwrap();
    assert_states_close(&dmn_nested.to_matrix(), &dmn_flat.to_matrix(), 1e-12);

    // QuditStatevector parity.
    let qsv_nested = QuditStatevector::from_circuit(&bound_nested).unwrap();
    let qsv_flat = QuditStatevector::from_circuit(&bound_flat).unwrap();
    assert_states_close(&qsv_nested.amplitudes(), &qsv_flat.amplitudes(), 1e-12);

    // Inverse & control parity.
    let mut inv_test = bound_nested.clone();
    inv_test.extend(&bound_nested.inverse()).unwrap();
    let sv_id = Statevector::from_circuit(&inv_test);
    assert!((sv_id.amplitudes()[0] - C64::new(1.0, 0.0)).norm() < 1e-12);

    // Controlled repeat stays compressed and matches flat controlled circuit.
    let mut u = Circuit::new(3);
    u.ry(0.5, 1).cx(1, 2).rz(0.3, 2);
    let cu_rep = u.repeat(5).unwrap().control(&[0]).unwrap();
    assert_eq!(cu_rep.len(), 1, "control() should preserve Repeat in O(1)");
    let cu_flat = u
        .repeat(5)
        .unwrap()
        .flatten()
        .unwrap()
        .control(&[0])
        .unwrap();
    let mut prep_rep = Circuit::new(3);
    prep_rep.h(0).extend(&cu_rep).unwrap();
    let mut prep_flat = Circuit::new(3);
    prep_flat.h(0).extend(&cu_flat).unwrap();
    assert_states_close(
        Statevector::from_circuit(&prep_rep).amplitudes(),
        Statevector::from_circuit(&prep_flat).amplitudes(),
        1e-12,
    );

    // Adjoint gradient parity on Statevector and parameter-shift on MPS.
    let mut obs = PauliSum::new();
    obs.add(
        1.0,
        PauliString::new([(0, Pauli::Z), (2, Pauli::Z)]).unwrap(),
    );
    obs.add(0.4, PauliString::new([(1, Pauli::X)]).unwrap());

    let sv0 = Statevector::zero(3);
    let (v_rep, g_rep) = sv0.expectation_gradient(&nested, &vals, &obs).unwrap();
    let (v_flat, g_flat) = sv0.expectation_gradient(&flat12, &vals, &obs).unwrap();
    assert!((v_rep - v_flat).abs() < 1e-12);
    for (a, b) in g_rep.iter().zip(&g_flat) {
        assert!((a - b).abs() < 1e-11, "grad mismatch: {a} vs {b}");
    }

    let mps0 = Mps::zero(3, MpsOptions::default());
    let (mv_rep, mg_rep) = mps0.expectation_gradient(&nested, &vals, &obs).unwrap();
    assert!((mv_rep - v_flat).abs() < 1e-11);
    for (a, b) in mg_rep.iter().zip(&g_flat) {
        assert!((a - b).abs() < 1e-10, "mps grad mismatch: {a} vs {b}");
    }

    // StabilizerState parity on repeated Clifford circuit + Pauli-frame sampler.
    let mut clif = Circuit::with_clbits(3, 3);
    clif.h(0).s(0).cx(0, 1).cz(1, 2).h(2);
    let clif_rep = clif.repeat(9).unwrap();
    let mut stab_rep = StabilizerState::zero(3);
    stab_rep.run(&clif_rep).unwrap();
    let mut stab_flat = StabilizerState::zero(3);
    stab_flat.run(&clif_rep.flatten().unwrap()).unwrap();
    assert_states_close(
        stab_rep.to_statevector().unwrap().amplitudes(),
        stab_flat.to_statevector().unwrap().amplitudes(),
        1e-12,
    );
    let mut clif_meas = clif_rep.clone();
    clif_meas.measure_all();
    let mut rng = StdRng::seed_from_u64(42);
    let counts = StabilizerState::zero(3)
        .sample_noisy(&clif_meas, &noise, 1024, &mut rng)
        .unwrap();
    assert_eq!(counts.values().sum::<usize>(), 1024);

    // OpenQASM 3 export emits a `for uint` loop for compressed repeats.
    let qasm = bound_nested.to_qasm().unwrap();
    assert!(
        qasm.contains("for uint"),
        "expected QASM loop for repeat:\n{qasm}"
    );
}

#[test]
fn million_gate_qpe_and_trotter_estimate_in_milliseconds() {
    let t0 = Instant::now();

    // 1. 100,000-step Trotter circuit via automatic pauli_evolution repeat compression.
    let mut ham = PauliSum::new();
    for i in 0..8 {
        ham.add(
            0.5,
            PauliString::new([(i, Pauli::Z), ((i + 1) % 8, Pauli::Z)]).unwrap(),
        );
        ham.add(0.3, PauliString::new([(i, Pauli::X)]).unwrap());
    }
    let mut trotter = Circuit::new(8);
    trotter.pauli_evolution(&ham, 10.0, 100_000, 1).unwrap();
    assert_eq!(
        trotter.len(),
        1,
        "100k-step Trotter should stay compressed as 1 Repeat op"
    );
    let est_trotter = trotter.estimate_resources(1e-10).unwrap();
    assert_eq!(est_trotter.logical_qubits, 8);
    assert_eq!(est_trotter.rotation_count, 16 * 100_000);
    assert_eq!(est_trotter.total_gates, 16 * 100_000);
    assert!(est_trotter.t_count > 16 * 100_000 * 100);

    // 2. QPE with controlled U^(2^k) up to k = 20 (>1 million repeats of a Toffoli block!).
    let mut u = Circuit::new(24);
    u.h(20).ccx(20, 21, 22).rz(0.123, 23).cx(22, 23);
    let mut qpe = Circuit::new(24);
    for k in 0..20 {
        qpe.h(k);
        let power = u.repeat(1u64 << k).unwrap().control(&[k]).unwrap();
        qpe.extend(&power).unwrap();
    }
    let est_qpe = qpe.estimate_resources(1e-10).unwrap();
    let total_reps: u64 = (1u64 << 20) - 1;
    assert_eq!(est_qpe.logical_qubits, 24);
    assert!(
        est_qpe.toffoli_count >= total_reps,
        "expected >= {total_reps} Toffolis, got {}",
        est_qpe.toffoli_count
    );
    assert_eq!(est_qpe.total_gates, 20 + 4 * total_reps);

    let elapsed = t0.elapsed();
    assert!(
        elapsed.as_millis() < 500,
        "million-gate QPE + 100k Trotter build + estimate took {elapsed:?}"
    );
}

#[test]
fn estimate_resources_exact_costs_and_control_flow() {
    // Pure Clifford has 0 T-count and 0 T-depth.
    let mut clif = Circuit::new(3);
    clif.h(0).s(1).cx(0, 1).cz(1, 2).swap(0, 2);
    let ec = clif.estimate_resources(1e-10).unwrap();
    assert_eq!(ec.t_count, 0);
    assert_eq!(ec.t_depth, 0);
    assert_eq!(ec.toffoli_count, 0);
    assert_eq!(ec.rotation_count, 0);

    // Exact Toffoli = 1 Toffoli, 7 T, T-depth 3.
    let mut tof = Circuit::new(3);
    tof.ccx(0, 1, 2);
    let et = tof.estimate_resources(1e-10).unwrap();
    assert_eq!(et.toffoli_count, 1);
    assert_eq!(et.t_count, 7);
    assert_eq!(et.t_depth, 3);

    // Parallel T gates on distinct qubits have T-depth 1, T-count 3.
    let mut par_t = Circuit::new(3);
    par_t.t(0).tdg(1).rz(FRAC_PI_4, 2);
    let ep = par_t.estimate_resources(1e-10).unwrap();
    assert_eq!(ep.t_count, 3);
    assert_eq!(ep.t_depth, 1);
    assert_eq!(ep.rotation_count, 0);

    // Unbound parametric rotation counts as a continuous rotation even though placeholder angle is 0.
    let mut param_c = Circuit::new(2);
    let p = param_c.parameter();
    param_c.rz(p, 0).rx(p * 2.0, 1);
    let eparam = param_c.estimate_resources(1e-10).unwrap();
    assert_eq!(eparam.rotation_count, 2);
    assert!(eparam.t_count > 0);
    assert_eq!(eparam.t_depth, eparam.t_count / 2);

    // Control flow: IfElse takes worst-case branch, measures & resets counted.
    let mut dyn_c = Circuit::with_clbits(2, 1);
    dyn_c.h(0);
    dyn_c
        .push_instruction(Instruction::Measure { qubit: 0, clbit: 0 })
        .unwrap();
    let mut branch_a = Circuit::with_clbits(2, 1);
    branch_a.t(1);
    let mut branch_b = Circuit::with_clbits(2, 1);
    branch_b.t(1).h(1).t(1).h(1).t(1);
    dyn_c
        .push_instruction(Instruction::IfElse {
            condition: Expr::Bit(0),
            then: Box::new(branch_a),
            otherwise: Box::new(branch_b),
        })
        .unwrap();
    dyn_c
        .push_instruction(Instruction::Reset { qubit: 0 })
        .unwrap();
    let edyn = dyn_c.estimate_resources(1e-10).unwrap();
    assert_eq!(edyn.measurement_count, 1);
    assert_eq!(edyn.reset_count, 1);
    assert_eq!(edyn.t_count, 3);
    assert_eq!(edyn.t_depth, 3);

    // Invalid eps rejected.
    assert!(tof.estimate_resources(0.0).is_err());
    assert!(tof.estimate_resources(1.0).is_err());
    assert!(tof.estimate_resources(f64::NAN).is_err());
}

#[test]
fn clifford_t_exact_toffoli_fredkin_and_exact_angles() {
    let opts = OptimizeOptions {
        level: OptimizationLevel::Level2,
        basis: Basis::CliffordT { eps: 1e-6 },
        ..Default::default()
    };

    // Exact 7-T Toffoli.
    let mut tof = Circuit::new(3);
    tof.h(0).h(1).ccx(0, 1, 2);
    let tof_ct = tof.optimize_with(&opts);
    assert_only_clifford_t(&tof_ct);
    let gc = tof_ct.gate_counts();
    let t_total = gc.get("t").copied().unwrap_or(0) + gc.get("tdg").copied().unwrap_or(0);
    assert_eq!(t_total, 7, "Toffoli should synthesize to exactly 7 T gates");
    assert_states_close(
        Statevector::from_circuit(&tof).amplitudes(),
        Statevector::from_circuit(&tof_ct).amplitudes(),
        1e-12,
    );

    // Exact 7-T Fredkin (CSWAP).
    let mut fred = Circuit::new(3);
    fred.h(0).x(1).cswap(0, 1, 2);
    let fred_ct = fred.optimize_with(&opts);
    assert_only_clifford_t(&fred_ct);
    let fgc = fred_ct.gate_counts();
    let ft_total = fgc.get("t").copied().unwrap_or(0) + fgc.get("tdg").copied().unwrap_or(0);
    assert_eq!(
        ft_total, 7,
        "Fredkin should synthesize to exactly 7 T gates"
    );
    assert_states_close(
        Statevector::from_circuit(&fred).amplitudes(),
        Statevector::from_circuit(&fred_ct).amplitudes(),
        1e-12,
    );

    // Exact CH (2 T), CS (3 T), CZ (0 T), SWAP (0 T), Rzz(pi/4) (1 T).
    let mut exact = Circuit::new(3);
    exact.h(0).h(1);
    exact
        .push(Operation::Controlled {
            gate: Gate::H,
            control: 0,
            target: 1,
        })
        .unwrap();
    exact
        .cp(FRAC_PI_2, 1, 2)
        .cz(0, 2)
        .swap(0, 1)
        .rzz(FRAC_PI_4, 1, 2);
    let exact_ct = exact.optimize_with(&opts);
    assert_only_clifford_t(&exact_ct);
    let egc = exact_ct.gate_counts();
    let et_total = egc.get("t").copied().unwrap_or(0) + egc.get("tdg").copied().unwrap_or(0);
    assert!(
        et_total <= 6,
        "exact CH+CS+CZ+SWAP+Rzz(pi/4) should use <= 6 T gates, got {et_total}"
    );
    assert_states_close(
        Statevector::from_circuit(&exact).amplitudes(),
        Statevector::from_circuit(&exact_ct).amplitudes(),
        1e-12,
    );
}

#[test]
fn clifford_t_general_circuits_meet_accuracy_target() {
    // 1. 4-qubit QFT (contains CPhase(pi/2), CPhase(pi/4), CPhase(pi/8) + SWAPs).
    let mut qft = Circuit::new(4);
    qft.x(0).h(1).ry(0.7, 2);
    qft.extend(&ketrs::library::qft(4)).unwrap();

    // 2. Variational ansatz with arbitrary rotations, CRx/CRy/CRz, PauliRotation.
    let mut ansatz = Circuit::new(3);
    ansatz
        .ry(0.43, 0)
        .rx(-1.17, 1)
        .rz(2.31, 2)
        .crx(0.61, 0, 1)
        .cry(-0.83, 1, 2)
        .crz(0.29, 2, 0)
        .pauli_rotation(
            0.55,
            PauliString::new([(0, Pauli::X), (1, Pauli::Y), (2, Pauli::Z)]).unwrap(),
        )
        .u(0.9, -0.4, 1.3, 1);

    for (name, circ) in [("qft4", &qft), ("ansatz3", &ansatz)] {
        let exact_sv = Statevector::from_circuit(circ);
        for eps in [1e-2, 1e-4, 1e-6] {
            let opts = OptimizeOptions {
                level: OptimizationLevel::Level2,
                basis: Basis::CliffordT { eps },
                ..Default::default()
            };
            let ct = circ.optimize_with(&opts);
            assert_only_clifford_t(&ct);
            let approx_sv = Statevector::from_circuit(&ct);
            let max_diff = exact_sv
                .amplitudes()
                .iter()
                .zip(approx_sv.amplitudes())
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0f64, f64::max);
            // Total error bounded by (# non-Clifford 1Q gates) * eps.
            assert!(
                max_diff <= 25.0 * eps,
                "{name} eps={eps}: statevector diff {max_diff:.3e} exceeded bound"
            );
        }
    }

    // 3. Repeated circuit optimization preserves Repeat compression and stays accurate.
    let mut step = Circuit::new(2);
    step.ry(0.11, 0).cx(0, 1).rz(PI / 7.0, 1);
    let rep = step.repeat(20).unwrap();
    let rep_ct = rep.optimize_with(&OptimizeOptions {
        level: OptimizationLevel::Level2,
        basis: Basis::CliffordT { eps: 1e-5 },
        ..Default::default()
    });
    assert_eq!(rep_ct.len(), 1, "Repeat block should stay compressed");
    assert_only_clifford_t(&rep_ct);
    assert_states_close(
        Statevector::from_circuit(&rep).amplitudes(),
        Statevector::from_circuit(&rep_ct).amplitudes(),
        5e-4,
    );
}

#[test]
fn review_regressions_branch_cut_engines_qasm_and_depth() {
    // 1. ZYZ negative-real-axis branch cut: Controlled(Ry(-0.7)) via U/Unitary, and Controlled(-I) = Z(control).
    let opts_ct = OptimizeOptions {
        level: OptimizationLevel::Level2,
        basis: Basis::CliffordT { eps: 1e-5 },
        ..Default::default()
    };
    let mut cu_neg = Circuit::new(2);
    cu_neg
        .h(0)
        .push(Operation::Controlled {
            gate: Gate::U {
                theta: -0.7,
                phi: 0.0,
                lambda: 0.0,
            },
            control: 0,
            target: 1,
        })
        .unwrap()
        .push(Operation::Controlled {
            gate: Gate::Unitary([
                [C64::new(-1.0, 0.0), C64::new(0.0, 0.0)],
                [C64::new(0.0, 0.0), C64::new(-1.0, 0.0)],
            ]),
            control: 0,
            target: 1,
        })
        .unwrap();
    let cu_ct = cu_neg.optimize_with(&opts_ct);
    assert_only_clifford_t(&cu_ct);
    assert_states_close(
        Statevector::from_circuit(&cu_neg).amplitudes(),
        Statevector::from_circuit(&cu_ct).amplitudes(),
        2e-4,
    );

    // 2. Level 0 + Basis::CliffordT still synthesizes to Clifford+T.
    let mut lvl0 = Circuit::new(1);
    lvl0.rz(0.37, 0);
    let lvl0_ct = lvl0.optimize_with(&OptimizeOptions {
        level: OptimizationLevel::Level0,
        basis: Basis::CliffordT { eps: 1e-4 },
        ..Default::default()
    });
    assert_only_clifford_t(&lvl0_ct);
    assert_states_close(
        Statevector::from_circuit(&lvl0).amplitudes(),
        Statevector::from_circuit(&lvl0_ct).amplitudes(),
        2e-4,
    );

    // 3. PeriodicMps::run & tebd with steps > 32 (auto Repeat) matches Statevector.
    let mut ham = PauliSum::new();
    for i in 0..4 {
        ham.add(
            0.5,
            PauliString::new([(i, Pauli::Z), ((i + 1) % 4, Pauli::Z)]).unwrap(),
        );
        ham.add(0.25, PauliString::new([(i, Pauli::X)]).unwrap());
    }
    let mut pmps = PeriodicMps::zero(
        4,
        MpsOptions {
            max_bond: 64,
            cutoff: 0.0,
        },
    );
    pmps.tebd(&ham, 0.4, 40, 1).unwrap();
    let mut trot = Circuit::new(4);
    trot.pauli_evolution(&ham, 0.4, 40, 1).unwrap();
    let sv_trot = Statevector::from_circuit(&trot);
    let z0 = PauliSum::from(PauliString::new([(0, Pauli::Z)]).unwrap());
    let pmps_diff = (pmps.expectation(&z0).unwrap() - sv_trot.expectation(&z0).unwrap()).abs();
    assert!(pmps_diff < 1e-8, "PeriodicMps TEBD diff {pmps_diff}");

    // 4. SectorStatevector::run on Repeat (and pauli_evolution steps > 32) matches Statevector.
    let mut xx_ham = PauliSum::new();
    for i in 0..3 {
        xx_ham.add(
            0.5,
            PauliString::new([(i, Pauli::X), (i + 1, Pauli::X)]).unwrap(),
        );
        xx_ham.add(
            0.5,
            PauliString::new([(i, Pauli::Y), (i + 1, Pauli::Y)]).unwrap(),
        );
    }
    let mut xx_trot = Circuit::new(4);
    xx_trot.pauli_evolution(&xx_ham, 0.5, 40, 1).unwrap();
    let basis = std::sync::Arc::new(SectorBasis::new(4, &[(vec![0, 1, 2, 3], 2)]).unwrap());
    let mut sec = SectorStatevector::basis_state(basis, 0b0011).unwrap();
    sec.run(&xx_trot).unwrap();
    let mut full_circ = Circuit::new(4);
    full_circ.x(0).x(1).extend(&xx_trot).unwrap();
    let sv_full = Statevector::from_circuit(&full_circ);
    assert!((sec.expectation(&z0).unwrap() - sv_full.expectation(&z0).unwrap()).abs() < 1e-11);

    // 5. Statevector::sample_noisy works on Repeat circuits.
    let mut rep_meas = Circuit::with_clbits(2, 2);
    let mut block = Circuit::with_clbits(2, 2);
    block.h(0).cx(0, 1);
    rep_meas.extend(&block.repeat(3).unwrap()).unwrap();
    rep_meas.measure_all();
    let noise = NoiseModel {
        one_qubit: Some(Channel::depolarizing(0.01, 1).unwrap()),
        ..Default::default()
    };
    let mut rng = StdRng::seed_from_u64(7);
    let counts = Statevector::zero(2)
        .sample_noisy(&rep_meas, &noise, 64, &mut rng)
        .unwrap();
    assert_eq!(counts.values().sum::<usize>(), 64);

    // 6. estimate_resources: 2Q Clifford causal t_depth, Controlled(U) control phase, subnormal eps.
    let mut chain = Circuit::new(3);
    chain.t(0).h(0).cx(0, 1).t(1).h(1).cx(1, 2).t(2);
    let echain = chain.estimate_resources(1e-10).unwrap();
    assert_eq!(echain.t_count, 3);
    assert_eq!(echain.t_depth, 3);

    let mut swap_chain = Circuit::new(2);
    swap_chain.t(0).swap(0, 1).t(1);
    assert_eq!(swap_chain.estimate_resources(1e-10).unwrap().t_depth, 2);

    let mut cu_phase = Circuit::new(2);
    cu_phase
        .push(Operation::Controlled {
            gate: Gate::U {
                theta: 0.0,
                phi: 0.3,
                lambda: 0.3,
            },
            control: 0,
            target: 1,
        })
        .unwrap();
    let ecu = cu_phase.estimate_resources(1e-10).unwrap();
    // Phase(0.3) on control is a non-Clifford rotation!
    assert!(ecu.rotation_count >= 2 && ecu.t_count >= 2 * 100);

    let esub = chain.estimate_resources(1e-320).unwrap();
    assert!(esub.t_count < u64::MAX / 2);

    // 7. Empty phase-only repeat flattens in O(1) without hanging.
    let mut phase_only = Circuit::new(1);
    phase_only.set_global_phase(0.25);
    let mut rep_phase = Circuit::new(1);
    rep_phase
        .push(Operation::Repeat {
            body: std::sync::Arc::new(phase_only),
            count: 1_000_000_000,
        })
        .unwrap();
    let flat_phase = rep_phase.flatten().unwrap();
    assert!(flat_phase.is_empty());
    assert!((flat_phase.global_phase() - 250_000_000.0).abs() < 1e-3);

    // 8. Large QASM repeat round-trips in O(1) as Operation::Repeat.
    let mut h1 = Circuit::new(1);
    h1.h(0);
    let big = h1.repeat(1_000_000_000).unwrap();
    let qasm = big.to_qasm().unwrap();
    let parsed = ketrs::qasm::parse(&qasm).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(
        parsed.estimate_resources(1e-10).unwrap().total_gates,
        1_000_000_000
    );
}
