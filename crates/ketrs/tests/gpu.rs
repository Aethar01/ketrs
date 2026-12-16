//! GPU statevectors, checked against the CPU engine. Tests skip (passing)
//! when no Vulkan GPU is available; on GPUs without 64-bit floats (such as
//! Apple Silicon via MoltenVK) they run in single precision.
#![cfg(feature = "gpu")]

mod common;

use ketrs::{
    Circuit, Complex64 as C64, Error, GpuContext, GpuPrecision, GpuStatevector, Pauli, PauliString,
    PauliSum, Statevector,
};
use std::sync::Arc;

fn gpu() -> Option<Arc<GpuContext>> {
    match GpuContext::new() {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            None
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize % n
    }
}

/// Every operation kind the GPU plans: single, controlled, swap, two-qubit
/// unitaries (from fusion), Pauli rotations with and without X, and phase.
fn random_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = Lcg(seed);
    let mut circ = Circuit::new(n);
    let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
    for _ in 0..depth {
        let (a, b) = (rng.below(n), rng.below(n));
        let b = if a == b { (a + 1) % n } else { b };
        let angle = rng.next() * 6.0;
        match rng.below(8) {
            0 => circ.u(angle, rng.next(), rng.next(), a),
            1 => circ.cx(a, b),
            2 => circ.cp(angle, a, b),
            3 => circ.swap(a, b),
            4 => circ.rxx(angle, a, b),
            5 => {
                let string = PauliString::new((0..n).map(|q| (q, paulis[rng.below(4)]))).unwrap();
                circ.pauli_rotation(angle, string)
            }
            6 => {
                let string = PauliString::new((0..n).map(|q| {
                    (
                        q,
                        if rng.below(2) == 0 {
                            Pauli::Z
                        } else {
                            Pauli::I
                        },
                    )
                }))
                .unwrap();
                circ.pauli_rotation(angle, string)
            }
            _ => circ.h(a).ry(angle, b).t(a),
        };
    }
    circ.set_global_phase(0.7);
    circ
}

fn assert_close(got: &[C64], want: &[C64]) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).norm() < 1e-10, "amplitude {i}: GPU {g}, CPU {w}");
    }
}

fn default_precision(ctx: &GpuContext) -> GpuPrecision {
    if ctx.supports_f64() {
        GpuPrecision::Double
    } else {
        GpuPrecision::Single
    }
}

fn zero_chunked(
    ctx: &Arc<GpuContext>,
    n_qubits: usize,
    chunk_bits: u32,
) -> Result<GpuStatevector, Error> {
    GpuStatevector::zero_with_layout(ctx, n_qubits, chunk_bits, default_precision(ctx))
}

fn assert_close_for(ctx: &GpuContext, got: &[C64], want: &[C64]) {
    if ctx.supports_f64() {
        assert_close(got, want);
    } else {
        assert_close_single(got, want);
    }
}

fn tol(ctx: &GpuContext) -> f64 {
    if ctx.supports_f64() { 1e-10 } else { 1e-4 }
}

#[test]
fn random_circuits_match_cpu() {
    let Some(ctx) = gpu() else { return };
    for (n, seed) in [(2, 1), (5, 2), (9, 3), (12, 4), (20, 5)] {
        let circ = random_circuit(n, 60, seed);
        let gpu_state = GpuStatevector::from_circuit(&ctx, &circ).unwrap();
        assert_close_for(
            &ctx,
            &gpu_state.amplitudes().unwrap(),
            Statevector::from_circuit(&circ).amplitudes(),
        );
    }
}

#[test]
fn multi_controlled_operations_match_cpu() {
    let Some(ctx) = gpu() else { return };
    // 5 qubits runs gate by gate, 13 in tiles.
    for (n, seed) in [(5, 6), (13, 7)] {
        let mut circ = random_circuit(n, 30, seed);
        circ.ccx(0, n - 1, 2)
            .cswap(1, n - 1, 3)
            .controlled_swap(&[0, 2, 4], 1, n - 2)
            .multi_controlled(ketrs::Gate::Ry(0.3), &[1, 3], 0)
            .multi_controlled(ketrs::Gate::H, &[], 4);
        circ.extend(&random_circuit(n, 30, seed + 1)).unwrap();
        let gpu_state = GpuStatevector::from_circuit(&ctx, &circ).unwrap();
        assert_close_for(
            &ctx,
            &gpu_state.amplitudes().unwrap(),
            Statevector::from_circuit(&circ).amplitudes(),
        );
    }
}

#[test]
fn upload_run_download_round_trip() {
    let Some(ctx) = gpu() else { return };
    let n = 10;
    let start = Statevector::from_circuit(&random_circuit(n, 30, 9));
    let mut gpu_state = GpuStatevector::from_amplitudes(&ctx, start.amplitudes()).unwrap();
    let circ = random_circuit(n, 30, 10);
    gpu_state.run(&circ).unwrap();
    let mut cpu = start.clone();
    cpu.run(&circ).unwrap();
    assert_close_for(&ctx, &gpu_state.amplitudes().unwrap(), cpu.amplitudes());
    let h = PauliSum::from_list([("ZZIIIIIIII", 1.0), ("IIIIXYIIII", 0.4)]).unwrap();
    assert!((gpu_state.expectation(&h).unwrap() - cpu.expectation(&h).unwrap()).abs() < tol(&ctx));
}

#[test]
fn oversized_states_are_rejected() {
    let Some(ctx) = gpu() else { return };
    assert!(matches!(GpuStatevector::zero(&ctx, 40), Err(Error::Gpu(_))));
}

/// Long runs of low-qubit gates go through the shared-memory tile kernel;
/// repeat to catch synchronisation races, which show up as run-to-run
/// differences.
#[test]
fn tiled_runs_are_correct_every_time() {
    let Some(ctx) = gpu() else { return };
    let n = 16;
    let mut circ = random_circuit(9, 200, 21);
    // Widen to 16 qubits: the random gates stay on qubits 0–8 (inside a
    // tile), with a few gates on high qubits splitting the runs.
    let mut wide = Circuit::new(n);
    for (i, op) in circ.ops().iter().enumerate() {
        wide.push(op.clone()).unwrap();
        if i % 50 == 49 {
            wide.h(15).cx(14, 3);
        }
    }
    wide.set_global_phase(circ.global_phase());
    circ = wide;
    let want = Statevector::from_circuit(&circ);
    for _ in 0..5 {
        let got = GpuStatevector::from_circuit(&ctx, &circ).unwrap();
        assert_close_for(&ctx, &got.amplitudes().unwrap(), want.amplitudes());
    }
}

fn hamiltonian(n: usize, seed: u64) -> PauliSum {
    let mut rng = Lcg(seed);
    let paulis = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
    let mut h = PauliSum::new();
    for _ in 0..12 {
        let string = PauliString::new((0..n).map(|q| (q, paulis[rng.below(4)]))).unwrap();
        h.add(rng.next() * 2.0 - 1.0, string);
    }
    h.add(0.3, PauliString::identity());
    h
}

/// States split over several buffers, forced on small states so the
/// multi-buffer kernels are checked against the CPU.
#[test]
fn chunked_states_match_cpu() {
    let Some(ctx) = gpu() else { return };
    let n = 12;
    // chunk_bits 8 uses all sixteen buffers.
    for chunk_bits in [8, 9, 10, 11] {
        let circ = random_circuit(n, 80, chunk_bits as u64);
        let mut gpu_state = zero_chunked(&ctx, n, chunk_bits).unwrap();
        gpu_state.run(&circ).unwrap();
        let cpu = Statevector::from_circuit(&circ);
        assert_close_for(&ctx, &gpu_state.amplitudes().unwrap(), cpu.amplitudes());
        let h = hamiltonian(n, 7);
        let got = gpu_state.expectation(&h).unwrap();
        assert!(
            (got - cpu.expectation(&h).unwrap()).abs() < tol(&ctx),
            "chunk_bits {chunk_bits}"
        );
        assert!((gpu_state.norm_sqr().unwrap() - 1.0).abs() < tol(&ctx));
    }
}

#[test]
fn expectation_on_gpu_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    for (n, seed) in [(3, 1), (11, 2), (16, 3)] {
        let circ = random_circuit(n, 60, seed);
        let mut gpu_state = GpuStatevector::from_circuit(&ctx, &circ).unwrap();
        let cpu = Statevector::from_circuit(&circ);
        let h = hamiltonian(n, seed + 10);
        let (got, want) = (
            gpu_state.expectation(&h).unwrap(),
            cpu.expectation(&h).unwrap(),
        );
        assert!(
            (got - want).abs() < tol(&ctx),
            "n={n}: GPU {got}, CPU {want}"
        );
    }
}

#[test]
fn sampling_on_gpu_follows_born_rule() {
    use rand::SeedableRng;
    let Some(ctx) = gpu() else { return };
    let n = 12;
    let circ = random_circuit(n, 40, 31);
    let probs = Statevector::from_circuit(&circ).probabilities();
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let shots = 200_000;
    for chunk_bits in [12, 10] {
        let mut gpu_state = zero_chunked(&ctx, n, chunk_bits).unwrap();
        gpu_state.run(&circ).unwrap();
        let counts = gpu_state.sample_counts(shots, &mut rng).unwrap();
        assert_eq!(counts.values().sum::<usize>(), shots);
        // Every observed count within 5σ of its binomial expectation.
        for (bits, &count) in &counts {
            let index = usize::from_str_radix(bits, 2).unwrap();
            let p = probs[index];
            let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
            assert!(
                (count as f64 - shots as f64 * p).abs() < 5.0 * sigma + 1.0,
                "index {index}"
            );
        }
        // States of negligible probability are (almost) never drawn.
        let impossible: usize = counts
            .iter()
            .filter(|(bits, _)| probs[usize::from_str_radix(bits, 2).unwrap()] < 1e-12)
            .map(|(_, c)| c)
            .sum();
        assert_eq!(impossible, 0);
    }
}

#[test]
fn pauli_sums_apply_on_gpu() {
    let Some(ctx) = gpu() else { return };
    for (n, chunk_bits, seed) in [(5, 5, 1), (12, 12, 2), (12, 10, 3)] {
        let circ = random_circuit(n, 40, seed);
        let mut gpu_state = zero_chunked(&ctx, n, chunk_bits).unwrap();
        gpu_state.run(&circ).unwrap();
        let h = hamiltonian(n, seed + 20);
        let got = gpu_state.apply_pauli_sum(&h).unwrap();
        let want = Statevector::from_circuit(&circ)
            .apply_pauli_sum(&h)
            .unwrap();
        assert_close_for(&ctx, &got.amplitudes().unwrap(), want.amplitudes());
    }
    // H = 0 gives the zero vector.
    let mut gpu_state = GpuStatevector::zero(&ctx, 3).unwrap();
    let zero = gpu_state.apply_pauli_sum(&PauliSum::new()).unwrap();
    assert!(zero.amplitudes().unwrap().iter().all(|a| a.norm() == 0.0));
}

/// A parametric circuit using every parametrisable gate, parameters shared
/// through linear forms.
fn parametric(n: usize, seed: u64) -> (Circuit, Vec<f64>) {
    let mut rng = Lcg(seed);
    let mut circ = Circuit::new(n);
    let params = circ.parameters(5);
    circ.set_global_phase(0.4);
    for layer in 0..3 {
        for q in 0..n {
            let p = params[rng.below(params.len())];
            let angle = (rng.next() * 2.0 - 1.0) * p + rng.next();
            let b = (q + 1 + layer) % n;
            match rng.below(9) {
                0 => circ.rx(angle, q),
                1 => circ.ry(angle, q),
                2 => circ.rz(angle, q),
                3 => circ.p(angle, q),
                4 => circ.crx(angle, q, b),
                5 => circ.cry(angle, b, q),
                6 => circ.crz(angle, q, b),
                7 => circ.rzz(angle, q, b),
                _ => circ.ryy(angle, q, b),
            };
            circ.h(q).cx(q, b);
        }
    }
    let values = (0..params.len()).map(|_| rng.next() * 4.0 - 2.0).collect();
    (circ, values)
}

#[test]
fn gradients_on_gpu_match_cpu() {
    let Some(ctx) = gpu() else { return };
    // 7 qubits runs gate by gate, 13 in tiles, and chunk_bits 11 splits the
    // state over buffers.
    for (n, chunk_bits, seed) in [(7, 7, 1), (13, 13, 2), (13, 11, 3)] {
        let (circ, values) = parametric(n, seed);
        let h = hamiltonian(n, seed + 30);
        let start = zero_chunked(&ctx, n, chunk_bits).unwrap();
        let (value, gradient) = start.expectation_gradient(&circ, &values, &h).unwrap();
        let (want_value, want) = Statevector::zero(n)
            .expectation_gradient(&circ, &values, &h)
            .unwrap();
        assert!(
            (value - want_value).abs() < tol(&ctx),
            "{value} vs {want_value}"
        );
        for (g, w) in gradient.iter().zip(&want) {
            assert!((g - w).abs() < tol(&ctx), "n={n}: {gradient:?} vs {want:?}");
        }
    }
}

#[test]
fn gradients_through_multi_controlled_operations() {
    let Some(ctx) = gpu() else { return };
    let (mut circ, values) = parametric(7, 4);
    let p = circ.parameters(2);
    circ.ccx(0, 3, 6).cswap(1, 2, 5).ry(p[0], 6).crx(p[1], 5, 1);
    circ.ccx(6, 5, 0).h(0);
    let values = [values, vec![0.3, -0.8]].concat();
    let h = hamiltonian(7, 40);
    let start = GpuStatevector::zero(&ctx, 7).unwrap();
    let (_, gradient) = start.expectation_gradient(&circ, &values, &h).unwrap();
    let (_, want) = Statevector::zero(7)
        .expectation_gradient(&circ, &values, &h)
        .unwrap();
    for (g, w) in gradient.iter().zip(&want) {
        assert!((g - w).abs() < tol(&ctx), "{gradient:?} vs {want:?}");
    }
}

#[test]
fn adjoint_gradient_on_gpu_for_an_overlap_loss() {
    let Some(ctx) = gpu() else { return };
    let n = 6;
    let (circ, values) = parametric(n, 9);
    let target = Statevector::from_circuit(&random_circuit(n, 30, 4));
    let psi = Statevector::from_circuit(&circ.bind(&values).unwrap());
    // L = |⟨φ|ψ⟩|², λ = |φ⟩⟨φ|ψ⟩.
    let overlap = target.inner(&psi).unwrap();
    let cotangent: Vec<C64> = target.amplitudes().iter().map(|a| a * overlap).collect();
    let want = Statevector::adjoint_gradient(
        &circ,
        &values,
        &psi,
        &Statevector::from_amplitudes(cotangent.clone()).unwrap(),
    )
    .unwrap();
    let got = GpuStatevector::adjoint_gradient(
        &circ,
        &values,
        &GpuStatevector::from_amplitudes(&ctx, psi.amplitudes()).unwrap(),
        &GpuStatevector::from_amplitudes(&ctx, &cotangent).unwrap(),
    )
    .unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < tol(&ctx), "{got:?} vs {want:?}");
    }
}

#[test]
fn evolution_on_gpu_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    // Long enough for several Krylov steps; 12 qubits with chunk_bits 10
    // splits the state over buffers.
    for (n, chunk_bits, seed, time) in [(6, 6, 1, 0.3), (12, 12, 2, 4.0), (12, 10, 3, 2.5)] {
        let circ = random_circuit(n, 40, seed);
        let mut gpu_state = zero_chunked(&ctx, n, chunk_bits).unwrap();
        gpu_state.run(&circ).unwrap();
        let h = hamiltonian(n, seed + 40);
        gpu_state.evolve(&h, time).unwrap();
        let mut cpu = Statevector::from_circuit(&circ);
        cpu.evolve(&h, time).unwrap();
        let amp_tol = if ctx.supports_f64() { 1e-10 } else { 2e-4 };
        for (i, (g, w)) in gpu_state
            .amplitudes()
            .unwrap()
            .iter()
            .zip(cpu.amplitudes())
            .enumerate()
        {
            assert!((g - w).norm() < amp_tol, "amplitude {i}: GPU {g}, CPU {w}");
        }
        assert!((gpu_state.norm_sqr().unwrap() - 1.0).abs() < tol(&ctx));
    }
}

#[test]
fn many_chunks_beyond_sixteen_match_cpu() {
    let Some(ctx) = gpu() else { return };
    // 12 qubits in buffers of 2^7 = 32 chunks (exceeding the old MAX_CHUNKS=16 cap).
    let n = 12;
    let circ = random_circuit(n, 40, 99);
    let mut gpu_state = zero_chunked(&ctx, n, 7).unwrap();
    gpu_state.run(&circ).unwrap();
    let cpu = Statevector::from_circuit(&circ);
    let got = gpu_state.amplitudes().unwrap();
    if ctx.supports_f64() {
        assert_close(&got, cpu.amplitudes());
    } else {
        assert_close_single(&got, cpu.amplitudes());
    }
    let h = hamiltonian(n, 101);
    let exp = gpu_state.expectation(&h).unwrap();
    assert!((exp - cpu.expectation(&h).unwrap()).abs() < tol(&ctx));

    let (pcirc, values) = parametric(n, 102);
    let start = zero_chunked(&ctx, n, 7).unwrap();
    let (val, grad) = start.expectation_gradient(&pcirc, &values, &h).unwrap();
    let (want_val, want_grad) = Statevector::zero(n)
        .expectation_gradient(&pcirc, &values, &h)
        .unwrap();
    assert!((val - want_val).abs() < tol(&ctx));
    for (g, w) in grad.iter().zip(&want_grad) {
        assert!((g - w).abs() < tol(&ctx), "grad mismatch: {g} vs {w}");
    }
}

#[test]
fn real_precision_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    use ketrs::{Pauli, PauliString, RealStatevector};

    for precision in [GpuPrecision::RealDouble, GpuPrecision::RealSingle] {
        if precision.needs_f64() && !ctx.supports_f64() {
            continue;
        }
        let amp_tol = if precision.is_single() { 2e-5 } else { 1e-10 };
        let grad_tol = if precision.is_single() { 1e-4 } else { 1e-10 };

        // 7 qubits standalone, 13 qubits tiled single-buffer, 13 qubits over 32 buffers!
        for (n, chunk_bits) in [(7, 7), (13, 13), (13, 8)] {
            let mut circ = Circuit::new(n);
            for q in 0..n {
                circ.h(q).ry(0.25 + 0.13 * q as f64, q);
            }
            for q in 0..n - 1 {
                circ.cx(q, q + 1);
            }
            circ.cz(0, n - 1)
                .swap(1, n - 2)
                .ccx(0, 2, n - 1)
                .cswap(1, 3, n - 2)
                .x(0)
                .z(n - 1);
            // Odd-Y Pauli rotation is purely real: exp(-i θ/2 (X ⊗ Y ⊗ Z))
            let ps = PauliString::new([(0, Pauli::X), (1, Pauli::Y), (n - 1, Pauli::Z)]).unwrap();
            circ.pauli_rotation(0.42, ps);
            // Global phase π (-1) stays real
            circ.set_global_phase(std::f64::consts::PI);

            let cpu = RealStatevector::try_from_circuit(&circ).unwrap();
            let mut gpu_state =
                GpuStatevector::zero_with_layout(&ctx, n, chunk_bits, precision).unwrap();
            gpu_state.run(&circ).unwrap();
            let got = gpu_state.amplitudes_real().unwrap();
            for (i, (&g, &w)) in got.iter().zip(cpu.amplitudes()).enumerate() {
                assert!(
                    (g - w).abs() < amp_tol,
                    "{precision:?} n={n} chunk={chunk_bits} amp[{i}]: GPU {g} vs CPU {w}"
                );
            }

            // Real Hermitian Hamiltonian (even Y count) + odd-Y observable (expectation == 0)
            let mut h_real = PauliSum::new();
            h_real.add(
                -0.8,
                PauliString::new([(0, Pauli::Z), (n - 1, Pauli::Z)]).unwrap(),
            );
            h_real.add(
                0.6,
                PauliString::new([(1, Pauli::X), (n - 2, Pauli::X)]).unwrap(),
            );
            h_real.add(
                0.4,
                PauliString::new([(0, Pauli::Y), (2, Pauli::Y)]).unwrap(),
            );

            let got_e = gpu_state.expectation(&h_real).unwrap();
            let want_e = cpu.expectation(&h_real).unwrap();
            assert!(
                (got_e - want_e).abs() < grad_tol,
                "{precision:?} exp: {got_e} vs {want_e}"
            );

            // Odd-Y expectation must be 0 on real states (Imaginary::Skip)
            let mut h_imag = PauliSum::new();
            h_imag.add(1.0, PauliString::new([(0, Pauli::Y)]).unwrap());
            assert!(gpu_state.expectation(&h_imag).unwrap().abs() < 1e-12);
            // Applying an imaginary Hamiltonian must fail with Error::NotReal
            assert!(matches!(
                gpu_state.apply_pauli_sum(&h_imag),
                Err(Error::NotReal(_))
            ));
            // evolve() must fail with Error::NotReal
            assert!(matches!(
                gpu_state.evolve(&h_real, 0.2),
                Err(Error::NotReal(_))
            ));

            // Real apply_pauli_sum matches CPU
            let h_psi = gpu_state.apply_pauli_sum(&h_real).unwrap();
            let want_h_psi = cpu.apply_pauli_sum(&h_real).unwrap();
            for (i, (&g, &w)) in h_psi
                .amplitudes_real()
                .unwrap()
                .iter()
                .zip(want_h_psi.amplitudes())
                .enumerate()
            {
                assert!(
                    (g - w).abs() < grad_tol,
                    "{precision:?} H|ψ>[{i}]: {g} vs {w}"
                );
            }

            // Real parametric circuit adjoint gradient matches CPU
            let mut pcirc = Circuit::new(n);
            let params = pcirc.parameters(n);
            for (q, &p) in params.iter().enumerate() {
                pcirc.ry(p, q);
            }
            for q in 0..n - 1 {
                pcirc.cx(q, q + 1);
            }
            pcirc.cry(2.0 * params[0] - 0.5 * params[1], 0, n - 1);
            let values: Vec<f64> = (0..n).map(|i| 0.2 + 0.11 * i as f64).collect();
            let start = GpuStatevector::zero_with_layout(&ctx, n, chunk_bits, precision).unwrap();
            let (val, grad) = start
                .expectation_gradient(&pcirc, &values, &h_real)
                .unwrap();
            let (want_val, want_grad) = RealStatevector::zero(n)
                .expectation_gradient(&pcirc, &values, &h_real)
                .unwrap();
            assert!((val - want_val).abs() < grad_tol);
            for (g, w) in grad.iter().zip(&want_grad) {
                assert!((g - w).abs() < grad_tol, "{precision:?} grad: {g} vs {w}");
            }

            // Complex gate is rejected atomically (state unchanged)
            let before = gpu_state.amplitudes_real().unwrap();
            let mut bad = Circuit::new(n);
            bad.h(0).rx(0.5, 1);
            assert!(matches!(gpu_state.run(&bad), Err(Error::NotReal(_))));
            assert_eq!(gpu_state.amplitudes_real().unwrap(), before);

            // Real upload round-trip
            let uploaded =
                GpuStatevector::from_real_amplitudes_with_precision(&ctx, &before, precision)
                    .unwrap();
            assert_eq!(uploaded.amplitudes_real().unwrap(), before);
        }
    }
}

fn assert_close_single(got: &[C64], want: &[C64]) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).norm() < 2e-5, "amplitude {i}: GPU {g}, CPU {w}");
    }
}

/// Each gate form of the tile kernel (general, diagonal with and without a
/// leading 1, antidiagonal plain and with phases, real, swap), uncontrolled,
/// controlled and multi-controlled, in tiles of a 13-qubit state.
#[test]
fn tile_gate_forms_match_cpu() {
    let Some(ctx) = gpu() else { return };
    let n = 13;
    let mut circ = Circuit::new(n);
    for q in 0..n {
        circ.h(q);
    }
    for (i, q) in (0..n).enumerate() {
        let (a, b, c) = (q, (q + 3) % n, (q + 7) % n);
        let angle = 0.3 + 0.1 * i as f64;
        circ.u(angle, 0.4, 0.7, a)
            .controlled(
                ketrs::Gate::U {
                    theta: angle,
                    phi: 0.2,
                    lambda: 0.9,
                },
                a,
                b,
            )
            .rz(angle, b)
            .controlled(ketrs::Gate::Rz(angle), a, c)
            .multi_controlled(ketrs::Gate::Phase(angle), &[a, b], c)
            .cp(angle, b, c)
            .t(a)
            .x(b)
            .y(c)
            .cx(a, b)
            .cy(b, c)
            .ccx(a, b, c)
            .ry(angle, c)
            .cry(angle, a, c)
            .multi_controlled(ketrs::Gate::Ry(angle), &[b, c], a)
            .swap(a, c);
    }
    for precision in [GpuPrecision::Double, GpuPrecision::Single] {
        if precision == GpuPrecision::Double && !ctx.supports_f64() {
            continue;
        }
        for chunk_bits in [13, 10] {
            let mut gpu_state =
                GpuStatevector::zero_with_layout(&ctx, n, chunk_bits, precision).unwrap();
            gpu_state.run(&circ).unwrap();
            let got = gpu_state.amplitudes().unwrap();
            let want = Statevector::from_circuit(&circ);
            match precision {
                GpuPrecision::Double | GpuPrecision::RealDouble => {
                    assert_close(&got, want.amplitudes())
                }
                GpuPrecision::Single | GpuPrecision::RealSingle => {
                    assert_close_single(&got, want.amplitudes())
                }
            }
        }
    }
}

#[test]
fn single_precision_matches_cpu() {
    let Some(ctx) = gpu() else { return };
    // 7 qubits gate by gate, 13 in tiles, and 13 over eight buffers.
    for (n, chunk_bits, seed) in [(7, 7, 1), (13, 13, 2), (13, 10, 3)] {
        let circ = random_circuit(n, 60, seed);
        let mut gpu_state =
            GpuStatevector::zero_with_layout(&ctx, n, chunk_bits, GpuPrecision::Single).unwrap();
        assert_eq!(gpu_state.precision(), GpuPrecision::Single);
        gpu_state.run(&circ).unwrap();
        let cpu = Statevector::from_circuit(&circ);
        assert_close_single(&gpu_state.amplitudes().unwrap(), cpu.amplitudes());
        let h = hamiltonian(n, seed + 50);
        let got = gpu_state.expectation(&h).unwrap();
        assert!((got - cpu.expectation(&h).unwrap()).abs() < 1e-4);
        let applied = gpu_state.apply_pauli_sum(&h).unwrap();
        assert_close_single(
            &applied.amplitudes().unwrap(),
            cpu.apply_pauli_sum(&h).unwrap().amplitudes(),
        );

        let (pcirc, values) = parametric(n, seed);
        let start =
            GpuStatevector::zero_with_layout(&ctx, n, chunk_bits, GpuPrecision::Single).unwrap();
        let (value, gradient) = start.expectation_gradient(&pcirc, &values, &h).unwrap();
        let (want_value, want) = Statevector::zero(n)
            .expectation_gradient(&pcirc, &values, &h)
            .unwrap();
        assert!((value - want_value).abs() < 1e-4);
        for (g, w) in gradient.iter().zip(&want) {
            assert!((g - w).abs() < 1e-4, "{gradient:?} vs {want:?}");
        }

        gpu_state.evolve(&h, 1.5).unwrap();
        let mut evolved = cpu.clone();
        evolved.evolve(&h, 1.5).unwrap();
        assert!(
            gpu_state
                .amplitudes()
                .unwrap()
                .iter()
                .zip(evolved.amplitudes())
                .all(|(g, w)| (g - w).norm() < 1e-4)
        );
    }
}

/// Masks above 2^24 can't be held exactly as f32; single-precision kernels
/// decode them from the f64 parameters with integer arithmetic.
#[test]
fn single_precision_handles_high_qubits() {
    let Some(ctx) = gpu() else { return };
    let n = 26;
    let theta = 0.8;
    let mut circ = Circuit::new(n);
    circ.pauli_rotation(
        theta,
        PauliString::new([(25, Pauli::X), (24, Pauli::X)]).unwrap(),
    );
    circ.h(0).cx(0, 25).rz(0.3, 25).cp(0.7, 25, 3);
    let mut state = GpuStatevector::zero_with_precision(&ctx, n, GpuPrecision::Single).unwrap();
    state.run(&circ).unwrap();
    // After the rotation ⟨Z₂₄⟩ = cos θ; CX copies qubit 0's superposition,
    // so ⟨Z₀Z₂₅⟩ tracks qubit 25's state.
    let z24 = PauliSum::from_list([(&*label(n, &[(24, 'Z')]), 1.0)]).unwrap();
    assert!((state.expectation(&z24).unwrap() - theta.cos()).abs() < 1e-5);
    let p_flip = (theta / 2.0).sin().powi(2);
    let zz = PauliSum::from_list([(&*label(n, &[(25, 'Z'), (0, 'Z')]), 1.0)]).unwrap();
    // Qubit 25 flipped with probability p, independent of the CX parity.
    let want = (1.0 - p_flip) - p_flip;
    assert!((state.expectation(&zz).unwrap() - want).abs() < 1e-5);
}

fn label(n: usize, ops: &[(usize, char)]) -> String {
    let mut l = vec!['I'; n];
    for &(q, p) in ops {
        l[n - 1 - q] = p;
    }
    l.into_iter().collect()
}

#[test]
fn classical_control_on_gpu() {
    use ketrs::Condition;
    use rand::SeedableRng;
    let Some(ctx) = gpu() else { return };
    let mut rng = rand::rngs::StdRng::seed_from_u64(3);
    // Teleport Ry(θ)|0⟩ from qubit 0 to qubit 2.
    let theta = 1.1;
    let mut circ = Circuit::with_clbits(3, 3);
    circ.ry(theta, 0).h(1).cx(1, 2).cx(0, 1).h(0);
    circ.measure(0, 0).measure(1, 1);
    let mut x = Circuit::with_clbits(3, 3);
    x.x(2);
    let mut z = Circuit::with_clbits(3, 3);
    z.z(2);
    let condition = |c| Condition {
        clbits: vec![c],
        value: 1,
    };
    circ.if_test(condition(1), x, None);
    circ.if_test(condition(0), z, None);
    circ.reset(0).measure(0, 0).measure(2, 2);
    for precision in [GpuPrecision::Double, GpuPrecision::Single] {
        if precision == GpuPrecision::Double && !ctx.supports_f64() {
            continue;
        }
        let start = GpuStatevector::zero_with_precision(&ctx, 3, precision).unwrap();
        let shots = 2_000;
        let counts = start.sample_circuit(&circ, shots, &mut rng).unwrap();
        let ones: usize = counts
            .iter()
            .filter(|(bits, _)| bits.starts_with('1'))
            .map(|(_, c)| c)
            .sum();
        let p = (theta / 2.0).sin().powi(2);
        let sigma = (shots as f64 * p * (1.0 - p)).sqrt();
        assert!((ones as f64 - shots as f64 * p).abs() < 5.0 * sigma);
        // Reset leaves qubit 0 at 0.
        assert!(counts.keys().all(|bits| bits.ends_with('0')));
    }
    // A trajectory collapses the state.
    let mut bell = Circuit::with_clbits(2, 1);
    bell.h(0).cx(0, 1).measure(0, 0);
    let mut state = GpuStatevector::zero(&ctx, 2).unwrap();
    let bits = state.run_trajectory(&bell, &mut rng).unwrap();
    let p1 = state.probability_one(1).unwrap();
    let eps = if ctx.supports_f64() { 1e-12 } else { 1e-5 };
    assert!((p1 - if bits[0] { 1.0 } else { 0.0 }).abs() < eps);
    assert!((state.norm_sqr().unwrap() - 1.0).abs() < eps);
}

/// A 28-qubit state (4 GiB in double, 2 GiB in single) without downloading
/// it. Ignored by default for its memory; run with `--ignored`.
#[test]
#[ignore]
fn twenty_eight_qubits() {
    use rand::SeedableRng;
    let Some(ctx) = gpu() else { return };
    let n = 28;
    let mut ghz = GpuStatevector::from_circuit(&ctx, &ketrs::library::ghz(n)).unwrap();
    assert!((ghz.norm_sqr().unwrap() - 1.0).abs() < tol(&ctx));
    let ends = PauliSum::from(PauliString::new([(0, Pauli::Z), (n - 1, Pauli::Z)]).unwrap());
    assert!((ghz.expectation(&ends).unwrap() - 1.0).abs() < tol(&ctx));
    let parity = PauliSum::from(PauliString::new((0..n).map(|q| (q, Pauli::X))).unwrap());
    assert!((ghz.expectation(&parity).unwrap() - 1.0).abs() < tol(&ctx));
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let counts = ghz.sample_counts(1000, &mut rng).unwrap();
    assert_eq!(
        counts.keys().cloned().collect::<Vec<_>>(),
        ["0".repeat(n), "1".repeat(n)]
    );
}
