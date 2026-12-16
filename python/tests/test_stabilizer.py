"""Python tests for StabilizerState."""

from __future__ import annotations

import numpy as np
import pytest

import ketrs


def test_stabilizer_bell_and_ghz_match_statevector():
    bell = ketrs.Circuit(2).h(0).cx(0, 1)
    st = ketrs.StabilizerState.from_circuit(bell, seed=42)
    sv = ketrs.Statevector.from_circuit(bell)

    assert st.n_qubits == 2
    assert st.probability_one(0) == 0.5
    assert st.expectation("ZZ") == 1.0
    assert st.expectation("XX") == 1.0
    assert st.expectation("ZI") == 0.0
    assert set(st.stabilizers()) == {"+XX", "+ZZ"}

    sv_from_stab = st.to_statevector()
    overlap = np.vdot(sv.amplitudes(), sv_from_stab.amplitudes())
    assert abs(abs(overlap) - 1.0) < 1e-12

    counts = st.sample_counts(1000, seed=0)
    assert set(counts.keys()).issubset({"00", "11"})
    assert sum(counts.values()) == 1000


def test_stabilizer_noisy_sampling_and_dynamic_circuit():
    circ = ketrs.Circuit(2, 2).h(0).cx(0, 1).measure(0, 0).measure(1, 1)
    noise = ketrs.NoiseModel(
        one_qubit=ketrs.Channel.depolarizing(0.05, n_qubits=1),
        two_qubit=ketrs.Channel.depolarizing(0.10, n_qubits=2),
        readout=(0.02, 0.03),
    )
    counts = ketrs.StabilizerState(2, seed=7).sample_circuit(circ, shots=5000, noise=noise)
    assert sum(counts.values()) == 5000
    # Bell pair with small noise still mostly yields 00 / 11.
    assert counts.get("00", 0) + counts.get("11", 0) > 4000

    # Dynamic circuit with mid-circuit measurement and classical feedback.
    dyn = ketrs.Circuit(2, 2).h(0).measure(0, 0)
    dyn.if_test(0, 1, ketrs.Circuit(2, 2).x(1))
    dyn.measure(1, 1)
    dcounts = ketrs.StabilizerState(2, seed=0).sample_circuit(dyn, shots=1000)
    assert set(dcounts.keys()).issubset({"00", "11"})
    assert sum(dcounts.values()) == 1000

    # Single noisy trajectory + deepcopy.
    import copy

    traj_st = ketrs.StabilizerState(2, seed=3)
    bits = traj_st.run(dyn, noise=noise)
    assert len(bits) == 2
    assert copy.deepcopy(traj_st).n_qubits == 2

    # Arbitrary >64 classical bits across StabilizerState, Statevector, MPS, and GpuStatevector.
    wide_stab = ketrs.Circuit(100, 100).h(0)
    for q in range(99):
        wide_stab.cx(q, q + 1)
    wide_stab.measure_all()
    wcounts = ketrs.StabilizerState(100, seed=7).sample_circuit(wide_stab, shots=500)
    assert set(wcounts.keys()) == {"0" * 100, "1" * 100}
    assert sum(wcounts.values()) == 500
    wnoisy = ketrs.StabilizerState(100, seed=7).sample_circuit(wide_stab, shots=200, noise=noise)
    assert all(len(k) == 100 for k in wnoisy)
    assert sum(wnoisy.values()) == 200

    # Multi-round QEC-style repeated measurement (>64 clbits on 2 qubits) across engines + NoiseModel.
    rounds = 70
    qec = ketrs.Circuit(2, rounds)
    for r in range(rounds):
        qec.h(0).cx(0, 1).measure(0, r).reset(0).reset(1)
    amp_noise = ketrs.NoiseModel(
        one_qubit=ketrs.Channel.amplitude_damping(0.05),
        two_qubit=ketrs.Channel.depolarizing(0.02, n_qubits=2),
        readout=(0.01, 0.01),
    )
    for engine in (
        ketrs.Statevector(2, seed=1),
        ketrs.MPS(2, seed=1),
        *([] if ketrs.gpu_device() is None else [ketrs.GpuStatevector(2, seed=1)]),
    ):
        c_ideal = engine.sample_circuit(qec, shots=20)
        assert all(len(k) == rounds for k in c_ideal)
        assert sum(c_ideal.values()) == 20
        c_noisy = engine.sample_circuit(qec, shots=20, noise=amp_noise)
        assert all(len(k) == rounds for k in c_noisy)
        assert sum(c_noisy.values()) == 20
        bits_one = engine.run(qec, noise=amp_noise)
        assert bits_one is not None and len(bits_one) == rounds

    # Statistical check: MPS and GpuStatevector noisy trajectories (Kraus + depolarizing)
    # match exact DensityMatrix probabilities.
    c2 = ketrs.Circuit(2, 2).h(0).ry(0.7, 1).cx(0, 1).measure_all()
    c2_unitary = ketrs.Circuit(2).h(0).ry(0.7, 1).cx(0, 1)
    kraus_noise = ketrs.NoiseModel(
        one_qubit=ketrs.Channel.amplitude_damping(0.15),
        two_qubit=ketrs.Channel.depolarizing(0.1, n_qubits=2),
    )
    dm = ketrs.DensityMatrix.from_circuit(c2_unitary, noise=kraus_noise)
    exact_probs = dm.probabilities()
    shots = 4000
    for engine in (
        ketrs.MPS(2, seed=42),
        *([] if ketrs.gpu_device() is None else [ketrs.GpuStatevector(2, seed=42)]),
    ):
        got = engine.sample_circuit(c2, shots=shots, noise=kraus_noise)
        for idx, p in enumerate(exact_probs):
            key = f"{idx:02b}"
            emp = got.get(key, 0) / shots
            assert abs(emp - p) < 0.03, f"{engine}: {key} emp={emp:.4f} vs exact={p:.4f}"


def test_stabilizer_500_qubits_and_errors():
    ghz = ketrs.ghz(500)
    st = ketrs.StabilizerState.from_circuit(ghz, seed=1)
    assert st.probability_one(0) == 0.5
    assert st.expectation("Z" + "I" * 498 + "Z") == 1.0

    with pytest.raises(ValueError, match="Clifford"):
        ketrs.StabilizerState.from_circuit(ketrs.Circuit(1).t(0))

    bad_noise = ketrs.NoiseModel(one_qubit=ketrs.Channel.amplitude_damping(0.1))
    with pytest.raises(ValueError, match="Pauli"):
        st2 = ketrs.StabilizerState(1)
        st2.sample_circuit(ketrs.Circuit(1, 1).h(0).measure(0, 0), 10, noise=bad_noise)
