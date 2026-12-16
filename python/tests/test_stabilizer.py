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
    bits = traj_st.run_trajectory(dyn, noise=noise)
    assert len(bits) == 2
    assert copy.deepcopy(traj_st).n_qubits == 2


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
