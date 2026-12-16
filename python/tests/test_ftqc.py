"""Tests for automatic repeat subroutines, resource estimation, and Clifford+T synthesis."""

import math
import numpy as np
import pytest

import ketrs


ALLOWED_CLIFFORD_T = {"h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx"}


def test_repeat_operators_and_execution_parity():
    c = ketrs.Circuit(3)
    a, b = c.parameters(2)
    c.rx(a, 0).ry(b, 1).cx(0, 1).rzz(a - 0.5 * b, 1, 2).rz(0.3, 2)

    r1 = c.repeat(5)
    r2 = c * 5
    r3 = 5 * c
    r4 = c**5
    assert len(r1) == 1
    assert len(r2) == 1
    assert len(r3) == 1
    assert len(r4) == 1

    vals = [0.4, -0.7]
    sv_ref = ketrs.Statevector.from_circuit(r1.flatten().bind(vals))
    for rc in (r1, r2, r3, r4):
        sv = ketrs.Statevector.from_circuit(rc.bind(vals))
        assert np.allclose(sv.amplitudes(), sv_ref.amplitudes(), atol=1e-12)

    # Negative power applies inverse^|k|.
    inv_test = r1.bind(vals).extend((c**-5).bind(vals))
    sv_id = ketrs.Statevector.from_circuit(inv_test)
    assert abs(sv_id.amplitudes()[0] - 1.0) < 1e-12

    # Zero repeat gives identity.
    sv_zero = ketrs.Statevector.from_circuit((c * 0).bind(vals))
    assert abs(sv_zero.amplitudes()[0] - 1.0) < 1e-12

    with pytest.raises(ValueError):
        c.repeat(-1)
    with pytest.raises(ValueError):
        _ = c * -2
    with pytest.raises(TypeError):
        pow(c, 2, 3)


def test_estimate_resources_exact_and_million_gate_qpe():
    # Exact Toffoli.
    tof = ketrs.Circuit(3).ccx(0, 1, 2)
    est = tof.estimate_resources()
    assert isinstance(est, ketrs.ResourceEstimate)
    assert est.logical_qubits == 3
    assert est.toffoli_count == 1
    assert est.t_count == 7
    assert est.t_depth == 3
    assert est.total_gates == 1
    assert est.gate_counts["ccx"] == 1
    assert "ResourceEstimate(" in repr(est)

    # 100k-step Trotter and 2^20 controlled QPE estimate instantly without flattening.
    def pauli_str(n: int, ops: dict[int, str]) -> str:
        chars = ["I"] * n
        for q, p in ops.items():
            chars[q] = p
        return "".join(chars)

    ham = ketrs.PauliSum(
        [(pauli_str(6, {i: "Z", (i + 1) % 6: "Z"}), 0.5) for i in range(6)]
        + [(pauli_str(6, {i: "X"}), 0.3) for i in range(6)]
    )
    trot = ketrs.Circuit(6).pauli_evolution(ham, 5.0, steps=100_000)
    assert len(trot) == 1
    etrot = trot.estimate_resources(eps=1e-10)
    assert etrot.logical_qubits == 6
    assert etrot.rotation_count == 12 * 100_000
    assert etrot.total_gates == 12 * 100_000

    u = ketrs.Circuit(14).h(10).ccx(10, 11, 12).rz(0.25, 13)
    qpe = ketrs.Circuit(14)
    for k in range(10):
        qpe.h(k)
        qpe.extend((u ** (1 << k)).control([k]))
    eqpe = qpe.estimate_resources(eps=1e-10)
    assert eqpe.logical_qubits == 14
    assert eqpe.toffoli_count >= (1 << 10) - 1

    with pytest.raises(ValueError):
        tof.estimate_resources(eps=0.0)


def test_optimize_clifford_t_basis():
    # Exact 7-T Toffoli.
    tof = ketrs.Circuit(3).h(0).h(1).ccx(0, 1, 2)
    tof_ct = tof.optimize(basis="clifford+t", eps=1e-5)
    gc = tof_ct.gate_counts()
    assert set(gc.keys()).issubset(ALLOWED_CLIFFORD_T)
    assert gc.get("t", 0) + gc.get("tdg", 0) == 7
    assert np.allclose(
        ketrs.Statevector.from_circuit(tof).amplitudes(),
        ketrs.Statevector.from_circuit(tof_ct).amplitudes(),
        atol=1e-12,
    )

    # Arbitrary QFT + continuous rotations.
    c = ketrs.Circuit(3).ry(0.7, 0).rx(-0.4, 1).extend(ketrs.library.qft(3))
    ct = c.optimize(basis="clifford+t", eps=1e-4)
    assert set(ct.gate_counts().keys()).issubset(ALLOWED_CLIFFORD_T)
    sv_exact = ketrs.Statevector.from_circuit(c)
    sv_ct = ketrs.Statevector.from_circuit(ct)
    assert np.max(np.abs(sv_exact.amplitudes() - sv_ct.amplitudes())) < 3e-3

    # Alias and validation.
    ct2 = c.optimize(basis="clifford_t", eps=1e-3)
    assert set(ct2.gate_counts().keys()).issubset(ALLOWED_CLIFFORD_T)

    # Level 0 + clifford+t still synthesizes to Clifford+T.
    ct0 = ketrs.Circuit(1).rz(0.37, 0).optimize(level=0, basis="clifford+t", eps=1e-4)
    assert set(ct0.gate_counts().keys()).issubset(ALLOWED_CLIFFORD_T)

    with pytest.raises(ValueError):
        c.optimize(basis="clifford+t", eps=0.0)
    with pytest.raises(ValueError):
        c.optimize(basis="clifford+t", eps=1e-12)
    with pytest.raises(ValueError):
        c.optimize(basis="clifford+t", eps=0.7)
    with pytest.raises(ValueError):
        c.optimize(basis="unknown")


def test_review_regressions_python():
    # Negative power on non-unitary circuit raises ValueError (never panics).
    non_u = ketrs.Circuit(1).h(0).measure_all()
    with pytest.raises(ValueError):
        _ = non_u**-2

    # ResourceEstimate supports value equality.
    c = ketrs.Circuit(2).h(0).cx(0, 1).t(1)
    assert c.estimate_resources() == c.estimate_resources()
    assert c.estimate_resources(eps=1e-6) != c.estimate_resources(eps=1e-10)

    # Large repeat round-trips cleanly through QASM 3 in O(1).
    big = ketrs.Circuit(1).h(0) * 1_000_000_000
    qasm = big.to_qasm()
    parsed = ketrs.from_qasm(qasm)
    assert len(parsed) == 1
    assert parsed.estimate_resources().total_gates == 1_000_000_000
