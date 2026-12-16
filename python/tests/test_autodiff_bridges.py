"""Tests for multi-parameter linear expressions, uniform batched/multi-observable
adjoint gradients across Statevector / GpuStatevector / MPS, and the
ketrs.pennylane / ketrs.jax / ketrs.torch / ketrs.qiskit bridges.
"""

from __future__ import annotations

import numpy as np
import pytest

import ketrs
from ketrs.pennylane import from_pennylane, pauli_sum_from_pennylane


def _sample_ansatz():
    circ = ketrs.Circuit(3)
    a, b, c = circ.parameters(3)
    circ.ry(2.0 * a - 0.5 * b + 0.1, 0)
    circ.cx(0, 1)
    circ.rz(b + 1.5 * c - 0.2, 1)
    circ.rzz(0.5 * a + c, 1, 2)
    circ.cry(a - c + 0.3, 0, 2)
    circ.cp(a + b, 1, 2)
    return circ


def test_multi_parameter_arithmetic_and_properties():
    circ = ketrs.Circuit(2)
    a, b = circ.parameters(2)
    expr = 2.0 * a - 0.5 * b + 0.25
    assert expr.offset == pytest.approx(0.25)
    assert expr.terms == [(0, 2.0), (1, -0.5)]
    with pytest.raises(ValueError, match="multi-parameter"):
        _ = expr.index
    with pytest.raises(ValueError, match="multi-parameter"):
        _ = expr.scale

    cancelled = (a + b) - a
    assert cancelled.index == 1
    assert cancelled.scale == pytest.approx(1.0)
    assert cancelled.offset == pytest.approx(0.0)

    with pytest.raises(ZeroDivisionError):
        _ = a / 0.0

    # Empty batch with wrong column count must still validate n_parameters.
    sv = ketrs.Statevector(2)
    with pytest.raises(ValueError, match="columns"):
        sv.expectation_gradient_batch(circ, np.empty((0, 99), dtype=np.float64), "ZZ")


def test_uniform_gradients_statevector_and_mps():
    circ = _sample_ansatz()
    h0 = ketrs.PauliSum([("ZZI", 0.7), ("IXZ", -0.4)])
    h1 = ketrs.PauliSum([("IZZ", -0.5), ("YYI", 0.3)])
    params = [0.35, -0.7, 1.15]
    batch = np.array([[0.1, 0.2, 0.3], [-0.4, 0.6, -0.8], [0.9, -0.3, 0.5]])

    sv = ketrs.Statevector(3)
    mps = ketrs.MPS(3, max_bond=32, cutoff=0.0)

    v_sv, g_sv = sv.expectation_gradient(circ, params, h0)
    v_mps, g_mps = mps.expectation_gradient(circ, params, h0)
    assert v_mps == pytest.approx(v_sv, abs=1e-11)
    np.testing.assert_allclose(g_mps, g_sv, atol=1e-10)

    vs_sv, jac_sv = sv.expectations_gradient(circ, params, [h0, h1])
    vs_mps, jac_mps = mps.expectations_gradient(circ, params, [h0, h1])
    assert vs_sv.shape == (2,)
    assert jac_sv.shape == (2, 3)
    np.testing.assert_allclose(vs_mps, vs_sv, atol=1e-11)
    np.testing.assert_allclose(jac_mps, jac_sv, atol=1e-10)

    bv_sv, bg_sv = sv.expectation_gradient_batch(circ, batch, h0)
    bv_mps, bg_mps = mps.expectation_gradient_batch(circ, batch, h0)
    assert bv_sv.shape == (3,)
    assert bg_sv.shape == (3, 3)
    np.testing.assert_allclose(bv_mps, bv_sv, atol=1e-11)
    np.testing.assert_allclose(bg_mps, bg_sv, atol=1e-10)

    if hasattr(ketrs, "GpuStatevector") and ketrs.gpu_device() is not None:
        gpu = ketrs.GpuStatevector(3)
        v0_g, g0_g = gpu.expectation_gradient(circ, params, h0)
        v1_g, g1_g = gpu.expectation_gradient(circ, params, h1)
        vs_g, jac_g = gpu.expectations_gradient(circ, params, [h0, h1])
        np.testing.assert_allclose(vs_g, [v0_g, v1_g], atol=1e-6)
        np.testing.assert_allclose(jac_g, np.vstack([g0_g, g1_g]), atol=1e-6)

        bv_g, bg_g = gpu.expectation_gradient_batch(circ, batch, h0)
        for k, bp in enumerate(batch):
            vk, gk = gpu.expectation_gradient(circ, bp.tolist(), h0)
            assert bv_g[k] == pytest.approx(vk, abs=1e-6)
            np.testing.assert_allclose(bg_g[k], gk, atol=1e-6)


def test_qiskit_multi_parameter_linear_expression():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter as QParam

    from ketrs.qiskit import from_qiskit

    a, b = QParam("a"), QParam("b")
    qc = QuantumCircuit(2)
    qc.ry(2 * a - 0.5 * b + 0.1, 0)
    qc.cx(0, 1)
    qc.rz(a + b, 1)

    circ = from_qiskit(qc)
    # Match Qiskit's qc.parameters order.
    vals = [0.4, -0.7]
    bound_qc = qc.assign_parameters(dict(zip(qc.parameters, vals)))
    sv_ketrs = ketrs.Statevector.from_circuit(circ.bind(vals))
    sv_ref = ketrs.Statevector.from_circuit(from_qiskit(bound_qc))
    np.testing.assert_allclose(sv_ketrs.amplitudes(), sv_ref.amplitudes(), atol=1e-12)


# --- Lightweight PennyLane duck-type fakes so ketrs.pennylane is tested
#     even when pennylane isn't installed in the dev venv. ---

class _FakeOp:
    def __init__(self, name, wires, parameters=(), hyperparameters=None, base=None, control_wires=None, control_values=None):
        self.name = name
        self.wires = list(wires)
        self.parameters = list(parameters)
        self.hyperparameters = hyperparameters or {}
        if base is not None:
            self.base = base
        if control_wires is not None:
            self.control_wires = list(control_wires)
        if control_values is not None:
            self.control_values = list(control_values)


class Adjoint(_FakeOp):
    def __init__(self, base):
        super().__init__(f"Adjoint({base.name})", base.wires, base.parameters, base=base)


class Controlled(_FakeOp):
    def __init__(self, base, control_wires, control_values=None):
        super().__init__(
            f"C({base.name})",
            list(control_wires) + list(base.wires),
            base.parameters,
            base=base,
            control_wires=control_wires,
            control_values=control_values,
        )


class _FakeTape:
    def __init__(self, operations, wires):
        self.operations = operations
        self.wires = wires


class SProd:
    def __init__(self, scalar, base):
        self.scalar = scalar
        self.base = base
        self.wires = base.wires


class Prod:
    def __init__(self, *operands):
        self.operands = list(operands)
        self.wires = sorted({w for op in operands for w in op.wires})


class Sum:
    def __init__(self, *operands):
        self.operands = list(operands)
        self.wires = sorted({w for op in operands for w in op.wires})


class LinearCombination:
    def __init__(self, coeffs, ops):
        self.coeffs = coeffs
        self.ops = ops
        self.wires = sorted({w for op in ops for w in op.wires})


def test_from_pennylane_and_observable_conversion():
    tape = _FakeTape(
        operations=[
            _FakeOp("Hadamard", ["a"]),
            _FakeOp("CNOT", ["a", "b"]),
            _FakeOp("Rot", ["b"], [0.2, 0.5, -0.3]),
            _FakeOp("PauliRot", ["a", "b"], [0.4], hyperparameters={"pauli_word": "XZ"}),
            Adjoint(_FakeOp("T", ["a"])),
            Controlled(_FakeOp("RY", ["b"], [0.6]), control_wires=["a"], control_values=[0]),
        ],
        wires=["a", "b"],
    )
    circ = from_pennylane(tape)
    assert circ.n_qubits == 2

    ref = ketrs.Circuit(2)
    ref.h(0).cx(0, 1).rz(0.2, 1).ry(0.5, 1).rz(-0.3, 1)
    # PauliRot("XZ", wires=[q0, q1]) -> X on q0 (rightmost), Z on q1 (leftmost) = "ZX"
    ref.pauli_rotation(0.4, "ZX")
    ref.tdg(0)
    ref.x(0).cry(0.6, 0, 1).x(0)

    s1 = ketrs.Statevector.from_circuit(circ)
    s2 = ketrs.Statevector.from_circuit(ref)
    np.testing.assert_allclose(s1.amplitudes(), s2.amplitudes(), atol=1e-12)

    ham = Sum(
        SProd(0.5, Prod(_FakeOp("PauliX", ["a"]), _FakeOp("PauliZ", ["b"]))),
        LinearCombination([-0.25], [_FakeOp("PauliY", ["b"])]),
    )
    ps = pauli_sum_from_pennylane(ham, wires=["a", "b"])
    ref_ps = ketrs.PauliSum([("ZX", 0.5), ("YI", -0.25)])
    assert s1.expectation(ps) == pytest.approx(s1.expectation(ref_ps), abs=1e-12)

    # Integer wires with wires=None must map wire k -> qubit k consistently.
    int_tape = _FakeTape(
        operations=[_FakeOp("PauliX", [2])],
        wires=[0, 1, 2],
    )
    int_circ = from_pennylane(int_tape)
    z2 = pauli_sum_from_pennylane(_FakeOp("PauliZ", [2]))
    assert ketrs.Statevector.from_circuit(int_circ).expectation(z2) == pytest.approx(-1.0)

    # Non-integer observable wires require explicit `wires=`.
    with pytest.raises(ValueError, match="wires="):
        pauli_sum_from_pennylane(_FakeOp("PauliZ", ["a"]))

    # Adjoint of non-unitary Reset raises ValueError instead of panicking.
    with pytest.raises(ValueError, match="non-unitary"):
        from_pennylane([Adjoint(_FakeOp("Reset", [0]))])

    # ResetError is a stochastic channel and must not be lowered to deterministic reset.
    with pytest.raises(NotImplementedError):
        from_pennylane([_FakeOp("ResetError", [0], [0.1, 0.2])])

    # control_values handles bitstrings ("01") and numpy bool/int arrays.
    mcx_str = _FakeOp("MultiControlledX", [0, 1, 2], hyperparameters={"control_values": "01"})
    mcx_arr = _FakeOp("MultiControlledX", [0, 1, 2], control_values=np.array([False, True]))
    c_str = from_pennylane([_FakeOp("PauliX", [1]), mcx_str], wires=[0, 1, 2])
    c_arr = from_pennylane([_FakeOp("PauliX", [1]), mcx_arr], wires=[0, 1, 2])
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(c_str).amplitudes(),
        ketrs.Statevector.from_circuit(c_arr).amplitudes(),
        atol=1e-12,
    )
    assert ketrs.Statevector.from_circuit(c_str).expectation("ZII") == pytest.approx(-1.0)

    # PauliRot word/wire length mismatch raises ValueError.
    with pytest.raises(ValueError, match="length"):
        from_pennylane([_FakeOp("PauliRot", [0, 1], [0.5], hyperparameters={"pauli_word": "X"})])
