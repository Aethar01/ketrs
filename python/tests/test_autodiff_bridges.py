"""Tests for multi-parameter linear expressions, uniform batched/multi-observable
adjoint gradients across Statevector / GpuStatevector / MPS, and the
ketrs.pennylane / ketrs.jax / ketrs.torch / ketrs.qiskit bridges.
"""

from __future__ import annotations

import ketrs
import numpy as np
import pytest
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

    # Empty batch with wrong column count must still validate n_parameters,
    # and empty batch with mismatched qubit count must still raise.
    sv = ketrs.Statevector(2)
    with pytest.raises(ValueError, match="columns"):
        sv.expectation_gradient(circ, np.empty((0, 99), dtype=np.float64), "ZZ")
    sv3 = ketrs.Statevector(3)
    with pytest.raises(ValueError):
        sv3.expectation_gradient(circ, np.empty((0, 2), dtype=np.float64), "ZZZ")

    # Plain Python list of 0-D NumPy scalars must be treated as 1-D, not 2-D!
    c2 = ketrs.Circuit(2)
    p0, p1 = c2.parameters(2)
    c2.ry(p0, 0).cx(0, 1).rz(p1, 1)
    v_arr, g_arr = sv.expectation_gradient(c2, np.array([0.3, -0.5]), "ZZ")
    v_lst, g_lst = sv.expectation_gradient(
        c2, [np.float64(0.3), np.float64(-0.5)], "ZZ"
    )
    assert v_lst == pytest.approx(v_arr, abs=1e-12)
    np.testing.assert_allclose(g_lst, g_arr, atol=1e-12)

    # 1-D NumPy array of observable labels returns (2,), and bool coeffs are not PauliSum pairs.
    sv_b = ketrs.Statevector.from_circuit(c2.bind([0.3, -0.5]))
    np.testing.assert_allclose(
        sv_b.expectation(np.array(["ZZ", "XI"])),
        [sv_b.expectation("ZZ"), sv_b.expectation("XI")],
        atol=1e-12,
    )
    with pytest.raises(TypeError):
        sv_b.expectation([("ZZ", True), ("XI", 0.5)])
    with pytest.raises(TypeError):
        sv_b.expectation(iter(["ZZ", "XI"]))
    c0 = ketrs.Circuit(2).h(0)
    with pytest.raises(TypeError):
        sv.expectation_gradient(c0, "", "ZZ")


def test_uniform_gradients_statevector_and_mps():
    circ = _sample_ansatz()
    h0 = ketrs.PauliSum([("ZZI", 0.7), ("IXZ", -0.4)])
    h1 = ketrs.PauliSum([("IZZ", -0.5), ("YYI", 0.3)])
    params = [0.35, -0.7, 1.15]
    batch = np.array([[0.1, 0.2, 0.3], [-0.4, 0.6, -0.8], [0.9, -0.3, 0.5]])

    sv = ketrs.Statevector(3)
    mps = ketrs.MPS(3, max_bond=32, cutoff=0.0)

    # Unified expectation(single) vs expectation(list) across engines.
    sv_b = ketrs.Statevector.from_circuit(circ.bind(params))
    dm_b = ketrs.DensityMatrix.from_circuit(circ.bind(params))
    mps_b = ketrs.MPS.from_circuit(circ.bind(params), max_bond=32, cutoff=0.0)
    stab = ketrs.StabilizerState.from_circuit(ketrs.Circuit(3).h(0).cx(0, 1).cx(1, 2))
    assert isinstance(sv_b.expectation(h0), float)
    assert isinstance(sv_b.expectation([("ZZI", 0.7), ("IXZ", -0.4)]), float)
    for eng in (sv_b, dm_b, mps_b):
        pair = eng.expectation([h0, h1])
        assert pair.shape == (2,)
        np.testing.assert_allclose(
            pair, [sv_b.expectation(h0), sv_b.expectation(h1)], atol=1e-11
        )
    np.testing.assert_allclose(
        stab.expectation(["ZZI", "IZZ", "XXX"]), [1.0, 1.0, 1.0], atol=1e-12
    )

    # Unified expectation_gradient: all 4 (1D|2D) x (single|list) combinations!
    v_sv, g_sv = sv.expectation_gradient(circ, params, h0)
    v_mps, g_mps = mps.expectation_gradient(circ, params, h0)
    assert isinstance(v_sv, float)
    assert v_mps == pytest.approx(v_sv, abs=1e-11)
    np.testing.assert_allclose(g_mps, g_sv, atol=1e-10)

    vs_sv, jac_sv = sv.expectation_gradient(circ, params, [h0, h1])
    vs_mps, jac_mps = mps.expectation_gradient(circ, params, [h0, h1])
    assert vs_sv.shape == (2,)
    assert jac_sv.shape == (2, 3)
    np.testing.assert_allclose(vs_mps, vs_sv, atol=1e-11)
    np.testing.assert_allclose(jac_mps, jac_sv, atol=1e-10)

    bv_sv, bg_sv = sv.expectation_gradient(circ, batch, h0)
    bv_mps, bg_mps = mps.expectation_gradient(circ, batch, h0)
    assert bv_sv.shape == (3,)
    assert bg_sv.shape == (3, 3)
    np.testing.assert_allclose(bv_mps, bv_sv, atol=1e-11)
    np.testing.assert_allclose(bg_mps, bg_sv, atol=1e-10)

    bmv_sv, bmg_sv = sv.expectation_gradient(circ, batch, [h0, h1])
    bmv_mps, bmg_mps = mps.expectation_gradient(circ, batch, [h0, h1])
    assert bmv_sv.shape == (3, 2)
    assert bmg_sv.shape == (3, 2, 3)
    np.testing.assert_allclose(bmv_sv[:, 0], bv_sv, atol=1e-12)
    np.testing.assert_allclose(bmg_sv[:, 0, :], bg_sv, atol=1e-12)
    np.testing.assert_allclose(bmv_mps, bmv_sv, atol=1e-11)
    np.testing.assert_allclose(bmg_mps, bmg_sv, atol=1e-10)

    if hasattr(ketrs, "GpuStatevector") and ketrs.gpu_device() is not None:
        gpu = ketrs.GpuStatevector(3)
        v0_g, g0_g = gpu.expectation_gradient(circ, params, h0)
        v1_g, g1_g = gpu.expectation_gradient(circ, params, h1)
        vs_g, jac_g = gpu.expectation_gradient(circ, params, [h0, h1])
        np.testing.assert_allclose(vs_g, [v0_g, v1_g], atol=1e-6)
        np.testing.assert_allclose(jac_g, np.vstack([g0_g, g1_g]), atol=1e-6)

        bv_g, bg_g = gpu.expectation_gradient(circ, batch, h0)
        for k, bp in enumerate(batch):
            vk, gk = gpu.expectation_gradient(circ, bp.tolist(), h0)
            assert bv_g[k] == pytest.approx(vk, abs=1e-6)
            np.testing.assert_allclose(bg_g[k], gk, atol=1e-6)


def test_qiskit_multi_parameter_linear_expression():
    from ketrs.qiskit import from_qiskit
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter as QParam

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
    def __init__(
        self,
        name,
        wires,
        parameters=(),
        hyperparameters=None,
        base=None,
        control_wires=None,
        control_values=None,
    ):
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
        super().__init__(
            f"Adjoint({base.name})", base.wires, base.parameters, base=base
        )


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
            _FakeOp(
                "PauliRot", ["a", "b"], [0.4], hyperparameters={"pauli_word": "XZ"}
            ),
            Adjoint(_FakeOp("T", ["a"])),
            Controlled(
                _FakeOp("RY", ["b"], [0.6]), control_wires=["a"], control_values=[0]
            ),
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
    assert ketrs.Statevector.from_circuit(int_circ).expectation(z2) == pytest.approx(
        -1.0
    )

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
    mcx_str = _FakeOp(
        "MultiControlledX", [0, 1, 2], hyperparameters={"control_values": "01"}
    )
    mcx_arr = _FakeOp(
        "MultiControlledX", [0, 1, 2], control_values=np.array([False, True])
    )
    c_str = from_pennylane([_FakeOp("PauliX", [1]), mcx_str], wires=[0, 1, 2])
    c_arr = from_pennylane([_FakeOp("PauliX", [1]), mcx_arr], wires=[0, 1, 2])
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(c_str).amplitudes(),
        ketrs.Statevector.from_circuit(c_arr).amplitudes(),
        atol=1e-12,
    )
    assert ketrs.Statevector.from_circuit(c_str).expectation("ZII") == pytest.approx(
        -1.0
    )

    # PauliRot word/wire length mismatch raises ValueError.
    with pytest.raises(ValueError, match="length"):
        from_pennylane(
            [_FakeOp("PauliRot", [0, 1], [0.5], hyperparameters={"pauli_word": "X"})]
        )


def test_from_pennylane_parametric_conversion():
    # 1. Explicit parametric=True on a tape promotes rotation angles to Parameters,
    #    including inside Adjoint and Controlled wrappers.
    tape = _FakeTape(
        operations=[
            _FakeOp("RY", [0], [0.3]),
            _FakeOp("CNOT", [0, 1]),
            Adjoint(_FakeOp("RZ", [1], [0.7])),
            Controlled(_FakeOp("RX", [1], [0.5]), control_wires=[0]),
        ],
        wires=[0, 1],
    )
    pcirc = from_pennylane(tape, parametric=True)
    assert pcirc.n_parameters == 3
    vals = [0.3, 0.7, 0.5]
    bound_ref = from_pennylane(tape, parametric=False)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(pcirc.bind(vals)).amplitudes(),
        ketrs.Statevector.from_circuit(bound_ref).amplitudes(),
        atol=1e-12,
    )
    val, grad = ketrs.Statevector(2).expectation_gradient(pcirc, vals, "ZZ")
    assert grad.shape == (3,)
    assert val == pytest.approx(
        ketrs.Statevector.from_circuit(bound_ref).expectation("ZZ"), abs=1e-12
    )

    # 2. Auto mode preserves requires_grad=True scalars and ketrs.Parameter expressions.
    class _TrainableScalar:
        requires_grad = True

        def __init__(self, v):
            self._v = float(v)

        def __array__(self, dtype=None):
            return np.asarray(self._v, dtype=dtype)

    auto_tape = _FakeTape(
        operations=[
            _FakeOp("RY", [0], [_TrainableScalar(0.4)]),
            _FakeOp("RZ", [0], [0.9]),  # constant float stays bound!
        ],
        wires=[0],
    )
    auto_circ = from_pennylane(auto_tape)
    assert auto_circ.n_parameters == 1
    ref_auto = ketrs.Circuit(1).ry(0.4, 0).rz(0.9, 0)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(auto_circ.bind([0.4])).amplitudes(),
        ketrs.Statevector.from_circuit(ref_auto).amplitudes(),
        atol=1e-12,
    )

    # 3. Direct ketrs.Parameter affine expressions in a PennyLane op list survive intact.
    tmp = ketrs.Circuit(2)
    a, b = tmp.parameters(2)
    sym_circ = from_pennylane(
        [
            _FakeOp("RY", [0], [2.0 * a - 0.5 * b + 0.1]),
            _FakeOp("CNOT", [0, 1]),
            _FakeOp("RZ", [1], [a + b]),
        ],
        wires=[0, 1],
    )
    assert sym_circ.n_parameters == 2
    ref_sym = (
        ketrs.Circuit(2).ry(2.0 * 0.4 - 0.5 * (-0.7) + 0.1, 0).cx(0, 1).rz(0.4 - 0.7, 1)
    )
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(sym_circ.bind([0.4, -0.7])).amplitudes(),
        ketrs.Statevector.from_circuit(ref_sym).amplitudes(),
        atol=1e-12,
    )

    # 4. Pre-existing Parameter index + earlier requires_grad scalar must NOT collide!
    mixed_circ = from_pennylane(
        [
            _FakeOp("RX", [0], [_TrainableScalar(0.2)]),
            _FakeOp("RY", [1], [a]),  # index 0 already taken!
        ],
        wires=[0, 1],
    )
    assert mixed_circ.n_parameters == 2  # 0 (a), 1 (trainable)
    ref_mixed = ketrs.Circuit(2).rx(0.2, 0).ry(0.5, 1)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(mixed_circ.bind([0.5, 0.2])).amplitudes(),
        ketrs.Statevector.from_circuit(ref_mixed).amplitudes(),
        atol=1e-12,
    )

    # 5. parametric=False must reject purely symbolic ketrs.Parameter.
    with pytest.raises(ValueError, match="parametric=False"):
        from_pennylane([_FakeOp("RY", [0], [a])], wires=[0], parametric=False)

    # 6. _ParamBox / _ParamArray support left-hand NumPy scaling without ufunc hijacking.
    from ketrs.pennylane import _ParamArray, _ParamBox

    pa = _ParamArray(np.array([_ParamBox(a), _ParamBox(b)], dtype=object))
    scaled = np.array([2.0, -3.0]) * pa
    assert isinstance(scaled, _ParamArray)
    assert scaled[0].expr.terms == [(0, 2.0)]
    assert scaled[1].expr.terms == [(1, -3.0)]
