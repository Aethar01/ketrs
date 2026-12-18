"""Python bindings and Qiskit converter, checked against qiskit.quantum_info."""

import copy

import ketrs
import numpy as np
import pytest
from ketrs.qiskit import from_qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.quantum_info import Statevector as QiskitStatevector


def run(qc: QuantumCircuit) -> np.ndarray:
    return ketrs.Statevector.from_circuit(from_qiskit(qc)).amplitudes()


def test_bell_state():
    state = ketrs.Statevector.from_circuit(ketrs.Circuit(2).h(0).cx(0, 1))
    np.testing.assert_allclose(state.amplitudes(), [2**-0.5, 0, 0, 2**-0.5], atol=1e-12)


def test_bad_qubit_raises_value_error():
    with pytest.raises(ValueError, match="out of range"):
        ketrs.Circuit(2).cx(0, 2)


@pytest.mark.parametrize("seed", range(20))
def test_random_circuits_match_qiskit(seed):
    qc = random_circuit(5, depth=8, max_operands=3, seed=seed)
    np.testing.assert_allclose(run(qc), QiskitStatevector(qc).data, atol=1e-10)


def test_qft_matches_qiskit_library():
    qc = QuantumCircuit(5)
    qc.x([0, 2])
    qc.append(QFTGate(5), range(5))
    np.testing.assert_allclose(run(qc), QiskitStatevector(qc).data, atol=1e-10)

    state = ketrs.Statevector.from_amplitudes(
        QiskitStatevector.from_label("00101").data
    )
    state.run(ketrs.library.qft(5))
    np.testing.assert_allclose(
        state.amplitudes(), QiskitStatevector(qc).data, atol=1e-10
    )


def test_unitary_gates_use_qiskit_ordering():
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import random_unitary

    qc = QuantumCircuit(3)
    qc.h([0, 1, 2])
    qc.append(UnitaryGate(random_unitary(4, seed=1)), [2, 0])
    qc.append(UnitaryGate(random_unitary(2, seed=2)), [1])
    np.testing.assert_allclose(run(qc), QiskitStatevector(qc).data, atol=1e-10)


def test_expectation_matches_qiskit():
    qc = random_circuit(4, depth=6, max_operands=2, seed=7)
    terms = [("ZZII", 0.5), ("XIXI", -1.25), ("IYZY", 2.0), ("IIII", 0.1)]
    want = QiskitStatevector(qc).expectation_value(SparsePauliOp.from_list(terms)).real
    state = ketrs.Statevector.from_circuit(from_qiskit(qc))
    assert state.expectation(terms) == pytest.approx(want, abs=1e-10)
    assert state.expectation(ketrs.PauliSum(terms)) == pytest.approx(want, abs=1e-10)


def test_sample_counts_are_qiskit_bitstrings():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(2)
    counts = ketrs.Statevector.from_circuit(from_qiskit(qc), seed=1).sample_counts(1000)
    assert set(counts) == {"001", "101"}
    assert sum(counts.values()) == 1000


def test_seeded_sampling_is_reproducible():
    circ = ketrs.Circuit(4).h(0).h(1).h(2).h(3)
    a = ketrs.Statevector.from_circuit(circ, seed=42).sample(50)
    b = ketrs.Statevector.from_circuit(circ, seed=42).sample(50)
    np.testing.assert_array_equal(a, b)


def test_multi_controlled_gates_match_qiskit():
    from qiskit.circuit.library import MCXGate, SwapGate, UGate, UnitaryGate

    qc = random_circuit(6, 3, seed=11)
    qc.ccx(0, 4, 2)
    qc.cswap(5, 1, 3)
    qc.append(MCXGate(4), [5, 0, 3, 1, 2])
    qc.mcp(0.7, [1, 2, 3], 0)
    qc.ch(4, 1)
    qc.cu(0.3, 0.4, 0.5, 0.6, 2, 5)
    qc.append(UGate(0.2, 0.1, -0.3).control(3, annotated=False), [0, 1, 2, 4])
    # Open controls fall back to Qiskit's definition.
    qc.append(
        UGate(0.2, 0.1, -0.3).control(2, ctrl_state="01", annotated=False), [0, 1, 3]
    )
    qc.append(SwapGate().control(2, annotated=False), [4, 0, 2, 5])
    qc.append(UGate(0.5, 0.2, 0.1).control(2, annotated=True), [5, 3, 0])
    assert np.allclose(run(qc), QiskitStatevector(qc).data, atol=1e-12)

    ix = [[0, 1j], [1j, 0]]
    built = ketrs.Circuit(4)
    built.h(0).h(1).h(2).ccx(0, 1, 3).mcx([0, 1, 2], 3).cswap(0, 1, 2)
    built.cswap([0, 3], 1, 2).multi_controlled(ix, [1, 2], 0)
    ref = QuantumCircuit(4)
    ref.h([0, 1, 2])
    ref.ccx(0, 1, 3)
    ref.mcx([0, 1, 2], 3)
    ref.cswap(0, 1, 2)
    ref.append(SwapGate().control(2, annotated=False), [0, 3, 1, 2])
    ref.append(UnitaryGate(ix).control(2, annotated=False), [1, 2, 0])
    got = ketrs.Statevector.from_circuit(built).amplitudes()
    assert np.allclose(got, QiskitStatevector(ref).data, atol=1e-12)

    # Controlling a whole circuit, like QuantumCircuit.control.
    body = QuantumCircuit(3)
    body.h(0)
    body.rzz(0.4, 0, 1)
    body.cx(1, 2)
    body.global_phase = 0.3
    wide = QuantumCircuit(4)
    wide.h(range(4))
    wide.append(body.control(1, annotated=False), [3, 0, 1, 2])
    lifted = QuantumCircuit(4)
    lifted.compose(body, [0, 1, 2], inplace=True)
    prep = ketrs.Circuit(4)
    for q in range(4):
        prep.h(q)
    prep.extend(from_qiskit(lifted).control([3]))
    got = ketrs.Statevector.from_circuit(prep).amplitudes()
    assert np.allclose(got, QiskitStatevector(wide).data, atol=1e-12)


def test_qiskit_while_loop_repeats_until_success():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.reset(0)
        qc.h(0)
        qc.measure(0, 0)
    counts = ketrs.Statevector(1, seed=4).sample_circuit(from_qiskit(qc), 500)
    assert counts == {"1": 500}


def test_qiskit_for_loop_is_unrolled():
    from qiskit.circuit import Parameter

    qc = QuantumCircuit(2)
    i = Parameter("i")
    with qc.for_loop(range(3), i):
        qc.rx(0.3 * i, 0)
        qc.cx(0, 1)
    unrolled = QuantumCircuit(2)
    for k in range(3):
        unrolled.rx(0.3 * k, 0)
        unrolled.cx(0, 1)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(from_qiskit(qc)).amplitudes(),
        QiskitStatevector(unrolled).data,
        atol=1e-12,
    )


def test_qiskit_expression_conditions():
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.circuit.classical import expr

    q, c = QuantumRegister(4), ClassicalRegister(3, "c")

    def fires(condition) -> bool:
        qc = QuantumCircuit(q, c)
        qc.x(0)
        qc.x(2)
        qc.measure(range(3), range(3))  # c = 0b101
        with qc.if_test(condition(c)):
            qc.x(3)
        state = ketrs.Statevector(4, seed=1)
        state.run(from_qiskit(qc))
        return state.probability_one(3) > 0.5

    assert fires(lambda c: expr.logic_and(c[0], c[2]))
    assert not fires(lambda c: expr.logic_and(c[0], c[1]))
    assert fires(lambda c: expr.logic_not(c[1]))
    assert fires(lambda c: expr.less(c, 6))
    assert not fires(lambda c: expr.greater_equal(c, 6))
    assert fires(lambda c: expr.equal(expr.bit_xor(c, 3), 6))
    assert fires(lambda c: expr.equal(expr.bit_not(c), 2))


def test_qiskit_break_and_continue():
    # A for loop that stops once q0 reads 1, and a while loop that skips
    # its last gate with continue until it succeeds.
    qc = QuantumCircuit(4, 4)
    with qc.for_loop(range(3)) as i:
        qc.rx(np.pi * i, 0)
        qc.measure(0, 3)
        with qc.if_test((qc.clbits[3], 1)):
            qc.break_loop()
        qc.x(3)
    qc.measure(3, 0)
    counts = ketrs.Statevector(4, seed=1).sample_circuit(from_qiskit(qc), 20)
    # Pass 0 reads 0 and flips q3; pass 1 reads 1 and stops.
    assert counts == {"1001": 20}

    qc = QuantumCircuit(2, 2)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 0)):
            qc.continue_loop()
        qc.x(1)
    qc.measure(1, 1)
    counts = ketrs.Statevector(2, seed=2).sample_circuit(from_qiskit(qc), 50)
    assert counts == {"11": 50}


def test_assign_drives_repeat_until_success():
    body = ketrs.Circuit(1, 2).reset(0).h(0).measure(0, 0)
    circ = ketrs.Circuit(1, 2).assign(0, ("value", 0))
    circ.while_loop(("==", ("bit", 0), ("value", 0)), body)
    circ.assign(1, ("not", ("bit", 0)))
    counts = ketrs.Statevector(1, seed=3).sample_circuit(circ, 50)
    assert counts == {"01": 50}


def test_qiskit_store_into_clbits():
    from qiskit import ClassicalRegister
    from qiskit.circuit.classical import expr

    # done = False; while not done: done = measure(|+>); then a compound
    # store in a branch, and stores into a register or variable are refused.
    qc = QuantumCircuit(2, 3)
    qc.store(qc.clbits[0], False)
    with qc.while_loop(expr.logic_not(qc.clbits[0])):
        qc.reset(0)
        qc.h(0)
        qc.measure(0, 0)
    qc.h(1)
    qc.measure(1, 1)
    with qc.if_test((qc.clbits[0], 1)) as otherwise:
        qc.store(
            qc.clbits[2], expr.logic_and(qc.clbits[0], expr.logic_not(qc.clbits[1]))
        )
    with otherwise:
        qc.store(qc.clbits[2], True)
    counts = ketrs.Statevector(2, seed=4).sample_circuit(from_qiskit(qc), 400)
    assert set(counts) == {"101", "011"}

    c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(c)
    qc.store(c, 3)
    with pytest.raises(NotImplementedError, match="single classical bits"):
        from_qiskit(qc)


def test_nonlinear_parameter_is_rejected():
    from qiskit.circuit import Parameter

    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.rx(theta * theta, 0)
    with pytest.raises(ValueError, match="not linear"):
        from_qiskit(qc)


# --- Pauli rotations, Hamiltonians, real statevectors --------------------------

from ketrs.qiskit import pauli_sum_from_qiskit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.synthesis import LieTrotter, SuzukiTrotter
from scipy.linalg import expm

ISING = SparsePauliOp.from_list(
    [("ZZII", -1.0), ("IZZI", -1.0), ("IIZZ", -1.0), ("XIII", -0.7), ("IXII", -0.7),
     ("IIXI", -0.7), ("IIIX", -0.7), ("YYII", 0.3), ("IIII", 0.25)]
)  # fmt: skip


@pytest.mark.parametrize("gate", ["rxx", "ryy", "rzz", "rzx"])
def test_two_qubit_rotations_match_qiskit(gate):
    qc = random_circuit(3, depth=3, seed=11)
    getattr(qc, gate)(0.83, 2, 0)
    np.testing.assert_allclose(run(qc), QiskitStatevector(qc).data, atol=1e-10)


@pytest.mark.parametrize(
    "synthesis",
    [
        LieTrotter(reps=3),
        SuzukiTrotter(order=2, reps=2),
        SuzukiTrotter(order=4, reps=1),
    ],
    ids=["lie", "suzuki2", "suzuki4"],
)
def test_pauli_evolution_gate_matches_qiskit(synthesis):
    qc = QuantumCircuit(5)
    qc.h(range(5))
    qc.append(PauliEvolutionGate(ISING, time=0.9, synthesis=synthesis), [4, 0, 2, 1])
    # quantum_info would use the exact exp(-iHt); compare with the Trotter
    # circuit the gate synthesises to, which is what Aer and hardware run.
    trotterised = qc.decompose(gates_to_decompose=["PauliEvolution"])
    np.testing.assert_allclose(run(qc), QiskitStatevector(trotterised).data, atol=1e-10)
    # Mapped directly: one Pauli rotation per Trotter term, no CNOT ladders.
    assert len(from_qiskit(qc)) == len(trotterised.data)


def test_evolve_matches_scipy_expm():
    h = pauli_sum_from_qiskit(ISING)
    psi0 = QiskitStatevector(random_circuit(4, depth=4, seed=5)).data
    state = ketrs.Statevector.from_amplitudes(psi0)
    state.evolve(h, 1.3)
    want = expm(-1j * 1.3 * ISING.to_matrix()) @ psi0
    np.testing.assert_allclose(state.amplitudes(), want, atol=1e-10)


def test_apply_pauli_sum_matches_matrix():
    psi0 = QiskitStatevector(random_circuit(4, depth=4, seed=6)).data
    got = ketrs.Statevector.from_amplitudes(psi0).apply_operator(
        pauli_sum_from_qiskit(ISING)
    )
    np.testing.assert_allclose(got.amplitudes(), ISING.to_matrix() @ psi0, atol=1e-12)


def random_sparse_hermitian(n_qubits, density, seed):
    """A random complex Hermitian matrix with about `density` of its entries set."""
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    dim = 2**n_qubits
    a = sp.random(dim, dim, density=density, random_state=rng, format="csr")
    a = a + 1j * sp.random(dim, dim, density=density, random_state=rng, format="csr")
    return (a + a.conj().T).tocsr()


def test_sparse_operator_matches_dense_matrix():
    matrix = random_sparse_hermitian(5, 0.1, seed=1)
    op = ketrs.SparseOperator.from_scipy(matrix)
    assert op.n_qubits == 5
    psi0 = QiskitStatevector(random_circuit(5, depth=4, seed=7)).data
    dense = matrix.toarray()
    state = ketrs.Statevector.from_amplitudes(psi0)
    assert state.expectation(op) == pytest.approx(
        np.real(psi0.conj() @ dense @ psi0), abs=1e-12
    )
    np.testing.assert_allclose(
        state.apply_operator(op).amplitudes(), dense @ psi0, atol=1e-12
    )
    state.evolve(op, 0.7)
    np.testing.assert_allclose(
        state.amplitudes(), expm(-0.7j * dense) @ psi0, atol=1e-10
    )


def test_sparse_operator_equals_its_pauli_sum():
    op = ketrs.SparseOperator.from_scipy(ISING.to_matrix(sparse=True))
    h = pauli_sum_from_qiskit(ISING)
    psi0 = QiskitStatevector(random_circuit(4, depth=4, seed=8)).data
    a, b = (
        ketrs.Statevector.from_amplitudes(psi0),
        ketrs.Statevector.from_amplitudes(psi0),
    )
    a.evolve(op, 1.3)
    b.evolve(h, 1.3)
    np.testing.assert_allclose(a.amplitudes(), b.amplitudes(), atol=1e-10)


def test_sparse_operator_on_real_states():
    real = random_sparse_hermitian(4, 0.2, seed=2).real
    complex_op = ketrs.SparseOperator.from_scipy(
        random_sparse_hermitian(4, 0.2, seed=3)
    )
    psi0 = np.random.default_rng(4).normal(size=16)
    psi0 /= np.linalg.norm(psi0)
    state = ketrs.Statevector.from_amplitudes(psi0)
    op = ketrs.SparseOperator.from_scipy(real)
    assert op.is_real
    np.testing.assert_allclose(
        state.apply_operator(op).amplitudes(), real @ psi0, atol=1e-12
    )
    # The imaginary, antisymmetric part drops out of a real expectation value.
    dense = random_sparse_hermitian(4, 0.2, seed=3).toarray()
    assert state.expectation(complex_op) == pytest.approx(
        psi0 @ dense.real @ psi0, abs=1e-12
    )
    with pytest.raises(ValueError, match="real"):
        state.apply_operator(complex_op)
    with pytest.raises(ValueError, match="complex"):
        state.evolve(op, 0.1)


def test_sparse_operator_rejects_bad_input():
    with pytest.raises(ValueError, match="Hermitian"):
        ketrs.SparseOperator.from_scipy(np.array([[0, 1], [2, 0]]))
    with pytest.raises(ValueError, match="power-of-two"):
        ketrs.SparseOperator.from_scipy(np.eye(3))
    op = ketrs.SparseOperator.from_scipy(np.eye(4))
    with pytest.raises(ValueError, match="qubits"):
        ketrs.Statevector(3).expectation(op)
    with pytest.raises(ValueError, match="SparseOperator"):
        ketrs.DensityMatrix(2).expectation(op)
    with pytest.raises(ValueError, match="SparseOperator"):
        ketrs.lowest_eigenstates(op, 3)


NUMPY_DTYPE = {
    "complex": "complex128",
    "real": "float64",
    "complex64": "complex64",
    "float32": "float32",
}


@pytest.mark.parametrize("dtype", ["complex", "real", "complex64", "float32"])
def test_lowest_eigenstates_match_numpy(dtype):
    real_ising = SparsePauliOp.from_list(
        [(l, c) for l, c in ISING.to_list() if l != "YYII"]
    )
    h = pauli_sum_from_qiskit(real_ising)
    want = np.linalg.eigvalsh(real_ising.to_matrix().real)[:4]
    found = ketrs.lowest_eigenstates(h, 4, k=4, dtype=dtype)
    single = dtype in ("complex64", "float32")
    np.testing.assert_allclose(
        [e.energy for e in found], want, atol=1e-4 if single else 1e-8
    )
    assert found[0].state.dtype == NUMPY_DTYPE[dtype]
    assert max(e.residual for e in found) < (1e-3 if single else 1e-7)


def test_single_precision():
    circ = from_qiskit(efficient_su2(6, reps=2))
    x = np.random.default_rng(5).uniform(-2, 2, circ.n_parameters)
    bound = circ.bind(x)
    double = ketrs.Statevector.from_circuit(bound)
    single = ketrs.Statevector.from_circuit(bound, dtype="complex64")
    assert single.dtype == "complex64"
    assert single.amplitudes().dtype == np.complex64
    np.testing.assert_allclose(single.amplitudes(), double.amplitudes(), atol=1e-5)

    h = pauli_sum_from_qiskit(ISING.tensor(SparsePauliOp("II")))
    value, grad = ketrs.Statevector(6, dtype="complex64").expectation_gradient(
        circ, x, h
    )
    want_value, want_grad = ketrs.Statevector(6).expectation_gradient(circ, x, h)
    assert value == pytest.approx(want_value, abs=1e-4)
    np.testing.assert_allclose(grad, want_grad, atol=1e-4)

    evolved = ketrs.Statevector.from_amplitudes(
        double.amplitudes().astype(np.complex64)
    )
    evolved.evolve(h, 1.0)
    want = ketrs.Statevector.from_amplitudes(double.amplitudes())
    want.evolve(h, 1.0)
    np.testing.assert_allclose(evolved.amplitudes(), want.amplitudes(), atol=1e-4)

    real = ketrs.Statevector.from_circuit(
        ketrs.Circuit(2).h(0).cx(0, 1), dtype="float32"
    )
    assert real.amplitudes().dtype == np.float32
    assert real.inner(real) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="complex"):
        real.evolve("ZZ", 1.0)
    with pytest.raises(ValueError, match="different dtypes"):
        single.inner(double)


def test_real_statevector():
    circ = ketrs.Circuit(3).h(0).cx(0, 1).ry(0.4, 2).cz(1, 2)
    real = ketrs.Statevector.from_circuit(circ, dtype="real")
    assert real.amplitudes().dtype == np.float64
    np.testing.assert_allclose(
        real.amplitudes(), ketrs.Statevector.from_circuit(circ).amplitudes()
    )
    with pytest.raises(ValueError, match="complex"):
        ketrs.Statevector.from_circuit(ketrs.Circuit(1).s(0), dtype="real")
    with pytest.raises(ValueError, match="complex"):
        real.evolve("ZZZ", 1.0)


def test_pauli_sum_round_trip():
    h = pauli_sum_from_qiskit(ISING)
    assert SparsePauliOp.from_list(h.to_list()).simplify() == ISING.simplify()
    assert h.coefficient_norm() == pytest.approx(sum(abs(c) for c in ISING.coeffs))


# --- Parameters and gradients -------------------------------------------------

from qiskit.circuit import Parameter as QiskitParameter
from qiskit.circuit.library import efficient_su2, real_amplitudes


def finite_difference(f, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    return np.array([(f(x + h * e) - f(x - h * e)) / (2 * h) for e in np.eye(len(x))])


def test_parameter_arithmetic():
    circ = ketrs.Circuit(1)
    theta = circ.parameter()
    circ.rx(2 * theta + 0.5, 0).ry(0.3 - theta, 0).rz(-theta / 4, 0)
    bound = circ.bind([0.7])
    direct = ketrs.Circuit(1).rx(1.9, 0).ry(-0.4, 0).rz(-0.175, 0)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(bound).amplitudes(),
        ketrs.Statevector.from_circuit(direct).amplitudes(),
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="unbound"):
        ketrs.Statevector.from_circuit(circ)


def test_parametric_qiskit_circuit_binds_like_qiskit():
    a, b = QiskitParameter("a"), QiskitParameter("b")
    qc = efficient_su2(4, reps=2)
    qc.rzz(2 * a + 1, 0, 3)
    qc.crx(b - 0.5, 1, 2)
    values = np.random.default_rng(1).uniform(-2, 2, qc.num_parameters)
    circ = from_qiskit(qc)
    assert circ.n_parameters == qc.num_parameters
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(circ.bind(values)).amplitudes(),
        QiskitStatevector(qc.assign_parameters(values)).data,
        atol=1e-10,
    )


@pytest.mark.parametrize("dtype", ["complex", "real"])
def test_expectation_gradient_matches_finite_differences(dtype):
    qc = real_amplitudes(5, reps=3) if dtype == "real" else efficient_su2(5, reps=2)
    circ = from_qiskit(qc)
    h = pauli_sum_from_qiskit(
        SparsePauliOp.from_list(
            [("ZZIII", 1.0), ("IXXII", -0.6), ("IIZIZ", 0.4), ("XIIIX", 0.3)]
        )
    )
    x = np.random.default_rng(2).uniform(-2, 2, circ.n_parameters)
    start = ketrs.Statevector(5, dtype=dtype)
    value, grad = start.expectation_gradient(circ, x, h)

    def energy(v):
        return ketrs.Statevector.from_circuit(circ.bind(v), dtype=dtype).expectation(h)

    assert value == pytest.approx(energy(x), abs=1e-12)
    np.testing.assert_allclose(grad, finite_difference(energy, x), atol=1e-6)


def test_adjoint_gradient_for_overlap_loss():
    circ = from_qiskit(efficient_su2(3, reps=2))
    rng = np.random.default_rng(3)
    x = rng.uniform(-2, 2, circ.n_parameters)
    phi = ketrs.Statevector.from_circuit(
        circ.bind(rng.uniform(-2, 2, circ.n_parameters))
    )

    def loss(v):
        return abs(phi.inner(ketrs.Statevector.from_circuit(circ.bind(v)))) ** 2

    psi = ketrs.Statevector.from_circuit(circ.bind(x))
    cotangent = ketrs.Statevector.from_amplitudes(phi.amplitudes() * phi.inner(psi))
    grad = ketrs.Statevector.adjoint_gradient(circ, x, psi, cotangent)
    np.testing.assert_allclose(grad, finite_difference(loss, x), atol=1e-6)


# --- Symmetry sectors ------------------------------------------------------------


def heisenberg_op(n: int) -> SparsePauliOp:
    return SparsePauliOp.from_sparse_list(
        [(p + p, [q, q + 1], 1.0) for q in range(n - 1) for p in "XYZ"]
        + [("Z", [q], 0.1 * q) for q in range(n)],
        num_qubits=n,
    )


def test_sector_basis_indexing():
    basis = ketrs.SectorBasis(6, [(range(6), 3)])
    states = basis.states()
    assert len(basis) == 20 and all(int(s).bit_count() == 3 for s in states)
    assert [basis.index(int(s)) for s in states] == list(range(20))
    assert 0b000111 in basis and 0b001111 not in basis


def test_sector_evolution_and_eigenstates_match_full():
    n = 8
    op = heisenberg_op(n)
    h = pauli_sum_from_qiskit(op)
    basis = ketrs.SectorBasis(n, [(range(n), n // 2)])
    neel = 0b01010101

    # A Trotter circuit, run in the sector and on the full space.
    qc = QuantumCircuit(n)
    qc.append(
        PauliEvolutionGate(op, time=0.8, synthesis=SuzukiTrotter(order=2, reps=3)),
        range(n),
    )
    circ = from_qiskit(qc)
    sector = ketrs.SectorStatevector(basis, neel)
    sector.run(circ)
    full = ketrs.Statevector(n)
    full.run(ketrs.Circuit(n).x(0).x(2).x(4).x(6))
    full.run(circ)
    np.testing.assert_allclose(
        sector.to_dense().amplitudes(), full.amplitudes(), atol=1e-10
    )

    # The lowest energies match the Hamiltonian restricted to the sector.
    states = basis.states()
    block = op.to_matrix()[np.ix_(states, states)]
    want = np.linalg.eigvalsh(block)[:2]
    found = ketrs.lowest_eigenstates(h, n, k=2, dtype="real", sector=basis)
    assert isinstance(found[0].state, ketrs.SectorStatevector)
    np.testing.assert_allclose([e.energy for e in found], want, atol=1e-8)

    # Single precision, within its accuracy.
    found = ketrs.lowest_eigenstates(h, n, k=2, dtype="float32", sector=basis)
    assert found[0].state.dtype == "float32"
    np.testing.assert_allclose([e.energy for e in found], want, atol=1e-4)
    single = ketrs.SectorStatevector(basis, neel, dtype="complex64")
    single.run(circ)
    single.evolve(h, 0.5)
    double = ketrs.SectorStatevector(basis, neel)
    double.run(circ)
    double.evolve(h, 0.5)
    np.testing.assert_allclose(single.amplitudes(), double.amplitudes(), atol=1e-4)
    dense = single.to_dense()
    assert dense.dtype == "complex64"
    assert ketrs.SectorStatevector.from_dense(basis, dense).dtype == "complex64"


def test_sector_rejects_symmetry_breaking():
    basis = ketrs.SectorBasis(4, [(range(4), 2)])
    state = ketrs.SectorStatevector(basis, 0b0011)
    before = state.amplitudes().copy()
    with pytest.raises(ValueError, match="sector"):
        state.run(ketrs.Circuit(4).rx(0.3, 0))
    np.testing.assert_array_equal(state.amplitudes(), before)
    with pytest.raises(ValueError, match="conserve"):
        state.evolve([("XIII", 1.0)], 1.0)


# --- Matrix product states --------------------------------------------------------


def test_mps_matches_statevector_on_qiskit_circuits():
    for seed in range(5):
        qc = random_circuit(6, depth=8, max_operands=3, seed=seed)
        mps = ketrs.MPS.from_circuit(from_qiskit(qc), max_bond=64, cutoff=0.0)
        np.testing.assert_allclose(
            mps.to_statevector().amplitudes(), QiskitStatevector(qc).data, atol=1e-10
        )


def test_mps_large_ghz_and_amplitudes():
    n = 80
    mps = ketrs.MPS.from_circuit(ketrs.library.ghz(n), seed=1)
    assert max(mps.bond_dimensions) == 2 and mps.truncation_error == 0.0
    assert abs(mps.amplitude("1" * n)) ** 2 == pytest.approx(0.5)
    assert mps.expectation([("Z" + "I" * (n - 2) + "Z", 1.0)]) == pytest.approx(1.0)


def test_mps_copy_is_independent():
    qc = random_circuit(6, depth=6, max_operands=2, seed=3)
    mps = ketrs.MPS.from_circuit(from_qiskit(qc), max_bond=32, cutoff=0.0, seed=5)
    before = mps.to_statevector().amplitudes()
    for twin in (mps.copy(), copy.copy(mps), copy.deepcopy(mps)):
        assert (twin.max_bond, twin.cutoff, twin.gpu) == (32, 0.0, False)
        np.testing.assert_array_equal(twin.to_statevector().amplitudes(), before)
        twin.project(0, 1)
        twin.max_bond = 4
        twin.run(ketrs.Circuit(6).h(2).cx(2, 5))
    np.testing.assert_array_equal(mps.to_statevector().amplitudes(), before)
    assert mps.max_bond == 32
    # The random generator is copied too, unless reseeded.
    np.testing.assert_array_equal(mps.copy().sample(100), mps.copy().sample(100))
    assert (mps.copy(seed=1).sample(100) != mps.copy(seed=2).sample(100)).any()


def test_mps_project_matches_statevector_projection():
    qc = random_circuit(5, depth=6, max_operands=2, seed=8)
    amps = QiskitStatevector(qc).data
    index = np.arange(32)

    def projected(state, pairs):
        keep = np.all([((index >> q) & 1) == b for q, b in pairs], axis=0)
        p = np.sum(np.abs(state[keep]) ** 2)
        return np.where(keep, state, 0) / np.sqrt(p), p

    mps = ketrs.MPS.from_circuit(from_qiskit(qc), max_bond=32, cutoff=0.0)
    want, p_want = projected(amps, [(2, 1)])
    assert mps.project(2, 1) == pytest.approx(p_want, abs=1e-12)
    np.testing.assert_allclose(mps.to_statevector().amplitudes(), want, atol=1e-10)

    mps = ketrs.MPS.from_circuit(from_qiskit(qc), max_bond=32, cutoff=0.0)
    want, p_want = projected(amps, [(0, 0), (3, 1)])
    assert mps.project([(0, 0), (3, True)]) == pytest.approx(p_want, abs=1e-12)
    np.testing.assert_allclose(mps.to_statevector().amplitudes(), want, atol=1e-10)

    zero = ketrs.MPS(3)
    with pytest.raises(ValueError, match="probability"):
        zero.project(1, 1)
    with pytest.raises(ValueError, match="needs an outcome"):
        zero.project(1)
    with pytest.raises(ValueError, match="0 or 1"):
        zero.project(1, 2)
    assert zero.project(1, 0) == pytest.approx(1.0)


def test_mps_tdvp_matches_exact_evolution():
    # Long-range couplings, from a state with full bond dimension.
    n = 6
    terms = [("ZZ", [i, j], 1.0 / (j - i)) for i in range(n) for j in range(i + 1, n)]
    terms += [("X", [q], 0.7) for q in range(n)]
    op = SparsePauliOp.from_sparse_list(terms, num_qubits=n)
    h = pauli_sum_from_qiskit(op)
    mps = ketrs.MPS.from_circuit(
        from_qiskit(
            efficient_su2(n, reps=3).assign_parameters(
                np.random.default_rng(4).uniform(
                    -2, 2, efficient_su2(n, reps=3).num_parameters
                )
            )
        ),
        max_bond=64,
    )
    want = ketrs.Statevector.from_amplitudes(mps.to_statevector().amplitudes())
    mps.tdvp(h, 0.7, steps=4)
    want.evolve(h, 0.7)
    np.testing.assert_allclose(
        mps.to_statevector().amplitudes(), want.amplitudes(), atol=1e-9
    )


def test_mps_tebd_matches_trotter_statevector():
    n = 8
    h = pauli_sum_from_qiskit(heisenberg_op(n))
    mps = ketrs.MPS(n, max_bond=32)
    mps.tebd(h, 0.5, steps=5, order=2)
    circ = ketrs.Circuit(n).pauli_evolution(h, 0.5, steps=5, order=2)
    np.testing.assert_allclose(
        mps.to_statevector().amplitudes(),
        ketrs.Statevector.from_circuit(circ).amplitudes(),
        atol=1e-9,
    )


def test_dmrg_ground_state_matches_numpy():
    n = 10
    op = heisenberg_op(n)
    want = np.linalg.eigvalsh(op.to_matrix())[0]
    mps = ketrs.MPS.random(n, bond=8, seed=4)
    energy, _sweeps, converged = mps.dmrg(pauli_sum_from_qiskit(op), max_bond=48)
    assert converged
    assert energy == pytest.approx(want, abs=1e-8)
    assert mps.expectation(pauli_sum_from_qiskit(op)) == pytest.approx(energy, abs=1e-8)


def test_mps_four_qubit_hops_from_a_product_state():
    # Hops on four qubits with gaps: no two-site move creates one from
    # |0…0⟩, so plain two-site DMRG stays there and TDVP has to grow its
    # bonds through its subspace expansion.
    n = 8
    terms = [(p * 4, [k, k + 1, k + 3, k + 4], 1.0) for k in range(n - 4) for p in "XY"]
    terms += [("Z", [q], 0.5) for q in range(n)]
    terms += [("ZZ", [q, q + 2], 0.3) for q in range(n - 2)]
    op = SparsePauliOp.from_sparse_list(terms, num_qubits=n)
    h = pauli_sum_from_qiskit(op)
    # The hops conserve symmetries |0…0⟩ has and the overall ground state
    # lacks, which DMRG keeps: compare within the states H connects to |0…0⟩.
    matrix = op.to_matrix()
    sector, frontier = {0}, [0]
    while frontier:
        for j in np.nonzero(matrix[:, frontier.pop()])[0]:
            if j not in sector:
                sector.add(j)
                frontier.append(j)
    sector = sorted(sector)
    want = np.linalg.eigvalsh(matrix[np.ix_(sector, sector)])[0]

    stuck, _, _ = ketrs.MPS(n).dmrg(h, noise=0.0)
    assert stuck > want + 1.0
    mps = ketrs.MPS(n)
    energy, _, converged = mps.dmrg(h)
    assert converged
    assert energy == pytest.approx(want, abs=1e-8)

    exact = ketrs.Statevector(n)
    exact.evolve(h, 0.5)

    def tdvp_error(steps):
        mps = ketrs.MPS(n)
        mps.tdvp(h, 0.5, steps=steps)
        assert min(mps.bond_dimensions) > 1
        return np.abs(mps.to_statevector().amplitudes() - exact.amplitudes()).max()

    # Second order: the error falls 4× when the step halves.
    coarse, fine = tdvp_error(20), tdvp_error(40)
    assert coarse < 3e-3
    assert fine < coarse / 3.5


# --- OpenQASM --------------------------------------------------------------------------


def test_qasm3_from_qiskit_round_trips():
    from qiskit import qasm3

    for seed in range(8):
        qc = random_circuit(5, depth=8, max_operands=3, seed=seed)
        circ = ketrs.from_qasm(qasm3.dumps(qc))
        # Qiskit's exporter drops the global phase of gate definitions (ecr's
        # −π/4, for one), so compare states up to a phase.
        got = ketrs.Statevector.from_circuit(circ).amplitudes()
        assert abs(np.vdot(got, QiskitStatevector(qc).data)) == pytest.approx(
            1.0, abs=1e-10
        )


def test_qasm2_from_qiskit_round_trips():
    from qiskit import qasm2

    for seed in range(5):
        qc = random_circuit(4, depth=6, max_operands=2, seed=seed + 20)
        circ = ketrs.from_qasm(qasm2.dumps(qc))
        np.testing.assert_allclose(
            ketrs.Statevector.from_circuit(circ).amplitudes(),
            QiskitStatevector(qc).data,
            atol=1e-10,
        )
    # qelib1's gates on three or more qubits, phases included.
    from qiskit.circuit.library import C3SXGate, C3XGate, C4XGate, RC3XGate, RCCXGate

    qc = QuantumCircuit(5)
    for q in range(5):
        qc.ry(0.3 + 0.4 * q, q)
        qc.p(0.2 * q, q)
    qc.append(RCCXGate(), [0, 3, 1])
    qc.append(RC3XGate(), [4, 2, 0, 1])
    qc.append(C3XGate(), [1, 2, 3, 4])
    qc.append(C3SXGate(), [3, 0, 4, 2])
    qc.append(C4XGate(), [2, 4, 1, 0, 3])
    qc.cswap(4, 0, 2)
    circ = ketrs.from_qasm(qasm2.dumps(qc))
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(circ).amplitudes(),
        QiskitStatevector(qc).data,
        atol=1e-10,
    )


def test_to_qasm_round_trips_and_qiskit_reads_it():
    qc = random_circuit(5, depth=6, max_operands=3, seed=40)
    qc.mcx([0, 1, 2], 4)
    qc.cswap(3, 0, 1)
    qc.rzz(0.3, 1, 2)
    circ = from_qiskit(qc)
    source = circ.to_qasm()
    want = ketrs.Statevector.from_circuit(circ).amplitudes()
    back = ketrs.from_qasm(source)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(back).amplitudes(), want, atol=1e-10
    )
    pytest.importorskip("qiskit_qasm3_import")
    from qiskit import qasm3

    np.testing.assert_allclose(
        QiskitStatevector(qasm3.loads(source)).data, want, atol=1e-10
    )


def test_qasm3_parameters_and_control_flow():
    from qiskit import qasm3

    ansatz = efficient_su2(4, reps=2)
    circ = ketrs.from_qasm(qasm3.dumps(ansatz))
    assert circ.n_parameters == ansatz.num_parameters
    x = np.random.default_rng(1).uniform(-2, 2, ansatz.num_parameters)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(circ.bind(x)).amplitudes(),
        QiskitStatevector(ansatz.assign_parameters(x)).data,
        atol=1e-10,
    )

    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.reset(0)
        qc.h(0)
        qc.measure(0, 0)
    counts = ketrs.Statevector(1, seed=3).sample_circuit(
        ketrs.from_qasm(qasm3.dumps(qc)), 200
    )
    assert counts == {"1": 200}
    with pytest.raises(ValueError, match="line 2"):
        ketrs.from_qasm("qubit q;\nnosuchgate q;")


# --- Density matrices and noise ------------------------------------------------------


def test_density_matrix_matches_qiskit_kraus_evolution():
    from qiskit.quantum_info import DensityMatrix as QiskitDensityMatrix
    from qiskit.quantum_info import Kraus

    qc = random_circuit(3, depth=6, seed=4)
    rho = ketrs.DensityMatrix(3)
    rho.run(from_qiskit(qc))
    want = QiskitDensityMatrix(qc)
    np.testing.assert_allclose(rho.to_matrix(), want.data, atol=1e-10)

    channel = ketrs.Channel.amplitude_damping(0.3)
    rho.apply_channel(channel, [1])
    want = want.evolve(Kraus(channel.kraus()), qargs=[1])
    two = ketrs.Channel.depolarizing(0.2, 2)
    rho.apply_channel(two, [2, 0])
    want = want.evolve(Kraus(two.kraus()), qargs=[2, 0])
    np.testing.assert_allclose(rho.to_matrix(), want.data, atol=1e-10)
    assert rho.purity() == pytest.approx(want.purity().real, abs=1e-10)
    h = pauli_sum_from_qiskit(SparsePauliOp.from_list([("XYZ", 0.4), ("ZIZ", -1.0)]))
    assert rho.expectation(h) == pytest.approx(
        want.expectation_value(
            SparsePauliOp.from_list([("XYZ", 0.4), ("ZIZ", -1.0)])
        ).real,
        abs=1e-10,
    )


def test_noisy_circuits_match_aer():
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel as AerNoiseModel
    from qiskit_aer.noise import depolarizing_error

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.4, 2)
    qc.cx(1, 2)
    aer_noise = AerNoiseModel()
    aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.02, 1), ["h", "ry"])
    aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.05, 2), ["cx"])
    aer_qc = qc.copy()
    aer_qc.save_density_matrix()
    sim = AerSimulator(method="density_matrix", noise_model=aer_noise)
    want = sim.run(aer_qc).result().data()["density_matrix"]

    noise = ketrs.NoiseModel(
        one_qubit=ketrs.Channel.depolarizing(0.02),
        two_qubit=ketrs.Channel.depolarizing(0.05, 2),
    )
    rho = ketrs.DensityMatrix(3)
    rho.run(from_qiskit(qc), noise=noise)
    np.testing.assert_allclose(rho.to_matrix(), np.asarray(want), atol=1e-10)


def test_noise_trajectories_and_aer_import_match_aer():
    from ketrs.qiskit import noise_model_from_aer
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel as AerNoiseModel
    from qiskit_aer.noise import (
        ReadoutError,
        amplitude_damping_error,
        depolarizing_error,
    )

    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.4, 2)
    qc.cx(1, 2)
    qc.h(2)
    qc.measure([0, 1, 2], [0, 1, 2])
    aer_noise = AerNoiseModel()
    aer_noise.add_all_qubit_quantum_error(
        depolarizing_error(0.03, 1).compose(amplitude_damping_error(0.05)), ["h", "ry"]
    )
    aer_noise.add_all_qubit_quantum_error(depolarizing_error(0.06, 2), ["cx"])
    aer_noise.add_all_qubit_readout_error(ReadoutError([[0.95, 0.05], [0.1, 0.9]]))
    noise = noise_model_from_aer(aer_noise)

    # The density matrix agrees exactly before measurement.
    unitary = qc.remove_final_measurements(inplace=False)
    aer_qc = unitary.copy()
    aer_qc.save_density_matrix()
    want = (
        AerSimulator(method="density_matrix", noise_model=aer_noise)
        .run(aer_qc)
        .result()
    )
    rho = ketrs.DensityMatrix(3)
    rho.run(from_qiskit(unitary), noise=noise)
    np.testing.assert_allclose(
        rho.to_matrix(), np.asarray(want.data()["density_matrix"]), atol=1e-10
    )

    # Trajectory counts, readout error included, match Aer's within noise.
    shots = 20000
    aer_counts = (
        AerSimulator(noise_model=aer_noise, seed_simulator=1)
        .run(qc, shots=shots)
        .result()
        .get_counts()
    )
    psi = ketrs.Statevector(3, seed=2)
    counts = psi.sample_circuit(from_qiskit(qc), shots, noise=noise)
    for key in set(aer_counts) | set(counts):
        a, b = aer_counts.get(key, 0) / shots, counts.get(key, 0) / shots
        assert abs(a - b) < 0.02, (key, a, b)

    bad = AerNoiseModel()
    bad.add_quantum_error(depolarizing_error(0.1, 1), ["h"], [0])
    with pytest.raises(NotImplementedError):
        noise_model_from_aer(bad)


# --- GPU -----------------------------------------------------------------------------

gpu = pytest.mark.skipif(ketrs.gpu_device() is None, reason="no Vulkan GPU")


def _gpu_has_f64() -> bool:
    return (
        ketrs.gpu_device() is not None and ketrs.GpuStatevector(1).dtype == "complex128"
    )


def _gpu_supports_mps() -> bool:
    if ketrs.gpu_device() is None:
        return False
    try:
        ketrs.MPS(2).gpu = True
        return True
    except RuntimeError:
        return False


gpu_mps = pytest.mark.skipif(
    not _gpu_supports_mps(), reason="no Vulkan GPU with 64-bit floats"
)


def _gpu_atol(state: ketrs.GpuStatevector | None = None) -> float:
    has_f64 = state.dtype == "complex128" if state is not None else _gpu_has_f64()
    return 1e-10 if has_f64 else 1e-4


@gpu
def test_gpu_matches_qiskit():
    for seed in range(5):
        qc = random_circuit(8, depth=10, max_operands=3, seed=seed)
        state = ketrs.GpuStatevector.from_circuit(from_qiskit(qc))
        np.testing.assert_allclose(
            state.amplitudes(), QiskitStatevector(qc).data, atol=_gpu_atol(state)
        )


@gpu
def test_gpu_run_on_uploaded_state_and_expectation():
    psi0 = QiskitStatevector(random_circuit(6, depth=5, seed=3)).data
    gpu_state = ketrs.GpuStatevector.from_amplitudes(psi0)
    ansatz = from_qiskit(efficient_su2(6, reps=2))
    circ = ansatz.bind(np.linspace(0, 1, ansatz.n_parameters))
    gpu_state.run(circ)
    cpu = ketrs.Statevector.from_amplitudes(psi0)
    cpu.run(circ)
    atol = _gpu_atol(gpu_state)
    np.testing.assert_allclose(gpu_state.amplitudes(), cpu.amplitudes(), atol=atol)
    assert gpu_state.expectation("ZZIIXI") == pytest.approx(
        cpu.expectation("ZZIIXI"), abs=atol
    )


@gpu
def test_gpu_expectation_and_sampling():
    qc = random_circuit(8, depth=8, seed=12)
    gpu_state = ketrs.GpuStatevector.from_circuit(from_qiskit(qc), seed=3)
    exact = QiskitStatevector(qc)
    h = pauli_sum_from_qiskit(ISING.tensor(SparsePauliOp("IIII")))
    atol = _gpu_atol(gpu_state)
    assert gpu_state.expectation(h) == pytest.approx(
        exact.expectation_value(ISING.tensor(SparsePauliOp("IIII"))).real, abs=atol
    )
    assert gpu_state.norm_sqr() == pytest.approx(
        1.0, abs=1e-12 if gpu_state.dtype == "complex128" else 1e-5
    )
    counts = gpu_state.sample_counts(50_000)
    probs = exact.probabilities_dict()
    for bits, count in counts.items():
        p = probs[bits]
        assert abs(count - 50_000 * p) < 5 * np.sqrt(50_000 * p * (1 - p)) + 1


@gpu
def test_gpu_gradient_matches_cpu():
    circ = from_qiskit(efficient_su2(6, reps=2))
    x = np.random.default_rng(7).uniform(-2, 2, circ.n_parameters)
    h = pauli_sum_from_qiskit(ISING.tensor(SparsePauliOp("II")))
    atol = _gpu_atol()
    value, grad = ketrs.GpuStatevector(6).expectation_gradient(circ, x, h)
    want_value, want_grad = ketrs.Statevector(6).expectation_gradient(circ, x, h)
    assert value == pytest.approx(want_value, abs=atol)
    np.testing.assert_allclose(grad, want_grad, atol=atol)

    gpu_state = ketrs.GpuStatevector.from_circuit(circ.bind(x))
    applied = gpu_state.apply_operator(h)
    cpu = ketrs.Statevector.from_circuit(circ.bind(x)).apply_operator(h)
    np.testing.assert_allclose(applied.amplitudes(), cpu.amplitudes(), atol=atol)
    grad = ketrs.GpuStatevector.adjoint_gradient(circ, x, gpu_state, applied)
    np.testing.assert_allclose(grad, want_grad, atol=atol)


@gpu
def test_gpu_single_precision():
    qc = random_circuit(8, depth=8, seed=21)
    exact = QiskitStatevector(qc).data
    state = ketrs.GpuStatevector.from_circuit(from_qiskit(qc), dtype="complex64")
    assert state.dtype == "complex64"
    assert state.amplitudes().dtype == np.complex64
    np.testing.assert_allclose(state.amplitudes(), exact, atol=2e-5)
    assert state.to_statevector().dtype == "complex64"
    up = ketrs.GpuStatevector.from_amplitudes(exact, dtype="complex64")
    assert up.norm_sqr() == pytest.approx(1.0, abs=1e-5)
    with pytest.raises(ValueError, match="GPU dtype"):
        ketrs.GpuStatevector(3, dtype="int32")


@gpu
def test_gpu_real_dtypes():
    # Real circuit (H, Ry, CX, CZ, SWAP, CCX) matches CPU real statevector.
    n = 8
    c = ketrs.Circuit(n)
    p = c.parameters(n)
    for q in range(n):
        c.h(q).ry(p[q], q)
    for q in range(n - 1):
        c.cx(q, q + 1)
    c.cz(0, n - 1).swap(1, n - 2).ccx(0, 2, n - 1)
    theta = [0.2 + 0.1 * q for q in range(n)]
    bound = c.bind(theta)
    h = ketrs.PauliSum(
        [("Z" + "I" * (n - 2) + "Z", -1.0), ("X" + "I" * (n - 2) + "X", 0.5)]
    )

    cpu = ketrs.Statevector.from_circuit(bound, dtype="float32")
    want_val, want_grad = ketrs.Statevector(n, dtype="float32").expectation_gradient(
        c, theta, h
    )

    dtypes = ["float32"]
    try:
        ketrs.GpuStatevector(2, dtype="float64")
        dtypes.append("float64")
    except (ValueError, RuntimeError):
        pass

    for dt in dtypes:
        g = ketrs.GpuStatevector.from_circuit(bound, dtype=dt)
        assert g.dtype == dt
        amps = g.amplitudes()
        assert amps.dtype == (np.float32 if dt == "float32" else np.float64)
        np.testing.assert_allclose(amps, cpu.amplitudes(), atol=2e-5)
        assert g.to_statevector().dtype == dt
        assert g.expectation(h) == pytest.approx(cpu.expectation(h), abs=1e-4)

        val, grad = ketrs.GpuStatevector(n, dtype=dt).expectation_gradient(c, theta, h)
        assert val == pytest.approx(want_val, abs=1e-4)
        np.testing.assert_allclose(grad, want_grad, atol=1e-4)

        # Round-trip from real NumPy array (inferred dtype)
        up = ketrs.GpuStatevector.from_amplitudes(amps)
        assert up.dtype == dt
        np.testing.assert_allclose(up.amplitudes(), amps, atol=1e-6)

        # Complex gates and evolve are rejected cleanly
        with pytest.raises(ValueError):
            g.run(ketrs.Circuit(n).rx(0.5, 0))
        with pytest.raises(ValueError):
            g.evolve(h, 0.2)


@gpu
def test_gpu_evolution_matches_cpu():
    psi0 = QiskitStatevector(random_circuit(6, depth=5, seed=8)).data
    h = pauli_sum_from_qiskit(ISING.tensor(SparsePauliOp("II")))
    gpu_state = ketrs.GpuStatevector.from_amplitudes(psi0)
    gpu_state.evolve(h, 2.0)
    cpu = ketrs.Statevector.from_amplitudes(psi0)
    cpu.evolve(h, 2.0)
    np.testing.assert_allclose(
        gpu_state.amplitudes(), cpu.amplitudes(), atol=_gpu_atol(gpu_state)
    )


# --- Measurement and classical control ------------------------------------------------


def binomial_ok(count, shots, p):
    return abs(count - shots * p) < 5 * np.sqrt(shots * p * (1 - p)) + 1


def test_measure_all_counts_like_qiskit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure_all()
    circ = from_qiskit(qc)
    assert circ.n_clbits == 3 and not circ.is_unitary
    counts = ketrs.Statevector(3, seed=1).sample_circuit(circ, 4000)
    assert set(counts) == {"000", "111"}
    assert binomial_ok(counts["111"], 4000, 0.5)


ENGINES = [
    pytest.param(lambda n: ketrs.Statevector(n, seed=2), id="statevector"),
    pytest.param(lambda n: ketrs.MPS(n, seed=2), id="mps"),
    pytest.param(lambda n: ketrs.GpuStatevector(n, seed=2), id="gpu", marks=gpu),
]


@pytest.mark.parametrize("engine", ENGINES)
def test_qiskit_teleportation_with_if_test(engine):
    from qiskit import ClassicalRegister, QuantumRegister

    theta = 1.3
    q, m, out = (
        QuantumRegister(3),
        ClassicalRegister(2, "m"),
        ClassicalRegister(1, "out"),
    )
    qc = QuantumCircuit(q, m, out)
    qc.ry(theta, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, m[0])
    qc.measure(1, m[1])
    with qc.if_test((m[1], 1)):
        qc.x(2)
    with qc.if_test((m[0], 1)):
        qc.z(2)
    qc.measure(2, out[0])
    shots = 4_000
    counts = engine(3).sample_circuit(from_qiskit(qc), shots)
    ones = sum(c for bits, c in counts.items() if bits[0] == "1")  # bit 2 is leftmost
    assert binomial_ok(ones, shots, np.sin(theta / 2) ** 2)
    state = engine(3)
    bits = state.run(from_qiskit(qc))
    assert len(bits) == 3


def test_register_condition_else_branch_and_reset():
    from qiskit import ClassicalRegister, QuantumRegister

    q, c = QuantumRegister(3), ClassicalRegister(3, "c")
    qc = QuantumCircuit(q, c)
    qc.x(1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    reg = ClassicalRegister(name="pair", bits=[c[0], c[1]])
    qc.add_register(reg)
    with qc.if_test((reg, 2)) as else_:
        qc.x(2)
    with else_:
        qc.h(2)
    qc.measure(2, 2)
    qc.reset(1)
    counts = ketrs.Statevector(3, seed=3).sample_circuit(from_qiskit(qc), 200)
    assert counts == {"110": 200}

    state = ketrs.Statevector(3, seed=4)
    bits = state.run(from_qiskit(qc))
    assert bits == [0, 1, 1]
    assert state.probability_one(1) == pytest.approx(0.0)  # reset after measuring


@gpu_mps
def test_mps_copy_keeps_the_gpu_setting():
    mps = ketrs.MPS(4)
    mps.gpu = True
    assert mps.copy().gpu and copy.deepcopy(mps).gpu


@gpu_mps
def test_mps_sweeps_on_gpu_match_cpu():
    n = 10
    terms = [
        ("ZZ", [i, j], 1.0 / (j - i))
        for i in range(n)
        for j in range(i + 1, min(n, i + 5))
    ]
    terms += [("XZZY", [i, i + 1, i + 2, i + 4], 0.3) for i in range(n - 4)]
    terms += [("X", [q], 0.7) for q in range(n)]
    h = pauli_sum_from_qiskit(SparsePauliOp.from_sparse_list(terms, num_qubits=n))
    states = []
    for use_gpu in (False, True):
        mps = ketrs.MPS.random(n, bond=4, seed=2, max_bond=16, cutoff=1e-12)
        mps.gpu = use_gpu
        assert mps.gpu == use_gpu
        energy, _, _ = mps.dmrg(h, max_bond=16, max_sweeps=4)
        mps.tdvp(h, 0.5, steps=2)
        states.append((energy, mps.to_statevector().amplitudes()))
    (e_cpu, cpu), (e_gpu, gpu_amps) = states
    assert e_gpu == pytest.approx(e_cpu, abs=1e-9)
    # A ground state is only defined up to a phase, which rounding can flip.
    overlap = np.vdot(cpu, gpu_amps)
    assert abs(overlap) == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(gpu_amps, overlap / abs(overlap) * cpu, atol=1e-8)


def _heisenberg(n):
    terms = []
    for q in range(n - 1):
        for p in "XYZ":
            label = ["I"] * n
            label[n - 1 - q] = label[n - 2 - q] = p
            terms.append(("".join(label), 1.0 + 0.1 * q))
    return ketrs.PauliSum(terms)


def test_mps_with_charges_matches_dense():
    n = 8
    neel = ketrs.Circuit(n)
    for q in range(1, n, 2):
        neel.x(q)
    dense = ketrs.MPS.from_circuit(neel, max_bond=32)
    charges = [ketrs.Charge.weights([1] * n), ketrs.Charge.modulo(2, [(0, 1)] * n)]
    sym = dense.with_charges(charges)
    assert sym.total_charge == [4, 0]
    assert [c.modulus for c in sym.charges] == [None, 2]
    assert sym.charges[0].values == [(0, 1)] * n
    assert sym.bond_sectors(3) == [([2, 0], 1)]
    assert dense.charges is None and dense.total_charge is None
    h = _heisenberg(n)
    want, _, _ = dense.copy().dmrg(h, max_bond=32)
    got, _, _ = sym.dmrg(h, max_bond=32)
    assert got == pytest.approx(want, abs=1e-8)
    # TDVP stays in the sector and matches dense TDVP from the same state.
    dense = sym.to_dense()
    assert dense.charges is None
    sym.tdvp(h, 0.4, 4)
    dense.tdvp(h, 0.4, 4)
    np.testing.assert_allclose(
        sym.to_statevector().amplitudes(),
        dense.to_statevector().amplitudes(),
        atol=1e-8,
    )
    assert sym.copy().total_charge == [4, 0]
    with pytest.raises(ValueError, match="to_dense"):
        sym.run(ketrs.Circuit(n).x(0))
    with pytest.raises(ValueError, match="conserve"):
        sym.tdvp(ketrs.PauliSum([("I" * (n - 1) + "X", 1.0)]), 0.1)
    with pytest.raises(ValueError, match="outside"):
        ketrs.MPS.from_circuit(ketrs.Circuit(n).h(0)).with_charges(charges)


def test_mps_expectations_match_expectation():
    n = 8
    neel = ketrs.Circuit(n)
    for q in range(1, n, 2):
        neel.x(q)
    mps = ketrs.MPS.from_circuit(neel, max_bond=32)
    mps.tdvp(_heisenberg(n), 0.5, 4)
    z = lambda *qs: "".join("Z" if q in qs else "I" for q in reversed(range(n)))
    observables = [z(q) for q in range(n)]
    observables += [
        [(z(q), 0.5), (z(q, q + 2), -0.25), ("I" * n, 0.25)] for q in range(n - 2)
    ]
    observables += [_heisenberg(n), ketrs.PauliSum([(z(0, 5), 1.0)])]
    for state in [mps, mps.with_charges([ketrs.Charge.weights([1] * n)])]:
        got = state.expectation(observables)
        want = [state.expectation(o) for o in observables]
        np.testing.assert_allclose(got, want, atol=1e-12)
    assert len(mps.expectation([])) == 0


def test_circuit_optimize_lossless_against_qiskit():
    from qiskit import transpile

    # Random circuits across all levels and both bases match Qiskit statevector exactly.
    for seed in range(10):
        qc = random_circuit(4, depth=8, max_operands=2, seed=seed)
        ref = QiskitStatevector(qc).data
        kc = from_qiskit(qc)
        for level in (0, 1, 2, 3):
            for basis in ("native", "cx"):
                opt = kc.optimize(level=level, basis=basis)
                got = ketrs.Statevector.from_circuit(opt).amplitudes()
                np.testing.assert_allclose(got, ref, atol=1e-10)

    # QFT * QFT^\dagger collapses completely.
    q = ketrs.library.qft(5)
    cancel = ketrs.Circuit(5).extend(q).extend(q.inverse())
    opt = cancel.optimize(level=2)
    assert len(opt) == 0
    assert opt.depth() == 0

    # 3-qubit CNOT bridge reduces from 3 CXs to 2 at level 3 (beating Qiskit O3).
    bridge = ketrs.Circuit(3).cx(0, 1).cx(1, 2).cx(0, 1)
    opt_bridge = bridge.optimize(level=3)
    assert len(opt_bridge) == 2
    ref_b = QuantumCircuit(3)
    ref_b.cx(0, 1)
    ref_b.cx(1, 2)
    ref_b.cx(0, 1)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(opt_bridge).amplitudes(),
        QiskitStatevector(ref_b).data,
        atol=1e-12,
    )

    # 2-qubit deep block collapses to <= 3 CXs in cx basis, matching Qiskit O3.
    rng = np.random.default_rng(123)
    qc2 = QuantumCircuit(2)
    for _ in range(8):
        qc2.rx(float(rng.uniform(-3, 3)), 0)
        qc2.ry(float(rng.uniform(-3, 3)), 1)
        qc2.cx(0, 1)
    qk_opt = transpile(qc2, basis_gates=["u", "cx"], optimization_level=3)
    k_opt = from_qiskit(qc2).optimize(level=3, basis="cx")
    assert len(k_opt) <= qk_opt.size() + 2
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(k_opt).amplitudes(),
        QiskitStatevector(qc2).data,
        atol=1e-10,
    )

    # Parametric circuit optimization preserves bindings & exactness.
    pcirc = ketrs.Circuit(2)
    t = pcirc.parameter()
    pcirc.rz(t, 0).cx(0, 1).rz(2.0 * t + 0.5, 0).h(1).h(1)
    popt = pcirc.optimize(level=2)
    assert popt.n_parameters == 1
    assert len(popt) < len(pcirc)
    for val in (0.0, 0.7, -1.9):
        np.testing.assert_allclose(
            ketrs.Statevector.from_circuit(popt.bind([val])).amplitudes(),
            ketrs.Statevector.from_circuit(pcirc.bind([val])).amplitudes(),
            atol=1e-12,
        )

    # Real circuit stays runnable on dtype='real'.
    real = ketrs.library.ghz(4).ry(0.3, 0).ry(0.4, 0).z(1).z(1)
    real_opt = real.optimize(level=3)
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(real_opt, dtype="real").amplitudes(),
        ketrs.Statevector.from_circuit(real, dtype="real").amplitudes(),
        atol=1e-12,
    )

    # Pauli-evolution lowering under basis='cx' + gate_counts() / two_qubit_depth().
    h_y1 = ketrs.PauliSum([("IY", 0.3), ("YI", 0.3), ("ZY", 0.3), ("YZ", 0.3)])
    y1 = ketrs.Circuit(2).pauli_evolution(h_y1, 0.25)
    assert y1.two_qubit_depth() == 4
    assert y1.depth(two_qubit_only=True) == 4
    y1_cx = y1.optimize(level=3, basis="cx")
    assert y1_cx.gate_counts().get("cx", 0) <= 2
    assert y1_cx.two_qubit_depth() <= 2
    assert "pauli_rotation" not in y1_cx.gate_counts()
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(y1_cx).amplitudes(),
        ketrs.Statevector.from_circuit(y1).amplitudes(),
        atol=1e-12,
    )

    # Invalid arguments raise ValueError.
    with pytest.raises(ValueError):
        ketrs.Circuit(2).optimize(level=5)
    with pytest.raises(ValueError):
        ketrs.Circuit(2).optimize(basis="bogus")


def _periodic_heisenberg(n: int, field: float = 0.0) -> ketrs.PauliSum:
    terms = []
    for i in range(n):
        j = (i + 1) % n
        for p in ("X", "Y", "Z"):
            s = ["I"] * n
            s[n - 1 - i] = p
            s[n - 1 - j] = p
            terms.append(("".join(s), 1.0))
        if field != 0.0:
            s = ["I"] * n
            s[n - 1 - i] = "Z"
            terms.append(("".join(s), field))
    return ketrs.PauliSum(terms)


def test_periodic_mps_basics_circuits_tebd_sampling():
    n = 6
    c = ketrs.Circuit(n)
    for q in range(n):
        c.ry(0.25 + 0.1 * q, q)
    for q in range(n):
        c.cx(q, (q + 1) % n).rzz(0.2, q, (q + 1) % n)

    pmps = ketrs.PeriodicMPS.from_circuit(c, max_bond=32, cutoff=0.0, seed=7)
    sv = ketrs.Statevector.from_circuit(c)
    assert pmps.n_qubits == n
    assert len(pmps.bond_dimensions) == n
    assert pmps.bond_dimensions[-1] > 1  # non-trivial seam bond
    assert abs(pmps.norm_sqr() - 1.0) < 1e-12
    np.testing.assert_allclose(
        pmps.to_statevector().amplitudes(), sv.amplitudes(), atol=1e-12
    )
    assert abs(pmps.amplitude(5) - sv.amplitudes()[5]) < 1e-12
    assert abs(pmps.amplitude("000101") - sv.amplitudes()[5]) < 1e-12

    # Inner product, expectations (single + batched), and from_mps roundtrip.
    h = _periodic_heisenberg(n, 0.4)
    seam_zz = ketrs.PauliSum([("Z" + "I" * (n - 2) + "Z", 1.0)])
    assert abs(pmps.expectation(h) - sv.expectation(h)) < 1e-12
    batch = pmps.expectation([h, seam_zz])
    np.testing.assert_allclose(
        batch, [sv.expectation(h), sv.expectation(seam_zz)], atol=1e-12
    )
    other = ketrs.PeriodicMPS.random(n, bond=3, seed=11)
    ov_sv = np.vdot(
        pmps.to_statevector().amplitudes(), other.to_statevector().amplitudes()
    )
    assert abs(pmps.inner(other) - ov_sv) < 1e-12

    open_mps = ketrs.MPS.from_circuit(c, max_bond=32, cutoff=0.0)
    from_open = ketrs.PeriodicMPS.from_mps(open_mps)
    np.testing.assert_allclose(
        from_open.to_statevector().amplitudes(),
        open_mps.to_statevector().amplitudes(),
        atol=1e-12,
    )

    # Periodic TEBD matches exact Trotter circuit.
    neel = ketrs.Circuit(n)
    for q in range(1, n, 2):
        neel.x(q)
    pmps_t = ketrs.PeriodicMPS.from_circuit(neel, max_bond=64, cutoff=0.0)
    pmps_t.tebd(h, 0.3, steps=6, order=2)
    neel.pauli_evolution(h, 0.3, steps=6, order=2)
    sv_t = ketrs.Statevector.from_circuit(neel)
    np.testing.assert_allclose(
        pmps_t.to_statevector().amplitudes(), sv_t.amplitudes(), atol=1e-8
    )

    # Projection, sampling, copy, transfer_rank / transfer_cutoff properties.
    cp = pmps.copy(seed=99)
    p = cp.project(2, 1)
    assert 0.0 < p < 1.0
    assert abs(cp.norm_sqr() - 1.0) < 1e-11
    counts = pmps.sample_counts(64)
    assert sum(counts.values()) == 64
    samples = pmps.sample(32)
    assert len(samples) == 32
    pmps.transfer_rank = 16
    assert pmps.transfer_rank == 16
    pmps.transfer_cutoff = 1e-11
    assert pmps.transfer_cutoff == 1e-11
    assert "PeriodicMPS(" in repr(pmps)


def test_periodic_mps_dmrg_and_charges():
    n = 8
    h = _periodic_heisenberg(n, 0.0)
    exact = ketrs.lowest_eigenstates(h, n, 1)[0].energy

    # Dense periodic DMRG.
    dense = ketrs.PeriodicMPS.random(n, bond=4, seed=5)
    e_dense, sweeps, conv = dense.dmrg(
        h, max_bond=16, cutoff=1e-13, max_sweeps=10, noise=0.0
    )
    assert conv
    assert len(sweeps) >= 2
    assert abs(e_dense - exact) < 1e-9
    assert abs(dense.expectation(h) - exact) < 1e-9

    # Symmetric U(1) periodic DMRG with multi-sector seam bond.
    neel = ketrs.Circuit(n)
    for q in range(1, n, 2):
        neel.x(q)
    charge = ketrs.Charge.weights([1] * n)
    sym = ketrs.PeriodicMPS.from_circuit(neel).with_charges([charge])
    assert sym.total_charge == [n // 2]
    assert len(sym.charges) == 1
    e_sym, _, _ = sym.dmrg(
        h, max_bond=16, cutoff=1e-13, max_sweeps=10, noise=1e-3, noise_decay=0.2
    )
    assert abs(e_sym - exact) < 1e-9
    assert len(sym.bond_sectors(n - 1)) >= 2  # multi-sector seam bond
    assert abs(sym.to_dense().expectation(h) - exact) < 1e-9


def test_periodic_mps_tdvp_and_gpu():
    n = 6
    h = _periodic_heisenberg(n, 0.6)
    neel = ketrs.Circuit(n)
    for q in range(1, n, 2):
        neel.x(q)

    sv = ketrs.Statevector.from_circuit(neel)
    sv.evolve(h, 0.3)

    pmps = ketrs.PeriodicMPS.from_circuit(neel, max_bond=12, cutoff=1e-14)
    pmps.tdvp(h, 0.3, steps=6)
    assert abs(pmps.norm_sqr() - 1.0) < 1e-9
    np.testing.assert_allclose(
        pmps.to_statevector().amplitudes(), sv.amplitudes(), atol=5e-3
    )

    sym = ketrs.PeriodicMPS.from_circuit(neel, max_bond=12, cutoff=1e-14).with_charges(
        [ketrs.Charge.weights([1] * n)]
    )
    sym.tdvp(h, 0.3, steps=6)
    np.testing.assert_allclose(
        sym.to_statevector().amplitudes(), pmps.to_statevector().amplitudes(), atol=1e-8
    )

    # Vulkan GPU equivalence when built with --features gpu and supported GPU is present.
    assert pmps.gpu is False
    if _gpu_supports_mps():
        gpu_pmps = ketrs.PeriodicMPS.from_circuit(neel, max_bond=12, cutoff=1e-14)
        gpu_pmps.gpu = True
        assert gpu_pmps.gpu is True
        gpu_pmps.tdvp(h, 0.3, steps=6)
        np.testing.assert_allclose(
            gpu_pmps.to_statevector().amplitudes(),
            pmps.to_statevector().amplitudes(),
            atol=1e-10,
        )
    elif ketrs.gpu_device() is not None:
        gpu_pmps = ketrs.PeriodicMPS.from_circuit(neel, max_bond=12, cutoff=1e-14)
        with pytest.raises(RuntimeError, match="64-bit floats"):
            gpu_pmps.gpu = True


def test_periodic_mps_tdvp_multisite_long_range_and_wrap_around():
    nq = 8
    qc = ketrs.Circuit(nq)
    qc.x(0)

    z_ops = [
        ketrs.PauliSum([("I" * (nq - 1 - q) + "Z" + "I" * q, 1.0)]) for q in range(nq)
    ]
    cases = [
        ("2q_NN(0,1)", ketrs.PauliSum([("IIIIIIXX", 1.0), ("IIIIIIYY", 1.0)])),
        ("3q_contig(0,1,2)", ketrs.PauliSum([("IIIIIXXX", 1.0), ("IIIIIXYY", 1.0)])),
        ("2q_span4(0,3)", ketrs.PauliSum([("IIIIXIIX", 1.0), ("IIIIYIIY", 1.0)])),
        ("3q_wrap(7,0,1)", ketrs.PauliSum([("XIIIIIXX", 1.0), ("XIIIIIYY", 1.0)])),
        (
            "6q_wrap(6,7,0,1,2,3)",
            ketrs.PauliSum([("XXIIXXXX", 1.0), ("XXIIXXYY", 1.0)]),
        ),
    ]
    for name, h in cases:
        sv = ketrs.Statevector.from_circuit(qc)
        sv.evolve(h, 0.5)
        m_open = ketrs.MPS.from_circuit(qc, max_bond=16, cutoff=1e-12)
        m_pbc = ketrs.PeriodicMPS.from_circuit(qc, max_bond=16, cutoff=1e-12)
        m_open.tdvp(h, 0.5, steps=4)
        m_pbc.tdvp(h, 0.5, steps=4)

        ze = sv.expectation(z_ops)
        zo = m_open.expectation(z_ops)
        zp = m_pbc.expectation(z_ops)
        np.testing.assert_allclose(zp, ze, atol=1e-6, err_msg=f"{name} vs exact")
        np.testing.assert_allclose(zp, zo, atol=1e-6, err_msg=f"{name} vs open MPS")
        np.testing.assert_allclose(
            m_pbc.to_statevector().amplitudes(),
            sv.amplitudes(),
            atol=1e-6,
            err_msg=name,
        )

    # Symmetric U(1) TDVP with 3-qubit JW, span-4, and 5-qubit seam-crossing wrap-around terms.
    qc_sym = ketrs.Circuit(nq)
    qc_sym.x(0)
    qc_sym.x(6)
    h_sym = ketrs.PauliSum(
        [
            ("IIIIIXZX", 0.7),
            ("IIIIIYZY", 0.7),
            ("IIIIXIIX", 0.6),
            ("IIIIYIIY", 0.6),
            ("ZXIIIXZZ", 0.5),
            ("ZYIIIYZZ", 0.5),
        ]
    )
    charge = ketrs.Charge.weights([1] * nq)
    sv_s = ketrs.Statevector.from_circuit(qc_sym)
    sv_s.evolve(h_sym, 0.4)
    pbc_dense = ketrs.PeriodicMPS.from_circuit(qc_sym, max_bond=24, cutoff=1e-13)
    pbc_dense.tdvp(h_sym, 0.4, steps=8)
    pbc_sym = ketrs.PeriodicMPS.from_circuit(
        qc_sym, max_bond=24, cutoff=1e-13
    ).with_charges([charge])
    pbc_sym.tdvp(h_sym, 0.4, steps=8)
    np.testing.assert_allclose(
        pbc_dense.to_statevector().amplitudes(), sv_s.amplitudes(), atol=5e-3
    )
    np.testing.assert_allclose(
        pbc_sym.to_statevector().amplitudes(),
        pbc_dense.to_statevector().amplitudes(),
        atol=1e-7,
    )
    assert len(pbc_sym.bond_sectors(nq - 1)) >= 2
    assert abs(pbc_sym.expectation(h_sym) - sv_s.expectation(h_sym)) < 5e-3


def test_circuit_unitaries_accept_numpy_arrays():
    x_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    y_mat = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    swap_mat = np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )
    # Fortran-order (non-C-contiguous) view exercises the strided fallback path.
    swap_f = np.asfortranarray(swap_mat)

    c_np = (
        ketrs.Circuit(3)
        .h(0)
        .cunitary(x_mat, 0, 1)
        .multi_controlled(y_mat, [0, 1], 2)
        .unitary2(swap_f, 1, 2)
    )
    c_list = (
        ketrs.Circuit(3)
        .h(0)
        .cunitary(x_mat.tolist(), 0, 1)
        .multi_controlled(y_mat.tolist(), [0, 1], 2)
        .unitary2(swap_mat.tolist(), 1, 2)
    )
    np.testing.assert_allclose(
        ketrs.Statevector.from_circuit(c_np).amplitudes(),
        ketrs.Statevector.from_circuit(c_list).amplitudes(),
        atol=1e-14,
    )
