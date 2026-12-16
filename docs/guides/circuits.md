# Circuits, Parameters & Optimization

`ketrs.Circuit` provides a chainable builder API covering standard 1-qubit and 2-qubit gates, arbitrary 1- and 2-qubit unitaries, native multi-controlled gates, multi-qubit Pauli rotations, Trotter–Suzuki evolution, parameters, and lossless circuit optimization.

## Building Circuits

```python
import math
import ketrs

c = ketrs.Circuit(4)
c.h(0).s(0).t(1)
c.rx(math.pi / 4, 2).ry(0.5, 3).rz(-0.3, 1)
c.cx(0, 1).cz(1, 2).swap(2, 3)

# Multi-controlled gates and swaps run natively on every engine
c.ccx(0, 1, 2)
c.mcx([0, 1, 2], 3)
c.cswap(0, 1, 2)
```

### Pauli Rotations & Trotter–Suzuki Evolution

Pauli rotations $\exp(-i \frac{\theta}{2} P)$ of any weight are applied in a single pass rather than decomposed into CNOT ladders:

```python
import ketrs

c = ketrs.Circuit(4)
c.pauli_rotation(0.4, "XZYI")                  # acts on all 4 qubits (rightmost is q0)
c.pauli_rotation(0.4, "XZ", qubits=[0, 3])     # Z on q0, X on q3
c.rxx(0.2, 0, 1).ryy(0.2, 1, 2).rzz(0.2, 2, 3)

# Order-2 (Strang) or any higher even-order Suzuki–Trotter formula
H = ketrs.PauliSum([("IIZZ", -1.0), ("IZZI", -1.0), ("IIIX", -0.5)])
trotter = ketrs.Circuit(4).pauli_evolution(H, time=1.0, steps=4, order=2)
```

### Circuit Transforms & Compressed Repeats

- `circ.inverse()`: returns the adjoint circuit.
- `circ.control([c0, c1])`: controls the entire circuit on `c0, c1` (preserving parameters).
- `circ.extend(other)`: appends another circuit of the same width in place.
- `circ.repeat(k)` / `circ * k` / `circ ** k`: stores a $k$-fold repetition in $O(1)$ memory as a compressed `Repeat` block (negative exponents in `circ ** -k` apply `inverse()` first). Every simulation backend, adjoint gradient pass, resource estimator, and OpenQASM 3 `for` loop executes compressed repeats natively without unrolling. `pauli_evolution` automatically compresses Trotter circuits with `steps > 32`.

---

## Parameters & Binding

Create parameters with `circ.parameter()` or `circ.parameters(n)`. Any rotation angle accepts a parameter or a general multi-parameter affine expression (`c0 * a + c1 * b + offset`):

```python
import ketrs

c = ketrs.Circuit(2)
a, b = c.parameters(2)
c.ry(a, 0).rz(2.0 * a - 0.5 * b + 0.1, 0).crx(-b / 2, 0, 1)

bound = c.bind([0.3, 1.2])
state = ketrs.Statevector.from_circuit(bound)
```

Inspect affine expressions with `expr.terms` (list of `(param_index, coeff)`) and `expr.offset`. For computing exact gradients with respect to parameters, see [Variational Circuits, Unified Gradients & JAX / PyTorch Bridges](hamiltonians.md#variational-circuits-unified-gradients-jax-pytorch-bridges).

---

## Lossless Circuit Optimization & Clifford+T Synthesis (`gridsynth`)

`Circuit.optimize` simplifies circuits without changing their unitary (up to `tolerance`), supporting levels `0` through `3` and three target bases (`"native"`, `"cx"`, or `"clifford+t"`):

| Level | Passes included |
|---|---|
| `0` | No-op copy (skipped when `basis="clifford+t"`, which always synthesizes). |
| `1` | Identity removal, adjacent gate cancellation, 1-qubit run consolidation. |
| `2` *(default)* | Commutation cancellation, local Clifford/SWAP rewrites, exact 2-qubit KAK synthesis (preserving real $\mathrm{SO}(4)$ blocks when `preserve_real=True`), smart Pauli-gadget lowering under `basis="cx"`. |
| `3` | Multi-qubit Clifford/Pauli propagation, Pauli-rotation conjugation, and $\mathrm{GF}(2)$ CNOT subcircuit optimization. |

Targeting `basis="clifford+t"` lowers all multi-qubit gates (`Toffoli`, `CCZ`, `Fredkin`, controlled rotations, controlled `U`) to exact Clifford+T decompositions and synthesizes arbitrary single-qubit rotations via pure-Rust Ross–Selinger `gridsynth` (~$3.02 \log_2(1/\varepsilon)$ T gates down to `eps=1e-10`):

```python
import ketrs

H = ketrs.PauliSum([
    ("XXII", 0.5), ("YYII", 0.5),
    ("IIXX", 0.5), ("IIYY", 0.5),
    ("ZZZZ", 0.25),
])
circ = ketrs.Circuit(4).pauli_evolution(H, time=0.5, steps=2, order=2)

opt = circ.optimize(level=3, basis="cx")
print("Total depth:", circ.depth(), "->", opt.depth())
print("2Q depth:   ", circ.two_qubit_depth(), "->", opt.two_qubit_depth())
print("Gate counts:", opt.gate_counts())

# Synthesize to fault-tolerant {H, S, T, CX} with operator-norm error <= eps
ft = circ.optimize(level=2, basis="clifford+t", eps=1e-6)
print("T count:", ft.gate_counts().get("t", 0) + ft.gate_counts().get("tdg", 0))
```

### FTQC Resource Estimation (`estimate_resources`)

For large fault-tolerant algorithms (including $10^5$-step repeated Trotter or QPE circuits), `Circuit.estimate_resources(eps=1e-10)` computes exact Cliffords, non-Clifford rotation counts, and Ross–Selinger T-gate estimates in microseconds by memoizing compressed `Repeat` blocks:

```python
big = ketrs.Circuit(4).pauli_evolution(H, time=50.0, steps=100_000, order=2)
est = big.estimate_resources(eps=1e-10)
print(f"Logical qubits: {est.logical_qubits}, T count: {est.t_count:,}, total gates: {est.total_gates:,}")
```

!!! tip "Real statevector compatibility"
    By default (`preserve_real=None`), `basis="native"` preserves realness so optimized real circuits still run on `dtype="real"` / `"float32"`. Pass `preserve_real=True` explicitly if you also want `basis="cx"` to stay real.

---

## Mixed-Dimension Circuits (Qudits) & Qubit Lowering

`Circuit` defaults to qubits (`d = 2`), or accepts per-site local dimensions `dims = [d_0, d_1, ...]`. Write the circuit once and run it natively on `Statevector` or `MPS`, or lower it to pure qubits for hardware export (`to_qasm`) and qubit-only engines:

```python
import ketrs

c = ketrs.Circuit([2, 3, 2]).h(0).dft(1).cshift(0, 1).shift(1, 1)
sv = ketrs.Statevector.from_circuit(c)
mps = ketrs.MPS.from_circuit(c)

# Lower to pure qubits (Binary or Gray encoding) for optimization, OpenQASM, or GPU/DensityMatrix
qcirc = c.to_qubit_circuit(encoding="gray").optimize(level=3, basis="cx")
dm = ketrs.DensityMatrix.from_circuit(c, encoding="binary")
```
