# Matrix Product States (MPS, PeriodicMPS & Symmetries)

For weakly entangled states on tens or hundreds of qubits, `MPS` (open chains) and `PeriodicMPS` (closed rings) replace exponential $2^n$ storage with tensors of bond dimension $\chi$.

## Ground States with DMRG

Two-site DMRG (`MPS.dmrg`) works for Hamiltonians of arbitrary range (automatically compressing all-to-all terms into a compact MPO) and includes subspace-expansion noise by default so multi-qubit (`>2`-site) interactions cannot trap a product state:

```python
import ketrs

n = 40
terms = []
for i in range(n - 1):
    terms.append(("I" * (n - 2 - i) + "ZZ" + "I" * i, -1.0))
for i in range(n):
    terms.append(("I" * (n - 1 - i) + "X" + "I" * i, -0.5))
H = ketrs.PauliSum(terms)

mps = ketrs.MPS.random(n, bond=8, seed=0, max_bond=32)
energy, sweep_energies, converged = mps.dmrg(H, max_bond=32, cutoff=1e-12)
print(f"E0 = {energy:.8f}, converged={converged}, max bond={max(mps.bond_dimensions)}")
```

---

## Time Evolution: TDVP & TEBD

- **`mps.tdvp(H, time, steps=...)`**: two-site TDVP for Hamiltonians of **any range**. While bonds are below `max_bond`, each step automatically applies global subspace expansion ($H|\psi\rangle$ directions) so long-range and multi-qubit terms evolve accurately even from a product state.
- **`mps.tebd(H, time, steps=..., order=2)`**: Trotter–Suzuki TEBD with parallel updates on disjoint bonds (ideal for nearest-neighbor chains).

```python
# Evolve the state with TDVP
mps.tdvp(H, time=0.5, steps=5)
print("Truncation error:", mps.truncation_error)
```

---

## Fast Batched Expectations, Post-Selection & Sampling

When measuring many local observables on a long chain, pass the sequence directly to `mps.expectation(list)` instead of calling `mps.expectation(...)` in a loop. It builds environments in a single sweep and contracts each Pauli string only over its own support (sharing prefixes and running in parallel):

```python
z_ops = ["I" * (n - 1 - i) + "Z" + "I" * i for i in range(n)]
z_profile = mps.expectation(z_ops)

# Post-select qubit 0 onto |0⟩ and renormalise (returns outcome probability)
state_copy = mps.copy()
p0 = state_copy.project(0, 0)

# Exact sampling (up to 64 qubits for sample_counts)
counts = mps.sample_counts(1000)
```

`MPS.expectation_gradient(circuit, parameters, observable)` supports variational gradients (single/batched parameters and single/multiple observables), and `MPS.run(circuit, noise=...)` / `MPS.sample_circuit(circuit, shots, noise=...)` support quantum trajectories with arbitrary `NoiseModel` channels and classical register widths directly on MPS states.

---

## Conserved Symmetries (`Charge` & `with_charges`)

If your Hamiltonian conserves one or more Abelian $\mathrm{U}(1)$ or $\mathbb{Z}_n$ charges (such as particle number, $S^z$, parity, or local Gauss laws in a lattice gauge theory), convert the state with `with_charges`.

Every bond is decomposed into charge sectors and DMRG / TDVP run on block-sparse tensors with a charge-graded MPO:

```python
import ketrs

n = 20
# Build an XXZ Heisenberg chain conserving total particle number (∑ Z_i)
terms = []
for i in range(n - 1):
    for p, c in [("XX", 0.5), ("YY", 0.5), ("ZZ", 1.0)]:
        terms.append(("I" * (n - 2 - i) + p + "I" * i, c))
H_xxz = ketrs.PauliSum(terms)

# Start from a Néel state (half filling: 10 qubits in |1⟩)
neel = ketrs.Circuit(n)
for q in range(0, n, 2):
    neel.x(q)

charge = ketrs.Charge.weights([1] * n)
sym = ketrs.MPS.from_circuit(neel, max_bond=64).with_charges([charge])

energy, _, converged = sym.dmrg(H_xxz, max_bond=64)
print(f"Symmetric DMRG E0 = {energy:.8f}, total charge = {sym.total_charge}")
print("Middle bond sectors:", sym.bond_sectors(n // 2))
```

Available charge constructors:

- `Charge.weights(weights)`: $\mathrm{U}(1)$ charge counting `weights[q]` when qubit `q` is $|1\rangle$.
- `Charge.u1(values)`: $\mathrm{U}(1)$ charge with explicit `(val_for_0, val_for_1)` per qubit (e.g. `[(1, -1)] * n` for $2 S^z$).
- `Charge.modulo(n, values)`: $\mathbb{Z}_n$ charge added modulo $n$ (e.g. parity with `n=2`).

!!! note "Applying gates to a symmetric MPS"
    DMRG, TDVP, `expectation` (single or list), `project`, `sample`, and `copy` all work directly on symmetric MPS. To apply arbitrary circuit gates, convert back first via `sym.to_dense()`.

---

## Periodic Rings (`PeriodicMPS`)

For systems with periodic boundary conditions, `PeriodicMPS` represents a periodic-trace MPS

$$
\psi(b_0 \dots b_{n-1}) = \operatorname{Tr}\!\left(A^{[0]b_0} \cdots A^{[n-1]b_{n-1}}\right)
$$

with a direct $(n-1, 0)$ seam bond and Pippan–White–Evertz adaptive transfer-matrix compression:

```python
import ketrs

n = 16
# Periodic transverse-field Ising ring (including the (n-1, 0) wrap-around bond)
terms = []
for i in range(n):
    j = (i + 1) % n
    chars = ["I"] * n
    chars[n - 1 - i] = "Z"
    chars[n - 1 - j] = "Z"
    terms.append(("".join(chars), -1.0))
    chars = ["I"] * n
    chars[n - 1 - i] = "X"
    terms.append(("".join(chars), -0.5))
H_ring = ketrs.PauliSum(terms)

pmps = ketrs.PeriodicMPS.random(n, bond=4, seed=0, max_bond=32)
energy, _, converged = pmps.dmrg(H_ring, max_bond=32)
print(f"Periodic ring E0 = {energy:.8f}, seam bond = {pmps.bond_dimensions[-1]}")

pmps.tdvp(H_ring, time=0.2, steps=2)
```

`PeriodicMPS` supports `dmrg`, `tdvp`, `tebd`, `run`, `with_charges`, `expectation` (single or list), `inner`, `project`, `sample_counts`, and Vulkan FP64 GPU acceleration (`gpu=True` or `pmps.gpu = True`).

---

## Mixed-Dimension MPS (`MPS(dims=...)`)

Passing a sequence of local dimensions (e.g. `ketrs.MPS([2, 3, 2])` or `ketrs.MPS.from_circuit(mixed_circuit)`) automatically dispatches to the native mixed-dimension sparse-MPO engine, with real `float64` fast paths, automatic 2-site vs GSE-1-site DMRG/TDVP, `tdvp_step` for time-dependent ramps, zip-up `apply_operator` / `apply_mpo`, and parallel Ferris–Vidal sampling. Bosonic CV MPS states also bridge cleanly via `BosonicMps.to_mps()` and `BosonicMps.from_mps(mps)`.
