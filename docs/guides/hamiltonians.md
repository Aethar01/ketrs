# Hamiltonians, Evolution, Ground States & VQE

`ketrs` operates directly on symbolic Pauli sums (`PauliSum`) without building an explicit $2^n \times 2^n$ matrix, enabling fast expectation values, exact Krylov time evolution, matrix-free Lanczos diagonalization, and adjoint differentiation.

## Building Hamiltonians (`PauliSum`)

Construct a Hermitian operator from `(label, coefficient)` pairs (rightmost character is qubit `0`):

```python
import ketrs

# 6-qubit transverse-field Ising model: H = -∑ Z_i Z_{i+1} - 0.5 ∑ X_i
n = 6
terms = []
for i in range(n - 1):
    terms.append(("I" * (n - 2 - i) + "ZZ" + "I" * i, -1.0))
for i in range(n):
    terms.append(("I" * (n - 1 - i) + "X" + "I" * i, -0.5))

H = ketrs.PauliSum(terms).simplify()
print(H, "norm bound:", H.coefficient_norm())
```

Anywhere an observable is expected (`expectation`, `evolve`, `dmrg`, `tdvp`, `lowest_eigenstates`), you may also pass a single string like `"ZZ"` or a plain list of `(label, coeff)` pairs. On every discrete engine (`Statevector`, `GpuStatevector`, `MPS`, `PeriodicMPS`, `DensityMatrix`, `SectorStatevector`, `StabilizerState`), passing a sequence of observables to `state.expectation([obs1, obs2, ...])` evaluates the batch in parallel and returns a 1-D `float64` NumPy array.

### Sparse Matrix Operators (`SparseOperator`)

If your Hermitian operator is sparse in the computational basis but expensive as a Pauli sum, wrap a SciPy CSR matrix (or dense NumPy array) directly:

```python
import scipy.sparse as sp
import ketrs

mat = sp.diags([1.0, -1.0, -1.0, 1.0], format="csr")
op = ketrs.SparseOperator.from_scipy(mat)

state = ketrs.Statevector.from_circuit(ketrs.Circuit(2).h(0).cx(0, 1))
print(state.expectation(op))  # 1.0
```

`SparseOperator` is supported by `Statevector.expectation`, `apply_operator`, `evolve`, and `lowest_eigenstates`.

### Mixed-Dimension Operators & Sparse MPOs (`Operator`, `MPO`)

For mixed-dimension systems (`dims = [d_0, d_1, ...]`, such as spin–boson or lattice gauge models), define a Hamiltonian once with `Operator.from_terms`:

```python
import numpy as np
import ketrs

sz2 = np.diag([0.5, -0.5])
sz3 = np.diag([1.0, 0.0, -1.0])
H_mixed = ketrs.Operator.from_terms([2, 3], one_site_ops={0: sz2, 1: sz3})

# Runs natively on Statevector, MPS (DMRG/TDVP), and lowest_eigenstates
es = ketrs.lowest_eigenstates(H_mixed, k=2)
print("Ground energy:", es[0].energy)

# Compile lazily to a compressed sparse MPO or a qubit PauliSum (Binary or Gray)
mpo = H_mixed.to_mpo()
pauli = H_mixed.to_pauli_sum(encoding="gray")
```

---

## Exact Time Evolution (`evolve`)

`Statevector.evolve`, `SectorStatevector.evolve`, and `GpuStatevector.evolve` compute $\exp(-iHt)|\psi\rangle$ to machine precision via matrix-free Krylov time-stepping:

```python
import ketrs

psi = ketrs.Statevector(6)
psi.evolve(H, time=1.5)
print("Energy after quench:", psi.expectation(H))
```

For Trotterized circuit evolution instead of exact Krylov evolution, use `Circuit.pauli_evolution(H, time, steps=..., order=...)`.

---

## Exact Ground & Excited States (`lowest_eigenstates`)

Find the `k` lowest eigenstates by matrix-free Lanczos iteration with deflation:

```python
import ketrs

states = ketrs.lowest_eigenstates(H, n_qubits=6, k=2)
for idx, eig in enumerate(states):
    print(f"E_{idx} = {eig.energy:.10f}  (residual {eig.residual:.1e})")
```

### Restricting to a Symmetry Sector (`SectorBasis`)

When $H$ conserves particle number, spin projection, or charge, restrict both time evolution and Lanczos diagonalization to the fixed Hamming-weight subspace:

```python
import ketrs

# Half filling on 12 qubits: C(12, 6) = 924 states instead of 4096
basis = ketrs.SectorBasis(12, [(range(12), 6)])
print("Sector dimension:", basis.dim)

# Start in a basis state inside the sector (e.g. Néel state 0b010101010101)
neel = sum(1 << q for q in range(0, 12, 2))
psi = ketrs.SectorStatevector(basis, neel)
# psi.evolve(H_conserving, time=1.0)

# Or diagonalize directly inside the sector:
# ground = ketrs.lowest_eigenstates(H_conserving, n_qubits=12, k=1, sector=basis)[0]
```

You can pass multiple `(qubits, weight)` constraints to `SectorBasis`, such as separate spin-up and spin-down particle numbers for a Fermi–Hubbard model.

---

## Variational Circuits, Unified Gradients & JAX / PyTorch Bridges

`expectation_gradient` computes both $\langle\psi(\theta)|H|\psi(\theta)\rangle$ and its exact gradient $\nabla\langle H\rangle$ in one adjoint pass (costing ~2.3–3.5 forward evaluations regardless of the number of parameters) across `Statevector`, `GpuStatevector`, and `MPS`.

It accepts a single parameter vector `(p,)` or a 2-D batch `(b, p)`, and a single observable or a sequence of `m` observables:

| Parameters | Observables | Return `(value, gradient)` shapes |
|---|---|---|
| 1-D `(p,)` | Single | `(float, (p,))` |
| 1-D `(p,)` | Sequence of `m` | `((m,), (m, p))` |
| 2-D `(b, p)` | Single | `((b,), (b, p))` |
| 2-D `(b, p)` | Sequence of `m` | `((b, m), (b, m, p))` |

```python
import numpy as np
from scipy.optimize import minimize
import ketrs

n = 4
ansatz = ketrs.Circuit(n)
params = ansatz.parameters(2 * n)
for q in range(n):
    ansatz.ry(params[q], q)
for q in range(n - 1):
    ansatz.cx(q, q + 1)
for q in range(n):
    ansatz.ry(params[n + q], q)

H4 = ketrs.PauliSum([
    ("IIZZ", -1.0), ("IZZI", -1.0), ("ZZII", -1.0),
    ("IIIX", -0.5), ("IIXI", -0.5), ("IXII", -0.5), ("XIII", -0.5),
])

zero = ketrs.Statevector(n)

def loss_and_grad(x):
    return zero.expectation_gradient(ansatz, x, H4)

res = minimize(loss_and_grad, np.zeros(2 * n), jac=True, method="BFGS")
print(f"VQE energy: {res.fun:.8f}")

# Multi-observable Jacobian and batched parameter evaluation in one call:
batch = np.random.default_rng(0).uniform(size=(16, 2 * n))
vals, jac = zero.expectation_gradient(ansatz, batch, [H4, "ZZZZ", "XXXX"])
```

### Differentiable JAX & PyTorch Primitives

Install `"ketrs[jax]"` or `"ketrs[torch]"` to differentiate `ketrs` circuits seamlessly inside JAX or PyTorch training loops:

=== "JAX (`ketrs.jax`)"

    ```python
    import jax
    import jax.numpy as jnp
    import ketrs.jax as kjax

    # Single or multiple observables; works with jit, grad, jacrev, and vmap
    f = jax.jit(kjax.expectation(ansatz, H4))
    val, grad = jax.value_and_grad(f)(jnp.zeros(2 * n))

    # Vectorized over a batch of parameter vectors
    batch_vals = jax.vmap(f)(jnp.ones((16, 2 * n)))

    # Multi-observable Jacobian
    f_multi = kjax.expectation(ansatz, [H4, "ZZZZ"])
    jac = jax.jacrev(f_multi)(jnp.zeros(2 * n))
    ```

=== "PyTorch (`ketrs.torch`)"

    ```python
    import torch
    import ketrs.torch as ktorch

    theta = torch.zeros(2 * n, dtype=torch.float64, requires_grad=True)
    loss = ktorch.expectation(ansatz, theta, H4)
    loss.backward()
    print(theta.grad)

    # Arbitrary leading batch dimensions and multiple observables
    batch = torch.randn(8, 2 * n, dtype=torch.float64, requires_grad=True)
    out = ktorch.expectation(ansatz, batch, [H4, "ZZZZ"])  # shape (8, 2)
    out.sum().backward()
    ```

For custom losses (such as state overlap $|\langle\phi|\psi(\theta)\rangle|^2$), use `Statevector.adjoint_gradient(circuit, parameters, final_state, cotangent)`. Both `expectation_gradient` and `adjoint_gradient` also exist on `GpuStatevector`, and `MPS.expectation_gradient` computes parameter-shift gradients on MPS.
