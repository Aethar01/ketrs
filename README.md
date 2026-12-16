<div align="center">

# ketrs

**A fast quantum computer simulator in Rust, with Python bindings and Vulkan GPU acceleration.**

[![CI](https://github.com/Aethar01/ketrs/actions/workflows/ci.yml/badge.svg)](https://github.com/Aethar01/ketrs/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-github%20pages-blue.svg)](https://aethar01.github.io/ketrs/)
[![PyPI](https://img.shields.io/pypi/v/ketrs.svg)](https://pypi.org/project/ketrs/)
[![crates.io](https://img.shields.io/crates/v/ketrs.svg)](https://crates.io/crates/ketrs)
[![docs.rs](https://docs.rs/ketrs/badge.svg)](https://docs.rs/ketrs)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/ketrs.svg)](https://pypi.org/project/ketrs/)
[![License: MIT / Apache-2.0](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-blue.svg)](#license)

[Docs](https://aethar01.github.io/ketrs/) · [Install](#install) · [Quick Start](#quick-start) · [Choosing an Engine](#choosing-an-engine) · [Recipes](#recipes) · [Example](#example-lattice-schwinger-model) · [Benchmarks](#benchmarks) · [Development](#development)

</div>

---

- **Fast out of the box:** 3–9× faster than Qiskit Aer on CPU statevectors, 8–75× faster than PennyLane 2.0 on statevectors & adjoint gradients, 18–460× faster on dynamic circuits, up to 2× faster than raw C++ Stim on noisy Clifford sampling, and 211–269× faster on Ross–Selinger `gridsynth`.
- **Vendor-neutral GPU:** Vulkan 1.2 compute shaders across NVIDIA, AMD, Intel, and Apple Silicon (MoltenVK) with all 4 CPU dtypes (`complex128`, `complex64`, `float64`/`real`, `float32`) — no CUDA or ROCm needed.
- **Write once, pick an engine:** one `Circuit`, `Operator` / `PauliSum`, and `NoiseModel` across statevectors, GPU, density matrices, MPS/DMRG/TDVP, and stabilizers, plus a continuous-variable (`ketrs.cv`) & hybrid suite.
- **Interop & autodiff:** Qiskit, PennyLane (preserving symbolic parameters), OpenQASM 3, JAX (`jit`/`grad`/`jacrev`/`vmap`), and PyTorch (`autograd`).

---

## Install

### Python

```sh
pip install ketrs               # Python 3.10+ (including 3.14t); includes Vulkan GPU support
pip install "ketrs[qiskit]"     # Qiskit converter
pip install "ketrs[pennylane]"  # PennyLane converter (0.38+ and 2.0)
pip install "ketrs[jax]"        # JAX bridge
pip install "ketrs[torch]"      # PyTorch bridge
```

Prebuilt wheels ship for Linux (x86-64, arm64), Windows (x86-64), and macOS (Apple Silicon, bundling MoltenVK in single precision). Source builds require Rust 1.88+.

### Rust

```sh
cargo add ketrs                 # CPU engines
cargo add ketrs --features gpu  # adds GpuStatevector and GPU MPS sweeps
```

---

## Quick Start

### Python

```python
import ketrs

bell = ketrs.Circuit(2).h(0).cx(0, 1)
state = ketrs.Statevector.from_circuit(bell, seed=42)

print(state.probabilities())     # [0.5 0.  0.  0.5]
print(state.sample_counts(1000)) # {'00': ~500, '11': ~500}
print(state.expectation("ZZ"))   # 1.0
```

### Rust

```rust
use ketrs::{Circuit, PauliSum, Statevector};

fn main() {
    let mut bell = Circuit::new(2);
    bell.h(0).cx(0, 1);

    let state = Statevector::from_circuit(&bell);
    let zz = PauliSum::from_list([("ZZ", 1.0)]).unwrap();
    println!("probs={:?}, <ZZ>={}", state.probabilities(), state.expectation(&zz).unwrap());
}
```

> **Qubit ordering (matches Qiskit):** Qubit `0` is the **least significant bit** and the **rightmost** character (`"10"` → `q1=1, q0=0`; `"XZ"` → `X` on `q1`, `Z` on `q0`).

---

## Choosing an Engine

All discrete engines share `Circuit` (qubits or mixed `dims`), `Operator` / `PauliSum`, and `NoiseModel`. Write one circuit, run it noiseless or noisy (`from_circuit`/`run`/`sample_circuit` with `noise=`) on any engine, estimate FTQC resources (`estimate_resources()`), or compile to OpenQASM 3 / Clifford+T (`optimize(basis="cx" | "clifford+t")`).

| What you need | Engine | Highlights |
|---|---|---|
| **Exact circuits (CPU)** | `Statevector` | Qubits (`complex128`/`complex64`/`float64`/`float32`) & mixed `dims`. Adjoint gradients, Krylov `evolve`, Lanczos `ground_state`, dynamic circuits, noisy trajectories. |
| **Large exact circuits (GPU)** | `GpuStatevector` | Any Vulkan 1.2 GPU, VRAM-bounded (64-bit chunking) across all 4 CPU dtypes. Gates, expectations, sampling, gradients, `evolve`, noisy trajectories. |
| **Fixed particle / spin / charge** | `SectorStatevector` | Stores only basis states matching `SectorBasis` Hamming-weight constraints. |
| **Exact mixed states** | `DensityMatrix` | Exact Kraus channels & `NoiseModel`s (1.3–4.2× faster than Aer), including dynamic circuits. Above ~14q, pass the same `NoiseModel` to any trajectory engine. |
| **Many-body open chains** | `MPS` | Qubits or mixed `dims`: DMRG, TDVP, TEBD, conserved `U(1)`/`Zₙ` charges, gradients, noisy trajectories, Vulkan FP64 GPU sweeps. |
| **Many-qubit closed rings** | `PeriodicMPS` | Closed-ring MPS with `(n-1, 0)` seam gates, compressed periodic DMRG, TDVP, TEBD, conserved charges, GPU sweeps. |
| **Clifford circuits** | `StabilizerState` | Thousands of qubits via bit-sliced CHP tableau + 256-shot SIMD noisy Pauli-frame sampler (matches/beats raw Stim; 2× faster on noisy circuits). |

Continuous-variable (qumode) engines and qubit–qumode `HybridState` live in `ketrs.cv` — see the [Qumodes & Hybrids guide](https://aethar01.github.io/ketrs/guides/qumodes/).

---

## Recipes

Short snippets showing the core API; see the [full guides](https://aethar01.github.io/ketrs/guides/circuits/) for details.

### 1. Qiskit, PennyLane, & OpenQASM 3

Convert Qiskit circuits (including parameters, `PauliEvolutionGate`, and control flow), PennyLane QNodes/templates (preserving symbolic parameters), or OpenQASM 3 ([guide](https://aethar01.github.io/ketrs/guides/qiskit-and-qasm/)):

```python
import ketrs
from ketrs.qiskit import from_qiskit
from ketrs.pennylane import from_pennylane, pauli_sum_from_pennylane

# Qiskit -> ketrs
circ = from_qiskit(qiskit_qc)
vals = ketrs.Statevector.from_circuit(circ).expectation(["ZZZ", "XXX"])

# PennyLane QNode -> parametric ketrs circuit + adjoint gradient
kc = from_pennylane(qnode, args=([0.1, 0.2],), parametric=True)
H = pauli_sum_from_pennylane(qml_obs, wires=[0, 1])
val, grad = ketrs.Statevector(2).expectation_gradient(kc, [0.3, 0.7], H)

# OpenQASM 3 round-trip
bell = ketrs.from_qasm('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];')
qasm3_str = bell.to_qasm()
```

### 2. Vulkan GPU

Runs on NVIDIA, AMD, Intel, and Apple Silicon with zero CUDA/ROCm setup ([guide](https://aethar01.github.io/ketrs/guides/gpu/)):

```python
import ketrs

circ = ketrs.library.qft(22)
gpu_state = ketrs.GpuStatevector.from_circuit(circ, dtype="complex64")  # or omit dtype for auto
print(ketrs.gpu_device(), gpu_state.expectation("I" * 21 + "Z"))
```

### 3. Optimization, Clifford+T (`gridsynth`), & FTQC resources

Lossless optimization (`level=0..3`) targeting `"native"`, `"cx"`, or fault-tolerant `"clifford+t"` (pure-Rust Ross–Selinger `gridsynth`), plus microsecond memoized resource estimation ([guide](https://aethar01.github.io/ketrs/guides/circuits/)):

```python
import ketrs

H = ketrs.PauliSum([("XXII", 0.5), ("YYII", 0.5), ("IIXX", 0.5), ("IIYY", 0.5), ("ZZZZ", 0.25)])
circ = ketrs.Circuit(4).pauli_evolution(H, time=0.5, steps=2, order=2)

opt = circ.optimize(level=3, basis="cx")
ft = circ.optimize(level=2, basis="clifford+t", eps=1e-6)  # ~3.02 log2(1/eps) T gates per Rz

res = ketrs.Circuit(4).pauli_evolution(H, time=50.0, steps=100_000, order=2).estimate_resources(eps=1e-10)
print(f"T-count: {res.t_count:,} across {res.total_gates:,} gates")
```

### 4. Gradients & JAX / PyTorch autodiff

`expectation_gradient` unifies single/batched parameters (`(p,)` or `(b, p)`) and single/multiple observables across `Statevector`, `GpuStatevector`, and `MPS`, and plugs directly into JAX and PyTorch ([guide](https://aethar01.github.io/ketrs/guides/hamiltonians-and-vqe/)):

```python
import jax, jax.numpy as jnp
import ketrs, ketrs.jax as kjax

ansatz = ketrs.Circuit(4)
theta = ansatz.parameters(4)
for q in range(4): ansatz.ry(theta[q], q)
for q in range(3): ansatz.cx(q, q + 1)
ansatz.rz(2.0 * theta[0] - 0.5 * theta[1] + 0.1, 0)  # affine parameter expression

H = ketrs.PauliSum([("IIZZ", -1.0), ("IZZI", -1.0), ("ZZII", -1.0), ("IIIX", -0.5)])
vals, jac = ketrs.Statevector(4).expectation_gradient(ansatz, jnp.ones((16, 4)), [H, "ZZZZ"])

f = jax.jit(kjax.expectation(ansatz, H))
val, grad = jax.value_and_grad(f)(jnp.array([0.2, 0.4, 0.6, 0.8]))
```

### 5. Hamiltonians, exact `exp(-iHt)`, & ground states

Matrix-free Krylov evolution and Lanczos eigenstates — also supports `SectorBasis` symmetry sectors and `SparseOperator.from_scipy(csr)` ([guide](https://aethar01.github.io/ketrs/guides/hamiltonians-and-vqe/)):

```python
import ketrs

H = ketrs.PauliSum([("IIZZ", -1.0), ("IZZI", -1.0), ("ZZII", -1.0), ("IIIX", -0.5), ("IIXI", -0.5)])
psi = ketrs.Statevector(4)
psi.evolve(H, time=1.5)

ground = ketrs.lowest_eigenstates(H, n_qubits=4, k=1)[0]
print(f"E0 = {ground.energy:.10f}, <H(t)> = {psi.expectation(H):.6f}")
```

### 6. Noise models & dynamic circuits

Pass the same `NoiseModel` to `DensityMatrix`, `Statevector`, `GpuStatevector`, `MPS`, or `StabilizerState` — including mid-circuit measurements, `reset`, `if_test`/`if_expr`, and `while_loop`/`for_loop` ([guide](https://aethar01.github.io/ketrs/guides/noise-and-control-flow/)):

```python
import ketrs

noise = ketrs.NoiseModel(
    one_qubit=ketrs.Channel.depolarizing(0.005),
    two_qubit=ketrs.Channel.depolarizing(0.02, n_qubits=2),
    readout=(0.01, 0.02),
)
bell = ketrs.Circuit(2).h(0).cx(0, 1)
rho = ketrs.DensityMatrix.from_circuit(bell, noise=noise)

dyn = ketrs.Circuit(2, 2).h(0).measure(0, 0).if_test(0, 1, ketrs.Circuit(2, 2).x(1)).measure(1, 1)
counts = ketrs.Statevector(2, seed=0).sample_circuit(dyn, shots=1000, noise=noise)
```

### 7. MPS, DMRG, TDVP, & conserved symmetries

Open chains (`MPS`) and closed rings (`PeriodicMPS`) with DMRG, TDVP, TEBD, block-sparse `U(1)`/`Zₙ` charges (`with_charges`), and optional Vulkan FP64 GPU sweeps (`mps.gpu = True`) ([guide](https://aethar01.github.io/ketrs/guides/mps/)):

```python
import ketrs

n = 40
H = ketrs.PauliSum(
    [("I" * (n - 2 - i) + "ZZ" + "I" * i, -1.0) for i in range(n - 1)]
    + [("I" * (n - 1 - i) + "X" + "I" * i, -0.5) for i in range(n)]
)
mps = ketrs.MPS.random(n, bond=8, seed=0, max_bond=32)
energy, _, converged = mps.dmrg(H, max_bond=32)
mps.tdvp(H, time=0.2, steps=2)
z_profile = mps.expectation(["I" * (n - 1 - i) + "Z" + "I" * i for i in range(n)])
```

### 8. Thousands of Clifford qubits (`StabilizerState`)

Exact CHP tableau and 256-shot SIMD noisy Pauli-frame sampling for arbitrary qubit and classical-bit counts ([guide](https://aethar01.github.io/ketrs/guides/noise-and-control-flow/)):

```python
import ketrs

stab = ketrs.StabilizerState.from_circuit(ketrs.library.ghz(1000))
print("⟨Z_0 Z_999⟩ =", stab.expectation("Z" + "I" * 998 + "Z"))  # 1.0

noise = ketrs.NoiseModel(
    one_qubit=ketrs.Channel.depolarizing(0.001),
    two_qubit=ketrs.Channel.depolarizing(0.001, n_qubits=2),
    readout=(0.005, 0.005),
)
ghz100 = ketrs.library.ghz(100).measure_all()
counts = ketrs.StabilizerState(100, seed=0).sample_circuit(ghz100, shots=10_000, noise=noise)
```

---

## Example: Lattice Schwinger Model

[`examples/schwinger`](https://github.com/Aethar01/ketrs/tree/main/examples/schwinger) simulates 1+1D lattice QED with all-to-all electric-field couplings across three engines:

1. **Quench particle production:** exact Krylov evolution in charge-neutral `SectorStatevector` (20 sites: 184,756 vs 1,048,576 amplitudes), cross-checked against Trotter `Statevector`.
2. **Interacting vacuum up to 100 sites:** `MPS.dmrg` with automatic `O(N)` MPO compression, validated to ~10⁻¹¹ against exact sector Lanczos.

![Particle production and vacuum density in the lattice Schwinger model](https://raw.githubusercontent.com/Aethar01/ketrs/main/examples/schwinger/schwinger.png)

```sh
python examples/schwinger/schwinger.py
```

---

## Benchmarks

Headline speedups against Qiskit Aer 0.18 (fastest configuration at each size), PennyLane 2.0 (`lightning.qubit` / `default.clifford` / `gridsynth`), raw C++ Stim 1.17, and SciPy. Scripts in [`bench/`](https://github.com/Aethar01/ketrs/tree/main/bench).

| Benchmark | Hardware | Baseline | ketrs speedup |
|---|---|---|---:|
| **CPU statevector** (18–26q ansatz & QFT) | Ryzen 5 5600X | Qiskit Aer 0.18 CPU | **2.2–9.1×** |
| **Statevector & adjoint gradients** (12–22q) | Apple M5 | PennyLane 2.0 `lightning.qubit` + JAX | **7.9–47.1×** |
| **Multi-obs Jacobian & batched grad** (14–18q) | Apple M5 | PennyLane 2.0 `lightning.qubit` + JAX | **6.4–75.0×** |
| **Stabilizer sampling** (100–1000q, 10k shots) | Apple M5 | PennyLane 2.0 / Raw C++ Stim 1.17 | **79–293×** / **1.00–2.04×** |
| **Clifford+T `gridsynth`** (10 Rz + 5 CX) | Apple M5 | PennyLane 2.0 `gridsynth` | **211–269×** |
| **GPU statevector, f32** (22–28q ansatz & QFT) | NVIDIA RTX 4090 | Aer 0.18 CUDA | **2.3–4.2×** |
| **GPU statevector, f64** (22–28q ansatz & QFT) | NVIDIA RTX 4090 | Best of Aer CUDA / cuStateVec | **1.7–2.3×** |
| **Mid-circuit measurement** (12–20q, 1000 shots) | Ryzen 5 5600X | Best of Aer / Aer shot-branching | **18–460×** |
| **MPS TEBD** (50–100q, χ = 32–128) | Ryzen 5 5600X | Aer MPS | **6.3–32.5×** |
| **MPS GPU TDVP & DMRG** (64–192q, χ = 64) | RX 9060 XT (Vulkan FP64) | ketrs CPU (3 threads) | **2.7–3.4×** |
| **Symmetric MPS TDVP** (194q gauge theory, χ = 64–256) | Ryzen 5 5600X (6 threads) | ketrs dense GPU (RX 9060 XT) | **28–137×** |
| **Exact `exp(-iHt)` & Lanczos** (14–20q Heisenberg) | Ryzen 5 5600X | SciPy `expm_multiply` / `eigsh` | **2.8–17.0×** |

<details>
<summary><strong>Detailed benchmark tables & methodology</strong> (click to expand)</summary>

Measured on a Ryzen 5 5600X and an AMD RX 9060 XT (through Vulkan), against Qiskit Aer 0.18 in its fastest configuration (passive OpenMP waiting, and fusion on or off, whichever is faster at each size). In the bar charts each block is 1× unless noted.

### Statevector circuits (CPU & AMD Vulkan GPU)

End to end from `|0…0⟩` to the final amplitudes. The GPU column is compared with ketrs on the CPU, not with Aer: Aer's GPU mode needs CUDA, which this card can't run (see below for an NVIDIA card). GPU times are in double precision, which consumer cards run at a fraction of their single-precision speed, and include downloading the state.

*Layered ansatz: 10 layers of Ry rotations and a CNOT chain*

| Qubits | Aer | ketrs | vs Aer | ketrs GPU | GPU vs CPU |
|---:|---:|---:|:---|---:|:---|
| 18 | 37.1 ms | 7.1 ms | `█████▎` 5.2× | 5.5 ms | `█▎` 1.3× |
| 20 | 115.7 ms | 52.3 ms | `██▎` 2.2× | 20.0 ms | `██▋` 2.6× |
| 22 | 736.8 ms | 125.3 ms | `█████▉` 5.9× | 78.3 ms | `█▋` 1.6× |
| 24 | 3.12 s | 555.4 ms | `█████▋` 5.6× | 238.2 ms | `██▍` 2.3× |
| 26 | 13.82 s | 2.42 s | `█████▊` 5.7× | 935.2 ms | `██▋` 2.6× |

*Quantum Fourier transform*

| Qubits | Aer | ketrs | vs Aer | ketrs GPU | GPU vs CPU |
|---:|---:|---:|:---|---:|:---|
| 18 | 18.8 ms | 3.6 ms | `█████▎` 5.2× | 2.6 ms | `█▍` 1.4× |
| 20 | 71.9 ms | 16.1 ms | `████▌` 4.5× | 11.8 ms | `█▍` 1.4× |
| 22 | 236.0 ms | 70.7 ms | `███▍` 3.3× | 40.3 ms | `█▊` 1.8× |
| 24 | 1.33 s | 169.9 ms | `███████▉` 7.8× | 171.6 ms | `█` 1.0× |
| 26 | 6.21 s | 678.7 ms | `█████████▏` 9.1× | 613.0 ms | `█▏` 1.1× |

Against Qiskit's NumPy `quantum_info.Statevector`, ketrs is 29–87× faster at 18–20 qubits. Below 18 qubits the comparison with Aer is dominated by Aer's per-job overhead of about 2 ms, so it is left out.

On the GPU, gates are batched into shared-memory tiles over any set of 10 qubits (11 on NVIDIA), taking gates out of order where they commute, so most of a circuit takes one pass over GPU memory per tile rather than per gate. Expectation values computed on the GPU are 14–15× faster than downloading the state; 29 qubits (8 GiB) runs on a 16 GB card.

### Against Aer on an NVIDIA GPU (RTX 4090)

Rented RTX 4090, against Aer 0.18's CUDA backend at matching precision, and in double precision also with cuStateVec (taking the faster). Times are GPU work only, reading back one `⟨Z⟩`: that host downloaded states at about 1 GB/s for both simulators, which would otherwise dominate. The 4090 runs doubles at 1/64 of its float speed, so single precision is the case it is built for.

| Circuit | Qubits | Aer f32 | ketrs f32 | vs Aer | best Aer f64 | ketrs f64 | vs Aer |
|---|---:|---:|---:|:---|---:|---:|:---|
| Layered | 22 | 37.4 ms | 14.1 ms | `██▋` 2.7× | 32.5 ms | 18.1 ms | `█▊` 1.8× |
| Layered | 24 | 158.5 ms | 45.5 ms | `███▌` 3.5× | 129.5 ms | 56.4 ms | `██▎` 2.3× |
| Layered | 26 | 671.7 ms | 176.7 ms | `███▊` 3.8× | 498.5 ms | 247.3 ms | `██` 2.0× |
| Layered | 28 | 2.86 s | 687.5 ms | `████▏` 4.2× | 2.09 s | 1.02 s | `██` 2.0× |
| QFT | 22 | 25.0 ms | 9.9 ms | `██▌` 2.5× | 21.9 ms | 13.0 ms | `█▋` 1.7× |
| QFT | 24 | 68.0 ms | 27.5 ms | `██▌` 2.5× | 73.2 ms | 43.7 ms | `█▋` 1.7× |
| QFT | 26 | 255.5 ms | 110.0 ms | `██▍` 2.3× | 304.5 ms | 182.3 ms | `█▋` 1.7× |
| QFT | 28 | 1.08 s | 380.7 ms | `██▉` 2.8× | 1.33 s | 720.2 ms | `█▉` 1.8× |

### Mid-circuit measurement

1000 shots of circuits that measure, reset, and branch partway through, ending with every qubit measured. *Feed-forward* is 4 layers of the ansatz above, two measurements with corrections conditioned on them, and 4 more layers; *repeat until success* re-prepares and measures an entangled qubit until it reads 1, then runs 4 more layers. Aer runs with and without its shot branching (off by default), and the faster counts. One block is 20×.

| Circuit | Qubits | Aer | Aer, shot branching | ketrs | vs best Aer |
|---|---:|---:|---:|---:|:---|
| Feed-forward | 12 | 300 ms | 64.2 ms | 896 µs | `███▋` 72× |
| Feed-forward | 16 | 7.63 s | 1.36 s | 7.2 ms | `█████████▌` 189× |
| Feed-forward | 20 | 160.0 s | 31.7 s | 69.0 ms | `███████████████████████` 460× |
| Repeat until success | 12 | 347 ms | 127 ms | 7.0 ms | `▉` 18× |
| Repeat until success | 16 | 7.26 s | 2.24 s | 49.4 ms | `██▎` 45× |
| Repeat until success | 20 | 143.1 s | 45.2 s | 428 ms | `█████▎` 106× |

ketrs follows each distinct measurement history once, splitting the shots between outcomes by binomial draws, and samples the final measurements from each history's state. Most of the gap is that last step: with control flow in a circuit, Aer measures the final qubits shot by shot (or branch by branch) instead of sampling them. The two agree on the counts' distribution.

### MPS TEBD

TEBD of a transverse-field Ising chain (second-order Trotter, Δt = 0.1) against Aer's MPS method with the same bond-dimension cap χ. Commuting Trotter terms are packed into layers and disjoint bonds are updated in parallel. The two agree on `⟨Z⟩` to the truncation level. One block is 2×.

| Qubits | Steps | χ cap | ketrs | Aer MPS | Speedup |
|---:|---:|---:|---:|---:|:---|
| 50 | 10 | 32 | 0.01 s | 0.04 s | `███▏` 6.3× |
| 100 | 10 | 32 | 0.01 s | 0.07 s | `█████▊` 11.5× |
| 50 | 20 | 64 | 0.02 s | 0.18 s | `████▌` 9.0× |
| 100 | 20 | 64 | 0.03 s | 0.38 s | `███████▎` 14.6× |
| 100 | 40 | 128 | 2.33 s | 75.73 s | `████████████████▎` 32.5× |

### MPS on the GPU

With and without `mps.gpu = True` on the RX 9060 XT, at bond dimension cap χ = 64: one two-site TDVP step (Δt = 0.6) of a 192-qubit Schwinger model with link registers (1537 Pauli terms, MPO bond dimension ~25), from a warmed-up state; and six DMRG sweeps from a Néel state for a 64-qubit J₁–J₂ Heisenberg chain (J₂ = 0.2). GPU and CPU reach the same bond dimensions and energies to 10⁻¹⁰. The CPU had three threads (the other three cores were busy). One block is 1×.

| Workload | Mean bond | GPU | CPU, 3 threads | Speedup |
|---|---:|---:|---:|:---|
| TDVP step | 56 | 38.3 s | 130.5 s | `███▍` 3.4× |
| DMRG, 6 sweeps | 50 | 12.2 s | 33.6 s | `██▊` 2.7× |

The GPU applies the effective Hamiltonians (~95% of CPU time) and runs the Krylov and Lanczos recurrences; SVDs and subspace expansion stay on the CPU. Consumer cards run 64-bit floats at a fraction of their 32-bit speed (~400 GFLOP/s here), so the gain depends on the card's FP64 rate and free CPU cores.

### Symmetric MPS

Preparing a wave packet in a 194-qubit Schwinger model with link registers (48 sites, three qubits per link, two packet ancillas): two TDVP steps of a 4032-term generator on the DMRG vacuum, then projecting the packet's ancilla. Symmetric, with the total charge and the 48 Gauss laws as charges (`with_charges`), against dense on the RX 9060 XT (TDVP alone). The charge-graded MPO is 3–4× narrower than the Pauli one, and block-sparse environments take 28–33× less memory (0.14 GB vs 4.1 GB at χ = 256). Packet weight agrees to 10⁻³, within truncation. One block is 8×.

| χ cap | Dense, GPU | Symmetric, 6 threads | Symmetric, GPU | Speedup |
|---:|---:|---:|---:|:---|
| 64 | 33.7 s | 1.2 s | 2.7 s | `███▌` 28× |
| 128 | 199.5 s | 2.6 s | 4.5 s | `█████████▋` 77× |
| 256 | 811 s | 5.9 s | 6.5 s | `█████████████████▏` 137× |

Symmetric blocks are small (at most 40 states here), so on the GPU each Krylov step is a few tens of microseconds between dispatches: it pays off at larger bonds, matching the CPU at χ = 256 and running 1.6× faster at χ = 512 (10.2 s vs 16.4 s). With 402 qubits (100 sites, 101 charges) at χ = 256, an evolution step took 19.2 s on six threads and 14.5 s on the GPU.

### Exact evolution & ground states vs SciPy

Heisenberg chain against SciPy's `expm_multiply` and `eigsh` on a pre-built sparse matrix (construction not timed). Results agree to ~10⁻¹⁴.

| Workload | Qubits | ketrs | SciPy | Speedup |
|---|---:|---:|---:|:---|
| `exp(-iHt)∣ψ⟩` | 14 | 10.4 ms | 28.7 ms | `██▊` 2.8× |
| `exp(-iHt)∣ψ⟩` | 18 | 196.5 ms | 728.7 ms | `███▊` 3.7× |
| `exp(-iHt)∣ψ⟩` | 20 | 732.7 ms | 3.80 s | `█████▏` 5.2× |
| Ground state | 14 | 16.4 ms | 67.8 ms | `████▏` 4.1× |
| Ground state | 18 | 165.7 ms | 2.81 s | `█████████████████` 17.0× |
| Ground state | 20 | 2.74 s | 11.06 s | `████` 4.0× |

At 20 qubits the Pauli-sum table exceeds its 64 MiB budget and ketrs falls back to a slower path, hence the drop.

### Against PennyLane 2.0 & Raw Stim (Apple M5)

Measured on Apple M5 (Python 3.13) with `python bench/vs_pennylane.py` against `pennylane2 2.0.0b1`, `pennylane-lightning 0.46.0b3`, `jax 0.7.1`, and `stim 1.17`. Every expectation value, gradient, and Clifford+T unitary is verified for numerical agreement before timing.

| Workload | Baseline | Baseline time | ketrs time | Speedup |
|---|---|---:|---:|---:|
| Statevector HEA (`n=12/16/20/22`, `L=8`) | PL2 `lightning.qubit` | 9.3 / 21.8 / 220 / 994 ms | **0.36 / 2.76 / 25.3 / 112.2 ms** | **7.9–26×** |
| Adjoint gradient TFIM (`n=12/16/20`, `L=8`) | PL2 `lightning` + JAX | 74.5 / 139 / 1,060 ms | **1.58 / 12.86 / 115.3 ms** | **9.2–47.1×** |
| Multi-obs Jacobian (`n=14, M=10` / `n=18, M=8`) | PL2 `lightning` + JAX | 313.1 / 858.9 ms | **8.80 / 133.6 ms** | **6.4–35.6×** |
| Batched gradient (`n=14, L=6, B=16`) | PL2 `lightning` + JAX | 1,240 ms | **16.53 ms** | **75.0×** |
| Stabilizer 10k shots (`n=500, d=20`, noiseless) | PL2 `default.clifford` / Stim | 552.4 / 1.89 ms | **1.89 ms** | **293× / 1.00×** |
| Stabilizer 10k shots (`n=1000, d=10`, noiseless) | PL2 `default.clifford` / Stim | 548.6 / 2.59 ms | **2.34 ms** | **235× / 1.11×** |
| Stabilizer 10k shots (`n=100, d=20`, `p=1e-3` noisy) | Raw C++ Stim 1.17 | 3.79 ms | **1.86 ms** | **2.04×** |
| Circuit optimization (`QFT(10) + QFT(10)†`) | PL2 `qml.compile` | 65.2 ms (`106 ops`) | **0.021 ms (`0 ops`)** | **3,141×** |
| FTQC resource estimation (`100k`-step Trotter 12q) | PL2 `qml.estimator` | 17.6 µs | **1.3 µs** | **13.5×** |
| Clifford+T `gridsynth` (`eps=1e-4 / 1e-6 / 1e-8`) | PL2 `gridsynth` | 78.1 / 114.1 / 106.2 ms | **0.32 / 0.42 / 0.50 ms** | **211–269×** |

</details>

---

## Development

```sh
uv venv && uv pip install maturin pytest qiskit qiskit-aer qiskit-qasm3-import numpy scipy
maturin develop --release     # Python module (add --features gpu)
cargo test --workspace        # Rust tests (add --all-features for GPU)
pytest                        # Python tests
```

Building with `--features gpu` compiles GLSL shaders with `glslc` (`brew install shaderc molten-vk` on macOS, or the Vulkan SDK / `GLSLC=/path/to/glslc`).

**Status:** Early releases (`0.x`); APIs may still evolve. See [CHANGELOG.md](https://github.com/Aethar01/ketrs/blob/main/CHANGELOG.md) and [docs.rs/ketrs](https://docs.rs/ketrs).

## License

Licensed under either of [Apache-2.0](https://github.com/Aethar01/ketrs/blob/main/LICENSE-APACHE) or [MIT](https://github.com/Aethar01/ketrs/blob/main/LICENSE-MIT), at your option.
