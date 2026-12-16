# Choosing an Engine

All discrete simulation engines in `ketrs` share the same `Circuit` (`d = 2` default or mixed `dims = [d_0, d_1, ...]`) and `Operator` / `PauliSum` representations, making it easy to prototype on a small CPU statevector and scale up to MPS or hardware OpenQASM 3 later.

## Quick Decision Table

| Workload | Recommended Engine | Typical Scale | Key Strengths |
|---|---|---|---|
| **General exact circuits (CPU)** | `Statevector` | Up to ~28 qubits (or mixed `dims`) | Unified qubit SIMD/cache-blocked/gate-fused (`complex128`, `float64`, `complex64`, `float32`) and mixed-dimension qudit (`Statevector([2, 3, 4])`, auto real `float64`) engine; `Operator`/`MPO` `ground_state`, Krylov `evolve`, exact adjoint gradients, dynamic trajectories, and `apply_kraus`. |
| **Large exact circuits (GPU)** | `GpuStatevector` | VRAM-bounded (64-bit chunking) | Any Vulkan 1.2 GPU (NVIDIA, AMD, Intel, Apple Silicon via MoltenVK); full CPU dtype parity (`complex128`, `complex64`, `float64`/`real`, `float32`); gates, expectations, sampling, gradients, and $\exp(-iHt)$ on GPU. |
| **Conserved particle / spin number** | `SectorStatevector` | Sector-dependent | Stores only states matching fixed Hamming weights; rejects sector-breaking ops. |
| **Exact mixed states & noise** | `DensityMatrix` | Up to ~14 qubits | Exact Kraus channels and per-gate `NoiseModel`s (1.3–4.2× faster than Aer). |
| **Noisy circuits (>14 qubits)** | `Statevector` (`noise=...`) | Up to ~28 qubits | Quantum trajectories with per-gate Kraus channels and readout error. |
| **Weakly entangled open chains** | `MPS` | Tens to hundreds of sites (qubits or mixed `dims`) | Unified qubit (TEBD, TDVP, DMRG, conserved $\mathrm{U}(1)$ / $\mathbb{Z}_n$ charges, Vulkan FP64 GPU) and mixed-dimension qudit (`MPS([2, 3, 4])`, sparse CSR MPO contractions, auto 2-site vs GSE-1-site DMRG/TDVP, `tdvp_step`, zip-up `apply_mpo`, parallel Ferris–Vidal sampling) engine. |
| **Weakly entangled closed rings** | `PeriodicMPS` | Tens to hundreds of qubits | Periodic-trace MPS with $(n-1, 0)$ seam gates, PWE compressed DMRG, TDVP, TEBD, conserved charges, GPU. |
| **Clifford & QEC circuits** | `StabilizerState` | Thousands of qubits | Aaronson–Gottesman CHP bit-sliced tableau + 256-shot SIMD noisy Pauli-frame sampler (Pauli mixtures + asymmetric readout error); matches or beats raw C++ Stim at 500–1,000 qubits and runs 2× faster on noisy circuits. |
| **Operators & hardware / FTQC** | `Operator` + `Circuit` | Any `dims` | Define mixed-dimension operators once with `Operator.from_terms(dims, ...)`: compile lazily to sparse `MPO` or Binary/Gray `PauliSum`, estimate FTQC resources (`estimate_resources(eps)`), and lower circuits via `to_qubit_circuit("gray").optimize(3, basis="cx").to_qasm()` or `basis="clifford+t"` (Ross–Selinger `gridsynth`). |

---

## Precision & Memory Trade-offs (`Statevector`)

`Statevector` (and `SectorStatevector`) accepts a `dtype` parameter that lets you trade unneeded complex/FP64 storage for large speedups and memory savings:

| `dtype` | Rust Type | Bytes / Amplitude | Memory (26q) | When to use |
|---|---|---:|---:|---|
| `"complex"` / `"complex128"` | `Statevector` | 16 B | 1 GiB | Default; any circuit, $\sim 10^{-15}$ accuracy. |
| `"real"` / `"float64"` | `RealStatevector` | 8 B | 512 MiB | Circuits with only real gates (`H`, `X`, `Z`, `Ry`, `CX`, `CZ`, `SWAP`, `CCX`). Halves memory. |
| `"complex64"` | `Statevector32` | 8 B | 512 MiB | General circuits where $\sim 10^{-6}$ accuracy suffices; ~1.65× faster at 22–26q. |
| `"float32"` | `RealStatevector32` | 4 B | 256 MiB | Real circuits at $\sim 10^{-6}$ accuracy; ~4× faster at 22–26q. |

```python
import ketrs

circ = ketrs.Circuit(24)
for q in range(24):
    circ.ry(0.3, q)
for q in range(23):
    circ.cx(q, q + 1)

# Real single precision: 64 MiB instead of 256 MiB, ~4x faster
state = ketrs.Statevector.from_circuit(circ, dtype="float32")
```

---

## When to Switch from Statevectors to MPS

Full statevectors double in memory with every qubit:

- 20 qubits (`complex128`): 16 MiB
- 26 qubits (`complex128`): 1 GiB
- 30 qubits (`complex128`): 16 GiB

When your state has limited entanglement (ground states of 1D / quasi-1D Hamiltonians, shallow circuits, short-to-moderate time evolution), [`MPS`](../guides/mps.md) and [`PeriodicMPS`](../guides/mps.md#periodic-rings-periodicmps) scale linearly in the number of qubits as $O(n \chi^2)$ in memory instead of $O(2^n)$, routinely handling hundreds of qubits. Adding conserved symmetries (`Charge` + `with_charges`) reduces memory and runtime by another order of magnitude or more on structured models like lattice gauge theories.

---

## Continuous-Variable (Qumode) & Hybrid Engines

Continuous-variable circuits (`ModeCircuit`, $\hbar = 2$) have their own family of specialised engines plus an automatic planner (`plan_circuit`, always overridable via `prefer_backend`). See the **[Qumodes & Hybrids guide](../guides/qumodes.md)** for full details.

| Workload | Recommended Engine | Key Strengths |
|---|---|---|
| **Gaussian circuits & homodyne/heterodyne** | `GaussianState` | Exact $O(m)$ covariance updates; exact PNR (`loop_hafnian`) & threshold (`torontonian`) probabilities. |
| **Gaussian Boson Sampling** | `sample_gbs_pnr`, `sample_gbs_threshold` | Exact Quesada–Arrazola chain-rule samplers with Williamson decomposition & incremental Cholesky. |
| **Passive / number-conserving Fock** | `FixedNFockState`, `boson_sample` | Exact $\binom{m+N-1}{N}$ SLOS interferometer pass; Clifford & Clifford boson sampling with Glynn permanents. |
| **Streaming / time-bin loops** | `WindowSampler` | Static liveness analysis with $O(d^W)$ memory ($W = 2$ for single-loop delay lines). |
| **Gaussian circuits on cat / GKP / Fock** | `GaussianMixture` | Bourassa et al. phase-space LCG; beats cutoff Fock by orders of magnitude at matched accuracy. |
| **Universal non-Gaussian (CPU / GPU)** | `FockState`, `GpuFockState`, `FockDensityMatrix` | Exact Miatto–Quesada recurrences, block-sparse BS/TMS, CPTP `CvChannel` noise, batched Vulkan FP64 GPU. |
| **Large 1D non-Gaussian chains** | `BosonicMps` | Mixed-canonical MPS scaling linearly in mode count ($O(m \chi^2 d)$). |
| **Qubit–qumode hybrids** | `HybridCircuit`, `HybridState` | Mixed-radix $2^{n_q} d^{n_m}$ statevector with exact analytic JC, AJC, CD, CR, CS, SNAP, and CBS gates. |
