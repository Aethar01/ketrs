# Changelog

## 0.5.0 (2026-12-18)

### Reliability, Safety & Bug Fixes

- **Core, MPS & Stabilizer correctness:**
  - Fixed `NaN` validation bypasses in `Channel::from_kraus`, `Channel::amplitude_damping`/`phase_damping`, and `stabilizer::verify_unitary2`.
  - Fixed `Operator::is_real` returning `false` for real `SparseOperator`s.
  - Wired `eps` in `QuditMps::enrich_krylov` / `QuditTdvpOptions::gse_eps` as the relative singular-value cutoff on orthogonal Krylov enrichment directions (previously ignored).
  - Fixed nested Rayon parallelism in `mps/periodic/expand` and `mps/qudit/effective`, and fixed `f64` QR/SVD scratch reuse and Gram EVD ordering in `mps/linalg`.
  - Fixed premature fixed-point exit in Clifford+T sequence simplification, OpenQASM negative register sizes / parameterized `cu` 4th angle / custom `gate` recursion depth / unterminated lexer tokens, `Circuit::check_block` parameter bounds, `adjoint_gradient` qudit/unitary validation, `trajectory::binomial` zero-weight `NaN`, and empty-sector / zero-shot sampling guards.
- **GPU & shader build safety:**
  - Fixed chunk-boundary OOB reads in `GpuStatevector::download_ranges_with`, upfront real-GPU `NoiseModel` validation, zero-probability Kraus guards, pre-reallocation descriptor binding in `GpuStatevector::evolve`, poison-safe `Drop` cleanup, and CV pipeline error propagation.
  - Fixed incremental shader rebuild tracking in `build.rs` (per-file `cargo:rerun-if-changed`) and parallelized `glslc` compilation; removed 4 duplicate `lanczos.comp` SPIR-V variants and unreachable `cv_perm_16.spv`.
- **Python bindings & framework bridges:**
  - Fixed 0-qubit `MPS`/`PeriodicMPS.from_circuit` FFI panics, shift-overflow guards in `Statevector`/`DensityMatrix`, `GpuStatevector` non-contiguous `from_amplitudes` + `__deepcopy__`, `PyGaussianState.symplectic` error formatting, `ketrs.cv` `__module__` metadata on all 16 CV classes, and missing GIL releases (`py.detach`) across `StabilizerState`, `Statevector`, `MPS`, `Operator`, and `QASM`.
  - Fixed `ketrs.pennylane` 0-wire `PauliSum([])`, complex scalar rejection, SymPy `.expand()` before `free_symbols`, CUDA/grad PyTorch tensors in `QubitUnitary`, 0-D control values, and QNode `device.wires` preservation; fixed `ketrs.jax` state aliasing, JIT `GpuStatevector` guard, and explicit `NotImplementedError` on second-order differentiation; fixed `ketrs.qiskit` parametric control-flow blocks.
  - Added NumPy array support directly in `Circuit.{cunitary, multi_controlled, unitary2}` and Python sequence support in `Statevector.from_amplitudes`.

### Maintainability & Performance

- **Architecture & deduplication:**
  - Decomposed monolithic source files into cohesive submodule trees (`cv/{window,fock,hybrid,hafnian}`, `mps/periodic/{window,transfer}`, `mps/qudit`, `scalar`, `qasm`, `optimize/passes`, and `ketrs-py/src/cv`), eliminated all `too_many_arguments` / `type_complexity` / `needless_range_loop` / `large_enum_variant` suppressions in `ketrs`, and consolidated shared Krylov/MGS, SplitMix64/shot fan-out (`util.rs`), CV Cholesky (`cv/linalg.rs`), homodyne/heterodyne grid sampling, `PushBuf` (eliminating all 5 `unsafe` push-constant casts in `cv/gpu.rs`), GLSL workgroup reductions, `ketrs-py/src/numpy_ext.rs`, and `python/ketrs/_autodiff.py`.
  - Boxed `Matrix4` in `Operation::Unitary2` (shrinking `Operation` from 280 B to 112 B) and added stack-backed `Operation::qubits_iter()`, speeding up `Level3` circuit optimization by ~30–49%.
  - Consolidated 21 Rust integration test binaries into 2 harness crates (`tests/integration` and `tests/gpu`), tightened `[workspace.lints]` (`unsafe_op_in_unsafe_fn`, `unreachable_pub`, `undocumented_unsafe_blocks`, `redundant_clone`, `large_enum_variant`), and added `--no-default-features` Rust CI + `ruff` lint/format CI.

### Breaking Changes

- **Rust:**
  - `Operation::Unitary2` now stores `matrix: Box<Matrix4>`.
  - Added `#[non_exhaustive]` to `Error`, `Gate`, `Expr`, `Instruction`, `QuditRotationKind`, `cv::CvBackend`, `cv::CvState`, and `cv::HybridOp`.
  - Aligned `cv::HybridState::measure_homodyne` argument order to `(mode, phi, rng)` matching all other Rust CV state engines.
- **Python:**
  - Changed `SparseOperator.is_real` and `truncation_error` on CV/hybrid states (`FockState`, `FockDensityMatrix`, `GpuFockState`, `BosonicMps`, `HybridState`) from methods to `@property` getters (matching `Operator.is_real`, `MPS.is_real`, and `MPS.truncation_error`).
  - Mapped `Error::Gpu` and `Error::NotConverged` to `RuntimeError` instead of `ValueError`.
  - Aligned `StabilizerState.sample` dtype to `uintp` (matching all other discrete engines) and `MPS.product_state` default `cutoff` to `1e-14`.
  - Bumped optional `ketrs[jax]` floor to `jax>=0.4.35` (required by `vmap_method="expand_dims"`).

## 0.4.0 (2026-12-16)

### Stabilizer / Clifford Engine (`StabilizerState`)

- Added `StabilizerState` in Rust and Python: Aaronson–Gottesman CHP tableau packed into 64-bit bit-slices for simulating thousands of Clifford qubits in microseconds.
- Supports all Clifford gates (including quarter-turn rotations and Clifford `U`/`Unitary`/`PauliRotation`), exact Pauli expectations, deterministic and random measurements, `reset`, `to_statevector()`, dynamic control flow, and unified single/multi-observable `expectation(...)`.
- Added a 256-shot `[u64; 4]` SIMD Pauli-frame sampler (`sample_circuit`) for static noiseless and noisy Clifford circuits (`NoiseModel` Pauli mixtures + asymmetric readout error), featuring leading noiseless gate trimming, geometric-skip Pauli & readout noise sampling (`(-p).ln_1p()`), and L1-cache-resident sort + RLE histogramming.
  - On Apple M5 (10k shots): 293× faster than PennyLane 2.0 `default.clifford` and tied with raw C++ Stim at 500 qubits (`1.89 ms`), 1.11× faster than raw Stim at 1,000 qubits (`2.34 ms`), and **2.04× faster than raw Stim** on noisy 100-qubit circuits (`1.86 ms` vs `3.79 ms`).

### Fault-Tolerant Quantum Computing (FTQC) & Ross–Selinger `gridsynth`

- **Compressed repeats (`Operation::Repeat`):** `Circuit.repeat(k)`, `circ * k`, and `circ ** k` (including negative exponents via `inverse()`) store $k$-fold circuit repetitions in $O(1)$ memory across every backend (`Statevector`, `GpuStatevector`, `DensityMatrix`, `MPS`, `PeriodicMPS`, `StabilizerState`, gradients, and OpenQASM 3 `for` loops). `Circuit.pauli_evolution` automatically compresses Trotter circuits with `steps > 32` into a `Repeat`.
- **Memoized FTQC resource estimation:** `Circuit.estimate_resources(eps=1e-10)` returns a `ResourceEstimate` (`logical_qubits`, `t_count`, `t_depth`, `toffoli_count`, `clifford_count`, `rotation_count`, `measurement_count`, `reset_count`, `total_gates`, `gate_counts`, `eps`) in microseconds even for $10^5$-step repeated Trotter circuits (13.5× faster than PennyLane 2.0 `qml.estimator`).
- **Pure-Rust Ross–Selinger `gridsynth` (`Basis::CliffordT` / `basis="clifford+t"`):** synthesizes arbitrary single-qubit `Rz(θ)` rotations into near-optimal Clifford+T sequences (~`3.02 log₂(1/eps)` T gates down to `eps = 1e-10`, with zero extra dependencies) and lowers multi-qubit gates (`Toffoli`, `CCZ`, `Fredkin`, `CRx`/`CRy`/`CRz`, controlled-`U`) to exact Clifford+T decompositions. On 10 arbitrary `Rz` + 5 `CX` rotations: **211–269× faster** than PennyLane 2.0 `gridsynth` at matching T-count (`0.32 ms` at `1e-4`, `0.42 ms` at `1e-6`, `0.50 ms` at `1e-8`).

### Autodiff, Unified Measurement/Gradient API & Framework Bridges

- **Multi-parameter affine expressions (`Angle::LinearSum`):** parameters support arbitrary linear combinations (`2 * a - 0.5 * b + 0.1`) across `Circuit`, `bind`, adjoint gradients, and parameter-shift gradients.
- **Unified single / multi-observable / batched API:**
  - `state.expectation(observable)` on all 7 discrete engines (`Statevector`, `GpuStatevector`, `MPS`, `PeriodicMPS`, `DensityMatrix`, `SectorStatevector`, `StabilizerState`) accepts either a single observable (returning `float`) or a sequence of observables (returning a 1-D `float64` NumPy array). Likewise for `expectation_complex` on `Statevector` and `MPS`.
  - `state.expectation_gradient(circuit, parameters, observable)` on `Statevector`, `GpuStatevector`, and `MPS` unifies single/batched parameter sets (1-D or 2-D) and single/multiple observables in one call, returning `(val, grad)` with matching shapes (`(float, (p,))`, `((m,), (m, p))`, `((b,), (b, p))`, or `((b, m), (b, m, p))`).
  - Matching Rust methods `expectations(&[PauliSum])` across all 7 engines and `expectations_gradient_batch` across `DenseState`, `QuditStatevector`, `Mps`, and `GpuStatevector`.
- **Adjoint & multi-observable performance:** 4-way unrolled inner products, tiled multi-observable adjoint sweeps (`sweep_multi` for $n > 17$, Rayon-parallel for $n \le 17$), and `VecDeque` reorder-enabled adjoint tiling. On Apple M5 vs PennyLane 2.0: **9–47×** faster on adjoint gradients, **6.4–35.6×** faster on multi-observable Jacobians, and **75×** faster on batched gradients.
- **Native JAX, PyTorch & PennyLane bridges (`ketrs[jax]`, `ketrs[torch]`, `ketrs[pennylane]`):**
  - `ketrs.jax.expectation(circuit, observable, state=None)`: differentiable `jax.custom_vjp` primitive supporting `jax.jit`, `jax.grad`, `jax.jacrev`, and `jax.vmap` for single or multiple observables.
  - `ketrs.torch.expectation(circuit, params, observable, state=None)`: `torch.autograd.Function` supporting arbitrary leading batch dimensions and single or multiple observables.
  - `ketrs.pennylane.from_pennylane(source, wires=None, *, args=(), kwargs=None, parametric="auto")` and `pauli_sum_from_pennylane`: converts PennyLane 0.38+ and PennyLane 2.0 tapes, QNodes, circuit functions, templates (including `StronglyEntanglingLayers`), and observables, preserving symbolic/trainable parameters, shared parameters, and affine angle expressions as `ketrs.Parameter`s.

### GPU Statevector Parity (`GpuStatevector`), Unified Noise & Arbitrary Classical Registers

- **Full 4-dtype CPU parity on GPU:** added `GpuPrecision::RealDouble` (`dtype="float64"`/`"real"`, 8 B/amp) and `GpuPrecision::RealSingle` (`dtype="float32"`, 4 B/amp) alongside `Double` (`"complex128"`) and `Single` (`"complex64"`), with dedicated `REAL = 1` GLSL compute shaders, native-dtype `amplitudes()` / `from_amplitudes()` / `to_statevector()`, larger real shared-memory tiles, and atomic `Error::NotReal` validation matching CPU `RealStatevector`.
- **Removed 31-qubit & 16-chunk caps on GPU:** chunked Vulkan shaders now use 64-bit `uvec2` addressing and runtime-sized buffer-device-address chunk tables (no `MAX_CHUNKS = 16` or `n_qubits <= 31` limit), so `GpuStatevector` qubit count is bounded only by VRAM (up to the 63-bit mask limit, matching CPU).
- **Apple Silicon / MoltenVK fix:** fixed a Metal/MoltenVK aliasing bug in `quad.comp` and `tile.comp` (computing all 4 two-qubit outputs before storing), so `GpuStatevector` runs cleanly in `complex64` and `float32` on Apple Silicon.
- **Unified `noise=` trajectories & `measure`/`reset` across every discrete engine:** `from_circuit(..., seed=None, ..., noise=None)` (consistent argument order everywhere), `run(circuit, noise=None)`, `sample_circuit(circuit, shots, noise=None, seed=None)`, `probability_one(qubit)`, `measure(qubit, seed=None) -> int`, and `reset(qubit, seed=None)` now work uniformly across `Statevector`, `DensityMatrix` (including `copy()` and dynamic circuits), `GpuStatevector`, `MPS`, `PeriodicMPS`, and `StabilizerState`. Added `SectorStatevector.copy()` and `norm_sqr()`.
- **Python namespaces mirroring Rust:** moved continuous-variable / hybrid types and functions to `ketrs.cv` (mirroring `ketrs::cv`) and standard circuits `qft` / `ghz` to `ketrs.library` (mirroring `ketrs::library`), keeping top-level `ketrs` focused on the core discrete and shared API.
- **Lifted 64-bit sampling cap & uniform per-call `seed=`:** `sample_circuit`, `sample_noisy`, and `sample_counts` now return bitstring counts (`BTreeMap<String, usize>` in Rust, `dict[str, int]` in Python) for arbitrary register/qubit widths (>64 qubits or QEC rounds) across every discrete engine while preserving zero-allocation `u64` fast paths when `<= 64`. All Python `sample`, `sample_counts`, and `sample_circuit` methods accept an optional per-call `seed=None`.

### Breaking Changes

- **Python:**
  - Moved continuous-variable & hybrid API (`ModeCircuit`, `GaussianState`, `FockState`, `HybridCircuit`, `hafnian`, `permanent`, `run_cv`, etc.) into `ketrs.cv` and circuit builders (`qft`, `ghz`) into `ketrs.library` to match Rust's `ketrs::cv` and `ketrs::library` modules.
  - Reordered `DensityMatrix.from_circuit(circuit, seed=None, noise=None, encoding=None)` and `GpuStatevector.from_circuit(circuit, seed=None, dtype=None, noise=None, encoding=None)` so `seed` consistently precedes `noise`.
  - Changed `StabilizerState.measure` to return `int` (`0`/`1`) matching all other engines; renamed `PeriodicMPS.normalise` → `normalize` (Rust and Python); unified `Circuit.cswap` to accept `int | Sequence[int]` (removing `controlled_swap`); removed `Circuit.phase` alias (use `p`).
  - Removed `MPS.expectations` and `PeriodicMPS.expectations` (use `state.expectation(obs_list)`), `DensityMatrix.run_noisy` (use `run(circuit, noise=)`), `apply_pauli_sum` / `MPS.apply_mpo` (use `apply_operator`), `Statevector.apply_kraus` (use `apply_channel`), `bond_dims` (use `bond_dimensions`), and `FockDensityMatrix.matrix` (use `to_matrix`).
- **Rust sampling & noise parity:** Renamed `run_noisy_trajectory` to `run_noisy` on `DenseState`, `GpuStatevector`, `Mps`, and `StabilizerState`; unified `sample_circuit`, `sample_noisy`, and `sample_counts` to return `BTreeMap<String, usize>` (qubit/bit 0 rightmost, arbitrary width) across all discrete engines.
- **Rust & Python `Parameter` / `Angle`:** Rust `Angle` is no longer `Copy` (it now stores multi-parameter `LinearSum` expressions). In Python, `Parameter.index` and `Parameter.scale` raise `ValueError` on multi-parameter or constant expressions — use `Parameter.terms` and `Parameter.offset` for general affine expressions.
- **Rust `Basis`:** `optimize::Basis` added `Basis::CliffordT { eps: f64 }` and no longer derives `Eq`/`Hash`.
- **Repeat compression:** `len(circuit)` and `circuit.ops()` count a compressed `Operation::Repeat` block as one operation (and `pauli_evolution` with `steps > 32` auto-compresses into a `Repeat`). Use `circuit.estimate_resources()` or `circuit.gate_counts()` for expanded gate counts.
- **Stabilizer RNG stream:** Seeded `StabilizerState.sample_circuit` outputs follow the exact same distribution but with a different random stream due to the 256-shot SIMD / geometric-skip sampler.

## 0.3.1 (2026-12-10)

### Maintenance

- Updated `Cargo.lock` dependencies to replace yanked crates (`pin-project-lite` `0.2.17` -> `0.2.19`, `serde` / `serde_core` / `serde_derive` `1.0.229` -> `1.0.230`) and bring Rust 1.88-compatible lockfile packages up to date.
- Updated `criterion` dev-dependency from `0.7` to `0.8`.

## 0.3.0 (2026-12-10)

### Continuous-Variable (Qumodes) & Hybrids

- Full continuous-variable simulation suite (`ModeCircuit`, `ModeState`, `Measured`, `CvChannel`, $\hbar = 2$ Strawberry Fields conventions):
  - `GaussianState`: exact $O(m)$ covariance-matrix evolution, homodyne/heterodyne conditioning & feed-forward, Gaussian noise channels, Wigner function, exact PNR (`loop_hafnian`) and threshold (`torontonian`) probabilities.
  - `GaussianMixture`: overflow-free phase-space linear combination of Gaussians (Bourassa et al. 2021) for Gaussian circuits on cat, GKP, and Fock inputs.
  - `FixedNFockState`, `BosonSampler`, and `boson_sample`: exact $\binom{m+N-1}{N}$ SLOS interferometer pass and Clifford & Clifford boson sampling with repeated-multiplicity Glynn permanents, lossy sub-unitary transfer matrices, distinguishability, and postselection.
  - `sample_gbs_pnr`, `sample_gbs_threshold`, `pseudo_pnr`: exact Gaussian Boson Sampling with pure-state fast paths, single-factorization PNR chain rule, batched loop hafnians (`loop_hafnian_batch`), connected-component pruning, and multiplexed pseudo-PNR detection.
  - `WindowSampler`, `time_bin_interferometer`, `time_bin_unitary`: causal liveness scheduling with $O(d^W)$ active-window memory, exact Markov & fixed-$N$ fast paths, and multi-loop time-bin interferometer builders.
  - `FockState`, `FockDensityMatrix`, `GpuFockState`, `BosonicMps`: universal non-Gaussian cutoff-Fock statevectors (CPU & batched Vulkan FP64 GPU), exact density matrices, and mixed-canonical bosonic MPS with `BosonicMps.to_mps()` / `BosonicMps.from_mps()` interoperability with unified `MPS`.
  - Automatic backend planning & zero-config execution: `plan_circuit` returns an executable `CvPlan` (`plan.run(circuit)` for measurement-free circuits, `plan.sample(circuit, shots)` for sampling), and `run_cv` / `sample_cv` automatically select and run the best CV backend (always overridable via `prefer_backend`). Cutoff-based engines auto-estimate a per-mode `cutoff` from `tolerance` (default `1e-6`) when omitted and emit a `RuntimeWarning` if truncation still exceeds it.
  - `HybridCircuit` & `HybridState`: mixed-radix $2^{n_q} d^{n_m}$ qubit–qumode simulation with analytic Jaynes–Cummings, anti-JC, conditional displacement/rotation/squeezing/SNAP/beam-splitter gates, `Parameter` / `bind`, `Measured` feed-forward, `CvChannel` and qubit `Channel` noise channels, and zero-permutation `HybridState.to_statevector()`.

### Unified Mixed-Dimension Architecture (Qubits & Qudits)

- Unified `Circuit` supporting default qubits (`d = 2`) and mixed local dimensions (`Circuit([2, 3, 4])`), with generalized shift/clock/DFT/cshift/unitary/parametric rotations, continuous-time `evolve()`, `trotter_evolution()`, and exact Binary/Gray qubit lowering via `to_qubit_circuit(encoding=...)`.
- Physics-agnostic `Operator` and sparse `MPO` with norm-balanced QR+SVD compression, lazy sparse-MPO and Binary/Gray FWHT `PauliSum` compilation, and `to_matrix(order="lsb"|"msb")`.
- Unified Python `Statevector` and `MPS` absorbing both the SIMD/GPU/symmetric qubit fast paths and the native mixed-dimension engines (automatic real `f64` fast path, auto 2-site vs GSE-1-site DMRG/TDVP, `tdvp_step`, zip-up `apply_mpo`, adjoint gradients, dynamic trajectories, and parallel Ferris–Vidal sampling).
- Circuit optimization `Basis::Cx` now lowers `MultiControlled` and `ControlledSwap` to `{CX, 1Q}`.

### Unified API Ergonomics

- Standardized `state.run(circuit)` as an in-place instance method across all discrete, CV, and hybrid engines (`None` on measurement-free circuits, outcomes on measured circuits); added `run_trajectory(...)` on CV/hybrid engines for fresh single-shot trajectories from `set_input` states, and aligned `sample_circuit(circuit, shots, ...)` argument ordering (instance method returning a counts dict on discrete engines; static method returning a `(shots, n_results)` array on measurement-capable CV/hybrid engines; `FockDensityMatrix` and `GpuFockState` remain measurement-free).
- Added `DensityMatrix.from_circuit(circuit, noise=None, encoding=None)`, unified `DensityMatrix.run(circuit, noise=None)` and `DensityMatrix.sample(shots)`, `SectorStatevector.from_circuit(...)`, `gpu=True` constructor kwargs on `MPS` and `PeriodicMPS`, and opt-in `encoding="binary"|"gray"` lowering on qubit-only engines.
- `lowest_eigenstates` now infers `n_qubits` automatically when omitted and supports `SparseOperator` and mixed-dimension `Operator`/`MPO`.
- Added consistent aliases (`apply_operator`, `FockDensityMatrix.to_matrix()`, `MPO.dims`, `MPO.bond_dimensions`, `PeriodicMPS.bond_dims`, `BosonicMps.bond_dimensions`).

### GPU & Platform Support

- Enabled macOS Apple Silicon GPU support via Vulkan/MoltenVK (`VK_KHR_portability_enumeration` / `VK_KHR_portability_subset`), bundling `libMoltenVK.dylib` in macOS wheels (`complex64` on Apple GPUs).
- Fixed Windows Python wheel interpreter discovery for regular + free-threaded builds in CI.

### Performance & Hardening

- Enabled thin LTO and single codegen unit in release builds.
- Added AVX2 kernels for `f64`/`C32`/`f32` statevectors, eliminated per-tile allocations, hoisted chunk-invariant Pauli LUTs, capped Krylov basis memory at 512 MiB, and removed double state cloning in adjoint gradients.
- Optimized Vulkan GPU statevector, MPS-GPU, periodic MPS-GPU, and CV-GPU paths: command-buffer/fence reuse, ReBAR staging preference, active-mask + diagonal commutation tile scheduling, split-K `mps_bgemm`, pooled env buffers, GPU-resident periodic Krylov, single-batch `GpuFockState.run`, and shader LDS/aliasing/upload hardening.
- Optimized `PeriodicMps::tdvp` for high-$\chi$ $O(p D \chi^3)$ scaling, replaced unnecessary MPS SVDs with QR/EVD, fixed periodic TEBD $O(n^2)$ canonicalisation, and hardened periodic DMRG monotonicity/Davidson restarts.
- Parallelized and tiled CV Fock gates, 1-pass loss trajectories, batched PNR GBS loop hafnians, precompiled `WindowSampler`, flattened `GaussianMixture`, and GEMM-batched `BosonicMps`/`HybridState`.
- Python bindings release the GIL (`py.detach`) across compute/GPU methods, use zero-copy NumPy reads safely (respecting writeable buffers), and fix an unused `qiskit_aer` import in `ketrs.qiskit.from_qiskit` for `PauliEvolutionGate`.

## 0.2.3 (2026-11-25)

### MPS

- Fixed `PeriodicMps::tdvp` (`PeriodicMPS.tdvp` in Python) silently skipping
  multi-site (`> 2`-qubit), non-nearest-neighbour, and wrap-around Pauli terms
  from product or weakly entangled states: added Yang–White global subspace
  expansion on cyclic windows for both dense and charge-conserving
  (`with_charges`) periodic MPS, partitioned Hamiltonians into cyclic windows
  (including seam-centred and shortest-cyclic-arc windows) so every term acts
  strictly inside its assigned window without frozen complement sites, and
  fixed empty-complement seam bond indexing in `compress_string_transfer`.
- Ensured `PeriodicMps::dmrg` appends minimal covering cyclic windows when
  multi-site terms straddle all base half-ring cuts, preventing stalling on
  seam-straddling multi-qubit Hamiltonians from product states.

## 0.2.2 (2026-11-24)

### MPS

- Periodic-trace matrix product states on closed rings: `PeriodicMps` in Rust
  and `PeriodicMPS` in Python. Includes exact periodic trace norm, inner
  product, amplitudes, antipodal-cut batched expectations, projections, and
  sampling; hybrid two-site / one-site periodic DMRG with Pippan–White–Evertz
  (2010) adaptive transfer-matrix compression and gauge-conditioned solvers;
  time-reversible second-order antipodal window-split periodic TDVP with
  Y-metric ALS pair polishing; periodic circuits and TEBD with direct
  `(n - 1, 0)` seam gates; conserved `U(1)` / `Z_n` Abelian charges
  (`with_charges`) supporting multi-sector seam bonds; and Vulkan FP64 GPU
  acceleration (`gpu = True`, `--features gpu`).
- Fixed numerical divergence in symmetric DMRG with noise or many conserved
  charges: guarded subnormal perturbation channel weights against overflow/NaN
  in dense and symmetric subspace-expansion splits, and replaced unpivoted
  Thomas inverse iteration in `tridiagonal_lowest` with partial-pivoted
  elimination, overflow-safe rescaling, and `faer` EVD fallback.

## 0.2.1 (2026-11-22)

### Circuits

- Lossless circuit optimisation: `Circuit::optimize` in Rust and
  `Circuit.optimize(level=2, basis="native", tolerance=1e-12, remove_diagonal_before_measure=True, preserve_real=None)`
  in Python, at levels 0–3 and in either `ketrs`'s native gate set (`"native"`)
  or `{CX, 1q}` (`"cx"`). Level 1 removes identities and consolidates runs of
  one-qubit gates; level 2 adds commutation cancellation, local Clifford and
  swap rewrites, exact two-qubit KAK synthesis (with a real 2-CX core so real
  `SO(4)` blocks keep `RealStatevector` compatibility), and Clifford-tracked
  Pauli-network / simultaneous diagonalisation + GraySynth lowering of
  `PauliRotation`s under `basis="cx"`; level 3 adds multi-qubit Clifford/Pauli
  propagation, Pauli-rotation conjugation, and GF(2) CNOT subcircuit
  optimisation. On eight 2- and 4-qubit $\mathrm{SU}(3)$ plaquette
  `pauli_evolution` blocks (548 raw CNOTs), `optimize(level=3, basis="cx")`
  reduces total CNOTs to 199 (against 236 for Qiskit 2.6.2 `opt=3`, 15.7%
  fewer, in 0.17–1.1 ms per block) with exact unitary error at most 1.1e-15.
- Circuit inspection metrics: `Circuit::gate_counts` / `Circuit.gate_counts()`,
  `Circuit::two_qubit_depth` / `Circuit.two_qubit_depth()`, and
  `Circuit.depth(two_qubit_only=False)`.

## 0.2.0 (2026-11-17)

### MPS

- `Mps::expectations(&[PauliSum])`, in Python `MPS.expectations(list)`:
  many expectation values at once. Each Pauli string is contracted only
  over its own span, from environments built by one sweep each way from
  the orthogonality centre, rather than from the string to the centre;
  strings with a common start share the contraction of their common
  prefix, and strings run in parallel. With charges, strings of `I` and
  `Z` are contracted block by block. Measuring 250 local observables
  (1150 Z strings) on a 402-qubit lattice gauge theory state at bond
  dimension 256, with the centre at the chain's end, took 0.28 s instead
  of 354 s with separate `expectation` calls (7.3 s without charges).
- Symmetric MPS, with conserved Abelian charges (U(1) or Z_n, any number,
  each a value per qubit state): `Charge::u1`, `Charge::modulo`,
  `Charge::weights`, and `Mps::with_charges` to convert a state, with
  `to_dense`, `charges`, `total_charge` and `bond_sectors`. Each bond's
  basis is sorted into charge sectors and every factorisation runs block
  by block, with one truncation over all blocks (same `cutoff` and
  `max_bond`). DMRG and TDVP build a charge-graded MPO (`X` and `Y` become
  ladder operators on qubits a charge sees; a Hamiltonian that doesn't
  conserve the charges is refused, naming terms) and keep their
  environments block-sparse, and TDVP's subspace expansion and DMRG's
  noise add directions sector by sector, ranked across sectors as the
  dense code ranks them. Gates need `to_dense` first. In Python:
  `ketrs.Charge.u1`, `Charge.modulo`, `Charge.weights`,
  `MPS.with_charges`, `MPS.to_dense()`, `MPS.charges`,
  `MPS.total_charge` and `MPS.bond_sectors(bond)`. Preparing a wave
  packet in a 194-qubit lattice gauge theory (its charge and 48 Gauss laws
  as charges) took 1.2 s, 2.6 s and 5.9 s at bond dimension 64, 128 and 256
  on six CPU threads, against 34 s, 200 s and 811 s for dense sweeps on an
  RX 9060 XT, with environments about 30× smaller.
- With `gpu` set, a symmetric MPS keeps its block-sparse environments on
  the GPU and runs its effective Hamiltonians there, each contraction as a
  grouped product of all its blocks in one dispatch (`mps_bgemm.comp`, in
  8×8 or 16×16 tiles) around a sparse step (`mps_bmix.comp`), with the
  Krylov and Lanczos recurrences of dense sweeps. Blocks are small, so it
  pays from large bonds: on the RX 9060 XT, an evolution step of the
  lattice gauge theory took 4.2 s against 4.4 s on six CPU threads at bond
  dimension 256, and 10.2 s against 16.4 s at 512 (402 qubits at 256:
  14.5 s against 19.2 s); at 64 to 128 the CPU is about 2× faster. For a lattice
  gauge theory with its charge and Gauss laws as charges, the graded MPO
  alone is 3–4× narrower than the Pauli one (evolution bond 16 instead
  of 58).
- The subspace expansion's SVD computes only the right singular vectors it
  uses: 23% less time in it.
- With `mps.gpu = True`, TDVP's subspace expansion runs on the GPU too: each
  bond's `Hψ` channels come out of the GPU's environment kernels, their part
  outside the basis is factorised there by a blocked Householder QR (new
  `mps_qr.comp`, as LAPACK's `zgeqrf`), and only its small triangular
  factor comes back for an SVD on the CPU. The expansion was the largest
  CPU cost left in GPU sweeps: with a long-range MPO (bond about 80–116), a
  tall QR per bond on one thread. Small bonds stay on the CPU. Results
  match the CPU's up to rounding; where `max_bond` cuts through exactly
  degenerate directions, as from a product state, either choice is kept.
- TDVP's subspace expansion factorises only the part of each bond's `Hψ`
  channels outside the current basis, in an orthonormal basis of the
  complement, and with large QRs on all cores: 1.2–1.6× faster on six
  cores at the shapes of a lattice gauge theory's packet preparation (MPO
  bond about 80, bond dimension 128–256), where the expansion's QR had run
  on one thread. The new directions come out orthonormal without a second
  Gram–Schmidt pass; results are unchanged up to rounding.
- DMRG's noise (the perturbation of each split and its density matrix)
  runs on all cores: the vacuum of a 194-qubit lattice gauge theory at
  bond dimension 64 took 24 s instead of 31 s on the GPU.
- GPU memory past the driver's budget is now an error ("not enough GPU
  memory") while other processes share the GPU, checked before each
  allocation with `VK_EXT_memory_budget`. With radv, two processes that
  together overcommitted the card's memory both died with "The logical
  device has been lost" at their next submission. A process alone on the
  GPU may still overcommit it, as before: the driver moves its idle
  buffers to system memory.
- GPU sweeps free each environment once they have moved past it and size
  their scratch to what products can use, roughly halving their GPU
  memory: about one environment per site, up to `16 n D χ²` bytes.
  `Mps::set_gpu` and `MPS.gpu` document it.
- `Mps::project(qubit, outcome)` and `Mps::project_all`, in Python
  `MPS.project(qubit, outcome)` or `MPS.project([(qubit, outcome), ...])`:
  apply `|b⟩⟨b|` and renormalise, returning the outcome's probability (the
  joint one for several qubits). A measurement whose result is chosen, for
  post-selection: preparing a state by keeping one branch of an ancilla no
  longer needs repeated random tries. The state stays in canonical form;
  an outcome with probability below 1e-12 raises and leaves it unchanged.
- `MPS.copy()`, also `copy.copy` and `copy.deepcopy`: an independent copy
  of the tensors, settings, `gpu` flag and random generator (`copy(seed=…)`
  reseeds it), so several states can be prepared from one DMRG ground state
  without recomputing it.
- DMRG no longer aborts with "Lanczos did not converge in 1000 iterations"
  when the Hamiltonian's spectrum lies far from zero, as for a lattice
  gauge theory with a strong Gauss penalty (here around −3700, with the
  GPU). The two-site Lanczos tolerance (1e-10) was then within rounding of
  `H x`, and plain Lanczos only drifts after converging; whether a solve
  got below it came down to rounding, which the GPU's products happened to
  lose. A Ritz pair now also counts as converged within 1e-13 of the
  spectrum's scale, which keeps energies exact to far below the tolerance.
  A solve that still doesn't converge goes on with the best Ritz pair it
  saw: `DmrgResult::unconverged_solves` counts them and Python warns
  (`RuntimeWarning`) instead of raising. `lowest_eigenstates` still raises.
- `Mps::tdvp` and `Mps::dmrg` can run on a GPU (the `gpu` feature):
  `Mps::set_gpu(Some(ctx))` in Rust, `mps.gpu = True` in Python. The
  sweeps' environments then live in GPU memory and the one- and two-site
  effective Hamiltonians are applied there, as complex matrix products
  around a sparse step for the MPO, which is nearly all of a sweep's
  work. TDVP's Krylov time steps and DMRG's Lanczos eigensolves run their
  recurrence in GPU memory as well, bringing back only its scalars; DMRG
  keeps the Lanczos basis there instead of replaying the recurrence, so it
  takes half the products. The tensors, SVDs, subspace expansion and DMRG
  noise stay on the CPU, so results match the CPU path up to rounding. It needs 64-bit floats and buffer device addresses
  (`GpuContext::supports_mps`). The CPU path stays the default.
- TDVP and DMRG sweeps on the CPU use all cores. The one- and two-site
  effective Hamiltonians split by rows of the left bond, one chunk per
  thread with nothing to combine, and environment updates and the subspace
  expansion split by MPO channel. Before, nearly every matrix product in a
  sweep was too small for faer to split, so sweeps ran on one core. A
  192-qubit TDVP step at bond dimension 64 went from 416 s to 132 s on
  three threads; one thread is also about 25% faster on two-site
  products, as the sparse MPO step now runs along contiguous rows.
- TDVP's subspace expansion is about 2.6× faster. It first reduces each
  bond's `Hψ` channels, many more rows than columns, to the triangular
  factor of a QR decomposition, which has the same row space, so the
  projections and SVDs that follow work on a square matrix.
- `Mps::dmrg` adds noise in early sweeps, so Hamiltonians whose terms span
  more than two sites no longer trap it in metastable states. One example
  is a lattice gauge theory whose hops act on four qubits: from its
  strong-coupling vacuum, plain two-site DMRG never moved, and from weak
  random starts it settled above the ground state and reported
  convergence. The noise is White's density-matrix perturbation in
  subspace-expansion form. Each split keeps the two-site tensor's own
  truncated basis exactly and widens it, at zero weight, with the
  strongest directions that the partial terms crossing the bond reach
  (each MPO channel weighted equally). It therefore costs time but never
  accuracy. The strength is
  `DmrgOptions::noise` (default `1e-4`). It falls by `noise_decay`
  (default `0.1`) each sweep and is switched off once below the cutoff or
  once a sweep settles. Convergence is only reported after a sweep without
  it. Python: `MPS.dmrg(..., noise=1e-4, noise_decay=0.1)`; `noise=0`
  gives the previous behaviour.
- `Mps::tdvp`'s subspace expansion now reaches every bond. It enlarged the
  bonds with `ψ ⊕ ε·Hψ` and then dropped every direction below `1e-13` of
  ψ's largest singular value, but `Hψ`'s weight shrank by about 10× per
  site from the right end. Hops more than a few sites from the right end
  therefore never acted, and from a product state the left bonds stayed
  at 1. The error stayed at 0.35 however many steps were taken. The
  expansion now projects each MPO channel of `Hψ` onto the already
  expanded basis and appends the orthonormalised complement, enlarging the
  right bases before the right half-sweep and the left bases before the
  left half-sweep. From a product state, the error now falls as for a
  second-order integrator.
- MPS SVDs no longer panic or return NaN on finite, rank-deficient
  tensors (for example two-site tensors whose bonds an expansion padded with
  zero-weight directions). faer's divide-and-conquer SVD can stop with
  `NoConvergence` or report success with NaN singular vectors there; the
  output is now checked, and the SVD is retried with QR iteration, then on
  the triangular factor of a QR decomposition, then through the Gram
  matrix's eigendecomposition.

### Time evolution

- Krylov time evolution (`Statevector.evolve`, `GpuStatevector.evolve`,
  sparse-operator evolution and MPS TDVP on the CPU or the GPU) grows each
  Lanczos basis only until it covers the remaining time, checked every 8
  vectors, up to 64 vectors. It used to build 40 every time, and a basis
  that fell short took half or a quarter of the time; now it takes about
  the longest step it covers.
  The tolerance is unchanged (1e-13 per step). Each check is a small
  Taylor-series exponential, and an eigendecomposition screens out the
  checks that clearly fail first. A 192-qubit TDVP step at bond dimension
  64 took 27% less time on the CPU and 17% less on the GPU;
  `GpuStatevector.evolve` of a Heisenberg chain took 20–32% less at 18–24
  qubits.
- `GpuStatevector.evolve` sums each Lanczos step's α and β on the GPU,
  which writes the following coefficients into its own parameters, and runs
  8 steps per submission. Each step used to wait for the CPU twice. Small
  states gain most: 30% less time at 14 qubits, 15% at 18, none from 22.

## 0.1.6 (2026-11-13)

### Features

- `SparseOperator`: a Hermitian operator stored as a sparse matrix in the
  computational basis, for operators that are sparse as matrices but long as
  Pauli sums (for example hops whose amplitude depends on the whole
  configuration). `Statevector.expectation`, `apply_pauli_sum` and `evolve`
  accept one in place of a `PauliSum`, and `SparseOperator.from_scipy`
  builds one from any SciPy sparse matrix. In Rust:
  `SparseOperator::from_csr` and `DenseState::{expectation_sparse,
  apply_sparse, evolve_sparse}`.

## 0.1.5 (2026-11-09)

### Python

- First release on PyPI: `pip install ketrs`. Wheels for CPython 3.10–3.15
  and free-threaded 3.14t and 3.15t, on Linux (x86-64 and arm64, glibc
  2.28+), Windows (x86-64) and macOS (Apple silicon). The Linux and Windows
  wheels include `GpuStatevector`.
- Free-threaded Python is supported: importing ketrs leaves the GIL
  disabled, and ketrs can be used from several threads at once.

### Releases

- Releases are published to crates.io and PyPI from CI, by trusted
  publishing, when a version tag is pushed.

## 0.1.4 (2026-11-09)

### GPU

- Tiles apply each gate in the cheapest form its matrix allows: diagonal
  gates multiply only the amplitudes they change, X-like gates and swaps
  move amplitudes without arithmetic, real matrices skip the imaginary
  parts, and controlled gates visit only the amplitudes with every control
  set, so no thread idles. In double precision, which consumer GPUs run at
  a fraction of their float speed, only runs of one-qubit gates are fused,
  keeping two-qubit gates in these forms. On an RX 9060 XT, double-precision
  QFT runs 2.2–2.6× faster at 26–28 qubits and the layered ansatz 1.6–1.9×,
  so the GPU is ahead of the CPU again: 1.0–1.8× on QFT and 1.3–2.6× on the
  layered ansatz at 18–26 qubits, end to end.
- On an RTX 4090 at 22–26 qubits, double-precision circuits run 2.2–3.3×
  faster.
- Every tile includes the two lowest qubits, so neighbouring threads load
  neighbouring amplitudes. Tiles of only high qubits scattered each warp's
  loads across the state, which at 28 qubits in double precision (4 GiB)
  made passes about 15× slower on an RTX 4090: 28-qubit circuits there run
  6–10× faster (QFT 4.89 s to 502 ms). Single precision at 28 qubits runs
  1.15–1.7× faster on an RTX 4090 and an RX 9060 XT.
- Against Aer 0.18's CUDA backend on an RTX 4090 (GPU work only), ketrs is
  now 1.7–2.3× faster in double precision at 22–28 qubits, against Aer or
  cuStateVec, whichever is faster (0.1.3: 0.29–0.96×), and 2.3–4.2× faster
  in single precision.

## 0.1.3 (2026-11-08)

### GPU

- Tiles take gates out of order: a later gate joins a tile ahead of gates
  it shares no qubit with, so layered circuits need far fewer passes over
  GPU memory. Single-precision circuits run 1.15–1.5× faster at 24–26
  qubits on an RX 9060 XT; on an RTX 4090, 28-qubit circuits in double
  precision run 4.3–4.9× faster (with the larger tiles below).
- NVIDIA GPUs use 11-qubit tiles, which beat 10 there; other GPUs keep 10.
- States split across several buffers reach them through buffer device
  addresses instead of arrays of descriptors, so the GPU needs 6 storage
  buffers per shader instead of 34, and splitting needs Vulkan 1.2's
  `bufferDeviceAddress` instead of non-uniform descriptor indexing.
- Downloading a state copies on every core, straight into uninitialised
  memory: 1 GiB takes 208 ms instead of 496 ms.

### Benchmarks

- `bench/compare.py` compares with Aer on the GPU (double and single
  precision, and cuStateVec if installed) when Aer has a CUDA device;
  `--gpu-max-qubits` runs larger sizes on the GPU only.

## 0.1.2 (2026-11-08)

### Circuits

- `sample_circuit` follows each distinct measurement history once instead
  of every shot. At a measurement or reset whose outcome is random, the
  shots still on that path split between its outcomes by a binomial draw,
  and each outcome carries its share; measurements and assignments after
  the last control flow are sampled from each path's final state. Counts
  have the same distribution as before, but the random stream differs, so
  seeded counts of circuits with mid-circuit measurement change.
  Statevectors, MPS and GPU states all branch; noisy trajectories still run
  shot by shot.
- On 1000 shots against 0.1.1: teleportation runs in 40 µs instead of
  1 ms, a 16-qubit circuit with feed-forward in 9.3 ms instead of 15.4 s,
  and a 20-qubit repeat-until-success loop in 0.70 s instead of 404 s.

### Statevectors

- Faster gate kernels: gates on the lowest qubits run through block-level
  kernels; tiles cover only the qubits gates mix, with commuting gates
  batched together; runs of diagonal gates in a tile apply in one sweep;
  swaps relabel qubits instead of moving amplitudes; and Rx-like gates
  skip full complex multiplies.
- Measurement, collapse and sampling each take one parallel pass over the
  state: measuring a qubit of a 20-qubit state takes 1.2 ms instead of
  12 ms, and drawing 1000 samples 0.7 ms instead of 2.9 ms. `sample` no
  longer builds every cumulative weight.

## 0.1.1 (2026-11-06)

### Circuits

- `Instruction::Assign { clbit, value }` and `Circuit::assign` (Python:
  `Circuit.assign`) set a classical bit to whether a classical expression
  is nonzero, anywhere in a circuit, including inside branches and loops.
  `sample_circuit` still simulates the gates before the first measurement
  once, applying leading assignments along the way.
- OpenQASM 3 import and export of classical assignments: `c[k] = <expr>;`
  and `bit b = <expr>;` (and `bit b = measure q;`).
- `from_qiskit` converts `store` into a classical bit (`qc.store(clbit,
  expr)`) to an assignment.

## 0.1.0 (2026-11-06)

First release.

### Engines

- `Statevector` and `RealStatevector`, in double and single precision:
  cache-blocked, parallel kernels with AVX2/FMA paths chosen at run time,
  selective gate fusion, and tiles over any set of qubits.
- `SectorStatevector`: fixed Hamming weights on any qubit subsets.
- `DensityMatrix`: Kraus channels and noise models, run through the
  statevector kernels as superoperators.
- `Mps`: parallel TEBD in Hastings' form, two-site TDVP on an MPO with
  subspace expansion while bonds grow, DMRG, sampling.
- `GpuStatevector` (feature `gpu`): Vulkan compute in double or single
  precision, shared-memory tiles, gradients and Krylov evolution on the GPU.

### Circuits

- Qiskit's standard gates, arbitrary one- and two-qubit unitaries, Pauli
  rotations of any weight, and gates and swaps with any number of
  controls, on every engine. `Circuit::control` controls a whole circuit.
- Linear parameters, `bind`, and adjoint gradients for any loss.
- Measurement, reset, `if`/`else`, `while` and `for` on classical
  expressions, with `break` and `continue`, through one trajectory driver
  on every engine.
- Trotter–Suzuki circuits of any order, with commuting terms packed into
  layers.

### Hamiltonians

- Pauli sums applied without forming a matrix: expectation values, `H|ψ⟩`,
  exact `exp(-iHt)` by Krylov steps, lowest eigenstates by Lanczos.

### Noise

- Noisy statevector trajectories (`run_noisy_trajectory`, `sample_noisy`),
  with Pauli mixtures batched through the tiled kernels, and readout error.

### Interoperability

- OpenQASM 3 and 2 import (`qasm::parse`): gate definitions, `def`
  subroutines, `inv`/`pow`/`ctrl(n)`/`negctrl(n)` modifiers, control flow
  including `break` and `continue`.
- OpenQASM 3 export (`Circuit::to_qasm`) with standard gates only.
- Python bindings (`pip install ketrs`, module `ketrs`), with converters
  from Qiskit circuits, `SparsePauliOp`s and Aer noise models.

### Known limitations

- OpenQASM `switch`, classical variables other than bits, and subroutines
  with return values are not supported.
- Aer noise models must apply the same errors on every qubit.
- The GPU engine needs a Vulkan 1.2 driver; double precision needs
  `shaderFloat64`.
