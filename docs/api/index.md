# Python API Reference

This reference documents the public Python API exported by `ketrs`, `ketrs.cv`, `ketrs.library`, `ketrs.qiskit`, `ketrs.pennylane`, `ketrs.jax`, and `ketrs.torch`.
For the Rust crate API, see [docs.rs/ketrs](https://docs.rs/ketrs).

## Modules & Sections

- **[Circuits & Observables](circuits.md):** `Circuit`, `Parameter`, `ResourceEstimate`, `PauliSum`, `Operator`, `MPO`, `SparseOperator`, `from_qasm`, `ketrs.library.qft`, `ketrs.library.ghz`.
- **[Statevectors, Stabilizers & GPU](statevectors.md):** `Statevector`, `GpuStatevector`, `StabilizerState`, `SectorBasis`, `SectorStatevector`, `Eigenstate`, `lowest_eigenstates`, `gpu_device`.
- **[Noise & Density Matrices](noise.md):** `DensityMatrix`, `NoiseModel`, `Channel`.
- **[Matrix Product States](mps.md):** `MPS`, `PeriodicMPS`, `Charge`.
- **[Qumodes & Hybrids (`ketrs.cv`)](cv.md):** `ModeCircuit`, `GaussianState`, `GaussianMixture`, `FixedNFockState`, `FockState`, `FockDensityMatrix`, `BosonicMps`, `WindowSampler`, `GpuFockState`, `HybridCircuit`, `HybridState`, `plan_circuit`, `run_cv`, `sample_cv`, exact samplers, hafnians, torontonians, and permanents.
- **[Qiskit Interop](qiskit.md):** `from_qiskit`, `pauli_sum_from_qiskit`, `noise_model_from_aer`.
- **[PennyLane, JAX & PyTorch](integrations.md):** `ketrs.pennylane.from_pennylane`, `ketrs.pennylane.pauli_sum_from_pennylane`, `ketrs.jax.expectation`, `ketrs.torch.expectation`.
