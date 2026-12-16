"""Quantum computer simulation backend written in Rust.

Qubit ordering follows Qiskit: qubit 0 is the least significant bit of a
basis-state index.

Core discrete engines and shared types live at top level (mirroring Rust's
``ketrs::*``). Continuous-variable (qumode) & hybrid engines live in
``ketrs.cv`` (mirroring ``ketrs::cv``), and standard circuits live in
``ketrs.library`` (mirroring ``ketrs::library``).

>>> import ketrs
>>> bell = ketrs.Circuit(2).h(0).cx(0, 1)
>>> ketrs.Statevector.from_circuit(bell).probabilities().round(3)
array([0.5, 0. , 0. , 0.5])
"""

from ketrs import cv, library
from ketrs._ketrs import (
    MPO,
    MPS,
    Channel,
    Charge,
    Circuit,
    DensityMatrix,
    Eigenstate,
    NoiseModel,
    Operator,
    Parameter,
    PauliSum,
    PeriodicMPS,
    ResourceEstimate,
    SectorBasis,
    SectorStatevector,
    SparseOperator,
    StabilizerState,
    Statevector,
    __version__,
    from_qasm,
    gpu_device,
    lowest_eigenstates,
)

__all__ = [
    "MPO",
    "MPS",
    "Channel",
    "Charge",
    "Circuit",
    "DensityMatrix",
    "Eigenstate",
    "NoiseModel",
    "Operator",
    "Parameter",
    "PauliSum",
    "PeriodicMPS",
    "ResourceEstimate",
    "SectorBasis",
    "SectorStatevector",
    "SparseOperator",
    "StabilizerState",
    "Statevector",
    "__version__",
    "cv",
    "from_qasm",
    "gpu_device",
    "library",
    "lowest_eigenstates",
]

# Present only in builds with GPU support (the `gpu` feature).
try:
    from ketrs._ketrs import GpuStatevector  # noqa: F401

    __all__.append("GpuStatevector")
except ImportError:
    pass
