"""Continuous-variable (qumode) and qubit-qumode hybrid simulation engines.

Mirrors the Rust ``ketrs::cv`` module (Strawberry Fields ``hbar = 2``
conventions).

>>> import ketrs.cv as cv
>>> c = cv.ModeCircuit(2).squeeze(0.5, 0.0, 0).beam_splitter(0.7, 0.0, 0, 1)
>>> state = cv.GaussianState.from_circuit(c)
"""

from ketrs._ketrs import (
    BosonicMps,
    BosonSampler,
    CvChannel,
    CvPlan,
    FixedNFockState,
    FockDensityMatrix,
    FockState,
    GaussianMixture,
    GaussianState,
    HybridCircuit,
    HybridState,
    Measured,
    ModeCircuit,
    ModeState,
    WindowSampler,
    boson_sample,
    hafnian,
    hafnian_repeated,
    loop_hafnian,
    loop_hafnian_batch,
    permanent,
    plan_circuit,
    pseudo_pnr,
    run_cv,
    sample_cv,
    sample_gbs_pnr,
    sample_gbs_threshold,
    time_bin_interferometer,
    time_bin_unitary,
    torontonian,
)

__all__ = [
    "BosonSampler",
    "BosonicMps",
    "CvChannel",
    "CvPlan",
    "FixedNFockState",
    "FockDensityMatrix",
    "FockState",
    "GaussianMixture",
    "GaussianState",
    "HybridCircuit",
    "HybridState",
    "Measured",
    "ModeCircuit",
    "ModeState",
    "WindowSampler",
    "boson_sample",
    "hafnian",
    "hafnian_repeated",
    "loop_hafnian",
    "loop_hafnian_batch",
    "permanent",
    "plan_circuit",
    "pseudo_pnr",
    "run_cv",
    "sample_cv",
    "sample_gbs_pnr",
    "sample_gbs_threshold",
    "time_bin_interferometer",
    "time_bin_unitary",
    "torontonian",
]

# Present only in builds with GPU support (the `gpu` feature).
try:
    from ketrs._ketrs import GpuFockState, permanent_gpu  # noqa: F401

    __all__.extend(["GpuFockState", "permanent_gpu"])
except ImportError:
    pass
