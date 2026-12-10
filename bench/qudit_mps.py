"""Benchmark mixed-dimension MPS / QuditMpo on an N=17, d=14..29, w~45, chi=64 workload.

Measures:
- MPO construction & norm-balanced QR+SVD compression
- GSE-1-site DMRG sweep time (real f64 fast-path, chi=64) vs a pure-NumPy dense einsum reference
- 1-site TDVP step time (complex128, chi=64)
- Exact expectation, local_probabilities, and parallel Ferris-Vidal sampling (4096 shots)

    python bench/qudit_mps.py
"""

from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np

import ketrs


def sparse_diag(d: int, rng: np.random.Generator) -> np.ndarray:
    return np.diag(rng.standard_normal(d))


def sparse_tridiag(d: int, rng: np.random.Generator, offset: int = 1) -> np.ndarray:
    m = np.zeros((d, d), dtype=np.float64)
    vals = rng.standard_normal(d - offset)
    for k in range(d - offset):
        m[k, k + offset] = vals[k]
        m[k + offset, k] = vals[k]
    return m


def build_benchmark_mpo(n: int = 17, target_w: int = 45, seed: int = 0) -> ketrs.QuditMpo:
    """Build a physics-agnostic mixed-dim Hamiltonian (d in 14..29, w ~ target_w)."""
    rng = np.random.default_rng(seed)
    dims = [14 + ((i * 5) % 16) for i in range(n)]  # spans 14..29
    dims[n // 2] = 29
    dims[0] = 14

    one_site = {i: 0.5 * sparse_diag(d, rng) for i, d in enumerate(dims)}
    chains = []
    # Add sparse 2-site, 3-site, and 4-site chains to reach MPO bond dimension w ~ 45.
    for i in range(n - 1):
        for off in (1, 2, 3):
            chains.append(
                (0.25, [(i, sparse_tridiag(dims[i], rng, off)), (i + 1, sparse_tridiag(dims[i + 1], rng, off))])
            )
    for i in range(n - 2):
        for ch in range(6):
            off = 1 + (ch % 3)
            chains.append(
                (
                    0.15,
                    [
                        (i, sparse_tridiag(dims[i], rng, off)),
                        (i + 1, sparse_diag(dims[i + 1], rng)),
                        (i + 2, sparse_tridiag(dims[i + 2], rng, off)),
                    ],
                )
            )
    for i in range(n - 3):
        for ch in range(10):
            off = 1 + (ch % 4)
            chains.append(
                (
                    0.1,
                    [
                        (i, sparse_tridiag(dims[i], rng, off)),
                        (i + 1, sparse_tridiag(dims[i + 1], rng, 1)),
                        (i + 2, sparse_tridiag(dims[i + 2], rng, 1)),
                        (i + 3, sparse_tridiag(dims[i + 3], rng, off)),
                    ],
                )
            )

    t0 = time.perf_counter()
    mpo = ketrs.QuditMpo.from_local_terms(
        dims,
        one_site_ops=one_site,
        local_chains=chains,
        compress_tol=1e-10,
        max_bond=target_w,
    )
    dt = time.perf_counter() - t0
    print(
        f"MPO built & compressed in {dt:.3f} s: "
        f"N={mpo.n_sites}, d in [{min(dims)}..{max(dims)}], "
        f"max_w={mpo.max_bond}, is_real={mpo.is_real}, nnz={mpo.nnz}"
    )
    return mpo


def numpy_one_site_matvec_bench(w_tensor: np.ndarray, chi: int, n_iters: int = 10) -> float:
    """Reference dense NumPy 1-site effective Hamiltonian matvec (L * A * W * R)."""
    wl, wr, d, _ = w_tensor.shape
    rng = np.random.default_rng(1)
    L = rng.standard_normal((wl, chi, chi))
    R = rng.standard_normal((wr, chi, chi))
    A = rng.standard_normal((chi, d, chi))

    # Warmup
    t1 = np.einsum("aij,jpr->aipr", L, A, optimize=True)
    t2 = np.einsum("abqp,aipr->biqr", w_tensor, t1, optimize=True)
    _ = np.einsum("biqr,bsr->iqs", t2, R, optimize=True)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        t1 = np.einsum("aij,jpr->aipr", L, A, optimize=True)
        t2 = np.einsum("abqp,aipr->biqr", w_tensor, t1, optimize=True)
        _ = np.einsum("biqr,bsr->iqs", t2, R, optimize=True)
    return (time.perf_counter() - t0) / n_iters


def main() -> None:
    chi = 64
    mpo = build_benchmark_mpo(n=17, target_w=45, seed=0)
    dims = mpo.site_dims

    # 1. Start from chi=64 random real MPS and time a full 1-site DMRG sweep (auto-selected since max d > 4).
    psi = ketrs.MPS.random(dims, bond=chi, seed=42, real=True)
    # Warmup 1 sweep
    psi.dmrg(mpo, max_bond=chi, cutoff=1e-10, max_sweeps=1, tolerance=0.0, gse_sweeps=0, krylov_dim=8)

    t0 = time.perf_counter()
    e, sweeps, _ = psi.dmrg(
        mpo,
        max_bond=chi,
        cutoff=1e-10,
        max_sweeps=2,
        tolerance=0.0,
        gse_sweeps=0,
        krylov_dim=8,
    )
    t_dmrg_sweep = (time.perf_counter() - t0) / 2.0
    print(f"ketrs 1-site DMRG sweep (N=17, chi={chi}, krylov_dim=8, real f64): {t_dmrg_sweep:.3f} s/sweep (E={e:.6f})")

    # Estimate NumPy dense 1-site DMRG sweep time from middle-site matvec cost (32 site solves * 8 matvecs).
    mid_w = mpo.to_tensors()[len(dims) // 2]
    t_np_matvec = numpy_one_site_matvec_bench(mid_w, chi=chi, n_iters=5)
    est_np_sweep = t_np_matvec * (2 * len(dims) - 2) * 8
    print(
        f"NumPy dense einsum 1-site matvec (d={mid_w.shape[2]}, w={mid_w.shape[0]}x{mid_w.shape[1]}, chi={chi}): "
        f"{t_np_matvec * 1e3:.1f} ms  (~{est_np_sweep:.1f} s/sweep, ketrs speedup ~{est_np_sweep / t_dmrg_sweep:.1f}x)"
    )

    # 2. 1-site TDVP step (complex128, chi=64, krylov_dim=10; auto-selects 1-site & skips GSE at saturated chi).
    psi_t = psi.copy()
    psi_t.tdvp_step(mpo, 0.02, max_bond=chi, cutoff=1e-10, krylov_dim=10)  # warmup
    t0 = time.perf_counter()
    psi_t.tdvp_step(mpo, 0.02, max_bond=chi, cutoff=1e-10, krylov_dim=10)
    t_tdvp = time.perf_counter() - t0
    print(f"ketrs 1-site TDVP step (N=17, chi={chi}, complex128, krylov_dim=10): {t_tdvp:.3f} s/step")

    # 3. Observables & parallel Ferris-Vidal sampling.
    t0 = time.perf_counter()
    _ = psi.expectation(mpo)
    t_exp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = psi.local_probabilities()
    t_probs = time.perf_counter() - t0

    n_shots = 4096
    t0 = time.perf_counter()
    samples = psi.sample(n_shots, seed=0)
    t_sample = time.perf_counter() - t0
    print(
        f"expectation: {t_exp * 1e3:.1f} ms | "
        f"local_probabilities: {t_probs * 1e3:.1f} ms | "
        f"sample({n_shots} shots): {t_sample * 1e3:.1f} ms (shape={samples.shape})"
    )


if __name__ == "__main__":
    main()
