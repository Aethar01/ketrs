"""Tests for unified mixed-dimension Statevector, MPS, Operator, and MPO Python bindings."""

from __future__ import annotations

import copy

import ketrs
import numpy as np
import pytest
from scipy.linalg import expm


def spin_x(d: int) -> np.ndarray:
    s = (d - 1) / 2.0
    m = np.zeros((d, d), dtype=np.float64)
    for k in range(d - 1):
        mv = s - (k + 1)
        c = 0.5 * np.sqrt(s * (s + 1) - mv * (mv + 1))
        m[k, k + 1] = c
        m[k + 1, k] = c
    return m


def spin_y(d: int) -> np.ndarray:
    s = (d - 1) / 2.0
    m = np.zeros((d, d), dtype=np.complex128)
    for k in range(d - 1):
        mv = s - (k + 1)
        c = 0.5 * np.sqrt(s * (s + 1) - mv * (mv + 1))
        m[k, k + 1] = -1j * c
        m[k + 1, k] = 1j * c
    return m


def spin_z(d: int) -> np.ndarray:
    s = (d - 1) / 2.0
    return np.diag([s - k for k in range(d)]).astype(np.float64)


def shift_sym(d: int) -> np.ndarray:
    m = np.zeros((d, d), dtype=np.float64)
    for k in range(d):
        nxt = (k + 1) % d
        m[k, nxt] += 0.5
        m[nxt, k] += 0.5
    return m


def build_mixed_mpo(dims: list[int], complex_terms: bool = False) -> ketrs.MPO:
    n = len(dims)
    one_site = {i: (0.3 + 0.12 * i) * spin_z(d) for i, d in enumerate(dims)}
    chains = []
    for i in range(n - 1):
        chains.append((0.6, [(i, spin_z(dims[i])), (i + 1, spin_z(dims[i + 1]))]))
        chains.append((-0.45, i, [spin_x(dims[i]), spin_x(dims[i + 1])]))
    if n >= 3:
        chains.append(
            (
                -0.3,
                [
                    (0, shift_sym(dims[0])),
                    (1, spin_x(dims[1])),
                    (2, shift_sym(dims[2])),
                ],
            )
        )
    if n >= 4:
        chains.append((-0.55, 0, [shift_sym(dims[i]) for i in range(4)]))
    if n >= 5:
        # Non-contiguous chain with a gap at site 2.
        chains.append(
            (
                -0.25,
                [(1, spin_x(dims[1])), (3, spin_z(dims[3])), (4, shift_sym(dims[4]))],
            )
        )
    if complex_terms:
        one_site[0] = one_site[0].astype(np.complex128) + 0.4 * spin_y(dims[0])
        chains.append((0.35, [(0, spin_x(dims[0])), (1, spin_y(dims[1]))]))
    return ketrs.MPO.from_local_terms(dims, one_site_ops=one_site, local_chains=chains)


def test_mpo_constructors_and_norm_balancing():
    dims = [2, 3, 4, 2]
    mpo = build_mixed_mpo(dims)
    assert mpo.n_sites == 4
    assert len(mpo) == 4
    assert mpo.site_dims == dims
    assert len(mpo.bond_dimensions) == 3
    assert mpo.is_real
    assert mpo.nnz > 0

    # Round-trip through 4D tensors (real float64 and complex128).
    tensors = mpo.to_tensors()
    assert len(tensors) == 4
    assert all(t.dtype == np.float64 for t in tensors)
    mpo_rt = ketrs.MPO(tensors)
    assert mpo_rt.is_real
    np.testing.assert_allclose(mpo_rt.to_matrix(), mpo.to_matrix(), atol=1e-12)

    mpo_c = ketrs.MPO.from_tensors([t.astype(np.complex128) for t in tensors])
    assert mpo_c.is_real  # zero imaginary parts detected automatically
    np.testing.assert_allclose(mpo_c.to_matrix(), mpo.to_matrix(), atol=1e-12)

    # Alternative one_site_ops and local_chains input formats.
    mpo_alt = ketrs.MPO.from_local_terms(
        [2, 3, 2],
        one_site_ops=[spin_z(2), None, spin_x(2)],
        local_chains=[
            [(0, spin_x(2)), (1, spin_z(3))],
            (1, [spin_z(3), spin_z(2)]),
        ],
    )
    h_exact_msb = (
        np.kron(np.kron(spin_z(2), np.eye(3)), np.eye(2))
        + np.kron(np.kron(np.eye(2), np.eye(3)), spin_x(2))
        + np.kron(np.kron(spin_x(2), spin_z(3)), np.eye(2))
        + np.kron(np.kron(np.eye(2), spin_z(3)), spin_z(2))
    )
    h_exact_lsb = (
        np.kron(np.kron(np.eye(2), np.eye(3)), spin_z(2))
        + np.kron(np.kron(spin_x(2), np.eye(3)), np.eye(2))
        + np.kron(np.kron(np.eye(2), spin_z(3)), spin_x(2))
        + np.kron(np.kron(spin_z(2), spin_z(3)), np.eye(2))
    )
    np.testing.assert_allclose(mpo_alt.to_matrix(), h_exact_lsb, atol=1e-12)
    np.testing.assert_allclose(mpo_alt.to_matrix(order="msb"), h_exact_msb, atol=1e-12)

    # Compression and norm balancing on long mixed-dim chain (N=25, d in [6, 9, 12]).
    long_dims = [[6, 9, 12][i % 3] for i in range(25)]
    long_mpo = ketrs.MPO.from_local_terms(
        long_dims,
        one_site_ops=[(i, spin_z(d)) for i, d in enumerate(long_dims)],
        local_chains=[
            (0.5, i, [spin_x(long_dims[i]), spin_x(long_dims[i + 1])])
            for i in range(24)
        ],
    )
    norms = [np.linalg.norm(t) for t in long_mpo.to_tensors()]
    assert all(np.isfinite(x) and x > 0 for x in norms)
    assert max(norms) / min(norms) < 1.0 + 1e-9

    recomp = long_mpo.compress(tol=1e-10)
    assert recomp.site_dims == long_dims


def test_mps_utilities_observables_sampling_and_zip_up():
    dims = [3, 2, 4, 2]
    mpo = build_mixed_mpo(dims)
    h_mat = mpo.to_matrix()

    psi = ketrs.MPS.random(dims, bond=8, seed=11, real=True)
    assert psi.dims == dims
    assert psi.n_sites == 4
    assert psi.is_real
    assert abs(psi.norm() - 1.0) < 1e-13

    # Round-trip to_tensors / from_tensors / copy.
    psi_rt = ketrs.MPS.from_tensors(psi.to_tensors())
    assert abs(psi.inner(psi_rt) - 1.0) < 1e-13
    psi_cp = copy.deepcopy(psi)
    assert abs(psi.inner(psi_cp) - 1.0) < 1e-13

    # Zip-up apply_operator vs exact dense H @ psi.
    hpsi = psi.apply_operator(mpo, max_bond=64, cutoff=0.0)
    assert hpsi.is_real
    np.testing.assert_allclose(
        hpsi.to_statevector().amplitudes(),
        h_mat @ psi.to_statevector().amplitudes(),
        atol=1e-11,
    )

    # Expectation value.
    sv = psi.to_statevector().amplitudes()
    exact_exp = float(np.real(sv.conj() @ (h_mat @ sv)))
    assert abs(psi.expectation(mpo) - exact_exp) < 1e-12

    # Local probabilities on complex entangled state (little-endian Fortran order).
    psi_c = ketrs.MPS.random(dims, bond=8, seed=29, real=False)
    assert not psi_c.is_real
    probs = psi_c.local_probabilities()
    svc = psi_c.to_statevector().amplitudes().reshape(dims, order="F")
    for site, d in enumerate(dims):
        axes = tuple(a for a in range(len(dims)) if a != site)
        exact_p = np.sum(np.abs(svc) ** 2, axis=axes)
        np.testing.assert_allclose(probs[site], exact_p, atol=1e-12)

    # Parallel Ferris-Vidal sampling marginals.
    n_shots = 30_000
    samples = psi_c.sample(n_shots, seed=77)
    assert samples.shape == (n_shots, len(dims))
    assert samples.dtype == np.int64
    np.testing.assert_array_equal(samples[:100], psi_c.sample(100, seed=77))
    for site, d in enumerate(dims):
        counts = np.bincount(samples[:, site], minlength=d) / n_shots
        exact = probs[site]
        sigma = np.maximum(np.sqrt(exact * (1.0 - exact) / n_shots), 1e-4)
        assert np.all(np.abs(counts - exact) < 5.0 * sigma + 1e-3)

    # add_superposition + compress + canonicalize_right.
    a = ketrs.MPS.product_state(dims, [0, 1, 2, 0])
    b = ketrs.MPS.product_state(dims, [2, 0, 3, 1])
    sup = a.add_superposition(b, 0.6, 0.8j, normalize=True)
    assert not sup.is_real
    assert abs(sup.norm() - 1.0) < 1e-13
    assert abs(sup.inner(a) - 0.6) < 1e-13
    assert abs(sup.inner(b) - (-0.8j)) < 1e-13
    assert abs(b.inner(sup) - 0.8j) < 1e-13
    sup.compress(max_bond=4, cutoff=1e-14)
    sup.canonicalize_right()
    assert abs(sup.norm() - 1.0) < 1e-13


@pytest.mark.parametrize("complex_terms", [False, True])
def test_dmrg_two_site_and_gse_one_site_vs_ed(complex_terms):
    dims = [2, 3, 4, 3, 2] if not complex_terms else [2, 3, 2, 3]
    mpo = build_mixed_mpo(dims, complex_terms=complex_terms)
    evals, evecs = np.linalg.eigh(mpo.to_matrix())
    e_ed = float(evals[0])
    psi_ed = evecs[:, 0]

    # 2-site DMRG.
    psi_2s = ketrs.MPS.product_state(dims, [0] * len(dims))
    e_2s, sweeps_2s, _conv_2s = psi_2s.dmrg(
        mpo,
        max_bond=32,
        cutoff=1e-12,
        max_sweeps=10,
        tolerance=1e-12,
        gse_sweeps=2,
        one_site=False,
        krylov_dim=12,
    )
    assert len(sweeps_2s) >= 2
    assert psi_2s.is_real == (not complex_terms)
    assert abs(e_2s - e_ed) < 1e-10
    fid_2s = abs(np.vdot(psi_ed, psi_2s.to_statevector().amplitudes())) ** 2
    assert fid_2s > 1.0 - 1e-10

    # GSE-1-site DMRG (with explicit gse_mpo).
    psi_1s = ketrs.MPS.product_state(dims, [0] * len(dims))
    e_1s, sweeps_1s, _conv_1s = psi_1s.dmrg(
        mpo,
        max_bond=32,
        cutoff=1e-12,
        max_sweeps=12,
        tolerance=1e-12,
        gse_mpo=mpo,
        gse_sweeps=3,
        one_site=True,
        krylov_dim=12,
    )
    assert len(sweeps_1s) >= 3
    assert psi_1s.is_real == (not complex_terms)
    assert abs(e_1s - e_ed) < 1e-10
    fid_1s = abs(np.vdot(psi_ed, psi_1s.to_statevector().amplitudes())) ** 2
    assert fid_1s > 1.0 - 1e-10


def test_tdvp_two_site_gse_one_site_and_ramp_vs_expm():
    dims = [2, 3, 2, 3]
    mpo = build_mixed_mpo(dims)
    h_mat = mpo.to_matrix()

    psi0 = ketrs.MPS.product_state(dims, [0, 1, 0, 2])
    sv0 = psi0.to_statevector().amplitudes().astype(np.complex128)
    e0 = psi0.expectation(mpo)

    t_max = 0.4
    exact_sv = expm(-1j * h_mat * t_max) @ sv0

    # 2-site TDVP.
    psi_2s = psi0.copy()
    psi_2s.tdvp(
        mpo, t_max, steps=20, max_bond=36, cutoff=0.0, gse_steps=3, one_site=False
    )
    np.testing.assert_allclose(
        psi_2s.to_statevector().amplitudes(), exact_sv, atol=1e-6
    )
    assert abs(psi_2s.norm() - 1.0) < 1e-12
    assert abs(psi_2s.expectation(mpo) - e0) < 1e-12

    # GSE-1-site TDVP.
    psi_1s = psi0.copy()
    psi_1s.tdvp(
        mpo, t_max, steps=20, max_bond=36, cutoff=0.0, gse_steps=4, one_site=True
    )
    np.testing.assert_allclose(
        psi_1s.to_statevector().amplitudes(), exact_sv, atol=1e-5
    )
    assert abs(psi_1s.norm() - 1.0) < 1e-12
    assert abs(psi_1s.expectation(mpo) - e0) < 1e-12

    # Time-dependent ramp H(s) = (1 - s) H_A + s H_B via tdvp_step.
    mpo_a = ketrs.MPO.from_local_terms(
        dims, one_site_ops={i: spin_z(d) for i, d in enumerate(dims)}
    )
    ha = mpo_a.to_matrix()
    hb = h_mat
    n_steps = 16
    dt = 0.025
    sv_exact = sv0.copy()
    psi_ramp = psi0.copy()
    for step in range(n_steps):
        s = (step + 0.5) / n_steps
        one_s = {
            i: ((1.0 - s) + s * (0.3 + 0.12 * i)) * spin_z(d)
            for i, d in enumerate(dims)
        }
        chains_s = (
            [
                (s * 0.6, [(i, spin_z(dims[i])), (i + 1, spin_z(dims[i + 1]))])
                for i in range(3)
            ]
            + [(-s * 0.45, i, [spin_x(dims[i]), spin_x(dims[i + 1])]) for i in range(3)]
            + [
                (-s * 0.3, [(0, shift_sym(2)), (1, spin_x(3)), (2, shift_sym(2))]),
                (-s * 0.55, 0, [shift_sym(dims[i]) for i in range(4)]),
            ]
        )
        mpo_s = ketrs.MPO.from_local_terms(
            dims, one_site_ops=one_s, local_chains=chains_s
        )
        sv_exact = expm(-1j * ((1.0 - s) * ha + s * hb) * dt) @ sv_exact
        if step < 4:
            psi_ramp.enrich_krylov(mpo_s, eps=1e-5, max_bond=36)
        psi_ramp.tdvp_step(
            mpo_s, dt, max_bond=36, cutoff=0.0, krylov_dim=14, one_site=True
        )

    np.testing.assert_allclose(
        psi_ramp.to_statevector().amplitudes(), sv_exact, atol=1e-4
    )


def test_write_one_circuit_run_any_engine_and_zero_config_defaults():
    dims = [2, 3, 4, 2, 3]
    mpo = build_mixed_mpo(dims)

    # Write ONE unified Circuit once, run on both Statevector and MPS.
    circ = (
        ketrs.Circuit(dims)
        .set_basis([0, 1, 2, 0, 1])
        .h(0)
        .ry(0.7, 1)
        .rx(0.4, 2)
        .rz(-0.5, 3)
        .dft(4)
        .cshift(0, 2)  # non-adjacent mixed-dim a < b
        .cphase(0.6, 4, 1)  # non-adjacent mixed-dim a > b
        .cz(1, 3)
        .swap(0, 3)
        .evolve(mpo, 0.2)
    )
    assert circ.dims == dims
    assert not circ.is_qubit
    assert len(circ) == 13  # 3 non-zero basis shifts + 10 gates/evolve

    sv = ketrs.Statevector.from_circuit(circ)
    mps = ketrs.MPS.from_circuit(circ)

    np.testing.assert_allclose(
        mps.to_statevector().amplitudes(), sv.amplitudes(), atol=1e-6
    )
    assert abs(mps.expectation(mpo) - sv.expectation(mpo)) < 1e-7
    for p_m, p_s in zip(mps.local_probabilities(), sv.local_probabilities()):
        np.testing.assert_allclose(p_m, p_s, atol=1e-7)

    # Both engines share the exact same sample() shape and marginals.
    s_sv = sv.sample(10_000, seed=5)
    s_mps = mps.sample(10_000, seed=5)
    assert s_sv.shape == s_mps.shape == (10_000, len(dims))
    assert s_sv.dtype == s_mps.dtype == np.int64

    # Inverse cancels circuit back to |0, …, 0⟩.
    rt = circ.copy().extend(circ.inverse())
    sv_rt = ketrs.Statevector.from_circuit(rt)
    sv_zero = ketrs.Statevector.product_state(dims, [0] * len(dims))
    np.testing.assert_allclose(sv_rt.amplitudes(), sv_zero.amplitudes(), atol=1e-10)

    # Zero-config ground state on high-d chain (auto picks GSE-1-site for d > 4).
    high_dims = [5, 6, 5]
    high_mpo = build_mixed_mpo(high_dims)
    e_exact, gs_sv = ketrs.Statevector.ground_state(high_mpo)
    assert gs_sv.is_real
    gs_mps = ketrs.MPS.product_state(high_dims, [0, 0, 0])
    e_mps, _, _ = gs_mps.dmrg(high_mpo)  # zero solver knobs!
    assert abs(e_mps - e_exact) < 1e-8

    # Zero-config tdvp_step ramp (no manual enrich_krylov needed!).
    sv_ev = ketrs.Statevector.product_state(high_dims, [1, 2, 0])
    mps_ev = ketrs.MPS.product_state(high_dims, [1, 2, 0])
    for _ in range(16):
        sv_ev.evolve(high_mpo, 0.0125)
        mps_ev.tdvp_step(high_mpo, 0.0125)
    np.testing.assert_allclose(
        mps_ev.to_statevector().amplitudes(), sv_ev.amplitudes(), atol=1e-4
    )


def test_unified_default_qubit_circuit_and_hardware_lowering():
    # Default Circuit(3) is d=2 qubits and runs identically on Statevector and MPS.
    qc = ketrs.Circuit(3).h(0).ry(0.7, 1).cx(0, 2).rzz(0.4, 1, 2).ccx(0, 1, 2)
    assert qc.is_qubit
    assert qc.dims == [2, 2, 2]

    sv_std = ketrs.Statevector.from_circuit(qc).amplitudes()
    mps_std = ketrs.MPS.from_circuit(qc).to_statevector().amplitudes()
    np.testing.assert_allclose(mps_std, sv_std, atol=1e-12)

    # Mixed-dim Circuit(dims=[2, 3, 5]) runs natively on unified Statevector and
    # MPS, and lowers to 6 qubits (binary or Gray), optimizes to pure {CX, 1Q},
    # and round-trips through OpenQASM 3 for hardware execution.
    dims = [2, 3, 5]
    mixed = (
        ketrs.Circuit(dims=dims)
        .set_basis([1, 1, 2])
        .h(0)
        .ry(0.6, 1)
        .rx(0.5, 2)
        .p(0.4, 2)
        .cx(0, 1)
        .cz(1, 2)
        .cp(0.3, 0, 2)
    )
    assert mixed.qubit_layout() == [[0], [1, 2], [3, 4, 5]]
    with pytest.raises(ValueError):
        mixed.to_qasm()

    sv_native = ketrs.Statevector.from_circuit(mixed).amplitudes()
    mps_unified = ketrs.MPS.from_circuit(mixed).to_statevector().amplitudes()
    np.testing.assert_allclose(mps_unified, sv_native, atol=1e-12)

    for enc in ("binary", "gray"):
        lowered = mixed.to_qubit_circuit(encoding=enc)
        assert lowered.is_qubit
        assert lowered.n_qubits == 6

        sv_low = ketrs.Statevector.from_circuit(lowered).amplitudes()
        opt_cx = lowered.optimize(3, basis="cx")
        sv_opt = ketrs.Statevector.from_circuit(opt_cx).amplitudes()
        qasm = opt_cx.to_qasm()
        assert "ctrl(" not in qasm
        sv_qasm = ketrs.Statevector.from_circuit(ketrs.from_qasm(qasm)).amplitudes()

        encode = (lambda j: j ^ (j >> 1)) if enc == "gray" else (lambda j: j)
        phys_map = {
            (encode(p0) | (encode(p1) << 1) | (encode(p2) << 3)): (
                p0 + dims[0] * (p1 + dims[1] * p2)
            )
            for p0 in range(dims[0])
            for p1 in range(dims[1])
            for p2 in range(dims[2])
        }
        padded_weight = 0.0
        for q_idx in range(1 << 6):
            if q_idx in phys_map:
                le = phys_map[q_idx]
                assert abs(sv_low[q_idx] - sv_native[le]) < 1e-11
                assert abs(sv_opt[q_idx] - sv_native[le]) < 1e-11
                assert abs(sv_qasm[q_idx] - sv_native[le]) < 1e-11
            else:
                padded_weight += abs(sv_low[q_idx]) ** 2
        assert padded_weight < 1e-24


def test_operator_unified_engines_and_hardware_trotter():
    dims = [2, 3, 2]
    one_site = {0: 0.4 * spin_z(2), 1: -0.3 * spin_z(3), 2: 0.5 * spin_x(2)}
    chains = [
        (0.7, [(0, spin_z(2)), (1, spin_z(3))]),
        (-0.5, [(1, spin_x(3)), (2, spin_x(2))]),
        (-0.25, [(0, spin_x(2)), (1, shift_sym(3)), (2, spin_z(2))]),
    ]
    op = ketrs.Operator.from_terms(dims, one_site_ops=one_site, local_chains=chains)
    assert op.dims == dims
    assert op.n_sites == 3
    assert not op.is_qubit
    assert op.is_real
    assert op.qubit_layout() == [[0], [1, 2], [3]]

    # Operator.to_matrix() matches MPO.to_matrix() in both LSB and MSB order.
    np.testing.assert_allclose(op.to_matrix(), op.to_mpo().to_matrix(), atol=1e-12)
    np.testing.assert_allclose(
        op.to_matrix(order="msb"), op.to_mpo().to_matrix(order="msb"), atol=1e-12
    )

    # Exact ground state on unified Statevector & unified MPS using the same Operator.
    e_sv, gs_sv = ketrs.Statevector.ground_state(op)
    assert gs_sv.dims == dims
    assert abs(gs_sv.expectation(op) - e_sv) < 1e-12

    mps = ketrs.MPS(dims)
    e_mps, _, _ = mps.dmrg(op, max_bond=32)
    assert abs(e_mps - e_sv) < 1e-10
    assert abs(mps.expectation(op) - e_sv) < 1e-10

    # MPS.amplitude works for mixed dimensions (site index list & little-endian int).
    sv_amps = mps.to_statevector().amplitudes()
    for p0 in range(dims[0]):
        for p1 in range(dims[1]):
            for p2 in range(dims[2]):
                le = p0 + dims[0] * (p1 + dims[1] * p2)
                assert abs(mps.amplitude([p0, p1, p2]) - sv_amps[le]) < 1e-12
                assert abs(mps.amplitude(le) - sv_amps[le]) < 1e-12

    # All-d=2 constructors stay consistently on the qubit fast path.
    sv_q2 = ketrs.Statevector.product_state([2, 2, 2], [1, 0, 1], seed=3)
    assert sv_q2.sample(16).shape == (16,)
    assert sv_q2.sample_counts(10) == {"101": 10}
    mps_q2 = ketrs.MPS.product_state([2, 2, 2], [1, 0, 1], seed=3)
    assert mps_q2.sample(16).shape == (16,)
    assert mps_q2.sample_counts(10) == {"101": 10}
    assert abs(mps_q2.amplitude([1, 0, 1]) - 1.0) < 1e-12
    mps_r2 = ketrs.MPS.random([2, 2, 2], bond=4, seed=3)
    assert mps_r2.sample(16).shape == (16,)

    # Unified MPS TDVP and tdvp_step match unified Statevector.evolve(op, t).
    sv_t = ketrs.Statevector.product_state(dims, [1, 2, 0])
    mps_t = ketrs.MPS.product_state(dims, [1, 2, 0])
    sv_t.evolve(op, 0.3)
    mps_t.tdvp(op, 0.3, steps=15, max_bond=32)
    np.testing.assert_allclose(
        mps_t.to_statevector().amplitudes(), sv_t.amplitudes(), atol=1e-6
    )
    assert abs(mps_t.expectation(op) - sv_t.expectation(op)) < 1e-8

    # Binary & Gray FWHT PauliSum compilation match exact Operator evolution,
    # and Trotter circuit compiles to pure {CX, 1Q} OpenQASM 3.
    for enc in ("binary", "gray"):
        ps = op.to_pauli_sum(encoding=enc)
        assert len(ps) > 0
        encode = (lambda j: j ^ (j >> 1)) if enc == "gray" else (lambda j: j)
        q_init = encode(1) | (encode(2) << 1) | (encode(0) << 3)
        c_init = ketrs.Circuit(4)
        for q in range(4):
            if (q_init >> q) & 1:
                c_init.x(q)
        sv_ps = ketrs.Statevector.from_circuit(c_init)
        sv_ps.evolve(ps, 0.3)
        assert abs(sv_ps.expectation(ps) - sv_t.expectation(op)) < 1e-11

        trot = c_init.copy().extend(
            op.trotter_qubit_circuit(0.3, steps=10, order=2, encoding=enc)
        )
        opt = trot.optimize(2, basis="cx")
        assert "ctrl(" not in opt.to_qasm()
        sv_trot = ketrs.Statevector.from_circuit(opt)
        assert abs(sv_trot.inner(sv_ps)) > 0.999


def test_qudit_parametric_adjoint_gradients_and_dynamic_trajectories():
    dims = [2, 3, 4]
    op = ketrs.Operator.from_terms(
        dims,
        one_site_ops={i: (0.2 + 0.1 * i) * spin_z(d) for i, d in enumerate(dims)},
        local_chains=[
            (0.6, [(0, spin_x(2)), (1, spin_x(3))]),
            (-0.4, [(1, spin_z(3)), (2, shift_sym(4))]),
        ],
    )

    c = ketrs.Circuit(dims)
    t0, t1, t2, t3, t4 = c.parameters(5)
    c.h(0).ry(t0, 0).rx(t1, 1).ry(t2, 2).rz(t3, 1).cp(t4, 0, 2).cx(0, 1).cshift(1, 2)

    theta = [0.35, -0.7, 0.55, 0.9, -0.4]
    sv0 = ketrs.Statevector(dims)
    val, grad = sv0.expectation_gradient(c, theta, op)
    assert grad.shape == (5,)

    # Check exact value and central finite-difference gradient.
    sv_eval = ketrs.Statevector.from_circuit(c.bind(theta))
    assert abs(val - sv_eval.expectation(op)) < 1e-12
    eps = 1e-6
    for k in range(5):
        tp = list(theta)
        tm = list(theta)
        tp[k] += eps
        tm[k] -= eps
        ep = ketrs.Statevector.from_circuit(c.bind(tp)).expectation(op)
        em = ketrs.Statevector.from_circuit(c.bind(tm)).expectation(op)
        fd = (ep - em) / (2.0 * eps)
        assert abs(grad[k] - fd) < 1e-7

    # Dynamic mixed-dimension trajectories: measure qutrit (d=3) -> if_test(outcome==2) -> x(1), reset(0).
    dyn = ketrs.Circuit([3, 2], n_clbits=2)
    dyn.dft(0)
    dyn.measure(0, 0)
    dyn.if_test(0, 2, ketrs.Circuit([3, 2], n_clbits=2).x(1))
    dyn.reset(0)
    dyn.measure(1, 1)

    sv_counts = ketrs.Statevector([3, 2], seed=42).sample_circuit(dyn, 600)
    mps_counts = ketrs.MPS([3, 2], seed=42).sample_circuit(dyn, 600)
    for counts in (sv_counts, mps_counts):
        assert sum(counts.values()) == 600
        for c0, c1 in counts:
            assert c0 in (0, 1, 2)
            assert c1 == (1 if c0 == 2 else 0)
        assert set(counts.keys()) == {(0, 0), (1, 0), (2, 1)}

    # Single-site d=3 Kraus channel (qutrit decay |2> -> |1> with prob 1).
    k_decay = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.complex128)
    k_jump = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 0]], dtype=np.complex128)
    sv_k = ketrs.Statevector.product_state([3, 2], [2, 1], seed=7)
    idx = sv_k.apply_channel([k_decay, k_jump], 0)
    assert idx == 1
    probs = sv_k.local_probabilities()
    np.testing.assert_allclose(probs[0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(probs[1], [0.0, 1.0], atol=1e-12)


def test_validation_errors():
    with pytest.raises(ValueError):
        ketrs.MPS.product_state([2, 3], [0, 3])
    with pytest.raises(ValueError):
        ketrs.MPS.product_state([], [])
    with pytest.raises(ValueError):
        ketrs.MPO([])
    psi = ketrs.MPS.product_state([2, 3], [0, 0])
    mpo = ketrs.MPO.from_local_terms([2, 4], one_site_ops={0: spin_z(2)})
    with pytest.raises(ValueError):
        psi.expectation(mpo)
    # max_bond property round-trips truncation cap consistently for mixed dims.
    psi.max_bond = 48
    assert psi.max_bond == 48


def test_unified_discrete_api_and_lowest_eigenstates():
    bell = ketrs.Circuit(2).h(0).cx(0, 1)
    noise = ketrs.NoiseModel(one_qubit=ketrs.Channel.depolarizing(0.05))

    # DensityMatrix.from_circuit + unified run(circuit, noise=...) + sample()
    dm1 = ketrs.DensityMatrix.from_circuit(bell, noise=noise, seed=7)
    dm2 = ketrs.DensityMatrix(2, seed=7)
    dm2.run(bell, noise=noise)
    np.testing.assert_allclose(dm1.to_matrix(), dm2.to_matrix(), atol=1e-15)
    assert dm1.sample(20).shape == (20,)

    # Explicit encoding opt-in lowering on DensityMatrix & PeriodicMPS
    qc_mixed = ketrs.Circuit([2, 3]).h(0).shift(1, 1)
    dm_q = ketrs.DensityMatrix.from_circuit(qc_mixed, encoding="binary")
    assert dm_q.n_qubits == 3
    pmps_q = ketrs.PeriodicMPS.from_circuit(qc_mixed, encoding="binary")
    assert pmps_q.n_qubits == 3
    assert len(pmps_q.bond_dimensions) == 3

    # SectorStatevector.from_circuit + apply_operator
    basis = ketrs.SectorBasis(2, [([0, 1], 1)])
    c_sec = ketrs.Circuit(2).rzz(0.4, 0, 1)
    sec = ketrs.SectorStatevector.from_circuit(c_sec, basis, 0b01)
    applied = sec.apply_operator("ZZ")
    assert sec.inner(applied) == pytest.approx(-1.0, abs=1e-12)

    # MPS.apply_operator + MPO.dims / bond_dimensions
    mps = ketrs.MPS.from_circuit(bell, gpu=False)
    mps_z = mps.apply_operator("ZZ")
    assert mps.inner(mps_z) == pytest.approx(1.0, abs=1e-12)
    mpo = ketrs.MPO.from_local_terms([2, 3], one_site_ops={0: spin_z(2), 1: spin_z(3)})
    assert mpo.dims == [2, 3]
    assert len(mpo.bond_dimensions) == 1

    # lowest_eigenstates: inferred n_qubits, SparseOperator, and mixed-dim Operator
    es_pauli = ketrs.lowest_eigenstates(ketrs.PauliSum([("ZZ", 1.0)]), k=2)
    assert len(es_pauli) == 2
    assert es_pauli[0].energy == pytest.approx(-1.0, abs=1e-9)

    op_mixed = ketrs.Operator.from_terms(
        [2, 3], one_site_ops={0: spin_z(2), 1: spin_z(3)}
    )
    es_mixed = ketrs.lowest_eigenstates(op_mixed, k=2)
    assert len(es_mixed) == 2
    assert es_mixed[0].energy == pytest.approx(-1.5, abs=1e-9)
    assert es_mixed[0].state.dims == [2, 3]
    assert es_mixed[1].energy == pytest.approx(-0.5, abs=1e-9)

    sp = ketrs.SparseOperator.from_scipy(
        np.diag([1.0, -2.0, 0.5, 3.0]).astype(np.complex128)
    )
    es_sp = ketrs.lowest_eigenstates(sp, k=2)
    assert es_sp[0].energy == pytest.approx(-2.0, abs=1e-9)
    assert es_sp[1].energy == pytest.approx(0.5, abs=1e-9)


def test_review_regressions_statevector_mps_density_and_fusion():
    # 1. Consecutive Swap on d=3 qudits must not fuse as 4x4 qubit Unitary2
    c_swap = ketrs.Circuit([3, 3]).shift(0, 2).swap(0, 1).swap(0, 1)
    sv_swap = ketrs.Statevector.from_circuit(c_swap)
    assert sv_swap.probabilities()[2] == pytest.approx(1.0, abs=1e-12)

    # 2. Statevector.copy(seed=...) works and reseeds independently
    sv = ketrs.Statevector.from_circuit(ketrs.Circuit(2).h(0).cx(0, 1))
    sv_a = sv.copy(seed=123)
    sv_b = sv.copy(seed=123)
    np.testing.assert_array_equal(sv_a.sample(32), sv_b.sample(32))

    # 3. Statevector.ground_state accepts PauliSum, string labels, SparseOperator, Operator, MPO
    e_str, gs_str = ketrs.Statevector.ground_state("ZZ")
    assert e_str == pytest.approx(-1.0, abs=1e-10)
    assert gs_str.expectation("ZZ") == pytest.approx(-1.0, abs=1e-10)

    e_ps, gs_ps = ketrs.Statevector.ground_state(
        ketrs.PauliSum([("ZZ", 1.0), ("XI", 0.5)])
    )
    es_ref = ketrs.lowest_eigenstates(ketrs.PauliSum([("ZZ", 1.0), ("XI", 0.5)]), k=1)
    assert e_ps == pytest.approx(es_ref[0].energy, abs=1e-10)
    assert gs_ps.norm_sqr() == pytest.approx(1.0, abs=1e-12)

    # 4. MPS.tdvp honours max_bond on qubit MPS fast path and restores options afterwards
    mps = ketrs.MPS(4, max_bond=16)
    H_q = ketrs.PauliSum([("XXII", 1.0), ("IXXI", 1.0), ("IIXX", 1.0), ("ZZII", 0.5)])
    mps.tdvp(H_q, 0.5, steps=4, max_bond=2)
    assert max(mps.bond_dimensions) <= 2
    assert mps.max_bond == 16

    # 5. MPS.expectation(list) supports MPO and mixed Operator on qubit MPS
    mpo_q = ketrs.MPO.from_local_terms(
        [2, 2], one_site_ops={0: spin_z(2), 1: spin_z(2)}
    )
    bell_mps = ketrs.MPS.from_circuit(ketrs.Circuit(2).h(0).cx(0, 1))
    vals = bell_mps.expectation(["ZZ", mpo_q])
    assert vals[0] == pytest.approx(1.0, abs=1e-12)
    assert vals[1] == pytest.approx(0.0, abs=1e-12)

    # 6. DensityMatrix([2, 3]) raises a clear ValueError; sample(seed=...) works everywhere
    with pytest.raises(ValueError, match="qubits"):
        ketrs.DensityMatrix([2, 3])

    dm = ketrs.DensityMatrix.from_circuit(ketrs.Circuit(2).h(0).cx(0, 1))
    np.testing.assert_array_equal(dm.sample(32, seed=9), dm.sample(32, seed=9))

    pmps = ketrs.PeriodicMPS.from_circuit(ketrs.Circuit(4).h(0).cx(0, 1))
    np.testing.assert_array_equal(pmps.sample(32, seed=9), pmps.sample(32, seed=9))

    basis = ketrs.SectorBasis(2, [([0, 1], 1)])
    sec = ketrs.SectorStatevector.from_circuit(
        ketrs.Circuit(2).rzz(0.3, 0, 1), basis, 0b01
    )
    np.testing.assert_array_equal(sec.sample(32, seed=9), sec.sample(32, seed=9))

    # 7. Mixed-dimension Statevector rejects unsupported non-complex128 dtypes
    with pytest.raises(ValueError, match="complex128"):
        ketrs.Statevector([2, 3], dtype="float32")
    with pytest.raises(ValueError, match="complex128"):
        ketrs.Statevector.from_circuit(ketrs.Circuit([2, 3]), dtype="float64")
