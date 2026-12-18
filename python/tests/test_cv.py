"""Tests for ketrs continuous-variable (qumode) Gaussian engine and hafnian/torontonian kernels."""

import math

import ketrs
import numpy as np
import pytest


def test_mode_circuit_parameters_and_feedforward():
    c = ketrs.cv.ModeCircuit(3)
    theta, r = c.parameters(2)
    c.set_input(0, ketrs.cv.ModeState.coherent(1.1, 0.4))
    c.two_mode_squeeze(r, math.pi, 1, 2)
    c.beam_splitter(theta, 0.0, 0, 1)
    mx = c.measure_x(0)
    mp = c.measure_p(1)
    assert (mx.index, mp.index, c.n_results) == (0, 1, 2)
    assert c.is_gaussian and not c.is_unitary

    r_val = 1.6
    scale = math.tanh(r_val) / math.sqrt(2.0)
    c.displace(scale * mx, 0.0, 2)
    c.displace(scale * mp, math.pi / 2.0, 2)

    bound = c.bind([math.pi / 4.0, r_val])
    assert bound.n_parameters == 0

    want_x = math.tanh(r_val) * 2.0 * 1.1 * math.cos(0.4)
    want_p = math.tanh(r_val) * 2.0 * 1.1 * math.sin(0.4)
    state, res = ketrs.cv.GaussianState.run_trajectory(bound, seed=42)
    assert res.shape == (2,)
    assert state.mean_x(2) == pytest.approx(want_x, abs=1e-11)
    assert state.mean_p(2) == pytest.approx(want_p, abs=1e-11)
    assert state.mean_photons(0) == pytest.approx(0.0, abs=1e-12)
    assert state.mean_photons(1) == pytest.approx(0.0, abs=1e-12)


def test_gaussian_fock_and_threshold_probabilities():
    c = ketrs.cv.ModeCircuit(2)
    c.squeeze(0.4, 0.3, 0).squeeze(0.35, -0.5, 1)
    c.beam_splitter(0.7, 0.2, 0, 1)
    c.displace(0.3, 0.6, 0)
    st = ketrs.cv.GaussianState.from_circuit(c)

    assert st.purity() == pytest.approx(1.0, abs=1e-11)
    assert st.vacuum_probability() == pytest.approx(
        st.fock_probability([0, 0]), abs=1e-12
    )

    # Sum of all 4 threshold probabilities is 1.
    th = [st.threshold_probability([bool(i & 1), bool(i & 2)]) for i in range(4)]
    assert sum(th) == pytest.approx(1.0, abs=1e-11)
    assert th[0] == pytest.approx(st.vacuum_probability(), abs=1e-12)

    # Reduced state vacuum probability matches sum over the traced-out mode.
    assert st.reduced([0]).vacuum_probability() == pytest.approx(
        th[0] + th[2], abs=1e-11
    )


def test_gaussian_sample_circuit_moments():
    c = ketrs.cv.ModeCircuit(2)
    c.two_mode_squeeze(0.5, 0.2, 0, 1).displace(0.7, -0.3, 0)
    exact = ketrs.cv.GaussianState.from_circuit(c)
    c.measure_x(0)
    c.measure_heterodyne(1)

    samples = ketrs.cv.GaussianState.sample_circuit(c, 15_000, seed=7)
    assert samples.shape == (15_000, 3)
    assert samples[:, 0].mean() == pytest.approx(exact.mean_x(0), abs=0.05)
    assert samples[:, 1].mean() == pytest.approx(0.5 * exact.mean_x(1), abs=0.05)
    assert samples[:, 2].mean() == pytest.approx(0.5 * exact.mean_p(1), abs=0.05)


def test_hafnian_and_torontonian_identities():
    # haf(J_6 - I_6) = 5!! = 15
    a = np.ones((6, 6), dtype=np.float64) - np.eye(6)
    assert ketrs.cv.hafnian(a) == pytest.approx(15.0, abs=1e-10)

    # Loop hafnian of all-ones 4×4: 3 (2 edges) + 6 (1 edge) + 1 (0 edges) = 10
    b = np.ones((4, 4), dtype=np.complex128)
    assert ketrs.cv.hafnian(b, loop=True) == pytest.approx(10.0, abs=1e-10)
    assert ketrs.cv.loop_hafnian(b) == pytest.approx(10.0, abs=1e-10)

    # Repeated matches expanded
    rng = np.random.default_rng(123)
    m = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    m = 0.5 * (m + m.T)
    d = rng.normal(size=3) + 1j * rng.normal(size=3)
    rep = [2, 1, 2]
    idx = [0, 0, 1, 2, 2]
    exp_m = m[np.ix_(idx, idx)]
    exp_d = d[idx]
    assert ketrs.cv.hafnian_repeated(m, rep, loop=True, diag=d) == pytest.approx(
        ketrs.cv.loop_hafnian(exp_m, exp_d), rel=1e-9
    )

    # Batched loop hafnian matches repeated for all nk = 0..=cutoff (explicit & default diag)
    batch = ketrs.cv.loop_hafnian_batch(m, [2, 1], 5, diag=d)
    assert batch.shape == (6,)
    assert batch.dtype == np.complex128
    for nk in range(6):
        want = ketrs.cv.hafnian_repeated(m, [2, 1, nk], loop=True, diag=d)
        assert batch[nk] == pytest.approx(want, rel=1e-9, abs=1e-9)

    batch_default = ketrs.cv.loop_hafnian_batch(m, [2, 1], 4)
    assert batch_default.shape == (5,)
    for nk in range(5):
        want = ketrs.cv.hafnian_repeated(m, [2, 1, nk], loop=True)
        assert batch_default[nk] == pytest.approx(want, rel=1e-9, abs=1e-9)

    # m = 1 (empty fixed_repeats) and cutoff = 0
    m1 = np.array([[0.4 + 0.2j]], dtype=np.complex128)
    d1 = np.array([0.3 - 0.1j], dtype=np.complex128)
    b1 = ketrs.cv.loop_hafnian_batch(m1, [], 4, diag=d1)
    assert b1.shape == (5,)
    for nk in range(5):
        assert b1[nk] == pytest.approx(
            ketrs.cv.hafnian_repeated(m1, [nk], loop=True, diag=d1), rel=1e-9, abs=1e-9
        )
    b0 = ketrs.cv.loop_hafnian_batch(m, [2, 1], 0, diag=d)
    assert b0.shape == (1,)
    assert b0[0] == pytest.approx(
        ketrs.cv.hafnian_repeated(m, [2, 1, 0], loop=True, diag=d), rel=1e-9, abs=1e-9
    )

    # Validation errors
    with pytest.raises(ValueError):
        ketrs.cv.loop_hafnian_batch(np.empty((0, 0), dtype=np.complex128), [], 2)
    with pytest.raises(ValueError):
        ketrs.cv.loop_hafnian_batch(m, [2, 1, 0], 2, diag=d)
    with pytest.raises(ValueError):
        ketrs.cv.loop_hafnian_batch(m, [2, 1], 2, diag=d[:2])
    asym = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        ketrs.cv.loop_hafnian_batch(asym, [1], 2)

    # Torontonian on 1-mode thermal state: O = (nbar / (nbar + 1)) I_2 -> tor(O) = nbar
    nbar = 1.7
    o = (nbar / (nbar + 1.0)) * np.eye(2)
    assert ketrs.cv.torontonian(o) == pytest.approx(nbar, abs=1e-11)


def test_gaussian_loss_and_wigner():
    st = ketrs.cv.GaussianState(1).displace(1.0, 0.0, 0)
    assert st.mean_photons(0) == pytest.approx(1.0, abs=1e-12)
    st.loss(0, 0.5)
    assert st.mean_photons(0) == pytest.approx(0.5, abs=1e-12)
    # Loss on a coherent state stays a pure coherent state |α/√2⟩!
    assert st.purity() == pytest.approx(1.0, abs=1e-12)
    assert st.wigner([math.sqrt(2.0)], [0.0]) == pytest.approx(
        1.0 / (2.0 * math.pi), abs=1e-12
    )


def test_fixed_n_and_fock_match_on_kerr_interferometer():
    c = ketrs.cv.ModeCircuit(3)
    c.set_input(0, ketrs.cv.ModeState.fock(1))
    c.set_input(1, ketrs.cv.ModeState.fock(2))
    c.set_input(2, ketrs.cv.ModeState.fock(1))
    c.beam_splitter(0.6, 0.2, 0, 1).kerr(0.4, 1).cross_kerr(-0.3, 0, 2)
    c.beam_splitter(0.8, -0.5, 1, 2).rotation(0.7, 0)

    fn = ketrs.cv.FixedNFockState.from_circuit(c)
    fk = ketrs.cv.FockState.from_circuit(c, cutoff=5)

    assert fn.n_photons == 4
    assert fn.dim == ketrs.cv.FixedNFockState.basis_dim(3, 4)
    assert fk.truncation_error == pytest.approx(0.0, abs=1e-12)
    for pat in fn.basis():
        assert fn.amplitude(pat) == pytest.approx(fk.amplitude(pat), abs=1e-11)
        assert fn.probability(pat) == pytest.approx(fk.probability(pat), abs=1e-11)


def test_fock_state_and_density_matrix_match_gaussian_with_noise():
    c = ketrs.cv.ModeCircuit(1)
    c.squeeze(0.35, 0.4, 0).displace(0.5, -0.3, 0)

    g = ketrs.cv.GaussianState.from_circuit(c)
    f = ketrs.cv.FockState.from_circuit(c, cutoff=28)
    assert f.truncation_error < 1e-9
    assert f.mean_x(0) == pytest.approx(g.mean_x(0), abs=1e-7)
    assert f.mean_p(0) == pytest.approx(g.mean_p(0), abs=1e-7)
    for n in range(6):
        assert f.probability([n]) == pytest.approx(g.fock_probability([n]), abs=1e-7)

    ch_th = ketrs.cv.CvChannel.thermal_loss(0.7, 0.35)
    ch_add = ketrs.cv.CvChannel.additive_noise(0.25)
    g.apply_channel(ch_th, 0).apply_channel(ch_add, 0)

    dm = ketrs.cv.FockDensityMatrix.from_state(f)
    dm.apply_channel(ch_th, 0).apply_channel(ch_add, 0)
    assert dm.truncation_error < 1e-6
    assert dm.purity() == pytest.approx(g.purity(), abs=1e-5)
    assert dm.mean_photons(0) == pytest.approx(g.mean_photons(0), abs=1e-5)
    for n in range(5):
        assert dm.probability([n]) == pytest.approx(g.fock_probability([n]), abs=1e-5)


def test_fock_sampling_homodyne_and_pnr_feedforward():
    c = ketrs.cv.ModeCircuit(2)
    c.set_input(0, ketrs.cv.ModeState.fock(1))
    c.set_input(1, ketrs.cv.ModeState.fock(1))
    c.beam_splitter(math.pi / 4.0, 0.0, 0, 1)
    m0 = c.measure_photons(0)
    c.displace(0.25 * m0, 0.0, 1)
    st, res = ketrs.cv.FockState.run_trajectory(c, cutoff=12, seed=5)
    assert res[0] in (0.0, 2.0)
    if res[0] == 2.0:
        assert st.mean_x(1) == pytest.approx(1.0, abs=1e-8)
    else:
        assert st.mean_photons(1) == pytest.approx(2.0, abs=1e-8)

    # Fock homodyne mean matches GaussianState
    cg = ketrs.cv.ModeCircuit(1).squeeze(0.3, 0.2, 0).displace(0.6, -0.4, 0)
    exact_g = ketrs.cv.GaussianState.from_circuit(cg)
    cg.measure_homodyne(0.3, 0)
    samples = ketrs.cv.FockState.sample_circuit(cg, cutoff=24, shots=3000, seed=11)
    want = exact_g.mean_x(0) * math.cos(0.3) + exact_g.mean_p(0) * math.sin(0.3)
    assert samples[:, 0].mean() == pytest.approx(want, abs=0.06)


def test_boson_sampling_gbs_and_window_samplers():
    # Permanent sanity
    assert ketrs.cv.permanent(np.ones((4, 4))) == pytest.approx(24.0, abs=1e-10)

    # Boson sampling on 50:50 BS with |1, 1⟩: HOM effect (never (1, 1))
    s = math.sqrt(0.5)
    u = np.array([[s, -s], [s, s]], dtype=np.complex128)
    bs_samples = ketrs.cv.boson_sample(u, [1, 1], 1000, seed=42)
    assert bs_samples.shape == (1000, 2)
    assert np.all(bs_samples.sum(axis=1) == 2)
    assert not np.any((bs_samples[:, 0] == 1) & (bs_samples[:, 1] == 1))

    # GBS threshold & PNR sampling on 2-mode squeezed + displaced state
    c = (
        ketrs.cv.ModeCircuit(2)
        .squeeze(0.45, 0.2, 0)
        .beam_splitter(0.7, 0.3, 0, 1)
        .displace(0.3, 0.0, 0)
    )
    st = ketrs.cv.GaussianState.from_circuit(c, seed=7)
    th_samples = st.sample_threshold(6000)
    assert th_samples.shape == (6000, 2)
    emp_00 = np.mean((~th_samples[:, 0]) & (~th_samples[:, 1]))
    assert emp_00 == pytest.approx(st.threshold_probability([False, False]), abs=0.03)

    pnr_samples = ketrs.cv.sample_gbs_pnr(st, 6000, max_photons=10, seed=19)
    assert pnr_samples.shape == (6000, 2)
    assert pnr_samples[:, 0].mean() == pytest.approx(st.mean_photons(0), abs=0.05)

    # Window sampler on 40-mode time-bin loop (window width == 2)
    wc = ketrs.cv.ModeCircuit(40)
    for i in range(40):
        wc.set_input(i, ketrs.cv.ModeState.fock(1))
    for i in range(39):
        wc.beam_splitter(math.pi / 4.0, 0.0, i, i + 1)
        wc.measure_photons(i)
    wc.measure_photons(39)
    assert ketrs.cv.WindowSampler.max_window_width(wc) == 2
    ws = ketrs.cv.WindowSampler.sample(wc, cutoff=8, shots=20, seed=3)
    assert ws.shape == (20, 40)
    assert np.allclose(ws.sum(axis=1), 40.0)

    # Inline ModeCircuit.apply_channel works in GaussianState, FockDensityMatrix, and WindowSampler
    noisy = (
        ketrs.cv.ModeCircuit(2)
        .set_input(0, ketrs.cv.ModeState.fock(1))
        .set_input(1, ketrs.cv.ModeState.fock(1))
        .apply_channel(ketrs.cv.CvChannel.loss(0.6), 0)
        .beam_splitter(math.pi / 4.0, 0.0, 0, 1)
    )
    dm_n = ketrs.cv.FockDensityMatrix.from_circuit(noisy, cutoff=4)
    assert dm_n.mean_photons(0) + dm_n.mean_photons(1) == pytest.approx(1.6, abs=1e-10)
    noisy.measure_photons(0)
    noisy.measure_photons(1)
    assert ketrs.cv.WindowSampler.max_window_width(noisy) == 2
    ns = ketrs.cv.WindowSampler.sample(noisy, cutoff=4, shots=400, seed=5)
    assert abs(ns.sum(axis=1).mean() - 1.6) < 0.12


def test_gaussian_mixture_cat_gkp_and_qec():
    # 2-mode cat state + squeezing + BS cross-check against FockState
    c = ketrs.cv.ModeCircuit(2)
    c.set_input(0, ketrs.cv.ModeState.cat(1.4, 0.2, 0.0))
    c.set_input(1, ketrs.cv.ModeState.cat(1.1, -0.3, 1.0))
    c.squeeze(0.25, 0.4, 0).beam_splitter(0.6, 0.2, 0, 1).displace(0.3, -0.1, 1)

    mix = ketrs.cv.GaussianMixture.from_circuit(c)
    fock = ketrs.cv.FockState.from_circuit(c, cutoff=30)
    assert fock.truncation_error < 1e-6
    assert mix.n_modes == 2
    assert mix.n_terms == 16
    for mode in (0, 1):
        assert mix.mean_x(mode) == pytest.approx(fock.mean_x(mode), abs=1e-5)
        assert mix.mean_p(mode) == pytest.approx(fock.mean_p(mode), abs=1e-5)
        assert mix.mean_photons(mode) == pytest.approx(
            fock.mean_photons(mode), abs=1e-5
        )

    # Fock |n⟩ Wigner negativity & exact mean_photons across small and higher n
    for n in (1, 5, 6, 8):
        cf = ketrs.cv.ModeCircuit(1).set_input(0, ketrs.cv.ModeState.fock(n))
        mf = ketrs.cv.GaussianMixture.from_circuit(cf)
        sign = 1.0 if n % 2 == 0 else -1.0
        assert mf.wigner([0.0], [0.0]) == pytest.approx(
            sign / (2.0 * math.pi), abs=1e-5
        )
        assert mf.mean_photons(0) == pytest.approx(float(n), abs=1e-5)

    # GKP |0_ε⟩ cross-check against FockState + logical X_L / H_L
    eps = 0.18
    d_grid = math.sqrt(2.0 * math.pi)
    cg = ketrs.cv.ModeCircuit(1).set_input(0, ketrs.cv.ModeState.gkp(eps))
    mg = ketrs.cv.GaussianMixture.from_circuit(cg)
    fg = ketrs.cv.FockState.from_circuit(cg, cutoff=55)
    assert fg.truncation_error < 1e-5
    assert mg.mean_photons(0) == pytest.approx(fg.mean_photons(0), abs=1e-4)
    assert mg.homodyne_pdf(0.0, 0.0, 0) > 0.4
    assert mg.homodyne_pdf(0.0, d_grid, 0) < 1e-3

    # Logical X_L = D(√(π/2), 0) swaps peaks to odd multiples of √(2π)
    mg.displace(math.sqrt(0.5 * math.pi), 0.0, 0)
    assert mg.homodyne_pdf(0.0, d_grid, 0) > 0.35
    assert mg.homodyne_pdf(0.0, 0.0, 0) < 1e-3

    # Noise channel damps interference terms and reduces term count
    mg.apply_channel(ketrs.cv.CvChannel.additive_noise(0.15), 0)
    assert mg.error_bound >= 0.0

    # Steane GKP x-syndrome round via ModeCircuit + post-measurement feed-forward
    c_ent = (
        ketrs.cv.ModeCircuit(2)
        .set_input(0, ketrs.cv.ModeState.gkp(0.08, 0.0, 0.0))
        .set_input(1, ketrs.cv.ModeState.gkp(0.08, math.pi / 2.0, 0.0))
        .cx(1.0, 0, 1)
    )
    st = ketrs.cv.GaussianMixture.from_circuit(c_ent, seed=7)
    st.apply_channel(ketrs.cv.CvChannel.additive_noise(0.15), 0)
    m_x = st.measure_homodyne(0.0, 1)
    rem = ((m_x + 0.5 * d_grid) % d_grid) - 0.5 * d_grid
    st.displace(-0.5 * rem, 0.0, 0)
    # After conditioning and correction, logical |0⟩ peak at x = 0 stays dominant
    assert st.homodyne_pdf(0.0, 0.0, 0) > st.homodyne_pdf(0.0, d_grid, 0)


def test_bosonic_mps_planner_and_gpu():
    # BosonicMps exact match vs FockState on 3-mode universal circuit
    c = (
        ketrs.cv.ModeCircuit(3)
        .set_input(0, ketrs.cv.ModeState.fock(1))
        .set_input(1, ketrs.cv.ModeState.coherent(0.4, 0.2))
        .squeeze(0.25, 0.3, 0)
        .displace(0.2, -0.4, 2)
        .kerr(0.35, 0)
        .beam_splitter(0.6, 0.2, 0, 1)
        .two_mode_squeeze(0.2, -0.3, 1, 2)
        .cross_kerr(-0.25, 0, 2)
        .cx(0.3, 2, 0)
        .cz(-0.2, 0, 1)
    )
    fock = ketrs.cv.FockState.from_circuit(c, cutoff=10)
    mps = ketrs.cv.BosonicMps.from_circuit(c, cutoff=10, max_bond=64, cutoff_tol=1e-12)
    assert mps.n_modes == 3
    assert mps.cutoff == 10
    for m in range(3):
        assert mps.mean_photons(m) == pytest.approx(fock.mean_photons(m), abs=1e-7)
        assert mps.mean_x(m) == pytest.approx(fock.mean_x(m), abs=1e-7)
        assert mps.mean_p(m) == pytest.approx(fock.mean_p(m), abs=1e-7)
    for pat in ([0, 0, 0], [1, 0, 0], [0, 1, 1], [1, 1, 1]):
        assert mps.amplitude(pat) == pytest.approx(fock.amplitude(pat), abs=1e-7)

    # BosonicMps scales to 16 modes non-Gaussian (10^16 dense Fock impossible)
    c16 = ketrs.cv.ModeCircuit(16)
    for i in range(16):
        c16.squeeze(0.2, 0.1 * i, i).kerr(0.3, i)
    for i in range(15):
        c16.beam_splitter(0.35, 0.2, i, i + 1)
    mps16 = ketrs.cv.BosonicMps.from_circuit(c16, cutoff=8, max_bond=24)
    assert mps16.max_bond_dim <= 24
    assert mps16.truncation_error < 1e-3

    # Automatic planner routes each class and honors explicit overrides
    g = ketrs.cv.ModeCircuit(4).squeeze(0.5, 0.0, 0).beam_splitter(0.7, 0.0, 0, 1)
    assert ketrs.cv.plan_circuit(g).backend == "gaussian"
    assert (
        ketrs.cv.plan_circuit(g, prefer_backend="bosonic_mps").backend == "bosonic_mps"
    )
    assert ketrs.cv.plan_circuit(c, cutoff=10).backend == "fock"
    assert ketrs.cv.plan_circuit(c16, cutoff=10).backend == "bosonic_mps"

    cat_c = (
        ketrs.cv.ModeCircuit(2)
        .set_input(0, ketrs.cv.ModeState.cat(2.0))
        .beam_splitter(0.7, 0.0, 0, 1)
    )
    assert ketrs.cv.plan_circuit(cat_c).backend == "gaussian_mixture"

    hom = (
        ketrs.cv.ModeCircuit(2)
        .set_input(0, ketrs.cv.ModeState.fock(1))
        .set_input(1, ketrs.cv.ModeState.fock(1))
        .beam_splitter(math.pi / 4.0, 0.0, 0, 1)
    )
    assert ketrs.cv.plan_circuit(hom).backend == "fixed_n"

    # GPU kernels when built with `--features gpu` and a Vulkan GPU is present
    if ketrs.gpu_device() is not None and hasattr(ketrs, "GpuFockState"):
        gf = ketrs.cv.GpuFockState.from_circuit(c, cutoff=10)
        assert gf.norm_sqr() == pytest.approx(fock.norm_sqr(), abs=1e-11)
        for m in range(3):
            assert gf.mean_photons(m) == pytest.approx(fock.mean_photons(m), abs=1e-11)
        assert np.allclose(gf.amplitudes(), fock.amplitudes(), atol=1e-11)

        rng = np.random.default_rng(7)
        mat = rng.normal(scale=0.3, size=(14, 14)) + 1j * rng.normal(
            scale=0.3, size=(14, 14)
        )
        p_cpu = ketrs.cv.permanent(mat)
        p_gpu = ketrs.cv.permanent_gpu(mat)
        assert abs(p_gpu - p_cpu) / max(abs(p_cpu), 1.0) < 1e-11


def test_hybrid_qubit_qumode_circuits():
    # Jaynes-Cummings Rabi oscillation: |1, 0⟩ -> cos(θ)|1, 0⟩ - i sin(θ)|0, 1⟩
    theta = 0.65
    c = ketrs.cv.HybridCircuit(1, 1).x(0).jaynes_cummings(theta, 0.0, 0, 0)
    st = ketrs.cv.HybridState.from_circuit(c, cutoff=12)
    assert st.probability(1, [0]) == pytest.approx(math.cos(theta) ** 2, abs=1e-12)
    assert st.probability(0, [1]) == pytest.approx(math.sin(theta) ** 2, abs=1e-12)
    assert st.mean_photons(0) == pytest.approx(math.sin(theta) ** 2, abs=1e-12)
    assert st.truncation_error == pytest.approx(0.0, abs=1e-12)

    # Cat state synthesis via H -> CD(α) -> H + postselect qubit
    r = 1.5
    ccat = ketrs.cv.HybridCircuit(1, 1).h(0).conditional_displace(r, 0.0, 0, 0).h(0)
    st_cat = ketrs.cv.HybridState.from_circuit(ccat, cutoff=32)
    p_even = st_cat.postselect_qubit(0, False)
    assert p_even == pytest.approx(0.5 * (1.0 + math.exp(-2.0 * r * r)), abs=1e-10)
    # Odd Fock components vanish in even cat
    assert st_cat.probability(0, [1]) < 1e-12
    assert st_cat.probability(0, [3]) < 1e-12

    # Dispersive parity check via conditional_rotation(π/2)
    st_cat.h(0).conditional_rotation(0.5 * math.pi, 0, 0).h(0)
    assert st_cat.qubit_prob_one(0) == pytest.approx(0.0, abs=1e-10)

    # SNAP + conditional SNAP + CBS + sampling
    ch = (
        ketrs.cv.HybridCircuit(2, 2)
        .set_mode_input(0, ketrs.cv.ModeState.fock(1))
        .h(0)
        .cx_qubit(0, 1)
        .snap([0.0, 0.4, -0.2], 0)
        .conditional_snap([0.0, 0.25], 0, 0)
        .conditional_beam_splitter(math.pi / 4.0, 0.0, 0, 0, 1)
    )
    sth = ketrs.cv.HybridState.from_circuit(ch, cutoff=6)
    assert sth.norm_sqr() == pytest.approx(1.0, abs=1e-12)
    assert sth.probability(0b00, [1, 0]) == pytest.approx(0.25, abs=1e-12)
    assert sth.probability(0b11, [0, 1]) == pytest.approx(0.25, abs=1e-12)

    ch.measure_qubit(0)
    ch.measure_photons(0)
    samples = ketrs.cv.HybridState.sample_circuit(ch, cutoff=6, shots=300, seed=11)
    assert samples.shape == (300, 2)
    assert abs(samples[:, 0].mean() - 0.5) < 0.09
    assert abs(samples[:, 1].mean() - 0.5) < 0.09

    # Imperative HybridState parity with HybridCircuit gates
    st_imp = (
        ketrs.cv.HybridState(1, 2, cutoff=6)
        .h(0)
        .s(0)
        .t(0)
        .p(0.2, 0)
        .sdg(0)
        .tdg(0)
        .quadratic_phase(0.15, 0)
        .cubic_phase(0.05, 0)
        .two_mode_squeeze(0.2, 0.1, 0, 1)
        .cx_mode(0.1, 0, 1)
        .cz_mode(-0.1, 0, 1)
        .cross_kerr(0.2, 0, 1)
        .passive([0, 1], np.eye(2, dtype=np.complex128))
    )
    assert st_imp.norm_sqr() > 0.99


def test_cv_validation_and_planner_edge_cases():
    # Planner routes mixed + non-Gaussian to fock_density_matrix
    th_kerr = (
        ketrs.cv.ModeCircuit(1)
        .set_input(0, ketrs.cv.ModeState.thermal(0.5))
        .kerr(0.2, 0)
    )
    assert ketrs.cv.plan_circuit(th_kerr).backend == "fock_density_matrix"

    # Non-finite bind / NaN passive / non-unitary boson_sample / asymmetric hafnian rejected
    c = ketrs.cv.ModeCircuit(2)
    p = c.parameter()
    c.rotation(p, 0)
    with pytest.raises(ValueError):
        c.bind([float("nan")])
    with pytest.raises(ValueError):
        ketrs.cv.ModeCircuit(2).passive(
            [0, 1], np.full((2, 2), float("nan"), dtype=np.complex128)
        )
    with pytest.raises(ValueError):
        ketrs.cv.boson_sample(2.0 * np.eye(2, dtype=np.complex128), [1, 0], 10)
    with pytest.raises(ValueError):
        ketrs.cv.hafnian(np.array([[0.0, 1.0], [5.0, 0.0]], dtype=np.complex128))
    assert ketrs.cv.FixedNFockState.basis_dim(200, 200) == (1 << 64) - 1


def test_boson_sampler_lossy_distinguishable_and_postselection():
    s = math.sqrt(0.5)
    u = np.array([[s, -s], [s, s]], dtype=np.complex128)
    sampler = ketrs.cv.BosonSampler(u)
    assert sampler.n_modes == 2
    assert sampler.is_unitary
    assert sampler.max_transmission == pytest.approx(1.0, abs=1e-12)

    # Distinguishable photons on 50:50 BS with [1, 1] break HOM: P(1, 1) = 0.5
    dist = sampler.sample([1, 1], 4000, seed=7, distinguishable=True)
    assert dist.shape == (4000, 2)
    p11 = np.mean((dist[:, 0] == 1) & (dist[:, 1] == 1))
    assert abs(p11 - 0.5) < 0.03

    # Lossy sub-unitary + detector efficiency + min_photons postselection
    u_lossy = math.sqrt(0.7) * u
    lossy_sampler = ketrs.cv.BosonSampler(u_lossy)
    assert not lossy_sampler.is_unitary
    assert lossy_sampler.max_transmission == pytest.approx(0.7, abs=1e-9)

    ps = ketrs.cv.boson_sample(
        u_lossy,
        [2, 2],
        500,
        seed=11,
        input_loss=0.1,
        detector_efficiency=0.9,
        min_photons=3,
    )
    assert ps.shape == (500, 2)
    assert np.all(ps.sum(axis=1) >= 3)

    # Impossible min_photons raises ValueError
    with pytest.raises(ValueError):
        lossy_sampler.sample([1, 1], 10, input_loss=1.0, min_photons=1)
    with pytest.raises(ValueError):
        lossy_sampler.sample([1, 1], 10, min_photons=3)


def test_tbi_builders_pseudo_pnr_and_banded_gbs():
    # Single-loop and multi-loop TBI builders + automatic causal scheduling
    n_modes = 8
    loops = [1, 2]
    thetas = [0.65] * ((n_modes - 1) + (n_modes - 2))
    circ = ketrs.cv.time_bin_interferometer(
        n_modes,
        loops,
        thetas,
        loop_phases=[0.1, -0.2],
        bs_loss=0.05,
        input_loss=0.05,
        detector_efficiency=0.95,
        input_state=[1, 1, 0, 1, 0, 1, 0, 0],
        measure="photons",
    )
    assert ketrs.cv.WindowSampler.max_window_width(circ) == 4
    win_shots = ketrs.cv.WindowSampler.sample(circ, cutoff=5, shots=400, seed=13)
    assert win_shots.shape == (400, n_modes)

    # Lossy transfer matrix matches BosonSampler directly
    u = ketrs.cv.time_bin_unitary(
        n_modes,
        loops,
        thetas,
        loop_phases=[0.1, -0.2],
        bs_loss=0.05,
        input_loss=0.05,
        detector_efficiency=0.95,
    )
    assert u.shape == (n_modes, n_modes)
    bs = ketrs.cv.BosonSampler(u)
    assert not bs.is_unitary
    bs_shots = bs.sample([1, 1, 0, 1, 0, 1, 0, 0], 400, seed=17)
    assert bs_shots.shape == (400, n_modes)
    assert abs(win_shots.sum(axis=1).mean() - bs_shots.sum(axis=1).mean()) < 0.25

    # pseudo_pnr accepts both uint arrays (BosonSampler/GBS) and float arrays (WindowSampler)
    ppnr_u = ketrs.cv.pseudo_pnr(bs_shots, n_detectors=4, efficiency=0.8, seed=21)
    ppnr_f = ketrs.cv.pseudo_pnr(win_shots, n_detectors=4, efficiency=0.8, seed=21)
    assert ppnr_u.shape == (400, n_modes)
    assert ppnr_f.shape == (400, n_modes)
    assert int(ppnr_u.max()) <= 4

    # Analytic check: n=4 photons, k=4 detectors, eta=0.75 -> mean = 4 * (1 - (1 - 0.75/4)^4)
    fixed_in = np.full((10_000, 1), 4, dtype=np.int64)
    clicks = ketrs.cv.pseudo_pnr(fixed_in, n_detectors=4, efficiency=0.75, seed=31)
    want_mean = 4.0 * (1.0 - (1.0 - 0.75 / 4.0) ** 4)
    assert abs(float(clicks.mean()) - want_mean) < 0.04

    # Local Gaussian TBI with non-uniform squeezing -> planner flags window_width=2
    sq = [
        ketrs.cv.ModeState.squeezed(0.25 + 0.05 * (i % 4), 0.3 if i % 2 else 0.0)
        for i in range(12)
    ]
    gbs_meas = ketrs.cv.time_bin_interferometer(
        12, [1], [0.5] * 11, input_state=sq, measure="photons"
    )
    plan = ketrs.cv.plan_circuit(gbs_meas, sampling=True)
    assert plan.backend == "gbs_sampler"
    assert plan.window_width == 2

    gbs_circ = ketrs.cv.time_bin_interferometer(
        12, [1], [0.5] * 11, input_state=sq, measure=None
    )
    gst = ketrs.cv.GaussianState.from_circuit(gbs_circ)
    gbs_samples = ketrs.cv.sample_gbs_pnr(gst, shots=300, max_photons=10, seed=41)
    assert gbs_samples.shape == (300, 12)

    # Validation edge cases: bool inputs and overflowing float counts rejected cleanly
    with pytest.raises(ValueError):
        ketrs.cv.pseudo_pnr(np.array([[1e300]], dtype=np.float64), n_detectors=4)
    with pytest.raises(ValueError):
        ketrs.cv.pseudo_pnr(np.array([[True, False]]), n_detectors=4)
    with pytest.raises(ValueError):
        ketrs.cv.time_bin_interferometer(2, [1], [0.5], input_state=[True, False])


def test_cv_unified_api_auto_cutoff_and_run_cv():
    # Instance run() returns None on measurement-free circuits and ndarray on measured ones
    c_u = (
        ketrs.cv.ModeCircuit(2)
        .displace(0.5, 0.0, 0)
        .beam_splitter(math.pi / 4, 0.0, 0, 1)
    )
    g = ketrs.cv.GaussianState(2)
    assert g.run(c_u) is None
    assert g.mean_photons(0) == pytest.approx(0.125, abs=1e-12)

    f = ketrs.cv.FockState(2, cutoff=10)
    assert f.run(c_u) is None
    assert f.mean_photons(0) == pytest.approx(0.125, abs=1e-8)

    bm = ketrs.cv.BosonicMps(2, cutoff=10)
    assert bm.run(c_u) is None
    assert len(bm.bond_dimensions) == 1

    fdm = ketrs.cv.FockDensityMatrix(2, cutoff=10)
    assert fdm.run(c_u) is None
    assert fdm.to_matrix().shape == (100, 100)

    gm = ketrs.cv.GaussianMixture(2)
    assert gm.run(c_u) is None
    assert gm.mean_photons(0) == pytest.approx(0.125, abs=1e-10)

    c_m = ketrs.cv.ModeCircuit(2).displace(0.5, 0.0, 0)
    c_m.measure_x(0)
    g2 = ketrs.cv.GaussianState(2, seed=7)
    res = g2.run(c_m)
    assert res is not None and res.shape == (1,)

    # Optional auto-estimated cutoff across FockState, BosonicMps, FockDensityMatrix
    c_kerr = (
        ketrs.cv.ModeCircuit(2)
        .displace(0.8, 0.0, 0)
        .kerr(0.2, 0)
        .beam_splitter(0.4, 0.0, 0, 1)
    )
    f_auto = ketrs.cv.FockState.from_circuit(c_kerr)
    bm_auto = ketrs.cv.BosonicMps.from_circuit(c_kerr)
    dm_auto = ketrs.cv.FockDensityMatrix.from_circuit(c_kerr)
    assert f_auto.mean_photons(0) == pytest.approx(bm_auto.mean_photons(0), abs=1e-8)
    assert f_auto.mean_photons(0) == pytest.approx(dm_auto.mean_photons(0), abs=1e-8)

    # Executable CvPlan + zero-config run_cv / sample_cv
    st_g = ketrs.cv.run_cv(c_u)
    assert isinstance(st_g, ketrs.cv.GaussianState)
    st_f = ketrs.cv.run_cv(c_kerr)
    assert isinstance(st_f, ketrs.cv.FockState)
    plan = ketrs.cv.plan_circuit(c_kerr, prefer_backend="bosonic_mps")
    st_bm = plan.run(c_kerr)
    assert isinstance(st_bm, ketrs.cv.BosonicMps)
    assert st_bm.mean_photons(0) == pytest.approx(st_f.mean_photons(0), abs=1e-8)

    # sample_cv works end-to-end including GBS & BosonSampler & unified (circuit, shots) order
    c_gbs = (
        ketrs.cv.ModeCircuit(2)
        .squeeze(0.4, 0.0, 0)
        .beam_splitter(math.pi / 4, 0.0, 0, 1)
    )
    c_gbs.measure_photons(0)
    c_gbs.measure_photons(1)
    s_gbs = ketrs.cv.sample_cv(c_gbs, 200, seed=19)
    assert s_gbs.shape == (200, 2)

    c_hom = (
        ketrs.cv.ModeCircuit(2)
        .set_input(0, ketrs.cv.ModeState.fock(1))
        .set_input(1, ketrs.cv.ModeState.fock(1))
        .beam_splitter(math.pi / 4, 0.0, 0, 1)
    )
    c_hom.measure_photons(0)
    c_hom.measure_photons(1)
    s_hom = ketrs.cv.sample_cv(c_hom, 100, prefer_backend="boson_sampler", seed=23)
    assert s_hom.shape == (100, 2)
    # Hong-Ou-Mandel: no (1, 1) coincidences
    assert np.all((s_hom[:, 0] != 1) | (s_hom[:, 1] != 1))

    # Unified positional (circuit, shots) on FockState / WindowSampler
    s_fock = ketrs.cv.FockState.sample_circuit(c_hom, 50, seed=5)
    assert s_fock.shape == (50, 2)
    s_win = ketrs.cv.WindowSampler.sample(c_hom, 50, seed=5)
    assert s_win.shape == (50, 2)


def test_hybrid_parameters_feedforward_noise_and_bridges():
    # Parametric HybridCircuit + bind + auto-cutoff
    hc = ketrs.cv.HybridCircuit(1, 1)
    theta = hc.parameter()
    hc.x(0).jaynes_cummings(theta, 0.0, 0, 0)
    assert hc.n_parameters == 1
    bound = hc.bind([0.6])
    st = ketrs.cv.HybridState.from_circuit(bound)
    assert st.probability(0, [1]) == pytest.approx(math.sin(0.6) ** 2, abs=1e-12)

    # Instance run() on HybridState
    st2 = ketrs.cv.HybridState(1, 1, cutoff=8)
    assert st2.run(bound) is None
    assert st2.probability(0, [1]) == pytest.approx(math.sin(0.6) ** 2, abs=1e-12)

    # Feed-forward from qubit measurement into qumode displacement
    ff = ketrs.cv.HybridCircuit(1, 1)
    ff.x(0)
    m_q = ff.measure_qubit(0)
    ff.displace(1.0 * m_q, 0.0, 0)
    ff.measure_photons(0)
    _, res = ketrs.cv.HybridState.run_trajectory(ff, seed=42)
    assert res[0] == 1.0
    samples = ketrs.cv.HybridState.sample_circuit(ff, 400, seed=42)
    assert samples.shape == (400, 2)
    assert np.all(samples[:, 0] == 1.0)
    assert abs(samples[:, 1].mean() - 1.0) < 0.2

    # Noise channels on HybridCircuit (100% loss + 100% qubit bit-flip)
    noisy = ketrs.cv.HybridCircuit(1, 1)
    noisy.set_mode_input(0, ketrs.cv.ModeState.fock(1))
    noisy.apply_channel(ketrs.cv.CvChannel.loss(0.0), 0)
    noisy.apply_qubit_channel(ketrs.Channel.bit_flip(1.0), [0])
    noisy.measure_qubit(0)
    noisy.measure_photons(0)
    assert not noisy.is_unitary
    ns = ketrs.cv.HybridState.sample_circuit(noisy, 20, seed=7)
    assert np.all(ns[:, 0] == 1.0)
    assert np.all(ns[:, 1] == 0.0)

    # Bridge: HybridState -> unified mixed-dimension Statevector
    sv = st.to_statevector()
    assert sv.dims == [2, st.cutoff]
    np.testing.assert_allclose(sv.amplitudes(), st.amplitudes(), atol=1e-15)

    # Bridge: BosonicMps <-> unified MPS
    mc = (
        ketrs.cv.ModeCircuit(3)
        .displace(0.5, 0.0, 0)
        .beam_splitter(0.4, 0.0, 0, 1)
        .kerr(0.2, 1)
    )
    bm = ketrs.cv.BosonicMps.from_circuit(mc, cutoff=8)
    mps = bm.to_mps()
    assert mps.dims == [8, 8, 8]
    assert mps.amplitude([1, 0, 0]) == pytest.approx(bm.amplitude([1, 0, 0]), abs=1e-12)
    bm_back = ketrs.cv.BosonicMps.from_mps(mps)
    assert bm_back.amplitude([1, 0, 0]) == pytest.approx(
        bm.amplitude([1, 0, 0]), abs=1e-12
    )


def test_cv_auto_cutoff_tolerance_warnings_and_planner_edge_cases():
    import warnings

    # FockState does not expose BosonicMps-only bridge methods
    assert not hasattr(ketrs.cv.FockState, "to_mps")
    assert not hasattr(ketrs.cv.FockState, "from_mps")

    # Squeezed state auto-cutoff hits 1e-6 accuracy without warning
    for r in (1.0, 1.5):
        c = ketrs.cv.ModeCircuit(1).squeeze(r, 0.0, 0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            st = ketrs.cv.FockState.from_circuit(c)
        assert st.truncation_error <= 1e-6
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # Extreme squeezing capped at MAX_AUTO_CUTOFF emits RuntimeWarning when auto-estimated
    extreme = ketrs.cv.ModeCircuit(1).squeeze(3.0, 0.0, 0)
    with pytest.warns(RuntimeWarning, match="auto-estimated cutoff"):
        ketrs.cv.FockState.from_circuit(extreme)

    # Unbound parametric CvPlan defers cutoff until run(bound) and honours tolerance
    pc = ketrs.cv.ModeCircuit(1)
    p = pc.parameter()
    pc.displace(p, 0.0, 0).kerr(0.1, 0)
    plan = ketrs.cv.plan_circuit(pc, tolerance=1e-6)
    assert plan.backend == "fock"
    assert plan.cutoff is None
    assert plan.tolerance == pytest.approx(1e-6)
    st_bound = plan.run(pc.bind([3.0]))
    assert isinstance(st_bound, ketrs.cv.FockState)
    assert st_bound.truncation_error <= 1e-6

    # Repeated terminal measurement on the same mode emits 0.0 on the second column
    rep = ketrs.cv.ModeCircuit(2).squeeze(1.0, 0.0, 0)
    rep.measure_photons(0)
    rep.measure_photons(0)
    samples = ketrs.cv.sample_cv(rep, 64, seed=42)
    assert samples.shape == (64, 2)
    assert np.any(samples[:, 0] > 0.0)
    assert np.all(samples[:, 1] == 0.0)
