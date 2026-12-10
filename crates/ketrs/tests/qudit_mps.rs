//! Integration tests for mixed-dimension `QuditMps` and `QuditMpo`.

use faer::Mat;
use ketrs::{
    Circuit, Complex64 as C64, LocalChain, Mps, MpsOptions, QuditDmrgOptions, QuditMpo,
    QuditMpoDenseSite, QuditMps, QuditStatevector, QuditTdvpOptions, QuditTdvpStepOptions,
    Statevector,
};

fn zero_mat(d: usize) -> Vec<C64> {
    vec![C64::new(0.0, 0.0); d * d]
}

fn spin_x(d: usize) -> Vec<C64> {
    let mut m = zero_mat(d);
    let s = (d as f64 - 1.0) / 2.0;
    for k in 0..d - 1 {
        let m_val = s - (k as f64 + 1.0);
        let c = 0.5 * (s * (s + 1.0) - m_val * (m_val + 1.0)).sqrt();
        m[k * d + (k + 1)] = C64::new(c, 0.0);
        m[(k + 1) * d + k] = C64::new(c, 0.0);
    }
    m
}

fn spin_y(d: usize) -> Vec<C64> {
    let mut m = zero_mat(d);
    let s = (d as f64 - 1.0) / 2.0;
    for k in 0..d - 1 {
        let m_val = s - (k as f64 + 1.0);
        let c = 0.5 * (s * (s + 1.0) - m_val * (m_val + 1.0)).sqrt();
        m[k * d + (k + 1)] = C64::new(0.0, -c);
        m[(k + 1) * d + k] = C64::new(0.0, c);
    }
    m
}

fn spin_z(d: usize) -> Vec<C64> {
    let mut m = zero_mat(d);
    let s = (d as f64 - 1.0) / 2.0;
    for k in 0..d {
        m[k * d + k] = C64::new(s - k as f64, 0.0);
    }
    m
}

fn shift_sym(d: usize) -> Vec<C64> {
    // Symmetric cyclic shift (U + U^\dagger)/2, real and Hermitian for any d >= 2.
    let mut m = zero_mat(d);
    for k in 0..d {
        let next = (k + 1) % d;
        m[k * d + next] += C64::new(0.5, 0.0);
        m[next * d + k] += C64::new(0.5, 0.0);
    }
    m
}

fn exact_ground_state(dim: usize, h_mat: &[C64]) -> (f64, Vec<C64>) {
    let mat = Mat::<C64>::from_fn(dim, dim, |i, j| h_mat[i * dim + j]);
    let eig = mat
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("Hermitian EVD");
    let e0 = eig.S().column_vector()[0].re;
    let psi0 = (0..dim).map(|i| eig.U()[(i, 0)]).collect();
    (e0, psi0)
}

fn exact_expm_apply(dim: usize, h_mat: &[C64], psi0: &[C64], t: f64) -> Vec<C64> {
    let mat = Mat::<C64>::from_fn(dim, dim, |i, j| h_mat[i * dim + j]);
    let eig = mat
        .self_adjoint_eigen(faer::Side::Lower)
        .expect("Hermitian EVD");
    let u = eig.U();
    let s = eig.S().column_vector();
    // coeffs[k] = <u_k | psi0>
    let mut coeffs = vec![C64::new(0.0, 0.0); dim];
    for k in 0..dim {
        let mut acc = C64::new(0.0, 0.0);
        for i in 0..dim {
            acc += u[(i, k)].conj() * psi0[i];
        }
        coeffs[k] = acc * C64::cis(-s[k].re * t);
    }
    let mut out = vec![C64::new(0.0, 0.0); dim];
    for i in 0..dim {
        let mut acc = C64::new(0.0, 0.0);
        for k in 0..dim {
            acc += u[(i, k)] * coeffs[k];
        }
        out[i] = acc;
    }
    out
}

fn matvec(dim: usize, mat: &[C64], v: &[C64]) -> Vec<C64> {
    let mut out = vec![C64::new(0.0, 0.0); dim];
    for i in 0..dim {
        let mut acc = C64::new(0.0, 0.0);
        for j in 0..dim {
            acc += mat[i * dim + j] * v[j];
        }
        out[i] = acc;
    }
    out
}

fn vec_diff(a: &[C64], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn fidelity(a: &[C64], b: &[C64]) -> f64 {
    let ov: C64 = a.iter().zip(b).map(|(x, y)| x.conj() * y).sum();
    let na: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    let nb: f64 = b.iter().map(|x| x.norm_sqr()).sum();
    ov.norm_sqr() / (na * nb)
}

fn kron_dense(dims: &[usize], ops: &[(usize, Vec<C64>)]) -> Vec<C64> {
    let mut total = 1usize;
    let mut cur = vec![C64::new(1.0, 0.0)];
    for (site, &d) in dims.iter().enumerate().rev() {
        let op = ops.iter().find(|(s, _)| *s == site);
        let next_dim = total * d;
        let mut next = vec![C64::new(0.0, 0.0); next_dim * next_dim];
        for r0 in 0..total {
            for c0 in 0..total {
                let v = cur[r0 * total + c0];
                if v == C64::new(0.0, 0.0) {
                    continue;
                }
                match op {
                    Some((_, m)) => {
                        for p in 0..d {
                            for q in 0..d {
                                next[(r0 * d + p) * next_dim + (c0 * d + q)] += v * m[p * d + q];
                            }
                        }
                    }
                    None => {
                        for p in 0..d {
                            next[(r0 * d + p) * next_dim + (c0 * d + p)] += v;
                        }
                    }
                }
            }
        }
        cur = next;
        total = next_dim;
    }
    cur
}

fn build_mixed_real_hamiltonian(dims: &[usize]) -> QuditMpo {
    let n = dims.len();
    let mut one_site = Vec::new();
    for (i, &d) in dims.iter().enumerate() {
        let mut h = spin_z(d);
        let scale = 0.35 + 0.15 * i as f64;
        for v in &mut h {
            *v *= scale;
        }
        one_site.push((i, h));
    }
    let mut chains = Vec::new();
    for i in 0..n - 1 {
        chains.push(LocalChain {
            coeff: C64::new(0.6, 0.0),
            ops: vec![(i, spin_z(dims[i])), (i + 1, spin_z(dims[i + 1]))],
        });
        chains.push(LocalChain {
            coeff: C64::new(-0.45, 0.0),
            ops: vec![(i, spin_x(dims[i])), (i + 1, spin_x(dims[i + 1]))],
        });
    }
    // 3-site interaction.
    if n >= 3 {
        chains.push(LocalChain {
            coeff: C64::new(-0.3, 0.0),
            ops: vec![
                (0, shift_sym(dims[0])),
                (1, spin_x(dims[1])),
                (2, shift_sym(dims[2])),
            ],
        });
    }
    // 4-site plaquette-like interaction (tests GSE escaping product-state traps).
    if n >= 4 {
        chains.push(LocalChain {
            coeff: C64::new(-0.55, 0.0),
            ops: vec![
                (0, shift_sym(dims[0])),
                (1, shift_sym(dims[1])),
                (2, shift_sym(dims[2])),
                (3, shift_sym(dims[3])),
            ],
        });
    }
    if n >= 5 {
        // Non-contiguous 4-site term with a gap at site 2.
        chains.push(LocalChain {
            coeff: C64::new(-0.25, 0.0),
            ops: vec![
                (1, spin_x(dims[1])),
                (3, spin_z(dims[3])),
                (4, shift_sym(dims[4])),
            ],
        });
    }
    QuditMpo::from_local_terms(dims, &one_site, &chains, 1e-12, None).unwrap()
}

#[test]
fn mpo_from_local_terms_matches_exact_kronecker_and_balances_long_chain() {
    let dims = [2, 3, 4, 2];
    let one_site = vec![(0, spin_z(2)), (2, spin_x(4))];
    let chains = vec![
        LocalChain {
            coeff: C64::new(0.7, 0.0),
            ops: vec![(0, spin_x(2)), (1, spin_z(3))],
        },
        LocalChain {
            coeff: C64::new(-0.4, 0.0),
            ops: vec![(0, shift_sym(2)), (2, spin_z(4)), (3, shift_sym(2))],
        },
        LocalChain {
            coeff: C64::new(0.25, 0.0),
            ops: vec![(1, spin_y(3)), (3, spin_y(2))],
        },
    ];
    let mpo = QuditMpo::from_local_terms(&dims, &one_site, &chains, 1e-12, None).unwrap();
    assert_eq!(mpo.site_dims(), dims);
    assert_eq!(mpo.bond_dims().len(), dims.len() - 1);
    assert!(mpo.is_real()); // Y⊗Y has real matrix elements: (-i)*(-i) = -1, etc. Wait: each site Y has imaginary parts, so input is complex before compression, and after compression stays real or complex.

    let (dim, got) = mpo.to_dense_matrix().unwrap();
    assert_eq!(dim, 48);

    let mut want = vec![C64::new(0.0, 0.0); dim * dim];
    for (s, m) in &one_site {
        let k = kron_dense(&dims, &[(*s, m.clone())]);
        for (w, v) in want.iter_mut().zip(k) {
            *w += v;
        }
    }
    for ch in &chains {
        let k = kron_dense(&dims, &ch.ops);
        for (w, v) in want.iter_mut().zip(k) {
            *w += ch.coeff * v;
        }
    }
    let err = vec_diff(&got, &want);
    assert!(err < 1e-11, "MPO vs exact Kronecker error: {err}");

    // Test dense tensor round-trip.
    let dense_sites = mpo.to_dense_tensors();
    let mpo2 = QuditMpo::from_dense_tensors(dense_sites).unwrap();
    let (_, got2) = mpo2.to_dense_matrix().unwrap();
    assert!(vec_diff(&got, &got2) < 1e-13);

    // Long chain norm balancing (N = 30, d in [6, 9, 12]): no overflow, uniform site norms.
    let long_dims: Vec<usize> = (0..30).map(|i| [6, 9, 12][i % 3]).collect();
    let long_one: Vec<(usize, Vec<C64>)> = (0..30).map(|i| (i, spin_z(long_dims[i]))).collect();
    let long_chains: Vec<LocalChain> = (0..29)
        .map(|i| LocalChain {
            coeff: C64::new(0.5, 0.0),
            ops: vec![(i, spin_x(long_dims[i])), (i + 1, spin_x(long_dims[i + 1]))],
        })
        .collect();
    let long_mpo =
        QuditMpo::from_local_terms(&long_dims, &long_one, &long_chains, 1e-12, None).unwrap();
    assert!(long_mpo.is_real());
    let norms: Vec<f64> = long_mpo
        .to_real_tensors()
        .iter()
        .map(|t| t.data.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    let min_n = norms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_n = norms.iter().copied().fold(0.0f64, f64::max);
    assert!(min_n.is_finite() && max_n.is_finite() && min_n > 0.0);
    assert!(
        max_n / min_n < 1.0 + 1e-9,
        "site norms not balanced: min={min_n}, max={max_n}"
    );
}

#[test]
fn zip_up_apply_mpo_and_observables_and_sampling() {
    let dims = [3, 2, 4, 2];
    let mpo = build_mixed_real_hamiltonian(&dims);
    let (dim, h_mat) = mpo.to_dense_matrix().unwrap();

    // Real MPS + real MPO zip-up apply_mpo.
    let psi_real = QuditMps::random(&dims, 8, 42, true).unwrap();
    assert!(psi_real.is_real());
    let hpsi = psi_real.apply_mpo(&mpo, 64, 0.0).unwrap();
    assert!(hpsi.is_real());
    let got_vec = hpsi.to_statevector().unwrap();
    let want_vec = matvec(dim, &h_mat, &psi_real.to_statevector().unwrap());
    assert!(
        vec_diff(&got_vec, &want_vec) < 1e-11,
        "real zip-up error: {}",
        vec_diff(&got_vec, &want_vec)
    );

    // Complex MPS + complex MPO zip-up apply_mpo.
    let complex_mpo = QuditMpo::from_local_terms(
        &dims,
        &[(0, spin_z(3)), (2, spin_y(4))],
        &[LocalChain {
            coeff: C64::new(0.5, 0.25),
            ops: vec![(0, spin_x(3)), (1, spin_y(2)), (3, spin_z(2))],
        }],
        1e-12,
        None,
    )
    .unwrap();
    let (_, hc_mat) = complex_mpo.to_dense_matrix().unwrap();
    let psi_c = QuditMps::random(&dims, 8, 7, false).unwrap();
    let hcpsi = psi_c.apply_mpo(&complex_mpo, 64, 0.0).unwrap();
    let got_c = hcpsi.to_statevector().unwrap();
    let want_c = matvec(dim, &hc_mat, &psi_c.to_statevector().unwrap());
    assert!(vec_diff(&got_c, &want_c) < 1e-11);

    // Expectation value vs exact statevector.
    let sv = psi_real.to_statevector().unwrap();
    let hsv = matvec(dim, &h_mat, &sv);
    let exact_exp: C64 = sv.iter().zip(&hsv).map(|(a, b)| a.conj() * b).sum();
    let mps_exp = psi_real.expectation(&mpo).unwrap();
    assert!((mps_exp - exact_exp.re).abs() < 1e-12);

    // Local probabilities vs exact marginals.
    let probs = psi_c.local_probabilities();
    assert_eq!(probs.len(), dims.len());
    let svc = psi_c.to_statevector().unwrap();
    for (site, &d) in dims.iter().enumerate().rev() {
        let mut exact_p = vec![0.0; d];
        let stride: usize = dims[..site].iter().product();
        for (idx, amp) in svc.iter().enumerate() {
            let p = (idx / stride) % d;
            exact_p[p] += amp.norm_sqr();
        }
        for (g, w) in probs[site].iter().zip(&exact_p) {
            assert!((g - w).abs() < 1e-12, "site {site}: got {g} vs {w}");
        }
    }

    // Parallel Ferris-Vidal sampling marginals match local_probabilities.
    let n_shots = 25_000;
    let shots = psi_c.sample(n_shots, 12345).unwrap();
    assert_eq!(shots.len(), n_shots);
    // Determinism check.
    let shots2 = psi_c.sample(100, 12345).unwrap();
    assert_eq!(&shots[..100], &shots2[..]);
    for (site, &d) in dims.iter().enumerate().rev() {
        let mut counts = vec![0usize; d];
        for s in &shots {
            counts[s[site]] += 1;
        }
        for p in 0..d {
            let emp = counts[p] as f64 / n_shots as f64;
            let exact = probs[site][p];
            let sigma = (exact * (1.0 - exact) / n_shots as f64).sqrt().max(1e-4);
            assert!(
                (emp - exact).abs() < 5.0 * sigma + 1e-3,
                "site {site} state {p}: empirical {emp} vs exact {exact}"
            );
        }
    }

    // add_superposition & compress.
    let p0 = QuditMps::product_state(&dims, &[0, 1, 2, 0]).unwrap();
    let p1 = QuditMps::product_state(&dims, &[2, 0, 1, 1]).unwrap();
    let sup = p0
        .add_superposition(&p1, C64::new(3.0, 0.0), C64::new(4.0, 0.0), true)
        .unwrap();
    assert!(sup.is_real());
    assert!((sup.norm() - 1.0).abs() < 1e-13);
    assert!((sup.inner(&p0).unwrap().re - 0.6).abs() < 1e-13);
    assert!((sup.inner(&p1).unwrap().re - 0.8).abs() < 1e-13);
}

#[test]
fn dmrg_two_site_and_gse_one_site_match_ed_on_mixed_dims() {
    let dims = [2, 3, 4, 3, 2]; // total dim = 144
    let mpo = build_mixed_real_hamiltonian(&dims);
    let (dim, h_mat) = mpo.to_dense_matrix().unwrap();
    let (e_ed, psi_ed) = exact_ground_state(dim, &h_mat);

    // 1. 2-site DMRG from product state (automatic real f64 fast path).
    let mut mps_2s = QuditMps::product_state(&dims, &[0, 0, 0, 0, 0]).unwrap();
    let opts_2s = QuditDmrgOptions {
        max_bond: 32,
        cutoff: 1e-12,
        n_sweeps: 10,
        tol: 1e-12,
        gse_sweeps: Some(2),
        one_site: Some(false),
        krylov_dim: 12,
    };
    let res_2s = mps_2s.dmrg(&mpo, &opts_2s, None).unwrap();
    assert!(mps_2s.is_real());
    assert!(
        (res_2s.energy - e_ed).abs() < 1e-10,
        "2-site DMRG energy {} vs ED {}",
        res_2s.energy,
        e_ed
    );
    let fid_2s = fidelity(&mps_2s.to_statevector().unwrap(), &psi_ed);
    assert!(fid_2s > 1.0 - 1e-10, "2-site DMRG fidelity {fid_2s}");

    // 2. GSE-1-site DMRG from product state (automatic real f64 fast path).
    let mut mps_1s = QuditMps::product_state(&dims, &[0, 0, 0, 0, 0]).unwrap();
    let opts_1s = QuditDmrgOptions {
        max_bond: 32,
        cutoff: 1e-12,
        n_sweeps: 12,
        tol: 1e-12,
        gse_sweeps: Some(3),
        one_site: Some(true),
        krylov_dim: 12,
    };
    let res_1s = mps_1s.dmrg(&mpo, &opts_1s, None).unwrap();
    assert!(mps_1s.is_real());
    assert!(
        (res_1s.energy - e_ed).abs() < 1e-10,
        "GSE-1-site DMRG energy {} vs ED {}",
        res_1s.energy,
        e_ed
    );
    let fid_1s = fidelity(&mps_1s.to_statevector().unwrap(), &psi_ed);
    assert!(fid_1s > 1.0 - 1e-10, "GSE-1-site DMRG fidelity {fid_1s}");

    // 3. Complex Hermitian Hamiltonian (chiral Y terms) for both 2-site and GSE-1-site.
    let dims_c = [2, 3, 2, 3]; // dim = 36
    let mpo_c = QuditMpo::from_local_terms(
        &dims_c,
        &[
            (0, spin_z(2)),
            (1, spin_y(3)),
            (2, spin_x(2)),
            (3, spin_z(3)),
        ],
        &[
            LocalChain {
                coeff: C64::new(0.7, 0.0),
                ops: vec![(0, spin_x(2)), (1, spin_y(3))],
            },
            LocalChain {
                coeff: C64::new(-0.5, 0.0),
                ops: vec![(1, spin_z(3)), (2, spin_y(2)), (3, spin_x(3))],
            },
            LocalChain {
                coeff: C64::new(0.4, 0.0),
                ops: vec![
                    (0, shift_sym(2)),
                    (1, shift_sym(3)),
                    (2, shift_sym(2)),
                    (3, shift_sym(3)),
                ],
            },
        ],
        1e-12,
        None,
    )
    .unwrap();
    assert!(!mpo_c.is_real());
    let (dim_c, hc_mat) = mpo_c.to_dense_matrix().unwrap();
    let (ec_ed, _) = exact_ground_state(dim_c, &hc_mat);

    let mut mps_c1 = QuditMps::product_state(&dims_c, &[0, 0, 0, 0]).unwrap();
    let res_c1 = mps_c1.dmrg(&mpo_c, &opts_1s, None).unwrap();
    assert!(
        (res_c1.energy - ec_ed).abs() < 1e-10,
        "complex GSE-1-site {} vs ED {}",
        res_c1.energy,
        ec_ed
    );

    let mut mps_c2 = QuditMps::product_state(&dims_c, &[0, 0, 0, 0]).unwrap();
    let res_c2 = mps_c2.dmrg(&mpo_c, &opts_2s, None).unwrap();
    assert!(
        (res_c2.energy - ec_ed).abs() < 1e-10,
        "complex 2-site {} vs ED {}",
        res_c2.energy,
        ec_ed
    );
}

#[test]
fn dmrg_gse_escapes_pure_four_site_product_state_trap() {
    // Pure 4-site plaquette flip + diagonal energy: plain 2-site DMRG without GSE
    // cannot mix |0000> with |1111> on any 2-site cut, whereas GSE-1-site escapes immediately!
    let dims = [2, 3, 2, 3];
    let flip = |d: usize| {
        let mut m = zero_mat(d);
        m[1] = C64::new(1.0, 0.0);
        m[d] = C64::new(1.0, 0.0);
        m
    };
    let mpo = QuditMpo::from_local_terms(
        &dims,
        &[(0, spin_z(2)), (3, spin_z(3))],
        &[LocalChain {
            coeff: C64::new(-1.2, 0.0),
            ops: vec![(0, flip(2)), (1, flip(3)), (2, flip(2)), (3, flip(3))],
        }],
        1e-12,
        None,
    )
    .unwrap();
    let (dim, h_mat) = mpo.to_dense_matrix().unwrap();
    let (e_ed, _) = exact_ground_state(dim, &h_mat);

    // Check enrich_krylov preserves state while enlarging bonds.
    let mut psi = QuditMps::product_state(&dims, &[0, 0, 0, 0]).unwrap();
    let before = psi.to_statevector().unwrap();
    psi.enrich_krylov(&mpo, 1e-5, 16).unwrap();
    let after = psi.to_statevector().unwrap();
    assert!(vec_diff(&before, &after) < 1e-12);
    assert!(psi.bond_dims().iter().all(|&b| b >= 2));

    // GSE-1-site DMRG converges to ED ground state of the connected sector.
    // Note: starting from |0,0,0,0>, the flip connects |0,0,0,0> <-> |1,1,1,1>,
    // whose exact lowest energy is E = (0.5 + 1.0 + (-0.5 + 0.0))/2 - sqrt(...)
    // Actually |0,0,0,0> has E_diag = 0.5 + 1.0 = 1.5, |1,1,1,1> has E_diag = -0.5 + 0.0 = -0.5.
    // Lowest eigenvalue in {|0000>, |1111>} is 0.5 - sqrt(1^2 + 1.2^2).
    let expected_sector_e = 0.5 - (1.0f64 + 1.2 * 1.2).sqrt();
    let mut psi_gse = QuditMps::product_state(&dims, &[0, 0, 0, 0]).unwrap();
    let opts = QuditDmrgOptions {
        max_bond: 16,
        cutoff: 1e-12,
        n_sweeps: 6,
        tol: 1e-12,
        gse_sweeps: Some(2),
        one_site: Some(true),
        krylov_dim: 12,
    };
    let res = psi_gse.dmrg(&mpo, &opts, None).unwrap();
    assert!(
        (res.energy - expected_sector_e).abs() < 1e-12,
        "GSE-1-site got {} vs exact sector {} (global ED {})",
        res.energy,
        expected_sector_e,
        e_ed
    );
}

#[test]
fn tdvp_two_site_and_gse_one_site_and_ramp_match_exact_expm() {
    let dims = [2, 3, 2, 3]; // dim = 36
    let mpo = build_mixed_real_hamiltonian(&dims);
    let (dim, h_mat) = mpo.to_dense_matrix().unwrap();

    let psi0 = QuditMps::product_state(&dims, &[0, 1, 0, 2]).unwrap();
    let sv0 = psi0.to_statevector().unwrap();
    let e0 = psi0.expectation(&mpo).unwrap();
    let t_max = 0.4;
    let exact_sv = exact_expm_apply(dim, &h_mat, &sv0, t_max);

    // 1. 2-site TDVP (with GSE so the 4-site term acts from step 0!).
    let opts_2s = QuditTdvpOptions {
        max_bond: 36,
        cutoff: 0.0,
        gse_steps: Some(3),
        gse_eps: 1e-5,
        krylov_dim: 14,
        one_site: Some(false),
    };
    let mut psi_2s_coarse = psi0.clone();
    psi_2s_coarse.tdvp(&mpo, t_max, 20, &opts_2s).unwrap();
    let err_2s_coarse = vec_diff(&psi_2s_coarse.to_statevector().unwrap(), &exact_sv);
    assert!(
        err_2s_coarse < 1e-6,
        "2-site TDVP (dt=0.02) error vs expm: {err_2s_coarse}"
    );
    assert!((psi_2s_coarse.norm() - 1.0).abs() < 1e-12);
    assert!((psi_2s_coarse.expectation(&mpo).unwrap() - e0).abs() < 1e-12);

    let mut psi_2s_fine = psi0.clone();
    psi_2s_fine.tdvp(&mpo, t_max, 40, &opts_2s).unwrap();
    let err_2s_fine = vec_diff(&psi_2s_fine.to_statevector().unwrap(), &exact_sv);
    assert!(
        err_2s_fine < err_2s_coarse / 3.0 || err_2s_fine < 1e-11,
        "2-site TDVP should converge O(dt^2) or hit machine precision: coarse={err_2s_coarse}, fine={err_2s_fine}"
    );

    // 2. GSE-1-site TDVP (exact H_0 backward bond evolution).
    let opts_1s = QuditTdvpOptions {
        max_bond: 36,
        cutoff: 0.0,
        gse_steps: Some(4),
        gse_eps: 1e-5,
        krylov_dim: 14,
        one_site: Some(true),
    };
    let mut psi_1s_coarse = psi0.clone();
    psi_1s_coarse.tdvp(&mpo, t_max, 20, &opts_1s).unwrap();
    let err_1s_coarse = vec_diff(&psi_1s_coarse.to_statevector().unwrap(), &exact_sv);
    assert!(
        err_1s_coarse < 1e-5,
        "GSE-1-site TDVP (dt=0.02) error vs expm: {err_1s_coarse}"
    );
    assert!((psi_1s_coarse.norm() - 1.0).abs() < 1e-12);
    assert!((psi_1s_coarse.expectation(&mpo).unwrap() - e0).abs() < 1e-12);

    let mut psi_1s_fine = psi0.clone();
    psi_1s_fine.tdvp(&mpo, t_max, 40, &opts_1s).unwrap();
    let err_1s_fine = vec_diff(&psi_1s_fine.to_statevector().unwrap(), &exact_sv);
    assert!(
        err_1s_fine < err_1s_coarse / 3.0 || err_1s_fine < 1e-11,
        "GSE-1-site TDVP should converge O(dt^2) or hit machine precision: coarse={err_1s_coarse}, fine={err_1s_fine}"
    );

    // 3. Time-dependent ramp H(t) = (1 - s) H_A + s H_B via tdvp_step.
    let mpo_a = QuditMpo::from_local_terms(
        &dims,
        &[
            (0, spin_z(2)),
            (1, spin_z(3)),
            (2, spin_z(2)),
            (3, spin_z(3)),
        ],
        &[],
        1e-12,
        None,
    )
    .unwrap();
    let (_, ha_mat) = mpo_a.to_dense_matrix().unwrap();
    let (_, hb_mat) = mpo.to_dense_matrix().unwrap();

    let n_steps = 16;
    let dt = 0.025;
    let mut exact_ramp = sv0.clone();
    let mut psi_ramp_2s = psi0.clone();
    let mut psi_ramp_1s = psi0.clone();
    let step_2s = QuditTdvpStepOptions {
        max_bond: 36,
        cutoff: 1e-14,
        krylov_dim: 14,
        one_site: Some(false),
        auto_gse: Some(false),
    };
    let step_1s = QuditTdvpStepOptions {
        max_bond: 36,
        cutoff: 1e-14,
        krylov_dim: 14,
        one_site: Some(true),
        auto_gse: Some(false),
    };
    for step in 0..n_steps {
        let s = (step as f64 + 0.5) / n_steps as f64;
        // Build H(s) = (1 - s) H_A + s H_B as a QuditMpo.
        let one_site_s: Vec<(usize, Vec<C64>)> = (0..4)
            .map(|i| {
                let d = dims[i];
                let mut h = spin_z(d);
                let scale = (1.0 - s) + s * (0.35 + 0.15 * i as f64);
                for v in &mut h {
                    *v *= scale;
                }
                (i, h)
            })
            .collect();
        let mut chains_s = Vec::new();
        for i in 0..3 {
            chains_s.push(LocalChain {
                coeff: C64::new(s * 0.6, 0.0),
                ops: vec![(i, spin_z(dims[i])), (i + 1, spin_z(dims[i + 1]))],
            });
            chains_s.push(LocalChain {
                coeff: C64::new(-s * 0.45, 0.0),
                ops: vec![(i, spin_x(dims[i])), (i + 1, spin_x(dims[i + 1]))],
            });
        }
        chains_s.push(LocalChain {
            coeff: C64::new(-s * 0.3, 0.0),
            ops: vec![(0, shift_sym(2)), (1, spin_x(3)), (2, shift_sym(2))],
        });
        chains_s.push(LocalChain {
            coeff: C64::new(-s * 0.55, 0.0),
            ops: vec![
                (0, shift_sym(2)),
                (1, shift_sym(3)),
                (2, shift_sym(2)),
                (3, shift_sym(3)),
            ],
        });
        let mpo_s = QuditMpo::from_local_terms(&dims, &one_site_s, &chains_s, 1e-12, None).unwrap();

        // Exact midpoint step.
        let h_s: Vec<C64> = ha_mat
            .iter()
            .zip(&hb_mat)
            .map(|(&a, &b)| a * (1.0 - s) + b * s)
            .collect();
        exact_ramp = exact_expm_apply(dim, &h_s, &exact_ramp, dt);

        if step < 4 {
            psi_ramp_2s.enrich_krylov(&mpo_s, 1e-5, 36).unwrap();
            psi_ramp_1s.enrich_krylov(&mpo_s, 1e-5, 36).unwrap();
        }
        psi_ramp_2s.tdvp_step(&mpo_s, dt, &step_2s).unwrap();
        psi_ramp_1s.tdvp_step(&mpo_s, dt, &step_1s).unwrap();
    }
    let err_r2 = vec_diff(&psi_ramp_2s.to_statevector().unwrap(), &exact_ramp);
    let err_r1 = vec_diff(&psi_ramp_1s.to_statevector().unwrap(), &exact_ramp);
    assert!(err_r2 < 1e-5, "2-site ramp error: {err_r2}");
    assert!(err_r1 < 1e-4, "1-site ramp error: {err_r1}");
}

#[test]
fn single_site_and_dense_tensor_edge_cases() {
    // N = 1 qudit with d = 5.
    let d = 5;
    let h0 = spin_x(d);
    let mpo = QuditMpo::from_dense_tensors(vec![QuditMpoDenseSite {
        left: 1,
        right: 1,
        phys: d,
        data: h0.clone(),
    }])
    .unwrap();
    let (e_ed, _) = exact_ground_state(d, &h0);

    let mut mps = QuditMps::product_state(&[d], &[0]).unwrap();
    let res = mps.dmrg(&mpo, &QuditDmrgOptions::default(), None).unwrap();
    assert!((res.energy - e_ed).abs() < 1e-12);

    let sv0 = mps.to_statevector().unwrap();
    let exact_sv = exact_expm_apply(d, &h0, &sv0, 0.3);
    mps.tdvp_step(&mpo, 0.3, &QuditTdvpStepOptions::default())
        .unwrap();
    assert!(vec_diff(&mps.to_statevector().unwrap(), &exact_sv) < 1e-12);
}

#[test]
fn write_one_circuit_run_on_statevector_and_mps_with_zero_tuning() {
    let dims = [2, 3, 4, 2, 3]; // mixed dims, total dim = 144
    let mpo = build_mixed_real_hamiltonian(&dims);

    // Write ONE unified Circuit using standard gates, non-adjacent mixed-dim
    // 2-site gates (both a < b and a > b), and continuous-time MPO evolution.
    let mut circ = Circuit::from_dims(dims.to_vec()).unwrap();
    circ.set_basis(&[0, 1, 2, 0, 1]).unwrap();
    circ.h(0)
        .ry(0.7, 1)
        .rx(0.4, 2)
        .rz(-0.5, 3)
        .dft(4)
        .cshift(0, 2, 1) // non-adjacent, a < b, across d=3
        .cp(0.6, 4, 1) // non-adjacent, a > b, across d=2,4
        .cz(1, 3)
        .swap(0, 3) // equal dims (d=2) non-adjacent swap
        .evolve(mpo.clone(), 0.2, None)
        .unwrap();

    // Run on exact QuditStatevector and on QuditMps with default settings.
    let sv = QuditStatevector::from_circuit(&circ).unwrap();
    let mps = QuditMps::from_circuit(&circ, 64, 1e-12).unwrap();

    let err = vec_diff(&sv.amplitudes(), &mps.to_statevector().unwrap());
    assert!(err < 1e-6, "unified Circuit SV vs MPS mismatch: {err}");
    assert!((sv.expectation(&mpo).unwrap() - mps.expectation(&mpo).unwrap()).abs() < 1e-7);

    // Local probabilities match across both engines.
    let p_sv = sv.local_probabilities();
    let p_mps = mps.local_probabilities();
    for (a, b) in p_sv.iter().zip(&p_mps) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-7);
        }
    }

    // Circuit inverse returns to |0, …, 0⟩.
    let mut rt = circ.clone();
    rt.extend(&circ.inverse()).unwrap();
    let sv_rt = QuditStatevector::from_circuit(&rt).unwrap();
    let sv_zero = QuditStatevector::product_state(&dims, &[0; 5]).unwrap();
    assert!(vec_diff(&sv_rt.amplitudes(), &sv_zero.amplitudes()) < 1e-10);

    // Zero-config ground state: QuditStatevector::ground_state vs QuditMps::dmrg(default).
    let (e_sv, gs_sv) = QuditStatevector::ground_state(&mpo, 1e-12, 500, 0).unwrap();
    assert!(gs_sv.is_real());
    let mut gs_mps = QuditMps::product_state(&dims, &[0; 5]).unwrap();
    let res = gs_mps
        .dmrg(&mpo, &QuditDmrgOptions::default(), None)
        .unwrap();
    assert!(
        (res.energy - e_sv).abs() < 1e-8,
        "zero-config DMRG {} vs matrix-free SV ground_state {}",
        res.energy,
        e_sv
    );

    // High-d auto-selection (d > 4 automatically picks GSE-1-site in DMRG & TDVP).
    let high_dims = [5, 6, 5]; // dim = 150, max_d = 6 > 4 -> auto one_site = true!
    let high_mpo = build_mixed_real_hamiltonian(&high_dims);
    let (e_high_sv, _) = QuditStatevector::ground_state(&high_mpo, 1e-12, 500, 0).unwrap();
    let mut high_mps = QuditMps::product_state(&high_dims, &[0, 0, 0]).unwrap();
    let high_res = high_mps
        .dmrg(&high_mpo, &QuditDmrgOptions::default(), None)
        .unwrap();
    assert!(
        (high_res.energy - e_high_sv).abs() < 1e-8,
        "auto GSE-1-site high-d DMRG {} vs SV {}",
        high_res.energy,
        e_high_sv
    );

    // Zero-config tdvp_step ramp (no manual enrich_krylov call needed!).
    let mut sv_ev = QuditStatevector::product_state(&high_dims, &[1, 2, 0]).unwrap();
    let mut mps_ev = QuditMps::product_state(&high_dims, &[1, 2, 0]).unwrap();
    for _ in 0..16 {
        sv_ev.evolve(&high_mpo, 0.0125).unwrap();
        mps_ev
            .tdvp_step(&high_mpo, 0.0125, &QuditTdvpStepOptions::default())
            .unwrap();
    }
    let ramp_err = vec_diff(&sv_ev.amplitudes(), &mps_ev.to_statevector().unwrap());
    assert!(ramp_err < 1e-4, "auto-GSE tdvp_step error: {ramp_err}");
}

#[test]
fn unified_default_qubit_circuit_and_qudit_to_qubit_hardware_lowering() {
    // 1. Default Circuit::new(3) has dims = [2, 2, 2] and runs identically on
    //    Statevector, Mps, QuditStatevector, and QuditMps.
    let mut q_circ = Circuit::new(3);
    assert!(q_circ.is_qubit());
    assert_eq!(q_circ.dims(), &[2, 2, 2]);
    q_circ
        .h(0)
        .ry(0.7, 1)
        .cx(0, 2)
        .rzz(0.4, 1, 2)
        .ccx(0, 1, 2)
        .p(0.3, 1);

    let sv_std = Statevector::from_circuit(&q_circ);
    let mps_std = Mps::from_circuit(&q_circ, MpsOptions::default()).unwrap();
    let sv_q = QuditStatevector::from_circuit(&q_circ).unwrap();
    let mps_q = QuditMps::from_circuit(&q_circ, 16, 1e-12).unwrap();

    // QuditStatevector and Statevector share the exact same little-endian
    // mixed-radix ordering — zero bit reversal!
    let q_amps = sv_q.amplitudes();
    let m_amps = mps_q.to_statevector().unwrap();
    assert!(vec_diff(&q_amps, &m_amps) < 1e-12);
    assert!(vec_diff(sv_std.amplitudes(), &q_amps) < 1e-12);
    assert!(vec_diff(&mps_std.to_amplitudes(), &q_amps) < 1e-12);

    // 2. Mixed-dimension circuit [2, 3, 5] lowers to 1 + 2 + 3 = 6 qubits via
    //    to_qubit_circuit(), matching native QuditStatevector & QuditMps to 1e-11,
    //    keeping all padded states at 0, optimizing cleanly, and round-tripping
    //    through OpenQASM 3!
    let dims = [2, 3, 5];
    let mut mixed = Circuit::from_dims(dims.to_vec()).unwrap();
    assert!(!mixed.is_qubit());
    mixed.set_basis(&[1, 1, 2]).unwrap();
    mixed
        .h(0)
        .ry(0.6, 1) // 2-qubit Unitary2 path (d = 3)
        .rx(0.5, 2) // 3-qubit Givens path (d = 5)
        .p(0.4, 2)
        .cx(0, 1) // 3-qubit Givens path (2 x 3)
        .cz(1, 2) // 5-qubit Givens path (3 x 5)
        .cp(0.3, 0, 2); // 4-qubit Givens path (2 x 5)

    // Qubit-only engines reject mixed-dimension circuits with a helpful error.
    assert!(Statevector::try_from_circuit(&mixed).is_err());
    assert!(Mps::from_circuit(&mixed, MpsOptions::default()).is_err());
    assert!(mixed.to_qasm().is_err());

    let sv_native = QuditStatevector::from_circuit(&mixed).unwrap();
    let mps_native = QuditMps::from_circuit(&mixed, 32, 1e-12).unwrap();
    assert!(
        vec_diff(
            &sv_native.amplitudes(),
            &mps_native.to_statevector().unwrap()
        ) < 1e-12
    );

    let layout = mixed.qubit_layout();
    assert_eq!(layout, vec![vec![0], vec![1, 2], vec![3, 4, 5]]);

    let lowered = mixed.to_qubit_circuit().unwrap();
    assert!(lowered.is_qubit());
    assert_eq!(lowered.n_qubits(), 6);

    let sv_lowered = Statevector::from_circuit(&lowered);
    let sv_opt = Statevector::from_circuit(&lowered.optimize());
    let qasm_src = lowered.to_qasm().unwrap();
    let qasm_parsed = ketrs::qasm::parse(&qasm_src).unwrap();
    let sv_qasm = Statevector::from_circuit(&qasm_parsed);

    let native_amps = sv_native.amplitudes();
    let mut padded_weight = 0.0;
    for q_idx in 0..(1usize << 6) {
        let p0 = q_idx & 1;
        let p1 = (q_idx >> 1) & 3;
        let p2 = (q_idx >> 3) & 7;
        if p0 < dims[0] && p1 < dims[1] && p2 < dims[2] {
            let le = p0 + dims[0] * (p1 + dims[1] * p2);
            assert!(
                (sv_lowered.amplitudes()[q_idx] - native_amps[le]).norm() < 1e-11,
                "lowered mismatch at ({p0},{p1},{p2}): {:?} vs {:?}",
                sv_lowered.amplitudes()[q_idx],
                native_amps[le]
            );
            assert!((sv_opt.amplitudes()[q_idx] - native_amps[le]).norm() < 1e-11);
            assert!((sv_qasm.amplitudes()[q_idx] - native_amps[le]).norm() < 1e-11);
        } else {
            padded_weight += sv_lowered.amplitudes()[q_idx].norm_sqr();
        }
    }
    assert!(
        padded_weight < 1e-24,
        "leaked into padded subspace: {padded_weight}"
    );
}

#[test]
fn parametric_qudit_rotations_and_exact_adjoint_gradient() {
    let dims = [2, 3, 4];
    let mpo = build_mixed_real_hamiltonian(&dims);

    let mut circ = Circuit::from_dims(dims.to_vec()).unwrap();
    let params = circ.parameters(5);
    circ.h(0)
        .rx(params[0], 0)
        .ry(2.0 * params[1] + 0.1, 1)
        .rz(params[2], 2)
        .cx(0, 1)
        .p(params[3], 1)
        .cp(params[4], 1, 2)
        .rx(-params[0] + 0.2, 2); // reuse params[0] with affine scale!

    let values = [0.35, -0.4, 0.7, 0.25, -0.55];
    let zero = QuditStatevector::product_state(&dims, &[0, 0, 0]).unwrap();
    let (energy, grad) = zero.expectation_gradient(&circ, &values, &mpo).unwrap();

    // Check forward energy against bind + from_circuit.
    let bound = circ.bind(&values).unwrap();
    let sv_fwd = QuditStatevector::from_circuit(&bound).unwrap();
    assert!((energy - sv_fwd.expectation(&mpo).unwrap()).abs() < 1e-12);

    // Check every gradient component against central finite differences.
    let eps = 1e-6;
    for p in 0..values.len() {
        let mut vp = values;
        let mut vm = values;
        vp[p] += eps;
        vm[p] -= eps;
        let ep = QuditStatevector::from_circuit(&circ.bind(&vp).unwrap())
            .unwrap()
            .expectation(&mpo)
            .unwrap();
        let em = QuditStatevector::from_circuit(&circ.bind(&vm).unwrap())
            .unwrap()
            .expectation(&mpo)
            .unwrap();
        let fd = (ep - em) / (2.0 * eps);
        assert!(
            (grad[p] - fd).abs() < 1e-7,
            "param {p}: adjoint {} vs FD {}",
            grad[p],
            fd
        );
    }
}

#[test]
fn dynamic_qudit_measure_reset_and_if_test_trajectories() {
    // Prepare site 0 (d=3) in uniform superposition (|0⟩ + |1⟩ + |2⟩)/√3 via DFT,
    // measure site 0 into clbit 0, and if outcome == 2 flip site 1 (d=2) to |1⟩,
    // then reset site 0 to |0⟩ and measure site 1 into clbit 1 and site 0 into clbit 2.
    let mut circ = Circuit::from_dims_with_clbits(vec![3, 2], 3).unwrap();
    circ.dft(0).measure(0, 0);
    let mut then_branch = Circuit::from_dims_with_clbits(vec![3, 2], 3).unwrap();
    then_branch.x(1);
    circ.if_test(
        ketrs::Condition {
            clbits: vec![0],
            value: 2,
        },
        then_branch,
        None,
    )
    .reset(0)
    .measure(1, 1)
    .measure(0, 2);

    let sv0 = QuditStatevector::product_state(&[3, 2], &[0, 0]).unwrap();
    let mps0 = QuditMps::product_state(&[3, 2], &[0, 0]).unwrap();

    let shots_sv = sv0.sample_circuit(&circ, 3000, 42).unwrap();
    let shots_mps = mps0.sample_circuit(&circ, 3000, 42).unwrap();

    for shots in [&shots_sv, &shots_mps] {
        let mut counts = [0usize; 3];
        for row in shots {
            let m0 = row[0] as usize;
            let m1 = row[1];
            let m0_after_reset = row[2];
            assert!(m0 < 3);
            assert_eq!(m0_after_reset, 0, "reset(0) must leave site 0 in |0⟩");
            assert_eq!(
                m1,
                u64::from(m0 == 2),
                "if_test(c0 == 2) must flip site 1 iff m0 == 2"
            );
            counts[m0] += 1;
        }
        for (level, &c) in counts.iter().enumerate() {
            let freq = c as f64 / shots.len() as f64;
            assert!(
                (freq - 1.0 / 3.0).abs() < 0.04,
                "level {level} freq {freq} far from 1/3"
            );
        }
    }
}
