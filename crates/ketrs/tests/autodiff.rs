//! Tests for multi-parameter linear expressions, multi-observable adjoint
//! gradients, batched adjoint gradients, and MPS parameter-shift gradients.

use ketrs::{
    Circuit, Mps, MpsOptions, OptimizationLevel, OptimizeOptions, PauliSum, QuditMpo,
    QuditStatevector, Statevector,
};

fn finite_diff_grad(circ: &Circuit, params: &[f64], obs: &PauliSum) -> (f64, Vec<f64>) {
    let eval = |p: &[f64]| {
        let bound = circ.bind(p).unwrap();
        let sv = Statevector::from_circuit(&bound);
        sv.expectation(obs).unwrap()
    };
    let val = eval(params);
    let h = 1e-6;
    let mut grad = vec![0.0; params.len()];
    for i in 0..params.len() {
        let mut plus = params.to_vec();
        let mut minus = params.to_vec();
        plus[i] += h;
        minus[i] -= h;
        grad[i] = (eval(&plus) - eval(&minus)) / (2.0 * h);
    }
    (val, grad)
}

#[test]
fn multi_parameter_linear_expression_bind_optimize_qasm_and_gradient() {
    let mut circ = Circuit::new(3);
    let p = circ.parameters(3);
    circ.ry(2.0 * p[0] - 0.5 * p[1] + 0.3, 0)
        .cx(0, 1)
        .rz(p[1] + 1.5 * p[2] - 0.2, 1)
        .rzz(0.5 * p[0] + p[2], 1, 2)
        .crx(p[0] - p[2] + 0.1, 0, 2)
        .cp(p[0] + p[1], 1, 2)
        .ry(p[0] + p[1], 0)
        .ry(p[0] - p[1], 0); // merges in optimize() to 2*p[0]

    let obs =
        PauliSum::from_list([("ZZI", 0.7), ("IXZ", -0.4), ("YYI", 0.3), ("IIZ", 0.2)]).unwrap();
    let vals = [0.35, -0.7, 1.15];

    let (fd_v, fd_g) = finite_diff_grad(&circ, &vals, &obs);
    let zero = Statevector::zero(3);
    let (v, g) = zero.expectation_gradient(&circ, &vals, &obs).unwrap();
    assert!((v - fd_v).abs() < 1e-11, "val mismatch: {v} vs {fd_v}");
    for (gi, fdi) in g.iter().zip(&fd_g) {
        assert!((gi - fdi).abs() < 1e-7, "grad mismatch: {g:?} vs {fd_g:?}");
    }

    // Optimization preserves multi-parameter bindings and merges (a+b)+(a-b) = 2a.
    for level in [
        OptimizationLevel::Level1,
        OptimizationLevel::Level2,
        OptimizationLevel::Level3,
    ] {
        let opt = circ.optimize_with(&OptimizeOptions {
            level,
            ..Default::default()
        });
        let (ov, og) = zero.expectation_gradient(&opt, &vals, &obs).unwrap();
        assert!((ov - v).abs() < 1e-10, "opt {level:?} val mismatch");
        for (a, b) in og.iter().zip(&g) {
            assert!((a - b).abs() < 1e-10, "opt {level:?} grad mismatch");
        }
    }

    // OpenQASM 3 round-trip preserves multi-parameter expressions.
    let qasm = circ.to_qasm().unwrap();
    let parsed = ketrs::qasm::parse(&qasm).unwrap();
    let (qv, qg) = zero.expectation_gradient(&parsed, &vals, &obs).unwrap();
    assert!((qv - v).abs() < 1e-10, "qasm val mismatch");
    for (a, b) in qg.iter().zip(&g) {
        assert!((a - b).abs() < 1e-10, "qasm grad mismatch");
    }
}

#[test]
fn expectations_gradient_and_batch_match_single_statevector_and_mps() {
    let mut circ = Circuit::new(4);
    let p = circ.parameters(4);
    circ.ry(p[0], 0)
        .ry(p[1] + 0.25 * p[0], 1)
        .rx(p[2], 2)
        .rz(p[3] - 0.5 * p[1], 3)
        .cx(0, 1)
        .cx(1, 2)
        .cx(2, 3)
        .rzz(0.7 * p[0] + 0.3 * p[3], 0, 2)
        .cry(p[2] - p[1], 1, 3)
        .cp(p[0] + p[3], 0, 3);

    let h0 = PauliSum::from_list([("IIZZ", 1.0), ("IXII", -0.5)]).unwrap();
    let h1 = PauliSum::from_list([("ZZII", -0.8), ("IYIZ", 0.4)]).unwrap();
    let h2 = PauliSum::from_list([("XXXX", 0.3), ("ZZZZ", -0.2)]).unwrap();
    let obs_refs = [&h0, &h1, &h2];
    let params = [0.4, -0.3, 0.9, -1.1];

    let sv = Statevector::zero(4);
    let (sv_vals, sv_jac) = sv.expectations_gradient(&circ, &params, &obs_refs).unwrap();

    // Cross-check each observable against single expectation_gradient.
    for (i, &h) in obs_refs.iter().enumerate() {
        let (v, g) = sv.expectation_gradient(&circ, &params, h).unwrap();
        assert!((sv_vals[i] - v).abs() < 1e-12);
        for (a, b) in sv_jac[i].iter().zip(&g) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    // MPS parameter-shift (including CRy 4-term rule, CPhase 2-term rule, and
    // multi-parameter expressions) must match exact statevector to ~1e-11.
    let mps = Mps::zero(
        4,
        MpsOptions {
            max_bond: 32,
            cutoff: 0.0,
        },
    );
    let (mps_vals, mps_jac) = mps
        .expectations_gradient(&circ, &params, &obs_refs)
        .unwrap();
    for i in 0..obs_refs.len() {
        assert!(
            (mps_vals[i] - sv_vals[i]).abs() < 1e-11,
            "mps val[{i}]: {} vs {}",
            mps_vals[i],
            sv_vals[i]
        );
        for j in 0..params.len() {
            assert!(
                (mps_jac[i][j] - sv_jac[i][j]).abs() < 1e-10,
                "mps jac[{i}][{j}]: {} vs {}",
                mps_jac[i][j],
                sv_jac[i][j]
            );
        }
    }

    // Batch evaluation on both Statevector and MPS.
    let b0 = [0.1, 0.2, 0.3, 0.4];
    let b1 = [-0.5, 0.8, -0.2, 1.0];
    let b2 = [1.2, -0.9, 0.4, -0.6];
    let batch: [&[f64]; 3] = [&b0, &b1, &b2];

    let (sv_bv, sv_bg) = sv.expectation_gradient_batch(&circ, &batch, &h0).unwrap();
    let (mps_bv, mps_bg) = mps.expectation_gradient_batch(&circ, &batch, &h0).unwrap();
    for (k, &bp) in batch.iter().enumerate() {
        let (v, g) = sv.expectation_gradient(&circ, bp, &h0).unwrap();
        assert!((sv_bv[k] - v).abs() < 1e-12);
        assert!((mps_bv[k] - v).abs() < 1e-11);
        for j in 0..4 {
            assert!((sv_bg[k][j] - g[j]).abs() < 1e-12);
            assert!((mps_bg[k][j] - g[j]).abs() < 1e-10);
        }
    }
}

#[test]
fn qudit_statevector_multi_observable_and_batch_gradients() {
    use ketrs::Complex64 as C64;
    let mut circ = Circuit::from_dims(vec![2, 3]).unwrap();
    let p = circ.parameters(2);
    circ.ry(p[0] + 0.5 * p[1], 0)
        .rx(p[1] - 0.25 * p[0], 1)
        .cp(p[0] * 0.8, 0, 1);

    let z_mat = vec![
        C64::new(1.0, 0.0),
        C64::new(0.0, 0.0),
        C64::new(0.0, 0.0),
        C64::new(-1.0, 0.0),
    ];
    let x_mat = vec![
        C64::new(0.0, 0.0),
        C64::new(1.0, 0.0),
        C64::new(1.0, 0.0),
        C64::new(0.0, 0.0),
    ];
    let mpo0 = QuditMpo::from_local_terms(&[2, 3], &[(0, z_mat)], &[], 0.0, None).unwrap();
    let mpo1 = QuditMpo::from_local_terms(&[2, 3], &[(0, x_mat)], &[], 0.0, None).unwrap();

    let sv = QuditStatevector::product_state(&[2, 3], &[0, 0]).unwrap();
    let vals = [0.4, -0.6];
    let (e0, g0) = sv.expectation_gradient(&circ, &vals, &mpo0).unwrap();
    let (e1, g1) = sv.expectation_gradient(&circ, &vals, &mpo1).unwrap();
    let (es, gs) = sv
        .expectations_gradient(&circ, &vals, &[&mpo0, &mpo1])
        .unwrap();
    assert!((es[0] - e0).abs() < 1e-12);
    assert!((es[1] - e1).abs() < 1e-12);
    for j in 0..2 {
        assert!((gs[0][j] - g0[j]).abs() < 1e-12);
        assert!((gs[1][j] - g1[j]).abs() < 1e-12);
    }

    let b0 = [0.2, 0.3];
    let b1 = [-0.4, 0.7];
    let (be, bg) = sv
        .expectation_gradient_batch(&circ, &[&b0[..], &b1[..]], &mpo0)
        .unwrap();
    for (k, bp) in [b0, b1].iter().enumerate() {
        let (e, g) = sv.expectation_gradient(&circ, bp, &mpo0).unwrap();
        assert!((be[k] - e).abs() < 1e-12);
        for j in 0..2 {
            assert!((bg[k][j] - g[j]).abs() < 1e-12);
        }
    }
}
