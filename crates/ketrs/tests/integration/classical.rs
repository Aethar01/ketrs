//! Measurement, reset and classical control inside circuits.

use ketrs::{BinaryOp, Circuit, Condition, Error, Expr, Instruction, RealStatevector, Statevector};
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::BTreeMap;

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

/// `count` is within 5σ of `shots · p`.
fn assert_binomial(count: usize, shots: usize, p: f64) {
    let sigma = (shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
    let expected = shots as f64 * p;
    assert!(
        (count as f64 - expected).abs() < 5.0 * sigma,
        "{count} vs {expected:.0} ± {sigma:.0}"
    );
}

#[test]
fn terminal_measurement_of_a_bell_pair() {
    let mut circ = Circuit::new(2);
    circ.h(0).cx(0, 1).measure_all();
    assert_eq!(circ.n_clbits(), 2);
    let shots = 10_000;
    let counts = Statevector::zero(2)
        .sample_circuit(&circ, shots, &mut rng(1))
        .unwrap();
    assert_eq!(
        counts.keys().map(String::as_str).collect::<Vec<_>>(),
        ["00", "11"]
    );
    assert_binomial(counts["11"], shots, 0.5);
}

#[test]
fn measurements_can_permute_bits() {
    // Qubit 0 into bit 2, qubit 2 into bit 0.
    let mut circ = Circuit::with_clbits(3, 3);
    circ.x(0).measure(0, 2).measure(2, 0).measure(1, 1);
    let counts = Statevector::zero(3)
        .sample_circuit(&circ, 50, &mut rng(2))
        .unwrap();
    assert_eq!(counts, BTreeMap::from([("100".to_string(), 50)]));
}

/// Teleport Ry(θ)|0⟩ from qubit 0 to qubit 2 with mid-circuit measurement
/// and classically controlled corrections.
fn teleportation(theta: f64) -> Circuit {
    let mut circ = Circuit::with_clbits(3, 3);
    circ.ry(theta, 0);
    circ.h(1).cx(1, 2);
    circ.cx(0, 1).h(0);
    circ.measure(0, 0).measure(1, 1);
    let mut x = Circuit::with_clbits(3, 3);
    x.x(2);
    let mut z = Circuit::with_clbits(3, 3);
    z.z(2);
    circ.if_test(
        Condition {
            clbits: vec![1],
            value: 1,
        },
        x,
        None,
    );
    circ.if_test(
        Condition {
            clbits: vec![0],
            value: 1,
        },
        z,
        None,
    );
    circ.measure(2, 2);
    circ
}

#[test]
fn teleportation_reproduces_the_input_state() {
    let theta = 1.1;
    let circ = teleportation(theta);
    assert!(!circ.is_unitary());
    let shots = 20_000;
    let counts = Statevector::zero(3)
        .sample_circuit(&circ, shots, &mut rng(3))
        .unwrap();
    let ones: usize = counts
        .iter()
        .filter(|(bits, _)| bits.starts_with('1'))
        .map(|(_, c)| c)
        .sum();
    assert_binomial(ones, shots, (theta / 2.0).sin().powi(2));
    // The two measured bits are uniformly random.
    for low in ["00", "01", "10", "11"] {
        let n: usize = counts
            .iter()
            .filter(|(bits, _)| bits.ends_with(low))
            .map(|(_, c)| c)
            .sum();
        assert_binomial(n, shots, 0.25);
    }
}

#[test]
fn trajectories_collapse_the_state() {
    let mut circ = Circuit::with_clbits(2, 2);
    circ.h(0).cx(0, 1).measure(0, 0);
    for seed in 0..20 {
        let mut state = Statevector::zero(2);
        let bits = state.run_trajectory(&circ, &mut rng(seed)).unwrap();
        // After measuring qubit 0 the pair is a basis state matching it.
        let p1 = state.probability_one(1).unwrap();
        assert!((p1 - if bits[0] { 1.0 } else { 0.0 }).abs() < 1e-12);
    }
}

#[test]
fn reset_and_repeated_measurement() {
    let mut circ = Circuit::with_clbits(1, 3);
    circ.h(0).measure(0, 0).measure(0, 1).reset(0).measure(0, 2);
    let counts = Statevector::zero(1)
        .sample_circuit(&circ, 2_000, &mut rng(4))
        .unwrap();
    // Repeated measurement agrees; after reset the qubit reads 0.
    assert_eq!(
        counts.keys().map(String::as_str).collect::<Vec<_>>(),
        ["000", "011"]
    );
}

#[test]
fn register_conditions_and_else_branches() {
    // Write 0b10 into bits (0, 1), then branch on the pair as a register.
    let mut circ = Circuit::with_clbits(3, 3);
    circ.x(1).measure(0, 0).measure(1, 1);
    let mut then = Circuit::with_clbits(3, 3);
    then.x(2);
    let mut otherwise = Circuit::with_clbits(3, 3);
    otherwise.h(2);
    let register = |value| Condition {
        clbits: vec![0, 1],
        value,
    };
    let mut a = circ.clone();
    a.if_test(register(2), then.clone(), Some(otherwise.clone()))
        .measure(2, 2);
    let mut b = circ.clone();
    b.if_test(register(3), then, Some(otherwise)).measure(2, 2);
    let shots = 4_000;
    // Condition holds: X, so bit 2 is always 1.
    let counts = Statevector::zero(3)
        .sample_circuit(&a, shots, &mut rng(5))
        .unwrap();
    assert_eq!(counts, BTreeMap::from([("110".to_string(), shots)]));
    // Condition fails: H, so bit 2 is a coin flip.
    let counts = Statevector::zero(3)
        .sample_circuit(&b, shots, &mut rng(6))
        .unwrap();
    assert_binomial(counts["110"], shots, 0.5);
    assert_eq!(counts["110"] + counts["010"], shots);
}

#[test]
fn nested_branches() {
    let mut inner = Circuit::with_clbits(2, 2);
    inner.x(1);
    let mut outer_then = Circuit::with_clbits(2, 2);
    outer_then.measure(0, 1);
    outer_then.if_test(
        Condition {
            clbits: vec![1],
            value: 1,
        },
        inner,
        None,
    );
    let mut circ = Circuit::with_clbits(2, 2);
    circ.x(0).measure(0, 0);
    circ.if_test(
        Condition {
            clbits: vec![0],
            value: 1,
        },
        outer_then,
        None,
    );
    circ.measure(1, 1);
    let counts = Statevector::zero(2)
        .sample_circuit(&circ, 10, &mut rng(7))
        .unwrap();
    assert_eq!(counts, BTreeMap::from([("11".to_string(), 10)]));
}

#[test]
fn fusion_never_crosses_instructions() {
    let circ = teleportation(0.7);
    let fused = circ.fused();
    assert_eq!(fused.instructions().len(), circ.instructions().len());
    // Same outcome distribution as the unfused circuit.
    let shots = 20_000;
    let a = Statevector::zero(3)
        .sample_circuit(&circ, shots, &mut rng(8))
        .unwrap();
    let b = Statevector::zero(3)
        .sample_circuit(&fused, shots, &mut rng(8))
        .unwrap();
    for bits in 0..8u64 {
        let key = format!("{bits:03b}");
        let p = *a.get(&key).unwrap_or(&0) as f64 / shots as f64;
        assert_binomial(*b.get(&key).unwrap_or(&0), shots, p);
    }
}

#[test]
fn teleportation_on_mps() {
    let theta = 1.1;
    let circ = teleportation(theta);
    let shots = 20_000;
    let counts = ketrs::Mps::zero(3, ketrs::MpsOptions::default())
        .sample_circuit(&circ, shots, &mut rng(10))
        .unwrap();
    let ones: usize = counts
        .iter()
        .filter(|(bits, _)| bits.starts_with('1'))
        .map(|(_, c)| c)
        .sum();
    assert_binomial(ones, shots, (theta / 2.0).sin().powi(2));
}

#[test]
fn mps_trajectories_on_long_chains() {
    // An 80-qubit GHZ state: too long to index, but MPS measures it bit by
    // bit. Measuring the middle fixes every qubit; an X on qubit 0 when
    // it read 1 then leaves qubit 0 at 0.
    let n = 80;
    let mut circ = Circuit::with_clbits(n, 3);
    circ.h(0);
    for q in 0..n - 1 {
        circ.cx(q, q + 1);
    }
    circ.measure(40, 0);
    let mut flip = Circuit::with_clbits(n, 3);
    flip.x(0);
    circ.if_test(
        Condition {
            clbits: vec![0],
            value: 1,
        },
        flip,
        None,
    );
    circ.measure(0, 1).measure(n - 1, 2);
    let counts = ketrs::Mps::zero(n, ketrs::MpsOptions::default())
        .sample_circuit(&circ, 400, &mut rng(11))
        .unwrap();
    // Bit 1 (qubit 0) is always 0; bits 0 and 2 agree.
    assert_eq!(
        counts.keys().map(String::as_str).collect::<Vec<_>>(),
        ["000", "101"]
    );
    assert_binomial(counts["101"], 400, 0.5);

    // Terminal measurements of a long chain sample directly.
    let mut ghz = Circuit::with_clbits(n, 2);
    ghz.h(0);
    for q in 0..n - 1 {
        ghz.cx(q, q + 1);
    }
    ghz.measure(0, 0).measure(n - 1, 1);
    let counts = ketrs::Mps::zero(n, ketrs::MpsOptions::default())
        .sample_circuit(&ghz, 400, &mut rng(12))
        .unwrap();
    assert_eq!(
        counts.keys().map(String::as_str).collect::<Vec<_>>(),
        ["00", "11"]
    );

    let mut mps = ketrs::Mps::zero(n, ketrs::MpsOptions::default());
    let bits = mps.run_trajectory(&circ, &mut rng(13)).unwrap();
    assert!(!bits[1] && bits[0] == bits[2]);
    assert!(mps.probability_one(0).unwrap() < 1e-12);
}

#[test]
fn engines_reject_non_unitary_circuits() {
    let mut circ = Circuit::new(1);
    circ.h(0).measure_all();
    assert!(matches!(
        Statevector::zero(1).run(&circ),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        ketrs::Mps::from_circuit(&circ, ketrs::MpsOptions::default()),
        Err(Error::InvalidArgument(_))
    ));
    // Real statevectors run trajectories too.
    let bits = RealStatevector::zero(1)
        .run_trajectory(&circ, &mut rng(9))
        .unwrap();
    assert_eq!(bits.len(), 1);
}

#[test]
fn instructions_are_validated() {
    let mut circ = Circuit::with_clbits(2, 1);
    assert!(
        circ.push_instruction(Instruction::Measure { qubit: 0, clbit: 1 })
            .is_err()
    );
    assert!(
        circ.push_instruction(Instruction::Reset { qubit: 2 })
            .is_err()
    );
    let wrong_width = Circuit::with_clbits(3, 1);
    assert!(
        circ.push_instruction(Instruction::IfElse {
            condition: Condition {
                clbits: vec![0],
                value: 1
            }
            .into(),
            then: Box::new(wrong_width.clone()),
            otherwise: Box::new(wrong_width),
        })
        .is_err()
    );
}

#[test]
fn while_loops_repeat_until_success() {
    // Flip a coin into bit 0 until it reads 1: every shot ends with 1, and
    // qubit 1 counts nothing but marks that the loop ran at least once.
    let mut circ = Circuit::with_clbits(2, 2);
    circ.h(0).measure(0, 0);
    let mut body = Circuit::with_clbits(2, 2);
    body.reset(0).h(0).measure(0, 0).x(1);
    circ.while_loop(Expr::Not(Box::new(Expr::Bit(0))), body);
    circ.measure(1, 1);
    let shots = 4_000;
    let counts = Statevector::zero(2)
        .sample_circuit(&circ, shots, &mut rng(20))
        .unwrap();
    assert!(counts.keys().all(|bits| bits.ends_with('1')));
    // Each pass flips qubit 1, so it reads 1 after an odd number of
    // passes. k passes happen with probability 2^-(k+1), so
    // P(odd) = 1/4 + 1/16 + … = 1/3.
    let odd: usize = counts
        .iter()
        .filter(|(b, _)| b.starts_with('1'))
        .map(|(_, c)| c)
        .sum();
    assert_binomial(odd, shots, 1.0 / 3.0);
}

#[test]
fn runaway_loops_are_errors() {
    let mut circ = Circuit::with_clbits(1, 1);
    circ.while_loop(
        Expr::Not(Box::new(Expr::Bit(0))),
        Circuit::with_clbits(1, 1),
    );
    assert!(matches!(
        Statevector::zero(1).run_trajectory(&circ, &mut rng(21)),
        Err(Error::NotConverged(_))
    ));
}

#[test]
fn expression_conditions() {
    // Bits 0..3 read 1, 0, 1 (register value 0b101 = 5).
    let mut prep = Circuit::with_clbits(4, 3);
    prep.x(0).x(2).measure(0, 0).measure(1, 1).measure(2, 2);
    let reg = || Expr::Register(vec![0, 1, 2]);
    let bin = Expr::binary;
    let cases = [
        (bin(BinaryOp::And, Expr::Bit(0), Expr::Bit(2)), true),
        (bin(BinaryOp::And, Expr::Bit(0), Expr::Bit(1)), false),
        (bin(BinaryOp::Or, Expr::Bit(1), Expr::Bit(2)), true),
        (Expr::Not(Box::new(Expr::Bit(1))), true),
        (bin(BinaryOp::Less, reg(), Expr::Value(6)), true),
        (bin(BinaryOp::GreaterEqual, reg(), Expr::Value(6)), false),
        (
            bin(
                BinaryOp::Equal,
                bin(BinaryOp::BitXor, reg(), Expr::Value(0b011)),
                Expr::Value(0b110),
            ),
            true,
        ),
        (
            bin(
                BinaryOp::Equal,
                Expr::BitNot {
                    value: Box::new(reg()),
                    width: 3,
                },
                Expr::Value(0b010),
            ),
            true,
        ),
        (bin(BinaryOp::BitAnd, reg(), Expr::Value(0b010)), false),
        (bin(BinaryOp::NotEqual, reg(), Expr::Value(5)), false),
    ];
    for (k, (condition, want)) in cases.into_iter().enumerate() {
        let mut circ = prep.clone();
        let mut then = Circuit::with_clbits(4, 3);
        then.x(3);
        circ.if_test(condition, then, None);
        let mut state = Statevector::zero(4);
        state.run_trajectory(&circ, &mut rng(22)).unwrap();
        let p = state.probability_one(3).unwrap();
        assert_eq!(p > 0.5, want, "case {k}");
    }
}

#[test]
fn expressions_are_validated() {
    let mut circ = Circuit::with_clbits(1, 2);
    assert!(
        circ.push_instruction(Instruction::While {
            condition: Expr::Bit(2),
            body: Box::new(Circuit::with_clbits(1, 2)),
        })
        .is_err()
    );
    assert!(
        circ.push_instruction(Instruction::IfElse {
            condition: Expr::Register((0..65).map(|_| 0).collect()),
            then: Box::new(Circuit::with_clbits(1, 2)),
            otherwise: Box::new(Circuit::with_clbits(1, 2)),
        })
        .is_err()
    );
}

#[test]
fn assignments_drive_repeat_until_success() {
    // `done = false; while (!done) { … done = measure q; }`, with `done`
    // first set by assignment (to 1 and then 0, so the assignment counts).
    let mut circ = Circuit::with_clbits(1, 1);
    circ.assign(0, Expr::Value(1)).assign(0, Expr::Value(0));
    let mut body = Circuit::with_clbits(1, 1);
    body.reset(0).h(0).measure(0, 0);
    circ.while_loop(
        Expr::binary(BinaryOp::Equal, Expr::Bit(0), Expr::Value(0)),
        body,
    );
    let counts = Statevector::zero(1)
        .sample_circuit(&circ, 500, &mut rng(30))
        .unwrap();
    assert_eq!(counts, BTreeMap::from([("1".to_string(), 500)]));
}

#[test]
fn compound_assignments_feed_later_branches() {
    // c[2] = c[0] == 1 && c[1] == 0, then `if (c[2]) x q[2]` into c[3].
    let mut circ = Circuit::with_clbits(3, 4);
    circ.h(0).h(1).measure(0, 0).measure(1, 1);
    circ.assign(
        2,
        Expr::binary(
            BinaryOp::And,
            Expr::binary(BinaryOp::Equal, Expr::Bit(0), Expr::Value(1)),
            Expr::binary(BinaryOp::Equal, Expr::Bit(1), Expr::Value(0)),
        ),
    );
    let mut flip = Circuit::with_clbits(3, 4);
    flip.x(2);
    circ.if_test(Expr::Bit(2), flip, None);
    circ.measure(2, 3);
    // Integers store whether they are nonzero.
    let mut wide = circ.clone();
    wide.assign(1, Expr::Value(6));
    let counts = Statevector::zero(3)
        .sample_circuit(&circ, 4_000, &mut rng(31))
        .unwrap();
    assert_eq!(counts.len(), 4);
    for (s, &n) in &counts {
        let bits = u64::from_str_radix(s, 2).unwrap();
        let marked = bits & 1 == 1 && bits >> 1 & 1 == 0;
        assert_eq!(bits >> 2, if marked { 0b11 } else { 0 }, "{s}");
        assert_binomial(n, 4_000, 0.25);
    }
    let wide = Statevector::zero(3)
        .sample_circuit(&wide, 100, &mut rng(32))
        .unwrap();
    assert!(
        wide.keys()
            .all(|s| u64::from_str_radix(s, 2).unwrap() >> 1 & 1 == 1)
    );
}

#[test]
fn assignments_in_both_branches() {
    // c[2] = 1; c[0] = measure; if (c[0]) { c[1] = 1; c[2] = 0 }
    // else { c[1] = c[2] == 0 }: the else branch keeps c[2].
    let mut circ = Circuit::with_clbits(1, 3);
    circ.assign(2, Expr::Value(1)).h(0).measure(0, 0);
    let mut then = Circuit::with_clbits(1, 3);
    then.assign(1, Expr::Value(1)).assign(2, Expr::Value(0));
    let mut otherwise = Circuit::with_clbits(1, 3);
    otherwise.assign(
        1,
        Expr::binary(BinaryOp::Equal, Expr::Bit(2), Expr::Value(0)),
    );
    circ.if_test(Expr::Bit(0), then, Some(otherwise));
    let counts = Statevector::zero(1)
        .sample_circuit(&circ, 2_000, &mut rng(33))
        .unwrap();
    assert_eq!(
        counts.keys().map(String::as_str).collect::<Vec<_>>(),
        ["011", "100"]
    );
    assert_binomial(counts["011"], 2_000, 0.5);
}

#[test]
fn assignments_are_validated() {
    let mut circ = Circuit::with_clbits(1, 2);
    assert!(
        circ.push_instruction(Instruction::Assign {
            clbit: 2,
            value: Expr::Value(1),
        })
        .is_err()
    );
    assert!(
        circ.push_instruction(Instruction::Assign {
            clbit: 0,
            value: Expr::Bit(5),
        })
        .is_err()
    );
}

/// Counts of `circ`'s bits over `shots` separate trajectories from |0…0⟩,
/// the reference for `sample_circuit`, which follows shared histories once.
fn per_shot(circ: &Circuit, shots: usize, seed: u64) -> BTreeMap<String, usize> {
    let mut r = rng(seed);
    let mut counts = BTreeMap::new();
    for _ in 0..shots {
        let mut state = Statevector::zero(circ.n_qubits());
        let bits = state.run_trajectory(circ, &mut r).unwrap();
        let key: String = bits
            .iter()
            .rev()
            .map(|&b| if b { '1' } else { '0' })
            .collect();
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}

/// Every outcome's count agrees between `a` and `b` within 5σ of their
/// difference.
fn assert_same_distribution(
    a: &BTreeMap<String, usize>,
    b: &BTreeMap<String, usize>,
    shots: usize,
) {
    assert_eq!(a.values().sum::<usize>(), shots);
    assert_eq!(b.values().sum::<usize>(), shots);
    for key in a.keys().chain(b.keys()) {
        let (x, y) = (*a.get(key).unwrap_or(&0), *b.get(key).unwrap_or(&0));
        let p = (x + y) as f64 / (2 * shots) as f64;
        let sigma = (2.0 * shots as f64 * p * (1.0 - p)).sqrt().max(1.0);
        assert!(
            (x as f64 - y as f64).abs() < 5.0 * sigma,
            "outcome {key}: {x} vs {y} ± {sigma:.0}\n{a:?}\n{b:?}"
        );
    }
}

fn assert_matches_per_shot(circ: &Circuit, seed: u64) {
    let shots = 4_000;
    let branched = Statevector::zero(circ.n_qubits())
        .sample_circuit(circ, shots, &mut rng(seed))
        .unwrap();
    assert_same_distribution(&branched, &per_shot(circ, shots, seed + 1), shots);
}

#[test]
fn branching_matches_per_shot_teleportation() {
    assert_matches_per_shot(&teleportation(1.1), 100);
}

#[test]
fn branching_matches_per_shot_repeat_until_success() {
    let mut circ = Circuit::with_clbits(2, 2);
    circ.h(0).measure(0, 0);
    let mut body = Circuit::with_clbits(2, 2);
    body.reset(0).ry(1.2, 0).measure(0, 0).x(1);
    circ.while_loop(Expr::Not(Box::new(Expr::Bit(0))), body);
    circ.measure(1, 1);
    assert_matches_per_shot(&circ, 102);
}

#[test]
fn branching_matches_per_shot_mid_circuit_reset() {
    // Resets of entangled qubits, followed by more gates and a reset of a
    // qubit certain to read 0.
    let mut circ = Circuit::with_clbits(3, 3);
    circ.ry(1.1, 0).cx(0, 1).ry(0.7, 2).cx(2, 1);
    circ.reset(1).cx(0, 1).h(2).reset(2).reset(2).ry(0.5, 2);
    circ.measure(1, 0).reset(0).ry(0.3, 0).cx(2, 0);
    circ.measure(0, 1).measure(2, 2);
    assert_matches_per_shot(&circ, 104);
}

#[test]
fn branching_matches_per_shot_through_break_and_continue() {
    // Three passes of a `for` loop that each flip a biased coin: heads
    // breaks out, tails continues past the rest of the body; a `while`
    // loop inside counts with `continue`.
    let mut pass = Circuit::with_clbits(3, 4);
    pass.reset(0).ry(0.9, 0).measure(0, 0);
    let mut leave = Circuit::with_clbits(3, 4);
    leave.x(1).break_loop();
    pass.if_test(Expr::Bit(0), leave, None);
    pass.ry(0.6, 1).measure(1, 1);
    let mut skip = Circuit::with_clbits(3, 4);
    skip.continue_loop();
    pass.if_test(Expr::Bit(1), skip, None);
    let mut body = Circuit::with_clbits(3, 4);
    body.reset(2).h(2).measure(2, 2);
    let mut again = Circuit::with_clbits(3, 4);
    again.continue_loop();
    body.if_test(Expr::Not(Box::new(Expr::Bit(2))), again, None);
    body.x(1);
    pass.while_loop(Expr::Not(Box::new(Expr::Bit(2))), body);
    let mut circ = Circuit::with_clbits(3, 4);
    circ.for_loop(vec![pass.clone(), pass.clone(), pass]);
    circ.measure(1, 3);
    assert_matches_per_shot(&circ, 106);
}

#[test]
fn branching_matches_per_shot_with_a_sampled_tail() {
    // After the last control flow, measurements and assignments are
    // sampled from each path's final state.
    let mut circ = Circuit::with_clbits(3, 4);
    circ.h(0).cx(0, 1).ry(0.8, 2).measure(0, 0);
    let mut fix = Circuit::with_clbits(3, 4);
    fix.x(1).h(2);
    circ.if_test(Expr::Bit(0), fix, None);
    circ.measure(1, 1).measure(2, 2);
    circ.assign(
        3,
        Expr::binary(BinaryOp::BitXor, Expr::Bit(0), Expr::Bit(2)),
    );
    circ.measure(2, 1);
    assert_matches_per_shot(&circ, 108);
}

#[test]
fn branching_on_mps_matches_statevectors() {
    let circ = teleportation(0.9);
    let shots = 4_000;
    let mps = ketrs::Mps::zero(3, ketrs::MpsOptions::default())
        .sample_circuit(&circ, shots, &mut rng(110))
        .unwrap();
    let dense = Statevector::zero(3)
        .sample_circuit(&circ, shots, &mut rng(111))
        .unwrap();
    assert_same_distribution(&mps, &dense, shots);
}

#[test]
fn certain_outcomes_and_no_shots() {
    let mut circ = Circuit::with_clbits(2, 2);
    circ.x(0).measure(0, 0).reset(1).cx(0, 1).measure(1, 1);
    let counts = Statevector::zero(2)
        .sample_circuit(&circ, 300, &mut rng(112))
        .unwrap();
    assert_eq!(counts, BTreeMap::from([("11".to_string(), 300)]));
    let none = Statevector::zero(3)
        .sample_circuit(&teleportation(0.4), 0, &mut rng(113))
        .unwrap();
    assert!(none.is_empty());
}
