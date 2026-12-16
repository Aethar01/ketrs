//! 64-shot word-packed SIMD Pauli-frame sampler for static Clifford circuits
//! with optional Pauli noise and asymmetric readout error.

use super::{StabilizerState, clifford_quarter_turns, conjugate_pauli_by_u, verify_unitary2};
use crate::circuit::{Circuit, Operation};
use crate::classical::Instruction;
use crate::density::{Channel, NoiseModel};
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::Pauli;
use rand::Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;

/// A Pauli channel compiled into cumulative probabilities for fast sampling.
#[derive(Clone)]
pub(crate) struct PreparedPauliChannel {
    /// `(cumulative_prob, paulis)` for each non-identity or identity term.
    cdf: Vec<(f64, Vec<Pauli>)>,
}

impl PreparedPauliChannel {
    fn new(channel: &Channel) -> Result<Self, Error> {
        let terms = channel.as_pauli_mixture().ok_or_else(|| {
            Error::InvalidArgument(
                "StabilizerState requires Pauli noise channels whose Kraus operators are each proportional \
                 to a Pauli string (e.g. depolarizing, pauli, bit/phase flip); general channels require \
                 DensityMatrix or Statevector trajectories"
                    .into(),
            )
        })?;
        let mut cdf = Vec::with_capacity(terms.len());
        let mut acc = 0.0;
        for (p, paulis) in terms {
            acc += p;
            cdf.push((acc, paulis));
        }
        if let Some(last) = cdf.last_mut() {
            last.0 = 1.0;
        }
        Ok(PreparedPauliChannel { cdf })
    }

    #[inline]
    fn sample(&self, rng: &mut impl Rng) -> &[Pauli] {
        let u: f64 = rng.random();
        for (cum, paulis) in &self.cdf {
            if u < *cum {
                return paulis;
            }
        }
        &self.cdf.last().expect("non-empty channel").1
    }

    /// Sample independent Pauli errors across `chunk` (<= 64) shots, XORing
    /// them directly into `fx` and `fz` on `qubits`.
    fn apply_frame(
        &self,
        qubits: &[usize],
        chunk: usize,
        fx: &mut [u64],
        fz: &mut [u64],
        rng: &mut impl Rng,
    ) {
        // Fast path: if identity probability is high, skip work when all-identity.
        for s in 0..chunk {
            let paulis = self.sample(rng);
            let bit = 1u64 << s;
            for (&q, &p) in qubits.iter().zip(paulis) {
                match p {
                    Pauli::I => {}
                    Pauli::X => fx[q] ^= bit,
                    Pauli::Z => fz[q] ^= bit,
                    Pauli::Y => {
                        fx[q] ^= bit;
                        fz[q] ^= bit;
                    }
                }
            }
        }
    }

    fn apply_tableau(&self, qubits: &[usize], state: &mut StabilizerState, rng: &mut impl Rng) {
        let paulis = self.sample(rng);
        for (&q, &p) in qubits.iter().zip(paulis) {
            match p {
                Pauli::I => {}
                Pauli::X => state.apply_x(q),
                Pauli::Z => state.apply_z(q),
                Pauli::Y => state.apply_y(q),
            }
        }
    }
}

/// A validated Pauli [`NoiseModel`] ready for both frame sampling and dynamic
/// stabilizer trajectories.
#[derive(Clone)]
pub(crate) struct PreparedPauliNoise {
    pub(crate) one_qubit: Option<PreparedPauliChannel>,
    pub(crate) two_qubit: Option<PreparedPauliChannel>,
    pub(crate) readout: Option<[f64; 2]>,
}

impl PreparedPauliNoise {
    pub(crate) fn new(model: &NoiseModel) -> Result<Self, Error> {
        if let Some(ref ch) = model.one_qubit
            && ch.n_qubits() != 1
        {
            return Err(Error::InvalidArgument(format!(
                "one_qubit noise channel must act on 1 qubit, got {}",
                ch.n_qubits()
            )));
        }
        if let Some(ref ch) = model.two_qubit
            && ch.n_qubits() != 2
        {
            return Err(Error::InvalidArgument(format!(
                "two_qubit noise channel must act on 2 qubits, got {}",
                ch.n_qubits()
            )));
        }
        Ok(PreparedPauliNoise {
            one_qubit: model
                .one_qubit
                .as_ref()
                .map(PreparedPauliChannel::new)
                .transpose()?,
            two_qubit: model
                .two_qubit
                .as_ref()
                .map(PreparedPauliChannel::new)
                .transpose()?,
            readout: model.readout,
        })
    }

    pub(crate) fn apply_after_op(
        &self,
        state: &mut StabilizerState,
        op: &Operation,
        rng: &mut impl Rng,
    ) {
        let qubits = op.qubits();
        if qubits.len() == 2
            && let Some(ref ch) = self.two_qubit
        {
            ch.apply_tableau(&qubits, state, rng);
        } else if let Some(ref ch) = self.one_qubit {
            for &q in &qubits {
                ch.apply_tableau(&[q], state, rng);
            }
        }
    }
}

/// Whether `circuit` contains only static instructions (`Measure` and `Reset`),
/// allowing 64-shot Pauli-frame sampling without dynamic control flow.
pub(crate) fn is_static_clifford_circuit(circuit: &Circuit) -> bool {
    circuit.instructions().iter().all(|(_, inst)| {
        matches!(
            inst,
            Instruction::Measure { .. } | Instruction::Reset { .. }
        )
    })
}

/// Precompiled frame-propagation gate.
enum FrameGate {
    Noop,
    H(usize),
    S(usize),
    Sx(usize),
    Cx(usize, usize),
    Cz(usize, usize),
    Cy(usize, usize),
    Swap(usize, usize),
    /// Symplectic map on one qubit: `(q, x_to_x, x_to_z, z_to_x, z_to_z)`.
    Symp1(usize, bool, bool, bool, bool),
    /// Quarter-turn Pauli rotation (`±π/2`) on `(qubit, pauli)` support.
    PauliQuarter(Vec<(usize, Pauli)>),
}

enum FrameNoise {
    OneQ(Vec<usize>),
    TwoQ([usize; 2]),
}

enum FrameStep {
    Gate(FrameGate, Option<FrameNoise>),
    Measure {
        qubit: usize,
        clbit: usize,
        ref_outcome: bool,
        /// Pre-collapse pivot stabilizer `(x_qubits, z_qubits)` if random.
        random_flip: Option<(Vec<usize>, Vec<usize>)>,
    },
    Reset {
        qubit: usize,
        /// Pre-collapse pivot stabilizer on qubits `j != qubit` if random.
        random_flip: Option<(Vec<usize>, Vec<usize>)>,
    },
    Repeat {
        body: Vec<FrameStep>,
        count: u64,
    },
}

fn compile_unitary_steps(
    ops: &[Operation],
    has_1q_noise: bool,
    has_2q_noise: bool,
) -> Result<Vec<FrameStep>, Error> {
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        match op {
            Operation::Repeat { body, count } => {
                body.check_qubit_only("StabilizerState")?;
                body.check_unitary()?;
                if *count == 0 {
                    continue;
                }
                let inner = compile_unitary_steps(body.ops(), has_1q_noise, has_2q_noise)?;
                out.push(FrameStep::Repeat {
                    body: inner,
                    count: *count,
                });
            }
            _ => {
                let fgate = compile_frame_gate(op)?;
                let qubits = op.qubits();
                let fnoise = if qubits.len() == 2 && has_2q_noise {
                    Some(FrameNoise::TwoQ([qubits[0], qubits[1]]))
                } else if has_1q_noise && !qubits.is_empty() {
                    Some(FrameNoise::OneQ(qubits))
                } else {
                    None
                };
                out.push(FrameStep::Gate(fgate, fnoise));
            }
        }
    }
    Ok(out)
}

fn compile_frame_gate(op: &Operation) -> Result<FrameGate, Error> {
    match op {
        Operation::Gate { gate, target } => compile_1q_frame_gate(gate, *target),
        Operation::Controlled {
            gate,
            control,
            target,
        } => match *gate {
            Gate::X => Ok(FrameGate::Cx(*control, *target)),
            Gate::Y => Ok(FrameGate::Cy(*control, *target)),
            Gate::Z => Ok(FrameGate::Cz(*control, *target)),
            Gate::Phase(theta) => match clifford_quarter_turns(theta).map(|k| k.rem_euclid(4)) {
                Some(0) => Ok(FrameGate::Noop),
                Some(2) => Ok(FrameGate::Cz(*control, *target)),
                _ => Err(Error::InvalidArgument(format!(
                    "non-Clifford CPhase({theta}); only multiples of π are Clifford"
                ))),
            },
            _ => Err(Error::InvalidArgument(format!(
                "controlled {gate:?} is not a Clifford gate"
            ))),
        },
        Operation::MultiControlled {
            gate,
            controls,
            target,
        } => match controls.as_slice() {
            [] => compile_1q_frame_gate(gate, *target),
            &[c] => compile_frame_gate(&Operation::Controlled {
                gate: *gate,
                control: c,
                target: *target,
            }),
            _ => Err(Error::InvalidArgument(
                "multi-controlled gates with >= 2 controls are non-Clifford".into(),
            )),
        },
        Operation::Swap(a, b) => Ok(FrameGate::Swap(*a, *b)),
        Operation::ControlledSwap { controls, a, b } if controls.is_empty() => {
            Ok(FrameGate::Swap(*a, *b))
        }
        Operation::PauliRotation { pauli, theta } => {
            if pauli.ops().is_empty() {
                if !theta.is_finite() {
                    return Err(Error::InvalidArgument(
                        "PauliRotation angle must be finite".into(),
                    ));
                }
                return Ok(FrameGate::Noop);
            }
            let qt = clifford_quarter_turns(*theta).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "non-Clifford PauliRotation angle {theta}; StabilizerState requires multiples of π/2"
                ))
            })?;
            match qt.rem_euclid(4) {
                0 | 2 => Ok(FrameGate::Noop),
                1 | 3 => Ok(FrameGate::PauliQuarter(pauli.ops().to_vec())),
                _ => unreachable!(),
            }
        }
        _ => Err(Error::InvalidArgument(format!(
            "operation {op:?} is not supported by StabilizerState (Clifford gates only)"
        ))),
    }
}

fn compile_1q_frame_gate(gate: &Gate, target: usize) -> Result<FrameGate, Error> {
    match *gate {
        Gate::H => Ok(FrameGate::H(target)),
        Gate::X | Gate::Y | Gate::Z => Ok(FrameGate::Noop),
        Gate::S | Gate::Sdg => Ok(FrameGate::S(target)),
        Gate::T | Gate::Tdg => Err(Error::InvalidArgument(
            "T / Tdg is a non-Clifford gate and cannot run on StabilizerState".into(),
        )),
        Gate::Rx(theta) => match clifford_quarter_turns(theta).map(|k| k.rem_euclid(4)) {
            Some(0 | 2) => Ok(FrameGate::Noop),
            Some(1 | 3) => Ok(FrameGate::Sx(target)),
            _ => Err(Error::InvalidArgument(format!(
                "non-Clifford Rx({theta}); StabilizerState requires multiples of π/2"
            ))),
        },
        Gate::Ry(theta) => match clifford_quarter_turns(theta).map(|k| k.rem_euclid(4)) {
            Some(0 | 2) => Ok(FrameGate::Noop),
            Some(1 | 3) => Ok(FrameGate::H(target)),
            _ => Err(Error::InvalidArgument(format!(
                "non-Clifford Ry({theta}); StabilizerState requires multiples of π/2"
            ))),
        },
        Gate::Rz(theta) | Gate::Phase(theta) => {
            match clifford_quarter_turns(theta).map(|k| k.rem_euclid(4)) {
                Some(0 | 2) => Ok(FrameGate::Noop),
                Some(1 | 3) => Ok(FrameGate::S(target)),
                _ => Err(Error::InvalidArgument(format!(
                    "non-Clifford Z/Phase rotation ({theta}); StabilizerState requires multiples of π/2"
                ))),
            }
        }
        Gate::U { .. } | Gate::Unitary(_) => {
            let m = gate.matrix();
            verify_unitary2(&m)?;
            let x_img = conjugate_pauli_by_u(&m, Pauli::X)?;
            let z_img = conjugate_pauli_by_u(&m, Pauli::Z)?;
            Ok(FrameGate::Symp1(target, x_img.x, x_img.z, z_img.x, z_img.z))
        }
    }
}

fn bools_to_indices(v: &[bool], skip: Option<usize>) -> Vec<usize> {
    v.iter()
        .enumerate()
        .filter_map(|(j, &b)| (b && skip != Some(j)).then_some(j))
        .collect()
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fast SplitMix64 PRNG with hashed per-chunk seeding so independent 64-shot
/// Rayon chunks never overlap.
struct ChunkRng(u64);

impl ChunkRng {
    fn from_chunk(base_seed: u64, chunk_idx: usize) -> Self {
        let hashed = splitmix64(base_seed)
            ^ splitmix64(
                (chunk_idx as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9),
            );
        ChunkRng(hashed)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.0)
    }
}

impl rand::RngCore for ChunkRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        ChunkRng::next_u64(self)
    }
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let (chunks, rem) = dest.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            rem.copy_from_slice(&self.next_u64().to_le_bytes()[..rem.len()]);
        }
    }
}

/// Sample a static Clifford circuit (optionally with Pauli noise + readout
/// error) using 64-shot word-packed Pauli-frame propagation in parallel.
pub(crate) fn sample_pauli_frame(
    initial: &StabilizerState,
    circuit: &Circuit,
    noise: Option<&PreparedPauliNoise>,
    shots: usize,
    rng: &mut impl Rng,
) -> Result<BTreeMap<u64, usize>, Error> {
    circuit.check_qubit_only("StabilizerState")?;
    if circuit.n_qubits() != initial.n_qubits() {
        return Err(Error::QubitCountMismatch {
            expected: initial.n_qubits(),
            found: circuit.n_qubits(),
        });
    }
    if circuit.n_parameters() > 0 {
        return Err(Error::InvalidArgument(format!(
            "circuit has {} unbound parameters; call bind first",
            circuit.n_parameters()
        )));
    }
    if circuit.n_clbits() > 64 {
        return Err(Error::InvalidArgument(
            "counting outcomes needs at most 64 classical bits".into(),
        ));
    }

    // 1. Run a single noiseless reference pass on a clone of `initial` while
    //    compiling the static frame schedule.
    let mut ref_state = initial.clone();
    let mut steps: Vec<FrameStep> =
        Vec::with_capacity(circuit.len() + circuit.instructions().len());
    let mut inst_iter = circuit.instructions().iter().peekable();
    let has_1q_noise = noise.is_some_and(|n| n.one_qubit.is_some());
    let has_2q_noise = noise.is_some_and(|n| n.two_qubit.is_some());

    let push_inst = |inst: &Instruction,
                     ref_state: &mut StabilizerState,
                     steps: &mut Vec<FrameStep>|
     -> Result<(), Error> {
        match *inst {
            Instruction::Measure { qubit, clbit } => {
                let (ref_outcome, rand_op) = ref_state.measure_reference(qubit)?;
                let random_flip = rand_op
                    .map(|(ox, oz)| (bools_to_indices(&ox, None), bools_to_indices(&oz, None)));
                steps.push(FrameStep::Measure {
                    qubit,
                    clbit,
                    ref_outcome,
                    random_flip,
                });
            }
            Instruction::Reset { qubit } => {
                let (ref_outcome, rand_op) = ref_state.measure_reference(qubit)?;
                if ref_outcome {
                    ref_state.apply_x(qubit);
                }
                let random_flip = rand_op.map(|(ox, oz)| {
                    (
                        bools_to_indices(&ox, Some(qubit)),
                        bools_to_indices(&oz, Some(qubit)),
                    )
                });
                steps.push(FrameStep::Reset { qubit, random_flip });
            }
            _ => unreachable!("is_static_clifford_circuit checked"),
        }
        Ok(())
    };

    for (k, op) in circuit.ops().iter().enumerate() {
        while let Some((_, inst)) = inst_iter.next_if(|(at, _)| *at <= k) {
            push_inst(inst, &mut ref_state, &mut steps)?;
        }
        ref_state.apply(op)?;
        if let Operation::Repeat { body, count } = op {
            if *count > 0 {
                let inner = compile_unitary_steps(body.ops(), has_1q_noise, has_2q_noise)?;
                steps.push(FrameStep::Repeat {
                    body: inner,
                    count: *count,
                });
            }
        } else {
            let fgate = compile_frame_gate(op)?;
            let qubits = op.qubits();
            let fnoise = if qubits.len() == 2 && has_2q_noise {
                Some(FrameNoise::TwoQ([qubits[0], qubits[1]]))
            } else if has_1q_noise && !qubits.is_empty() {
                Some(FrameNoise::OneQ(qubits))
            } else {
                None
            };
            steps.push(FrameStep::Gate(fgate, fnoise));
        }
    }
    for (_, inst) in inst_iter {
        push_inst(inst, &mut ref_state, &mut steps)?;
    }

    if shots == 0 {
        return Ok(BTreeMap::new());
    }

    // 2. Propagate 64 shots per u64 word in parallel across Rayon chunks.
    let n_qubits = initial.n_qubits();
    let n_clbits = circuit.n_clbits();
    let n_chunks = shots.div_ceil(64);
    let base_seed: u64 = rng.random();

    let run_chunk = |chunk_idx: usize| -> BTreeMap<u64, usize> {
        let start = chunk_idx * 64;
        let chunk = (shots - start).min(64);
        let mut crng = ChunkRng::from_chunk(base_seed, chunk_idx);
        let mut fx = vec![0u64; n_qubits];
        let mut fz = vec![0u64; n_qubits];
        let mut clbits = vec![0u64; n_clbits];

        fn exec_steps(
            steps: &[FrameStep],
            noise: Option<&PreparedPauliNoise>,
            chunk: usize,
            fx: &mut [u64],
            fz: &mut [u64],
            clbits: &mut [u64],
            crng: &mut ChunkRng,
        ) {
            for step in steps {
                match step {
                    FrameStep::Repeat { body, count } => {
                        for _ in 0..*count {
                            exec_steps(body, noise, chunk, fx, fz, clbits, crng);
                        }
                    }
                    FrameStep::Gate(fgate, fnoise) => {
                        match fgate {
                            FrameGate::Noop => {}
                            FrameGate::H(q) => std::mem::swap(&mut fx[*q], &mut fz[*q]),
                            FrameGate::S(q) => fz[*q] ^= fx[*q],
                            FrameGate::Sx(q) => fx[*q] ^= fz[*q],
                            FrameGate::Cx(c, t) => {
                                fx[*t] ^= fx[*c];
                                fz[*c] ^= fz[*t];
                            }
                            FrameGate::Cz(a, b) => {
                                fz[*a] ^= fx[*b];
                                fz[*b] ^= fx[*a];
                            }
                            FrameGate::Cy(c, t) => {
                                fz[*t] ^= fx[*t];
                                fx[*t] ^= fx[*c];
                                fz[*c] ^= fz[*t];
                                fz[*t] ^= fx[*t];
                            }
                            FrameGate::Swap(a, b) => {
                                fx.swap(*a, *b);
                                fz.swap(*a, *b);
                            }
                            FrameGate::Symp1(q, xx, xz, zx, zz) => {
                                let (ox, oz) = (fx[*q], fz[*q]);
                                fx[*q] = (if *xx { ox } else { 0 }) ^ (if *zx { oz } else { 0 });
                                fz[*q] = (if *xz { ox } else { 0 }) ^ (if *zz { oz } else { 0 });
                            }
                            FrameGate::PauliQuarter(ops) => {
                                let mut ac = 0u64;
                                for &(q, p) in ops {
                                    if matches!(p, Pauli::X | Pauli::Y) {
                                        ac ^= fz[q];
                                    }
                                    if matches!(p, Pauli::Z | Pauli::Y) {
                                        ac ^= fx[q];
                                    }
                                }
                                for &(q, p) in ops {
                                    if matches!(p, Pauli::X | Pauli::Y) {
                                        fx[q] ^= ac;
                                    }
                                    if matches!(p, Pauli::Z | Pauli::Y) {
                                        fz[q] ^= ac;
                                    }
                                }
                            }
                        }
                        if let (Some(n), Some(fn_op)) = (noise, fnoise) {
                            match fn_op {
                                FrameNoise::TwoQ(qs) => {
                                    if let Some(ref ch) = n.two_qubit {
                                        ch.apply_frame(qs, chunk, fx, fz, crng);
                                    }
                                }
                                FrameNoise::OneQ(qs) => {
                                    if let Some(ref ch) = n.one_qubit {
                                        for &q in qs {
                                            ch.apply_frame(&[q], chunk, fx, fz, crng);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    FrameStep::Measure {
                        qubit,
                        clbit,
                        ref_outcome,
                        random_flip,
                    } => {
                        if let Some((xs, zs)) = random_flip {
                            let rbits = crng.next_u64();
                            for &j in xs {
                                fx[j] ^= rbits;
                            }
                            for &j in zs {
                                fz[j] ^= rbits;
                            }
                        }
                        let base = if *ref_outcome { !0u64 } else { 0u64 };
                        let true_out = base ^ fx[*qubit];
                        // Z error on a collapsed computational-basis qubit is a pure global phase.
                        fz[*qubit] = 0;
                        let recorded = if let Some([p01, p10]) = noise.and_then(|n| n.readout) {
                            let mut flip_mask = 0u64;
                            for s in 0..chunk {
                                let b = (true_out >> s) & 1 != 0;
                                let p = if b { p10 } else { p01 };
                                if crng.random::<f64>() < p {
                                    flip_mask |= 1u64 << s;
                                }
                            }
                            true_out ^ flip_mask
                        } else {
                            true_out
                        };
                        clbits[*clbit] = recorded;
                    }
                    FrameStep::Reset { qubit, random_flip } => {
                        if let Some((xs, zs)) = random_flip {
                            let rbits = crng.next_u64();
                            for &j in xs {
                                fx[j] ^= rbits;
                            }
                            for &j in zs {
                                fz[j] ^= rbits;
                            }
                        }
                        fx[*qubit] = 0;
                        fz[*qubit] = 0;
                    }
                }
            }
        }
        exec_steps(
            &steps,
            noise,
            chunk,
            &mut fx,
            &mut fz,
            &mut clbits,
            &mut crng,
        );

        let mut local = BTreeMap::new();
        for s in 0..chunk {
            let mut key = 0u64;
            for (c, &word) in clbits.iter().enumerate() {
                if (word >> s) & 1 != 0 {
                    key |= 1u64 << c;
                }
            }
            *local.entry(key).or_insert(0) += 1;
        }
        local
    };

    if n_chunks <= 2 {
        let mut total = BTreeMap::new();
        for c in 0..n_chunks {
            for (k, v) in run_chunk(c) {
                *total.entry(k).or_insert(0) += v;
            }
        }
        return Ok(total);
    }

    let merged = (0..n_chunks)
        .into_par_iter()
        .map(run_chunk)
        .reduce(BTreeMap::new, |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        });
    Ok(merged)
}
