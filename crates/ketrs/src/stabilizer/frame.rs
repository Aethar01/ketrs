//! 256-shot word-packed SIMD Pauli-frame sampler for static Clifford circuits
//! with optional Pauli noise (using geometric-skip error injection) and
//! asymmetric readout error.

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

/// Number of `u64` lanes per SIMD Pauli-frame block (`4 × 64 = 256` shots).
const LANES: usize = 4;
const BLOCK_SHOTS: usize = 64 * LANES;
type FrameWord = [u64; LANES];

const ZERO_WORD: FrameWord = [0; LANES];
const ALL_ONES: FrameWord = [!0u64; LANES];

#[inline]
fn xor_assign(dst: &mut FrameWord, src: FrameWord) {
    for l in 0..LANES {
        dst[l] ^= src[l];
    }
}

#[inline]
fn xor_words(a: FrameWord, b: FrameWord) -> FrameWord {
    [a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3]]
}

#[inline]
fn set_lane_bit(word: &mut FrameWord, shot: usize) {
    word[shot >> 6] ^= 1u64 << (shot & 63);
}

/// A Pauli channel compiled into cumulative probabilities plus a geometric-skip
/// conditional table for low-error-rate fast injection.
#[derive(Clone)]
pub(crate) struct PreparedPauliChannel {
    /// `(cumulative_prob, paulis)` for all terms (including identity).
    cdf: Vec<(f64, Vec<Pauli>)>,
    /// Total probability of a non-identity Pauli error (`1 - p_identity`).
    p_err: f64,
    /// `1 / ln(1 - p_err)` for exact geometric-skip sampling when `0 < p_err < 0.15`.
    inv_ln_1mp: f64,
    /// Conditional CDF over non-identity Pauli errors only (cumulative sum ends at 1.0).
    non_id_cdf: Vec<(f64, Vec<Pauli>)>,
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
        let mut p_err = 0.0;
        let mut non_id_raw: Vec<(f64, Vec<Pauli>)> = Vec::with_capacity(terms.len());
        for (p, paulis) in terms {
            acc += p;
            let is_id = paulis.iter().all(|&q| q == Pauli::I);
            if !is_id && p > 0.0 {
                p_err += p;
                non_id_raw.push((p, paulis.clone()));
            }
            cdf.push((acc, paulis));
        }
        if let Some(last) = cdf.last_mut() {
            last.0 = 1.0;
        }
        let mut non_id_cdf = Vec::with_capacity(non_id_raw.len());
        if p_err > 0.0 {
            let mut c = 0.0;
            for (p, paulis) in non_id_raw {
                c += p / p_err;
                non_id_cdf.push((c, paulis));
            }
            if let Some(last) = non_id_cdf.last_mut() {
                last.0 = 1.0;
            }
        }
        let inv_ln_1mp = if p_err > 0.0 && p_err < 1.0 {
            1.0 / (-p_err).ln_1p()
        } else {
            0.0
        };
        Ok(PreparedPauliChannel {
            cdf,
            p_err,
            inv_ln_1mp,
            non_id_cdf,
        })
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

    #[inline]
    fn sample_non_id(&self, rng: &mut impl Rng) -> &[Pauli] {
        if self.non_id_cdf.len() == 1 {
            return &self.non_id_cdf[0].1;
        }
        let u: f64 = rng.random();
        for (cum, paulis) in &self.non_id_cdf {
            if u < *cum {
                return paulis;
            }
        }
        &self.non_id_cdf.last().expect("non-empty non-id channel").1
    }

    /// Sample independent Pauli errors across `chunk` (<= 256) shots, XORing
    /// them directly into `fx` and `fz` on `qubits`.
    fn apply_frame(
        &self,
        qubits: &[usize],
        chunk: usize,
        fx: &mut [FrameWord],
        fz: &mut [FrameWord],
        rng: &mut impl Rng,
    ) {
        if self.p_err <= 0.0 || self.non_id_cdf.is_empty() {
            return;
        }
        // Geometric-skip fast path for realistic error rates (p < 15%):
        // O(p * chunk) RNG draws instead of O(chunk), mathematically exact!
        if self.p_err < 0.15 {
            let mut s = 0usize;
            while s < chunk {
                let u = 1.0 - rng.random::<f64>(); // strictly in (0, 1]
                let gap_f = u.ln() * self.inv_ln_1mp;
                if !gap_f.is_finite() || gap_f >= (chunk - s) as f64 {
                    break;
                }
                s += gap_f as usize;
                let paulis = self.sample_non_id(rng);
                for (&q, &p) in qubits.iter().zip(paulis) {
                    match p {
                        Pauli::I => {}
                        Pauli::X => set_lane_bit(&mut fx[q], s),
                        Pauli::Z => set_lane_bit(&mut fz[q], s),
                        Pauli::Y => {
                            set_lane_bit(&mut fx[q], s);
                            set_lane_bit(&mut fz[q], s);
                        }
                    }
                }
                s += 1;
            }
            return;
        }
        for s in 0..chunk {
            let paulis = self.sample(rng);
            for (&q, &p) in qubits.iter().zip(paulis) {
                match p {
                    Pauli::I => {}
                    Pauli::X => set_lane_bit(&mut fx[q], s),
                    Pauli::Z => set_lane_bit(&mut fz[q], s),
                    Pauli::Y => {
                        set_lane_bit(&mut fx[q], s);
                        set_lane_bit(&mut fz[q], s);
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
    pub(crate) readout_inv_ln: f64,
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
        let readout_inv_ln = model
            .readout
            .map(|[p01, p10]| {
                let p_max = p01.max(p10);
                if p_max > 0.0 && p_max < 0.15 {
                    1.0 / (-p_max).ln_1p()
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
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
            readout_inv_ln,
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
/// allowing 256-shot Pauli-frame sampling without dynamic control flow.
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

/// Fast SplitMix64 PRNG with hashed per-chunk seeding so independent 256-shot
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
/// error) using 256-shot SIMD-packed Pauli-frame propagation in parallel,
/// returning `u64`-packed counts (for `n_clbits <= 64`).
pub(crate) fn sample_pauli_frame(
    initial: &StabilizerState,
    circuit: &Circuit,
    noise: Option<&PreparedPauliNoise>,
    shots: usize,
    rng: &mut impl Rng,
) -> Result<BTreeMap<u64, usize>, Error> {
    if circuit.n_clbits() > 64 {
        return Err(Error::InvalidArgument(
            "u64 outcome counts need at most 64 classical bits; use sample_circuit_counts for arbitrary width".into(),
        ));
    }
    let keys = sample_pauli_frame_keys(initial, circuit, noise, shots, rng)?;
    Ok(keys
        .into_iter()
        .map(|(k, v)| match k {
            crate::trajectory::BitKey::Small(u) => (u, v),
            crate::trajectory::BitKey::Wide(_) => unreachable!("n_clbits <= 64"),
        })
        .collect())
}

/// Sample a static Clifford circuit (optionally with Pauli noise + readout
/// error) using 256-shot SIMD-packed Pauli-frame propagation in parallel,
/// returning bitstring counts (`bit 0` rightmost) for any number of classical bits.
pub(crate) fn sample_pauli_frame_counts(
    initial: &StabilizerState,
    circuit: &Circuit,
    noise: Option<&PreparedPauliNoise>,
    shots: usize,
    rng: &mut impl Rng,
) -> Result<BTreeMap<String, usize>, Error> {
    let n_clbits = circuit.n_clbits();
    let keys = sample_pauli_frame_keys(initial, circuit, noise, shots, rng)?;
    Ok(keys
        .into_iter()
        .map(|(k, v)| (k.to_bitstring(n_clbits), v))
        .collect())
}

fn sample_pauli_frame_keys(
    initial: &StabilizerState,
    circuit: &Circuit,
    noise: Option<&PreparedPauliNoise>,
    shots: usize,
    rng: &mut impl Rng,
) -> Result<BTreeMap<crate::trajectory::BitKey, usize>, Error> {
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

    // Leading noiseless gates before the first non-zero frame source (gate noise
    // or a measurement/reset) act on an all-zero Pauli frame and are exact
    // no-ops for every shot. Trimming them lets noiseless terminal-measurement
    // circuits skip all gate propagation per shot.
    let has_gate_noise = has_1q_noise || has_2q_noise;
    let first_active = if has_gate_noise {
        0
    } else {
        steps
            .iter()
            .position(|step| matches!(step, FrameStep::Measure { .. } | FrameStep::Reset { .. }))
            .unwrap_or(steps.len())
    };
    let active_steps = &steps[first_active..];

    if shots == 0 {
        return Ok(BTreeMap::new());
    }

    // 2. Propagate 256 shots per SIMD block (`[u64; 4]`) in parallel across Rayon chunks.
    let n_qubits = initial.n_qubits();
    let n_clbits = circuit.n_clbits();
    let n_chunks = shots.div_ceil(BLOCK_SHOTS);
    let base_seed: u64 = rng.random();

    let run_chunk = |chunk_idx: usize| -> Vec<(crate::trajectory::BitKey, usize)> {
        let start = chunk_idx * BLOCK_SHOTS;
        let chunk = (shots - start).min(BLOCK_SHOTS);
        let mut crng = ChunkRng::from_chunk(base_seed, chunk_idx);
        let mut fx = vec![ZERO_WORD; n_qubits];
        let mut fz = vec![ZERO_WORD; n_qubits];
        let mut clbits = vec![ZERO_WORD; n_clbits];

        fn exec_steps(
            steps: &[FrameStep],
            noise: Option<&PreparedPauliNoise>,
            chunk: usize,
            fx: &mut [FrameWord],
            fz: &mut [FrameWord],
            clbits: &mut [FrameWord],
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
                            FrameGate::S(q) => xor_assign(&mut fz[*q], fx[*q]),
                            FrameGate::Sx(q) => xor_assign(&mut fx[*q], fz[*q]),
                            FrameGate::Cx(c, t) => {
                                let fc = fx[*c];
                                xor_assign(&mut fx[*t], fc);
                                let zt = fz[*t];
                                xor_assign(&mut fz[*c], zt);
                            }
                            FrameGate::Cz(a, b) => {
                                let xa = fx[*a];
                                let xb = fx[*b];
                                xor_assign(&mut fz[*a], xb);
                                xor_assign(&mut fz[*b], xa);
                            }
                            FrameGate::Cy(c, t) => {
                                let xt0 = fx[*t];
                                xor_assign(&mut fz[*t], xt0);
                                let xc = fx[*c];
                                xor_assign(&mut fx[*t], xc);
                                let zt = fz[*t];
                                xor_assign(&mut fz[*c], zt);
                                let xt1 = fx[*t];
                                xor_assign(&mut fz[*t], xt1);
                            }
                            FrameGate::Swap(a, b) => {
                                fx.swap(*a, *b);
                                fz.swap(*a, *b);
                            }
                            FrameGate::Symp1(q, xx, xz, zx, zz) => {
                                let (ox, oz) = (fx[*q], fz[*q]);
                                fx[*q] = xor_words(
                                    if *xx { ox } else { ZERO_WORD },
                                    if *zx { oz } else { ZERO_WORD },
                                );
                                fz[*q] = xor_words(
                                    if *xz { ox } else { ZERO_WORD },
                                    if *zz { oz } else { ZERO_WORD },
                                );
                            }
                            FrameGate::PauliQuarter(ops) => {
                                let mut ac = ZERO_WORD;
                                for &(q, p) in ops {
                                    if matches!(p, Pauli::X | Pauli::Y) {
                                        xor_assign(&mut ac, fz[q]);
                                    }
                                    if matches!(p, Pauli::Z | Pauli::Y) {
                                        xor_assign(&mut ac, fx[q]);
                                    }
                                }
                                for &(q, p) in ops {
                                    if matches!(p, Pauli::X | Pauli::Y) {
                                        xor_assign(&mut fx[q], ac);
                                    }
                                    if matches!(p, Pauli::Z | Pauli::Y) {
                                        xor_assign(&mut fz[q], ac);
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
                            let rbits: FrameWord = [
                                crng.next_u64(),
                                crng.next_u64(),
                                crng.next_u64(),
                                crng.next_u64(),
                            ];
                            for &j in xs {
                                xor_assign(&mut fx[j], rbits);
                            }
                            for &j in zs {
                                xor_assign(&mut fz[j], rbits);
                            }
                        }
                        let base = if *ref_outcome { ALL_ONES } else { ZERO_WORD };
                        let true_out = xor_words(base, fx[*qubit]);
                        // Z error on a collapsed computational-basis qubit is a pure global phase.
                        fz[*qubit] = ZERO_WORD;
                        let recorded = if let Some([p01, p10]) = noise.and_then(|n| n.readout) {
                            let mut flip_mask = ZERO_WORD;
                            let p_max = p01.max(p10);
                            if p_max > 0.0 && p_max < 0.15 {
                                let inv_ln = noise.unwrap().readout_inv_ln;
                                let mut s = 0usize;
                                while s < chunk {
                                    let u = 1.0 - crng.random::<f64>();
                                    let gap_f = u.ln() * inv_ln;
                                    if !gap_f.is_finite() || gap_f >= (chunk - s) as f64 {
                                        break;
                                    }
                                    s += gap_f as usize;
                                    let b = ((true_out[s >> 6] >> (s & 63)) & 1) != 0;
                                    let p = if b { p10 } else { p01 };
                                    if p >= p_max || crng.random::<f64>() * p_max < p {
                                        set_lane_bit(&mut flip_mask, s);
                                    }
                                    s += 1;
                                }
                            } else if p_max > 0.0 {
                                for s in 0..chunk {
                                    let b = ((true_out[s >> 6] >> (s & 63)) & 1) != 0;
                                    let p = if b { p10 } else { p01 };
                                    if crng.random::<f64>() < p {
                                        set_lane_bit(&mut flip_mask, s);
                                    }
                                }
                            }
                            xor_words(true_out, flip_mask)
                        } else {
                            true_out
                        };
                        clbits[*clbit] = recorded;
                    }
                    FrameStep::Reset { qubit, random_flip } => {
                        if let Some((xs, zs)) = random_flip {
                            let rbits: FrameWord = [
                                crng.next_u64(),
                                crng.next_u64(),
                                crng.next_u64(),
                                crng.next_u64(),
                            ];
                            for &j in xs {
                                xor_assign(&mut fx[j], rbits);
                            }
                            for &j in zs {
                                xor_assign(&mut fz[j], rbits);
                            }
                        }
                        fx[*qubit] = ZERO_WORD;
                        fz[*qubit] = ZERO_WORD;
                    }
                }
            }
        }
        exec_steps(
            active_steps,
            noise,
            chunk,
            &mut fx,
            &mut fz,
            &mut clbits,
            &mut crng,
        );

        if n_clbits <= 64 {
            let mut keys = [0u64; BLOCK_SHOTS];
            for (c, words) in clbits.iter().enumerate() {
                let cbit = 1u64 << c;
                for (lane, &word) in words.iter().enumerate() {
                    let base = lane * 64;
                    if base >= chunk {
                        break;
                    }
                    let valid = (chunk - base).min(64);
                    let mut w = if valid < 64 {
                        word & ((1u64 << valid) - 1)
                    } else {
                        word
                    };
                    while w != 0 {
                        let s = w.trailing_zeros() as usize;
                        keys[base + s] |= cbit;
                        w &= w - 1;
                    }
                }
            }
            let slice = &mut keys[..chunk];
            slice.sort_unstable();
            let mut rle = Vec::with_capacity(chunk.min(64));
            let mut i = 0;
            while i < slice.len() {
                let k = slice[i];
                let mut j = i + 1;
                while j < slice.len() && slice[j] == k {
                    j += 1;
                }
                rle.push((crate::trajectory::BitKey::Small(k), j - i));
                i = j;
            }
            rle
        } else {
            let n_words = n_clbits.div_ceil(64);
            let mut keys = vec![0u64; chunk * n_words];
            for (c, words) in clbits.iter().enumerate() {
                let w_idx = c >> 6;
                let cbit = 1u64 << (c & 63);
                for (lane, &word) in words.iter().enumerate() {
                    let base = lane * 64;
                    if base >= chunk {
                        break;
                    }
                    let valid = (chunk - base).min(64);
                    let mut w = if valid < 64 {
                        word & ((1u64 << valid) - 1)
                    } else {
                        word
                    };
                    while w != 0 {
                        let s = w.trailing_zeros() as usize;
                        keys[(base + s) * n_words + w_idx] |= cbit;
                        w &= w - 1;
                    }
                }
            }
            let mut order: Vec<usize> = (0..chunk).collect();
            order.sort_unstable_by(|&a, &b| {
                keys[a * n_words..(a + 1) * n_words].cmp(&keys[b * n_words..(b + 1) * n_words])
            });
            let mut rle = Vec::with_capacity(chunk.min(64));
            let mut i = 0;
            while i < order.len() {
                let first = &keys[order[i] * n_words..(order[i] + 1) * n_words];
                let mut j = i + 1;
                while j < order.len()
                    && &keys[order[j] * n_words..(order[j] + 1) * n_words] == first
                {
                    j += 1;
                }
                rle.push((
                    crate::trajectory::BitKey::Wide(first.to_vec().into_boxed_slice()),
                    j - i,
                ));
                i = j;
            }
            rle
        }
    };

    let merge_into = |total: &mut BTreeMap<crate::trajectory::BitKey, usize>,
                      rle: Vec<(crate::trajectory::BitKey, usize)>| {
        for (k, v) in rle {
            *total.entry(k).or_insert(0) += v;
        }
    };

    if n_chunks <= 2 {
        let mut total = BTreeMap::new();
        for c in 0..n_chunks {
            merge_into(&mut total, run_chunk(c));
        }
        return Ok(total);
    }

    let chunks: Vec<Vec<(crate::trajectory::BitKey, usize)>> =
        (0..n_chunks).into_par_iter().map(run_chunk).collect();
    let mut total = BTreeMap::new();
    for rle in chunks {
        merge_into(&mut total, rle);
    }
    Ok(total)
}
