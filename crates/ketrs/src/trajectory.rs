//! Following circuits with measurement, reset and classical control on any
//! engine.
//!
//! Each engine implements [`Trajectory`]: running a unitary piece,
//! measuring a qubit, and sampling. [`run_trajectory`] follows one random
//! history; [`sample_circuit`] counts outcomes over many. On deterministic
//! engines it follows each distinct history once with its share of the
//! shots (see [`branch`]), sampling measurements after the last control
//! flow from the final state.

use crate::circuit::Circuit;
use crate::classical::{Expr, Instruction, Piece};
use crate::error::Error;
use crate::gate::Gate;
use rand::{Rng, RngCore};
use rand_distr::{Binomial, Distribution};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::rc::Rc;

/// Passes of one `while` loop after which a trajectory gives up, rather
/// than hang on a condition that never fails.
const MAX_LOOP_PASSES: usize = 1_000_000;

/// Maximum per-trajectory state size (bytes) for running independent
/// non-deterministic shots in parallel (up to ~17q `C64`). Larger states run
/// shots sequentially reusing one state buffer so inner Rayon kernels use all
/// cores with 1× memory and no nested-Rayon contention.
const PARALLEL_SHOT_MAX_STATE_BYTES: usize = 2 << 20;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Fast, deterministic per-shot PRNG (`xoshiro256++` seeded via `SplitMix64`)
/// so parallel noisy trajectories are reproducible from the caller's RNG
/// regardless of thread count.
struct ShotRng {
    s: [u64; 4],
}

impl ShotRng {
    fn from_seed(base_seed: u64, shot: u64) -> Self {
        let mut z = splitmix64(base_seed)
            ^ splitmix64(shot.wrapping_add(1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        let mut next = || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            splitmix64(z)
        };
        ShotRng {
            s: [next(), next(), next(), next()],
        }
    }
}

impl RngCore for ShotRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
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

/// What an engine needs to follow a circuit's random history.
pub(crate) trait Trajectory: Sized + Send + Sync {
    /// Whether running gates is deterministic, so that shots can share
    /// their simulation until their outcomes differ. Not so for noisy
    /// trajectories.
    const DETERMINISTIC: bool = true;

    fn n_qubits(&self) -> usize;
    /// Approximate size of one trajectory's state in bytes, used to decide
    /// whether independent shots may be duplicated across threads.
    fn state_bytes(&self) -> usize {
        0
    }
    /// Run a circuit of gates only.
    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error>;
    /// Run the circuit's gates as part of a trajectory, with any noise.
    fn run_gates_in<R: Rng>(&mut self, gates: &Circuit, _rng: &mut R) -> Result<(), Error> {
        self.run_gates(gates)
    }
    /// Apply Pauli X to `qubit`, used by `Reset` after collapsing to `|1⟩`.
    fn flip_qubit(&mut self, qubit: usize) -> Result<(), Error> {
        let mut flip = Circuit::new(self.n_qubits());
        flip.gate(Gate::X, qubit);
        self.run_gates(&flip)
    }
    /// The bit recorded for a measurement with `outcome`: the outcome
    /// itself unless reading it out can fail.
    fn record<R: Rng>(&self, outcome: bool, _rng: &mut R) -> bool {
        outcome
    }
    /// Measure `qubit`, collapsing the state, and return the outcome.
    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error>;
    /// `(weight with qubit = 1, total weight)`.
    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error>;
    /// Project `qubit` onto `outcome` and renormalise, given its `weights`
    /// from [`qubit_weights`](Self::qubit_weights) on this state or the one
    /// it duplicates, unchanged since.
    fn collapse(&mut self, qubit: usize, outcome: bool, weights: (f64, f64)) -> Result<(), Error>;
    /// An independent copy, for another shot.
    fn duplicate(&self) -> Result<Self, Error>;
    /// Overwrite `self` with `source`, reusing allocated buffers where possible.
    fn copy_from(&mut self, source: &Self) -> Result<(), Error> {
        *self = source.duplicate()?;
        Ok(())
    }
    /// For each of `shots` samples of every qubit, the values of `qubits`
    /// packed with `qubits[k]` at bit `k`. The state is unchanged.
    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error>;
}

/// Run `circuit` on `engine` following one random history; returns the
/// classical bits (all starting at 0) as the circuit left them.
pub(crate) fn run_trajectory<E: Trajectory, R: Rng>(
    engine: &mut E,
    circuit: &Circuit,
    rng: &mut R,
) -> Result<Vec<bool>, Error> {
    check_runnable(engine, circuit)?;
    let mut clbits = vec![false; circuit.n_clbits()];
    top_level(follow(engine, &circuit.pieces(), &mut clbits, rng)?)?;
    Ok(clbits)
}

/// Outcome key for classical bitstrings of arbitrary width.
/// Uses a zero-allocation `u64` when `n_clbits <= 64` and packed little-endian
/// `u64` words otherwise.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BitKey {
    Small(u64),
    Wide(Box<[u64]>),
}

impl BitKey {
    pub(crate) fn from_clbits(clbits: &[bool]) -> Self {
        if clbits.len() <= 64 {
            BitKey::Small(pack_bits(clbits))
        } else {
            let mut words = vec![0u64; clbits.len().div_ceil(64)].into_boxed_slice();
            for (c, &b) in clbits.iter().enumerate() {
                if b {
                    words[c >> 6] |= 1u64 << (c & 63);
                }
            }
            BitKey::Wide(words)
        }
    }

    pub(crate) fn to_bitstring(&self, n_clbits: usize) -> String {
        let mut s = String::with_capacity(n_clbits);
        match self {
            BitKey::Small(bits) => {
                for c in (0..n_clbits).rev() {
                    s.push(if (bits >> c) & 1 == 1 { '1' } else { '0' });
                }
            }
            BitKey::Wide(words) => {
                for c in (0..n_clbits).rev() {
                    let bit = (words[c >> 6] >> (c & 63)) & 1;
                    s.push(if bit == 1 { '1' } else { '0' });
                }
            }
        }
        s
    }

    fn as_u64(&self) -> u64 {
        match self {
            BitKey::Small(v) => *v,
            BitKey::Wide(_) => unreachable!("as_u64 only called when n_clbits <= 64"),
        }
    }
}

/// Run `circuit` from `engine`'s state `shots` times, counting each final
/// value of the classical bits (classical bit 0 least significant).
pub(crate) fn sample_circuit<E: Trajectory, R: Rng>(
    engine: &E,
    circuit: &Circuit,
    shots: usize,
    rng: &mut R,
) -> Result<BTreeMap<u64, usize>, Error> {
    check_runnable(engine, circuit)?;
    if circuit.n_clbits() > 64 {
        return Err(Error::InvalidArgument(
            "u64 outcome counts need at most 64 classical bits; use sample_circuit_counts for arbitrary width".into(),
        ));
    }
    let keys = sample_circuit_keys(engine, circuit, shots, rng)?;
    Ok(keys.into_iter().map(|(k, v)| (k.as_u64(), v)).collect())
}

/// Run `circuit` from `engine`'s state `shots` times, returning bitstring
/// counts (`bit 0` rightmost) for any number of classical bits.
pub(crate) fn sample_circuit_counts<E: Trajectory, R: Rng>(
    engine: &E,
    circuit: &Circuit,
    shots: usize,
    rng: &mut R,
) -> Result<BTreeMap<String, usize>, Error> {
    let n_clbits = circuit.n_clbits();
    let keys = sample_circuit_keys(engine, circuit, shots, rng)?;
    Ok(keys
        .into_iter()
        .map(|(k, v)| (k.to_bitstring(n_clbits), v))
        .collect())
}

fn sample_circuit_keys<E: Trajectory, R: Rng>(
    engine: &E,
    circuit: &Circuit,
    shots: usize,
    rng: &mut R,
) -> Result<BTreeMap<BitKey, usize>, Error> {
    check_runnable(engine, circuit)?;
    let mut counts = BTreeMap::new();
    if shots == 0 {
        return Ok(counts);
    }
    let pieces = circuit.pieces();
    if !E::DETERMINISTIC {
        let n_clbits = circuit.n_clbits();
        let base_seed: u64 = rng.random();
        if shots == 1 || engine.state_bytes() > PARALLEL_SHOT_MAX_STATE_BYTES {
            let mut state = engine.duplicate()?;
            let mut clbits = vec![false; n_clbits];
            for shot in 0..shots {
                if shot > 0 {
                    state.copy_from(engine)?;
                    clbits.fill(false);
                }
                let mut shot_rng = ShotRng::from_seed(base_seed, shot as u64);
                top_level(follow(&mut state, &pieces, &mut clbits, &mut shot_rng)?)?;
                *counts.entry(BitKey::from_clbits(&clbits)).or_insert(0) += 1;
            }
            return Ok(counts);
        }
        return (0..shots)
            .into_par_iter()
            .fold(
                || {
                    (
                        None::<(E, Vec<bool>)>,
                        Ok::<BTreeMap<BitKey, usize>, Error>(BTreeMap::new()),
                    )
                },
                |(mut buf, mut res), shot| {
                    if res.is_err() {
                        return (buf, res);
                    }
                    let step: Result<BitKey, Error> = (|| {
                        let (state, clbits) = match &mut buf {
                            Some((state, clbits)) => {
                                state.copy_from(engine)?;
                                clbits.fill(false);
                                (state, clbits)
                            }
                            None => {
                                let state = engine.duplicate()?;
                                let clbits = vec![false; n_clbits];
                                let (state, clbits) = buf.insert((state, clbits));
                                (state, clbits)
                            }
                        };
                        let mut shot_rng = ShotRng::from_seed(base_seed, shot as u64);
                        top_level(follow(state, &pieces, clbits, &mut shot_rng)?)?;
                        Ok(BitKey::from_clbits(clbits))
                    })();
                    match step {
                        Ok(bits) => {
                            if let Ok(map) = &mut res {
                                *map.entry(bits).or_insert(0) += 1;
                            }
                        }
                        Err(e) => res = Err(e),
                    }
                    (buf, res)
                },
            )
            .map(|(_, res)| res)
            .try_reduce(BTreeMap::new, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                Ok(a)
            });
    }
    let tail = tail_start(&pieces);
    let mut frames = vec![Frame::block(pieces)];
    let mut clbits = vec![false; circuit.n_clbits()];
    let mut state = engine.duplicate()?;
    branch(
        &mut state,
        &mut clbits,
        &mut frames,
        tail,
        shots,
        &mut counts,
        rng,
    )?;
    Ok(counts)
}

/// Classical bits as an integer, bit 0 least significant.
fn pack_bits(clbits: &[bool]) -> u64 {
    clbits
        .iter()
        .enumerate()
        .fold(0u64, |acc, (c, &b)| acc | (b as u64) << c)
}

fn check_runnable<E: Trajectory>(engine: &E, circuit: &Circuit) -> Result<(), Error> {
    if circuit.n_qubits() != engine.n_qubits() {
        return Err(Error::QubitCountMismatch {
            expected: engine.n_qubits(),
            found: circuit.n_qubits(),
        });
    }
    if circuit.n_parameters() > 0 {
        return Err(Error::InvalidArgument(format!(
            "circuit has {} unbound parameters; call bind first",
            circuit.n_parameters()
        )));
    }
    Ok(())
}

/// How a block ended: normally, or by `break` or `continue`, which pass up
/// through `if` branches to the innermost loop.
#[derive(Clone, Copy, PartialEq)]
enum Flow {
    Normal,
    Break,
    Continue,
}

/// A whole circuit must not end its trajectory with a stray `break`.
fn top_level(flow: Flow) -> Result<(), Error> {
    match flow {
        Flow::Normal => Ok(()),
        _ => Err(Error::InvalidArgument(
            "`break` or `continue` outside a loop".into(),
        )),
    }
}

fn follow<E: Trajectory, R: Rng>(
    engine: &mut E,
    pieces: &[Piece<'_>],
    clbits: &mut [bool],
    rng: &mut R,
) -> Result<Flow, Error> {
    for piece in pieces {
        match piece {
            Piece::Gates(gates) => engine.run_gates_in(gates, rng)?,
            Piece::Instruction(Instruction::Measure { qubit, clbit }) => {
                let outcome = engine.measure_qubit(*qubit, rng)?;
                clbits[*clbit] = engine.record(outcome, rng);
            }
            Piece::Instruction(Instruction::Assign { clbit, value }) => {
                clbits[*clbit] = value.holds(clbits);
            }
            Piece::Instruction(Instruction::Reset { qubit }) => {
                if engine.measure_qubit(*qubit, rng)? {
                    engine.flip_qubit(*qubit)?;
                }
            }
            Piece::Instruction(Instruction::IfElse {
                condition,
                then,
                otherwise,
            }) => {
                let branch = if condition.holds(clbits) {
                    then
                } else {
                    otherwise
                };
                let flow = follow(engine, &branch.pieces(), clbits, rng)?;
                if flow != Flow::Normal {
                    return Ok(flow);
                }
            }
            Piece::Instruction(Instruction::While { condition, body }) => {
                let pieces = body.pieces();
                let mut passes = 0;
                while condition.holds(clbits) {
                    if passes == MAX_LOOP_PASSES {
                        return Err(runaway_loop());
                    }
                    passes += 1;
                    if follow(engine, &pieces, clbits, rng)? == Flow::Break {
                        break;
                    }
                }
            }
            Piece::Instruction(Instruction::For { passes }) => {
                for body in passes {
                    if follow(engine, &body.pieces(), clbits, rng)? == Flow::Break {
                        break;
                    }
                }
            }
            Piece::Instruction(Instruction::Break) => return Ok(Flow::Break),
            Piece::Instruction(Instruction::Continue) => return Ok(Flow::Continue),
        }
    }
    Ok(Flow::Normal)
}

/// A block of pieces a path is running, and where it is in it.
#[derive(Clone)]
struct Frame<'a> {
    pieces: Rc<[Piece<'a>]>,
    next: usize,
    kind: Kind<'a>,
}

#[derive(Clone)]
enum Kind<'a> {
    /// A whole circuit or an `if` branch: done once its pieces are.
    Block,
    /// A `while` body on its `passes`th pass, tested again after each.
    While { condition: &'a Expr, passes: usize },
    /// A `for` body, with the passes still to come.
    For { rest: &'a [Circuit] },
}

impl<'a> Frame<'a> {
    fn new(pieces: Vec<Piece<'a>>, kind: Kind<'a>) -> Self {
        Frame {
            pieces: pieces.into(),
            next: 0,
            kind,
        }
    }

    fn block(pieces: Vec<Piece<'a>>) -> Self {
        Self::new(pieces, Kind::Block)
    }

    fn is_loop(&self) -> bool {
        !matches!(self.kind, Kind::Block)
    }
}

/// Follow `shots` shots from `state`, `clbits` and the position `frames`
/// (innermost block last) to the end of the circuit, adding their final
/// bits to `counts`. From the top-level piece `tail` on, the circuit only
/// measures and assigns.
///
/// At a measurement or reset whose outcome is random, the shots split
/// between its outcomes by a binomial draw, the same distribution as
/// measuring each shot. The smaller share follows a copy of the state
/// first, by recursion, and the larger then continues here, so at most
/// `log₂ shots` copies live at once. Each outcome with shots is followed
/// once, so no more paths are simulated than there are shots.
fn branch<E: Trajectory, R: Rng>(
    state: &mut E,
    clbits: &mut [bool],
    frames: &mut Vec<Frame<'_>>,
    tail: usize,
    mut shots: usize,
    counts: &mut BTreeMap<BitKey, usize>,
    rng: &mut R,
) -> Result<(), Error> {
    loop {
        let top_level = frames.len() == 1;
        let Some(frame) = frames.last_mut() else {
            *counts.entry(BitKey::from_clbits(clbits)).or_insert(0) += shots;
            return Ok(());
        };
        if frame.next == frame.pieces.len() {
            // The block ended normally: go round its loop again or leave.
            match &mut frame.kind {
                Kind::Block => {
                    frames.pop();
                }
                Kind::While { condition, passes } => {
                    if condition.holds(clbits) {
                        if *passes == MAX_LOOP_PASSES {
                            return Err(runaway_loop());
                        }
                        *passes += 1;
                        frame.next = 0;
                    } else {
                        frames.pop();
                    }
                }
                Kind::For { rest } => match rest.split_first() {
                    Some((body, rest)) => *frame = Frame::new(body.pieces(), Kind::For { rest }),
                    None => {
                        frames.pop();
                    }
                },
            }
            continue;
        }
        // Reached once per path, so the tail is scanned once per path.
        if top_level
            && frame.next == tail
            && sample_tail(
                state,
                clbits,
                &frame.pieces[frame.next..],
                shots,
                counts,
                rng,
            )?
        {
            return Ok(());
        }
        let pieces = Rc::clone(&frame.pieces);
        frame.next += 1;
        let instruction = match &pieces[frame.next - 1] {
            Piece::Gates(gates) => {
                state.run_gates(gates)?;
                continue;
            }
            Piece::Instruction(instruction) => *instruction,
        };
        // A measurement records its outcome in a bit; a reset doesn't.
        let measured = match instruction {
            Instruction::Measure { qubit, clbit } => Some((*qubit, Some(*clbit))),
            Instruction::Reset { qubit } => Some((*qubit, None)),
            _ => None,
        };
        if let Some((qubit, clbit)) = measured {
            let weights = state.qubit_weights(qubit)?;
            let ones = binomial(shots, weights.0 / weights.1, rng);
            // Settle a path on `outcome`: collapse, record the bit or
            // flip a reset qubit back to |0⟩.
            let settle = |state: &mut E, clbits: &mut [bool], outcome: bool| {
                state.collapse(qubit, outcome, weights)?;
                match clbit {
                    Some(c) => clbits[c] = outcome,
                    None if outcome => state.flip_qubit(qubit)?,
                    None => {}
                }
                Ok::<_, Error>(())
            };
            let zeros = shots - ones;
            if ones > 0 && zeros > 0 {
                let (fork, n_fork) = if ones <= zeros {
                    (true, ones)
                } else {
                    (false, zeros)
                };
                let mut other = state.duplicate()?;
                let mut other_bits = clbits.to_vec();
                settle(&mut other, &mut other_bits, fork)?;
                branch(
                    &mut other,
                    &mut other_bits,
                    &mut frames.clone(),
                    tail,
                    n_fork,
                    counts,
                    rng,
                )?;
                drop(other);
                shots -= n_fork;
                settle(state, clbits, !fork)?;
            } else {
                settle(state, clbits, ones > 0)?;
            }
            continue;
        }
        match instruction {
            Instruction::Measure { .. } | Instruction::Reset { .. } => {
                unreachable!("handled above")
            }
            Instruction::Assign { clbit, value } => clbits[*clbit] = value.holds(clbits),
            Instruction::IfElse {
                condition,
                then,
                otherwise,
            } => {
                let taken = if condition.holds(clbits) {
                    then
                } else {
                    otherwise
                };
                frames.push(Frame::block(taken.pieces()));
            }
            Instruction::While { condition, body } => {
                if condition.holds(clbits) {
                    frames.push(Frame::new(
                        body.pieces(),
                        Kind::While {
                            condition,
                            passes: 1,
                        },
                    ));
                }
            }
            Instruction::For { passes } => {
                if let Some((body, rest)) = passes.split_first() {
                    frames.push(Frame::new(body.pieces(), Kind::For { rest }));
                }
            }
            Instruction::Break => {
                // Leave every block up to and including the innermost loop.
                let depth = innermost_loop(frames)?;
                frames.truncate(depth);
            }
            Instruction::Continue => {
                // End the innermost loop's pass, as though its body ran out.
                let depth = innermost_loop(frames)?;
                frames.truncate(depth + 1);
                let frame = &mut frames[depth];
                frame.next = frame.pieces.len();
            }
        }
    }
}

/// The index in `frames` of the innermost loop.
fn innermost_loop(frames: &[Frame<'_>]) -> Result<usize, Error> {
    frames
        .iter()
        .rposition(Frame::is_loop)
        .ok_or_else(|| Error::InvalidArgument("`break` or `continue` outside a loop".into()))
}

fn runaway_loop() -> Error {
    Error::NotConverged(format!(
        "a while loop ran {MAX_LOOP_PASSES} times without its condition failing"
    ))
}

/// How many of `n` shots measure 1 with probability `p`: a binomial draw,
/// in constant time however many shots there are.
fn binomial<R: Rng>(n: usize, p: f64, rng: &mut R) -> usize {
    if p <= 0.0 {
        0
    } else if p >= 1.0 {
        n
    } else {
        Binomial::new(n as u64, p).expect("0 < p < 1").sample(rng) as usize
    }
}

/// Where the top-level `pieces` end in nothing but measurements and
/// assignments.
fn tail_start(pieces: &[Piece<'_>]) -> usize {
    pieces
        .iter()
        .rposition(|piece| {
            !matches!(
                piece,
                Piece::Instruction(Instruction::Measure { .. } | Instruction::Assign { .. })
            )
        })
        .map_or(0, |last| last + 1)
}

/// If `rest`, the end of the whole circuit, only measures and assigns,
/// finish the path's `shots` by sampling the measured qubits from `state`
/// (unchanged by measuring them, since no gate follows) and return true.
fn sample_tail<E: Trajectory, R: Rng>(
    state: &mut E,
    clbits: &[bool],
    rest: &[Piece<'_>],
    shots: usize,
    counts: &mut BTreeMap<BitKey, usize>,
    rng: &mut R,
) -> Result<bool, Error> {
    let mut qubits = Vec::new();
    for piece in rest {
        match piece {
            Piece::Instruction(Instruction::Measure { qubit, .. }) => {
                if !qubits.contains(qubit) {
                    qubits.push(*qubit);
                }
            }
            Piece::Instruction(Instruction::Assign { .. }) => {}
            _ => return Ok(false),
        }
    }
    if qubits.is_empty() || qubits.len() > 64 {
        return Ok(false);
    }
    let mut samples = BTreeMap::new();
    for sample in state.sample_qubits(shots, &qubits, rng)? {
        *samples.entry(sample).or_insert(0) += 1;
    }
    for (sample, n) in samples {
        let mut bits = clbits.to_vec();
        for piece in rest {
            match piece {
                Piece::Instruction(Instruction::Measure { qubit, clbit }) => {
                    let k = qubits.iter().position(|q| q == qubit).expect("listed");
                    bits[*clbit] = sample >> k & 1 == 1;
                }
                Piece::Instruction(Instruction::Assign { clbit, value }) => {
                    bits[*clbit] = value.holds(&bits);
                }
                _ => unreachable!("checked above"),
            }
        }
        *counts.entry(BitKey::from_clbits(&bits)).or_insert(0) += n;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shot_rng_does_not_collide_at_zero_seed() {
        let mut r0 = ShotRng::from_seed(0, 0);
        let mut r1 = ShotRng::from_seed(0, 1);
        for w0 in r0.s {
            assert!(
                !r1.s.contains(&w0),
                "shared state word between shot 0 and 1"
            );
        }
        assert_ne!(r0.next_u64(), r1.next_u64());
    }
}
