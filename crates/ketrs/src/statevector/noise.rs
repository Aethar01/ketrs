//! Noise on statevectors by quantum trajectories.
//!
//! Each shot follows one pure state: after every gate, each channel of the
//! [`NoiseModel`] applies one of its Kraus operators `Kᵢ`, chosen with
//! probability `‖Kᵢψ‖²`, and renormalises. Averaged over shots this is the
//! channel, so counts converge to the density matrix's at the memory cost
//! of a statevector (twice as many qubits as a density matrix allows).
//!
//! Mixtures of unitaries (Pauli channels such as depolarizing and bit or
//! phase flips) have probabilities independent of the state, so their
//! choices are drawn up front and run with the gates as one batch through
//! the tiled kernels. Other channels (amplitude and phase damping) read
//! their probabilities from the reduced density matrix of their qubits.

use super::kernels::{BLOCK, PARALLEL_THRESHOLD, for_each_pair};
use super::krylov::scale;
use super::{DenseState, Step};
use crate::circuit::Circuit;
use crate::density::{Channel, NoiseModel};
use crate::error::Error;
use crate::scalar::Scalar;
use crate::trajectory::{self, Trajectory};
use num_complex::Complex64 as C64;
use rand::Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;

impl<T: Scalar> DenseState<T> {
    /// Run `circuit` (which may measure, reset and branch) following one
    /// random history with `noise` after every gate and on every
    /// measurement's readout. Returns the classical bits.
    ///
    /// Fails for channels with complex Kraus operators on a real state.
    pub fn run_noisy(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        noise.check()?;
        let mut noisy = Noisy {
            state: DenseState {
                n_qubits: self.n_qubits,
                amps: std::mem::take(&mut self.amps),
            },
            noise: PreparedNoise::new(noise),
        };
        let result = trajectory::run_trajectory(&mut noisy, circuit, rng);
        *self = noisy.state;
        result
    }

    /// Counts of the classical bits over `shots` noisy trajectories from
    /// this state (see [`run_noisy`](Self::run_noisy)), returning bitstring
    /// keys (`bit 0` rightmost) for any number of classical bits.
    pub fn sample_noisy(
        &self,
        circuit: &Circuit,
        noise: &NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        noise.check()?;
        let noisy = Noisy {
            state: self.clone(),
            noise: PreparedNoise::new(noise),
        };
        trajectory::sample_circuit(&noisy, circuit, shots, rng)
    }

    /// Apply one stochastic quantum jump from `channel` on `qubits`,
    /// renormalising the state and returning the sampled Kraus index.
    pub fn apply_channel(
        &mut self,
        channel: &Channel,
        qubits: &[usize],
        rng: &mut impl Rng,
    ) -> Result<usize, Error> {
        if qubits.len() != channel.n_qubits() {
            return Err(Error::InvalidArgument(format!(
                "a {}-qubit channel applied to {} qubits",
                channel.n_qubits(),
                qubits.len()
            )));
        }
        for (k, &q) in qubits.iter().enumerate() {
            if q >= self.n_qubits {
                return Err(Error::QubitOutOfRange {
                    qubit: q,
                    n_qubits: self.n_qubits,
                });
            }
            if qubits[..k].contains(&q) {
                return Err(Error::DuplicateQubit(q));
            }
        }
        let kraus = channel.kraus();
        let rho = self.reduced_density_matrix(qubits);
        let (idx, prob) = sample_kraus(kraus, &rho, rng);
        let inv = 1.0 / prob.sqrt();
        let scaled: Vec<C64> = kraus[idx].iter().map(|&x| x * inv).collect();
        self.apply_steps(&[Step::Matrix {
            qubits: qubits.to_vec(),
            matrix: scaled,
        }])?;
        Ok(idx)
    }
}

/// A channel ready for sampling.
#[derive(Clone)]
pub(crate) enum Prepared {
    /// Unitaries with fixed probabilities; `None` for the identity.
    Mixture(Vec<(f64, Option<Vec<C64>>)>),
    /// Kraus operators, chosen by the state.
    Kraus(Vec<Vec<C64>>),
}

impl Prepared {
    pub(crate) fn new(channel: &Channel) -> Prepared {
        match channel.as_mixture() {
            Some(terms) => Prepared::Mixture(
                terms
                    .into_iter()
                    .map(|(p, u)| {
                        let dim = 1 << channel.n_qubits();
                        let identity = (0..dim).all(|r| {
                            (0..dim).all(|c| {
                                let want = if r == c { u[0] } else { C64::new(0.0, 0.0) };
                                (u[r * dim + c] - want).norm() < 1e-14
                            })
                        });
                        // A phase times the identity changes nothing.
                        (p, (!identity).then_some(u))
                    })
                    .collect(),
            ),
            None => Prepared::Kraus(channel.kraus().to_vec()),
        }
    }
}

/// Which slot of a [`NoiseModel`] a prepared channel belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelSlot {
    /// Single-qubit channel (`NoiseModel::one_qubit`).
    OneQubit,
    /// Two-qubit channel (`NoiseModel::two_qubit`).
    TwoQubit,
}

#[derive(Clone)]
pub(crate) struct PreparedNoise<'a> {
    pub(crate) model: &'a NoiseModel,
    one_qubit: Option<Prepared>,
    two_qubit: Option<Prepared>,
}

impl<'a> PreparedNoise<'a> {
    pub(crate) fn new(model: &'a NoiseModel) -> Self {
        PreparedNoise {
            model,
            one_qubit: model.one_qubit.as_ref().map(Prepared::new),
            two_qubit: model.two_qubit.as_ref().map(Prepared::new),
        }
    }

    pub(crate) fn slot(&self, slot: ChannelSlot) -> &Prepared {
        match slot {
            ChannelSlot::OneQubit => self.one_qubit.as_ref().expect("prepared with the model"),
            ChannelSlot::TwoQubit => self.two_qubit.as_ref().expect("prepared with the model"),
        }
    }

    pub(crate) fn channels_after(
        &self,
        op: &crate::circuit::Operation,
    ) -> Vec<(ChannelSlot, Vec<usize>)> {
        let qubits = op.qubits();
        match (&self.two_qubit, qubits.len()) {
            (Some(_), 2) => vec![(ChannelSlot::TwoQubit, qubits)],
            _ => match &self.one_qubit {
                Some(_) => qubits
                    .iter()
                    .map(|&q| (ChannelSlot::OneQubit, vec![q]))
                    .collect(),
                None => Vec::new(),
            },
        }
    }

    pub(crate) fn prepared(&self, channel: &Channel) -> &Prepared {
        let slot =
            if (channel.n_qubits() == 2 || self.one_qubit.is_none()) && self.two_qubit.is_some() {
                ChannelSlot::TwoQubit
            } else {
                ChannelSlot::OneQubit
            };
        self.slot(slot)
    }
}

/// A statevector following noisy trajectories.
#[derive(Clone)]
struct Noisy<'a, T: Scalar> {
    state: DenseState<T>,
    noise: PreparedNoise<'a>,
}

impl<T: Scalar> Trajectory for Noisy<'_, T> {
    const DETERMINISTIC: bool = false;

    fn n_qubits(&self) -> usize {
        self.state.n_qubits
    }

    fn state_bytes(&self) -> usize {
        self.state
            .amps
            .len()
            .saturating_mul(std::mem::size_of::<T>())
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.state.run(gates)
    }

    fn run_gates_in<R: Rng>(&mut self, gates: &Circuit, rng: &mut R) -> Result<(), Error> {
        let mut steps = Vec::new();
        for op in gates.ops() {
            if let crate::circuit::Operation::Repeat { body, count } = op {
                if !steps.is_empty() {
                    self.state.apply_steps(&std::mem::take(&mut steps))?;
                }
                for _ in 0..*count {
                    self.run_gates_in(body, rng)?;
                }
                continue;
            }
            steps.push(Step::Gate(Box::new(op.clone())));
            for (slot, qubits) in self.noise.channels_after(op) {
                match self.noise.slot(slot) {
                    Prepared::Mixture(terms) => {
                        if let Some(u) = choose(terms, |(p, _)| *p, rng).1.clone() {
                            steps.push(Step::Matrix { qubits, matrix: u });
                        }
                    }
                    Prepared::Kraus(kraus) => {
                        self.state.apply_steps(&std::mem::take(&mut steps))?;
                        let rho = self.state.reduced_density_matrix(&qubits);
                        let (i, prob) = sample_kraus(kraus, &rho, rng);
                        let scale = 1.0 / prob.sqrt();
                        let matrix = kraus[i].iter().map(|&x| x * scale).collect();
                        steps.push(Step::Matrix { qubits, matrix });
                    }
                }
            }
        }
        self.state.apply_steps(&steps)?;
        if gates.global_phase() != 0.0 {
            let phase = T::from_complex(C64::cis(gates.global_phase()))
                .ok_or_else(|| Error::NotReal("global phase is not real".into()))?;
            scale(&mut self.state.amps, phase);
        }
        Ok(())
    }

    fn flip_qubit(&mut self, qubit: usize) -> Result<(), Error> {
        for_each_pair(&mut self.state.amps, qubit, 1, |_, lo, hi| {
            lo.swap_with_slice(hi);
        });
        Ok(())
    }

    fn record<R: Rng>(&self, outcome: bool, rng: &mut R) -> bool {
        match self.noise.model.readout {
            Some(p) if rng.random::<f64>() < p[outcome as usize] => !outcome,
            _ => outcome,
        }
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.state.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        Trajectory::qubit_weights(&mut self.state, qubit)
    }

    fn collapse(&mut self, qubit: usize, outcome: bool, weights: (f64, f64)) -> Result<(), Error> {
        Trajectory::collapse(&mut self.state, qubit, outcome, weights)
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(self.clone())
    }

    fn copy_from(&mut self, source: &Self) -> Result<(), Error> {
        self.state.amps.copy_from_slice(&source.state.amps);
        Ok(())
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        Trajectory::sample_qubits(&mut self.state, shots, qubits, rng)
    }
}

impl<T: Scalar> DenseState<T> {
    /// `ρ[a][b] = Σ ψ(a, rest) ψ*(b, rest)` over the other qubits, with
    /// basis bit `k` of `a` and `b` for `qubits[k]`; row-major.
    fn reduced_density_matrix(&self, qubits: &[usize]) -> Vec<C64> {
        if qubits.len() == 1 {
            return self.reduced_density_matrix_1q(qubits[0]);
        }
        let dim = 1 << qubits.len();
        let mask = qubits.iter().fold(0usize, |m, &q| m | 1 << q);
        let spread = |a: usize| {
            qubits
                .iter()
                .enumerate()
                .fold(0, |acc, (k, &q)| acc | (a >> k & 1) << q)
        };
        let offsets: Vec<usize> = (0..dim).map(spread).collect();
        let amps = &self.amps;
        let len = amps.len();

        let accumulate_range = |start: usize, chunk_len: usize| -> Vec<C64> {
            let mut rho = vec![C64::new(0.0, 0.0); dim * dim];
            let mut column = vec![C64::new(0.0, 0.0); dim];
            let low_mask = mask & (chunk_len - 1);
            let mut lo = 0usize;
            while lo < chunk_len {
                let base = start | lo;
                for (c, &o) in column.iter_mut().zip(&offsets) {
                    *c = amps[base | o].to_complex();
                }
                for a in 0..dim {
                    let ca = column[a];
                    for b in a..dim {
                        rho[a * dim + b] += ca * column[b].conj();
                    }
                }
                lo = (lo | low_mask).wrapping_add(1) & !low_mask;
            }
            rho
        };

        let mut rho = if len >= PARALLEL_THRESHOLD {
            let n_chunks = len / BLOCK;
            let partials: Vec<Vec<C64>> = (0..n_chunks)
                .into_par_iter()
                .filter(|&c| ((c * BLOCK) & mask) == 0)
                .map(|c| accumulate_range(c * BLOCK, BLOCK))
                .collect();
            let mut total = vec![C64::new(0.0, 0.0); dim * dim];
            for part in partials {
                for (ai, bi) in total.iter_mut().zip(part) {
                    *ai += bi;
                }
            }
            total
        } else {
            accumulate_range(0, len)
        };

        for a in 0..dim {
            for b in (a + 1)..dim {
                rho[b * dim + a] = rho[a * dim + b].conj();
            }
        }
        rho
    }

    /// Fast path for 1-qubit reduced density matrix using three accumulators
    /// directly over contiguous `(lo, hi)` pairs.
    fn reduced_density_matrix_1q(&self, qubit: usize) -> Vec<C64> {
        let stride = 1usize << qubit;
        let amps = &self.amps;
        let pair_acc = |lo: &[T], hi: &[T]| -> (f64, f64, C64) {
            let (mut r00, mut r11, mut r01) = (0.0f64, 0.0f64, C64::new(0.0, 0.0));
            for (&a, &b) in lo.iter().zip(hi) {
                r00 += a.norm_sqr();
                r11 += b.norm_sqr();
                r01 += a.to_complex() * b.to_complex().conj();
            }
            (r00, r11, r01)
        };
        let sum_triples = |parts: Vec<(f64, f64, C64)>| {
            parts.into_iter().fold(
                (0.0f64, 0.0f64, C64::new(0.0, 0.0)),
                |(a0, b0, c0), (a1, b1, c1)| (a0 + a1, b0 + b1, c0 + c1),
            )
        };
        let (r00, r11, r01) = if amps.len() >= PARALLEL_THRESHOLD {
            if stride < BLOCK {
                let parts: Vec<(f64, f64, C64)> = amps
                    .par_chunks_exact(BLOCK)
                    .map(|block| {
                        let (mut s00, mut s11, mut s01) = (0.0f64, 0.0f64, C64::new(0.0, 0.0));
                        for chunk in block.chunks_exact(2 * stride) {
                            let (lo, hi) = chunk.split_at(stride);
                            let (a, b, c) = pair_acc(lo, hi);
                            s00 += a;
                            s11 += b;
                            s01 += c;
                        }
                        (s00, s11, s01)
                    })
                    .collect();
                sum_triples(parts)
            } else {
                let blocks_per_half = stride / BLOCK;
                let total_tasks = amps.len() / (2 * BLOCK);
                let parts: Vec<(f64, f64, C64)> = (0..total_tasks)
                    .into_par_iter()
                    .map(|t| {
                        let h = t / blocks_per_half;
                        let b = (t % blocks_per_half) * BLOCK;
                        let base = h * (2 * stride) + b;
                        pair_acc(
                            &amps[base..base + BLOCK],
                            &amps[base + stride..base + stride + BLOCK],
                        )
                    })
                    .collect();
                sum_triples(parts)
            }
        } else {
            let (mut s00, mut s11, mut s01) = (0.0f64, 0.0f64, C64::new(0.0, 0.0));
            for chunk in amps.chunks_exact(2 * stride) {
                let (lo, hi) = chunk.split_at(stride);
                let (a, b, c) = pair_acc(lo, hi);
                s00 += a;
                s11 += b;
                s01 += c;
            }
            (s00, s11, s01)
        };
        vec![C64::new(r00, 0.0), r01, r01.conj(), C64::new(r11, 0.0)]
    }
}

/// `Tr(K ρ K†)`, the probability of Kraus operator `K`.
pub(crate) fn expectation(k: &[C64], rho: &[C64]) -> f64 {
    let dim = rho.len().isqrt();
    let mut total = 0.0;
    for r in 0..dim {
        for a in 0..dim {
            for b in 0..dim {
                total += (k[r * dim + a] * rho[a * dim + b] * k[r * dim + b].conj()).re;
            }
        }
    }
    total.max(0.0)
}

/// Sample a Kraus operator index and its probability `Tr(K ρ K†)`, keeping
/// probabilities on the stack for 1- and 2-qubit channels (up to 16 operators).
fn sample_kraus(kraus: &[Vec<C64>], rho: &[C64], rng: &mut impl Rng) -> (usize, f64) {
    const INLINE_KRAUS: usize = 16;
    if kraus.len() <= INLINE_KRAUS {
        let mut probs = [0.0f64; INLINE_KRAUS];
        for (p, k) in probs.iter_mut().zip(kraus) {
            *p = expectation(k, rho);
        }
        let slice = &probs[..kraus.len()];
        let idx = choose_index(slice, rng);
        (idx, slice[idx])
    } else {
        let probs: Vec<f64> = kraus.iter().map(|k| expectation(k, rho)).collect();
        let idx = choose_index(&probs, rng);
        (idx, probs[idx])
    }
}

pub(crate) fn choose_index(weights: &[f64], rng: &mut impl Rng) -> usize {
    let total: f64 = weights.iter().sum();
    let mut x = rng.random::<f64>() * total;
    for (i, &w) in weights.iter().enumerate() {
        if x < w {
            return i;
        }
        x -= w;
    }
    // Rounding: the last term with any weight.
    weights.iter().rposition(|&w| w > 0.0).unwrap_or(0)
}

pub(crate) fn choose<'t, I>(
    items: &'t [I],
    weight: impl Fn(&I) -> f64,
    rng: &mut impl Rng,
) -> &'t I {
    let total: f64 = items.iter().map(&weight).sum();
    let mut x = rng.random::<f64>() * total;
    let mut last_positive = 0;
    for (i, item) in items.iter().enumerate() {
        let w = weight(item);
        if w > 0.0 {
            last_positive = i;
        }
        if x < w {
            return item;
        }
        x -= w;
    }
    &items[last_positive]
}
