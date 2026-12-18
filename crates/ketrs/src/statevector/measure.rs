//! Expectation values, sampling and measurement.

use super::DenseState;
use super::hamiltonian::chunked_sum;
use super::kernels::{BLOCK, PARALLEL_THRESHOLD, Prepared, for_each_pair};
use crate::circuit::Operation;
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::PauliString;
use crate::scalar::Scalar;
use num_complex::Complex64 as C64;
use rand::Rng;
use rayon::prelude::*;
use std::collections::BTreeMap;

impl<T: Scalar> DenseState<T> {
    /// `⟨ψ|P|ψ⟩` for a single Pauli string, assuming `ψ` is normalised.
    pub fn expectation_string(&self, string: &PauliString) -> Result<f64, Error> {
        for q in string.qubits() {
            self.check_qubit(q)?;
        }
        let masks = string.masks();
        if masks.x == 0 {
            if masks.z == 0 {
                return Ok(self.norm_sqr());
            }
            return Ok(chunked_sum(self.amps.len(), |range| {
                let mut acc = 0.0;
                for (i, a) in range.clone().zip(&self.amps[range]) {
                    let p = a.norm_sqr();
                    acc += if masks.z_sign(i) { -p } else { p };
                }
                acc
            }));
        }
        // Pair each index i (with the highest x bit clear) with i ⊕ x.
        // Because P is Hermitian, the i ⊕ x term is the complex conjugate of
        // the i term, so summing only over the lower half and taking 2·Re
        // halves the work.
        let high = usize::BITS as usize - 1 - masks.x.leading_zeros() as usize;
        let stride = 1usize << high;
        let x_low = masks.x & !stride;
        let sum_slice_pair = |base: usize, lo: &[T], hi: &[T]| -> C64 {
            let mut acc = T::ZERO;
            for (k, &a) in lo.iter().enumerate() {
                let term = hi[k ^ x_low].conj() * a;
                if masks.z_sign(base + k) {
                    acc += -term;
                } else {
                    acc += term;
                }
            }
            acc.to_complex()
        };
        let sum: C64 = if 2 * stride <= BLOCK {
            chunked_sum(self.amps.len(), |range| {
                let mut acc = C64::new(0.0, 0.0);
                for (c, chunk) in self.amps[range.clone()]
                    .chunks_exact(2 * stride)
                    .enumerate()
                {
                    let (lo, hi) = chunk.split_at(stride);
                    acc += sum_slice_pair(range.start + c * 2 * stride, lo, hi);
                }
                acc
            })
        } else {
            let min_len = (x_low + 1).next_power_of_two();
            let task = (BLOCK / 2).max(min_len);
            let tasks_per_chunk = stride / task;
            let n_tasks = (self.amps.len() / (2 * stride)) * tasks_per_chunk;
            let eval = |idx: usize| -> C64 {
                let (c, t) = (idx / tasks_per_chunk, idx % tasks_per_chunk);
                let base = c * 2 * stride + t * task;
                let lo = &self.amps[base..base + task];
                let hi = &self.amps[base + stride..base + stride + task];
                sum_slice_pair(base, lo, hi)
            };
            if self.amps.len() >= PARALLEL_THRESHOLD {
                let parts: Vec<C64> = (0..n_tasks).into_par_iter().map(eval).collect();
                parts.into_iter().sum()
            } else {
                (0..n_tasks).map(eval).sum()
            }
        };
        Ok(2.0 * (masks.y_phase() * sum).re)
    }

    /// Probability that measuring `qubit` gives 1.
    pub fn probability_one(&self, qubit: usize) -> Result<f64, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        Ok(one / total)
    }

    /// `(weight with qubit = 1, total weight)`, in one parallel pass.
    pub(crate) fn qubit_weights(&self, qubit: usize) -> Result<(f64, f64), Error> {
        self.check_qubit(qubit)?;
        let stride = 1usize << qubit;
        let Weights(one, total) = chunked_sum(self.amps.len(), |range| {
            if range.len() <= stride {
                let s: f64 = self.amps[range.clone()].iter().map(|a| a.norm_sqr()).sum();
                if range.start & stride != 0 {
                    Weights(s, s)
                } else {
                    Weights(0.0, s)
                }
            } else {
                let mut zero = 0.0;
                let mut one = 0.0;
                for chunk in self.amps[range].chunks_exact(2 * stride) {
                    let (lo, hi) = chunk.split_at(stride);
                    zero += lo.iter().map(|a| a.norm_sqr()).sum::<f64>();
                    one += hi.iter().map(|a| a.norm_sqr()).sum::<f64>();
                }
                Weights(one, zero + one)
            }
        });
        Ok((one, total))
    }

    /// Draw `shots` basis-state indices from the Born distribution, without
    /// changing the state.
    ///
    /// Each shot's uniform draw picks the first index whose cumulative
    /// weight exceeds it. Rather than form the cumulative weights, the
    /// draws are sorted and each block of amplitudes is swept once, in
    /// parallel, for the draws that land in it.
    pub fn sample(&self, shots: usize, rng: &mut impl Rng) -> Vec<usize> {
        if shots == 0 {
            return Vec::new();
        }
        let len = self.amps.len();
        let block = BLOCK.min(len);
        let block_weight = |b: usize| -> f64 {
            self.amps[b * block..((b + 1) * block).min(len)]
                .iter()
                .map(|a| a.norm_sqr())
                .sum()
        };
        let n_blocks = len.div_ceil(block);
        let weights: Vec<f64> = if len >= PARALLEL_THRESHOLD {
            (0..n_blocks).into_par_iter().map(block_weight).collect()
        } else {
            (0..n_blocks).map(block_weight).collect()
        };
        // ends[b]: the cumulative weight through block b.
        let ends: Vec<f64> = weights
            .iter()
            .scan(0.0, |acc, w| {
                *acc += w;
                Some(*acc)
            })
            .collect();
        let total = ends[n_blocks - 1];
        let mut draws: Vec<(f64, usize)> = (0..shots)
            .map(|k| (rng.random::<f64>() * total, k))
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        // The draws landing in each block, in order.
        let mut groups = Vec::new();
        let mut rest = &draws[..];
        while let Some(&(r, _)) = rest.first() {
            let b = ends.partition_point(|&e| e <= r).min(n_blocks - 1);
            let n = if b == n_blocks - 1 {
                rest.len()
            } else {
                rest.partition_point(|&(r, _)| r < ends[b])
            };
            let (here, after) = rest.split_at(n);
            groups.push((b, here));
            rest = after;
        }
        let sweep = |&(b, here): &(usize, &[(f64, usize)])| -> Vec<(usize, usize)> {
            let (start, end) = (b * block, ((b + 1) * block).min(len));
            let mut acc = if b == 0 { 0.0 } else { ends[b - 1] };
            let mut i = start;
            // Where rounding leaves a draw past the block's last amplitude,
            // the last one with any weight.
            let mut last = start;
            let mut found = Vec::with_capacity(here.len());
            for &(r, k) in here {
                while i < end {
                    let w = self.amps[i].norm_sqr();
                    if w > 0.0 {
                        last = i;
                    }
                    if acc + w > r {
                        break;
                    }
                    acc += w;
                    i += 1;
                }
                found.push((k, if i < end { i } else { last }));
            }
            found
        };
        let found: Vec<Vec<(usize, usize)>> = if len >= PARALLEL_THRESHOLD {
            groups.par_iter().map(sweep).collect()
        } else {
            groups.iter().map(sweep).collect()
        };
        let mut samples = vec![0; shots];
        for (k, index) in found.into_iter().flatten() {
            samples[k] = index;
        }
        samples
    }

    /// As [`sample`](Self::sample), tallied into bitstring counts (`qubit 0` rightmost).
    pub fn sample_counts(&self, shots: usize, rng: &mut impl Rng) -> BTreeMap<String, usize> {
        let n = self.n_qubits;
        let mut raw = BTreeMap::new();
        for index in self.sample(shots, rng) {
            *raw.entry(index).or_insert(0) += 1;
        }
        raw.into_iter()
            .map(|(index, count)| (format!("{index:0n$b}"), count))
            .collect()
    }

    /// Measure `qubit` in the computational basis, collapsing the state.
    /// Returns `true` for outcome 1.
    pub fn measure(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<bool, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        let outcome = rng.random::<f64>() < one / total;
        self.project(qubit, outcome, if outcome { one } else { total - one });
        Ok(outcome)
    }

    /// Measure every qubit, collapsing to a basis state. Returns its index.
    pub fn measure_all(&mut self, rng: &mut impl Rng) -> usize {
        let index = self.sample(1, rng)[0];
        self.amps.fill(T::ZERO);
        self.amps[index] = T::ONE;
        index
    }

    /// Measure `qubit` and flip it to `|0⟩` if the outcome was 1.
    pub fn reset(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<(), Error> {
        if self.measure(qubit, rng)? {
            let flip = Operation::Gate {
                gate: Gate::X,
                target: qubit,
            };
            Prepared::new(&flip)
                .expect("X is real")
                .apply(&mut self.amps);
        }
        Ok(())
    }

    /// Project `qubit` onto `outcome`, whose weight is `weight`, and
    /// renormalise, in one parallel pass.
    pub(crate) fn project(&mut self, qubit: usize, outcome: bool, weight: f64) {
        let scale = T::from_real(1.0 / weight.sqrt());
        for_each_pair(&mut self.amps, qubit, 1, |_, lo, hi| {
            let (keep, zero) = if outcome { (hi, lo) } else { (lo, hi) };
            if keep.len() == 1 {
                keep[0] *= scale;
                zero[0] = T::ZERO;
            } else {
                T::scale_slice(keep, scale);
                zero.fill(T::ZERO);
            }
        });
    }
}

/// Weights with a qubit 1 and in total, summed over chunks.
struct Weights(f64, f64);

impl std::iter::Sum for Weights {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Weights(0.0, 0.0), |a, b| Weights(a.0 + b.0, a.1 + b.1))
    }
}
