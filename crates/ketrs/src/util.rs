//! Internal utilities shared across simulation engines (PRNG, parallel shot
//! fan-out, and small numerical helpers).

use rand::rngs::StdRng;
use rand::{RngCore, SeedableRng};
use rayon::prelude::*;

/// SplitMix64 mixing function used to derive independent per-shot / per-site
/// deterministic seeds.
#[inline]
pub(crate) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast deterministic SplitMix64 PRNG implementing [`RngCore`].
///
/// Used when spawning thousands of independent per-shot or per-chunk streams
/// without the state overhead of `StdRng`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitMixRng {
    state: u64,
}

impl SplitMixRng {
    /// Initialise a stream from a 64-bit seed.
    #[inline]
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Derive an independent stream from `(base, index)`.
    #[inline]
    pub(crate) fn from_index(base: u64, index: u64) -> Self {
        Self {
            state: splitmix64(base ^ index.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        }
    }
}

impl RngCore for SplitMixRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let (chunks, rem) = dest.as_chunks_mut::<8>();
        for c in chunks {
            *c = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            rem.copy_from_slice(&self.next_u64().to_le_bytes()[..rem.len()]);
        }
    }
}

/// Run `shots` independent RNG-driven tasks, executing in parallel via Rayon
/// when `shots >= par_threshold`.
///
/// Seeds are drawn sequentially from `rng` up front so results are deterministic
/// regardless of Rayon scheduling.
pub(crate) fn run_shots<T, R, F>(shots: usize, par_threshold: usize, rng: &mut R, f: F) -> Vec<T>
where
    T: Send,
    R: RngCore + ?Sized,
    F: Fn(&mut StdRng) -> T + Sync,
{
    if shots < par_threshold {
        let mut out = Vec::with_capacity(shots);
        for _ in 0..shots {
            let mut local = StdRng::seed_from_u64(rng.next_u64());
            out.push(f(&mut local));
        }
        out
    } else {
        let seeds: Vec<u64> = (0..shots).map(|_| rng.next_u64()).collect();
        seeds
            .into_par_iter()
            .map(|seed| {
                let mut local = StdRng::seed_from_u64(seed);
                f(&mut local)
            })
            .collect()
    }
}

/// Fallible counterpart of [`run_shots`].
pub(crate) fn try_run_shots<T, E, R, F>(
    shots: usize,
    par_threshold: usize,
    rng: &mut R,
    f: F,
) -> Result<Vec<T>, E>
where
    T: Send,
    E: Send,
    R: RngCore + ?Sized,
    F: Fn(&mut StdRng) -> Result<T, E> + Sync,
{
    if shots < par_threshold {
        let mut out = Vec::with_capacity(shots);
        for _ in 0..shots {
            let mut local = StdRng::seed_from_u64(rng.next_u64());
            out.push(f(&mut local)?);
        }
        Ok(out)
    } else {
        let seeds: Vec<u64> = (0..shots).map(|_| rng.next_u64()).collect();
        seeds
            .into_par_iter()
            .map(|seed| {
                let mut local = StdRng::seed_from_u64(seed);
                f(&mut local)
            })
            .collect()
    }
}
