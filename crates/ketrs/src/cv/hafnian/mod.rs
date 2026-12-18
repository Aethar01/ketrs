//! Hafnians, loop hafnians, and torontonians for Gaussian boson sampling
//! and photon-counting / threshold probabilities.
//!
//! Algorithms:
//! - General hafnian & loop hafnian: symmetric `2 × 2` polynomial Schur
//!   complement of `K(λ) = X − λ A`, running in `O(n² 2ⁿ)` for a `2n × 2n`
//!   matrix with zero divisions by matrix entries and exact real (`f64`) /
//!   complex (`Complex64`) specializations, parallelised with rayon.
//! - Repeated-entry hafnian & loop hafnian: automatically selects between the
//!   compressed Glynn finite-difference trace algorithm (on the smaller
//!   `m × m` compressed matrix) and the expanded Schur-complement algorithm.
//! - Batched loop hafnian: computes `lhaf([fixed..., nk])` for all
//!   `nk = 0..=cutoff` on the last mode via a single compressed Glynn pass
//!   over the fixed modes combined with a polynomial Hermite recurrence, with
//!   a 1-mode Hermite fast path and Schur fallback for small cutoffs on large
//!   unrepeated inputs.
//! - Torontonian and Gaussian threshold probabilities: recursive `2 × 2`
//!   block Cholesky update (Bulmer et al. 2022) in `O(m² 2ᵐ)`, parallelised
//!   with rayon, with a general complex fallback for non-Hermitian inputs.

mod glynn;
mod torontonian;

pub use glynn::{
    hafnian, hafnian_repeated, loop_hafnian, loop_hafnian_batch, loop_hafnian_repeated,
};
pub(crate) use glynn::{hermite_1mode_normalized, loop_hafnian_batch_normalized_unchecked};
pub use torontonian::torontonian;
pub(crate) use torontonian::{
    ThreshAccum, ThreshContext, ThreshStateMut, extend_cholesky_real_displaced,
    threshold_from_partial_cholesky, threshold_probability_real,
};

use crate::error::Error;
use num_complex::Complex64 as C64;
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

/// Scalar trait unifying real (`f64`) and complex (`C64`) hafnian kernels.
trait HafScalar:
    Copy
    + Default
    + Send
    + Sync
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    fn is_zero(self) -> bool;
    fn scale_f64(self, k: f64) -> Self;
    fn into_c64(self) -> C64;
}

impl HafScalar for f64 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline(always)]
    fn scale_f64(self, k: f64) -> Self {
        self * k
    }
    #[inline(always)]
    fn into_c64(self) -> C64 {
        C64::new(self, 0.0)
    }
}

impl HafScalar for C64 {
    #[inline(always)]
    fn zero() -> Self {
        C64::new(0.0, 0.0)
    }
    #[inline(always)]
    fn one() -> Self {
        C64::new(1.0, 0.0)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    #[inline(always)]
    fn scale_f64(self, k: f64) -> Self {
        C64::new(self.re * k, self.im * k)
    }
    #[inline(always)]
    fn into_c64(self) -> C64 {
        self
    }
}

fn is_all_real(slice: &[C64]) -> bool {
    slice.iter().all(|z| z.im == 0.0)
}

fn check_symmetric(matrix: &[C64], n: usize) -> Result<(), Error> {
    for i in 0..n {
        for j in (i + 1)..n {
            let a = matrix[i * n + j];
            let b = matrix[j * n + i];
            let scale = a.norm().max(b.norm()).max(1.0);
            let diff = (a - b).norm();
            if !diff.is_finite() || diff > 1e-9 * scale {
                return Err(Error::InvalidArgument(format!(
                    "hafnian requires a symmetric matrix, but A[{i},{j}] = {a} != A[{j},{i}] = {b}"
                )));
            }
        }
    }
    Ok(())
}
