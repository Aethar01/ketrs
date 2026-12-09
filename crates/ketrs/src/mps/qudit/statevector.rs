//! Exact dense mixed-dimension statevector engine (`QuditStatevector`).
//!
//! Runs the exact same unified [`Circuit`](crate::Circuit) and [`QuditMpo`]
//! descriptions as [`QuditMps`](super::QuditMps), letting users prototype on
//! exact dense simulation and scale up to MPS with a one-line backend switch.
//!
//! Basis ordering matches [`QuditMps::to_statevector`](super::QuditMps::to_statevector)
//! and [`QuditMpo::to_dense_matrix`](super::QuditMpo::to_dense_matrix): site `0`
//! is most significant (`index = (((p_0 * d_1 + p_1) * d_2 + p_2) …)`).

use super::circuit::{QuditExecutor, dispatch_operation};
use super::mpo::QuditMpo;
use super::scalar::QuditScalar;
use super::tdvp::krylov_expm;
use crate::circuit::Circuit;
use crate::error::Error;
use crate::statevector::eigen::{EigenOptions, lanczos_lowest_from};
use crate::statevector::krylov::{LinearOperator, dot, norm};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

/// Maximum Hilbert-space dimension allowed for dense `QuditStatevector`.
const MAX_STATEVECTOR_DIM: usize = 1 << 24;

#[derive(Clone, Debug)]
enum SvStorage {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

/// Exact dense mixed-dimension statevector on `n` sites with local dimensions
/// `dims = [d_0, d_1, …, d_{n-1}]`.
///
/// Automatically uses real `f64` storage when real and promotes to `Complex64`
/// only when complex amplitudes, gates, MPOs, or time evolution are applied.
#[derive(Clone, Debug)]
pub struct QuditStatevector {
    dims: Vec<usize>,
    storage: SvStorage,
}

impl QuditStatevector {
    /// Computational-basis product state `|indices[0], …, indices[n-1]⟩`.
    pub fn product_state(dims: &[usize], indices: &[usize]) -> Result<Self, Error> {
        let total = validate_dims(dims)?;
        if indices.len() != dims.len() {
            return Err(Error::InvalidArgument(format!(
                "dims length ({}) must match indices length ({})",
                dims.len(),
                indices.len()
            )));
        }
        let mut flat = 0usize;
        for (i, (&d, &idx)) in dims.iter().zip(indices).enumerate() {
            if idx >= d {
                return Err(Error::InvalidArgument(format!(
                    "site {i} basis index {idx} out of range for dimension {d}"
                )));
            }
            flat = flat * d + idx;
        }
        let mut amps = vec![0.0f64; total];
        amps[flat] = 1.0;
        Ok(QuditStatevector {
            dims: dims.to_vec(),
            storage: SvStorage::Real(amps),
        })
    }

    /// Construct from complex amplitudes of length `∏ dims` (site 0 most
    /// significant). Uses real `f64` storage automatically if all imaginary
    /// parts are zero.
    pub fn from_amplitudes(dims: &[usize], amplitudes: Vec<C64>) -> Result<Self, Error> {
        let total = validate_dims(dims)?;
        if amplitudes.len() != total {
            return Err(Error::InvalidArgument(format!(
                "expected {total} amplitudes for dims {dims:?}, got {}",
                amplitudes.len()
            )));
        }
        if amplitudes.iter().all(|c| c.im == 0.0) {
            let real = amplitudes.into_iter().map(|c| c.re).collect();
            Ok(QuditStatevector {
                dims: dims.to_vec(),
                storage: SvStorage::Real(real),
            })
        } else {
            Ok(QuditStatevector {
                dims: dims.to_vec(),
                storage: SvStorage::Complex(amplitudes),
            })
        }
    }

    /// Construct from real `f64` amplitudes of length `∏ dims`.
    pub fn from_real_amplitudes(dims: &[usize], amplitudes: Vec<f64>) -> Result<Self, Error> {
        let total = validate_dims(dims)?;
        if amplitudes.len() != total {
            return Err(Error::InvalidArgument(format!(
                "expected {total} amplitudes for dims {dims:?}, got {}",
                amplitudes.len()
            )));
        }
        Ok(QuditStatevector {
            dims: dims.to_vec(),
            storage: SvStorage::Real(amplitudes),
        })
    }

    /// Run `circuit` starting from `|0, …, 0⟩`.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, Error> {
        let zeros = vec![0usize; circuit.n_sites()];
        let mut state = Self::product_state(circuit.dims(), &zeros)?;
        state.run(circuit)?;
        Ok(state)
    }

    /// Exact ground state `(energy, state)` of `mpo` via matrix-free Lanczos
    /// directly on the sparse MPO (never builds a dense `D × D` matrix).
    /// Automatically runs on the real `f64` fast-path when `mpo.is_real()`.
    pub fn ground_state(
        mpo: &QuditMpo,
        tol: f64,
        max_iterations: usize,
        seed: u64,
    ) -> Result<(f64, Self), Error> {
        let dims = mpo.site_dims();
        let total = validate_dims(&dims)?;
        if !(tol >= 0.0 && tol.is_finite()) {
            return Err(Error::InvalidArgument(
                "tol must be finite and non-negative".into(),
            ));
        }
        if max_iterations == 0 {
            return Err(Error::InvalidArgument(
                "max_iterations must be at least 1".into(),
            ));
        }
        let op = StatevectorMpoOp { mpo };
        let eigen_opts = EigenOptions {
            tolerance: tol,
            max_iterations,
            seed,
        };
        if mpo.is_real() {
            let v0 = random_unit_real(total, seed);
            let ritz = lanczos_lowest_from(&op, &v0, &[], &eigen_opts)?;
            let mut hx = vec![0.0f64; total];
            op.apply(&ritz.vector, &mut hx);
            let energy = dot(&ritz.vector, &hx);
            Ok((
                energy,
                QuditStatevector {
                    dims,
                    storage: SvStorage::Real(ritz.vector),
                },
            ))
        } else {
            let v0 = random_unit_complex(total, seed);
            let ritz = lanczos_lowest_from(&op, &v0, &[], &eigen_opts)?;
            let mut hx = vec![C64::new(0.0, 0.0); total];
            op.apply(&ritz.vector, &mut hx);
            let energy = dot(&ritz.vector, &hx).re;
            Ok((
                energy,
                QuditStatevector {
                    dims,
                    storage: SvStorage::Complex(ritz.vector),
                },
            ))
        }
    }

    /// Apply every operation in `circuit` to this state in place.
    pub fn run(&mut self, circuit: &Circuit) -> Result<&mut Self, Error> {
        circuit.check_unitary()?;
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        if circuit.dims() != self.dims.as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match state dims {:?}",
                circuit.dims(),
                self.dims
            )));
        }
        let dims = self.dims.clone();
        for op in circuit.ops() {
            dispatch_operation(op, &dims, self)?;
        }
        if circuit.global_phase() != 0.0 {
            self.scale_phase(circuit.global_phase());
        }
        Ok(self)
    }

    fn scale_phase(&mut self, phase: f64) {
        if phase == 0.0 {
            return;
        }
        let factor = C64::cis(phase);
        if factor.im.abs() < 1e-15 {
            match &mut self.storage {
                SvStorage::Real(v) => v.iter_mut().for_each(|x| *x *= factor.re),
                SvStorage::Complex(v) => v.iter_mut().for_each(|x| *x *= factor.re),
            }
        } else {
            let complex: Vec<C64> = match &self.storage {
                SvStorage::Real(v) => v.iter().map(|&x| C64::new(x, 0.0) * factor).collect(),
                SvStorage::Complex(v) => v.iter().map(|&x| x * factor).collect(),
            };
            self.storage = SvStorage::Complex(complex);
        }
    }

    /// Exact real-time evolution `|ψ⟩ ← exp(-i H time) |ψ⟩` via matrix-free
    /// Krylov exponentiation on `mpo`.
    pub fn evolve(&mut self, mpo: &QuditMpo, time: f64) -> Result<(), Error> {
        self.check_mpo(mpo)?;
        if !time.is_finite() {
            return Err(Error::InvalidArgument("time must be finite".into()));
        }
        if time == 0.0 {
            return Ok(());
        }
        self.promote_to_complex();
        let SvStorage::Complex(amps) = &mut self.storage else {
            unreachable!();
        };
        let op = StatevectorMpoOp { mpo };
        krylov_expm(&op, amps, time, 24)
    }

    /// Exact matrix-free `H |ψ⟩` returning a new `QuditStatevector`.
    pub fn apply_mpo(&self, mpo: &QuditMpo) -> Result<Self, Error> {
        self.check_mpo(mpo)?;
        let op = StatevectorMpoOp { mpo };
        match &self.storage {
            SvStorage::Real(v) if mpo.is_real() => {
                let mut out = vec![0.0f64; v.len()];
                op.apply(v, &mut out);
                Ok(QuditStatevector {
                    dims: self.dims.clone(),
                    storage: SvStorage::Real(out),
                })
            }
            SvStorage::Real(v) => {
                let vc: Vec<C64> = v.iter().map(|&x| C64::new(x, 0.0)).collect();
                let mut out = vec![C64::new(0.0, 0.0); vc.len()];
                op.apply(&vc, &mut out);
                Ok(QuditStatevector {
                    dims: self.dims.clone(),
                    storage: SvStorage::Complex(out),
                })
            }
            SvStorage::Complex(v) => {
                let mut out = vec![C64::new(0.0, 0.0); v.len()];
                op.apply(v, &mut out);
                Ok(QuditStatevector {
                    dims: self.dims.clone(),
                    storage: SvStorage::Complex(out),
                })
            }
        }
    }

    /// Exact complex expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation_complex(&self, mpo: &QuditMpo) -> Result<C64, Error> {
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return Err(Error::InvalidArgument(
                "cannot take expectation value of a zero state".into(),
            ));
        }
        let hpsi = self.apply_mpo(mpo)?;
        Ok(self.inner(&hpsi)? / n2)
    }

    /// Real part of `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation(&self, mpo: &QuditMpo) -> Result<f64, Error> {
        Ok(self.expectation_complex(mpo)?.re)
    }

    /// Number of sites.
    pub fn n_sites(&self) -> usize {
        self.dims.len()
    }

    /// Per-site local Hilbert-space dimensions.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Total Hilbert-space dimension `∏ dims`.
    pub fn total_dim(&self) -> usize {
        match &self.storage {
            SvStorage::Real(v) => v.len(),
            SvStorage::Complex(v) => v.len(),
        }
    }

    /// Whether the statevector is currently stored in real `f64` form.
    pub fn is_real(&self) -> bool {
        matches!(self.storage, SvStorage::Real(_))
    }

    /// Complex amplitudes (length `∏ dims`, site 0 most significant).
    pub fn amplitudes(&self) -> Vec<C64> {
        match &self.storage {
            SvStorage::Real(v) => v.iter().map(|&x| C64::new(x, 0.0)).collect(),
            SvStorage::Complex(v) => v.clone(),
        }
    }

    /// Real parts of the amplitudes (exact when `is_real()`).
    pub fn real_amplitudes(&self) -> Vec<f64> {
        match &self.storage {
            SvStorage::Real(v) => v.clone(),
            SvStorage::Complex(v) => v.iter().map(|c| c.re).collect(),
        }
    }

    /// Full basis-state probability distribution `|ψ_k|² / ⟨ψ|ψ⟩`.
    pub fn probabilities(&self) -> Vec<f64> {
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return vec![0.0; self.total_dim()];
        }
        let inv = 1.0 / n2;
        match &self.storage {
            SvStorage::Real(v) => v.iter().map(|x| x * x * inv).collect(),
            SvStorage::Complex(v) => v.iter().map(|c| c.norm_sqr() * inv).collect(),
        }
    }

    /// Exact single-site diagonal probabilities `p_i(s)` at every site.
    pub fn local_probabilities(&self) -> Vec<Vec<f64>> {
        let probs = self.probabilities();
        let n = self.dims.len();
        let mut out = Vec::with_capacity(n);
        let mut stride = probs.len();
        for &d in &self.dims {
            stride /= d;
            let mut p_site = vec![0.0f64; d];
            for (idx, &p) in probs.iter().enumerate() {
                p_site[(idx / stride) % d] += p;
            }
            out.push(p_site);
        }
        out
    }

    /// Draw `n_shots` exact computational-basis configurations of shape `(n_shots, n_sites)`.
    pub fn sample(&self, n_shots: usize, seed: u64) -> Result<Vec<Vec<usize>>, Error> {
        if n_shots == 0 {
            return Ok(Vec::new());
        }
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return Err(Error::InvalidArgument(
                "cannot sample from a zero state".into(),
            ));
        }
        let probs = self.probabilities();
        let mut cdf = Vec::with_capacity(probs.len());
        let mut acc = 0.0;
        for p in probs {
            acc += p;
            cdf.push(acc);
        }
        let total = acc;
        let dims = &self.dims;
        let n = dims.len();
        Ok((0..n_shots)
            .into_par_iter()
            .map(|shot_idx| {
                let mut st = seed
                    .wrapping_add((shot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xBF58_476D_1CE4_E5B9;
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = (((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64) * total;
                let flat = cdf
                    .partition_point(|&c| c <= u)
                    .min(cdf.len().saturating_sub(1));
                let mut rem = flat;
                let mut cfg = vec![0usize; n];
                for i in (0..n).rev() {
                    cfg[i] = rem % dims[i];
                    rem /= dims[i];
                }
                cfg
            })
            .collect())
    }

    /// Exact squared norm `⟨ψ|ψ⟩`.
    pub fn norm_sqr(&self) -> f64 {
        match &self.storage {
            SvStorage::Real(v) => v.iter().map(|x| x * x).sum(),
            SvStorage::Complex(v) => v.iter().map(|c| c.norm_sqr()).sum(),
        }
    }

    /// Exact Euclidean norm `‖ψ‖`.
    pub fn norm(&self) -> f64 {
        self.norm_sqr().max(0.0).sqrt()
    }

    /// Exact inner product `⟨self | other⟩`.
    pub fn inner(&self, other: &Self) -> Result<C64, Error> {
        if self.dims != other.dims {
            return Err(Error::InvalidArgument(format!(
                "site dimension mismatch: {:?} vs {:?}",
                self.dims, other.dims
            )));
        }
        Ok(match (&self.storage, &other.storage) {
            (SvStorage::Real(a), SvStorage::Real(b)) => {
                C64::new(a.iter().zip(b).map(|(x, y)| x * y).sum(), 0.0)
            }
            (SvStorage::Complex(a), SvStorage::Complex(b)) => {
                a.iter().zip(b).map(|(x, y)| x.conj() * y).sum()
            }
            (SvStorage::Real(a), SvStorage::Complex(b)) => {
                a.iter().zip(b).map(|(&x, &y)| y * x).sum()
            }
            (SvStorage::Complex(a), SvStorage::Real(b)) => {
                a.iter().zip(b).map(|(&x, &y)| x.conj() * y).sum()
            }
        })
    }

    fn check_mpo(&self, mpo: &QuditMpo) -> Result<(), Error> {
        if mpo.site_dims() != self.dims {
            return Err(Error::InvalidArgument(format!(
                "state dims {:?} do not match MPO site_dims {:?}",
                self.dims,
                mpo.site_dims()
            )));
        }
        Ok(())
    }

    fn promote_to_complex(&mut self) {
        if let SvStorage::Real(v) = &self.storage {
            self.storage = SvStorage::Complex(v.iter().map(|&x| C64::new(x, 0.0)).collect());
        }
    }

    fn apply_one_site(&mut self, site: usize, matrix: &[C64]) {
        let d = self.dims[site];
        let before: usize = self.dims[..site].iter().product();
        let after: usize = self.dims[site + 1..].iter().product();
        let gate_is_real = matrix.iter().all(|c| c.im == 0.0);
        if !gate_is_real {
            self.promote_to_complex();
        }
        match &mut self.storage {
            SvStorage::Real(amps) => {
                let m_re: Vec<f64> = matrix.iter().map(|c| c.re).collect();
                apply_one_site_slice(amps, before, d, after, &m_re);
            }
            SvStorage::Complex(amps) => {
                apply_one_site_slice(amps, before, d, after, matrix);
            }
        }
    }

    fn apply_two_site(&mut self, a: usize, b: usize, matrix: &[C64]) {
        let (da, db) = (self.dims[a], self.dims[b]);
        let (lo, hi, mat) = if a < b {
            (a, b, matrix.to_vec())
        } else {
            // Reorder gate from |p_a, p_b⟩ to |p_b, p_a⟩ so lo = b < hi = a.
            let dim = da * db;
            let mut perm = vec![C64::new(0.0, 0.0); dim * dim];
            for pa_out in 0..da {
                for pb_out in 0..db {
                    for pa_in in 0..da {
                        for pb_in in 0..db {
                            let src = (pa_out * db + pb_out) * dim + (pa_in * db + pb_in);
                            let dst = (pb_out * da + pa_out) * dim + (pb_in * da + pa_in);
                            perm[dst] = matrix[src];
                        }
                    }
                }
            }
            (b, a, perm)
        };
        let gate_is_real = mat.iter().all(|c| c.im == 0.0);
        if !gate_is_real {
            self.promote_to_complex();
        }
        let d_lo = self.dims[lo];
        let d_hi = self.dims[hi];
        let before: usize = self.dims[..lo].iter().product();
        let mid: usize = self.dims[lo + 1..hi].iter().product();
        let after: usize = self.dims[hi + 1..].iter().product();
        match &mut self.storage {
            SvStorage::Real(amps) => {
                let m_re: Vec<f64> = mat.iter().map(|c| c.re).collect();
                apply_two_site_slice(amps, before, d_lo, mid, d_hi, after, &m_re);
            }
            SvStorage::Complex(amps) => {
                apply_two_site_slice(amps, before, d_lo, mid, d_hi, after, &mat);
            }
        }
    }
}

fn validate_dims(dims: &[usize]) -> Result<usize, Error> {
    if dims.is_empty() {
        return Err(Error::InvalidArgument(
            "QuditStatevector requires at least one site".into(),
        ));
    }
    let mut total = 1usize;
    for (i, &d) in dims.iter().enumerate() {
        if d == 0 {
            return Err(Error::InvalidArgument(format!(
                "site {i} has dimension 0; dimensions must be >= 1"
            )));
        }
        total = total
            .checked_mul(d)
            .ok_or_else(|| Error::InvalidArgument("statevector dimension overflow".into()))?;
        if total > MAX_STATEVECTOR_DIM {
            return Err(Error::InvalidArgument(format!(
                "statevector dimension {total} exceeds limit {MAX_STATEVECTOR_DIM}"
            )));
        }
    }
    Ok(total)
}

fn apply_one_site_slice<T: QuditScalar>(
    amps: &mut [T],
    before: usize,
    d: usize,
    after: usize,
    u: &[T],
) {
    let block = d * after;
    let apply_block = |chunk: &mut [T]| {
        let mut tmp = vec![T::ZERO; d];
        for a in 0..after {
            for (p_out, slot) in tmp.iter_mut().enumerate().take(d) {
                let mut acc = T::ZERO;
                let row = p_out * d;
                for p_in in 0..d {
                    acc += u[row + p_in] * chunk[p_in * after + a];
                }
                *slot = acc;
            }
            for p_out in 0..d {
                chunk[p_out * after + a] = tmp[p_out];
            }
        }
    };
    if before * block >= 4096 && before >= 2 {
        amps.par_chunks_mut(block).for_each(apply_block);
    } else {
        amps.chunks_mut(block).for_each(apply_block);
    }
}

fn apply_two_site_slice<T: QuditScalar>(
    amps: &mut [T],
    before: usize,
    d_lo: usize,
    mid: usize,
    d_hi: usize,
    after: usize,
    u: &[T],
) {
    let stride_hi = after;
    let stride_mid = d_hi * after;
    let stride_lo = mid * stride_mid;
    let block = d_lo * stride_lo;
    let dim = d_lo * d_hi;

    let apply_block = |chunk: &mut [T]| {
        let mut inp = vec![T::ZERO; dim];
        let mut out = vec![T::ZERO; dim];
        for m in 0..mid {
            let m_off = m * stride_mid;
            for a in 0..after {
                let base = m_off + a;
                for p_lo in 0..d_lo {
                    let lo_off = p_lo * stride_lo + base;
                    for p_hi in 0..d_hi {
                        inp[p_lo * d_hi + p_hi] = chunk[lo_off + p_hi * stride_hi];
                    }
                }
                for (row, slot) in out.iter_mut().enumerate().take(dim) {
                    let mut acc = T::ZERO;
                    let r_off = row * dim;
                    for (col, &iv) in inp.iter().enumerate().take(dim) {
                        acc += u[r_off + col] * iv;
                    }
                    *slot = acc;
                }
                for p_lo in 0..d_lo {
                    let lo_off = p_lo * stride_lo + base;
                    for p_hi in 0..d_hi {
                        chunk[lo_off + p_hi * stride_hi] = out[p_lo * d_hi + p_hi];
                    }
                }
            }
        }
    };

    if before * block >= 4096 && before >= 2 {
        amps.par_chunks_mut(block).for_each(apply_block);
    } else {
        amps.chunks_mut(block).for_each(apply_block);
    }
}

/// Matrix-free linear operator applying a sparse [`QuditMpo`] directly to a
/// dense mixed-dimension statevector.
struct StatevectorMpoOp<'a> {
    mpo: &'a QuditMpo,
}

fn apply_mpo_statevector<T: QuditScalar>(mpo: &QuditMpo, x: &[T], out: &mut [T]) {
    let total = x.len();
    let is_real = mpo.is_real();
    let mut cur: Vec<T> = x.to_vec();
    let mut left_dim = 1usize;
    let mut right_dim = total;

    for site in &mpo.sites {
        let d = site.phys;
        let wl = site.left;
        let wr = site.right;
        let after = right_dim / d;
        let mut next = vec![T::ZERO; left_dim * d * wr * after];
        let tab = &site.by_right;

        let cur_ref = &cur;
        let in_stride = wl * d * after;
        let out_stride = d * wr * after;
        let process_left = |(l_idx, out_chunk): (usize, &mut [T])| {
            let cur_base = l_idx * in_stride;
            for &(b, p_out, start, end) in &tab.active {
                let dst = &mut out_chunk[(p_out as usize * wr + b as usize) * after..][..after];
                for idx in start..end {
                    let a = tab.in_bond[idx] as usize;
                    let p_in = tab.p_in[idx] as usize;
                    let coeff = tab.coeff[idx];
                    let src = &cur_ref[cur_base + (a * d + p_in) * after..][..after];
                    T::mpo_axpy_slice(dst, src, coeff, is_real);
                }
            }
        };

        if left_dim >= 4 && next.len() >= 4096 {
            next.par_chunks_mut(out_stride)
                .enumerate()
                .for_each(process_left);
        } else {
            next.chunks_mut(out_stride)
                .enumerate()
                .for_each(process_left);
        }

        cur = next;
        left_dim *= d;
        right_dim = after;
    }
    out.copy_from_slice(&cur);
}

impl LinearOperator<f64> for StatevectorMpoOp<'_> {
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        apply_mpo_statevector(self.mpo, x, out);
    }
}

impl LinearOperator<C64> for StatevectorMpoOp<'_> {
    fn apply(&self, x: &[C64], out: &mut [C64]) {
        apply_mpo_statevector(self.mpo, x, out);
    }
}

fn random_unit_real(dim: usize, seed: u64) -> Vec<f64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut v: Vec<f64> = (0..dim)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        })
        .collect();
    let nrm = norm(&v);
    if nrm > 0.0 {
        for x in &mut v {
            *x /= nrm;
        }
    } else if !v.is_empty() {
        v[0] = 1.0;
    }
    v
}

fn random_unit_complex(dim: usize, seed: u64) -> Vec<C64> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let mut v: Vec<C64> = (0..dim).map(|_| C64::new(next(), next())).collect();
    let nrm = norm(&v);
    if nrm > 0.0 {
        for x in &mut v {
            *x /= nrm;
        }
    } else if !v.is_empty() {
        v[0] = C64::new(1.0, 0.0);
    }
    v
}

impl QuditExecutor for QuditStatevector {
    fn exec_one_site(&mut self, site: usize, matrix: &[C64]) -> Result<(), Error> {
        self.apply_one_site(site, matrix);
        Ok(())
    }

    fn exec_two_site(&mut self, a: usize, b: usize, matrix: &[C64]) -> Result<(), Error> {
        self.apply_two_site(a, b, matrix);
        Ok(())
    }

    fn exec_phase(&mut self, phase: f64) {
        self.scale_phase(phase);
    }

    fn exec_evolve(
        &mut self,
        mpo: &QuditMpo,
        time: f64,
        _steps: Option<usize>,
    ) -> Result<(), Error> {
        self.evolve(mpo, time)
    }
}
