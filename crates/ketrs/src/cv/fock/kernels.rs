use super::super::fock_ops::{
    QuadEigen, hermite_fock_wavefunctions_with_tables, homodyne_grid_params,
    sample_heterodyne_from_rho_with_scratch, sample_homodyne_from_rho_with_grid,
};
use super::super::noise::{apply_amp_kraus_vec, apply_loss_kraus_vec};
use super::super::state::coherent_amplitudes_into_with_inv_sqrt;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rand::Rng;
use std::sync::Arc;

/// Packed block storage for a block-diagonal 2-mode Fock gate.
/// Uses purely real entries when all block elements have zero imaginary part
/// (e.g. `BS(θ, 0)` or `S₂(r, 0)`), cutting FLOPs and memory in half.
enum PackedBlockData {
    Real(Vec<f64>),
    Complex(Vec<C64>),
}

/// Contiguous packed active subblocks for a photon-number-conserving 2-mode
/// gate (`BS(θ, φ)` or Givens rotation) on cutoff `d`.
pub(crate) struct PackedSumBlocks {
    /// Active `count × count` subblocks for `s = 1..=2(d - 1)` in row-major order.
    data: PackedBlockData,
    /// `offsets[s - 1]` is the starting index in `data` for sector `s`.
    offsets: Vec<usize>,
}

impl PackedSumBlocks {
    /// Pack `(s + 1) × (s + 1)` blocks from `beam_splitter_blocks` /
    /// `build_two_mode_blocks` down to only the active `lo..=hi` Fock range.
    pub(crate) fn from_blocks(blocks: &[Vec<C64>], d: usize) -> Self {
        let mut packed = PackedSumBlocks {
            data: PackedBlockData::Complex(Vec::new()),
            offsets: Vec::new(),
        };
        packed.repack_from(blocks, d, true);
        packed
    }

    /// Repack `blocks` into `self`, reusing allocated storage when possible.
    /// When `allow_real` is `false`, keeps `Complex` storage without reallocating
    /// (used for reusable per-worker dynamic gate buffers).
    pub(crate) fn repack_from(&mut self, blocks: &[Vec<C64>], d: usize, allow_real: bool) {
        let max_s = 2 * d.saturating_sub(1);
        let mut total = 0usize;
        if self.offsets.len() != max_s {
            self.offsets.clear();
            self.offsets.reserve(max_s);
            for s in 1..=max_s {
                self.offsets.push(total);
                let lo = s.saturating_sub(d - 1);
                let hi = s.min(d - 1);
                let count = hi - lo + 1;
                total += count * count;
            }
        } else if let Some(&last_off) = self.offsets.last() {
            total = last_off + 1; // last sector s = 2(d-1) has count = 1
        }

        let mut buf = match std::mem::replace(&mut self.data, PackedBlockData::Complex(Vec::new()))
        {
            PackedBlockData::Complex(mut v) => {
                v.clear();
                v.reserve(total);
                v
            }
            PackedBlockData::Real(_) => Vec::with_capacity(total),
        };
        let mut all_real = allow_real;
        for (s, blk) in blocks.iter().enumerate().take(max_s + 1).skip(1) {
            let s1 = s + 1;
            let lo = s.saturating_sub(d - 1);
            let hi = s.min(d - 1);
            for out_na in lo..=hi {
                let row = out_na * s1;
                for &z in &blk[row + lo..=row + hi] {
                    if all_real && z.im != 0.0 {
                        all_real = false;
                    }
                    buf.push(z);
                }
            }
        }
        self.data = if all_real {
            PackedBlockData::Real(buf.into_iter().map(|z| z.re).collect())
        } else {
            PackedBlockData::Complex(buf)
        };
    }
}

/// Contiguous packed blocks for a photon-difference-conserving 2-mode gate
/// (`S₂(r e^{iφ})`) on cutoff `d`.
pub(crate) struct PackedDiffBlocks {
    /// Concatenated `len × len` blocks for `diff = -(d - 1)..=(d - 1)`.
    data: PackedBlockData,
    /// `offsets[idx]` is the starting index in `data` for block `idx`.
    offsets: Vec<usize>,
}

impl PackedDiffBlocks {
    /// Pack the `2d - 1` blocks returned by `two_mode_squeezing_blocks`.
    pub(crate) fn from_blocks(blocks: &[Vec<C64>]) -> Self {
        let mut packed = PackedDiffBlocks {
            data: PackedBlockData::Complex(Vec::new()),
            offsets: Vec::new(),
        };
        packed.repack_from(blocks, true);
        packed
    }

    /// Repack `blocks` into `self`, reusing allocated storage when possible.
    pub(crate) fn repack_from(&mut self, blocks: &[Vec<C64>], allow_real: bool) {
        let mut total = 0usize;
        if self.offsets.len() != blocks.len() {
            self.offsets.clear();
            self.offsets.reserve(blocks.len());
            for blk in blocks {
                self.offsets.push(total);
                total += blk.len();
            }
        } else if let (Some(&last_off), Some(last_blk)) = (self.offsets.last(), blocks.last()) {
            total = last_off + last_blk.len();
        }
        let mut buf = match std::mem::replace(&mut self.data, PackedBlockData::Complex(Vec::new()))
        {
            PackedBlockData::Complex(mut v) => {
                v.clear();
                v.reserve(total);
                v
            }
            PackedBlockData::Real(_) => Vec::with_capacity(total),
        };
        let mut all_real = allow_real;
        for blk in blocks {
            for &z in blk {
                if all_real && z.im != 0.0 {
                    all_real = false;
                }
                buf.push(z);
            }
        }
        self.data = if all_real {
            PackedBlockData::Real(buf.into_iter().map(|z| z.re).collect())
        } else {
            PackedBlockData::Complex(buf)
        };
    }
}

/// Maximum Fock cutoff for pre-contracting static `CX(s)` / `CZ(s)` into a
/// dense `(d²) × (d²)` matrix (at `d = 12`, `d⁴ = 20,736` entries ≈ 330 KB).
pub(crate) const QUAD_DENSE_MAX_CUTOFF: usize = 12;

/// Parameter-independent real quadrature eigenbasis matrices for `CX(s)` or `CZ(s)`,
/// shared across all gates of the same family in a compiled plan.
///
/// Since `vp[n, k] = i^n * vx[n, k]`, keeping `vx` real and folding the diagonal
/// `i^n` / `(-i)^n` phase factors into the `d × d` load/store turns all four
/// `faer` matmuls into real `f64` GEMMs (2× fewer FLOPs and 4× less basis memory).
pub(crate) struct QuadBases {
    pub(crate) big: usize,
    is_cx: bool,
    vx: Mat<f64>,
    vx_t: Mat<f64>,
}

impl QuadBases {
    pub(crate) fn new(qe: &QuadEigen, d: usize, is_cx: bool) -> Self {
        let big = qe.big;
        let vx = Mat::from_fn(d, big, |r, c| qe.vx[r * big + c]);
        let vx_t = vx.transpose().to_owned();
        QuadBases {
            big,
            is_cx,
            vx,
            vx_t,
        }
    }
}

/// Factored `W_a (Φ ⊙ (W_a† M W_b*)) W_b^T` representation for `CX(s)` / `CZ(s)`.
struct FactoredQuadProduct2 {
    bases: Arc<QuadBases>,
    phi_mat: Mat<C64>,
}

enum PrecompiledQuadProduct2Kind {
    /// Pre-contracted `(d²) × (d²)` row-major matrix indexed by `na * d + nb`.
    Dense(Vec<C64>),
    /// Factored `W_a (Φ ⊙ (W_a† M W_b*)) W_b^T` representation for larger `d`.
    Factored(Box<FactoredQuadProduct2>),
}

/// Precompiled quadrature-product operator for static `CX(s)` / `CZ(s)`.
pub(crate) struct PrecompiledQuadProduct2(PrecompiledQuadProduct2Kind);

impl PrecompiledQuadProduct2 {
    pub(crate) fn new(
        qe: &QuadEigen,
        bases: Option<Arc<QuadBases>>,
        d: usize,
        s: f64,
        is_cx: bool,
    ) -> Self {
        let big = qe.big;
        let sign = if is_cx { -0.5 * s } else { 0.5 * s };
        if d <= QUAD_DENSE_MAX_CUTOFF {
            let d2 = d * d;
            let mut u = vec![C64::new(0.0, 0.0); d2 * d2];
            let mut phi_row = vec![C64::new(0.0, 0.0); big];
            let mut tmp = vec![C64::new(0.0, 0.0); d * big];
            let mut bk = vec![C64::new(0.0, 0.0); d * d];
            for k in 0..big {
                let ek = qe.evals[k];
                for (p, &el) in phi_row.iter_mut().zip(&qe.evals) {
                    *p = C64::from_polar(1.0, sign * ek * el);
                }
                // tmp[nb, l] = W_b[nb, l] * exp(i * sign * ek * evals[l])
                for nb in 0..d {
                    let dst = &mut tmp[nb * big..(nb + 1) * big];
                    if is_cx {
                        let wb_row = &qe.vp[nb * big..(nb + 1) * big];
                        for l in 0..big {
                            dst[l] = wb_row[l] * phi_row[l];
                        }
                    } else {
                        let wb_row = &qe.vx[nb * big..(nb + 1) * big];
                        for l in 0..big {
                            dst[l] = phi_row[l] * wb_row[l];
                        }
                    }
                }
                // B_k[nb, mb] = sum_l tmp[nb, l] * W_b[mb, l]^*
                for nb in 0..d {
                    let t_row = &tmp[nb * big..(nb + 1) * big];
                    for mb in 0..d {
                        let mut acc = C64::new(0.0, 0.0);
                        if is_cx {
                            let wb_row = &qe.vp[mb * big..(mb + 1) * big];
                            for l in 0..big {
                                acc += t_row[l] * wb_row[l].conj();
                            }
                        } else {
                            let wb_row = &qe.vx[mb * big..(mb + 1) * big];
                            for l in 0..big {
                                acc += t_row[l] * wb_row[l];
                            }
                        }
                        bk[nb * d + mb] = acc;
                    }
                }
                // Accumulate U += (vx[:, k] vx[:, k]^T) ⊗ B_k
                for na in 0..d {
                    let vna = qe.vx[na * big + k];
                    if vna == 0.0 {
                        continue;
                    }
                    for ma in 0..d {
                        let a_wt = vna * qe.vx[ma * big + k];
                        if a_wt == 0.0 {
                            continue;
                        }
                        for nb in 0..d {
                            let u_row = (na * d + nb) * d2 + ma * d;
                            let b_row = nb * d;
                            for mb in 0..d {
                                u[u_row + mb] += bk[b_row + mb] * a_wt;
                            }
                        }
                    }
                }
            }
            return Self(PrecompiledQuadProduct2Kind::Dense(u));
        }

        let bases = bases.unwrap_or_else(|| Arc::new(QuadBases::new(qe, d, is_cx)));
        Self::new_factored(qe, bases, s, is_cx)
    }

    fn new_factored(qe: &QuadEigen, bases: Arc<QuadBases>, s: f64, is_cx: bool) -> Self {
        let big = qe.big;
        let sign = if is_cx { -0.5 * s } else { 0.5 * s };
        let phi_mat = Mat::from_fn(big, big, |k, l| {
            C64::from_polar(1.0, sign * qe.evals[k] * qe.evals[l])
        });
        Self(PrecompiledQuadProduct2Kind::Factored(Box::new(
            FactoredQuadProduct2 { bases, phi_mat },
        )))
    }
}

/// Reusable real/complex scratch matrices for applying `CX(s)` / `CZ(s)`
/// without per-call heap allocation.
pub(crate) struct QuadScratch {
    m_re: Mat<f64>,
    m_im: Mat<f64>,
    t1_re: Mat<f64>,
    t1_im: Mat<f64>,
    t2_re: Mat<f64>,
    t2_im: Mat<f64>,
    t3_re: Mat<f64>,
    t3_im: Mat<f64>,
    out_re: Mat<f64>,
    out_im: Mat<f64>,
    phi_mat: Mat<C64>,
}

impl QuadScratch {
    pub(crate) fn new(d: usize, big: usize) -> Self {
        QuadScratch {
            m_re: Mat::zeros(d, d),
            m_im: Mat::zeros(d, d),
            t1_re: Mat::zeros(big, d),
            t1_im: Mat::zeros(big, d),
            t2_re: Mat::zeros(big, big),
            t2_im: Mat::zeros(big, big),
            t3_re: Mat::zeros(d, big),
            t3_im: Mat::zeros(d, big),
            out_re: Mat::zeros(d, d),
            out_im: Mat::zeros(d, d),
            phi_mat: Mat::zeros(big, big),
        }
    }
}

/// Reusable scratch buffers for homodyne measurement projection.
#[derive(Default)]
pub(crate) struct HomodyneScratch {
    rho_m: Vec<C64>,
    psi: Vec<f64>,
    cdf: Vec<f64>,
    rot_phases: Vec<C64>,
}

/// Reusable scratch buffers for heterodyne measurement projection.
#[derive(Default)]
pub(crate) struct HeterodyneScratch {
    rho_m: Vec<C64>,
    coh: Vec<C64>,
    cdf: Vec<f64>,
}

/// Apply a diagonal 1-mode gate (`phases.len() == d`) sequentially in-place.
pub(crate) fn apply_diagonal_1_slice(amps: &mut [C64], d: usize, stride: usize, phases: &[C64]) {
    let one = C64::new(1.0, 0.0);
    if stride == 1 {
        for chunk in amps.chunks_exact_mut(d) {
            for (z, &ph) in chunk.iter_mut().zip(phases) {
                if ph != one {
                    *z *= ph;
                }
            }
        }
        return;
    }
    let block = stride * d;
    for chunk in amps.chunks_exact_mut(block) {
        for (n, &ph) in phases.iter().enumerate() {
            if ph != one {
                for z in &mut chunk[n * stride..(n + 1) * stride] {
                    *z *= ph;
                }
            }
        }
    }
}

/// Apply a dense 1-mode gate (`u` row-major `d × d`) sequentially using
/// caller-owned `scratch` (`scratch.len() >= d * stride`).
pub(crate) fn apply_dense_1_slice(
    amps: &mut [C64],
    d: usize,
    stride: usize,
    u: &[C64],
    scratch: &mut [C64],
) {
    let zero = C64::new(0.0, 0.0);
    if stride == 1 {
        let tmp = &mut scratch[..d];
        for chunk in amps.chunks_exact_mut(d) {
            let mut first_nz = d;
            let mut last_nz = 0usize;
            for (c, &z) in chunk.iter().enumerate() {
                tmp[c] = z;
                if z.re != 0.0 || z.im != 0.0 {
                    if first_nz == d {
                        first_nz = c;
                    }
                    last_nz = c;
                }
            }
            if first_nz == d {
                continue;
            }
            let x_slice = &tmp[first_nz..=last_nz];
            for (r, out_slot) in chunk.iter_mut().enumerate() {
                let row = &u[r * d + first_nz..=r * d + last_nz];
                let mut acc = zero;
                for (&m, &v) in row.iter().zip(x_slice) {
                    acc += m * v;
                }
                *out_slot = acc;
            }
        }
    } else {
        let block = d * stride;
        let out = &mut scratch[..block];
        for chunk in amps.chunks_exact_mut(block) {
            if !chunk.iter().any(|z| z.re != 0.0 || z.im != 0.0) {
                continue;
            }
            out.fill(zero);
            for r in 0..d {
                let dst = &mut out[r * stride..(r + 1) * stride];
                let u_row = &u[r * d..(r + 1) * d];
                for (c, &uc) in u_row.iter().enumerate() {
                    if uc.re == 0.0 && uc.im == 0.0 {
                        continue;
                    }
                    let src = &chunk[c * stride..(c + 1) * stride];
                    for (y, &x) in dst.iter_mut().zip(src) {
                        *y += uc * x;
                    }
                }
            }
            chunk.copy_from_slice(out);
        }
    }
}

/// Apply a parity-preserving single-mode unitary (such as squeezing) split into
/// even (`d_even × d_even`) and odd (`d_odd × d_odd`) blocks using `Par::Seq`
/// `faer` GEMMs and the caller's reusable `scratch` buffer.
pub(crate) fn apply_parity_1_slice(
    amps: &mut [C64],
    d: usize,
    stride: usize,
    u_even: &[C64],
    u_odd: &[C64],
    scratch: &mut [C64],
) {
    let d_even = d.div_ceil(2);
    let d_odd = d / 2;
    let one = C64::new(1.0, 0.0);
    let ue_mat = MatRef::from_row_major_slice(u_even, d_even, d_even);
    let uo_mat = MatRef::from_row_major_slice(u_odd, d_odd, d_odd);

    if stride == 1 {
        let n_outer = amps.len() / d;
        if n_outer == 1 {
            for r in 0..d_even {
                let mut acc = C64::new(0.0, 0.0);
                let row = r * d_even;
                for c in 0..d_even {
                    acc += u_even[row + c] * amps[2 * c];
                }
                scratch[2 * r] = acc;
            }
            for r in 0..d_odd {
                let mut acc = C64::new(0.0, 0.0);
                let row = r * d_odd;
                for c in 0..d_odd {
                    acc += u_odd[row + c] * amps[2 * c + 1];
                }
                scratch[2 * r + 1] = acc;
            }
            amps.copy_from_slice(&scratch[..d]);
            return;
        }
        let tile = (n_outer / 2).clamp(1, 128);
        for c0 in (0..n_outer).step_by(tile) {
            let cols = (n_outer - c0).min(tile);
            let half = d_even * cols;
            let (in_buf, out_buf) = scratch.split_at_mut(half);
            // Even block (col-major: col `c` holds `d_even` entries)
            for c in 0..cols {
                let base = (c0 + c) * d;
                let dst = c * d_even;
                for r in 0..d_even {
                    in_buf[dst + r] = amps[base + 2 * r];
                }
            }
            {
                let in_m = MatRef::from_column_major_slice(in_buf, d_even, cols);
                let out_m = MatMut::from_column_major_slice_mut(&mut out_buf[..half], d_even, cols);
                faer_matmul(out_m, Accum::Replace, ue_mat, in_m, one, Par::Seq);
            }
            for c in 0..cols {
                let base = (c0 + c) * d;
                let src = c * d_even;
                for r in 0..d_even {
                    amps[base + 2 * r] = out_buf[src + r];
                }
            }
            // Odd block
            if d_odd > 0 {
                let odd_len = d_odd * cols;
                for c in 0..cols {
                    let base = (c0 + c) * d + 1;
                    let dst = c * d_odd;
                    for r in 0..d_odd {
                        in_buf[dst + r] = amps[base + 2 * r];
                    }
                }
                {
                    let in_m = MatRef::from_column_major_slice(&in_buf[..odd_len], d_odd, cols);
                    let out_m =
                        MatMut::from_column_major_slice_mut(&mut out_buf[..odd_len], d_odd, cols);
                    faer_matmul(out_m, Accum::Replace, uo_mat, in_m, one, Par::Seq);
                }
                for c in 0..cols {
                    let base = (c0 + c) * d + 1;
                    let src = c * d_odd;
                    for r in 0..d_odd {
                        amps[base + 2 * r] = out_buf[src + r];
                    }
                }
            }
        }
        return;
    }

    let block = stride * d;
    for chunk in amps.chunks_exact_mut(block) {
        {
            let in_e = MatRef::from_row_major_slice_with_stride(chunk, d_even, stride, 2 * stride);
            let out_e =
                MatMut::from_row_major_slice_mut(&mut scratch[..d_even * stride], d_even, stride);
            faer_matmul(out_e, Accum::Replace, ue_mat, in_e, one, Par::Seq);
        }
        for r in 0..d_even {
            chunk[(2 * r) * stride..(2 * r + 1) * stride]
                .copy_from_slice(&scratch[r * stride..(r + 1) * stride]);
        }
        if d_odd > 0 {
            {
                let in_o = MatRef::from_row_major_slice_with_stride(
                    &chunk[stride..],
                    d_odd,
                    stride,
                    2 * stride,
                );
                let out_o =
                    MatMut::from_row_major_slice_mut(&mut scratch[..d_odd * stride], d_odd, stride);
                faer_matmul(out_o, Accum::Replace, uo_mat, in_o, one, Par::Seq);
            }
            for r in 0..d_odd {
                chunk[(2 * r + 1) * stride..(2 * r + 2) * stride]
                    .copy_from_slice(&scratch[r * stride..(r + 1) * stride]);
            }
        }
    }
}

/// Apply a diagonal Cross-Kerr gate (`phases` row-major `d × d`) sequentially;
/// iterates tile bases directly and skips `na == 0` and `nb == 0` (phase 1).
pub(crate) fn apply_cross_kerr_slice(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    phases: &[C64],
) {
    if d <= 1 {
        return;
    }
    let one = C64::new(1.0, 0.0);
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;
    if s_lo == 1 {
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base0 = o_base + mid * mid_stride;
                for na in 1..d {
                    let a_off = base0 + na * sa;
                    let row = na * d;
                    for nb in 1..d {
                        let ph = phases[row + nb];
                        if ph != one {
                            amps[a_off + nb * sb] *= ph;
                        }
                    }
                }
            }
        }
        return;
    }
    for outer in 0..n_outer {
        let o_base = outer * outer_stride;
        for mid in 0..n_mid {
            let base0 = o_base + mid * mid_stride;
            for na in 1..d {
                let a_off = base0 + na * sa;
                let row = na * d;
                for nb in 1..d {
                    let ph = phases[row + nb];
                    if ph != one {
                        let off = a_off + nb * sb;
                        for z in &mut amps[off..off + s_lo] {
                            *z *= ph;
                        }
                    }
                }
            }
        }
    }
}

/// Scalar element of a packed 2-mode Fock block (`f64` or `C64`), allowing a
/// single monomorphized kernel for both real and complex blocks.
trait BlockElem: Copy {
    fn is_zero(self) -> bool;
    fn mac(self, v: C64, ar: &mut f64, ai: &mut f64);
}

impl BlockElem for f64 {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline(always)]
    fn mac(self, v: C64, ar: &mut f64, ai: &mut f64) {
        *ar += self * v.re;
        *ai += self * v.im;
    }
}

impl BlockElem for C64 {
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    #[inline(always)]
    fn mac(self, v: C64, ar: &mut f64, ai: &mut f64) {
        *ar += self.re * v.re - self.im * v.im;
        *ai += self.re * v.im + self.im * v.re;
    }
}

/// Strided sector descriptor inside a Fock statevector for block-sparse 2-mode
/// gates (`count` amplitudes starting at `start` separated by `step`).
#[derive(Clone, Copy)]
struct SectorSpan {
    start: usize,
    step: isize,
    count: usize,
}

/// Fock cutoff and per-mode stride for single-mode kernels.
#[derive(Clone, Copy)]
pub(crate) struct ModeLayout {
    pub(crate) d: usize,
    pub(crate) stride: usize,
}

/// Fock cutoff and per-mode strides for two-mode kernels.
#[derive(Clone, Copy)]
pub(crate) struct TwoModeLayout {
    pub(crate) d: usize,
    pub(crate) sa: usize,
    pub(crate) sb: usize,
}

/// Pre-rotation applied before homodyne projection onto `x̂`.
#[derive(Clone, Copy)]
pub(crate) enum HomodyneRotation<'a> {
    None,
    Static(&'a [C64]),
    Dynamic(f64),
}

/// Precomputed Hermite-Gauss grid and square-root tables for homodyne sampling.
#[derive(Clone, Copy)]
pub(crate) struct HomodyneTables<'a> {
    pub(crate) psi_grid: &'a [f64],
    pub(crate) sqrt_t: &'a [f64],
    pub(crate) inv_sqrt: &'a [f64],
}

/// Reusable probability scratch buffers for precompiled Kraus trajectory jumps.
pub(crate) struct KrausScratch<'a> {
    pub(crate) probs: &'a mut [f64],
    pub(crate) mode_probs: &'a mut [f64],
}

/// 4-row unrolled matrix-vector multiply on `nz_range` with pre-sliced rows so
/// the inner loop has no per-element bounds checks.
/// Note: on the final write of a sector, `out_idx.wrapping_add_signed(step)`
/// may wrap below 0 when `step < 0`, which is safe because the wrapped value
/// is never dereferenced.
#[inline(always)]
fn matvec_4x<T: BlockElem>(
    blk: &[T],
    span: SectorSpan,
    buf_in: &[C64],
    nz_range: std::ops::RangeInclusive<usize>,
    amps: &mut [C64],
) {
    let SectorSpan { start, step, count } = span;
    let first_nz = *nz_range.start();
    let x = &buf_in[nz_range];
    let n_nz = x.len();
    let mut out = 0usize;
    let mut out_idx = start;
    while out + 4 <= count {
        let r0 = &blk[out * count + first_nz..out * count + first_nz + n_nz];
        let r1 = &blk[(out + 1) * count + first_nz..(out + 1) * count + first_nz + n_nz];
        let r2 = &blk[(out + 2) * count + first_nz..(out + 2) * count + first_nz + n_nz];
        let r3 = &blk[(out + 3) * count + first_nz..(out + 3) * count + first_nz + n_nz];
        let (mut a0r, mut a0i) = (0.0f64, 0.0f64);
        let (mut a1r, mut a1i) = (0.0f64, 0.0f64);
        let (mut a2r, mut a2i) = (0.0f64, 0.0f64);
        let (mut a3r, mut a3i) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            r0[i].mac(v, &mut a0r, &mut a0i);
            r1[i].mac(v, &mut a1r, &mut a1i);
            r2[i].mac(v, &mut a2r, &mut a2i);
            r3[i].mac(v, &mut a3r, &mut a3i);
        }
        amps[out_idx] = C64::new(a0r, a0i);
        out_idx = out_idx.wrapping_add_signed(step);
        amps[out_idx] = C64::new(a1r, a1i);
        out_idx = out_idx.wrapping_add_signed(step);
        amps[out_idx] = C64::new(a2r, a2i);
        out_idx = out_idx.wrapping_add_signed(step);
        amps[out_idx] = C64::new(a3r, a3i);
        out_idx = out_idx.wrapping_add_signed(step);
        out += 4;
    }
    while out < count {
        let r0 = &blk[out * count + first_nz..out * count + first_nz + n_nz];
        let (mut a0r, mut a0i) = (0.0f64, 0.0f64);
        for (&m0, &v) in r0.iter().zip(x) {
            m0.mac(v, &mut a0r, &mut a0i);
        }
        amps[out_idx] = C64::new(a0r, a0i);
        out_idx = out_idx.wrapping_add_signed(step);
        out += 1;
    }
}

/// Register-blocked linear combination of `nz_indices.len()` contiguous slices
/// of length `s_lo` in `scratch`, writing once into `dst[..s_lo]`.
#[inline(always)]
fn axpy_tiled<T: BlockElem>(
    row: &[T],
    nz_indices: &[usize],
    scratch: &[C64],
    dst: &mut [C64],
    s_lo: usize,
) {
    let mut i0 = 0usize;
    while i0 + 4 <= s_lo {
        let mut ar = [0.0f64; 4];
        let mut ai = [0.0f64; 4];
        for (k, &inp) in nz_indices.iter().enumerate() {
            let m = row[inp];
            if m.is_zero() {
                continue;
            }
            let src = &scratch[k * s_lo + i0..k * s_lo + i0 + 4];
            for j in 0..4 {
                m.mac(src[j], &mut ar[j], &mut ai[j]);
            }
        }
        for j in 0..4 {
            dst[i0 + j] = C64::new(ar[j], ai[j]);
        }
        i0 += 4;
    }
    for (off, out_slot) in dst[i0..s_lo].iter_mut().enumerate() {
        let i = i0 + off;
        let (mut ar, mut ai) = (0.0f64, 0.0f64);
        for (k, &inp) in nz_indices.iter().enumerate() {
            let m = row[inp];
            if m.is_zero() {
                continue;
            }
            m.mac(scratch[k * s_lo + i], &mut ar, &mut ai);
        }
        *out_slot = C64::new(ar, ai);
    }
}

/// Apply one sector (`span.count × span.count` block `blk`) at `span.start`
/// with element stride `span.step` for scalar (`s_lo == 1`) inner stride.
#[inline(always)]
fn apply_sector_1<T: BlockElem>(amps: &mut [C64], span: SectorSpan, blk: &[T], buf_in: &mut [C64]) {
    let SectorSpan { start, step, count } = span;
    let mut first_nz = count;
    let mut last_nz = 0usize;
    let mut idx = start;
    for (i, slot) in buf_in.iter_mut().enumerate().take(count) {
        let v = amps[idx];
        *slot = v;
        if v.re != 0.0 || v.im != 0.0 {
            if first_nz == count {
                first_nz = i;
            }
            last_nz = i;
        }
        idx = idx.wrapping_add_signed(step);
    }
    if first_nz < count {
        matvec_4x(blk, span, buf_in, first_nz..=last_nz, amps);
    }
}

/// Tile width over inner contiguous slice `s_lo` in 2-mode block-sparse gates,
/// keeping per-thread scratch L1-resident and loading each block once per tile.
pub(super) const SECTOR_TILE: usize = 64;

#[inline(always)]
fn apply_sector_strided<T: BlockElem>(
    amps: &mut [C64],
    span: SectorSpan,
    s_lo: usize,
    blk: &[T],
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    let SectorSpan { start, step, count } = span;
    for i_base in (0..s_lo).step_by(SECTOR_TILE) {
        let tile = (s_lo - i_base).min(SECTOR_TILE);
        nz_indices.clear();
        let mut idx = start;
        for i in 0..count {
            let slice = &amps[idx + i_base..idx + i_base + tile];
            if slice.iter().any(|z| z.re != 0.0 || z.im != 0.0) {
                let dst_off = nz_indices.len() * tile;
                scratch[dst_off..dst_off + tile].copy_from_slice(slice);
                nz_indices.push(i);
            }
            idx = idx.wrapping_add_signed(step);
        }
        if nz_indices.is_empty() {
            continue;
        }
        let mut out_idx = start;
        for out in 0..count {
            let row = &blk[out * count..(out + 1) * count];
            let dst = &mut amps[out_idx + i_base..out_idx + i_base + tile];
            axpy_tiled(row, nz_indices, scratch, dst, tile);
            out_idx = out_idx.wrapping_add_signed(step);
        }
    }
}

fn apply_sum_sweep<T: BlockElem>(
    amps: &mut [C64],
    layout: TwoModeLayout,
    data: &[T],
    offsets: &[usize],
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    let TwoModeLayout { d, sa, sb } = layout;
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;
    let max_s = 2 * (d - 1);
    let step = sa as isize - sb as isize;

    if s_lo == 1 {
        let buf_in = &mut scratch[..d];
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for s in 1..=max_s {
                    let lo = s.saturating_sub(d - 1);
                    let hi = s.min(d - 1);
                    let span = SectorSpan {
                        start: base + lo * sa + (s - lo) * sb,
                        step,
                        count: hi - lo + 1,
                    };
                    let blk = &data[offsets[s - 1]..];
                    apply_sector_1(amps, span, blk, buf_in);
                }
            }
        }
    } else {
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for s in 1..=max_s {
                    let lo = s.saturating_sub(d - 1);
                    let hi = s.min(d - 1);
                    let span = SectorSpan {
                        start: base + lo * sa + (s - lo) * sb,
                        step,
                        count: hi - lo + 1,
                    };
                    let blk = &data[offsets[s - 1]..];
                    apply_sector_strided(amps, span, s_lo, blk, scratch, nz_indices);
                }
            }
        }
    }
}

fn apply_diff_sweep<T: BlockElem>(
    amps: &mut [C64],
    layout: TwoModeLayout,
    data: &[T],
    offsets: &[usize],
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    let TwoModeLayout { d, sa, sb } = layout;
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;
    let step = (sa + sb) as isize;
    let n_blocks = 2 * d - 1;

    if s_lo == 1 {
        let buf_in = &mut scratch[..d];
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for (blk_idx, &blk_off) in offsets.iter().enumerate().take(n_blocks) {
                    let diff = blk_idx as isize - (d as isize - 1);
                    let oa = diff.max(0) as usize;
                    let ob = (-diff).max(0) as usize;
                    let span = SectorSpan {
                        start: base + oa * sa + ob * sb,
                        step,
                        count: d - diff.unsigned_abs(),
                    };
                    let blk = &data[blk_off..];
                    apply_sector_1(amps, span, blk, buf_in);
                }
            }
        }
    } else {
        for outer in 0..n_outer {
            let o_base = outer * outer_stride;
            for mid in 0..n_mid {
                let base = o_base + mid * mid_stride;
                for (blk_idx, &blk_off) in offsets.iter().enumerate().take(n_blocks) {
                    let diff = blk_idx as isize - (d as isize - 1);
                    let oa = diff.max(0) as usize;
                    let ob = (-diff).max(0) as usize;
                    let span = SectorSpan {
                        start: base + oa * sa + ob * sb,
                        step,
                        count: d - diff.unsigned_abs(),
                    };
                    let blk = &data[blk_off..];
                    apply_sector_strided(amps, span, s_lo, blk, scratch, nz_indices);
                }
            }
        }
    }
}

/// Apply a precompiled photon-number-conserving 2-mode gate sequentially
/// without heap allocations.
pub(crate) fn apply_sum_conserving_2_packed(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    blocks: &PackedSumBlocks,
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    if d <= 1 {
        return;
    }
    let layout = TwoModeLayout { d, sa, sb };
    match &blocks.data {
        PackedBlockData::Real(data) => {
            apply_sum_sweep(amps, layout, data, &blocks.offsets, scratch, nz_indices);
        }
        PackedBlockData::Complex(data) => {
            apply_sum_sweep(amps, layout, data, &blocks.offsets, scratch, nz_indices);
        }
    }
}

/// Apply a precompiled photon-difference-conserving 2-mode gate sequentially
/// without heap allocations.
pub(crate) fn apply_diff_conserving_2_packed(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    blocks: &PackedDiffBlocks,
    scratch: &mut [C64],
    nz_indices: &mut Vec<usize>,
) {
    if d == 0 {
        return;
    }
    let layout = TwoModeLayout { d, sa, sb };
    match &blocks.data {
        PackedBlockData::Real(data) => {
            apply_diff_sweep(amps, layout, data, &blocks.offsets, scratch, nz_indices);
        }
        PackedBlockData::Complex(data) => {
            apply_diff_sweep(amps, layout, data, &blocks.offsets, scratch, nz_indices);
        }
    }
}

/// Apply a factored quadrature-product operator `W_a (Φ ⊙ (W_a† M W_b*)) W_b^T`
/// using precomputed real `vx` / `vx_t` bases and `phi_mat` (zero heap allocations,
/// real GEMMs for 2× fewer FLOPs).
pub(super) fn apply_quad_factored_with_phi(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    bases: &QuadBases,
    phi_mat: &Mat<C64>,
    qs: &mut QuadScratch,
) {
    let big = bases.big;
    let is_cx = bases.is_cx;
    let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
    let mid_stride = s_lo * d;
    let outer_stride = s_hi * d;
    let n_mid = s_hi / mid_stride;
    let n_outer = amps.len() / outer_stride;

    for outer in 0..n_outer {
        let o_base = outer * outer_stride;
        for mid in 0..n_mid {
            let base0 = o_base + mid * mid_stride;
            for inner in 0..s_lo {
                let base = base0 + inner;
                let mut any_nz = false;
                if is_cx {
                    // Fold (-i)^nb into M columns so W_b* = diag((-i)^n) * vx becomes real vx.
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        match nb & 3 {
                            0 => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = v.re;
                                    qs.m_im[(na, nb)] = v.im;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                            1 => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = v.im;
                                    qs.m_im[(na, nb)] = -v.re;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                            2 => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = -v.re;
                                    qs.m_im[(na, nb)] = -v.im;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                            _ => {
                                for na in 0..d {
                                    let v = amps[b_off + na * sa];
                                    qs.m_re[(na, nb)] = -v.im;
                                    qs.m_im[(na, nb)] = v.re;
                                    any_nz |= v.re != 0.0 || v.im != 0.0;
                                }
                            }
                        }
                    }
                } else {
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        for na in 0..d {
                            let v = amps[b_off + na * sa];
                            qs.m_re[(na, nb)] = v.re;
                            qs.m_im[(na, nb)] = v.im;
                            any_nz |= v.re != 0.0 || v.im != 0.0;
                        }
                    }
                }
                if !any_nz {
                    continue;
                }
                // T1 = vx^T * M (real × complex -> 2 real GEMMs)
                faer_matmul(
                    qs.t1_re.as_mut(),
                    Accum::Replace,
                    bases.vx_t.as_ref(),
                    qs.m_re.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.t1_im.as_mut(),
                    Accum::Replace,
                    bases.vx_t.as_ref(),
                    qs.m_im.as_ref(),
                    1.0,
                    Par::Seq,
                );
                // T2 = T1 * vx (2 real GEMMs)
                faer_matmul(
                    qs.t2_re.as_mut(),
                    Accum::Replace,
                    qs.t1_re.as_ref(),
                    bases.vx.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.t2_im.as_mut(),
                    Accum::Replace,
                    qs.t1_im.as_ref(),
                    bases.vx.as_ref(),
                    1.0,
                    Par::Seq,
                );
                // T2 = Φ ⊙ T2 (column-major sweep for cache locality)
                for l in 0..big {
                    for k in 0..big {
                        let p = phi_mat[(k, l)];
                        let tr = qs.t2_re[(k, l)];
                        let ti = qs.t2_im[(k, l)];
                        qs.t2_re[(k, l)] = tr * p.re - ti * p.im;
                        qs.t2_im[(k, l)] = tr * p.im + ti * p.re;
                    }
                }
                // T3 = vx * T2 (2 real GEMMs)
                faer_matmul(
                    qs.t3_re.as_mut(),
                    Accum::Replace,
                    bases.vx.as_ref(),
                    qs.t2_re.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.t3_im.as_mut(),
                    Accum::Replace,
                    bases.vx.as_ref(),
                    qs.t2_im.as_ref(),
                    1.0,
                    Par::Seq,
                );
                // Out = T3 * vx^T (2 real GEMMs)
                faer_matmul(
                    qs.out_re.as_mut(),
                    Accum::Replace,
                    qs.t3_re.as_ref(),
                    bases.vx_t.as_ref(),
                    1.0,
                    Par::Seq,
                );
                faer_matmul(
                    qs.out_im.as_mut(),
                    Accum::Replace,
                    qs.t3_im.as_ref(),
                    bases.vx_t.as_ref(),
                    1.0,
                    Par::Seq,
                );
                if is_cx {
                    // Fold i^nb back onto Out columns for W_b^T = vx^T * diag(i^n).
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        match nb & 3 {
                            0 => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(qs.out_re[(na, nb)], qs.out_im[(na, nb)]);
                                }
                            }
                            1 => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(-qs.out_im[(na, nb)], qs.out_re[(na, nb)]);
                                }
                            }
                            2 => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(-qs.out_re[(na, nb)], -qs.out_im[(na, nb)]);
                                }
                            }
                            _ => {
                                for na in 0..d {
                                    amps[b_off + na * sa] =
                                        C64::new(qs.out_im[(na, nb)], -qs.out_re[(na, nb)]);
                                }
                            }
                        }
                    }
                } else {
                    for nb in 0..d {
                        let b_off = base + nb * sb;
                        for na in 0..d {
                            amps[b_off + na * sa] =
                                C64::new(qs.out_re[(na, nb)], qs.out_im[(na, nb)]);
                        }
                    }
                }
            }
        }
    }
}

/// Apply a precompiled `CX(s)` or `CZ(s)` operator sequentially using reusable
/// scratch buffers (`scratch.len() >= d * d` for `Dense`, `qs` for `Factored`).
pub(crate) fn apply_quad_product_2_slice(
    amps: &mut [C64],
    d: usize,
    sa: usize,
    sb: usize,
    op: &PrecompiledQuadProduct2,
    scratch: &mut [C64],
    qs: &mut Option<QuadScratch>,
) {
    match &op.0 {
        PrecompiledQuadProduct2Kind::Dense(u) => {
            let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
            let mid_stride = s_lo * d;
            let outer_stride = s_hi * d;
            let n_mid = s_hi / mid_stride;
            let n_outer = amps.len() / outer_stride;
            let d2 = d * d;
            let buf_in = &mut scratch[..d2];
            let zero = C64::new(0.0, 0.0);
            for outer in 0..n_outer {
                let o_base = outer * outer_stride;
                for mid in 0..n_mid {
                    let base0 = o_base + mid * mid_stride;
                    for inner in 0..s_lo {
                        let base = base0 + inner;
                        let mut first_nz = d2;
                        let mut last_nz = 0usize;
                        for na in 0..d {
                            let a_off = base + na * sa;
                            let row = na * d;
                            for nb in 0..d {
                                let v = amps[a_off + nb * sb];
                                let idx = row + nb;
                                buf_in[idx] = v;
                                if v.re != 0.0 || v.im != 0.0 {
                                    if first_nz == d2 {
                                        first_nz = idx;
                                    }
                                    last_nz = idx;
                                }
                            }
                        }
                        if first_nz == d2 {
                            continue;
                        }
                        let x_slice = &buf_in[first_nz..=last_nz];
                        for na in 0..d {
                            let a_off = base + na * sa;
                            for nb in 0..d {
                                let u_off = (na * d + nb) * d2;
                                let u_row = &u[u_off + first_nz..=u_off + last_nz];
                                let mut acc = zero;
                                for (&m, &v) in u_row.iter().zip(x_slice) {
                                    acc += m * v;
                                }
                                amps[a_off + nb * sb] = acc;
                            }
                        }
                    }
                }
            }
        }
        PrecompiledQuadProduct2Kind::Factored(f) => {
            let qs = qs.get_or_insert_with(|| QuadScratch::new(d, f.bases.big));
            apply_quad_factored_with_phi(amps, d, sa, sb, &f.bases, &f.phi_mat, qs);
        }
    }
}

/// Apply a dynamic (feed-forward) `CX(s)` or `CZ(s)` gate using precompiled
/// `qe` and `bases` and writing `Φ` into `qs.phi_mat` without allocating or
/// locking any mutex.
pub(crate) fn apply_quad_product_2_dynamic_slice(
    amps: &mut [C64],
    layout: TwoModeLayout,
    qe: &QuadEigen,
    bases: &QuadBases,
    s: f64,
    qs: &mut Option<QuadScratch>,
) {
    let TwoModeLayout { d, sa, sb } = layout;
    let big = bases.big;
    let qs = qs.get_or_insert_with(|| QuadScratch::new(d, big));
    let mut phi_mat = std::mem::replace(&mut qs.phi_mat, Mat::new());
    let sign = if bases.is_cx { -0.5 * s } else { 0.5 * s };
    for k in 0..big {
        let ek = qe.evals[k];
        for l in 0..big {
            phi_mat[(k, l)] = C64::from_polar(1.0, sign * ek * qe.evals[l]);
        }
    }
    apply_quad_factored_with_phi(amps, d, sa, sb, bases, &phi_mat, qs);
    qs.phi_mat = phi_mat;
}

/// Sample an index from unnormalised non-negative weights `probs`, falling back
/// to the last positive entry on floating-point rounding.
#[inline]
pub(super) fn sample_index<R: Rng + ?Sized>(probs: &[f64], rng: &mut R) -> usize {
    let total: f64 = probs.iter().sum();
    let u = rng.random::<f64>() * total;
    let mut cum = 0.0;
    let last_nonzero = probs.iter().rposition(|&p| p > 0.0).unwrap_or(0);
    for (k, &p) in probs.iter().enumerate() {
        cum += p;
        if u < cum {
            return k;
        }
    }
    last_nonzero
}

/// Compute per-level marginal photon-number probabilities `probs[0..d]` for the
/// mode at `stride`.
#[inline]
pub(super) fn mode_photon_probs(src: &[C64], d: usize, stride: usize, probs: &mut [f64]) {
    let probs = &mut probs[..d];
    probs.fill(0.0);
    let block = stride * d;
    let n_outer = src.len() / block;
    if stride == 1 {
        for outer in 0..n_outer {
            let base = outer * d;
            for (n, p_slot) in probs.iter_mut().enumerate() {
                *p_slot += src[base + n].norm_sqr();
            }
        }
    } else {
        for outer in 0..n_outer {
            let base = outer * block;
            for (n, p_slot) in probs.iter_mut().enumerate() {
                let off = base + n * stride;
                *p_slot += src[off..off + stride]
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum::<f64>();
            }
        }
    }
}

/// Fused destructive photon-number measurement + drop of the measured mode
/// directly from `src` (`len`) into `dst` (`len / d`).
pub(crate) fn measure_photons_and_drop<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    probs: &mut [f64],
    rng: &mut R,
) -> usize {
    let block = stride * d;
    let n_outer = src.len() / block;
    mode_photon_probs(src, d, stride, probs);
    let outcome = sample_index(&probs[..d], rng);
    let inv_norm = if probs[outcome] > 0.0 {
        1.0 / probs[outcome].sqrt()
    } else {
        0.0
    };

    if stride == 1 {
        for (outer, y) in dst[..n_outer].iter_mut().enumerate() {
            *y = src[outer * d + outcome] * inv_norm;
        }
    } else {
        for outer in 0..n_outer {
            let src_off = outer * block + outcome * stride;
            let dst_off = outer * stride;
            let s_slice = &src[src_off..src_off + stride];
            let d_slice = &mut dst[dst_off..dst_off + stride];
            for (y, &x) in d_slice.iter_mut().zip(s_slice) {
                *y = x * inv_norm;
            }
        }
    }
    outcome
}

pub(super) fn reduced_mode_rho_into(amps: &[C64], d: usize, stride: usize, rho_m: &mut Vec<C64>) {
    let zero = C64::new(0.0, 0.0);
    rho_m.resize(d * d, zero);
    rho_m.fill(zero);
    if stride == 1 {
        for v in amps.chunks_exact(d) {
            for n1 in 0..d {
                let c1 = v[n1];
                if c1.re == 0.0 && c1.im == 0.0 {
                    continue;
                }
                let row = n1 * d;
                for n2 in n1..d {
                    rho_m[row + n2] += c1 * v[n2].conj();
                }
            }
        }
    } else {
        let block = stride * d;
        let n_outer = amps.len() / block;
        for outer in 0..n_outer {
            let base = outer * block;
            for n1 in 0..d {
                let s1 = &amps[base + n1 * stride..base + (n1 + 1) * stride];
                for n2 in n1..d {
                    let s2 = &amps[base + n2 * stride..base + (n2 + 1) * stride];
                    let mut acc = zero;
                    for i in 0..stride {
                        acc += s1[i] * s2[i].conj();
                    }
                    rho_m[n1 * d + n2] += acc;
                }
            }
        }
    }
    for n1 in 0..d {
        for n2 in (n1 + 1)..d {
            rho_m[n2 * d + n1] = rho_m[n1 * d + n2].conj();
        }
    }
}

/// Precompute the Hermite-Gauss wavefunction grid (`n_grid × d`, row-major)
/// used by homodyne sampling on cutoff `d`.
pub(crate) fn precompute_homodyne_grid(d: usize, sqrt_t: &[f64], inv_sqrt: &[f64]) -> Vec<f64> {
    let (q_max, n_grid, dq) = homodyne_grid_params(d);
    let mut table = vec![0.0f64; n_grid * d];
    for g in 0..n_grid {
        let q = -q_max + (g as f64 + 0.5) * dq;
        hermite_fock_wavefunctions_with_tables(
            q,
            d,
            &mut table[g * d..(g + 1) * d],
            sqrt_t,
            inv_sqrt,
        );
    }
    table
}

/// Fused destructive homodyne measurement + drop of the measured mode from
/// `amps` (`len`) into `dst` (`len / d`).
pub(crate) fn measure_homodyne_and_drop<R: Rng + ?Sized>(
    amps: &mut [C64],
    dst: &mut [C64],
    layout: ModeLayout,
    rotation: HomodyneRotation<'_>,
    tables: &HomodyneTables<'_>,
    hs: &mut HomodyneScratch,
    rng: &mut R,
) -> f64 {
    let ModeLayout { d, stride } = layout;
    match rotation {
        HomodyneRotation::None => {}
        HomodyneRotation::Static(phases) => {
            apply_diagonal_1_slice(amps, d, stride, phases);
        }
        HomodyneRotation::Dynamic(phi) => {
            if phi != 0.0 {
                hs.rot_phases.clear();
                for n in 0..d {
                    hs.rot_phases.push(C64::from_polar(1.0, -phi * (n as f64)));
                }
                apply_diagonal_1_slice(amps, d, stride, &hs.rot_phases);
            }
        }
    }

    let block = stride * d;
    let n_outer = amps.len() / block;
    reduced_mode_rho_into(amps, d, stride, &mut hs.rho_m);

    let outcome =
        sample_homodyne_from_rho_with_grid(&hs.rho_m, d, tables.psi_grid, &mut hs.cdf, rng);

    hs.psi.resize(d, 0.0);
    hermite_fock_wavefunctions_with_tables(outcome, d, &mut hs.psi, tables.sqrt_t, tables.inv_sqrt);
    let out_len = n_outer * stride;
    let mut norm_sqr = 0.0;
    for outer in 0..n_outer {
        let base = outer * block;
        let dst_off = outer * stride;
        for inner in 0..stride {
            let mut acc = C64::new(0.0, 0.0);
            for (n, &w) in hs.psi.iter().enumerate() {
                acc += amps[base + n * stride + inner] * w;
            }
            dst[dst_off + inner] = acc;
            norm_sqr += acc.norm_sqr();
        }
    }
    if norm_sqr > 0.0 {
        let inv = 1.0 / norm_sqr.sqrt();
        for z in &mut dst[..out_len] {
            *z *= inv;
        }
    }
    outcome
}

/// Fused destructive heterodyne measurement + drop of the measured mode from
/// `src` (`len`) into `dst` (`len / d`).
pub(crate) fn measure_heterodyne_and_drop<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    d: usize,
    stride: usize,
    inv_sqrt: &[f64],
    hs: &mut HeterodyneScratch,
    rng: &mut R,
) -> (f64, f64) {
    let block = stride * d;
    let n_outer = src.len() / block;
    reduced_mode_rho_into(src, d, stride, &mut hs.rho_m);

    let alpha = sample_heterodyne_from_rho_with_scratch(
        &hs.rho_m,
        d,
        inv_sqrt,
        &mut hs.coh,
        &mut hs.cdf,
        rng,
    );

    coherent_amplitudes_into_with_inv_sqrt(alpha, &mut hs.coh, inv_sqrt);
    let out_len = n_outer * stride;
    let mut norm_sqr = 0.0;
    for outer in 0..n_outer {
        let base = outer * block;
        let dst_off = outer * stride;
        for inner in 0..stride {
            let mut acc = C64::new(0.0, 0.0);
            for (n, &cn) in hs.coh.iter().enumerate() {
                acc += cn.conj() * src[base + n * stride + inner];
            }
            dst[dst_off + inner] = acc;
            norm_sqr += acc.norm_sqr();
        }
    }
    if norm_sqr > 0.0 {
        let inv = 1.0 / norm_sqr.sqrt();
        for z in &mut dst[..out_len] {
            *z *= inv;
        }
    }
    (alpha.re, alpha.im)
}

/// Apply one Monte Carlo trajectory jump of a precomputed pure-loss channel
/// from `src` into `dst` (same length) in a single probability pass + one
/// fused scaled Kraus pass.
pub(crate) fn apply_loss_kraus_precompiled<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    layout: ModeLayout,
    kraus: &[Vec<f64>],
    scratch: KrausScratch<'_>,
    rng: &mut R,
) {
    let ModeLayout { d, stride } = layout;
    mode_photon_probs(src, d, stride, scratch.mode_probs);
    let probs = &mut scratch.probs[..d];
    for (l, diag) in kraus.iter().enumerate() {
        let mut p = 0.0;
        for (n, &w) in diag.iter().enumerate() {
            p += w * w * scratch.mode_probs[n + l];
        }
        probs[l] = p;
    }
    let chosen = sample_index(probs, rng);
    let inv = if probs[chosen] > 0.0 {
        1.0 / probs[chosen].sqrt()
    } else {
        0.0
    };
    apply_loss_kraus_vec(src, dst, d, stride, chosen, &kraus[chosen], inv);
}

/// Apply one Monte Carlo trajectory jump of a precomputed amplifier channel
/// from `src` into `dst` (same length) in a single probability pass + one
/// fused scaled Kraus pass.
pub(crate) fn apply_amp_kraus_precompiled<R: Rng + ?Sized>(
    src: &[C64],
    dst: &mut [C64],
    layout: ModeLayout,
    kraus: &[Vec<f64>],
    scratch: KrausScratch<'_>,
    rng: &mut R,
) {
    let ModeLayout { d, stride } = layout;
    mode_photon_probs(src, d, stride, scratch.mode_probs);
    let probs = &mut scratch.probs[..d];
    for (l, diag) in kraus.iter().enumerate() {
        let mut p = 0.0;
        for (n, &w) in diag.iter().enumerate() {
            p += w * w * scratch.mode_probs[n];
        }
        probs[l] = p;
    }
    let chosen = sample_index(probs, rng);
    let inv = if probs[chosen] > 0.0 {
        1.0 / probs[chosen].sqrt()
    } else {
        0.0
    };
    apply_amp_kraus_vec(src, dst, d, stride, chosen, &kraus[chosen], inv);
}
