//! Low-level mixed-radix qumode and conditional hybrid gate kernels.

use super::super::fock_ops::cached_quad_eigen;
use super::PAR_MIN_LEN;
use super::state::HybridState;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

/// Tile width along the inner stride for batched two-mode quadrature gates.
const QUAD_INNER_TILE: usize = 32;

/// Per-worker reusable scratch buffers for [`HybridState::apply_mode_quad_2`].
struct HybridQuadScratch {
    t_re: Vec<f64>,
    t_im: Vec<f64>,
    m1_re: Vec<f64>,
    m1_im: Vec<f64>,
    q_re: Vec<f64>,
    q_im: Vec<f64>,
}

impl HybridQuadScratch {
    fn new(tile_cap: usize, d: usize, big: usize) -> Self {
        HybridQuadScratch {
            t_re: vec![0.0; tile_cap * d * d],
            t_im: vec![0.0; tile_cap * d * d],
            m1_re: vec![0.0; tile_cap * d * big],
            m1_im: vec![0.0; tile_cap * d * big],
            q_re: vec![0.0; big * big],
            q_im: vec![0.0; big * big],
        }
    }
}

/// Immutable geometry and precomputed quadrature tables for
/// [`HybridState::apply_mode_quad_2`].
struct QuadTilePlan<'a> {
    d: usize,
    big: usize,
    sa: usize,
    sb: usize,
    s_lo: usize,
    n_mid: usize,
    is_cx: bool,
    vx: MatRef<'a, f64>,
    vx_t: MatRef<'a, f64>,
    phase_re: &'a [f64],
    phase_im: &'a [f64],
}

impl QuadTilePlan<'_> {
    /// Gather `tb` two-mode `d × d` blocks into `sc.t_re` / `sc.t_im`,
    /// applying the `(-i)^{nb}` quadrature-basis rotation for `CX`.
    fn gather_tile(
        &self,
        hi_chunk: &[C64],
        mid_off: usize,
        inner0: usize,
        tb: usize,
        sc: &mut HybridQuadScratch,
    ) {
        let d = self.d;
        for bt in 0..tb {
            let base = mid_off + inner0 + bt;
            let t_off = bt * d * d;
            for na in 0..d {
                let row = t_off + na * d;
                let base_na = base + na * self.sa;
                for nb in 0..d {
                    let z = hi_chunk[base_na + nb * self.sb];
                    let (re, im) = if self.is_cx {
                        match nb & 3 {
                            0 => (z.re, z.im),
                            1 => (z.im, -z.re),
                            2 => (-z.re, -z.im),
                            _ => (-z.im, z.re),
                        }
                    } else {
                        (z.re, z.im)
                    };
                    sc.t_re[row + nb] = re;
                    sc.t_im[row + nb] = im;
                }
            }
        }
    }

    /// Transform a gathered tile of `tb` two-mode blocks into the extended
    /// quadrature eigenbasis, apply the diagonal two-mode phase, and project
    /// back to the Fock basis.
    fn transform_tile(&self, tb: usize, sc: &mut HybridQuadScratch) {
        let d = self.d;
        let big = self.big;
        let slab = d * big;
        let rows_td = tb * d;

        // Step 1 (batched): `M1 = T * V_x`.
        matmul_real_right(
            &mut sc.m1_re[..rows_td * big],
            &mut sc.m1_im[..rows_td * big],
            &sc.t_re[..rows_td * d],
            &sc.t_im[..rows_td * d],
            rows_td,
            self.vx,
        );

        // Steps 2 & 3: `Q = V_x^T * M1_b`, multiply phase, `M1_b = V_x * Q`.
        for bt in 0..tb {
            let off = bt * slab;
            matmul_real_left(
                &mut sc.q_re,
                &mut sc.q_im,
                self.vx_t,
                &sc.m1_re[off..off + slab],
                &sc.m1_im[off..off + slab],
                big,
            );
            apply_quad_phase_pointwise(&mut sc.q_re, &mut sc.q_im, self.phase_re, self.phase_im);
            matmul_real_left(
                &mut sc.m1_re[off..off + slab],
                &mut sc.m1_im[off..off + slab],
                self.vx,
                &sc.q_re,
                &sc.q_im,
                big,
            );
        }

        // Step 4 (batched): `Out = M1 * V_x^T`.
        matmul_real_right(
            &mut sc.t_re[..rows_td * d],
            &mut sc.t_im[..rows_td * d],
            &sc.m1_re[..rows_td * big],
            &sc.m1_im[..rows_td * big],
            rows_td,
            self.vx_t,
        );
    }

    /// Scatter `tb` transformed `d × d` blocks from `sc.t_re` / `sc.t_im` back
    /// into `hi_chunk`, applying the inverse `i^{nb}` rotation for `CX`.
    fn scatter_tile(
        &self,
        hi_chunk: &mut [C64],
        mid_off: usize,
        inner0: usize,
        tb: usize,
        sc: &HybridQuadScratch,
    ) {
        let d = self.d;
        for bt in 0..tb {
            let base = mid_off + inner0 + bt;
            let t_off = bt * d * d;
            for na in 0..d {
                let row = t_off + na * d;
                let base_na = base + na * self.sa;
                for nb in 0..d {
                    let re = sc.t_re[row + nb];
                    let im = sc.t_im[row + nb];
                    hi_chunk[base_na + nb * self.sb] = if self.is_cx {
                        match nb & 3 {
                            0 => C64::new(re, im),
                            1 => C64::new(-im, re),
                            2 => C64::new(-re, -im),
                            _ => C64::new(im, -re),
                        }
                    } else {
                        C64::new(re, im)
                    };
                }
            }
        }
    }

    /// Apply the two-mode quadrature gate across one outer `hi_chunk`.
    fn apply_hi_chunk(&self, sc: &mut HybridQuadScratch, hi_chunk: &mut [C64]) {
        let lo_block = self.s_lo * self.d;
        for mid_i in 0..self.n_mid {
            let mid_off = mid_i * lo_block;
            for inner0 in (0..self.s_lo).step_by(QUAD_INNER_TILE) {
                let tb = (self.s_lo - inner0).min(QUAD_INNER_TILE);
                self.gather_tile(hi_chunk, mid_off, inner0, tb, sc);
                self.transform_tile(tb, sc);
                self.scatter_tile(hi_chunk, mid_off, inner0, tb, sc);
            }
        }
    }
}

/// Build the `big × big` quadrature-basis phase table `exp(i * sign * λ_a * λ_b)`.
fn build_quad_phase_table(evals: &[f64], sign: f64) -> (Vec<f64>, Vec<f64>) {
    let big = evals.len();
    let mut phase_re = vec![0.0f64; big * big];
    let mut phase_im = vec![0.0f64; big * big];
    for (ka, &ea) in evals.iter().enumerate() {
        let la = ea * sign;
        let row = ka * big;
        for (kb, &eb) in evals.iter().enumerate() {
            let (si, co) = (la * eb).sin_cos();
            phase_re[row + kb] = co;
            phase_im[row + kb] = si;
        }
    }
    (phase_re, phase_im)
}

/// Multiply complex buffer `(q_re, q_im)` pointwise by `(phase_re, phase_im)`.
#[inline]
fn apply_quad_phase_pointwise(
    q_re: &mut [f64],
    q_im: &mut [f64],
    phase_re: &[f64],
    phase_im: &[f64],
) {
    for (((ar, ai), &pr), &pi) in q_re
        .iter_mut()
        .zip(q_im.iter_mut())
        .zip(phase_re)
        .zip(phase_im)
    {
        let r = *ar;
        let i = *ai;
        *ar = r * pr - i * pi;
        *ai = r * pi + i * pr;
    }
}

/// Compute `(out_re, out_im) = (in_re, in_im) * rhs` for a real matrix `rhs`.
#[inline]
fn matmul_real_right(
    out_re: &mut [f64],
    out_im: &mut [f64],
    in_re: &[f64],
    in_im: &[f64],
    rows: usize,
    rhs: MatRef<'_, f64>,
) {
    let inner = rhs.nrows();
    let cols = rhs.ncols();
    faer_matmul(
        MatMut::from_row_major_slice_mut(out_re, rows, cols),
        Accum::Replace,
        MatRef::from_row_major_slice(in_re, rows, inner),
        rhs,
        1.0,
        Par::Seq,
    );
    faer_matmul(
        MatMut::from_row_major_slice_mut(out_im, rows, cols),
        Accum::Replace,
        MatRef::from_row_major_slice(in_im, rows, inner),
        rhs,
        1.0,
        Par::Seq,
    );
}

/// Compute `(out_re, out_im) = lhs * (in_re, in_im)` for a real matrix `lhs`.
#[inline]
fn matmul_real_left(
    out_re: &mut [f64],
    out_im: &mut [f64],
    lhs: MatRef<'_, f64>,
    in_re: &[f64],
    in_im: &[f64],
    cols: usize,
) {
    let rows = lhs.nrows();
    let inner = lhs.ncols();
    faer_matmul(
        MatMut::from_row_major_slice_mut(out_re, rows, cols),
        Accum::Replace,
        lhs,
        MatRef::from_row_major_slice(in_re, inner, cols),
        1.0,
        Par::Seq,
    );
    faer_matmul(
        MatMut::from_row_major_slice_mut(out_im, rows, cols),
        Accum::Replace,
        lhs,
        MatRef::from_row_major_slice(in_im, inner, cols),
        1.0,
        Par::Seq,
    );
}

impl HybridState {
    pub(super) fn apply_mode_diag(&mut self, mode: usize, phases: &[C64]) {
        let d = self.cutoff;
        let stride = self.mode_stride(mode);
        let block = stride * d;
        let kernel = |chunk: &mut [C64]| {
            for (n, &ph) in phases.iter().enumerate() {
                if ph != C64::new(1.0, 0.0) {
                    for z in &mut chunk[n * stride..(n + 1) * stride] {
                        *z *= ph;
                    }
                }
            }
        };
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps.par_chunks_exact_mut(block).for_each(kernel);
        } else {
            self.amps.chunks_exact_mut(block).for_each(kernel);
        }
    }

    pub(super) fn apply_conditional_diag(
        &mut self,
        qubit: usize,
        mode: usize,
        p0: &[C64],
        p1: &[C64],
    ) {
        let d = self.cutoff;
        let stride = self.mode_stride(mode);
        let block = stride * d;
        let q_bit = 1usize << qubit;
        let step = q_bit << 1;
        let one = C64::new(1.0, 0.0);
        let kernel = |chunk: &mut [C64]| {
            for n in 0..d {
                let ph0 = p0[n];
                let ph1 = p1[n];
                if ph0 == one && ph1 == one {
                    continue;
                }
                let slice = &mut chunk[n * stride..(n + 1) * stride];
                for j0 in (0..stride).step_by(step) {
                    if ph0 != one {
                        for z in &mut slice[j0..j0 + q_bit] {
                            *z *= ph0;
                        }
                    }
                    if ph1 != one {
                        for z in &mut slice[j0 + q_bit..j0 + step] {
                            *z *= ph1;
                        }
                    }
                }
            }
        };
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps.par_chunks_exact_mut(block).for_each(kernel);
        } else {
            self.amps.chunks_exact_mut(block).for_each(kernel);
        }
    }

    pub(super) fn apply_mode_dense_1(&mut self, mode: usize, u: &[C64]) {
        let d = self.cutoff;
        let stride = self.mode_stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        let u_mat = MatRef::from_row_major_slice(u, d, d);

        if n_outer == 1 {
            let mut out = vec![zero; block];
            let par = if block >= PAR_MIN_LEN {
                faer::get_global_parallelism()
            } else {
                Par::Seq
            };
            let in_m = MatRef::from_row_major_slice(&self.amps, d, stride);
            let out_m = MatMut::from_row_major_slice_mut(&mut out, d, stride);
            faer_matmul(out_m, Accum::Replace, u_mat, in_m, one, par);
            self.amps = out;
            return;
        }

        const STRIDE_TILE: usize = 256;
        let tile = stride.min(STRIDE_TILE);
        let apply_chunk = |buf: &mut Vec<C64>, chunk: &mut [C64]| {
            if stride <= STRIDE_TILE {
                {
                    let in_m = MatRef::from_row_major_slice(chunk, d, stride);
                    let out_m = MatMut::from_row_major_slice_mut(buf, d, stride);
                    faer_matmul(out_m, Accum::Replace, u_mat, in_m, one, Par::Seq);
                }
                chunk.copy_from_slice(buf);
            } else {
                for c0 in (0..stride).step_by(STRIDE_TILE) {
                    let cols = (stride - c0).min(STRIDE_TILE);
                    {
                        let in_m = MatRef::from_row_major_slice(chunk, d, stride).subcols(c0, cols);
                        let out_m = MatMut::from_row_major_slice_mut(&mut buf[..d * cols], d, cols);
                        faer_matmul(out_m, Accum::Replace, u_mat, in_m, one, Par::Seq);
                    }
                    for r in 0..d {
                        chunk[r * stride + c0..r * stride + c0 + cols]
                            .copy_from_slice(&buf[r * cols..(r + 1) * cols]);
                    }
                }
            }
        };

        if self.amps.len() >= PAR_MIN_LEN {
            self.amps
                .par_chunks_exact_mut(block)
                .for_each_init(|| vec![zero; d * tile], apply_chunk);
        } else {
            let mut buf = vec![zero; d * tile];
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_chunk(&mut buf, chunk);
            }
        }
    }

    pub(super) fn apply_mode_parity_1(&mut self, mode: usize, u_even: &[C64], u_odd: &[C64]) {
        let d = self.cutoff;
        let d_even = d.div_ceil(2);
        let d_odd = d / 2;
        let stride = self.mode_stride(mode);
        let block = stride * d;
        let n_outer = self.amps.len() / block;
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        let ue_mat = MatRef::from_row_major_slice(u_even, d_even, d_even);
        let uo_mat = MatRef::from_row_major_slice(u_odd, d_odd, d_odd);

        const STRIDE_TILE: usize = 256;
        let tile = stride.min(STRIDE_TILE);
        let apply_chunk = |buf: &mut Vec<C64>, chunk: &mut [C64]| {
            for c0 in (0..stride).step_by(STRIDE_TILE) {
                let cols = (stride - c0).min(STRIDE_TILE);
                {
                    let in_e =
                        MatRef::from_row_major_slice_with_stride(chunk, d_even, stride, 2 * stride)
                            .subcols(c0, cols);
                    let out_e =
                        MatMut::from_row_major_slice_mut(&mut buf[..d_even * cols], d_even, cols);
                    faer_matmul(out_e, Accum::Replace, ue_mat, in_e, one, Par::Seq);
                }
                for r in 0..d_even {
                    chunk[(2 * r) * stride + c0..(2 * r) * stride + c0 + cols]
                        .copy_from_slice(&buf[r * cols..(r + 1) * cols]);
                }
                if d_odd > 0 {
                    {
                        let in_o = MatRef::from_row_major_slice_with_stride(
                            &chunk[stride..],
                            d_odd,
                            stride,
                            2 * stride,
                        )
                        .subcols(c0, cols);
                        let out_o =
                            MatMut::from_row_major_slice_mut(&mut buf[..d_odd * cols], d_odd, cols);
                        faer_matmul(out_o, Accum::Replace, uo_mat, in_o, one, Par::Seq);
                    }
                    for r in 0..d_odd {
                        chunk[(2 * r + 1) * stride + c0..(2 * r + 1) * stride + c0 + cols]
                            .copy_from_slice(&buf[r * cols..(r + 1) * cols]);
                    }
                }
            }
        };

        if self.amps.len() >= PAR_MIN_LEN && n_outer >= 2 {
            self.amps
                .par_chunks_exact_mut(block)
                .for_each_init(|| vec![zero; d_even * tile], apply_chunk);
        } else {
            let mut buf = vec![zero; d_even * tile];
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_chunk(&mut buf, chunk);
            }
        }
    }

    pub(super) fn apply_conditional_dense_1(
        &mut self,
        qubit: usize,
        mode: usize,
        u0: &[C64],
        u1: &[C64],
    ) {
        let d = self.cutoff;
        let stride = self.mode_stride(mode);
        let block = stride * d;
        let q_bit = 1usize << qubit;
        let step = q_bit << 1;
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);

        if q_bit >= 8 {
            let u0_mat = MatRef::from_row_major_slice(u0, d, d);
            let u1_mat = MatRef::from_row_major_slice(u1, d, d);
            let apply_chunk = |buf: &mut Vec<C64>, chunk: &mut [C64]| {
                for j0 in (0..stride).step_by(step) {
                    {
                        let in0 = MatRef::from_row_major_slice_with_stride(
                            &chunk[j0..],
                            d,
                            q_bit,
                            stride,
                        );
                        let out0 = MatMut::from_row_major_slice_mut(buf, d, q_bit);
                        faer_matmul(out0, Accum::Replace, u0_mat, in0, one, Par::Seq);
                    }
                    for r in 0..d {
                        chunk[r * stride + j0..r * stride + j0 + q_bit]
                            .copy_from_slice(&buf[r * q_bit..(r + 1) * q_bit]);
                    }
                    {
                        let in1 = MatRef::from_row_major_slice_with_stride(
                            &chunk[j0 + q_bit..],
                            d,
                            q_bit,
                            stride,
                        );
                        let out1 = MatMut::from_row_major_slice_mut(buf, d, q_bit);
                        faer_matmul(out1, Accum::Replace, u1_mat, in1, one, Par::Seq);
                    }
                    for r in 0..d {
                        chunk[r * stride + j0 + q_bit..r * stride + j0 + step]
                            .copy_from_slice(&buf[r * q_bit..(r + 1) * q_bit]);
                    }
                }
            };
            if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / block >= 2 {
                self.amps
                    .par_chunks_exact_mut(block)
                    .for_each_init(|| vec![zero; d * q_bit], apply_chunk);
            } else {
                let mut buf = vec![zero; d * q_bit];
                for chunk in self.amps.chunks_exact_mut(block) {
                    apply_chunk(&mut buf, chunk);
                }
            }
            return;
        }

        let apply_chunk = |tmp: &mut Vec<C64>, chunk: &mut [C64]| {
            tmp.fill(zero);
            for out_n in 0..d {
                let dst = &mut tmp[out_n * stride..(out_n + 1) * stride];
                let r0 = &u0[out_n * d..(out_n + 1) * d];
                let r1 = &u1[out_n * d..(out_n + 1) * d];
                for in_n in 0..d {
                    let v0 = r0[in_n];
                    let v1 = r1[in_n];
                    if v0 == zero && v1 == zero {
                        continue;
                    }
                    let src = &chunk[in_n * stride..(in_n + 1) * stride];
                    for j0 in (0..stride).step_by(step) {
                        for k in 0..q_bit {
                            dst[j0 + k] += v0 * src[j0 + k];
                        }
                        for k in 0..q_bit {
                            dst[j0 + q_bit + k] += v1 * src[j0 + q_bit + k];
                        }
                    }
                }
            }
            chunk.copy_from_slice(tmp);
        };
        if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / block >= 2 {
            self.amps
                .par_chunks_exact_mut(block)
                .for_each_init(|| vec![zero; block], apply_chunk);
        } else {
            let mut tmp = vec![zero; block];
            for chunk in self.amps.chunks_exact_mut(block) {
                apply_chunk(&mut tmp, chunk);
            }
        }
    }

    /// Apply photon-sum-conserving `(s+1)×(s+1)` blocks on modes `(a, b)`,
    /// optionally conditioned on `qubit` (`blocks_q0` when `q=0`, `blocks_q1` when `q=1`).
    pub(super) fn apply_mode_sum_blocks(
        &mut self,
        a: usize,
        b: usize,
        blocks_q0: &[Vec<C64>],
        cond_q1: Option<(usize, &[Vec<C64>])>,
    ) {
        let d = self.cutoff;
        let sa = self.mode_stride(a);
        let sb = self.mode_stride(b);
        let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let hi_block = s_hi * d;
        let n_mid = s_hi / (s_lo * d);
        let max_s = 2 * (d - 1);
        let zero = C64::new(0.0, 0.0);

        let apply_one = |hi_chunk: &mut [C64],
                         base: usize,
                         blocks: &[Vec<C64>],
                         in_buf: &mut [C64],
                         out_buf: &mut [C64]| {
            for (s, blk) in blocks.iter().enumerate().take(max_s + 1) {
                let na_lo = s.saturating_sub(d - 1);
                let na_hi = s.min(d - 1);
                let dim_s = s + 1;
                let span = na_hi - na_lo + 1;
                for (k, dst) in in_buf.iter_mut().enumerate().take(span) {
                    let na = na_lo + k;
                    let nb = s - na;
                    *dst = hi_chunk[base + na * sa + nb * sb];
                }
                for (out_k, dst) in out_buf.iter_mut().enumerate().take(span) {
                    let out_a = na_lo + out_k;
                    let row = out_a * dim_s;
                    let mut acc = zero;
                    for (in_k, &v) in in_buf.iter().enumerate().take(span) {
                        acc += blk[row + (na_lo + in_k)] * v;
                    }
                    *dst = acc;
                }
                for (k, &v) in out_buf.iter().enumerate().take(span) {
                    let na = na_lo + k;
                    let nb = s - na;
                    hi_chunk[base + na * sa + nb * sb] = v;
                }
            }
        };

        let kernel =
            |(in_buf, out_buf): &mut (Vec<C64>, Vec<C64>), hi_chunk: &mut [C64]| match cond_q1 {
                None => {
                    for mid in 0..n_mid {
                        let mid_off = mid * (s_lo * d);
                        for inner in 0..s_lo {
                            apply_one(hi_chunk, mid_off + inner, blocks_q0, in_buf, out_buf);
                        }
                    }
                }
                Some((q, blocks_q1)) => {
                    let q_bit = 1usize << q;
                    let step = q_bit << 1;
                    for mid in 0..n_mid {
                        let mid_off = mid * (s_lo * d);
                        for j0 in (0..s_lo).step_by(step) {
                            for k in 0..q_bit {
                                apply_one(hi_chunk, mid_off + j0 + k, blocks_q0, in_buf, out_buf);
                            }
                            for k in 0..q_bit {
                                apply_one(
                                    hi_chunk,
                                    mid_off + j0 + q_bit + k,
                                    blocks_q1,
                                    in_buf,
                                    out_buf,
                                );
                            }
                        }
                    }
                }
            };
        if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / hi_block >= 2 {
            self.amps
                .par_chunks_exact_mut(hi_block)
                .for_each_init(|| (vec![zero; d], vec![zero; d]), kernel);
        } else {
            let mut scratch = (vec![zero; d], vec![zero; d]);
            for hi_chunk in self.amps.chunks_exact_mut(hi_block) {
                kernel(&mut scratch, hi_chunk);
            }
        }
    }

    pub(super) fn apply_mode_diff_blocks(&mut self, a: usize, b: usize, blocks: &[Vec<C64>]) {
        let d = self.cutoff;
        let sa = self.mode_stride(a);
        let sb = self.mode_stride(b);
        let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let hi_block = s_hi * d;
        let n_mid = s_hi / (s_lo * d);
        let zero = C64::new(0.0, 0.0);

        let kernel = |(in_buf, out_buf): &mut (Vec<C64>, Vec<C64>), hi_chunk: &mut [C64]| {
            for mid in 0..n_mid {
                let mid_off = mid * (s_lo * d);
                for inner in 0..s_lo {
                    let base = mid_off + inner;
                    for (b_idx, blk) in blocks.iter().enumerate() {
                        let diff = b_idx as isize - (d as isize - 1);
                        let len = d - diff.unsigned_abs();
                        let oa = diff.max(0) as usize;
                        let ob = (-diff).max(0) as usize;
                        for (k, dst) in in_buf.iter_mut().enumerate().take(len) {
                            *dst = hi_chunk[base + (k + oa) * sa + (k + ob) * sb];
                        }
                        for (out_k, dst) in out_buf.iter_mut().enumerate().take(len) {
                            let row = out_k * len;
                            let mut acc = zero;
                            for (in_k, &v) in in_buf.iter().enumerate().take(len) {
                                acc += blk[row + in_k] * v;
                            }
                            *dst = acc;
                        }
                        for (k, &v) in out_buf.iter().enumerate().take(len) {
                            hi_chunk[base + (k + oa) * sa + (k + ob) * sb] = v;
                        }
                    }
                }
            }
        };
        if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / hi_block >= 2 {
            self.amps
                .par_chunks_exact_mut(hi_block)
                .for_each_init(|| (vec![zero; d], vec![zero; d]), kernel);
        } else {
            let mut scratch = (vec![zero; d], vec![zero; d]);
            for hi_chunk in self.amps.chunks_exact_mut(hi_block) {
                kernel(&mut scratch, hi_chunk);
            }
        }
    }

    pub(super) fn apply_mode_quad_2(&mut self, a: usize, b: usize, s: f64, is_cx: bool) {
        let d = self.cutoff;
        let qe = cached_quad_eigen(d);
        let big = qe.big;
        let sign = if is_cx { -0.5 * s } else { 0.5 * s };
        let (phase_re, phase_im) = build_quad_phase_table(&qe.evals, sign);
        let vx = MatRef::from_row_major_slice(&qe.vx, d, big);

        let sa = self.mode_stride(a);
        let sb = self.mode_stride(b);
        let (s_lo, s_hi) = if sa < sb { (sa, sb) } else { (sb, sa) };
        let hi_block = s_hi * d;
        let tile_cap = s_lo.min(QUAD_INNER_TILE);

        let plan = QuadTilePlan {
            d,
            big,
            sa,
            sb,
            s_lo,
            n_mid: s_hi / (s_lo * d),
            is_cx,
            vx,
            vx_t: vx.transpose(),
            phase_re: &phase_re,
            phase_im: &phase_im,
        };

        if self.amps.len() >= PAR_MIN_LEN && self.amps.len() / hi_block >= 2 {
            self.amps.par_chunks_exact_mut(hi_block).for_each_init(
                || HybridQuadScratch::new(tile_cap, d, big),
                |sc, hi_chunk| plan.apply_hi_chunk(sc, hi_chunk),
            );
        } else {
            let mut sc = HybridQuadScratch::new(tile_cap, d, big);
            for hi_chunk in self.amps.chunks_exact_mut(hi_block) {
                plan.apply_hi_chunk(&mut sc, hi_chunk);
            }
        }
    }
}
