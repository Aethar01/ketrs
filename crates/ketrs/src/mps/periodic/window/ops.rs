//! Local effective operators (`PackedOp`, `StackedPairOp`, `BatchedMpoOp`,
//! `StackedStringOp`, `LocalNormOp`, `LocalHamOp`) acting on gauge-conditioned
//! 1-site and 2-site tensors.

use super::{LocalScratch, PackedScratch, ensure_len, with_local_scratch, with_packed_scratch};
use crate::mps::dmrg::Env;
use crate::mps::mpo::{Local, Rows, op_entry};
use crate::mps::periodic::symmetric::PeriodicLayout;
use crate::mps::{ONE, ZERO};
use crate::statevector::krylov::LinearOperator;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rayon::prelude::*;

/// Wrapper applying a dense gauge-coordinate operator on compact symmetric
/// vectors (scattering in, applying, gathering out — guaranteeing zero charge
/// leakage in Krylov/Davidson recurrences!).
pub(in crate::mps::periodic) struct PackedOp<'a, O> {
    pub(super) inner: &'a O,
    pub(super) layout: Option<&'a PeriodicLayout>,
}

impl<O: LinearOperator<C64>> LinearOperator<C64> for PackedOp<'_, O> {
    fn apply(&self, x: &[C64], out: &mut [C64]) {
        match self.layout {
            None => self.inner.apply(x, out),
            Some(layout) => {
                // Note: LOCAL_SCRATCH is borrowed inside `self.inner.apply`, so
                // PACKED_SCRATCH is kept in a separate thread-local cell.
                let dense_len = layout.left.dim() * layout.phys * layout.right.dim();
                with_packed_scratch(|sc| {
                    ensure_len(&mut sc.dense_in, dense_len);
                    ensure_len(&mut sc.dense_out, dense_len);
                    let PackedScratch {
                        dense_in,
                        dense_out,
                    } = sc;
                    layout.scatter_into(x, &mut dense_in[..dense_len]);
                    self.inner
                        .apply(&dense_in[..dense_len], &mut dense_out[..dense_len]);
                    layout.gather_into(&dense_out[..dense_len], out);
                });
            }
        }
    }
}

/// Stacked two-GEMM operator `out += Σ_{m=0}^{k-1} L_m x R_m^T` (identity on
/// physical indices), replacing `k` individual matmuls with **two** BLAS-3 GEMMs!
pub(super) struct StackedPairOp {
    l: usize,
    r: usize,
    phys: usize,
    pub(super) k: usize,
    /// Row-major `(k * l) × l`: blocks `L_0, ..., L_{k-1}` stacked vertically.
    l_stack: Vec<C64>,
    /// Row-major `(k * r) × r`: blocks `R_0^T, ..., R_{k-1}^T` stacked vertically.
    r_stack: Vec<C64>,
}

impl StackedPairOp {
    pub(super) fn new(l: usize, r: usize, phys: usize, terms: &[(Mat<C64>, Mat<C64>)]) -> Self {
        let k = terms.len();
        let mut l_stack = Vec::with_capacity(k * l * l);
        let mut r_stack = Vec::with_capacity(k * r * r);
        for (lm, rm) in terms {
            for i in 0..l {
                for j in 0..l {
                    l_stack.push(lm[(i, j)]);
                }
            }
            for i in 0..r {
                for j in 0..r {
                    r_stack.push(rm[(j, i)]); // R_m^T[i, j] = R_m[j, i]
                }
            }
        }
        StackedPairOp {
            l,
            r,
            phys,
            k,
            l_stack,
            r_stack,
        }
    }

    pub(super) fn apply_add(&self, x: &[C64], out: &mut [C64]) {
        let (l, r, phys, k) = (self.l, self.r, self.phys, self.k);
        if k == 0 || l == 0 || r == 0 {
            return;
        }
        let y_len = k * l * phys * r;
        let kr = k * r;
        let pr = phys * r;
        let par = if k * l * l * pr >= 1 << 26 {
            faer::get_global_parallelism()
        } else {
            Par::Seq
        };
        with_local_scratch(|sc| {
            ensure_len(&mut sc.y, y_len);
            ensure_len(&mut sc.z, y_len);
            let LocalScratch { y, z } = sc;
            // Step 1: Y[(m, i), (p, j)] = Σ_a L_m[i, a] X[a, (p, j)] -> (k * l) × (phys * r)
            faer_matmul(
                MatMut::from_row_major_slice_mut(&mut y[..y_len], k * l, pr),
                Accum::Replace,
                MatRef::from_row_major_slice(&self.l_stack, k * l, l),
                MatRef::from_row_major_slice(x, l, pr),
                ONE,
                par,
            );
            // Permute Y(m, i, p, j) -> Z(i, p, m, j) of shape (l * phys) × (k * r).
            for m in 0..k {
                let m_off = m * l * pr;
                let dst_m = m * r;
                for i in 0..l {
                    for p in 0..phys {
                        let src = &y[m_off + i * pr + p * r..][..r];
                        let dst = &mut z[(i * phys + p) * kr + dst_m..][..r];
                        dst.copy_from_slice(src);
                    }
                }
            }
            // Step 2: out[(i, p), j'] += Σ_{m, j} Z[(i, p), (m, j)] R_m^T[j, j']
            faer_matmul(
                MatMut::from_row_major_slice_mut(out, l * phys, r),
                Accum::Add,
                MatRef::from_row_major_slice(&z[..y_len], l * phys, kr),
                MatRef::from_row_major_slice(&self.r_stack, kr, r),
                ONE,
                par,
            );
        });
    }

    #[cfg(feature = "gpu")]
    pub(super) fn gpu_spec(&self) -> crate::mps::periodic::gpu::GpuTermSpec<'_> {
        let mut rows = Vec::with_capacity(self.k * self.phys);
        for m in 0..self.k {
            for p in 0..self.phys {
                rows.push(vec![(m, p, ONE)]);
            }
        }
        crate::mps::periodic::gpu::GpuTermSpec {
            n_l: self.k,
            l_stack: std::borrow::Cow::Borrowed(&self.l_stack),
            n_r: self.k,
            r_stack: std::borrow::Cow::Borrowed(&self.r_stack),
            rows,
        }
    }
}

/// One cache-sized tile of `ck ≤ MPO_MODE_TILE` PWE boundary modes inside
/// [`BatchedMpoOp`], storing only non-zero left/right channel blocks and a
/// pre-flattened instruction list so block-sparse symmetric MPOs skip empty
/// charge channels with zero branching in the hot matvec loop.
struct MpoModeChunk {
    /// Compact active `(m_rel, a)` left blocks stacked row-major: `(n_l * l) × l`.
    l_stack: Vec<C64>,
    n_l: usize,
    /// Compact active `(m_rel, c)` right blocks stacked row-major: `(n_r * r) × r`.
    r_stack: Vec<C64>,
    n_r: usize,
    /// Pre-flattened non-zero mix instructions `(sl, p_in, sr, p_out, coeff)`.
    mix: Vec<(usize, usize, usize, usize, C64)>,
}

const MPO_MODE_TILE: usize = 8;

/// Batched MPO effective operator over all `k` PWE boundary modes, tiled into
/// cache-resident chunks of `≤ 8` modes that run in parallel across cores with
/// automatic skipping of all-zero `(mode, channel)` blocks.
pub(super) struct BatchedMpoOp {
    l: usize,
    r: usize,
    phys: usize,
    k: usize,
    lb: usize,
    chunks: Vec<MpoModeChunk>,
}

pub(super) fn mat_is_nonzero(m: &Mat<C64>) -> bool {
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            if m[(i, j)] != ZERO {
                return true;
            }
        }
    }
    false
}

impl BatchedMpoOp {
    pub(super) fn new(
        lefts: &[Env],
        rights: &[Env],
        rows: Rows,
        l: usize,
        r: usize,
        phys: usize,
    ) -> Self {
        let k = lefts.len();
        let lb = lefts[0].blocks.len();
        let rb = rights[0].blocks.len();
        let mut chunks = Vec::with_capacity(k.div_ceil(MPO_MODE_TILE));
        for start in (0..k).step_by(MPO_MODE_TILE) {
            let end = (start + MPO_MODE_TILE).min(k);
            let ck = end - start;
            let mut l_slot = vec![None; ck * lb];
            let mut l_stack = Vec::new();
            let mut n_l = 0;
            for (mr, env) in lefts[start..end].iter().enumerate() {
                for (a, blk) in env.blocks.iter().enumerate() {
                    if mat_is_nonzero(blk) {
                        l_slot[mr * lb + a] = Some(n_l);
                        n_l += 1;
                        for i in 0..l {
                            for j in 0..l {
                                l_stack.push(blk[(i, j)]);
                            }
                        }
                    }
                }
            }
            let mut r_slot = vec![None; ck * rb];
            let mut r_stack = Vec::new();
            let mut n_r = 0;
            for (mr, env) in rights[start..end].iter().enumerate() {
                for (c, blk) in env.blocks.iter().enumerate() {
                    if mat_is_nonzero(blk) {
                        r_slot[mr * rb + c] = Some(n_r);
                        n_r += 1;
                        for i in 0..r {
                            for j in 0..r {
                                r_stack.push(blk[(j, i)]); // R^T
                            }
                        }
                    }
                }
            }
            if n_l > 0 && n_r > 0 {
                let mut mix = Vec::new();
                for mr in 0..ck {
                    let l_base = mr * lb;
                    let r_base = mr * rb;
                    for (key, terms) in rows.iter().enumerate() {
                        if terms.is_empty() {
                            continue;
                        }
                        let (c, p_out) = (key / phys, key % phys);
                        let Some(sr) = r_slot[r_base + c] else {
                            continue;
                        };
                        for &(a, p_in, f) in terms {
                            let Some(sl) = l_slot[l_base + a] else {
                                continue;
                            };
                            mix.push((sl, p_in, sr, p_out, f));
                        }
                    }
                }
                if !mix.is_empty() {
                    chunks.push(MpoModeChunk {
                        l_stack,
                        n_l,
                        r_stack,
                        n_r,
                        mix,
                    });
                }
            }
        }
        BatchedMpoOp {
            l,
            r,
            phys,
            k,
            lb,
            chunks,
        }
    }

    fn apply_chunk(&self, ch: &MpoModeChunk, x: &[C64], out: &mut [C64]) {
        let (l, r, phys) = (self.l, self.r, self.phys);
        let pr = phys * r;
        let y_len = ch.n_l * l * pr;
        let nr_r = ch.n_r * r;
        let z_len = l * phys * nr_r;
        let neg_one = C64::new(-1.0, 0.0);
        with_local_scratch(|sc| {
            ensure_len(&mut sc.y, y_len);
            ensure_len(&mut sc.z, z_len);
            let LocalScratch { y, z } = sc;
            // Step 1: Y[(slot_l, i), (p', j)] = Σ_u L_slot[i, u] X[u, (p', j)]
            faer_matmul(
                MatMut::from_row_major_slice_mut(&mut y[..y_len], ch.n_l * l, pr),
                Accum::Replace,
                MatRef::from_row_major_slice(&ch.l_stack, ch.n_l * l, l),
                MatRef::from_row_major_slice(x, l, pr),
                ONE,
                Par::Seq,
            );
            // Step 2: Z[(i, p_out), (slot_r, j)] = Σ W[a, c](p_out, p_in) Y[(slot_l, i), (p_in, j)]
            let z_slice = &mut z[..z_len];
            z_slice.fill(ZERO);
            let y_slice = &y[..y_len];
            for &(sl, p_in, sr, p_out, f) in &ch.mix {
                let y_a_off = sl * l * pr + p_in * r;
                let z_col = sr * r;
                if f == ONE {
                    for i in 0..l {
                        let y_src = &y_slice[y_a_off + i * pr..][..r];
                        let z_dst = &mut z_slice[(i * phys + p_out) * nr_r + z_col..][..r];
                        for (zv, &yv) in z_dst.iter_mut().zip(y_src) {
                            *zv += yv;
                        }
                    }
                } else if f == neg_one {
                    for i in 0..l {
                        let y_src = &y_slice[y_a_off + i * pr..][..r];
                        let z_dst = &mut z_slice[(i * phys + p_out) * nr_r + z_col..][..r];
                        for (zv, &yv) in z_dst.iter_mut().zip(y_src) {
                            *zv -= yv;
                        }
                    }
                } else {
                    for i in 0..l {
                        let y_src = &y_slice[y_a_off + i * pr..][..r];
                        let z_dst = &mut z_slice[(i * phys + p_out) * nr_r + z_col..][..r];
                        for (zv, &yv) in z_dst.iter_mut().zip(y_src) {
                            *zv += f * yv;
                        }
                    }
                }
            }
            // Step 3: out[(i, p_out), j'] += Σ_{slot_r, j} Z[(i, p_out), (slot_r, j)] R_slot^T[j, j']
            faer_matmul(
                MatMut::from_row_major_slice_mut(out, l * phys, r),
                Accum::Add,
                MatRef::from_row_major_slice(z_slice, l * phys, nr_r),
                MatRef::from_row_major_slice(&ch.r_stack, nr_r, r),
                ONE,
                Par::Seq,
            );
        });
    }

    pub(super) fn apply_add(&self, x: &[C64], out: &mut [C64]) {
        let (l, r, phys) = (self.l, self.r, self.phys);
        if self.chunks.is_empty() || l == 0 || r == 0 {
            return;
        }
        let work = self.k * self.lb * l * l * phys * r;
        if self.chunks.len() >= 2 && work >= 1 << 22 {
            let partials: Vec<Vec<C64>> = self
                .chunks
                .par_iter()
                .map(|ch| {
                    let mut local = vec![ZERO; l * phys * r];
                    self.apply_chunk(ch, x, &mut local);
                    local
                })
                .collect();
            for p in partials {
                for (o, &v) in out.iter_mut().zip(&p) {
                    *o += v;
                }
            }
        } else {
            for ch in &self.chunks {
                self.apply_chunk(ch, x, out);
            }
        }
    }

    /// Merge all CPU cache-tiled mode chunks into one GPU operator term so the
    /// GPU executes 3 large passes instead of `3 * chunks` sequential ones.
    #[cfg(feature = "gpu")]
    pub(super) fn gpu_spec(&self) -> Option<crate::mps::periodic::gpu::GpuTermSpec<'_>> {
        if self.chunks.is_empty() {
            return None;
        }
        if self.chunks.len() == 1 {
            let ch = &self.chunks[0];
            if ch.n_l == 0 || ch.n_r == 0 {
                return None;
            }
            let mut rows: Vec<Vec<(usize, usize, C64)>> = vec![Vec::new(); ch.n_r * self.phys];
            for &(sl, p_in, sr, p_out, f) in &ch.mix {
                rows[sr * self.phys + p_out].push((sl, p_in, f));
            }
            return Some(crate::mps::periodic::gpu::GpuTermSpec {
                n_l: ch.n_l,
                l_stack: std::borrow::Cow::Borrowed(&ch.l_stack),
                n_r: ch.n_r,
                r_stack: std::borrow::Cow::Borrowed(&ch.r_stack),
                rows,
            });
        }
        let total_n_l: usize = self.chunks.iter().map(|ch| ch.n_l).sum();
        let total_n_r: usize = self.chunks.iter().map(|ch| ch.n_r).sum();
        if total_n_l == 0 || total_n_r == 0 {
            return None;
        }
        let mut l_stack = Vec::with_capacity(total_n_l * self.l * self.l);
        let mut r_stack = Vec::with_capacity(total_n_r * self.r * self.r);
        let mut rows: Vec<Vec<(usize, usize, C64)>> = vec![Vec::new(); total_n_r * self.phys];
        let mut l_off = 0usize;
        let mut r_off = 0usize;
        for ch in &self.chunks {
            l_stack.extend_from_slice(&ch.l_stack);
            r_stack.extend_from_slice(&ch.r_stack);
            for &(sl, p_in, sr, p_out, f) in &ch.mix {
                rows[(r_off + sr) * self.phys + p_out].push((l_off + sl, p_in, f));
            }
            l_off += ch.n_l;
            r_off += ch.n_r;
        }
        Some(crate::mps::periodic::gpu::GpuTermSpec {
            n_l: total_n_l,
            l_stack: std::borrow::Cow::Owned(l_stack),
            n_r: total_n_r,
            r_stack: std::borrow::Cow::Owned(r_stack),
            rows,
        })
    }
}

/// Local effective metric operator `Ñ x = Σ_μ L̃_μ x R̃_μ^T`.
pub(in crate::mps::periodic) struct LocalNormOp {
    pub(super) stacked: StackedPairOp,
    #[cfg(feature = "gpu")]
    pub(super) gpu: Option<crate::mps::periodic::gpu::GpuLocalOp>,
}

impl LinearOperator<C64> for LocalNormOp {
    fn apply(&self, x: &[C64], out: &mut [C64]) {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu
            && gpu.try_apply(x, out)
        {
            return;
        }
        out.fill(ZERO);
        self.stacked.apply_add(x, out);
    }
}

/// Batched two-GEMM operator `out += Σ_{m=0}^{k-1} (L_m ⊗ O_ops ⊗ R_m^T) x`
/// for a group of crossing terms sharing the same 1-site or 2-site `Local` ops.
pub(super) struct StackedStringOp {
    l: usize,
    r: usize,
    phys: usize,
    pub(super) k: usize,
    /// Map `p_out -> Some((p_in, coeff))` for the 1-site or 2-site local string.
    phys_map: Vec<Option<(usize, C64)>>,
    l_stack: Vec<C64>,
    r_stack: Vec<C64>,
}

impl StackedStringOp {
    pub(super) fn new(
        l: usize,
        r: usize,
        phys: usize,
        ops: Vec<Local>,
        terms: &[(Mat<C64>, Mat<C64>)],
    ) -> Self {
        let mut phys_map = vec![None; phys];
        if ops.len() == 1 {
            for (p_out, slot) in phys_map.iter_mut().enumerate().take(2) {
                *slot = op_entry(ops[0], p_out);
            }
        } else {
            debug_assert_eq!(ops.len(), 2);
            for p1_out in 0..2 {
                let Some((p1_in, f1)) = op_entry(ops[0], p1_out) else {
                    continue;
                };
                for p2_out in 0..2 {
                    let Some((p2_in, f2)) = op_entry(ops[1], p2_out) else {
                        continue;
                    };
                    phys_map[p1_out * 2 + p2_out] = Some((p1_in * 2 + p2_in, f1 * f2));
                }
            }
        }
        let k = terms.len();
        let mut l_stack = Vec::with_capacity(k * l * l);
        let mut r_stack = Vec::with_capacity(k * r * r);
        for (lm, rm) in terms {
            for i in 0..l {
                for j in 0..l {
                    l_stack.push(lm[(i, j)]);
                }
            }
            for i in 0..r {
                for j in 0..r {
                    r_stack.push(rm[(j, i)]);
                }
            }
        }
        StackedStringOp {
            l,
            r,
            phys,
            k,
            phys_map,
            l_stack,
            r_stack,
        }
    }

    pub(super) fn apply_add(&self, x: &[C64], out: &mut [C64]) {
        let (l, r, phys, k) = (self.l, self.r, self.phys, self.k);
        if k == 0 || l == 0 || r == 0 {
            return;
        }
        let y_len = k * l * phys * r;
        let kr = k * r;
        let pr = phys * r;
        let par = if k * l * l * pr >= 1 << 26 {
            faer::get_global_parallelism()
        } else {
            Par::Seq
        };
        with_local_scratch(|sc| {
            ensure_len(&mut sc.y, y_len);
            ensure_len(&mut sc.z, y_len);
            let LocalScratch { y, z } = sc;
            faer_matmul(
                MatMut::from_row_major_slice_mut(&mut y[..y_len], k * l, pr),
                Accum::Replace,
                MatRef::from_row_major_slice(&self.l_stack, k * l, l),
                MatRef::from_row_major_slice(x, l, pr),
                ONE,
                par,
            );
            let z_slice = &mut z[..y_len];
            z_slice.fill(ZERO);
            for (p_out, entry) in self.phys_map.iter().enumerate() {
                let Some((p_in, f)) = *entry else { continue };
                for m in 0..k {
                    let m_off = m * l * pr + p_in * r;
                    let dst_m = m * r;
                    for i in 0..l {
                        let src = &y[m_off + i * pr..][..r];
                        let dst = &mut z_slice[(i * phys + p_out) * kr + dst_m..][..r];
                        if f == ONE {
                            dst.copy_from_slice(src);
                        } else {
                            for (d, &s) in dst.iter_mut().zip(src) {
                                *d = f * s;
                            }
                        }
                    }
                }
            }
            faer_matmul(
                MatMut::from_row_major_slice_mut(out, l * phys, r),
                Accum::Add,
                MatRef::from_row_major_slice(z_slice, l * phys, kr),
                MatRef::from_row_major_slice(&self.r_stack, kr, r),
                ONE,
                par,
            );
        });
    }

    #[cfg(feature = "gpu")]
    pub(super) fn gpu_spec(&self) -> crate::mps::periodic::gpu::GpuTermSpec<'_> {
        let mut rows = Vec::with_capacity(self.k * self.phys);
        for m in 0..self.k {
            for &entry in self.phys_map.iter().take(self.phys) {
                if let Some((p_in, f)) = entry {
                    rows.push(vec![(m, p_in, f)]);
                } else {
                    rows.push(Vec::new());
                }
            }
        }
        crate::mps::periodic::gpu::GpuTermSpec {
            n_l: self.k,
            l_stack: std::borrow::Cow::Borrowed(&self.l_stack),
            n_r: self.k,
            r_stack: std::borrow::Cow::Borrowed(&self.r_stack),
            rows,
        }
    }
}

/// Local effective Hamiltonian operator `H̃ = H̃_W + H̃_opp + H̃_cross`.
pub(in crate::mps::periodic) struct LocalHamOp {
    pub(super) l_eff: usize,
    pub(super) r_eff: usize,
    pub(super) mpo_ops: Vec<BatchedMpoOp>,
    pub(super) scalar_op: StackedPairOp,
    pub(super) string_ops: Vec<StackedStringOp>,
    #[cfg(feature = "gpu")]
    pub(super) gpu: Option<crate::mps::periodic::gpu::GpuLocalOp>,
}

impl LinearOperator<C64> for LocalHamOp {
    fn apply(&self, x: &[C64], out: &mut [C64]) {
        if self.l_eff == 0 || self.r_eff == 0 {
            out.fill(ZERO);
            return;
        }
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu
            && gpu.try_apply(x, out)
        {
            return;
        }
        out.fill(ZERO);
        for op in &self.mpo_ops {
            op.apply_add(x, out);
        }
        self.scalar_op.apply_add(x, out);
        for op in &self.string_ops {
            op.apply_add(x, out);
        }
    }
}
