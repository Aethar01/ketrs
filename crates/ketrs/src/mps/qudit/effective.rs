//! Effective Hamiltonians (`H_0`, `H_1`, `H_2`) and MPO environments for
//! mixed-dimension qudit MPS sweeps.
//!
//! All contractions are generic over [`QuditScalar`] (`f64` or `Complex64`),
//! giving an automatic real fast-path whenever both the MPS and MPO are real.
//! Two-site contractions use a 4-step factorised `L → W₁ → W₂ → R` scheme so
//! `d₁² d₂²` combined pair tables are never formed.

use super::SiteTensor;
use super::mpo::{QuditMpo, QuditMpoSite};
use super::scalar::QuditScalar;
use crate::statevector::krylov::LinearOperator;
use faer::{Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::cell::RefCell;

/// Left or right MPO environment: one `dim × dim` matrix per MPO bond index,
/// with rows on the bra bond and columns on the ket bond.
#[derive(Clone, Debug)]
pub(crate) struct Env<T> {
    pub(crate) blocks: Vec<Mat<T>>,
}

impl<T: QuditScalar> Env<T> {
    /// Boundary `1 × 1` identity environment.
    pub(crate) fn boundary() -> Self {
        Env {
            blocks: vec![Mat::from_fn(1, 1, |_, _| T::ONE)],
        }
    }

    pub(crate) fn dim(&self) -> usize {
        self.blocks[0].nrows()
    }
}

/// Thread-local scratch buffers reused across `Effective` matvecs.
#[derive(Default)]
pub(crate) struct Scratch<T> {
    t1: Vec<T>,
    t2: Vec<T>,
    t3: Vec<T>,
}

thread_local! {
    static SCRATCH_F64: RefCell<Scratch<f64>> = RefCell::default();
    static SCRATCH_C64: RefCell<Scratch<C64>> = RefCell::default();
}

pub(crate) trait HasScratch: QuditScalar {
    fn with_scratch<R>(f: impl FnOnce(&mut Scratch<Self>) -> R) -> R;
}

impl HasScratch for f64 {
    fn with_scratch<R>(f: impl FnOnce(&mut Scratch<Self>) -> R) -> R {
        SCRATCH_F64.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut tmp = Scratch::default();
                f(&mut tmp)
            }
        })
    }
}

impl HasScratch for C64 {
    fn with_scratch<R>(f: impl FnOnce(&mut Scratch<Self>) -> R) -> R {
        SCRATCH_C64.with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                f(&mut guard)
            } else {
                let mut tmp = Scratch::default();
                f(&mut tmp)
            }
        })
    }
}

/// Update left environment across site `i`: `L[i] → L[i+1]`.
pub(crate) fn update_left<T: QuditScalar>(
    env: &Env<T>,
    a: &SiteTensor<T>,
    w: &QuditMpoSite,
    mpo_is_real: bool,
) -> Env<T> {
    let (l, d, r) = (a.left, a.phys, a.right);
    let a_right = a.as_right_matrix();
    // x[alpha] = L_alpha * A_right, stored row-major as l × (d * r).
    let x: Vec<Vec<T>> = env
        .blocks
        .par_iter()
        .map(|e| {
            let mut buf = vec![T::ZERO; l * d * r];
            T::q_matmul_into(
                MatMut::from_row_major_slice_mut(&mut buf, l, d * r),
                e.as_ref(),
                a_right,
                Par::Seq,
            );
            buf
        })
        .collect();

    // Group active keys by right bond `b` so each `b` runs independently in parallel.
    let mut keys_by_b: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); w.right];
    for &(b, p_out, start, end) in &w.by_right.active {
        keys_by_b[b as usize].push((p_out as usize, start, end));
    }

    let a_left = a.as_left_matrix();
    let blocks: Vec<Mat<T>> = (0..w.right)
        .into_par_iter()
        .map(|b| {
            if keys_by_b[b].is_empty() {
                return Mat::zeros(r, r);
            }
            let mut y = vec![T::ZERO; l * d * r];
            for &(p_out, start, end) in &keys_by_b[b] {
                for idx in start..end {
                    let alpha = w.by_right.in_bond[idx] as usize;
                    let p_in = w.by_right.p_in[idx] as usize;
                    let coeff = w.by_right.coeff[idx];
                    let x_alpha = &x[alpha];
                    for l_row in 0..l {
                        let src = &x_alpha[(l_row * d + p_in) * r..][..r];
                        let dst = &mut y[(l_row * d + p_out) * r..][..r];
                        T::mpo_axpy_slice(dst, src, coeff, mpo_is_real);
                    }
                }
            }
            let y_mat = MatRef::from_row_major_slice(&y, l * d, r);
            T::q_matmul_adj_left_seq(a_left, y_mat)
        })
        .collect();
    Env { blocks }
}

/// Update right environment across site `i`: `R[i] → R[i-1]`.
pub(crate) fn update_right<T: QuditScalar>(
    env: &Env<T>,
    a: &SiteTensor<T>,
    w: &QuditMpoSite,
    mpo_is_real: bool,
) -> Env<T> {
    let (l, d, r) = (a.left, a.phys, a.right);
    let a_left = a.as_left_matrix();
    // x[beta] = A_left * R_beta^T, stored row-major as (l * d) × r.
    let x: Vec<Vec<T>> = env
        .blocks
        .par_iter()
        .map(|e| {
            let prod = T::q_matmul_trans_right_seq(a_left, e.as_ref());
            T::mat_to_row_major(prod.as_ref())
        })
        .collect();

    let mut keys_by_a: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); w.left];
    for &(alpha, p_out, start, end) in &w.by_left.active {
        keys_by_a[alpha as usize].push((p_out as usize, start, end));
    }

    let a_right = a.as_right_matrix();
    let blocks: Vec<Mat<T>> = (0..w.left)
        .into_par_iter()
        .map(|alpha| {
            if keys_by_a[alpha].is_empty() {
                return Mat::zeros(l, l);
            }
            let mut y = vec![T::ZERO; l * d * r];
            for &(p_out, start, end) in &keys_by_a[alpha] {
                for idx in start..end {
                    let beta = w.by_left.in_bond[idx] as usize;
                    let p_in = w.by_left.p_in[idx] as usize;
                    let coeff = w.by_left.coeff[idx];
                    let x_beta = &x[beta];
                    for l_row in 0..l {
                        let src = &x_beta[(l_row * d + p_in) * r..][..r];
                        let dst = &mut y[(l_row * d + p_out) * r..][..r];
                        T::mpo_axpy_slice(dst, src, coeff, mpo_is_real);
                    }
                }
            }
            let y_mat = MatRef::from_row_major_slice(&y, l, d * r);
            T::q_matmul_conj_left_trans_right_seq(a_right, y_mat)
        })
        .collect();
    Env { blocks }
}

/// Exact `<psi | H | psi>` by contracting `left_env` across the entire chain.
pub(crate) fn expectation_raw<T: QuditScalar>(sites: &[SiteTensor<T>], mpo: &QuditMpo) -> T {
    let mut env = Env::<T>::boundary();
    let is_real = mpo.is_real();
    for (a, w) in sites.iter().zip(&mpo.sites) {
        env = update_left(&env, a, w, is_real);
    }
    env.blocks[0][(0, 0)]
}

/// Build stacked interleaved left environment `(l * wL) × l` row-major, and
/// stacked transposed right environment `(wR * r) × r`.
fn stack_left<T: QuditScalar>(left: &Env<T>, l: usize) -> Vec<T> {
    let w = left.blocks.len();
    let mut stacked = Vec::with_capacity(l * w * l);
    for row in 0..l {
        for block in &left.blocks {
            for col in 0..l {
                stacked.push(block[(row, col)]);
            }
        }
    }
    stacked
}

fn stack_right_t<T: QuditScalar>(right: &Env<T>, r: usize) -> Mat<T> {
    let w = right.blocks.len();
    Mat::from_fn(w * r, r, |row, col| right.blocks[row / r][(col, row % r)])
}

/// 1-site effective Hamiltonian `H_1` acting on a site tensor of shape `(l, d, r)`.
pub(crate) struct EffectiveOneSite<'a, T> {
    left: Vec<T>,
    right: Mat<T>,
    w: &'a QuditMpoSite,
    mpo_is_real: bool,
    l: usize,
    r: usize,
    chunk_rows: usize,
}

impl<'a, T: HasScratch> EffectiveOneSite<'a, T> {
    pub(crate) fn new(
        left: &Env<T>,
        right: &Env<T>,
        w: &'a QuditMpoSite,
        mpo_is_real: bool,
        l: usize,
        r: usize,
    ) -> Self {
        let work_per_row = w.left.max(w.right) * w.phys * r;
        let chunk_rows = (65_536 / work_per_row.max(1)).clamp(1, 4);
        EffectiveOneSite {
            left: stack_left(left, l),
            right: stack_right_t(right, r),
            w,
            mpo_is_real,
            l,
            r,
            chunk_rows,
        }
    }

    fn apply_chunk(&self, first: usize, x: MatRef<'_, T>, out: &mut [T], scratch: &mut Scratch<T>) {
        let (d, r, wl, wr) = (self.w.phys, self.r, self.w.left, self.w.right);
        let m = out.len() / (d * r);
        let (y, z) = (&mut scratch.t1, &mut scratch.t2);

        y.resize(m * wl * d * r, T::ZERO);
        let left_slice = &self.left[first * wl * self.l..(first + m) * wl * self.l];
        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(y, m * wl, d * r),
            MatRef::from_row_major_slice(left_slice, m * wl, self.l),
            x,
            Par::Seq,
        );

        z.clear();
        z.resize(m * d * wr * r, T::ZERO);
        let table = &self.w.by_right;
        for row in 0..m {
            let y_row_base = row * wl * d * r;
            let z_row_base = row * d * wr * r;
            for &(b, p_out, start, end) in &table.active {
                let z_dst = &mut z[z_row_base + (p_out as usize * wr + b as usize) * r..][..r];
                for idx in start..end {
                    let a = table.in_bond[idx] as usize;
                    let p_in = table.p_in[idx] as usize;
                    let coeff = table.coeff[idx];
                    let y_src = &y[y_row_base + (a * d + p_in) * r..][..r];
                    T::mpo_axpy_slice(z_dst, y_src, coeff, self.mpo_is_real);
                }
            }
        }

        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(out, m * d, r),
            MatRef::from_row_major_slice(z, m * d, wr * r),
            self.right.as_ref(),
            Par::Seq,
        );
    }
}

impl<T: HasScratch> LinearOperator<T> for EffectiveOneSite<'_, T> {
    fn apply(&self, x: &[T], out: &mut [T]) {
        let phys_r = self.w.phys * self.r;
        let x_mat = MatRef::from_row_major_slice(x, self.l, phys_r);
        let chunk_elems = self.chunk_rows * phys_r;
        out.par_chunks_mut(chunk_elems)
            .enumerate()
            .for_each(|(k, out_chunk)| {
                T::with_scratch(|scratch| {
                    self.apply_chunk(k * self.chunk_rows, x_mat, out_chunk, scratch);
                });
            });
    }
}

/// 2-site effective Hamiltonian `H_2` acting on a two-site tensor `(l, d1, d2, r)`
/// via the 4-step factorised contraction `L → W₁ → W₂ → R`.
pub(crate) struct EffectiveTwoSite<'a, T> {
    left: Vec<T>,
    right: Mat<T>,
    w1: &'a QuditMpoSite,
    w2: &'a QuditMpoSite,
    mpo_is_real: bool,
    l: usize,
    r: usize,
    chunk_rows: usize,
}

impl<'a, T: HasScratch> EffectiveTwoSite<'a, T> {
    pub(crate) fn new(
        left: &Env<T>,
        right: &Env<T>,
        w1: &'a QuditMpoSite,
        w2: &'a QuditMpoSite,
        mpo_is_real: bool,
        l: usize,
        r: usize,
    ) -> Self {
        let w_max = w1.left.max(w1.right).max(w2.right);
        let work_per_row = w_max * w1.phys * w2.phys * r;
        let chunk_rows = (65_536 / work_per_row.max(1)).clamp(1, 4);
        EffectiveTwoSite {
            left: stack_left(left, l),
            right: stack_right_t(right, r),
            w1,
            w2,
            mpo_is_real,
            l,
            r,
            chunk_rows,
        }
    }

    fn apply_chunk(&self, first: usize, x: MatRef<'_, T>, out: &mut [T], scratch: &mut Scratch<T>) {
        let (d1, d2, r) = (self.w1.phys, self.w2.phys, self.r);
        let (wl, wm, wr) = (self.w1.left, self.w1.right, self.w2.right);
        let d2r = d2 * r;
        let phys = d1 * d2;
        let m = out.len() / (phys * r);

        // Step 1: t1[(row, a), (p1_in, p2_in, r')] = Σ_l' L_a[first+row, l'] x[l', ...]
        let t1 = &mut scratch.t1;
        t1.resize(m * wl * phys * r, T::ZERO);
        let left_slice = &self.left[first * wl * self.l..(first + m) * wl * self.l];
        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(t1, m * wl, phys * r),
            MatRef::from_row_major_slice(left_slice, m * wl, self.l),
            x,
            Par::Seq,
        );

        // Step 2: t2[(row, p1_out, b), (p2_in, r')] = Σ W1[a, b, p1_out, p1_in] t1[...]
        let t2 = &mut scratch.t2;
        t2.clear();
        t2.resize(m * d1 * wm * d2r, T::ZERO);
        let tab1 = &self.w1.by_right;
        for row in 0..m {
            let t1_base = row * wl * d1 * d2r;
            let t2_base = row * d1 * wm * d2r;
            for &(b, p1_out, start, end) in &tab1.active {
                let dst = &mut t2[t2_base + (p1_out as usize * wm + b as usize) * d2r..][..d2r];
                for idx in start..end {
                    let a = tab1.in_bond[idx] as usize;
                    let p1_in = tab1.p_in[idx] as usize;
                    let coeff = tab1.coeff[idx];
                    let src = &t1[t1_base + (a * d1 + p1_in) * d2r..][..d2r];
                    T::mpo_axpy_slice(dst, src, coeff, self.mpo_is_real);
                }
            }
        }

        // Step 3: t3[(row, p1_out, p2_out), (c, r')] = Σ W2[b, c, p2_out, p2_in] t2[...]
        let t3 = &mut scratch.t3;
        t3.clear();
        t3.resize(m * phys * wr * r, T::ZERO);
        let tab2 = &self.w2.by_right;
        for row in 0..m {
            for p1_out in 0..d1 {
                let t2_base = (row * d1 + p1_out) * wm * d2r;
                let t3_base = (row * d1 + p1_out) * d2 * wr * r;
                for &(c, p2_out, start, end) in &tab2.active {
                    let dst = &mut t3[t3_base + (p2_out as usize * wr + c as usize) * r..][..r];
                    for idx in start..end {
                        let b = tab2.in_bond[idx] as usize;
                        let p2_in = tab2.p_in[idx] as usize;
                        let coeff = tab2.coeff[idx];
                        let src = &t2[t2_base + (b * d2 + p2_in) * r..][..r];
                        T::mpo_axpy_slice(dst, src, coeff, self.mpo_is_real);
                    }
                }
            }
        }

        // Step 4: out[(row, p1_out, p2_out), r] = Σ_(c, r') t3[...] R_c[r, r']
        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(out, m * phys, r),
            MatRef::from_row_major_slice(t3, m * phys, wr * r),
            self.right.as_ref(),
            Par::Seq,
        );
    }
}

impl<T: HasScratch> LinearOperator<T> for EffectiveTwoSite<'_, T> {
    fn apply(&self, x: &[T], out: &mut [T]) {
        let phys_r = self.w1.phys * self.w2.phys * self.r;
        let x_mat = MatRef::from_row_major_slice(x, self.l, phys_r);
        let chunk_elems = self.chunk_rows * phys_r;
        out.par_chunks_mut(chunk_elems)
            .enumerate()
            .for_each(|(k, out_chunk)| {
                T::with_scratch(|scratch| {
                    self.apply_chunk(k * self.chunk_rows, x_mat, out_chunk, scratch);
                });
            });
    }
}

/// 0-site effective Hamiltonian `H_0` acting on a bond matrix `C` of shape `(l, r)`
/// for 1-site TDVP backward bond evolution: `(H_0 C) = Σ_a L_a C R_aᵀ`.
pub(crate) struct EffectiveZeroSite<T> {
    left: Vec<T>,
    right: Mat<T>,
    w: usize,
    l: usize,
    r: usize,
    chunk_rows: usize,
}

impl<T: HasScratch> EffectiveZeroSite<T> {
    pub(crate) fn new(left: &Env<T>, right: &Env<T>) -> Self {
        let w = left.blocks.len();
        debug_assert_eq!(w, right.blocks.len());
        let l = left.dim();
        let r = right.dim();
        let chunk_rows = (65_536 / (w * r).max(1)).clamp(1, 8);
        EffectiveZeroSite {
            left: stack_left(left, l),
            right: stack_right_t(right, r),
            w,
            l,
            r,
            chunk_rows,
        }
    }

    fn apply_chunk(&self, first: usize, x: MatRef<'_, T>, out: &mut [T], scratch: &mut Scratch<T>) {
        let (w, r) = (self.w, self.r);
        let m = out.len() / r;
        let y = &mut scratch.t1;
        y.resize(m * w * r, T::ZERO);
        let left_slice = &self.left[first * w * self.l..(first + m) * w * self.l];
        // y[row * w + a, r'] = Σ_l' L_a[first+row, l'] C[l', r']
        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(y, m * w, r),
            MatRef::from_row_major_slice(left_slice, m * w, self.l),
            x,
            Par::Seq,
        );
        // Reshaped as m × (w * r), y[row, a * r + r'] * R^T[a * r + r', r_out].
        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(out, m, r),
            MatRef::from_row_major_slice(y, m, w * r),
            self.right.as_ref(),
            Par::Seq,
        );
    }
}

impl<T: HasScratch> LinearOperator<T> for EffectiveZeroSite<T> {
    fn apply(&self, x: &[T], out: &mut [T]) {
        let x_mat = MatRef::from_row_major_slice(x, self.l, self.r);
        let chunk_elems = self.chunk_rows * self.r;
        out.par_chunks_mut(chunk_elems)
            .enumerate()
            .for_each(|(k, out_chunk)| {
                T::with_scratch(|scratch| {
                    self.apply_chunk(k * self.chunk_rows, x_mat, out_chunk, scratch);
                });
            });
    }
}
