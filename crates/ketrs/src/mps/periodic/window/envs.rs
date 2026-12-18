//! Compressed window environments (`WindowEnvs`), batch environment updates,
//! local problem assembly, and DMRG perturbation blocks.

use super::local::LocalProblem;
use super::ops::{
    BatchedMpoOp, LocalHamOp, LocalNormOp, StackedPairOp, StackedStringOp, mat_is_nonzero,
};
use super::split::{OppFactor, WindowFactor, WindowHamiltonian};
use crate::mps::dmrg::{
    Env, left_perturbation, right_perturbation, update_left, update_left_seq, update_right,
    update_right_seq,
};
use crate::mps::linalg::{hermitian_evd, matmul, thin_qr, thin_svd};
use crate::mps::mpo::{Local, Mpo, MpoSite, op_entry, pair_keyed, right_keyed};
use crate::mps::periodic::symmetric::{PeriodicLayout, PeriodicSymmetry, block_metric_gauge};
use crate::mps::periodic::transfer::{
    CompressedTransfer, TransferCompression, batch_transfer_left, batch_transfer_right,
    compress_mpo_transfer, compress_string_transfer,
};
use crate::mps::{ONE, Tensor, ZERO};
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::BTreeMap;

pub(in crate::mps::periodic) struct WindowEnvs<'a> {
    pub(in crate::mps::periodic) win_sites: &'a [usize],
    /// True for small rings (`n <= 12`) where `N_bond` is structurally
    /// rank-deficient and direct bond-metric projection up to dim 256 is cheap.
    short_ring: bool,
    /// Relative truncation error `σ_{p} / σ_0` of the opposite-half norm
    /// transfer matrix (used to set the safe null-space cutoff for `Ñ`).
    pub(in crate::mps::periodic) norm_trunc_err: f64,
    /// Pure-norm environments: `norm_left[pos][mu]`, `norm_right[pos][mu]`.
    norm_left: Vec<Option<Vec<Mat<C64>>>>,
    norm_right: Vec<Option<Vec<Mat<C64>>>>,
    /// `H_W` MPO environments (using the same `p_0` boundary modes as norm).
    mpo_w: Option<&'a Mpo>,
    hw_left: Vec<Option<Vec<Env>>>,
    hw_right: Vec<Option<Vec<Env>>>,
    /// `H_opp` scalar-on-`W` environments (`p_H` modes).
    hopp_left: Vec<Option<Vec<Mat<C64>>>>,
    hopp_right: Vec<Option<Vec<Mat<C64>>>>,
    /// Crossing channel environments.
    cross: Vec<CrossEnvKind<'a>>,
    #[cfg(feature = "gpu")]
    gpu: Option<(
        std::sync::Arc<crate::gpu::GpuContext>,
        std::sync::Arc<std::sync::Mutex<crate::mps::periodic::gpu::GpuPeriodicScratch>>,
    )>,
}

enum CrossEnvKind<'a> {
    /// Single string on `W`: `left[pos][mode]` and `right[pos][mode]`.
    String {
        ops: &'a [Local],
        left: Vec<Option<Vec<Mat<C64>>>>,
        right: Vec<Option<Vec<Mat<C64>>>>,
    },
    /// Mini-MPO on `W`: `left[pos][mode]` and `right[pos][mode]` as `Env`.
    Mpo {
        mpo: &'a Mpo,
        left: Vec<Option<Vec<Env>>>,
        right: Vec<Option<Vec<Env>>>,
    },
}

fn update_env_left_batch(prev: &[Env], a: &Tensor, w_site: &MpoSite) -> Vec<Env> {
    if prev.len() <= 1 {
        prev.iter().map(|e| update_left(e, a, w_site)).collect()
    } else {
        prev.par_iter()
            .map(|e| update_left_seq(e, a, w_site))
            .collect()
    }
}

fn update_env_right_batch(prev: &[Env], a: &Tensor, w_site: &MpoSite) -> Vec<Env> {
    if prev.len() <= 1 {
        prev.iter().map(|e| update_right(e, a, w_site)).collect()
    } else {
        prev.par_iter()
            .map(|e| update_right_seq(e, a, w_site))
            .collect()
    }
}

impl<'a> WindowEnvs<'a> {
    /// Compress the complement `opp` once and initialize boundary environments
    /// at `left[0]` and `right[L - 1]`.
    pub(in crate::mps::periodic) fn new(
        tensors: &[Tensor],
        wh: &'a WindowHamiltonian,
        comp: TransferCompression,
        sym: Option<&PeriodicSymmetry>,
    ) -> Self {
        let l = wh.win_sites.len();
        let l_opp = wh.opp_sites.len();

        // 1. Compress identity transfer matrix across `opp` (for norm and H_W).
        let id_ops = vec![Local::I; l_opp];
        let seam_site = wh.win_sites[0];
        let norm_ct =
            compress_string_transfer(tensors, &wh.opp_sites, seam_site, &id_ops, ONE, comp, sym);
        let norm_trunc_err = norm_ct.trunc_err;

        let mut norm_left = vec![None; l];
        let mut norm_right = vec![None; l];
        norm_left[0] = Some(norm_ct.left.clone());
        norm_right[l - 1] = Some(norm_ct.right.clone());

        // 2. H_W MPO boundary environments.
        let mut hw_left = vec![None; l];
        let mut hw_right = vec![None; l];
        if wh.mpo_w.is_some() {
            hw_left[0] = Some(
                norm_ct
                    .left
                    .iter()
                    .map(|m| Env {
                        blocks: vec![m.clone()],
                    })
                    .collect(),
            );
            hw_right[l - 1] = Some(
                norm_ct
                    .right
                    .iter()
                    .map(|m| Env {
                        blocks: vec![m.clone()],
                    })
                    .collect(),
            );
        }

        // 3. Compress H_opp across `opp`.
        let mut hopp_left = vec![None; l];
        let mut hopp_right = vec![None; l];
        if let Some(mpo_opp) = &wh.mpo_opp {
            let ct = compress_mpo_transfer(tensors, &wh.opp_sites, mpo_opp, comp, sym);
            hopp_left[0] = Some(ct.left);
            hopp_right[l - 1] = Some(ct.right);
        } else {
            hopp_left[0] = Some(Vec::new());
            hopp_right[l - 1] = Some(Vec::new());
        }

        // 4. Compress crossing channels in parallel!
        let cross_cts: Vec<CompressedTransfer> = wh
            .cross
            .par_iter()
            .map(|ch| match &ch.opp {
                OppFactor::String(sc, ops) => {
                    compress_string_transfer(tensors, &wh.opp_sites, seam_site, ops, *sc, comp, sym)
                }
                OppFactor::Mpo(mpo) => {
                    compress_mpo_transfer(tensors, &wh.opp_sites, mpo, comp, sym)
                }
            })
            .collect();

        let mut cross = Vec::with_capacity(wh.cross.len());
        for (ch, ct) in wh.cross.iter().zip(cross_cts) {
            if ct.rank() == 0 {
                continue;
            }
            match &ch.win {
                WindowFactor::String(ops) => {
                    let mut left = vec![None; l];
                    let mut right = vec![None; l];
                    left[0] = Some(ct.left);
                    right[l - 1] = Some(ct.right);
                    cross.push(CrossEnvKind::String { ops, left, right });
                }
                WindowFactor::Mpo(mpo) => {
                    let mut left = vec![None; l];
                    let mut right = vec![None; l];
                    left[0] = Some(
                        ct.left
                            .into_iter()
                            .map(|m| Env { blocks: vec![m] })
                            .collect(),
                    );
                    right[l - 1] = Some(
                        ct.right
                            .into_iter()
                            .map(|m| Env { blocks: vec![m] })
                            .collect(),
                    );
                    cross.push(CrossEnvKind::Mpo { mpo, left, right });
                }
            }
        }

        WindowEnvs {
            win_sites: &wh.win_sites,
            short_ring: tensors.len() <= 12,
            norm_trunc_err,
            norm_left,
            norm_right,
            mpo_w: wh.mpo_w.as_ref(),
            hw_left,
            hw_right,
            hopp_left,
            hopp_right,
            cross,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Attach a Vulkan GPU context and shared sweep scratch buffers so local
    /// effective operators (`H̃`, `Ñ`) execute on the GPU.
    #[cfg(feature = "gpu")]
    pub(in crate::mps::periodic) fn with_gpu(
        mut self,
        ctx: &std::sync::Arc<crate::gpu::GpuContext>,
        scratch: &std::sync::Arc<std::sync::Mutex<crate::mps::periodic::gpu::GpuPeriodicScratch>>,
    ) -> Self {
        self.gpu = Some((ctx.clone(), scratch.clone()));
        self
    }

    /// Safe null-space cutoff accounting for PWE compression error of `Ñ`,
    /// capped at `0.5` so a random sweep-0 state under an explicit small
    /// `transfer_rank` always retains its leading physical modes while
    /// filtering out PWE-corrupted near-zero ghost modes.
    pub(in crate::mps::periodic) fn safe_null_tol(&self, base_tol: f64) -> f64 {
        (20.0 * self.norm_trunc_err).min(0.5).max(base_tol)
    }

    fn len(&self) -> usize {
        self.win_sites.len()
    }

    /// Update `left[pos + 1]` from `left[pos]` and `tensors[win_sites[pos]]`.
    pub(in crate::mps::periodic) fn update_left(&mut self, pos: usize, tensors: &[Tensor]) {
        let a = &tensors[self.win_sites[pos]];
        let prev = self.norm_left[pos].as_ref().expect("norm_left built");
        self.norm_left[pos + 1] = Some(batch_mats_right(prev, a, Local::I));
        if let Some(mpo) = &self.mpo_w {
            let prev = self.hw_left[pos].as_ref().expect("hw_left built");
            let w_site = &mpo.sites[pos];
            self.hw_left[pos + 1] = Some(update_env_left_batch(prev, a, w_site));
        }
        let prev_h = self.hopp_left[pos].as_ref().expect("hopp_left built");
        self.hopp_left[pos + 1] = Some(batch_mats_right(prev_h, a, Local::I));
        for ch in &mut self.cross {
            match ch {
                CrossEnvKind::String { ops, left, .. } => {
                    let op = ops[pos];
                    let prev = left[pos].as_ref().expect("cross left built");
                    left[pos + 1] = Some(batch_mats_right(prev, a, op));
                }
                CrossEnvKind::Mpo { mpo, left, .. } => {
                    let w_site = &mpo.sites[pos];
                    let prev = left[pos].as_ref().expect("cross mpo left built");
                    left[pos + 1] = Some(update_env_left_batch(prev, a, w_site));
                }
            }
        }
    }

    /// Update `right[pos]` from `right[pos + 1]` and `tensors[win_sites[pos + 1]]`.
    pub(in crate::mps::periodic) fn update_right(&mut self, pos: usize, tensors: &[Tensor]) {
        let a = &tensors[self.win_sites[pos + 1]];
        let prev = self.norm_right[pos + 1].as_ref().expect("norm_right built");
        self.norm_right[pos] = Some(batch_mats_left(prev, a, Local::I));
        if let Some(mpo) = &self.mpo_w {
            let prev = self.hw_right[pos + 1].as_ref().expect("hw_right built");
            let w_site = &mpo.sites[pos + 1];
            self.hw_right[pos] = Some(update_env_right_batch(prev, a, w_site));
        }
        let prev_h = self.hopp_right[pos + 1].as_ref().expect("hopp_right built");
        self.hopp_right[pos] = Some(batch_mats_left(prev_h, a, Local::I));
        for ch in &mut self.cross {
            match ch {
                CrossEnvKind::String { ops, right, .. } => {
                    let op = ops[pos + 1];
                    let prev = right[pos + 1].as_ref().expect("cross right built");
                    right[pos] = Some(batch_mats_left(prev, a, op));
                }
                CrossEnvKind::Mpo { mpo, right, .. } => {
                    let w_site = &mpo.sites[pos + 1];
                    let prev = right[pos + 1].as_ref().expect("cross mpo right built");
                    right[pos] = Some(update_env_right_batch(prev, a, w_site));
                }
            }
        }
    }

    /// Build all right environments `right[L - 2] ..= right[0]`.
    pub(in crate::mps::periodic) fn build_all_right(&mut self, tensors: &[Tensor]) {
        let l = self.len();
        for pos in (0..l - 1).rev() {
            self.update_right(pos, tensors);
        }
    }

    /// Build all left environments `left[1] ..= left[L - 1]`.
    pub(in crate::mps::periodic) fn build_all_left(&mut self, tensors: &[Tensor]) {
        let l = self.len();
        for pos in 0..l - 1 {
            self.update_left(pos, tensors);
        }
    }

    /// Partial-trace positive semidefinite metrics `(L̄, R̄)` for a local block
    /// spanning `left_pos ..= right_pos` inside `W`.
    fn metric_pair(&self, left_pos: usize, right_pos: usize) -> (Mat<C64>, Mat<C64>) {
        let ls = self.norm_left[left_pos].as_ref().expect("norm_left built");
        let rs = self.norm_right[right_pos]
            .as_ref()
            .expect("norm_right built");
        let d_l = ls.first().map_or(1, |m| m.nrows());
        let d_r = rs.first().map_or(1, |m| m.nrows());
        let mut l_bar = Mat::<C64>::zeros(d_l, d_l);
        let mut r_bar = Mat::<C64>::zeros(d_r, d_r);
        for (lm, rm) in ls.iter().zip(rs) {
            let tr_r: C64 = (0..d_r).map(|i| rm[(i, i)]).sum();
            let tr_l: C64 = (0..d_l).map(|i| lm[(i, i)]).sum();
            if tr_r != ZERO {
                l_bar += faer::Scale(tr_r) * lm;
            }
            if tr_l != ZERO {
                r_bar += faer::Scale(tr_l) * rm;
            }
        }
        // Check sign: if the overall trace is negative (overall sign flip of
        // singular vector pair), negate both.
        let tr_lbar: f64 = (0..d_l).map(|i| l_bar[(i, i)].re).sum();
        if tr_lbar < 0.0 {
            l_bar *= faer::Scale(C64::new(-1.0, 0.0));
        }
        let tr_rbar: f64 = (0..d_r).map(|i| r_bar[(i, i)].re).sum();
        if tr_rbar < 0.0 {
            r_bar *= faer::Scale(C64::new(-1.0, 0.0));
        }
        (l_bar, r_bar)
    }

    /// Build the gauge-conditioned local effective operators `(H̃, Ñ)` for two
    /// adjacent sites `(pos, pos + 1)` inside `W`.
    pub(in crate::mps::periodic) fn two_site_problem(
        &self,
        pos: usize,
        tensors: &[Tensor],
        sym: Option<&PeriodicSymmetry>,
        gauge_tol: f64,
    ) -> LocalProblem {
        let q1 = self.win_sites[pos];
        let q2 = self.win_sites[pos + 1];
        self.build_local_problem(pos, pos + 1, &[q1, q2], tensors, sym, gauge_tol)
    }

    /// Build the gauge-conditioned local effective operators `(H̃, Ñ)` for a
    /// single site `pos` inside `W`.
    pub(in crate::mps::periodic) fn one_site_problem(
        &self,
        pos: usize,
        tensors: &[Tensor],
        sym: Option<&PeriodicSymmetry>,
        gauge_tol: f64,
    ) -> LocalProblem {
        let q = self.win_sites[pos];
        self.build_local_problem(pos, pos, &[q], tensors, sym, gauge_tol)
    }

    fn build_local_problem(
        &self,
        left_pos: usize,
        right_pos: usize,
        sites: &[usize],
        tensors: &[Tensor],
        sym: Option<&PeriodicSymmetry>,
        gauge_tol: f64,
    ) -> LocalProblem {
        let l_full = tensors[sites[0]].left;
        let r_full = tensors[*sites.last().unwrap()].right;
        let (l_bar, r_bar) = self.metric_pair(left_pos, right_pos);
        let (mut g_l, mut g_l_inv, mut g_r, mut g_r_inv, layout, left_eff_sec, right_eff_sec) =
            match sym {
                Some(sym) => {
                    let left_sec = sym.left_bond(sites[0]);
                    let right_sec = sym.right_bond(*sites.last().unwrap());
                    let (gl, l_eff_sec, gl_inv) = block_metric_gauge(&l_bar, left_sec, gauge_tol);
                    let (gr, r_eff_sec, gr_inv) = block_metric_gauge(&r_bar, right_sec, gauge_tol);
                    let layout = if sites.len() == 2 {
                        PeriodicLayout::two_site(&l_eff_sec, &r_eff_sec, sym, sites[0], sites[1])
                    } else {
                        PeriodicLayout::one_site(&l_eff_sec, &r_eff_sec, sym, sites[0])
                    };
                    (
                        gl,
                        gl_inv,
                        gr,
                        gr_inv,
                        Some(layout),
                        Some(l_eff_sec),
                        Some(r_eff_sec),
                    )
                }
                None => {
                    let (gl, gl_inv) = dense_metric_gauge(&l_bar, gauge_tol);
                    let (gr, gr_inv) = dense_metric_gauge(&r_bar, gauge_tol);
                    (gl, gl_inv, gr, gr_inv, None, None, None)
                }
            };

        let l_eff = g_l.ncols();
        let r_eff = g_r.ncols();
        let phys = 1usize << sites.len();
        debug_assert_eq!(g_l.nrows(), l_full);
        debug_assert_eq!(g_r.nrows(), r_full);

        // 1. Transformed norm terms.
        let nl_raw = self.norm_left[left_pos].as_ref().unwrap();
        let nr_raw = self.norm_right[right_pos].as_ref().unwrap();
        let mut norm_terms: Vec<(Mat<C64>, Mat<C64>)> = nl_raw
            .iter()
            .zip(nr_raw)
            .map(|(lm, rm)| {
                (
                    matmul(g_l.adjoint(), matmul(lm.as_ref(), g_l.as_ref()).as_ref()),
                    matmul(g_r.adjoint(), matmul(rm.as_ref(), g_r.as_ref()).as_ref()),
                )
            })
            .collect();

        let n_is_identity = maybe_rescale_identity_norm(
            self.short_ring,
            &mut norm_terms,
            &mut g_l,
            &mut g_r,
            &mut g_l_inv,
            &mut g_r_inv,
        );

        let xform_l = |m: &Mat<C64>| -> Mat<C64> {
            if !mat_is_nonzero(m) {
                return Mat::zeros(l_eff, l_eff);
            }
            matmul(g_l.adjoint(), matmul(m.as_ref(), g_l.as_ref()).as_ref())
        };
        let xform_r = |m: &Mat<C64>| -> Mat<C64> {
            if !mat_is_nonzero(m) {
                return Mat::zeros(r_eff, r_eff);
            }
            matmul(g_r.adjoint(), matmul(m.as_ref(), g_r.as_ref()).as_ref())
        };
        let xform_env_l = |e: &Env| -> Env {
            Env {
                blocks: e.blocks.iter().map(&xform_l).collect(),
            }
        };
        let xform_env_r = |e: &Env| -> Env {
            Env {
                blocks: e.blocks.iter().map(&xform_r).collect(),
            }
        };

        // Exact diagonal of Ñ for Jacobi-preconditioned CG (O(p * l_eff * r_eff)).
        let n_diag = compute_n_diag(
            n_is_identity,
            l_eff,
            r_eff,
            phys,
            &norm_terms,
            layout.as_ref(),
        );

        // 2. Transformed H_W batched MPO operator.
        let mut mpo_ops: Vec<BatchedMpoOp> = Vec::new();
        if let Some(mpo) = &self.mpo_w {
            let hl = self.hw_left[left_pos].as_ref().unwrap();
            let hr = self.hw_right[right_pos].as_ref().unwrap();
            let tl: Vec<Env> = hl.iter().map(&xform_env_l).collect();
            let tr: Vec<Env> = hr.iter().map(&xform_env_r).collect();
            let rows = if sites.len() == 2 {
                pair_keyed(&mpo.sites[left_pos], &mpo.sites[right_pos])
            } else {
                right_keyed(&mpo.sites[left_pos])
            };
            if !tl.is_empty() {
                mpo_ops.push(BatchedMpoOp::new(&tl, &tr, rows, l_eff, r_eff, phys));
            }
        }

        // 3. Transformed H_opp scalar terms (act as identity on physical indices).
        let mut scalar_terms: Vec<(Mat<C64>, Mat<C64>)> = Vec::new();
        let hol = self.hopp_left[left_pos].as_ref().unwrap();
        let hor = self.hopp_right[right_pos].as_ref().unwrap();
        for (lm, rm) in hol.iter().zip(hor) {
            scalar_terms.push((xform_l(lm), xform_r(rm)));
        }

        // 4. Transformed crossing terms.
        let mut string_terms: Vec<(Mat<C64>, Mat<C64>, Vec<Local>)> = Vec::new();
        for ch in &self.cross {
            match ch {
                CrossEnvKind::String { ops, left, right } => {
                    let local_ops: Vec<Local> = if sites.len() == 2 {
                        vec![ops[left_pos], ops[right_pos]]
                    } else {
                        vec![ops[left_pos]]
                    };
                    let all_id = local_ops.iter().all(|&o| o == Local::I);
                    let ls = left[left_pos].as_ref().unwrap();
                    let rs = right[right_pos].as_ref().unwrap();
                    for (lm, rm) in ls.iter().zip(rs) {
                        let xl = xform_l(lm);
                        let xr = xform_r(rm);
                        if all_id {
                            scalar_terms.push((xl, xr));
                        } else {
                            string_terms.push((xl, xr, local_ops.clone()));
                        }
                    }
                }
                CrossEnvKind::Mpo { mpo, left, right } => {
                    let ls = left[left_pos].as_ref().unwrap();
                    let rs = right[right_pos].as_ref().unwrap();
                    let tl: Vec<Env> = ls.iter().map(&xform_env_l).collect();
                    let tr: Vec<Env> = rs.iter().map(&xform_env_r).collect();
                    let rows = if sites.len() == 2 {
                        pair_keyed(&mpo.sites[left_pos], &mpo.sites[right_pos])
                    } else {
                        right_keyed(&mpo.sites[left_pos])
                    };
                    if !tl.is_empty() {
                        mpo_ops.push(BatchedMpoOp::new(&tl, &tr, rows, l_eff, r_eff, phys));
                    }
                }
            }
        }

        // Compress redundant terms in `norm_terms` / `scalar_terms` only when
        // genuinely over-complete and inexpensive (`k <= 256` and matrix size small).
        let max_lr = (l_eff * l_eff).min(r_eff * r_eff);
        let norm_terms = if norm_terms.len() > max_lr && norm_terms.len() <= 256 && max_lr <= 256 {
            compress_lr_pairs(l_eff, r_eff, norm_terms, 1e-13)
        } else {
            norm_terms
        };
        let scalar_terms = if scalar_terms.len() > 8 && scalar_terms.len() <= 256 && max_lr <= 256 {
            compress_lr_pairs(l_eff, r_eff, scalar_terms, 1e-13)
        } else {
            scalar_terms
        };

        // Group identical non-trivial string_terms by their local ops, compress,
        // and pack each group into ONE batched two-GEMM `StackedStringOp`!
        type PairList = Vec<(Mat<C64>, Mat<C64>)>;
        let mut grouped_strings: BTreeMap<Vec<Local>, PairList> = BTreeMap::new();
        for (lm, rm, ops) in string_terms {
            grouped_strings.entry(ops).or_default().push((lm, rm));
        }
        let mut string_ops = Vec::with_capacity(grouped_strings.len());
        for (ops, pairs) in grouped_strings {
            let compressed = if pairs.len() > 8 && pairs.len() <= 256 && max_lr <= 256 {
                compress_lr_pairs(l_eff, r_eff, pairs, 1e-13)
            } else {
                pairs
            };
            if !compressed.is_empty() {
                string_ops.push(StackedStringOp::new(l_eff, r_eff, phys, ops, &compressed));
            }
        }

        let scalar_op = StackedPairOp::new(l_eff, r_eff, phys, &scalar_terms);
        let norm_stacked = StackedPairOp::new(l_eff, r_eff, phys, &norm_terms);

        #[cfg(feature = "gpu")]
        let (gpu_norm, gpu_ham) = self.build_gpu_local_ops(&GpuLocalOpsInput {
            l_eff,
            r_eff,
            phys,
            layout: layout.as_ref(),
            n_is_identity,
            norm_stacked: &norm_stacked,
            mpo_ops: &mpo_ops,
            scalar_op: &scalar_op,
            string_ops: &string_ops,
        });

        LocalProblem {
            l_full,
            r_full,
            l_eff,
            r_eff,
            phys,
            short_ring: self.short_ring,
            g_l,
            g_l_inv,
            g_r,
            g_r_inv,
            layout,
            left_eff_sec,
            right_eff_sec,
            n_is_identity,
            n_diag,
            norm_op: LocalNormOp {
                stacked: norm_stacked,
                #[cfg(feature = "gpu")]
                gpu: gpu_norm,
            },
            norm_terms,
            ham_op: LocalHamOp {
                l_eff,
                r_eff,
                mpo_ops,
                scalar_op,
                string_ops,
                #[cfg(feature = "gpu")]
                gpu: gpu_ham,
            },
        }
    }

    #[cfg(feature = "gpu")]
    fn build_gpu_local_ops(
        &self,
        input: &GpuLocalOpsInput<'_>,
    ) -> (
        Option<crate::mps::periodic::gpu::GpuLocalOp>,
        Option<crate::mps::periodic::gpu::GpuLocalOp>,
    ) {
        let GpuLocalOpsInput {
            l_eff,
            r_eff,
            phys,
            layout,
            n_is_identity,
            norm_stacked,
            mpo_ops,
            scalar_op,
            string_ops,
        } = *input;
        use crate::mps::periodic::gpu;
        let Some((ctx, scratch)) = &self.gpu else {
            return (None, None);
        };
        let solver_dim = layout.map_or(l_eff * phys * r_eff, |lay| lay.len);
        if solver_dim < gpu::GPU_MIN_DIM {
            return (None, None);
        }
        let gn = if n_is_identity || norm_stacked.k == 0 {
            None
        } else {
            let norm_spec = norm_stacked.gpu_spec();
            if gpu::specs_flops(l_eff, r_eff, phys, std::slice::from_ref(&norm_spec))
                >= gpu::GPU_MIN_FLOPS
            {
                gpu::GpuLocalOp::new(
                    ctx,
                    scratch,
                    gpu::OpSlot::Norm,
                    l_eff,
                    r_eff,
                    phys,
                    std::slice::from_ref(&norm_spec),
                )
                .ok()
                .flatten()
            } else {
                None
            }
        };

        let mut ham_specs: Vec<gpu::GpuTermSpec<'_>> = Vec::new();
        for op in mpo_ops {
            if let Some(spec) = op.gpu_spec() {
                ham_specs.push(spec);
            }
        }
        if scalar_op.k > 0 {
            ham_specs.push(scalar_op.gpu_spec());
        }
        for op in string_ops {
            if op.k > 0 {
                ham_specs.push(op.gpu_spec());
            }
        }
        let gh = if gpu::specs_flops(l_eff, r_eff, phys, &ham_specs) >= gpu::GPU_MIN_FLOPS {
            gpu::GpuLocalOp::new(
                ctx,
                scratch,
                gpu::OpSlot::Ham,
                l_eff,
                r_eff,
                phys,
                &ham_specs,
            )
            .ok()
            .flatten()
        } else {
            None
        };
        (gn, gh)
    }

    /// White's perturbation blocks for DMRG noise on bond `(pos, pos + 1)`
    /// inside `W`, built from the leading norm/H_W mode and crossing channels
    /// that continue across the split.
    pub(in crate::mps::periodic) fn perturbation_blocks(
        &self,
        pos: usize,
        theta_full: &[C64],
        l: usize,
        r: usize,
        absorb_right: bool,
    ) -> Vec<Mat<C64>> {
        let mut out = Vec::new();
        if let Some(mpo) = &self.mpo_w {
            if absorb_right {
                let envs = self.hw_left[pos].as_ref().unwrap();
                let w = &mpo.sites[pos];
                for env in envs.iter().take(4) {
                    out.extend(left_perturbation(env, w, theta_full, l, r));
                }
            } else {
                let envs = self.hw_right[pos + 1].as_ref().unwrap();
                let w = &mpo.sites[pos + 1];
                for env in envs.iter().take(4) {
                    out.extend(right_perturbation(env, w, theta_full, l, r));
                }
            }
        }
        // Also include crossing channels that act on `pos` (moving right) or `pos + 1` (moving left).
        for ch in &self.cross {
            match ch {
                CrossEnvKind::String { ops, left, right } => {
                    if absorb_right {
                        let op = ops[pos];
                        if op != Local::I {
                            for env in left[pos].as_ref().unwrap().iter().take(2) {
                                out.push(single_left_perturbation(env, op, theta_full, l, r));
                            }
                        }
                    } else {
                        let op = ops[pos + 1];
                        if op != Local::I {
                            for env in right[pos + 1].as_ref().unwrap().iter().take(2) {
                                out.push(single_right_perturbation(env, op, theta_full, l, r));
                            }
                        }
                    }
                }
                CrossEnvKind::Mpo { mpo, left, right } => {
                    if absorb_right {
                        let w = &mpo.sites[pos];
                        for env in left[pos].as_ref().unwrap().iter().take(2) {
                            out.extend(left_perturbation(env, w, theta_full, l, r));
                        }
                    } else {
                        let w = &mpo.sites[pos + 1];
                        for env in right[pos + 1].as_ref().unwrap().iter().take(2) {
                            out.extend(right_perturbation(env, w, theta_full, l, r));
                        }
                    }
                }
            }
        }
        out
    }
}

/// Inputs to [`WindowEnvs::build_gpu_local_ops`].
#[cfg(feature = "gpu")]
#[derive(Clone, Copy)]
struct GpuLocalOpsInput<'a> {
    l_eff: usize,
    r_eff: usize,
    phys: usize,
    layout: Option<&'a PeriodicLayout>,
    n_is_identity: bool,
    norm_stacked: &'a StackedPairOp,
    mpo_ops: &'a [BatchedMpoOp],
    scalar_op: &'a StackedPairOp,
    string_ops: &'a [StackedStringOp],
}

/// Check whether `Ñ` is proportional to identity (`p == 1` or negligible
/// subleading tail `< 1e-11`); if so on non-short rings, rescale `(G_L, G_R)`
/// by `prod^{-1/4}` so `Ñ == I` and the identity fast path triggers without
/// altering `p > 1` gauge conditioning.
fn maybe_rescale_identity_norm(
    short_ring: bool,
    norm_terms: &mut [(Mat<C64>, Mat<C64>)],
    g_l: &mut Mat<C64>,
    g_r: &mut Mat<C64>,
    g_l_inv: &mut Mat<C64>,
    g_r_inv: &mut Mat<C64>,
) -> bool {
    if g_l.ncols() == 0 || g_r.ncols() == 0 || norm_terms.is_empty() {
        return false;
    }
    let (lm0, rm0) = &norm_terms[0];
    let scale_l = lm0[(0, 0)];
    let scale_r = rm0[(0, 0)];
    let prod = scale_l * scale_r;
    let lead_is_id = prod.re > 0.0
        && prod.im.abs() <= 1e-11 * prod.re
        && is_scaled_identity(lm0, scale_l, 1e-11)
        && is_scaled_identity(rm0, scale_r, 1e-11);
    let tail_negligible = if !lead_is_id {
        false
    } else if norm_terms.len() == 1 {
        true
    } else {
        let tail_norm: f64 = norm_terms[1..]
            .iter()
            .map(|(lm, rm)| lm.as_ref().norm_l2() * rm.as_ref().norm_l2())
            .sum();
        tail_norm < 1e-11 * prod.re
    };
    if !short_ring && tail_negligible && (prod.re - 1.0).abs() > 1e-12 {
        let s = prod.re.powf(-0.25);
        let inv_s = s.recip();
        let s2 = s * s;
        *g_l *= faer::Scale(C64::new(s, 0.0));
        *g_r *= faer::Scale(C64::new(s, 0.0));
        *g_l_inv *= faer::Scale(C64::new(inv_s, 0.0));
        *g_r_inv *= faer::Scale(C64::new(inv_s, 0.0));
        for (lm, rm) in norm_terms {
            *lm *= faer::Scale(C64::new(s2, 0.0));
            *rm *= faer::Scale(C64::new(s2, 0.0));
        }
        true
    } else {
        norm_terms.len() == 1 && lead_is_id && (prod - ONE).norm() < 1e-11
    }
}

/// Exact diagonal of `Ñ` for Jacobi-preconditioned CG (`O(p * l_eff * r_eff)`).
fn compute_n_diag(
    n_is_identity: bool,
    l_eff: usize,
    r_eff: usize,
    phys: usize,
    norm_terms: &[(Mat<C64>, Mat<C64>)],
    layout: Option<&PeriodicLayout>,
) -> Vec<f64> {
    if n_is_identity || l_eff == 0 || r_eff == 0 {
        return Vec::new();
    }
    let mut diag_lr = vec![0.0f64; l_eff * r_eff];
    for (lm, rm) in norm_terms {
        for i in 0..l_eff {
            let lii = lm[(i, i)];
            let row = &mut diag_lr[i * r_eff..(i + 1) * r_eff];
            for j in 0..r_eff {
                row[j] += (lii * rm[(j, j)]).re;
            }
        }
    }
    match layout {
        None => {
            let mut out = vec![0.0f64; l_eff * phys * r_eff];
            for i in 0..l_eff {
                let src = &diag_lr[i * r_eff..(i + 1) * r_eff];
                for p in 0..phys {
                    out[(i * phys + p) * r_eff..][..r_eff].copy_from_slice(src);
                }
            }
            out
        }
        Some(lay) => {
            let mut out = vec![0.0f64; lay.len];
            for &(s, _ds, offset, width) in &lay.rows {
                let rs = lay.left.range(s);
                for p in 0..lay.phys {
                    let Some((_, col0, t)) = lay.cols[s * lay.phys + p] else {
                        continue;
                    };
                    let rt = lay.right.range(t);
                    for (a, li) in rs.clone().enumerate() {
                        let dst = &mut out[offset + a * width + col0..][..rt.len()];
                        dst.copy_from_slice(&diag_lr[li * r_eff + rt.start..][..rt.len()]);
                    }
                }
            }
            out
        }
    }
}

/// Batched left-to-right transfer of a list of `Mat<C64>` through one site.
fn batch_mats_right(mats: &[Mat<C64>], a: &Tensor, op: Local) -> Vec<Mat<C64>> {
    let k = mats.len();
    if k == 0 {
        return Vec::new();
    }
    let l = a.left;
    let r = a.right;
    let mut flat = Vec::with_capacity(k * l * l);
    for m in mats {
        for i in 0..l {
            for j in 0..l {
                flat.push(m[(i, j)]);
            }
        }
    }
    let next = batch_transfer_right(&flat, k, a, a, op);
    (0..k)
        .map(|idx| Mat::from_fn(r, r, |i, j| next[(idx * r + i) * r + j]))
        .collect()
}

/// Batched right-to-left transfer of a list of `Mat<C64>` through one site.
fn batch_mats_left(mats: &[Mat<C64>], a: &Tensor, op: Local) -> Vec<Mat<C64>> {
    let k = mats.len();
    if k == 0 {
        return Vec::new();
    }
    let l = a.left;
    let r = a.right;
    let mut flat = Vec::with_capacity(k * r * r);
    for m in mats {
        for i in 0..r {
            for j in 0..r {
                flat.push(m[(i, j)]);
            }
        }
    }
    let next = batch_transfer_left(&flat, k, a, a, op);
    (0..k)
        .map(|idx| Mat::from_fn(l, l, |i, j| next[(idx * l + i) * l + j]))
        .collect()
}

/// Exact factorized QR + thin-SVD re-compression of `Σ_{m=0}^{k-1} L_m ⊗ R_m`.
/// Collapses redundant boundary/crossing pairs down to minimal rank `≤ min(l², r², k)`
/// in `O(k² (l² + r²))` without forming an `l² × r²` matrix.
fn compress_lr_pairs(
    l: usize,
    r: usize,
    terms: Vec<(Mat<C64>, Mat<C64>)>,
    tol: f64,
) -> Vec<(Mat<C64>, Mat<C64>)> {
    let k = terms.len();
    if k <= 4 || l == 0 || r == 0 {
        return terms;
    }
    let l2 = l * l;
    let r2 = r * r;
    let mut a_mat = Mat::<C64>::zeros(l2, k);
    let mut b_mat = Mat::<C64>::zeros(r2, k);
    for (m, (lm, rm)) in terms.iter().enumerate() {
        for i in 0..l {
            for j in 0..l {
                a_mat[(i * l + j, m)] = lm[(i, j)];
            }
        }
        for i in 0..r {
            for j in 0..r {
                b_mat[(i * r + j, m)] = rm[(i, j)];
            }
        }
    }
    let (q_a, r_a) = thin_qr(a_mat.as_ref());
    let (q_b, r_b) = thin_qr(b_mat.as_ref());

    // C = R_A R_B^T  (transpose, not adjoint: Σ_m A[:,m] B[:,m]^T = Q_A C Q_B^T).
    let core = matmul(r_a.as_ref(), r_b.transpose());
    let (u, s, v) = thin_svd(core.as_ref());
    if s.is_empty() || s[0] == 0.0 {
        return Vec::new();
    }
    let thresh = tol * s[0];
    let keep = s.iter().take_while(|&&sv| sv > thresh).count();
    if keep == 0 {
        return Vec::new();
    }
    if keep >= k {
        return terms;
    }
    let l_new = matmul(q_a.as_ref(), u.as_ref().subcols(0, keep));
    let v_conj = Mat::<C64>::from_fn(v.nrows(), keep, |row, col| v[(row, col)].conj());
    let r_new = matmul(q_b.as_ref(), v_conj.as_ref());
    let mut out = Vec::with_capacity(keep);
    for mu in 0..keep {
        let rt = s[mu].sqrt();
        let lm = Mat::<C64>::from_fn(l, l, |i, j| l_new[(i * l + j, mu)] * rt);
        let rm = Mat::<C64>::from_fn(r, r, |i, j| r_new[(i * r + j, mu)] * rt);
        out.push((lm, rm));
    }
    out
}

/// Dense Hermitian PSD gauge factorisation `G = U Λ^{-1/2}` and `G^{-1} = Λ^{1/2} U†`,
/// dropping eigenvalues `<= tol * λ_max`.
fn dense_metric_gauge(m: &Mat<C64>, tol: f64) -> (Mat<C64>, Mat<C64>) {
    let d = m.nrows();
    if d == 0 {
        return (Mat::zeros(0, 0), Mat::zeros(0, 0));
    }
    let sym = Mat::<C64>::from_fn(d, d, |i, j| (m[(i, j)] + m[(j, i)].conj()) * 0.5);
    let (raw_vals, u) = hermitian_evd(sym.as_ref());
    let vals: Vec<f64> = raw_vals.into_iter().map(|v| v.max(0.0)).collect();
    let max_v = vals.iter().copied().fold(0.0f64, f64::max);
    let cutoff = tol * max_v;
    let mut kept: Vec<usize> = vals
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > cutoff)
        .map(|(k, _)| k)
        .collect();
    if kept.is_empty() {
        kept.push(d - 1);
    }
    let k = kept.len();
    let mut g = Mat::<C64>::zeros(d, k);
    let mut g_inv = Mat::<C64>::zeros(k, d);
    for (col, &idx) in kept.iter().enumerate() {
        let lam = vals[idx].max(1e-300);
        let inv_rt = lam.sqrt().recip();
        let rt = lam.sqrt();
        for i in 0..d {
            g[(i, col)] = u[(i, idx)] * inv_rt;
            g_inv[(col, i)] = u[(i, idx)].conj() * rt;
        }
    }
    (g, g_inv)
}

fn is_scaled_identity(m: &Mat<C64>, scale: C64, tol: f64) -> bool {
    let ref_norm = scale.norm();
    if ref_norm <= 0.0 || !ref_norm.is_finite() {
        return false;
    }
    let thresh = tol * ref_norm;
    let d = m.nrows();
    for i in 0..d {
        for j in 0..d {
            let want = if i == j { scale } else { ZERO };
            if (m[(i, j)] - want).norm() > thresh {
                return false;
            }
        }
    }
    true
}

fn single_left_perturbation(
    env: &Mat<C64>,
    op: Local,
    theta: &[C64],
    l: usize,
    r: usize,
) -> Mat<C64> {
    let theta_m = MatRef::from_row_major_slice(theta, l, 4 * r);
    let y = matmul(env.as_ref(), theta_m);
    let mut out = Mat::<C64>::zeros(2 * l, 2 * r);
    for p_out in 0..2 {
        let Some((p_in, f)) = op_entry(op, p_out) else {
            continue;
        };
        for q in 0..2 {
            for col in 0..r {
                for row in 0..l {
                    out[(2 * row + p_out, q * r + col)] = f * y[(row, (2 * p_in + q) * r + col)];
                }
            }
        }
    }
    out
}

fn single_right_perturbation(
    env: &Mat<C64>,
    op: Local,
    theta: &[C64],
    l: usize,
    r: usize,
) -> Mat<C64> {
    let theta_m = MatRef::from_row_major_slice(theta, 4 * l, r);
    let z = matmul(theta_m, env.transpose());
    let mut out = Mat::<C64>::zeros(2 * l, 2 * r);
    for q_out in 0..2 {
        let Some((q_in, f)) = op_entry(op, q_out) else {
            continue;
        };
        for col in 0..r {
            for row in 0..2 * l {
                out[(row, q_out * r + col)] = f * z[(2 * row + q_in, col)];
            }
        }
    }
    out
}
