//! Periodic transfer matrices, exact ring contractions, and Pippan–White–Evertz
//! (2010) low-rank transfer-matrix compression.
//!
//! For a site tensor `A` of shape `(l, 2, r)` (ket) and `B` of shape `(l', 2, r')`
//! (bra) with local operator `O`, the transfer matrix acts on a batch of `k`
//! matrices `X` of shape `(l' × l)` by:
//!
//!   `X'[j, β', β] = Σ_{α', α, p, p'} O[p, p'] B*[α', p, β'] X[j, α', α] A[α, p', β]`
//!
//! Stacking the `k` matrices turns the entire batch step into **two** BLAS-3
//! GEMMs costing `O(k χ³)` flops with minimal allocation.
//!
//! Exact ring traces start at the smallest bond `χ_min`, costing `O(n χ_min² χ³)`.
//! For periodic DMRG and TDVP sweeps, the opposite-half transfer matrix across
//! `L_opp ≈ n / 2` sites is factored into rank `p ≪ χ²` modes `Σ_μ R_μ ⊗ L_μ`:
//!
//! - When `min(χ_L², χ_R²) ≤ EXACT_TRANSFER_DIM` (or `transfer_rank == Some(0)`),
//!   the exact matrix is built and SVD'd (`O(L_opp χ⁵)` setup, `O(p χ³)` sweep).
//! - Otherwise, Halko–Martinsson–Tropp randomized SVD with power iteration finds
//!   the leading `p` singular triplets directly via matrix-free batched matvecs
//!   in pure `O(p L_opp χ³)`.

mod batch;
mod compress;
mod compress_sym;
mod expect;
mod ring_norm;

pub(super) use batch::{batch_transfer_left, batch_transfer_left_into, batch_transfer_right};
pub(super) use compress::{compress_mpo_transfer, compress_string_transfer};
pub(super) use expect::exact_expectations;
pub(super) use ring_norm::{exact_ring_inner, exact_ring_norm_symmetric};

use crate::mps::{ONE, ZERO};
use faer::Mat;
use num_complex::Complex64 as C64;
use std::cell::RefCell;

#[derive(Default)]
struct TransferScratch {
    y: Vec<C64>,
    z: Vec<C64>,
    w: Vec<C64>,
}

thread_local! {
    static TRANSFER_SCRATCH: RefCell<TransferScratch> = RefCell::new(TransferScratch::default());
}

fn ensure_scratch(buf: &mut Vec<C64>, len: usize) {
    if buf.len() < len {
        buf.resize(len, ZERO);
    }
}

fn with_transfer_scratch<R>(f: impl FnOnce(&mut TransferScratch) -> R) -> R {
    TRANSFER_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            f(&mut sc)
        } else {
            let mut sc = TransferScratch::default();
            f(&mut sc)
        }
    })
}

/// Low-rank Pippan–White–Evertz factorization of a transfer matrix `E_opp`
/// across the complement window `opp = [u_0, ..., u_{L-1}]`:
///
///   `E_opp[(γ', γ), (α', α)] ≈ Σ_{μ=0}^{rank-1} R_μ[γ', γ] * L_μ[α', α]`
///
/// where `γ', γ` live on the left bond of `u_0` (which is the right boundary of
/// the active window `W`), and `α', α` live on the right bond of `u_{L-1}`
/// (which is the left boundary of the active window `W`).
///
/// Notice the contraction convention for active window `W = [w_0, ..., w_{K-1}]`:
///
///   `⟨ψ| O_W ⊗ O_opp |ψ⟩ = Σ_μ Σ_{α', α, γ', γ} L_μ[α', α] E_W[(α', α), (γ', γ)] R_μ[γ', γ]`
///
/// so `L_μ` is the initial LEFT environment at the left boundary of `W` (`w_0`),
/// and `R_μ` is the initial RIGHT environment at the right boundary of `W` (`w_{K-1}`)!
#[derive(Clone, Debug)]
pub(super) struct CompressedTransfer {
    /// Left boundary matrices at cut `w_0` (shape `χ_{w_0} × χ_{w_0}` each).
    pub(super) left: Vec<Mat<C64>>,
    /// Right boundary matrices at cut `w_L` (shape `χ_{w_L} × χ_{w_L}` each).
    pub(super) right: Vec<Mat<C64>>,
    /// Relative first dropped singular value `σ_{rank} / σ_0` (0.0 if exact).
    pub(super) trunc_err: f64,
}

impl CompressedTransfer {
    pub(super) fn rank(&self) -> usize {
        self.left.len()
    }

    /// The exact identity transfer matrix across an empty complement (e.g. `n == 2`),
    /// where `w_L == w_0` has bond dimension `d`: `E[(γ', γ), (α', α)] = δ_{γ', α'} δ_{γ, α}`.
    pub(super) fn identity(d: usize) -> Self {
        let mut left = Vec::with_capacity(d * d);
        let mut right = Vec::with_capacity(d * d);
        for a in 0..d {
            for b in 0..d {
                let mut e = Mat::<C64>::zeros(d, d);
                e[(a, b)] = ONE;
                left.push(e.clone());
                right.push(e);
            }
        }
        CompressedTransfer {
            left,
            right,
            trunc_err: 0.0,
        }
    }
}

/// Compression settings for PWE transfer-matrix factorization.
#[derive(Clone, Copy, Debug)]
pub(super) struct TransferCompression {
    /// `Some(0)` forces exact full-rank SVD (no randomized approximation, no
    /// rank cap). `Some(r)` caps rank at `r`. `None` uses adaptive rank.
    pub(super) max_rank: Option<usize>,
    /// Drop singular values `< cutoff * s[0]`.
    pub(super) cutoff: f64,
}
