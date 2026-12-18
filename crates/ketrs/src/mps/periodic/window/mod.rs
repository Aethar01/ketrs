//! Cyclic window splitting of arbitrary `PauliSum` Hamiltonians, Pippan–White–Evertz
//! compressed window environments, and gauge-conditioned local effective operators.
//!
//! For an active cyclic window `W = [w_0, ..., w_{L-1}]` and its complement
//! `opp = [u_0, ..., u_{L_opp-1}]`, any Hamiltonian `H` decomposes as:
//!
//!   `H = shift * I + H_W ⊗ I_opp + I_W ⊗ H_opp + Σ_{κ=1}^K A_κ^(W) ⊗ B_κ^(opp)`
//!
//! Crossing terms are deduplicated by grouping identical `W`-side (or `opp`-side)
//! operators so local Hamiltonians (Heisenberg, TFIM, explicit-link lattice gauge
//! theories) have tiny `K = O(1)` independent of system size.
//!
//! Each complement operator (`I_opp`, `H_opp`, and `B_κ^(opp)`) is compressed
//! once per half-sweep by PWE SVD into low-rank boundary pairs `(L_μ, R_μ)`.
//! Inside `W`, environments are propagated in `O(p D χ³)` per site, and local
//! 1-site or 2-site solves are gauge-conditioned by the exact positive
//! semidefinite partial-trace metrics `L̄ = Σ_μ Tr(R_μ) L_μ` and
//! `R̄ = Σ_μ Tr(L_μ) R_μ`.

mod envs;
mod local;
mod ops;
mod projector;
mod split;

pub(super) use envs::WindowEnvs;
pub(super) use local::LocalProblem;
pub(super) use split::{WindowHamiltonian, split_hamiltonian_on_window};

use crate::mps::ZERO;
use num_complex::Complex64 as C64;
use std::cell::RefCell;

/// Reusable scratch buffers for local effective operators (`StackedPairOp`,
/// `BatchedMpoOp`, `PackedOp`) so Krylov/Davidson matvecs do zero heap
/// allocations in the hot loop.
#[derive(Default)]
struct LocalScratch {
    y: Vec<C64>,
    z: Vec<C64>,
}

#[derive(Default)]
struct PackedScratch {
    dense_in: Vec<C64>,
    dense_out: Vec<C64>,
}

thread_local! {
    static LOCAL_SCRATCH: RefCell<LocalScratch> = RefCell::new(LocalScratch::default());
    static PACKED_SCRATCH: RefCell<PackedScratch> = RefCell::new(PackedScratch::default());
}

fn with_local_scratch<R>(f: impl FnOnce(&mut LocalScratch) -> R) -> R {
    LOCAL_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut tmp = LocalScratch::default();
            f(&mut tmp)
        }
    })
}

fn with_packed_scratch<R>(f: impl FnOnce(&mut PackedScratch) -> R) -> R {
    PACKED_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut tmp = PackedScratch::default();
            f(&mut tmp)
        }
    })
}

fn ensure_len(buf: &mut Vec<C64>, len: usize) {
    if buf.len() < len {
        buf.resize(len, ZERO);
    }
}
