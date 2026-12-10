//! General, physics-agnostic mixed-dimension Matrix Product State (`QuditMps`)
//! and Matrix Product Operator (`QuditMpo`) engine.
//!
//! Each site `i` carries its own local Hilbert-space dimension `d_i >= 1`.
//! States automatically stay in real `f64` storage when real and promote to
//! `Complex64` when complex tensors, complex MPOs, or real-time TDVP are used.
//!
//! Includes:
//! - [`QuditMpo`] with sparse CSR storage and norm-balanced QR+SVD compression,
//! - [`QuditMps`] with mixed-canonical form, exact expectation values, exact
//!   single-site probabilities, parallel Ferris-Vidal sampling, Stoudenmire-White
//!   zip-up `apply_mpo`, and Krylov global subspace expansion (`enrich_krylov`),
//! - 2-site and GSE-1-site DMRG ([`QuditMps::dmrg`]),
//! - 2-site and GSE-1-site TDVP ([`QuditMps::tdvp_step`], [`QuditMps::tdvp`]).

pub(crate) mod circuit;
mod dmrg;
mod effective;
mod mpo;
mod scalar;
mod statevector;
mod tdvp;

pub use dmrg::{QuditDmrgOptions, QuditDmrgResult};
pub use mpo::{LocalChain, QuditMpo, QuditMpoDenseSite, QuditMpoEntry, QuditMpoRealSite};
pub use statevector::QuditStatevector;
pub use tdvp::{QuditTdvpOptions, QuditTdvpStepOptions};

use crate::circuit::Circuit;
use crate::error::Error;
use effective::{HasScratch, expectation_raw};
use faer::{Mat, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use scalar::QuditScalar;
use statevector::{QuditTrajectoryEngine, TrajFlow, run_qudit_trajectory_body};

/// Which side of a two-site SVD split receives the singular values.
#[derive(Clone, Copy)]
pub(crate) enum Absorb {
    Left,
    Right,
}

/// Dense complex 3D site tensor `(left, phys, right)` for [`QuditMps`], stored
/// row-major as `(l * phys + p) * right + r`.
#[derive(Clone, Debug)]
pub struct QuditMpsSite {
    /// Left bond dimension `chi_L`.
    pub left: usize,
    /// Local physical dimension `d_i`.
    pub phys: usize,
    /// Right bond dimension `chi_R`.
    pub right: usize,
    /// Row-major entries of length `left * phys * right`.
    pub data: Vec<C64>,
}

/// Dense real 3D site tensor `(left, phys, right)` for [`QuditMps`], stored
/// row-major as `(l * phys + p) * right + r`.
#[derive(Clone, Debug)]
pub struct QuditMpsRealSite {
    /// Left bond dimension `chi_L`.
    pub left: usize,
    /// Local physical dimension `d_i`.
    pub phys: usize,
    /// Right bond dimension `chi_R`.
    pub right: usize,
    /// Row-major entries of length `left * phys * right`.
    pub data: Vec<f64>,
}

/// Internal generic site tensor, stored row-major as `(l * phys + p) * right + r`.
#[derive(Clone, Debug)]
pub(crate) struct SiteTensor<T> {
    pub(crate) left: usize,
    pub(crate) phys: usize,
    pub(crate) right: usize,
    pub(crate) data: Vec<T>,
}

impl<T> SiteTensor<T> {
    #[inline]
    pub(crate) fn as_left_matrix(&self) -> MatRef<'_, T> {
        MatRef::from_row_major_slice(&self.data, self.left * self.phys, self.right)
    }

    #[inline]
    pub(crate) fn as_right_matrix(&self) -> MatRef<'_, T> {
        MatRef::from_row_major_slice(&self.data, self.left, self.phys * self.right)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum QuditStorage {
    Real(Vec<SiteTensor<f64>>),
    Complex(Vec<SiteTensor<C64>>),
}

/// Default bond-dimension cap for [`QuditMps`] operations when not overridden.
pub const DEFAULT_QUDIT_MAX_BOND: usize = 64;
/// Default discarded-weight cutoff for [`QuditMps`] operations when not overridden.
pub const DEFAULT_QUDIT_CUTOFF: f64 = 1e-12;

/// Open-boundary mixed-dimension Matrix Product State.
#[derive(Clone, Debug)]
pub struct QuditMps {
    pub(crate) storage: QuditStorage,
    /// Orthogonality center if the chain is currently in mixed-canonical form.
    pub(crate) center: Option<usize>,
    /// Default bond-dimension cap used by `run`, `dmrg`, `tdvp`, and `apply_mpo`.
    pub(crate) max_bond_cap: usize,
    /// Default discarded-weight cutoff used by `run`, `dmrg`, `tdvp`, and `apply_mpo`.
    pub(crate) cutoff: f64,
}

impl QuditMps {
    /// Construct the computational-basis product state `|indices[0], …, indices[n-1]⟩`
    /// with per-site local dimensions `dims`.
    pub fn product_state(dims: &[usize], indices: &[usize]) -> Result<Self, Error> {
        if dims.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditMps requires at least one site".into(),
            ));
        }
        if dims.len() != indices.len() {
            return Err(Error::InvalidArgument(format!(
                "dims length ({}) must match indices length ({})",
                dims.len(),
                indices.len()
            )));
        }
        let mut sites = Vec::with_capacity(dims.len());
        for (i, (&d, &idx)) in dims.iter().zip(indices).enumerate() {
            if d == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has dimension 0; dimensions must be >= 1"
                )));
            }
            if idx >= d {
                return Err(Error::InvalidArgument(format!(
                    "site {i} basis index {idx} out of range for dimension {d}"
                )));
            }
            let mut data = vec![0.0; d];
            data[idx] = 1.0;
            sites.push(SiteTensor {
                left: 1,
                phys: d,
                right: 1,
                data,
            });
        }
        Ok(QuditMps {
            storage: QuditStorage::Real(sites),
            center: Some(0),
            max_bond_cap: DEFAULT_QUDIT_MAX_BOND,
            cutoff: DEFAULT_QUDIT_CUTOFF,
        })
    }

    /// Execute `circuit` starting from `|0, …, 0⟩`, keeping at most `max_bond`
    /// singular values per bond and discarding weight below `cutoff`.
    pub fn from_circuit(circuit: &Circuit, max_bond: usize, cutoff: f64) -> Result<Self, Error> {
        if max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(cutoff >= 0.0 && cutoff.is_finite()) {
            return Err(Error::InvalidArgument(
                "cutoff must be finite and non-negative".into(),
            ));
        }
        let zeros = vec![0usize; circuit.n_sites()];
        let mut mps = Self::product_state(circuit.dims(), &zeros)?;
        mps.max_bond_cap = max_bond;
        mps.cutoff = cutoff;
        mps.run(circuit)?;
        Ok(mps)
    }

    /// Apply every operation in `circuit` to this MPS in place, using the
    /// state's truncation settings (`max_bond_cap`, `cutoff`).
    ///
    /// Non-adjacent two-qudit gates are routed automatically with exact
    /// mixed-dimension SWAPs (even across sites with differing local
    /// dimensions), and [`Operation::Evolve`](crate::Operation::Evolve) runs
    /// auto-configured TDVP.
    pub fn run(&mut self, circuit: &Circuit) -> Result<&mut Self, Error> {
        circuit.check_unitary()?;
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        if circuit.dims() != self.dims().as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match MPS dims {:?}",
                circuit.dims(),
                self.dims()
            )));
        }
        let dims = self.dims();
        for op in circuit.ops() {
            circuit::dispatch_operation(op, &dims, self)?;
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
                QuditStorage::Real(sites) => {
                    sites[0].data.iter_mut().for_each(|x| *x *= factor.re);
                }
                QuditStorage::Complex(sites) => {
                    sites[0].data.iter_mut().for_each(|x| *x *= factor.re);
                }
            }
        } else {
            self.promote_to_complex();
            if let QuditStorage::Complex(sites) = &mut self.storage {
                sites[0].data.iter_mut().for_each(|x| *x *= factor);
            }
        }
    }

    /// Configure the state-level default truncation settings (`max_bond`, `cutoff`)
    /// used by [`run`](Self::run) and as defaults when calling solvers.
    pub fn set_truncation(&mut self, max_bond: usize, cutoff: f64) -> Result<(), Error> {
        if max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(cutoff >= 0.0 && cutoff.is_finite()) {
            return Err(Error::InvalidArgument(
                "cutoff must be finite and non-negative".into(),
            ));
        }
        self.max_bond_cap = max_bond;
        self.cutoff = cutoff;
        Ok(())
    }

    /// Default bond-dimension cap configured on this MPS.
    pub fn max_bond_cap(&self) -> usize {
        self.max_bond_cap
    }

    /// Default discarded-weight cutoff configured on this MPS.
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    /// Apply a single-qudit operator `matrix` (row-major `d_site × d_site`) to `site`.
    pub fn apply_one_site_gate(&mut self, site: usize, matrix: &[C64]) -> Result<(), Error> {
        let n = self.n_sites();
        if site >= n {
            return Err(Error::InvalidArgument(format!(
                "site {site} out of range for {n} sites"
            )));
        }
        let d = self.dims()[site];
        if matrix.len() != d * d {
            return Err(Error::InvalidArgument(format!(
                "single-qudit gate on site {site} expected {} entries, got {}",
                d * d,
                matrix.len()
            )));
        }
        let gate_is_real = matrix.iter().all(|c| c.im == 0.0);
        if !gate_is_real {
            self.promote_to_complex();
        }
        match &mut self.storage {
            QuditStorage::Real(sites) => {
                let u_re: Vec<f64> = matrix.iter().map(|c| c.re).collect();
                apply_one_site_tensor(&mut sites[site], &u_re);
            }
            QuditStorage::Complex(sites) => {
                apply_one_site_tensor(&mut sites[site], matrix);
            }
        }
        Ok(())
    }

    /// Apply a two-qudit operator `matrix` (row-major `(d_a * d_b) × (d_a * d_b)`
    /// in `|p_a, p_b⟩` order) to any pair `(a, b)` (`a != b`), using exact
    /// mixed-dimension SWAP routing when `|a - b| > 1`.
    pub fn apply_two_site_gate(
        &mut self,
        a: usize,
        b: usize,
        matrix: &[C64],
        max_bond: usize,
        cutoff: f64,
    ) -> Result<(), Error> {
        let n = self.n_sites();
        if a >= n || b >= n || a == b {
            return Err(Error::InvalidArgument(format!(
                "invalid site pair ({a}, {b}) for {n} sites"
            )));
        }
        if max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(cutoff >= 0.0 && cutoff.is_finite()) {
            return Err(Error::InvalidArgument(
                "cutoff must be finite and non-negative".into(),
            ));
        }
        let dims = self.dims();
        let (da, db) = (dims[a], dims[b]);
        let dim = da * db;
        if matrix.len() != dim * dim {
            return Err(Error::InvalidArgument(format!(
                "two-qudit gate on ({a}, {b}) expected {} entries, got {}",
                dim * dim,
                matrix.len()
            )));
        }
        let (lo, hi, mat) = if a < b {
            (a, b, matrix.to_vec())
        } else {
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
        match &mut self.storage {
            QuditStorage::Real(sites) => {
                let u_re: Vec<f64> = mat.iter().map(|c| c.re).collect();
                apply_two_site_routed(sites, &mut self.center, lo, hi, &u_re, max_bond, cutoff);
            }
            QuditStorage::Complex(sites) => {
                apply_two_site_routed(sites, &mut self.center, lo, hi, &mat, max_bond, cutoff);
            }
        }
        Ok(())
    }

    /// Construct a random normalised `QuditMps` in right-canonical form with
    /// bonds up to `bond`.
    pub fn random(dims: &[usize], bond: usize, seed: u64, real: bool) -> Result<Self, Error> {
        if dims.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditMps requires at least one site".into(),
            ));
        }
        if bond == 0 {
            return Err(Error::InvalidArgument("bond must be at least 1".into()));
        }
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has dimension 0; dimensions must be >= 1"
                )));
            }
        }
        let n = dims.len();
        // Cap each interior bond by the Hilbert-space dimension on each side.
        let mut left_cap = vec![1usize; n + 1];
        for i in 0..n {
            left_cap[i + 1] = left_cap[i].saturating_mul(dims[i]).min(bond);
        }
        let mut right_cap = vec![1usize; n + 1];
        for i in (0..n).rev() {
            right_cap[i] = right_cap[i + 1].saturating_mul(dims[i]).min(bond);
        }
        let bond_cap: Vec<usize> = (0..=n).map(|i| left_cap[i].min(right_cap[i])).collect();

        let mut rng_state = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_f64 = move || -> f64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        };

        let mut mps = if real {
            let sites: Vec<SiteTensor<f64>> = (0..n)
                .map(|i| {
                    let (l, d, r) = (bond_cap[i], dims[i], bond_cap[i + 1]);
                    let data = (0..l * d * r).map(|_| next_f64()).collect();
                    SiteTensor {
                        left: l,
                        phys: d,
                        right: r,
                        data,
                    }
                })
                .collect();
            QuditMps {
                storage: QuditStorage::Real(sites),
                center: None,
                max_bond_cap: DEFAULT_QUDIT_MAX_BOND,
                cutoff: DEFAULT_QUDIT_CUTOFF,
            }
        } else {
            let sites: Vec<SiteTensor<C64>> = (0..n)
                .map(|i| {
                    let (l, d, r) = (bond_cap[i], dims[i], bond_cap[i + 1]);
                    let data = (0..l * d * r)
                        .map(|_| C64::new(next_f64(), next_f64()))
                        .collect();
                    SiteTensor {
                        left: l,
                        phys: d,
                        right: r,
                        data,
                    }
                })
                .collect();
            QuditMps {
                storage: QuditStorage::Complex(sites),
                center: None,
                max_bond_cap: DEFAULT_QUDIT_MAX_BOND,
                cutoff: DEFAULT_QUDIT_CUTOFF,
            }
        };
        mps.canonicalize_right();
        let nrm = mps.norm();
        if nrm > 0.0 {
            mps.scale_center(1.0 / nrm);
        }
        Ok(mps)
    }

    /// Construct a `QuditMps` from per-site complex 3D tensors `(chi_L, d_i, chi_R)`.
    /// Automatically uses real `f64` storage if all imaginary parts are zero.
    pub fn from_tensors(tensors: Vec<QuditMpsSite>) -> Result<Self, Error> {
        if tensors.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditMps requires at least one site".into(),
            ));
        }
        let n = tensors.len();
        for (i, t) in tensors.iter().enumerate() {
            if t.left == 0 || t.phys == 0 || t.right == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has zero dimension ({}, {}, {})",
                    t.left, t.phys, t.right
                )));
            }
            let expected = t.left * t.phys * t.right;
            if t.data.len() != expected {
                return Err(Error::InvalidArgument(format!(
                    "site {i} expected {expected} elements, got {}",
                    t.data.len()
                )));
            }
            if i == 0 && t.left != 1 {
                return Err(Error::InvalidArgument(format!(
                    "site 0 must have left bond 1, got {}",
                    t.left
                )));
            }
            if i + 1 == n && t.right != 1 {
                return Err(Error::InvalidArgument(format!(
                    "last site must have right bond 1, got {}",
                    t.right
                )));
            }
            if i > 0 && t.left != tensors[i - 1].right {
                return Err(Error::InvalidArgument(format!(
                    "bond mismatch between site {} (right={}) and site {i} (left={})",
                    i - 1,
                    tensors[i - 1].right,
                    t.left
                )));
            }
        }
        let all_real = tensors.iter().all(|t| t.data.iter().all(|c| c.im == 0.0));
        let storage = if all_real {
            QuditStorage::Real(
                tensors
                    .into_iter()
                    .map(|t| SiteTensor {
                        left: t.left,
                        phys: t.phys,
                        right: t.right,
                        data: t.data.into_iter().map(|c| c.re).collect(),
                    })
                    .collect(),
            )
        } else {
            QuditStorage::Complex(
                tensors
                    .into_iter()
                    .map(|t| SiteTensor {
                        left: t.left,
                        phys: t.phys,
                        right: t.right,
                        data: t.data,
                    })
                    .collect(),
            )
        };
        Ok(QuditMps {
            storage,
            center: None,
            max_bond_cap: DEFAULT_QUDIT_MAX_BOND,
            cutoff: DEFAULT_QUDIT_CUTOFF,
        })
    }

    /// Construct a real `QuditMps` from per-site `f64` 3D tensors `(chi_L, d_i, chi_R)`.
    pub fn from_real_tensors(tensors: Vec<QuditMpsRealSite>) -> Result<Self, Error> {
        if tensors.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditMps requires at least one site".into(),
            ));
        }
        let n = tensors.len();
        for (i, t) in tensors.iter().enumerate() {
            if t.left == 0 || t.phys == 0 || t.right == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has zero dimension ({}, {}, {})",
                    t.left, t.phys, t.right
                )));
            }
            let expected = t.left * t.phys * t.right;
            if t.data.len() != expected {
                return Err(Error::InvalidArgument(format!(
                    "site {i} expected {expected} elements, got {}",
                    t.data.len()
                )));
            }
            if i == 0 && t.left != 1 {
                return Err(Error::InvalidArgument(format!(
                    "site 0 must have left bond 1, got {}",
                    t.left
                )));
            }
            if i + 1 == n && t.right != 1 {
                return Err(Error::InvalidArgument(format!(
                    "last site must have right bond 1, got {}",
                    t.right
                )));
            }
            if i > 0 && t.left != tensors[i - 1].right {
                return Err(Error::InvalidArgument(format!(
                    "bond mismatch between site {} (right={}) and site {i} (left={})",
                    i - 1,
                    tensors[i - 1].right,
                    t.left
                )));
            }
        }
        let sites = tensors
            .into_iter()
            .map(|t| SiteTensor {
                left: t.left,
                phys: t.phys,
                right: t.right,
                data: t.data,
            })
            .collect();
        Ok(QuditMps {
            storage: QuditStorage::Real(sites),
            center: None,
            max_bond_cap: DEFAULT_QUDIT_MAX_BOND,
            cutoff: DEFAULT_QUDIT_CUTOFF,
        })
    }

    /// Number of sites in the chain.
    pub fn n_sites(&self) -> usize {
        match &self.storage {
            QuditStorage::Real(s) => s.len(),
            QuditStorage::Complex(s) => s.len(),
        }
    }

    /// Local Hilbert-space dimension `d_i` at every site.
    pub fn dims(&self) -> Vec<usize> {
        match &self.storage {
            QuditStorage::Real(s) => s.iter().map(|t| t.phys).collect(),
            QuditStorage::Complex(s) => s.iter().map(|t| t.phys).collect(),
        }
    }

    /// Interior bond dimensions (length `n_sites - 1`).
    pub fn bond_dims(&self) -> Vec<usize> {
        match &self.storage {
            QuditStorage::Real(s) => {
                if s.len() <= 1 {
                    Vec::new()
                } else {
                    s[..s.len() - 1].iter().map(|t| t.right).collect()
                }
            }
            QuditStorage::Complex(s) => {
                if s.len() <= 1 {
                    Vec::new()
                } else {
                    s[..s.len() - 1].iter().map(|t| t.right).collect()
                }
            }
        }
    }

    /// Maximum interior bond dimension (`1` for a single-site state).
    pub fn max_bond(&self) -> usize {
        self.bond_dims().into_iter().max().unwrap_or(1)
    }

    /// Whether this MPS is currently stored in real `f64` form.
    pub fn is_real(&self) -> bool {
        matches!(self.storage, QuditStorage::Real(_))
    }

    /// Exact amplitude `⟨indices[0], …, indices[n-1] | ψ⟩` in `O(n χ²)` time.
    pub fn amplitude(&self, indices: &[usize]) -> Result<C64, Error> {
        let dims = self.dims();
        if indices.len() != dims.len() {
            return Err(Error::InvalidArgument(format!(
                "amplitude expected {} site indices, got {}",
                dims.len(),
                indices.len()
            )));
        }
        for (i, (&p, &d)) in indices.iter().zip(dims.iter()).enumerate() {
            if p >= d {
                return Err(Error::InvalidArgument(format!(
                    "site {i} index {p} out of range for dimension {d}"
                )));
            }
        }
        match &self.storage {
            QuditStorage::Real(sites) => {
                let mut vec = vec![1.0_f64];
                for (site, &p) in sites.iter().zip(indices.iter()) {
                    let mut next = vec![0.0_f64; site.right];
                    for (l, &vl) in vec.iter().enumerate() {
                        let base = (l * site.phys + p) * site.right;
                        for r in 0..site.right {
                            next[r] += vl * site.data[base + r];
                        }
                    }
                    vec = next;
                }
                Ok(C64::new(vec[0], 0.0))
            }
            QuditStorage::Complex(sites) => {
                let mut vec = vec![C64::new(1.0, 0.0)];
                for (site, &p) in sites.iter().zip(indices.iter()) {
                    let mut next = vec![C64::new(0.0, 0.0); site.right];
                    for (l, &vl) in vec.iter().enumerate() {
                        let base = (l * site.phys + p) * site.right;
                        for r in 0..site.right {
                            next[r] += vl * site.data[base + r];
                        }
                    }
                    vec = next;
                }
                Ok(vec[0])
            }
        }
    }

    /// Export site tensors as complex 3D arrays `(chi_L, d_i, chi_R)`.
    pub fn to_tensors(&self) -> Vec<QuditMpsSite> {
        match &self.storage {
            QuditStorage::Real(sites) => sites
                .iter()
                .map(|t| QuditMpsSite {
                    left: t.left,
                    phys: t.phys,
                    right: t.right,
                    data: t.data.iter().map(|&v| C64::new(v, 0.0)).collect(),
                })
                .collect(),
            QuditStorage::Complex(sites) => sites
                .iter()
                .map(|t| QuditMpsSite {
                    left: t.left,
                    phys: t.phys,
                    right: t.right,
                    data: t.data.clone(),
                })
                .collect(),
        }
    }

    /// Export real site tensors (real parts if complex).
    pub fn to_real_tensors(&self) -> Vec<QuditMpsRealSite> {
        match &self.storage {
            QuditStorage::Real(sites) => sites
                .iter()
                .map(|t| QuditMpsRealSite {
                    left: t.left,
                    phys: t.phys,
                    right: t.right,
                    data: t.data.clone(),
                })
                .collect(),
            QuditStorage::Complex(sites) => sites
                .iter()
                .map(|t| QuditMpsRealSite {
                    left: t.left,
                    phys: t.phys,
                    right: t.right,
                    data: t.data.iter().map(|c| c.re).collect(),
                })
                .collect(),
        }
    }

    /// Expand the MPS to a dense statevector of length `∏ d_i` in
    /// **little-endian** mixed-radix order (`index = p_0 + d_0 * (p_1 + …)`,
    /// matching `Statevector`, `QuditStatevector`, and Qiskit).
    pub fn to_statevector(&self) -> Result<Vec<C64>, Error> {
        let dims = self.dims();
        let mut total = 1usize;
        for &d in &dims {
            total = total
                .checked_mul(d)
                .ok_or_else(|| Error::InvalidArgument("statevector dimension overflow".into()))?;
            if total > 1 << 24 {
                return Err(Error::InvalidArgument(format!(
                    "statevector dimension {total} exceeds limit {}",
                    1 << 24
                )));
            }
        }
        match &self.storage {
            QuditStorage::Real(sites) => {
                let v = expand_sites(sites);
                Ok(v.into_iter().map(|x| C64::new(x, 0.0)).collect())
            }
            QuditStorage::Complex(sites) => Ok(expand_sites(sites)),
        }
    }

    /// Projectively measure `site` in the computational basis `0..d_site`,
    /// collapsing and renormalising the MPS, and return the sampled outcome.
    pub fn measure_site(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        if site >= self.n_sites() {
            return Err(Error::QubitOutOfRange {
                qubit: site,
                n_qubits: self.n_sites(),
            });
        }
        match &mut self.storage {
            QuditStorage::Real(sites) => measure_site_typed(sites, &mut self.center, site, rng),
            QuditStorage::Complex(sites) => measure_site_typed(sites, &mut self.center, site, rng),
        }
    }

    /// Measure `site` and reset it to `|0⟩`, returning the measured outcome.
    pub fn reset_site(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        let outcome = self.measure_site(site, rng)?;
        if outcome != 0 {
            match &mut self.storage {
                QuditStorage::Real(sites) => swap_site_level_to_zero(&mut sites[site], outcome),
                QuditStorage::Complex(sites) => swap_site_level_to_zero(&mut sites[site], outcome),
            }
        }
        Ok(outcome)
    }

    /// Execute one stochastic trajectory of a dynamic circuit (supporting
    /// `measure`, `reset`, `assign`, `if_test`, `while_loop`, and `for_loop`),
    /// returning the final classical slot values.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        rng: &mut impl Rng,
    ) -> Result<Vec<u64>, Error> {
        if circuit.dims() != self.dims().as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match MPS dims {:?}",
                circuit.dims(),
                self.dims()
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        let mut clvals = vec![0u64; circuit.n_clbits()];
        let flow = run_qudit_trajectory_body(self, circuit, &mut clvals, rng)?;
        if !matches!(flow, TrajFlow::Normal) {
            return Err(Error::InvalidArgument(
                "break or continue used outside a loop".into(),
            ));
        }
        Ok(clvals)
    }

    /// Sample `shots` independent trajectories of a dynamic circuit in parallel.
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Vec<Vec<u64>>, Error> {
        if circuit.dims() != self.dims().as_slice() {
            return Err(Error::InvalidArgument(format!(
                "circuit dims {:?} do not match MPS dims {:?}",
                circuit.dims(),
                self.dims()
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        (0..shots)
            .into_par_iter()
            .map(|shot_idx| {
                let mut st = self.clone();
                let mut rng = StdRng::seed_from_u64(
                    seed.wrapping_add((shot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                st.run_trajectory(circuit, &mut rng)
            })
            .collect()
    }

    /// Put the MPS into right-canonical form with orthogonality center at site `0`.
    pub fn canonicalize_right(&mut self) {
        match &mut self.storage {
            QuditStorage::Real(sites) => canonicalize_right_sites(sites, &mut self.center),
            QuditStorage::Complex(sites) => canonicalize_right_sites(sites, &mut self.center),
        }
    }

    /// Compress the MPS in place by a left-to-right QR sweep followed by a
    /// right-to-left truncated SVD sweep, leaving it right-canonical at site `0`.
    pub fn compress(&mut self, max_bond: usize, cutoff: f64) -> Result<(), Error> {
        if max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(cutoff >= 0.0 && cutoff.is_finite()) {
            return Err(Error::InvalidArgument(
                "cutoff must be finite and non-negative".into(),
            ));
        }
        match &mut self.storage {
            QuditStorage::Real(sites) => compress_sites(sites, &mut self.center, max_bond, cutoff),
            QuditStorage::Complex(sites) => {
                compress_sites(sites, &mut self.center, max_bond, cutoff)
            }
        }
        Ok(())
    }

    /// Exact squared norm `⟨ψ|ψ⟩`.
    pub fn norm_sqr(&self) -> f64 {
        match &self.storage {
            QuditStorage::Real(sites) => norm_sqr_sites(sites, self.center),
            QuditStorage::Complex(sites) => norm_sqr_sites(sites, self.center),
        }
    }

    /// Exact Euclidean norm `‖ψ‖`.
    pub fn norm(&self) -> f64 {
        self.norm_sqr().max(0.0).sqrt()
    }

    /// Exact inner product `⟨self | other⟩`.
    pub fn inner(&self, other: &Self) -> Result<C64, Error> {
        if self.dims() != other.dims() {
            return Err(Error::InvalidArgument(format!(
                "site dimension mismatch: {:?} vs {:?}",
                self.dims(),
                other.dims()
            )));
        }
        match (&self.storage, &other.storage) {
            (QuditStorage::Real(a), QuditStorage::Real(b)) => Ok(C64::new(inner_sites(a, b), 0.0)),
            (QuditStorage::Complex(a), QuditStorage::Complex(b)) => Ok(inner_sites(a, b)),
            (QuditStorage::Real(a), QuditStorage::Complex(b)) => {
                let ac = real_to_complex_sites(a);
                Ok(inner_sites(&ac, b))
            }
            (QuditStorage::Complex(a), QuditStorage::Real(b)) => {
                let bc = real_to_complex_sites(b);
                Ok(inner_sites(a, &bc))
            }
        }
    }

    /// Exact direct-sum superposition `c1 |self⟩ + c2 |other⟩`, optionally
    /// canonicalised and normalised.
    pub fn add_superposition(
        &self,
        other: &Self,
        c1: C64,
        c2: C64,
        normalize: bool,
    ) -> Result<Self, Error> {
        if self.dims() != other.dims() {
            return Err(Error::InvalidArgument(format!(
                "site dimension mismatch: {:?} vs {:?}",
                self.dims(),
                other.dims()
            )));
        }
        let mut out = if self.is_real() && other.is_real() && c1.im == 0.0 && c2.im == 0.0 {
            let (QuditStorage::Real(a), QuditStorage::Real(b)) = (&self.storage, &other.storage)
            else {
                unreachable!()
            };
            QuditMps {
                storage: QuditStorage::Real(add_sites(a, b, c1.re, c2.re)),
                center: None,
                max_bond_cap: self.max_bond_cap.max(other.max_bond_cap),
                cutoff: self.cutoff.min(other.cutoff),
            }
        } else {
            let a_owned;
            let a = match &self.storage {
                QuditStorage::Complex(s) => s.as_slice(),
                QuditStorage::Real(s) => {
                    a_owned = real_to_complex_sites(s);
                    a_owned.as_slice()
                }
            };
            let b_owned;
            let b = match &other.storage {
                QuditStorage::Complex(s) => s.as_slice(),
                QuditStorage::Real(s) => {
                    b_owned = real_to_complex_sites(s);
                    b_owned.as_slice()
                }
            };
            QuditMps {
                storage: QuditStorage::Complex(add_sites(a, b, c1, c2)),
                center: None,
                max_bond_cap: self.max_bond_cap.max(other.max_bond_cap),
                cutoff: self.cutoff.min(other.cutoff),
            }
        };
        if normalize {
            out.canonicalize_right();
            let nrm = out.norm();
            if nrm > 0.0 {
                out.scale_center(1.0 / nrm);
            }
        }
        Ok(out)
    }

    /// Exact complex expectation value `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation_complex(&self, mpo: &QuditMpo) -> Result<C64, Error> {
        self.check_mpo(mpo)?;
        let n2 = self.norm_sqr();
        if n2 == 0.0 {
            return Err(Error::InvalidArgument(
                "cannot take expectation value of a zero state".into(),
            ));
        }
        let raw = match &self.storage {
            QuditStorage::Real(sites) if mpo.is_real() => {
                C64::new(expectation_raw(sites, mpo), 0.0)
            }
            QuditStorage::Real(sites) => {
                let c_sites = real_to_complex_sites(sites);
                expectation_raw(&c_sites, mpo)
            }
            QuditStorage::Complex(sites) => expectation_raw(sites, mpo),
        };
        Ok(raw / n2)
    }

    /// Real part of `⟨ψ|H|ψ⟩ / ⟨ψ|ψ⟩`.
    pub fn expectation(&self, mpo: &QuditMpo) -> Result<f64, Error> {
        Ok(self.expectation_complex(mpo)?.re)
    }

    /// Exact single-site diagonal probabilities `p_i(s) = ⟨ψ|(|s⟩⟨s|_i)|ψ⟩ / ⟨ψ|ψ⟩`
    /// at every site `i = 0 .. n_sites`.
    pub fn local_probabilities(&self) -> Vec<Vec<f64>> {
        match &self.storage {
            QuditStorage::Real(sites) => local_probs_sites(sites, self.center),
            QuditStorage::Complex(sites) => local_probs_sites(sites, self.center),
        }
    }

    /// Exact parallel batched Ferris-Vidal sampling (`n_shots` independent
    /// configurations of length `n_sites`).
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
        // Obtain right-canonical normalised sites (avoiding a full clone when
        // already right-canonical at center 0).
        if self.center == Some(0) {
            let inv_nrm = 1.0 / n2.sqrt();
            return Ok(match &self.storage {
                QuditStorage::Real(sites) => sample_right_canonical(sites, inv_nrm, n_shots, seed),
                QuditStorage::Complex(sites) => {
                    sample_right_canonical(sites, inv_nrm, n_shots, seed)
                }
            });
        }
        let mut copy = self.clone();
        copy.canonicalize_right();
        let inv_nrm = 1.0 / copy.norm();
        Ok(match &copy.storage {
            QuditStorage::Real(sites) => sample_right_canonical(sites, inv_nrm, n_shots, seed),
            QuditStorage::Complex(sites) => sample_right_canonical(sites, inv_nrm, n_shots, seed),
        })
    }

    /// Apply `mpo` to `self` via Stoudenmire-White zip-up SVD on a right-canonical
    /// MPS, never materialising dense `(w * chi)` site tensors.
    pub fn apply_mpo(&self, mpo: &QuditMpo, max_bond: usize, cutoff: f64) -> Result<Self, Error> {
        self.check_mpo(mpo)?;
        if max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(cutoff >= 0.0 && cutoff.is_finite()) {
            return Err(Error::InvalidArgument(
                "cutoff must be finite and non-negative".into(),
            ));
        }
        let use_real = self.is_real() && mpo.is_real();
        if use_real {
            let mut copy;
            let sites = match &self.storage {
                QuditStorage::Real(s) if self.center == Some(0) => s.as_slice(),
                QuditStorage::Real(s) => {
                    copy = s.clone();
                    let mut c = self.center;
                    canonicalize_right_sites(&mut copy, &mut c);
                    copy.as_slice()
                }
                QuditStorage::Complex(_) => unreachable!(),
            };
            let out_sites = zip_up_apply_mpo(sites, mpo, max_bond, cutoff);
            let n = out_sites.len();
            Ok(QuditMps {
                storage: QuditStorage::Real(out_sites),
                center: Some(n - 1),
                max_bond_cap: self.max_bond_cap,
                cutoff: self.cutoff,
            })
        } else {
            let mut c_sites = match &self.storage {
                QuditStorage::Real(s) => real_to_complex_sites(s),
                QuditStorage::Complex(s) => s.clone(),
            };
            let mut c = self.center;
            if c != Some(0) {
                canonicalize_right_sites(&mut c_sites, &mut c);
            }
            let out_sites = zip_up_apply_mpo(&c_sites, mpo, max_bond, cutoff);
            let n = out_sites.len();
            Ok(QuditMps {
                storage: QuditStorage::Complex(out_sites),
                center: Some(n - 1),
                max_bond_cap: self.max_bond_cap,
                cutoff: self.cutoff,
            })
        }
    }

    /// Global Krylov subspace expansion (GSE) in place: enlarges bond bases
    /// with the Krylov directions of `mpo |self⟩` up to `max_bond` using
    /// `cutoff = 0.0` during enrichment compression so tiny Krylov singular
    /// values survive, while preserving the state `|self⟩` in the enriched basis.
    pub fn enrich_krylov(
        &mut self,
        mpo: &QuditMpo,
        eps: f64,
        max_bond: usize,
    ) -> Result<(), Error> {
        self.check_mpo(mpo)?;
        if max_bond == 0 {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if !(eps >= 0.0 && eps.is_finite()) {
            return Err(Error::InvalidArgument(
                "eps must be finite and non-negative".into(),
            ));
        }
        if !mpo.is_real() {
            self.promote_to_complex();
        }
        match &mut self.storage {
            QuditStorage::Real(sites) => {
                enrich_krylov_sites(sites, &mut self.center, mpo, eps, max_bond);
            }
            QuditStorage::Complex(sites) => {
                enrich_krylov_sites(sites, &mut self.center, mpo, eps, max_bond);
            }
        }
        Ok(())
    }

    pub(crate) fn check_mpo(&self, mpo: &QuditMpo) -> Result<(), Error> {
        let s_dims = self.dims();
        let m_dims = mpo.site_dims();
        if s_dims != m_dims {
            return Err(Error::InvalidArgument(format!(
                "MPS dims {s_dims:?} do not match MPO site_dims {m_dims:?}"
            )));
        }
        Ok(())
    }

    pub(crate) fn promote_to_complex(&mut self) {
        if let QuditStorage::Real(sites) = &self.storage {
            self.storage = QuditStorage::Complex(real_to_complex_sites(sites));
        }
    }

    fn scale_center(&mut self, factor: f64) {
        let idx = self.center.unwrap_or(0);
        match &mut self.storage {
            QuditStorage::Real(sites) => scale_site(&mut sites[idx], factor),
            QuditStorage::Complex(sites) => scale_site(&mut sites[idx], factor),
        }
    }
}

pub(crate) fn real_to_complex_sites(sites: &[SiteTensor<f64>]) -> Vec<SiteTensor<C64>> {
    sites
        .iter()
        .map(|s| SiteTensor {
            left: s.left,
            phys: s.phys,
            right: s.right,
            data: s.data.iter().map(|&v| C64::new(v, 0.0)).collect(),
        })
        .collect()
}

pub(crate) fn scale_site<T: QuditScalar>(site: &mut SiteTensor<T>, factor: f64) {
    for v in &mut site.data {
        *v = v.scale_real(factor);
    }
}

/// Discarded-weight singular-value truncation rule: keep as few singular values
/// as `cutoff` permits (`Σ_{dropped} s² <= cutoff * total`), at most `max_bond`,
/// at least 1. When `cutoff == 0.0`, every strictly positive singular value up
/// to `max_bond` is preserved.
pub(crate) fn keep_count(s: &[f64], total: f64, max_bond: usize, cutoff: f64) -> usize {
    let mut keep = s.len();
    let mut discarded = 0.0;
    let limit = cutoff * total;
    while keep > 1 {
        let sv = s[keep - 1];
        let next = discarded + sv * sv;
        if next > limit {
            break;
        }
        discarded = next;
        keep -= 1;
    }
    keep.min(max_bond).max(1)
}

/// Right-canonicalise `sites` via a right-to-left LQ sweep, placing the
/// orthogonality center at site `0`.
pub(crate) fn canonicalize_right_sites<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
) {
    let n = sites.len();
    if n <= 1 {
        *center = Some(0);
        return;
    }
    let start = match *center {
        Some(0) => return,
        Some(c) => c,
        None => n - 1,
    };
    for i in (1..=start).rev() {
        let (l_mat, q_r) = T::q_thin_lq(sites[i].as_right_matrix());
        let k = q_r.nrows();
        let r = sites[i].right;
        let d = sites[i].phys;
        sites[i] = SiteTensor {
            left: k,
            phys: d,
            right: r,
            data: T::mat_to_row_major(q_r.as_ref()),
        };
        let prev = T::q_matmul(sites[i - 1].as_left_matrix(), l_mat.as_ref());
        sites[i - 1] = SiteTensor {
            left: sites[i - 1].left,
            phys: sites[i - 1].phys,
            right: k,
            data: T::mat_to_row_major(prev.as_ref()),
        };
    }
    *center = Some(0);
}

/// Compress `sites` via left-to-right QR followed by right-to-left truncated SVD,
/// leaving `sites` right-canonical with center at `0`.
pub(crate) fn compress_sites<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    max_bond: usize,
    cutoff: f64,
) {
    let n = sites.len();
    if n <= 1 {
        *center = Some(0);
        return;
    }
    // Step 1: left-to-right QR sweep to site n - 1.
    for i in 0..n - 1 {
        let (q, r_mat) = T::q_thin_qr(sites[i].as_left_matrix());
        let k = q.ncols();
        sites[i] = SiteTensor {
            left: sites[i].left,
            phys: sites[i].phys,
            right: k,
            data: T::mat_to_row_major(q.as_ref()),
        };
        let next = T::q_matmul(r_mat.as_ref(), sites[i + 1].as_right_matrix());
        sites[i + 1] = SiteTensor {
            left: k,
            phys: sites[i + 1].phys,
            right: sites[i + 1].right,
            data: T::mat_to_row_major(next.as_ref()),
        };
    }
    // Step 2: right-to-left truncated SVD sweep back to site 0.
    for i in (1..n).rev() {
        let (u, s, v) = T::q_thin_svd(sites[i].as_right_matrix());
        let total: f64 = s.iter().map(|x| x * x).sum();
        let k = keep_count(&s, total, max_bond, cutoff);
        let d = sites[i].phys;
        let r = sites[i].right;
        let cols = d * r;
        let mut right_data = Vec::with_capacity(k * cols);
        for row in 0..k {
            for col in 0..cols {
                right_data.push(v[(col, row)].conj());
            }
        }
        sites[i] = SiteTensor {
            left: k,
            phys: d,
            right: r,
            data: right_data,
        };
        let us = Mat::<T>::from_fn(u.nrows(), k, |row, col| u[(row, col)].scale_real(s[col]));
        let prev = T::q_matmul(sites[i - 1].as_left_matrix(), us.as_ref());
        sites[i - 1] = SiteTensor {
            left: sites[i - 1].left,
            phys: sites[i - 1].phys,
            right: k,
            data: T::mat_to_row_major(prev.as_ref()),
        };
    }
    *center = Some(0);
}

/// Exact squared norm of `sites`, exploiting canonical form if known.
pub(crate) fn norm_sqr_sites<T: QuditScalar>(
    sites: &[SiteTensor<T>],
    center: Option<usize>,
) -> f64 {
    if let Some(c) = center {
        return sites[c].data.iter().map(|v| v.norm_sqr()).sum();
    }
    inner_sites(sites, sites).to_complex().re.max(0.0)
}

/// Exact inner product `⟨a | b⟩` of two MPS chains with matching dimensions.
pub(crate) fn inner_sites<T: QuditScalar>(a: &[SiteTensor<T>], b: &[SiteTensor<T>]) -> T {
    let mut env = Mat::<T>::from_fn(1, 1, |_, _| T::ONE);
    for (sa, sb) in a.iter().zip(b) {
        let (la, d) = (sa.left, sa.phys);
        let rb = sb.right;
        // x[(l_a, p), r_b] = Σ_{l_b} env[l_a, l_b] B[l_b, p, r_b]
        let x = T::q_matmul(env.as_ref(), sb.as_right_matrix()); // la × (d * rb)
        let x_rm = T::mat_to_row_major(x.as_ref());
        let x_left = MatRef::from_row_major_slice(&x_rm, la * d, rb);
        env = T::q_matmul_adj_left(sa.as_left_matrix(), x_left); // ra × rb
    }
    env[(0, 0)]
}

/// Exact direct-sum `c1 * a + c2 * b`.
pub(crate) fn add_sites<T: QuditScalar>(
    a: &[SiteTensor<T>],
    b: &[SiteTensor<T>],
    c1: T,
    c2: T,
) -> Vec<SiteTensor<T>> {
    let n = a.len();
    if n == 1 {
        let d = a[0].phys;
        let data = a[0]
            .data
            .iter()
            .zip(&b[0].data)
            .map(|(&va, &vb)| c1 * va + c2 * vb)
            .collect();
        return vec![SiteTensor {
            left: 1,
            phys: d,
            right: 1,
            data,
        }];
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let d = a[i].phys;
        if i == 0 {
            let (ra, rb) = (a[0].right, b[0].right);
            let r = ra + rb;
            let mut data = vec![T::ZERO; d * r];
            for p in 0..d {
                let dst = &mut data[p * r..(p + 1) * r];
                for j in 0..ra {
                    dst[j] = c1 * a[0].data[p * ra + j];
                }
                for j in 0..rb {
                    dst[ra + j] = c2 * b[0].data[p * rb + j];
                }
            }
            out.push(SiteTensor {
                left: 1,
                phys: d,
                right: r,
                data,
            });
        } else if i + 1 == n {
            let (la, lb) = (a[i].left, b[i].left);
            let mut data = Vec::with_capacity((la + lb) * d);
            data.extend_from_slice(&a[i].data);
            data.extend_from_slice(&b[i].data);
            out.push(SiteTensor {
                left: la + lb,
                phys: d,
                right: 1,
                data,
            });
        } else {
            let (la, ra) = (a[i].left, a[i].right);
            let (lb, rb) = (b[i].left, b[i].right);
            let (l, r) = (la + lb, ra + rb);
            let mut data = vec![T::ZERO; l * d * r];
            for row in 0..la {
                for p in 0..d {
                    let src = &a[i].data[(row * d + p) * ra..][..ra];
                    let dst = &mut data[(row * d + p) * r..][..ra];
                    dst.copy_from_slice(src);
                }
            }
            for row in 0..lb {
                for p in 0..d {
                    let src = &b[i].data[(row * d + p) * rb..][..rb];
                    let dst = &mut data[((la + row) * d + p) * r + ra..][..rb];
                    dst.copy_from_slice(src);
                }
            }
            out.push(SiteTensor {
                left: l,
                phys: d,
                right: r,
                data,
            });
        }
    }
    out
}

/// Expand `sites` to a dense statevector (site 0 most significant).
fn expand_sites<T: QuditScalar>(sites: &[SiteTensor<T>]) -> Vec<T> {
    // Contract right-to-left so output is little-endian: `p_0 + d_0 * (p_1 + …)`.
    let mut cur = vec![T::ONE];
    let mut cur_dim = 1usize;
    let mut cur_r = 1usize;
    for s in sites.iter().rev() {
        let d = s.phys;
        let l = s.left;
        let r = s.right;
        debug_assert_eq!(r, cur_r);
        // Pack s as `(r, d * l)` with entry `[rb, p * l + lb] = s[lb, p, rb]`.
        let mut s_mat = vec![T::ZERO; r * d * l];
        for lb in 0..l {
            for p in 0..d {
                let src_row = (lb * d + p) * r;
                let col_base = p * l + lb;
                for rb in 0..r {
                    s_mat[rb * (d * l) + col_base] = s.data[src_row + rb];
                }
            }
        }
        let prod = T::q_matmul(
            MatRef::from_row_major_slice(&cur, cur_dim, r),
            MatRef::from_row_major_slice(&s_mat, r, d * l),
        );
        cur = T::mat_to_row_major(prod.as_ref());
        cur_dim *= d;
        cur_r = l;
    }
    cur
}

fn measure_site_typed<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    site: usize,
    rng: &mut impl Rng,
) -> Result<usize, Error> {
    move_center_sites(sites, center, site);
    let t = &mut sites[site];
    let d = t.phys;
    let l = t.left;
    let r = t.right;
    let mut weights = vec![0.0f64; d];
    for lb in 0..l {
        for p in 0..d {
            let row = &t.data[(lb * d + p) * r..(lb * d + p + 1) * r];
            weights[p] += row.iter().map(|x| x.norm_sqr()).sum::<f64>();
        }
    }
    let total: f64 = weights.iter().sum();
    if total <= 0.0 {
        return Err(Error::InvalidArgument(
            "cannot measure a zero-norm MPS".into(),
        ));
    }
    let u = rng.random::<f64>() * total;
    let mut acc = 0.0;
    let mut outcome = d - 1;
    for (p, &w) in weights.iter().enumerate() {
        acc += w;
        if u < acc {
            outcome = p;
            break;
        }
    }
    let inv = T::from_real(1.0 / weights[outcome].sqrt());
    for lb in 0..l {
        for p in 0..d {
            let row = &mut t.data[(lb * d + p) * r..(lb * d + p + 1) * r];
            if p == outcome {
                for x in row {
                    *x *= inv;
                }
            } else {
                for x in row {
                    *x = T::ZERO;
                }
            }
        }
    }
    Ok(outcome)
}

fn swap_site_level_to_zero<T: QuditScalar>(t: &mut SiteTensor<T>, outcome: usize) {
    let d = t.phys;
    let l = t.left;
    let r = t.right;
    for lb in 0..l {
        let base0 = (lb * d) * r;
        let base_o = (lb * d + outcome) * r;
        for rb in 0..r {
            t.data[base0 + rb] = t.data[base_o + rb];
            t.data[base_o + rb] = T::ZERO;
        }
    }
}

/// Two neighbouring sites contracted into a flat row-major `(l, d1, d2, r)` vector.
pub(crate) fn two_site_vector<T: QuditScalar>(a: &SiteTensor<T>, b: &SiteTensor<T>) -> Vec<T> {
    let prod = T::q_matmul(a.as_left_matrix(), b.as_right_matrix());
    T::mat_to_row_major(prod.as_ref())
}

/// Split a two-site tensor `theta` of shape `(l, d1, d2, r)` by truncated SVD.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_two_site<T: QuditScalar>(
    theta: &[T],
    l: usize,
    d1: usize,
    d2: usize,
    r: usize,
    max_bond: usize,
    cutoff: f64,
    absorb: Absorb,
) -> (SiteTensor<T>, SiteTensor<T>) {
    let rows = l * d1;
    let cols = d2 * r;
    let mat = MatRef::from_row_major_slice(theta, rows, cols);
    let (u, s, v) = T::q_thin_svd(mat);
    let total: f64 = s.iter().map(|x| x * x).sum();
    let keep = keep_count(&s, total, max_bond, cutoff);
    let kept: f64 = s[..keep].iter().map(|x| x * x).sum();
    let rescale = if kept > 0.0 && total > 0.0 {
        (total / kept).sqrt()
    } else {
        1.0
    };

    let (s_left, s_right) = match absorb {
        Absorb::Left => (true, false),
        Absorb::Right => (false, true),
    };

    let mut left_data = Vec::with_capacity(rows * keep);
    for row in 0..rows {
        for col in 0..keep {
            let val = u[(row, col)];
            left_data.push(if s_left {
                val.scale_real(s[col] * rescale)
            } else {
                val
            });
        }
    }
    let mut right_data = Vec::with_capacity(keep * cols);
    for row in 0..keep {
        let w = s[row] * rescale;
        for col in 0..cols {
            let vh = v[(col, row)].conj();
            right_data.push(if s_right { vh.scale_real(w) } else { vh });
        }
    }

    (
        SiteTensor {
            left: l,
            phys: d1,
            right: keep,
            data: left_data,
        },
        SiteTensor {
            left: keep,
            phys: d2,
            right: r,
            data: right_data,
        },
    )
}

/// Exact single-site diagonal probabilities for every site in a single O(n d χ³) sweep.
fn local_probs_sites<T: QuditScalar>(
    sites: &[SiteTensor<T>],
    center: Option<usize>,
) -> Vec<Vec<f64>> {
    let n = sites.len();
    let mut owned;
    let rc_sites: &[SiteTensor<T>] = if center == Some(0) {
        sites
    } else {
        owned = sites.to_vec();
        let mut c = center;
        canonicalize_right_sites(&mut owned, &mut c);
        &owned
    };

    let total_n2: f64 = rc_sites[0].data.iter().map(|v| v.norm_sqr()).sum();
    if total_n2 == 0.0 {
        return rc_sites.iter().map(|s| vec![0.0; s.phys]).collect();
    }
    let inv_n2 = 1.0 / total_n2;

    let mut probs = Vec::with_capacity(n);
    // Sweep left-to-right carrying only the small QR factor R (never cloning all tensors).
    let mut carry = Mat::<T>::from_fn(1, 1, |_, _| T::ONE);
    for (i, site) in rc_sites.iter().enumerate() {
        let ac_mat = if i == 0 {
            site.as_right_matrix().to_owned()
        } else {
            T::q_matmul(carry.as_ref(), site.as_right_matrix())
        };
        let (l, d, r) = (ac_mat.nrows(), site.phys, site.right);
        let mut p_site = vec![0.0; d];
        for row in 0..l {
            for (p, p_val) in p_site.iter_mut().enumerate().take(d) {
                let mut sum = 0.0;
                let col0 = p * r;
                for c in 0..r {
                    sum += ac_mat[(row, col0 + c)].norm_sqr();
                }
                *p_val += sum;
            }
        }
        for v in &mut p_site {
            *v *= inv_n2;
        }
        probs.push(p_site);

        if i + 1 < n {
            let ac_rm = T::mat_to_row_major(ac_mat.as_ref());
            let ac_left = MatRef::from_row_major_slice(&ac_rm, l * d, r);
            let (_q, r_mat) = T::q_thin_qr(ac_left);
            carry = r_mat;
        }
    }
    probs
}

/// Parallel batched Ferris-Vidal exact sampling from right-canonical `sites`
/// (with `inv_nrm = 1 / ‖ψ‖` applied to site 0).
fn sample_right_canonical<T: QuditScalar>(
    sites: &[SiteTensor<T>],
    inv_nrm: f64,
    n_shots: usize,
    seed: u64,
) -> Vec<Vec<usize>> {
    let n = sites.len();
    let max_dr = sites.iter().map(|s| s.phys * s.right).max().unwrap_or(1);
    let max_d = sites.iter().map(|s| s.phys).max().unwrap_or(1);

    (0..n_shots)
        .into_par_iter()
        .map(|shot_idx| {
            // Deterministic per-shot SplitMix64 stream.
            let mut st = seed.wrapping_add((shot_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ 0xBF58_476D_1CE4_E5B9;
            let mut next_u01 = || -> f64 {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
            };

            let mut outcome = Vec::with_capacity(n);
            let mut v = vec![T::ONE.scale_real(inv_nrm)];
            let mut w = vec![T::ZERO; max_dr];
            let mut probs = vec![0.0f64; max_d];

            for s in sites {
                let (l, d, r) = (s.left, s.phys, s.right);
                let dr = d * r;
                w[..dr].fill(T::ZERO);
                // Stream sequentially through s.data: w[p, c] = Σ_row v[row] * A[row, p, c].
                for (row, &vr) in v.iter().enumerate().take(l) {
                    if vr == T::ZERO {
                        continue;
                    }
                    let a_slice = &s.data[row * dr..(row + 1) * dr];
                    for (dst, &av) in w[..dr].iter_mut().zip(a_slice) {
                        *dst += vr * av;
                    }
                }
                let mut total = 0.0;
                for p in 0..d {
                    let p_norm2: f64 = w[p * r..(p + 1) * r].iter().map(|x| x.norm_sqr()).sum();
                    probs[p] = p_norm2;
                    total += p_norm2;
                }
                let u = next_u01() * total;
                let mut acc = 0.0;
                let mut chosen = d - 1;
                for (p, &pr) in probs[..d].iter().enumerate() {
                    acc += pr;
                    if u < acc && pr > 0.0 {
                        chosen = p;
                        break;
                    }
                }
                outcome.push(chosen);
                let p_chosen = probs[chosen];
                let scale_v = if p_chosen > 0.0 {
                    1.0 / p_chosen.sqrt()
                } else {
                    1.0
                };
                v.clear();
                v.extend(
                    w[chosen * r..(chosen + 1) * r]
                        .iter()
                        .map(|&x| x.scale_real(scale_v)),
                );
            }
            outcome
        })
        .collect()
}

/// Stoudenmire-White zip-up MPO application on right-canonical `sites`.
/// Returns a left-canonical MPS with orthogonality center at site `n - 1`.
pub(crate) fn zip_up_apply_mpo<T: HasScratch>(
    sites: &[SiteTensor<T>],
    mpo: &QuditMpo,
    max_bond: usize,
    cutoff: f64,
) -> Vec<SiteTensor<T>> {
    let n = sites.len();
    let is_real = mpo.is_real();
    let mut out = Vec::with_capacity(n);

    // Carry tensor C of shape (chi_out, wL, chi_in), row-major.
    let mut chi_out = 1usize;
    let mut carry: Vec<T> = vec![T::ONE];

    for (i, (a_site, w_site)) in sites.iter().zip(&mpo.sites).enumerate() {
        let (l_in, d, r_in) = (a_site.left, a_site.phys, a_site.right);
        let (wl, wr) = (w_site.left, w_site.right);

        // Step 1: CA[(chi_out * wl), (d * r_in)] = C[(chi_out * wl), l_in] * A[l_in, (d * r_in)].
        let mut ca = vec![T::ZERO; chi_out * wl * d * r_in];
        let par_ca = if chi_out * wl * l_in * d * r_in >= 1 << 24 {
            faer::get_global_parallelism()
        } else {
            Par::Seq
        };
        T::q_matmul_into(
            MatMut::from_row_major_slice_mut(&mut ca, chi_out * wl, d * r_in),
            MatRef::from_row_major_slice(&carry, chi_out * wl, l_in),
            a_site.as_right_matrix(),
            par_ca,
        );

        // Step 2: Contract sparse W[i] into M[(chi_out * d), (wr * r_in)].
        let rows_m = chi_out * d;
        let cols_m = wr * r_in;
        let mut m_data = vec![T::ZERO; rows_m * cols_m];
        let tab = &w_site.by_right;
        m_data
            .par_chunks_mut(d * cols_m)
            .enumerate()
            .for_each(|(l_out, chunk)| {
                let ca_base = l_out * wl * d * r_in;
                for &(b, p_out, start, end) in &tab.active {
                    let dst = &mut chunk[(p_out as usize * wr + b as usize) * r_in..][..r_in];
                    for idx in start..end {
                        let a = tab.in_bond[idx] as usize;
                        let p_in = tab.p_in[idx] as usize;
                        let coeff = tab.coeff[idx];
                        let src = &ca[ca_base + (a * d + p_in) * r_in..][..r_in];
                        T::mpo_axpy_slice(dst, src, coeff, is_real);
                    }
                }
            });

        if i + 1 < n {
            // Step 3: Thin SVD of M and truncate to (max_bond, cutoff).
            let m_ref = MatRef::from_row_major_slice(&m_data, rows_m, cols_m);
            let (u, s, v) = T::q_thin_svd(m_ref);
            let total: f64 = s.iter().map(|x| x * x).sum();
            let k = keep_count(&s, total, max_bond, cutoff);

            let mut u_data = Vec::with_capacity(rows_m * k);
            for row in 0..rows_m {
                for col in 0..k {
                    u_data.push(u[(row, col)]);
                }
            }
            out.push(SiteTensor {
                left: chi_out,
                phys: d,
                right: k,
                data: u_data,
            });

            // Next carry C = diag(s[:k]) * V[:, :k]† of shape k × (wr * r_in).
            carry = Vec::with_capacity(k * cols_m);
            for row in 0..k {
                let sv = s[row];
                for col in 0..cols_m {
                    carry.push(v[(col, row)].conj().scale_real(sv));
                }
            }
            chi_out = k;
        } else {
            out.push(SiteTensor {
                left: chi_out,
                phys: d,
                right: 1,
                data: m_data,
            });
        }
    }
    out
}

/// Global Krylov subspace expansion in place on `sites`: computes `H|ψ⟩` by
/// zip-up MPO application with `cutoff = 0.0` (so tiny Krylov singular values
/// survive) and augments every bond's right basis with the orthogonal
/// complement of `H|ψ⟩`'s right basis at exact zero weight, leaving `|ψ⟩`,
/// its norm, and its energy unchanged to machine precision while enlarging
/// bonds up to `max_bond`.
pub(crate) fn enrich_krylov_sites<T: HasScratch>(
    sites: &mut Vec<SiteTensor<T>>,
    center: &mut Option<usize>,
    mpo: &QuditMpo,
    _eps: f64,
    max_bond: usize,
) {
    let n = sites.len();
    if n <= 1 {
        return;
    }
    canonicalize_right_sites(sites, center);
    let orig_norm = norm_sqr_sites(sites, *center).sqrt();
    if orig_norm == 0.0 {
        return;
    }

    let mut hpsi = zip_up_apply_mpo(sites, mpo, max_bond, 0.0);
    let mut h_center = Some(n - 1);
    canonicalize_right_sites(&mut hpsi, &mut h_center);
    let h_n2 = norm_sqr_sites(&hpsi, h_center);
    if h_n2 <= 1e-30 {
        return;
    }

    // Left Hilbert-space capacity for each bond i (left of site i) so bonds
    // never exceed what the sites to the left can support.
    let mut left_cap = vec![1usize; n + 1];
    for i in 0..n {
        left_cap[i + 1] = left_cap[i].saturating_mul(sites[i].phys).min(max_bond);
    }

    let mut expanded: Vec<Option<SiteTensor<T>>> = vec![None; n];
    // T_B[b, alpha] = <R^E_alpha | R^B_b>, shape (r_B, r_E).
    let mut t_b = Mat::<T>::from_fn(1, 1, |_, _| T::ONE);
    let mut r_e = 1usize;

    for i in (1..n).rev() {
        let a_i = &sites[i];
        let b_i = &hpsi[i];
        let (l_a, d, r_a) = (a_i.left, a_i.phys, a_i.right);
        let l_b = b_i.left;
        let cols = d * r_e;

        // Embed A[i] into the expanded right bond by zero-padding columns r_a .. r_e.
        // Because A[i] is right-orthonormal, a_emb has orthonormal rows.
        let mut a_emb_data = vec![T::ZERO; l_a * cols];
        for row in 0..l_a {
            for p in 0..d {
                let src = &a_i.data[(row * d + p) * r_a..][..r_a];
                let dst = &mut a_emb_data[(row * d + p) * r_e..][..r_a];
                dst.copy_from_slice(src);
            }
        }
        let a_emb = MatRef::from_row_major_slice(&a_emb_data, l_a, cols);

        // Embed B[i] into the expanded right bond: B_emb[(l_b, p), r_e] = B[i] * T_B.
        let b_prod = T::q_matmul(b_i.as_left_matrix(), t_b.as_ref());
        let b_emb_data = T::mat_to_row_major(b_prod.as_ref());
        let b_emb = MatRef::from_row_major_slice(&b_emb_data, l_b, cols);

        let room = max_bond.min(left_cap[i]).min(cols).saturating_sub(l_a);

        // Project B_emb off A_emb's row space (two passes for machine precision).
        let new_rows: Vec<T> = if room > 0 {
            let mut b_perp = b_emb.to_owned();
            for _ in 0..2 {
                // (B_perp * A_emb†) = (A_emb^* * B_perp^T)^T.
                let ov_ab = T::q_matmul_conj_left_trans_right(a_emb, b_perp.as_ref());
                let proj = T::q_matmul(ov_ab.transpose(), a_emb);
                for r in 0..l_b {
                    for c in 0..cols {
                        b_perp[(r, c)] -= proj[(r, c)];
                    }
                }
            }
            let (_, s, v) = T::q_thin_svd(b_perp.as_ref());
            let s_max = s.first().copied().unwrap_or(0.0);
            let k = if s_max > 0.0 {
                s.iter()
                    .take_while(|&&sv| sv > 1e-12 * s_max)
                    .count()
                    .min(room)
            } else {
                0
            };
            if k > 0 {
                // Re-project and re-orthonormalise candidate rows against A_emb.
                let mut cand = Mat::<T>::from_fn(k, cols, |r, c| v[(c, r)].conj());
                let ov_ab = T::q_matmul_conj_left_trans_right(a_emb, cand.as_ref());
                let proj = T::q_matmul(ov_ab.transpose(), a_emb);
                for r in 0..k {
                    for c in 0..cols {
                        cand[(r, c)] -= proj[(r, c)];
                    }
                }
                let (_, sv2, v2) = T::q_thin_svd(cand.as_ref());
                let k2 = sv2.iter().take_while(|&&sv| sv > 0.5).count();
                let mut rows = Vec::with_capacity(k2 * cols);
                for r in 0..k2 {
                    for c in 0..cols {
                        rows.push(v2[(c, r)].conj());
                    }
                }
                rows
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let k_added = new_rows.len() / cols;
        let l_e = l_a + k_added;
        let mut e_data = a_emb_data;
        e_data.extend_from_slice(&new_rows);
        let e_mat = MatRef::from_row_major_slice(&e_data, l_e, cols);

        // Update T_B[l_b, alpha_new] = Σ_c B_emb[l_b, c] * conj(E[i][alpha_new, c])
        // = (E[i]^* * B_emb^T)^T.
        let eb = T::q_matmul_conj_left_trans_right(e_mat, b_emb);
        t_b = eb.transpose().to_owned();

        expanded[i] = Some(SiteTensor {
            left: l_e,
            phys: d,
            right: r_e,
            data: e_data,
        });
        r_e = l_e;
    }

    // Site 0: zero-pad A[0] on its right bond from r_0 to r_e.
    let a0 = &sites[0];
    let (d0, r0) = (a0.phys, a0.right);
    let mut e0_data = vec![T::ZERO; d0 * r_e];
    for p in 0..d0 {
        e0_data[p * r_e..p * r_e + r0].copy_from_slice(&a0.data[p * r0..(p + 1) * r0]);
    }
    expanded[0] = Some(SiteTensor {
        left: 1,
        phys: d0,
        right: r_e,
        data: e0_data,
    });

    *sites = expanded
        .into_iter()
        .map(|s| s.expect("all sites expanded"))
        .collect();
    *center = Some(0);
}

/// Apply a single-qudit gate matrix `u` (`d × d`, row-major) to `site` in place.
fn apply_one_site_tensor<T: QuditScalar>(site: &mut SiteTensor<T>, u: &[T]) {
    let (l, d, r) = (site.left, site.phys, site.right);
    let u_mat = MatRef::from_row_major_slice(u, d, d);
    let mut out = vec![T::ZERO; l * d * r];
    for row in 0..l {
        let src = MatRef::from_row_major_slice(&site.data[row * d * r..(row + 1) * d * r], d, r);
        let dst = MatMut::from_row_major_slice_mut(&mut out[row * d * r..(row + 1) * d * r], d, r);
        T::q_matmul_into(dst, u_mat, src, Par::Seq);
    }
    site.data = out;
}

/// Shift the orthogonality center to `target` using thin QR / thin LQ sweeps.
fn move_center_sites<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    target: usize,
) {
    if center.is_none() {
        canonicalize_right_sites(sites, center);
    }
    let mut c = center.expect("canonicalised");
    while c < target {
        let (q, r_mat) = T::q_thin_qr(sites[c].as_left_matrix());
        let k = q.ncols();
        sites[c] = SiteTensor {
            left: sites[c].left,
            phys: sites[c].phys,
            right: k,
            data: T::mat_to_row_major(q.as_ref()),
        };
        let next = T::q_matmul(r_mat.as_ref(), sites[c + 1].as_right_matrix());
        sites[c + 1] = SiteTensor {
            left: k,
            phys: sites[c + 1].phys,
            right: sites[c + 1].right,
            data: T::mat_to_row_major(next.as_ref()),
        };
        c += 1;
    }
    while c > target {
        let (l_mat, q_r) = T::q_thin_lq(sites[c].as_right_matrix());
        let k = q_r.nrows();
        sites[c] = SiteTensor {
            left: k,
            phys: sites[c].phys,
            right: sites[c].right,
            data: T::mat_to_row_major(q_r.as_ref()),
        };
        let prev = T::q_matmul(sites[c - 1].as_left_matrix(), l_mat.as_ref());
        sites[c - 1] = SiteTensor {
            left: sites[c - 1].left,
            phys: sites[c - 1].phys,
            right: k,
            data: T::mat_to_row_major(prev.as_ref()),
        };
        c -= 1;
    }
    *center = Some(target);
}

/// Swap adjacent sites `i` and `i + 1` (even when `d_i != d_{i+1}`).
fn swap_adjacent_sites<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    i: usize,
    max_bond: usize,
    cutoff: f64,
) {
    move_center_sites(sites, center, i);
    let (l, d1, d2, r) = (
        sites[i].left,
        sites[i].phys,
        sites[i + 1].phys,
        sites[i + 1].right,
    );
    let theta = two_site_vector(&sites[i], &sites[i + 1]);
    let mut swapped = vec![T::ZERO; theta.len()];
    for l_idx in 0..l {
        for p1 in 0..d1 {
            for p2 in 0..d2 {
                let src = &theta[((l_idx * d1 + p1) * d2 + p2) * r..][..r];
                let dst = &mut swapped[((l_idx * d2 + p2) * d1 + p1) * r..][..r];
                dst.copy_from_slice(src);
            }
        }
    }
    let (left_t, right_t) = split_two_site(&swapped, l, d2, d1, r, max_bond, cutoff, Absorb::Right);
    sites[i] = left_t;
    sites[i + 1] = right_t;
    *center = Some(i + 1);
}

/// Apply an adjacent two-site gate `u` (`(d1 * d2) × (d1 * d2)`) on `(i, i + 1)`.
fn apply_adjacent_two_site<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    i: usize,
    u: &[T],
    max_bond: usize,
    cutoff: f64,
) {
    move_center_sites(sites, center, i);
    let (l, d1, d2, r) = (
        sites[i].left,
        sites[i].phys,
        sites[i + 1].phys,
        sites[i + 1].right,
    );
    let phys = d1 * d2;
    let theta = two_site_vector(&sites[i], &sites[i + 1]);
    let u_mat = MatRef::from_row_major_slice(u, phys, phys);
    let mut evolved = vec![T::ZERO; theta.len()];
    for l_idx in 0..l {
        let src =
            MatRef::from_row_major_slice(&theta[l_idx * phys * r..(l_idx + 1) * phys * r], phys, r);
        let dst = MatMut::from_row_major_slice_mut(
            &mut evolved[l_idx * phys * r..(l_idx + 1) * phys * r],
            phys,
            r,
        );
        T::q_matmul_into(dst, u_mat, src, Par::Seq);
    }
    let (left_t, right_t) = split_two_site(&evolved, l, d1, d2, r, max_bond, cutoff, Absorb::Right);
    sites[i] = left_t;
    sites[i + 1] = right_t;
    *center = Some(i + 1);
}

/// Apply a two-site gate `u` on `(lo, hi)` (`lo < hi`), routing with exact
/// mixed-dimension SWAPs if `hi > lo + 1`.
fn apply_two_site_routed<T: QuditScalar>(
    sites: &mut [SiteTensor<T>],
    center: &mut Option<usize>,
    lo: usize,
    hi: usize,
    u: &[T],
    max_bond: usize,
    cutoff: f64,
) {
    debug_assert!(lo < hi);
    for k in (lo + 1..hi).rev() {
        swap_adjacent_sites(sites, center, k, max_bond, cutoff);
    }
    apply_adjacent_two_site(sites, center, lo, u, max_bond, cutoff);
    for k in lo + 1..hi {
        swap_adjacent_sites(sites, center, k, max_bond, cutoff);
    }
}

impl QuditTrajectoryEngine for QuditMps {
    fn run_unitary(&mut self, circuit: &Circuit) -> Result<(), Error> {
        self.run(circuit)?;
        Ok(())
    }

    fn measure_site_dyn(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        self.measure_site(site, rng)
    }

    fn reset_site_dyn(&mut self, site: usize, rng: &mut impl Rng) -> Result<usize, Error> {
        self.reset_site(site, rng)
    }
}

impl circuit::QuditExecutor for QuditMps {
    fn exec_one_site(&mut self, site: usize, matrix: &[C64]) -> Result<(), Error> {
        self.apply_one_site_gate(site, matrix)
    }

    fn exec_two_site(&mut self, a: usize, b: usize, matrix: &[C64]) -> Result<(), Error> {
        let max_bond = self.max_bond_cap;
        let cutoff = self.cutoff;
        self.apply_two_site_gate(a, b, matrix, max_bond, cutoff)
    }

    fn exec_phase(&mut self, phase: f64) {
        self.scale_phase(phase);
    }

    fn exec_evolve(
        &mut self,
        mpo: &QuditMpo,
        time: f64,
        steps: Option<usize>,
    ) -> Result<(), Error> {
        if time == 0.0 {
            return Ok(());
        }
        let n_steps = steps.unwrap_or_else(|| ((time.abs() / 0.05).ceil() as usize).max(1));
        let tdvp_opts = QuditTdvpOptions {
            max_bond: self.max_bond_cap,
            cutoff: self.cutoff,
            ..QuditTdvpOptions::default()
        };
        self.tdvp(mpo, time, n_steps, &tdvp_opts)
    }
}
