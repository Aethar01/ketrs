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
mod gates;
mod measure;
mod mpo;
mod scalar;
mod statevector;
mod tdvp;
mod tensor;
mod zip_up;

pub use dmrg::{QuditDmrgOptions, QuditDmrgResult};
pub use mpo::{LocalChain, QuditMpo, QuditMpoDenseSite, QuditMpoEntry, QuditMpoRealSite};
pub use statevector::QuditStatevector;
pub use tdvp::{QuditTdvpOptions, QuditTdvpStepOptions};
pub use tensor::{QuditMpsRealSite, QuditMpsSite};

pub(crate) use tensor::{
    Absorb, QuditStorage, SiteTensor, SplitOptions, canonicalize_right_sites, compress_sites,
    norm_sqr_sites, scale_site, split_two_site, two_site_vector,
};
pub(crate) use zip_up::enrich_krylov_sites;

use crate::error::Error;
use crate::util::splitmix64;
use effective::expectation_raw;
use num_complex::Complex64 as C64;
use tensor::{add_sites, expand_sites, inner_sites, real_to_complex_sites};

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
            let z = splitmix64(rng_state);
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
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
        validate_tensor_chain(tensors.len(), |i| {
            let t = &tensors[i];
            (t.left, t.phys, t.right, t.data.len())
        })?;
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
        validate_tensor_chain(tensors.len(), |i| {
            let t = &tensors[i];
            (t.left, t.phys, t.right, t.data.len())
        })?;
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
                        for (dst, &val) in next.iter_mut().zip(site.row_slice(l, p)) {
                            *dst += vl * val;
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
                        for (dst, &val) in next.iter_mut().zip(site.row_slice(l, p)) {
                            *dst += vl * val;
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
        let mut out = match (&self.storage, &other.storage) {
            (QuditStorage::Real(a), QuditStorage::Real(b)) if c1.im == 0.0 && c2.im == 0.0 => {
                QuditMps {
                    storage: QuditStorage::Real(add_sites(a, b, c1.re, c2.re)),
                    center: None,
                    max_bond_cap: self.max_bond_cap.max(other.max_bond_cap),
                    cutoff: self.cutoff.min(other.cutoff),
                }
            }
            _ => {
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

    pub(crate) fn promote_to_complex(&mut self) -> &mut Vec<SiteTensor<C64>> {
        self.storage.promote_to_complex()
    }

    fn scale_center(&mut self, factor: f64) {
        let idx = self.center.unwrap_or(0);
        match &mut self.storage {
            QuditStorage::Real(sites) => scale_site(&mut sites[idx], factor),
            QuditStorage::Complex(sites) => scale_site(&mut sites[idx], factor),
        }
    }
}

fn validate_tensor_chain(
    n: usize,
    shape_at: impl Fn(usize) -> (usize, usize, usize, usize),
) -> Result<(), Error> {
    if n == 0 {
        return Err(Error::InvalidArgument(
            "QuditMps requires at least one site".into(),
        ));
    }
    let mut prev_right = 1usize;
    for i in 0..n {
        let (left, phys, right, data_len) = shape_at(i);
        if left == 0 || phys == 0 || right == 0 {
            return Err(Error::InvalidArgument(format!(
                "site {i} has zero dimension ({left}, {phys}, {right})"
            )));
        }
        let expected = left
            .checked_mul(phys)
            .and_then(|v| v.checked_mul(right))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "site {i} tensor dimensions ({left}, {phys}, {right}) overflow usize"
                ))
            })?;
        if data_len != expected {
            return Err(Error::InvalidArgument(format!(
                "site {i} expected {expected} elements, got {data_len}"
            )));
        }
        if i == 0 && left != 1 {
            return Err(Error::InvalidArgument(format!(
                "site 0 must have left bond 1, got {left}"
            )));
        }
        if i + 1 == n && right != 1 {
            return Err(Error::InvalidArgument(format!(
                "last site must have right bond 1, got {right}"
            )));
        }
        if i > 0 && left != prev_right {
            return Err(Error::InvalidArgument(format!(
                "bond mismatch between site {} (right={prev_right}) and site {i} (left={left})",
                i - 1
            )));
        }
        prev_right = right;
    }
    Ok(())
}
