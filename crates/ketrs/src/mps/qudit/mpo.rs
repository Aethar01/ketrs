//! Mixed-dimension Matrix Product Operator (`QuditMpo`) with sparse block
//! storage and norm-balanced QR/SVD compression.
//!
//! Each site `i` has local Hilbert-space dimension `d_i` and represents a 4D
//! tensor `W[i]` of shape `(wL, wR, d_i, d_i)` indexed by `(a, b, p_out, p_in)`.
//! Only nonzero entries are stored, indexed into CSR tables keyed by
//! `(b, p_out)` (`by_right`) and `(a, p_out)` (`by_left`) so effective
//! Hamiltonian matvecs and environment updates skip all zero MPO blocks.

use crate::error::Error;
use crate::mps::linalg::{matmul, matmul_f64, thin_qr, thin_qr_f64, thin_svd, thin_svd_f64};
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;
use std::collections::BTreeMap;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// One nonzero entry `(left, right, p_out, p_in, coeff)` of a [`QuditMpo`] site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuditMpoEntry {
    /// Left MPO bond index `a`.
    pub left: usize,
    /// Right MPO bond index `b`.
    pub right: usize,
    /// Outgoing (bra) physical index `p_out`.
    pub p_out: usize,
    /// Incoming (ket) physical index `p_in`.
    pub p_in: usize,
    /// Scalar coefficient `W[a, b, p_out, p_in]`.
    pub coeff: C64,
}

/// Dense complex 4D tensor for one MPO site, stored row-major as
/// `(((a * right + b) * phys + p_out) * phys + p_in)`.
#[derive(Clone, Debug)]
pub struct QuditMpoDenseSite {
    /// Left MPO bond dimension `wL`.
    pub left: usize,
    /// Right MPO bond dimension `wR`.
    pub right: usize,
    /// Local physical dimension `d_i`.
    pub phys: usize,
    /// Row-major tensor elements of length `left * right * phys * phys`.
    pub data: Vec<C64>,
}

/// Dense real 4D tensor for one MPO site, stored row-major as
/// `(((a * right + b) * phys + p_out) * phys + p_in)`.
#[derive(Clone, Debug)]
pub struct QuditMpoRealSite {
    /// Left MPO bond dimension `wL`.
    pub left: usize,
    /// Right MPO bond dimension `wR`.
    pub right: usize,
    /// Local physical dimension `d_i`.
    pub phys: usize,
    /// Row-major tensor elements of length `left * right * phys * phys`.
    pub data: Vec<f64>,
}

/// A multi-site product term `coeff * ⊗_k O_{site_k}` for
/// [`QuditMpo::from_local_terms`].
#[derive(Clone, Debug)]
pub struct LocalChain {
    /// Overall scalar coefficient.
    pub coeff: C64,
    /// Sequence of `(site, op_data)` where `op_data` is a row-major `d_site × d_site`
    /// matrix. Sites need not be contiguous; identities are inserted across gaps.
    pub ops: Vec<(usize, Vec<C64>)>,
}

/// Compressed sparse row table for fast MPO contractions.
///
/// Keyed by `(out_bond, p_out)`, listing only keys with at least one nonzero
/// entry in `active`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CsrTable {
    /// `(out_bond, p_out, start, end)` for every non-empty key.
    pub(crate) active: Vec<(u32, u32, usize, usize)>,
    /// Input MPO bond index per entry.
    pub(crate) in_bond: Vec<u32>,
    /// Input physical index per entry.
    pub(crate) p_in: Vec<u32>,
    /// Complex coefficient per entry.
    pub(crate) coeff: Vec<C64>,
}

impl CsrTable {
    fn build(
        n_out_bonds: usize,
        phys: usize,
        entries: &[QuditMpoEntry],
        key_by_right: bool,
    ) -> Self {
        let n_keys = n_out_bonds * phys;
        let mut buckets: Vec<Vec<(u32, u32, C64)>> = vec![Vec::new(); n_keys];
        for e in entries {
            let (out_b, in_b) = if key_by_right {
                (e.right, e.left)
            } else {
                (e.left, e.right)
            };
            buckets[out_b * phys + e.p_out].push((in_b as u32, e.p_in as u32, e.coeff));
        }
        let mut active = Vec::new();
        let mut in_bond = Vec::with_capacity(entries.len());
        let mut p_in = Vec::with_capacity(entries.len());
        let mut coeff = Vec::with_capacity(entries.len());
        for (key, mut bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            bucket.sort_unstable_by_key(|&(b, p, _)| (b, p));
            let start = in_bond.len();
            // Combine any duplicate (in_bond, p_in) entries.
            let mut idx = 0;
            while idx < bucket.len() {
                let (b, p, mut c) = bucket[idx];
                idx += 1;
                while idx < bucket.len() && bucket[idx].0 == b && bucket[idx].1 == p {
                    c += bucket[idx].2;
                    idx += 1;
                }
                if c != ZERO {
                    in_bond.push(b);
                    p_in.push(p);
                    coeff.push(c);
                }
            }
            let end = in_bond.len();
            if end > start {
                active.push(((key / phys) as u32, (key % phys) as u32, start, end));
            }
        }
        CsrTable {
            active,
            in_bond,
            p_in,
            coeff,
        }
    }
}

/// One site of a [`QuditMpo`], storing sparse nonzero entries and pre-indexed
/// CSR tables for left-to-right and right-to-left contractions.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QuditMpoSite {
    pub(crate) left: usize,
    pub(crate) right: usize,
    pub(crate) phys: usize,
    pub(crate) entries: Vec<QuditMpoEntry>,
    /// Keyed by `(right_bond, p_out)` -> `(left_bond, p_in, coeff)`.
    pub(crate) by_right: CsrTable,
    /// Keyed by `(left_bond, p_out)` -> `(right_bond, p_in, coeff)`.
    pub(crate) by_left: CsrTable,
}

impl QuditMpoSite {
    fn from_entries(left: usize, right: usize, phys: usize, entries: Vec<QuditMpoEntry>) -> Self {
        let by_right = CsrTable::build(right, phys, &entries, true);
        let by_left = CsrTable::build(left, phys, &entries, false);
        QuditMpoSite {
            left,
            right,
            phys,
            entries,
            by_right,
            by_left,
        }
    }

    fn to_dense_complex(&self) -> Vec<C64> {
        let mut data = vec![ZERO; self.left * self.right * self.phys * self.phys];
        for e in &self.entries {
            let idx = ((e.left * self.right + e.right) * self.phys + e.p_out) * self.phys + e.p_in;
            data[idx] += e.coeff;
        }
        data
    }

    fn to_dense_real(&self) -> Vec<f64> {
        let mut data = vec![0.0; self.left * self.right * self.phys * self.phys];
        for e in &self.entries {
            let idx = ((e.left * self.right + e.right) * self.phys + e.p_out) * self.phys + e.p_in;
            data[idx] += e.coeff.re;
        }
        data
    }
}

/// An open-boundary mixed-dimension Matrix Product Operator (MPO).
///
/// Each site `i` acts on a local Hilbert space of dimension `d_i` (which may
/// vary arbitrarily across the chain). Internally stores only nonzero entries
/// so effective Hamiltonian matvecs skip zero MPO blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct QuditMpo {
    pub(crate) sites: Vec<QuditMpoSite>,
    is_real: bool,
}

impl QuditMpo {
    /// Construct a `QuditMpo` from per-site dense complex 4D tensors of shape
    /// `(wL, wR, d_i, d_i)`.
    pub fn from_dense_tensors(tensors: Vec<QuditMpoDenseSite>) -> Result<Self, Error> {
        if tensors.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditMpo requires at least one site".into(),
            ));
        }
        let n = tensors.len();
        for (i, t) in tensors.iter().enumerate() {
            if t.phys == 0 || t.left == 0 || t.right == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has zero dimension ({}, {}, {}, {})",
                    t.left, t.right, t.phys, t.phys
                )));
            }
            let expected = t.left * t.right * t.phys * t.phys;
            if t.data.len() != expected {
                return Err(Error::InvalidArgument(format!(
                    "site {i} expected {expected} entries, got {}",
                    t.data.len()
                )));
            }
            if i == 0 && t.left != 1 {
                return Err(Error::InvalidArgument(format!(
                    "site 0 must have left MPO bond 1, got {}",
                    t.left
                )));
            }
            if i + 1 == n && t.right != 1 {
                return Err(Error::InvalidArgument(format!(
                    "last site must have right MPO bond 1, got {}",
                    t.right
                )));
            }
            if i > 0 && t.left != tensors[i - 1].right {
                return Err(Error::InvalidArgument(format!(
                    "MPO bond mismatch between site {} (right={}) and site {i} (left={})",
                    i - 1,
                    tensors[i - 1].right,
                    t.left
                )));
            }
        }
        let mut is_real = true;
        let mut sites = Vec::with_capacity(n);
        for t in tensors {
            let mut entries = Vec::new();
            let d = t.phys;
            for a in 0..t.left {
                for b in 0..t.right {
                    for p_out in 0..d {
                        let base = ((a * t.right + b) * d + p_out) * d;
                        for p_in in 0..d {
                            let c = t.data[base + p_in];
                            if c != ZERO {
                                if c.im != 0.0 {
                                    is_real = false;
                                }
                                entries.push(QuditMpoEntry {
                                    left: a,
                                    right: b,
                                    p_out,
                                    p_in,
                                    coeff: c,
                                });
                            }
                        }
                    }
                }
            }
            sites.push(QuditMpoSite::from_entries(t.left, t.right, t.phys, entries));
        }
        Ok(QuditMpo { sites, is_real })
    }

    /// Construct a real `QuditMpo` from per-site dense real 4D tensors of shape
    /// `(wL, wR, d_i, d_i)`.
    pub fn from_real_tensors(tensors: Vec<QuditMpoRealSite>) -> Result<Self, Error> {
        if tensors.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditMpo requires at least one site".into(),
            ));
        }
        let n = tensors.len();
        for (i, t) in tensors.iter().enumerate() {
            if t.phys == 0 || t.left == 0 || t.right == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has zero dimension ({}, {}, {}, {})",
                    t.left, t.right, t.phys, t.phys
                )));
            }
            let expected = t.left * t.right * t.phys * t.phys;
            if t.data.len() != expected {
                return Err(Error::InvalidArgument(format!(
                    "site {i} expected {expected} entries, got {}",
                    t.data.len()
                )));
            }
            if i == 0 && t.left != 1 {
                return Err(Error::InvalidArgument(format!(
                    "site 0 must have left MPO bond 1, got {}",
                    t.left
                )));
            }
            if i + 1 == n && t.right != 1 {
                return Err(Error::InvalidArgument(format!(
                    "last site must have right MPO bond 1, got {}",
                    t.right
                )));
            }
            if i > 0 && t.left != tensors[i - 1].right {
                return Err(Error::InvalidArgument(format!(
                    "MPO bond mismatch between site {} (right={}) and site {i} (left={})",
                    i - 1,
                    tensors[i - 1].right,
                    t.left
                )));
            }
        }
        let mut sites = Vec::with_capacity(n);
        for t in tensors {
            let mut entries = Vec::new();
            let d = t.phys;
            for a in 0..t.left {
                for b in 0..t.right {
                    for p_out in 0..d {
                        let base = ((a * t.right + b) * d + p_out) * d;
                        for p_in in 0..d {
                            let v = t.data[base + p_in];
                            if v != 0.0 {
                                entries.push(QuditMpoEntry {
                                    left: a,
                                    right: b,
                                    p_out,
                                    p_in,
                                    coeff: C64::new(v, 0.0),
                                });
                            }
                        }
                    }
                }
            }
            sites.push(QuditMpoSite::from_entries(t.left, t.right, t.phys, entries));
        }
        Ok(QuditMpo {
            sites,
            is_real: true,
        })
    }

    /// Build a `QuditMpo` from single-site operators `one_site_ops` and
    /// multi-site operator chains `local_chains`, then apply norm-balanced
    /// left-to-right QR + right-to-left SVD compression.
    ///
    /// - `dims`: local Hilbert-space dimension `d_i` for each site `i`.
    /// - `one_site_ops`: `(site, row_major_d_x_d)` single-site terms (summed if
    ///   multiple target the same site).
    /// - `local_chains`: multi-site tensor-product terms.
    /// - `compress_tol`: relative singular-value threshold for MPO compression
    ///   (e.g. `1e-12`; pass `0.0` to drop only exact zeros).
    /// - `max_bond`: optional hard cap on MPO bond dimension.
    pub fn from_local_terms(
        dims: &[usize],
        one_site_ops: &[(usize, Vec<C64>)],
        local_chains: &[LocalChain],
        compress_tol: f64,
        max_bond: Option<usize>,
    ) -> Result<Self, Error> {
        let n = dims.len();
        if n == 0 {
            return Err(Error::InvalidArgument(
                "QuditMpo requires at least one site".into(),
            ));
        }
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has dimension 0; dimensions must be >= 1"
                )));
            }
        }
        if !(compress_tol >= 0.0 && compress_tol.is_finite()) {
            return Err(Error::InvalidArgument(
                "compress_tol must be finite and non-negative".into(),
            ));
        }
        if let Some(mb) = max_bond
            && mb == 0
        {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }

        // Accumulate 1-site operators (and single-site or scalar chains).
        let mut h1: Vec<Vec<C64>> = dims.iter().map(|&d| vec![ZERO; d * d]).collect();
        let mut is_real = true;
        for (site, mat) in one_site_ops {
            if *site >= n {
                return Err(Error::InvalidArgument(format!(
                    "one_site_op site {site} out of range for {n} sites"
                )));
            }
            let d = dims[*site];
            if mat.len() != d * d {
                return Err(Error::InvalidArgument(format!(
                    "one_site_op on site {site} expected {} elements, got {}",
                    d * d,
                    mat.len()
                )));
            }
            for (dst, &src) in h1[*site].iter_mut().zip(mat) {
                if src.im != 0.0 {
                    is_real = false;
                }
                *dst += src;
            }
        }

        // Normalize and group multi-site chains by site.
        // Each normalized chain has coeff and sorted unique sites with span >= 2.
        let mut multi_chains: Vec<LocalChain> = Vec::new();
        for (c_idx, chain) in local_chains.iter().enumerate() {
            if chain.coeff == ZERO {
                continue;
            }
            if chain.coeff.im != 0.0 {
                is_real = false;
            }
            if chain.ops.is_empty() {
                // Scalar identity term -> add to site 0.
                let d0 = dims[0];
                for p in 0..d0 {
                    h1[0][p * d0 + p] += chain.coeff;
                }
                continue;
            }
            let mut by_site: BTreeMap<usize, Vec<C64>> = BTreeMap::new();
            for (site, mat) in &chain.ops {
                if *site >= n {
                    return Err(Error::InvalidArgument(format!(
                        "local_chain {c_idx} site {site} out of range for {n} sites"
                    )));
                }
                let d = dims[*site];
                if mat.len() != d * d {
                    return Err(Error::InvalidArgument(format!(
                        "local_chain {c_idx} op on site {site} expected {} elements, got {}",
                        d * d,
                        mat.len()
                    )));
                }
                if mat.iter().any(|v| v.im != 0.0) {
                    is_real = false;
                }
                match by_site.get_mut(site) {
                    Some(existing) => {
                        *existing = matmul_dense_square(existing, mat, d);
                    }
                    None => {
                        by_site.insert(*site, mat.clone());
                    }
                }
            }
            if by_site.len() == 1 {
                let (site, mat) = by_site.into_iter().next().expect("len == 1");
                for (dst, src) in h1[site].iter_mut().zip(mat) {
                    *dst += chain.coeff * src;
                }
            } else {
                let ops: Vec<(usize, Vec<C64>)> = by_site.into_iter().collect();
                multi_chains.push(LocalChain {
                    coeff: chain.coeff,
                    ops,
                });
            }
        }

        if n == 1 {
            let site = QuditMpoDenseSite {
                left: 1,
                right: 1,
                phys: dims[0],
                data: h1.pop().expect("n == 1"),
            };
            return QuditMpo::from_dense_tensors(vec![site]);
        }

        // Build exact finite-automaton MPO before compression:
        // Bond 0 = START, Bond 1 = DONE, bonds >= 2 = active multi-site chains crossing cut `i`.
        const START: usize = 0;
        const DONE: usize = 1;

        let mut cut_tracks: Vec<Vec<usize>> = vec![Vec::new(); n - 1];
        for (idx, chain) in multi_chains.iter().enumerate() {
            let first = chain.ops.first().expect("span >= 2").0;
            let last = chain.ops.last().expect("span >= 2").0;
            for cut in cut_tracks.iter_mut().take(last).skip(first) {
                cut.push(idx);
            }
        }

        // Map (cut, chain_idx) -> bond index >= 2.
        let mut bond_dims = vec![0usize; n + 1];
        bond_dims[0] = 1;
        bond_dims[n] = 1;
        for i in 0..n - 1 {
            bond_dims[i + 1] = 2 + cut_tracks[i].len();
        }
        let mut track_pos: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(n - 1);
        for tracks in &cut_tracks {
            let mut map = BTreeMap::new();
            for (k, &chain_idx) in tracks.iter().enumerate() {
                map.insert(chain_idx, 2 + k);
            }
            track_pos.push(map);
        }

        let mut raw_entries: Vec<Vec<QuditMpoEntry>> = vec![Vec::new(); n];
        let push_mat = |dst: &mut Vec<QuditMpoEntry>,
                        a: usize,
                        b: usize,
                        d: usize,
                        scale: C64,
                        mat: &[C64]| {
            for p_out in 0..d {
                let row = p_out * d;
                for p_in in 0..d {
                    let v = scale * mat[row + p_in];
                    if v != ZERO {
                        dst.push(QuditMpoEntry {
                            left: a,
                            right: b,
                            p_out,
                            p_in,
                            coeff: v,
                        });
                    }
                }
            }
        };
        let push_identity = |dst: &mut Vec<QuditMpoEntry>, a: usize, b: usize, d: usize| {
            for p in 0..d {
                dst.push(QuditMpoEntry {
                    left: a,
                    right: b,
                    p_out: p,
                    p_in: p,
                    coeff: ONE,
                });
            }
        };

        // Pass-through identities and 1-site operators.
        for i in 0..n {
            let d = dims[i];
            if i == 0 {
                push_identity(&mut raw_entries[0], 0, START, d);
                push_mat(&mut raw_entries[0], 0, DONE, d, ONE, &h1[0]);
            } else if i + 1 == n {
                push_identity(&mut raw_entries[i], DONE, 0, d);
                push_mat(&mut raw_entries[i], START, 0, d, ONE, &h1[i]);
            } else {
                push_identity(&mut raw_entries[i], START, START, d);
                push_identity(&mut raw_entries[i], DONE, DONE, d);
                push_mat(&mut raw_entries[i], START, DONE, d, ONE, &h1[i]);
            }
        }

        // Multi-site chains: distribute |coeff|^(1/span) evenly along the chain.
        for (chain_idx, chain) in multi_chains.iter().enumerate() {
            let coeff = &chain.coeff;
            let ops = &chain.ops;
            let first = ops.first().expect("span >= 2").0;
            let last = ops.last().expect("span >= 2").0;
            let span = (last - first + 1) as f64;
            let mag = coeff.norm();
            if mag == 0.0 {
                continue;
            }
            let phase = *coeff / mag;
            let per_site = C64::new(mag.powf(1.0 / span), 0.0);
            let mut op_iter = ops.iter().peekable();
            for s in first..=last {
                let left_b = if s == first {
                    if s == 0 { 0 } else { START }
                } else {
                    track_pos[s - 1][&chain_idx]
                };
                let right_b = if s == last {
                    if s + 1 == n { 0 } else { DONE }
                } else {
                    track_pos[s][&chain_idx]
                };
                let scale = if s == first {
                    phase * per_site
                } else {
                    per_site
                };
                if op_iter.peek().is_some_and(|&&(site, _)| site == s) {
                    let (_, mat) = op_iter.next().expect("peeked");
                    push_mat(&mut raw_entries[s], left_b, right_b, dims[s], scale, mat);
                } else {
                    for p in 0..dims[s] {
                        raw_entries[s].push(QuditMpoEntry {
                            left: left_b,
                            right: right_b,
                            p_out: p,
                            p_in: p,
                            coeff: scale,
                        });
                    }
                }
            }
        }

        let sites: Vec<QuditMpoSite> = (0..n)
            .map(|i| {
                QuditMpoSite::from_entries(
                    bond_dims[i],
                    bond_dims[i + 1],
                    dims[i],
                    std::mem::take(&mut raw_entries[i]),
                )
            })
            .collect();
        let mpo = QuditMpo { sites, is_real };
        mpo.compress(compress_tol, max_bond)
    }

    /// Return a norm-balanced, QR+SVD-compressed copy of this MPO.
    ///
    /// Performs a left-to-right thin-QR sweep followed by a right-to-left thin-SVD
    /// sweep, tracking the total scalar norm in log-space and distributing it
    /// evenly across all `n` sites so long chains avoid `10^(n/2)` norm pileup.
    pub fn compress(&self, tol: f64, max_bond: Option<usize>) -> Result<Self, Error> {
        if !(tol >= 0.0 && tol.is_finite()) {
            return Err(Error::InvalidArgument(
                "compression tolerance must be finite and non-negative".into(),
            ));
        }
        if let Some(mb) = max_bond
            && mb == 0
        {
            return Err(Error::InvalidArgument("max_bond must be at least 1".into()));
        }
        if self.sites.len() <= 1 {
            return Ok(self.clone());
        }
        if self.is_real {
            Ok(compress_real(self, tol, max_bond))
        } else {
            Ok(compress_complex(self, tol, max_bond))
        }
    }

    /// Number of sites in the chain.
    pub fn n_sites(&self) -> usize {
        self.sites.len()
    }

    /// Local Hilbert-space dimension `d_i` of each site.
    pub fn site_dims(&self) -> Vec<usize> {
        self.sites.iter().map(|s| s.phys).collect()
    }

    /// Interior MPO bond dimensions (length `n_sites - 1`).
    pub fn bond_dims(&self) -> Vec<usize> {
        if self.sites.len() <= 1 {
            return Vec::new();
        }
        self.sites[..self.sites.len() - 1]
            .iter()
            .map(|s| s.right)
            .collect()
    }

    /// Maximum interior MPO bond dimension (1 for a single-site MPO).
    pub fn max_bond(&self) -> usize {
        self.bond_dims().into_iter().max().unwrap_or(1)
    }

    /// Whether every entry of the MPO is strictly real (`im == 0`).
    pub fn is_real(&self) -> bool {
        self.is_real
    }

    /// Total number of stored nonzero entries across all sites.
    pub fn nnz(&self) -> usize {
        self.sites.iter().map(|s| s.entries.len()).sum()
    }

    /// Materialise dense complex 4D site tensors `(wL, wR, d_i, d_i)`.
    pub fn to_dense_tensors(&self) -> Vec<QuditMpoDenseSite> {
        self.sites
            .iter()
            .map(|s| QuditMpoDenseSite {
                left: s.left,
                right: s.right,
                phys: s.phys,
                data: s.to_dense_complex(),
            })
            .collect()
    }

    /// Materialise dense real 4D site tensors `(wL, wR, d_i, d_i)` (real parts).
    pub fn to_real_tensors(&self) -> Vec<QuditMpoRealSite> {
        self.sites
            .iter()
            .map(|s| QuditMpoRealSite {
                left: s.left,
                right: s.right,
                phys: s.phys,
                data: s.to_dense_real(),
            })
            .collect()
    }

    /// Expand the MPO into a full dense `D × D` matrix in **little-endian**
    /// mixed-radix order (`index = p_0 + d_0 * (p_1 + …)`, matching
    /// `Statevector`, `QuditStatevector`, `QuditMps::to_statevector`, and
    /// Qiskit). Intended for small chains and exact-diagonalisation tests.
    pub fn to_dense_matrix(&self) -> Result<(usize, Vec<C64>), Error> {
        let mut total_dim = 1usize;
        for s in &self.sites {
            total_dim = total_dim
                .checked_mul(s.phys)
                .ok_or_else(|| Error::InvalidArgument("Hilbert-space dimension overflow".into()))?;
            if total_dim > 16_384 {
                return Err(Error::InvalidArgument(format!(
                    "dense MPO matrix dimension {total_dim} exceeds limit 16384"
                )));
            }
        }
        // Contract right-to-left so site 0 is least significant (`O_{n-1} ⊗ … ⊗ O_0`).
        let mut cur_dim = 1usize;
        let mut blocks: Vec<Vec<C64>> = vec![vec![ONE]];
        for site in self.sites.iter().rev() {
            let d = site.phys;
            let next_dim = cur_dim * d;
            let mut next_blocks = vec![vec![ZERO; next_dim * next_dim]; site.left];
            for e in &site.entries {
                let src = &blocks[e.right];
                let dst = &mut next_blocks[e.left];
                for r0 in 0..cur_dim {
                    let dst_row = (r0 * d + e.p_out) * next_dim;
                    let src_row = r0 * cur_dim;
                    for c0 in 0..cur_dim {
                        let v = src[src_row + c0];
                        if v != ZERO {
                            dst[dst_row + c0 * d + e.p_in] += e.coeff * v;
                        }
                    }
                }
            }
            blocks = next_blocks;
            cur_dim = next_dim;
        }
        Ok((total_dim, blocks.pop().expect("left boundary == 1")))
    }

    /// Expand the MPO into a full dense `D × D` matrix in **big-endian**
    /// Kronecker order (`O_0 ⊗ O_1 ⊗ … ⊗ O_{n-1}`, site 0 most significant).
    pub fn to_dense_matrix_msb(&self) -> Result<(usize, Vec<C64>), Error> {
        let mut total_dim = 1usize;
        for s in &self.sites {
            total_dim = total_dim
                .checked_mul(s.phys)
                .ok_or_else(|| Error::InvalidArgument("Hilbert-space dimension overflow".into()))?;
            if total_dim > 16_384 {
                return Err(Error::InvalidArgument(format!(
                    "dense MPO matrix dimension {total_dim} exceeds limit 16384"
                )));
            }
        }
        let mut cur_dim = 1usize;
        let mut blocks: Vec<Vec<C64>> = vec![vec![ONE]];
        for site in &self.sites {
            let d = site.phys;
            let next_dim = cur_dim * d;
            let mut next_blocks = vec![vec![ZERO; next_dim * next_dim]; site.right];
            for e in &site.entries {
                let src = &blocks[e.left];
                let dst = &mut next_blocks[e.right];
                for r0 in 0..cur_dim {
                    let dst_row = (r0 * d + e.p_out) * next_dim;
                    let src_row = r0 * cur_dim;
                    for c0 in 0..cur_dim {
                        let v = src[src_row + c0];
                        if v != ZERO {
                            dst[dst_row + c0 * d + e.p_in] += e.coeff * v;
                        }
                    }
                }
            }
            blocks = next_blocks;
            cur_dim = next_dim;
        }
        Ok((total_dim, blocks.pop().expect("right boundary == 1")))
    }
}

fn matmul_dense_square(a: &[C64], b: &[C64], d: usize) -> Vec<C64> {
    let mut out = vec![ZERO; d * d];
    for i in 0..d {
        for k in 0..d {
            let aik = a[i * d + k];
            if aik == ZERO {
                continue;
            }
            for j in 0..d {
                out[i * d + j] += aik * b[k * d + j];
            }
        }
    }
    out
}

fn zero_mpo(dims: &[usize], is_real: bool) -> QuditMpo {
    let sites = dims
        .iter()
        .map(|&d| QuditMpoSite::from_entries(1, 1, d, Vec::new()))
        .collect();
    QuditMpo { sites, is_real }
}

fn mpo_keep_count(s: &[f64], tol: f64, max_bond: Option<usize>) -> usize {
    if s.is_empty() || s[0] == 0.0 {
        return 0;
    }
    let thresh = if tol > 0.0 { tol * s[0] } else { 0.0 };
    let mut keep = s.iter().take_while(|&&v| v > thresh).count().max(1);
    if let Some(mb) = max_bond {
        keep = keep.min(mb).max(1);
    }
    keep
}

/// Norm-balanced left-to-right QR + right-to-left SVD compression (real `f64`).
fn compress_real(mpo: &QuditMpo, tol: f64, max_bond: Option<usize>) -> QuditMpo {
    let n = mpo.sites.len();
    let dims: Vec<usize> = mpo.site_dims();
    let mut left_dims: Vec<usize> = mpo.sites.iter().map(|s| s.left).collect();
    let mut right_dims: Vec<usize> = mpo.sites.iter().map(|s| s.right).collect();
    let mut data: Vec<Vec<f64>> = mpo.sites.iter().map(|s| s.to_dense_real()).collect();
    let mut log_norm = 0.0f64;

    // Left-to-right QR sweep.
    for i in 0..n - 1 {
        let (wl, wr, d) = (left_dims[i], right_dims[i], dims[i]);
        let dd = d * d;
        // Reshape (wL, wR, d, d) -> (wL * d * d, wR).
        let mat = Mat::<f64>::from_fn(wl * dd, wr, |row, col| {
            let a = row / dd;
            let pp = row % dd;
            data[i][(a * wr + col) * dd + pp]
        });
        let (q, mut r) = thin_qr_f64(mat.as_ref());
        let k = q.ncols();
        let norm_r = mat_frobenius_f64(r.as_ref());
        if norm_r == 0.0 {
            return zero_mpo(&dims, true);
        }
        let inv = 1.0 / norm_r;
        for row in 0..k {
            for col in 0..wr {
                r[(row, col)] *= inv;
            }
        }
        log_norm += norm_r.ln();

        // Store Q back into site i as (wL, k, d, d).
        let mut new_i = vec![0.0; wl * k * dd];
        for a in 0..wl {
            for b in 0..k {
                let dst = (a * k + b) * dd;
                let row0 = a * dd;
                for pp in 0..dd {
                    new_i[dst + pp] = q[(row0 + pp, b)];
                }
            }
        }
        data[i] = new_i;
        right_dims[i] = k;

        // Absorb R (k × wr) into site i + 1 (wr × (wr_next * d_next^2)).
        let cols_next = right_dims[i + 1] * dims[i + 1] * dims[i + 1];
        let next_mat = MatRef::from_row_major_slice(&data[i + 1], wr, cols_next);
        let prod = matmul_f64(r.as_ref(), next_mat);
        data[i + 1] = mat_to_row_major_f64(prod.as_ref());
        left_dims[i + 1] = k;
    }

    let norm_last = slice_frobenius_f64(&data[n - 1]);
    if norm_last == 0.0 {
        return zero_mpo(&dims, true);
    }
    let inv = 1.0 / norm_last;
    data[n - 1].iter_mut().for_each(|v| *v *= inv);
    log_norm += norm_last.ln();

    // Right-to-left SVD sweep.
    for i in (1..n).rev() {
        let (wl, wr, d) = (left_dims[i], right_dims[i], dims[i]);
        let dd = d * d;
        // (wL, wR * d * d) is already row-major!
        let mat = MatRef::from_row_major_slice(&data[i], wl, wr * dd);
        let (u, s, v) = thin_svd_f64(mat);
        let keep = mpo_keep_count(&s, tol, max_bond);
        if keep == 0 {
            return zero_mpo(&dims, true);
        }

        // Store V[:, :keep]^T into site i as (keep, wR, d, d).
        let cols = wr * dd;
        let mut new_i = vec![0.0; keep * cols];
        for a in 0..keep {
            let row = a * cols;
            for c in 0..cols {
                new_i[row + c] = v[(c, a)];
            }
        }
        data[i] = new_i;
        left_dims[i] = keep;

        // L = U[:, :keep] * diag(s[:keep]) of shape (wL, keep).
        let mut lmat = Mat::<f64>::from_fn(wl, keep, |row, col| u[(row, col)] * s[col]);
        let norm_l = mat_frobenius_f64(lmat.as_ref());
        if norm_l == 0.0 {
            return zero_mpo(&dims, true);
        }
        let inv = 1.0 / norm_l;
        for row in 0..wl {
            for col in 0..keep {
                lmat[(row, col)] *= inv;
            }
        }
        log_norm += norm_l.ln();

        // Absorb L (wl × keep) into site i - 1's right bond (wL_prev, wl, d_prev, d_prev).
        let (wl_p, d_p) = (left_dims[i - 1], dims[i - 1]);
        let dd_p = d_p * d_p;
        let prev_mat = Mat::<f64>::from_fn(wl_p * dd_p, wl, |row, col| {
            let a = row / dd_p;
            let pp = row % dd_p;
            data[i - 1][(a * wl + col) * dd_p + pp]
        });
        let prod = matmul_f64(prev_mat.as_ref(), lmat.as_ref());
        let mut new_prev = vec![0.0; wl_p * keep * dd_p];
        for a in 0..wl_p {
            for b in 0..keep {
                let dst = (a * keep + b) * dd_p;
                let row0 = a * dd_p;
                for pp in 0..dd_p {
                    new_prev[dst + pp] = prod[(row0 + pp, b)];
                }
            }
        }
        data[i - 1] = new_prev;
        right_dims[i - 1] = keep;
    }

    // Balance Frobenius norms identically across all `n` sites.
    for site_data in &mut data {
        let s = slice_frobenius_f64(site_data);
        if s == 0.0 {
            return zero_mpo(&dims, true);
        }
        let inv = 1.0 / s;
        site_data.iter_mut().for_each(|v| *v *= inv);
        log_norm += s.ln();
    }
    let per_site = (log_norm / n as f64).exp();

    let mut sites = Vec::with_capacity(n);
    for i in 0..n {
        let (wl, wr, d) = (left_dims[i], right_dims[i], dims[i]);
        let max_abs = data[i].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let drop_tol = 1e-15 * max_abs;
        let mut entries = Vec::new();
        for a in 0..wl {
            for b in 0..wr {
                for p_out in 0..d {
                    let base = ((a * wr + b) * d + p_out) * d;
                    for p_in in 0..d {
                        let v = data[i][base + p_in];
                        if v.abs() > drop_tol {
                            entries.push(QuditMpoEntry {
                                left: a,
                                right: b,
                                p_out,
                                p_in,
                                coeff: C64::new(v * per_site, 0.0),
                            });
                        }
                    }
                }
            }
        }
        sites.push(QuditMpoSite::from_entries(wl, wr, d, entries));
    }
    QuditMpo {
        sites,
        is_real: true,
    }
}

/// Norm-balanced left-to-right QR + right-to-left SVD compression (complex `C64`).
fn compress_complex(mpo: &QuditMpo, tol: f64, max_bond: Option<usize>) -> QuditMpo {
    let n = mpo.sites.len();
    let dims: Vec<usize> = mpo.site_dims();
    let mut left_dims: Vec<usize> = mpo.sites.iter().map(|s| s.left).collect();
    let mut right_dims: Vec<usize> = mpo.sites.iter().map(|s| s.right).collect();
    let mut data: Vec<Vec<C64>> = mpo.sites.iter().map(|s| s.to_dense_complex()).collect();
    let mut log_norm = 0.0f64;

    // Left-to-right QR sweep.
    for i in 0..n - 1 {
        let (wl, wr, d) = (left_dims[i], right_dims[i], dims[i]);
        let dd = d * d;
        let mat = Mat::<C64>::from_fn(wl * dd, wr, |row, col| {
            let a = row / dd;
            let pp = row % dd;
            data[i][(a * wr + col) * dd + pp]
        });
        let (q, mut r) = thin_qr(mat.as_ref());
        let k = q.ncols();
        let norm_r = mat_frobenius_c64(r.as_ref());
        if norm_r == 0.0 {
            return zero_mpo(&dims, false);
        }
        let inv = 1.0 / norm_r;
        for row in 0..k {
            for col in 0..wr {
                r[(row, col)] *= inv;
            }
        }
        log_norm += norm_r.ln();

        let mut new_i = vec![ZERO; wl * k * dd];
        for a in 0..wl {
            for b in 0..k {
                let dst = (a * k + b) * dd;
                let row0 = a * dd;
                for pp in 0..dd {
                    new_i[dst + pp] = q[(row0 + pp, b)];
                }
            }
        }
        data[i] = new_i;
        right_dims[i] = k;

        let cols_next = right_dims[i + 1] * dims[i + 1] * dims[i + 1];
        let next_mat = MatRef::from_row_major_slice(&data[i + 1], wr, cols_next);
        let prod = matmul(r.as_ref(), next_mat);
        data[i + 1] = mat_to_row_major_c64(prod.as_ref());
        left_dims[i + 1] = k;
    }

    let norm_last = slice_frobenius_c64(&data[n - 1]);
    if norm_last == 0.0 {
        return zero_mpo(&dims, false);
    }
    let inv = 1.0 / norm_last;
    data[n - 1].iter_mut().for_each(|v| *v *= inv);
    log_norm += norm_last.ln();

    // Right-to-left SVD sweep.
    for i in (1..n).rev() {
        let (wl, wr, d) = (left_dims[i], right_dims[i], dims[i]);
        let dd = d * d;
        let mat = MatRef::from_row_major_slice(&data[i], wl, wr * dd);
        let (u, s, v) = thin_svd(mat);
        let keep = mpo_keep_count(&s, tol, max_bond);
        if keep == 0 {
            return zero_mpo(&dims, false);
        }

        let cols = wr * dd;
        let mut new_i = vec![ZERO; keep * cols];
        for a in 0..keep {
            let row = a * cols;
            for c in 0..cols {
                new_i[row + c] = v[(c, a)].conj();
            }
        }
        data[i] = new_i;
        left_dims[i] = keep;

        let mut lmat = Mat::<C64>::from_fn(wl, keep, |row, col| u[(row, col)] * s[col]);
        let norm_l = mat_frobenius_c64(lmat.as_ref());
        if norm_l == 0.0 {
            return zero_mpo(&dims, false);
        }
        let inv = 1.0 / norm_l;
        for row in 0..wl {
            for col in 0..keep {
                lmat[(row, col)] *= inv;
            }
        }
        log_norm += norm_l.ln();

        let (wl_p, d_p) = (left_dims[i - 1], dims[i - 1]);
        let dd_p = d_p * d_p;
        let prev_mat = Mat::<C64>::from_fn(wl_p * dd_p, wl, |row, col| {
            let a = row / dd_p;
            let pp = row % dd_p;
            data[i - 1][(a * wl + col) * dd_p + pp]
        });
        let prod = matmul(prev_mat.as_ref(), lmat.as_ref());
        let mut new_prev = vec![ZERO; wl_p * keep * dd_p];
        for a in 0..wl_p {
            for b in 0..keep {
                let dst = (a * keep + b) * dd_p;
                let row0 = a * dd_p;
                for pp in 0..dd_p {
                    new_prev[dst + pp] = prod[(row0 + pp, b)];
                }
            }
        }
        data[i - 1] = new_prev;
        right_dims[i - 1] = keep;
    }

    for site_data in &mut data {
        let s = slice_frobenius_c64(site_data);
        if s == 0.0 {
            return zero_mpo(&dims, false);
        }
        let inv = 1.0 / s;
        site_data.iter_mut().for_each(|v| *v *= inv);
        log_norm += s.ln();
    }
    let per_site = (log_norm / n as f64).exp();

    let mut all_real = true;
    let mut sites = Vec::with_capacity(n);
    for i in 0..n {
        let (wl, wr, d) = (left_dims[i], right_dims[i], dims[i]);
        let max_abs = data[i].iter().map(|v| v.norm()).fold(0.0f64, f64::max);
        let drop_tol = 1e-15 * max_abs;
        let mut entries = Vec::new();
        for a in 0..wl {
            for b in 0..wr {
                for p_out in 0..d {
                    let base = ((a * wr + b) * d + p_out) * d;
                    for p_in in 0..d {
                        let v = data[i][base + p_in];
                        if v.norm() > drop_tol {
                            let scaled = v * per_site;
                            if scaled.im.abs() > 1e-15 * max_abs * per_site {
                                all_real = false;
                            }
                            entries.push(QuditMpoEntry {
                                left: a,
                                right: b,
                                p_out,
                                p_in,
                                coeff: scaled,
                            });
                        }
                    }
                }
            }
        }
        sites.push(QuditMpoSite::from_entries(wl, wr, d, entries));
    }
    if all_real {
        for site in &mut sites {
            for e in &mut site.entries {
                e.coeff = C64::new(e.coeff.re, 0.0);
            }
            *site = QuditMpoSite::from_entries(
                site.left,
                site.right,
                site.phys,
                std::mem::take(&mut site.entries),
            );
        }
    }
    QuditMpo {
        sites,
        is_real: all_real,
    }
}

fn mat_frobenius_f64(m: MatRef<'_, f64>) -> f64 {
    let mut sum = 0.0;
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            let v = m[(i, j)];
            sum += v * v;
        }
    }
    sum.sqrt()
}

fn slice_frobenius_f64(s: &[f64]) -> f64 {
    s.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn mat_to_row_major_f64(m: MatRef<'_, f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out.push(m[(i, j)]);
        }
    }
    out
}

fn mat_frobenius_c64(m: MatRef<'_, C64>) -> f64 {
    let mut sum = 0.0;
    for j in 0..m.ncols() {
        for i in 0..m.nrows() {
            sum += m[(i, j)].norm_sqr();
        }
    }
    sum.sqrt()
}

fn slice_frobenius_c64(s: &[C64]) -> f64 {
    s.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

fn mat_to_row_major_c64(m: MatRef<'_, C64>) -> Vec<C64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            out.push(m[(i, j)]);
        }
    }
    out
}
