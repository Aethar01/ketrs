//! Stoudenmire-White zip-up MPO application and Krylov global subspace
//! expansion (GSE) for [`QuditMps`].

use super::QuditMps;
use super::effective::HasScratch;
use super::mpo::QuditMpo;
use super::tensor::{
    QuditStorage, SiteTensor, canonicalize_right_sites, keep_count, norm_sqr_sites,
    real_to_complex_sites,
};
use crate::error::Error;
use faer::{Mat, MatMut, MatRef, Par};
use rayon::prelude::*;

impl QuditMps {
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
        if let QuditStorage::Real(s) = &self.storage
            && mpo.is_real()
        {
            let mut copy;
            let sites = if self.center == Some(0) {
                s.as_slice()
            } else {
                copy = s.clone();
                let mut c = self.center;
                canonicalize_right_sites(&mut copy, &mut c);
                copy.as_slice()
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
    /// with orthogonal Krylov directions of `mpo |self⟩` up to `max_bond`,
    /// keeping directions whose singular value exceeds `eps * s_max` (or
    /// `1e-12 * s_max` when `eps == 0.0`), while preserving the state `|self⟩`
    /// in the enriched basis.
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
            let sites = self.storage.promote_to_complex();
            enrich_krylov_sites(sites, &mut self.center, mpo, eps, max_bond);
            return Ok(());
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
}

/// Stoudenmire-White zip-up MPO application on right-canonical `sites`.
/// Returns a left-canonical MPS with orthogonality center at site `n - 1`.
pub(super) fn zip_up_apply_mpo<T: HasScratch>(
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
/// survive) and augments every bond's right basis with orthogonal complement
/// directions of `H|ψ⟩`'s right basis whose singular value exceeds
/// `tol * s_max` (`tol = if eps > 0.0 { eps } else { 1e-12 }`) at exact zero
/// weight, leaving `|ψ⟩`, its norm, and its energy unchanged to machine
/// precision while enlarging bonds up to `max_bond`.
pub(crate) fn enrich_krylov_sites<T: HasScratch>(
    sites: &mut Vec<SiteTensor<T>>,
    center: &mut Option<usize>,
    mpo: &QuditMpo,
    eps: f64,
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
                let dst = &mut a_emb_data[(row * d + p) * r_e..][..r_a];
                dst.copy_from_slice(a_i.row_slice(row, p));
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
            let tol = if eps > 0.0 { eps } else { 1e-12 };
            let k = if s_max > 0.0 {
                s.iter()
                    .take_while(|&&sv| sv > tol * s_max)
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
        e0_data[p * r_e..p * r_e + r0].copy_from_slice(a0.row_slice(0, p));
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
