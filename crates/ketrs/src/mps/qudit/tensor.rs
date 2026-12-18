//! Core mixed-dimension MPS tensor types (`SiteTensor`, `QuditMpsSite`,
//! `QuditMpsRealSite`, `QuditStorage`), canonicalization, compression, inner
//! products, direct sums, and two-site SVD splitting.

use super::scalar::QuditScalar;
use faer::{Mat, MatRef};
use num_complex::Complex64 as C64;

/// Which side of a two-site SVD split receives the singular values.
#[derive(Clone, Copy)]
pub(crate) enum Absorb {
    Left,
    Right,
}

/// Dense complex 3D site tensor `(left, phys, right)` for [`QuditMps`](super::QuditMps),
/// stored row-major as `(l * phys + p) * right + r`.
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

/// Dense real 3D site tensor `(left, phys, right)` for [`QuditMps`](super::QuditMps),
/// stored row-major as `(l * phys + p) * right + r`.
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

    #[inline]
    pub(crate) fn row_slice(&self, l: usize, p: usize) -> &[T] {
        &self.data[(l * self.phys + p) * self.right..][..self.right]
    }

    #[inline]
    pub(crate) fn row_slice_mut(&mut self, l: usize, p: usize) -> &mut [T] {
        let start = (l * self.phys + p) * self.right;
        &mut self.data[start..start + self.right]
    }
}

#[derive(Clone, Debug)]
pub(crate) enum QuditStorage {
    Real(Vec<SiteTensor<f64>>),
    Complex(Vec<SiteTensor<C64>>),
}

impl QuditStorage {
    pub(crate) fn promote_to_complex(&mut self) -> &mut Vec<SiteTensor<C64>> {
        if let Self::Real(sites) = self {
            *self = Self::Complex(real_to_complex_sites(sites));
        }
        let Self::Complex(sites) = self else {
            unreachable!("just promoted to complex");
        };
        sites
    }
}

pub(super) fn real_to_complex_sites(sites: &[SiteTensor<f64>]) -> Vec<SiteTensor<C64>> {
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
pub(super) fn keep_count(s: &[f64], total: f64, max_bond: usize, cutoff: f64) -> usize {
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

/// Shift the orthogonality center to `target` using thin QR / thin LQ sweeps.
pub(super) fn move_center_sites<T: QuditScalar>(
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
pub(super) fn inner_sites<T: QuditScalar>(a: &[SiteTensor<T>], b: &[SiteTensor<T>]) -> T {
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
pub(super) fn add_sites<T: QuditScalar>(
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
                for (out_v, &v) in dst[..ra].iter_mut().zip(a[0].row_slice(0, p)) {
                    *out_v = c1 * v;
                }
                for (out_v, &v) in dst[ra..].iter_mut().zip(b[0].row_slice(0, p)) {
                    *out_v = c2 * v;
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
                    let dst = &mut data[(row * d + p) * r..][..ra];
                    dst.copy_from_slice(a[i].row_slice(row, p));
                }
            }
            for row in 0..lb {
                for p in 0..d {
                    let dst = &mut data[((la + row) * d + p) * r + ra..][..rb];
                    dst.copy_from_slice(b[i].row_slice(row, p));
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

/// Expand `sites` to a dense statevector (little-endian: `p_0 + d_0 * (p_1 + …)`).
pub(super) fn expand_sites<T: QuditScalar>(sites: &[SiteTensor<T>]) -> Vec<T> {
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
                let col_base = p * l + lb;
                for (rb, &val) in s.row_slice(lb, p).iter().enumerate() {
                    s_mat[rb * (d * l) + col_base] = val;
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

/// Two neighbouring sites contracted into a flat row-major `(l, d1, d2, r)` vector.
pub(crate) fn two_site_vector<T: QuditScalar>(a: &SiteTensor<T>, b: &SiteTensor<T>) -> Vec<T> {
    let prod = T::q_matmul(a.as_left_matrix(), b.as_right_matrix());
    T::mat_to_row_major(prod.as_ref())
}

/// Truncation and gauge parameters for [`split_two_site`].
#[derive(Clone, Copy)]
pub(crate) struct SplitOptions {
    pub(crate) max_bond: usize,
    pub(crate) cutoff: f64,
    pub(crate) absorb: Absorb,
}

/// Split a two-site tensor `theta` of shape `(l, d1, d2, r)` by truncated SVD.
pub(crate) fn split_two_site<T: QuditScalar>(
    theta: &[T],
    (l, d1, d2, r): (usize, usize, usize, usize),
    opts: SplitOptions,
) -> (SiteTensor<T>, SiteTensor<T>) {
    let rows = l * d1;
    let cols = d2 * r;
    let mat = MatRef::from_row_major_slice(theta, rows, cols);
    let (u, s, v) = T::q_thin_svd(mat);
    let total: f64 = s.iter().map(|x| x * x).sum();
    let keep = keep_count(&s, total, opts.max_bond, opts.cutoff);
    let kept: f64 = s[..keep].iter().map(|x| x * x).sum();
    let rescale = if kept > 0.0 && total > 0.0 {
        (total / kept).sqrt()
    } else {
        1.0
    };

    let (s_left, s_right) = match opts.absorb {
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
