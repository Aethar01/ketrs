//! One-site and two-site gate application, mixed-dimension SWAP routing, and
//! circuit execution on [`QuditMps`].

use super::QuditMps;
use super::circuit;
use super::mpo::QuditMpo;
use super::scalar::QuditScalar;
use super::tdvp::QuditTdvpOptions;
use super::tensor::{
    Absorb, QuditStorage, SiteTensor, SplitOptions, move_center_sites, split_two_site,
    two_site_vector,
};
use crate::circuit::Circuit;
use crate::error::Error;
use faer::{MatMut, MatRef, Par};
use num_complex::Complex64 as C64;

impl QuditMps {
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

    pub(super) fn scale_phase(&mut self, phase: f64) {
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
            let sites = self.promote_to_complex();
            sites[0].data.iter_mut().for_each(|x| *x *= factor);
        }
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
            let sites = self.promote_to_complex();
            apply_one_site_tensor(&mut sites[site], matrix);
            return Ok(());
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
            let sites = self.storage.promote_to_complex();
            apply_two_site_routed(sites, &mut self.center, lo, hi, &mat, max_bond, cutoff);
            return Ok(());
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
    let (left_t, right_t) = split_two_site(
        &swapped,
        (l, d2, d1, r),
        SplitOptions {
            max_bond,
            cutoff,
            absorb: Absorb::Right,
        },
    );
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
    let (left_t, right_t) = split_two_site(
        &evolved,
        (l, d1, d2, r),
        SplitOptions {
            max_bond,
            cutoff,
            absorb: Absorb::Right,
        },
    );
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
