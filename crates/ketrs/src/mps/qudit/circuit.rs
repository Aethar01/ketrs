//! Mixed-dimension qudit quantum circuits (`QuditCircuit`), runnable on any
//! qudit engine ([`QuditStatevector`](super::QuditStatevector) or
//! [`QuditMps`](super::QuditMps)).

use super::mpo::QuditMpo;
use crate::error::Error;
use crate::mps::linalg::{hermitian_evd, symmetric_evd_f64};
use faer::Mat;
use num_complex::Complex64 as C64;
use std::f64::consts::TAU;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

/// One operation in a [`QuditCircuit`].
#[derive(Clone, Debug)]
pub enum QuditOp {
    /// Single-qudit unitary on `site`, stored row-major as `d × d`.
    OneSite {
        /// Target site index.
        site: usize,
        /// Row-major `d_site × d_site` unitary matrix.
        matrix: Vec<C64>,
    },
    /// Two-qudit unitary on `(a, b)` (`a != b`), stored row-major as
    /// `(d_a * d_b) × (d_a * d_b)` in basis order `|p_a, p_b⟩` (`p_a * d_b + p_b`).
    TwoSite {
        /// First site index (most significant in the gate matrix).
        a: usize,
        /// Second site index (least significant in the gate matrix).
        b: usize,
        /// Row-major `(d_a * d_b) × (d_a * d_b)` unitary matrix.
        matrix: Vec<C64>,
    },
    /// Continuous-time Hamiltonian evolution `exp(-i H time)` under a [`QuditMpo`].
    Evolve {
        /// Hamiltonian MPO (dims must match the circuit).
        mpo: QuditMpo,
        /// Evolution time `t`.
        time: f64,
        /// Optional TDVP step count hint for [`QuditMps`](super::QuditMps);
        /// `None` chooses automatically.
        steps: Option<usize>,
    },
}

/// A mixed-dimension qudit quantum circuit on `n` sites with local dimensions
/// `dims = [d_0, d_1, …, d_{n-1}]`.
///
/// Write the circuit once and execute it on any qudit backend:
/// - [`QuditStatevector::from_circuit`](super::QuditStatevector::from_circuit) for exact dense prototyping,
/// - [`QuditMps::from_circuit`](super::QuditMps::from_circuit) for scalable MPS simulation.
///
/// Builder methods mutate in place and return `&mut Self` so calls chain.
#[derive(Clone, Debug)]
pub struct QuditCircuit {
    dims: Vec<usize>,
    initial: Vec<usize>,
    ops: Vec<QuditOp>,
}

impl QuditCircuit {
    /// Create an empty circuit on sites with local dimensions `dims`, starting
    /// in the computational basis state `|0, …, 0⟩`.
    pub fn new(dims: Vec<usize>) -> Result<Self, Error> {
        if dims.is_empty() {
            return Err(Error::InvalidArgument(
                "QuditCircuit requires at least one site".into(),
            ));
        }
        for (i, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(Error::InvalidArgument(format!(
                    "site {i} has dimension 0; dimensions must be >= 1"
                )));
            }
        }
        let n = dims.len();
        Ok(QuditCircuit {
            dims,
            initial: vec![0; n],
            ops: Vec::new(),
        })
    }

    /// Number of sites in the circuit.
    pub fn n_sites(&self) -> usize {
        self.dims.len()
    }

    /// Per-site local Hilbert-space dimensions `d_i`.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Initial computational-basis indices `|initial[0], …, initial[n-1]⟩`.
    pub fn initial_basis(&self) -> &[usize] {
        &self.initial
    }

    /// Operations in execution order.
    pub fn ops(&self) -> &[QuditOp] {
        &self.ops
    }

    /// Number of operations in the circuit.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the circuit has no operations.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Set the initial computational-basis state `|indices[0], …, indices[n-1]⟩`.
    pub fn set_basis(&mut self, indices: Vec<usize>) -> Result<&mut Self, Error> {
        if indices.len() != self.dims.len() {
            return Err(Error::InvalidArgument(format!(
                "basis length ({}) must match site count ({})",
                indices.len(),
                self.dims.len()
            )));
        }
        for (i, (&idx, &d)) in indices.iter().zip(&self.dims).enumerate() {
            if idx >= d {
                return Err(Error::InvalidArgument(format!(
                    "site {i} basis index {idx} out of range for dimension {d}"
                )));
            }
        }
        self.initial = indices;
        Ok(self)
    }

    /// Generalized Pauli-X / cyclic shift gate `X^k |j⟩ = |(j + k) mod d⟩`.
    pub fn shift(&mut self, site: usize, k: isize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        let shift = k.rem_euclid(d as isize) as usize;
        let mut m = vec![ZERO; d * d];
        for j in 0..d {
            m[((j + shift) % d) * d + j] = ONE;
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Generalized Pauli-X (`shift(site, 1)`). Reduces to standard `X` for `d = 2`.
    pub fn x(&mut self, site: usize) -> Result<&mut Self, Error> {
        self.shift(site, 1)
    }

    /// Generalized Pauli-Z / clock gate `Z^k |j⟩ = exp(2πi k j / d) |j⟩`.
    pub fn clock(&mut self, site: usize, k: isize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        let mut m = vec![ZERO; d * d];
        for j in 0..d {
            let phase = TAU * (k as f64) * (j as f64) / (d as f64);
            m[j * d + j] = snap_real_imag(C64::cis(phase));
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Generalized Pauli-Z (`clock(site, 1)`). Reduces to standard `Z` for `d = 2`.
    pub fn z(&mut self, site: usize) -> Result<&mut Self, Error> {
        self.clock(site, 1)
    }

    /// Single-qudit discrete Fourier transform `F_{jk} = exp(2πi j k / d) / √d`.
    /// Reduces to Hadamard `H` for `d = 2`.
    pub fn dft(&mut self, site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        let inv_sqrt = 1.0 / (d as f64).sqrt();
        let mut m = vec![ZERO; d * d];
        for j in 0..d {
            for k in 0..d {
                let phase = TAU * (j * k) as f64 / (d as f64);
                m[j * d + k] = snap_real_imag(C64::cis(phase) * inv_sqrt);
            }
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Generalized Hadamard (`dft(site)`). Reduces to standard `H` for `d = 2`.
    pub fn h(&mut self, site: usize) -> Result<&mut Self, Error> {
        self.dft(site)
    }

    /// Spin-`s` rotation `exp(-i θ S_x)` (`s = (d - 1)/2`). Matches qubit `RX(θ)` for `d = 2`.
    pub fn rx(&mut self, theta: f64, site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        if !theta.is_finite() {
            return Err(Error::InvalidArgument("theta must be finite".into()));
        }
        let s = (d as f64 - 1.0) / 2.0;
        let mut sx = Mat::<f64>::zeros(d, d);
        for k in 0..d.saturating_sub(1) {
            let mv = s - (k as f64 + 1.0);
            let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
            sx[(k, k + 1)] = c;
            sx[(k + 1, k)] = c;
        }
        let (vals, vecs) = symmetric_evd_f64(sx.as_ref());
        let mut m = vec![ZERO; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = ZERO;
                for k in 0..d {
                    acc += C64::cis(-theta * vals[k]) * (vecs[(i, k)] * vecs[(j, k)]);
                }
                m[i * d + j] = snap_real_imag(acc);
            }
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Spin-`s` rotation `exp(-i θ S_y)` (`s = (d - 1)/2`). Strictly real
    /// orthogonal; matches qubit `RY(θ)` for `d = 2`.
    pub fn ry(&mut self, theta: f64, site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        if !theta.is_finite() {
            return Err(Error::InvalidArgument("theta must be finite".into()));
        }
        let s = (d as f64 - 1.0) / 2.0;
        let mut sy = Mat::<C64>::zeros(d, d);
        for k in 0..d.saturating_sub(1) {
            let mv = s - (k as f64 + 1.0);
            let c = 0.5 * (s * (s + 1.0) - mv * (mv + 1.0)).sqrt();
            sy[(k, k + 1)] = C64::new(0.0, -c);
            sy[(k + 1, k)] = C64::new(0.0, c);
        }
        let (vals, vecs) = hermitian_evd(sy.as_ref());
        let mut m = vec![ZERO; d * d];
        for i in 0..d {
            for j in 0..d {
                let mut acc = ZERO;
                for k in 0..d {
                    acc += vecs[(i, k)] * C64::cis(-theta * vals[k]) * vecs[(j, k)].conj();
                }
                // exp(-i θ S_y) is strictly real orthogonal.
                m[i * d + j] = C64::new(acc.re, 0.0);
            }
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Spin-`s` rotation `exp(-i θ S_z)` (`s = (d - 1)/2`). Matches qubit `RZ(θ)` for `d = 2`.
    pub fn rz(&mut self, theta: f64, site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        if !theta.is_finite() {
            return Err(Error::InvalidArgument("theta must be finite".into()));
        }
        let s = (d as f64 - 1.0) / 2.0;
        let mut m = vec![ZERO; d * d];
        for j in 0..d {
            let mv = s - j as f64;
            m[j * d + j] = snap_real_imag(C64::cis(-theta * mv));
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Diagonal phase gate `diag(e^{i phases[0]}, …, e^{i phases[d-1]})`.
    pub fn phase(&mut self, phases: &[f64], site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        if phases.len() != d {
            return Err(Error::InvalidArgument(format!(
                "phase gate on site {site} expected {d} phases, got {}",
                phases.len()
            )));
        }
        if phases.iter().any(|p| !p.is_finite()) {
            return Err(Error::InvalidArgument("phases must be finite".into()));
        }
        let mut m = vec![ZERO; d * d];
        for (j, &p) in phases.iter().enumerate() {
            m[j * d + j] = snap_real_imag(C64::cis(p));
        }
        self.ops.push(QuditOp::OneSite { site, matrix: m });
        Ok(self)
    }

    /// Arbitrary single-qudit unitary `matrix` (row-major `d_site × d_site`).
    pub fn unitary(&mut self, matrix: Vec<C64>, site: usize) -> Result<&mut Self, Error> {
        let d = self.site_dim(site)?;
        check_unitary(&matrix, d, "single-qudit gate")?;
        self.ops.push(QuditOp::OneSite { site, matrix });
        Ok(self)
    }

    /// Generalized controlled-shift `|c, t⟩ → |c, (t + k·c) mod d_t⟩`.
    /// Reduces to standard `CX` when `d_c = d_t = 2` and `k = 1`.
    pub fn cshift(&mut self, control: usize, target: usize, k: isize) -> Result<&mut Self, Error> {
        let (dc, dt) = self.pair_dims(control, target)?;
        let dim = dc * dt;
        let mut m = vec![ZERO; dim * dim];
        for c in 0..dc {
            let sh = (k * c as isize).rem_euclid(dt as isize) as usize;
            for t in 0..dt {
                let col = c * dt + t;
                let row = c * dt + ((t + sh) % dt);
                m[row * dim + col] = ONE;
            }
        }
        self.ops.push(QuditOp::TwoSite {
            a: control,
            b: target,
            matrix: m,
        });
        Ok(self)
    }

    /// Generalized controlled-X (`cshift(control, target, 1)`).
    pub fn cx(&mut self, control: usize, target: usize) -> Result<&mut Self, Error> {
        self.cshift(control, target, 1)
    }

    /// Generalized controlled-Z `|c, t⟩ → exp(2πi c t / d_t) |c, t⟩`.
    /// Reduces to standard `CZ` when `d_c = d_t = 2`.
    pub fn cz(&mut self, control: usize, target: usize) -> Result<&mut Self, Error> {
        let dt = self.site_dim(target)?;
        self.cphase(TAU / dt as f64, control, target)
    }

    /// Controlled phase `|c, t⟩ → exp(i θ c t) |c, t⟩`.
    /// Reduces to standard `CP(θ)` when `d_c = d_t = 2`.
    pub fn cphase(
        &mut self,
        theta: f64,
        control: usize,
        target: usize,
    ) -> Result<&mut Self, Error> {
        if !theta.is_finite() {
            return Err(Error::InvalidArgument("theta must be finite".into()));
        }
        let (dc, dt) = self.pair_dims(control, target)?;
        let dim = dc * dt;
        let mut m = vec![ZERO; dim * dim];
        for c in 0..dc {
            for t in 0..dt {
                let idx = c * dt + t;
                m[idx * dim + idx] = snap_real_imag(C64::cis(theta * (c * t) as f64));
            }
        }
        self.ops.push(QuditOp::TwoSite {
            a: control,
            b: target,
            matrix: m,
        });
        Ok(self)
    }

    /// Swap two sites of equal local dimension (`d_a == d_b`).
    pub fn swap(&mut self, a: usize, b: usize) -> Result<&mut Self, Error> {
        let (da, db) = self.pair_dims(a, b)?;
        if da != db {
            return Err(Error::InvalidArgument(format!(
                "swap requires equal site dimensions, got d[{a}]={da} and d[{b}]={db}"
            )));
        }
        let dim = da * db;
        let mut m = vec![ZERO; dim * dim];
        for pa in 0..da {
            for pb in 0..db {
                let col = pa * db + pb;
                let row = pb * da + pa;
                m[row * dim + col] = ONE;
            }
        }
        self.ops.push(QuditOp::TwoSite { a, b, matrix: m });
        Ok(self)
    }

    /// Arbitrary two-qudit unitary on `(a, b)` (`a != b`), row-major
    /// `(d_a * d_b) × (d_a * d_b)` in basis order `|p_a, p_b⟩`.
    pub fn two_site_unitary(
        &mut self,
        matrix: Vec<C64>,
        a: usize,
        b: usize,
    ) -> Result<&mut Self, Error> {
        let (da, db) = self.pair_dims(a, b)?;
        check_unitary(&matrix, da * db, "two-qudit gate")?;
        self.ops.push(QuditOp::TwoSite { a, b, matrix });
        Ok(self)
    }

    /// Continuous-time Hamiltonian evolution `exp(-i H time)` under `mpo`.
    ///
    /// - On [`QuditStatevector`](super::QuditStatevector), evolves via exact
    ///   matrix-free Krylov exponentiation.
    /// - On [`QuditMps`](super::QuditMps), evolves via auto-configured TDVP
    ///   (picking `steps` automatically when `None`).
    pub fn evolve(
        &mut self,
        mpo: QuditMpo,
        time: f64,
        steps: Option<usize>,
    ) -> Result<&mut Self, Error> {
        if mpo.site_dims() != self.dims {
            return Err(Error::InvalidArgument(format!(
                "MPO site_dims {:?} do not match circuit dims {:?}",
                mpo.site_dims(),
                self.dims
            )));
        }
        if !time.is_finite() {
            return Err(Error::InvalidArgument("time must be finite".into()));
        }
        if let Some(s) = steps
            && s == 0
        {
            return Err(Error::InvalidArgument("steps must be at least 1".into()));
        }
        self.ops.push(QuditOp::Evolve { mpo, time, steps });
        Ok(self)
    }

    /// Append every operation of `other` (must have identical `dims`).
    pub fn extend(&mut self, other: &QuditCircuit) -> Result<&mut Self, Error> {
        if self.dims != other.dims {
            return Err(Error::InvalidArgument(format!(
                "cannot extend circuit of dims {:?} with dims {:?}",
                self.dims, other.dims
            )));
        }
        self.ops.extend(other.ops.iter().cloned());
        Ok(self)
    }

    /// Return the adjoint (inverse) circuit (reverses operations and takes
    /// conjugate transposes / negative evolution times).
    pub fn inverse(&self) -> Self {
        let ops = self
            .ops
            .iter()
            .rev()
            .map(|op| match op {
                QuditOp::OneSite { site, matrix } => {
                    let d = self.dims[*site];
                    QuditOp::OneSite {
                        site: *site,
                        matrix: adjoint_square(matrix, d),
                    }
                }
                QuditOp::TwoSite { a, b, matrix } => {
                    let dim = self.dims[*a] * self.dims[*b];
                    QuditOp::TwoSite {
                        a: *a,
                        b: *b,
                        matrix: adjoint_square(matrix, dim),
                    }
                }
                QuditOp::Evolve { mpo, time, steps } => QuditOp::Evolve {
                    mpo: mpo.clone(),
                    time: -*time,
                    steps: *steps,
                },
            })
            .collect();
        QuditCircuit {
            dims: self.dims.clone(),
            initial: self.initial.clone(),
            ops,
        }
    }

    fn site_dim(&self, site: usize) -> Result<usize, Error> {
        self.dims.get(site).copied().ok_or_else(|| {
            Error::InvalidArgument(format!(
                "site {site} out of range for {} sites",
                self.dims.len()
            ))
        })
    }

    fn pair_dims(&self, a: usize, b: usize) -> Result<(usize, usize), Error> {
        let da = self.site_dim(a)?;
        let db = self.site_dim(b)?;
        if a == b {
            return Err(Error::InvalidArgument(format!(
                "two-qudit gate requires distinct sites, got ({a}, {b})"
            )));
        }
        Ok((da, db))
    }
}

fn snap_real_imag(c: C64) -> C64 {
    let re = if c.re.abs() < 1e-15 { 0.0 } else { c.re };
    let im = if c.im.abs() < 1e-15 { 0.0 } else { c.im };
    C64::new(re, im)
}

fn adjoint_square(m: &[C64], d: usize) -> Vec<C64> {
    let mut out = vec![ZERO; d * d];
    for i in 0..d {
        for j in 0..d {
            out[j * d + i] = m[i * d + j].conj();
        }
    }
    out
}

pub(crate) fn check_unitary(m: &[C64], d: usize, label: &str) -> Result<(), Error> {
    if m.len() != d * d {
        return Err(Error::InvalidArgument(format!(
            "{label} expected {} entries ({d}×{d}), got {}",
            d * d,
            m.len()
        )));
    }
    if m.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
        return Err(Error::InvalidArgument(format!(
            "{label} contains non-finite entries"
        )));
    }
    // Check U† U = I to 1e-9.
    for i in 0..d {
        for j in 0..d {
            let mut sum = ZERO;
            for k in 0..d {
                sum += m[k * d + i].conj() * m[k * d + j];
            }
            let target = if i == j { ONE } else { ZERO };
            if (sum - target).norm() > 1e-9 {
                return Err(Error::InvalidArgument(format!(
                    "{label} matrix is not unitary: (U†U)[{i},{j}] = {sum}"
                )));
            }
        }
    }
    Ok(())
}
