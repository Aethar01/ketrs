use super::super::arg::Arg;
use super::super::circuit::{Measurement, ModeCircuit, ModeOp};
use super::super::gate::{ModeGate, TwoModeGate};
use super::super::noise::CvChannel;
use super::super::state::ModeState;
use super::schedule::compute_last_use_scheduled;
use super::{WINDOW_PAR_MIN_SHOTS, norm_f64_bits};
use crate::error::Error;
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Binomial, Distribution};
use rayon::prelude::*;
use std::collections::HashMap;

/// Maximum total photon number `S = n_a + n_b` cached in flat per-angle CDF
/// tables for static beam splitters in [`CompiledMarkovPlan`].
const MARKOV_CACHE_MAX_S: usize = 12;

/// Number of `f64` entries in a flat CDF table covering `0 <= s <= max_s`,
/// where sector `s` stores `(s + 1) × (s + 1)` CDF values.
#[inline]
const fn markov_table_offset(s: usize, n_a: usize) -> usize {
    s * (s + 1) * (2 * s + 1) / 6 + n_a * (s + 1)
}

const MARKOV_TABLE_LEN: usize =
    (MARKOV_CACHE_MAX_S + 1) * (MARKOV_CACHE_MAX_S + 2) * (2 * MARKOV_CACHE_MAX_S + 3) / 6;

struct MarkovBsTable {
    /// Energy transmissivity `T = cos²(θ) ∈ (0, 1)`.
    t: f64,
    /// Energy reflectivity `R = sin²(θ) ∈ (0, 1)` (stored separately to avoid
    /// `1 - T` cancellation when `θ` is small).
    r: f64,
    /// Flat CDF rows for all `s = n_a + n_b <= MARKOV_CACHE_MAX_S`, `0 <= n_a <= s`.
    cdfs: Vec<f64>,
}

impl MarkovBsTable {
    fn new(t: f64, r: f64) -> Self {
        let mut cdfs = vec![0.0f64; MARKOV_TABLE_LEN];
        let mut scratch = BsPmfScratch::default();
        let mut pmf = Vec::with_capacity(MARKOV_CACHE_MAX_S + 1);
        for s in 0..=MARKOV_CACHE_MAX_S {
            let s1 = s + 1;
            for n_a in 0..=s {
                let n_b = s - n_a;
                bs_fock_pmf(n_a, n_b, t, r, &mut pmf, &mut scratch);
                let off = markov_table_offset(s, n_a);
                let mut acc = 0.0;
                for (k, &p) in pmf.iter().enumerate() {
                    acc += p;
                    cdfs[off + k] = acc;
                }
                cdfs[off + s1 - 1] = 1.0;
            }
        }
        MarkovBsTable { t, r, cdfs }
    }
}

#[derive(Default)]
pub(super) struct BsPmfScratch {
    a: Vec<f64>,
    e: Vec<f64>,
    d_plus: Vec<f64>,
    d_minus: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    z: Vec<f64>,
    pmf: Vec<f64>,
}

impl BsPmfScratch {
    fn ensure_len(&mut self, len: usize, s: usize) {
        if self.a.len() < len {
            self.a.resize(len, 0.0);
            self.d_plus.resize(len, 0.0);
            self.d_minus.resize(len, 0.0);
            self.z.resize(len, 0.0);
        }
        if self.e.len() < s {
            self.e.resize(s, 0.0);
            self.l.resize(s, 0.0);
            self.u.resize(s, 0.0);
        }
    }
}

/// Fill `out` (length `s + 1`) with the exact overflow-free Binomial(s, p) PMF
/// where `q = 1 - p`.
fn binomial_pmf_into(s: usize, p: f64, q: f64, out: &mut [f64]) {
    let mode = ((((s + 1) as f64) * p).floor() as usize).min(s);
    out[mode] = 1.0;
    let ratio_up = p / q;
    for k in (mode + 1)..=s {
        out[k] = out[k - 1] * ((s - k + 1) as f64 / k as f64) * ratio_up;
    }
    let ratio_dn = q / p;
    for k in (0..mode).rev() {
        out[k] = out[k + 1] * ((k + 1) as f64 / (s - k) as f64) * ratio_dn;
    }
    let sum: f64 = out.iter().sum();
    let inv = 1.0 / sum;
    for v in out.iter_mut() {
        *v *= inv;
    }
}

/// Compute forward `LDLᵀ` and backward `UDUᵀ` factorizations of the shifted
/// symmetric tridiagonal matrix `(a, e)` and return the optimal twist index
/// minimizing `|γ_k| = |d_plus[k] + d_minus[k] - a[k]|`.
fn factor_twisted_tridiag(
    a: &[f64],
    e: &[f64],
    d_plus: &mut [f64],
    d_minus: &mut [f64],
    l: &mut [f64],
    u: &mut [f64],
) -> usize {
    const ZERO_PIVOT: f64 = 1e-120;
    let len = a.len();
    let s = e.len();

    // Forward LDL^T pass.
    d_plus[0] = a[0];
    for k in 0..s {
        let dp = d_plus[k];
        if dp.is_infinite() {
            l[k] = 0.0;
            d_plus[k + 1] = a[k + 1];
        } else if dp.abs() > ZERO_PIVOT {
            let lk = e[k] / dp;
            l[k] = lk;
            d_plus[k + 1] = a[k + 1] - e[k] * lk;
        } else {
            l[k] = f64::INFINITY;
            d_plus[k + 1] = f64::INFINITY;
        }
    }

    // Backward UDU^T pass.
    d_minus[s] = a[s];
    for k in (1..=s).rev() {
        let dm = d_minus[k];
        if dm.is_infinite() {
            u[k - 1] = 0.0;
            d_minus[k - 1] = a[k - 1];
        } else if dm.abs() > ZERO_PIVOT {
            let uk = e[k - 1] / dm;
            u[k - 1] = uk;
            d_minus[k - 1] = a[k - 1] - e[k - 1] * uk;
        } else {
            u[k - 1] = f64::INFINITY;
            d_minus[k - 1] = f64::INFINITY;
        }
    }

    // Choose twist index minimizing |γ_k| = |d_plus[k] + d_minus[k] - a[k]|.
    let mut r_idx = 0usize;
    let mut best_gamma = f64::INFINITY;
    for k in 0..len {
        let dp = d_plus[k];
        let dm = d_minus[k];
        if dp.is_finite() && dm.is_finite() {
            let g = (dp + dm - a[k]).abs();
            if g < best_gamma {
                best_gamma = g;
                r_idx = k;
            }
        }
    }
    r_idx
}

/// Reconstruct eigenvector `z` outward from twist index `r_idx` with dynamic
/// rescaling to prevent overflow even for extreme photon numbers.
fn reconstruct_twisted_eigenvector(r_idx: usize, e: &[f64], l: &[f64], u: &[f64], z: &mut [f64]) {
    let len = z.len();
    z[r_idx] = 1.0;
    for k in (0..r_idx).rev() {
        let val = if l[k].is_finite() {
            -l[k] * z[k + 1]
        } else {
            -(e[k + 1] / e[k]) * z[k + 2]
        };
        z[k] = val;
        if val.abs() > 1e100 {
            let scale = 1.0 / val.abs();
            for v in &mut z[k..=r_idx] {
                *v *= scale;
            }
        }
    }
    for k in (r_idx + 1)..len {
        let val = if u[k - 1].is_finite() {
            -u[k - 1] * z[k - 1]
        } else {
            -(e[k - 2] / e[k - 1]) * z[k - 2]
        };
        z[k] = val;
        if val.abs() > 1e100 {
            let scale = 1.0 / val.abs();
            for v in &mut z[..=k] {
                *v *= scale;
            }
        }
    }
}

/// Fill `out` (length `n_a + n_b + 1`) with the exact beam-splitter transition
/// probabilities `P(k | n_a, n_b, θ) = |⟨k, S - k | BS(θ, φ) | n_a, n_b⟩|²`
/// where `t = cos²(θ)`, `r = sin²(θ)`, `t + r = 1`, and `S = n_a + n_b`.
///
/// Uses an overflow-free `O(S)` twisted `LDLᵀ / UDUᵀ` factorization of the
/// rotated Schwinger angular-momentum tridiagonal operator `2(H - λI)`, whose
/// eigenvalues are exact integers separated by 2.
pub(super) fn bs_fock_pmf(
    n_a: usize,
    n_b: usize,
    t: f64,
    r: f64,
    out: &mut Vec<f64>,
    ws: &mut BsPmfScratch,
) {
    let s = n_a + n_b;
    let len = s + 1;
    out.clear();
    out.resize(len, 0.0);

    if s == 0 {
        out[0] = 1.0;
        return;
    }
    let t = t.clamp(0.0, 1.0);
    let r = r.clamp(0.0, 1.0);
    if r <= 1e-30 {
        out[n_a] = 1.0;
        return;
    }
    if t <= 1e-30 {
        out[n_b] = 1.0;
        return;
    }

    // Exact overflow-free Binomial PMF when one input mode is vacuum.
    if n_a == 0 || n_b == 0 {
        let (p, q) = if n_b == 0 { (t, r) } else { (r, t) };
        binomial_pmf_into(s, p, q, out);
        return;
    }

    // Special O(1) closed form for Hong-Ou-Mandel (1, 1).
    if n_a == 1 && n_b == 1 {
        let p0 = 2.0 * t * r;
        let d = t - r;
        out[0] = p0;
        out[1] = d * d;
        out[2] = p0;
        return;
    }

    // General n_a >= 1, n_b >= 1: twisted factorization of 2(H - λI), where
    // H = cos(2θ) J_z + sin(2θ) J_x, λ = (n_a - n_b)/2, gap = 2.0.
    let cos2t = t - r;
    let sin2t = 2.0 * (t * r).sqrt();
    let diff = (n_a as f64) - (n_b as f64);

    ws.ensure_len(len, s);
    let a = &mut ws.a[..len];
    let e = &mut ws.e[..s];
    let d_plus = &mut ws.d_plus[..len];
    let d_minus = &mut ws.d_minus[..len];
    let l = &mut ws.l[..s];
    let u = &mut ws.u[..s];
    let z = &mut ws.z[..len];

    for (k, ak) in a.iter_mut().enumerate() {
        *ak = ((2 * k) as f64 - (s as f64)) * cos2t - diff;
    }
    for (k, ek) in e.iter_mut().enumerate() {
        *ek = sin2t * (((k + 1) * (s - k)) as f64).sqrt();
    }

    let r_idx = factor_twisted_tridiag(a, e, d_plus, d_minus, l, u);
    reconstruct_twisted_eigenvector(r_idx, e, l, u, z);

    let max_abs = z.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 || !max_abs.is_finite() {
        out[n_a] = 1.0;
        return;
    }
    let inv_max = 1.0 / max_abs;
    let mut sum = 0.0;
    for (dst, &zk) in out.iter_mut().zip(z.iter()) {
        let s_val = zk * inv_max;
        let p = s_val * s_val;
        *dst = p;
        sum += p;
    }
    let inv_sum = 1.0 / sum;
    for p in out.iter_mut() {
        *p *= inv_sum;
    }
}

#[inline]
pub(super) fn sample_binomial(n: usize, p: f64, rng: &mut StdRng) -> usize {
    if n == 0 || !p.is_finite() || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    if n > 32
        && let Ok(dist) = Binomial::new(n as u64, p)
    {
        return dist.sample(rng) as usize;
    }
    let mut k = 0usize;
    for _ in 0..n {
        if rng.random::<f64>() < p {
            k += 1;
        }
    }
    k
}

#[inline]
fn sample_bs_fock_static(
    n_a: usize,
    n_b: usize,
    table: &MarkovBsTable,
    ws: &mut BsPmfScratch,
    rng: &mut StdRng,
) -> usize {
    let s = n_a + n_b;
    if s == 0 {
        return 0;
    }
    if n_b == 0 {
        return if table.r < 0.5 {
            n_a - sample_binomial(n_a, table.r, rng)
        } else {
            sample_binomial(n_a, table.t, rng)
        };
    }
    if n_a == 0 {
        return if table.t < 0.5 {
            n_b - sample_binomial(n_b, table.t, rng)
        } else {
            sample_binomial(n_b, table.r, rng)
        };
    }
    if n_a == 1 && n_b == 1 {
        let p0 = 2.0 * table.t * table.r;
        let u = rng.random::<f64>();
        return if u < p0 {
            0
        } else if u < 1.0 - p0 {
            1
        } else {
            2
        };
    }
    if s <= MARKOV_CACHE_MAX_S {
        let off = markov_table_offset(s, n_a);
        let cdf = &table.cdfs[off..off + s + 1];
        let u = rng.random::<f64>();
        for (k, &c) in cdf.iter().enumerate() {
            if u < c {
                return k;
            }
        }
        return s;
    }
    sample_bs_fock_dynamic(n_a, n_b, table.t, table.r, ws, rng)
}

fn sample_bs_fock_dynamic(
    n_a: usize,
    n_b: usize,
    t: f64,
    r: f64,
    ws: &mut BsPmfScratch,
    rng: &mut StdRng,
) -> usize {
    let s = n_a + n_b;
    if s == 0 {
        return 0;
    }
    let t = t.clamp(0.0, 1.0);
    let r = r.clamp(0.0, 1.0);
    if r <= 1e-30 {
        return n_a;
    }
    if t <= 1e-30 {
        return n_b;
    }
    if n_b == 0 {
        return if r < 0.5 {
            n_a - sample_binomial(n_a, r, rng)
        } else {
            sample_binomial(n_a, t, rng)
        };
    }
    if n_a == 0 {
        return if t < 0.5 {
            n_b - sample_binomial(n_b, t, rng)
        } else {
            sample_binomial(n_b, r, rng)
        };
    }
    if n_a == 1 && n_b == 1 {
        let p0 = 2.0 * t * r;
        let u = rng.random::<f64>();
        return if u < p0 {
            0
        } else if u < 1.0 - p0 {
            1
        } else {
            2
        };
    }
    let mut pmf = std::mem::take(&mut ws.pmf);
    bs_fock_pmf(n_a, n_b, t, r, &mut pmf, ws);
    let u = rng.random::<f64>();
    let mut cum = 0.0;
    let mut chosen = s;
    for (k, &p) in pmf.iter().enumerate() {
        cum += p;
        if u < cum {
            chosen = k;
            break;
        }
    }
    ws.pmf = pmf;
    chosen
}

enum MarkovOp {
    SetSlot {
        slot: u32,
        count: usize,
    },
    Swap {
        slot_a: u32,
        slot_b: u32,
    },
    BeamSplitterStatic {
        slot_a: u32,
        slot_b: u32,
        table_idx: u32,
    },
    BeamSplitterDynamic {
        slot_a: u32,
        slot_b: u32,
        theta: Arg,
    },
    Loss {
        slot: u32,
        eta: f64,
    },
    MeasurePnr {
        slot: u32,
        threshold: bool,
        result_slot: u32,
    },
}

pub(super) struct CompiledMarkovPlan {
    n_slots: usize,
    n_results: usize,
    bs_tables: Vec<MarkovBsTable>,
    ops: Vec<MarkovOp>,
}

struct MarkovWorkspace {
    counts: Vec<usize>,
    bs_scratch: BsPmfScratch,
}

impl MarkovWorkspace {
    fn new(plan: &CompiledMarkovPlan) -> Self {
        MarkovWorkspace {
            counts: vec![0usize; plan.n_slots],
            bs_scratch: BsPmfScratch::default(),
        }
    }
}

struct MarkovCompiler {
    init_counts: Vec<usize>,
    mode_slot: Vec<Option<u32>>,
    free_slots: Vec<u32>,
    n_slots: usize,
    ever_initialized: Vec<bool>,
    entangled_partner: Vec<Option<usize>>,
    bs_tables: Vec<MarkovBsTable>,
    bs_cache: HashMap<(u64, u64), u32>,
    ops: Vec<MarkovOp>,
}

impl MarkovCompiler {
    fn new(init_counts: Vec<usize>, n_ops: usize) -> Self {
        let m = init_counts.len();
        MarkovCompiler {
            init_counts,
            mode_slot: vec![None; m],
            free_slots: Vec::new(),
            n_slots: 0,
            ever_initialized: vec![false; m],
            entangled_partner: vec![None; m],
            bs_tables: Vec::new(),
            bs_cache: HashMap::new(),
            ops: Vec::with_capacity(n_ops * 2),
        }
    }

    fn alloc_slot(&mut self, mode: usize) -> u32 {
        if let Some(slot) = self.mode_slot[mode] {
            return slot;
        }
        let slot = if let Some(s) = self.free_slots.pop() {
            s
        } else {
            let s = self.n_slots as u32;
            self.n_slots += 1;
            s
        };
        self.mode_slot[mode] = Some(slot);
        let count = if !self.ever_initialized[mode] {
            self.ever_initialized[mode] = true;
            self.init_counts[mode]
        } else {
            0
        };
        self.ops.push(MarkovOp::SetSlot { slot, count });
        slot
    }

    fn take_slot(&mut self, mode: usize) -> u32 {
        let slot = self.alloc_slot(mode);
        self.mode_slot[mode] = None;
        slot
    }

    fn collapse_mode(&mut self, mode: usize) {
        if let Some(partner) = self.entangled_partner[mode].take() {
            self.entangled_partner[partner] = None;
        }
    }

    fn get_bs_table(&mut self, t: f64, r: f64) -> u32 {
        let key = (norm_f64_bits(t), norm_f64_bits(r));
        *self.bs_cache.entry(key).or_insert_with(|| {
            let idx = self.bs_tables.len() as u32;
            self.bs_tables.push(MarkovBsTable::new(t, r));
            idx
        })
    }

    fn compile_static_bs(&mut self, a: usize, b: usize, t: f64, r: f64, normalize: bool) -> bool {
        let slot_a = self.alloc_slot(a);
        let slot_b = self.alloc_slot(b);
        if r <= 1e-30 {
            // Identity on Fock probabilities and creates no entanglement.
            return true;
        }
        if self.entangled_partner[a].is_some() || self.entangled_partner[b].is_some() {
            return false;
        }
        if t <= 1e-30 {
            self.ops.push(MarkovOp::Swap { slot_a, slot_b });
            return true;
        }
        self.entangled_partner[a] = Some(b);
        self.entangled_partner[b] = Some(a);
        let (t_eff, r_eff) = if normalize {
            let inv = 1.0 / (t + r);
            (t * inv, r * inv)
        } else {
            (t, r)
        };
        let table_idx = self.get_bs_table(t_eff, r_eff);
        self.ops.push(MarkovOp::BeamSplitterStatic {
            slot_a,
            slot_b,
            table_idx,
        });
        true
    }

    fn compile_two_mode_gate(
        &mut self,
        gate: &TwoModeGate,
        modes: [usize; 2],
    ) -> Result<bool, Error> {
        let [a, b] = modes;
        if a == b {
            return Err(Error::InvalidArgument(format!(
                "mode {a} used more than once"
            )));
        }
        match *gate {
            TwoModeGate::CrossKerr { .. } => {
                // Diagonal in the Fock basis: phase-only.
                Ok(true)
            }
            TwoModeGate::BeamSplitter { theta, .. } => {
                if let Some(tv) = theta.value() {
                    let (sv, cv) = tv.sin_cos();
                    let t = (cv * cv).clamp(0.0, 1.0);
                    let r = (sv * sv).clamp(0.0, 1.0);
                    Ok(self.compile_static_bs(a, b, t, r, false))
                } else {
                    if self.entangled_partner[a].is_some() || self.entangled_partner[b].is_some() {
                        return Ok(false);
                    }
                    let slot_a = self.alloc_slot(a);
                    let slot_b = self.alloc_slot(b);
                    self.entangled_partner[a] = Some(b);
                    self.entangled_partner[b] = Some(a);
                    self.ops.push(MarkovOp::BeamSplitterDynamic {
                        slot_a,
                        slot_b,
                        theta,
                    });
                    Ok(true)
                }
            }
            _ => Ok(false),
        }
    }

    fn compile_passive(&mut self, modes: &[usize], matrix: &[C64]) -> Result<bool, Error> {
        let k = modes.len();
        if matrix.len() != k * k {
            return Err(Error::InvalidArgument(format!(
                "passive block on {k} modes needs {} entries, got {}",
                k * k,
                matrix.len()
            )));
        }
        for (i, &gm) in modes.iter().enumerate() {
            if modes[..i].contains(&gm) {
                return Err(Error::InvalidArgument(format!(
                    "mode {gm} used more than once"
                )));
            }
        }
        if k <= 1 {
            // 0- or 1-mode passive block is just a diagonal phase.
            Ok(true)
        } else if k == 2 {
            let t = matrix[0].norm_sqr().clamp(0.0, 1.0);
            let r = matrix[2].norm_sqr().clamp(0.0, 1.0);
            Ok(self.compile_static_bs(modes[0], modes[1], t, r, true))
        } else {
            Ok(false)
        }
    }

    fn compile_channel(&mut self, channel: &CvChannel, mode: usize) -> Result<bool, Error> {
        channel.validate()?;
        match *channel {
            CvChannel::Loss { eta }
            | CvChannel::ThermalLoss {
                eta,
                mean_photons: 0.0,
            } => {
                if eta < 1.0 {
                    let slot = self.alloc_slot(mode);
                    self.ops.push(MarkovOp::Loss { slot, eta });
                }
                Ok(true)
            }
            CvChannel::Dephasing { .. } => {
                // Random Fock-diagonal phase: no effect on Fock probabilities.
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn compile_measure(&mut self, mode: usize, measurement: &Measurement, result: usize) -> bool {
        let threshold = match *measurement {
            Measurement::PhotonCount => false,
            Measurement::Threshold => true,
            _ => return false,
        };
        let slot = self.take_slot(mode);
        self.collapse_mode(mode);
        self.ops.push(MarkovOp::MeasurePnr {
            slot,
            threshold,
            result_slot: result as u32,
        });
        self.free_slots.push(slot);
        true
    }

    fn retire_modes(&mut self, op_modes: &[usize], last_use: &[Option<usize>], step: usize) {
        for &gm in op_modes {
            if last_use[gm] == Some(step)
                && let Some(slot) = self.mode_slot[gm].take()
            {
                self.collapse_mode(gm);
                self.free_slots.push(slot);
            }
        }
    }
}

impl CompiledMarkovPlan {
    /// Detect and compile a product-Fock / classical-Markov execution plan.
    ///
    /// Returns `Ok(Some(plan))` when every mode starts in a definite Fock state,
    /// every gate is a 2-mode passive beam splitter (or diagonal Fock phase gate
    /// `Rotation`, `Kerr`, `CrossKerr`, `Dephasing`, or pure `Loss`), every
    /// measurement is `PhotonCount` or `Threshold`, and no mode participating in
    /// a non-trivial beam splitter enters another entangling 2-mode gate before
    /// one of the two entangled modes is collapsed in the Fock basis (measured
    /// or retired).
    pub(super) fn try_compile(
        circuit: &ModeCircuit,
        order: &[usize],
    ) -> Result<Option<Self>, Error> {
        let m = circuit.n_modes();
        let mut init_counts = Vec::with_capacity(m);
        for s in circuit.inputs() {
            match *s {
                ModeState::Vacuum | ModeState::Thermal { mean_photons: 0.0 } => {
                    init_counts.push(0usize);
                }
                ModeState::Fock(n) => init_counts.push(n),
                _ => return Ok(None),
            }
        }

        let circuit_ops = circuit.ops();
        let last_use = compute_last_use_scheduled(m, circuit_ops, order);
        let mut compiler = MarkovCompiler::new(init_counts, circuit_ops.len());

        for (step, &orig_idx) in order.iter().enumerate() {
            let op = &circuit_ops[orig_idx];
            let op_modes = op.modes();
            for &mode in &op_modes {
                compiler.alloc_slot(mode);
            }

            let eligible = match op {
                ModeOp::Gate { gate, .. } => {
                    // Diagonal in the Fock basis: phase-only, no effect on Fock
                    // transition probabilities or collapsed Fock states.
                    matches!(*gate, ModeGate::Rotation { .. } | ModeGate::Kerr { .. })
                }
                ModeOp::TwoModeGate { gate, modes } => {
                    compiler.compile_two_mode_gate(gate, *modes)?
                }
                ModeOp::Passive { modes, matrix } => compiler.compile_passive(modes, matrix)?,
                ModeOp::Channel { channel, mode } => compiler.compile_channel(channel, *mode)?,
                ModeOp::Measure {
                    mode,
                    measurement,
                    result,
                } => {
                    if !compiler.compile_measure(*mode, measurement, *result) {
                        return Ok(None);
                    }
                    continue;
                }
            };
            if !eligible {
                return Ok(None);
            }

            compiler.retire_modes(&op_modes, &last_use, step);
        }

        Ok(Some(CompiledMarkovPlan {
            n_slots: compiler.n_slots,
            n_results: circuit.n_results(),
            bs_tables: compiler.bs_tables,
            ops: compiler.ops,
        }))
    }

    fn run_shot(&self, ws: &mut MarkovWorkspace, rng: &mut StdRng) -> Result<Vec<f64>, Error> {
        let mut results = vec![0.0f64; self.n_results];
        for op in &self.ops {
            match *op {
                MarkovOp::SetSlot { slot, count } => {
                    ws.counts[slot as usize] = count;
                }
                MarkovOp::Swap { slot_a, slot_b } => {
                    ws.counts.swap(slot_a as usize, slot_b as usize);
                }
                MarkovOp::BeamSplitterStatic {
                    slot_a,
                    slot_b,
                    table_idx,
                } => {
                    let na = ws.counts[slot_a as usize];
                    let nb = ws.counts[slot_b as usize];
                    let s = na + nb;
                    if s > 0 {
                        let k = sample_bs_fock_static(
                            na,
                            nb,
                            &self.bs_tables[table_idx as usize],
                            &mut ws.bs_scratch,
                            rng,
                        );
                        ws.counts[slot_a as usize] = k;
                        ws.counts[slot_b as usize] = s - k;
                    }
                }
                MarkovOp::BeamSplitterDynamic {
                    slot_a,
                    slot_b,
                    theta,
                } => {
                    let tv = theta.evaluate(&results)?;
                    if !tv.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward beam-splitter angle evaluated to non-finite value {tv}"
                        )));
                    }
                    let (sv, cv) = tv.sin_cos();
                    let t = (cv * cv).clamp(0.0, 1.0);
                    let r = (sv * sv).clamp(0.0, 1.0);
                    let na = ws.counts[slot_a as usize];
                    let nb = ws.counts[slot_b as usize];
                    let s = na + nb;
                    if s > 0 {
                        let k = sample_bs_fock_dynamic(na, nb, t, r, &mut ws.bs_scratch, rng);
                        ws.counts[slot_a as usize] = k;
                        ws.counts[slot_b as usize] = s - k;
                    }
                }
                MarkovOp::Loss { slot, eta } => {
                    let n = ws.counts[slot as usize];
                    if n > 0 {
                        ws.counts[slot as usize] = sample_binomial(n, eta, rng);
                    }
                }
                MarkovOp::MeasurePnr {
                    slot,
                    threshold,
                    result_slot,
                } => {
                    let k = ws.counts[slot as usize];
                    results[result_slot as usize] = if threshold {
                        if k > 0 { 1.0 } else { 0.0 }
                    } else {
                        k as f64
                    };
                }
            }
        }
        Ok(results)
    }

    pub(super) fn sample<R: Rng + ?Sized>(
        &self,
        shots: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if shots >= WINDOW_PAR_MIN_SHOTS {
            let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
            let min_len = (shots / (4 * rayon::current_num_threads())).max(1);
            seeds
                .into_par_iter()
                .with_min_len(min_len)
                .map_init(
                    || MarkovWorkspace::new(self),
                    |ws, seed| {
                        let mut local_rng = StdRng::seed_from_u64(seed);
                        self.run_shot(ws, &mut local_rng)
                    },
                )
                .collect()
        } else {
            let mut ws = MarkovWorkspace::new(self);
            let mut out = Vec::with_capacity(shots);
            for _ in 0..shots {
                let mut local_rng = StdRng::seed_from_u64(rng.random());
                out.push(self.run_shot(&mut ws, &mut local_rng)?);
            }
            Ok(out)
        }
    }
}
