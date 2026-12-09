//! Sliding-window (active-mode) exact trajectory sampler for local and
//! streaming CV circuits (e.g. time-bin loops, delay-line interferometers, and
//! 1D photonic chains).
//!
//! Performs static liveness analysis over [`ModeCircuit`] so each mode is
//! allocated into the active register only when first touched and freed
//! immediately upon destructive measurement (which resets it to vacuum) or
//! after its last operation. Memory and per-shot cost scale with `cutoff^W`
//! where `W` is the peak simultaneous active window width, rather than
//! `cutoff^n_modes`.

use super::arg::Arg;
use super::circuit::{Measurement, ModeCircuit, ModeOp};
use super::fixed_n::{
    DimTable, FixedNFockState, apply_cross_kerr_rec, apply_diagonal_one_mode,
    apply_two_mode_blocks_incremental, build_two_mode_blocks, build_two_mode_blocks_into,
    extend_two_mode_blocks_into, givens_decompose, visit_mode_occ,
};
use super::fock::{
    HeterodyneScratch, HomodyneScratch, PackedDiffBlocks, PackedSumBlocks, PrecompiledQuadProduct2,
    QUAD_DENSE_MAX_CUTOFF, QuadBases, QuadScratch, apply_amp_kraus_precompiled,
    apply_cross_kerr_slice, apply_dense_1_slice, apply_diagonal_1_slice,
    apply_diff_conserving_2_packed, apply_loss_kraus_precompiled,
    apply_quad_product_2_dynamic_slice, apply_quad_product_2_slice, apply_sum_conserving_2_packed,
    measure_heterodyne_and_drop, measure_homodyne_and_drop, measure_photons_and_drop,
    precompute_homodyne_grid,
};
use super::fock_ops::{
    QuadEigen, beam_splitter_blocks, beam_splitter_blocks_into, cached_quad_eigen,
    cubic_phase_matrix, cubic_phase_matrix_into, displacement_matrix, displacement_matrix_into,
    fock_sqrt_tables, quadratic_phase_matrix, quadratic_phase_matrix_into, squeezing_matrix_into,
    squeezing_parity_blocks, two_mode_squeezing_blocks, two_mode_squeezing_blocks_into,
};
use super::gate::{ModeGate, TwoModeGate};
use super::noise::{CvChannel, amp_kraus_diags, loss_kraus_diags};
use super::state::ModeState;
use crate::error::Error;
use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, MatMut, MatRef, Par};
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Binomial, Distribution, StandardNormal};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;

/// Minimum shot count for parallelising independent window trajectories.
const WINDOW_PAR_MIN_SHOTS: usize = 32;

/// Sliding-window sampler for local / streaming CV circuits.
pub struct WindowSampler;

impl WindowSampler {
    /// Peak number of simultaneously active modes `W` needed to simulate
    /// `circuit` with the causal sliding-window schedule.
    ///
    /// Automatically reorders commuting operations and pulls measurements as
    /// early as mode and classical feed-forward dependencies allow, minimizing
    /// peak simultaneous live modes while preserving exact circuit semantics.
    pub fn max_window_width(circuit: &ModeCircuit) -> usize {
        let order = schedule_for_liveness(circuit);
        window_width_for_order(circuit.n_modes(), circuit.ops(), &order)
    }

    /// Sample `shots` independent measurement trajectories from a bound
    /// `ModeCircuit` using the sliding-window engine.
    ///
    /// Automatically applies causal liveness scheduling to minimize the active
    /// window width while preserving original measurement result column order.
    /// Dispatches passive product-Fock circuits to an exact cutoff-free Markov
    /// kernel, multi-loop number-conserving Fock circuits to an exact dynamic
    /// fixed-`N` active-sector kernel (both of which ignore `cutoff` and return
    /// untruncated photon numbers), and general CV circuits to the precompiled
    /// cutoff Fock engine.
    pub fn sample<R: Rng + ?Sized>(
        circuit: &ModeCircuit,
        cutoff: usize,
        shots: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<f64>>, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if cutoff == 0 {
            return Err(Error::InvalidArgument(
                "Fock cutoff must be at least 1".into(),
            ));
        }
        // Validate all inputs are pure.
        for (m, s) in circuit.inputs().iter().enumerate() {
            if !s.is_pure() {
                return Err(Error::InvalidArgument(format!(
                    "WindowSampler requires pure inputs, mode {m} is {s:?}"
                )));
            }
        }

        if shots == 0 {
            return Ok(Vec::new());
        }

        let order = schedule_for_liveness(circuit);

        // Fast path 1: exact scalar product-Fock / classical-Markov execution
        // (zero Fock-cutoff truncation, O(S) per beam splitter).
        if let Some(markov_plan) = CompiledMarkovPlan::try_compile(circuit, &order)? {
            return markov_plan.sample(shots, rng);
        }

        // Fast path 2: exact fixed-N active sector for multi-loop number-conserving
        // Fock circuits (including pure photon loss & dephasing, zero cutoff error).
        if let Some(fixed_n_plan) = CompiledFixedNWindowPlan::try_compile(circuit, &order)? {
            return fixed_n_plan.sample(shots, rng);
        }

        let input_amps: Vec<Vec<C64>> = circuit
            .inputs()
            .iter()
            .enumerate()
            .map(|(m, s)| {
                s.fock_amplitudes(cutoff).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "WindowSampler requires pure inputs, mode {m} is {s:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let plan = CompiledWindowPlan::compile(circuit, &order, cutoff, input_amps)?;

        if shots >= WINDOW_PAR_MIN_SHOTS {
            let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
            let min_len = (shots / (4 * rayon::current_num_threads())).max(1);
            seeds
                .into_par_iter()
                .with_min_len(min_len)
                .map_init(
                    || WindowWorkspace::new(&plan),
                    |ws, seed| {
                        let mut local_rng = StdRng::seed_from_u64(seed);
                        plan.run_shot(ws, &mut local_rng)
                    },
                )
                .collect()
        } else {
            let mut ws = WindowWorkspace::new(&plan);
            let mut out = Vec::with_capacity(shots);
            for _ in 0..shots {
                let mut local_rng = StdRng::seed_from_u64(rng.random());
                out.push(plan.run_shot(&mut ws, &mut local_rng)?);
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// Fast path 1: Product-Fock / Classical-Markov scalar sampler (exact, no cutoff)
// ---------------------------------------------------------------------------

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
struct BsPmfScratch {
    a: Vec<f64>,
    e: Vec<f64>,
    d_plus: Vec<f64>,
    d_minus: Vec<f64>,
    l: Vec<f64>,
    u: Vec<f64>,
    z: Vec<f64>,
    pmf: Vec<f64>,
}

/// Fill `out` (length `n_a + n_b + 1`) with the exact beam-splitter transition
/// probabilities `P(k | n_a, n_b, θ) = |⟨k, S - k | BS(θ, φ) | n_a, n_b⟩|²`
/// where `t = cos²(θ)`, `r = sin²(θ)`, `t + r = 1`, and `S = n_a + n_b`.
///
/// Uses an overflow-free `O(S)` twisted `LDLᵀ / UDUᵀ` factorization of the
/// rotated Schwinger angular-momentum tridiagonal operator `2(H - λI)`, whose
/// eigenvalues are exact integers separated by 2.
fn bs_fock_pmf(n_a: usize, n_b: usize, t: f64, r: f64, out: &mut Vec<f64>, ws: &mut BsPmfScratch) {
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
        let mode = (((s + 1) as f64) * p).floor() as usize;
        let mode = mode.min(s);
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

    if ws.a.len() < len {
        ws.a.resize(len, 0.0);
        ws.d_plus.resize(len, 0.0);
        ws.d_minus.resize(len, 0.0);
        ws.z.resize(len, 0.0);
    }
    if ws.e.len() < s {
        ws.e.resize(s, 0.0);
        ws.l.resize(s, 0.0);
        ws.u.resize(s, 0.0);
    }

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

    const ZERO_PIVOT: f64 = 1e-120;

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

    // Reconstruct eigenvector z outward from r_idx with dynamic rescaling to
    // prevent overflow even for extreme photon numbers.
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
fn sample_binomial(n: usize, p: f64, rng: &mut StdRng) -> usize {
    if n == 0 || p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return n;
    }
    if n <= 32 {
        let mut k = 0usize;
        for _ in 0..n {
            if rng.random::<f64>() < p {
                k += 1;
            }
        }
        k
    } else {
        Binomial::new(n as u64, p)
            .expect("valid binomial parameters")
            .sample(rng) as usize
    }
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

struct CompiledMarkovPlan {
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
    fn try_compile(circuit: &ModeCircuit, order: &[usize]) -> Result<Option<Self>, Error> {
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

        let mut mode_slot: Vec<Option<u32>> = vec![None; m];
        let mut free_slots: Vec<u32> = Vec::new();
        let mut n_slots = 0usize;
        let mut ever_initialized = vec![false; m];
        let mut entangled_partner: Vec<Option<usize>> = vec![None; m];

        let mut bs_tables: Vec<MarkovBsTable> = Vec::new();
        let mut bs_cache: HashMap<(u64, u64), u32> = HashMap::new();
        let mut ops: Vec<MarkovOp> = Vec::with_capacity(circuit_ops.len() * 2);

        let alloc_slot = |mode: usize,
                          mode_slot: &mut [Option<u32>],
                          free_slots: &mut Vec<u32>,
                          n_slots: &mut usize,
                          ever_initialized: &mut [bool],
                          ops: &mut Vec<MarkovOp>|
         -> u32 {
            if let Some(slot) = mode_slot[mode] {
                return slot;
            }
            let slot = if let Some(s) = free_slots.pop() {
                s
            } else {
                let s = *n_slots as u32;
                *n_slots += 1;
                s
            };
            mode_slot[mode] = Some(slot);
            let count = if !ever_initialized[mode] {
                ever_initialized[mode] = true;
                init_counts[mode]
            } else {
                0
            };
            ops.push(MarkovOp::SetSlot { slot, count });
            slot
        };

        let collapse_mode = |mode: usize, entangled_partner: &mut [Option<usize>]| {
            if let Some(partner) = entangled_partner[mode].take() {
                entangled_partner[partner] = None;
            }
        };

        let get_bs_table = |t: f64,
                            r: f64,
                            bs_tables: &mut Vec<MarkovBsTable>,
                            bs_cache: &mut HashMap<(u64, u64), u32>|
         -> u32 {
            let key = (norm_f64_bits(t), norm_f64_bits(r));
            *bs_cache.entry(key).or_insert_with(|| {
                let idx = bs_tables.len() as u32;
                bs_tables.push(MarkovBsTable::new(t, r));
                idx
            })
        };

        for (step, &orig_idx) in order.iter().enumerate() {
            let op = &circuit_ops[orig_idx];
            let op_modes = op.modes();
            for &mode in &op_modes {
                alloc_slot(
                    mode,
                    &mut mode_slot,
                    &mut free_slots,
                    &mut n_slots,
                    &mut ever_initialized,
                    &mut ops,
                );
            }

            match op {
                ModeOp::Gate { gate, .. } => match *gate {
                    ModeGate::Rotation { .. } | ModeGate::Kerr { .. } => {
                        // Diagonal in the Fock basis: phase-only, no effect on Fock
                        // transition probabilities or collapsed Fock states.
                    }
                    _ => return Ok(None),
                },
                ModeOp::TwoModeGate { gate, modes } => {
                    let [a, b] = *modes;
                    if a == b {
                        return Err(Error::InvalidArgument(format!(
                            "mode {a} used more than once"
                        )));
                    }
                    match *gate {
                        TwoModeGate::CrossKerr { .. } => {
                            // Diagonal in the Fock basis: phase-only.
                        }
                        TwoModeGate::BeamSplitter { theta, .. } => {
                            let slot_a = mode_slot[a].expect("mode must be active");
                            let slot_b = mode_slot[b].expect("mode must be active");
                            if let Some(tv) = theta.value() {
                                let (sv, cv) = tv.sin_cos();
                                let t = (cv * cv).clamp(0.0, 1.0);
                                let r = (sv * sv).clamp(0.0, 1.0);
                                if r <= 1e-30 {
                                    // Identity on Fock probabilities and creates no entanglement.
                                } else if t <= 1e-30 {
                                    // Pure SWAP: only safe if neither mode is currently entangled.
                                    if entangled_partner[a].is_some()
                                        || entangled_partner[b].is_some()
                                    {
                                        return Ok(None);
                                    }
                                    ops.push(MarkovOp::Swap { slot_a, slot_b });
                                } else {
                                    if entangled_partner[a].is_some()
                                        || entangled_partner[b].is_some()
                                    {
                                        return Ok(None);
                                    }
                                    entangled_partner[a] = Some(b);
                                    entangled_partner[b] = Some(a);
                                    let table_idx =
                                        get_bs_table(t, r, &mut bs_tables, &mut bs_cache);
                                    ops.push(MarkovOp::BeamSplitterStatic {
                                        slot_a,
                                        slot_b,
                                        table_idx,
                                    });
                                }
                            } else {
                                if entangled_partner[a].is_some() || entangled_partner[b].is_some()
                                {
                                    return Ok(None);
                                }
                                entangled_partner[a] = Some(b);
                                entangled_partner[b] = Some(a);
                                ops.push(MarkovOp::BeamSplitterDynamic {
                                    slot_a,
                                    slot_b,
                                    theta,
                                });
                            }
                        }
                        _ => return Ok(None),
                    }
                }
                ModeOp::Passive { modes, matrix } => {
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
                    } else if k == 2 {
                        let a = modes[0];
                        let b = modes[1];
                        let slot_a = mode_slot[a].expect("mode must be active");
                        let slot_b = mode_slot[b].expect("mode must be active");
                        let t = matrix[0].norm_sqr().clamp(0.0, 1.0);
                        let r = matrix[2].norm_sqr().clamp(0.0, 1.0);
                        if r <= 1e-30 {
                            // Diagonal phase only.
                        } else if t <= 1e-30 {
                            if entangled_partner[a].is_some() || entangled_partner[b].is_some() {
                                return Ok(None);
                            }
                            ops.push(MarkovOp::Swap { slot_a, slot_b });
                        } else {
                            if entangled_partner[a].is_some() || entangled_partner[b].is_some() {
                                return Ok(None);
                            }
                            entangled_partner[a] = Some(b);
                            entangled_partner[b] = Some(a);
                            let inv = 1.0 / (t + r);
                            let table_idx =
                                get_bs_table(t * inv, r * inv, &mut bs_tables, &mut bs_cache);
                            ops.push(MarkovOp::BeamSplitterStatic {
                                slot_a,
                                slot_b,
                                table_idx,
                            });
                        }
                    } else {
                        return Ok(None);
                    }
                }
                ModeOp::Channel { channel, mode } => {
                    channel.validate()?;
                    match *channel {
                        CvChannel::Loss { eta } => {
                            if eta < 1.0 {
                                let slot = mode_slot[*mode].expect("mode must be active");
                                ops.push(MarkovOp::Loss { slot, eta });
                            }
                        }
                        CvChannel::Dephasing { .. } => {
                            // Random Fock-diagonal phase: no effect on Fock probabilities.
                        }
                        CvChannel::ThermalLoss {
                            eta,
                            mean_photons: 0.0,
                        } => {
                            if eta < 1.0 {
                                let slot = mode_slot[*mode].expect("mode must be active");
                                ops.push(MarkovOp::Loss { slot, eta });
                            }
                        }
                        _ => return Ok(None),
                    }
                }
                ModeOp::Measure {
                    mode,
                    measurement,
                    result,
                } => {
                    let threshold = match *measurement {
                        Measurement::PhotonCount => false,
                        Measurement::Threshold => true,
                        _ => return Ok(None),
                    };
                    let slot = mode_slot[*mode].take().expect("mode must be active");
                    collapse_mode(*mode, &mut entangled_partner);
                    ops.push(MarkovOp::MeasurePnr {
                        slot,
                        threshold,
                        result_slot: *result as u32,
                    });
                    free_slots.push(slot);
                    continue;
                }
            }

            // Retire modes whose last use was this step.
            for &gm in &op_modes {
                if last_use[gm] == Some(step)
                    && let Some(slot) = mode_slot[gm].take()
                {
                    collapse_mode(gm, &mut entangled_partner);
                    free_slots.push(slot);
                }
            }
        }

        Ok(Some(CompiledMarkovPlan {
            n_slots,
            n_results: circuit.n_results(),
            bs_tables,
            ops,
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

    fn sample<R: Rng + ?Sized>(&self, shots: usize, rng: &mut R) -> Result<Vec<Vec<f64>>, Error> {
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

// ---------------------------------------------------------------------------
// Fast path 2: Exact fixed-N active sector for multi-loop Fock circuits
// ---------------------------------------------------------------------------

/// Maximum active photon number for which static 2-mode unitary blocks are
/// precomputed at compile time (larger active sectors build blocks on demand).
const FIXED_N_PRECOMP_MAX_N: usize = 16;

/// Initial `DimTable` photon capacity per worker workspace (grows on demand).
const FIXED_N_INIT_MAX_N: usize = 16;

/// Maximum fixed-`N` active sector dimension (`16,777,216` amplitudes, ~512 MiB
/// across `amps` + `scratch`) before returning an error instead of aborting on OOM.
const MAX_FIXED_N_WINDOW_DIM: usize = 1 << 24;

/// Maximum per-worker memory budget (16 MiB) for caching extended static 2-mode
/// blocks above `FIXED_N_PRECOMP_MAX_N`; beyond this cap, gates reuse `dyn_blocks`.
const FIXED_N_EXT_CACHE_MAX_BYTES: usize = 16 * 1024 * 1024;

struct PrecompTwoMode {
    u2: [C64; 4],
    blocks: Vec<Vec<C64>>,
}

enum FixedNOp {
    AppendFock(usize),
    RotationStatic {
        slot: u32,
        phi: f64,
        table_idx: u32,
    },
    RotationDynamic {
        slot: u32,
        phi: Arg,
    },
    KerrStatic {
        slot: u32,
        kappa: f64,
        table_idx: u32,
    },
    KerrDynamic {
        slot: u32,
        kappa: Arg,
    },
    CrossKerrStatic {
        slot_a: u32,
        slot_b: u32,
        kappa: f64,
    },
    CrossKerrDynamic {
        slot_a: u32,
        slot_b: u32,
        kappa: Arg,
    },
    TwoModeStatic {
        slot_a: u32,
        slot_b: u32,
        block_idx: u32,
    },
    BeamSplitterDynamic {
        slot_a: u32,
        slot_b: u32,
        theta: Arg,
        phi: Arg,
    },
    ChannelLoss {
        slot: u32,
        eta: f64,
    },
    ChannelDephasing {
        slot: u32,
        sigma: f64,
    },
    MeasurePnr {
        slot: u32,
        threshold: bool,
        result_slot: u32,
    },
    Retire {
        slot: u32,
    },
}

struct CompiledFixedNWindowPlan {
    max_w: usize,
    init_max_n: usize,
    n_results: usize,
    phase_tables: Vec<Vec<C64>>,
    two_mode_ops: Vec<PrecompTwoMode>,
    ops: Vec<FixedNOp>,
}

struct FixedNWindowWorkspace {
    max_w: usize,
    max_n: usize,
    dims: DimTable,
    sqrt_t: Vec<f64>,
    log_fact: Vec<f64>,
    amps: Vec<C64>,
    scratch: Vec<C64>,
    phases: Vec<C64>,
    probs: Vec<f64>,
    jump_probs: Vec<f64>,
    kraus_coeffs: Vec<f64>,
    /// Per-gate extended static 2-mode block caches for `cur_n > FIXED_N_PRECOMP_MAX_N`
    /// (bounded by `FIXED_N_EXT_CACHE_MAX_BYTES` per worker).
    static_block_ext: Vec<Vec<Vec<C64>>>,
    static_block_ext_bytes: usize,
    dyn_blocks: Vec<Vec<C64>>,
}

impl FixedNWindowWorkspace {
    fn new(plan: &CompiledFixedNWindowPlan) -> Result<Self, Error> {
        let max_w = plan.max_w;
        let max_n = plan.init_max_n;
        let dims = DimTable::new_saturating(max_w, max_n)?;
        let sqrt_t: Vec<f64> = (0..=max_n).map(|k| (k as f64).sqrt()).collect();
        let mut log_fact = vec![0.0f64; max_n + 1];
        for i in 1..=max_n {
            log_fact[i] = log_fact[i - 1] + (i as f64).ln();
        }
        let init_len = dims
            .dim(max_w.min(2), max_n.min(4))
            .clamp(1, MAX_FIXED_N_WINDOW_DIM);
        let zero = C64::new(0.0, 0.0);
        Ok(FixedNWindowWorkspace {
            max_w,
            max_n,
            dims,
            sqrt_t,
            log_fact,
            amps: vec![zero; init_len],
            scratch: vec![zero; init_len],
            phases: vec![zero; max_n + 1],
            probs: vec![0.0; max_n + 1],
            jump_probs: vec![0.0; max_n + 1],
            kraus_coeffs: vec![0.0; max_n + 1],
            static_block_ext: vec![Vec::new(); plan.two_mode_ops.len()],
            static_block_ext_bytes: 0,
            dyn_blocks: Vec::new(),
        })
    }

    fn ensure_capacity(&mut self, w: usize, n: usize) -> Result<(), Error> {
        if n > self.max_n {
            let doubled = n.saturating_mul(2);
            let target_n = if FixedNFockState::basis_dim(w, doubled) <= 65_536 {
                doubled
            } else {
                n
            };
            self.dims = DimTable::new_saturating(self.max_w, target_n)?;
            let old_len = self.sqrt_t.len();
            self.sqrt_t.reserve(target_n + 1 - old_len);
            self.log_fact.reserve(target_n + 1 - old_len);
            for k in old_len..=target_n {
                self.sqrt_t.push((k as f64).sqrt());
                let prev = self.log_fact[k - 1];
                self.log_fact.push(prev + (k as f64).ln());
            }
            let zero = C64::new(0.0, 0.0);
            self.phases.resize(target_n + 1, zero);
            self.probs.resize(target_n + 1, 0.0);
            self.jump_probs.resize(target_n + 1, 0.0);
            self.kraus_coeffs.resize(target_n + 1, 0.0);
            self.max_n = target_n;
        }
        let needed = self.dims.dim(w, n);
        if needed == usize::MAX || needed > MAX_FIXED_N_WINDOW_DIM {
            return Err(Error::InvalidArgument(format!(
                "WindowSampler fixed-N active sector C({w}+{n}-1, {n}) = {needed} exceeds limit ({MAX_FIXED_N_WINDOW_DIM})"
            )));
        }
        if self.amps.len() < needed {
            let zero = C64::new(0.0, 0.0);
            self.amps.resize(needed, zero);
            self.scratch.resize(needed, zero);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn project_and_drop_fixed_n(
    m: usize,
    n: usize,
    target: usize,
    outcome: usize,
    inv_norm: f64,
    dims: &DimTable,
    src: &[C64],
    dst: &mut [C64],
    dst_cursor: &mut usize,
) {
    if m == 1 {
        if n == outcome {
            dst[*dst_cursor] = src[0] * inv_norm;
            *dst_cursor += 1;
        }
        return;
    }
    let cur_mode = m - 1;
    if cur_mode == target {
        let off = dims.dim(m, n) - dims.dim(m, n - outcome);
        let len = dims.dim(m - 1, n - outcome);
        let src_blk = &src[off..off + len];
        let dst_blk = &mut dst[*dst_cursor..*dst_cursor + len];
        for (y, &x) in dst_blk.iter_mut().zip(src_blk) {
            *y = x * inv_norm;
        }
        *dst_cursor += len;
    } else {
        let mut off = 0usize;
        for p in 0..=n {
            let len = dims.dim(m - 1, n - p);
            if n - p >= outcome {
                project_and_drop_fixed_n(
                    m - 1,
                    n - p,
                    target,
                    outcome,
                    inv_norm,
                    dims,
                    &src[off..off + len],
                    dst,
                    dst_cursor,
                );
            }
            off += len;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_loss_kraus_fixed_n(
    m: usize,
    n: usize,
    target: usize,
    loss_l: usize,
    scaled_coeffs: &[f64],
    dims: &DimTable,
    src: &[C64],
    dst: &mut [C64],
    dst_cursor: &mut usize,
) {
    if m == 1 {
        if n >= loss_l {
            dst[*dst_cursor] = src[0] * scaled_coeffs[n - loss_l];
            *dst_cursor += 1;
        }
        return;
    }
    let cur_mode = m - 1;
    if cur_mode == target {
        let mut off = dims.dim(m, n) - dims.dim(m, n - loss_l);
        for p in loss_l..=n {
            let len = dims.dim(m - 1, n - p);
            let sc = scaled_coeffs[p - loss_l];
            let dst_blk = &mut dst[*dst_cursor..*dst_cursor + len];
            if sc == 0.0 {
                dst_blk.fill(C64::new(0.0, 0.0));
            } else {
                let src_blk = &src[off..off + len];
                for (y, &x) in dst_blk.iter_mut().zip(src_blk) {
                    *y = x * sc;
                }
            }
            *dst_cursor += len;
            off += len;
        }
    } else {
        let mut off = 0usize;
        for p in 0..=n {
            let len = dims.dim(m - 1, n - p);
            if n - p >= loss_l {
                apply_loss_kraus_fixed_n(
                    m - 1,
                    n - p,
                    target,
                    loss_l,
                    scaled_coeffs,
                    dims,
                    &src[off..off + len],
                    dst,
                    dst_cursor,
                );
            }
            off += len;
        }
    }
}

impl CompiledFixedNWindowPlan {
    /// Detect and compile an exact fixed-`N` active-sector window plan.
    ///
    /// Eligible when every input is a definite Fock state, every gate conserves
    /// total photon number (`Rotation`, `Kerr`, `BeamSplitter`, `CrossKerr`,
    /// `Passive`), every noise channel is pure photon loss (`Loss`,
    /// `ThermalLoss { mean_photons: 0.0 }`) or `Dephasing`, and every
    /// measurement is `PhotonCount` or `Threshold`.
    fn try_compile(circuit: &ModeCircuit, order: &[usize]) -> Result<Option<Self>, Error> {
        let m = circuit.n_modes();
        let mut init_counts = Vec::with_capacity(m);
        let mut total_input_n = 0usize;
        for s in circuit.inputs() {
            match *s {
                ModeState::Vacuum | ModeState::Thermal { mean_photons: 0.0 } => {
                    init_counts.push(0usize);
                }
                ModeState::Fock(n) => {
                    init_counts.push(n);
                    total_input_n = total_input_n.saturating_add(n);
                }
                _ => return Ok(None),
            }
        }

        let circuit_ops = circuit.ops();
        let last_use = compute_last_use_scheduled(m, circuit_ops, order);
        let precomp_max_n = total_input_n.min(FIXED_N_PRECOMP_MAX_N);

        let mut phase_tables: Vec<Vec<C64>> = Vec::new();
        let mut phase_cache: HashMap<(u8, u64), u32> = HashMap::new();
        let mut get_phase_table = |is_kerr: bool, val: f64| -> u32 {
            let key = (u8::from(is_kerr), norm_f64_bits(val));
            *phase_cache.entry(key).or_insert_with(|| {
                let idx = phase_tables.len() as u32;
                let table = if is_kerr {
                    (0..=precomp_max_n)
                        .map(|n| C64::from_polar(1.0, val * ((n * n) as f64)))
                        .collect()
                } else {
                    (0..=precomp_max_n)
                        .map(|n| C64::from_polar(1.0, val * (n as f64)))
                        .collect()
                };
                phase_tables.push(table);
                idx
            })
        };

        let mut two_mode_ops: Vec<PrecompTwoMode> = Vec::new();
        let mut two_mode_cache: HashMap<[u64; 8], u32> = HashMap::new();
        let mut get_two_mode = |u2: [C64; 4]| -> u32 {
            let key: [u64; 8] = std::array::from_fn(|idx| {
                let z = u2[idx / 2];
                norm_f64_bits(if idx % 2 == 0 { z.re } else { z.im })
            });
            *two_mode_cache.entry(key).or_insert_with(|| {
                let idx = two_mode_ops.len() as u32;
                let blocks = build_two_mode_blocks(&u2, precomp_max_n);
                two_mode_ops.push(PrecompTwoMode { u2, blocks });
                idx
            })
        };

        let mut active_modes: Vec<usize> = Vec::new();
        let mut ever_initialized = vec![false; m];
        let mut max_w = 0usize;
        let mut ops: Vec<FixedNOp> = Vec::with_capacity(circuit_ops.len() * 2);

        for (step, &orig_idx) in order.iter().enumerate() {
            let op = &circuit_ops[orig_idx];
            let op_modes = op.modes();
            for &mode in &op_modes {
                if !active_modes.contains(&mode) {
                    let count = if !ever_initialized[mode] {
                        ever_initialized[mode] = true;
                        init_counts[mode]
                    } else {
                        0
                    };
                    ops.push(FixedNOp::AppendFock(count));
                    active_modes.push(mode);
                    max_w = max_w.max(active_modes.len());
                }
            }

            match op {
                ModeOp::Gate { gate, mode } => {
                    let slot = slot_of(&active_modes, *mode) as u32;
                    match *gate {
                        ModeGate::Rotation { phi } => {
                            if let Some(v) = phi.value() {
                                if v != 0.0 {
                                    let table_idx = get_phase_table(false, v);
                                    ops.push(FixedNOp::RotationStatic {
                                        slot,
                                        phi: v,
                                        table_idx,
                                    });
                                }
                            } else {
                                ops.push(FixedNOp::RotationDynamic { slot, phi });
                            }
                        }
                        ModeGate::Kerr { kappa } => {
                            if let Some(v) = kappa.value() {
                                if v != 0.0 {
                                    let table_idx = get_phase_table(true, v);
                                    ops.push(FixedNOp::KerrStatic {
                                        slot,
                                        kappa: v,
                                        table_idx,
                                    });
                                }
                            } else {
                                ops.push(FixedNOp::KerrDynamic { slot, kappa });
                            }
                        }
                        _ => return Ok(None),
                    }
                }
                ModeOp::TwoModeGate { gate, modes } => {
                    if modes[0] == modes[1] {
                        return Err(Error::InvalidArgument(format!(
                            "mode {} used more than once",
                            modes[0]
                        )));
                    }
                    let slot_a = slot_of(&active_modes, modes[0]) as u32;
                    let slot_b = slot_of(&active_modes, modes[1]) as u32;
                    match *gate {
                        TwoModeGate::BeamSplitter { theta, phi } => {
                            if let (Some(tv), Some(pv)) = (theta.value(), phi.value()) {
                                if tv != 0.0 {
                                    let t = C64::new(tv.cos(), 0.0);
                                    let r = C64::from_polar(tv.sin(), pv);
                                    let u2 = [t, -r.conj(), r, t];
                                    let block_idx = get_two_mode(u2);
                                    ops.push(FixedNOp::TwoModeStatic {
                                        slot_a,
                                        slot_b,
                                        block_idx,
                                    });
                                }
                            } else {
                                ops.push(FixedNOp::BeamSplitterDynamic {
                                    slot_a,
                                    slot_b,
                                    theta,
                                    phi,
                                });
                            }
                        }
                        TwoModeGate::CrossKerr { kappa } => {
                            if let Some(kv) = kappa.value() {
                                if kv != 0.0 {
                                    ops.push(FixedNOp::CrossKerrStatic {
                                        slot_a,
                                        slot_b,
                                        kappa: kv,
                                    });
                                }
                            } else {
                                ops.push(FixedNOp::CrossKerrDynamic {
                                    slot_a,
                                    slot_b,
                                    kappa,
                                });
                            }
                        }
                        _ => return Ok(None),
                    }
                }
                ModeOp::Passive { modes, matrix } => {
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
                    let local_modes: Vec<u32> = modes
                        .iter()
                        .map(|&gm| slot_of(&active_modes, gm) as u32)
                        .collect();
                    if k == 1 {
                        let phi = matrix[0].arg();
                        if phi != 0.0 {
                            let table_idx = get_phase_table(false, phi);
                            ops.push(FixedNOp::RotationStatic {
                                slot: local_modes[0],
                                phi,
                                table_idx,
                            });
                        }
                    } else if k == 2 {
                        let u2 = [matrix[0], matrix[1], matrix[2], matrix[3]];
                        let block_idx = get_two_mode(u2);
                        ops.push(FixedNOp::TwoModeStatic {
                            slot_a: local_modes[0],
                            slot_b: local_modes[1],
                            block_idx,
                        });
                    } else if k >= 3 {
                        let (givens_ops, diag_phases) = givens_decompose(matrix, k);
                        for (i, &phi) in diag_phases.iter().enumerate() {
                            if phi.abs() > 1e-15 {
                                let table_idx = get_phase_table(false, phi);
                                ops.push(FixedNOp::RotationStatic {
                                    slot: local_modes[i],
                                    phi,
                                    table_idx,
                                });
                            }
                        }
                        for (i, j, u2) in givens_ops.into_iter().rev() {
                            let block_idx = get_two_mode(u2);
                            ops.push(FixedNOp::TwoModeStatic {
                                slot_a: local_modes[i],
                                slot_b: local_modes[j],
                                block_idx,
                            });
                        }
                    }
                }
                ModeOp::Channel { channel, mode } => {
                    channel.validate()?;
                    let slot = slot_of(&active_modes, *mode) as u32;
                    match *channel {
                        CvChannel::Loss { eta }
                        | CvChannel::ThermalLoss {
                            eta,
                            mean_photons: 0.0,
                        } => {
                            if eta < 1.0 {
                                ops.push(FixedNOp::ChannelLoss { slot, eta });
                            }
                        }
                        CvChannel::Dephasing { sigma } => {
                            if sigma > 0.0 {
                                ops.push(FixedNOp::ChannelDephasing { slot, sigma });
                            }
                        }
                        _ => return Ok(None),
                    }
                }
                ModeOp::Measure {
                    mode,
                    measurement,
                    result,
                } => {
                    let threshold = match *measurement {
                        Measurement::PhotonCount => false,
                        Measurement::Threshold => true,
                        _ => return Ok(None),
                    };
                    let slot = slot_of(&active_modes, *mode);
                    ops.push(FixedNOp::MeasurePnr {
                        slot: slot as u32,
                        threshold,
                        result_slot: *result as u32,
                    });
                    active_modes.remove(slot);
                    continue;
                }
            }

            for &gm in &op_modes {
                if last_use[gm] == Some(step)
                    && let Some(slot) = active_modes.iter().position(|&x| x == gm)
                {
                    ops.push(FixedNOp::Retire { slot: slot as u32 });
                    active_modes.remove(slot);
                }
            }
        }

        let init_max_n = total_input_n.min(FIXED_N_INIT_MAX_N);
        // Validate initial DimTable dimensions fit in usize.
        let _ = DimTable::new_saturating(max_w, init_max_n)?;

        Ok(Some(CompiledFixedNWindowPlan {
            max_w,
            init_max_n,
            n_results: circuit.n_results(),
            phase_tables,
            two_mode_ops,
            ops,
        }))
    }

    fn run_shot(
        &self,
        ws: &mut FixedNWindowWorkspace,
        rng: &mut StdRng,
    ) -> Result<Vec<f64>, Error> {
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        ws.amps[0] = one;
        let mut cur_w = 0usize;
        let mut cur_n = 0usize;
        let mut results = vec![0.0f64; self.n_results];

        for op in &self.ops {
            match *op {
                FixedNOp::AppendFock(k) => {
                    if cur_w == 0 {
                        cur_w = 1;
                        cur_n = k;
                        ws.ensure_capacity(1, k)?;
                        ws.amps[0] = one;
                    } else {
                        let old_len = ws.dims.dim(cur_w, cur_n);
                        let new_w = cur_w + 1;
                        let new_n = cur_n.checked_add(k).ok_or_else(|| {
                            Error::InvalidArgument("active photon count overflows usize".into())
                        })?;
                        ws.ensure_capacity(new_w, new_n)?;
                        let new_len = ws.dims.dim(new_w, new_n);
                        if k == 0 {
                            ws.amps[old_len..new_len].fill(zero);
                        } else {
                            let offset = new_len - ws.dims.dim(new_w, cur_n);
                            ws.amps.copy_within(0..old_len, offset);
                            ws.amps[..offset].fill(zero);
                            ws.amps[offset + old_len..new_len].fill(zero);
                        }
                        cur_w = new_w;
                        cur_n = new_n;
                    }
                }
                FixedNOp::RotationStatic {
                    slot,
                    phi,
                    table_idx,
                } => {
                    if cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        let table = &self.phase_tables[table_idx as usize];
                        let phases: &[C64] = if cur_n < table.len() {
                            &table[..=cur_n]
                        } else {
                            for (n, p) in ws.phases[..=cur_n].iter_mut().enumerate() {
                                *p = C64::from_polar(1.0, phi * (n as f64));
                            }
                            &ws.phases[..=cur_n]
                        };
                        apply_diagonal_one_mode(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            phases,
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::RotationDynamic { slot, phi } => {
                    let v = phi.evaluate(&results)?;
                    if !v.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward rotation angle evaluated to non-finite value {v}"
                        )));
                    }
                    if v != 0.0 && cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        for (n, p) in ws.phases[..=cur_n].iter_mut().enumerate() {
                            *p = C64::from_polar(1.0, v * (n as f64));
                        }
                        apply_diagonal_one_mode(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            &ws.phases[..=cur_n],
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::KerrStatic {
                    slot,
                    kappa,
                    table_idx,
                } => {
                    if cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        let table = &self.phase_tables[table_idx as usize];
                        let phases: &[C64] = if cur_n < table.len() {
                            &table[..=cur_n]
                        } else {
                            for (n, p) in ws.phases[..=cur_n].iter_mut().enumerate() {
                                *p = C64::from_polar(1.0, kappa * ((n * n) as f64));
                            }
                            &ws.phases[..=cur_n]
                        };
                        apply_diagonal_one_mode(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            phases,
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::KerrDynamic { slot, kappa } => {
                    let v = kappa.evaluate(&results)?;
                    if !v.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward Kerr strength evaluated to non-finite value {v}"
                        )));
                    }
                    if v != 0.0 && cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        for (n, p) in ws.phases[..=cur_n].iter_mut().enumerate() {
                            *p = C64::from_polar(1.0, v * ((n * n) as f64));
                        }
                        apply_diagonal_one_mode(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            &ws.phases[..=cur_n],
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::CrossKerrStatic {
                    slot_a,
                    slot_b,
                    kappa,
                } => {
                    if cur_n >= 2 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        let (lo, hi) = if slot_a < slot_b {
                            (slot_a as usize, slot_b as usize)
                        } else {
                            (slot_b as usize, slot_a as usize)
                        };
                        apply_cross_kerr_rec(
                            cur_w,
                            cur_n,
                            lo,
                            hi,
                            0,
                            kappa,
                            &ws.dims,
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::CrossKerrDynamic {
                    slot_a,
                    slot_b,
                    kappa,
                } => {
                    let v = kappa.evaluate(&results)?;
                    if !v.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward CrossKerr strength evaluated to non-finite value {v}"
                        )));
                    }
                    if v != 0.0 && cur_n >= 2 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        let (lo, hi) = if slot_a < slot_b {
                            (slot_a as usize, slot_b as usize)
                        } else {
                            (slot_b as usize, slot_a as usize)
                        };
                        apply_cross_kerr_rec(
                            cur_w,
                            cur_n,
                            lo,
                            hi,
                            0,
                            v,
                            &ws.dims,
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::TwoModeStatic {
                    slot_a,
                    slot_b,
                    block_idx,
                } => {
                    if cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        let bidx = block_idx as usize;
                        let op_data = &self.two_mode_ops[bidx];
                        let blocks: &[Vec<C64>] = if cur_n < op_data.blocks.len() {
                            &op_data.blocks
                        } else if cur_n < ws.static_block_ext[bidx].len() {
                            &ws.static_block_ext[bidx]
                        } else {
                            let old_len = ws.static_block_ext[bidx].len();
                            let added_elems: usize = (old_len..=cur_n)
                                .map(|s| (s + 1).saturating_mul(s + 1))
                                .fold(0usize, usize::saturating_add);
                            let added_bytes =
                                added_elems.saturating_mul(std::mem::size_of::<C64>());
                            if ws.static_block_ext_bytes.saturating_add(added_bytes)
                                <= FIXED_N_EXT_CACHE_MAX_BYTES
                            {
                                let ext = &mut ws.static_block_ext[bidx];
                                if ext.is_empty() {
                                    *ext = op_data.blocks.clone();
                                }
                                extend_two_mode_blocks_into(&op_data.u2, cur_n, ext, &ws.sqrt_t);
                                ws.static_block_ext_bytes += added_bytes;
                                ext
                            } else {
                                build_two_mode_blocks_into(
                                    &op_data.u2,
                                    cur_n,
                                    &mut ws.dyn_blocks,
                                    &ws.sqrt_t,
                                );
                                &ws.dyn_blocks
                            }
                        };
                        apply_two_mode_blocks_incremental(
                            cur_w,
                            cur_n,
                            slot_a as usize,
                            slot_b as usize,
                            &ws.dims,
                            blocks,
                            &mut ws.amps[..cur_len],
                            false,
                        );
                    }
                }
                FixedNOp::BeamSplitterDynamic {
                    slot_a,
                    slot_b,
                    theta,
                    phi,
                } => {
                    let tv = theta.evaluate(&results)?;
                    let pv = phi.evaluate(&results)?;
                    if !tv.is_finite() || !pv.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward beam-splitter parameters ({tv}, {pv}) must be finite"
                        )));
                    }
                    if tv != 0.0 && cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        let t = C64::new(tv.cos(), 0.0);
                        let r = C64::from_polar(tv.sin(), pv);
                        let u2 = [t, -r.conj(), r, t];
                        build_two_mode_blocks_into(&u2, cur_n, &mut ws.dyn_blocks, &ws.sqrt_t);
                        apply_two_mode_blocks_incremental(
                            cur_w,
                            cur_n,
                            slot_a as usize,
                            slot_b as usize,
                            &ws.dims,
                            &ws.dyn_blocks,
                            &mut ws.amps[..cur_len],
                            false,
                        );
                    }
                }
                FixedNOp::ChannelDephasing { slot, sigma } => {
                    let z: f64 = StandardNormal.sample(rng);
                    let phi = sigma * z;
                    if phi != 0.0 && cur_n > 0 {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        for (n, p) in ws.phases[..=cur_n].iter_mut().enumerate() {
                            *p = C64::from_polar(1.0, phi * (n as f64));
                        }
                        apply_diagonal_one_mode(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            &ws.phases[..=cur_n],
                            &mut ws.amps[..cur_len],
                        );
                    }
                }
                FixedNOp::ChannelLoss { slot, eta } => {
                    if cur_n == 0 || eta >= 1.0 {
                        continue;
                    }
                    if cur_w == 1 {
                        // Single active mode in definite Fock state |cur_n⟩.
                        cur_n = sample_binomial(cur_n, eta, rng);
                        continue;
                    }
                    let cur_len = ws.dims.dim(cur_w, cur_n);
                    ws.probs[..=cur_n].fill(0.0);
                    visit_mode_occ(
                        cur_w,
                        cur_n,
                        slot as usize,
                        &ws.dims,
                        &ws.amps[..cur_len],
                        &mut |occ, slice| {
                            ws.probs[occ] += slice.iter().map(|z| z.norm_sqr()).sum::<f64>();
                        },
                    );
                    let log_eta = if eta > 0.0 {
                        eta.ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let log_loss = (1.0 - eta).ln();
                    let mut total_jp = 0.0;
                    for l in 0..=cur_n {
                        let p_l = if eta == 0.0 {
                            ws.probs[l]
                        } else {
                            let mut acc = 0.0;
                            for m in l..=cur_n {
                                let pm = ws.probs[m];
                                if pm > 0.0 {
                                    let r = m - l;
                                    let log_b = ws.log_fact[m] - ws.log_fact[r] - ws.log_fact[l];
                                    acc += pm
                                        * (log_b + (r as f64) * log_eta + (l as f64) * log_loss)
                                            .exp();
                                }
                            }
                            acc
                        };
                        ws.jump_probs[l] = p_l;
                        total_jp += p_l;
                    }
                    let u = rng.random::<f64>() * total_jp;
                    let last_nz = ws.jump_probs[..=cur_n]
                        .iter()
                        .rposition(|&p| p > 0.0)
                        .unwrap_or(0);
                    let mut loss_l = last_nz;
                    let mut cum = 0.0;
                    for (l, &p) in ws.jump_probs[..=cur_n].iter().enumerate() {
                        cum += p;
                        if u < cum {
                            loss_l = l;
                            break;
                        }
                    }
                    let p_chosen = ws.jump_probs[loss_l];
                    let inv_norm = if p_chosen > 0.0 {
                        1.0 / p_chosen.sqrt()
                    } else {
                        0.0
                    };
                    let next_n = cur_n - loss_l;
                    for r in 0..=next_n {
                        ws.kraus_coeffs[r] = if eta == 0.0 {
                            if r == 0 { inv_norm } else { 0.0 }
                        } else {
                            let m = r + loss_l;
                            let log_b = ws.log_fact[m] - ws.log_fact[r] - ws.log_fact[loss_l];
                            (0.5 * (log_b + (r as f64) * log_eta + (loss_l as f64) * log_loss))
                                .exp()
                                * inv_norm
                        };
                    }
                    let next_len = ws.dims.dim(cur_w, next_n);
                    let mut cursor = 0usize;
                    apply_loss_kraus_fixed_n(
                        cur_w,
                        cur_n,
                        slot as usize,
                        loss_l,
                        &ws.kraus_coeffs[..=next_n],
                        &ws.dims,
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..next_len],
                        &mut cursor,
                    );
                    debug_assert_eq!(cursor, next_len);
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    cur_n = next_n;
                }
                FixedNOp::MeasurePnr {
                    slot,
                    threshold,
                    result_slot,
                } => {
                    let k = if cur_w == 1 {
                        let out_k = cur_n;
                        cur_w = 0;
                        cur_n = 0;
                        ws.amps[0] = one;
                        out_k
                    } else if cur_n == 0 {
                        cur_w -= 1;
                        0
                    } else {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        ws.probs[..=cur_n].fill(0.0);
                        visit_mode_occ(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            &ws.amps[..cur_len],
                            &mut |occ, slice| {
                                ws.probs[occ] += slice.iter().map(|z| z.norm_sqr()).sum::<f64>();
                            },
                        );
                        let total: f64 = ws.probs[..=cur_n].iter().sum();
                        let u = rng.random::<f64>() * total;
                        let last_nz = ws.probs[..=cur_n]
                            .iter()
                            .rposition(|&p| p > 0.0)
                            .unwrap_or(0);
                        let mut outcome = last_nz;
                        let mut cum = 0.0;
                        for (occ, &p) in ws.probs[..=cur_n].iter().enumerate() {
                            cum += p;
                            if u < cum {
                                outcome = occ;
                                break;
                            }
                        }
                        let inv_norm = if ws.probs[outcome] > 0.0 {
                            1.0 / ws.probs[outcome].sqrt()
                        } else {
                            0.0
                        };
                        let next_w = cur_w - 1;
                        let next_n = cur_n - outcome;
                        let next_len = ws.dims.dim(next_w, next_n);
                        let mut cursor = 0usize;
                        project_and_drop_fixed_n(
                            cur_w,
                            cur_n,
                            slot as usize,
                            outcome,
                            inv_norm,
                            &ws.dims,
                            &ws.amps[..cur_len],
                            &mut ws.scratch[..next_len],
                            &mut cursor,
                        );
                        debug_assert_eq!(cursor, next_len);
                        std::mem::swap(&mut ws.amps, &mut ws.scratch);
                        cur_w = next_w;
                        cur_n = next_n;
                        outcome
                    };
                    results[result_slot as usize] = if threshold {
                        if k > 0 { 1.0 } else { 0.0 }
                    } else {
                        k as f64
                    };
                }
                FixedNOp::Retire { slot } => {
                    if cur_w == 1 {
                        cur_w = 0;
                        cur_n = 0;
                        ws.amps[0] = one;
                    } else if cur_n == 0 {
                        cur_w -= 1;
                    } else {
                        let cur_len = ws.dims.dim(cur_w, cur_n);
                        ws.probs[..=cur_n].fill(0.0);
                        visit_mode_occ(
                            cur_w,
                            cur_n,
                            slot as usize,
                            &ws.dims,
                            &ws.amps[..cur_len],
                            &mut |occ, slice| {
                                ws.probs[occ] += slice.iter().map(|z| z.norm_sqr()).sum::<f64>();
                            },
                        );
                        let total: f64 = ws.probs[..=cur_n].iter().sum();
                        let u = rng.random::<f64>() * total;
                        let last_nz = ws.probs[..=cur_n]
                            .iter()
                            .rposition(|&p| p > 0.0)
                            .unwrap_or(0);
                        let mut outcome = last_nz;
                        let mut cum = 0.0;
                        for (occ, &p) in ws.probs[..=cur_n].iter().enumerate() {
                            cum += p;
                            if u < cum {
                                outcome = occ;
                                break;
                            }
                        }
                        let inv_norm = if ws.probs[outcome] > 0.0 {
                            1.0 / ws.probs[outcome].sqrt()
                        } else {
                            0.0
                        };
                        let next_w = cur_w - 1;
                        let next_n = cur_n - outcome;
                        let next_len = ws.dims.dim(next_w, next_n);
                        let mut cursor = 0usize;
                        project_and_drop_fixed_n(
                            cur_w,
                            cur_n,
                            slot as usize,
                            outcome,
                            inv_norm,
                            &ws.dims,
                            &ws.amps[..cur_len],
                            &mut ws.scratch[..next_len],
                            &mut cursor,
                        );
                        debug_assert_eq!(cursor, next_len);
                        std::mem::swap(&mut ws.amps, &mut ws.scratch);
                        cur_w = next_w;
                        cur_n = next_n;
                    }
                }
            }
        }
        Ok(results)
    }

    fn sample<R: Rng + ?Sized>(&self, shots: usize, rng: &mut R) -> Result<Vec<Vec<f64>>, Error> {
        if shots >= WINDOW_PAR_MIN_SHOTS {
            let seeds: Vec<u64> = (0..shots).map(|_| rng.random()).collect();
            let min_len = (shots / (4 * rayon::current_num_threads())).max(1);
            seeds
                .into_par_iter()
                .with_min_len(min_len)
                .map_init(
                    || FixedNWindowWorkspace::new(self),
                    |ws_res, seed| {
                        let ws = match ws_res {
                            Ok(w) => w,
                            Err(e) => return Err(e.clone()),
                        };
                        let mut local_rng = StdRng::seed_from_u64(seed);
                        self.run_shot(ws, &mut local_rng)
                    },
                )
                .collect()
        } else {
            let mut ws = FixedNWindowWorkspace::new(self)?;
            let mut out = Vec::with_capacity(shots);
            for _ in 0..shots {
                let mut local_rng = StdRng::seed_from_u64(rng.random());
                out.push(self.run_shot(&mut ws, &mut local_rng)?);
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// Precompiled sliding-window schedule & static Fock gate tables
// ---------------------------------------------------------------------------

#[inline]
fn norm_f64_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Compact compiled instruction (≤ 24 bytes) for cache-friendly shot execution.
enum CompiledOp {
    AppendVacuum,
    AppendFock(u32),
    AppendZero,
    AppendState(u32),
    Diag1 {
        slot: u32,
        table_idx: u32,
    },
    Dense1 {
        slot: u32,
        mat_idx: u32,
    },
    Parity1 {
        slot: u32,
        pair_idx: u32,
    },
    CrossKerr {
        slot_a: u32,
        slot_b: u32,
        table_idx: u32,
    },
    SumConserving2 {
        slot_a: u32,
        slot_b: u32,
        block_idx: u32,
    },
    DiffConserving2 {
        slot_a: u32,
        slot_b: u32,
        block_idx: u32,
    },
    QuadProduct2 {
        slot_a: u32,
        slot_b: u32,
        op_idx: u32,
    },
    DynamicGate {
        slot: u32,
        gate_idx: u32,
    },
    DynamicTwoModeGate {
        slot_a: u32,
        slot_b: u32,
        gate_idx: u32,
    },
    ChannelLoss {
        slot: u32,
        kraus_idx: u32,
    },
    ChannelThermalLoss {
        slot: u32,
        loss_idx: u32,
        amp_idx: Option<u32>,
    },
    ChannelDephasing {
        slot: u32,
        sigma: f64,
    },
    ChannelAdditiveNoise {
        slot: u32,
        variance: f64,
    },
    MeasurePnr {
        slot: u32,
        threshold: bool,
        result_slot: u32,
    },
    MeasureHomodyneStatic {
        slot: u32,
        rot_idx: Option<u32>,
        result_slot: u32,
    },
    MeasureHomodyneDynamic {
        slot: u32,
        arg_idx: u32,
        result_slot: u32,
    },
    MeasureHeterodyne {
        slot: u32,
        result_slot: u32,
    },
    Retire {
        slot: u32,
    },
}

struct CompiledWindowPlan {
    cutoff: usize,
    n_results: usize,
    max_len: usize,
    /// `pow_d[k] = cutoff^k` for `k = 0..=max_window_width`.
    pow_d: Vec<usize>,
    /// Precomputed `sqrt(k)` for `k = 0..=max(cutoff, 2 * (cutoff - 1))`.
    sqrt_t: Vec<f64>,
    /// Precomputed `1 / sqrt(k)` for `k = 0..=cutoff` (`inv_sqrt[0] = 0`).
    inv_sqrt: Vec<f64>,
    input_states: Vec<Vec<C64>>,
    phase_tables: Vec<Vec<C64>>,
    dense_mats: Vec<Vec<C64>>,
    parity_mats: Vec<(Vec<C64>, Vec<C64>)>,
    sum_blocks: Vec<PackedSumBlocks>,
    diff_blocks: Vec<PackedDiffBlocks>,
    quad_ops: Vec<PrecompiledQuadProduct2>,
    kraus_tables: Vec<Vec<Vec<f64>>>,
    dyn_gates: Vec<ModeGate>,
    dyn_two_gates: Vec<TwoModeGate>,
    dyn_homodyne_args: Vec<Arg>,
    /// Cached quadrature eigenbasis when any dynamic quad gate is present.
    quad_eigen: Option<Arc<QuadEigen>>,
    /// Parameter-independent `CX` basis matrices when dynamic `CX` is present.
    quad_bases_cx: Option<Arc<QuadBases>>,
    /// Parameter-independent `CZ` basis matrices when dynamic `CZ` is present.
    quad_bases_cz: Option<Arc<QuadBases>>,
    /// Precomputed Hermite-Gauss grid (`n_grid × cutoff`) if any homodyne op exists.
    homodyne_psi: Vec<f64>,
    ops: Vec<CompiledOp>,
}

struct WindowWorkspace {
    amps: Vec<C64>,
    scratch: Vec<C64>,
    gate_buf: Vec<C64>,
    dyn_mat: Vec<C64>,
    quad_phases: Vec<C64>,
    dyn_raw_sum: Vec<Vec<C64>>,
    dyn_raw_diff: Vec<Vec<C64>>,
    dyn_packed_sum: PackedSumBlocks,
    dyn_packed_diff: PackedDiffBlocks,
    probs: Vec<f64>,
    mode_probs: Vec<f64>,
    nz_indices: Vec<usize>,
    homodyne: HomodyneScratch,
    heterodyne: HeterodyneScratch,
    quad: Option<QuadScratch>,
}

impl WindowWorkspace {
    fn new(plan: &CompiledWindowPlan) -> Self {
        let zero = C64::new(0.0, 0.0);
        WindowWorkspace {
            amps: vec![zero; plan.max_len],
            scratch: vec![zero; plan.max_len],
            gate_buf: vec![zero; plan.cutoff],
            dyn_mat: Vec::new(),
            quad_phases: Vec::new(),
            dyn_raw_sum: Vec::new(),
            dyn_raw_diff: Vec::new(),
            dyn_packed_sum: PackedSumBlocks::from_blocks(&[], 0),
            dyn_packed_diff: PackedDiffBlocks::from_blocks(&[]),
            probs: vec![0.0; plan.cutoff],
            mode_probs: vec![0.0; plan.cutoff],
            nz_indices: Vec::with_capacity(plan.cutoff),
            homodyne: HomodyneScratch::default(),
            heterodyne: HeterodyneScratch::default(),
            quad: None,
        }
    }

    #[inline]
    fn ensure_dyn_mat(&mut self, len: usize) -> &mut [C64] {
        if self.dyn_mat.len() < len {
            self.dyn_mat.resize(len, C64::new(0.0, 0.0));
        }
        &mut self.dyn_mat[..len]
    }
}

enum InputKind {
    Vacuum,
    Fock(u32),
    Zero,
    General(u32),
}

impl CompiledWindowPlan {
    fn compile(
        circuit: &ModeCircuit,
        order: &[usize],
        cutoff: usize,
        input_amps: Vec<Vec<C64>>,
    ) -> Result<Self, Error> {
        let m = circuit.n_modes();
        let circuit_ops = circuit.ops();
        let last_use = compute_last_use_scheduled(m, circuit_ops, order);
        let sqrt_len = cutoff.max(2 * cutoff.saturating_sub(1));
        let (sqrt_t, inv_sqrt) = fock_sqrt_tables(sqrt_len);

        // Classify and deduplicate per-mode input states in O(m · d).
        let one = C64::new(1.0, 0.0);
        let mut input_states: Vec<Vec<C64>> = Vec::new();
        let mut input_cache: HashMap<Vec<u64>, u32> = HashMap::new();
        let mut mode_inputs: Vec<InputKind> = Vec::with_capacity(m);
        for amps in input_amps {
            let mut nz_count = 0usize;
            let mut last_nz = 0usize;
            for (n, &c) in amps.iter().enumerate() {
                if c.re != 0.0 || c.im != 0.0 {
                    nz_count += 1;
                    last_nz = n;
                }
            }
            let kind = if nz_count == 0 {
                InputKind::Zero
            } else if nz_count == 1 && amps[last_nz] == one {
                if last_nz == 0 {
                    InputKind::Vacuum
                } else {
                    InputKind::Fock(last_nz as u32)
                }
            } else {
                let mut key = Vec::with_capacity(amps.len() * 2);
                for &c in &amps {
                    key.push(norm_f64_bits(c.re));
                    key.push(norm_f64_bits(c.im));
                }
                let idx = *input_cache.entry(key).or_insert_with(|| {
                    let i = input_states.len() as u32;
                    input_states.push(amps);
                    i
                });
                InputKind::General(idx)
            };
            mode_inputs.push(kind);
        }

        // Deduplication caches for static gate operators.
        let mut phase_tables: Vec<Vec<C64>> = Vec::new();
        let mut phase_cache: HashMap<(u8, u64), u32> = HashMap::new();
        let mut dense_mats: Vec<Vec<C64>> = Vec::new();
        let mut dense_cache: HashMap<(u8, u64, u64), u32> = HashMap::new();
        let mut parity_mats: Vec<(Vec<C64>, Vec<C64>)> = Vec::new();
        let mut parity_cache: HashMap<(u64, u64), u32> = HashMap::new();
        let mut sum_blocks: Vec<PackedSumBlocks> = Vec::new();
        let mut bs_cache: HashMap<(u64, u64), u32> = HashMap::new();
        let mut givens_cache: HashMap<[u64; 8], u32> = HashMap::new();
        let mut diff_blocks: Vec<PackedDiffBlocks> = Vec::new();
        let mut tms_cache: HashMap<(u64, u64), u32> = HashMap::new();
        let mut quad_ops: Vec<PrecompiledQuadProduct2> = Vec::new();
        let mut quad_cache: HashMap<(bool, u64), u32> = HashMap::new();
        let mut kraus_tables: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut kraus_cache: HashMap<(u8, u64), u32> = HashMap::new();

        let mut dyn_gates: Vec<ModeGate> = Vec::new();
        let mut dyn_two_gates: Vec<TwoModeGate> = Vec::new();
        let mut dyn_homodyne_args: Vec<Arg> = Vec::new();

        let mut quad_eigen: Option<Arc<QuadEigen>> = None;
        let mut quad_bases_cx: Option<Arc<QuadBases>> = None;
        let mut quad_bases_cz: Option<Arc<QuadBases>> = None;
        let mut has_homodyne = false;

        let get_rot_table =
            |phi: f64, tables: &mut Vec<Vec<C64>>, cache: &mut HashMap<(u8, u64), u32>| -> u32 {
                let key = (0u8, norm_f64_bits(phi));
                *cache.entry(key).or_insert_with(|| {
                    let idx = tables.len() as u32;
                    tables.push(
                        (0..cutoff)
                            .map(|n| C64::from_polar(1.0, phi * (n as f64)))
                            .collect(),
                    );
                    idx
                })
            };

        let mut active_modes: Vec<usize> = Vec::new();
        let mut ever_initialized = vec![false; m];
        let mut max_w = 0usize;
        let mut compiled_ops: Vec<CompiledOp> = Vec::with_capacity(circuit_ops.len() * 2);

        for (step, &orig_idx) in order.iter().enumerate() {
            let op = &circuit_ops[orig_idx];
            debug_assert!(!op.args().iter().any(|a| matches!(a, Arg::Parameter { .. })));

            // Ensure every mode touched by `op` is present in `active_modes`.
            let op_modes = op.modes();
            for &mode in &op_modes {
                if !active_modes.contains(&mode) {
                    if !ever_initialized[mode] {
                        ever_initialized[mode] = true;
                        match mode_inputs[mode] {
                            InputKind::Vacuum => compiled_ops.push(CompiledOp::AppendVacuum),
                            InputKind::Fock(n) => compiled_ops.push(CompiledOp::AppendFock(n)),
                            InputKind::Zero => compiled_ops.push(CompiledOp::AppendZero),
                            InputKind::General(idx) => {
                                compiled_ops.push(CompiledOp::AppendState(idx))
                            }
                        }
                    } else {
                        // Mode was previously destructively measured -> fresh vacuum!
                        compiled_ops.push(CompiledOp::AppendVacuum);
                    }
                    active_modes.push(mode);
                    max_w = max_w.max(active_modes.len());
                }
            }

            match op {
                ModeOp::Gate { gate, mode } => {
                    let slot = slot_of(&active_modes, *mode) as u32;
                    match *gate {
                        ModeGate::Rotation { phi } => {
                            if let Some(v) = phi.value() {
                                if v != 0.0 {
                                    let table_idx =
                                        get_rot_table(v, &mut phase_tables, &mut phase_cache);
                                    compiled_ops.push(CompiledOp::Diag1 { slot, table_idx });
                                }
                            } else {
                                let gate_idx = dyn_gates.len() as u32;
                                dyn_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicGate { slot, gate_idx });
                            }
                        }
                        ModeGate::Kerr { kappa } => {
                            if let Some(v) = kappa.value() {
                                if v != 0.0 {
                                    let key = (1u8, norm_f64_bits(v));
                                    let table_idx = *phase_cache.entry(key).or_insert_with(|| {
                                        let idx = phase_tables.len() as u32;
                                        phase_tables.push(
                                            (0..cutoff)
                                                .map(|n| C64::from_polar(1.0, v * ((n * n) as f64)))
                                                .collect(),
                                        );
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::Diag1 { slot, table_idx });
                                }
                            } else {
                                let gate_idx = dyn_gates.len() as u32;
                                dyn_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicGate { slot, gate_idx });
                            }
                        }
                        ModeGate::Displacement { r, phi } => {
                            if let (Some(rv), Some(pv)) = (r.value(), phi.value()) {
                                if rv != 0.0 {
                                    let key = (0u8, norm_f64_bits(rv), norm_f64_bits(pv));
                                    let mat_idx = *dense_cache.entry(key).or_insert_with(|| {
                                        let idx = dense_mats.len() as u32;
                                        dense_mats.push(displacement_matrix(
                                            C64::from_polar(rv, pv),
                                            cutoff,
                                        ));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::Dense1 { slot, mat_idx });
                                }
                            } else {
                                let gate_idx = dyn_gates.len() as u32;
                                dyn_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicGate { slot, gate_idx });
                            }
                        }
                        ModeGate::Squeezing { r, phi } => {
                            if let (Some(rv), Some(pv)) = (r.value(), phi.value()) {
                                if rv != 0.0 {
                                    let key = (norm_f64_bits(rv), norm_f64_bits(pv));
                                    let pair_idx = *parity_cache.entry(key).or_insert_with(|| {
                                        let idx = parity_mats.len() as u32;
                                        parity_mats.push(squeezing_parity_blocks(rv, pv, cutoff));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::Parity1 { slot, pair_idx });
                                }
                            } else {
                                let gate_idx = dyn_gates.len() as u32;
                                dyn_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicGate { slot, gate_idx });
                            }
                        }
                        ModeGate::QuadraticPhase { s } => {
                            if let Some(sv) = s.value() {
                                if sv != 0.0 {
                                    let key = (2u8, norm_f64_bits(sv), 0);
                                    let mat_idx = *dense_cache.entry(key).or_insert_with(|| {
                                        let idx = dense_mats.len() as u32;
                                        dense_mats.push(quadratic_phase_matrix(sv, cutoff));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::Dense1 { slot, mat_idx });
                                }
                            } else {
                                quad_eigen.get_or_insert_with(|| cached_quad_eigen(cutoff));
                                let gate_idx = dyn_gates.len() as u32;
                                dyn_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicGate { slot, gate_idx });
                            }
                        }
                        ModeGate::CubicPhase { gamma } => {
                            if let Some(gv) = gamma.value() {
                                if gv != 0.0 {
                                    let key = (3u8, norm_f64_bits(gv), 0);
                                    let mat_idx = *dense_cache.entry(key).or_insert_with(|| {
                                        let idx = dense_mats.len() as u32;
                                        dense_mats.push(cubic_phase_matrix(gv, cutoff));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::Dense1 { slot, mat_idx });
                                }
                            } else {
                                quad_eigen.get_or_insert_with(|| cached_quad_eigen(cutoff));
                                let gate_idx = dyn_gates.len() as u32;
                                dyn_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicGate { slot, gate_idx });
                            }
                        }
                    }
                }
                ModeOp::TwoModeGate { gate, modes } => {
                    if modes[0] == modes[1] {
                        return Err(Error::InvalidArgument(format!(
                            "mode {} used more than once",
                            modes[0]
                        )));
                    }
                    let slot_a = slot_of(&active_modes, modes[0]) as u32;
                    let slot_b = slot_of(&active_modes, modes[1]) as u32;
                    match *gate {
                        TwoModeGate::BeamSplitter { theta, phi } => {
                            if let (Some(tv), Some(pv)) = (theta.value(), phi.value()) {
                                if tv != 0.0 {
                                    let key = (norm_f64_bits(tv), norm_f64_bits(pv));
                                    let block_idx = *bs_cache.entry(key).or_insert_with(|| {
                                        let idx = sum_blocks.len() as u32;
                                        let raw = beam_splitter_blocks(tv, pv, cutoff);
                                        sum_blocks.push(PackedSumBlocks::from_blocks(&raw, cutoff));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::SumConserving2 {
                                        slot_a,
                                        slot_b,
                                        block_idx,
                                    });
                                }
                            } else {
                                let gate_idx = dyn_two_gates.len() as u32;
                                dyn_two_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicTwoModeGate {
                                    slot_a,
                                    slot_b,
                                    gate_idx,
                                });
                            }
                        }
                        TwoModeGate::TwoModeSqueezing { r, phi } => {
                            if let (Some(rv), Some(pv)) = (r.value(), phi.value()) {
                                if rv != 0.0 {
                                    let key = (norm_f64_bits(rv), norm_f64_bits(pv));
                                    let block_idx = *tms_cache.entry(key).or_insert_with(|| {
                                        let idx = diff_blocks.len() as u32;
                                        let raw = two_mode_squeezing_blocks(rv, pv, cutoff);
                                        diff_blocks.push(PackedDiffBlocks::from_blocks(&raw));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::DiffConserving2 {
                                        slot_a,
                                        slot_b,
                                        block_idx,
                                    });
                                }
                            } else {
                                let gate_idx = dyn_two_gates.len() as u32;
                                dyn_two_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicTwoModeGate {
                                    slot_a,
                                    slot_b,
                                    gate_idx,
                                });
                            }
                        }
                        TwoModeGate::CrossKerr { kappa } => {
                            if let Some(kv) = kappa.value() {
                                if kv != 0.0 {
                                    let key = (2u8, norm_f64_bits(kv));
                                    let table_idx = *phase_cache.entry(key).or_insert_with(|| {
                                        let idx = phase_tables.len() as u32;
                                        phase_tables.push(
                                            (0..cutoff * cutoff)
                                                .map(|ij| {
                                                    let (na, nb) = (ij / cutoff, ij % cutoff);
                                                    C64::from_polar(1.0, kv * ((na * nb) as f64))
                                                })
                                                .collect(),
                                        );
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::CrossKerr {
                                        slot_a,
                                        slot_b,
                                        table_idx,
                                    });
                                }
                            } else {
                                let gate_idx = dyn_two_gates.len() as u32;
                                dyn_two_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicTwoModeGate {
                                    slot_a,
                                    slot_b,
                                    gate_idx,
                                });
                            }
                        }
                        TwoModeGate::ControlledX { s } => {
                            let qe = quad_eigen.get_or_insert_with(|| cached_quad_eigen(cutoff));
                            if let Some(sv) = s.value() {
                                if sv != 0.0 {
                                    let key = (true, norm_f64_bits(sv));
                                    let op_idx = *quad_cache.entry(key).or_insert_with(|| {
                                        let idx = quad_ops.len() as u32;
                                        let bases = if cutoff > QUAD_DENSE_MAX_CUTOFF {
                                            Some(Arc::clone(quad_bases_cx.get_or_insert_with(
                                                || Arc::new(QuadBases::new(qe, cutoff, true)),
                                            )))
                                        } else {
                                            None
                                        };
                                        quad_ops.push(PrecompiledQuadProduct2::new(
                                            qe, bases, cutoff, sv, true,
                                        ));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::QuadProduct2 {
                                        slot_a,
                                        slot_b,
                                        op_idx,
                                    });
                                }
                            } else {
                                quad_bases_cx.get_or_insert_with(|| {
                                    Arc::new(QuadBases::new(qe, cutoff, true))
                                });
                                let gate_idx = dyn_two_gates.len() as u32;
                                dyn_two_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicTwoModeGate {
                                    slot_a,
                                    slot_b,
                                    gate_idx,
                                });
                            }
                        }
                        TwoModeGate::ControlledZ { s } => {
                            let qe = quad_eigen.get_or_insert_with(|| cached_quad_eigen(cutoff));
                            if let Some(sv) = s.value() {
                                if sv != 0.0 {
                                    let key = (false, norm_f64_bits(sv));
                                    let op_idx = *quad_cache.entry(key).or_insert_with(|| {
                                        let idx = quad_ops.len() as u32;
                                        let bases = if cutoff > QUAD_DENSE_MAX_CUTOFF {
                                            Some(Arc::clone(quad_bases_cz.get_or_insert_with(
                                                || Arc::new(QuadBases::new(qe, cutoff, false)),
                                            )))
                                        } else {
                                            None
                                        };
                                        quad_ops.push(PrecompiledQuadProduct2::new(
                                            qe, bases, cutoff, sv, false,
                                        ));
                                        idx
                                    });
                                    compiled_ops.push(CompiledOp::QuadProduct2 {
                                        slot_a,
                                        slot_b,
                                        op_idx,
                                    });
                                }
                            } else {
                                quad_bases_cz.get_or_insert_with(|| {
                                    Arc::new(QuadBases::new(qe, cutoff, false))
                                });
                                let gate_idx = dyn_two_gates.len() as u32;
                                dyn_two_gates.push(*gate);
                                compiled_ops.push(CompiledOp::DynamicTwoModeGate {
                                    slot_a,
                                    slot_b,
                                    gate_idx,
                                });
                            }
                        }
                    }
                }
                ModeOp::Passive { modes, matrix } => {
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
                    let local_modes: Vec<u32> = modes
                        .iter()
                        .map(|&gm| slot_of(&active_modes, gm) as u32)
                        .collect();
                    if k == 1 {
                        let phi = matrix[0].arg();
                        if phi != 0.0 {
                            let table_idx = get_rot_table(phi, &mut phase_tables, &mut phase_cache);
                            compiled_ops.push(CompiledOp::Diag1 {
                                slot: local_modes[0],
                                table_idx,
                            });
                        }
                    } else if k >= 2 {
                        let (givens_ops, diag_phases) = givens_decompose(matrix, k);
                        for (i, &phi) in diag_phases.iter().enumerate() {
                            if phi.abs() > 1e-15 {
                                let table_idx =
                                    get_rot_table(phi, &mut phase_tables, &mut phase_cache);
                                compiled_ops.push(CompiledOp::Diag1 {
                                    slot: local_modes[i],
                                    table_idx,
                                });
                            }
                        }
                        let max_n = 2 * cutoff.saturating_sub(1);
                        for (i, j, u2) in givens_ops.into_iter().rev() {
                            let key: [u64; 8] = std::array::from_fn(|idx| {
                                let z = u2[idx / 2];
                                norm_f64_bits(if idx % 2 == 0 { z.re } else { z.im })
                            });
                            let block_idx = *givens_cache.entry(key).or_insert_with(|| {
                                let idx = sum_blocks.len() as u32;
                                let raw = build_two_mode_blocks(&u2, max_n);
                                sum_blocks.push(PackedSumBlocks::from_blocks(&raw, cutoff));
                                idx
                            });
                            compiled_ops.push(CompiledOp::SumConserving2 {
                                slot_a: local_modes[i],
                                slot_b: local_modes[j],
                                block_idx,
                            });
                        }
                    }
                }
                ModeOp::Channel { channel, mode } => {
                    channel.validate()?;
                    let slot = slot_of(&active_modes, *mode) as u32;
                    match *channel {
                        CvChannel::Loss { eta } => {
                            let key = (0u8, norm_f64_bits(eta));
                            let kraus_idx = *kraus_cache.entry(key).or_insert_with(|| {
                                let idx = kraus_tables.len() as u32;
                                kraus_tables.push(loss_kraus_diags(cutoff, eta));
                                idx
                            });
                            compiled_ops.push(CompiledOp::ChannelLoss { slot, kraus_idx });
                        }
                        CvChannel::ThermalLoss { eta, mean_photons } => {
                            let g = 1.0 + (1.0 - eta) * mean_photons;
                            let loss_eta = eta / g;
                            let lkey = (0u8, norm_f64_bits(loss_eta));
                            let loss_idx = *kraus_cache.entry(lkey).or_insert_with(|| {
                                let idx = kraus_tables.len() as u32;
                                kraus_tables.push(loss_kraus_diags(cutoff, loss_eta));
                                idx
                            });
                            let amp_idx = if g > 1.0 + 1e-15 {
                                let akey = (1u8, norm_f64_bits(g));
                                Some(*kraus_cache.entry(akey).or_insert_with(|| {
                                    let idx = kraus_tables.len() as u32;
                                    kraus_tables.push(amp_kraus_diags(cutoff, g));
                                    idx
                                }))
                            } else {
                                None
                            };
                            compiled_ops.push(CompiledOp::ChannelThermalLoss {
                                slot,
                                loss_idx,
                                amp_idx,
                            });
                        }
                        CvChannel::Dephasing { sigma } => {
                            if sigma > 0.0 {
                                compiled_ops.push(CompiledOp::ChannelDephasing { slot, sigma });
                            }
                        }
                        CvChannel::AdditiveNoise { variance } => {
                            if variance > 0.0 {
                                compiled_ops
                                    .push(CompiledOp::ChannelAdditiveNoise { slot, variance });
                            }
                        }
                    }
                }
                ModeOp::Measure {
                    mode,
                    measurement,
                    result,
                } => {
                    let slot = slot_of(&active_modes, *mode);
                    let slot_u32 = slot as u32;
                    let result_slot = *result as u32;
                    match *measurement {
                        Measurement::PhotonCount => {
                            compiled_ops.push(CompiledOp::MeasurePnr {
                                slot: slot_u32,
                                threshold: false,
                                result_slot,
                            });
                        }
                        Measurement::Threshold => {
                            compiled_ops.push(CompiledOp::MeasurePnr {
                                slot: slot_u32,
                                threshold: true,
                                result_slot,
                            });
                        }
                        Measurement::Homodyne { phi } => {
                            has_homodyne = true;
                            if let Some(v) = phi.value() {
                                let rot_idx = (v != 0.0).then(|| {
                                    get_rot_table(-v, &mut phase_tables, &mut phase_cache)
                                });
                                compiled_ops.push(CompiledOp::MeasureHomodyneStatic {
                                    slot: slot_u32,
                                    rot_idx,
                                    result_slot,
                                });
                            } else {
                                let arg_idx = dyn_homodyne_args.len() as u32;
                                dyn_homodyne_args.push(phi);
                                compiled_ops.push(CompiledOp::MeasureHomodyneDynamic {
                                    slot: slot_u32,
                                    arg_idx,
                                    result_slot,
                                });
                            }
                        }
                        Measurement::Heterodyne => {
                            compiled_ops.push(CompiledOp::MeasureHeterodyne {
                                slot: slot_u32,
                                result_slot,
                            });
                        }
                    }
                    active_modes.remove(slot);
                    continue;
                }
            }

            // Retire any mode whose last_use == step.
            for &gm in &op_modes {
                if last_use[gm] == Some(step)
                    && let Some(slot) = active_modes.iter().position(|&x| x == gm)
                {
                    compiled_ops.push(CompiledOp::Retire { slot: slot as u32 });
                    active_modes.remove(slot);
                }
            }
        }

        // Precompute `cutoff^k` for `k = 0..=max_w` with overflow and
        // workspace allocation-size checking.
        let mut pow_d = Vec::with_capacity(max_w + 1);
        pow_d.push(1usize);
        for k in 1..=max_w {
            let next = pow_d[k - 1].checked_mul(cutoff).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "WindowSampler active state size {cutoff}^{k} overflows usize"
                ))
            })?;
            pow_d.push(next);
        }
        let max_len = pow_d[max_w];
        let workspace_bytes = max_len.checked_mul(2 * std::mem::size_of::<C64>());
        if workspace_bytes.is_none_or(|b| b > isize::MAX as usize) {
            return Err(Error::InvalidArgument(format!(
                "WindowSampler active state size {cutoff}^{max_w} exceeds addressable memory"
            )));
        }

        let homodyne_psi = if has_homodyne {
            precompute_homodyne_grid(cutoff, &sqrt_t, &inv_sqrt)
        } else {
            Vec::new()
        };

        Ok(CompiledWindowPlan {
            cutoff,
            n_results: circuit.n_results(),
            max_len,
            pow_d,
            sqrt_t,
            inv_sqrt,
            input_states,
            phase_tables,
            dense_mats,
            parity_mats,
            sum_blocks,
            diff_blocks,
            quad_ops,
            kraus_tables,
            dyn_gates,
            dyn_two_gates,
            dyn_homodyne_args,
            quad_eigen,
            quad_bases_cx,
            quad_bases_cz,
            homodyne_psi,
            ops: compiled_ops,
        })
    }

    fn run_shot(&self, ws: &mut WindowWorkspace, rng: &mut StdRng) -> Result<Vec<f64>, Error> {
        let d = self.cutoff;
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        ws.amps[0] = one;
        #[cfg(debug_assertions)]
        let mut cur_n_modes = 0usize;
        let mut cur_len = 1usize;
        let mut results = vec![0.0f64; self.n_results];

        for op in &self.ops {
            #[cfg(debug_assertions)]
            debug_assert_eq!(cur_len, self.pow_d[cur_n_modes]);
            match *op {
                CompiledOp::AppendVacuum => {
                    let new_len = cur_len * d;
                    ws.amps[cur_len..new_len].fill(zero);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes += 1;
                    }
                    cur_len = new_len;
                }
                CompiledOp::AppendFock(n) => {
                    let n = n as usize;
                    let new_len = cur_len * d;
                    ws.amps.copy_within(0..cur_len, n * cur_len);
                    ws.amps[..n * cur_len].fill(zero);
                    ws.amps[(n + 1) * cur_len..new_len].fill(zero);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes += 1;
                    }
                    cur_len = new_len;
                }
                CompiledOp::AppendZero => {
                    let new_len = cur_len * d;
                    ws.amps[..new_len].fill(zero);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes += 1;
                    }
                    cur_len = new_len;
                }
                CompiledOp::AppendState(idx) => {
                    let mode_amps = &self.input_states[idx as usize];
                    let new_len = cur_len * d;
                    for n in (1..d).rev() {
                        let cn = mode_amps[n];
                        let off = n * cur_len;
                        if cn.re == 0.0 && cn.im == 0.0 {
                            ws.amps[off..off + cur_len].fill(zero);
                        } else {
                            let (src_part, dst_part) = ws.amps.split_at_mut(off);
                            let src = &src_part[..cur_len];
                            let dst = &mut dst_part[..cur_len];
                            for (y, &x) in dst.iter_mut().zip(src) {
                                *y = x * cn;
                            }
                        }
                    }
                    let c0 = mode_amps[0];
                    if c0.re == 0.0 && c0.im == 0.0 {
                        ws.amps[..cur_len].fill(zero);
                    } else if c0 != one {
                        for z in &mut ws.amps[..cur_len] {
                            *z *= c0;
                        }
                    }
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes += 1;
                    }
                    cur_len = new_len;
                }
                CompiledOp::Diag1 { slot, table_idx } => {
                    apply_diagonal_1_slice(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot as usize],
                        &self.phase_tables[table_idx as usize],
                    );
                }
                CompiledOp::Dense1 { slot, mat_idx } => {
                    apply_dense_1_slice(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot as usize],
                        &self.dense_mats[mat_idx as usize],
                        &mut ws.scratch[..cur_len],
                    );
                }
                CompiledOp::Parity1 { slot, pair_idx } => {
                    let (ref ue, ref uo) = self.parity_mats[pair_idx as usize];
                    apply_parity_1_slice(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot as usize],
                        ue,
                        uo,
                        &mut ws.scratch[..cur_len],
                    );
                }
                CompiledOp::CrossKerr {
                    slot_a,
                    slot_b,
                    table_idx,
                } => {
                    apply_cross_kerr_slice(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot_a as usize],
                        self.pow_d[slot_b as usize],
                        &self.phase_tables[table_idx as usize],
                    );
                }
                CompiledOp::SumConserving2 {
                    slot_a,
                    slot_b,
                    block_idx,
                } => {
                    apply_sum_conserving_2_packed(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot_a as usize],
                        self.pow_d[slot_b as usize],
                        &self.sum_blocks[block_idx as usize],
                        &mut ws.scratch[..cur_len],
                        &mut ws.nz_indices,
                    );
                }
                CompiledOp::DiffConserving2 {
                    slot_a,
                    slot_b,
                    block_idx,
                } => {
                    apply_diff_conserving_2_packed(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot_a as usize],
                        self.pow_d[slot_b as usize],
                        &self.diff_blocks[block_idx as usize],
                        &mut ws.scratch[..cur_len],
                        &mut ws.nz_indices,
                    );
                }
                CompiledOp::QuadProduct2 {
                    slot_a,
                    slot_b,
                    op_idx,
                } => {
                    apply_quad_product_2_slice(
                        &mut ws.amps[..cur_len],
                        d,
                        self.pow_d[slot_a as usize],
                        self.pow_d[slot_b as usize],
                        &self.quad_ops[op_idx as usize],
                        &mut ws.scratch[..cur_len],
                        &mut ws.quad,
                    );
                }
                CompiledOp::DynamicGate { slot, gate_idx } => {
                    let stride = self.pow_d[slot as usize];
                    match self.dyn_gates[gate_idx as usize] {
                        ModeGate::Rotation { phi } => {
                            let v = phi.evaluate(&results)?;
                            if v != 0.0 {
                                for (n, p) in ws.gate_buf[..d].iter_mut().enumerate() {
                                    *p = C64::from_polar(1.0, v * (n as f64));
                                }
                                apply_diagonal_1_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    stride,
                                    &ws.gate_buf[..d],
                                );
                            }
                        }
                        ModeGate::Kerr { kappa } => {
                            let v = kappa.evaluate(&results)?;
                            if v != 0.0 {
                                for (n, p) in ws.gate_buf[..d].iter_mut().enumerate() {
                                    *p = C64::from_polar(1.0, v * ((n * n) as f64));
                                }
                                apply_diagonal_1_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    stride,
                                    &ws.gate_buf[..d],
                                );
                            }
                        }
                        ModeGate::Displacement { r, phi } => {
                            let rv = r.evaluate(&results)?;
                            let pv = phi.evaluate(&results)?;
                            if rv != 0.0 {
                                let mat = ws.ensure_dyn_mat(d * d);
                                displacement_matrix_into(
                                    C64::from_polar(rv, pv),
                                    d,
                                    mat,
                                    &self.sqrt_t,
                                    &self.inv_sqrt,
                                );
                                apply_dense_1_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    stride,
                                    &ws.dyn_mat[..d * d],
                                    &mut ws.scratch[..cur_len],
                                );
                            }
                        }
                        ModeGate::Squeezing { r, phi } => {
                            let rv = r.evaluate(&results)?;
                            let pv = phi.evaluate(&results)?;
                            if rv != 0.0 {
                                let mat = ws.ensure_dyn_mat(d * d);
                                squeezing_matrix_into(rv, pv, d, mat, &self.sqrt_t, &self.inv_sqrt);
                                apply_dense_1_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    stride,
                                    &ws.dyn_mat[..d * d],
                                    &mut ws.scratch[..cur_len],
                                );
                            }
                        }
                        ModeGate::QuadraticPhase { s } => {
                            let sv = s.evaluate(&results)?;
                            if sv != 0.0 {
                                let qe = self
                                    .quad_eigen
                                    .as_ref()
                                    .expect("quad_eigen compiled for dynamic QuadraticPhase");
                                if ws.quad_phases.len() < qe.big {
                                    ws.quad_phases.resize(qe.big, zero);
                                }
                                if ws.dyn_mat.len() < d * d {
                                    ws.dyn_mat.resize(d * d, zero);
                                }
                                quadratic_phase_matrix_into(
                                    qe,
                                    sv,
                                    d,
                                    &mut ws.quad_phases,
                                    &mut ws.dyn_mat,
                                );
                                apply_dense_1_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    stride,
                                    &ws.dyn_mat[..d * d],
                                    &mut ws.scratch[..cur_len],
                                );
                            }
                        }
                        ModeGate::CubicPhase { gamma } => {
                            let gv = gamma.evaluate(&results)?;
                            if gv != 0.0 {
                                let qe = self
                                    .quad_eigen
                                    .as_ref()
                                    .expect("quad_eigen compiled for dynamic CubicPhase");
                                if ws.quad_phases.len() < qe.big {
                                    ws.quad_phases.resize(qe.big, zero);
                                }
                                if ws.dyn_mat.len() < d * d {
                                    ws.dyn_mat.resize(d * d, zero);
                                }
                                cubic_phase_matrix_into(
                                    qe,
                                    gv,
                                    d,
                                    &mut ws.quad_phases,
                                    &mut ws.dyn_mat,
                                );
                                apply_dense_1_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    stride,
                                    &ws.dyn_mat[..d * d],
                                    &mut ws.scratch[..cur_len],
                                );
                            }
                        }
                    }
                }
                CompiledOp::DynamicTwoModeGate {
                    slot_a,
                    slot_b,
                    gate_idx,
                } => {
                    let sa = self.pow_d[slot_a as usize];
                    let sb = self.pow_d[slot_b as usize];
                    match self.dyn_two_gates[gate_idx as usize] {
                        TwoModeGate::BeamSplitter { theta, phi } => {
                            let tv = theta.evaluate(&results)?;
                            let pv = phi.evaluate(&results)?;
                            if tv != 0.0 {
                                beam_splitter_blocks_into(
                                    tv,
                                    pv,
                                    d,
                                    &mut ws.dyn_raw_sum,
                                    &self.sqrt_t,
                                );
                                ws.dyn_packed_sum.repack_from(&ws.dyn_raw_sum, d, false);
                                apply_sum_conserving_2_packed(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    sa,
                                    sb,
                                    &ws.dyn_packed_sum,
                                    &mut ws.scratch[..cur_len],
                                    &mut ws.nz_indices,
                                );
                            }
                        }
                        TwoModeGate::TwoModeSqueezing { r, phi } => {
                            let rv = r.evaluate(&results)?;
                            let pv = phi.evaluate(&results)?;
                            if rv != 0.0 {
                                two_mode_squeezing_blocks_into(
                                    rv,
                                    pv,
                                    d,
                                    &mut ws.dyn_raw_diff,
                                    &self.sqrt_t,
                                    &self.inv_sqrt,
                                );
                                ws.dyn_packed_diff.repack_from(&ws.dyn_raw_diff, false);
                                apply_diff_conserving_2_packed(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    sa,
                                    sb,
                                    &ws.dyn_packed_diff,
                                    &mut ws.scratch[..cur_len],
                                    &mut ws.nz_indices,
                                );
                            }
                        }
                        TwoModeGate::CrossKerr { kappa } => {
                            let kv = kappa.evaluate(&results)?;
                            if kv != 0.0 {
                                let mat = ws.ensure_dyn_mat(d * d);
                                for na in 0..d {
                                    for nb in 0..d {
                                        mat[na * d + nb] =
                                            C64::from_polar(1.0, kv * ((na * nb) as f64));
                                    }
                                }
                                apply_cross_kerr_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    sa,
                                    sb,
                                    &ws.dyn_mat[..d * d],
                                );
                            }
                        }
                        TwoModeGate::ControlledX { s } => {
                            let sv = s.evaluate(&results)?;
                            if sv != 0.0 {
                                let qe = self
                                    .quad_eigen
                                    .as_ref()
                                    .expect("quad_eigen compiled for dynamic CX");
                                let bases = self
                                    .quad_bases_cx
                                    .as_ref()
                                    .expect("quad_bases_cx compiled for dynamic CX");
                                apply_quad_product_2_dynamic_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    sa,
                                    sb,
                                    qe,
                                    bases,
                                    sv,
                                    true,
                                    &mut ws.quad,
                                );
                            }
                        }
                        TwoModeGate::ControlledZ { s } => {
                            let sv = s.evaluate(&results)?;
                            if sv != 0.0 {
                                let qe = self
                                    .quad_eigen
                                    .as_ref()
                                    .expect("quad_eigen compiled for dynamic CZ");
                                let bases = self
                                    .quad_bases_cz
                                    .as_ref()
                                    .expect("quad_bases_cz compiled for dynamic CZ");
                                apply_quad_product_2_dynamic_slice(
                                    &mut ws.amps[..cur_len],
                                    d,
                                    sa,
                                    sb,
                                    qe,
                                    bases,
                                    sv,
                                    false,
                                    &mut ws.quad,
                                );
                            }
                        }
                    }
                }
                CompiledOp::ChannelLoss { slot, kraus_idx } => {
                    apply_loss_kraus_precompiled(
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..cur_len],
                        d,
                        self.pow_d[slot as usize],
                        &self.kraus_tables[kraus_idx as usize],
                        &mut ws.probs,
                        &mut ws.mode_probs,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                }
                CompiledOp::ChannelThermalLoss {
                    slot,
                    loss_idx,
                    amp_idx,
                } => {
                    let stride = self.pow_d[slot as usize];
                    apply_loss_kraus_precompiled(
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..cur_len],
                        d,
                        stride,
                        &self.kraus_tables[loss_idx as usize],
                        &mut ws.probs,
                        &mut ws.mode_probs,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    if let Some(a_idx) = amp_idx {
                        apply_amp_kraus_precompiled(
                            &ws.amps[..cur_len],
                            &mut ws.scratch[..cur_len],
                            d,
                            stride,
                            &self.kraus_tables[a_idx as usize],
                            &mut ws.probs,
                            &mut ws.mode_probs,
                            rng,
                        );
                        std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    }
                }
                CompiledOp::ChannelDephasing { slot, sigma } => {
                    let z: f64 = StandardNormal.sample(rng);
                    let phi = sigma * z;
                    if phi != 0.0 {
                        for (n, p) in ws.gate_buf[..d].iter_mut().enumerate() {
                            *p = C64::from_polar(1.0, phi * (n as f64));
                        }
                        apply_diagonal_1_slice(
                            &mut ws.amps[..cur_len],
                            d,
                            self.pow_d[slot as usize],
                            &ws.gate_buf[..d],
                        );
                    }
                }
                CompiledOp::ChannelAdditiveNoise { slot, variance } => {
                    let sd = variance.sqrt();
                    let zx: f64 = StandardNormal.sample(rng);
                    let zp: f64 = StandardNormal.sample(rng);
                    let alpha = C64::new(0.5 * sd * zx, 0.5 * sd * zp);
                    if alpha.re != 0.0 || alpha.im != 0.0 {
                        let mat = ws.ensure_dyn_mat(d * d);
                        displacement_matrix_into(alpha, d, mat, &self.sqrt_t, &self.inv_sqrt);
                        apply_dense_1_slice(
                            &mut ws.amps[..cur_len],
                            d,
                            self.pow_d[slot as usize],
                            &ws.dyn_mat[..d * d],
                            &mut ws.scratch[..cur_len],
                        );
                    }
                }
                CompiledOp::MeasurePnr {
                    slot,
                    threshold,
                    result_slot,
                } => {
                    let next_len = cur_len / d;
                    let k = measure_photons_and_drop(
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..next_len],
                        d,
                        self.pow_d[slot as usize],
                        &mut ws.probs,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len = next_len;
                    results[result_slot as usize] = if threshold {
                        if k > 0 { 1.0 } else { 0.0 }
                    } else {
                        k as f64
                    };
                }
                CompiledOp::MeasureHomodyneStatic {
                    slot,
                    rot_idx,
                    result_slot,
                } => {
                    let next_len = cur_len / d;
                    let rot = rot_idx.map(|i| self.phase_tables[i as usize].as_slice());
                    let q = measure_homodyne_and_drop(
                        &mut ws.amps[..cur_len],
                        &mut ws.scratch[..next_len],
                        d,
                        self.pow_d[slot as usize],
                        rot,
                        None,
                        &self.homodyne_psi,
                        &self.sqrt_t,
                        &self.inv_sqrt,
                        &mut ws.homodyne,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len = next_len;
                    results[result_slot as usize] = q;
                }
                CompiledOp::MeasureHomodyneDynamic {
                    slot,
                    arg_idx,
                    result_slot,
                } => {
                    let angle = self.dyn_homodyne_args[arg_idx as usize].evaluate(&results)?;
                    let next_len = cur_len / d;
                    let q = measure_homodyne_and_drop(
                        &mut ws.amps[..cur_len],
                        &mut ws.scratch[..next_len],
                        d,
                        self.pow_d[slot as usize],
                        None,
                        Some(angle),
                        &self.homodyne_psi,
                        &self.sqrt_t,
                        &self.inv_sqrt,
                        &mut ws.homodyne,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len = next_len;
                    results[result_slot as usize] = q;
                }
                CompiledOp::MeasureHeterodyne { slot, result_slot } => {
                    let next_len = cur_len / d;
                    let (re, im) = measure_heterodyne_and_drop(
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..next_len],
                        d,
                        self.pow_d[slot as usize],
                        &self.inv_sqrt,
                        &mut ws.heterodyne,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len = next_len;
                    let r = result_slot as usize;
                    results[r] = re;
                    results[r + 1] = im;
                }
                CompiledOp::Retire { slot } => {
                    let next_len = cur_len / d;
                    let _ = measure_photons_and_drop(
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..next_len],
                        d,
                        self.pow_d[slot as usize],
                        &mut ws.probs,
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len = next_len;
                }
            }
        }
        Ok(results)
    }
}

/// Apply a parity-preserving single-mode unitary (such as squeezing) split into
/// even (`d_even × d_even`) and odd (`d_odd × d_odd`) blocks using `Par::Seq`
/// `faer` GEMMs and the caller's reusable `scratch` buffer.
fn apply_parity_1_slice(
    amps: &mut [C64],
    d: usize,
    stride: usize,
    u_even: &[C64],
    u_odd: &[C64],
    scratch: &mut [C64],
) {
    let d_even = d.div_ceil(2);
    let d_odd = d / 2;
    let one = C64::new(1.0, 0.0);
    let ue_mat = MatRef::from_row_major_slice(u_even, d_even, d_even);
    let uo_mat = MatRef::from_row_major_slice(u_odd, d_odd, d_odd);

    if stride == 1 {
        let n_outer = amps.len() / d;
        if n_outer == 1 {
            for r in 0..d_even {
                let mut acc = C64::new(0.0, 0.0);
                let row = r * d_even;
                for c in 0..d_even {
                    acc += u_even[row + c] * amps[2 * c];
                }
                scratch[2 * r] = acc;
            }
            for r in 0..d_odd {
                let mut acc = C64::new(0.0, 0.0);
                let row = r * d_odd;
                for c in 0..d_odd {
                    acc += u_odd[row + c] * amps[2 * c + 1];
                }
                scratch[2 * r + 1] = acc;
            }
            amps.copy_from_slice(&scratch[..d]);
            return;
        }
        let tile = (n_outer / 2).clamp(1, 128);
        for c0 in (0..n_outer).step_by(tile) {
            let cols = (n_outer - c0).min(tile);
            let half = d_even * cols;
            let (in_buf, out_buf) = scratch.split_at_mut(half);
            // Even block (col-major: col `c` holds `d_even` entries)
            for c in 0..cols {
                let base = (c0 + c) * d;
                let dst = c * d_even;
                for r in 0..d_even {
                    in_buf[dst + r] = amps[base + 2 * r];
                }
            }
            {
                let in_m = MatRef::from_column_major_slice(in_buf, d_even, cols);
                let out_m =
                    MatMut::from_column_major_slice_mut(&mut out_buf[..half], d_even, cols);
                faer_matmul(out_m, Accum::Replace, ue_mat, in_m, one, Par::Seq);
            }
            for c in 0..cols {
                let base = (c0 + c) * d;
                let src = c * d_even;
                for r in 0..d_even {
                    amps[base + 2 * r] = out_buf[src + r];
                }
            }
            // Odd block
            if d_odd > 0 {
                let odd_len = d_odd * cols;
                for c in 0..cols {
                    let base = (c0 + c) * d + 1;
                    let dst = c * d_odd;
                    for r in 0..d_odd {
                        in_buf[dst + r] = amps[base + 2 * r];
                    }
                }
                {
                    let in_m = MatRef::from_column_major_slice(&in_buf[..odd_len], d_odd, cols);
                    let out_m =
                        MatMut::from_column_major_slice_mut(&mut out_buf[..odd_len], d_odd, cols);
                    faer_matmul(out_m, Accum::Replace, uo_mat, in_m, one, Par::Seq);
                }
                for c in 0..cols {
                    let base = (c0 + c) * d + 1;
                    let src = c * d_odd;
                    for r in 0..d_odd {
                        amps[base + 2 * r] = out_buf[src + r];
                    }
                }
            }
        }
        return;
    }

    let block = stride * d;
    for chunk in amps.chunks_exact_mut(block) {
        {
            let in_e = MatRef::from_row_major_slice_with_stride(chunk, d_even, stride, 2 * stride);
            let out_e =
                MatMut::from_row_major_slice_mut(&mut scratch[..d_even * stride], d_even, stride);
            faer_matmul(out_e, Accum::Replace, ue_mat, in_e, one, Par::Seq);
        }
        for r in 0..d_even {
            chunk[(2 * r) * stride..(2 * r + 1) * stride]
                .copy_from_slice(&scratch[r * stride..(r + 1) * stride]);
        }
        if d_odd > 0 {
            {
                let in_o = MatRef::from_row_major_slice_with_stride(
                    &chunk[stride..],
                    d_odd,
                    stride,
                    2 * stride,
                );
                let out_o = MatMut::from_row_major_slice_mut(
                    &mut scratch[..d_odd * stride],
                    d_odd,
                    stride,
                );
                faer_matmul(out_o, Accum::Replace, uo_mat, in_o, one, Par::Seq);
            }
            for r in 0..d_odd {
                chunk[(2 * r + 1) * stride..(2 * r + 2) * stride]
                    .copy_from_slice(&scratch[r * stride..(r + 1) * stride]);
            }
        }
    }
}

/// Build a semantics-preserving topological execution order over `circuit.ops()`
/// that pulls operations and measurements as early as mode and classical
/// feed-forward dependencies allow in order to minimize peak simultaneous active
/// window width `W`.
///
/// Guarantees:
/// - Every pair of operations sharing a mode stays in its exact original order.
/// - Every operation with an `Arg::Result` dependency runs strictly after the
///   measurement producing that result slot.
/// - Never increases peak window width compared to the original circuit order.
fn schedule_for_liveness(circuit: &ModeCircuit) -> Vec<usize> {
    let m = circuit.n_modes();
    let ops = circuit.ops();
    let n = ops.len();
    if n <= 1 {
        return (0..n).collect();
    }

    let op_modes: Vec<Vec<usize>> = ops.iter().map(ModeOp::modes).collect();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0usize; n];
    let mut last_op_on_mode: Vec<Option<usize>> = vec![None; m];
    let mut producer_of_result: Vec<Option<usize>> = vec![None; circuit.n_results()];

    let add_edge = |from: usize, to: usize, succ: &mut [Vec<usize>], in_deg: &mut [usize]| {
        if !succ[from].contains(&to) {
            succ[from].push(to);
            in_deg[to] += 1;
        }
    };

    for (idx, op) in ops.iter().enumerate() {
        for &mode in &op_modes[idx] {
            if let Some(prev) = last_op_on_mode[mode] {
                add_edge(prev, idx, &mut succ, &mut in_deg);
            }
            last_op_on_mode[mode] = Some(idx);
        }
        for arg in op.args() {
            if let Arg::Result { result, .. } = arg
                && let Some(prod) = producer_of_result.get(result.index()).copied().flatten()
            {
                add_edge(prod, idx, &mut succ, &mut in_deg);
            }
        }
        if let ModeOp::Measure {
            measurement,
            result,
            ..
        } = op
        {
            for slot in *result..(*result + measurement.n_results()) {
                if slot < producer_of_result.len() {
                    producer_of_result[slot] = Some(idx);
                }
            }
        }
    }

    let op_frees_any: Vec<bool> = ops
        .iter()
        .enumerate()
        .map(|(idx, op)| {
            matches!(op, ModeOp::Measure { .. })
                || op_modes[idx]
                    .iter()
                    .any(|&mode| last_op_on_mode[mode] == Some(idx))
        })
        .collect();

    // Priority tier (smaller executes earlier):
    //   0: all touched modes already active AND frees at least one mode (strict shrink)
    //   1: all touched modes already active (zero growth)
    //   2: activates at least one new mode (tie-broken by original op index)
    // Because every mode has a strict total order in the DAG, at most one ready
    // operation can touch any given mode, so an operation's tier cannot change
    // while it waits in the ready heap.
    let tier_of = |u: usize, active: &[bool]| -> u8 {
        if op_modes[u].iter().any(|&mode| !active[mode]) {
            2
        } else if op_frees_any[u] {
            0
        } else {
            1
        }
    };

    let mut active = vec![false; m];
    let mut heap: BinaryHeap<Reverse<(u8, usize)>> = BinaryHeap::with_capacity(n);
    for (u, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            heap.push(Reverse((tier_of(u, &active), u)));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse((_, u))) = heap.pop() {
        order.push(u);
        for &mode in &op_modes[u] {
            active[mode] = true;
        }
        if let ModeOp::Measure { mode, .. } = ops[u] {
            active[mode] = false;
        } else {
            for &mode in &op_modes[u] {
                if last_op_on_mode[mode] == Some(u) {
                    active[mode] = false;
                }
            }
        }
        for &v in &succ[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                heap.push(Reverse((tier_of(v, &active), v)));
            }
        }
    }

    debug_assert_eq!(order.len(), n);

    let orig_order: Vec<usize> = (0..n).collect();
    if window_width_for_order(m, ops, &order) <= window_width_for_order(m, ops, &orig_order) {
        order
    } else {
        orig_order
    }
}

fn window_width_for_order(n_modes: usize, ops: &[ModeOp], order: &[usize]) -> usize {
    let last_use = compute_last_use_scheduled(n_modes, ops, order);
    let mut active = vec![false; n_modes];
    let mut cur = 0usize;
    let mut max_w = 0usize;

    for (step, &orig_idx) in order.iter().enumerate() {
        let op = &ops[orig_idx];
        for mode in op.modes() {
            if !active[mode] {
                active[mode] = true;
                cur += 1;
                max_w = max_w.max(cur);
            }
        }
        if let ModeOp::Measure { mode, .. } = *op {
            if active[mode] {
                active[mode] = false;
                cur -= 1;
            }
        } else {
            for mode in op.modes() {
                if last_use[mode] == Some(step) && active[mode] {
                    active[mode] = false;
                    cur -= 1;
                }
            }
        }
    }
    max_w
}

fn compute_last_use_scheduled(
    n_modes: usize,
    ops: &[ModeOp],
    order: &[usize],
) -> Vec<Option<usize>> {
    let mut last = vec![None; n_modes];
    for (step, &orig_idx) in order.iter().enumerate() {
        for mode in ops[orig_idx].modes() {
            last[mode] = Some(step);
        }
    }
    last
}

#[inline]
fn slot_of(active: &[usize], global_mode: usize) -> usize {
    active
        .iter()
        .position(|&m| m == global_mode)
        .expect("mode must be active")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::{FixedNFockState, ModeState};
    use std::collections::HashMap;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn time_bin_loop_window_width_is_two() {
        // 100-mode time-bin loop (single delay line): only 2 modes ever live at once!
        let m = 100;
        let mut c = ModeCircuit::new(m);
        for i in 0..m {
            c.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..(m - 1) {
            c.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
            c.measure_photons(i);
        }
        c.measure_photons(m - 1);

        assert_eq!(WindowSampler::max_window_width(&c), 2);

        let mut rng = StdRng::seed_from_u64(42);
        let samples = WindowSampler::sample(&c, 8, 50, &mut rng).unwrap();
        assert_eq!(samples.len(), 50);

        // Inline loss channels inside ModeCircuit keep window width == 2 and
        // match exact expected photon survival η = 0.7!
        let mut noisy = ModeCircuit::new(10);
        for i in 0..10 {
            noisy.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..9 {
            noisy
                .apply_channel(crate::cv::CvChannel::Loss { eta: 0.7 }, i)
                .unwrap();
            noisy.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
            noisy.measure_photons(i);
        }
        noisy
            .apply_channel(crate::cv::CvChannel::Loss { eta: 0.7 }, 9)
            .unwrap();
        noisy.measure_photons(9);
        assert_eq!(WindowSampler::max_window_width(&noisy), 2);
        let n_samples = WindowSampler::sample(&noisy, 8, 400, &mut rng).unwrap();
        let mean_total: f64 = n_samples.iter().map(|r| r.iter().sum::<f64>()).sum::<f64>() / 400.0;
        // Analytic recurrence for loss η = 0.7 before each 50:50 BS:
        // m_0 = 1, d_i = m_{i+1} = 0.5 * (η * m_i + 1) for i < 9, d_9 = η * m_9.
        let mut m_cur = 1.0f64;
        let mut exact_total = 0.0f64;
        for _ in 0..9 {
            let next = 0.5 * (0.7 * m_cur + 1.0);
            exact_total += next;
            m_cur = next;
        }
        exact_total += 0.7 * m_cur;
        assert!(
            (mean_total - exact_total).abs() < 0.25,
            "expected ~{exact_total:.4} surviving photons, got {mean_total:.4}"
        );
        for row in &samples {
            assert_eq!(row.len(), m);
            // Total photons conserved across all 100 time bins (small cutoff leakage possible
            // only if >= 8 photons bunch into one bin, astronomically rare for 50:50 chain).
            let sum: f64 = row.iter().sum();
            assert!((sum - m as f64).abs() < 1e-9, "sum={sum}");
        }
    }

    #[test]
    fn window_sampler_matches_exact_fixed_n_tvd() {
        // 4-mode nearest-neighbour chain with 4 photons -> window width 2!
        let mut c = ModeCircuit::new(4);
        for i in 0..4 {
            c.set_input(i, ModeState::Fock(1)).unwrap();
        }
        c.beam_splitter(0.6, 0.2, 0, 1);
        c.measure_photons(0);
        c.beam_splitter(0.8, -0.4, 1, 2);
        c.measure_photons(1);
        c.beam_splitter(0.5, 0.7, 2, 3);
        c.measure_photons(2);
        c.measure_photons(3);

        assert_eq!(WindowSampler::max_window_width(&c), 2);

        // Build exact unitary version (measurements at the end commute since
        // no later gate touches a measured mode!).
        let mut c_unitary = ModeCircuit::new(4);
        for i in 0..4 {
            c_unitary.set_input(i, ModeState::Fock(1)).unwrap();
        }
        c_unitary
            .beam_splitter(0.6, 0.2, 0, 1)
            .beam_splitter(0.8, -0.4, 1, 2)
            .beam_splitter(0.5, 0.7, 2, 3);
        let exact = FixedNFockState::from_circuit(&c_unitary).unwrap();

        let mut rng = StdRng::seed_from_u64(7);
        let shots = 30_000;
        let samples = WindowSampler::sample(&c, 6, shots, &mut rng).unwrap();
        let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples {
            let pat: Vec<usize> = row.into_iter().map(|x| x as usize).collect();
            *counts.entry(pat).or_insert(0) += 1;
        }

        let mut tvd = 0.0;
        for pat in exact.basis() {
            let p_exact = exact.probability(&pat).unwrap();
            let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
            tvd += (p_emp - p_exact).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "WindowSampler TVD={tvd}");
    }

    #[test]
    fn precompiled_all_static_gates_and_passive_match_fock_state() {
        use crate::cv::FockState;

        // 3-mode circuit (W = 3) exercising EVERY static gate family, real &
        // complex 2-mode blocks on both (0,1) [s_lo=1] and (1,2) [s_lo=d],
        // and a 3-mode Passive unitary block.
        let mut c_unitary = ModeCircuit::new(3);
        c_unitary
            .set_input(0, ModeState::Fock(1))
            .unwrap()
            .set_input(1, ModeState::Coherent { r: 0.35, phi: -0.4 })
            .unwrap()
            .set_input(2, ModeState::Squeezed { r: 0.25, phi: 0.3 })
            .unwrap()
            // Identity-parameter gates (must preserve liveness & no-op cleanly)
            .rotation(0.0, 0)
            .displace(0.0, 0.5, 1)
            .beam_splitter(0.0, 0.0, 0, 1)
            // Real BS on (0,1) [s_lo=1] and (1,2) [s_lo=d]
            .beam_splitter(0.45, 0.0, 0, 1)
            .beam_splitter(0.35, 0.0, 1, 2)
            // Complex BS on (0,1) and (1,2)
            .beam_splitter(0.3, 0.6, 0, 1)
            .beam_splitter(0.25, -0.5, 1, 2)
            // Real and complex TMS on (0,1) and (1,2)
            .two_mode_squeeze(0.15, 0.0, 0, 1)
            .two_mode_squeeze(0.12, 0.7, 1, 2)
            // Single-mode static gates (diagonal + dense)
            .rotation(0.4, 0)
            .kerr(0.25, 1)
            .displace(0.2, 0.3, 2)
            .squeeze(0.15, -0.4, 0)
            .quadratic_phase(0.18, 1)
            .cubic_phase(0.04, 2)
            // Remaining two-mode static gates: CrossKerr, CX, CZ
            .cross_kerr(-0.3, 0, 2)
            .cx(0.12, 0, 1)
            .cz(-0.1, 1, 2);

        // 3x3 DFT unitary as a ModeOp::Passive block
        let s3 = 1.0 / 3.0f64.sqrt();
        let w = C64::from_polar(1.0, std::f64::consts::TAU / 3.0);
        let dft3 = vec![
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            w * s3,
            w * w * s3,
            C64::new(s3, 0.0),
            w * w * s3,
            w * s3,
        ];
        c_unitary.passive(&[0, 1, 2], dft3).unwrap();
        // Also 1-mode passive block
        c_unitary
            .passive(&[1], vec![C64::from_polar(1.0, 0.37)])
            .unwrap();

        let d = 10;
        let exact = FockState::from_circuit(&c_unitary, d).unwrap();
        assert!(exact.truncation_error() < 1e-2);

        let mut c_meas = c_unitary.clone();
        c_meas.measure_photons(0);
        c_meas.measure_photons(1);
        c_meas.measure_photons(2);

        assert_eq!(WindowSampler::max_window_width(&c_meas), 3);

        let mut rng = StdRng::seed_from_u64(1234);
        let shots = 8_000;
        let samples = WindowSampler::sample(&c_meas, d, shots, &mut rng).unwrap();
        assert_eq!(samples.len(), shots);

        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for row in samples {
            let pat = [row[0] as usize, row[1] as usize, row[2] as usize];
            *counts.entry(pat).or_insert(0) += 1;
        }

        let norm = exact.norm_sqr();
        let mut tvd = 0.0;
        for n0 in 0..d {
            for n1 in 0..d {
                for n2 in 0..d {
                    let p_exact = exact.probability(&[n0, n1, n2]).unwrap() / norm;
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / (shots as f64);
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.03, "all-static-gates TVD={tvd}");
    }

    #[test]
    fn dynamic_feedforward_gates_and_homodyne_match_fock_state() {
        use crate::cv::FockState;

        // Measure mode 0 (HOM bunched 0 or 2 photons), feed forward into
        // dynamic displacement, rotation, Kerr, squeezing, BS, TMS, CrossKerr,
        // CX, CZ, and dynamic homodyne angle!
        let mut c = ModeCircuit::new(3);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        let m0 = c.measure_photons(0);
        // Feed-forward on remaining modes (1, 2):
        c.displace(0.25 * m0, 0.1 * m0, 1);
        c.rotation(0.15 * m0, 1);
        c.kerr(0.05 * m0, 1);
        c.squeeze(0.1 * m0, 0.0, 2);
        c.quadratic_phase(0.05 * m0, 2);
        c.cubic_phase(0.01 * m0, 2);
        c.beam_splitter(0.2 * m0, 0.1, 1, 2);
        c.two_mode_squeeze(0.08 * m0, 0.0, 1, 2);
        c.cross_kerr(0.05 * m0, 1, 2);
        c.cx(0.05 * m0, 1, 2);
        c.cz(0.05 * m0, 1, 2);
        c.measure_photons(1);
        c.measure_homodyne(0.25 * m0 + 0.1, 2);

        let d = 8;
        let shots = 400;
        let mut rng_w = StdRng::seed_from_u64(55);
        let mut rng_f = StdRng::seed_from_u64(99);
        let w_samples = WindowSampler::sample(&c, d, shots, &mut rng_w).unwrap();
        let f_samples = FockState::sample(&c, d, shots, &mut rng_f).unwrap();

        assert_eq!(w_samples.len(), shots);
        for col in 0..3 {
            let mw: f64 = w_samples.iter().map(|r| r[col]).sum::<f64>() / shots as f64;
            let mf: f64 = f_samples.iter().map(|r| r[col]).sum::<f64>() / shots as f64;
            assert!(
                (mw - mf).abs() < 0.18,
                "feedforward col {col}: window={mw:.4} vs fock={mf:.4}"
            );
        }
    }

    #[test]
    fn inline_all_cv_channels_match_density_matrix() {
        use crate::cv::{CvChannel, FockDensityMatrix};

        let mut c_dm = ModeCircuit::new(2);
        c_dm.set_input(0, ModeState::Fock(2)).unwrap();
        c_dm.set_input(1, ModeState::Coherent { r: 0.6, phi: 0.2 })
            .unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.75 }, 0)
            .unwrap();
        c_dm.apply_channel(
            CvChannel::ThermalLoss {
                eta: 0.8,
                mean_photons: 0.3,
            },
            1,
        )
        .unwrap();
        c_dm.apply_channel(CvChannel::Dephasing { sigma: 0.5 }, 1)
            .unwrap();
        c_dm.apply_channel(CvChannel::AdditiveNoise { variance: 0.25 }, 0)
            .unwrap();
        c_dm.beam_splitter(0.5, 0.2, 0, 1);

        let d = 14;
        let dm = FockDensityMatrix::from_circuit(&c_dm, d).unwrap();
        let want_n0 = dm.mean_photons(0).unwrap();
        let want_n1 = dm.mean_photons(1).unwrap();
        let want_x0 = dm.mean_x(0).unwrap();

        let mut c_pnr = c_dm.clone();
        c_pnr.measure_photons(0);
        c_pnr.measure_photons(1);

        let mut rng = StdRng::seed_from_u64(314);
        let shots = 4_000;
        let samples = WindowSampler::sample(&c_pnr, d, shots, &mut rng).unwrap();
        let got_n0: f64 = samples.iter().map(|r| r[0]).sum::<f64>() / shots as f64;
        let got_n1: f64 = samples.iter().map(|r| r[1]).sum::<f64>() / shots as f64;
        assert!(
            (got_n0 - want_n0).abs() < 0.08,
            "mode 0 mean_n: got {got_n0:.4}, want {want_n0:.4}"
        );
        assert!(
            (got_n1 - want_n1).abs() < 0.08,
            "mode 1 mean_n: got {got_n1:.4}, want {want_n1:.4}"
        );

        let mut c_hom = c_dm.clone();
        c_hom.measure_homodyne(0.0, 0);
        c_hom.measure_photons(1);
        let hom_samples = WindowSampler::sample(&c_hom, d, 3_000, &mut rng).unwrap();
        let got_x0: f64 = hom_samples.iter().map(|r| r[0]).sum::<f64>() / 3_000.0;
        assert!(
            (got_x0 - want_x0).abs() < 0.12,
            "mode 0 mean_x: got {got_x0:.4}, want {want_x0:.4}"
        );
    }

    #[test]
    fn all_four_measurement_types_match_exact_moments() {
        use crate::cv::GaussianState;

        // 4 independent squeezed-displaced modes measured sequentially with
        // all 4 detectors so the sliding window stays at width W = 1.
        let mut c_g = ModeCircuit::new(4);
        let mut c = ModeCircuit::new(4);
        for m in 0..4 {
            let phi_sq = 0.2 * (m as f64);
            let phi_d = -0.3 + 0.15 * (m as f64);
            c_g.squeeze(0.35, phi_sq, m).displace(0.55, phi_d, m);
            c.squeeze(0.35, phi_sq, m).displace(0.55, phi_d, m);
            match m {
                0 => {
                    c.measure_photons(0);
                }
                1 => {
                    c.measure_threshold(1);
                }
                2 => {
                    c.measure_homodyne(0.4, 2);
                }
                3 => {
                    c.measure_heterodyne(3);
                }
                _ => unreachable!(),
            }
        }
        let g = GaussianState::from_circuit(&c_g).unwrap();

        assert_eq!(WindowSampler::max_window_width(&c), 1);

        let mut rng = StdRng::seed_from_u64(808);
        let shots = 3_000;
        let samples = WindowSampler::sample(&c, 16, shots, &mut rng).unwrap();
        assert_eq!(samples.len(), shots);
        assert!(samples.iter().all(|r| r.len() == 5));

        let mean_n0: f64 = samples.iter().map(|r| r[0]).sum::<f64>() / shots as f64;
        let click_p1: f64 = samples.iter().map(|r| r[1]).sum::<f64>() / shots as f64;
        let mean_q2: f64 = samples.iter().map(|r| r[2]).sum::<f64>() / shots as f64;
        let mean_re3: f64 = samples.iter().map(|r| r[3]).sum::<f64>() / shots as f64;
        let mean_im3: f64 = samples.iter().map(|r| r[4]).sum::<f64>() / shots as f64;

        let want_n0 = g.mean_photons(0);
        // Exact vacuum probability on mode 1 via single-mode GaussianState:
        let mut c1 = ModeCircuit::new(1);
        c1.squeeze(0.35, 0.2, 0).displace(0.55, -0.15, 0);
        let p0_m1 = GaussianState::from_circuit(&c1)
            .unwrap()
            .fock_probability(&[0])
            .unwrap();
        let want_q2 = g.mean_x(2) * 0.4f64.cos() + g.mean_p(2) * 0.4f64.sin();

        assert!((mean_n0 - want_n0).abs() < 0.08, "{mean_n0} vs {want_n0}");
        assert!(
            (click_p1 - (1.0 - p0_m1)).abs() < 0.04,
            "{click_p1} vs {}",
            1.0 - p0_m1
        );
        assert!((mean_q2 - want_q2).abs() < 0.08, "{mean_q2} vs {want_q2}");
        assert!(
            (mean_re3 - 0.5 * g.mean_x(3)).abs() < 0.08,
            "{mean_re3} vs {}",
            0.5 * g.mean_x(3)
        );
        assert!(
            (mean_im3 - 0.5 * g.mean_p(3)).abs() < 0.08,
            "{mean_im3} vs {}",
            0.5 * g.mean_p(3)
        );
    }

    #[test]
    fn mode_reuse_after_destructive_measurement_resets_to_vacuum() {
        // Mode 0 starts in |2⟩, is measured (always 2, resets to |0⟩), then
        // reused with a displacement D(0.7) -> mean photon number must be |0.7|² = 0.49
        // (NOT |2⟩ displaced!), and measured again.
        let mut c = ModeCircuit::new(2);
        c.set_input(0, ModeState::Fock(2)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.measure_photons(0);
        // Mode 0 is now fresh vacuum |0⟩; interfere with mode 1 (|1⟩) on 50:50 BS!
        c.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        c.measure_photons(0);
        c.measure_photons(1);
        // Reuse mode 0 a second time: displace vacuum by 0.7 and measure PNR.
        c.displace(0.7, 0.0, 0);
        c.measure_photons(0);

        assert_eq!(WindowSampler::max_window_width(&c), 2);

        let mut rng = StdRng::seed_from_u64(42);
        let shots = 2_000;
        let samples = WindowSampler::sample(&c, 10, shots, &mut rng).unwrap();
        for row in &samples {
            assert_eq!(row.len(), 4);
            // First measurement always sees the initial |2⟩.
            assert_eq!(row[0], 2.0);
            // After reset to |0⟩, BS with |1⟩ conserves 1 photon total!
            assert_eq!(row[1] + row[2], 1.0);
        }
        let mean_reused: f64 = samples.iter().map(|r| r[3]).sum::<f64>() / shots as f64;
        assert!(
            (mean_reused - 0.49).abs() < 0.05,
            "reused mode mean_n={mean_reused:.4}, expected 0.49"
        );
    }

    #[test]
    fn edge_cases_and_validation() {
        let mut rng = StdRng::seed_from_u64(1);

        // Empty circuit
        let empty = ModeCircuit::new(3);
        assert_eq!(WindowSampler::max_window_width(&empty), 0);
        let res = WindowSampler::sample(&empty, 4, 10, &mut rng).unwrap();
        assert_eq!(res.len(), 10);
        assert!(res.iter().all(Vec::is_empty));

        // Zero shots
        let res0 = WindowSampler::sample(&empty, 4, 0, &mut rng).unwrap();
        assert!(res0.is_empty());

        // cutoff == 0 rejected
        assert!(WindowSampler::sample(&empty, 0, 1, &mut rng).is_err());

        // Mixed input rejected
        let mut mixed = ModeCircuit::new(1);
        mixed
            .set_input(0, ModeState::Thermal { mean_photons: 0.5 })
            .unwrap();
        assert!(WindowSampler::sample(&mixed, 4, 1, &mut rng).is_err());

        // Zero-temperature thermal state is pure vacuum and succeeds
        let mut zero_th = ModeCircuit::new(1);
        zero_th
            .set_input(0, ModeState::Thermal { mean_photons: 0.0 })
            .unwrap();
        zero_th.measure_photons(0);
        let res_th = WindowSampler::sample(&zero_th, 1, 5, &mut rng).unwrap();
        assert_eq!(res_th, vec![vec![0.0]; 5]);

        // Unmeasured modes retired together on a two-mode gate + truncated Fock input
        let mut c_retire = ModeCircuit::new(3);
        c_retire.set_input(0, ModeState::Fock(1)).unwrap();
        c_retire.set_input(1, ModeState::Fock(1)).unwrap();
        c_retire.set_input(2, ModeState::Fock(1)).unwrap();
        c_retire.beam_splitter(FRAC_PI_4, 0.0, 0, 1); // both 0 and 1 retired here!
        c_retire.measure_photons(2);
        let res_r = WindowSampler::sample(&c_retire, 4, 10, &mut rng).unwrap();
        assert_eq!(res_r, vec![vec![1.0]; 10]);

        // Deterministic reproducibility (both sequential < 32 and parallel >= 32)
        let mut c_det = ModeCircuit::new(4);
        for i in 0..4 {
            c_det.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..3 {
            c_det.beam_splitter(0.6, 0.2, i, i + 1);
            c_det.measure_photons(i);
        }
        c_det.measure_photons(3);

        for &n_shots in &[10usize, 64usize] {
            let mut r1 = StdRng::seed_from_u64(999);
            let mut r2 = StdRng::seed_from_u64(999);
            let s1 = WindowSampler::sample(&c_det, 6, n_shots, &mut r1).unwrap();
            let s2 = WindowSampler::sample(&c_det, 6, n_shots, &mut r2).unwrap();
            assert_eq!(s1, s2);
        }

        // Truncated Fock input in the dense path (`AppendZero`: Fock(10) with cutoff = 4
        // paired with a non-Fock Coherent input so the dense cutoff Fock engine runs).
        let mut c_trunc = ModeCircuit::new(2);
        c_trunc.set_input(0, ModeState::Fock(10)).unwrap();
        c_trunc
            .set_input(1, ModeState::Coherent { r: 0.4, phi: 0.0 })
            .unwrap();
        c_trunc.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        c_trunc.measure_photons(0);
        c_trunc.measure_photons(1);
        let res_trunc = WindowSampler::sample(&c_trunc, 4, 5, &mut rng).unwrap();
        assert_eq!(res_trunc, vec![vec![0.0, 0.0]; 5]);

        // cutoff == 1 with two-mode gates (BS, TMS, CrossKerr, CX, CZ)
        let mut c_d1 = ModeCircuit::new(2);
        c_d1.beam_splitter(0.5, 0.2, 0, 1)
            .two_mode_squeeze(0.3, 0.1, 1, 0)
            .cross_kerr(0.4, 1, 0)
            .cx(0.2, 1, 0)
            .cz(0.2, 0, 1);
        c_d1.measure_photons(0);
        c_d1.measure_photons(1);
        let res_d1 = WindowSampler::sample(&c_d1, 1, 4, &mut rng).unwrap();
        assert_eq!(res_d1, vec![vec![0.0, 0.0]; 4]);

        // Deduplicated general input reused across multiple modes + Loss(0), Loss(1),
        // ThermalLoss(0, 0.5)
        let mut c_ch = ModeCircuit::new(3);
        let sq = ModeState::Squeezed { r: 0.3, phi: 0.1 };
        c_ch.set_input(0, sq.clone()).unwrap();
        c_ch.set_input(1, sq).unwrap();
        c_ch.set_input(2, ModeState::Fock(2)).unwrap();
        c_ch.apply_channel(CvChannel::Loss { eta: 0.0 }, 2).unwrap();
        c_ch.apply_channel(CvChannel::Loss { eta: 1.0 }, 0).unwrap();
        c_ch.apply_channel(
            CvChannel::ThermalLoss {
                eta: 0.0,
                mean_photons: 0.5,
            },
            1,
        )
        .unwrap();
        c_ch.measure_photons(2);
        c_ch.measure_photons(0);
        c_ch.measure_photons(1);
        let res_ch = WindowSampler::sample(&c_ch, 8, 20, &mut rng).unwrap();
        // Mode 2 went through complete loss (eta = 0) -> always 0 photons!
        assert!(res_ch.iter().all(|r| r[0] == 0.0));

        // Workspace size overflow (`usize` overflow AND `isize::MAX` byte limit)
        // in the dense cutoff Fock path returns Err instead of panicking.
        // Use a Coherent input on mode 0 and a forward+backward sweep so all
        // modes are irreducibly live simultaneously (W = m even after scheduling).
        let mut c_big = ModeCircuit::new(20);
        c_big
            .set_input(0, ModeState::Coherent { r: 0.3, phi: 0.0 })
            .unwrap();
        for i in 0..19 {
            c_big.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in (0..19).rev() {
            c_big.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in 0..20 {
            c_big.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c_big), 20);
        assert!(WindowSampler::sample(&c_big, 16, 1, &mut rng).is_err());

        // 4^29 = 2^58 fits in usize and 2 * 16 * 2^58 = 2^63 fits in usize
        // without overflow, but exceeds isize::MAX (2^63 - 1).
        let mut c_oom = ModeCircuit::new(29);
        c_oom
            .set_input(0, ModeState::Coherent { r: 0.3, phi: 0.0 })
            .unwrap();
        for i in 0..28 {
            c_oom.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in (0..28).rev() {
            c_oom.beam_splitter(0.5, 0.0, i, i + 1);
        }
        for i in 0..29 {
            c_oom.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c_oom), 29);
        assert!(WindowSampler::sample(&c_oom, 4, 1, &mut rng).is_err());
    }

    #[test]
    fn compiled_plan_exact_amplitudes_nonsequential_order_and_reversed_pairs() {
        use crate::cv::FockState;

        // 4-mode unitary circuit touching modes in order [2, 0, 3, 1] with
        // reversed two-mode pairs (sa > sb), deduplicated Passive blocks, and
        // static Factored CX/CZ tested separately at d = 14.
        let mut c = ModeCircuit::new(4);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Coherent { r: 0.3, phi: 0.2 })
            .unwrap();
        c.set_input(2, ModeState::Squeezed { r: 0.2, phi: -0.3 })
            .unwrap();
        c.set_input(3, ModeState::Coherent { r: 0.3, phi: 0.2 })
            .unwrap();

        // First touch order: 2, 0, 3, 1 -> local slots: 2->0, 0->1, 3->2, 1->3.
        c.beam_splitter(0.5, 0.25, 2, 0)
            .beam_splitter(0.4, 0.0, 3, 2) // reversed local slots (2, 0) -> sa > sb!
            .two_mode_squeeze(0.15, 0.3, 1, 0) // local slots (3, 1) -> sa > sb!
            .cross_kerr(0.2, 3, 1)
            .cx(0.1, 1, 2)
            .cz(-0.1, 3, 0);

        let s3 = 1.0 / 3.0f64.sqrt();
        let w = C64::from_polar(1.0, std::f64::consts::TAU / 3.0);
        let dft3 = vec![
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            w * s3,
            w * w * s3,
            C64::new(s3, 0.0),
            w * w * s3,
            w * s3,
        ];
        // Apply identical Passive block twice to exercise Givens deduplication!
        c.passive(&[3, 0, 2], dft3.clone()).unwrap();
        c.passive(&[3, 0, 2], dft3).unwrap();

        let d = 5;
        let exact = FockState::from_circuit(&c, d).unwrap();
        let input_amps: Vec<Vec<C64>> = c
            .inputs()
            .iter()
            .map(|s| s.fock_amplitudes(d).unwrap())
            .collect();
        let orig_order: Vec<usize> = (0..c.ops().len()).collect();
        let mut plan = CompiledWindowPlan::compile(&c, &orig_order, d, input_amps).unwrap();
        // Verify deduplication: 2 identical general inputs (modes 1 and 3) -> 1 entry.
        assert_eq!(plan.input_states.len(), 2);
        // Remove Retire ops so the final 4-mode state remains in `ws.amps`.
        plan.ops
            .retain(|op| !matches!(op, CompiledOp::Retire { .. }));
        let mut ws = WindowWorkspace::new(&plan);
        let mut rng = StdRng::seed_from_u64(0);
        let _ = plan.run_shot(&mut ws, &mut rng).unwrap();

        // Slot permutation: local slot [0, 1, 2, 3] == global mode [2, 0, 3, 1].
        for g0 in 0..d {
            for g1 in 0..d {
                for g2 in 0..d {
                    for g3 in 0..d {
                        let want = exact.amplitude(&[g0, g1, g2, g3]).unwrap();
                        let local_idx = g2 + g0 * d + g3 * d * d + g1 * d * d * d;
                        let got = ws.amps[local_idx];
                        assert!(
                            (got - want).norm() < 1e-12,
                            "mismatch at [{g0},{g1},{g2},{g3}]: {got} vs {want}"
                        );
                    }
                }
            }
        }

        // Also test static Factored CX/CZ at d = 14 (> QUAD_DENSE_MAX_CUTOFF = 12).
        let mut c14 = ModeCircuit::new(2);
        c14.set_input(0, ModeState::Fock(1)).unwrap();
        c14.set_input(1, ModeState::Coherent { r: 0.4, phi: 0.1 })
            .unwrap();
        c14.cx(0.2, 1, 0).cz(-0.15, 0, 1);
        let d14 = 14;
        let exact14 = FockState::from_circuit(&c14, d14).unwrap();
        let in14: Vec<Vec<C64>> = c14
            .inputs()
            .iter()
            .map(|s| s.fock_amplitudes(d14).unwrap())
            .collect();
        let orig_order14: Vec<usize> = (0..c14.ops().len()).collect();
        let mut plan14 = CompiledWindowPlan::compile(&c14, &orig_order14, d14, in14).unwrap();
        plan14
            .ops
            .retain(|op| !matches!(op, CompiledOp::Retire { .. }));
        let mut ws14 = WindowWorkspace::new(&plan14);
        let _ = plan14.run_shot(&mut ws14, &mut rng).unwrap();
        // First touched by cx(1, 0): local slot 0 = global mode 1, local slot 1 = global mode 0!
        for g0 in 0..d14 {
            for g1 in 0..d14 {
                let want = exact14.amplitude(&[g0, g1]).unwrap();
                let got = ws14.amps[g1 + g0 * d14];
                assert!(
                    (got - want).norm() < 1e-12,
                    "d=14 mismatch at [{g0},{g1}]: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn bs_fock_pmf_matches_fixed_n_and_handles_large_n_without_overflow() {
        let mut ws = BsPmfScratch::default();
        let mut pmf = Vec::new();
        let thetas = [
            0.0,
            1e-7,
            0.25,
            FRAC_PI_4,
            1.1,
            std::f64::consts::FRAC_PI_2 - 1e-7,
            std::f64::consts::FRAC_PI_2,
        ];

        // Exact agreement with FixedNFockState across all small/medium (n_a, n_b).
        for &theta in &thetas {
            let (sv, cv) = theta.sin_cos();
            let t = cv * cv;
            let r = sv * sv;
            for n_a in 0..=8 {
                for n_b in 0..=8 {
                    let s = n_a + n_b;
                    bs_fock_pmf(n_a, n_b, t, r, &mut pmf, &mut ws);
                    assert_eq!(pmf.len(), s + 1);
                    let sum: f64 = pmf.iter().sum();
                    assert!((sum - 1.0).abs() < 1e-12, "sum={sum}");

                    let mut st = FixedNFockState::from_fock(&[n_a, n_b]).unwrap();
                    st.beam_splitter(theta, 0.37, 0, 1).unwrap();
                    for (k, &p) in pmf.iter().enumerate() {
                        let want = st.probability(&[k, s - k]).unwrap();
                        assert!(
                            (p - want).abs() < 1e-11,
                            "theta={theta} ({n_a},{n_b}) k={k}: got={p} want={want}",
                        );
                    }
                }
            }
        }

        // Large photon counts (n_a, n_b up to 120): exact normalization, symmetry,
        // and mean photon number E[k] = n_a * T + n_b * R without overflow/NaN!
        for &(n_a, n_b) in &[(50, 50), (100, 100), (120, 1), (1, 120), (80, 35)] {
            for &theta in &[0.05, 0.4, FRAC_PI_4, 1.3] {
                let (sv, cv) = theta.sin_cos();
                let t = cv * cv;
                let r = sv * sv;
                let s = n_a + n_b;
                bs_fock_pmf(n_a, n_b, t, r, &mut pmf, &mut ws);
                assert!(pmf.iter().all(|p| p.is_finite() && *p >= 0.0));
                let sum: f64 = pmf.iter().sum();
                assert!((sum - 1.0).abs() < 1e-11, "sum={sum}");
                let mean_k: f64 = pmf.iter().enumerate().map(|(k, &p)| k as f64 * p).sum();
                let want_mean = n_a as f64 * t + n_b as f64 * r;
                assert!(
                    (mean_k - want_mean).abs() < 1e-9,
                    "({n_a},{n_b}) theta={theta}: mean={mean_k} want={want_mean}"
                );
                // Symmetry: P(k | n_a, n_b, theta) == P(S - k | n_b, n_a, theta).
                let mut pmf_rev = Vec::new();
                bs_fock_pmf(n_b, n_a, t, r, &mut pmf_rev, &mut ws);
                for k in 0..=s {
                    assert!(
                        (pmf[k] - pmf_rev[s - k]).abs() < 1e-10,
                        "sym mismatch at ({n_a},{n_b}) theta={theta} k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn markov_fast_path_detection_and_exact_no_cutoff_truncation() {
        // 1. Single-loop TBI with photon counts >> cutoff (exact, no truncation!).
        let mut c = ModeCircuit::new(4);
        c.set_input(0, ModeState::Fock(10)).unwrap();
        c.set_input(1, ModeState::Fock(8)).unwrap();
        c.set_input(2, ModeState::Fock(7)).unwrap();
        c.set_input(3, ModeState::Fock(5)).unwrap();
        c.beam_splitter(0.6, 0.3, 0, 1).rotation(0.5, 0);
        c.measure_photons(0);
        c.beam_splitter(FRAC_PI_4, -0.2, 1, 2);
        c.measure_photons(1);
        c.beam_splitter(0.9, 0.1, 2, 3);
        c.measure_photons(2);
        c.measure_photons(3);

        assert!(
            CompiledMarkovPlan::try_compile(&c, &schedule_for_liveness(&c))
                .unwrap()
                .is_some()
        );

        // Even with cutoff = 2 (far below 30 total photons!), Markov path is exact.
        let mut rng = StdRng::seed_from_u64(12345);
        let samples = WindowSampler::sample(&c, 2, 200, &mut rng).unwrap();
        assert_eq!(samples.len(), 200);
        for row in &samples {
            assert_eq!(row.len(), 4);
            assert_eq!(row.iter().sum::<f64>(), 30.0);
        }

        // 2. Two coherent beam splitters on the same pair (Mach-Zehnder) MUST NOT
        //    use the Markov path because relative phases interfere!
        let mut mz = ModeCircuit::new(2);
        mz.set_input(0, ModeState::Fock(1)).unwrap();
        mz.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        mz.rotation(std::f64::consts::PI, 0);
        mz.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        mz.measure_photons(0);
        mz.measure_photons(1);
        assert!(
            CompiledMarkovPlan::try_compile(&mz, &schedule_for_liveness(&mz))
                .unwrap()
                .is_none()
        );
        let mz_samples = WindowSampler::sample(&mz, 4, 20, &mut rng).unwrap();
        // Destructive interference returns the photon to mode 0 every time.
        assert!(mz_samples.iter().all(|r| r == &[1.0, 0.0]));

        // 3. True multi-loop circuit (triangle BS(0,1), BS(1,2), BS(0,2)) MUST NOT
        //    use the Markov path because mode 0 cannot collapse before BS(1,2).
        let mut multi = ModeCircuit::new(3);
        multi.set_input(0, ModeState::Fock(1)).unwrap();
        multi.set_input(1, ModeState::Fock(1)).unwrap();
        multi.beam_splitter(FRAC_PI_4, 0.0, 0, 1);
        multi.beam_splitter(FRAC_PI_4, 0.0, 1, 2);
        multi.beam_splitter(FRAC_PI_4, 0.0, 0, 2);
        multi.measure_photons(0);
        multi.measure_photons(1);
        multi.measure_photons(2);
        assert!(
            CompiledMarkovPlan::try_compile(&multi, &schedule_for_liveness(&multi))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn markov_lossy_and_threshold_feedforward_match_exact() {
        use crate::cv::{CvChannel, FockDensityMatrix, FockState};

        // Lossy 3-mode single-loop TBI with loss before AND after BS, compared
        // against exact FockDensityMatrix full joint distribution (TVD).
        let mut c_dm = ModeCircuit::new(3);
        c_dm.set_input(0, ModeState::Fock(2)).unwrap();
        c_dm.set_input(1, ModeState::Fock(1)).unwrap();
        c_dm.set_input(2, ModeState::Fock(2)).unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.8 }, 0).unwrap();
        c_dm.beam_splitter(0.65, 0.4, 0, 1);
        c_dm.apply_channel(CvChannel::Loss { eta: 0.75 }, 0)
            .unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.85 }, 1)
            .unwrap();
        c_dm.beam_splitter(0.9, -0.3, 1, 2);
        c_dm.apply_channel(CvChannel::Loss { eta: 0.7 }, 1).unwrap();
        c_dm.apply_channel(CvChannel::Loss { eta: 0.9 }, 2).unwrap();

        let d = 6;
        let dm = FockDensityMatrix::from_circuit(&c_dm, d).unwrap();

        // Interleaved measurements matching the same CPTP map (measurement on mode 0
        // commutes with subsequent ops on modes 1, 2).
        let mut c_mk = ModeCircuit::new(3);
        c_mk.set_input(0, ModeState::Fock(2)).unwrap();
        c_mk.set_input(1, ModeState::Fock(1)).unwrap();
        c_mk.set_input(2, ModeState::Fock(2)).unwrap();
        c_mk.apply_channel(CvChannel::Loss { eta: 0.8 }, 0).unwrap();
        c_mk.beam_splitter(0.65, 0.4, 0, 1);
        c_mk.apply_channel(CvChannel::Loss { eta: 0.75 }, 0)
            .unwrap();
        c_mk.apply_channel(CvChannel::Loss { eta: 0.85 }, 1)
            .unwrap();
        c_mk.measure_photons(0);
        c_mk.beam_splitter(0.9, -0.3, 1, 2);
        c_mk.apply_channel(CvChannel::Loss { eta: 0.7 }, 1).unwrap();
        c_mk.apply_channel(CvChannel::Loss { eta: 0.9 }, 2).unwrap();
        c_mk.measure_photons(1);
        c_mk.measure_photons(2);

        assert!(
            CompiledMarkovPlan::try_compile(&c_mk, &schedule_for_liveness(&c_mk))
                .unwrap()
                .is_some()
        );

        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(777);
        let samples = WindowSampler::sample(&c_mk, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for row in samples {
            *counts
                .entry([row[0] as usize, row[1] as usize, row[2] as usize])
                .or_insert(0) += 1;
        }

        let mut tvd = 0.0;
        for n0 in 0..d {
            for n1 in 0..d {
                for n2 in 0..d {
                    let p_exact = dm.probability(&[n0, n1, n2]).unwrap();
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / shots as f64;
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "lossy Markov TVD={tvd}");

        // Threshold + dynamic feed-forward BS angle compared against FockState.
        let mut c_ff = ModeCircuit::new(3);
        c_ff.set_input(0, ModeState::Fock(2)).unwrap();
        c_ff.set_input(1, ModeState::Fock(1)).unwrap();
        c_ff.set_input(2, ModeState::Fock(1)).unwrap();
        c_ff.beam_splitter(0.7, 0.2, 0, 1);
        let m0 = c_ff.measure_threshold(0);
        c_ff.beam_splitter(0.4 * m0 + 0.3, 0.1, 1, 2);
        c_ff.measure_photons(1);
        c_ff.measure_photons(2);
        assert!(
            CompiledMarkovPlan::try_compile(&c_ff, &schedule_for_liveness(&c_ff))
                .unwrap()
                .is_some()
        );

        let ff_shots = 8_000;
        let mut r_w = StdRng::seed_from_u64(11);
        let mut r_f = StdRng::seed_from_u64(22);
        let s_w = WindowSampler::sample(&c_ff, 2, ff_shots, &mut r_w).unwrap();
        let s_f = FockState::sample(&c_ff, 6, ff_shots, &mut r_f).unwrap();
        for col in 0..3 {
            let mw: f64 = s_w.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            let mf: f64 = s_f.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            assert!(
                (mw - mf).abs() < 0.06,
                "threshold-FF col {col}: markov={mw:.4} vs fock={mf:.4}"
            );
        }
    }

    #[test]
    fn fixed_n_window_multi_loop_matches_exact_fixed_n_and_no_cutoff_error() {
        // Multi-loop TBI (loops = [1, 2]) on 6 modes with interleaved measurements:
        // loop 1 couples (i, i+1), loop 2 couples (i, i+2). Mode i is measured as
        // soon as its loop-2 BS finishes -> peak active window width W = 4!
        let m = 6;
        let mut c_unitary = ModeCircuit::new(m);
        let mut c_stream = ModeCircuit::new(m);
        for i in 0..m {
            let n_in = if i % 2 == 0 { 1 } else { 0 };
            if n_in > 0 {
                c_unitary.set_input(i, ModeState::Fock(n_in)).unwrap();
                c_stream.set_input(i, ModeState::Fock(n_in)).unwrap();
            }
        }
        // Build unitary circuit loop-by-loop.
        for i in 0..(m - 1) {
            let th = 0.4 + 0.15 * (i as f64);
            let ph = 0.2 - 0.1 * (i as f64);
            c_unitary.beam_splitter(th, ph, i, i + 1);
        }
        for i in 0..(m - 2) {
            let th = 0.55 + 0.12 * (i as f64);
            let ph = -0.3 + 0.17 * (i as f64);
            c_unitary.beam_splitter(th, ph, i, i + 2);
        }
        // Build equivalent causally interleaved streaming circuit:
        // Mode i finishes loop-1 BS(i, i+1) once i+1 enters; then loop-2 BS(i-2, i)
        // can run once i has finished loop-1 BS(i, i+1) and i-2 finished loop-1 BS(i-2, i-1).
        for i in 0..(m - 1) {
            let th1 = 0.4 + 0.15 * (i as f64);
            let ph1 = 0.2 - 0.1 * (i as f64);
            c_stream.beam_splitter(th1, ph1, i, i + 1);
            if i >= 2 {
                let j = i - 2;
                let th2 = 0.55 + 0.12 * (j as f64);
                let ph2 = -0.3 + 0.17 * (j as f64);
                c_stream.beam_splitter(th2, ph2, j, j + 2);
                c_stream.measure_photons(j);
            }
        }
        // Final loop-2 BS on (m - 3, m - 1) and remaining measurements.
        {
            let j = m - 3;
            let th2 = 0.55 + 0.12 * (j as f64);
            let ph2 = -0.3 + 0.17 * (j as f64);
            c_stream.beam_splitter(th2, ph2, j, j + 2);
            c_stream.measure_photons(j);
        }
        c_stream.measure_photons(m - 2);
        c_stream.measure_photons(m - 1);

        assert_eq!(WindowSampler::max_window_width(&c_stream), 4);
        let ord_stream = schedule_for_liveness(&c_stream);
        assert!(
            CompiledMarkovPlan::try_compile(&c_stream, &ord_stream)
                .unwrap()
                .is_none()
        );
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_stream, &ord_stream)
                .unwrap()
                .is_some()
        );

        let exact = FixedNFockState::from_circuit(&c_unitary).unwrap();
        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(2027);
        // Even with cutoff = 2 (< total 3 photons!), FixedN window path is exact!
        let samples = WindowSampler::sample(&c_stream, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples {
            let pat: Vec<usize> = row.into_iter().map(|x| x as usize).collect();
            assert_eq!(pat.iter().sum::<usize>(), 3);
            *counts.entry(pat).or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for pat in exact.basis() {
            let p_exact = exact.probability(&pat).unwrap();
            let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / (shots as f64);
            tvd += (p_emp - p_exact).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "multi-loop FixedN window TVD={tvd}");
    }

    #[test]
    fn fixed_n_window_kerr_passive_loss_dephasing_and_feedforward_match_exact() {
        use crate::cv::{CvChannel, FockDensityMatrix, FockState};

        // 1. 3-mode number-conserving circuit with Kerr, CrossKerr, Rotation,
        //    3-mode Passive block, Loss, and Dephasing vs FockDensityMatrix.
        let mut c = ModeCircuit::new(3);
        c.set_input(0, ModeState::Fock(2)).unwrap();
        c.set_input(1, ModeState::Fock(1)).unwrap();
        c.set_input(2, ModeState::Fock(1)).unwrap();
        c.beam_splitter(0.6, 0.2, 0, 1)
            .kerr(0.35, 0)
            .cross_kerr(-0.4, 0, 2)
            .beam_splitter(0.5, -0.3, 1, 2)
            .rotation(0.4, 2);
        let s3 = 1.0 / 3.0f64.sqrt();
        let w = C64::from_polar(1.0, std::f64::consts::TAU / 3.0);
        let dft3 = vec![
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            C64::new(s3, 0.0),
            w * s3,
            w * w * s3,
            C64::new(s3, 0.0),
            w * w * s3,
            w * s3,
        ];
        c.passive(&[0, 1, 2], dft3).unwrap();
        c.apply_channel(CvChannel::Loss { eta: 0.75 }, 0).unwrap();
        c.apply_channel(CvChannel::Dephasing { sigma: 0.4 }, 1)
            .unwrap();
        c.beam_splitter(0.45, 0.1, 0, 2);
        c.apply_channel(CvChannel::Loss { eta: 0.85 }, 2).unwrap();

        let d = 5;
        let dm = FockDensityMatrix::from_circuit(&c, d).unwrap();
        assert!(dm.truncation_error() < 1e-12);

        let mut c_meas = c.clone();
        c_meas.measure_photons(0);
        c_meas.measure_photons(1);
        c_meas.measure_photons(2);
        let ord_meas = schedule_for_liveness(&c_meas);
        assert!(
            CompiledMarkovPlan::try_compile(&c_meas, &ord_meas)
                .unwrap()
                .is_none()
        );
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_meas, &ord_meas)
                .unwrap()
                .is_some()
        );

        let shots = 25_000;
        let mut rng = StdRng::seed_from_u64(404);
        // Cutoff = 2 proves FixedN path ignores cutoff and has zero truncation!
        let samples = WindowSampler::sample(&c_meas, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<[usize; 3], usize> = HashMap::new();
        for row in samples {
            *counts
                .entry([row[0] as usize, row[1] as usize, row[2] as usize])
                .or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for n0 in 0..d {
            for n1 in 0..d {
                for n2 in 0..d {
                    let p_exact = dm.probability(&[n0, n1, n2]).unwrap();
                    let p_emp = (*counts.get(&[n0, n1, n2]).unwrap_or(&0) as f64) / shots as f64;
                    tvd += (p_emp - p_exact).abs();
                }
            }
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "FixedN window noisy/Kerr/Passive TVD={tvd}");

        // 2. Dynamic feed-forward + threshold + complete loss (eta = 0) vs FockState.
        let mut c_ff = ModeCircuit::new(3);
        c_ff.set_input(0, ModeState::Fock(2)).unwrap();
        c_ff.set_input(1, ModeState::Fock(1)).unwrap();
        c_ff.set_input(2, ModeState::Fock(1)).unwrap();
        c_ff.beam_splitter(0.6, 0.2, 0, 1);
        c_ff.beam_splitter(0.5, -0.1, 1, 2);
        let m0 = c_ff.measure_threshold(0);
        c_ff.rotation(0.3 * m0, 1)
            .kerr(0.2 * m0, 1)
            .cross_kerr(0.15 * m0, 1, 2)
            .beam_splitter(0.4 * m0 + 0.25, 0.1 * m0, 1, 2);
        c_ff.measure_photons(1);
        c_ff.measure_photons(2);
        let ord_ff = schedule_for_liveness(&c_ff);
        assert!(
            CompiledMarkovPlan::try_compile(&c_ff, &ord_ff)
                .unwrap()
                .is_none()
        );
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_ff, &ord_ff)
                .unwrap()
                .is_some()
        );

        let ff_shots = 8_000;
        let mut rw = StdRng::seed_from_u64(71);
        let mut rf = StdRng::seed_from_u64(72);
        let sw = WindowSampler::sample(&c_ff, 2, ff_shots, &mut rw).unwrap();
        let sf = FockState::sample(&c_ff, 6, ff_shots, &mut rf).unwrap();
        for col in 0..3 {
            let mw: f64 = sw.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            let mf: f64 = sf.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            assert!(
                (mw - mf).abs() < 0.06,
                "FixedN FF col {col}: window={mw:.4} vs fock={mf:.4}"
            );
        }

        // 3. Complete loss (eta = 0) on an entangled mode in a 3-mode FixedN sector
        //    leaves that mode with 0 photons while preserving remaining mode norms.
        let mut c_zero_eta = ModeCircuit::new(3);
        c_zero_eta.set_input(0, ModeState::Fock(2)).unwrap();
        c_zero_eta.set_input(1, ModeState::Fock(1)).unwrap();
        c_zero_eta.beam_splitter(0.6, 0.0, 0, 1);
        c_zero_eta.beam_splitter(0.7, 0.0, 1, 2);
        c_zero_eta
            .apply_channel(CvChannel::Loss { eta: 0.0 }, 1)
            .unwrap();
        c_zero_eta.measure_photons(0);
        c_zero_eta.measure_photons(1);
        c_zero_eta.measure_photons(2);
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c_zero_eta, &schedule_for_liveness(&c_zero_eta))
                .unwrap()
                .is_some()
        );
        let sz = WindowSampler::sample(&c_zero_eta, 2, 100, &mut rw).unwrap();
        assert!(sz.iter().all(|r| r[1] == 0.0 && r[0] + r[2] <= 3.0));
    }

    #[test]
    fn causal_scheduler_collapses_loop_by_loop_tbis_and_preserves_column_order() {
        // 1. Loop-by-loop single-loop TBI (m = 64, loops = [1]) with terminal
        //    measurements at the end collapses from W = 64 -> W = 2 AND hits Markov!
        let m = 64;
        let mut c1 = ModeCircuit::new(m);
        for i in 0..m {
            c1.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..(m - 1) {
            c1.beam_splitter(FRAC_PI_4, 0.0, i, i + 1);
        }
        for i in 0..m {
            c1.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c1), 2);
        let ord1 = schedule_for_liveness(&c1);
        assert!(
            CompiledMarkovPlan::try_compile(&c1, &ord1)
                .unwrap()
                .is_some()
        );

        // 2. Loop-by-loop 2-loop TBI (m = 64, loops = [1, 2]) collapses from W = 64 -> W = 4!
        let mut c12 = ModeCircuit::new(m);
        for i in 0..m {
            c12.set_input(i, ModeState::Fock(1)).unwrap();
        }
        for i in 0..(m - 1) {
            c12.beam_splitter(0.6, 0.1, i, i + 1);
        }
        for i in 0..(m - 2) {
            c12.beam_splitter(0.7, -0.2, i, i + 2);
        }
        for i in 0..m {
            c12.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c12), 4);
        let ord12 = schedule_for_liveness(&c12);
        assert!(
            CompiledFixedNWindowPlan::try_compile(&c12, &ord12)
                .unwrap()
                .is_some()
        );

        // 3. Loop-by-loop non-unit-stride TBI (m = 24, loops = [2, 3]) collapses to W = 6!
        let mut c23 = ModeCircuit::new(24);
        for i in 0..22 {
            c23.beam_splitter(0.5, 0.0, i, i + 2);
        }
        for i in 0..21 {
            c23.beam_splitter(0.5, 0.0, i, i + 3);
        }
        for i in 0..24 {
            c23.measure_photons(i);
        }
        assert_eq!(WindowSampler::max_window_width(&c23), 6);

        // 4. Out-of-order terminal measurements preserve original result column order
        //    across ALL THREE engines (Markov, FixedN, Dense)!
        let mut c_rev = ModeCircuit::new(5);
        c_rev.set_input(0, ModeState::Fock(2)).unwrap();
        c_rev.set_input(1, ModeState::Fock(1)).unwrap();
        c_rev.set_input(3, ModeState::Fock(1)).unwrap();
        for i in 0..4 {
            c_rev.beam_splitter(0.4 + 0.15 * i as f64, 0.2, i, i + 1);
        }
        let exact_rev = FixedNFockState::from_circuit(&c_rev).unwrap();
        // Measure in scrambled order [4, 2, 0, 3, 1]:
        let meas_order = [4usize, 2, 0, 3, 1];
        for &mode in &meas_order {
            c_rev.measure_photons(mode);
        }
        assert_eq!(WindowSampler::max_window_width(&c_rev), 2);
        let shots = 20_000;
        let mut rng = StdRng::seed_from_u64(31337);
        let samples = WindowSampler::sample(&c_rev, 2, shots, &mut rng).unwrap();
        let mut counts: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples {
            // Map result columns back to mode order [0..5] via `meas_order`.
            let mut pat = vec![0usize; 5];
            for (col, &mode) in meas_order.iter().enumerate() {
                pat[mode] = row[col] as usize;
            }
            *counts.entry(pat).or_insert(0) += 1;
        }
        let mut tvd = 0.0;
        for pat in exact_rev.basis() {
            let p_exact = exact_rev.probability(&pat).unwrap();
            let p_emp = (*counts.get(&pat).unwrap_or(&0) as f64) / shots as f64;
            tvd += (p_emp - p_exact).abs();
        }
        tvd *= 0.5;
        assert!(tvd < 0.02, "scrambled Markov TVD={tvd}");

        // Same scrambled-measurement check on a 2-loop FixedN circuit (W = 4)
        let mut c_rev2 = ModeCircuit::new(5);
        c_rev2.set_input(0, ModeState::Fock(1)).unwrap();
        c_rev2.set_input(2, ModeState::Fock(1)).unwrap();
        c_rev2.set_input(4, ModeState::Fock(1)).unwrap();
        for i in 0..4 {
            c_rev2.beam_splitter(0.55, 0.2, i, i + 1);
        }
        for i in 0..3 {
            c_rev2.beam_splitter(0.65, -0.3, i, i + 2);
        }
        let exact_rev2 = FixedNFockState::from_circuit(&c_rev2).unwrap();
        for &mode in &meas_order {
            c_rev2.measure_photons(mode);
        }
        assert_eq!(WindowSampler::max_window_width(&c_rev2), 4);
        let samples2 = WindowSampler::sample(&c_rev2, 2, shots, &mut rng).unwrap();
        let mut counts2: HashMap<Vec<usize>, usize> = HashMap::new();
        for row in samples2 {
            let mut pat = vec![0usize; 5];
            for (col, &mode) in meas_order.iter().enumerate() {
                pat[mode] = row[col] as usize;
            }
            *counts2.entry(pat).or_insert(0) += 1;
        }
        let mut tvd2 = 0.0;
        for pat in exact_rev2.basis() {
            let p_exact = exact_rev2.probability(&pat).unwrap();
            let p_emp = (*counts2.get(&pat).unwrap_or(&0) as f64) / shots as f64;
            tvd2 += (p_emp - p_exact).abs();
        }
        tvd2 *= 0.5;
        assert!(tvd2 < 0.02, "scrambled FixedN TVD={tvd2}");

        // 5. Dense path with non-commuting ops + classical feed-forward + out-of-order
        //    mixed measurement types (Heterodyne + Homodyne + PNR) matches FockState!
        use crate::cv::FockState;
        let mut c_ff = ModeCircuit::new(4);
        c_ff.set_input(0, ModeState::Coherent { r: 0.4, phi: 0.2 })
            .unwrap();
        c_ff.set_input(1, ModeState::Fock(1)).unwrap();
        c_ff.set_input(2, ModeState::Coherent { r: 0.3, phi: -0.1 })
            .unwrap();
        c_ff.set_input(3, ModeState::Fock(1)).unwrap();
        c_ff.beam_splitter(0.5, 0.1, 0, 1);
        c_ff.kerr(0.3, 1); // non-commuting with following BS(1, 2)
        c_ff.beam_splitter(0.6, -0.2, 1, 2);
        let m0 = c_ff.measure_photons(0);
        // Feed-forward from m0 into mode 3 (disjoint from modes 1, 2!)
        c_ff.displace(0.2 * m0, 0.0, 3);
        c_ff.beam_splitter(0.4, 0.3, 2, 3);
        // Out-of-order measurements including heterodyne (2 slots!) and dynamic homodyne
        let _het3 = c_ff.measure_heterodyne(3);
        c_ff.measure_homodyne(0.2 * m0 + 0.1, 1);
        c_ff.measure_photons(2);

        // Mode 0 frees before mode 2 enters, mode 1 frees before mode 3 enters -> W <= 3!
        assert!(WindowSampler::max_window_width(&c_ff) <= 3);
        let ff_shots = 3_000;
        let mut rw = StdRng::seed_from_u64(501);
        let mut rf = StdRng::seed_from_u64(502);
        let sw = WindowSampler::sample(&c_ff, 8, ff_shots, &mut rw).unwrap();
        let sf = FockState::sample(&c_ff, 8, ff_shots, &mut rf).unwrap();
        assert!(sw.iter().all(|r| r.len() == 5));
        for col in 0..5 {
            let mw: f64 = sw.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            let mf: f64 = sf.iter().map(|r| r[col]).sum::<f64>() / ff_shots as f64;
            assert!(
                (mw - mf).abs() < 0.09,
                "scheduled dense FF col {col}: window={mw:.4} vs fock={mf:.4}"
            );
        }
    }

    #[test]
    fn fixed_n_window_handles_disjoint_peak_n_and_peak_w_and_rejects_nonfinite_ff() {
        // M1 regression: 100 photons in a 2-mode prefix followed by a 20-mode
        // passive block with only 3 photons. C(20+100-1, 100) overflows usize,
        // yet the actual sectors C(2+100-1, 100)=101 and C(20+3-1, 3)=1540 are tiny!
        let mut c = ModeCircuit::new(22);
        c.set_input(0, ModeState::Fock(100)).unwrap();
        c.beam_splitter(0.7, 0.1, 0, 1);
        c.measure_photons(0);
        c.measure_photons(1);
        c.set_input(2, ModeState::Fock(1)).unwrap();
        c.set_input(3, ModeState::Fock(1)).unwrap();
        c.set_input(4, ModeState::Fock(1)).unwrap();
        let modes: Vec<usize> = (2..22).collect();
        let mut eye = vec![C64::new(0.0, 0.0); 20 * 20];
        for i in 0..20 {
            eye[i * 20 + i] = C64::new(1.0, 0.0);
        }
        c.passive(&modes, eye).unwrap();
        for m in 2..22 {
            c.measure_photons(m);
        }
        let mut rng = StdRng::seed_from_u64(707);
        let samples = WindowSampler::sample(&c, 4, 8, &mut rng).unwrap();
        assert_eq!(samples.len(), 8);
        for row in samples {
            assert_eq!((row[0] + row[1]).round() as usize, 100);
            let tail_sum: usize = row[2..].iter().map(|&v| v.round() as usize).sum();
            assert_eq!(tail_sum, 3);
        }

        // L1 regression: non-finite feed-forward scale is rejected by circuit builder.
        let mut c_inf = ModeCircuit::new(2);
        c_inf.set_input(0, ModeState::Fock(1)).unwrap();
        let m0 = c_inf.measure_photons(0);
        assert!(
            c_inf
                .push(ModeOp::TwoModeGate {
                    gate: TwoModeGate::BeamSplitter {
                        theta: m0 * f64::INFINITY,
                        phi: Arg::Value(0.0),
                    },
                    modes: [0, 1],
                })
                .is_err()
        );
    }
}
