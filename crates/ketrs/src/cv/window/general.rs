use super::super::arg::Arg;
use super::super::circuit::{Measurement, ModeCircuit, ModeOp};
use super::super::fixed_n::{build_two_mode_blocks, givens_decompose};
use super::super::fock::{
    HeterodyneScratch, HomodyneRotation, HomodyneScratch, HomodyneTables, KrausScratch, ModeLayout,
    PackedDiffBlocks, PackedSumBlocks, PrecompiledQuadProduct2, QUAD_DENSE_MAX_CUTOFF, QuadBases,
    QuadScratch, TwoModeLayout, apply_amp_kraus_precompiled, apply_cross_kerr_slice,
    apply_dense_1_slice, apply_diagonal_1_slice, apply_diff_conserving_2_packed,
    apply_loss_kraus_precompiled, apply_parity_1_slice, apply_quad_product_2_dynamic_slice,
    apply_quad_product_2_slice, apply_sum_conserving_2_packed, measure_heterodyne_and_drop,
    measure_homodyne_and_drop, measure_photons_and_drop, precompute_homodyne_grid,
};
use super::super::fock_ops::{
    QuadEigen, beam_splitter_blocks, beam_splitter_blocks_into, cached_quad_eigen,
    cubic_phase_matrix, cubic_phase_matrix_into, displacement_matrix, displacement_matrix_into,
    fock_sqrt_tables, quadratic_phase_matrix, quadratic_phase_matrix_into, squeezing_matrix_into,
    squeezing_parity_blocks, two_mode_squeezing_blocks, two_mode_squeezing_blocks_into,
};
use super::super::gate::{ModeGate, TwoModeGate};
use super::super::noise::{CvChannel, amp_kraus_diags, loss_kraus_diags};
use super::norm_f64_bits;
use super::schedule::{compute_last_use_scheduled, slot_of};
use crate::error::Error;
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::collections::HashMap;
use std::sync::Arc;

/// Compact compiled instruction (≤ 24 bytes) for cache-friendly shot execution.
pub(super) enum CompiledOp {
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

/// Precompiled single-mode feed-forward gate carrying any required eigenbasis directly.
enum DynamicGateOp {
    Rotation { phi: Arg },
    Kerr { kappa: Arg },
    Displacement { r: Arg, phi: Arg },
    Squeezing { r: Arg, phi: Arg },
    QuadraticPhase { s: Arg, qe: Arc<QuadEigen> },
    CubicPhase { gamma: Arg, qe: Arc<QuadEigen> },
}

/// Precompiled two-mode feed-forward gate carrying any required quadrature bases directly.
enum DynamicTwoModeOp {
    BeamSplitter {
        theta: Arg,
        phi: Arg,
    },
    TwoModeSqueezing {
        r: Arg,
        phi: Arg,
    },
    CrossKerr {
        kappa: Arg,
    },
    QuadProduct {
        s: Arg,
        qe: Arc<QuadEigen>,
        bases: Arc<QuadBases>,
    },
}

pub(super) struct CompiledWindowPlan {
    cutoff: usize,
    n_results: usize,
    max_len: usize,
    /// `pow_d[k] = cutoff^k` for `k = 0..=max_window_width`.
    pow_d: Vec<usize>,
    /// Precomputed `sqrt(k)` for `k = 0..=max(cutoff, 2 * (cutoff - 1))`.
    sqrt_t: Vec<f64>,
    /// Precomputed `1 / sqrt(k)` for `k = 0..=cutoff` (`inv_sqrt[0] = 0`).
    inv_sqrt: Vec<f64>,
    pub(super) input_states: Vec<Vec<C64>>,
    phase_tables: Vec<Vec<C64>>,
    dense_mats: Vec<Vec<C64>>,
    parity_mats: Vec<(Vec<C64>, Vec<C64>)>,
    sum_blocks: Vec<PackedSumBlocks>,
    diff_blocks: Vec<PackedDiffBlocks>,
    quad_ops: Vec<PrecompiledQuadProduct2>,
    kraus_tables: Vec<Vec<Vec<f64>>>,
    dyn_gates: Vec<DynamicGateOp>,
    dyn_two_gates: Vec<DynamicTwoModeOp>,
    dyn_homodyne_args: Vec<Arg>,
    /// Precomputed Hermite-Gauss grid (`n_grid × cutoff`) if any homodyne op exists.
    homodyne_psi: Vec<f64>,
    pub(super) ops: Vec<CompiledOp>,
}

pub(super) struct WindowWorkspace {
    pub(super) amps: Vec<C64>,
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
    pub(super) fn new(plan: &CompiledWindowPlan) -> Self {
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

enum HomodyneAngle {
    Static(Option<usize>),
    Dynamic(f64),
}

/// Classify and deduplicate per-mode input states in `O(m · d)`.
fn classify_inputs(input_amps: Vec<Vec<C64>>) -> (Vec<Vec<C64>>, Vec<InputKind>) {
    let one = C64::new(1.0, 0.0);
    let mut input_states: Vec<Vec<C64>> = Vec::new();
    let mut input_cache: HashMap<Vec<u64>, u32> = HashMap::new();
    let mut mode_inputs: Vec<InputKind> = Vec::with_capacity(input_amps.len());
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
    (input_states, mode_inputs)
}

/// Precompute `cutoff^k` for `k = 0..=max_w` with overflow and addressable
/// workspace allocation-size checking.
fn build_pow_d(cutoff: usize, max_w: usize) -> Result<Vec<usize>, Error> {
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
    Ok(pow_d)
}

struct WindowCompiler {
    cutoff: usize,
    mode_inputs: Vec<InputKind>,
    phase_tables: Vec<Vec<C64>>,
    phase_cache: HashMap<(u8, u64), u32>,
    dense_mats: Vec<Vec<C64>>,
    dense_cache: HashMap<(u8, u64, u64), u32>,
    parity_mats: Vec<(Vec<C64>, Vec<C64>)>,
    parity_cache: HashMap<(u64, u64), u32>,
    sum_blocks: Vec<PackedSumBlocks>,
    bs_cache: HashMap<(u64, u64), u32>,
    givens_cache: HashMap<[u64; 8], u32>,
    diff_blocks: Vec<PackedDiffBlocks>,
    tms_cache: HashMap<(u64, u64), u32>,
    quad_ops: Vec<PrecompiledQuadProduct2>,
    quad_cache: HashMap<(bool, u64), u32>,
    kraus_tables: Vec<Vec<Vec<f64>>>,
    kraus_cache: HashMap<(u8, u64), u32>,
    dyn_gates: Vec<DynamicGateOp>,
    dyn_two_gates: Vec<DynamicTwoModeOp>,
    dyn_homodyne_args: Vec<Arg>,
    quad_eigen: Option<Arc<QuadEigen>>,
    quad_bases_cx: Option<Arc<QuadBases>>,
    quad_bases_cz: Option<Arc<QuadBases>>,
    has_homodyne: bool,
    active_modes: Vec<usize>,
    ever_initialized: Vec<bool>,
    max_w: usize,
    ops: Vec<CompiledOp>,
}

impl WindowCompiler {
    fn new(cutoff: usize, mode_inputs: Vec<InputKind>, n_ops: usize) -> Self {
        let m = mode_inputs.len();
        WindowCompiler {
            cutoff,
            mode_inputs,
            phase_tables: Vec::new(),
            phase_cache: HashMap::new(),
            dense_mats: Vec::new(),
            dense_cache: HashMap::new(),
            parity_mats: Vec::new(),
            parity_cache: HashMap::new(),
            sum_blocks: Vec::new(),
            bs_cache: HashMap::new(),
            givens_cache: HashMap::new(),
            diff_blocks: Vec::new(),
            tms_cache: HashMap::new(),
            quad_ops: Vec::new(),
            quad_cache: HashMap::new(),
            kraus_tables: Vec::new(),
            kraus_cache: HashMap::new(),
            dyn_gates: Vec::new(),
            dyn_two_gates: Vec::new(),
            dyn_homodyne_args: Vec::new(),
            quad_eigen: None,
            quad_bases_cx: None,
            quad_bases_cz: None,
            has_homodyne: false,
            active_modes: Vec::new(),
            ever_initialized: vec![false; m],
            max_w: 0,
            ops: Vec::with_capacity(n_ops * 2),
        }
    }

    fn get_rot_table(&mut self, phi: f64) -> u32 {
        let d = self.cutoff;
        let key = (0u8, norm_f64_bits(phi));
        *self.phase_cache.entry(key).or_insert_with(|| {
            let idx = self.phase_tables.len() as u32;
            self.phase_tables.push(
                (0..d)
                    .map(|n| C64::from_polar(1.0, phi * (n as f64)))
                    .collect(),
            );
            idx
        })
    }

    fn get_kraus_loss(&mut self, eta: f64) -> u32 {
        let d = self.cutoff;
        let key = (0u8, norm_f64_bits(eta));
        *self.kraus_cache.entry(key).or_insert_with(|| {
            let idx = self.kraus_tables.len() as u32;
            self.kraus_tables.push(loss_kraus_diags(d, eta));
            idx
        })
    }

    fn get_kraus_amp(&mut self, g: f64) -> u32 {
        let d = self.cutoff;
        let key = (1u8, norm_f64_bits(g));
        *self.kraus_cache.entry(key).or_insert_with(|| {
            let idx = self.kraus_tables.len() as u32;
            self.kraus_tables.push(amp_kraus_diags(d, g));
            idx
        })
    }

    fn push_dyn_gate(&mut self, slot: u32, gate: DynamicGateOp) {
        let gate_idx = self.dyn_gates.len() as u32;
        self.dyn_gates.push(gate);
        self.ops.push(CompiledOp::DynamicGate { slot, gate_idx });
    }

    fn push_dyn_two_gate(&mut self, slot_a: u32, slot_b: u32, gate: DynamicTwoModeOp) {
        let gate_idx = self.dyn_two_gates.len() as u32;
        self.dyn_two_gates.push(gate);
        self.ops.push(CompiledOp::DynamicTwoModeGate {
            slot_a,
            slot_b,
            gate_idx,
        });
    }

    fn ensure_active(&mut self, op_modes: &[usize]) {
        for &mode in op_modes {
            if !self.active_modes.contains(&mode) {
                if !self.ever_initialized[mode] {
                    self.ever_initialized[mode] = true;
                    match self.mode_inputs[mode] {
                        InputKind::Vacuum => self.ops.push(CompiledOp::AppendVacuum),
                        InputKind::Fock(n) => self.ops.push(CompiledOp::AppendFock(n)),
                        InputKind::Zero => self.ops.push(CompiledOp::AppendZero),
                        InputKind::General(idx) => self.ops.push(CompiledOp::AppendState(idx)),
                    }
                } else {
                    // Mode was previously destructively measured -> fresh vacuum!
                    self.ops.push(CompiledOp::AppendVacuum);
                }
                self.active_modes.push(mode);
                self.max_w = self.max_w.max(self.active_modes.len());
            }
        }
    }

    fn compile_one_mode_gate(&mut self, gate: &ModeGate, mode: usize) {
        let d = self.cutoff;
        let slot = slot_of(&self.active_modes, mode) as u32;
        match *gate {
            ModeGate::Rotation { phi } => {
                if let Some(v) = phi.value() {
                    if v != 0.0 {
                        let table_idx = self.get_rot_table(v);
                        self.ops.push(CompiledOp::Diag1 { slot, table_idx });
                    }
                } else {
                    self.push_dyn_gate(slot, DynamicGateOp::Rotation { phi });
                }
            }
            ModeGate::Kerr { kappa } => {
                if let Some(v) = kappa.value() {
                    if v != 0.0 {
                        let key = (1u8, norm_f64_bits(v));
                        let table_idx = *self.phase_cache.entry(key).or_insert_with(|| {
                            let idx = self.phase_tables.len() as u32;
                            self.phase_tables.push(
                                (0..d)
                                    .map(|n| C64::from_polar(1.0, v * ((n * n) as f64)))
                                    .collect(),
                            );
                            idx
                        });
                        self.ops.push(CompiledOp::Diag1 { slot, table_idx });
                    }
                } else {
                    self.push_dyn_gate(slot, DynamicGateOp::Kerr { kappa });
                }
            }
            ModeGate::Displacement { r, phi } => {
                if let (Some(rv), Some(pv)) = (r.value(), phi.value()) {
                    if rv != 0.0 {
                        let key = (0u8, norm_f64_bits(rv), norm_f64_bits(pv));
                        let mat_idx = *self.dense_cache.entry(key).or_insert_with(|| {
                            let idx = self.dense_mats.len() as u32;
                            self.dense_mats
                                .push(displacement_matrix(C64::from_polar(rv, pv), d));
                            idx
                        });
                        self.ops.push(CompiledOp::Dense1 { slot, mat_idx });
                    }
                } else {
                    self.push_dyn_gate(slot, DynamicGateOp::Displacement { r, phi });
                }
            }
            ModeGate::Squeezing { r, phi } => {
                if let (Some(rv), Some(pv)) = (r.value(), phi.value()) {
                    if rv != 0.0 {
                        let key = (norm_f64_bits(rv), norm_f64_bits(pv));
                        let pair_idx = *self.parity_cache.entry(key).or_insert_with(|| {
                            let idx = self.parity_mats.len() as u32;
                            self.parity_mats.push(squeezing_parity_blocks(rv, pv, d));
                            idx
                        });
                        self.ops.push(CompiledOp::Parity1 { slot, pair_idx });
                    }
                } else {
                    self.push_dyn_gate(slot, DynamicGateOp::Squeezing { r, phi });
                }
            }
            ModeGate::QuadraticPhase { s } => {
                if let Some(sv) = s.value() {
                    if sv != 0.0 {
                        let key = (2u8, norm_f64_bits(sv), 0);
                        let mat_idx = *self.dense_cache.entry(key).or_insert_with(|| {
                            let idx = self.dense_mats.len() as u32;
                            self.dense_mats.push(quadratic_phase_matrix(sv, d));
                            idx
                        });
                        self.ops.push(CompiledOp::Dense1 { slot, mat_idx });
                    }
                } else {
                    let qe =
                        Arc::clone(self.quad_eigen.get_or_insert_with(|| cached_quad_eigen(d)));
                    self.push_dyn_gate(slot, DynamicGateOp::QuadraticPhase { s, qe });
                }
            }
            ModeGate::CubicPhase { gamma } => {
                if let Some(gv) = gamma.value() {
                    if gv != 0.0 {
                        let key = (3u8, norm_f64_bits(gv), 0);
                        let mat_idx = *self.dense_cache.entry(key).or_insert_with(|| {
                            let idx = self.dense_mats.len() as u32;
                            self.dense_mats.push(cubic_phase_matrix(gv, d));
                            idx
                        });
                        self.ops.push(CompiledOp::Dense1 { slot, mat_idx });
                    }
                } else {
                    let qe =
                        Arc::clone(self.quad_eigen.get_or_insert_with(|| cached_quad_eigen(d)));
                    self.push_dyn_gate(slot, DynamicGateOp::CubicPhase { gamma, qe });
                }
            }
        }
    }

    fn compile_quad_gate(&mut self, slot_a: u32, slot_b: u32, s: Arg, is_cx: bool) {
        let d = self.cutoff;
        let qe = Arc::clone(self.quad_eigen.get_or_insert_with(|| cached_quad_eigen(d)));
        let bases_slot = if is_cx {
            &mut self.quad_bases_cx
        } else {
            &mut self.quad_bases_cz
        };
        if let Some(sv) = s.value() {
            if sv != 0.0 {
                let key = (is_cx, norm_f64_bits(sv));
                let op_idx = *self.quad_cache.entry(key).or_insert_with(|| {
                    let idx = self.quad_ops.len() as u32;
                    let bases = if d > QUAD_DENSE_MAX_CUTOFF {
                        Some(Arc::clone(bases_slot.get_or_insert_with(|| {
                            Arc::new(QuadBases::new(&qe, d, is_cx))
                        })))
                    } else {
                        None
                    };
                    self.quad_ops
                        .push(PrecompiledQuadProduct2::new(&qe, bases, d, sv, is_cx));
                    idx
                });
                self.ops.push(CompiledOp::QuadProduct2 {
                    slot_a,
                    slot_b,
                    op_idx,
                });
            }
        } else {
            let bases = Arc::clone(
                bases_slot.get_or_insert_with(|| Arc::new(QuadBases::new(&qe, d, is_cx))),
            );
            self.push_dyn_two_gate(
                slot_a,
                slot_b,
                DynamicTwoModeOp::QuadProduct { s, qe, bases },
            );
        }
    }

    fn compile_two_mode_gate(
        &mut self,
        gate: &TwoModeGate,
        modes: [usize; 2],
    ) -> Result<(), Error> {
        if modes[0] == modes[1] {
            return Err(Error::InvalidArgument(format!(
                "mode {} used more than once",
                modes[0]
            )));
        }
        let d = self.cutoff;
        let slot_a = slot_of(&self.active_modes, modes[0]) as u32;
        let slot_b = slot_of(&self.active_modes, modes[1]) as u32;
        match *gate {
            TwoModeGate::BeamSplitter { theta, phi } => {
                if let (Some(tv), Some(pv)) = (theta.value(), phi.value()) {
                    if tv != 0.0 {
                        let key = (norm_f64_bits(tv), norm_f64_bits(pv));
                        let block_idx = *self.bs_cache.entry(key).or_insert_with(|| {
                            let idx = self.sum_blocks.len() as u32;
                            let raw = beam_splitter_blocks(tv, pv, d);
                            self.sum_blocks.push(PackedSumBlocks::from_blocks(&raw, d));
                            idx
                        });
                        self.ops.push(CompiledOp::SumConserving2 {
                            slot_a,
                            slot_b,
                            block_idx,
                        });
                    }
                } else {
                    self.push_dyn_two_gate(
                        slot_a,
                        slot_b,
                        DynamicTwoModeOp::BeamSplitter { theta, phi },
                    );
                }
            }
            TwoModeGate::TwoModeSqueezing { r, phi } => {
                if let (Some(rv), Some(pv)) = (r.value(), phi.value()) {
                    if rv != 0.0 {
                        let key = (norm_f64_bits(rv), norm_f64_bits(pv));
                        let block_idx = *self.tms_cache.entry(key).or_insert_with(|| {
                            let idx = self.diff_blocks.len() as u32;
                            let raw = two_mode_squeezing_blocks(rv, pv, d);
                            self.diff_blocks.push(PackedDiffBlocks::from_blocks(&raw));
                            idx
                        });
                        self.ops.push(CompiledOp::DiffConserving2 {
                            slot_a,
                            slot_b,
                            block_idx,
                        });
                    }
                } else {
                    self.push_dyn_two_gate(
                        slot_a,
                        slot_b,
                        DynamicTwoModeOp::TwoModeSqueezing { r, phi },
                    );
                }
            }
            TwoModeGate::CrossKerr { kappa } => {
                if let Some(kv) = kappa.value() {
                    if kv != 0.0 {
                        let key = (2u8, norm_f64_bits(kv));
                        let table_idx = *self.phase_cache.entry(key).or_insert_with(|| {
                            let idx = self.phase_tables.len() as u32;
                            self.phase_tables.push(
                                (0..d * d)
                                    .map(|ij| {
                                        let (na, nb) = (ij / d, ij % d);
                                        C64::from_polar(1.0, kv * ((na * nb) as f64))
                                    })
                                    .collect(),
                            );
                            idx
                        });
                        self.ops.push(CompiledOp::CrossKerr {
                            slot_a,
                            slot_b,
                            table_idx,
                        });
                    }
                } else {
                    self.push_dyn_two_gate(slot_a, slot_b, DynamicTwoModeOp::CrossKerr { kappa });
                }
            }
            TwoModeGate::ControlledX { s } => {
                self.compile_quad_gate(slot_a, slot_b, s, true);
            }
            TwoModeGate::ControlledZ { s } => {
                self.compile_quad_gate(slot_a, slot_b, s, false);
            }
        }
        Ok(())
    }

    fn compile_passive(&mut self, modes: &[usize], matrix: &[C64]) -> Result<(), Error> {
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
            .map(|&gm| slot_of(&self.active_modes, gm) as u32)
            .collect();
        if k == 1 {
            let phi = matrix[0].arg();
            if phi != 0.0 {
                let table_idx = self.get_rot_table(phi);
                self.ops.push(CompiledOp::Diag1 {
                    slot: local_modes[0],
                    table_idx,
                });
            }
        } else if k >= 2 {
            let d = self.cutoff;
            let (givens_ops, diag_phases) = givens_decompose(matrix, k);
            for (i, &phi) in diag_phases.iter().enumerate() {
                if phi.abs() > 1e-15 {
                    let table_idx = self.get_rot_table(phi);
                    self.ops.push(CompiledOp::Diag1 {
                        slot: local_modes[i],
                        table_idx,
                    });
                }
            }
            let max_n = 2 * d.saturating_sub(1);
            for (i, j, u2) in givens_ops.into_iter().rev() {
                let key: [u64; 8] = std::array::from_fn(|idx| {
                    let z = u2[idx / 2];
                    norm_f64_bits(if idx % 2 == 0 { z.re } else { z.im })
                });
                let block_idx = *self.givens_cache.entry(key).or_insert_with(|| {
                    let idx = self.sum_blocks.len() as u32;
                    let raw = build_two_mode_blocks(&u2, max_n);
                    self.sum_blocks.push(PackedSumBlocks::from_blocks(&raw, d));
                    idx
                });
                self.ops.push(CompiledOp::SumConserving2 {
                    slot_a: local_modes[i],
                    slot_b: local_modes[j],
                    block_idx,
                });
            }
        }
        Ok(())
    }

    fn compile_channel(&mut self, channel: &CvChannel, mode: usize) -> Result<(), Error> {
        channel.validate()?;
        let slot = slot_of(&self.active_modes, mode) as u32;
        match *channel {
            CvChannel::Loss { eta } => {
                let kraus_idx = self.get_kraus_loss(eta);
                self.ops.push(CompiledOp::ChannelLoss { slot, kraus_idx });
            }
            CvChannel::ThermalLoss { eta, mean_photons } => {
                let (loss_eta, amp_gain) = CvChannel::thermal_loss_params(eta, mean_photons);
                let loss_idx = self.get_kraus_loss(loss_eta);
                let amp_idx = amp_gain.map(|g| self.get_kraus_amp(g));
                self.ops.push(CompiledOp::ChannelThermalLoss {
                    slot,
                    loss_idx,
                    amp_idx,
                });
            }
            CvChannel::Dephasing { sigma } => {
                if sigma > 0.0 {
                    self.ops.push(CompiledOp::ChannelDephasing { slot, sigma });
                }
            }
            CvChannel::AdditiveNoise { variance } => {
                if variance > 0.0 {
                    self.ops
                        .push(CompiledOp::ChannelAdditiveNoise { slot, variance });
                }
            }
        }
        Ok(())
    }

    fn compile_measure(&mut self, mode: usize, measurement: &Measurement, result: usize) {
        let slot = slot_of(&self.active_modes, mode);
        let slot_u32 = slot as u32;
        let result_slot = result as u32;
        match *measurement {
            Measurement::PhotonCount => {
                self.ops.push(CompiledOp::MeasurePnr {
                    slot: slot_u32,
                    threshold: false,
                    result_slot,
                });
            }
            Measurement::Threshold => {
                self.ops.push(CompiledOp::MeasurePnr {
                    slot: slot_u32,
                    threshold: true,
                    result_slot,
                });
            }
            Measurement::Homodyne { phi } => {
                self.has_homodyne = true;
                if let Some(v) = phi.value() {
                    let rot_idx = (v != 0.0).then(|| self.get_rot_table(-v));
                    self.ops.push(CompiledOp::MeasureHomodyneStatic {
                        slot: slot_u32,
                        rot_idx,
                        result_slot,
                    });
                } else {
                    let arg_idx = self.dyn_homodyne_args.len() as u32;
                    self.dyn_homodyne_args.push(phi);
                    self.ops.push(CompiledOp::MeasureHomodyneDynamic {
                        slot: slot_u32,
                        arg_idx,
                        result_slot,
                    });
                }
            }
            Measurement::Heterodyne => {
                self.ops.push(CompiledOp::MeasureHeterodyne {
                    slot: slot_u32,
                    result_slot,
                });
            }
        }
        self.active_modes.remove(slot);
    }

    fn retire_modes(&mut self, op_modes: &[usize], last_use: &[Option<usize>], step: usize) {
        for &gm in op_modes {
            if last_use[gm] == Some(step)
                && let Some(slot) = self.active_modes.iter().position(|&x| x == gm)
            {
                self.ops.push(CompiledOp::Retire { slot: slot as u32 });
                self.active_modes.remove(slot);
            }
        }
    }
}

impl CompiledWindowPlan {
    pub(super) fn compile(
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
        let (input_states, mode_inputs) = classify_inputs(input_amps);
        let mut compiler = WindowCompiler::new(cutoff, mode_inputs, circuit_ops.len());

        for (step, &orig_idx) in order.iter().enumerate() {
            let op = &circuit_ops[orig_idx];
            debug_assert!(!op.args().iter().any(|a| matches!(a, Arg::Parameter { .. })));

            let op_modes = op.modes();
            compiler.ensure_active(&op_modes);

            match op {
                ModeOp::Gate { gate, mode } => compiler.compile_one_mode_gate(gate, *mode),
                ModeOp::TwoModeGate { gate, modes } => {
                    compiler.compile_two_mode_gate(gate, *modes)?;
                }
                ModeOp::Passive { modes, matrix } => compiler.compile_passive(modes, matrix)?,
                ModeOp::Channel { channel, mode } => compiler.compile_channel(channel, *mode)?,
                ModeOp::Measure {
                    mode,
                    measurement,
                    result,
                } => {
                    compiler.compile_measure(*mode, measurement, *result);
                    continue;
                }
            }

            compiler.retire_modes(&op_modes, &last_use, step);
        }

        let pow_d = build_pow_d(cutoff, compiler.max_w)?;
        let max_len = pow_d[compiler.max_w];
        let homodyne_psi = if compiler.has_homodyne {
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
            phase_tables: compiler.phase_tables,
            dense_mats: compiler.dense_mats,
            parity_mats: compiler.parity_mats,
            sum_blocks: compiler.sum_blocks,
            diff_blocks: compiler.diff_blocks,
            quad_ops: compiler.quad_ops,
            kraus_tables: compiler.kraus_tables,
            dyn_gates: compiler.dyn_gates,
            dyn_two_gates: compiler.dyn_two_gates,
            dyn_homodyne_args: compiler.dyn_homodyne_args,
            homodyne_psi,
            ops: compiler.ops,
        })
    }

    fn exec_append_state(&self, ws: &mut WindowWorkspace, cur_len: usize, idx: usize) {
        let d = self.cutoff;
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        let mode_amps = &self.input_states[idx];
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
    }

    fn exec_dynamic_gate(
        &self,
        ws: &mut WindowWorkspace,
        cur_len: usize,
        slot: usize,
        gate_idx: usize,
        results: &[f64],
    ) -> Result<(), Error> {
        let d = self.cutoff;
        let zero = C64::new(0.0, 0.0);
        let stride = self.pow_d[slot];
        match &self.dyn_gates[gate_idx] {
            DynamicGateOp::Rotation { phi } => {
                let v = phi.evaluate(results)?;
                if v != 0.0 {
                    for (n, p) in ws.gate_buf[..d].iter_mut().enumerate() {
                        *p = C64::from_polar(1.0, v * (n as f64));
                    }
                    apply_diagonal_1_slice(&mut ws.amps[..cur_len], d, stride, &ws.gate_buf[..d]);
                }
            }
            DynamicGateOp::Kerr { kappa } => {
                let v = kappa.evaluate(results)?;
                if v != 0.0 {
                    for (n, p) in ws.gate_buf[..d].iter_mut().enumerate() {
                        *p = C64::from_polar(1.0, v * ((n * n) as f64));
                    }
                    apply_diagonal_1_slice(&mut ws.amps[..cur_len], d, stride, &ws.gate_buf[..d]);
                }
            }
            DynamicGateOp::Displacement { r, phi } => {
                let rv = r.evaluate(results)?;
                let pv = phi.evaluate(results)?;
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
            DynamicGateOp::Squeezing { r, phi } => {
                let rv = r.evaluate(results)?;
                let pv = phi.evaluate(results)?;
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
            DynamicGateOp::QuadraticPhase { s, qe } => {
                let sv = s.evaluate(results)?;
                if sv != 0.0 {
                    if ws.quad_phases.len() < qe.big {
                        ws.quad_phases.resize(qe.big, zero);
                    }
                    if ws.dyn_mat.len() < d * d {
                        ws.dyn_mat.resize(d * d, zero);
                    }
                    quadratic_phase_matrix_into(qe, sv, d, &mut ws.quad_phases, &mut ws.dyn_mat);
                    apply_dense_1_slice(
                        &mut ws.amps[..cur_len],
                        d,
                        stride,
                        &ws.dyn_mat[..d * d],
                        &mut ws.scratch[..cur_len],
                    );
                }
            }
            DynamicGateOp::CubicPhase { gamma, qe } => {
                let gv = gamma.evaluate(results)?;
                if gv != 0.0 {
                    if ws.quad_phases.len() < qe.big {
                        ws.quad_phases.resize(qe.big, zero);
                    }
                    if ws.dyn_mat.len() < d * d {
                        ws.dyn_mat.resize(d * d, zero);
                    }
                    cubic_phase_matrix_into(qe, gv, d, &mut ws.quad_phases, &mut ws.dyn_mat);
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
        Ok(())
    }

    fn exec_dynamic_two_mode_gate(
        &self,
        ws: &mut WindowWorkspace,
        cur_len: usize,
        slots: (usize, usize),
        gate_idx: usize,
        results: &[f64],
    ) -> Result<(), Error> {
        let d = self.cutoff;
        let sa = self.pow_d[slots.0];
        let sb = self.pow_d[slots.1];
        match &self.dyn_two_gates[gate_idx] {
            DynamicTwoModeOp::BeamSplitter { theta, phi } => {
                let tv = theta.evaluate(results)?;
                let pv = phi.evaluate(results)?;
                if tv != 0.0 {
                    beam_splitter_blocks_into(tv, pv, d, &mut ws.dyn_raw_sum, &self.sqrt_t);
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
            DynamicTwoModeOp::TwoModeSqueezing { r, phi } => {
                let rv = r.evaluate(results)?;
                let pv = phi.evaluate(results)?;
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
            DynamicTwoModeOp::CrossKerr { kappa } => {
                let kv = kappa.evaluate(results)?;
                if kv != 0.0 {
                    let mat = ws.ensure_dyn_mat(d * d);
                    for na in 0..d {
                        for nb in 0..d {
                            mat[na * d + nb] = C64::from_polar(1.0, kv * ((na * nb) as f64));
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
            DynamicTwoModeOp::QuadProduct { s, qe, bases } => {
                let sv = s.evaluate(results)?;
                if sv != 0.0 {
                    apply_quad_product_2_dynamic_slice(
                        &mut ws.amps[..cur_len],
                        TwoModeLayout { d, sa, sb },
                        qe,
                        bases,
                        sv,
                        &mut ws.quad,
                    );
                }
            }
        }
        Ok(())
    }

    fn exec_channel_thermal_loss(
        &self,
        ws: &mut WindowWorkspace,
        cur_len: usize,
        slot: usize,
        kraus: (usize, Option<usize>),
        rng: &mut StdRng,
    ) {
        let layout = ModeLayout {
            d: self.cutoff,
            stride: self.pow_d[slot],
        };
        apply_loss_kraus_precompiled(
            &ws.amps[..cur_len],
            &mut ws.scratch[..cur_len],
            layout,
            &self.kraus_tables[kraus.0],
            KrausScratch {
                probs: &mut ws.probs,
                mode_probs: &mut ws.mode_probs,
            },
            rng,
        );
        std::mem::swap(&mut ws.amps, &mut ws.scratch);
        if let Some(a_idx) = kraus.1 {
            apply_amp_kraus_precompiled(
                &ws.amps[..cur_len],
                &mut ws.scratch[..cur_len],
                layout,
                &self.kraus_tables[a_idx],
                KrausScratch {
                    probs: &mut ws.probs,
                    mode_probs: &mut ws.mode_probs,
                },
                rng,
            );
            std::mem::swap(&mut ws.amps, &mut ws.scratch);
        }
    }

    fn exec_channel_dephasing(
        &self,
        ws: &mut WindowWorkspace,
        cur_len: usize,
        slot: usize,
        sigma: f64,
        rng: &mut StdRng,
    ) {
        let d = self.cutoff;
        let z: f64 = StandardNormal.sample(rng);
        let phi = sigma * z;
        if phi != 0.0 {
            for (n, p) in ws.gate_buf[..d].iter_mut().enumerate() {
                *p = C64::from_polar(1.0, phi * (n as f64));
            }
            apply_diagonal_1_slice(
                &mut ws.amps[..cur_len],
                d,
                self.pow_d[slot],
                &ws.gate_buf[..d],
            );
        }
    }

    fn exec_channel_additive_noise(
        &self,
        ws: &mut WindowWorkspace,
        cur_len: usize,
        slot: usize,
        variance: f64,
        rng: &mut StdRng,
    ) {
        let d = self.cutoff;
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
                self.pow_d[slot],
                &ws.dyn_mat[..d * d],
                &mut ws.scratch[..cur_len],
            );
        }
    }

    fn exec_measure_homodyne(
        &self,
        ws: &mut WindowWorkspace,
        cur_len: usize,
        slot: usize,
        angle: HomodyneAngle,
        rng: &mut StdRng,
    ) -> f64 {
        let d = self.cutoff;
        let next_len = cur_len / d;
        let rotation = match angle {
            HomodyneAngle::Static(Some(i)) => {
                HomodyneRotation::Static(self.phase_tables[i].as_slice())
            }
            HomodyneAngle::Static(None) => HomodyneRotation::None,
            HomodyneAngle::Dynamic(a) => HomodyneRotation::Dynamic(a),
        };
        let q = measure_homodyne_and_drop(
            &mut ws.amps[..cur_len],
            &mut ws.scratch[..next_len],
            ModeLayout {
                d,
                stride: self.pow_d[slot],
            },
            rotation,
            &HomodyneTables {
                psi_grid: &self.homodyne_psi,
                sqrt_t: &self.sqrt_t,
                inv_sqrt: &self.inv_sqrt,
            },
            &mut ws.homodyne,
            rng,
        );
        std::mem::swap(&mut ws.amps, &mut ws.scratch);
        q
    }

    pub(super) fn run_shot(
        &self,
        ws: &mut WindowWorkspace,
        rng: &mut StdRng,
    ) -> Result<Vec<f64>, Error> {
        let d = self.cutoff;
        let zero = C64::new(0.0, 0.0);
        ws.amps[0] = C64::new(1.0, 0.0);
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
                    self.exec_append_state(ws, cur_len, idx as usize);
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes += 1;
                    }
                    cur_len *= d;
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
                    self.exec_dynamic_gate(
                        ws,
                        cur_len,
                        slot as usize,
                        gate_idx as usize,
                        &results,
                    )?;
                }
                CompiledOp::DynamicTwoModeGate {
                    slot_a,
                    slot_b,
                    gate_idx,
                } => {
                    self.exec_dynamic_two_mode_gate(
                        ws,
                        cur_len,
                        (slot_a as usize, slot_b as usize),
                        gate_idx as usize,
                        &results,
                    )?;
                }
                CompiledOp::ChannelLoss { slot, kraus_idx } => {
                    apply_loss_kraus_precompiled(
                        &ws.amps[..cur_len],
                        &mut ws.scratch[..cur_len],
                        ModeLayout {
                            d,
                            stride: self.pow_d[slot as usize],
                        },
                        &self.kraus_tables[kraus_idx as usize],
                        KrausScratch {
                            probs: &mut ws.probs,
                            mode_probs: &mut ws.mode_probs,
                        },
                        rng,
                    );
                    std::mem::swap(&mut ws.amps, &mut ws.scratch);
                }
                CompiledOp::ChannelThermalLoss {
                    slot,
                    loss_idx,
                    amp_idx,
                } => {
                    self.exec_channel_thermal_loss(
                        ws,
                        cur_len,
                        slot as usize,
                        (loss_idx as usize, amp_idx.map(|i| i as usize)),
                        rng,
                    );
                }
                CompiledOp::ChannelDephasing { slot, sigma } => {
                    self.exec_channel_dephasing(ws, cur_len, slot as usize, sigma, rng);
                }
                CompiledOp::ChannelAdditiveNoise { slot, variance } => {
                    self.exec_channel_additive_noise(ws, cur_len, slot as usize, variance, rng);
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
                    let q = self.exec_measure_homodyne(
                        ws,
                        cur_len,
                        slot as usize,
                        HomodyneAngle::Static(rot_idx.map(|i| i as usize)),
                        rng,
                    );
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len /= d;
                    results[result_slot as usize] = q;
                }
                CompiledOp::MeasureHomodyneDynamic {
                    slot,
                    arg_idx,
                    result_slot,
                } => {
                    let angle = self.dyn_homodyne_args[arg_idx as usize].evaluate(&results)?;
                    let q = self.exec_measure_homodyne(
                        ws,
                        cur_len,
                        slot as usize,
                        HomodyneAngle::Dynamic(angle),
                        rng,
                    );
                    #[cfg(debug_assertions)]
                    {
                        cur_n_modes -= 1;
                    }
                    cur_len /= d;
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
