use super::super::arg::Arg;
use super::super::circuit::{Measurement, ModeCircuit, ModeOp};
use super::super::fixed_n::{
    DimTable, FixedNFockState, FixedNSector, apply_cross_kerr_rec, apply_diagonal_one_mode,
    apply_two_mode_blocks_incremental, build_two_mode_blocks, build_two_mode_blocks_into,
    extend_two_mode_blocks_into, givens_decompose, visit_mode_occ,
};
use super::super::gate::{ModeGate, TwoModeGate};
use super::super::noise::CvChannel;
use super::super::state::ModeState;
use super::markov::sample_binomial;
use super::schedule::{compute_last_use_scheduled, slot_of};
use super::{WINDOW_PAR_MIN_SHOTS, norm_f64_bits};
use crate::error::Error;
use num_complex::Complex64 as C64;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use std::collections::HashMap;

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

pub(super) struct CompiledFixedNWindowPlan {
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

#[derive(Clone, Copy)]
struct SectorState {
    w: usize,
    n: usize,
}

#[derive(Clone, Copy)]
enum DiagonalKind {
    Rotation(f64),
    Kerr(f64),
}

#[inline]
fn sample_discrete_cdf(probs: &[f64], total: f64, rng: &mut StdRng) -> usize {
    let u = rng.random::<f64>() * total;
    let last_nz = probs.iter().rposition(|&p| p > 0.0).unwrap_or(0);
    let mut chosen = last_nz;
    let mut cum = 0.0;
    for (idx, &p) in probs.iter().enumerate() {
        cum += p;
        if u < cum {
            chosen = idx;
            break;
        }
    }
    chosen
}

struct FixedNWriter<'a> {
    dst: &'a mut [C64],
    cursor: usize,
}

struct ProjectDropCtx<'a> {
    target: usize,
    outcome: usize,
    inv_norm: f64,
    dims: &'a DimTable,
}

fn project_and_drop_fixed_n(
    ctx: &ProjectDropCtx<'_>,
    m: usize,
    n: usize,
    src: &[C64],
    out: &mut FixedNWriter<'_>,
) {
    if m == 1 {
        if n == ctx.outcome {
            out.dst[out.cursor] = src[0] * ctx.inv_norm;
            out.cursor += 1;
        }
        return;
    }
    let cur_mode = m - 1;
    if cur_mode == ctx.target {
        let off = ctx.dims.dim(m, n) - ctx.dims.dim(m, n - ctx.outcome);
        let len = ctx.dims.dim(m - 1, n - ctx.outcome);
        let src_blk = &src[off..off + len];
        let dst_blk = &mut out.dst[out.cursor..out.cursor + len];
        for (y, &x) in dst_blk.iter_mut().zip(src_blk) {
            *y = x * ctx.inv_norm;
        }
        out.cursor += len;
    } else {
        let mut off = 0usize;
        for p in 0..=n {
            let len = ctx.dims.dim(m - 1, n - p);
            if n - p >= ctx.outcome {
                project_and_drop_fixed_n(ctx, m - 1, n - p, &src[off..off + len], out);
            }
            off += len;
        }
    }
}

struct LossKrausCtx<'a> {
    target: usize,
    loss_l: usize,
    scaled_coeffs: &'a [f64],
    dims: &'a DimTable,
}

fn apply_loss_kraus_fixed_n(
    ctx: &LossKrausCtx<'_>,
    m: usize,
    n: usize,
    src: &[C64],
    out: &mut FixedNWriter<'_>,
) {
    if m == 1 {
        if n >= ctx.loss_l {
            out.dst[out.cursor] = src[0] * ctx.scaled_coeffs[n - ctx.loss_l];
            out.cursor += 1;
        }
        return;
    }
    let cur_mode = m - 1;
    if cur_mode == ctx.target {
        let mut off = ctx.dims.dim(m, n) - ctx.dims.dim(m, n - ctx.loss_l);
        for p in ctx.loss_l..=n {
            let len = ctx.dims.dim(m - 1, n - p);
            let sc = ctx.scaled_coeffs[p - ctx.loss_l];
            let dst_blk = &mut out.dst[out.cursor..out.cursor + len];
            if sc == 0.0 {
                dst_blk.fill(C64::new(0.0, 0.0));
            } else {
                let src_blk = &src[off..off + len];
                for (y, &x) in dst_blk.iter_mut().zip(src_blk) {
                    *y = x * sc;
                }
            }
            out.cursor += len;
            off += len;
        }
    } else {
        let mut off = 0usize;
        for p in 0..=n {
            let len = ctx.dims.dim(m - 1, n - p);
            if n - p >= ctx.loss_l {
                apply_loss_kraus_fixed_n(ctx, m - 1, n - p, &src[off..off + len], out);
            }
            off += len;
        }
    }
}

struct FixedNCompiler {
    init_counts: Vec<usize>,
    precomp_max_n: usize,
    phase_tables: Vec<Vec<C64>>,
    phase_cache: HashMap<(u8, u64), u32>,
    two_mode_ops: Vec<PrecompTwoMode>,
    two_mode_cache: HashMap<[u64; 8], u32>,
    active_modes: Vec<usize>,
    ever_initialized: Vec<bool>,
    max_w: usize,
    ops: Vec<FixedNOp>,
}

impl FixedNCompiler {
    fn new(init_counts: Vec<usize>, precomp_max_n: usize, n_ops: usize) -> Self {
        let m = init_counts.len();
        FixedNCompiler {
            init_counts,
            precomp_max_n,
            phase_tables: Vec::new(),
            phase_cache: HashMap::new(),
            two_mode_ops: Vec::new(),
            two_mode_cache: HashMap::new(),
            active_modes: Vec::new(),
            ever_initialized: vec![false; m],
            max_w: 0,
            ops: Vec::with_capacity(n_ops * 2),
        }
    }

    fn ensure_active(&mut self, op_modes: &[usize]) {
        for &mode in op_modes {
            if !self.active_modes.contains(&mode) {
                let count = if !self.ever_initialized[mode] {
                    self.ever_initialized[mode] = true;
                    self.init_counts[mode]
                } else {
                    0
                };
                self.ops.push(FixedNOp::AppendFock(count));
                self.active_modes.push(mode);
                self.max_w = self.max_w.max(self.active_modes.len());
            }
        }
    }

    fn get_phase_table(&mut self, is_kerr: bool, val: f64) -> u32 {
        let key = (u8::from(is_kerr), norm_f64_bits(val));
        let precomp_max_n = self.precomp_max_n;
        *self.phase_cache.entry(key).or_insert_with(|| {
            let idx = self.phase_tables.len() as u32;
            let table = if is_kerr {
                (0..=precomp_max_n)
                    .map(|n| C64::from_polar(1.0, val * ((n * n) as f64)))
                    .collect()
            } else {
                (0..=precomp_max_n)
                    .map(|n| C64::from_polar(1.0, val * (n as f64)))
                    .collect()
            };
            self.phase_tables.push(table);
            idx
        })
    }

    fn get_two_mode(&mut self, u2: [C64; 4]) -> u32 {
        let key: [u64; 8] = std::array::from_fn(|idx| {
            let z = u2[idx / 2];
            norm_f64_bits(if idx % 2 == 0 { z.re } else { z.im })
        });
        let precomp_max_n = self.precomp_max_n;
        *self.two_mode_cache.entry(key).or_insert_with(|| {
            let idx = self.two_mode_ops.len() as u32;
            let blocks = build_two_mode_blocks(&u2, precomp_max_n);
            self.two_mode_ops.push(PrecompTwoMode { u2, blocks });
            idx
        })
    }

    fn compile_one_mode_gate(&mut self, gate: &ModeGate, mode: usize) -> bool {
        let slot = slot_of(&self.active_modes, mode) as u32;
        match *gate {
            ModeGate::Rotation { phi } => {
                if let Some(v) = phi.value() {
                    if v != 0.0 {
                        let table_idx = self.get_phase_table(false, v);
                        self.ops.push(FixedNOp::RotationStatic {
                            slot,
                            phi: v,
                            table_idx,
                        });
                    }
                } else {
                    self.ops.push(FixedNOp::RotationDynamic { slot, phi });
                }
                true
            }
            ModeGate::Kerr { kappa } => {
                if let Some(v) = kappa.value() {
                    if v != 0.0 {
                        let table_idx = self.get_phase_table(true, v);
                        self.ops.push(FixedNOp::KerrStatic {
                            slot,
                            kappa: v,
                            table_idx,
                        });
                    }
                } else {
                    self.ops.push(FixedNOp::KerrDynamic { slot, kappa });
                }
                true
            }
            _ => false,
        }
    }

    fn compile_two_mode_gate(
        &mut self,
        gate: &TwoModeGate,
        modes: [usize; 2],
    ) -> Result<bool, Error> {
        if modes[0] == modes[1] {
            return Err(Error::InvalidArgument(format!(
                "mode {} used more than once",
                modes[0]
            )));
        }
        let slot_a = slot_of(&self.active_modes, modes[0]) as u32;
        let slot_b = slot_of(&self.active_modes, modes[1]) as u32;
        match *gate {
            TwoModeGate::BeamSplitter { theta, phi } => {
                if let (Some(tv), Some(pv)) = (theta.value(), phi.value()) {
                    if tv != 0.0 {
                        let t = C64::new(tv.cos(), 0.0);
                        let r = C64::from_polar(tv.sin(), pv);
                        let u2 = [t, -r.conj(), r, t];
                        let block_idx = self.get_two_mode(u2);
                        self.ops.push(FixedNOp::TwoModeStatic {
                            slot_a,
                            slot_b,
                            block_idx,
                        });
                    }
                } else {
                    self.ops.push(FixedNOp::BeamSplitterDynamic {
                        slot_a,
                        slot_b,
                        theta,
                        phi,
                    });
                }
                Ok(true)
            }
            TwoModeGate::CrossKerr { kappa } => {
                if let Some(kv) = kappa.value() {
                    if kv != 0.0 {
                        self.ops.push(FixedNOp::CrossKerrStatic {
                            slot_a,
                            slot_b,
                            kappa: kv,
                        });
                    }
                } else {
                    self.ops.push(FixedNOp::CrossKerrDynamic {
                        slot_a,
                        slot_b,
                        kappa,
                    });
                }
                Ok(true)
            }
            _ => Ok(false),
        }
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
                let table_idx = self.get_phase_table(false, phi);
                self.ops.push(FixedNOp::RotationStatic {
                    slot: local_modes[0],
                    phi,
                    table_idx,
                });
            }
        } else if k == 2 {
            let u2 = [matrix[0], matrix[1], matrix[2], matrix[3]];
            let block_idx = self.get_two_mode(u2);
            self.ops.push(FixedNOp::TwoModeStatic {
                slot_a: local_modes[0],
                slot_b: local_modes[1],
                block_idx,
            });
        } else if k >= 3 {
            let (givens_ops, diag_phases) = givens_decompose(matrix, k);
            for (i, &phi) in diag_phases.iter().enumerate() {
                if phi.abs() > 1e-15 {
                    let table_idx = self.get_phase_table(false, phi);
                    self.ops.push(FixedNOp::RotationStatic {
                        slot: local_modes[i],
                        phi,
                        table_idx,
                    });
                }
            }
            for (i, j, u2) in givens_ops.into_iter().rev() {
                let block_idx = self.get_two_mode(u2);
                self.ops.push(FixedNOp::TwoModeStatic {
                    slot_a: local_modes[i],
                    slot_b: local_modes[j],
                    block_idx,
                });
            }
        }
        Ok(())
    }

    fn compile_channel(&mut self, channel: &CvChannel, mode: usize) -> Result<bool, Error> {
        channel.validate()?;
        let slot = slot_of(&self.active_modes, mode) as u32;
        match *channel {
            CvChannel::Loss { eta }
            | CvChannel::ThermalLoss {
                eta,
                mean_photons: 0.0,
            } => {
                if eta < 1.0 {
                    self.ops.push(FixedNOp::ChannelLoss { slot, eta });
                }
                Ok(true)
            }
            CvChannel::Dephasing { sigma } => {
                if sigma > 0.0 {
                    self.ops.push(FixedNOp::ChannelDephasing { slot, sigma });
                }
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
        let slot = slot_of(&self.active_modes, mode);
        self.ops.push(FixedNOp::MeasurePnr {
            slot: slot as u32,
            threshold,
            result_slot: result as u32,
        });
        self.active_modes.remove(slot);
        true
    }

    fn retire_modes(&mut self, op_modes: &[usize], last_use: &[Option<usize>], step: usize) {
        for &gm in op_modes {
            if last_use[gm] == Some(step)
                && let Some(slot) = self.active_modes.iter().position(|&x| x == gm)
            {
                self.ops.push(FixedNOp::Retire { slot: slot as u32 });
                self.active_modes.remove(slot);
            }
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
    pub(super) fn try_compile(
        circuit: &ModeCircuit,
        order: &[usize],
    ) -> Result<Option<Self>, Error> {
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
        let mut compiler = FixedNCompiler::new(init_counts, precomp_max_n, circuit_ops.len());

        for (step, &orig_idx) in order.iter().enumerate() {
            let op = &circuit_ops[orig_idx];
            let op_modes = op.modes();
            compiler.ensure_active(&op_modes);

            let eligible = match op {
                ModeOp::Gate { gate, mode } => compiler.compile_one_mode_gate(gate, *mode),
                ModeOp::TwoModeGate { gate, modes } => {
                    compiler.compile_two_mode_gate(gate, *modes)?
                }
                ModeOp::Passive { modes, matrix } => {
                    compiler.compile_passive(modes, matrix)?;
                    true
                }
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

        let init_max_n = total_input_n.min(FIXED_N_INIT_MAX_N);
        // Validate initial DimTable dimensions fit in usize.
        let _ = DimTable::new_saturating(compiler.max_w, init_max_n)?;

        Ok(Some(CompiledFixedNWindowPlan {
            max_w: compiler.max_w,
            init_max_n,
            n_results: circuit.n_results(),
            phase_tables: compiler.phase_tables,
            two_mode_ops: compiler.two_mode_ops,
            ops: compiler.ops,
        }))
    }

    fn exec_append_fock(
        ws: &mut FixedNWindowWorkspace,
        st: &mut SectorState,
        k: usize,
    ) -> Result<(), Error> {
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        if st.w == 0 {
            st.w = 1;
            st.n = k;
            ws.ensure_capacity(1, k)?;
            ws.amps[0] = one;
        } else {
            let old_len = ws.dims.dim(st.w, st.n);
            let new_w = st.w + 1;
            let new_n = st.n.checked_add(k).ok_or_else(|| {
                Error::InvalidArgument("active photon count overflows usize".into())
            })?;
            ws.ensure_capacity(new_w, new_n)?;
            let new_len = ws.dims.dim(new_w, new_n);
            if k == 0 {
                ws.amps[old_len..new_len].fill(zero);
            } else {
                let offset = new_len - ws.dims.dim(new_w, st.n);
                ws.amps.copy_within(0..old_len, offset);
                ws.amps[..offset].fill(zero);
                ws.amps[offset + old_len..new_len].fill(zero);
            }
            st.w = new_w;
            st.n = new_n;
        }
        Ok(())
    }

    fn exec_diagonal_static(
        &self,
        ws: &mut FixedNWindowWorkspace,
        st: SectorState,
        slot: usize,
        kind: DiagonalKind,
        table_idx: usize,
    ) {
        if st.n == 0 {
            return;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        let table = &self.phase_tables[table_idx];
        let phases: &[C64] = if st.n < table.len() {
            &table[..=st.n]
        } else {
            match kind {
                DiagonalKind::Rotation(phi) => {
                    for (n, p) in ws.phases[..=st.n].iter_mut().enumerate() {
                        *p = C64::from_polar(1.0, phi * (n as f64));
                    }
                }
                DiagonalKind::Kerr(kappa) => {
                    for (n, p) in ws.phases[..=st.n].iter_mut().enumerate() {
                        *p = C64::from_polar(1.0, kappa * ((n * n) as f64));
                    }
                }
            }
            &ws.phases[..=st.n]
        };
        apply_diagonal_one_mode(st.w, st.n, slot, &ws.dims, phases, &mut ws.amps[..cur_len]);
    }

    fn exec_diagonal_dynamic(
        ws: &mut FixedNWindowWorkspace,
        st: SectorState,
        slot: usize,
        kind: DiagonalKind,
    ) {
        if st.n == 0 {
            return;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        match kind {
            DiagonalKind::Rotation(phi) => {
                for (n, p) in ws.phases[..=st.n].iter_mut().enumerate() {
                    *p = C64::from_polar(1.0, phi * (n as f64));
                }
            }
            DiagonalKind::Kerr(kappa) => {
                for (n, p) in ws.phases[..=st.n].iter_mut().enumerate() {
                    *p = C64::from_polar(1.0, kappa * ((n * n) as f64));
                }
            }
        }
        apply_diagonal_one_mode(
            st.w,
            st.n,
            slot,
            &ws.dims,
            &ws.phases[..=st.n],
            &mut ws.amps[..cur_len],
        );
    }

    fn exec_cross_kerr(
        ws: &mut FixedNWindowWorkspace,
        st: SectorState,
        slot_a: usize,
        slot_b: usize,
        kappa: f64,
    ) {
        if st.n < 2 {
            return;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        apply_cross_kerr_rec(
            FixedNSector {
                m: st.w,
                n: st.n,
                dims: &ws.dims,
            },
            [slot_a, slot_b],
            kappa,
            &mut ws.amps[..cur_len],
        );
    }

    fn exec_two_mode_static(
        &self,
        ws: &mut FixedNWindowWorkspace,
        st: SectorState,
        slot_a: usize,
        slot_b: usize,
        bidx: usize,
    ) {
        if st.n == 0 {
            return;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        let op_data = &self.two_mode_ops[bidx];
        let blocks: &[Vec<C64>] = if st.n < op_data.blocks.len() {
            &op_data.blocks
        } else if st.n < ws.static_block_ext[bidx].len() {
            &ws.static_block_ext[bidx]
        } else {
            let old_len = ws.static_block_ext[bidx].len();
            let added_elems: usize = (old_len..=st.n)
                .map(|s| (s + 1).saturating_mul(s + 1))
                .fold(0usize, usize::saturating_add);
            let added_bytes = added_elems.saturating_mul(std::mem::size_of::<C64>());
            if ws.static_block_ext_bytes.saturating_add(added_bytes) <= FIXED_N_EXT_CACHE_MAX_BYTES
            {
                let ext = &mut ws.static_block_ext[bidx];
                if ext.is_empty() {
                    *ext = op_data.blocks.clone();
                }
                extend_two_mode_blocks_into(&op_data.u2, st.n, ext, &ws.sqrt_t);
                ws.static_block_ext_bytes += added_bytes;
                ext
            } else {
                build_two_mode_blocks_into(&op_data.u2, st.n, &mut ws.dyn_blocks, &ws.sqrt_t);
                &ws.dyn_blocks
            }
        };
        apply_two_mode_blocks_incremental(
            FixedNSector {
                m: st.w,
                n: st.n,
                dims: &ws.dims,
            },
            [slot_a, slot_b],
            blocks,
            &mut ws.amps[..cur_len],
            false,
        );
    }

    fn exec_beam_splitter_dynamic(
        ws: &mut FixedNWindowWorkspace,
        st: SectorState,
        slot_a: usize,
        slot_b: usize,
        tv: f64,
        pv: f64,
    ) {
        if tv == 0.0 || st.n == 0 {
            return;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        let t = C64::new(tv.cos(), 0.0);
        let r = C64::from_polar(tv.sin(), pv);
        let u2 = [t, -r.conj(), r, t];
        build_two_mode_blocks_into(&u2, st.n, &mut ws.dyn_blocks, &ws.sqrt_t);
        apply_two_mode_blocks_incremental(
            FixedNSector {
                m: st.w,
                n: st.n,
                dims: &ws.dims,
            },
            [slot_a, slot_b],
            &ws.dyn_blocks,
            &mut ws.amps[..cur_len],
            false,
        );
    }

    fn exec_channel_loss(
        ws: &mut FixedNWindowWorkspace,
        st: &mut SectorState,
        slot: usize,
        eta: f64,
        rng: &mut StdRng,
    ) {
        if st.n == 0 || eta >= 1.0 {
            return;
        }
        if st.w == 1 {
            // Single active mode in definite Fock state |cur_n⟩.
            st.n = sample_binomial(st.n, eta, rng);
            return;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        ws.probs[..=st.n].fill(0.0);
        visit_mode_occ(
            st.w,
            st.n,
            slot,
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
        for l in 0..=st.n {
            let p_l = if eta == 0.0 {
                ws.probs[l]
            } else {
                let mut acc = 0.0;
                for m in l..=st.n {
                    let pm = ws.probs[m];
                    if pm > 0.0 {
                        let r = m - l;
                        let log_b = ws.log_fact[m] - ws.log_fact[r] - ws.log_fact[l];
                        acc += pm * (log_b + (r as f64) * log_eta + (l as f64) * log_loss).exp();
                    }
                }
                acc
            };
            ws.jump_probs[l] = p_l;
            total_jp += p_l;
        }
        let loss_l = sample_discrete_cdf(&ws.jump_probs[..=st.n], total_jp, rng);
        let p_chosen = ws.jump_probs[loss_l];
        let inv_norm = if p_chosen > 0.0 {
            1.0 / p_chosen.sqrt()
        } else {
            0.0
        };
        let next_n = st.n - loss_l;
        for r in 0..=next_n {
            ws.kraus_coeffs[r] = if eta == 0.0 {
                if r == 0 { inv_norm } else { 0.0 }
            } else {
                let m = r + loss_l;
                let log_b = ws.log_fact[m] - ws.log_fact[r] - ws.log_fact[loss_l];
                (0.5 * (log_b + (r as f64) * log_eta + (loss_l as f64) * log_loss)).exp() * inv_norm
            };
        }
        let next_len = ws.dims.dim(st.w, next_n);
        let mut writer = FixedNWriter {
            dst: &mut ws.scratch[..next_len],
            cursor: 0,
        };
        let loss_ctx = LossKrausCtx {
            target: slot,
            loss_l,
            scaled_coeffs: &ws.kraus_coeffs[..=next_n],
            dims: &ws.dims,
        };
        apply_loss_kraus_fixed_n(&loss_ctx, st.w, st.n, &ws.amps[..cur_len], &mut writer);
        debug_assert_eq!(writer.cursor, next_len);
        std::mem::swap(&mut ws.amps, &mut ws.scratch);
        st.n = next_n;
    }

    fn exec_drop_mode(
        ws: &mut FixedNWindowWorkspace,
        st: &mut SectorState,
        slot: usize,
        rng: &mut StdRng,
    ) -> usize {
        if st.w == 1 {
            let out_k = st.n;
            st.w = 0;
            st.n = 0;
            ws.amps[0] = C64::new(1.0, 0.0);
            return out_k;
        }
        if st.n == 0 {
            st.w -= 1;
            return 0;
        }
        let cur_len = ws.dims.dim(st.w, st.n);
        ws.probs[..=st.n].fill(0.0);
        visit_mode_occ(
            st.w,
            st.n,
            slot,
            &ws.dims,
            &ws.amps[..cur_len],
            &mut |occ, slice| {
                ws.probs[occ] += slice.iter().map(|z| z.norm_sqr()).sum::<f64>();
            },
        );
        let total: f64 = ws.probs[..=st.n].iter().sum();
        let outcome = sample_discrete_cdf(&ws.probs[..=st.n], total, rng);
        let inv_norm = if ws.probs[outcome] > 0.0 {
            1.0 / ws.probs[outcome].sqrt()
        } else {
            0.0
        };
        let next_w = st.w - 1;
        let next_n = st.n - outcome;
        let next_len = ws.dims.dim(next_w, next_n);
        let mut writer = FixedNWriter {
            dst: &mut ws.scratch[..next_len],
            cursor: 0,
        };
        let proj_ctx = ProjectDropCtx {
            target: slot,
            outcome,
            inv_norm,
            dims: &ws.dims,
        };
        project_and_drop_fixed_n(&proj_ctx, st.w, st.n, &ws.amps[..cur_len], &mut writer);
        debug_assert_eq!(writer.cursor, next_len);
        std::mem::swap(&mut ws.amps, &mut ws.scratch);
        st.w = next_w;
        st.n = next_n;
        outcome
    }

    fn run_shot(
        &self,
        ws: &mut FixedNWindowWorkspace,
        rng: &mut StdRng,
    ) -> Result<Vec<f64>, Error> {
        ws.amps[0] = C64::new(1.0, 0.0);
        let mut st = SectorState { w: 0, n: 0 };
        let mut results = vec![0.0f64; self.n_results];

        for op in &self.ops {
            match *op {
                FixedNOp::AppendFock(k) => Self::exec_append_fock(ws, &mut st, k)?,
                FixedNOp::RotationStatic {
                    slot,
                    phi,
                    table_idx,
                } => self.exec_diagonal_static(
                    ws,
                    st,
                    slot as usize,
                    DiagonalKind::Rotation(phi),
                    table_idx as usize,
                ),
                FixedNOp::RotationDynamic { slot, phi } => {
                    let v = phi.evaluate(&results)?;
                    if !v.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward rotation angle evaluated to non-finite value {v}"
                        )));
                    }
                    if v != 0.0 {
                        Self::exec_diagonal_dynamic(
                            ws,
                            st,
                            slot as usize,
                            DiagonalKind::Rotation(v),
                        );
                    }
                }
                FixedNOp::KerrStatic {
                    slot,
                    kappa,
                    table_idx,
                } => self.exec_diagonal_static(
                    ws,
                    st,
                    slot as usize,
                    DiagonalKind::Kerr(kappa),
                    table_idx as usize,
                ),
                FixedNOp::KerrDynamic { slot, kappa } => {
                    let v = kappa.evaluate(&results)?;
                    if !v.is_finite() {
                        return Err(Error::InvalidArgument(format!(
                            "feed-forward Kerr strength evaluated to non-finite value {v}"
                        )));
                    }
                    if v != 0.0 {
                        Self::exec_diagonal_dynamic(ws, st, slot as usize, DiagonalKind::Kerr(v));
                    }
                }
                FixedNOp::CrossKerrStatic {
                    slot_a,
                    slot_b,
                    kappa,
                } => Self::exec_cross_kerr(ws, st, slot_a as usize, slot_b as usize, kappa),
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
                    if v != 0.0 {
                        Self::exec_cross_kerr(ws, st, slot_a as usize, slot_b as usize, v);
                    }
                }
                FixedNOp::TwoModeStatic {
                    slot_a,
                    slot_b,
                    block_idx,
                } => self.exec_two_mode_static(
                    ws,
                    st,
                    slot_a as usize,
                    slot_b as usize,
                    block_idx as usize,
                ),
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
                    Self::exec_beam_splitter_dynamic(
                        ws,
                        st,
                        slot_a as usize,
                        slot_b as usize,
                        tv,
                        pv,
                    );
                }
                FixedNOp::ChannelDephasing { slot, sigma } => {
                    let z: f64 = StandardNormal.sample(rng);
                    let phi = sigma * z;
                    if phi != 0.0 {
                        Self::exec_diagonal_dynamic(
                            ws,
                            st,
                            slot as usize,
                            DiagonalKind::Rotation(phi),
                        );
                    }
                }
                FixedNOp::ChannelLoss { slot, eta } => {
                    Self::exec_channel_loss(ws, &mut st, slot as usize, eta, rng);
                }
                FixedNOp::MeasurePnr {
                    slot,
                    threshold,
                    result_slot,
                } => {
                    let k = Self::exec_drop_mode(ws, &mut st, slot as usize, rng);
                    results[result_slot as usize] = if threshold {
                        if k > 0 { 1.0 } else { 0.0 }
                    } else {
                        k as f64
                    };
                }
                FixedNOp::Retire { slot } => {
                    let _ = Self::exec_drop_mode(ws, &mut st, slot as usize, rng);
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
