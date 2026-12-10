//! Vulkan GPU acceleration for [`PeriodicMps`](super::PeriodicMps) sweeps
//! (`--features gpu`; see [`PeriodicMps::set_gpu`](super::PeriodicMps::set_gpu)).
//!
//! Reuses `ketrs`'s existing FP64 Vulkan compute shaders (`mps_gemm.comp`,
//! `mps_mix.comp`, `mps_sum.comp`, `mps_krylov.comp`) to execute every
//! Pippan–White–Evertz local effective Hamiltonian (`BatchedMpoOp`,
//! `StackedPairOp`, `StackedStringOp`) and metric operator (`LocalNormOp`)
//! on the GPU.
//!
//! All three periodic operator types share the exact same 3-stage pipeline:
//! 1. `Y = L_stack · X` (`mps_gemm.comp`: `(n_l·l) × l` by `l × (phys·r)`),
//! 2. `Z = Mix(table, Y)` (`mps_mix.comp`: sparse multi-mode MPO/string/identity mix),
//! 3. `out (+)= Z · R_stack` (`mps_gemm.comp` with split-K on the first term).
//!
//! Each operator packs all `L`, `R^T`, and `Mix` tables into one reusable
//! device buffer (deferred into the first submission so construction does zero
//! synchronous submits). When `Ñ = I`, Krylov time evolution and Lanczos
//! eigensolves run entirely in GPU memory via [`DeviceOp`].

use crate::error::Error;
use crate::gpu::{Buffer, GpuContext, Memory};
use crate::mps::gpu::{
    ApplyScratch, COMPLEX, DeviceOp, Gemm, LANCZOS_BYTES, MIN_SPLIT_K, Mix, Operand, Scratch,
    TARGET_GROUPS, TILE, Table, apply_on_device, bytes_of, compute_barrier, ensure, evolve, gemm,
    lowest_within, mix, usage,
};
use crate::statevector::eigen::{EigenOptions, Ritz};
use crate::statevector::krylov::LinearOperator;
use ash::vk;
use num_complex::Complex64 as C64;
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

/// Minimum local solver dimension for offloading a periodic operator to GPU
/// (above `DIRECT_DIM = 96` so `solve_direct` stays on CPU instead of running
/// up to 96 tiny synchronous GPU round-trips).
pub(super) const GPU_MIN_DIM: usize = 97;

/// Minimum per-matvec FLOPs for offloading a periodic operator to GPU.
pub(super) const GPU_MIN_FLOPS: usize = 1 << 19;

/// Which persistent device slot in [`GpuPeriodicScratch`] holds an operator's
/// packed `L` / `R^T` / `Mix` buffer so `H̃` and `Ñ` can coexist without
/// aliasing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OpSlot {
    Ham,
    Norm,
}

/// Persistent Vulkan scratch buffers shared across all local problems in a
/// periodic sweep so setup and Krylov/Davidson iterations do zero per-site
/// allocations once warmed up.
#[derive(Default)]
pub(super) struct GpuPeriodicScratch {
    /// Shared contraction & Krylov/Lanczos recurrence scratch, cloned as an
    /// `Arc` into each [`GpuLocalOp`] so it implements [`DeviceOp`] directly.
    recurrence: Arc<Mutex<Scratch>>,
    /// Reusable host-visible staging buffer for packing operator tables/stacks.
    op_staging: Option<Buffer>,
    /// Persistent packed device buffer for `H̃`.
    ham_data: Option<Arc<Buffer>>,
    /// Persistent packed device buffer for `Ñ`.
    norm_data: Option<Arc<Buffer>>,
}

/// Reuse `slot`'s cached device buffer if no live [`GpuLocalOp`] holds it and
/// it is large enough; otherwise allocate a fresh `Arc<Buffer>` so existing
/// live operators never have their backing VRAM freed or overwritten.
fn acquire_slot_buffer(
    ctx: &Arc<GpuContext>,
    slot: &mut Option<Arc<Buffer>>,
    bytes: u64,
) -> Result<Arc<Buffer>, Error> {
    if let Some(buf) = slot.as_ref()
        && Arc::strong_count(buf) == 1
    {
        if buf.size >= bytes {
            return Ok(Arc::clone(buf));
        }
        *slot = None;
    }
    // Some headroom, matching `ensure`, as bonds grow during a sweep.
    let size = (bytes + bytes / 4).max(4096);
    let fresh = Arc::new(Buffer::new(ctx, size, usage(), Memory::Device)?);
    *slot = Some(Arc::clone(&fresh));
    Ok(fresh)
}

/// CPU-side specification of one 3-stage stacked operator term to pack onto GPU.
pub(super) struct GpuTermSpec<'a> {
    pub(super) n_l: usize,
    pub(super) l_stack: Cow<'a, [C64]>,
    pub(super) n_r: usize,
    pub(super) r_stack: Cow<'a, [C64]>,
    /// Length `n_r * phys`: `rows[sr * phys + p_out]` lists `(sl, p_in, coeff)`.
    pub(super) rows: Vec<Vec<(usize, usize, C64)>>,
}

/// Estimate FLOPs of one matvec for `specs` at shape `(l, phys, r)`.
pub(super) fn specs_flops(l: usize, r: usize, phys: usize, specs: &[GpuTermSpec<'_>]) -> usize {
    specs
        .iter()
        .map(|s| 8 * l * phys * r * (s.n_l * l + s.n_r * r))
        .sum()
}

struct PackedTerm {
    l_addr: u64,
    r_addr: u64,
    table: Table,
    n_l: usize,
    n_r: usize,
}

/// GPU-resident local periodic effective operator (`H̃` or `Ñ`), packing all
/// stacked MPO, scalar, and crossing-string terms into one reusable device
/// buffer and supporting both single matvecs and GPU-resident Krylov/Lanczos.
pub(super) struct GpuLocalOp {
    ctx: Arc<GpuContext>,
    recurrence: Arc<Mutex<Scratch>>,
    scratch: Arc<Mutex<GpuPeriodicScratch>>,
    /// Backing device buffer keeping the packed `L` / `R^T` / `Mix` tables
    /// alive for the full lifetime of this operator without aliasing.
    data: Arc<Buffer>,
    l: usize,
    r: usize,
    phys: usize,
    terms: Vec<PackedTerm>,
    max_n_l: usize,
    max_n_r: usize,
    flops: usize,
    /// Packed bytes waiting to be copied into `data` on the first submission
    /// (fusing upload with the first matvec or Krylov batch).
    pending_upload: Mutex<Option<Vec<u8>>>,
    error: Mutex<Option<Error>>,
}

fn align16(buf: &mut Vec<u8>) -> u64 {
    while !buf.len().is_multiple_of(16) {
        buf.push(0);
    }
    buf.len() as u64
}

impl GpuLocalOp {
    /// Pack all non-empty stacked operator terms into one contiguous reusable
    /// device buffer (`slot` in `scratch`). Upload is deferred into the first
    /// submission so setup performs zero synchronous GPU round-trips.
    /// Returns `Ok(None)` if there are no active terms.
    pub(super) fn new(
        ctx: &Arc<GpuContext>,
        scratch: &Arc<Mutex<GpuPeriodicScratch>>,
        slot: OpSlot,
        l: usize,
        r: usize,
        phys: usize,
        specs: &[GpuTermSpec<'_>],
    ) -> Result<Option<Self>, Error> {
        if l == 0 || r == 0 || phys == 0 {
            return Ok(None);
        }
        let active: Vec<&GpuTermSpec<'_>> = specs
            .iter()
            .filter(|s| s.n_l > 0 && s.n_r > 0 && !s.l_stack.is_empty() && !s.r_stack.is_empty())
            .collect();
        if active.is_empty() {
            return Ok(None);
        }

        // Pack every term's `L`, `R^T`, `starts`, and `entries` into a single
        // 16-byte-aligned byte blob.
        let mut packed: Vec<u8> = Vec::new();
        let mut meta: Vec<(u64, u64, u64, u64, usize, usize)> = Vec::with_capacity(active.len());
        let mut max_n_l = 0usize;
        let mut max_n_r = 0usize;
        let mut flops = 0usize;

        for spec in &active {
            let l_off = align16(&mut packed);
            packed.extend_from_slice(bytes_of(&spec.l_stack));

            let r_off = align16(&mut packed);
            packed.extend_from_slice(bytes_of(&spec.r_stack));

            let starts_off = align16(&mut packed);
            let mut at = 0u32;
            packed.extend_from_slice(&at.to_le_bytes());
            debug_assert_eq!(spec.rows.len(), spec.n_r * phys);
            for row in &spec.rows {
                at += row.len() as u32;
                packed.extend_from_slice(&at.to_le_bytes());
            }

            let entries_off = align16(&mut packed);
            let entries_start = packed.len();
            for row in &spec.rows {
                for &(sl, p_in, f) in row {
                    packed.extend_from_slice(&f.re.to_le_bytes());
                    packed.extend_from_slice(&f.im.to_le_bytes());
                    packed.extend_from_slice(&(sl as u32).to_le_bytes());
                    packed.extend_from_slice(&(p_in as u32).to_le_bytes());
                    packed.extend_from_slice(&[0u8; 8]);
                }
            }
            if packed.len() == entries_start {
                packed.resize(entries_start + 32, 0);
            }

            meta.push((l_off, r_off, starts_off, entries_off, spec.n_l, spec.n_r));
            max_n_l = max_n_l.max(spec.n_l);
            max_n_r = max_n_r.max(spec.n_r);
            flops += 8 * l * phys * r * (spec.n_l * l + spec.n_r * r);
        }

        let total_bytes = packed.len() as u64;
        let (recurrence, data) = {
            let mut guard = scratch.lock().expect("GPU periodic scratch lock");
            let rec = guard.recurrence.clone();
            let slot_buf = match slot {
                OpSlot::Ham => &mut guard.ham_data,
                OpSlot::Norm => &mut guard.norm_data,
            };
            let data = acquire_slot_buffer(ctx, slot_buf, total_bytes)?;
            (rec, data)
        };
        let base = data.device_address();

        let terms = meta
            .into_iter()
            .map(|(lo, ro, so, eo, n_l, n_r)| PackedTerm {
                l_addr: base + lo,
                r_addr: base + ro,
                table: Table {
                    starts: base + so,
                    entries: base + eo,
                },
                n_l,
                n_r,
            })
            .collect();

        Ok(Some(GpuLocalOp {
            ctx: ctx.clone(),
            recurrence,
            scratch: scratch.clone(),
            data,
            l,
            r,
            phys,
            terms,
            max_n_l,
            max_n_r,
            flops,
            pending_upload: Mutex::new(Some(packed)),
            error: Mutex::new(None),
        }))
    }

    /// Execute `out = Op x` on the GPU in one command-buffer submission.
    /// Returns `true` on success, `false` if a Vulkan error occurred (leaving
    /// the error recorded and allowing graceful CPU fallback).
    pub(super) fn try_apply(&self, x: &[C64], out: &mut [C64]) -> bool {
        let len = self.l * self.phys * self.r;
        debug_assert_eq!(x.len(), len);
        debug_assert_eq!(out.len(), len);
        if self.terms.is_empty() {
            out.fill(C64::new(0.0, 0.0));
            return true;
        }
        apply_on_device(self, x, out);
        self.error
            .lock()
            .expect("GPU periodic error lock")
            .is_none()
    }

    /// `amps ← exp(-iHt) amps` with the Lanczos recurrence in GPU memory
    /// (`mps_krylov.comp`), avoiding host↔GPU vector copies per matvec.
    pub(super) fn evolve(&self, amps: &mut [C64], time: f64) -> Result<(), Error> {
        evolve(self, amps, time)
    }

    /// Lowest Ritz pair of `H` with the Lanczos recurrence in GPU memory
    /// (`mps_krylov.comp`), avoiding host↔GPU vector copies per matvec.
    pub(super) fn lowest(&self, v0: &[C64], options: &EigenOptions) -> Result<Ritz<C64>, Error> {
        lowest_within(self, v0, options, LANCZOS_BYTES)
    }
}

impl DeviceOp for GpuLocalOp {
    fn ctx(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    fn scratch(&self) -> &Mutex<Scratch> {
        &self.recurrence
    }

    fn len(&self) -> usize {
        self.l * self.phys * self.r
    }

    fn flops(&self) -> usize {
        self.flops
    }

    fn prepare(&self, s: &mut Scratch) -> Result<ApplyScratch, Error> {
        let ctx = &self.ctx;
        let (l, r, phys) = (self.l, self.r, self.phys);
        let pr = phys * r;
        let bytes = self.len() as u64 * COMPLEX;
        let y_bytes = (self.max_n_l * l * pr) as u64 * COMPLEX;
        let z_bytes = (l * phys * self.max_n_r * r) as u64 * COMPLEX;

        // Split-K headroom for term 0's second contraction.
        let tiles = (l * phys).div_ceil(TILE as usize) * r.div_ceil(TILE as usize);
        let max_splits = (self.terms[0].n_r * r / MIN_SPLIT_K as usize)
            .min((TARGET_GROUPS as usize).div_ceil(tiles.max(1)))
            .max(1);
        let parts_bytes = bytes * max_splits as u64;

        let mut pending = self
            .pending_upload
            .lock()
            .expect("GPU periodic upload lock");
        let preamble = if let Some(packed) = pending.as_ref() {
            let upload_bytes = packed.len() as u64;
            let mut guard = self.scratch.lock().expect("GPU periodic scratch lock");
            let staging = ensure(ctx, &mut guard.op_staging, upload_bytes, Memory::Upload)?;
            staging.write(packed);
            Some((staging.buffer, self.data.buffer, upload_bytes))
        } else {
            None
        };

        let y = ensure(ctx, &mut s.y, y_bytes, Memory::Device)?.device_address();
        let z_buffer = ensure(ctx, &mut s.z, z_bytes, Memory::Device)?;
        let (z, z_buf) = (z_buffer.device_address(), z_buffer.buffer);
        let parts = ensure(ctx, &mut s.parts, parts_bytes, Memory::Device)?.device_address();
        *pending = None;

        Ok(ApplyScratch {
            y,
            z,
            z_buf,
            parts,
            max_splits,
            tables_base: 0,
            preamble,
        })
    }

    fn record_apply(&self, cmd: vk::CommandBuffer, x: u64, out: u64, s: ApplyScratch) {
        let ctx = &self.ctx;
        let (l, r, phys) = (self.l, self.r, self.phys);
        let pr = phys * r;
        for (idx, term) in self.terms.iter().enumerate() {
            let add = idx > 0;
            // Stage 1: Y[(sl, i), (p, j)] = L_stack[(sl, i), a] · X[a, (p, j)].
            gemm(
                ctx,
                cmd,
                Gemm {
                    a: Operand::new(term.l_addr, 0, l, 1),
                    b: Operand::new(x, 0, pr, 1),
                    c: s.y,
                    c_batch: 0,
                    c_row: pr,
                    m: term.n_l * l,
                    n: pr,
                    k: l,
                    batch: 1,
                    add: false,
                },
                None,
            );
            compute_barrier(ctx, cmd);
            // Stage 2: Z[(i, p_out), (sr, j)] = Σ f · Y[(sl, i), (p_in, j)].
            let nr_r = term.n_r * r;
            mix(
                ctx,
                cmd,
                Mix {
                    input: s.y,
                    output: s.z,
                    table: term.table,
                    blocks: term.n_r,
                    phys,
                    rows: l,
                    cols: r,
                    in_strides: [l * pr, pr, r, 1],
                    out_strides: [r, phys * nr_r, nr_r, 1],
                },
            );
            compute_barrier(ctx, cmd);
            // Stage 3: out[(i, p_out), j'] (+)= Z[(i, p_out), (sr, j)] · R_stack[(sr, j), j'].
            gemm(
                ctx,
                cmd,
                Gemm {
                    a: Operand::new(s.z, 0, nr_r, 1),
                    b: Operand::new(term.r_addr, 0, r, 1),
                    c: out,
                    c_batch: 0,
                    c_row: r,
                    m: l * phys,
                    n: r,
                    k: nr_r,
                    batch: 1,
                    add,
                },
                if !add {
                    Some((s.parts, s.max_splits))
                } else {
                    None
                },
            );
            if idx + 1 < self.terms.len() {
                compute_barrier(ctx, cmd);
            }
        }
    }

    fn errors(&self) -> &Mutex<Option<Error>> {
        &self.error
    }
}

impl LinearOperator<C64> for GpuLocalOp {
    fn apply(&self, x: &[C64], out: &mut [C64]) {
        apply_on_device(self, x, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::statevector::eigen::lanczos_lowest_from;
    use crate::statevector::evolve::krylov_evolve;

    fn gpu() -> Option<Arc<GpuContext>> {
        GpuContext::new().ok().filter(|c| c.supports_mps())
    }

    fn rand_hermitian(dim: usize, seed: &mut u64) -> Vec<C64> {
        let mut next = || -> f64 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut a = vec![C64::new(0.0, 0.0); dim * dim];
        for i in 0..dim {
            a[i * dim + i] = C64::new(next(), 0.0);
            for j in i + 1..dim {
                let v = C64::new(next(), next());
                a[i * dim + j] = v;
                a[j * dim + i] = v.conj();
            }
        }
        a
    }

    struct CpuRefTerm {
        n_l: usize,
        l_stack: Vec<C64>,
        n_r: usize,
        r_stack: Vec<C64>,
        rows: Vec<Vec<(usize, usize, C64)>>,
    }

    /// Reference CPU operator for `sum_t (L_t ⊗ M_t ⊗ R_t)`.
    struct CpuRefOp {
        l: usize,
        r: usize,
        phys: usize,
        terms: Vec<CpuRefTerm>,
    }

    impl LinearOperator<C64> for CpuRefOp {
        fn apply(&self, x: &[C64], out: &mut [C64]) {
            let (l, r, phys) = (self.l, self.r, self.phys);
            out.fill(C64::new(0.0, 0.0));
            for CpuRefTerm {
                n_l,
                l_stack,
                n_r,
                r_stack,
                rows,
            } in &self.terms
            {
                // Y[(sl, i), (p, j)] = sum_a L_stack[(sl, i), a] * X[a, (p, j)]
                let mut y = vec![C64::new(0.0, 0.0); n_l * l * phys * r];
                for sl in 0..*n_l {
                    for i in 0..l {
                        for p in 0..phys {
                            for j in 0..r {
                                let mut acc = C64::new(0.0, 0.0);
                                for a in 0..l {
                                    acc +=
                                        l_stack[(sl * l + i) * l + a] * x[(a * phys + p) * r + j];
                                }
                                y[((sl * l + i) * phys + p) * r + j] = acc;
                            }
                        }
                    }
                }
                // Z[(i, p_out), (sr, j)] = sum f * Y[(sl, i), (p_in, j)]
                let mut z = vec![C64::new(0.0, 0.0); l * phys * n_r * r];
                for sr in 0..*n_r {
                    for p_out in 0..phys {
                        for &(sl, p_in, f) in &rows[sr * phys + p_out] {
                            for i in 0..l {
                                for j in 0..r {
                                    z[(i * phys + p_out) * (n_r * r) + sr * r + j] +=
                                        f * y[((sl * l + i) * phys + p_in) * r + j];
                                }
                            }
                        }
                    }
                }
                // out[(i, p_out), j'] += sum_{sr, j} Z[...] * R_stack[(sr, j), j']
                for i in 0..l {
                    for p_out in 0..phys {
                        for jp in 0..r {
                            let mut acc = C64::new(0.0, 0.0);
                            for sr in 0..*n_r {
                                for j in 0..r {
                                    acc += z[(i * phys + p_out) * (n_r * r) + sr * r + j]
                                        * r_stack[(sr * r + j) * r + jp];
                                }
                            }
                            out[(i * phys + p_out) * r + jp] += acc;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn packed_periodic_gpu_op_evolve_and_lowest_match_cpu() {
        let Some(ctx) = gpu() else { return };
        let scratch = Arc::new(Mutex::new(GpuPeriodicScratch::default()));
        let (l, r, phys) = (9usize, 7usize, 4usize);
        let len = l * phys * r;
        let mut seed = 123u64;

        // Build two Hermitian terms (term 0: multi-mode mixed; term 1: scalar)
        // so both single-buffer packing, multi-term accumulation, and GPU-resident
        // Krylov/Lanczos are exercised.
        let n_m0 = 3;
        let mut l0 = Vec::new();
        let mut r0 = Vec::new();
        for _ in 0..n_m0 {
            l0.extend_from_slice(&rand_hermitian(l, &mut seed));
            // R_t is Hermitian => R_t^T is also Hermitian in the complex conjugate
            // sense; use real symmetric R to keep the total operator strictly Hermitian.
            let mut rm = rand_hermitian(r, &mut seed);
            for v in &mut rm {
                v.im = 0.0;
            }
            r0.extend_from_slice(&rm);
        }
        let mut rows0 = vec![Vec::new(); n_m0 * phys];
        for m in 0..n_m0 {
            for p in 0..phys {
                rows0[m * phys + p].push((m, p, C64::new(0.5 + 0.2 * p as f64, 0.0)));
                let q = p ^ 1;
                rows0[m * phys + p].push((m, q, C64::new(0.3, 0.0)));
            }
        }
        let l1 = rand_hermitian(l, &mut seed);
        let mut r1 = rand_hermitian(r, &mut seed);
        for v in &mut r1 {
            v.im = 0.0;
        }
        let rows1: Vec<Vec<(usize, usize, C64)>> = (0..phys)
            .map(|p| vec![(0, p, C64::new(1.0, 0.0))])
            .collect();

        let specs = [
            GpuTermSpec {
                n_l: n_m0,
                l_stack: Cow::Borrowed(&l0),
                n_r: n_m0,
                r_stack: Cow::Borrowed(&r0),
                rows: rows0.clone(),
            },
            GpuTermSpec {
                n_l: 1,
                l_stack: Cow::Borrowed(&l1),
                n_r: 1,
                r_stack: Cow::Borrowed(&r1),
                rows: rows1.clone(),
            },
        ];
        // Also build a norm op in OpSlot::Norm to verify both slots coexist cleanly.
        let norm_op = GpuLocalOp::new(&ctx, &scratch, OpSlot::Norm, l, r, phys, &specs[1..])
            .unwrap()
            .unwrap();
        let ham_op = GpuLocalOp::new(&ctx, &scratch, OpSlot::Ham, l, r, phys, &specs)
            .unwrap()
            .unwrap();

        let cpu_ham = CpuRefOp {
            l,
            r,
            phys,
            terms: vec![
                CpuRefTerm {
                    n_l: n_m0,
                    l_stack: l0,
                    n_r: n_m0,
                    r_stack: r0,
                    rows: rows0,
                },
                CpuRefTerm {
                    n_l: 1,
                    l_stack: l1.clone(),
                    n_r: 1,
                    r_stack: r1.clone(),
                    rows: rows1.clone(),
                },
            ],
        };
        let cpu_norm = CpuRefOp {
            l,
            r,
            phys,
            terms: vec![CpuRefTerm {
                n_l: 1,
                l_stack: l1,
                n_r: 1,
                r_stack: r1,
                rows: rows1,
            }],
        };

        let x: Vec<C64> = (0..len)
            .map(|k| C64::new(((k * 17) % 23) as f64 - 11.0, ((k * 13) % 19) as f64 - 9.0))
            .collect();

        // 1. Both coexisting operators match CPU matvec.
        let (mut want_h, mut got_h) =
            (vec![C64::new(0.0, 0.0); len], vec![C64::new(0.0, 0.0); len]);
        cpu_ham.apply(&x, &mut want_h);
        assert!(ham_op.try_apply(&x, &mut got_h));
        let diff_h = want_h
            .iter()
            .zip(&got_h)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(diff_h < 1e-11, "ham apply diff {diff_h}");

        let (mut want_n, mut got_n) =
            (vec![C64::new(0.0, 0.0); len], vec![C64::new(0.0, 0.0); len]);
        cpu_norm.apply(&x, &mut want_n);
        assert!(norm_op.try_apply(&x, &mut got_n));
        let diff_n = want_n
            .iter()
            .zip(&got_n)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(diff_n < 1e-11, "norm apply diff {diff_n}");

        // 2. GPU-resident Krylov evolve matches CPU.
        let (mut want_ev, mut got_ev) = (x.clone(), x.clone());
        krylov_evolve(&cpu_ham, &mut want_ev, 0.35, true).unwrap();
        ham_op.evolve(&mut got_ev, 0.35).unwrap();
        let scale = x.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let diff_ev = want_ev
            .iter()
            .zip(&got_ev)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(diff_ev < 1e-10 * scale, "evolve diff {diff_ev}");

        // 3. GPU-resident Lanczos lowest matches CPU.
        let v0: Vec<C64> = x.iter().map(|&v| v / scale).collect();
        let opts = EigenOptions::default();
        let want_r = lanczos_lowest_from(&cpu_ham, &v0, &[], &opts).unwrap();
        let got_r = ham_op.lowest(&v0, &opts).unwrap();
        assert!(got_r.converged);
        assert!(
            (want_r.value - got_r.value).abs() < 1e-10,
            "lowest eigenvalue {} vs {}",
            got_r.value,
            want_r.value
        );
    }

    #[test]
    fn concurrent_same_slot_ops_do_not_alias_and_reclaim_on_drop() {
        let Some(ctx) = gpu() else { return };
        let scratch = Arc::new(Mutex::new(GpuPeriodicScratch::default()));
        let (l, r, phys) = (8usize, 6usize, 2usize);
        let len = l * phys * r;
        let mut seed = 777u64;

        let l_small = rand_hermitian(l, &mut seed);
        let r_small = rand_hermitian(r, &mut seed);
        let rows_small: Vec<Vec<(usize, usize, C64)>> = (0..phys)
            .map(|p| vec![(0, p, C64::new(1.0 + 0.5 * p as f64, 0.0))])
            .collect();

        // Make `op2` significantly larger than `op1` so a naive shared slot
        // would reallocate and destroy `op1`'s backing buffer.
        let n_big = 20;
        let mut l_big = Vec::new();
        let mut r_big = Vec::new();
        for _ in 0..n_big {
            l_big.extend_from_slice(&rand_hermitian(l, &mut seed));
            r_big.extend_from_slice(&rand_hermitian(r, &mut seed));
        }
        let mut rows_big = vec![Vec::new(); n_big * phys];
        for m in 0..n_big {
            for p in 0..phys {
                rows_big[m * phys + p].push((m, p, C64::new(0.25, 0.0)));
            }
        }

        let spec_small = [GpuTermSpec {
            n_l: 1,
            l_stack: Cow::Borrowed(&l_small),
            n_r: 1,
            r_stack: Cow::Borrowed(&r_small),
            rows: rows_small.clone(),
        }];
        let spec_big = [GpuTermSpec {
            n_l: n_big,
            l_stack: Cow::Borrowed(&l_big),
            n_r: n_big,
            r_stack: Cow::Borrowed(&r_big),
            rows: rows_big.clone(),
        }];

        // Create two live operators in the SAME slot before applying either.
        let op1 = GpuLocalOp::new(&ctx, &scratch, OpSlot::Ham, l, r, phys, &spec_small)
            .unwrap()
            .unwrap();
        let op2 = GpuLocalOp::new(&ctx, &scratch, OpSlot::Ham, l, r, phys, &spec_big)
            .unwrap()
            .unwrap();
        assert!(
            !Arc::ptr_eq(&op1.data, &op2.data),
            "concurrent same-slot ops must not alias backing VRAM"
        );

        let cpu1 = CpuRefOp {
            l,
            r,
            phys,
            terms: vec![CpuRefTerm {
                n_l: 1,
                l_stack: l_small.clone(),
                n_r: 1,
                r_stack: r_small.clone(),
                rows: rows_small,
            }],
        };
        let cpu2 = CpuRefOp {
            l,
            r,
            phys,
            terms: vec![CpuRefTerm {
                n_l: n_big,
                l_stack: l_big,
                n_r: n_big,
                r_stack: r_big,
                rows: rows_big,
            }],
        };

        let x: Vec<C64> = (0..len)
            .map(|k| C64::new(((k * 7) % 13) as f64 - 6.0, ((k * 11) % 17) as f64 - 8.0))
            .collect();

        // Apply op2 first, then op1: both must match their own CPU reference.
        let (mut want2, mut got2) = (vec![C64::new(0.0, 0.0); len], vec![C64::new(0.0, 0.0); len]);
        cpu2.apply(&x, &mut want2);
        assert!(op2.try_apply(&x, &mut got2));
        let diff2 = want2
            .iter()
            .zip(&got2)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(diff2 < 1e-11, "op2 diff {diff2}");

        let (mut want1, mut got1) = (vec![C64::new(0.0, 0.0); len], vec![C64::new(0.0, 0.0); len]);
        cpu1.apply(&x, &mut want1);
        assert!(op1.try_apply(&x, &mut got1));
        let diff1 = want1
            .iter()
            .zip(&got1)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(diff1 < 1e-11, "op1 diff {diff1}");

        // Once both are dropped, the cached slot buffer (strong_count == 1)
        // is reused without reallocating.
        let op2_ptr = Arc::as_ptr(&op2.data);
        drop(op1);
        drop(op2);

        let op3 = GpuLocalOp::new(&ctx, &scratch, OpSlot::Ham, l, r, phys, &spec_small)
            .unwrap()
            .unwrap();
        assert_eq!(
            Arc::as_ptr(&op3.data),
            op2_ptr,
            "unshared slot buffer should be reused once prior op is dropped"
        );
        let mut got3 = vec![C64::new(0.0, 0.0); len];
        assert!(op3.try_apply(&x, &mut got3));
        let diff3 = want1
            .iter()
            .zip(&got3)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0, f64::max);
        assert!(diff3 < 1e-11, "op3 diff {diff3}");
    }
}
