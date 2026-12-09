//! Vulkan GPU compute kernels for continuous-variable Fock statevectors
//! ([`GpuFockState`]) and exact double-precision permanents ([`permanent_gpu`]).
//!
//! Uses `ketrs`'s existing [`GpuContext`] (Vulkan 1.2, `buffer_device_address`,
//! and `shader_float64`). Circuits run back-to-back in a single command-buffer
//! submission with ping-pong VRAM buffers so intermediate amplitudes never
//! leave the GPU.

use super::boson_sampling::permanent as cpu_permanent;
use super::circuit::{ModeCircuit, ModeOp};
use super::fixed_n::{build_two_mode_blocks, givens_decompose};
use super::fock_ops::{
    beam_splitter_blocks, cached_quad_eigen, cubic_phase_matrix, displacement_matrix,
    quadratic_phase_matrix, squeezing_matrix, two_mode_squeezing_blocks,
};
use super::gate::{ModeGate, TwoModeGate};
use crate::error::Error;
use crate::gpu::context::{Buffer, CvKernel, GpuContext, MAX_GROUPS, Memory, REDUCTION_GROUPS};
use ash::vk;
use num_complex::Complex64 as C64;
use std::sync::{Arc, Mutex, OnceLock};

/// Smallest matrix dimension routed to the GPU in [`permanent_gpu`].
/// Below this size, CPU Glynn beats Vulkan dispatch/synchronisation latency.
const MIN_GPU_PERM_N: usize = 18;

/// Largest matrix dimension supported directly by `cv_perm.comp` (`2^27` steps).
const MAX_GPU_PERM_N: usize = 28;

/// Workgroup size declared in `cv_perm.comp`.
const PERM_WORKGROUP: u32 = 64;

/// Maximum workgroups dispatched by `cv_perm.comp`.
const MAX_PERM_GROUPS: u32 = 4096;

/// Workgroup size declared in `cv_fock_*.comp`.
const FOCK_WORKGROUP: u32 = 256;

fn c64_as_bytes(slice: &[C64]) -> &[u8] {
    // SAFETY: `Complex<f64>` is `#[repr(C)]` two contiguous `f64`s (16 bytes).
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn u32_as_bytes(slice: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding bytes.
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

fn bytes_to_c64_vec(bytes: &[u8]) -> Vec<C64> {
    assert_eq!(bytes.len() % 16, 0);
    let n = bytes.len() / 16;
    let mut out = vec![C64::new(0.0, 0.0); n];
    // SAFETY: copying `16 * n` bytes into a freshly allocated `Vec<C64>`.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr() as *mut u8, bytes.len());
    }
    out
}

fn sum_f64_bytes(bytes: &[u8]) -> f64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    assert!(rem.is_empty());
    chunks.iter().map(|&c| f64::from_ne_bytes(c)).sum()
}

fn addr_uvec2(addr: u64) -> [u32; 2] {
    [addr as u32, (addr >> 32) as u32]
}

fn storage_bda_usage(extra: vk::BufferUsageFlags) -> vk::BufferUsageFlags {
    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | extra
}

/// Reusable GPU scratch buffers for [`permanent_gpu_direct`] so repeated calls
/// avoid per-call `vkAllocateMemory`/`vkFreeMemory`.
struct PermScratch {
    ctx: Arc<GpuContext>,
    mat_buf: Buffer,
    out_buf: Buffer,
}

fn perm_scratch_cache() -> &'static Mutex<Option<PermScratch>> {
    static CACHE: OnceLock<Mutex<Option<PermScratch>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Exact double-precision permanent of an `n × n` row-major complex matrix on
/// the Vulkan GPU via parallel Glynn Gray-code chunking (`cv_perm.comp`).
///
/// Falls back to the CPU implementation when `n < 18`, `n > 28`, or the GPU
/// lacks 64-bit float / buffer-device-address support.
pub fn permanent_gpu(ctx: &Arc<GpuContext>, matrix: &[C64], n: usize) -> Result<C64, Error> {
    if matrix.len() != n * n {
        return Err(Error::InvalidArgument(format!(
            "permanent_gpu needs {} entries for {n}×{n}, got {}",
            n * n,
            matrix.len()
        )));
    }
    if !(MIN_GPU_PERM_N..=MAX_GPU_PERM_N).contains(&n) || !ctx.supports_cv() {
        return cpu_permanent(matrix, n);
    }
    permanent_gpu_direct(ctx, matrix, n)
}

/// Execute `cv_perm.comp` directly on the GPU for any `2 <= n <= 28` without
/// the small-`n` CPU threshold (used internally and by unit tests).
pub(crate) fn permanent_gpu_direct(
    ctx: &Arc<GpuContext>,
    matrix: &[C64],
    n: usize,
) -> Result<C64, Error> {
    if matrix.len() != n * n {
        return Err(Error::InvalidArgument(format!(
            "permanent_gpu needs {} entries for {n}×{n}, got {}",
            n * n,
            matrix.len()
        )));
    }
    if n <= 1 || n > MAX_GPU_PERM_N || !ctx.supports_cv() {
        return cpu_permanent(matrix, n);
    }

    // Transpose row-major input to column-major so column `j` is contiguous for
    // the Gray-code update loop in `cv_perm.comp`.
    let mut col_major = vec![C64::new(0.0, 0.0); n * n];
    for r in 0..n {
        for c in 0..n {
            col_major[c * n + r] = matrix[r * n + c];
        }
    }

    let total_steps: u32 = 1u32 << (n - 1);
    // Pick workgroup count to saturate all CUs while keeping enough Gray-code
    // steps per thread to amortize the initial O(n²) setup.
    let target_groups: u32 = if total_steps <= 4096 {
        total_steps.div_ceil(PERM_WORKGROUP).max(1)
    } else {
        (total_steps / (PERM_WORKGROUP * 64)).clamp(64, MAX_PERM_GROUPS)
    };
    let total_threads = target_groups * PERM_WORKGROUP;
    let steps_per_thread = total_steps.div_ceil(total_threads);
    let num_groups = total_steps.div_ceil(steps_per_thread * PERM_WORKGROUP);
    let out_bytes = (num_groups as u64) * 16;

    let kernel = match n {
        0..=16 => CvKernel::Permanent16,
        17..=20 => CvKernel::Permanent20,
        21..=24 => CvKernel::Permanent24,
        _ => CvKernel::Permanent28,
    };

    let mut guard = perm_scratch_cache()
        .lock()
        .expect("permanent scratch lock poisoned");
    let needs_alloc = !guard.as_ref().is_some_and(|s| Arc::ptr_eq(&s.ctx, ctx));
    if needs_alloc {
        let max_mat_bytes = (MAX_GPU_PERM_N * MAX_GPU_PERM_N * 16) as u64;
        let max_out_bytes = (MAX_PERM_GROUPS as u64) * 16;
        let mat_buf = Buffer::new(
            ctx,
            max_mat_bytes,
            storage_bda_usage(vk::BufferUsageFlags::empty()),
            Memory::Upload,
        )?;
        let out_buf = Buffer::new(
            ctx,
            max_out_bytes,
            storage_bda_usage(vk::BufferUsageFlags::empty()),
            Memory::Download,
        )?;
        *guard = Some(PermScratch {
            ctx: Arc::clone(ctx),
            mat_buf,
            out_buf,
        });
    }
    let scratch = guard.as_mut().expect("permanent scratch allocated");
    scratch.mat_buf.write(c64_as_bytes(&col_major));

    #[repr(C)]
    struct PermPush {
        mat_addr: [u32; 2],
        out_addr: [u32; 2],
        n: u32,
        total_steps: u32,
        steps_per_thread: u32,
        _pad: u32,
    }
    let push = PermPush {
        mat_addr: addr_uvec2(scratch.mat_buf.device_address()),
        out_addr: addr_uvec2(scratch.out_buf.device_address()),
        n: n as u32,
        total_steps,
        steps_per_thread,
        _pad: 0,
    };
    let push_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(&push as *const PermPush as *const u8, size_of::<PermPush>())
    };

    ctx.submit(|cmd| {
        ctx.cv_dispatch(cmd, kernel, push_bytes, [num_groups, 1, 1]);
    })?;

    let partials = bytes_to_c64_vec(scratch.out_buf.mapped(out_bytes as usize)?);
    let mut sum = C64::new(0.0, 0.0);
    for z in partials {
        sum += z;
    }
    let scale = 1.0 / (total_steps as f64);
    Ok(sum * scale)
}

/// Prepared GPU gate dispatch recorded into a single batched command buffer.
enum PreparedGate {
    Diag {
        offset_bytes: u64,
        stride_a: u32,
        stride_b: u32,
    },
    Dense1 {
        offset_bytes: u64,
        stride: u32,
    },
    TwoMode {
        gate_offset_bytes: u64,
        table_offset_bytes: u64,
        stride_a: u32,
        stride_b: u32,
        kind: u32,
        total_gate_elems: u32,
    },
}

/// Cutoff Fock statevector resident in Vulkan GPU VRAM (double precision).
pub struct GpuFockState {
    ctx: Arc<GpuContext>,
    n_modes: usize,
    cutoff: usize,
    total_len: usize,
    /// Primary statevector buffer in `Memory::Device`.
    state: Buffer,
    /// Scratch buffer of equal size in `Memory::Device` for ping-pong gates.
    scratch: Buffer,
    /// Fixed-size reduction output buffer in `Memory::Device` (`REDUCTION_GROUPS * 8` bytes).
    reduce_buf: Buffer,
    /// Reusable host-visible upload staging buffer for gate tables (grows as needed).
    gate_upload: Option<Buffer>,
    /// Reusable device-local gate-pool buffer in VRAM (grows as needed).
    gate_device: Option<Buffer>,
    /// Reusable host staging buffer for packing gate tables before upload.
    host_pool: Vec<u8>,
    /// Reusable host queue of prepared gate dispatches.
    host_prepared: Vec<PreparedGate>,
}

impl GpuFockState {
    /// Vacuum state `|0…0⟩` on `n_modes` modes with Fock cutoff `cutoff` in GPU VRAM.
    pub fn vacuum(ctx: &Arc<GpuContext>, n_modes: usize, cutoff: usize) -> Result<Self, Error> {
        if !ctx.supports_cv() {
            return Err(Error::Gpu(
                "GPU lacks 64-bit float or buffer-device-address support for CV Fock kernels"
                    .into(),
            ));
        }
        let total_len = checked_dim(cutoff, n_modes)?;
        let mut init = vec![C64::new(0.0, 0.0); total_len];
        init[0] = C64::new(1.0, 0.0);
        Self::from_amplitudes(ctx, n_modes, cutoff, &init)
    }

    /// Upload a host slice of `cutoff^n_modes` amplitudes into GPU VRAM.
    pub fn from_amplitudes(
        ctx: &Arc<GpuContext>,
        n_modes: usize,
        cutoff: usize,
        amps: &[C64],
    ) -> Result<Self, Error> {
        if !ctx.supports_cv() {
            return Err(Error::Gpu(
                "GPU lacks 64-bit float or buffer-device-address support for CV Fock kernels"
                    .into(),
            ));
        }
        let total_len = checked_dim(cutoff, n_modes)?;
        if amps.len() != total_len {
            return Err(Error::InvalidArgument(format!(
                "expected {total_len} amplitudes for {n_modes} modes at cutoff {cutoff}, got {}",
                amps.len()
            )));
        }
        let bytes = (total_len * 16) as u64;
        let state = Buffer::new(
            ctx,
            bytes,
            storage_bda_usage(
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            ),
            Memory::Device,
        )?;
        let scratch = Buffer::new(
            ctx,
            bytes,
            storage_bda_usage(
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            ),
            Memory::Device,
        )?;
        let reduce_buf = Buffer::new(
            ctx,
            (REDUCTION_GROUPS as u64) * 8,
            storage_bda_usage(vk::BufferUsageFlags::TRANSFER_SRC),
            Memory::Device,
        )?;

        let src_bytes = c64_as_bytes(amps);
        let mut staging = ctx.upload_staging(bytes)?;
        let chunk_cap = (staging.capacity() & !15).max(16);
        let mut offset = 0u64;
        while offset < bytes {
            let chunk = (bytes - offset).min(chunk_cap);
            let start = offset as usize;
            let len = chunk as usize;
            staging
                .as_mut_slice(len)
                .copy_from_slice(&src_bytes[start..start + len]);
            let staging_buf = staging.buffer();
            ctx.submit(|cmd| {
                let region = [vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(offset)
                    .size(chunk)];
                // SAFETY: valid buffers of sufficient size in a recording command buffer.
                unsafe {
                    ctx.device
                        .cmd_copy_buffer(cmd, staging_buf, state.buffer, &region);
                }
            })?;
            offset += chunk;
        }
        drop(staging);

        Ok(GpuFockState {
            ctx: Arc::clone(ctx),
            n_modes,
            cutoff,
            total_len,
            state,
            scratch,
            reduce_buf,
            gate_upload: None,
            gate_device: None,
            host_pool: Vec::new(),
            host_prepared: Vec::new(),
        })
    }

    /// Run a bound, measurement-free `ModeCircuit` completely on the GPU in a
    /// single batched Vulkan command-buffer submission.
    pub fn from_circuit(
        ctx: &Arc<GpuContext>,
        circuit: &ModeCircuit,
        cutoff: usize,
    ) -> Result<Self, Error> {
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if !circuit.is_unitary() {
            return Err(Error::InvalidArgument(
                "GpuFockState::from_circuit expects a measurement-free circuit".into(),
            ));
        }
        let n_modes = circuit.n_modes();
        let total_len = checked_dim(cutoff, n_modes)?;
        let init = build_product_input(circuit, cutoff, total_len)?;
        let mut st = Self::from_amplitudes(ctx, n_modes, cutoff, &init)?;
        st.run(circuit)?;
        Ok(st)
    }

    /// Apply every operation in a bound, measurement-free `ModeCircuit` to this
    /// state in a single batched Vulkan command-buffer submission.
    ///
    /// The circuit's initial mode inputs are ignored; all gates act on the
    /// current statevector in VRAM.
    pub fn run(&mut self, circuit: &ModeCircuit) -> Result<(), Error> {
        if circuit.n_modes() != self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} modes, expected {}",
                circuit.n_modes(),
                self.n_modes
            )));
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(
                "circuit has unbound parameters; bind it first".into(),
            ));
        }
        if !circuit.is_unitary() {
            return Err(Error::InvalidArgument(
                "GpuFockState::run expects a measurement-free circuit".into(),
            ));
        }
        self.host_pool.clear();
        self.host_prepared.clear();
        for op in circuit.ops() {
            prepare_op(
                &mut self.host_pool,
                &mut self.host_prepared,
                op,
                self.n_modes,
                self.cutoff,
            )?;
        }
        self.run_prepared()
    }

    /// Number of modes.
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Local Fock cutoff `d`.
    pub fn cutoff(&self) -> usize {
        self.cutoff
    }

    /// Download all `cutoff^n_modes` amplitudes to host memory.
    pub fn amplitudes(&self) -> Result<Vec<C64>, Error> {
        let total_bytes = (self.total_len * 16) as u64;
        let mut out = vec![C64::new(0.0, 0.0); self.total_len];
        let dl = self.ctx.download_staging(total_bytes)?;
        let chunk_cap = (dl.capacity() & !15).max(16);
        let dl_buf = dl.buffer();
        let mut offset = 0u64;
        while offset < total_bytes {
            let chunk = (total_bytes - offset).min(chunk_cap);
            self.ctx.submit(|cmd| {
                let region = [vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(0)
                    .size(chunk)];
                // SAFETY: valid buffers of sufficient size.
                unsafe {
                    self.ctx
                        .device
                        .cmd_copy_buffer(cmd, self.state.buffer, dl_buf, &region);
                }
            })?;
            let src = dl.mapped(chunk as usize)?;
            let dst_start = (offset / 16) as usize;
            let dst_count = (chunk / 16) as usize;
            // SAFETY: copying `chunk` bytes into disjoint slice of `out`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    out[dst_start..dst_start + dst_count].as_mut_ptr() as *mut u8,
                    chunk as usize,
                );
            }
            offset += chunk;
        }
        Ok(out)
    }

    /// Download all Fock probabilities `|ψ_i|²`.
    pub fn probabilities(&self) -> Result<Vec<f64>, Error> {
        Ok(self.amplitudes()?.iter().map(|z| z.norm_sqr()).collect())
    }

    /// Squared norm `⟨ψ|ψ⟩` reduced directly on the GPU (no full state download).
    pub fn norm_sqr(&self) -> Result<f64, Error> {
        self.reduce_scalar(0)
    }

    /// Cutoff truncation error `1 − ⟨ψ|ψ⟩`.
    pub fn truncation_error(&self) -> Result<f64, Error> {
        Ok((1.0 - self.norm_sqr()?).max(0.0))
    }

    /// Mean photon number `⟨n̂⟩` on `mode`, reduced directly on the GPU.
    pub fn mean_photons(&self, mode: usize) -> Result<f64, Error> {
        if mode >= self.n_modes {
            return Err(Error::InvalidArgument(format!(
                "mode {mode} out of range for {} modes",
                self.n_modes
            )));
        }
        let stride = self.cutoff.pow(mode as u32) as u32;
        self.reduce_scalar(stride)
    }

    fn reduce_scalar(&self, stride: u32) -> Result<f64, Error> {
        let total_u32 = self.total_len as u32;
        let groups = total_u32
            .div_ceil(FOCK_WORKGROUP)
            .clamp(1, REDUCTION_GROUPS);
        let out_bytes = (groups as u64) * 8;
        // Acquire the context's download staging lock before submitting so
        // concurrent `&self` reductions serialize cleanly on `self.reduce_buf`.
        let dl = self.ctx.download_staging(out_bytes)?;
        let dl_buf = dl.buffer();
        #[repr(C)]
        struct ReducePush {
            state_addr: [u32; 2],
            out_addr: [u32; 2],
            total_len: u32,
            d: u32,
            stride: u32,
            _pad: u32,
        }
        let push = ReducePush {
            state_addr: addr_uvec2(self.state.device_address()),
            out_addr: addr_uvec2(self.reduce_buf.device_address()),
            total_len: total_u32,
            d: self.cutoff as u32,
            stride,
            _pad: 0,
        };
        let push_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                &push as *const ReducePush as *const u8,
                size_of::<ReducePush>(),
            )
        };
        self.ctx.submit(|cmd| {
            self.ctx
                .cv_dispatch(cmd, CvKernel::FockReduce, push_bytes, [groups, 1, 1]);
            self.ctx.barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
            );
            let region = [vk::BufferCopy::default().size(out_bytes)];
            // SAFETY: valid buffers of at least `out_bytes`.
            unsafe {
                self.ctx
                    .device
                    .cmd_copy_buffer(cmd, self.reduce_buf.buffer, dl_buf, &region);
            }
        })?;
        Ok(sum_f64_bytes(dl.mapped(out_bytes as usize)?))
    }

    // -----------------------------------------------------------------------
    // Single-gate imperative API
    // -----------------------------------------------------------------------

    /// Rotation `R(φ)` on `mode`.
    pub fn rotation(&mut self, phi: f64, mode: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Gate {
            gate: ModeGate::Rotation { phi: phi.into() },
            mode,
        })
    }

    /// Kerr `K(κ)` on `mode`.
    pub fn kerr(&mut self, kappa: f64, mode: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Gate {
            gate: ModeGate::Kerr {
                kappa: kappa.into(),
            },
            mode,
        })
    }

    /// Displacement `D(r e^{iφ})` on `mode`.
    pub fn displace(&mut self, r: f64, phi: f64, mode: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Gate {
            gate: ModeGate::Displacement {
                r: r.into(),
                phi: phi.into(),
            },
            mode,
        })
    }

    /// Squeezing `S(r e^{iφ})` on `mode`.
    pub fn squeeze(&mut self, r: f64, phi: f64, mode: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Gate {
            gate: ModeGate::Squeezing {
                r: r.into(),
                phi: phi.into(),
            },
            mode,
        })
    }

    /// Quadratic phase `P(s)` on `mode`.
    pub fn quadratic_phase(&mut self, s: f64, mode: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Gate {
            gate: ModeGate::QuadraticPhase { s: s.into() },
            mode,
        })
    }

    /// Cubic phase `V(γ)` on `mode`.
    pub fn cubic_phase(&mut self, gamma: f64, mode: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Gate {
            gate: ModeGate::CubicPhase {
                gamma: gamma.into(),
            },
            mode,
        })
    }

    /// Beam splitter `BS(θ, φ)` on `(a, b)`.
    pub fn beam_splitter(&mut self, theta: f64, phi: f64, a: usize, b: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::TwoModeGate {
            gate: TwoModeGate::BeamSplitter {
                theta: theta.into(),
                phi: phi.into(),
            },
            modes: [a, b],
        })
    }

    /// Two-mode squeezing `S₂(r e^{iφ})` on `(a, b)`.
    pub fn two_mode_squeeze(&mut self, r: f64, phi: f64, a: usize, b: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::TwoModeGate {
            gate: TwoModeGate::TwoModeSqueezing {
                r: r.into(),
                phi: phi.into(),
            },
            modes: [a, b],
        })
    }

    /// `CX(s)` on `(a, b)`.
    pub fn cx(&mut self, s: f64, a: usize, b: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::TwoModeGate {
            gate: TwoModeGate::ControlledX { s: s.into() },
            modes: [a, b],
        })
    }

    /// `CZ(s)` on `(a, b)`.
    pub fn cz(&mut self, s: f64, a: usize, b: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::TwoModeGate {
            gate: TwoModeGate::ControlledZ { s: s.into() },
            modes: [a, b],
        })
    }

    /// Cross-Kerr `CK(κ)` on `(a, b)`.
    pub fn cross_kerr(&mut self, kappa: f64, a: usize, b: usize) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::TwoModeGate {
            gate: TwoModeGate::CrossKerr {
                kappa: kappa.into(),
            },
            modes: [a, b],
        })
    }

    /// Passive linear-optics unitary `U` on `modes`.
    pub fn apply_passive(&mut self, modes: &[usize], matrix: &[C64]) -> Result<(), Error> {
        self.apply_single_op(&ModeOp::Passive {
            modes: modes.to_vec(),
            matrix: matrix.to_vec(),
        })
    }

    fn apply_single_op(&mut self, op: &ModeOp) -> Result<(), Error> {
        self.host_pool.clear();
        self.host_prepared.clear();
        prepare_op(
            &mut self.host_pool,
            &mut self.host_prepared,
            op,
            self.n_modes,
            self.cutoff,
        )?;
        self.run_prepared()
    }

    fn ensure_gate_buffers(&mut self, needed: u64) -> Result<(), Error> {
        let min_bytes = needed.max(16);
        let needs_grow = !self
            .gate_upload
            .as_ref()
            .is_some_and(|b| b.size >= min_bytes)
            || !self
                .gate_device
                .as_ref()
                .is_some_and(|b| b.size >= min_bytes);
        if needs_grow {
            let cap = min_bytes.max(4096).next_power_of_two();
            // Drop old buffers before allocating new ones to reduce peak VRAM.
            self.gate_upload = None;
            self.gate_device = None;
            let upload = Buffer::new(
                &self.ctx,
                cap,
                vk::BufferUsageFlags::TRANSFER_SRC,
                Memory::Upload,
            )?;
            let device = Buffer::new(
                &self.ctx,
                cap,
                storage_bda_usage(vk::BufferUsageFlags::TRANSFER_DST),
                Memory::Device,
            )?;
            self.gate_upload = Some(upload);
            self.gate_device = Some(device);
        }
        Ok(())
    }

    fn run_prepared(&mut self) -> Result<(), Error> {
        if self.host_prepared.is_empty() {
            return Ok(());
        }
        let pool_len = self.host_pool.len();
        let copy_bytes = (pool_len as u64).max(16);
        self.ensure_gate_buffers(copy_bytes)?;

        let upload = self.gate_upload.as_mut().expect("gate_upload allocated");
        if pool_len > 0 {
            upload.write(&self.host_pool);
        }
        let upload_buf = upload.buffer;
        let device = self.gate_device.as_ref().expect("gate_device allocated");
        let device_buf = device.buffer;
        let gate_base = device.device_address();

        let mut cur_addr = self.state.device_address();
        let mut alt_addr = self.scratch.device_address();
        let mut swapped = false;

        let total_u32 = self.total_len as u32;
        let groups = total_u32.div_ceil(FOCK_WORKGROUP).clamp(1, MAX_GROUPS);
        let d_u32 = self.cutoff as u32;
        let dd_u32 = d_u32 * d_u32;

        self.ctx.submit(|cmd| {
            if pool_len > 0 {
                let region = [vk::BufferCopy::default().size(pool_len as u64)];
                // SAFETY: `upload_buf` and `device_buf` are valid buffers of size >= `pool_len`.
                unsafe {
                    self.ctx
                        .device
                        .cmd_copy_buffer(cmd, upload_buf, device_buf, &region);
                }
                self.ctx.barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
            }

            for (idx, g) in self.host_prepared.iter().enumerate() {
                if idx > 0 {
                    self.ctx.barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                    );
                }
                match *g {
                    PreparedGate::Diag {
                        offset_bytes,
                        stride_a,
                        stride_b,
                    } => {
                        #[repr(C)]
                        struct DiagPush {
                            state_addr: [u32; 2],
                            phase_addr: [u32; 2],
                            total_len: u32,
                            d: u32,
                            stride_a: u32,
                            stride_b: u32,
                        }
                        let push = DiagPush {
                            state_addr: addr_uvec2(cur_addr),
                            phase_addr: addr_uvec2(gate_base + offset_bytes),
                            total_len: total_u32,
                            d: d_u32,
                            stride_a,
                            stride_b,
                        };
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                &push as *const DiagPush as *const u8,
                                size_of::<DiagPush>(),
                            )
                        };
                        self.ctx
                            .cv_dispatch(cmd, CvKernel::FockDiag, bytes, [groups, 1, 1]);
                    }
                    PreparedGate::Dense1 {
                        offset_bytes,
                        stride,
                    } => {
                        #[repr(C)]
                        struct Push1 {
                            in_addr: [u32; 2],
                            out_addr: [u32; 2],
                            gate_addr: [u32; 2],
                            total_len: u32,
                            d: u32,
                            stride: u32,
                            _pad: u32,
                        }
                        let push = Push1 {
                            in_addr: addr_uvec2(cur_addr),
                            out_addr: addr_uvec2(alt_addr),
                            gate_addr: addr_uvec2(gate_base + offset_bytes),
                            total_len: total_u32,
                            d: d_u32,
                            stride,
                            _pad: 0,
                        };
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                &push as *const Push1 as *const u8,
                                size_of::<Push1>(),
                            )
                        };
                        self.ctx
                            .cv_dispatch(cmd, CvKernel::Fock1Mode, bytes, [groups, 1, 1]);
                        std::mem::swap(&mut cur_addr, &mut alt_addr);
                        swapped = !swapped;
                    }
                    PreparedGate::TwoMode {
                        gate_offset_bytes,
                        table_offset_bytes,
                        stride_a,
                        stride_b,
                        kind,
                        total_gate_elems,
                    } => {
                        let s_lo = stride_a.min(stride_b);
                        let s_hi = stride_a.max(stride_b);
                        let mid_len = s_hi / (s_lo * d_u32);
                        let n_fibers = total_u32 / dd_u32;
                        #[repr(C)]
                        struct Push2 {
                            in_addr: [u32; 2],
                            out_addr: [u32; 2],
                            gate_addr: [u32; 2],
                            offset_addr: [u32; 2],
                            total_len: u32,
                            d: u32,
                            stride_a: u32,
                            stride_b: u32,
                            s_lo: u32,
                            s_hi: u32,
                            mid_len: u32,
                            n_fibers: u32,
                            kind: u32,
                            total_gate_elems: u32,
                        }
                        let push = Push2 {
                            in_addr: addr_uvec2(cur_addr),
                            out_addr: addr_uvec2(alt_addr),
                            gate_addr: addr_uvec2(gate_base + gate_offset_bytes),
                            offset_addr: addr_uvec2(gate_base + table_offset_bytes),
                            total_len: total_u32,
                            d: d_u32,
                            stride_a,
                            stride_b,
                            s_lo,
                            s_hi,
                            mid_len,
                            n_fibers,
                            kind,
                            total_gate_elems,
                        };
                        let bytes: &[u8] = unsafe {
                            std::slice::from_raw_parts(
                                &push as *const Push2 as *const u8,
                                size_of::<Push2>(),
                            )
                        };
                        self.ctx
                            .cv_dispatch(cmd, CvKernel::Fock2Mode, bytes, [groups, 1, 1]);
                        std::mem::swap(&mut cur_addr, &mut alt_addr);
                        swapped = !swapped;
                    }
                }
            }
        })?;

        if swapped {
            std::mem::swap(&mut self.state, &mut self.scratch);
        }
        Ok(())
    }
}

fn checked_dim(cutoff: usize, n_modes: usize) -> Result<usize, Error> {
    if cutoff == 0 {
        return Err(Error::InvalidArgument("Fock cutoff must be >= 1".into()));
    }
    let dim = cutoff
        .checked_pow(n_modes as u32)
        .ok_or_else(|| Error::InvalidArgument(format!("cutoff^{n_modes} overflows usize")))?;
    if dim > u32::MAX as usize {
        return Err(Error::InvalidArgument(format!(
            "GpuFockState dimension {dim} exceeds 32-bit shader index range"
        )));
    }
    Ok(dim)
}

fn build_product_input(
    circuit: &ModeCircuit,
    cutoff: usize,
    total_len: usize,
) -> Result<Vec<C64>, Error> {
    let mut amps = vec![C64::new(0.0, 0.0); total_len];
    let mut cur_len = 1usize;
    amps[0] = C64::new(1.0, 0.0);
    for (mode, st) in circuit.inputs().iter().enumerate() {
        let local = st.fock_amplitudes(cutoff).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "mode {mode} input {st:?} is mixed; GpuFockState supports pure inputs"
            ))
        })?;
        // Expand tensor product with mode `mode` as the next-higher digit (LSB = mode 0).
        for n in (0..cutoff).rev() {
            let factor = local[n];
            let dst_off = n * cur_len;
            for i in 0..cur_len {
                amps[dst_off + i] = amps[i] * factor;
            }
        }
        cur_len *= cutoff;
    }
    Ok(amps)
}

fn push_c64_pool(pool: &mut Vec<u8>, data: &[C64]) -> u64 {
    debug_assert_eq!(pool.len() % 16, 0);
    let off = pool.len() as u64;
    pool.extend_from_slice(c64_as_bytes(data));
    off
}

fn push_u32_table(pool: &mut Vec<u8>, data: &[u32]) -> u64 {
    debug_assert_eq!(pool.len() % 16, 0);
    let off = pool.len() as u64;
    pool.extend_from_slice(u32_as_bytes(data));
    let rem = pool.len() % 16;
    if rem != 0 {
        pool.resize(pool.len() + (16 - rem), 0);
    }
    off
}

/// Pack photon-sum-conserving `(s + 1) × (s + 1)` blocks (`s = 0..2d-1`) as
/// trimmed active subblocks `[k_lo..=k_hi] × [k_lo..=k_hi]` preceded by a
/// `2d`-entry `u32` block-offset table.
fn push_sum_conserving_blocks(
    pool: &mut Vec<u8>,
    blocks: &[Vec<C64>],
    cutoff: usize,
) -> (u64, u64, u32) {
    let n_blocks = 2 * cutoff - 1;
    debug_assert_eq!(blocks.len(), n_blocks);
    let mut offsets = Vec::with_capacity(2 * cutoff);
    let mut total_elems: u32 = 0;
    for s in 0..n_blocks {
        offsets.push(total_elems);
        let k_lo = s.saturating_sub(cutoff - 1);
        let k_hi = s.min(cutoff - 1);
        let len = (k_hi - k_lo + 1) as u32;
        total_elems += len * len;
    }
    offsets.push(total_elems);
    let table_off = push_u32_table(pool, &offsets);
    let gate_off = pool.len() as u64;
    for (s, blk) in blocks.iter().enumerate() {
        let dim_s = s + 1;
        let k_lo = s.saturating_sub(cutoff - 1);
        let k_hi = s.min(cutoff - 1);
        for r in k_lo..=k_hi {
            let row_start = r * dim_s + k_lo;
            let row_end = r * dim_s + k_hi + 1;
            pool.extend_from_slice(c64_as_bytes(&blk[row_start..row_end]));
        }
    }
    (table_off, gate_off, total_elems)
}

/// Pack photon-difference-conserving blocks (`TwoModeSqueezing`) preceded by a
/// `2d`-entry `u32` block-offset table.
fn push_diff_conserving_blocks(
    pool: &mut Vec<u8>,
    blocks: &[Vec<C64>],
    cutoff: usize,
) -> (u64, u64, u32) {
    let n_blocks = 2 * cutoff - 1;
    debug_assert_eq!(blocks.len(), n_blocks);
    let mut offsets = Vec::with_capacity(2 * cutoff);
    let mut total_elems: u32 = 0;
    for blk in blocks {
        offsets.push(total_elems);
        total_elems += blk.len() as u32;
    }
    offsets.push(total_elems);
    let table_off = push_u32_table(pool, &offsets);
    let gate_off = pool.len() as u64;
    for blk in blocks {
        pool.extend_from_slice(c64_as_bytes(blk));
    }
    (table_off, gate_off, total_elems)
}

fn prepare_op(
    pool: &mut Vec<u8>,
    out: &mut Vec<PreparedGate>,
    op: &ModeOp,
    n_modes: usize,
    cutoff: usize,
) -> Result<(), Error> {
    let stride = |m: usize| -> Result<u32, Error> {
        if m >= n_modes {
            return Err(Error::InvalidArgument(format!(
                "mode {m} out of range for {n_modes} modes"
            )));
        }
        Ok(cutoff.pow(m as u32) as u32)
    };

    match op {
        ModeOp::Gate { gate, mode } => {
            let s = stride(*mode)?;
            match *gate {
                ModeGate::Rotation { phi } => {
                    let angle = phi.evaluate(&[])?;
                    if angle != 0.0 {
                        let phases: Vec<C64> = (0..cutoff)
                            .map(|n| C64::from_polar(1.0, angle * (n as f64)))
                            .collect();
                        let off = push_c64_pool(pool, &phases);
                        out.push(PreparedGate::Diag {
                            offset_bytes: off,
                            stride_a: s,
                            stride_b: 0,
                        });
                    }
                }
                ModeGate::Kerr { kappa } => {
                    let k = kappa.evaluate(&[])?;
                    if k != 0.0 {
                        let phases: Vec<C64> = (0..cutoff)
                            .map(|n| {
                                let nf = n as f64;
                                C64::from_polar(1.0, k * nf * nf)
                            })
                            .collect();
                        let off = push_c64_pool(pool, &phases);
                        out.push(PreparedGate::Diag {
                            offset_bytes: off,
                            stride_a: s,
                            stride_b: 0,
                        });
                    }
                }
                ModeGate::Displacement { r, phi } => {
                    let rv = r.evaluate(&[])?;
                    let pv = phi.evaluate(&[])?;
                    if rv != 0.0 {
                        let mat = displacement_matrix(C64::from_polar(rv, pv), cutoff);
                        let off = push_c64_pool(pool, &mat);
                        out.push(PreparedGate::Dense1 {
                            offset_bytes: off,
                            stride: s,
                        });
                    }
                }
                ModeGate::Squeezing { r, phi } => {
                    let rv = r.evaluate(&[])?;
                    let pv = phi.evaluate(&[])?;
                    if rv != 0.0 {
                        let mat = squeezing_matrix(rv, pv, cutoff);
                        let off = push_c64_pool(pool, &mat);
                        out.push(PreparedGate::Dense1 {
                            offset_bytes: off,
                            stride: s,
                        });
                    }
                }
                ModeGate::QuadraticPhase { s: sq } => {
                    let sv = sq.evaluate(&[])?;
                    if sv != 0.0 {
                        let mat = quadratic_phase_matrix(sv, cutoff);
                        let off = push_c64_pool(pool, &mat);
                        out.push(PreparedGate::Dense1 {
                            offset_bytes: off,
                            stride: s,
                        });
                    }
                }
                ModeGate::CubicPhase { gamma } => {
                    let gv = gamma.evaluate(&[])?;
                    if gv != 0.0 {
                        let mat = cubic_phase_matrix(gv, cutoff);
                        let off = push_c64_pool(pool, &mat);
                        out.push(PreparedGate::Dense1 {
                            offset_bytes: off,
                            stride: s,
                        });
                    }
                }
            }
        }
        ModeOp::TwoModeGate { gate, modes } => {
            let [a, b] = *modes;
            if a == b {
                return Err(Error::InvalidArgument(format!(
                    "mode {a} used more than once"
                )));
            }
            let sa = stride(a)?;
            let sb = stride(b)?;
            match *gate {
                TwoModeGate::BeamSplitter { theta, phi } => {
                    if cutoff > 1024 {
                        return Err(Error::InvalidArgument(format!(
                            "GpuFockState two-mode beam splitter cutoff {cutoff} exceeds shader index limit 1024"
                        )));
                    }
                    let blocks =
                        beam_splitter_blocks(theta.evaluate(&[])?, phi.evaluate(&[])?, cutoff);
                    let (table_off, gate_off, total_elems) =
                        push_sum_conserving_blocks(pool, &blocks, cutoff);
                    out.push(PreparedGate::TwoMode {
                        gate_offset_bytes: gate_off,
                        table_offset_bytes: table_off,
                        stride_a: sa,
                        stride_b: sb,
                        kind: 0,
                        total_gate_elems: total_elems,
                    });
                }
                TwoModeGate::TwoModeSqueezing { r, phi } => {
                    let rv = r.evaluate(&[])?;
                    let pv = phi.evaluate(&[])?;
                    if rv != 0.0 {
                        if cutoff > 1024 {
                            return Err(Error::InvalidArgument(format!(
                                "GpuFockState two-mode squeezing cutoff {cutoff} exceeds shader index limit 1024"
                            )));
                        }
                        let blocks = two_mode_squeezing_blocks(rv, pv, cutoff);
                        let (table_off, gate_off, total_elems) =
                            push_diff_conserving_blocks(pool, &blocks, cutoff);
                        out.push(PreparedGate::TwoMode {
                            gate_offset_bytes: gate_off,
                            table_offset_bytes: table_off,
                            stride_a: sa,
                            stride_b: sb,
                            kind: 1,
                            total_gate_elems: total_elems,
                        });
                    }
                }
                TwoModeGate::CrossKerr { kappa } => {
                    let k = kappa.evaluate(&[])?;
                    if k != 0.0 {
                        let mut phases = Vec::with_capacity(cutoff * cutoff);
                        for na in 0..cutoff {
                            for nb in 0..cutoff {
                                phases.push(C64::from_polar(1.0, k * ((na * nb) as f64)));
                            }
                        }
                        let off = push_c64_pool(pool, &phases);
                        out.push(PreparedGate::Diag {
                            offset_bytes: off,
                            stride_a: sa,
                            stride_b: sb,
                        });
                    }
                }
                TwoModeGate::ControlledX { s } => {
                    let sv = s.evaluate(&[])?;
                    if sv != 0.0 {
                        if cutoff > 255 {
                            return Err(Error::InvalidArgument(format!(
                                "GpuFockState CX cutoff {cutoff} exceeds dense 2-mode shader limit 255"
                            )));
                        }
                        let mat = build_quad_product_matrix(cutoff, sv, true);
                        let total_elems = mat.len() as u32;
                        let off = push_c64_pool(pool, &mat);
                        out.push(PreparedGate::TwoMode {
                            gate_offset_bytes: off,
                            table_offset_bytes: 0,
                            stride_a: sa,
                            stride_b: sb,
                            kind: 2,
                            total_gate_elems: total_elems,
                        });
                    }
                }
                TwoModeGate::ControlledZ { s } => {
                    let sv = s.evaluate(&[])?;
                    if sv != 0.0 {
                        if cutoff > 255 {
                            return Err(Error::InvalidArgument(format!(
                                "GpuFockState CZ cutoff {cutoff} exceeds dense 2-mode shader limit 255"
                            )));
                        }
                        let mat = build_quad_product_matrix(cutoff, sv, false);
                        let total_elems = mat.len() as u32;
                        let off = push_c64_pool(pool, &mat);
                        out.push(PreparedGate::TwoMode {
                            gate_offset_bytes: off,
                            table_offset_bytes: 0,
                            stride_a: sa,
                            stride_b: sb,
                            kind: 2,
                            total_gate_elems: total_elems,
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
            for (i, &m) in modes.iter().enumerate() {
                let _ = stride(m)?;
                if modes[..i].contains(&m) {
                    return Err(Error::InvalidArgument(format!(
                        "mode {m} used more than once"
                    )));
                }
            }
            if k == 1 {
                prepare_op(
                    pool,
                    out,
                    &ModeOp::Gate {
                        gate: ModeGate::Rotation {
                            phi: matrix[0].arg().into(),
                        },
                        mode: modes[0],
                    },
                    n_modes,
                    cutoff,
                )?;
            } else if k >= 2 {
                if cutoff > 1024 {
                    return Err(Error::InvalidArgument(format!(
                        "GpuFockState passive block cutoff {cutoff} exceeds shader index limit 1024"
                    )));
                }
                let (ops, diag_phases) = givens_decompose(matrix, k);
                for (i, &phi) in diag_phases.iter().enumerate() {
                    if phi.abs() > 1e-15 {
                        prepare_op(
                            pool,
                            out,
                            &ModeOp::Gate {
                                gate: ModeGate::Rotation { phi: phi.into() },
                                mode: modes[i],
                            },
                            n_modes,
                            cutoff,
                        )?;
                    }
                }
                for (i, j, u2) in ops.into_iter().rev() {
                    let blocks = build_two_mode_blocks(&u2, 2 * (cutoff - 1));
                    let (table_off, gate_off, total_elems) =
                        push_sum_conserving_blocks(pool, &blocks, cutoff);
                    out.push(PreparedGate::TwoMode {
                        gate_offset_bytes: gate_off,
                        table_offset_bytes: table_off,
                        stride_a: stride(modes[i])?,
                        stride_b: stride(modes[j])?,
                        kind: 0,
                        total_gate_elems: total_elems,
                    });
                }
            }
        }
        ModeOp::Channel { .. } => {
            return Err(Error::InvalidArgument(
                "GpuFockState does not support noise channels".into(),
            ));
        }
        ModeOp::Measure { .. } => {
            return Err(Error::InvalidArgument(
                "GpuFockState does not support mid-circuit measurements".into(),
            ));
        }
    }
    Ok(())
}

/// Dense `d² × d²` projected matrix for `CX(s)` (`is_cx = true`) or `CZ(s)`
/// (`is_cx = false`) computed via the cached padded quadrature eigenbasis.
fn build_quad_product_matrix(d: usize, s: f64, is_cx: bool) -> Vec<C64> {
    const I_POWS: [C64; 4] = [
        C64::new(1.0, 0.0),
        C64::new(0.0, 1.0),
        C64::new(-1.0, 0.0),
        C64::new(0.0, -1.0),
    ];

    let qe = cached_quad_eigen(d);
    let big = qe.big;
    let sign = if is_cx { -0.5 * s } else { 0.5 * s };
    let dd = d * d;
    let mut out = vec![C64::new(0.0, 0.0); dd * dd];

    // Factor: U[(ma, mb), (na, nb)] = Σ_ka vx[ma, ka] vx[na, ka] * B_ka[mb, nb]
    // where B_ka[mb, nb] = Σ_kb V_b[mb, kb] exp(i * sign * λ_ka * λ_kb) V_b[nb, kb]*.
    // Because vp[m, k] = i^m * vx[m, k], both CX and CZ share the real symmetric
    // kernel S_ka[mb, nb] = Σ_kb phases[kb] * vx[mb, kb] * vx[nb, kb], with CX
    // multiplying by i^{(mb - nb) mod 4}.
    let mut b_mat = vec![C64::new(0.0, 0.0); d * d];
    let mut phases = vec![C64::new(0.0, 0.0); big];
    for ka in 0..big {
        let la = qe.evals[ka] * sign;
        for (ph, &lb) in phases.iter_mut().zip(&qe.evals) {
            *ph = C64::from_polar(1.0, la * lb);
        }
        for mb in 0..d {
            let row_m = &qe.vx[mb * big..(mb + 1) * big];
            for nb in mb..d {
                let row_n = &qe.vx[nb * big..(nb + 1) * big];
                let mut acc = C64::new(0.0, 0.0);
                for kb in 0..big {
                    acc += phases[kb] * (row_m[kb] * row_n[kb]);
                }
                if is_cx {
                    b_mat[mb * d + nb] = I_POWS[mb.wrapping_sub(nb) & 3] * acc;
                    b_mat[nb * d + mb] = I_POWS[nb.wrapping_sub(mb) & 3] * acc;
                } else {
                    b_mat[mb * d + nb] = acc;
                    b_mat[nb * d + mb] = acc;
                }
            }
        }
        // Accumulate upper triangle `na >= ma`; symmetry in `(ma, na)` is mirrored once below.
        for ma in 0..d {
            let vma = qe.vx[ma * big + ka];
            for na in ma..d {
                let weight = vma * qe.vx[na * big + ka];
                for mb in 0..d {
                    let row = (ma * d + mb) * dd + na * d;
                    let brow = mb * d;
                    for nb in 0..d {
                        out[row + nb] += b_mat[brow + nb] * weight;
                    }
                }
            }
        }
    }
    for ma in 0..d {
        for na in (ma + 1)..d {
            for mb in 0..d {
                let src_row = (ma * d + mb) * dd + na * d;
                let dst_row = (na * d + mb) * dd + ma * d;
                for nb in 0..d {
                    out[dst_row + nb] = out[src_row + nb];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::{FockState, ModeState};
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn permanent_gpu_matches_cpu_exact() {
        let Ok(ctx) = GpuContext::new() else { return };
        if !ctx.supports_cv() {
            return;
        }
        let mut rng = StdRng::seed_from_u64(12345);
        // Exercise all compiled MAX_N variants (16, 20, 24) directly on the GPU
        // as well as the public `permanent_gpu` threshold dispatch.
        for n in [4, 8, 12, 16, 17, 18, 20, 21] {
            let mat: Vec<C64> = (0..n * n)
                .map(|_| C64::new(rng.random_range(-0.6..0.6), rng.random_range(-0.6..0.6)))
                .collect();
            let cpu = cpu_permanent(&mat, n).unwrap();
            let gpu_direct = permanent_gpu_direct(&ctx, &mat, n).unwrap();
            let diff = (cpu - gpu_direct).norm();
            let scale = cpu.norm().max(1.0);
            assert!(
                diff / scale < 1e-11,
                "direct n={n}: cpu={cpu} vs gpu={gpu_direct} (rel diff {})",
                diff / scale
            );

            let gpu_pub = permanent_gpu(&ctx, &mat, n).unwrap();
            let diff_pub = (cpu - gpu_pub).norm();
            assert!(
                diff_pub / scale < 1e-11,
                "public n={n}: cpu={cpu} vs gpu={gpu_pub} (rel diff {})",
                diff_pub / scale
            );
        }
    }

    #[test]
    fn gpu_fock_state_matches_cpu_fock_state() {
        let Ok(ctx) = GpuContext::new() else { return };
        if !ctx.supports_cv() {
            return;
        }
        let d = 10;
        let mut c = ModeCircuit::new(3);
        c.set_input(0, ModeState::Fock(1)).unwrap();
        c.set_input(1, ModeState::Coherent { r: 0.4, phi: 0.2 })
            .unwrap();
        c.squeeze(0.25, 0.3, 0)
            .displace(0.2, -0.4, 2)
            .rotation(0.5, 1)
            .kerr(0.35, 0)
            .beam_splitter(0.6, 0.2, 0, 1)
            .two_mode_squeeze(0.2, -0.3, 1, 2)
            .cross_kerr(-0.25, 0, 2)
            .cx(0.3, 2, 0)
            .cz(-0.2, 0, 1)
            .cubic_phase(0.08, 1);

        let cpu = FockState::from_circuit(&c, d).unwrap();
        let gpu = GpuFockState::from_circuit(&ctx, &c, d).unwrap();

        assert!((gpu.norm_sqr().unwrap() - cpu.norm_sqr()).abs() < 1e-11);
        for m in 0..3 {
            assert!((gpu.mean_photons(m).unwrap() - cpu.mean_photons(m).unwrap()).abs() < 1e-11);
        }
        let g_amps = gpu.amplitudes().unwrap();
        for (i, (&ga, &ca)) in g_amps.iter().zip(cpu.amplitudes()).enumerate() {
            assert!(
                (ga - ca).norm() < 1e-11,
                "amp[{i}] mismatch: gpu={ga} vs cpu={ca}"
            );
        }
    }

    #[test]
    fn gpu_fock_state_run_passive_and_shared_global_cutoffs() {
        let Ok(ctx) = GpuContext::new() else { return };
        if !ctx.supports_cv() {
            return;
        }
        // Build a 3x3 Haar-like unitary via exp(i H) / Givens-like product (DFT_3).
        let w = C64::from_polar(1.0, 2.0 * std::f64::consts::PI / 3.0);
        let inv_s3 = 1.0 / 3.0f64.sqrt();
        let dft3 = vec![
            C64::new(inv_s3, 0.0),
            C64::new(inv_s3, 0.0),
            C64::new(inv_s3, 0.0),
            C64::new(inv_s3, 0.0),
            w * inv_s3,
            w * w * inv_s3,
            C64::new(inv_s3, 0.0),
            w * w * inv_s3,
            w * inv_s3,
        ];

        // Test cutoffs spanning:
        //  d = 5  (CX/CZ, BS, S2, Passive, 1mode all in shared memory)
        //  d = 10 (BS, S2, Passive, 1mode in shared memory; CX/CZ in global VRAM)
        //  d = 14 (BS, S2, Passive, CX/CZ in global VRAM; 1mode in shared memory)
        for d in [5usize, 10, 14] {
            let mut c1 = ModeCircuit::new(3);
            c1.set_input(0, ModeState::Fock(1)).unwrap();
            c1.set_input(2, ModeState::Coherent { r: 0.3, phi: -0.5 })
                .unwrap();
            c1.displace(0.15, 0.4, 1)
                .quadratic_phase(0.25, 0)
                .beam_splitter(0.7, -0.3, 2, 1) // s_lo > 1 and a > b
                .two_mode_squeeze(0.18, 0.6, 2, 0); // s_lo == 1 and a > b

            let mut c2 = ModeCircuit::new(3);
            c2.passive(&[0, 1, 2], dft3.clone()).unwrap();
            c2.cx(0.22, 1, 2) // s_lo > 1
                .cz(-0.19, 2, 0) // s_lo == 1 and a > b
                .kerr(0.2, 2);

            // Combined circuit for CPU reference.
            let mut full = c1.clone();
            full.passive(&[0, 1, 2], dft3.clone()).unwrap();
            full.cx(0.22, 1, 2).cz(-0.19, 2, 0).kerr(0.2, 2);

            let cpu = FockState::from_circuit(&full, d).unwrap();
            let mut gpu = GpuFockState::from_circuit(&ctx, &c1, d).unwrap();
            gpu.run(&c2).unwrap();

            assert!(
                (gpu.norm_sqr().unwrap() - cpu.norm_sqr()).abs() < 1e-10,
                "d={d}: norm mismatch"
            );
            for m in 0..3 {
                assert!(
                    (gpu.mean_photons(m).unwrap() - cpu.mean_photons(m).unwrap()).abs() < 1e-10,
                    "d={d}, mode={m}: mean_photons mismatch"
                );
            }
            let g_amps = gpu.amplitudes().unwrap();
            for (i, (&ga, &ca)) in g_amps.iter().zip(cpu.amplitudes()).enumerate() {
                assert!(
                    (ga - ca).norm() < 1e-10,
                    "d={d} amp[{i}] mismatch: gpu={ga} vs cpu={ca}"
                );
            }
        }
    }

    #[test]
    fn gpu_fock_state_imperative_and_two_mode_edge_case() {
        let Ok(ctx) = GpuContext::new() else { return };
        if !ctx.supports_cv() {
            return;
        }
        // 2-mode system (n_fibers == 1) exercising imperative buffer reuse and growth.
        let d = 8;
        let mut gpu = GpuFockState::vacuum(&ctx, 2, d).unwrap();
        gpu.displace(0.35, 0.2, 0).unwrap();
        gpu.squeeze(0.25, -0.4, 1).unwrap();
        gpu.beam_splitter(0.5, 0.3, 0, 1).unwrap();
        gpu.two_mode_squeeze(0.2, 0.1, 1, 0).unwrap();
        gpu.cx(0.2, 0, 1).unwrap();
        gpu.cz(-0.15, 1, 0).unwrap();
        gpu.cross_kerr(0.3, 0, 1).unwrap();
        gpu.rotation(0.4, 0).unwrap();

        let mut c = ModeCircuit::new(2);
        c.displace(0.35, 0.2, 0)
            .squeeze(0.25, -0.4, 1)
            .beam_splitter(0.5, 0.3, 0, 1)
            .two_mode_squeeze(0.2, 0.1, 1, 0)
            .cx(0.2, 0, 1)
            .cz(-0.15, 1, 0)
            .cross_kerr(0.3, 0, 1)
            .rotation(0.4, 0);
        let cpu = FockState::from_circuit(&c, d).unwrap();

        let g_amps = gpu.amplitudes().unwrap();
        for (i, (&ga, &ca)) in g_amps.iter().zip(cpu.amplitudes()).enumerate() {
            assert!(
                (ga - ca).norm() < 1e-11,
                "2-mode amp[{i}] mismatch: gpu={ga} vs cpu={ca}"
            );
        }

        // Verify `run` mode-count validation.
        let wrong_modes = ModeCircuit::new(3);
        assert!(gpu.run(&wrong_modes).is_err());

        // Exercise the global-memory fallback (> 1024 entries) in `cv_fock_1mode`
        // and `cv_fock_diag` with cutoff d = 34 (34² = 1156 > 1024).
        let d_big = 34;
        let mut c_big = ModeCircuit::new(2);
        c_big
            .displace(0.4, 0.2, 0)
            .squeeze(0.2, -0.3, 1)
            .cross_kerr(0.15, 0, 1)
            .beam_splitter(0.5, 0.2, 0, 1);
        let cpu_big = FockState::from_circuit(&c_big, d_big).unwrap();
        let gpu_big = GpuFockState::from_circuit(&ctx, &c_big, d_big).unwrap();
        let g_big = gpu_big.amplitudes().unwrap();
        for (i, (&ga, &ca)) in g_big.iter().zip(cpu_big.amplitudes()).enumerate() {
            assert!(
                (ga - ca).norm() < 1e-11,
                "d=34 amp[{i}] mismatch: gpu={ga} vs cpu={ca}"
            );
        }
    }

    #[test]
    fn permanent_gpu_variant_28_matches_block_diagonal() {
        let Ok(ctx) = GpuContext::new() else { return };
        if !ctx.supports_cv() {
            return;
        }
        // 25x25 block-diagonal matrix of five 5x5 blocks exercises `Permanent28`.
        let mut rng = StdRng::seed_from_u64(98765);
        let n = 25;
        let mut mat = vec![C64::new(0.0, 0.0); n * n];
        let mut expected = C64::new(1.0, 0.0);
        for b in 0..5 {
            let blk: Vec<C64> = (0..25)
                .map(|_| C64::new(rng.random_range(-0.6..0.6), rng.random_range(-0.6..0.6)))
                .collect();
            expected *= cpu_permanent(&blk, 5).unwrap();
            let off = b * 5;
            for r in 0..5 {
                for c in 0..5 {
                    mat[(off + r) * n + (off + c)] = blk[r * 5 + c];
                }
            }
        }
        let got = permanent_gpu(&ctx, &mat, n).unwrap();
        let diff = (expected - got).norm();
        let scale = expected.norm().max(1.0);
        assert!(
            diff / scale < 1e-10,
            "n=25: expected={expected} vs got={got} (rel diff {})",
            diff / scale
        );
    }
}
