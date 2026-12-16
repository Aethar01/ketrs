//! GPU statevectors through Vulkan compute.
//!
//! Works on any Vulkan 1.2 GPU (NVIDIA, AMD, Apple silicon via MoltenVK, …),
//! loading the Vulkan driver (or MoltenVK on macOS) at run time. The GLSL
//! shaders in `shaders/` are compiled to SPIR-V by `build.rs` with glslc.
//!
//! A circuit is fused (fully in single precision, only runs of one-qubit
//! gates in double; see `fuse`) and planned into dispatches: runs of
//! gates touching at most ten qubits (eleven on NVIDIA) become one
//! shared-memory tile pass, everything else one dispatch per gate, with
//! every gate matrix in a single parameter buffer.
//!
//! Amplitudes can be complex `f64` (16 B), complex `f32` (8 B), real `f64`
//! (8 B), or real `f32` (4 B) via [`GpuPrecision`]. A state larger than one
//! storage buffer is split across as many buffers as needed using Vulkan 1.2's
//! buffer device addresses and 64-bit addressing in the chunked kernels, so the
//! qubit count is bounded only by GPU memory (up to the 63-bit mask limit, just
//! like the CPU statevector). Expectation values and sampling run on the GPU,
//! downloading only partial sums and the sampled blocks.

pub(crate) mod context;
mod evolve;
mod gradient;

pub use context::GpuContext;
pub(crate) use context::{Buffer, MPS_PUSH_BYTES, Memory, MpsKernel};

use crate::circuit::{Circuit, Operation};
use crate::density::NoiseModel;
use crate::error::Error;
use crate::fusion::local_matrix;
use crate::observable::{Pauli, PauliString, PauliSum};
use crate::statevector::hamiltonian::{GroupedPauliSum, Imaginary};
use crate::statevector::noise::{
    Prepared, PreparedNoise, choose, choose_index, expectation as kraus_prob,
};
use crate::statevector::shots::pack;
use crate::statevector::{RealStatevector, RealStatevector32, Statevector, Statevector32};
use crate::trajectory::{self, Trajectory};
use ash::vk;
use context::{Kernel, Push};
use num_complex::{Complex32 as C32, Complex64 as C64};
use rand::Rng;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::Arc;

/// The amplitude type of a [`GpuStatevector`], matching the four CPU dtypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPrecision {
    /// Complex `f64` amplitudes, 16 bytes each. Needs a GPU with 64-bit
    /// floats ([`GpuContext::supports_f64`]).
    Double,
    /// Complex `f32` amplitudes, 8 bytes each: half the memory, on any GPU,
    /// with errors of about `1e-6` instead of `1e-15`. Gate parameters are
    /// still computed in `f64`.
    Single,
    /// Real `f64` amplitudes, 8 bytes each: half the memory for real circuits
    /// (`H`, `X`, `Z`, `Ry`, `CX`, `CZ`, `SWAP`, `CCX`, …). Needs a GPU with
    /// 64-bit floats ([`GpuContext::supports_f64`]).
    RealDouble,
    /// Real `f32` amplitudes, 4 bytes each: a quarter of the memory of
    /// `Double`, on any GPU, for real circuits.
    RealSingle,
}

impl GpuPrecision {
    /// Whether amplitudes use 32-bit floats (`Single` or `RealSingle`).
    pub fn is_single(self) -> bool {
        matches!(self, GpuPrecision::Single | GpuPrecision::RealSingle)
    }

    /// Whether amplitudes are purely real (`RealDouble` or `RealSingle`).
    pub fn is_real(self) -> bool {
        matches!(self, GpuPrecision::RealDouble | GpuPrecision::RealSingle)
    }

    /// Whether this precision requires 64-bit float support on the GPU.
    pub fn needs_f64(self) -> bool {
        !self.is_single()
    }

    /// Bytes per amplitude.
    pub(super) fn amplitude_bytes(self) -> u64 {
        match self {
            GpuPrecision::Double => 16,
            GpuPrecision::Single | GpuPrecision::RealDouble => 8,
            GpuPrecision::RealSingle => 4,
        }
    }

    /// Bytes per scalar real value (`f64` or `f32`) and per parameter slot.
    pub(super) fn real_bytes(self) -> u64 {
        if self.is_single() { 4 } else { 8 }
    }

    /// Machine epsilon of the real type.
    fn epsilon(self) -> f64 {
        if self.is_single() {
            f32::EPSILON as f64
        } else {
            f64::EPSILON
        }
    }
}

/// Work per submission, in amplitudes touched. 2²⁸ is about four passes
/// over a 26-qubit state, tens of milliseconds, far below driver timeouts
/// (amdgpu resets a context whose submission runs for around a second).
const BATCH_UNITS: u64 = 1 << 28;

/// Amplitudes per block when sampling, as a power of two: the GPU totals
/// each block's probability, and only sampled blocks are downloaded.
const SAMPLE_BLOCK_BITS: u32 = 10;

/// A statevector held in GPU memory, with complex `f64` or `f32`
/// amplitudes (see [`GpuPrecision`]).
pub struct GpuStatevector {
    ctx: Arc<GpuContext>,
    n_qubits: usize,
    precision: GpuPrecision,
    /// The amplitudes, `2^chunk_bits` per buffer, in index order.
    chunks: Vec<Buffer>,
    chunk_bits: u32,
    /// The chunks' device addresses, for chunked kernels (binding 4, or 5
    /// as a partner); unused for a single buffer.
    addresses: Buffer,
    /// Gate parameters for the current circuit, bound at binding 1.
    params: Buffer,
    /// Partial sums from reductions, bound at binding 2.
    output: Buffer,
    set: vk::DescriptorSet,
}

impl GpuStatevector {
    /// `|0…0⟩` on `n_qubits` qubits, in double precision if the GPU has
    /// 64-bit floats and single otherwise.
    pub fn zero(ctx: &Arc<GpuContext>, n_qubits: usize) -> Result<Self, Error> {
        Self::zero_with_precision(ctx, n_qubits, default_precision(ctx))
    }

    /// `|0…0⟩` on `n_qubits` qubits with amplitudes of `precision`.
    pub fn zero_with_precision(
        ctx: &Arc<GpuContext>,
        n_qubits: usize,
        precision: GpuPrecision,
    ) -> Result<Self, Error> {
        let chunk_bits = (n_qubits as u32).min(ctx.max_chunk_bits(precision.amplitude_bytes()));
        Self::zero_with_layout(ctx, n_qubits, chunk_bits, precision)
    }

    /// `|0…0⟩` in double precision, split into buffers of `2^chunk_bits`
    /// amplitudes. For testing the multi-buffer kernels on small states.
    #[doc(hidden)]
    pub fn zero_with_chunk_bits(
        ctx: &Arc<GpuContext>,
        n_qubits: usize,
        chunk_bits: u32,
    ) -> Result<Self, Error> {
        Self::zero_with_layout(ctx, n_qubits, chunk_bits, GpuPrecision::Double)
    }

    /// `|0…0⟩` with a given buffer size and precision.
    #[doc(hidden)]
    pub fn zero_with_layout(
        ctx: &Arc<GpuContext>,
        n_qubits: usize,
        chunk_bits: u32,
        precision: GpuPrecision,
    ) -> Result<Self, Error> {
        let state = Self::allocate(ctx, n_qubits, chunk_bits, precision)?;
        state.set_basis(0)?;
        Ok(state)
    }

    /// Upload a statevector's amplitudes (length a power of two), in double
    /// precision if the GPU has 64-bit floats and single otherwise.
    pub fn from_amplitudes(ctx: &Arc<GpuContext>, amplitudes: &[C64]) -> Result<Self, Error> {
        Self::from_amplitudes_with_precision(ctx, amplitudes, default_precision(ctx))
    }

    /// Upload a statevector's amplitudes, stored with `precision`.
    /// Fails with [`Error::NotReal`] if `precision` is real and any amplitude
    /// has a non-negligible imaginary part.
    pub fn from_amplitudes_with_precision(
        ctx: &Arc<GpuContext>,
        amplitudes: &[C64],
        precision: GpuPrecision,
    ) -> Result<Self, Error> {
        if !amplitudes.len().is_power_of_two() {
            return Err(Error::InvalidLength(amplitudes.len()));
        }
        if precision.is_real() && amplitudes.iter().any(|a| a.im.abs() > 1e-12) {
            return Err(Error::NotReal(
                "amplitudes have non-zero imaginary parts; use complex precision".into(),
            ));
        }
        let n = amplitudes.len().trailing_zeros();
        let bits = n.min(ctx.max_chunk_bits(precision.amplitude_bytes()));
        let state = Self::allocate(ctx, n as usize, bits, precision)?;
        state.upload(amplitudes)?;
        Ok(state)
    }

    /// Upload real amplitudes (length a power of two), in `RealDouble` if the
    /// GPU supports 64-bit floats and `RealSingle` otherwise.
    pub fn from_real_amplitudes(ctx: &Arc<GpuContext>, amplitudes: &[f64]) -> Result<Self, Error> {
        let precision = if ctx.supports_f64() {
            GpuPrecision::RealDouble
        } else {
            GpuPrecision::RealSingle
        };
        Self::from_real_amplitudes_with_precision(ctx, amplitudes, precision)
    }

    /// Upload real amplitudes (length a power of two) with `precision`
    /// (works with both real and complex `GpuPrecision`).
    pub fn from_real_amplitudes_with_precision(
        ctx: &Arc<GpuContext>,
        amplitudes: &[f64],
        precision: GpuPrecision,
    ) -> Result<Self, Error> {
        if !amplitudes.len().is_power_of_two() {
            return Err(Error::InvalidLength(amplitudes.len()));
        }
        let n = amplitudes.len().trailing_zeros();
        let bits = n.min(ctx.max_chunk_bits(precision.amplitude_bytes()));
        let state = Self::allocate(ctx, n as usize, bits, precision)?;
        state.upload_real(amplitudes)?;
        Ok(state)
    }

    /// Run `circuit` on `|0…0⟩`.
    pub fn from_circuit(ctx: &Arc<GpuContext>, circuit: &Circuit) -> Result<Self, Error> {
        let mut state = Self::zero(ctx, circuit.n_qubits())?;
        state.run(circuit)?;
        Ok(state)
    }

    /// The amplitude type.
    pub fn precision(&self) -> GpuPrecision {
        self.precision
    }

    fn allocate(
        ctx: &Arc<GpuContext>,
        n_qubits: usize,
        chunk_bits: u32,
        precision: GpuPrecision,
    ) -> Result<Self, Error> {
        if precision.needs_f64() && !ctx.supports_f64() {
            let alt = if precision.is_real() {
                "GpuPrecision::RealSingle"
            } else {
                "GpuPrecision::Single"
            };
            return Err(Error::Gpu(format!(
                "{} has no 64-bit floats; use {alt}",
                ctx.device_name()
            )));
        }
        if n_qubits > 63 {
            return Err(Error::Gpu(format!(
                "{n_qubits} qubits exceeds 63-bit statevector addressing"
            )));
        }
        let bytes = precision.amplitude_bytes();
        let chunk_bits = chunk_bits.min(n_qubits as u32);
        let chunk_shift = n_qubits - chunk_bits as usize;
        let too_big = |why: String| {
            Error::Gpu(format!(
                "{n_qubits} qubits needs {} MiB of GPU memory; {why}",
                ((bytes as u128) << n_qubits) >> 20
            ))
        };
        let n_chunks = 1usize.checked_shl(chunk_shift as u32).ok_or_else(|| {
            too_big(format!(
                "{} holds at most {} amplitudes per buffer",
                ctx.device_name(),
                1u64 << ctx.max_chunk_bits(bytes)
            ))
        })?;
        if n_chunks > 1 && !ctx.chunks_supported() {
            return Err(too_big(format!(
                "{} can't split a state across buffers (no buffer device addresses)",
                ctx.device_name()
            )));
        }
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        if n_chunks > 1 {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let chunks = (0..n_chunks)
            .map(|_| Buffer::new(ctx, bytes << chunk_bits, usage, Memory::Device))
            .collect::<Result<Vec<_>, _>>()?;
        let mut addresses = Buffer::new(
            ctx,
            8 * n_chunks.max(1) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Memory::Upload,
        )?;
        if n_chunks > 1 {
            let words: Vec<u8> = chunks
                .iter()
                .flat_map(|c| c.device_address().to_le_bytes())
                .collect();
            addresses.write(&words);
        }
        let params = Buffer::new(
            ctx,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Memory::Upload,
        )?;
        let output = Buffer::new(
            ctx,
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Memory::Download,
        )?;
        let set = {
            let _guard = ctx.lock.lock().expect("GPU lock poisoned");
            let layouts = [ctx.descriptor_layout];
            // SAFETY: the pool is used only under the lock.
            unsafe {
                ctx.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(ctx.descriptor_pool)
                        .set_layouts(&layouts),
                )
            }
            .map_err(|e| Error::Gpu(format!("allocating descriptor set: {e}")))?[0]
        };
        let gpu = GpuStatevector {
            ctx: ctx.clone(),
            n_qubits,
            precision,
            chunks,
            chunk_bits,
            addresses,
            params,
            output,
            set,
        };
        gpu.bind_buffers();
        Ok(gpu)
    }

    /// Point the descriptor set at the state, parameters and output, with
    /// the state as its own partner.
    fn bind_buffers(&self) {
        let (state, addresses) = (buffer_info(&self.chunks[0]), buffer_info(&self.addresses));
        let (params, output) = (buffer_info(&self.params), buffer_info(&self.output));
        let writes = [
            write_set(self.set, 0, &state),
            write_set(self.set, 1, &params),
            write_set(self.set, 2, &output),
            write_set(self.set, 3, &state),
            write_set(self.set, 4, &addresses),
            write_set(self.set, 5, &addresses),
        ];
        // SAFETY: the set isn't in use: every submission is waited on.
        unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Number of qubits.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// The device this state lives on.
    pub fn context(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    fn len(&self) -> usize {
        1 << self.n_qubits
    }

    fn chunked(&self) -> bool {
        self.chunks.len() > 1
    }

    fn chunk_len(&self) -> usize {
        1 << self.chunk_bits
    }

    fn amplitude_bytes(&self) -> u64 {
        self.precision.amplitude_bytes()
    }

    fn real_bytes(&self) -> u64 {
        self.precision.real_bytes()
    }

    /// The first `n` complex values in `buffer`, in this state's format.
    fn read_values(&self, buffer: &Buffer, n: usize) -> Result<Vec<C64>, Error> {
        let bytes = self.amplitude_bytes() as usize;
        let src = buffer.mapped(n * bytes)?;
        let mut out = Vec::with_capacity(n);
        decode_values(src, &mut out.spare_capacity_mut()[..n], self.precision);
        // SAFETY: every one of the first n elements was written by decode_values.
        unsafe { out.set_len(n) };
        Ok(out)
    }

    /// The first `n` real scalars of the output buffer.
    fn read_reals(&self, n: usize) -> Result<Vec<f64>, Error> {
        let bytes = self.real_bytes() as usize;
        let src = self.output.mapped(n * bytes)?;
        let mut out = Vec::with_capacity(n);
        let dst = &mut out.spare_capacity_mut()[..n];
        if !self.precision.is_single() {
            // SAFETY: f64 has no padding, MaybeUninit<f64> has identical
            // layout, and src/dst do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    src.len(),
                );
            }
        } else {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                d.write(f32::from_ne_bytes(*s) as f64);
            }
        }
        // SAFETY: every one of the first n elements was written above.
        unsafe { out.set_len(n) };
        Ok(out)
    }

    /// The first `n` values of the output buffer (real values widened to `C64`
    /// when `precision.is_real()`).
    fn read_output(&self, n: usize) -> Result<Vec<C64>, Error> {
        self.read_values(&self.output, n)
    }

    /// Set the state to basis state `index`.
    fn set_basis(&self, index: usize) -> Result<(), Error> {
        let one_c64 = [C64::new(1.0, 0.0)];
        let one_c32 = [1.0f32.to_ne_bytes(), 0.0f32.to_ne_bytes()].concat();
        let one_f64 = 1.0f64.to_ne_bytes();
        let one_f32 = 1.0f32.to_ne_bytes();
        let one: &[u8] = match self.precision {
            GpuPrecision::Double => bytes_of(&one_c64),
            GpuPrecision::Single => &one_c32,
            GpuPrecision::RealDouble => &one_f64,
            GpuPrecision::RealSingle => &one_f32,
        };
        let (chunk, offset) = (index >> self.chunk_bits, index & (self.chunk_len() - 1));
        self.ctx.submit(|cmd| {
            // SAFETY: recording transfers into this state's buffers.
            unsafe {
                let d = &self.ctx.device;
                for c in &self.chunks {
                    d.cmd_fill_buffer(cmd, c.buffer, 0, vk::WHOLE_SIZE, 0);
                }
                self.ctx.barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                );
                d.cmd_update_buffer(
                    cmd,
                    self.chunks[chunk].buffer,
                    offset as u64 * self.amplitude_bytes(),
                    one,
                );
            }
        })
    }

    fn upload_with<T: Sync>(
        &self,
        amplitudes: &[T],
        encode: impl Fn(&[T], &mut [u8]),
    ) -> Result<(), Error> {
        let amp_bytes = self.amplitude_bytes() as usize;
        let total_bytes = amplitudes.len() as u64 * amp_bytes as u64;
        let mut staging = self.ctx.upload_staging(total_bytes)?;
        let max_amps = (staging.capacity() as usize) / amp_bytes;
        let chunk_len = self.chunk_len();
        let chunk_mask = chunk_len - 1;
        let staging_buf = staging.buffer();

        let mut offset = 0;
        while offset < amplitudes.len() {
            let count = (amplitudes.len() - offset).min(max_amps);
            encode(
                &amplitudes[offset..offset + count],
                staging.as_mut_slice(count * amp_bytes),
            );
            self.ctx.submit(|cmd| {
                let mut copied = 0;
                while copied < count {
                    let global = offset + copied;
                    let chunk_idx = global >> self.chunk_bits;
                    let in_chunk = global & chunk_mask;
                    let n = (count - copied).min(chunk_len - in_chunk);
                    let region = [vk::BufferCopy::default()
                        .src_offset((copied * amp_bytes) as u64)
                        .dst_offset((in_chunk * amp_bytes) as u64)
                        .size((n * amp_bytes) as u64)];
                    // SAFETY: staging and destination chunk cover the copied range.
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(
                            cmd,
                            staging_buf,
                            self.chunks[chunk_idx].buffer,
                            &region,
                        );
                    }
                    copied += n;
                }
            })?;
            offset += count;
        }
        Ok(())
    }

    fn upload(&self, amplitudes: &[C64]) -> Result<(), Error> {
        let precision = self.precision;
        self.upload_with(amplitudes, |src, dst| encode_into(src, dst, precision))
    }

    fn upload_real(&self, amplitudes: &[f64]) -> Result<(), Error> {
        let precision = self.precision;
        self.upload_with(amplitudes, |src, dst| encode_real_into(src, dst, precision))
    }

    /// Copy `(index, count)` ranges of amplitudes back to the CPU, each
    /// within one chunk, concatenated, using `decode`.
    fn download_ranges_with<T>(
        &self,
        ranges: &[(usize, usize)],
        decode: impl Fn(&[u8], &mut [MaybeUninit<T>]),
    ) -> Result<Vec<T>, Error> {
        let total: usize = ranges.iter().map(|&(_, n)| n).sum();
        if total == 0 {
            return Ok(Vec::new());
        }
        let amp_bytes = self.amplitude_bytes() as usize;
        let staging = self.ctx.download_staging((total * amp_bytes) as u64)?;
        let max_amps = (staging.capacity() as usize) / amp_bytes;
        let chunk_mask = self.chunk_len() - 1;
        let staging_buf = staging.buffer();

        let mut out = Vec::with_capacity(total);
        let mut written = 0usize;
        let mut range_idx = 0usize;
        let mut range_off = 0usize;
        let mut copies: Vec<(usize, usize, usize, usize)> = Vec::new();
        while range_idx < ranges.len() {
            copies.clear();
            let mut batch_amps = 0usize;
            while range_idx < ranges.len() && batch_amps < max_amps {
                let (base, count) = ranges[range_idx];
                if count == 0 {
                    range_idx += 1;
                    continue;
                }
                let rem = count - range_off;
                let take = rem.min(max_amps - batch_amps);
                let index = base + range_off;
                copies.push((
                    index >> self.chunk_bits,
                    index & chunk_mask,
                    batch_amps,
                    take,
                ));
                batch_amps += take;
                range_off += take;
                if range_off == count {
                    range_idx += 1;
                    range_off = 0;
                }
            }
            if copies.is_empty() {
                continue;
            }
            self.ctx.submit(|cmd| {
                for &(chunk_idx, in_chunk, dst_amp, count) in &copies {
                    let region = [vk::BufferCopy::default()
                        .src_offset((in_chunk * amp_bytes) as u64)
                        .dst_offset((dst_amp * amp_bytes) as u64)
                        .size((count * amp_bytes) as u64)];
                    // SAFETY: ranges lie within their chunk and the staging buffer.
                    unsafe {
                        self.ctx.device.cmd_copy_buffer(
                            cmd,
                            self.chunks[chunk_idx].buffer,
                            staging_buf,
                            &region,
                        );
                    }
                }
            })?;
            let src = staging.mapped(batch_amps * amp_bytes)?;
            decode(
                src,
                &mut out.spare_capacity_mut()[written..written + batch_amps],
            );
            written += batch_amps;
        }
        // SAFETY: every one of the first `total` elements was written above.
        unsafe { out.set_len(total) };
        Ok(out)
    }

    fn download_ranges(&self, ranges: &[(usize, usize)]) -> Result<Vec<C64>, Error> {
        let precision = self.precision;
        self.download_ranges_with(ranges, |src, dst| decode_values(src, dst, precision))
    }

    fn all_chunk_ranges(&self) -> Vec<(usize, usize)> {
        (0..self.chunks.len())
            .map(|c| (c << self.chunk_bits, self.chunk_len()))
            .collect()
    }

    /// Download the amplitudes as `Complex64` (real states have zero imaginary parts).
    pub fn amplitudes(&self) -> Result<Vec<C64>, Error> {
        self.download_ranges(&self.all_chunk_ranges())
    }

    /// Download the amplitudes as `Complex32` (for `Single` states).
    pub fn amplitudes_c32(&self) -> Result<Vec<C32>, Error> {
        let precision = self.precision;
        self.download_ranges_with(&self.all_chunk_ranges(), |src, dst| {
            decode_c32(src, dst, precision)
        })
    }

    /// Download real amplitudes as `f64` (fails with [`Error::NotReal`] on complex states).
    pub fn amplitudes_real(&self) -> Result<Vec<f64>, Error> {
        if !self.precision.is_real() {
            return Err(Error::NotReal(
                "amplitudes_real requires a real GpuStatevector".into(),
            ));
        }
        let precision = self.precision;
        self.download_ranges_with(&self.all_chunk_ranges(), |src, dst| {
            decode_real_f64(src, dst, precision)
        })
    }

    /// Download real amplitudes as `f32` (fails with [`Error::NotReal`] on complex states).
    pub fn amplitudes_f32(&self) -> Result<Vec<f32>, Error> {
        if !self.precision.is_real() {
            return Err(Error::NotReal(
                "amplitudes_f32 requires a real GpuStatevector".into(),
            ));
        }
        let precision = self.precision;
        self.download_ranges_with(&self.all_chunk_ranges(), |src, dst| {
            decode_real_f32(src, dst, precision)
        })
    }

    /// Download into a CPU [`Statevector`] (`Complex64`).
    pub fn to_statevector(&self) -> Result<Statevector, Error> {
        Statevector::from_amplitudes(self.amplitudes()?)
    }

    /// Download into a CPU [`Statevector32`] (`Complex32`).
    pub fn to_statevector32(&self) -> Result<Statevector32, Error> {
        Statevector32::from_amplitudes(self.amplitudes_c32()?)
    }

    /// Download into a CPU [`RealStatevector`] (`f64`).
    pub fn to_real_statevector(&self) -> Result<RealStatevector, Error> {
        RealStatevector::from_amplitudes(self.amplitudes_real()?)
    }

    /// Download into a CPU [`RealStatevector32`] (`f32`).
    pub fn to_real_statevector32(&self) -> Result<RealStatevector32, Error> {
        RealStatevector32::from_amplitudes(self.amplitudes_f32()?)
    }

    /// `⟨ψ|H|ψ⟩` for a Hermitian `observable`, computed on the GPU, assuming
    /// `ψ` is normalised. Terms sharing an X-mask take one pass between them;
    /// only per-workgroup partial sums are downloaded.
    pub fn expectation(&mut self, observable: &PauliSum) -> Result<f64, Error> {
        // Each group as (x mask, [(z mask, coefficient)]); Z-type terms have x = 0.
        let mut groups: Vec<(u64, Vec<(u64, C64)>)> = Vec::new();
        if self.precision.is_real() {
            // Odd-Y Hermitian Pauli strings have zero expectation on real states.
            let grouped = GroupedPauliSum::<f64>::new(observable, self.n_qubits, Imaginary::Skip)?;
            if !grouped.diagonal.is_empty() {
                let terms = grouped
                    .diagonal
                    .iter()
                    .map(|&(z, c)| (z as u64, C64::new(c, 0.0)))
                    .collect();
                groups.push((0, terms));
            }
            for g in &grouped.groups {
                groups.push((
                    g.x as u64,
                    g.terms
                        .iter()
                        .map(|&(z, c)| (z as u64, C64::new(c, 0.0)))
                        .collect(),
                ));
            }
        } else {
            let grouped =
                GroupedPauliSum::<C64>::new(observable, self.n_qubits, Imaginary::Reject)?;
            if !grouped.diagonal.is_empty() {
                let terms = grouped
                    .diagonal
                    .iter()
                    .map(|&(z, c)| (z as u64, C64::new(c, 0.0)))
                    .collect();
                groups.push((0, terms));
            }
            for g in &grouped.groups {
                groups.push((
                    g.x as u64,
                    g.terms.iter().map(|&(z, c)| (z as u64, c)).collect(),
                ));
            }
        }
        let sum = self.reduce(&groups)?;
        Ok(sum)
    }

    /// `⟨ψ|ψ⟩`, computed on the GPU.
    pub fn norm_sqr(&mut self) -> Result<f64, Error> {
        self.reduce(&[(0, vec![(0, C64::new(1.0, 0.0))])])
    }

    /// `Re Σ_groups Σ_j conj(ψ_j) c(j ⊕ x) ψ_{j⊕x}` on the GPU for a Hermitian
    /// observable. Diagonal (`x == 0`) groups use a real-only path; off-diagonal
    /// (`x != 0`) groups halve the loop over `amps / 2` pairs.
    fn reduce(&mut self, groups: &[(u64, Vec<(u64, C64)>)]) -> Result<f64, Error> {
        let amps = self.len() as u64;
        let mut params = ParamBuf::new(self.precision);
        let mut dispatches = Vec::with_capacity(groups.len());
        let mut total_partials = 0usize;
        for (x, terms) in groups {
            if terms.is_empty() {
                continue;
            }
            let offset = params.len() as u32;
            let units = if *x == 0 {
                for &(z, c) in terms {
                    params.push_u64(z);
                    params.push_real(c.re);
                }
                amps
            } else {
                for &(z, c) in terms {
                    params.push_u64(z);
                    params.push_amp(c);
                }
                amps / 2
            };
            let n_groups = Kernel::Expect.groups(units) as usize;
            dispatches.push((
                Kernel::Expect,
                Push {
                    a: *x,
                    b: terms.len() as u64,
                    c: total_partials as u64,
                    units,
                    offset,
                    ..Push::default()
                },
            ));
            total_partials += n_groups;
        }
        if dispatches.is_empty() {
            return Ok(0.0);
        }
        let real_bytes = self.real_bytes() as usize;
        self.ensure_buffers(&params, total_partials * real_bytes)?;
        let per_batch = (BATCH_UNITS / amps.max(1)).max(1) as usize;
        for batch in dispatches.chunks(per_batch) {
            self.submit_dispatches(batch)?;
        }
        let partials = self.read_reals(total_partials)?;
        Ok(partials.iter().sum())
    }

    /// `⟨ψ|Hᵢ|ψ⟩` for every Hermitian observable in `observables` on the GPU.
    pub fn expectations(&mut self, observables: &[PauliSum]) -> Result<Vec<f64>, Error> {
        observables
            .iter()
            .map(|obs| self.expectation(obs))
            .collect()
    }

    /// Probability that measuring `qubit` gives 1, computed on the GPU.
    pub fn probability_one(&mut self, qubit: usize) -> Result<f64, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        Ok(one / total)
    }

    /// Measure `qubit`, collapsing the state on the GPU. Returns the
    /// outcome.
    pub fn measure(&mut self, qubit: usize, rng: &mut impl Rng) -> Result<bool, Error> {
        let (one, total) = self.qubit_weights(qubit)?;
        let outcome = rng.random::<f64>() * total < one;
        self.project(qubit, outcome, one, total)?;
        Ok(outcome)
    }

    /// Project `qubit` onto `outcome`, given its weights `(one, total)`.
    fn project(&mut self, qubit: usize, outcome: bool, one: f64, total: f64) -> Result<(), Error> {
        let weight = if outcome { one } else { total - one };
        let (keep, drop) = (C64::new(1.0 / weight.sqrt(), 0.0), C64::new(0.0, 0.0));
        let (plus, minus) = if outcome { (drop, keep) } else { (keep, drop) };
        self.run_ops(&[GpuOp::Phase {
            z: 1u64 << qubit,
            plus,
            minus,
        }])
    }

    /// `(weight with qubit = 1, total weight)`, computed in a single reduction pass.
    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        if qubit >= self.n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit,
                n_qubits: self.n_qubits,
            });
        }
        let units = self.len() as u64;
        let groups = Kernel::Expect.groups(units) as usize;
        self.ensure_buffer_capacities(0, 2 * groups * self.real_bytes() as usize)?;
        self.submit_dispatches(&[(
            Kernel::Expect,
            Push {
                a: 1u64 << qubit,
                b: 0,
                c: 0,
                units,
                offset: 0,
                ..Push::default()
            },
        )])?;
        let partials = self.read_reals(2 * groups)?;
        let (mut total, mut one) = (0.0, 0.0);
        for pair in partials.as_chunks::<2>().0 {
            total += pair[0];
            one += pair[1];
        }
        Ok((one.max(0.0), total))
    }

    /// Run `circuit`, including measurements, resets and classical
    /// control, following one random history on the GPU. Returns the
    /// classical bits.
    pub fn run_trajectory(
        &mut self,
        circuit: &Circuit,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        trajectory::run_trajectory(self, circuit, rng)
    }

    /// Run `circuit` from this state `shots` times and count the final
    /// classical bits (bit 0 least significant); see
    /// [`DenseState::sample_circuit`](crate::DenseState::sample_circuit).
    /// Each shot after the first measurement copies the state on the GPU.
    pub fn sample_circuit(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<u64, usize>, Error> {
        trajectory::sample_circuit(self, circuit, shots, rng)
    }

    /// As [`sample_circuit`](Self::sample_circuit), returning bitstring keys
    /// (bit 0 rightmost) for any number of classical bits.
    pub fn sample_circuit_counts(
        &self,
        circuit: &Circuit,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        trajectory::sample_circuit_counts(self, circuit, shots, rng)
    }

    /// Run `circuit` (which may measure, reset, and branch) following one
    /// noisy trajectory on the GPU with `noise` after every gate and on every
    /// measurement's readout. Returns the classical bits.
    pub fn run_noisy_trajectory(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
        rng: &mut impl Rng,
    ) -> Result<Vec<bool>, Error> {
        circuit.check_qubit_only("GpuStatevector")?;
        noise.check()?;
        let mut noisy = NoisyGpu {
            state: self.try_clone()?,
            noise: PreparedNoise::new(noise),
        };
        let res = trajectory::run_trajectory(&mut noisy, circuit, rng)?;
        self.copy_from_gpu(&noisy.state)?;
        Ok(res)
    }

    /// Run `circuit` from this state `shots` times with `noise` on the GPU,
    /// counting final classical bit outcomes (`n_clbits <= 64`).
    pub fn sample_noisy(
        &self,
        circuit: &Circuit,
        noise: &NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<u64, usize>, Error> {
        circuit.check_qubit_only("GpuStatevector")?;
        noise.check()?;
        let noisy = NoisyGpu {
            state: self.try_clone()?,
            noise: PreparedNoise::new(noise),
        };
        trajectory::sample_circuit(&noisy, circuit, shots, rng)
    }

    /// As [`sample_noisy`](Self::sample_noisy), returning bitstring keys
    /// (bit 0 rightmost) for any number of classical bits.
    pub fn sample_noisy_counts(
        &self,
        circuit: &Circuit,
        noise: &NoiseModel,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<String, usize>, Error> {
        circuit.check_qubit_only("GpuStatevector")?;
        noise.check()?;
        let noisy = NoisyGpu {
            state: self.try_clone()?,
            noise: PreparedNoise::new(noise),
        };
        trajectory::sample_circuit_counts(&noisy, circuit, shots, rng)
    }

    /// Overwrite this state's GPU buffers with `source`'s (same layout).
    fn copy_from_gpu(&mut self, source: &Self) -> Result<(), Error> {
        let size = self.amplitude_bytes() << self.chunk_bits;
        self.ctx.submit(|cmd| {
            for (from, to) in source.chunks.iter().zip(&self.chunks) {
                let region = [vk::BufferCopy::default().size(size)];
                // SAFETY: both chunks hold `size` bytes.
                unsafe {
                    self.ctx
                        .device
                        .cmd_copy_buffer(cmd, from.buffer, to.buffer, &region)
                };
            }
        })
    }

    /// Reduced density matrix of 1 or 2 qubits computed on the GPU via Pauli
    /// expectations (no full-state download).
    fn reduced_density_matrix(&mut self, qubits: &[usize]) -> Result<Vec<C64>, Error> {
        fn pauli_entry(p: Pauli, r: usize, c: usize) -> C64 {
            match p {
                Pauli::I => C64::new(if r == c { 1.0 } else { 0.0 }, 0.0),
                Pauli::X => C64::new(if r != c { 1.0 } else { 0.0 }, 0.0),
                Pauli::Y => match (r, c) {
                    (0, 1) => C64::new(0.0, -1.0),
                    (1, 0) => C64::new(0.0, 1.0),
                    _ => C64::new(0.0, 0.0),
                },
                Pauli::Z => match (r, c) {
                    (0, 0) => C64::new(1.0, 0.0),
                    (1, 1) => C64::new(-1.0, 0.0),
                    _ => C64::new(0.0, 0.0),
                },
            }
        }
        let exp_pauli = |state: &mut Self, ops: &[(usize, Pauli)]| -> Result<f64, Error> {
            let ps = PauliString::new(ops.iter().copied())?;
            let mut sum = PauliSum::new();
            sum.add(1.0, ps);
            state.expectation(&sum)
        };
        match *qubits {
            [q] => {
                let ex = exp_pauli(self, &[(q, Pauli::X)])?;
                let ey = exp_pauli(self, &[(q, Pauli::Y)])?;
                let ez = exp_pauli(self, &[(q, Pauli::Z)])?;
                Ok(vec![
                    C64::new(0.5 * (1.0 + ez), 0.0),
                    C64::new(0.5 * ex, -0.5 * ey),
                    C64::new(0.5 * ex, 0.5 * ey),
                    C64::new(0.5 * (1.0 - ez), 0.0),
                ])
            }
            [q0, q1] => {
                let all = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
                let mut rho = vec![C64::new(0.0, 0.0); 16];
                for p0 in all {
                    for p1 in all {
                        let e = if p0 == Pauli::I && p1 == Pauli::I {
                            1.0
                        } else {
                            exp_pauli(self, &[(q0, p0), (q1, p1)])?
                        };
                        for r in 0..4 {
                            let (r0, r1) = (r & 1, r >> 1);
                            for c in 0..4 {
                                let (c0, c1) = (c & 1, c >> 1);
                                rho[r * 4 + c] +=
                                    0.25 * e * pauli_entry(p0, r0, c0) * pauli_entry(p1, r1, c1);
                            }
                        }
                    }
                }
                Ok(rho)
            }
            _ => Err(Error::InvalidArgument(format!(
                "GpuStatevector noisy trajectories support 1- and 2-qubit Kraus channels, got {} qubits",
                qubits.len()
            ))),
        }
    }

    /// Draw `shots` basis-state indices from the Born distribution on the
    /// GPU, without changing the state. The GPU totals the probability of
    /// each block of amplitudes; only the blocks that are sampled come back.
    pub fn sample(&mut self, shots: usize, rng: &mut impl Rng) -> Result<Vec<usize>, Error> {
        // Keep block count <= 2^20 even at >30 qubits so the totals buffer stays compact.
        let block_bits = SAMPLE_BLOCK_BITS
            .max(self.n_qubits.saturating_sub(20) as u32)
            .min(self.n_qubits as u32);
        let blocks = self.len() >> block_bits;
        self.ensure_buffer_capacities(0, blocks * self.real_bytes() as usize)?;
        self.submit_dispatches(&[(
            Kernel::Probs,
            Push {
                c: block_bits as u64,
                units: blocks as u64,
                ..Push::default()
            },
        )])?;
        let totals = self.read_reals(blocks)?;
        let cumulative: Vec<f64> = totals
            .iter()
            .scan(0.0, |acc, &t| {
                *acc += t;
                Some(*acc)
            })
            .collect();
        let total = cumulative[blocks - 1];

        // Pick a block and a target weight within it for each shot.
        let picks: Vec<(usize, f64)> = (0..shots)
            .map(|_| {
                let r = rng.random::<f64>() * total;
                let b = cumulative.partition_point(|&c| c <= r).min(blocks - 1);
                let before = if b == 0 { 0.0 } else { cumulative[b - 1] };
                (b, r - before)
            })
            .collect();
        let mut needed: Vec<usize> = picks.iter().map(|&(b, _)| b).collect();
        needed.sort_unstable();
        needed.dedup();
        let size = 1usize << block_bits;
        let ranges: Vec<_> = needed.iter().map(|&b| (b << block_bits, size)).collect();
        let amps = self.download_ranges(&ranges)?;
        Ok(picks
            .into_iter()
            .map(|(b, mut r)| {
                let slot = needed.binary_search(&b).expect("downloaded block");
                let block = &amps[slot * size..(slot + 1) * size];
                let mut i = 0;
                while i + 1 < size {
                    r -= block[i].norm_sqr();
                    if r < 0.0 {
                        break;
                    }
                    i += 1;
                }
                (b << block_bits) + i
            })
            .collect())
    }

    /// As [`sample`](Self::sample), tallied by basis state.
    pub fn sample_counts(
        &mut self,
        shots: usize,
        rng: &mut impl Rng,
    ) -> Result<BTreeMap<usize, usize>, Error> {
        let mut counts = BTreeMap::new();
        for j in self.sample(shots, rng)? {
            *counts.entry(j).or_insert(0) += 1;
        }
        Ok(counts)
    }

    /// Ensure `params` and `output` hold at least `param_bytes` and
    /// `output_bytes`, growing and rebinding if needed.
    fn ensure_buffer_capacities(
        &mut self,
        param_bytes: usize,
        output_bytes: usize,
    ) -> Result<(), Error> {
        let mut rebind = false;
        if param_bytes as u64 > self.params.size {
            self.params = Buffer::new(
                &self.ctx,
                (param_bytes as u64).next_power_of_two(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                Memory::Upload,
            )?;
            rebind = true;
        }
        if output_bytes as u64 > self.output.size {
            self.output = Buffer::new(
                &self.ctx,
                (output_bytes as u64).next_power_of_two(),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                Memory::Download,
            )?;
            rebind = true;
        }
        if rebind {
            self.bind_buffers();
        }
        Ok(())
    }

    /// Upload `params` and make sure the output buffer holds `output_bytes`,
    /// growing either buffer if needed.
    fn ensure_buffers(&mut self, params: &ParamBuf, output_bytes: usize) -> Result<(), Error> {
        let bytes = params.as_bytes();
        self.ensure_buffer_capacities(bytes.len(), output_bytes)?;
        if !bytes.is_empty() {
            self.params.write(bytes);
        }
        Ok(())
    }

    /// Apply every operation in `circuit`, which must have the same width
    /// and no unbound parameters.
    pub fn run(&mut self, circuit: &Circuit) -> Result<(), Error> {
        circuit.check_qubit_only("GpuStatevector")?;
        circuit.check_unitary()?;
        if circuit.n_qubits() != self.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits,
                found: circuit.n_qubits(),
            });
        }
        if circuit.n_parameters() > 0 {
            return Err(Error::InvalidArgument(format!(
                "circuit has {} unbound parameters; call bind first",
                circuit.n_parameters()
            )));
        }
        if circuit.has_repeats() {
            if self.precision.is_real() {
                // Validate realness up front so a later non-real op cannot
                // leave the state partially mutated.
                check_real_circuit(circuit)?;
            }
            let mut flat = Circuit::new(self.n_qubits);
            for op in circuit.ops() {
                match op {
                    Operation::Repeat { body, count } => {
                        if !flat.is_empty() {
                            self.run(&flat)?;
                            flat = Circuit::new(self.n_qubits);
                        }
                        if *count == 0 {
                            continue;
                        }
                        if !body.has_repeats() {
                            body.check_qubit_only("GpuStatevector")?;
                            body.check_unitary()?;
                            if body.n_qubits() != self.n_qubits {
                                return Err(Error::QubitCountMismatch {
                                    expected: self.n_qubits,
                                    found: body.n_qubits(),
                                });
                            }
                            if body.n_parameters() > 0 {
                                return Err(Error::InvalidArgument(format!(
                                    "circuit has {} unbound parameters; call bind first",
                                    body.n_parameters()
                                )));
                            }
                            let relabeled = relabel_swaps(body);
                            let mut ops: Vec<GpuOp> =
                                GpuOp::plan(&fuse(&relabeled, self.precision));
                            if body.global_phase() != 0.0 {
                                fold_global_phase(&mut ops, body.global_phase());
                            }
                            for _ in 0..*count {
                                self.run_ops(&ops)?;
                            }
                        } else {
                            for _ in 0..*count {
                                self.run(body)?;
                            }
                        }
                    }
                    _ => {
                        flat.push(op.clone())?;
                    }
                }
            }
            if !flat.is_empty() {
                self.run(&flat)?;
            }
            if circuit.global_phase() != 0.0 {
                let mut phase_ops = Vec::new();
                fold_global_phase(&mut phase_ops, circuit.global_phase());
                self.run_ops(&phase_ops)?;
            }
            return Ok(());
        }
        let relabeled = relabel_swaps(circuit);
        let mut ops: Vec<GpuOp> = GpuOp::plan(&fuse(&relabeled, self.precision));
        if circuit.global_phase() != 0.0 {
            fold_global_phase(&mut ops, circuit.global_phase());
        }
        if self.precision.is_real() {
            check_real_ops(&ops)?;
        }
        self.run_ops(&ops)
    }

    /// Plan and run `ops`.
    fn run_ops(&mut self, ops: &[GpuOp]) -> Result<(), Error> {
        if self.precision.is_real() {
            check_real_ops(ops)?;
        }
        let plan = Plan::new(
            ops,
            self.n_qubits,
            self.ctx.tile_bits(self.precision),
            self.precision,
        );
        if plan.dispatches.is_empty() {
            return Ok(());
        }
        self.ensure_buffers(&plan.params, 0)?;

        // Submit in batches of bounded work: drivers reset a GPU whose
        // submission runs for seconds (seen at 27 qubits on amdgpu).
        let mut start = 0;
        while start < plan.dispatches.len() {
            let mut work = 0u64;
            let mut end = start;
            while end < plan.dispatches.len() && (end == start || work < BATCH_UNITS) {
                work += plan.costs[end];
                end += 1;
            }
            self.submit_dispatches(&plan.dispatches[start..end])?;
            start = end;
        }
        Ok(())
    }

    /// Record and run `dispatches`, in the chunked variants if the state
    /// spans several buffers.
    fn submit_dispatches(&self, dispatches: &[(Kernel, Push)]) -> Result<(), Error> {
        let with_set: Vec<_> = dispatches
            .iter()
            .map(|&(kernel, push)| (self.set, kernel, push))
            .collect();
        self.submit_with_sets(&with_set)
    }

    /// As [`submit_dispatches`](Self::submit_dispatches), each dispatch with
    /// its own descriptor set (for states of this size and chunking).
    fn submit_with_sets(
        &self,
        dispatches: &[(vk::DescriptorSet, Kernel, Push)],
    ) -> Result<(), Error> {
        let ctx = &self.ctx;
        let chunked = self.chunked();
        let single = self.precision.is_single();
        let real = self.precision.is_real();
        ctx.submit(|cmd| {
            let d = &ctx.device;
            // SAFETY: recording dispatches against live descriptor sets.
            unsafe {
                let mut bound_set = None;
                let mut bound = None;
                for (idx, &(set, kernel, push)) in dispatches.iter().enumerate() {
                    if bound_set != Some(set) {
                        d.cmd_bind_descriptor_sets(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            ctx.pipeline_layout,
                            0,
                            &[set],
                            &[],
                        );
                        bound_set = Some(set);
                    }
                    if bound != Some(kernel) {
                        d.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            ctx.pipeline(kernel, chunked, single, real),
                        );
                        bound = Some(kernel);
                    }
                    let push = Push {
                        chunk_bits: self.chunk_bits,
                        n_qubits: self.n_qubits as u32,
                        ..push
                    };
                    ctx.push_constants(cmd, &push);
                    d.cmd_dispatch(cmd, kernel.dispatch_groups(&push), 1, 1);
                    if let Some(&(_, next_kernel, _)) = dispatches.get(idx + 1) {
                        // Independent read-only reductions write disjoint output
                        // regions and do not need a barrier between each other.
                        let disjoint_reduction = matches!(
                            (kernel, next_kernel),
                            (Kernel::Expect, Kernel::Expect) | (Kernel::Overlap, Kernel::Overlap)
                        );
                        if !disjoint_reduction {
                            ctx.barrier(
                                cmd,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                                vk::PipelineStageFlags::COMPUTE_SHADER,
                            );
                        }
                    }
                }
            }
        })
    }
}

impl Trajectory for GpuStatevector {
    fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.run(gates)
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        GpuStatevector::qubit_weights(self, qubit)
    }

    fn collapse(
        &mut self,
        qubit: usize,
        outcome: bool,
        (one, total): (f64, f64),
    ) -> Result<(), Error> {
        self.project(qubit, outcome, one, total)
    }

    fn duplicate(&self) -> Result<Self, Error> {
        self.try_clone()
    }

    fn copy_from(&mut self, source: &Self) -> Result<(), Error> {
        self.copy_from_gpu(source)
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        Ok(self
            .sample(shots, rng)?
            .into_iter()
            .map(|index| pack(qubits, |q| index >> q & 1 == 1))
            .collect())
    }
}

/// A GPU statevector following noisy quantum trajectories.
struct NoisyGpu<'a> {
    state: GpuStatevector,
    noise: PreparedNoise<'a>,
}

impl Trajectory for NoisyGpu<'_> {
    const DETERMINISTIC: bool = false;

    fn n_qubits(&self) -> usize {
        self.state.n_qubits
    }

    fn state_bytes(&self) -> usize {
        // Keep noisy GPU shots sequential so one GPU buffer is reused via fast
        // device-to-device copies without multiplying VRAM usage across threads.
        usize::MAX
    }

    fn run_gates(&mut self, gates: &Circuit) -> Result<(), Error> {
        self.state.run(gates)
    }

    fn run_gates_in<R: Rng>(&mut self, gates: &Circuit, rng: &mut R) -> Result<(), Error> {
        let mut batch: Vec<GpuOp> = Vec::new();
        for op in gates.ops() {
            if let Operation::Repeat { body, count } = op {
                if !batch.is_empty() {
                    self.state.run_ops(&std::mem::take(&mut batch))?;
                }
                for _ in 0..*count {
                    self.run_gates_in(body, rng)?;
                }
                continue;
            }
            match op {
                Operation::ControlledSwap { controls, a, b } => {
                    for part in Operation::controlled_swap_parts(controls, *a, *b) {
                        batch.push(GpuOp::new(&part));
                    }
                }
                _ => batch.push(GpuOp::new(op)),
            }
            for (channel, qubits) in self.noise.model.channels_after(op) {
                match self.noise.prepared(channel) {
                    Prepared::Mixture(terms) => {
                        if let Some(u) = choose(terms, |(p, _)| *p, rng).1.as_ref() {
                            match *qubits.as_slice() {
                                [q] => batch.push(GpuOp::Pair {
                                    target: q as u32,
                                    control: 0,
                                    m: [u[0], u[1], u[2], u[3]],
                                }),
                                [q0, q1] => batch.push(GpuOp::Quad {
                                    q0: q0 as u32,
                                    q1: q1 as u32,
                                    m: u.as_slice().try_into().expect("4x4 matrix"),
                                }),
                                _ => {
                                    return Err(Error::InvalidArgument(format!(
                                        "unsupported {}-qubit noise channel",
                                        qubits.len()
                                    )));
                                }
                            }
                        }
                    }
                    Prepared::Kraus(kraus) => {
                        if !batch.is_empty() {
                            self.state.run_ops(&std::mem::take(&mut batch))?;
                        }
                        let rho = self.state.reduced_density_matrix(&qubits)?;
                        let probs: Vec<f64> = kraus.iter().map(|k| kraus_prob(k, &rho)).collect();
                        let i = choose_index(&probs, rng);
                        let inv = 1.0 / probs[i].sqrt();
                        let scaled: Vec<C64> = kraus[i].iter().map(|&x| x * inv).collect();
                        match *qubits.as_slice() {
                            [q] => batch.push(GpuOp::Pair {
                                target: q as u32,
                                control: 0,
                                m: [scaled[0], scaled[1], scaled[2], scaled[3]],
                            }),
                            [q0, q1] => batch.push(GpuOp::Quad {
                                q0: q0 as u32,
                                q1: q1 as u32,
                                m: scaled.as_slice().try_into().expect("4x4 matrix"),
                            }),
                            _ => {
                                return Err(Error::InvalidArgument(format!(
                                    "unsupported {}-qubit noise channel",
                                    qubits.len()
                                )));
                            }
                        }
                    }
                }
            }
        }
        if gates.global_phase() != 0.0 {
            fold_global_phase(&mut batch, gates.global_phase());
        }
        if !batch.is_empty() {
            self.state.run_ops(&batch)?;
        }
        Ok(())
    }

    fn record<R: Rng>(&self, outcome: bool, rng: &mut R) -> bool {
        match self.noise.model.readout {
            Some(p) if rng.random::<f64>() < p[outcome as usize] => !outcome,
            _ => outcome,
        }
    }

    fn measure_qubit<R: Rng>(&mut self, qubit: usize, rng: &mut R) -> Result<bool, Error> {
        self.state.measure(qubit, rng)
    }

    fn qubit_weights(&mut self, qubit: usize) -> Result<(f64, f64), Error> {
        self.state.qubit_weights(qubit)
    }

    fn collapse(
        &mut self,
        qubit: usize,
        outcome: bool,
        (one, total): (f64, f64),
    ) -> Result<(), Error> {
        self.state.project(qubit, outcome, one, total)
    }

    fn duplicate(&self) -> Result<Self, Error> {
        Ok(NoisyGpu {
            state: self.state.try_clone()?,
            noise: self.noise.clone(),
        })
    }

    fn copy_from(&mut self, source: &Self) -> Result<(), Error> {
        self.state.copy_from_gpu(&source.state)
    }

    fn sample_qubits<R: Rng>(
        &mut self,
        shots: usize,
        qubits: &[usize],
        rng: &mut R,
    ) -> Result<Vec<u64>, Error> {
        Trajectory::sample_qubits(&mut self.state, shots, qubits, rng)
    }
}

impl Drop for GpuStatevector {
    fn drop(&mut self) {
        let _guard = self.ctx.lock.lock().expect("GPU lock poisoned");
        // SAFETY: the pool allows freeing; the set isn't in use.
        unsafe {
            let _ = self
                .ctx
                .device
                .free_descriptor_sets(self.ctx.descriptor_pool, &[self.set]);
        }
    }
}

/// `circuit` with each swap made by relabelling the qubits of everything
/// after it, followed by the swaps that put the qubits back: at most one
/// per qubit, never more than the circuit had, and they join tiles of other
/// gates wherever they fit. The global phase is left out.
fn relabel_swaps(circuit: &Circuit) -> Cow<'_, Circuit> {
    if !circuit
        .ops()
        .iter()
        .any(|op| matches!(op, Operation::Swap(..)))
    {
        return Cow::Borrowed(circuit);
    }
    let n = circuit.n_qubits();
    let mut at: Vec<usize> = (0..n).collect();
    let mut holder = at.clone();
    let mut out = Circuit::new(n);
    let push = |out: &mut Circuit, op: Operation| {
        out.push(op).expect("a permutation of valid qubits");
    };
    for op in circuit.ops() {
        match *op {
            Operation::Swap(a, b) => {
                at.swap(a, b);
                (holder[at[a]], holder[at[b]]) = (a, b);
            }
            _ => push(&mut out, op.remapped(&at)),
        }
    }
    for p in 0..n {
        let q = holder[p];
        if q != p {
            let from = at[p];
            push(&mut out, Operation::Swap(p, from));
            (at[q], holder[from]) = (from, q);
            (at[p], holder[p]) = (p, p);
        }
    }
    Cow::Owned(out)
}

/// Fold a circuit's global phase into an existing uncontrolled operation when
/// doing so does not degrade a specialised real/antidiagonal/swap gate,
/// falling back to appending a global `Phase` op (which tiles absorb for free).
fn fold_global_phase(ops: &mut Vec<GpuOp>, angle: f64) {
    let phase = C64::cis(angle);
    let zero = C64::new(0.0, 0.0);
    // Prefer an existing general complex or diagonal uncontrolled Pair, or a Phase.
    for op in ops.iter_mut() {
        match op {
            GpuOp::Pair { control: 0, m, .. } => {
                let is_diag = m[1] == zero && m[2] == zero;
                let is_anti = m[0] == zero && m[3] == zero;
                let is_real = m.iter().all(|z| z.im == 0.0);
                if is_diag || (!is_anti && !is_real) {
                    for e in m.iter_mut() {
                        *e *= phase;
                    }
                    return;
                }
            }
            GpuOp::Phase { plus, minus, .. } => {
                *plus *= phase;
                *minus *= phase;
                return;
            }
            _ => {}
        }
    }
    // Otherwise fold into a general (non-SWAP) Quad if one exists.
    for op in ops.iter_mut() {
        if let GpuOp::Quad { m, .. } = op
            && *m != SWAP
        {
            for e in m.iter_mut() {
                *e *= phase;
            }
            return;
        }
    }
    ops.push(GpuOp::Phase {
        z: 0,
        plus: phase,
        minus: phase,
    });
}

/// `circuit` with gates merged as suits the GPU at `precision`. Consumer GPUs
/// run doubles at a small fraction of their float speed, so in double
/// precision tiles are limited by arithmetic: only runs of one-qubit gates
/// are merged, keeping CNOTs, phases and swaps in the cheap forms of
/// `tile.comp` rather than dense 4×4 matrices (1.6–2.2× faster at 26 qubits
/// on an RX 9060 XT). Single precision is nearer the memory limit, where
/// fewer gates win, so it fuses fully.
pub(super) fn fuse(circuit: &Circuit, precision: GpuPrecision) -> Circuit {
    if precision.is_single() {
        circuit.fused()
    } else {
        circuit.fused_where(|op| matches!(op, Operation::Gate { .. }))
    }
}

/// Double precision where the GPU has 64-bit floats, single otherwise.
fn default_precision(ctx: &GpuContext) -> GpuPrecision {
    if ctx.supports_f64() {
        GpuPrecision::Double
    } else {
        GpuPrecision::Single
    }
}

const REAL_EPS: f64 = 1e-12;

fn check_real_ops(ops: &[GpuOp]) -> Result<(), Error> {
    for op in ops {
        let ok = match op {
            GpuOp::Pair { m, .. } => m.iter().all(|z| z.im.abs() <= REAL_EPS),
            GpuOp::Quad { m, .. } => m.iter().all(|z| z.im.abs() <= REAL_EPS),
            GpuOp::Pauli { factor, .. } => factor.im.abs() <= REAL_EPS,
            GpuOp::Phase { plus, minus, .. } => {
                plus.im.abs() <= REAL_EPS && minus.im.abs() <= REAL_EPS
            }
        };
        if !ok {
            return Err(Error::NotReal(
                "operation has complex entries; use a complex GpuStatevector".into(),
            ));
        }
    }
    Ok(())
}

fn check_real_circuit(circuit: &Circuit) -> Result<(), Error> {
    if circuit.global_phase() != 0.0 && C64::cis(circuit.global_phase()).im.abs() > REAL_EPS {
        return Err(Error::NotReal(
            "global phase is not real; use a complex GpuStatevector".into(),
        ));
    }
    for op in circuit.ops() {
        match op {
            Operation::Repeat { body, count } => {
                if *count > 0 {
                    check_real_circuit(body)?;
                }
            }
            Operation::ControlledSwap { .. } | Operation::Swap(..) => {}
            _ => check_real_ops(&[GpuOp::new(op)])?,
        }
    }
    Ok(())
}

/// One operation in the form the GPU kernels take.
#[derive(Clone, Debug)]
enum GpuOp {
    /// A 2×2 matrix on `target` where all of `control` is set.
    Pair {
        target: u32,
        control: u64,
        m: [C64; 4],
    },
    /// A 4×4 matrix; index bit 0 is `q0`, bit 1 is `q1`.
    Quad { q0: u32, q1: u32, m: [C64; 16] },
    /// A Pauli rotation with a non-empty X-mask.
    Pauli {
        x: u64,
        z: u64,
        cos: f64,
        factor: C64,
    },
    /// Multiply by `plus` or `minus` by the parity of the index ∧ `z`.
    Phase { z: u64, plus: C64, minus: C64 },
}

impl GpuOp {
    /// Every operation of `circuit` as GPU operations. Diagonal 2-qubit
    /// unitaries are decomposed into diagonal `Pair` ops so they have zero
    /// active qubits and merge with adjacent diagonal gates inside tiles.
    fn plan(circuit: &Circuit) -> Vec<GpuOp> {
        let mut out = Vec::with_capacity(circuit.ops().len());
        let mut push_op = |op: GpuOp| {
            if let GpuOp::Quad { q0, q1, m } = &op
                && Self::is_diagonal_quad(m)
            {
                let (zero, one) = (C64::new(0.0, 0.0), C64::new(1.0, 0.0));
                let (d00, d01, d10, d11) = (m[0], m[5], m[10], m[15]);
                if d00 != one || d01 != one {
                    out.push(GpuOp::Pair {
                        target: *q0,
                        control: 0,
                        m: [d00, zero, zero, d01],
                    });
                }
                let r10 = d10 / d00;
                if r10 != one {
                    out.push(GpuOp::Pair {
                        target: *q1,
                        control: 0,
                        m: [one, zero, zero, r10],
                    });
                }
                let r11 = (d11 * d00) / (d01 * d10);
                if r11 != one {
                    out.push(GpuOp::Pair {
                        target: *q1,
                        control: 1u64 << q0,
                        m: [one, zero, zero, r11],
                    });
                }
                return;
            }
            out.push(op);
        };
        for op in circuit.ops() {
            match op {
                Operation::ControlledSwap { controls, a, b } => {
                    for part in Operation::controlled_swap_parts(controls, *a, *b) {
                        push_op(GpuOp::new(&part));
                    }
                }
                _ => push_op(GpuOp::new(op)),
            }
        }
        out
    }

    fn is_diagonal_pair(m: &[C64; 4]) -> bool {
        let zero = C64::new(0.0, 0.0);
        m[1] == zero && m[2] == zero && m[0].norm_sqr() > 1e-12
    }

    fn is_diagonal_quad(m: &[C64; 16]) -> bool {
        let zero = C64::new(0.0, 0.0);
        for r in 0..4 {
            for c in 0..4 {
                if r != c && m[4 * r + c] != zero {
                    return false;
                }
            }
        }
        m[0].norm_sqr() > 0.5
            && m[5].norm_sqr() > 0.5
            && m[10].norm_sqr() > 0.5
            && m[15].norm_sqr() > 0.5
    }

    /// Whether this operation acts diagonally in the computational basis.
    fn is_diagonal(&self) -> bool {
        match self {
            GpuOp::Pair { m, .. } => Self::is_diagonal_pair(m),
            GpuOp::Phase { .. } => true,
            GpuOp::Quad { .. } | GpuOp::Pauli { .. } => false,
        }
    }

    fn new(op: &Operation) -> GpuOp {
        match op {
            Operation::Gate { gate, target } => GpuOp::pair(&gate.matrix(), *target as u32, 0),
            Operation::Controlled {
                gate,
                control,
                target,
            } => GpuOp::pair(&gate.matrix(), *target as u32, 1u64 << control),
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => GpuOp::pair(
                &gate.matrix(),
                *target as u32,
                controls.iter().fold(0u64, |acc, c| acc | (1u64 << c)),
            ),
            Operation::ControlledSwap { .. } => unreachable!("split by `plan`"),
            Operation::PauliRotation { pauli, theta } => {
                let masks = pauli.masks();
                let (sin, cos) = (theta / 2.0).sin_cos();
                if masks.x == 0 {
                    GpuOp::Phase {
                        z: masks.z as u64,
                        plus: C64::cis(-theta / 2.0),
                        minus: C64::cis(theta / 2.0),
                    }
                } else {
                    GpuOp::Pauli {
                        x: masks.x as u64,
                        z: masks.z as u64,
                        cos,
                        factor: C64::new(0.0, -sin) * masks.y_phase(),
                    }
                }
            }
            Operation::Swap(..) | Operation::Unitary2 { .. } => {
                let (qubits, m) = local_matrix(op).expect("two-qubit operation");
                let flat: Vec<C64> = m.into_iter().flatten().collect();
                GpuOp::Quad {
                    q0: qubits[0] as u32,
                    q1: qubits[1] as u32,
                    m: flat.try_into().expect("4×4"),
                }
            }
            Operation::QuditUnitary1 { .. }
            | Operation::QuditUnitary2 { .. }
            | Operation::QuditRotation { .. }
            | Operation::Evolve { .. }
            | Operation::Repeat { .. } => {
                unreachable!("rejected by check_qubit_only or handled by GpuStatevector::run")
            }
        }
    }

    fn pair(m: &[[C64; 2]; 2], target: u32, control: u64) -> GpuOp {
        GpuOp::Pair {
            target,
            control,
            m: [m[0][0], m[0][1], m[1][0], m[1][1]],
        }
    }

    /// Qubits on which the operation does not commute with `Z`; a tile must
    /// include every one of these, while controls and diagonal qubits may live
    /// outside the tile.
    fn active_bits(&self) -> u64 {
        match self {
            GpuOp::Pair { target, m, .. } => {
                if Self::is_diagonal_pair(m) {
                    0
                } else {
                    1u64 << target
                }
            }
            GpuOp::Quad { q0, q1, .. } => (1u64 << q0) | (1u64 << q1),
            GpuOp::Pauli { x, .. } => *x,
            GpuOp::Phase { .. } => 0,
        }
    }

    /// Every bit position the operation reads or depends on.
    fn bits(&self) -> u64 {
        match *self {
            GpuOp::Pair {
                target, control, ..
            } => control | (1u64 << target),
            GpuOp::Quad { q0, q1, .. } => (1u64 << q0) | (1u64 << q1),
            GpuOp::Pauli { x, z, .. } => x | z,
            GpuOp::Phase { z, .. } => z,
        }
    }

    /// Append to `params` as a standalone kernel; returns the dispatch.
    fn standalone(&self, params: &mut ParamBuf, amps: u64) -> (Kernel, Push) {
        let offset = params.len() as u32;
        let push = |kernel, a, b, c, units| {
            (
                kernel,
                Push {
                    a,
                    b,
                    c,
                    units,
                    offset,
                    ..Push::default()
                },
            )
        };
        match self {
            GpuOp::Pair { target, control, m } => {
                params.push_amp_slice(m);
                let set_bits = *control | (1u64 << *target);
                push(
                    Kernel::Pair,
                    *target as u64,
                    *control,
                    0,
                    amps >> set_bits.count_ones(),
                )
            }
            GpuOp::Quad { q0, q1, m } => {
                params.push_amp_slice(m);
                push(
                    Kernel::Quad,
                    *q0 as u64,
                    *q1 as u64,
                    (*q0).min(*q1) as u64,
                    amps / 4,
                )
            }
            GpuOp::Pauli { x, z, cos, factor } => {
                params.push_real(*cos);
                params.push_amp(*factor);
                push(Kernel::Pauli, *x, *z, highest_bit_u64(*x) as u64, amps / 2)
            }
            GpuOp::Phase { z, plus, minus } => {
                params.push_amp_slice(&[*plus, *minus]);
                push(Kernel::Phase, *z, 0, 0, amps)
            }
        }
    }

    /// Append a non-diagonal operation to a tile kernel's gate list (see
    /// `shaders/tile.comp`), mapping tile qubits in `inside` to their tile
    /// ranks and carrying 64-bit outside control/Z masks explicitly.
    fn non_diagonal_tile_entry(&self, inside: u64, params: &mut ParamBuf) {
        let zero = C64::new(0.0, 0.0);
        let one = C64::new(1.0, 0.0);
        let rank = |q: u32| (inside & ((1u64 << q) - 1)).count_ones();
        let remap_mask = |m: u64| -> u32 {
            let mut rem = m & inside;
            let mut out = 0u32;
            while rem != 0 {
                let q = rem.trailing_zeros();
                out |= 1u32 << rank(q);
                rem &= rem - 1;
            }
            out
        };
        match self {
            &GpuOp::Pair { target, control, m } => {
                let target_in = rank(target);
                let ctrl_in = remap_mask(control);
                let ctrl_out = control & !inside;
                let [m00, m01, m10, m11] = m;
                if m00 == zero && m11 == zero {
                    let plain = m01 == one && m10 == one;
                    params.push_u32(5);
                    params.push_u32(target_in);
                    params.push_u32(ctrl_in);
                    params.push_u64(ctrl_out);
                    params.push_u32(plain as u32);
                    params.push_amp_slice(&[m01, m10]);
                } else if params.is_real() || m.iter().all(|z| z.im == 0.0) {
                    params.push_u32(6);
                    params.push_u32(target_in);
                    params.push_u32(ctrl_in);
                    params.push_u64(ctrl_out);
                    for z in m {
                        params.push_real(z.re);
                    }
                } else {
                    params.push_u32(0);
                    params.push_u32(target_in);
                    params.push_u32(ctrl_in);
                    params.push_u64(ctrl_out);
                    params.push_amp_slice(&m);
                }
            }
            GpuOp::Quad { q0, q1, m } => {
                let (q0_in, q1_in) = (rank(*q0), rank(*q1));
                if *m == SWAP {
                    params.push_u32(7);
                    params.push_u32(q0_in);
                    params.push_u32(q1_in);
                    params.push_u32(q0_in.min(q1_in));
                } else {
                    params.push_u32(1);
                    params.push_u32(q0_in);
                    params.push_u32(q1_in);
                    params.push_u32(q0_in.min(q1_in));
                    params.push_amp_slice(m);
                }
            }
            GpuOp::Pauli { x, z, cos, factor } => {
                let x_in = remap_mask(*x);
                let z_in = remap_mask(*z);
                let z_out = *z & !inside;
                params.push_u32(2);
                params.push_u32(x_in);
                params.push_u32(z_in);
                params.push_u64(z_out);
                params.push_u32(highest_bit(x_in));
                params.push_real(*cos);
                params.push_amp(*factor);
            }
            GpuOp::Phase { .. } => unreachable!("diagonal ops flushed separately"),
        }
    }
}

/// Emit a maximal contiguous run of diagonal ops inside a tile: combine phase
/// terms with identical `(ctrl_in, ctrl_out)`, group by `ctrl_in` into opcode 4
/// entries, and emit multi-qubit or zero-amplitude `Phase` ops as opcode 3.
/// Returns the number of tile entries appended to `params`.
fn flush_diagonal_run(diags: &[&GpuOp], inside: u64, params: &mut ParamBuf) -> u32 {
    if diags.is_empty() {
        return 0;
    }
    let one = C64::new(1.0, 0.0);
    let rank = |q: u32| (inside & ((1u64 << q) - 1)).count_ones();
    let remap_mask = |m: u64| -> u32 {
        let mut rem = m & inside;
        let mut out = 0u32;
        while rem != 0 {
            let q = rem.trailing_zeros();
            out |= 1u32 << rank(q);
            rem &= rem - 1;
        }
        out
    };

    // Map (ctrl_in, ctrl_out) -> accumulated phase factor.
    let mut phase_terms: BTreeMap<(u32, u64), C64> = BTreeMap::new();
    let mut push_term = |mask: u64, factor: C64| {
        if factor == one {
            return;
        }
        let key = (remap_mask(mask), mask & !inside);
        phase_terms
            .entry(key)
            .and_modify(|f| *f *= factor)
            .or_insert(factor);
    };

    let mut entries = 0u32;
    let mut extra_phases: Vec<(u32, u64, C64, C64)> = Vec::new();
    for op in diags {
        match **op {
            GpuOp::Pair { target, control, m } => {
                let (d0, d1) = (m[0], m[3]);
                if d0 != one {
                    push_term(control, d0);
                }
                let ratio = d1 / d0;
                if ratio != one {
                    push_term(control | (1u64 << target), ratio);
                }
            }
            GpuOp::Phase { z, plus, minus } => {
                if z == 0 {
                    push_term(0, plus);
                } else if z.count_ones() == 1 && plus.norm_sqr() > 1e-12 && minus.norm_sqr() > 1e-12
                {
                    push_term(0, plus);
                    push_term(z, minus / plus);
                } else {
                    extra_phases.push((remap_mask(z), z & !inside, plus, minus));
                }
            }
            _ => unreachable!("only diagonal ops in diagonal run"),
        }
    }

    // Group phase terms by `ctrl_in` into opcode 4 batches.
    let mut by_in: BTreeMap<u32, Vec<(u64, C64)>> = BTreeMap::new();
    for ((ctrl_in, ctrl_out), factor) in phase_terms {
        if (factor - one).norm_sqr() > 0.0 {
            by_in.entry(ctrl_in).or_default().push((ctrl_out, factor));
        }
    }
    for (ctrl_in, terms) in by_in {
        params.push_u32(4);
        params.push_u32(ctrl_in);
        params.push_u32(terms.len() as u32);
        for (ctrl_out, factor) in terms {
            params.push_u64(ctrl_out);
            params.push_amp(factor);
        }
        entries += 1;
    }
    for (z_in, z_out, plus, minus) in extra_phases {
        params.push_u32(3);
        params.push_u32(z_in);
        params.push_u64(z_out);
        params.push_amp_slice(&[plus, minus]);
        entries += 1;
    }
    entries
}

/// A swap as a [`GpuOp::Quad`] matrix, row-major.
const SWAP: [C64; 16] = {
    let (o, l) = (C64::new(0.0, 0.0), C64::new(1.0, 0.0));
    [l, o, o, o, o, o, l, o, o, l, o, o, o, o, o, l]
};

fn highest_bit(x: u32) -> u32 {
    u32::BITS - 1 - x.leading_zeros()
}

fn highest_bit_u64(x: u64) -> u32 {
    u64::BITS - 1 - x.leading_zeros()
}

/// Minimum low qubits reserved in every tile so loads/stores coalesce into
/// full 128-byte cache lines: 3 qubits (8 × 16 B), 4 qubits (16 × 8 B),
/// or 5 qubits (32 × 4 B).
fn min_low_qubits(precision: GpuPrecision) -> u32 {
    match precision {
        GpuPrecision::Double => 3,
        GpuPrecision::Single | GpuPrecision::RealDouble => 4,
        GpuPrecision::RealSingle => 5,
    }
}

/// Cap on skipped operations scanned while growing one tile, preventing
/// `O(M^2)` scheduling when some qubits are never touched.
const LOOKAHEAD_CAP: usize = 1024;

enum ParamWords {
    Double(Vec<f64>),
    Single(Vec<u32>),
}

/// Shader parameter buffer in the state's native word size: `f64` words in
/// double precision, native 32-bit `u32`/`f32::to_bits()` words in single
/// precision. Tracks whether amplitude entries are real (1 word) or complex
/// (2 words).
pub(super) struct ParamBuf {
    words: ParamWords,
    real: bool,
}

impl ParamBuf {
    pub(super) fn new(precision: GpuPrecision) -> Self {
        let words = if precision.is_single() {
            ParamWords::Single(Vec::new())
        } else {
            ParamWords::Double(Vec::new())
        };
        ParamBuf {
            words,
            real: precision.is_real(),
        }
    }

    pub(super) fn is_real(&self) -> bool {
        self.real
    }

    pub(super) fn len(&self) -> usize {
        match &self.words {
            ParamWords::Double(v) => v.len(),
            ParamWords::Single(v) => v.len(),
        }
    }

    pub(super) fn push_u32(&mut self, value: u32) {
        match &mut self.words {
            ParamWords::Double(v) => v.push(value as f64),
            ParamWords::Single(v) => v.push(value),
        }
    }

    pub(super) fn push_u64(&mut self, value: u64) {
        self.push_u32(value as u32);
        self.push_u32((value >> 32) as u32);
    }

    pub(super) fn push_real(&mut self, value: f64) {
        match &mut self.words {
            ParamWords::Double(v) => v.push(value),
            ParamWords::Single(v) => v.push((value as f32).to_bits()),
        }
    }

    pub(super) fn push_cplx(&mut self, value: C64) {
        self.push_real(value.re);
        self.push_real(value.im);
    }

    pub(super) fn push_amp(&mut self, value: C64) {
        if self.real {
            self.push_real(value.re);
        } else {
            self.push_cplx(value);
        }
    }

    pub(super) fn push_amp_slice(&mut self, values: &[C64]) {
        for &v in values {
            self.push_amp(v);
        }
    }

    pub(super) fn resize_zero(&mut self, new_len: usize) {
        match &mut self.words {
            ParamWords::Double(v) => v.resize(new_len, 0.0),
            ParamWords::Single(v) => v.resize(new_len, 0),
        }
    }

    pub(super) fn extend_from(&mut self, other: &ParamBuf) {
        debug_assert_eq!(self.real, other.real, "ParamBuf realness mismatch");
        match (&mut self.words, &other.words) {
            (ParamWords::Double(a), ParamWords::Double(b)) => a.extend_from_slice(b),
            (ParamWords::Single(a), ParamWords::Single(b)) => a.extend_from_slice(b),
            _ => unreachable!("ParamBuf precision mismatch"),
        }
    }

    pub(super) fn as_bytes(&self) -> &[u8] {
        match &self.words {
            ParamWords::Double(v) => bytes_of_f64(v),
            ParamWords::Single(v) => bytes_of_u32(v),
        }
    }
}

/// The dispatches and parameters for one circuit.
struct Plan {
    params: ParamBuf,
    dispatches: Vec<(Kernel, Push)>,
    /// Rough work per dispatch, for splitting into submissions.
    costs: Vec<u64>,
}

impl Plan {
    /// Runs of operations whose active (non-diagonal) qubits fit within
    /// `tile_bits` become one tile dispatch, applied in shared memory; controls
    /// and diagonal qubits may live outside the tile. Operations may move ahead
    /// of earlier ones when every shared qubit is acted on diagonally by both.
    fn new(ops: &[GpuOp], n_qubits: usize, tile_bits: u32, precision: GpuPrecision) -> Self {
        let amps = 1u64 << n_qubits;
        let all = if n_qubits >= 64 {
            u64::MAX
        } else {
            (1u64 << n_qubits) - 1
        };
        let mut plan = Plan {
            params: ParamBuf::new(precision),
            dispatches: Vec::new(),
            costs: Vec::new(),
        };
        let tiling = n_qubits as u32 >= tile_bits;
        let min_low = min_low_qubits(precision).min(tile_bits);
        let default_low = if tiling { (1u64 << min_low) - 1 } else { 0 };
        let mut done = vec![false; ops.len()];
        let mut start = 0;
        let mut run = Vec::new();
        let mut diag_buf: Vec<&GpuOp> = Vec::new();
        while start < ops.len() {
            // Reserve low qubits for coalescing unless the starting op alone
            // needs more free slots than that leaves.
            let first_active = ops[start].active_bits();
            let mut inside = if tiling && (default_low | first_active).count_ones() <= tile_bits {
                default_low
            } else {
                0
            };
            let (mut passed_active, mut passed_touched) = (0u64, 0u64);
            let mut skipped = 0usize;
            run.clear();
            for (i, op) in ops.iter().enumerate().skip(start) {
                if done[i] {
                    continue;
                }
                let active = op.active_bits();
                let touched = op.bits();
                let commutes = active & passed_touched == 0 && touched & passed_active == 0;
                let union = inside | active;
                if tiling && commutes && union.count_ones() <= tile_bits {
                    inside = union;
                    run.push(i);
                    continue;
                }
                passed_active |= active;
                passed_touched |= touched;
                skipped += 1;
                if !tiling || run.is_empty() || passed_active == all || skipped >= LOOKAHEAD_CAP {
                    break;
                }
            }
            if run.len() < 2 {
                let dispatch = ops[start].standalone(&mut plan.params, amps);
                plan.costs.push(amps);
                plan.dispatches.push(dispatch);
                done[start] = true;
                while start < ops.len() && done[start] {
                    start += 1;
                }
                continue;
            }
            // Fill the tile with the lowest free qubits, which keeps memory
            // accesses largely contiguous.
            for q in 0..n_qubits as u32 {
                if inside.count_ones() == tile_bits {
                    break;
                }
                inside |= 1u64 << q;
            }
            let offset = plan.params.len() as u32;
            let mut n_entries = 0u32;
            diag_buf.clear();
            for &i in &run {
                let op = &ops[i];
                if op.is_diagonal() {
                    diag_buf.push(op);
                } else {
                    n_entries += flush_diagonal_run(&diag_buf, inside, &mut plan.params);
                    diag_buf.clear();
                    op.non_diagonal_tile_entry(inside, &mut plan.params);
                    n_entries += 1;
                }
                done[i] = true;
            }
            n_entries += flush_diagonal_run(&diag_buf, inside, &mut plan.params);
            diag_buf.clear();
            if n_entries > 0 {
                plan.dispatches.push((
                    Kernel::Tile,
                    Push {
                        a: n_entries as u64,
                        b: inside,
                        c: 0,
                        units: amps >> tile_bits,
                        offset,
                        chunk_bits: 0,
                        n_qubits: n_qubits as u32,
                        _pad: 0,
                    },
                ));
                // One pass over memory plus the gates' shared-memory work.
                plan.costs.push(amps * (1 + n_entries as u64 / 8));
            }
            while start < ops.len() && done[start] {
                start += 1;
            }
        }
        plan
    }
}

/// The whole of `buffer`, for a descriptor write.
fn buffer_info(buffer: &Buffer) -> [vk::DescriptorBufferInfo; 1] {
    [vk::DescriptorBufferInfo::default()
        .buffer(buffer.buffer)
        .range(vk::WHOLE_SIZE)]
}

/// A descriptor write of storage buffers to `binding`.
fn write_set(
    set: vk::DescriptorSet,
    binding: u32,
    infos: &[vk::DescriptorBufferInfo],
) -> vk::WriteDescriptorSet<'_> {
    vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(infos)
}

/// Encode `amplitudes` directly into a mapped staging slice. Large uploads
/// copy or narrow on every core.
fn encode_into(amplitudes: &[C64], dst: &mut [u8], precision: GpuPrecision) {
    const PIECE: usize = 1 << 16;
    let bytes = precision.amplitude_bytes() as usize;
    debug_assert_eq!(dst.len(), amplitudes.len() * bytes);
    let write = |src: &[C64], dst: &mut [u8]| match precision {
        GpuPrecision::Double => dst.copy_from_slice(bytes_of(src)),
        GpuPrecision::Single => {
            for (a, d) in src.iter().zip(dst.as_chunks_mut::<8>().0) {
                d[..4].copy_from_slice(&(a.re as f32).to_ne_bytes());
                d[4..].copy_from_slice(&(a.im as f32).to_ne_bytes());
            }
        }
        GpuPrecision::RealDouble => {
            for (a, d) in src.iter().zip(dst.as_chunks_mut::<8>().0) {
                d.copy_from_slice(&a.re.to_ne_bytes());
            }
        }
        GpuPrecision::RealSingle => {
            for (a, d) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                d.copy_from_slice(&(a.re as f32).to_ne_bytes());
            }
        }
    };
    if amplitudes.len() <= PIECE {
        write(amplitudes, dst);
    } else {
        amplitudes
            .par_chunks(PIECE)
            .zip(dst.par_chunks_mut(PIECE * bytes))
            .for_each(|(src, dst)| write(src, dst));
    }
}

/// Encode real `amplitudes` directly into a mapped staging slice.
fn encode_real_into(amplitudes: &[f64], dst: &mut [u8], precision: GpuPrecision) {
    const PIECE: usize = 1 << 16;
    let bytes = precision.amplitude_bytes() as usize;
    debug_assert_eq!(dst.len(), amplitudes.len() * bytes);
    let write = |src: &[f64], dst: &mut [u8]| match precision {
        GpuPrecision::RealDouble => dst.copy_from_slice(bytes_of_f64(src)),
        GpuPrecision::RealSingle => {
            for (&a, d) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                d.copy_from_slice(&(a as f32).to_ne_bytes());
            }
        }
        GpuPrecision::Double => {
            for (&a, d) in src.iter().zip(dst.as_chunks_mut::<16>().0) {
                d[..8].copy_from_slice(&a.to_ne_bytes());
                d[8..].copy_from_slice(&0.0f64.to_ne_bytes());
            }
        }
        GpuPrecision::Single => {
            for (&a, d) in src.iter().zip(dst.as_chunks_mut::<8>().0) {
                d[..4].copy_from_slice(&(a as f32).to_ne_bytes());
                d[4..].copy_from_slice(&0.0f32.to_ne_bytes());
            }
        }
    };
    if amplitudes.len() <= PIECE {
        write(amplitudes, dst);
    } else {
        amplitudes
            .par_chunks(PIECE)
            .zip(dst.par_chunks_mut(PIECE * bytes))
            .for_each(|(src, dst)| write(src, dst));
    }
}

/// Decode amplitudes from a mapped buffer directly into uninitialised `C64`
/// memory (`RealDouble`/`RealSingle` get zero imaginary parts).
fn decode_values(src: &[u8], dst: &mut [MaybeUninit<C64>], precision: GpuPrecision) {
    const PIECE: usize = 1 << 16;
    let bytes = precision.amplitude_bytes() as usize;
    debug_assert_eq!(src.len(), dst.len() * bytes);
    let copy = |dst: &mut [MaybeUninit<C64>], src: &[u8]| match precision {
        GpuPrecision::Double => {
            // SAFETY: Complex<f64> is repr(C) as two f64s with no padding,
            // MaybeUninit<C64> has identical layout, and src/dst do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    src.len(),
                );
            }
        }
        GpuPrecision::Single => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<8>().0) {
                let re = f32::from_ne_bytes(s[..4].try_into().unwrap());
                let im = f32::from_ne_bytes(s[4..].try_into().unwrap());
                d.write(C64::new(re as f64, im as f64));
            }
        }
        GpuPrecision::RealDouble => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<8>().0) {
                d.write(C64::new(f64::from_ne_bytes(*s), 0.0));
            }
        }
        GpuPrecision::RealSingle => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                d.write(C64::new(f32::from_ne_bytes(*s) as f64, 0.0));
            }
        }
    };
    if dst.len() <= PIECE {
        copy(dst, src);
    } else {
        dst.par_chunks_mut(PIECE)
            .zip(src.par_chunks(PIECE * bytes))
            .for_each(|(dst, src)| copy(dst, src));
    }
}

fn decode_c32(src: &[u8], dst: &mut [MaybeUninit<C32>], precision: GpuPrecision) {
    const PIECE: usize = 1 << 16;
    let bytes = precision.amplitude_bytes() as usize;
    debug_assert_eq!(src.len(), dst.len() * bytes);
    let copy = |dst: &mut [MaybeUninit<C32>], src: &[u8]| match precision {
        GpuPrecision::Single => unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        },
        GpuPrecision::Double => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<16>().0) {
                let re = f64::from_ne_bytes(s[..8].try_into().unwrap()) as f32;
                let im = f64::from_ne_bytes(s[8..].try_into().unwrap()) as f32;
                d.write(C32::new(re, im));
            }
        }
        GpuPrecision::RealDouble => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<8>().0) {
                d.write(C32::new(f64::from_ne_bytes(*s) as f32, 0.0));
            }
        }
        GpuPrecision::RealSingle => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                d.write(C32::new(f32::from_ne_bytes(*s), 0.0));
            }
        }
    };
    if dst.len() <= PIECE {
        copy(dst, src);
    } else {
        dst.par_chunks_mut(PIECE)
            .zip(src.par_chunks(PIECE * bytes))
            .for_each(|(dst, src)| copy(dst, src));
    }
}

fn decode_real_f64(src: &[u8], dst: &mut [MaybeUninit<f64>], precision: GpuPrecision) {
    const PIECE: usize = 1 << 16;
    let bytes = precision.amplitude_bytes() as usize;
    debug_assert_eq!(src.len(), dst.len() * bytes);
    let copy = |dst: &mut [MaybeUninit<f64>], src: &[u8]| match precision {
        GpuPrecision::RealDouble => unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        },
        GpuPrecision::RealSingle => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                d.write(f32::from_ne_bytes(*s) as f64);
            }
        }
        _ => unreachable!("decode_real_f64 requires real precision"),
    };
    if dst.len() <= PIECE {
        copy(dst, src);
    } else {
        dst.par_chunks_mut(PIECE)
            .zip(src.par_chunks(PIECE * bytes))
            .for_each(|(dst, src)| copy(dst, src));
    }
}

fn decode_real_f32(src: &[u8], dst: &mut [MaybeUninit<f32>], precision: GpuPrecision) {
    const PIECE: usize = 1 << 16;
    let bytes = precision.amplitude_bytes() as usize;
    debug_assert_eq!(src.len(), dst.len() * bytes);
    let copy = |dst: &mut [MaybeUninit<f32>], src: &[u8]| match precision {
        GpuPrecision::RealSingle => unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        },
        GpuPrecision::RealDouble => {
            for (d, s) in dst.iter_mut().zip(src.as_chunks::<8>().0) {
                d.write(f64::from_ne_bytes(*s) as f32);
            }
        }
        _ => unreachable!("decode_real_f32 requires real precision"),
    };
    if dst.len() <= PIECE {
        copy(dst, src);
    } else {
        dst.par_chunks_mut(PIECE)
            .zip(src.par_chunks(PIECE * bytes))
            .for_each(|(dst, src)| copy(dst, src));
    }
}

fn bytes_of(values: &[C64]) -> &[u8] {
    // SAFETY: Complex<f64> is repr(C) as two f64s, with no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn bytes_of_f64(values: &[f64]) -> &[u8] {
    // SAFETY: f64 has no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn bytes_of_u32(values: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_scheduler_pass_counts_qft_and_layered_ansatz() {
        let n = 20;
        let qft = crate::library::qft(n);
        let qft_relabeled = relabel_swaps(&qft);
        let qft_ops_f64 = GpuOp::plan(&fuse(&qft_relabeled, GpuPrecision::Double));
        let qft_plan_f64 = Plan::new(&qft_ops_f64, n, 10, GpuPrecision::Double);
        // With active_mask + diagonal commutation + relabel_swaps, 20-qubit QFT
        // needs only 3 tile passes (10 + 7 + 3 qubits) instead of ~15+.
        assert!(
            qft_plan_f64.dispatches.len() <= 4,
            "QFT(20) FP64 passes: {}",
            qft_plan_f64.dispatches.len()
        );

        let qft_ops_f32 = GpuOp::plan(&fuse(&qft_relabeled, GpuPrecision::Single));
        let qft_plan_f32 = Plan::new(&qft_ops_f32, n, 11, GpuPrecision::Single);
        assert!(
            qft_plan_f32.dispatches.len() <= 5,
            "QFT(20) FP32 (tile=11) passes: {}",
            qft_plan_f32.dispatches.len()
        );

        // Layered ansatz: 4 layers of Ry + linear CX chain.
        let mut ansatz = Circuit::new(n);
        for layer in 0..4 {
            for q in 0..n {
                ansatz.ry(0.1 * (layer * n + q) as f64, q);
            }
            for q in 0..n - 1 {
                ansatz.cx(q, q + 1);
            }
        }
        let ans_ops_f64 = GpuOp::plan(&fuse(&ansatz, GpuPrecision::Double));
        let ans_plan_f64 = Plan::new(&ans_ops_f64, n, 10, GpuPrecision::Double);
        let ans_ops_f32 = GpuOp::plan(&fuse(&ansatz, GpuPrecision::Single));
        let ans_plan_f32 = Plan::new(&ans_ops_f32, n, 11, GpuPrecision::Single);
        assert!(
            ans_plan_f64.dispatches.len() <= 16,
            "Ansatz(20, 4) FP64 passes: {}",
            ans_plan_f64.dispatches.len()
        );
        assert!(
            ans_plan_f32.dispatches.len() <= 16,
            "Ansatz(20, 4) FP32 passes: {}",
            ans_plan_f32.dispatches.len()
        );
    }

    #[test]
    fn qft_gpu_matches_cpu() {
        let Ok(ctx) = GpuContext::new() else { return };
        let n = 13;
        let mut circ = Circuit::new(n);
        for q in 0..n {
            circ.ry(0.2 + 0.1 * q as f64, q);
        }
        circ.extend(&crate::library::qft(n)).unwrap();
        let cpu = Statevector::from_circuit(&circ);
        for precision in [GpuPrecision::Double, GpuPrecision::Single] {
            if precision == GpuPrecision::Double && !ctx.supports_f64() {
                continue;
            }
            let mut gpu = GpuStatevector::zero_with_precision(&ctx, n, precision).unwrap();
            gpu.run(&circ).unwrap();
            let got = gpu.amplitudes().unwrap();
            let tol = if precision == GpuPrecision::Double {
                1e-10
            } else {
                2e-5
            };
            for (i, (g, w)) in got.iter().zip(cpu.amplitudes()).enumerate() {
                assert!(
                    (g - w).norm() < tol,
                    "{precision:?} amp {i}: GPU {g} vs CPU {w}"
                );
            }
        }
    }

    #[test]
    fn single_precision_gets_extra_tile_bit_and_batched_gradient_matches_cpu() {
        let Ok(ctx) = GpuContext::new() else { return };
        if std::env::var_os("KETRS_GPU_TILE_BITS").is_none() {
            assert!(ctx.tile_bits(GpuPrecision::Single) >= ctx.tile_bits(GpuPrecision::Double));
        }

        // Layered variational ansatz (commuting Ry layer + commuting RZZ layer + CX ring).
        let n = 13;
        let mut circ = Circuit::new(n);
        let p = circ.parameters(2 * n);
        for (q, &param) in p.iter().enumerate().take(n) {
            circ.ry(param, q);
        }
        for q in 0..n {
            circ.rzz(p[n + q], q, (q + 1) % n);
        }
        for q in 0..n - 1 {
            circ.cx(q, q + 1);
        }
        for q in 0..n {
            circ.rz(0.5 * p[q] + 0.1, q);
            circ.rx(0.3 * p[n + q] - 0.2, q);
        }
        let values: Vec<f64> = (0..2 * n).map(|i| 0.23 * (i as f64 + 1.0)).collect();
        let h = PauliSum::from_list([
            ("ZIIIIIIIIIIII", 1.0),
            ("IIIIIIZZIIIII", -0.7),
            ("IIXIIIIIYIIII", 0.5),
            ("XIIIIIIIIIIIX", 0.4),
        ])
        .unwrap();

        let (want_val, want_grad) = Statevector::zero(n)
            .expectation_gradient(&circ, &values, &h)
            .unwrap();
        for precision in [GpuPrecision::Double, GpuPrecision::Single] {
            if precision == GpuPrecision::Double && !ctx.supports_f64() {
                continue;
            }
            let start = GpuStatevector::zero_with_precision(&ctx, n, precision).unwrap();
            let (val, grad) = start.expectation_gradient(&circ, &values, &h).unwrap();
            let tol = if precision == GpuPrecision::Double {
                1e-10
            } else {
                1e-4
            };
            assert!(
                (val - want_val).abs() < tol,
                "{precision:?} value: {val} vs {want_val}"
            );
            for (i, (g, w)) in grad.iter().zip(&want_grad).enumerate() {
                assert!((g - w).abs() < tol, "{precision:?} grad[{i}]: {g} vs {w}");
            }
        }
    }
}
