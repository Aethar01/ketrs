//! The Vulkan device, compute pipelines and buffers.

use crate::error::Error;
use ash::vk;
use std::ffi::CStr;
use std::sync::{Arc, Mutex, MutexGuard};

fn gpu_err(what: &str) -> impl Fn(vk::Result) -> Error + '_ {
    move |e| Error::Gpu(format!("{what}: {e}"))
}

/// The compute kernels, in pipeline order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Pair = 0,
    Quad = 1,
    Pauli = 2,
    Phase = 3,
    /// One group of Pauli terms of an expectation value (`expect.comp`).
    Expect = 4,
    /// Probability totals of blocks of amplitudes (`probs.comp`).
    Probs = 5,
    /// `⟨λ|G|ψ⟩` against the partner state, for gradients (`overlap.comp`).
    Overlap = 6,
    /// `H|ψ⟩` into the partner state (`hamil.comp`).
    Hamil = 7,
    /// partner += a·ψ (`axpy.comp`).
    Axpy = 8,
    /// A run of gates on a few qubits in shared memory (`tile.comp`).
    Tile = 9,
    /// A Lanczos step's α or β from overlap partial sums, written into the
    /// parameters (`lanczos.comp`).
    Lanczos = 10,
}

impl Kernel {
    /// Workgroups to dispatch for `units` units of work. Tiles and blocks
    /// take one workgroup each; reductions are capped so their partial sums
    /// stay small; other kernels use one thread per unit.
    pub(crate) fn groups(self, units: u64) -> u32 {
        let wg = WORKGROUP as u64;
        let groups = match self {
            Kernel::Tile | Kernel::Probs => units,
            Kernel::Lanczos => 1,
            Kernel::Expect | Kernel::Overlap => units.div_ceil(wg).min(REDUCTION_GROUPS as u64),
            _ => units.div_ceil(wg),
        };
        groups.clamp(1, MAX_GROUPS as u64) as u32
    }

    /// Workgroups to dispatch for `push`, capping fused reduction modes of
    /// `Hamil` and `Axpy` (`push.a != 0`) at `REDUCTION_GROUPS`.
    pub(crate) fn dispatch_groups(self, push: &Push) -> u32 {
        match self {
            Kernel::Hamil | Kernel::Axpy if push.a != 0 => {
                push.units
                    .div_ceil(WORKGROUP as u64)
                    .min(REDUCTION_GROUPS as u64)
                    .clamp(1, MAX_GROUPS as u64) as u32
            }
            _ => self.groups(push.units),
        }
    }
}

/// SPIR-V compiled by `build.rs` into `OUT_DIR`.
macro_rules! spirv {
    ($($part:literal),+) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $($part),+, ".spv"))
    };
}

/// `[complex, real][double, single][single-buffer, chunked]` variants for a
/// kernel without subgroup variants (`CHUNKED`, `SINGLE`, `REAL`).
macro_rules! plain_variants {
    ($name:literal) => {
        [
            [
                [spirv!($name, "_0_0_0"), spirv!($name, "_1_0_0")],
                [spirv!($name, "_0_1_0"), spirv!($name, "_1_1_0")],
            ],
            [
                [spirv!($name, "_0_0_1"), spirv!($name, "_1_0_1")],
                [spirv!($name, "_0_1_1"), spirv!($name, "_1_1_1")],
            ],
        ]
    };
}

/// `[no-subgroup, subgroup][complex, real][double, single][single-buffer, chunked]`
/// variants for a reduction kernel (`CHUNKED`, `SINGLE`, `REAL`, `SUBGROUP`).
macro_rules! subgroup_variants {
    ($name:literal) => {
        [
            [
                [
                    [spirv!($name, "_0_0_0_0"), spirv!($name, "_1_0_0_0")],
                    [spirv!($name, "_0_1_0_0"), spirv!($name, "_1_1_0_0")],
                ],
                [
                    [spirv!($name, "_0_0_1_0"), spirv!($name, "_1_0_1_0")],
                    [spirv!($name, "_0_1_1_0"), spirv!($name, "_1_1_1_0")],
                ],
            ],
            [
                [
                    [spirv!($name, "_0_0_0_1"), spirv!($name, "_1_0_0_1")],
                    [spirv!($name, "_0_1_0_1"), spirv!($name, "_1_1_0_1")],
                ],
                [
                    [spirv!($name, "_0_0_1_1"), spirv!($name, "_1_0_1_1")],
                    [spirv!($name, "_0_1_1_1"), spirv!($name, "_1_1_1_1")],
                ],
            ],
        ]
    };
}

/// Amplitude-typed kernels (`Pair..=Tile`), in pipeline table order.
const AMPLITUDE_KERNELS: [Kernel; 10] = [
    Kernel::Pair,
    Kernel::Quad,
    Kernel::Pauli,
    Kernel::Phase,
    Kernel::Expect,
    Kernel::Probs,
    Kernel::Overlap,
    Kernel::Hamil,
    Kernel::Axpy,
    Kernel::Tile,
];

/// Variants per amplitude-typed kernel:
/// `[complex, real] × [double, single] × [single-buffer, chunked]`.
const VARIANTS_PER_KERNEL: usize = 8;

/// Starting index of `Kernel::Lanczos` variants (`[double, single]`).
const LANCZOS_PIPELINE_BASE: usize = AMPLITUDE_KERNELS.len() * VARIANTS_PER_KERNEL;

/// Total slots in `GpuContext::pipelines`.
const TOTAL_PIPELINES: usize = LANCZOS_PIPELINE_BASE + 2;

/// Flat index into `GpuContext::pipelines` for `(kernel, chunked, single, real)`.
fn pipeline_index(kernel: Kernel, chunked: bool, single: bool, real: bool) -> usize {
    if kernel == Kernel::Lanczos {
        debug_assert!(!real, "Lanczos is complex-only");
        LANCZOS_PIPELINE_BASE + usize::from(single)
    } else {
        let k = kernel as usize;
        debug_assert!(k < AMPLITUDE_KERNELS.len());
        k * VARIANTS_PER_KERNEL
            + usize::from(real) * 4
            + usize::from(single) * 2
            + usize::from(chunked)
    }
}

/// Raw SPIR-V bytecode compiled into the binary by `build.rs`.
type SpirvBytes = &'static [u8];
/// `[single-buffer, chunked]` SPIR-V variants.
type LayoutVariants = [SpirvBytes; 2];
/// `[double, single][single-buffer, chunked]` SPIR-V variants.
type PrecisionVariants = [LayoutVariants; 2];
/// `[complex, real][double, single][single-buffer, chunked]` SPIR-V variants.
type AmplitudeVariants = [PrecisionVariants; 2];
/// `[no-subgroup, subgroup][complex, real][double, single][single-buffer, chunked]` SPIR-V variants.
type SubgroupVariants = [AmplitudeVariants; 2];

/// Non-reduction kernels (`Pair`, `Quad`, `Pauli`, `Phase`), as
/// `[complex, real][double, single][single-buffer, chunked]`.
const PLAIN_SHADERS: [AmplitudeVariants; 4] = [
    plain_variants!("pair"),
    plain_variants!("quad"),
    plain_variants!("pauli"),
    plain_variants!("phase"),
];

/// Reduction-capable kernels (`Expect`, `Probs`, `Overlap`, `Hamil`, `Axpy`),
/// as `[no-subgroup, subgroup][complex, real][double, single][single-buffer, chunked]`.
const REDUCTION_SHADERS: [SubgroupVariants; 5] = [
    subgroup_variants!("expect"),
    subgroup_variants!("probs"),
    subgroup_variants!("overlap"),
    subgroup_variants!("hamil"),
    subgroup_variants!("axpy"),
];

/// The Lanczos kernel, after the tile kernel, as
/// `[no-subgroup, subgroup][double, single]` (`SINGLE`, `SUBGROUP`).
const LANCZOS_SHADERS: [[SpirvBytes; 2]; 2] = [
    [spirv!("lanczos_0_0"), spirv!("lanczos_1_0")],
    [spirv!("lanczos_0_1"), spirv!("lanczos_1_1")],
];

/// The tile kernel for 2^bits-amplitude tiles, by bits, as
/// `[complex, real][double, single][single-buffer, chunked]` variants.
const TILE_SHADERS: [(u32, AmplitudeVariants); 3] = [
    (
        10,
        [
            [
                [spirv!("tile_0_0_0_10"), spirv!("tile_1_0_0_10")],
                [spirv!("tile_0_1_0_10"), spirv!("tile_1_1_0_10")],
            ],
            [
                [spirv!("tile_0_0_1_10"), spirv!("tile_1_0_1_10")],
                [spirv!("tile_0_1_1_10"), spirv!("tile_1_1_1_10")],
            ],
        ],
    ),
    (
        11,
        [
            [
                [spirv!("tile_0_0_0_11"), spirv!("tile_1_0_0_11")],
                [spirv!("tile_0_1_0_11"), spirv!("tile_1_1_0_11")],
            ],
            [
                [spirv!("tile_0_0_1_11"), spirv!("tile_1_0_1_11")],
                [spirv!("tile_0_1_1_11"), spirv!("tile_1_1_1_11")],
            ],
        ],
    ),
    (
        12,
        [
            [
                [spirv!("tile_0_0_0_12"), spirv!("tile_1_0_0_12")],
                [spirv!("tile_0_1_0_12"), spirv!("tile_1_1_0_12")],
            ],
            [
                [spirv!("tile_0_0_1_12"), spirv!("tile_1_0_1_12")],
                [spirv!("tile_0_1_1_12"), spirv!("tile_1_1_1_12")],
            ],
        ],
    ),
];

/// The MPS contraction kernels (`mps_*.comp`), which take every buffer by
/// device address in their push constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MpsKernel {
    /// Batched, strided complex matrix product.
    Gemm = 0,
    /// MPO channels and physical indices mixed by a sparse table.
    Mix = 1,
    /// Sum of the partial products of a k-split `Gemm`.
    Sum = 2,
    /// Dot products and vector updates of a Lanczos recurrence.
    Krylov = 3,
    /// Column steps of a blocked Householder QR.
    Qr = 4,
    /// Block reflector `−T†` of a Householder QR panel (`mps_qr_t.comp`).
    QrT = 5,
    /// Grouped products of blocks, in 8×8 output tiles.
    BlockGemm8 = 6,
    /// Grouped products of blocks, in 16×16 output tiles.
    BlockGemm16 = 7,
    /// Sums of scaled blocks into disjoint segments.
    BlockMix = 8,
}

const MPS_SHADERS: [SpirvBytes; 9] = [
    spirv!("mps_gemm"),
    spirv!("mps_mix"),
    spirv!("mps_sum"),
    spirv!("mps_krylov"),
    spirv!("mps_qr"),
    spirv!("mps_qr_t"),
    spirv!("mps_bgemm_8"),
    spirv!("mps_bgemm_16"),
    spirv!("mps_bmix"),
];

/// Continuous-variable (qumode) GPU compute kernels (`cv_*.comp`), using the
/// same push-constant buffer-device-address layout as [`MpsKernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CvKernel {
    /// Exact double-precision Glynn Gray-code permanent, `n <= 20` (`cv_perm_20`).
    Permanent20 = 0,
    /// Exact double-precision Glynn Gray-code permanent, `n <= 24` (`cv_perm_24`).
    Permanent24 = 1,
    /// Exact double-precision Glynn Gray-code permanent, `n <= 28` (`cv_perm_28`).
    Permanent28 = 2,
    /// In-place 1-mode / 2-mode diagonal phase gate (`cv_fock_diag.comp`).
    FockDiag = 3,
    /// Dense 1-mode Fock gate (`cv_fock_1mode.comp`).
    Fock1Mode = 4,
    /// Block-sparse or dense 2-mode Fock gate (`cv_fock_2mode.comp`).
    Fock2Mode = 5,
    /// Parallel norm / photon-number reduction (`cv_fock_reduce.comp`).
    FockReduce = 6,
}

const CV_SHADERS: [SpirvBytes; 7] = [
    spirv!("cv_perm_20"),
    spirv!("cv_perm_24"),
    spirv!("cv_perm_28"),
    spirv!("cv_fock_diag"),
    spirv!("cv_fock_1mode"),
    spirv!("cv_fock_2mode"),
    spirv!("cv_fock_reduce"),
];

/// Push-constant bytes of the MPS kernels' layout (Vulkan's guaranteed
/// minimum).
pub(crate) const MPS_PUSH_BYTES: u32 = 128;

/// Storage-buffer bindings in the descriptor set (see `create_objects`).
const BINDINGS: u32 = 6;

/// Workgroups in an expectation-value dispatch, so each one writes at most
/// this many partial sums.
pub(crate) const REDUCTION_GROUPS: u32 = 1024;

/// Largest tile to use when the device allows it. Smaller tiles mean more
/// workgroups resident at once; on an RX 9060 XT, 10-qubit tiles beat 11
/// and 12 by 10–50%, and 10 fits Vulkan's guaranteed 16 KiB of shared
/// memory, so every device can use it.
const PREFERRED_TILE_BITS: u32 = 10;

/// The preference on NVIDIA GPUs, where larger tiles (fewer passes) win:
/// on an RTX 4090, 11-qubit tiles ran 28-qubit circuits 1.5–3× faster and
/// 26-qubit ones up to 1.35× faster. 12 doesn't fit its 48 KiB.
const NVIDIA_TILE_BITS: u32 = 11;

/// PCI vendor ID of NVIDIA.
const NVIDIA: u32 = 0x10de;

/// Threads per workgroup, as declared in `shaders/common.glsl`.
pub(crate) const WORKGROUP: u32 = 256;
/// Workgroups per dispatch; shaders loop over any remaining work.
pub(crate) const MAX_GROUPS: u32 = 65_535;

/// Push constants shared by every statevector kernel (see `shaders/common.glsl`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Push {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub units: u64,
    pub offset: u32,
    /// Amplitudes per state buffer, as a power of two (chunked kernels).
    pub chunk_bits: u32,
    /// State qubit count (used by tiled kernels to compute `outside` mask).
    pub n_qubits: u32,
    pub _pad: u32,
}

impl Push {
    fn bytes(&self) -> PushBuf<48> {
        PushBuf::<48>::default()
            .u64(self.a)
            .u64(self.b)
            .u64(self.c)
            .u64(self.units)
            .u32(self.offset)
            .u32(self.chunk_bits)
            .u32(self.n_qubits)
            .u32(self._pad)
    }
}

/// Stack-allocated Vulkan push-constant builder (zero heap allocation, zero
/// `unsafe`).
pub(crate) struct PushBuf<const N: usize = 128> {
    buf: [u8; N],
    len: usize,
}

impl PushBuf {
    /// An empty push-constant buffer of Vulkan's guaranteed 128-byte size.
    pub(crate) const fn new() -> Self {
        Self {
            buf: [0; 128],
            len: 0,
        }
    }
}

impl<const N: usize> Default for PushBuf<N> {
    fn default() -> Self {
        Self {
            buf: [0; N],
            len: 0,
        }
    }
}

impl<const N: usize> PushBuf<N> {
    fn push_bytes(&mut self, bytes: &[u8]) {
        let end = self.len + bytes.len();
        assert!(end <= N, "push constants exceed {N} bytes");
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
    }

    /// Append a 32-bit unsigned integer.
    pub(crate) fn u32(mut self, v: u32) -> Self {
        self.push_bytes(&v.to_ne_bytes());
        self
    }

    /// Append a 64-bit unsigned integer (or device address) as `(lo, hi)` `u32` words.
    pub(crate) fn u64(mut self, v: u64) -> Self {
        self.push_bytes(&(v as u32).to_ne_bytes());
        self.push_bytes(&((v >> 32) as u32).to_ne_bytes());
        self
    }

    /// Append a 64-bit float.
    #[allow(dead_code)]
    pub(crate) fn f64(mut self, v: f64) -> Self {
        self.push_bytes(&v.to_ne_bytes());
        self
    }

    /// Append a 32-bit float.
    #[allow(dead_code)]
    pub(crate) fn f32(mut self, v: f32) -> Self {
        self.push_bytes(&v.to_ne_bytes());
        self
    }

    /// Append each `usize` as a 32-bit unsigned integer.
    pub(crate) fn u32s(mut self, values: &[usize]) -> Self {
        for &v in values {
            let v = u32::try_from(v).expect("shader dimension fits in 32 bits");
            self.push_bytes(&v.to_ne_bytes());
        }
        self
    }

    /// The written push-constant bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

mod pod_sealed {
    pub(crate) trait Sealed {}
    impl Sealed for num_complex::Complex64 {}
    impl Sealed for f64 {}
    impl Sealed for u32 {}
}

/// Marker trait for padding-free types safely viewable as raw bytes.
pub(crate) trait PodBytes: Copy + pod_sealed::Sealed {}
impl PodBytes for num_complex::Complex64 {}
impl PodBytes for f64 {}
impl PodBytes for u32 {}

/// Reinterpret a slice of padding-free values (`Complex64`, `f64`, `u32`) as
/// raw bytes.
pub(crate) fn slice_as_bytes<T: PodBytes>(values: &[T]) -> &[u8] {
    // SAFETY: `PodBytes` is sealed and implemented only for types with no
    // uninitialised padding bytes (`Complex64` is `#[repr(C)]` two `f64`s,
    // `f64`, and `u32`); the returned slice shares `values`'s lifetime.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

/// Destroys the instance unless taken, so early errors don't leak it.
struct InstanceGuard(Option<ash::Instance>);

impl InstanceGuard {
    fn get(&self) -> &ash::Instance {
        self.0.as_ref().expect("instance present until taken")
    }
    fn take(mut self) -> ash::Instance {
        self.0.take().expect("instance present until taken")
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if let Some(instance) = self.0.take() {
            // SAFETY: nothing created from the instance is still alive.
            unsafe { instance.destroy_instance(None) };
        }
    }
}

/// Destroys all created shader modules when dropped, including on early errors.
struct ShaderModuleGuard<'a> {
    device: &'a ash::Device,
    modules: Vec<vk::ShaderModule>,
}

impl Drop for ShaderModuleGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: every module in `self.modules` was created on `self.device`
        // and is no longer referenced once pipeline creation finishes or fails.
        unsafe {
            for m in self.modules.drain(..) {
                self.device.destroy_shader_module(m, None);
            }
        }
    }
}

/// Maximum size of a cached host-visible staging buffer (64 MiB). Larger
/// transfers stream in chunks of this size rather than pinning multi-GiB
/// staging allocations on the context.
const STAGING_CAP: u64 = 64 * 1024 * 1024;

/// A Vulkan buffer and its backing memory, without an `Arc<GpuContext>` so
/// the context itself can cache staging buffers without a reference cycle.
struct RawBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    mapped: Option<*mut u8>,
    coherent: bool,
}

// SAFETY: the mapping is only written through `&mut self` or read through
// `&self` while no GPU work is in flight (submissions are waited on).
unsafe impl Send for RawBuffer {}
// SAFETY: read access through `&self` happens only while no GPU work writes to it.
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.write_at(0, bytes)
    }

    fn write_at(&mut self, byte_offset: usize, bytes: &[u8]) -> Result<(), Error> {
        let ptr = self
            .mapped
            .ok_or_else(|| Error::Gpu("attempted to write unmapped device-only buffer".into()))?;
        let fits = byte_offset
            .checked_add(bytes.len())
            .is_some_and(|end| end as u64 <= self.size);
        if !fits {
            return Err(Error::Gpu(format!(
                "GPU buffer write out of bounds: offset {byte_offset} + {} bytes exceeds {}-byte buffer",
                bytes.len(),
                self.size
            )));
        }
        // SAFETY: `byte_offset + bytes.len() <= self.size`, the mapping covers
        // `self.size` bytes, `&mut self` grants exclusive access, and no GPU
        // work is running.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(byte_offset), bytes.len()) };
        Ok(())
    }

    fn mapped(&self, device: &ash::Device, len: usize) -> Result<&[u8], Error> {
        let ptr = self
            .mapped
            .ok_or_else(|| Error::Gpu("attempted to read unmapped device-only buffer".into()))?;
        if len as u64 > self.size {
            return Err(Error::Gpu(format!(
                "GPU buffer read out of bounds: requested {len} bytes from {}-byte buffer",
                self.size
            )));
        }
        if !self.coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: the memory is mapped and the GPU has finished with it.
            unsafe { device.invalidate_mapped_memory_ranges(&range) }
                .map_err(gpu_err("reading GPU memory"))?;
        }
        // SAFETY: `len <= self.size`, the mapping covers `self.size` bytes,
        // and no GPU work is running.
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }

    fn device_address(&self, device: &ash::Device) -> u64 {
        // SAFETY: the buffer is live and was created with SHADER_DEVICE_ADDRESS.
        unsafe {
            device.get_buffer_device_address(
                &vk::BufferDeviceAddressInfo::default().buffer(self.buffer),
            )
        }
    }

    /// Destroy the Vulkan buffer and free its memory.
    ///
    /// # Safety
    /// No GPU work may still reference this buffer.
    unsafe fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: caller guarantees no GPU work still references this buffer.
        unsafe {
            if self.mapped.take().is_some() {
                device.unmap_memory(self.memory);
            }
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Reusable raw scratch buffers for CV permanent calculation, owned directly
/// by [`GpuContext`] so there is no `Arc<GpuContext>` reference cycle.
struct PermScratch {
    mat_buf: RawBuffer,
    out_buf: RawBuffer,
}

/// Exclusive access to the cached CV permanent scratch buffers on [`GpuContext`].
pub(crate) struct PermScratchLock<'a> {
    ctx: &'a GpuContext,
    guard: MutexGuard<'a, Option<PermScratch>>,
}

impl PermScratchLock<'_> {
    pub(crate) fn write_matrix(&mut self, bytes: &[u8]) {
        let res = self
            .guard
            .as_mut()
            .expect("permanent scratch allocated")
            .mat_buf
            .write(bytes);
        debug_assert!(res.is_ok(), "PermScratchLock::write_matrix failed: {res:?}");
    }

    pub(crate) fn mat_address(&self) -> u64 {
        self.guard
            .as_ref()
            .expect("permanent scratch allocated")
            .mat_buf
            .device_address(&self.ctx.device)
    }

    pub(crate) fn out_address(&self) -> u64 {
        self.guard
            .as_ref()
            .expect("permanent scratch allocated")
            .out_buf
            .device_address(&self.ctx.device)
    }

    pub(crate) fn read_out(&self, len: usize) -> Result<&[u8], Error> {
        self.guard
            .as_ref()
            .expect("permanent scratch allocated")
            .out_buf
            .mapped(&self.ctx.device, len)
    }
}

/// Exclusive access to a cached staging buffer on [`GpuContext`].
pub(crate) struct StagingLock<'a> {
    ctx: &'a GpuContext,
    guard: MutexGuard<'a, Option<RawBuffer>>,
}

impl StagingLock<'_> {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.guard.as_ref().expect("staging allocated").buffer
    }

    pub(crate) fn capacity(&self) -> u64 {
        self.guard.as_ref().expect("staging allocated").size
    }

    pub(crate) fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        let raw = self.guard.as_mut().expect("staging allocated");
        let ptr = raw.mapped.expect("host-visible staging buffer");
        assert!(
            len as u64 <= raw.size,
            "staging slice length {len} exceeds capacity {}",
            raw.size
        );
        // SAFETY: `len <= raw.size`, exclusive access via `&mut self`,
        // mapped for `raw.size` bytes, and no GPU work is running.
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }

    pub(crate) fn mapped(&self, len: usize) -> Result<&[u8], Error> {
        self.guard
            .as_ref()
            .expect("staging allocated")
            .mapped(&self.ctx.device, len)
    }
}

/// A Vulkan compute device able to run ketrs's statevector kernels.
///
/// Creating one loads the system Vulkan driver and picks a GPU, preferring
/// a discrete card and, among equals, one with 64-bit floats. Without them,
/// states are single precision (see
/// [`GpuPrecision`](super::GpuPrecision)). Share it through the returned
/// `Arc` across any number of [`GpuStatevector`](super::GpuStatevector)s.
pub struct GpuContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub(crate) device: ash::Device,
    queue: vk::Queue,
    physical: vk::PhysicalDevice,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Whether the driver reports memory budgets (`VK_EXT_memory_budget`).
    memory_budget: bool,
    max_storage_range: u64,
    /// Whether kernels can index several state buffers, for states larger
    /// than one buffer (Vulkan 1.2 buffer device addresses).
    chunks_supported: bool,
    /// Whether shaders may use 64-bit floats; otherwise only
    /// single-precision states are available.
    f64_supported: bool,
    /// Whether compute shaders support `GL_KHR_shader_subgroup_arithmetic`.
    subgroup_add: bool,
    /// Qubits per shared-memory tile, by amplitude byte width (16 B `C64`,
    /// 8 B `C32`/`f64`, 4 B `f32`) so narrower dtypes get larger tiles at the
    /// same LDS footprint.
    tile_bits_16b: u32,
    tile_bits_8b: u32,
    tile_bits_4b: u32,
    name: String,
    command_pool: vk::CommandPool,
    /// Persistent primary command buffer and fence reused across submissions
    /// under `lock`.
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pub(crate) descriptor_layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
    /// Layout of the MPS kernels: push constants only.
    mps_layout: vk::PipelineLayout,
    /// The MPS kernels in [`MpsKernel`] order; empty without 64-bit floats
    /// or buffer device addresses.
    mps_pipelines: Vec<vk::Pipeline>,
    /// The CV kernels in [`CvKernel`] order, or the reason they are
    /// unavailable (missing 64-bit float / buffer device address support or
    /// pipeline compilation failure).
    cv_pipelines: Result<Vec<vk::Pipeline>, String>,
    pub(crate) descriptor_pool: vk::DescriptorPool,
    /// Cached staging buffers for host <-> device transfers, capped at
    /// [`STAGING_CAP`]. Always locked *before* `lock`.
    upload_staging: Mutex<Option<RawBuffer>>,
    download_staging: Mutex<Option<RawBuffer>>,
    /// Cached scratch buffers for CV permanent calculations. Always locked
    /// *before* `lock`.
    perm_scratch: Mutex<Option<PermScratch>>,
    /// Serialises the command pool, descriptor pool and queue, which Vulkan
    /// requires to be externally synchronised.
    pub(crate) lock: Mutex<()>,
}

// SAFETY: Vulkan handles are plain identifiers; every use that Vulkan
// requires to be externally synchronised happens under `lock`.
unsafe impl Send for GpuContext {}
// SAFETY: all Vulkan operations requiring external synchronisation happen under `lock`.
unsafe impl Sync for GpuContext {}

impl GpuContext {
    /// Load Vulkan and open the best compute device: discrete GPUs first,
    /// and among those, ones with 64-bit floats.
    pub fn new() -> Result<Arc<Self>, Error> {
        let (entry, instance, physical, family) = Self::open_device()?;
        Self::from_opened(entry, instance, physical, family)
    }

    fn from_opened(
        entry: ash::Entry,
        instance: InstanceGuard,
        physical: vk::PhysicalDevice,
        family: u32,
    ) -> Result<Arc<Self>, Error> {
        // SAFETY: plain queries on a valid physical device.
        let (props, memory) = unsafe {
            (
                instance.get().get_physical_device_properties(physical),
                instance
                    .get()
                    .get_physical_device_memory_properties(physical),
            )
        };
        // SAFETY: device_name is a NUL-terminated array filled by the driver.
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        // SAFETY: plain query on a valid physical device.
        let f64_supported = unsafe { instance.get().get_physical_device_features(physical) }
            .shader_float64
            == vk::TRUE;
        let features = vk::PhysicalDeviceFeatures::default().shader_float64(f64_supported);
        let chunks_supported = {
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut v12);
            // SAFETY: plain query on a Vulkan 1.2 device.
            unsafe {
                instance
                    .get()
                    .get_physical_device_features2(physical, &mut all)
            };
            v12.buffer_device_address == vk::TRUE
        };
        // SAFETY: plain query on a valid physical device.
        let device_exts = unsafe {
            instance
                .get()
                .enumerate_device_extension_properties(physical)
        }
        .unwrap_or_default();
        let has_ext = |name: &CStr| {
            device_exts
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(name))
        };
        let memory_budget = has_ext(c"VK_EXT_memory_budget");
        let mut extensions = Vec::new();
        if memory_budget {
            extensions.push(c"VK_EXT_memory_budget".as_ptr());
        }
        // Per the Vulkan spec, devices advertising VK_KHR_portability_subset
        // (such as MoltenVK on macOS) require enabling it at device creation.
        if has_ext(c"VK_KHR_portability_subset") {
            extensions.push(c"VK_KHR_portability_subset".as_ptr());
        }
        let mut v12 =
            vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(chunks_supported);
        let subgroup_add = {
            let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup);
            // SAFETY: plain query on a Vulkan 1.2 device.
            unsafe {
                instance
                    .get()
                    .get_physical_device_properties2(physical, &mut props2)
            };
            subgroup
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                && subgroup.supported_operations.contains(
                    vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC,
                )
                && subgroup.subgroup_size >= 4
                && subgroup.subgroup_size <= WORKGROUP
        };
        let (tile_bits_16b, tile_bits_8b, tile_bits_4b) =
            choose_tile_bits(props.limits.max_compute_shared_memory_size, props.vendor_id);
        // SAFETY: the chosen device supports these features, extensions and
        // the family.
        let device = unsafe {
            instance.get().create_device(
                physical,
                &vk::DeviceCreateInfo::default()
                    .queue_create_infos(&queue_info)
                    .enabled_features(&features)
                    .enabled_extension_names(&extensions)
                    .push_next(&mut v12),
                None,
            )
        }
        .map_err(gpu_err("creating Vulkan device"))?;

        // From here on, Drop cleans up whatever has been created.
        let mut ctx = GpuContext {
            _entry: entry,
            // SAFETY: the family was requested with one queue.
            queue: unsafe { device.get_device_queue(family, 0) },
            instance: instance.take(),
            device,
            physical,
            memory,
            memory_budget,
            max_storage_range: props.limits.max_storage_buffer_range as u64,
            chunks_supported,
            f64_supported,
            subgroup_add,
            tile_bits_16b,
            tile_bits_8b,
            tile_bits_4b,
            name,
            command_pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            descriptor_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipelines: Vec::new(),
            mps_layout: vk::PipelineLayout::null(),
            mps_pipelines: Vec::new(),
            cv_pipelines: Err(
                "GPU lacks 64-bit float or buffer-device-address support for CV kernels".into(),
            ),
            descriptor_pool: vk::DescriptorPool::null(),
            upload_staging: Mutex::new(None),
            download_staging: Mutex::new(None),
            perm_scratch: Mutex::new(None),
            lock: Mutex::new(()),
        };
        ctx.create_objects(family)?;
        Ok(Arc::new(ctx))
    }

    /// Create a Vulkan 1.2 instance, enabling portability enumeration when
    /// the loader or driver supports it (needed for MoltenVK on macOS).
    fn create_instance(entry: &ash::Entry) -> Result<InstanceGuard, Error> {
        let app = vk::ApplicationInfo::default()
            .application_name(c"ketrs")
            .api_version(vk::API_VERSION_1_2);
        // SAFETY: plain query on a loaded Vulkan entry.
        let portability = unsafe { entry.enumerate_instance_extension_properties(None) }
            .unwrap_or_default()
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(c"VK_KHR_portability_enumeration"));
        let portability_ext = [c"VK_KHR_portability_enumeration".as_ptr()];
        let mut info = vk::InstanceCreateInfo::default().application_info(&app);
        if portability {
            info = info
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR)
                .enabled_extension_names(&portability_ext);
        }
        // SAFETY: valid create info; the guard destroys the instance on error.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(gpu_err("creating Vulkan instance"))?;
        Ok(InstanceGuard(Some(instance)))
    }

    /// Load Vulkan, create an instance, and pick a compute device.
    ///
    /// On macOS, tries the default Vulkan loader first, then `$VULKAN_SDK`,
    /// a bundled `libMoltenVK.dylib` next to this binary/extension, and
    /// standard Homebrew / system loader and MoltenVK paths; if a loader
    /// finds no device (e.g. installed without an ICD), falls through to
    /// the next candidate.
    #[cfg(target_os = "macos")]
    fn open_device() -> Result<(ash::Entry, InstanceGuard, vk::PhysicalDevice, u32), Error> {
        let mut last_err = None;
        for candidate in macos_vulkan_candidates() {
            // SAFETY: loads a system or bundled Vulkan / MoltenVK dylib;
            // failure is caught and tried against the next candidate.
            let entry = match &candidate {
                None => unsafe { ash::Entry::load() },
                Some(path) => unsafe { ash::Entry::load_from(path) },
            };
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    if last_err.is_none() {
                        last_err = Some(Error::Gpu(format!("no Vulkan driver found: {e}")));
                    }
                    continue;
                }
            };
            match Self::create_instance(&entry)
                .and_then(|inst| Self::pick_device(inst.get()).map(|(p, f)| (inst, p, f)))
            {
                Ok((inst, physical, family)) => return Ok((entry, inst, physical, family)),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| Error::Gpu("no Vulkan driver found".into())))
    }

    #[cfg(not(target_os = "macos"))]
    fn open_device() -> Result<(ash::Entry, InstanceGuard, vk::PhysicalDevice, u32), Error> {
        // SAFETY: loads the system Vulkan library; failure is reported.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| Error::Gpu(format!("no Vulkan driver found: {e}")))?;
        let instance = Self::create_instance(&entry)?;
        let (physical, family) = Self::pick_device(instance.get())?;
        Ok((entry, instance, physical, family))
    }

    /// The best Vulkan 1.2 compute device: discrete first, preferring 64-bit
    /// floats among equal device types.
    fn pick_device(instance: &ash::Instance) -> Result<(vk::PhysicalDevice, u32), Error> {
        // SAFETY: plain queries on a valid instance.
        let physicals =
            unsafe { instance.enumerate_physical_devices() }.map_err(gpu_err("listing GPUs"))?;
        let mut best: Option<(vk::PhysicalDevice, u32, u32)> = None;
        for p in physicals {
            // SAFETY: plain queries on a valid physical device enumerated from `instance`.
            let (features, props, families) = unsafe {
                (
                    instance.get_physical_device_features(p),
                    instance.get_physical_device_properties(p),
                    instance.get_physical_device_queue_family_properties(p),
                )
            };
            let Some(family) = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            if props.api_version < vk::API_VERSION_1_2
                || props.limits.max_per_stage_descriptor_storage_buffers < BINDINGS
                || props.limits.max_descriptor_set_storage_buffers < BINDINGS
            {
                continue;
            }
            let rank = 2 * match props.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                _ => 0,
            } + u32::from(features.shader_float64 == vk::TRUE);
            let Ok(family) = u32::try_from(family) else {
                continue;
            };
            if best.is_none_or(|(_, _, r)| rank > r) {
                best = Some((p, family, rank));
            }
        }
        best.map(|(p, f, _)| (p, f))
            .ok_or_else(|| Error::Gpu("no Vulkan 1.2 compute device".into()))
    }

    fn create_objects(&mut self, family: u32) -> Result<(), Error> {
        let d = &self.device;
        // SAFETY: valid create infos on a live device; every object is stored
        // on `self` immediately so Drop can destroy it.
        unsafe {
            self.command_pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(gpu_err("creating command pool"))?;

            self.cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(gpu_err("allocating command buffer"))?[0];
            self.fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(gpu_err("creating fence"))?;

            // 0: the state (its first chunk); 1: parameters; 2: reduction
            // output; 3: a partner state, for kernels combining two states;
            // 4 and 5: the device addresses of the state's and partner's
            // chunks, for chunked kernels.
            let bindings: Vec<_> = (0..BINDINGS)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            self.descriptor_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(gpu_err("creating descriptor layout"))?;

            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(size_of::<Push>() as u32)];
            let layouts = [self.descriptor_layout];
            self.pipeline_layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&push),
                    None,
                )
                .map_err(gpu_err("creating pipeline layout"))?;

            let cache = d
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .map_err(gpu_err("creating pipeline cache"))?;

            let build_pipelines = (|| -> Result<(), Error> {
                let sg = self.subgroup_add as usize;
                let find_tile = |bits: u32| {
                    TILE_SHADERS
                        .iter()
                        .find(|(b, _)| *b == bits)
                        .expect("a compiled tile size")
                        .1
                };
                let tile_16b = find_tile(self.tile_bits_16b);
                let tile_8b = find_tile(self.tile_bits_8b);
                let tile_4b = find_tile(self.tile_bits_4b);
                // `[complex, real][double, single][single-buffer, chunked]`
                let tile: AmplitudeVariants = [
                    [tile_16b[0][0], tile_8b[0][1]],
                    [tile_8b[1][0], tile_4b[1][1]],
                ];
                let amplitude_shaders: [AmplitudeVariants; AMPLITUDE_KERNELS.len()] = [
                    PLAIN_SHADERS[0],
                    PLAIN_SHADERS[1],
                    PLAIN_SHADERS[2],
                    PLAIN_SHADERS[3],
                    REDUCTION_SHADERS[0][sg],
                    REDUCTION_SHADERS[1][sg],
                    REDUCTION_SHADERS[2][sg],
                    REDUCTION_SHADERS[3][sg],
                    REDUCTION_SHADERS[4][sg],
                    tile,
                ];
                let mut active_indices = Vec::with_capacity(TOTAL_PIPELINES);
                let mut active_spvs: Vec<SpirvBytes> = Vec::with_capacity(TOTAL_PIPELINES);
                for (kernel, variants) in AMPLITUDE_KERNELS.into_iter().zip(amplitude_shaders) {
                    for (r, prec_pair) in variants.into_iter().enumerate() {
                        let real = r == 1;
                        for (s, layout_pair) in prec_pair.into_iter().enumerate() {
                            let single = s == 1;
                            if !single && !self.f64_supported {
                                continue;
                            }
                            for (c, spv) in layout_pair.into_iter().enumerate() {
                                let chunked = c == 1;
                                if chunked && !self.chunks_supported {
                                    continue;
                                }
                                active_indices.push(pipeline_index(kernel, chunked, single, real));
                                active_spvs.push(spv);
                            }
                        }
                    }
                }
                for (s, spv) in LANCZOS_SHADERS[sg].into_iter().enumerate() {
                    let single = s == 1;
                    if !single && !self.f64_supported {
                        continue;
                    }
                    active_indices.push(pipeline_index(Kernel::Lanczos, false, single, false));
                    active_spvs.push(spv);
                }
                self.pipelines = vec![vk::Pipeline::null(); TOTAL_PIPELINES];
                let created = self.compute_pipelines(cache, &active_spvs, self.pipeline_layout)?;
                for (index, pipeline) in active_indices.into_iter().zip(created) {
                    self.pipelines[index] = pipeline;
                }

                if self.f64_supported && self.chunks_supported {
                    let push = [vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .offset(0)
                        .size(MPS_PUSH_BYTES)];
                    self.mps_layout = self
                        .device
                        .create_pipeline_layout(
                            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push),
                            None,
                        )
                        .map_err(gpu_err("creating pipeline layout"))?;
                    self.mps_pipelines =
                        self.compute_pipelines(cache, &MPS_SHADERS, self.mps_layout)?;
                    // CV pipelines are optional: a compilation failure on an exotic
                    // driver disables CV GPU kernels without impacting qubit GPU use,
                    // while retaining the error for callers that request CV kernels.
                    self.cv_pipelines = self
                        .compute_pipelines(cache, &CV_SHADERS, self.mps_layout)
                        .map_err(|e| format!("compiling CV GPU pipelines failed: {e}"));
                }
                Ok(())
            })();
            self.device.destroy_pipeline_cache(cache, None);
            build_pipelines?;

            let d = &self.device;

            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(BINDINGS * 1024)];
            self.descriptor_pool = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(1024)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(gpu_err("creating descriptor pool"))?;
        }
        Ok(())
    }

    /// Compile a batch of compute pipelines from SPIR-V with entry point `main`,
    /// sharing `cache`.
    fn compute_pipelines(
        &self,
        cache: vk::PipelineCache,
        spvs: &[SpirvBytes],
        layout: vk::PipelineLayout,
    ) -> Result<Vec<vk::Pipeline>, Error> {
        if spvs.is_empty() {
            return Ok(Vec::new());
        }
        let d = &self.device;
        let mut guard = ShaderModuleGuard {
            device: d,
            modules: Vec::with_capacity(spvs.len()),
        };
        for &spv in spvs {
            let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))
                .map_err(|e| Error::Gpu(format!("reading SPIR-V: {e}")))?;
            // SAFETY: valid SPIR-V code on a live device; `guard` destroys every module on exit.
            let module = unsafe {
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            }
            .map_err(gpu_err("creating shader module"))?;
            guard.modules.push(module);
        }
        let infos: Vec<_> = guard
            .modules
            .iter()
            .map(|&module| {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(module)
                    .name(c"main");
                vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)
            })
            .collect();
        // SAFETY: valid pipeline create infos referencing live shader modules and layout.
        let result = unsafe { d.create_compute_pipelines(cache, &infos, None) };
        drop(guard);
        match result {
            Ok(pipes) => Ok(pipes),
            Err((partial, e)) => {
                // SAFETY: destroying pipelines from a failed batch creation.
                unsafe {
                    for p in partial {
                        d.destroy_pipeline(p, None);
                    }
                }
                Err(gpu_err("creating compute pipeline")(e))
            }
        }
    }

    /// Whether the MPS kernels are available: they need 64-bit floats and
    /// buffer device addresses.
    pub fn supports_mps(&self) -> bool {
        !self.mps_pipelines.is_empty()
    }

    /// Record one dispatch of an MPS kernel with the given push constants
    /// (at most [`MPS_PUSH_BYTES`]).
    pub(crate) fn mps_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        kernel: MpsKernel,
        push: &[u8],
        groups: [u32; 3],
    ) {
        debug_assert!(push.len() <= MPS_PUSH_BYTES as usize);
        // SAFETY: recording into a command buffer in the recording state,
        // with a pipeline and layout of this context.
        unsafe {
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.mps_pipelines[kernel as usize],
            );
            self.device.cmd_push_constants(
                cmd,
                self.mps_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
            self.device
                .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        }
    }

    /// Whether the CV GPU kernels (Fock statevector and permanent) are
    /// available: they require 64-bit floats, buffer device addresses, and
    /// successful CV pipeline compilation.
    pub fn supports_cv(&self) -> bool {
        self.cv_pipelines.as_ref().is_ok_and(|p| !p.is_empty())
    }

    /// Return `Ok(())` if CV GPU kernels are available, or an [`Error::Gpu`]
    /// explaining why they are not (missing device features or pipeline
    /// compilation error).
    pub(crate) fn require_cv(&self) -> Result<(), Error> {
        match &self.cv_pipelines {
            Ok(p) if !p.is_empty() => Ok(()),
            Ok(_) => Err(Error::Gpu("CV GPU pipelines were not initialized".into())),
            Err(msg) => Err(Error::Gpu(msg.clone())),
        }
    }

    /// Record one dispatch of a CV compute kernel with push constants
    /// (at most [`MPS_PUSH_BYTES`]).
    pub(crate) fn cv_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        kernel: CvKernel,
        push: &[u8],
        groups: [u32; 3],
    ) {
        debug_assert!(push.len() <= MPS_PUSH_BYTES as usize);
        let pipelines = self
            .cv_pipelines
            .as_ref()
            .expect("CV pipelines checked before dispatch");
        // SAFETY: recording into a command buffer in the recording state,
        // with a pipeline and layout of this context.
        unsafe {
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines[kernel as usize],
            );
            self.device.cmd_push_constants(
                cmd,
                self.mps_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
            self.device
                .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        }
    }

    /// The GPU's name, as reported by the driver.
    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// Qubits per shared-memory tile for `precision`: narrower amplitude types
    /// get larger tiles at the same LDS footprint per workgroup.
    pub(crate) fn tile_bits(&self, precision: super::GpuPrecision) -> u32 {
        match precision {
            super::GpuPrecision::Double => self.tile_bits_16b,
            super::GpuPrecision::Single | super::GpuPrecision::RealDouble => self.tile_bits_8b,
            super::GpuPrecision::RealSingle => self.tile_bits_4b,
        }
    }

    /// An error if `bytes` more of memory type `kind` would exceed this
    /// process's budget, as the driver reports it, while other processes
    /// hold a noticeable share (over 1/16) of the heap. Overcommitting the
    /// GPU alone works: the driver moves this process's idle buffers to
    /// system memory. With other processes on the same GPU, an allocation
    /// past the budget can succeed only for later command submissions to
    /// fail and the device to be lost in every process (as with radv), which
    /// none can recover from.
    fn check_budget(&self, kind: u32, bytes: u64) -> Result<(), Error> {
        if !self.memory_budget {
            return Ok(());
        }
        let heap = self.memory.memory_types[kind as usize].heap_index as usize;
        let size = self.memory.memory_heaps[heap].size;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: plain query on a valid physical device supporting the
        // extension.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.physical, &mut props)
        };
        let (limit, used) = (budget.heap_budget[heap], budget.heap_usage[heap]);
        if past_shared_budget(size, limit, used, bytes) {
            return Err(Error::Gpu(format!(
                "not enough GPU memory: {} MiB more needed, {} MiB left of this process's \
                 {} MiB budget (other processes use {} MiB of the GPU's {} MiB)",
                bytes >> 20,
                limit.saturating_sub(used) >> 20,
                limit >> 20,
                size.saturating_sub(limit) >> 20,
                size >> 20
            )));
        }
        Ok(())
    }

    /// The pipeline for `kernel`, in its chunked variant if `chunked`,
    /// single-precision variant if `single`, and real-amplitude variant if
    /// `real`.
    pub(crate) fn pipeline(
        &self,
        kernel: Kernel,
        chunked: bool,
        single: bool,
        real: bool,
    ) -> vk::Pipeline {
        self.pipelines[pipeline_index(kernel, chunked, single, real)]
    }

    /// Whether the device has 64-bit floats, so double-precision states.
    pub fn supports_f64(&self) -> bool {
        self.f64_supported
    }

    /// Whether states may span several buffers.
    pub(crate) fn chunks_supported(&self) -> bool {
        self.chunks_supported
    }

    /// The most amplitudes of `bytes` each one state buffer may hold, as a
    /// power of two, within the device's storage-buffer range.
    pub(crate) fn max_chunk_bits(&self, bytes: u64) -> u32 {
        let mut bits = 0;
        while bytes << (bits + 1) <= self.max_storage_range && bits < 31 {
            bits += 1;
        }
        bits
    }

    pub(crate) fn push_constants(&self, cmd: vk::CommandBuffer, push: &Push) {
        let buf = push.bytes();
        // SAFETY: the layout declares exactly this range.
        unsafe {
            self.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                buf.bytes(),
            )
        }
    }

    /// Record a copy of `size` bytes from offset 0 of `src` to offset 0 of `dst`.
    pub(crate) fn cmd_copy_buffer(
        &self,
        cmd: vk::CommandBuffer,
        src: vk::Buffer,
        dst: vk::Buffer,
        size: u64,
    ) {
        self.cmd_copy_buffer_at(cmd, (src, 0), (dst, 0), size);
    }

    /// Record a copy of `size` bytes from `src = (buffer, byte_offset)` to
    /// `dst = (buffer, byte_offset)`.
    pub(crate) fn cmd_copy_buffer_at(
        &self,
        cmd: vk::CommandBuffer,
        (src, src_offset): (vk::Buffer, u64),
        (dst, dst_offset): (vk::Buffer, u64),
        size: u64,
    ) {
        let region = [vk::BufferCopy::default()
            .src_offset(src_offset)
            .dst_offset(dst_offset)
            .size(size)];
        // SAFETY: recording into a command buffer in the recording state; callers
        // ensure `src` and `dst` cover the copied byte ranges.
        unsafe { self.device.cmd_copy_buffer(cmd, src, dst, &region) };
    }

    /// Record commands with `record`, submit them and wait for completion.
    pub(crate) fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<(), Error> {
        let _guard = self.lock.lock().expect("GPU lock poisoned");
        let d = &self.device;
        let cmd = self.cmd;
        let fence = self.fence;
        // SAFETY: `cmd`, `fence` and `queue` are externally synchronised by
        // `lock`, and every submission waits on `fence` before returning.
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(gpu_err("resetting command buffer"))?;
            d.reset_fences(&[fence])
                .map_err(gpu_err("resetting fence"))?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(gpu_err("recording commands"))?;
            record(cmd);
            d.end_command_buffer(cmd)
                .map_err(gpu_err("recording commands"))?;
            let cmds = [cmd];
            d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )
            .map_err(gpu_err("running GPU commands"))?;
            if let Err(e) = d.wait_for_fences(&[fence], true, u64::MAX) {
                let _ = d.device_wait_idle();
                return Err(gpu_err("running GPU commands")(e));
            }
            Ok(())
        }
    }

    /// A barrier making one dispatch's writes visible to the next, with access
    /// flags matching the source and destination pipeline stages.
    pub(crate) fn barrier(
        &self,
        cmd: vk::CommandBuffer,
        src: vk::PipelineStageFlags,
        dst: vk::PipelineStageFlags,
    ) {
        let mut src_access = vk::AccessFlags::empty();
        if src.contains(vk::PipelineStageFlags::COMPUTE_SHADER) {
            src_access |= vk::AccessFlags::SHADER_WRITE;
        }
        if src.contains(vk::PipelineStageFlags::TRANSFER) {
            src_access |= vk::AccessFlags::TRANSFER_WRITE;
        }
        let mut dst_access = vk::AccessFlags::empty();
        if dst.contains(vk::PipelineStageFlags::COMPUTE_SHADER) {
            dst_access |= vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        }
        if dst.contains(vk::PipelineStageFlags::TRANSFER) {
            dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
        }
        let barrier = [vk::MemoryBarrier::default()
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)];
        // SAFETY: recording into a command buffer in the recording state.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd,
                src,
                dst,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            )
        }
    }

    /// Lock and grow (up to [`STAGING_CAP`]) the reusable upload staging buffer.
    pub(crate) fn upload_staging(&self, bytes: u64) -> Result<StagingLock<'_>, Error> {
        self.acquire_staging(
            &self.upload_staging,
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Memory::HostStaging,
        )
    }

    /// Lock and grow (up to [`STAGING_CAP`]) the reusable download staging buffer.
    pub(crate) fn download_staging(&self, bytes: u64) -> Result<StagingLock<'_>, Error> {
        self.acquire_staging(
            &self.download_staging,
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            Memory::Download,
        )
    }

    /// Lock and allocate (or grow) the reusable scratch buffers for CV
    /// permanent calculations.
    pub(crate) fn perm_scratch(
        &self,
        mat_bytes: u64,
        out_bytes: u64,
    ) -> Result<PermScratchLock<'_>, Error> {
        let mut guard = self
            .perm_scratch
            .lock()
            .expect("permanent scratch lock poisoned");
        let fits = guard
            .as_ref()
            .is_some_and(|s| s.mat_buf.size >= mat_bytes && s.out_buf.size >= out_bytes);
        if !fits {
            let usage =
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let mut mat_buf = self.allocate_raw(mat_bytes, usage, Memory::Upload)?;
            let out_buf = match self.allocate_raw(out_bytes, usage, Memory::Download) {
                Ok(b) => b,
                Err(e) => {
                    // SAFETY: `mat_buf` was never submitted to the GPU.
                    unsafe { mat_buf.destroy(&self.device) };
                    return Err(e);
                }
            };
            if let Some(mut old) = guard.take() {
                // SAFETY: all submissions are waited on and we hold the mutex.
                unsafe {
                    old.mat_buf.destroy(&self.device);
                    old.out_buf.destroy(&self.device);
                }
            }
            *guard = Some(PermScratch { mat_buf, out_buf });
        }
        Ok(PermScratchLock { ctx: self, guard })
    }

    fn acquire_staging<'a>(
        &'a self,
        slot: &'a Mutex<Option<RawBuffer>>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        memory: Memory,
    ) -> Result<StagingLock<'a>, Error> {
        let mut guard = slot.lock().expect("staging lock poisoned");
        let needed = bytes.clamp(16, STAGING_CAP);
        let fits = guard.as_ref().is_some_and(|b| b.size >= needed);
        if !fits {
            let target = needed.max(4096).next_power_of_two().min(STAGING_CAP);
            if let Some(mut old) = guard.take() {
                // SAFETY: all submissions are waited on and we hold the mutex.
                unsafe { old.destroy(&self.device) };
            }
            *guard = Some(self.allocate_raw(target, usage, memory)?);
        }
        Ok(StagingLock { ctx: self, guard })
    }

    fn allocate_raw(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        memory: Memory,
    ) -> Result<RawBuffer, Error> {
        use vk::MemoryPropertyFlags as F;
        let d = &self.device;
        // Acceptable `(required, forbidden)` property sets, best first.
        // `Upload` prefers ReBAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`)
        // so shader-read storage buffers avoid PCIe; `HostStaging` prefers
        // system RAM (no `DEVICE_LOCAL`) so large `TRANSFER_SRC` staging buffers
        // never pin a small-BAR VRAM heap or force multi-threaded CPU writes
        // into uncached WC PCIe memory, falling back to any coherent
        // host-visible type on UMA/integrated GPUs.
        let choices: &[(F, F)] = match memory {
            Memory::Device => &[(F::DEVICE_LOCAL, F::empty())],
            Memory::Upload => &[
                (
                    F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT,
                    F::empty(),
                ),
                (F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL),
            ],
            Memory::HostStaging => &[
                (F::HOST_VISIBLE | F::HOST_COHERENT, F::DEVICE_LOCAL),
                (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            ],
            Memory::Download => &[
                (
                    F::HOST_VISIBLE | F::HOST_CACHED | F::HOST_COHERENT,
                    F::empty(),
                ),
                (F::HOST_VISIBLE | F::HOST_CACHED, F::empty()),
                (F::HOST_VISIBLE | F::HOST_COHERENT, F::empty()),
            ],
        };
        let host = memory != Memory::Device;
        // SAFETY: valid create infos; failures release what was created.
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size.max(16))
                        .usage(usage)
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(gpu_err("creating buffer"))?;
            let req = d.get_buffer_memory_requirements(buffer);
            let mut flags_info = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);

            let mut allocated: Option<(vk::DeviceMemory, u32)> = None;
            let mut last_err: Option<Error> = None;
            for &(required, forbidden) in choices {
                let Some(kind) = self.memory_type(req.memory_type_bits, required, forbidden) else {
                    continue;
                };
                let is_rebar_upload =
                    memory == Memory::Upload && required.contains(F::DEVICE_LOCAL);
                let heap = self.memory.memory_types[kind as usize].heap_index as usize;
                if is_rebar_upload && self.memory.memory_heaps[heap].size < req.size {
                    // Small BAR (e.g. 256 MiB): fall through to system RAM.
                    continue;
                }
                if (memory == Memory::Device || is_rebar_upload)
                    && let Err(e) = self.check_budget(kind, req.size)
                {
                    if is_rebar_upload {
                        continue;
                    }
                    d.destroy_buffer(buffer, None);
                    return Err(e);
                }
                let mut info = vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(kind);
                if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                    info = info.push_next(&mut flags_info);
                }
                match d.allocate_memory(&info, None) {
                    Ok(m) => {
                        allocated = Some((m, kind));
                        break;
                    }
                    Err(e) => {
                        last_err = Some(Error::Gpu(format!(
                            "allocating {} MiB of GPU memory: {e}",
                            size >> 20
                        )));
                        // If a ReBAR allocation failed (e.g. BAR full), fall back
                        // to regular host-visible memory; otherwise stop.
                        if !is_rebar_upload {
                            break;
                        }
                    }
                }
            }
            let Some((device_memory, kind)) = allocated else {
                d.destroy_buffer(buffer, None);
                return Err(
                    last_err.unwrap_or_else(|| Error::Gpu("no suitable GPU memory type".into()))
                );
            };
            let coherent = self.memory.memory_types[kind as usize]
                .property_flags
                .contains(F::HOST_COHERENT);
            let mut raw = RawBuffer {
                buffer,
                memory: device_memory,
                size,
                mapped: None,
                coherent,
            };
            if let Err(e) = d
                .bind_buffer_memory(buffer, device_memory, 0)
                .map_err(gpu_err("binding GPU memory"))
            {
                raw.destroy(d);
                return Err(e);
            }
            if host {
                match d
                    .map_memory(
                        device_memory,
                        0,
                        vk::WHOLE_SIZE,
                        vk::MemoryMapFlags::empty(),
                    )
                    .map_err(gpu_err("mapping GPU memory"))
                {
                    Ok(ptr) => raw.mapped = Some(ptr as *mut u8),
                    Err(e) => {
                        raw.destroy(d);
                        return Err(e);
                    }
                }
            }
            Ok(raw)
        }
    }

    fn memory_type(
        &self,
        bits: u32,
        required: vk::MemoryPropertyFlags,
        forbidden: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&i| {
            let props = self.memory.memory_types[i as usize].property_flags;
            bits & (1 << i) != 0 && props.contains(required) && !props.intersects(forbidden)
        })
    }
}

/// Candidate Vulkan / MoltenVK library paths on macOS, in preference order.
/// `None` tries `ash::Entry::load()` (default dyld search).
#[cfg(target_os = "macos")]
fn macos_vulkan_candidates() -> Vec<Option<std::path::PathBuf>> {
    use std::path::PathBuf;

    let mut out = vec![None];
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let lib = PathBuf::from(sdk).join("lib");
        out.push(Some(lib.join("libvulkan.1.dylib")));
        out.push(Some(lib.join("libMoltenVK.dylib")));
    }
    if let Some(dir) = current_module_dir() {
        out.push(Some(dir.join("libMoltenVK.dylib")));
    }
    for path in [
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
        "/usr/local/lib/libMoltenVK.dylib",
        "/Library/Frameworks/MoltenVK.framework/MoltenVK",
    ] {
        out.push(Some(PathBuf::from(path)));
    }
    out
}

/// Directory containing the shared library or executable holding this code,
/// so macOS wheels can find a bundled `libMoltenVK.dylib` next to `_ketrs`.
#[cfg(target_os = "macos")]
fn current_module_dir() -> Option<std::path::PathBuf> {
    use std::ffi::{c_char, c_int, c_void};
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
    }

    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    // SAFETY: `current_module_dir` is a valid code pointer in this image and
    // `info` is a valid out-parameter for `dladdr`.
    let ok = unsafe { dladdr(current_module_dir as *const c_void, &mut info) };
    if ok == 0 || info.dli_fname.is_null() {
        return None;
    }
    // SAFETY: `dli_fname` is a NUL-terminated path string returned by dyld.
    let bytes = unsafe { CStr::from_ptr(info.dli_fname) }.to_bytes();
    std::path::Path::new(std::ffi::OsStr::from_bytes(bytes))
        .parent()
        .map(std::path::Path::to_path_buf)
}

/// The largest compiled tile that fits the device's shared memory, separately
/// for 16 B (`C64`), 8 B (`C32`/`f64`), and 4 B (`f32`) amplitudes.
/// `KETRS_GPU_TILE_BITS` overrides all three preferences.
fn choose_tile_bits(shared_memory: u32, vendor: u32) -> (u32, u32, u32) {
    let pick = |preferred: u32, amp_bytes: u64| {
        TILE_SHADERS
            .iter()
            .map(|(bits, _)| *bits)
            .filter(|&bits| bits <= preferred && amp_bytes << bits <= shared_memory as u64)
            .max()
            .unwrap_or(TILE_SHADERS[0].0)
    };
    if let Some(override_bits) = std::env::var("KETRS_GPU_TILE_BITS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return (
            pick(override_bits, 16),
            pick(override_bits, 8),
            pick(override_bits, 4),
        );
    }
    let pref_16b = if vendor == NVIDIA {
        NVIDIA_TILE_BITS
    } else {
        PREFERRED_TILE_BITS
    };
    (
        pick(pref_16b, 16),
        pick(pref_16b + 1, 8),
        pick(pref_16b + 2, 4),
    )
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        // SAFETY: no buffer or submission can outlive the context, since
        // they hold an Arc to it; null handles are ignored by Vulkan.
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            let mut slot = self
                .upload_staging
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(mut buf) = slot.take() {
                buf.destroy(d);
            }
            drop(slot);
            let mut slot = self
                .download_staging
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(mut buf) = slot.take() {
                buf.destroy(d);
            }
            drop(slot);
            let mut slot = self.perm_scratch.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut scratch) = slot.take() {
                scratch.mat_buf.destroy(d);
                scratch.out_buf.destroy(d);
            }
            drop(slot);
            let cv_pipes = self.cv_pipelines.as_deref().unwrap_or_default();
            for &p in self
                .pipelines
                .iter()
                .chain(&self.mps_pipelines)
                .chain(cv_pipes)
            {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline_layout(self.mps_layout, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            d.destroy_pipeline_layout(self.pipeline_layout, None);
            d.destroy_descriptor_set_layout(self.descriptor_layout, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.command_pool, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Where a buffer's memory lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Memory {
    /// GPU memory, for the state.
    Device,
    /// Host memory the CPU writes and the GPU reads (shader parameters, small
    /// uploads), preferring ReBAR when available.
    Upload,
    /// Host RAM (`TRANSFER_SRC`) staging memory for bulk uploads, avoiding
    /// `DEVICE_LOCAL` BAR heaps so large staging buffers stay in system RAM.
    HostStaging,
    /// Host memory the GPU writes and the CPU reads: cached, because
    /// uncached reads run at a fraction of memory speed.
    Download,
}

/// A Vulkan buffer with its own memory.
pub(crate) struct Buffer {
    ctx: Arc<GpuContext>,
    raw: RawBuffer,
}

/// Whether `bytes` more on a heap of `size` bytes would pass this process's
/// `limit` (having `used` of it) while other processes hold over 1/16 of
/// the heap. A zero limit means the driver doesn't know.
fn past_shared_budget(size: u64, limit: u64, used: u64, bytes: u64) -> bool {
    let shared = limit > 0 && limit < size - size / 16;
    shared && used.saturating_add(bytes) > limit
}

impl Buffer {
    /// A buffer of `size` bytes in the given memory; host memory is mapped.
    pub(crate) fn new(
        ctx: &Arc<GpuContext>,
        size: u64,
        usage: vk::BufferUsageFlags,
        memory: Memory,
    ) -> Result<Self, Error> {
        let raw = ctx.allocate_raw(size, usage, memory)?;
        Ok(Buffer {
            ctx: ctx.clone(),
            raw,
        })
    }

    /// The underlying Vulkan buffer handle.
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.raw.buffer
    }

    /// Requested byte size of this buffer.
    pub(crate) fn size(&self) -> u64 {
        self.raw.size
    }

    /// Copy `bytes` into a mapped buffer at offset 0.
    pub(crate) fn write(&mut self, bytes: &[u8]) {
        let res = self.raw.write(bytes);
        debug_assert!(res.is_ok(), "Buffer::write failed: {res:?}");
    }

    /// Copy `bytes` into a mapped buffer at offset 0, returning an error if
    /// the buffer is unmapped or too small.
    pub(crate) fn try_write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.raw.write(bytes)
    }

    /// Copy `bytes` into a mapped buffer starting at `byte_offset`, returning
    /// an error if the buffer is unmapped or too small.
    pub(crate) fn write_at(&mut self, byte_offset: usize, bytes: &[u8]) -> Result<(), Error> {
        self.raw.write_at(byte_offset, bytes)
    }

    /// The first `len` bytes of a mapped buffer, once the GPU has finished
    /// writing it.
    pub(crate) fn mapped(&self, len: usize) -> Result<&[u8], Error> {
        self.raw.mapped(&self.ctx.device, len)
    }

    /// The buffer's GPU address, for a buffer created with
    /// `SHADER_DEVICE_ADDRESS` usage.
    pub(crate) fn device_address(&self) -> u64 {
        self.raw.device_address(&self.ctx.device)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: submissions are waited on, so the GPU no longer uses it.
        unsafe { self.raw.destroy(&self.ctx.device) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipeline_index_bijects_all_slots() {
        let mut seen = vec![false; TOTAL_PIPELINES];
        for kernel in AMPLITUDE_KERNELS {
            for real in [false, true] {
                for single in [false, true] {
                    for chunked in [false, true] {
                        let idx = pipeline_index(kernel, chunked, single, real);
                        assert!(!seen[idx], "duplicate pipeline index {idx}");
                        seen[idx] = true;
                    }
                }
            }
        }
        for single in [false, true] {
            let idx = pipeline_index(Kernel::Lanczos, false, single, false);
            assert!(!seen[idx], "duplicate pipeline index {idx}");
            seen[idx] = true;
        }
        assert!(seen.into_iter().all(|s| s));
    }

    #[test]
    fn push_buf_and_slice_as_bytes_pack_expected_bytes() {
        let buf = PushBuf::new()
            .u32(0x1122_3344)
            .u64(0x0102_0304_0506_0708)
            .f32(1.5)
            .f64(-2.25);
        let mut expected = Vec::new();
        expected.extend_from_slice(&0x1122_3344u32.to_ne_bytes());
        expected.extend_from_slice(&0x0506_0708u32.to_ne_bytes());
        expected.extend_from_slice(&0x0102_0304u32.to_ne_bytes());
        expected.extend_from_slice(&1.5f32.to_ne_bytes());
        expected.extend_from_slice(&(-2.25f64).to_ne_bytes());
        assert_eq!(buf.bytes(), expected.as_slice());

        let u32s = [7u32, 42];
        assert_eq!(slice_as_bytes(&u32s).len(), 8);
        let f64s = [1.0f64, -3.5];
        assert_eq!(slice_as_bytes(&f64s).len(), 16);
        let c64s = [num_complex::Complex64::new(1.0, 2.0)];
        assert_eq!(slice_as_bytes(&c64s).len(), 16);
    }

    #[test]
    fn the_budget_binds_only_when_other_processes_share_the_gpu() {
        let gib = 1u64 << 30;
        // Alone (the budget is about the whole heap): overcommitting is left
        // to the driver, which moves idle buffers to system memory.
        assert!(!past_shared_budget(16 * gib, 16 * gib, 15 * gib, 4 * gib));
        // Another process holds 8 GiB: past the budget is an error.
        assert!(past_shared_budget(16 * gib, 8 * gib, 7 * gib, 2 * gib));
        assert!(!past_shared_budget(16 * gib, 8 * gib, 5 * gib, 2 * gib));
        // No budget reported.
        assert!(!past_shared_budget(16 * gib, 0, 15 * gib, 4 * gib));
    }

    #[test]
    fn impossible_allocations_fail_cleanly() {
        let Ok(ctx) = GpuContext::new() else { return };
        let buffer = Buffer::new(
            &ctx,
            1 << 60,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            Memory::Device,
        );
        assert!(buffer.is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn direct_moltenvk_loads_without_vulkan_loader() {
        let Some(path) = [
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists()) else {
            return;
        };
        assert!(current_module_dir().is_some());
        // Load MoltenVK directly (without libvulkan.dylib), as a bundled
        // macOS Python wheel does on machines with no Vulkan SDK installed.
        // SAFETY: `path` points to an existing MoltenVK dylib on this host.
        let entry = unsafe { ash::Entry::load_from(path) }.expect("load libMoltenVK.dylib");
        let instance = GpuContext::create_instance(&entry).expect("create Vulkan instance");
        let (physical, family) =
            GpuContext::pick_device(instance.get()).expect("pick MoltenVK device");
        let ctx = GpuContext::from_opened(entry, instance, physical, family)
            .expect("create GpuContext directly from libMoltenVK.dylib");
        assert!(!ctx.device_name().is_empty());
        let mut bell = crate::Circuit::new(2);
        bell.h(0).cx(0, 1);
        let state = crate::GpuStatevector::from_circuit(&ctx, &bell).expect("run Bell circuit");
        let amps = state.amplitudes().expect("download amplitudes");
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((amps[0].re - s).abs() < 1e-6);
        assert!(amps[1].norm() < 1e-6);
        assert!(amps[2].norm() < 1e-6);
        assert!((amps[3].re - s).abs() < 1e-6);
    }
}
