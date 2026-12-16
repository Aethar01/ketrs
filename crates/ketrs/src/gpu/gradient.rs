//! `H|ψ⟩` and adjoint gradients on the GPU.
//!
//! As on the CPU (see [`crate::statevector`]'s gradients), one backward
//! sweep uncomputes the state ψ and the cotangent λ together, taking
//! `Im⟨λ|G|ψ⟩` at each parametric gate. Here both states stay on the GPU:
//! a pair of descriptor sets binds each as the other's partner, so the
//! inverse gates (planned and tiled as for [`GpuStatevector::run`]) and the
//! overlaps all go into a few submissions, and every overlap's partial sums
//! come back in a single download at the end.

use super::context::{GpuContext, Kernel, Push};
use super::{
    BATCH_UNITS, GpuOp, GpuPrecision, GpuStatevector, ParamBuf, Plan, buffer_info, fuse,
    relabel_swaps, write_set,
};
use crate::circuit::{Circuit, Operation};
use crate::error::Error;
use crate::observable::PauliSum;
use crate::statevector::gradient::Generator;
use crate::statevector::hamiltonian::{GroupedPauliSum, Imaginary};
use ash::vk;
use num_complex::Complex64 as C64;
use std::sync::Arc;

impl GpuStatevector {
    /// A copy of this state on the same GPU.
    pub fn try_clone(&self) -> Result<Self, Error> {
        let copy = Self::allocate(&self.ctx, self.n_qubits, self.chunk_bits, self.precision)?;
        let size = self.amplitude_bytes() << self.chunk_bits;
        self.ctx.submit(|cmd| {
            for (from, to) in self.chunks.iter().zip(&copy.chunks) {
                let region = [vk::BufferCopy::default().size(size)];
                // SAFETY: both chunks hold `size` bytes.
                unsafe {
                    self.ctx
                        .device
                        .cmd_copy_buffer(cmd, from.buffer, to.buffer, &region)
                };
            }
        })?;
        Ok(copy)
    }

    /// `H|ψ⟩` as a new (generally unnormalised) state, computed on the GPU
    /// in one pass.
    pub fn apply_pauli_sum(&mut self, hamiltonian: &PauliSum) -> Result<Self, Error> {
        let out = Self::allocate(&self.ctx, self.n_qubits, self.chunk_bits, self.precision)?;
        self.apply_pauli_sum_into(hamiltonian, &out)?;
        Ok(out)
    }

    /// `out = H|ψ⟩`.
    fn apply_pauli_sum_into(&mut self, hamiltonian: &PauliSum, out: &Self) -> Result<(), Error> {
        let (params, n_groups) = hamil_params(hamiltonian, self.n_qubits, self.precision)?;
        self.ensure_buffers(&params, 0)?;
        let mut sets = Sets::new(&self.ctx);
        let set = sets.pair(self, out, self)?;
        self.submit_with_sets(&[(set, Kernel::Hamil, hamil_push(n_groups, self.len()))])
    }

    /// `⟨ψ(θ)|H|ψ(θ)⟩` and its gradient by adjoint differentiation, where
    /// `ψ(θ)` is `circuit` bound to `parameters` applied to this state, all
    /// on the GPU. Costs about three circuit runs and holds two more states.
    pub fn expectation_gradient(
        &self,
        circuit: &Circuit,
        parameters: &[f64],
        observable: &PauliSum,
    ) -> Result<(f64, Vec<f64>), Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectation_gradient(&flat, parameters, observable);
        }
        let mut psi = self.try_clone()?;
        psi.run(&circuit.bind(parameters)?)?;
        let lambda = psi.apply_pauli_sum(observable)?;
        sweep(circuit, parameters, psi, lambda)
    }

    /// `⟨ψ(θ)|Hᵢ|ψ(θ)⟩` and its gradient for every observable `Hᵢ` in
    /// `observables`, running the forward pass once on the GPU.
    pub fn expectations_gradient(
        &self,
        circuit: &Circuit,
        parameters: &[f64],
        observables: &[&PauliSum],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectations_gradient(&flat, parameters, observables);
        }
        let bound = circuit.bind(parameters)?;
        if bound.n_qubits() != self.n_qubits {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits,
                found: bound.n_qubits(),
            });
        }
        bound.check_unitary()?;
        if observables.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut final_psi = self.try_clone()?;
        final_psi.run(&bound)?;
        let mut final_psi = Some(final_psi);
        let mut values = Vec::with_capacity(observables.len());
        let mut grads = Vec::with_capacity(observables.len());
        let last = observables.len() - 1;
        for (i, &observable) in observables.iter().enumerate() {
            let lambda = final_psi
                .as_mut()
                .expect("live final_psi")
                .apply_pauli_sum(observable)?;
            let psi_i = if i == last {
                final_psi.take().expect("live final_psi")
            } else {
                final_psi.as_ref().expect("live final_psi").try_clone()?
            };
            let (v, g) = sweep(circuit, parameters, psi_i, lambda)?;
            values.push(v);
            grads.push(g);
        }
        Ok((values, grads))
    }

    /// Evaluate [`expectation_gradient`](Self::expectation_gradient) over a
    /// batch of parameter vectors on the GPU.
    pub fn expectation_gradient_batch(
        &self,
        circuit: &Circuit,
        parameters_batch: &[&[f64]],
        observable: &PauliSum,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectation_gradient_batch(&flat, parameters_batch, observable);
        }
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        circuit.check_unitary()?;
        let mut values = Vec::with_capacity(parameters_batch.len());
        let mut grads = Vec::with_capacity(parameters_batch.len());
        for &parameters in parameters_batch {
            let (v, g) = self.expectation_gradient(circuit, parameters, observable)?;
            values.push(v);
            grads.push(g);
        }
        Ok((values, grads))
    }

    /// Evaluate [`expectations_gradient`](Self::expectations_gradient) over a
    /// batch of parameter vectors on the GPU.
    #[allow(clippy::type_complexity)]
    pub fn expectations_gradient_batch(
        &self,
        circuit: &Circuit,
        parameters_batch: &[&[f64]],
        observables: &[&PauliSum],
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>), Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return self.expectations_gradient_batch(&flat, parameters_batch, observables);
        }
        if circuit.n_qubits() != self.n_qubits() {
            return Err(Error::QubitCountMismatch {
                expected: self.n_qubits(),
                found: circuit.n_qubits(),
            });
        }
        circuit.check_unitary()?;
        let mut values = Vec::with_capacity(parameters_batch.len());
        let mut grads = Vec::with_capacity(parameters_batch.len());
        for &parameters in parameters_batch {
            let (v, g) = self.expectations_gradient(circuit, parameters, observables)?;
            values.push(v);
            grads.push(g);
        }
        Ok((values, grads))
    }

    /// Gradient of a real loss `L` of the output of `circuit`, by adjoint
    /// differentiation on the GPU: `final_state` is `circuit` bound to
    /// `parameters` applied to some initial state, and `cotangent` is
    /// `λ = ∂L/∂ψ*` there. See
    /// [`DenseState::adjoint_gradient`](crate::DenseState::adjoint_gradient).
    pub fn adjoint_gradient(
        circuit: &Circuit,
        parameters: &[f64],
        final_state: &Self,
        cotangent: &Self,
    ) -> Result<Vec<f64>, Error> {
        if circuit.has_repeats() {
            let flat = circuit.flatten()?;
            return Self::adjoint_gradient(&flat, parameters, final_state, cotangent);
        }
        for state in [final_state, cotangent] {
            if state.n_qubits != circuit.n_qubits() {
                return Err(Error::QubitCountMismatch {
                    expected: circuit.n_qubits(),
                    found: state.n_qubits,
                });
            }
        }
        if !Arc::ptr_eq(&final_state.ctx, &cotangent.ctx)
            || final_state.chunk_bits != cotangent.chunk_bits
            || final_state.precision != cotangent.precision
        {
            return Err(Error::InvalidArgument(
                "states must share a GPU, buffer layout and precision".into(),
            ));
        }
        let (psi, lambda) = (final_state.try_clone()?, cotangent.try_clone()?);
        Ok(sweep(circuit, parameters, psi, lambda)?.1)
    }
}

/// `hamil.comp`'s parameters for `H` (see the shader) and its number of
/// groups: the diagonal terms, then each X-mask group.
pub(super) fn hamil_params(
    hamiltonian: &PauliSum,
    n_qubits: usize,
    precision: GpuPrecision,
) -> Result<(ParamBuf, u32), Error> {
    let mut params = ParamBuf::new(precision);
    let mut n_groups = 0;
    if precision.is_real() {
        let grouped = GroupedPauliSum::<f64>::new(hamiltonian, n_qubits, Imaginary::Reject)?;
        if !grouped.diagonal.is_empty() {
            params.push_u64(0);
            params.push_u32(grouped.diagonal.len() as u32);
            for &(z, c) in &grouped.diagonal {
                params.push_u64(z as u64);
                params.push_real(c);
            }
            n_groups += 1;
        }
        for g in &grouped.groups {
            params.push_u64(g.x as u64);
            params.push_u32(g.terms.len() as u32);
            for &(z, c) in &g.terms {
                params.push_u64(z as u64);
                params.push_real(c);
            }
            n_groups += 1;
        }
    } else {
        let grouped = GroupedPauliSum::<C64>::new(hamiltonian, n_qubits, Imaginary::Reject)?;
        if !grouped.diagonal.is_empty() {
            params.push_u64(0);
            params.push_u32(grouped.diagonal.len() as u32);
            for &(z, c) in &grouped.diagonal {
                params.push_u64(z as u64);
                params.push_cplx(C64::new(c, 0.0));
            }
            n_groups += 1;
        }
        for g in &grouped.groups {
            params.push_u64(g.x as u64);
            params.push_u32(g.terms.len() as u32);
            for &(z, c) in &g.terms {
                params.push_u64(z as u64);
                params.push_cplx(c);
            }
            n_groups += 1;
        }
    }
    if n_groups == 0 {
        // H = 0: one empty group writes zeros.
        params.push_u64(0);
        params.push_u32(0);
        n_groups = 1;
    }
    Ok((params, n_groups))
}

/// The push constants for `hamil.comp` with parameters at offset 0.
pub(super) fn hamil_push(n_groups: u32, amps: usize) -> Push {
    Push {
        b: n_groups as u64,
        units: amps as u64,
        ..Push::default()
    }
}

/// Which state a sweep dispatch runs on: ψ or λ at binding 0. Overlaps
/// run on ψ's set, with λ as its partner.
#[derive(Clone, Copy)]
enum On {
    Psi,
    Lambda,
}

/// A sweep dispatch and its rough cost.
type SweepDispatch = (On, Kernel, Push, u64);

/// `(active_bits, touched_bits)` for an operation in the backward sweep.
fn op_masks(op: &Operation) -> (u64, u64) {
    match op {
        Operation::Swap(a, b) => {
            let m = (1u64 << a) | (1u64 << b);
            (m, m)
        }
        Operation::ControlledSwap { controls, a, b } => {
            let active = (1u64 << a) | (1u64 << b);
            let ctrl = controls.iter().fold(0u64, |acc, &q| acc | (1u64 << q));
            (active, active | ctrl)
        }
        _ => {
            let gop = GpuOp::new(op);
            (gop.active_bits(), gop.bits())
        }
    }
}

/// Append an overlap `⟨λ|G|ψ⟩` writing its partial sums at `output`, for
/// a generator with one term `c · Π_controls ⊗ P(x, z)`. Returns the number of
/// partial sums written.
fn push_overlap(
    params: &mut ParamBuf,
    out: &mut Vec<SweepDispatch>,
    amps: u64,
    output: u32,
    (x, controls, z): (u64, u64, u64),
    c: C64,
) -> usize {
    let units = amps >> controls.count_ones();
    let n_groups = Kernel::Overlap.groups(units) as usize;
    let offset = params.len() as u32;
    params.push_u64(controls);
    params.push_u64(z);
    params.push_amp(c);
    let push = Push {
        a: x,
        b: 1,
        c: output as u64,
        units,
        offset,
        ..Push::default()
    };
    out.push((On::Psi, Kernel::Overlap, push, units));
    n_groups
}

/// Append `ops` (swap-relabelled, fused and planned as for `run`) on both states.
fn push_segment(
    params: &mut ParamBuf,
    out: &mut Vec<SweepDispatch>,
    ops: &Circuit,
    tile_bits: u32,
    precision: GpuPrecision,
) {
    if ops.ops().is_empty() {
        return;
    }
    let relabeled = relabel_swaps(ops);
    let gpu_ops: Vec<GpuOp> = GpuOp::plan(&fuse(&relabeled, precision));
    let plan = Plan::new(&gpu_ops, ops.n_qubits(), tile_bits, precision);
    let base = params.len() as u32;
    params.extend_from(&plan.params);
    for on in [On::Psi, On::Lambda] {
        for (&(kernel, push), &cost) in plan.dispatches.iter().zip(&plan.costs) {
            let push = Push {
                offset: push.offset + base,
                ..push
            };
            out.push((on, kernel, push, cost));
        }
    }
}

/// A deferred overlap waiting to be flushed before `pending_gates`.
struct PendingOverlap {
    masks: (u64, u64, u64),
    coeff: C64,
    terms: Vec<(usize, f64)>,
}

/// A flushed overlap's output slice `(offset, n_groups)` and its parameter terms.
struct OverlapRecord {
    offset: usize,
    n_groups: usize,
    terms: Vec<(usize, f64)>,
}

/// The backward sweep, consuming `ψ` and `λ`. Returns `Re⟨λ|ψ⟩` (the
/// expectation value when `λ = Hψ`) and the gradient.
///
/// Commuting parametric gates and overlaps are batched together: if a
/// generator `G` commutes with every pending inverse gate `U`
/// (`g_active & pending_touched == 0 && g_touched & pending_active == 0`),
/// then `⟨Uλ|G|Uψ⟩ = ⟨λ|U†GU|ψ⟩ = ⟨λ|G|ψ⟩`, so `G` can be evaluated alongside
/// earlier overlaps before applying the pending gates as a single fused &
/// tiled segment.
fn sweep(
    circuit: &Circuit,
    parameters: &[f64],
    mut psi: GpuStatevector,
    lambda: GpuStatevector,
) -> Result<(f64, Vec<f64>), Error> {
    let bound = circuit.bind(parameters)?;
    if psi.precision.is_real() {
        super::check_real_circuit(&bound)?;
    }
    let n = bound.n_qubits();
    let amps = psi.len() as u64;
    let tile_bits = psi.ctx.tile_bits(psi.precision);
    let is_real = psi.precision.is_real();

    let mut params = ParamBuf::new(psi.precision);
    let mut dispatches: Vec<SweepDispatch> = Vec::new();
    // Each flushed overlap's `(output_offset, n_groups, terms)`; index 0 is
    // the value ⟨λ|ψ⟩ (G = 1). Global phases cancel between ψ and λ.
    let mut overlap_records: Vec<OverlapRecord> = Vec::new();
    let mut total_partials = 0usize;

    let mut pending_overlaps: Vec<PendingOverlap> = vec![PendingOverlap {
        masks: (0, 0, 0),
        coeff: C64::new(1.0, 0.0),
        terms: Vec::new(),
    }];
    let mut pending_gates = Circuit::new(n);
    let (mut pending_active, mut pending_touched) = (0u64, 0u64);

    let flush_overlaps = |pending_overlaps: &mut Vec<PendingOverlap>,
                          params: &mut ParamBuf,
                          dispatches: &mut Vec<SweepDispatch>,
                          overlap_records: &mut Vec<OverlapRecord>,
                          total_partials: &mut usize| {
        for ov in pending_overlaps.drain(..) {
            let coeff = if is_real && !ov.terms.is_empty() {
                // On real states, Im⟨λ | c·P_{x,z} | ψ⟩ = c.im · ⟨λ | P_{x,z} | ψ⟩.
                C64::new(ov.coeff.im, 0.0)
            } else {
                ov.coeff
            };
            let offset = *total_partials;
            let n_groups = push_overlap(params, dispatches, amps, offset as u32, ov.masks, coeff);
            overlap_records.push(OverlapRecord {
                offset,
                n_groups,
                terms: ov.terms,
            });
            *total_partials += n_groups;
        }
    };

    debug_assert!(
        circuit.bindings().is_sorted_by_key(|b| b.op),
        "Circuit bindings must be sorted by operation index"
    );
    let mut bindings = circuit.bindings().iter().rev().peekable();
    for (k, op) in bound.ops().iter().enumerate().rev() {
        let mut terms = Vec::new();
        while let Some(b) = bindings.next_if(|b| b.op == k) {
            terms.push((b.parameter, b.scale));
        }
        if !terms.is_empty() {
            let g = Generator::of(op);
            let (x, controls, z) = (g.masks.x as u64, g.controls as u64, g.masks.z as u64);
            let g_active = x;
            let g_touched = x | z | controls;
            let commutes = g_active & pending_touched == 0 && g_touched & pending_active == 0;
            if !commutes {
                // Flush overlaps that belong before `pending_gates`, then apply
                // the accumulated gates as one fused & tiled segment.
                flush_overlaps(
                    &mut pending_overlaps,
                    &mut params,
                    &mut dispatches,
                    &mut overlap_records,
                    &mut total_partials,
                );
                push_segment(
                    &mut params,
                    &mut dispatches,
                    &pending_gates,
                    tile_bits,
                    psi.precision,
                );
                pending_gates = Circuit::new(n);
                pending_active = 0;
                pending_touched = 0;
            }
            let coeff = g.coeff * g.masks.y_phase();
            pending_overlaps.push(PendingOverlap {
                masks: (x, controls, z),
                coeff,
                terms,
            });
        }
        // Gates before the first parametric one are never needed (flushed only
        // if another non-commuting parametric gate appears earlier).
        let inv = op.inverse();
        let (op_act, op_touch) = op_masks(&inv);
        pending_active |= op_act;
        pending_touched |= op_touch;
        pending_gates.push(inv)?;
    }

    // Flush the final batch of overlaps; trailing `pending_gates` need not run.
    flush_overlaps(
        &mut pending_overlaps,
        &mut params,
        &mut dispatches,
        &mut overlap_records,
        &mut total_partials,
    );

    psi.ensure_buffers(&params, total_partials * psi.amplitude_bytes() as usize)?;
    let mut sets = Sets::new(&psi.ctx);
    let (on_psi, on_lambda) = (
        sets.pair(&psi, &lambda, &psi)?,
        sets.pair(&lambda, &psi, &psi)?,
    );
    let mut start = 0;
    while start < dispatches.len() {
        let mut work = 0u64;
        let mut end = start;
        while end < dispatches.len() && (end == start || work < BATCH_UNITS) {
            work += dispatches[end].3;
            end += 1;
        }
        let batch: Vec<_> = dispatches[start..end]
            .iter()
            .map(|&(on, kernel, push, _)| {
                let set = match on {
                    On::Psi => on_psi,
                    On::Lambda => on_lambda,
                };
                (set, kernel, push)
            })
            .collect();
        psi.submit_with_sets(&batch)?;
        start = end;
    }
    drop(sets);

    let mut gradient = vec![0.0; parameters.len()];
    if is_real {
        let partials = psi.read_reals(total_partials)?;
        let first = &overlap_records[0];
        let value: f64 = partials[first.offset..first.offset + first.n_groups]
            .iter()
            .sum();
        for rec in overlap_records.iter().skip(1) {
            let sum: f64 = partials[rec.offset..rec.offset + rec.n_groups].iter().sum();
            for &(parameter, scale) in &rec.terms {
                gradient[parameter] += scale * sum;
            }
        }
        Ok((value, gradient))
    } else {
        let partials = psi.read_output(total_partials)?;
        let first = &overlap_records[0];
        let value: C64 = partials[first.offset..first.offset + first.n_groups]
            .iter()
            .sum();
        for rec in overlap_records.iter().skip(1) {
            let sum: C64 = partials[rec.offset..rec.offset + rec.n_groups].iter().sum();
            for &(parameter, scale) in &rec.terms {
                gradient[parameter] += scale * sum.im;
            }
        }
        Ok((value.re, gradient))
    }
}

/// Descriptor sets binding one state and a partner, freed together on
/// drop. Every set reads one owner's parameter and output buffers, which
/// must not be reallocated while the sets live.
pub(super) struct Sets {
    ctx: Arc<GpuContext>,
    sets: Vec<vk::DescriptorSet>,
}

impl Sets {
    pub(super) fn new(ctx: &Arc<GpuContext>) -> Self {
        Sets {
            ctx: ctx.clone(),
            sets: Vec::new(),
        }
    }

    /// A set with `state` at binding 0 and `partner` at binding 3, both of
    /// the same layout, reading `owner`'s parameters and output.
    pub(super) fn pair(
        &mut self,
        state: &GpuStatevector,
        partner: &GpuStatevector,
        owner: &GpuStatevector,
    ) -> Result<vk::DescriptorSet, Error> {
        let ctx = &self.ctx;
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
        self.sets.push(set);
        let (a, b) = (
            buffer_info(&state.chunks[0]),
            buffer_info(&partner.chunks[0]),
        );
        let (a_chunks, b_chunks) = (
            buffer_info(&state.addresses),
            buffer_info(&partner.addresses),
        );
        let (params, output) = (buffer_info(&owner.params), buffer_info(&owner.output));
        let writes = [
            write_set(set, 0, &a),
            write_set(set, 1, &params),
            write_set(set, 2, &output),
            write_set(set, 3, &b),
            write_set(set, 4, &a_chunks),
            write_set(set, 5, &b_chunks),
        ];
        // SAFETY: the new set isn't in use yet.
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }
}

impl Drop for Sets {
    fn drop(&mut self) {
        if self.sets.is_empty() {
            return;
        }
        let _guard = self.ctx.lock.lock().expect("GPU lock poisoned");
        // SAFETY: every submission using the sets has been waited on.
        unsafe {
            let _ = self
                .ctx
                .device
                .free_descriptor_sets(self.ctx.descriptor_pool, &self.sets);
        }
    }
}
