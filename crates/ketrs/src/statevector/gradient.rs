//! Parameter gradients by adjoint differentiation.
//!
//! For `ψ = U_N ⋯ U_1 ψ₀` and a real loss `L(ψ)` with cotangent
//! `λ = ∂L/∂ψ*`, `dL/dθ = 2 Re⟨λ|∂ψ/∂θ⟩`. Every parametric gate has the form
//! `U(a) = exp(-ia/2 · G)` for a Hermitian generator `G`, so
//! `∂U/∂a = -i/2 · G U` and gate `k` contributes `Im⟨λₖ|G ψₖ⟩`, where `ψₖ`
//! is the state just after it and `λₖ` the cotangent pulled back to the
//! same point. One backward sweep that uncomputes both vectors gives every
//! parameter's gradient for about two circuit runs and three statevectors of
//! memory, however many parameters there are.

use super::hamiltonian::{CompiledPauliSum, Imaginary, chunked_sum};
use super::kernels::{CACHE_BLOCK_QUBITS, Local, Prepared, Tile};
use super::krylov::dot;
use super::{DenseState, fuses};
use crate::circuit::{Circuit, Operation};
use crate::error::Error;
use crate::gate::Gate;
use crate::observable::{Pauli, PauliMasks, PauliString, PauliSum};
use crate::scalar::Scalar;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::ops::Range;

/// `G = coeff · Π_c |1⟩⟨1|_c ⊗ P`: a Pauli string restricted to basis states
/// whose `controls` bits are all set.
pub(crate) struct Generator {
    pub(crate) masks: PauliMasks,
    pub(crate) controls: usize,
    pub(crate) coeff: f64,
}

impl Generator {
    /// The generator of a parametric operation, `U(a) = exp(-ia/2 · G)`.
    pub(crate) fn of(op: &Operation) -> Generator {
        let pauli = |p, q| PauliString::new([(q, p)]).expect("one qubit").masks();
        let single = |gate: &Gate, target: usize, controls: usize| match gate {
            Gate::Rx(_) => Generator {
                masks: pauli(Pauli::X, target),
                controls,
                coeff: 1.0,
            },
            Gate::Ry(_) => Generator {
                masks: pauli(Pauli::Y, target),
                controls,
                coeff: 1.0,
            },
            Gate::Rz(_) => Generator {
                masks: pauli(Pauli::Z, target),
                controls,
                coeff: 1.0,
            },
            // P(a) = exp(ia|1⟩⟨1|) = exp(-ia/2 · (−2|1⟩⟨1|)).
            Gate::Phase(_) => Generator {
                masks: PauliMasks::default(),
                controls: controls | 1 << target,
                coeff: -2.0,
            },
            _ => unreachable!("only rotations take parameters"),
        };
        match op {
            Operation::Gate { gate, target } => single(gate, *target, 0),
            Operation::Controlled {
                gate,
                control,
                target,
            } => single(gate, *target, 1 << control),
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => single(
                gate,
                *target,
                controls.iter().fold(0, |acc, c| acc | 1 << c),
            ),
            Operation::PauliRotation { pauli, .. } => Generator {
                masks: pauli.masks(),
                controls: 0,
                coeff: 1.0,
            },
            _ => unreachable!("only rotations take parameters"),
        }
    }

    /// `⟨λ|Gψ⟩ = coeff · iⁿʸ Σ_{j ⊇ controls} λ*_j (-1)^|(j⊕x) ∧ z| ψ_{j⊕x}`.
    fn overlap<T: Scalar>(&self, lambda: &[T], psi: &[T]) -> C64 {
        let sum = chunked_sum(psi.len(), |range| {
            self.partial_sum(lambda, psi, range).to_complex()
        });
        self.coeff * self.masks.y_phase() * sum
    }

    /// The sum in [`overlap`](Self::overlap) over `range`.
    #[inline]
    fn partial_sum<T: Scalar>(&self, lambda: &[T], psi: &[T], range: Range<usize>) -> T {
        let m = self.masks;
        let start = range.start;
        let end = range.end;
        let len = end - start;
        let aligned = len.is_power_of_two() && start.is_multiple_of(len);

        if aligned {
            // Identity inside the range (e.g. a Z or Phase generator localised
            // to a tile that does not contain its qubit).
            if self.controls == 0 && m.x == 0 && m.z == 0 {
                return slice_dot(&lambda[start..end], &psi[start..end]);
            }
            // Uncontrolled 1-qubit X generator: controls == 0, x == 2^q, z == 0.
            if self.controls == 0 && m.z == 0 && m.x.is_power_of_two() {
                let stride = m.x;
                if stride < len {
                    let mut acc = T::ZERO;
                    for (lc, pc) in lambda[start..end]
                        .chunks_exact(2 * stride)
                        .zip(psi[start..end].chunks_exact(2 * stride))
                    {
                        let (llo, lhi) = lc.split_at(stride);
                        let (plo, phi) = pc.split_at(stride);
                        for (((&la, &lb), &pa), &pb) in llo.iter().zip(lhi).zip(plo).zip(phi) {
                            acc += la.conj() * pb + lb.conj() * pa;
                        }
                    }
                    return acc;
                }
                let other = start ^ stride;
                return slice_dot(&lambda[start..end], &psi[other..other + len]);
            }
            // Uncontrolled 1-qubit Y generator: controls == 0, x == z == 2^q.
            if self.controls == 0 && m.x == m.z && m.x.is_power_of_two() {
                let stride = m.x;
                if stride < len {
                    let mut acc = T::ZERO;
                    for (lc, pc) in lambda[start..end]
                        .chunks_exact(2 * stride)
                        .zip(psi[start..end].chunks_exact(2 * stride))
                    {
                        let (llo, lhi) = lc.split_at(stride);
                        let (plo, phi) = pc.split_at(stride);
                        for (((&la, &lb), &pa), &pb) in llo.iter().zip(lhi).zip(plo).zip(phi) {
                            acc += lb.conj() * pa - la.conj() * pb;
                        }
                    }
                    return acc;
                }
                let other = start ^ stride;
                let s = slice_dot(&lambda[start..end], &psi[other..other + len]);
                return if (start & stride) == 0 { -s } else { s };
            }
            // Uncontrolled 1-qubit Z generator: controls == 0, x == 0, z == 2^q.
            if self.controls == 0 && m.x == 0 && m.z.is_power_of_two() {
                let stride = m.z;
                if stride < len {
                    let mut acc = T::ZERO;
                    for (lc, pc) in lambda[start..end]
                        .chunks_exact(2 * stride)
                        .zip(psi[start..end].chunks_exact(2 * stride))
                    {
                        let (llo, lhi) = lc.split_at(stride);
                        let (plo, phi) = pc.split_at(stride);
                        for (((&la, &lb), &pa), &pb) in llo.iter().zip(lhi).zip(plo).zip(phi) {
                            acc += la.conj() * pa - lb.conj() * pb;
                        }
                    }
                    return acc;
                }
                let s = slice_dot(&lambda[start..end], &psi[start..end]);
                return if (start & stride) != 0 { -s } else { s };
            }
            // Uncontrolled 1-qubit Phase generator: x == 0, z == 0, controls == 2^q.
            if m.x == 0 && m.z == 0 && self.controls.is_power_of_two() {
                let stride = self.controls;
                if stride < len {
                    let mut acc = T::ZERO;
                    for (lc, pc) in lambda[start..end]
                        .chunks_exact(2 * stride)
                        .zip(psi[start..end].chunks_exact(2 * stride))
                    {
                        let (_, lhi) = lc.split_at(stride);
                        let (_, phi) = pc.split_at(stride);
                        acc += slice_dot(lhi, phi);
                    }
                    return acc;
                }
                return if (start & stride) == 0 {
                    T::ZERO
                } else {
                    slice_dot(&lambda[start..end], &psi[start..end])
                };
            }
        }

        range
            .filter(|j| j & self.controls == self.controls)
            .map(|j| {
                let i = j ^ m.x;
                let t = lambda[j].conj() * psi[i];
                if m.z_sign(i) { -t } else { t }
            })
            .sum()
    }

    /// The generator seen from inside `tile`, whose qubits must include
    /// those of `x`.
    fn localize(&self, tile: &Tile) -> TileGenerator {
        let outside = !tile.qubits();
        TileGenerator {
            local: Generator {
                masks: PauliMasks {
                    x: tile.local(self.masks.x),
                    z: tile.local(self.masks.z),
                    n_y: self.masks.n_y,
                },
                controls: tile.local(self.controls),
                coeff: self.coeff,
            },
            controls: self.controls & outside,
            z: self.masks.z & outside,
        }
    }
}

/// A [`Generator`] restricted to one tile at a time: its action within the
/// tile, and the controls and Z signs fixed by the tile's other qubits.
struct TileGenerator {
    local: Generator,
    controls: usize,
    z: usize,
}

impl TileGenerator {
    /// The tile's part of the overlap, for the tile starting at `base`.
    fn overlap<T: Scalar>(&self, base: usize, lambda: &[T], psi: &[T]) -> C64 {
        if base & self.controls != self.controls {
            return C64::ZERO;
        }
        let g = &self.local;
        let sum =
            g.coeff * g.masks.y_phase() * g.partial_sum(lambda, psi, 0..psi.len()).to_complex();
        if (base & self.z).count_ones() % 2 == 1 {
            -sum
        } else {
            sum
        }
    }
}

/// Backward sweeps work on tiles of this many qubits: two of them (ψ and
/// λ) fit in L2 together.
const TILE_QUBITS: usize = CACHE_BLOCK_QUBITS - 1;

/// One step of the backward sweep.
enum Step<T> {
    /// Add `scale · Im⟨λ|Gψ⟩` to `gradient[parameter]` for each
    /// `(parameter, scale)`.
    Overlap(Generator, Vec<(usize, f64)>),
    /// Uncompute a gate on both ψ and λ.
    Apply(Prepared<T>),
}

/// A [`Step`] localised to a tile.
enum TileStep<T> {
    Overlap(TileGenerator),
    Apply(Local<T>),
}

impl<T: Scalar> Step<T> {
    /// The qubits a tile must include to take the step, and every qubit
    /// it touches.
    fn masks(&self) -> (usize, usize) {
        match self {
            Step::Overlap(g, _) => (g.masks.x, g.masks.x | g.masks.z | g.controls),
            Step::Apply(op) => (op.active_mask(), op.qubit_mask()),
        }
    }
}

/// The backward sweep for `circuit`, bound to `bound`: an overlap before
/// each parametric gate and the inverses of the gates between them, fused
/// as [`DenseState::run`] would on large states. Gates before the first
/// parametric one are never uncomputed, since nothing reads the result.
fn backward_steps<T: Scalar>(circuit: &Circuit, bound: &Circuit) -> Result<Vec<Step<T>>, Error> {
    let n = bound.n_qubits();
    let mut steps = Vec::new();
    let mut segment = Circuit::new(n);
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
            let ops = if fuses(n) && segment.len() >= 2 {
                segment.fused_where(|op| op.max_qubit() >= CACHE_BLOCK_QUBITS)
            } else {
                segment
            };
            for op in ops.ops() {
                steps.push(Step::Apply(Prepared::new(op)?));
            }
            steps.push(Step::Overlap(Generator::of(op), terms));
            segment = Circuit::new(n);
        }
        segment.push(op.inverse())?;
    }
    Ok(steps)
}

/// Run `steps` on ψ and λ, accumulating overlaps into `gradient`. Runs of
/// steps on few enough qubits go tile by tile (see [`Tile`]), so each tile
/// of both vectors stays in cache while every gate and overlap in the run
/// passes over it.
fn sweep<T: Scalar>(steps: &[Step<T>], psi: &mut [T], lambda: &mut [T], gradient: &mut [f64]) {
    let mut record = |terms: &[(usize, f64)], overlap: C64| {
        for &(parameter, scale) in terms {
            gradient[parameter] += scale * overlap.im;
        }
    };
    let n_qubits = psi.len().trailing_zeros() as usize;
    let mut rest = steps;
    while let Some(first) = rest.first() {
        // In order: overlaps read the vectors at fixed points.
        let cover = Tile::cover(n_qubits, TILE_QUBITS, rest.iter().map(Step::masks), false);
        if let Some((tile, taken)) = cover.filter(|(_, taken)| taken.len() >= 2) {
            let (batch, tail) = rest.split_at(taken.len());
            let local: Vec<_> = batch
                .iter()
                .map(|step| match step {
                    Step::Overlap(g, _) => TileStep::Overlap(g.localize(&tile)),
                    Step::Apply(op) => TileStep::Apply(op.localize(&tile)),
                })
                .collect();
            let n_overlaps = batch
                .iter()
                .filter(|step| matches!(step, Step::Overlap(..)))
                .count();
            let sums = tile.map_reduce(
                [&mut *psi, &mut *lambda],
                |base, [psi, lambda]| {
                    let mut sums = Vec::with_capacity(n_overlaps);
                    for step in &local {
                        match step {
                            TileStep::Overlap(g) => sums.push(g.overlap(base, lambda, psi)),
                            TileStep::Apply(op) => {
                                op.apply(base, psi);
                                op.apply(base, lambda);
                            }
                        }
                    }
                    sums
                },
                || vec![C64::ZERO; n_overlaps],
                |mut a, b| {
                    for (ai, bi) in a.iter_mut().zip(b) {
                        *ai += bi;
                    }
                    a
                },
            );
            let overlaps = batch.iter().filter_map(|step| match step {
                Step::Overlap(_, terms) => Some(terms),
                Step::Apply(_) => None,
            });
            for (terms, sum) in overlaps.zip(sums) {
                record(terms, sum);
            }
            rest = tail;
        } else {
            match first {
                Step::Overlap(g, terms) => record(terms, g.overlap(lambda, psi)),
                Step::Apply(op) => {
                    op.apply(psi);
                    op.apply(lambda);
                }
            }
            rest = &rest[1..];
        }
    }
}

/// `Σ a[k]* · b[k]` over two equal-length contiguous slices.
#[inline]
fn slice_dot<T: Scalar>(a: &[T], b: &[T]) -> T {
    let mut acc = T::ZERO;
    for (&x, &y) in a.iter().zip(b) {
        acc += x.conj() * y;
    }
    acc
}

/// Adjoint backward sweep directly mutating `psi` and `lambda` in place,
/// given the unbound `circuit` and its already-bound form `bound`.
fn adjoint_gradient_in_place<T: Scalar>(
    circuit: &Circuit,
    bound: &Circuit,
    n_parameters: usize,
    psi: &mut [T],
    lambda: &mut [T],
) -> Result<Vec<f64>, Error> {
    // Global phases cancel between ψ and λ, so need no handling.
    let steps = backward_steps::<T>(circuit, bound)?;
    let mut gradient = vec![0.0; n_parameters];
    sweep(&steps, psi, lambda, &mut gradient);
    Ok(gradient)
}

impl<T: Scalar> DenseState<T> {
    /// Gradient of a real loss `L` of the output of `circuit`, by adjoint
    /// differentiation.
    ///
    /// `final_state` must be `circuit` bound to `parameters` applied to some
    /// initial state, and `cotangent` is `λ = ∂L/∂ψ*` at `final_state`; for
    /// example `H|ψ⟩` for `L = ⟨ψ|H|ψ⟩`, or `|φ⟩⟨φ|ψ⟩` for `L = |⟨φ|ψ⟩|²`.
    /// Returns `dL/dθₚ = 2 Re⟨λ|∂ψ/∂θₚ⟩` for each parameter.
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
        let bound = circuit.bind(parameters)?;
        for state in [final_state, cotangent] {
            if state.n_qubits != circuit.n_qubits() {
                return Err(Error::QubitCountMismatch {
                    expected: circuit.n_qubits(),
                    found: state.n_qubits,
                });
            }
        }
        let mut psi = final_state.amps.clone();
        let mut lambda = cotangent.amps.clone();
        adjoint_gradient_in_place(circuit, &bound, parameters.len(), &mut psi, &mut lambda)
    }

    /// `⟨ψ(θ)|H|ψ(θ)⟩` and its gradient, where `ψ(θ)` is `circuit` bound to
    /// `parameters` applied to this state.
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
        let bound = circuit.bind(parameters)?;
        let mut final_state = self.clone();
        final_state.run(&bound)?;
        // On a real state, terms with an odd number of Ys vanish identically,
        // so dropping them changes neither the value nor the gradient.
        let op = CompiledPauliSum::<T>::new(observable, self.n_qubits, Imaginary::Skip, false)?;
        let mut h_psi = vec![T::ZERO; self.amps.len()];
        op.apply(&final_state.amps, &mut h_psi);
        let value = dot(&final_state.amps, &h_psi).to_complex().re;
        let gradient = adjoint_gradient_in_place(
            circuit,
            &bound,
            parameters.len(),
            &mut final_state.amps,
            &mut h_psi,
        )?;
        Ok((value, gradient))
    }

    /// `⟨ψ(θ)|Hᵢ|ψ(θ)⟩` and its Jacobian row `∂⟨Hᵢ⟩/∂θ` for every observable
    /// `Hᵢ` in `observables`, running the forward pass once and sharing the
    /// backward uncomputation of `|ψ⟩` across all observables.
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
        if observables.len() == 1 {
            let (v, g) = self.expectation_gradient(circuit, parameters, observables[0])?;
            return Ok((vec![v], vec![g]));
        }
        let mut final_state = self.clone();
        final_state.run(&bound)?;

        let mut values = Vec::with_capacity(observables.len());
        let mut lambdas: Vec<Vec<T>> = Vec::with_capacity(observables.len());
        for &observable in observables {
            let op = CompiledPauliSum::<T>::new(observable, self.n_qubits, Imaginary::Skip, false)?;
            let mut h_psi = vec![T::ZERO; self.amps.len()];
            op.apply(&final_state.amps, &mut h_psi);
            values.push(dot(&final_state.amps, &h_psi).to_complex().re);
            lambdas.push(h_psi);
        }

        let steps = backward_steps::<T>(circuit, &bound)?;
        let mut gradients = vec![vec![0.0; parameters.len()]; observables.len()];
        for step in &steps {
            match step {
                Step::Overlap(g, terms) => {
                    for (lambda, grad) in lambdas.iter().zip(&mut gradients) {
                        let ov = g.overlap(lambda, &final_state.amps);
                        for &(parameter, scale) in terms {
                            grad[parameter] += scale * ov.im;
                        }
                    }
                }
                Step::Apply(op) => {
                    op.apply(&mut final_state.amps);
                    for lambda in &mut lambdas {
                        op.apply(lambda);
                    }
                }
            }
        }
        Ok((values, gradients))
    }

    /// Evaluate [`expectation_gradient`](Self::expectation_gradient) over a
    /// batch of parameter vectors in parallel, compiling `observable` once.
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
        let op = CompiledPauliSum::<T>::new(observable, self.n_qubits, Imaginary::Skip, false)?;
        let results: Result<Vec<(f64, Vec<f64>)>, Error> = parameters_batch
            .par_iter()
            .map(|&parameters| {
                let bound = circuit.bind(parameters)?;
                let mut final_state = self.clone();
                final_state.run(&bound)?;
                let mut h_psi = vec![T::ZERO; self.amps.len()];
                op.apply(&final_state.amps, &mut h_psi);
                let value = dot(&final_state.amps, &h_psi).to_complex().re;
                let gradient = adjoint_gradient_in_place(
                    circuit,
                    &bound,
                    parameters.len(),
                    &mut final_state.amps,
                    &mut h_psi,
                )?;
                Ok((value, gradient))
            })
            .collect();
        let results = results?;
        let mut values = Vec::with_capacity(results.len());
        let mut grads = Vec::with_capacity(results.len());
        for (v, g) in results {
            values.push(v);
            grads.push(g);
        }
        Ok((values, grads))
    }
}
