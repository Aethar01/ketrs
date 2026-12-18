//! Exact time evolution `exp(-iHt)|ψ⟩` on the GPU.
//!
//! The same Krylov time-stepping as on the CPU (see
//! [`crate::statevector`]'s `evolve`), with every vector on the GPU and
//! only scalars coming back. Each step runs the Lanczos recurrence once to
//! build the tridiagonal matrix, downloading `α` and `β` as it goes, until
//! the basis covers the remaining time (checked every [`KRYLOV_CHECK`]
//! vectors, up to [`KRYLOV_MAX`]), then replays it from the stored
//! coefficients to accumulate `Σₖ yₖ vₖ`, which needs no downloads at all.
//! Memory is four statevectors (the state and three Lanczos vectors)
//! however long the basis.

use super::context::{Kernel, Push};
use super::gradient::{Sets, hamil_params, hamil_push};
use super::{GpuStatevector, ParamBuf, checked_u32, for_each_batch};
use crate::error::Error;
use crate::observable::PauliSum;
use crate::statevector::evolve::{
    KRYLOV_CHECK, KRYLOV_MAX, STEP_TOLERANCE, krylov_covers, krylov_partial_step,
};
use crate::statevector::krylov::breakdown;
use ash::vk;
use num_complex::Complex64 as C64;

/// Room for the dispatches' own parameters after the Hamiltonian's: a
/// replay takes at most ten slots per Lanczos vector.
const EXTRA_PARAMS: usize = 16 * (KRYLOV_MAX + 2);

impl GpuStatevector {
    /// Evolve by `exp(-iHt)` exactly (to about 1e-13 per step, or 1e-6 in
    /// single precision), on the GPU.
    /// See [`Statevector::evolve`](crate::Statevector::evolve); needs room
    /// for three more statevectors.
    pub fn evolve(&mut self, hamiltonian: &PauliSum, time: f64) -> Result<(), Error> {
        if self.precision.is_real() {
            return Err(Error::NotReal(
                "exp(-iHt) is complex; evolve needs GpuPrecision::Double or GpuPrecision::Single"
                    .into(),
            ));
        }
        let mut shift = 0.0;
        let mut rest = PauliSum::new();
        for (c, s) in hamiltonian.simplify(0.0).terms() {
            if s.weight() == 0 {
                shift += c;
            } else {
                rest.add(*c, s.clone());
            }
        }
        if !rest.terms().is_empty() {
            let (hamil, n_groups) = hamil_params(&rest, self.n_qubits, self.precision)?;
            let mut krylov = Krylov::new(self, &hamil, n_groups)?;
            krylov.evolve(time)?;
        }
        if shift != 0.0 {
            let mut params = ParamBuf::new(self.precision);
            let push = scale(&mut params, C64::cis(-shift * time), self.len())?;
            self.ensure_buffers(&params, 0)?;
            self.submit_dispatches(&[(Kernel::Phase, push)])?;
        }
        Ok(())
    }
}

/// The working state of a Krylov evolution: the state, three Lanczos
/// vectors whose roles rotate, and descriptor sets for every pair.
struct Krylov<'a> {
    psi: &'a mut GpuStatevector,
    vectors: [GpuStatevector; 3],
    /// `sets[i][j]`: vector `i` at binding 0, `j` as partner, where index 3
    /// is ψ.
    sets: [[vk::DescriptorSet; 4]; 4],
    _owner: Sets,
    /// Number of parameter slots occupied by `hamil.comp` at offset 0.
    hamil_len: usize,
    n_groups: u32,
}

impl<'a> Krylov<'a> {
    fn new(psi: &'a mut GpuStatevector, hamil: &ParamBuf, n_groups: u32) -> Result<Self, Error> {
        let vectors = [(); 3].map(|()| {
            GpuStatevector::allocate(&psi.ctx, psi.n_qubits, psi.chunk_bits, psi.precision)
        });
        let [a, b, c] = vectors;
        let vectors = [a?, b?, c?];
        // Size ψ's buffers for the largest submission now: the sets below
        // point at them, so they must not move. Upload the Hamiltonian once at
        // offset 0; subsequent submissions only write `extra` after it.
        let per = Kernel::Overlap.groups(psi.len() as u64) as usize;
        let word_bytes = psi.real_bytes() as usize;
        psi.ensure_buffer_capacities(
            (hamil.len() + EXTRA_PARAMS) * word_bytes,
            (RECORDS + per) * psi.amplitude_bytes() as usize,
        )?;
        psi.params.try_write(hamil.as_bytes())?;
        let mut owner = Sets::new(&psi.ctx);
        let mut sets = [[vk::DescriptorSet::null(); 4]; 4];
        let state = |k: usize| if k == 3 { &*psi } else { &vectors[k] };
        for (i, row) in sets.iter_mut().enumerate() {
            for (j, set) in row.iter_mut().enumerate() {
                *set = owner.pair(state(i), state(j), psi)?;
            }
        }
        Ok(Krylov {
            psi,
            vectors,
            sets,
            _owner: owner,
            hamil_len: hamil.len(),
            n_groups,
        })
    }

    fn amps(&self) -> usize {
        self.psi.len()
    }

    /// Upload `extra` directly after the Hamiltonian's parameters (without
    /// re-uploading `hamil`) and run `dispatches` (with offsets relative to
    /// `extra`) in bounded batches.
    fn submit(
        &mut self,
        extra: &ParamBuf,
        dispatches: &[(vk::DescriptorSet, Kernel, Push)],
    ) -> Result<(), Error> {
        let base = checked_u32(self.hamil_len, "Hamiltonian parameter buffer offset")?;
        let byte_offset = self.hamil_len * self.psi.real_bytes() as usize;
        let extra_bytes = extra.as_bytes();
        let fits = byte_offset
            .checked_add(extra_bytes.len())
            .is_some_and(|end| end as u64 <= self.psi.params.size());
        if !fits {
            return Err(Error::InvalidArgument(format!(
                "Krylov parameters exceed buffer capacity: offset {byte_offset} + {} bytes > {} bytes",
                extra_bytes.len(),
                self.psi.params.size()
            )));
        }
        if !extra_bytes.is_empty() {
            self.psi.params.write_at(byte_offset, extra_bytes)?;
        }
        let amps = self.amps() as u64;
        let n_groups = self.n_groups as u64;
        for_each_batch(
            dispatches.len(),
            |i| {
                if dispatches[i].1 == Kernel::Hamil {
                    amps * n_groups / 4 + amps
                } else {
                    amps
                }
            },
            |range| {
                let batch = dispatches[range]
                    .iter()
                    .map(|&(set, kernel, push)| {
                        let offset = if kernel == Kernel::Hamil {
                            0
                        } else {
                            push.offset.checked_add(base).ok_or_else(|| {
                                Error::Gpu("parameter buffer offset exceeds u32::MAX".into())
                            })?
                        };
                        Ok((set, kernel, Push { offset, ..push }))
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                self.psi.submit_with_sets(&batch)
            },
        )
    }

    /// Copy ψ into vector `v`.
    fn copy_psi_to(&self, v: usize) -> Result<(), Error> {
        self.psi.copy_chunks_to(&self.vectors[v])
    }

    /// `‖ψ‖`.
    fn psi_norm(&mut self) -> Result<f64, Error> {
        let mut extra = ParamBuf::new(self.psi.precision);
        let set = self.sets[3][3];
        let push = overlap(&mut extra, 0, self.amps())?;
        self.submit(&extra, &[(set, Kernel::Overlap, push)])?;
        let per = Kernel::Overlap.groups(self.amps() as u64) as usize;
        let sum: C64 = self.psi.read_output(per)?.iter().sum();
        Ok(sum.re.sqrt())
    }

    /// `ψ ← exp(-iHt) ψ` in adaptive Krylov steps.
    fn evolve(&mut self, time: f64) -> Result<(), Error> {
        let amps = self.amps();
        let precision = self.psi.precision;
        let tolerance = STEP_TOLERANCE.max(10.0 * precision.epsilon());
        let mut remaining = time;
        while remaining != 0.0 {
            let beta0 = self.psi_norm()?;
            if beta0 == 0.0 {
                break;
            }

            // Pass 1: the recurrence, `KRYLOV_CHECK` steps per submission.
            // Fused `hamil.comp` computes w = Hv and α = Re⟨v|w⟩ in one pass,
            // fused `axpy.comp` computes the final orthogonalisation step and
            // ‖w‖² in one pass, and `lanczos.comp` reduces α and β on the GPU.
            let (mut alphas, mut betas): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
            let mut covered = None;
            let (mut prev, mut v, mut w) = (0usize, 1usize, 2usize);
            self.copy_psi_to(v)?;
            let per = Kernel::Overlap.groups(amps as u64) as usize;
            let units = amps as u64;
            let mut k = 0;
            'basis: while k < KRYLOV_MAX {
                let end = (k + KRYLOV_CHECK).min(KRYLOV_MAX);
                let mut extra = ParamBuf::new(precision);
                // A block of 8 parameter slots per step, plus one for the step
                // after the batch: scale_v (4 slots as a phase), −β_prev (2),
                // and −α (2). The first step's come from the host; the rest
                // from `lanczos.comp`.
                let block = |j: usize| checked_u32(8 * (j - k), "Krylov parameter block offset");
                let (scale_v, beta_prev) = match k {
                    0 => (1.0 / beta0, 0.0),
                    _ => (1.0 / betas[k - 1], betas[k - 1]),
                };
                for val in [scale_v, 0.0, scale_v, 0.0, -beta_prev, 0.0, 0.0, 0.0] {
                    extra.push_real(val);
                }
                extra.resize_zero(extra.len() + 8 * (end - k));
                let mut dispatches = Vec::new();
                for j in k..end {
                    let at = block(j)?;
                    let plain = |offset: u32| Push {
                        units,
                        offset,
                        ..Push::default()
                    };
                    let with_norm = |offset: u32| Push {
                        a: 1,
                        c: RECORDS as u64,
                        units,
                        offset,
                        ..Push::default()
                    };
                    // v ← v · scale; w = H v & α = Re⟨v|w⟩.
                    dispatches.push((self.sets[v][v], Kernel::Phase, plain(at)));
                    dispatches.push((
                        self.sets[v][w],
                        Kernel::Hamil,
                        Push {
                            a: 1,
                            b: self.n_groups as u64,
                            c: RECORDS as u64,
                            units,
                            offset: 0,
                            ..Push::default()
                        },
                    ));
                    dispatches.push((
                        self.sets[w][v],
                        Kernel::Lanczos,
                        lanczos(0, j - k, per, at + 6),
                    ));
                    // w ← w − α v − β v_prev & β = ‖w‖.
                    if j == 0 {
                        dispatches.push((self.sets[v][w], Kernel::Axpy, with_norm(at + 6)));
                    } else {
                        dispatches.push((self.sets[v][w], Kernel::Axpy, plain(at + 6)));
                        dispatches.push((self.sets[prev][w], Kernel::Axpy, with_norm(at + 4)));
                    }
                    dispatches.push((
                        self.sets[w][w],
                        Kernel::Lanczos,
                        lanczos(1, j - k, per, block(j + 1)?),
                    ));
                    (prev, v, w) = (v, w, prev);
                }
                self.submit(&extra, &dispatches)?;
                for (j, record) in (k..end).zip(self.psi.read_output(end - k)?) {
                    let (alpha, beta) = (record.re, record.im);
                    alphas.push(alpha);
                    betas.push(beta);
                    let m = j + 1;
                    // A closed Krylov space is invariant: the step is exact.
                    let closed = beta <= breakdown(&alphas);
                    if closed || m.is_multiple_of(KRYLOV_CHECK) || m == KRYLOV_MAX {
                        let residual = if closed { 0.0 } else { beta };
                        covered =
                            krylov_covers(&alphas, &betas[..m - 1], residual, remaining, tolerance);
                        if covered.is_some() || closed {
                            break 'basis;
                        }
                    }
                }
                k = end;
            }
            let m = alphas.len();
            let (dt, y) = match covered {
                Some(y) => (remaining, y),
                None => krylov_partial_step(
                    &alphas,
                    &betas[..m - 1],
                    betas[m - 1],
                    remaining,
                    time,
                    tolerance,
                )?,
            };

            // Pass 2: replay from the stored coefficients, ψ ← β₀ Σ yₖ vₖ.
            // Since v₀ = ψ / β₀, the k = 0 term is simply ψ ← y₀ · ψ (saving
            // a zero-fill pass and the first axpy).
            let mut extra = ParamBuf::new(precision);
            if m == 1 {
                let push = scale(&mut extra, y[0], amps)?;
                self.submit(&extra, &[(self.sets[3][3], Kernel::Phase, push)])?;
            } else {
                let (mut prev, mut v, mut w) = (0usize, 1usize, 2usize);
                self.copy_psi_to(v)?;
                let mut dispatches = vec![
                    (
                        self.sets[v][v],
                        Kernel::Phase,
                        scale(&mut extra, C64::new(1.0 / beta0, 0.0), amps)?,
                    ),
                    (
                        self.sets[3][3],
                        Kernel::Phase,
                        scale(&mut extra, y[0], amps)?,
                    ),
                ];
                for k in 0..m {
                    if k > 0 {
                        dispatches.push((
                            self.sets[v][3],
                            Kernel::Axpy,
                            axpy(&mut extra, y[k] * beta0, amps)?,
                        ));
                    }
                    if k + 1 == m {
                        break;
                    }
                    dispatches.push((
                        self.sets[v][w],
                        Kernel::Hamil,
                        hamil_push(self.n_groups, amps),
                    ));
                    dispatches.push((
                        self.sets[v][w],
                        Kernel::Axpy,
                        axpy(&mut extra, C64::new(-alphas[k], 0.0), amps)?,
                    ));
                    if k > 0 {
                        dispatches.push((
                            self.sets[prev][w],
                            Kernel::Axpy,
                            axpy(&mut extra, C64::new(-betas[k - 1], 0.0), amps)?,
                        ));
                    }
                    (prev, v, w) = (v, w, prev);
                    dispatches.push((
                        self.sets[v][v],
                        Kernel::Phase,
                        scale(&mut extra, C64::new(1.0 / betas[k], 0.0), amps)?,
                    ));
                }
                self.submit(&extra, &dispatches)?;
            }
            remaining = if dt == remaining { 0.0 } else { remaining - dt };
        }
        Ok(())
    }
}

/// Output slots before the overlaps' partial sums, where `lanczos.comp`
/// records each step of a batch's `(α, β)`.
const RECORDS: usize = KRYLOV_CHECK;

/// `lanczos.comp` for one step's α (`mode` 0) or β (1) from the `per`
/// partial sums after [`RECORDS`], recorded in slot `record`, writing
/// coefficients at `offset`.
fn lanczos(mode: u32, record: usize, per: usize, offset: u32) -> Push {
    Push {
        a: mode as u64,
        b: record as u64,
        c: RECORDS as u64,
        units: per as u64,
        offset,
        ..Push::default()
    }
}

/// `phase.comp` multiplying every amplitude by `a`.
fn scale(extra: &mut ParamBuf, a: C64, amps: usize) -> Result<Push, Error> {
    let offset = checked_u32(extra.len(), "parameter buffer offset")?;
    extra.push_cplx(a);
    extra.push_cplx(a);
    Ok(Push {
        units: amps as u64,
        offset,
        ..Push::default()
    })
}

/// `axpy.comp`: partner += a · state.
fn axpy(extra: &mut ParamBuf, a: C64, amps: usize) -> Result<Push, Error> {
    let offset = checked_u32(extra.len(), "parameter buffer offset")?;
    extra.push_cplx(a);
    Ok(Push {
        units: amps as u64,
        offset,
        ..Push::default()
    })
}

/// `overlap.comp` with `G = 1`: `⟨partner|state⟩` into partial sums at
/// `output`.
fn overlap(extra: &mut ParamBuf, output: u32, amps: usize) -> Result<Push, Error> {
    let offset = checked_u32(extra.len(), "parameter buffer offset")?;
    extra.push_u64(0);
    extra.push_u64(0);
    extra.push_cplx(C64::new(1.0, 0.0));
    Ok(Push {
        a: 0,
        b: 1,
        c: output as u64,
        units: amps as u64,
        offset,
        ..Push::default()
    })
}
