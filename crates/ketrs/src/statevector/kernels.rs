//! Gate application kernels, generic over the amplitude type.
//!
//! Operations are first converted to [`Prepared`] form: matrices in the
//! amplitude type, with the cheapest kernel chosen. This happens once per
//! circuit, and is where a real statevector rejects complex gates.
//!
//! Every kernel is built on [`for_each_pair`], which hands out matching
//! slices `lo` and `hi` where `hi[j]` is `lo[j]` with one bit set. Large
//! states are split across threads there, so the kernels stay serial.
//! `tests/common` keeps a plain index-loop version these are checked against.
//!
//! Large states don't fit in cache, so each gate streams the whole state
//! through memory. [`run`] reduces that by applying batches of gates tile
//! by tile (see [`Tile`]), keeping each tile in cache. A tile need only
//! include the qubits a gate mixes: controls and diagonal factors on other
//! qubits are fixed within each tile. Batches take gates out of order
//! where they commute, so one pass can cover many layers of a circuit.

use crate::circuit::Operation;
use crate::error::Error;
use crate::observable::PauliMasks;
use crate::scalar::{Scalar, convert_matrix};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::VecDeque;

/// States with at least this many amplitudes are processed in parallel.
pub(super) const PARALLEL_THRESHOLD: usize = 1 << 16;

/// Gates acting only on qubits below this are run block by block, on
/// blocks of `2^CACHE_BLOCK_QUBITS` amplitudes (256 KiB of complex values,
/// inside L2). Must stay below `PARALLEL_THRESHOLD` so per-block kernels run
/// serially.
pub(super) const CACHE_BLOCK_QUBITS: usize = 14;

/// Cache-blocking tile size (log₂ amplitudes) scaled by `size_of::<T>()` to
/// target ~256 KiB per tile: 14 for 16-byte `C64`, 15 for 8-byte `f64`/`C32`,
/// and 16 for 4-byte `f32`.
pub(super) const fn cache_block_qubits<T>() -> usize {
    let bytes = std::mem::size_of::<T>();
    if bytes <= 4 {
        CACHE_BLOCK_QUBITS + 2
    } else if bytes <= 8 {
        CACHE_BLOCK_QUBITS + 1
    } else {
        CACHE_BLOCK_QUBITS
    }
}

/// Minimum slice length for inner kernel parallelism. Kept strictly above a
/// single tile (`1 << cache_block_qubits::<T>()`) so per-tile kernels run
/// serially while tiles themselves run in parallel.
#[inline]
const fn parallel_threshold<T>() -> usize {
    let min_for_tile = 1usize << (cache_block_qubits::<T>() + 1);
    if PARALLEL_THRESHOLD > min_for_tile {
        PARALLEL_THRESHOLD
    } else {
        min_for_tile
    }
}

/// Amplitudes handed to each parallel task.
pub(super) const BLOCK: usize = 1 << 12;

/// Gates on qubits below this have runs too short to hand to the kernels
/// one at a time, so they go to strided kernels that walk whole blocks.
const LOW_QUBITS: usize = 3;

/// Diagonal gates whose qubits are all below this are applied as one
/// repeating pattern of `2^PATTERN_QUBITS` factors at most.
const PATTERN_QUBITS: usize = 4;

/// An operation ready to apply to amplitudes of type `T`.
#[derive(Clone)]
pub(super) enum Prepared<T> {
    Pair {
        op: PairOp<T>,
        target: usize,
    },
    Controlled {
        op: PairOp<T>,
        control: usize,
        target: usize,
    },
    Swap(usize, usize),
    /// `op` on `target` where every bit of the mask `controls` is set.
    MultiControlled {
        op: PairOp<T>,
        controls: usize,
        target: usize,
    },
    /// Exchange `a` and `b` where every bit of the mask `controls` is set.
    ControlledSwap {
        controls: usize,
        a: usize,
        b: usize,
    },
    /// A 4×4 matrix with basis index `2·b(q1) + b(q0)`.
    Quad {
        op: QuadOp<T>,
        q0: usize,
        q1: usize,
    },
    Pauli {
        masks: PauliMasks,
        op: RotationOp<T>,
    },
    /// Any `2^m × 2^m` matrix on `qubits`, basis bit `k` for `qubits[k]`,
    /// kept as each row's nonzero entries.
    Dense {
        qubits: Vec<usize>,
        rows: Vec<Vec<(usize, T)>>,
    },
    /// Multiply every amplitude by a factor: what a diagonal gate on
    /// qubits outside a tile does within it.
    Scale(T),
}

/// The bit mask of `qubits`.
fn mask(qubits: &[usize]) -> usize {
    qubits.iter().fold(0, |acc, q| acc | 1 << q)
}

impl<T: Scalar> Prepared<T> {
    /// A dense row-major `matrix` on `qubits` (see [`apply_dense`]).
    pub(super) fn dense(qubits: &[usize], matrix: &[T]) -> Self {
        let dim = 1 << qubits.len();
        assert_eq!(matrix.len(), dim * dim);
        // Superoperators of common channels are mostly zeros.
        let rows = (0..dim)
            .map(|r| {
                (0..dim)
                    .filter(|&c| matrix[r * dim + c] != T::ZERO)
                    .map(|c| (c, matrix[r * dim + c]))
                    .collect()
            })
            .collect();
        Prepared::Dense {
            qubits: qubits.to_vec(),
            rows,
        }
    }

    /// Fails with [`Error::NotReal`] if `T` can't represent the operation.
    pub(super) fn new(op: &Operation) -> Result<Self, Error> {
        let not_real = || {
            Error::NotReal(format!(
                "{op:?} has complex entries; use a complex statevector"
            ))
        };
        Ok(match op {
            Operation::Gate { gate, target } => Prepared::Pair {
                op: PairOp::new(&gate.matrix()).ok_or_else(not_real)?,
                target: *target,
            },
            Operation::Controlled {
                gate,
                control,
                target,
            } => Prepared::Controlled {
                op: PairOp::new(&gate.matrix()).ok_or_else(not_real)?,
                control: *control,
                target: *target,
            },
            Operation::Swap(a, b) => Prepared::Swap(*a, *b),
            Operation::MultiControlled {
                gate,
                controls,
                target,
            } => Prepared::MultiControlled {
                op: PairOp::new(&gate.matrix()).ok_or_else(not_real)?,
                controls: mask(controls),
                target: *target,
            },
            Operation::ControlledSwap { controls, a, b } => Prepared::ControlledSwap {
                controls: mask(controls),
                a: *a,
                b: *b,
            },
            Operation::Unitary2 { matrix, qubits } => Prepared::Quad {
                op: QuadOp::new(matrix).ok_or_else(not_real)?,
                q0: qubits[0],
                q1: qubits[1],
            },
            Operation::PauliRotation { pauli, theta } => {
                let masks = pauli.masks();
                Prepared::Pauli {
                    masks,
                    op: RotationOp::new(masks, *theta).ok_or_else(not_real)?,
                }
            }
            Operation::QuditUnitary1 { .. }
            | Operation::QuditUnitary2 { .. }
            | Operation::QuditRotation { .. }
            | Operation::Evolve { .. } => {
                return Err(Error::InvalidArgument(
                    "Statevector requires qubit (d=2) operations; use QuditStatevector / QuditMps \
                     or lower with Circuit::to_qubit_circuit()"
                        .into(),
                ));
            }
            Operation::Repeat { .. } => {
                return Err(Error::InvalidArgument(
                    "Repeat operations must be executed through DenseState::run or apply".into(),
                ));
            }
        })
    }

    /// The qubits acted on, as a bit mask.
    pub(super) fn qubit_mask(&self) -> usize {
        match *self {
            Prepared::Pair { target, .. } => 1 << target,
            Prepared::Controlled {
                control, target, ..
            } => 1 << control | 1 << target,
            Prepared::Swap(a, b) => 1 << a | 1 << b,
            Prepared::MultiControlled {
                controls, target, ..
            } => controls | 1 << target,
            Prepared::ControlledSwap { controls, a, b } => controls | 1 << a | 1 << b,
            Prepared::Quad { q0, q1, .. } => 1 << q0 | 1 << q1,
            Prepared::Pauli { masks, .. } => masks.x | masks.z,
            Prepared::Dense { ref qubits, .. } => qubits.iter().fold(0, |acc, q| acc | 1 << q),
            Prepared::Scale(_) => 0,
        }
    }

    /// The qubits the operation acts on as more than a control or a phase:
    /// those on which it doesn't commute with `Z`. A tile must include
    /// these; the rest are fixed within each tile (see [`localize`]).
    ///
    /// [`localize`]: Self::localize
    pub(super) fn active_mask(&self) -> usize {
        let diagonal = |op: &PairOp<T>| matches!(op, PairOp::Diagonal(..));
        match *self {
            Prepared::Pair { ref op, target }
            | Prepared::Controlled { ref op, target, .. }
            | Prepared::MultiControlled { ref op, target, .. } => {
                if diagonal(op) {
                    0
                } else {
                    1 << target
                }
            }
            Prepared::Swap(a, b) | Prepared::ControlledSwap { a, b, .. } => 1 << a | 1 << b,
            Prepared::Quad {
                op: QuadOp::Diagonal(_),
                ..
            } => 0,
            Prepared::Pauli { masks, ref op } => match op {
                RotationOp::Diagonal { .. } => 0,
                RotationOp::Pairing { .. } => masks.x,
            },
            Prepared::Quad { .. } | Prepared::Dense { .. } | Prepared::Scale(_) => {
                self.qubit_mask()
            }
        }
    }

    /// The operation as phase factors, if it is diagonal on at most two
    /// qubits: `(mask, f)` multiplies every amplitude whose index has all
    /// bits of `mask` set by `f`. Factors of `diag(d₀, d₁)` other than `d₀ = 1`
    /// are taken relative to `d₀`, which may round by an ulp.
    fn phase_terms(&self) -> Option<Vec<(usize, T)>> {
        let mut terms = Vec::with_capacity(4);
        let mut push = |mask: usize, f: T| {
            if f != T::ONE {
                terms.push((mask, f));
            }
        };
        match *self {
            Prepared::Scale(f) => push(0, f),
            Prepared::Pair {
                op: PairOp::Diagonal(d0, d1),
                target,
            } => {
                let r = try_ratio(d1, d0)?;
                push(0, d0);
                push(1 << target, r);
            }
            Prepared::Controlled {
                op: PairOp::Diagonal(d0, d1),
                control,
                target,
            } => {
                let r = try_ratio(d1, d0)?;
                push(1 << control, d0);
                push(1 << control | 1 << target, r);
            }
            Prepared::Quad {
                op: QuadOp::Diagonal(d),
                q0,
                q1,
            } => quad_terms(d, q0, q1)?
                .into_iter()
                .for_each(|(m, f)| push(m, f)),
            Prepared::Pauli {
                masks,
                op: RotationOp::Diagonal { plus, minus },
            } => {
                let z = masks.z;
                match z.count_ones() {
                    0 => push(0, plus),
                    1 => {
                        let r = try_ratio(minus, plus)?;
                        push(0, plus);
                        push(z, r);
                    }
                    2 => {
                        let (a, b) = (
                            z.trailing_zeros() as usize,
                            usize::BITS as usize - 1 - z.leading_zeros() as usize,
                        );
                        quad_terms([plus, minus, minus, plus], a, b)?
                            .into_iter()
                            .for_each(|(m, f)| push(m, f));
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
        Some(terms)
    }

    /// The same operation on `tile`'s amplitudes. The tile must include
    /// the [active](Self::active_mask) qubits; controls and phases on the
    /// others are settled tile by tile from the tile's base index.
    pub(super) fn localize(&self, tile: &Tile) -> Local<T> {
        let inside = |qubit: usize| tile.qubits() >> qubit & 1 == 1;
        let q = |qubit: usize| tile.local(1 << qubit).trailing_zeros() as usize;
        let local = |mask: usize| tile.local(mask & tile.qubits());
        let outside = |mask: usize| mask & !tile.qubits();
        let scale = |d: T| (d != T::ONE).then_some(Prepared::Scale(d));
        // A diagonal gate whose target is outside: select its factor by
        // the target, applied where the local `controls` are all set.
        let by_target = |target: usize, d0: T, d1: T, controls: usize| {
            let factor = |d: T| match controls {
                0 => scale(d),
                _ => {
                    let c = usize::BITS as usize - 1 - controls.leading_zeros() as usize;
                    (d != T::ONE).then(|| {
                        with_controls(PairOp::Diagonal(T::ONE, d), controls & !(1 << c), c)
                    })
                }
            };
            Local::select(1 << target, vec![factor(d0), factor(d1)])
        };
        match *self {
            Prepared::Pair { ref op, target } if inside(target) => Local::fixed(Prepared::Pair {
                op: op.clone(),
                target: q(target),
            }),
            Prepared::Pair { ref op, target } => {
                let PairOp::Diagonal(d0, d1) = *op else {
                    unreachable!("active qubits are inside the tile")
                };
                Local::select(1 << target, vec![scale(d0), scale(d1)])
            }
            Prepared::Controlled {
                ref op,
                control,
                target,
            } => {
                let controls = local(1 << control);
                let mut l = if inside(target) {
                    Local::fixed(with_controls(op.clone(), controls, q(target)))
                } else {
                    let PairOp::Diagonal(d0, d1) = *op else {
                        unreachable!("active qubits are inside the tile")
                    };
                    by_target(target, d0, d1, controls)
                };
                l.controls = outside(1 << control);
                l
            }
            Prepared::MultiControlled {
                ref op,
                controls,
                target,
            } => {
                let mut l = if inside(target) {
                    Local::fixed(with_controls(op.clone(), local(controls), q(target)))
                } else {
                    let PairOp::Diagonal(d0, d1) = *op else {
                        unreachable!("active qubits are inside the tile")
                    };
                    by_target(target, d0, d1, local(controls))
                };
                l.controls = outside(controls);
                l
            }
            Prepared::Swap(a, b) => Local::fixed(Prepared::Swap(q(a), q(b))),
            Prepared::ControlledSwap { controls, a, b } => {
                let (a, b) = (q(a), q(b));
                let mut l = Local::fixed(match local(controls) {
                    0 => Prepared::Swap(a, b),
                    controls => Prepared::ControlledSwap { controls, a, b },
                });
                l.controls = outside(controls);
                l
            }
            Prepared::Quad {
                op: QuadOp::Diagonal(d),
                q0,
                q1,
            } => match (inside(q0), inside(q1)) {
                (true, true) => Local::fixed(Prepared::Quad {
                    op: QuadOp::Diagonal(d),
                    q0: q(q0),
                    q1: q(q1),
                }),
                (true, false) => Local::select(
                    1 << q1,
                    (0..2)
                        .map(|b| {
                            let op = PairOp::Diagonal(d[2 * b], d[2 * b + 1]);
                            (!op.is_identity()).then_some(Prepared::Pair { op, target: q(q0) })
                        })
                        .collect(),
                ),
                (false, true) => Local::select(
                    1 << q0,
                    (0..2)
                        .map(|b| {
                            let op = PairOp::Diagonal(d[b], d[2 + b]);
                            (!op.is_identity()).then_some(Prepared::Pair { op, target: q(q1) })
                        })
                        .collect(),
                ),
                (false, false) => Local::select(
                    1 << q0 | 1 << q1,
                    // Selector bit 0 is the lower of the two qubits.
                    (0..4)
                        .map(|i| {
                            let (lower, upper) = (i & 1, i >> 1);
                            let (b0, b1) = if q0 < q1 {
                                (lower, upper)
                            } else {
                                (upper, lower)
                            };
                            scale(d[2 * b1 + b0])
                        })
                        .collect(),
                ),
            },
            Prepared::Pauli { masks, ref op } => {
                let local_masks = PauliMasks {
                    x: local(masks.x),
                    z: local(masks.z),
                    n_y: masks.n_y,
                };
                // An odd number of Z factors outside the tile flips the
                // sign of P within it.
                let (even, odd) = match *op {
                    RotationOp::Diagonal { plus, minus } if local_masks.z == 0 => {
                        return Local::parity(outside(masks.z), vec![scale(plus), scale(minus)]);
                    }
                    RotationOp::Diagonal { plus, minus } => (
                        RotationOp::Diagonal { plus, minus },
                        RotationOp::Diagonal {
                            plus: minus,
                            minus: plus,
                        },
                    ),
                    RotationOp::Pairing { cos, factor } => (
                        RotationOp::Pairing { cos, factor },
                        RotationOp::Pairing {
                            cos,
                            factor: -factor,
                        },
                    ),
                };
                let pauli = |op| {
                    Some(Prepared::Pauli {
                        masks: local_masks,
                        op,
                    })
                };
                Local::parity(outside(masks.z), vec![pauli(even), pauli(odd)])
            }
            Prepared::Quad { .. } | Prepared::Dense { .. } | Prepared::Scale(_) => {
                let mut local = self.clone();
                match &mut local {
                    Prepared::Quad { q0, q1, .. } => (*q0, *q1) = (q(*q0), q(*q1)),
                    Prepared::Dense { qubits, .. } => qubits.iter_mut().for_each(|x| *x = q(*x)),
                    _ => {}
                }
                Local::fixed(local)
            }
        }
    }

    /// Apply to `amps`; qubits must be valid for its length.
    pub(super) fn apply(&self, amps: &mut [T]) {
        match self {
            Prepared::Pair { op, target } if *target < LOW_QUBITS => {
                let stride = 1 << target;
                if let PairOp::Diagonal(d0, d1) = *op {
                    let (p, len) = pattern(stride, d0, d1);
                    for_each_block(amps, |block| scale_by(block, &p[..len]))
                } else {
                    let m = op.matrix();
                    for_each_block(amps, |block| T::apply_pair_strided(&m, block, stride))
                }
            }
            Prepared::Pair { op, target } => {
                for_each_pair(amps, *target, 1, |_, lo, hi| op.apply(lo, hi))
            }
            Prepared::Controlled {
                op,
                control,
                target,
            } => apply_controlled(amps, op, *control, *target),
            Prepared::Swap(a, b) => apply_swap(amps, *a, *b),
            Prepared::MultiControlled {
                op,
                controls,
                target,
            } => {
                let t = 1 << target;
                for_each_fixed_pair(
                    amps,
                    *controls,
                    t,
                    t,
                    |lo, hi| op.apply(lo, hi),
                    |x, y| op.apply_one(x, y),
                )
            }
            Prepared::ControlledSwap { controls, a, b } => {
                let (a, b) = (1 << a, 1 << b);
                for_each_fixed_pair(
                    amps,
                    controls | a,
                    b,
                    a | b,
                    |lo, hi| lo.swap_with_slice(hi),
                    std::mem::swap,
                )
            }
            Prepared::Quad { op, q0, q1 } => apply_quad(amps, op, *q0, *q1),
            Prepared::Pauli { masks, op, .. } => apply_pauli_rotation(amps, *masks, op),
            Prepared::Dense { qubits, rows } => apply_dense(amps, qubits, rows),
            Prepared::Scale(f) => for_each_block(amps, |block| T::scale_slice(block, *f)),
        }
    }
}

/// `a / b`, exactly `a` when `b = 1`, or `None` when `b` is near zero
/// (non-unitary diagonal Kraus operators or superoperators).
fn try_ratio<T: Scalar>(a: T, b: T) -> Option<T> {
    if b == T::ONE {
        Some(a)
    } else if b.norm_sqr() < 1e-12 {
        None
    } else {
        Some(a * T::from_complex(b.to_complex().inv())?)
    }
}

/// `diag(d)` on `q0, q1` (basis index `2·b(q1) + b(q0)`) as phase terms
/// (see [`Prepared::phase_terms`]): `d₀`, then `d₁/d₀` and `d₂/d₀` on each
/// qubit, then what remains where both are set. Returns `None` if any
/// denominator is near zero.
fn quad_terms<T: Scalar>(d: [T; 4], q0: usize, q1: usize) -> Option<[(usize, T); 4]> {
    let a = try_ratio(d[1], d[0])?;
    let b = try_ratio(d[2], d[0])?;
    let c = try_ratio(try_ratio(d[3], d[0])?, a * b)?;
    Some([
        (0, d[0]),
        (1 << q0, a),
        (1 << q1, b),
        (1 << q0 | 1 << q1, c),
    ])
}

/// `op` on `target` where every bit of `controls` is set, with the
/// cheapest kernel for the number of controls.
fn with_controls<T>(op: PairOp<T>, controls: usize, target: usize) -> Prepared<T> {
    match controls.count_ones() {
        0 => Prepared::Pair { op, target },
        1 => Prepared::Controlled {
            op,
            control: controls.trailing_zeros() as usize,
            target,
        },
        _ => Prepared::MultiControlled {
            op,
            controls,
            target,
        },
    }
}

/// One of several variants of something, chosen tile by tile from the
/// tile's base index: none unless the base has every bit of `controls`
/// set, otherwise the variant chosen by the base's bits in `select` (in
/// order) or the parity of its bits in `parity`. At most one of those is
/// nonzero, and a variant of `None` leaves the tile as it is.
pub(super) struct Selected<V> {
    controls: usize,
    select: usize,
    parity: usize,
    variants: Vec<Option<V>>,
}

/// An operation localised to a tile (see [`Prepared::localize`]).
pub(super) type Local<T> = Selected<Prepared<T>>;

impl<V> Selected<V> {
    fn fixed(op: V) -> Self {
        Self::select(0, vec![Some(op)])
    }

    fn select(select: usize, variants: Vec<Option<V>>) -> Self {
        Selected {
            controls: 0,
            select,
            parity: 0,
            variants,
        }
    }

    fn parity(parity: usize, variants: Vec<Option<V>>) -> Self {
        Selected {
            controls: 0,
            select: 0,
            parity,
            variants,
        }
    }

    /// The variant for the tile starting at `base`.
    #[inline]
    fn pick(&self, base: usize) -> Option<&V> {
        if base & self.controls != self.controls {
            return None;
        }
        let index = extract(base, self.select) | ((base & self.parity).count_ones() & 1) as usize;
        self.variants[index].as_ref()
    }

    /// The same choice between `f` of each variant, or `None` if `f` fails
    /// for any.
    fn try_map<W>(&self, f: impl Fn(&V) -> Option<W>) -> Option<Selected<W>> {
        let variants = self
            .variants
            .iter()
            .map(|v| v.as_ref().map(&f).map_or(Some(None), |w| w.map(Some)))
            .collect::<Option<_>>()?;
        Some(Selected {
            controls: self.controls,
            select: self.select,
            parity: self.parity,
            variants,
        })
    }
}

impl<T: Scalar> Local<T> {
    /// Apply to the tile `amps` whose first amplitude has index `base`.
    #[inline]
    pub(super) fn apply(&self, base: usize, amps: &mut [T]) {
        if let Some(op) = self.pick(base) {
            op.apply(amps);
        }
    }

    /// The `(active, qubits)` masks of every variant together.
    fn masks(&self) -> (usize, usize) {
        self.variants.iter().flatten().fold((0, 0), |(a, q), op| {
            (a | op.active_mask(), q | op.qubit_mask())
        })
    }
}

/// The cheapest way to apply a 2×2 matrix to an amplitude pair.
#[derive(Clone)]
pub(super) enum PairOp<T> {
    General([[T; 2]; 2]),
    /// `diag(d0, d1)`; a factor of exactly 1 is skipped, so phase gates
    /// only touch half the state.
    Diagonal(T, T),
    /// Pauli X: swap the pair.
    Flip,
}

impl<T: Scalar> PairOp<T> {
    pub(super) fn new(m: &[[C64; 2]; 2]) -> Option<Self> {
        Some(Self::from_matrix(convert_matrix::<T, 2>(m)?))
    }

    pub(super) fn from_matrix(m: [[T; 2]; 2]) -> Self {
        if m[0][1] == T::ZERO && m[1][0] == T::ZERO {
            PairOp::Diagonal(m[0][0], m[1][1])
        } else if m[0][0] == T::ZERO && m[1][1] == T::ZERO && m[0][1] == T::ONE && m[1][0] == T::ONE
        {
            PairOp::Flip
        } else {
            PairOp::General(m)
        }
    }

    /// Apply `self` followed by `next`: matrix product `next · self`.
    pub(super) fn compose(&self, next: &Self) -> Self {
        if let (&PairOp::Diagonal(a0, a1), &PairOp::Diagonal(b0, b1)) = (self, next) {
            return PairOp::Diagonal(b0 * a0, b1 * a1);
        }
        let (a, b) = (self.matrix(), next.matrix());
        Self::from_matrix([
            [
                b[0][0] * a[0][0] + b[0][1] * a[1][0],
                b[0][0] * a[0][1] + b[0][1] * a[1][1],
            ],
            [
                b[1][0] * a[0][0] + b[1][1] * a[1][0],
                b[1][0] * a[0][1] + b[1][1] * a[1][1],
            ],
        ])
    }

    /// The matrix.
    fn matrix(&self) -> [[T; 2]; 2] {
        match *self {
            PairOp::General(m) => m,
            PairOp::Diagonal(d0, d1) => [[d0, T::ZERO], [T::ZERO, d1]],
            PairOp::Flip => [[T::ZERO, T::ONE], [T::ONE, T::ZERO]],
        }
    }

    fn is_identity(&self) -> bool {
        matches!(*self, PairOp::Diagonal(d0, d1) if d0 == T::ONE && d1 == T::ONE)
    }

    #[inline]
    fn apply(&self, lo: &mut [T], hi: &mut [T]) {
        match *self {
            PairOp::General(m) => T::apply_pair(&m, lo, hi),
            PairOp::Diagonal(d0, d1) => {
                scale(lo, d0);
                scale(hi, d1);
            }
            PairOp::Flip => lo.swap_with_slice(hi),
        }
    }

    #[inline]
    fn apply_one(&self, a: &mut T, b: &mut T) {
        match *self {
            PairOp::General(m) => {
                let (x, y) = (*a, *b);
                *a = m[0][0] * x + m[0][1] * y;
                *b = m[1][0] * x + m[1][1] * y;
            }
            PairOp::Diagonal(d0, d1) => {
                if d0 != T::ONE {
                    *a *= d0;
                }
                if d1 != T::ONE {
                    *b *= d1;
                }
            }
            PairOp::Flip => std::mem::swap(a, b),
        }
    }
}

/// A 4×4 matrix, with diagonal ones (fused phase gates) kept cheap.
#[derive(Clone)]
pub(super) enum QuadOp<T> {
    General(Box<[[T; 4]; 4]>),
    Diagonal([T; 4]),
}

impl<T: Scalar> QuadOp<T> {
    pub(super) fn new(m: &[[C64; 4]; 4]) -> Option<Self> {
        let m = convert_matrix::<T, 4>(m)?;
        let diagonal = (0..4).all(|r| (0..4).all(|c| r == c || m[r][c] == T::ZERO));
        Some(if diagonal {
            QuadOp::Diagonal(std::array::from_fn(|i| m[i][i]))
        } else {
            QuadOp::General(Box::new(m))
        })
    }
}

/// `exp(-iθ/2 · P)` in the form its kernel needs.
#[derive(Clone)]
pub(super) enum RotationOp<T> {
    /// `P` is diagonal: multiply by `plus` or `minus` by the parity of
    /// `j ∧ z`.
    Diagonal { plus: T, minus: T },
    /// `ψ_j ← cos ψ_j + factor · (±1) ψ_{j⊕x}`, with
    /// `factor = −i sin(θ/2) iⁿʸ`.
    Pairing { cos: T, factor: T },
}

impl<T: Scalar> RotationOp<T> {
    fn new(masks: PauliMasks, theta: f64) -> Option<Self> {
        let (sin, cos) = (theta / 2.0).sin_cos();
        Some(if masks.x == 0 {
            // The y phase is 1 here: a diagonal string has no Y.
            RotationOp::Diagonal {
                plus: T::from_complex(C64::cis(-theta / 2.0))?,
                minus: T::from_complex(C64::cis(theta / 2.0))?,
            }
        } else {
            RotationOp::Pairing {
                cos: T::from_real(cos),
                factor: T::from_complex(C64::new(0.0, -sin) * masks.y_phase())?,
            }
        })
    }
}

/// How many pending operations [`run`] looks through for ones that can
/// join a tile ahead of others they commute with.
const LOOKAHEAD: usize = 1024;

/// Apply every operation, in order up to reordering operations that
/// commute.
pub(super) fn run<T: Scalar>(amps: &mut [T], ops: &[Prepared<T>]) {
    let n_qubits = amps.len().trailing_zeros() as usize;
    let masks: Vec<_> = ops
        .iter()
        .map(|op| (op.active_mask(), op.qubit_mask()))
        .collect();
    let mut pending: VecDeque<usize> = (0..ops.len()).collect();
    let mut win_idx = Vec::with_capacity(LOOKAHEAD);
    let mut is_taken = [false; LOOKAHEAD];
    while let Some(&first) = pending.front() {
        let window = pending.len().min(LOOKAHEAD);
        win_idx.clear();
        win_idx.extend(pending.iter().take(window).copied());
        let candidates = win_idx.iter().map(|&i| masks[i]);
        let Some((tile, taken)) = Tile::cover(
            n_qubits,
            cache_block_qubits::<T>(),
            candidates,
            TileOrder::Reorder,
        ) else {
            // Too small to tile: every operation on the whole state.
            pending.iter().for_each(|&i| ops[i].apply(amps));
            return;
        };
        if taken.len() >= 2 {
            let local: Vec<_> = taken
                .iter()
                .map(|&t| ops[win_idx[t]].localize(&tile))
                .collect();
            let plan = plan_in_tile(local);
            tile.for_each([amps], |base, [block]| {
                for group in &plan {
                    group.apply(base, block);
                }
            });
            is_taken[..window].fill(false);
            taken.iter().for_each(|&t| is_taken[t] = true);
            pending.drain(..window);
            for j in (0..window).rev() {
                if !is_taken[j] {
                    pending.push_front(win_idx[j]);
                }
            }
        } else {
            ops[first].apply(amps);
            pending.pop_front();
        }
    }
}

/// Runs of at least this many diagonal operations on at most two qubits
/// each are applied together in one sweep over a tile.
const MIN_PHASE_RUN: usize = 3;

/// Part of a batch, in a tile: one operation, or a run of diagonal ones
/// as phase terms (see [`Prepared::phase_terms`]).
enum Group<T> {
    One(Local<T>),
    Phases(Vec<Selected<Vec<(usize, T)>>>),
}

impl<T: Scalar> Group<T> {
    /// Apply to the tile `amps` whose first amplitude has index `base`.
    fn apply(&self, base: usize, amps: &mut [T]) {
        match self {
            Group::One(op) => op.apply(base, amps),
            Group::Phases(ops) => {
                apply_phases(
                    amps,
                    ops.iter().filter_map(|op| op.pick(base)).flatten().copied(),
                );
            }
        }
    }
}

/// Group a batch localised to a tile into runs of diagonal operations,
/// taking them ahead of operations they commute with.
fn plan_in_tile<T: Scalar>(ops: Vec<Local<T>>) -> Vec<Group<T>> {
    let masks: Vec<_> = ops.iter().map(Local::masks).collect();
    let phases: Vec<_> = ops
        .iter()
        .map(|op| op.try_map(Prepared::phase_terms))
        .collect();
    let mut ops: Vec<_> = ops.into_iter().map(Some).collect();
    let mut phases: Vec<_> = phases.into_iter().map(Some).collect();
    let mut pending: VecDeque<usize> = (0..ops.len()).collect();
    let mut plan = Vec::new();
    while let Some(&first) = pending.front() {
        // A diagonal operation commutes with everything it passes over that
        // is diagonal on the qubits they share.
        let mut passed_active = 0;
        let mut run = Vec::new();
        for &i in &pending {
            let (active, touched) = masks[i];
            let diagonal = matches!(phases[i], Some(Some(_)));
            if diagonal && touched & passed_active == 0 {
                run.push(i);
            } else {
                passed_active |= active;
            }
        }
        if run.len() >= MIN_PHASE_RUN {
            let run = run
                .iter()
                .map(|&i| {
                    ops[i] = None;
                    phases[i].take().flatten().expect("planned once")
                })
                .collect();
            plan.push(Group::Phases(run));
            pending.retain(|&i| ops[i].is_some());
        } else {
            plan.push(Group::One(ops[first].take().expect("planned once")));
            pending.pop_front();
        }
    }
    plan
}

/// Low qubits in each row of [`apply_phases`].
const PHASE_ROW_QUBITS: usize = 7;
/// Maximum row length in [`apply_phases`].
const PHASE_ROW_LEN: usize = 1 << PHASE_ROW_QUBITS;
/// Inline stack capacity for phase term buckets inside [`apply_phases`].
const PHASE_INLINE_CAP: usize = 64;

/// A small stack-first buffer that avoids heap allocation while at most `N`
/// items are pushed, spilling to a `Vec` only if exceeded.
struct StackBuf<T: Copy, const N: usize> {
    inline: [T; N],
    len: usize,
    spill: Vec<T>,
}

impl<T: Copy, const N: usize> StackBuf<T, N> {
    #[inline]
    fn new(zero: T) -> Self {
        Self {
            inline: [zero; N],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        if !self.spill.is_empty() {
            self.spill.push(value);
        } else if self.len < N {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            self.spill.reserve(N * 2);
            self.spill.extend_from_slice(&self.inline);
            self.spill.push(value);
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0 && self.spill.is_empty()
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        if self.spill.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }
}

/// Multiply `amps` by phase terms (see [`Prepared::phase_terms`]) on at
/// most two qubits each, in one sweep. Each row of `2^PHASE_ROW_QUBITS`
/// amplitudes (fixed high bits) gets a table of factors, built by doubling
/// from one factor per low bit, with terms on the row's set high bits
/// folded into those.
fn apply_phases<T: Scalar>(amps: &mut [T], terms: impl IntoIterator<Item = (usize, T)>) {
    let r = PHASE_ROW_QUBITS.min(amps.len().trailing_zeros() as usize);
    let row_len = 1 << r;
    let low = row_len - 1;
    let mut scale = T::ONE;
    let mut single = [T::ONE; PHASE_ROW_QUBITS];
    // Terms on two low bits, on high bits only, and on a low and a high bit.
    let mut lows = StackBuf::<(usize, T), PHASE_INLINE_CAP>::new((0, T::ONE));
    let mut highs = StackBuf::<(usize, T), PHASE_INLINE_CAP>::new((0, T::ONE));
    let mut cross = StackBuf::<(usize, usize, T), PHASE_INLINE_CAP>::new((0, 0, T::ONE));
    for (mask, f) in terms {
        match (mask & low, mask & !low) {
            (0, 0) => scale *= f,
            (l, 0) if l.count_ones() == 1 => single[l.trailing_zeros() as usize] *= f,
            (_, 0) => lows.push((mask, f)),
            (0, _) => highs.push((mask, f)),
            (l, h) => cross.push((l.trailing_zeros() as usize, h, f)),
        }
    }
    if scale == T::ONE
        && single[..r].iter().all(|&f| f == T::ONE)
        && lows.is_empty()
        && highs.is_empty()
        && cross.is_empty()
    {
        return;
    }
    let low_table = (!lows.is_empty()).then(|| {
        let mut lt = [T::ONE; PHASE_ROW_LEN];
        for &(m, f) in lows.as_slice() {
            for (i, slot) in lt[..row_len].iter_mut().enumerate() {
                if i & m == m {
                    *slot *= f;
                }
            }
        }
        lt
    });
    let highs_slice = highs.as_slice();
    let cross_slice = cross.as_slice();
    let mut table_buf = [T::ONE; PHASE_ROW_LEN];
    let table = &mut table_buf[..row_len];
    for (row, chunk) in amps.chunks_exact_mut(row_len).enumerate() {
        let high = row << r;
        let mut factors = single;
        for &(bit, mask, f) in cross_slice {
            if high & mask == mask {
                factors[bit] *= f;
            }
        }
        table[0] = highs_slice
            .iter()
            .filter(|&&(m, _)| high & m == m)
            .fold(scale, |acc, &(_, f)| acc * f);
        for (bit, &f) in factors[..r].iter().enumerate() {
            let half = 1 << bit;
            let (done, next) = table.split_at_mut(half);
            let next = &mut next[..half];
            if f == T::ONE {
                next.copy_from_slice(done);
            } else {
                for (n, &d) in next.iter_mut().zip(done.iter()) {
                    *n = d * f;
                }
            }
        }
        if let Some(ref lt) = low_table {
            T::mul_slices(table, &lt[..row_len]);
        }
        T::mul_slices(chunk, table);
    }
}

/// A set of `k` qubits, splitting a state into `2^(n-k)` tiles of `2^k`
/// amplitudes: the amplitudes that agree on every other qubit. Runs of
/// operations on a tile's qubits can be applied one tile at a time, keeping
/// it in cache, so the whole run costs one pass over memory.
///
/// Tiles always include the lowest qubits, so they are gathered in
/// contiguous runs of at least `2^MIN_LOW_QUBITS` amplitudes; when they
/// are exactly the lowest `k`, tiles are contiguous and used in place.
pub(super) struct Tile {
    /// The tile's qubits, as a bit mask.
    qubits: usize,
    n_qubits: usize,
    /// Number of low qubits in every tile, so of amplitudes per run, log 2.
    low: usize,
    /// Offsets of the runs within a tile.
    runs: Vec<usize>,
}

/// The fewest lowest qubits a tile includes.
const MIN_LOW_QUBITS: usize = 4;

/// Below this many qubits the state mostly fits in the last-level cache,
/// where gathering tiles costs more than it saves, so tiles are only ever
/// the lowest qubits.
pub(super) const GATHER_MIN_QUBITS: usize = 20;

/// States too small for per-gate parallelism are cut into `2^SPLIT_QUBITS`
/// tiles, enough to keep every core busy...
pub(super) const SPLIT_QUBITS: usize = 4;

/// ...from this many qubits; smaller states are cheaper on one thread.
const SPLIT_MIN_QUBITS: usize = 13;

/// Whether [`Tile::cover`] may pull commuting operations ahead of earlier ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TileOrder {
    /// Take only the longest prefix that fits in the tile.
    #[allow(dead_code)]
    Keep,
    /// Also pull later operations that commute with every skipped operation.
    Reorder,
}

impl Tile {
    /// A tile for operations given by their `(active, qubits)` masks (see
    /// [`Prepared::active_mask`]), and the indices of those it takes, in
    /// order: the tile must include each one's active qubits. With
    /// [`TileOrder::Keep`] they are the longest prefix that fits; with
    /// [`TileOrder::Reorder`], later operations join too if they commute with
    /// every one passed over. Unused places go to the lowest remaining qubits.
    ///
    /// Large states use tiles of `cache_qubits`, sized so a tile of every
    /// vector involved fits in cache; below `GATHER_MIN_QUBITS` these are
    /// only ever the lowest qubits. States below `PARALLEL_THRESHOLD`
    /// amplitudes fit in cache already, but would run every gate on one
    /// thread, so they are cut into `2^SPLIT_QUBITS` tiles that run in
    /// parallel. States of fewer than `SPLIT_MIN_QUBITS` give `None`.
    pub(super) fn cover(
        n_qubits: usize,
        cache_qubits: usize,
        ops: impl IntoIterator<Item = (usize, usize)>,
        order: TileOrder,
    ) -> Option<(Tile, Vec<usize>)> {
        let large = 1 << n_qubits >= PARALLEL_THRESHOLD;
        let k = cache_qubits.min(n_qubits.saturating_sub(SPLIT_QUBITS));
        if n_qubits <= k || (!large && n_qubits < SPLIT_MIN_QUBITS) {
            return None;
        }
        let all = (1 << n_qubits) - 1;
        let mut qubits = if large && n_qubits < GATHER_MIN_QUBITS {
            (1 << k) - 1
        } else {
            (1 << MIN_LOW_QUBITS) - 1
        };
        let mut taken = Vec::new();
        // The masks of every operation passed over: a later one may only
        // move ahead of them if each qubit it shares with them is one both
        // act on diagonally.
        let (mut passed_active, mut passed_qubits) = (0, 0);
        for (i, (active, touched)) in ops.into_iter().enumerate() {
            let commutes = active & passed_qubits == 0 && touched & passed_active == 0;
            if commutes && (qubits | active).count_ones() as usize <= k {
                qubits |= active;
                taken.push(i);
                continue;
            }
            if order == TileOrder::Keep {
                break;
            }
            passed_active |= active;
            passed_qubits |= touched;
            if passed_active == all {
                break;
            }
        }
        let mut fill = 0;
        while (qubits.count_ones() as usize) < k {
            qubits |= 1 << fill;
            fill += 1;
        }
        Some((Tile::new(qubits, n_qubits), taken))
    }

    fn new(qubits: usize, n_qubits: usize) -> Tile {
        let low = qubits.trailing_ones() as usize;
        let k = qubits.count_ones() as usize;
        let runs = (0..1 << (k - low))
            .map(|r| deposit(r << low, qubits))
            .collect();
        Tile {
            qubits,
            n_qubits,
            low,
            runs,
        }
    }

    /// The tile's size, log 2.
    pub(super) fn k(&self) -> usize {
        self.qubits.count_ones() as usize
    }

    /// The tile's qubits, as a bit mask.
    pub(super) fn qubits(&self) -> usize {
        self.qubits
    }

    /// A mask of qubits in the tile, in tile-local numbering.
    pub(super) fn local(&self, mask: usize) -> usize {
        extract(mask, self.qubits)
    }

    /// Call `f(base, tiles)` on every tile of the `N` states `vectors`, in
    /// parallel, where `base` is the global index of each tile's first
    /// amplitude (its bits are all outside the tile) and `tiles` the
    /// tile's amplitudes in each state, ordered by local index.
    pub(super) fn for_each<T: Scalar, const N: usize>(
        &self,
        vectors: [&mut [T]; N],
        f: impl Fn(usize, [&mut [T]; N]) + Sync,
    ) {
        self.map_reduce(vectors, |base, tiles| f(base, tiles), || (), |(), ()| ());
    }

    /// [`for_each`](Self::for_each), combining the results of `f` with
    /// `reduce`.
    pub(super) fn map_reduce<T: Scalar, const N: usize, R: Send>(
        &self,
        vectors: [&mut [T]; N],
        f: impl Fn(usize, [&mut [T]; N]) -> R + Sync,
        identity: impl Fn() -> R + Sync + Send,
        reduce: impl Fn(R, R) -> R + Sync + Send,
    ) -> R {
        for v in &vectors {
            assert_eq!(v.len(), 1 << self.n_qubits);
        }
        let k = self.k();
        let outside = ((1 << self.n_qubits) - 1) & !self.qubits;
        let pointers = vectors.map(|v| SharedMut(v.as_mut_ptr()));
        let contiguous = self.low == k;
        let run = 1 << self.low;
        (0..1usize << (self.n_qubits - k))
            .into_par_iter()
            .map_init(
                || {
                    let size = if contiguous { 0 } else { 1 << k };
                    std::array::from_fn::<_, N, _>(|_| vec![T::ZERO; size])
                },
                |buffers, o| {
                    let base = deposit(o, outside);
                    if contiguous {
                        let tiles = std::array::from_fn(|v| {
                            // SAFETY: tiles are disjoint (outside bits set by `base`), each is
                            // handled by one task, and `base + (1 << k)` is within the asserted length.
                            unsafe {
                                std::slice::from_raw_parts_mut(pointers[v].0.add(base), 1 << k)
                            }
                        });
                        return f(base, tiles);
                    }
                    for (buffer, pointer) in buffers.iter_mut().zip(&pointers) {
                        for (chunk, &offset) in buffer.chunks_exact_mut(run).zip(&self.runs) {
                            // SAFETY: `base + offset..base + offset + run` is disjoint per task and in bounds.
                            let src = unsafe {
                                std::slice::from_raw_parts(pointer.0.add(base + offset), run)
                            };
                            chunk.copy_from_slice(src);
                        }
                    }
                    let mut iter = buffers.iter_mut();
                    let tiles = std::array::from_fn(|_| iter.next().unwrap().as_mut_slice());
                    let result = f(base, tiles);
                    for (buffer, pointer) in buffers.iter().zip(&pointers) {
                        for (chunk, &offset) in buffer.chunks_exact(run).zip(&self.runs) {
                            // SAFETY: `base + offset..base + offset + run` is disjoint per task and in bounds.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(pointer.0.add(base + offset), run)
                            };
                            dst.copy_from_slice(chunk);
                        }
                    }
                    result
                },
            )
            .reduce(identity, reduce)
    }

    /// Dynamic-arity equivalent of [`map_reduce`](Self::map_reduce) operating on
    /// `psi` together with `lambdas.len()` cotangent vectors, sharing the same
    /// tile schedule across all vectors in one cache-blocked pass.
    pub(super) fn map_reduce_multi<T: Scalar, R: Send>(
        &self,
        psi: &mut [T],
        lambdas: &mut [Vec<T>],
        f: impl Fn(usize, &mut [T], &mut [&mut [T]]) -> R + Sync,
        identity: impl Fn() -> R + Sync + Send,
        reduce: impl Fn(R, R) -> R + Sync + Send,
    ) -> R {
        let len = 1 << self.n_qubits;
        assert_eq!(psi.len(), len);
        for l in lambdas.iter() {
            assert_eq!(l.len(), len);
        }
        let k = self.k();
        let outside = (len - 1) & !self.qubits;
        let psi_ptr = SharedMut(psi.as_mut_ptr());
        let lam_ptrs: Vec<SharedMut<T>> = lambdas
            .iter_mut()
            .map(|v| SharedMut(v.as_mut_ptr()))
            .collect();
        let m = lam_ptrs.len();
        let contiguous = self.low == k;
        let run = 1 << self.low;
        (0..1usize << (self.n_qubits - k))
            .into_par_iter()
            .map_init(
                || {
                    let size = if contiguous { 0 } else { 1 << k };
                    let psi_buf = vec![T::ZERO; size];
                    let lam_bufs = (0..m).map(|_| vec![T::ZERO; size]).collect::<Vec<_>>();
                    (psi_buf, lam_bufs)
                },
                |(psi_buf, lam_bufs), o| {
                    let psi_ptr = &psi_ptr;
                    let base = deposit(o, outside);
                    if contiguous {
                        // SAFETY: `base` varies only over bits outside `self.qubits`,
                        // and `self.low == k` means `self.qubits` is `0..k`, so each
                        // tile `[base, base + 2^k)` is disjoint across `o`, and `psi`
                        // and every `lambdas[i]` are distinct mutable allocations of
                        // length `1 << self.n_qubits`.
                        let psi_tile =
                            unsafe { std::slice::from_raw_parts_mut(psi_ptr.0.add(base), 1 << k) };
                        if m <= 16 {
                            let mut stack: [&mut [T]; 16] = std::array::from_fn(|_| &mut [][..]);
                            for (dst, p) in stack.iter_mut().zip(&lam_ptrs) {
                                // SAFETY: same disjointness and bounds guarantee as above.
                                *dst = unsafe {
                                    std::slice::from_raw_parts_mut(p.0.add(base), 1 << k)
                                };
                            }
                            return f(base, psi_tile, &mut stack[..m]);
                        }
                        let mut lam_tiles: Vec<&mut [T]> = lam_ptrs
                            .iter()
                            .map(|p| {
                                // SAFETY: same disjointness and bounds guarantee as above.
                                unsafe { std::slice::from_raw_parts_mut(p.0.add(base), 1 << k) }
                            })
                            .collect();
                        return f(base, psi_tile, &mut lam_tiles);
                    }
                    for (chunk, &offset) in psi_buf.chunks_exact_mut(run).zip(&self.runs) {
                        // SAFETY: for every `o`, `base` sets only bits outside
                        // `self.qubits` and `offset` sets only bits inside
                        // `self.qubits` (in steps of `run`), so all
                        // `(base + offset)..(base + offset + run)` ranges are
                        // disjoint across `o` and within `1 << self.n_qubits`.
                        let src = unsafe {
                            std::slice::from_raw_parts(psi_ptr.0.add(base + offset), run)
                        };
                        chunk.copy_from_slice(src);
                    }
                    for (buf, ptr) in lam_bufs.iter_mut().zip(&lam_ptrs) {
                        for (chunk, &offset) in buf.chunks_exact_mut(run).zip(&self.runs) {
                            // SAFETY: same disjointness and bounds guarantee as above;
                            // each `lambdas[i]` has length `1 << self.n_qubits`.
                            let src = unsafe {
                                std::slice::from_raw_parts(ptr.0.add(base + offset), run)
                            };
                            chunk.copy_from_slice(src);
                        }
                    }
                    let result = if m <= 16 {
                        let mut stack: [&mut [T]; 16] = std::array::from_fn(|_| &mut [][..]);
                        for (dst, b) in stack.iter_mut().zip(lam_bufs.iter_mut()) {
                            *dst = b.as_mut_slice();
                        }
                        f(base, psi_buf.as_mut_slice(), &mut stack[..m])
                    } else {
                        let mut lam_tiles: Vec<&mut [T]> =
                            lam_bufs.iter_mut().map(|b| b.as_mut_slice()).collect();
                        f(base, psi_buf.as_mut_slice(), &mut lam_tiles)
                    };
                    for (chunk, &offset) in psi_buf.chunks_exact(run).zip(&self.runs) {
                        // SAFETY: same disjointness and bounds guarantee as the gather above.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(psi_ptr.0.add(base + offset), run)
                        };
                        dst.copy_from_slice(chunk);
                    }
                    for (buf, ptr) in lam_bufs.iter().zip(&lam_ptrs) {
                        for (chunk, &offset) in buf.chunks_exact(run).zip(&self.runs) {
                            // SAFETY: same disjointness and bounds guarantee as the gather above.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(ptr.0.add(base + offset), run)
                            };
                            dst.copy_from_slice(chunk);
                        }
                    }
                    result
                },
            )
            .reduce(identity, reduce)
    }
}

/// Apply a matrix, given by each row's nonzero entries, to `qubits` (`m`
/// of them, distinct), whose basis index has bit `k` for `qubits[k]`. Any
/// matrix, unitary or not: density matrices use it for superoperators.
fn apply_dense<T: Scalar>(amps: &mut [T], qubits: &[usize], rows: &[Vec<(usize, T)>]) {
    let m = qubits.len();
    let dim = 1 << m;
    let mask = qubits.iter().fold(0, |acc, &q| acc | 1 << q);
    // The unchecked accesses below rely on this.
    assert!(
        mask < amps.len() && mask.count_ones() as usize == m,
        "distinct qubits within the state"
    );
    let outside = (amps.len() - 1) & !mask;
    // Offsets of each local basis state from a group's base index.
    let offsets: Vec<usize> = (0..dim)
        .map(|k| {
            qubits
                .iter()
                .enumerate()
                .filter(|&(b, _)| k >> b & 1 == 1)
                .fold(0, |acc, (_, &q)| acc | 1 << q)
        })
        .collect();
    let groups = amps.len() >> m;
    let pointer = SharedMut(amps.as_mut_ptr());
    let run = |range: std::ops::Range<usize>| {
        let amps = pointer.get();
        let mut buffer = vec![T::ZERO; dim];
        let mut base = deposit(range.start, outside);
        for _ in range {
            // SAFETY: groups are disjoint (their bases differ outside the
            // qubits, their offsets only on them), each handled by one task,
            // and every index is below the length.
            unsafe {
                for (b, &o) in buffer.iter_mut().zip(&offsets) {
                    *b = *amps.add(base + o);
                }
                for (row, &o) in rows.iter().zip(&offsets) {
                    *amps.add(base + o) = row.iter().map(|&(c, a)| a * buffer[c]).sum();
                }
            }
            base = (base | !outside).wrapping_add(1) & outside;
        }
    };
    let chunk = (BLOCK >> m).max(1);
    if amps.len() >= parallel_threshold::<T>() {
        (0..groups.div_ceil(chunk))
            .into_par_iter()
            .for_each(|c| run(c * chunk..((c + 1) * chunk).min(groups)));
    } else {
        run(0..groups);
    }
}

/// Call `f_slice(lo, hi)` (or `f_one(a, b)` when the lowest qubit is fixed)
/// for every pair `(ψᵢ, ψ_{i⊕flip})` where every bit of `one` is set and
/// every bit of `zero` is clear, touching only that subspace. `flip` must lie
/// within `one | zero`, so the pairs are disjoint.
fn for_each_fixed_pair<T: Scalar>(
    amps: &mut [T],
    one: usize,
    zero: usize,
    flip: usize,
    f_slice: impl Fn(&mut [T], &mut [T]) + Sync,
    f_one: impl Fn(&mut T, &mut T) + Sync,
) {
    let fixed = one | zero;
    // The unchecked accesses below rely on this.
    assert!(
        fixed < amps.len() && one & zero == 0 && flip != 0 && flip & !fixed == 0,
        "fixed bits within the state"
    );
    let free = (amps.len() - 1) & !fixed;
    let count = amps.len() >> fixed.count_ones();
    let low_bits = (free.trailing_ones() as usize).min(BLOCK.trailing_zeros() as usize);
    let run_len = 1usize << low_bits;
    let high_free = free & !(run_len - 1);
    let high_count = count >> low_bits;
    let pointer = SharedMut(amps.as_mut_ptr());
    let run = |range: std::ops::Range<usize>| {
        let amps = pointer.get();
        if run_len == 1 {
            let mut base = deposit(range.start, free);
            for _ in range {
                let i = base | one;
                // SAFETY: i and i ^ flip are distinct (flip != 0 within the
                // fixed bits), in range, and differ from every other pair's
                // indices, since the free bits are unique to this pair;
                // each pair is handled by one task.
                unsafe { f_one(&mut *amps.add(i), &mut *amps.add(i ^ flip)) };
                base = (base | !free).wrapping_add(1) & free;
            }
        } else {
            let mut base = deposit(range.start, high_free);
            for _ in range {
                let i = base | one;
                // SAFETY: bits 0..low_bits are free, so `i` and `i ^ flip`
                // are aligned multiples of `run_len`, distinct, in range, and
                // every pair of slices is disjoint across tasks.
                unsafe {
                    let lo = std::slice::from_raw_parts_mut(amps.add(i), run_len);
                    let hi = std::slice::from_raw_parts_mut(amps.add(i ^ flip), run_len);
                    f_slice(lo, hi);
                }
                base = (base | !high_free).wrapping_add(1) & high_free;
            }
        }
    };
    if amps.len() >= parallel_threshold::<T>() {
        let chunk = (BLOCK >> low_bits).max(1);
        (0..high_count.div_ceil(chunk))
            .into_par_iter()
            .for_each(|c| run(c * chunk..((c + 1) * chunk).min(high_count)));
    } else {
        run(0..high_count);
    }
}

/// A pointer shared between tasks writing disjoint parts of its target.
struct SharedMut<T>(*mut T);

impl<T> SharedMut<T> {
    /// The pointer; closures must call this rather than read the field, so
    /// they capture the (shareable) wrapper.
    fn get(&self) -> *mut T {
        self.0
    }
}

// SAFETY: only used by `Tile::map_reduce`, `Tile::map_reduce_multi`,
// `apply_dense`, and `for_each_fixed_pair`, whose tasks touch disjoint
// elements.
unsafe impl<T: Send> Sync for SharedMut<T> {}
// SAFETY: same disjointness invariant across worker threads.
unsafe impl<T: Send> Send for SharedMut<T> {}

/// Scatter the low bits of `value` into the set bits of `mask`, in order
/// (`pdep`).
fn deposit(mut value: usize, mut mask: usize) -> usize {
    let mut out = 0;
    while mask != 0 {
        let bit = mask & mask.wrapping_neg();
        if value & 1 == 1 {
            out |= bit;
        }
        value >>= 1;
        mask &= mask - 1;
    }
    out
}

/// Gather the bits of `value` at the set bits of `mask` into the low bits
/// (`pext`).
fn extract(value: usize, mut mask: usize) -> usize {
    let mut out = 0;
    let mut k = 0;
    while mask != 0 {
        let bit = mask & mask.wrapping_neg();
        if value & bit != 0 {
            out |= 1 << k;
        }
        k += 1;
        mask &= mask - 1;
    }
    out
}

/// Multiply every amplitude by `f`, skipping `f = 1`.
#[inline]
fn scale<T: Scalar>(s: &mut [T], f: T) {
    if f != T::ONE {
        T::scale_slice(s, f);
    }
}

/// Call `f(base, lo, hi)` on matching slices that together cover every
/// pair of amplitudes differing only in `bit`. `base` is the index of
/// `lo[0]`; `hi[k]` has index `base + k + 2^bit`.
///
/// Slice lengths are multiples of `min_len` and start at multiples of it in
/// index space, so callers can pair on a lower bit inside them. `min_len`
/// must be a power of two no larger than `2^bit`.
pub(super) fn for_each_pair<T, F>(amps: &mut [T], bit: usize, min_len: usize, f: F)
where
    T: Scalar,
    F: Fn(usize, &mut [T], &mut [T]) + Sync,
{
    let stride = 1 << bit;
    let parallel = amps.len() >= parallel_threshold::<T>();
    if 2 * stride <= BLOCK {
        // Many small pairs: hand whole blocks to each task.
        let run = |offset: usize, block: &mut [T]| {
            for (c, chunk) in block.chunks_exact_mut(2 * stride).enumerate() {
                let (lo, hi) = chunk.split_at_mut(stride);
                f(offset + c * 2 * stride, lo, hi);
            }
        };
        if parallel {
            amps.par_chunks_mut(BLOCK)
                .enumerate()
                .for_each(|(i, block)| run(i * BLOCK, block));
        } else {
            run(0, amps);
        }
    } else if parallel {
        // Large halves: split across chunks and within each half.
        let task = (BLOCK / 2).max(min_len);
        amps.par_chunks_mut(2 * stride)
            .enumerate()
            .for_each(|(c, chunk)| {
                let (lo, hi) = chunk.split_at_mut(stride);
                lo.par_chunks_mut(task)
                    .zip(hi.par_chunks_mut(task))
                    .enumerate()
                    .for_each(|(t, (l, h))| f(c * 2 * stride + t * task, l, h));
            });
    } else {
        for (c, chunk) in amps.chunks_exact_mut(2 * stride).enumerate() {
            let (lo, hi) = chunk.split_at_mut(stride);
            f(c * 2 * stride, lo, hi);
        }
    }
}

/// Call `f(s00, s01, s10, s11)` on matching slices covering every group of
/// four amplitudes that differ only in bits `low < high`. In `s_hl`, `h` is
/// the value of bit `high` and `l` the value of bit `low`.
fn for_each_quad<T, F>(amps: &mut [T], low: usize, high: usize, f: F)
where
    T: Scalar,
    F: Fn(&mut [T], &mut [T], &mut [T], &mut [T]) + Sync,
{
    let half = 1 << low;
    let parallel = amps.len() >= parallel_threshold::<T>();
    for_each_pair(amps, high, 2 * half, |_, lo, hi| {
        for (l, h) in lo
            .chunks_exact_mut(2 * half)
            .zip(hi.chunks_exact_mut(2 * half))
        {
            let (s00, s01) = l.split_at_mut(half);
            let (s10, s11) = h.split_at_mut(half);
            if parallel && half > BLOCK / 2 {
                // `low` is high too, so each quarter is large: split it.
                let task = BLOCK / 2;
                s00.par_chunks_mut(task)
                    .zip(s01.par_chunks_mut(task))
                    .zip(s10.par_chunks_mut(task))
                    .zip(s11.par_chunks_mut(task))
                    .for_each(|(((a, b), c), d)| f(a, b, c, d));
            } else {
                f(s00, s01, s10, s11);
            }
        }
    });
}

/// Call `f(block)` on blocks of at most `BLOCK` amplitudes covering the
/// state, in parallel if it is large.
fn for_each_block<T: Scalar>(amps: &mut [T], f: impl Fn(&mut [T]) + Sync) {
    if amps.len() >= parallel_threshold::<T>() {
        amps.par_chunks_mut(BLOCK).for_each(&f);
    } else {
        amps.chunks_mut(BLOCK).for_each(f);
    }
}

/// Maximum length of a repeating diagonal pattern (`2^PATTERN_QUBITS`).
const MAX_PATTERN_LEN: usize = 1 << PATTERN_QUBITS;

/// `half` copies of `a` then `half` of `b`: the factors of a diagonal
/// gate on the qubit with stride `half`.
fn pattern<T: Scalar>(half: usize, a: T, b: T) -> ([T; MAX_PATTERN_LEN], usize) {
    let mut buf = [T::ONE; MAX_PATTERN_LEN];
    buf[..half].fill(a);
    buf[half..2 * half].fill(b);
    (buf, 2 * half)
}

/// Multiply by `pattern` repeated, unless it is all ones.
fn scale_by<T: Scalar>(s: &mut [T], pattern: &[T]) {
    if pattern.iter().any(|&f| f != T::ONE) {
        T::scale_pattern(s, pattern);
    }
}

/// `m` with its middle basis states (`01` and `10`) swapped: the same
/// operation with its two qubits exchanged.
fn swap_middle<T: Copy>(m: &[[T; 4]; 4]) -> [[T; 4]; 4] {
    let p = [0, 2, 1, 3];
    std::array::from_fn(|r| std::array::from_fn(|c| m[p[r]][p[c]]))
}

/// A diagonal two-qubit gate, factors `d[2·b(high) + b(low)]`, with
/// `low < LOW_QUBITS`.
fn scale_quad_low<T: Scalar>(amps: &mut [T], d: [T; 4], low: usize, high: usize) {
    if high < PATTERN_QUBITS {
        // Both qubits low: one short pattern covers every block.
        let len = 2 << high;
        let mut p = [T::ONE; MAX_PATTERN_LEN];
        for (i, slot) in p[..len].iter_mut().enumerate() {
            *slot = d[2 * ((i >> high) & 1) + ((i >> low) & 1)];
        }
        return for_each_block(amps, |block| scale_by(block, &p[..len]));
    }
    let half = 1 << low;
    let (p0, len0) = pattern(half, d[0], d[1]);
    let (p1, len1) = pattern(half, d[2], d[3]);
    for_each_pair(amps, high, 2 * half, |_, lo, hi| {
        scale_by(lo, &p0[..len0]);
        scale_by(hi, &p1[..len1]);
    });
}

/// Which halves of each `2^(low+1)` chunk [`swap_low`] exchanges between `lo`
/// (`high = 0`) and `hi` (`high = 1`).
#[derive(Clone, Copy)]
enum LowSwap {
    /// Exchange `(high=0, low=1)` with `(high=1, low=1)` (CNOT controlled on `low`).
    ControlledFlip,
    /// Exchange `(high=0, low=1)` with `(high=1, low=0)` (SWAP of `low` and `high`).
    Swap,
}

/// Swap half-chunks of `lo` and `hi` selected by `mode`. Lengths are
/// multiples of `2^(low+1)`.
fn swap_low<T>(lo: &mut [T], hi: &mut [T], low: usize, mode: LowSwap) {
    let half = 1 << low;
    let (a, b) = match mode {
        LowSwap::ControlledFlip => (half, half),
        LowSwap::Swap => (half, 0),
    };
    for (l, h) in lo
        .chunks_exact_mut(2 * half)
        .zip(hi.chunks_exact_mut(2 * half))
    {
        for i in 0..half {
            std::mem::swap(&mut l[a + i], &mut h[b + i]);
        }
    }
}

/// Apply `op` to `target` where `control` is set.
fn apply_controlled<T: Scalar>(amps: &mut [T], op: &PairOp<T>, control: usize, target: usize) {
    let (low, high) = (control.min(target), control.max(target));
    let control_is_high = control > target;
    if low < LOW_QUBITS {
        let stride = 1 << target;
        match *op {
            PairOp::Diagonal(d0, d1) => {
                let d = if control_is_high {
                    [T::ONE, T::ONE, d0, d1]
                } else {
                    [T::ONE, d0, T::ONE, d1]
                };
                return scale_quad_low(amps, d, low, high);
            }
            PairOp::Flip if !control_is_high => {
                return for_each_pair(amps, high, 2 << low, |_, lo, hi| {
                    swap_low(lo, hi, low, LowSwap::ControlledFlip)
                });
            }
            _ if control_is_high => {
                let m = op.matrix();
                return for_each_pair(amps, control, 2 * stride, |_, _, hi| {
                    T::apply_pair_strided(&m, hi, stride)
                });
            }
            // A general gate under a low control is rare: use the kernels below.
            _ => {}
        }
    }
    for_each_quad(amps, low, high, |_, s01, s10, s11| {
        if control_is_high {
            op.apply(s10, s11);
        } else {
            op.apply(s01, s11);
        }
    });
}

fn apply_swap<T: Scalar>(amps: &mut [T], a: usize, b: usize) {
    let (low, high) = (a.min(b), a.max(b));
    if low < LOW_QUBITS {
        return for_each_pair(amps, high, 2 << low, |_, lo, hi| {
            swap_low(lo, hi, low, LowSwap::Swap)
        });
    }
    for_each_quad(amps, low, high, |_, s01, s10, _| s01.swap_with_slice(s10));
}

fn apply_quad<T: Scalar>(amps: &mut [T], op: &QuadOp<T>, q0: usize, q1: usize) {
    let (low, high) = (q0.min(q1), q0.max(q1));
    let q0_is_low = q0 < q1;
    if low < LOW_QUBITS {
        let half = 1 << low;
        match op {
            QuadOp::Diagonal(d) => {
                let mut d = *d;
                if !q0_is_low {
                    d.swap(1, 2);
                }
                return scale_quad_low(amps, d, low, high);
            }
            QuadOp::General(m) => {
                let m = if q0_is_low { **m } else { swap_middle::<T>(m) };
                return for_each_pair(amps, high, 2 * half, |_, lo, hi| {
                    T::apply_quad_strided(&m, lo, hi, half)
                });
            }
        }
    }
    match op {
        QuadOp::Diagonal(d) => {
            let mut d = *d;
            if !q0_is_low {
                d.swap(1, 2);
            }
            for_each_quad(amps, low, high, |s00, s01, s10, s11| {
                scale(s00, d[0]);
                scale(s01, d[1]);
                scale(s10, d[2]);
                scale(s11, d[3]);
            });
        }
        // Order the quarters by matrix basis index.
        QuadOp::General(m) => for_each_quad(amps, low, high, |s00, s01, s10, s11| {
            if q0_is_low {
                mat4_apply(m, s00, s01, s10, s11);
            } else {
                mat4_apply(m, s00, s10, s01, s11);
            }
        }),
    }
}

/// Apply `m` to each quadruple `(s0[j], s1[j], s2[j], s3[j])`. Written out
/// in full so the compiler keeps everything in registers.
#[inline]
fn mat4_apply<T: Scalar>(m: &[[T; 4]; 4], s0: &mut [T], s1: &mut [T], s2: &mut [T], s3: &mut [T]) {
    T::apply_quad(m, [s0, s1, s2, s3]);
}

/// `exp(-iθ/2 · P)` in one pass. With `P|j⟩ = s(j)|j ⊕ x⟩`, each pair
/// `(j, j' = j ⊕ x)` maps to `ψ_j ← cos ψ_j − i sin s(j') ψ_j'` and
/// `ψ_j' ← cos ψ_j' − i sin s(j) ψ_j`.
fn apply_pauli_rotation<T: Scalar>(amps: &mut [T], masks: PauliMasks, op: &RotationOp<T>) {
    match *op {
        RotationOp::Diagonal { plus, minus } => {
            let apply = |offset: usize, chunk: &mut [T]| {
                for (k, a) in chunk.iter_mut().enumerate() {
                    *a *= if masks.z_sign(offset + k) {
                        minus
                    } else {
                        plus
                    };
                }
            };
            if amps.len() >= parallel_threshold::<T>() {
                amps.par_chunks_mut(BLOCK)
                    .enumerate()
                    .for_each(|(i, chunk)| apply(i * BLOCK, chunk));
            } else {
                apply(0, amps);
            }
        }
        RotationOp::Pairing { cos, factor } => {
            // Pair on the highest x bit; the partner of lo[k] is hi[k ⊕ x_low].
            // Since (j ⊕ x) ∧ z differs from j ∧ z in exactly the Y bits,
            // z_sign(j ⊕ x) = z_sign(j) ⊕ (n_y & 1 == 1).
            let high = usize::BITS as usize - 1 - masks.x.leading_zeros() as usize;
            let x_low = masks.x & !(1 << high);
            let min_len = (x_low + 1).next_power_of_two();
            let flip_sign = masks.n_y & 1 == 1;
            let signed = |negative: bool| if negative { -factor } else { factor };
            for_each_pair(amps, high, min_len, |base, lo, hi| {
                for (k, a) in lo.iter_mut().enumerate() {
                    let kp = k ^ x_low;
                    let (x, y) = (*a, hi[kp]);
                    let s0 = masks.z_sign(base + k);
                    *a = cos * x + signed(s0 ^ flip_sign) * y;
                    hi[kp] = cos * y + signed(s0) * x;
                }
            });
        }
    }
}
