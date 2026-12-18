//! Matrix-free Pauli sums on statevectors: `H|ψ⟩` and expectation values.

use super::DenseState;
use super::kernels::{BLOCK, PARALLEL_THRESHOLD};
use super::krylov::LinearOperator;
use crate::error::Error;
use crate::observable::PauliSum;
use crate::scalar::Scalar;
use rayon::prelude::*;
use std::collections::HashMap;
use std::ops::Range;

/// A [`PauliSum`] arranged for fast application to `2ⁿ`-amplitude vectors.
///
/// Every string with X-mask `x` sends `|i⟩` to `|i ⊕ x⟩`, so terms sharing
/// `x` form one group and `(Hψ)_j = Σₓ cₓ(j ⊕ x) ψ_{j⊕x}`, where
/// `cₓ(i) = Σₜ cₜ iⁿʸ (-1)^|i ∧ zₜ|`. All the Z-type terms (`x = 0`) form a
/// single diagonal. Each group's coefficient only depends on the bits in
/// `z_union = ⋃ₜ zₜ`, so whenever `|z_union| ≤ 8` it compiles to a tiny
/// per-group lookup table (at most 256 entries) instead of a full `2ⁿ`-row
/// table.
pub(super) struct CompiledPauliSum<T> {
    diagonal: Diagonal,
    groups: Vec<CompiledGroup<T>>,
}

/// Maximum bytes spent tabulating the diagonal entries.
const DIAGONAL_TABLE_BYTES: usize = 64 << 20;

/// Maximum number of distinct Z-mask bits in a group for compact LUT
/// compilation (`2⁸ = 256` entries).
const MAX_LUT_BITS: usize = 8;

/// `H|ψ⟩` rows are expensive, so they run in parallel from this many
/// amplitudes, much smaller than gates' `PARALLEL_THRESHOLD`...
const ROW_PARALLEL_THRESHOLD: usize = 1 << 11;

/// ...in chunks of this many rows.
const ROW_CHUNK: usize = 1 << 8;

enum Diagonal {
    /// `(z, c)` pairs, evaluated per amplitude.
    Terms(Vec<(usize, f64)>),
    /// The diagonal entry for every basis state.
    Table(Vec<f64>),
}

/// Compact representation of a group's coefficient function `cₓ(i)`.
enum GroupCoeff<T> {
    /// `z_union == 0`: constant coefficient independent of `i`.
    Const(T),
    /// Single term `(z, c)`: `(-1)^|i ∧ z| · c`.
    SingleTerm { z: usize, c: T },
    /// `|z_union| == 1`: two-entry table indexed by `(i & mask) != 0`.
    Bit1 { mask: usize, lut: [T; 2] },
    /// `|z_union| == 2`: four-entry table indexed by bits `m0` and `m1`.
    Bit2 { m0: usize, m1: usize, lut: [T; 4] },
    /// `3 ≤ |z_union| ≤ 8`: compact LUT indexed by extracting `len` bits.
    Lut {
        shifts: [u8; MAX_LUT_BITS],
        len: u8,
        lut: Vec<T>,
    },
    /// `|z_union| > 8`: evaluate the term sum directly.
    General(Vec<(usize, T)>),
}

struct CompiledGroup<T> {
    x: usize,
    /// Highest set bit of `x`, so `j < (j ^ x)` iff `(j & msb) == 0`.
    msb: usize,
    coeff: GroupCoeff<T>,
}

impl<T: Scalar> CompiledGroup<T> {
    fn from_group(group: Group<T>) -> Self {
        let x = group.x;
        let msb = 1usize << (usize::BITS - 1 - x.leading_zeros());
        let z_union = group.terms.iter().fold(0usize, |acc, &(z, _)| acc | z);
        let coeff = if z_union == 0 {
            let sum = group.terms.iter().map(|&(_, c)| c).sum();
            GroupCoeff::Const(sum)
        } else if group.terms.len() == 1 {
            let (z, c) = group.terms[0];
            GroupCoeff::SingleTerm { z, c }
        } else {
            let k = z_union.count_ones() as usize;
            match k {
                1 => {
                    let mask = z_union;
                    let lut = [group.coefficient(0), group.coefficient(mask)];
                    GroupCoeff::Bit1 { mask, lut }
                }
                2 => {
                    let m0 = 1usize << z_union.trailing_zeros();
                    let m1 = z_union ^ m0;
                    let lut = [
                        group.coefficient(0),
                        group.coefficient(m0),
                        group.coefficient(m1),
                        group.coefficient(m0 | m1),
                    ];
                    GroupCoeff::Bit2 { m0, m1, lut }
                }
                3..=MAX_LUT_BITS => {
                    let mut shifts = [0u8; MAX_LUT_BITS];
                    let mut rem = z_union;
                    let mut pos = 0;
                    while rem != 0 {
                        shifts[pos] = rem.trailing_zeros() as u8;
                        rem &= rem - 1;
                        pos += 1;
                    }
                    let size = 1usize << k;
                    let mut lut = Vec::with_capacity(size);
                    for idx in 0..size {
                        let mut i_masked = 0usize;
                        for (b, &sh) in shifts[..k].iter().enumerate() {
                            if (idx >> b) & 1 != 0 {
                                i_masked |= 1usize << sh;
                            }
                        }
                        lut.push(group.coefficient(i_masked));
                    }
                    GroupCoeff::Lut {
                        shifts,
                        len: k as u8,
                        lut,
                    }
                }
                _ => GroupCoeff::General(group.terms),
            }
        };
        CompiledGroup { x, msb, coeff }
    }
}

/// The terms sharing one X-mask.
pub(crate) struct Group<T> {
    pub x: usize,
    /// `(z, c·iⁿʸ)` for each term.
    pub terms: Vec<(usize, T)>,
}

impl<T: Scalar> Group<T> {
    /// `cₓ(i) = Σₜ cₜ iⁿʸ (-1)^|i ∧ zₜ|`, so `(Hψ)_{i⊕x} ∋ cₓ(i) ψᵢ`.
    #[inline]
    pub(crate) fn coefficient(&self, i: usize) -> T {
        self.terms
            .iter()
            .map(|&(z, c)| if (i & z).count_ones() % 2 == 1 { -c } else { c })
            .sum()
    }
}

/// A Pauli sum split into its diagonal (Z-type) terms and groups of terms
/// sharing an X-mask.
pub(crate) struct GroupedPauliSum<T> {
    /// `(z, c)` of each diagonal term.
    pub diagonal: Vec<(usize, f64)>,
    pub groups: Vec<Group<T>>,
}

impl<T: Scalar> GroupedPauliSum<T> {
    pub(crate) fn new(
        hamiltonian: &PauliSum,
        n_qubits: usize,
        imaginary: Imaginary,
    ) -> Result<Self, Error> {
        if hamiltonian.min_qubits() > n_qubits {
            return Err(Error::QubitOutOfRange {
                qubit: hamiltonian.min_qubits() - 1,
                n_qubits,
            });
        }
        let mut diagonal = Vec::new();
        let mut groups: Vec<Group<T>> = Vec::new();
        let mut group_of: HashMap<usize, usize> = HashMap::new();
        for (coeff, string) in hamiltonian.simplify(0.0).terms() {
            let m = string.masks();
            if m.x == 0 {
                diagonal.push((m.z, *coeff));
                continue;
            }
            let Some(c) = T::from_complex(*coeff * m.y_phase()) else {
                match imaginary {
                    Imaginary::Skip => continue,
                    Imaginary::Reject => {
                        return Err(Error::NotReal(format!(
                            "{string:?} is imaginary; use a complex statevector"
                        )));
                    }
                }
            };
            let g = *group_of.entry(m.x).or_insert_with(|| {
                groups.push(Group {
                    x: m.x,
                    terms: Vec::new(),
                });
                groups.len() - 1
            });
            groups[g].terms.push((m.z, c));
        }
        Ok(GroupedPauliSum { diagonal, groups })
    }
}

/// What to do with terms whose coefficient `T` can't hold: for a real `T`,
/// strings with an odd number of Y factors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Imaginary {
    /// Fail with [`Error::NotReal`].
    Reject,
    /// Drop them. Correct for expectation values on real states, where such
    /// terms contribute exactly zero.
    Skip,
}

/// How [`CompiledPauliSum`] and sector Pauli sums store diagonal terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DiagonalStorage {
    /// Evaluate diagonal terms on the fly (cheaper for single-pass products).
    Inline,
    /// Precompute a diagonal lookup table when within the memory budget.
    Tabulated,
}

impl<T: Scalar> CompiledPauliSum<T> {
    pub(super) fn new(
        hamiltonian: &PauliSum,
        n_qubits: usize,
        imaginary: Imaginary,
        storage: DiagonalStorage,
    ) -> Result<Self, Error> {
        let grouped = GroupedPauliSum::new(hamiltonian, n_qubits, imaginary)?;
        Ok(Self::from_grouped(grouped, n_qubits, storage))
    }

    pub(super) fn from_grouped(
        grouped: GroupedPauliSum<T>,
        n_qubits: usize,
        storage: DiagonalStorage,
    ) -> Self {
        let GroupedPauliSum { diagonal, groups } = grouped;
        let groups: Vec<CompiledGroup<T>> =
            groups.into_iter().map(CompiledGroup::from_group).collect();
        let dim = 1usize << n_qubits;
        let diag_bytes = dim.saturating_mul(std::mem::size_of::<f64>());
        let diagonal = if storage == DiagonalStorage::Tabulated
            && diagonal.len() > 1
            && diag_bytes <= DIAGONAL_TABLE_BYTES
        {
            let mut table = vec![0.0; dim];
            if dim >= ROW_PARALLEL_THRESHOLD {
                table
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(j, d)| *d = diagonal_entry(&diagonal, j));
            } else {
                for (j, d) in table.iter_mut().enumerate() {
                    *d = diagonal_entry(&diagonal, j);
                }
            }
            Diagonal::Table(table)
        } else {
            Diagonal::Terms(diagonal)
        };
        CompiledPauliSum { diagonal, groups }
    }
}

/// Add `c * src[k]` into `out[k]` over equal-length contiguous slices.
#[inline]
fn axpy_slice<T: Scalar>(out: &mut [T], c: T, src: &[T]) {
    if c == T::ZERO {
        return;
    }
    for (o, &p) in out.iter_mut().zip(src) {
        *o += c * p;
    }
}

/// Add `c * psi[(offset + k) ^ x]` into `out[k]`.
#[inline]
fn axpy_xor<T: Scalar>(out: &mut [T], c: T, psi: &[T], offset: usize, x: usize, low_mask: usize) {
    if c == T::ZERO {
        return;
    }
    if (x & low_mask) == 0 {
        let base = offset ^ x;
        axpy_slice(out, c, &psi[base..base + out.len()]);
    } else if x <= low_mask {
        let src = &psi[offset..offset + out.len()];
        for (k, o) in out.iter_mut().enumerate() {
            *o += c * src[k ^ x];
        }
    } else {
        for (k, o) in out.iter_mut().enumerate() {
            *o += c * psi[(offset + k) ^ x];
        }
    }
}

/// Fill `out = (Hψ)[offset..offset + out.len()]`.
impl<T: Scalar> CompiledPauliSum<T> {
    fn apply_chunk(&self, psi: &[T], offset: usize, out: &mut [T]) {
        let len = out.len();
        let aligned = len.is_power_of_two() && offset.is_multiple_of(len);
        let low_mask = if aligned { len - 1 } else { usize::MAX };
        match &self.diagonal {
            Diagonal::Terms(terms) if terms.is_empty() => out.fill(T::ZERO),
            Diagonal::Terms(terms) => {
                for (k, o) in out.iter_mut().enumerate() {
                    let j = offset + k;
                    *o = T::from_real(diagonal_entry(terms, j)) * psi[j];
                }
            }
            Diagonal::Table(table) => {
                let diag = &table[offset..offset + len];
                let src = &psi[offset..offset + len];
                for ((o, &d), &p) in out.iter_mut().zip(diag).zip(src) {
                    *o = T::from_real(d) * p;
                }
            }
        }
        for group in &self.groups {
            let x = group.x;
            let base_i = offset ^ x;
            match &group.coeff {
                GroupCoeff::Const(c) => {
                    axpy_xor(out, *c, psi, offset, x, low_mask);
                }
                GroupCoeff::SingleTerm { z, c } => {
                    let (z, c) = (*z, *c);
                    if aligned && (z & low_mask) == 0 {
                        let coeff = if (base_i & z).count_ones() & 1 != 0 {
                            -c
                        } else {
                            c
                        };
                        axpy_xor(out, coeff, psi, offset, x, low_mask);
                    } else if aligned && x <= low_mask {
                        let src = &psi[offset..offset + len];
                        for (k, o) in out.iter_mut().enumerate() {
                            let ki = k ^ x;
                            let i = offset | ki;
                            let coeff = if (i & z).count_ones() & 1 != 0 { -c } else { c };
                            *o += coeff * src[ki];
                        }
                    } else {
                        for (k, o) in out.iter_mut().enumerate() {
                            let i = (offset + k) ^ x;
                            let coeff = if (i & z).count_ones() & 1 != 0 { -c } else { c };
                            *o += coeff * psi[i];
                        }
                    }
                }
                GroupCoeff::Bit1 { mask, lut } => {
                    let mask = *mask;
                    if aligned && (mask & low_mask) == 0 {
                        let coeff = lut[((base_i & mask) != 0) as usize];
                        axpy_xor(out, coeff, psi, offset, x, low_mask);
                    } else if aligned && x <= low_mask {
                        let src = &psi[offset..offset + len];
                        for (k, o) in out.iter_mut().enumerate() {
                            let ki = k ^ x;
                            *o += lut[(((offset | ki) & mask) != 0) as usize] * src[ki];
                        }
                    } else {
                        for (k, o) in out.iter_mut().enumerate() {
                            let i = (offset + k) ^ x;
                            *o += lut[((i & mask) != 0) as usize] * psi[i];
                        }
                    }
                }
                GroupCoeff::Bit2 { m0, m1, lut } => {
                    let (m0, m1) = (*m0, *m1);
                    if aligned && ((m0 | m1) & low_mask) == 0 {
                        let idx = (((base_i & m0) != 0) as usize)
                            | ((((base_i & m1) != 0) as usize) << 1);
                        axpy_xor(out, lut[idx], psi, offset, x, low_mask);
                    } else if aligned && (m1 & low_mask) == 0 {
                        // `m1` is constant across the chunk while `m0` splits
                        // the chunk into blocks of length `m0`.
                        let hi = (((base_i & m1) != 0) as usize) << 1;
                        let c0 = lut[hi];
                        let c1 = lut[hi | 1];
                        if c0 == T::ZERO && c1 == T::ZERO {
                            continue;
                        }
                        let flip0 = (x & m0) != 0;
                        let (lo_c, hi_c) = if flip0 { (c1, c0) } else { (c0, c1) };
                        let step = m0 << 1;
                        let sub_mask = m0 - 1;
                        let mut b = 0;
                        while b < len {
                            if lo_c != T::ZERO {
                                axpy_xor(&mut out[b..b + m0], lo_c, psi, offset + b, x, sub_mask);
                            }
                            if hi_c != T::ZERO {
                                axpy_xor(
                                    &mut out[b + m0..b + step],
                                    hi_c,
                                    psi,
                                    offset + b + m0,
                                    x,
                                    sub_mask,
                                );
                            }
                            b += step;
                        }
                    } else if aligned && x <= low_mask {
                        let src = &psi[offset..offset + len];
                        for (k, o) in out.iter_mut().enumerate() {
                            let ki = k ^ x;
                            let i = offset | ki;
                            let idx =
                                (((i & m0) != 0) as usize) | ((((i & m1) != 0) as usize) << 1);
                            *o += lut[idx] * src[ki];
                        }
                    } else {
                        for (k, o) in out.iter_mut().enumerate() {
                            let i = (offset + k) ^ x;
                            let idx =
                                (((i & m0) != 0) as usize) | ((((i & m1) != 0) as usize) << 1);
                            *o += lut[idx] * psi[i];
                        }
                    }
                }
                GroupCoeff::Lut {
                    shifts,
                    len: n_sh,
                    lut,
                } => {
                    let sh = &shifts[..*n_sh as usize];
                    let all_high = aligned && sh.iter().all(|&s| ((1usize << s) & low_mask) == 0);
                    if all_high {
                        let mut idx = 0usize;
                        for (b, &s) in sh.iter().enumerate() {
                            idx |= ((base_i >> s) & 1) << b;
                        }
                        axpy_xor(out, lut[idx], psi, offset, x, low_mask);
                    } else if aligned && x <= low_mask {
                        let src = &psi[offset..offset + len];
                        for (k, o) in out.iter_mut().enumerate() {
                            let ki = k ^ x;
                            let i = offset | ki;
                            let mut idx = 0usize;
                            for (b, &s) in sh.iter().enumerate() {
                                idx |= ((i >> s) & 1) << b;
                            }
                            *o += lut[idx] * src[ki];
                        }
                    } else {
                        for (k, o) in out.iter_mut().enumerate() {
                            let i = (offset + k) ^ x;
                            let mut idx = 0usize;
                            for (b, &s) in sh.iter().enumerate() {
                                idx |= ((i >> s) & 1) << b;
                            }
                            *o += lut[idx] * psi[i];
                        }
                    }
                }
                GroupCoeff::General(terms) => {
                    for (k, o) in out.iter_mut().enumerate() {
                        let i = (offset + k) ^ x;
                        let coeff: T = terms
                            .iter()
                            .map(|&(z, c)| if (i & z).count_ones() & 1 != 0 { -c } else { c })
                            .sum();
                        *o += coeff * psi[i];
                    }
                }
            }
        }
    }
}

impl<T: Scalar> CompiledPauliSum<T> {
    /// `out = H psi`.
    pub(super) fn apply(&self, psi: &[T], out: &mut [T]) {
        LinearOperator::apply(self, psi, out)
    }

    /// Contribution to `⟨ψ|H|ψ⟩` from rows `range` (a power-of-two aligned
    /// chunk), pairing `(j, j ^ x)` with `j < (j ^ x)` for off-diagonal terms.
    fn expectation_chunk(&self, psi: &[T], range: Range<usize>) -> f64 {
        let start = range.start;
        let len = range.end - start;
        let mut sum = 0.0f64;
        match &self.diagonal {
            Diagonal::Terms(terms) if terms.is_empty() => {}
            Diagonal::Terms(terms) => {
                for (k, &p) in psi[start..range.end].iter().enumerate() {
                    sum += diagonal_entry(terms, start + k) * p.norm_sqr();
                }
            }
            Diagonal::Table(table) => {
                for (&d, &p) in table[start..range.end].iter().zip(&psi[start..range.end]) {
                    sum += d * p.norm_sqr();
                }
            }
        }
        let aligned = len.is_power_of_two() && start.is_multiple_of(len);
        let mut off_sum = 0.0f64;
        for group in &self.groups {
            let x = group.x;
            let msb = group.msb;
            if aligned && msb >= len {
                if (start & msb) != 0 {
                    continue;
                }
                off_sum += group_expectation_range(group, psi, start..range.end);
            } else if aligned {
                let step = msb << 1;
                let mut base = start;
                while base < range.end {
                    off_sum += group_expectation_range(group, psi, base..base + msb);
                    base += step;
                }
            } else {
                for j in start..range.end {
                    let i = j ^ x;
                    if j < i {
                        let c = eval_group_coeff(&group.coeff, i);
                        off_sum += re_conj_mul(psi[j], c * psi[i]);
                    }
                }
            }
        }
        sum + 2.0 * off_sum
    }
}

/// `Re(conj(a) · b)`.
#[inline]
fn re_conj_mul<T: Scalar>(a: T, b: T) -> f64 {
    let (ac, bc) = (a.to_complex(), b.to_complex());
    ac.re * bc.re + ac.im * bc.im
}

#[inline]
fn eval_group_coeff<T: Scalar>(coeff: &GroupCoeff<T>, i: usize) -> T {
    match coeff {
        GroupCoeff::Const(c) => *c,
        GroupCoeff::SingleTerm { z, c } => {
            if (i & z).count_ones() & 1 != 0 {
                -*c
            } else {
                *c
            }
        }
        GroupCoeff::Bit1 { mask, lut } => lut[((i & mask) != 0) as usize],
        GroupCoeff::Bit2 { m0, m1, lut } => {
            let idx = (((i & m0) != 0) as usize) | ((((i & m1) != 0) as usize) << 1);
            lut[idx]
        }
        GroupCoeff::Lut { shifts, len, lut } => {
            let mut idx = 0usize;
            for (b, &s) in shifts[..*len as usize].iter().enumerate() {
                idx |= ((i >> s) & 1) << b;
            }
            lut[idx]
        }
        GroupCoeff::General(terms) => terms
            .iter()
            .map(|&(z, c)| if (i & z).count_ones() & 1 != 0 { -c } else { c })
            .sum(),
    }
}

/// `Σ_{j ∈ range} Re(conj(ψ_j) · c_x(j ⊕ x) · ψ_{j ⊕ x})` for a range where
/// every `j` satisfies `j < (j ^ x)`.
fn group_expectation_range<T: Scalar>(
    group: &CompiledGroup<T>,
    psi: &[T],
    range: Range<usize>,
) -> f64 {
    let x = group.x;
    let mut acc = 0.0f64;
    match &group.coeff {
        GroupCoeff::Const(c) => {
            let c = *c;
            for j in range {
                acc += re_conj_mul(psi[j], c * psi[j ^ x]);
            }
        }
        GroupCoeff::SingleTerm { z, c } => {
            let (z, c) = (*z, *c);
            for j in range {
                let i = j ^ x;
                let coeff = if (i & z).count_ones() & 1 != 0 { -c } else { c };
                acc += re_conj_mul(psi[j], coeff * psi[i]);
            }
        }
        GroupCoeff::Bit1 { mask, lut } => {
            let mask = *mask;
            for j in range {
                let i = j ^ x;
                acc += re_conj_mul(psi[j], lut[((i & mask) != 0) as usize] * psi[i]);
            }
        }
        GroupCoeff::Bit2 { m0, m1, lut } => {
            let (m0, m1) = (*m0, *m1);
            for j in range {
                let i = j ^ x;
                let idx = (((i & m0) != 0) as usize) | ((((i & m1) != 0) as usize) << 1);
                acc += re_conj_mul(psi[j], lut[idx] * psi[i]);
            }
        }
        GroupCoeff::Lut { shifts, len, lut } => {
            let sh = &shifts[..*len as usize];
            for j in range {
                let i = j ^ x;
                let mut idx = 0usize;
                for (b, &s) in sh.iter().enumerate() {
                    idx |= ((i >> s) & 1) << b;
                }
                acc += re_conj_mul(psi[j], lut[idx] * psi[i]);
            }
        }
        GroupCoeff::General(terms) => {
            for j in range {
                let i = j ^ x;
                let coeff: T = terms
                    .iter()
                    .map(|&(z, c)| if (i & z).count_ones() & 1 != 0 { -c } else { c })
                    .sum();
                acc += re_conj_mul(psi[j], coeff * psi[i]);
            }
        }
    }
    acc
}

impl<T: Scalar> LinearOperator<T> for CompiledPauliSum<T> {
    fn apply(&self, psi: &[T], out: &mut [T]) {
        if out.len() >= ROW_PARALLEL_THRESHOLD {
            out.par_chunks_mut(ROW_CHUNK)
                .enumerate()
                .for_each(|(i, chunk)| self.apply_chunk(psi, i * ROW_CHUNK, chunk));
        } else {
            for (i, chunk) in out.chunks_mut(ROW_CHUNK).enumerate() {
                self.apply_chunk(psi, i * ROW_CHUNK, chunk);
            }
        }
    }
}

impl<T: Scalar> CompiledPauliSum<T> {
    /// `⟨ψ|H|ψ⟩` without storing `H|ψ⟩`.
    pub(super) fn expectation(&self, psi: &[T]) -> f64 {
        let len = psi.len();
        let n_chunks = len.div_ceil(ROW_CHUNK);
        if len >= ROW_PARALLEL_THRESHOLD {
            let parts: Vec<f64> = (0..n_chunks)
                .into_par_iter()
                .map(|c| {
                    let start = c * ROW_CHUNK;
                    let end = (start + ROW_CHUNK).min(len);
                    self.expectation_chunk(psi, start..end)
                })
                .collect();
            parts.into_iter().sum()
        } else {
            let mut sum = 0.0f64;
            for c in 0..n_chunks {
                let start = c * ROW_CHUNK;
                let end = (start + ROW_CHUNK).min(len);
                sum += self.expectation_chunk(psi, start..end);
            }
            sum
        }
    }
}

pub(crate) fn diagonal_entry(terms: &[(usize, f64)], j: usize) -> f64 {
    terms
        .iter()
        .map(|&(z, c)| if (j & z).count_ones() % 2 == 1 { -c } else { c })
        .sum()
}

/// `Σ f(range)` over `0..len` in fixed chunks, summed in order, so the
/// result is identical from run to run despite running in parallel.
pub(crate) fn chunked_sum<S>(len: usize, f: impl Fn(Range<usize>) -> S + Sync) -> S
where
    S: Send + std::iter::Sum,
{
    if len < PARALLEL_THRESHOLD {
        return f(0..len);
    }
    let parts: Vec<S> = (0..len.div_ceil(BLOCK))
        .into_par_iter()
        .map(|c| f(c * BLOCK..((c + 1) * BLOCK).min(len)))
        .collect();
    parts.into_iter().sum()
}

impl<T: Scalar> DenseState<T> {
    /// `⟨ψ|H|ψ⟩` for a Hermitian `observable`, assuming `ψ` is normalised.
    ///
    /// Terms sharing an X-mask are evaluated in one pass, so this costs a
    /// pass per distinct X-mask rather than per term.
    pub fn expectation(&self, observable: &PauliSum) -> Result<f64, Error> {
        let op = CompiledPauliSum::<T>::new(
            observable,
            self.n_qubits,
            Imaginary::Skip,
            DiagonalStorage::Inline,
        )?;
        Ok(op.expectation(&self.amps))
    }

    /// `⟨ψ|Hᵢ|ψ⟩` for every observable in `observables`. Evaluates observables
    /// in parallel when `n_qubits <= 17` and `observables.len() >= 2`.
    pub fn expectations(&self, observables: &[PauliSum]) -> Result<Vec<f64>, Error> {
        if observables.len() >= 2 && self.n_qubits <= 17 {
            observables
                .par_iter()
                .map(|obs| self.expectation(obs))
                .collect()
        } else {
            observables
                .iter()
                .map(|obs| self.expectation(obs))
                .collect()
        }
    }

    /// `H|ψ⟩`, computed without forming a matrix. The result is generally
    /// not normalised.
    pub fn apply_pauli_sum(&self, hamiltonian: &PauliSum) -> Result<Self, Error> {
        let op = CompiledPauliSum::<T>::new(
            hamiltonian,
            self.n_qubits,
            Imaginary::Reject,
            DiagonalStorage::Inline,
        )?;
        let mut out = vec![T::ZERO; self.amps.len()];
        op.apply(&self.amps, &mut out);
        Ok(DenseState {
            n_qubits: self.n_qubits,
            amps: out,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observable::{Pauli, PauliString};
    use crate::{Circuit, RealStatevector, Statevector};

    #[test]
    fn compiled_pauli_sum_matches_grouped_reference_across_lut_sizes() {
        // 12 qubits (dim = 4096 >= ROW_PARALLEL_THRESHOLD) so parallel paths
        // and every GroupCoeff variant (Const, SingleTerm, Bit1, Bit2, Lut, General) run.
        let n = 12;
        let mut h = PauliSum::new();
        // Diagonal terms
        h.add(
            0.4,
            PauliString::new([(0, Pauli::Z), (5, Pauli::Z)]).unwrap(),
        );
        h.add(-0.7, PauliString::new([(11, Pauli::Z)]).unwrap());
        // Const: X on qubit 0, no Z bits
        h.add(0.5, PauliString::new([(0, Pauli::X)]).unwrap());
        // SingleTerm: Y on qubit 1, Z on qubit 9
        h.add(
            -0.3,
            PauliString::new([(1, Pauli::Y), (9, Pauli::Z)]).unwrap(),
        );
        // Bit1: same X-mask (q2), 2 terms with 1 Z bit
        h.add(0.6, PauliString::new([(2, Pauli::X)]).unwrap());
        h.add(
            0.25,
            PauliString::new([(2, Pauli::X), (3, Pauli::Z)]).unwrap(),
        );
        // Bit2: same X-mask (q3, q4), 3 terms with 2 Z bits (includes odd/even Y)
        h.add(
            0.8,
            PauliString::new([(3, Pauli::X), (4, Pauli::X)]).unwrap(),
        );
        h.add(
            -0.4,
            PauliString::new([(3, Pauli::Y), (4, Pauli::Y)]).unwrap(),
        );
        h.add(
            0.2,
            PauliString::new([(3, Pauli::Y), (4, Pauli::X)]).unwrap(),
        );
        // Lut (k = 4): same X-mask (q5), 4 Z bits
        h.add(
            0.3,
            PauliString::new([(5, Pauli::X), (0, Pauli::Z), (1, Pauli::Z)]).unwrap(),
        );
        h.add(
            -0.2,
            PauliString::new([(5, Pauli::X), (6, Pauli::Z), (7, Pauli::Z)]).unwrap(),
        );
        // General (k = 10 > MAX_LUT_BITS): same X-mask (q10), 10 distinct Z bits
        h.add(
            0.15,
            PauliString::new([
                (10, Pauli::X),
                (0, Pauli::Z),
                (1, Pauli::Z),
                (2, Pauli::Z),
                (3, Pauli::Z),
                (4, Pauli::Z),
            ])
            .unwrap(),
        );
        h.add(
            -0.35,
            PauliString::new([
                (10, Pauli::X),
                (5, Pauli::Z),
                (6, Pauli::Z),
                (7, Pauli::Z),
                (8, Pauli::Z),
                (9, Pauli::Z),
            ])
            .unwrap(),
        );

        let mut circ = Circuit::new(n);
        for q in 0..n {
            circ.ry(0.3 + 0.13 * q as f64, q);
            if q % 2 == 0 {
                circ.rz(0.2 * q as f64, q);
            }
        }
        for q in 0..n - 1 {
            circ.cx(q, q + 1);
        }
        let psi = Statevector::from_circuit(&circ);
        let op = CompiledPauliSum::<num_complex::Complex64>::new(
            &h,
            n,
            Imaginary::Reject,
            DiagonalStorage::Tabulated,
        )
        .unwrap();
        let mut h_psi = vec![num_complex::Complex64::new(0.0, 0.0); 1 << n];
        op.apply(psi.amplitudes(), &mut h_psi);

        // Compare against naive GroupedPauliSum evaluation.
        let grouped =
            GroupedPauliSum::<num_complex::Complex64>::new(&h, n, Imaginary::Reject).unwrap();
        let mut ref_exp = 0.0;
        for (j, (&got, &amp)) in h_psi.iter().zip(psi.amplitudes()).enumerate() {
            let mut row =
                num_complex::Complex64::new(diagonal_entry(&grouped.diagonal, j), 0.0) * amp;
            for g in &grouped.groups {
                let i = j ^ g.x;
                row += g.coefficient(i) * psi.amplitudes()[i];
            }
            assert!((got - row).norm() < 1e-12, "row {j}");
            ref_exp += (amp.conj() * row).re;
        }
        let got_exp = op.expectation(psi.amplitudes());
        assert!((got_exp - ref_exp).abs() < 1e-11, "{got_exp} vs {ref_exp}");

        // Real statevector with Imaginary::Skip.
        let mut rcirc = Circuit::new(n);
        for q in 0..n {
            rcirc.ry(0.25 + 0.11 * q as f64, q);
        }
        for q in 0..n - 1 {
            rcirc.cx(q, q + 1);
        }
        let rpsi = RealStatevector::from_circuit(&rcirc).unwrap();
        let rpsi_c = Statevector::from_circuit(&rcirc);
        let re_real = rpsi.expectation(&h).unwrap();
        let re_complex = rpsi_c.expectation(&h).unwrap();
        assert!(
            (re_real - re_complex).abs() < 1e-11,
            "real {re_real} vs complex {re_complex}"
        );
    }
}
