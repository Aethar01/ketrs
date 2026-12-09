//! Hermitian operators stored as sparse matrices in the computational basis.
//!
//! Some operators are cheap as matrices but expensive as Pauli sums: a hop
//! whose amplitude is an arbitrary function of the configuration, for
//! example, has one nonzero per hop but needs nearly every Z-string to be
//! written out in Paulis. [`SparseOperator`] stores such an operator in
//! compressed sparse row (CSR) form and works wherever a statevector takes
//! a Hamiltonian for `⟨ψ|A|ψ⟩`, `A|ψ⟩` or `exp(-iAt)|ψ⟩`.

use crate::error::Error;
use crate::scalar::Scalar;
use crate::statevector::hamiltonian::chunked_sum;
use crate::statevector::krylov::LinearOperator;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::any::Any;
use std::borrow::Cow;

/// Rows per state above which products and Hermitian checks run in parallel.
const PARALLEL_ROWS: usize = 1 << 12;

/// Compact CSR column indices (`u32` whenever `dim <= u32::MAX`).
#[derive(Clone, Debug, PartialEq)]
enum ColIndices {
    U32(Vec<u32>),
    Usize(Vec<usize>),
}

/// A Hermitian operator on `n` qubits, stored as a `2ⁿ × 2ⁿ` sparse matrix
/// in CSR form. Row and column `i` are the basis state with index `i`
/// (qubit 0 is the least significant bit, as everywhere in ketrs).
#[derive(Clone, Debug, PartialEq)]
pub struct SparseOperator {
    n_qubits: usize,
    indptr: Vec<usize>,
    indices: ColIndices,
    data: Vec<C64>,
    real: bool,
}

impl SparseOperator {
    /// Build from CSR arrays: the entries of row `i` are
    /// `data[indptr[i]..indptr[i+1]]` in columns
    /// `indices[indptr[i]..indptr[i+1]]`. Repeated entries are summed.
    ///
    /// Fails unless the arrays describe a Hermitian `2ⁿ × 2ⁿ` matrix (to a
    /// tolerance of `1e-12` relative to its largest entry).
    pub fn from_csr(
        n_qubits: usize,
        indptr: Vec<usize>,
        indices: Vec<usize>,
        data: Vec<C64>,
    ) -> Result<Self, Error> {
        if n_qubits >= usize::BITS as usize - 1 {
            return Err(Error::InvalidArgument(format!(
                "{n_qubits} qubits is too many"
            )));
        }
        let dim = 1usize << n_qubits;
        let invalid = |message: String| Err(Error::InvalidArgument(message));
        if indptr.len() != dim + 1 {
            return invalid(format!(
                "indptr has {} entries, a {dim}x{dim} matrix needs {}",
                indptr.len(),
                dim + 1
            ));
        }
        if indptr[0] != 0 || indptr.windows(2).any(|w| w[0] > w[1]) {
            return invalid("indptr must start at 0 and never decrease".into());
        }
        if indptr[dim] != indices.len() || indices.len() != data.len() {
            return invalid(format!(
                "indptr ends at {} but there are {} indices and {} values",
                indptr[dim],
                indices.len(),
                data.len()
            ));
        }
        if let Some(&j) = indices.iter().find(|&&j| j >= dim) {
            return invalid(format!("column {j} is out of range for dimension {dim}"));
        }
        if data.iter().any(|c| !c.re.is_finite() || !c.im.is_finite()) {
            return invalid("matrix entries must be finite".into());
        }

        // Sort each row by column and merge repeats, so lookups can bisect.
        let mut new_indptr = Vec::with_capacity(dim + 1);
        let mut new_indices = Vec::with_capacity(indices.len());
        let mut new_data = Vec::with_capacity(data.len());
        new_indptr.push(0);
        let mut row: Vec<(usize, C64)> = Vec::new();
        for i in 0..dim {
            row.clear();
            row.extend((indptr[i]..indptr[i + 1]).map(|k| (indices[k], data[k])));
            row.sort_unstable_by_key(|&(j, _)| j);
            for &(j, c) in &row {
                if new_indices.len() > new_indptr[i] && *new_indices.last().unwrap() == j {
                    *new_data.last_mut().unwrap() += c;
                } else {
                    new_indices.push(j);
                    new_data.push(c);
                }
            }
            new_indptr.push(new_indices.len());
        }

        let packed_indices = if dim <= u32::MAX as usize {
            ColIndices::U32(new_indices.into_iter().map(|j| j as u32).collect())
        } else {
            ColIndices::Usize(new_indices)
        };
        let op = SparseOperator {
            n_qubits,
            real: new_data.iter().all(|c| c.im == 0.0),
            indptr: new_indptr,
            indices: packed_indices,
            data: new_data,
        };
        op.check_hermitian()?;
        Ok(op)
    }

    #[inline]
    fn col_at(&self, k: usize) -> usize {
        match &self.indices {
            ColIndices::U32(cols) => cols[k] as usize,
            ColIndices::Usize(cols) => cols[k],
        }
    }

    fn check_hermitian(&self) -> Result<(), Error> {
        let scale = if self.data.len() >= PARALLEL_ROWS {
            self.data
                .par_iter()
                .map(|c| c.norm())
                .reduce(|| 0.0, f64::max)
        } else {
            self.data.iter().map(|c| c.norm()).fold(0.0, f64::max)
        };
        let tolerance = 1e-12 * scale.max(f64::MIN_POSITIVE);
        let dim = self.dim();

        // Check every diagonal entry (j == i) and upper-triangle entry (j > i)
        // against its mirror (j, i), while counting how many significant lower-
        // triangle entries (j < i) exist vs how many were matched from above.
        // Because rows have unique sorted column indices, every significant
        // lower entry is matched iff matched_lower == total_lower.
        let check_row = |i: usize| -> Result<(usize, usize), Error> {
            let mut matched_lower = 0usize;
            let mut total_lower = 0usize;
            for k in self.indptr[i]..self.indptr[i + 1] {
                let j = self.col_at(k);
                let val = self.data[k];
                if j == i {
                    if val.im.abs() > tolerance {
                        return Err(Error::InvalidArgument(format!(
                            "the matrix is not Hermitian: entry ({i}, {j}) is {val} but ({j}, {i}) is {val}"
                        )));
                    }
                } else if j > i {
                    let mirrored = self.entry(j, i);
                    if (val - mirrored.conj()).norm() > tolerance {
                        return Err(Error::InvalidArgument(format!(
                            "the matrix is not Hermitian: entry ({i}, {j}) is {val} but ({j}, {i}) is {mirrored}"
                        )));
                    }
                    if mirrored.norm() > tolerance {
                        matched_lower += 1;
                    }
                } else if val.norm() > tolerance {
                    total_lower += 1;
                }
            }
            Ok((matched_lower, total_lower))
        };

        let (matched_lower, total_lower) = if dim >= PARALLEL_ROWS {
            (0..dim).into_par_iter().map(check_row).try_reduce(
                || (0usize, 0usize),
                |(m0, t0), (m1, t1)| Ok((m0 + m1, t0 + t1)),
            )?
        } else {
            let (mut m, mut t) = (0usize, 0usize);
            for i in 0..dim {
                let (dm, dt) = check_row(i)?;
                m += dm;
                t += dt;
            }
            (m, t)
        };

        if matched_lower != total_lower {
            // At least one significant lower-triangle entry has no stored upper
            // mirror; locate and report it.
            for i in 0..dim {
                for k in self.indptr[i]..self.indptr[i + 1] {
                    let j = self.col_at(k);
                    if j < i {
                        let mirrored = self.entry(j, i);
                        if (self.data[k] - mirrored.conj()).norm() > tolerance {
                            return Err(Error::InvalidArgument(format!(
                                "the matrix is not Hermitian: entry ({i}, {j}) is {} but ({j}, {i}) is {}",
                                self.data[k], mirrored
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The entry in row `i`, column `j`.
    pub fn entry(&self, i: usize, j: usize) -> C64 {
        let row = self.indptr[i]..self.indptr[i + 1];
        let found = match &self.indices {
            ColIndices::U32(cols) => u32::try_from(j)
                .ok()
                .and_then(|j32| cols[row.clone()].binary_search(&j32).ok()),
            ColIndices::Usize(cols) => cols[row.clone()].binary_search(&j).ok(),
        };
        match found {
            Some(k) => self.data[row.start + k],
            None => C64::new(0.0, 0.0),
        }
    }

    /// Number of qubits the operator acts on.
    pub fn n_qubits(&self) -> usize {
        self.n_qubits
    }

    /// Matrix dimension, `2ⁿ`.
    pub fn dim(&self) -> usize {
        1 << self.n_qubits
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Whether every entry is real (a real symmetric matrix).
    pub fn is_real(&self) -> bool {
        self.real
    }

    /// The matrix with entries converted to `T`, ready to multiply states
    /// of that type. Real `T` keeps only the real parts of the entries,
    /// which is exact for expectation values of real states (the imaginary
    /// part of a Hermitian matrix is antisymmetric) and is otherwise
    /// rejected by the callers.
    pub(crate) fn prepare<T: Scalar>(&self) -> PreparedSparse<'_, T> {
        let data: Cow<'_, [T]> =
            if let Some(same) = (&self.data as &dyn Any).downcast_ref::<Vec<T>>() {
                Cow::Borrowed(same.as_slice())
            } else {
                Cow::Owned(
                    self.data
                        .iter()
                        .map(|&c| T::from_complex(c).unwrap_or_else(|| T::from_real(c.re)))
                        .collect(),
                )
            };
        PreparedSparse { op: self, data }
    }
}

/// A [`SparseOperator`] with its entries converted to the amplitude type.
pub(crate) struct PreparedSparse<'a, T: Scalar> {
    op: &'a SparseOperator,
    data: Cow<'a, [T]>,
}

impl<T: Scalar> PreparedSparse<'_, T> {
    #[inline]
    fn row_u32(indptr: &[usize], cols: &[u32], data: &[T], i: usize, x: &[T]) -> T {
        let start = indptr[i];
        let end = indptr[i + 1];
        let mut acc = T::ZERO;
        for (&v, &col) in data[start..end].iter().zip(&cols[start..end]) {
            acc += v * x[col as usize];
        }
        acc
    }

    #[inline]
    fn row_usize(indptr: &[usize], cols: &[usize], data: &[T], i: usize, x: &[T]) -> T {
        let start = indptr[i];
        let end = indptr[i + 1];
        let mut acc = T::ZERO;
        for (&v, &col) in data[start..end].iter().zip(&cols[start..end]) {
            acc += v * x[col];
        }
        acc
    }

    /// `⟨x|A|x⟩`, real for Hermitian `A`.
    pub(crate) fn expectation(&self, x: &[T]) -> f64 {
        let indptr = &self.op.indptr;
        let data = &self.data[..];
        match &self.op.indices {
            ColIndices::U32(cols) => chunked_sum(x.len(), |range| {
                range
                    .map(|i| {
                        (x[i].conj() * Self::row_u32(indptr, cols, data, i, x))
                            .to_complex()
                            .re
                    })
                    .sum::<f64>()
            }),
            ColIndices::Usize(cols) => chunked_sum(x.len(), |range| {
                range
                    .map(|i| {
                        (x[i].conj() * Self::row_usize(indptr, cols, data, i, x))
                            .to_complex()
                            .re
                    })
                    .sum::<f64>()
            }),
        }
    }
}

impl<T: Scalar> LinearOperator<T> for PreparedSparse<'_, T> {
    fn apply(&self, x: &[T], out: &mut [T]) {
        let indptr = &self.op.indptr;
        let data = &self.data[..];
        match &self.op.indices {
            ColIndices::U32(cols) => {
                if x.len() >= PARALLEL_ROWS {
                    out.par_iter_mut()
                        .enumerate()
                        .for_each(|(i, o)| *o = Self::row_u32(indptr, cols, data, i, x));
                } else {
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = Self::row_u32(indptr, cols, data, i, x);
                    }
                }
            }
            ColIndices::Usize(cols) => {
                if x.len() >= PARALLEL_ROWS {
                    out.par_iter_mut()
                        .enumerate()
                        .for_each(|(i, o)| *o = Self::row_usize(indptr, cols, data, i, x));
                } else {
                    for (i, o) in out.iter_mut().enumerate() {
                        *o = Self::row_usize(indptr, cols, data, i, x);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> C64 {
        C64::new(re, im)
    }

    #[test]
    fn rejects_non_hermitian() {
        // [[0, 1], [2, 0]]
        let err =
            SparseOperator::from_csr(1, vec![0, 1, 2], vec![1, 0], vec![c(1., 0.), c(2., 0.)]);
        assert!(err.is_err());
        // [[0, i], [i, 0]] is not Hermitian; [[0, i], [-i, 0]] is.
        assert!(
            SparseOperator::from_csr(1, vec![0, 1, 2], vec![1, 0], vec![c(0., 1.), c(0., 1.)])
                .is_err()
        );
        let y = SparseOperator::from_csr(1, vec![0, 1, 2], vec![1, 0], vec![c(0., -1.), c(0., 1.)])
            .unwrap();
        assert!(!y.is_real());
        // Lower-triangle-only non-zero entry [[0, 0], [1, 0]] must be caught.
        assert!(SparseOperator::from_csr(1, vec![0, 0, 1], vec![0], vec![c(1., 0.)]).is_err());
        // Complex diagonal entry [[i, 0], [0, 0]] is not Hermitian.
        assert!(SparseOperator::from_csr(1, vec![0, 1, 1], vec![0], vec![c(0., 1.)]).is_err());
        // Zero-copy borrow for C64.
        assert!(matches!(y.prepare::<C64>().data, Cow::Borrowed(_)));
        assert!(matches!(y.prepare::<f64>().data, Cow::Owned(_)));
    }

    #[test]
    fn merges_repeated_entries() {
        let op = SparseOperator::from_csr(
            1,
            vec![0, 2, 3],
            vec![1, 1, 0],
            vec![c(0.5, 0.), c(0.5, 0.), c(1., 0.)],
        )
        .unwrap();
        assert_eq!(op.nnz(), 2);
        assert_eq!(op.entry(0, 1), c(1., 0.));
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(SparseOperator::from_csr(2, vec![0, 0], vec![], vec![]).is_err());
        assert!(SparseOperator::from_csr(1, vec![0, 1, 1], vec![2], vec![c(1., 0.)]).is_err());
    }
}
