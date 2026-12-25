use core::cmp::Ordering;
use std::borrow::Cow;
use std::ops::Range;

use num_traits::PrimInt;

use super::error::{length, value_in_range, InputError};
use super::index;
use crate::{diagonal_in_range, in_range, narrow, widen, Real, Scalar};

/// The caller's names of a CSR's three arrays, by which every [`InputError`] of [`CsrRef::named`] names one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsrNames {
    /// The row pointers' name.
    pub row_ptrs: &'static str,
    /// The column indices' name.
    pub col_indices: &'static str,
    /// The values' name.
    pub values: &'static str,
}

impl CsrNames {
    /// The names of [`CsrRef::new`]'s and [`TriangleCsrRef::upper`]'s parameters.
    pub const CSR_REF: Self = Self {
        row_ptrs: "row_ptrs",
        col_indices: "col_indices",
        values: "values",
    };
}

/// Borrowed CSR of a symmetric `A`, checked whole by [`CsrRef::new`].
#[derive(Clone, Copy, Debug)]
pub struct CsrRef<'a, T, I = u32>(pub(crate) CsrArrays<'a, T, I>);

impl<'a, T: Real, I: PrimInt> CsrRef<'a, T, I> {
    /// Checks shape, column range, every value [in range](InputError::OutOfRange), symmetry within `8ε` of the larger mirror and each [diagonal](InputError::Diagonal).
    pub fn new(
        n: usize,
        row_ptrs: &'a [I],
        col_indices: &'a [I],
        values: &'a [T],
    ) -> Result<Self, InputError> {
        Self::named(n, row_ptrs, col_indices, values, CsrNames::CSR_REF)
    }

    /// [`CsrRef::new`], each array named in an error by its name in `names`.
    pub fn named(
        n: usize,
        row_ptrs: &'a [I],
        col_indices: &'a [I],
        values: &'a [T],
        names: CsrNames,
    ) -> Result<Self, InputError> {
        let arrays = CsrArrays::shaped(n, row_ptrs, col_indices, values, names)?;
        arrays
            .canonical(names.values)?
            .check_mirrors(names.values, T::epsilon())?;
        Ok(Self(arrays))
    }

    /// [`CsrRef::named`] for arrays the caller gives up: unsorted rows are sorted and their repeated columns summed in them once, not in a copy at each read.
    ///
    /// `rounded_to` is the type that rounded the values, `f32` for ones widened from it: symmetry is within `8ε` of it, or of `T` if that is wider, and nothing else changes. The upper triangle is the one factored, so a gap that passes can ground, scale or clamp a singular block as `A` and not as `Aᵀ`.
    ///
    /// Afterwards the first `row_ptrs[n]` entries are the matrix, and any past them are stale.
    ///
    /// # Errors
    /// [`CsrRef::named`]'s, a position in the arrays as passed. They can be left half rewritten, still a valid CSR but of another matrix: discard them, or fill them again before another call.
    pub fn in_place(
        n: usize,
        row_ptrs: &'a mut [I],
        col_indices: &'a mut [I],
        values: &'a mut [T],
        names: CsrNames,
        rounded_to: Scalar,
    ) -> Result<Self, InputError> {
        let kept = match CsrArrays::shaped(n, row_ptrs, col_indices, values, names)?.order {
            Order::Canonical => values.len(),
            Order::Unsorted => coalesce(names.values, row_ptrs, col_indices, values)?,
        };
        let epsilon = narrow::<T>(rounded_to.epsilon()).max(T::epsilon());
        let arrays = CsrArrays {
            row_ptrs,
            col_indices: &col_indices[..kept],
            values: &values[..kept],
            order: Order::Canonical,
            epsilon,
            null_vector: None,
        };
        arrays
            .canonical(names.values)?
            .check_mirrors(names.values, epsilon)?;
        Ok(Self(arrays))
    }
}

macro_rules! takes_null_vector {
    ($view:ident) => {
        impl<'a, T: Real, I: PrimInt> $view<'a, T, I> {
            /// States that `A z = 0`: each component where `z` is not `0` is singular, and its factor floats and projects `z` out of what it solves, as a [`FactorWidth2`](super::FactorWidth2)'s does. The entries alone cannot say so past rounding, and a block they leave open is grounded, on which PCG can stall. `z` is the block's scaling too, so none is searched for. A component where `z` is `0` is reduced as without it.
            ///
            /// For `A = D L D`, `L` a Laplacian, `z` is `1/D`: `√degree` for a normalized Laplacian. Its magnitudes alone are read, up to a factor for each component. The build checks them, and is [`NotNull`](crate::BuildError::NotNull) where a row of `|A|` misses balance by more than `√ε` of its diagonal, `ε` that of the type that rounded the values; a real ground below that passes, and its part of a right-hand side is then lost.
            ///
            /// # Errors
            /// [`LengthMismatch`](InputError::LengthMismatch) unless `z` has an entry for each vertex, [`OutOfRange`](InputError::OutOfRange) at one that is not finite.
            pub fn null_vector(mut self, z: &'a [T]) -> Result<Self, InputError> {
                let parameter = "null_vector";
                length(parameter, self.0.n(), z.len())?;
                if let Some(entry) = z.iter().position(|z| !z.is_finite()) {
                    return Err(InputError::OutOfRange { parameter, entry });
                }
                self.0.null_vector = Some(z);
                Ok(self)
            }
        }
    };
}

takes_null_vector!(CsrRef);
takes_null_vector!(TriangleCsrRef);

/// Borrowed CSR of the upper triangle of a symmetric `A`, diagonal included, checked whole by [`TriangleCsrRef::upper`].
#[derive(Clone, Copy, Debug)]
pub struct TriangleCsrRef<'a, T, I = u32>(pub(crate) CsrArrays<'a, T, I>);

impl<'a, T: Real, I: PrimInt> TriangleCsrRef<'a, T, I> {
    /// Checks shape, column range, every value [in range](InputError::OutOfRange), no nonzero below the diagonal and each [diagonal](InputError::Diagonal).
    pub fn upper(
        n: usize,
        row_ptrs: &'a [I],
        col_indices: &'a [I],
        values: &'a [T],
    ) -> Result<Self, InputError> {
        let names = CsrNames::CSR_REF;
        let arrays = CsrArrays::shaped(n, row_ptrs, col_indices, values, names)?;
        arrays.canonical(names.values)?.check_upper(names.values)?;
        Ok(Self(arrays))
    }
}

/// The caller's arrays, borrowed, and whether their rows are already canonical.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CsrArrays<'a, T, I> {
    row_ptrs: &'a [I],
    col_indices: &'a [I],
    values: &'a [T],
    order: Order,
    /// The `ε` of the type that rounded the values.
    epsilon: T,
    /// The caller's `z` with `A z = 0`, `0` on a component it states nothing of.
    null_vector: Option<&'a [T]>,
}

/// Canonical rows have strictly ascending columns; others are sorted and coalesced each time they are read.
#[derive(Clone, Copy, Debug)]
enum Order {
    Canonical,
    Unsorted,
}

impl<'a, T: Real, I: PrimInt> CsrArrays<'a, T, I> {
    /// Row pointers in order and every column below `n`; no value read.
    fn shaped(
        n: usize,
        row_ptrs: &'a [I],
        col_indices: &'a [I],
        values: &'a [T],
        names: CsrNames,
    ) -> Result<Self, InputError> {
        length(names.row_ptrs, n.saturating_add(1), row_ptrs.len())?;
        length(names.values, col_indices.len(), values.len())?;
        let pointer = |entry| representable(names.row_ptrs, row_ptrs, entry);
        let row_ptr_last = pointer(n)?;
        if row_ptrs[0] != I::zero() {
            pointer(0)?;
            return Err(InputError::RowPtrs {
                parameter: names.row_ptrs,
                row: 0,
            });
        }
        length(names.col_indices, row_ptr_last, col_indices.len())?;
        // From 0 and in order up to a decrease, only the pointer after it can be negative.
        if let Some(row) = (0..n).find(|&i| row_ptrs[i] > row_ptrs[i + 1]) {
            pointer(row + 1)?;
            return Err(InputError::RowPtrs {
                parameter: names.row_ptrs,
                row,
            });
        }
        let order = match is_canonical(names.col_indices, row_ptrs, col_indices)? {
            true => Order::Canonical,
            false => Order::Unsorted,
        };
        Ok(Self {
            row_ptrs,
            col_indices,
            values,
            order,
            epsilon: T::epsilon(),
            null_vector: None,
        })
    }

    pub(crate) fn n(&self) -> usize {
        self.row_ptrs.len() - 1
    }

    /// Stored entries.
    pub(crate) fn nnz(&self) -> usize {
        self.col_indices.len()
    }

    /// The caller's null vector, and how far off a row it may be: `√ε`, as a Gram's cycles may close.
    pub(crate) fn null_vector(&self) -> Option<(&'a [T], f64)> {
        self.null_vector.map(|z| (z, widen(self.epsilon).sqrt()))
    }

    /// Unsorted rows are rewritten here, at construction to check them and again to factor: keeping the copy would cost `Input` its `Copy`. [`CsrRef::in_place`] leaves none.
    fn canonical(&self, values: &'static str) -> Result<Canonical<'a, T, I>, InputError> {
        match self.order {
            Order::Canonical => Ok(Canonical {
                row_ptrs: Cow::Borrowed(self.row_ptrs),
                col_indices: Cow::Borrowed(self.col_indices),
                values: Cow::Borrowed(self.values),
            }),
            Order::Unsorted => rewrite(values, self),
        }
    }
}

fn representable<I: PrimInt>(
    parameter: &'static str,
    row_ptrs: &[I],
    entry: usize,
) -> Result<usize, InputError> {
    (row_ptrs[entry].to_usize()).ok_or(InputError::IndexOutOfRange { parameter, entry })
}

/// A symmetric `A` in canonical rows; checked whenever reached from outside this module, as only [`Canonical::of`] is.
pub(crate) struct Canonical<'a, T: Clone, I: Clone> {
    row_ptrs: Cow<'a, [I]>,
    col_indices: Cow<'a, [I]>,
    values: Cow<'a, [T]>,
}

impl<'a, T: Real, I: PrimInt> Canonical<'a, T, I> {
    pub(crate) fn of(arrays: CsrArrays<'a, T, I>) -> Self {
        let values = CsrNames::CSR_REF.values;
        arrays.canonical(values).expect("checked when constructed")
    }

    pub(crate) fn n(&self) -> usize {
        self.row_ptrs.len() - 1
    }

    /// The entries in `span` of the arrays, stored zeros included.
    fn entries(&self, span: Range<usize>) -> impl ExactSizeIterator<Item = (usize, T)> + '_ {
        let columns = self.col_indices[span.clone()].iter().map(|&j| index(j));
        columns.zip(self.values[span].iter().copied())
    }

    fn span(&self, i: usize) -> Range<usize> {
        index(self.row_ptrs[i])..index(self.row_ptrs[i + 1])
    }

    /// Row `i`'s canonical entries, stored zeros included.
    pub(crate) fn row(&self, i: usize) -> impl Iterator<Item = (usize, T)> + '_ {
        self.entries(self.span(i))
    }

    /// Row `i`'s span above its diagonal, found from the row's end: reads those columns and one more.
    fn above_span(&self, i: usize) -> Range<usize> {
        let span = self.span(i);
        let end = span.end;
        end - self.col_indices[span]
            .iter()
            .rev()
            .take_while(|&&j| index(j) > i)
            .count()..end
    }

    /// Row `i`'s entries above its diagonal, stored zeros included.
    pub(crate) fn above(&self, i: usize) -> impl ExactSizeIterator<Item = (usize, T)> + '_ {
        self.entries(self.above_span(i))
    }

    /// Row `i`'s diagonal, zero when not stored, and its entries above it, stored zeros included.
    pub(crate) fn upper_row(
        &self,
        i: usize,
    ) -> (T, impl ExactSizeIterator<Item = (usize, T)> + '_) {
        let above = self.above_span(i);
        let at = above.start.checked_sub(1);
        let stored = at.filter(|&k| k >= self.span(i).start && index(self.col_indices[k]) == i);
        // A stored `−0` reads as absent, as it couples nothing.
        let diagonal = match stored.map(|k| self.values[k]) {
            Some(d) if d != T::zero() => d,
            _ => T::zero(),
        };
        (diagonal, self.entries(above))
    }

    /// Each nonzero `(i, j)`, `i < j`, its mirror found by a per-row cursor (binary search: +6-15% build).
    fn check_mirrors(&self, values: &'static str, epsilon: T) -> Result<(), InputError> {
        let mut cursors = self.row_ptrs[..self.n()].to_vec();
        for row in 0..self.n() {
            let row_end = self.row_ptrs[row + 1];
            // Claimed like any mirror: claiming diagonals up front would skip those below.
            let diagonal = self.claim(&mut cursors, row, row, values)?;
            let mut cursor = cursors[row];
            while cursor < row_end {
                let at = index(cursor);
                let col = index(self.col_indices[at]);
                let upper = value_in_range(values, &self.values, at)?;
                cursor = cursor + I::one();
                // Duplicates can coalesce to exactly zero, which needs no mirror.
                if upper == T::zero() {
                    continue;
                }
                let lower = self.claim(&mut cursors, col, row, values)?;
                if !approximately_equal(upper, lower, epsilon) {
                    return Err(InputError::NotSymmetric { row });
                }
            }
            // Every entry of the row is read and in range by now, so its own nonzeros are its edges.
            let coupled = || self.values[self.span(row)].iter().any(|&v| v != T::zero());
            check_diagonal(diagonal, coupled, row)?;
        }
        Ok(())
    }

    /// Advances row `row`'s cursor to `col`; a merge-join only because each entry is claimed once. Stored zeros count as absent.
    fn claim(
        &self,
        cursors: &mut [I],
        row: usize,
        col: usize,
        values: &'static str,
    ) -> Result<T, InputError> {
        let row_end = self.row_ptrs[row + 1];
        let mut cursor = cursors[row];
        let mut found = T::zero();
        while cursor < row_end {
            let at = index(cursor);
            let j = index(self.col_indices[at]);
            if j > col {
                break;
            }
            let value = value_in_range(values, &self.values, at)?;
            cursor = cursor + I::one();
            if j == col {
                found = value;
                break;
            }
            // Skipped a stored entry whose own mirror above the diagonal is missing.
            if value != T::zero() {
                return Err(InputError::NotSymmetric { row });
            }
        }
        cursors[row] = cursor;
        Ok(found)
    }

    /// Upper storage is symmetric by shape: no mirror is found, and a nonzero below the diagonal is rejected.
    fn check_upper(&self, values: &'static str) -> Result<(), InputError> {
        // Row `j`'s edges to rows above it are stored in those rows, so they are marked ahead.
        let mut coupled_above = vec![false; self.n()];
        for row in 0..self.n() {
            let (mut diagonal, mut coupled) = (T::zero(), false);
            let span = self.span(row);
            for (at, &col) in span.clone().zip(&self.col_indices[span]) {
                let col = index(col);
                let value = value_in_range(values, &self.values, at)?;
                if value == T::zero() {
                    continue;
                }
                match col.cmp(&row) {
                    Ordering::Less => return Err(InputError::OutsideTriangle { row }),
                    Ordering::Equal => diagonal = value,
                    Ordering::Greater => (coupled, coupled_above[col]) = (true, true),
                }
            }
            check_diagonal(diagonal, || coupled || coupled_above[row], row)?;
        }
        Ok(())
    }
}

/// Positive and at most `MAX/4`, or zero on a row with no nonzero edge.
fn check_diagonal<T: Real>(
    diagonal: T,
    coupled: impl FnOnce() -> bool,
    row: usize,
) -> Result<(), InputError> {
    let admissible = match diagonal {
        d if d > T::zero() => diagonal_in_range(d),
        d if d == T::zero() => !coupled(),
        _ => false,
    };
    match admissible {
        true => Ok(()),
        false => Err(InputError::Diagonal { row }),
    }
}

/// Mirrors within `8ε` of the larger are equal: a product taken in another order on each side rounds them apart. Not within `ε·√(a_ii·a_jj)`, as cancellation leaves: only the upper one is read, so that would drop a weak edge or change its weight many times over.
fn approximately_equal<T: Real>(left: T, right: T, epsilon: T) -> bool {
    if left == right {
        return true;
    }
    let eight = T::from(8.0).unwrap_or_else(T::one);
    let scale = left.abs().max(right.abs());
    (left - right).abs() <= eight * epsilon * scale
}

/// Reads no value, sparing a stream: the checks after it read each. Accumulated, not short-circuited: the `all` form measured 0.4-2% slower.
fn is_canonical<I: PrimInt>(
    parameter: &'static str,
    row_ptrs: &[I],
    col_indices: &[I],
) -> Result<bool, InputError> {
    // `None` means `I` cannot represent `n`, so every `I` value is below it.
    let limit = I::from(row_ptrs.len() - 1);
    let mut canonical = true;
    let outside = |j: I| j < I::zero() || limit.is_some_and(|limit| j >= limit);
    for bounds in row_ptrs.windows(2) {
        let start = index(bounds[0]);
        let columns = &col_indices[start..index(bounds[1])];
        if let Some(at) = columns.iter().position(|&j| outside(j)) {
            return Err(InputError::IndexOutOfRange {
                parameter,
                entry: start + at,
            });
        }
        for pair in columns.windows(2) {
            canonical &= pair[0] < pair[1];
        }
    }
    Ok(canonical)
}

/// [`coalesce`]d into a copy, in the input's own index type.
fn rewrite<'a, T: Real, I: PrimInt>(
    parameter: &'static str,
    csr: &CsrArrays<'_, T, I>,
) -> Result<Canonical<'a, T, I>, InputError> {
    let mut row_ptrs = csr.row_ptrs.to_vec();
    let mut col_indices = csr.col_indices.to_vec();
    let mut values = csr.values.to_vec();
    let nnz = coalesce(parameter, &mut row_ptrs, &mut col_indices, &mut values)?;
    col_indices.truncate(nnz);
    values.truncate(nnz);
    Ok(Canonical {
        row_ptrs: Cow::Owned(row_ptrs),
        col_indices: Cow::Owned(col_indices),
        values: Cow::Owned(values),
    })
}

/// Sorts and coalesces each row where it stands, and counts the entries kept, which lead the arrays; each value, and each repeated column's sum, is checked at the position it was passed at.
fn coalesce<T: Real, I: PrimInt>(
    parameter: &'static str,
    row_ptrs: &mut [I],
    col_indices: &mut [I],
    values: &mut [T],
) -> Result<usize, InputError> {
    let mut entries: Vec<(I, T, usize)> = Vec::new();
    let (mut start, mut kept) = (0, 0);
    for bound in &mut row_ptrs[1..] {
        entries.clear();
        let end = index(*bound);
        for (at, &col) in (start..end).zip(&col_indices[start..end]) {
            let value = value_in_range(parameter, values, at)?;
            entries.push((col, value, at));
        }
        start = end;
        // One row's degree, not nnz. Stable, so duplicates sum in stored order.
        entries.sort_by_key(|&(col, _, _)| col);
        for group in entries.chunk_by(|left, right| left.0 == right.0) {
            let (col, first, at) = group[0];
            let folded = group[1..].iter().fold(first, |sum, &(_, v, _)| sum + v);
            // A single entry was checked above; only a sum can leave the range here.
            if group.len() > 1 && !in_range(folded) {
                return Err(InputError::OutOfRange {
                    parameter,
                    entry: at,
                });
            }
            // Never past the row read into `entries`, so no unread entry is overwritten.
            col_indices[kept] = col;
            values[kept] = folded;
            kept += 1;
        }
        // At most the pointer it replaces, which `I` holds.
        *bound = I::from(kept).expect("a coalesced count fits the input's type");
    }
    Ok(kept)
}
