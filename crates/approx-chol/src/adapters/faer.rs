//! faer's row-major sparse matrices as [`CsrRef`] views and an [`ApproxInverse`] as faer's operator, which reads the `Par` each of its methods takes as a [`Threads`] budget. Its dense matrices are blocks through inflight's `faer` feature.

use std::num::NonZeroUsize;

use faer::matrix_free::{BiLinOp, BiPrecond, LinOp, Precond};
use faer::sparse::SparseRowMatRef;
use faer::traits::ComplexField;
use faer::{MatMut, MatRef, Par};
use num_traits::PrimInt;

use super::square;
use crate::input::{CsrNames, CsrRef, InputError};
use crate::{ApplyError, ApproxInverse, MemStack, Real, StackReq, Threads};

/// faer's names of a `SparseRowMatRef`'s arrays.
const NAMES: CsrNames = CsrNames {
    row_ptrs: "row_ptr",
    col_indices: "col_idx",
    values: "val",
};

impl<'a, T: Real, I: faer::Index + PrimInt> TryFrom<SparseRowMatRef<'a, I, T>>
    for CsrRef<'a, T, I>
{
    type Error = InputError;

    fn try_from(matrix: SparseRowMatRef<'a, I, T>) -> Result<Self, InputError> {
        let n = square(matrix.nrows(), matrix.ncols())?;
        let symbolic = matrix.symbolic();
        let row_ptrs = symbolic.row_ptr();
        // Row counts filling every span are compact storage, so the arrays still borrow as CSR.
        if let Some(row) = (0..n).find(|&i| symbolic.row_range(i).end != row_ptrs[i + 1].zx()) {
            return Err(InputError::RowGap { row });
        }
        // faer may keep spare capacity past the last row.
        let end = row_ptrs[n].zx();
        let (col_indices, values) = (&symbolic.col_idx()[..end], &matrix.val()[..end]);
        CsrRef::named(n, row_ptrs, col_indices, values, NAMES)
    }
}

/// faer's `Par::Seq` is `Count(1)`, `Par::Rayon(n)` is `Count(n)`.
fn threads(par: Par) -> Threads {
    Threads::Count(NonZeroUsize::new(par.degree()).unwrap_or(NonZeroUsize::MIN))
}

/// faer's operators return nothing, so an error panics, as faer's own do.
#[track_caller]
fn or_panic(result: Result<(), ApplyError>) {
    if let Err(error) = result {
        panic!("{error}");
    }
}

#[track_caller]
fn apply_in_place<T: Real>(
    inverse: &ApproxInverse<T>,
    mut rhs: MatMut<'_, T>,
    par: Par,
    stack: &mut MemStack,
) {
    or_panic(inverse.apply_with(&mut rhs, threads(par), stack));
}

/// `rhs` copied into `out` and applied there; with columns, either of other rows than `n` panics as the apply errs, before the copy.
#[track_caller]
fn apply<T: Real + ComplexField>(
    inverse: &ApproxInverse<T>,
    mut out: MatMut<'_, T>,
    rhs: MatRef<'_, T>,
    par: Par,
    stack: &mut MemStack,
) {
    let n = inverse.n();
    if rhs.ncols() > 0 {
        for found in [rhs.nrows(), out.nrows()] {
            if found != n {
                or_panic(Err(ApplyError::Rows { expected: n, found }));
            }
        }
    }
    out.copy_from(rhs);
    apply_in_place(inverse, out, par, stack);
}

// B is real and symmetric: its conjugate, transpose and adjoint all apply as B does.
impl<T: Real + ComplexField> LinOp<T> for ApproxInverse<T> {
    fn apply_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.scratch(rhs_ncols, threads(par))
    }

    fn nrows(&self) -> usize {
        self.n()
    }

    fn ncols(&self) -> usize {
        self.n()
    }

    #[track_caller]
    fn apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, par: Par, stack: &mut MemStack) {
        apply(self, out, rhs, par, stack);
    }

    #[track_caller]
    fn conj_apply(&self, out: MatMut<'_, T>, rhs: MatRef<'_, T>, par: Par, stack: &mut MemStack) {
        apply(self, out, rhs, par, stack);
    }
}

impl<T: Real + ComplexField> BiLinOp<T> for ApproxInverse<T> {
    fn transpose_apply_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.apply_scratch(rhs_ncols, par)
    }

    #[track_caller]
    fn transpose_apply(
        &self,
        out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        par: Par,
        stack: &mut MemStack,
    ) {
        apply(self, out, rhs, par, stack);
    }

    #[track_caller]
    fn adjoint_apply(
        &self,
        out: MatMut<'_, T>,
        rhs: MatRef<'_, T>,
        par: Par,
        stack: &mut MemStack,
    ) {
        apply(self, out, rhs, par, stack);
    }
}

impl<T: Real + ComplexField> Precond<T> for ApproxInverse<T> {
    fn apply_in_place_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.apply_scratch(rhs_ncols, par)
    }

    #[track_caller]
    fn apply_in_place(&self, rhs: MatMut<'_, T>, par: Par, stack: &mut MemStack) {
        apply_in_place(self, rhs, par, stack);
    }

    #[track_caller]
    fn conj_apply_in_place(&self, rhs: MatMut<'_, T>, par: Par, stack: &mut MemStack) {
        apply_in_place(self, rhs, par, stack);
    }
}

impl<T: Real + ComplexField> BiPrecond<T> for ApproxInverse<T> {
    fn transpose_apply_in_place_scratch(&self, rhs_ncols: usize, par: Par) -> StackReq {
        self.apply_scratch(rhs_ncols, par)
    }

    #[track_caller]
    fn transpose_apply_in_place(&self, rhs: MatMut<'_, T>, par: Par, stack: &mut MemStack) {
        apply_in_place(self, rhs, par, stack);
    }

    #[track_caller]
    fn adjoint_apply_in_place(&self, rhs: MatMut<'_, T>, par: Par, stack: &mut MemStack) {
        apply_in_place(self, rhs, par, stack);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_par_is_a_thread_budget() {
        assert_eq!(threads(Par::Seq), Threads::Count(NonZeroUsize::MIN));
        for n in [1, 3, 12] {
            let count = NonZeroUsize::new(n).unwrap();
            assert_eq!(threads(Par::Rayon(count)), Threads::Count(count));
        }
        let pool = NonZeroUsize::new(rayon::current_num_threads()).unwrap();
        assert_eq!(threads(Par::rayon(0)), Threads::Count(pool));
    }
}
