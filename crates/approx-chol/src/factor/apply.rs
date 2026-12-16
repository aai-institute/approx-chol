//! How a block of right-hand sides reaches the solve: in inflight's packs, on scratch checked first.

use std::convert::Infallible;

use inflight::pack::{by_packs, scratch_for, MatrixMut, Packing};

use super::spread::Room;
use super::ApproxInverse;
use crate::{MemBuffer, MemStack, Real, Threads};

/// Errors an apply returns, leaving the block as it was.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplyError {
    /// A block whose row count is not the operator's dimension.
    Rows {
        /// The operator's dimension.
        expected: usize,
        /// The block's row count.
        found: usize,
    },
    /// Scratch the apply cannot hold: a stack too small, or a requirement past memory.
    Scratch,
}

impl core::fmt::Display for ApplyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Rows { expected, found } => {
                write!(f, "the block has {found} rows, expected {expected}")
            }
            Self::Scratch => write!(
                f,
                "the apply's scratch does not fit: a stack too small, or past memory"
            ),
        }
    }
}

impl std::error::Error for ApplyError {}

/// How every apply packs its columns. Per column, a pack of eight solved 2.1x faster than one
/// column at a time, and one of seven 7% slower than one of eight at one thread, so a short last
/// pack rides padded to the full width.
pub(super) const PACKING: Packing = Packing::padded();

// Built inline, either error cost within's solves 5–9%.
#[cold]
#[inline(never)]
fn rows_error(found: usize, n: usize) -> ApplyError {
    ApplyError::Rows { expected: n, found }
}

#[cold]
#[inline(never)]
fn scratch_error() -> ApplyError {
    ApplyError::Scratch
}

/// Where an apply's scratch comes from.
pub(super) enum Stack<'a> {
    /// The caller's, which holds what the block's path takes at one thread or the apply errs.
    Holds(&'a mut MemStack),
    /// Allocated for what the block's path takes at the budget.
    Allocate,
}

impl<T: Real> ApproxInverse<T> {
    /// Solves every column of `block` in packs on a stack checked or allocated first, or errs
    /// before it touches the block.
    pub(super) fn apply_on<M: MatrixMut<T> + ?Sized>(
        &self,
        block: &mut M,
        threads: Threads,
        stack: Stack<'_>,
    ) -> Result<(), ApplyError> {
        if block.columns() == 0 {
            return Ok(());
        }
        if block.rows() != self.n() {
            return Err(rows_error(block.rows(), self.n()));
        }
        // An empty system has nothing to solve, and a stack that holds nothing may not be aligned to carve from.
        if self.n() == 0 {
            return Ok(());
        }
        let mut need = |threads| {
            let room = Room::of(self, threads);
            scratch_for(block, PACKING, |width| room.pack(width))
        };
        let mut allocated;
        let stack = match stack {
            Stack::Holds(stack) => {
                let need = need(Threads::ONE);
                // An overflowing requirement's alignment is 0, on which can_hold panics.
                if need.align_bytes() == 0 || !stack.can_hold(need) {
                    return Err(scratch_error());
                }
                stack
            }
            Stack::Allocate => {
                allocated = MemBuffer::try_new(need(threads)).map_err(|_| scratch_error())?;
                MemStack::new(&mut allocated)
            }
        };
        let solved = by_packs(block, PACKING, stack, |pack, stack| {
            match pack.width() {
                1 => self.solve_unchecked(pack.into_flat(), threads, stack),
                width => inflight::with_width!(width, K in [2, 3, 4, 5, 6, 7, 8] => {
                    self.solve_unchecked(pack.into_rows::<K>(), threads, stack)
                }),
            }
            Ok::<(), Infallible>(())
        });
        let Ok(()) = solved;
        Ok(())
    }
}
