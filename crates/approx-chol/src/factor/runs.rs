//! Sums onto a vertex cut into runs, so an `f32` solve does not drift with a vertex's degree (#654, #687).

use std::mem::replace;
use std::ops::Range;

use crate::{two_sum_into, widen, Batch, Held, Index, MemStack, Real};

/// Where a pass over rows, each adding once to each of its vertices, moves a vertex's running sum to a compensated cell, so none adds more than [`RUN_DRIFT`] allows. Fixed by the rows, so rebuilt rather than read; none in `f64`.
#[derive(Clone, Debug)]
pub(super) struct Runs<I> {
    /// The vertices whose sums move, ascending, each to the cell of its place here.
    summed: Box<[I]>,
    /// In row order.
    ends: Box<[RunEnd<I>]>,
}

/// The running sum of `cell`'s vertex moves there before `row`.
#[derive(Clone, Copy, Debug)]
struct RunEnd<I> {
    row: I,
    cell: I,
    /// The row reads the vertex, whose whole sum comes back.
    read: bool,
}

/// The most additions in one running sum times the scalar's `ε`: more additions than any factor has in `f64`. Runs of up to 2048 still gave PCG `f64`'s iterations beside a hub of 500,000 neighbors.
const RUN_DRIFT: f64 = 128.0 * f32::EPSILON as f64;

/// The most additions in one running sum in `T`.
pub(super) fn longest_run<T: Real>() -> usize {
    (RUN_DRIFT / widen(T::epsilon())) as usize
}

impl<I> Default for Runs<I> {
    fn default() -> Self {
        Self {
            summed: Box::default(),
            ends: Box::default(),
        }
    }
}

impl<I: Copy> Held for Runs<I> {
    fn held(&self) -> usize {
        self.summed.held() + self.ends.held()
    }
}

impl<I: Index> Runs<I> {
    /// The runs of `rows` over `n` vertices in the scalar `T`: each row the vertex it reads, whose run ends there, and those it adds to, `added` all of these in one. The sum of `skip` never moves.
    pub(super) fn of<'a, T: Real>(
        n: usize,
        added: &[I],
        skip: Option<usize>,
        rows: impl ExactSizeIterator<Item = (Option<I>, &'a [I])>,
    ) -> Self {
        let most = longest_run::<T>();
        if rows.len() <= most {
            return Self::default();
        }
        let mut times = vec![I::zero(); n];
        for v in added {
            times[v.index()] = times[v.index()] + I::one();
        }
        let summed: Box<[I]> = (0..n)
            .filter(|&v| times[v].index() > most && Some(v) != skip)
            .map(I::from_index)
            .collect();
        if summed.is_empty() {
            return Self::default();
        }
        // One past each vertex's cell, zero where its sum never moves.
        let mut cells = times;
        cells.fill(I::zero());
        for (cell, v) in summed.iter().enumerate() {
            cells[v.index()] = I::from_index(cell + 1);
        }
        let cell_of = |v: &I| cells[v.index()].index().checked_sub(1);
        let (mut run, mut ends) = (vec![0; summed.len()], vec![]);
        for (row, (read, added)) in rows.enumerate() {
            let mut end = |cell, read| {
                let (row, cell) = (I::from_index(row), I::from_index(cell));
                ends.push(RunEnd { row, cell, read });
            };
            if let Some(cell) = read.as_ref().and_then(cell_of) {
                end(cell, true);
            }
            for cell in added.iter().filter_map(cell_of) {
                if run[cell] == most {
                    end(cell, false);
                    run[cell] = 0;
                }
                run[cell] += 1;
            }
        }
        let ends = ends.into();
        Self { summed, ends }
    }

    /// `pass` over `rows`, stopped where a run ends; a vertex read there gets its whole sum back.
    #[inline(always)]
    pub(super) fn over<T: Real, V: Batch<T>>(
        &self,
        rows: Range<usize>,
        y: &mut [V],
        cells: &mut [[V; 2]],
        mut pass: impl FnMut(Range<usize>, &mut [V]),
    ) {
        let from = (self.ends).partition_point(|end| end.row.index() < rows.start);
        let ends = self.ends[from..]
            .iter()
            .take_while(|end| end.row.index() < rows.end);
        let mut from = rows.start;
        for (to, end) in (ends.map(|end| (end.row.index(), Some(end)))).chain([(rows.end, None)]) {
            pass(replace(&mut from, to)..to, y);
            if let Some(end) = end {
                let left = self.end(end.cell.index(), y, cells);
                if end.read {
                    y[self.summed[end.cell.index()].index()] = left;
                }
            }
        }
    }

    /// The running sum of `cell`'s vertex in `y` added to its cell, and zero again; the whole sum.
    #[inline(always)]
    fn end<T: Real, V: Batch<T>>(&self, cell: usize, y: &mut [V], cells: &mut [[V; 2]]) -> V {
        let [sum, error] = &mut cells[cell];
        two_sum_into(
            sum,
            error,
            replace(&mut y[self.summed[cell].index()], V::zero()),
        );
        sum.add(*error)
    }

    /// Every vertex's whole sum back in `y`, where no row read it.
    #[inline(always)]
    pub(super) fn close<T: Real, V: Batch<T>>(&self, y: &mut [V], cells: &mut [[V; 2]]) {
        for (cell, v) in self.summed.iter().enumerate() {
            y[v.index()] = self.end(cell, y, cells);
        }
    }

    /// Cells [`with_cells`](Self::with_cells) takes: a sum and its error per vertex whose sum moves.
    pub(super) fn scratch_cells(&self) -> usize {
        2 * self.summed.len()
    }

    /// `pass` over `y`, the runs' cells and the rest of `stack`. Each cell opens with its vertex's own `y`: a hub's may be as large as all it adds, and would round every addition of its first run.
    #[inline(always)]
    pub(super) fn with_cells<T: Real, V: Batch<T>>(
        &self,
        y: &mut [V],
        stack: &mut MemStack,
        pass: impl FnOnce(&mut [V], &mut [[V; 2]], &mut MemStack),
    ) {
        // An empty array would still ask the stack for its alignment.
        if self.summed.is_empty() {
            return pass(y, &mut [], stack);
        }
        let mut own = |cell: usize| replace(&mut y[self.summed[cell].index()], V::zero());
        let (mut cells, rest) = stack.make_with(self.summed.len(), |cell| [own(cell), V::zero()]);
        pass(y, &mut cells, rest);
    }
}
