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
        let mut cells = vec![None; n];
        for (cell, v) in summed.iter().enumerate() {
            cells[v.index()] = Some(cell);
        }
        let (mut run, mut ends) = (vec![0; summed.len()], vec![]);
        for (row, (read, added)) in rows.enumerate() {
            let mut end = |cell| {
                let (row, cell) = (I::from_index(row), I::from_index(cell));
                ends.push(RunEnd { row, cell });
            };
            if let Some(cell) = read.and_then(|v| cells[v.index()]) {
                end(cell);
            }
            for cell in added.iter().filter_map(|v| cells[v.index()]) {
                if run[cell] == most {
                    end(cell);
                    run[cell] = 0;
                }
                run[cell] += 1;
            }
        }
        let ends = ends.into();
        Self { summed, ends }
    }

    /// The vertices whose sums move, ascending: cell `i` is the `i`th's.
    pub(super) fn summed(&self) -> &[I] {
        &self.summed
    }

    /// `rows` cut where a run ends, each part with the cell whose run ends after it; none after the last.
    #[inline(always)]
    pub(super) fn parts(
        &self,
        rows: Range<usize>,
    ) -> impl Iterator<Item = (Range<usize>, Option<usize>)> + '_ {
        let from = self
            .ends
            .partition_point(|end| end.row.index() < rows.start);
        let ends = self.ends[from..].iter();
        let ends = ends.take_while(move |end| end.row.index() < rows.end);
        let mut from = rows.start;
        (ends.map(|end| (end.row.index(), Some(end.cell.index()))))
            .chain([(rows.end, None)])
            .map(move |(to, cell)| (replace(&mut from, to)..to, cell))
    }

    /// The running sum of `cell`'s vertex in `y` added to its cell, and zero again.
    #[inline(always)]
    pub(super) fn end<T: Real, V: Batch<T>>(&self, cell: usize, y: &mut [V], cells: &mut [[V; 2]]) {
        let [sum, error] = &mut cells[cell];
        two_sum_into(
            sum,
            error,
            replace(&mut y[self.summed[cell].index()], V::zero()),
        );
    }

    /// Cells [`with_cells`](Self::with_cells) takes: a sum and its error per vertex whose sum moves.
    pub(super) fn scratch_cells(&self) -> usize {
        2 * self.summed.len()
    }

    /// `pass` over `y` and the runs' cells, each opened by its vertex's own `y`: a hub's may be as large as all it adds, and would round every addition of its first run.
    #[inline(always)]
    pub(super) fn with_cells<T: Real, V: Batch<T>>(
        &self,
        y: &mut [V],
        stack: &mut MemStack,
        pass: impl FnOnce(&mut [V], &mut [[V; 2]]),
    ) {
        // An empty array would still ask the stack for its alignment.
        if self.summed.is_empty() {
            return pass(y, &mut []);
        }
        let mut own = |cell: usize| replace(&mut y[self.summed[cell].index()], V::zero());
        let (mut cells, _) = stack.make_with(self.summed.len(), |cell| [own(cell), V::zero()]);
        pass(y, &mut cells);
    }
}
