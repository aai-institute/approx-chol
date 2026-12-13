//! `A`'s cells summed from `V`'s columns, row by row in column order.

use inflight::parallel::Pieces;
use num_traits::PrimInt;

use crate::input::{Column, FactorWidth2};
use crate::storage::Rows;
use crate::{in_range, narrow, widen, BuildError, Index, Real, Threads};

/// `A`'s strict upper triangle; `pair` sees each nonzero cell's ends.
pub(super) fn upper<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    pair: impl FnMut(usize, usize),
) -> Result<Rows<T, I>, BuildError> {
    let counts = counts::<T, J, I>(v, v.n());
    sum_cells::<T, J, I>(v, &counts, 0, pair)
}

/// The biadjacency `C` from the left part's rows, summed as [`Accumulator::of`] picks.
pub(super) fn cross<T: Real, J: PrimInt + Sync, I: Index>(
    v: FactorWidth2<'_, T, J>,
    n_left: usize,
    threads: Threads,
) -> Result<Rows<T, I>, BuildError> {
    Accumulator::of::<T, I>(n_left, v.n() - n_left, v.n_columns()).cross(v, n_left, threads)
}

/// The fewest columns of `V` a piece of rows takes: below it the rows stay on the calling thread. `benches/complement.rs` on four threads, 4M–40M round-robin, uniform and slope panels: 2¹⁴ and 2¹⁸ were not told apart from it, one round each under load 4–18 (cells within ±30%, none ahead across shapes). On twelve threads, 4M–40M, the same shapes from a warm process against the default run twice: no value outside that A/A spread (0.93–1.08 at 40M), under load 20–56.
const PIECE_MIN_COLUMNS: usize = 1 << 16;

/// Pieces per task, so a long row in one piece doesn't hold up the rest. In the same sweeps, on four and twelve threads, with the merge's runs per task alike, 1, 2 and 8 were not told apart from it either.
const PIECES_PER_TASK: usize = 4;

/// within's cap on the dense table, about 40 MB.
const DENSE_TABLE_MAX_CELLS: usize = 5_000_000;

/// Measured crossover in instructions: the table wins once `V`'s columns reach a tenth of its cells.
const DENSE_TABLE_CELLS_PER_COLUMN: usize = 10;

/// Where `C`'s cells are summed: a dense table over both sides (+54% without it), or per left row, read in place when `V`'s left ends ascend, else through buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Accumulator {
    Table,
    Buckets,
}

impl Accumulator {
    /// The table when columns fill it and it fits within's cap, or past the cap takes no more memory than the buckets.
    fn of<T, I>(n_left: usize, n_right: usize, n_columns: usize) -> Self {
        let cells = n_left.saturating_mul(n_right);
        let filled = n_columns.saturating_mul(DENSE_TABLE_CELLS_PER_COLUMN) >= cells;
        let fits = cells <= DENSE_TABLE_MAX_CELLS
            || Self::table_bytes::<T, I>(n_left, cells, n_columns)
                <= Self::bucket_bytes::<I>(n_left, n_right, n_columns);
        match filled && fits {
            true => Self::Table,
            false => Self::Buckets,
        }
    }

    /// The table and the rows built beside it: an offset per left row, a column and value per summed cell.
    fn table_bytes<T, I>(n_left: usize, cells: usize, n_columns: usize) -> usize {
        let per_cell = size_of::<I>() + size_of::<T>();
        (cells.saturating_mul(size_of::<f64>()))
            .saturating_add(n_left.saturating_mul(size_of::<usize>()))
            .saturating_add(n_columns.min(cells).saturating_mul(per_cell))
    }

    /// Everything the buckets allocate: three offsets per left row, a column and cell per column, a sum and mark per right one.
    fn bucket_bytes<I>(n_left: usize, n_right: usize, n_columns: usize) -> usize {
        let per_left = 3 * size_of::<usize>();
        let per_column = size_of::<I>() + size_of::<f64>();
        let per_right = size_of::<f64>() + size_of::<I>();
        (n_left.saturating_mul(per_left))
            .saturating_add(n_columns.saturating_mul(per_column))
            .saturating_add(n_right.saturating_mul(per_right))
    }

    fn cross<T: Real, J: PrimInt + Sync, I: Index>(
        self,
        v: FactorWidth2<'_, T, J>,
        n_left: usize,
        threads: Threads,
    ) -> Result<Rows<T, I>, BuildError> {
        // `?` per arm: returning the arms' results directly reshuffled the whole build's inlining.
        let a = match self {
            Self::Table => dense_cross(v, n_left)?,
            // Panels come sorted by their left side; reading them in place skips the buckets (−11–33% on within's 1M AKMs).
            Self::Buckets if v.left_ends_ascend() => left_ascending(v, n_left, threads)?,
            Self::Buckets => {
                let counts = counts::<T, J, I>(v, n_left);
                sum_cells::<T, J, I>(v, &counts, n_left, |_, _| {})?
            }
        };
        Ok(a)
    }
}

/// Row `i`'s nonzero sum as `T` stores it; one cast to zero underflowed, so it is out of range too.
#[inline(always)]
fn admit<T: Real>(i: usize, x: f64) -> Result<T, BuildError> {
    T::from(x)
        .filter(|&value| value != T::zero() && in_range(value))
        .ok_or(BuildError::OutOfRange { vertex: i })
}

fn dense_cross<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    n_left: usize,
) -> Result<Rows<T, I>, BuildError> {
    let n_right = v.n() - n_left;
    let mut table = vec![0.0_f64; n_left * n_right];
    v.for_each_column::<I>(
        #[inline(always)]
        |column: Column<T, I>| {
            table[column.a.index() * n_right + column.b.index() - n_left] += column.cell();
        },
    );
    let mut ptrs = Vec::with_capacity(n_left + 1);
    ptrs.push(0);
    let (mut indices, mut cells) = (Vec::new(), Vec::new());
    for i in 0..n_left {
        let row = &table[i * n_right..][..n_right];
        for (j, &x) in row.iter().enumerate().filter(|&(_, &x)| x != 0.0) {
            indices.push(I::from_index(j));
            cells.push(admit::<T>(i, x)?);
        }
        ptrs.push(indices.len());
    }
    // Freed before the shrinks reallocate; unshrunk, the factor kept the pushes' slack (+22% on a 5M AKM).
    drop(table);
    indices.shrink_to_fit();
    cells.shrink_to_fit();
    Ok(Rows::new(ptrs, indices, cells, n_right))
}

/// Each row's cell count, a column's row its lower end.
fn counts<T: Real, J: PrimInt, I: Index>(v: FactorWidth2<'_, T, J>, n_rows: usize) -> Vec<usize> {
    let mut counts = vec![0; n_rows];
    v.for_each_column::<I>(
        #[inline(always)]
        |column: Column<T, I>| {
            counts[column.a.min(column.b).index()] += 1;
        },
    );
    counts
}

/// Cells bucketed at their lower end in column order, so each sums as a dense table would; `pair` sees each nonzero cell's ends.
fn sum_cells<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    counts: &[usize],
    first_column: usize,
    mut pair: impl FnMut(usize, usize),
) -> Result<Rows<T, I>, BuildError> {
    let starts: Vec<usize> = std::iter::once(0)
        .chain(counts.iter().scan(0, |end, &count| {
            *end += count;
            Some(*end)
        }))
        .collect();
    let entries = starts[counts.len()];
    let mut cursor = starts[..counts.len()].to_vec();
    let (mut columns, mut cells) = (vec![I::zero(); entries], vec![0.0; entries]);
    v.for_each_column::<I>(
        #[inline(always)]
        |column| {
            let (lo, hi) = (column.a.min(column.b), column.a.max(column.b));
            let slot = &mut cursor[lo.index()];
            columns[*slot] = hi - I::from_index(first_column);
            cells[*slot] = column.cell();
            *slot += 1;
        },
    );
    drop(cursor);
    let n_cols = v.n() - first_column;
    let mut sums = vec![0.0_f64; n_cols];
    let mut touched: Vec<I> = Vec::new();
    let mut ptrs = Vec::with_capacity(starts.len());
    ptrs.push(0);
    let mut out = 0;
    for (i, span) in starts.windows(2).enumerate() {
        for p in span[0]..span[1] {
            let j = columns[p];
            // A cell cancelling to zero mid-row is pushed again; the dedup absorbs it.
            if sums[j.index()] == 0.0 {
                touched.push(j);
            }
            sums[j.index()] += cells[p];
        }
        touched.sort_unstable();
        touched.dedup();
        // Written in place: a row's sums never outnumber its own bucket, already read.
        for &j in &touched {
            let cell = std::mem::take(&mut sums[j.index()]);
            if cell != 0.0 {
                pair(i, first_column + j.index());
                columns[out] = j;
                cells[out] = widen(admit::<T>(i, cell)?);
                out += 1;
            }
        }
        touched.clear();
        ptrs.push(out);
    }
    // Freed before the shrinks reallocate, as they set the reduction's peak.
    drop((starts, sums));
    columns.truncate(out);
    columns.shrink_to_fit();
    cells.truncate(out);
    cells.shrink_to_fit();
    let values = cells.into_iter().map(narrow).collect();
    Ok(Rows::new(ptrs, columns, values, n_cols))
}

/// `C`'s rows read in place, `V`'s left ends ascending: each row's columns are a run, summed in column order as the buckets would hold them. Whole rows go a piece a task, each piece written from its first column's slot, then closed up in order, so the rows match one pass's under any budget.
fn left_ascending<T: Real, J: PrimInt + Sync, I: Index>(
    v: FactorWidth2<'_, T, J>,
    n_left: usize,
    threads: Threads,
) -> Result<Rows<T, I>, BuildError> {
    in_pieces(
        v,
        n_left,
        &row_pieces(&v, n_left, PIECE_MIN_COLUMNS, threads),
        threads,
    )
}

/// [`left_ascending`]'s rows, piece `p` reading columns `starts[p]..starts[p + 1]` and closing rows `firsts[p]..firsts[p + 1]`.
fn in_pieces<T: Real, J: PrimInt + Sync, I: Index>(
    v: FactorWidth2<'_, T, J>,
    n_left: usize,
    (starts, firsts): &(Vec<usize>, Vec<usize>),
    threads: Threads,
) -> Result<Rows<T, I>, BuildError> {
    // A row never sums more cells than it has columns, so each piece fits its own columns' slots.
    let mut columns = vec![I::zero(); v.n_columns()];
    let mut values = vec![T::zero(); v.n_columns()];
    // Each row's count first, then its end.
    let mut ptrs = vec![0; n_left + 1];
    let mut done = vec![Ok(()); starts.len() - 1];
    let input = (
        Pieces::new(&mut columns[..], starts),
        Pieces::new(&mut values[..], starts),
        Pieces::new(&mut ptrs[1..], firsts),
        &mut done[..],
    );
    threads.for_each_item(input, |p, (columns, values, counts, done)| {
        let v = v.part(starts[p]..starts[p + 1]);
        *done = sum_rows(v, firsts[p], n_left, columns, values, counts);
    });
    // The first row out of range in row order stands, as one pass meets it.
    done.into_iter().collect::<Result<(), _>>()?;
    let mut end = 0;
    for (p, &from) in starts[..starts.len() - 1].iter().enumerate() {
        let len: usize = ptrs[firsts[p] + 1..=firsts[p + 1]].iter().sum();
        // The first piece already sits where it starts.
        if from != end {
            columns.copy_within(from..from + len, end);
            values.copy_within(from..from + len, end);
        }
        end += len;
    }
    for i in 0..n_left {
        ptrs[i + 1] += ptrs[i];
    }
    columns.truncate(end);
    columns.shrink_to_fit();
    values.truncate(end);
    values.shrink_to_fit();
    Ok(Rows::new(ptrs, columns, values, v.n() - n_left))
}

/// `V`'s columns cut into pieces of whole rows, [`PIECES_PER_TASK`] a task but at least `min_columns` each: each piece's first column, then the first row it closes, each list ending past the last. One piece where one task takes them all.
fn row_pieces<T: Real, J: PrimInt>(
    v: &FactorWidth2<'_, T, J>,
    n_left: usize,
    min_columns: usize,
    threads: Threads,
) -> (Vec<usize>, Vec<usize>) {
    let n = v.n_columns();
    let per = min_columns.max(n / (PIECES_PER_TASK * threads.tasks()));
    let (mut starts, mut firsts) = (vec![0], vec![0]);
    if threads.per_task(n, per).is_some() {
        let mut k = per;
        while k < n {
            // A row's columns never part: the cut moves on to the next row's first.
            while k < n && v.left_end(k) == v.left_end(k - 1) {
                k += 1;
            }
            if k < n {
                starts.push(k);
                firsts.push(v.left_end(k));
            }
            k += per;
        }
    }
    starts.push(n);
    firsts.push(n_left);
    (starts, firsts)
}

/// Rows from `first_row` on, one per count, summed from `v`'s columns in column order: their cells to `columns` and `values` from the front, each row's count to `counts`; the first row out of range.
fn sum_rows<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    first_row: usize,
    n_left: usize,
    columns: &mut [I],
    values: &mut [T],
    counts: &mut [usize],
) -> Result<(), BuildError> {
    let mut row = OpenRow::new(v.n() - n_left);
    let (n_rows, mut open, mut out) = (counts.len(), 0, 0);
    let mut done = Ok(());
    let mut close = |row: &mut OpenRow<I>, open: &mut usize| {
        // The first failed drain stands: a later row would overwrite it.
        if done.is_ok() {
            let (i, before) = (first_row + *open, out);
            done = row.drain(|j, cell| {
                (columns[out], values[out]) = (j, admit::<T>(i, cell)?);
                out += 1;
                Ok(())
            });
            counts[*open] = out - before;
        }
        *open += 1;
    };
    v.for_each_column::<I>(
        #[inline(always)]
        |column: Column<T, I>| {
            while first_row + open < column.a.index() {
                close(&mut row, &mut open);
            }
            row.add(column.b - I::from_index(n_left), column.cell());
        },
    );
    while open < n_rows {
        close(&mut row, &mut open);
    }
    done
}

/// One row's cells summed in column order, each column's first cell marking it touched.
struct OpenRow<I> {
    /// One slot past the columns, where the empty run stores its zero.
    sums: Vec<f64>,
    touched: Vec<I>,
    /// The column of the current run of cells and its sum so far, held out of `sums`.
    run: usize,
    sum: f64,
}

impl<I: Index> OpenRow<I> {
    fn new(n_cols: usize) -> Self {
        Self {
            sums: vec![0.0; n_cols + 1],
            touched: Vec::new(),
            run: n_cols,
            sum: 0.0,
        }
    }

    #[inline(always)]
    fn add(&mut self, j: I, cell: f64) {
        // A run sums in a register: through `sums`, each cell waited on the last one's store.
        if j.index() != self.run {
            self.sums[self.run] = self.sum;
            self.run = j.index();
            self.sum = self.sums[self.run];
            // A column met again after cancelling to zero is pushed again; the dedup absorbs it.
            if self.sum == 0.0 {
                self.touched.push(j);
            }
        }
        self.sum += cell;
    }

    /// Each nonzero sum by ascending column to `emit`, the row left empty.
    #[inline(always)]
    fn drain(
        &mut self,
        mut emit: impl FnMut(I, f64) -> Result<(), BuildError>,
    ) -> Result<(), BuildError> {
        self.sums[self.run] = self.sum;
        (self.run, self.sum) = (self.sums.len() - 1, 0.0);
        self.touched.sort_unstable();
        self.touched.dedup();
        for &j in &self.touched {
            let cell = std::mem::take(&mut self.sums[j.index()]);
            if cell != 0.0 {
                emit(j, cell)?;
            }
        }
        self.touched.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{BipartiteFactorWidth2, FactorWidth1};

    /// Rows (or error) from the table and the buckets.
    fn table_and_buckets<T: Real>(v: FactorWidth2<'_, T, u32>, n_left: usize) -> [Summed; 2] {
        [Accumulator::Table, Accumulator::Buckets].map(|accumulator| {
            let rows = accumulator.cross::<T, u32, u32>(v, n_left, Threads::ONE);
            rows.map(|rows| format!("{rows:?}"))
        })
    }
    type Summed = Result<String, BuildError>;

    fn filling(cells: usize) -> usize {
        cells.div_ceil(DENSE_TABLE_CELLS_PER_COLUMN)
    }

    #[test]
    fn below_the_cap_the_table_needs_only_fill() {
        let (n_left, n_right) = (20, 10);
        let n_columns = filling(n_left * n_right);
        let of = |n_columns| Accumulator::of::<f64, u32>(n_left, n_right, n_columns);
        assert_eq!(of(n_columns), Accumulator::Table);
        assert_eq!(of(n_columns - 1), Accumulator::Buckets);
    }

    #[test]
    fn past_the_cap_the_table_also_needs_less_memory_than_the_buckets() {
        let (n_left, n_right) = (2000, DENSE_TABLE_MAX_CELLS / 2000);
        let of = |n_right| Accumulator::of::<f64, u32>(n_left, n_right, filling(n_left * n_right));
        assert_eq!(of(n_right), Accumulator::Table);
        assert_eq!(of(n_right + 1), Accumulator::Buckets);
        // 9M cells under 14M repeated columns: 12-byte buckets stay below the table and its rows, 16-byte ones do not.
        assert_eq!(
            Accumulator::of::<f64, u32>(3000, 3000, 14_000_000),
            Accumulator::Buckets
        );
        assert_eq!(
            Accumulator::of::<f64, u64>(3000, 3000, 14_000_000),
            Accumulator::Table
        );
        // One right vertex: the table and its rows take 16 bytes per left row, the buckets' offsets alone 24.
        let n_left = DENSE_TABLE_MAX_CELLS + 1;
        assert_eq!(
            Accumulator::of::<f64, u32>(n_left, 1, filling(n_left)),
            Accumulator::Table
        );
        // Six right vertices, four columns a row: 48 MB of table, but 104 MB with its rows against 72 MB of buckets.
        assert_eq!(
            Accumulator::of::<f64, u32>(1_000_000, 6, 4_000_000),
            Accumulator::Buckets
        );
    }

    #[test]
    fn table_and_buckets_sum_valued_and_incidence_sides_alike() {
        // The last cell steps back to row 0, so the buckets don't read the rows in place.
        let left = [0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 0];
        let right = [0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 0, 1];
        let x = [
            1.0, 2.0, 1.5, 1.0, 0.5, 1.25, 2.0, 2.0, 1.0, 3.0, 1.0, 0.75, 1.0, 2.5, 1.0,
        ];
        let y = [
            -1.0, 0.25, -2.0, 1.5, -1.5, 1.0, 0.75, -0.75, -1.0, 1.0, -0.5, 2.0, 1.0, -1.0, 0.25,
        ];
        let s = [
            1.0, 2.0, 0.5, 1.0, 1.0, 0.0, 1.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        ];
        let n_left = 20;
        let valued = BipartiteFactorWidth2::new(
            FactorWidth1::valued(n_left, &left, &x).unwrap(),
            FactorWidth1::valued(10, &right, &y).unwrap(),
        );
        let incidence = BipartiteFactorWidth2::scaled(
            FactorWidth1::new(n_left, &left).unwrap(),
            FactorWidth1::new(10, &right).unwrap(),
            &s,
        );
        for gram in [valued.unwrap(), incidence.unwrap()] {
            assert!(!gram.lower().left_ends_ascend());
            let [table, buckets] = table_and_buckets(gram.lower(), n_left);
            assert_eq!(table, buckets);
        }
    }

    /// Ascending left ends, a row cancelling to zero and rows with no cell: read in place, the rows match the table's.
    #[test]
    fn ascending_rows_read_in_place_sum_as_the_table() {
        let left = [0, 0, 0, 2, 2, 2, 5, 5, 6, 6, 9];
        let right = [3, 1, 3, 0, 0, 2, 4, 1, 4, 4, 0];
        let x = [1.0, 2.0, -1.0, 1.0, 0.5, 1.25, 2.0, 2.0, 1.0, 3.0, 1.0];
        let y = [1.0, 0.25, 1.0, 1.5, -1.5, 1.0, 0.75, -0.75, -1.0, 1.0, -0.5];
        let n_left = 12;
        let gram = BipartiteFactorWidth2::new(
            FactorWidth1::valued(n_left, &left, &x).unwrap(),
            FactorWidth1::valued(5, &right, &y).unwrap(),
        )
        .unwrap()
        .lower();
        assert!(gram.left_ends_ascend());
        let [table, in_place] = table_and_buckets(gram, n_left);
        assert_eq!(table, in_place);
    }

    /// Row 0 overflows `f32` at its second column: read in place, the error is the table's, not a later row's.
    #[test]
    fn an_overflowing_row_stops_in_place_as_in_the_table() {
        let left = [0, 0, 0, 1, 2];
        let right = [0, 1, 3, 3, 2];
        let x = [1.0, 1e30, 1.0, 1.0, 1.0];
        let y = [1.0, 1e10, 1.0, 1.0, 1.0];
        let n_left = 4;
        let gram = BipartiteFactorWidth2::new(
            FactorWidth1::<f32>::valued(n_left, &left, &x).unwrap(),
            FactorWidth1::valued(4, &right, &y).unwrap(),
        )
        .unwrap()
        .lower();
        assert!(gram.left_ends_ascend());
        let [table, in_place] = table_and_buckets(gram, n_left);
        assert_eq!(in_place, Err(BuildError::OutOfRange { vertex: 0 }));
        assert_eq!(table, in_place);
    }

    /// Eleven cells: pushes doubling past them leave slack the factor would keep.
    #[test]
    fn a_dense_cross_table_keeps_no_slack() {
        let left: Vec<u32> = (0..11).map(|k| k % 4).collect();
        let right: Vec<u32> = (0..11).collect();
        let x = [1.0; 11];
        let gram = BipartiteFactorWidth2::new(
            FactorWidth1::valued(4, &left, &x).unwrap(),
            FactorWidth1::valued(11, &right, &x).unwrap(),
        )
        .unwrap();
        let rows = Accumulator::Table
            .cross::<f64, u32, u32>(gram.lower(), 4, Threads::ONE)
            .unwrap();
        assert!(rows.holds_no_slack());
    }

    /// `C`'s rows read in place in pieces of `per` columns, or in one pass.
    fn in_place<T: Real>(v: FactorWidth2<'_, T, u32>, n_left: usize, per: Option<usize>) -> Summed {
        let rows = match per {
            Some(per) => in_pieces(
                v,
                n_left,
                &row_pieces(&v, n_left, per, Threads::All),
                Threads::All,
            ),
            None => left_ascending::<T, u32, u32>(v, n_left, Threads::ONE),
        };
        rows.map(|rows| format!("{rows:?}"))
    }

    /// Cut inside long rows and beside rows with no column, valid or overflowing `f32` in a later piece: the rows, or the first row out of range, match one pass's.
    #[test]
    fn rows_read_in_pieces_sum_as_one_pass() {
        let left = [0, 0, 0, 1, 1, 3, 3, 3, 3, 4, 7, 7, 8, 8, 8];
        let right = [2, 0, 2, 1, 1, 0, 3, 3, 0, 4, 1, 2, 4, 0, 4];
        let x = [
            1.0, 2.0, -1.0, 1.0, 0.5, 1.25, 2.0, 2.0, 1.0, 3.0, 1.0, 0.75, 1.0, 2.5, 1.0,
        ];
        let mut y = [
            1.0, 0.25, 1.0, 1.5, -1.5, 1.0, 0.75, -0.75, -1.0, 1.0, -0.5, 2.0, 1.0, -1.0, 0.25,
        ];
        let n_left = 10;
        inflight::parallel::testing::in_pool(4, || {
            let gram = BipartiteFactorWidth2::new(
                FactorWidth1::valued(n_left, &left, &x).unwrap(),
                FactorWidth1::valued(5, &right, &y).unwrap(),
            )
            .unwrap()
            .lower();
            for per in 1..=4 {
                assert!(row_pieces(&gram, n_left, per, Threads::All).0.len() > 2);
                assert_eq!(
                    in_place(gram, n_left, Some(per)),
                    in_place(gram, n_left, None)
                );
            }
        });
        // Row 7's first cell overflows `f32`, past rows 0–4's pieces, and row 8's after it.
        let mut x32 = x.map(|x| x as f32);
        (x32[10], y[10], x32[12], y[12]) = (1e30, 1e10, 1e30, 1e10);
        let y32 = y.map(|y| y as f32);
        inflight::parallel::testing::in_pool(4, || {
            let gram = BipartiteFactorWidth2::new(
                FactorWidth1::valued(n_left, &left, &x32).unwrap(),
                FactorWidth1::valued(5, &right, &y32).unwrap(),
            )
            .unwrap()
            .lower();
            for per in 1..=4 {
                let pieces = in_place(gram, n_left, Some(per));
                assert_eq!(pieces, Err(BuildError::OutOfRange { vertex: 7 }));
                assert_eq!(pieces, in_place(gram, n_left, None));
            }
        });
    }
}
