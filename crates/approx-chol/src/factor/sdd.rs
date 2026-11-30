//! The SDD matrix a block's Cholesky factors: `M` itself or its Gremban cover, and the rows that form it.

use super::config::{Config, CoverSurplus, FrustratedRoute};
use super::sign::cancel;
use crate::sgdd::{Balance, FactorTail, Grounding};
use crate::storage::{Rows, UpperAdjacency};
use crate::{narrow, widen, Batch, Index, Real, Threads};

/// An SDD matrix, a signed graph's Laplacian plus a surplus: `M` itself, its off-diagonal nonpositive or of either sign, or `M`'s Gremban cover on two interleaved sheets, each vertex's copies sharing its surplus.
pub(super) struct Sdd<T, I> {
    off_diagonal: UpperAdjacency<T, I>,
    surplus: Grounding<T>,
    layout: Layout,
}

impl<T: Real, I: Index> Sdd<T, I> {
    /// Panics unless nonempty, a cover's sheets holding the same vertices, with one surplus per vertex.
    pub(super) fn new(
        off_diagonal: UpperAdjacency<T, I>,
        surplus: Grounding<T>,
        layout: Layout,
    ) -> Self {
        let (n, shift) = (off_diagonal.n(), layout.copy_shift());
        assert!(n > 0, "M has a vertex");
        assert_eq!(
            n,
            n >> shift << shift,
            "every sheet holds the same vertices"
        );
        assert!(surplus.fits(n >> shift), "one surplus per vertex");
        debug_assert!(
            layout == Layout::Signed || off_diagonal.nonpositive(),
            "a Z-matrix's off-diagonal is nonpositive"
        );
        Self {
            off_diagonal,
            surplus,
            layout,
        }
    }

    /// A block's `M`, its off-diagonal and surplus as they are, as the matrix `route` takes it to.
    pub(super) fn of(
        route: Route,
        off_diagonal: UpperAdjacency<T, I>,
        surplus: Grounding<T>,
    ) -> Self {
        match route.layout() {
            Layout::Cover => {
                // The cover acts as `M` on `[z; −z]`.
                let (n, ground) = (off_diagonal.n(), surplus.surplus().map(<[T]>::to_vec));
                let rows = SddRows::split(route, n, n, Threads::ONE, ground, |mut sums, i| {
                    for (j, &a) in off_diagonal.upper(i) {
                        sums.add(cover_vertex(j, usize::from(crosses(a))), a.abs());
                    }
                });
                rows.close()
            }
            layout => Self::new(off_diagonal, surplus, layout),
        }
    }

    pub(super) fn layout(&self) -> Layout {
        self.layout
    }

    /// Its slots; a ground is the vertex past them.
    pub(super) fn n(&self) -> usize {
        self.off_diagonal.n()
    }

    /// Whether it is singular: a Z-matrix without surplus, as a cover is whose surplus went into its twists.
    pub(super) fn floats(&self) -> bool {
        self.layout != Layout::Signed && !self.surplus.is_grounded()
    }

    /// Slot `i`'s neighbors past it, each edge once over all slots; the ground's edges are not among them.
    pub(super) fn neighbors_past(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        self.off_diagonal.upper(i).map(|(j, _)| j)
    }

    /// Each edge once as `(i, j, −a_ij)`, then each surplus as `(k, n, s_k)`.
    pub(super) fn grounded_edges(&self, mut edge: impl FnMut(I, I, T)) {
        let (n, shift) = (self.n(), self.layout.copy_shift());
        for i in 0..n {
            for (j, &a) in self.off_diagonal.upper(i) {
                edge(I::from_index(i), I::from_index(j), -a);
            }
        }
        for k in 0..n {
            if let Some(s) = self.surplus.edge(k >> shift) {
                edge(I::from_index(k), I::from_index(n), s);
            }
        }
    }

    /// Whether [`grounded_edges`](Self::grounded_edges) gives row `k` an edge to the ground.
    pub(super) fn grounds(&self, k: usize) -> bool {
        self.surplus.edge(k >> self.layout.copy_shift()).is_some()
    }

    /// Its ground, the vertex past the slots, unless it floats: no pivot eliminates it, so `Σs` is never formed (within unchanged, grids +0-8% PCG iterations at 1-10 grounds).
    pub(super) fn ground(&self) -> Option<usize> {
        (!self.floats()).then(|| self.n())
    }

    /// A floating matrix's gauge, the slot no pivot eliminates, where `tail` spans wide, on a cover its first copy; `None` when grounded, and when narrow, as the order's last vertex then pins it.
    pub(super) fn gauge(&self, tail: Option<FactorTail<'_, T>>) -> Option<usize> {
        // Ending at a small |f| left lili's PCG unconverged; forcing always cost +3-5% PCG iterations.
        (tail.filter(|f| self.floats() && f.spans_wide()))
            .map(|f| f.largest() << self.layout.copy_shift())
    }
}

/// The SDD matrix that stands for a block's `M`: itself, like or signed, or its Gremban cover; a dense block stands for itself whatever its [`FrustratedRoute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    Like,
    /// Each copy's surplus an edge to the ground.
    Cover,
    /// Each vertex's surplus its [`twist`], an edge between its copies.
    TwistedCover,
    Signed,
}

impl Route {
    /// For a block of `n` vertices, a bipartite one's kept side, under `config`: itself when balanced or dense, else by its frustrated route, a cover twisting as [`twists`] decides from `M`'s `ground` and `off_diagonal`.
    pub(super) fn of<T: Real>(
        config: &Config,
        balance: Balance,
        n: usize,
        ground: Option<&[T]>,
        off_diagonal: impl FnOnce(f64) -> f64,
    ) -> Self {
        match (balance, config.frustrated) {
            (Balance::Balanced, _) => Self::Like,
            (Balance::Frustrated, FrustratedRoute::Cover(surplus)) if !config.dense(n) => {
                match ground {
                    Some(ground) if twists(surplus, ground, off_diagonal) => Self::TwistedCover,
                    _ => Self::Cover,
                }
            }
            (Balance::Frustrated, _) => Self::Signed,
        }
    }

    pub(super) fn layout(self) -> Layout {
        match self {
            Self::Like => Layout::Like,
            Self::Cover | Self::TwistedCover => Layout::Cover,
            Self::Signed => Layout::Signed,
        }
    }

    /// Each vertex's [`twist`] from its `ground`, where the cover twists.
    fn twists<T: Real>(self, ground: &Option<Vec<T>>) -> Option<&[T]> {
        ground.as_deref().filter(|_| self == Self::TwistedCover)
    }
}

/// What a matrix's rows hold, while they form and once they close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Layout {
    /// `M` with like edges only, a Z-matrix: column `j`, a row per vertex.
    Like,
    /// `M`'s Gremban cover, a Z-matrix on two sheets: column [`cover_vertex`], rows `k⁺` and `k⁻`.
    Cover,
    /// `M` of either sign, a row per vertex: forming, column `2j` sums its like magnitudes and `2j + 1` the unlike, as `k⁺`'s on a cover, which [`close`](SddRows::close) folds into one signed entry.
    Signed,
}

impl Layout {
    /// Columns for `n` vertices: two to each of a cover's or a signed pair's, the copies a cover holds of each.
    pub(super) fn columns(self, n: usize) -> usize {
        match self {
            Self::Like => n,
            Self::Cover | Self::Signed => 2 * n,
        }
    }

    /// Rows for `n` vertices: a cover's two copies of each, else one.
    pub(super) fn rows(self, n: usize) -> usize {
        n << self.copy_shift()
    }

    /// Each vertex's rows as a shift: one bit on a cover, which holds two copies; signed pairs are two columns of one row.
    fn copy_shift(self) -> u32 {
        match self {
            Self::Cover => 1,
            Self::Like | Self::Signed => 0,
        }
    }
}

/// Rows in the [`Layout`] of what they are formed for, over `columns` columns, and each vertex's ground.
pub(super) struct SddRows<T, I> {
    route: Route,
    ground: Option<Vec<T>>,
    columns: usize,
    rows: RowSums<T, I>,
}

/// Rows closed one at a time, each column's addends summed in arrival order and stored as `−w` by column.
struct RowSums<T, I> {
    ptrs: Vec<usize>,
    indices: Vec<I>,
    values: Vec<T>,
}

/// The row a task sums, dense: each column's sum and the columns touched, kept out of the rows it returns: under `All` the exact rows cut hundreds of chunks, each holding one as wide as the rows until joined.
struct DenseRow<T, I> {
    sums: Vec<T>,
    touched: Vec<I>,
}

impl<T: Real, I: Index> DenseRow<T, I> {
    fn new(columns: usize) -> Self {
        Self {
            sums: vec![T::zero(); columns],
            touched: Vec::new(),
        }
    }
}

impl<T: Real, I: Index> RowSums<T, I> {
    fn new() -> Self {
        Self {
            ptrs: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// One row summed in `dense`, and where `ground` twists row `at`, a cover's `k⁺`, its edge to `k⁻` first, where the column sorts.
    fn row(
        &mut self,
        dense: &mut DenseRow<T, I>,
        ground: Option<&[T]>,
        at: usize,
        add: impl FnOnce(ColumnSums<'_, T, I>),
    ) {
        let mut sums = ColumnSums {
            sums: &mut dense.sums,
            touched: &mut dense.touched,
        };
        if let Some(t) = ground.filter(|_| at % 2 == 0).map(|g| twist(g[at / 2])) {
            sums.add(at + 1, t);
        }
        add(sums);
        dense.touched.sort_unstable();
        for &j in &dense.touched {
            let sum = std::mem::replace(&mut dense.sums[j.index()], T::zero());
            // A stored zero couples nothing, and a column pushed twice reads zero the second time.
            if sum != T::zero() {
                self.indices.push(j);
                self.values.push(-sum);
            }
        }
        dense.touched.clear();
        self.ptrs.push(self.indices.len());
    }

    /// Repeats the row just ended, slot `at`'s, on the other sheet, each column's sheet bit flipped, but for its twist, its edge to `at + 1`.
    fn mirror_row(&mut self, at: usize) {
        let (start, end) = (self.ptrs[self.ptrs.len() - 2], self.indices.len());
        let start = start + usize::from(self.indices.get(start) == Some(&I::from_index(at + 1)));
        for i in start..end {
            self.indices.push(self.indices[i] ^ I::one());
            self.values.push(self.values[i]);
        }
        for i in end + 1..self.indices.len() {
            // A pair `2j, 2j + 1` arrives flipped, so only neighbors swap.
            if self.indices[i - 1] > self.indices[i] {
                self.indices.swap(i - 1, i);
                self.values.swap(i - 1, i);
            }
        }
        self.ptrs.push(self.indices.len());
    }

    /// `len` rows more over `columns` columns, `write(rows, dense, i)` closing row `i`'s; split across threads in chunks of at least `min_len` rows in order, each chunk summing alone in its own dense, so the bits match at any count.
    fn extend(
        &mut self,
        columns: usize,
        len: usize,
        min_len: usize,
        threads: Threads,
        write: impl Fn(&mut Self, &mut DenseRow<T, I>, usize) + Sync,
    ) {
        if threads.per_task(len, min_len).is_none() {
            let mut dense = DenseRow::new(columns);
            return (0..len).for_each(|i| write(self, &mut dense, i));
        }
        let parts = threads.map_chunks(0..len, min_len, |_, chunk| {
            let (mut rows, mut dense) = (Self::new(), DenseRow::new(columns));
            chunk.for_each(|i| write(&mut rows, &mut dense, i));
            rows
        });
        let mut parts = parts.into_iter();
        // Into no rows yet, the first part is taken whole; the rest are joined behind one growth.
        if self.ptrs.len() == 1 {
            *self = parts.next().unwrap_or_else(Self::new);
        }
        let rest = parts.as_slice();
        self.ptrs
            .reserve(rest.iter().map(|p| p.ptrs.len() - 1).sum());
        self.indices
            .reserve(rest.iter().map(|p| p.indices.len()).sum());
        self.values
            .reserve(rest.iter().map(|p| p.values.len()).sum());
        for part in parts {
            let offset = self.indices.len();
            self.ptrs.extend(part.ptrs[1..].iter().map(|&p| p + offset));
            self.indices.extend(part.indices);
            self.values.extend(part.values);
        }
    }
}

impl<T: Real, I: Index> SddRows<T, I> {
    /// Rows of `n` vertices for `route`, [`extend`](Self::extend)ed in order, one `ground` per vertex.
    pub(super) fn new(route: Route, n: usize, ground: Option<Vec<T>>) -> Self {
        Self {
            route,
            ground,
            columns: route.layout().columns(n),
            rows: RowSums::new(),
        }
    }

    /// The next `len` rows, row `i` of them written by `row(sums, i)`; split by row across threads, at least `min_len` a task, so each sums alone and the bits match at any count.
    pub(super) fn extend(
        &mut self,
        len: usize,
        min_len: usize,
        threads: Threads,
        row: impl Fn(ColumnSums<'_, T, I>, usize) + Sync,
    ) {
        let twists = self.route.twists(&self.ground);
        let first = self.rows.ptrs.len() - 1;
        self.rows
            .extend(self.columns, len, min_len, threads, |rows, dense, i| {
                rows.row(dense, twists, first + i, |sums| row(sums, i));
            });
    }

    /// Rows of `n` vertices for `route`, one `ground` per vertex, `row` writing vertex `k`'s row once, `k⁺`'s on a cover, which `k⁻` mirrors; split by vertex across threads, at least `min_len` a task, so each sums alone and the bits match at any count.
    pub(super) fn split(
        route: Route,
        n: usize,
        min_len: usize,
        threads: Threads,
        ground: Option<Vec<T>>,
        row: impl Fn(ColumnSums<'_, T, I>, usize) + Sync,
    ) -> Self {
        let layout = route.layout();
        let columns = layout.columns(n);
        // A bool, tested against zero as the balance was: comparing the three-way layout measured a `cmp` more per row.
        let mirrored = layout.copy_shift() != 0;
        let twists = route.twists(&ground);
        let mut rows = RowSums::new();
        rows.extend(columns, n, min_len, threads, |rows, dense, k| {
            rows.row(dense, twists, 2 * k, |sums| row(sums, k));
            if mirrored {
                rows.mirror_row(2 * k);
            }
        });
        Self {
            route,
            ground,
            columns,
            rows,
        }
    }

    /// The matrix the rows hold, each vertex's ground its surplus but where it twisted: an SDDM's `L` on its sheets, or `M` [`fold`]ed from signed pairs.
    pub(super) fn close(self) -> Sdd<T, I> {
        let Self {
            route,
            ground,
            columns,
            rows,
        } = self;
        let ground = ground.unwrap_or_default();
        let (off_diagonal, surplus) = match route.layout() {
            Layout::Signed => fold(rows, ground),
            Layout::Like | Layout::Cover => {
                let rows = Rows::new(rows.ptrs, rows.indices, rows.values, columns);
                (UpperAdjacency::new(rows), Grounding::of(ground))
            }
        };
        let surplus = match route {
            Route::TwistedCover => Grounding::ungrounded(),
            _ => surplus,
        };
        Sdd::new(off_diagonal, surplus, route.layout())
    }
}

/// `M` from its signed pairs' rows: `j`'s `P, N` sum into `N − P`, and the ground, empty where there is none, gains what that sum [`cancel`]s on both rows.
fn fold<T: Real, I: Index>(
    rows: RowSums<T, I>,
    mut surplus: Vec<T>,
) -> (UpperAdjacency<T, I>, Grounding<T>) {
    let RowSums {
        mut ptrs,
        mut indices,
        mut values,
        ..
    } = rows;
    let n = ptrs.len() - 1;
    surplus.resize(n, T::zero());
    // A pair folds into at most one entry, so each row compacts in place behind its reads.
    let (mut written, mut at) = (0, 0);
    for k in 0..n {
        let end = ptrs[k + 1];
        while at < end {
            let j = indices[at].index() / 2;
            let mut sums = [T::zero(); 2];
            while at < end && indices[at].index() / 2 == j {
                sums[indices[at].index() % 2] = -values[at];
                at += 1;
            }
            let [same, opposite] = sums;
            let (entry, gain) = cancel(opposite, -same);
            surplus[k] = surplus[k] + gain;
            surplus[j] = surplus[j] + gain;
            if entry != T::zero() {
                indices[written] = I::from_index(j);
                values[written] = entry;
                written += 1;
            }
        }
        ptrs[k + 1] = written;
    }
    indices.truncate(written);
    values.truncate(written);
    let rows = Rows::new(ptrs, indices, values, n);
    (UpperAdjacency::new(rows), Grounding::of(surplus))
}

/// A [`DenseRow`]'s sums and touched columns, borrowed apart so the sums stay in registers.
pub(super) struct ColumnSums<'a, T, I> {
    sums: &'a mut [T],
    touched: &'a mut Vec<I>,
}

impl<T: Real, I: Index> ColumnSums<'_, T, I> {
    /// No zero test on `w`: it costs the exact rows 6-8%, so ending the row drops what a zero addend leaves.
    pub(super) fn add(&mut self, column: usize, w: T) {
        debug_assert!(
            w >= T::zero(),
            "a column reads zero only before its first nonzero addend"
        );
        if self.sums[column] == T::zero() {
            self.touched.push(I::from_index(column));
        }
        self.sums[column] = self.sums[column] + w;
    }
}

/// [`CoverSurplus::Auto`]'s twist band, in `ε`.
const TWIST_BAND: f64 = 5.0;

/// Whether a cover's copies [`twist`] instead of grounding, as `surplus` says; `Auto` weighs `M`'s `ground` against it plus `off_diagonal(scale)`, `scale · Σ|a_ij|` over both triangles, both `ε`-scaled so neither overflows: a cover doubles both, so `M`'s decide as its own.
fn twists<T: Real>(
    surplus: CoverSurplus,
    ground: &[T],
    off_diagonal: impl FnOnce(f64) -> f64,
) -> bool {
    match surplus {
        CoverSurplus::GroundVertex => false,
        CoverSurplus::SurplusEdges => true,
        CoverSurplus::Auto => {
            let epsilon = widen(T::epsilon());
            let total = crate::lane_sum(ground, epsilon);
            let trace = total + off_diagonal(epsilon);
            total <= TWIST_BAND * epsilon * trace
        }
    }
}

/// The edge `k⁺ — k⁻`, a quarter of both copies' ground `g` each, that acts on `[z; −z]` as the two grounds together do. Zero where the vertex floats, else at least `MIN_POSITIVE`, as a share is.
fn twist<T: Real>(g: T) -> T {
    if g == T::zero() {
        return T::zero();
    }
    let quarter = g * narrow::<T>(0.25);
    (quarter + quarter).max(T::min_positive_value())
}

/// A negative entry joins its ends on one sheet, a positive one across them.
pub(super) fn crosses<T: Real>(c: T) -> bool {
    c > T::zero()
}

/// Vertex `k`'s copy on `sheet` of a cover: sheets interleave, so row `k⁻` mirrors its `k⁺` by flipping each column's low bit.
pub(super) fn cover_vertex(k: usize, sheet: usize) -> usize {
    2 * k + sheet
}

/// Slot `i` of `[x; −x]` interleaved by vertex: the lift a cover solves on.
pub(super) fn lifted<T: Real, V: Batch<T>>(x: &[V], i: usize) -> V {
    match i % 2 {
        0 => x[i / 2],
        _ => x[i / 2].neg(),
    }
}

/// Half the sheets' difference back into `x`, undoing [`lifted`].
pub(super) fn descend<T: Real, V: Batch<T>>(rows: &[V], x: &mut [V]) {
    let two = T::one() + T::one();
    (x.iter_mut().zip(rows.chunks_exact(2))).for_each(|(x, r)| *x = r[0].sub(r[1]).div(two));
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;

    /// Rows written in runs across threads under `route`, `split` rows then the rest after them, as `(ptrs, indices, value bits)`: a twisted cover's rows twist by their place among all the rows.
    fn extended(
        route: Route,
        threads: Threads,
        min_len: usize,
        split: usize,
    ) -> (Vec<usize>, Vec<u32>, Vec<u64>) {
        let n = 250;
        let ground = (0..n).map(|k| 1.0 + (k % 5) as f64 / 4.0).collect();
        let mut rows = SddRows::<f64, u32>::new(route, n, Some(ground));
        let columns = route.layout().columns(n);
        for (first, len) in [(0, split), (split, 2 * n - split)] {
            rows.extend(len, min_len, threads, |mut sums, i| {
                for d in 0..5 {
                    let k = first + i;
                    sums.add((k * 7 + d * 13) % columns, 1.0 + ((k + d) % 7) as f64 / 8.0);
                }
            });
        }
        let RowSums {
            ptrs,
            indices,
            values,
        } = rows.rows;
        (ptrs, indices, values.iter().map(|v| v.to_bits()).collect())
    }

    /// Each run sums in its own dense row and joins in order, and a later call's rows keep their place, so the rows match one call's on one thread bit for bit.
    #[test]
    fn rows_extended_in_runs_match_one_thread() {
        let three = Threads::Count(NonZeroUsize::new(3).unwrap());
        for route in [Route::Cover, Route::TwistedCover] {
            let one = extended(route, Threads::ONE, 1, 0);
            for threads in [Threads::ONE, Threads::All, three] {
                let run = || extended(route, threads, 1, 201);
                let split = inflight::parallel::testing::in_pool(4, run);
                assert_eq!(split, one, "{route:?} at {threads:?}");
            }
        }
    }

    /// A frustrated 9-cycle of `2^1020` plus `extra` on vertex 0: `Σ|a_ij|` overflows `f64`, the band `≈ 2^974.5` does not.
    fn cycle_cover(extra: f64) -> Sdd<f64, u32> {
        let config = Config {
            exact_max_dim: 0,
            frustrated: FrustratedRoute::Cover(CoverSurplus::Auto),
            ..Config::default()
        };
        let n = 9;
        let indices: Vec<u32> = [1, n - 1].into_iter().chain(2..n).collect();
        let ptrs: Vec<usize> = [0]
            .into_iter()
            .chain(2..=n as usize)
            .chain([n as usize])
            .collect();
        let values = vec![2f64.powi(1020); indices.len()];
        let signed = UpperAdjacency::new(Rows::new(ptrs, indices, values, n as usize));
        let surplus = [extra].into_iter().chain([0.0; 8]).collect();
        let grounding = Grounding::of(surplus);
        let off_diagonal = |scale| signed.scaled_abs_total(scale);
        let route = Route::of(
            &config,
            Balance::Frustrated,
            n as usize,
            grounding.surplus(),
            off_diagonal,
        );
        let cover = route.layout() == Layout::Cover;
        assert!(cover, "a frustrated block's cover is an SDDM");
        Sdd::of(route, signed, grounding)
    }

    #[test]
    fn cover_twists_in_band_and_grounds_past_it_where_the_off_diagonal_overflows() {
        assert!(cycle_cover(2f64.powi(970)).floats(), "twists in band");
        assert!(!cycle_cover(2f64.powi(1000)).floats(), "grounds past it");
    }
}
