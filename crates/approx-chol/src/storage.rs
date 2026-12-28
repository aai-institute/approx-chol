//! Sparse storage shapes every stage reads.

use crate::{narrow, widen, Held, Index, Real, Sum2, Threads};

/// Compressed sparse rows.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(remote = "Self")
)]
#[derive(Clone, Debug)]
pub(crate) struct Rows<T, I> {
    /// Per row, so `usize` costs nothing per entry: an exact complement can pass `I::MAX` entries.
    ptrs: Vec<usize>,
    indices: Vec<I>,
    values: Vec<T>,
    n_cols: usize,
}

impl<T: Copy, I: Copy> Held for Rows<T, I> {
    fn held(&self) -> usize {
        self.ptrs.held() + self.indices.held() + self.values.held()
    }
}

impl<T: Real, I: Index> Rows<T, I> {
    #[cfg(test)]
    pub(crate) fn holds_no_slack(&self) -> bool {
        self.indices.capacity() == self.indices.len() && self.values.capacity() == self.values.len()
    }

    /// Panics unless `ptrs` ascends from `0` and each row's columns strictly ascend below `n_cols`.
    pub(crate) fn new(ptrs: Vec<usize>, indices: Vec<I>, values: Vec<T>, n_cols: usize) -> Self {
        assert_eq!(ptrs.first(), Some(&0), "rows start at the first entry");
        assert_eq!(
            ptrs.last(),
            Some(&indices.len()),
            "rows end at the last entry"
        );
        assert_eq!(indices.len(), values.len(), "one value per entry");
        let rows = Self {
            ptrs,
            indices,
            values,
            n_cols,
        };
        debug_assert!(
            rows.shaped(),
            "pointers and columns ascend, columns below n_cols"
        );
        rows
    }

    /// Pointers span `indices` and ascend; each row's columns strictly ascend below `n_cols`.
    fn shaped(&self) -> bool {
        let nnz = self.indices.len();
        let bounded = self.ptrs.first() == Some(&0) && self.ptrs.last() == Some(&nnz);
        // Every pointer ascends before any row is sliced: a middle one past `nnz` would panic.
        bounded
            && self.ptrs.windows(2).all(|span| span[0] <= span[1])
            && self.ptrs.windows(2).all(|span| {
                let row = &self.indices[span[0]..span[1]];
                row.windows(2).all(|j| j[0] < j[1])
                    && row.last().is_none_or(|&j| j.index() < self.n_cols)
            })
    }

    pub(crate) fn n_rows(&self) -> usize {
        self.ptrs.len() - 1
    }

    pub(crate) fn n_cols(&self) -> usize {
        self.n_cols
    }

    pub(crate) fn nnz(&self) -> usize {
        self.indices.len()
    }

    pub(crate) fn row_len(&self, i: usize) -> usize {
        self.ptrs[i + 1] - self.ptrs[i]
    }

    // Outlined, every short row pays a call: solves through degree-2 eliminations cost 18% more.
    #[inline(always)]
    pub(crate) fn row(&self, i: usize) -> impl Iterator<Item = (usize, &T)> {
        let span = self.ptrs[i]..self.ptrs[i + 1];
        (self.indices[span.clone()].iter().map(|&j| j.index())).zip(&self.values[span])
    }

    /// Row `i`'s entries from its `first` on, at most `len`.
    pub(crate) fn row_part(
        &self,
        i: usize,
        first: usize,
        len: usize,
    ) -> impl Iterator<Item = (usize, &T)> {
        let end = self.ptrs[i + 1];
        let span = (self.ptrs[i] + first).min(end)..(self.ptrs[i] + first + len).min(end);
        (self.indices[span.clone()].iter().map(|&j| j.index())).zip(&self.values[span])
    }

    /// The entry at `(i, j)`, if stored.
    fn entry(&self, i: usize, j: usize) -> Option<T> {
        let start = self.ptrs[i];
        let row = &self.indices[start..self.ptrs[i + 1]];
        (row.binary_search(&I::from_index(j)).ok()).map(|at| self.values[start + at])
    }

    fn row_values(&self, i: usize) -> &[T] {
        &self.values[self.ptrs[i]..self.ptrs[i + 1]]
    }

    /// `out = |X| x`.
    pub(crate) fn abs_times(&self, x: &[f64], out: &mut [f64]) {
        for (i, out) in out.iter_mut().enumerate() {
            *out = self.row(i).map(|(j, &a)| widen(a.abs()) * x[j]).sum();
        }
    }

    /// `out = |X|ᵀ x`.
    pub(crate) fn abs_transpose_times(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (i, &x) in x.iter().enumerate() {
            self.row(i).for_each(|(j, &a)| out[j] += widen(a.abs()) * x);
        }
    }

    /// `out = |X|ᵀ diag(s)² |X| x` in one pass, each row read twice while cached.
    pub(crate) fn abs_gram_times(&self, s: &[f64], x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (span, &s) in self.ptrs.windows(2).zip(s) {
            let row = (self.indices[span[0]..span[1]].iter()).zip(&self.values[span[0]..span[1]]);
            let sum: f64 = row
                .clone()
                .map(|(&j, &a)| widen(a.abs()) * x[j.index()])
                .sum();
            let sum = s * s * sum;
            row.for_each(|(&j, &a)| out[j.index()] += widen(a.abs()) * sum);
        }
    }

    /// Row `i` times `by[i]`.
    pub(crate) fn scale_rows(&mut self, by: &[T]) {
        for (span, &s) in self.ptrs.windows(2).zip(by) {
            self.values[span[0]..span[1]]
                .iter_mut()
                .for_each(|v| *v = *v * s);
        }
    }

    /// The rows `rows` in turn, each column `j` as `column(j)`, of `n_cols`.
    pub(crate) fn select(&self, rows: &[I], n_cols: usize, column: impl Fn(usize) -> I) -> Self {
        let mut ptrs = Vec::with_capacity(rows.len() + 1);
        ptrs.push(0);
        let entries = rows.iter().map(|i| self.row_len(i.index())).sum();
        let (mut indices, mut values) = (Vec::with_capacity(entries), Vec::with_capacity(entries));
        for i in rows {
            for (j, &x) in self.row(i.index()) {
                indices.push(column(j));
                values.push(x);
            }
            ptrs.push(indices.len());
        }
        Self::new(ptrs, indices, values, n_cols)
    }

    pub(crate) fn transpose(&self) -> Self {
        let mut ptrs = vec![0; self.n_cols + 1];
        for &j in &self.indices {
            ptrs[j.index() + 1] += 1;
        }
        for j in 0..self.n_cols {
            ptrs[j + 1] += ptrs[j];
        }
        let mut next = ptrs[..self.n_cols].to_vec();
        let mut indices = vec![I::zero(); self.indices.len()];
        let mut values = vec![T::zero(); self.values.len()];
        for i in 0..self.n_rows() {
            for (j, &x) in self.row(i) {
                indices[next[j]] = I::from_index(i);
                values[next[j]] = x;
                next[j] += 1;
            }
        }
        Self {
            ptrs,
            indices,
            values,
            n_cols: self.n_rows(),
        }
    }

    /// `Σ|x|` in `f64`, row `i`'s at `i`, column `j`'s at `offset + j`: a row lands whole, after any column sharing its slot.
    pub(crate) fn abs_sums(&self, offset: usize) -> Vec<f64> {
        let mut sums = vec![0.0; offset + self.n_cols];
        for i in 0..self.n_rows() {
            tally_abs(&mut sums, i, self.row(i).map(|(j, &x)| (offset + j, x)));
        }
        sums
    }

    fn nonpositive(&self) -> bool {
        self.values.iter().all(|&x| x <= T::zero())
    }

    pub(crate) fn positive(&self) -> bool {
        self.values.iter().all(|&x| x > T::zero())
    }

    /// `x_ij ← r_i x_ij c_j` for signs `r`, `c`: exact, so never out of range.
    fn signed(self, r: &[T], c: &[T]) -> Self {
        (self.scaled_seeing(r, c, |_, _, _| {})).expect("a sign moves no magnitude")
    }

    /// Scaled by `r` on rows and `c` on columns, with the new [`abs_sums`](Self::abs_sums) from the same pass.
    fn scaled_abs_sums(self, r: &[T], c: &[T], offset: usize) -> Result<(Self, Vec<f64>), usize> {
        let mut sums = vec![0.0; offset + self.n_cols];
        let mut row = (0, 0.0);
        let scaled = self.scaled_seeing(r, c, |i, j, x| {
            let x = widen(x.abs());
            if i != row.0 {
                sums[row.0] += row.1;
                row = (i, 0.0);
            }
            row.1 += x;
            sums[offset + j] += x;
        })?;
        sums[row.0] += row.1;
        Ok((scaled, sums))
    }

    #[inline(always)]
    fn scaled_seeing(
        mut self,
        r: &[T],
        c: &[T],
        mut seen: impl FnMut(usize, usize, T),
    ) -> Result<Self, usize> {
        for (i, span) in self.ptrs.windows(2).enumerate() {
            for p in span[0]..span[1] {
                let j = self.indices[p].index();
                let x = r[i] * self.values[p] * c[j];
                if x == T::zero() || !crate::in_range(x) {
                    return Err(i);
                }
                self.values[p] = x;
                seen(i, j, x);
            }
        }
        Ok(self)
    }
}

/// A symmetric off-diagonal's strict upper triangle by rows: each edge once.
#[derive(Clone, Debug)]
pub(crate) struct UpperAdjacency<T, I> {
    rows: Rows<T, I>,
}

impl<T: Real, I: Index> UpperAdjacency<T, I> {
    /// Panics unless square, every column above its row, and no stored zero.
    pub(crate) fn new(rows: Rows<T, I>) -> Self {
        assert_eq!(rows.n_rows(), rows.n_cols, "square");
        debug_assert!(
            (0..rows.n_rows()).all(|i| rows.row(i).all(|(j, _)| j > i)),
            "every column above its row"
        );
        debug_assert!(!rows.values.contains(&T::zero()), "no stored zero");
        Self { rows }
    }

    pub(crate) fn n(&self) -> usize {
        self.rows.n_rows()
    }

    /// Each vertex's `Σ_j |a_ij|` over both triangles, as [`Rows::abs_sums`] orders it.
    pub(crate) fn abs_sums(&self) -> Vec<f64> {
        self.rows.abs_sums(0)
    }

    pub(crate) fn nonpositive(&self) -> bool {
        self.rows.nonpositive()
    }

    /// The principal block on `vertices`, its columns remapped through `position`.
    pub(crate) fn principal(&self, vertices: &[I], position: &[I]) -> Self {
        let rows = &self.rows;
        Self::new(rows.select(vertices, vertices.len(), |j| position[j]))
    }

    /// `scale · Σ_ij |a_ij|` over both triangles, as a [`crate::lane_sum`].
    pub(crate) fn scaled_abs_total(&self, scale: f64) -> f64 {
        2.0 * crate::lane_sum(&self.rows.values, scale)
    }

    /// Row `i`'s neighbors above it.
    pub(crate) fn upper(&self, i: usize) -> impl Iterator<Item = (usize, &T)> {
        self.rows.row(i)
    }

    pub(crate) fn nnz(&self) -> usize {
        self.rows.nnz()
    }

    /// The strict lower triangle by rows, each row's columns ascending: the stored one transposed.
    pub(crate) fn lower(&self) -> Rows<T, I> {
        self.rows.transpose()
    }

    /// [`OffDiagonal::abs_times`] gathered by row, at least `grain` rows a task under `threads`, `lower` from [`lower`](Self::lower): each row sums its lower entries, then its upper ones, each from `0` in the scatter's order, so the bits match.
    pub(crate) fn abs_gathered(
        &self,
        lower: &Rows<T, I>,
        (threads, grain): (Threads, usize),
        x: &[f64],
        out: &mut [f64],
    ) {
        let sum = |rows: &Rows<T, I>, i: usize| {
            (rows.row(i)).fold(0.0, |sum, (j, &a)| sum + widen(a.abs()) * x[j])
        };
        threads.for_each_chunk(out, grain, |start, out| {
            (start..)
                .zip(out)
                .for_each(|(i, out)| *out = sum(lower, i) + sum(&self.rows, i));
        });
    }
}

/// A block's off-diagonal by shape: `A_c`'s signed one, or `M`'s once congruent.
#[derive(Clone, Debug)]
pub(crate) enum OffDiagonal<T, I> {
    General(UpperAdjacency<T, I>),
    /// `C` of `[D_e C; Cᵀ D_k]`, both sides nonempty, the eliminated side as its rows.
    Bipartite(Rows<T, I>),
}

impl<T: Real, I: Index> OffDiagonal<T, I> {
    pub(crate) fn n(&self) -> usize {
        match self {
            Self::General(adjacency) => adjacency.n(),
            Self::Bipartite(cross) => cross.n_rows() + cross.n_cols(),
        }
    }

    /// The entries stored, each edge once.
    pub(crate) fn nnz(&self) -> usize {
        self.stored().0.nnz()
    }

    /// The entry between rows `i` and `j` in local order, if stored.
    // Inlined in the pass over `V`, it cost columns that look nothing up 14 instructions each.
    #[inline(never)]
    pub(crate) fn between(&self, i: usize, j: usize) -> Option<T> {
        let (rows, offset) = self.stored();
        rows.entry(i.min(j), i.max(j) - offset)
    }

    pub(crate) fn nonpositive(&self) -> bool {
        self.stored().0.nonpositive()
    }

    /// `Σ_j |a_ij|` per row in local order: dominance, surplus and pivots all start here.
    pub(crate) fn abs_row_sums(&self) -> Vec<T> {
        let (rows, offset) = self.stored();
        rows.abs_sums(offset).into_iter().map(narrow).collect()
    }

    /// [`abs_row_sums`](Self::abs_row_sums) as [`Sum2`] gives them, off by `(u + γ²_{k−1})Σ` at degree `k`, in `f64`.
    pub(crate) fn compensated_abs_row_sums(&self) -> Vec<f64> {
        let (rows, offset) = self.stored();
        let mirror = rows.transpose();
        let mut sums = vec![Sum2::default(); self.n()];
        let abs = |_, x: T| widen(x.abs());
        for (i, sum) in sums[..rows.n_rows()].iter_mut().enumerate() {
            *sum = sum.plus(rows.row_values(i), abs);
        }
        for (j, sum) in sums[offset..].iter_mut().enumerate() {
            *sum = sum.plus(mirror.row_values(j), abs);
        }
        sums.iter().map(Sum2::total).collect()
    }

    /// `sum + scale · Σ_ij |a_ij|` over both triangles: the other mirrors the stored one.
    pub(crate) fn scaled_abs_into(&self, sum: Sum2, scale: f64) -> Sum2 {
        sum.plus(&self.stored().0.values, |_, x| 2.0 * scale * widen(x.abs()))
    }

    /// `S X S` for signs `S`: a sign moves no magnitude, so no entry leaves range.
    pub(crate) fn signed(self, s: &[T]) -> Self {
        match self {
            Self::General(adjacency) => Self::General(UpperAdjacency {
                rows: adjacency.rows.signed(s, s),
            }),
            Self::Bipartite(cross) => {
                let (eliminated, kept) = s.split_at(cross.n_rows());
                Self::Bipartite(cross.signed(eliminated, kept))
            }
        }
    }

    /// `F X F` with the new row sums from the same pass; `Err` at the stored row of the first entry that leaves range.
    pub(crate) fn scaled_abs_row_sums(self, f: &[T]) -> Result<(Self, Vec<T>), usize> {
        let (scaled, sums) = match self {
            Self::General(adjacency) => {
                let (rows, sums) = adjacency.rows.scaled_abs_sums(f, f, 0)?;
                (Self::General(UpperAdjacency { rows }), sums)
            }
            Self::Bipartite(cross) => {
                let (eliminated, kept) = f.split_at(cross.n_rows());
                let (cross, sums) = cross.scaled_abs_sums(eliminated, kept, eliminated.len())?;
                (Self::Bipartite(cross), sums)
            }
        };
        Ok((scaled, sums.into_iter().map(narrow).collect()))
    }

    /// Each row's off-diagonal count, both triangles.
    pub(crate) fn degrees(&self) -> Vec<usize> {
        let mut degree = vec![0usize; self.n()];
        for (i, row) in self.upper_rows() {
            let mut count = 0;
            for (j, _) in row {
                count += 1;
                degree[j] += 1;
            }
            degree[i] += count;
        }
        degree
    }

    /// `out = |X| x`, each stored entry read for both its ends.
    pub(crate) fn abs_times(&self, x: &[f64], out: &mut [f64]) {
        let (rows, offset) = self.stored();
        out.fill(0.0);
        for (i, span) in rows.ptrs.windows(2).enumerate() {
            let x_i = x[i];
            let mut sum = 0.0;
            for (&j, &a) in rows.indices[span[0]..span[1]]
                .iter()
                .zip(&rows.values[span[0]..span[1]])
            {
                let (a, j) = (widen(a.abs()), offset + j.index());
                sum += a * x[j];
                out[j] += a * x_i;
            }
            out[i] += sum;
        }
    }

    /// Each stored row `i` with its entries `(j, a_ij)` in local order: every edge once.
    pub(crate) fn upper_rows(
        &self,
    ) -> impl Iterator<Item = (usize, impl Iterator<Item = (usize, &T)>)> {
        let (rows, offset) = self.stored();
        (0..rows.n_rows()).map(move |i| (i, rows.row(i).map(move |(j, a)| (offset + j, a))))
    }

    /// The stored entries, and where their columns start in local order.
    fn stored(&self) -> (&Rows<T, I>, usize) {
        match self {
            Self::General(adjacency) => (&adjacency.rows, 0),
            Self::Bipartite(cross) => (cross, cross.n_rows()),
        }
    }
}

#[cfg(feature = "serde")]
checked_serde!(Rows);

#[cfg(feature = "serde")]
impl<T: Real, I: Index> Rows<T, I> {
    fn checked(self) -> Option<Self> {
        let values =
            self.values.len() == self.indices.len() && self.values.iter().all(|v| v.is_finite());
        (self.shaped() && values).then_some(self)
    }
}

/// Adds row `i`'s `|x|` in `f64`, each at its column's slot and their sum at `i`: the one order every `Σ_j |a_ij|` takes.
pub(crate) fn tally_abs<T: Real>(
    sums: &mut [f64],
    i: usize,
    row: impl Iterator<Item = (usize, T)>,
) {
    let mut sum = 0.0;
    for (j, x) in row {
        let x = widen(x.abs());
        sum += x;
        sums[j] += x;
    }
    sums[i] += sum;
}

/// One sparse row summed by column in `f64`, as a running `f32` sum drifts with its addends (#631), each column's in arrival order: a sum per column, as wide as the row, and the columns touched, borrowed apart so the sums stay in registers.
pub(crate) struct ColumnSums<'a, I> {
    sums: &'a mut [f64],
    touched: &'a mut Vec<I>,
}

impl<'a, I: Index> ColumnSums<'a, I> {
    /// Over `sums`, all zero, and `touched`, empty, as [`drain`](Self::drain) leaves them.
    pub(crate) fn new(sums: &'a mut [f64], touched: &'a mut Vec<I>) -> Self {
        Self { sums, touched }
    }

    /// Borrowed again, for a closure that takes it.
    pub(crate) fn by_ref(&mut self) -> ColumnSums<'_, I> {
        ColumnSums::new(self.sums, self.touched)
    }

    /// No zero test on `w`: it costs the exact rows 6-8%, so [`drain`](Self::drain) drops what a zero addend leaves.
    #[inline(always)]
    pub(crate) fn add(&mut self, column: usize, w: f64) {
        let sum = self.open(column);
        self.store(column, sum + w);
    }

    /// `column`'s sum so far, `column` touched where it reads zero: a column that returns to zero is touched again, and drains once.
    #[inline(always)]
    pub(crate) fn open(&mut self, column: usize) -> f64 {
        let sum = self.sums[column];
        if sum == 0.0 {
            self.touched.push(I::from_index(column));
        }
        sum
    }

    /// `sum` as `column`'s, which [`open`](Self::open) touched.
    #[inline(always)]
    pub(crate) fn store(&mut self, column: usize, sum: f64) {
        self.sums[column] = sum;
    }

    /// Each nonzero sum by ascending column to `emit`, the row left empty: a column touched twice reads zero the second time.
    #[inline(always)]
    pub(crate) fn drain<E>(
        &mut self,
        mut emit: impl FnMut(I, f64) -> Result<(), E>,
    ) -> Result<(), E> {
        self.touched.sort_unstable();
        for &j in self.touched.iter() {
            let sum = std::mem::replace(&mut self.sums[j.index()], 0.0);
            if sum != 0.0 {
                emit(j, sum)?;
            }
        }
        self.touched.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = (self.0)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 11
        }

        fn unit(&mut self) -> f64 {
            self.next() as f64 / (1u64 << 53) as f64
        }
    }

    /// A strict upper triangle on `n` vertices, a fifth of its rows empty, entries of both signs over twelve decades.
    fn adjacency<T: Real>(lcg: &mut Lcg, n: usize, density: f64) -> UpperAdjacency<T, u32> {
        let (mut ptrs, mut indices, mut values) = (vec![0], vec![], vec![]);
        for i in 0..n {
            let empty = lcg.unit() < 0.2;
            for j in i + 1..n {
                if !empty && lcg.unit() < density {
                    let sign = if lcg.unit() < 0.5 { -1.0 } else { 1.0 };
                    indices.push(j as u32);
                    values.push(T::from(sign * 10f64.powf(12.0 * lcg.unit() - 6.0)).unwrap());
                }
            }
            ptrs.push(indices.len());
        }
        UpperAdjacency::new(Rows::new(ptrs, indices, values, n))
    }

    fn gathered_matches_scatter<T: Real>() {
        let mut lcg = Lcg(42);
        for case in 0..200 {
            let n = 1 + (lcg.next() % 60) as usize;
            let adjacency = adjacency::<T>(&mut lcg, n, [0.05, 0.3, 0.9][case % 3]);
            let lower = adjacency.lower();
            let general = OffDiagonal::General(adjacency.clone());
            for trial in 0..20 {
                let x: Vec<f64> = (0..n)
                    .map(|_| match lcg.unit() {
                        r if r < 0.05 => -0.0,
                        r if r < 0.1 => 0.0,
                        _ => {
                            let sign = if trial % 2 == 0 && lcg.unit() < 0.5 {
                                -1.0
                            } else {
                                1.0
                            };
                            sign * 10f64.powf(16.0 * lcg.unit() - 8.0)
                        }
                    })
                    .collect();
                let mut scattered = vec![7.0; n];
                general.abs_times(&x, &mut scattered);
                for per in [1, 2, 3, 7, n, n + 5] {
                    let mut gathered = vec![7.0; n];
                    adjacency.abs_gathered(&lower, (Threads::All, per), &x, &mut gathered);
                    let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&gathered),
                        bits(&scattered),
                        "case {case}, {per} a task"
                    );
                }
            }
        }
    }

    // On a pool of several threads, so every grain below a matrix's rows splits it.
    #[test]
    fn a_gathered_product_matches_the_scatter_at_f64() {
        inflight::parallel::testing::in_pool(4, gathered_matches_scatter::<f64>);
    }

    #[test]
    fn a_gathered_product_matches_the_scatter_at_f32() {
        inflight::parallel::testing::in_pool(4, gathered_matches_scatter::<f32>);
    }
}
