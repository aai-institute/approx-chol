//! A bipartite block's eliminated side as `L`'s first block column, and the solve `M⁻¹x` around `S`'s.

use std::ops::Range;

use inflight::parallel::Chunks;

use super::runs::{longest_run, Runs};
use super::{within_one, MULTIPLY_ADD_GRAIN_BITS};
use crate::storage::Rows;
use crate::{Batch, Held, Index, MemStack, Real, Threads};

/// `M`'s cross block scaled by its inverse pivots, `D_e⁻¹ C`, and `D_e⁻¹`, applied as two products because the block's steps commute.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(remote = "Self"),
    serde(bound(
        serialize = "T: serde::Serialize, I: crate::Index + serde::Serialize",
        deserialize = "T: crate::Real + serde::Deserialize<'de>, I: crate::Index + serde::Deserialize<'de>"
    ))
)]
#[derive(Clone, Debug)]
pub(super) struct BlockElimination<T, I> {
    /// `D_e⁻¹ C`, signs kept and shared with the block: a frustrated block's cover never doubles it; each row's magnitudes sum to at most one, so no product with a solution overflows.
    cross: Rows<T, I>,
    inv_pivot: Box<[T]>,
    /// The forward's leaves of eliminated rows, fixed by the shape so its sums are too; [`Threads::per_task`] only groups them.
    #[cfg_attr(feature = "serde", serde(skip))]
    leaves: Box<[usize]>,
    /// The forward's, over all rows: a leaf ends those among its own.
    #[cfg_attr(feature = "serde", serde(skip, default = "Runs::default"))]
    runs: Runs<I>,
}

impl<T: Copy, I: Copy> Held for BlockElimination<T, I> {
    fn held(&self) -> usize {
        self.cross.held() + self.inv_pivot.held() + self.leaves.held() + self.runs.held()
    }
}

impl<T: Real, I: Index> BlockElimination<T, I> {
    /// `C`'s rows scaled by the pivots `S` was formed with.
    pub(super) fn new(mut cross: Rows<T, I>, inv_pivot: Box<[T]>) -> Self {
        cross.scale_rows(&inv_pivot);
        Self::scaled(cross, inv_pivot)
    }

    fn scaled(cross: Rows<T, I>, inv_pivot: Box<[T]>) -> Self {
        debug_assert!(rows_within_one(&cross), "a D_e⁻¹C row sums past one");
        let rows = (0..cross.n_rows()).map(|e| (None, cross.row_columns(e)));
        let runs = Runs::of::<T>(cross.n_cols(), cross.columns(), None, rows);
        let leaves = leaves(&cross, cross.n_cols() + runs.scratch_cells());
        Self {
            cross,
            inv_pivot,
            leaves,
            runs,
        }
    }

    pub(super) fn nnz(&self) -> usize {
        self.cross.nnz() + self.inv_pivot.len()
    }

    /// How many of its two passes a budget splits: the forward only past a single leaf.
    pub(super) fn split_passes(&self) -> usize {
        usize::from(splits(&self.cross)) + usize::from(self.leaves.len() > 2)
    }

    pub(super) fn n_eliminated(&self) -> usize {
        self.inv_pivot.len()
    }

    /// Cells the forward takes from a solve's stack, freed before `reduced` runs: the runs', and past a single leaf one sum per kept row, for each leaf.
    pub(super) fn scratch_cells(&self) -> usize {
        match self.leaves.len() - 1 {
            1 => self.runs.scratch_cells(),
            n_leaves => n_leaves * self.leaf_cells(),
        }
    }

    /// Cells a leaf of several sums in: one per kept row, then its runs'.
    fn leaf_cells(&self) -> usize {
        self.n_kept() + self.runs.scratch_cells()
    }

    pub(super) fn n_kept(&self) -> usize {
        self.cross.n_cols()
    }

    /// `x ← M⁻¹x` through a stack of at least [`scratch_cells`](Self::scratch_cells), with `reduced` solving `S` in place on the kept half between the two products.
    pub(super) fn solve<V: Batch<T>>(
        &self,
        x: &mut [V],
        threads: Threads,
        stack: &mut MemStack,
        reduced: impl FnOnce(&mut [V], &mut MemStack),
    ) {
        let (eliminated, kept) = x.split_at_mut(self.n_eliminated());
        self.forward(eliminated, kept, threads, stack);
        reduced(kept, stack);
        self.backward(eliminated, kept, threads);
    }

    /// A single leaf subtracts `(D_e⁻¹ C)_ek b_e` from each `b_k` in ascending `e`; past it, each leaf sums those terms from zero and each `b_k` adds its leaves' sums in leaf order: the same bits under any threads.
    fn forward<V: Batch<T>>(
        &self,
        b: &[V],
        kept: &mut [V],
        threads: Threads,
        stack: &mut MemStack,
    ) {
        let Self {
            cross: c,
            leaves: bounds,
            runs,
            ..
        } = self;
        // Each vertex whose sums move has its whole sum left in its cell's first half.
        let scatter = |rows: Range<usize>, sums: &mut [V], cells: &mut [[V; 2]]| {
            for (rows, cell) in runs.parts(rows) {
                for e in rows {
                    for (k, &c) in c.row(e) {
                        sums[k] = sums[k].sub(b[e].mul(c));
                    }
                }
                if let Some(cell) = cell {
                    runs.end(cell, sums, cells);
                }
            }
            for cell in 0..cells.len() {
                runs.end(cell, sums, cells);
                let [sum, error] = &mut cells[cell];
                *sum = sum.add(*error);
            }
        };
        let n_leaves = bounds.len() - 1;
        if n_leaves == 1 {
            return runs.with_cells(kept, stack, |kept, cells| {
                scatter(0..b.len(), kept, cells);
                for (k, [sum, _]) in runs.summed().iter().zip(cells) {
                    kept[k.index()] = *sum;
                }
            });
        }
        let (n_kept, leaf_cells) = (self.n_kept(), self.leaf_cells());
        let (mut leaves, _) = stack.make_with(self.scratch_cells(), |_| V::zero());
        threads.for_each_chunk(Chunks::equal(&mut leaves, n_leaves), 1, |first, leaves| {
            for (l, leaf) in (first..).zip(leaves.into_values().chunks_mut(leaf_cells)) {
                let (sums, cells) = leaf.split_at_mut(n_kept);
                scatter(bounds[l]..bounds[l + 1], sums, cells.as_chunks_mut().0);
            }
        });
        let leaves = leaves.chunks(leaf_cells).map(|leaf| leaf.split_at(n_kept));
        let add = |first: usize, b_ks: &mut [V]| {
            for (sums, _) in leaves.clone() {
                for (b_k, &s) in b_ks.iter_mut().zip(&sums[first..]) {
                    *b_k = b_k.add(s);
                }
            }
            let summed = runs.summed();
            let place = |k: usize| summed.partition_point(|v| v.index() < k);
            for cell in place(first)..place(first + b_ks.len()) {
                let b_k = &mut b_ks[summed[cell].index() - first];
                // Last, as it may be as large as the leaves' sums together.
                *b_k = b_k.add(
                    (leaves.clone()).fold(V::zero(), |sum, (_, cells)| sum.add(cells[2 * cell])),
                );
            }
        };
        threads.for_each_chunk(kept, (1 << LEAF_BITS) / n_leaves + 1, add);
    }

    /// `x_e = D_e⁻¹ b_e − D_e⁻¹ C x_k` by eliminated row, split as [`Threads::per_task`] says past one grain of multiply-adds.
    fn backward<V: Batch<T>>(&self, eliminated: &mut [V], kept: &[V], threads: Threads) {
        let c = &self.cross;
        // Scaled here: a serial pass after the parallel forward rewrites lines its workers read.
        let rows = |first: usize, ys: &mut [V]| {
            let inv_pivots = &self.inv_pivot[first..][..ys.len()];
            for (e, (y, &inv_pivot)) in (first..).zip(ys.iter_mut().zip(inv_pivots)) {
                let mut cx = V::zero();
                for (k, &c) in c.row(e) {
                    cx = cx.add(kept[k].mul(c));
                }
                *y = y.mul(inv_pivot).sub(cx);
            }
        };
        const ROWS_PER_TASK: usize = 4096;
        let len = eliminated.len();
        // A fixed grain, as TBB's simple partitioner: concurrent blocks share the pool; a short block still splits 16 ways.
        let grain = ROWS_PER_TASK.min(len.div_ceil(16));
        match splits(c) {
            true => threads.for_each_chunk(eliminated, grain, rows),
            false => rows(0, eliminated),
        }
    }
}

/// Multiply-adds every forward leaf but the last reaches.
const LEAF_BITS: u32 = 14;

/// Past one grain of multiply-adds, a solve's passes may split.
fn splits<T: Real, I: Index>(cross: &Rows<T, I>) -> bool {
    cross.nnz() > 1 << MULTIPLY_ADD_GRAIN_BITS
}

/// Row bounds of the forward's leaves: a single leaf unless the passes split, else each but the last reaching `max(16·cells, 2^LEAF_BITS)`, so adding the leaves' `cells` each costs at most a sixteenth; a block of `16·cells ≥ nnz` keeps one leaf, its forward serial.
fn leaves<T: Real, I: Index>(cross: &Rows<T, I>, cells: usize) -> Box<[usize]> {
    let n = cross.n_rows();
    if !splits(cross) {
        return [0, n].into();
    }
    let target = (16 * cells)
        .max(1 << LEAF_BITS)
        .max(cross.nnz().div_ceil(longest_run::<T>()));
    let mut bounds = vec![0];
    let mut filled = 0;
    for e in 0..n {
        filled += cross.row_len(e);
        if filled >= target {
            bounds.push(e + 1);
            filled = 0;
        }
    }
    if bounds.last() != Some(&n) {
        bounds.push(n);
    }
    bounds.into()
}

/// Each `|D_e⁻¹C|` row sums to at most one: the backward sum cannot overflow where the solution fits.
fn rows_within_one<T: Real, I: Index>(cross: &Rows<T, I>) -> bool {
    (0..cross.n_rows()).all(|e| within_one(cross.row(e).map(|(_, &c)| c)))
}

#[cfg(feature = "serde")]
checked_serde!(BlockElimination);

#[cfg(feature = "serde")]
impl<T: Real, I: Index> BlockElimination<T, I> {
    /// The leaves are derived, so they are rebuilt rather than read: stored ones could disagree with `D_e⁻¹ C`.
    fn checked(self) -> Option<Self> {
        let pivots = self.inv_pivot.len() == self.cross.n_rows()
            && self
                .inv_pivot
                .iter()
                .all(|p| p.is_finite() && *p > T::zero());
        let (n_rows, n_cols) = (self.cross.n_rows(), self.cross.n_cols());
        // The larger side is eliminated, which bounds `n_cols` by decoded rows before `n` or the leaves exist.
        let sides = n_cols <= n_rows;
        (pivots && sides && rows_within_one(&self.cross))
            .then(|| Self::scaled(self.cross, self.inv_pivot))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use super::*;

    static WORKERS: Mutex<BTreeSet<Option<usize>>> = Mutex::new(BTreeSet::new());
    static EXPECTED: AtomicUsize = AtomicUsize::new(1);

    #[derive(Clone, Copy)]
    struct Traced(f64);

    impl Batch<f64> for Traced {
        type Wide = f64;

        const WIDTH: usize = 1;

        fn zero() -> Self {
            Traced(0.0)
        }

        fn add(self, other: Self) -> Self {
            Traced(self.0 + other.0)
        }

        fn sub(self, other: Self) -> Self {
            Traced(self.0 - other.0)
        }

        fn neg(self) -> Self {
            Traced(-self.0)
        }

        fn mul(self, by: f64) -> Self {
            let first = WORKERS
                .lock()
                .unwrap()
                .insert(rayon::current_thread_index());
            // Held until the pass's other workers arrive, so a pass of fewer tasks shows fewer workers.
            let deadline = Instant::now() + Duration::from_secs(2);
            while first
                && WORKERS.lock().unwrap().len() < EXPECTED.load(Ordering::Relaxed)
                && Instant::now() < deadline
            {
                std::hint::spin_loop();
            }
            Traced(self.0 * by)
        }

        fn div(self, by: f64) -> Self {
            Traced(self.0 / by)
        }

        fn widen(self) -> f64 {
            self.0
        }

        fn narrow(wide: f64) -> Self {
            Traced(wide)
        }
    }

    fn workers(expected: usize, run: impl FnOnce()) -> BTreeSet<Option<usize>> {
        EXPECTED.store(expected, Ordering::Relaxed);
        WORKERS.lock().unwrap().clear();
        run();
        std::mem::take(&mut *WORKERS.lock().unwrap())
    }

    #[test]
    fn each_pass_splits_across_exactly_its_threads() {
        // Odd lengths, which a halving splitter leaves in fewer than `n` tasks; ~61 leaves so every `n ≤ 8` groups them into `n`.
        let (n_eliminated, n_kept, quarter) = (250_001, 101, 25);
        let ptrs = (0..=n_eliminated).map(|e| 4 * e).collect();
        let indices = (0..n_eliminated)
            .flat_map(|e| (0..4).map(move |j| (e % quarter + j * quarter) as u32))
            .collect();
        let cross = Rows::new(ptrs, indices, vec![0.25; 4 * n_eliminated], n_kept);
        let elimination = BlockElimination::new(cross, vec![1.0; n_eliminated].into());
        assert!(elimination.leaves.len() > 60, "the forward may split");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        let mut scratch =
            crate::MemBuffer::new(crate::StackReq::new::<Traced>(elimination.scratch_cells()));
        let stack = MemStack::new(&mut scratch);
        let mut x = vec![Traced(1.0); n_eliminated + n_kept];
        let (eliminated, kept) = x.split_at_mut(n_eliminated);
        for n in 1..=8 {
            let threads = Threads::Count(NonZeroUsize::new(n).unwrap());
            let forward = pool
                .install(|| workers(n, || elimination.forward(eliminated, kept, threads, stack)));
            let backward =
                pool.install(|| workers(n, || elimination.backward(eliminated, kept, threads)));
            for used in [forward, backward] {
                assert_eq!(used.len(), n, "{used:?} under {n}");
            }
        }
        let alone = workers(1, || {
            elimination.solve(&mut x, Threads::ONE, stack, |_, _| ())
        });
        assert_eq!(
            alone,
            BTreeSet::from([None]),
            "Count(1) stays on the caller"
        );
    }
}
