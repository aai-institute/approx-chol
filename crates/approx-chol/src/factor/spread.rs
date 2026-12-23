//! A solve's budget spread over the coupled blocks by their work: all at once, one thread each, or the largest first on the whole budget where its own passes split and that ends sooner; one after another where neither pays for waking the pool.

use inflight::pack::ParallelPacks;
use inflight::parallel::{Disjoint, Partition, Regions};

use super::apply::PACKING;
use super::{ApproxInverse, Block};
use crate::order::Order;
use crate::{pass_splits, Batch, Index, MemStack, Real, StackReq, Threads};

/// Work a block takes whatever its size, about 17 ns: 20,000 single vertices take longer than a grid of 10,000.
const BLOCK_WORK: usize = 14;

/// Work of one elimination step beside its entries. One entry of `L` is the unit, about 1.2 ns for one column (single components of 48,000 to 1M vertices, M2 Max).
const STEP_WORK: usize = 4;

/// Work spreading must save one column to pay for waking the pool: four threads over one ran 0.8–1.2x where it saves 44,000 and 1.5–2x at 75,000 (four and eight equal blocks, medians, M2 Max).
const SPREAD_SAVES: usize = 60_000;

/// The least part of a solve worth another region per thread: a giant component beside dust gains 1–2% for three times the scratch.
const SPREAD_SAVES_PART: usize = 16;

/// Steps times columns from which packs solve at once: four threads over one ran 0.3–1.1x at 16,000 and fewer, 1.2–2.4x from 32,000 on (paths and grids, 16 to 64 columns, medians, M2 Max).
const AT_ONCE_STEPS: usize = 1 << 15;

/// Claims per worker: a few dozen let unequal blocks even out, while 100,000 blocks of 9 vertices still claim dozens at once.
const CLAIMS_PER_WORKER: usize = 16;

/// `count` cells of `V` on a stack; none asks no alignment either, so any stack serves a solve that takes none.
fn cells<V>(count: usize) -> StackReq {
    match count {
        0 => StackReq::EMPTY,
        count => StackReq::new::<V>(count),
    }
}

/// What solving a pack of `width` right-hand sides where it is takes from the stack at a budget: the block solved first alone, then a region per thread solving the others at once.
pub(super) fn room<T: Real>(
    inverse: &ApproxInverse<T>,
    width: usize,
    threads: Threads,
) -> StackReq {
    let plan = Plan::of(&inverse.coupled, width, threads);
    let first = cells::<T>(plan.first.map_or(0, |first| first.work.cells)).array(width);
    let region = cells::<T>(plan.cells).array(width);
    first.or(region.array(plan.workers))
}

/// How a block of `columns` spends `threads`: its packs at once, at most `most`, where that leaves the longest thread less work than one after another, each over the whole budget.
pub(super) fn packs<T: Real>(
    inverse: &ApproxInverse<T>,
    columns: usize,
    threads: Threads,
    most: usize,
) -> ParallelPacks<impl Fn(usize, Threads) -> StackReq + '_> {
    let packs = PACKING.packs(columns).len();
    let coupled = &inverse.coupled;
    let at_once = || (coupled.all.total).saturating_mul(packs.div_ceil(threads.tasks().min(most)));
    let in_turn = || packs.saturating_mul(Plan::of(coupled, PACKING.max_width(), threads).longest);
    let pays = packs > 1
        && coupled.steps.saturating_mul(columns) >= AT_ONCE_STEPS
        && at_once() < in_turn();
    ParallelPacks::new(PACKING, threads, |width, threads| {
        room(inverse, width, threads)
    })
    .with_max_packs(if pays { most } else { 1 })
}

/// The coupled blocks summed at build, so no solve walks them to plan.
#[derive(Clone, Copy, Debug)]
pub(super) struct Coupled {
    pub(super) steps: usize,
    all: Work,
    largest: Option<Largest>,
    /// All but the largest.
    rest: Work,
}

impl Coupled {
    pub(super) fn of<T: Real, I: Index>(blocks: &[Block<T, I>], order: &Order) -> Self {
        let each = || (blocks.iter().enumerate()).map(|(k, b)| (k, Work::of(b, order, k)));
        let largest = each()
            .max_by_key(|(k, work)| (work.total, std::cmp::Reverse(*k)))
            .map(|(k, work)| Largest {
                k,
                work,
                projects: match blocks[k].cholesky.singular() {
                    true => order.slots(k).len(),
                    false => 0,
                },
            });
        let rest = each()
            .filter(|(k, _)| largest.is_some_and(|largest| largest.k != *k))
            .fold(Work::default(), |sum, (_, work)| sum.and(work));
        Self {
            steps: blocks.iter().map(Block::n_steps).sum(),
            all: largest.map_or(rest, |largest| rest.and(largest.work)),
            largest,
            rest,
        }
    }
}

/// Some blocks' work for one column, in entries of `L`.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    blocks: usize,
    total: usize,
    /// The part whose passes a budget splits within a block.
    splits: usize,
    /// The most work of one block.
    most: usize,
    /// The most cells one block takes.
    cells: usize,
}

impl Work {
    fn of<T: Real, I: Index>(block: &Block<T, I>, order: &Order, k: usize) -> Self {
        let passes = |steps: usize, nnz: usize| STEP_WORK * steps + nnz;
        let total = BLOCK_WORK + passes(block.n_steps(), block.nnz());
        let elimination = block.elimination.as_deref().filter(|e| e.splits());
        Self {
            blocks: 1,
            total,
            splits: elimination.map_or(0, |e| passes(e.n_eliminated(), e.nnz())),
            most: total,
            cells: block.global_scratch_cells(order.slots(k)),
        }
    }

    fn and(self, other: Self) -> Self {
        Self {
            blocks: self.blocks + other.blocks,
            total: self.total + other.total,
            splits: self.splits + other.splits,
            most: self.most.max(other.most),
            cells: self.cells.max(other.cells),
        }
    }

    /// One block after another on a budget above one thread. The passes it splits count half: measured on four threads (single components, M2 Max), assumed for other budgets.
    fn in_turn(&self) -> usize {
        self.total - self.splits / 2
    }

    /// The busiest thread's work with the blocks at once on `tasks`: the largest, started after an even share of the others, as claims go in the blocks' order (Graham's bound).
    fn at_once(&self, tasks: usize) -> usize {
        match self.blocks <= tasks {
            true => self.most,
            false => self.most + (self.total - self.most) / tasks,
        }
    }

    /// The blocks at once where that pays, else in turn.
    fn spread(&self, width: usize, threads: usize) -> Plan {
        let tasks = threads.min(self.blocks).max(1);
        let (in_turn, at_once) = (self.in_turn(), self.at_once(tasks));
        let saves = in_turn.saturating_sub(at_once);
        // Eight columns take 2.2 to 3.9 times one's time (single components on one thread, M2 Max): the least, so no width spreads for too little.
        let pays = saves.saturating_mul(width + 5) / 6 >= SPREAD_SAVES
            && saves >= self.total / SPREAD_SAVES_PART;
        let (longest, workers) = match pays {
            true => (at_once, tasks),
            false => (in_turn, 1),
        };
        Plan {
            first: None,
            cells: self.cells,
            workers,
            longest,
        }
    }
}

/// The block of the most work, the first of equals.
#[derive(Clone, Copy, Debug)]
struct Largest {
    k: usize,
    work: Work,
    /// Vertices its null projections pass over, none unless it floats.
    projects: usize,
}

impl Largest {
    /// Its work for one of `width` columns on the whole budget.
    fn alone(&self, width: usize) -> usize {
        // Two projections, each about one entry a vertex, take half their time.
        let saves = match pass_splits(self.projects * width) {
            true => self.projects,
            false => 0,
        };
        self.work.in_turn() - saves
    }
}

/// How a solve at a budget runs the coupled blocks.
#[derive(Clone, Copy, Debug)]
struct Plan {
    /// Solved before the others, on the whole budget.
    first: Option<Largest>,
    /// The most cells one of the others takes.
    cells: usize,
    /// Threads solving the others at once; one solves each on the whole budget.
    workers: usize,
    /// Work of the busiest thread, for one column.
    longest: usize,
}

impl Plan {
    fn of(coupled: &Coupled, width: usize, threads: Threads) -> Self {
        let (threads, all) = (threads.tasks(), coupled.all);
        let Some(largest) = coupled.largest.filter(|_| threads > 1) else {
            return Self {
                first: None,
                cells: all.cells,
                workers: 1,
                longest: all.total,
            };
        };
        let together = all.spread(width, threads);
        let rest = coupled.rest.spread(width, threads);
        let largest_first = Self {
            first: Some(largest),
            longest: largest.alone(width) + rest.longest,
            ..rest
        };
        match largest_first.longest < together.longest {
            true => largest_first,
            false => together,
        }
    }
}

/// Solves every coupled block of `x`, of `n` rows, through `stack`, which holds one region of its [`room`] or more: as many blocks at once as it holds regions, at most the plan's.
pub(super) fn solve_blocks<T: Real, V: Batch<T>>(
    inverse: &ApproxInverse<T>,
    x: &mut [V],
    threads: Threads,
    stack: &mut MemStack,
) {
    let plan = Plan::of(&inverse.coupled, V::WIDTH, threads);
    on!(&inverse.blocks, blocks => plan.solve(blocks, &inverse.order, x, threads, stack));
}

impl Plan {
    fn solve<T: Real, I: Index, V: Batch<T>>(
        &self,
        blocks: &[Block<T, I>],
        order: &Order,
        x: &mut [V],
        threads: Threads,
        stack: &mut MemStack,
    ) {
        if let Some(Largest { k, .. }) = self.first {
            blocks[k].solve_global(order, k, x, threads, stack);
        }
        let regions = Regions::fitting(stack, cells::<V>(self.cells), self.workers);
        if regions.count() < 2 {
            for (k, block) in blocks.iter().enumerate() {
                if !self.solves_first(k) {
                    block.solve_global(order, k, x, threads, stack);
                }
            }
            return;
        }
        on!(&order.sets, sets => self.at_once(blocks, sets, x, regions, stack));
    }

    fn solves_first(&self, k: usize) -> bool {
        self.first.is_some_and(|first| first.k == k)
    }

    /// The blocks but the first on each of `regions`, a few claims per region, each on its set of `x`.
    fn at_once<T: Real, I: Index, V: Batch<T>, P: inflight::parallel::ListedIndex + Sync>(
        &self,
        blocks: &[Block<T, I>],
        sets: &Partition<P>,
        x: &mut [V],
        regions: Regions,
        stack: &mut MemStack,
    ) {
        let claim = blocks.len().div_ceil(regions.count() * CLAIMS_PER_WORKER);
        let x = Disjoint::new(x, sets);
        let work = |stack: &mut MemStack| {
            for (k, rows) in x.claims(claim) {
                // Past the blocks, the isolated vertices' set, which no block solves.
                match blocks.get(k) {
                    Some(block) if !self.solves_first(k) => {
                        block.solve_claimed(rows, Threads::ONE, stack)
                    }
                    _ => {}
                }
            }
        };
        regions.run(stack, work);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::Laplacian;

    /// Paths of 4096 vertices each: three keep three of four threads busy in turn, so packs run at once only where the stack holds enough of them; one keeps a single thread busy, so two already pay.
    #[test]
    fn packs_run_at_once_only_where_as_many_as_the_stack_holds_pay() {
        let at_once = |paths: u32, most| {
            let n = paths * 4096;
            let (from, to): (Vec<u32>, Vec<u32>) = (paths..n).map(|i| (i - paths, i)).unzip();
            let laplacian = Laplacian::new(n as usize, &from, &to).unwrap();
            let factor: ApproxInverse = crate::factorize(laplacian).unwrap();
            let bytes = |most| {
                let packs = packs(&factor, 32, Threads::All, most);
                packs.scratch_bound::<f64>(factor.n(), 32).size_bytes()
            };
            bytes(most) > bytes(1)
        };
        inflight::parallel::testing::in_pool(4, || {
            assert!(!at_once(3, 2), "two of four packs, three paths");
            assert!(at_once(3, 4), "four packs, three paths");
            assert!(at_once(1, 2), "two of four packs, one path");
        });
    }

    /// The disjoint union of grids of `rows` by `columns` each.
    fn grids(shapes: impl IntoIterator<Item = (u32, u32)>) -> ApproxInverse {
        let (mut n, mut from, mut to) = (0, vec![], vec![]);
        for (rows, columns) in shapes {
            for v in 0..rows * columns {
                if v % columns + 1 < columns {
                    from.push(n + v);
                    to.push(n + v + 1);
                }
                if v + columns < rows * columns {
                    from.push(n + v);
                    to.push(n + v + columns);
                }
            }
            n += rows * columns;
        }
        crate::factorize(Laplacian::new(n as usize, &from, &to).unwrap()).unwrap()
    }

    /// The block solved first and the threads solving the others at once, in a pool of four.
    fn plan(factor: &ApproxInverse, width: usize) -> (Option<usize>, usize) {
        inflight::parallel::testing::in_pool(4, || {
            let plan = Plan::of(&factor.coupled, width, Threads::All);
            (plan.first.map(|first| first.k), plan.workers)
        })
    }

    fn two_unequal() -> ApproxInverse {
        grids([(100, 100), (100, 101)])
    }

    fn paths_then_a_grid() -> ApproxInverse {
        grids((0..2000).map(|_| (1, 25)).chain([(300, 300)]))
    }

    #[test]
    fn unequal_blocks_solve_at_once() {
        assert_eq!(plan(&two_unequal(), 8), (None, 2));
    }

    #[test]
    fn small_blocks_stay_on_the_calling_thread() {
        assert_eq!(plan(&grids([(10, 10); 4]), 8), (None, 1));
    }

    /// Only its projections split, and only from `SPLIT_VALUES` on: 90,000 vertices' at 8 columns, not at one.
    #[test]
    fn the_largest_goes_first_where_its_own_passes_split() {
        let last = paths_then_a_grid();
        assert_eq!(plan(&last, 8), (Some(2000), 4));
        assert_eq!(plan(&last, 1), (None, 4));
    }

    /// Spreading would save under a sixteenth of the work for a region per thread.
    #[test]
    fn a_giant_beside_little_else_takes_no_region_per_thread() {
        let giant = grids([(300, 300)].into_iter().chain((0..10).map(|_| (1, 25))));
        assert_eq!(plan(&giant, 1), (None, 1));
    }

    #[test]
    fn every_plan_solves_to_one_threads_bits() {
        for factor in [two_unequal(), paths_then_a_grid()] {
            let row = |i: usize| std::array::from_fn(|j| ((i * 7919 + j * 31) % 1009) as f64);
            let b: Vec<[f64; 8]> = (0..factor.n()).map(row).collect();
            inflight::parallel::testing::assert_pool_independent(|| {
                let mut x = b.clone();
                factor.apply(&mut x[..], Threads::All).unwrap();
                x.into_iter()
                    .map(|row| row.map(f64::to_bits))
                    .collect::<Vec<_>>()
            });
        }
    }
}
