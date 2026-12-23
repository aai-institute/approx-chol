//! A solve's budget spread over the coupled blocks by their work: all at once, one thread each, or the largest first on the whole budget where its own passes split and that ends sooner; one after another where neither pays for waking the pool.

use inflight::pack::ParallelPacks;
use inflight::parallel::{Disjoint, Partition, Regions};

use super::apply::PACKING;
use super::{ApproxInverse, Block};
use crate::order::Order;
use crate::{Batch, Index, MemStack, Real, StackReq, Threads, SPLIT_VALUES, SUM_CHUNK};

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

/// What a solve at a budget takes from the stack, per right-hand side of a pack.
pub(super) struct Room {
    /// What the block solved first takes.
    first: StackReq,
    /// The most one of the others takes, on each thread solving them at once.
    region: StackReq,
    /// Threads solving the others at once.
    regions: usize,
}

impl Room {
    pub(super) fn of<T: Real>(inverse: &ApproxInverse<T>, width: usize, threads: Threads) -> Self {
        let plan = Plan::of(&inverse.coupled, width, threads);
        Self {
            first: cells::<T>(plan.first.map_or(0, |first| first.cells)),
            region: cells::<T>(plan.others.cells),
            regions: plan.workers,
        }
    }

    /// A pack of `width` right-hand sides, solved where it is.
    pub(super) fn pack(&self, width: usize) -> StackReq {
        let regions = self.region.array(width).array(self.regions);
        self.first.array(width).or(regions)
    }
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
    let at_once = || (coupled.all.work).saturating_mul(packs.div_ceil(threads.tasks().min(most)));
    let in_turn = || packs.saturating_mul(Plan::of(coupled, PACKING.max_width(), threads).longest);
    let pays = packs > 1
        && coupled.steps.saturating_mul(columns) >= AT_ONCE_STEPS
        && at_once() < in_turn();
    ParallelPacks::new(PACKING, threads, |width, threads| {
        Room::of(inverse, width, threads).pack(width)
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
        let largest = each().max_by_key(|(k, work)| (work.work, std::cmp::Reverse(*k)));
        let mut rest = Work::default();
        for (k, work) in each() {
            if largest.is_some_and(|(largest, _)| largest != k) {
                rest = rest.and(work);
            }
        }
        Self {
            steps: blocks.iter().map(Block::n_steps).sum(),
            all: largest.map_or(rest, |(_, work)| rest.and(work)),
            largest: largest.map(|(k, work)| Largest {
                k,
                work,
                projects: match blocks[k].cholesky.singular() {
                    true => order.slots(k).len(),
                    false => 0,
                },
            }),
            rest,
        }
    }
}

/// Some blocks' work for one column, in entries of `L`.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    blocks: usize,
    work: usize,
    /// The part whose passes a budget splits within a block.
    splits: usize,
    /// The most work of one block.
    most: usize,
    /// The most cells one block takes.
    cells: usize,
}

impl Work {
    fn of<T: Real, I: Index>(block: &Block<T, I>, order: &Order, k: usize) -> Self {
        let work = BLOCK_WORK + STEP_WORK * block.n_steps() + block.nnz();
        let elimination = block.elimination.as_deref().filter(|e| e.splits());
        Self {
            blocks: 1,
            work,
            splits: elimination.map_or(0, |e| STEP_WORK * e.n_eliminated() + e.nnz()),
            most: work,
            cells: block.global_scratch_cells(order.slots(k)),
        }
    }

    fn and(self, other: Self) -> Self {
        Self {
            blocks: self.blocks + other.blocks,
            work: self.work + other.work,
            splits: self.splits + other.splits,
            most: self.most.max(other.most),
            cells: self.cells.max(other.cells),
        }
    }

    /// One block after another, each on the whole of a budget above one thread: the passes it splits take half their time on four threads (single components, M2 Max), which other budgets are taken to do as well.
    fn in_turn(&self) -> usize {
        self.work - self.splits / 2
    }

    /// The busiest thread's work with the blocks at once on `tasks`: the largest, started after an even share of the others, as claims go in the blocks' order (Graham's bound).
    fn at_once(&self, tasks: usize) -> usize {
        match self.blocks <= tasks {
            true => self.most,
            false => self.most + (self.work - self.most) / tasks,
        }
    }

    /// The busiest thread's work, and the threads solving at once: one where spreading does not pay.
    fn spread(&self, width: usize, threads: usize) -> (usize, usize) {
        let tasks = threads.min(self.blocks).max(1);
        let (in_turn, at_once) = (self.in_turn(), self.at_once(tasks));
        let saves = in_turn.saturating_sub(at_once);
        // Eight columns take 2.2 times one's time.
        let columns = |work: usize| work.saturating_mul(width + 5) / 6;
        match columns(saves) >= SPREAD_SAVES && saves >= self.work / SPREAD_SAVES_PART {
            true => (at_once, tasks),
            false => (in_turn, 1),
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
        let splits = self.projects > SUM_CHUNK && self.projects * width >= SPLIT_VALUES;
        // Two projections, each about one entry a vertex.
        self.work.in_turn() - if splits { self.projects } else { 0 }
    }
}

/// The block a plan solves first, on the whole budget.
#[derive(Clone, Copy, Debug)]
struct First {
    k: usize,
    cells: usize,
}

/// How a solve at a budget runs the coupled blocks.
#[derive(Clone, Copy, Debug)]
struct Plan {
    first: Option<First>,
    /// The blocks after it.
    others: Work,
    /// Threads solving the others at once; one solves each on the whole budget.
    workers: usize,
    /// Work of the busiest thread, for one column.
    longest: usize,
}

impl Plan {
    fn of(coupled: &Coupled, width: usize, threads: Threads) -> Self {
        let threads = threads.tasks();
        let (longest, workers) = coupled.all.spread(width, threads);
        let together = Self {
            first: None,
            others: coupled.all,
            workers,
            longest,
        };
        let Some(largest) = coupled.largest.filter(|_| threads > 1) else {
            return Self {
                longest: coupled.all.work,
                ..together
            };
        };
        let (longest, workers) = coupled.rest.spread(width, threads);
        let largest_first = Self {
            first: Some(First {
                k: largest.k,
                cells: largest.work.cells,
            }),
            others: coupled.rest,
            workers,
            longest: largest.alone(width) + longest,
        };
        match largest_first.longest < together.longest {
            true => largest_first,
            false => together,
        }
    }
}

/// Solves every coupled block of `x`, of `n` rows, through `stack`, which holds one region of its [`Room`] or more: as many blocks at once as it holds regions, at most the plan's.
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
        if let Some(First { k, .. }) = self.first {
            blocks[k].solve_global(order, k, x, threads, stack);
        }
        let regions = Regions::fitting(stack, cells::<V>(self.others.cells), self.workers);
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

    #[test]
    fn unequal_blocks_solve_at_once() {
        let two = grids([(100, 100), (100, 101)]);
        assert_eq!(plan(&two, 8), (None, 2));
    }

    #[test]
    fn small_blocks_stay_on_the_calling_thread() {
        assert_eq!(plan(&grids([(10, 10); 4]), 8), (None, 1));
    }

    /// Alone, no thread of the budget but one works; its projections split only from `SPLIT_VALUES` on, 90,000 vertices' at 8 columns and not at one.
    #[test]
    fn the_largest_goes_first_where_its_own_passes_split() {
        let last = grids((0..2000).map(|_| (1, 25)).chain([(300, 300)]));
        assert_eq!(plan(&last, 8), (Some(2000), 4));
        assert_eq!(plan(&last, 1), (None, 4));
    }

    /// Four threads would take four regions for what one saves.
    #[test]
    fn a_giant_beside_little_else_takes_no_region_per_thread() {
        let giant = grids([(300, 300)].into_iter().chain((0..10).map(|_| (1, 25))));
        assert_eq!(plan(&giant, 1), (None, 1));
    }

    #[test]
    fn every_plan_solves_to_one_threads_bits() {
        let shapes = [
            grids([(100, 100), (100, 101)]),
            grids((0..2000).map(|_| (1, 25)).chain([(300, 300)])),
        ];
        for factor in &shapes {
            let rows = |i: usize| std::array::from_fn(|j| ((i * 7919 + j * 31) % 1009) as f64);
            let b: Vec<[f64; 8]> = (0..factor.n()).map(rows).collect();
            let solved = |threads| {
                let mut x = b.clone();
                factor.apply(&mut x[..], threads).unwrap();
                x.into_iter()
                    .flatten()
                    .map(f64::to_bits)
                    .collect::<Vec<_>>()
            };
            let one = solved(Threads::ONE);
            inflight::parallel::testing::in_pool(4, || assert!(solved(Threads::All) == one));
        }
    }
}
