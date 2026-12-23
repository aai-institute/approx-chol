//! A solve's budget spread over the coupled blocks by their work: all at once, one thread each, or the largest first on the whole budget where its own passes split and that ends sooner; one after another where neither pays for waking the pool.

use inflight::pack::ParallelPacks;
use inflight::parallel::{Disjoint, Partition, Regions};

use super::apply::PACKING;
use super::block_elimination::BlockElimination;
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

/// Work of one claim, about 50 ns with four threads claiming blocks of 3 to 25 vertices one to 16 at a time (M2 Max).
const CLAIM_WORK: usize = 40;

/// Claims hold a power of two of blocks, below two to this.
const CLAIM_SIZES: usize = 13;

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
    let plan = Plan::of(&inverse.coupled, width, threads, |_| usize::MAX);
    let first = cells::<T>(plan.first.map_or(0, |first| first.cost.cells)).array(width);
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
    let in_turn = || {
        let pack = Plan::of(coupled, PACKING.max_width(), threads, |_| usize::MAX);
        packs.saturating_mul(pack.longest)
    };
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
        let cost = |k: usize| Cost::of(&blocks[k], order, k);
        let largest = (0..blocks.len())
            .max_by_key(|&k| (cost(k).total, std::cmp::Reverse(k)))
            .map(|k| Largest {
                k,
                cost: cost(k),
                projects: match blocks[k].cholesky.singular() {
                    true => order.slots(k).len(),
                    false => 0,
                },
            });
        let is_largest = |k| largest.is_some_and(|largest| largest.k == k);
        Self {
            steps: blocks.iter().map(Block::n_steps).sum(),
            all: Work::of(blocks.len(), |k| Some(cost(k))),
            largest,
            rest: Work::of(blocks.len(), |k| (!is_largest(k)).then(|| cost(k))),
        }
    }
}

/// `total` work of which a budget splits `splits`, for one column in entries of `L`: split passes take twice their even share, measured at two to four threads (single components, M2 Max) and assumed past them.
fn on_budget(total: usize, splits: usize, threads: usize) -> usize {
    let splits = splits.min(total);
    total - splits + (2 * splits).div_ceil(threads).min(splits)
}

/// One block's work for one column, in entries of `L`.
#[derive(Clone, Copy, Debug)]
struct Cost {
    total: usize,
    /// The part whose passes a budget splits.
    splits: usize,
    /// Cells it takes.
    cells: usize,
}

impl Cost {
    fn of<T: Real, I: Index>(block: &Block<T, I>, order: &Order, k: usize) -> Self {
        let passes = |steps: usize, nnz: usize| STEP_WORK * steps + nnz;
        let splits =
            |e: &BlockElimination<T, I>| passes(e.n_eliminated(), e.nnz()) * e.split_passes() / 2;
        Self {
            total: BLOCK_WORK + passes(block.n_steps(), block.nnz()),
            splits: block.elimination.as_deref().map_or(0, splits),
            cells: block.global_scratch_cells(order.slots(k)),
        }
    }
}

/// Some blocks' work for one column, in entries of `L`.
#[derive(Clone, Copy, Debug, Default)]
struct Work {
    blocks: usize,
    /// Those and the ones left out, which claims pass over.
    slots: usize,
    total: usize,
    /// The part whose passes a budget splits within a block.
    splits: usize,
    /// The most cells one block takes.
    cells: usize,
    /// The most work of one claim, by the binary logarithm of its blocks: large neighbours share one.
    claims: [usize; CLAIM_SIZES],
}

impl Work {
    /// The blocks of `0..n` that `cost` gives, claimed with those it leaves out.
    fn of(n: usize, cost: impl Fn(usize) -> Option<Cost>) -> Self {
        let mut sum = Self {
            slots: n,
            ..Self::default()
        };
        let mut claims = [0; CLAIM_SIZES];
        for k in 0..n {
            let cost = cost(k);
            for (size, (claim, most)) in claims.iter_mut().zip(&mut sum.claims).enumerate() {
                if k.is_multiple_of(1 << size) {
                    *claim = 0;
                }
                *claim += cost.map_or(0, |cost| cost.total);
                *most = (*most).max(*claim);
            }
            if let Some(cost) = cost {
                sum.blocks += 1;
                sum.total += cost.total;
                sum.splits += cost.splits;
                sum.cells = sum.cells.max(cost.cells);
            }
        }
        sum
    }

    /// The busiest thread's work with the blocks at once on `tasks`, and the blocks of a claim that make it least: the heaviest claim, started after an even share of the others, as claims go in the blocks' order (Graham's bound).
    fn at_once(&self, tasks: usize) -> (usize, usize) {
        let sizes = (self.claims.iter().enumerate()).map(|(size, &most)| {
            let claims = self.slots.div_ceil(1 << size).min(self.blocks);
            let before = match claims <= tasks {
                true => 0,
                false => (self.total - most) / tasks,
            };
            (most + before + claims * CLAIM_WORK, 1 << size)
        });
        sizes.min().unwrap_or((self.total, 1))
    }

    /// The blocks at once where that pays, else in turn, where the stack holds `fits` regions of so many cells.
    fn spread(&self, width: usize, threads: usize, fits: impl Fn(usize) -> usize) -> Plan {
        let in_turn = Plan {
            first: None,
            cells: self.cells,
            workers: 1,
            claim: 1,
            longest: on_budget(self.total, self.splits, threads),
        };
        let tasks = threads.min(self.blocks);
        if tasks < 2 {
            return in_turn;
        }
        let tasks = tasks.min(fits(self.cells));
        let (longest, claim) = self.at_once(tasks.max(1));
        let saves = in_turn.longest.saturating_sub(longest);
        // Eight columns take 2.2 to 3.9 times one's time (single components on one thread, M2 Max): the least, so no width spreads for too little.
        let pays = saves.saturating_mul(width + 5) / 6 >= SPREAD_SAVES
            && saves >= self.total / SPREAD_SAVES_PART;
        match pays && tasks > 1 {
            true => Plan {
                workers: tasks,
                claim,
                longest,
                ..in_turn
            },
            false => in_turn,
        }
    }
}

/// The block of the most work, the first of equals.
#[derive(Clone, Copy, Debug)]
struct Largest {
    k: usize,
    cost: Cost,
    /// Vertices its null projections pass over, none unless it floats.
    projects: usize,
}

impl Largest {
    /// Its work for one of `width` columns on the whole budget, its two projections about one entry a vertex each.
    fn alone(&self, width: usize, threads: usize) -> usize {
        let projections = match pass_splits(self.projects * width) {
            true => 2 * self.projects,
            false => 0,
        };
        on_budget(self.cost.total, self.cost.splits + projections, threads)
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
    /// Blocks each of them claims at a time.
    claim: usize,
    /// Work of the busiest thread, for one column.
    longest: usize,
}

impl Plan {
    /// The shorter of the blocks together and the largest before the others, on a stack that holds `fits` regions of so many cells.
    fn of(
        coupled: &Coupled,
        width: usize,
        threads: Threads,
        fits: impl Fn(usize) -> usize,
    ) -> Self {
        let (threads, all) = (threads.tasks(), coupled.all);
        let Some(largest) = coupled.largest.filter(|_| threads > 1) else {
            return Self {
                first: None,
                cells: all.cells,
                workers: 1,
                claim: 1,
                longest: all.total,
            };
        };
        let together = all.spread(width, threads, &fits);
        let rest = coupled.rest.spread(width, threads, &fits);
        let largest_first = Self {
            first: Some(largest),
            longest: largest.alone(width, threads) + rest.longest,
            ..rest
        };
        match largest_first.longest < together.longest {
            true => largest_first,
            false => together,
        }
    }
}

/// Solves every coupled block of `x`, of `n` rows, through `stack`, which holds one region of its [`room`] or more: as many blocks at once as it holds regions, at most the budget's.
pub(super) fn solve_blocks<T: Real, V: Batch<T>>(
    inverse: &ApproxInverse<T>,
    x: &mut [V],
    threads: Threads,
    stack: &mut MemStack,
) {
    let fits = |count| Regions::fitting(stack, cells::<V>(count), threads.tasks()).count();
    let plan = Plan::of(&inverse.coupled, V::WIDTH, threads, fits);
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

    /// The blocks but the first on each of `regions`, claimed as planned, each on its set of `x`.
    fn at_once<T: Real, I: Index, V: Batch<T>, P: inflight::parallel::ListedIndex + Sync>(
        &self,
        blocks: &[Block<T, I>],
        sets: &Partition<P>,
        x: &mut [V],
        regions: Regions,
        stack: &mut MemStack,
    ) {
        let x = Disjoint::new(x, sets);
        let work = |stack: &mut MemStack| {
            for (k, rows) in x.claims(self.claim) {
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
    use inflight::parallel::testing::{assert_pool_independent, in_pool};

    use super::*;
    use crate::input::{BipartiteFactorWidth2, FactorWidth1, Laplacian};
    use crate::MemBuffer;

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
        in_pool(4, || {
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

    /// `copies` of every worker of `p` beside every firm of `q`, then `dust` pairs of 6 workers and 3 firms.
    fn panels(copies: u32, (p, q): (u32, u32), dust: u32) -> ApproxInverse {
        let (mut workers, mut firms) = ((0, vec![]), (0, vec![]));
        let shapes = (0..copies).map(|_| (p, q)).chain((0..dust).map(|_| (6, 3)));
        for (p, q) in shapes {
            for (i, j) in (0..p).flat_map(|i| (0..q).map(move |j| (i, j))) {
                workers.1.push(workers.0 + i);
                firms.1.push(firms.0 + j);
            }
            workers.0 += p;
            firms.0 += q;
        }
        bipartite(workers, firms)
    }

    /// The factor of the pairs of `workers` and `firms`, each its count and the pairs' codes.
    fn bipartite(workers: (u32, Vec<u32>), firms: (u32, Vec<u32>)) -> ApproxInverse {
        let workers = FactorWidth1::<f64>::new(workers.0 as usize, &workers.1).unwrap();
        let firms = FactorWidth1::<f64>::new(firms.0 as usize, &firms.1).unwrap();
        crate::factorize(BipartiteFactorWidth2::new(workers, firms).unwrap()).unwrap()
    }

    /// A 300 by 300 grid whose vertices alternate with those of 3600 paths of 25, so each gathers its cells.
    fn scattered_grid_and_paths() -> ApproxInverse {
        let (mut from, mut to) = (vec![], vec![]);
        for v in 0..90_000 {
            let mut edge = |a: u32, b: u32| {
                from.push(a);
                to.push(b);
            };
            if v % 300 < 299 {
                edge(2 * v, 2 * (v + 1));
            }
            if v + 300 < 90_000 {
                edge(2 * v, 2 * (v + 300));
            }
            if v % 25 < 24 {
                edge(2 * v + 1, 2 * v + 3);
            }
        }
        crate::factorize(Laplacian::new(180_000, &from, &to).unwrap()).unwrap()
    }

    /// The plan of a pool of `threads`, on a stack of any size.
    fn plan_at(factor: &ApproxInverse, width: usize, threads: usize) -> Plan {
        let plan = || Plan::of(&factor.coupled, width, Threads::All, |_| usize::MAX);
        in_pool(threads, plan)
    }

    /// The block solved first and the threads solving the others at once, on four threads.
    fn plan(factor: &ApproxInverse, width: usize) -> (Option<usize>, usize) {
        let plan = plan_at(factor, width, 4);
        (plan.first.map(|first| first.k), plan.workers)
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

    /// A claim of several of them would leave one thread all three.
    #[test]
    fn large_neighbours_are_claimed_apart() {
        let factor = grids([(300, 300); 3].into_iter().chain((0..200).map(|_| (1, 25))));
        let plan = plan_at(&factor, 1, 4);
        assert_eq!((plan.workers, plan.claim), (4, 1));
        let largest = plan_at(&grids([(300, 300)]), 1, 1).longest;
        assert!(plan.longest < 2 * largest);
    }

    /// Claims of two of the eight others are five, not four: one thread takes two.
    #[test]
    fn claims_pass_over_the_block_solved_first() {
        let cost = |total| Cost {
            total,
            splits: 0,
            cells: 0,
        };
        let rest = Work::of(9, |k| (k != 0).then(|| cost(100_000)));
        assert_eq!((rest.blocks, rest.slots), (8, 9));
        assert!(rest.at_once(4).0 > 250_000);
    }

    /// Both passes of each split into twice an even share: no gain in turn on two threads, all of it at once.
    #[test]
    fn split_passes_count_by_the_budget() {
        let two = panels(2, (3000, 50), 0);
        assert_eq!(plan_at(&two, 1, 2).workers, 2);
        assert_eq!(plan_at(&two, 1, 4).workers, 1);
    }

    /// Sixteen entries a firm or fewer keep the forward serial, so only the backward splits.
    #[test]
    fn a_serial_forward_does_not_count_as_split() {
        // 70,000 workers of two firms each, the firms a ring.
        let eliminated = |firms: u32| {
            let workers = (0..140_000).map(|e| e / 2).collect();
            let codes = (0..140_000).map(|e| (e / 2 + e % 2) % firms).collect();
            let factor = bipartite((70_000, workers), (firms, codes));
            factor.coupled.all.splits
        };
        assert_eq!(eliminated(4_000), 2 * eliminated(9_000));
    }

    /// A star's passes and projections together pass its whole work.
    #[test]
    fn a_split_star_plans_no_less_than_nothing() {
        let star = panels(1, (140_000, 1), 2000);
        for threads in [2, 3, 4, 12] {
            let plan = plan_at(&star, 8, threads);
            assert!(plan.longest > 0 && plan.longest <= star.coupled.all.total);
        }
    }

    /// One region of the grid's cells holds many of the paths'.
    #[test]
    fn a_stack_for_one_thread_still_spreads_the_small() {
        let factor = scattered_grid_and_paths();
        let one = room(&factor, 1, Threads::ONE).size_bytes();
        let fits = |cells| one / (size_of::<f64>() * cells);
        let plan = in_pool(4, || Plan::of(&factor.coupled, 1, Threads::All, fits));
        assert_eq!(
            (plan.first.map(|first| first.k), plan.workers),
            (Some(0), 4)
        );
    }

    #[test]
    fn every_plan_solves_to_one_threads_bits() {
        for factor in [
            two_unequal(),
            paths_then_a_grid(),
            scattered_grid_and_paths(),
            panels(3, (3000, 50), 200),
        ] {
            let row = |i: usize| std::array::from_fn(|j| ((i * 7919 + j * 31) % 1009) as f64);
            let b: Vec<[f64; 8]> = (0..factor.n()).map(row).collect();
            assert_pool_independent(|| {
                // Its full scratch, then one thread's, which other plans fit.
                [Threads::All, Threads::ONE].map(|held| {
                    let mut x = b.clone();
                    let mut cells = MemBuffer::new(factor.scratch(8, held));
                    let stack = MemStack::new(&mut cells);
                    factor.apply_with(&mut x[..], Threads::All, stack).unwrap();
                    x.into_iter()
                        .map(|row| row.map(f64::to_bits))
                        .collect::<Vec<_>>()
                })
            });
        }
    }
}
