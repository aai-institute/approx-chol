//! A solve's budget spread over the coupled blocks by their work: all at once, one thread each, or the largest first on the whole budget where its own passes split and that ends sooner; one after another where neither pays for waking the pool.

use inflight::pack::ParallelPacks;
use inflight::parallel::{Disjoint, Partition, Regions};

use super::apply::PACKING;
use super::block_elimination::BlockElimination;
use super::{ApproxInverse, Block};
use crate::order::Order;
use crate::{pass_splits, Batch, Held, Index, MemStack, Real, StackReq, Threads};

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

/// Threads past which split passes end no sooner: single panels of 100,000 and 1M workers ran 1.2–1.5x on two threads, 1.4–1.9x on four, 1.2–2.1x on six and eight (one and eight columns, medians, M2 Max).
const SPLIT_THREADS: usize = 4;

/// Claims per thread at least, unless blocks run out or claims reach [`CLAIM_LEAST`], so unequal ones even out.
const CLAIMS_PER_THREAD: usize = 16;

/// The least work a claim aims for, eight times what claiming takes with four threads at it, about 50 ns (M2 Max): many threads would otherwise mostly claim.
const CLAIM_LEAST: usize = 320;

/// Heaviest blocks whose own work an estimate looks at; the others count only in sums.
const HEAVIEST: usize = 16;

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
    let plan = Plan::of(&inverse.coupled, width, threads.tasks(), |_| usize::MAX);
    let first = cells::<T>(plan.first.map_or(0, |first| first.cost.cells)).array(width);
    let region = cells::<T>(plan.cells).array(width);
    first.or(region.array(plan.workers))
}

/// How a block of `columns` spends `threads`: its first packs at once, at most `most`, each on its share of the budget, and the rest in turn, each on all of it.
pub(super) fn packs<T: Real>(
    inverse: &ApproxInverse<T>,
    columns: usize,
    threads: Threads,
    most: usize,
) -> ParallelPacks<impl Fn(usize, Threads) -> StackReq + '_> {
    ParallelPacks::new(PACKING, threads, |width, threads| {
        room(inverse, width, threads)
    })
    .with_max_packs(most)
    .with_first_packs(first_at_once(inverse, columns, threads, most))
}

/// How many of the first packs of `columns` to solve at once, at most `most` at a time, so the block ends soonest: none unless they save the part that pays for a region each, and fewer only where they save that much more, or an eighth of the time left.
fn first_at_once<T: Real>(
    inverse: &ApproxInverse<T>,
    columns: usize,
    threads: Threads,
    most: usize,
) -> usize {
    let mut packs = PACKING.packs(columns);
    let count = packs.len();
    let (Some(full), Some(last)) = (packs.next(), packs.next_back()) else {
        return 0;
    };
    if most < 2 || inverse.coupled.steps.saturating_mul(columns) < AT_ONCE_STEPS {
        return 0;
    }
    // The pool is asked only where two packs could share it.
    let tasks = threads.tasks();
    let round = most.min(tasks).min(count);
    if round < 2 {
        return 0;
    }
    // A pack is solved on its budget but copied by one thread, a cell in and out for about an entry's work.
    let price = |(width, filled): (usize, usize), threads| {
        let plan = Plan::of(&inverse.coupled, width, threads, |_| usize::MAX);
        of_width(plan.longest, width).saturating_add(inverse.n().saturating_mul(filled))
    };
    let (full_alone, last_alone) = (price(full, tasks), price(last, tasks));
    // Every pack but the last is full.
    let in_turn = |packs: usize| match packs == count {
        true => (packs - 1)
            .saturating_mul(full_alone)
            .saturating_add(last_alone),
        false => packs.saturating_mul(full_alone),
    };
    let at_once = |packs: usize| {
        // As `ParallelPacks` shares it.
        let at_a_time = packs.min(round);
        (packs.div_ceil(at_a_time)).saturating_mul(price(full, tasks / at_a_time))
    };
    // From the most packs down, so near-ties keep more at once: all, all whole rounds, then the most packs that get each share of the budget.
    let more = [count, count / round * round]
        .into_iter()
        .filter(|&packs| packs > round);
    let one_round = (2..=round)
        .rev()
        .filter(|&k| k == round || tasks / k > tasks / (k + 1));
    // Of many packs, a part of their work in turn outweighs a whole round, so an eighth of the time left is enough too. Less is not: 38 splits the price put 6 to 15% ahead took 0.99 of the time in the median (four threads, M2 Max).
    let total = in_turn(count);
    let (_, first) = more.chain(one_round).fold((0, 0), |(saved, first), packs| {
        let alone = in_turn(packs);
        let saves = alone.saturating_sub(at_once(packs));
        let part = alone.min((total - saved).saturating_mul(2)) / SPREAD_SAVES_PART;
        match saves.saturating_sub(saved) > part {
            true => (saves, packs),
            false => (saved, first),
        }
    });
    first
}

/// The coupled blocks summed at build, so no solve walks them all to plan.
#[derive(Clone, Debug)]
pub(super) struct Coupled {
    pub(super) steps: usize,
    all: Work,
    largest: Option<Largest>,
    /// All but the largest.
    rest: Work,
    /// The work of the blocks before each, then of all, which cuts claims.
    sums: Box<[usize]>,
}

impl Held for Coupled {
    fn held(&self) -> usize {
        self.sums.held() + self.all.held() + self.rest.held()
    }
}

impl Coupled {
    pub(super) fn of<T: Real, I: Index>(blocks: &[Block<T, I>], order: &Order) -> Self {
        let cost = |(k, block)| Cost::of(block, order, k);
        let costs: Vec<Cost> = blocks.iter().enumerate().map(cost).collect();
        let largest = (0..blocks.len())
            .max_by_key(|&k| (costs[k].total, std::cmp::Reverse(k)))
            .map(|k| Largest {
                k,
                cost: costs[k],
                projects: match blocks[k].cholesky.singular() {
                    true => order.slots(k).len(),
                    false => 0,
                },
            });
        let is_largest = |k| largest.is_some_and(|largest| largest.k == k);
        let others = (0..blocks.len()).filter(|&k| !is_largest(k));
        let mut sums = Vec::with_capacity(blocks.len() + 1);
        sums.push(0);
        sums.extend(costs.iter().scan(0, |sum, cost| {
            *sum += cost.total;
            Some(*sum)
        }));
        Self {
            steps: blocks.iter().map(Block::n_steps).sum(),
            all: Work::of(costs.iter().copied()),
            largest,
            rest: Work::of(others.map(|k| costs[k])),
            sums: sums.into(),
        }
    }

    /// Blocks from `k` on of at most `work` together.
    fn within(&self, k: usize, work: usize) -> usize {
        let most = self.sums[k] + work;
        self.sums[k + 1..].partition_point(|&sum| sum <= most)
    }
}

/// `width` columns' work where one's is `work`: eight take 2.2 to 3.9 times one's time (single components on one thread, M2 Max), here the least.
fn of_width(work: usize, width: usize) -> usize {
    work.saturating_mul(width + 5) / 6
}

/// `total` work of which a budget splits `splits`, for one column in entries of `L`: split passes take twice their even share on up to [`SPLIT_THREADS`].
fn on_budget(total: usize, splits: usize, threads: usize) -> usize {
    let splits = splits.min(total);
    total - splits
        + (2 * splits)
            .div_ceil(threads.min(SPLIT_THREADS))
            .min(splits)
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
#[derive(Clone, Debug, Default)]
struct Work {
    blocks: usize,
    total: usize,
    /// The part whose passes a budget splits within a block.
    splits: usize,
    /// The most cells one block takes.
    cells: usize,
    /// Each block of more work than every one after it, by the work before it and its own: only they, or the last claim, can end last. Their works fall, so there are at most about `√(2·total)`.
    outlasting: Vec<(usize, usize)>,
    /// The [`HEAVIEST`] blocks from the most work down, by the work before each and its own.
    heaviest: Vec<(usize, usize)>,
}

impl Held for Work {
    fn held(&self) -> usize {
        self.outlasting.held() + self.heaviest.held()
    }
}

impl Work {
    fn of(costs: impl Iterator<Item = Cost>) -> Self {
        let mut sum = Self::default();
        for cost in costs {
            let outlasting = &mut sum.outlasting;
            outlasting.truncate(outlasting.partition_point(|&(_, work)| work > cost.total));
            outlasting.push((sum.total, cost.total));
            let heaviest = &mut sum.heaviest;
            let place = heaviest.partition_point(|&(_, work)| work >= cost.total);
            if place < HEAVIEST {
                heaviest.truncate(HEAVIEST - 1);
                heaviest.insert(place, (sum.total, cost.total));
            }
            sum.blocks += 1;
            sum.total += cost.total;
            sum.splits += cost.splits;
            sum.cells = sum.cells.max(cost.cells);
        }
        sum.outlasting.shrink_to_fit();
        sum.heaviest.shrink_to_fit();
        sum
    }

    /// The most work a claim holds on `tasks`, unless it is one block's.
    fn claim(&self, tasks: usize) -> usize {
        (self.total / (tasks * CLAIMS_PER_THREAD)).max(CLAIM_LEAST)
    }

    /// The most work a thread does until the last ends, with the blocks at once on `tasks`: claims go in the blocks' order, each of one block or at most [`claim`](Self::claim).
    fn at_once(&self, tasks: usize) -> usize {
        let claim = self.claim(tasks);
        let end = |&(before, work): &(usize, usize)| self.starts(before, tasks) + work.max(claim);
        // Of the blocks within a claim only the last can end last.
        let heavier = (self.outlasting).partition_point(|&(_, work)| work > claim);
        let ends = self.outlasting[..heavier]
            .iter()
            .chain(self.outlasting.last());
        ends.map(end).max().unwrap_or(0)
    }

    /// The latest a block with `before` work ahead of it starts on `tasks`. No thread idles until then, so at most at an even share of `before`; and where the heaviest `j` ahead keep a thread each, at most at an even share of what is left on the other `tasks - j`.
    fn starts(&self, before: usize, tasks: usize) -> usize {
        if self.blocks <= tasks {
            return 0;
        }
        let ahead = (self.heaviest.iter()).filter(|&&(start, _)| start < before);
        let (mut latest, mut left) = (before / tasks, before);
        for (others, &(_, work)) in (1..tasks).rev().zip(ahead) {
            left -= work;
            latest = latest.min(left / others);
        }
        latest
    }

    /// The blocks at once where that pays, else in turn, where the stack holds `fits` regions of so many cells.
    fn spread(&self, width: usize, threads: usize, fits: impl Fn(usize) -> usize) -> Plan {
        let in_turn = Plan {
            first: None,
            cells: self.cells,
            workers: 1,
            claim: 0,
            longest: on_budget(self.total, self.splits, threads),
        };
        let tasks = threads.min(self.blocks).min(fits(self.cells));
        let pays = |longest| {
            let saves = in_turn.longest.saturating_sub(longest);
            of_width(saves, width) >= SPREAD_SAVES && saves >= self.total / SPREAD_SAVES_PART
        };
        // An even share first, the least any claims end at: small solves skip the walk.
        if tasks < 2 || !pays(self.total / tasks) {
            return in_turn;
        }
        let longest = self.at_once(tasks);
        match pays(longest) {
            true => Plan {
                workers: tasks,
                claim: self.claim(tasks),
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
    /// The most work each of them claims at a time, unless one block's.
    claim: usize,
    /// Work of the busiest thread, for one column.
    longest: usize,
}

impl Plan {
    /// The shorter of the blocks together and the largest before the others, on a stack that holds `fits` regions of so many cells.
    fn of(coupled: &Coupled, width: usize, threads: usize, fits: impl Fn(usize) -> usize) -> Self {
        let all = &coupled.all;
        let together = all.spread(width, threads, &fits);
        let Some(largest) = coupled.largest.filter(|_| threads > 1) else {
            return together;
        };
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
    let tasks = threads.tasks();
    let fits = |count| Regions::fitting(stack, cells::<V>(count), tasks).count();
    let plan = Plan::of(&inverse.coupled, V::WIDTH, tasks, fits);
    on!(&inverse.blocks, blocks => plan.solve(blocks, inverse, x, threads, stack));
}

impl Plan {
    fn solve<T: Real, I: Index, V: Batch<T>>(
        &self,
        blocks: &[Block<T, I>],
        inverse: &ApproxInverse<T>,
        x: &mut [V],
        threads: Threads,
        stack: &mut MemStack,
    ) {
        let (order, coupled) = (&inverse.order, &inverse.coupled);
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
        on!(&order.sets, sets => self.at_once(blocks, coupled, sets, x, regions, stack));
    }

    fn solves_first(&self, k: usize) -> bool {
        self.first.is_some_and(|first| first.k == k)
    }

    /// The blocks but the first on each of `regions`, claimed as planned, each on its set of `x`.
    fn at_once<T: Real, I: Index, V: Batch<T>, P: inflight::parallel::ListedIndex + Sync>(
        &self,
        blocks: &[Block<T, I>],
        coupled: &Coupled,
        sets: &Partition<P>,
        x: &mut [V],
        regions: Regions,
        stack: &mut MemStack,
    ) {
        let x = Disjoint::new(x, sets);
        let work = |stack: &mut MemStack| {
            for (k, rows) in x.claims_by(|k| coupled.within(k, self.claim)) {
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

    /// How many first packs of `columns` a pool of `threads` solves at once, on a stack that holds `most`.
    fn first(factor: &ApproxInverse, columns: usize, threads: usize, most: usize) -> usize {
        in_pool(threads, || {
            first_at_once(factor, columns, Threads::All, most)
        })
    }

    /// Two dense blocks keep two of four threads busy in turn, so two packs at once, on two threads each, take half as long.
    #[test]
    fn packs_at_once_count_their_share_of_the_budget() {
        let two = panels(2, (3000, 100), 0);
        assert_eq!(first(&two, 16, 4, 2), 2);
    }

    /// Blocks that keep every thread busy still leave copying a pack to one, which two full packs share; one column more than a pack copies too little.
    #[test]
    fn packs_at_once_share_the_copying() {
        let paths = grids([(1, 25); 2000]);
        assert_eq!([9, 16].map(|columns| first(&paths, columns, 4, 2)), [0, 2]);
    }

    /// Three grids keep three threads busy in turn, so three packs run at once only where the stack holds them all; one keeps a single thread busy, so two at a time already pay.
    #[test]
    fn packs_run_at_once_only_where_as_many_as_the_stack_holds_pay() {
        let at_once = |blocks| {
            let factor = grids(vec![(64, 64); blocks]);
            [2, 3].map(|most| first(&factor, 24, 3, most))
        };
        assert_eq!(at_once(3), [0, 3]);
        assert_eq!(at_once(1), [3, 3]);
    }

    /// A pack more than a round of them is solved after the others, not instead of them at once.
    #[test]
    fn a_pack_too_many_leaves_the_others_at_once() {
        let four = grids([(100, 100); 4]);
        let first = |columns| first(&four, columns, 4, usize::MAX);
        assert_eq!([16, 17, 32, 33].map(first), [2, 2, 4, 4]);
    }

    /// Nine packs on four threads are two rounds and a pack of three columns after them, not a third round for it.
    #[test]
    fn a_pack_too_many_after_several_rounds_leaves_them_too() {
        assert_eq!(first(&grids([(300, 300)]), 67, 4, usize::MAX), 8);
        assert_eq!(first(&grids([(64, 64)]), 25, 3, usize::MAX), 3);
    }

    /// Wider blocks solve as many packs at once as narrower ones, but for rare close calls, so a stack for the wider serves both.
    #[test]
    fn scratch_grows_with_the_columns() {
        let uneven = panels(3, (3000, 100), 200);
        for factor in [uneven, grids([(1, 25); 2000]), grids([(100, 100); 4])] {
            for threads in [2, 3, 4] {
                in_pool(threads, || {
                    let bytes = |columns| factor.scratch(columns, Threads::All).size_bytes();
                    let sizes: Vec<usize> = (0..=70).map(bytes).collect();
                    assert!(sizes.is_sorted(), "{threads} threads: {sizes:?}");
                });
            }
        }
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

    /// The plan on `threads`, on a stack of any size.
    fn plan_at(factor: &ApproxInverse, width: usize, threads: usize) -> Plan {
        Plan::of(&factor.coupled, width, threads, |_| usize::MAX)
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
    fn large_neighbours_are_claimed_apart_and_small_ones_together() {
        let factor = grids(
            [(300, 300); 3]
                .into_iter()
                .chain((0..2000).map(|_| (1, 25))),
        );
        let plan = plan_at(&factor, 1, 4);
        let claim = |k| factor.coupled.within(k, plan.claim);
        assert_eq!((plan.workers, [0, 1, 2].map(claim)), (4, [0; 3]));
        assert!(claim(3) > 50, "{}", claim(3));
        let largest = plan_at(&grids([(300, 300)]), 1, 1).longest;
        assert!(plan.longest < 2 * largest);
    }

    fn serial(total: usize) -> Cost {
        Cost {
            total,
            splits: 0,
            cells: 0,
        }
    }

    /// When the last of `tasks` threads ends, the first free one claiming the next blocks of at most `claim` work.
    fn last_end(coupled: &Coupled, claim: usize, tasks: usize, first: Option<usize>) -> usize {
        let work = |k: usize| coupled.sums[k + 1] - coupled.sums[k];
        let (mut ends, mut k) = (vec![0; tasks], 0);
        while k + 1 < coupled.sums.len() {
            let held = k..k + coupled.within(k, claim).max(1);
            k = held.end;
            let others = held.filter(|&k| Some(k) != first);
            *ends.iter_mut().min().unwrap() += others.map(work).sum::<usize>();
        }
        ends.into_iter().max().unwrap()
    }

    /// No order of heavy and light blocks ends after the estimate, and heavy blocks with a thread each count once.
    #[test]
    fn at_once_bounds_the_claims_in_order() {
        for heavy in [[0, 1, 2], [997, 998, 999], [5, 338, 671], [400, 401, 402]] {
            let work = |k: usize| match heavy.contains(&k) {
                true => 100_000 + k,
                false => 50 + k % 13,
            };
            let coupled = Coupled {
                steps: 0,
                all: Work::of((0..1000).map(|k| serial(work(k)))),
                largest: None,
                rest: Work::default(),
                sums: (0..=1000).map(|k| (0..k).map(work).sum()).collect(),
            };
            let all = &coupled.all;
            let light = all.total - heavy.map(work).iter().sum::<usize>();
            // The most of them claim the least.
            for tasks in [2, 3, 4, 12, 128] {
                let last = last_end(&coupled, all.claim(tasks), tasks, None);
                let estimate = all.at_once(tasks);
                assert!(last <= estimate, "{last} past {estimate}");
                // Past three threads each heavy block has its own.
                assert!(tasks <= 3 || estimate <= 101_000 + light);
            }
        }
    }

    /// Both passes of each split into twice an even share: no gain in turn on two threads, all of it at once.
    #[test]
    fn split_passes_count_by_the_budget() {
        let two = panels(2, (3000, 50), 0);
        assert_eq!(plan_at(&two, 1, 2).workers, 2);
        assert_eq!(plan_at(&two, 1, 4).workers, 1);
    }

    /// Three at once take a third of the work, in turn half of it on any budget past three threads.
    #[test]
    fn split_passes_gain_nothing_past_four_threads() {
        let three = panels(3, (3000, 50), 0).coupled.all;
        let workers = |threads| three.spread(1, threads, |_| usize::MAX).workers;
        assert_eq!([4, 8, 12].map(workers), [3; 3]);
    }

    /// More than an estimate knows apart, each on a thread of its own.
    #[test]
    fn blocks_with_a_thread_each_start_at_once() {
        let work = Work::of(std::iter::repeat_n(serial(100_000), 2 * HEAVIEST));
        assert_eq!(work.at_once(2 * HEAVIEST), 100_000);
    }

    /// Claims are cut from all blocks' sums, the one solved first among them, and end by the others' estimate.
    #[test]
    fn claims_pass_over_the_block_solved_first() {
        let paths = || (0..1000).map(|_| (1, 25));
        let factor = grids(paths().chain([(300, 300)]).chain(paths()));
        let (coupled, plan) = (&factor.coupled, plan_at(&factor, 8, 4));
        let first = plan.first.unwrap().k;
        let last = last_end(coupled, plan.claim, 4, Some(first));
        assert_eq!((first, plan.workers), (1000, 4));
        assert!(last <= coupled.rest.at_once(4));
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
        let plan = Plan::of(&factor.coupled, 1, 4, fits);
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
