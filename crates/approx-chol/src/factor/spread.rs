//! A solve's budget spread over the coupled blocks by size: a block past the budget's share of the work on the whole budget, one after another, the rest at once when their work pays for waking the pool, one thread each.

use inflight::pack::ParallelPacks;
use inflight::parallel::{Disjoint, Partition, Regions};

use super::apply::PACKING;
use super::{ApproxInverse, Block};
use crate::order::Order;
use crate::{Batch, Index, MemStack, Real, StackReq, Threads};

/// Steps of the blocks within the budget's share below which they stay on the calling thread: waking the pool cost ~20 µs per apply, and at 3,840–6,336 steps four threads at best broke even.
const SPREAD_STEPS: usize = 8192;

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

/// What a solve at a budget takes from the stack, per pack width.
pub(super) struct Room {
    /// Per right-hand side, the most a block past the budget's share takes alone.
    alone: StackReq,
    /// Per right-hand side, the most one of the others takes, on each thread solving them at once.
    region: StackReq,
    /// Threads solving the others at once.
    regions: usize,
}

impl Room {
    pub(super) fn of<T: Real>(inverse: &ApproxInverse<T>, threads: Threads) -> Self {
        Spread::of(inverse, threads).room(inverse)
    }

    /// A pack of `width` right-hand sides, solved where it is.
    pub(super) fn pack(&self, width: usize) -> StackReq {
        let regions = self.region.array(width).array(self.regions);
        self.alone.array(width).or(regions)
    }
}

/// How a block of `columns` spends `threads`: its packs at once, at most `most`, where that leaves the longest thread fewer steps than one after another, each over the whole budget.
pub(super) fn packs<T: Real>(
    inverse: &ApproxInverse<T>,
    columns: usize,
    threads: Threads,
    most: usize,
) -> ParallelPacks<impl Fn(usize, Threads) -> StackReq + '_> {
    let packs = PACKING.packs(columns).len();
    let steps = inverse.coupled.all.steps;
    let at_once = || steps.saturating_mul(packs.div_ceil(threads.tasks().min(most)));
    let in_turn = || packs.saturating_mul(Spread::of(inverse, threads).longest(inverse));
    let pays = packs > 1 && steps.saturating_mul(columns) >= AT_ONCE_STEPS && at_once() < in_turn();
    ParallelPacks::new(PACKING, threads, |width, threads| {
        Room::of(inverse, threads).pack(width)
    })
    .with_max_packs(if pays { most } else { 1 })
}

/// Every coupled block summed, and the most steps one takes.
#[derive(Clone, Copy, Debug)]
pub(super) struct Coupled {
    pub(super) all: Small,
    most_steps: usize,
}

impl Coupled {
    pub(super) fn of<T: Real, I: Index>(blocks: &[Block<T, I>], order: &Order) -> Self {
        let (mut all, mut most_steps) = (Small::default(), 0);
        for (k, block) in blocks.iter().enumerate() {
            let steps = block.n_steps();
            all.add(steps, block.global_scratch_cells(order.slots(k)));
            most_steps = most_steps.max(steps);
        }
        Self { all, most_steps }
    }
}

/// How a solve at a budget runs the coupled blocks.
struct Spread {
    /// Threads at a time: the budget's, at most the pool's and one per block.
    tasks: usize,
    within: Within,
}

/// Which blocks run within the budget's share, the rest alone.
enum Within {
    /// Every block, summed at build.
    All(Small),
    /// Those of at most these steps.
    Share(usize),
}

/// Some blocks summed: their steps and the most cells one takes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Small {
    pub(super) steps: usize,
    /// The most cells one of them takes.
    cells: usize,
}

impl Small {
    fn add(&mut self, steps: usize, cells: usize) {
        self.steps += steps;
        self.cells = self.cells.max(cells);
    }
}

impl Spread {
    fn of<T: Real>(inverse: &ApproxInverse<T>, threads: Threads) -> Self {
        let blocks = on!(&inverse.blocks, blocks => blocks.len());
        let tasks = threads.tasks().min(blocks).max(1);
        let Coupled { all, most_steps } = inverse.coupled;
        let share = all.steps / tasks;
        let within = match most_steps > share {
            true => Within::Share(share),
            false => Within::All(all),
        };
        Self { tasks, within }
    }

    /// The solve's room on the stack: the most a block running alone takes, and regions of the most another one takes, one per thread when they run at once.
    fn room<T: Real>(&self, inverse: &ApproxInverse<T>) -> Room {
        let mut alone = 0;
        let small = on!(&inverse.blocks, blocks => self.split(blocks, &inverse.order, |k, block| {
            alone = alone.max(block.global_scratch_cells(inverse.order.slots(k)));
        }));
        Room {
            alone: cells::<T>(alone),
            region: cells::<T>(small.cells),
            regions: self.workers(&small),
        }
    }

    /// Hands each block past the share to `alone` with its index, in order, and sums the others.
    fn split<T: Real, I: Index>(
        &self,
        blocks: &[Block<T, I>],
        order: &Order,
        mut alone: impl FnMut(usize, &Block<T, I>),
    ) -> Small {
        if let Within::All(small) = self.within {
            return small;
        }
        let mut small = Small::default();
        for (k, block) in blocks.iter().enumerate() {
            match self.within(block) {
                true => small.add(block.n_steps(), block.global_scratch_cells(order.slots(k))),
                false => alone(k, block),
            }
        }
        small
    }

    /// Whether a block runs within the budget's share.
    fn within<T: Real, I: Index>(&self, block: &Block<T, I>) -> bool {
        match self.within {
            Within::All(_) => true,
            Within::Share(share) => block.n_steps() <= share,
        }
    }

    /// The steps one pack's solve takes on its busiest thread: the blocks past the share one after another, then a thread's part of the others.
    fn longest<T: Real>(&self, inverse: &ApproxInverse<T>) -> usize {
        let small = on!(&inverse.blocks, blocks => self.split(blocks, &inverse.order, |_, _| ()));
        inverse.coupled.all.steps - small.steps + small.steps.div_ceil(self.workers(&small))
    }

    /// Threads solving the blocks within the share at once: one where their work does not pay for waking the pool.
    fn workers(&self, small: &Small) -> usize {
        match small.steps >= SPREAD_STEPS {
            true => self.tasks,
            false => 1,
        }
    }
}

/// Solves every coupled block of `x`, of `n` rows, through `stack`, which holds one region of its [`room`](Spread::room) or more: as many blocks within the share at once as it holds regions, at most the budget's threads.
pub(super) fn solve_blocks<T: Real, V: Batch<T>>(
    inverse: &ApproxInverse<T>,
    x: &mut [V],
    threads: Threads,
    stack: &mut MemStack,
) {
    let spread = Spread::of(inverse, threads);
    on!(&inverse.blocks, blocks => spread.solve(blocks, &inverse.order, x, threads, stack));
}

impl Spread {
    fn solve<T: Real, I: Index, V: Batch<T>>(
        &self,
        blocks: &[Block<T, I>],
        order: &Order,
        x: &mut [V],
        threads: Threads,
        stack: &mut MemStack,
    ) {
        let small = self.split(blocks, order, |k, block| {
            block.solve_global(order, k, x, threads, stack);
        });
        let region = cells::<V>(small.cells);
        let regions = Regions::fitting(stack, region, self.workers(&small));
        if regions.count() < 2 {
            for (k, block) in blocks.iter().enumerate() {
                if self.within(block) {
                    block.solve_global(order, k, x, threads, stack);
                }
            }
            return;
        }
        on!(&order.sets, sets => self.at_once(blocks, sets, x, regions, stack));
    }

    /// The blocks within the share on each of `regions`, a few claims per region, each on its set of `x`.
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
                    Some(block) if self.within(block) => {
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
}
