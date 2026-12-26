//! Each irreducible block as an optional block elimination `L` and a Cholesky of what it leaves: `A_c⁺ ≈ P F L⁻ᵀ diag(D_e⁻¹, S⁺) L⁻¹ F P`, `P` projecting out `F·1` when the block floats, else `I`.

mod apply;
mod block_elimination;
mod cholesky;
mod clique_tree;
mod config;
mod header;
mod schur;
mod sdd;
mod sign;
#[cfg(feature = "serde")]
mod wire;

use std::ops::Range;

use rand::rngs::Xoshiro256PlusPlus;
use rand::SeedableRng;

pub use apply::ApplyError;
pub use build::{
    factorize, factorize_complement, factorize_with, Complement, FormedComplement,
    ReducedComponent, Sgdd,
};
pub use config::{Config, CoverSurplus, FrustratedRoute, Sampling, SchurMode};
pub use header::{Header, HeaderMismatch, Scalar};
pub use inflight::pack::{ColumnMajor, Columns, LayoutError, MatrixMut};

#[cfg(feature = "serde")]
use crate::order::Segment;
use crate::order::{on_claimed, Order, Slots};
use crate::sgdd::{BlockComplement, Congruence, CoupledBlock, IrreducibleBlock, Packed, Report};
use crate::storage::OffDiagonal;
use crate::{Batch, Build, Index, MemStack, Real, StackReq, Stage, Threads};
use crate::{Clamp, Held, Indexed};
use apply::{Stack, PACKING};
use block_elimination::BlockElimination;
use cholesky::{Cholesky, Workspace};
use inflight::{Interruption, Scope};
use schur::BipartiteBlock;
use sdd::{Route, Sdd};

/// `log₂` of the multiply-adds a block elimination's task carries, below which a split costs more than it saves.
const MULTIPLY_ADD_GRAIN_BITS: u32 = 17;

/// Block-diagonal approximate inverse of the factored matrix, `A` or its [complement](crate::factorize_complement) numbered by the kept side: one [`Component`] per irreducible block of `A`.
#[derive(Clone, Debug)]
pub struct ApproxInverse<T = f64> {
    order: Order,
    blocks: Blocks<T>,
    /// Each lone vertex's whole factor `1/σ`, in the order `order` lists them ahead of the dead ones.
    inverse_pivots: Box<[T]>,
    coupled: Coupled,
}

/// Every coupled block's factor, block `k` on `order`'s set `k`.
pub(crate) type Blocks<T> = Indexed<Box<[Block<T, u32>]>, Box<[Block<T, u64>]>>;

impl<T> From<Box<[Block<T, u32>]>> for Blocks<T> {
    fn from(blocks: Box<[Block<T, u32>]>) -> Self {
        Self::U32(blocks)
    }
}

impl<T> From<Box<[Block<T, u64>]>> for Blocks<T> {
    fn from(blocks: Box<[Block<T, u64>]>) -> Self {
        Self::U64(blocks)
    }
}

mod build;
mod spread;
#[cfg(test)]
pub(crate) mod testing;
use spread::Coupled;

impl<T: Real> ApproxInverse<T> {
    /// Factors every coupled summand in parallel, each keyed by its vertices once they are `order`'s.
    ///
    /// It takes `packed` for memory, as LAPACK's `DPOTRF` gives up `A` to its factor ("On exit, … the factor U or L", LAPACK 3.12 reference documentation), though not in place: each summand is moved into its task, and what its factor does not keep (all but its congruence) is freed once it is factored, so no factored block's input is held beside the factor. With many blocks the peak stays near the larger of the reduction's bytes and the factor's: `tests/factor_frees_its_input.rs` holds it within a quarter of the smaller for [`Sgdd`] and [`Complement`], whose blocks factor through the same path a [`FormedComplement`](build::FormedComplement)'s do, where inputs held to the end would add all of it. One large block's peak is its elimination's.
    ///
    /// `scope` may stop it before a block, as [`Stage::block`] checks, and counts each block's vertices as its approximate elimination passes each pivot check and in full once it is factored, which the scope hears a step at a time; an interrupted build frees what it factored.
    pub(crate) fn build<I: Index, B: Summand<T, I>>(
        packed: Packed<B, T>,
        config: &Config,
        threads: Threads,
        scope: &Scope<'_, Build>,
    ) -> Result<Self, Interruption>
    where
        Blocks<T>: From<Box<[Block<T, I>]>>,
    {
        let Packed {
            order,
            coupled,
            pivots,
        } = packed;
        Stage::counting(scope, threads, order.n(), |stage| {
            let inverse_pivots = pivots.iter().map(|&pivot| T::one() / pivot).collect();
            let workspace = || Workspace::new(config.sampling.copies());
            let factored =
                threads
                    .schedule(1)
                    .map_init(workspace, coupled, |reused, k, block, nested| {
                        let slots = order.slots(k);
                        stage.block(slots.len(), |stage| {
                            block.factor(slots, config, stage.on(nested), reused)
                        })
                    });
            let factored = factored.into_iter().collect::<Result<Box<[_]>, _>>()?;
            Ok(Self::new(order, Blocks::from(factored), inverse_pivots))
        })
    }

    fn new(order: Order, blocks: Blocks<T>, inverse_pivots: Box<[T]>) -> Self {
        let coupled = on!(&blocks, blocks => Coupled::of(blocks, &order));
        Self {
            order,
            blocks,
            inverse_pivots,
            coupled,
        }
    }

    /// Dimension of the factored matrix.
    pub fn n(&self) -> usize {
        self.order.n()
    }

    /// Total elimination steps: every slot but a floating block's gauge, whichever arm factored it.
    pub fn n_steps(&self) -> usize {
        self.coupled.steps + self.inverse_pivots.len()
    }

    /// Entries of `L` stored over every component, its diagonal included, counted as scipy's `nnz` counts stored values: a dense factor's whole packed triangle, explicit zeros too, an approximate one's steps and their neighbors, eliminated rows with their pivots, and an isolated vertex's pivot.
    pub fn nnz(&self) -> usize {
        self.coupled.nnz + self.inverse_pivots.len()
    }

    /// Bytes the factor holds, itself and every allocation it owns, each by the size it was asked for.
    pub fn bytes(&self) -> usize {
        let Self {
            order,
            blocks,
            inverse_pivots,
            coupled,
        } = self;
        let blocks =
            on!(blocks, each => size_of_val(&**each) + each.iter().map(Held::held).sum::<usize>());
        size_of::<Self>() + order.held() + blocks + inverse_pivots.held() + coupled.held()
    }

    /// One per irreducible block of `A` the factored matrix meets, coupled blocks by their component's lowest vertex in the input's numbering, then isolated vertices; dead vertices are in none.
    pub fn components(&self) -> impl ExactSizeIterator<Item = Component<'_, T>> {
        let components = self.coupled_blocks() + self.inverse_pivots.len();
        (0..components).map(|k| Component { factor: self, k })
    }

    /// What [`apply_with`](Self::apply_with) takes from its stack for any block of `columns` columns at `threads`, whichever its layout; a copied block takes a pack's scratch for each pack solved at once, at most one per thread, whatever its columns. It serves every block of fewer columns; one thread's serves every budget, solving fewer blocks and packs at once to the same bits.
    pub fn scratch(&self, columns: usize, threads: Threads) -> StackReq {
        spread::packs(self, columns, threads, usize::MAX).scratch_bound::<T>(self.n(), columns)
    }

    /// What solving one pack of `width` columns takes from its stack at `threads`: the part of
    /// [`scratch`](Self::scratch) a caller holding its own packs needs.
    pub fn pack_scratch(&self, width: usize, threads: Threads) -> StackReq {
        let room = |width| spread::room(self, width, threads);
        inflight::pack::pack_scratch::<T>(self.n(), width, PACKING, room)
    }

    /// Applies the approximate inverse to every column of `block` at once, each bit for bit as it would be alone, a NaN's sign and payload aside, through scratch allocated for this call, what `block`'s layout takes at `threads`, or at one thread where memory is short; [`ApplyError::Scratch`] if neither can be. Its rows and errors are [`apply_with`](Self::apply_with)'s.
    pub fn apply<M: MatrixMut<T> + ?Sized>(
        &self,
        block: &mut M,
        threads: Threads,
    ) -> Result<(), ApplyError> {
        self.apply_on(block, threads, Stack::Allocate)
    }

    /// As [`apply`](Self::apply), allocating nothing at `Count(1)`; a budget above one runs on rayon's pool, which builds itself on first use: `block` holds the right-hand sides on entry and `A⁺b` on floating blocks on return, `0` at vertices in no block. A block without columns is left as it is, whatever its rows; one with columns is [`ApplyError::Rows`] unless it has `n` rows, then [`ApplyError::Scratch`] unless `stack` holds what its layout takes at one thread, at most [`scratch`](Self::scratch) for its columns at one thread; either error leaves `block` as it was. The stack solves as many blocks or packs at once as it holds regions, up to `threads`. A floating block's null vector is projected out of `b`, so a right-hand side along it returns `0` on that block: a preconditioned CG must stop at `rᵀz = 0` rather than divide by it.
    pub fn apply_with<M: MatrixMut<T> + ?Sized>(
        &self,
        block: &mut M,
        threads: Threads,
        stack: &mut MemStack,
    ) -> Result<(), ApplyError> {
        self.apply_on(block, threads, Stack::Holds(stack))
    }

    /// Solves `x`, of `n` rows, in place through `stack`, which holds every block's scratch for `V`.
    fn solve_unchecked<V: Batch<T>>(&self, x: &mut [V], threads: Threads, stack: &mut MemStack) {
        spread::solve_blocks(self, x, threads, stack);
        let (lone, dead) = self.order.lone_and_dead(self.inverse_pivots.len());
        for (v, &inverse_pivot) in lone.vertices().zip(&self.inverse_pivots) {
            x[v] = x[v].mul(inverse_pivot);
        }
        dead.vertices().for_each(|v| x[v] = V::zero());
    }
}

/// A coupled summand of the factored matrix: a block of `A`, or a block's complement onto its kept side.
pub(crate) trait Summand<T, I>: Send + CoupledBlock {
    /// Its factor on `slots`, its vertices in the factored matrix's numbering; the stage may stop it at a safe point within.
    fn factor(
        self,
        slots: Slots<'_>,
        config: &Config,
        stage: Stage<'_>,
        reused: &mut Workspace<T, I>,
    ) -> Result<Block<T, I>, Interruption>;
}

impl<T: Real, I: Index> Summand<T, I> for IrreducibleBlock<T, I> {
    fn factor(
        self,
        slots: Slots<'_>,
        config: &Config,
        stage: Stage<'_>,
        reused: &mut Workspace<T, I>,
    ) -> Result<Block<T, I>, Interruption> {
        let (congruence, off_diagonal, balance, grounding, report) = self.into_parts();
        let streams = Streams::of(slots.vertex(0), config);
        let draws = streams.cholesky();
        let (elimination, cholesky) = match off_diagonal {
            OffDiagonal::General(adjacency) => {
                let off_diagonal = |scale| adjacency.scaled_abs_total(scale);
                let route = Route::of(
                    config,
                    balance,
                    adjacency.n(),
                    grounding.surplus(),
                    off_diagonal,
                );
                let m = Sdd::of(route, adjacency, grounding);
                (None, Cholesky::factor(m, config, draws, reused, stage)?)
            }
            OffDiagonal::Bipartite(cross) => {
                let block = BipartiteBlock::of(cross, balance, grounding);
                let (elimination, s) = block.eliminate(config, streams, stage)?;
                let cholesky = Cholesky::factor(s, config, draws, reused, stage)?;
                (Some(Box::new(elimination)), cholesky)
            }
        };
        Ok(Block::new(congruence, elimination, cholesky, report))
    }
}

impl<T: Real, I: Index> Summand<T, I> for BlockComplement<T, I> {
    /// Formed, then factored as its [`FormedBlock`] factors.
    fn factor(
        self,
        slots: Slots<'_>,
        config: &Config,
        stage: Stage<'_>,
        reused: &mut Workspace<T, I>,
    ) -> Result<Block<T, I>, Interruption> {
        (self.form(config, stage)?).factor(slots, config, stage, reused)
    }
}

/// A block's complement formed onto its kept side, its Cholesky factor all that is left: `C` and any sampled fill are freed.
pub(crate) struct FormedBlock<T, I> {
    s: Sdd<T, I>,
    congruence: Box<Congruence<T>>,
    streams: Streams,
    kept: Range<usize>,
    report: Report,
}

impl<T: Real, I: Index> BlockComplement<T, I> {
    /// `S` formed under `config.complement`, keyed as a whole block keys its draws; the stage may stop it before each of a sampled formation's tasks and merge buckets, and inside an exact one's rows.
    pub(crate) fn form(
        self,
        config: &Config,
        stage: Stage<'_>,
    ) -> Result<FormedBlock<T, I>, Interruption> {
        let kept = self.kept();
        let (first, congruence, cross, balance, grounding, report) = self.into_parts();
        let streams = Streams::of(first, config);
        let s = BipartiteBlock::of(cross, balance, grounding).complement(config, streams, stage)?;
        Ok(FormedBlock {
            s,
            congruence,
            streams,
            kept,
            report,
        })
    }
}

impl<T, I> CoupledBlock for FormedBlock<T, I> {
    fn kept(&self) -> Range<usize> {
        self.kept.clone()
    }
}

impl<T: Real, I: Index> Summand<T, I> for FormedBlock<T, I> {
    fn factor(
        self,
        _: Slots<'_>,
        config: &Config,
        stage: Stage<'_>,
        reused: &mut Workspace<T, I>,
    ) -> Result<Block<T, I>, Interruption> {
        let Self {
            s,
            congruence,
            streams,
            report,
            ..
        } = self;
        let cholesky = Cholesky::factor(s, config, streams.cholesky(), reused, stage)?;
        Ok(Block::new(congruence, None, cholesky, report))
    }
}

/// One irreducible block of `A` the factored matrix meets, borrowed from its [`ApproxInverse`].
#[derive(Clone, Copy)]
pub struct Component<'f, T = f64> {
    factor: &'f ApproxInverse<T>,
    /// Coupled while below the factor's coupled blocks, else lone.
    k: usize,
}

impl<T> ApproxInverse<T> {
    /// Its coupled blocks, ahead of the lone vertices among its components.
    fn coupled_blocks(&self) -> usize {
        on!(&self.blocks, blocks => blocks.len())
    }
}

impl<'f, T> Component<'f, T> {
    fn slots(&self) -> Slots<'f> {
        let (order, coupled) = (&self.factor.order, self.factor.coupled_blocks());
        match self.k.checked_sub(coupled) {
            None => order.slots(self.k),
            Some(lone) => order.lone(lone),
        }
    }
}

impl<T> core::fmt::Debug for Component<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let vertices = self.slots();
        f.debug_struct("Component")
            .field("vertices", &vertices)
            .finish()
    }
}

impl<'f, T: Real> Component<'f, T> {
    /// Its vertices in the factored matrix's numbering, in the order its factor numbers them.
    pub fn vertices(self) -> impl ExactSizeIterator<Item = usize> + 'f {
        self.slots().vertices()
    }

    /// Whether its clamp's scaling is [`Unsettled`](crate::ScalingOutcome::Unsettled): it stopped, as at the policy's budget, before it proved the tolerance either way, so its ground stands on rows short of dominance by more.
    pub fn grounding_unproven(self) -> bool {
        on!(&self.factor.blocks, blocks => blocks.get(self.k).is_some_and(|b| b.grounding_unproven))
    }

    /// How the reduction clamped its rows to make it dominant, if it did; a complement's is its whole block's.
    pub fn clamp(self) -> Option<&'f Clamp> {
        on!(&self.factor.blocks, blocks => blocks.get(self.k).and_then(|b| b.clamp.as_deref()))
    }

    /// Whether it is folded and solved as singular, `A_c⁺b` or its complement's `S_c⁺b`.
    pub fn floats(self) -> bool {
        on!(&self.factor.blocks, blocks => blocks.get(self.k).is_some_and(|b| b.cholesky.singular()))
    }
}

/// One irreducible block's factor, its local indices stored in `I`; its vertices are its set of the [`Order`].
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(
        serialize = "T: serde::Serialize, I: Index + serde::Serialize",
        deserialize = "T: Real + serde::Deserialize<'de>, I: Index + serde::Deserialize<'de>"
    ))
)]
#[derive(Clone, Debug)]
pub(crate) struct Block<T, I> {
    congruence: Box<Congruence<T>>,
    elimination: Option<Box<BlockElimination<T, I>>>,
    cholesky: Cholesky<T, I>,
    grounding_unproven: bool,
    clamp: Option<Box<Clamp>>,
}

impl<T: Copy, I: Copy> Held for Block<T, I> {
    fn held(&self) -> usize {
        let Self {
            congruence,
            elimination,
            cholesky,
            grounding_unproven: _,
            clamp,
        } = self;
        congruence.held() + elimination.held() + cholesky.held() + clamp.held()
    }
}

impl<T: Real, I: Index> Block<T, I> {
    fn new(
        congruence: Box<Congruence<T>>,
        elimination: Option<Box<BlockElimination<T, I>>>,
        cholesky: Cholesky<T, I>,
        report: Report,
    ) -> Self {
        Self {
            congruence,
            elimination,
            cholesky,
            // The clamp holds it; the persisted format has it as its own field.
            grounding_unproven: report.unsettled(),
            clamp: report.into_clamp(),
        }
    }

    fn nnz(&self) -> usize {
        let eliminated = (self.elimination.as_deref()).map_or(0, BlockElimination::nnz);
        eliminated + self.cholesky.nnz()
    }

    /// Every slot but a floating block's gauge, eliminated ones and the Cholesky's alike.
    fn n_steps(&self) -> usize {
        let eliminated = (self.elimination.as_deref()).map_or(0, BlockElimination::n_eliminated);
        eliminated + self.cholesky.n_steps()
    }

    /// Cells [`solve_global`](Self::solve_global) takes on its vertices `slots`: room to gather unless they are consecutive, plus the Cholesky's or the elimination's forward, which frees its own first.
    fn global_scratch_cells(&self, slots: Slots<'_>) -> usize {
        let floats = self.cholesky.singular();
        let forward = (self.elimination.as_deref()).map_or(0, |e| e.scratch_cells(floats));
        slots.gather_cells() + self.cholesky.scratch_cells().max(forward)
    }

    /// Solves its vertices of `x`, set `k` of `order`, in place through a stack of [`global_scratch_cells`](Self::global_scratch_cells) cells.
    fn solve_global<V: Batch<T>>(
        &self,
        order: &Order,
        k: usize,
        x: &mut [V],
        threads: Threads,
        stack: &mut MemStack,
    ) {
        on!(&order.sets, sets => self.solve_claimed(sets.claim(x, k), threads, stack));
    }

    /// [`solve_global`](Self::solve_global) on its claim of an `x` that blocks may solve at once.
    fn solve_claimed<V: Batch<T>, P: inflight::parallel::ListedIndex>(
        &self,
        claim: inflight::parallel::Claim<'_, P, V>,
        threads: Threads,
        stack: &mut MemStack,
    ) {
        on_claimed(
            claim,
            stack,
            // on_claimed's arms would otherwise each call it: ~19 instructions per block.
            #[inline(always)]
            |local: &mut [V], rest: &mut MemStack| self.solve_unchecked(local, rest, threads),
        );
    }

    // Each arm of on_claimed calls it, and rustc's cost model alone keeps those calls.
    #[inline(always)]
    fn solve_unchecked<V: Batch<T>>(&self, x: &mut [V], stack: &mut MemStack, threads: Threads) {
        let singular = self.cholesky.singular();
        self.congruence.restrict(x, singular, threads);
        match &self.elimination {
            None => self.cholesky.solve(x, stack),
            Some(elimination) => elimination.solve(x, singular, threads, stack, |kept, stack| {
                self.cholesky.solve(kept, stack)
            }),
        }
        self.congruence.prolongate(x, singular, threads);
    }
}

/// `1/d` for a `d` that is `crate::diagonal_in_range`: normal, and at most `ε/MIN_POSITIVE`.
#[cfg(feature = "serde")]
fn inverse_pivot_in_range<T: Real>(inverse: T) -> bool {
    inverse >= T::min_positive_value() && inverse <= T::epsilon() / T::min_positive_value()
}

/// `Σ|t| ≤ 1` up to the terms' rounding: a substitution through such multipliers cannot overflow where its solution fits.
fn within_one<T: Real>(terms: impl Iterator<Item = T>) -> bool {
    let (sum, len) = terms.fold((0.0, 0), |(sum, len), t| {
        (sum + crate::widen(t.abs()), len + 1)
    });
    sum <= 1.0 + 4.0 * (len + 2) as f64 * crate::widen(T::epsilon())
}

/// The most additions a solve's running sum takes uncompensated, 128 in `f32`, and more than any factor has in `f64`. Runs of up to 2048 still gave PCG `f64`'s iterations beside a hub of 500,000 neighbors.
fn longest_run<T: Real>() -> usize {
    (128.0 * f64::from(f32::EPSILON) / crate::widen(T::epsilon())) as usize
}

/// One block's key, so no draw depends on thread scheduling or on how other blocks routed.
#[derive(Clone, Copy, Debug)]
struct Streams {
    /// The seed and the block mixed once: every star would otherwise repeat them on its first draw's path.
    key: u64,
}

impl Streams {
    /// Keyed by the block's first vertex in `A`, so a complement eliminating the side its whole factor does draws as that factor does.
    fn of(first: usize, config: &Config) -> Self {
        Self {
            key: splitmix(splitmix(config.seed) ^ first as u64),
        }
    }

    /// The approximate Cholesky's one sequence: pivot `t`'s sample is conditioned on every earlier one.
    fn cholesky(self) -> Xoshiro256PlusPlus {
        rng(self, 0)
    }

    /// Star `eliminated`'s own sequence, by its index in the block, never by task.
    fn star(self, eliminated: usize) -> Xoshiro256PlusPlus {
        rng(self, eliminated as u64 + 1)
    }
}

/// The only place a key becomes draws; stage `0` is the Cholesky's, `e + 1` star `e`'s.
fn rng(streams: Streams, stage: u64) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(splitmix(streams.key ^ stage))
}

/// SplitMix64's finalizer: each part changes every bit of the key, so no two keys collide by addition.
fn splitmix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// `(Header, (listed, segments, blocks, inverse_pivots))`: the vertices once, then each coupled block's set, a run or a length of `listed`, then the blocks.
#[cfg(feature = "serde")]
impl<T: Real + serde::Serialize> serde::Serialize for ApproxInverse<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let order = &self.order;
        let segments: Vec<Segment> = (0..self.coupled_blocks())
            .map(|k| order.segment(k))
            .collect();
        let body = (order.listed(), segments, &self.blocks, &self.inverse_pivots);
        wire::serialize::<T, _>(serializer, body)
    }
}

/// `(listed, segments, blocks, inverse_pivots)` as decoded.
#[cfg(feature = "serde")]
type Body<T> = (
    Indexed<Box<[u32]>, Box<[u64]>>,
    Vec<Segment>,
    Blocks<T>,
    Box<[T]>,
);

/// Checks the blocks against their segments before anything sized by their `n`: one segment per block, each block's parts agreeing on its length, so a run's length is one its block's bytes back; only then whether each vertex is below `n` and in one place.
#[cfg(feature = "serde")]
impl<'de, T: Real + serde::Deserialize<'de>> serde::Deserialize<'de> for ApproxInverse<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (listed, segments, blocks, inverse_pivots): Body<T> =
            wire::deserialize::<T, _, _>(deserializer)?;
        let fits = on!(&blocks, blocks => blocks.len() == segments.len()
            && (blocks.iter().zip(&segments)).all(|(block, segment)| block.holds(segment.len())));
        let pivots = inverse_pivots.iter().all(|&p| inverse_pivot_in_range(p));
        let order = (fits && pivots)
            .then(|| Order::decoded(listed, &segments))
            .flatten();
        match order {
            Some(order) if inverse_pivots.len() <= order.isolated().len() => {
                Ok(Self::new(order, blocks, inverse_pivots))
            }
            _ => Err(serde::de::Error::custom("corrupt ApproxInverse")),
        }
    }
}

#[cfg(feature = "serde")]
impl<T: Real, I: Index> Block<T, I> {
    /// Whether its parts agree on `n` vertices.
    fn holds(&self, n: usize) -> bool {
        let kept = match &self.elimination {
            None => Some(n),
            Some(elimination) => n
                .checked_sub(elimination.n_eliminated())
                .filter(|&kept| kept == elimination.n_kept()),
        };
        kept.is_some_and(|kept| kept > 0 && self.congruence.holds(n) && self.cholesky.solves(kept))
    }
}

#[cfg(all(test, feature = "serde"))]
mod tests {
    use rstest::rstest;

    use super::testing::factored;
    use super::*;
    use crate::input::{BipartiteFactorWidth2, CsrRef, FactorWidth1};
    use crate::ScalingPolicy;

    /// The factor's one block, which a coupled `u32` input stores in `u32`.
    fn only_block_mut(factor: &mut ApproxInverse) -> &mut Block<f64, u32> {
        match &mut factor.blocks {
            Blocks::U32(blocks) if blocks.len() == 1 => &mut blocks[0],
            _ => unreachable!("one coupled u32 block"),
        }
    }

    fn csr_factor(row_ptrs: &[u32], columns: &[u32], values: &[f64]) -> ApproxInverse {
        let n = row_ptrs.len() - 1;
        let csr = CsrRef::new(n, row_ptrs, columns, values).expect("valid csr");
        factored(
            csr.into(),
            ScalingPolicy::default(),
            &Config::default(),
            Threads::All,
        )
    }

    fn grounded() -> ApproxInverse {
        let values = [2.0, -1.0, -1.0, 3.0, -1.0, -1.0, 2.0];
        csr_factor(&[0, 2, 5, 7], &[0, 1, 0, 1, 2, 1, 2], &values)
    }

    /// A 2-vertex floating block over a 3-vertex grounded block's Cholesky.
    fn mismatched_cholesky() -> ApproxInverse {
        let mut factor = csr_factor(&[0, 2, 4], &[0, 1, 0, 1], &[1.0, -1.0, -1.0, 1.0]);
        only_block_mut(&mut factor).cholesky = only_block_mut(&mut grounded()).cholesky.clone();
        factor
    }

    /// A bipartite block, so it carries a block elimination.
    fn bipartite() -> ApproxInverse {
        let gram = BipartiteFactorWidth2::new(
            FactorWidth1::new(2, &[0u32, 0, 1, 1]).expect("valid rows"),
            FactorWidth1::new(2, &[0u32, 1, 0, 1]).expect("valid columns"),
        )
        .expect("valid gram");
        let mut factor = factored(
            gram.into(),
            ScalingPolicy::default(),
            &Config::default(),
            Threads::All,
        );
        assert!(only_block_mut(&mut factor).elimination.is_some());
        factor
    }

    /// A bipartite block stripped of the elimination its Cholesky follows.
    fn without_elimination() -> ApproxInverse {
        let mut factor = bipartite();
        only_block_mut(&mut factor).elimination = None;
        factor
    }

    /// An elimination of 2 keeping 2, between a 5-vertex block's `F` and a 3-vertex Cholesky.
    fn elimination_keeping_another_count() -> ApproxInverse {
        let elimination = only_block_mut(&mut bipartite()).elimination.clone();
        let counts = elimination.as_ref().map(|e| (e.n_eliminated(), e.n_kept()));
        assert_eq!(counts, Some((2, 2)));
        let mut factor = csr_factor(
            &[0, 2, 5, 8, 11, 13],
            &[0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4],
            &[
                3.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0, -1.0, -1.0, 3.0,
            ],
        );
        let block = only_block_mut(&mut factor);
        block.elimination = elimination;
        block.cholesky = only_block_mut(&mut grounded()).cholesky.clone();
        factor
    }

    #[rstest]
    #[case::mismatched_cholesky(mismatched_cholesky())]
    #[case::without_elimination(without_elimination())]
    #[case::elimination_keeping_another_count(elimination_keeping_another_count())]
    fn a_block_whose_parts_disagree_is_rejected_on_decode(#[case] spliced: ApproxInverse) {
        let bytes = postcard::to_stdvec(&spliced).expect("serialize");
        assert_eq!(
            postcard::from_bytes::<ApproxInverse>(&bytes).expect_err("parts that disagree"),
            postcard::Error::SerdeDeCustom
        );
    }
}

#[cfg(test)]
mod storage {
    use super::testing::{built, factored, reduced};
    use super::*;
    use crate::input::{BipartiteFactorWidth2, CsrRef, FactorWidth1, Input, Laplacian};
    use crate::sgdd::Reduced;
    use crate::{narrow, widen, Sampling, ScalingPolicy, SchurMode};

    fn bits(factor: &ApproxInverse, b: &[f64]) -> Vec<u64> {
        let mut x = b.to_vec();
        factor.apply(&mut x, Threads::All).expect("b has length n");
        x.iter().map(|x| x.to_bits()).collect()
    }

    fn rhs(n: usize) -> Vec<f64> {
        (0..n).map(|i| (i as f64 * 0.37).sin()).collect()
    }

    fn configs() -> [Config; 3] {
        [
            Config::default(),
            Config {
                exact_max_dim: 0,
                sampling: Sampling::CliqueTree {
                    copies: std::num::NonZeroU32::new(2).expect("two"),
                },
                ..Config::default()
            },
            Config {
                exact_max_dim: 0,
                complement: SchurMode::Exact,
                ..Config::default()
            },
        ]
    }

    fn assert_storage_agrees(input: Input<'_, f64, u32>) {
        let policy = ScalingPolicy::default();
        let b = rhs(input.n());
        for config in configs() {
            let narrow = factored(input, policy, &config, Threads::All);
            let wide: Reduced<f64, u64> = reduced(input, policy, Threads::All);
            let wide = built(wide.pack(), &config, Threads::All);
            assert!(matches!(wide.blocks, Blocks::U64(_)));
            assert_eq!(bits(&narrow, &b), bits(&wide, &b), "{config:?}");
        }
    }

    /// Each block on a stack of exactly its own cells solves alike NaN-filled or zeroed: its cells suffice, and none is read before it is written.
    fn assert_solves_on_its_own_cells<T: Real>(input: Input<'_, T, u32>) {
        let b: Vec<T> = rhs(input.n()).into_iter().map(narrow).collect();
        for config in configs() {
            let factor = factored(input, ScalingPolicy::default(), &config, Threads::All);
            let Blocks::U32(blocks) = &factor.blocks else {
                unreachable!("built in u32")
            };
            for (k, block) in blocks.iter().enumerate() {
                let slots = factor.order.slots(k);
                let len = block.global_scratch_cells(slots);
                let solve = |fill: T| {
                    let mut x = b.clone();
                    // One cell in, so an `f32` stack starts where an `f64` may not.
                    let mut cells = vec![std::mem::MaybeUninit::new(fill); 1 + len];
                    let stack = MemStack::new_any(&mut cells[1..]);
                    block.solve_global(&factor.order, k, &mut x[..], Threads::All, stack);
                    x.into_iter()
                        .map(|x| widen(x).to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(solve(T::zero()), solve(T::nan()), "{config:?}");
            }
        }
    }

    /// `rows × cols` grid, `-1` off the diagonal but `sign` on row 0's edges, each diagonal `diagonal` times its degree.
    fn grid(rows: u32, cols: u32, sign: f64, diagonal: f64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        let (mut row_ptrs, mut columns, mut values) = (vec![0], vec![], vec![]);
        for r in 0..rows {
            for c in 0..cols {
                let v = r * cols + c;
                let mut neighbours = vec![];
                (c > 0).then(|| neighbours.push(v - 1));
                (c + 1 < cols).then(|| neighbours.push(v + 1));
                (r > 0).then(|| neighbours.push(v - cols));
                (r + 1 < rows).then(|| neighbours.push(v + cols));
                let degree = neighbours.len() as f64;
                neighbours.push(v);
                neighbours.sort_unstable();
                for &u in &neighbours {
                    columns.push(u);
                    let row_zero = u < cols && v < cols;
                    let off = if row_zero { sign } else { -1.0 };
                    values.push(if u == v { diagonal * degree } else { off });
                }
                row_ptrs.push(columns.len() as u32);
            }
        }
        (row_ptrs, columns, values)
    }

    /// A floating Laplacian, signs no ±1 folds (a cover), a block scaled to dominance, interleaved paths that gather, and a scaled gram.
    fn each_input(mut check: impl FnMut(Input<'_, f64, u32>)) {
        for (sign, diagonal) in [(-1.0, 1.0), (1.0, 1.0), (-1.0, 0.8)] {
            let (row_ptrs, columns, values) = grid(7, 6, sign, diagonal);
            check(
                CsrRef::new(42, &row_ptrs, &columns, &values)
                    .expect("valid CSR")
                    .into(),
            );
        }
        let (row_ptrs, columns) = (
            [0u32, 2, 4, 7, 10, 12, 14],
            [0u32, 2, 1, 3, 0, 2, 4, 1, 3, 5, 2, 4, 3, 5],
        );
        let values = [
            1.0, -1.0, 1.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 1.0, -1.0, 1.0,
        ];
        check(
            CsrRef::new(6, &row_ptrs, &columns, &values)
                .expect("valid CSR")
                .into(),
        );
        let rows: Vec<u32> = (0..60).map(|k| k % 12).collect();
        let cols: Vec<u32> = (0..60).map(|k| (k * 7 + k / 12) % 9).collect();
        let scales: Vec<f64> = (0..60).map(|k| 1.0 + (k % 5) as f64).collect();
        let gram = BipartiteFactorWidth2::scaled(
            FactorWidth1::new(12, &rows).expect("valid rows"),
            FactorWidth1::new(9, &cols).expect("valid columns"),
            &scales,
        )
        .expect("valid gram");
        check(gram.into());
    }

    #[test]
    fn u64_storage_solves_bit_identically_to_u32() {
        each_input(assert_storage_agrees);
    }

    #[test]
    fn each_block_solves_on_a_stack_of_its_own_cells() {
        each_input(assert_solves_on_its_own_cells);
    }

    /// Paths `0, 2, …` and `1, 3, …`, each under two hubs of its own, as edges and as the firms of an elimination: an `f32` block gathers, and its Cholesky takes cells for a hub's sum.
    #[test]
    fn each_block_that_moves_sums_solves_on_a_stack_of_its_own_cells() {
        const PATH: u32 = 400;
        let edge = |path: u32, v: u32, u: u32| (2 * v + path, 2 * u + path);
        let (u, v): (Vec<u32>, Vec<u32>) = (0..2)
            .flat_map(|path| (0..PATH).map(move |v| (path, v)))
            .flat_map(|(path, v)| [(v + 1) % PATH, PATH, PATH + 1].map(|u| edge(path, v, u)))
            .unzip();
        let n = 2 * (PATH as usize + 2);
        let graph = Laplacian::<f32>::new(n, &u, &v).expect("valid edges");
        // A worker an edge, at both its ends.
        let (worker, firm): (Vec<u32>, Vec<u32>) = (0..)
            .zip(u.iter().zip(&v))
            .flat_map(|(worker, (&u, &v))| [(worker, u), (worker, v)])
            .unzip();
        let workers = FactorWidth1::new(u.len(), &worker).expect("valid workers");
        let firms = FactorWidth1::new(n, &firm).expect("valid firms");
        let gram = BipartiteFactorWidth2::<f32>::new(workers, firms).expect("valid gram");
        // Each path's first column once more with the opposite sign, its ground.
        let grounded = |of: &[u32]| [of, &[of[0], of[2 * 3 * PATH as usize]]].concat();
        let (worker, firm) = (grounded(&worker), grounded(&firm));
        let ones = vec![1.0; worker.len()];
        let mut signs = vec![-1.0; worker.len() - 2];
        signs.extend([1.0; 2]);
        let workers = FactorWidth1::valued(u.len(), &worker, &ones).expect("valid workers");
        let firms = FactorWidth1::valued(n, &firm, &signs).expect("valid firms");
        let grounded = BipartiteFactorWidth2::new(workers, firms).expect("valid gram");
        for (input, eliminates, floats) in [
            (graph.into(), false, true),
            (gram.into(), true, true),
            (grounded.into(), true, false),
        ] {
            assert_solves_on_its_own_cells::<f32>(input);
            let exact = configs()[2];
            let factor = factored(input, ScalingPolicy::default(), &exact, Threads::All);
            let Blocks::U32(blocks) = &factor.blocks else {
                unreachable!("built in u32")
            };
            assert_eq!(blocks.len(), 2);
            for (k, block) in blocks.iter().enumerate() {
                assert_eq!(block.elimination.is_some(), eliminates);
                assert_eq!(block.cholesky.singular(), floats);
                assert!(factor.order.slots(k).gather_cells() > 0);
                assert!(block.cholesky.scratch_cells() > 0);
            }
        }
    }
}

#[cfg(test)]
mod budget {
    use std::num::{NonZeroU32, NonZeroUsize};

    use rstest::rstest;

    use super::testing::{factored, factored_onto};
    use super::*;
    use crate::input::{BipartiteFactorWidth2, CsrRef, FactorWidth1, FactorWidth2, Side};
    use crate::{widen, CoverSurplus, FrustratedRoute, Sampling, ScalingPolicy, SchurMode};

    const THREE: Threads = Threads::Count(NonZeroUsize::new(3).unwrap());

    /// The factor as shown, every stored field, and its apply's bits.
    fn fingerprint<T: Real>(factor: ApproxInverse<T>) -> (String, Vec<u64>) {
        let mut x: Vec<_> = (0..factor.n())
            .map(|i| T::from((i % 101) as f64 - 50.0).expect("small"))
            .collect();
        factor.apply(&mut x, Threads::ONE).expect("b has length n");
        let bits = x.into_iter().map(|x| widen(x).to_bits()).collect();
        (format!("{factor:?}"), bits)
    }

    #[derive(Clone, Copy, Debug)]
    enum Case {
        /// `groups` components of 400 left and 200 right vertices, 48 entries a left vertex, the second frustrated: one block splits its star fold and exact rows, three split the blocks.
        Bipartite(u32),
        /// `groups` rings of 2000 vertices, each joined to its six nearest on either side and scaled off dominance, so the Perron product gathers; relaxed `0`, `8` and `100` iterations.
        Perron64(u32),
        Perron32(u32),
        /// A Gram of components of [`NESTED`] vertices short of dominance, the odd ones relaxed: under `Count(6)` each task leaves the two large ones `Count(3)`, past the gather grain.
        Nested,
    }

    const CASES: [Case; 7] = [
        Case::Bipartite(1),
        Case::Bipartite(3),
        Case::Perron64(1),
        Case::Perron64(8),
        Case::Perron32(1),
        Case::Perron32(8),
        Case::Nested,
    ];

    const NESTED: [u32; 8] = [64, 3000, 64, 3000, 64, 64, 64, 64];

    type Build<'a> = &'a (dyn Fn(Threads) -> (String, Vec<u64>) + Sync);

    impl Case {
        /// Each build of the case, run by `check`.
        fn each_build(self, mut check: impl FnMut(Build<'_>)) {
            match self {
                Case::Bipartite(groups) => bipartite(groups, &mut check),
                Case::Perron64(groups) => perron::<f64>(groups, &mut check),
                Case::Perron32(groups) => perron::<f32>(groups, &mut check),
                Case::Nested => nested(&mut check),
            }
        }
    }

    fn nested(check: &mut impl FnMut(Build<'_>)) {
        let (mut a, mut b, mut x, mut y) = (vec![], vec![], vec![], vec![]);
        let mut first = 0;
        for (k, size) in NESTED.into_iter().enumerate() {
            let u = |i: u32| 1.0 + (i % 3) as f64 / 2.0;
            let path = (0..size - 1).map(|i| (i, i + 1));
            let chords = (0..size)
                .map(|i| (i, (i * 7 + 3) % size))
                .filter(|(i, j)| i != j);
            for (i, j) in path.chain(chords) {
                let x_k = 1.0 + (a.len() % 5) as f64 / 4.0;
                a.push(first + i);
                b.push(first + j);
                x.push(x_k);
                y.push(match k % 2 {
                    0 => -x_k * u(i) / u(j),
                    _ => -0.5 - (a.len() % 3) as f64 / 4.0,
                });
            }
            first += size;
        }
        let gram = FactorWidth2::new(first as usize, (&a, &x), (&b, &y)).expect("valid gram");
        for iterations in [0, 8] {
            let policy = ScalingPolicy::new(1e-9, iterations).expect("valid policy");
            check(&|threads| {
                fingerprint(factored(gram.into(), policy, &Config::default(), threads))
            });
        }
    }

    fn bipartite(groups: u32, check: &mut impl FnMut(Build<'_>)) {
        let (mut left, mut right, mut x, mut y) = (vec![], vec![], vec![], vec![]);
        for group in 0..groups {
            for i in 0..400 {
                for d in 0..48 {
                    left.push(group * 400 + i);
                    right.push(group * 200 + (i * 7 + d * 13) % 200);
                    x.push(1.0 + (d % 7) as f64 / 8.0);
                    y.push(if group == 1 && d % 5 == 0 { 0.5 } else { -0.5 });
                }
            }
        }
        let gram = BipartiteFactorWidth2::new(
            FactorWidth1::valued(groups as usize * 400, &left, &x).expect("valid rows"),
            FactorWidth1::valued(groups as usize * 200, &right, &y).expect("valid columns"),
        )
        .expect("valid gram");
        let policy = ScalingPolicy::default();
        let configs = [
            Config::default(),
            Config {
                sampling: Sampling::CliqueTree {
                    copies: NonZeroU32::new(3).unwrap(),
                },
                ..Config::default()
            },
            Config {
                complement: SchurMode::Exact,
                ..Config::default()
            },
            Config {
                frustrated: FrustratedRoute::Cover(CoverSurplus::SurplusEdges),
                ..Config::default()
            },
            Config {
                frustrated: FrustratedRoute::Signed,
                ..Config::default()
            },
        ];
        for config in configs {
            for kept in [None, Some(Side::Left), Some(Side::Right)] {
                check(&|threads| {
                    fingerprint(match kept {
                        None => factored(gram.into(), policy, &config, threads),
                        Some(side) => factored_onto(gram, side, policy, &config, threads),
                    })
                });
            }
        }
    }

    fn perron<T: Real>(groups: u32, check: &mut impl FnMut(Build<'_>)) {
        let size = 2000u32;
        let n = size * groups;
        let (mut ptrs, mut columns, mut values) = (vec![0u32], vec![], vec![]);
        let scale = |i: u32| 1.0 + (i % 17) as f64;
        for i in 0..n {
            let mut row = vec![(i, 12.0 * scale(i).powi(2))];
            for offset in 1..=6 {
                for j in [(i + offset) % size, (i + size - offset) % size] {
                    let j = i / size * size + j;
                    row.push((j, -scale(i) * scale(j)));
                }
            }
            row.sort_by_key(|&(j, _)| j);
            for (j, value) in row {
                columns.push(j);
                values.push(T::from(value).expect("small"));
            }
            ptrs.push(columns.len() as u32);
        }
        let csr = CsrRef::new(n as usize, &ptrs, &columns, &values).expect("valid csr");
        for iterations in [0, 8, 100] {
            let policy = ScalingPolicy::new(1e-9, iterations).expect("valid policy");
            check(&|threads| {
                fingerprint(factored(csr.into(), policy, &Config::default(), threads))
            });
        }
    }

    /// Under `All`, `Count(1)` and `Count(3)`, in pools of one, two and seven threads, each build equals it under `All` outside any.
    #[rstest]
    fn a_build_is_bit_identical_across_budgets(
        #[values(CASES[0], CASES[1], CASES[2], CASES[3], CASES[4], CASES[5], CASES[6])] case: Case,
    ) {
        let pools = [1, 2, 7].map(|size| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(size)
                .build()
                .expect("pool")
        });
        case.each_build(|build| {
            let reference = build(Threads::All);
            for pool in &pools {
                let size = pool.current_num_threads();
                for budget in [Threads::All, Threads::ONE, THREE] {
                    let built = pool.install(|| build(budget));
                    assert!(built == reference, "{case:?}, pool {size}, {budget:?}");
                }
            }
        });
    }
}
