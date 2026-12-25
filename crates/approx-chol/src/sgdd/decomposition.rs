use std::marker::PhantomData;
use std::ops::Range;

use num_traits::PrimInt;

mod assembly;
mod partition;

use super::block::CoupledBlock;
use super::forest::Forest;
use crate::input::Canonical;
use crate::order::{Order, Sets};
use crate::storage::{tally_abs, OffDiagonal, Rows, UpperAdjacency};
use crate::{BuildError, Index, Real, Stage, Threads};
pub(super) use assembly::{
    assemble_incidence, assemble_values, AdjacencyLayout, Biadjacency, StrictUpperTriangle,
};
use inflight::parallel::Schedule;
use inflight::Interruption;
use partition::Partition;

/// An assembled `A` and its connected components, found from the same cells.
pub(super) struct Partitioned<A, I> {
    a: A,
    partition: Partition<I>,
}

/// A checked CSR `A` beside its count of stored entries above the diagonal.
pub(super) struct Counted<'a, T: Clone, J: Clone> {
    csr: Canonical<'a, T, J>,
    above: usize,
}

/// Unions each nonzero above the diagonal, counting the stored entries there for a whole input's block: a checked `A` stored whole mirrors them below.
pub(super) fn of_csr<T: Real, J: PrimInt, I: Index>(
    csr: Canonical<'_, T, J>,
) -> Partitioned<Counted<'_, T, J>, I> {
    let mut sets = Forest::<I, ()>::new(csr.n());
    let mut above = 0;
    for i in 0..csr.n() {
        let row = csr.above(i);
        above += row.len();
        let mut root = sets.find(i).0;
        for (j, a) in row {
            if a != T::zero() {
                let (other, ()) = sets.find(j);
                if other != root {
                    root = sets.link(root, other, ()).0;
                }
            }
        }
    }
    let (a, partition) = (Counted { csr, above }, sets.into_partition());
    Partitioned { a, partition }
}

/// The pivot of a vertex no entry couples: its diagonal, or its surplus where no diagonal is stored.
pub(super) trait LonePivot<T> {
    fn lone(&self, v: usize) -> T;
}

/// An assembled `A` cut into its components' blocks.
pub(super) trait PrincipalBlocks<T, I> {
    type Block;

    /// How far a component's ascending vertices rotate left so its eliminated side comes first.
    fn rotation(&self, ascending: &[I]) -> usize;

    /// The whole input as one component, moved where it is owned: its vertices are their own positions.
    fn whole(self, vertices: &[I]) -> Self::Block;

    /// One component, its columns remapped through `position`.
    fn component(&self, vertices: &[I], position: &[I]) -> Self::Block;
}

/// An assembled `A` still to cut, beside its vertices by component.
pub(super) type Arranged<A, I, T> = (Cuts<A, I>, Components<I, T>);

/// An assembled `A` still to cut, and each vertex's position within its ascending component, none when whole.
pub(super) struct Cuts<A, I> {
    a: A,
    position: Option<Vec<I>>,
}

impl<A, I: Index> Partitioned<A, I> {
    /// Each component told apart in the partition's array: a coupled one rotated so its eliminated side leads, a lone or dead one by its pivot.
    pub(super) fn arrange<T: Real>(self) -> Result<Arranged<A, I, T>, BuildError>
    where
        A: PrincipalBlocks<T, I> + LonePivot<T>,
    {
        let Self { a, partition } = self;
        let Partition {
            mut order,
            ends,
            position,
        } = partition;
        let ranges = (ends.iter()).scan(0, |start, &end| {
            Some(std::mem::replace(start, end.index())..end.index())
        });
        // Past `1/ε` vertices, floor weights in series fall below `MIN_POSITIVE`; a dead one is alone.
        let too_long = |len: usize| T::from(len).is_none_or(|n| n * T::epsilon() >= T::one());
        if let Some(range) = ranges.clone().find(|range| too_long(range.len())) {
            let vertex = order[range.start].index();
            return Err(BuildError::TooLarge { vertex });
        }
        let (mut coupled, mut lone, mut dead, mut pivots) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut end = 0;
        for range in ranges {
            if range.len() > 1 {
                let rotation = a.rotation(&order[range.clone()]);
                order[range.clone()].rotate_left(rotation);
                let len = range.len();
                order.copy_within(range, end);
                coupled.push(end..end + len);
                end += len;
                continue;
            }
            let v = order[range.start];
            let pivot = a.lone(v.index());
            if pivot == T::zero() {
                dead.push(v);
            } else {
                lone.push(v);
                pivots.push(pivot);
            }
        }
        let numbering = 0..order.len();
        order.truncate(end);
        order.extend(lone.into_iter().chain(dead));
        let components = Components {
            numbering,
            vertices: order,
            coupled,
            pivots,
        };
        Ok((Cuts { a, position }, components))
    }

    /// The reduction `block` makes of each coupled component under the budget its task leaves it, the assembly freed. `stage` may stop it once assembled and once arranged, a connected input's only points before its block.
    pub(super) fn reduced<T: Real, B: Send>(
        self,
        stage: Stage<'_>,
        block: impl Fn(&[I], <A as PrincipalBlocks<T, I>>::Block, Stage<'_>) -> Result<B, BuildError>
            + Sync,
    ) -> Result<Summands<B, I, T>, BuildError>
    where
        A: PrincipalBlocks<T, I> + LonePivot<T> + Sync,
    {
        stage.check()?;
        let (cuts, components) =
            (stage.scope()).within(crate::Build::Arrange, |_| self.arrange())?;
        stage.check()?;
        components.cut(|components| cuts.extract(components, stage, block))
    }
}

impl<A, I: Index> Cuts<A, I> {
    /// Each coupled component as `block` makes it, in component order, the assembly freed; a connected input moves its assembly in whole. `stage` may stop it before a block, as [`Stage::block`] checks, and counts each block's vertices once it is made.
    pub(super) fn extract<'p, T: Real, B: Send>(
        self,
        components: &'p Components<I, T>,
        stage: Stage<'_>,
        block: impl Fn(&'p [I], <A as PrincipalBlocks<T, I>>::Block, Stage<'_>) -> Result<B, BuildError>
            + Sync,
    ) -> Result<Cut<'p, I, T, B>, BuildError>
    where
        A: PrincipalBlocks<T, I> + Sync,
    {
        let threads = stage.threads();
        let whole = |vertices: &'p [I], entries, threads| {
            stage.block(vertices.len(), |stage| {
                block(vertices, entries, stage.on(threads))
            })
        };
        self.blocks(components, threads, whole, |assembly, split| {
            let blocks = split.map(0..components.coupled.len(), |k, _, threads| {
                // Checked before the cut as `Stage::block` checks: once a check fails, no further block is copied.
                stage.block(components.component(k).len(), |stage| {
                    let (vertices, entries) = assembly.cut(k);
                    block(vertices, entries, stage.on(threads))
                })
            });
            drop(assembly);
            blocks
        })
    }

    /// As [`extract`](Self::extract), each block `cut` from the assembly after a safe point and, once every block is cut and the assembly freed, as `then` makes it under the same budgets.
    pub(super) fn extract_then<'p, T: Real, X: Send, B: Send>(
        self,
        components: &'p Components<I, T>,
        stage: Stage<'_>,
        cut: impl Fn(&'p [I], <A as PrincipalBlocks<T, I>>::Block) -> X + Sync,
        then: impl Fn(X, Stage<'_>) -> Result<B, BuildError> + Sync,
    ) -> Result<Cut<'p, I, T, B>, BuildError>
    where
        A: PrincipalBlocks<T, I> + Sync,
    {
        let threads = stage.threads();
        let cut = |vertices: &'p [I], entries| (vertices.len(), cut(vertices, entries));
        let then =
            |(vertices, x), threads| stage.block(vertices, |stage| then(x, stage.on(threads)));
        let whole = |vertices, entries, threads| then(cut(vertices, entries), threads);
        self.blocks(components, threads, whole, |assembly, split| {
            let live = split.map(0..components.coupled.len(), |k, _, _| {
                // A safe point before each cut as well: the second pass checks only once every block is copied.
                stage.check()?;
                let (vertices, entries) = assembly.cut(k);
                Ok::<_, BuildError>(cut(vertices, entries))
            });
            // Kept past extraction, an owned assembly raised the Gram peak 11–22%.
            drop(assembly);
            match first_error(live) {
                Ok(live) => split.map(live, |_, x, threads| then(x, threads)),
                Err(stop) => vec![Err(stop)],
            }
        })
    }

    /// Each coupled component's block in component order: a connected input's as `whole` makes it from the assembly moved in whole, others' as `many` makes them from the assembly it frees, under the split `threads` makes of them.
    fn blocks<'p, T: Real, B>(
        self,
        components: &'p Components<I, T>,
        threads: Threads,
        whole: impl FnOnce(
            &'p [I],
            <A as PrincipalBlocks<T, I>>::Block,
            Threads,
        ) -> Result<B, BuildError>,
        many: impl FnOnce(Assembly<'p, A, I, T>, &Schedule) -> Vec<Result<B, BuildError>>,
    ) -> Result<Cut<'p, I, T, B>, BuildError>
    where
        A: PrincipalBlocks<T, I>,
    {
        let Self { a, position } = self;
        let blocks = match (components.coupled.len(), position) {
            (0, _) => Vec::new(),
            (_, None) => {
                let vertices = components.component(0);
                vec![whole(vertices, a.whole(vertices), threads)?]
            }
            (count, Some(position)) => {
                let work = components.coupled.iter().map(|c| c.len() as u64).sum();
                let split = threads.schedule(crate::grain(count, work, PARALLEL_BITS));
                let assembly = Assembly {
                    a,
                    position,
                    components,
                };
                first_error(many(assembly, &split))?
            }
        };
        Ok(Cut {
            blocks,
            lent: PhantomData,
        })
    }
}

/// An assembled `A` with each vertex's position in its component, from which each component's block is cut; freed when dropped.
struct Assembly<'p, A, I, T> {
    a: A,
    position: Vec<I>,
    components: &'p Components<I, T>,
}

impl<'p, A, I: Index, T: Real> Assembly<'p, A, I, T>
where
    A: PrincipalBlocks<T, I>,
{
    /// Component `k`'s vertices and its block.
    fn cut(&self, k: usize) -> (&'p [I], A::Block) {
        let vertices = self.components.component(k);
        (vertices, self.a.component(vertices, &self.position))
    }
}

/// The first error in component order, else every block. An interruption counts as an error: which blocks it stops depends on the schedule, so an input with a failing block may end interrupted or failed, as the interruption lands before that block or after it.
fn first_error<B>(blocks: Vec<Result<B, BuildError>>) -> Result<Vec<B>, BuildError> {
    if let Some(&error) = blocks.iter().find_map(|b| b.as_ref().err()) {
        return Err(error);
    }
    Ok(blocks.into_iter().filter_map(Result::ok).collect())
}

/// Each coupled component's block, one per component in component order, cut from the components it borrows.
pub(super) struct Cut<'p, I, T, B> {
    blocks: Vec<B>,
    lent: PhantomData<&'p Components<I, T>>,
}

impl<'p, I, T, B> Cut<'p, I, T, B> {
    pub(super) fn blocks(&self) -> &[B] {
        &self.blocks
    }

    /// Each block as `f` makes it from its component's index and itself, in turn, up to the first error.
    pub(super) fn try_map<C, E>(
        self,
        mut f: impl FnMut(usize, B) -> Result<C, E>,
    ) -> Result<Cut<'p, I, T, C>, E> {
        let blocks = (self.blocks.into_iter().enumerate())
            .map(|(k, block)| f(k, block))
            .collect::<Result<_, _>>()?;
        Ok(Cut {
            blocks,
            lent: PhantomData,
        })
    }
}

/// About `2^PARALLEL_BITS` vertices a task, as waking the pool for less costs more than it saves.
const PARALLEL_BITS: u32 = 12;

/// `A`'s vertices by component in the partition's array, components by lowest vertex: each coupled component in local order, its eliminated side first, then the lone vertices, then the dead ones.
#[derive(Clone, Debug)]
pub(crate) struct Components<I, T, C = Range<usize>> {
    pub(crate) vertices: Vec<I>,
    /// Each coupled component, ascending: its range of `vertices` until it is cut, then its block, which gives the range.
    pub(crate) coupled: Vec<C>,
    /// Each lone vertex's surplus `σ`, which is its whole pivot; dead vertices, whose pivot is zero, follow the lone ones.
    pub(crate) pivots: Vec<T>,
    /// The factored matrix's vertices in `A`'s numbering: all of `A`'s, or a complement's kept side.
    pub(crate) numbering: Range<usize>,
}

/// The factored matrix's direct summands: its vertices by component, and each coupled component's block.
pub(crate) type Summands<B, I, T> = Components<I, T, B>;

/// Each block's kept vertices as a range of `vertices`, each component starting where the one before ends.
pub(crate) fn ranges<B: CoupledBlock>(
    coupled: &[B],
) -> impl ExactSizeIterator<Item = Range<usize>> + Clone + '_ {
    let mut end = 0;
    coupled.iter().map(move |block| {
        let (kept, start) = (block.kept(), end);
        end += kept.end;
        start + kept.start..end
    })
}

impl<I: Index, T> Components<I, T> {
    /// Coupled component `k`'s vertices of `A`, in local order.
    pub(crate) fn component(&self, k: usize) -> &[I] {
        &self.vertices[self.coupled[k].clone()]
    }

    /// Each coupled component's block in place of its range, as `cut` makes them from these components.
    pub(super) fn cut<B>(
        self,
        cut: impl for<'p> FnOnce(&'p Self) -> Result<Cut<'p, I, T, B>, BuildError>,
    ) -> Result<Summands<B, I, T>, BuildError> {
        let blocks = cut(&self)?.blocks;
        Ok(self.with_coupled(blocks))
    }
}

impl<I, T, C> Components<I, T, C> {
    fn with_coupled<D>(self, coupled: Vec<D>) -> Components<I, T, D> {
        let Self {
            vertices,
            pivots,
            numbering,
            ..
        } = self;
        Components {
            vertices,
            coupled,
            pivots,
            numbering,
        }
    }
}

/// The factored matrix's summands, its vertices packed: each coupled block on its set of `order`, in component order, then each lone vertex's pivot.
#[derive(Clone, Debug)]
pub(crate) struct Packed<B, T> {
    pub(crate) order: Order,
    pub(crate) coupled: Vec<B>,
    pub(crate) pivots: Vec<T>,
}

impl<B: Send, T> Packed<B, T> {
    /// Each block as `f` makes it, a block a task within the stage's threads, each on the budget its task leaves it; `stage` may stop it before a block, as [`Stage::block`] checks, and counts each block's vertices once it is made.
    pub(crate) fn map<C: Send>(
        self,
        stage: Stage<'_>,
        f: impl Fn(B, Stage<'_>) -> Result<C, Interruption> + Sync,
    ) -> Result<Packed<C, T>, Interruption> {
        let threads = stage.threads();
        let Self {
            order,
            coupled,
            pivots,
        } = self;
        let coupled = (threads.schedule(1)).map(coupled, |k, block, nested| {
            stage.block(order.slots(k).len(), |stage| f(block, stage.on(nested)))
        });
        let coupled = coupled.into_iter().collect::<Result<_, _>>()?;
        Ok(Packed {
            order,
            coupled,
            pivots,
        })
    }
}

impl<I: Index, T, B: CoupledBlock> Summands<B, I, T> {
    /// Its vertices packed into the factor's order, the one form a factor or a reader of its blocks' vertices takes.
    pub(crate) fn pack(self) -> Packed<B, T>
    where
        Sets: From<inflight::parallel::Partition<I>>,
    {
        let Self {
            vertices,
            coupled,
            pivots,
            numbering,
        } = self;
        let order = Order::pack(vertices, ranges(&coupled), numbering);
        Packed {
            order,
            coupled,
            pivots,
        }
    }

    /// Each block as `f` makes it from its kept vertices and itself, in parallel within `threads`.
    pub(super) fn map<C: Send>(
        mut self,
        threads: Threads,
        f: impl Fn(&[I], B) -> C + Sync,
    ) -> Summands<C, I, T>
    where
        B: Send,
    {
        let kept: Vec<_> = ranges(&self.coupled).collect();
        let (blocks, vertices) = (std::mem::take(&mut self.coupled), &self.vertices);
        let coupled = threads
            .schedule(1)
            .map(blocks, |k, block, _| f(&vertices[kept[k].clone()], block));
        self.with_coupled(coupled)
    }

    /// The vertices no entry couples but a diagonal grounds.
    pub(super) fn lone(&self) -> &[I] {
        let coupled = ranges(&self.coupled).last().map_or(0, |range| range.end);
        &self.vertices[coupled..][..self.pivots.len()]
    }

    /// Drops the lone and dead vertices `keep` rejects, a lone one with its pivot.
    pub(crate) fn retain_isolated(&mut self, keep: impl Fn(I) -> bool) {
        let coupled = ranges(&self.coupled).last().map_or(0, |range| range.end);
        let isolated = self.vertices.split_off(coupled);
        let (lone, dead) = isolated.split_at(self.pivots.len());
        for (&v, pivot) in lone.iter().zip(std::mem::take(&mut self.pivots)) {
            if keep(v) {
                self.vertices.push(v);
                self.pivots.push(pivot);
            }
        }
        self.vertices
            .extend(dead.iter().copied().filter(|&v| keep(v)));
    }
}

/// One block `A_c` as the input gave it.
pub(super) struct SymmetricBlock<'p, T, I> {
    /// In `A`'s numbering, in local order.
    pub(super) vertices: &'p [I],
    pub(super) entries: Entries<T, I>,
}

/// A block's entries off its diagonal, with its rows' diagonal and `Σ_j |a_ij|`.
pub(super) struct Entries<T, I> {
    pub(super) off_diagonal: OffDiagonal<T, I>,
    pub(super) rows: RowSums<T>,
}

/// `M`'s diagonal and `Σ_j |m_ij|`: the surplus when no shape or `V` gives it.
pub(super) struct RowSums<T> {
    pub(super) diagonal: Vec<T>,
    pub(super) abs: Vec<T>,
}

impl<T: Real, J: PrimInt> Canonical<'_, T, J> {
    /// Upper rows in local order, columns remapped through `position`; a zero couples nothing, so it may name another component.
    fn rows<I: Index>(
        &self,
        vertices: &[I],
        entries: usize,
        position: impl Fn(usize) -> I,
    ) -> Entries<T, I> {
        let mut diagonal = Vec::with_capacity(vertices.len());
        let mut ptrs = Vec::with_capacity(vertices.len() + 1);
        ptrs.push(0);
        let (mut indices, mut values) = (Vec::with_capacity(entries), Vec::with_capacity(entries));
        // `Σ_j |a_ij|` tallied while the row is at hand, saving `abs_row_sums`'s pass.
        let mut abs = vec![0.0; vertices.len()];
        for (i, v) in vertices.iter().enumerate() {
            let (d, upper) = self.upper_row(v.index());
            let row = upper.filter(|&(_, a)| a != T::zero()).map(|(j, a)| {
                let j = position(j);
                indices.push(j);
                values.push(a);
                (j.index(), a)
            });
            tally_abs(&mut abs, i, row);
            diagonal.push(d);
            ptrs.push(indices.len());
        }
        indices.shrink_to_fit();
        values.shrink_to_fit();
        let rows = Rows::new(ptrs, indices, values, vertices.len());
        let off_diagonal = OffDiagonal::General(UpperAdjacency::new(rows));
        let abs = abs.into_iter().map(crate::narrow).collect();
        let rows = RowSums { diagonal, abs };
        Entries { off_diagonal, rows }
    }
}

impl<T: Real, J: PrimInt, I: Index> PrincipalBlocks<T, I> for Counted<'_, T, J> {
    type Block = Entries<T, I>;

    fn rotation(&self, _: &[I]) -> usize {
        0
    }

    fn whole(self, vertices: &[I]) -> Self::Block {
        debug_assert_eq!(vertices.len(), self.csr.n(), "the count covers every row");
        self.csr.rows(vertices, self.above, I::from_index)
    }

    fn component(&self, vertices: &[I], position: &[I]) -> Self::Block {
        let csr = &self.csr;
        let entries = vertices.iter().map(|v| csr.above(v.index()).len()).sum();
        csr.rows(vertices, entries, |j| position[j])
    }
}

impl<T: Real, J: PrimInt> LonePivot<T> for Counted<'_, T, J> {
    fn lone(&self, v: usize) -> T {
        self.csr
            .row(v)
            .find(|&(j, _)| j == v)
            .map_or(T::zero(), |(_, a)| a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::CsrRef;

    /// The size screen reads only the partition, before `A`: a component of `1/ε` vertices after a lone vertex 0 is too large at its lowest vertex.
    #[test]
    fn a_component_of_one_over_epsilon_vertices_is_too_large_at_its_lowest_vertex() {
        let n = (1u32 << 23) + 1;
        let csr = CsrRef::new(1, &[0u32, 1], &[0], &[1.0f32]).expect("a valid input");
        let Partitioned { a, .. } = of_csr::<f32, u32, u32>(Canonical::of(csr.0));
        let partitioned = Partitioned {
            a,
            partition: Partition {
                order: (0..n).collect(),
                ends: vec![1, n],
                position: None,
            },
        };
        let error = partitioned.arrange::<f32>().err();
        assert_eq!(error, Some(BuildError::TooLarge { vertex: 1 }));
    }
}
