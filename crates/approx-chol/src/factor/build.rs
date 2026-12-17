//! The build: one call on every thread, or a reduction and its factoring as two stages under a named budget.

use inflight::{try_run, Control, Level, Outcome, Scope};
use num_traits::PrimInt;
use rayon::iter::Either;

use super::{ApproxInverse, FormedBlock, Indexed, Summand};
use crate::input::{BipartiteFactorWidth2, Input, Side};
use crate::order::Slots;
use crate::sgdd::{
    BlockComplement, IrreducibleBlock, Packed, Reduced, ReducedBlock, ReducedComplement, Report,
    Summands,
};
use crate::{
    Build, BuildError, BuildEvent, Clamp, Config, Real, ScaleVector, ScalingPolicy, Stage, Threads,
};

/// Factorizes any [`Input`] with [`Config::default`] and [`ScalingPolicy::default`], to the end: [`factorize_with`] under [`Control::default`], which never interrupts.
pub fn factorize<'a, T, I, M>(input: M) -> Result<ApproxInverse<T>, BuildError>
where
    T: Real,
    I: PrimInt + Sync + 'a,
    M: Into<Input<'a, T, I>>,
{
    let (config, scaling) = (Config::default(), ScalingPolicy::default());
    factorize_with(input, config, scaling, Control::default())
}

/// Factorizes any [`Input`] on every thread under `control`: [`Sgdd::reduce`] under `scaling`, then [`Sgdd::factor`] under `config`, each a scope of a [`Build::Factorize`]. An interrupted build leaves nothing behind.
///
/// # Errors
/// Why the input did not reduce, or [`BuildError::Interrupted`].
pub fn factorize_with<'a, T, I, M>(
    input: M,
    config: Config,
    scaling: ScalingPolicy,
    control: Control<'_, Build>,
) -> Result<ApproxInverse<T>, BuildError>
where
    T: Real,
    I: PrimInt + Sync + 'a,
    M: Into<Input<'a, T, I>>,
{
    ended(try_run(control, Build::Factorize, |call| {
        let sgdd = call.nest(|control| Sgdd::reduce(input, scaling, Threads::All, control))?;
        call.nest(|control| sgdd.factor(config, Threads::All, control))
    }))
}

/// Factors a bipartite `A`'s Schur complement onto its `kept` side on every thread under `control`: [`Complement::reduce_onto`], then [`Complement::factor`], each a scope of a [`Build::Factorize`]. An interrupted build leaves nothing behind.
///
/// # Errors
/// Why the input did not reduce, or [`BuildError::Interrupted`].
pub fn factorize_complement<T: Real, I: PrimInt + Sync>(
    input: BipartiteFactorWidth2<'_, T, I>,
    kept: Side,
    config: Config,
    scaling: ScalingPolicy,
    control: Control<'_, Build>,
) -> Result<ApproxInverse<T>, BuildError> {
    ended(try_run(control, Build::Factorize, |call| {
        let complement = call
            .nest(|control| Complement::reduce_onto(input, kept, scaling, Threads::All, control))?;
        call.nest(|control| complement.factor(config, Threads::All, control))
    }))
}

/// The build's result, its interruption a [`BuildError::Interrupted`].
fn ended<R>(built: Result<Outcome<R>, BuildError>) -> Result<R, BuildError> {
    Ok(built?.into_result()?)
}

/// Built only by [`Sgdd::reduce`]: `A` in symmetric generalized diagonally dominant form, each irreducible block scaled to dominance.
#[derive(Clone, Debug)]
pub struct Sgdd<T = f64>(Indexed<PackedSgdd<T, u32>, PackedSgdd<T, u64>>);

/// Built only by [`Complement::reduce_onto`]: a bipartite `A` reduced as [`Sgdd`] reduces it, each block's complement onto the kept side formed when it is factored.
#[derive(Clone, Debug)]
pub struct Complement<T = f64>(Indexed<PackedComplement<T, u32>, PackedComplement<T, u64>>);

/// Built only by [`Complement::form`]: each block's complement formed onto its kept side under the [`Config`] it will be factored under, the block's coupling to its eliminated side and any sampled fill freed, so only the factor is left to build.
pub struct FormedComplement<T = f64> {
    blocks: Indexed<PackedFormed<T, u32>, PackedFormed<T, u64>>,
    config: Config,
}

/// A reduction packed for its factor, its indices in `I`.
type PackedSgdd<T, I> = Packed<IrreducibleBlock<T, I>, T>;

/// A reduced complement packed for its factor, its indices in `I`.
type PackedComplement<T, I> = Packed<BlockComplement<T, I>, T>;

/// Formed complements packed for their factor, their indices in `I`.
type PackedFormed<T, I> = Packed<FormedBlock<T, I>, T>;

impl<N, W> Indexed<N, W> {
    /// `narrow` while `u32` indexes a cover's two sheets and its ground, the most slots any block of `n` vertices takes, else `wide`.
    fn of<E>(
        n: usize,
        narrow: impl FnOnce() -> Result<N, E>,
        wide: impl FnOnce() -> Result<W, E>,
    ) -> Result<Self, E> {
        Ok(match u32::try_from(n.saturating_mul(2).saturating_add(1)) {
            Ok(_) => Self::U32(narrow()?),
            Err(_) => Self::U64(wide()?),
        })
    }
}

impl<B: ReducedBlock, C: ReducedBlock, T> Indexed<Packed<B, T>, Packed<C, T>> {
    fn components(&self) -> impl ExactSizeIterator<Item = ReducedComponent<'_>> {
        match self {
            Self::U32(packed) => Either::Left(ReducedComponent::of(packed)),
            Self::U64(packed) => Either::Right(ReducedComponent::of(packed)),
        }
    }
}

impl<T: Real, B: Summand<T, u32>, C: Summand<T, u64>> Indexed<Packed<B, T>, Packed<C, T>> {
    fn factor(
        self,
        config: &Config,
        threads: Threads,
        scope: &Scope<'_, Build>,
    ) -> Result<ApproxInverse<T>, BuildError> {
        let factor = on!(self, packed => ApproxInverse::build(packed, config, threads, scope))?;
        scope.event_at(Level::Info, || BuildEvent::Factored {
            n: factor.n(),
            steps: factor.n_steps(),
            nnz: factor.nnz(),
            bytes: factor.bytes(),
        });
        Ok(factor)
    }
}

/// What a reduction made, and each component it clamped or grounded unproven, as `scope` hears them.
fn report_reduced<'r, C: ExactSizeIterator<Item = ReducedComponent<'r>>>(
    scope: &Scope<'_, Build>,
    components: impl Fn() -> C,
) {
    scope.event_at(Level::Info, || {
        let (mut null_vector, mut perron, mut clamped) = (0, 0, 0);
        for c in components() {
            match c.scale_vector() {
                ScaleVector::NullVector => null_vector += 1,
                ScaleVector::PerronVector { .. } => perron += 1,
                _ => {}
            }
            clamped += usize::from(c.clamp().is_some());
        }
        BuildEvent::Reduced {
            coupled: components().len(),
            null_vector,
            perron,
            clamped,
        }
    });
    if scope.hears(Level::Warn) {
        for (component, c) in components().enumerate() {
            if let Some(clamp) = c.clamp() {
                let violation = clamp.violation;
                scope.event_at(Level::Warn, || BuildEvent::Clamped {
                    component,
                    violation,
                });
            }
            if c.grounding_unproven() {
                scope.event_at(Level::Warn, || BuildEvent::GroundingUnproven { component });
            }
        }
    }
}

impl<T: Real> Sgdd<T> {
    /// Reduces any [`Input`] under `threads` and `control`, a [`Build::Reduce`], scaling each block short of dominance under `scaling`; nothing after this reads `input`.
    ///
    /// # Errors
    /// Why the input did not reduce, or [`BuildError::Interrupted`].
    pub fn reduce<'a, I, M>(
        input: M,
        scaling: ScalingPolicy,
        threads: Threads,
        control: Control<'_, Build>,
    ) -> Result<Self, BuildError>
    where
        I: PrimInt + Sync + 'a,
        M: Into<Input<'a, T, I>>,
    {
        let input = input.into();
        ended(try_run(control, Build::Reduce, |scope| {
            scope.event_at(Level::Info, || input.event());
            let reduced = Stage::counting(scope, threads, input.n(), |stage| {
                let narrow = || Reduced::reduce(input, scaling, stage).map(Summands::pack);
                let wide = || Reduced::reduce(input, scaling, stage).map(Summands::pack);
                Indexed::of(input.n(), narrow, wide)
            })?;
            report_reduced(scope, || reduced.components());
            Ok(Self(reduced))
        }))
    }

    /// One per coupled component of `A`, in the order [`ApproxInverse::components`] will list them, ahead of the isolated vertices.
    pub fn components(&self) -> impl ExactSizeIterator<Item = ReducedComponent<'_>> {
        self.0.components()
    }

    /// Factors each block under `threads` and `control`, a [`Build::Factor`]; clone first to factor again under another `config`, or to keep the reduction past an interruption.
    ///
    /// It takes the reduction for memory, as LAPACK's `DPOTRF` gives up `A`: each block's input is freed once that block is factored, so the peak stays near the larger of reduction and factor rather than their sum.
    ///
    /// # Errors
    /// [`BuildError::Interrupted`], its only error.
    pub fn factor(
        self,
        config: Config,
        threads: Threads,
        control: Control<'_, Build>,
    ) -> Result<ApproxInverse<T>, BuildError> {
        ended(try_run(control, Build::Factor, |scope| {
            self.0.factor(&config, threads, scope)
        }))
    }
}

impl<T: Real> Complement<T> {
    /// Reduces a bipartite `A` under `threads` and `control`, as [`Sgdd::reduce`] does, to factor its Schur complement onto its `kept` side.
    ///
    /// # Errors
    /// Why the input did not reduce, or [`BuildError::Interrupted`].
    pub fn reduce_onto<I: PrimInt + Sync>(
        input: BipartiteFactorWidth2<'_, T, I>,
        kept: Side,
        scaling: ScalingPolicy,
        threads: Threads,
        control: Control<'_, Build>,
    ) -> Result<Self, BuildError> {
        ended(try_run(control, Build::Reduce, |scope| {
            scope.event_at(Level::Info, || Input::from(input).event());
            let reduced = Stage::counting(scope, threads, input.n(), |stage| {
                let narrow = || {
                    ReducedComplement::reduce_onto(input, kept, scaling, stage).map(Summands::pack)
                };
                let wide = || {
                    ReducedComplement::reduce_onto(input, kept, scaling, stage).map(Summands::pack)
                };
                Indexed::of(input.n(), narrow, wide)
            })?;
            report_reduced(scope, || reduced.components());
            Ok(Self(reduced))
        }))
    }

    /// One per coupled component of `A`, on its kept vertices, in the order [`ApproxInverse::components`] will list them, ahead of the isolated vertices.
    pub fn components(&self) -> impl ExactSizeIterator<Item = ReducedComponent<'_>> {
        self.0.components()
    }

    /// Forms each block's complement under [`Config::complement`], a block a task under `threads`, freeing each block's coupling to its eliminated side and the sampled fill: the first half of [`factor`](Self::factor), so a caller can hold several formed complements, factoring each on the side while it forms the next, without holding their inputs at once.
    ///
    /// Under `control`, a [`Build::Form`]; an interrupted form frees what it formed; clone first to keep the reduction past an interruption.
    ///
    /// # Errors
    /// [`BuildError::Interrupted`], its only error.
    pub fn form(
        self,
        config: Config,
        threads: Threads,
        control: Control<'_, Build>,
    ) -> Result<FormedComplement<T>, BuildError> {
        ended(try_run(control, Build::Form, |scope| {
            let n = on!(&self.0, packed => packed.order.n());
            let blocks = Stage::counting(scope, threads, n, |stage| match self.0 {
                Indexed::U32(packed) => packed
                    .map(stage, |b, s| b.form(&config, s))
                    .map(Indexed::U32),
                Indexed::U64(packed) => packed
                    .map(stage, |b, s| b.form(&config, s))
                    .map(Indexed::U64),
            })?;
            Ok(FormedComplement { blocks, config })
        }))
    }

    /// Forms each block's complement under [`Config::complement`] and factors it under `threads`, each block's input freed once that block is factored, as [`Sgdd::factor`] frees it; the factor's vertex `k` is the kept side's `k`-th. Bit for bit [`form`](Self::form) then [`FormedComplement::factor`], whose peak holds every block's formed complement at once.
    ///
    /// Under `control`, a [`Build::Factor`]; an interrupted factor frees what it formed and factored; clone first to keep the reduction past an interruption.
    ///
    /// # Errors
    /// [`BuildError::Interrupted`], its only error.
    pub fn factor(
        self,
        config: Config,
        threads: Threads,
        control: Control<'_, Build>,
    ) -> Result<ApproxInverse<T>, BuildError> {
        ended(try_run(control, Build::Factor, |scope| {
            self.0.factor(&config, threads, scope)
        }))
    }
}

impl<T: Real> FormedComplement<T> {
    /// Factors each formed complement under the [`Config`] it was formed under, as [`Complement::factor`] would have: a block a task under `threads`, each block's Cholesky on its task's thread.
    ///
    /// Under `control`, a [`Build::Factor`]; an interrupted factor frees what it factored.
    ///
    /// # Errors
    /// [`BuildError::Interrupted`], its only error.
    pub fn factor(
        self,
        threads: Threads,
        control: Control<'_, Build>,
    ) -> Result<ApproxInverse<T>, BuildError> {
        ended(try_run(control, Build::Factor, |scope| {
            self.blocks.factor(&self.config, threads, scope)
        }))
    }
}

impl<T> core::fmt::Debug for FormedComplement<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let blocks = on!(&self.blocks, packed => packed.coupled.len());
        f.debug_struct("FormedComplement")
            .field("blocks", &blocks)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// A coupled component of `A`, borrowed from its reduction before factoring: what its [`Component`](crate::Component) will report, and the vector it was scaled by.
#[derive(Clone, Copy, Debug)]
pub struct ReducedComponent<'s> {
    slots: Slots<'s>,
    report: &'s Report,
}

impl<'s> ReducedComponent<'s> {
    /// Each coupled block of `packed` on its set of the order.
    fn of<B: ReducedBlock, T>(packed: &'s Packed<B, T>) -> impl ExactSizeIterator<Item = Self> {
        (packed.coupled.iter().enumerate()).map(|(k, block)| Self {
            slots: packed.order.slots(k),
            report: block.report(),
        })
    }

    /// Its vertices in the factored matrix's numbering, in the order its factor will number them, as [`Component::vertices`](crate::Component::vertices) lists them.
    pub fn vertices(self) -> impl ExactSizeIterator<Item = usize> + 's {
        self.slots.vertices()
    }

    /// How the reduction clamped its rows to make it dominant, if it did; a complement's is its whole block's.
    pub fn clamp(self) -> Option<&'s Clamp> {
        self.report.clamp()
    }

    /// Whether it will be grounded or floated on a scaling that did not settle, as [`Component::grounding_unproven`](crate::Component::grounding_unproven) reads it.
    pub fn grounding_unproven(self) -> bool {
        self.report.grounding_unproven()
    }

    /// The vector its scales were taken from; a complement's is its whole block's.
    pub fn scale_vector(self) -> ScaleVector {
        self.report.vector()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::factor::testing::reduced;
    use crate::input::CsrRef;

    /// Two `D L D` paths, `D` over two decades, apart by a lone vertex: neither dominant, so each clamps when no scaling step may run.
    fn clamped() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
        let d = [1.0, 30.0, 0.5, 100.0, 2.0, 0.0, 1.0, 50.0, 0.2, 10.0];
        let (mut ptrs, mut columns, mut values) = (vec![0u32], vec![], vec![]);
        for i in 0..d.len() {
            let path = |j: usize| j / 5 == i / 5 && j != 5 && i != 5;
            let neighbors = [i.checked_sub(1), Some(i + 1)].into_iter().flatten();
            let neighbors: Vec<usize> = neighbors.filter(|&j| j < d.len() && path(j)).collect();
            let mut row: Vec<(usize, f64)> = neighbors.iter().map(|&j| (j, -d[i] * d[j])).collect();
            let diagonal = match i {
                5 => 1.0,
                _ => d[i] * d[i] * neighbors.len() as f64,
            };
            row.push((i, diagonal));
            row.sort_by_key(|&(j, _)| j);
            for (j, value) in row {
                columns.push(j as u32);
                values.push(value);
            }
            ptrs.push(columns.len() as u32);
        }
        (ptrs, columns, values)
    }

    type Read = (Vec<usize>, Option<Clamp>, ScaleVector, bool);

    fn read<'s>(components: impl Iterator<Item = ReducedComponent<'s>>) -> Vec<Read> {
        let read = |c: ReducedComponent<'_>| {
            let vertices = c.vertices().collect();
            (
                vertices,
                c.clamp().cloned(),
                c.scale_vector(),
                c.grounding_unproven(),
            )
        };
        components.map(read).collect()
    }

    /// The `u64` arm reads the components the `u32` arm reads, on the same vertices in the same order.
    #[test]
    fn the_wide_index_reads_the_clamps_the_narrow_one_reads() {
        let (ptrs, columns, values) = clamped();
        let csr = CsrRef::new(ptrs.len() - 1, &ptrs, &columns, &values).expect("valid csr");
        let policy = ScalingPolicy::new(0.0, 0).expect("valid policy");
        let narrow: Reduced<f64, u32> = reduced(csr.into(), policy, Threads::All);
        let wide: Reduced<f64, u64> = reduced(csr.into(), policy, Threads::All);
        let narrow: Indexed<_, PackedSgdd<f64, u64>> = Indexed::U32(narrow.pack());
        let wide: Indexed<PackedSgdd<f64, u32>, _> = Indexed::U64(wide.pack());
        let components = read(narrow.components());
        let clamped = components.iter().filter(|c| c.1.is_some()).count();
        assert_eq!(clamped, 2, "{components:?}");
        assert_eq!(read(wide.components()), components);
    }
}
