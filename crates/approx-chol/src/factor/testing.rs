//! A build's steps under a default control, for tests: each expects to succeed.

use num_traits::PrimInt;

use super::schur::BipartiteBlock;
use super::sdd::Sdd;
use super::{ApproxInverse, Block, Blocks, Config, Streams, Summand};
use crate::input::{BipartiteFactorWidth2, Input, Side};
use crate::sgdd::{Packed, Reduced, ReducedComplement};
use crate::stage::{unheard, unheard_stage};
use crate::{Index, Real, ScalingPolicy, Threads};

/// `input`'s blocks, reduced.
pub(crate) fn reduced<T: Real, I: Index, J: PrimInt + Sync>(
    input: Input<'_, T, J>,
    policy: ScalingPolicy,
    threads: Threads,
) -> Reduced<T, I> {
    unheard_stage(threads, input.n(), |stage| {
        Reduced::reduce(input, policy, stage)
    })
    .expect("reduces")
}

/// `packed`, factored.
pub(crate) fn built<T: Real, I: Index, B: Summand<T, I>>(
    packed: Packed<B, T>,
    config: &Config,
    threads: Threads,
) -> ApproxInverse<T>
where
    Blocks<T>: From<Box<[Block<T, I>]>>,
{
    unheard(|scope| ApproxInverse::build(packed, config, threads, scope))
        .expect("a default control never interrupts")
}

/// `input`'s factor, in `u32`.
pub(crate) fn factored<T: Real, J: PrimInt + Sync>(
    input: Input<'_, T, J>,
    policy: ScalingPolicy,
    config: &Config,
    threads: Threads,
) -> ApproxInverse<T> {
    let reduced: Reduced<T, u32> = reduced(input, policy, threads);
    built(reduced.pack(), config, threads)
}

/// The factor of `input`'s complement onto `kept`, in `u32`.
pub(crate) fn factored_onto<T: Real, J: PrimInt + Sync>(
    input: BipartiteFactorWidth2<'_, T, J>,
    kept: Side,
    policy: ScalingPolicy,
    config: &Config,
    threads: Threads,
) -> ApproxInverse<T> {
    let complement = unheard_stage(threads, input.n(), |stage| {
        ReducedComplement::<T, u32>::reduce_onto(input, kept, policy, stage)
    })
    .expect("reduces");
    built(complement.pack(), config, threads)
}

/// `block`'s complement, formed on one thread.
pub(super) fn complemented<T: Real, I: Index>(
    block: BipartiteBlock<T, I>,
    config: &Config,
    streams: Streams,
) -> Sdd<T, I> {
    unheard_stage(Threads::ONE, 0, |stage| {
        block.complement(config, streams, stage)
    })
    .expect("a default control never interrupts")
}
