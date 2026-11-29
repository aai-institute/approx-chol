//! `A` as its irreducible blocks (connected components), each reduced to `M = F · A_c · F`, decided once per input.

mod block;
mod congruence;
mod decomposition;
mod forest;
mod reduction;
mod scaling;

pub(crate) use block::{Balance, Grounding};
pub(crate) use block::{BlockComplement, CoupledBlock, IrreducibleBlock};
pub(crate) use congruence::{Congruence, FactorTail};
pub(crate) use decomposition::{Components, Packed, Summands};
pub(crate) use reduction::within_band;
pub use scaling::{Clamp, ScalingOutcome, ScalingPolicy};

/// `A`'s reduced summands, covering `A` once: each vertex is in one component of its partition.
pub(crate) type Reduced<T, I> = Summands<IrreducibleBlock<T, I>, I, T>;

/// A bipartite `A`'s Schur complement onto one side, reduced; every vertex in the kept side's numbering.
pub(crate) type ReducedComplement<T, I> = Summands<BlockComplement<T, I>, I, T>;

/// PROTOTYPE(#561): scaling rounds, summed over every block.
pub(crate) static PROBE_ROUNDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// PROTOTYPE(#563): factors the scaling built, summed over every block.
pub(crate) static PROBE_OUTER: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
