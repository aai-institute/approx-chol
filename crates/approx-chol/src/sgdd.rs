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
/// PROTOTYPE(#563): `PROBE_SCALING`'s words (`shift`, `start`).
pub(crate) fn probe_scaling(word: &str) -> bool {
    static WORDS: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let words = WORDS.get_or_init(|| std::env::var("PROBE_SCALING").unwrap_or_default());
    words.split([',', '+', ' ']).any(|w| w == word)
}

/// PROTOTYPE(#563): the shift `ε` of `PROBE_EPS`, `1e-9` by default.
pub(crate) fn probe_eps() -> f64 {
    static EPS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *EPS.get_or_init(|| {
        (std::env::var("PROBE_EPS").ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(1e-9)
    })
}

/// PROTOTYPE(#563): the path's first shift `ε₀`, `PROBE_EPS0` or 1e-5.
pub(crate) fn probe_eps0() -> f64 {
    static EPS0: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *EPS0.get_or_init(|| {
        (std::env::var("PROBE_EPS0").ok())
            .and_then(|v| v.parse().ok())
            .unwrap_or(1e-5)
    })
}

pub(crate) static PROBE_OUTER: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
