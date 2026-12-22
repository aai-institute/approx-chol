//! One pivot's star eliminated by a sampled clique tree (GKS 2023, Algorithm 6; AC is its `k = l = 1`): its column and fill.

mod cdf;
mod copies;
mod star;

use rand::rngs::Xoshiro256PlusPlus;

use super::sign::Sign;
use crate::{narrow, widen, Index, Real};
use cdf::{draw_after, suffix_past};
pub(super) use copies::{Copies, Degrees, Multi, Single};
use star::StarEntry;

/// A duplicate's `(copies, weight)` absorbed into a held pair's under `split`: weights by [`Sign::merge`], copies summed and capped; returns the magnitude the sum cancelled.
#[inline(always)] // Out of line, the star's AC2 merge measured +2% of a bipartite build.
pub(super) fn absorb<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
    sign: S,
    split: C,
    (copies, weight): (&mut C, &mut T),
    duplicate: (C, T),
) -> T {
    let (merged, gain) = sign.merge(*weight, duplicate.1);
    *weight = merged;
    // Capped as the sum grows, which keeps the cap of the whole sum: no input exceeds the split.
    *copies = split.cap(copies.get().saturating_add(duplicate.0.get()));
    gain
}

/// An edge `(lo, hi, copies, weight)`, `lo < hi`, its weight summed over its copies.
pub(super) type Pair<T, I, C> = (I, I, C, T);

/// A pivot's fill, one [`Pair`] per entry and partner.
pub(super) type Fill<T, I, C> = Vec<Pair<T, I, C>>;

/// A pivot's elimination, reused across pivots; AC and AC2 differ only in `C`.
pub(super) struct CliqueTreeSampler<T, I, C: Copies> {
    /// A pivot's deduplicated neighborhood in clique-tree order.
    entries: Vec<StarEntry<T, I, C>>,
    /// Grown on first need to the highest neighbor a star has scattered.
    scatter: Vec<I>,
    /// The star's weights' prefix sums, heaviest last, so each suffix's draw range is one subtraction; `f64`, as `f32` loses short suffixes (#275).
    cumsum: Vec<f64>,
    split: C,
    /// The least weight a fill edge takes.
    least: T,
    /// Scratch [`Copies::draw`] reuses across entries; one copy never touches it.
    tally: Vec<(usize, u32)>,
    /// A signed star's neighbors its merges cancelled to zero: coupled no more, but moved.
    dropped: Vec<I>,
}

impl<T: Real, I: Index, C: Copies> CliqueTreeSampler<T, I, C> {
    /// `split` caps every merge, so one sampler cannot mix two.
    pub(super) fn new(split: C) -> Self {
        Self::at_least(T::min_positive_value(), split)
    }

    /// No fill weighs below `least`, for weights a narrower scalar's factor is stored from.
    pub(super) fn at_least(least: T, split: C) -> Self {
        Self {
            entries: Vec::new(),
            scatter: Vec::new(),
            cumsum: Vec::new(),
            split,
            least,
            tally: Vec::new(),
            dropped: Vec::new(),
        }
    }

    /// Samples the merged star's clique tree into `fill` as `w_i (S_{>i} / d)`, after what its merges cancelled; returns `d` and each neighbor's share `w/d`.
    pub(super) fn eliminate<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        neighbors: impl Iterator<Item = (I, C, T)>,
        fill: &mut Fill<T, I, C>,
        sign: S,
    ) -> (f64, impl Iterator<Item = (I, f64)> + '_) {
        let d = self.pivot(draws, neighbors, fill, sign);
        (d, self.shares(d))
    }

    /// [`eliminate`](Self::eliminate)'s `d`, done with `neighbors` once it returns.
    pub(super) fn pivot<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        neighbors: impl Iterator<Item = (I, C, T)>,
        fill: &mut Fill<T, I, C>,
        sign: S,
    ) -> f64 {
        self.refill(neighbors, sign, |edge| fill.push(edge));
        (self.sample::<S, false>(draws, |edge| fill.push(edge), sign, 0.0))
            .expect("a pivot of a connected graph has a neighbor")
    }

    /// The pivoted star's shares `w/d`.
    pub(super) fn shares(&self, d: f64) -> impl Iterator<Item = (I, f64)> + '_ {
        (self.entries.iter()).map(move |entry| (entry.neighbor, widen(entry.weight) / d))
    }

    /// A neighborhood with no duplicate, as a row of `C` is, consuming its star's own `draws` so no task boundary moves one; every neighbor splits alike, so raw weights sort once; fill only, as the complement holds its pivots; `ground` joins the degree, never the tree. The fill comes in any order within the star: the caller must sum each pair once per star, as the complement's buckets do.
    pub(super) fn eliminate_unique<S: Sign<T, I>>(
        &mut self,
        mut rng: Xoshiro256PlusPlus,
        neighbors: impl Iterator<Item = (I, T)>,
        ground: f64,
        fill: impl FnMut(Pair<T, I, C>),
        sign: S,
    ) {
        self.refill_unique(neighbors, sign);
        self.sample::<S, true>(&mut rng, fill, sign, ground);
    }

    /// Prepares the star's CDF, then fills `per_copy(w_i (S_{>i} / d))` per copy of each entry but the heaviest, each copy drawing past it, `d` counting `ground` past the entries; `d`, unless the star is empty.
    /// `ANY_ORDER`: the star's fill may come in any order, as [`eliminate_unique`](Self::eliminate_unique)'s does.
    fn sample<S: Sign<T, I>, const ANY_ORDER: bool>(
        &mut self,
        rng: &mut Xoshiro256PlusPlus,
        mut fill: impl FnMut(Pair<T, I, C>),
        sign: S,
        ground: f64,
    ) -> Option<f64> {
        let (entries, least) = (&self.entries, self.least);
        let (_, rest) = entries.split_last()?;
        self.cumsum.clear();
        let mut acc = 0.0;
        for entry in entries {
            acc += widen(sign.magnitude(entry.weight));
            self.cumsum.push(acc);
        }
        let d = suffix_past(&self.cumsum, None) + ground;
        debug_assert!(
            d.is_finite() && d > 0.0,
            "positive weights under the diagonal bound"
        );
        for (i, entry) in rest.iter().enumerate() {
            let magnitude = widen(sign.magnitude(entry.weight));
            let total: T = narrow(magnitude * (suffix_past(&self.cumsum, Some(i)) / d));
            // Clamped, never dropped: the clique tree keeps the star's neighbors connected, and every weight's inverse finite.
            let weight = (entry.copies).per_copy(total).max(least);
            let draw = || draw_after(&self.cumsum, rng, i);
            let window = i + 1..entries.len();
            let drawn = (entry.copies).draw::<T, ANY_ORDER>(&mut self.tally, window, weight, draw);
            for (at, copies, weight) in drawn {
                let other = entries[at];
                let (lo, hi) = (
                    entry.neighbor.min(other.neighbor),
                    entry.neighbor.max(other.neighbor),
                );
                fill((
                    lo,
                    hi,
                    copies,
                    sign.fill(entry.weight, other.weight, weight, hi),
                ));
            }
        }
        Some(d)
    }
}
