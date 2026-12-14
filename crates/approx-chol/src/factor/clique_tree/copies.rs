use std::ops::Range;

use crate::Real;

/// An edge's virtual copies; AC is AC2 at one copy per edge, so this trait is the whole difference.
pub(in crate::factor) trait Copies: Copy + Send + Sync {
    type Degrees: Degrees;

    fn get(&self) -> u32;
    fn per_copy<T: Real>(&self, total: T) -> T;

    /// The copies kept of `copies` merged ones.
    fn cap(self, copies: u32) -> Self;

    /// Draws a partner position in `window` per copy; yields each distinct one once, with the copies that drew it and their summed `per_copy` weight, first drawn first. `ANY_ORDER`: the caller's fill order reaches no bits, so they may come in any order.
    fn draw<'a, T: Real, const ANY_ORDER: bool>(
        self,
        tally: &'a mut Vec<(usize, u32)>,
        window: Range<usize>,
        per_copy: T,
        draw: impl FnMut() -> usize,
    ) -> impl Iterator<Item = (usize, Self, T)> + 'a;
}

/// Each vertex's copies over its incident edges, kept as edges come and go.
pub(in crate::factor) trait Degrees: Default {
    fn load(&mut self, n: usize);
    fn add(&mut self, v: usize, copies: u32);
    fn remove(&mut self, v: usize, copies: u32);
    fn release(&mut self, v: usize);
    fn get(&self, v: usize, len: u32) -> u64;
}

/// One copy per edge: a vertex's edge count is its degree.
#[derive(Default)]
pub(in crate::factor) struct EdgeCounts;

impl Degrees for EdgeCounts {
    fn load(&mut self, _: usize) {}

    fn add(&mut self, _: usize, _: u32) {}

    fn remove(&mut self, _: usize, _: u32) {}

    fn release(&mut self, _: usize) {}

    fn get(&self, _: usize, len: u32) -> u64 {
        u64::from(len)
    }
}

/// Summed per vertex: summing a hub's list per pivot would cost its degree.
#[derive(Default)]
pub(in crate::factor) struct CopySums(Vec<u64>);

impl Degrees for CopySums {
    fn load(&mut self, n: usize) {
        self.0.clear();
        self.0.resize(n, 0);
    }

    fn add(&mut self, v: usize, copies: u32) {
        self.0[v] += u64::from(copies);
    }

    fn remove(&mut self, v: usize, copies: u32) {
        self.0[v] -= u64::from(copies);
    }

    fn release(&mut self, v: usize) {
        self.0[v] = 0;
    }

    fn get(&self, v: usize, _: u32) -> u64 {
        self.0[v]
    }
}

#[derive(Clone, Copy)]
pub(in crate::factor) struct Single;

/// Virtual copy count: AC2's `k`, lowered by the merge cap, or the copies of one entry that drew one partner.
#[derive(Clone, Copy)]
pub(in crate::factor) struct Multi(u32);

impl Multi {
    /// AC2 at `k ≥ 2` copies; fewer is AC.
    pub(in crate::factor) fn split(k: u32) -> Option<Self> {
        (k >= 2).then_some(Self(k))
    }

    /// Each copy's partner, each distinct one in `drawn` once, first drawn first, with its count.
    fn scanned(self, drawn: &mut Vec<(usize, u32)>, mut draw: impl FnMut() -> usize) {
        drawn.clear();
        drawn.push((draw(), 1));
        // Scanned, not sorted: sorting random draws mispredicts (bip_wide +26% cycles).
        for _ in 1..self.0 {
            let at = draw();
            match drawn.iter_mut().find(|(seen, _)| *seen == at) {
                Some((_, copies)) => *copies += 1,
                None => drawn.push((at, 1)),
            }
        }
    }

    /// As [`scanned`](Self::scanned), each partner counted at its place in `window` and listed by place: no draw searches the ones before it, and no branch asks whether a place drew.
    fn counted(
        self,
        drawn: &mut Vec<(usize, u32)>,
        window: Range<usize>,
        mut draw: impl FnMut() -> usize,
    ) {
        let mut counts = [0u32; FILLED_WINDOW];
        for _ in 0..self.0 {
            let at = draw();
            debug_assert!(
                window.contains(&at),
                "a draw past the window would go uncounted"
            );
            counts[at - window.start] += 1;
        }
        // Each place below the final length is written before it is read.
        drawn.resize(window.len(), (0, 0));
        let mut len = 0;
        for (at, &copies) in counts[..window.len()].iter().enumerate() {
            drawn[len] = (window.start + at, copies);
            len += usize::from(copies > 0);
        }
        drawn.truncate(len);
    }

    /// Each distinct partner in `drawn` with its copies and their summed `per_copy` weight.
    fn tallied<T: Real>(
        drawn: &[(usize, u32)],
        per_copy: T,
    ) -> impl Iterator<Item = (usize, Self, T)> + '_ {
        drawn.iter().map(move |&(at, copies)| {
            let weight = per_copy * T::from(copies).expect("a copy count is a float");
            (at, Self(copies), weight)
        })
    }
}

/// Places a window may have for [`Multi::counted`]: a star's draws are counted by place where its window has no more places than copies and at most this many. Copies 8 on within's difficult panel (40M, one thread, three runs): places up to the copies took 0.62x the scan's sampling time, up to twice the copies 0.58x; at copies 2 they took 1.04x and 1.18x.
const FILLED_WINDOW: usize = 32;

impl Copies for Single {
    type Degrees = EdgeCounts;

    fn get(&self) -> u32 {
        1
    }

    fn per_copy<T: Real>(&self, total: T) -> T {
        total
    }

    fn cap(self, _: u32) -> Self {
        Self
    }

    fn draw<'a, T: Real, const ANY_ORDER: bool>(
        self,
        _: &'a mut Vec<(usize, u32)>,
        _: Range<usize>,
        per_copy: T,
        mut draw: impl FnMut() -> usize,
    ) -> impl Iterator<Item = (usize, Self, T)> + 'a {
        std::iter::once((draw(), self, per_copy))
    }
}

impl Copies for Multi {
    type Degrees = CopySums;

    fn get(&self) -> u32 {
        self.0
    }

    fn per_copy<T: Real>(&self, total: T) -> T {
        total / T::from(self.0).expect("a copy count is a float")
    }

    fn cap(self, copies: u32) -> Self {
        Self(copies.min(self.0))
    }

    fn draw<'a, T: Real, const ANY_ORDER: bool>(
        self,
        drawn: &'a mut Vec<(usize, u32)>,
        window: Range<usize>,
        per_copy: T,
        draw: impl FnMut() -> usize,
    ) -> impl Iterator<Item = (usize, Self, T)> + 'a {
        debug_assert!(self.0 > 0, "a capped entry keeps a copy");
        let filled = window.len() <= FILLED_WINDOW && window.len() <= self.0 as usize;
        match ANY_ORDER && filled {
            true => self.counted(drawn, window, draw),
            false => self.scanned(drawn, draw),
        }
        Self::tallied(drawn, per_copy)
    }
}

#[cfg(test)]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;

    use super::*;

    proptest! {
        /// The same draws counted by place as scanned, ordered by place: each partner once, with the copies that drew it, whichever path the window takes.
        #[test]
        fn counted_draws_are_the_scanned_ones_by_place(
            start in 0usize..5,
            places in 1usize..=FILLED_WINDOW,
            draws in vec(any::<prop::sample::Index>(), 2..=40),
        ) {
            let split = Multi::split(draws.len() as u32).expect("AC2");
            let window = start..start + places;
            let source = || {
                let mut next = draws.iter();
                move || start + next.next().expect("a draw per copy").index(places)
            };
            let mut scanned = Vec::new();
            split.scanned(&mut scanned, source());
            scanned.sort_unstable();
            let mut counted = Vec::new();
            split.counted(&mut counted, window.clone(), source());
            prop_assert_eq!(&counted, &scanned);
            let mut tally = Vec::new();
            let mut yielded: Vec<_> = (split.draw::<f64, true>(&mut tally, window, 1.0, source()))
                .map(|(at, copies, w)| (at, copies.get(), w))
                .collect();
            yielded.sort_unstable_by_key(|&(at, _, _)| at);
            let want: Vec<_> = scanned.iter().map(|&(at, c)| (at, c, f64::from(c))).collect();
            prop_assert_eq!(yielded, want);
        }
    }
}
