mod lists;

use self::lists::Lists;
use crate::factor::clique_tree::{absorb, Copies, Degrees, Pair};
use crate::factor::sdd::Sdd;
use crate::factor::sign::Sign;
use crate::{argmax, widen, Index, Real};

/// Whether a pivot's fill is searched for in the shorter of its ends' lists, so a duplicate merges into its pair and the degrees count it once.
///
/// A search costs that list's length; an unmerged duplicate costs only a degree too high, which matters where it moves the order. Banded and fixest fill nearly always lands on a held pair (96-100%), the fronts it inflates then lose the order to fresh vertices (banded 55 PCG iterations instead of 14, fixest 5M 39 instead of 17); power-law and person × firm fill rarely does (2-20%) until the remainder is nearly complete, where searches cost their builds up to 4x.
/// The ground edges a signed cancellation owes are the pivot's fill too, so they search under, and count toward, the same record.
pub(super) struct FillSearch {
    /// The pivot's stored entries; a list within twice them belongs to a vertex near the order's minimum.
    pivot_entries: u32,
    /// Its searches so far that found the pair, and that did not.
    found: u32,
    missed: u32,
    /// More pivots left than four times its neighbors, and earlier fill [landing](Landings) on held pairs.
    /// At most that many left, the remainder is nearly complete and every order of it fills alike (2-4 measured alike, 8 cost bands 0.5-1.5 PCG iterations).
    pivot_searches: bool,
}

impl FillSearch {
    /// For the fill of a pivot holding `entries`, `neighbors` distinct, with `remaining` pivots left after it.
    pub(super) fn new(entries: u32, neighbors: usize, remaining: usize) -> Self {
        Self {
            pivot_entries: entries,
            found: 0,
            missed: 0,
            pivot_searches: remaining > 4 * neighbors,
        }
    }

    /// Whether a pair whose shorter list holds `shorter` entries is searched for.
    fn worth(&self, shorter: u32) -> bool {
        // Could its ends be pivoted soon? A degree too high would pass them over.
        let competitive = shorter <= self.pivot_entries.saturating_mul(2);
        // Does this pivot's fill keep landing on held pairs? Allowing one miss, fixest took 40 PCG iterations instead of 17; 2-4 measured alike.
        let paying_off = self.missed < 3 + 2 * self.found;
        // Does the order still matter, and does fill land on held pairs?
        competitive && paying_off && self.pivot_searches
    }

    fn record(&mut self, found: bool) {
        if found {
            self.found += 1;
        } else {
            self.missed += 1;
        }
    }
}

/// Earlier pivots' searches that found their pair, and that did not: whether the next pivot searches at all.
///
/// Counting a duplicate once pays only where fill lands on held pairs nearly always (banded 100%, fixest 93-96%). Grids (22-49%) order better counting it in full: 1000² took 47 PCG iterations instead of 42. AKM-like fill (37-75%) scans lists of 100+ entries: its builds cost 20% more for no fewer iterations.
#[derive(Default)]
pub(super) struct Landings {
    found: u64,
    missed: u64,
}

impl Landings {
    /// While three times its misses stay within its finds plus eight, about three in four found, the first two misses free; and every eighth pivot, so a closed record still gathers evidence.
    /// Thresholds 1/2-4/5 and periods 4-16 measured alike; probing only each pivot's first push, the record closed on fixest, whose first pushes land half as often as the rest (5M 41 PCG iterations instead of 17).
    fn open(&self, remaining: usize) -> bool {
        3 * self.missed <= self.found + 8 || remaining.is_multiple_of(8)
    }

    /// The search for the fill of a pivot holding `entries`, `neighbors` distinct, with `remaining` pivots left after it.
    pub(super) fn search(&self, entries: u32, neighbors: usize, remaining: usize) -> FillSearch {
        let mut search = FillSearch::new(entries, neighbors, remaining);
        search.pivot_searches &= self.open(remaining);
        search
    }

    /// Adds a pivot's searches, halving the record past 256, so a block whose fill turns to landing reopens within a few hundred searches; never halving measured alike.
    pub(super) fn add(&mut self, search: &FillSearch) {
        self.found += u64::from(search.found);
        self.missed += u64::from(search.missed);
        if self.found + self.missed > 256 {
            (self.found, self.missed) = (self.found / 2, self.missed / 2);
        }
    }
}

/// An edge, stored once; each end's list holds its place. Eliminating one end leaves it a hole in the other's list, which that end's next fill edge fills where it lies, so the store grows only where a pivot's fill outnumbers its edges.
#[derive(Clone, Copy, Debug)]
struct Edge<I, C> {
    ends: [I; 2],
    /// A hole's holds the next hole of its list.
    weight: Weight,
    copies: C,
}

/// An `f64` at `u32`'s alignment.
#[derive(Clone, Copy, Debug)]
#[repr(Rust, packed(4))]
struct Weight(f64);

const NONE: u32 = u32::MAX;

fn chained(next: u32) -> Weight {
    Weight(f64::from_bits(u64::from(next)))
}

impl Weight {
    fn next(self) -> u32 {
        let weight = self.0;
        weight.to_bits() as u32
    }
}

/// A vertex's first hole and how many edges its list holds beside them.
#[derive(Clone, Copy, Debug)]
struct Head {
    hole: u32,
    len: u32,
}

/// The mutable graph minimum-degree eliminates; a grounded one carries its ground as the last vertex. Its weights are `f64` whatever the scalar: a pair's fill merges into it pivot after pivot, and a running `f32` sum drifts with them (#631).
pub(super) struct EliminationGraph<I, C: Copies> {
    edges: Vec<Edge<I, C>>,
    lists: Lists<u32, I>,
    heads: Vec<Head>,
    /// Edges in no list, chained.
    free: u32,
    degrees: C::Degrees,
}

fn nobody<I: Index>() -> I {
    I::max_value()
}

impl<I: Index, C: Copies> EliminationGraph<I, C> {
    pub(super) fn new() -> Self {
        Self {
            edges: Vec::new(),
            lists: Lists::new(),
            heads: Vec::new(),
            free: NONE,
            degrees: C::Degrees::default(),
        }
    }

    /// Each of `m`'s vertices, then its ground's, its edges plus one slot. With it the vertex no pivot eliminates: the ground, else the heaviest, as [`dense`](crate::factor::cholesky::dense) pins it, `degrees` its scratch.
    pub(super) fn room<T: Real>(m: &Sdd<T, I>, degrees: &mut Vec<T>) -> (Vec<u32>, usize) {
        let ground = m.ground();
        let mut room = vec![1u32; m.n() + usize::from(ground.is_some())];
        degrees.clear();
        if ground.is_none() {
            degrees.resize(m.n(), T::zero());
        }
        m.grounded_edges(|k, j, w| {
            for v in [k.index(), j.index()] {
                room[v] = room[v].saturating_add(1);
                if ground.is_none() {
                    degrees[v] = degrees[v] + w;
                }
            }
        });
        let last = ground.unwrap_or_else(|| argmax(degrees, |degree| degree));
        (room, last)
    }

    /// `m`'s edges in the [`room`](Self::room) it counted; its ground the order leaves out.
    pub(super) fn load<T: Real>(&mut self, m: &Sdd<T, I>, room: &[u32], split: C) {
        self.reset(room, split);
        m.grounded_edges(|k, j, w| self.push_pair(k, j, split, widen(w)));
    }

    /// `pairs` on `n` vertices, each pair once with its capped copies.
    pub(super) fn load_merged(&mut self, pairs: &[Pair<f64, I, C>], n: usize, split: C) {
        let mut room = vec![1u32; n];
        for &(k, j, _, _) in pairs {
            room[k.index()] = room[k.index()].saturating_add(1);
            room[j.index()] = room[j.index()].saturating_add(1);
        }
        self.reset(&room, split);
        drop(room);
        for &(k, j, copies, weight) in pairs {
            debug_assert!(copies.get() <= split.get(), "a merge caps every pair");
            self.push_pair(k, j, copies, weight);
        }
    }

    /// Vertex `v` edgeless, with room for `room[v]` edges.
    pub(super) fn reset(&mut self, room: &[u32], _split: C) {
        let ends: usize = room.iter().map(|&r| (r as usize).saturating_sub(1)).sum();
        self.edges.clear();
        self.edges.reserve_exact(ends / 2);
        self.lists.load(room, NONE);
        self.heads.clear();
        self.heads.resize(room.len(), Head { hole: NONE, len: 0 });
        self.free = NONE;
        self.degrees.load(room.len());
    }

    pub(super) fn n(&self) -> usize {
        self.heads.len()
    }

    /// Twice the edges: a factor's entries start near this.
    pub(super) fn edge_ends(&self) -> usize {
        self.heads.iter().map(|h| h.len as usize).sum()
    }

    /// Virtual copies, not stored entries: AC2 orders by the multigraph's degree.
    pub(super) fn degree(&self, v: usize) -> u64 {
        self.degrees.get(v, self.heads[v].len)
    }

    pub(super) fn neighbors(&self, v: usize) -> impl ExactSizeIterator<Item = (I, C, f64)> + '_ {
        Star {
            edges: &self.edges,
            at: self.lists.get(v).iter(),
            v: I::from_index(v),
            left: self.heads[v].len as usize,
        }
    }

    /// Drops `v`'s edges from both sides: each is left a hole in its other end's list, and `v`'s own holes are free.
    #[inline(never)]
    pub(super) fn eliminate_vertex(&mut self, v: usize) {
        let this = I::from_index(v);
        for &e in self.lists.get(v) {
            let edge = &mut self.edges[e as usize];
            let side = usize::from(edge.ends[1] == this);
            let other = edge.ends[1 - side];
            if other == nobody() {
                // A hole; one a cancellation took from both lists is left out of use.
                if edge.ends[side] == this {
                    edge.weight = chained(self.free);
                    self.free = e;
                }
                continue;
            }
            edge.ends[side] = nobody();
            let head = &mut self.heads[other.index()];
            edge.weight = chained(head.hole);
            head.hole = e;
            head.len -= 1;
            self.degrees.remove(other.index(), edge.copies.get());
        }
        self.heads[v] = Head { hole: NONE, len: 0 };
        self.lists.release(v);
        self.degrees.release(v);
    }

    /// `u — v` in a hole of either's list, else a free edge, else a new one.
    #[inline(always)]
    pub(super) fn push_pair(&mut self, u: I, v: I, copies: C, weight: f64) {
        self.degrees.add(u.index(), copies.get());
        self.degrees.add(v.index(), copies.get());
        self.heads[u.index()].len += 1;
        self.heads[v.index()].len += 1;
        let (hole_u, hole_v) = (self.heads[u.index()].hole, self.heads[v.index()].hole);
        let (e, held, new) = match (hole_u, hole_v) {
            (NONE, NONE) => return self.push_new(u, v, copies, weight),
            (NONE, e) => (e, v, u),
            (e, _) => (e, u, v),
        };
        let edge = &mut self.edges[e as usize];
        self.heads[held.index()].hole = edge.weight.next();
        let side = usize::from(edge.ends[1] == nobody());
        edge.ends[side] = new;
        (edge.copies, edge.weight) = (copies, Weight(weight));
        self.lists.push(new.index(), e);
    }

    #[inline(never)]
    fn push_new(&mut self, u: I, v: I, copies: C, weight: f64) {
        let edge = Edge {
            ends: [u, v],
            weight: Weight(weight),
            copies,
        };
        let e = match self.free {
            NONE => {
                let e = self.edges.len();
                assert!(e < NONE as usize, "a block exceeds 2^32 edges");
                if e == self.edges.capacity() {
                    self.edges.reserve_exact((e / 8).max(16));
                }
                self.edges.push(edge);
                e as u32
            }
            e => {
                self.free = self.edges[e as usize].weight.next();
                self.edges[e as usize] = edge;
                e
            }
        };
        self.lists.push(u.index(), e);
        self.lists.push(v.index(), e);
    }

    /// Absorbed into an `u — v` pair already held, so the degree counts it once, where `search` finds it worth a search; otherwise the star's merge absorbs the duplicate.
    #[inline(always)]
    pub(super) fn push_fill<S: Sign<f64, I>>(
        &mut self,
        (u, v, copies, weight): Pair<f64, I, C>,
        search: &mut FillSearch,
        split: C,
        sign: S,
    ) {
        let lens = (self.heads[u.index()].len, self.heads[v.index()].len);
        if !search.worth(lens.0.min(lens.1)) {
            return self.push_pair(u, v, copies, weight);
        }
        let (a, b) = if lens.0 <= lens.1 { (u, v) } else { (v, u) };
        let held = (self.lists.get(a.index()).iter().copied()).find(|&e| {
            let ends = self.edges[e as usize].ends;
            ends[0] == b || ends[1] == b
        });
        search.record(held.is_some());
        let Some(at) = held else {
            return self.push_pair(u, v, copies, weight);
        };
        let edge = &mut self.edges[at as usize];
        let (before, mut sum, mut merged) = (edge.copies, edge.copies, edge.weight.0);
        let cancelled = absorb(sign, split, (&mut sum, &mut merged), (copies, weight));
        (edge.copies, edge.weight) = (sum, Weight(merged));
        if merged == 0.0 {
            edge.ends = [nobody(); 2];
        }
        for end in [a, b] {
            self.degrees.remove(end.index(), before.get());
            match merged == 0.0 {
                true => self.heads[end.index()].len -= 1,
                false => self.degrees.add(end.index(), sum.get()),
            }
        }
        if let Some(ground) = sign.ground().filter(|_| cancelled != 0.0) {
            self.ground_both((a, b), ground, cancelled, search, split, sign);
        }
    }

    /// `cancelled` grounded at both `ends`, as the star grounds a merge's; out of line, so `push_fill` inlines without its recursion.
    #[inline(never)]
    fn ground_both<S: Sign<f64, I>>(
        &mut self,
        ends: (I, I),
        ground: I,
        cancelled: f64,
        search: &mut FillSearch,
        split: C,
        sign: S,
    ) {
        for end in [ends.0, ends.1] {
            self.push_fill((end, ground, split, cancelled), search, split, sign);
        }
    }
}

/// A vertex's edges, past the holes in its list.
struct Star<'g, I, C> {
    edges: &'g [Edge<I, C>],
    at: core::slice::Iter<'g, u32>,
    v: I,
    left: usize,
}

impl<I: Index, C: Copies> Iterator for Star<'_, I, C> {
    type Item = (I, C, f64);

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        for &e in self.at.by_ref() {
            let edge = &self.edges[e as usize];
            let other = match edge.ends[0] == self.v {
                true => edge.ends[1],
                false => edge.ends[0],
            };
            if other != nobody() {
                self.left -= 1;
                return Some((other, edge.copies, edge.weight.0));
            }
        }
        None
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl<I: Index, C: Copies> ExactSizeIterator for Star<'_, I, C> {}

#[cfg(test)]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;

    use super::{Edge, EliminationGraph, FillSearch, Landings};
    use crate::factor::cholesky::approximate::REUSED_UP_TO;
    use crate::factor::clique_tree::{Copies, Multi, Single};
    use crate::factor::sign::{Signed, Unsigned};

    const N: usize = 8;

    /// An AC2 edge carries no padding.
    const _: () =
        assert!(size_of::<Edge<u32, Multi>>() == 20 && size_of::<Edge<u32, Single>>() == 16);

    /// A fresh pivot's search, every list within reach and the remainder sparse: it searches until it misses thrice.
    fn searching() -> FillSearch {
        FillSearch::new(N as u32, 1, usize::MAX)
    }

    proptest! {
        /// Pairs pushed and vertices eliminated leave each mirror pointing back, through moves, in-place growth and compaction.
        #[test]
        fn mirrors_point_back(ops in vec((0..N, 0..N, 0u8..8), 0..300)) {
            let mut graph = EliminationGraph::<u32, Single>::new();
            // Past REUSED_UP_TO, so eliminations compact; only the first N vertices are used.
            let mut room = vec![0; REUSED_UP_TO + 1];
            room[..N].fill(1);
            graph.reset(&room, Single);
            let (mut alive, mut edges) = ([true; N], Vec::new());
            for (id, (u, v, eliminate)) in ops.into_iter().enumerate() {
                if eliminate == 0 && alive[u] {
                    graph.eliminate_vertex(u);
                    alive[u] = false;
                    edges.retain(|&(a, b, _)| a != u && b != u);
                } else if u != v && alive[u] && alive[v] {
                    graph.push_pair(u as u32, v as u32, Single, id as f64);
                    edges.push((u, v, id as f64));
                }
                graph.lists.assert_consistent();
                for x in 0..N {
                    let mut have: Vec<_> = graph.neighbors(x).map(|(to, _, w)| (to as usize, w)).collect();
                    let mut want: Vec<_> = (edges.iter())
                        .filter_map(|&(a, b, w)| (a == x).then_some((b, w)).or((b == x).then_some((a, w))))
                        .collect();
                    have.sort_by(|p, q| p.1.total_cmp(&q.1));
                    want.sort_by(|p, q| p.1.total_cmp(&q.1));
                    prop_assert_eq!(have, want);
                }
            }
        }

        /// A vertex's degree is its list's copies, through pushes and eliminations, AC and AC2.
        #[test]
        fn degrees_sum_copies(ops in vec((0..N, 0..N, 0u8..8, 1u32..5), 0..300)) {
            degrees_track_lists(Single, &ops)?;
            degrees_track_lists(Multi::split(4).expect("AC2"), &ops)?;
        }

        /// Each fill pushed as a fresh pivot's, so every one is searched and merges: one entry a pair, its weights summed, its copies capped, the degree their sum.
        #[test]
        fn short_lists_merge_fill(pushes in vec((0..N, 0..N, 1u32..5, 1u8..9), 0..200)) {
            let split = Multi::split(4).expect("AC2");
            let mut graph = EliminationGraph::<u32, Multi>::new();
            graph.reset(&[1; N], split);
            let mut want = std::collections::HashMap::new();
            for &(u, v, copies, weight) in pushes.iter().filter(|p| p.0 != p.1) {
                let edge = (u.min(v) as u32, u.max(v) as u32, split.cap(copies), f64::from(weight));
                graph.push_fill(edge, &mut searching(), split, Unsigned);
                let (sum, total) = want.entry((u.min(v), u.max(v))).or_insert((0, 0.0));
                (*sum, *total) = (*sum + copies, *total + f64::from(weight));
            }
            graph.lists.assert_consistent();
            for x in 0..N {
                let have: Vec<_> = graph.neighbors(x).map(|(to, c, w)| (to as usize, c.get(), w)).collect();
                let mut ends: Vec<_> = have.iter().map(|h| h.0).collect();
                ends.sort_unstable();
                ends.dedup();
                prop_assert_eq!(ends.len(), have.len());
                for (to, copies, weight) in have {
                    let (sum, total) = want[&(x.min(to), x.max(to))];
                    prop_assert_eq!((copies, weight), (sum.min(4), total));
                }
                let copies: u64 = graph.neighbors(x).map(|(_, c, _)| u64::from(c.get())).sum();
                prop_assert_eq!(graph.degree(x), copies);
            }
        }

        /// Signed AC2 fill, cancelling partly or to zero, among eliminations: each degree stays its list's copies, the ground's too.
        #[test]
        fn signed_fill_keeps_degrees(ops in vec((0..N, 0..N, 0u8..8, 1u32..5, -3i8..4), 0..300)) {
            let split = Multi::split(4).expect("AC2");
            let sign = Signed { ground: N as u32 };
            let mut graph = EliminationGraph::<u32, Multi>::new();
            graph.reset(&[1; N + 1], split);
            let mut alive = [true; N];
            for (u, v, eliminate, copies, weight) in ops {
                if eliminate == 0 && alive[u] {
                    graph.eliminate_vertex(u);
                    alive[u] = false;
                } else if u != v && alive[u] && alive[v] && weight != 0 {
                    let edge = (u.min(v) as u32, u.max(v) as u32, split.cap(copies), f64::from(weight));
                    graph.push_fill(edge, &mut searching(), split, sign);
                }
                graph.lists.assert_consistent();
                for x in 0..=N {
                    let copies: u64 = graph.neighbors(x).map(|(_, c, _)| u64::from(c.get())).sum();
                    prop_assert_eq!(graph.degree(x), copies);
                }
            }
        }
    }

    /// A search is made while the shorter list is within twice the pivot's entries, its misses stay below three plus twice its hits, and the remainder is sparse.
    #[test]
    fn fill_search_asks_three_questions() {
        let search = FillSearch::new(4, 4, 100);
        assert!(search.worth(8) && !search.worth(9));
        let mut search = FillSearch::new(4, 4, 100);
        for _ in 0..3 {
            assert!(search.worth(1));
            search.record(false);
        }
        assert!(!search.worth(1));
        let mut search = FillSearch::new(4, 4, 100);
        search.record(true);
        for _ in 0..5 {
            assert!(search.worth(1));
            search.record(false);
        }
        assert!(!search.worth(1));
        assert!(!FillSearch::new(4, 4, 16).worth(1) && FillSearch::new(4, 4, 17).worth(1));
    }

    /// The record stays open while three times its misses stay within its finds plus eight, a closed one searches every eighth pivot, and halving lets later finds reopen it.
    #[test]
    fn landings_close_below_three_in_four() {
        let record = |found, missed| Landings { found, missed };
        assert!(record(0, 2).open(1) && !record(0, 3).open(1));
        assert!(record(4, 4).open(1) && !record(4, 5).open(1));
        assert!(!record(0, 3).search(4, 4, 100).worth(1) && record(0, 3).search(4, 4, 96).worth(1));
        // Closed by 200 misses, four sampled pivots landing 100 each reopen it; never halved, it stays closed at 400 to 200.
        let mut landings = record(0, 200);
        let mut landed = FillSearch::new(4, 4, 100);
        (0..100).for_each(|_| landed.record(true));
        for _ in 0..4 {
            landings.add(&landed);
        }
        assert!(landings.open(1), "{:?}", (landings.found, landings.missed));
    }

    /// A searched pair merges and the degree counts it once; past the pivot's reach, a duplicate stands beside it and the degree counts both.
    #[test]
    fn fill_merges_within_reach() {
        let mut graph = EliminationGraph::<u32, Single>::new();
        graph.reset(&[1; 24], Single);
        graph.push_pair(0, 1, Single, 1.0);
        for k in 0..7 {
            graph.push_pair(0, 2 + k, Single, 1.0);
            graph.push_pair(1, 9 + k, Single, 1.0);
        }
        let to_one = |graph: &EliminationGraph<u32, Single>| {
            graph.neighbors(0).filter(|&(to, _, _)| to == 1).count()
        };
        graph.push_fill(
            (0, 1, Single, 1.0),
            &mut FillSearch::new(4, 1, 24),
            Single,
            Unsigned,
        );
        assert_eq!((to_one(&graph), graph.degree(0)), (1, 8));
        graph.push_fill(
            (0, 1, Single, 1.0),
            &mut FillSearch::new(3, 1, 24),
            Single,
            Unsigned,
        );
        assert_eq!((to_one(&graph), graph.degree(0)), (2, 9));
        graph.lists.assert_consistent();
    }

    /// A merged pair loads as one entry, its weight whole and its copies capped; the degree counts them, AC and AC2, also once a neighbor goes.
    #[test]
    fn a_merged_pair_loads_as_one_capped_entry() {
        fn check<C: Copies>(split: C) {
            let pairs: Vec<_> = (1..9u32)
                .map(|neighbor| (0, neighbor, split.cap(neighbor), f64::from(neighbor)))
                .collect();
            let mut graph = EliminationGraph::<u32, C>::new();
            graph.load_merged(&pairs, 9, split);
            graph.lists.assert_consistent();
            for neighbor in 1..9u32 {
                let entries: Vec<_> = graph.neighbors(neighbor as usize).collect();
                assert_eq!(entries.len(), 1, "{neighbor}");
                assert_eq!(
                    (entries[0].1.get(), entries[0].2),
                    (split.cap(neighbor).get(), f64::from(neighbor))
                );
            }
            let capped = |neighbor: u32| u64::from(split.cap(neighbor).get());
            let want: u64 = (1..9).map(capped).sum();
            assert_eq!(graph.degree(0), want);
            graph.eliminate_vertex(8);
            assert_eq!(graph.degree(0), want - capped(8));
        }
        check(Single);
        check(Multi::split(4).expect("AC2"));
    }

    /// Opposite duplicates cancel twice the smaller magnitude onto the ground at both ends, and a pair cancelled to zero leaves both lists; the owed ground edges search under the pivot's one record.
    #[test]
    fn signed_fill_cancels_onto_the_ground() {
        let sign = Signed { ground: 3u32 };
        let mut graph = EliminationGraph::<u32, Single>::new();
        graph.reset(&[2; 4], Single);
        let mut search = searching();
        graph.push_fill((0, 1, Single, 2.0), &mut search, Single, sign);
        graph.push_fill((0, 1, Single, -0.5), &mut search, Single, sign);
        let lists = |graph: &EliminationGraph<u32, Single>, x| {
            graph
                .neighbors(x)
                .map(|(to, _, w)| (to, w))
                .collect::<Vec<_>>()
        };
        assert_eq!(lists(&graph, 0), [(1, 1.5), (3, 1.0)]);
        assert_eq!(lists(&graph, 1), [(0, 1.5), (3, 1.0)]);
        graph.push_fill((0, 1, Single, -1.5), &mut search, Single, sign);
        assert_eq!(lists(&graph, 0), [(3, 4.0)]);
        assert_eq!(lists(&graph, 1), [(3, 4.0)]);
        // One record: each push and owed ground edge searched; misses on the new pairs (0, 1), (0, 3), (1, 3), hits after.
        assert_eq!((search.found, search.missed), (4, 3));
        graph.lists.assert_consistent();
    }

    fn degrees_track_lists<C: Copies>(
        split: C,
        ops: &[(usize, usize, u8, u32)],
    ) -> Result<(), TestCaseError> {
        let mut graph = EliminationGraph::<u32, C>::new();
        let mut room = vec![0; REUSED_UP_TO + 1];
        room[..N].fill(1);
        graph.reset(&room, split);
        let mut alive = [true; N];
        for &(u, v, eliminate, copies) in ops {
            if eliminate == 0 && alive[u] {
                graph.eliminate_vertex(u);
                alive[u] = false;
            } else if u != v && alive[u] && alive[v] {
                graph.push_pair(u as u32, v as u32, split.cap(copies), 1.0);
            }
            for x in 0..N {
                let copies: u64 = graph.neighbors(x).map(|(_, c, _)| u64::from(c.get())).sum();
                prop_assert_eq!(graph.degree(x), copies);
            }
        }
        Ok(())
    }
}
