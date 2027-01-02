//! Many growable lists in one slab, each a chain of equal chunks. Nothing moves as a list grows, and a chunk one list leaves serves the next, so the slab grows only where all lists together outgrow what they held.

use core::slice;

/// No chunk.
pub(super) const NONE: u32 = u32::MAX;

/// A list's first and last chunk, the empty one it holds past that, and its elements.
#[derive(Clone, Copy, Debug)]
struct Ends {
    first: u32,
    last: u32,
    next: u32,
    len: u32,
    /// The slot of an element taken out, for the next one put in; counted in `len`.
    gap: u32,
}

const EMPTY: Ends = Ends {
    first: NONE,
    last: NONE,
    next: NONE,
    len: 0,
    gap: NONE,
};

/// A chunk's neighbors in its list; a free one's `after` is the next free.
#[derive(Clone, Copy, Debug)]
struct Link {
    before: u32,
    after: u32,
}

/// Lists `0..n`. An element keeps its slot until its own list's removals move it.
pub(super) struct Lists<E> {
    slab: Vec<E>,
    links: Vec<Link>,
    ends: Vec<Ends>,
    /// The first chunk no list holds, and how many there are.
    free: u32,
    spare: usize,
    /// A chunk's slots, as a shift.
    bits: u32,
}

impl<E: Copy> Lists<E> {
    pub(super) fn new() -> Self {
        Self {
            slab: Vec::new(),
            links: Vec::new(),
            ends: Vec::new(),
            free: NONE,
            spare: 0,
            bits: 2,
        }
    }

    /// Empty lists, list `l` with chunks in a row for `lens[l]`; `unused` fills slots no list has written. `grows`: the lists will pass these lengths.
    pub(super) fn load(
        &mut self,
        lens: impl ExactSizeIterator<Item = usize> + Clone,
        unused: E,
        grows: bool,
    ) {
        let (n, total) = (lens.len(), lens.clone().sum::<usize>());
        self.bits = chunk_bits(total, n, grows);
        let chunks = |len: usize| len.div_ceil(1 << self.bits);
        let count = lens.clone().map(chunks).sum::<usize>();
        assert!(
            count < NONE as usize >> self.bits,
            "a block exceeds 2^32 edge ends"
        );
        self.ends.clear();
        self.ends.reserve_exact(n);
        self.links.clear();
        self.links.reserve_exact(count);
        for len in lens {
            let (first, chunks) = (self.links.len() as u32, chunks(len) as u32);
            if chunks == 0 {
                self.ends.push(EMPTY);
                continue;
            }
            for c in first..first + chunks {
                self.links.push(Link {
                    before: if c == first { NONE } else { c - 1 },
                    after: if c + 1 == first + chunks { NONE } else { c + 1 },
                });
            }
            self.ends.push(Ends {
                first,
                last: NONE,
                next: first,
                len: 0,
                gap: NONE,
            });
        }
        self.slab.clear();
        self.slab.reserve_exact(count << self.bits);
        self.slab.resize(count << self.bits, unused);
        self.free = NONE;
        self.spare = 0;
    }

    pub(super) fn n(&self) -> usize {
        self.ends.len()
    }

    #[inline(always)]
    pub(super) fn len(&self, l: usize) -> u32 {
        let Ends { len, gap, .. } = self.ends[l];
        len - u32::from(gap != NONE)
    }

    #[inline(always)]
    pub(super) fn at(&self, slot: u32) -> &E {
        &self.slab[slot as usize]
    }

    #[inline(always)]
    pub(super) fn at_mut(&mut self, slot: u32) -> &mut E {
        &mut self.slab[slot as usize]
    }

    /// The slot of `l`'s next element, which the caller writes.
    #[inline(always)]
    pub(super) fn push(&mut self, l: usize, unused: E) -> u32 {
        let ends = &mut self.ends[l];
        if ends.gap != NONE {
            return std::mem::replace(&mut ends.gap, NONE);
        }
        let within = ends.len & ((1 << self.bits) - 1);
        if within == 0 && ends.next == NONE {
            return self.push_extended(l, unused);
        }
        // No branch: short lists cross a chunk's end too often for one to be foreseen.
        ends.last = if within == 0 { ends.next } else { ends.last };
        ends.next = self.links[ends.last as usize].after;
        ends.len += 1;
        (ends.last << self.bits) + within
    }

    /// As [`push`](Self::push), out of line: `l` first takes another chunk.
    #[inline(never)]
    fn push_extended(&mut self, l: usize, unused: E) -> u32 {
        self.extend(l, unused);
        self.push(l, unused)
    }

    /// A chunk after `l`'s last: a free one, else a new one.
    fn extend(&mut self, l: usize, unused: E) {
        let Ends { last, .. } = self.ends[l];
        let link = Link {
            before: last,
            after: NONE,
        };
        let c = match self.free {
            NONE => {
                let c = self.links.len();
                assert!(
                    c < NONE as usize >> self.bits,
                    "a block exceeds 2^32 edge ends"
                );
                if c == self.links.capacity() {
                    let more = (c / HEADROOM).max(4);
                    self.links.reserve_exact(more);
                    self.slab.reserve_exact(more << self.bits);
                }
                self.links.push(link);
                self.slab.resize((c + 1) << self.bits, unused);
                c as u32
            }
            c => {
                self.free = self.links[c as usize].after;
                self.spare -= 1;
                self.links[c as usize] = link;
                c
            }
        };
        match last {
            NONE => self.ends[l].first = c,
            last => self.links[last as usize].after = c,
        }
        self.ends[l].next = c;
    }

    /// The slot of `l`'s last element.
    #[inline(always)]
    pub(super) fn last(&self, l: usize) -> u32 {
        let ends = self.ends[l];
        (ends.last << self.bits) + ((ends.len - 1) & ((1 << self.bits) - 1))
    }

    /// `l`'s gap, if it has one.
    #[inline(always)]
    pub(super) fn gap(&mut self, l: usize) -> &mut u32 {
        &mut self.ends[l].gap
    }

    /// Drops `l`'s last element; a chunk it empties stays `l`'s next.
    #[inline(always)]
    pub(super) fn drop_last(&mut self, l: usize) {
        let ends = &mut self.ends[l];
        ends.len -= 1;
        let emptied = ends.len & ((1 << self.bits) - 1) == 0;
        let before = self.links[ends.last as usize].before;
        ends.next = if emptied { ends.last } else { ends.next };
        ends.last = if emptied { before } else { ends.last };
    }

    /// Frees `l`'s chunks, emptying it.
    pub(super) fn release(&mut self, l: usize) {
        let ends = std::mem::replace(&mut self.ends[l], EMPTY);
        let Ends {
            first, last, len, ..
        } = ends;
        if first != NONE {
            let filled = (len as usize).div_ceil(1 << self.bits);
            match last {
                NONE => self.discard(first, first, 1),
                last => self.discard(first, last, filled),
            }
        }
    }

    /// Frees the chunks from `first` on, `known` the `count`th of them.
    fn discard(&mut self, first: u32, known: u32, count: usize) {
        let (mut last, mut count) = (known, count);
        while self.links[last as usize].after != NONE {
            last = self.links[last as usize].after;
            count += 1;
        }
        self.links[last as usize].after = self.free;
        self.free = first;
        self.spare += count;
    }

    /// The slab's slots.
    pub(super) fn slots(&self) -> usize {
        self.slab.len()
    }

    /// Whether cutting the slab gives back enough of it to pay for the moves.
    pub(super) fn sparse(&self) -> bool {
        let bytes = (self.spare << self.bits) * size_of::<E>();
        SPARE * self.spare > self.links.len() && bytes >= LEAST
    }

    /// Cuts the slab to the chunks the lists fill, each past them moved to a free one's place: `owner` names an element's list, and `moved` hears each element's new slot.
    #[inline(never)]
    pub(super) fn shrink(
        &mut self,
        owner: impl Fn(&Self, u32) -> usize,
        mut moved: impl FnMut(&mut Self, u32),
    ) {
        /// A free chunk's `before`.
        const FREE: u32 = NONE - 1;
        for l in 0..self.n() {
            let Ends { last, next, .. } = self.ends[l];
            if next != NONE {
                match last {
                    NONE => self.ends[l].first = NONE,
                    last => self.links[last as usize].after = NONE,
                }
                self.ends[l].next = NONE;
                self.discard(next, next, 1);
            }
        }
        let live = self.links.len() - self.spare;
        let mut c = self.free;
        while c != NONE {
            let link = &mut self.links[c as usize];
            (link.before, c) = (FREE, link.after);
        }
        // Ascending, so neighbors past the cut stay near each other.
        let mut to = 0;
        for from in live..self.links.len() {
            let Link { before, after } = self.links[from];
            if before == FREE {
                continue;
            }
            while self.links[to as usize].before != FREE {
                to += 1;
            }
            let (start, size) = (from << self.bits, 1 << self.bits);
            let l = owner(self, start as u32);
            self.links[to as usize] = Link { before, after };
            match before {
                NONE => self.ends[l].first = to,
                before => self.links[before as usize].after = to,
            }
            match after {
                NONE => self.ends[l].last = to,
                after => self.links[after as usize].before = to,
            }
            let held = match after {
                NONE => ((self.ends[l].len - 1) & (size as u32 - 1)) + 1,
                _ => size as u32,
            };
            self.slab
                .copy_within(start..start + held as usize, (to as usize) << self.bits);
            for at in 0..held {
                moved(self, (to << self.bits) + at);
            }
        }
        self.links.truncate(live);
        self.links.shrink_to_fit();
        self.slab.truncate(live << self.bits);
        self.slab.shrink_to_fit();
        (self.free, self.spare) = (NONE, 0);
    }

    /// `l`'s elements in order.
    #[inline(always)]
    pub(super) fn iter(&self, l: usize) -> Chain<'_, E> {
        Chain {
            lists: self,
            chunk: self.ends[l].first,
            run: [].iter(),
            left: self.ends[l].len as usize,
        }
    }

    /// The slot of `l`'s first element that `is`.
    #[inline(always)]
    pub(super) fn find(&self, l: usize, is: impl Fn(&E) -> bool) -> Option<u32> {
        let Ends { first, len, .. } = self.ends[l];
        let (mut chunk, mut left) = (first, len as usize);
        while left > 0 {
            let start = (chunk as usize) << self.bits;
            // Four at a time, a branch for them all: where a match lies is not to be foreseen.
            for (k, four) in self.slab[start..start + (1 << self.bits)]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                let hits = (four.iter().enumerate())
                    .fold(0u32, |hits, (i, e)| hits | u32::from(is(e)) << i);
                let hits = if left < 4 {
                    hits & ((1 << left) - 1)
                } else {
                    hits
                };
                if hits != 0 {
                    return Some((start + 4 * k) as u32 + hits.trailing_zeros());
                }
                left = left.saturating_sub(4);
                if left == 0 {
                    return None;
                }
            }
            chunk = self.links[chunk as usize].after;
        }
        None
    }

    /// `l`'s slots from its last to its first, each read only once the one before is done with.
    #[inline(always)]
    pub(super) fn each_back(&mut self, l: usize, mut each: impl FnMut(&mut Self, u32)) {
        let Ends { last, len, .. } = self.ends[l];
        let (mut chunk, mut left) = (last, len);
        while left > 0 {
            let run = ((left - 1) & ((1 << self.bits) - 1)) + 1;
            for at in (0..run).rev() {
                each(self, (chunk << self.bits) + at);
            }
            left -= run;
            chunk = self.links[chunk as usize].before;
        }
    }
}

/// A slab out of free chunks grows by `1/HEADROOM`: only several copies an edge, or a load short of its lists, take it there.
const HEADROOM: usize = 8;

/// The slab is cut once `1/SPARE` of it is free: at ¼ a signed slope held 9% more, and 1/16 took no less than ⅛ on panels.
const SPARE: usize = 8;

/// No cut gives back less: the allocator may copy a small slab to shrink it, and with no such floor grids of 8k to 90k vertices built 3–5% slower than before.
const LEAST: usize = 1 << 20;

/// A chunk's slots for `n` lists of `total` elements, as a shift, the power of two within 1.5 times their mean: on two-dimensional grids eight slots peaked 29% higher than four, and on random graphs of degree 100 four built 35% slower than sixteen.
/// At most 32, or 64 for lists that grow: at two copies an edge a signed slope of degree 157 built 11% faster with 64 for 1% more memory held, at one copy no faster for 15% more.
fn chunk_bits(total: usize, n: usize, grows: bool) -> u32 {
    let most = if grows { 6 } else { 5 };
    (3 * total / (2 * n.max(1))).max(1).ilog2().clamp(2, most)
}

/// A list's elements, chunk after chunk.
pub(super) struct Chain<'l, E> {
    lists: &'l Lists<E>,
    chunk: u32,
    run: slice::Iter<'l, E>,
    /// Elements from `chunk` on, `run`'s not among them.
    left: usize,
}

impl<'l, E: Copy> Chain<'l, E> {
    #[inline(always)]
    fn next_run(&mut self) -> bool {
        if self.left == 0 {
            return false;
        }
        let start = (self.chunk as usize) << self.lists.bits;
        let run = self.left.min(1 << self.lists.bits);
        self.run = self.lists.slab[start..start + run].iter();
        self.left -= run;
        self.chunk = self.lists.links[self.chunk as usize].after;
        true
    }
}

impl<'l, E: Copy> Iterator for Chain<'l, E> {
    type Item = &'l E;

    #[inline(always)]
    fn next(&mut self) -> Option<&'l E> {
        loop {
            if let Some(e) = self.run.next() {
                return Some(e);
            }
            if !self.next_run() {
                return None;
            }
        }
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.run.len() + self.left;
        (left, Some(left))
    }

    #[inline(always)]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(mut self, mut to: B, mut f: F) -> B {
        loop {
            for e in self.run.by_ref() {
                to = f(to, e);
            }
            if !self.next_run() {
                return to;
            }
        }
    }
}

impl<E: Copy> ExactSizeIterator for Chain<'_, E> {}

#[cfg(test)]
impl<E: Copy> Lists<E> {
    /// `l`'s slots in order.
    pub(super) fn slots_of(&mut self, l: usize) -> Vec<u32> {
        let mut slots = Vec::new();
        self.each_back(l, |_, slot| slots.push(slot));
        slots.reverse();
        slots
    }

    /// Every chunk is in one list, linked both ways, or free.
    pub(super) fn assert_consistent(&self) {
        assert_eq!(self.slab.len(), self.links.len() << self.bits);
        let mut seen = vec![false; self.links.len()];
        let mut see =
            |c: u32| assert!(!std::mem::replace(&mut seen[c as usize], true), "chunk {c}");
        for (l, ends) in self.ends.iter().enumerate() {
            let filled = (ends.len as usize).div_ceil(1 << self.bits);
            let (mut before, mut c, mut chunks) = (NONE, ends.first, 0);
            while c != NONE {
                see(c);
                assert_eq!(self.links[c as usize].before, before, "list {l}");
                chunks += 1;
                if chunks == filled {
                    assert_eq!(c, ends.last, "list {l}");
                }
                if chunks == filled + 1 {
                    assert_eq!(c, ends.next, "list {l}");
                }
                (before, c) = (c, self.links[c as usize].after);
            }
            assert!(chunks >= filled, "list {l}");
            assert_eq!(ends.last == NONE, filled == 0, "list {l}");
            assert_eq!(ends.next == NONE, chunks == filled, "list {l}");
        }
        let (mut c, mut spare) = (self.free, 0);
        while c != NONE {
            see(c);
            (c, spare) = (self.links[c as usize].after, spare + 1);
        }
        assert_eq!(spare, self.spare);
        assert!(seen.into_iter().all(|seen| seen));
    }
}

#[cfg(test)]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;

    use super::Lists;

    #[derive(Clone, Debug)]
    enum Op {
        Push(usize, u32),
        DropLast(usize),
        Release(usize),
        Shrink,
        Reload(Vec<usize>),
    }

    fn op() -> impl Strategy<Value = Op> {
        prop_oneof![
            40 => (any::<usize>(), any::<u32>()).prop_map(|(l, e)| Op::Push(l, e)),
            15 => any::<usize>().prop_map(Op::DropLast),
            5 => any::<usize>().prop_map(Op::Release),
            5 => Just(Op::Shrink),
            1 => vec(0usize..40, 1..8).prop_map(Op::Reload),
        ]
    }

    /// Lists loaded with room for `lens`, and filled as far, as a graph loads its edges.
    fn load(lists: &mut Lists<(usize, u32)>, lens: &[usize]) -> Vec<Vec<u32>> {
        lists.load(lens.iter().copied(), (0, 0), lens.len().is_multiple_of(2));
        let mut vecs = vec![Vec::new(); lens.len()];
        for (l, &len) in lens.iter().enumerate() {
            for e in 0..len as u32 {
                push(lists, l, e);
                vecs[l].push(e);
            }
        }
        vecs
    }

    fn push(lists: &mut Lists<(usize, u32)>, l: usize, e: u32) {
        let slot = lists.push(l, (0, 0));
        *lists.at_mut(slot) = (l, e);
    }

    proptest! {
        /// Any sequence leaves every list as `Vec<Vec<_>>` would, through reused and new chunks, cuts of the slab and reloads, and a cut leaves no chunk free.
        #[test]
        fn lists_agree_with_vecs(lens in vec(0usize..40, 1..8), ops in vec(op(), 0..400)) {
            let mut lists = Lists::new();
            let mut vecs = load(&mut lists, &lens);
            for op in ops {
                let n = vecs.len();
                match op {
                    Op::Push(l, e) => {
                        push(&mut lists, l % n, e);
                        vecs[l % n].push(e);
                    }
                    Op::DropLast(l) => {
                        if vecs[l % n].pop().is_some() {
                            lists.drop_last(l % n);
                        }
                    }
                    Op::Release(l) => {
                        lists.release(l % n);
                        vecs[l % n].clear();
                    }
                    Op::Shrink => {
                        let mut heard = Vec::new();
                        lists.shrink(|lists, slot| lists.at(slot).0, |_, slot| heard.push(slot));
                        prop_assert_eq!(lists.spare, 0);
                        prop_assert!(heard.iter().all(|&slot| (slot as usize) < lists.slab.len()));
                    }
                    Op::Reload(lens) => vecs = load(&mut lists, &lens),
                }
                lists.assert_consistent();
                for (l, want) in vecs.iter().enumerate() {
                    prop_assert_eq!(lists.len(l) as usize, want.len());
                    prop_assert_eq!(lists.iter(l).len(), want.len());
                    prop_assert!(lists.iter(l).eq(want.iter().map(|&e| (l, e)).collect::<Vec<_>>().iter()));
                    let slots = lists.slots_of(l);
                    prop_assert!(slots.iter().map(|&slot| lists.at(slot).1).eq(want.iter().copied()));
                    prop_assert!(slots.last().is_none_or(|&last| last == lists.last(l)));
                    let first = want.last().and_then(|e| want.iter().position(|w| w == e));
                    let found = want.last().and_then(|&e| lists.find(l, |&(_, w)| w == e));
                    prop_assert_eq!(found, first.map(|at| slots[at]));
                }
            }
        }
    }
}
