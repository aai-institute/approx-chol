//! Probe #547: the rounds' graph. Lists in one slab, deleted lazily (an entry to an eliminated vertex stays until its list compacts); a round's updates run per owner range, each task writing only its own vertices, in star order, so no bit depends on the split.
#![allow(unsafe_code, clippy::cast_possible_truncation)]

use std::cmp::Ordering;

use rayon::prelude::*;

use super::graph::EliminationGraph;
use crate::factor::clique_tree::{Copies, Pair};
use crate::{Index, Real};

#[derive(Clone, Copy, Debug)]
pub(super) struct Half<T, I, C> {
    to: I,
    copies: C,
    weight: T,
}

/// A raw pointer shared across a round's tasks, each writing slots no other task writes.
struct Shared<E>(*mut E);
impl<E> Clone for Shared<E> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<E> Copy for Shared<E> {}
// SAFETY: every use writes disjoint slots: an owner's, or room reserved for it.
unsafe impl<E> Send for Shared<E> {}
unsafe impl<E> Sync for Shared<E> {}

impl<E: Copy> Shared<E> {
    /// SAFETY: `at` in bounds, and no other task touches it.
    unsafe fn write(self, at: usize, e: E) {
        unsafe { self.0.add(at).write(e) }
    }
    /// SAFETY: as [`write`](Self::write).
    unsafe fn read(self, at: usize) -> E {
        unsafe { self.0.add(at).read() }
    }
}

/// One change to owner `u`'s list: `to == u` leaves one entry stale and `copies` off its degree; otherwise an entry to `to` arrives.
#[derive(Clone, Copy, Debug)]
pub(super) struct Op<T, I, C> {
    u: I,
    to: I,
    copies: C,
    weight: T,
}

/// A star's changes bucketed by owner range, in the star's order.
pub(super) type Buckets<T, I, C> = Vec<Vec<Op<T, I, C>>>;

pub(super) struct RoundGraph<T, I, C> {
    slab: Vec<Half<T, I, C>>,
    start: Vec<usize>,
    len: Vec<u32>,
    cap: Vec<u32>,
    stale: Vec<u32>,
    incoming: Vec<u32>,
    degree: Vec<u64>,
    alive: Vec<bool>,
    mark: Vec<u32>,
    dead: usize,
    unused: Half<T, I, C>,
    ranges: usize,
    pub(super) peak_slab: usize,
}

/// Canonical row order: neighbor, then weight, then copies.
pub(super) fn canonical<T: Real, I: Index, C: Copies>(a: &(I, C, T), b: &(I, C, T)) -> Ordering {
    (a.0.cmp(&b.0))
        .then_with(|| a.2.total_cmp(&b.2))
        .then_with(|| a.1.get().cmp(&b.1.get()))
}

fn room(len: u32) -> u32 {
    len + len / 4 + 4
}

impl<T: Real, I: Index, C: Copies> RoundGraph<T, I, C> {
    /// `graph`'s lists, its degrees; updates split into `ranges` owner ranges.
    pub(super) fn of(graph: &EliminationGraph<T, I, C>, split: C, ranges: usize) -> Self {
        let n = graph.n();
        let (mut start, mut cap, mut len) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut end = 0usize;
        for v in 0..n {
            let l = graph.neighbors(v).len() as u32;
            start.push(end);
            cap.push(room(l));
            len.push(l);
            end += room(l) as usize;
        }
        let unused = Half {
            to: I::from_index(0),
            copies: split,
            weight: T::zero(),
        };
        let mut slab = vec![unused; end];
        for v in 0..n {
            for (k, (to, copies, weight)) in graph.neighbors(v).enumerate() {
                slab[start[v] + k] = Half { to, copies, weight };
            }
        }
        Self {
            peak_slab: slab.len(),
            slab,
            start,
            len,
            cap,
            stale: vec![0; n],
            incoming: vec![0; n],
            degree: (0..n).map(|v| graph.degree(v)).collect(),
            alive: vec![true; n],
            mark: vec![u32::MAX; n],
            dead: 0,
            unused,
            ranges: ranges.max(1),
        }
    }

    pub(super) fn degree(&self, v: usize) -> u64 {
        self.degree[v]
    }

    /// Every entry of `v`'s list, stale ones too.
    pub(super) fn raw(&self, v: usize) -> &[Half<T, I, C>] {
        let at = self.start[v];
        &self.slab[at..at + self.len[v] as usize]
    }

    pub(super) fn raw_neighbors(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.raw(v).iter().map(|h| h.to.index())
    }

    /// `v`'s live entries in list order, sorted canonically if `sorted`.
    pub(super) fn row(&self, v: usize, out: &mut Vec<(I, C, T)>, sorted: bool) {
        out.clear();
        out.extend(
            (self.raw(v).iter())
                .filter(|h| self.alive[h.to.index()])
                .map(|h| (h.to, h.copies, h.weight)),
        );
        if sorted {
            out.sort_unstable_by(canonical);
        }
    }

    /// A star's live `row` and its `fill` as ops, bucketed by owner range.
    pub(super) fn bucket(
        &self,
        row: &[(I, C, T)],
        fill: &[Pair<T, I, C>],
        out: &mut Buckets<T, I, C>,
    ) {
        out.resize_with(self.ranges, Vec::new);
        out.iter_mut().for_each(Vec::clear);
        let n = self.start.len();
        let at = |u: usize| u * self.ranges / n;
        // `range(r)` is `r n / K ..`, so `u K / n` can land one below at a boundary: settle it against the range.
        let range_of = |u: usize| {
            let r = at(u);
            if u >= (r + 1) * n / self.ranges {
                r + 1
            } else {
                r
            }
        };
        for &(u, copies, weight) in row {
            out[range_of(u.index())].push(Op {
                u,
                to: u,
                copies,
                weight,
            });
        }
        for &(a, b, copies, weight) in fill {
            out[range_of(a.index())].push(Op {
                u: a,
                to: b,
                copies,
                weight,
            });
            out[range_of(b.index())].push(Op {
                u: b,
                to: a,
                copies,
                weight,
            });
        }
    }

    /// The round's ops counted per owner range, stars in order; returns the vertices touched.
    pub(super) fn count(&mut self, round: u32, stars: &[&Buckets<T, I, C>]) -> Vec<usize> {
        let (degree, stale, incoming, mark) = (
            Shared(self.degree.as_mut_ptr()),
            Shared(self.stale.as_mut_ptr()),
            Shared(self.incoming.as_mut_ptr()),
            Shared(self.mark.as_mut_ptr()),
        );
        let touched: Vec<Vec<usize>> = (0..self.ranges)
            .into_par_iter()
            .map(|r| {
                let mut touched = Vec::new();
                for star in stars {
                    for op in &star[r] {
                        let u = op.u.index();
                        let c = u64::from(op.copies.get());
                        // SAFETY: `u` lies in range `r`, which only this task writes.
                        unsafe {
                            if op.to == op.u {
                                degree.write(u, degree.read(u) - c);
                                stale.write(u, stale.read(u) + 1);
                            } else {
                                degree.write(u, degree.read(u) + c);
                                incoming.write(u, incoming.read(u) + 1);
                            }
                            if mark.read(u) != round {
                                mark.write(u, round);
                                touched.push(u);
                            }
                        }
                    }
                }
                touched
            })
            .collect();
        touched.concat()
    }

    /// The round's pivots gone; each touched list compacted where half stale or short of room, moved where still short; returns the moves made.
    pub(super) fn reserve(&mut self, pivots: &[usize], touched: &[usize]) -> usize {
        for &v in pivots {
            self.alive[v] = false;
            self.dead += self.cap[v] as usize;
            self.cap[v] = 0;
            self.len[v] = 0;
        }
        let (slab, len, stale) = (
            Shared(self.slab.as_mut_ptr()),
            Shared(self.len.as_mut_ptr()),
            Shared(self.stale.as_mut_ptr()),
        );
        let this = &*self;
        // In place: a list half stale that still has room.
        touched.par_iter().with_min_len(64).for_each(|&u| {
            // SAFETY: `u`'s own counts and span; `touched` holds each vertex once.
            unsafe {
                let (l, s) = (len.read(u), stale.read(u));
                if s == 0 || 2 * s < l || l + this.incoming[u] > this.cap[u] {
                    return;
                }
                let at = this.start[u];
                let mut kept = 0usize;
                for k in 0..l as usize {
                    let h = slab.read(at + k);
                    if this.alive[h.to.index()] {
                        slab.write(at + kept, h);
                        kept += 1;
                    }
                }
                len.write(u, kept as u32);
                stale.write(u, 0);
            }
        });
        // Moved: a list short of room, its live entries only.
        let mut moves = Vec::new();
        let mut end = self.slab.len();
        for &u in touched {
            if self.len[u] + self.incoming[u] > self.cap[u] {
                let cap = 2 * (self.len[u] - self.stale[u] + self.incoming[u]) + 4;
                moves.push((u, self.start[u], self.len[u] as usize));
                self.dead += self.cap[u] as usize;
                self.start[u] = end;
                self.cap[u] = cap;
                end += cap as usize;
            }
        }
        if end > self.slab.capacity() {
            self.slab
                .reserve_exact((end - self.slab.len()).max(self.slab.len() / 4));
        }
        self.slab.resize(end, self.unused);
        self.peak_slab = self.peak_slab.max(self.slab.capacity());
        let (slab, len, stale) = (
            Shared(self.slab.as_mut_ptr()),
            Shared(self.len.as_mut_ptr()),
            Shared(self.stale.as_mut_ptr()),
        );
        let this = &*self;
        moves.par_iter().with_min_len(16).for_each(|&(u, from, l)| {
            let to = this.start[u];
            let mut kept = 0usize;
            // SAFETY: the new span lies past every old one and is `u`'s alone, as are its counts.
            unsafe {
                for k in 0..l {
                    let h = slab.read(from + k);
                    if this.alive[h.to.index()] {
                        slab.write(to + kept, h);
                        kept += 1;
                    }
                }
                len.write(u, kept as u32);
                stale.write(u, 0);
            }
        });
        moves.len()
    }

    /// Writes each star's arriving entries, per owner range in star order, into the room [`reserve`](Self::reserve) made.
    pub(super) fn scatter(&mut self, stars: &[&Buckets<T, I, C>]) {
        let (slab, len, incoming) = (
            Shared(self.slab.as_mut_ptr()),
            Shared(self.len.as_mut_ptr()),
            Shared(self.incoming.as_mut_ptr()),
        );
        let this = &*self;
        (0..self.ranges).into_par_iter().for_each(|r| {
            for star in stars {
                for op in star[r].iter().filter(|op| op.to != op.u) {
                    let u = op.u.index();
                    // SAFETY: `u` is this task's; its room was reserved for its incoming.
                    unsafe {
                        let at = len.read(u);
                        debug_assert!(at < this.cap[u]);
                        let half = Half {
                            to: op.to,
                            copies: op.copies,
                            weight: op.weight,
                        };
                        slab.write(this.start[u] + at as usize, half);
                        len.write(u, at + 1);
                        incoming.write(u, 0);
                    }
                }
            }
        });
        if 2 * self.dead > self.slab.len() {
            self.compact();
        }
    }

    /// The live lists into a fresh slab, each in room for its live entries.
    fn compact(&mut self) {
        let n = self.start.len();
        let mut start = Vec::with_capacity(n);
        let mut end = 0usize;
        for v in 0..n {
            let live = match self.alive[v] {
                true => room(self.len[v] - self.stale[v]),
                false => 0,
            };
            start.push(end);
            self.cap[v] = live;
            end += live as usize;
        }
        let mut slab = vec![self.unused; end];
        let out = Shared(slab.as_mut_ptr());
        let this = &*self;
        let lens: Vec<u32> = (0..n)
            .into_par_iter()
            .with_min_len(1024)
            .map(|v| {
                if !this.alive[v] {
                    return 0;
                }
                let mut kept = 0usize;
                for h in this.raw(v) {
                    if this.alive[h.to.index()] {
                        // SAFETY: `v`'s new span, `kept` below its live count.
                        unsafe { out.write(start[v] + kept, *h) };
                        kept += 1;
                    }
                }
                kept as u32
            })
            .collect();
        self.len = lens;
        self.stale.iter_mut().for_each(|s| *s = 0);
        self.peak_slab = self.peak_slab.max(self.slab.capacity() + slab.capacity());
        self.slab = slab;
        self.start = start;
        self.dead = 0;
    }

    /// The live graph back into `graph`, each pair pushed from its lower end in canonical order.
    pub(super) fn into_graph(self, graph: &mut EliminationGraph<T, I, C>, split: C) {
        let n = self.start.len();
        let rows: Vec<Vec<(I, C, T)>> = (0..n)
            .into_par_iter()
            .with_min_len(256)
            .map(|v| {
                let mut row = Vec::new();
                if self.alive[v] {
                    self.row(v, &mut row, true);
                }
                row
            })
            .collect();
        let room: Vec<u32> = rows.iter().map(|r| r.len() as u32 + 1).collect();
        drop(self);
        graph.reset(&room, split);
        for (u, row) in rows.iter().enumerate() {
            for &(to, copies, weight) in row {
                if u < to.index() {
                    graph.push_pair(I::from_index(u), to, copies, weight);
                }
            }
        }
    }
}

/// Probe #547: a list behind a spin lock, cheaper than a mutex for one short push.
pub(super) struct SpinList<E> {
    lock: std::sync::atomic::AtomicBool,
    list: std::cell::UnsafeCell<Vec<E>>,
}

// SAFETY: `list` is reached only under `lock`.
unsafe impl<E: Send> Sync for SpinList<E> {}

impl<E> SpinList<E> {
    pub(super) fn new(list: Vec<E>) -> Self {
        Self {
            lock: std::sync::atomic::AtomicBool::new(false),
            list: std::cell::UnsafeCell::new(list),
        }
    }

    fn with<R>(&self, f: impl FnOnce(&mut Vec<E>) -> R) -> R {
        use std::sync::atomic::Ordering::{Acquire, Release};
        while self
            .lock
            .compare_exchange_weak(false, true, Acquire, std::sync::atomic::Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        // SAFETY: the lock is held.
        let r = f(unsafe { &mut *self.list.get() });
        self.lock.store(false, Release);
        r
    }

    pub(super) fn push(&self, e: E) {
        self.with(|list| list.push(e));
    }

    pub(super) fn take(&self) -> Vec<E> {
        self.with(std::mem::take)
    }
}
