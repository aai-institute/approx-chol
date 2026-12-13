//! PROTOTYPE(#581): the substitution of one large factor on several threads, bit for bit the serial one.
//!
//! The forward pass gathers: step `k` sums its vertex's incoming shares in step order, the order the serial scatter adds them, from a transposed copy built on first use. The backward pass already gathers. Each pass claims chunks of steps in order from one counter and waits on a done flag per vertex it reads, so a pass needs no barrier and finishes however few of its tasks run.
//!
//! `PROBE_SUBST` picks the path: `serial` (main's), `dep` (dependency-counted, the default here) or `level` (level-scheduled); `PROBE_PAR_MIN` the entries below which a factor stays serial, `PROBE_CHUNK` the steps a claim takes.
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;

use super::{ApproximateCholesky, SPLIT};
use crate::{Batch, Index, Real, Threads};

/// Each step's incoming shares, in step order: the forward pass's transposed copy.
#[derive(Clone, Debug, Default)]
pub(super) struct Incoming<T, I> {
    /// Step `k`'s entries are `starts[k]..starts[k + 1]`.
    starts: Vec<usize>,
    /// The vertex each share comes from.
    sources: Vec<I>,
    shares: Vec<T>,
}

/// A path chosen by `PROBE_SUBST`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Path {
    Serial,
    Dependencies,
    Levels,
}

fn env<V: std::str::FromStr>(name: &str, default: V) -> V {
    (std::env::var(name).ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

pub(crate) fn path() -> Path {
    static PATH: OnceLock<Path> = OnceLock::new();
    *PATH.get_or_init(|| match std::env::var("PROBE_SUBST").as_deref() {
        Ok("serial") => Path::Serial,
        Ok("level") => Path::Levels,
        _ => Path::Dependencies,
    })
}

fn par_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| env("PROBE_PAR_MIN", 1 << 16))
}

fn chunk() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| env("PROBE_CHUNK", 16))
}

/// `y`, shared by the tasks of one pass: each writes only its claimed steps' vertices and reads a vertex only once its flag says it is written.
#[derive(Clone, Copy)]
struct Shared<V>(*mut V);
// SAFETY: every write is to a vertex one claim owns, every read of another task's vertex follows that vertex's Release flag by an Acquire load.
unsafe impl<V: Send> Send for Shared<V> {}
unsafe impl<V: Send> Sync for Shared<V> {}

impl<V: Copy> Shared<V> {
    #[inline(always)]
    fn get(self, i: usize) -> V {
        // SAFETY: in bounds by the factor's `fits`; ordered by the flags as above.
        unsafe { self.0.add(i).read() }
    }
    #[inline(always)]
    fn set(self, i: usize, v: V) {
        // SAFETY: as `get`; only the step owning vertex `i` writes it in a pass.
        unsafe { self.0.add(i).write(v) }
    }
}

#[inline(always)]
fn wait(flags: &[AtomicU8], i: usize, at: u8) {
    while flags[i].load(Ordering::Acquire) < at {
        std::hint::spin_loop();
    }
}

/// Runs `work` on `tasks` tasks of the current pool, this thread one of them.
fn on_tasks(tasks: usize, work: impl Fn() + Sync) {
    rayon::scope(|s| {
        for _ in 1..tasks {
            s.spawn(|_| work());
        }
        work();
    });
}

impl<T: Real, I: Index> ApproximateCholesky<T, I> {
    /// Whether [`substitute_on`](Self::substitute_on) shares this factor's work under `threads`.
    pub(in crate::factor) fn parallel(&self, threads: Threads) -> bool {
        path() != Path::Serial && threads.tasks() > 1 && self.neighbors.len() >= par_min()
    }

    fn incoming(&self) -> &Incoming<T, I> {
        self.incoming.get_or_init(|| {
            let (headers, neighbors, coefficients) =
                (&self.headers, &self.neighbors, &self.coefficients);
            let n = (headers.iter().map(|h| h.vertex.index()))
                .chain(neighbors.iter().map(|j| j.index()))
                .max()
                .map_or(0, |m| m + 1);
            let mut step = vec![usize::MAX; n];
            for (k, h) in headers.iter().enumerate() {
                step[h.vertex.index()] = k;
            }
            let mut starts = vec![0usize; headers.len() + 1];
            for j in neighbors {
                // The pinned slot takes shares but pivots never; zeroed between the passes.
                if let Some(&k) = step.get(j.index()).filter(|&&k| k != usize::MAX) {
                    starts[k + 1] += 1;
                }
            }
            for k in 0..headers.len() {
                starts[k + 1] += starts[k];
            }
            let mut at = starts.clone();
            let total = starts[headers.len()];
            let mut sources = vec![I::zero(); total];
            let mut shares = vec![T::zero(); total];
            let mut end = 0;
            // Steps in order, so each target's sources land in step order.
            for h in headers {
                let span = end..end + h.len.index();
                end = span.end;
                for (&j, &c) in neighbors[span.clone()].iter().zip(&coefficients[span]) {
                    let k = step[j.index()];
                    if k != usize::MAX {
                        sources[at[k]] = h.vertex;
                        shares[at[k]] = c;
                        at[k] += 1;
                    }
                }
            }
            Incoming {
                starts,
                sources,
                shares,
            }
        })
    }

    /// [`substitute`](Self::substitute) on `threads`, bit for bit.
    pub(in crate::factor) fn substitute_on<V: Batch<T>>(
        &self,
        y: &mut [V],
        pinned: Option<usize>,
        threads: Threads,
    ) {
        match path() {
            Path::Levels => self.substitute_levels(y, pinned, threads),
            _ => self.substitute_dependencies(y, pinned, threads),
        }
    }

    /// Step `k` forward: its vertex's value plus each incoming share of a source pivot, in step order, unscaled; `ready(s)` returns once source `s` is final.
    #[inline(always)]
    fn forward_step<V: Batch<T>>(
        &self,
        incoming: &Incoming<T, I>,
        k: usize,
        y: Shared<V>,
        ready: impl Fn(usize),
    ) -> usize {
        let v = self.headers[k].vertex.index();
        let mut pivot = y.get(v);
        let span = incoming.starts[k]..incoming.starts[k + 1];
        for (&s, &c) in incoming.sources[span.clone()]
            .iter()
            .zip(&incoming.shares[span])
        {
            ready(s.index());
            pivot = pivot.add(y.get(s.index()).mul(c));
        }
        // Unscaled: later steps read the pivot; the backward pass scales it.
        y.set(v, pivot);
        v
    }

    /// Step `k` backward, as the serial pass's gather: its scaled pivot in lane 0, `SPLIT` lanes; `ready(j)` returns once neighbor `j` is final.
    #[inline(always)]
    fn backward_step<V: Batch<T>>(
        &self,
        ends: &[usize],
        k: usize,
        y: Shared<V>,
        ready: impl Fn(usize),
    ) -> usize {
        let (neighbors, coefficients) = (&self.neighbors, &self.coefficients);
        let header = &self.headers[k];
        let span = ends[k]..ends[k + 1];
        let v = header.vertex.index();
        let read = |j: I| {
            ready(j.index());
            y.get(j.index())
        };
        let own = y.get(v).mul(header.inverse_degree);
        let value = match coefficients[span.clone()] {
            [] => own,
            [c] if c == T::one() => own.add(read(neighbors[span.start])),
            [c] => own.add(read(neighbors[span.start]).mul(c)),
            _ => {
                let mut lanes = [V::zero(); SPLIT];
                lanes[0] = own;
                let mut js = neighbors[span.clone()].chunks_exact(SPLIT);
                let mut cs = coefficients[span].chunks_exact(SPLIT);
                for (js, cs) in js.by_ref().zip(cs.by_ref()) {
                    for lane in 0..SPLIT {
                        lanes[lane] = lanes[lane].add(read(js[lane]).mul(cs[lane]));
                    }
                }
                let mut total = lanes.iter().fold(V::zero(), |sum, &lane| sum.add(lane));
                for (&j, &c) in js.remainder().iter().zip(cs.remainder()) {
                    total = total.add(read(j).mul(c));
                }
                total
            }
        };
        y.set(v, value);
        v
    }

    pub(super) fn substitute_dependencies<V: Batch<T>>(
        &self,
        y: &mut [V],
        pinned: Option<usize>,
        threads: Threads,
    ) {
        let (incoming, ends) = (self.incoming(), self.ends_by_step());
        let m = self.headers.len();
        let (tasks, chunk) = (threads.tasks(), chunk());
        // 1 once a vertex's forward value is final, 2 its backward one.
        let flags: Vec<AtomicU8> = (0..y.len()).map(|_| AtomicU8::new(0)).collect();
        let shared = Shared(y.as_mut_ptr());
        let next = AtomicUsize::new(0);
        on_tasks(tasks, || loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= m {
                break;
            }
            for k in start..(start + chunk).min(m) {
                let v = self.forward_step(incoming, k, shared, |s| wait(&flags, s, 1));
                flags[v].store(1, Ordering::Release);
            }
        });
        if let Some(pinned) = pinned {
            y[pinned] = V::zero();
            flags[pinned].store(2, Ordering::Relaxed);
        }
        let shared = Shared(y.as_mut_ptr());
        let next = AtomicUsize::new(0);
        on_tasks(tasks, || loop {
            let start = next.fetch_add(chunk, Ordering::Relaxed);
            if start >= m {
                break;
            }
            for back in start..(start + chunk).min(m) {
                let v = self.backward_step(ends, m - 1 - back, shared, |j| wait(&flags, j, 2));
                flags[v].store(2, Ordering::Release);
            }
        });
    }

    /// Each step's first entry, and the end: `m + 1` offsets.
    fn ends_by_step(&self) -> &[usize] {
        self.step_starts.get_or_init(|| {
            let mut starts = Vec::with_capacity(self.headers.len() + 1);
            let mut end = 0;
            starts.push(0);
            for h in &self.headers {
                end += h.len.index();
                starts.push(end);
            }
            starts
        })
    }

    /// Both passes' levels, built on first use.
    fn levels(&self) -> &Levels {
        self.levels.get_or_init(|| {
            let (incoming, ends) = (self.incoming(), self.ends_by_step());
            let m = self.headers.len();
            let n = 1
                + (self.headers.iter().map(|h| h.vertex.index()))
                    .chain(self.neighbors.iter().map(|j| j.index()))
                    .max()
                    .unwrap_or(0);
            let mut level_of = vec![0u32; n];
            // Forward: one past the deepest source.
            let mut forward = vec![0u32; m];
            for k in 0..m {
                let span = incoming.starts[k]..incoming.starts[k + 1];
                let level = (incoming.sources[span].iter())
                    .map(|s| level_of[s.index()] + 1)
                    .max()
                    .unwrap_or(0);
                forward[k] = level;
                level_of[self.headers[k].vertex.index()] = level;
            }
            // Backward: one past the deepest neighbor, later steps first.
            level_of.iter_mut().for_each(|l| *l = 0);
            let mut backward = vec![0u32; m];
            for k in (0..m).rev() {
                let level = (self.neighbors[ends[k]..ends[k + 1]].iter())
                    .map(|j| level_of[j.index()] + 1)
                    .max()
                    .unwrap_or(0);
                backward[k] = level;
                level_of[self.headers[k].vertex.index()] = level;
            }
            Levels {
                forward: Schedule::of(&forward, wide()),
                backward: Schedule::of(&backward, wide()),
            }
        })
    }

    pub(super) fn substitute_levels<V: Batch<T>>(
        &self,
        y: &mut [V],
        pinned: Option<usize>,
        threads: Threads,
    ) {
        let (incoming, ends, levels) = (self.incoming(), self.ends_by_step(), self.levels());
        let chunk = chunk();
        let shared = Shared(y.as_mut_ptr());
        levels.forward.run(threads, chunk, |k| {
            self.forward_step(incoming, k, shared, |_| {});
        });
        if let Some(pinned) = pinned {
            y[pinned] = V::zero();
        }
        let shared = Shared(y.as_mut_ptr());
        levels.backward.run(threads, chunk, |k| {
            self.backward_step(ends, k, shared, |_| {});
        });
    }
}

fn wide() -> usize {
    static WIDE: OnceLock<usize> = OnceLock::new();
    *WIDE.get_or_init(|| env("PROBE_WIDE", 64))
}

/// Both passes' schedules.
#[derive(Clone, Debug, Default)]
pub(super) struct Levels {
    forward: Schedule,
    backward: Schedule,
}

/// Steps grouped by level, and the stretches they run in: a level of at least `wide` steps on its own, shared across tasks; consecutive narrower levels as one serial stretch, in level order.
#[derive(Clone, Debug, Default)]
pub(crate) struct Schedule {
    order: Vec<u32>,
    /// `(start, end, shared)` into `order`.
    stretches: Vec<(usize, usize, bool)>,
}

impl Schedule {
    fn of(level: &[u32], wide: usize) -> Self {
        let depth = level.iter().max().map_or(0, |&l| l as usize + 1);
        let mut starts = vec![0usize; depth + 1];
        for &l in level {
            starts[l as usize + 1] += 1;
        }
        for d in 0..depth {
            starts[d + 1] += starts[d];
        }
        let mut at = starts.clone();
        let mut order = vec![0u32; level.len()];
        for (k, &l) in level.iter().enumerate() {
            order[at[l as usize]] = k as u32;
            at[l as usize] += 1;
        }
        let mut stretches: Vec<(usize, usize, bool)> = Vec::new();
        for d in 0..depth {
            let (start, end) = (starts[d], starts[d + 1]);
            let shared = end - start >= wide;
            match stretches.last_mut() {
                Some(last) if !shared && !last.2 => last.1 = end,
                _ => stretches.push((start, end, shared)),
            }
        }
        if std::env::var_os("PROBE_LEVELS").is_some() {
            let barriers = stretches.iter().filter(|s| s.2).count();
            let serial: usize = stretches.iter().filter(|s| !s.2).map(|s| s.1 - s.0).sum();
            eprintln!(
                "[probe-levels] steps={} levels={depth} wide={wide} shared_levels={barriers} serial_stretches={} serial_steps={serial}",
                level.len(),
                stretches.len() - barriers,
            );
        }
        Self { order, stretches }
    }

    /// Each stretch in turn: a shared one's steps split across `threads` in chunks of `chunk`, a barrier after it; a serial one on this thread.
    fn run(&self, threads: Threads, chunk: usize, step: impl Fn(usize) + Sync) {
        use rayon::prelude::*;
        for &(start, end, shared) in &self.stretches {
            let steps = &self.order[start..end];
            match shared && threads.tasks() > 1 {
                true => steps
                    .par_chunks(chunk)
                    .for_each(|ks| ks.iter().for_each(|&k| step(k as usize))),
                false => steps.iter().for_each(|&k| step(k as usize)),
            }
        }
    }
}
