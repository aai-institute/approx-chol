//! PROTOTYPE(#581): the substitution of one large factor on several threads, bit for bit the serial one.
//!
//! The forward pass gathers: step `k` sums its vertex's incoming shares in step order, the order the serial scatter adds them, from a transposed copy built on first use. The backward pass already gathers. Each pass claims chunks of steps in order from one counter and waits on a done flag per vertex it reads, so a pass needs no barrier and finishes however few of its tasks run.
//!
//! `PROBE_SUBST` picks the path: `serial` (main's), `dep` (dependency-counted, the default here) or `level` (level-scheduled); `PROBE_PAR_MIN` the entries below which a factor stays serial, `PROBE_CHUNK` the steps a claim takes.
#![allow(unsafe_code, clippy::needless_range_loop)]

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

fn fwd_lanes() -> bool {
    static LANES: OnceLock<bool> = OnceLock::new();
    *LANES.get_or_init(|| std::env::var_os("PROBE_FWD_LANES").is_some())
}

fn chunk() -> usize {
    static CHUNK: OnceLock<usize> = OnceLock::new();
    *CHUNK.get_or_init(|| env("PROBE_CHUNK", 8))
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
        // PROBE(#581) reach: each factor size an apply meets, with its budget, once.
        if std::env::var_os("PROBE_REACH").is_some() {
            static SEEN: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
            let key = (self.neighbors.len(), threads.tasks());
            let mut seen = SEEN.lock().expect("reach log");
            if !seen.contains(&key) {
                seen.push(key);
                eprintln!(
                    "[reach581] entries={} tasks={} pool={}",
                    key.0,
                    key.1,
                    rayon::current_num_threads()
                );
            }
        }
        path() != Path::Serial
            && (threads.tasks() > 1 || std::env::var_os("PROBE_FORCE").is_some())
            && self.neighbors.len() >= par_min()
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
        let (sources, shares) = (&incoming.sources[span.clone()], &incoming.shares[span]);
        if fwd_lanes() && sources.len() > SPLIT {
            // Thread-invariant but not main's bits: the scatter's order is one chain of adds, latency-bound.
            let mut lanes = [V::zero(); SPLIT];
            lanes[0] = pivot;
            let mut js = sources.chunks_exact(SPLIT);
            let mut cs = shares.chunks_exact(SPLIT);
            for (js, cs) in js.by_ref().zip(cs.by_ref()) {
                for lane in 0..SPLIT {
                    ready(js[lane].index());
                    lanes[lane] = lanes[lane].add(y.get(js[lane].index()).mul(cs[lane]));
                }
            }
            pivot = lanes.iter().fold(V::zero(), |sum, &lane| sum.add(lane));
            for (&s, &c) in js.remainder().iter().zip(cs.remainder()) {
                ready(s.index());
                pivot = pivot.add(y.get(s.index()).mul(c));
            }
        } else {
            for (&s, &c) in sources.iter().zip(shares) {
                ready(s.index());
                pivot = pivot.add(y.get(s.index()).mul(c));
            }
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

    /// Each pass's latest dependency per step, in that pass's order (forward: step order; backward: reverse), `None` where it has none: what a step waits on.
    fn needs(&self) -> &Needs {
        self.needs.get_or_init(|| {
            let (incoming, ends) = (self.incoming(), self.ends_by_step());
            let m = self.headers.len();
            let n = 1
                + (self.headers.iter().map(|h| h.vertex.index()))
                    .chain(self.neighbors.iter().map(|j| j.index()))
                    .max()
                    .unwrap_or(0);
            let mut step = vec![u32::MAX; n];
            for (k, h) in self.headers.iter().enumerate() {
                step[h.vertex.index()] = k as u32;
            }
            // Only dependencies before the position's own chunk: those within it ran before it on the same task.
            let chunk = chunk();
            let outside = |r: usize, d: usize| d / chunk < r / chunk;
            let forward = (0..m)
                .map(|k| {
                    let span = incoming.starts[k]..incoming.starts[k + 1];
                    (incoming.sources[span].iter())
                        .map(|s| step[s.index()] as usize)
                        .filter(|&d| outside(k, d))
                        .max()
                        .map_or(u32::MAX, |d| d as u32)
                })
                .collect();
            // Backward order runs `r = m - 1 - k`; a neighbor's step `k' > k` is `r' < r`.
            let backward = (0..m)
                .map(|r| {
                    let k = m - 1 - r;
                    (self.neighbors[ends[k]..ends[k + 1]].iter())
                        .map(|j| step[j.index()])
                        .filter(|&s| s != u32::MAX)
                        .map(|s| m - 1 - s as usize)
                        .filter(|&d| outside(r, d))
                        .max()
                        .map_or(u32::MAX, |d| d as u32)
                })
                .collect();
            Needs { forward, backward }
        })
    }

    pub(super) fn substitute_dependencies<V: Batch<T>>(
        &self,
        y: &mut [V],
        pinned: Option<usize>,
        threads: Threads,
    ) {
        let (incoming, ends, needs) = (self.incoming(), self.ends_by_step(), self.needs());
        let m = self.headers.len();
        let (tasks, chunk) = (threads.tasks(), chunk());
        if std::env::var_os("PROBE_SIM").is_some() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| self.simulate(needs, chunk));
        }
        let shared = Shared(y.as_mut_ptr());
        // PROBE_FWD_SERIAL: the forward pass, whose critical path is short, on this task alone.
        let forward_tasks = match std::env::var_os("PROBE_FWD_SERIAL") {
            Some(_) => 1,
            None => tasks,
        };
        pass(forward_tasks, chunk, &needs.forward, |k| {
            self.forward_step(incoming, k, shared, |_| {});
        });
        if let Some(pinned) = pinned {
            y[pinned] = V::zero();
        }
        let shared = Shared(y.as_mut_ptr());
        pass(tasks, chunk, &needs.backward, |r| {
            self.backward_step(ends, m - 1 - r, shared, |_| {});
        });
    }

    /// PROBE: each pass's makespan over its serial time, a step costing `entries + 2`, for 2 / 4 / 8 tasks: under the watermark at this chunk, and on the exact dependencies with unlimited tasks (critical path).
    fn simulate(&self, needs: &Needs, chunk: usize) {
        let (incoming, ends) = (self.incoming(), self.ends_by_step());
        let m = self.headers.len();
        let n = 1
            + (self.headers.iter().map(|h| h.vertex.index()))
                .chain(self.neighbors.iter().map(|j| j.index()))
                .max()
                .unwrap_or(0);
        let mut step = vec![usize::MAX; n];
        for (k, h) in self.headers.iter().enumerate() {
            step[h.vertex.index()] = k;
        }
        let fcost: Vec<f64> = (0..m)
            .map(|k| (incoming.starts[k + 1] - incoming.starts[k]) as f64 + 2.0)
            .collect();
        let bcost: Vec<f64> = (0..m)
            .map(|r| {
                let k = m - 1 - r;
                (ends[k + 1] - ends[k]) as f64 + 2.0
            })
            .collect();
        // Exact critical paths.
        let mut finish = vec![0.0f64; m];
        for k in 0..m {
            let span = incoming.starts[k]..incoming.starts[k + 1];
            let start = incoming.sources[span]
                .iter()
                .map(|s| finish[step[s.index()]])
                .fold(0.0, f64::max);
            finish[k] = start + fcost[k];
        }
        let fcp = finish.iter().copied().fold(0.0, f64::max);
        let mut finish_b = vec![0.0f64; m];
        for k in (0..m).rev() {
            let start = self.neighbors[ends[k]..ends[k + 1]]
                .iter()
                .filter(|j| step[j.index()] != usize::MAX)
                .map(|j| finish_b[step[j.index()]])
                .fold(0.0, f64::max);
            finish_b[k] = start + bcost[m - 1 - k];
        }
        let bcp = finish_b.iter().copied().fold(0.0, f64::max);
        let sim = |need: &[u32], cost: &[f64], p: usize| -> f64 {
            let chunks = m.div_ceil(chunk);
            let mut free = vec![0.0f64; p];
            let mut prefix = vec![0.0f64; chunks];
            let mut done_at = vec![0.0f64; chunks];
            for c in 0..chunks {
                let w = (0..p).min_by(|&a, &b| free[a].total_cmp(&free[b])).unwrap();
                let mut t = free[w];
                for r in c * chunk..((c + 1) * chunk).min(m) {
                    if need[r] != u32::MAX {
                        t = t.max(prefix[need[r] as usize / chunk]);
                    }
                    t += cost[r];
                }
                done_at[c] = t;
                prefix[c] = if c == 0 { t } else { prefix[c - 1].max(t) };
                free[w] = t;
            }
            let _ = done_at;
            prefix[chunks - 1]
        };
        let (fs, bs): (f64, f64) = (fcost.iter().sum(), bcost.iter().sum());
        let speed = |p| {
            fs / sim(&needs.forward, &fcost, p) * 0.0
                + (fs + bs) / (sim(&needs.forward, &fcost, p) + sim(&needs.backward, &bcost, p))
        };
        eprintln!(
            "[probe-sim] steps={m} chunk={chunk} work/critical forward {:.1} backward {:.1}; watermark speedup p2 {:.2} p4 {:.2} p8 {:.2}",
            fs / fcp, bs / bcp, speed(2), speed(4), speed(8)
        );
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

/// Each pass's latest dependency per position in its order, `u32::MAX` for none.
#[derive(Clone, Debug, Default)]
pub(super) struct Needs {
    forward: Vec<u32>,
    backward: Vec<u32>,
}

/// One pass over positions `0..need.len()` in order on `tasks` tasks: claims of `chunk` positions from one counter, a done flag per chunk, and each task's watermark of leading chunks it has seen done. A position runs once its latest dependency is in its own chunk (done before it) or below the watermark: one compare per step, flags read only to move the watermark.
fn pass(tasks: usize, chunk: usize, need: &[u32], step: impl Fn(usize) + Sync) {
    let m = need.len();
    let chunks = m.div_ceil(chunk);
    let done: Vec<AtomicU8> = (0..chunks).map(|_| AtomicU8::new(0)).collect();
    let next = AtomicUsize::new(0);
    on_tasks(tasks, || {
        // Positions below `seen` are known done.
        let mut seen = 0usize;
        loop {
            let c = next.fetch_add(1, Ordering::Relaxed);
            if c >= chunks {
                break;
            }
            let start = c * chunk;
            for r in start..(start + chunk).min(m) {
                let n = need[r];
                if n != u32::MAX && n as usize >= seen {
                    let mut w = seen / chunk;
                    while w * chunk <= n as usize {
                        if done[w].load(Ordering::Acquire) == 1 {
                            w += 1;
                        } else {
                            std::hint::spin_loop();
                        }
                    }
                    seen = w * chunk;
                }
                step(r);
            }
            done[c].store(1, Ordering::Release);
        }
    });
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
