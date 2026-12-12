//! Approximate Cholesky of a whole SDDM: clique-tree elimination in minimum-degree order (GKS 2023, Algorithm 8, stars by Algorithm 6); a block above [`PHASED_FROM`] vertices may first pivot its local minima, by row length.

#![allow(clippy::type_complexity, reason = "probe #547's scratch tuples")]

mod dd;
mod graph;
mod ordering;
mod rounds;

use rand::rngs::Xoshiro256PlusPlus;

use crate::factor::clique_tree::{absorb, CliqueTreeSampler, Copies, Fill, Multi, Pair, Single};
use crate::factor::sdd::Sdd;
use crate::factor::sign::Sign;
#[cfg(feature = "serde")]
use crate::factor::within_one;
use crate::sgdd::FactorTail;
use crate::{narrow, Batch, Index, Real};
use graph::{EliminationGraph, Landings};
use ordering::MinDegreeOrder;

/// A task's AC or AC2 elimination; small blocks reuse its buffers (malloc was 17% of 20-vertex covers).
pub(crate) struct CliqueTreeElimination<T, I>(ByCopies<T, I>);

enum ByCopies<T, I> {
    Ac(Elimination<T, I, Single>),
    Ac2(Elimination<T, I, Multi>),
}

impl<T: Real, I: Index> CliqueTreeElimination<T, I> {
    pub(in crate::factor) fn new(copies: Option<Multi>) -> Self {
        Self(match copies {
            None => ByCopies::Ac(Elimination::new(Single)),
            Some(copies) => ByCopies::Ac2(Elimination::new(copies)),
        })
    }

    /// Every vertex of `M`, each star replaced by a sampled clique tree, but a floating `M`'s last: returned as the slot the solve zeroes. Above [`PHASED_FROM`] vertices, [`LocalMinima`] may pivot first, by row length; the rest go in minimum-degree order.
    pub(super) fn eliminate<S: Sign<T, I>>(
        &mut self,
        m: Sdd<T, I>,
        sign: S,
        draws: Xoshiro256PlusPlus,
        tail: Option<FactorTail<'_, T>>,
    ) -> (ApproximateCholesky<T, I>, Option<usize>) {
        match &mut self.0 {
            ByCopies::Ac(elimination) => elimination.eliminate(m, sign, draws, tail),
            ByCopies::Ac2(elimination) => elimination.eliminate(m, sign, draws, tail),
        }
    }
}

/// A block this small keeps its buffers for the task's next, its graph's slab never compacted; a larger one frees them.
const REUSED_UP_TO: usize = 1024;

/// One copy count's elimination: `C` reaches every edge, so it is fixed per task.
struct Elimination<T, I, C: Copies> {
    copies: C,
    graph: EliminationGraph<T, I, C>,
    clique: CliqueTreeSampler<T, I, C>,
    fill: Fill<T, I, C>,
    order: MinDegreeOrder<I>,
}

impl<T: Real, I: Index, C: Copies> Elimination<T, I, C> {
    fn new(copies: C) -> Self {
        Self {
            copies,
            graph: EliminationGraph::new(),
            clique: CliqueTreeSampler::new(copies),
            fill: Fill::new(),
            order: MinDegreeOrder::new(),
        }
    }

    fn eliminate<S: Sign<T, I>>(
        &mut self,
        m: Sdd<T, I>,
        sign: S,
        mut draws: Xoshiro256PlusPlus,
        tail: Option<FactorTail<'_, T>>,
    ) -> (ApproximateCholesky<T, I>, Option<usize>) {
        let (slots, ground, gauge) = (m.n(), m.ground(), m.gauge(tail));
        let never = ground.or(gauge);
        let room = EliminationGraph::<T, I, C>::room(&m);
        let n = room.len();
        let t_start = std::time::Instant::now();
        let first = (n > PHASED_FROM)
            .then(|| LocalMinima::of(&m, &room, never))
            .flatten();
        let trace = probe::traced();
        if trace && n > PHASED_FROM {
            eprintln!(
                "probe547 block n={n} first={:?}",
                first.as_ref().map(|f| n - f.left)
            );
        }
        let (mut steps, left) = match first {
            None => {
                self.graph.load(&m, &room, self.copies);
                drop((m, room));
                let steps = ApproximateCholesky::with_capacity(n, 0);
                self.pivot_rest(steps, (never, n), sign, &mut draws, slots, true)
            }
            Some(first) => {
                let steps = self.pivot_first((m, room), &first, sign, &mut draws, slots);
                // The graph left numbers the vertices left by `first`'s ids, which keep their order, so the ground stays past the slots.
                let from = steps.ends();
                let mut vertices = Vec::with_capacity(first.left);
                vertices.extend((0..n).filter(|&v| !first.gone(v)).map(I::from_index));
                let (never, sign) = (
                    never.map(|v| first.id(I::from_index(v))),
                    sign.renumbered(|g| I::from_index(first.id(g))),
                );
                let slots = slots - (n - first.left);
                drop(first);
                let (mut steps, left) =
                    self.pivot_rest(steps, (never, n), sign, &mut draws, slots, true);
                steps.renumber(from, |v| vertices[v.index()]);
                (steps, vertices[left].index())
            }
        };
        if std::env::var("PROBE_DEPTH").is_ok() && n > PHASED_FROM {
            steps.depth_trace(n);
        }
        // Doubling past the estimate otherwise retains up to 2x the entries (+30% on grids).
        steps.neighbors.shrink_to_fit();
        steps.coefficients.shrink_to_fit();
        let pinned = ground
            .is_none()
            .then_some(left)
            .filter(|_| probe::stop_at().is_none() || std::env::var("PROBE_PIN").is_ok());
        if trace && n > PHASED_FROM {
            eprintln!(
                "probe547 block_total_s={:.4} entries={}",
                t_start.elapsed().as_secs_f64(),
                steps.neighbors.len()
            );
        }
        if n > REUSED_UP_TO {
            *self = Self::new(self.copies);
        }
        (steps, pinned)
    }

    /// The graph's vertices in minimum-degree order but `never`, or the order's last, keys scaled for `scale_n` vertices; returns the steps and the vertex left.
    fn pivot_rest<S: Sign<T, I>>(
        &mut self,
        mut steps: ApproximateCholesky<T, I>,
        (never, scale_n): (Option<usize>, usize),
        sign: S,
        draws: &mut Xoshiro256PlusPlus,
        slots: usize,
        dd: bool,
    ) -> (ApproximateCholesky<T, I>, usize) {
        let knobs = dd::Knobs::from_env().filter(|k| dd && self.graph.n() > k.tail);
        if let Some(knobs) = knobs.filter(|_| sign.ground().is_none()) {
            let left = dd::rounds(
                &self.graph,
                self.copies,
                &mut steps,
                slots,
                sign,
                never,
                draws,
                knobs,
            );
            let vertices = left.vertices;
            let eliminated = self.graph.n() - vertices.len();
            self.graph
                .load_merged(&left.pairs, vertices.len(), self.copies);
            drop(left.pairs);
            let never = never.map(|v| vertices.binary_search(&v).expect("never pivots"));
            let from = steps.ends();
            let (mut steps, l) = self.pivot_rest(
                steps,
                (never, scale_n),
                sign,
                draws,
                slots - eliminated,
                false,
            );
            steps.renumber(from, |v| I::from_index(vertices[v.index()]));
            return (steps, vertices[l]);
        }
        let pivots = self.graph.n() - 1;
        if let Some(order) = probe::fixed_order() {
            let edge_ends = self.graph.edge_ends();
            steps.neighbors.reserve_exact(edge_ends);
            steps.coefficients.reserve_exact(edge_ends);
            let left = match probe::fixed_parallel() {
                true => self.pivot_fixed_par(draws, &mut steps, slots, sign, never, order),
                false => self.pivot_fixed(draws, &mut steps, slots, sign, never, order),
            };
            return (steps, left);
        }
        let edge_ends = self.graph.edge_ends();
        let queue = |v| Some(v) != never;
        self.order
            .load(&self.graph, self.copies, queue, edge_ends, scale_n);
        steps.neighbors.reserve_exact(edge_ends);
        steps.coefficients.reserve_exact(edge_ends);
        let pivots = match probe::rounds() {
            Some(probe) if probe.parallel => {
                self.pivot_par(draws, &mut steps, slots, sign, pivots, probe)
            }
            Some(probe) => self.pivot_rounds(draws, &mut steps, slots, sign, pivots, probe),
            None => pivots,
        };
        let t_tail = std::time::Instant::now();
        let consumed = self.pivot_all(draws, &mut steps, slots, sign, pivots, never.is_none());
        if probe::traced() && pivots > PHASED_FROM {
            eprintln!(
                "probe547 serial_pivots={pivots} serial_s={:.4}",
                t_tail.elapsed().as_secs_f64()
            );
        } else if probe::traced() && pivots > 64 {
            eprintln!(
                "probe547 tail_pivots={pivots} tail_s={:.4}",
                t_tail.elapsed().as_secs_f64()
            );
        }
        let left = never
            .or(consumed)
            .unwrap_or_else(|| self.order.next_vertex());
        (steps, left)
    }

    #[inline(never)] // Inlined, its codegen moves with the buffer handling: grids +1-3%.
    fn pivot_all<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        steps: &mut ApproximateCholesky<T, I>,
        slots: usize,
        sign: S,
        pivots: usize,
        floating: bool,
    ) -> Option<usize> {
        let Self {
            copies: split,
            graph,
            clique,
            fill,
            order,
        } = self;
        let mut landings = Landings::default();
        let marks = [
            pivots.saturating_sub(1),
            pivots / 2,
            pivots / 10,
            pivots / 50,
        ];
        let dd = probe::dd_sets() && pivots > PHASED_FROM;
        let cond = probe::tail_cond_on() && pivots > PHASED_FROM;
        let cond_marks = [pivots / 5, pivots / 10, pivots / 20, pivots / 50];
        let (t_all, mut probing) = (std::time::Instant::now(), 0.0f64);
        let stop = probe::stop_at()
            .filter(|_| pivots > PHASED_FROM)
            .map(|f| (f * pivots as f64) as usize);
        let mut diagonal: Option<Vec<f64>> = None;
        for remaining in (0..pivots).rev() {
            if stop == Some(remaining + 1) {
                // Probe #547: the rest as Jacobi, each vertex's degree in the graph left.
                let weight = |w: T| crate::widen(sign.magnitude(w));
                diagonal = Some(
                    (0..graph.n())
                        .map(|v| graph.neighbors(v).map(|(_, _, w)| weight(w)).sum())
                        .collect(),
                );
                if probe::traced() {
                    eprintln!(
                        "probe547 stop left={} at_s={:.4} entries={}",
                        remaining + 1,
                        t_all.elapsed().as_secs_f64(),
                        steps.neighbors.len()
                    );
                }
            }
            if let Some(d) = &diagonal {
                let v = order.next_vertex();
                steps.push(v, (d[v], std::iter::empty()), slots);
                continue;
            }
            if dd && marks.contains(&remaining) {
                probe::dd_stats(graph, order, sign, remaining + 1);
            }
            if cond && cond_marks.contains(&remaining) {
                let at = t_all.elapsed().as_secs_f64() - probing;
                let t = std::time::Instant::now();
                probe::tail_cond(
                    graph,
                    sign,
                    remaining + 1,
                    pivots,
                    at,
                    steps.neighbors.len(),
                );
                probing += t.elapsed().as_secs_f64();
            }
            let v = order.next_vertex();
            fill.clear();
            let row = graph.neighbors(v);
            let entries = row.len() as u32;
            let column = clique.eliminate(draws, row, fill, sign);
            steps.push(v, column, slots);
            graph.eliminate_vertex(v);
            let mut search = landings.search(entries, clique.neighbors().len(), remaining);
            for &edge in fill.iter() {
                graph.push_fill(edge, &mut search, *split, sign);
            }
            landings.add(&search);
            order.update(graph, clique.neighbors());
            // Its own pass: chained onto the neighbors, it cost unsigned 16-vertex paths +5-8%.
            order.update(graph, clique.dropped());
        }
        let consumed = match (&diagonal, floating) {
            (Some(d), true) if std::env::var("PROBE_PIN").is_err() => {
                let v = order.next_vertex();
                steps.push(v, (d[v], std::iter::empty()), slots);
                Some(v)
            }
            _ => None,
        };
        if cond {
            eprintln!(
                "probe547 tailcond done pivots={pivots} pivot_all_s={:.4} entries={}",
                t_all.elapsed().as_secs_f64() - probing,
                steps.neighbors.len()
            );
        }
        consumed
    }

    /// Probe #547: a fixed order, each vertex's list holding only its later neighbors; fill goes to the earlier end, so nothing is ever removed. Returns the vertex left.
    fn pivot_fixed<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        steps: &mut ApproximateCholesky<T, I>,
        slots: usize,
        sign: S,
        never: Option<usize>,
        by: probe::Order,
    ) -> usize {
        use std::time::Instant;
        let t0 = Instant::now();
        let graph = &self.graph;
        let n = graph.n();
        let mix = |v: usize| {
            let mut z = (v as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut order: Vec<usize> = (0..n).filter(|&v| Some(v) != never).collect();
        match by {
            probe::Order::Degree => order.sort_by_key(|&v| (graph.degree(v), v)),
            probe::Order::Random => order.sort_by_key(|&v| mix(v)),
        }
        let left = match never {
            Some(v) => v,
            None => order.pop().expect("a vertex"),
        };
        let mut pos = vec![0u32; n];
        for (k, &v) in order.iter().enumerate() {
            pos[v] = k as u32;
        }
        pos[left] = u32::MAX;
        let mut lists: Vec<Vec<(I, C, T)>> = (0..n)
            .map(|v| {
                (graph.neighbors(v))
                    .filter(|&(u, _, _)| pos[v] < pos[u.index()])
                    .collect()
            })
            .collect();
        self.graph = EliminationGraph::new();
        let load_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let Self { clique, fill, .. } = self;
        let (mut most, mut sum) = (0usize, 0usize);
        for &v in &order {
            let row = std::mem::take(&mut lists[v]);
            (most, sum) = (most.max(row.len()), sum + row.len());
            fill.clear();
            let column = clique.eliminate(draws, row.into_iter(), fill, sign);
            steps.push(v, column, slots);
            for &(a, b, copies, weight) in fill.iter() {
                let (early, late) = match pos[a.index()] < pos[b.index()] {
                    true => (a, b),
                    false => (b, a),
                };
                lists[early.index()].push((late, copies, weight));
            }
        }
        if probe::traced() {
            eprintln!(
                "probe547 fixed order={by:?} pivots={} load_s={load_s:.4} pivot_s={:.4} row_mean={:.1} row_max={most}",
                order.len(),
                t1.elapsed().as_secs_f64(),
                sum as f64 / order.len().max(1) as f64
            );
        }
        left
    }

    /// Probe #547: [`pivot_fixed`](Self::pivot_fixed) in parallel: a vertex is ready once no vertex before it holds an edge to it; draws keyed by vertex and each row sorted canonically, so its bits are the same under any schedule.
    fn pivot_fixed_par<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        steps: &mut ApproximateCholesky<T, I>,
        slots: usize,
        sign: S,
        never: Option<usize>,
        by: probe::Order,
    ) -> usize {
        use rand::{Rng, SeedableRng};
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        use std::sync::Mutex;
        use std::time::Instant;
        let t0 = Instant::now();
        let base = draws.next_u64();
        let graph = &self.graph;
        let n = graph.n();
        let mix = |v: usize| {
            let mut z = (v as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut order: Vec<usize> = (0..n).filter(|&v| Some(v) != never).collect();
        match by {
            probe::Order::Degree => order.sort_by_key(|&v| (graph.degree(v), v)),
            probe::Order::Random => order.sort_by_key(|&v| mix(v)),
        }
        let left = match never {
            Some(v) => v,
            None => order.pop().expect("a vertex"),
        };
        let mut pos = vec![0u32; n];
        for (k, &v) in order.iter().enumerate() {
            pos[v] = k as u32;
        }
        pos[left] = u32::MAX;
        let dep: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let lists: Vec<rounds::SpinList<(I, C, T)>> = (0..n)
            .map(|v| {
                let row: Vec<_> = (graph.neighbors(v))
                    .filter(|&(u, _, _)| pos[v] < pos[u.index()])
                    .collect();
                for &(u, _, _) in &row {
                    dep[u.index()].fetch_add(1, Relaxed);
                }
                rounds::SpinList::new(row)
            })
            .collect();
        self.graph = EliminationGraph::new();
        let load_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let threads = rayon::current_num_threads().max(1);
        let split = self.copies;
        let scratch: Vec<Mutex<Scratch<T, I, C>>> = (0..threads)
            .map(|_| {
                Mutex::new((
                    CliqueTreeSampler::new(split),
                    Fill::new(),
                    vec![0u32; n],
                    Vec::new(),
                ))
            })
            .collect();
        let columns: Vec<Mutex<Option<(f64, Vec<(I, f64)>)>>> =
            (0..n).map(|_| Mutex::new(None)).collect();
        /// Sampler, fill, per-neighbor stamps and a row's duplicates.
        type Scratch<T, I, C> = (
            CliqueTreeSampler<T, I, C>,
            Fill<T, I, C>,
            Vec<u32>,
            Vec<(I, C, T)>,
        );
        struct Ctx<'a, T, I, C: Copies> {
            pos: &'a [u32],
            dep: &'a [AtomicU32],
            lists: &'a [rounds::SpinList<(I, C, T)>],
            columns: &'a [Mutex<Option<(f64, Vec<(I, f64)>)>>],
            scratch: &'a [Mutex<Scratch<T, I, C>>],
            left: usize,
            base: u64,
            threads: usize,
        }
        fn run<'s, T: Real, I: Index, C: Copies, S: Sign<T, I> + 's>(
            scope: &rayon::Scope<'s>,
            ctx: &'s Ctx<'s, T, I, C>,
            sign: S,
            v: usize,
        ) {
            let mut row = ctx.lists[v].take();
            let at = rayon::current_thread_index().unwrap_or(0) % ctx.threads;
            let mut guard = ctx.scratch[at].lock().expect("unpoisoned");
            let (sampler, fill, stamps, dups) = &mut *guard;
            fill.clear();
            // Only a duplicate's merge order moves a bit (the star sorts its merged entries totally): duplicates go last, by neighbor then weight.
            let stamp = v as u32 + 1;
            let mut duplicated = false;
            for &(u, _, _) in &row {
                let s = &mut stamps[u.index()];
                duplicated |= *s == stamp;
                *s = stamp;
            }
            if duplicated {
                let stamp2 = stamp | 0x8000_0000;
                dups.clear();
                for &(u, _, _) in &row {
                    let s = &mut stamps[u.index()];
                    if *s == stamp {
                        *s = 0;
                    } else {
                        *s = stamp2;
                    }
                }
                // Stamped `stamp2`: seen twice or more.
                let (keep, many): (Vec<_>, Vec<_>) = row
                    .iter()
                    .partition(|&&(u, _, _)| stamps[u.index()] != stamp2);
                dups.extend(many);
                // By magnitude, so a switched block merges its duplicates as its seed does.
                dups.sort_unstable_by(|a, b| {
                    (a.0.cmp(&b.0))
                        .then_with(|| sign.magnitude(a.2).total_cmp(&sign.magnitude(b.2)))
                        .then_with(|| a.1.get().cmp(&b.1.get()))
                        .then_with(|| a.2.total_cmp(&b.2))
                });
                row = keep;
                row.extend_from_slice(dups);
            }
            let seed = ctx.base ^ (v as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let (d, shares) = sampler.eliminate(&mut rng, row.iter().copied(), fill, sign);
            let shares: Vec<(I, f64)> = shares.collect();
            // Fill counts at its later end before the row lets go: a neighbor's count never touches zero while this star still owes it.
            for &(a, b, copies, weight) in fill.iter() {
                let (early, late) = match ctx.pos[a.index()] < ctx.pos[b.index()] {
                    true => (a, b),
                    false => (b, a),
                };
                ctx.dep[late.index()].fetch_add(1, Relaxed);
                ctx.lists[early.index()].push((late, copies, weight));
            }
            drop(guard);
            *ctx.columns[v].lock().expect("unpoisoned") = Some((d, shares));
            for &(u, _, _) in &row {
                let u = u.index();
                if ctx.dep[u].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1
                    && u != ctx.left
                {
                    scope.spawn(move |scope| run(scope, ctx, sign, u));
                }
            }
        }
        let ctx = Ctx {
            pos: &pos,
            dep: &dep,
            lists: &lists,
            columns: &columns,
            scratch: &scratch,
            left,
            base,
            threads,
        };
        let ready: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&v| dep[v].load(Relaxed) == 0)
            .collect();
        rayon::scope(|scope| {
            for &v in &ready {
                let ctx = &ctx;
                scope.spawn(move |scope| run(scope, ctx, sign, v));
            }
        });
        let pivot_s = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        for &v in &order {
            let (d, shares) = columns[v]
                .lock()
                .expect("unpoisoned")
                .take()
                .expect("every vertex pivots");
            steps.push(v, (d, shares.into_iter()), slots);
        }
        if probe::traced() {
            eprintln!(
                "probe547 fixed-par order={by:?} pivots={} ready0={} load_s={load_s:.4} pivot_s={pivot_s:.4} push_s={:.4}",
                order.len(),
                ready.len(),
                t2.elapsed().as_secs_f64()
            );
        }
        left
    }

    /// Probe #547: [`pivot_rounds`](Self::pivot_rounds) with the graph's update in parallel too: a [`rounds::RoundGraph`] while the rounds last.
    fn pivot_par<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        steps: &mut ApproximateCholesky<T, I>,
        slots: usize,
        sign: S,
        mut pivots: usize,
        probe: probe::Rounds,
    ) -> usize {
        use rand::{Rng, SeedableRng};
        use rayon::prelude::*;
        use std::sync::Mutex;
        use std::time::Instant;
        if pivots < probe.min_remaining {
            return pivots;
        }
        let base = draws.next_u64();
        let threads = rayon::current_num_threads().max(1);
        let split = self.copies;
        let scratch: Vec<Mutex<(CliqueTreeSampler<T, I, C>, Fill<T, I, C>, Vec<(I, C, T)>)>> = (0
            ..threads)
            .map(|_| Mutex::new((CliqueTreeSampler::new(split), Fill::new(), Vec::new())))
            .collect();
        let t_load = Instant::now();
        let mut graph = rounds::RoundGraph::of(&self.graph, split, threads);
        self.graph = EliminationGraph::new();
        let load_s = t_load.elapsed().as_secs_f64();
        let n = graph_n(&graph, &self.order);
        let mut blocked = vec![false; n];
        let (mut window, mut picked) = (Vec::new(), Vec::new());
        let (mut rounds, mut taken, mut moves) = (0u32, 0usize, 0usize);
        let mut t = [0.0f64; 6];
        loop {
            if pivots < probe.min_remaining {
                break;
            }
            let Some(min) = self.order.min_key() else {
                break;
            };
            let t0 = Instant::now();
            let cap =
                ((f64::from(min) * probe.tol).ceil() as u64).min(u64::from(u32::MAX - 1)) as u32;
            self.order.window(probe.window, cap, &mut window);
            picked.clear();
            for &v in &window {
                if blocked[v] {
                    continue;
                }
                picked.push(v);
                blocked[v] = true;
                for u in graph.raw_neighbors(v) {
                    blocked[u] = true;
                }
            }
            for &v in &picked {
                blocked[v] = false;
                for u in graph.raw_neighbors(v) {
                    blocked[u] = false;
                }
            }
            picked.truncate(pivots);
            t[0] += t0.elapsed().as_secs_f64();
            if picked.len() < probe.min_round {
                break;
            }
            let t1 = Instant::now();
            let g = &graph;
            let sorted = probe.sorted;
            let stars: Vec<(probe::Star<T, I, C>, rounds::Buckets<T, I, C>)> = picked
                .par_iter()
                .with_min_len(probe.grain)
                .map(|&v| {
                    let at = rayon::current_thread_index().unwrap_or(0) % threads;
                    let mut guard = scratch[at].lock().expect("unpoisoned");
                    let (sampler, fill, row) = &mut *guard;
                    fill.clear();
                    g.row(v, row, sorted);
                    let seed = base ^ (v as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                    let entries = row.len() as u32;
                    let (d, shares) = sampler.eliminate(&mut rng, row.iter().copied(), fill, sign);
                    let shares = shares.collect();
                    let mut buckets = Vec::new();
                    g.bucket(row, fill, &mut buckets);
                    let star = probe::Star {
                        v,
                        d,
                        shares,
                        fill: Vec::new(),
                        dropped: Vec::new(),
                        entries,
                    };
                    (star, buckets)
                })
                .collect();
            t[1] += t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let updates: Vec<&rounds::Buckets<T, I, C>> = stars.iter().map(|(_, b)| b).collect();
            let mut touched = graph.count(rounds, &updates);
            touched.par_sort_unstable();
            for (star, _) in &stars {
                self.order.remove(star.v);
            }
            t[2] += t2.elapsed().as_secs_f64();
            let t3 = Instant::now();
            moves += graph.reserve(&picked, &touched);
            graph.scatter(&updates);
            t[3] += t3.elapsed().as_secs_f64();
            let t4 = Instant::now();
            for &u in &touched {
                self.order.set_degree(u, graph.degree(u));
            }
            t[4] += t4.elapsed().as_secs_f64();
            let t5 = Instant::now();
            for (star, _) in &stars {
                steps.push(star.v, (star.d, star.shares.iter().copied()), slots);
            }
            t[5] += t5.elapsed().as_secs_f64();
            pivots -= picked.len();
            rounds += 1;
            taken += picked.len();
        }
        let peak_slab = graph.peak_slab;
        let t_back = Instant::now();
        graph.into_graph(&mut self.graph, split);
        let back_s = t_back.elapsed().as_secs_f64();
        if probe.trace {
            eprintln!(
                "probe547 par rounds={rounds} taken={taken} left={pivots} moves={moves} peak_slab={peak_slab} load_s={load_s:.4} select_s={:.4} sample_s={:.4} count_s={:.4} graph_s={:.4} rekey_s={:.4} push_s={:.4} back_s={back_s:.4}",
                t[0], t[1], t[2], t[3], t[4], t[5]
            );
        }
        pivots
    }

    /// Probe #547: rounds of an independent set from the lowest-degree window, their stars sampled in parallel with draws keyed by vertex, then applied to the graph in window order; returns the pivots left for [`pivot_all`](Self::pivot_all).
    fn pivot_rounds<S: Sign<T, I>>(
        &mut self,
        draws: &mut Xoshiro256PlusPlus,
        steps: &mut ApproximateCholesky<T, I>,
        slots: usize,
        sign: S,
        mut pivots: usize,
        probe: probe::Rounds,
    ) -> usize {
        use rand::{Rng, SeedableRng};
        use rayon::prelude::*;
        use std::sync::Mutex;
        let base = draws.next_u64();
        let threads = rayon::current_num_threads().max(1);
        let split = self.copies;
        let scratch: Vec<Mutex<(CliqueTreeSampler<T, I, C>, Fill<T, I, C>)>> = (0..threads)
            .map(|_| Mutex::new((CliqueTreeSampler::new(split), Fill::new())))
            .collect();
        let (mut window, mut picked) = (Vec::new(), Vec::new());
        let mut blocked = vec![false; self.graph.n()];
        let mut landings = Landings::default();
        let (mut rounds, mut taken) = (0usize, 0usize);
        let (mut t_select, mut t_sample, mut t_apply) = (0.0, 0.0, 0.0);
        loop {
            if pivots < probe.min_remaining {
                break;
            }
            let Some(min) = self.order.min_key() else {
                break;
            };
            let t0 = std::time::Instant::now();
            let cap =
                ((f64::from(min) * probe.tol).ceil() as u64).min(u64::from(u32::MAX - 1)) as u32;
            self.order.window(probe.window, cap, &mut window);
            picked.clear();
            for &v in &window {
                if blocked[v] {
                    continue;
                }
                picked.push(v);
                blocked[v] = true;
                for (u, _, _) in self.graph.neighbors(v) {
                    blocked[u.index()] = true;
                }
            }
            for &v in &picked {
                blocked[v] = false;
                for (u, _, _) in self.graph.neighbors(v) {
                    blocked[u.index()] = false;
                }
            }
            t_select += t0.elapsed().as_secs_f64();
            if picked.len() < probe.min_round {
                break;
            }
            let t1 = std::time::Instant::now();
            let graph = &self.graph;
            let stars: Vec<probe::Star<T, I, C>> = picked
                .par_iter()
                .with_min_len(probe.grain)
                .map(|&v| {
                    let at = rayon::current_thread_index().unwrap_or(0) % threads;
                    let mut guard = scratch[at].lock().expect("unpoisoned");
                    let (sampler, fill) = &mut *guard;
                    fill.clear();
                    let seed = base ^ (v as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
                    let row = graph.neighbors(v);
                    let entries = row.len() as u32;
                    let (d, shares) = sampler.eliminate(&mut rng, row, fill, sign);
                    let shares = shares.collect();
                    probe::Star {
                        v,
                        d,
                        shares,
                        fill: fill.clone(),
                        dropped: sampler.dropped().collect(),
                        entries,
                    }
                })
                .collect();
            t_sample += t1.elapsed().as_secs_f64();
            let t2 = std::time::Instant::now();
            let Self { graph, order, .. } = self;
            for star in stars {
                order.remove(star.v);
                steps.push(star.v, (star.d, star.shares.iter().copied()), slots);
                graph.eliminate_vertex(star.v);
                pivots -= 1;
                let mut search = landings.search(star.entries, star.shares.len(), pivots);
                for &edge in &star.fill {
                    graph.push_fill(edge, &mut search, split, sign);
                }
                landings.add(&search);
                order.update(graph, star.shares.iter().map(|s| s.0));
                order.update(graph, star.dropped.iter().copied());
            }
            t_apply += t2.elapsed().as_secs_f64();
            rounds += 1;
            taken += picked.len();
        }
        if probe.trace {
            eprintln!(
                "probe547 rounds={rounds} taken={taken} left={pivots} select_s={t_select:.4} sample_s={t_sample:.4} apply_s={t_apply:.4}"
            );
        }
        pivots
    }

    /// Pivots `first`'s vertices by row length, then ground edge, then index, each star its row of `m`, their fill staged with `m`'s other edges and merged as it grows; loads the graph with the merged pairs.
    fn pivot_first<S: Sign<T, I>>(
        &mut self,
        (m, room): (Sdd<T, I>, Vec<u32>),
        first: &LocalMinima,
        sign: S,
        draws: &mut Xoshiro256PlusPlus,
        slots: usize,
    ) -> ApproximateCholesky<T, I> {
        let (n, split) = (room.len(), self.copies);
        let row = |v: usize| room[v] as usize - 1;
        // By row length and its ground edge, which the column drops, as minimum degree would take them: in index order the solve's column kinds alternate and mispredict, apply ×1.75–2.15 on panels.
        let mut order: Vec<I> = (0..n)
            .filter(|&v| first.gone(v))
            .map(I::from_index)
            .collect();
        order.sort_by_key(|v| (row(v.index()), m.grounds(v.index())));
        // Row `v` is written from `at[v]`, which then ends it; the rows lie in pivot order, each length's from its first pivot on.
        let (mut at, mut entries, mut lengths) = (vec![0usize; n], 0, Vec::new());
        for (p, v) in order.iter().map(|v| v.index()).enumerate() {
            if lengths.last().is_none_or(|&(_, length)| length != row(v)) {
                lengths.push((p, row(v)));
            }
            (at[v], entries) = (entries, entries + row(v));
        }
        // Freed first, as `order` stands beside the rows in its place.
        drop(room);
        let (mut to, mut weights) = (vec![I::from_index(0); entries], vec![T::zero(); entries]);
        let mut staged = Vec::new();
        m.grounded_edges(|k, j, w| {
            let (row, other) = match (first.gone(k.index()), first.gone(j.index())) {
                (true, _) => (k, j),
                (_, true) => (j, k),
                _ => return staged.push((k, j, split, w)),
            };
            let at = &mut at[row.index()];
            (to[*at], weights[*at]) = (other, w);
            *at += 1;
        });
        drop((m, at));
        // The rows become the steps: each column is written over its own row, which it never outgrows.
        let mut steps = ApproximateCholesky {
            neighbors: to,
            coefficients: weights,
            ..ApproximateCholesky::with_capacity(n, 0)
        };
        let (mut written, mut merged) = (0, staged.len());
        let Self { clique, fill, .. } = self;
        let (mut begin, mut run) = (0, 0);
        for (p, v) in order.iter().map(|v| v.index()).enumerate() {
            if lengths.get(run + 1).is_some_and(|&(first, _)| first == p) {
                run += 1;
            }
            let end = begin + lengths[run].1;
            let row = (begin..end).map(|k| (steps.neighbors[k], split, steps.coefficients[k]));
            begin = end;
            fill.clear();
            let d = clique.pivot(draws, row, fill, sign);
            steps.write(v, (d, clique.shares(d)), slots, |steps, neighbor, share| {
                (steps.neighbors[written], steps.coefficients[written]) = (neighbor, share);
                written += 1;
            });
            // Later minima still read the rows past it: `refill` never returns more entries than the row it reads.
            debug_assert!(written <= end, "column {v} outgrows its row");
            staged.extend_from_slice(fill);
            // So past 2^16 pairs the staging stays within twice its merged size.
            if staged.len() >= (2 * merged).max(1 << 16) {
                merge_pairs(&mut staged, first, split, sign);
                merged = staged.len();
            }
        }
        steps.neighbors.truncate(written);
        steps.coefficients.truncate(written);
        drop((order, lengths));
        merge_pairs(&mut staged, first, split, sign);
        for pair in &mut staged {
            (pair.0, pair.1) = (
                I::from_index(first.id(pair.0)),
                I::from_index(first.id(pair.1)),
            );
        }
        self.graph.load_merged(&staged, first.left, split);
        steps
    }
}

/// Probe #547: the graph's vertex count, as the order holds it.
fn graph_n<T, I: Index, C>(_: &rounds::RoundGraph<T, I, C>, order: &MinDegreeOrder<I>) -> usize {
    order.n()
}

/// Probe #547: the rounds' knobs, read once from the environment.
mod probe {
    use std::sync::OnceLock;

    use super::graph::EliminationGraph;
    use super::ordering::MinDegreeOrder;
    use crate::factor::clique_tree::Copies;
    use crate::factor::sign::Sign;
    use crate::{widen, Index, Real};

    #[derive(Clone, Copy, Debug)]
    pub(super) struct Rounds {
        pub(super) window: usize,
        pub(super) tol: f64,
        pub(super) min_round: usize,
        pub(super) min_remaining: usize,
        pub(super) grain: usize,
        pub(super) trace: bool,
        pub(super) parallel: bool,
        pub(super) sorted: bool,
    }

    pub(super) struct Star<T, I, C> {
        pub(super) v: usize,
        pub(super) d: f64,
        pub(super) shares: Vec<(I, f64)>,
        pub(super) fill: Vec<(I, I, C, T)>,
        pub(super) dropped: Vec<I>,
        pub(super) entries: u32,
    }

    fn var<V: std::str::FromStr>(name: &str, default: V) -> V {
        std::env::var(name)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default)
    }

    #[derive(Clone, Copy, Debug)]
    pub(super) enum Order {
        Degree,
        Random,
    }

    pub(super) fn fixed_order() -> Option<Order> {
        match std::env::var("PROBE_ELIM").as_deref() {
            Ok("fixed-degree" | "fixed-degree-par") => Some(Order::Degree),
            Ok("fixed-random" | "fixed-random-par") => Some(Order::Random),
            _ => None,
        }
    }

    pub(super) fn fixed_parallel() -> bool {
        std::env::var("PROBE_ELIM").is_ok_and(|m| m.ends_with("-par"))
    }

    pub(super) fn dd_sets() -> bool {
        std::env::var("PROBE_DD").is_ok()
    }

    /// Near-independent (α-DD) sets on the graph left: each member's weight into the set at most `1/α` of its weighted degree.
    pub(super) fn dd_stats<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
        graph: &EliminationGraph<T, I, C>,
        order: &MinDegreeOrder<I>,
        sign: S,
        left: usize,
    ) {
        let n = graph.n();
        let alive: Vec<usize> = (0..n).filter(|&v| order.queued(v)).collect();
        let weight = |w: T| widen(sign.magnitude(w));
        let degree: Vec<f64> = (0..n)
            .map(|v| graph.neighbors(v).map(|(_, _, w)| weight(w)).sum())
            .collect();
        let edges: usize = alive.iter().map(|&v| graph.neighbors(v).len()).sum();
        let hash = |v: usize, salt: u64| {
            let mut z = (v as u64 ^ salt).wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) as f64 / u64::MAX as f64
        };
        let mut line = format!(
            "probe547 dd left={left} alive={} mean_deg={:.1}",
            alive.len(),
            edges as f64 / alive.len().max(1) as f64
        );
        let mut member = vec![false; n];
        for alpha in [4.0, 8.0] {
            // Random: sample at `p`, keep members within the bound against the sample.
            for p in [0.05, 0.1, 0.2] {
                for &v in &alive {
                    member[v] = hash(v, 1) < p;
                }
                let kept = (alive.iter())
                    .filter(|&&v| member[v])
                    .filter(|&&v| {
                        let inside: f64 = (graph.neighbors(v))
                            .filter(|(u, _, _)| member[u.index()])
                            .map(|(_, _, w)| weight(w))
                            .sum();
                        inside * alpha <= degree[v]
                    })
                    .count();
                line += &format!(" a{alpha}_p{p}={:.4}", kept as f64 / alive.len() as f64);
                member.iter_mut().for_each(|m| *m = false);
            }
            // Greedy, lowest degree first: admit `v` only if it and each member beside it stay within the bound.
            let mut by: Vec<usize> = alive.clone();
            by.sort_by(|&a, &b| degree[a].total_cmp(&degree[b]).then(a.cmp(&b)));
            let mut into = vec![0.0f64; n];
            let mut taken = 0usize;
            for &v in &by {
                if into[v] * alpha > degree[v] {
                    continue;
                }
                let fits = (graph.neighbors(v))
                    .filter(|(u, _, _)| member[u.index()])
                    .all(|(u, _, w)| (into[u.index()] + weight(w)) * alpha <= degree[u.index()]);
                if !fits {
                    continue;
                }
                member[v] = true;
                taken += 1;
                for (u, _, w) in graph.neighbors(v) {
                    into[u.index()] += weight(w);
                }
            }
            line += &format!(" a{alpha}_greedy={:.4}", taken as f64 / alive.len() as f64);
            member.iter_mut().for_each(|m| *m = false);
        }
        eprintln!("{line}");
    }

    pub(super) fn stop_at() -> Option<f64> {
        std::env::var("PROBE_STOP")
            .ok()
            .and_then(|s| s.parse().ok())
    }

    pub(super) fn tail_cond_on() -> bool {
        std::env::var("PROBE_TAILCOND").is_ok()
    }

    /// The graph left as a Laplacian: Jacobi-PCG iterations to each tolerance on a fixed right-hand side orthogonal to the constants, and λmax of `D⁻¹L` by power iteration.
    pub(super) fn tail_cond<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
        graph: &EliminationGraph<T, I, C>,
        sign: S,
        left: usize,
        pivots: usize,
        at_s: f64,
        entries: usize,
    ) {
        let n = graph.n();
        let verts: Vec<usize> = (0..n).filter(|&v| graph.neighbors(v).len() > 0).collect();
        let mut id = vec![usize::MAX; n];
        for (k, &v) in verts.iter().enumerate() {
            id[v] = k;
        }
        let k = verts.len();
        let mut start = vec![0usize; k + 1];
        let (mut to, mut w) = (Vec::new(), Vec::new());
        let mut d = vec![0.0f64; k];
        for (r, &v) in verts.iter().enumerate() {
            for (u, _, x) in graph.neighbors(v) {
                let x = widen(sign.magnitude(x));
                to.push(id[u.index()]);
                w.push(x);
                d[r] += x;
            }
            start[r + 1] = to.len();
        }
        let lap = |x: &[f64], y: &mut [f64]| {
            for r in 0..k {
                let mut s = d[r] * x[r];
                for e in start[r]..start[r + 1] {
                    s -= w[e] * x[to[e]];
                }
                y[r] = s;
            }
        };
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        // λmax of D⁻¹L by power iteration.
        let mut x: Vec<f64> = (0..k)
            .map(|i| ((i * 2_654_435_761) % 1000) as f64 / 1000.0 - 0.5)
            .collect();
        let mut y = vec![0.0; k];
        let mut lmax = 0.0;
        for _ in 0..50 {
            lap(&x, &mut y);
            for r in 0..k {
                y[r] /= d[r];
            }
            let norm = dot(&y, &y).sqrt();
            lmax = norm / dot(&x, &x).sqrt();
            for r in 0..k {
                x[r] = y[r] / norm;
            }
        }
        // Jacobi-PCG on L x = b, b ⟂ 1.
        let mut b: Vec<f64> = (0..k)
            .map(|i| (((i + 7) * 40_503) % 997) as f64 / 997.0)
            .collect();
        let mean = b.iter().sum::<f64>() / k as f64;
        b.iter_mut().for_each(|v| *v -= mean);
        let (mut xs, mut r) = (vec![0.0; k], b.clone());
        let mut z: Vec<f64> = (0..k).map(|i| r[i] / d[i]).collect();
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let b0 = dot(&b, &b).sqrt();
        let tols = [1e-1, 1e-2, 1e-4, 1e-8];
        let mut hit = [0usize; 4];
        let mut ap = vec![0.0; k];
        for it in 1..=2000 {
            lap(&p, &mut ap);
            let alpha = rz / dot(&p, &ap);
            for i in 0..k {
                xs[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let rel = dot(&r, &r).sqrt() / b0;
            for (t, h) in tols.iter().zip(hit.iter_mut()) {
                if *h == 0 && rel <= *t {
                    *h = it;
                }
            }
            if rel <= 1e-8 {
                break;
            }
            for i in 0..k {
                z[i] = r[i] / d[i];
            }
            let rz2 = dot(&r, &z);
            let beta = rz2 / rz;
            rz = rz2;
            for i in 0..k {
                p[i] = z[i] + beta * p[i];
            }
        }
        let degs: Vec<usize> = (0..k).map(|r| start[r + 1] - start[r]).collect();
        let (dmin, dmax) = (
            degs.iter().min().copied().unwrap_or(0),
            degs.iter().max().copied().unwrap_or(0),
        );
        eprintln!(
            "probe547 tailcond left={left} frac={:.3} verts={k} ends={} mean_deg={:.1} deg_min={dmin} deg_max={dmax} lmax_DinvL={lmax:.3} pcg_1e-1={} pcg_1e-2={} pcg_1e-4={} pcg_1e-8={} elapsed_s={at_s:.4} entries_so_far={entries}",
            left as f64 / pivots as f64,
            to.len(),
            to.len() as f64 / k.max(1) as f64,
            hit[0], hit[1], hit[2], hit[3]
        );
    }

    pub(super) fn traced() -> bool {
        static TRACE: OnceLock<bool> = OnceLock::new();
        *TRACE.get_or_init(|| std::env::var("PROBE_TRACE").is_ok())
    }

    pub(super) fn rounds() -> Option<Rounds> {
        static ROUNDS: OnceLock<Option<Rounds>> = OnceLock::new();
        *ROUNDS.get_or_init(|| {
            let mode = std::env::var("PROBE_ELIM").unwrap_or_default();
            (mode == "rounds" || mode == "par").then(|| Rounds {
                parallel: mode == "par",
                sorted: var("PROBE_SORTED", 0) == 1,
                window: var("PROBE_WINDOW", 1024),
                tol: var("PROBE_TOL", 1.5),
                min_round: var("PROBE_MIN_ROUND", 16),
                min_remaining: var("PROBE_MIN_REMAINING", 2048),
                grain: var("PROBE_GRAIN", 8),
                trace: std::env::var("PROBE_TRACE").is_ok(),
            })
        })
    }
}

/// Above it, the local minima may pivot first; a smaller block has too few to pay the staging.
const PHASED_FROM: usize = 1024;

/// The vertices that pivot first, each `(degree, id)` below every neighbor's but the never-pivoted one's: an independent set (Liu's multiple minimum degree), so each star is its input row.
struct LocalMinima {
    /// Each other vertex's id among those minimum degree eliminates, [`u32::MAX`] for one pivoted first.
    ids: Vec<u32>,
    /// The vertices minimum degree eliminates, the never-pivoted one counted.
    left: usize,
}

impl LocalMinima {
    /// The set, if its edges are a quarter of all and the vertices fit `u32`; each edge between slots marks its larger end unless its smaller is `never`; edges to the ground are not walked.
    fn of<T: Real, I: Index>(m: &Sdd<T, I>, room: &[u32], never: Option<usize>) -> Option<Self> {
        u32::try_from(room.len()).ok()?;
        let key = |v: usize| (u64::from(room[v]) << 32) | v as u64;
        let candidate = |v: usize| Some(v) != never && room[v] > 1;
        let edges = |v: usize| u64::from(room[v] - 1);
        let total: u64 = (0..room.len()).map(edges).sum();
        // The unmarked candidates' edges: what the set may still cover.
        let mut open: u64 = (0..room.len()).filter(|&v| candidate(v)).map(edges).sum();
        let mut above = vec![false; room.len()];
        for i in coarse_first(m.n()) {
            for j in m.neighbors_past(i) {
                let (lo, hi) = if key(i) < key(j) { (i, j) } else { (j, i) };
                if Some(lo) != never && !above[hi] {
                    above[hi] = true;
                    if candidate(hi) {
                        open -= edges(hi);
                    }
                }
            }
            // Below a quarter, grids would pay the staging for few pivots; a sparse sweep rejects one after a fifth to a third of its rows.
            if 4 * open < total {
                return None;
            }
        }
        let first = |v: usize| candidate(v) && !above[v];
        let mut left = 0;
        let ids = (0..room.len())
            .map(|v| match first(v) {
                true => u32::MAX,
                false => {
                    left += 1;
                    left as u32 - 1
                }
            })
            .collect();
        Some(Self { ids, left })
    }

    fn gone(&self, v: usize) -> bool {
        self.ids[v] == u32::MAX
    }

    fn id<I: Index>(&self, v: I) -> usize {
        self.ids[v.index()] as usize
    }
}

/// `0..n` by strides 64, 32, …, 1, each once: marks don't depend on the order, and a sparse sweep first marks most of a near-regular graph early.
fn coarse_first(n: usize) -> impl Iterator<Item = usize> {
    let rest = (0..6)
        .rev()
        .flat_map(move |s| ((1 << s)..n).step_by(2 << s));
    (0..n).step_by(64).chain(rest)
}

/// Each pair once, its duplicates absorbed into it as the star absorbs them; what a merge cancels grounds both its ends, absorbed into their ground pairs, and a pair cancelled to zero leaves.
fn merge_pairs<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
    pairs: &mut Vec<Pair<T, I, C>>,
    first: &LocalMinima,
    split: C,
    sign: S,
) {
    let grounded = merge_once(pairs, first, split, sign);
    if !grounded.is_empty() {
        ground_into(pairs, &grounded, first, split, sign);
    }
}

/// The ground edges a merge owes absorbed into the merged `pairs` as merging them all again would: each into its end's ground pair in the order owed, or where an end has none, into a new pair closing its bucket. Every edge to the ground weighs above zero, a surplus or a magnitude, so nothing cancels.
fn ground_into<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
    pairs: &mut Vec<Pair<T, I, C>>,
    grounded: &[Pair<T, I, C>],
    first: &LocalMinima,
    split: C,
    sign: S,
) {
    let (ground, before) = (grounded[0].1, pairs.len());
    let mut host = vec![usize::MAX; first.left];
    for (at, pair) in pairs.iter().enumerate().filter(|(_, p)| p.1 == ground) {
        host[first.id(pair.0)] = at;
    }
    for &edge in grounded {
        match host[first.id(edge.0)] {
            usize::MAX => {
                host[first.id(edge.0)] = pairs.len();
                pairs.push(edge);
            }
            at => {
                let held = &mut pairs[at];
                let cancelled = absorb(sign, split, (&mut held.2, &mut held.3), (edge.2, edge.3));
                // A second merge would ground what this cancels and drop a pair it zeroes.
                debug_assert!(cancelled == T::zero() && held.3 > T::zero());
            }
        }
    }
    // A merge leaves `pairs` in their `lo` buckets in id order, so a stable sort closes each bucket with its new pair.
    if pairs.len() > before {
        pairs.sort_by_key(|pair| first.id(pair.0));
    }
}

/// One merge, bucketed by `lo`'s id, then scattered on `hi`'s; returns the ground edges its cancellations owe.
fn merge_once<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
    pairs: &mut Vec<Pair<T, I, C>>,
    first: &LocalMinima,
    split: C,
    sign: S,
) -> Vec<Pair<T, I, C>> {
    let left = first.left;
    // Bucket `l` is written from `end[l]`, which then ends it.
    let mut end = vec![0usize; left + 1];
    for pair in pairs.iter() {
        end[first.id(pair.0) + 1] += 1;
    }
    for l in 0..left {
        end[l + 1] += end[l];
    }
    let mut bucketed = pairs.clone();
    for &pair in pairs.iter() {
        let l = first.id(pair.0);
        bucketed[end[l]] = pair;
        end[l] += 1;
    }
    // One past each `hi`'s pair in the output; at most `from`, it is an earlier bucket's.
    let (mut seen, mut out, mut begin, mut grounded) = (vec![0usize; left], 0, 0, Vec::new());
    for &stop in &end[..left] {
        let from = out;
        for &pair in &bucketed[std::mem::replace(&mut begin, stop)..stop] {
            let hi = first.id(pair.1);
            if seen[hi] <= from {
                seen[hi] = out + 1;
                pairs[out] = pair;
                out += 1;
                continue;
            }
            let held = &mut pairs[seen[hi] - 1];
            let cancelled = absorb(sign, split, (&mut held.2, &mut held.3), (pair.2, pair.3));
            if let Some(ground) = sign.ground().filter(|_| cancelled != T::zero()) {
                grounded.extend([pair.0, pair.1].map(|end| (end, ground, split, cancelled)));
            }
        }
    }
    pairs.truncate(out);
    pairs.retain(|pair| pair.3 != T::zero());
    grounded
}

/// A step's neighbors follow the previous step's, so the solve's running `usize` offset finds them at any size.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug)]
struct StepHeader<T, I> {
    vertex: I,
    /// Below `n`, so `I` always holds it and a `u32` header stays 16 bytes.
    len: I,
    inverse_degree: T,
}

/// `LDLᵀ` with sampled columns, appended in pivot order: a serial recurrence, so shares are composed against the original pivot.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub(super) struct ApproximateCholesky<T, I> {
    headers: Vec<StepHeader<T, I>>,
    neighbors: Vec<I>,
    coefficients: Vec<T>,
}

impl<T: Real, I: Index> ApproximateCholesky<T, I> {
    /// Growing to `entries` by doubling measured +1.5-2.5% on grids.
    fn with_capacity(n: usize, entries: usize) -> Self {
        Self {
            headers: Vec::with_capacity(n),
            neighbors: Vec::with_capacity(entries),
            coefficients: Vec::with_capacity(entries),
        }
    }

    /// Probe #547: the forward substitution's dependency depth, and its critical path in entries against all entries.
    fn depth_trace(&self, n: usize) {
        let (mut level, mut path) = (vec![0u32; n + 1], vec![0u64; n + 1]);
        let mut end = 0;
        for header in &self.headers {
            let v = header.vertex.index();
            let len = header.len.index();
            let (lv, pv) = (level[v], path[v] + len as u64 + 1);
            for &j in &self.neighbors[end..end + len] {
                let j = j.index();
                level[j] = level[j].max(lv + 1);
                path[j] = path[j].max(pv);
            }
            end += len;
        }
        let depth = level.iter().max().copied().unwrap_or(0) + 1;
        let critical = path.iter().max().copied().unwrap_or(0);
        let work = (self.neighbors.len() + self.headers.len()) as u64;
        // Levels' widths: how many columns per level, as a histogram summary.
        let mut width = vec![0u32; depth as usize];
        for header in &self.headers {
            width[level[header.vertex.index()] as usize] += 1;
        }
        let narrow = width.iter().filter(|&&w| w < 4).count();
        eprintln!(
            "probe547 depth n={n} columns={} entries={} levels={depth} levels_under_4_wide={narrow} critical_entries={critical} work/critical={:.1}",
            self.headers.len(),
            self.neighbors.len(),
            work as f64 / critical.max(1) as f64
        );
    }

    /// Where the steps end: their headers, and their entries.
    fn ends(&self) -> (usize, usize) {
        (self.headers.len(), self.neighbors.len())
    }

    /// The steps past `from` renumbered by `vertex`, pivots and neighbors.
    fn renumber(&mut self, (headers, entries): (usize, usize), vertex: impl Fn(I) -> I) {
        for header in &mut self.headers[headers..] {
            header.vertex = vertex(header.vertex);
        }
        for neighbor in &mut self.neighbors[entries..] {
            *neighbor = vertex(*neighbor);
        }
    }

    /// The column's step, its entries appended.
    fn push(&mut self, vertex: usize, column: (f64, impl Iterator<Item = (I, f64)>), slots: usize) {
        self.write(vertex, column, slots, |steps, neighbor, share| {
            steps.neighbors.push(neighbor);
            steps.coefficients.push(share);
        });
    }

    /// The column's step, each entry stored by `put`: each share `w/d` and `D⁻¹` rounded once from `f64`, so no share is derived from the others and none cancels (#275, #302); only `M`'s `slots` take one, not the ground past them.
    fn write(
        &mut self,
        vertex: usize,
        (d, shares): (f64, impl Iterator<Item = (I, f64)>),
        slots: usize,
        mut put: impl FnMut(&mut Self, I, T),
    ) {
        let mut len = 0;
        for (neighbor, share) in shares.filter(|&(j, _)| j.index() < slots) {
            put(self, neighbor, narrow(share));
            len += 1;
        }
        // Finite, as fill and `S` never weigh below `MIN_POSITIVE`.
        self.headers.push(StepHeader {
            vertex: I::from_index(vertex),
            len: I::from_index(len),
            inverse_degree: narrow(1.0 / d),
        });
    }

    /// Forward, zero a floating factor's `pinned` slot, backward; the gather dispatches `[]`, `[_]`, lanes by row length.
    pub(super) fn substitute<V: Batch<T>>(&self, y: &mut [V], pinned: Option<usize>) {
        let Self {
            headers,
            neighbors,
            coefficients,
        } = self;
        let mut end = 0;
        for header in headers {
            let span = end..end + header.len.index();
            end = span.end;
            let pivot = y[header.vertex.index()];
            match coefficients[span.clone()] {
                // A lone neighbor takes the whole pivot unless the ground shared it; a multiply on this serial chain cost paths +24%.
                [c] if c == T::one() => {
                    let j = neighbors[span.start].index();
                    y[j] = y[j].add(pivot);
                }
                _ => {
                    for (&j, &c) in neighbors[span.clone()].iter().zip(&coefficients[span]) {
                        y[j.index()] = y[j.index()].add(pivot.mul(c));
                    }
                }
            }
            y[header.vertex.index()] = pivot.mul(header.inverse_degree);
        }
        if let Some(pinned) = pinned {
            y[pinned] = V::zero();
        }
        for header in headers.iter().rev() {
            let span = end - header.len.index()..end;
            end = span.start;
            let v = header.vertex.index();
            match coefficients[span.clone()] {
                [] => {}
                [c] if c == T::one() => y[v] = y[v].add(y[neighbors[span.start].index()]),
                [c] => y[v] = y[v].add(y[neighbors[span.start].index()].mul(c)),
                _ => {
                    let mut lanes = [V::zero(); SPLIT];
                    lanes[0] = y[v];
                    let mut js = neighbors[span.clone()].chunks_exact(SPLIT);
                    let mut cs = coefficients[span].chunks_exact(SPLIT);
                    for (js, cs) in js.by_ref().zip(cs.by_ref()) {
                        for lane in 0..SPLIT {
                            lanes[lane] = lanes[lane].add(y[js[lane].index()].mul(cs[lane]));
                        }
                    }
                    let mut total = lanes.iter().fold(V::zero(), |sum, &lane| sum.add(lane));
                    for (&j, &c) in js.remainder().iter().zip(cs.remainder()) {
                        total = total.add(y[j.index()].mul(c));
                    }
                    y[v] = total;
                }
            }
        }
    }
}

/// The split reassociates the row's sum, so this is part of a factor's solve output.
const SPLIT: usize = 4;

#[cfg(feature = "serde")]
impl<T: Real, I: Index> ApproximateCholesky<T, I> {
    /// Each slot but `pin` pivots once, giving only to slots not yet pivoted, shares `S` admits of at most its whole.
    pub(super) fn fits<S: Sign<T, I>>(&self, slots: usize, pin: Option<usize>) -> bool {
        let Self {
            headers,
            neighbors,
            coefficients,
        } = self;
        if headers.len() + usize::from(pin.is_some()) != slots
            || neighbors.len() != coefficients.len()
        {
            return false;
        }
        let mut pivoted = vec![false; slots];
        let mut end = 0usize;
        for header in headers {
            let (v, start) = (header.vertex.index(), end);
            end = end.saturating_add(header.len.index());
            if Some(v) == pin
                || v >= slots
                || std::mem::replace(&mut pivoted[v], true)
                || end > neighbors.len()
            {
                return false;
            }
            let later = neighbors[start..end]
                .iter()
                .all(|&j| j.index() < slots && !pivoted[j.index()]);
            let shares = &coefficients[start..end];
            let pivot = header.inverse_degree.is_finite() && header.inverse_degree > T::zero();
            let admitted = shares.iter().all(|&c| S::admits(c));
            if !later || !pivot || !admitted || !within_one(shares.iter().copied()) {
                return false;
            }
        }
        end == neighbors.len()
    }
}

#[cfg(test)]
mod tests {
    use rand::{Rng, RngExt, SeedableRng};

    use super::*;
    use crate::factor::clique_tree::{Multi, Single};
    use crate::factor::config::{Config, FrustratedRoute, Sampling, SchurMode};
    use crate::factor::schur::BipartiteBlock;
    use crate::factor::sdd::Layout;
    use crate::factor::sign::{Signed, Unsigned};
    use crate::factor::{within_one, Streams};
    use crate::sgdd::{Balance, Grounding};
    use crate::storage::{Rows, UpperAdjacency};
    use crate::widen;

    /// Every vertex left, numbered by itself.
    fn none_first(n: u32) -> LocalMinima {
        LocalMinima {
            ids: (0..n).collect(),
            left: n as usize,
        }
    }

    /// Every row once, whatever `n`.
    #[test]
    fn coarse_first_visits_each_row_once() {
        for n in [0, 1, 2, 63, 64, 65, 127, 1000] {
            let mut rows: Vec<_> = coarse_first(n).collect();
            rows.sort_unstable();
            assert_eq!(rows, (0..n).collect::<Vec<_>>(), "{n}");
        }
    }

    /// `people` joined to two or three of `firms`, plus random person–person edges, so ties and neighboring minima occur, weighed in `[1/2, 2)`, signed at random under [`Layout::Signed`]; grounded at every tenth person when `grounded`.
    fn panel(people: usize, firms: usize, grounded: bool, layout: Layout) -> Sdd<f64, u32> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let n = people + firms;
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for person in 0..people {
            let spells = 2 + rng.next_u64() as usize % 2;
            pairs.extend((0..spells).map(|_| (person, people + rng.next_u64() as usize % firms)));
        }
        for _ in 0..people / 4 {
            let (a, b) = (
                rng.next_u64() as usize % people,
                rng.next_u64() as usize % people,
            );
            pairs.extend((a != b).then_some((a.min(b), a.max(b))));
        }
        pairs.sort_unstable();
        pairs.dedup();
        let (mut ptrs, mut indices) = (vec![0], Vec::new());
        for i in 0..n {
            indices.extend((pairs.iter()).filter(|p| p.0 == i).map(|p| p.1 as u32));
            ptrs.push(indices.len());
        }
        let values = (indices.iter())
            .map(|_| {
                let w = 0.5 + rng.random::<f64>() * 1.5;
                match layout == Layout::Signed && rng.random() {
                    true => w,
                    false => -w,
                }
            })
            .collect();
        let surplus = (0..n)
            .map(|v| {
                if grounded && v < people && v % 10 == 0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let adjacency = UpperAdjacency::new(Rows::new(ptrs, indices, values, n));
        Sdd::new(adjacency, Grounding::of(surplus), layout)
    }

    /// The set holds no edge, each member's `(degree, id)` below its neighbors' but `never`'s, every vertex so placed is in it, and `never` is not.
    #[test]
    fn local_minima_are_an_independent_set_without_never() {
        for grounded in [false, true] {
            let m = panel(1500, 60, grounded, Layout::Like);
            let room = EliminationGraph::<f64, u32, Single>::room(&m);
            let mut adjacent = vec![Vec::new(); m.n()];
            for i in 0..m.n() {
                for j in m.neighbors_past(i) {
                    adjacent[i].push(j);
                    adjacent[j].push(i);
                }
            }
            let key = |v: usize| (room[v], v);
            let below_all = |v: usize, but: usize| {
                room[v] > 1 && (adjacent[v].iter()).all(|&j| j == but || key(v) < key(j))
            };
            // A local minimum whose neighbor sits below all but it: as `never`, it leaves that neighbor in the set.
            let blocking = (0..m.n())
                .find(|&v| below_all(v, v) && adjacent[v].iter().any(|&j| below_all(j, v)))
                .expect("a local minimum blocking a neighbor");
            for never in [m.ground(), Some(blocking)] {
                let first = LocalMinima::of(&m, &room, never).expect("people hold most edges");
                let label = format!("grounded {grounded}, never {never:?}");
                assert!(
                    never.is_none_or(|v| v >= m.n() || !first.gone(v)),
                    "{label}"
                );
                for v in 0..m.n() {
                    let below = (adjacent[v].iter()).all(|&j| Some(j) == never || key(v) < key(j));
                    let member = Some(v) != never && room[v] > 1 && below;
                    assert_eq!(first.gone(v), member, "{label}: vertex {v}");
                    if first.gone(v) {
                        assert!(adjacent[v].iter().all(|&j| !first.gone(j)), "{label}: {v}");
                    }
                }
                let left = (0..room.len()).filter(|&v| !first.gone(v)).count();
                assert_eq!(first.left, left, "{label}");
            }
        }
    }

    /// A phased block's steps and pin, hashed bit for bit; its steps start with every local minimum once, by row length, then ground edge, then index.
    fn phased_bits<C: Copies>(
        m: Sdd<f64, u32>,
        copies: Option<Multi>,
        tail: Option<FactorTail<'_, f64>>,
    ) -> u64 {
        let room = EliminationGraph::<f64, u32, C>::room(&m);
        let never = m.ground().or(m.gauge(tail));
        let first = LocalMinima::of(&m, &room, never).expect("the phase fires");
        let gone = (0..m.n()).filter(|&v| first.gone(v)).count();
        let grounds: Vec<bool> = (0..m.n()).map(|v| m.grounds(v)).collect();
        let (mut elimination, draws) = (
            CliqueTreeElimination::new(copies),
            Xoshiro256PlusPlus::seed_from_u64(7),
        );
        let ground = m.n() as u32;
        let (steps, pinned) = match m.layout() {
            Layout::Signed => elimination.eliminate(m, Signed { ground }, draws, tail),
            _ => elimination.eliminate(m, Unsigned, draws, tail),
        };
        let keys: Vec<_> = (steps.headers[..gone].iter())
            .map(|h| h.vertex.index())
            .map(|v| (room[v], grounds[v], v))
            .collect();
        assert!(keys.iter().all(|&(_, _, v)| first.gone(v)) && keys.is_sorted_by(|a, b| a < b));
        let headers = (steps.headers.iter()).flat_map(|h| {
            [
                u64::from(h.vertex),
                u64::from(h.len),
                h.inverse_degree.to_bits(),
            ]
        });
        let words = (headers.chain(steps.neighbors.iter().map(|&j| u64::from(j))))
            .chain(steps.coefficients.iter().map(|c| c.to_bits()))
            .chain(pinned.map(|p| p as u64));
        words.fold(0xcbf2_9ce4_8422_2325, |h, w| {
            (h ^ w).wrapping_mul(0x100_0000_01b3)
        })
    }

    /// A block whose local minima pivot first keeps every bit of its factor, AC and AC2, floating, grounded, signed, and gauged where `F` spans wide, as built once its pivots searched their fill only while earlier fill landed on held pairs; pivoting by row length and ground edge (#527), the in-place columns and the renumbering past the phase (#523) had each moved or kept them before.
    #[test]
    fn a_phased_block_factors_as_it_did() {
        let mut have = Vec::new();
        // Its gauge person 777, renumbered past the local minima below it.
        let f: Vec<f64> = (0..1560)
            .map(|v| if v == 777 { 1.0 } else { 1e-9 })
            .collect();
        for (grounded, layout, tail) in [
            (false, Layout::Like, None),
            (true, Layout::Like, None),
            (true, Layout::Signed, None),
            (false, Layout::Like, Some(FactorTail::of(&f))),
        ] {
            let m = || panel(1500, 60, grounded, layout);
            have.push(phased_bits::<Single>(m(), None, tail));
            // At 64 copies the order's key budget binds, so its buckets scale with the vertices counted.
            for copies in [2, 64] {
                have.push(phased_bits::<Multi>(m(), Multi::split(copies), tail));
            }
        }
        let want: [u64; 12] = [
            0x87ee_b007_ae97_2203,
            0xd473_cf64_bed2_4824,
            0x617c_967b_9336_4b04,
            0xa0cc_16e1_50e1_4cff,
            0xc6c6_37bf_a5b6_2941,
            0x6fe7_0ebc_bc24_d5cf,
            0x7f8b_fa99_d989_68ba,
            0xd720_d1e6_a340_377d,
            0x3dc5_7cc0_27df_0e75,
            0x7a4c_ebf3_e16e_1382,
            0x3826_c375_b00c_213b,
            0xacb9_d73b_16af_dd48,
        ];
        assert_eq!(have, want, "{have:#x?}");
    }

    /// A tree on `n` vertices, `edges` weighed in `[1/2, 3/2)`, its surplus `1` at `grounded`; and `x ↦ M x`.
    fn tree(
        n: usize,
        edges: &[(usize, usize)],
        grounded: &[usize],
    ) -> (Sdd<f64, u32>, impl Fn(&[f64]) -> Vec<f64>) {
        let weight = |a: usize, b: usize| 0.5 + ((31 * a + 17 * b) % 100) as f64 / 100.0;
        let mut upper: Vec<_> = edges.iter().map(|&(a, b)| (a.min(b), a.max(b))).collect();
        upper.sort_unstable();
        let (mut ptrs, mut indices, mut values) = (vec![0], vec![], vec![]);
        for i in 0..n {
            for &(_, j) in upper.iter().filter(|e| e.0 == i) {
                indices.push(j as u32);
                values.push(-weight(i, j));
            }
            ptrs.push(indices.len());
        }
        let surplus: Vec<f64> = (0..n)
            .map(|v| f64::from(u8::from(grounded.contains(&v))))
            .collect();
        let adjacency = UpperAdjacency::new(Rows::new(ptrs, indices, values, n));
        let m = Sdd::new(adjacency, Grounding::of(surplus.clone()), Layout::Like);
        let apply = move |x: &[f64]| {
            let mut y: Vec<f64> = (0..n).map(|v| surplus[v] * x[v]).collect();
            for &(a, b) in &upper {
                let flow = weight(a, b) * (x[a] - x[b]);
                y[a] += flow;
                y[b] -= flow;
            }
            y
        };
        (m, apply)
    }

    /// A tree factors exactly, as no pivot meets three neighbors: a caterpillar's legs, all of a star but its hub, or none of a path pivot first, each later column mapped back to its vertex, with fill or without, so `M x` solves to `x`, less a floating tree's pinned value.
    #[test]
    fn late_columns_map_back_to_their_vertices() {
        let (spine, legs) = (150, 9);
        // Spine vertex `s` is `10 s`, its legs the nine after it, so the vertices left skip nine of ten.
        let caterpillar: Vec<_> = (0..spine)
            .flat_map(|s| {
                let at = s * (legs + 1);
                let next = (s + 1 < spine).then_some((at, at + legs + 1));
                (1..=legs).map(move |l| (at, at + l)).chain(next)
            })
            .collect();
        let hub = 700;
        let star: Vec<_> = (0..1500).filter(|&v| v != hub).map(|v| (v, hub)).collect();
        let path: Vec<_> = (1..1500).map(|v| (v - 1, v)).collect();
        // Each tree, where it is grounded, and how many vertices its phase leaves, the ground not counted.
        for (label, edges, ground_at, left) in [
            ("caterpillar", &caterpillar, [1, 2], Some(spine)),
            ("star", &star, [3, 1400], Some(1)),
            ("path", &path, [0, 0], None),
        ] {
            for grounded in [false, true] {
                let (n, label) = (edges.len() + 1, format!("{label}, grounded {grounded}"));
                let (m, apply) = tree(n, edges, if grounded { &ground_at } else { &[] });
                let room = EliminationGraph::<f64, u32, Single>::room(&m);
                let first = LocalMinima::of(&m, &room, m.ground()).map(|first| first.left);
                assert_eq!(first, left.map(|l| l + usize::from(grounded)), "{label}");
                let x: Vec<f64> = (0..n)
                    .map(|v| ((v * 7919) % 101) as f64 / 50.0 - 1.0)
                    .collect();
                let mut y = apply(&x);
                let draws = Xoshiro256PlusPlus::seed_from_u64(5);
                let (steps, pinned) =
                    CliqueTreeElimination::new(None).eliminate(m, Unsigned, draws, None);
                assert_eq!(pinned.is_none(), grounded, "{label}");
                steps.substitute(&mut y, pinned);
                let shift = pinned.map_or(0.0, |p| x[p]);
                let off = (0..n)
                    .map(|v| (y[v] - (x[v] - shift)).abs())
                    .fold(0.0, f64::max);
                assert!(off < 1e-9, "{label}: off by {off:e}");
            }
        }
    }

    /// Each pair once, its weights summed and its copies summed and capped.
    #[test]
    fn merging_sums_each_pairs_parallel_edges() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        let (n, split) = (12u32, Multi::split(4).expect("AC2"));
        let mut pairs: Vec<Pair<f64, u32, Multi>> = (0..300)
            .map(|_| {
                let (a, b) = (rng.random_range(0..n), rng.random_range(0..n - 1));
                let b = b + u32::from(b >= a);
                let (w, copies) = (f64::from(rng.random_range(1..5u8)), rng.random_range(1..3));
                (a.min(b), a.max(b), split.cap(copies), w)
            })
            .collect();
        let mut want = std::collections::BTreeMap::<(u32, u32), (f64, u32)>::new();
        for &(a, b, copies, w) in &pairs {
            let held = want.entry((a, b)).or_default();
            *held = (held.0 + w, (held.1 + copies.get()).min(4));
        }
        merge_pairs(&mut pairs, &none_first(n), split, Unsigned);
        let have: std::collections::BTreeMap<_, _> = (pairs.iter())
            .map(|&(a, b, copies, w)| ((a, b), (w, copies.get())))
            .collect();
        assert_eq!(have.len(), pairs.len(), "a pair held twice");
        assert_eq!(have, want);
    }

    /// Opposite duplicates cancel onto the ground at both ends, merged with the ground edges held, and a pair cancelled to zero leaves.
    #[test]
    fn merging_grounds_what_a_signed_pair_cancels() {
        let sign = Signed { ground: 3u32 };
        let split = Multi::split(4).expect("AC2");
        let one = split.cap(1);
        let mut pairs: Vec<Pair<f64, u32, Multi>> = vec![
            (0, 1, one, 2.0),
            (0, 3, one, 1.0),
            (0, 1, one, -0.5),
            (1, 2, one, 1.0),
            (1, 2, one, -1.0),
        ];
        merge_pairs(&mut pairs, &none_first(4), split, sign);
        pairs.sort_by_key(|p| (p.0, p.1));
        let pairs: Vec<_> = pairs
            .iter()
            .map(|&(a, b, c, w)| (a, b, c.get(), w))
            .collect();
        // Owed ground edges carry the split, summed into a held ground pair and capped.
        assert_eq!(
            pairs,
            [
                (0, 1, 2, 1.5),
                (0, 3, 4, 2.0),
                (1, 3, 4, 3.0),
                (2, 3, 4, 2.0)
            ]
        );
    }

    /// Absorbing the owed ground edges leaves the pairs, their order and bits as merging every pair again did, with or without ground pairs held, under either copy count and with vertices pivoted first.
    #[test]
    fn owed_ground_edges_merge_as_a_second_merge_would() {
        let (n, ground) = (40u32, 40u32);
        // Every fifth vertex pivoted first, so ids skip it.
        let mut left = 0;
        let ids = (0..=n)
            .map(|v| match v % 5 == 2 {
                true => u32::MAX,
                false => {
                    left += 1;
                    left - 1
                }
            })
            .collect();
        let sparse = LocalMinima {
            ids,
            left: left as usize,
        };
        let dense = none_first(n + 1);
        for seed in 0..32 {
            let first = [&dense, &sparse][seed as usize % 2];
            let split = Multi::split(2).expect("AC2");
            again_alike(seed, first, split, (n, ground));
            again_alike(seed, first, Single, (n, ground));
        }
    }

    fn again_alike<C: Copies>(seed: u64, first: &LocalMinima, split: C, (n, ground): (u32, u32)) {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let kept: Vec<u32> = (0..n).filter(|&v| !first.gone(v as usize)).collect();
        let mut pairs: Vec<Pair<f64, u32, C>> = (0..400)
            .map(|_| {
                let a = rng.random_range(0..kept.len());
                let b = rng.random_range(0..kept.len() - 1);
                let (a, b) = (kept[a], kept[b + usize::from(b >= a)]);
                // Tenths, so sums round and a merge grouped otherwise would move bits.
                let w = f64::from(rng.random_range(1..50u8))
                    * 0.1
                    * [-1.0, 1.0][rng.random_range(0..2)];
                (a.min(b), a.max(b), split, w)
            })
            .collect();
        let held = kept.iter().filter(|_| rng.random_range(0..3) == 0);
        pairs.extend(held.map(|&k| (k, ground, split, 0.3)));
        let sign = Signed { ground };
        let mut again = pairs.clone();
        loop {
            let grounded = merge_once(&mut again, first, split, sign);
            if grounded.is_empty() {
                break;
            }
            again.extend(grounded);
        }
        merge_pairs(&mut pairs, first, split, sign);
        let bits = |pairs: &[Pair<f64, u32, C>]| -> Vec<_> {
            (pairs.iter())
                .map(|&(a, b, copies, w)| (a, b, w.to_bits(), copies.get()))
                .collect()
        };
        assert_eq!(
            bits(&pairs),
            bits(&again),
            "seed {seed}, {} copies",
            split.get()
        );
    }

    fn stars(m: usize) -> [(&'static str, Vec<f32>); 3] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let log_uniform = |_| ((rng.next_u64() >> 40) as f32 / (1 << 21) as f32 - 4.0).exp2();
        [
            ("0.1", vec![0.1; m]),
            ("0.7", vec![0.7; m]),
            ("log-uniform", (0..m).map(log_uniform).collect()),
        ]
    }

    /// Worst relative error of each entry's summed fill against `w_i S_{>i} / d`, and `d`, both in `f64`.
    fn fill_error<C: Copies>(w: &[f32], fill: &Fill<f32, u32, C>) -> (f64, f64) {
        let mut order: Vec<u32> = (1..=w.len() as u32).collect();
        order.sort_by(|&a, &b| {
            w[a as usize - 1]
                .total_cmp(&w[b as usize - 1])
                .then(a.cmp(&b))
        });
        let mut position = vec![0; w.len() + 1];
        order
            .iter()
            .enumerate()
            .for_each(|(p, &j)| position[j as usize] = p);
        let mut sums = vec![0.0; w.len()];
        for &(lo, hi, _, weight) in fill {
            sums[position[lo as usize].min(position[hi as usize])] += f64::from(weight);
        }
        let sorted: Vec<f64> = order
            .iter()
            .map(|&j| f64::from(w[j as usize - 1]))
            .collect();
        let d: f64 = sorted.iter().sum();
        let mut suffix = d;
        let worst = (sorted.iter().zip(&sums).take(w.len() - 1))
            .map(|(&wi, &sum)| {
                suffix -= wi;
                (sum / (wi * suffix / d) - 1.0).abs()
            })
            .fold(0.0, f64::max);
        (worst, d)
    }

    /// Worst relative error of every stored share, the heaviest's included, against `w_j / d`; `w_j` is neighbor `j`'s weight, `j ≥ 1`.
    fn share_error<T: Real>(steps: &ApproximateCholesky<T, u32>, w: &[f64], d: f64) -> f64 {
        assert_eq!(steps.coefficients.len(), w.len(), "every neighbor's share");
        (steps.neighbors.iter().zip(&steps.coefficients))
            .map(|(&j, &c)| (crate::widen(c) / (w[j as usize - 1] / d) - 1.0).abs())
            .fold(0.0, f64::max)
    }

    fn pivot_defects<C: Copies>(copies: C, label: &str, w: &[f32]) -> Option<String> {
        let mut clique = CliqueTreeSampler::<f32, u32, C>::new(copies);
        let mut fill = Fill::new();
        let mut steps = ApproximateCholesky::<f32, u32>::with_capacity(w.len() + 1, w.len());
        let draws = &mut Xoshiro256PlusPlus::seed_from_u64(0);
        let star = (1..).zip(w).map(|(j, &w)| (j, copies, w));
        steps.push(
            0,
            clique.eliminate(draws, star, &mut fill, Unsigned),
            w.len() + 1,
        );
        let (fill_off, d) = fill_error(w, &fill);
        let off = (f64::from(steps.headers[0].inverse_degree) * d - 1.0).abs();
        let w: Vec<f64> = w.iter().copied().map(f64::from).collect();
        let shares_off = share_error(&steps, &w, d);
        let bounded = within_one(steps.coefficients.iter().copied());
        (off >= 1e-6 || shares_off >= 1e-6 || fill_off >= 1e-5 || !bounded).then(|| {
            format!("{label}: D⁻¹ off {off:e}, shares off {shares_off:e}, fill off {fill_off:e}, Σ|c| ≤ 1 {bounded}")
        })
    }

    fn unique_fill_defects(label: &str, w: &[f32]) -> Option<String> {
        let mut clique = CliqueTreeSampler::<f32, u32, Single>::new(Single);
        let mut fill = Fill::new();
        let star = (1..).zip(w.iter().copied());
        clique.eliminate_unique(
            Xoshiro256PlusPlus::seed_from_u64(0),
            star,
            0.0,
            |e| fill.push(e),
            Unsigned,
        );
        let (fill_off, _) = fill_error(w, &fill);
        (fill_off >= 1e-5).then(|| format!("{label}: fill off {fill_off:e}"))
    }

    #[test]
    fn high_degree_f32_star_keeps_its_inverse_degree_and_fill() {
        let ac2 = Multi::split(2).expect("k = 2 is AC2");
        let mut defects = Vec::new();
        for m in [6000, 20000, 50000] {
            for (kind, w) in stars(m) {
                let label = |arm| format!("{arm} m {m} w {kind}");
                defects.extend(pivot_defects(Single, &label("AC"), &w));
                defects.extend(pivot_defects(ac2, &label("AC2"), &w));
                defects.extend(unique_fill_defects(&label("unique"), &w));
            }
        }
        assert!(defects.is_empty(), "{defects:#?}");
    }

    /// At degree 10⁵ the heaviest share as `1 − Σ` erred 1.9e-7 relative in `f64` (#306); as `w/d` it rounds once.
    #[test]
    fn a_high_degree_f64_star_rounds_each_share_once() {
        let w = vec![0.1; 100_000];
        let mut clique = CliqueTreeSampler::<f64, u32, Single>::new(Single);
        let mut steps = ApproximateCholesky::<f64, u32>::with_capacity(w.len() + 1, w.len());
        let star = (1..).zip(&w).map(|(j, &w)| (j, Single, w));
        let draws = &mut Xoshiro256PlusPlus::seed_from_u64(0);
        steps.push(
            0,
            clique.eliminate(draws, star, &mut Fill::new(), Unsigned),
            w.len() + 1,
        );
        let d = w.iter().sum();
        let off = share_error(&steps, &w, d);
        assert!(off <= f64::EPSILON, "a share off by {off:e}");
    }

    fn log_uniform<T: Real>(rng: &mut Xoshiro256PlusPlus) -> T {
        narrow(((rng.next_u64() % 1600) as f64 / 100.0 - 8.0).exp2())
    }

    /// A grounded Z-matrix on `n` vertices, a spanning path and random edges, log-uniform; its `D`-switched copy by random `σ`; and `σ`.
    fn switched<T: Real>(n: usize, seed: u64) -> (Sdd<T, u32>, Sdd<T, u32>, Vec<bool>) {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut pairs: Vec<(usize, usize)> = (1..n).map(|v| (v - 1, v)).collect();
        for _ in 0..2 * n {
            let (a, b) = (rng.next_u64() as usize % n, rng.next_u64() as usize % n);
            pairs.extend((a != b).then_some((a.min(b), a.max(b))));
        }
        pairs.sort_unstable();
        pairs.dedup();
        let flip: Vec<bool> = (0..n).map(|_| rng.next_u64() % 2 == 1).collect();
        let (mut ptrs, mut indices, mut z, mut signed) = (vec![0], vec![], vec![], vec![]);
        for i in 0..n {
            for &(_, j) in pairs.iter().filter(|&&(a, _)| a == i) {
                let w: T = log_uniform(&mut rng);
                indices.push(j as u32);
                z.push(-w);
                signed.push(if flip[i] != flip[j] { w } else { -w });
            }
            ptrs.push(indices.len());
        }
        let surplus: Vec<T> = (0..n)
            .map(|v| narrow(if v % 5 == 0 { 0.5 } else { 0.0 }))
            .collect();
        let adjacency =
            |values| UpperAdjacency::new(Rows::new(ptrs.clone(), indices.clone(), values, n));
        (
            Sdd::new(adjacency(z), Grounding::of(surplus.clone()), Layout::Like),
            Sdd::new(adjacency(signed), Grounding::of(surplus), Layout::Signed),
            flip,
        )
    }

    /// A grounded bipartite Z-block, `n_e` eliminated vertices each joined to two to five of `n_k` kept ones, log-uniform; its complement under `complement` and the complement of its `D`-switched copy, eliminated signed; and `σ` on the kept side.
    fn switched_complements<T: Real>(
        (n_e, n_k): (usize, usize),
        seed: u64,
        complement: SchurMode,
    ) -> (Sdd<T, u32>, Sdd<T, u32>, Vec<bool>) {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let flip: Vec<bool> = (0..n_e + n_k).map(|_| rng.next_u64() % 2 == 1).collect();
        let (mut ptrs, mut indices, mut z, mut signed) = (vec![0], vec![], vec![], vec![]);
        for e in 0..n_e {
            let extra = (0..rng.next_u64() % 4).map(|_| rng.next_u64() as usize % n_k);
            let mut row: Vec<usize> = [e % n_k, (e + 1) % n_k].into_iter().chain(extra).collect();
            row.sort_unstable();
            row.dedup();
            for k in row {
                let w: T = log_uniform(&mut rng);
                indices.push(k as u32);
                z.push(-w);
                signed.push(if flip[e] != flip[n_e + k] { w } else { -w });
            }
            ptrs.push(indices.len());
        }
        let surplus: Vec<T> = (0..n_e + n_k)
            .map(|v| narrow(if v % 7 == 0 { 0.5 } else { 0.0 }))
            .collect();
        let config = Config {
            exact_max_dim: 0,
            complement,
            frustrated: FrustratedRoute::Signed,
            ..Config::default()
        };
        let streams = Streams::of(0, &config);
        let complement = |values, balance| {
            let cross = Rows::new(ptrs.clone(), indices.clone(), values, n_k);
            let grounding = Grounding::of(surplus.clone());
            let block = BipartiteBlock::of(cross, balance, grounding);
            block.complement(&config, streams, crate::Threads::ONE)
        };
        let sddm = complement(z, Balance::Balanced);
        let signed = complement(signed, Balance::Frustrated);
        let folds = sddm.layout() == Layout::Like && signed.layout() == Layout::Signed;
        assert!(
            folds,
            "a balanced complement folds, a frustrated one is signed"
        );
        (sddm, signed, flip[n_e..].to_vec())
    }

    /// Magnitudes, draws and order agree, so only each share's sign moves, by `σ_v σ_j`.
    fn eliminate_alike<T: Real>(
        (sddm, signed, flip): (Sdd<T, u32>, Sdd<T, u32>, Vec<bool>),
        seed: u64,
        copies: Option<Multi>,
    ) -> bool {
        let draws = Xoshiro256PlusPlus::seed_from_u64(seed);
        let (ground, new) = (signed.n() as u32, || CliqueTreeElimination::new(copies));
        let (z, z_pin) = new().eliminate(sddm, Unsigned, draws.clone(), None);
        let (s, s_pin) = new().eliminate(signed, Signed { ground }, draws, None);
        let bits = |c: T| widen(c).to_bits();
        let headers = |steps: &ApproximateCholesky<T, u32>| -> Vec<_> {
            (steps.headers.iter())
                .map(|h| (h.vertex, h.len, bits(h.inverse_degree)))
                .collect()
        };
        let mut end = 0;
        let mut flipped = Vec::new();
        for h in &z.headers {
            let v = h.vertex as usize;
            for k in end..end + h.len as usize {
                let c = z.coefficients[k];
                flipped.push(bits(if flip[v] != flip[z.neighbors[k] as usize] {
                    -c
                } else {
                    c
                }));
            }
            end += h.len as usize;
        }
        z_pin.is_none()
            && s_pin.is_none()
            && headers(&z) == headers(&s)
            && z.neighbors == s.neighbors
            && flipped == s.coefficients.iter().map(|&c| bits(c)).collect::<Vec<_>>()
    }

    fn switched_defects<T: Real>(seed: u64, copies: Option<Multi>) -> Option<String> {
        let alike = eliminate_alike(switched::<T>(80, seed), seed, copies);
        let copies = copies.map_or(1, |c| c.get());
        (!alike).then(|| {
            format!(
                "seed {seed}, {copies} copies, {}",
                std::any::type_name::<T>()
            )
        })
    }

    fn complement_defects<T: Real>(
        seed: u64,
        (formed, complement): (&str, SchurMode),
        copies: Option<Multi>,
    ) -> Option<String> {
        let switched = switched_complements::<T>((90, 40), seed, complement);
        let alike = eliminate_alike(switched, seed, copies);
        let copies = copies.map_or(1, |c| c.get());
        let label = format!("seed {seed}, {formed} complement, {copies} copies");
        (!alike).then(|| format!("{label}, {}", std::any::type_name::<T>()))
    }

    #[test]
    fn a_switched_z_matrix_eliminates_signed_as_its_seed_does_unsigned() {
        let ac2 = Multi::split(2).expect("AC2");
        let mut defects = Vec::new();
        for seed in 0..16 {
            for copies in [None, Some(ac2)] {
                defects.extend(switched_defects::<f64>(seed, copies));
                defects.extend(switched_defects::<f32>(seed, copies));
            }
        }
        assert!(defects.is_empty(), "{defects:#?}");
    }

    /// A bipartite Z-block's complement, exact or sampled, eliminates as its switched copy's signed complement does, each fill signed by its ends and nothing cancelled.
    #[test]
    fn a_switched_bipartite_z_block_forms_and_eliminates_its_complement_signed() {
        let sampled = |copies| SchurMode::Approximate {
            sampling: Sampling::CliqueTree {
                copies: std::num::NonZeroU32::new(copies).expect("a copy"),
            },
        };
        let ac2 = Multi::split(2).expect("AC2");
        let mut defects = Vec::new();
        for seed in 0..16 {
            for formed in [
                ("exact", SchurMode::Exact),
                ("AC", sampled(1)),
                ("AC2", sampled(2)),
            ] {
                for copies in [None, Some(ac2)] {
                    defects.extend(complement_defects::<f64>(seed, formed, copies));
                    defects.extend(complement_defects::<f32>(seed, formed, copies));
                }
            }
        }
        assert!(defects.is_empty(), "{defects:#?}");
    }
}
