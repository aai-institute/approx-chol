#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::type_complexity,
    reason = "probe #547"
)]

//! Probe #547: rounds of near-independent (α-DD) pivots. Each round's set F has its inside edges rerouted to the kept side, one draw per end, so F is independent and each member's star is an ordinary clique-tree column; the rest is a static graph, compacted per list in parallel.

use std::sync::Mutex;
use std::time::Instant;

use rand::rngs::Xoshiro256PlusPlus;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use super::graph::EliminationGraph;
use super::ApproximateCholesky;
use crate::factor::clique_tree::{absorb, CliqueTreeSampler, Copies, Fill, Pair};
use crate::factor::sign::Sign;
use crate::{widen, Index, Real};

#[derive(Clone, Copy, Debug)]
pub(super) struct Knobs {
    /// Each member's weight inside F at most `1/alpha` of its degree.
    pub(super) alpha: f64,
    /// F at most this share of the vertices left.
    pub(super) cap: f64,
    /// Rounds stop at this many vertices left, or below `min_round` members.
    pub(super) tail: usize,
    pub(super) min_round: usize,
    /// Reroute F's inside edges (else drop them).
    pub(super) reroute: bool,
}

impl Knobs {
    pub(super) fn from_env() -> Option<Self> {
        fn var<V: std::str::FromStr>(name: &str, default: V) -> V {
            (std::env::var(name).ok())
                .and_then(|s| s.parse().ok())
                .unwrap_or(default)
        }
        (std::env::var("PROBE_ELIM").as_deref() == Ok("dd")).then(|| Self {
            alpha: var("PROBE_ALPHA", 4.0),
            cap: var("PROBE_CAP", 0.1),
            tail: var("PROBE_TAIL", 2048usize).max(2),
            min_round: var("PROBE_MIN_ROUND", 64),
            reroute: var("PROBE_REROUTE", 1) == 1,
        })
    }
}

/// A list's total order: by neighbor, then as the star orders duplicates, so both ends merge alike.
fn key<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
    sign: S,
) -> impl Fn(&(I, C, T), &(I, C, T)) -> std::cmp::Ordering + Copy {
    move |a, b| {
        (a.0.cmp(&b.0))
            .then_with(|| sign.magnitude(a.2).total_cmp(&sign.magnitude(b.2)))
            .then_with(|| a.1.get().cmp(&b.1.get()))
            .then_with(|| a.2.total_cmp(&b.2))
    }
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn unit(z: u64) -> f64 {
    (mix(z) >> 11) as f64 / (1u64 << 53) as f64
}

/// What the rounds leave: its pairs once each, on `0..vertices.len()`, and each new id's old one.
pub(super) struct Left<T, I, C> {
    pub(super) pairs: Vec<Pair<T, I, C>>,
    pub(super) vertices: Vec<usize>,
}

/// Rounds on `graph` until `knobs.tail` vertices are left; columns pushed to `steps`. `never` never pivots.
#[allow(clippy::too_many_arguments)]
pub(super) fn rounds<T: Real, I: Index, C: Copies, S: Sign<T, I>>(
    graph: &EliminationGraph<T, I, C>,
    split: C,
    steps: &mut ApproximateCholesky<T, I>,
    slots: usize,
    sign: S,
    never: Option<usize>,
    draws: &mut Xoshiro256PlusPlus,
    knobs: Knobs,
) -> Left<T, I, C> {
    let trace = super::probe::traced();
    let t_all = Instant::now();
    let n = graph.n();
    let weight = |w: T| widen(sign.magnitude(w));
    let order = key::<T, I, C, S>(sign);
    let mut lists: Vec<Vec<(I, C, T)>> = (0..n)
        .into_par_iter()
        .map(|v| {
            let mut list: Vec<_> = graph.neighbors(v).collect();
            list.sort_unstable_by(order);
            list
        })
        .collect();
    let mut alive: Vec<usize> = (0..n).collect();
    let mut member = vec![false; n];
    let mut into = vec![0.0f64; n];
    let mut slot = vec![u32::MAX; n];
    let threads = rayon::current_num_threads().max(1);
    let scratch: Vec<Mutex<(CliqueTreeSampler<T, I, C>, Fill<T, I, C>)>> = (0..threads)
        .map(|_| Mutex::new((CliqueTreeSampler::new(split), Fill::new())))
        .collect();
    let mut round = 0u64;
    let (mut select_s, mut star_s, mut merge_s) = (0.0, 0.0, 0.0);
    let (mut push_s, mut scatter_s) = (0.0, 0.0);
    while alive.len() > knobs.tail {
        round += 1;
        let base = draws.next_u64();
        let t0 = Instant::now();
        // Greedy α-DD, fewest neighbors first.
        let wdeg: Vec<f64> = alive
            .par_iter()
            .map(|&v| lists[v].iter().map(|&(_, _, w)| weight(w)).sum())
            .collect();
        let mut by: Vec<(u32, u32, u32)> = (alive.iter().enumerate())
            .filter(|&(_, &v)| Some(v) != never)
            .map(|(k, &v)| (lists[v].len() as u32, v as u32, k as u32))
            .collect();
        by.par_sort_unstable();
        let at = |v: usize| -> f64 { wdeg[alive.binary_search(&v).expect("alive")] };
        let cap = ((alive.len() as f64 * knobs.cap).ceil() as usize).min(alive.len() - knobs.tail);
        let mut f: Vec<usize> = Vec::with_capacity(cap);
        for &(_, v, k) in &by {
            if f.len() >= cap {
                break;
            }
            let (v, dv) = (v as usize, wdeg[k as usize]);
            if into[v] * knobs.alpha > dv {
                continue;
            }
            let fits = (lists[v].iter())
                .filter(|(u, _, _)| member[u.index()])
                .all(|&(u, _, w)| (into[u.index()] + weight(w)) * knobs.alpha <= at(u.index()));
            if !fits {
                continue;
            }
            member[v] = true;
            f.push(v);
            for &(u, _, w) in &lists[v] {
                into[u.index()] += weight(w);
            }
        }
        if f.len() < knobs.min_round {
            for &v in &f {
                member[v] = false;
                for &(u, _, _) in &lists[v] {
                    into[u.index()] = 0.0;
                }
            }
            break;
        }
        f.sort_unstable();
        for (k, &v) in f.iter().enumerate() {
            slot[v] = k as u32;
        }
        select_s += t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        // Each member's kept row and its prefix sums.
        let kept: Vec<(Vec<(I, C, T)>, Vec<f64>)> = f
            .par_iter()
            .map(|&v| {
                let row: Vec<(I, C, T)> = (lists[v].iter())
                    .filter(|(u, _, _)| !member[u.index()])
                    .copied()
                    .collect();
                let mut sum = 0.0;
                let prefix = (row.iter())
                    .map(|&(_, _, w)| {
                        sum += weight(w);
                        sum
                    })
                    .collect();
                (row, prefix)
            })
            .collect();
        let draw = |k: usize, key: u64| -> I {
            let (row, prefix) = &kept[k];
            let total = *prefix.last().expect("a kept neighbor");
            let at = prefix.partition_point(|&p| p <= unit(key) * total);
            row[at.min(row.len() - 1)].0
        };
        // Inside edges rerouted, one draw per end, keyed by the edge.
        let rerouted: Vec<Pair<T, I, C>> = match knobs.reroute {
            false => Vec::new(),
            true => (0..f.len())
                .into_par_iter()
                .flat_map_iter(|k| {
                    let v = f[k];
                    let (draw, slot, member) = (&draw, &slot, &member);
                    (lists[v].iter())
                        .filter(move |(u, _, _)| member[u.index()] && v < u.index())
                        .filter_map(move |&(u, c, w)| {
                            let key = base ^ mix((v as u64) << 32 | u.index() as u64);
                            let a = draw(k, key);
                            let b = draw(slot[u.index()] as usize, key ^ 0x5555_5555_5555_5555);
                            (a != b).then_some((a, b, c, w))
                        })
                })
                .collect(),
        };
        let inside: usize = f
            .iter()
            .map(|&v| lists[v].len() - kept[slot[v] as usize].0.len())
            .sum();
        // Stars, each keyed by its pivot.
        let stars: Vec<((f64, Vec<(I, f64)>), Vec<Pair<T, I, C>>)> = (0..f.len())
            .into_par_iter()
            .map(|k| {
                let v = f[k];
                let at = rayon::current_thread_index().unwrap_or(0) % threads;
                let mut guard = scratch[at].lock().expect("unpoisoned");
                let (sampler, fill) = &mut *guard;
                fill.clear();
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(base ^ mix(v as u64 + 1));
                let (d, shares) =
                    sampler.eliminate(&mut rng, kept[k].0.iter().copied(), fill, sign);
                ((d, shares.collect()), fill.clone())
            })
            .collect();
        star_s += t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let mut added = rerouted.len();
        for (k, ((d, shares), _)) in stars.iter().enumerate() {
            steps.push(f[k], (*d, shares.iter().copied()), slots);
        }
        push_s += t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        let mut half: Vec<(u32, (I, C, T))> = (rerouted.par_iter())
            .chain(stars.par_iter().flat_map_iter(|s| s.1.iter()))
            .flat_map_iter(|&(a, b, c, w)| {
                [(a.index() as u32, (b, c, w)), (b.index() as u32, (a, c, w))]
            })
            .collect();
        half.par_sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| order(&a.1, &b.1)));
        added += stars.iter().map(|s| s.1.len()).sum::<usize>();
        drop((stars, rerouted, kept));
        scatter_s += t3.elapsed().as_secs_f64();
        // Members out, each list's duplicates merged in a total order, so both ends sum alike.
        lists.par_iter_mut().enumerate().for_each(|(v, list)| {
            if member[v] {
                *list = Vec::new();
                return;
            }
            let from = half.partition_point(|h| (h.0 as usize) < v);
            let to = from + half[from..].partition_point(|h| h.0 as usize == v);
            let tail: Vec<(I, C, T)> = half[from..to].iter().map(|h| h.1).collect();
            if tail.is_empty() && !list.iter().any(|(u, _, _)| member[u.index()]) {
                return;
            }
            let mut out: Vec<(I, C, T)> = Vec::with_capacity(list.len() + tail.len());
            let head = &list[..];
            let (mut i, mut j) = (0, 0);
            while i < head.len() || j < tail.len() {
                let next = match (head.get(i), tail.get(j)) {
                    (Some(a), Some(b)) if order(a, b).is_le() => {
                        i += 1;
                        *a
                    }
                    (Some(a), None) => {
                        i += 1;
                        *a
                    }
                    (_, Some(b)) => {
                        j += 1;
                        *b
                    }
                    (None, None) => unreachable!(),
                };
                if member[next.0.index()] {
                    continue;
                }
                match out.last_mut() {
                    Some(last) if last.0 == next.0 => {
                        absorb(sign, split, (&mut last.1, &mut last.2), (next.1, next.2));
                    }
                    _ => out.push(next),
                }
            }
            out.retain(|e| e.2 != T::zero());
            *list = out;
        });
        alive.retain(|&v| !member[v]);
        for &v in &f {
            member[v] = false;
            slot[v] = u32::MAX;
        }
        into.par_iter_mut().for_each(|x| *x = 0.0);
        merge_s += t2.elapsed().as_secs_f64();
        if trace {
            let ends: usize = alive.iter().map(|&v| lists[v].len()).sum();
            eprintln!(
                "probe547 dd round={round} pivots={} left={} inside={inside} added={added} ends={ends} entries={}",
                f.len(),
                alive.len(),
                steps.neighbors.len()
            );
        }
    }
    if trace {
        eprintln!(
            "probe547 dd rounds={round} left={} select_s={select_s:.4} star_s={star_s:.4} merge_s={merge_s:.4} (push_s={push_s:.4} scatter_s={scatter_s:.4}) total_s={:.4}",
            alive.len(),
            t_all.elapsed().as_secs_f64()
        );
    }
    let mut id = vec![u32::MAX; n];
    for (k, &v) in alive.iter().enumerate() {
        id[v] = k as u32;
    }
    let mut pairs = Vec::new();
    for &v in &alive {
        for &(u, c, w) in &lists[v] {
            if v < u.index() {
                pairs.push((
                    I::from_index(id[v] as usize),
                    I::from_index(id[u.index()] as usize),
                    c,
                    w,
                ));
            }
        }
    }
    Left {
        pairs,
        vertices: alive,
    }
}
