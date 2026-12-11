//! Probe for #547 (prototype only): a serial block Cholesky in the manner of Sachdeva–Zhao 2023 against approx-chol's factor, both on the exact Schur complement of a worker–firm panel onto its firms.
//!
//! `blockchol_probe <observations> <pick: sz|greedy> <alpha> <jacobi sweeps> [split]`; one line of `key=value` per factor.
#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::needless_borrows_for_generic_args,
    reason = "a throwaway probe"
)]

#[path = "../benches/common/csr.rs"]
#[allow(dead_code)]
mod csr;
#[path = "../benches/common/panel.rs"]
#[allow(dead_code)]
mod panel;

use std::time::Instant;

use approx_chol::{factorize_with, Config, ScalingPolicy};
use csr::OwnedCsr;
use panel::{Panel, OBSERVATIONS_PER_WORKER};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// A weighted multigraph's edges `(u, v, w)`, `u != v`.
type Edges = Vec<(u32, u32, f64)>;

/// The exact Schur complement onto the firms as merged edges: each worker's firm pairs weigh `c_f c_g / D_w`.
fn schur_edges(observations: usize) -> (usize, Edges) {
    let workers = observations / OBSERVATIONS_PER_WORKER;
    let firms = workers / 10;
    let mut rng = SmallRng::seed_from_u64(0x539);
    let p = Panel::new(workers, firms, &mut rng);
    let mut by_worker: Vec<Vec<u32>> = vec![Vec::new(); workers];
    for (w, f, _) in p.observations() {
        by_worker[w].push((f - workers) as u32);
    }
    let mut pairs: Vec<(u32, u32, f64)> = Vec::new();
    for list in &by_worker {
        let d = list.len() as f64;
        for i in 0..list.len() {
            for j in i + 1..list.len() {
                let (a, b) = (list[i].min(list[j]), list[i].max(list[j]));
                if a != b {
                    pairs.push((a, b, 1.0 / d));
                }
            }
        }
    }
    pairs.sort_unstable_by_key(|&(a, b, _)| (a, b));
    let mut merged: Edges = Vec::with_capacity(pairs.len());
    for (a, b, w) in pairs {
        match merged.last_mut() {
            Some(last) if (last.0, last.1) == (a, b) => last.2 += w,
            _ => merged.push((a, b, w)),
        }
    }
    (firms, merged)
}

/// Adjacency with each vertex's prefix sums of weight, for walks.
struct Adjacency {
    start: Vec<usize>,
    to: Vec<u32>,
    cum: Vec<f64>,
    degree: Vec<f64>,
}

impl Adjacency {
    fn of(n: usize, edges: &Edges) -> Self {
        let mut count = vec![0usize; n + 1];
        for &(u, v, _) in edges {
            count[u as usize + 1] += 1;
            count[v as usize + 1] += 1;
        }
        for i in 0..n {
            count[i + 1] += count[i];
        }
        let start = count.clone();
        let mut at = count;
        let (mut to, mut weight) = (vec![0u32; 2 * edges.len()], vec![0.0; 2 * edges.len()]);
        for &(u, v, w) in edges {
            for (a, b) in [(u, v), (v, u)] {
                let k = at[a as usize];
                (to[k], weight[k]) = (b, w);
                at[a as usize] += 1;
            }
        }
        let mut cum = weight;
        let mut degree = vec![0.0; n];
        for v in 0..n {
            let mut acc = 0.0;
            for k in start[v]..start[v + 1] {
                acc += cum[k];
                cum[k] = acc;
            }
            degree[v] = acc;
        }
        Self {
            start,
            to,
            cum,
            degree,
        }
    }

    /// A neighbor of `v` drawn by weight, and the edge's weight.
    fn step(&self, v: usize, rng: &mut SmallRng) -> (usize, f64) {
        let (s, e) = (self.start[v], self.start[v + 1]);
        let r = rng.random::<f64>() * self.degree[v];
        let k = s + self.cum[s..e].partition_point(|&c| c <= r).min(e - s - 1);
        let w = self.cum[k] - if k > s { self.cum[k - 1] } else { 0.0 };
        (self.to[k] as usize, w)
    }
}

/// One level: `F` eliminated from a graph on `n` vertices.
struct Level {
    n: usize,
    f: Vec<u32>,
    c: Vec<u32>,
    /// `L_FF = X + Y`: `X` the F vertices' weight to C, `Y` the Laplacian of `G[F]` (F-local ids).
    x: Vec<f64>,
    y: Edges,
    /// Edges between F and C: (F-local, C-local, w).
    fc: Edges,
}

struct BlockCholesky {
    levels: Vec<Level>,
    /// The last graph, dense, `L + J/n` factored.
    last_n: usize,
    last: Vec<f64>,
    sweeps: usize,
}

fn pick_sz(n: usize, adj: &Adjacency, alpha: f64, rng: &mut SmallRng) -> Vec<bool> {
    let mut member = vec![false; n];
    loop {
        member.iter_mut().for_each(|m| *m = false);
        let mut chosen: Vec<usize> = (0..n).collect();
        for i in 0..(n / 20).max(1) {
            let j = i + rng.random_range(0..n - i);
            chosen.swap(i, j);
        }
        chosen.truncate((n / 20).max(1));
        for &v in &chosen {
            member[v] = true;
        }
        let keep: Vec<usize> = chosen
            .iter()
            .copied()
            .filter(|&v| {
                let inside: f64 = (adj.start[v]..adj.start[v + 1])
                    .filter(|&k| member[adj.to[k] as usize])
                    .map(|k| {
                        adj.cum[k]
                            - if k > adj.start[v] {
                                adj.cum[k - 1]
                            } else {
                                0.0
                            }
                    })
                    .sum();
                inside * alpha <= adj.degree[v]
            })
            .collect();
        member.iter_mut().for_each(|m| *m = false);
        for &v in &keep {
            member[v] = true;
        }
        if keep.len() * 40 >= n {
            return member;
        }
    }
}

fn pick_greedy(n: usize, adj: &Adjacency, alpha: f64) -> Vec<bool> {
    let mut by: Vec<usize> = (0..n).collect();
    by.sort_by(|&a, &b| adj.degree[a].total_cmp(&adj.degree[b]).then(a.cmp(&b)));
    let (mut member, mut into) = (vec![false; n], vec![0.0f64; n]);
    let w = |k: usize, s: usize| adj.cum[k] - if k > s { adj.cum[k - 1] } else { 0.0 };
    for &v in &by {
        if into[v] * alpha > adj.degree[v] {
            continue;
        }
        let s = adj.start[v];
        let fits = (s..adj.start[v + 1])
            .filter(|&k| member[adj.to[k] as usize])
            .all(|k| {
                (into[adj.to[k] as usize] + w(k, s)) * alpha <= adj.degree[adj.to[k] as usize]
            });
        if !fits {
            continue;
        }
        member[v] = true;
        for k in s..adj.start[v + 1] {
            into[adj.to[k] as usize] += w(k, s);
        }
    }
    member
}

impl BlockCholesky {
    fn build(
        n0: usize,
        mut edges: Edges,
        pick: &str,
        alpha: f64,
        sweeps: usize,
        split: usize,
        merge: bool,
        log: &mut String,
    ) -> Self {
        let mut rng = SmallRng::seed_from_u64(547);
        if split > 1 {
            edges = edges
                .iter()
                .flat_map(|&(u, v, w)| std::iter::repeat_n((u, v, w / split as f64), split))
                .collect();
        }
        let mut n = n0;
        let mut levels = Vec::new();
        while n > 100 {
            let adj = Adjacency::of(n, &edges);
            let member = match pick {
                "sz" => pick_sz(n, &adj, alpha, &mut rng),
                _ => pick_greedy(n, &adj, alpha),
            };
            let (mut f, mut c) = (Vec::new(), Vec::new());
            let mut local = vec![0u32; n];
            for v in 0..n {
                let list = if member[v] { &mut f } else { &mut c };
                local[v] = list.len() as u32;
                list.push(v as u32);
            }
            if f.is_empty() {
                break;
            }
            let mut x = vec![0.0; f.len()];
            let (mut y, mut fc) = (Vec::new(), Vec::new());
            for &(u, v, w) in &edges {
                match (member[u as usize], member[v as usize]) {
                    (true, true) => y.push((local[u as usize], local[v as usize], w)),
                    (true, false) => {
                        x[local[u as usize] as usize] += w;
                        fc.push((local[u as usize], local[v as usize], w));
                    }
                    (false, true) => {
                        x[local[v as usize] as usize] += w;
                        fc.push((local[v as usize], local[u as usize], w));
                    }
                    (false, false) => {}
                }
            }
            // Terminal walks: each edge's ends walk until they reach C; the walk becomes one edge of weight 1/Σ 1/w.
            let mut next: Edges = Vec::with_capacity(edges.len());
            let mut walk_len = 0usize;
            for &(u, v, w) in &edges {
                let mut resistance = 1.0 / w;
                let mut ends = [u as usize, v as usize];
                for end in &mut ends {
                    while member[*end] {
                        let (to, we) = adj.step(*end, &mut rng);
                        resistance += 1.0 / we;
                        *end = to;
                        walk_len += 1;
                    }
                }
                let (a, b) = (local[ends[0]], local[ends[1]]);
                if a != b {
                    next.push((a.min(b), a.max(b), 1.0 / resistance));
                }
            }
            *log += &format!(
                " L{}:n={},m={},F={:.3},walk={:.2}",
                levels.len(),
                n,
                edges.len(),
                f.len() as f64 / n as f64,
                walk_len as f64 / edges.len() as f64
            );
            levels.push(Level {
                n,
                f,
                c: c.clone(),
                x,
                y,
                fc,
            });
            n = c.len();
            if merge {
                next.sort_unstable_by_key(|&(a, b, _)| (a, b));
                let mut merged: Edges = Vec::with_capacity(next.len());
                for (a, b, w) in next {
                    match merged.last_mut() {
                        Some(last) if (last.0, last.1) == (a, b) => last.2 += w,
                        _ => merged.push((a, b, w)),
                    }
                }
                next = merged;
            }
            edges = next;
        }
        // The last graph dense: `L + J/n`, Cholesky.
        let mut a = vec![1.0 / n as f64; n * n];
        for &(u, v, w) in &edges {
            let (u, v) = (u as usize, v as usize);
            a[u * n + u] += w;
            a[v * n + v] += w;
            a[u * n + v] -= w;
            a[v * n + u] -= w;
        }
        for j in 0..n {
            let mut d = a[j * n + j];
            for k in 0..j {
                d -= a[j * n + k] * a[j * n + k];
            }
            let d = d.max(1e-300).sqrt();
            a[j * n + j] = d;
            for i in j + 1..n {
                let mut s = a[i * n + j];
                for k in 0..j {
                    s -= a[i * n + k] * a[j * n + k];
                }
                a[i * n + j] = s / d;
            }
        }
        *log += &format!(" last={n},{}", edges.len());
        Self {
            levels,
            last_n: n,
            last: a,
            sweeps,
        }
    }

    /// `Z r`: `sweeps` Jacobi steps on `X + Y` from zero.
    fn jacobi(&self, level: &Level, r: &[f64]) -> Vec<f64> {
        let mut x = vec![0.0; r.len()];
        for _ in 0..self.sweeps {
            let mut yx = vec![0.0; r.len()];
            for &(a, b, w) in &level.y {
                let t = w * (x[a as usize] - x[b as usize]);
                yx[a as usize] += t;
                yx[b as usize] -= t;
            }
            for i in 0..x.len() {
                yx[i] = (r[i] - yx[i]) / level.x[i];
            }
            x = yx;
        }
        x
    }

    fn apply(&self, b: &[f64]) -> Vec<f64> {
        self.solve(0, b)
    }

    fn solve(&self, k: usize, b: &[f64]) -> Vec<f64> {
        let Some(level) = self.levels.get(k) else {
            let n = self.last_n;
            let mean = b.iter().sum::<f64>() / n as f64;
            let mut y: Vec<f64> = b.iter().map(|v| v - mean).collect();
            let a = &self.last;
            for i in 0..n {
                let mut s = y[i];
                for j in 0..i {
                    s -= a[i * n + j] * y[j];
                }
                y[i] = s / a[i * n + i];
            }
            for i in (0..n).rev() {
                let mut s = y[i];
                for j in i + 1..n {
                    s -= a[j * n + i] * y[j];
                }
                y[i] = s / a[i * n + i];
            }
            return y;
        };
        let bf: Vec<f64> = level.f.iter().map(|&v| b[v as usize]).collect();
        let mut zc: Vec<f64> = level.c.iter().map(|&v| b[v as usize]).collect();
        let yf = self.jacobi(level, &bf);
        for &(f, c, w) in &level.fc {
            zc[c as usize] += w * yf[f as usize];
        }
        let xc = self.solve(k + 1, &zc);
        let mut tf = vec![0.0; level.f.len()];
        for &(f, c, w) in &level.fc {
            tf[f as usize] -= w * xc[c as usize];
        }
        let zt = self.jacobi(level, &tf);
        let mut x = vec![0.0; level.n];
        for (i, &v) in level.f.iter().enumerate() {
            x[v as usize] = yf[i] - zt[i];
        }
        for (i, &v) in level.c.iter().enumerate() {
            x[v as usize] = xc[i];
        }
        x
    }
}

fn pcg(
    apply: impl Fn(&[f64]) -> Vec<f64>,
    precondition: impl Fn(&[f64]) -> Vec<f64>,
    b: &[f64],
) -> usize {
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
    let bound = 1e-8 * dot(b, b).sqrt();
    let (mut x, mut r) = (vec![0.0; b.len()], b.to_vec());
    let mut z = precondition(&r);
    let (mut p, mut rz) = (z.clone(), dot(&r, &z));
    for iteration in 1..=1000 {
        let q = apply(&p);
        let pq = dot(&p, &q);
        if !(pq > 0.0 && rz.is_finite() && rz != 0.0) {
            return usize::MAX;
        }
        let alpha = rz / pq;
        (x.iter_mut().zip(&p)).for_each(|(x, p)| *x += alpha * p);
        (r.iter_mut().zip(&q)).for_each(|(r, q)| *r -= alpha * q);
        if dot(&r, &r).sqrt() <= bound {
            return iteration;
        }
        z = precondition(&r);
        let next = dot(&r, &z);
        (p.iter_mut().zip(&z)).for_each(|(p, z)| *p = z + next / rz * *p);
        rz = next;
    }
    usize::MAX
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let observations: usize = args[1].parse().expect("observations");
    let pick = args[2].clone();
    let alpha: f64 = args[3].parse().expect("alpha");
    let sweeps: usize = args[4].parse().expect("sweeps");
    let split: usize = args.get(5).map_or(1, |s| s.parse().expect("split"));
    let merge = std::env::var("PROBE_MERGE").map_or(true, |v| v != "0");
    let (n, edges) = schur_edges(observations);
    let apply = |x: &[f64]| {
        let mut y = vec![0.0; x.len()];
        for &(u, v, w) in &edges {
            let t = w * (x[u as usize] - x[v as usize]);
            y[u as usize] += t;
            y[v as usize] -= t;
        }
        y
    };
    let x_true: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.754_877_666_246_693).fract() - 0.5)
        .collect();
    let b = apply(&x_true);

    // approx-chol on the same matrix, one thread.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let rows: Vec<Vec<(u32, f64)>> = {
        let mut rows = vec![Vec::new(); n];
        let mut diag = vec![0.0; n];
        for &(u, v, w) in &edges {
            rows[u as usize].push((v, -w));
            rows[v as usize].push((u, -w));
            diag[u as usize] += w;
            diag[v as usize] += w;
        }
        for (i, row) in rows.iter_mut().enumerate() {
            row.push((i as u32, diag[i]));
            row.sort_unstable_by_key(|e| e.0);
        }
        rows
    };
    let csr = OwnedCsr::from_rows(rows);
    let t0 = Instant::now();
    let factor = pool.install(|| {
        factorize_with(csr.csr(), Config::default(), ScalingPolicy::default()).expect("factors")
    });
    let main_s = t0.elapsed().as_secs_f64();
    let main_iters = pcg(
        &apply,
        |r| {
            let mut z = r.to_vec();
            pool.install(|| factor.apply(&mut z[..], approx_chol::Threads::ONE))
                .expect("solves");
            z
        },
        &b,
    );
    let t = Instant::now();
    for _ in 0..20 {
        let mut z = b.clone();
        pool.install(|| factor.apply(&mut z[..], approx_chol::Threads::ONE))
            .expect("solves");
        std::hint::black_box(&z);
    }
    let main_apply = t.elapsed().as_secs_f64() / 20.0;
    println!(
        "factor=approx-chol obs={observations} n={n} m={} build_s={main_s:.3} pcg_iters={main_iters} apply_ms={:.3} total_s={:.3}",
        edges.len(),
        main_apply * 1e3,
        main_s + main_iters as f64 * main_apply
    );

    drop(factor);

    let mut log = String::new();
    let t1 = Instant::now();
    let block = BlockCholesky::build(
        n,
        edges.clone(),
        &pick,
        alpha,
        sweeps,
        split,
        merge,
        &mut log,
    );
    let block_s = t1.elapsed().as_secs_f64();
    let block_iters = pcg(&apply, |r| block.apply(r), &b);
    let stored: usize = block.levels.iter().map(|l| l.y.len() + l.fc.len()).sum();
    let t = Instant::now();
    for _ in 0..20 {
        std::hint::black_box(block.apply(&b));
    }
    let block_apply = t.elapsed().as_secs_f64() / 20.0;
    println!(
        "factor=block pick={pick} alpha={alpha} sweeps={sweeps} split={split} merge={merge} levels={} build_s={block_s:.3} pcg_iters={block_iters} apply_ms={:.3} total_s={:.3} stored_edges={stored}{log}",
        block.levels.len(),
        block_apply * 1e3,
        block_s + block_iters as f64 * block_apply
    );
}
