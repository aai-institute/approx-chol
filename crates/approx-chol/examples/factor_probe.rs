//! Probe for #723 (prototype only): a whole build and a PCG solve to 1e-8, on worker–firm complements and on graphs that are not panels.
//!
//! `factor_probe <case>...` (graphs also as `grid2d:<side>`, `grid3d:<side>`), env `OBS`, `THREADS`, `COPIES`, `SEED`, `BUILDS` (the median's), `ARM`; a line per case: peak above the input, what the factor keeps, build and solve seconds, iterations.
#![allow(unsafe_code, clippy::cast_precision_loss)]

#[path = "../tests/integration/common/bipartite.rs"]
#[allow(dead_code)]
mod bipartite;
#[path = "../benches/common/csr.rs"]
#[allow(dead_code)]
mod csr;
#[path = "../benches/common/panel.rs"]
#[allow(dead_code)]
mod panel;
#[path = "../benches/common/peak.rs"]
#[allow(dead_code)]
mod peak;
#[path = "../benches/common/powerlaw.rs"]
#[allow(dead_code)]
mod powerlaw;

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Instant;

use approx_chol::input::Side;
use approx_chol::{
    factorize_with, ApproxInverse, Complement, Config, Control, Sampling, ScalingPolicy, Threads,
};
use bipartite::Bipartite;
use csr::OwnedCsr;
use panel::{Panel, OBSERVATIONS_PER_WORKER};
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

const WORKERS_PER_FIRM: usize = 10;

/// Each observation `(worker, firm, value)` of the Gram `XᵀX`, `X`'s row `e_w + v e_f`.
struct Observations {
    workers: usize,
    firms: usize,
    rows: Vec<(u32, u32, f64)>,
}

impl Observations {
    /// `S x = A_FF x − A_FW A_WW⁻¹ A_WF x`, straight from the observations.
    fn schur(&self, x: &[f64]) -> Vec<f64> {
        let (mut cx, mut dw) = (vec![0.0; self.workers], vec![0.0; self.workers]);
        let mut y = vec![0.0; self.firms];
        for &(w, f, v) in &self.rows {
            cx[w as usize] += v * x[f as usize];
            dw[w as usize] += 1.0;
            y[f as usize] += v * v * x[f as usize];
        }
        for (c, d) in cx.iter_mut().zip(&dw) {
            *c /= d;
        }
        for &(w, f, v) in &self.rows {
            y[f as usize] -= v * cx[w as usize];
        }
        y
    }
}

fn env<V: std::str::FromStr>(name: &str, default: V) -> V {
    (std::env::var(name).ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// within's `fixest_dgp(dgp_type="difficult")` worker and firm columns: 10 years, 23 workers per firm, firm = observation mod firms.
fn difficult(observations: usize) -> Bipartite {
    let (years, per_firm) = (10, 23);
    let workers = (observations / years).max(1);
    let firms = (workers / per_firm).max(1);
    Bipartite {
        n_left: workers,
        n_right: firms,
        left: (0..observations).map(|k| (k / years) as u32).collect(),
        right: (0..observations).map(|k| (k % firms) as u32).collect(),
        values: None,
    }
}

/// An AKM-like panel: Zipf(`zipf`) firm sizes, a move a year with probability `mobility`, within the firm's cluster (`f % 100`) but for 5% of moves.
fn akm(
    observations: usize,
    years: usize,
    mobility: f64,
    zipf: f64,
    rng: &mut SmallRng,
) -> Bipartite {
    let (clusters, cross) = (100, 0.05);
    let workers = observations / years;
    let firms = workers / WORKERS_PER_FIRM;
    // Firm f's rank: a fixed scramble, so sizes don't follow clusters.
    let weight = |f: usize| {
        (((f as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as f64 % firms as f64 + 1.0)
            .powf(-zipf)
    };
    let cdf = |members: &[usize]| {
        let mut sum = 0.0;
        (members.iter())
            .map(|&f| {
                sum += weight(f);
                sum
            })
            .collect::<Vec<f64>>()
    };
    let all: Vec<usize> = (0..firms).collect();
    let all_cdf = cdf(&all);
    let members: Vec<Vec<usize>> = (0..clusters)
        .map(|c| (c..firms).step_by(clusters).collect())
        .collect();
    let cdfs: Vec<Vec<f64>> = members.iter().map(|m| cdf(m)).collect();
    let pick = |m: &[usize], c: &[f64], u: f64| {
        m[c.partition_point(|&x| x < u * c[c.len() - 1])
            .min(m.len() - 1)]
    };
    let (mut left, mut right) = (
        Vec::with_capacity(observations),
        Vec::with_capacity(observations),
    );
    for w in 0..workers {
        let mut f = pick(&all, &all_cdf, rng.random::<f64>());
        for year in 0..years {
            if year > 0 && rng.random::<f64>() < mobility {
                f = match rng.random::<f64>() < cross {
                    true => pick(&all, &all_cdf, rng.random::<f64>()),
                    false => {
                        let c = f % clusters;
                        pick(&members[c], &cdfs[c], rng.random::<f64>())
                    }
                };
            }
            left.push(w as u32);
            right.push(f as u32);
        }
    }
    // Firms no worker met are dropped, so every kept vertex is coupled.
    let mut seen = vec![u32::MAX; firms];
    let mut n_right = 0;
    for f in &mut right {
        if seen[*f as usize] == u32::MAX {
            seen[*f as usize] = n_right;
            n_right += 1;
        }
        *f = seen[*f as usize];
    }
    Bipartite {
        n_left: workers,
        n_right: n_right as usize,
        left,
        right,
        values: None,
    }
}

fn rows_of(b: &Bipartite) -> Vec<(u32, u32, f64)> {
    (b.left.iter().zip(&b.right))
        .map(|(&w, &f)| (w, f, 1.0))
        .collect()
}

fn grid(dims: &[usize]) -> OwnedCsr {
    let n: usize = dims.iter().product();
    OwnedCsr::laplacian((0..n).map(|v| {
        let mut out = Vec::new();
        let mut stride = 1;
        for &d in dims {
            let c = (v / stride) % d;
            if c > 0 {
                out.push(v - stride);
            }
            if c + 1 < d {
                out.push(v + stride);
            }
            stride *= d;
        }
        out.sort_unstable();
        out
    }))
}

/// `degree` random neighbors a vertex, each edge both ways.
fn random(n: usize, degree: usize, rng: &mut SmallRng) -> OwnedCsr {
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for v in 0..n {
        for _ in 0..degree / 2 {
            let u = rng.random_range(0..n);
            if u != v {
                rows[v].push(u);
                rows[u].push(v);
            }
        }
    }
    OwnedCsr::laplacian(rows.into_iter().map(|mut row| {
        row.sort_unstable();
        row.dedup();
        row
    }))
}

/// Two random graphs joined by `bridges` edges.
fn joined(n: usize, degree: usize, bridges: usize, rng: &mut SmallRng) -> OwnedCsr {
    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let half = n / 2;
    let join = |rows: &mut Vec<Vec<usize>>, u: usize, v: usize| {
        if u != v {
            rows[v].push(u);
            rows[u].push(v);
        }
    };
    for v in 0..n {
        for _ in 0..degree / 2 {
            let u = v / half * half + rng.random_range(0..half);
            join(&mut rows, u.min(n - 1), v);
        }
    }
    for _ in 0..bridges {
        let (u, v) = (rng.random_range(0..half), half + rng.random_range(0..half));
        join(&mut rows, u, v);
    }
    OwnedCsr::laplacian(rows.into_iter().map(|mut row| {
        row.sort_unstable();
        row.dedup();
        row
    }))
}

enum Source {
    Panel(Panel, Observations),
    Bipartite(Bipartite, Observations),
    Graph(OwnedCsr),
}

fn source(case: &str, observations: usize) -> Source {
    let mut rng = SmallRng::seed_from_u64(0x591);
    let panel = |b: Bipartite| {
        let rows = rows_of(&b);
        let (workers, firms) = (b.n_left, b.n_right);
        Source::Bipartite(
            b,
            Observations {
                workers,
                firms,
                rows,
            },
        )
    };
    match case {
        "uniform" | "slope" => {
            let workers = observations / OBSERVATIONS_PER_WORKER;
            let firms = workers / WORKERS_PER_FIRM;
            let p = match case {
                "uniform" => Panel::new(workers, firms, &mut rng),
                _ => Panel::with_slope(workers, firms, &mut rng),
            };
            let rows = (p.observations())
                .map(|(w, f, v)| (w as u32, (f - workers) as u32, v))
                .collect();
            Source::Panel(
                p,
                Observations {
                    workers,
                    firms,
                    rows,
                },
            )
        }
        "difficult" => panel(difficult(observations)),
        "round_robin" => {
            let people = observations / 3;
            panel(Bipartite::round_robin(people, people / WORKERS_PER_FIRM, 3))
        }
        "akm" => panel(akm(observations, 10, 0.1, 1.0, &mut rng)),
        "akm_wide" => panel(akm(observations, 20, 0.6, 1.0, &mut rng)),
        "hubs" => panel(akm(observations, 10, 0.3, 1.5, &mut rng)),
        "ba" => Source::Graph(powerlaw::barabasi_albert(100_000, 4, 0x591)),
        "random10" => Source::Graph(random(100_000, 10, &mut rng)),
        "random100" => Source::Graph(random(20_000, 100, &mut rng)),
        "joined" => Source::Graph(joined(20_000, 100, 20, &mut rng)),
        other => match other.split_once(':') {
            Some(("grid2d", side)) => Source::Graph(grid(&[side.parse().expect("a side"); 2])),
            Some(("grid3d", side)) => Source::Graph(grid(&[side.parse().expect("a side"); 3])),
            _ => panic!("unknown case {other}"),
        },
    }
}

/// PCG to `1e-8`: its iterations, `usize::MAX` if it fails.
fn pcg(
    n: usize,
    times: impl Fn(&[f64]) -> Vec<f64>,
    factor: &ApproxInverse<f64>,
    threads: Threads,
) -> usize {
    let x_true: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.754_877_666_246_693).fract() - 0.5)
        .collect();
    let b = times(&x_true);
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
    let precondition = |r: &[f64]| {
        let mut z = r.to_vec();
        factor.apply(&mut z[..], threads).expect("solves");
        z
    };
    let bound = 1e-8 * dot(&b, &b).sqrt();
    let mut r = b.clone();
    let mut z = precondition(&r);
    let (mut p, mut rz) = (z.clone(), dot(&r, &z));
    for iteration in 1..=3000 {
        let q = times(&p);
        let pq = dot(&p, &q);
        if !(pq > 0.0 && rz.is_finite() && rz != 0.0) {
            return usize::MAX;
        }
        let alpha = rz / pq;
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

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut [u64; 64]) -> i32;
    fn getpid() -> i32;
}

/// Instructions this process retired.
fn instructions() -> u64 {
    let mut info = [0u64; 64];
    // SAFETY: larger than `rusage_info_v4`.
    assert_eq!(unsafe { proc_pid_rusage(getpid(), 4, &mut info) }, 0);
    info[2 + 29]
}

fn main() {
    let (threads, builds): (usize, usize) = (env("THREADS", 4), env("BUILDS", 3));
    let arm: String = env("ARM", String::from("?"));
    let budget = match threads {
        1 => Threads::ONE,
        _ => Threads::All,
    };
    let pool = (rayon::ThreadPoolBuilder::new().num_threads(threads).build()).expect("a pool");
    let config = Config {
        sampling: Sampling::CliqueTree {
            copies: NonZeroU32::new(env("COPIES", 1)).expect("copies"),
        },
        seed: env("SEED", 0),
        ..Config::default()
    };
    let _ = NonZeroUsize::MIN;
    for case in std::env::args().skip(1) {
        let source = source(&case, env("OBS", 1_000_000));
        let build = || {
            pool.install(|| match &source {
                Source::Graph(a) => factorize_with(
                    a.csr(),
                    config,
                    ScalingPolicy::default(),
                    Control::default(),
                ),
                Source::Panel(p, _) => Complement::reduce_onto(
                    p.gram(),
                    Side::Right,
                    ScalingPolicy::default(),
                    budget,
                    Control::default(),
                )
                .and_then(|c| c.factor(config, budget, Control::default())),
                Source::Bipartite(b, _) => Complement::reduce_onto(
                    b.view(),
                    Side::Right,
                    ScalingPolicy::default(),
                    budget,
                    Control::default(),
                )
                .and_then(|c| c.factor(config, budget, Control::default())),
            })
            .expect("builds")
        };
        let (mut walls, mut last) = (Vec::new(), None);
        let counted = instructions();
        for _ in 0..builds {
            drop(last.take());
            let t0 = Instant::now();
            let built = peak::peak_while(build);
            walls.push(t0.elapsed().as_secs_f64());
            last = Some(built);
        }
        let counted = (instructions() - counted) as f64 / builds as f64;
        walls.sort_by(f64::total_cmp);
        let (factor, peak) = last.expect("a build");
        let mut ones: Vec<f64> = (0..factor.n())
            .map(|i| ((i as f64) * 0.618_033_988_749_895).fract() - 0.5)
            .collect();
        factor.apply(&mut ones[..], Threads::ONE).expect("solves");
        let checksum = ones.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
            (h ^ v.to_bits()).wrapping_mul(0x100_0000_01b3)
        });
        let mut applies: Vec<f64> = (0..21)
            .map(|_| {
                let t0 = Instant::now();
                factor.apply(&mut ones[..], Threads::ONE).expect("solves");
                t0.elapsed().as_secs_f64()
            })
            .collect();
        applies.sort_by(f64::total_cmp);
        let t0 = Instant::now();
        let iterations = pool.install(|| match &source {
            Source::Graph(a) => pcg(a.n(), |x| a.matvec(x), &factor, budget),
            Source::Panel(_, o) | Source::Bipartite(_, o) => {
                pcg(o.firms, |x| o.schur(x), &factor, budget)
            }
        });
        println!(
            "{case:12} {arm:6} n {:7} peak {:8.2} MB kept {:7.2} MB build {:8.2} ms (least {:8.2}) {:8.1} Mi solve {:7.1} ms it {iterations} apply {:.3} ms sum {checksum:016x}",
            factor.n(),
            peak as f64 / 1e6,
            factor.bytes() as f64 / 1e6,
            walls[walls.len() / 2] * 1e3,
            walls[0] * 1e3,
            counted / 1e6,
            t0.elapsed().as_secs_f64() * 1e3,
            applies[10] * 1e3,
        );
    }
}
