//! Probe for #591 (prototype only): a worker–firm complement's setup by phase (reduce, form split into its own phases, factor), each phase's wall time, instructions and peak; a checksum over one solve's bits; PCG iterations on the exact complement onto the firms.
//!
//! `form_probe <case> <observations> <threads>`, env `COPIES` (clique-tree copies, default 1) and `ARM` (a label); one JSON line.
//! Cases: within's `difficult` panel, and panels that are not within's: `round_robin`, `uniform`, `slope` (signed), `akm` (Zipf firm sizes, clustered moves), `akm_wide` (20 years, mobile: wide worker stars), `hubs` (Zipf 1.5: a few huge firms).
#![allow(unsafe_code, clippy::cast_precision_loss)]

#[path = "../tests/integration/common/bipartite.rs"]
#[allow(dead_code)]
mod bipartite;
#[path = "../benches/common/panel.rs"]
#[allow(dead_code)]
mod panel;
#[path = "../benches/common/peak.rs"]
#[allow(dead_code)]
mod peak;

use std::num::NonZeroUsize;
use std::time::Instant;

use approx_chol::input::Side;
use approx_chol::{
    ApproxInverse, Complement, Config, Control, ScaleVector, ScalingPolicy, Threads,
};
use bipartite::Bipartite;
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

#[repr(C)]
struct RusageInfoV4 {
    uuid: [u8; 16],
    fields: [u64; 64],
}

/// `rusage_info_v6`: (cpu, P-core cpu, runnable-but-waiting) in mach ticks, and instructions on P-cores.
fn usage() -> [u64; 4] {
    let mut info = RusageInfoV4 {
        uuid: [0; 16],
        fields: [0; 64],
    };
    // SAFETY: a buffer larger than `rusage_info_v6` (flavor 6).
    let ok = unsafe { proc_pid_rusage(getpid(), 6, &mut info) };
    assert_eq!(ok, 0, "proc_pid_rusage v6");
    let f = &info.fields;
    [f[0] + f[1], f[36] + f[37], f[34], f[38]]
}

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
    fn getpid() -> i32;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

/// Instructions retired by this process so far (`ri_instructions`).
fn instructions() -> u64 {
    let mut info = RusageInfoV4 {
        uuid: [0; 16],
        fields: [0; 64],
    };
    // SAFETY: `info` is a `rusage_info_v4` (flavor 4) sized buffer.
    let ok = unsafe { proc_pid_rusage(getpid(), 4, &mut info) };
    assert_eq!(ok, 0, "proc_pid_rusage");
    info.fields[29]
}

fn load() -> f64 {
    let mut l = [0.0f64; 3];
    // SAFETY: three doubles.
    unsafe { getloadavg(l.as_mut_ptr(), 3) };
    l[0]
}

/// `run`'s result, its wall seconds, instructions and peak bytes.
fn phase<R>(run: impl FnOnce() -> R) -> (R, f64, u64, usize) {
    let (i0, t0) = (instructions(), Instant::now());
    let (result, peak) = peak::peak_while(run);
    (
        result,
        t0.elapsed().as_secs_f64(),
        instructions() - i0,
        peak,
    )
}

fn rows_of(b: &Bipartite) -> Vec<(u32, u32, f64)> {
    (b.left.iter().zip(&b.right))
        .map(|(&w, &f)| (w, f, 1.0))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let case = args[1].as_str();
    let observations: usize = args[2].parse().expect("observations");
    let threads: usize = args[3].parse().expect("threads");
    let copies: u32 = env("COPIES", 1);
    let arm: String = env("ARM", String::from("?"));
    // `BUDGET=all`: `Threads::All` in a pool of `threads`, as within passes it; else `Count(threads)`, as the Python binding's `threads=` does.
    let all = std::env::var("BUDGET").is_ok_and(|b| b == "all");
    let budget = match threads {
        1 => Threads::ONE,
        _ if all => Threads::All,
        t => Threads::Count(NonZeroUsize::new(t).expect("threads")),
    };
    let pool = (rayon::ThreadPoolBuilder::new().num_threads(threads).build()).expect("a pool");

    let mut rng = SmallRng::seed_from_u64(0x591);
    enum Source {
        Panel(Panel),
        Bipartite(Bipartite),
    }
    let (source, obs) = match case {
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
            (
                Source::Panel(p),
                Observations {
                    workers,
                    firms,
                    rows,
                },
            )
        }
        _ => {
            let b = match case {
                "difficult" => difficult(observations),
                "round_robin" => {
                    let people = observations / 3;
                    Bipartite::round_robin(people, people / WORKERS_PER_FIRM, 3)
                }
                "akm" => akm(observations, 10, 0.1, 1.0, &mut rng),
                "akm_wide" => akm(observations, 20, 0.6, 1.0, &mut rng),
                "hubs" => akm(observations, 10, 0.3, 1.5, &mut rng),
                other => panic!("unknown case {other}"),
            };
            let rows = rows_of(&b);
            let (workers, firms) = (b.n_left, b.n_right);
            (
                Source::Bipartite(b),
                Observations {
                    workers,
                    firms,
                    rows,
                },
            )
        }
    };
    let gram = match &source {
        Source::Panel(p) => p.gram(),
        Source::Bipartite(b) => b.view(),
    };
    let config = Config {
        sampling: approx_chol::Sampling::CliqueTree {
            copies: std::num::NonZeroU32::new(copies).expect("copies"),
        },
        seed: env("SEED", Config::default().seed),
        ..Config::default()
    };
    // PROTOTYPE(#623): `PROBE_SHIFT` scales under a shift.
    let policy = ScalingPolicy::default()
        .with_shift(env("PROBE_SHIFT", 0.0))
        .expect("shift");

    let (complement, reduce_s, reduce_i, reduce_peak) = phase(|| {
        pool.install(|| {
            Complement::reduce_onto(gram, Side::Right, policy, budget, Control::default())
                .expect("reduces")
        })
    });
    let scaling: (usize, usize, usize) =
        complement
            .components()
            .fold((0, 0, 0), |(n, steps, unproven), c| {
                let k = match c.scale_vector() {
                    ScaleVector::PerronVector { iterations, .. }
                    | ScaleVector::Shifted { iterations, .. } => iterations,
                    _ => 0,
                };
                (
                    n + 1,
                    steps.max(k),
                    unproven + usize::from(c.grounding_unproven()),
                )
            });
    let u0 = usage();
    let (formed, form_s, form_i, form_peak) = phase(|| {
        pool.install(|| {
            complement
                .form(config, budget, Control::default())
                .expect("forms")
        })
    });
    let u1 = usage();
    let tick = |i: usize| (u1[i] - u0[i]) as f64;
    // Mach ticks: 125/3 ns on Apple silicon.
    let (form_cpu, form_pshare, form_wait) = (
        tick(0) * 125.0 / 3.0 * 1e-9,
        tick(1) / tick(0),
        tick(2) * 125.0 / 3.0 * 1e-9,
    );
    let (factor, elim_s, elim_i, elim_peak) =
        phase(|| pool.install(|| formed.factor(budget, Control::default()).expect("factors")));

    let checksum = solve_checksum(&factor, obs.firms);
    let iterations = pool.install(|| pcg_iterations(&obs, &factor, budget));
    println!(
        "{{\"case\":\"{case}\",\"obs\":{observations},\"copies\":{copies},\"threads\":{threads},\"budget\":\"{}\",\"arm\":\"{arm}\",\"load\":{:.2},\
         \"firms\":{},\"checksum\":\"{checksum:016x}\",\"pcg_iters\":{iterations},\
         \"phases\":{{\"reduce\":{{\"wall_s\":{reduce_s:.5},\"instructions\":{reduce_i},\"peak_bytes\":{reduce_peak}}},\
         \"form\":{{\"wall_s\":{form_s:.5},\"instructions\":{form_i},\"peak_bytes\":{form_peak}}},\
         \"factor\":{{\"wall_s\":{elim_s:.5},\"instructions\":{elim_i},\"peak_bytes\":{elim_peak}}}}},\
         \"form_cpu\":{{\"cpu_s\":{form_cpu:.4},\"p_share\":{form_pshare:.3},\"runnable_wait_s\":{form_wait:.4}}},\"blocks\":{},\"scaling_steps\":{},\"unproven\":{}}}",
        if all { "all" } else { "count" },
        load(),
        obs.firms,
        scaling.0,
        scaling.1,
        scaling.2,
    );
}

/// FNV-1a over the bits of one solve of a fixed right-hand side.
fn solve_checksum(factor: &ApproxInverse<f64>, n: usize) -> u64 {
    let mut x: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.618_033_988_749_895).fract() - 0.5)
        .collect();
    factor.apply(&mut x[..], Threads::ONE).expect("solves");
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in x {
        for byte in v.to_bits().to_le_bytes() {
            h = (h ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// PCG on the exact `S`, `b = S x_true` projected off the constant where `S` is singular, to `1e-8`; its iterations, `usize::MAX` if it fails.
fn pcg_iterations(obs: &Observations, factor: &ApproxInverse<f64>, threads: Threads) -> usize {
    let n = obs.firms;
    let x_true: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.754_877_666_246_693).fract() - 0.5)
        .collect();
    let b = obs.schur(&x_true);
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
    let precondition = |r: &[f64]| {
        let mut z = r.to_vec();
        factor.apply(&mut z[..], threads).expect("solves");
        z
    };
    let bound = 1e-8 * dot(&b, &b).sqrt();
    let (mut x, mut r) = (vec![0.0; n], b.clone());
    let mut z = precondition(&r);
    let (mut p, mut rz) = (z.clone(), dot(&r, &z));
    for iteration in 1..=1000 {
        let q = obs.schur(&p);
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
