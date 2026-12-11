//! Probe for #547 (prototype only): a worker–firm complement's setup split into reduce, form and elimination, each phase's wall time, instructions and peak; the factor's solve checksum; PCG iterations with the factor on the exact Schur complement onto the firms.
//!
//! `elim_probe <uniform|slope|round_robin> <observations> <threads>`; one line of `key=value`.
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

use approx_chol::input::{BipartiteFactorWidth2, Side};
use approx_chol::{ApproxInverse, Complement, Config, ScalingPolicy, Threads};
use bipartite::Bipartite;
use panel::{Panel, OBSERVATIONS_PER_WORKER};
use rand::rngs::SmallRng;
use rand::SeedableRng;

const WORKERS_PER_FIRM: usize = 10;
const PER_PERSON: usize = 3;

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

#[repr(C)]
struct RusageInfoV4 {
    uuid: [u8; 16],
    fields: [u64; 40],
}

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV4) -> i32;
    fn getpid() -> i32;
}

/// Instructions retired by this process so far (`ri_instructions`).
fn instructions() -> u64 {
    let mut info = RusageInfoV4 {
        uuid: [0; 16],
        fields: [0; 40],
    };
    // SAFETY: `info` is a `rusage_info_v4` (flavor 4) sized buffer.
    let ok = unsafe { proc_pid_rusage(getpid(), 4, &mut info) };
    assert_eq!(ok, 0, "proc_pid_rusage");
    info.fields[29]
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shape = args[1].as_str();
    let observations: usize = args[2].parse().expect("observations");
    let threads: usize = args[3].parse().expect("threads");
    let budget = match threads {
        1 => Threads::ONE,
        t => Threads::Count(NonZeroUsize::new(t).expect("threads")),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool");

    let mut rng = SmallRng::seed_from_u64(0x539);
    let (gram_owner, obs): (
        Box<dyn Fn() -> BipartiteFactorWidth2<'static, f64>>,
        Observations,
    ) = match shape {
        "uniform" | "slope" => {
            let workers = observations / OBSERVATIONS_PER_WORKER;
            let firms = workers / WORKERS_PER_FIRM;
            let p = match shape {
                "uniform" => Panel::new(workers, firms, &mut rng),
                _ => {
                    // As the bench draws it: the uniform panel first, then the slope panel.
                    let _ = Panel::new(workers, firms, &mut rng);
                    Panel::with_slope(workers, firms, &mut rng)
                }
            };
            let rows = p
                .observations()
                .map(|(w, f, v)| (w as u32, (f - workers) as u32, v))
                .collect();
            let p: &'static Panel = Box::leak(Box::new(p));
            (
                Box::new(move || p.gram()),
                Observations {
                    workers,
                    firms,
                    rows,
                },
            )
        }
        "round_robin" => {
            let people = observations / PER_PERSON;
            let b = Bipartite::round_robin(people, people / WORKERS_PER_FIRM, PER_PERSON);
            let rows = (b.left.iter().zip(&b.right))
                .map(|(&w, &f)| (w, f, 1.0))
                .collect();
            let (workers, firms) = (b.n_left, b.n_right);
            let b: &'static Bipartite = Box::leak(Box::new(b));
            (
                Box::new(move || b.view()),
                Observations {
                    workers,
                    firms,
                    rows,
                },
            )
        }
        other => panic!("unknown shape {other}"),
    };
    let gram = gram_owner();
    let (policy, config) = (ScalingPolicy::default(), Config::default());

    let (complement, reduce_s, reduce_i, reduce_peak) = phase(|| {
        pool.install(|| {
            Complement::reduce_onto(gram, Side::Right, policy, budget).expect("reduces")
        })
    });
    let (formed, form_s, form_i, form_peak) =
        phase(|| pool.install(|| complement.form(config, budget)));
    let (factor, elim_s, elim_i, elim_peak) = phase(|| pool.install(|| formed.factor(budget)));

    let checksum = solve_checksum(&factor, obs.firms);
    let (iterations, pcg_s) = pool.install(|| pcg_iterations(&obs, &factor, budget));

    let n = obs.firms;
    println!(
        "shape={shape} obs={observations} threads={threads} firms={n} \
         reduce_s={reduce_s:.4} form_s={form_s:.4} elim_s={elim_s:.4} \
         elim_us_per_vertex={:.3} pcg_iters={iterations} pcg_s={pcg_s:.3} \
         checksum={checksum:016x} \
         reduce_gi={:.3} form_gi={:.3} elim_gi={:.3} \
         reduce_peak_b_per_obs={:.1} form_peak_b_per_obs={:.1} elim_peak_b_per_obs={:.1}",
        elim_s * 1e6 / n as f64,
        reduce_i as f64 / 1e9,
        form_i as f64 / 1e9,
        elim_i as f64 / 1e9,
        reduce_peak as f64 / observations as f64,
        form_peak as f64 / observations as f64,
        elim_peak as f64 / observations as f64,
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

/// PCG on the exact `S`, `b = S x_true`, to `1e-8`; its iterations and seconds.
fn pcg_iterations(
    obs: &Observations,
    factor: &ApproxInverse<f64>,
    threads: Threads,
) -> (usize, f64) {
    let t0 = Instant::now();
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
            return (usize::MAX, t0.elapsed().as_secs_f64());
        }
        let alpha = rz / pq;
        (x.iter_mut().zip(&p)).for_each(|(x, p)| *x += alpha * p);
        (r.iter_mut().zip(&q)).for_each(|(r, q)| *r -= alpha * q);
        if dot(&r, &r).sqrt() <= bound {
            return (iteration, t0.elapsed().as_secs_f64());
        }
        z = precondition(&r);
        let next = dot(&r, &z);
        (p.iter_mut().zip(&z)).for_each(|(p, z)| *p = z + next / rz * *p);
        rz = next;
    }
    (usize::MAX, t0.elapsed().as_secs_f64())
}
