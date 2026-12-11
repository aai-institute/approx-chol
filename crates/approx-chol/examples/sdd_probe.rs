//! Probe for #547 (prototype only): factor time and PCG iterations on general Laplacians, the shapes where the elimination's order matters most.
//!
//! `sdd_probe <grid|grid3|powerlaw> <size> <threads>`; one line of `key=value`.
#![allow(clippy::cast_precision_loss)]

#[path = "../benches/common/csr.rs"]
#[allow(dead_code)]
mod csr;
#[path = "../benches/common/grid.rs"]
#[allow(dead_code)]
mod grid;
#[path = "../benches/common/powerlaw.rs"]
#[allow(dead_code)]
mod powerlaw;

use std::num::NonZeroUsize;
use std::time::Instant;

use approx_chol::{Config, ScalingPolicy, Sgdd, Threads};
use csr::OwnedCsr;

fn grid3(k: usize) -> OwnedCsr {
    OwnedCsr::laplacian((0..k * k * k).map(|v| {
        let (x, y, z) = (v % k, (v / k) % k, v / (k * k));
        [
            (z > 0).then(|| v - k * k),
            (y > 0).then(|| v - k),
            (x > 0).then(|| v - 1),
            (x + 1 < k).then_some(v + 1),
            (y + 1 < k).then_some(v + k),
            (z + 1 < k).then_some(v + k * k),
        ]
        .into_iter()
        .flatten()
    }))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shape = args[1].as_str();
    let size: usize = args[2].parse().expect("size");
    let threads: usize = args[3].parse().expect("threads");
    let budget = match threads {
        1 => Threads::ONE,
        t => Threads::Count(NonZeroUsize::new(t).expect("threads")),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool");
    let a = match shape {
        "grid" => grid::grid_laplacian(size, size),
        "grid3" => grid3(size),
        "powerlaw" => powerlaw::barabasi_albert(size, 5, 7),
        other => panic!("unknown shape {other}"),
    };
    let n = a.n();
    let t0 = Instant::now();
    let reduced =
        pool.install(|| Sgdd::reduce(a.csr(), ScalingPolicy::default(), budget).expect("reduces"));
    let reduce_s = t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let factor = pool.install(|| reduced.factor(Config::default(), budget));
    let factor_s = t1.elapsed().as_secs_f64();
    let x_true: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.754_877_666_246_693).fract() - 0.5)
        .collect();
    let b = a.matvec(&x_true);
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
    let precondition = |r: &[f64]| {
        let mut z = r.to_vec();
        pool.install(|| factor.apply(&mut z[..], budget))
            .expect("solves");
        z
    };
    let bound = 1e-8 * dot(&b, &b).sqrt();
    let (mut x, mut r) = (vec![0.0; n], b.clone());
    let mut z = precondition(&r);
    let (mut p, mut rz) = (z.clone(), dot(&r, &z));
    let mut iterations = usize::MAX;
    for iteration in 1..=2000 {
        let q = a.matvec(&p);
        let pq = dot(&p, &q);
        if !(pq > 0.0 && rz.is_finite() && rz != 0.0) {
            break;
        }
        let alpha = rz / pq;
        (x.iter_mut().zip(&p)).for_each(|(x, p)| *x += alpha * p);
        (r.iter_mut().zip(&q)).for_each(|(r, q)| *r -= alpha * q);
        if dot(&r, &r).sqrt() <= bound {
            iterations = iteration;
            break;
        }
        z = precondition(&r);
        let next = dot(&r, &z);
        (p.iter_mut().zip(&z)).for_each(|(p, z)| *p = z + next / rz * *p);
        rz = next;
    }
    println!(
        "shape={shape} size={size} n={n} threads={threads} reduce_s={reduce_s:.4} factor_s={factor_s:.4} pcg_iters={iterations}"
    );
}
