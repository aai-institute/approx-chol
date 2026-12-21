//! PROTOTYPE(#623): a scaled grid `D·L·D`, grounded at one vertex, reduced and factored under a budget; prints one JSON line.
//!
//! `polish_probe <k> <ground> <budget> <threads> [shift]`: `L` the `k × k` grid Laplacian, `ground` added to vertex 0's
//! diagonal before scaling (`0` leaves it singular), `D` log-uniform over two decades; `shift` (default `0`) the
//! policy's [`ScalingPolicy::with_shift`].
#[path = "../benches/common/csr.rs"]
#[allow(dead_code, reason = "the probe builds only scaled grids")]
mod csr;

use std::num::NonZeroUsize;
use std::time::Instant;

use approx_chol::{ApproxInverse, Config, Control, ScaleVector, ScalingPolicy, Sgdd, Threads};
use csr::OwnedCsr;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

fn scaled_grid(k: usize, ground: f64, seed: u64) -> OwnedCsr {
    let mut rng = SmallRng::seed_from_u64(seed);
    let n = k * k;
    let d: Vec<f64> = (0..n)
        .map(|_| 10f64.powf(rng.random_range(0.0..2.0)))
        .collect();
    let mut edges = Vec::with_capacity(2 * n);
    for r in 0..k {
        for c in 0..k {
            let v = r * k + c;
            if c + 1 < k {
                edges.push((v, v + 1, 1.0));
            }
            if r + 1 < k {
                edges.push((v, v + k, 1.0));
            }
        }
    }
    let a = OwnedCsr::congruent_laplacian(&d, edges);
    if ground == 0.0 {
        return a;
    }
    let rows = (0..n).map(|i| {
        let d0 = d[0];
        a.row(i)
            .map(move |(j, v)| match (i, j) {
                (0, 0) => (j, v + ground * d0 * d0),
                _ => (j, v),
            })
            .collect::<Vec<_>>()
    });
    OwnedCsr::from_rows(rows)
}

/// The reduce bench's `D L D`: a ring plus 4 random chords a vertex, weights over 6 decades, `D` over two; `ground` at vertex 0.
fn scaled_ring(n: usize, ground: f64, seed: u64) -> OwnedCsr {
    let mut rng = SmallRng::seed_from_u64(seed);
    let d: Vec<f64> = (0..n)
        .map(|_| 10f64.powf(rng.random_range(0.0..2.0)))
        .collect();
    let mut edges = Vec::with_capacity(n * 5);
    for i in 0..n {
        for c in 0..=4 {
            let j = match c {
                0 => (i + 1) % n,
                _ => rng.random_range(0..n),
            };
            let w = 10f64.powf(rng.random_range(0.0..6.0));
            if j != i {
                edges.push((i, j, w));
            }
        }
    }
    let a = OwnedCsr::congruent_laplacian(&d, edges);
    if ground == 0.0 {
        return a;
    }
    let rows = (0..n).map(|i| {
        let d0 = d[0];
        a.row(i)
            .map(move |(j, v)| match (i, j) {
                (0, 0) => (j, v + ground * d0 * d0 * 1e3),
                _ => (j, v),
            })
            .collect::<Vec<_>>()
    });
    OwnedCsr::from_rows(rows)
}

/// FNV-1a over the bits of `x`.
fn checksum(x: &[f64]) -> u64 {
    x.iter().fold(0xcbf29ce484222325u64, |h, v| {
        (h ^ v.to_bits()).wrapping_mul(0x100000001b3)
    })
}

fn pcg(
    a: &OwnedCsr,
    factor: &ApproxInverse,
    b: &[f64],
    tol: f64,
    threads: Threads,
) -> (usize, u64, f64) {
    let t = Instant::now();
    let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
    let mut x = vec![0.0; b.len()];
    let mut r = b.to_vec();
    let mut z = r.clone();
    factor.apply(&mut z[..], threads).expect("solves");
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let b_norm = dot(b, b).sqrt();
    for it in 1..=1000 {
        let ap = a.matvec(&p);
        let alpha = rz / dot(&p, &ap);
        x.iter_mut().zip(&p).for_each(|(x, p)| *x += alpha * p);
        r.iter_mut().zip(&ap).for_each(|(r, ap)| *r -= alpha * ap);
        if dot(&r, &r).sqrt() <= tol * b_norm {
            return (it, checksum(&x), t.elapsed().as_secs_f64());
        }
        z.copy_from_slice(&r);
        factor.apply(&mut z[..], threads).expect("solves");
        let rz_next = dot(&r, &z);
        p.iter_mut()
            .zip(&z)
            .for_each(|(p, z)| *p = z + rz_next / rz * *p);
        rz = rz_next;
    }
    (1000, checksum(&x), t.elapsed().as_secs_f64())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let k: usize = args[1].parse().expect("k");
    let ground: f64 = args[2].parse().expect("ground");
    let budget: usize = args[3].parse().expect("budget");
    let threads =
        Threads::Count(NonZeroUsize::new(args[4].parse().expect("threads")).expect("> 0"));
    let a = match std::env::var("PROBE_GRAPH").as_deref() {
        Ok("ring") => scaled_ring(k * k, ground, 0x362),
        _ => scaled_grid(k, ground, 0x623),
    };
    let shift: f64 = args.get(5).map_or(0.0, |s| s.parse().expect("shift"));
    let policy = (ScalingPolicy::new(1e-9, budget))
        .and_then(|p| p.with_shift(shift))
        .expect("policy");
    let t = Instant::now();
    let reduced = Sgdd::reduce(a.csr(), policy, threads, Control::default()).expect("reduces");
    let reduce_s = t.elapsed().as_secs_f64();
    let c = reduced.components().next().expect("one component");
    let (vector, iterations) = match c.scale_vector() {
        ScaleVector::PerronVector { iterations, .. } => ("perron", iterations as i64),
        ScaleVector::Shifted { iterations, .. } => ("shifted", iterations as i64),
        ScaleVector::Identity => ("identity", -1),
        ScaleVector::NullVector => ("null", -2),
        _ => ("other", -3),
    };
    let unproven = c.grounding_unproven();
    let clamp = c.clamp().map_or(0.0, |c| c.violation);
    let t = Instant::now();
    let factor = reduced
        .factor(Config::default(), threads, Control::default())
        .expect("factors");
    let factor_s = t.elapsed().as_secs_f64();
    let floats = factor.components().next().expect("one block").floats();
    let mut rng = SmallRng::seed_from_u64(7);
    let mut b: Vec<f64> = (0..k * k).map(|_| rng.random_range(-1.0..1.0)).collect();
    if ground == 0.0 {
        // In range of a singular D·L·D: orthogonal to its null vector D⁻¹1.
        let null: Vec<f64> = (0..k * k)
            .map(|i| 1.0 / (a.row(i).find(|&(j, _)| j as usize == i).unwrap().1).sqrt())
            .collect();
        let _ = null;
        let ones = vec![1.0; k * k];
        b = a.matvec(&b);
        let _ = ones;
    }
    let (pcg_iterations, checksum, pcg_s) = pcg(&a, &factor, &b, 1e-8, threads);
    println!(
        "{{\"k\":{k},\"ground\":{ground},\"budget\":{budget},\"shift\":{shift:e},\"vector\":\"{vector}\",\"iterations\":{iterations},\"unproven\":{unproven},\"floats\":{floats},\"clamp\":{clamp:e},\"reduce_s\":{reduce_s:.4},\"factor_s\":{factor_s:.4},\"pcg\":{pcg_iterations},\"pcg_s\":{pcg_s:.4},\"checksum\":\"{checksum:016x}\"}}"
    );
}
