//! Probe for #591 (prototype only): approx-chol's whole factor on graphs that are not panels, which shares the clique-tree sampler with a complement's form.
//!
//! `factor_probe <grid2d|grid3d|ba> <n-ish> <threads>`, env `COPIES`, `SEED`, `ARM`; one JSON line: factor wall, instructions, peak, PCG iterations to 1e-8, a solve checksum.
#![allow(unsafe_code, clippy::cast_precision_loss)]

#[path = "../benches/common/csr.rs"]
#[allow(dead_code)]
mod csr;
#[path = "../benches/common/peak.rs"]
#[allow(dead_code)]
mod peak;
#[path = "../benches/common/powerlaw.rs"]
#[allow(dead_code)]
mod powerlaw;

use std::time::Instant;

use approx_chol::{factorize_with, Config, ScalingPolicy, Threads};
use csr::OwnedCsr;

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut [u64; 64]) -> i32;
    fn getpid() -> i32;
    fn getloadavg(loadavg: *mut f64, nelem: i32) -> i32;
}

fn instructions() -> u64 {
    let mut info = [0u64; 64];
    // SAFETY: larger than `rusage_info_v4`.
    assert_eq!(unsafe { proc_pid_rusage(getpid(), 4, &mut info) }, 0);
    info[2 + 29]
}

fn env<V: std::str::FromStr>(name: &str, default: V) -> V {
    (std::env::var(name).ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (case, size, threads): (&str, usize, usize) =
        (&args[1], args[2].parse().unwrap(), args[3].parse().unwrap());
    let (copies, seed, arm): (u32, u64, String) =
        (env("COPIES", 1), env("SEED", 0), env("ARM", "?".into()));
    let a = match case {
        "grid2d" => grid(&[size, size]),
        "grid3d" => grid(&[size, size, size]),
        "ba" => powerlaw::barabasi_albert(size, 4, 0x591),
        other => panic!("unknown case {other}"),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let config = Config {
        sampling: approx_chol::Sampling::CliqueTree {
            copies: std::num::NonZeroU32::new(copies).unwrap(),
        },
        seed,
        ..Config::default()
    };
    let (i0, t0) = (instructions(), Instant::now());
    let (factor, peak) = peak::peak_while(|| {
        pool.install(|| factorize_with(a.csr(), config, ScalingPolicy::default()).unwrap())
    });
    let (wall, instr) = (t0.elapsed().as_secs_f64(), instructions() - i0);
    let n = a.n();
    let x_true: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.754_877_666_246_693).fract() - 0.5)
        .collect();
    let b = a.matvec(&x_true);
    let mut ones = b.clone();
    factor.apply(&mut ones[..], Threads::ONE).unwrap();
    let checksum = ones.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| {
        v.to_bits()
            .to_le_bytes()
            .iter()
            .fold(h, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    });
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(u, v)| u * v).sum::<f64>();
    let pre = |r: &[f64]| {
        let mut z = r.to_vec();
        pool.install(|| factor.apply(&mut z[..], Threads::All).unwrap());
        z
    };
    let bound = 1e-8 * dot(&b, &b).sqrt();
    let (mut x, mut r) = (vec![0.0; n], b.clone());
    let mut z = pre(&r);
    let (mut p, mut rz) = (z.clone(), dot(&r, &z));
    let mut iters = usize::MAX;
    for it in 1..=2000 {
        let q = a.matvec(&p);
        let alpha = rz / dot(&p, &q);
        (x.iter_mut().zip(&p)).for_each(|(x, p)| *x += alpha * p);
        (r.iter_mut().zip(&q)).for_each(|(r, q)| *r -= alpha * q);
        if dot(&r, &r).sqrt() <= bound {
            iters = it;
            break;
        }
        z = pre(&r);
        let next = dot(&r, &z);
        (p.iter_mut().zip(&z)).for_each(|(p, z)| *p = z + next / rz * *p);
        rz = next;
    }
    let mut l = [0.0f64; 3];
    // SAFETY: three doubles.
    unsafe { getloadavg(l.as_mut_ptr(), 3) };
    println!(
        "{{\"case\":\"{case}\",\"n\":{n},\"copies\":{copies},\"seed\":{seed},\"threads\":{threads},\"arm\":\"{arm}\",\"load\":{:.2},\"checksum\":\"{checksum:016x}\",\"pcg_iters\":{iters},\"phases\":{{\"factor\":{{\"wall_s\":{wall:.5},\"instructions\":{instr},\"peak_bytes\":{peak}}}}}}}",
        l[0]
    );
}
