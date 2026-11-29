//! PROTOTYPE(#561): one case reduced, then factored, timed and peaked per phase; prints one JSON line.
//!
//! `scaling_probe <case> <threads>`; `case` is `dump:<path>` (a within block from `PROBE_DUMP_DIR`),
//! `ring:100k`, `ring:400k`, or `gram:<name>` (#281's Grams). `threads` is a count or `all`.
#[path = "../benches/common/csr.rs"]
#[allow(dead_code, reason = "the probe builds only scaled rings")]
mod csr;
#[path = "../tests/integration/common/disjoint.rs"]
mod disjoint;
#[path = "../benches/common/gram.rs"]
#[allow(dead_code, reason = "the probe reads the Grams by name")]
mod gram;
#[path = "../tests/integration/common/lcg.rs"]
mod lcg;
#[path = "../benches/common/peak.rs"]
mod peak;

use std::num::NonZeroUsize;
use std::time::Instant;

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Side};
use approx_chol::{
    ApproxInverse, Complement, Config, ScalingOutcome, ScalingPolicy, Sgdd, Threads,
};
use csr::OwnedCsr;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};

/// The reduce bench's `D L D`: a ring plus `chords` random edges a vertex, weights over `decades`.
fn scaled_ring(n: usize, chords: usize, decades: f64, seed: u64) -> OwnedCsr {
    let mut rng = SmallRng::seed_from_u64(seed);
    let d: Vec<f64> = (0..n)
        .map(|_| 10f64.powf(rng.random_range(0.0..2.0)))
        .collect();
    let mut edges = Vec::with_capacity(n * (chords + 1));
    for i in 0..n {
        for k in 0..=chords {
            let j = match k {
                0 => (i + 1) % n,
                _ => rng.random_range(0..n),
            };
            let w = 10f64.powf(rng.random_range(0.0..decades));
            if j != i {
                edges.push((i, j, w));
            }
        }
    }
    OwnedCsr::congruent_laplacian(&d, edges)
}

/// A within block as `PROBE_DUMP_DIR` wrote it.
struct Dump {
    n_left: usize,
    n_right: usize,
    side: Option<Side>,
    a: Vec<u32>,
    b: Vec<u32>,
    x: Option<Vec<f64>>,
    y: Option<Vec<f64>>,
    s: Option<Vec<f64>>,
}

impl Dump {
    fn read(path: &str) -> Self {
        let bytes = std::fs::read(path).expect("dump readable");
        assert_eq!(&bytes[..8], b"ACDUMP01", "a block dump");
        let mut at = 8;
        let mut word = || {
            let v = u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"));
            at += 8;
            v as usize
        };
        let h: Vec<usize> = (0..7).map(|_| word()).collect();
        let (n_left, n_right, m, kind) = (h[0], h[1], h[2], h[3]);
        let u32s = |at: &mut usize| -> Vec<u32> {
            let v = (bytes[*at..*at + 4 * m].chunks_exact(4))
                .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
                .collect();
            *at += 4 * m;
            v
        };
        let f64s = |at: &mut usize| -> Vec<f64> {
            let v = (bytes[*at..*at + 8 * m].chunks_exact(8))
                .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
                .collect();
            *at += 8 * m;
            v
        };
        let (a, b) = (u32s(&mut at), u32s(&mut at));
        let x = (h[4] == 1).then(|| f64s(&mut at));
        let y = (h[5] == 1).then(|| f64s(&mut at));
        let s = (h[6] == 1).then(|| f64s(&mut at));
        let side = match kind {
            0 => Some(Side::Left),
            1 => Some(Side::Right),
            _ => None,
        };
        Self {
            n_left,
            n_right,
            side,
            a,
            b,
            x,
            y,
            s,
        }
    }

    fn view(&self) -> BipartiteFactorWidth2<'_, f64> {
        fn side<'d>(
            n: usize,
            rows: &'d [u32],
            values: &'d Option<Vec<f64>>,
        ) -> Result<FactorWidth1<'d, f64>, approx_chol::input::InputError> {
            match values {
                Some(v) => FactorWidth1::valued(n, rows, v),
                None => FactorWidth1::new(n, rows),
            }
        }
        let left = side(self.n_left, &self.a, &self.x).expect("left side");
        let right = side(self.n_right, &self.b, &self.y).expect("right side");
        match &self.s {
            Some(s) => BipartiteFactorWidth2::scaled(left, right, s),
            None => BipartiteFactorWidth2::new(left, right),
        }
        .expect("a bipartite factor")
    }
}

impl Dump {
    /// `out = S x`, `S` the complement of `G = V Vᵀ` onto the kept side: `G_kk x − G_ke G_ee⁻¹ G_ek x`, `G_ee` diagonal.
    fn complement_times(&self, x: &[f64], out: &mut [f64]) {
        if self.side.is_none() {
            return self.gram_times(x, out);
        }
        let kept_right = matches!(self.side, Some(Side::Right));
        let (n_e, n_k) = match kept_right {
            true => (self.n_left, self.n_right),
            false => (self.n_right, self.n_left),
        };
        let (mut d_e, mut d_k, mut t) = (vec![0.0; n_e], vec![0.0; n_k], vec![0.0; n_e]);
        let column = |k: usize| {
            let s = self.s.as_ref().map_or(1.0, |s| s[k]);
            let (u, v) = (
                s * self.x.as_ref().map_or(1.0, |x| x[k]),
                s * self.y.as_ref().map_or(1.0, |y| y[k]),
            );
            let (a, b) = (self.a[k] as usize, self.b[k] as usize);
            match kept_right {
                true => (a, u, b, v),
                false => (b, v, a, u),
            }
        };
        for k in 0..self.a.len() {
            let (e, ve, q, vk) = column(k);
            d_e[e] += ve * ve;
            d_k[q] += vk * vk;
            t[e] += ve * vk * x[q];
        }
        for (t, &d) in t.iter_mut().zip(&d_e) {
            *t = if d > 0.0 { *t / d } else { 0.0 };
        }
        for (o, (&d, &x)) in out.iter_mut().zip(d_k.iter().zip(x)) {
            *o = d * x;
        }
        for k in 0..self.a.len() {
            let (e, ve, q, vk) = column(k);
            out[q] -= ve * vk * t[e];
        }
    }
}

impl Dump {
    /// `out = V Vᵀ x` over both sides, left first.
    fn gram_times(&self, x: &[f64], out: &mut [f64]) {
        out.iter_mut().for_each(|o| *o = 0.0);
        for k in 0..self.a.len() {
            let s = self.s.as_ref().map_or(1.0, |s| s[k]);
            let u = s * self.x.as_ref().map_or(1.0, |x| x[k]);
            let v = s * self.y.as_ref().map_or(1.0, |y| y[k]);
            let (a, b) = (self.a[k] as usize, self.n_left + self.b[k] as usize);
            let c = u * x[a] + v * x[b];
            out[a] += u * c;
            out[b] += v * c;
        }
    }
}

/// `out = V Vᵀ x` of a factor-width-2 Gram.
fn gram_times(g: &disjoint::Disjoint, x: &[f64], out: &mut [f64]) {
    out.iter_mut().for_each(|o| *o = 0.0);
    for k in 0..g.a.len() {
        let (a, b) = (g.a[k] as usize, g.b[k] as usize);
        let c = g.x[k] * x[a] + g.y[k] * x[b];
        out[a] += g.x[k] * c;
        out[b] += g.y[k] * c;
    }
}

/// PCG on `A x = b`, `b = A r` (consistent where `A` is singular), preconditioned by `inverse`: the iterations to `‖b − Ax‖ ≤ 1e-8 ‖b‖`, at most 1000, and the final relative residual.
fn pcg(
    times: &Times<'_>,
    inverse: &ApproxInverse<f64>,
    corrections: &[Correction],
    threads: Threads,
) -> (usize, f64) {
    let n = inverse.n();
    let r0: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3 + 0.2).cos()).collect();
    let mut b = vec![0.0; n];
    times(&r0, &mut b);
    let norm_b = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (mut x, mut r) = (vec![0.0; n], b.clone());
    let precondition = |r: &[f64]| {
        let mut z = r.to_vec();
        inverse.apply(&mut z[..], threads).expect("applies");
        for (c, vertices, f) in corrections {
            let t: f64 = vertices.iter().zip(f).map(|(&v, &f)| f * r[v]).sum();
            for (&v, &f) in vertices.iter().zip(f) {
                z[v] += c * t * f;
            }
        }
        z
    };
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz: f64 = r.iter().zip(&z).map(|(r, z)| r * z).sum();
    let mut ap = vec![0.0; n];
    for k in 1..=1000 {
        times(&p, &mut ap);
        let curvature: f64 = p.iter().zip(&ap).map(|(p, a)| p * a).sum();
        if curvature <= 0.0 || !curvature.is_finite() {
            return (k, f64::NAN);
        }
        let step = rz / curvature;
        for i in 0..n {
            x[i] += step * p[i];
            r[i] -= step * ap[i];
        }
        let residual = r.iter().map(|v| v * v).sum::<f64>().sqrt() / norm_b;
        if residual <= 1e-8 {
            return (k, residual);
        }
        z = precondition(&r);
        let next: f64 = r.iter().zip(&z).map(|(r, z)| r * z).sum();
        for i in 0..n {
            p[i] = z[i] + next / rz * p[i];
        }
        rz = next;
    }
    (1000, r.iter().map(|v| v * v).sum::<f64>().sqrt() / norm_b)
}

/// What a reduction reports, before it is factored.
struct Reduction {
    outcomes: [usize; 3],
    violation: f64,
    /// Each shifted component's near-null correction: `c`, its vertices and `F1` there.
    corrections: Vec<Correction>,
    factor: Box<dyn FnOnce(Config, Threads) -> ApproxInverse<f64>>,
}

/// `c`, the vertices and `F1` of a near-null correction `c (F1)(F1)ᵀ`.
type Correction = (f64, Vec<usize>, Vec<f64>);

fn summary<'c>(
    clamps: impl Iterator<Item = approx_chol::Clamped<'c>>,
) -> ([usize; 3], f64, Vec<Correction>) {
    let (mut outcomes, mut violation, mut corrections) = ([0; 3], 0.0f64, Vec::new());
    for c in clamps {
        if let Some((scalar, z)) = c.near_null() {
            corrections.push((scalar, c.vertices().collect(), z.to_vec()));
        }
        let clamp = c.clamp();
        let k = match clamp.scaling {
            ScalingOutcome::Certified => 0,
            ScalingOutcome::Refuted => 1,
            ScalingOutcome::Unsettled => 2,
        };
        outcomes[k] += 1;
        violation = violation.max(clamp.violation);
    }
    (outcomes, violation, corrections)
}

fn of_complement(c: Complement<f64>) -> Reduction {
    let (outcomes, violation, corrections) = summary(c.clamps());
    Reduction {
        outcomes,
        violation,
        corrections,
        factor: Box::new(move |config, threads| c.factor(config, threads)),
    }
}

fn of_sgdd(s: Sgdd<f64>) -> Reduction {
    let (outcomes, violation, corrections) = summary(s.clamps());
    Reduction {
        outcomes,
        violation,
        corrections,
        factor: Box::new(move |config, threads| s.factor(config, threads)),
    }
}

/// `out = A x` of a case.
type Times<'a> = dyn Fn(&[f64], &mut [f64]) + 'a;

/// FNV-1a over the bits of every value.
fn checksum(values: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for byte in v.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (case, threads) = (&args[1], &args[2]);
    let threads = match threads.as_str() {
        "all" => Threads::All,
        n => Threads::Count(NonZeroUsize::new(n.parse().expect("a count")).expect("positive")),
    };
    // PROTOTYPE(#561): `PROBE_TOL`, the scaling's tolerance.
    let policy = (std::env::var("PROBE_TOL").ok())
        .and_then(|t| t.parse().ok())
        .and_then(|t| ScalingPolicy::new(t, 2048))
        .unwrap_or_default();
    // Inputs are built outside the timed phases.
    let (dump, ring, gram) = match case.split_once(':').expect("kind:name") {
        ("dump", path) => (Some(Dump::read(path)), None, None),
        ("ring", "100k") => (None, Some(scaled_ring(100_000, 4, 6.0, 0x362)), None),
        ("ring", "400k") => (None, Some(scaled_ring(400_000, 4, 6.0, 0x362)), None),
        ("gram", name) => {
            let sizes = (gram::cases().into_iter())
                .find(|(n, _)| *n == name)
                .expect("a Gram case")
                .1;
            (None, None, Some(gram::with_csr(&sizes).0))
        }
        other => panic!("unknown case {other:?}"),
    };
    let (rounds_before, outer_before) = (approx_chol::probe_rounds(), approx_chol::probe_outer());
    let start = Instant::now();
    let (reduction, reduce_peak) = peak::peak_while(|| {
        if let Some(d) = &dump {
            match d.side {
                Some(side) => of_complement(
                    Complement::reduce_onto(d.view(), side, policy, threads).expect("reduces"),
                ),
                None => of_sgdd(Sgdd::reduce(d.view(), policy, threads).expect("reduces")),
            }
        } else if let Some(r) = &ring {
            of_sgdd(Sgdd::reduce(r.csr(), policy, threads).expect("reduces"))
        } else {
            let g = gram.as_ref().expect("a case");
            of_sgdd(Sgdd::reduce(g.view(), policy, threads).expect("reduces"))
        }
    });
    let reduce_s = start.elapsed().as_secs_f64();
    let rounds = approx_chol::probe_rounds() - rounds_before;
    let outer = approx_chol::probe_outer() - outer_before;
    let Reduction {
        outcomes,
        violation,
        corrections,
        factor,
    } = reduction;
    let start = Instant::now();
    let (inverse, factor_peak) = peak::peak_while(|| factor(Config::default(), threads));
    let factor_s = start.elapsed().as_secs_f64();
    let n = inverse.n();
    let mut x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
    inverse.apply(&mut x[..], threads).expect("applies");
    let times: Box<Times<'_>> = if let Some(d) = &dump {
        Box::new(move |x: &[f64], out: &mut [f64]| d.complement_times(x, out))
    } else if let Some(r) = &ring {
        Box::new(move |x: &[f64], out: &mut [f64]| r.times(x, out))
    } else {
        let g = gram.as_ref().expect("a case");
        Box::new(move |x: &[f64], out: &mut [f64]| gram_times(g, x, out))
    };
    let start = Instant::now();
    // `PROBE_NEAR_NULL`: the preconditioner adds each shifted component's correction.
    let corrections = match std::env::var_os("PROBE_NEAR_NULL") {
        Some(_) => corrections,
        None => Vec::new(),
    };
    let (pcg_iterations, pcg_residual) = pcg(&*times, &inverse, &corrections, threads);
    let pcg_s = start.elapsed().as_secs_f64();
    let bits = (x.iter().map(|v| v.to_bits())).chain([
        violation.to_bits(),
        pcg_iterations as u64,
        pcg_residual.to_bits(),
    ]);
    let sum = checksum(bits);
    println!(
        "{{\"case\": \"{case}\", \"threads\": \"{}\", \"n\": {n}, \"reduce_s\": {reduce_s:.6}, \"factor_s\": {factor_s:.6}, \"reduce_peak\": {reduce_peak}, \"factor_peak\": {factor_peak}, \"rounds\": {rounds}, \"outer\": {outer}, \"certified\": {}, \"refuted\": {}, \"unsettled\": {}, \"violation\": {violation:e}, \"pcg\": {pcg_iterations}, \"pcg_residual\": {pcg_residual:e}, \"pcg_s\": {pcg_s:.6}, \"checksum\": \"{sum:016x}\"}}",
        args[2], outcomes[0], outcomes[1], outcomes[2]
    );
}
