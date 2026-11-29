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

/// What a reduction reports, before it is factored.
struct Reduction {
    outcomes: [usize; 3],
    violation: f64,
    factor: Box<dyn FnOnce(Config, Threads) -> ApproxInverse<f64>>,
}

fn summary<'c>(clamps: impl Iterator<Item = approx_chol::Clamped<'c>>) -> ([usize; 3], f64) {
    let (mut outcomes, mut violation) = ([0; 3], 0.0f64);
    for c in clamps {
        let clamp = c.clamp();
        let k = match clamp.scaling {
            ScalingOutcome::Certified => 0,
            ScalingOutcome::Refuted => 1,
            ScalingOutcome::Unsettled => 2,
        };
        outcomes[k] += 1;
        violation = violation.max(clamp.violation);
    }
    (outcomes, violation)
}

fn of_complement(c: Complement<f64>) -> Reduction {
    let (outcomes, violation) = summary(c.clamps());
    Reduction {
        outcomes,
        violation,
        factor: Box::new(move |config, threads| c.factor(config, threads)),
    }
}

fn of_sgdd(s: Sgdd<f64>) -> Reduction {
    let (outcomes, violation) = summary(s.clamps());
    Reduction {
        outcomes,
        violation,
        factor: Box::new(move |config, threads| s.factor(config, threads)),
    }
}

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
            let side = d.side.expect("a complement block");
            of_complement(
                Complement::reduce_onto(d.view(), side, policy, threads).expect("reduces"),
            )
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
        factor,
    } = reduction;
    let start = Instant::now();
    let (inverse, factor_peak) = peak::peak_while(|| factor(Config::default(), threads));
    let factor_s = start.elapsed().as_secs_f64();
    let n = inverse.n();
    let mut x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
    inverse.apply(&mut x[..], threads).expect("applies");
    let bits = x.iter().map(|v| v.to_bits()).chain([violation.to_bits()]);
    let sum = checksum(bits);
    println!(
        "{{\"case\": \"{case}\", \"threads\": \"{}\", \"n\": {n}, \"reduce_s\": {reduce_s:.6}, \"factor_s\": {factor_s:.6}, \"reduce_peak\": {reduce_peak}, \"factor_peak\": {factor_peak}, \"rounds\": {rounds}, \"outer\": {outer}, \"certified\": {}, \"refuted\": {}, \"unsettled\": {}, \"violation\": {violation:e}, \"checksum\": \"{sum:016x}\"}}",
        args[2], outcomes[0], outcomes[1], outcomes[2]
    );
}
