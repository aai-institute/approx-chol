//! PROTOTYPE(#581): one within pair block, replayed as within factors it, then applied; one JSON line.
//!
//! `subst_probe <dump> <threads>`: the block a within build wrote under `PROBE_DUMP_DIR` (#561's `ACDUMP01`), reduced, formed and factored under within's default local-solver config in a pool of `threads`, then applied with `Threads::All` there, as within's Schwarz hands a lone large subdomain every thread. The arm is `PROBE_SUBST` (`serial`, `dep`, `level`).
#![allow(unsafe_code, clippy::cast_precision_loss)]

#[path = "../benches/common/peak.rs"]
mod peak;

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Instant;

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Side};
use approx_chol::{
    Complement, Config, CoverSurplus, FrustratedRoute, Sampling, ScalingPolicy, SchurMode, Threads,
};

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
        ) -> FactorWidth1<'d, f64> {
            match values {
                Some(v) => FactorWidth1::valued(n, rows, v),
                None => FactorWidth1::new(n, rows),
            }
            .expect("a side")
        }
        let left = side(self.n_left, &self.a, &self.x);
        let right = side(self.n_right, &self.b, &self.y);
        match &self.s {
            Some(s) => BipartiteFactorWidth2::scaled(left, right, s),
            None => BipartiteFactorWidth2::new(left, right),
        }
        .expect("a bipartite factor")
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

/// `run`'s result and its phase record: wall seconds, instructions, peak bytes.
fn phase<R>(run: impl FnOnce() -> R) -> (R, (f64, u64, usize)) {
    let (i0, t0) = (instructions(), Instant::now());
    let (result, peak) = peak::peak_while(run);
    (
        result,
        (t0.elapsed().as_secs_f64(), instructions() - i0, peak),
    )
}

/// FNV-1a over the bits of every value.
fn checksum(values: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for byte in v.to_le_bytes() {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Within's default `LocalSolverConfig` as approx-chol's `Config` (AC2, approximate complement, dense to 24).
fn within_config() -> Config {
    let copies = |k| Sampling::CliqueTree {
        copies: NonZeroU32::new(k).expect("positive"),
    };
    Config {
        seed: 0,
        sampling: copies(2),
        frustrated: FrustratedRoute::Cover(CoverSurplus::Auto),
        exact_max_dim: 24,
        complement: SchurMode::Approximate {
            sampling: copies(1),
        },
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (path, threads) = (&args[1], args[2].parse::<usize>().expect("threads"));
    let applies: usize = (std::env::var("PROBE_APPLIES").ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(21);
    let arm = std::env::var("PROBE_SUBST").unwrap_or_else(|_| "dep".into());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("a pool");
    let dump = Dump::read(path);
    let policy = ScalingPolicy::new(1e-9, 2048).expect("within's policy");
    pool.install(|| {
        let (inverse, setup) = phase(|| {
            match dump.side {
                Some(side) => Complement::reduce_onto(dump.view(), side, policy, Threads::All)
                    .expect("reduces")
                    .form(within_config(), Threads::All)
                    .factor(Threads::All),
                // A kept pair, as within factors it: reduced, then factored.
                None => approx_chol::Sgdd::reduce(dump.view(), policy, Threads::All)
                    .expect("reduces")
                    .factor(within_config(), Threads::All),
            }
        });
        let n = inverse.n();
        let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin()).collect();
        // The first apply builds the transposed copy, on the parallel arm.
        let mut x = b.clone();
        let ((), first) = phase(|| inverse.apply(&mut x[..], Threads::All).expect("applies"));
        let sum = checksum(x.iter().map(|v| v.to_bits()));
        let mut times = Vec::with_capacity(applies);
        let ((), steady) = phase(|| {
            for _ in 0..applies {
                let mut x = b.clone();
                let t = Instant::now();
                inverse.apply(&mut x[..], Threads::All).expect("applies");
                times.push(t.elapsed().as_secs_f64());
                assert_eq!(checksum(x.iter().map(|v| v.to_bits())), sum, "an apply's bits");
            }
        });
        times.sort_by(f64::total_cmp);
        let ms = |q: usize| times[q] * 1e3;
        let case = std::path::Path::new(path)
            .iter()
            .rev()
            .take(2)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|s| s.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let record = |(wall, ins, peak): (f64, u64, usize)| {
            format!("{{\"wall_s\": {wall:.6}, \"instructions\": {ins}, \"peak_bytes\": {peak}}}")
        };
        println!(
            "{{\"case\": \"{case}\", \"threads\": {threads}, \"arm\": \"{arm}\", \"n\": {n}, \"nnz\": {}, \"checksum\": \"{sum:016x}\", \"apply_ms\": {:.4}, \"apply_ms_min\": {:.4}, \"apply_ms_max\": {:.4}, \"phases\": {{\"setup\": {}, \"first_apply\": {}, \"applies\": {}}}}}",
            inverse.nnz(),
            ms(applies / 2),
            ms(0),
            ms(applies - 1),
            record(setup),
            record(first),
            record(steady),
        );
    });
    let _ = NonZeroUsize::MIN;
}
