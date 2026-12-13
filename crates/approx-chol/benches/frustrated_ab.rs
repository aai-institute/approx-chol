//! Each frustrated arm on each fixture: PCG iterations, `nnz(L)`, work and the build's peak memory.

#[path = "common/csr.rs"]
#[allow(
    dead_code,
    reason = "frustrated fixtures are signed, never a Laplacian"
)]
mod csr;
#[path = "common/frustrated.rs"]
mod frustrated;
#[path = "common/panel.rs"]
#[allow(dead_code, reason = "the frustrated fixtures draw only slope panels")]
mod panel;
#[path = "../tests/integration/common/pcg.rs"]
#[allow(dead_code, reason = "the bench reads only the iteration count")]
mod pcg;
#[path = "common/peak.rs"]
mod peak;

use approx_chol::{Config, Threads};
use frustrated::{arms, fixtures, Fixture};
use pcg::pcg_iterations;
use peak::peak_while;

/// Vertices per fixture, unless `FRUSTRATED_AB_N` says otherwise.
const N: usize = 100_000;
const SEEDS: u64 = 5;
const TOLERANCE: f64 = 1e-8;
const MAX_ITERATIONS: usize = 2000;

fn median(mut values: Vec<usize>) -> usize {
    values.sort_unstable();
    values[values.len() / 2]
}

/// One arm's line: medians over the seeds, and the largest peak.
fn measure(name: &str, fixture: &Fixture, b: &[f64], arm: &str, config: Config) -> String {
    let nnz_a = fixture.nnz();
    let (mut iterations, mut nnz, mut work, mut peak) = (vec![], vec![], vec![], 0);
    for seed in 0..SEEDS {
        let (factor, bytes) = peak_while(|| fixture.factor(Config { seed, ..config }));
        peak = peak.max(bytes);
        let precondition = |r: &[f64]| {
            let mut z = r.to_vec();
            factor.apply(&mut z, Threads::All).expect("applies");
            z
        };
        let apply = |x: &[f64]| fixture.apply(x);
        let taken = pcg_iterations(apply, precondition, b, TOLERANCE, MAX_ITERATIONS);
        let taken = taken.unwrap_or(usize::MAX);
        let entries = factor.nnz();
        assert!(entries > 0, "a factor stores entries");
        iterations.push(taken);
        nnz.push(entries);
        work.push(taken.saturating_mul(entries + nnz_a));
    }
    let shown = |v: usize| match v {
        usize::MAX => "-".to_string(),
        v => v.to_string(),
    };
    format!(
        "{name}\t{arm}\t{}\t{}\t{nnz_a}\t{}\t{peak}",
        shown(median(iterations)),
        median(nnz),
        shown(median(work))
    )
}

fn main() {
    let n = std::env::var("FRUSTRATED_AB_N").map_or(N, |n| n.parse().expect("a vertex count"));
    println!("FRUSTRATED_AB n={n} seeds={SEEDS} tolerance={TOLERANCE:e} max={MAX_ITERATIONS}");
    println!("fixture\tarm\titerations\tnnz_L\tnnz_A\twork\tpeak_bytes");
    for (name, fixture) in fixtures(n) {
        let want: Vec<f64> = (0..fixture.n())
            .map(|i| ((7 * i + 3) as f64).sin())
            .collect();
        let b = fixture.apply(&want);
        for (arm, config) in arms() {
            println!("{}", measure(&name, &fixture, &b, &arm, config));
        }
    }
}
