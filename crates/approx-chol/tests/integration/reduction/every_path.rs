//! One ground on a hub, met on every path the reduction takes: a direct solve keeps it on each, but for the one limit stated here.

use crate::common::build::factorize_with;
use approx_chol::input::FactorWidth2;
use approx_chol::{ApproxInverse, Config, Real, Threads};
use rstest::rstest;

use crate::common::lcg::Lcg;
use crate::common::pcg::pcg_iterations;
use crate::common::scaling::tight;
use crate::common::solve::Solve;

/// How the block that holds the ground is scaled and signed.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    /// Dominant as given.
    Given,
    /// Scaled by its columns' null vector.
    Null,
    /// A cycle misses by 1e-6, so no null vector: scaled by iteration.
    Iterated,
    /// A weak column closes an odd cycle.
    Frustrated,
}

/// What states the ground, of energy `GROUND`.
#[derive(Clone, Copy, Debug)]
enum Column {
    OneEnded,
    /// Against the sign of its cell, a quarter of the weight states the same energy.
    Cancelling,
}

/// 1e-13 of the hub's row: past its band of no entry, far within that of its 10⁴.
const GROUND: f64 = 1e-9;

/// The factor of the Gram of `columns` for a direct solve.
fn factor<T: Real>(n: usize, columns: &[(u32, u32, T, T)]) -> ApproxInverse<T> {
    let (a, b): (Vec<_>, Vec<_>) = columns.iter().map(|c| (c.0, c.1)).unzip();
    let (x, y): (Vec<_>, Vec<_>) = columns.iter().map(|c| (c.2, c.3)).unzip();
    let gram = FactorWidth2::new(n, (&a, &x), (&b, &y)).unwrap();
    factorize_with(gram, Config::default(), tight()).unwrap()
}

/// `x_hub` of `A x = e_hub` over its exact value, on a hub of 10⁴ leaves joined in pairs.
fn hub(path: Path, column: Column) -> f64 {
    let leaves = 10_000u32;
    let z = |i: u32| match path {
        Path::Null | Path::Iterated => 0.5 + (f64::from(i) * 0.618_034).fract(),
        Path::Given | Path::Frustrated => 1.0,
    };
    let edge = |i, j, w: f64, s: f64| (i, j, w / z(i), s * w / z(j));
    let mut v: Vec<_> = (1..=leaves).map(|l| edge(0, l, 1.0, -1.0)).collect();
    v.extend((1..leaves).step_by(2).map(|l| match path {
        Path::Iterated if l == 1 => edge(l, l + 1, 1.0, -(1.0 + 1e-6)),
        _ => edge(l, l + 1, 1.0, -1.0),
    }));
    v.push(match column {
        Column::OneEnded => (0, 1, GROUND.sqrt() / z(0), 0.0),
        Column::Cancelling => edge(0, 1, GROUND.sqrt() / 2.0, 1.0),
    });
    if path == Path::Frustrated {
        v.push(edge(2, 3, (GROUND * 1e-4).sqrt(), 1.0));
    }
    let mut e = vec![0.0; leaves as usize + 1];
    e[0] = 1.0;
    factor(e.len(), &v).solve_at(&e, Threads::ONE).unwrap()[0] * GROUND / z(0).powi(2)
}

#[rstest]
#[case::given(Path::Given, Column::OneEnded)]
#[case::given_cancelling(Path::Given, Column::Cancelling)]
#[case::null(Path::Null, Column::OneEnded)]
#[case::null_cancelling(Path::Null, Column::Cancelling)]
#[case::iterated(Path::Iterated, Column::OneEnded)]
#[case::iterated_cancelling(Path::Iterated, Column::Cancelling)]
#[case::frustrated(Path::Frustrated, Column::OneEnded)]
fn a_stated_ground_is_kept(#[case] path: Path, #[case] column: Column) {
    let ratio = hub(path, column);
    assert!((ratio - 1.0).abs() <= 1e-2, "{ratio}");
}

/// In `f32` the singular band is wider than the floor, and a block in it asks its columns too: here a ring of five scaled by iteration, its ground `3ε` of the trace.
#[test]
fn a_stated_ground_in_the_singular_band_is_kept_in_f32() {
    let ground = 30.0 * f32::EPSILON;
    let z = |i: u32| 0.5 + (i as f32 * 0.618_034).fract();
    let mut v: Vec<_> = (0..5)
        .map(|i| (i, (i + 1) % 5, 1.0 / z(i), -1.0 / z((i + 1) % 5)))
        .collect();
    v[4].3 *= 1.0 + 4e-4;
    v.push((0, 1, ground.sqrt() / z(0), 0.0));
    let x = (factor(5, &v).solve_at(&[1.0, 0.0, 0.0, 0.0, 0.0], Threads::ONE)).unwrap();
    let ratio = x[0] * ground / z(0).powi(2);
    assert!((ratio - 1.0).abs() <= 5e-2, "{ratio}");
}

/// The limit: telling a cancelling column from one that frustrates takes a lookup of its cell, which cost more than the ground is worth to a preconditioner (#698, #708).
#[test]
fn a_frustrated_block_loses_the_ground_of_a_cancelling_column() {
    let ratio = hub(Path::Frustrated, Column::Cancelling);
    assert!(ratio > 1.5, "{ratio}: kept, so state it as kept above");
}

/// A wheel whose weights spread over eight decades and whose one cycle misses by 1e-6: scaled by iteration, its `1ᵀM1` is the miss's energy, far below rounding. Grounded at that, its factor answers rounding with the null vector and PCG stalls.
#[test]
fn a_miss_below_rounding_does_not_stall_pcg() {
    let n = 4_000u32;
    for seed in 1..=5 {
        let mut lcg = Lcg(seed);
        let z: Vec<f64> = (0..n).map(|_| 0.5 + lcg.unit()).collect();
        let rim = |i| if i + 1 < n { i + 1 } else { 1 };
        let mut v: Vec<(u32, u32, f64, f64)> = (1..n)
            .flat_map(|i| [(0, i), (i, rim(i))])
            .map(|(i, j)| {
                let w = 10f64.powf(4.0 * lcg.unit() - 2.0);
                (i, j, w / z[i as usize], -w / z[j as usize])
            })
            .collect();
        v.last_mut().unwrap().3 *= 1.0 + 1e-6;
        let factor = factor(n as usize, &v);
        let times = |x: &[f64]| {
            let mut out = vec![0.0; x.len()];
            for &(i, j, p, q) in &v {
                let s = p * x[i as usize] + q * x[j as usize];
                out[i as usize] += p * s;
                out[j as usize] += q * s;
            }
            out
        };
        let rhs = times(&(0..n).map(|_| lcg.unit() - 0.3).collect::<Vec<_>>());
        let steps = pcg_iterations(times, |r| factor.solve(r).unwrap(), &rhs, 1e-10, 200);
        assert!(
            steps.is_some_and(|steps| steps <= 30),
            "seed {seed}: {steps:?}"
        );
    }
}
