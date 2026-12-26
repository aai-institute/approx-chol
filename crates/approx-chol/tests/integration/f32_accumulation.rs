//! Kept vertices joined or grounded through many eliminated ones: nothing is sampled, so an `f32` factor owes the solution to `f32`'s rounding, whatever the degree (#631).

use approx_chol::input::{BipartiteFactorWidth2, FactorWidth1, Input, Laplacian};
use approx_chol::{ApproxInverse, Config, FrustratedRoute, Real, ScalingPolicy, Threads};
use rstest::rstest;

use crate::common::build::factorize_with;
use crate::common::dense_residual::max_abs_diff;
use crate::common::entry::{cast_all, csr_factor};
use crate::common::graph::{Edge, Graph};
use crate::common::solve::Solve;
use crate::common::sparse::Sparse;
use crate::common::threads::BUDGETS;

/// Paths or stars onto the kept vertices; a running `f32` sum of their equal shares is off by `1e-4` here, by `1e-2` at `10^6`.
const DEGREE: usize = 10_000;

/// Far above `f32`'s rounding of one share and one solve, far below a running sum's drift.
const TOLERANCE: f64 = 2e-6;

/// Not dyadic, as a running `f32` sum of shares of `0.5²/2` would be exact.
const S: f32 = 0.45;

/// `x[kept]·b[kept]` for a `b` of zeros but on the kept vertices, the last ones: no solve sums the eliminated right-hand side.
fn energy<'a>(input: impl Into<Input<'a, f32, u32>>, config: Config, kept: &[f32]) -> f64 {
    let factor: ApproxInverse<f32> =
        factorize_with(input, config, ScalingPolicy::default()).unwrap();
    let eliminated = factor.n() - kept.len();
    let mut b = vec![0.0; eliminated];
    b.extend(kept);
    let x = factor.solve(&b).unwrap();
    (x[eliminated..].iter().zip(kept))
        .map(|(&x, &b)| f64::from(x) * f64::from(b))
        .sum()
}

fn assert_near(observed: f64, exact: f64) {
    let error = observed / exact - 1.0;
    assert!(error.abs() < TOLERANCE, "relative error {error:.3e}");
}

/// `DEGREE` paths between two kept vertices, each through `interior` others: at 1 the pivots taken first stage every edge the pair sums, at 2 the graph holds half its fill as duplicates that the last star merges.
#[rstest]
fn a_laplacians_merged_fill_does_not_drift(#[values(1, 2)] interior: usize) {
    let w = 0.2f32;
    let kept = DEGREE * interior;
    let (u, v): (Vec<u32>, Vec<u32>) = (0..DEGREE)
        .flat_map(|path| {
            let at = move |step: usize| match step {
                0 => kept,
                step if step > interior => kept + 1,
                step => path * interior + step - 1,
            };
            (0..=interior).map(move |step| (at(step) as u32, at(step + 1) as u32))
        })
        .unzip();
    let weights = vec![w; u.len()];
    let graph = Laplacian::weighted(kept + 2, &u, &v, &weights).unwrap();
    let observed = energy(graph, Config::default(), &[1.0, -1.0]);
    let resistance = (interior + 1) as f64 / f64::from(w);
    assert_near(observed, resistance / DEGREE as f64);
}

/// Each eliminated vertex holds one column to the kept vertex and one alone, its ground.
#[test]
fn a_complements_ground_does_not_drift() {
    let left: Vec<u32> = (0..DEGREE as u32).flat_map(|e| [e, e]).collect();
    let right = vec![0u32; left.len()];
    let ones = vec![1.0; left.len()];
    let on_kept = [1.0, 0.0].repeat(DEGREE);
    let scale = vec![S; left.len()];
    let gram = BipartiteFactorWidth2::scaled(
        FactorWidth1::valued(DEGREE, &left, &ones).unwrap(),
        FactorWidth1::valued(1, &right, &on_kept).unwrap(),
        &scale,
    )
    .unwrap();
    let observed = energy(gram, Config::default(), &[1.0]);
    assert_near(observed, 2.0 / (DEGREE as f64 * f64::from(S).powi(2)));
}

/// Each eliminated vertex joins the kept hub to one of `partners`, every other one with the opposite sign: a pair's shares cancel and ground both ends, `S` the diagonal they leave. One partner's pair sums many shares, many partners' pairs each ground the hub.
#[rstest]
fn a_frustrated_blocks_cancelled_shares_do_not_drift(
    #[values(FrustratedRoute::Signed, Config::default().frustrated)] frustrated: FrustratedRoute,
    #[values(Config::default(), Sparse::AcExactComplement.config(), Sparse::AcComplementAc.config())]
    config: Config,
    #[values(1, DEGREE / 2)] partners: usize,
) {
    let config = Config {
        frustrated,
        ..config
    };
    // Between its partners, so it is the lower end of half its pairs and the upper of the rest.
    let hub = partners / 2;
    let partner = |e: usize| e / 2 % partners;
    let (left, right): (Vec<u32>, Vec<u32>) = (0..DEGREE)
        .map(|e| (partner(e) + usize::from(partner(e) >= hub), e as u32))
        .flat_map(|(k, e)| [(e, hub as u32), (e, k as u32)])
        .unzip();
    let x = vec![S; left.len()];
    let y = [-S, -S, -S, S].repeat(DEGREE / 2);
    let gram = BipartiteFactorWidth2::new(
        FactorWidth1::valued(DEGREE, &left, &x).unwrap(),
        FactorWidth1::valued(1 + partners, &right, &y).unwrap(),
    )
    .unwrap();
    let mut kept = vec![0.0; 1 + partners];
    kept[hub] = 1.0;
    let truth = 2.0 / (DEGREE as f64 * f64::from(S).powi(2));
    assert_near(energy(gram, config, &kept), truth);
}

/// A chorded cycle, a hub on its every vertex, solved for a unit entering at each and leaving at the hub: the hub's sum cancels `−degree`, so what it drifts by spreads over the graph. The weights and their sums are exact in `f32`, so the `f64` factor samples alike, and `f32` owes its solution to the rounding of `b`'s largest entry, whatever the degree (#654).
#[rstest]
#[case::folded(false, Config::default())]
#[case::cover(true, Config::default())]
#[case::signed(true, Config { frustrated: FrustratedRoute::Signed, ..Config::default() })]
fn a_solves_sum_onto_a_hub_does_not_drift(
    #[case] frustrated: bool,
    #[case] config: Config,
    #[values(DEGREE, 10 * DEGREE)] degree: usize,
) {
    let edges = (0..degree).flat_map(|v| {
        // Every thousandth chord is positive.
        let chord = Edge {
            positive: frustrated && v % 1000 == 0,
            ..Edge::negative(v, (v + 137) % degree, 0.25)
        };
        let ring = Edge::negative(v, (v + 1) % degree, 0.25);
        [ring, chord, Edge::negative(v, degree, 0.25)]
    });
    let graph = Graph::new(degree + 1, edges.collect());
    let narrow: ApproxInverse<f32> = csr_factor(&graph, config);
    let wide: ApproxInverse = csr_factor(&graph, config);
    let mut b = vec![1.0f32; degree];
    b.push(-(degree as f32));
    let x = narrow.solve(&b).unwrap();
    let off = max_abs_diff(&cast_all(&x), &wide.solve(&cast_all(&b)).unwrap());
    let rounding = f64::from(f32::EPSILON) * degree as f64;
    assert!(off < rounding, "off by {off:.3e}");

    // Each column bit for bit as alone: `b`, `b` scaled and turned, and one entry.
    let columns: [Vec<f32>; 3] = [
        b.clone(),
        b.iter().map(|b| -0.7 * b).collect(),
        (0..=degree)
            .map(|v| if v == 5 { 3.0 } else { 0.0 })
            .collect(),
    ];
    let mut rows: Vec<[f32; 3]> = (0..=degree)
        .map(|v| std::array::from_fn(|k| columns[k][v]))
        .collect();
    narrow.apply(&mut rows[..], Threads::ONE).unwrap();
    for (k, column) in columns.iter().enumerate() {
        let alone = narrow.solve(column).unwrap();
        assert!(rows.iter().zip(&alone).all(|(row, x)| row[k] == *x));
    }
    #[cfg(feature = "serde")]
    {
        let saved = postcard::to_stdvec(&narrow).unwrap();
        let loaded: ApproxInverse<f32> = postcard::from_bytes(&saved).unwrap();
        assert_eq!(loaded.solve(&b).unwrap(), x);
    }
}

/// Workers each at one of two hub firms and one of 3,000 others, 0.7 entering at each and leaving at its hub, the complement exact and dense: the elimination's sum onto a hub cancels its own right-hand side, whether in one leaf or in several under any threads (#687).
#[rstest]
#[case::one_leaf(32_000)]
#[case::several_leaves(320_000)]
fn an_eliminations_sum_onto_a_hub_does_not_drift(#[case] workers: u32) {
    let config = Config {
        exact_max_dim: 4000,
        ..Config::default()
    };
    let worker: Vec<u32> = (0..workers).flat_map(|w| [w, w]).collect();
    let hub = |w: u32| w / 3000 % 2;
    let firm: Vec<u32> = (0..workers).flat_map(|w| [hub(w), 2 + w % 3000]).collect();
    let narrow: ApproxInverse<f32> = panel(&worker, &firm, config);
    let wide: ApproxInverse = panel(&worker, &firm, config);
    let mut b = vec![0.7f32; workers as usize];
    b.resize(workers as usize + 3002, 0.0);
    for at in [0, 1] {
        let staff = (0..workers).filter(|&w| hub(w) == at).count();
        b[(workers + at) as usize] = 0.7 * staff as f32;
    }
    let x = narrow.solve(&b).unwrap();
    let off = max_abs_diff(&cast_all(&x), &wide.solve(&cast_all(&b)).unwrap());
    let rounding = f64::from(f32::EPSILON) * f64::from(workers);
    assert!(off < rounding, "off by {off:.3e}");

    let turned: Vec<f32> = b.iter().map(|b| -0.3 * b).collect();
    let pairs =
        |a: &[f32], b: &[f32]| -> Vec<_> { a.iter().zip(b).map(|(&a, &b)| [a, b]).collect() };
    let alone = pairs(&x, &narrow.solve(&turned).unwrap());
    for threads in BUDGETS {
        let mut both = pairs(&b, &turned);
        narrow.apply(&mut both[..], threads).unwrap();
        assert!(both == alone, "{threads:?}");
    }
    #[cfg(feature = "serde")]
    {
        let saved = postcard::to_stdvec(&narrow).unwrap();
        let loaded: ApproxInverse<f32> = postcard::from_bytes(&saved).unwrap();
        assert_eq!(loaded.solve(&b).unwrap(), x);
    }
}

fn panel<T: Real>(worker: &[u32], firm: &[u32], config: Config) -> ApproxInverse<T> {
    let n = |ids: &[u32]| ids.iter().max().unwrap() + 1;
    let workers = FactorWidth1::new(n(worker) as usize, worker).unwrap();
    let firms = FactorWidth1::new(n(firm) as usize, firm).unwrap();
    let gram = BipartiteFactorWidth2::new(workers, firms).unwrap();
    factorize_with(gram, config, ScalingPolicy::default()).unwrap()
}
