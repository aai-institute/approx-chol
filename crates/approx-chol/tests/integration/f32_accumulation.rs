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

/// Paths or stars onto the kept vertices; a running `f32` sum of their equal shares is off by `1e-4` here, by `1e-2` at `10^6`.
const DEGREE: usize = 10_000;

/// Far above `f32`'s rounding of one share and one solve, far below a running sum's drift.
const TOLERANCE: f64 = 2e-6;

/// Past what a ground or link of about one makes of a few roundings of a hub's entry, up to `10⁵`; a hub's drift is off by more than one.
const WEAKLY_HELD: f64 = 0.1;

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
    let rounding = f64::from(f32::EPSILON) * degree as f64;
    assert_solves_as(&narrow, &wide, &b, rounding);
}

/// `narrow` solves `b` within `tolerance` of `wide`, and bit for bit alike on one thread, reloaded, and beside other columns, each of which solves as alone.
fn assert_solves_as(narrow: &ApproxInverse<f32>, wide: &ApproxInverse, b: &[f32], tolerance: f64) {
    let x = narrow.solve(b).unwrap();
    let off = max_abs_diff(&cast_all(&x), &wide.solve(&cast_all(b)).unwrap());
    assert!(off < tolerance, "off by {off:.3e}");
    assert_eq!(narrow.solve_at(b, Threads::ONE).unwrap(), x);
    let columns: [Vec<f32>; 3] = [
        b.to_vec(),
        b.iter().map(|b| -0.7 * b).collect(),
        (0..b.len())
            .map(|v| if v == 5 { 3.0 } else { 0.0 })
            .collect(),
    ];
    let mut rows: Vec<[f32; 3]> = (0..b.len())
        .map(|v| std::array::from_fn(|k| columns[k][v]))
        .collect();
    narrow.apply(&mut rows[..], Threads::ONE).unwrap();
    for (k, column) in columns.iter().enumerate() {
        let alone = narrow.solve(column).unwrap();
        assert!(rows.iter().zip(&alone).all(|(row, x)| row[k] == *x));
    }
    #[cfg(feature = "serde")]
    {
        let saved = postcard::to_stdvec(narrow).unwrap();
        let loaded: ApproxInverse<f32> = postcard::from_bytes(&saved).unwrap();
        assert_eq!(loaded.solve(b).unwrap(), x);
    }
}

/// Workers each at one of one or two hub firms and one of the others, 0.7 entering at each and leaving at its hub, the complement dense or sampled: the hubs' rounding flows to the pinned firm, and must not to a light one (#687, #689). The last firm's `f` is one, or past `1/√ε`.
#[rstest]
fn a_solve_beside_a_hub_does_not_drift(
    #[values(400, Config::default().exact_max_dim)] exact_max_dim: usize,
    // One leaf of the elimination, and several.
    #[values(32_000, 320_000)] workers: usize,
    #[values(1.0, 1.0 / 8192.0)] last: f32,
    #[values(1, 2)] hubs: usize,
) {
    let panel = HubPanel::sharing(workers, hubs);
    let value = |firm| if firm == 301 { -last } else { -1.0 };
    let y: Vec<f32> = panel.firm.iter().map(|&firm| value(firm)).collect();
    panel.solves(&y, exact_max_dim, 1e-3);
}

/// The same workers, one observation repeated with the opposite sign: it grounds its worker and firm, a hub or a light one, no firm is pinned, and all of the hubs' rounding would leave through that one ground (#689), if the reduction keeps it (#695).
#[rstest]
fn a_grounded_solve_beside_a_hub_does_not_drift(
    // One leaf of the elimination, and several.
    #[values(32_000, 320_000)] workers: usize,
    #[values(1, 2)] hubs: usize,
    #[values(0, 1)] repeated: usize,
) {
    let mut panel = HubPanel::sharing(workers, hubs);
    let mut y = vec![-1.0f32; panel.firm.len()];
    panel.worker.push(panel.worker[repeated]);
    panel.firm.push(panel.firm[repeated]);
    y.push(1.0);
    panel.solves(&y, 400, WEAKLY_HELD);
}

/// Two panels joined by one worker, each with a hub: the block floats and pins one hub, and what the other's sum drifts crosses that one worker's link (#689).
#[rstest]
fn a_solve_across_a_weak_link_does_not_drift(
    #[values(400, Config::default().exact_max_dim)] exact_max_dim: usize,
    // One leaf of the elimination, and several.
    #[values(32_000, 320_000)] workers: usize,
) {
    let mut panel = HubPanel::new(workers, |w| {
        let first = w / (workers / 2) * 151;
        [first, first + 1 + w % 150]
    });
    panel.worker.push(0);
    panel.firm.push(151 + 1);
    let y = vec![-1.0; panel.firm.len()];
    panel.solves(&y, exact_max_dim, WEAKLY_HELD);
}

/// Workers at two of 302 firms each, and a `b` of 0.7 that enters at each and leaves at its first.
struct HubPanel {
    worker: Vec<u32>,
    firm: Vec<u32>,
    b: Vec<f32>,
}

impl HubPanel {
    fn new(workers: usize, firms: impl Fn(usize) -> [usize; 2]) -> Self {
        let mut staff = [0; 302];
        (0..workers).for_each(|w| staff[firms(w)[0]] += 1);
        let mut b = vec![0.7f32; workers];
        b.extend(staff.map(|staff| -0.7 * staff as f32));
        Self {
            worker: (0..2 * workers as u32).map(|k| k / 2).collect(),
            firm: (0..workers).flat_map(firms).map(|f| f as u32).collect(),
            b,
        }
    }

    /// Each worker at one of the first `hubs` firms and one of the others.
    fn sharing(workers: usize, hubs: usize) -> Self {
        let others = 302 - hubs;
        Self::new(workers, |w| [w / others % hubs, hubs + w % others])
    }

    fn factor<T: Real>(&self, y: &[T], exact_max_dim: usize) -> ApproxInverse<T> {
        let config = Config {
            exact_max_dim,
            ..Config::default()
        };
        let gram = BipartiteFactorWidth2::new(
            FactorWidth1::new(self.b.len() - 302, &self.worker).unwrap(),
            FactorWidth1::valued(302, &self.firm, y).unwrap(),
        );
        factorize_with(gram.unwrap(), config, ScalingPolicy::default()).unwrap()
    }

    /// The `f32` factor's solution within `tolerance` of the `f64` one's, the firms' columns valued `y`.
    fn solves(&self, y: &[f32], exact_max_dim: usize, tolerance: f64) {
        let narrow = self.factor(y, exact_max_dim);
        let wide = self.factor(&cast_all(y), exact_max_dim);
        assert_solves_as(&narrow, &wide, &self.b, tolerance);
    }
}

/// A path whose first edge is far lighter than the rest: a pin at its light end takes the others' rounding through that edge, which moves it by far more than the solution (#691).
#[rstest]
fn a_solve_beside_a_light_vertex_does_not_drift(#[values(1e-10, 1e-14)] light: f32) {
    let n = 200;
    let (u, v): (Vec<u32>, Vec<u32>) = (1..n as u32).map(|v| (v - 1, v)).unzip();
    let mut weights = vec![0.7f32; n - 1];
    weights[0] = light;
    let wide: Vec<f64> = cast_all(&weights);
    let config = Config::default();
    let narrow = Laplacian::weighted(n, &u, &v, &weights).unwrap();
    let narrow: ApproxInverse<f32> =
        factorize_with(narrow, config, ScalingPolicy::default()).unwrap();
    let wide = Laplacian::weighted(n, &u, &v, &wide).unwrap();
    let wide: ApproxInverse = factorize_with(wide, config, ScalingPolicy::default()).unwrap();
    // What enters at `v ≤ 99` leaves at `v + 99`: balanced exactly, though its partial sums round. Nothing enters at the light end, so its edge carries no flow.
    let at = |v: usize| (v as f32).sqrt() / 10.0;
    let b: Vec<f32> = (0..n)
        .map(|v| match v {
            0 | 199 => 0.0,
            1..100 => at(v),
            _ => -at(v - 99),
        })
        .collect();
    let x = narrow.solve(&b).unwrap();
    let wide = wide.solve(&cast_all(&b)).unwrap();
    let largest = wide.iter().fold(0.0, |most: f64, x| most.max(x.abs()));
    let off = max_abs_diff(&cast_all(&x), &wide) / largest;
    assert!(off < 1e-5, "off by {off:.3e}");
}
