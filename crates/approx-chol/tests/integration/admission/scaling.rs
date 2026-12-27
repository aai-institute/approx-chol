use crate::common;
use crate::common::build::{factorize_complement, factorize_with, none, Counted};
use crate::common::clamps::Clamps;
use approx_chol::input::{BipartiteFactorWidth2, CsrRef, FactorWidth1, FactorWidth2, Side};
use approx_chol::{
    factorize, ApproxInverse, BuildError, Config, Real, ScaleVector, ScalingOutcome, ScalingPolicy,
    Sgdd, Threads,
};
use num_traits::PrimInt;
use rstest::rstest;

use crate::common::dense::dense;
use crate::common::entry::only;
use crate::common::gram::dense_csr;
use crate::common::graph::{Edge, Graph};
use crate::common::lcg::Lcg;
use crate::common::pcg::{pcg_iterations, relative_residual};
use crate::common::scaling::{congruent, ScaledColumns};
use crate::common::solve::Solve;

use super::{reduce, reduce_with};

/// `D L D` for the graph `edges` on `n` vertices, `D` within `spread` of `I`: GDD by construction, `R = D⁻¹`.
fn dld(
    n: usize,
    edges: &[(usize, usize)],
    spread: f64,
    seed: usize,
) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    // Arithmetic only, no libm: the same bits on every platform.
    let d: Vec<f64> = (0..n)
        .map(|i| 1.0 + spread * (((7919 * i + 104_729 * seed) % 1000) as f64 / 1000.0 - 0.5))
        .collect();
    congruent_laplacian(&d, edges, &vec![1.0; edges.len()], 0.0)
}

/// `D L_w D` with `D` and the weights log-uniform over `[2^-bits, 1)`.
fn weighted_dld(
    n: usize,
    edges: &[(usize, usize)],
    bits: u32,
    seed: u64,
) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let mut lcg = Lcg(seed.wrapping_mul(2_654_435_761).wrapping_add(17));
    let d: Vec<f64> = (0..n).map(|_| log_uniform(&mut lcg, bits)).collect();
    let weights: Vec<f64> = edges.iter().map(|_| log_uniform(&mut lcg, bits)).collect();
    congruent_laplacian(&d, edges, &weights, 0.0)
}

/// Log-uniform over `[2^-bits, 1)`; powers of two come from their bits, so no libm.
fn log_uniform(lcg: &mut Lcg, bits: u32) -> f64 {
    let exponent = (lcg.unit() * f64::from(bits)) as u64 + 1;
    (1.0 + lcg.unit()) * f64::from_bits((1023 - exponent) << 52)
}

/// `D L_w D` with its off-diagonals raised by `1 + η`: off-diagonal `−w_ij (1 + η) d_i d_j`, diagonal `d_i (Σ_j w_ij) d_i`.
fn congruent_laplacian(
    d: &[f64],
    edges: &[(usize, usize)],
    weights: &[f64],
    eta: f64,
) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); d.len()];
    let mut degrees = vec![0.0; d.len()];
    for (&(i, j), &w) in edges.iter().zip(weights) {
        let x = -w * (1.0 + eta);
        rows[i].push((j, x * d[i] * d[j]));
        rows[j].push((i, x * d[j] * d[i]));
        degrees[i] += w;
        degrees[j] += w;
    }
    let (mut row_ptrs, mut columns, mut values) = (vec![0u32], Vec::new(), Vec::new());
    for (i, row) in rows.iter_mut().enumerate() {
        row.push((i, d[i] * degrees[i] * d[i]));
        row.sort_by_key(|&(j, _)| j);
        for &(j, value) in row.iter() {
            columns.push(j as u32);
            values.push(value);
        }
        row_ptrs.push(columns.len() as u32);
    }
    (row_ptrs, columns, values)
}

fn path(n: usize) -> Vec<(usize, usize)> {
    (1..n).map(|i| (i - 1, i)).collect()
}

fn ring(n: usize) -> Vec<(usize, usize)> {
    let mut edges = path(n);
    edges.push((n - 1, 0));
    edges
}

fn grid(k: usize) -> Vec<(usize, usize)> {
    let edges = crate::common::grid::grid(k, k).edges;
    edges.iter().map(|edge| (edge.a, edge.b)).collect()
}

/// A `D L D` path a reduction of 8 steps leaves unsettled: the scaling is the reduction's, whatever `Config` factors it.
#[test]
fn a_reduction_keeps_its_own_scaling_when_factored() {
    let n = 5000;
    let (row_ptrs, columns, values) = dld(n, &path(n), 1.0, 0);
    let csr = CsrRef::new(n, &row_ptrs, &columns, &values).expect("valid shape");
    let outcome = |policy| {
        let factor: ApproxInverse = Sgdd::reduce(csr, policy, Threads::All, none())
            .expect("admitted")
            .factor(Config::default(), Threads::All, none())
            .unwrap();
        let block = only(&factor);
        let unsettled = block.clamp().map(|c| c.scaling) == Some(ScalingOutcome::Unsettled);
        assert_eq!(block.grounding_unproven(), unsettled);
        unsettled
    };
    let tolerance = ScalingPolicy::default().tolerance();
    assert!(outcome(ScalingPolicy::new(tolerance, 8).expect("valid")));
    assert!(!outcome(ScalingPolicy::default()));
}

/// A `D L D` triangle, each entry rounded.
fn rounded_triangle() -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let (b, c) = (8.000_000_000_000_12, 18.000_000_000_000_27);
    let off = -6.000_000_000_000_179;
    let values = vec![2.0, -2.0, -3.0, -2.0, b, off, -3.0, off, c];
    (vec![0, 3, 6, 9], vec![0, 1, 2, 0, 1, 2, 0, 1, 2], values)
}

/// The default budget certifies each: no row short by more than the tolerance, whatever the entries' range or `T`, and a tail whose rows stay far inside dominance.
#[rstest]
#[case::grid(dld(22 * 22, &grid(22), 1e-3, 30))]
#[case::path(dld(5000, &path(5000), 1.0, 0))]
#[case::triangle(rounded_triangle())]
#[case::wide_weights(weighted_dld(30 * 30, &grid(30), 6, 0))]
#[case::dominant_tail(dominant_tail(30, 40, 1e-12, 3e-10))]
fn the_default_policy_certifies_its_tolerance(
    #[case] (row_ptrs, columns, values): (Vec<u32>, Vec<u32>, Vec<f64>),
) {
    let tolerance = ScalingPolicy::default().tolerance();
    let narrow: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    let wide = reduce(&row_ptrs, &columns, &values).expect("admitted");
    let narrow = reduce(&row_ptrs, &columns, &narrow).expect("admitted");
    let clamps = [
        (wide.clamps(), f64::EPSILON),
        (narrow.clamps(), f64::from(f32::EPSILON)),
    ];
    for (clamps, epsilon) in clamps {
        for clamp in clamps {
            let report = (clamp.scaling, clamp.violation);
            assert_eq!(report.0, ScalingOutcome::Certified, "{report:?}");
            assert!(report.1 <= tolerance + 64.0 * epsilon, "{report:?}");
        }
    }
}

/// `A = D (L + g e₀e₀ᵀ) D` of a grid, and as `D L D` with one edge's sign flipped, both far nearer singular than the tolerance: `u = D⁻¹1` has energy `g`, or `4` across the flipped edge. The factor of an exact elimination keeps it, so `b = A u` responds by `bᵀA⁻¹b = uᵀb`; the deficits clamped, or the surplus grounded, on their own would each cost a ground's. Across a flipped edge there is enough to pay for the clamps, whose surplus stays whole.
#[rstest]
#[case::grounded(Some(1e-2), 3e-4, false)]
#[case::grounded_f32(Some(1e-1), 3e-4, true)]
#[case::frustrated(None, 1e-3, false)]
fn a_scaling_stopped_early_keeps_the_blocks_energy(
    #[case] ground: Option<f64>,
    #[case] tolerance: f64,
    #[case] narrow: bool,
) {
    let k = 20;
    let mut graph = common::grid::grid(k, k);
    let energy = match ground {
        Some(g) => {
            graph.ground[0] = g;
            g
        }
        None => {
            let middle = graph.n / 2 + k / 2;
            let flipped = (graph.edges.iter_mut()).find(|e| (e.a, e.b) == (middle, middle + 1));
            flipped.expect("an edge").positive = true;
            4.0
        }
    };
    let response = match narrow {
        false => exact_response::<f64>(&graph, tolerance),
        true => exact_response::<f32>(&graph, tolerance),
    };
    let ratio = response / energy;
    assert!((ratio - 1.0).abs() < 0.1, "{ratio}");
}

/// `D`, 1 to 3, for [`congruent`].
fn one_to_three(n: usize) -> Vec<f64> {
    let d = |i: usize| 1.0 + ((7919 * i) % 1000) as f64 / 500.0;
    (0..n).map(d).collect()
}

/// `bᵀM̃⁻¹b` of an exact elimination of `D A D` scaled to `tolerance`, checked to have stopped early, `b = D A 1` its product with `D⁻¹1`.
fn exact_response<T: Real>(graph: &Graph, tolerance: f64) -> f64 {
    let d = one_to_three(graph.n);
    let (row_ptrs, columns, values) = congruent::<T>(graph, &d);
    let csr = CsrRef::new(graph.n, &row_ptrs, &columns, &values).expect("valid shape");
    // The first budget that certifies: with more, the scaling may go on past the tolerance.
    let factor = (0..1000)
        .map(|steps| ScalingPolicy::new(tolerance, steps).expect("valid"))
        .map(|policy| factorize_with(csr, dense(), policy).expect("admitted"))
        .find(|factor| !only(factor).grounding_unproven())
        .expect("certified");
    let clamp = only(&factor).clamp().expect("rows short of dominance");
    assert!(
        clamp.violation > tolerance / 10.0,
        "stopped early: {clamp:?}"
    );
    let b: Vec<T> = (graph.apply(&vec![1.0; graph.n]).iter().zip(&d))
        .map(|(r, d)| T::from(r * d).expect("in range"))
        .collect();
    let x = factor.solve(&b).expect("solves");
    let product = |(b, x): (&T, &T)| b.to_f64().expect("finite") * x.to_f64().expect("finite");
    b.iter().zip(&x).map(product).sum()
}

/// A grid of rows dominant by 1%, ten of them at a fifth of their diagonal: `1ᵀM1 < 0` refutes it, so no energy is there to keep. Grounded by one, the clamped factor answered with the constant mode, at `1e12`.
#[rstest]
fn a_refuted_block_keeps_its_grounds(#[values(128, 0)] max_iterations: usize) {
    let n = 400;
    let (row_ptrs, columns, mut values) = dld(n, &grid(20), 1.0, 0);
    for i in 0..n {
        let row = row_ptrs[i] as usize..row_ptrs[i + 1] as usize;
        let k = row.clone().find(|&k| columns[k] as usize == i);
        values[k.expect("a diagonal")] *= if i % 40 == 10 { 0.2 } else { 1.01 };
    }
    let policy = ScalingPolicy::new(3e-5, max_iterations).expect("valid");
    let factor = reduce_with(&row_ptrs, &columns, &values, policy).expect("admitted");
    let clamp = only(&factor).clamp().expect("clamped");
    assert_eq!(clamp.scaling, ScalingOutcome::Refuted, "{clamp:?}");
    let x = factor.solve(&vec![1.0; n]).expect("solves");
    let peak = x.iter().fold(0.0f64, |peak, x| peak.max(x.abs()));
    assert!(peak < 1e3, "{peak:e}");
}

/// Two `D L D` grids joined by one weak edge, the second grounded at every vertex. The first is near singular, so its rows miss balance by the tolerance and clamp, and the energy that adds is its own: taken out of every ground alike it cost the second grid its grounds, and PCG 119 iterations for 34.
#[rstest]
#[case::strong(1.0, 1e-4)]
#[case::weak(0.1, 1e-6)]
fn a_near_singular_region_leaves_the_grounds_beside_it(#[case] ground: f64, #[case] joint: f64) {
    let grid = common::grid::grid(60, 60);
    let m = grid.n;
    let beside = (grid.edges.iter()).map(|e| Edge::negative(e.a + m, e.b + m, e.weight));
    let mut edges = grid.edges.clone();
    edges.extend(beside.chain([Edge::negative(m - 1, m, joint)]));
    let mut graph = Graph::new(2 * m, edges);
    graph.ground[m..].fill(ground);
    let (row_ptrs, columns, values) = congruent(&graph, &one_to_three(graph.n));
    let csr = CsrRef::new(graph.n, &row_ptrs, &columns, &values).expect("valid shape");
    let factor = factorize_with(csr, Config::default(), ScalingPolicy::default());
    let factor = factor.expect("admitted");
    assert!(only(&factor).clamp().is_some(), "the scaling stopped early");
    let b: Vec<f64> = (0..graph.n).map(|i| (i % 5) as f64 - 2.0).collect();
    let times = |x: &[f64]| times(&row_ptrs, &columns, &values, x);
    let iterations = pcg_iterations(times, |r| factor.solve(r).unwrap(), &b, 1e-8, 1000);
    assert!(iterations.is_some_and(|it| it <= 55), "{iterations:?}");
}

/// A path of three with a clamp and its own surplus, joined by `1e-13` to a grounded pair: the clamp is its region's to pay. Taken from the pair, whose grounds are the smaller, it left the pair singular but for the joint.
#[test]
fn a_clamp_is_paid_in_its_own_region() {
    let ground = [2e-5, -2e-5, 1e-6, 2e-6, 2e-6];
    let weights = [1.0, 1.0, 1e-13, 1.0];
    let edges = (0..4).map(|i| Edge::negative(i, i + 1, weights[i]));
    let mut graph = Graph::new(5, edges.collect());
    graph.ground.copy_from_slice(&ground);
    let (row_ptrs, columns, values) = graph.csr(false);
    let csr = CsrRef::new(5, &row_ptrs, &columns, &values).expect("valid shape");
    let factor = factorize_with(csr, dense(), ScalingPolicy::default()).expect("admitted");
    let x = factor.solve(&[0.0, 0.0, 0.0, 1.0, 1.0]).expect("solves");
    let ratio = x[3] * 2e-6;
    assert!((ratio - 1.0).abs() < 1e-3, "{ratio:e}");
    let x = factor.solve(&[1.0, 1.0, 1.0, 0.0, 0.0]).expect("solves");
    let ratio = x[0] * 1e-6 / 3.0;
    assert!((ratio - 1.0).abs() < 1e-3, "{ratio:e}");
}

/// Hangs a copy of `part` into `graph` at vertex `at`, by an edge from `(vertex, weight)` to its first one, every row of it grounded by `ground`.
fn hang(graph: &mut Graph, part: &Graph, at: usize, (from, joint): (usize, f64), ground: f64) {
    graph.edges.push(Edge::negative(from, at, joint));
    let edges = part.edges.iter();
    (graph.edges).extend(edges.map(|e| Edge::negative(e.a + at, e.b + at, e.weight)));
    graph.ground[at..at + part.n].fill(ground);
}

/// A singular grid with 400 small ones hung from it by weak edges, each grounded over its own two decades under the tolerance. Taken from every ground at one level, the clamps' energy left most of the small grids none, and PCG past 1000 iterations; paid within each it takes 43.
#[test]
fn small_grounds_outlast_the_clamps_of_weakly_joined_regions() {
    let mut lcg = Lcg(11);
    let mut decades = |most: f64| most * 10f64.powf(-2.0 * lcg.unit());
    let core = common::grid::grid(100, 100);
    let hung = common::grid::grid(5, 5);
    let mut graph = Graph::new(core.n + 400 * hung.n, core.edges.clone());
    for k in 0..400 {
        let at = core.n + k * hung.n;
        hang(&mut graph, &hung, at, (k, decades(1e-8)), decades(1e-4));
    }
    let (row_ptrs, columns, values) = congruent(&graph, &one_to_three(graph.n));
    let csr = CsrRef::new(graph.n, &row_ptrs, &columns, &values).expect("valid shape");
    let factor = factorize_with(csr, Config::default(), ScalingPolicy::default());
    let factor = factor.expect("admitted");
    let b: Vec<f64> = (0..graph.n).map(|i| (i % 5) as f64 - 2.0).collect();
    let times = |x: &[f64]| times(&row_ptrs, &columns, &values, x);
    let iterations = pcg_iterations(times, |r| factor.solve(r).unwrap(), &b, 1e-8, 1000);
    assert!(iterations.is_some_and(|it| it <= 65), "{iterations:?}");
}

/// PCG's iterations on `graph`, the more of two: as it stands, its rows within the tolerance, so clamped without a step, and scaled on by the default policy.
fn iterations_as_given(graph: &Graph) -> Option<usize> {
    let (row_ptrs, columns, values) = graph.csr(false);
    let csr = CsrRef::new(graph.n, &row_ptrs, &columns, &values).expect("valid shape");
    let default = ScalingPolicy::default();
    let as_given = ScalingPolicy::new(default.tolerance(), 0).expect("valid");
    let clamped = factorize_with(csr, dense(), as_given).expect("admitted");
    let clamp = only(&clamped).clamp().expect("rows short of dominance");
    assert_eq!(clamp.scaling, ScalingOutcome::Certified, "{clamp:?}");
    let scaled = factorize_with(csr, dense(), default).expect("admitted");
    Some(iterations_with(graph, &clamped)?.max(iterations_with(graph, &scaled)?))
}

fn iterations_with(graph: &Graph, factor: &ApproxInverse) -> Option<usize> {
    let mut lcg = Lcg(7);
    let b: Vec<f64> = (0..graph.n).map(|_| lcg.unit() - 0.5).collect();
    let apply = |x: &[f64]| graph.apply(x);
    pcg_iterations(apply, |r| factor.solve(r).unwrap(), &b, 1e-8, 1000)
}

/// A pair that owes, joined to 1000 grounded vertices by unit edges: through one of them it draws no more than the edge carries. Taking the whole ground of each it met first left every one its own small eigenvalue.
#[test]
fn a_clamp_draws_no_more_than_an_edge_carries() {
    let (arms, heavy) = (1000, 1e8);
    let mut lcg = Lcg(3);
    let mut edges = vec![Edge::negative(0, 1, heavy)];
    edges.extend((0..arms).map(|i| Edge::negative(0, i + 2, 1.0)));
    let mut graph = Graph::new(arms + 2, edges);
    for ground in &mut graph.ground[2..] {
        *ground = 10f64.powf(3.0 * lcg.unit());
    }
    // Under the `Σ g/(1 + g)` the arms hold the pair by, so `A` stays definite.
    graph.ground[..2].fill(-0.35 * arms as f64);
    let iterations = iterations_as_given(&graph);
    assert!(iterations.is_some_and(|it| it <= 12), "{iterations:?}");
}

/// Paths of 100 grounded at the far end, the near one owing and beside a larger ground: the path carries a hundredth of its edges, so the ground beside pays. Paid along the path, stored first, each lost its far ground; so did each whose own vertices hold a little, when any of that counted as near.
#[rstest]
#[case::bare(0.0)]
#[case::noisy(1e-9)]
fn a_clamp_draws_little_from_far_off(#[case] along: f64) {
    let (copies, length) = (16, 100);
    let width = length + 3;
    let mut lcg = Lcg(5);
    let mut graph = Graph::new(copies * width, Vec::new());
    for copy in 0..copies {
        let at = copy * width;
        let near = at + length;
        let path = (at..near).map(|i| Edge::negative(i, i + 1, 1.25));
        graph.edges.extend(path);
        graph.edges.push(Edge::negative(near, near + 1, 32768.0));
        graph.edges.push(Edge::negative(near, near + 2, 1.75));
        if copy > 0 {
            graph.edges.push(Edge::negative(at - 1, near + 2, 1.0));
        }
        graph.ground[at..near].fill_with(|| along * lcg.unit());
        let far = 0.75 * 10f64.powf(-lcg.unit());
        (graph.ground[at], graph.ground[near], graph.ground[near + 2]) = (far, -far, 16.0);
    }
    let iterations = iterations_as_given(&graph);
    assert!(iterations.is_some_and(|it| it <= 12), "{iterations:?}");
}

/// What one clique owes another holds: the 256 edges between them carry it 250 times over, one alone but half. 60 small grounded regions hang on by `1e-8`, and paid for the rest when only one edge counted.
#[test]
fn a_clamp_is_paid_through_all_ways_together() {
    let (side, regions) = (16, 60);
    let hung = common::grid::grid(5, 5);
    let mut lcg = Lcg(9);
    let pairs = (0..2 * side).flat_map(|b| (0..b).map(move |a| (a, b)));
    let weight = |a, b| {
        if (a < side) == (b < side) {
            4096.0
        } else {
            1.984375
        }
    };
    let edges = pairs.map(|(a, b)| Edge::negative(a, b, weight(a, b)));
    let mut graph = Graph::new(2 * side + regions * hung.n, edges.collect());
    graph.ground[..side].fill(-0.125);
    graph.ground[side..2 * side].fill(0.126);
    for k in 0..regions {
        let at = 2 * side + k * hung.n;
        let ground = 1e-6 * 10f64.powf(-lcg.unit());
        hang(&mut graph, &hung, at, (k % side, 1e-8), ground);
    }
    let iterations = iterations_as_given(&graph);
    assert!(iterations.is_some_and(|it| it <= 8), "{iterations:?}");
}

/// A frustrated triangle, definite by its signs, joined by `1e-13` to a pair near singular but for its own ground `3e-5`. The triangle's rows miss by `2e-5`: energy of `|A|`, not of `A`, so the pair's ground is not what pays for it.
#[test]
fn a_frustrated_block_keeps_its_grounds() {
    let (t, p, joint) = (0.50001, -0.99997, -1e-13);
    let a = [
        [1.0, t, t, 0.0, 0.0],
        [t, 1.0, t, 0.0, 0.0],
        [t, t, 1.0, joint, 0.0],
        [0.0, 0.0, joint, 1.0, p],
        [0.0, 0.0, 0.0, p, 1.0],
    ];
    let dense: Vec<Vec<f64>> = a.iter().map(|row| row.to_vec()).collect();
    let (row_ptrs, columns, values) = dense_csr(&dense);
    let factor = reduce(&row_ptrs, &columns, &values).expect("admitted");
    let x = factor.solve(&[0.0, 0.0, 0.0, 1.0, 1.0]).expect("solves");
    let ratio = x[3] * (1.0 + p);
    assert!((ratio - 1.0).abs() < 0.1, "{ratio:e}");
}

/// A singular `D L D`, eliminated exactly, is grounded, not floated: a solve in its range is off by no more than the scaling's tolerance makes it, so a tight one solves directly. Measured `1e-2` and `2e-5`, then `2e-14` at most.
#[rstest]
#[case::grid(grid(22), 22 * 22, ScalingPolicy::default(), 5e-2)]
#[case::path(path(1000), 1000, ScalingPolicy::default(), 5e-2)]
#[case::tight_grid(grid(22), 22 * 22, tight(), 1e-9)]
#[case::tight_path(path(1000), 1000, tight(), 1e-9)]
fn a_scaled_singular_block_solves_in_its_range(
    #[case] edges: Vec<(usize, usize)>,
    #[case] n: usize,
    #[case] policy: ScalingPolicy,
    #[case] most: f64,
) {
    let (row_ptrs, columns, values) = dld(n, &edges, 1.0, 0);
    let csr = CsrRef::new(n, &row_ptrs, &columns, &values).expect("valid shape");
    let factor = factorize_with(csr, dense(), policy).expect("admitted");
    assert!(!only(&factor).floats());
    let times = |x: &[f64]| times(&row_ptrs, &columns, &values, x);
    let b = times(&(0..n).map(|i| (i % 5) as f64 - 2.0).collect::<Vec<_>>());
    let relative = relative_residual(&times(&factor.solve(&b).expect("solves")), &b);
    assert!(relative <= most, "{relative:e}");
}

/// Scaled to rounding, a singular block's `1ᵀM1` is rounding too, of either sign: grounded at that, its factor would answer rounding in `r` with the null vector, and PCG stall, as it does on seed 1; with the floor these take 28 to 31.
#[test]
fn a_ground_at_rounding_does_not_stall_pcg() {
    let k = 60;
    let (n, edges) = (k * k, grid(k));
    for seed in 0..8 {
        let (row_ptrs, columns, values) = weighted_dld(n, &edges, 6, seed);
        let factor = reduce_with(&row_ptrs, &columns, &values, tight()).expect("admitted");
        let times = |x: &[f64]| times(&row_ptrs, &columns, &values, x);
        let b = times(&(0..n).map(|i| (i % 5) as f64 - 2.0).collect::<Vec<_>>());
        let iterations = pcg_iterations(times, |r| factor.solve(r).unwrap(), &b, 1e-10, 1000);
        assert!(
            iterations.is_some_and(|it| it <= 60),
            "seed {seed}: {iterations:?}"
        );
    }
}

/// `A x` of a CSR.
fn times<I: PrimInt>(row_ptrs: &[I], columns: &[I], values: &[f64], x: &[f64]) -> Vec<f64> {
    let at = |i: I| i.to_usize().expect("an index");
    let row = |w: &[I]| {
        let row = at(w[0])..at(w[1]);
        row.map(|k| values[k] * x[at(columns[k])]).sum()
    };
    row_ptrs.windows(2).map(row).collect()
}

/// A scaling run until its rows sit at rounding.
fn tight() -> ScalingPolicy {
    ScalingPolicy::new(1e-13, 100_000).expect("valid")
}

/// A `k × k` `D L D` grid with its edges raised by `1 + η`, so `ρ(N) = 1 + η`.
fn raised(k: usize, eta: f64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let (row_ptrs, columns, mut values) = dld(k * k, &grid(k), 1.0, 0);
    for (i, window) in row_ptrs.windows(2).enumerate() {
        let row = window[0] as usize..window[1] as usize;
        for (value, &j) in values[row.clone()].iter_mut().zip(&columns[row]) {
            if j as usize != i {
                *value *= 1.0 + eta;
            }
        }
    }
    (row_ptrs, columns, values)
}

/// As [`raised`], the weights over `[2^-8, 1)`.
fn raised_weights(k: usize, eta: f64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let mut lcg = Lcg(17);
    let edges = grid(k);
    let d: Vec<f64> = (0..k * k).map(|_| 1.0 + lcg.unit()).collect();
    let weights: Vec<f64> = edges.iter().map(|_| log_uniform(&mut lcg, 8)).collect();
    congruent_laplacian(&d, &edges, &weights, eta)
}

/// The one clamp of an input under the default policy, as `(scaling, violation)`.
fn only_clamp(
    (row_ptrs, columns, values): (Vec<u32>, Vec<u32>, Vec<f64>),
) -> (ScalingOutcome, f64) {
    let factor = reduce(&row_ptrs, &columns, &values).expect("admitted");
    let [clamp] = &factor.clamps()[..] else {
        panic!("one clamp: {} of them", factor.clamps().len())
    };
    (clamp.scaling, clamp.violation)
}

/// `ρ(N) = 1 + η`: certified while within the tolerance, also past the shift `1 + tolerance/2`, where no exact `y` is positive; refuted past it, its clamp near `ρ − 1`.
#[rstest]
#[case::within(raised(64, 1e-9), ScalingOutcome::Certified, 3e-5)]
#[case::below_the_shift(raised(64, 1.4e-5), ScalingOutcome::Certified, 3e-5)]
#[case::above_the_shift(raised(64, 2.5e-5), ScalingOutcome::Certified, 3e-5)]
#[case::past_the_tolerance(raised(16, 4e-5), ScalingOutcome::Refuted, 6e-5)]
fn a_block_past_dominance_is_judged_by_the_tolerance(
    #[case] input: (Vec<u32>, Vec<u32>, Vec<f64>),
    #[case] outcome: ScalingOutcome,
    #[case] most: f64,
) {
    let report = only_clamp(input);
    assert_eq!(report.0, outcome, "{report:?}");
    assert!(report.1 <= most + 64.0 * f64::EPSILON, "{report:?}");
}

/// `ρ(N)` past the shift `1 + tolerance/2` by as little as rounding, or past the tolerance by a third: the first solve breaks down or settles on no certificate, and starting over from where it stood ends both, far from the budget.
#[rstest]
#[case::at_the_shift(raised(30, 5e-14), 1e-13, ScalingOutcome::Certified, 1e-13)]
#[case::past_the_shift(raised(30, 7e-14), 1e-13, ScalingOutcome::Certified, 1e-13)]
#[case::below_the_tolerance(raised(30, 9e-14), 1e-13, ScalingOutcome::Certified, 1e-13)]
#[case::past_the_tolerance(raised_weights(16, 4e-5), 3e-5, ScalingOutcome::Refuted, 2e-4)]
#[case::past_the_tolerance_wide(raised_weights(64, 4e-5), 3e-5, ScalingOutcome::Refuted, 2e-4)]
fn a_solve_past_its_shift_starts_over(
    #[case] (row_ptrs, columns, values): (Vec<u32>, Vec<u32>, Vec<f64>),
    #[case] tolerance: f64,
    #[case] outcome: ScalingOutcome,
    #[case] most: f64,
) {
    let policy = ScalingPolicy::new(tolerance, 20_000).expect("valid");
    let csr = CsrRef::new(row_ptrs.len() - 1, &row_ptrs, &columns, &values).expect("valid");
    let sgdd = Sgdd::reduce(csr, policy, Threads::ONE, none()).expect("admitted");
    let component = sgdd.components().next().expect("one block");
    let ScaleVector::PerronVector { iterations, .. } = component.scale_vector() else {
        panic!("scaled by its Perron vector")
    };
    let clamp = component.clamp().expect("rows short of dominance");
    let report = (clamp.scaling, clamp.violation, iterations);
    assert_eq!(report.0, outcome, "{report:?}");
    assert!(report.1 <= most + 64.0 * f64::EPSILON, "{report:?}");
    assert!(iterations < 500, "{report:?}");
}

/// `ρ(N) = 1 + 2e-5`, within the tolerance, on a path near a quarter of `f64::MAX`: the start's `yᵀNy` overflowed, and an infinite quotient refuted it.
#[test]
fn a_quotient_out_of_range_refutes_nothing() {
    let scale = f64::MAX * 0.099999;
    let q = [1.00002, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut a = vec![vec![0.0; 6]; 6];
    for (i, j) in path(6) {
        a[i][i] += scale * q[i] * q[i];
        a[j][j] += scale * q[j] * q[j];
        a[i][j] = -scale * 1.00002 * q[i] * q[j];
        a[j][i] = a[i][j];
    }
    let (row_ptrs, columns, values) = dense_csr(&a);
    let policy = ScalingPolicy::new(3e-5, 0).expect("valid");
    let factor = reduce_with(&row_ptrs, &columns, &values, policy).expect("admitted");
    let clamp = only(&factor).clamp().expect("rows short of dominance");
    assert_eq!(clamp.scaling, ScalingOutcome::Unsettled, "{clamp:?}");
}

/// Diagonals from `2^-800` to `2^700`: the identity's `√d` brought to a peak of `1` underflowed each product, took ratios of `0` for a certificate and left `M` no edge.
#[test]
fn a_wide_diagonal_keeps_its_start_in_range() {
    let (a, b) = (2f64.powi(-800), 2f64.powi(700));
    let dense = vec![
        vec![a, -1.5 * a, 0.0],
        vec![-1.5 * a, 4.0 * a, -a],
        vec![0.0, -a, b],
    ];
    let (row_ptrs, columns, values) = dense_csr(&dense);
    let factor = reduce(&row_ptrs, &columns, &values).expect("admitted");
    assert_eq!(only(&factor).clamp(), None);
}

/// `y = 1`'s quotient proves `ρ(N) ≥ 1.0008`; the identity's `√d` leaves less and takes its place, its own quotient under `1`.
#[test]
fn a_refutation_outlives_the_vector_that_proved_it() {
    let edges = [
        (0, 1, 1.005),
        (1, 2, 1e-8),
        (2, 3, 0.509),
        (2, 4, 0.509),
        (3, 4, 0.479),
    ];
    let y = [1.0, 1.0, 101.4, 99.3, 99.3];
    let mut a = vec![vec![0.0; 5]; 5];
    for (i, j, n) in edges {
        a[i][j] = -n * y[i] * y[j];
        a[j][i] = a[i][j];
    }
    for i in 0..5 {
        a[i][i] = y[i] * y[i];
    }
    let (row_ptrs, columns, values) = dense_csr(&a);
    let policy = ScalingPolicy::new(3e-5, 0).expect("valid");
    let factor = reduce_with(&row_ptrs, &columns, &values, policy).expect("admitted");
    let clamp = only(&factor).clamp().expect("rows short of dominance");
    assert_eq!(clamp.scaling, ScalingOutcome::Refuted, "{clamp:?}");
}

/// Rows short by up to 2% under a tolerance of 5%: certified as they stand, no step spent.
#[test]
fn rows_within_a_loose_tolerance_certify_as_given() {
    let mut graph = common::grid::grid(20, 20);
    for ((i, j), degree) in graph.entries() {
        if i == j {
            graph.ground[i] = -0.02 * degree * ((7919 * i) % 1000) as f64 / 1000.0;
        }
    }
    let (row_ptrs, columns, values) = graph.csr(false);
    let csr = CsrRef::new(graph.n, &row_ptrs, &columns, &values).expect("valid shape");
    let policy = ScalingPolicy::new(0.05, 0).expect("valid");
    let factor = factorize_with(csr, Config::default(), policy).expect("admitted");
    let clamp = only(&factor).clamp().expect("rows short of dominance");
    assert_eq!(clamp.scaling, ScalingOutcome::Certified, "{clamp:?}");
    assert!(clamp.violation <= 0.05, "{clamp:?}");
}

/// A `k × k` unit grid with its edges raised by `1 + η`, a path of `l` vertices hung from vertex 0 by weight `w`, each tail row's diagonal `4×` its off-diagonal sum, all as `D A D`: the tail's Perron components fall to `1e-21` and below, so `low` stays near `0.2`.
fn dominant_tail(k: usize, l: usize, w: f64, eta: f64) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let core = k * k;
    let mut edges: Vec<(usize, usize, f64)> = grid(k)
        .into_iter()
        .map(|(i, j)| (i, j, 1.0 + eta))
        .collect();
    edges.extend((0..l).map(|t| {
        (
            if t == 0 { 0 } else { core + t - 1 },
            core + t,
            if t == 0 { w } else { 1.0 },
        )
    }));
    let n = core + l;
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut sums = vec![0.0; n];
    for &(i, j, x) in &edges {
        rows[i].push((j, -x));
        rows[j].push((i, -x));
        let weight = if i < core && j < core { 1.0 } else { x };
        sums[i] += weight;
        sums[j] += weight;
    }
    let d: Vec<f64> = (0..n)
        .map(|i| 1.0 + ((7919 * i) % 1000) as f64 / 1000.0 - 0.5)
        .collect();
    let (mut row_ptrs, mut columns, mut values) = (vec![0u32], Vec::new(), Vec::new());
    for (i, row) in rows.iter_mut().enumerate() {
        row.push((i, if i < core { sums[i] } else { 4.0 * sums[i] }));
        row.sort_by_key(|&(j, _)| j);
        for &(j, x) in row.iter() {
            columns.push(j as u32);
            values.push(x * d[i] * d[j]);
        }
        row_ptrs.push(columns.len() as u32);
    }
    (row_ptrs, columns, values)
}

/// A null vector spanning `2^28` puts `μ²` across `2^112`, past `f32`'s range when peaked at `1`; every entry of `V` is in range.
#[test]
fn a_wide_f32_gram_null_vector_scales_in_range() {
    let n = 1000u32;
    let mut lcg = Lcg(0);
    let u: Vec<f64> = (0..n).map(|_| log_uniform(&mut lcg, 28)).collect();
    let a: Vec<u32> = (0..n).collect();
    let b: Vec<u32> = (0..n).map(|i| (i + 1) % n).collect();
    let x: Vec<f32> = b.iter().map(|&j| u[j as usize] as f32).collect();
    let y: Vec<f32> = a.iter().map(|&i| -u[i as usize] as f32).collect();
    let gram = FactorWidth2::new(n as usize, (&a, &x), (&b, &y)).expect("valid columns");
    let factor = factorize(gram).expect("admitted");
    assert!(only(&factor).floats());
}

/// The forest composes each `u_i` from rounded ratios, so a long cycle's rows miss by `20–35ε` though `V` is exact (#210); a miss a few bands wide, beside that rounding, is still one.
#[rstest]
#[case::ring(ring(3000), 0, 0.0)]
#[case::ring_missed(ring(3000), 0, 1e-10)]
#[case::ring_missed_by_bands(ring(10_000), 6, 100.0 * f64::EPSILON)]
#[case::grid(grid(300), 2, 0.0)]
#[case::grid_missed(grid(300), 2, 1e-10)]
fn an_exact_gram_null_vector_reports_only_a_real_miss(
    #[case] edges: Vec<(usize, usize)>,
    #[case] seed: u64,
    #[case] miss: f64,
) {
    let n = (edges.iter())
        .map(|&(i, j)| i.max(j) + 1)
        .max()
        .expect("edges");
    let mut lcg = Lcg(seed);
    let u: Vec<f64> = (0..n).map(|_| log_uniform(&mut lcg, 24)).collect();
    let a: Vec<u32> = edges.iter().map(|&(i, _)| i as u32).collect();
    let b: Vec<u32> = edges.iter().map(|&(_, j)| j as u32).collect();
    let mut x: Vec<f64> = edges.iter().map(|&(_, j)| u[j]).collect();
    let y: Vec<f64> = edges.iter().map(|&(i, _)| -u[i]).collect();
    *x.last_mut().expect("edges") *= 1.0 + miss;
    // The missed edge `(p, q)` weighs `u_p²/Σ_{j~q} u_j²` in row `q`, which a seed can drive to `0`.
    let (p, q) = *edges.last().expect("edges");
    let neighbours: f64 = (edges.iter())
        .filter_map(|&(i, j)| (i == q).then_some(j).or((j == q).then_some(i)))
        .map(|j| u[j] * u[j])
        .sum();
    let footprint = miss * u[p] * u[p] / neighbours;
    assert!(footprint >= miss / 4.0, "footprint {footprint:e}");
    let gram = FactorWidth2::new(n, (&a, &x), (&b, &y)).expect("valid columns");
    let factor = factorize(gram).expect("admitted");
    let clamps = factor.clamps();
    assert_eq!(clamps.is_empty(), miss == 0.0, "{clamps:?}");
    assert!(
        (clamps.iter()).all(|c| c.violation > footprint / 2.0),
        "{clamps:?}"
    );
}

/// `u = 2^{0, −500, −1000, −500}`: the forest forms `2^-1000` below where FMA recovers a product's rounding, so that row's shift is unknown and its miss stays reported.
#[test]
fn a_null_vector_rounding_lost_below_range_keeps_its_report() {
    let u = [1.0, 2f64.powi(-500), 2f64.powi(-1000), 2f64.powi(-500)];
    let edges = [(0u32, 1u32), (1, 2), (2, 3), (3, 0)];
    let (a, b): (Vec<u32>, Vec<u32>) = edges.iter().copied().unzip();
    // Each column scaled so its entries are `2^±250`, keeping every diagonal in range.
    let scale = |i: u32, j: u32| 2f64.powi(250) / u[i as usize].max(u[j as usize]);
    let mut x: Vec<f64> = (edges.iter())
        .map(|&(i, j)| scale(i, j) * u[j as usize])
        .collect();
    let y: Vec<f64> = (edges.iter())
        .map(|&(i, j)| -scale(i, j) * u[i as usize])
        .collect();
    let miss = 1e-10;
    x[1] *= 1.0 + miss;
    let gram = FactorWidth2::new(4, (&a, &x), (&b, &y)).expect("valid columns");
    let factor = factorize(gram).expect("admitted");
    let [clamp] = &factor.clamps()[..] else {
        panic!("one clamp: {:?}", factor.clamps())
    };
    assert!(clamp.violation > miss / 4.0, "{clamp:?}");
}

/// What [`a_null_scaled_block_grounds_on_what_its_columns_state`] hangs on the 3000-ring of seed 0.
#[derive(Debug)]
enum Beside {
    /// A triangle `t, t + 1, t + 2` with `u = 1`, bridged to the ring's vertex 1500 with weight `bridge²` at `t`, a ground `64ε` stated at `t + 1` and its closing column `(t + 2, t)` missing by `66ε`.
    Triangle { bridge: f64 },
    /// A ground `40ε·(u₁₄₅² + u₁₄₇²)` stated at vertex 146.
    Stated,
    /// As `Stated`, and a pendant `3000` on `2999` with `u = u₂₉₉₉·2⁻¹⁰⁰⁰`, its column scaled by `2⁴⁰⁰`: the forest forms `u` below where it tracks rounding, so row `2999`'s shift is unknown.
    Pendant,
}

/// The 3000-ring of seed 0, whose `u` rounding clamps row `0` by `~25ε` unreported (#210), its twin a surplus at `2999` that is no ground; nor is one whose rounding is unknown. A triangle's closing column missing by `66ε` leaves a surplus `~33ε` of row `t + 2`, past its band, twinned with a deficit at `t`: along `u` the miss has energy `(66ε)²`, so it is no ground either, whether a light bridge reports the deficit or a heavy one hides it (#513). `e_s` at the stated row `s` responds by `u_s²/Σ_i g_i u_i²` over the stated grounds `g`.
#[rstest]
#[case::beside_rounding(Beside::Triangle { bridge: 30.0 }, false)]
#[case::twin_of_a_reported_deficit(Beside::Triangle { bridge: 0.1 }, true)]
#[case::twin_of_rounding(Beside::Stated, false)]
#[case::twin_of_an_unknown_rounding(Beside::Pendant, false)]
fn a_null_scaled_block_grounds_on_what_its_columns_state(
    #[case] beside: Beside,
    #[case] reported: bool,
) {
    let n = 3000;
    let mut lcg = Lcg(0);
    let mut u: Vec<f64> = (0..n).map(|_| log_uniform(&mut lcg, 24)).collect();
    let mut edges = ring(n);
    let (t, m) = (n, n / 2);
    match beside {
        Beside::Triangle { .. } => {
            u.extend([1.0; 3]);
            edges.extend([(t, t + 1), (t + 1, t + 2), (t + 2, t), (m, t)]);
        }
        Beside::Stated => {}
        Beside::Pendant => {
            u.push(u[n - 1] * 2f64.powi(-1000));
            edges.push((n - 1, n));
        }
    }
    let mut a: Vec<u32> = edges.iter().map(|&(i, _)| i as u32).collect();
    let mut b: Vec<u32> = edges.iter().map(|&(_, j)| j as u32).collect();
    let mut x: Vec<f64> = edges.iter().map(|&(_, j)| u[j]).collect();
    let mut y: Vec<f64> = edges.iter().map(|&(i, _)| -u[i]).collect();
    // `33ε` of its row, past its band.
    let miss = 66.0 * f64::EPSILON;
    let (s, stated) = match beside {
        Beside::Triangle { bridge } => {
            x[n + 2] *= 1.0 + miss;
            // `t`'s diagonal is `2 + bridge²`.
            x[n + 3] *= bridge / u[m];
            y[n + 3] *= bridge / u[m];
            // `32ε` of its row, past the `19ε` band of no entry.
            (t + 1, 64.0 * f64::EPSILON)
        }
        Beside::Stated | Beside::Pendant => {
            if matches!(beside, Beside::Pendant) {
                x[n] *= 2f64.powi(400);
                y[n] *= 2f64.powi(400);
            }
            (
                146,
                40.0 * f64::EPSILON * (u[145] * u[145] + u[147] * u[147]),
            )
        }
    };
    a.push(s as u32);
    b.push(s as u32 + 1);
    x.push(stated.sqrt());
    y.push(0.0);
    let gram = FactorWidth2::new(u.len(), (&a, &x), (&b, &y)).expect("valid columns");
    let factor = factorize(gram).expect("admitted");
    let clamps = factor.clamps();
    assert_eq!(clamps.is_empty(), !reported, "{clamps:?}");
    let mut e = vec![0.0; u.len()];
    e[s] = 1.0;
    let response = factor.solve(&e).expect("solves")[s];
    let ratio = response * stated;
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
}

/// A ring of `n` with `u` log-uniform over `2^24` from `u_0 = 1`, edge `(0, 1)` weighed `2^40` and `(n − 2, n − 1)` `2^-40`, and a ground `40ε` of its row stated at `n/2`. No row past its band less the flat clamp, so no clamp, and before #524 no replay: a light row whose surplus is only `u`'s rounding, its twin deficit hidden behind the heavy edge, was kept as a second ground beside the stated one, and `e_s` responded by `0.74`, `0.003` and `2e-8` of `1/g_s`. 5 of 400 seeds hit at `n = 1000`, 22 at `3000`.
#[rstest]
#[case::slightly(126)]
#[case::far(63)]
#[case::farthest(114)]
fn a_rounding_row_beside_a_stated_ground_is_not_kept(#[case] seed: u64) {
    let n = 1000;
    let mut lcg = Lcg(seed * 31 + n as u64);
    let mut u: Vec<f64> = (0..n).map(|_| log_uniform(&mut lcg, 24)).collect();
    u[0] = 1.0;
    let edges = ring(n);
    let mut a: Vec<u32> = edges.iter().map(|&(i, _)| i as u32).collect();
    let mut b: Vec<u32> = edges.iter().map(|&(_, j)| j as u32).collect();
    let mut x: Vec<f64> = edges.iter().map(|&(_, j)| u[j]).collect();
    let mut y: Vec<f64> = edges.iter().map(|&(i, _)| -u[i]).collect();
    for (k, scale) in [(0, 2f64.powi(20)), (n - 2, 2f64.powi(-20))] {
        x[k] *= scale;
        y[k] *= scale;
    }
    let s = n / 2;
    let stated = 40.0 * f64::EPSILON * (u[s - 1] * u[s - 1] + u[s + 1] * u[s + 1]);
    a.push(s as u32);
    b.push(s as u32 + 1);
    x.push(stated.sqrt());
    y.push(0.0);
    let gram = FactorWidth2::new(n, (&a, &x), (&b, &y)).expect("valid columns");
    let factor = factorize(gram).expect("admitted");
    assert!(factor.clamps().is_empty(), "{:?}", factor.clamps());
    let mut e = vec![0.0; n];
    e[s] = 1.0;
    let ratio = factor.solve(&e).expect("solves")[s] * stated;
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
}

#[test]
fn a_policy_reports_what_it_was_built_from() {
    let default = ScalingPolicy::default();
    assert_eq!((default.tolerance(), default.max_iterations()), (3e-5, 256));
    let policy = ScalingPolicy::new(0.25, 7).expect("a valid policy");
    assert_eq!((policy.tolerance(), policy.max_iterations()), (0.25, 7));
}

/// Two interleaved pairs no scaling makes dominant: each is one clamp, its component's vertices ascending, listed by first vertex.
#[test]
fn clamps_list_each_component_by_its_first_vertex() {
    let row_ptrs = [0, 2, 4, 6, 8];
    let columns = [0, 2, 1, 3, 0, 2, 1, 3];
    let values = [1.0, -3.0, 1.0, -3.0, -3.0, 1.0, -3.0, 1.0];
    let factor = reduce(&row_ptrs, &columns, &values).expect("admitted clamped");
    let listed: Vec<_> = (factor.clamps().iter())
        .map(|clamp| (clamp.vertices.clone(), clamp.scaling))
        .collect();
    let refuted = ScalingOutcome::Refuted;
    assert_eq!(listed, [(vec![0, 2], refuted), (vec![1, 3], refuted)]);
}

/// `odd` on vertices 1, 3, 5 beside a dominant path on 0, 2, 4, its block's local row `i` vertex `2i + 1`: what fails at the block's row 1 must name vertex 3.
fn interleaved_error<T: Real>(odd: [[T; 3]; 3]) -> BuildError {
    let even = |i: usize, j: usize| match i.abs_diff(j) {
        0 => T::one() + T::one(),
        1 => -T::one(),
        _ => T::zero(),
    };
    let entry = |i: usize, j: usize| match (i % 2, j % 2) {
        (0, 0) => even(i / 2, j / 2),
        (1, 1) => odd[i / 2][j / 2],
        _ => T::zero(),
    };
    let dense: Vec<Vec<T>> = (0..6)
        .map(|i| (0..6).map(|j| entry(i, j)).collect())
        .collect();
    let (row_ptrs, columns, values) = dense_csr(&dense);
    reduce(&row_ptrs, &columns, &values).expect_err("out of range")
}

/// Rows 1 and 2 at diagonal `2^-960` share an edge of `2^1000`: at `y = 1` row 1's ratio `Σ_j|a_1j|/√(a_11 a_jj)` passes `f64`.
#[test]
fn a_relaxation_whose_first_ratio_overflows_is_out_of_range_at_its_vertex() {
    let (tiny, huge) = (2f64.powi(-960), 2f64.powi(1000));
    let error = interleaved_error([[1.0, -1.0, 0.0], [-1.0, tiny, -huge], [0.0, -huge, tiny]]);
    assert_eq!(error, BuildError::OutOfRange { vertex: 3 });
}

/// Rows 0 and 2 couple past dominance; their relaxation scales row 1, at `2^100`, so far down that its stored edge `−2^-100` to row 2 falls below `f32`'s floor.
#[test]
fn a_scaled_entry_below_the_floor_is_out_of_range_at_its_stored_vertex() {
    let (big, small) = (2f32.powi(100), 2f32.powi(-100));
    let error = interleaved_error([[1.0, 0.0, -3.0], [0.0, big, -small], [-3.0, -small, 1.0]]);
    assert_eq!(error, BuildError::OutOfRange { vertex: 3 });
}

/// A lone column on left 0 and right 0, then a path `p_0 … p_30` from left 1, alternating sides, column `k` loading `p_k` with `1/4` and `p_{k+1}` with `4`: its null vector falls by `16` a step, so the last columns' scaled entries fall below `f32`'s floor.
fn geometric_path() -> (Vec<u32>, Vec<u32>, Vec<f32>, Vec<f32>) {
    let (mut left, mut right, mut x, mut y) = (vec![0], vec![0], vec![1.0], vec![-1.0]);
    for k in 0..30u32 {
        let (l, r, xl, yr) = match k % 2 {
            0 => (k / 2 + 1, k / 2 + 1, 0.25, 4.0),
            _ => (k.div_ceil(2) + 1, (k - 1) / 2 + 1, 4.0, 0.25),
        };
        left.push(l);
        right.push(r);
        x.push(xl);
        y.push(yr);
    }
    (left, right, x, y)
}

/// Left vertices `0..17`, right `17..33`. The first stored row holding a scaled entry below the floor is the stored side's 15th: left 15, vertex 15, when the left side is stored, as whole and kept right; right 15, vertex 32, when the right is, its kept left side rotated after it. Each is its block's local row 14.
#[test]
fn a_bipartite_block_names_the_stored_row_in_the_callers_numbering() {
    let (left, right, x, y) = geometric_path();
    let left = FactorWidth1::valued(17, &left, &x).expect("a valid side");
    let right = FactorWidth1::valued(16, &right, &y).expect("a valid side");
    let v = BipartiteFactorWidth2::new(left, right).expect("a valid gram");
    let complement = |kept| {
        factorize_complement(v, kept, Config::default(), ScalingPolicy::default()).map(|_| ())
    };
    let whole = factorize(v).map(|_: ApproxInverse<f32>| ());
    assert_eq!(whole, Err(BuildError::OutOfRange { vertex: 15 }));
    assert_eq!(
        complement(Side::Right),
        Err(BuildError::OutOfRange { vertex: 15 })
    );
    assert_eq!(
        complement(Side::Left),
        Err(BuildError::OutOfRange { vertex: 32 })
    );
}

/// Every CG step of the scaling is a safe point, certified or refuted.
#[rstest]
#[case::certified(raised(64, 7e-10))]
#[case::refuted(raised(16, 4e-5))]
fn every_scaling_step_is_a_safe_point(
    #[case] (row_ptrs, columns, values): (Vec<u32>, Vec<u32>, Vec<f64>),
) {
    let csr = CsrRef::new(row_ptrs.len() - 1, &row_ptrs, &columns, &values).expect("valid");
    let counted = Counted::default();
    let control = approx_chol::Control::new(&counted, &());
    let threads = Threads::ONE;
    let sgdd = Sgdd::reduce(csr, ScalingPolicy::default(), threads, control);
    let sgdd = sgdd.expect("admitted");
    let component = sgdd.components().next().expect("one block");
    let ScaleVector::PerronVector { iterations, .. } = component.scale_vector() else {
        panic!("the block is short of dominance, so it is scaled by its Perron vector");
    };
    // The stage's, after assembly, after arranging, the block's own check, and one before each step.
    assert_eq!(counted.checks(), 4 + iterations);
}

/// Stars of `leaves` leaves, their hubs on a ring.
fn stars(stars: usize, leaves: usize) -> (usize, Vec<(usize, usize)>) {
    let width = leaves + 1;
    let mut edges: Vec<(usize, usize)> = (0..stars)
        .flat_map(|s| (1..width).map(move |leaf| (s * width, s * width + leaf)))
        .collect();
    if stars > 1 {
        edges.extend(ring(stars).iter().map(|(a, b)| (a * width, b * width)));
    }
    (stars * width, edges)
}

/// A star whose leaves are joined in a ring.
fn wheel(leaves: usize) -> (usize, Vec<(usize, usize)>) {
    let (n, mut edges) = stars(1, leaves);
    edges.extend(ring(leaves).iter().map(|(a, b)| (a + 1, b + 1)));
    (n, edges)
}

/// Singular `D L D` with hubs. Scaled only to the default tolerance, their factor answered with a null vector up to 1e5 times the rest, whose rounding in CG's next product stalled it, past 100 iterations at worst (#645). Scaled on, and grounded past rounding, stars take 2 to 1e-10 and wheels at most 9.
#[rstest]
#[case::star(stars(1, 2399), 3)]
#[case::stars(stars(4, 5000), 3)]
#[case::small_wheel(wheel(64), 12)]
#[case::wheel(wheel(5000), 12)]
fn a_singular_block_with_hubs_does_not_stall_pcg(
    #[case] (n, edges): (usize, Vec<(usize, usize)>),
    #[case] most: usize,
) {
    for seed in 0..8 {
        let mut lcg = Lcg(seed);
        let mut draw = |count| -> Vec<f64> { (0..count).map(|_| 0.5 + lcg.unit()).collect() };
        let (d, weights, x) = (draw(n), draw(edges.len()), draw(n));
        let (row_ptrs, columns, values) = congruent_laplacian(&d, &edges, &weights, 0.0);
        let factor = reduce(&row_ptrs, &columns, &values).expect("admitted");
        let times = |x: &[f64]| times(&row_ptrs, &columns, &values, x);
        let b = times(&x.iter().map(|x| x - 1.0).collect::<Vec<_>>());
        let iterations = pcg_iterations(times, |r| factor.solve(r).unwrap(), &b, 1e-10, 100);
        assert!(
            iterations.is_some_and(|it| it <= most),
            "seed {seed}: {iterations:?}"
        );
    }
}

/// `D (L + G) D` with hubs, `G` one leaf's ground within rounding of the trace, factored in `f32`: grounded, its factor solves any right-hand side, which floating it would not. Measured 7 at most.
#[rstest]
#[case::star(stars(1, 2399))]
#[case::wheel(wheel(64))]
fn a_ground_within_rounding_of_the_trace_is_solved(
    #[case] (n, edges): (usize, Vec<(usize, usize)>),
) {
    for seed in 0..8 {
        let mut lcg = Lcg(seed);
        let mut draw = |count| -> Vec<f64> { (0..count).map(|_| 0.5 + lcg.unit()).collect() };
        let (d, weights, b) = (draw(n), draw(edges.len()), draw(n));
        let (row_ptrs, columns, mut values) = congruent_laplacian(&d, &edges, &weights, 0.0);
        let trace = 2.0 * weights.iter().sum::<f64>();
        // The last row's last entry is its diagonal.
        *values.last_mut().expect("a row") += f64::from(f32::EPSILON) * trace * d[n - 1] * d[n - 1];
        let narrowed: Vec<f32> = values.iter().map(|&v| v as f32).collect();
        let factor = reduce(&row_ptrs, &columns, &narrowed).expect("admitted");
        assert!(!only(&factor).floats());
        let times = |x: &[f64]| times(&row_ptrs, &columns, &values, x);
        let solve = |r: &[f64]| -> Vec<f64> {
            let r: Vec<f32> = r.iter().map(|&r| r as f32).collect();
            (factor.solve(&r).unwrap().iter().map(|&x| f64::from(x))).collect()
        };
        let iterations = pcg_iterations(times, solve, &b, 1e-6, 100);
        assert!(
            iterations.is_some_and(|it| it <= 15),
            "seed {seed}: {iterations:?}"
        );
    }
}

/// An `f32` star whose ground is one rounding of its hub: scaled on, no row keeps a surplus, yet it does not float.
#[test]
fn a_ground_the_settled_rows_round_away_is_kept() {
    let (hub, leaf, edge) = (3.270_031_7_f32, 1.09, -1.090_005_3);
    let values = [hub, edge, edge, edge, edge, leaf, edge, leaf, edge, leaf];
    let columns = [0, 1, 2, 3, 0, 1, 0, 2, 0, 3];
    let factor = reduce(&[0, 4, 6, 8, 10], &columns, &values).expect("admitted");
    assert!(!only(&factor).floats());
}

/// `[4w, −2w, 0; −2w, w + 1, −1; 0, −1, 2]`, `w = r²`, dominant only once scaled, with a ground of one row at `1/2w` of its trace, which it keeps whether or not it is scaled on, and `x = (1, 2, 1)` solves `A x = e_1` (#308).
#[rstest]
#[case::wide(f64::from(1 << 24), 0.0_f64)]
#[case::narrow(f64::from(1 << 10), 0.0_f32)]
fn a_ground_near_rounding_outlasts_the_scaling<T: Real>(#[case] r: f64, #[case] _real: T) {
    let w = r * r;
    let values = [4.0 * w, -2.0 * w, -2.0 * w, w + 1.0, -1.0, -1.0, 2.0];
    let values = values.map(|v| T::from(v).expect("in range"));
    let factor = reduce(&[0, 2, 5, 7], &[0, 1, 0, 1, 2, 1, 2], &values).expect("admitted");
    assert!(!only(&factor).floats());
    let x = (factor.solve(&[T::zero(), T::one(), T::zero()])).expect("solves");
    for (x, exact) in x.iter().zip([1.0, 2.0, 1.0]) {
        let x = x.to_f64().expect("finite");
        assert!((x - exact).abs() <= 1e-3, "{x} for {exact}");
    }
}

/// A singular ring from its columns, null on a smooth `z`: rows short of dominance by `short`, within the slack a CSR's rows get, and still scaled by `z`, as `V` proves it. As given it clamps, off by 4e-4 at `9e-10` (#296).
#[rstest]
fn a_gram_barely_short_of_dominance_solves_as_the_singular_block_it_is(
    #[values(1e-12, 1e-10, 9e-10)] short: f64,
) {
    let n = 1000;
    // `z = 1 + 16 h s²(1 − s)²`, whose curvature `32 h` leaves a row short by `16 h/n²`.
    let h = short * (n * n) as f64 / 16.0;
    let s = |i: usize| i as f64 / n as f64;
    let d: Vec<f64> = (0..n)
        .map(|i| 1.0 / (1.0 + 16.0 * h * (s(i) * (1.0 - s(i))).powi(2)))
        .collect();
    let edges = (0..n).map(|i| Edge::negative(i, (i + 1) % n, 1.0));
    let graph = Graph::new(n, edges.collect());
    let factor = factorize(ScaledColumns::new(&graph, &d).view()).unwrap();
    assert!(only(&factor).clamp().is_none(), "scaled by `z`");
    assert!(only(&factor).floats());

    // `D L D x = D L w` at `x = z w`, up to a multiple of `z`.
    let w: Vec<f64> = (0..n).map(|i| i.abs_diff(n / 2) as f64).collect();
    let rhs: Vec<f64> = (graph.apply(&w).iter().zip(&d))
        .map(|(b, d)| b * d)
        .collect();
    let x = factor.solve(&rhs).unwrap();
    let off = (0..n).map(|i| x[i] * d[i] - w[i]);
    let (low, high) = off.fold((f64::MAX, f64::MIN), |(l, h), e| (l.min(e), h.max(e)));
    assert!(high - low <= 1e-10 * n as f64, "{:e}", high - low);
}

/// Two columns on a path of three, singular: row 1 is short by `2⁻³³`, and row 0's own surplus is far past rounding (#296).
#[test]
fn a_singular_gram_with_a_light_row_floats() {
    let (light, far) = (2f64.powi(-13), 2f64.powi(-20));
    let factor = of_columns(3, [(0, 1, light, -far), (1, 2, 1.0, -1.0)].into_iter());
    assert!(only(&factor).floats());
}

/// A path whose vertices lighten by `2⁻²⁰` in the null vector and as much in their diagonal, behind a row short by `5e-11`: scaled, entries would leave the range, so the block stays as given (#296).
#[test]
fn a_null_vector_out_of_range_is_left() {
    let lighter = (0..33).map(|i| {
        let value = 2f64.powi(-10 * (i as i32 + 1));
        (i + 1, i, value, -value * 2f64.powi(-20))
    });
    let factor = of_columns(35, lighter.chain([(0, 34, 1.0, -1.0 - 1e-10)]));
    assert!(only(&factor).clamp().is_some());
}

/// A ring whose columns' ends differ by `1e-9` each, but for one's by `1e-10` more: rows short by `5e-11`, and a cycle off by `7e-9`, which `V`'s null vector would leave on one edge's rows, so the block stays as given (#296).
#[test]
fn a_null_vector_farther_from_dominance_is_left() {
    let ring = (0..14).map(|i| {
        let x = if i == 7 { 1.0 + 1e-10 } else { 1.0 };
        (i, (i + 1) % 14, x, -1.0 - 1e-9)
    });
    let factor = of_columns(14, ring);
    assert!(only(&factor).floats());
    let clamp = only(&factor).clamp().expect("clamped").violation;
    assert!(clamp < 1e-10, "{clamp:e}");
}

/// Two stated grounds, one `4e-16` of its row's diagonal: scaled by the null vector, within the policy's slack or past it, the block keeps both. Read against its own row it was rounding, and `x₀` millions of times too large (#700).
#[rstest]
fn a_null_scaled_block_keeps_a_ground_on_a_heavy_row(#[values(1e-10, 1e-8, 1e-2)] short: f64) {
    let (z, heavy) = (1.0 + short, 1e5);
    let coupling = [(0, 1, 1.0, -1.0 / z), (1, 2, heavy / z, -heavy)];
    let grounds = [(2, 0, 2e-3, 0.0), (0, 1, 1e-6, 0.0)];
    let factor = of_columns(3, coupling.into_iter().chain(grounds));
    assert!(only(&factor).clamp().is_none(), "scaled");
    let x = factor.solve(&[1.0, 0.0, 0.0]).unwrap()[0];
    assert!((x * 4e-6 - 1.0).abs() < 1e-5, "{x:e}");
}

/// A triangle whose heavy edge misses closing by `miss`, beside a ground of `1e-10`: the miss leaves its rows a surplus and a deficit `1e6·miss`, neither a ground, as its energy along the null vector is `1e6·miss²` (#700).
#[rstest]
fn a_miss_of_a_cycle_is_no_ground(#[values(3e-10, 3e-9)] miss: f64) {
    let edges = [
        (1, 2, 1e3, -1e3 * (1.0 + miss)),
        (0, 1, 1.0, -1.0),
        (0, 2, 1.0, -1.0),
    ];
    let factor = of_columns(3, edges.into_iter().chain([(0, 1, 1e-5, 0.0)]));
    let x = factor.solve(&[1.0, 0.0, 0.0]).unwrap()[0];
    assert!((x * 1e-10 - 1.0).abs() < 1e-5, "{x:e}");
}

/// A ring of `n` edges of weight `1e8`, the last missing by `miss`, with a pendant that alone states a ground, `1e-12`: relaxed over the ring, the miss has energy `1e8·miss²/n`, more than that. Lost, it left `x` at the pendant up to `1e5` times too large, and counted unrelaxed `n` times too small (#700).
#[rstest]
fn a_miss_beside_a_weaker_ground_keeps_its_energy(
    #[values(3, 100, 1000)] n: u32,
    #[values(8e-10, 8e-9)] miss: f64,
) {
    let h = 1e4;
    let ring = (0..n).map(|i| {
        let miss = if i + 1 == n { miss } else { 0.0 };
        (i, (i + 1) % n, h, -h * (1.0 + miss))
    });
    let pendant = [(n, 0, 1.0, -(1.0 + 9.5e-9)), (n, 0, 1e-6, 0.0)];
    let factor = of_columns(n as usize + 1, ring.chain(pendant));
    let mut e = vec![0.0; n as usize + 1];
    e[n as usize] = 1.0;
    let x = factor.solve(&e).unwrap()[n as usize];
    let ratio = x * ((h * miss).powi(2) / f64::from(n) + 1e-12);
    // The ring's `n` edges are taken for the block's `n + 1` vertices.
    assert!((0.99..1.35).contains(&ratio), "{ratio}");
}

/// A path scaled by its null vector and a column of `noise` that cancels some of its first edge, far below what the trace rounds by: no ground, not one that answers with a null vector `1/noise²` times the solution, nor one out of range.
#[rstest]
fn a_cancelling_column_of_noise_is_no_ground(#[values(1e-9, 1e-15, 1e-160)] noise: f64) {
    let n = 30u32;
    let z = |i: u32| 0.5 + (f64::from(i) * 0.618).fract();
    let path = (1..n).map(|i| (i - 1, i, 1.0 / z(i - 1), -1.0 / z(i)));
    let columns = path.chain([(0, 1, noise / z(0), noise / z(1))]);
    let factor = of_columns(n as usize, columns);
    assert!(only(&factor).floats());
}

/// A ground `18ε` of its row, on a block `1e-10` short of dominance: rescaled by the null vector, it is kept as it was as given.
#[test]
fn a_rescaled_block_keeps_its_ground_by_the_same_band() {
    let (z, ground) = (1.0 + 1e-10, 18.0 * f64::EPSILON);
    let columns = [
        (0, 1, 1.0, -1.0 / z),
        (1, 2, 10.0 / z, -10.0),
        (0, 1, ground.sqrt(), 0.0),
    ];
    let x = of_columns(3, columns.into_iter())
        .solve(&[1.0, 0.0, 0.0])
        .unwrap()[0];
    assert!((x * ground - 1.0).abs() < 1e-2, "{x:e}");
}

/// A path with a ground of `7ε` of its row at every vertex but the ends: none is past its row's rounding, all are past the block's.
#[test]
fn weak_grounds_on_every_row_ground_a_null_scaled_block() {
    let n = 1000u32;
    let z = |i: u32| 0.5 + (f64::from(i) * 0.618).fract();
    let weak = 14.0 * f64::EPSILON;
    let path = (1..n).map(|i| (i - 1, i, 1.0 / z(i - 1), -1.0 / z(i)));
    let grounds = (1..n - 1).map(|i| (i, i + 1, weak.sqrt() / z(i), 0.0));
    let factor = of_columns(n as usize, path.chain(grounds));
    // `A z = weak·z⁻¹` inside: the response to it is `z`.
    let b: Vec<f64> = (0..n)
        .map(|i| match i {
            0 => 0.0,
            i if i == n - 1 => 0.0,
            i => weak / z(i),
        })
        .collect();
    let x = factor.solve(&b).unwrap();
    for (i, x) in (0..n).zip(x) {
        assert!((x / z(i) - 1.0).abs() < 1e-2, "{i}: {x:e}");
    }
}

/// A path whose first edge a column of `7ε` cancels in part, each ground within its row's rounding, beside a miss of `4ε`: its signs refute a singular block, so it stays grounded, as given or `scaled` by its null vector.
#[rstest]
fn a_cancelling_column_floats_no_block(#[values(false, true)] scaled: bool) {
    let n = 10u32;
    let z = |i: u32| if scaled { f64::from(1 << (i % 4)) } else { 1.0 };
    let first = -(1.0 - 4.0 * f64::EPSILON);
    let path = (1..n).map(|i| (i - 1, i, 1.0, if i == 1 { first } else { -1.0 }));
    let weak = (7.0 * f64::EPSILON).sqrt();
    let columns = path.chain([(0, 1, weak, weak)]);
    let factor = of_columns(
        n as usize,
        columns.map(|(a, b, x, y)| (a, b, x / z(a), y / z(b))),
    );
    let mut e = vec![0.0; n as usize];
    e[0] = 1.0;
    let x = factor.solve(&e).unwrap()[0] * 28.0 * f64::EPSILON;
    assert!((0.5..2.0).contains(&x), "{x}");
}

/// Unscaled, a coupling column's own surplus is real: where its deficit cancels a stated ground, the row has none, balanced or `frustrated`.
#[rstest]
fn a_stated_ground_a_coupling_cancels_grounds_no_unscaled_row(
    #[values(false, true)] frustrated: bool,
) {
    let cancelled = [(0, 1, 1.0, -2.0), (0, 1, 1.0, 0.0)];
    let triangle = [(1, 2, 1.0, 1.0), (2, 3, 1.0, 1.0), (1, 3, 1.0, 1.0)];
    // Leaves, so that a row's band may hide a stated ground; they add nothing to `x₀`.
    let leaves = (4..24).map(|leaf| (1, leaf, 1.0, -1.0));
    let beside = triangle.into_iter().chain(leaves).filter(|_| frustrated);
    let factor = of_columns(24, cancelled.into_iter().chain(beside));
    let mut e = [0.0; 24];
    e[0] = 1.0;
    let x = factor.solve(&e).unwrap()[0];
    // `a₀₀ = 2`, `a₀₁ = −2`, and what the triangle leaves of `a₁₁`: `4`, or `4 + 4/3`.
    let a = if frustrated { 4.0 + 4.0 / 3.0 } else { 4.0 };
    assert!((x * (2.0 - 4.0 / a) - 1.0).abs() < 1e-12, "{x}");
}

/// Unscaled, a row of rounding beside a ground past it is no ground: not by its residue, here `8ε` of a heavy entry beside a ground of `1e-20`, and not below the range floor.
#[test]
fn a_row_of_rounding_beside_a_ground_grounds_nothing() {
    let residue = [
        (0, 1, 1.0, -1.0),
        (1, 2, 1e5, -1e5 * (1.0 - 8.0 * f64::EPSILON)),
        (0, 1, 1e-7, 0.0),
        (1, 2, 1e-10, 0.0),
    ];
    let x = of_columns(3, residue.into_iter())
        .solve(&[1.0, 0.0, 0.0])
        .unwrap()[0];
    assert!((x * 1e-14 - 1.0).abs() < 1e-2, "{x:e}");
    let below = [(0, 1, 1.0, -1.0), (0, 1, 1.0, 0.0), (1, 0, 1e-150, 0.0)];
    let x = of_columns(2, below.into_iter()).solve(&[1.0, 0.0]).unwrap()[0];
    assert!((x - 1.0).abs() < 1e-9, "{x:e}");
}

/// The factor of the Gram of `columns` on `n` vertices.
fn of_columns(n: usize, columns: impl Iterator<Item = (u32, u32, f64, f64)>) -> ApproxInverse {
    let (a, b, x, y): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = columns.collect();
    factorize(FactorWidth2::new(n, (&a, &x), (&b, &y)).unwrap()).expect("in range")
}
