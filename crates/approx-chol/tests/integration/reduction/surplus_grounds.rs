use crate::common::build::factorize_with;
use crate::common::clamps::Clamps;
use approx_chol::input::{
    BipartiteFactorWidth2, CsrRef, FactorWidth1, FactorWidth2, Laplacian, Sddm,
};
use approx_chol::{factorize, ApproxInverse, BuildError, Config, Real, ScalingPolicy};
use rstest::rstest;

use crate::common::dense::dense;
use crate::common::dense_residual::apply;
use crate::common::entry::{floats, only};
use crate::common::gram::{dense_csr, matrix};
use crate::common::lcg::Lcg;
use crate::common::out_of_range::FLOOR;
use crate::common::solve::Solve;

use super::cycle::Cycle;

/// The chain's null vector `(1, 1e200, 1e400)` passes `f64`; floating, `x₀` is `4.9e174`.
#[test]
fn csr_chain_whose_row_surplus_outweighs_its_coupling_grounds() {
    let values = [1e200, -1.0, -1.0, 1e200, -1.0, -1.0, 1e-200];
    let csr = CsrRef::new(3, &[0u32, 2, 5, 7], &[0, 1, 0, 1, 2, 1, 2], &values).unwrap();
    let factor = factorize(csr).unwrap();
    assert_eq!(factor.solve(&[1e200, -1.0, 0.0]).unwrap(), [1.0, 0.0, 0.0]);
    assert!(!floats(&factor).contains(&true));
}

#[test]
fn gram_chain_whose_row_surplus_outweighs_its_coupling_grounds() {
    let (x, y) = ([1e100, 1e100], [-1e-100, -1e-100]);
    let gram = FactorWidth2::new(3, (&[0u32, 1], &x), (&[1u32, 2], &y)).unwrap();
    let factor = factorize(gram).unwrap();
    let solution = factor.solve(&[1e200, 1e200, -1.0]).unwrap();
    let error = (solution.iter().zip([1.0, 1.0, 0.0])).map(|(s, e): (&f64, f64)| (s - e).abs());
    assert!(error.fold(0.0, f64::max) <= 1e-15, "{solution:?}");
    assert!(!floats(&factor).contains(&true));
}

/// `edges` with unit weights, plus vertex `n` hung off vertex 0 by `1e-17` and grounded by `2e-17`.
fn weak_vertex_solves_as_its_sddm_view(n: u32, edges: &[(u32, u32)]) {
    let (coupling, surplus) = (1e-17f64, 2e-17f64);
    let size = n as usize + 1;
    let (mut u, mut v): (Vec<u32>, Vec<u32>) = edges.iter().copied().unzip();
    u.push(0);
    v.push(n);
    let mut weights = vec![1.0; edges.len()];
    weights.push(coupling);
    let mut ground = vec![0.0; size];
    ground[n as usize] = surplus;
    let laplacian = Laplacian::weighted(size, &u, &v, &weights).unwrap();
    let sddm = factorize(Sddm::new(laplacian, &ground).unwrap()).unwrap();
    let (mut a, mut b) = (u.clone(), v.clone());
    a.push(n);
    b.push(0);
    let mut x: Vec<f64> = weights.iter().map(|w| w.sqrt()).collect();
    let mut y: Vec<f64> = x.iter().map(|x| -x).collect();
    x.push(surplus.sqrt());
    y.push(0.0);
    let gram = factorize(FactorWidth2::new(size, (&a, &x), (&b, &y)).unwrap()).unwrap();
    let dense = matrix(size, &a, &b, &x, &y);
    let (ptrs, columns, values) = dense_csr(&dense);
    let csr = factorize(CsrRef::new(size, &ptrs, &columns, &values).unwrap()).unwrap();
    let exact = (0..size).map(|i| [1.0, -1.0, 0.5, 2.0][i % 4]);
    let rhs: Vec<f64> = (dense.iter())
        .map(|row| row.iter().zip(exact.clone()).map(|(a, x)| a * x).sum())
        .collect();
    let expected = sddm.solve(&rhs).unwrap();
    for (label, factor) in [("gram", &gram), ("csr", &csr)] {
        let solution = factor.solve(&rhs).unwrap();
        let gap = (solution.iter().zip(&expected)).map(|(s, e)| (s - e).abs());
        let gap = gap.fold(0.0, f64::max);
        assert!(gap <= 1e-12, "{label}: {gap:e} off {expected:?}");
        assert!(!floats(factor).contains(&true), "{label} floats");
    }
}

/// A triangle, and a path past the default `exact_max_dim: 24`, so the grounded block is factored by AC.
#[rstest]
#[case::triangle(3, vec![(0, 1), (1, 2), (0, 2)])]
#[case::long_path(40, (0..39).map(|i| (i, i + 1)).collect())]
fn weakly_grounded_vertex_solves_as_its_sddm_view(#[case] n: u32, #[case] edges: Vec<(u32, u32)>) {
    weak_vertex_solves_as_its_sddm_view(n, &edges);
}

/// A star whose centre's `f64` row sum rounds up at every leaf, `d₀` that rounded sum; `frustrated` adds `+1` between leaves 1 and 2.
fn rounding_up_star(leaves: usize, frustrated: bool) -> Vec<Vec<f64>> {
    let mut sum = 0.0f64;
    let weights: Vec<f64> = (0..leaves)
        .map(|_| {
            let next = sum + 1.0;
            let ulp = f64::from_bits(next.to_bits() + 1) - next;
            // Just past half an ulp below `next`; below a power of two the spacing halves, so no gain there.
            let t = match (next as u64).is_power_of_two() {
                true => 1.0,
                false => 1.0 - ulp / 2.0 + f64::EPSILON,
            };
            sum += t;
            t
        })
        .collect();
    let mut a = vec![vec![0.0; leaves + 1]; leaves + 1];
    a[0][0] = sum;
    for (leaf, &t) in (1..).zip(&weights) {
        (a[0][leaf], a[leaf][0], a[leaf][leaf]) = (-t, -t, t);
    }
    if frustrated {
        (a[1][2], a[2][1]) = (1.0, 1.0);
        a[1][1] += 1.0;
        a[2][2] += 1.0;
    }
    a
}

/// The centre's exact surplus over `ε tr M`; every other row's is zero.
fn centre_surplus_over_band(a: &[Vec<f64>]) -> f64 {
    let leaves = a.len() - 1;
    let rounding: f64 = a[0][1..].iter().map(|&t| t.abs() - 1.0).sum();
    let surplus = (a[0][0] - leaves as f64) - rounding;
    let trace: f64 = (0..a.len()).map(|i| a[i][i]).sum();
    surplus / (f64::EPSILON * trace)
}

/// `‖Ax − b‖∞ / (‖A‖∞ ‖x‖∞)` for `x` the dense factor's solve of `b`, which must not float.
fn backward_error(a: &[Vec<f64>], rhs: &[f64]) -> f64 {
    let (ptrs, columns, values) = dense_csr(a);
    let csr = CsrRef::new(a.len(), &ptrs, &columns, &values).unwrap();
    let factor: ApproxInverse = factorize_with(csr, dense(), ScalingPolicy::default()).unwrap();
    assert!(!only(&factor).floats());
    let x = factor.solve(rhs).unwrap();
    let residual = (apply(a, &x).into_iter().zip(rhs)).map(|(r, b)| (r - b).abs());
    let a_norm = (a.iter()).map(|row| row.iter().map(|a| a.abs()).sum::<f64>());
    let norm = a_norm.fold(0.0, f64::max) * x.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    residual.fold(0.0, f64::max) / norm
}

/// The pseudoinverse a floating block returns misses `b`'s mean, `≈ 1` here.
#[test]
fn csr_star_whose_row_sum_rounds_up_to_its_diagonal_grounds() {
    let a = rounding_up_star(100, false);
    let band = centre_surplus_over_band(&a);
    assert!(band > 5.0, "{band}");
    let rhs: Vec<f64> = (0..a.len()).map(|i| (i % 5) as f64 - 1.0).collect();
    let backward = backward_error(&a, &rhs);
    assert!(backward <= 16.0 * f64::EPSILON, "{backward:e}");
}

/// A leaf short by 20ε clamps the star, whose centre's surplus only compensated sums find: it still grounds.
#[test]
fn clamped_star_whose_row_sum_rounds_up_to_its_diagonal_grounds() {
    let mut a = rounding_up_star(100, false);
    a[50][50] -= 20.0 * f64::EPSILON;
    let rhs: Vec<f64> = (0..a.len()).map(|i| (i % 5) as f64 - 1.0).collect();
    let backward = backward_error(&a, &rhs);
    assert!(backward <= 64.0 * f64::EPSILON, "{backward:e}");
}

/// The path 0-1-2, vertex 0 grounded by a column of its own; edge 1-2's ends differ by `5e-10`, so row 1 is clamped and row 2 has as much surplus, 1000 times the ground.
#[test]
fn a_gram_clamped_unscaled_keeps_its_stated_ground() {
    let (ground, off) = (1e-10f64, 1.0 + 1e-9);
    let (x, y) = ([100.0, 10.0, ground.sqrt()], [-100.0, -10.0 * off, 0.0]);
    let gram = FactorWidth2::new(3, (&[0u32, 1, 0], &x), (&[1u32, 2, 1], &y)).unwrap();
    let factor = factorize(gram).unwrap();
    let solution = factor.solve(&[1.0, 0.0, 0.0]).unwrap();
    assert!((solution[0] * ground - 1.0).abs() < 1e-3, "{solution:?}");
}

/// Proportional columns are singular, whatever their squares' rounding leaves the assembled rows.
#[test]
fn a_gram_of_proportional_columns_floats() {
    let (scale, off) = (3.0 * 2f64.powi(-28), 1.0 - 2f64.powi(-32));
    let mut x = vec![scale; 65];
    x[0] = 1.0;
    let y: Vec<f64> = x.iter().map(|x| -x * off).collect();
    let gram = FactorWidth2::new(2, (&[0u32; 65], &x), (&[1u32; 65], &y)).unwrap();
    let factor = factorize(gram).unwrap();
    assert!(factor.clamps().is_empty(), "scaled by its null vector");
    assert!(only(&factor).floats());
}

/// Ungrounded, a frustrated block's two-sheet cover is still definite on `[z; −z]`.
#[test]
fn frustrated_star_whose_surplus_rounds_to_zero_solves_its_matrix() {
    let a = rounding_up_star(100, true);
    let band = centre_surplus_over_band(&a);
    assert!(band > 5.0, "{band}");
    let exact: Vec<f64> = (0..a.len()).map(|i| (i % 5) as f64 - 2.0).collect();
    let backward = backward_error(&a, &apply(&a, &exact));
    assert!(backward <= 16.0 * f64::EPSILON, "{backward:e}");
}

/// Triangle with edges `sign·a` and diagonal `2a` raised by `ulps`.
fn triangle(a: f64, sign: f64, ulps: u64) -> Vec<Vec<f64>> {
    let d = f64::from_bits((2.0 * a).to_bits() + ulps);
    let entry = |i: usize, j: usize| if i == j { d } else { sign * a };
    (0..3)
        .map(|i| (0..3).map(|j| entry(i, j)).collect())
        .collect()
}

/// `rows` times the range floor.
fn at_floor(rows: &[&[f64]]) -> Vec<Vec<f64>> {
    (rows.iter())
        .map(|row| row.iter().map(|&a| a * FLOOR).collect())
        .collect()
}

fn reduce_error(a: &[Vec<f64>]) -> BuildError {
    let (ptrs, columns, values) = dense_csr(a);
    let csr = CsrRef::new(a.len(), &ptrs, &columns, &values).unwrap();
    factorize(csr).map(|_: ApproxInverse| ()).unwrap_err()
}

/// At `a = 2⁻⁹⁶⁴` a one-ulp surplus is rounding below the range floor.
#[rstest]
fn frustrated_triangle_whose_rounding_surplus_is_below_the_range_floor_solves(
    #[values(1.0, 2f64.powi(-964))] a: f64,
) {
    let backward = backward_error(&triangle(a, 1.0, 1), &[1.0, -1.0, 2.0]);
    assert!(backward <= 16.0 * f64::EPSILON, "{backward:e}");
}

/// Row 0's one-ulp surplus is rounding below the floor; row 1's ground of `FLOOR` grounds the block.
#[test]
fn balanced_block_drops_a_rounding_ground_below_the_range_floor_beside_a_real_one() {
    let mut a = at_floor(&[&[1.0, -1.0], &[-1.0, 2.0]]);
    a[0][0] = f64::from_bits(a[0][0].to_bits() + 1);
    let backward = backward_error(&a, &[1.0, -1.0]);
    assert!(backward <= 16.0 * f64::EPSILON, "{backward:e}");
}

/// A real ground below the range floor is out of range at its row, whether or not other grounds remain.
#[rstest]
#[case::frustrated(at_floor(&[&[2.0, 1.0, 1.0], &[1.0, 2.9, 1.0], &[1.0, 1.0, 2.0]]), 1)]
#[case::balanced_beside_a_real_ground(at_floor(&[&[1.5, -1.0], &[-1.0, 2.0]]), 0)]
#[case::balanced_alone(triangle(2f64.powi(-964), -1.0, 1 << 20), 0)]
fn a_real_ground_below_the_range_floor_is_out_of_range(
    #[case] a: Vec<Vec<f64>>,
    #[case] vertex: usize,
) {
    assert_eq!(reduce_error(&a), BuildError::OutOfRange { vertex });
}

/// As above on a block its null vector `(1, 2, 2)` scales: `64ε` of a row of `2⁻⁹⁶⁰`, beside a ground in range.
#[test]
fn a_real_ground_of_a_null_scaled_block_below_the_range_floor_is_out_of_range() {
    let (heavy, light) = (2f64.powi(480), 2f64.powi(-480));
    let (x, y) = (
        [2.0 * heavy, light, light / 2f64.powi(23), 1.0],
        [-heavy, -light, 0.0, 0.0],
    );
    let gram = FactorWidth2::new(3, (&[0u32, 1, 2, 0], &x), (&[1u32, 2, 0, 1], &y)).unwrap();
    let error = factorize(gram).err();
    assert_eq!(error, Some(BuildError::OutOfRange { vertex: 2 }));
}

/// Path `0 —r²— 1 —1— 2`, vertex 2 grounded by `1` = its coupling: `x = [2, 2, 1]`.
fn heavy_path_solves_grounded<T: Real>(r: T) {
    let (one, two) = (T::one(), T::one() + T::one());
    let w = r * r;
    let values = [w, -w, -w, w + one, -one, -one, two];
    let csr = CsrRef::new(3, &[0u32, 2, 5, 7], &[0, 1, 0, 1, 2, 1, 2], &values).unwrap();
    let (x, y) = ([r, one, one], [-r, -one, T::zero()]);
    let gram = FactorWidth2::new(3, (&[0u32, 1, 2], &x), (&[1u32, 2, 0], &y)).unwrap();
    for (label, factor) in [("csr", factorize(csr)), ("gram", factorize(gram))] {
        let factor = factor.unwrap();
        let solution = factor.solve(&[T::zero(), one, T::zero()]).unwrap();
        assert_eq!(solution, [two, two, one], "{label}");
        assert!(!floats(&factor).contains(&true), "{label}");
    }
}

/// `1ᵀM1 = 1` is within `5ε tr M` once `r² ≥ 1/(10ε)`, yet vertex 2's surplus is past its row's band.
#[test]
fn heavy_path_whose_light_end_grounds_by_its_coupling_grounds() {
    heavy_path_solves_grounded(2f32.powi(10));
    heavy_path_solves_grounded(2f64.powi(25));
}

/// The path above with column `2r e₀ − r e₁`, dominant only once scaled by its null vector `(1, 2, 2)`: `x = [1, 2, 1]`.
#[test]
fn scaled_heavy_gram_path_grounds() {
    fn solves<T: Real>(r: T) {
        let (one, two) = (T::one(), T::one() + T::one());
        let (x, y) = ([two * r, one, one], [-r, -one, T::zero()]);
        let gram = FactorWidth2::new(3, (&[0u32, 1, 2], &x), (&[1u32, 2, 0], &y)).unwrap();
        let factor = factorize(gram).unwrap();
        let solution = factor.solve(&[T::zero(), one, T::zero()]).unwrap();
        let error = (solution.iter().zip([one, two, one])).map(|(&s, e)| ((s - e) / e).abs());
        let error = error.fold(T::zero(), T::max);
        assert!(error <= T::from(1e-3).unwrap(), "{solution:?}");
        assert!(!floats(&factor).contains(&true));
    }
    solves(2f32.powi(10));
    solves(2f64.powi(25));
}

/// A cycle missing by `1e-10`, within `√ε`, closes: it floats, its miss clamped and reported; grounded, `x₀` was `-5e12`.
#[rstest]
fn gram_cycle_missing_within_its_tolerance_floats_and_reports(#[values(1e-10, -1e-10)] miss: f64) {
    let factor = factorize(Cycle::<f64>::doubling(20).missing(miss).gram()).unwrap();
    let block = only(&factor);
    let clamps = factor.clamps();
    let clamp = clamps.first().expect("reported");
    assert!(clamp.violation > 1e-11, "{clamp:?}");
    assert!(block.floats());
}

/// `Σ|a₀ⱼ| = 1 + 0.75ε` rounds up to `1 + ε` in `f32`; `d₀ = 1 + 10ε` is `4.6ε tr M`, `1 + 11ε` is `5.1ε`.
#[rstest]
#[case::in_band(10.0, true)]
#[case::past_band(11.0, false)]
fn f32_star_just_past_the_band_grounds(#[case] ulps: f32, #[case] floats: bool) {
    let (eps, w) = (f32::EPSILON, 0.75 * f32::EPSILON);
    let values = [1.0 + ulps * eps, -1.0, -w, -1.0, 1.0, -w, w];
    let csr = CsrRef::new(3, &[0u32, 3, 5, 7], &[0, 1, 2, 0, 1, 0, 2], &values).unwrap();
    let factor: ApproxInverse<f32> = factorize(csr).unwrap();
    assert_eq!(only(&factor).floats(), floats);
}

/// Worker slopes `t − t̄` beside year intercepts, the first or last worker's year 3 off by `δ`: the last closes its cycles after the year hubs' many lookups.
#[rstest]
fn near_aliased_slope_floats(
    #[values((400, 1e-9), (400, -1e-9), (4000, 1e-12), (4000, -1e-12))] case: (u32, f64),
    #[values(false, true)] last: bool,
) {
    let ((workers, delta), years) = (case, 10u32);
    let mean = f64::from(years - 1) / 2.0;
    let rows: Vec<u32> = (0..workers * years).map(|k| k / years).collect();
    let cols: Vec<u32> = (0..workers * years).map(|k| k % years).collect();
    let mut x: Vec<f64> = cols.iter().map(|&t| f64::from(t) - mean).collect();
    let at = if last { x.len() - years as usize } else { 0 };
    x[at + 3] += delta;
    let gram = BipartiteFactorWidth2::new(
        FactorWidth1::valued(workers as usize, &rows, &x).unwrap(),
        FactorWidth1::new(years as usize, &cols).unwrap(),
    )
    .unwrap();
    let factor = factorize(gram).unwrap();
    assert!(only(&factor).floats());
}

/// A cycle of `2⁵⁰` whose rows sit `residues` off their coupling, and a pendant grounded by `1`: rounding outweighs the ground in `Σs⁺` or `1ᵀM1` (#323).
#[rstest]
fn rounding_residues_beside_a_light_ground_do_not_float_it(
    #[values([0.5, -0.5], [-0.5, -0.5])] residues: [f64; 2],
) {
    let (n, w) = (8, 2f64.powi(50));
    let mut a = vec![vec![0.0; n + 1]; n + 1];
    for i in 0..n {
        let j = (i + 1) % n;
        (a[i][j], a[j][i]) = (-w, -w);
        a[i][i] = 2.0 * w + residues[i % 2];
    }
    (a[0][n], a[n][0]) = (-1.0, -1.0);
    a[0][0] += 1.0;
    a[n][n] = 2.0;
    let rhs: Vec<f64> = (0..a.len()).map(|i| (i % 5) as f64 - 1.0).collect();
    let backward = backward_error(&a, &rhs);
    assert!(backward <= 16.0 * f64::EPSILON, "{backward:e}");
}

/// A stated ground of `10⁻¹¹ a_00` grounds a ring of `10⁵` rounded links, from either end of its column.
#[rstest]
fn light_ground_on_long_ring_grounds(#[values(false, true)] swapped: bool) {
    let ring = Cycle::random(100_000, 1).grounded(0, 1e-11);
    let ring = if swapped { ring.swapped() } else { ring };
    let factor: ApproxInverse = factorize(ring.gram()).unwrap();
    assert!(!only(&factor).floats());
}

/// A cycle missing past `√ε` states the ring definite: it grounds whatever the scaling iteration leaves.
#[rstest]
fn ring_missing_past_its_tolerance_grounds(
    #[values(1, 2, 3)] seed: u64,
    #[values(2e-8, -1e-7, 1e-6)] miss: f64,
) {
    let factor: ApproxInverse = factorize(Cycle::random(1000, seed).missing(miss).gram()).unwrap();
    assert!(!only(&factor).floats());
}

/// In `f32` the singular band is wider than the floor: a ground between them is read from its column too.
#[test]
fn f32_ground_in_the_singular_band_is_kept() {
    let ring = Cycle::<f32>::random(5, 1)
        .missing(4e-4)
        .grounded(0, 20.0 * f64::from(f32::EPSILON));
    let factor: ApproxInverse<f32> = factorize(ring.gram()).unwrap();
    let x = factor.solve(&[1.0, 0.0, 0.0, 0.0, 0.0]).unwrap()[0];
    let ratio = x * ring.x[5].powi(2);
    assert!((ratio - 1.0).abs() < 5e-2, "{ratio}");
}

/// Values rounded to `f32` close the ring within `√ε`: its null vector scales it, no iteration runs.
#[test]
fn f32_rounded_ring_keeps_its_null_vector() {
    let ring = Cycle::random(10_000, 1);
    let factor: ApproxInverse<f32> =
        factorize_with(ring.gram(), Config::default(), no_iterations()).unwrap();
    let block = only(&factor);
    assert_eq!(factor.clamps(), []);
    assert!(!block.grounding_unproven());
    assert!(block.floats());
}

/// An `f32` ring missing by `10⁻²` is past `√ε`: it falls to `relax`, which here may not iterate, so it is reported.
#[test]
fn f32_ring_missing_past_its_tolerance_is_reported() {
    let ring = Cycle::random(10_000, 1).missing(1e-2);
    let factor: ApproxInverse<f32> =
        factorize_with(ring.gram(), Config::default(), no_iterations()).unwrap();
    assert!(only(&factor).grounding_unproven());
}

fn no_iterations() -> ScalingPolicy {
    ScalingPolicy::new(1e-9, 0).unwrap()
}

/// `petals` rings of four columns through hub 0, the last one's closing column off by `1 + miss`: a short cycle in a block of `3·petals + 1`.
fn flower(petals: u32, miss: f64) -> (usize, [Vec<u32>; 2], [Vec<f64>; 2]) {
    let mut lcg = Lcg(1);
    let mut draw = move || lcg.unit() + 0.5;
    let u: Vec<f64> = (0..=3 * petals).map(|_| draw()).collect();
    let (mut a, mut b, mut x, mut y) = (vec![], vec![], vec![], vec![]);
    for p in 0..petals {
        let ring = [0, 3 * p + 1, 3 * p + 2, 3 * p + 3, 0];
        for (&i, &j) in ring.iter().zip(&ring[1..]) {
            let r = draw();
            a.push(i);
            b.push(j);
            x.push(u[j as usize] * r);
            y.push(-u[i as usize] * r);
        }
    }
    *x.last_mut().unwrap() *= 1.0 + miss;
    (u.len(), [a, b], [x, y])
}

/// A short cycle missing by `10⁻¹³` among `20000` clamps its petal's row past band, so it is reported; the hub's band covers its degree.
#[rstest]
#[case::closed(0.0, false)]
#[case::missing(-1e-13, true)]
fn short_cycle_miss_in_a_large_block_is_reported(#[case] miss: f64, #[case] reported: bool) {
    let (n, [a, b], [x, y]) = flower(20_000, miss);
    let factor: ApproxInverse =
        factorize(FactorWidth2::new(n, (&a, &x), (&b, &y)).unwrap()).unwrap();
    let block = only(&factor);
    assert!(block.floats());
    let any = !factor.clamps().is_empty() || block.grounding_unproven();
    assert_eq!(any, reported);
}

/// A hub joined to 1000 leaves, a ground stated at it of `ratio` of its row, and two leaves joined with the opposite sign, weaker still: the row's residue is within the band of its 1000 entries, yet without the ground `x₀` is thousands of times too large (#637).
#[rstest]
fn a_frustrated_hub_keeps_its_stated_ground(#[values(false, true)] bipartite: bool) {
    fn solves<T: Real>(ratio: f64, bipartite: bool) {
        let leaves = 1000u32;
        let ground = ratio * f64::from(leaves);
        let weak = T::from((1e-4 * ground).sqrt()).unwrap();
        let (one, zero) = (T::one(), T::zero());
        // Hub and one leaf left, the other leaves right; the two left ends share a right leaf with a positive cycle.
        let star = (0..leaves).map(|right| (0, right, one, -one));
        let (a, mut b, x, y): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = star
            .chain([
                (0, 0, T::from(ground.sqrt()).unwrap(), zero),
                (1, 0, weak, weak),
                (1, 1, weak, -weak),
            ])
            .collect();
        let n = leaves as usize + 2;
        let factor: ApproxInverse<T> = match bipartite {
            true => {
                let left = FactorWidth1::valued(2, &a, &x).unwrap();
                let right = FactorWidth1::valued(leaves as usize, &b, &y).unwrap();
                factorize(BipartiteFactorWidth2::new(left, right).unwrap())
            }
            false => {
                b.iter_mut().for_each(|b| *b += 2);
                factorize(FactorWidth2::new(n, (&a, &x), (&b, &y)).unwrap())
            }
        }
        .unwrap();
        let mut b = vec![zero; n];
        b[0] = one;
        // The frustration's own energy is `1e-4` of the ground's.
        let x = factor.solve(&b).unwrap()[0].to_f64().unwrap() * ground;
        assert!((x - 1.0).abs() < 1e-3, "{ratio:e}: {x}");
    }
    for ulps in [20.0, 900.0, 1100.0] {
        solves::<f64>(ulps * f64::EPSILON, bipartite);
        solves::<f32>(ulps * f64::from(f32::EPSILON), bipartite);
    }
}

/// A hub joined to every leaf, each leaf to another, and a column of `ratio` against the first edge: it cancels some of it, which grounds the hub and the leaf by as much. The hub's residue is within the band of its entries, yet without its ground `x₀` is twice as large, as given (#695), scaled by a null vector (#698) or, where a cycle misses by `miss·√ε`, by iteration (#709). `_one` picks the scalar.
#[rstest]
#[case::f64(30_000, 1e-8, 1.0f64)]
#[case::f32(1000, 1e-2, 1.0f32)]
#[case::f32_of_more_entries(30_000, 1e-1, 1.0f32)]
fn a_hub_keeps_the_ground_of_a_column_that_cancels_others<T: Real>(
    #[case] leaves: u32,
    #[case] ratio: f64,
    #[case] _one: T,
    #[values(None, Some(0.0), Some(4.0))] miss: Option<f64>,
) {
    let epsilon = T::epsilon().to_f64().unwrap();
    let hidden = 2.0 * ratio / f64::from(leaves);
    assert!(16.0 * epsilon < hidden && hidden < f64::from(leaves) * epsilon);
    let z = |i: u32| match miss {
        Some(_) => 0.5 + (f64::from(i) * 0.618).fract(),
        None => 1.0,
    };
    let off = |leaf| match leaf {
        1 => 1.0 + miss.unwrap_or(0.0) * epsilon.sqrt(),
        _ => 1.0,
    };
    let column = |i, j, x: f64, y: f64| {
        let [x, y] = [x / z(i), y / z(j)].map(|v| T::from(v).unwrap());
        (i, j, x, y)
    };
    let weak = ratio.sqrt();
    let edges = (1..=leaves).map(|leaf| column(0, leaf, 1.0, -1.0));
    let pairs = (1..leaves).step_by(2);
    let pairs = pairs.map(|leaf| column(leaf, leaf + 1, 1.0, -off(leaf)));
    let (a, b, x, y): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) =
        (edges.chain(pairs).chain([column(0, 1, weak, weak)])).collect();
    let n = leaves as usize + 1;
    let gram = FactorWidth2::new(n, (&a, &x), (&b, &y)).unwrap();
    let mut e = vec![T::zero(); n];
    e[0] = T::one();
    let x = factorize(gram).unwrap().solve(&e).unwrap()[0];
    let x = x.to_f64().unwrap() / z(0).powi(2);
    // The null vector's energy is `4·ratio`, all of it in that column; its leaf gives by a share of `ratio`.
    let off = x * 4.0 * ratio - 1.0;
    assert!(off.abs() < 1e-3 + ratio, "off by {off:.3e}");
}

/// Two unit cycles, each missing by more than `√ε`, joined by an edge far weaker than one's unit, a ground weaker still than that on the far one: from the near one `1/A⁻¹₀₀` is the edge and the ground in series. An iterated vector does not settle the ratio across the edge, so a small block's scales are solved for.
#[rstest]
#[case::f64(1e-11, 1e-12, 1.0f64)]
#[case::f64_behind_the_ground(1e-13, 1e-12, 1.0f64)]
#[case::f32(1e-3, 1e-3, 1.0f32)]
fn a_small_block_solves_across_a_weak_edge<T: Real>(
    #[case] edge: f64,
    #[case] ground: f64,
    #[case] _one: T,
    #[values(false, true)] bipartite: bool,
) {
    let miss = 2.0 * T::epsilon().to_f64().unwrap().sqrt();
    let z = [0.6, 1.7, 0.9, 1.4, 0.7, 1.9, 1.1, 0.8];
    // Four rows on the left, four on the right, as `(left, right)`.
    let columns = [
        (0, 4, 1.0, 1.0),
        (0, 5, 1.0, 1.0),
        (1, 4, 1.0, 1.0),
        (1, 5, 1.0, 1.0 + miss),
        (2, 6, 1.0, 1.0),
        (2, 7, 1.0, 1.0),
        (3, 6, 1.0, 1.0),
        (3, 7, 1.0, 1.0 + miss),
        (1, 6, edge.sqrt(), edge.sqrt()),
        (2, 6, ground.sqrt(), 0.0),
    ];
    let value = |v: f64, i: u32| T::from(v / z[i as usize]).unwrap();
    let (a, b, x, y): (Vec<u32>, Vec<u32>, Vec<T>, Vec<T>) = (columns.into_iter())
        .map(|(i, j, x, y)| (i, j, value(x, i), -value(y, j)))
        .collect();
    let factor: ApproxInverse<T> = match bipartite {
        true => {
            let b: Vec<u32> = b.iter().map(|j| j - 4).collect();
            let left = FactorWidth1::valued(4, &a, &x).unwrap();
            let right = FactorWidth1::valued(4, &b, &y).unwrap();
            factorize(BipartiteFactorWidth2::new(left, right).unwrap())
        }
        false => factorize(FactorWidth2::new(8, (&a, &x), (&b, &y)).unwrap()),
    }
    .unwrap();
    let mut e = vec![T::zero(); 8];
    e[0] = T::one();
    let x = factor.solve(&e).unwrap()[0].to_f64().unwrap() / z[0].powi(2);
    let exact = 1.0 / edge + 1.0 / ground;
    assert!((x / exact - 1.0).abs() < 1e-2, "{x:e} against {exact:e}");
}

/// Two cycles missing by more than `√ε`, joined by two columns that cancel exactly: they couple nothing, so each cycle is a block of its own, which both columns ground.
#[test]
fn two_small_blocks_keep_the_ground_of_columns_that_cancel_between_them() {
    let (a, b) = ([0u32, 1, 0, 3, 4, 3, 0, 0], [1u32, 2, 2, 4, 5, 5, 3, 3]);
    let (far, weak) = (-1.0 - 4e-8, 1e-5);
    let x = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, weak, weak];
    let y = [-1.0, -1.0, far, -1.0, -1.0, far, weak, -weak];
    let scale = |v: &[f64], ends: &[u32]| -> Vec<f64> {
        let z = [0.6, 1.7, 0.9, 1.4, 0.7, 1.9];
        (v.iter().zip(ends))
            .map(|(v, &i)| v / z[i as usize])
            .collect()
    };
    // The cancelling columns share their ends' scales, so they still cancel.
    let (x, y) = (scale(&x, &a), scale(&y, &b));
    let gram = FactorWidth2::new(6, (&a, &x), (&b, &y)).unwrap();
    let x = factorize(gram).unwrap();
    let x = x.solve(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap()[0] / 0.36;
    assert!((x * 2.0 * weak * weak - 1.0).abs() < 1e-2, "{x:e}");
}

/// A frustrated cycle that misses, one edge of which a column of opposite sign cancels in part: what the two cancel is a ground at both ends.
#[rstest]
#[case::against_an_edge(1.0, 0.25)]
#[case::outweighing_it(0.25, 1.0)]
fn a_small_frustrated_block_keeps_what_its_columns_cancel(#[case] minus: f64, #[case] plus: f64) {
    let columns = [
        (0u32, 1u32, 1.0, -1.0),
        (1, 2, 1.0, -1.0),
        (2, 3, 1.0, -1.1),
        (3, 0, 1.0, -1.0),
        (0, 2, 0.5, 0.5),
        (1, 3, minus, -minus),
        (1, 3, plus, plus),
    ];
    let (a, b, x, y): (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>) = columns.into_iter().collect();
    let factor = factorize(FactorWidth2::new(4, (&a, &x), (&b, &y)).unwrap()).unwrap();
    let solved = factor.solve(&[1.0, 0.0, 0.0, 0.0]).unwrap();
    let mut left = [-1.0, 0.0, 0.0, 0.0];
    for (a, b, x, y) in columns {
        let (a, b) = (a as usize, b as usize);
        let along = x * solved[a] + y * solved[b];
        left[a] += x * along;
        left[b] += y * along;
    }
    assert!(left.iter().all(|r| r.abs() < 1e-12), "{left:?}");
}

/// Two ways to state a ground that a frustrated block's rows do not tell from rounding, with no zero in `V`, or with few entries a row: two columns that cancel across to an isolated vertex, and a ground beside a row clamped by more.
#[test]
fn a_frustrated_block_keeps_a_ground_its_rows_hide() {
    // `x₀` over `1/ground`, off by the frustration's `1e-4` of it; its positive edge joins leaves 1 and 2.
    fn response(n: u32, columns: &[(u32, u32, f64, f64)], leaves: u32, ground: f64) -> f64 {
        let weak = (1e-4 * ground).sqrt();
        let star = (1..=leaves).map(|leaf| (0, leaf, 1.0, -1.0));
        let all = star
            .chain(columns.iter().copied())
            .chain([(1, 2, weak, weak)]);
        let (a, b, x, y): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = all.collect();
        let gram = FactorWidth2::new(n as usize, (&a, &x), (&b, &y)).unwrap();
        let mut e = vec![0.0; n as usize];
        e[0] = 1.0;
        factorize(gram).unwrap().solve(&e).unwrap()[0] * ground
    }
    let ground = 1000.0 * 100.0 * f64::EPSILON;
    let half = (ground / 2.0).sqrt();
    let columns = [(0, 1001, half, half), (0, 1001, half, -half)];
    let cancelling = response(1002, &columns, 1000, ground);
    let ground: f64 = 3.0 * 5e-11;
    let columns = [(1, 3, 1.0, -(1.0 + 1e-10)), (0, 1, ground.sqrt(), 0.0)];
    let clamped = response(4, &columns, 3, ground);
    for (label, x) in [("cancelling", cancelling), ("clamped", clamped)] {
        assert!((x - 1.0).abs() < 1e-2, "{label}: {x}");
    }
}

/// A light edge beside a heavy one: a ground of `1e-8` on a row of `1e8` is within `16ε` of it, and all that holds the block but for `1e-12` elsewhere, a ground past its own row's band or a frustration. Dropped, `x₀` was 10,000 times too large (#704).
#[rstest]
#[case::balanced(&[(0, 1, 1e-6, 0.0), (2, 0, 1e-4, 0.0)], 1e4)]
#[case::frustrated(&[(0, 2, 5e-7, 5e-7), (2, 0, 1e-4, 0.0)], 1e4)]
#[case::beside_a_rounded_edge(&[(0, 1, 1e-6, 0.0), (2, 0, 1e-4, 0.0)], 1e4f64.next_down())]
#[case::sddm(&[], 1e4)]
fn a_ground_on_a_heavy_row_holds_a_light_one(
    #[case] grounds: &[(u32, u32, f64, f64)],
    #[case] heavy: f64,
) {
    let factor = match grounds {
        [] => {
            let edges = Laplacian::weighted(3, &[0u32, 1], &[1u32, 2], &[1.0, 1e8]).unwrap();
            factorize(Sddm::new(edges, &[1e-12, 0.0, 1e-8]).unwrap())
        }
        grounds => {
            let edges = [(0, 1, 1.0, -1.0), (1, 2, 1e4, -heavy)];
            let columns = edges.iter().chain(grounds).copied();
            let (a, b, x, y): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = columns.collect();
            factorize(FactorWidth2::new(3, (&a, &x), (&b, &y)).unwrap())
        }
    };
    let x = factor.unwrap().solve(&[1.0, 0.0, 0.0]).unwrap()[0];
    assert!((x * 1e-8 - 1.0).abs() < 1e-3, "{x:e}");
}
