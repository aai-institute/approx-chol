use crate::common::clamps::{Clamped, Clamps};
use approx_chol::{ApproxInverse, BuildError, Real, ScalingOutcome};
use rstest::rstest;

use super::reduce;
use crate::common::entry::{floats, only};
use crate::common::solve::Solve;

/// `[[a+s, -a], [-a, a+s]]`: dominant by `s` on both rows, so it floats exactly when `s` is noise.
fn surplus_pair<T: Real>(a: T, s: T) -> ApproxInverse<T> {
    reduce(&[0, 2, 4], &[0, 1, 0, 1], &[a + s, -a, -a, a + s]).expect("a pair is admitted")
}

fn solves_to<T: Real + std::fmt::LowerExp>(factor: &ApproxInverse<T>, rhs: &[T], expected: &[T]) {
    let solution = factor.solve(rhs).expect("solve");
    let tolerance = T::from(1e-3).unwrap();
    for (&got, &want) in solution.iter().zip(expected) {
        assert!(
            (got - want).abs() <= tolerance * want.abs(),
            "{got:e} vs {want:e}"
        );
    }
}

/// Pins the routing, not the solution: at a `2e-6` row scale summation error is about `1e-21`.
#[rstest]
#[case::far_above_the_floor(6e-12)]
#[case::above_the_floor(6e-15)]
// A floor 1e6 coarser than rounding once answered this as a singular Laplacian.
#[case::just_above_the_floor(6e-18)]
fn surplus_above_summation_error_grounds_and_solves(#[case] surplus: f64) {
    let factor = surplus_pair(1e-6, surplus);
    assert_eq!(floats(&factor), [false], "surplus {surplus:e}");
    solves_to(&factor, &[1.0, 1.0], &[1.0 / surplus; 2]);
}

#[rstest]
#[case::below_the_floor(6e-22)]
#[case::not_representable_at_this_scale(1e-30)]
fn surplus_within_summation_error_floats(#[case] surplus: f64) {
    assert_eq!(
        floats(&surplus_pair(1e-6, surplus)),
        [true],
        "surplus {surplus:e}"
    );
}

/// The same window in `f32` at a `2e-3` row scale (#85): summation error is about `5e-10`.
#[rstest]
#[case::above_the_floor(1.2e-9, true)]
#[case::below_the_floor(2e-10, false)]
fn f32_surplus_is_judged_against_summation_error_alone(
    #[case] surplus: f32,
    #[case] expected: bool,
) {
    let factor = surplus_pair(1e-3f32, surplus);
    assert_eq!(floats(&factor), [!expected], "surplus {surplus:e}");
}

fn drifted<T: Real>(drift: T) -> ApproxInverse<T> {
    surplus_pair(T::one(), drift)
}

/// One ulp either way is drift a single addition accounts for, so the pair floats.
#[rstest]
#[case::f32_one_ulp_over(f32::EPSILON)]
#[case::f32_one_ulp_under(-f32::EPSILON)]
#[case::f64_one_ulp_over(f64::EPSILON)]
#[case::f64_one_ulp_under(-f64::EPSILON)]
fn summation_roundoff_does_not_augment<T: Real + std::fmt::LowerExp>(#[case] drift: T) {
    assert_eq!(floats(&drifted(drift)), [true], "drift {drift:e}");
}

/// A deficit past rounding is reported, not zeroed (#91), even well inside the scaling tolerance.
#[test]
fn deficit_beyond_summation_roundoff_is_reported() {
    let certified = Some(ScalingOutcome::Certified);
    let reported = |factor: &ApproxInverse<f64>| factor.clamps().first().map(|clamp| clamp.scaling);
    assert_eq!(
        reported(&drifted(-5e-11_f64)),
        certified,
        "the tolerance is no cover"
    );
    assert_eq!(reported(&drifted(-32.0 * f64::EPSILON)), certified);
    let inside = drifted(-12.0 * f64::EPSILON);
    assert_eq!(reported(&inside), None, "inside 16 eps");
    assert!(!only(&inside).grounding_unproven());
    let f32_reported = |drift: f32| drifted(drift).clamps().first().map(|clamp| clamp.scaling);
    assert_eq!(
        f32_reported(-32.0 * f32::EPSILON),
        certified,
        "past f32's 16 eps band"
    );
    let inside = drifted(-12.0 * f32::EPSILON);
    assert_eq!(inside.clamps(), [], "inside 16 eps");
    assert!(!only(&inside).grounding_unproven());
}

/// Unit leaves, centre short of their sum by `short_ulps` ε; the leaves balance exactly.
fn star(leaves: u32, short_ulps: f64) -> ApproxInverse<f64> {
    let mut row_ptrs = vec![0u32, leaves + 1];
    let mut columns: Vec<u32> = (0..=leaves).collect();
    let mut values = vec![f64::from(leaves) * (1.0 - short_ulps * f64::EPSILON)];
    values.extend(std::iter::repeat_n(-1.0, leaves as usize));
    for leaf in 1..=leaves {
        columns.extend([0, leaf]);
        values.extend([-1.0, 1.0]);
        row_ptrs.push(columns.len() as u32);
    }
    reduce(&row_ptrs, &columns, &values).expect("a star is admitted")
}

/// A row of `k` entries rounds by `(k + 3)ε`: a degree-100 centre short by 50ε is rounding, by 200ε a deficit.
#[test]
fn a_rows_rounding_band_grows_with_its_degree() {
    let rounding = star(100, 50.0);
    assert_eq!(rounding.clamps(), []);
    assert!(!only(&rounding).grounding_unproven());
    assert_eq!(star(100, 200.0).clamps().len(), 1);
}

/// No scaling runs, so none widens the row's band: a degree-13 centre short by 24ε passes `max(16, 16)ε`; that none ran is the reduction's unit test.
#[test]
fn an_unscaled_deficit_past_its_row_rounding_is_reported() {
    let factor = star(13, 24.0);
    let [clamp] = &factor.clamps()[..] else {
        panic!("one clamp: {:?}", factor.clamps())
    };
    assert_eq!(clamp.vertices, Vec::from_iter(0..14), "the whole star");
    assert_eq!(clamp.scaling, ScalingOutcome::Certified);
    assert!(clamp.violation > 16.0 * f64::EPSILON, "{clamp:?}");
    assert_eq!(floats(&factor), [true], "singular but for it");
}

/// A block pays no more for its clamps than they add up to. Each row was charged the worst relative deficit of its own diagonal: the heavy one's `9e-4`, so its ground of `5e-4` went, and `x` came out `2.5e5` times too large (#627).
#[test]
fn a_light_rows_clamp_leaves_a_heavy_rows_ground() {
    // The path 0-1-2-3, vertex 2 short by 1.8e-9: within the row slack, so unscaled.
    let (ptrs, columns) = ([0, 2, 5, 8, 10], [0, 1, 0, 1, 2, 1, 2, 3, 2, 3]);
    let (heavy, short) = (1e6_f64, 2.0 - 1.8e-9);
    let values = [
        heavy + 5e-4,
        -heavy,
        -heavy,
        heavy + 1.0,
        -1.0,
        -1.0,
        short,
        -1.0,
        -1.0,
        1.0 + 2e-9,
    ];
    let factor = reduce(&ptrs, &columns, &values).expect("admitted");
    assert_eq!(factor.clamps().len(), 1, "a deficit past rounding");
    let x = factor.solve(&[1.0, 0.0, 0.0, 0.0]).expect("solves");
    // From rationals.
    let exact = 1999.9993378;
    assert!((x[0] / exact - 1.0_f64).abs() < 1e-3, "{:e}", x[0]);
}

/// Not dominant, so admitted clamped, the violation reported: a pair's `ρ` is exact, certified within the tolerance and refuted past it.
#[rstest]
#[case::f64_pair_2e_9_short(drifted(-2e-9_f64).clamps().to_vec(), 2e-9, ScalingOutcome::Certified)]
#[case::f64_pair_2e_4_short(drifted(-2e-4_f64).clamps().to_vec(), 2e-4, ScalingOutcome::Refuted)]
#[case::f32_pair_1e_5_short(drifted(-1e-5_f32).clamps().to_vec(), 1e-5, ScalingOutcome::Certified)]
#[case::no_scaling_makes_it_dominant(
    reduce(&[0, 2, 4], &[0, 1, 0, 1], &[1.0, -3.0, -3.0, 1.0])
        .expect("clamped")
        .clamps()
        .to_vec(),
    1.0,
    ScalingOutcome::Refuted
)]
fn a_deficit_past_the_dominance_band_is_admitted_clamped_and_reported(
    #[case] clamps: Vec<Clamped>,
    #[case] deficit: f64,
    #[case] scaling: ScalingOutcome,
) {
    let [clamp] = &clamps[..] else {
        panic!("one clamp: {clamps:?}")
    };
    assert!(clamp.violation >= deficit, "{clamp:?}");
    assert_eq!(clamp.scaling, scaling, "{clamp:?}");
}

/// A 4-vertex star whose centre is `offset` ulps above its dyadic off-diagonal mass; the leaves balance exactly.
fn star_floats_at_ulp_offset(offset: u64) -> Vec<bool> {
    let centre = f64::from_bits(4e8f64.to_bits() + offset);
    let values = [centre, -1e8, -2e8, -1e8, -1e8, 1e8, -2e8, 2e8, -1e8, 1e8];
    let factor = reduce(&[0, 4, 6, 8, 10], &[0, 1, 2, 3, 0, 1, 0, 2, 0, 3], &values).expect("star");
    floats(&factor)
}

/// Brackets the floor at a large row scale, where an absolute threshold misjudges both ends.
#[test]
fn surplus_below_the_row_noise_floor_does_not_augment() {
    assert_eq!(
        star_floats_at_ulp_offset(4),
        [true],
        "4 ulps is inside the floor"
    );
    assert_eq!(
        star_floats_at_ulp_offset(24),
        [false],
        "24 ulps is real dominance"
    );
}

const OFF_BY_FIVE_ULPS: f64 = 1.0 + 5.0 * f64::EPSILON;

/// Charging one mirror to both rows would ground the other row on the tolerated difference.
#[rstest]
#[case::upper_holds_the_smaller([1.0, -1.0, -OFF_BY_FIVE_ULPS, OFF_BY_FIVE_ULPS])]
#[case::lower_holds_the_smaller([OFF_BY_FIVE_ULPS, -OFF_BY_FIVE_ULPS, -1.0, 1.0])]
fn tolerated_mirror_difference_is_not_one_row_s_surplus(#[case] values: [f64; 4]) {
    let factor = reduce(&[0, 2, 4], &[0, 1, 0, 1], &values).expect("tolerated mirrors");
    assert_eq!(floats(&factor), [true], "every stored row sums to zero");
}

/// Ten sub-ulp duplicates are absorbed one way and accumulate the other: no surplus on a row summing to zero.
#[test]
fn coalescing_additions_are_inside_the_error_allowance() {
    let half = f64::EPSILON / 2.0;
    let (mut row_ptrs, mut columns, mut values) = (vec![0u32], Vec::new(), Vec::new());
    for row in 0..2u32 {
        columns.extend(std::iter::repeat_n(row, 10));
        values.extend(std::iter::repeat_n(half, 10));
        columns.extend([row, 1 - row]);
        values.extend([1.0, -1.0]);
        columns.extend(std::iter::repeat_n(1 - row, 10));
        values.extend(std::iter::repeat_n(-half, 10));
        row_ptrs.push(columns.len() as u32);
    }
    let factor = reduce(&row_ptrs, &columns, &values).expect("coalesced duplicates");
    assert_eq!(
        floats(&factor),
        [true],
        "duplicates coalescing to a balanced Laplacian"
    );
}

/// Both ends of the row-scale range, where an absolute floor fails at one end or the other.
#[rstest]
#[case::at_1e12_scale(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1e12 + 100.0, -1e12, -1e12, 1e12 + 100.0],
    [1.0, 1.0],
    [0.01, 0.01]
)]
#[case::at_5e_11_scale(&[0, 1, 2], &[0, 1], &[5e-11, 5e-11], [1.0, 2.0], [1.0 / 5e-11, 2.0 / 5e-11])]
// 1e9 times the error the row's own additions could carry.
#[case::surplus_far_below_any_absolute_floor(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1e-6 + 6e-15, -1e-6, -1e-6, 1e-6 + 6e-15],
    [1.0, 1.0],
    [1.0 / 6e-15, 1.0 / 6e-15]
)]
fn genuine_surplus_at_either_scale_is_augmented_and_solves(
    #[case] row_ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
    #[case] rhs: [f64; 2],
    #[case] expected: [f64; 2],
) {
    let factor = reduce(row_ptrs, columns, values).expect("genuine surplus");
    assert!(factor.components().all(|component| !component.floats()));
    solves_to(&factor, &rhs, &expected);
}

/// The path 0-1-2 by edges of `1e11` and 1: rows 0 and 1 cancel, and only vertex 2's `1e-3` grounds it. A share of `tr M` would be more than that ground.
#[test]
fn a_heavy_edge_leaves_a_light_ground_its_size() {
    let heavy = 1e11_f64;
    let values = [
        heavy + 10.0,
        -heavy,
        -heavy,
        heavy - 9.0,
        -1.0,
        -1.0,
        1.0 + 1e-3,
    ];
    let factor = reduce(&[0, 2, 5, 7], &[0, 1, 0, 1, 2, 1, 2], &values).expect("admitted");
    assert_eq!(factor.clamps().len(), 1, "a deficit past rounding");
    let x = factor.solve(&[1.0, 0.0, 0.0]).expect("solves");
    // From rationals.
    let exact = 1001.0;
    assert!((x[0] / exact - 1.0_f64).abs() < 5e-3, "{:e}", x[0]);
}

/// A surplus in range that the clamps' energy would take below it stays whole.
#[test]
fn a_surplus_at_the_range_floor_is_not_relieved_away() {
    let d = 1e-282_f64;
    let values = [d * (1.0 + 1.5e-10), -d, -d, d * (1.0 - 1e-10)];
    let factor = reduce(&[0, 2, 4], &[0, 1, 0, 1], &values).expect("in range");
    assert_eq!(floats(&factor), [false]);
}

/// `M1`'s `residues` on the path whose edges are `weights`, as CSR rows.
fn path(weights: &[f64], residues: &[f64]) -> Result<ApproxInverse<f64>, BuildError> {
    let n = residues.len();
    let (mut ptrs, mut columns, mut values) = (vec![0u32], vec![], vec![]);
    for (i, residue) in residues.iter().enumerate() {
        let before = i.checked_sub(1).map_or(0.0, |e| weights[e]);
        let after = weights.get(i).copied().unwrap_or(0.0);
        let diagonal = before + after + residue;
        let row = [(i.wrapping_sub(1), -before), (i, diagonal), (i + 1, -after)];
        for (j, value) in row.into_iter().filter(|&(j, _)| j < n) {
            columns.push(j as u32);
            values.push(value);
        }
        ptrs.push(columns.len() as u32);
    }
    reduce(&ptrs, &columns, &values)
}

/// Its surplus is the deficit's twin but for 8ε, so the pair is singular to rounding.
#[test]
fn a_clamped_pair_singular_to_rounding_floats() {
    let short = 2f64.powi(-32);
    let factor = path(&[1.0], &[-short, short + 8.0 * f64::EPSILON]).expect("admitted");
    assert_eq!(factor.clamps().len(), 1, "a deficit past rounding");
    assert_eq!(floats(&factor), [true]);
}

/// Eight surpluses of `2^1021` add up past `f64::MAX`.
#[test]
fn surpluses_whose_sum_overflows_still_ground() {
    let weight = 2f64.powi(1019);
    let mut residues = [2f64.powi(1021); 9];
    residues[8] = -weight * 2f64.powi(-31);
    let factor = path(&[weight; 8], &residues).expect("in range");
    assert_eq!(floats(&factor), [false]);
}

/// Row 0's ground is half the range floor: reported, though rows 1 and 2 leave a surplus in range.
#[test]
fn a_ground_below_the_range_is_reported_beside_a_clamp() {
    let floor = 2f64.powi(-970);
    let residues = [0.5, 2.0, -(2f64.powi(-31))].map(|r| r * floor);
    let error = path(&[floor, 2.0 * floor], &residues).err();
    assert!(
        matches!(error, Some(BuildError::OutOfRange { vertex: 0 })),
        "{error:?}"
    );
}

/// A bridge of `2^-52` joins a pair whose surplus is its deficit's twin to a real ground, beside an edge of 1024: the pair keeps no more than the bridge carries.
#[test]
fn a_twin_behind_a_weak_bridge_grounds_no_more_than_the_bridge() {
    let twin = 2f64.powi(-31);
    let weights = [1.0, 2f64.powi(-52), 2f64.powi(-7), 1024.0];
    let factor = path(&weights, &[-twin, twin, twin, 0.0, 0.0]).expect("admitted");
    let x = factor.solve(&[0.0, 1.0, 0.0, 0.0, 0.0]).expect("solves");
    // From rationals.
    let exact = 4.5080041e15;
    assert!((0.4..1.1).contains(&(x[1] / exact)), "{:e}", x[1]);
}
