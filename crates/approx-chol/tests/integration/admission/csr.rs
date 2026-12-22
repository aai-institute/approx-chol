use approx_chol::input::{
    BipartiteFactorWidth2, CsrNames, CsrRef, FactorWidth1, FactorWidth2, InputError, Laplacian,
    TriangleCsrRef,
};
use approx_chol::{factorize, ApproxInverse, BuildError, Scalar};
use rstest::rstest;

use crate::common::bits::bits;
use crate::common::entry::cast_all;
use crate::common::grid::grid;
use crate::common::out_of_range::{F32_FLOOR, FLOOR};
use crate::common::solve::Solve;

use super::{assert_names_a_defect, reduce, reduce_upper};

/// The same matrix with every row's entries reversed, which forces the canonicalizing copy.
fn reversed_rows<T: Copy>(row_ptrs: &[u32], columns: &[u32], values: &[T]) -> (Vec<u32>, Vec<T>) {
    let (mut reversed_columns, mut reversed_values) = (Vec::new(), Vec::new());
    for span in row_ptrs.windows(2) {
        let span = span[0] as usize..span[1] as usize;
        reversed_columns.extend(columns[span.clone()].iter().rev());
        reversed_values.extend(values[span].iter().rev());
    }
    (reversed_columns, reversed_values)
}

#[rstest]
#[case::missing_transpose(
    &[0, 2, 3],
    &[0, 1, 1],
    &[1.0, -1.0, 1.0],
    &[InputError::NotSymmetric { row: 0 }, InputError::NotSymmetric { row: 1 }],
)]
// The lower entry is stored and its upper is absent: the mirror cursor skips past it.
#[case::missing_upper_mirror(
    &[0, 1, 3],
    &[0, 0, 1],
    &[1.0, -1.0, 1.0],
    &[InputError::NotSymmetric { row: 0 }, InputError::NotSymmetric { row: 1 }],
)]
#[case::unequal_transpose(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1.0, -1.0, -2.0, 2.0],
    &[InputError::NotSymmetric { row: 0 }, InputError::NotSymmetric { row: 1 }],
)]
#[case::mirrors_nine_epsilons_apart(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[2.0, -1.0, -(1.0 + 9.0 * f64::EPSILON), 2.0],
    &[InputError::NotSymmetric { row: 0 }, InputError::NotSymmetric { row: 1 }],
)]
// A gap that is rounding beside the diagonals and not beside the edge: each triangle factors to another operator. Here a weak edge joins two unit ones, its conductance stated only by these entries.
#[case::weak_edge_with_mirrors_far_apart(
    &[0, 2, 5, 8, 10],
    &[0, 1, 0, 1, 2, 1, 2, 3, 2, 3],
    &[1.0, -1.0, -1.0, 1.0, -1e-16, -5e-16, 1.0, -1.0, -1.0, 1.0],
    &[InputError::NotSymmetric { row: 1 }],
)]
#[case::stored_nan(&[0, 1], &[0], &[f64::NAN], &[InputError::OutOfRange { parameter: "values", entry: 0 }])]
#[case::stored_infinity_off_the_diagonal(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1.0, f64::NEG_INFINITY, f64::NEG_INFINITY, 1.0],
    &[InputError::OutOfRange { parameter: "values", entry: 1 }],
)]
// Descending columns in row 0, so the row must be the caller's, not the canonical copy's.
#[case::stored_nan_in_a_later_row_of_non_canonical_input(
    &[0, 2, 5, 7],
    &[1, 0, 2, 1, 0, 2, 1],
    &[-1.0, 1.0, -1.0, 2.0, f64::NAN, 1.0, -1.0],
    &[InputError::OutOfRange { parameter: "values", entry: 4 }],
)]
#[case::overflow_via_coalesced_duplicates(
    &[0, 3, 6],
    &[0, 1, 1, 0, 0, 1],
    &[f64::MAX, -f64::MAX, -f64::MAX, -f64::MAX, -f64::MAX, f64::MAX],
    &[InputError::OutOfRange { parameter: "values", entry: 1 }, InputError::OutOfRange { parameter: "values", entry: 3 }],
)]
#[case::overflow_via_duplicate_diagonal(
    &[0, 2],
    &[0, 0],
    &[f64::MAX, f64::MAX],
    &[InputError::OutOfRange { parameter: "values", entry: 0 }],
)]
#[case::diagonal_past_a_quarter_of_the_maximum(&[0, 1], &[0], &[f64::MAX], &[InputError::Diagonal { row: 0 }])]
// Normal diagonals; the edge's pivot alone would have no finite inverse (#163).
#[case::subnormal_edge(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1.0, -1e-310, -1e-310, 1.0],
    &[InputError::OutOfRange { parameter: "values", entry: 1 }],
)]
#[case::subnormal_diagonal(&[0, 1], &[0], &[1e-310], &[InputError::OutOfRange { parameter: "values", entry: 0 }])]
#[case::normal_edge_below_min_positive_over_epsilon(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1.0, -FLOOR / 2.0, -FLOOR / 2.0, 1.0],
    &[InputError::OutOfRange { parameter: "values", entry: 1 }],
)]
#[case::subnormal_edge_in_a_later_row(
    &[0, 1, 3, 5],
    &[0, 1, 2, 1, 2],
    &[1.0, 1.0, -1e-310, -1e-310, 1.0],
    &[InputError::OutOfRange { parameter: "values", entry: 2 }],
)]
#[case::negative_diagonal(
    &[0, 1],
    &[0],
    &[-1.0],
    &[InputError::Diagonal { row: 0 }],
)]
#[case::zero_diagonal_beside_an_edge(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[0.0, -1.0, -1.0, 1.0],
    &[InputError::Diagonal { row: 0 }],
)]
// Components {0, 2} and {1, 3}: the vertex is in the caller's numbering, not the block's.
#[case::nonpositive_diagonal_in_an_interleaved_later_block(
    &[0, 2, 4, 6, 8],
    &[0, 2, 1, 3, 0, 2, 1, 3],
    &[1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0],
    &[InputError::Diagonal { row: 3 }],
)]
// Each stated value is checked where it is stored, before repeated columns merge.
#[case::duplicates_below_the_floor_merging_in_range(&[0, 2], &[0, 0], &[FLOOR / 2.0, FLOOR / 2.0], &[InputError::OutOfRange { parameter: "values", entry: 0 }])]
#[case::cancelling_subnormal_duplicates(&[0, 2], &[0, 0], &[1e-310, -1e-310], &[InputError::OutOfRange { parameter: "values", entry: 0 }])]
// The upper entry is in range; its mirror below the diagonal is not.
#[case::lower_mirror_below_the_floor(&[0, 2, 4], &[0, 1, 0, 1], &[2.0, -1.0, -FLOOR / 2.0, 2.0], &[InputError::OutOfRange { parameter: "values", entry: 2 }])]
fn out_of_class_input_is_rejected_at_its_reported_position(
    #[case] row_ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
    #[case] defects: &[InputError],
) {
    let observed = CsrRef::new(row_ptrs.len() - 1, row_ptrs, columns, values)
        .expect_err("rejected at construction");
    assert_names_a_defect(observed, defects);
    let (mut row_ptrs, mut columns, mut values) =
        (row_ptrs.to_vec(), columns.to_vec(), values.to_vec());
    let (n, names, double) = (row_ptrs.len() - 1, CsrNames::CSR_REF, Scalar::F64);
    let in_place = CsrRef::in_place(n, &mut row_ptrs, &mut columns, &mut values, names, double);
    assert_eq!(in_place.expect_err("rejected in place"), observed);
}

#[rstest]
// Every entry in range and the matrix GDD, but the centre's `Σ|a_ij|` passes `MAX/4`.
#[case::absolute_row_sum_past_a_quarter_of_the_maximum(
    &[0, 3, 5, 7],
    &[0, 1, 2, 0, 1, 0, 2],
    &[
        f64::MAX / 4.0,
        -0.6 * (f64::MAX / 4.0),
        -0.6 * (f64::MAX / 4.0),
        -0.6 * (f64::MAX / 4.0),
        f64::MAX / 4.0,
        -0.6 * (f64::MAX / 4.0),
        f64::MAX / 4.0,
    ],
    &[BuildError::OutOfRange { vertex: 0 }],
)]
// Every value in range, but each row's residue `FLOOR/2` is past its band: a derived ground the floor cannot hold.
#[case::derived_ground_below_the_floor_past_its_band(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1.5 * FLOOR, -FLOOR, -FLOOR, 1.5 * FLOOR],
    &[BuildError::OutOfRange { vertex: 0 }, BuildError::OutOfRange { vertex: 1 }],
)]
fn in_class_input_whose_computed_sums_leave_the_range_is_rejected_at_its_row(
    #[case] row_ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
    #[case] defects: &[BuildError],
) {
    let observed = reduce(row_ptrs, columns, values).expect_err("out of range at build");
    assert_names_a_defect(observed, defects);
}

#[rstest]
#[case::entry_below_the_diagonal(
    &[0, 1, 3],
    &[0, 0, 1],
    &[1.0, -1.0, 1.0],
    &[InputError::OutsideTriangle { row: 1 }],
)]
#[case::entry_below_the_diagonal_in_non_canonical_input(
    &[0, 2, 4],
    &[1, 0, 1, 0],
    &[-1.0, 1.0, 1.0, -1.0],
    &[InputError::OutsideTriangle { row: 1 }],
)]
#[case::entry_below_the_diagonal_after_a_stored_zero(
    &[0, 2, 4, 7],
    &[0, 1, 1, 2, 0, 1, 2],
    &[1.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0],
    &[InputError::OutsideTriangle { row: 2 }],
)]
#[case::stored_nan(
    &[0, 2, 3],
    &[0, 1, 1],
    &[1.0, f64::NAN, 1.0],
    &[InputError::OutOfRange { parameter: "values", entry: 1 }],
)]
#[case::duplicates_below_the_floor_merging_in_range(&[0, 2], &[0, 0], &[FLOOR / 2.0, FLOOR / 2.0], &[InputError::OutOfRange { parameter: "values", entry: 0 }])]
fn out_of_class_upper_storage_is_rejected_at_its_reported_position(
    #[case] row_ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
    #[case] defects: &[InputError],
) {
    let observed = TriangleCsrRef::upper(row_ptrs.len() - 1, row_ptrs, columns, values)
        .expect_err("rejected at construction");
    assert_names_a_defect(observed, defects);
}

/// A residue below the floor within its band is rounding, not a ground: the block floats.
#[test]
fn a_derived_ground_below_the_floor_within_its_band_is_rounding() {
    let (d, edge) = (FLOOR * (1.0 + 2.0 * f64::EPSILON), -FLOOR);
    let values = [FLOOR, edge, edge, d];
    let csr = CsrRef::new(2, &[0, 2, 4], &[0, 1, 0, 1], &values).unwrap();
    let factor = factorize(csr).expect("rounding, not a ground");
    assert!(factor.components().all(|component| component.floats()));
}

/// A stored zero is absent in every CSR form, so upper storage admits one below the diagonal.
#[test]
fn upper_csr_accepts_a_stored_zero_below_the_diagonal() {
    let rhs = [1.0, 0.0, -1.0];
    let plain = reduce_upper(
        &[0, 2, 4, 5],
        &[0, 1, 1, 2, 2],
        &[1.0, -1.0, 2.0, -1.0, 1.0],
    );
    let plain = debug_and_bits(&plain.expect("the path Laplacian factors"), &rhs);
    let (row_ptrs, columns, values) = (
        [0, 2, 4, 6],
        [0, 1, 1, 2, 0, 2],
        [1.0, -1.0, 2.0, -1.0, 0.0, 1.0],
    );
    let (reversed_columns, reversed_values) = reversed_rows(&row_ptrs, &columns, &values);
    let summed = (
        [0, 2, 4, 7],
        [0, 1, 1, 2, 0, 0, 2],
        [1.0, -1.0, 2.0, -1.0, 1.0, -1.0, 1.0],
    );
    for (label, row_ptrs, columns, values) in [
        ("as given", &row_ptrs[..], &columns[..], &values[..]),
        ("reversed", &row_ptrs, &reversed_columns, &reversed_values),
        ("repeats summing to zero", &summed.0, &summed.1, &summed.2),
    ] {
        let factor =
            reduce_upper(row_ptrs, columns, values).expect("a stored zero couples nothing");
        assert_eq!(debug_and_bits(&factor, &rhs), plain, "{label}");
    }
}

/// Shapes a stricter check would reject, admitted as given and through the canonicalizing copy.
#[rstest]
#[case::one_ulp_transpose_difference(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[2.0, -1.0, -f64::from_bits(1.0f64.to_bits() + 1), 2.0],
)]
#[case::eight_ulp_transpose_difference(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[2.0, -1.0, -(1.0 + 8.0 * f64::EPSILON), 2.0],
)]
#[case::transposes_equal_only_after_coalescing(
    &[0, 3, 6],
    &[0, 1, 1, 0, 0, 1],
    &[2.0, -0.25, -0.75, -0.5, -0.5, 2.0],
)]
#[case::stored_zero_without_a_mirror(&[0, 2, 3], &[0, 1, 1], &[1.0, 0.0, 1.0])]
#[case::block_diagonal_sddm(
    &[0, 2, 4, 6, 8],
    &[0, 1, 0, 1, 2, 3, 2, 3],
    &[5.0, -1.0, -1.0, 4.0, 5.0, -1.0, -1.0, 4.0],
)]
// Generalized dominance: a signature folds it into a Z-matrix.
#[case::positive_off_diagonal(&[0, 2, 4], &[0, 1, 0, 1], &[5.0, 1.0, 1.0, 4.0])]
#[case::diagonal_at_a_quarter_of_the_maximum(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[f64::MAX / 4.0, -(f64::MAX / 4.0) / 2.0, -(f64::MAX / 4.0) / 2.0, f64::MAX / 4.0],
)]
#[case::edge_at_min_positive_over_epsilon(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[1.0, -FLOOR, -FLOOR, 1.0],
)]
fn in_class_input_is_admitted_on_both_paths(
    #[case] row_ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
) {
    let (reversed_columns, reversed_values) = reversed_rows(row_ptrs, columns, values);
    let given = reduce(row_ptrs, columns, values).expect("as given");
    let copied = reduce(row_ptrs, &reversed_columns, &reversed_values).expect("reversed");
    assert_eq!(format!("{given:?}"), format!("{copied:?}"));
}

/// Repeats whose sum depends on its order, in rows sorted and not: in place leaves the canonical rows first and factors to the copy's bits.
#[rstest]
#[case::unsorted_with_repeats(
    &[0, 5, 6, 10],
    &[2, 0, 2, 0, 2, 1, 2, 0, 0, 0],
    &[1e16, 4.0, -1e16, 3.0, -1.0, 5.0, 9.0, 1e16, -1e16, -1.0],
    &[0, 2, 3, 5],
    &[0, 2, 1, 0, 2],
    &[7.0, -1.0, 5.0, -1.0, 9.0],
)]
#[case::empty_row_between(
    &[0, 2, 2, 5],
    &[2, 0, 2, 0, 2],
    &[-1.0, 2.0, 1.0, -1.0, 1.0],
    &[0, 2, 2, 4],
    &[0, 2, 0, 2],
    &[2.0, -1.0, -1.0, 2.0],
)]
#[case::sorted(
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[2.0, -1.0, -1.0, 2.0],
    &[0, 2, 4],
    &[0, 1, 0, 1],
    &[2.0, -1.0, -1.0, 2.0],
)]
fn in_place_factors_as_the_copy_and_leaves_canonical_rows(
    #[case] row_ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
    #[case] kept_ptrs: &[u32],
    #[case] kept_columns: &[u32],
    #[case] kept_values: &[f64],
) {
    let n = row_ptrs.len() - 1;
    let rhs: Vec<f64> = (1..=n).map(|i| i as f64).collect();
    let copied = reduce(row_ptrs, columns, values).expect("admitted");
    let (mut ptrs, mut cols, mut vals) = (row_ptrs.to_vec(), columns.to_vec(), values.to_vec());
    let (names, double) = (CsrNames::CSR_REF, Scalar::F64);
    let csr = CsrRef::in_place(n, &mut ptrs, &mut cols, &mut vals, names, double);
    let in_place = factorize(csr.expect("admitted in place")).expect("factors");
    assert_eq!(
        debug_and_bits(&in_place, &rhs),
        debug_and_bits(&copied, &rhs)
    );
    let kept = kept_columns.len();
    assert_eq!(ptrs, kept_ptrs);
    assert_eq!((&cols[..kept], &vals[..kept]), (kept_columns, kept_values));
}

/// `f64` mirrors that `f32` rounded apart are judged by its epsilon, at `f64`'s range; `f32` ones by no finer one than their own.
#[rstest]
#[case::eight_epsilons(1.0, 8.0, true)]
#[case::nine_epsilons(1.0, 9.0, false)]
#[case::past_the_f32_maximum(1e39, 8.0, true)]
fn mirrors_f32_rounded_apart_are_symmetric_within_its_epsilon(
    #[case] scale: f64,
    #[case] gap: f64,
    #[case] admitted: bool,
) {
    let (mut ptrs, mut cols, names) = ([0u32, 2, 4], [0, 1, 0, 1], CsrNames::CSR_REF);
    let values = [2.0, -1.0, -1.0 - gap * f64::from(f32::EPSILON), 2.0];
    let (mut wide, single) = (values.map(|v| scale * v), Scalar::F32);
    let csr = CsrRef::in_place(2, &mut ptrs, &mut cols, &mut wide, names, single);
    assert_eq!(csr.is_ok(), admitted);
    let (mut own, double) = (values.map(|v| v as f32), Scalar::F64);
    let csr = CsrRef::in_place(2, &mut ptrs, &mut cols, &mut own, names, double);
    assert_eq!(csr.is_ok(), admitted);
}

#[rstest]
#[case::csr(factorize(CsrRef::<f64>::new(0, &[0], &[], &[]).unwrap()).expect("CSR"))]
#[case::upper_csr(factorize(TriangleCsrRef::<f64>::upper(0, &[0], &[], &[]).unwrap()).expect("upper CSR"))]
#[case::laplacian(
    factorize(Laplacian::new(0, &[0u32; 0], &[]).unwrap()).expect("Laplacian")
)]
#[case::factor_width_2(
    factorize(FactorWidth2::new(0, (&[0u32; 0], &[]), (&[], &[])).unwrap()).expect("factor-width-2 Gram")
)]
#[case::bipartite_factor_width_2(factorize(
    BipartiteFactorWidth2::new(
        FactorWidth1::new(0, &[0u32; 0]).unwrap(),
        FactorWidth1::new(0, &[]).unwrap()
    )
    .unwrap(),
)
.expect("bipartite factor-width-2 Gram"))]
fn an_empty_system_is_admitted_by_every_entry_point(#[case] factor: ApproxInverse) {
    assert_eq!((factor.n(), factor.components().len()), (0, 0));
}

#[test]
fn a_dimension_past_the_largest_row_count_is_a_row_pointer_length_mismatch() {
    assert_row_pointer_length_mismatch(u32::MAX as usize);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn a_dimension_past_u32_reaches_the_row_pointer_length_check() {
    assert_row_pointer_length_mismatch(1 << 32);
}

fn assert_row_pointer_length_mismatch(n: usize) {
    let expected = InputError::LengthMismatch {
        parameter: "row_ptrs",
        expected: n + 1,
        found: 1,
    };
    let csr = CsrRef::<f64>::new(n, &[0], &[], &[]);
    assert_eq!(csr.err(), Some(expected), "whole");
    let upper = TriangleCsrRef::<f64>::upper(n, &[0], &[], &[]);
    assert_eq!(upper.err(), Some(expected), "upper");
}

#[test]
fn a_diagonal_at_a_quarter_of_the_maximum_still_solves() {
    let quarter = f64::MAX / 4.0;
    let factor = reduce(&[0, 1], &[0], &[quarter]).expect("diagonal at the bound");
    let solution = factor.solve(&[quarter]).expect("solve");
    assert!((solution[0] - 1.0).abs() < 1e-12, "{solution:?}");
}

/// The #163 range in `f32`'s own bounds: `MIN_POSITIVE/EPSILON` is `2^-103`, not `f64`'s `2^-970`.
fn f32_pair(diagonal: f32, edge: f32) -> [f32; 4] {
    [diagonal, edge, edge, diagonal]
}

#[rstest]
#[case::subnormal_edge(
    1.0,
    -1e-40,
    &[InputError::OutOfRange { parameter: "values", entry: 1 }],
)]
#[case::normal_edge_below_the_floor(
    1.0,
    -F32_FLOOR / 2.0,
    &[InputError::OutOfRange { parameter: "values", entry: 1 }],
)]
#[case::diagonal_past_a_quarter_of_the_maximum(
    f32::MAX,
    -1.0,
    &[InputError::Diagonal { row: 0 }, InputError::Diagonal { row: 1 }],
)]
fn f32_out_of_range_input_is_rejected(
    #[case] diagonal: f32,
    #[case] edge: f32,
    #[case] defects: &[InputError],
) {
    let observed = CsrRef::new(2, &[0u32, 2, 4], &[0, 1, 0, 1], &f32_pair(diagonal, edge))
        .expect_err("out of f32 range");
    assert_names_a_defect(observed, defects);
}

#[rstest]
#[case::edge_at_the_floor(1.0, -F32_FLOOR)]
#[case::diagonal_at_a_quarter_of_the_maximum(f32::MAX / 4.0, -(f32::MAX / 4.0) / 2.0)]
fn f32_in_range_input_is_admitted(#[case] diagonal: f32, #[case] edge: f32) {
    reduce(&[0, 2, 4], &[0, 1, 0, 1], &f32_pair(diagonal, edge)).expect("inside f32 range");
}

fn grid_laplacian(rows: usize, cols: usize) -> (Vec<u32>, Vec<u32>, Vec<f64>) {
    let (row_ptrs, columns, values) = grid(rows, cols).csr(false);
    (cast_all(&row_ptrs), cast_all(&columns), values)
}

fn debug_and_bits(factor: &ApproxInverse, rhs: &[f64]) -> (String, Vec<u64>) {
    let solution = factor.solve(rhs).expect("solve");
    (format!("{factor:?}"), bits(&solution))
}

/// Descending columns force the canonicalizing copy; the `u64` copy is rewritten in its own index type.
#[test]
fn canonical_and_reordered_ingestion_agree_bit_for_bit() {
    let (row_ptrs, columns, values) = grid_laplacian(6, 7);
    let n = row_ptrs.len() - 1;
    let (reversed_columns, reversed_values) = reversed_rows(&row_ptrs, &columns, &values);
    let rhs: Vec<f64> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();

    let canonical = debug_and_bits(
        &factorize(CsrRef::new(n, &row_ptrs, &columns, &values).unwrap()).expect("grid"),
        &rhs,
    );
    let reordered = CsrRef::new(n, &row_ptrs, &reversed_columns, &reversed_values).unwrap();
    assert_eq!(
        canonical,
        debug_and_bits(&factorize(reordered).expect("grid"), &rhs)
    );

    let (wide_row_ptrs, wide_columns) = (
        cast_all::<u32, u64>(&row_ptrs),
        cast_all::<u32, u64>(&reversed_columns),
    );
    let wide = CsrRef::new(n, &wide_row_ptrs, &wide_columns, &reversed_values).unwrap();
    assert_eq!(
        canonical,
        debug_and_bits(&factorize(wide).expect("grid"), &rhs)
    );

    let upper = |row_ptrs: &[u32], columns: &[u32], values: &[f64]| {
        let (mut ptrs, mut kept_columns, mut kept_values) = (vec![0u32], Vec::new(), Vec::new());
        for (row, span) in row_ptrs.windows(2).enumerate() {
            for k in span[0] as usize..span[1] as usize {
                if columns[k] as usize >= row {
                    kept_columns.push(columns[k]);
                    kept_values.push(values[k]);
                }
            }
            ptrs.push(kept_columns.len() as u32);
        }
        (ptrs, kept_columns, kept_values)
    };
    for (label, columns, values) in [
        ("canonical", &columns, &values),
        ("reversed", &reversed_columns, &reversed_values),
    ] {
        let (ptrs, kept_columns, kept_values) = upper(&row_ptrs, columns, values);
        let triangle = TriangleCsrRef::upper(n, &ptrs, &kept_columns, &kept_values).unwrap();
        let triangle = factorize(triangle).expect("grid");
        assert_eq!(
            canonical,
            debug_and_bits(&triangle, &rhs),
            "{label} upper storage"
        );
    }
}

#[rstest]
#[case::negative(&[0, 1], &[0], &[-1.0], InputError::Diagonal { row: 0 })]
#[case::missing_diagonal(&[0, 1, 2], &[1, 1], &[-1.0, 1.0], InputError::Diagonal { row: 0 })]
#[case::incoming_edge(&[0, 2, 2], &[0, 1], &[1.0, -1.0], InputError::Diagonal { row: 1 })]
#[case::diagonal_past_a_quarter_of_the_maximum(&[0, 1], &[0], &[f64::MAX], InputError::Diagonal { row: 0 })]
#[case::duplicate_sum_below_floor(&[0, 2], &[0, 0], &[1.5 * FLOOR, -FLOOR], InputError::OutOfRange { parameter: "values", entry: 0 })]
fn upper_diagonal_defects_are_constructor_errors(
    #[case] ptrs: &[u32],
    #[case] columns: &[u32],
    #[case] values: &[f64],
    #[case] expected: InputError,
) {
    assert_eq!(
        TriangleCsrRef::upper(ptrs.len() - 1, ptrs, columns, values).unwrap_err(),
        expected
    );
}

#[test]
fn an_unsorted_view_is_copy_and_builds_as_its_canonical_form_each_time() {
    let rhs = [1.0, -1.0];
    let canonical = CsrRef::new(2, &[0, 2, 4], &[0, 1, 0, 1], &[2.0, -1.0, -1.0, 2.0]).unwrap();
    let expected = debug_and_bits(&factorize(canonical).unwrap(), &rhs);
    let ptrs = [0, 3, 6];
    let columns = [1, 0, 1, 1, 0, 0];
    let values = [-0.25, 2.0, -0.75, 2.0, -0.25, -0.75];
    let csr = CsrRef::new(2, &ptrs, &columns, &values).unwrap();
    let input = approx_chol::input::Input::from(csr);
    for view in [input, input, csr.into()] {
        assert_eq!(debug_and_bits(&factorize(view).unwrap(), &rhs), expected);
    }
    let triangle =
        TriangleCsrRef::upper(2, &[0, 3, 4], &[1, 0, 1, 1], &[-0.25, 2.0, -0.75, 2.0]).unwrap();
    for view in [triangle, triangle] {
        assert_eq!(debug_and_bits(&factorize(view).unwrap(), &rhs), expected);
    }
}

const SCIPY: CsrNames = CsrNames {
    row_ptrs: "indptr",
    col_indices: "indices",
    values: "data",
};

/// One case per check that names an array.
#[rstest]
#[case::row_ptrs_length(2, &[0, 1], &[0], &[1.0], InputError::LengthMismatch { parameter: "indptr", expected: 3, found: 2 })]
#[case::values_length(1, &[0, 1], &[0], &[], InputError::LengthMismatch { parameter: "data", expected: 1, found: 0 })]
#[case::col_indices_length(1, &[0, 2], &[0], &[1.0], InputError::LengthMismatch { parameter: "indices", expected: 2, found: 1 })]
#[case::negative_last_row_ptr(1, &[0, -1], &[], &[], InputError::IndexOutOfRange { parameter: "indptr", entry: 1 })]
#[case::negative_first_row_ptr(1, &[-1, 0], &[], &[], InputError::IndexOutOfRange { parameter: "indptr", entry: 0 })]
#[case::offset_row_ptrs(1, &[1, 2], &[0, 0], &[1.0, 1.0], InputError::RowPtrs { parameter: "indptr", row: 0 })]
#[case::decreasing_row_ptrs(3, &[0, 2, 1, 2], &[0, 1], &[1.0, 1.0],InputError::RowPtrs { parameter: "indptr", row: 1 })]
#[case::column_out_of_range(1, &[0, 1], &[1], &[1.0], InputError::IndexOutOfRange { parameter: "indices", entry: 0 })]
#[case::diagonal_value(1, &[0, 1], &[0], &[f64::NAN], InputError::OutOfRange { parameter: "data", entry: 0 })]
#[case::upper_value(2, &[0, 2, 3], &[0, 1, 1], &[1.0, f64::NAN, 1.0], InputError::OutOfRange { parameter: "data", entry: 1 })]
#[case::unsorted_value(2, &[0, 2, 4], &[1, 0, 0, 1], &[-1.0, f64::NAN, -1.0, 1.0], InputError::OutOfRange { parameter: "data", entry: 1 })]
#[case::coalesced_sum(1, &[0, 2], &[0, 0], &[f64::MAX, f64::MAX], InputError::OutOfRange { parameter: "data", entry: 0 })]
fn a_named_csr_names_each_array_by_the_callers_name(
    #[case] n: usize,
    #[case] row_ptrs: &[i32],
    #[case] columns: &[i32],
    #[case] values: &[f64],
    #[case] expected: InputError,
) {
    let observed = CsrRef::named(n, row_ptrs, columns, values, SCIPY).unwrap_err();
    assert_eq!(observed, expected);
}
