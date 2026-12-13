#![cfg(feature = "serde")]

use approx_chol::input::{BipartiteFactorWidth2, CsrRef, FactorWidth1, Laplacian, Sddm};
use approx_chol::{factorize_with, ApproxInverse, Config, FrustratedRoute, Header, ScalingPolicy};
use approx_chol::{SchurMode, Threads};
use rstest::rstest;

use crate::common::bits::bits;
use crate::common::gram::{dense_csr, matrix};
use crate::common::solve::Solve;
use crate::common::threads;

fn factors(config: Config) -> Vec<ApproxInverse> {
    let (left, right, per_row) = (12_000u32, 400u32, 12u32);
    let rows: Vec<u32> = (0..left * per_row).map(|k| k / per_row).collect();
    let cols: Vec<u32> = (0..left * per_row)
        .map(|k| (k * 7 + k / per_row) % right)
        .collect();
    let slope: Vec<f64> = (0..rows.len())
        .map(|k| 1.0 + (k % 5) as f64 / 4.0)
        .collect();
    let gram = BipartiteFactorWidth2::new(
        FactorWidth1::valued(left as usize, &rows, &slope).unwrap(),
        FactorWidth1::new(right as usize, &cols).unwrap(),
    )
    .unwrap();
    let bipartite = factorize_with(gram, config, ScalingPolicy::default()).unwrap();

    let (a, b): (Vec<u32>, Vec<u32>) = (0..60u32)
        .filter(|i| i % 20 != 19)
        .map(|i| (i, i + 1))
        .unzip();
    let ground: Vec<f64> = (0..61).map(|i| if i < 20 { 0.0 } else { 0.5 }).collect();
    let laplacian = Sddm::new(Laplacian::new(61, &a, &b).unwrap(), &ground).unwrap();
    let laplacian = factorize_with(laplacian, config, ScalingPolicy::default()).unwrap();

    let (c, d): (Vec<u32>, Vec<u32>) = (0..58u32).map(|i| (i, i + 1 + i % 2)).unzip();
    let cell: Vec<f64> = (0..c.len())
        .map(|k| if k % 3 == 0 { -1.0 } else { 1.0 })
        .collect();
    let (ptrs, columns, values) = dense_csr(&matrix(60, &c, &d, &vec![1.0; c.len()], &cell));
    let signed = CsrRef::new(60, &ptrs, &columns, &values).unwrap();
    let signed = factorize_with(signed, config, ScalingPolicy::default()).unwrap();
    vec![bipartite, laplacian, signed]
}

fn configs() -> [Config; 3] {
    let exact = Config {
        complement: SchurMode::Exact,
        exact_max_dim: 0,
        ..Config::default()
    };
    let signed = Config {
        frustrated: FrustratedRoute::Signed,
        exact_max_dim: 0,
        ..Config::default()
    };
    [Config::default(), exact, signed]
}

fn bits_at(factor: &ApproxInverse, threads: Threads) -> Vec<u64> {
    let b: Vec<f64> = (0..factor.n()).map(|i| (i % 7) as f64 - 3.0).collect();
    bits(&factor.solve_at(&b, threads).unwrap())
}

fn through_postcard(factor: &ApproxInverse) -> ApproxInverse {
    let bytes = postcard::to_stdvec(factor).unwrap();
    let back: ApproxInverse = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(postcard::to_stdvec(&back).unwrap(), bytes);
    back
}

fn through_json(factor: &ApproxInverse) -> ApproxInverse {
    let json = serde_json::to_string(factor).unwrap();
    let back: ApproxInverse = serde_json::from_str(&json).unwrap();
    assert_eq!(serde_json::to_string(&back).unwrap(), json);
    back
}

#[rstest]
#[case::postcard(through_postcard)]
#[case::json(through_json)]
fn round_trip_solves_bit_identically(#[case] round_trip: fn(&ApproxInverse) -> ApproxInverse) {
    let defaults = factors(Config::default());
    assert!(defaults
        .iter()
        .flat_map(ApproxInverse::components)
        .any(|component| component.floats()));
    // The forward's leaves are not persisted: only `Debug` shows that a block split into them and that loading rebuilt them.
    let splits_forward = |factor: &ApproxInverse| {
        let shown = format!("{factor:?}");
        (shown.split("leaves: [").skip(1))
            .any(|rest| rest[..rest.find(']').unwrap()].matches(',').count() > 1)
    };
    assert!(
        splits_forward(&defaults[0]),
        "a block splits its forward into leaves"
    );
    for config in configs() {
        for factor in factors(config) {
            let back = round_trip(&factor);
            assert_eq!(format!("{back:?}"), format!("{factor:?}"));
            for threads in threads::BUDGETS {
                assert_eq!(bits_at(&factor, threads), bits_at(&back, threads));
            }
        }
    }
}

#[test]
fn corrupt_bytes_error_instead_of_panicking() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    for factor in factors(Config::default()) {
        let bytes = postcard::to_stdvec(&factor).unwrap();
        for trial in 0..500 {
            let mut corrupt = bytes.clone();
            let at = next() % corrupt.len();
            match trial % 3 {
                0 => corrupt[at] = next() as u8,
                1 => corrupt[at] ^= 1 << (next() % 8),
                _ => corrupt.truncate(at),
            }
            if let Ok(factor) = postcard::from_bytes::<ApproxInverse>(&corrupt) {
                drop(bits_at(&factor, threads::ONE));
            }
        }
    }
}

fn varint(mut x: u64, bytes: &mut Vec<u8>) {
    while x >= 0x80 {
        bytes.push(x as u8 | 0x80);
        x >>= 7;
    }
    bytes.push(x as u8);
}

/// A block's segment as the bytes hold it.
#[derive(serde::Serialize)]
enum Segment {
    Run { start: usize, len: usize },
}

/// An order's listed vertices as the bytes hold them.
#[derive(serde::Serialize)]
enum Listed<'a> {
    U32(&'a [u32]),
}

/// The header, an order listing `dead` with one block's segment, the run `0..run`, and that block of index tag `tag` up to its parts.
fn one_block_head(tag: u8, run: usize, dead: &[u32]) -> Vec<u8> {
    let segments = [Segment::Run { start: 0, len: run }];
    let order = (Header::of::<f64>(), Listed::U32(dead), &segments[..]);
    let mut bytes = postcard::to_stdvec(&order).unwrap();
    bytes.extend([tag, 1]);
    bytes
}

/// The header and the order of one `u32` block on `0..n`, up to its parts.
fn one_block_factor(n: u64) -> Vec<u8> {
    one_block_head(0, n as usize, &[])
}

/// A factor of one `u32` block of identity `F` on vertices `0..65` whose elimination has `rows` empty rows of `C`, cut off before its Cholesky.
fn truncated_elimination(rows: u64, n_cols: u64) -> Vec<u8> {
    let mut bytes = one_block_factor(65);
    bytes.extend([0, 1]);
    varint(rows + 1, &mut bytes);
    bytes.extend(std::iter::repeat_n(0, rows as usize + 1));
    bytes.extend([0, 0]);
    varint(n_cols, &mut bytes);
    varint(rows, &mut bytes);
    (0..rows).for_each(|_| bytes.extend(1.0f64.to_le_bytes()));
    bytes
}

#[rstest]
#[case::dimension_overflows(3, u64::MAX)]
#[case::transpose_overflows(10_001, 1 << 62)]
#[case::one_more_kept(3, 4)]
fn an_elimination_keeping_more_columns_than_rows_is_corrupt(
    #[case] rows: u64,
    #[case] n_cols: u64,
) {
    let error = postcard::from_bytes::<ApproxInverse>(&truncated_elimination(rows, n_cols));
    assert_eq!(error.unwrap_err(), postcard::Error::SerdeDeCustom);
}

#[rstest]
#[case::kept_in_place(3)]
#[case::transposed(10_001)]
fn an_elimination_keeping_at_most_its_rows_decodes_up_to_the_cut(#[case] rows: u64) {
    let error = postcard::from_bytes::<ApproxInverse>(&truncated_elimination(rows, rows));
    assert_eq!(
        error.unwrap_err(),
        postcard::Error::DeserializeUnexpectedEnd
    );
}

/// An edge `0–1` grounded at `0`, beside a vertex `2` no entry couples.
fn with_isolated_vertex() -> ApproxInverse {
    let edge = Laplacian::new(3, &[0u32], &[1]).unwrap();
    factorize_with(
        Sddm::new(edge, &[1.0, 0.0, 2.0]).unwrap(),
        Config::default(),
        ScalingPolicy::default(),
    )
    .unwrap()
}

/// A path on `0..4` beside two zero vertices, so the factor carries dead vertices.
fn with_dead_vertices() -> ApproxInverse {
    let laplacian = Laplacian::new(6, &[0u32, 1, 2], &[1u32, 2, 3]).unwrap();
    factorize_with(laplacian, Config::default(), ScalingPolicy::default()).unwrap()
}

#[test]
fn a_factor_round_trips_bit_identically() {
    let all = configs()
        .into_iter()
        .flat_map(factors)
        .chain([with_dead_vertices(), with_isolated_vertex()]);
    for factor in all {
        let bytes = postcard::to_stdvec(&factor).unwrap();
        let Header { version, scalar } = Header::of::<f64>();
        let header = postcard::to_stdvec(&(version, scalar)).unwrap();
        assert!(
            bytes.starts_with(&header),
            "the flat version and scalar lead"
        );
        let decoded: ApproxInverse = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(
            (decoded.n(), decoded.n_steps()),
            (factor.n(), factor.n_steps())
        );
        assert_eq!(
            bits_at(&decoded, Threads::All),
            bits_at(&factor, Threads::All)
        );
    }
}

/// An `f32` factor round trips under a header naming `"f32"`.
#[test]
fn an_f32_factor_round_trips_with_its_scalar() {
    let edge = Laplacian::new(3, &[0u32], &[1]).unwrap();
    let ground = Sddm::new(edge, &[1.0f32, 0.0, 2.0]).unwrap();
    let narrow: ApproxInverse<f32> =
        factorize_with(ground, Config::default(), ScalingPolicy::default()).unwrap();
    let bytes = postcard::to_stdvec(&narrow).unwrap();
    let back: ApproxInverse<f32> = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(format!("{back:?}"), format!("{narrow:?}"));
    let json = serde_json::to_value(&narrow).unwrap();
    let version = Header::of::<f32>().version;
    assert_eq!(
        json[0],
        serde_json::json!({"version": version, "scalar": "f32"})
    );
}

/// [`with_dead_vertices`]'s bytes with its block's run length and its dead vertices replaced, the block's factor kept.
fn respliced(run: usize, dead: &[u32]) -> Vec<u8> {
    let bytes = postcard::to_stdvec(&with_dead_vertices()).unwrap();
    let head = one_block_head(0, 4, &[4, 5]);
    assert_eq!(
        &bytes[..head.len()],
        &head[..],
        "the order's dead vertices lead, then one block on a run"
    );
    let mut spliced = one_block_head(0, run, dead);
    spliced.extend_from_slice(&bytes[head.len()..]);
    spliced
}

/// The bytes state no `n`: it is the vertex count, so a vertex is missing only as one out of range or twice.
#[rstest]
#[case::dead_inside_a_block(4, &[4, 3])]
#[case::dead_twice(4, &[4, 4])]
#[case::dead_out_of_range(4, &[4, 6])]
#[case::run_past_its_block(usize::MAX / 4, &[4, 5])]
#[case::run_past_usize(usize::MAX, &[4, 5])]
fn a_factor_not_covering_its_vertices_once_is_rejected(#[case] run: usize, #[case] dead: &[u32]) {
    for fine in [&[4, 5], &[5, 4]] {
        assert!(postcard::from_bytes::<ApproxInverse>(&respliced(4, fine)).is_ok());
    }
    let error = postcard::from_bytes::<ApproxInverse>(&respliced(run, dead)).unwrap_err();
    assert_eq!(error, postcard::Error::SerdeDeCustom);
}

/// One dead vertex fewer is a factor of one dimension fewer.
#[test]
fn the_dimension_is_the_vertex_count() {
    let factor = postcard::from_bytes::<ApproxInverse>(&respliced(4, &[4])).unwrap();
    assert_eq!(factor.n(), 5);
}

/// The inverse pivots count the lone vertices: one fewer reads the last as dead, one more than the vertices left is corrupt.
#[test]
fn the_inverse_pivots_count_the_lone_vertices() {
    let v = serde_json::to_value(with_isolated_vertex()).unwrap();
    assert_eq!(v[1][3].as_array().unwrap().len(), 1, "one lone vertex");
    let mut none = v.clone();
    none[1][3] = serde_json::json!([]);
    let dead: ApproxInverse = serde_json::from_value(none).unwrap();
    assert_eq!(dead.components().len(), 1);
    assert_eq!(dead.solve(&[1.0, 2.0, 3.0]).unwrap()[2], 0.0);
    let mut more = v;
    more[1][3] = serde_json::json!([0.5, 0.5]);
    serde_json::from_value::<ApproxInverse>(more).expect_err("more lone vertices than listed");
}

/// Entries of `L` the JSON payload stores: each block's packed triangle or steps' headers and neighbors, its eliminated rows and their pivots, and the lone vertices' pivots.
fn payload_nnz(v: &serde_json::Value) -> usize {
    let len = |value: &serde_json::Value| value.as_array().unwrap().len();
    let blocks = v[1][2].as_object().unwrap().values().next().unwrap();
    let steps = |steps: &serde_json::Value| len(&steps["headers"]) + len(&steps["neighbors"]);
    let mut count = len(&v[1][3]);
    for block in blocks.as_array().unwrap() {
        let (kind, triangular) = (block["cholesky"]["triangular"].as_object().unwrap())
            .iter()
            .next()
            .unwrap();
        count += match kind.as_str() {
            "Dense" => len(&triangular[0]),
            "Folded" | "Cover" => steps(&triangular[0]),
            _ => steps(triangular),
        };
        let elimination = &block["elimination"];
        if !elimination.is_null() {
            count += len(&elimination["cross"]["indices"]) + len(&elimination["inv_pivot"]);
        }
    }
    count
}

/// Three paths, the first floating, four vertices no entry couples, and a frustrated triangle.
fn paths_lone_vertices_and_a_triangle() -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; 67]; 67];
    for i in (0..59).filter(|i| i % 20 != 19) {
        m[i][i] += 1.0;
        m[i + 1][i + 1] += 1.0;
        (m[i][i + 1], m[i + 1][i]) = (-1.0, -1.0);
    }
    (20..64).for_each(|i| m[i][i] += if i < 60 { 0.5 } else { 1.0 });
    let triangle = [[2.0, -1.0, 1.0], [-1.0, 2.0, -1.0], [1.0, -1.0, 2.0]];
    for (i, row) in triangle.iter().enumerate() {
        m[64 + i][64..].copy_from_slice(row);
    }
    m
}

/// `nnz` counts what the payload stores, on factors of several components and lone vertices under each route.
#[test]
fn nnz_counts_the_entries_the_payload_stores() {
    let (ptrs, columns, values) = dense_csr(&paths_lone_vertices_and_a_triangle());
    for config in configs() {
        let csr = CsrRef::new(67, &ptrs, &columns, &values).unwrap();
        let lone = factorize_with(csr, config, ScalingPolicy::default()).unwrap();
        let v = serde_json::to_value(&lone).unwrap();
        assert_eq!(v[1][3].as_array().unwrap().len(), 4, "four lone vertices");
        assert_eq!(
            lone.components().len(),
            8,
            "three paths and a triangle beside them"
        );
        for factor in factors(config).iter().chain([&lone]) {
            let v = serde_json::to_value(factor).unwrap();
            assert_eq!(factor.nnz(), payload_nnz(&v));
        }
    }
}

/// 0.6.0's JSON lacks `exact_max_dim` and `complement`, 0.7.0's states `split_merge`, not `sampling`: each is rejected, not read as the default.
#[rstest]
#[case::default(r#"{"seed":0,"split_merge":null,"backend":{"ExactBelow":{"max_dim":24,"on_failure":"FallBackToApproximate"}}}"#)]
#[case::approximate(r#"{"seed":0,"split_merge":null,"backend":"Approximate"}"#)]
#[case::v0_7(r#"{"seed":0,"split_merge":null,"exact_max_dim":24,"complement":"Same"}"#)]
#[case::v0_7_split(r#"{"seed":0,"split_merge":2,"exact_max_dim":24,"complement":{"Approximate":{"split_merge":2}}}"#)]
fn a_released_json_config_is_rejected(#[case] json: &str) {
    assert!(serde_json::from_str::<Config>(json).is_err());
}

#[test]
fn a_scaling_policy_decode_rejects_tolerance_outside_unit_interval() {
    for tolerance in [2.0f64, -0.5, 1.0, f64::NAN] {
        let bytes = postcard::to_stdvec(&(tolerance, 7usize)).unwrap();
        assert!(
            postcard::from_bytes::<ScalingPolicy>(&bytes).is_err(),
            "{tolerance}"
        );
    }
    let bytes = postcard::to_stdvec(&(0.25f64, 7usize)).unwrap();
    let policy: ScalingPolicy = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(policy, ScalingPolicy::new(0.25, 7).unwrap());
    assert_eq!(postcard::to_stdvec(&policy).unwrap(), bytes);
}

/// Applies `f` to the node at `pointer` below every node of `v`; the count of nodes it edited.
fn edit(
    v: &mut serde_json::Value,
    pointer: &str,
    f: &mut impl FnMut(&mut serde_json::Value),
) -> usize {
    let own = usize::from(v.pointer_mut(pointer).map(&mut *f).is_some());
    own + match v {
        serde_json::Value::Object(map) => map.values_mut().map(|v| edit(v, pointer, f)).sum(),
        serde_json::Value::Array(items) => items.iter_mut().map(|v| edit(v, pointer, f)).sum(),
        _ => 0,
    }
}

/// Decodes `factor` after scaling by `by` every multiplier (a stored value below one) in each array at `pointer` below any node, or the number there.
fn decode_scaled(
    factor: &ApproxInverse,
    pointer: &str,
    by: f64,
) -> Result<ApproxInverse, serde_json::Error> {
    let scale = |x: &mut serde_json::Value| *x = (x.as_f64().unwrap() * by).into();
    let mut v = serde_json::to_value(factor).unwrap();
    let edited = edit(&mut v, pointer, &mut |node| match node {
        serde_json::Value::Array(values) => (values.iter_mut())
            .filter(|x| x.as_f64().is_some_and(|f| f < 1.0))
            .for_each(scale),
        x => scale(x),
    });
    assert!(edited > 0, "the factor stores {pointer}");
    serde_json::from_value::<ApproxInverse>(v)
}

/// Each stored `|D_e⁻¹C|` row sums to at most one; past it the backward sum can overflow.
#[test]
fn an_elimination_whose_rows_sum_past_one_is_corrupt() {
    let rows: Vec<u32> = (0..300).map(|o| o % 60).collect();
    let cols: Vec<u32> = (0..300).map(|o| (o * 7 + o / 13) % 30).collect();
    let scales: Vec<f64> = (0..300).map(|o| 1.0 + (o % 5) as f64).collect();
    let gram = BipartiteFactorWidth2::scaled(
        FactorWidth1::new(60, &rows).unwrap(),
        FactorWidth1::new(30, &cols).unwrap(),
        &scales,
    )
    .unwrap();
    let factor = approx_chol::factorize(gram).unwrap();
    decode_scaled(&factor, "/cross/values", 1.0).expect("a stored elimination decodes");
    decode_scaled(&factor, "/cross/values", 2.0).expect_err("rows summing to two are corrupt");
}

/// Each column of a dense `|L|` and each step of an approximate one sums to at most one; past it the substitution can overflow.
#[rstest]
#[case::dense("/Dense/0", 24)]
#[case::approximate("/coefficients", 0)]
fn a_cholesky_whose_multipliers_pass_one_is_corrupt(
    #[case] stored: &str,
    #[case] exact_max_dim: usize,
) {
    let factor = grounded_grid(exact_max_dim);
    decode_scaled(&factor, stored, 1.0).expect("a stored Cholesky decodes");
    decode_scaled(&factor, stored, 2.0).expect_err("multipliers summing to two are corrupt");
}

/// A 4×4 grid grounded at a corner.
fn grounded_grid(exact_max_dim: usize) -> ApproxInverse {
    let (a, b): (Vec<u32>, Vec<u32>) = (0..16u32)
        .flat_map(|v| [(v, v + 1), (v, v + 4)])
        .filter(|&(v, w)| w < 16 && (w != v + 1 || w % 4 != 0))
        .unzip();
    let ground: Vec<f64> = (0..16).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let grid = Laplacian::new(16, &a, &b).unwrap();
    let grid = Sddm::new(grid, &ground).unwrap();
    let config = Config {
        exact_max_dim,
        ..Config::default()
    };
    factorize_with(grid, config, ScalingPolicy::default()).unwrap()
}

/// An approximate step's shares are weights over its degree; negated, they still bound `Σ|c| ≤ 1` but solve another matrix.
#[test]
fn an_approximate_negative_share_is_corrupt() {
    decode_scaled(&grounded_grid(0), "/coefficients", -1.0)
        .expect_err("a negative share is corrupt");
}

/// An approximate step's `D⁻¹` is positive, as every other stored pivot; a negated one solves indefinite.
#[rstest]
#[case::negative(-1.0)]
#[case::zero(0.0)]
fn an_approximate_inverse_degree_not_positive_is_corrupt(#[case] by: f64) {
    let (a, b): (Vec<u32>, Vec<u32>) = (0..29u32).map(|v| (v, v + 1)).unzip();
    let path = Laplacian::new(30, &a, &b).unwrap();
    let config = Config {
        exact_max_dim: 0,
        ..Config::default()
    };
    let factor: ApproxInverse = factorize_with(path, config, ScalingPolicy::default()).unwrap();
    decode_scaled(&factor, "/inverse_degree", by).expect_err("a D⁻¹ not positive is corrupt");
}

/// A factor holding an isolated vertex reads back from a self-describing format too.
#[test]
fn an_isolated_vertex_round_trips_through_json() {
    let factor = with_isolated_vertex();
    let json = serde_json::to_string(&factor).unwrap();
    let back: ApproxInverse = serde_json::from_str(&json).unwrap();
    let b = [1.0, 2.0, 3.0];
    assert_eq!(factor.solve(&b).unwrap(), back.solve(&b).unwrap());
}

/// [`with_isolated_vertex`]'s JSON `[header, [listed, segments, blocks, inverse_pivots]]` with its block's segment and the listed vertices replaced.
fn with_order(segment: serde_json::Value, listed: serde_json::Value) -> serde_json::Value {
    let mut v = serde_json::to_value(with_isolated_vertex()).unwrap();
    assert_eq!(v[1][0], serde_json::json!({"U32": [2]}));
    let first = &mut v[1][1][0];
    assert_eq!(*first, serde_json::json!({"Run": {"start": 0, "len": 2}}));
    *first = segment;
    v[1][0] = serde_json::json!({ "U64": listed });
    v
}

/// A vertex `u64::MAX` is a decode error, never an overflow past the end of a run or a list.
#[rstest]
#[case::lone(serde_json::json!({"Run": {"start": 0, "len": 2}}), serde_json::json!([u64::MAX]))]
#[case::listed(serde_json::json!({"Listed": {"len": 2}}), serde_json::json!([u64::MAX, 0, 2]))]
#[case::one_listed_for_two(serde_json::json!({"Listed": {"len": 1}}), serde_json::json!([u64::MAX, 2]))]
#[case::run(serde_json::json!({"Run": {"start": u64::MAX, "len": 2}}), serde_json::json!([2]))]
fn a_vertex_at_u64_max_is_corrupt(
    #[case] segment: serde_json::Value,
    #[case] listed: serde_json::Value,
) {
    let fine = with_order(
        serde_json::json!({"Listed": {"len": 2}}),
        serde_json::json!([1, 0, 2]),
    );
    serde_json::from_value::<ApproxInverse>(fine).expect("its vertices listed decode");
    let v = with_order(segment, listed);
    serde_json::from_value::<ApproxInverse>(v).expect_err("no factor covers u64::MAX");
}

/// A block listing one vertex twice is a decode error, though every vertex is below `n` (#348).
#[test]
fn a_vertex_twice_in_one_block_is_corrupt() {
    let v = with_order(
        serde_json::json!({"Listed": {"len": 2}}),
        serde_json::json!([1, 1, 2]),
    );
    serde_json::from_value::<ApproxInverse>(v).expect_err("vertex 1 in two places, 0 in none");
}

/// A forged empty `F` is a decode error, never a panic while its peak is read.
#[test]
fn empty_scales_are_corrupt() {
    let csr = CsrRef::new(2, &[0u32, 2, 4], &[0u32, 1, 0, 1], &[1.0, -2.0, -2.0, 5.0]).unwrap();
    let mut v = serde_json::to_value(approx_chol::factorize(csr).unwrap()).unwrap();
    let mut empty = |s: &mut serde_json::Value| *s = serde_json::json!([]);
    assert!(
        edit(&mut v, "/Scaled", &mut empty) > 0,
        "the factor stores scales"
    );
    serde_json::from_value::<ApproxInverse>(v).expect_err("empty scales are corrupt");
}

/// A factor of one unit path `3 → 2 → 1`, gauge `0`, its middle step `len` long: one `u64` block of identity `F`, no elimination, 4 slots pinned at `0`, approximate on one sheet; proven grounding, no lone vertex and no clamp.
fn path_block_bytes(len: u64) -> Vec<u8> {
    let mut bytes = one_block_head(1, 4, &[]);
    bytes.extend([0, 0, 4, 1, 3]);
    for (vertex, len) in [(3, 1), (2, len), (1, 1)] {
        varint(vertex, &mut bytes);
        varint(len, &mut bytes);
        bytes.extend(1.0f64.to_le_bytes());
    }
    bytes.extend([3, 2, 1, 0, 3]);
    (0..3).for_each(|_| bytes.extend(1.0f64.to_le_bytes()));
    bytes.extend([1, 0, 0, 0, 0]);
    bytes
}

/// A forged u64 step length past the stored neighbors is a decode error, never an overflow; the same bytes at its true length decode.
#[test]
fn an_approximate_step_length_past_its_neighbors_is_corrupt() {
    postcard::from_bytes::<ApproxInverse>(&path_block_bytes(1)).expect("the true length decodes");
    postcard::from_bytes::<ApproxInverse>(&path_block_bytes(u64::MAX))
        .expect_err("a step past its neighbors is corrupt");
}

/// An isolated vertex's inverse pivot, `0.5` here, scaled outside what a stored pivot inverts to is corrupt.
#[rstest]
#[case::zero(0.0)]
#[case::negative(-1.0)]
#[case::subnormal(1e-323)]
#[case::past_any_pivot(1e308)]
fn an_isolated_inverse_pivot_out_of_range_is_corrupt(#[case] by: f64) {
    let mut v = serde_json::to_value(with_isolated_vertex()).unwrap();
    serde_json::from_value::<ApproxInverse>(v.clone()).expect("its inverse pivot decodes");
    let pivot = &mut v[1][3][0];
    assert_eq!(pivot.as_f64(), Some(0.5));
    *pivot = (0.5 * by).into();
    serde_json::from_value::<ApproxInverse>(v).expect_err("its inverse pivot is out of range");
}

/// `rows` as a CSR factored under `exact_max_dim`, as JSON.
fn factored_json(rows: &[&[f64]], exact_max_dim: usize) -> serde_json::Value {
    let rows: Vec<Vec<f64>> = rows.iter().map(|row| row.to_vec()).collect();
    let (ptrs, columns, values) = dense_csr(&rows);
    let csr = CsrRef::new(rows.len(), &ptrs, &columns, &values).unwrap();
    let config = Config {
        exact_max_dim,
        ..Config::default()
    };
    serde_json::to_value(factorize_with(csr, config, ScalingPolicy::default()).unwrap()).unwrap()
}

/// A triangle with one positive edge, frustrated, factored approximately on its cover's two sheets.
fn triangle_cover() -> serde_json::Value {
    let triangle: [&[f64]; 3] = [&[2.0, -1.0, 1.0], &[-1.0, 2.0, -1.0], &[1.0, -1.0, 2.0]];
    factored_json(&triangle, 0)
}

/// The exact arm factors `M` itself on one sheet, so a dense factor in a cover's place solves half its slots and is corrupt.
#[test]
fn a_dense_factor_in_a_covers_place_is_corrupt() {
    let mut cover = triangle_cover();
    let path: [&[f64]; 6] = [
        &[1.5, -1.0, 0.0, 0.0, 0.0, 0.0],
        &[-1.0, 2.5, -1.0, 0.0, 0.0, 0.0],
        &[0.0, -1.0, 2.5, -1.0, 0.0, 0.0],
        &[0.0, 0.0, -1.0, 2.5, -1.0, 0.0],
        &[0.0, 0.0, 0.0, -1.0, 2.5, -1.0],
        &[0.0, 0.0, 0.0, 0.0, -1.0, 1.5],
    ];
    let dense = factored_json(&path, 24);
    let dense = &dense[1][2]["U32"][0]["cholesky"];
    let covered = &cover[1][2]["U32"][0]["cholesky"];
    assert_eq!(covered["n"], 6);
    assert!(covered["triangular"].get("Cover").is_some());
    assert_eq!(dense["n"], 6);
    assert!(dense["triangular"].get("Dense").is_some());
    serde_json::from_value::<ApproxInverse>(cover.clone()).expect("the cover decodes");
    let cholesky = &mut cover[1][2]["U32"][0]["cholesky"];
    cholesky["triangular"] = dense["triangular"].clone();
    serde_json::from_value::<ApproxInverse>(cover).expect_err("a dense factor in a cover's place");
}

/// A cover's steps relabelled as one sheet's solve half its slots, so they are corrupt.
#[test]
fn a_covers_steps_on_one_sheet_are_corrupt() {
    let mut cover = triangle_cover();
    serde_json::from_value::<ApproxInverse>(cover.clone()).expect("the cover decodes");
    let triangular = &mut cover[1][2]["U32"][0]["cholesky"]["triangular"];
    let pinned_steps = triangular["Cover"].take();
    assert!(
        pinned_steps[0].is_object(),
        "the triangle factors on its cover"
    );
    *triangular = serde_json::json!({ "Folded": pinned_steps });
    serde_json::from_value::<ApproxInverse>(cover).expect_err("a cover's steps on one sheet");
}
