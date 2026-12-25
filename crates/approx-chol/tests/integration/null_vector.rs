//! A CSR with the null vector its caller gives it (#645).

use approx_chol::input::{CsrNames, CsrRef, Input, InputError, TriangleCsrRef};
use approx_chol::{
    factorize, ApproxInverse, BuildError, Config, Real, Scalar, ScaleVector, ScalingPolicy, Sgdd,
    Threads,
};
use rstest::rstest;

use crate::common::build::none;
use crate::common::entry::only;
use crate::common::graph::{Edge, Graph};
use crate::common::grid::grid;
use crate::common::lcg::Lcg;
use crate::common::pcg::pcg_iterations;
use crate::common::scaling::{congruent, scales};
use crate::common::solve::Solve;

type Csr<T> = (Vec<usize>, Vec<usize>, Vec<T>);

/// `D L D` for `graph` with `D` over a decade, and its null vector `1/D`, signed as `graph`'s edges fold.
fn singular<T: Real>(graph: &Graph, signs: impl Fn(usize) -> f64) -> (Csr<T>, Vec<T>) {
    let d = scales(graph.n, &mut Lcg(7), 1.0);
    let z = (d.iter().enumerate()).map(|(v, d)| T::from(signs(v) / d).expect("in range"));
    (congruent(graph, &d), z.collect())
}

fn view<T: Real>((ptrs, columns, values): &Csr<T>) -> CsrRef<'_, T, usize> {
    CsrRef::new(ptrs.len() - 1, ptrs, columns, values).expect("a valid CSR")
}

fn star(n: usize) -> Graph {
    let edges = (1..n).map(|v| Edge::negative(0, v, 1.0 + (v % 7) as f64));
    Graph::new(n, edges.collect())
}

fn wheel(n: usize) -> Graph {
    let mut graph = star(n);
    let rim = (1..n).map(|v| Edge::negative(v, v % (n - 1) + 1, 1.0));
    graph.edges.extend(rim);
    graph
}

fn path(n: usize) -> Graph {
    let edges = (1..n).map(|v| Edge::negative(v - 1, v, 1.0));
    Graph::new(n, edges.collect())
}

/// CG steps to `1e-8` on a right-hand side in `A`'s range plus `share` of its norm along `z`.
fn steps<T: Real>(a: &Csr<f64>, z: &[f64], factor: &ApproxInverse<T>, share: f64) -> Option<usize> {
    let (ptrs, columns, values) = a;
    let apply = |x: &[f64]| -> Vec<f64> {
        let row = |i: usize| {
            (ptrs[i]..ptrs[i + 1])
                .map(|k| values[k] * x[columns[k]])
                .sum()
        };
        (0..x.len()).map(row).collect()
    };
    let precondition = |r: &[f64]| -> Vec<f64> {
        let r: Vec<T> = r.iter().map(|&r| T::from(r).expect("in range")).collect();
        let x = factor.solve(&r).expect("a right-hand side per vertex");
        x.iter().map(|x| x.to_f64().expect("a float")).collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let mut lcg = Lcg(11);
    let mut b: Vec<f64> = z.iter().map(|_| lcg.unit() - 0.5).collect();
    for _ in 0..2 {
        let along = dot(z, &b) / dot(z, z);
        b.iter_mut().zip(z).for_each(|(b, z)| *b -= along * z);
    }
    let share = share * (dot(&b, &b) / dot(z, z)).sqrt();
    b.iter_mut().zip(z).for_each(|(b, z)| *b += share * z);
    pcg_iterations(apply, precondition, &b, 1e-8, 100)
}

/// Grounded, as without the null vector, each stalls PCG at a share of `1e-9`.
#[rstest]
#[case::grid(grid(40, 40), 35)]
#[case::star(star(2400), 3)]
#[case::wheel(wheel(2400), 9)]
#[case::chain(path(32), 8)]
fn a_share_along_the_given_null_vector_costs_pcg_nothing(
    #[case] graph: Graph,
    #[case] most: usize,
    #[values(0.0, 1e-12, 1e-9)] share: f64,
) {
    let (a, z) = singular::<f64>(&graph, |_| 1.0);
    let whole = factorize(view(&a).null_vector(&z).expect("finite")).expect("a null vector");
    assert!(only(&whole).floats());
    let taken = steps(&a, &z, &whole, share);
    assert!(taken.is_some_and(|k| k <= most), "f64: {taken:?}");

    let (narrow, short) = singular::<f32>(&graph, |_| 1.0);
    let narrow = factorize(view(&narrow).null_vector(&short).expect("finite")).expect("in f32");
    let taken = steps(&a, &z, &narrow, share);
    assert!(taken.is_some_and(|k| k <= most), "f32: {taken:?}");
}

/// The upper triangle is the same matrix, and `z`'s signs and length are not read.
#[test]
fn either_storage_and_any_multiple_factor_alike() {
    let (a, z) = singular::<f64>(&grid(12, 12), |_| 1.0);
    let b: Vec<f64> = (0..z.len()).map(|v| (v % 5) as f64 - 2.0).collect();
    let solve = |input: Input<'_, f64, usize>| factorize(input).expect("a null vector").solve(&b);
    let whole = solve(view(&a).null_vector(&z).expect("finite").into());

    let (row_ptrs, cols) = (&a.0, &a.1);
    let upper = |i: usize| (row_ptrs[i]..row_ptrs[i + 1]).filter(move |&k| cols[k] >= i);
    let (mut ptrs, mut columns, mut values) = (vec![0], vec![], vec![]);
    for i in 0..z.len() {
        columns.extend(upper(i).map(|k| cols[k]));
        values.extend(upper(i).map(|k| a.2[k]));
        ptrs.push(columns.len());
    }
    let upper = TriangleCsrRef::upper(z.len(), &ptrs, &columns, &values).expect("a triangle");
    assert_eq!(whole, solve(upper.null_vector(&z).expect("finite").into()));

    let turned: Vec<f64> = (z.iter().enumerate())
        .map(|(v, z)| if v % 3 == 0 { -4.0 * z } else { 4.0 * z })
        .collect();
    let turned = view(&a).null_vector(&turned).expect("finite");
    assert_eq!(whole, solve(turned.into()));
}

/// Positive entries whose cycles fold: the null vector changes sign across them.
#[test]
fn a_folded_block_floats_on_its_signed_null_vector() {
    let mut graph = grid(9, 9);
    let sign = |v: usize| {
        if (v / 9 + v % 9).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    graph.edges.iter_mut().for_each(|edge| edge.positive = true);
    let (a, z) = singular::<f64>(&graph, sign);
    let factor = factorize(view(&a).null_vector(&z).expect("finite")).expect("a null vector");
    assert!(only(&factor).floats());
    assert!(steps(&a, &z, &factor, 1e-9).is_some_and(|k| k <= 25));
}

/// Blocks beside each other: one floats on its part of `z`, the other is reduced as without it where `z` is `0`, on its rows alone.
#[test]
fn a_component_where_it_is_zero_is_reduced_as_without_it() {
    let half = grid(8, 8);
    let mut graph = Graph::new(2 * half.n, half.edges.clone());
    let shifted = (half.edges.iter()).map(|e| Edge::negative(e.a + half.n, e.b + half.n, e.weight));
    graph.edges.extend(shifted);
    graph.ground[half.n + 3] = 0.5;
    let (a, mut z) = singular::<f64>(&graph, |_| 1.0);
    z[half.n..].fill(0.0);
    let reduce = |csr| {
        Sgdd::reduce(csr, ScalingPolicy::default(), Threads::All, none())
            .expect("in range")
            .factor(Config::default(), Threads::All, none())
            .expect("in range")
    };
    let (with, without) = (
        reduce(view(&a).null_vector(&z).expect("finite")),
        reduce(view(&a)),
    );
    let floats = |f: &ApproxInverse| f.components().map(|c| c.floats()).collect::<Vec<_>>();
    assert_eq!(floats(&with), [true, false]);
    let b: Vec<f64> = (0..graph.n).map(|v| (v % 5) as f64 - 2.0).collect();
    let tail = |f: &ApproxInverse| f.solve(&b).expect("a value per vertex")[half.n..].to_vec();
    assert_eq!(tail(&with), tail(&without));
}

/// It is the block's scaling: none is searched for.
#[test]
fn no_scaling_is_searched_for() {
    let (a, z) = singular::<f64>(&grid(12, 12), |_| 1.0);
    let csr = view(&a).null_vector(&z).expect("finite");
    let policy = ScalingPolicy::new(0.0, 0).expect("valid");
    let sgdd = Sgdd::reduce(csr, policy, Threads::All, none()).expect("a null vector");
    let vectors: Vec<_> = sgdd.components().map(|c| c.scale_vector()).collect();
    assert_eq!(vectors, [ScaleVector::NullVector]);
}

/// A ground of `1e-7` of one diagonal, a `z` off at one vertex or `0` there, and a cycle no signs fold.
#[test]
fn a_vector_that_is_not_null_is_refused() {
    let graph = grid(12, 12);
    let refused = |a: &Csr<f64>, z: &[f64]| {
        let built = factorize(view(a).null_vector(z).expect("finite"));
        match built.expect_err("not a null vector") {
            BuildError::NotNull { vertex } => vertex,
            error => panic!("{error}"),
        }
    };
    let mut grounded = graph.clone();
    grounded.ground[77] = 4e-7;
    let (a, z) = singular::<f64>(&grounded, |_| 1.0);
    assert_eq!(refused(&a, &z), 77);

    let (a, z) = singular::<f64>(&graph, |_| 1.0);
    for wrong in [1.0 + 1e-6, 0.0] {
        let mut z = z.clone();
        z[77] *= wrong;
        let near = [77, 76, 78, 65, 89];
        assert!(near.contains(&refused(&a, &z)), "{wrong}");
    }

    let mut frustrated = graph;
    frustrated.edges[5].positive = true;
    let (a, z) = singular::<f64>(&frustrated, |_| 1.0);
    refused(&a, &z);
}

/// A lone vertex is its diagonal, so singular only where that is `0`.
#[test]
fn a_lone_vertex_is_singular_only_without_a_diagonal() {
    let mut graph = path(4);
    graph.n = 6;
    graph.ground = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    let (a, mut z) = singular::<f64>(&graph, |_| 1.0);
    let error = factorize(view(&a).null_vector(&z).expect("finite")).expect_err("a lone pivot");
    assert_eq!(error, BuildError::NotNull { vertex: 5 });
    z[5] = 0.0;
    factorize(view(&a).null_vector(&z).expect("finite")).expect("vertex 4 has no diagonal");
}

/// Values widened from `f32` hold `f32`'s rounding, as the null vector may.
#[test]
fn values_rounded_to_f32_are_held_to_its_rounding() {
    let ((mut ptrs, mut columns, values), z) = singular::<f32>(&star(400), |_| 1.0);
    let widened: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    let z: Vec<f64> = z.iter().map(|&z| f64::from(z)).collect();
    let mut floats = |rounded_to| {
        let (mut values, n) = (widened.clone(), z.len());
        let names = CsrNames::CSR_REF;
        let csr = CsrRef::in_place(n, &mut ptrs, &mut columns, &mut values, names, rounded_to)?;
        Ok::<_, InputError>(factorize(csr.null_vector(&z)?).map(|f| only(&f).floats()))
    };
    assert_eq!(floats(Scalar::F32), Ok(Ok(true)));
}

#[test]
fn its_length_and_values_are_checked() {
    let (a, mut z) = singular::<f64>(&path(4), |_| 1.0);
    let parameter = "null_vector";
    let error = view(&a).null_vector(&z[..3]).expect_err("too short");
    let (expected, found) = (4, 3);
    assert_eq!(
        error,
        InputError::LengthMismatch {
            parameter,
            expected,
            found
        }
    );
    z[2] = f64::NAN;
    let error = view(&a).null_vector(&z).expect_err("NaN");
    let entry = 2;
    assert_eq!(error, InputError::OutOfRange { parameter, entry });
}
