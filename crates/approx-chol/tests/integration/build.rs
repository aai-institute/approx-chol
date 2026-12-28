use crate::common::build::{factorize_with, none};
use approx_chol::input::{CsrRef, Side};
use approx_chol::{
    ApproxInverse, Clamp, Complement, Component, Config, FrustratedRoute, Real, ReducedComponent,
    ScaleVector, ScalingPolicy, Sgdd, Threads,
};

use crate::common::bipartite::Bipartite;
use crate::common::dense;
use crate::common::disjoint::Disjoint;
use crate::common::graph::{Edge, Graph};
use crate::common::grid::grid;
use crate::common::lcg::Lcg;
use crate::common::scaling::{dld, exhausted};

/// `copies` disjoint 8×8 grids, a lone grounded vertex after each.
fn grids(copies: usize) -> Graph {
    let block = grid(8, 8);
    let stride = block.n + 1;
    let edges = (0..copies).flat_map(|c| {
        (block.edges.iter()).map(move |edge| Edge {
            a: c * stride + edge.a,
            b: c * stride + edge.b,
            ..*edge
        })
    });
    let mut graph = Graph::new(copies * stride, edges.collect());
    for c in 0..copies {
        graph.ground[c * stride + block.n] = 1.0;
    }
    graph
}

/// A component's vertices in its factor's order, its clamp, and whether its grounding is unproven.
type Read = (Vec<usize>, Option<Clamp>, bool);

/// The first `coupled` components of `factor`, read.
fn factor_reads<T: Real>(factor: &ApproxInverse<T>, coupled: usize) -> Vec<Read> {
    let read = |c: Component<'_, T>| {
        (
            c.vertices().collect(),
            c.clamp().cloned(),
            c.grounding_unproven(),
        )
    };
    factor.components().take(coupled).map(read).collect()
}

fn reads<'s>(components: impl Iterator<Item = ReducedComponent<'s>>) -> Vec<Read> {
    let read = |c: ReducedComponent<'_>| {
        (
            c.vertices().collect(),
            c.clamp().cloned(),
            c.grounding_unproven(),
        )
    };
    components.map(read).collect()
}

/// A clone factors under another `Config` as a fresh reduction would.
#[test]
fn a_cloned_reduction_factors_under_each_config() {
    let (ptrs, cols, vals) = dld::<f64>(&grids(2), &mut Lcg(0x5eed), 2.0);
    let csr = CsrRef::new(ptrs.len() - 1, &ptrs, &cols, &vals).expect("valid");
    let sgdd = Sgdd::reduce(csr, ScalingPolicy::default(), Threads::All, none()).expect("reduces");
    let signed = Config {
        frustrated: FrustratedRoute::Signed,
        exact_max_dim: 0,
        seed: 3,
        ..Config::default()
    };
    for config in [Config::default(), signed] {
        let fresh = factorize_with(csr, config, ScalingPolicy::default()).expect("factors");
        let factor = sgdd.clone().factor(config, Threads::All, none()).unwrap();
        assert_eq!(format!("{factor:?}"), format!("{fresh:?}"));
    }
}

/// Before factoring, `components` reads each coupled component as its factor's `components` will: same order, vertices in the factor's order, same clamp and grounding.
#[test]
fn a_reductions_components_are_its_factors_components() {
    let (ptrs, cols, vals) = dld::<f64>(&grids(3), &mut Lcg(0x5eed), 2.0);
    let csr = CsrRef::new(ptrs.len() - 1, &ptrs, &cols, &vals).expect("valid");
    let sgdd = Sgdd::reduce(csr, exhausted(), Threads::All, none()).expect("reduces");
    let components = reads(sgdd.components());
    let clamped = components.iter().filter(|(_, clamp, _)| clamp.is_some());
    assert_eq!(clamped.count(), 3, "each grid clamped: {components:?}");
    let first: Vec<usize> = (0..64).collect();
    assert_eq!(components[0].0, first, "the first grid, in A's numbering");
    let factor = sgdd
        .factor(Config::default(), Threads::All, none())
        .unwrap();
    assert_eq!(components, factor_reads(&factor, components.len()));
}

/// A reduction with nothing short of dominance has no clamps and no scale vector.
#[test]
fn a_dominant_reduction_has_no_clamps() {
    let graph = grid(6, 6);
    let (ptrs, cols, vals) = graph.csr(false);
    let csr = CsrRef::new(graph.n, &ptrs, &cols, &vals).expect("valid");
    let sgdd = Sgdd::reduce(csr, exhausted(), Threads::All, none()).expect("reduces");
    let read = sgdd.components().map(|c| (c.clamp(), c.scale_vector()));
    assert!(read.eq([(None, ScaleVector::Identity)]));
}

/// Each component names its block's vector: a certified null vector's, or a Perron vector's with its iterations, which the policy's budget caps; stopped short, its grounding is unproven.
#[test]
fn a_reductions_components_name_each_blocks_vector_and_iterations() {
    let gram = Disjoint::new(&[40, 40], |k| k == 0);
    let read = |policy| -> Vec<(ScaleVector, bool)> {
        let sgdd: Sgdd<f64> =
            Sgdd::reduce(gram.view(), policy, Threads::All, none()).expect("reduces");
        (sgdd.components())
            .map(|c| (c.scale_vector(), c.grounding_unproven()))
            .collect()
    };
    let settled = read(ScalingPolicy::default());
    let [(ScaleVector::NullVector, false), (ScaleVector::PerronVector { iterations, .. }, false)] =
        settled[..]
    else {
        panic!("{settled:?}")
    };
    let tolerance = ScalingPolicy::default().tolerance();
    let stopped = read(ScalingPolicy::new(tolerance, iterations - 1).expect("a valid policy"));
    let [(ScaleVector::NullVector, false), (
        ScaleVector::PerronVector {
            iterations: capped, ..
        },
        true,
    )] = stopped[..]
    else {
        panic!("{stopped:?}")
    };
    assert_eq!(capped, iterations - 1);
}

/// A complement's component is its whole block's, on the kept vertices in the kept side's numbering, as its factor's component reads it.
#[test]
fn a_complements_components_are_on_its_kept_side() {
    // More than a small block keeps, whose scales are solved for.
    let gram = Bipartite::new(31, 25, 140, true);
    let whole = Sgdd::reduce(gram.view(), exhausted(), Threads::All, none()).expect("reduces");
    let [(_, Some(clamp), true)] = &reads(whole.components())[..] else {
        panic!("one clamped component, stopped at once")
    };
    let vector: Vec<ScaleVector> =
        (whole.components().map(ReducedComponent::scale_vector)).collect();
    for (kept, vertices) in [(Side::Left, 0..30), (Side::Right, 0..25)] {
        let complement =
            Complement::reduce_onto(gram.view(), kept, exhausted(), Threads::All, none())
                .expect("reduces");
        let components = reads(complement.components());
        let [(on_kept, Some(of_kept), true)] = &components[..] else {
            panic!("one clamped component, stopped at once: {components:?}")
        };
        let mut sorted = on_kept.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(vertices), "{kept:?}: {on_kept:?}");
        assert_eq!(of_kept, clamp, "{kept:?}");
        let vectors = complement.components().map(ReducedComponent::scale_vector);
        assert!(vectors.eq(vector.iter().copied()), "{kept:?}");
        let factor = complement
            .factor(dense::dense(), Threads::All, none())
            .unwrap();
        assert_eq!(components, factor_reads(&factor, 1), "{kept:?}");
    }
}
