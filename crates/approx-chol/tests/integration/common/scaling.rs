use approx_chol::input::FactorWidth2;
use approx_chol::{Real, ScalingPolicy};

use super::graph::Graph;
use super::lcg::Lcg;

/// No scaling step and no tolerance: every block short of dominance is clamped.
pub fn exhausted() -> ScalingPolicy {
    ScalingPolicy::new(0.0, 0).expect("a valid policy")
}

/// A scaling run until its rows sit at rounding.
pub fn tight() -> ScalingPolicy {
    ScalingPolicy::new(1e-13, 100_000).expect("valid")
}

/// `graph`'s `A` as `D A D` in CSR, both triangles, `D` drawn from `lcg` over `decades`.
pub fn dld<T: Real>(
    graph: &Graph,
    lcg: &mut Lcg,
    decades: f64,
) -> (Vec<usize>, Vec<usize>, Vec<T>) {
    congruent(graph, &scales(graph.n, lcg, decades))
}

/// `graph`'s `A` as `D A D` in CSR, both triangles.
pub fn congruent<T: Real>(graph: &Graph, d: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<T>) {
    let (ptrs, columns, values) = graph.csr(false);
    let scaled = (0..graph.n)
        .flat_map(|i| (ptrs[i]..ptrs[i + 1]).map(move |k| (i, k)))
        .map(|(i, k)| T::from(d[i] * values[k] * d[columns[k]]).expect("in range"))
        .collect();
    (ptrs, columns, scaled)
}

/// `n` scales log-uniform over `decades`, as [`dld`] draws its `D`.
pub fn scales(n: usize, lcg: &mut Lcg, decades: f64) -> Vec<f64> {
    (0..n).map(|_| 10f64.powf(decades * lcg.unit())).collect()
}

/// The columns of a `V` with `VVᵀ = D L D`, `L` the graph's negative edges without its ground: `D⁻¹·1` closes its cycles, so `V` certifies it singular where a CSR's rows cannot.
#[derive(Debug)]
pub struct ScaledColumns {
    n: usize,
    ends: [Vec<u32>; 2],
    values: [Vec<f64>; 2],
}

impl ScaledColumns {
    pub fn new(graph: &Graph, d: &[f64]) -> Self {
        let end = |v: usize| u32::try_from(v).expect("small");
        let value = |v: usize, weight: f64| d[v] * weight.sqrt();
        assert!(graph.edges.iter().all(|e| !e.positive), "negative edges");
        Self {
            n: graph.n,
            ends: [
                graph.edges.iter().map(|e| end(e.a)).collect(),
                graph.edges.iter().map(|e| end(e.b)).collect(),
            ],
            values: [
                graph.edges.iter().map(|e| value(e.a, e.weight)).collect(),
                graph.edges.iter().map(|e| -value(e.b, e.weight)).collect(),
            ],
        }
    }

    pub fn view(&self) -> FactorWidth2<'_, f64, u32> {
        let ([a, b], [x, y]) = (&self.ends, &self.values);
        FactorWidth2::new(self.n, (a, x), (b, y)).expect("valid columns")
    }
}
