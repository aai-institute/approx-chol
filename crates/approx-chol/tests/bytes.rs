//! Its own binary: the benches' allocator counts every live byte, so no other test may allocate beside it.

use std::num::NonZeroU32;

use approx_chol::input::{BipartiteFactorWidth2, CsrRef, FactorWidth1, Input};
use approx_chol::{
    ApproxInverse, Config, Control, FrustratedRoute, Real, Sampling, ScalingPolicy, SchurMode,
    Sgdd, Threads,
};

#[path = "integration/common/bipartite.rs"]
#[allow(dead_code, reason = "only its `groups`")]
mod bipartite;
#[path = "../benches/common/peak.rs"]
#[allow(dead_code, reason = "only its `live`")]
mod peak;

use bipartite::Bipartite;

/// The factor `build` returns as shown by `Debug`, once the bytes it leaves live are checked against `bytes()`.
fn checked<T: Real>(name: &str, build: impl FnOnce() -> ApproxInverse<T>) -> String {
    let before = peak::live();
    let factor = build();
    let held = peak::live() - before;
    let stored = factor.bytes() - size_of::<ApproxInverse<T>>();
    assert_eq!(held, stored, "{name}: live bytes against bytes()");
    format!("{factor:?}")
}

/// A symmetric matrix as CSR: `diagonal[v]` on each diagonal, each edge's value both ways.
struct Matrix {
    ptrs: Vec<u32>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

impl Matrix {
    fn new(diagonal: &[f64], edges: &[(usize, usize, f64)]) -> Self {
        let mut rows: Vec<Vec<(u32, f64)>> = (diagonal.iter().enumerate())
            .map(|(v, &d)| (d != 0.0).then_some((v as u32, d)).into_iter().collect())
            .collect();
        for &(a, b, value) in edges {
            rows[a].push((b as u32, value));
            rows[b].push((a as u32, value));
        }
        let (mut ptrs, mut columns, mut values) = (vec![0], vec![], vec![]);
        for mut row in rows {
            row.sort_unstable_by_key(|&(column, _)| column);
            columns.extend(row.iter().map(|&(column, _)| column));
            values.extend(row.iter().map(|&(_, value)| value));
            ptrs.push(columns.len() as u32);
        }
        Self {
            ptrs,
            columns,
            values,
        }
    }

    fn view(&self) -> CsrRef<'_, f64, u32> {
        let n = self.ptrs.len() - 1;
        CsrRef::new(n, &self.ptrs, &self.columns, &self.values).expect("valid CSR")
    }
}

/// The path of 400 vertices, two hubs joined to its every vertex: the one not eliminated last sums them all.
fn hubs() -> Matrix {
    let mut edges: Vec<_> = (1..400).map(|v| (v - 1, v, -1.0)).collect();
    edges.extend((0..400).flat_map(|v| [(v, 400, -1.0), (v, 401, -1.0)]));
    Matrix::new(&dominant(402, &edges, 1.0), &edges)
}

/// A `side × side` grid from vertex `first`, each edge's value `sign(e)`, the `e`th edge in order.
fn grid(first: usize, side: usize, sign: impl Fn(usize) -> f64) -> Vec<(usize, usize, f64)> {
    let right = (0..side * side)
        .filter(|v| v % side + 1 < side)
        .map(|v| (v, v + 1));
    let down = (0..side * (side - 1)).map(|v| (v, v + side));
    (right.chain(down).enumerate())
        .map(|(e, (a, b))| (first + a, first + b, sign(e)))
        .collect()
}

/// Each vertex's `Σ|a_ij|` times `scale`.
fn dominant(n: usize, edges: &[(usize, usize, f64)], scale: f64) -> Vec<f64> {
    let mut diagonal = vec![0.0; n];
    for &(a, b, value) in edges {
        diagonal[a] += scale * value.abs();
        diagonal[b] += scale * value.abs();
    }
    diagonal
}

/// A floating 20 × 20 grid Laplacian, a grounded path of 6, three lone vertices and a dead one.
fn mixed() -> Matrix {
    let mut edges = grid(0, 20, |_| -1.0);
    edges.extend((400..405).map(|v| (v, v + 1, -1.0)));
    let mut diagonal = dominant(410, &edges, 1.0);
    diagonal[400] += 1.0;
    diagonal[406..409].fill(2.0);
    Matrix::new(&diagonal, &edges)
}

/// A 20 × 20 grid whose edges have `sign`, each diagonal `scale` times its row's off-diagonal sum.
fn signed(sign: impl Fn(usize) -> f64, scale: f64) -> Matrix {
    let edges = grid(0, 20, sign);
    Matrix::new(&dominant(400, &edges, scale), &edges)
}

/// Every seventh edge positive: no `±1` congruence folds it.
fn frustrated(e: usize) -> f64 {
    if e.is_multiple_of(7) {
        1.0
    } else {
        -1.0
    }
}

/// `input` reduced and factored on the calling thread alone, so no pool allocates beside it.
fn factorize<'a, T: Real>(input: impl Into<Input<'a, T, u32>>, config: Config) -> ApproxInverse<T> {
    let (policy, one) = (ScalingPolicy::default(), Threads::ONE);
    let reduced = Sgdd::reduce(input, policy, one, Control::default()).expect("reduces");
    reduced
        .factor(config, one, Control::default())
        .expect("factors")
}

/// Dense, folded, cover and signed Choleskys, sign and scaled congruences, block eliminations, clamps, lone vertices and `f32` hubs of a graph and of a gram: what a build leaves live is `bytes()` less the factor itself, which lives on the stack, with no warm-up.
#[test]
fn bytes_counts_every_byte_a_factor_holds() {
    let approximate = Config {
        exact_max_dim: 0,
        ..Config::default()
    };
    let matrices = [
        ("grid, path, lone and dead", mixed(), Config::default()),
        (
            "grid, AC2",
            mixed(),
            Config {
                sampling: Sampling::CliqueTree {
                    copies: NonZeroU32::new(2).expect("two"),
                },
                ..approximate
            },
        ),
        ("balanced signs", signed(|_| 1.0, 1.0), Config::default()),
        (
            "frustrated, cover",
            signed(frustrated, 1.0),
            Config::default(),
        ),
        (
            "frustrated, signed",
            signed(frustrated, 1.0),
            Config {
                frustrated: FrustratedRoute::Signed,
                ..Config::default()
            },
        ),
        (
            "frustrated, dense",
            signed(frustrated, 1.0),
            Config {
                exact_max_dim: 400,
                ..Config::default()
            },
        ),
        (
            "short of dominance",
            signed(|_| -1.0, 0.8),
            Config::default(),
        ),
    ];
    let gram = Bipartite::groups(8, &[(120, 60, false), (60, 30, true)]);
    let grams = [
        ("gram", Config::default()),
        (
            "gram, exact complement",
            Config {
                complement: SchurMode::Exact,
                ..approximate
            },
        ),
    ];
    let mut shown = String::new();
    for (name, matrix, config) in &matrices {
        shown += &checked(name, || factorize(matrix.view(), *config));
    }
    for (name, config) in &grams {
        shown += &checked(name, || factorize(gram.view(), *config));
    }
    let hubs = hubs();
    let narrow: Vec<f32> = hubs.values.iter().map(|&value| value as f32).collect();
    let view = CsrRef::new(402, &hubs.ptrs, &hubs.columns, &narrow).expect("valid CSR");
    shown += &checked("hubs in f32", || factorize(view, approximate));
    let worker: Vec<u32> = (0..400).flat_map(|w| [w, w]).collect();
    let firm: Vec<u32> = (0..400).flat_map(|w| [0, 1 + w % 60]).collect();
    let workers = FactorWidth1::new(400, &worker).expect("valid factor");
    let firms = FactorWidth1::new(61, &firm).expect("valid factor");
    let gram = BipartiteFactorWidth2::<f32, _>::new(workers, firms).expect("valid gram");
    let held = checked("gram with a hub in f32", || {
        factorize(gram, Config::default())
    });
    assert!(
        held.contains("ends: [RunEnd"),
        "its elimination holds no runs"
    );
    for kind in [
        "Dense(",
        "Folded(",
        "Cover(",
        "Signed(",
        "Signs(",
        "Scaled(",
        "elimination: Some",
        "clamp: Some",
        "inverse_pivots: [0.5",
        "ends: [RunEnd",
    ] {
        assert!(shown.contains(kind), "no factor holds {kind}");
    }
}
