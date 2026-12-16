//! A worker–firm complement's setup by stage, within's difficult panel at copies 2 and 8, at 8 also under `Count(4)`: `reduce` assembles `C` from the panel's sorted rows, `factor` forms the complement onto the firms, merging its sampled fill, and factors it. On a pool of four, and the round-robin panel on the calling thread too; the sweep that set the assembly's pieces and the merge's grain (2¹⁴–2¹⁸ columns and fill, 1–8 per task) ran these.
#[path = "../tests/integration/common/bipartite.rs"]
#[allow(dead_code, reason = "the bench builds only the round-robin panel")]
mod bipartite;
#[path = "../tests/integration/common/build.rs"]
#[allow(dead_code)]
mod build;
#[path = "common/panel.rs"]
mod panel;
#[path = "../tests/integration/common/sparse.rs"]
#[allow(dead_code, reason = "the bench takes only its clique-tree sampling")]
mod sparse;

use std::num::NonZeroUsize;
use std::time::Duration;

use approx_chol::input::{BipartiteFactorWidth2, Side};
use approx_chol::{Complement, Config, ScalingPolicy, Threads};
use bipartite::Bipartite;
use build::none;
use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, SamplingMode};
use panel::{Panel, OBSERVATIONS_PER_WORKER};
use rand::rngs::SmallRng;
use rand::SeedableRng;

/// Observations per person in the round-robin panel, as within's difficult panels draw them.
const PER_PERSON: usize = 3;

/// Workers per firm, each shape's ratio but the difficult panel's.
const WORKERS_PER_FIRM: usize = 10;

/// The difficult panel's years per worker, as within's benchmark draws them.
const YEARS: usize = 10;

/// The difficult panel's workers per firm.
const DIFFICULT_PER_FIRM: usize = 23;

fn bench_complement(c: &mut Criterion) {
    let mut group = c.benchmark_group("complement");
    group.sample_size(10);
    group.sampling_mode(SamplingMode::Flat);
    group.warm_up_time(Duration::from_secs(1));
    let pool = (rayon::ThreadPoolBuilder::new().num_threads(4).build()).expect("a pool");
    let (policy, ac) = (ScalingPolicy::default(), Config::default());
    let copies = |k| Config {
        sampling: sparse::clique_tree(k),
        ..ac
    };
    let (all, one) = (("t4", Threads::All), ("t1", Threads::ONE));
    let count = (
        "count4",
        Threads::Count(NonZeroUsize::new(4).expect("four")),
    );
    let mut stages = |shape: &str,
                      size: &str,
                      gram: BipartiteFactorWidth2<'_, f64>,
                      (budget, threads): (&str, Threads),
                      factors: &[(&str, Config)]| {
        let reduce = || {
            let reduced = Complement::reduce_onto(gram, Side::Right, policy, threads, none());
            reduced.expect("reduces")
        };
        let id = |stage| BenchmarkId::new(format!("{shape}/{budget}/{stage}"), size);
        group.bench_function(id("reduce"), |b| b.iter(|| pool.install(reduce)));
        for &(stage, config) in factors {
            group.bench_function(id(stage), |b| {
                let factor = |complement: Complement| {
                    pool.install(|| complement.factor(config, threads, none()).unwrap())
                };
                b.iter_batched(|| pool.install(reduce), factor, BatchSize::PerIteration);
            });
        }
    };
    let ac_factor = [("factor", ac)];
    for (observations, size) in [
        (1 << 20, "1M"),
        (1 << 22, "4M"),
        (1 << 24, "16M"),
        (40 << 20, "40M"),
    ] {
        // Each panel dropped before the next is drawn, so one is held at a time.
        {
            let people = observations / PER_PERSON;
            let round_robin = Bipartite::round_robin(people, people / WORKERS_PER_FIRM, PER_PERSON);
            for budget in [all, one] {
                stages("round_robin", size, round_robin.view(), budget, &ac_factor);
            }
        }
        // The count as the Python binding's `threads=` passes; copies 2 where the counted draws
        // gain least.
        {
            let workers = observations / YEARS;
            let difficult = Bipartite::round_robin(workers, workers / DIFFICULT_PER_FIRM, YEARS);
            let both = [("factor_c2", copies(2)), ("factor_c8", copies(8))];
            stages("difficult", size, difficult.view(), all, &both);
            stages("difficult", size, difficult.view(), count, &both[1..]);
        }
        let workers = observations / OBSERVATIONS_PER_WORKER;
        let mut rng = SmallRng::seed_from_u64(0x539);
        {
            let uniform = Panel::new(workers, workers / WORKERS_PER_FIRM, &mut rng);
            stages("uniform", size, uniform.gram(), all, &ac_factor);
        }
        let slope = Panel::with_slope(workers, workers / WORKERS_PER_FIRM, &mut rng);
        stages("slope", size, slope.gram(), all, &ac_factor);
    }
    group.finish();
}

criterion_group!(benches, bench_complement);
criterion_main!(benches);
