//! A build under a control: interrupted before a block or at a safe point inside one, its progress counted in vertices, its stages named.

use std::num::NonZeroUsize;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};
use std::sync::Mutex;

use approx_chol::input::{CsrRef, Input, Laplacian, Side};
use approx_chol::{
    factorize_complement, factorize_progress, factorize_with, Build, BuildError, BuildEvent,
    Complement, Config, Control, ScalingOutcome, ScalingPolicy, Sgdd, Threads,
};
use inflight::{
    Closed, Convergence, Ended, Flag, Interrupt, Interrupting, Interruption, Level, Listen,
    Progress, Timings,
};

use crate::common::bipartite::Bipartite;
use crate::common::build::{none, Counted};
use crate::common::disjoint::Disjoint;
use crate::common::entry::cast_all;
use crate::common::graph::{Edge, Graph};

const ONE: Threads = Threads::Count(NonZeroUsize::MIN);

/// Lets `left` checks pass, then interrupts every one after.
struct After(AtomicIsize);

impl After {
    fn new(left: isize) -> Self {
        Self(AtomicIsize::new(left))
    }
}

impl Interrupt for After {
    fn check(&self) -> ControlFlow<Interruption> {
        match self.0.fetch_sub(1, Relaxed) > 0 {
            true => ControlFlow::Continue(()),
            false => ControlFlow::Break(Interruption::Requested),
        }
    }
}

/// Each progress report any scope of the call makes, and how each scope ended, by name; once `stop_after` reports that count something are in, it raises `flag`. A stage's first report, as it opens, counts nothing.
#[derive(Default)]
struct Recorder {
    progress: Mutex<Vec<(u64, Option<u64>)>>,
    closed: Mutex<Vec<(&'static str, Ended)>>,
    stop_after: Option<usize>,
    /// Raises `flag` too, once this many scopes of the name have closed.
    stop_closed: Option<(&'static str, usize)>,
    flag: Flag,
}

impl Recorder {
    /// Raises its flag once `blocks` have been counted.
    fn stopping_after(blocks: usize) -> Self {
        Self {
            stop_after: Some(blocks),
            ..Self::default()
        }
    }

    /// Raises its flag once `times` scopes named `name` have closed.
    fn stopping_at(name: &'static str, times: usize) -> Self {
        Self {
            stop_closed: Some((name, times)),
            ..Self::default()
        }
    }

    /// Its flag as the interrupt, itself as the listener.
    fn control(&self) -> Control<'_, Build> {
        Control::new(&self.flag, self)
    }
}

impl Listen<Build> for Recorder {
    fn progress(&self, progress: Progress) {
        let mut seen = self.progress.lock().unwrap();
        seen.push((progress.done, progress.total));
        let counted = seen.iter().filter(|(done, _)| *done > 0).count();
        if progress.done > 0 && self.stop_after == Some(counted) {
            self.flag.raise(Interruption::Requested);
        }
    }

    fn closed(&self, closed: Closed) {
        let mut seen = self.closed.lock().unwrap();
        seen.push((closed.name, closed.ended));
        let times = |name| seen.iter().filter(|(closed, _)| *closed == name).count();
        if (self.stop_closed).is_some_and(|(name, stop)| times(name) == stop) {
            self.flag.raise(Interruption::Requested);
        }
    }
}

/// `count` disjoint paths of `len` vertices, each grounded at its first: a CSR of `count` blocks.
fn paths(count: usize, len: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut graph = Graph::new(
        count * len,
        (0..count)
            .flat_map(|p| {
                (0..len - 1).map(move |i| Edge::negative(p * len + i, p * len + i + 1, 1.0))
            })
            .collect(),
    );
    (0..count).for_each(|p| graph.ground[p * len] = 1.0);
    graph.csr(false)
}

/// The stages among the scopes that closed, in order: a stage's own steps left out.
fn stages(closed: &[(&'static str, Ended)]) -> Vec<(&'static str, Ended)> {
    let stage = |name: &str| matches!(name, "reduce" | "form" | "factor" | "factorize");
    closed
        .iter()
        .copied()
        .filter(|(name, _)| stage(name))
        .collect()
}

fn interrupted<R>(built: Result<R, BuildError>) -> Option<Interruption> {
    built.err().as_ref().and_then(Interrupting::interruption)
}

#[test]
fn a_raised_flag_stops_a_reduce_before_its_first_block() {
    let gram = Disjoint::new(&[50; 8], |_| false);
    let flag = Flag::new();
    flag.raise(Interruption::Deadline);
    let reduced = Sgdd::reduce(
        gram.view(),
        ScalingPolicy::default(),
        Threads::All,
        Control::new(&flag, &()),
    );
    assert_eq!(interrupted(reduced), Some(Interruption::Deadline));
}

/// A stage with no block to check before still checks once: a raised flag stops it although every vertex is isolated.
#[test]
fn a_raised_flag_stops_a_stage_of_isolated_vertices() {
    let (n, ptrs, cols, vals) = (4, [0u32, 1, 2, 3, 4], [0u32, 1, 2, 3], [1.0; 4]);
    let csr = CsrRef::new(n, &ptrs, &cols, &vals).unwrap();
    let flag = Flag::new();
    flag.raise(Interruption::Deadline);
    let control = Control::new(&flag, &());
    let reduced = Sgdd::reduce(csr, ScalingPolicy::default(), ONE, control);
    assert_eq!(interrupted(reduced), Some(Interruption::Deadline));
    let reduced = Sgdd::reduce(csr, ScalingPolicy::default(), ONE, none());
    let factored = reduced.unwrap().factor(Config::default(), ONE, control);
    assert_eq!(interrupted(factored), Some(Interruption::Deadline));
}

/// A reduce checks before each of its blocks, so a stop lands at the next one: eight 40-vertex blocks on one thread, after the stage's check, the one after assembly and the one after arranging.
#[test]
fn a_reduce_checks_before_each_block() {
    let reduce = |input: Input<'_, f64, u32>| {
        checks(|c| Sgdd::reduce(input, ScalingPolicy::default(), ONE, c))
    };
    let (ptrs, cols, vals) = paths(8, 40);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(8 * 40, &ptrs, &cols, &vals).unwrap();
    assert_eq!(reduce(csr.into()), 3 + 8, "csr");
    let (a, b): (Vec<u32>, Vec<u32>) = (0..8 * 40u32)
        .filter(|v| v % 40 != 39)
        .map(|v| (v, v + 1))
        .unzip();
    let incidence = Laplacian::new(8 * 40, &a, &b).unwrap();
    assert_eq!(reduce(incidence.into()), 3 + 8, "incidence");
    // A connected input's one block, moved in whole.
    let (ptrs, cols, vals) = paths(1, 400);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(400, &ptrs, &cols, &vals).unwrap();
    assert_eq!(reduce(csr.into()), 3 + 1, "connected csr");
    let (a, b): (Vec<u32>, Vec<u32>) = (0..399u32).map(|v| (v, v + 1)).unzip();
    let incidence = Laplacian::new(400, &a, &b).unwrap();
    assert_eq!(reduce(incidence.into()), 3 + 1, "connected incidence");
    // A valued Gram's block, certified, settles on a pass over `V` after it: two more, before that pass and before settling.
    let gram = Disjoint::new(&[40], |_| true);
    assert_eq!(reduce(gram.view().into()), 3 + 1 + 2, "values");
}

/// Eight blocks short of dominance on one thread, the flag raised as the third one's scaling closes: the reduce stops before the fourth, whose scaling never completes.
#[test]
fn a_reduce_stops_before_the_next_block_s_scaling() {
    let gram = Disjoint::new(&[40; 8], |_| false);
    let listener = Recorder::stopping_at("scaling", 3);
    let control = listener.control();
    let reduced = Sgdd::reduce(gram.view(), ScalingPolicy::default(), ONE, control);
    assert_eq!(interrupted(reduced), Some(Interruption::Requested));
    let closed = listener.closed.lock().unwrap();
    let scaled = |&&(name, ended): &&(&str, Ended)| name == "scaling" && ended == Ended::Completed;
    assert_eq!(closed.iter().filter(scaled).count(), 3, "{closed:?}");
}

#[test]
fn a_factor_stops_at_the_next_block_and_counts_the_blocks_before() {
    let gram = Disjoint::new(&[50; 8], |_| false);
    let reduced = Sgdd::reduce(gram.view(), ScalingPolicy::default(), ONE, none()).unwrap();
    let recorder = Recorder::stopping_after(2);
    let factored = reduced.factor(Config::default(), ONE, recorder.control());
    assert_eq!(interrupted(factored), Some(Interruption::Requested));
    let progress = recorder.progress.lock().unwrap();
    assert_eq!(
        *progress,
        [(0, Some(400)), (50, Some(400)), (100, Some(400))]
    );
    let closed = recorder.closed.lock().unwrap();
    assert_eq!(
        *closed,
        [("factor", Ended::Interrupted(Interruption::Requested))]
    );
}

/// 4096 two-vertex blocks on one thread, the flag raised at the first report, 8 vertices in: the check that sees it comes within 32 vertices, and every block after fails its own, so at most 4 more reports come, after the stage's opening one.
#[test]
fn small_blocks_stop_once_a_check_sees_the_flag() {
    let (ptrs, cols, vals) = paths(4096, 2);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(8192, &ptrs, &cols, &vals).unwrap();
    let reduced = Sgdd::reduce(csr, ScalingPolicy::default(), ONE, none()).unwrap();
    let recorder = Recorder::stopping_after(1);
    let factored = reduced.factor(Config::default(), ONE, recorder.control());
    assert_eq!(interrupted(factored), Some(Interruption::Requested));
    let progress = recorder.progress.lock().unwrap();
    assert!((2..=6).contains(&progress.len()), "{progress:?}");
}

/// A Rust caller's one bar over a build: a closure hears the factor stage's vertices as one count that only grows, against `n` from the first count, ending at `n`; the reduce stage counts none.
#[test]
fn a_closure_hears_a_whole_build_as_one_count() {
    let gram = Disjoint::new(&[4000, 1, 3000, 1, 2000], |_| false);
    let heard = Mutex::new(Vec::new());
    let bar = factorize_progress(gram.n)
        .on_progress(|done, total| heard.lock().unwrap().push((done, total)));
    factorize_with(
        gram.view(),
        Config::default(),
        ScalingPolicy::default(),
        Control::listening(&bar),
    )
    .unwrap();
    let heard = heard.into_inner().unwrap();
    let total = gram.n as u64;
    assert!(heard.iter().all(|&(_, t)| t == Some(total)), "{heard:?}");
    assert!(heard.windows(2).all(|w| w[0].0 < w[1].0), "{heard:?}");
    assert_eq!(heard.last(), Some(&(total, Some(total))));
}

/// Many small blocks: a listener hears at most about a thousand reports, not one a block, fewer where threads share a count, after the one that opens the count. On four threads, as each thread's last vertices short of a step wait for the stage's end.
#[test]
fn progress_comes_a_thousandth_of_the_vertices_at_a_time() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(progress_comes_a_thousandth_of_the_vertices_on_this_pool);
}

fn progress_comes_a_thousandth_of_the_vertices_on_this_pool() {
    let (count, len) = (1 << 12, 2);
    let (ptrs, cols, vals) = paths(count, len);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(count * len, &ptrs, &cols, &vals).unwrap();
    let n = (count * len) as u64;
    let reduced = Sgdd::reduce(csr, ScalingPolicy::default(), Threads::All, none());
    let recorder = Recorder::default();
    let factored = reduced.unwrap().factor(
        Config::default(),
        Threads::All,
        Control::new(&(), &recorder),
    );
    factored.unwrap();
    let progress = recorder.progress.lock().unwrap();
    let reports = progress.len();
    assert!((500..=1026).contains(&reports), "{reports}");
    assert!(
        progress.windows(2).all(|w| w[0].0 <= w[1].0),
        "{progress:?}"
    );
    assert_eq!(progress.last(), Some(&(n, Some(n))));
}

#[test]
fn a_complement_forms_and_factors_under_its_control() {
    let graph = Bipartite::three_groups();
    let reduce = || {
        Complement::reduce_onto(
            graph.view(),
            Side::Left,
            ScalingPolicy::default(),
            ONE,
            none(),
        )
        .unwrap()
    };
    let n = graph.n_left as u64;

    let recorder = Recorder::default();
    let formed = reduce().form(Config::default(), ONE, Control::new(&(), &recorder));
    let formed = formed.unwrap();
    assert_eq!(
        recorder.progress.lock().unwrap().last(),
        Some(&(n, Some(n)))
    );
    assert_eq!(
        *recorder.closed.lock().unwrap(),
        [("form", Ended::Completed)]
    );
    formed.factor(ONE, none()).unwrap();

    let after = After::new(1);
    let formed = reduce().form(Config::default(), ONE, Control::new(&after, &()));
    assert_eq!(interrupted(formed), Some(Interruption::Requested));
    let after = After::new(1);
    let factored = reduce().factor(Config::default(), ONE, Control::new(&after, &()));
    assert_eq!(interrupted(factored), Some(Interruption::Requested));
}

#[test]
fn a_one_shot_build_names_its_two_stages_inside_it() {
    let gram = Disjoint::new(&[50; 4], |k| k == 3);
    let recorder = Recorder::default();
    let built = factorize_with(
        gram.view(),
        Config::default(),
        ScalingPolicy::default(),
        Control::new(&(), &recorder),
    );
    built.unwrap();
    let closed = recorder.closed.lock().unwrap();
    let names: Vec<_> = closed.iter().map(|&(name, _)| name).collect();
    // The fourth block's null vector scales it.
    let reduce = ["assemble", "arrange", "scaling", "scaling", "scaling"];
    assert_eq!(
        names,
        [&reduce[..], &["reduce", "factor", "factorize"]].concat()
    );

    let graph = Bipartite::three_groups();
    let timings = Timings::default();
    let built = factorize_complement(
        graph.view(),
        Side::Left,
        Config::default(),
        ScalingPolicy::default(),
        Control::new(&(), &timings),
    );
    built.unwrap();
    let totals = timings.totals();
    assert!(["factor", "factorize", "reduce"]
        .iter()
        .all(|stage| totals.contains_key(stage)));
}

/// The last estimate of the scaling under way, how each scaling ended after it, and how many clamps the reduction found refuted and unsettled.
#[derive(Default)]
struct Converging {
    estimate: Mutex<Option<f64>>,
    scaled: Mutex<Vec<([f64; 2], ScalingOutcome)>>,
    uncertified: Mutex<Option<[usize; 2]>>,
}

impl Listen<Build> for Converging {
    fn hears(&self, level: Level) -> bool {
        level != Level::Trace
    }

    fn converge(&self, convergence: Convergence) {
        *self.estimate.lock().unwrap() = Some(convergence.estimate);
    }

    fn event(&self, _: Level, event: &BuildEvent) {
        match *event {
            BuildEvent::Scaled {
                outcome, violation, ..
            } => {
                let last = self.estimate.lock().unwrap().take();
                let mut scaled = self.scaled.lock().unwrap();
                scaled.push(([last.expect("an estimate"), violation], outcome));
            }
            BuildEvent::Reduced {
                refuted, unsettled, ..
            } => *self.uncertified.lock().unwrap() = Some([refuted, unsettled]),
            _ => {}
        }
    }
}

/// A scaling's last estimate is the violation it ends on, also where it takes no step; the reduction counts those that certify nothing.
#[rstest::rstest]
#[case::certified(ScalingPolicy::default(), ScalingOutcome::Certified)]
#[case::out_of_steps(ScalingPolicy::new(1e-9, 0).unwrap(), ScalingOutcome::Unsettled)]
#[case::out_of_steps_later(ScalingPolicy::new(1e-12, 2).unwrap(), ScalingOutcome::Unsettled)]
fn a_scaling_ends_on_its_last_estimate(
    #[case] policy: ScalingPolicy,
    #[case] ends: ScalingOutcome,
) {
    let gram = Disjoint::new(&[50; 2], |_| false);
    let heard = Converging::default();
    Sgdd::reduce(gram.view(), policy, ONE, Control::new(&(), &heard)).unwrap();
    let scaled = heard.scaled.lock().unwrap();
    assert_eq!(scaled.len(), 2);
    for &([last, violation], outcome) in scaled.iter() {
        assert_eq!((last, outcome), (violation, ends));
    }
    let unsettled = match ends {
        ScalingOutcome::Certified => 0,
        _ => 2,
    };
    assert_eq!(*heard.uncertified.lock().unwrap(), Some([0, unsettled]));
}

/// The reduce completes and the factor is interrupted: each stage ends as it ran, the one-shot build as its factor.
#[test]
fn an_interrupted_factor_ends_the_one_shot_build_interrupted() {
    let gram = Disjoint::new(&[50; 4], |_| false);
    let listener = Recorder::stopping_at("reduce", 1);
    let built = factorize_with(
        gram.view(),
        Config::default(),
        ScalingPolicy::default(),
        listener.control(),
    );
    assert_eq!(interrupted(built), Some(Interruption::Requested));
    let interrupted = Ended::Interrupted(Interruption::Requested);
    assert_eq!(
        stages(&listener.closed.lock().unwrap()),
        [
            ("reduce", Ended::Completed),
            ("factor", interrupted),
            ("factorize", interrupted)
        ]
    );
}

/// Rows 1 and 2 at diagonal `2^-960` share an edge of `2^1000`, which no scaling brings into range: the reduce fails, and the one-shot build with it, neither interrupted.
#[test]
fn a_failed_reduce_ends_the_one_shot_build_failed() {
    let (tiny, huge) = (2f64.powi(-960), 2f64.powi(1000));
    let (ptrs, cols) = ([0u32, 2, 5, 7], [0u32, 1, 0, 1, 2, 1, 2]);
    let vals = [1.0, -1.0, -1.0, tiny, -huge, -huge, tiny];
    let csr = CsrRef::new(3, &ptrs, &cols, &vals).unwrap();
    let recorder = Recorder::default();
    let built = factorize_with(
        csr,
        Config::default(),
        ScalingPolicy::default(),
        Control::new(&(), &recorder),
    );
    let error = built.unwrap_err();
    assert!(matches!(error, BuildError::OutOfRange { .. }), "{error:?}");
    assert_eq!(error.interruption(), None);
    assert_eq!(
        stages(&recorder.closed.lock().unwrap()),
        [("reduce", Ended::Failed), ("factorize", Ended::Failed)]
    );
}

#[test]
fn an_interrupted_reduce_ends_the_one_shot_build_interrupted() {
    let gram = Disjoint::new(&[50; 4], |_| false);
    let (after, recorder) = (After::new(1), Recorder::default());
    let built = factorize_with(
        gram.view(),
        Config::default(),
        ScalingPolicy::default(),
        Control::new(&after, &recorder),
    );
    assert_eq!(interrupted(built), Some(Interruption::Requested));
    let interrupted = Ended::Interrupted(Interruption::Requested);
    assert_eq!(
        stages(&recorder.closed.lock().unwrap()),
        [("reduce", interrupted), ("factorize", interrupted)]
    );
}

/// A safe point inside a block: the `before` checks up to the block's own, the stage's first among them, pass, the next one interrupts, and the block is never counted: no approximate elimination passed a pivot check. A stage that counts states its total as it opens, and no more.
fn stops_inside_its_block<R>(
    stage: &str,
    before: isize,
    build: impl FnOnce(Control<'_, Build>) -> Result<R, BuildError>,
) {
    let (after, recorder) = (After::new(before), Recorder::default());
    let built = build(Control::new(&after, &recorder));
    assert_eq!(interrupted(built), Some(Interruption::Requested), "{stage}");
    let progress = recorder.progress.lock().unwrap();
    assert!(
        matches!(progress[..], [] | [(0, Some(_))]),
        "{stage}: {progress:?}"
    );
}

/// A square grid grounded at its first vertex, reduced to one block.
fn grounded_grid(side: usize) -> Sgdd<f64> {
    scaled_grid(side, |v| f64::from(v == 0), |_| 1.0)
}

/// `D (L + G) D` of a square grid, reduced to one block.
fn scaled_grid(side: usize, ground: impl Fn(usize) -> f64, d: impl Fn(usize) -> f64) -> Sgdd<f64> {
    let mut graph = crate::common::grid::grid(side, side);
    graph.ground = (0..side * side).map(ground).collect();
    let d: Vec<f64> = (0..side * side).map(d).collect();
    let (ptrs, cols, vals) = crate::common::scaling::congruent::<f64>(&graph, &d);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(side * side, &ptrs, &cols, &vals).unwrap();
    Sgdd::reduce(csr, ScalingPolicy::default(), ONE, none()).unwrap()
}

/// The first check precedes pivot 256. On a 16 × 16 grid this is the final pivot.
#[test]
fn an_interruption_before_a_pivot_counts_only_completed_pivots() {
    for side in [16, 64] {
        let (after, recorder) = (After::new(2), Recorder::default());
        let built =
            grounded_grid(side).factor(Config::default(), ONE, Control::new(&after, &recorder));
        assert_eq!(interrupted(built), Some(Interruption::Requested));
        let n = Some((side * side) as u64);
        assert_eq!(*recorder.progress.lock().unwrap(), [(0, n), (255, n)]);
    }
}

/// One large block moves its factor's progress as its pivot loop goes, a check's pivots at a time, and still ends at every vertex once: a scaled one too, whether it floats on its first factor or is factored again on its ground. One whose rows all have a surplus is factored once, on them.
#[test]
fn a_large_block_counts_its_pivots_as_it_goes() {
    let d = |i: usize| 1.0 + (i % 7) as f64 / 8.0;
    let scaled = |ground: f64| scaled_grid(64, move |v| if v == 0 { ground } else { 0.0 }, d);
    // A factor as a floating block, which a scaled one's first is, has no pivot 4096, and so no check before it.
    for (block, floats, checks) in [
        (grounded_grid(64), false, 16),
        (scaled(0.0), true, 15),
        (scaled(1.0), false, 15),
        (scaled_grid(64, |_| 1e-2, d), false, 16),
    ] {
        let recorder = Recorder::default();
        let factor = block.factor(Config::default(), ONE, Control::new(&(), &recorder));
        assert!(factor.unwrap().components().all(|c| c.floats() == floats));
        let progress = recorder.progress.lock().unwrap();
        let n = 64 * 64;
        let inside: Vec<u64> = std::iter::once(0)
            .chain((1..=checks).map(|k| 256 * k - 1))
            .collect();
        let heard: Vec<u64> = progress.iter().map(|&(done, _)| done).collect();
        assert_eq!(heard[..inside.len()], inside[..], "{progress:?}");
        assert_eq!(progress.last(), Some(&(n, Some(n))));
    }
}

/// A frustrated block eliminates its two sheets, about twice its vertices in pivots: each check counts its share of the block's vertices, so the count reaches them only as the elimination ends.
#[test]
fn a_frustrated_block_counts_its_vertices_across_both_sheets() {
    let n = 64 * 64;
    let (ptrs, cols, vals) = crate::common::grid::light_row(64, 1.0).csr(false);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(n, &ptrs, &cols, &vals).unwrap();
    let reduced = Sgdd::reduce(csr, ScalingPolicy::default(), ONE, none()).unwrap();
    let recorder = Recorder::default();
    reduced
        .factor(Config::default(), ONE, Control::new(&(), &recorder))
        .unwrap();
    let progress = recorder.progress.lock().unwrap();
    let n = n as u64;
    // A plain grid has 16 checks before completion. The two sheets need more.
    let below = progress.iter().take_while(|&&(done, _)| done < n).count();
    assert!(below > (n / 256) as usize, "{progress:?}");
    assert!(
        progress[below..].iter().all(|&p| p == (n, Some(n))),
        "{progress:?}"
    );
}

/// A block factored densely, as a raised `exact_max_dim` asks, stops inside its elimination.
#[test]
fn a_dense_block_stops_inside_its_elimination() {
    let (ptrs, cols, vals) = paths(1, 600);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(600, &ptrs, &cols, &vals).unwrap();
    let dense = Config {
        exact_max_dim: 600,
        ..Config::default()
    };
    let reduce = || Sgdd::reduce(csr, ScalingPolicy::default(), ONE, none()).unwrap();
    // Past the stage's check, the block's own and the one before column 1: a check only ahead of the elimination would let it end.
    stops_inside_its_block("factor", 3, |c| reduce().factor(dense, ONE, c));
}

#[test]
fn a_block_short_of_dominance_stops_inside_its_scaling() {
    let gram = Disjoint::new(&[400], |_| false);
    // The stage's, after assembly, after arranging, and before its block.
    stops_inside_its_block("reduce", 4, |c| {
        Sgdd::reduce(gram.view(), ScalingPolicy::default(), ONE, c)
    });
}

#[test]
fn a_sampled_complement_stops_inside_its_form() {
    let graph = Bipartite::groups(48, &[(3200, 700, false)]);
    let reduce = || {
        let reduced = Complement::reduce_onto(
            graph.view(),
            Side::Left,
            ScalingPolicy::default(),
            ONE,
            none(),
        );
        reduced.unwrap()
    };
    stops_inside_its_block("form", 2, |c| reduce().form(Config::default(), ONE, c));
    stops_inside_its_block("factor", 2, |c| reduce().factor(Config::default(), ONE, c));
}

/// A path of `spine` vertices, each with `leaves` leaves, grounded at its first: its leaves pivot first, as local minima, then the spine in minimum-degree order.
fn caterpillar(spine: usize, leaves: usize) -> Graph {
    let along = (1..spine).map(|v| Edge::negative(v - 1, v, 1.0));
    let hanging = (0..spine * leaves).map(|k| Edge::negative(k / leaves, spine + k, 1.0));
    let mut graph = Graph::new(spine * (1 + leaves), along.chain(hanging).collect());
    graph.ground[0] = 1.0;
    graph
}

#[test]
fn both_pivot_loops_check_every_few_hundred_pivots() {
    let graph = caterpillar(1030, 3);
    let (ptrs, cols, vals) = graph.csr(false);
    let (ptrs, cols): (Vec<u32>, Vec<u32>) = (cast_all(&ptrs), cast_all(&cols));
    let csr = CsrRef::new(graph.n, &ptrs, &cols, &vals).unwrap();
    let reduced = Sgdd::reduce(csr, ScalingPolicy::default(), ONE, none());
    let reduced = reduced.unwrap();
    let checks = checks(|c| reduced.factor(Config::default(), ONE, c));
    // The stage's check and the block's own, every 256th of 3090 leaves (12), one after their merge, every 256th of the spine's 1029 pivots (4): one more than a single loop over all 4119 pivots would make (16 + 2).
    assert_eq!(checks, 2 + 12 + 1 + 4);
}

/// The checks `build` asks under a control that never interrupts.
fn checks<R>(build: impl FnOnce(Control<'_, Build>) -> Result<R, BuildError>) -> usize {
    let counted = Counted::default();
    build(Control::new(&counted, &())).unwrap();
    counted.checks()
}

#[test]
fn an_exact_form_checks_every_few_thousand_eliminated_rows() {
    let reduced = exactly_formed();
    let checks = checks(|c| reduced.form(Config::default(), ONE, c));
    // The stage's, the first kept row's, then one per 4096 eliminated rows a kept row meets; the block, of 8 vertices, is too small to check before itself.
    assert!((2 + 8 * 2..=2 + 8 * 3).contains(&checks), "{checks}");
}

/// 8 kept vertices, which form densely, so exactly; each meets about 10⁴ of the 2·10⁴ eliminated.
fn exactly_formed() -> Complement {
    let graph = Bipartite::groups(4, &[(20_000, 8, false)]);
    let reduced = Complement::reduce_onto(
        graph.view(),
        Side::Right,
        ScalingPolicy::default(),
        ONE,
        none(),
    );
    reduced.unwrap()
}

#[test]
fn an_exact_form_stops_before_a_kept_row_and_inside_one() {
    // The stage's check, then the first kept row's: its block, of 8 vertices, checks before itself only with 32 due.
    for before in [1, 2] {
        stops_inside_its_block("form", before, |c| {
            exactly_formed().form(Config::default(), ONE, c)
        });
        stops_inside_its_block("factor", before, |c| {
            exactly_formed().factor(Config::default(), ONE, c)
        });
    }
}

#[test]
fn a_sampled_merge_checks_before_each_bucket() {
    let graph = Bipartite::groups(4, &[(3200, 20, false)]);
    let reduced = Complement::reduce_onto(
        graph.view(),
        Side::Left,
        ScalingPolicy::default(),
        ONE,
        none(),
    );
    let reduced = reduced.unwrap();
    let checks = checks(|c| reduced.form(Config::default(), ONE, c));
    // The stage's, the block's, a sampling task's, and 9 to 16 buckets of 3200 kept rows.
    assert!((3 + 9..=3 + 16).contains(&checks), "{checks}");
}
