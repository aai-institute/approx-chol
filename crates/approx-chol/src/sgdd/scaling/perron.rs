use super::normalized::Normalized;
use super::{Scaling, ScalingOutcome};
use inflight::{Halt, Scope, Target};

use crate::{Build, BuildEvent, Index, Real};

/// `[min_i, max_i] (Ny)_i / y_i` of a positive `y`, which brackets `ρ(N)` (Collatz 1942, Wielandt 1950), and its Rayleigh quotient, a sharper lower bound, `N` symmetric.
#[derive(Clone, Copy)]
struct Bracket {
    low: f64,
    high: f64,
    quotient: f64,
}

impl Bracket {
    /// How far past `1` the top is.
    fn violation(&self) -> f64 {
        (self.high - 1.0).max(0.0)
    }

    /// `Err` at the first row whose `y` is not positive or whose ratio is not finite.
    fn of<T: Real, I: Index>(
        n: &Normalized<'_, T, I>,
        y: &[f64],
        work: &mut [f64],
    ) -> Result<Self, usize> {
        if let Some(i) = y.iter().position(|&v| !(v.is_finite() && v > 0.0)) {
            return Err(i);
        }
        let scales = n.unscaled(y, work);
        let ratios = || (work.iter().zip(y).zip(scales)).map(|((&o, &y), &s)| s * o / y);
        let (mut low, mut high, mut finite) = (f64::INFINITY, 0.0f64, true);
        let (mut image, mut norm_squared) = (0.0, 0.0);
        // Relative to its peak, `y`'s squares stay in range; `y` itself is left as it is, so its products do too.
        let inverse_peak = 1.0 / y.iter().copied().fold(0.0, f64::max);
        for (t, y) in ratios().zip(y) {
            finite &= t.is_finite();
            (low, high) = (low.min(t), high.max(t));
            let y = y * inverse_peak;
            image += t * y * y;
            norm_squared += y * y;
        }
        // Less what the two sums may round by.
        let quotient = image / norm_squared * (1.0 - 2.0 * y.len() as f64 * f64::EPSILON);
        match finite {
            true => Ok(Self {
                low,
                high,
                quotient,
            }),
            false => {
                let row = ratios().position(|t| !t.is_finite());
                Err(row.expect("a ratio that is not finite has a row"))
            }
        }
    }
}

/// The largest violation the identity's `y = √d` may leave and still start the solve: within's near-shared blocks leave 4e-3 to 5e-3 and run 40% fewer steps from it (#561); one left 2.1 and its certificate factored 37% slower (#563). Unmeasured between the two.
const IDENTITY_START: f64 = 1e-2;

/// How far past `1` the first system's shift sits, in tolerances: its exact `y` certifies wherever `ρ` is under the shift (Ahmadinejad et al., arXiv:1810.02348 §3.1), and `ρ ≤ 1` bounds its condition by `4/tolerance` whatever `N`'s size, and so its steps.
pub(super) const FIRST_SHIFT: f64 = 0.5;

/// As [`FIRST_SHIFT`], of the systems after it: past any `ρ` the tolerance admits, so definite, and started from near the Perron vector.
const NEXT_SHIFT: f64 = 2.0;

/// The share of `y₀`'s least entry a settled residual is under. From the Perron vector `y`'s worst ratio is then `ρ + (shift − ρ)/16`, at [`NEXT_SHIFT`] a certificate for `ρ − 1` to `14/15` of the tolerance.
const UNSOLVED: f64 = 1.0 / 16.0;

/// The most steps to a certificate from which [`Search::settle`] goes on, for twice as many and [`DUE`] more. Few steps mean a gap in `N`'s spectrum, as hubs leave, so each further digit costs about as many as the last; without one they grow like `1/√tolerance`. The graphs of #645 certify in 3 to 28 steps and settle in 3 to 40 more; grids of 200² and up take 72 to certify.
const SHORT: usize = 32;

/// The step by which a settling must have brought the worst violation down tenfold, or it ends: those that settled had by 75 and more, within's blocks that did not by 3 (#645).
const DUE: usize = 16;

/// The ground of a settled block that is singular to rounding: small enough to cost CG nothing, large enough that its factor does not answer rounding with the null vector. From `1e-8` to `1e-6` stars and wheels took at most 9 steps to 1e-10 and `f32` factors at most 12, singular or grounded; at `1e-10` singular ones in `f32` stalled (#645).
const SETTLED_GROUND: f64 = 1e-8;

/// The search for a positive `y` with `Ny ≤ top·y`: the nearest one so far, its bracket, and the steps every solve shares.
struct Search<'n, 'a, 's, T, I> {
    n: &'n Normalized<'a, T, I>,
    top: f64,
    y: Vec<f64>,
    bracket: Bracket,
    /// The highest lower bound on `ρ` a bracket or a direction's Rayleigh quotient proved.
    floor: f64,
    /// The highest Rayleigh quotient of a `y`, a lower bound too, whichever `y` was kept.
    quotient: f64,
    /// Holds each product with `N`.
    work: Vec<f64>,
    iterations: usize,
    max_iterations: usize,
    /// A safe point before each step.
    scope: &'s Scope<'s, Build>,
    /// Hears the best violation so far.
    target: Target<'s, Build>,
    /// The step count at which the search ends unless its bracket's top is under the value.
    due: Option<(usize, f64)>,
}

impl<'n, 'a, 's, T: Real, I: Index> Search<'n, 'a, 's, T, I> {
    /// `y = 1`, or the identity's `√d` where that leaves less, and at most [`IDENTITY_START`] unless it is a certificate; `Err` at the row whose ratio is not finite.
    fn start(
        n: &'n Normalized<'a, T, I>,
        tolerance: f64,
        max_iterations: usize,
        scope: &'s Scope<'s, Build>,
    ) -> Result<Self, usize> {
        let top = 1.0 + tolerance;
        let (unit, mut work) = (vec![1.0; n.n()], vec![0.0; n.n()]);
        let bracket = Bracket::of(n, &unit, &mut work)?;
        let mut search = Self {
            n,
            top,
            y: unit,
            bracket,
            floor: bracket.low,
            quotient: bracket.quotient,
            work,
            iterations: 0,
            max_iterations,
            scope,
            target: scope.converge(tolerance),
            due: None,
        };
        let identity = n.identity();
        if let Ok(bracket) = Bracket::of(n, &identity, &mut search.work) {
            search.refute(bracket);
            if bracket.high < search.bracket.high && bracket.high <= top.max(1.0 + IDENTITY_START) {
                (search.y, search.bracket) = (identity, bracket);
            }
        }
        search.target.estimate(search.bracket.violation());
        Ok(search)
    }

    /// What it has proved of `ρ(N) ≤ top`.
    fn outcome(&self) -> ScalingOutcome {
        if self.bracket.high <= self.top {
            ScalingOutcome::Certified
        } else if self.floor.max(self.quotient) > self.top {
            ScalingOutcome::Refuted
        } else {
            ScalingOutcome::Unsettled
        }
    }

    /// Whether a solve takes another step. A `y`'s quotient, which refutes only between solves, does not end one: its steps still bring `y`, and so the clamp, nearer.
    fn steps(&self) -> bool {
        self.bracket.high > self.top
            && self.floor <= self.top
            && self.iterations < self.max_iterations
            && (self.due).is_none_or(|(at, high)| self.iterations < at || self.bracket.high <= high)
    }

    /// Keeps what a `y`'s bracket proves from below, whether or not the `y` is.
    fn refute(&mut self, bracket: Bracket) {
        self.floor = self.floor.max(bracket.low);
        self.quotient = self.quotient.max(bracket.quotient);
    }

    /// Takes a positive `y` whose top is lower.
    fn consider(&mut self, y: &[f64]) {
        let Ok(bracket) = Bracket::of(self.n, y, &mut self.work) else {
            return;
        };
        self.refute(bracket);
        if bracket.high < self.bracket.high {
            self.y.clear();
            self.y.extend_from_slice(y);
            self.bracket = bracket;
        }
        self.target.estimate(self.bracket.violation());
    }

    /// From a certificate on to `tolerance`, and whether every row then balances: the search's last solve, where [`SHORT`] and [`DUE`] say that is cheap. Short of it the `y` that certified stays: one between the two factors no better (#645).
    fn settle(&mut self, tolerance: f64) -> Result<bool, Halt<usize>> {
        let certified = self.iterations;
        if certified <= SHORT && self.bracket.high > 1.0 + tolerance {
            let (y, bracket) = (peaked(&self.y), self.bracket);
            let due = certified + DUE;
            self.top = 1.0 + tolerance;
            self.max_iterations = self.max_iterations.min(due + 2 * certified);
            self.due = Some((due, 1.0 + (bracket.high - 1.0) / 10.0));
            self.solve(1.0 + FIRST_SHIFT * tolerance, &y)?;
            if self.bracket.high > self.top {
                (self.y, self.bracket) = (y, bracket);
                self.target.estimate(self.bracket.violation());
            }
        }
        // No row short by more than `tolerance`, nor holding more than four of it: a real ground holds more somewhere, and a settled row of a singular block held 1.5 (#645).
        Ok(self.bracket.low >= 1.0 - 4.0 * tolerance && self.bracket.high <= 1.0 + tolerance)
    }

    /// CG on `(shift·I − N) y = y₀`, probed for a certificate. `Some(y)`, the magnitudes to start over from, once this system has no more to give: its residual is under [`UNSOLVED`] of `y₀`, or a direction refutes or has its curvature at rounding, `ρ` at the shift. `None` once [`steps`](Self::steps) ends it or a value leaves range.
    fn solve(&mut self, shift: f64, y0: &[f64]) -> Result<Option<Vec<f64>>, Halt<usize>> {
        if !self.steps() {
            return Ok(None);
        }
        let settled = y0.iter().copied().fold(f64::INFINITY, f64::min) * UNSOLVED;
        let (system, rhs) = self.n.shifted(shift, y0);
        let mut residual_norm_squared: f64 = rhs.iter().map(|x| x * x).sum();
        let mut solution: Vec<f64> = vec![0.0; rhs.len()];
        let (mut residual, mut direction) = (rhs.clone(), rhs);
        let before = self.iterations;
        while self.steps() {
            self.scope.check()?;
            self.iterations += 1;
            let image = &mut self.work[..direction.len()];
            let (direction_norm_squared, curvature) = system.apply(&direction, image);
            if !(direction_norm_squared.is_finite() && curvature.is_finite()) {
                return Ok(None);
            }
            self.floor = (self.floor).max(system.spectral_floor(direction_norm_squared, curvature));
            if self.floor > self.top
                || curvature.abs() <= 64.0 * f64::EPSILON * direction_norm_squared
            {
                let y = system.direction(magnitudes(&direction));
                self.consider(&y);
                return Ok(Some(y));
            }
            let step = residual_norm_squared / curvature;
            let mut next_residual_norm_squared = 0.0;
            for ((value, residual), (&direction, &image)) in
                (solution.iter_mut().zip(&mut residual)).zip(direction.iter().zip(&self.work[..]))
            {
                *value += step * direction;
                *residual -= step * image;
                next_residual_norm_squared += *residual * *residual;
            }
            if !next_residual_norm_squared.is_finite() {
                return Ok(None);
            }
            let beta = next_residual_norm_squared / residual_norm_squared;
            for (direction, &residual) in direction.iter_mut().zip(&residual) {
                *direction = residual + beta * *direction;
            }
            residual_norm_squared = next_residual_norm_squared;
            // A probe costs one more pass: past the cheap early exits, a stride of `k/8` sees a certificate that lasts within 12.5% more steps; one a later iterate loses may go unseen.
            let steps = self.iterations - before;
            let last = residual_norm_squared == 0.0 || self.iterations == self.max_iterations;
            if last || steps <= 8 || steps.is_multiple_of((steps / 8).max(4)) {
                let y = system.solution(magnitudes(&solution));
                self.consider(&y);
                if residual.iter().all(|r| r.abs() <= settled) {
                    return Ok(Some(y));
                }
            }
        }
        Ok(None)
    }
}

/// A positive `y` with `Ny ≤ (1 + tolerance) y`, so `ρ(N) ≤ 1 + tolerance`, and taken on to `settled` where that is cheap; or, where `N` refutes it or `max_iterations` end first, the iterate nearest one. `scaling` hears how far it is and is a safe point before each step; `Err` at the row whose ratio is not finite.
pub(super) fn certify<T: Real, I: Index>(
    n: &Normalized<'_, T, I>,
    tolerance: f64,
    settled: f64,
    max_iterations: usize,
    scaling: &Scope<'_, Build>,
) -> Result<(Vec<f64>, Scaling), Halt<usize>> {
    let mut search = Search::start(n, tolerance, max_iterations, scaling).map_err(Halt::Own)?;
    let mut shift = 1.0 + FIRST_SHIFT * tolerance;
    let (mut y0, mut reached) = (peaked(&search.y), f64::INFINITY);
    // With `ρ` past its shift a system is indefinite and ends without a certificate, its `y` by magnitude near the Perron vector: the next starts from it, while they bring `y` nearer.
    while let Some(y) = search.solve(shift, &y0)? {
        if search.outcome() != ScalingOutcome::Unsettled || search.bracket.high >= reached {
            break;
        }
        shift = 1.0 + NEXT_SHIFT * tolerance;
        (y0, reached) = (peaked(&y), search.bracket.high);
    }
    let outcome = search.outcome();
    // A tolerance no looser than `settled` asks for a direct solver, which a ground past rounding is not.
    let settles = outcome == ScalingOutcome::Certified && settled < tolerance;
    let ground = match settles && search.settle(settled)? {
        true => SETTLED_GROUND.min(tolerance),
        false => 0.0,
    };
    scaling.debug(|| BuildEvent::Scaled {
        outcome,
        iterations: search.iterations,
        violation: search.bracket.violation(),
    });
    let vector = Scaling::PerronVector {
        outcome,
        iterations: search.iterations,
        ground,
    };
    Ok((search.y, vector))
}

/// `y / max(y)`: a solve's right-hand side from a positive `y`.
fn peaked(y: &[f64]) -> Vec<f64> {
    let peak = y.iter().copied().fold(0.0f64, f64::max);
    y.iter().map(|&y| y / peak).collect()
}

fn magnitudes(x: &[f64]) -> Vec<f64> {
    x.iter().map(|x| x.abs()).collect()
}
