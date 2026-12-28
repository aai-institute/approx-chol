mod normalized;
mod perron;

use normalized::Normalized;

use super::decomposition::SymmetricBlock;
use inflight::Halt;

use crate::{narrow, widen, Held, Index, Real, Stage};

/// Certification policy for a dominance scaling: a block whose rows fall short of dominance is scaled until every row holds to `tolerance`, and the deficit left is clamped and reported.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalingPolicy {
    #[cfg_attr(feature = "serde", serde(deserialize_with = "tolerance"))]
    tolerance: f64,
    max_iterations: usize,
}

fn admits(tolerance: f64) -> bool {
    (0.0..1.0).contains(&tolerance)
}

#[cfg(feature = "serde")]
fn tolerance<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let tolerance = <f64 as serde::Deserialize>::deserialize(deserializer)?;
    (admits(tolerance).then_some(tolerance))
        .ok_or_else(|| serde::de::Error::custom("tolerance outside [0, 1)"))
}

impl ScalingPolicy {
    /// `None` unless `0 ≤ tolerance < 1`.
    pub fn new(tolerance: f64, max_iterations: usize) -> Option<Self> {
        admits(tolerance).then_some(Self {
            tolerance,
            max_iterations,
        })
    }

    /// The relative dominance violation a scaling may leave a row; never below rounding. A preconditioner needs no tighter one than the default; a direct solve does, as one with a near singular block can miss much of its right-hand side. Steps grow like `1/√tolerance`; where few reach it, the scaling goes on toward `1e-11` for at most twice as many and 16 more. A block whose rows are short by rounding, or by no more than `1e-9` and the tolerance, is clamped without a scaling, unless its input's columns have a null vector that clamps it less. A scaled block of at most 24 vertices built from columns, its eliminated side aside, is solved for whatever the tolerance, and nothing of it is clamped.
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The scaling iterations a block may spend; past them it is factored on the best scales found and reported [`Unsettled`](ScalingOutcome::Unsettled).
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }
}

/// `3e-5` in at most `256` steps, measured in #623: a tighter tolerance saves few PCG iterations for the steps it costs, up to a third on a grounded ring at `3e-6` and none on within's panels. A 9M grid takes 144 steps to it and a 4M ring 168, two 100×100 grids joined by one edge 184: cut at 128, their factor takes 61 PCG iterations for 35. Scaled grids whose weights spread over 2¹⁶ to 2²⁰ take up to 430 and mostly end unsettled: 512 would certify them, but it reduces a 1M one in 1.2 to 1.5 times as long for a factor that takes 36 to 39 PCG iterations for 38 to 42 (#646).
impl Default for ScalingPolicy {
    fn default() -> Self {
        Self {
            tolerance: 3e-5,
            max_iterations: 256,
        }
    }
}

#[cfg(feature = "serde")]
fn violation<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let violation = <f64 as serde::Deserialize>::deserialize(deserializer)?;
    (violation.is_finite() && violation > 0.0)
        .then_some(violation)
        .ok_or_else(|| serde::de::Error::custom("clamp violation not finite and positive"))
}

/// How the reduction clamped a component's rows past rounding to make it dominant.
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct Clamp {
    /// Largest relative dominance violation, clamped away: finite and positive.
    #[cfg_attr(feature = "serde", serde(deserialize_with = "violation"))]
    pub violation: f64,
    /// What the scaling proved about the violation.
    pub scaling: ScalingOutcome,
}

impl Held for Clamp {
    fn held(&self) -> usize {
        0
    }
}

/// What a component's scaling proved: whether a certificate of generalized diagonal dominance exists.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingOutcome {
    /// Proven dominant to the policy's tolerance, by its rows or a Perron vector, or by a null vector closing within `√ε`; the clamp removed what that proof leaves.
    Certified,
    /// Proven not dominant past the tolerance.
    Refuted,
    /// Neither proven: the iteration stopped first. The factor need not precondition worse for it: at the default budget, grids whose weights spread over many decades often end here and take about as many PCG iterations as certified. Long thin graphs with such weights, as a path, can take several times as many; a larger [`max_iterations`](ScalingPolicy::max_iterations) brings them down.
    Unsettled,
}

impl std::fmt::Display for ScalingOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Certified => "certified",
            Self::Refuted => "refuted",
            Self::Unsettled => "unsettled",
        })
    }
}

/// The vector a component's scales were taken from, and what its iteration took.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleVector {
    /// `R = I`: the component is dominant by its rows, so no scaling runs.
    Identity,
    /// `|u|` of a null vector of the magnitudes of the columns that couple, whatever ground others state; no iteration runs.
    NullVector,
    /// A Perron vector iterated until it certifies the policy's tolerance; from there a block of at most 24 vertices built from columns is solved for directly. The component is grounded, a singular one too, so its factor projects no null vector out; it floats only where no row is dominant.
    #[non_exhaustive]
    PerronVector {
        /// The CG steps it took, those past the tolerance included and `0` where the rows as given need none, each a product with the shifted `N`: what the policy's [`max_iterations`](ScalingPolicy::max_iterations) caps. The bracket probes between them are not counted.
        iterations: usize,
    },
}

impl ScalingPolicy {
    /// `Σ_j |a_ij| ≤ a_ii (1 + max(min(tolerance, ROW_SLACK), RATIO_BAND ε))`: a rounded Laplacian stays bit for bit.
    pub(super) fn dominates<T: Real>(&self, d: T, abs_row_sum: T) -> bool {
        let slack = (self.tolerance.min(ROW_SLACK)).max(RATIO_BAND * widen(T::epsilon()));
        widen(abs_row_sum) <= widen(d) * (1.0 + slack)
    }
}

/// How far short of dominance a row may fall and its block still go unscaled, whatever the tolerance, unless its columns have a null vector (#296): assembly rounding, as a hub's row sum leaves it. Past it the deficit is the block's own, and [`relax`] scales it.
const ROW_SLACK: f64 = 1e-9;

/// Scales `R = μ/√a_ii`, positive once [`positive`] admits them, making `R|A|R` weakly dominant (Daitch, Spielman, arXiv:0803.0988 §4), and what `μ` is.
pub(super) type Relaxation<T> = (Box<[T]>, Scaling);

/// The vector the scales are taken from, and so how far past rounding each row of `M` may sit.
#[derive(Clone, Copy, Debug)]
pub(super) enum Scaling {
    /// `R = I`: a row rounds by its `k_i` entries, never tighter than [`RATIO_BAND`].
    Identity,
    /// `|u|` of a null vector of the coupling columns' magnitudes, accurate relative to each entry.
    NullVector,
    /// A positive `y`, `outcome` what it proves of `ρ(N) ≤ 1 + tolerance`.
    PerronVector {
        outcome: ScalingOutcome,
        iterations: usize,
        /// What each row of a block that is singular to rounding is grounded by, of its diagonal; `0` where the search did not settle.
        ground: f64,
    },
}

impl Scaling {
    /// Each row's `excess_i / m_ii` past its band, `0` within it; `None` while every row is within the `RATIO_BAND ε` floor, which costs one pass; `degree(i) = k_i ≤ max_k` is read only for a row the bands at `0` and `max_k` leave open.
    pub(super) fn past_band(
        self,
        epsilon: f64,
        excess: impl Iterator<Item = f64> + Clone,
        diagonal: impl Iterator<Item = f64> + Clone,
        (max_k, degree): (usize, impl Fn(usize) -> usize),
    ) -> Option<impl Iterator<Item = f64>> {
        let ratios = (excess.zip(diagonal)).map(|(e, d)| e / d);
        if (ratios.clone()).all(|ratio| ratio <= RATIO_BAND * epsilon) {
            return None;
        }
        Some(ratios.enumerate().map(move |(i, ratio)| {
            let past = |k| ratio > self.row_band(k, epsilon);
            let past = past(0) && (past(max_k) || past(degree(i)));
            match past {
                true => ratio,
                false => 0.0,
            }
        }))
    }

    /// A row's band for its `k` entries, in units where `T`'s rounding is `epsilon`.
    fn row_band(self, k: usize, epsilon: f64) -> f64 {
        let rounding = (k + 3) as f64 * epsilon;
        match self {
            Self::Identity => rounding.max(RATIO_BAND * epsilon),
            Self::NullVector | Self::PerronVector { .. } => rounding + RATIO_BAND * epsilon,
        }
    }

    /// What it proves of the component's dominance: rows and a null vector have it by construction.
    pub(super) fn outcome(self) -> ScalingOutcome {
        match self {
            Self::Identity | Self::NullVector => ScalingOutcome::Certified,
            Self::PerronVector { outcome, .. } => outcome,
        }
    }
}

/// What the reduction reports of a component: the vector its scales came from, and its clamp. Its block keeps it until factoring; the factor keeps the clamp and whether it is unsettled, the fields its persisted format has.
#[derive(Clone, Debug)]
pub(crate) struct Report {
    vector: ScaleVector,
    /// Boxed, as most components have none.
    clamp: Option<Box<Clamp>>,
}

impl Report {
    /// `scaling`'s report, clamped where its worst `deficit` is past its band.
    pub(super) fn new(scaling: Scaling, deficit: f64) -> Self {
        let vector = match scaling {
            Scaling::Identity => ScaleVector::Identity,
            Scaling::NullVector => ScaleVector::NullVector,
            Scaling::PerronVector { iterations, .. } => ScaleVector::PerronVector { iterations },
        };
        let clamp = (deficit > 0.0).then(|| {
            Box::new(Clamp {
                violation: deficit,
                scaling: scaling.outcome(),
            })
        });
        Self { vector, clamp }
    }

    pub(crate) fn vector(&self) -> ScaleVector {
        self.vector
    }

    /// Whether its clamp is unsettled: the scaling stopped before it proved the tolerance either way.
    pub(crate) fn unsettled(&self) -> bool {
        (self.clamp()).is_some_and(|c| c.scaling == ScalingOutcome::Unsettled)
    }

    pub(crate) fn clamp(&self) -> Option<&Clamp> {
        self.clamp.as_deref()
    }

    pub(crate) fn into_clamp(self) -> Option<Box<Clamp>> {
        self.clamp
    }
}

/// `Err` at the first row whose scale is not a positive `T`.
fn positive<T: Real>(scales: Box<[T]>, vector: Scaling) -> Result<Relaxation<T>, usize> {
    (scales.iter())
        .position(|&f| !(f.is_finite() && f > T::zero()))
        .map_or(Ok((scales, vector)), Err)
}

/// `|u|` of a null vector of the coupling columns' magnitudes: no iteration runs; `None` if a scale leaves `T`.
pub(super) fn null_scaling<T: Real>(
    u: impl Iterator<Item = f64>,
    diagonal: &[T],
) -> Option<Relaxation<T>> {
    let mut scales: Vec<f64> = u.map(f64::abs).collect();
    centre(&mut scales, diagonal);
    let scales = scales.into_iter().map(narrow).collect();
    positive(scales, Scaling::NullVector).ok()
}

/// Scales `u > 0` so that `μ = u √d`, `M`'s diagonal, is centred by a power of two, not peaked at 1: `μ²` spans `(high/low)²`, past `f32`'s range from `2^52` on.
pub(super) fn centre<T: Real>(u: &mut [f64], diagonal: &[T]) {
    let (low, high) =
        (u.iter().zip(diagonal)).fold((f64::INFINITY, 0.0f64), |(low, high), (x, &d)| {
            let mu = x * widen(d).sqrt();
            (low.min(mu), high.max(mu))
        });
    let peak = high * 2f64.powi(-((high / low).log2() / 2.0).floor() as i32);
    u.iter_mut().for_each(|x| *x /= peak);
}

/// How far, in `ε`, a row ratio `Σ_j|a_ij|f_j / (a_ii f_i)` may sit from `1`: rounding's, and the dominance slack's floor.
pub(super) const RATIO_BAND: f64 = 16.0;

/// The tolerance a scaling goes on to where that is cheap. Where rows miss balance by far more than their block's ground is of its trace, the factor answers with a null vector up to 1e5 times the rest at `3e-5`, and its rounding in a CG's next product, most of all in a hub's row, stalls it (#645). At `1e-9` a CG still stalled.
const SETTLED: f64 = 1e-11;

/// Scales from a positive `y` that [`perron::certify`] takes to the policy's tolerance.
pub(super) fn relax<T: Real, I: Index>(
    a: &SymmetricBlock<'_, T, I>,
    policy: &ScalingPolicy,
    stage: Stage<'_>,
) -> Result<Relaxation<T>, Halt<usize>> {
    let (off_diagonal, diagonal) = (&a.entries.off_diagonal, &a.entries.rows.diagonal);
    let n = Normalized::new(off_diagonal, diagonal, stage.threads());
    // A ratio over `k` positive terms rounds by `(k + 3)ε`: no bracket closes tighter, and `ρ` itself may sit a band past `1`, which the first shift must cover.
    let least = |k: usize| {
        let band = (RATIO_BAND * widen(T::epsilon())).max((k + 3) as f64 * f64::EPSILON);
        band / perron::FIRST_SHIFT
    };
    // The entries are counted, one pass, only where a count may matter.
    let most = least(n.n());
    let least = match most == least(0) || most <= policy.tolerance.min(SETTLED) {
        true => most,
        false => least(off_diagonal.degrees().into_iter().max().unwrap_or(0)),
    };
    let tolerance = policy.tolerance.max(least);
    let settled = SETTLED.clamp(least, tolerance);
    // A scope of its own in the stage's: the one part of a reduction whose length the input's size does not fix.
    let scaling = crate::Build::Scaling {
        first: a.vertices[0].index(),
        vertices: a.vertices.len(),
    };
    let (y, vector) = (stage.scope()).within(scaling, |scaling| {
        perron::certify(&n, tolerance, settled, policy.max_iterations, scaling)
    })?;
    positive(n.scales(&y), vector).map_err(Halt::Own)
}
