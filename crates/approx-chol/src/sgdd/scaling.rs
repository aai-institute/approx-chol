mod normalized;
mod perron;

use normalized::Normalized;
use perron::InverseIteration;

use crate::storage::OffDiagonal;
use crate::{narrow, widen, Index, Real, Threads};

/// Certification policy for a dominance scaling; a deficit past rounding left at hand-over is clamped and reported.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalingPolicy {
    #[cfg_attr(feature = "serde", serde(deserialize_with = "unit_interval"))]
    tolerance: f64,
    max_iterations: usize,
    #[cfg_attr(feature = "serde", serde(deserialize_with = "unit_interval"))]
    shift: f64,
}

fn admits(value: f64) -> bool {
    (0.0..1.0).contains(&value)
}

/// A policy's tolerance or shift, each in `[0, 1)`.
#[cfg(feature = "serde")]
fn unit_interval<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let value = <f64 as serde::Deserialize>::deserialize(deserializer)?;
    (admits(value).then_some(value)).ok_or_else(|| serde::de::Error::custom("outside [0, 1)"))
}

impl ScalingPolicy {
    /// `None` unless `0 ≤ tolerance < 1`.
    pub fn new(tolerance: f64, max_iterations: usize) -> Option<Self> {
        admits(tolerance).then_some(Self {
            tolerance,
            max_iterations,
            ..Self::default()
        })
    }

    /// Scales a block short of dominance until `(1 + shift)I − N` is dominant rather than until it settles whether `N`'s `ρ` reaches `1`: its diagonal is raised by `1 + shift`, every row's surplus grounds it, and its factor adds a near-null correction; it reports a certified [`Clamp`] of `shift`, floored at twice the iteration's rounding band. A row whose share of the shift sits within its own rounding, as a row of high degree may in `f32`, grounds on rounding, as an unshifted row does. A frustrated block, which never floats, is raised and grounded alike, without the correction; a Gram block certified by its null vector is not scaled, so not shifted. `0` keeps the settling iteration. `None` unless `0 ≤ shift < 1`.
    pub fn with_shift(self, shift: f64) -> Option<Self> {
        admits(shift).then_some(Self { shift, ..self })
    }

    /// The relative dominance violation a row may show and still count as dominant; never below rounding.
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The scaling iterations a block may spend before it is reported unsettled.
    pub fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// The shift a block short of dominance is scaled under, [`with_shift`](Self::with_shift); `0` settles it instead.
    pub fn shift(&self) -> f64 {
        self.shift
    }
}

impl Default for ScalingPolicy {
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            max_iterations: 2048,
            shift: 0.0,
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

/// A block's clamp and, on a shifted block it grounds, its factor's near-null correction `c`: boxed together, as most blocks have neither.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
pub(crate) struct Clamping {
    pub(crate) clamp: Clamp,
    /// Its solve adds `c (F·1)(F·1)ᵀ b`, as `Folded::shifted` computes `c`.
    pub(crate) near_null: Option<f64>,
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

/// What a component's scaling proved: whether a certificate of generalized diagonal dominance exists.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingOutcome {
    /// Proven dominant, by rows within the policy's tolerance, a null vector closing within `√ε`, or a Perron vector within the tolerance; the clamp removed that proof's rounding. Under a [shift](ScalingPolicy::with_shift), `(1 + shift)I − N` proven dominant, the shift the clamp.
    Certified,
    /// Proven not dominant past the tolerance.
    Refuted,
    /// Neither proven: the iteration stopped first.
    Unsettled,
}

impl ScalingPolicy {
    /// `Σ_j |a_ij| ≤ a_ii (1 + max(tolerance, RATIO_BAND ε))`: a rounded Laplacian stays bit for bit.
    pub(super) fn dominates<T: Real>(&self, d: T, abs_row_sum: T) -> bool {
        widen(abs_row_sum) <= widen(d) * (1.0 + self.slack(widen(T::epsilon())))
    }

    /// The tolerance, never below what `T`'s rounding of a dominant row leaves.
    fn slack(&self, epsilon: f64) -> f64 {
        self.tolerance.max(RATIO_BAND * epsilon)
    }
}

/// Scales `R = μ/√a_ii`, positive once [`positive`] admits them, making `R|A|R` weakly dominant (Daitch, Spielman, arXiv:0803.0988 §4), and what `μ` is.
pub(super) type Relaxation<T> = (Box<[T]>, ScaleVector);

/// The vector the scales are taken from, and so how far past rounding each row of `M` may sit.
#[derive(Clone, Copy, Debug)]
pub(super) enum ScaleVector {
    /// `R = I`: a row rounds by its `k_i` entries, never tighter than a settled residual.
    Identity,
    /// `|u|` of a certified null vector, accurate relative to each entry.
    NullVector,
    /// An inverse-iteration Perron vector settled to `band` relative to its peak: a row of `M_ii = μ_i²` sits within `band/μ_i`.
    // Spreads a ground as `1 − ρ` over every row, so a block within the band floats (#308).
    PerronVector {
        band: f64,
        /// How far the best `y` leaves `M` short of dominance.
        violation: f64,
        scaling: ScalingOutcome,
        /// Settled `y` proves the float decision; else a singular block may have been grounded.
        settled: bool,
    },
    /// A Perron iterate with `Ny ≤ (1 + shift/2) y`, `M`'s diagonal raised by `1 + shift`, its rows `band` as a [`PerronVector`](Self::PerronVector)'s: no float decision, every row's surplus a ground.
    Shifted { band: f64, shift: f64 },
}

impl ScaleVector {
    /// Each row's `excess_i / m_ii` past its band, `0` within it; `None` while every row is within the `RATIO_BAND ε` floor, which costs one pass; `degree(i) = k_i ≤ max_k` is read only for a row the bands at `0` and `max_k` leave open.
    pub(super) fn past_band(
        self,
        epsilon: f64,
        excess: impl Iterator<Item = f64> + Clone,
        diagonal: impl Iterator<Item = f64> + Clone,
        (max_k, degree): (usize, impl Fn(usize) -> usize),
    ) -> Option<impl Iterator<Item = f64>> {
        let ratios = (excess.zip(diagonal)).map(|(e, d)| (e / d, d));
        if (ratios.clone()).all(|(ratio, _)| ratio <= RATIO_BAND * epsilon) {
            return None;
        }
        Some(ratios.enumerate().map(move |(i, (ratio, d))| {
            let past = |k| ratio > self.row_band(k, d, epsilon);
            let past = past(0) && (past(max_k) || past(degree(i)));
            match past {
                true => ratio,
                false => 0.0,
            }
        }))
    }

    /// Row `i`'s band for its `k_i` entries and diagonal `m_ii`, in units where `T`'s rounding is `epsilon`.
    fn row_band(self, k: usize, m_ii: f64, epsilon: f64) -> f64 {
        let rounding = (k + 3) as f64 * epsilon;
        match self {
            Self::Identity => rounding.max(RATIO_BAND * epsilon),
            Self::NullVector => rounding + RATIO_BAND * epsilon,
            Self::PerronVector { band, .. } | Self::Shifted { band, .. } => {
                rounding + band / m_ii.sqrt()
            }
        }
    }

    /// The clamp of a component whose worst `deficit` is past its band, `None` at `0`; a shifted one's is its shift.
    pub(super) fn clamp(self, deficit: f64) -> Option<Clamp> {
        let (violation, scaling) = match self {
            Self::Identity | Self::NullVector => (0.0, ScalingOutcome::Certified),
            Self::Shifted { shift, .. } => {
                return Some(Clamp {
                    violation: shift,
                    scaling: ScalingOutcome::Certified,
                })
            }
            Self::PerronVector {
                violation, scaling, ..
            } => (violation, scaling),
        };
        (deficit > 0.0).then(|| Clamp {
            violation: violation.max(deficit),
            scaling,
        })
    }

    /// Whether the float decision rests on an unsettled Perron vector.
    pub(super) fn grounding_unproven(self) -> bool {
        matches!(self, Self::PerronVector { settled, .. } if !settled)
    }
}

/// `Err` at the first row whose scale is not a positive `T`.
fn positive<T: Real>(scales: Box<[T]>, vector: ScaleVector) -> Result<Relaxation<T>, usize> {
    (scales.iter())
        .position(|&f| !(f.is_finite() && f > T::zero()))
        .map_or(Ok((scales, vector)), Err)
}

/// `|u|` of a certified null vector: no iteration runs; `None` if a scale leaves `T`.
pub(super) fn null_scaling<T: Real>(
    u: impl Iterator<Item = f64> + Clone,
    diagonal: &[T],
) -> Option<Relaxation<T>> {
    let (low, high) =
        (u.clone().zip(diagonal)).fold((f64::INFINITY, 0.0f64), |(low, high), (x, &d)| {
            let mu = x.abs() * widen(d).sqrt();
            (low.min(mu), high.max(mu))
        });
    // Centred by a power of two, not peaked at 1: `μ²` spans `(high/low)²`, past `f32`'s range from `2^52` on.
    let peak = high * 2f64.powi(-((high / low).log2() / 2.0).floor() as i32);
    let scales: Box<[T]> = u.map(|x| narrow::<T>(x.abs() / peak)).collect();
    positive(scales, ScaleVector::NullVector).ok()
}

/// How far, in `ε`, a row ratio `Σ_j|a_ij|f_j / (a_ii f_i)` may sit from `1`: a settled residual and the dominance slack's floor.
pub(super) const RATIO_BAND: f64 = 16.0;

/// Scales from `N`'s Perron vector, iterated until `ρ < 1` is proven, pinned at `1`, or refuted past the tolerance; under a shift, until `ρ ≤ 1 + shift/2` is proven, on what is left of the budget otherwise.
pub(super) fn relax<T: Real, I: Index>(
    off_diagonal: &OffDiagonal<T, I>,
    diagonal: &[T],
    policy: &ScalingPolicy,
    threads: Threads,
) -> Result<Relaxation<T>, usize> {
    let n = Normalized::new(off_diagonal, diagonal, threads);
    // A ratio over `k` positive terms rounds by `(k + 3)ε`: no bracket closes tighter.
    let rows: Box<[f64]> = (off_diagonal.degrees().into_iter())
        .map(|k| (k + 3) as f64 * f64::EPSILON)
        .collect();
    let rounding = rows.iter().copied().fold(3.0 * f64::EPSILON, f64::max);
    let band = (RATIO_BAND * widen(T::epsilon())).max(rounding);
    let slack = policy.slack(widen(T::epsilon()));
    let mut iteration =
        InverseIteration::new(&n, slack, band, rows, rounding, policy.max_iterations)?;
    // The certificate leaves each row `shift/2`: at `2·band`, at least the iteration's rounding, so the raise does not vanish in it.
    // PROTOTYPE(#623): `PROBE_SHIFT=<f64>` replaces the policy's shift; `PROBE_SIZE_RULE=C` caps it at `C/n`, under a grid's `λ₂ ≈ 2.5/n`.
    let policy_shift = std::env::var("PROBE_SHIFT")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(policy.shift);
    let cap = std::env::var("PROBE_SIZE_RULE")
        .ok()
        .and_then(|c| c.parse::<f64>().ok())
        .map_or(f64::INFINITY, |c| c / n.n() as f64);
    let shift = (policy_shift > 0.0).then(|| policy_shift.min(cap).max(2.0 * band));
    if let Some(shift) = shift {
        if let Some(y) = iteration.shifted(shift) {
            return positive(n.scales(&y), ScaleVector::Shifted { band, shift });
        }
    }
    let (y, vector) = iteration.run();
    positive(n.scales(&y), vector)
}
