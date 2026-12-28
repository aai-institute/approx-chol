//! Each block reduced on its own; folded Grams share one column pass.

mod gram;
mod graph;
mod relief;

use std::cell::OnceCell;

use num_traits::PrimInt;

use super::block::{Balance, BlockComplement, Congruent, Grounding, IrreducibleBlock};
use super::congruence::Congruence;
use super::decomposition::{of_csr, Counted, Onto, Partitioned, RowSums, SymmetricBlock};
use super::forest::{Forest, Potential};
use super::scaling::{self, Scaling, ScalingOutcome, ScalingPolicy, RATIO_BAND};
use super::{Reduced, ReducedComplement};
use inflight::Halt;

use crate::diagonal_in_range;
use crate::input::{BipartiteFactorWidth2, Canonical, FactorWidth2, Input, Lowered, Side};
use crate::storage::OffDiagonal;
use crate::{argmax, in_range, narrow, widen, BuildError, Index, Real, Stage};

impl<T: Real, I: Index> Reduced<T, I> {
    /// The view's irreducible blocks, each reduced; `policy` scales those not already dominant.
    pub(crate) fn reduce<J: PrimInt + Sync>(
        input: Input<'_, T, J>,
        policy: ScalingPolicy,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        match input.0 {
            Lowered::Csr(rows) => (stage.scope())
                .within(crate::Build::Assemble, |_| {
                    Ok::<_, BuildError>(of_csr(Canonical::of(rows)))
                })?
                .reduce(&policy, stage),
            Lowered::FactorWidth2(v) => Self::from_gram(v, Onto::Smaller, &policy, stage),
        }
    }

    /// An incidence `V` is dominant by shape; values are scaled under `policy`.
    fn from_gram<J: PrimInt + Sync>(
        v: FactorWidth2<'_, T, J>,
        onto: Onto,
        policy: &ScalingPolicy,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        match v.is_incidence() {
            true => Self::from_incidence(v, onto, stage),
            false => Self::from_values(v, onto, policy, stage),
        }
    }
}

impl<T: Real, I: Index> ReducedComplement<T, I> {
    /// As [`Reduced::reduce`], each block's side opposite `kept` eliminated first.
    pub(crate) fn reduce_onto<J: PrimInt + Sync>(
        input: BipartiteFactorWidth2<'_, T, J>,
        kept: Side,
        policy: ScalingPolicy,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        let threads = stage.threads();
        let range = input.vertices(kept);
        let onto = Onto::Given(kept);
        let whole: Reduced<T, I> = Reduced::from_gram(input.lower(), onto, &policy, stage)?;
        let mut complement = whole.map(threads, |vertices, block| {
            BlockComplement::new(block, vertices[0].index())
        });
        complement.retain_isolated(|v| range.contains(&v.index()));
        complement.numbering = range;
        Ok(complement)
    }
}

impl<T: Real, J: PrimInt + Sync, I: Index> Partitioned<Counted<'_, T, J>, I> {
    /// Scales and signs each block's `A_c`, closing its surplus from the same rows.
    fn reduce(self, policy: &ScalingPolicy, stage: Stage<'_>) -> Result<Reduced<T, I>, BuildError> {
        self.reduced(stage, |vertices, entries, stage| {
            let a = SymmetricBlock { vertices, entries };
            let relax = |a: &SymmetricBlock<'_, T, I>, _| scaling::relax(a, policy, stage);
            let folded = a.reduce(policy, relax)?;
            let energy = folded.energy();
            match (folded.vector, folded.balance) {
                (Scaling::PerronVector { .. }, _) => {
                    folded.on_perron_vector(energy, None::<&RowSurplus>)
                }
                (_, Balance::Balanced) => folded.settle(energy, &RowSurplus),
                (_, Balance::Frustrated) => folded.frustrated(&RowSurplus),
            }
        })
    }
}

impl<'p, T: Real, I: Index> SymmetricBlock<'p, T, I> {
    /// `M = F A_c F` with `F = S R`, formed once with its rows, which decide the clamp; `relax` runs only past the row test, and a frustrated `A_c` takes `S = I`.
    fn reduce(
        self,
        policy: &ScalingPolicy,
        relax: impl FnOnce(&Self, Balance) -> Result<scaling::Relaxation<T>, Halt<usize>>,
    ) -> Result<Folded<'p, T, I>, BuildError> {
        let at = |i| out_of_range(self.vertices, i);
        let RowSums { diagonal, abs } = &self.entries.rows;
        if let Some(i) = abs.iter().position(|&s| !diagonal_in_range(s)) {
            return Err(at(i));
        }
        let folding = folding_signs(&self.entries.off_diagonal);
        let balance = match folding {
            Some(_) => Balance::Balanced,
            None => Balance::Frustrated,
        };
        let relaxation = match diagonal
            .iter()
            .zip(abs)
            .all(|(&d, &s)| policy.dominates(d, s))
        {
            true => None,
            false => Some(relax(&self, balance).map_err(|halt| match halt {
                Halt::Interruption(reason) => reason.into(),
                Halt::Own(i) => at(i),
            })?),
        };
        let signs = folding.unwrap_or(Congruence::Identity);
        let (m, rows, vector) = match relaxation {
            // Signs keep every magnitude, so `A_c`'s rows are `M`'s.
            None => {
                let m = Congruent::signed(self.vertices, self.entries.off_diagonal, signs);
                (m, self.entries.rows, Scaling::Identity)
            }
            Some((scales, vector)) => {
                let (m, abs) =
                    Congruent::scaled(self.vertices, self.entries.off_diagonal, signs, &scales)
                        .map_err(at)?;
                let diagonal = self.entries.rows.scaled_diagonal(&scales);
                (m, RowSums { diagonal, abs }, vector)
            }
        };
        Ok(Folded::new(m, balance, rows, vector))
    }
}

/// `M`, folded unless frustrated, with its rows and the bands they sit in, its surplus still to be decided.
struct Folded<'p, T, I> {
    m: Congruent<'p, T, I>,
    balance: Balance,
    rows: RowSums<T>,
    vector: Scaling,
    /// The worst `(Σ_j|m_ij| − m_ii)/m_ii` clamped past its row's band.
    clamped: f64,
    /// Each row's entry count, counted once a band first needs it.
    degrees: OnceCell<Vec<usize>>,
}

/// `M`'s surplus `M1` in two parts: the ground each row's columns state, known but for its last digits, and the rest, what coupling leaves in the row, of which rounding or the scaling may be all. A CSR `A` has no columns, so all of its surplus is rest. Each is given as `ε s`, so that neither overflows where their sum does not.
trait Surplus<T: Real, I: Index> {
    /// Row `i`'s ground stated by columns.
    fn stated(&self, _: &Folded<'_, T, I>, _: usize) -> f64 {
        0.0
    }
    /// Each row's `(M1)_i` less its stated ground.
    fn rest<'a>(&'a self, folded: &'a Folded<'_, T, I>) -> impl Iterator<Item = f64> + Clone + 'a;
    /// Whether every cycle of the block on `vertices` closes within `√ε`, signs too, asked last, as it may run a pass over `V`; not by default.
    fn certifies(&self, _: &[I]) -> bool {
        false
    }
}

/// `ε·1ᵀM1`, in the two parts of its [`Surplus`], and `ε·tr M`, so that none can overflow.
#[derive(Clone, Copy, Default)]
struct Energy {
    stated: f64,
    rest: f64,
    trace: f64,
}

impl Energy {
    /// Whether `1ᵀM1` is within the singular band of `tr M`.
    fn in_band<T: Real>(self) -> bool {
        within_band::<T>(self.stated + self.rest, self.trace)
    }
}

/// Read from `M`'s rows: `d_i − Σ_j |m_ij|`.
struct RowSurplus;

impl<T: Real, I: Index> Surplus<T, I> for RowSurplus {
    fn rest<'a>(&'a self, folded: &'a Folded<'_, T, I>) -> impl Iterator<Item = f64> + Clone + 'a {
        (folded.rows.deficits()).map(|deficit| -widen(T::epsilon()) * deficit)
    }
}

impl<'p, T: Real, I: Index> Folded<'p, T, I> {
    fn new(m: Congruent<'p, T, I>, balance: Balance, rows: RowSums<T>, vector: Scaling) -> Self {
        let mut folded = Self {
            m,
            balance,
            rows,
            vector,
            clamped: 0.0,
            degrees: OnceCell::new(),
        };
        folded.clamped =
            (folded.past_band(folded.rows.deficits())).map_or(0.0, |past| past.fold(0.0, f64::max));
        folded
    }

    /// `M` scaled on where that clamps it less and in range, else as it is.
    fn nearer(self, (scales, vector): scaling::Relaxation<T>) -> Self {
        let scaled = self.m.rescaled(&scales).map(|(m, abs)| {
            let diagonal = self.rows.scaled_diagonal(&scales);
            Self::new(m, self.balance, RowSums { diagonal, abs }, vector)
        });
        match scaled {
            Some(scaled) if scaled.clamped < self.clamped => scaled,
            _ => self,
        }
    }

    /// Each row's `excess_i / m_ii` past its band, as [`Scaling::past_band`] reads `M`'s rows.
    fn past_band<'a>(
        &'a self,
        excess: impl Iterator<Item = f64> + Clone + 'a,
    ) -> Option<impl Iterator<Item = f64> + 'a> {
        let diagonal = self.rows.diagonal.iter().map(|&d| widen(d));
        // A residue's terms: at most `n − 1` entries a row, each row's count read on demand.
        let max_k = diagonal.len().saturating_sub(1);
        let degree = |i| self.degrees.get_or_init(|| self.m.off_diagonal().degrees())[i];
        (self.vector).past_band(widen(T::epsilon()), excess, diagonal, (max_k, degree))
    }

    /// The worst clamped deficit past `u`'s own rounding, `u = u*(1 + ρ)` with `ρ` by vertex: exact `u` balances each row, and `ρ` shifts row `i`'s `Σ_j|m_ij| − m_ii` by `Σ_j |m_ij| (ρ_j − ρ_i)` to first order, `NaN` where it is unknown. Only a positive shift is taken out, so a row is reported only if past its band both with and without it; a negative shift leaves the row on its flat deficit, and an unknown one leaves it as it was.
    fn clamped_past_rounding(&self, rho: &[f64]) -> f64 {
        let rho: Vec<f64> = (self.m.vertices().iter()).map(|v| rho[v.index()]).collect();
        let mut shifts = vec![0.0; rho.len()];
        self.m.off_diagonal().abs_times(&rho, &mut shifts);
        for ((shift, &r), &s) in shifts.iter_mut().zip(&rho).zip(&self.rows.abs) {
            *shift -= r * widen(s);
        }
        // `max` also takes a `NaN` shift as `0`.
        let shifted = (self.rows.deficits().zip(&shifts)).map(|(e, &r)| e - r.max(0.0));
        let flat = (self.rows.deficits().zip(&self.rows.diagonal)).map(|(e, &d)| e / widen(d));
        self.past_band(shifted).map_or(0.0, |past| {
            (past.zip(flat).filter(|&(past, _)| past > 0.0))
                .fold(0.0, |worst, (_, flat)| worst.max(flat))
        })
    }

    /// The rows whose stated ground is past the band of no entry, whatever scales the block, as it sums without cancellation; `None` when none is.
    fn stated<S: Surplus<T, I>>(&self, surplus: &S) -> Option<Box<[bool]>> {
        let n = self.rows.diagonal.len();
        let stated = (0..n).map(|i| surplus.stated(self, i) / widen(T::epsilon()));
        let diagonal = self.rows.diagonal.iter().map(|&d| widen(d));
        let past =
            Scaling::Identity.past_band(widen(T::epsilon()), stated, diagonal, (0, |_| 0))?;
        rows_where(n, past.map(|ratio| ratio > 0.0))
    }

    /// The float-or-ground rule of an unscaled block. `M` floats in the singular band with no stated ground past its band, and no row's surplus past its own or on a certificate. Grounded, a clamped block past the singular band is [`relieved`](Self::relieved), as a light row's deficit is no share of a heavy row's ground (#627); any other keeps what is [`judged`](Self::judged) real, or its whole surplus when none is, as a balanced block needs a ground.
    fn settle<S: Surplus<T, I>>(
        mut self,
        energy: Energy,
        surplus: &S,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let stated = self.stated(surplus);
        let in_band = stated.is_none() && energy.in_band::<T>();
        let past = self.ground_rows(self.whole(surplus));
        if in_band && (past.is_none() || surplus.certifies(self.m.vertices())) {
            let floating = Grounding::ungrounded();
            return Ok((self.m).block(Balance::Balanced, floating, self.vector, self.clamped));
        }
        // Past its last band: the grounds below allocate as main's did once each band freed its count.
        self.degrees.take();
        // `y = 1` is `M`'s positive vector: what the clamps add comes out of the surplus as energy, unless that takes a ground out of range.
        let relieved = match self.clamped > 0.0 && !in_band {
            true => (self.relieved(surplus, energy.stated + energy.rest, |_| true)).ok(),
            false => None,
        };
        // Columns sum the rest of a row that states a ground, so it is no rounding of that row's entries.
        let real = |i: usize| [&stated, &past].into_iter().flatten().any(|real| real[i]);
        let grounding = match (
            relieved,
            rows_where(
                self.rows.diagonal.len(),
                (0..self.rows.diagonal.len()).map(real),
            ),
        ) {
            (Some(relieved), _) if relieved.is_grounded() => relieved,
            (_, Some(real)) => self.judged(surplus, stated.as_deref(), Some(&real))?,
            (_, None) => Grounding::ungrounded(),
        };
        let grounding = match grounding.is_grounded() {
            true => grounding,
            false => self.undecided(surplus)?,
        };
        Ok((self.m).block(Balance::Balanced, grounding, self.vector, self.clamped))
    }

    /// The whole surplus of a balanced block that no row grounds by itself.
    fn undecided<S: Surplus<T, I>>(&self, surplus: &S) -> Result<Grounding<T>, BuildError> {
        let mut whole: Vec<f64> = self.whole(surplus).collect();
        // An uncompensated `f64` row sum can round up to `d_i` from degree 67 (#269).
        if whole.iter().all(|&s| s <= 0.0) {
            let sums = self.m.off_diagonal().compensated_abs_row_sums();
            whole = (self.rows.diagonal.iter().zip(sums))
                .map(|(&d, s)| widen(T::epsilon()) * (widen(d) - s))
                .collect();
        }
        match self.grounding(&RowSurplus, &whole, |_| false)? {
            grounding if grounding.is_grounded() => Ok(grounding),
            _ => Err(out_of_range(self.m.vertices(), argmax(&whole, |s| s))),
        }
    }

    /// The whole surplus, stated or rest, brought down to a sum of `least`: a coupling column's deficit is its row's, and what the row states goes towards it.
    fn relieved<S: Surplus<T, I>>(
        &self,
        surplus: &S,
        least: f64,
        real: impl Fn(usize) -> bool,
    ) -> Result<Grounding<T>, BuildError> {
        let whole: Vec<f64> = self.whole(surplus).collect();
        let m = self.m.off_diagonal();
        let grounds = relief::relieved(&whole, &self.rows.abs, m, least);
        self.grounding(&RowSurplus, &grounds, real)
    }

    /// Each row's `(M1)_i`.
    fn whole<'a, S: Surplus<T, I>>(
        &'a self,
        surplus: &'a S,
    ) -> impl Iterator<Item = f64> + Clone + 'a {
        (surplus.rest(self).enumerate()).map(|(i, rest)| surplus.stated(self, i) + rest)
    }

    /// Each row's stated ground, and its rest unless that is rounding: a surplus on a row not `past` its band, or a deficit within that of no entry. A scaled block's rest is the scaling's residue, which hides the grounds: none of it counts.
    fn judged<S: Surplus<T, I>>(
        &self,
        surplus: &S,
        stated: Option<&[bool]>,
        past: Option<&[bool]>,
    ) -> Result<Grounding<T>, BuildError> {
        let band = RATIO_BAND * widen(T::epsilon()) * widen(T::epsilon());
        let unscaled = matches!(self.vector, Scaling::Identity);
        let past = |i: usize| past.is_some_and(|past| past[i]);
        let rest: Vec<f64> = (surplus.rest(self).zip(&self.rows.diagonal).enumerate())
            .map(
                |(i, (rest, &d))| match unscaled && (past(i) || rest < -band * widen(d)) {
                    true => rest,
                    false => 0.0,
                },
            )
            .collect();
        let real = |i: usize| past(i) || stated.is_some_and(|stated| stated[i]);
        self.grounding(surplus, &rest, real)
    }

    /// Each row's stated ground and its judged `rest`, none below zero. Below the range floor a `real` one is an error, any other dropped; dropping all is an error at the first.
    fn grounding<S: Surplus<T, I>>(
        &self,
        surplus: &S,
        rest: &[f64],
        real: impl Fn(usize) -> bool,
    ) -> Result<Grounding<T>, BuildError> {
        let ground = |(i, rest): (usize, &f64)| {
            ((surplus.stated(self, i) + rest) / widen(T::epsilon())).max(0.0)
        };
        let mut grounds: Vec<T> = Vec::with_capacity(rest.len());
        for (i, ground) in rest.iter().enumerate().map(ground).enumerate() {
            grounds.push(narrow(ground));
            if ground > 0.0 && real(i) && !in_range(grounds[i]) {
                return Err(out_of_range(self.m.vertices(), i));
            }
        }
        (Grounding::of(grounds).kept(None)).map_err(|i| out_of_range(self.m.vertices(), i))
    }

    /// Whether what its clamps add comes out of its surplus on a Perron vector: a refuted `M` has no such energy to keep, and a frustrated one's is not its rows'.
    fn relieves(&self) -> bool {
        self.balance == Balance::Balanced && self.vector.outcome() != ScalingOutcome::Refuted
    }

    /// `M` on a Perron vector, whose rows miss balance by up to the policy's tolerance either way. Its deficits clamp, which adds their energy along `1`: where it [`relieves`](Self::relieves), [`relieved`](relief::relieved) takes it out of the surplus down to `1ᵀM1`, so the factored matrix keeps that, a ground's or none, without `y` settling which; else it keeps its whole surplus.
    ///
    /// Columns sum `1ᵀM1` as squares, so with a stated ground, or past the singular band, it counts however small. `M`'s rows give it only to rounding, so theirs is held to [`GROUND_FLOOR`], and settled in the singular band, where a ground may be rounding's or real and `M`'s entries do not say, every row takes the scaling's `ground` instead, which does not stall PCG on a singular `M` (#645) and costs it a few steps on another, whose range a floating factor would lose. `M` floats only where no row has a surplus: clamped, it is a Laplacian.
    fn on_perron_vector<S: Surplus<T, I>>(
        self,
        energy: Energy,
        columns: Option<&S>,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let in_band = energy.in_band::<T>();
        let ones = energy.stated + energy.rest;
        let grounding = match columns {
            Some(columns) if !in_band || self.stated(columns).is_some() => {
                self.relieved(columns, ones, |_| false)?
            }
            _ => {
                // Without a step the rows are `A`'s own, and none with a surplus is no ground; a step may have rounded one away.
                let settled = match self.vector {
                    Scaling::PerronVector {
                        ground, iterations, ..
                    } if iterations > 0 || RowSurplus.rest(&self).any(|s| s > 0.0) => ground,
                    _ => 0.0,
                };
                if !self.relieves() {
                    let rest: Vec<f64> = RowSurplus.rest(&self).collect();
                    self.grounding(&RowSurplus, &rest, |_| false)?
                } else if settled > 0.0 && in_band {
                    let ground = |&d: &T| settled * widen(T::epsilon()) * widen(d);
                    let rest: Vec<f64> = self.rows.diagonal.iter().map(ground).collect();
                    self.grounding(&RowSurplus, &rest, |_| false)?
                } else {
                    let least = ones.max(ground_floor::<T>() * energy.trace);
                    self.relieved(&RowSurplus, least, |_| false)?
                }
            }
        };
        Ok((self.m).block(self.balance, grounding, self.vector, self.clamped))
    }

    /// Whether every row's residue is past its band: a frustrated block's grounds then, whatever columns state.
    fn past_every_band(&self) -> bool {
        let clamp = self.rows.diagonal.iter().map(|&d| self.clamped * widen(d));
        let excess = (self.rows.deficits().zip(clamp)).map(|(deficit, c)| -deficit - c);
        (self.past_band(excess)).is_some_and(|mut past| past.all(|ratio| ratio > 0.0))
    }

    /// A frustrated `M`, definite without a ground, keeping what is [`judged`](Self::judged) real and none of its rounding, on a row of many entries too (#637).
    fn frustrated<S: Surplus<T, I>>(
        mut self,
        surplus: &S,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let past = self.ground_rows(self.whole(surplus));
        self.degrees.take();
        let stated = self.stated(surplus);
        let grounding = self.judged(surplus, stated.as_deref(), past.as_deref())?;
        Ok((self.m).block(Balance::Frustrated, grounding, self.vector, self.clamped))
    }

    /// From `M`'s rows, `1ᵀM1 = tr M − Σ|offdiag(M)|`, all of it rest.
    fn energy(&self) -> Energy {
        let epsilon = widen(T::epsilon());
        let diagonal = crate::Sum2::of(&self.rows.diagonal, |_, d| epsilon * widen(d));
        let trace = diagonal.total();
        // `tr M` rounded on its own drops a surplus below its ulp, which the Gram path keeps.
        let rest = (self.m.off_diagonal())
            .scaled_abs_into(diagonal, -epsilon)
            .total();
        let stated = 0.0;
        Energy {
            stated,
            rest,
            trace,
        }
    }

    /// The rows whose `surplus`, as `ε s`, is a ground: outweighing its coupling, or past its band less the clamp beside it, whose twin it may be; `None` when every one is rounding.
    #[inline(always)]
    fn ground_rows(&self, surplus: impl Iterator<Item = f64> + Clone) -> Option<Box<[bool]>> {
        let n = self.rows.diagonal.len();
        let surplus = surplus.map(|s| s / widen(T::epsilon()));
        let held = (surplus.clone().zip(&self.rows.abs)).map(|(s, &abs)| s > widen(abs));
        let excess = (surplus.zip(&self.rows.diagonal)).map(|(s, &d)| s - self.clamped * widen(d));
        match self.past_band(excess) {
            // A floating block's rows: one scan, as the mask is built only once a row holds.
            None if !held.clone().any(|held| held) => None,
            None => rows_where(n, held),
            Some(past) => rows_where(n, held.zip(past).map(|(held, ratio)| held || ratio > 0.0)),
        }
    }
}

/// The `n` rows where `holds` does, `None` when none: the mask is built only then.
pub(super) fn rows_where(n: usize, holds: impl Iterator<Item = bool>) -> Option<Box<[bool]>> {
    let mut rows: Option<Box<[bool]>> = None;
    for (i, _) in holds.enumerate().filter(|&(_, holds)| holds) {
        rows.get_or_insert_with(|| vec![false; n].into())[i] = true;
    }
    rows
}

/// Local row `i` of the block on `vertices` computed a value out of range.
fn out_of_range<I: Index>(vertices: &[I], i: usize) -> BuildError {
    BuildError::OutOfRange {
        vertex: vertices[i].index(),
    }
}

impl<T: Real> RowSums<T> {
    /// Each `f_i a_ii f_i`.
    fn scaled_diagonal(&self, f: &[T]) -> Vec<T> {
        (self.diagonal.iter().zip(f))
            .map(|(&a, &f)| f * a * f)
            .collect()
    }

    /// Each row's `Σ_j |m_ij| − m_ii`.
    fn deficits(&self) -> impl Iterator<Item = f64> + Clone + '_ {
        (self.diagonal.iter().zip(&self.abs)).map(|(&d, &s)| widen(s) - widen(d))
    }
}

/// The least `1ᵀM̃1`, relative to `tr M`, the relief leaves a block on a Perron vector whose surplus has it, where only `M`'s rows tell `1ᵀM1`, or `T`'s `ε` where that is more: under it rounding in a solve outweighs the ground. In `f64` PCG stalled at `64ε` and at no power of two measured from `512ε` to `32768ε`, this `4096ε`; in `f32` it stalled at `0`, not at `ε/4`, and from `4ε` on the floor held grounds the clamps' energy should have left (#623).
const GROUND_FLOOR: f64 = f64::EPSILON * 4096.0;

/// [`GROUND_FLOOR`] for `T`. A Gram's block under it, or in the singular band, asks `V` for its `1ᵀM1`, by a pass over the columns that others are spared (#709).
fn ground_floor<T: Real>() -> f64 {
    GROUND_FLOOR.max(widen(T::epsilon()))
}

/// `1ᵀM1 ≤ SINGULAR_BAND ε tr M` bounds `M`'s least eigenvalue relative to its diagonal (Rayleigh).
const SINGULAR_BAND: f64 = 5.0;

/// Whether `ones = 1ᵀM1` is within the band of `trace = tr M`: needed, not enough, for `M` to float.
pub(crate) fn within_band<T: Real>(ones: f64, trace: f64) -> bool {
    ones <= SINGULAR_BAND * widen(T::epsilon()) * trace
}

/// A sign parity: whether two signs differ, its own reverse.
impl Potential for bool {
    const ROOT: Self = false;
    type Link = Self;
    fn then(self, up: Self) -> Self {
        self ^ up
    }
    fn reversed(link: Self) -> Self {
        link
    }
}

/// The signs `S` folding `A_c` into a Z-matrix, `I` when it already is one; `None` when frustrated.
fn folding_signs<T: Real, I: Index>(off_diagonal: &OffDiagonal<T, I>) -> Option<Congruence<T>> {
    if off_diagonal.nonpositive() {
        return Some(Congruence::Identity);
    }
    if let OffDiagonal::Bipartite(cross) = off_diagonal {
        if cross.positive() {
            return Some(Congruence::NegateFrom(cross.n_rows()));
        }
    }
    let mut forest = Forest::<I, bool>::new(off_diagonal.n());
    for (i, row) in off_diagonal.upper_rows() {
        for (j, &a) in row {
            // A positive entry folds only across opposite signs.
            let differ = a > T::zero();
            let ((ri, pi), (rj, pj)) = (forest.find(i), forest.find(j));
            if ri != rj {
                forest.link(ri, rj, pi ^ pj ^ differ);
            } else if pi ^ pj != differ {
                return None;
            }
        }
    }
    let sign = |negated: bool| if negated { -T::one() } else { T::one() };
    Some(Congruence::Signs(
        (0..forest.len()).map(|i| sign(forest.find(i).1)).collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::CsrRef;
    use crate::Threads;

    /// A degree-13 star whose centre is 24ε short dominates within the row slack: no scaling runs, yet its rows are clamped.
    #[test]
    fn a_deficit_within_the_row_slack_is_clamped_unscaled() {
        let leaves = 13u32;
        let (mut row_ptrs, mut columns) =
            (vec![0u32, leaves + 1], (0..=leaves).collect::<Vec<_>>());
        let mut values = vec![f64::from(leaves) * (1.0 - 24.0 * f64::EPSILON)];
        values.extend(std::iter::repeat_n(-1.0, leaves as usize));
        for leaf in 1..=leaves {
            columns.extend([0, leaf]);
            values.extend([-1.0, 1.0]);
            row_ptrs.push(columns.len() as u32);
        }
        let csr =
            CsrRef::new(leaves as usize + 1, &row_ptrs, &columns, &values).expect("valid shape");
        let policy = ScalingPolicy::default();
        let unscaled = |_: &SymmetricBlock<'_, f64, u32>,
                        _|
         -> Result<scaling::Relaxation<f64>, Halt<usize>> {
            panic!("dominant within the slack, so nothing scales")
        };
        let partitioned = of_csr::<f64, u32, u32>(Canonical::of(csr.0));
        let summands = crate::stage::unheard_stage(Threads::All, leaves as usize + 1, |stage| {
            partitioned.reduced(stage, |vertices, entries, _| {
                let folded = (SymmetricBlock { vertices, entries }).reduce(&policy, unscaled)?;
                Ok(match folded.vector {
                    Scaling::Identity => folded.clamped,
                    _ => f64::NAN,
                })
            })
        })
        .expect("admitted");
        let [clamped] = summands.coupled[..] else {
            panic!("one component")
        };
        assert!(clamped > 16.0 * f64::EPSILON, "{clamped:e}");
    }
}
