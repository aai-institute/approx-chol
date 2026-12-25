//! Each block reduced on its own; folded Grams share one column pass.

mod gram;
mod graph;
mod relief;

use std::cell::OnceCell;

use num_traits::PrimInt;

use super::block::{Balance, BlockComplement, Congruent, Grounding, IrreducibleBlock};
use super::congruence::Congruence;
use super::decomposition::{
    of_csr, AdjacencyLayout, Biadjacency, Counted, Partitioned, RowSums, StrictUpperTriangle,
    SymmetricBlock,
};
use super::forest::{Forest, Potential};
use super::scaling::{self, Scaling, ScalingOutcome, ScalingPolicy};
use super::{Reduced, ReducedComplement};
use inflight::Halt;

use crate::diagonal_in_range;
use crate::input::{BipartiteFactorWidth2, Canonical, FactorWidth2, Input, Lowered, Side};
use crate::storage::OffDiagonal;
use crate::{argmax, narrow, widen, BuildError, Index, Real, Stage};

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
                .reduce(&policy, rows.null_vector(), stage),
            Lowered::FactorWidth2(v) => Self::from_factor_width_2(v, &policy, stage),
        }
    }

    fn from_factor_width_2<J: PrimInt + Sync>(
        v: FactorWidth2<'_, T, J>,
        policy: &ScalingPolicy,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        match Biadjacency::of(&v) {
            Some(layout) => Self::from_gram(layout, v, policy, stage),
            None => Self::from_gram(StrictUpperTriangle, v, policy, stage),
        }
    }

    /// An incidence `V` is dominant by shape; values are scaled under `policy`.
    fn from_gram<J: PrimInt + Sync, S: AdjacencyLayout>(
        cells: S,
        v: FactorWidth2<'_, T, J>,
        policy: &ScalingPolicy,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        match v.is_incidence() {
            true => Self::from_incidence(cells, v, stage),
            false => Self::from_values(cells, v, policy, stage),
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
        let layout = Biadjacency::onto(&input, kept);
        let whole: Reduced<T, I> = Reduced::from_gram(layout, input.lower(), &policy, stage)?;
        let mut complement = whole.map(threads, |vertices, block| {
            BlockComplement::new(block, vertices[0].index())
        });
        complement.retain_isolated(|v| range.contains(&v.index()));
        complement.numbering = range;
        Ok(complement)
    }
}

impl<T: Real, J: PrimInt + Sync, I: Index> Partitioned<Counted<'_, T, J>, I> {
    /// Scales and signs each block's `A_c`, closing its surplus from the same rows, or floats it on the null vector given, off by at most the slack beside it.
    fn reduce(
        self,
        policy: &ScalingPolicy,
        null_vector: Option<(&[T], f64)>,
        stage: Stage<'_>,
    ) -> Result<Reduced<T, I>, BuildError> {
        let reduced = self.reduced(stage, |vertices, entries, stage| {
            let a = SymmetricBlock { vertices, entries };
            if let Some((z, slack)) = null_vector {
                let z = vertices.iter().map(|v| widen(z[v.index()]).abs());
                if z.clone().any(|z| z > 0.0) {
                    return a.on_null_vector(&z.collect::<Vec<_>>(), slack);
                }
            }
            let relax = |a: &SymmetricBlock<'_, T, I>| scaling::relax(a, policy, stage);
            let block = match a.reduce(policy, relax)? {
                Settling::Pending(folded) => {
                    let band = folded.band();
                    folded.settle(band, &RowSurplus)?
                }
                Settling::Settled(block) => block,
            };
            Ok(block)
        })?;
        // A lone vertex is its pivot, so not singular.
        let stated = |v: &&I| null_vector.is_some_and(|(z, _)| z[v.index()] != T::zero());
        match reduced.lone().iter().find(stated) {
            Some(v) => Err(BuildError::NotNull { vertex: v.index() }),
            None => Ok(reduced),
        }
    }
}

impl<'p, T: Real, I: Index> SymmetricBlock<'p, T, I> {
    /// Floated on `z`, the magnitudes of the null vector the caller gives it, once each row balances on them to `slack`.
    fn on_null_vector(self, z: &[f64], slack: f64) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let not_null = |i: usize| BuildError::NotNull {
            vertex: self.vertices[i].index(),
        };
        let RowSums { diagonal, .. } = &self.entries.rows;
        let mut off = vec![0.0; z.len()];
        self.entries.off_diagonal.abs_times(z, &mut off);
        for ((off, &d), &z) in off.iter_mut().zip(diagonal).zip(z) {
            // `NaN` or `∞` where `z` is `0`, which no block's null vector is anywhere.
            *off = (*off / (widen(d) * z) - 1.0).abs();
        }
        let worst = argmax(&off, |off| off);
        if !matches!(off[worst], off if off <= slack) {
            return Err(not_null(worst));
        }
        drop(off);
        // Frustrated, a block dominant on `z` is definite.
        let signs = folding_signs(&self.entries.off_diagonal).ok_or_else(|| not_null(worst))?;
        let relaxation = scaling::null_scaling(z.iter().copied(), diagonal)
            .ok_or_else(|| out_of_range(self.vertices, 0))?;
        let Folded {
            m, vector, clamped, ..
        } = self.fold(signs, Some(relaxation))?;
        Ok(m.block(Balance::Balanced, Grounding::ungrounded(), vector, clamped))
    }

    /// `M = F A_c F` with `F = S R`, formed once with its rows, which decide the clamp; `relax` runs only past the row test, and a frustrated `A_c` takes `S = I`. It, and a block on a Perron vector, ground on `M`'s rows at once.
    fn reduce(
        self,
        policy: &ScalingPolicy,
        relax: impl FnOnce(&Self) -> Result<scaling::Relaxation<T>, Halt<usize>>,
    ) -> Result<Settling<'p, T, I>, BuildError> {
        let at = |i| out_of_range(self.vertices, i);
        let RowSums { diagonal, abs } = &self.entries.rows;
        if let Some(i) = abs.iter().position(|&s| !diagonal_in_range(s)) {
            return Err(at(i));
        }
        let relaxation = match diagonal
            .iter()
            .zip(abs)
            .all(|(&d, &s)| policy.dominates(d, s))
        {
            true => None,
            false => Some(relax(&self).map_err(|halt| match halt {
                Halt::Interruption(reason) => reason.into(),
                Halt::Own(i) => at(i),
            })?),
        };
        let folding = folding_signs(&self.entries.off_diagonal);
        let balance = match folding {
            Some(_) => Balance::Balanced,
            None => Balance::Frustrated,
        };
        let signs = folding.unwrap_or(Congruence::Identity);
        let folded = self.fold(signs, relaxation)?;
        match (balance, folded.vector) {
            (_, Scaling::PerronVector { .. }) => {
                Ok(Settling::Settled(folded.on_perron_vector(balance)?))
            }
            (Balance::Balanced, _) => Ok(Settling::Pending(folded)),
            (Balance::Frustrated, _) => Ok(Settling::Settled(folded.frustrated()?)),
        }
    }

    /// `M = F A_c F` with its rows and how far past its band one is clamped, `F` the `signs` and the `relaxation`'s scales, none where its rows as given are dominant.
    fn fold(
        self,
        signs: Congruence<T>,
        relaxation: Option<scaling::Relaxation<T>>,
    ) -> Result<Folded<'p, T, I>, BuildError> {
        let at = |i| out_of_range(self.vertices, i);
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
                let diagonal = (self.entries.rows.diagonal.iter().zip(&scales[..]))
                    .map(|(&a, &f)| f * a * f)
                    .collect();
                (m, RowSums { diagonal, abs }, vector)
            }
        };
        let mut folded = Folded {
            m,
            rows,
            vector,
            clamped: 0.0,
            degrees: OnceCell::new(),
        };
        folded.clamped =
            (folded.past_band(folded.rows.deficits())).map_or(0.0, |past| past.fold(0.0, f64::max));
        Ok(folded)
    }
}

/// A reduced block, its surplus still to be taken from `V`, which only a folded `M` can, or settled.
enum Settling<'p, T, I> {
    Pending(Folded<'p, T, I>),
    Settled(IrreducibleBlock<T, I>),
}

/// A folded `M` with its rows and the bands they sit in, its surplus still to be decided.
struct Folded<'p, T, I> {
    m: Congruent<'p, T, I>,
    rows: RowSums<T>,
    vector: Scaling,
    /// The worst `(Σ_j|m_ij| − m_ii)/m_ii` clamped past its row's band.
    clamped: f64,
    /// Each row's entry count, counted once a band first needs it.
    degrees: OnceCell<Vec<usize>>,
}

/// `u`'s own rounding, replayed: what it shifts each row's deficit by, and the worst clamped deficit past it.
struct NullRounding {
    /// Row `i`'s `Σ_j |m_ij| (ρ_j − ρ_i)`, `NaN` where `ρ` is unknown.
    shifts: Vec<f64>,
    /// The worst clamped deficit the shifts leave, which the clamp reports.
    clamp: f64,
}

/// `M`'s surplus `M1` and what tells a real one from rounding: a CSR `A` has only `M`'s rows, a Gram also `V`.
trait Surplus<T: Real, I: Index> {
    /// Each row's residue `(M1)_i`.
    fn residues<'a>(
        &'a self,
        folded: &'a Folded<'_, T, I>,
    ) -> impl Iterator<Item = f64> + Clone + 'a;
    /// The rows whose stated ground passes its band, which no certificate floats; none by default.
    fn stated(&self, _: &Folded<'_, T, I>) -> Option<Box<[bool]>> {
        None
    }
    /// Whether a block's cycles all close within `√ε`, asked last, as it may run a pass over `V`; none by default.
    fn certifier(&self) -> Option<impl Fn(&[I]) -> bool + '_> {
        None::<fn(&[I]) -> bool>
    }
    /// `M`'s grounds once it does not float.
    fn grounds(&self, folded: &Folded<'_, T, I>) -> Grounding<T>;
    /// `u`'s own rounding where a replay tracks it; none, so the flat clamp stands, by default.
    fn rounding(&self, _: &Folded<'_, T, I>) -> Option<NullRounding> {
        None
    }
}

/// Read from `M`'s rows: `d_i − Σ_j |m_ij|`.
struct RowSurplus;

impl<T: Real, I: Index> Surplus<T, I> for RowSurplus {
    fn residues<'a>(
        &'a self,
        folded: &'a Folded<'_, T, I>,
    ) -> impl Iterator<Item = f64> + Clone + 'a {
        let RowSums { diagonal, abs } = &folded.rows;
        (diagonal.iter().zip(abs)).map(|(&d, &s)| widen(d) - widen(s))
    }

    fn grounds(&self, Folded { m, rows, .. }: &Folded<'_, T, I>) -> Grounding<T> {
        match surplus(rows) {
            grounding if grounding.is_grounded() => grounding,
            // An uncompensated `f64` row sum can round up to `d_i` from degree 67 (#269).
            _ => {
                let sums = m.off_diagonal().compensated_abs_row_sums();
                let residues = (rows.diagonal.iter().zip(sums))
                    .map(|(&d, s)| narrow((widen(d) - s).max(0.0)))
                    .collect();
                Grounding::of(residues)
            }
        }
    }
}

impl<T: Real, I: Index> Folded<'_, T, I> {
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

    /// What `u = u*(1 + ρ)`, `ρ` by vertex, shifts row `i`'s `Σ_j|m_ij| − m_ii` by: exact `u` balances each row, and `ρ` shifts it by `Σ_j |m_ij| (ρ_j − ρ_i)` to first order. Replayed only where [`Folded::settle`] lets it lower an excess.
    fn null_rounding(&self, rho: &[f64]) -> NullRounding {
        let rho: Vec<f64> = (self.m.vertices().iter()).map(|v| rho[v.index()]).collect();
        let mut shifts = vec![0.0; rho.len()];
        self.m.off_diagonal().abs_times(&rho, &mut shifts);
        for ((shift, &r), &s) in shifts.iter_mut().zip(&rho).zip(&self.rows.abs) {
            *shift -= r * widen(s);
        }
        let clamp = self.reported(&shifts);
        NullRounding { shifts, clamp }
    }

    /// The worst clamped deficit past what `shifts` explains. Only a positive shift is taken out, so a row is reported only if past its band both with and without it; a negative shift leaves the row on its flat deficit, and an unknown one leaves it as it was.
    fn reported(&self, shifts: &[f64]) -> f64 {
        // Less only a positive shift; `max` also takes a `NaN` shift as `0`.
        let shifted = (self.rows.deficits().zip(shifts)).map(|(e, &r)| e - r.max(0.0));
        let flat = (self.rows.deficits().zip(&self.rows.diagonal)).map(|(e, &d)| e / widen(d));
        self.past_band(shifted).map_or(0.0, |past| {
            (past.zip(flat).filter(|&(past, _)| past > 0.0))
                .fold(0.0, |worst, (_, flat)| worst.max(flat))
        })
    }

    /// The float-or-ground rule of a block whose rows or null vector prove it dominant. A row's surplus is rounding within its band, [`Scaling::past_band`]: a residue `(M1)_i` at its `k_i` entries, less the block's reported clamp, whose twin it may be, and its own tracked rounding; a stated ground at none, and only where its residue is positive. `M` floats in the singular band with no stated ground and no residue past its band, or on a certificate; grounded, it keeps the rows past their band, or every residue when none is, as a balanced block needs a ground. Unscaled, clamped and past the singular band, it keeps what [`relieved`](relief::relieved) leaves instead: a light row's deficit is no share of a heavy row's ground (#627).
    fn settle<S: Surplus<T, I>>(
        mut self,
        (ones, trace): (f64, f64),
        surplus: &S,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let stated = surplus.stated(&self);
        let in_band = stated.is_none() && within_band::<T>(ones, trace);
        let certifier = surplus.certifier();
        let residues_float = matches!(self.vector, Scaling::Identity);
        let certified = || certifier.as_ref().is_some_and(|c| c(self.m.vertices()));
        // A scaled Gram floats on its certificate alone, before any residue is read.
        let certificate = in_band && !residues_float && certified();
        let stated = stated.as_deref();
        // Without a replay, the rows past their band less the flat clamp, read once.
        let (flat, flat_grounds) = (
            || self.ground_rows(surplus.residues(&self), stated, None),
            OnceCell::new(),
        );
        let unheld = |g: &[bool]| {
            (g.iter().zip(self.held(surplus.residues(&self), stated))).any(|(&g, held)| g && !held)
        };
        // One replay owns the tracked rounding: the report and the grounds read it. Only a null-scaled `f64` block's, as `u`'s rounding, ~1e-14 on a 10⁵ ring, moves no row past a wider `ε`'s band; and only where it lowers an excess: a clamp, or a flat ground neither its coupling nor a statement holds.
        let replays = matches!(self.vector, Scaling::NullVector)
            && widen(T::epsilon()) == f64::EPSILON
            && (self.clamped > 0.0
                || !certificate
                    && flat_grounds
                        .get_or_init(flat)
                        .as_deref()
                        .is_some_and(unheld));
        let replay = replays.then(|| surplus.rounding(&self)).flatten();
        let clamped = replay.as_ref().map_or(self.clamped, |r| r.clamp);
        let grounds = match (certificate, &replay) {
            (true, _) => None,
            (false, Some(replay)) => {
                self.ground_rows(surplus.residues(&self), stated, Some(replay))
            }
            (false, None) => flat_grounds.into_inner().unwrap_or_else(flat),
        };
        // Past its last band: the grounds below allocate as main's did once each band freed its count.
        self.degrees.take();
        let vector = self.vector;
        if certificate || (in_band && residues_float && (grounds.is_none() || certified())) {
            return Ok((self.m).block(Balance::Balanced, Grounding::ungrounded(), vector, clamped));
        }
        let grounding = surplus.grounds(&self);
        if !grounding.is_grounded() {
            let past = (grounds.as_deref()).and_then(|grounds| grounds.iter().position(|&g| g));
            let row = past.unwrap_or_else(|| {
                let residues: Vec<f64> = surplus.residues(&self).collect();
                argmax(&residues, |r| r)
            });
            return Err(out_of_range(self.m.vertices(), row));
        }
        // Unscaled, `y = 1` is `M`'s positive vector: past the singular band `1ᵀM1` is no rounding, and what the clamps add comes out of the surplus as energy, unless that takes a ground out of range.
        let relieved = match grounding.surplus() {
            Some(surplus) if residues_float && self.clamped > 0.0 && !in_band => {
                let relieved = relief::relieved(surplus, &self.rows, self.m.off_diagonal(), ones);
                let grounds = rows_where(relieved.len(), relieved.iter().map(|&s| s > T::zero()));
                (grounds.as_deref()).and_then(|g| Grounding::of(relieved).kept(Some(g)).ok())
            }
            _ => None,
        };
        let grounding = match relieved {
            Some(relieved) => relieved,
            None => (grounding.kept(grounds.as_deref()))
                .map_err(|i| out_of_range(self.m.vertices(), i))?,
        };
        Ok((self.m).block(Balance::Balanced, grounding, vector, clamped))
    }

    /// Each row whose residue grounds it past any band: outweighing its coupling, or stated and positive.
    fn held<'a>(
        &'a self,
        surplus: impl Iterator<Item = f64> + Clone + 'a,
        stated: Option<&'a [bool]>,
    ) -> impl Iterator<Item = bool> + Clone + 'a {
        let stated = move |i: usize, s: f64| s > 0.0 && stated.is_some_and(|stated| stated[i]);
        (surplus.zip(&self.rows.abs).enumerate())
            .map(move |(i, (s, &abs))| s > widen(abs) || stated(i, s))
    }

    /// `M` on a Perron vector, whose rows miss balance by up to the policy's tolerance either way. Its deficits clamp, which adds their energy along `1`: [`relieved`](relief::relieved) takes it out of the surplus down to [`GROUND_FLOOR`], so the factored matrix keeps `1ᵀM1`, a ground's or none, without `y` settling which. A refuted `M` has no such energy to keep, and a frustrated one's is not its rows': both keep their whole surplus. Settled with `1ᵀM1` in the singular band, a ground may be rounding's or real, and `M`'s entries do not say: every row takes the scaling's `ground` instead, which does not stall PCG on a singular `M` (#645) and costs it a few steps on another, whose range a floating factor would lose. `M` floats only where no row has a surplus: clamped, it is a Laplacian.
    fn on_perron_vector(self, balance: Balance) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let held = surplus(&self.rows);
        let relieves =
            balance == Balance::Balanced && self.vector.outcome() != ScalingOutcome::Refuted;
        let (ones, trace) = self.band();
        // Without a step the rows are `A`'s own, and none with a surplus is no ground; a step may have rounded one away.
        let settled = match self.vector {
            Scaling::PerronVector {
                ground, iterations, ..
            } if held.is_grounded() || iterations > 0 => ground,
            _ => 0.0,
        };
        let grounding = match held.surplus() {
            _ if relieves && settled > 0.0 && within_band::<T>(ones, trace) => {
                let diagonal = self.rows.diagonal.iter();
                Grounding::of(diagonal.map(|&d| narrow(settled * widen(d))).collect())
            }
            Some(surplus) if relieves => {
                let least = ones.max(GROUND_FLOOR.max(widen(T::epsilon())) * trace);
                let m = self.m.off_diagonal();
                Grounding::of(relief::relieved(surplus, &self.rows, m, least))
            }
            _ => held,
        };
        let grounding = (grounding.kept(None)).map_err(|i| out_of_range(self.m.vertices(), i))?;
        Ok((self.m).block(balance, grounding, self.vector, self.clamped))
    }

    /// A frustrated `M`, definite without a ground, keeping none of its rounding.
    fn frustrated(self) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let grounds = self.ground_rows(RowSurplus.residues(&self), None, None);
        let Self {
            m,
            rows,
            vector,
            clamped,
            degrees,
        } = self;
        drop(degrees);
        let grounding = (grounds.as_deref()).map_or(Ok(Grounding::ungrounded()), |g| {
            surplus(&rows).kept(Some(g))
        });
        let grounding = grounding.map_err(|i| out_of_range(m.vertices(), i))?;
        Ok(m.block(Balance::Frustrated, grounding, vector, clamped))
    }

    /// `(ε·1ᵀM1, ε·tr M)` from `M`'s rows, `1ᵀM1 = tr M − Σ|offdiag(M)|`, so `tr M` cannot overflow.
    fn band(&self) -> (f64, f64) {
        let epsilon = widen(T::epsilon());
        let diagonal = crate::Sum2::of(&self.rows.diagonal, |_, d| epsilon * widen(d));
        let trace = diagonal.total();
        // `tr M` rounded on its own drops a surplus below its ulp, which the Gram path keeps.
        let ones = (self.m.off_diagonal())
            .scaled_abs_into(diagonal, -epsilon)
            .total();
        (ones, trace)
    }

    /// The rows whose surplus is a ground, outweighing its coupling, past its band less the clamp beside it, `rounding`'s or the flat one without, and the surplus a negative shift of its own explains, or `stated` with a positive residue; `None` when every one is rounding.
    #[inline(always)]
    fn ground_rows(
        &self,
        surplus: impl Iterator<Item = f64> + Clone,
        stated: Option<&[bool]>,
        rounding: Option<&NullRounding>,
    ) -> Option<Box<[bool]>> {
        let diagonal = &self.rows.diagonal;
        let clamp = rounding.map_or(self.clamped, |r| r.clamp);
        let ground = self.held(surplus.clone(), stated);
        let excess = (surplus.zip(diagonal)).map(move |(s, &d)| s - clamp * widen(d));
        match rounding {
            None => self.rows_past(ground, excess),
            // A residue is `−shift` to first order; an unknown shift leaves the row on the flat clamp, as `reported` does.
            Some(NullRounding { shifts, .. }) => {
                let lift = |r: f64, d: f64| match r.is_nan() {
                    true => (self.clamped - clamp) * d,
                    false => (-r).max(0.0),
                };
                let excess = (excess.zip(shifts.iter().zip(diagonal)))
                    .map(move |(e, (&r, &d))| e - lift(r, widen(d)));
                self.rows_past(ground, excess)
            }
        }
    }

    /// The rows where `ground` holds or `excess` is past its band.
    #[inline(always)]
    fn rows_past(
        &self,
        ground: impl Iterator<Item = bool> + Clone,
        excess: impl Iterator<Item = f64> + Clone,
    ) -> Option<Box<[bool]>> {
        let n = self.rows.diagonal.len();
        match self.past_band(excess) {
            // A floating block's rows: one scan, as the mask is built only once a row holds.
            None if !ground.clone().any(|g| g) => None,
            None => rows_where(n, ground),
            Some(past) => rows_where(n, ground.zip(past).map(|(g, ratio)| g || ratio > 0.0)),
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
    /// Each row's `Σ_j |m_ij| − m_ii`.
    fn deficits(&self) -> impl Iterator<Item = f64> + Clone + '_ {
        (self.diagonal.iter().zip(&self.abs)).map(|(&d, &s)| widen(s) - widen(d))
    }
}

/// Each row's residue, deficits clamped to zero.
fn surplus<T: Real>(RowSums { diagonal, abs }: &RowSums<T>) -> Grounding<T> {
    Grounding::of(
        (diagonal.iter().zip(abs))
            .map(|(&d, &s)| (d - s).max(T::zero()))
            .collect(),
    )
}

/// The least `1ᵀM̃1`, relative to `tr M`, the relief leaves a block on a Perron vector whose surplus has it, or `T`'s `ε` where that is more: under it rounding in a solve outweighs the ground. In `f64` PCG stalled at `64ε` and at no power of two measured from `512ε` to `32768ε`, this `4096ε`; in `f32` it stalled at `0`, not at `ε/4`, and from `4ε` on the floor held grounds the clamps' energy should have left (#623).
const GROUND_FLOOR: f64 = f64::EPSILON * 4096.0;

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
        let unscaled =
            |_: &SymmetricBlock<'_, f64, u32>| -> Result<scaling::Relaxation<f64>, Halt<usize>> {
                panic!("dominant within the slack, so nothing scales")
            };
        let partitioned = of_csr::<f64, u32, u32>(Canonical::of(csr.0));
        let summands = crate::stage::unheard_stage(Threads::All, leaves as usize + 1, |stage| {
            partitioned.reduced(stage, |vertices, entries, _| {
                match (SymmetricBlock { vertices, entries }).reduce(&policy, unscaled)? {
                    Settling::Pending(Folded {
                        vector: Scaling::Identity,
                        clamped,
                        ..
                    }) => Ok(clamped),
                    _ => Ok(f64::NAN),
                }
            })
        })
        .expect("admitted");
        let [clamped] = summands.coupled[..] else {
            panic!("one component")
        };
        assert!(clamped > 16.0 * f64::EPSILON, "{clamped:e}");
    }
}
