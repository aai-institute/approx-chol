use std::cell::LazyCell;
use std::sync::OnceLock;

use num_traits::PrimInt;

use super::{ground_floor, Energy, Folded, RowSurplus, Surplus};
use crate::input::{Column, FactorWidth2};
use crate::sgdd::block::{Balance, Grounding, IrreducibleBlock};
use crate::sgdd::decomposition::{assemble_values, Cut, Onto, SymmetricBlock};
use crate::sgdd::forest::{Forest, Potential};
use crate::sgdd::scaling::{self, Scaling, ScalingOutcome, ScalingPolicy};
use crate::sgdd::{Components, Reduced};
use crate::{narrow, widen, BuildError, Index, Real, Stage};

impl<T: Real, I: Index> Reduced<T, I> {
    /// `V` with values: scaled by its null vectors on demand, folded blocks dropping their rows for a pass over `V` that decides floating, and the grounds a frustrated one's rows may hide.
    pub(super) fn from_values<J: PrimInt + Sync>(
        v: FactorWidth2<'_, T, J>,
        onto: Onto,
        policy: &ScalingPolicy,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        let threads = stage.threads();
        let assembled = (stage.scope()).within(crate::Build::Assemble, |_| {
            assemble_values(v, onto, threads)
        })?;
        stage.check()?;
        let (cuts, components) =
            (stage.scope()).within(crate::Build::Arrange, |_| assembled.arrange())?;
        stage.check()?;
        components.cut(|components| {
            // Built by whichever block first fails dominance, or is clamped within the policy's slack: a dominant input pays only once a block's band fails.
            let nulls = OnceLock::<(Vec<f64>, Vec<I>)>::new();
            let counted = OnceLock::new();
            // In a frustrated block only a one-ended column's ground is read (#698): a scan that finds none costs less than the pass.
            let grounds = |folded: &Folded<'_, T, I>| {
                let (component, one_ended) =
                    counted.get_or_init(|| one_ended::<T, J, I>(v, components));
                one_ended[component[folded.m.vertices()[0].index()].index()]
            };
            // Scales from a balanced component's null vector, where `V` proves one.
            let null = |balance, vertices: &[I], diagonal: &[T]| {
                if balance == Balance::Frustrated {
                    return None;
                }
                // Serial: a rayon task stolen inside `get_or_init` could re-enter it.
                let (u, _) = nulls.get_or_init(|| null_vectors(v, components));
                // `NaN` where a component has none.
                let u = (vertices.iter()).map(|v| u[v.index()]);
                (u.clone().all(f64::is_finite))
                    .then_some(u)
                    .and_then(|u| scaling::null_scaling(u, diagonal))
            };
            let live = |vertices, entries| SymmetricBlock { vertices, entries };
            let signed = cuts.extract_then(components, stage, live, |a, stage| {
                a.reduce(policy, |a, balance| {
                    null(balance, a.vertices, &a.entries.rows.diagonal)
                        .map_or_else(|| scaling::relax(a, policy, stage), Ok)
                })
                .and_then(|mut folded| {
                    // On a Perron vector only a block under the floor, or in the singular band, wider in `f32`, asks the columns.
                    if matches!(folded.vector, Scaling::PerronVector { .. }) {
                        let energy = folded.energy();
                        let asks = energy.ones < ground_floor::<T>() * energy.trace
                            || energy.in_band::<T>();
                        if folded.vector.outcome() == ScalingOutcome::Refuted || !asks {
                            let settled = folded.on_perron_vector(energy, None::<&RowSurplus>);
                            return settled.map(Settling::Settled);
                        }
                    }
                    // Clamped as it was within the policy's slack, where its null vector may scale it exactly (#296).
                    if matches!(folded.vector, Scaling::Identity) && folded.clamped > 0.0 {
                        if let Some(scales) =
                            null(folded.balance, folded.m.vertices(), &folded.rows.diagonal)
                        {
                            folded = folded.nearer(scales);
                        }
                    }
                    // Its rows past their band need no column, and within it only a stated ground counts.
                    if folded.balance == Balance::Frustrated
                        && matches!(folded.vector, Scaling::Identity)
                        && (folded.past_every_band() || !grounds(&folded))
                    {
                        return folded.frustrated(&RowSurplus).map(Settling::Settled);
                    }
                    // Across the pass over `V`: its degrees are counted again once it settles, not held.
                    folded.degrees.take();
                    Ok(Settling::Pending(folded))
                })
            })?;
            drop(counted);
            // `u` freed before the column pass: only the certified set outlives the scaling.
            let read = nulls.into_inner().map(|(_, certified)| certified);
            let certified = LazyCell::new(|| {
                read.unwrap_or_else(|| null_vectors::<f64, _, _, _>(v, components).1)
            });
            // `ρ` in `u = u*(1 + ρ)` by vertex, walked again only once a null-scaled row is past its band.
            let rho = LazyCell::new(|| null_roundings(v, components));
            ground_or_float(v, signed, &certified, &rho, stage)
        })
    }
}
/// A reduced block, its surplus still to be decided, from `V`, or settled.
enum Settling<'p, T, I> {
    Pending(Folded<'p, T, I>),
    Settled(IrreducibleBlock<T, I>),
}

/// Summed from `V`'s columns, by vertex, with the components whose cycles `V` certifies.
struct GramSurplus<'a, I, F> {
    /// By columns that do not couple: one-ended, or cancelling others of their cell; in a scaled frustrated block, half of each other's energy too.
    stated: &'a [f64],
    /// By those that couple.
    rest: &'a [f64],
    /// Sorted lowest vertices of certified components, built on first use.
    certified: &'a LazyCell<Vec<I>, F>,
}

impl<T: Real, I: Index, F: FnOnce() -> Vec<I>> Surplus<T, I> for GramSurplus<'_, I, F> {
    fn stated(&self, folded: &Folded<'_, T, I>, i: usize) -> f64 {
        self.stated[folded.m.vertices()[i].index()]
    }

    fn rest<'a>(&'a self, folded: &'a Folded<'_, T, I>) -> impl Iterator<Item = f64> + Clone + 'a {
        (folded.m.vertices().iter()).map(|v| self.rest[v.index()])
    }

    fn certifies(&self, vertices: &[I]) -> bool {
        (vertices.iter().min()).is_some_and(|v| self.certified.binary_search(v).is_ok())
    }
}

/// The most of its diagonal a row's rest is as the scaling's residue. Of 6,000 solves of random frustrated blocks with a light part beside one up to `1e14` as heavy, main was off by over 1% in 1,258 and this is in 373, one of them solved on main; at `3e-5`, the policy's tolerance, 633 are, and at `1e-2` 424, 83 of them solved on main (#712).
const RESIDUE: f64 = 1e-3;

impl<T: Real, I: Index> Folded<'_, T, I> {
    /// `M` on its null vector, along which a column that couples has only the energy of its cycle's miss, a share `ε` of its own at most: `M1` is what the others state, sums of squares with no rounding to tell from a ground. The rows' residues are not read: a miss puts a surplus and a deficit there far past its energy. `M` floats on a certificate, in the singular band where no stated ground is past the rounding of its row's diagonal.
    fn on_null_vector(
        mut self,
        energy: Energy,
        gram: &GramSurplus<'_, I, impl FnOnce() -> Vec<I>>,
        rho: &LazyCell<Vec<f64>, impl FnOnce() -> Vec<f64>>,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        // `u`'s rounding, ~1e-14 on a 10⁵ ring, moves no row past a wider `ε`'s band.
        let clamped = match self.clamped > 0.0 && widen(T::epsilon()) == f64::EPSILON {
            true => self.clamped_past_rounding(rho),
            false => self.clamped,
        };
        self.degrees.take();
        let past = self.stated(gram);
        // Columns that cancel others of their cell refute a singular block, unless all state less than `tr M` rounds by.
        let floats = past.is_none()
            && match Surplus::<T, I>::certifies(gram, self.m.vertices()) {
                true => energy.in_band::<T>(),
                false => energy.ones <= widen(T::epsilon()) * energy.trace,
            };
        let grounding = match floats {
            true => Grounding::ungrounded(),
            false => {
                let stated: Vec<f64> = (0..self.rows.diagonal.len())
                    .map(|i| gram.stated(&self, i))
                    .collect();
                self.grounding(&stated, |i| past.as_ref().is_some_and(|past| past[i]))?
            }
        };
        Ok((self.m).block(Balance::Balanced, grounding, self.vector, clamped))
    }

    /// A frustrated `M`, definite without a ground, on a Perron vector: what its columns state, with the rest where some row's is no [`RESIDUE`], as a vector that makes a light part dominant need not balance it, and what only the rows tell past their band, a ground that columns state by cancelling others of their cell.
    fn frustrated_on_perron_vector(
        self,
        gram: &GramSurplus<'_, I, impl FnOnce() -> Vec<I>>,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let residue = (gram.rest(&self).zip(&self.rows.diagonal))
            .all(|(rest, &d)| rest.abs() <= RESIDUE * widen(T::epsilon()) * widen(d));
        let told = (RowSurplus.rest(&self).zip(self.whole(gram))).map(|(row, whole)| row - whole);
        let past = self.ground_rows(told.clone());
        let grounds: Vec<f64> = (gram.rest(&self).zip(told).enumerate())
            .map(|(i, (rest, told))| {
                let past = past.as_ref().is_some_and(|past| past[i]);
                let kept = |keep: bool, part: f64| if keep { part } else { 0.0 };
                gram.stated(&self, i) + kept(!residue, rest) + kept(past, told)
            })
            .collect();
        let grounding = self.grounding(&grounds, |_| false)?;
        Ok((self.m).block(Balance::Frustrated, grounding, self.vector, self.clamped))
    }
}

/// Each block in turn, the pending ones on one pass over `V`'s columns, which none takes when none is pending: a balanced one by [`Folded::settle`], or [`Folded::on_null_vector`] or [`Folded::on_perron_vector`] where that scales it, a frustrated one by [`Folded::frustrated`], or [`Folded::frustrated_on_perron_vector`] where that scales it. `stage` may stop it before that pass and before a settle, as [`Stage::block`](crate::Stage::block) checks, and counts each folded block once it settles.
fn ground_or_float<'p, T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    settling: Cut<'p, I, T, Settling<'p, T, I>>,
    certified: &LazyCell<Vec<I>, impl FnOnce() -> Vec<I>>,
    rho: &LazyCell<Vec<f64>, impl FnOnce() -> Vec<f64>>,
    stage: Stage<'_>,
) -> Result<Cut<'p, I, T, IrreducibleBlock<T, I>>, BuildError> {
    let blocks = settling.blocks();
    // By vertex, sized only when a block is folded: blocks are disjoint, so one slot per vertex holds its block, `f_i` and surplus.
    let folds = blocks.iter().any(|b| matches!(b, Settling::Pending(_)));
    let n = if folds { v.n() } else { 0 };
    let (mut block_of, mut factor) = (vec![I::max_value(); n], vec![0.0; n]);
    for (c, block) in blocks.iter().enumerate() {
        let Settling::Pending(Folded { m: block, .. }) = block else {
            continue;
        };
        for (slot, vertex) in block.vertices().iter().enumerate() {
            block_of[vertex.index()] = I::from_index(c);
            factor[vertex.index()] = widen(block.factor(slot));
        }
    }
    // Summed as `ε s`, so that no part overflows where a row's sum does not.
    let (mut stated, mut rest) = (vec![0.0f64; n], vec![0.0f64; n]);
    // Per block, a frustrated one's unused.
    let mut energies = vec![Energy::default(); if folds { blocks.len() } else { 0 }];
    if folds {
        stage.check()?;
        let epsilon = widen(T::epsilon());
        v.for_each_column::<I>(
            #[inline(always)]
            |column| {
                if column.zero_weight() {
                    return;
                }
                let w = |x: f64, y: f64| column.bilinear(x, y);
                let end = |i: I, v_i: T| match block_of[i.index()] {
                    c if c == I::max_value() || v_i == T::zero() => None,
                    c => Some((i.index(), c.index(), factor[i.index()] * widen(v_i))),
                };
                match (end(column.a, column.v_a), end(column.b, column.v_b)) {
                    (Some((a, c, u_a)), Some((b, c_b, u_b))) if c == c_b => {
                        let Settling::Pending(folded) = &blocks[c] else {
                            return;
                        };
                        let frustrated = folded.balance == Balance::Frustrated;
                        // Unfolded, a frustrated block's columns couple with either sign: only its rows tell the ground that one against its cell's states (#698).
                        let u_b = match frustrated && (u_a > 0.0) == (u_b > 0.0) {
                            true => -u_b,
                            false => u_b,
                        };
                        let p = u_a + u_b;
                        let (mut s_a, mut s_b) = (w(epsilon * u_a, p), w(epsilon * u_b, p));
                        // Scaled too, the ends share the column's energy, and the rest is what the scaling moves from one to the other.
                        if frustrated && !matches!(folded.vector, Scaling::Identity) {
                            let share = w(epsilon * p, p) / 2.0;
                            stated[a] += share;
                            stated[b] += share;
                            (s_a, s_b) = (s_a - share, s_b - share);
                        }
                        // Folded ends couple with opposite signs: with one sign, a column cancels others of its cell and states a ground at both (#695).
                        let sums = match (u_a > 0.0) == (u_b > 0.0) {
                            true => &mut stated,
                            false => &mut rest,
                        };
                        sums[a] += s_a;
                        sums[b] += s_b;
                        energies[c].ones += w(epsilon * p, p);
                        energies[c].trace += w(epsilon * u_a, u_a) + w(epsilon * u_b, u_b);
                    }
                    // One-ended, a column states a ground of its end's own square.
                    (a, b) => {
                        for (i, c, u) in [a, b].into_iter().flatten() {
                            let ground = w(epsilon * u, u);
                            stated[i] += ground;
                            energies[c].ones += ground;
                            energies[c].trace += ground;
                        }
                    }
                }
            },
        );
    }
    drop((block_of, factor));
    // `|u_i·p| ≤ (u_i² + p²)/2`: a sum past `f64::MAX` puts `m_ii` or `1ᵀM1` past range.
    let in_range = |s: f64| s.is_finite() && narrow::<T>(s.max(0.0)).is_finite();
    if let Some(vertex) =
        (stated.iter().zip(&rest)).position(|(s, r)| !in_range((s + r) / widen(T::epsilon())))
    {
        return Err(BuildError::OutOfRange { vertex });
    }
    let gram = GramSurplus {
        stated: &stated,
        rest: &rest,
        certified,
    };
    settling.try_map(|c, block| match block {
        Settling::Pending(folded) => stage.block(folded.m.vertices().len(), |_| {
            let energy = energies[c];
            match (folded.balance, folded.vector) {
                (Balance::Balanced, Scaling::NullVector) => {
                    folded.on_null_vector(energy, &gram, rho)
                }
                (Balance::Balanced, Scaling::PerronVector { .. }) => {
                    folded.on_perron_vector(energy, Some(&gram))
                }
                (Balance::Balanced, _) => folded.settle(energy, &gram),
                (Balance::Frustrated, Scaling::Identity) => folded.frustrated(&gram),
                (Balance::Frustrated, _) => folded.frustrated_on_perron_vector(&gram),
            }
        }),
        Settling::Settled(block) => Ok(block),
    })
}

/// Per vertex, `ρ` in `u = u*(1 + ρ)` of [`null_vectors`]' `u`: its walk again, on the same bits, each ratio tracked.
fn null_roundings<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    components: &Components<I, T>,
) -> Vec<f64> {
    let (u, _) = null_vectors::<Tracked, T, J, I>(v, components);
    // Collected afresh: in place, it would keep `u`'s twice-as-large allocation.
    u.iter().map(|u| u.rounding).collect()
}

/// Per vertex, a `u` with `|v_a u_a| = |v_b u_b|` on its component's coupling columns, `NaN` where none is, and the sorted lowest vertices of the components where every column is orthogonal to it, signs too: one union-find pass; a cycle off by more than `√ε` relative dooms its component. Folded, a balanced block is null on `|u|` but for the columns that cancel others of their cell, whose signs disagree: each states a ground, so `|u|` scales the block but proves it no singular one.
fn null_vectors<P, T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    components: &Components<I, T>,
) -> (Vec<P>, Vec<I>)
where
    P: Potential<Link = Ratio<P>> + From<f64> + Into<f64>,
    Ratio<P>: Into<P>,
{
    let (n, coupled) = (v.n(), components.coupled.len());
    let component = component_of(n, components);
    // Lone and dead vertices are dead or definite, never a candidate.
    let mut doomed = vec![false; coupled + 1];
    doomed[coupled] = true;
    let lowest: Vec<Option<I>> = (0..coupled)
        .map(|k| components.component(k).iter().min().copied())
        .collect();
    let (mut alive, mut cancels) = (coupled, vec![false; coupled]);
    let tolerance = widen(T::epsilon()).sqrt();
    let mut forest = Forest::<I, P>::new(n);
    v.for_each_column::<I>(
        #[inline(always)]
        |column| {
            if alive == 0 {
                return;
            }
            let Some(c) = coupling(&column, &component) else {
                return;
            };
            let (num, den) = (P::from(-widen(column.v_a)), P::from(widen(column.v_b)));
            let k: P = Ratio { num, den }.into();
            let (a, b) = (column.a.index(), column.b.index());
            if doomed[c] {
                return;
            }
            match join(&mut forest, a, b, k, tolerance) {
                Some(signs_agree) => cancels[c] |= !signs_agree,
                None => {
                    doomed[c] = true;
                    alive -= 1;
                }
            }
        },
    );
    let u = (0..n)
        .map(|i| match doomed[component[i].index()] {
            true => P::from(f64::NAN),
            false => forest.find(i).1,
        })
        .collect();
    let mut certified: Vec<I> = (lowest.into_iter().zip(doomed.iter().zip(&cancels)))
        .filter_map(|(lowest, (&doomed, &cancels))| lowest.filter(|_| !doomed && !cancels))
        .collect();
    certified.sort_unstable();
    (u, certified)
}

/// Each of `n` vertices' coupled component, lone and dead ones sharing the label past the last.
fn component_of<T: Real, I: Index>(n: usize, components: &Components<I, T>) -> Vec<I> {
    let coupled = components.coupled.len();
    let mut component = vec![I::from_index(coupled); n];
    for k in 0..coupled {
        let vertices = components.component(k).iter();
        vertices.for_each(|v| component[v.index()] = I::from_index(k));
    }
    component
}

/// Each vertex's coupled component, and whether a column has just one nonzero end in it.
fn one_ended<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    components: &Components<I, T>,
) -> (Vec<I>, Vec<bool>) {
    let component = component_of(v.n(), components);
    let mut one_ended = vec![false; components.coupled.len() + 1];
    v.for_each_column::<I>(
        #[inline(always)]
        |column| {
            let (a, b) = (component[column.a.index()], component[column.b.index()]);
            let (has_a, has_b) = (column.v_a != T::zero(), column.v_b != T::zero());
            let couples = has_a && has_b && a == b;
            if !(column.zero_weight() || couples) {
                one_ended[a.index()] |= has_a;
                one_ended[b.index()] |= has_b;
            }
        },
    );
    (component, one_ended)
}

/// A column's component when both ends are nonzero in it.
fn coupling<T: Real, I: Index>(column: &Column<T, I>, component: &[I]) -> Option<usize> {
    let c = component[column.a.index()];
    let couples = !column.zero_weight()
        && column.v_a != T::zero()
        && column.v_b != T::zero()
        && component[column.b.index()] == c;
    couples.then_some(c.index())
}

/// `u_b / u_a` across a link from `b` up to `a`, undivided: reversing swaps it exactly, and a closing cycle compares its halves.
pub(in crate::sgdd) struct Ratio<P> {
    num: P,
    den: P,
}

impl<P: Into<f64>> Ratio<P> {
    fn agrees(self, tolerance: f64) -> bool {
        let (num, den): (f64, f64) = (self.num.into(), self.den.into());
        let (num, den) = (num.abs(), den.abs());
        (num - den).abs() <= tolerance * num.max(den)
    }
}

impl From<Ratio<f64>> for f64 {
    fn from(r: Ratio<f64>) -> Self {
        r.num / r.den
    }
}

impl Potential for f64 {
    const ROOT: Self = 1.0;
    type Link = Ratio<Self>;
    fn then(self, up: Self) -> Self {
        self * up
    }
    fn reversed(Ratio { num, den }: Ratio<Self>) -> Ratio<Self> {
        Ratio { num: den, den: num }
    }
}

/// Below it an operation's own rounding may underflow, so FMA no longer recovers it.
const TRACKED_FLOOR: f64 = f64::MIN_POSITIVE / f64::EPSILON;

/// A ratio of `u` as `f64` computes it, and its rounding to first order, `value = exact·(1 + rounding)`: FMA recovers each operation's own, `NaN` once one may have underflowed.
#[derive(Clone, Copy)]
struct Tracked {
    value: f64,
    rounding: f64,
}

impl From<f64> for Tracked {
    fn from(value: f64) -> Self {
        let rounding = 0.0;
        Self { value, rounding }
    }
}

impl From<Tracked> for f64 {
    fn from(x: Tracked) -> Self {
        x.value
    }
}

impl From<Ratio<Tracked>> for Tracked {
    fn from(Ratio { num, den }: Ratio<Tracked>) -> Self {
        let value = num.value / den.value;
        let own = match value.abs().min(num.value.abs()) >= TRACKED_FLOOR {
            true => value.mul_add(den.value, -num.value) / num.value,
            false => f64::NAN,
        };
        let rounding = num.rounding - den.rounding + own;
        Self { value, rounding }
    }
}

impl Potential for Tracked {
    const ROOT: Self = Self {
        value: 1.0,
        rounding: 0.0,
    };
    type Link = Ratio<Self>;
    fn then(self, up: Self) -> Self {
        let value = self.value * up.value;
        let own = match value.abs() >= TRACKED_FLOOR {
            true => -self.value.mul_add(up.value, -value) / value,
            false => f64::NAN,
        };
        let rounding = self.rounding + up.rounding + own;
        Self { value, rounding }
    }
    fn reversed(Ratio { num, den }: Ratio<Self>) -> Ratio<Self> {
        Ratio { num: den, den: num }
    }
}

/// Joins `u_b = k·u_a` in a forest whose potentials are `u_child / u_parent`: whether the signs of a cycle agree too, `None` on one whose magnitudes miss by more than `tolerance`, relative, or compared outside `f64`'s normal range, or a link leaving the finite nonzero one.
fn join<I: Index, P>(
    forest: &mut Forest<I, P>,
    a: usize,
    b: usize,
    k: P,
    tolerance: f64,
) -> Option<bool>
where
    P: Potential<Link = Ratio<P>> + Into<f64>,
{
    let ((ra, xa), (rb, xb)) = (forest.find(a), forest.find(b));
    // `u_rb / u_ra = k·xa/xb`.
    let num = k.then(xa);
    let ratio = Ratio { num, den: xb };
    if ra == rb {
        // Else `∞ ≤ tolerance·∞` or `0 ≤ 0` would pass, or a subnormal short of digits. An exact cycle met there is refused too, so past 300 decades the column order can decide.
        let normal = |x: P| x.into().is_normal();
        let signs_agree = (num.into() > 0.0) == (xb.into() > 0.0);
        return ([k, xa, num, xb].into_iter().all(normal) && ratio.agrees(tolerance))
            .then_some(signs_agree);
    }
    let (_, stored) = forest.link(ra, rb, ratio);
    let stored: f64 = stored.into();
    (stored.is_finite() && stored != 0.0).then_some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether every link `u_b/u_a = num/den` joins, the last closing a cycle.
    fn closes(links: &[(usize, usize, f64, f64)]) -> bool {
        let mut forest = Forest::<u32, f64>::new(4);
        (links.iter()).all(|&(a, b, num, den)| {
            let tolerance = f64::EPSILON.sqrt();
            join(&mut forest, a, b, Ratio { num, den }.into(), tolerance).is_some()
        })
    }

    /// `2^e`, normal.
    fn two(e: i32) -> f64 {
        2f64.powi(e)
    }

    /// No cycle here has a null vector, but each closes in `f64` once a ratio leaves its normal range.
    #[test]
    fn a_ratio_past_the_normal_range_closes_no_cycle() {
        let k_overflows = [(0, 1, 1.0, 1.0), (0, 1, two(600), two(-600))];
        // `u_3/u_0 = 2^1200` along the path, against the last column's 1.
        let far_overflows = [
            (0, 1, 1.0, 1.0),
            (2, 3, two(600), 1.0),
            (0, 2, two(600), 1.0),
            (1, 3, 1.0, 1.0),
        ];
        // `2^-1200` against `2^-1300`.
        let both_vanish = [
            (0, 1, two(-600), 1.0),
            (2, 3, two(-600), 1.0),
            (0, 2, two(-600), 1.0),
            (1, 3, two(-700), 1.0),
        ];
        // `2^-1060` against `2^-1060 (1 + 2^-20)`.
        let subnormal = [
            (0, 1, two(-560), two(500)),
            (0, 1, two(-560) * (1.0 + two(-20)), two(500)),
        ];
        assert!(!closes(&k_overflows), "k overflows");
        assert!(!closes(&far_overflows), "x_b overflows");
        assert!(!closes(&both_vanish), "k·x_a and x_b vanish");
        assert!(!closes(&subnormal), "k is subnormal");
    }
}
