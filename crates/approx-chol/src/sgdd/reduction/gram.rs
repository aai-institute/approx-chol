use std::cell::LazyCell;
use std::sync::OnceLock;

use num_traits::PrimInt;

use super::{out_of_range, rows_where, within_band, Folded, RowSurplus, Settling, Surplus};
use crate::input::{Column, FactorWidth2};
use crate::sgdd::block::{Balance, Grounding, IrreducibleBlock};
use crate::sgdd::decomposition::{assemble_values, Cut, Onto, SymmetricBlock};
use crate::sgdd::forest::{Forest, Potential};
use crate::sgdd::scaling::{self, Scaling, ScalingPolicy, RATIO_BAND};
use crate::sgdd::{Components, Reduced};
use crate::storage::OffDiagonal;
use crate::{in_range, narrow, widen, BuildError, Index, Real, Stage};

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
            // Each stored cell has a column, so two ends: more, and some column shares its cell or couples nothing, and may state a ground. Without, a scan that says so costs less than the pass.
            let grounds = |folded: &Folded<'_, T, I>| {
                let (component, ends) =
                    counted.get_or_init(|| column_ends::<T, J, I>(v, components));
                let c = component[folded.m.vertices()[0].index()];
                ends[c.index()] > 2 * folded.m.off_diagonal().nnz()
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
                .and_then(|block| {
                    let Settling::Pending(mut folded) = block else {
                        return Ok(block);
                    };
                    // Clamped as it was within the policy's slack, where its null vector may scale it exactly (#296).
                    if matches!(folded.vector, Scaling::Identity) && folded.clamped > 0.0 {
                        if let Some(scales) =
                            null(folded.balance, folded.m.vertices(), &folded.rows.diagonal)
                        {
                            folded = folded.nearer(scales);
                        }
                    }
                    // The pass looks up a cell a column: at ten columns a cell, it took over 90% of a build.
                    if folded.balance == Balance::Frustrated
                        && (folded.past_rows().is_some_and(|mut past| past.all(|p| p))
                            || !grounds(&folded))
                    {
                        return folded.frustrated(&RowSurplus).map(Settling::Settled);
                    }
                    // Not held to the pass over `V`: degrees are counted again where a band needs them.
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
/// Summed from `V`'s columns, with the grounds they state and the components whose cycles `V` certifies.
struct GramSurplus<'a, I, F> {
    /// Each row's `(M1)_i`.
    surplus: &'a [f64],
    /// Each row's ground stated by columns that do not couple: one-ended, or cancelling others of their cell.
    stated: &'a [f64],
    /// Sorted lowest vertices of certified components, built on first use.
    certified: &'a LazyCell<Vec<I>, F>,
}

impl<T: Real, I: Index, F: FnOnce() -> Vec<I>> Surplus<T, I> for GramSurplus<'_, I, F> {
    fn residues<'a>(
        &'a self,
        folded: &'a Folded<'_, T, I>,
    ) -> impl Iterator<Item = f64> + Clone + 'a {
        (folded.m.vertices().iter()).map(|v| self.surplus[v.index()])
    }

    fn stated(&self, folded: &Folded<'_, T, I>) -> Option<Box<[bool]>> {
        let stated = (folded.m.vertices().iter()).map(|v| self.stated[v.index()]);
        let diagonal = folded.rows.diagonal.iter().map(|&d| widen(d));
        // A stated ground sums without cancellation: the band of no entry, whatever scales the block.
        let past =
            Scaling::Identity.past_band(widen(T::epsilon()), stated, diagonal, (0, |_| 0))?;
        rows_where(folded.rows.diagonal.len(), past.map(|ratio| ratio > 0.0))
    }

    fn states(&self, folded: &Folded<'_, T, I>, i: usize) -> f64 {
        let v = folded.m.vertices()[i].index();
        let (stated, surplus) = (self.stated[v], self.surplus[v]);
        // What coupling columns take from it is their rounding within the band of no entry, else real.
        let band = RATIO_BAND * widen(T::epsilon()) * widen(folded.rows.diagonal[i]);
        match stated - surplus <= band {
            true => stated,
            false => surplus.clamp(0.0, stated),
        }
    }

    fn certifies(&self, vertices: &[I]) -> bool {
        (vertices.iter().min()).is_some_and(|v| self.certified.binary_search(v).is_ok())
    }

    // Every rounded surplus ≤ 0 leaves nothing to ground: out of band, only past degree ~2·10⁸ (#299).
    fn grounds(&self, folded: &Folded<'_, T, I>) -> Grounding<T> {
        grounding(self.surplus, folded.m.vertices())
    }
}

/// The grounds of the block on `vertices`, each entry of `by_vertex` clamped at zero.
fn grounding<T: Real, I: Index>(by_vertex: &[f64], vertices: &[I]) -> Grounding<T> {
    let at = |v: &I| narrow(by_vertex[v.index()].max(0.0));
    Grounding::of(vertices.iter().map(at).collect())
}

impl<T: Real, I: Index> Folded<'_, T, I> {
    /// `M` on its null vector, along which a column that couples has only the energy of its cycle's miss, a share `ε` of its own at most: `M1` is what the others state, sums of squares with no rounding to tell from a ground. The rows' residues are not read: a miss puts a surplus and a deficit there far past its energy. `M` floats on a certificate, in the singular band where no stated ground is past the rounding of its row's diagonal.
    fn on_null_vector(
        mut self,
        (ones, trace): (f64, f64),
        gram: &GramSurplus<'_, I, impl FnOnce() -> Vec<I>>,
        rho: &LazyCell<Vec<f64>, impl FnOnce() -> Vec<f64>>,
    ) -> Result<IrreducibleBlock<T, I>, BuildError> {
        // `u`'s rounding, ~1e-14 on a 10⁵ ring, moves no row past a wider `ε`'s band.
        let clamped = match self.clamped > 0.0 && widen(T::epsilon()) == f64::EPSILON {
            true => self.clamped_past_rounding(rho),
            false => self.clamped,
        };
        self.degrees.take();
        let past = gram.stated(&self);
        // Columns that cancel others of their cell refute a singular block, unless all state less than `tr M` rounds by.
        let floats = past.is_none()
            && match Surplus::<T, I>::certifies(gram, self.m.vertices()) {
                true => within_band::<T>(ones, trace),
                false => ones <= widen(T::epsilon()) * trace,
            };
        let grounding = match floats {
            true => Grounding::ungrounded(),
            false => grounding(gram.stated, self.m.vertices()),
        };
        // Below the range floor a ground past rounding is an error, any other is dropped.
        let lost = |i: usize| !grounding.edge(i).is_none_or(in_range);
        if let Some(i) = past.and_then(|past| (0..past.len()).position(|i| past[i] && lost(i))) {
            return Err(out_of_range(self.m.vertices(), i));
        }
        let grounding = (grounding.kept(None)).map_err(|i| out_of_range(self.m.vertices(), i))?;
        Ok((self.m).block(Balance::Balanced, grounding, self.vector, clamped))
    }
}

/// Each block in turn, the pending ones on one pass over `V`'s columns, which none takes when none is pending: a balanced one by [`Folded::settle`], or [`Folded::on_null_vector`] where that scales it, a frustrated one by [`Folded::frustrated`]. `stage` may stop it before that pass and before a settle, as [`Stage::block`](crate::Stage::block) checks, and counts each folded block once it settles.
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
    // A frustrated block's entries, each vertex's place in its block, to look up the cell of a column, and whether its row is past its band, where no stated ground is read.
    let mut frustrated = vec![None; blocks.len()];
    let (mut slots, mut past) = (Vec::new(), Vec::new());
    for (c, block) in blocks.iter().enumerate() {
        let Settling::Pending(folded) = block else {
            continue;
        };
        let block = &folded.m;
        if folded.balance == Balance::Frustrated {
            frustrated[c] = Some(block.off_diagonal());
            slots.resize(n, I::zero());
            past.resize(n, false);
            for (slot, vertex) in block.vertices().iter().enumerate() {
                slots[vertex.index()] = I::from_index(slot);
            }
            for (row, vertex) in (folded.past_rows().into_iter().flatten()).zip(block.vertices()) {
                past[vertex.index()] = row;
            }
        }
        for (slot, vertex) in block.vertices().iter().enumerate() {
            block_of[vertex.index()] = I::from_index(c);
            factor[vertex.index()] = widen(block.factor(slot));
        }
    }
    let mut surplus = vec![0.0f64; n];
    // Data, not a cancelling row sum.
    let mut stated = vec![0.0f64; n];
    // `ε·1ᵀM1` and `ε·tr M` per block, a frustrated one's unused.
    let (mut ones, mut trace) = (vec![0.0f64; blocks.len()], vec![0.0f64; blocks.len()]);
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
                        // Folded where its cell is positive, so that a column with its cell's sign couples.
                        let cell =
                            |m: &OffDiagonal<T, I>| m.between(slots[a].index(), slots[b].index());
                        let u_b = match frustrated[c] {
                            Some(_) if past[a] && past[b] => return,
                            Some(m) if cell(m).is_some_and(|cell| cell > T::zero()) => -u_b,
                            _ => u_b,
                        };
                        let p = u_a + u_b;
                        let (s_a, s_b) = (w(u_a, p), w(u_b, p));
                        surplus[a] += s_a;
                        surplus[b] += s_b;
                        // Folded ends couple with opposite signs: with one sign, a column cancels others of its cell and states a ground at both (#695).
                        if (u_a > 0.0) == (u_b > 0.0) {
                            stated[a] += s_a;
                            stated[b] += s_b;
                        }
                        ones[c] += w(epsilon * p, p);
                        trace[c] += w(epsilon * u_a, u_a) + w(epsilon * u_b, u_b);
                    }
                    // One-ended, a column states a ground of its end's own square.
                    (a, b) => {
                        for (i, c, u) in [a, b].into_iter().flatten() {
                            surplus[i] += w(u, u);
                            stated[i] += w(u, u);
                            ones[c] += w(epsilon * u, u);
                            trace[c] += w(epsilon * u, u);
                        }
                    }
                }
            },
        );
    }
    drop((block_of, factor, slots, past));
    // `|u_i·p| ≤ (u_i² + p²)/2`: a running sum past `f64::MAX` puts `m_ii` or `1ᵀM1` past range.
    let in_range = |&s: &f64| s.is_finite() && narrow::<T>(s.max(0.0)).is_finite();
    if let Some(vertex) = surplus.iter().position(|s| !in_range(s)) {
        return Err(BuildError::OutOfRange { vertex });
    }
    let gram = GramSurplus {
        surplus: &surplus,
        stated: &stated,
        certified,
    };
    settling.try_map(|c, block| match block {
        Settling::Pending(folded) => stage.block(folded.m.vertices().len(), |_| {
            let band = (ones[c], trace[c]);
            match (folded.balance, folded.vector) {
                (Balance::Balanced, Scaling::NullVector) => folded.on_null_vector(band, &gram, rho),
                (Balance::Balanced, _) => folded.settle(band, &gram),
                (Balance::Frustrated, _) => folded.frustrated(&gram),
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

/// Each vertex's coupled component, and per component how many nonzero ends columns have in it.
fn column_ends<T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    components: &Components<I, T>,
) -> (Vec<I>, Vec<usize>) {
    let component = component_of(v.n(), components);
    let mut ends = vec![0; components.coupled.len() + 1];
    v.for_each_column::<I>(
        #[inline(always)]
        |column| {
            if !column.zero_weight() {
                ends[component[column.a.index()].index()] += usize::from(column.v_a != T::zero());
                ends[component[column.b.index()].index()] += usize::from(column.v_b != T::zero());
            }
        },
    );
    (component, ends)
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
