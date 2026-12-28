//! The scales of a small block short of dominance, solved for where a larger one's are iterated.

use num_traits::PrimInt;

use super::gram::Settling;
use super::Folded;
use crate::input::{Column, FactorWidth2};
use crate::sgdd::decomposition::Cut;
use crate::sgdd::scaling::{null_scaling, Scaling};
use crate::storage::OffDiagonal;
use crate::{widen, BuildError, Index, Real, Stage};

/// The most vertices a small block keeps, those an exact factor eliminates first aside: as many as one takes by default.
const SMALL: usize = 24;

impl<T: Real, I: Index> Folded<'_, T, I> {
    /// Its leading vertices, coupled to the others alone.
    fn eliminated(&self) -> usize {
        match self.m.off_diagonal() {
            OffDiagonal::Bipartite(cross) => cross.n_rows(),
            OffDiagonal::General(_) => 0,
        }
    }

    pub(super) fn is_small(&self) -> bool {
        matches!(self.vector, Scaling::PerronVector { .. })
            && self.m.vertices().len() - self.eliminated() <= SMALL
    }
}

/// Puts each small block that needs a scaling on its flow-free scales: those where every row's flow, `Σ (u_a² − u_b²)` over its columns' ends `u`, is 0.
pub(super) fn flow_free<'p, T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    settling: Cut<'p, I, T, Settling<'p, T, I>>,
    stage: Stage<'_>,
) -> Result<Cut<'p, I, T, Settling<'p, T, I>>, BuildError> {
    let small = || settling.blocks().iter().filter_map(|block| block.small());
    if small().next().is_none() {
        return Ok(settling);
    }
    stage.check()?;
    let mut blocks: Vec<Couplings> = small().map(Couplings::new).collect();
    // By vertex, its small block and slot there.
    let mut place = vec![(usize::MAX, 0); v.n()];
    for (block, folded) in small().enumerate() {
        for (slot, vertex) in folded.m.vertices().iter().enumerate() {
            place[vertex.index()] = (block, slot);
        }
    }
    v.for_each_column::<I>(|column| {
        let ((block, a), (other, b)) = (place[column.a.index()], place[column.b.index()]);
        // Columns between two blocks cancel exactly, and couple neither.
        if block == other && block != usize::MAX {
            blocks[block].add(&column, a, b);
        }
    });
    drop(place);
    let mut blocks = blocks.into_iter();
    settling.try_map(|_, block| match block {
        Settling::Pending(folded) if folded.is_small() => {
            Ok(blocks.next().expect("one a small block").settle(folded))
        }
        other => Ok(other),
    })
}

/// What a pass over `V` reads of a block on its flow-free scales.
pub(super) struct FlowFree {
    /// Its scales in `f64`: `T`'s rounding would leave the rows a flow.
    pub(super) factors: Vec<f64>,
    /// The surplus of each row that columns of one coupling state as they cancel.
    pub(super) cancelled: Vec<f64>,
}

/// What the columns that couple a vertex `i` to a later one, `to`, add up to, `u` their scaled ends.
struct Coupling {
    to: usize,
    /// `Σ u_i²`.
    out: f64,
    /// `Σ u_to²`.
    back: f64,
    /// `Σ |u_i u_to|` of the columns of either sign.
    products: [f64; 2],
}

/// A small block's couplings.
struct Couplings {
    factors: Vec<f64>,
    eliminated: usize,
    /// Each vertex's to later ones: an eliminated vertex's are all it has.
    later: Vec<Vec<Coupling>>,
}

impl Couplings {
    fn new<T: Real, I: Index>(folded: &Folded<'_, T, I>) -> Self {
        let n = folded.m.vertices().len();
        Self {
            factors: (0..n).map(|slot| widen(folded.m.factor(slot))).collect(),
            eliminated: folded.eliminated(),
            later: (0..n).map(|_| Vec::new()).collect(),
        }
    }

    /// Adds a column with ends `a` and `b`, unless it is one-ended.
    fn add<T: Real, I: Index>(&mut self, column: &Column<T, I>, a: usize, b: usize) {
        if column.v_a == T::zero() || column.v_b == T::zero() {
            return;
        }
        let a = (a, self.factors[a] * widen(column.v_a));
        let b = (b, self.factors[b] * widen(column.v_b));
        let ((i, u_i), (to, u_to)) = if a.0 < b.0 { (a, b) } else { (b, a) };
        let later = &mut self.later[i];
        let at = later.iter().position(|c| c.to == to).unwrap_or_else(|| {
            later.push(Coupling {
                to,
                out: 0.0,
                back: 0.0,
                products: [0.0; 2],
            });
            later.len() - 1
        });
        let coupling = &mut later[at];
        coupling.out += column.bilinear(u_i, u_i);
        coupling.back += column.bilinear(u_to, u_to);
        let same_sign = (u_i > 0.0) == (u_to > 0.0);
        coupling.products[usize::from(same_sign)] += column.bilinear(u_i, u_to).abs();
    }

    /// `folded` on its flow-free scales, or as it is where those leave `T`'s range.
    fn settle<'p, T: Real, I: Index>(self, folded: Folded<'p, T, I>) -> Settling<'p, T, I> {
        let mut y = self.scales();
        let scaled = null_scaling(y.iter().copied(), &folded.rows.diagonal)
            .and_then(|(scales, _)| Some((folded.rescaled(&scales, folded.vector)?, scales[0])));
        let Some((folded, first)) = scaled else {
            return Settling::Pending(folded);
        };
        let unit = widen(first) / y[0];
        y.iter_mut().for_each(|y| *y *= unit);
        let cancelled = self.cancelled(&y);
        let factors = self.factors.iter().zip(&y).map(|(f, y)| f * y).collect();
        Settling::FlowFree(folded, FlowFree { factors, cancelled })
    }

    /// The flow-free scales `y`, to a factor: `y²` is the stationary measure of the Markov chain that leaves `i` for `j` at rate `Σ u_i²`.
    fn scales(&self) -> Vec<f64> {
        let (eliminated, kept) = self.later.split_at(self.eliminated);
        let (k, slot) = (kept.len(), |c: &Coupling| c.to - self.eliminated);
        let mut rate = vec![0.0; k * k];
        for (i, later) in kept.iter().enumerate() {
            for c in later {
                rate[i * k + slot(c)] = c.out;
                rate[slot(c) * k + i] = c.back;
            }
        }
        // A step into an eliminated vertex goes on to one of its others.
        let leaves = |star: &[Coupling]| star.iter().map(|c| c.out).sum::<f64>();
        for star in eliminated {
            for from in star {
                let share = from.back / leaves(star);
                for to in star {
                    rate[slot(from) * k + slot(to)] += share * to.out;
                }
            }
        }
        let kept = stationary(rate, k);
        let arrives = |star: &[Coupling]| star.iter().map(|c| kept[slot(c)] * c.back).sum::<f64>();
        let eliminated = eliminated.iter().map(|star| arrives(star) / leaves(star));
        (eliminated.chain(kept.iter().copied()))
            .map(f64::sqrt)
            .collect()
    }

    /// What columns of one coupling cancel of each other on the scales `y`, a surplus at both its ends.
    fn cancelled(&self, y: &[f64]) -> Vec<f64> {
        let mut cancelled = vec![0.0; y.len()];
        for (i, later) in self.later.iter().enumerate() {
            for c in later {
                let least = c.products[0].min(c.products[1]);
                let both = 2.0 * least * y[i] * y[c.to];
                cancelled[i] += both;
                cancelled[c.to] += both;
            }
        }
        cancelled
    }
}

/// The stationary measure, to a factor, of the connected chain that leaves `i` for `j` at `rate[i * k + j]`, whose diagonal is ignored: states are eliminated from the last without a subtraction, so each entry is right (Grassmann, Taksar and Heyman 1985).
fn stationary(mut rate: Vec<f64>, k: usize) -> Vec<f64> {
    for last in (1..k).rev() {
        let (earlier, row) = rate.split_at_mut(last * k);
        let row = &row[..last];
        let leaves: f64 = row.iter().sum();
        for from in earlier.chunks_exact_mut(k) {
            from[last] /= leaves;
            let share = from[last];
            for (to, rate) in from.iter_mut().zip(row) {
                *to += share * rate;
            }
        }
    }
    let mut measure = vec![1.0; k];
    for j in 1..k {
        measure[j] = (0..j).map(|i| measure[i] * rate[i * k + j]).sum();
    }
    measure
}
