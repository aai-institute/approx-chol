//! The scales of a small block short of dominance, solved for directly where a larger one's are iterated.

use num_traits::PrimInt;

use super::gram::Settling;
use super::{out_of_range, Folded, RowSurplus};
use crate::input::FactorWidth2;
use crate::sgdd::block::{Balance, Grounding, IrreducibleBlock};
use crate::sgdd::decomposition::Cut;
use crate::sgdd::scaling::{centre, Scaling};
use crate::storage::OffDiagonal;
use crate::{in_range, narrow, widen, BuildError, Index, Real, Stage};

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

    /// `M` scaled on by its flow-free scales, and grounded on its `ε·M1` there, both in `block`; where that leaves `T`'s range, as its rows say.
    fn flow_free(self, block: &[Vertex]) -> Result<IrreducibleBlock<T, I>, BuildError> {
        let n = block.len();
        let scales: Vec<T> = block.iter().map(|v| narrow(v.y)).collect();
        let positive = scales.iter().all(|&s| s > T::zero() && in_range(s));
        let Some((m, _)) = positive.then(|| self.m.rescaled(&scales)).flatten() else {
            let band = self.band();
            return self.on_perron_vector(band, &RowSurplus);
        };
        // A miss rounds by some `nε` of its column's ends, so its energy by the square of that.
        let trace: f64 = (self.rows.diagonal.iter().zip(block))
            .map(|(&d, v)| widen(T::epsilon()) * v.y * widen(d) * v.y)
            .sum();
        let rounding = (4.0 * n as f64 * f64::EPSILON).powi(2) * trace;
        let grounding = match self.balance {
            Balance::Balanced if block.iter().map(|v| v.surplus).sum::<f64>() <= rounding => {
                Grounding::ungrounded()
            }
            balance => {
                let surplus = (block.iter()).map(|v| narrow(v.surplus / widen(T::epsilon())));
                let of = Grounding::of(surplus.collect());
                match of.kept(None) {
                    Err(_) if balance == Balance::Frustrated => Grounding::ungrounded(),
                    kept => kept.map_err(|i| out_of_range(self.m.vertices(), i))?,
                }
            }
        };
        Ok(m.block(self.balance, grounding, self.vector, 0.0))
    }
}

/// What the columns with ends `i < j` in a small block add up to, in the list of `i`'s.
struct Coupling {
    /// `j`'s slot.
    to: usize,
    next: usize,
    /// `Σ u_i²`.
    low: f64,
    /// `Σ u_j²`.
    high: f64,
    /// `Σ |u_i u_j|` of the columns of either sign.
    products: [f64; 2],
}

/// Ends a list of couplings.
const NONE: usize = usize::MAX;

/// A vertex of a small block.
struct Vertex {
    block: usize,
    slot: usize,
    /// Its first coupling to a later vertex.
    first: usize,
    /// Its scale in `M`, and what the flow-free scales add to it.
    scale: f64,
    y: f64,
    /// `ε·(M1)_i`.
    surplus: f64,
}

/// The small blocks' couplings, each stored once.
#[derive(Default)]
struct Couplings(Vec<Coupling>);

impl Couplings {
    fn of(&self, vertex: &Vertex) -> impl Iterator<Item = &Coupling> + Clone {
        let next = |c: &&Coupling| self.0.get(c.next);
        std::iter::successors(self.0.get(vertex.first), next)
    }

    fn between(&mut self, low: &mut Vertex, to: usize) -> &mut Coupling {
        let mut at = low.first;
        while at != NONE && self.0[at].to != to {
            at = self.0[at].next;
        }
        if at == NONE {
            at = self.0.len();
            self.0.push(Coupling {
                to,
                next: std::mem::replace(&mut low.first, at),
                low: 0.0,
                high: 0.0,
                products: [0.0; 2],
            });
        }
        &mut self.0[at]
    }

    /// The `y > 0`, to a factor, that leaves every vertex of `block` a flow `Σ (y_i² u_i² − y_j² u_j²)` of 0 over its couplings: `y²` is the stationary measure of the Markov chain that leaves `i` for `j` at rate `Σ u_i²`, which a connected block has, eliminated without a subtraction, so right in every entry (Grassmann, Taksar and Heyman 1985).
    fn flow_free(&self, block: &[Vertex], eliminated: usize) -> Vec<f64> {
        let (stars, kept) = block.split_at(eliminated);
        let k = kept.len();
        // Its diagonal is written and never read.
        let mut rate = vec![0.0f64; k * k];
        for (i, vertex) in kept.iter().enumerate() {
            for c in self.of(vertex) {
                let j = c.to - eliminated;
                (rate[i * k + j], rate[j * k + i]) = (c.low, c.high);
            }
        }
        let leaves = |star: &Vertex| self.of(star).map(|c| c.low).sum::<f64>();
        for star in stars {
            let out = leaves(star);
            for from in self.of(star) {
                for to in self.of(star) {
                    rate[(from.to - eliminated) * k + to.to - eliminated] +=
                        from.high / out * to.low;
                }
            }
        }
        for l in (1..k).rev() {
            let (rest, last) = rate.split_at_mut(l * k);
            let out: f64 = last[..l].iter().sum();
            for row in rest.chunks_exact_mut(k) {
                row[l] /= out;
                let share = row[l];
                for (to, last) in row[..l].iter_mut().zip(&*last) {
                    *to += share * last;
                }
            }
        }
        let mut measure = vec![1.0f64; k];
        for l in 1..k {
            measure[l] = (0..l).map(|i| measure[i] * rate[i * k + l]).sum();
        }
        let stars = stars.iter().map(|star| {
            let into = |c: &Coupling| c.high * measure[c.to - eliminated];
            self.of(star).map(into).sum::<f64>() / leaves(star)
        });
        (stars.chain(measure.iter().copied()))
            .map(f64::sqrt)
            .collect()
    }

    /// Adds to the surplus of `block`, as `ε s`, what columns of one coupling cancel of each other.
    fn add_cancelled(&self, block: &mut [Vertex], epsilon: f64) {
        for i in 0..block.len() {
            let mut at = block[i].first;
            while let Some(c) = self.0.get(at) {
                let cancelled = 2.0 * c.products[0].min(c.products[1]);
                let surplus = epsilon * cancelled * block[i].y * block[c.to].y;
                block[i].surplus += surplus;
                block[c.to].surplus += surplus;
                at = c.next;
            }
        }
    }
}

/// Each small block that needs a scaling settled on its flow-free scales: every row's flow, `Σ (u_a² − u_b²)/2` over its columns' ends `u`, is 0. A row's surplus is `Σ |u_a| (|u_a| − |u_b|)`, half its columns' energy and that flow, so there it is squares alone: `Σ (|u_a| − |u_b|)²/2`, what one-ended columns state, and what columns cancel of each other. None is a deficit to clamp, and no ground has to be told from rounding.
pub(super) fn settle_small<'p, T: Real, J: PrimInt, I: Index>(
    v: FactorWidth2<'_, T, J>,
    settling: Cut<'p, I, T, Settling<'p, T, I>>,
    stage: Stage<'_>,
) -> Result<Cut<'p, I, T, Settling<'p, T, I>>, BuildError> {
    let small = |block: &Settling<'p, T, I>| matches!(block, Settling::Pending(folded) if folded.is_small());
    if !settling.blocks().iter().any(small) {
        return Ok(settling);
    }
    stage.check()?;
    let mut place = vec![I::max_value(); v.n()];
    let (mut vertices, mut couplings) = (Vec::new(), Couplings::default());
    for (at, block) in (settling.blocks().iter().enumerate()).filter(|(_, block)| small(block)) {
        let Settling::Pending(folded) = block else {
            continue;
        };
        for (slot, vertex) in folded.m.vertices().iter().enumerate() {
            place[vertex.index()] = I::from_index(vertices.len());
            vertices.push(Vertex {
                block: at,
                slot,
                first: NONE,
                scale: widen(folded.m.factor(slot)),
                y: 1.0,
                surplus: 0.0,
            });
        }
    }
    let end = |vertices: &[Vertex], i: I, v_i: T| match place[i.index()] {
        p if p == I::max_value() || v_i == T::zero() => None,
        p => Some((p.index(), vertices[p.index()].scale * widen(v_i))),
    };
    // Coupled, a column's ends are in one block; two that cancel exactly may couple none.
    let coupled = |vertices: &[Vertex], i: usize, j: usize| vertices[i].block == vertices[j].block;
    v.for_each_column::<I>(|column| {
        let ends = (
            end(&vertices, column.a, column.v_a),
            end(&vertices, column.b, column.v_b),
        );
        let (Some(a), Some(b)) = ends else {
            return;
        };
        if !coupled(&vertices, a.0, b.0) {
            return;
        }
        let ((i, u_i), (j, u_j)) = if vertices[a.0].slot < vertices[b.0].slot {
            (a, b)
        } else {
            (b, a)
        };
        let to = vertices[j].slot;
        let cell = couplings.between(&mut vertices[i], to);
        cell.low += column.bilinear(u_i, u_i);
        cell.high += column.bilinear(u_j, u_j);
        cell.products[usize::from((u_i > 0.0) == (u_j > 0.0))] += column.bilinear(u_i, u_j).abs();
    });
    stage.check()?;
    for block in vertices.chunk_by_mut(|a, b| a.block == b.block) {
        let Settling::Pending(folded) = &settling.blocks()[block[0].block] else {
            continue;
        };
        let mut y = couplings.flow_free(block, folded.eliminated());
        centre(&mut y, &folded.rows.diagonal);
        for (vertex, y) in block.iter_mut().zip(y) {
            (vertex.scale, vertex.y) = (vertex.scale * y, y);
        }
    }
    let epsilon = widen(T::epsilon());
    v.for_each_column::<I>(|column| {
        let ends = (
            end(&vertices, column.a, column.v_a),
            end(&vertices, column.b, column.v_b),
        );
        match ends {
            (Some((a, u_a)), Some((b, u_b))) if coupled(&vertices, a, b) => {
                let miss = u_a.abs() - u_b.abs();
                let half = column.bilinear(epsilon * miss, miss) / 2.0;
                vertices[a].surplus += half;
                vertices[b].surplus += half;
            }
            (a, b) => {
                for (i, u) in [a, b].into_iter().flatten() {
                    vertices[i].surplus += column.bilinear(epsilon * u, u);
                }
            }
        }
    });
    let mut solved = vertices.chunk_by_mut(|a, b| a.block == b.block);
    settling.try_map(|_, block| match block {
        Settling::Pending(folded) if folded.is_small() => {
            let block = solved.next().expect("one a small block");
            couplings.add_cancelled(block, epsilon);
            (stage.block(block.len(), |_| folded.flow_free(block))).map(Settling::Settled)
        }
        other => Ok(other),
    })
}
