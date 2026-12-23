mod approximate;
mod dense;

use rand::rngs::Xoshiro256PlusPlus;

use super::clique_tree::Multi;
use super::config::Config;
use super::sdd::{descend, lifted, Layout, Sdd};
use super::sign::{Signed, Unsigned};
use crate::sgdd::FactorTail;
use crate::{Batch, Held, Index, MemStack, Real, Stage};
use approximate::{ApproximateCholesky, CliqueTreeElimination};
use inflight::Interruption;

/// A task's buffers, reused across its blocks by either kernel.
pub(crate) struct Workspace<T, I> {
    elimination: CliqueTreeElimination<T, I>,
    /// The dense kernel's working matrix: allocated per block, it cost 8% of building 2–5 vertex blocks.
    dense: Vec<T>,
}

impl<T: Real, I: Index> Workspace<T, I> {
    pub(super) fn new(copies: Option<Multi>) -> Self {
        Self {
            elimination: CliqueTreeElimination::new(copies),
            dense: Vec::new(),
        }
    }
}

/// The factor of what the elimination leaves; it builds its own Triangular, so its facts come from that matrix.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(remote = "Self")
)]
#[derive(Clone, Debug)]
pub(super) struct Cholesky<T, I> {
    /// The matrix's dimension, a cover's two sheets counted.
    n: usize,
    triangular: Triangular<T, I>,
}

impl<T: Real, I: Index> Cholesky<T, I> {
    /// Dense on `M` as it is, approximate on its SDDM or signed; `tail` is `F` on its vertices, `None` when every `|f|` is `1`.
    pub(super) fn factor(
        m: Sdd<T, I>,
        config: &Config,
        draws: Xoshiro256PlusPlus,
        tail: Option<FactorTail<'_, T>>,
        reused: &mut Workspace<T, I>,
        stage: Stage<'_>,
    ) -> Result<Self, Interruption> {
        let n = m.n();
        let triangular = match m.layout() {
            Layout::Cover => {
                let (steps, pinned) = reused
                    .elimination
                    .eliminate(m, Unsigned, draws, tail, stage)?;
                Triangular::Cover(Box::new(steps), pinned)
            }
            Layout::Like | Layout::Signed if config.dense(n) => {
                let (factor, pinned) = dense::factor(&m, tail, &mut reused.dense, stage)?;
                Triangular::Dense(factor.into(), pinned)
            }
            Layout::Like => {
                let (steps, pinned) = reused
                    .elimination
                    .eliminate(m, Unsigned, draws, tail, stage)?;
                Triangular::Folded(Box::new(steps), pinned)
            }
            Layout::Signed => {
                let ground = I::from_index(n);
                let (steps, _) =
                    (reused.elimination).eliminate(m, Signed { ground }, draws, tail, stage)?;
                Triangular::Signed(Box::new(steps))
            }
        };
        Ok(Self { n, triangular })
    }

    /// Pivots eliminated: every slot but a floating matrix's pinned one.
    pub(super) fn n_steps(&self) -> usize {
        self.n - usize::from(self.triangular.pinned().is_some())
    }

    /// Entries of `L` it stores: the dense packed triangle, explicit zeros included, or the steps'.
    pub(super) fn nnz(&self) -> usize {
        match &self.triangular {
            Triangular::Dense(packed, _) => packed.len(),
            Triangular::Folded(steps, _)
            | Triangular::Cover(steps, _)
            | Triangular::Signed(steps) => steps.nnz(),
        }
    }

    /// Whether it solves a singular Laplacian: one floating sheet.
    pub(super) fn singular(&self) -> bool {
        self.triangular.sheets() == 1 && self.triangular.pinned().is_some()
    }

    /// The vertex an approximate floating factor of one sheet leaves without a pivot; `None` for any other.
    pub(super) fn floating(&self) -> Option<usize> {
        match self.triangular {
            Triangular::Folded(_, pinned) => pinned,
            _ => None,
        }
    }

    /// Its [`floating`](Self::floating) vertex pivoted on `ground`.
    pub(super) fn grounded(mut self, ground: f64) -> Self {
        if let Triangular::Folded(steps, pinned) = &mut self.triangular {
            pinned
                .take()
                .into_iter()
                .for_each(|v| steps.ground(v, ground));
        }
        self
    }

    /// Cells [`solve`](Self::solve) takes: none on one sheet, which substitutes on `x` in place; a cover lifts `x` to rows of their own.
    pub(super) fn scratch_cells(&self) -> usize {
        match self.triangular {
            Triangular::Dense(..) | Triangular::Folded(..) | Triangular::Signed(_) => 0,
            Triangular::Cover(..) => self.n,
        }
    }

    /// Lifts to the sheets, fixes the gauge, substitutes, and descends.
    pub(super) fn solve<V: Batch<T>>(&self, x: &mut [V], stack: &mut MemStack) {
        match &self.triangular {
            Triangular::Dense(factor, pinned) => dense::substitute(factor, *pinned, x),
            Triangular::Folded(steps, pinned) => steps.substitute(x, *pinned),
            Triangular::Signed(steps) => steps.substitute(x, None),
            Triangular::Cover(steps, pinned) => {
                let (mut rows, _) = stack.make_with(self.n, |i| lifted(x, i));
                steps.substitute(&mut rows, *pinned);
                descend(&rows, x);
            }
        }
    }
}

/// The triangular factor: dense on one sheet, or approximate on one, a cover's two, or signed on one; each but the signed with a floating matrix's one slot no pivot eliminates, zeroed between the sweeps.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug)]
enum Triangular<T, I> {
    /// Packed unit lower `L` of `L D Lᵀ`, `D⁻¹` on its diagonal.
    Dense(Box<[T]>, Option<usize>),
    Folded(Box<ApproximateCholesky<T, I>>, Option<usize>),
    Cover(Box<ApproximateCholesky<T, I>>, Option<usize>),
    /// Frustrated `M` eliminated as it is, its shares of either sign; its ground takes what it cancels, so it never floats.
    Signed(Box<ApproximateCholesky<T, I>>),
}

impl<T: Copy, I: Copy> Held for Cholesky<T, I> {
    fn held(&self) -> usize {
        match &self.triangular {
            Triangular::Dense(packed, _) => packed.held(),
            Triangular::Folded(steps, _)
            | Triangular::Cover(steps, _)
            | Triangular::Signed(steps) => steps.held(),
        }
    }
}

impl<T, I> Triangular<T, I> {
    /// A floating matrix's pinned slot; a definite one pivots every slot.
    fn pinned(&self) -> Option<usize> {
        match self {
            Self::Dense(_, pinned) | Self::Folded(_, pinned) | Self::Cover(_, pinned) => *pinned,
            Self::Signed(_) => None,
        }
    }

    /// Copies of each vertex it factors: a dense factor's balance left none but its one sheet.
    fn sheets(&self) -> usize {
        match self {
            Self::Dense(..) | Self::Folded(..) | Self::Signed(_) => 1,
            Self::Cover(..) => 2,
        }
    }
}

#[cfg(feature = "serde")]
checked_serde!(Cholesky);

#[cfg(feature = "serde")]
impl<T: Real, I: Index> Cholesky<T, I> {
    fn checked(self) -> Option<Self> {
        if self.n == 0 {
            return None;
        }
        let pinned = self.triangular.pinned();
        let fits = match &self.triangular {
            Triangular::Dense(dense, _) => dense::fits(dense, self.n_steps()),
            Triangular::Folded(steps, _) | Triangular::Cover(steps, _) => {
                steps.fits::<Unsigned>(self.n, pinned)
            }
            Triangular::Signed(steps) => steps.fits::<Signed<I>>(self.n, None),
        };
        (pinned.is_none_or(|pin| pin < self.n) && fits).then_some(self)
    }

    /// Whether it solves a block of `kept` vertices on its sheets.
    pub(super) fn solves(&self, kept: usize) -> bool {
        Some(self.n) == kept.checked_mul(self.triangular.sheets())
    }
}
