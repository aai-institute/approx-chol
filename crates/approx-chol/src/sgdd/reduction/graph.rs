use num_traits::PrimInt;

use crate::input::FactorWidth2;
use crate::sgdd::block::{Balance, Congruent};
use crate::sgdd::decomposition::{assemble_incidence, AdjacencyLayout};
use crate::sgdd::scaling::Scaling;
use crate::sgdd::Reduced;
use crate::{BuildError, Index, Real, Stage};

impl<T: Real, I: Index> Reduced<T, I> {
    /// `V` an incidence matrix, so dominant by shape; across a bipartition it is `e_a + e_b`, summed switched.
    pub(super) fn from_incidence<J: PrimInt + Sync, S: AdjacencyLayout>(
        cells: S,
        v: FactorWidth2<'_, T, J>,
        stage: Stage<'_>,
    ) -> Result<Self, BuildError> {
        let threads = stage.threads();
        let assembled = (stage.scope()).within(crate::Build::Assemble, |_| {
            assemble_incidence(cells, v, threads)
        })?;
        assembled.reduced(stage, |vertices, (off_diagonal, grounding), _| {
            let m = Congruent::incidence(vertices, off_diagonal);
            Ok(m.block(Balance::Balanced, grounding, Scaling::Identity, 0.0))
        })
    }
}
