//! `A` assembled from `V`: its cells by layout, beside its diagonal or surplus, cut into components.

mod cells;

use std::borrow::Cow;

use num_traits::PrimInt;

use super::partition::Partition;
use super::{Entries, LonePivot, Partitioned, PrincipalBlocks, RowSums};
use crate::diagonal_in_range;
use crate::input::{FactorWidth2, Side};
use crate::sgdd::block::Grounding;
use crate::sgdd::forest::Forest;
use crate::sgdd::scaling::Scaling;
use crate::sgdd::within_band;
use crate::storage::{OffDiagonal, Rows, UpperAdjacency};
use crate::{narrow, widen, BuildError, Index, Real, Threads};

/// The side each bipartite block's Schur complement is onto; the other is eliminated first.
#[derive(Clone, Copy, Debug)]
pub(in crate::sgdd) enum Onto {
    /// The smaller, the right on a tie, so the larger is eliminated.
    Smaller,
    /// This side.
    Given(Side),
}

/// `V`'s summed cells, cancelled ones dropped.
enum Adjacency<T, I> {
    /// `A`'s strict upper triangle.
    General(UpperAdjacency<T, I>),
    /// Across a bipartition, the biadjacency `C`: rows are `A`'s left vertices.
    Bipartite { c: Rows<T, I>, onto: Onto },
}

impl<T: Real, I: Index> Adjacency<T, I> {
    /// The summed cells and their components, the same under any `threads`; `onto` is read only across a bipartition.
    // Out of line, the Laplacian entry measured 3–4% slower: the same work, laid out worse.
    #[inline(always)]
    fn sum<J: PrimInt + Sync>(
        v: FactorWidth2<'_, T, J>,
        onto: Onto,
        threads: Threads,
    ) -> Result<Partitioned<Self, I>, BuildError> {
        let (a, partition) = match v.n_left() {
            None => {
                let mut sets = Forest::<I, ()>::new(v.n());
                let rows = cells::upper::<T, J, I>(v, |i, j| sets.union(i, j))?;
                let a = Self::General(UpperAdjacency::new(rows));
                (a, sets.into_partition())
            }
            Some(n_left) => {
                let c = cells::cross(v, n_left, threads)?;
                let partition = Partition::of_bipartite(&c);
                (Self::Bipartite { c, onto }, partition)
            }
        };
        Ok(Partitioned { a, partition })
    }

    /// Each vertex's `Σ_j |a_ij|`, read from the summed cells as every `Σ_j |a_ij|` is.
    fn abs_sums(&self) -> Vec<f64> {
        match self {
            Self::General(a) => a.abs_sums(),
            Self::Bipartite { c, .. } => c.abs_sums(c.n_rows()),
        }
    }
}

/// A factor-width-2 `A`, assembled.
pub(in crate::sgdd) struct Assembled<T, I> {
    adjacency: Adjacency<T, I>,
    diagonal: Vec<T>,
}

/// `A = L(C) + diag(σ)`, dominant by shape: no diagonal is stored, each pivot is `Σ_j |c_ij| + σ_i`.
pub(in crate::sgdd) struct Dominant<'a, T: Clone, I> {
    adjacency: Adjacency<T, I>,
    surplus: Option<Cow<'a, [T]>>,
}

/// Each pivot `Σ_j |c_ij| + σ_i`, screened in the assembly's own sums; `A`'s diagonal never stored.
pub(in crate::sgdd) fn assemble_incidence<'a, T: Real, J: PrimInt + Sync, I: Index>(
    v: FactorWidth2<'a, T, J>,
    onto: Onto,
    threads: Threads,
) -> Result<Partitioned<Dominant<'a, T, I>, I>, BuildError> {
    let Partitioned { a, partition } = Adjacency::sum(v, onto, threads)?;
    let abs = a.abs_sums();
    let surplus = v.surplus();
    let s = |i: usize| surplus.map_or(0.0, |s| widen(s[i]));
    if let Some(vertex) = (0..abs.len()).find(|&i| !diagonal_in_range(narrow::<T>(abs[i] + s(i)))) {
        return Err(BuildError::OutOfRange { vertex });
    }
    let surplus = surplus.map(|s| rounded(s, &abs, &partition));
    let a = Dominant {
        adjacency: a,
        surplus,
    };
    Ok(Partitioned { a, partition })
}

/// An `Sddm`'s surplus under `settle`'s rule, decided per component where `s_i` and `Σ_j|c_ij|` are summed: rows past the band of no entry ground and the rest are rounding; with none past, a component floats in the singular band and keeps every `s_i` past it.
fn rounded<'a, T: Real, I: Index>(
    s: &'a [T],
    abs: &[f64],
    partition: &Partition<I>,
) -> Cow<'a, [T]> {
    let epsilon = widen(T::epsilon());
    let mut kept = Cow::Borrowed(s);
    for vertices in partition.components().filter(|vertices| vertices.len() > 1) {
        let surplus = vertices.iter().map(|v| widen(s[v.index()]));
        let diagonal = (vertices.iter().zip(surplus.clone())).map(|(v, s)| s + abs[v.index()]);
        let past = || {
            let (surplus, diagonal) = (surplus.clone(), diagonal.clone());
            Scaling::Identity.past_band(epsilon, surplus, diagonal, (0, |_| 0))
        };
        let floats = || {
            let ones = crate::Sum2::of(vertices, |_, v| epsilon * widen(s[v.index()])).total();
            let rows = crate::Sum2::of(vertices, |_, v| epsilon * abs[v.index()]).total();
            within_band::<T>(ones, ones + rows)
        };
        if past().is_some_and(|mut past| past.any(|ratio| ratio > 0.0)) || floats() {
            let past = past().into_iter().flatten().chain(std::iter::repeat(0.0));
            for (v, ratio) in vertices.iter().zip(past) {
                if ratio == 0.0 && s[v.index()] != T::zero() {
                    kept.to_mut()[v.index()] = T::zero();
                }
            }
        }
    }
    kept
}

/// `A`'s diagonal from `V`, then its cells and their components. The diagonal is each sum as `T` stores it; a nonzero one cast to zero underflowed, so it is out of range.
pub(in crate::sgdd) fn assemble_values<T: Real, J: PrimInt + Sync, I: Index>(
    v: FactorWidth2<'_, T, J>,
    onto: Onto,
    threads: Threads,
) -> Result<Partitioned<Assembled<T, I>, I>, BuildError> {
    let sums = v.diagonal::<I>();
    let Partitioned { a, partition } = Adjacency::sum(v, onto, threads)?;
    let diagonal = (sums.into_iter().enumerate())
        .map(|(i, sum)| match narrow::<T>(sum) {
            d if !diagonal_in_range(d) || (sum != 0.0 && d == T::zero()) => {
                Err(BuildError::OutOfRange { vertex: i })
            }
            d => Ok(d),
        })
        .collect::<Result<_, _>>()?;
    let a = Assembled {
        adjacency: a,
        diagonal,
    };
    Ok(Partitioned { a, partition })
}

impl<T: Real, I> LonePivot<T> for Assembled<T, I> {
    fn lone(&self, v: usize) -> T {
        self.diagonal[v]
    }
}

impl<T: Real, I> LonePivot<T> for Dominant<'_, T, I> {
    fn lone(&self, v: usize) -> T {
        self.surplus.as_deref().map_or(T::zero(), |s| s[v])
    }
}

impl<T: Real, I: Index> Adjacency<T, I> {
    /// Past the left side when `onto` eliminates the right one first.
    fn rotation(&self, ascending: &[I]) -> usize {
        let Self::Bipartite { c, onto } = self else {
            return 0;
        };
        let lefts = ascending.partition_point(|v| v.index() < c.n_rows());
        let left_first = match *onto {
            Onto::Smaller => lefts >= ascending.len() - lefts,
            Onto::Given(kept) => kept == Side::Right,
        };
        match left_first {
            true => 0,
            false => lefts,
        }
    }

    fn whole(self, vertices: &[I]) -> OffDiagonal<T, I> {
        match self {
            Self::General(a) => OffDiagonal::General(a),
            Self::Bipartite { c, .. } => {
                let left_first = vertices[0].index() < c.n_rows();
                oriented(c, left_first)
            }
        }
    }

    fn component(&self, vertices: &[I], position: &[I]) -> OffDiagonal<T, I> {
        match self {
            Self::General(a) => general_component(a, vertices, position),
            Self::Bipartite { c, .. } => bipartite_component(c, vertices, position),
        }
    }
}

fn general_component<T: Real, I: Index>(
    a: &UpperAdjacency<T, I>,
    vertices: &[I],
    position: &[I],
) -> OffDiagonal<T, I> {
    let mut ptrs = Vec::with_capacity(vertices.len() + 1);
    ptrs.push(0);
    let entries = vertices.iter().map(|v| a.upper_len(v.index())).sum();
    let (mut indices, mut values) = (Vec::with_capacity(entries), Vec::with_capacity(entries));
    for v in vertices {
        for (j, &x) in a.upper(v.index()) {
            indices.push(position[j]);
            values.push(x);
        }
        ptrs.push(indices.len());
    }
    let rows = Rows::new(ptrs, indices, values, vertices.len());
    OffDiagonal::General(UpperAdjacency::new(rows))
}

fn bipartite_component<T: Real, I: Index>(
    c: &Rows<T, I>,
    vertices: &[I],
    position: &[I],
) -> OffDiagonal<T, I> {
    let n_left = c.n_rows();
    // Every coupled component holds both sides, each ascending, the eliminated one first.
    let left_first = vertices[0].index() < n_left;
    let (first, second) =
        vertices.split_at(vertices.partition_point(|v| (v.index() < n_left) == left_first));
    let (lefts, rights) = match left_first {
        true => (first, second),
        false => (second, first),
    };
    let mut ptrs = Vec::with_capacity(lefts.len() + 1);
    ptrs.push(0);
    let entries = lefts.iter().map(|i| c.row_len(i.index())).sum();
    let (mut indices, mut values) = (Vec::with_capacity(entries), Vec::with_capacity(entries));
    for i in lefts {
        for (j, &x) in c.row(i.index()) {
            indices.push(position[n_left + j] - I::from_index(lefts.len()));
            values.push(x);
        }
        ptrs.push(indices.len());
    }
    let c = Rows::new(ptrs, indices, values, rights.len());
    oriented(c, left_first)
}

/// `C`, transposed when the right side is eliminated first.
fn oriented<T: Real, I: Index>(c: Rows<T, I>, left_first: bool) -> OffDiagonal<T, I> {
    match left_first {
        true => OffDiagonal::Bipartite(c),
        false => OffDiagonal::Bipartite(c.transpose()),
    }
}

impl<T: Real, I: Index> PrincipalBlocks<T, I> for Dominant<'_, T, I> {
    type Block = (OffDiagonal<T, I>, Grounding<T>);

    fn rotation(&self, ascending: &[I]) -> usize {
        self.adjacency.rotation(ascending)
    }

    fn whole(self, vertices: &[I]) -> Self::Block {
        let grounding = surplus_at(self.surplus.as_deref(), vertices);
        (self.adjacency.whole(vertices), grounding)
    }

    fn component(&self, vertices: &[I], position: &[I]) -> Self::Block {
        let off_diagonal = self.adjacency.component(vertices, position);
        (off_diagonal, surplus_at(self.surplus.as_deref(), vertices))
    }
}

fn surplus_at<T: Real, I: Index>(surplus: Option<&[T]>, vertices: &[I]) -> Grounding<T> {
    surplus.map_or_else(Grounding::ungrounded, |s| Grounding::of(at(s, vertices)))
}

/// `values` in `vertices`' order.
fn at<T: Copy, I: Index>(values: &[T], vertices: &[I]) -> Vec<T> {
    vertices.iter().map(|v| values[v.index()]).collect()
}

impl<T: Real, I: Index> PrincipalBlocks<T, I> for Assembled<T, I> {
    type Block = Entries<T, I>;

    fn rotation(&self, ascending: &[I]) -> usize {
        self.adjacency.rotation(ascending)
    }

    fn whole(self, vertices: &[I]) -> Self::Block {
        with_rows(&self.diagonal, vertices, self.adjacency.whole(vertices))
    }

    fn component(&self, vertices: &[I], position: &[I]) -> Self::Block {
        let off_diagonal = self.adjacency.component(vertices, position);
        with_rows(&self.diagonal, vertices, off_diagonal)
    }
}

/// A block's adjacency with its diagonal picked from `diagonal` and its rows' `Σ_j |a_ij|`.
fn with_rows<T: Real, I: Index>(
    diagonal: &[T],
    vertices: &[I],
    off_diagonal: OffDiagonal<T, I>,
) -> Entries<T, I> {
    let rows = RowSums {
        diagonal: at(diagonal, vertices),
        abs: off_diagonal.abs_row_sums(),
    };
    Entries { off_diagonal, rows }
}
