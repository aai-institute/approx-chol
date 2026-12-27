//! Which surpluses pay for the clamps of a balanced block, scaled to its Perron or null vector or within the row slack of dominance.

use std::cmp::Reverse;

use super::RowSums;
use crate::sgdd::forest::Forest;
use crate::storage::OffDiagonal;
use crate::{narrow, widen, Index, Real};

/// `surplus` brought down to a sum of `least/ε`, `1ᵀM1` or a floor, so by the energy `M`'s clamped deficits add along `1`: first each strongly joined set of rows pays its own deficits, as far as the edges that leave it could not carry them ([`kept`]); then every row pays by one factor what is left.
pub(super) fn relieved<T: Real, I: Index>(
    surplus: &[T],
    rows: &RowSums<T>,
    m: &OffDiagonal<T, I>,
    least: f64,
) -> Vec<T> {
    let kept = kept(surplus, rows, m);
    let rows = || surplus.iter().map(|&s| widen(s)).zip(&kept);
    // Summed as `ε s`, so they cannot overflow.
    let epsilon = widen(T::epsilon());
    let (all, left) = rows().fold((0.0, 0.0), |(all, left), (s, &kept)| {
        let s = epsilon * s;
        (all + s, left + s * kept)
    });
    // Too much left: each row's share of it. Too little: each takes back a share of what it paid.
    let (factor, back) = match left > least {
        true => (least / left, 0.0),
        false if left < all => (1.0, ((least - left) / (all - left)).min(1.0)),
        false => (1.0, 0.0),
    };
    rows()
        .map(|(s, &kept)| narrow(s * factor * (kept + (1.0 - kept) * back)))
        .collect()
}

/// A set of rows: the surplus and the deficit its rows sum to, and the weight of the edges that leave it.
#[derive(Clone, Copy)]
struct Set {
    held: f64,
    owed: f64,
    cut: f64,
}

impl Set {
    /// Both, the edges between them still in the cut.
    fn join(self, other: Self) -> Self {
        Self {
            held: self.held + other.held,
            owed: self.owed + other.owed,
            cut: self.cut + other.cut,
        }
    }

    /// Pays the deficit out of the surplus but for what the cut carries, and returns the share of the surplus kept.
    fn settle(&mut self) -> f64 {
        let paid = self.held.min(self.owed) - self.cut.max(0.0);
        if paid <= 0.0 {
            return 1.0;
        }
        let share = (self.held - paid) / self.held;
        self.held -= paid;
        self.owed -= paid;
        share
    }
}

/// The share of its surplus each row keeps. Sets of rows grow along `M`'s edges, strongest first to a factor of two, and once all edges of a strength are in, each they touch settles, every row of it by the same share. A clamp up to the weight of the edges that leave the set, its cut, adds no more to the set's energy along `1` than they already give it; what is above is the set's own to pay, not the rows' outside.
fn kept<T: Real, I: Index>(surplus: &[T], rows: &RowSums<T>, m: &OffDiagonal<T, I>) -> Vec<f64> {
    let n = surplus.len();
    let mut sets: Vec<Set> = (surplus.iter().zip(rows.deficits()).zip(&rows.abs))
        .map(|((&s, deficit), &abs)| Set {
            held: widen(s),
            owed: deficit.max(0.0),
            cut: widen(abs),
        })
        .collect();
    let mut forest = Forest::<I, ()>::new(n);
    // Each link `(under, root, 1)` and each settling `(root, root, share)`, in order.
    let mut log: Vec<(I, I, f64)> = Vec::with_capacity(n);
    let edges = strongest_first(m);
    'classes: for class in edges.chunk_by(|e, f| exponent(e.2) == exponent(f.2)) {
        for &(i, j, value) in class {
            let ((a, ()), (b, ())) = (forest.find(i.index()), forest.find(j.index()));
            let mut root = a;
            if a != b {
                (root, ()) = forest.link(a, b, ());
                let under = if root == a { b } else { a };
                log.push((I::from_index(under), I::from_index(root), 1.0));
                // One set has no cut: what it owes is every row's.
                if forest.size(root).index() == n {
                    break 'classes;
                }
                sets[root] = sets[a].join(sets[b]);
            }
            sets[root].cut -= 2.0 * widen(value.abs());
        }
        for &(i, _, _) in class {
            let (root, ()) = forest.find(i.index());
            let share = sets[root].settle();
            if share < 1.0 {
                log.push((I::from_index(root), I::from_index(root), share));
            }
        }
    }
    let mut kept = vec![1.0; n];
    for &(under, root, share) in log.iter().rev() {
        let share = kept[root.index()] * share;
        kept[root.index()] = share;
        kept[under.index()] = share;
    }
    kept
}

/// An edge `i, j` and its `m_ij`.
type Edge<T, I> = (I, I, T);

/// `M`'s edges by the exponent of `|m_ij|`, largest first, in stored order within one.
fn strongest_first<T: Real, I: Index>(m: &OffDiagonal<T, I>) -> Vec<Edge<T, I>> {
    let mut edges: Vec<Edge<T, I>> =
        Vec::with_capacity(m.upper_rows().map(|(_, row)| row.count()).sum());
    for (i, row) in m.upper_rows() {
        edges.extend(row.map(|(j, &value)| (I::from_index(i), I::from_index(j), value)));
    }
    edges.sort_by_key(|e| Reverse(exponent(e.2)));
    edges
}

fn exponent<T: Real>(value: T) -> u64 {
    widen(value.abs()).to_bits() >> 52
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{Rows, UpperAdjacency};

    /// The surplus, rows and matrix of 4 vertices joined by `edges`, by row, from `M1`'s `residues`.
    fn graph(
        edges: &[(usize, u32, f64)],
        residues: [f64; 4],
    ) -> ([f64; 4], RowSums<f64>, OffDiagonal<f64, u32>) {
        let ptrs = (0..=4).map(|row| edges.partition_point(|e| e.0 < row));
        let (columns, entries) = edges.iter().map(|&(_, j, w)| (j, -w)).unzip();
        let rows = Rows::new(ptrs.collect(), columns, entries, 4);
        let m = OffDiagonal::General(UpperAdjacency::new(rows));
        let abs = m.abs_row_sums();
        let diagonal = abs.iter().zip(residues).map(|(s, r)| s + r).collect();
        let surplus = residues.map(|r| r.max(0.0));
        (surplus, RowSums { diagonal, abs }, m)
    }

    /// A star about vertex 1, whose edges to 0, 2 and 3 are the weights.
    fn star([to_0, to_2, to_3]: [f64; 3]) -> [(usize, u32, f64); 3] {
        [(0, 1, to_0), (1, 2, to_2), (1, 3, to_3)]
    }

    fn kept_on(edges: &[(usize, u32, f64)], residues: [f64; 4]) -> Vec<f64> {
        let (surplus, rows, m) = graph(edges, residues);
        kept(&surplus, &rows, &m)
    }

    /// Vertices 1 and 2 are joined first, and edges of 0.5 leave them: they pay all but that of the 1 owed, the others nothing.
    #[test]
    fn a_set_pays_what_its_cut_cannot_carry() {
        let kept = kept_on(&star([0.25, 4.0, 0.25]), [2.0, -1.0, 2.0, 2.0]);
        assert_eq!(kept, [1.0, 0.75, 0.75, 1.0]);
    }

    /// The edge to vertex 3 is as strong as that to 2 but for a factor below two, so the three settle at once, by one share: 1 owed less the cut of 0.25, of 3 held.
    #[test]
    fn edges_of_a_strength_settle_together() {
        let kept = kept_on(&star([0.25, 6.0, 4.0]), [2.0, -1.0, 2.0, 1.0]);
        assert_eq!(kept, [1.0, 0.75, 0.75, 0.75]);
    }

    /// Vertices 0, 1 and 2 are joined by edges of 4, and 2.25 leaves them; the edge of 1 that closes their triangle leaves 0.25, and they pay the rest of the 1 owed before vertex 3 joins them.
    #[test]
    fn an_edge_within_a_set_settles_it() {
        let edges = [(0, 1, 4.0), (0, 2, 1.0), (1, 2, 4.0), (2, 3, 0.25)];
        let kept = kept_on(&edges, [2.0, -1.0, 0.0, 2.0]);
        assert_eq!(kept, [0.625, 0.625, 0.625, 1.0]);
    }

    /// Of 5 owed, vertex 2 pays all but the cut's 0.75, then 2 and 3 all but 0.25; what is still owed comes off what each row kept, by one factor, so the sum is `M1`'s own, 0.5.
    #[test]
    fn what_no_set_paid_all_pay_alike() {
        let residues = [2.0, -5.0, 2.0, 1.5];
        let (surplus, rows, m) = graph(&star([0.25, 2.0, 0.5]), residues);
        let grounds = relieved(
            &surplus,
            &rows,
            &m,
            f64::EPSILON * residues.iter().sum::<f64>(),
        );
        let left = [2.0, 0.0, 0.75 / 9.0, 1.5 / 9.0];
        for (ground, left) in grounds.iter().zip(left) {
            assert!((ground - left * 0.5 / 2.25).abs() < 1e-15, "{grounds:?}");
        }
    }
}
