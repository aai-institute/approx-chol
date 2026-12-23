//! Whether a balanced block scaled to a tolerance is singular, which its rows do not say: factored as if it were, a few CG steps on that factor find its null vector, or that it has a ground.

use super::cholesky::Cholesky;
use crate::sgdd::Congruence;
use crate::storage::OffDiagonal;
use crate::{compensated_sum, narrow, widen, Index, MemStack, Real, Stage};
use inflight::Interruption;

/// `M = F A_c F` by its entries.
struct Scaled<T, I> {
    congruence: Congruence<T>,
    off_diagonal: OffDiagonal<T, I>,
    diagonal: Vec<T>,
    /// Each row's entries off the diagonal.
    degrees: Vec<usize>,
    /// Each row's `(M1)_i`.
    residues: Vec<f64>,
}

/// How far the entries of a null vector may spread for the factor of `M` to stand for that of `W M W`: a preconditioner of one is within this squared of the other.
const NEAR: f64 = 2.0;

/// [`NEAR`] for an exact factor, which is one of `W M W` only at `W = I`.
const EXACT: f64 = 1.0 + 1e-10;

/// The most factors a block is searched on, each of `M` on the scales the one before came to.
const ROUNDS: usize = 8;

/// `F W` and the factor that solves `M` on its null vector `W 1`; `None` where the search finds none. `factor` makes `M`'s as a floating Laplacian. Where `M` is far from one that is a poor preconditioner, but the `w` it comes to brings `M` nearer, and it is factored again on those scales.
#[allow(clippy::type_complexity)]
pub(super) fn float<T: Real, I: Index>(
    congruence: &Congruence<T>,
    off_diagonal: &OffDiagonal<T, I>,
    diagonal: Vec<T>,
    mut factor: impl FnMut(&OffDiagonal<T, I>, &Congruence<T>) -> Result<Cholesky<T, I>, Interruption>,
    stage: Stage<'_>,
) -> Result<Option<(Congruence<T>, Cholesky<T, I>)>, Interruption> {
    let mut m = Scaled::new(congruence.clone(), off_diagonal.clone(), diagonal);
    for _ in 0..ROUNDS {
        let floating = factor(&m.off_diagonal, &m.congruence)?;
        let Some((w, null)) = m.search(&floating, stage)? else {
            return Ok(None);
        };
        let (low, high) =
            (w.iter()).fold((f64::INFINITY, 0.0f64), |(l, h), &w| (l.min(w), h.max(w)));
        let near = if floating.approximate() { NEAR } else { EXACT };
        if null && high <= near * low {
            return Ok(m.congruence.rescaled(&w).map(|f| (f, floating)));
        }
        drop(floating);
        match m.rescaled(&w) {
            Some(nearer) => m = nearer,
            None => return Ok(None),
        }
    }
    Ok(None)
}

/// What a singular `M`'s entries, each rounded by itself in `T`, may leave of the energy of its null vector `w`, in `ε √Σ(d w²)²`. Beside it, a diagonal the caller summed from its row's `k` entries in `f64` rounded once a term, `ε/2 √Σ k (d w²)²`, which is a hub's most. Over singular chains, trees, stars, wheels and grids the energy reached 0.6 of the two together (#645).
const ENTRY_ROUNDING: f64 = 4.0;

/// What further steps can still take off the energy, as a share of rounding, when the search ends.
const SHARE: f64 = 0.01;

/// The steps after which a positive `w` starts a new round. A single grid of up to 1M vertices takes at most 30.
const STEPS: usize = 80;

/// The most `rᵀz` may rise in a step for it to say what is left to take off, and so a ground to be one. On the graphs of #645 it never rose past 2.3 times; where weak edges join regions it rises by tens to thousands.
const SWING: f64 = 10.0;

impl<T: Real, I: Index> Scaled<T, I> {
    fn new(congruence: Congruence<T>, off_diagonal: OffDiagonal<T, I>, diagonal: Vec<T>) -> Self {
        let sums = off_diagonal.compensated_abs_row_sums();
        let residues = diagonal.iter().zip(sums).map(|(&d, s)| widen(d) - s);
        Self {
            degrees: off_diagonal.degrees(),
            residues: residues.collect(),
            congruence,
            off_diagonal,
            diagonal,
        }
    }

    /// `W M W`; `None` where an entry leaves the range.
    fn rescaled(self, w: &[f64]) -> Option<Self> {
        let congruence = self.congruence.rescaled(w)?;
        let w: Vec<T> = w.iter().map(|&w| narrow(w)).collect();
        let (off_diagonal, _) = self.off_diagonal.scaled_abs_row_sums(&w).ok()?;
        let diagonal: Vec<T> = (self.diagonal.iter().zip(&w))
            .map(|(&d, &w)| w * d * w)
            .collect();
        (diagonal.iter().all(|&d| crate::diagonal_in_range(d)))
            .then(|| Self::new(congruence, off_diagonal, diagonal))
    }

    /// CG on `M w = c 1` from `w = 1`, the scaling's own guess, by steps `⊥ 1`: a positive `w` and whether `M w = 0` as far as the entries say, or `None` once `M` shows a ground.
    fn search(
        &self,
        floating: &Cholesky<T, I>,
        stage: Stage<'_>,
    ) -> Result<Option<(Vec<f64>, bool)>, Interruption> {
        let n = self.diagonal.len();
        let (mut w, mut r) = (vec![1.0; n], self.residues.clone());
        let (mut p, mut image, mut x) = (vec![0.0; n], vec![0.0; n], vec![T::zero(); n]);
        let (mut last, mut swing) = (f64::INFINITY, 0.0f64);
        let mut left: f64 = r.iter().sum();
        let mut rounding = self.rounding(&w);
        for _ in 0..STEPS {
            stage.check()?;
            // `r` less its mean, brought to `T`'s range.
            let mean = compensated_sum(&r, |_, r| r) / n as f64;
            let scale = r
                .iter()
                .fold(f64::MIN_POSITIVE, |most, r| most.max((r - mean).abs()));
            for (x, &r) in x.iter_mut().zip(&r) {
                *x = narrow((r - mean) / scale);
            }
            floating.solve(&mut x[..], MemStack::new(&mut []));
            let [sum, product] = compensated_sum(&x, |i, x| [widen(x), (r[i] - mean) * widen(x)]);
            let (centre, product) = (sum / n as f64, product * scale);
            // `rᵀz` is about what further steps can take off `left`.
            if product <= SHARE * rounding.max(left) || product.is_nan() {
                left = self.energy(&w);
                rounding = self.rounding(&w);
                if product.is_nan() || !w.iter().all(|&w| w > 0.0) {
                    return Ok(None);
                }
                if product <= SHARE * rounding.max(left) {
                    let null = left.abs() <= rounding;
                    return Ok((null || swing > SWING).then_some((w, null)));
                }
            }
            let beta = product / last;
            swing = swing.max(beta);
            for (p, &x) in p.iter_mut().zip(&x) {
                *p = (widen(x) - centre) * scale + beta * *p;
            }
            self.off_diagonal.abs_times(&p, &mut image);
            for ((q, &p), &d) in image.iter_mut().zip(&p).zip(&self.diagonal) {
                *q = widen(d) * p - *q;
            }
            let curvature = compensated_sum(&p, |i, p| p * image[i]);
            if curvature.is_nan() || curvature <= 0.0 {
                break;
            }
            let alpha = product / curvature;
            for ((w, r), (p, q)) in w.iter_mut().zip(&mut r).zip(p.iter().zip(&image)) {
                *w -= alpha * p;
                *r -= alpha * q;
            }
            left -= alpha * product;
            last = product;
        }
        // Without a step a round would only repeat.
        let nearer = last.is_finite() && w.iter().all(|&w| w > 0.0);
        Ok(nearer.then_some((w, false)))
    }

    /// `wᵀMw` as `Σ_i (M1)_i w_i² + Σ_{i<j} |m_ij| (w_i − w_j)²`: what `w` is off by enters squared.
    fn energy(&self, w: &[f64]) -> f64 {
        let edges = self.off_diagonal.upper_rows().map(|(i, row)| {
            row.fold(0.0, |sum, (j, &value)| {
                let step = w[i] - w[j];
                sum + widen(value.abs()) * step * step
            })
        });
        let edges: Vec<f64> = edges.collect();
        compensated_sum(w, |i, w| self.residues[i] * w * w) + compensated_sum(&edges, |_, e| e)
    }

    /// The most of `wᵀMw` that may be rounding of `M`'s entries.
    fn rounding(&self, w: &[f64]) -> f64 {
        let (mut entries, mut terms) = (0.0, 0.0);
        for ((&d, &k), &w) in self.diagonal.iter().zip(&self.degrees).zip(w) {
            let energy = widen(d) * w * w;
            entries += energy * energy;
            terms += k as f64 * energy * energy;
        }
        ENTRY_ROUNDING * widen(T::epsilon()) * entries.sqrt() + f64::EPSILON / 2.0 * terms.sqrt()
    }
}
