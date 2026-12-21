use std::borrow::Cow;

use crate::{
    argmax, chunked_sum, compensated_sum, pass_threads, widen, Batch, Real, Threads, SUM_CHUNK,
};

/// Runs `$body` with `$u`, `F·1` max-normalized as its own closure in each arm, `$uu = uᵀu` and `$largest = max|f|`: every unit `F·1` is its own normalization, with `uᵀu = n` exact below 2⁵³.
macro_rules! unit {
    ($congruence:expr, $n:expr, |$u:ident, $uu:ident, $largest:ident| $body:expr) => {
        match $congruence {
            Self::Identity => {
                let ($u, $uu, $largest) = (|_: usize| T::one(), $n as f64, T::one());
                $body
            }
            Self::NegateFrom(first) => {
                let first = *first;
                let $u = move |i: usize| if i >= first { -T::one() } else { T::one() };
                let ($uu, $largest) = ($n as f64, T::one());
                $body
            }
            Self::Signs(factors) => {
                let $u = |i: usize| factors[i];
                let ($uu, $largest) = ($n as f64, T::one());
                $body
            }
            Self::Scaled(scales) => {
                let largest = scales.factors[scales.peak].abs();
                let $u = move |i: usize| scales.factors[i] / largest;
                let ($uu, $largest) = (scales.norm, largest);
                $body
            }
        }
    };
}

/// `F` in `M = F A_c F`, finite and nonzero; a folded `A_c`'s null vector is then `F·1`.
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound(deserialize = "T: Real + serde::Deserialize<'de>"))
)]
#[derive(Clone, Debug)]
pub(crate) enum Congruence<T> {
    Identity,
    /// Every vertex from this one on is negated.
    NegateFrom(usize),
    /// Signs only, exact, so a sign never moves a magnitude.
    Signs(Box<[T]>),
    /// `S R`.
    Scaled(ScaledFactors<T>),
}

/// `F = S R`'s factors, the largest `|f|`'s index and `F·1`'s normalization, computed once: every singular solve projects `F·1` out.
#[derive(Clone, Debug)]
pub(crate) struct ScaledFactors<T> {
    factors: Box<[T]>,
    peak: usize,
    norm: f64,
}

/// `F` on a block's vertices from an offset on, asked only where its gauge goes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FactorTail<'f, T>(&'f [T]);

impl<T: Real> FactorTail<'_, T> {
    /// The offset of the largest `|f|`.
    pub(crate) fn largest(self) -> usize {
        largest(self.0)
    }

    /// Whether `|f|` spans past `1/√ε`, where a solve pinned at a small `|f|` loses more than half its digits.
    pub(crate) fn spans_wide(self) -> bool {
        let (least, most) = (self.0.iter()).fold((T::infinity(), T::zero()), |(least, most), f| {
            (least.min(f.abs()), most.max(f.abs()))
        });
        least < most * T::epsilon().sqrt()
    }
}

#[cfg(test)]
impl<'f, T> FactorTail<'f, T> {
    /// `f` as a block's whole tail.
    pub(crate) fn of(f: &'f [T]) -> Self {
        Self(f)
    }
}

/// An index of the largest `|f|`, where pinning the gauge leaves its rounding unamplified by `1/f`.
fn largest<T: Real>(f: &[T]) -> usize {
    argmax(f, T::abs)
}

impl<T: Real> ScaledFactors<T> {
    pub(super) fn new(factors: Box<[T]>) -> Self {
        let peak = largest(&factors);
        let largest = factors.get(peak).map_or(T::zero(), |f| f.abs());
        let unit = |&f: &T| {
            let u = widen(f / largest);
            u * u
        };
        let norm = compensated_sum(&factors, |_, f| unit(&f));
        Self {
            factors,
            peak,
            norm,
        }
    }
}

#[cfg(feature = "serde")]
impl<T: serde::Serialize> serde::Serialize for ScaledFactors<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.factors.serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: Real + serde::Deserialize<'de>> serde::Deserialize<'de> for ScaledFactors<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        <Box<[T]>>::deserialize(deserializer).map(Self::new)
    }
}

impl<T: Real> Congruence<T> {
    /// `x ← F x` on a gathered `x`, `F·1` projected out first when `M` is singular.
    pub(crate) fn restrict<V: Batch<T>>(&self, x: &mut [V], singular: bool, threads: Threads) {
        if singular {
            self.project_out_null(x, threads);
        }
        self.apply(x);
    }

    /// `x ← F x` back in `A_c`'s scale, `F·1` projected out last when `M` is singular.
    pub(crate) fn prolongate<V: Batch<T>>(&self, x: &mut [V], singular: bool, threads: Threads) {
        self.apply(x);
        if singular {
            self.project_out_null(x, threads);
        }
    }

    /// `f_i`, vertex `i`'s entry of `F·1`.
    pub(super) fn factor(&self, i: usize) -> T {
        match self {
            Self::Identity => T::one(),
            Self::NegateFrom(first) if i >= *first => -T::one(),
            Self::NegateFrom(_) => T::one(),
            Self::Signs(factors) | Self::Scaled(ScaledFactors { factors, .. }) => factors[i],
        }
    }

    /// `F` on vertices `from..`, renumbered from `0`: a complement's, `F` commuting with the elimination.
    pub(super) fn tail(&self, from: usize) -> Self {
        match self {
            Self::Identity => Self::Identity,
            // `(−I) S (−I) = S`: a tail negated whole needs no congruence.
            Self::NegateFrom(first) if *first <= from => Self::Identity,
            Self::NegateFrom(first) => Self::NegateFrom(first - from),
            Self::Signs(factors) => Self::Signs(factors[from..].into()),
            Self::Scaled(scales) => Self::Scaled(ScaledFactors::new(scales.factors[from..].into())),
        }
    }

    /// `F` from vertex `from` on, `None` unless scaled, so every `|f|` is `1`.
    pub(crate) fn factor_tail(&self, from: usize) -> Option<FactorTail<'_, T>> {
        match self {
            Self::Scaled(scales) => Some(FactorTail(&scales.factors[from..])),
            _ => None,
        }
    }

    /// Whether it scales exactly `n` vertices.
    pub(super) fn fits(&self, n: usize) -> bool {
        match self {
            Self::Identity => true,
            Self::NegateFrom(first) => *first <= n,
            Self::Signs(factors) | Self::Scaled(ScaledFactors { factors, .. }) => {
                factors.len() == n
            }
        }
    }

    /// Whether it scales exactly `n` vertices, each by a sign or a finite nonzero factor.
    #[cfg(feature = "serde")]
    pub(crate) fn holds(&self, n: usize) -> bool {
        let factors = match self {
            Self::Signs(f) => f.iter().all(|f| f.abs() == T::one()),
            Self::Scaled(s) => s.factors.iter().all(|f| f.is_finite() && *f != T::zero()),
            Self::Identity | Self::NegateFrom(_) => true,
        };
        factors && self.fits(n)
    }

    /// `F·1` over `n` vertices, `None` for the identity.
    pub(super) fn factors(&self, n: usize) -> Option<Cow<'_, [T]>> {
        match self {
            Self::Identity => None,
            Self::NegateFrom(_) => Some(Cow::Owned((0..n).map(|i| self.factor(i)).collect())),
            Self::Signs(factors) | Self::Scaled(ScaledFactors { factors, .. }) => {
                Some(Cow::Borrowed(&factors[..]))
            }
        }
    }

    /// `x ← F x`: the solve applies it on both sides, `A_c⁺ = P F M⁺ F P`.
    fn apply<V: Batch<T>>(&self, x: &mut [V]) {
        match self {
            Self::Identity => {}
            Self::NegateFrom(first) => x[*first..].iter_mut().for_each(|x| *x = x.neg()),
            Self::Signs(factors) | Self::Scaled(ScaledFactors { factors, .. }) => {
                (x.iter_mut().zip(factors)).for_each(|(x, &f)| *x = x.mul(f))
            }
        }
    }

    /// Removes the component along `F·1`, max-normalized: the raw norm overflows at a 1e200 scale range.
    fn project_out_null<V: Batch<T>>(&self, x: &mut [V], threads: Threads) {
        let n = x.len();
        unit!(self, n, |u, uu, _largest| {
            // Compensated, or a constant added to a floating `b` moves the solution (#147).
            let along = dot(x, &u, threads).div(uu);
            add(x, &u, along.neg(), threads);
        })
    }

    /// `uᵀb` per column, `u = F·1 / max|f|`: what [`correct`](Self::correct) reads of `b` before the solve overwrites it.
    pub(crate) fn along<V: Batch<T>>(&self, b: &[V], threads: Threads) -> V::Wide {
        let n = b.len();
        unit!(self, n, |u, _uu, _largest| dot(b, &u, threads))
    }

    /// `x ← x + c (F·1)(F·1)ᵀ b`, `along` being [`along`](Self::along)`(b)`.
    pub(crate) fn correct<V: Batch<T>>(
        &self,
        x: &mut [V],
        c: f64,
        along: V::Wide,
        threads: Threads,
    ) {
        let n = x.len();
        unit!(self, n, |u, _uu, largest| {
            // `c·max|f|` then `max|f|` again: `c·max|f|²` alone may leave the range `c (F·1)(F·1)ᵀ b` is in.
            let largest = widen(largest);
            add(x, &u, along.mul(c * largest).mul(largest), threads);
        })
    }
}

/// `uᵀx` per column, compensated.
fn dot<T: Real, V: Batch<T>>(
    x: &[V],
    u: &(impl Fn(usize) -> T + Sync),
    threads: Threads,
) -> V::Wide {
    chunked_sum(x, |i, x: V| x.widen().mul(widen(u(i))), threads)
}

/// `x ← x + a u` per column.
fn add<T: Real, V: Batch<T>>(
    x: &mut [V],
    u: &(impl Fn(usize) -> T + Sync),
    a: V::Wide,
    threads: Threads,
) {
    let add = |start: usize, x: &mut [V]| {
        for (i, x) in x.iter_mut().enumerate() {
            *x = V::narrow(x.widen().add(a.mul(widen(u(start + i)))));
        }
    };
    pass_threads(x.len() * V::WIDTH, threads).for_each_chunk(x, SUM_CHUNK, add);
}
