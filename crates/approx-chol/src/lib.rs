//! Approximate Cholesky of symmetric generalized diagonally dominant `A`, one irreducible block at a time.
//!
//! ```
//! use approx_chol::input::CsrRef;
//! use approx_chol::{factorize, Threads};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let row_ptrs    = [0u32, 2, 5, 8, 10];
//! let col_indices = [0u32, 1, 0, 1, 2, 1, 2, 3, 2, 3];
//! let values      = [1.0, -1.0, -1.0, 2.0, -1.0, -1.0, 2.0, -1.0, -1.0, 1.0];
//!
//! let csr = CsrRef::new(4, &row_ptrs, &col_indices, &values)?;
//! let mut x = vec![1.0, -1.0, 1.0, -1.0];
//! factorize(csr)?.apply(&mut x, Threads::All)?;
//! assert!(x.iter().all(|v| f64::is_finite(*v)));
//! # Ok(())
//! # }
//! ```

#![deny(missing_docs, unreachable_pub)]

/// Serde through `remote = "Self"`, every decoded value passed through its type's `checked`.
#[cfg(feature = "serde")]
macro_rules! checked_serde {
    ($ty:ident) => {
        impl<T: serde::Serialize, I: crate::Index + serde::Serialize> serde::Serialize
            for $ty<T, I>
        {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                $ty::serialize(self, serializer)
            }
        }
        impl<'de, T, I> serde::Deserialize<'de> for $ty<T, I>
        where
            T: crate::Real + serde::Deserialize<'de>,
            I: crate::Index + serde::Deserialize<'de>,
        {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let corrupt = || serde::de::Error::custom(concat!("corrupt ", stringify!($ty)));
                let value = $ty::deserialize(deserializer)?;
                value.checked().ok_or_else(corrupt)
            }
        }
    };
}

/// A value in `u32` indices or `u64` ones, whichever its size needs.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug)]
enum Indexed<N, W> {
    U32(N),
    U64(W),
}

/// Runs `$body` on the value, whichever index type stores it.
macro_rules! on {
    ($value:expr, $each:ident => $body:expr) => {
        match $value {
            crate::Indexed::U32($each) => $body,
            crate::Indexed::U64($each) => $body,
        }
    };
}

// Below `on!`: a macro_rules macro is visible only to modules declared after it.
mod adapters;
mod batch;
mod error;
mod factor;
pub mod input;
mod order;
mod sgdd;
mod storage;

use std::array;
use std::fmt::Debug;

use num_traits::{float::TotalOrder, Float, PrimInt, Unsigned};

use batch::Batch;
pub use dyn_stack::{MemBuffer, MemStack, StackReq};
pub use error::BuildError;
pub use factor::{
    factorize, factorize_complement, factorize_with, ApplyError, ApproxInverse, Clamped,
    ColumnMajor, Columns, Complement, Component, Config, CoverSurplus, FrustratedRoute, Header,
    HeaderMismatch, LayoutError, MatrixMut, Sampling, Scalar, SchurMode, Sgdd,
};
use inflight::parallel::Blocks;
pub use inflight::parallel::Threads;
pub use sgdd::{Clamp, ScalingOutcome, ScalingPolicy};

/// The scalar every stage computes in: `f32` or `f64`, each summed in `f64`, which holds it exactly.
pub trait Real: Float + TotalOrder + Debug + Send + Sync + 'static + seal::Real {}

impl Real for f32 {}
impl Real for f64 {}

/// The unsigned integer a reduction and its factor store each vertex index in: `u32` while a cover's `2n + 1` slots fit it, else `u64`.
trait Index: PrimInt + Unsigned + Send + Sync + 'static + inflight::parallel::ListedIndex {
    /// `self` as `usize`, so `x[v.index()]` reads vertex `v` of any `x` over `A`'s vertices.
    fn index(self) -> usize;

    /// `k` as `Self`, truncating: every caller passes a value a checked count bounds.
    fn from_index(k: usize) -> Self;
}

mod seal {
    /// Only the crate implements [`Real`](super::Real), so every `T` widens to `f64` exactly.
    pub trait Real {
        /// What a persisted factor's [`Header`](crate::Header) records for it.
        const SCALAR: crate::Scalar;
    }

    impl Real for f32 {
        const SCALAR: crate::Scalar = crate::Scalar::F32;
    }
    impl Real for f64 {
        const SCALAR: crate::Scalar = crate::Scalar::F64;
    }
}

macro_rules! index {
    ($int:ty) => {
        impl Index for $int {
            #[inline(always)]
            fn index(self) -> usize {
                self as usize
            }

            #[inline(always)]
            fn from_index(k: usize) -> Self {
                debug_assert!(<$int>::try_from(k).is_ok(), "{k} fits the index");
                k as $int
            }
        }
    };
}

index!(u32);
index!(u64);

/// Finite, and zero or at least `MIN_POSITIVE/EPSILON`, so no product turns subnormal (#163).
fn in_range<T: Real>(x: T) -> bool {
    let a = x.abs();
    // `&`, not `&&`: branch-free, so whole-slice checks vectorize; `a < ∞` also rejects NaN.
    (a < T::infinity()) & ((a == T::zero()) | (a >= T::min_positive_value() / T::epsilon()))
}

/// In range and at most `MAX/4`, so every row sum, pivot and surplus stays finite.
fn diagonal_in_range<T: Real>(d: T) -> bool {
    in_range(d) && d <= T::max_value() / (T::one() + T::one() + T::one() + T::one())
}

/// The index of the largest `key`: the last entry unless an earlier one strictly passes it, then the first of the largest earlier ones; a NaN wins no comparison, and an empty slice gives `0`.
fn argmax<T: Real>(values: &[T], key: impl Fn(T) -> T) -> usize {
    let last = values.len().saturating_sub(1);
    (0..last).fold(last, |best, i| match key(values[i]) > key(values[best]) {
        true => i,
        false => best,
    })
}

/// Every `f64` sum starts here: a `Float` always casts up.
fn widen<T: Real>(x: T) -> f64 {
    x.to_f64().expect("a float casts to f64")
}

/// An `f64` sum in `T`: past `T::MAX` it reads infinite, which every range screen rejects.
fn narrow<T: Real>(sum: f64) -> T {
    T::from(sum).unwrap_or_else(T::infinity)
}

/// `scale · Σ|x|` in eight fixed lanes, uncompensated: it vectorizes and sums alike at any thread count, for nonnegative sums nothing cancels in.
fn lane_sum<T: Real>(x: &[T], scale: f64) -> f64 {
    let mut lanes = [0.0f64; 8];
    let chunks = x.chunks_exact(8);
    let rest = chunks.remainder();
    for chunk in chunks {
        (lanes.iter_mut().zip(chunk)).for_each(|(lane, &x)| *lane += scale * widen(x.abs()));
    }
    (rest.iter()).fold(lanes.iter().sum::<f64>(), |sum, &x| {
        sum + scale * widen(x.abs())
    })
}

/// `Σ term(i, x_i)` within [`Sum2`]'s bound; serial below [`SUM2_MIN_TERMS`], ORO's Algorithm 4.4 from a zero start.
fn compensated_sum<X: Copy, W: Batch<f64>>(x: &[X], term: impl Fn(usize, X) -> W) -> W {
    // Outlined, so a short sum's caller spills no lane state.
    #[inline(never)]
    fn lanes<X: Copy, W: Batch<f64>>(x: &[X], term: impl Fn(usize, X) -> W) -> W {
        Sum2::of(x, term).total()
    }
    if x.len() >= SUM2_MIN_TERMS {
        return lanes(x, term);
    }
    let (sum, carry) = cascade(W::zero(), x.iter().enumerate().map(|(i, &x)| term(i, x)));
    sum.add(carry)
}

/// Terms from which [`compensated_sum`] sums in [`Sum2`]'s lanes: below, the lane setup and merge cost more than they save. One right-hand side, M2 Max, medians of 11: lanes took 1.28× the serial time at 18 terms, 1.15× at 20, 1.03× at 22, 0.77× at 24 and 0.27× at 1024. Part of every sum's bits: moving it changes the sums of the lengths it passes over.
const SUM2_MIN_TERMS: usize = 20;

/// `units` per task so each carries `2^bits` of `work`, at least one; `bits` below 64.
fn grain(units: usize, work: u64, bits: u32) -> usize {
    let per = ((units as u128) << bits).div_ceil(u128::from(work.max(1)));
    usize::try_from(per).unwrap_or(usize::MAX).max(1)
}

/// Terms a task of [`chunked_sum`] sums alone; fixed, so no sum's bits depend on the threads.
const SUM_CHUNK: usize = 1 << 15;

/// Values, terms times right-hand sides, a pass over `x` splits into tasks from: below, 100k-row single sums lost 8–13% to the split.
const SPLIT_VALUES: usize = 1 << 19;

/// `threads` for a pass over `values` past [`SPLIT_VALUES`], else the calling thread alone.
fn pass_threads(values: usize, threads: Threads) -> Threads {
    match values >= SPLIT_VALUES {
        true => threads,
        false => Threads::ONE,
    }
}

/// [`compensated_sum`] up to [`SUM_CHUNK`] terms; past it, halves cut at chunk boundaries summed apart, each lane's partial sums merged by TwoSum: one tree for every thread count, within [`Sum2`]'s bound.
fn chunked_sum<X: Copy + Sync, W: Batch<f64>>(
    x: &[X],
    term: impl Fn(usize, X) -> W + Sync,
    threads: Threads,
) -> W {
    if x.len() <= SUM_CHUNK {
        return compensated_sum(x, term);
    }
    let threads = pass_threads(x.len() * W::LANES, threads);
    let leaf = |(start, x): (usize, &[X])| Sum2::of(x, |i, x| term(start + i, x));
    let merge = |left: Sum2<W>, right| left.merge(right);
    let blocks = Blocks::new(x, SUM_CHUNK);
    threads.fold_tree(blocks, leaf, merge).total()
}

/// Ogita–Rump–Oishi Sum2 (SISC 26(6), 2005) in eight fixed TwoSum lanes: `n` terms land within `u|Σx| + γ²ₙ₋₁ Σ|x|` of their sum, `u = 2⁻⁵³` (`f64::EPSILON / 2`), `γₖ = ku/(1 − ku)`, Prop. 4.5's bound.
///
/// Prop. 4.5 is proved for one cascade; the proof holds for the tree the lanes, merges and final fold make. The sum plus every TwoSum error is exact (4.2). An error is at most `u` times its TwoSum's sum (3.2), a float sum of the terms below it, so at most `u(1 + γₙ₋₁)` times their magnitudes (2.4). A term lies below at most `n − 1` TwoSums that join terms on both sides; the others add a padded or starting zero, exactly. So the errors total at most `(n − 1)u(1 + γₙ₋₁) Σ|x| = γₙ₋₁ Σ|x|`, (4.4) for a tree; the carries sum them in any order within `γₙ₋₂` of that (2.4), and (4.12) finishes unchanged.
#[derive(Clone, Copy)]
struct Sum2<W = f64> {
    sums: [W; 8],
    carries: [W; 8],
}

impl<W: Batch<f64>> Default for Sum2<W> {
    fn default() -> Self {
        Self {
            sums: [W::zero(); 8],
            carries: [W::zero(); 8],
        }
    }
}

impl<W: Batch<f64>> Sum2<W> {
    fn of<X: Copy>(x: &[X], term: impl Fn(usize, X) -> W) -> Self {
        Self::default().plus(x, term)
    }

    // Inlined into a large caller, SLP leaves the lanes scalar.
    #[inline(never)]
    fn plus<X: Copy>(mut self, x: &[X], term: impl Fn(usize, X) -> W) -> Self {
        let chunks = x.chunks_exact(8);
        let rest = chunks.remainder();
        for (k, chunk) in chunks.enumerate() {
            self.add(array::from_fn(|lane| term(8 * k + lane, chunk[lane])));
        }
        if !rest.is_empty() {
            let start = x.len() - rest.len();
            // Zero-padded rather than a shorter pass, so every lane stays in one vector register.
            self.add(array::from_fn(|lane| {
                rest.get(lane).map_or(W::zero(), |&x| term(start + lane, x))
            }));
        }
        self
    }

    // If outlined, every chunk round-trips the lanes through memory.
    #[inline(always)]
    fn add(&mut self, terms: [W; 8]) {
        let lanes = (self.sums.iter_mut().zip(&mut self.carries)).zip(terms);
        for ((sum, carry), x) in lanes {
            two_sum_into(sum, carry, x);
        }
    }

    /// Both sums' terms, `other`'s after this one's: each lane's sums added by TwoSum, its error carried.
    fn merge(mut self, other: Self) -> Self {
        let lanes = (self.sums.iter_mut().zip(&mut self.carries))
            .zip(other.sums.iter().zip(&other.carries));
        for ((sum, carry), (&x, &c)) in lanes {
            *carry = carry.add(c);
            two_sum_into(sum, carry, x);
        }
        self
    }

    fn total(&self) -> W {
        let (sum, carry) = cascade(self.sums[0], self.sums[1..].iter().copied());
        // From `−0`, the identity of `+`, so the first addition folds away; a zero sum's sign comes from the lane sums, which start at `+0`.
        let carries = (self.carries.iter()).fold(W::zero().neg(), |total, &c| total.add(c));
        sum.add(carry.add(carries))
    }
}

/// `start` and `terms` added by TwoSum in order, and their errors added apart: ORO's cascade (Algorithm 4.4 before its last addition).
fn cascade<W: Batch<f64>>(start: W, terms: impl Iterator<Item = W>) -> (W, W) {
    let (mut sum, mut carry) = (start, W::zero());
    terms.for_each(|x| two_sum_into(&mut sum, &mut carry, x));
    (sum, carry)
}

/// `x` added to `sum` by TwoSum, its error to `carry`: the step of [`cascade`], and of each lane of [`Sum2`] as it adds terms and merges. In place and inlined: returning the pair, or folding TwoSum in, spilled the `[f64; 4]` lanes (22–43 more instructions per `Sum2::plus`, rustc 1.100, aarch64).
#[inline(always)]
fn two_sum_into<W: Batch<f64>>(sum: &mut W, carry: &mut W, x: W) {
    let error;
    (*sum, error) = two_sum(*sum, x);
    *carry = carry.add(error);
}

/// `a + b` and its rounding error, exactly (Knuth's TwoSum).
fn two_sum<W: Batch<f64>>(a: W, b: W) -> (W, W) {
    let sum = a.add(b);
    let b_part = sum.sub(a);
    (sum, (a.sub(sum.sub(b_part))).add(b.sub(b_part)))
}

#[cfg(test)]
mod tests {
    use super::{
        argmax, chunked_sum, compensated_sum, grain, Sum2, Threads, SPLIT_VALUES, SUM_CHUNK,
    };

    #[test]
    fn a_grain_past_u64_saturates() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(grain(1 << 40, 1 << 50, 30), 1 << 20);
        assert_eq!(grain(usize::MAX, 1, 8), usize::MAX);
        assert_eq!(grain(10, 0, 0), 10);
    }

    /// The gauge pin's choice, which a factor's bits follow: a tie with the last entry keeps the last, else the first of the earlier maxima; a NaN never wins.
    #[test]
    fn argmax_keeps_the_last_on_a_tie_with_it_else_the_first_maximum() {
        let id = |x: f64| x;
        assert_eq!(argmax(&[3.0, 1.0, 3.0], id), 2);
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0], id), 1);
        assert_eq!(argmax(&[f64::NAN, 1.0, 2.0], id), 2);
        assert_eq!(argmax(&[1.0, 2.0, f64::NAN], id), 2);
        assert_eq!(argmax(&[-4.0, 1.0, 4.0], f64::abs), 2);
        assert_eq!(argmax::<f64>(&[], id), 0);
    }

    /// The dropped `1.0` is the smaller operand as the addend in one order and as the running sum in the other.
    #[test]
    fn compensated_sum_recovers_the_term_a_plain_fold_drops() {
        for values in [[1e16, 1.0, -1e16], [1.0, 1e16, -1e16]] {
            assert_eq!(values.iter().sum::<f64>(), 0.0, "plain fold keeps the term");
            assert_eq!(compensated_sum(&values, |_, x| x), 1.0, "serial");
            assert_eq!(Sum2::of(&values, |_, x| x).total(), 1.0, "lanes");
        }
    }

    /// Strided so each `±1e16·k` pair meets the `1.0`s across lanes and chunks: only every lane's carry keeps them.
    #[test]
    fn compensated_sum_holds_its_bound_across_lanes() {
        let (triples, stride) = (1001, 5);
        let n = 3 * triples;
        let term = |j: usize| match j % 3 {
            0 => 1e16 * (j % 7 + 1) as f64,
            1 => 1.0,
            _ => -1e16 * ((j - 2) % 7 + 1) as f64,
        };
        let values: Vec<f64> = (0..n).map(|i| term(i * stride % n)).collect();
        let exact = triples as f64;
        let u = f64::EPSILON / 2.0;
        let gamma = (n - 1) as f64 * u / (1.0 - (n - 1) as f64 * u);
        let magnitude: f64 = values.iter().map(|x| x.abs()).sum();
        let bound = u * exact + gamma * gamma * magnitude;
        assert!(
            (values.iter().sum::<f64>() - exact).abs() > bound,
            "plain sum is within the bound"
        );
        let sum = Sum2::of(&values, |_, x| x).total();
        assert!((sum - exact).abs() <= bound, "{sum} vs {exact}");
    }

    /// Lane 0 holds `1.0` in one chunk, `1e16` in the next and `−1e16` in the one after, across the merge of their pairs: the first merge rounds the `1.0` off, so only its TwoSum error keeps it; every budget sums alike; at one chunk it is the plain compensated sum.
    #[test]
    fn chunked_sum_keeps_its_terms_and_bits_under_any_threads() {
        let n = 2 * SPLIT_VALUES + 13;
        let mut values: Vec<f64> = (0..n).map(|i| (i % 8 != 0) as u8 as f64).collect();
        for quad in (0..n / SUM_CHUNK / 2).step_by(4) {
            for (k, x) in [1.0, 1e16, -1e16].into_iter().enumerate() {
                values[(quad + k) * SUM_CHUNK] = x;
            }
        }
        let exact = (n - n.div_ceil(8)) as f64 + (n / SUM_CHUNK / 2).div_ceil(4) as f64;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let three = Threads::Count(std::num::NonZeroUsize::new(3).unwrap());
        let sums: Vec<f64> = [Threads::ONE, three, Threads::All]
            .map(|threads| pool.install(|| chunked_sum(&values, |_, x| x, threads)))
            .into();
        assert!(
            sums.iter().all(|sum| sum.to_bits() == sums[0].to_bits()),
            "{sums:?}"
        );
        assert_eq!(sums[0], exact);
        let short = &values[..SUM_CHUNK];
        assert_eq!(
            chunked_sum(short, |_, x| x, Threads::All).to_bits(),
            compensated_sum(short, |_, x| x).to_bits()
        );
    }
}
