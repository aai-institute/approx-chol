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

/// Heap bytes a value owns, each allocation by the size it was asked for: a `Vec` by its capacity.
trait Held {
    fn held(&self) -> usize;
}

impl<T: Held> Held for Box<T> {
    fn held(&self) -> usize {
        size_of::<T>() + (**self).held()
    }
}

/// Copy elements own nothing, so the slice is all.
impl<T: Copy> Held for Box<[T]> {
    fn held(&self) -> usize {
        size_of_val(&**self)
    }
}

impl<T: Copy> Held for Vec<T> {
    fn held(&self) -> usize {
        self.capacity() * size_of::<T>()
    }
}

impl<T: Held> Held for Option<T> {
    fn held(&self) -> usize {
        self.as_ref().map_or(0, Held::held)
    }
}

// Below `on!`: a macro_rules macro is visible only to modules declared after it.
mod adapters;
mod batch;
mod error;
mod factor;
pub mod input;
mod order;
mod sgdd;
#[cfg(all(debug_assertions, not(test)))]
mod shared;
mod stage;
mod storage;

use std::array;
use std::fmt::Debug;

use num_traits::{float::TotalOrder, Float, PrimInt, Unsigned};

use batch::Batch;
pub use dyn_stack::{MemBuffer, MemStack, StackReq};
pub use error::BuildError;
pub use factor::{
    factorize, factorize_complement, factorize_with, ApplyError, ApproxInverse, ColumnMajor,
    Columns, Complement, Component, Config, CoverSurplus, FormedComplement, FrustratedRoute,
    Header, HeaderMismatch, LayoutError, MatrixMut, ReducedComponent, Sampling, Scalar, SchurMode,
    Sgdd,
};
use inflight::parallel::Blocks;
pub use inflight::parallel::Threads;
pub use inflight::{Control, Interruption, Tally};
pub use sgdd::{Clamp, ScaleVector, ScalingOutcome, ScalingPolicy};
use stage::Stage;
pub use stage::{factorize_progress, Build, BuildEvent};

/// The scalar every stage computes in: `f32` or `f64`. A build sums in `f64`, which holds each exactly, so an `f32` factor does not drift with a vertex's degree; the dense kernel, over at most [`exact_max_dim`](Config::exact_max_dim) vertices, and a solve sum in the scalar itself. An approximate factor's forward pass compensates a vertex's `f32` sum every 128 additions; no other sum of a solve does, so beside a vertex of high degree an `f32` solve is good to two or three digits, enough to precondition.
pub trait Real: Float + TotalOrder + Default + Debug + Send + Sync + 'static + seal::Real {}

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

/// `scale · Σ|x|` in eight fixed lanes, a count of its own apart from [`SUM2_LANES`] and part of its bits, uncompensated: it vectorizes and sums alike at any thread count, for nonnegative sums nothing cancels in.
fn lane_sum<T: Real>(x: &[T], scale: f64) -> f64 {
    const LANES: usize = 8;
    let mut lanes = [0.0f64; LANES];
    let (chunks, rest) = x.as_chunks::<LANES>();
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
// Each task's `Sum2` restarts at lane 0, so term `i` of a pass stays in lane `i % SUM2_LANES`.
const _: () = assert!(
    SUM_CHUNK.is_multiple_of(SUM2_LANES),
    "a chunk starts mid-lane"
);

/// Values, terms times right-hand sides, a pass over `x` splits into tasks from: below, 100k-row single sums lost 8–13% to the split.
const SPLIT_VALUES: usize = 1 << 19;

/// Whether a pass over `values` splits into tasks.
fn pass_splits(values: usize) -> bool {
    values >= SPLIT_VALUES
}

/// `threads` for a pass over `values` that [splits](pass_splits), else the calling thread alone.
fn pass_threads(values: usize, threads: Threads) -> Threads {
    match pass_splits(values) {
        true => threads,
        false => Threads::ONE,
    }
}

/// [`compensated_sum`] up to [`SUM_CHUNK`] terms; past it, halves cut at chunk boundaries summed apart, each lane's partial sums merged by TwoSum: one summation tree for every thread count, within [`Sum2`]'s bound.
fn chunked_sum<X: Copy + Sync, W: Batch<f64>>(
    x: &[X],
    term: impl Fn(usize, X) -> W + Sync,
    threads: Threads,
) -> W {
    if x.len() <= SUM_CHUNK {
        return compensated_sum(x, term);
    }
    let threads = pass_threads(x.len() * W::WIDTH, threads);
    let leaf = |(start, x): (usize, &[X])| Sum2::of(x, |i, x| term(start + i, x));
    let merge = |left: Sum2<W>, right| left.merge(right);
    fold_chunks(x, leaf, merge, threads).total()
}

/// `leaf` of each [`SUM_CHUNK`] of `x` from its start, combined by `merge` in [`chunked_sum`]'s summation tree.
fn fold_chunks<X: Sync, T: Send>(
    x: &[X],
    leaf: impl Fn((usize, &[X])) -> T + Sync,
    merge: impl Fn(T, T) -> T + Sync,
    threads: Threads,
) -> T {
    let blocks = Blocks::new(x, SUM_CHUNK);
    threads.fold_tree(blocks, leaf, merge)
}

/// Ogita–Rump–Oishi Sum2 (SISC 26(6), 2005) in [`SUM2_LANES`] fixed TwoSum lanes: `n` terms land within `u|Σx| + γ²ₙ₋₁ Σ|x|` of their sum, `u = 2⁻⁵³` (`f64::EPSILON / 2`), `γₖ = ku/(1 − ku)`, Prop. 4.5's bound.
///
/// Prop. 4.5 is proved for one cascade; the proof holds for the summation tree the lanes, merges and final fold make. The sum plus every TwoSum error is exact (4.2). An error is at most `u` times its TwoSum's sum (3.2), a float sum of the terms below it, so at most `u(1 + γₙ₋₁)` times their magnitudes (2.4). A term lies below at most `n − 1` TwoSums that join terms on both sides; the others add a padded or starting zero, exactly. So the errors total at most `(n − 1)u(1 + γₙ₋₁) Σ|x| = γₙ₋₁ Σ|x|`, (4.4) for a summation tree; the carries sum them in any order within `γₙ₋₂` of that (2.4), and (4.12) finishes unchanged.
#[derive(Clone, Copy)]
struct Sum2<W = f64> {
    sums: [W; SUM2_LANES],
    carries: [W; SUM2_LANES],
}

/// [`Sum2`]'s lanes: term `i` of a pass goes to lane `i % SUM2_LANES`. Part of every sum's bits.
const SUM2_LANES: usize = 8;

impl<W: Batch<f64>> Default for Sum2<W> {
    fn default() -> Self {
        Self {
            sums: [W::zero(); SUM2_LANES],
            carries: [W::zero(); SUM2_LANES],
        }
    }
}

impl<W: Batch<f64>> Sum2<W> {
    fn of<X: Copy>(x: &[X], term: impl Fn(usize, X) -> W) -> Self {
        Self::default().plus(x, term)
    }

    // Inlined into a large caller, SLP leaves the lanes scalar.
    #[inline(never)]
    fn plus<X: Copy>(self, x: &[X], term: impl Fn(usize, X) -> W) -> Self {
        // The lanes as locals for the whole pass: reached through `Sum2`'s fields instead, k=8 at 2^18 terms ran 0.85× base, against 0.76× (`sums/k8`, three rounds each).
        let Self {
            mut sums,
            mut carries,
        } = self;
        let (chunks, rest) = x.as_chunks::<SUM2_LANES>();
        for (k, chunk) in chunks.iter().enumerate() {
            add_terms(&mut sums, &mut carries, |lane| {
                term(SUM2_LANES * k + lane, chunk[lane])
            });
        }
        if !rest.is_empty() {
            let start = x.len() - rest.len();
            // Zero-padded rather than a shorter pass: one summation tree at every width, and at one right-hand side every lane stays in one vector register.
            add_terms(&mut sums, &mut carries, |lane| {
                rest.get(lane).map_or(W::zero(), |&x| term(start + lane, x))
            });
        }
        Self { sums, carries }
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

/// `term(lane)` added to each of [`Sum2`]'s lanes; the same terms to the same lanes in the same order at every width, so only speed differs. One right-hand side builds a term for every lane first, so SLP packs them with the lanes into vector registers (adding each as evaluated ran 1.02–1.03× slower on one-thread `sums/k1` at 20 to 2^18 terms, three rounds). Wider, those terms beside the lanes spill, so each is added as it is evaluated: one-thread applies of `sums/k{2,4,8}` (benches/solve.rs), whose projections sum 20 to 2^18 terms, ran 0.76–0.98× building them first (M2 Max, rustc 1.100, one thread). Unrolled: rolled around `project_out`'s term, LLVM vectorizes across lane pairs and transposes the lanes through memory every two terms (1.25× main, #550).
// If outlined, every chunk round-trips the lanes through memory.
#[inline(always)]
fn add_terms<W: Batch<f64>>(
    sums: &mut [W; SUM2_LANES],
    carries: &mut [W; SUM2_LANES],
    term: impl Fn(usize) -> W,
) {
    macro_rules! lanes {
        ($term:expr) => {
            lanes!($term; 0 1 2 3 4 5 6 7)
        };
        ($term:expr; $($lane:literal)*) => {$(
            two_sum_into(&mut sums[$lane], &mut carries[$lane], $term($lane));
        )*};
    }
    const _: () = assert!(SUM2_LANES == 8, "one literal a lane");
    if W::WIDTH == 1 {
        let terms: [W; SUM2_LANES] = array::from_fn(term);
        lanes!(|lane: usize| terms[lane]);
    } else {
        lanes!(term);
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
fn two_sum_into<T: Real, W: Batch<T>>(sum: &mut W, carry: &mut W, x: W) {
    let error;
    (*sum, error) = two_sum(*sum, x);
    *carry = carry.add(error);
}

/// `a + b` and its rounding error, exactly (Knuth's TwoSum).
fn two_sum<T: Real, W: Batch<T>>(a: W, b: W) -> (W, W) {
    let sum = a.add(b);
    let b_part = sum.sub(a);
    (sum, (a.sub(sum.sub(b_part))).add(b.sub(b_part)))
}

#[cfg(test)]
mod tests {
    use super::{
        argmax, chunked_sum, compensated_sum, fold_chunks, grain, lane_sum, Sum2, Threads,
        SPLIT_VALUES, SUM2_LANES, SUM_CHUNK,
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

    /// Strided so each `±1e16·k` pair meets the `1.0`s across lanes: only every lane's carry keeps them, so dropping any one leaves the bound.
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
        let magnitude: f64 = values.iter().map(|x| x.abs()).sum();
        let bound = sum2_bound(n, exact, magnitude);
        assert!(
            (values.iter().sum::<f64>() - exact).abs() > bound,
            "plain sum is within the bound"
        );
        let lanes = Sum2::of(&values, |_, x| x);
        let sum = lanes.total();
        assert!((sum - exact).abs() <= bound, "{sum} vs {exact}");
        for lane in 0..SUM2_LANES {
            let mut dropped = lanes;
            dropped.carries[lane] = 0.0;
            let sum = dropped.total();
            assert!((sum - exact).abs() > bound, "lane {lane}'s carry: {sum}");
        }
    }

    /// `lane_sum`'s bits, which `CoverSurplus::Auto`'s choice of surplus edges reads: `3·Σ|x|` over two chunks and one term past them, `±1` at lanes 1 and 5 among terms of 1–3 `u`, is exactly `6 + 10.5` ulps; the plain fold rounds to 10, eight lanes to 12.
    #[test]
    fn lane_sum_pins_its_eight_lanes_bits() {
        let u = f64::EPSILON / 2.0;
        let sign = |i: usize| if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        let mut x: Vec<f64> = (0..17).map(|i| sign(i) * (1 + i % 3) as f64 * u).collect();
        (x[1], x[5]) = (1.0, -1.0);
        let plain = x.iter().fold(0.0, |sum, &x| sum + 3.0 * x.abs());
        assert_eq!(plain.to_bits(), 0x4018_0000_0000_000a, "the order matters");
        assert_eq!(lane_sum(&x, 3.0).to_bits(), 0x4018_0000_0000_000c);
    }

    /// Lane 0 holds `1.0` in one chunk, `1e16` in the next and `−1e16` in the one after, across the merge of their pairs: the first merge rounds the `1.0` off, so only its TwoSum error keeps it, and the same summation tree with merges that add plainly drops every `1.0`. It checks the sum, not its bits under the budgets: a summation tree cut by the budget's tasks sums these terms exactly too. `each_batch_column_sums_as_that_column_alone` checks the budgets, on terms another summation tree sums otherwise.
    #[test]
    fn chunked_sum_keeps_its_terms() {
        let n = 2 * SPLIT_VALUES + 13;
        let mut values: Vec<f64> = (0..n).map(|i| (i % SUM2_LANES != 0) as u8 as f64).collect();
        for quad in (0..n / SUM_CHUNK / 2).step_by(4) {
            for (k, x) in [1.0, 1e16, -1e16].into_iter().enumerate() {
                values[(quad + k) * SUM_CHUNK] = x;
            }
        }
        let triples = (n / SUM_CHUNK / 2).div_ceil(4);
        let exact = (n - n.div_ceil(SUM2_LANES)) as f64 + triples as f64;
        assert_eq!(chunked_sum(&values, |_, x| x, Threads::ONE), exact);
        // Each `1.0` meets its `1e16` in a merge, not in a lane: a merge that adds plainly loses it.
        let add = |left: Sum2, right: Sum2| Sum2 {
            sums: std::array::from_fn(|l| left.sums[l] + right.sums[l]),
            carries: std::array::from_fn(|l| left.carries[l] + right.carries[l]),
        };
        let leaf = |(_, x): (usize, &[f64])| Sum2::of(x, |_, x| x);
        let plain = fold_chunks(&values, leaf, add, Threads::ONE).total();
        assert_eq!(plain, exact - triples as f64, "a merge's carry unreached");
    }

    /// Each column of a batch sums to that column summed alone, bit for bit, at widths 1–8; past the split, under `ONE`, three threads and `All` three times, in pools of 1, 2, 3, 8 and twice the cores. Small terms cancel in couples five apart, so in other lanes, and `±2⁶⁰` pairs sit far apart in lanes they hold from then on: the exact sum is zero and the computed one is what the carries' rounding leaves, so a changed summation tree changes it (checked past one chunk: the column cut into two or three tasks' blocks, each summed apart and merged in order, sums otherwise), and each column's bits are pinned to main's. Couples share a weight read by index, as a projection reads `u(i)`, so a wrong index breaks a couple.
    #[test]
    fn each_batch_column_sums_as_that_column_alone() {
        use inflight::parallel::testing::{assert_pool_independent, in_pool};
        /// A fold of every column's bits from main at `dadb96a3`; a change to the summation tree on purpose prints its new value.
        const MAIN_BITS: u64 = 0xea6e_3731_38f4_5d2c;
        const BLOCK: usize = 10;
        let n = BLOCK * SPLIT_VALUES.div_ceil(BLOCK);
        let mix = |x: usize| {
            let x = (x as u64 ^ 0x9e37_79b9_7f4a_7c15).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            (x ^ (x >> 31)).wrapping_mul(0x94d0_49bb_1331_11eb)
        };
        let couple = |i: usize| i / BLOCK * BLOCK + i % (BLOCK / 2);
        let partner = |i: usize| match i % BLOCK < BLOCK / 2 {
            true => i + BLOCK / 2,
            false => i - BLOCK / 2,
        };
        const {
            assert!(
                !(BLOCK / 2).is_multiple_of(SUM2_LANES),
                "a couple shares a lane"
            )
        };
        let small = |i: usize, c: usize| {
            let bits = mix(couple(i) * 8 + c);
            let sign = if (bits >> 63 == 0) == (i % BLOCK < BLOCK / 2) {
                1.0
            } else {
                -1.0
            };
            sign * ((bits >> 12) & ((1 << 52) - 1)) as f64 * 2f64.powi(-72)
        };
        let mut values: Vec<[f64; 8]> = (0..n)
            .map(|i| std::array::from_fn(|c| small(i, c)))
            .collect();
        // Halves 4099 apart, no multiple of the lane count; pairs 8191 apart, coprime to it, so 64 pairs start in every lane.
        let large_pairs = (0..64).map(|k| (k * 8191 + 101, k * 8191 + 4200));
        let pairs: Vec<(usize, usize)> = [(1, 8)].into_iter().chain(large_pairs).collect();
        assert!(
            pairs.iter().all(|&(a, b)| a % SUM2_LANES != b % SUM2_LANES),
            "a pair shares a lane"
        );
        let starts = |l: usize| pairs.iter().any(|&(a, _)| a % SUM2_LANES == l);
        assert!((0..SUM2_LANES).all(starts), "pairs miss a lane");
        for (k, &(first, second)) in pairs.iter().enumerate() {
            let large = |c: usize| (64 + (k + c) % 64) as f64 * 2f64.powi(54);
            values[first] = std::array::from_fn(large);
            values[second] = std::array::from_fn(|c| -large(c));
            // Their small partners, left alone, would not cancel.
            for i in [first, second] {
                values[partner(i)] = [0.0; 8];
            }
        }
        let weights: Vec<f64> = (0..n)
            .map(|i| (1 << (mix(couple(i)) >> 62)) as f64)
            .collect();
        let weight = |i: usize, x: f64| match x.abs() < 1.0 {
            true => x * weights[i],
            false => x,
        };
        let lengths = [
            BLOCK,
            2 * BLOCK,
            3 * BLOCK,
            8 * BLOCK,
            BLOCK * (SUM_CHUNK / BLOCK + 1),
            n,
        ];
        let mut bits = 0u64;
        let alone: Vec<[f64; 8]> = (lengths.iter())
            .map(|&len| {
                std::array::from_fn(|c| {
                    let column: Vec<f64> = (values[..len].iter().enumerate())
                        .map(|(i, x)| weight(i, x[c]))
                        .collect();
                    let alone = chunked_sum(&column, |_, x| x, Threads::ONE);
                    bits = bits.rotate_left(5) ^ alone.to_bits();
                    let at = format!("len={len} c={c}");
                    if len > SUM_CHUNK {
                        for tasks in [2, 3] {
                            let mut blocks = column.chunks(len.div_ceil(tasks));
                            let first = Sum2::of(blocks.next().unwrap(), |_, x| x);
                            let cut = blocks.fold(first, |sum, x| sum.merge(Sum2::of(x, |_, x| x)));
                            let cut = cut.total().to_bits();
                            assert_ne!(cut, alone.to_bits(), "{at}: {tasks} tasks sum alike");
                        }
                    }
                    // Large terms are multiples of 2^54, small ones of 2^-72: both sum exactly in `i128`, to zero.
                    let (large, small): (Vec<f64>, _) = column.iter().partition(|x| x.abs() >= 1.0);
                    let large: i128 = large.iter().map(|x| (x * 2f64.powi(-54)) as i128).sum();
                    let small: i128 = small.iter().map(|x| (x * 2f64.powi(72)) as i128).sum();
                    assert_eq!((large, small), (0, 0), "{at}: the terms cancel");
                    let magnitude: f64 = column.iter().map(|x| x.abs()).sum();
                    assert!(
                        alone.abs() <= sum2_bound(len, 0.0, magnitude),
                        "{at}: {alone}"
                    );
                    alone
                })
            })
            .collect();
        assert_eq!(bits, MAIN_BITS, "{bits:#x}: the summation tree moved");
        fn check<const K: usize>(
            values: &[[f64; 8]],
            weight: impl Fn(usize, f64) -> f64 + Sync,
            lengths: &[usize],
            alone: &[[f64; 8]],
        ) {
            let batch: Vec<[f64; K]> = values
                .iter()
                .map(|x| std::array::from_fn(|c| x[c]))
                .collect();
            let term = |i: usize, x: [f64; K]| x.map(|x| weight(i, x));
            for (&len, alone) in lengths.iter().zip(alone) {
                let x = &batch[..len];
                let sum = chunked_sum(x, term, Threads::ONE);
                for c in 0..K {
                    assert_eq!(
                        sum[c].to_bits(),
                        alone[c].to_bits(),
                        "K={K} len={len} c={c}"
                    );
                }
            }
            // Past the split: the budgets and pools reach the parallel summation tree.
            let three = Threads::Count(std::num::NonZeroUsize::new(3).unwrap());
            let sums = || {
                [
                    Threads::ONE,
                    three,
                    Threads::All,
                    Threads::All,
                    Threads::All,
                ]
                .map(|threads| chunked_sum(&batch, term, threads).map(f64::to_bits))
            };
            assert_pool_independent(sums);
            let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
            assert!(
                in_pool(2 * cores, sums) == in_pool(1, sums),
                "K={K}: {} threads",
                2 * cores
            );
            let alone = alone.last().unwrap().map(f64::to_bits);
            assert!(
                in_pool(1, sums).iter().all(|sum| sum[..] == alone[..K]),
                "K={K}"
            );
        }
        check::<1>(&values, weight, &lengths, &alone);
        check::<2>(&values, weight, &lengths, &alone);
        check::<3>(&values, weight, &lengths, &alone);
        check::<4>(&values, weight, &lengths, &alone);
        check::<5>(&values, weight, &lengths, &alone);
        check::<6>(&values, weight, &lengths, &alone);
        check::<7>(&values, weight, &lengths, &alone);
        check::<8>(&values, weight, &lengths, &alone);
    }

    /// [`Sum2`]'s bound for `n` terms of sum `exact` and magnitude `Σ|x|`: `u|Σx| + γ²ₙ₋₁Σ|x|`.
    fn sum2_bound(n: usize, exact: f64, magnitude: f64) -> f64 {
        let u = f64::EPSILON / 2.0;
        let gamma = (n - 1) as f64 * u / (1.0 - (n - 1) as f64 * u);
        u * exact.abs() + gamma * gamma * magnitude
    }
}
