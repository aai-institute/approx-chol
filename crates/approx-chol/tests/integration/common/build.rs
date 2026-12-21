//! The build calls under a default control, which never interrupts: tests not about interruption call them as before.

use approx_chol::input::{BipartiteFactorWidth2, Input, Side};
use approx_chol::{ApproxInverse, BuildError, Config, Control, Real, ScalingPolicy};
use num_traits::PrimInt;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use inflight::{Interrupt, Interruption};

/// A control that never interrupts and that nothing hears.
pub fn none() -> Control<'static, approx_chol::Build> {
    Control::default()
}

/// [`approx_chol::factorize_with`] under a default control.
pub fn factorize_with<'a, T, I, M>(
    input: M,
    config: Config,
    scaling: ScalingPolicy,
) -> Result<ApproxInverse<T>, BuildError>
where
    T: Real,
    I: PrimInt + Sync + 'a,
    M: Into<Input<'a, T, I>>,
{
    approx_chol::factorize_with(input, config, scaling, Control::default())
}

/// [`factorize_with`] under the default config and the default policy without its shift, which settles.
pub fn factorize_settled<'a, T, I, M>(input: M) -> Result<ApproxInverse<T>, BuildError>
where
    T: Real,
    I: PrimInt + Sync + 'a,
    M: Into<Input<'a, T, I>>,
{
    let settling = ScalingPolicy::default().with_shift(0.0);
    factorize_with(input, Config::default(), settling.expect("a valid policy"))
}

/// [`approx_chol::factorize_complement`] under a default control.
pub fn factorize_complement<T: Real, I: PrimInt + Sync>(
    input: BipartiteFactorWidth2<'_, T, I>,
    kept: Side,
    config: Config,
    scaling: ScalingPolicy,
) -> Result<ApproxInverse<T>, BuildError> {
    approx_chol::factorize_complement(input, kept, config, scaling, Control::default())
}

/// Counts the checks it is asked, never interrupting.
#[derive(Default)]
pub struct Counted(AtomicUsize);

impl Counted {
    /// The checks asked so far.
    pub fn checks(&self) -> usize {
        self.0.load(Relaxed)
    }
}

impl Interrupt for Counted {
    fn check(&self) -> ControlFlow<Interruption> {
        self.0.fetch_add(1, Relaxed);
        ControlFlow::Continue(())
    }
}
