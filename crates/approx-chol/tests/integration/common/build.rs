//! The build calls under a default control, which never interrupts: tests not about interruption call them as before.

use approx_chol::input::{BipartiteFactorWidth2, Input, Side};
use approx_chol::{ApproxInverse, BuildError, Config, Control, Real, ScalingPolicy};
use num_traits::PrimInt;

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

/// [`approx_chol::factorize_complement`] under a default control.
pub fn factorize_complement<T: Real, I: PrimInt + Sync>(
    input: BipartiteFactorWidth2<'_, T, I>,
    kept: Side,
    config: Config,
    scaling: ScalingPolicy,
) -> Result<ApproxInverse<T>, BuildError> {
    approx_chol::factorize_complement(input, kept, config, scaling, Control::default())
}
