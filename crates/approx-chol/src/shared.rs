//! Every stage at `f64`, compiled once into a debug build of the library. Generic code is compiled where it is first used, so without this each test binary, example and binding compiles the whole solver again; rustc links them to this copy below `opt-level = 2`. `f32` is left out: the Python extension never uses it, and the tests build no slower without it.

use crate::input::{BipartiteFactorWidth2, Input, Side};
use crate::{
    ApproxInverse, BuildError, Complement, Config, Control, MatrixMut, Real, ScalingPolicy, Sgdd,
    Threads,
};

type Stages<T> = fn(
    Input<'_, T, u32>,
    BipartiteFactorWidth2<'_, T, u32>,
    &mut dyn MatrixMut<T>,
) -> Result<[ApproxInverse<T>; 3], BuildError>;

#[used]
static F64: Stages<f64> = stages;

/// Never called: it only names each stage.
fn stages<T: Real>(
    input: Input<'_, T, u32>,
    bipartite: BipartiteFactorWidth2<'_, T, u32>,
    block: &mut dyn MatrixMut<T>,
) -> Result<[ApproxInverse<T>; 3], BuildError> {
    let (config, scaling, threads) = (Config::default(), ScalingPolicy::default(), Threads::All);
    let none = Control::default;
    let complement = Complement::reduce_onto(bipartite, Side::Left, scaling, threads, none())?;
    let formed = complement.clone().form(config, threads, none())?;
    let factors = [
        Sgdd::reduce(input, scaling, threads, none())?.factor(config, threads, none())?,
        complement.factor(config, threads, none())?,
        formed.factor(threads, none())?,
    ];
    let _ = factors[0].apply(block, threads);
    Ok(factors)
}
