//! What a build reports to inflight, and where it may be interrupted.

use inflight::{Interruption, Reports, Scope};

/// Which part of a build a scope is: the root of each staged call, and the one-shot call above its two stages. A stage counts every vertex once it completes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Build {
    /// [`factorize_with`](crate::factorize_with) or [`factorize_complement`](crate::factorize_complement): a [`Reduce`](Self::Reduce), then a [`Factor`](Self::Factor), inside it.
    Factorize,
    /// [`Sgdd::reduce`](crate::Sgdd::reduce) or [`Complement::reduce_onto`](crate::Complement::reduce_onto), counted in the input's vertices.
    Reduce,
    /// [`Complement::form`](crate::Complement::form), counted in the kept side's vertices.
    Form,
    /// [`Sgdd::factor`](crate::Sgdd::factor), [`Complement::factor`](crate::Complement::factor) or [`FormedComplement::factor`](crate::FormedComplement::factor), counted in the factored matrix's vertices.
    Factor,
}

/// What a build reports besides its progress: nothing yet.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuildEvent {}

impl Reports for Build {
    type Event = BuildEvent;

    fn name(&self) -> &'static str {
        match self {
            Self::Factorize => "factorize",
            Self::Reduce => "reduce",
            Self::Form => "form",
            Self::Factor => "factor",
        }
    }
}

/// Runs `body` as a stage of `vertices` in `scope`, after a safe point of its own; then counts every vertex done.
///
/// # Errors
/// The call's interruption, once one has interrupted it, or `body`'s error.
pub(crate) fn counting<R, E: From<Interruption>>(
    scope: &Scope<'_, Build>,
    vertices: usize,
    body: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    scope.check()?;
    let made = body()?;
    let vertices = vertices as u64;
    scope.progress(vertices, Some(vertices));
    Ok(made)
}
