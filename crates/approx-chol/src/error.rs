use inflight::{Interrupting, Interruption};

/// Why a build stopped short: a valid input that did not reduce, a block too large or a sum computed from it outside the representable range, each `vertex` in `A`'s numbering; or its control's interruption.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildError {
    /// The block passes `1/ε` vertices: floor weights in series would fall below `MIN_POSITIVE`.
    TooLarge {
        /// The component's lowest vertex.
        vertex: usize,
    },
    /// The row whose computed value left the representable range, in `A`'s numbering; a block left with no representable ground names the first row its float-or-ground rule marks a ground, else its row of the largest residue.
    OutOfRange {
        /// The offending row.
        vertex: usize,
    },
    /// The [`null_vector`](crate::input::CsrRef::null_vector) given is not one: the component of `vertex` is not singular, or not on it.
    NotNull {
        /// The component's row furthest from balance on it.
        vertex: usize,
    },
    /// The build's control interrupted it at a safe point; it left nothing behind. A reduce on several threads returns the first error in block order, so a block's own error can win over an interruption another block met at the same time.
    Interrupted(Interruption),
}

impl core::fmt::Display for BuildError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooLarge { vertex } => {
                write!(f, "the block of vertex {vertex} passes 1/ε vertices")
            }
            Self::OutOfRange { vertex } => {
                write!(
                    f,
                    "a value at vertex {vertex} is outside the representable range"
                )
            }
            Self::NotNull { vertex } => {
                write!(f, "the null vector given is not one at vertex {vertex}")
            }
            Self::Interrupted(reason) => match reason {
                Interruption::Signal => f.write_str("the build was interrupted by a signal"),
                Interruption::Deadline => f.write_str("the build ran out of time"),
                Interruption::Requested => f.write_str("the build was interrupted on request"),
                Interruption::Rule(rule) => write!(f, "the build was stopped by the rule {rule}"),
                _ => write!(f, "the build was interrupted: {reason:?}"),
            },
        }
    }
}

impl std::error::Error for BuildError {}

impl From<Interruption> for BuildError {
    fn from(reason: Interruption) -> Self {
        Self::Interrupted(reason)
    }
}

impl Interrupting for BuildError {
    fn interruption(&self) -> Option<Interruption> {
        match self {
            Self::Interrupted(reason) => Some(*reason),
            _ => None,
        }
    }
}
