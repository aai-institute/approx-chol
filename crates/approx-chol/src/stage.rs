//! What a build reports to inflight, and where it may be interrupted.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use inflight::{parallel::Threads, Interruption, Reports, Scope};

/// Which part of a build a scope is: the root of each staged call, and the one-shot call above its two stages. A stage counts each block's vertices once the block is made, heard about a thousandth of them at a time however many blocks there are, and every vertex once it completes.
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

/// Pivots between two safe points of a pivot loop. `wallclock_banded` (160k vertices, one block): a check at every pivot retires 0.70% more instructions than none, at every 2⁸th 0.02%, within the 0.2% spread, and its pivots take about 0.3 µs each, so a stop lands within about 0.1 ms.
const PIVOTS_PER_CHECK: usize = 1 << 8;

/// A stage of a build under way: its scope, where it may be interrupted, its count of `vertices`, which its progress runs to, and the threads its work may use, which a nested task narrows.
#[derive(Clone, Copy)]
pub(crate) struct Stage<'s> {
    scope: &'s Scope<'s, Build>,
    threads: Threads,
    vertices: u64,
    /// Vertices the scope hears at a time, so many small blocks take its lock about [`REPORTS`] times, not once a block.
    step: u64,
    /// Vertices done that the scope has not heard, a slot a pool thread.
    unheard: &'s [Slot],
}

/// One thread's unheard vertices, on a cache line of its own: on one shared counter, 2¹⁸ blocks of 4 vertices built 31% slower on four threads.
#[derive(Default)]
#[repr(align(128))]
struct Slot(AtomicU64);

/// A slot for each thread of the pool a stage under `threads` runs in, or one for the calling thread alone, which asks no pool: outside one, rayon would build its global pool.
fn slots(threads: Threads) -> usize {
    match threads {
        Threads::ONE => 1,
        _ => rayon::current_num_threads(),
    }
}

/// Reports a stage makes of its progress, about: a thread's last vertices short of a step wait for the stage's end.
const REPORTS: u64 = 1 << 10;

impl Stage<'_> {
    /// Runs `body` as a stage of `vertices` in `scope` under `threads`, after a safe point of its own, which a stage of isolated vertices, checking before no block, would otherwise lack; then counts every vertex done, isolated ones included, which no block counts.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it, or `body`'s error.
    pub(crate) fn counting<R, E: From<Interruption>>(
        scope: &Scope<'_, Build>,
        threads: Threads,
        vertices: usize,
        body: impl FnOnce(Stage<'_>) -> Result<R, E>,
    ) -> Result<R, E> {
        scope.check()?;
        let vertices = vertices as u64;
        let unheard: Box<[Slot]> = (0..slots(threads)).map(|_| Slot::default()).collect();
        let made = body(Stage {
            scope,
            threads,
            vertices,
            step: (vertices / REPORTS).max(1),
            unheard: &unheard,
        })?;
        scope.progress(vertices, Some(vertices));
        Ok(made)
    }

    /// The threads its work may use.
    pub(crate) fn threads(self) -> Threads {
        self.threads
    }

    /// The same stage, its work on `threads`: a task's nested budget.
    pub(crate) fn on(self, threads: Threads) -> Self {
        Self { threads, ..self }
    }

    /// A safe point.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it.
    pub(crate) fn check(self) -> Result<(), Interruption> {
        self.scope.check()
    }

    /// One block of `vertices`, as `make` makes it after a safe point, counted once it is made.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it, or `make`'s error.
    #[inline]
    pub(crate) fn block<R, E: From<Interruption>>(
        self,
        vertices: usize,
        make: impl FnOnce() -> Result<R, E>,
    ) -> Result<R, E> {
        self.block_as(vertices, make, |_| true)
    }

    /// As [`block`](Self::block), its vertices counted only if `done` holds of what `make` made: a block left to settle later is counted by a [`block`](Self::block) of its own once it settles.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it, or `make`'s error.
    #[inline]
    pub(crate) fn block_as<R, E: From<Interruption>>(
        self,
        vertices: usize,
        make: impl FnOnce() -> Result<R, E>,
        done: impl FnOnce(&R) -> bool,
    ) -> Result<R, E> {
        self.check()?;
        let made = make()?;
        if done(&made) {
            self.advance(vertices);
        }
        Ok(made)
    }

    /// A safe point at every [`PIVOTS_PER_CHECK`]-th of a loop's pivots, `pivot` counting them, but never at its first, which a check just passed, the block's own or the one after a first phase's merge: a block of fewer pivots checks only before it.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it.
    #[inline]
    pub(crate) fn every_pivots(self, pivot: usize) -> Result<(), Interruption> {
        match pivot % PIVOTS_PER_CHECK == PIVOTS_PER_CHECK - 1 {
            true => self.check(),
            false => Ok(()),
        }
    }

    /// Counts `vertices` more done, which the scope hears once a step of them is.
    fn advance(self, vertices: usize) {
        // A thread of another pool, or none, shares a slot.
        let at = rayon::current_thread_index().unwrap_or(0) % self.unheard.len();
        let Slot(slot) = &self.unheard[at];
        if slot.fetch_add(vertices as u64, Relaxed) + vertices as u64 >= self.step {
            // A thread sharing the slot may have taken them since.
            match slot.swap(0, Relaxed) {
                0 => {}
                by => self.scope.advance(by, Some(self.vertices)),
            }
        }
    }
}

/// Runs `body` under a default control, which never interrupts and which nothing hears: for tests of a build's parts.
#[cfg(test)]
pub(crate) fn unheard<R, E: inflight::Interrupting>(
    body: impl FnOnce(&Scope<'_, Build>) -> Result<R, E>,
) -> Result<R, E> {
    let outcome = inflight::try_run(inflight::Control::default(), Build::Factorize, body)?;
    Ok(outcome
        .completed()
        .expect("a default control never interrupts"))
}

/// Runs `body` as a stage of `vertices` under `threads` and a default control: for tests of a stage's parts.
#[cfg(test)]
pub(crate) fn unheard_stage<R, E: inflight::Interrupting + From<Interruption>>(
    threads: Threads,
    vertices: usize,
    body: impl FnOnce(Stage<'_>) -> Result<R, E>,
) -> Result<R, E> {
    unheard(|scope| Stage::counting(scope, threads, vertices, body))
}
