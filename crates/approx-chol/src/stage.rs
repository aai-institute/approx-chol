//! What a build reports to inflight, and where it may be interrupted.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use inflight::{parallel::Threads, Interruption, Level, Part, Reports, Scope, Tally};

use crate::ScalingOutcome;

/// Which part of a build a scope is: the root of each staged call, and the one-shot call above its two stages. A [`Form`](Self::Form) and a [`Factor`](Self::Factor) count vertices: a block's once it is made, a large one's as its pivots go, and all of them once the stage completes. A long count is heard a few thousand times at most, however many blocks there are.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Build {
    /// [`factorize_with`](crate::factorize_with) or [`factorize_complement`](crate::factorize_complement): a [`Reduce`](Self::Reduce), then a [`Factor`](Self::Factor), inside it.
    Factorize,
    /// [`Sgdd::reduce`](crate::Sgdd::reduce) or [`Complement::reduce_onto`](crate::Complement::reduce_onto). It counts nothing: how long it takes does not follow from the vertices.
    Reduce,
    /// [`Complement::form`](crate::Complement::form), counted in the kept side's vertices.
    Form,
    /// [`Sgdd::factor`](crate::Sgdd::factor), [`Complement::factor`](crate::Complement::factor) or [`FormedComplement::factor`](crate::FormedComplement::factor), counted in the factored matrix's vertices.
    Factor,
    /// A reduction reads its input and finds its connected components.
    Assemble,
    /// A reduction orders its vertices by component and sets the isolated ones aside.
    Arrange,
    /// A reduction scales one component that is not dominant by its rows to dominance by its Perron vector, converging on the policy's tolerance: its estimate is the worst row's violation at the best scales so far. It ends once they prove or refute dominance, else unsettled: at the policy's budget, where another solve brings them no nearer, or where a value leaves range. Where few steps proved it, it goes on toward a closer scaling.
    Scaling {
        /// A vertex of the component, which tells it from the others.
        first: usize,
        /// Its vertices.
        vertices: usize,
    },
}

/// What a build reports besides its progress.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BuildEvent {
    /// A CSR input, as a [`Build::Reduce`] starts.
    Csr {
        /// Its dimension.
        n: usize,
        /// Its stored entries.
        nnz: usize,
    },
    /// Any other input, as the [`FactorWidth2`](crate::input::FactorWidth2) it lowers to, as a [`Build::Reduce`] starts.
    FactorWidth2 {
        /// Its dimension.
        n: usize,
        /// Its columns.
        columns: usize,
    },
    /// What a [`Build::Reduce`] made: its coupled components, how many were scaled to dominance and by which vector, and how many clamped to it, by what their scaling proved.
    Reduced {
        /// Coupled components.
        coupled: usize,
        /// Of them, scaled by a null vector.
        null_vector: usize,
        /// Of them, scaled by a Perron vector.
        perron: usize,
        /// Of them, clamped within the policy's tolerance: [`Certified`](ScalingOutcome::Certified).
        certified: usize,
        /// Of them, clamped past it: [`Refuted`](ScalingOutcome::Refuted).
        refuted: usize,
        /// Of them, clamped before either was proven: [`Unsettled`](ScalingOutcome::Unsettled).
        unsettled: usize,
        /// How far the furthest clamped one stayed from dominance, `0` where none is.
        violation: f64,
    },
    /// How a [`Build::Scaling`] ended.
    Scaled {
        /// What it proved.
        outcome: ScalingOutcome,
        /// The CG steps it took.
        iterations: usize,
        /// How far its scaling stayed from dominance.
        violation: f64,
    },
    /// What a [`Build::Factor`] made.
    Factored {
        /// Its dimension.
        n: usize,
        /// Its elimination steps.
        steps: usize,
        /// Entries of `L` stored.
        nnz: usize,
        /// Bytes it holds.
        bytes: usize,
    },
}

impl std::fmt::Display for Build {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Scaling { first, vertices } => {
                write!(
                    f,
                    "scaling the component at vertex {first}: {vertices} vertices"
                )
            }
            _ => f.write_str(self.name()),
        }
    }
}

impl std::fmt::Display for BuildEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Csr { n, nnz } => write!(f, "input: CSR, n = {n}, {nnz} entries"),
            Self::FactorWidth2 { n, columns } => {
                write!(f, "input: factor-width-2, n = {n}, {columns} columns")
            }
            Self::Reduced {
                coupled,
                null_vector,
                perron,
                certified,
                refuted,
                unsettled,
                violation,
            } => {
                write!(
                    f,
                    "coupled components: {coupled}; scaled to dominance: {null_vector} by a null vector, {perron} by a Perron vector; clamped: "
                )?;
                match certified + refuted + unsettled {
                    0 => f.write_str("none"),
                    _ => write!(
                        f,
                        "{certified} certified, {refuted} refuted, {unsettled} unsettled, violation up to {violation:.3e}"
                    ),
                }
            }
            Self::Scaled {
                outcome,
                iterations,
                violation,
            } => write!(
                f,
                "{outcome} after {iterations} CG steps, violation {violation:.3e}"
            ),
            Self::Factored {
                n,
                steps,
                nnz,
                bytes,
            } => write!(
                f,
                "factor: n = {n}, {steps} steps, nnz(L) = {nnz}, {}",
                inflight::log::Bytes(bytes)
            ),
        }
    }
}

impl Reports for Build {
    type Event = BuildEvent;

    fn name(&self) -> &'static str {
        match self {
            Self::Factorize => "factorize",
            Self::Reduce => "reduce",
            Self::Form => "form",
            Self::Factor => "factor",
            Self::Assemble => "assemble",
            Self::Arrange => "arrange",
            Self::Scaling { .. } => "scaling",
        }
    }

    /// A build and its stages are what a caller wants a line for at INFO; a stage's passes and a component's scaling at DEBUG.
    fn level(&self) -> Level {
        match self {
            Self::Factorize | Self::Reduce | Self::Form | Self::Factor => Level::Info,
            Self::Assemble | Self::Arrange | Self::Scaling { .. } => Level::Debug,
        }
    }
}

/// One count over a [`factorize_with`](crate::factorize_with) build of an `n`-vertex matrix: its [`Factor`](Build::Factor)'s `n` vertices, as its [`Reduce`](Build::Reduce) counts none. Hand it a closure with [`Tally::on_progress`], or poll it. The closure runs under the count's lock: one that uses rayon can steal another block of the build and wait there for itself.
///
/// ```
/// # use approx_chol::{factorize_progress, factorize_with, input::CsrRef, Config, Control, ScalingPolicy};
/// # let input = CsrRef::new(2, &[0u32, 2, 4], &[0u32, 1, 0, 1], &[2.0, -1.0, -1.0, 2.0])?;
/// let bar = factorize_progress(2).on_progress(|done, total| eprintln!("{done}/{total:?}"));
/// let factor = factorize_with(input, Config::default(), ScalingPolicy::default(), Control::listening(&bar))?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub fn factorize_progress(n: usize) -> Tally<Build> {
    Tally::summing(|stage| matches!(stage, Build::Factor)).with_total(n as u64)
}

/// Pivots between two safe points of a pivot loop. `wallclock_banded` (160k vertices, one block): a check at every pivot retires 0.70% more instructions than none, at every 2⁸th 0.02%, within the 0.2% spread, and its pivots take about 0.3 µs each, so a stop lands within about 0.1 ms.
const PIVOTS_PER_CHECK: usize = 1 << 8;

/// Fewer vertices of blocks than this run on a thread between two of its safe points before blocks: a block checks before itself once its vertices and those made since the thread's last such check reach it, so one this large always does, and a failed check leaves every later block on the thread checking. Larger work has safe points inside its blocks. `pairs1m` (500k two-vertex blocks, one thread) under a deadline: a check before every block, its clock read, cost 18 ns a block in reduce and 9 in factor; 32 vertices are 1–4 µs of work there.
const VERTICES_PER_CHECK: u64 = 32;

/// A stage of a build under way: its scope, where it may be interrupted, its count of `vertices`, which its progress runs to, and the threads its work may use, which a nested task narrows.
#[derive(Clone, Copy)]
pub(crate) struct Stage<'s> {
    scope: &'s Scope<'s, Build>,
    threads: Threads,
    /// `None` for a stage whose vertices are not its work: it checks as any stage does and reports no count.
    count: Option<inflight::Work<'s, Build>>,
    /// The pivots of the block being made, which fill its part of the count as they go.
    pivots: Option<inflight::Work<'s, Build>>,
    /// The block's part of the count.
    block: Option<&'s Part<'s, Build>>,
    /// Vertices of blocks each pool thread began since its last safe point before a block, [`VERTICES_PER_CHECK`]'s count; a thread of another pool sharing the slot may lose one, which only moves a check.
    slots: &'s [Slot],
}

/// One thread's count, on a cache line of its own.
#[derive(Default)]
#[repr(align(128))]
struct Slot(AtomicU64);

/// A slot for each thread of the pool a stage under `threads` runs in, or one for the calling thread alone, which asks no pool: outside one, rayon would build its global pool. A forked child whose parent used that pool has one too.
fn slots(threads: Threads) -> usize {
    match threads {
        Threads::ONE => 1,
        _ => Threads::All.tasks(),
    }
}

impl<'s> Stage<'s> {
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
        Self::run(scope, threads, Some(vertices), body)
    }

    /// As [`counting`](Self::counting), reporting no count: for a stage whose time its vertices do not measure, as a reduction's, which goes into the scalings its components need.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it, or `body`'s error.
    pub(crate) fn checking<R, E: From<Interruption>>(
        scope: &Scope<'_, Build>,
        threads: Threads,
        body: impl FnOnce(Stage<'_>) -> Result<R, E>,
    ) -> Result<R, E> {
        Self::run(scope, threads, None, body)
    }

    fn run<R, E: From<Interruption>>(
        scope: &Scope<'_, Build>,
        threads: Threads,
        counted: Option<usize>,
        body: impl FnOnce(Stage<'_>) -> Result<R, E>,
    ) -> Result<R, E> {
        scope.check()?;
        let count = counted.map(|vertices| scope.count(vertices, "vertices"));
        let slots: Box<[Slot]> = (0..slots(threads)).map(|_| Slot::default()).collect();
        let made = body(Stage {
            scope,
            threads,
            count,
            pivots: None,
            block: None,
            slots: &slots,
        })?;
        if let Some(count) = count {
            count.complete();
        }
        Ok(made)
    }

    /// The stage's scope, which its passes and scalings open their own in.
    pub(crate) fn scope(self) -> &'s Scope<'s, Build> {
        self.scope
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

    /// One block of `vertices`, as `make` makes it under the block's own stage, after a safe point when [`VERTICES_PER_CHECK`] makes one due, counted as its approximate elimination goes and in full once it is made.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it, or `make`'s error.
    #[inline]
    pub(crate) fn block<R, E: From<Interruption>>(
        self,
        vertices: usize,
        make: impl FnOnce(Stage<'_>) -> Result<R, E>,
    ) -> Result<R, E> {
        let part = self.count.map(|count| count.part(vertices));
        let (Slot(slot), vertices) = (self.slot(), vertices as u64);
        let unchecked = slot.load(Relaxed) + vertices;
        if unchecked >= VERTICES_PER_CHECK {
            // Due until a check passes, so after an interruption every block fails its own.
            slot.store(VERTICES_PER_CHECK, Relaxed);
            self.check()?;
            slot.store(vertices, Relaxed);
        } else {
            slot.store(unchecked, Relaxed);
        }
        let made = make(Stage {
            block: part.as_ref(),
            ..self
        })?;
        if let Some(part) = part {
            part.complete();
        }
        Ok(made)
    }

    /// The same stage, whose block makes `pivots` in every loop it runs, which may be more than its vertices (a frustrated block pivots both sheets of its cover): [`every_pivots`](Self::every_pivots) counts them.
    pub(crate) fn pivoting(self, pivots: usize) -> Self {
        let pivots = self.block.map(|block| block.count(pivots));
        Self { pivots, ..self }
    }

    /// The same stage for a block factored again: the first factor filled its part of the count.
    pub(crate) fn again(self) -> Self {
        Self {
            block: None,
            ..self
        }
    }

    /// A safe point before every [`PIVOTS_PER_CHECK`]-th of a loop's pivots, `pivot` the zero-based index, so the pivots already completed in this loop; a block of fewer pivots has none inside. Each counts the pivots completed since the last one as their share of the block's vertices, so one large block moves its stage's progress as it goes.
    ///
    /// # Errors
    /// The call's interruption, once one has interrupted it.
    #[inline]
    pub(crate) fn every_pivots(self, pivot: usize) -> Result<(), Interruption> {
        if pivot % PIVOTS_PER_CHECK != PIVOTS_PER_CHECK - 1 {
            return Ok(());
        }
        if let Some(pivots) = self.pivots {
            // The first check in each loop follows 255 pivots, later checks follow 256.
            pivots.advance(pivot.min(PIVOTS_PER_CHECK));
        }
        self.check()
    }

    /// This thread's slot; a thread of another pool, or none, shares one.
    fn slot(self) -> &'s Slot {
        &self.slots[rayon::current_thread_index().unwrap_or(0) % self.slots.len()]
    }
}

/// Runs `body` under a default control, which never interrupts and which nothing hears: for tests of a build's parts.
#[cfg(test)]
pub(crate) fn unheard<R, E: inflight::Interrupting>(
    body: impl FnOnce(&Scope<'_, Build>) -> Result<R, E>,
) -> Result<R, E> {
    inflight::try_run(inflight::Control::default(), Build::Factorize, body)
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
