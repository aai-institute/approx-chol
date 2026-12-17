//! What a build reports to inflight, and where it may be interrupted.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use inflight::{parallel::Threads, Interruption, Reports, Scope, Tally};

/// Which part of a build a scope is: the root of each staged call, and the one-shot call above its two stages. A stage counts each block's vertices once the block is made, a pivot loop's as it passes each safe point, heard about a thousandth of them at a time however many blocks there are, and every vertex once it completes.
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

/// What a build reports besides its progress.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BuildEvent {
    /// The input, as a [`Build::Reduce`] starts: its kind, `n` and its stored entries or columns.
    Input {
        /// `"CSR"` or `"factor-width-2"`.
        kind: &'static str,
        /// Its dimension.
        n: usize,
        /// A CSR's stored entries, a factor's columns.
        entries: usize,
    },
    /// What a [`Build::Reduce`] made: its coupled components, how many were scaled to dominance and by which vector, how many clamped.
    Reduced {
        /// Coupled components.
        coupled: usize,
        /// Of them, scaled by a null vector.
        null_vector: usize,
        /// Of them, scaled by a Perron vector.
        perron: usize,
        /// Of them, clamped to dominance.
        clamped: usize,
    },
    /// A component the reduction clamped to dominance, with its violation.
    Clamped {
        /// The component's position among the coupled ones.
        component: usize,
        /// How far its scaling stayed from dominance.
        violation: f64,
    },
    /// A component grounded or floated on a scaling that did not settle.
    GroundingUnproven {
        /// The component's position among the coupled ones.
        component: usize,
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
        f.write_str(self.name())
    }
}

impl std::fmt::Display for BuildEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Input { kind, n, entries } => {
                write!(f, "input: {kind}, n = {n}, {entries} entries")
            }
            Self::Reduced {
                coupled,
                null_vector,
                perron,
                clamped,
            } => write!(
                f,
                "{coupled} coupled components; scaled to SDDM: {null_vector} by a null vector, {perron} by a Perron vector; {clamped} clamped"
            ),
            Self::Clamped {
                component,
                violation,
            } => write!(f, "component {component} clamped to dominance, violation {violation:.3e}"),
            Self::GroundingUnproven { component } => {
                write!(f, "component {component} grounded on a scaling that did not settle")
            }
            Self::Factored {
                n,
                steps,
                nnz,
                bytes,
            } => write!(
                f,
                "factor: n = {n}, {steps} steps, nnz(L) = {nnz}, {:.1} MiB",
                bytes as f64 / f64::from(1u32 << 20)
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
        }
    }
}

/// One count over a [`factorize_with`](crate::factorize_with) build of an `n`-vertex matrix: its [`Reduce`](Build::Reduce), then its [`Factor`](Build::Factor), each counting the `n` vertices, so `total` is `2n` from the first count. Hand it a closure with [`Tally::on_progress`], or poll it.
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
    Tally::summing(|stage| matches!(stage, Build::Reduce | Build::Factor)).with_total(2 * n as u64)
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
    vertices: u64,
    /// Vertices the scope hears at a time, so many small blocks take its lock about [`REPORTS`] times, not once a block.
    step: u64,
    /// Each pool thread's counts.
    slots: &'s [Slot],
    /// The block being made, whose pivot loops count its vertices as they go.
    block: Option<&'s BlockCount>,
}

/// A block's vertices, the pivots its elimination will make, which may be more (a frustrated block pivots both sheets of its cover), and the pivots its checks passed: each check counts the block's vertices in proportion, so the count reaches them only as the elimination ends.
struct BlockCount {
    vertices: u64,
    /// Zero until the elimination states them: then a pivot counts as a vertex.
    pivots: AtomicU64,
    passed: AtomicU64,
    /// Vertices counted so far, never past `vertices`.
    counted: AtomicU64,
}

/// One thread's counts, on a cache line of its own: on one shared counter, 2¹⁸ blocks of 4 vertices built 31% slower on four threads.
#[derive(Default)]
#[repr(align(128))]
struct Slot {
    /// Vertices done that the scope has not heard.
    unheard: AtomicU64,
    /// Vertices of blocks begun since the thread's last safe point before a block, [`VERTICES_PER_CHECK`]'s count; a thread of another pool sharing the slot may lose one, which only moves a check.
    unchecked: AtomicU64,
}

/// A slot for each thread of the pool a stage under `threads` runs in, or one for the calling thread alone, which asks no pool: outside one, rayon would build its global pool.
fn slots(threads: Threads) -> usize {
    match threads {
        Threads::ONE => 1,
        _ => rayon::current_num_threads(),
    }
}

/// Reports a stage makes of its progress, about: a thread's last vertices short of a step wait for the stage's end.
const REPORTS: u64 = 1 << 10;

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
        scope.check()?;
        let vertices = vertices as u64;
        let slots: Box<[Slot]> = (0..slots(threads)).map(|_| Slot::default()).collect();
        let made = body(Stage {
            scope,
            threads,
            vertices,
            step: (vertices / REPORTS).max(1),
            slots: &slots,
            block: None,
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
        make: impl FnOnce(Stage<'_>) -> Result<R, E>,
        done: impl FnOnce(&R) -> bool,
    ) -> Result<R, E> {
        let (slot, vertices) = (self.slot(), vertices as u64);
        let unchecked = slot.unchecked.load(Relaxed) + vertices;
        if unchecked >= VERTICES_PER_CHECK {
            // Due until a check passes, so after an interruption every block fails its own.
            slot.unchecked.store(VERTICES_PER_CHECK, Relaxed);
            self.check()?;
            slot.unchecked.store(vertices, Relaxed);
        } else {
            slot.unchecked.store(unchecked, Relaxed);
        }
        let block = BlockCount {
            vertices,
            pivots: AtomicU64::new(0),
            passed: AtomicU64::new(0),
            counted: AtomicU64::new(0),
        };
        let made = make(Stage {
            block: Some(&block),
            ..self
        })?;
        let counted = block.counted.into_inner();
        if done(&made) {
            self.advance(slot, vertices - counted);
        } else {
            debug_assert_eq!(counted, 0, "a block left to settle counts in full later");
        }
        Ok(made)
    }

    /// States the pivots the block's elimination will make, in every loop it runs, so [`every_pivots`](Self::every_pivots) counts each check's share of the block's vertices.
    pub(crate) fn pivoting(self, pivots: usize) {
        if let Some(block) = self.block {
            block.pivots.store(pivots as u64, Relaxed);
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
        if let Some(block) = self.block {
            // The first check in each loop follows 255 pivots, later checks follow 256.
            let completed = pivot.min(PIVOTS_PER_CHECK) as u64;
            let passed = block.passed.fetch_add(completed, Relaxed) + completed;
            let pivots = match block.pivots.load(Relaxed) {
                0 => block.vertices,
                pivots => pivots,
            };
            let share = u128::from(block.vertices) * u128::from(passed) / u128::from(pivots.max(1));
            let target = block.vertices.min(share as u64);
            let before = block.counted.fetch_max(target, Relaxed);
            if target > before {
                self.advance(self.slot(), target - before);
            }
        }
        self.check()
    }

    /// This thread's slot; a thread of another pool, or none, shares one.
    fn slot(self) -> &'s Slot {
        &self.slots[rayon::current_thread_index().unwrap_or(0) % self.slots.len()]
    }

    /// Counts `vertices` more done on `slot`, which the scope hears once a step of them is.
    fn advance(self, slot: &Slot, vertices: u64) {
        let unheard = &slot.unheard;
        if unheard.fetch_add(vertices, Relaxed) + vertices >= self.step {
            // A thread sharing the slot may have taken them since.
            match unheard.swap(0, Relaxed) {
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
