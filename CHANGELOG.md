# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The Python GIL release tests now wait up to half a switch interval for the spinning thread to run. On a busy macOS runner they could falsely report that `factorize` held the GIL. ([#717])

## [0.11.7] - 2026-12-30

### Fixed

- Python: where the OS refuses the threads of the pool, as at a container's thread limit, a call with `threads` other than 1 runs on one thread and issues a `RuntimeWarning`, to the same result; it raised a `PanicException`. ([#716])

## [0.11.6] - 2026-12-29

### Fixed

- Python: a large build no longer raises a `PanicException` where the OS refuses it a thread, as at a container's thread limit; Ctrl-C and its log then wait for its end. With `threads` above 1, rayon's pool must still start. ([aai-institute/inflight#155])

### Changed

- Needs inflight 0.9.5.

## [0.11.5] - 2026-12-29

### Fixed

- Frustrated blocks with many columns a cell build about as fast as in 0.11.3 again, at worst in twice the time. 0.11.4 took up to 13 times as long.
- Blocks built from columns keep more of the weak grounds that were dropped or raised as rounding: on heavy rows, and in blocks scaled by iteration. A direct solve could be off by any factor, and still can in `f32`, in scaled frustrated blocks, or behind a coupling weaker than the ground. ([#704], [#709])

### Changed

- For that speed, a frustrated block again drops a weak ground stated only by a repeated observation of opposite sign, at a vertex with many entries, as in 0.11.3. ([#698])
- An `Sddm` keeps every surplus of a component that does not float, however small. If yours come from a subtraction, set those within `16ε` of the diagonal to zero. ([#704])

## [0.11.4] - 2026-12-28

### Fixed

- Blocks built from columns keep weak grounds that were dropped as rounding: at a vertex with many entries, beside a repeated observation of opposite sign, and in scaled blocks. A direct solve could be off by any factor. ([#637], [#695], [#698], [#700])
- In `f64`, a singular block built from columns whose rows are short of dominance by less than 1e-9 is scaled by its null vector instead of clamped. On a ring of 100,000 vertices a direct solve was off by up to 20%. ([#296])
- `f32` solves of a bipartite block no longer drift beside a vertex of high degree, where they could be several times too large. They take a few percent longer, 5–22% with eight right-hand sides, and `scratch` may grow. ([#689])

## [0.11.3] - 2026-12-26

### Fixed

- `f32` solves no longer drift beside a vertex of high degree or a very light one, except in a grounded bipartite block. Factors of floating blocks change; small ones take up to 10% longer to build, and `scratch` may grow slightly. ([#654], [#687], [#691])
- Solves with widely spread scales keep their smallest entries. ([#688])
- Python: long calls on small matrices release the GIL, so other threads run and Ctrl-C works. ([#460])

## [0.11.2] - 2026-12-25

### Changed

- Blocks of nine columns or more solve up to 2.7 times as fast on several threads; `scratch` may grow, up to 7.1 times on eight. ([#676], [#678])
- Needs inflight 0.9.3.

## [0.11.1] - 2026-12-24

### Changed

- Applies at several threads solve components of unequal size at once, and tiny ones beside large ones: on four and eight threads 1.2 to 3 times as fast where that pays. `scratch` grows where more of them run at once, and a factor by 8 bytes a component. ([#629])
- Needs inflight 0.9.1.

## [0.11.0] - 2026-12-23

Breaking: the default scaling suits a preconditioner, not a direct solve, and `Threads`, `Control` and the column blocks are inflight 0.9's. Upgrading: [MIGRATING.md](MIGRATING.md).

### Added

- `ApproxInverse::bytes` and `pack_scratch`.
- `CsrRef::in_place` sorts the caller's own arrays instead of copies, and its `rounded_to` names the type whose rounding the symmetry check allows. ([#628], [#634])
- `factorize_progress(n)` counts a whole `factorize_with` build as one, for a single progress bar. ([#620])
- `BuildEvent` reports a build's input, scalings, clamps and factor size, by level. `Build` implements `Display` and gains `Assemble`, `Arrange` and `Scaling`. ([aai-institute/inflight#91])
- Python: builds log to the `approx_chol` logger, and `approx-chol[progress]` adds a progress bar. ([aai-institute/inflight#91])

### Changed

- **Breaking:** `ScalingPolicy::default()` is `3e-5` in at most `256` steps, from `1e-9` in `2048`, and scaling stops soon after it reaches the tolerance. Large scaled builds are several times faster; a single solve is less exact. ([#623])
- **Breaking:** a singular block that needs scaling is grounded, so `solve` no longer projects its null vector out; as a `FactorWidth2` it still floats. As CSR, PCG can stall on a right-hand side with as little as `1e-12` of its norm along the null vector. ([#645])
- **Breaking:** `Threads`, `Control`, `Interruption`, `MatrixMut`, `ColumnMajor`, `Columns` and `LayoutError` are inflight 0.9's.
- Singular scaled CSR blocks take more memory to build, and those with hubs up to 1.5 times as long. ([#645], [#669])
- Most scaled blocks report a `Certified` clamp; Python warns only of `Refuted` and `Unsettled` ones. ([#646])
- Nine columns or more are solved on several threads where the components leave some idle; `scratch` then grows with the thread budget. ([#656])
- Faster applies to 8 columns or more.
- Progress moves within a large block, and a Reduce reports none. ([#606])
- `InputError::NotSymmetric` says how to make the matrix symmetric. ([#639])

### Fixed

- `f32` factors no longer drift with a vertex's degree; `f32` builds take more memory. ([#631])
- A block barely short of dominance keeps its larger grounds. ([#627])
- A `FactorWidth2` whose entry ratios overflow no longer gets a wrong null vector. ([#638])
- A progress callback that uses rayon no longer deadlocks the build.
- Python: a forked child no longer hangs or crashes. ([#630])
- Python: `float32` matrices symmetric to `float32` rounding are accepted. ([#628])
- Python: `Config` and `ScalingPolicy` pickle and copy with every field. ([#635])
- Python: a scaling warning names the line that called `factorize`. ([#636])

## [0.10.0] - 2026-12-16

Breaking: builds take an inflight `Control`, reductions list components, and `Threads` is inflight 0.6's. Upgrading: [MIGRATING.md](MIGRATING.md).

### Added

- A build can be interrupted and observed through an inflight `Control`: a deadline or flag stops it at its next safe point, also inside a block, and a listener hears its progress in vertices. Scopes are `Build::Factorize`, `Reduce`, `Form` and `Factor`; `Control` and `Interruption` are re-exported. ([#526])
- Python `factorize(..., timeout=)` raises `TimeoutError` past its deadline. Above 32768 stored entries, where the build releases the GIL, Ctrl-C raises `KeyboardInterrupt`, and an exception from any Python signal handler ends the build. ([#526])
- `ApproxInverse::nnz`.
- `ReducedComponent::scale_vector` and `grounding_unproven`.

### Changed

- **Breaking:** `factorize_with`, `factorize_complement`, `Sgdd::reduce` and `factor`, `Complement::reduce_onto`, `form` and `factor`, and `FormedComplement::factor` take a `Control` last. Those that returned no error now return `Result<_, BuildError>`; an interrupted build returns `BuildError::Interrupted`. `factorize` is unchanged. ([#526])
- **Breaking:** `Sgdd::clamps`, `Complement::clamps` and `Clamped` are `components()` and `ReducedComponent`, one per coupled component, unclamped ones included.
- **Breaking:** `Threads` is inflight 0.6's. ([#591])
- Faster complement formation at high copy counts. ([#591])
- The minimum Rust is 1.88.

### Fixed

- Under `Threads::Count(n)`, a parallel loop whose length `n` does not divide uses all `n` threads. ([#591])

## [0.9.0] - 2026-12-01

Breaking: `Threads` is inflight's, and factors saved by 0.8 no longer load. Upgrading: [MIGRATING.md](MIGRATING.md).

### Added

- `Complement::form` and `FormedComplement::factor` split `Complement::factor`, so one complement can be formed while another factors. ([#540])

### Changed

- **Breaking:** `Threads` is inflight 0.5's and no longer converts from faer's `Par`. ([#535])
- **Breaking:** persisted factors are format `0x4143_0010`. ([#535])
- A complement's setup runs in parallel, with the same bits. ([#538], [#539])
- The crate holds no `unsafe`. ([#535])

### Fixed

- A parallel loop's task size no longer overflows on very long inputs. ([#535])

## [0.8.3] - 2026-11-30

Factors differ from 0.8.2 on grids, AKM and random graphs.

### Changed

- Fewer PCG iterations on grids and faster AKM builds, from a revised elimination order. ([#530])
- Faster grounded Gram rings. ([#532])

### Fixed

- A grounded factor-width-2 Gram block no longer keeps null-vector rounding as a ground. ([#524])

## [0.8.2] - 2026-11-24

The elimination order changed, so factors differ from 0.8.1 on most inputs.

### Changed

- The elimination order merges fill on pairs already held and eliminates local minima first: fewer PCG iterations on most inputs, faster fixed-effects and power-law builds with less peak memory. ([#501], [#502], [#503], [#504], [#523], [#527])
- Faster setup and fill sampling, and less peak memory on fill-heavy builds. ([#509], [#510], [#514], [#515], [#520])
- A block elimination no longer stores its transpose. ([#497])
- Faster multi-column solves of large singular blocks; last bits may change past 32768 rows. ([#517])
- Floating bipartite solves drop a redundant gauge shift; last bits change. ([#499])

### Fixed

- Dominance scaling no longer inflates the clamp when ρ is within tolerance above 1. ([#341])
- An exact Gram null vector no longer reports a clamp from its own rounding, nor drops a real ground inside it. ([#210], [#513])
- Signed AC2: a cancelled pivot's ground edge gets the split's copies. ([#507])

## [0.8.1] - 2026-11-11

### Changed

- `CoverSurplus::Auto` decides a sampled complement's cover on the complement's exact off-diagonal, before sampling.

### Fixed

- A sampled complement no longer carries 0.8.0's extra fill. ([#437])

## [0.8.0] - 2026-11-11

Upgrading from 0.7: [MIGRATING.md](MIGRATING.md).

### Added

- `ApproxInverse::apply` and `apply_with` solve a block of right-hand sides, a `MatrixMut` (a slice, `[T; K]` rows, `ColumnMajor` or `Columns`), each column bit for bit as alone; `scratch` sizes `apply_with`'s stack.
- `Config::frustrated`: factor a frustrated block on its Gremban cover (`Cover(CoverSurplus)`, default `Cover(Auto)`) or signed (`Signed`); Python `Config(frustrated=...)`. ([#433], [#435])
- `CsrRef::named` and `CsrNames` name the arrays in an `InputError`. ([#472])
- `faer` feature: faer matrices are `MatrixMut` blocks, `ApproxInverse` implements `LinOp`, `BiLinOp`, `Precond` and `BiPrecond`, and `Threads: From<faer::Par>`. ([#426])
- `nalgebra` feature: a nalgebra-sparse `&CsrMatrix` converts into a `CsrRef`, and nalgebra matrices are `MatrixMut` blocks; needs Rust 1.89. ([#427])
- `ndarray` feature: `ArrayRef1` and `ArrayRef2` are `MatrixMut` blocks; `sprs` enables it. ([#428])
- `Complement::reduce_onto` and `Complement::factor` split a Schur build in two, and `Sgdd::clamps` and `Complement::clamps` report clamped components before factoring. ([#424])
- `Component::grounding_unproven`.
- Python `ApproxInverse.components`, `threads` and `with_threads`, and pickling. ([#429], [#431])

### Changed (breaking)

- `Factor` is `ApproxInverse`, in Rust and Python.
- Inputs live in `input` and are built size first (`CsrRef::new(n, ...)`, `TriangleCsrRef::upper`, `FactorWidth1::new`); `factorize` takes any `Into<Input>`. `OwnedCsr` and the direct sprs and faer conversions are removed. ([#420])
- `InputError` replaces `CsrError` and `ViewError`, and constructors check every input defect before the build. ([#419], [#421])
- `BuildError` replaces `Error` and `ReduceError`. ([#422])
- Only row-major storage converts into a `CsrRef`; a column-stored sprs view is `InputError::StoredByColumns`. ([#472])
- `apply` and `apply_with` replace `solve`, `solve_into`, `solve_in_place` and `scratch_len`; `ApplyError` replaces `SolveError`.
- `Threads` replaces `InnerParallelism`; `Sgdd::reduce` and `factor` take a `Threads`, and `factor` takes `Config` by value. ([#424])
- `ApproxInverse::components` and `Component` replace `BlockFactor`, `blocks` and `into_blocks`; `Component::clamp` replaces `ScalingReport`.
- `Config::sampling` replaces `Config::split_merge`; Python `Config(split=0)` raises `ValueError`.
- `Header` replaces `FACTOR_FORMAT_VERSION`; persisted factors are format `0x4143_000F`. ([#425], [#433])
- A row's surplus within rounding is no longer a ground, so factors change on such rows. ([#311], [#343])
- `Sddm::new` accepts an all-zero surplus. ([#423])
- Python `ApproxInverse` is a scipy `LinearOperator`; `apply(b, *, out=None)` replaces `solve`, `solve_into`, `workspace` and `Workspace`. ([#429])
- Python `factorize` takes options by keyword, `threads` among them, and reads any scipy sparse format; `factorize_raw` is removed. ([#429], [#432])
- Python raises `InputError` and `BuildError`, both `ValueError`s, with `kind`, `parameter` and `position`. ([#430])

### Fixed

- `BipartiteFactorWidth2` rejects side lengths whose sum overflows `usize`. ([#421])
- An approximate step's heaviest share keeps its accuracy at high degree. ([#306])
- Decoding rejects a negative share or an invalid clamp. ([#418])
- Frustrated blocks up to `exact_max_dim` vertices factor exactly. ([#327])
- A sampled complement under `CoverSurplus::SurplusEdges` no longer panics. ([#437])

## [0.7.0] - 2026-10-30

### Changed (breaking)

- `Config` gains `complement: SchurMode`. ([#182])
- `factorize_with` takes a `ScalingPolicy` after its `Config`. ([#267])
- `Config::exact_max_dim` replaces `Backend` and `Config::backend`; a `Config` serialized by 0.6 is rejected. ([#322])
- `ExactFailure`, `Fallback`, `DenseFailure`, `UnusablePivot` and `Factor::fallbacks` are removed: the exact arm never fails a pivot. ([#182])
- `Error` is `InvalidCsr(CsrError)` or `Reduce(ReduceError)`; value defects are `CsrError::{NotSymmetric, BelowDiagonal, OutOfRange}`, naming the row. ([#182])
- `CsrRef` and `OwnedCsr` constructors and conversions return `CsrError`; a column outside `0..n` is reported by `factorize`. ([#182])
- `factorize` takes any `TryInto<Input>`, with `T: Real` (`f32`, `f64`) and `I: Sync`. ([#182])
- `low_level` is removed. ([#182])
- A CSC sprs matrix converts into `CsrRef` as its transpose; `CsrError::ExpectedCsrMatrixGotCsc` is removed.
- `Factor::n` is the input dimension; `Factor::original_n` is removed. ([#140])
- `solve`, `solve_into` and `solve_in_place` check lengths against `Factor::n`, and `solve_in_place` takes caller scratch of `Factor::scratch_len`; `SolveError` is `LengthMismatch` or `ScratchTooShort`. ([#146])
- An entry below `MIN_POSITIVE / EPSILON` in magnitude is `CsrError::OutOfRange`. ([#163])
- `solve_in_place` returns `A⁺b` on each floating block, as `solve` does. ([#135])
- Persisted factors are format `0x41430009`. ([#148], [#179])
- Python: `Config(exact_max_dim=...)` replaces `Backend`; the fallback types are removed; `Factor.n` is the matrix dimension, and solves reject a `b` of another length. ([#140], [#146], [#182])

### Changed

- `exact_max_dim` bounds a block's dimension, not its solved variables. ([#182])
- `factorize` admits symmetric generalized diagonally dominant input, scaled under `factorize_with`'s `ScalingPolicy` where short of dominance. ([#183])
- Python solves take any 1-D numeric array-like, `matvec`/`rmatvec` scipy's `(n, 1)` column, and `solve_into` accepts `out` overlapping `b`. ([#224], [#300])

### Added

- `input`: `Input` over `UpperCsrRef`, `Laplacian`, `Sddm`, `FactorWidth2` and `BipartiteFactorWidth2`, with `FactorWidth1` and `ViewError`. ([#183])
- `SchurMode`, `ScalingPolicy`, `ScalingReport` and `ReduceError`. ([#182])
- `Factor::blocks`, `into_blocks`, `BlockFactor` and `InnerParallelism`. ([#183])
- `Factor::scratch_len`. ([#146])
- Factors past `(u32::MAX - 1) / 2` vertices store `u64` indices. ([#182])
- `Sgdd`: `factorize_with`'s two steps, `reduce` and `factor`. ([#267])
- `factorize_complement` factors a `BipartiteFactorWidth2`'s Schur complement onto a `Side`. ([#315])
- Python: `factorize` warns on a clamped or unsettled scaling; `factorize_raw` takes any integer index dtype; `Factor.workspace` and `Workspace`; `ScalingPolicy`. ([#181], [#255], [#301])

### Fixed

- A faer matrix with unused slots inside a row is `CsrError::RowGap`. ([#180])
- A grounded block whose weights span past `1/ε` solves accurately. ([#228])
- Python releases the GIL above 32768 stored entries. ([#255])
- `Factor<f32>` keeps high-degree pivots accurate. ([#275])
- AC2's degree queue takes memory linear in the input. ([#277])

## [0.6.0] - 2026-08-24

### Changed (breaking)

- Persisted factors store each neighbor's share of the original pivot and name the neighbor taking the rest; format `0x41430004`. ([#131])

### Changed

- Faster solves on dense factors. ([#131])

## [0.5.0] - 2026-08-11

### Changed (breaking)

- Persisted factors no longer carry `original_n`, and a tampered block anchor is no longer rejected; format `0x41430003`. ([#118])

### Changed

- An exact block no longer gets an elimination graph built for it. ([#84])
- `Error::NonFiniteValue` no longer takes precedence over the other value errors. ([#84])
- Python bindings build against pyo3 and numpy 0.29. ([#89])

### Fixed

- The star sampler draws from `[0, 1)`. ([#109])

## [0.4.0] - 2026-07-30

### Changed (breaking)

- Each connected component is factored, grounded and projected on its own. ([#35], [#36])
- `solve`/`solve_into` cap the right-hand side at the original dimension; `solve_in_place` leaves one variable pinned per component.
- Persisted factors are incompatible with 0.3.1, declare `format_version` and reject any other; a fixed seed can give a different factor. ([#50])
- `Config` gains `backend`, exact dense Cholesky up to 24 solved variables by default. ([#83])
- `Error::Asymmetric`, `NonFiniteValue`, `NonFiniteRow` and `NotDiagonallyDominant` reject such input; duplicates are summed before the sign check.
- `Config::split_merge` of `Some(0)` or `Some(1)` is standard AC.
- `low_level::CliqueTreeSampler` replaces `clique_tree_sample` and `clique_tree_sample_multi`.
- `OwnedCsr::as_csr_ref` replaces `try_as_ref`, and `CsrRef` accessors return slices with the view's lifetime.
- A row surplus above `epsilon * scale * terms` is grounded, a smaller deficit is `Error::NotDiagonallyDominant`. ([#78], [#85], [#91])
- The sampler judges weights by sign, so a fixed seed's factor differs below `1e-14` (`f64`) / `1e-6` (`f32`). ([#92])

### Removed

- `Error::InvalidConfig` and `ConfigError`.

### Added

- `Config::backend` with `Backend`, `ExactFailure`, `Factor::fallbacks`, `Fallback`, `UnusablePivot` and `DenseFailure`, also in Python. ([#83])
- `From<&OwnedCsr> for CsrRef`. ([#41])
- `cp39-abi3` and `cp314t` free-threaded wheels; Python 3.9 and scipy 1.12 floors. ([#61])
- `FACTOR_FORMAT_VERSION`. ([#50])
- MSRV Rust 1.85. ([#62])

### Fixed

- Invalid persisted factors are rejected at deserialize time. ([#37], [#80])
- `CliqueTreeSampler` no longer panics or emits non-finite fill on degenerate weights. ([#38])
- `u32` overflow panics instead of truncating the factor. ([#39])
- Small scales, underflowing diagonals and small pivots keep their accuracy. ([#36], [#75])
- A small solution is no longer annihilated between solve passes. ([#93])
- Each block draws from its own sampler stream. ([#82])
- A large diagonal no longer overflows the row scale.

## [0.3.1] - 2026-07-10

### Fixed

- Positive off-diagonals are rejected (`Error::PositiveOffDiagonal`) instead of dropped.

## [0.3.0] - 2026-06-15

### Changed

- Faster factorization; a seed's factor may differ from 0.2.0.

## [0.2.0] - 2026-05-26

### Changed (breaking)

- `low_level::clique_tree_sample` no longer takes `pivot_diag`.
- `CsrError` has 12 variants, the index errors folded into `IndexExceedsIndexType`, `MatrixDimensionExceedsIndexType` and `IndexNotRepresentableAsUsize`.
- `Error`, `ConfigError`, `CsrError` and `SolveError` are `#[non_exhaustive]`.

### Added

- `IndexKind`.

### Removed

- `low_level::CdfSampler`, `EliminationSequence` and `EliminationStep`.
- `Factor::solve_into_with_projection`; `solve_into` always projects.
- `CsrRef`'s inherent sprs and faer constructors (use `TryFrom`), `try_row` and `debug_validate`.

### Fixed

- AC no longer panics on marginally SDD Laplacians.

## [0.1.0] - 2026-03-10

Initial release: approximate Cholesky factorization of SDD/SDDM matrices in Rust, with Python bindings and optional serde.

[Unreleased]: https://github.com/aai-institute/approx-chol/compare/v0.11.7...HEAD
[0.11.7]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.7
[0.11.6]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.6
[0.11.5]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.5
[0.11.4]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.4
[0.11.3]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.3
[0.11.2]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.2
[0.11.1]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.1
[0.11.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.11.0
[0.10.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.10.0
[0.9.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.9.0
[0.8.3]: https://github.com/aai-institute/approx-chol/releases/tag/v0.8.3
[0.8.2]: https://github.com/aai-institute/approx-chol/releases/tag/v0.8.2
[0.8.1]: https://github.com/aai-institute/approx-chol/releases/tag/v0.8.1
[0.8.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.8.0
[0.7.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.7.0
[0.6.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.6.0
[0.5.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.5.0
[0.4.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.4.0
[0.3.1]: https://github.com/aai-institute/approx-chol/releases/tag/v0.3.1
[0.3.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.3.0
[0.2.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.2.0
[0.1.0]: https://github.com/aai-institute/approx-chol/releases/tag/v0.1.0

[#35]: https://github.com/aai-institute/approx-chol/issues/35
[#36]: https://github.com/aai-institute/approx-chol/issues/36
[#37]: https://github.com/aai-institute/approx-chol/issues/37
[#38]: https://github.com/aai-institute/approx-chol/issues/38
[#39]: https://github.com/aai-institute/approx-chol/issues/39
[#41]: https://github.com/aai-institute/approx-chol/issues/41
[#50]: https://github.com/aai-institute/approx-chol/issues/50
[#61]: https://github.com/aai-institute/approx-chol/issues/61
[#62]: https://github.com/aai-institute/approx-chol/issues/62
[#75]: https://github.com/aai-institute/approx-chol/issues/75
[#78]: https://github.com/aai-institute/approx-chol/issues/78
[#80]: https://github.com/aai-institute/approx-chol/issues/80
[#82]: https://github.com/aai-institute/approx-chol/issues/82
[#83]: https://github.com/aai-institute/approx-chol/issues/83
[#84]: https://github.com/aai-institute/approx-chol/issues/84
[#85]: https://github.com/aai-institute/approx-chol/issues/85
[#89]: https://github.com/aai-institute/approx-chol/issues/89
[#91]: https://github.com/aai-institute/approx-chol/issues/91
[#92]: https://github.com/aai-institute/approx-chol/issues/92
[#93]: https://github.com/aai-institute/approx-chol/issues/93
[#109]: https://github.com/aai-institute/approx-chol/issues/109
[#118]: https://github.com/aai-institute/approx-chol/issues/118
[#131]: https://github.com/aai-institute/approx-chol/issues/131
[#135]: https://github.com/aai-institute/approx-chol/issues/135
[#140]: https://github.com/aai-institute/approx-chol/issues/140
[#146]: https://github.com/aai-institute/approx-chol/issues/146
[#148]: https://github.com/aai-institute/approx-chol/issues/148
[#163]: https://github.com/aai-institute/approx-chol/issues/163
[#179]: https://github.com/aai-institute/approx-chol/issues/179
[#180]: https://github.com/aai-institute/approx-chol/issues/180
[#181]: https://github.com/aai-institute/approx-chol/issues/181
[#182]: https://github.com/aai-institute/approx-chol/issues/182
[#183]: https://github.com/aai-institute/approx-chol/issues/183
[#210]: https://github.com/aai-institute/approx-chol/issues/210
[#224]: https://github.com/aai-institute/approx-chol/issues/224
[#228]: https://github.com/aai-institute/approx-chol/issues/228
[#255]: https://github.com/aai-institute/approx-chol/issues/255
[#267]: https://github.com/aai-institute/approx-chol/issues/267
[#275]: https://github.com/aai-institute/approx-chol/issues/275
[#277]: https://github.com/aai-institute/approx-chol/issues/277
[#296]: https://github.com/aai-institute/approx-chol/issues/296
[#300]: https://github.com/aai-institute/approx-chol/issues/300
[#301]: https://github.com/aai-institute/approx-chol/issues/301
[#306]: https://github.com/aai-institute/approx-chol/issues/306
[#311]: https://github.com/aai-institute/approx-chol/issues/311
[#315]: https://github.com/aai-institute/approx-chol/issues/315
[#322]: https://github.com/aai-institute/approx-chol/issues/322
[#327]: https://github.com/aai-institute/approx-chol/issues/327
[#341]: https://github.com/aai-institute/approx-chol/issues/341
[#343]: https://github.com/aai-institute/approx-chol/issues/343
[#418]: https://github.com/aai-institute/approx-chol/issues/418
[#419]: https://github.com/aai-institute/approx-chol/issues/419
[#420]: https://github.com/aai-institute/approx-chol/issues/420
[#421]: https://github.com/aai-institute/approx-chol/issues/421
[#422]: https://github.com/aai-institute/approx-chol/issues/422
[#423]: https://github.com/aai-institute/approx-chol/issues/423
[#424]: https://github.com/aai-institute/approx-chol/issues/424
[#425]: https://github.com/aai-institute/approx-chol/issues/425
[#426]: https://github.com/aai-institute/approx-chol/issues/426
[#427]: https://github.com/aai-institute/approx-chol/issues/427
[#428]: https://github.com/aai-institute/approx-chol/issues/428
[#429]: https://github.com/aai-institute/approx-chol/issues/429
[#430]: https://github.com/aai-institute/approx-chol/issues/430
[#431]: https://github.com/aai-institute/approx-chol/issues/431
[#432]: https://github.com/aai-institute/approx-chol/issues/432
[#433]: https://github.com/aai-institute/approx-chol/issues/433
[#435]: https://github.com/aai-institute/approx-chol/issues/435
[#437]: https://github.com/aai-institute/approx-chol/issues/437
[#472]: https://github.com/aai-institute/approx-chol/issues/472
[#497]: https://github.com/aai-institute/approx-chol/issues/497
[#499]: https://github.com/aai-institute/approx-chol/issues/499
[#501]: https://github.com/aai-institute/approx-chol/issues/501
[#502]: https://github.com/aai-institute/approx-chol/issues/502
[#503]: https://github.com/aai-institute/approx-chol/issues/503
[#504]: https://github.com/aai-institute/approx-chol/issues/504
[#507]: https://github.com/aai-institute/approx-chol/issues/507
[#509]: https://github.com/aai-institute/approx-chol/issues/509
[#510]: https://github.com/aai-institute/approx-chol/issues/510
[#513]: https://github.com/aai-institute/approx-chol/issues/513
[#514]: https://github.com/aai-institute/approx-chol/issues/514
[#515]: https://github.com/aai-institute/approx-chol/issues/515
[#460]: https://github.com/aai-institute/approx-chol/issues/460
[#517]: https://github.com/aai-institute/approx-chol/issues/517
[#520]: https://github.com/aai-institute/approx-chol/issues/520
[#523]: https://github.com/aai-institute/approx-chol/issues/523
[#524]: https://github.com/aai-institute/approx-chol/issues/524
[#526]: https://github.com/aai-institute/approx-chol/issues/526
[#527]: https://github.com/aai-institute/approx-chol/issues/527
[#530]: https://github.com/aai-institute/approx-chol/issues/530
[#532]: https://github.com/aai-institute/approx-chol/issues/532
[#535]: https://github.com/aai-institute/approx-chol/issues/535
[#538]: https://github.com/aai-institute/approx-chol/issues/538
[#539]: https://github.com/aai-institute/approx-chol/issues/539
[#540]: https://github.com/aai-institute/approx-chol/issues/540
[#591]: https://github.com/aai-institute/approx-chol/issues/591
[#606]: https://github.com/aai-institute/approx-chol/issues/606
[#620]: https://github.com/aai-institute/approx-chol/issues/620
[#623]: https://github.com/aai-institute/approx-chol/issues/623
[#627]: https://github.com/aai-institute/approx-chol/issues/627
[#630]: https://github.com/aai-institute/approx-chol/issues/630
[aai-institute/inflight#91]: https://github.com/aai-institute/inflight/issues/91
[aai-institute/inflight#155]: https://github.com/aai-institute/inflight/issues/155
[#645]: https://github.com/aai-institute/approx-chol/issues/645
[#628]: https://github.com/aai-institute/approx-chol/issues/628
[#629]: https://github.com/aai-institute/approx-chol/issues/629
[#631]: https://github.com/aai-institute/approx-chol/issues/631
[#634]: https://github.com/aai-institute/approx-chol/issues/634
[#635]: https://github.com/aai-institute/approx-chol/issues/635
[#636]: https://github.com/aai-institute/approx-chol/issues/636
[#637]: https://github.com/aai-institute/approx-chol/issues/637
[#639]: https://github.com/aai-institute/approx-chol/issues/639
[#638]: https://github.com/aai-institute/approx-chol/issues/638
[#646]: https://github.com/aai-institute/approx-chol/issues/646
[#669]: https://github.com/aai-institute/approx-chol/issues/669
[#676]: https://github.com/aai-institute/approx-chol/pull/676
[#678]: https://github.com/aai-institute/approx-chol/pull/678
[#656]: https://github.com/aai-institute/approx-chol/pull/656
[#654]: https://github.com/aai-institute/approx-chol/issues/654
[#687]: https://github.com/aai-institute/approx-chol/issues/687
[#688]: https://github.com/aai-institute/approx-chol/pull/688
[#689]: https://github.com/aai-institute/approx-chol/issues/689
[#691]: https://github.com/aai-institute/approx-chol/pull/691
[#695]: https://github.com/aai-institute/approx-chol/issues/695
[#698]: https://github.com/aai-institute/approx-chol/issues/698
[#700]: https://github.com/aai-institute/approx-chol/issues/700
[#704]: https://github.com/aai-institute/approx-chol/issues/704
[#709]: https://github.com/aai-institute/approx-chol/issues/709
[#716]: https://github.com/aai-institute/approx-chol/issues/716
[#717]: https://github.com/aai-institute/approx-chol/issues/717
