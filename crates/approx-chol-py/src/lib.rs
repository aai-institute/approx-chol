use approx_chol::input::{CsrNames, CsrRef, InputError};
use approx_chol::{
    ApproxInverse, Build, BuildError, Config, Control, CoverSurplus, FrustratedRoute, Header,
    MatrixMut, Sampling, Scalar, ScalingOutcome, ScalingPolicy, Sgdd, Threads,
};
use inflight::{try_run, Interrupting, Interruption, Limits};
use num_traits::PrimInt;
use numpy::ndarray::{ArrayRef, Dimension, Ix1, Ix2};
use numpy::{
    BorrowError, Element, PyArray, PyArray1, PyArrayDescr, PyArrayDescrMethods, PyArrayDyn,
    PyArrayMethods, PyReadwriteArray, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyRuntimeWarning, PyTypeError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyDict, PyTuple, PyType};
use std::error::Error;
use std::ffi::CString;
use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};

#[inline]
fn value_error(message: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(message.to_string())
}

/// The Python classes `approx_chol` defines, as abi3 cannot subclass `ValueError` in Rust.
mod raised {
    pyo3::import_exception!(approx_chol, InputError);
    pyo3::import_exception!(approx_chol, BuildError);
}

/// `error` as an `InputError`; a variant added in Rust since is a plain `ValueError` until it has an arm.
fn input_error(error: InputError) -> PyErr {
    use InputError as E;
    let (kind, parameter, position) = match error {
        E::VertexCountOverflow { .. } => ("vertex_count_overflow", None, None),
        E::LengthMismatch { parameter, .. } => ("length_mismatch", Some(parameter), None),
        E::RowPtrs { parameter, row } => ("row_ptrs", Some(parameter), Some(row)),
        E::IndexOutOfRange { parameter, entry } => {
            ("index_out_of_range", Some(parameter), Some(entry))
        }
        E::OutOfRange { parameter, entry } => ("out_of_range", Some(parameter), Some(entry)),
        E::Negative { parameter, entry } => ("negative", Some(parameter), Some(entry)),
        E::SelfLoop { edge } => ("self_loop", None, Some(edge)),
        E::RepeatedRow { column } => ("repeated_row", None, Some(column)),
        E::NotSymmetric { row } => ("not_symmetric", None, Some(row)),
        E::OutsideTriangle { row } => ("outside_triangle", None, Some(row)),
        E::Diagonal { row } => ("diagonal", None, Some(row)),
        E::NotSquare { .. } => ("not_square", None, None),
        E::RowGap { row } => ("row_gap", None, Some(row)),
        E::StoredByColumns => ("stored_by_columns", None, None),
        _ => return value_error(error),
    };
    PyErr::new::<raised::InputError, _>((error.to_string(), kind, parameter, position))
}

/// `error` as a `BuildError`, or the exception an interruption raises: `KeyboardInterrupt` for a signal, `TimeoutError` at the deadline; a variant added in Rust since is a plain `ValueError` until it has an arm.
fn build_error(error: BuildError) -> PyErr {
    let (kind, vertex) = match error {
        BuildError::TooLarge { vertex } => ("too_large", vertex),
        BuildError::OutOfRange { vertex } => ("out_of_range", vertex),
        BuildError::Interrupted(reason) => return reason.into(),
        _ => return value_error(error),
    };
    PyErr::new::<raised::BuildError, _>((error.to_string(), kind, vertex))
}

/// Why a call built no factor: who listens hears it failed, or interrupted.
enum Refused {
    Input(InputError),
    Build(BuildError),
}

impl From<BuildError> for Refused {
    fn from(error: BuildError) -> Self {
        Self::Build(error)
    }
}

impl From<Interruption> for Refused {
    fn from(reason: Interruption) -> Self {
        BuildError::from(reason).into()
    }
}

impl Interrupting for Refused {
    fn interruption(&self) -> Option<Interruption> {
        match self {
            Self::Input(_) => None,
            Self::Build(error) => error.interruption(),
        }
    }
}

/// A call's estimated work, in entries read: a long one releases the GIL.
#[derive(Clone, Copy)]
struct Work(usize);

impl Work {
    /// A call past it releases the GIL: a solve of about 50 µs, a build of 1 to 10 ms (M2 Max). Higher, more solves on several threads would take turns; lower, more calls would wait out the 5 ms switch interval beside a busy Python thread (#460).
    const DETACHED_ABOVE: usize = 1 << 15;

    /// A build's: its input's entries, or its rows if more, times how far past its default the setting goes that lengthens it most. A dense block takes its dimension cubed and samples nothing. A scaling may take its whole budget on any matrix: on 500 vertices, tens of thousands of steps.
    fn build(entries: usize, n: usize, config: &Config, scaling: &ScalingPolicy) -> Self {
        let split = match config.sampling {
            Sampling::CliqueTree { copies } if n > config.exact_max_dim => copies.get(),
            _ => 1,
        };
        let past = |setting: usize, default: usize| setting as f64 / default as f64;
        let dense = past(config.exact_max_dim.min(n), Config::default().exact_max_dim);
        let steps = past(
            scaling.max_iterations(),
            ScalingPolicy::default().max_iterations(),
        );
        let times = f64::from(split).max(steps).max(dense * dense);
        Self((entries.max(n) as f64 * times) as usize)
    }

    /// One column's solve, and the saved form's: the factor's entries, or its rows if more.
    fn of(factor: &ApproxInverse<f64>) -> Self {
        Self(factor.nnz().max(factor.n()))
    }

    fn detaches(self) -> bool {
        self.0 > Self::DETACHED_ABOVE
    }

    /// `call`, the GIL released past [`DETACHED_ABOVE`](Self::DETACHED_ABOVE).
    fn detach<T: Ungil>(self, py: Python<'_>, call: impl Ungil + FnOnce() -> T) -> T {
        if self.detaches() {
            py.detach(call)
        } else {
            call()
        }
    }

    /// As [`detach`](Self::detach), `build` within `limits`, which began with the call, logged to the `approx_chol` logger at its level, with a bar at INFO on a console; where it releases the GIL, a signal interrupts it too and the log goes out as it runs, else once at the end.
    fn logged<T: Send>(
        self,
        py: Python<'_>,
        limits: &Limits,
        build: impl FnOnce(Control<'_, Build>) -> PyResult<T> + Send,
    ) -> PyResult<T> {
        let build = |control: Control<'_, Build>| {
            build(Control::new(
                &(limits, control.interrupt()),
                control.listen(),
            ))
        };
        match self.detaches() {
            true => inflight::logged(py, LOGGER, None, build),
            false => inflight::logged_here(py, LOGGER, None, build),
        }
    }
}

/// The logger a build logs to.
const LOGGER: &str = "approx_chol";

#[inline]
fn borrow_error(name: &str, err: BorrowError) -> PyErr {
    match err {
        BorrowError::AlreadyBorrowed => {
            pyo3::exceptions::PyBufferError::new_err(format!("{name} is already borrowed"))
        }
        BorrowError::NotWriteable => value_error(format!("{name} must be writeable")),
        _ => pyo3::exceptions::PyRuntimeError::new_err(format!("failed to borrow {name}: {err}")),
    }
}

/// An array's role, which fixes the dtype kinds it may hold without truncation.
#[derive(Clone, Copy)]
enum Column {
    Index,
    Value,
}

impl Column {
    fn accepts(self, kind: u8) -> bool {
        match self {
            Self::Index => matches!(kind, b'i' | b'u'),
            Self::Value => matches!(kind, b'i' | b'u' | b'f'),
        }
    }

    fn expected(self) -> &'static str {
        match self {
            Self::Index => "an integer dtype",
            Self::Value => "an integer or floating-point dtype",
        }
    }
}

/// `array_like` as a 1-D array of a kind `column` accepts, not yet cast or copied.
fn as_1d<'py>(
    np: &Bound<'py, PyModule>,
    array_like: &Bound<'py, PyAny>,
    name: &str,
    column: Column,
) -> PyResult<Bound<'py, PyAny>> {
    let arr = np.call_method1("asarray", (array_like,))?;
    let array = arr.cast::<PyUntypedArray>()?;
    if array.ndim() != 1 {
        return Err(value_error(format!("{name} must be a 1-D array")));
    }
    if !column.accepts(array.dtype().kind()) {
        return Err(value_error(format!(
            "{name} must have {}",
            column.expected()
        )));
    }
    Ok(arr)
}

/// `arr` as contiguous `E`, copied only when its dtype or layout differs.
fn as_contiguous<'py, E: Element>(
    np: &Bound<'py, PyModule>,
    arr: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<E>>> {
    np.call_method1("ascontiguousarray", (arr, E::get_dtype(arr.py())))?
        .cast_into()
        .map_err(Into::into)
}

/// Whether rust-numpy reads the array right: it neither checks alignment nor strides that split an `f64`.
fn viewable(array: &Bound<'_, PyUntypedArray>) -> bool {
    let whole = |stride: &isize| stride.unsigned_abs().is_multiple_of(size_of::<f64>());
    array.is_aligned() && array.strides().iter().all(whole)
}

/// `b` as a new `f64` array of its shape and layout, the block an apply solves and returns.
fn block<'py, D: Dimension>(
    b: &Bound<'py, PyUntypedArray>,
) -> PyResult<Bound<'py, PyArray<f64, D>>> {
    if !Column::Value.accepts(b.dtype().kind()) {
        let dtype = b.dtype();
        return Err(PyTypeError::new_err(format!(
            "b must have a real dtype, not {dtype}"
        )));
    }
    match b.cast::<PyArray<f64, D>>() {
        // Rust's copy keeps the GIL, so no thread writes `b` meanwhile, numpy's releases it; ndarray rejects an empty view's free strides.
        Ok(f64s) if viewable(b) && !b.is_empty() => {
            let f64s = f64s.try_readonly().map_err(|e| borrow_error("b", e))?;
            Ok(PyArray::from_owned_array(
                b.py(),
                f64s.as_array().to_owned(),
            ))
        }
        _ => (b.call_method1("astype", (f64::get_dtype(b.py()),))?)
            .cast_into()
            .map_err(Into::into),
    }
}

/// ndarray's rule for a writable view, unchecked in release: each axis, by stride, steps past the span of all faster ones.
fn entries_overlap(shape: &[usize], strides: &[isize]) -> bool {
    if shape.contains(&0) {
        return false;
    }
    let mut axes: Vec<(usize, usize)> = (strides.iter().zip(shape))
        .filter(|&(_, &extent)| extent > 1)
        .map(|(stride, &extent)| (stride.unsigned_abs() / size_of::<f64>(), extent))
        .collect();
    axes.sort_unstable();
    let mut span = 0;
    axes.into_iter().any(|(stride, extent)| {
        let overlaps = stride <= span;
        span += (extent - 1) * stride;
        overlaps
    })
}

/// `out` borrowed to receive `x`: a writable, aligned `f64` array of `x`'s shape whose entries neither overlap nor interleave.
fn destination<'py, D: Dimension>(
    out: &Bound<'py, PyAny>,
    x: &Bound<'py, PyArray<f64, D>>,
) -> PyResult<PyReadwriteArray<'py, f64, D>> {
    let out = (out.cast::<PyArrayDyn<f64>>())
        .map_err(|_| PyTypeError::new_err("out must be a float64 array"))?;
    if out.shape() != x.shape() {
        let (found, expected) = (out.getattr("shape")?, x.getattr("shape")?);
        return Err(value_error(format!(
            "out has shape {found}, expected {expected}"
        )));
    }
    let out = out.cast::<PyArray<f64, D>>()?;
    if !viewable(out.as_untyped()) {
        return Err(value_error(
            "out must be aligned, its strides whole float64s",
        ));
    }
    if entries_overlap(out.shape(), out.strides()) {
        return Err(value_error("out's entries overlap or interleave"));
    }
    out.try_readwrite().map_err(|e| borrow_error("out", e))
}

#[inline]
/// A contiguous copy, its borrow released on return so the caller's array is free again.
fn owned<T: Element + Copy>(array: &Bound<'_, PyArray1<T>>, name: &str) -> PyResult<Vec<T>> {
    let array = array.try_readonly().map_err(|e| borrow_error(name, e))?;
    Ok(array.as_array().to_vec())
}

#[pyclass(frozen, eq, hash, module = "approx_chol", name = "Config")]
#[derive(PartialEq, Eq, Hash)]
struct PyConfig(Config);

/// Each frustrated route by its Python name.
const FRUSTRATED: [(&str, FrustratedRoute); 4] = [
    ("cover", FrustratedRoute::Cover(CoverSurplus::Auto)),
    (
        "cover_ground_vertex",
        FrustratedRoute::Cover(CoverSurplus::GroundVertex),
    ),
    (
        "cover_surplus_edges",
        FrustratedRoute::Cover(CoverSurplus::SurplusEdges),
    ),
    ("signed", FrustratedRoute::Signed),
];

/// The route `name` names, else a `ValueError` listing every name.
fn frustrated_route(name: &str) -> PyResult<FrustratedRoute> {
    let named = FRUSTRATED.iter().find(|(n, _)| *n == name);
    named.map(|&(_, route)| route).ok_or_else(|| {
        let names = FRUSTRATED.map(|(n, _)| format!("'{n}'")).join(", ");
        value_error(format!("frustrated must be one of {names}, not '{name}'"))
    })
}

/// `value` as a positive `N`: an integer past `N` or below 1 is a `ValueError`, a non-integer or a bool a `TypeError`.
fn positive<N: TryFrom<NonZeroU64>>(value: &Bound<'_, PyAny>, name: &str) -> PyResult<N> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be an integer, not a bool"
        )));
    }
    let bits = 8 * size_of::<N>();
    let out_of_range = || value_error(format!("{name} must be an integer in [1, 2**{bits} - 1]"));
    match value.extract::<u64>() {
        Ok(k) => (NonZeroU64::new(k))
            .and_then(|k| N::try_from(k).ok())
            .ok_or_else(out_of_range),
        Err(e) if e.is_instance_of::<PyOverflowError>(value.py()) => Err(out_of_range()),
        Err(e) => Err(e),
    }
}

#[pymethods]
impl PyConfig {
    #[new]
    #[pyo3(signature = (seed=None, split=None, exact_max_dim=None, *, frustrated=None))]
    fn new(
        seed: Option<u64>,
        split: Option<Bound<'_, PyAny>>,
        exact_max_dim: Option<usize>,
        frustrated: Option<&str>,
    ) -> PyResult<Self> {
        let default = Config::default();
        let sampling = match split {
            None => default.sampling,
            Some(split) => Sampling::CliqueTree {
                copies: positive(&split, "split")?,
            },
        };
        Ok(Self(Config {
            seed: seed.unwrap_or(default.seed),
            sampling,
            frustrated: frustrated.map_or(Ok(default.frustrated), frustrated_route)?,
            exact_max_dim: exact_max_dim.unwrap_or(default.exact_max_dim),
            ..default
        }))
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.0.seed
    }

    #[getter]
    fn split(&self) -> PyResult<u32> {
        match self.0.sampling {
            Sampling::CliqueTree { copies } => Ok(copies.get()),
            _ => Err(PyNotImplementedError::new_err("this sampling has no split")),
        }
    }

    #[getter]
    fn frustrated(&self) -> PyResult<&'static str> {
        let named = FRUSTRATED
            .iter()
            .find(|(_, route)| *route == self.0.frustrated);
        named
            .map(|&(name, _)| name)
            .ok_or_else(|| PyNotImplementedError::new_err("this frustrated route has no name"))
    }

    #[getter]
    fn exact_max_dim(&self) -> usize {
        self.0.exact_max_dim
    }

    /// Rebuilt through the constructor from every field; `copyreg`'s call takes the keyword-only one at each protocol.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let (py, config) = (slf.py(), slf.get());
        let fields = (config.seed(), config.split()?, config.exact_max_dim());
        let keywords = PyDict::new(py);
        keywords.set_item("frustrated", config.frustrated()?)?;
        let call = py.import("copyreg")?.getattr("__newobj_ex__")?;
        (call, (slf.get_type(), fields, keywords)).into_pyobject(py)
    }
}

#[pyclass(frozen, eq, module = "approx_chol", name = "ScalingPolicy")]
#[derive(PartialEq)]
struct PyScalingPolicy(ScalingPolicy);

#[pymethods]
impl PyScalingPolicy {
    #[new]
    #[pyo3(signature = (tolerance=None, max_iterations=None))]
    fn new(tolerance: Option<f64>, max_iterations: Option<usize>) -> PyResult<Self> {
        let default = ScalingPolicy::default();
        ScalingPolicy::new(
            tolerance.unwrap_or(default.tolerance()),
            max_iterations.unwrap_or(default.max_iterations()),
        )
        .map(Self)
        .ok_or_else(|| value_error("tolerance must be in [0, 1)"))
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.0.tolerance()
    }

    #[getter]
    fn max_iterations(&self) -> usize {
        self.0.max_iterations()
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (f64, usize)) {
        let policy = slf.get();
        (
            slf.get_type(),
            (policy.tolerance(), policy.max_iterations()),
        )
    }
}

/// A build's or an apply's budget: `None` every core, else a count.
fn threads(threads: Option<&Bound<'_, PyAny>>) -> PyResult<Threads> {
    threads.map_or(Ok(Threads::All), |threads| {
        positive(threads, "threads").map(Threads::Count)
    })
}

/// `threads`, or the calling thread alone, with a `RuntimeWarning`, where the OS refuses the pool's threads.
///
/// The extension has a rayon of its own, so nothing starts its pool before this does.
fn granted(py: Python<'_>, threads: Threads) -> PyResult<Threads> {
    static REFUSED: OnceLock<Option<String>> = OnceLock::new();
    if threads == Threads::ONE {
        return Ok(threads);
    }
    let refused = REFUSED.get_or_init(|| {
        let started = rayon::ThreadPoolBuilder::new().build_global();
        // Only the OS's refusal has a source, not a pool that already runs.
        let refused = started.err().filter(|error| error.source().is_some());
        if refused.is_none() {
            // inflight knows a forked child from the process that first asked it.
            let _ = Threads::All.tasks();
        }
        refused.map(|error| error.to_string())
    });
    let Some(error) = refused else {
        return Ok(threads);
    };
    let message = format!("running on one thread until the process restarts, as the OS refused the pool's threads ({error}); set RAYON_NUM_THREADS to start fewer, or pass threads=1");
    let warning = py.get_type::<PyRuntimeWarning>();
    PyErr::warn(py, &warning, &CString::new(message)?, 2)?;
    Ok(Threads::ONE)
}

#[pyclass(frozen, module = "approx_chol", name = "Clamp")]
struct PyClamp {
    #[pyo3(get)]
    violation: f64,
    #[pyo3(get)]
    scaling: &'static str,
}

#[pyclass(frozen, module = "approx_chol", name = "Component")]
struct PyComponent {
    #[pyo3(get)]
    vertices: Py<PyArray1<isize>>,
    #[pyo3(get)]
    clamp: Option<Py<PyClamp>>,
}

/// What every budget's operator over one build shares.
struct Factor {
    inner: ApproxInverse<f64>,
    components: PyOnceLock<Py<PyTuple>>,
}

#[pyclass(frozen, module = "approx_chol._approx_chol", name = "_ApproxInverse")]
struct PyApproxInverse {
    factor: Arc<Factor>,
    threads: Threads,
}

impl PyApproxInverse {
    fn new(inner: ApproxInverse<f64>, threads: Threads) -> Self {
        let components = PyOnceLock::new();
        let factor = Arc::new(Factor { inner, components });
        Self { factor, threads }
    }

    /// `b` solved at the held budget, into `out` when given.
    fn apply_as<'py, D: Dimension>(
        &self,
        b: &Bound<'py, PyUntypedArray>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>>
    where
        ArrayRef<f64, D>: MatrixMut<f64>,
    {
        let x = block::<D>(b)?;
        let written = out.map(|out| destination(out, &x)).transpose()?;
        let threads = granted(b.py(), self.threads)?;
        {
            let mut solution = x.try_readwrite().map_err(|e| borrow_error("b", e))?;
            let mut solution = solution.as_array_mut();
            let inner = &self.factor.inner;
            let columns = MatrixMut::columns(&*solution);
            let work = Work(Work::of(inner).0.saturating_mul(columns));
            let solved = work.detach(b.py(), || inner.apply(&mut *solution, threads));
            solved.expect("b has n rows");
        }
        match written {
            None => Ok(x.into_any()),
            Some(mut written) => {
                if !x.is_empty() {
                    written.as_array_mut().assign(&x.readonly().as_array());
                }
                Ok(written.as_any().clone())
            }
        }
    }
}

/// Without this, a block left short of dominance past the policy's tolerance is silent; a certified one is as short as the caller asked.
fn warn_on_scaling(py: Python<'_>, factor: &ApproxInverse<f64>) -> PyResult<()> {
    let short_of = |outcome: ScalingOutcome| {
        let clamps = factor.components().filter_map(|c| c.clamp());
        let short = clamps.filter(|c| c.scaling == outcome);
        short.fold((0, 0.0f64), |(n, worst), c| (n + 1, worst.max(c.violation)))
    };
    let mut causes = Vec::new();
    if let (refuted @ 1.., worst) = short_of(ScalingOutcome::Refuted) {
        causes.push(format!(
            "{refuted} block(s) fell short of diagonal dominance by up to {worst:.3e} \
             of a diagonal; the deficit was clamped"
        ));
    }
    if let (unsettled @ 1.., worst) = short_of(ScalingOutcome::Unsettled) {
        causes.push(format!(
            "{unsettled} block(s) stopped scaling short of diagonal dominance by up to \
             {worst:.3e} of a diagonal; the deficit was clamped"
        ));
    }
    if causes.is_empty() {
        return Ok(());
    }
    let message = causes.join("; ");
    // Level 1 is the package's own `factorize`, the frame under this extension; 2 is its caller.
    let stacklevel = 2;
    let warnings = py.import("warnings")?;
    warnings.call_method1(
        "warn",
        (
            message,
            py.get_type::<pyo3::exceptions::PyRuntimeWarning>(),
            stacklevel,
        ),
    )?;
    Ok(())
}

#[pymethods]
impl PyApproxInverse {
    /// The factor's saved form, postcard-encoded, and nothing else.
    fn _saved_form<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let inner = &self.factor.inner;
        let form = Work::of(inner)
            .detach(py, || postcard::to_allocvec(inner))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &form))
    }

    /// A failed decode reads the header apart, as postcard drops the message naming a mismatch.
    #[classmethod]
    fn _load(cls: &Bound<'_, PyType>, form: &[u8]) -> PyResult<Self> {
        let invalid = |reason: &dyn std::fmt::Display| {
            value_error(format!("the saved ApproxInverse is invalid: {reason}"))
        };
        // A form takes about 11 bytes for an entry: its value and a packed index.
        let read = Work(form.len() / 11).detach(cls.py(), || {
            postcard::take_from_bytes::<ApproxInverse<f64>>(form)
        });
        match read {
            Ok((inner, [])) => Ok(Self::new(inner, Threads::All)),
            Ok((_, rest)) => Err(invalid(&format_args!("{} trailing bytes", rest.len()))),
            Err(error) => {
                let mismatch = postcard::take_from_bytes::<Header>(form)
                    .ok()
                    .and_then(|(header, _)| header.expect::<f64>().err());
                Err(mismatch.map_or_else(|| invalid(&error), value_error))
            }
        }
    }

    #[getter]
    fn n(&self) -> usize {
        self.factor.inner.n()
    }

    #[getter]
    fn n_steps(&self) -> usize {
        self.factor.inner.n_steps()
    }

    #[getter]
    fn threads(&self) -> Option<usize> {
        match self.threads {
            Threads::All => None,
            Threads::Count(count) => Some(count.get()),
        }
    }

    fn with_threads(&self, threads: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let factor = Arc::clone(&self.factor);
        Ok(Self {
            factor,
            threads: self::threads(threads)?,
        })
    }

    #[getter]
    fn components<'py>(&self, py: Python<'py>) -> PyResult<&Py<PyTuple>> {
        self.factor.components.get_or_try_init(py, || {
            let components = self.factor.inner.components().map(|component| {
                let vertices = component
                    .vertices()
                    .map(|v| isize::try_from(v).expect("an index"));
                let vertices = PyArray1::from_iter(py, vertices);
                vertices.readwrite().make_nonwriteable();
                let clamp = component.clamp().map(|clamp| PyClamp {
                    violation: clamp.violation,
                    scaling: match clamp.scaling {
                        ScalingOutcome::Certified => "certified",
                        ScalingOutcome::Refuted => "refuted",
                        ScalingOutcome::Unsettled => "unsettled",
                    },
                });
                let clamp = clamp.map(|clamp| Py::new(py, clamp)).transpose()?;
                let vertices = vertices.unbind();
                Py::new(py, PyComponent { vertices, clamp })
            });
            let components = components.collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, components).map(Bound::unbind)
        })
    }

    /// Solves `b` into a new array, or into `out`, which may be `b`: the solve runs on its own copy, as without the GIL another thread may touch `out`.
    fn apply<'py>(
        &self,
        b: &Bound<'py, PyAny>,
        out: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let b = match b.cast::<PyUntypedArray>() {
            Ok(b) => b.clone(),
            Err(_) => (b.py().import("numpy")?)
                .call_method1("asarray", (b,))?
                .cast_into()?,
        };
        let n = self.factor.inner.n();
        match b.shape() {
            [rows] if *rows == n => self.apply_as::<Ix1>(&b, out),
            [rows, _] if *rows == n => self.apply_as::<Ix2>(&b, out),
            _ => {
                let shape = b.getattr("shape")?;
                Err(value_error(format!(
                    "b has shape {shape}, expected ({n},) or ({n}, k)"
                )))
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (matrix, config, scaling, threads, timeout))]
fn factorize(
    py: Python<'_>,
    matrix: &Bound<'_, PyAny>,
    config: Option<&PyConfig>,
    scaling: Option<&PyScalingPolicy>,
    threads: Option<&Bound<'_, PyAny>>,
    timeout: Option<f64>,
) -> PyResult<PyApproxInverse> {
    let limits = Limits::new(timeout)?;
    let threads = self::threads(threads)?;
    let matrix = csr(py, matrix)?;
    let (n, columns) = matrix.getattr("shape")?.extract::<(usize, usize)>()?;
    if n != columns {
        let error = InputError::NotSquare {
            rows: n,
            cols: columns,
        };
        return Err(input_error(error));
    }
    let np = py.import("numpy")?;
    let array = |name, column| as_1d(&np, &matrix.getattr(name)?, name, column);
    let data = array(SCIPY.values, Column::Value)?;
    let dtype = data.cast::<PyUntypedArray>()?.dtype();
    let arrays = CsrArrays {
        rounded_to: match (dtype.kind(), dtype.itemsize()) {
            (b'f', 4) => Scalar::F32,
            _ => Scalar::F64,
        },
        indptr: array(SCIPY.row_ptrs, Column::Index)?,
        indices: array(SCIPY.col_indices, Column::Index)?,
        data: as_contiguous(&np, &data)?,
        n,
        np,
    };
    drop((data, matrix));
    arrays.factorize(config, scaling, (threads, &limits))
}

/// The CSR `matrix` is read as: a scipy sparse matrix's `tocsr()`, else any object with a CSR's arrays and `shape`.
fn csr<'py>(py: Python<'py>, matrix: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let sparse = py.import("scipy.sparse")?;
    if sparse.call_method1("issparse", (matrix,))?.is_truthy()? {
        return matrix.call_method0("tocsr");
    }
    let CsrNames {
        row_ptrs: indptr,
        col_indices: indices,
        values: data,
    } = SCIPY;
    for name in [indptr, indices, data, "shape"] {
        if !matrix.hasattr(name)? {
            let found = matrix.get_type().name()?;
            return Err(PyTypeError::new_err(format!(
                "matrix must be a scipy sparse matrix or have {indptr}, {indices}, {data} and shape, not {found}"
            )));
        }
    }
    Ok(matrix.clone())
}

/// A CSR's arrays by scipy's names, which a matrix's attributes and every error carry.
const SCIPY: CsrNames = CsrNames {
    row_ptrs: "indptr",
    col_indices: "indices",
    values: "data",
};

/// A CSR's checked arrays: values already `f64`, indices still in the caller's dtype.
struct CsrArrays<'py> {
    np: Bound<'py, PyModule>,
    n: usize,
    indptr: Bound<'py, PyAny>,
    indices: Bound<'py, PyAny>,
    data: Bound<'py, PyArray1<f64>>,
    /// The type the values were given in, whose rounding parts the triangles.
    rounded_to: Scalar,
}

impl CsrArrays<'_> {
    fn factorize(
        self,
        config: Option<&PyConfig>,
        scaling: Option<&PyScalingPolicy>,
        threads: (Threads, &Limits),
    ) -> PyResult<PyApproxInverse> {
        let dtypes = (
            self.indptr.getattr("dtype")?,
            self.indices.getattr("dtype")?,
        );
        let dtype = self.np.call_method1("result_type", dtypes)?;
        let dtype = dtype.cast::<PyArrayDescr>()?;
        match (dtype.kind(), dtype.itemsize()) {
            (b'i', 4) => self.factorize_as::<i32>(config, scaling, threads),
            (b'u', 4) => self.factorize_as::<u32>(config, scaling, threads),
            (b'u', 8) => self.factorize_as::<u64>(config, scaling, threads),
            // Narrower integers widen; int64 beside uint64 promotes to float, and i64 holds any valid index.
            _ => self.factorize_as::<i64>(config, scaling, threads),
        }
    }

    /// Copies the arrays and releases every Python array it holds, a conversion's included, before the build reads the copy.
    fn factorize_as<J: Element + PrimInt + Sync + Send>(
        self,
        config: Option<&PyConfig>,
        scaling: Option<&PyScalingPolicy>,
        (threads, limits): (Threads, &Limits),
    ) -> PyResult<PyApproxInverse> {
        let (py, n, rounded_to) = (self.np.py(), self.n, self.rounded_to);
        let mut indptr = owned(&as_contiguous::<J>(&self.np, &self.indptr)?, SCIPY.row_ptrs)?;
        let mut indices = owned(
            &as_contiguous::<J>(&self.np, &self.indices)?,
            SCIPY.col_indices,
        )?;
        let mut data = owned(&self.data, SCIPY.values)?;
        drop(self);
        let config = config.map_or_else(Config::default, |config| config.0);
        let scaling = scaling.map_or_else(ScalingPolicy::default, |scaling| scaling.0);
        let work = Work::build(data.len(), n, &config, &scaling);
        let asked = threads;
        let threads = granted(py, threads)?;
        let inner = work.logged(py, limits, |control| {
            // One call of both stages, as `factorize_with` makes it, so a listener hears them as one build.
            let built = try_run(control, Build::Factorize, |call| {
                let csr =
                    CsrRef::in_place(n, &mut indptr, &mut indices, &mut data, SCIPY, rounded_to)
                        .map_err(Refused::Input)?;
                let sgdd = call.nest(|control| Sgdd::reduce(csr, scaling, threads, control))?;
                // Freed before factoring: the copy never coexists with the factor's fill.
                drop((indptr, indices, data));
                Ok(call.nest(|control| sgdd.factor(config, threads, control))?)
            });
            built.map_err(|refused| match refused {
                Refused::Input(error) => input_error(error),
                Refused::Build(error) => build_error(error),
            })
        })?;
        warn_on_scaling(py, &inner)?;
        Ok(PyApproxInverse::new(inner, asked))
    }
}

/// Approximate Cholesky factorization for SDDM/Laplacian systems.
// GIL-free is sound: pyclass state is `Sync` and immutable, the module holds none, and `detach` touches only owned copies.
#[pymodule(gil_used = false)]
fn _approx_chol(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The logger's finest lines say `TRACE`, and `setLevel("TRACE")` works.
    inflight::name_trace_level(m.py())?;
    m.add_class::<PyApproxInverse>()?;
    m.add_class::<PyClamp>()?;
    m.add_class::<PyComponent>()?;
    m.add_class::<PyConfig>()?;
    m.add_class::<PyScalingPolicy>()?;
    m.add_function(wrap_pyfunction!(factorize, m)?)?;
    Ok(())
}
