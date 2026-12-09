//! Windowed extraction scheduler: bounded parallelism on a dedicated rayon pool.
//!
//! Extraction items are evaluated in consecutive windows of at most `workers`
//! items. Each window is evaluated on one dedicated [`rayon::ThreadPool`] built
//! for this call, so the global pool is never used and a pool that cannot be
//! built fails the run closed instead of falling back to sequential execution.
//! Outcomes of a window are collected in input position order before `accept`
//! receives them on the calling thread, so completion order cannot matter. A
//! refusal from `accept` aborts the run: no later window starts and `work` is
//! never called on any later item.

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use std::num::{NonZeroU32, NonZeroUsize};

/// Reason a worker-count request was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    /// The machine exposes no parallelism, so no worker count can be selected.
    InvalidAvailableParallelism,

    /// The request is above the deployment ceiling; a request may only lower it.
    ExceedsDeploymentMaximum,
}

/// Selects the number of worker threads for one extraction run.
///
/// `available` describes the parallelism the machine exposes and is checked
/// first, so zero available parallelism is refused even when `requested` is zero
/// or above `maximum`. `maximum` is the deployment ceiling: `requested == 0`
/// selects `min(available, maximum)`, a request above `maximum` is refused rather
/// than clamped, and any other request is used exactly as given.
///
/// # Errors
///
/// [`WorkerSelectionError::InvalidAvailableParallelism`] when `available` is
/// zero; [`WorkerSelectionError::ExceedsDeploymentMaximum`] when `requested` is
/// nonzero and above `maximum`.
pub fn effective_workers(
    maximum: NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }

    if requested == 0 {
        // `maximum` is a `u32` ceiling; the conversion saturates only where
        // `usize` is narrower than `u32`, and there every `available` value is
        // already below the ceiling, so saturating yields the exact minimum.
        let ceiling = usize::try_from(maximum.get()).unwrap_or(usize::MAX);
        return NonZeroUsize::new(available.min(ceiling))
            .ok_or(WorkerSelectionError::InvalidAvailableParallelism);
    }

    if requested > maximum.get() {
        return Err(WorkerSelectionError::ExceedsDeploymentMaximum);
    }

    // `requested` is nonzero and within the ceiling, so it is a thread count
    // `usize` represents exactly on supported targets; `ok_or` keeps the
    // conversion total instead of reaching a panic path.
    NonZeroUsize::new(requested as usize)
        .ok_or(WorkerSelectionError::ExceedsDeploymentMaximum)
}

/// Why a windowed run failed.
#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    /// The dedicated pool could not be created; the run fails closed and no
    /// window was started.
    Pool,

    /// `accept` refused window `index`; no later window was started.
    Window { index: usize, error: E },
}

/// Evaluates `items` in consecutive windows of at most `workers` items and hands
/// each window's outcomes to `accept` on the calling thread.
///
/// Exactly one dedicated [`rayon::ThreadPool`] with `workers` threads named
/// `evalpool-{index}` is built for this call. The global pool is never used and
/// there is no sequential fallback: a pool that cannot be built is reported as
/// [`PoolRunError::Pool`]. `work` is invoked for every item of a window on
/// dedicated pool threads, all of those invocations finish before `accept` runs
/// for that window, and the outcomes are ordered by input position so completion
/// order cannot matter. A refusal from `accept` stops the run immediately: no
/// later window is started and `work` is never called on any later item.
///
/// Empty input yields `Ok(0)` and never calls `accept`.
///
/// # Panics
///
/// No input makes this function panic itself; pool build failures and `accept`
/// refusals are reported through [`PoolRunError`]. Panics raised inside `work`
/// or `accept` propagate to the caller.
pub fn run_windowed<T, R, E, F, G>(
    items: &[T],
    workers: NonZeroUsize,
    work: F,
    mut accept: G,
) -> Result<usize, PoolRunError<E>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync + Send,
    G: FnMut(usize, Vec<R>) -> Result<(), E>,
{
    let window_size = workers.get();
    if items.is_empty() {
        return Ok(0);
    }

    // One dedicated pool per call; a build failure fails closed rather than
    // degrading to sequential execution on the calling thread.
    let pool = ThreadPoolBuilder::new()
        .num_threads(window_size)
        .thread_name(|index| format!("evalpool-{index}"))
        .build()
        .map_err(|_| PoolRunError::Pool)?;

    let mut completed_windows = 0;
    for (window_index, window) in items.chunks(window_size).enumerate() {
        // `install` blocks the calling thread until the window is done and
        // evaluates the closure inside the pool, so the parallel iterator below
        // uses the dedicated threads instead of the global pool. The shared
        // borrow of `work` keeps it alive for every window while staying `Sync`.
        let outcomes: Vec<R> = pool.install(|| window.par_iter().map(&work).collect());

        accept(window_index, outcomes).map_err(|error| PoolRunError::Window {
            index: window_index,
            error,
        })?;
        completed_windows += 1;
    }

    Ok(completed_windows)
}
