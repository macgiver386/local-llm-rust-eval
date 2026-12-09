//! Windowed extraction scheduler: bounded parallelism on a dedicated rayon pool.
//!
//! Never uses the global rayon pool and never falls back to sequential execution.

use std::num::NonZeroUsize;
use rayon::prelude::*;

/// Errors returned by [`effective_workers`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    /// No parallelism is available to run the workload.
    InvalidAvailableParallelism,
    /// The requested worker count exceeds the deployment maximum; refusal is never clamped.
    ExceedsDeploymentMaximum,
}

/// Compute the effective worker count for a windowed run.
///
/// `maximum` is the deployment ceiling (always nonzero), `requested` is the caller's
/// preferred count and `available` is the parallelism actually usable on this host.
///
/// Rules (in order):
/// - `available == 0` -> `InvalidAvailableParallelism` (checked first).
/// - `requested == 0` -> `min(available, maximum)`.
/// - `requested > maximum` -> `ExceedsDeploymentMaximum` (refused, never clamped).
/// - otherwise -> `requested`.
///
/// A request may only lower the deployment ceiling.
pub fn effective_workers(
    maximum: std::num::NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }
    if requested == 0 {
        // Both `available` and `maximum` are nonzero, so the minimum is nonzero.
        let cap = available.min(maximum.get() as usize);
        return NonZeroUsize::new(cap).ok_or(WorkerSelectionError::InvalidAvailableParallelism);
    }
    if requested > maximum.get() {
        return Err(WorkerSelectionError::ExceedsDeploymentMaximum);
    }
    // `requested` is nonzero here and fits in a usize.
    NonZeroUsize::new(requested as usize).ok_or(WorkerSelectionError::InvalidAvailableParallelism)
}

/// Errors returned by [`run_windowed`].
#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    /// The dedicated thread pool could not be built (fail closed).
    Pool,
    /// A window's `accept` returned an error; later windows never start.
    Window { index: usize, error: E },
}

/// Run `work` over `items` in consecutive windows of at most `workers` items.
///
/// One dedicated rayon [`rayon::ThreadPool`] is built per call with exactly `workers`
/// threads named `evalpool-{index}`; the global pool is never used and there is no
/// sequential fallback. For each window, `work` runs on every item in parallel inside
/// the dedicated pool and outcomes are collected in input order. Every task in the
/// window is finished before `accept(window_index, outcomes)` runs on the calling
/// thread. If a window's `accept` returns an error, that error is returned as
/// [`PoolRunError::Window`] and no later window (or any later item) is started.
///
/// Returns the number of windows processed on success, or `Ok(0)` for empty input
/// without calling `accept`.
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
    if items.is_empty() {
        return Ok(0);
    }
    let window_size = workers.get();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(window_size)
        .thread_name(|index| format!("evalpool-{}", index))
        .build()
        .map_err(|_| PoolRunError::Pool)?;

    let window_count = items.len().div_ceil(window_size);

    for (window_index, window) in items.chunks(window_size).enumerate() {
        let outcomes: Vec<R> = pool.install(|| {
            window.par_iter().map(&work).collect()
        });
        if let Err(error) = accept(window_index, outcomes) {
            return Err(PoolRunError::Window { index: window_index, error });
        }
    }
    Ok(window_count)
}
