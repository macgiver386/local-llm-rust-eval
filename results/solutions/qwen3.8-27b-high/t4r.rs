//! Windowed extraction scheduler.
//!
//! [`run_windowed`] runs an extraction closure over a slice of items in
//! consecutive windows of at most `workers` items, executed in parallel on a
//! dedicated per-call rayon pool, and hands each completed window's outcomes
//! to an acceptor on the calling thread before the next window starts.

#![forbid(unsafe_code)]

use std::num::{NonZeroU32, NonZeroUsize};

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// Worker-selection failure for a windowed run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    /// The platform reports zero available parallelism; selection fails closed.
    InvalidAvailableParallelism,
    /// The request exceeds the deployment ceiling; refused, never clamped.
    ExceedsDeploymentMaximum,
}

/// Failure of a [`run_windowed`] run.
#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    /// The dedicated pool could not be built; the run fails closed with no
    /// fallback to the global pool or sequential execution.
    Pool,
    /// The acceptor rejected one window's outcomes.
    Window {
        /// Zero-based index of the rejected window.
        index: usize,
        /// The error returned by the acceptor for that window.
        error: E,
    },
}

/// Select the effective worker count for a windowed run.
///
/// Checks, in order:
/// - `available == 0` -> [`WorkerSelectionError::InvalidAvailableParallelism`]
///   (checked before any other rule);
/// - `requested == 0` -> `min(available, maximum)`;
/// - `requested > maximum` -> [`WorkerSelectionError::ExceedsDeploymentMaximum`]
///   (refused, never clamped);
/// - otherwise -> `requested`, since a request may only lower the deployment
///   ceiling.
///
/// The `u32` to `usize` conversions are fail-safe: on a platform where a
/// `u32` cannot be represented as `usize`, selection fails closed with
/// [`WorkerSelectionError::InvalidAvailableParallelism`] rather than
/// truncating or panicking.
pub fn effective_workers(
    maximum: NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }
    let ceiling = usize::try_from(maximum.get())
        .map_err(|_| WorkerSelectionError::InvalidAvailableParallelism)?;
    if requested == 0 {
        return NonZeroUsize::new(available.min(ceiling))
            .ok_or(WorkerSelectionError::InvalidAvailableParallelism);
    }
    let requested =
        usize::try_from(requested).map_err(|_| WorkerSelectionError::InvalidAvailableParallelism)?;
    if requested > ceiling {
        return Err(WorkerSelectionError::ExceedsDeploymentMaximum);
    }
    NonZeroUsize::new(requested).ok_or(WorkerSelectionError::InvalidAvailableParallelism)
}

/// Run `work` over `items` in consecutive windows of at most `workers` items.
///
/// Builds one dedicated [`rayon::ThreadPool`] for this call with exactly
/// `workers` threads named `evalpool-{index}`. The global pool is never used
/// and there is no sequential fallback: a pool build failure returns
/// [`PoolRunError::Pool`]. For each window in order, `work` runs in parallel
/// on every item of the window inside the pool and the outcomes are collected
/// in input order; every task of the window has finished before
/// `accept(window_index, outcomes)` is called on the calling thread. An
/// `Err` from `accept` returns [`PoolRunError::Window`] for that window's
/// index and no later window starts, so `work` is never called on any later
/// item.
///
/// Empty input returns `Ok(0)` without calling `accept`; on success the
/// number of windows is returned. No retries, no detached work, and no
/// panicking paths.
pub fn run_windowed<T, R, E, F, G>(
    items: &[T],
    workers: NonZeroUsize,
    work: F,
    accept: G,
) -> Result<usize, PoolRunError<E>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync + Send,
    G: FnMut(usize, Vec<R>) -> Result<(), E>,
{
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.get())
        .thread_name(|index| format!("evalpool-{index}"))
        .build()
        .map_err(|_| PoolRunError::Pool)?;
    let chunk = workers.get();
    let windows = items.len().div_ceil(chunk);

    for window_index in 0..windows {
        let start = window_index * chunk;
        let end = start.saturating_add(chunk).min(items.len());
        let outcomes = pool.install(|| {
            items[start..end].par_iter().map(&work).collect::<Vec<R>>()
        });
        if let Err(error) = accept(window_index, outcomes) {
            return Err(PoolRunError::Window { index: window_index, error });
        }
    }

    Ok(windows)
}
