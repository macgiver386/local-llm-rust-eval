#![forbid(unsafe_code)]

//! Windowed extraction scheduling: bounded parallelism on a dedicated rayon pool.

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

/// Refusal of a worker-count selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    /// The machine reports no available parallelism.
    InvalidAvailableParallelism,
    /// The request exceeds the deployment ceiling; it is refused, never clamped.
    ExceedsDeploymentMaximum,
}

/// Select the effective worker count for one extraction run.
///
/// `available == 0` is refused first as [`WorkerSelectionError::InvalidAvailableParallelism`].
/// A `requested` of zero selects `min(available, maximum)`. A request above `maximum` is
/// refused as [`WorkerSelectionError::ExceedsDeploymentMaximum`]; any other request is
/// returned unchanged, so a request may only lower the deployment ceiling.
pub fn effective_workers(
    maximum: std::num::NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<std::num::NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }
    let ceiling = maximum.get();
    if requested > ceiling {
        return Err(WorkerSelectionError::ExceedsDeploymentMaximum);
    }
    let selected = if requested == 0 {
        // Unset request: the deployment ceiling, still bounded by real availability.
        usize::try_from(ceiling).unwrap_or(usize::MAX).min(available)
    } else {
        // Refuse instead of truncating where usize cannot represent a u32.
        usize::try_from(requested).map_err(|_| WorkerSelectionError::ExceedsDeploymentMaximum)?
    };
    // Both branches yield at least one worker; fail closed rather than panic if not.
    std::num::NonZeroUsize::new(selected).ok_or(WorkerSelectionError::InvalidAvailableParallelism)
}

/// Error raised by one windowed run.
#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    /// The dedicated pool could not be built; no work ran and nothing fell back.
    Pool,
    /// `accept` rejected this window; no later window was started.
    Window { index: usize, error: E },
}

/// Run `work` over `items` in consecutive windows of at most `workers` items each.
///
/// Each call builds one dedicated pool with exactly `workers` threads named
/// `evalpool-{index}`; a build failure returns [`PoolRunError::Pool`] and never falls back
/// to the global pool or to sequential execution. Every task of a window finishes before
/// `accept` runs on the calling thread with the window index and the outcomes in input
/// order, so completion order does not matter. An `accept` error stops the run before any
/// later item is touched. Returns the number of completed windows; empty input returns
/// `Ok(0)` without calling `accept`. Work is never detached or retried; a panic inside
/// `work` propagates to the caller once rayon has joined the window.
pub fn run_windowed<T, R, E, F, G>(
    items: &[T],
    workers: std::num::NonZeroUsize,
    work: F,
    mut accept: G,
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
    let windows = items.chunks(workers.get()).len();
    for (index, window) in items.chunks(workers.get()).enumerate() {
        // collect joins every task of the window and preserves input order, so
        // completion order cannot leak into `accept`.
        let outcomes: Vec<R> = pool.install(|| window.par_iter().map(&work).collect());
        accept(index, outcomes).map_err(|error| PoolRunError::Window { index, error })?;
    }
    Ok(windows)
}
