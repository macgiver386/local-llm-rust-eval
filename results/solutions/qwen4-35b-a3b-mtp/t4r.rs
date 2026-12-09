//! Windowed extraction scheduler: bounded parallelism on one dedicated rayon pool
//! built per call.
//!
//! Items are split into consecutive windows of at most `workers` items. Each window
//! runs entirely inside that pool, every task of the window finishes before the
//! window is accepted, and acceptance happens window by window, in order, on the
//! calling thread. Rayon's global pool is never used and there is no sequential
//! fallback: a pool that cannot be built fails the whole run closed.

#![forbid(unsafe_code)]

use rayon::prelude::*;
use std::num::{NonZeroU32, NonZeroUsize};

/// Why a worker count could not be resolved for a scheduling run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    /// No execution slot is available (`available == 0`), so no worker count can be
    /// selected. This rule is evaluated first.
    InvalidAvailableParallelism,
    /// `requested` is above the deployment ceiling. A request may only lower the
    /// ceiling, never raise it, so the request is refused instead of clamped.
    ExceedsDeploymentMaximum,
}

/// Resolve the worker count for one scheduling run.
///
/// # Inputs
///
/// * `maximum` — deployment ceiling (protected configuration); no run may exceed it.
/// * `requested` — authoritative request; `0` means "take as much parallelism as the
///   ceiling and the currently available parallelism allow".
/// * `available` — parallelism actually usable right now.
///
/// # Rules
///
/// 1. `available == 0` is checked first and always yields
///    [`WorkerSelectionError::InvalidAvailableParallelism`].
/// 2. `requested == 0` selects `min(available, maximum)`.
/// 3. `requested > maximum` yields [`WorkerSelectionError::ExceedsDeploymentMaximum`]
///    and is never clamped down to the ceiling.
/// 4. Any other `requested` is used unchanged.
///
/// # Output
///
/// `Ok` carries a nonzero worker count; `Err` carries the refusal reason. Nothing is
/// read, written or spawned here, and the function never panics: every path returns.
pub fn effective_workers(
    maximum: NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }

    let workers = if requested == 0 {
        available.min(maximum.get() as usize)
    } else if requested > maximum.get() {
        return Err(WorkerSelectionError::ExceedsDeploymentMaximum);
    } else {
        requested as usize
    };

    // Every input is nonzero on the paths reaching here, so the constructor cannot
    // fail; `ok_or` keeps the function total instead of panicking on an unreachable
    // branch.
    NonZeroUsize::new(workers).ok_or(WorkerSelectionError::InvalidAvailableParallelism)
}

/// Why a windowed run failed.
#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    /// The dedicated pool could not be built. The run failed closed: no item was
    /// processed and no window was accepted.
    Pool,
    /// `accept` rejected the window at `index`; the acceptance error is carried
    /// unchanged. No later window is started after this failure.
    Window { index: usize, error: E },
}

/// Run `work` over `items` on one dedicated pool of exactly `workers` threads and
/// accept the outcomes window by window.
///
/// # Inputs
///
/// * `items` — read-only inputs, shared by all tasks of a window.
/// * `workers` — exact number of pool threads (`evalpool-0` … `evalpool-{n-1}`); it
///   is also the maximum window length.
/// * `work` — maps one item to its outcome; it runs on pool threads.
/// * `accept` — consumes one whole window on the calling thread, in window order.
///
/// # Contract
///
/// * Items are split into consecutive windows of at most `workers` items.
/// * Each window is installed on the dedicated pool, so all of its tasks finish
///   before `accept` runs; outcomes keep input order regardless of completion order.
/// * If `accept` returns `Err(e)`, the run returns
///   [`PoolRunError::Window`] with that index and error and starts no later window,
///   so `work` is never called on any later item. Windows already accepted keep their
///   effects: cancellation is not rollback, and nothing is retried.
/// * `Ok` carries the number of windows completed. Empty input yields `Ok(0)`
///   without calling `accept`.
///
/// # Side effects and lifetime
///
/// Exactly one pool is built per call and dropped when the function returns; the
/// global pool is never used and there is no sequential fallback. A build failure
/// returns [`PoolRunError::Pool`] with nothing processed. No data is persisted, no
/// secret is logged, and no user-controlled value is turned into executable text.
///
/// # Panics
///
/// None from this function: `workers` is [`NonZeroUsize`], so the window split is
/// always valid. Failures surface only through [`PoolRunError`]; panics inside
/// `work` or `accept` are the caller's own contract and abort the run.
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
    // One pool per call, exactly `workers` threads, never the global pool.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.get())
        .thread_name(|index| format!("evalpool-{index}"))
        .build()
        .map_err(|_| PoolRunError::Pool)?;

    // Held by reference so every window installs the same `work`.
    let work = &work;

    let mut completed = 0usize;
    for (index, window) in items.chunks(workers.get()).enumerate() {
        // `install` runs the closure on this thread with the pool as the scope of
        // evaluation, so `work` executes on pool threads; `collect` blocks until
        // every task of the window finished and preserves input order.
        let outcomes: Vec<R> = pool.install(|| window.par_iter().map(work).collect());

        // Acceptance runs on the calling thread, only after the whole window ended.
        accept(index, outcomes).map_err(|error| PoolRunError::Window { index, error })?;
        completed += 1;
    }

    Ok(completed)
}
