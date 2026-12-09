//! Windowed extraction scheduler for the project's evaluation pipeline.
//!
//! This crate provides two building blocks:
//!
//! * [`effective_workers`] picks a worker count from a deployment ceiling, a
//!   caller request, and the observed available parallelism, refusing any
//!   request that would raise the ceiling above its deployment maximum.
//! * [`run_windowed`] runs a `work` function over a slice in consecutive,
//!   bounded-parallelism windows on a dedicated thread pool, handing each
//!   window's ordered results to an `accept` callback on the calling thread.
//!
//! The scheduler never uses the global rayon pool, never falls back to
//! sequential execution, and never performs detached or retried work. All code
//! is safe, and untrusted inputs are bounded so they cannot reach a panic path.

use std::num::{NonZeroU32, NonZeroUsize};

use rayon::prelude::*;

/// Error returned when the effective worker count cannot be selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    /// `available` parallelism was zero, so no positive worker count exists.
    InvalidAvailableParallelism,
    /// `requested` exceeded the deployment `maximum`; the request was refused,
    /// never clamped.
    ExceedsDeploymentMaximum,
}

/// Select the number of workers for a bounded extraction run.
///
/// Rules, applied in order:
///
/// * `available == 0` returns [`WorkerSelectionError::InvalidAvailableParallelism`]
///   and is checked before anything else.
/// * `requested == 0` selects `min(available, maximum)`: use as much parallelism
///   as is available, but never above the deployment ceiling.
/// * `requested > maximum` returns [`WorkerSelectionError::ExceedsDeploymentMaximum`];
///   the request is refused, never clamped, because a request may only *lower*
///   the deployment ceiling.
/// * Otherwise the request is honored.
///
/// A `requested` value may only lower the deployment ceiling, never raise it.
// Both `NonZeroUsize::new(...)` constructions below are provably infallible:
// `available` and `maximum` are >= 1, and the final branch only runs when
// `requested` is >= 1. The `expect_used` pedantic lint is silenced because no
// untrusted input can make these `Option`s `None`.
#[allow(clippy::expect_used)]
pub fn effective_workers(
    maximum: NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    // Available parallelism of zero is rejected first.
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }

    // A zero request means "as much as allowed", capped by the ceiling. Both
    // operands are >= 1, so their minimum is a positive count.
    if requested == 0 {
        let chosen = available.min(maximum.get() as usize);
        return Ok(NonZeroUsize::new(chosen).expect("min of two positive values is >= 1"));
    }

    // A request above the ceiling is refused, never clamped.
    if requested > maximum.get() {
        return Err(WorkerSelectionError::ExceedsDeploymentMaximum);
    }

    // `requested` is >= 1 here because the zero case was handled above.
    Ok(NonZeroUsize::new(requested as usize).expect("requested is >= 1 here"))
}

/// Error returned by [`run_windowed`].
#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    /// The dedicated thread pool could not be built; execution failed closed.
    Pool,
    /// `accept` rejected window `index` with `error`, stopping all later windows.
    Window {
        /// Index of the window whose `accept` callback returned an error.
        index: usize,
        /// The error returned by `accept`.
        error: E,
    },
}

/// Run `work` over `items` in consecutive, bounded windows on a dedicated pool.
///
/// A single dedicated `rayon::ThreadPool` is built for this call with exactly
/// `workers` threads named `evalpool-{index}`. The global pool is never used and
/// there is no sequential fallback: if the pool cannot be built,
/// [`PoolRunError::Pool`] is returned (fail closed).
///
/// `items` is split into consecutive windows of at most `workers` items. For each
/// window, in input order:
///
/// 1. `work` runs on every item of the window in parallel inside the dedicated
///    pool, and the outcomes are collected in input order (completion order is
///    irrelevant). Every task of the window is joined before the next step.
/// 2. `accept(window_index, outcomes)` runs on the calling thread.
///
/// If `accept` returns `Err(e)`, [`PoolRunError::Window`] is returned and no later
/// window is started, so `work` is never called on any later item. On success the
/// total number of windows is returned. Empty `items` returns `Ok(0)` without
/// calling `accept`.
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
    // Empty input is a defined no-op: no pool, no work, no accept call.
    if items.is_empty() {
        return Ok(0);
    }

    // Build exactly one dedicated pool for this call. Never reuse the global pool
    // and never fall back to sequential execution: a build failure fails closed.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.get())
        .thread_name(|index| format!("evalpool-{index}"))
        .build()
        .map_err(|_| PoolRunError::Pool)?;

    let window_size = workers.get();
    let mut accept = accept;
    let mut window_index = 0usize;

    // Consecutive windows of at most `workers` items, processed in input order.
    for window in items.chunks(window_size) {
        // Run `work` on every item of this window in parallel on the dedicated
        // pool, collecting outcomes in input order. `collect` joins every task of
        // the window, so all tasks finish before `accept` runs below. `work` is
        // borrowed (not moved) so it remains usable across all windows.
        let outcomes: Vec<R> = pool
            .install(|| window.par_iter().map(&work).collect());

        // `accept` runs on the calling thread. A refusal stops all later windows.
        accept(window_index, outcomes).map_err(|error| PoolRunError::Window {
            index: window_index,
            error,
        })?;

        window_index += 1;
    }

    Ok(window_index)
}
