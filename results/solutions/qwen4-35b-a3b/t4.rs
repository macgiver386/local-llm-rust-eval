//! Bounded-concurrency parallel map on scoped standard-library threads.

use std::num::NonZeroUsize;
use std::thread;

/// Maps `f` over every item of `items`, with at most `workers` calls of `f`
/// running at the same time.
///
/// # Concurrency and ownership
///
/// `items` is split into `lanes = min(workers, items.len())` contiguous,
/// as-evenly-as-possible runs. Each run is moved into its own worker thread, so
/// ownership of every item passes to exactly one lane: nothing is cloned,
/// borrowed across threads or visited twice. `thread::scope` owns the workers
/// and does not return until all of them have been joined, whether `f`
/// succeeded, returned an error or panicked.
///
/// # Results and failures
///
/// * Empty input returns `Ok(Vec::new())` and spawns no threads.
/// * If every call succeeds, results are returned in input order.
/// * If any call fails, the error of the lowest-index failing item is returned.
///   A failure never skips, retries or duplicates work: the remaining items are
///   still processed exactly once, and their outcomes are discarded with the
///   partial result vector.
///
/// # Panics
///
/// No input reaches a panic path. The only panics are a panic raised inside `f`
/// (its original payload is resumed on the calling thread) and an OS failure to
/// create a worker thread, which `thread::scope` reports by panicking.
pub fn run_bounded<T, R, E, F>(
    items: Vec<T>,
    workers: NonZeroUsize,
    f: F,
) -> Result<Vec<R>, E>
where
    T: Send,
    R: Send,
    E: Send,
    F: Fn(T) -> Result<R, E> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let total = items.len();
    // One worker per non-empty run: never a thread without work, and every lane
    // is used whenever there are at least `workers` items.
    let lanes = total.min(workers.get());
    let base = total / lanes;
    let remainder = total % lanes;

    // Contiguous, as-evenly-as-possible partition. `split_off` moves the tail
    // out of `remaining` and leaves this run's prefix behind, so each item is
    // owned by exactly one lane and the runs cover the input exactly once.
    let mut remaining = items;
    let mut runs: Vec<Vec<T>> = Vec::with_capacity(lanes);
    for lane in 0..lanes {
        let size = if lane < remainder { base + 1 } else { base };
        let mut head = std::mem::take(&mut remaining);
        let tail = head.split_off(size);
        runs.push(head);
        remaining = tail;
    }

    // Every lane borrows the same closure. Borrowing instead of moving keeps the
    // lane closures `Send` (`F: Sync`) and lets each thread take its own copy of
    // the reference.
    let f = &f;

    // `thread::scope` owns the workers: it joins all of them before returning.
    let lane_results: Vec<Vec<Result<R, E>>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(lanes);
        for run in runs {
            handles.push(scope.spawn(move || run.into_iter().map(f).collect()));
        }

        // Join in spawn order; runs are contiguous slices of the input, so
        // spawn order is input order.
        let mut results = Vec::with_capacity(lanes);
        for handle in handles {
            match handle.join() {
                Ok(run) => results.push(run),
                // A join only fails when the worker panicked, which can happen
                // only inside `f`. Resume that payload here so the failure is
                // reported once on the calling thread and a partially filled
                // result set is never returned as if it were complete.
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        results
    });

    // Concatenate the runs in input order. Scanning in that same order makes the
    // first failure encountered the one from the lowest-index failing item.
    let mut values: Vec<R> = Vec::with_capacity(total);
    let mut failure: Option<E> = None;
    for run in lane_results {
        for outcome in run {
            match outcome {
                Ok(value) => values.push(value),
                Err(error) => {
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
            }
        }
    }

    match failure {
        Some(error) => Err(error),
        None => Ok(values),
    }
}
