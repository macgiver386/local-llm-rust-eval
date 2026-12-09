//! Bounded parallel map with explicit thread ownership.

#![forbid(unsafe_code)]

use std::num::NonZeroUsize;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;

/// Maps every item through `f` using at most `workers` concurrent threads.
///
/// Items are claimed one at a time from a shared queue by scoped worker
/// threads, so at most `workers` calls of `f` run concurrently and, given at
/// least `workers` items, the calls genuinely overlap in parallel. Every item
/// is passed to `f` exactly once, even when other calls fail, and every
/// spawned thread is joined before this function returns.
///
/// On success the results appear in input order. If any call fails, the error
/// of the lowest-index failing item is returned and all other outcomes are
/// dropped. Empty input returns an empty vector without calling `f`. `T` is
/// only ever moved, never cloned.
///
/// A panic inside `f` is propagated to the caller after all worker threads
/// have been joined. No input value can reach a panic path here.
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
    let total = items.len();

    // Each entry carries its original index, which restores the input order
    // without cloning `T`; the queue is reversed so `pop` hands items out in
    // input order.
    let pending: Mutex<Vec<(usize, T)>> =
        Mutex::new(items.into_iter().enumerate().rev().collect());

    // Workers publish `(original index, outcome)` pairs in completion order;
    // the stored index is the only ordering authority when merging.
    let outcomes: Mutex<Vec<(usize, Result<R, E>)>> = Mutex::new(Vec::new());

    // Never spawn more threads than there is work: the concurrency ceiling is
    // at or below `workers`, and empty input spawns no thread at all.
    let thread_count = workers.get().min(total);

    thread::scope(|scope| {
        for _ in 0..thread_count {
            scope.spawn(|| {
                loop {
                    // Claim one item. The queue lock is released before `f`
                    // runs, so a slow call never blocks the other workers.
                    let Some((index, item)) = lock(&pending).pop() else {
                        break;
                    };
                    let outcome = f(item);
                    lock(&outcomes).push((index, outcome));
                }
            });
        }
    });

    // All threads are joined and every claimed item was published exactly
    // once, so `outcomes` holds one entry per input item. Sorting by the
    // original index restores input order, which makes the first error the
    // scan meets the lowest-index failing item.
    let mut outcomes = outcomes.into_inner().unwrap_or_else(PoisonError::into_inner);
    outcomes.sort_unstable_by_key(|(index, _)| *index);

    let mut results = Vec::with_capacity(outcomes.len());
    for (_, outcome) in outcomes {
        results.push(outcome?);
    }
    Ok(results)
}

/// Locks `mutex`, treating poisoning as recoverable instead of panicking.
///
/// Every critical section here only pops from or pushes into a `Vec`, and
/// `f` always runs with no lock held, so poisoning cannot occur; recovering
/// the guard keeps this module off panic paths even if that ever changes.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
