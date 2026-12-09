//! Bounded parallel map with explicit thread ownership.
//!
//! [`run_bounded`] applies a closure to every item on a fixed pool of
//! scoped threads: at most `workers` calls run at the same time and every
//! spawned thread is joined before the function returns.

#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::{Mutex, PoisonError};
use std::thread;

/// Runs `f` over every item in `items` with at most `workers` calls of `f`
/// running concurrently.
///
/// All processing happens on threads spawned with [`thread::scope`], and
/// every one of them is joined before this function returns, so no worker
/// outlives the call. Each item is handed to exactly one worker, and items
/// are still processed when other calls fail. On success the results are
/// returned in input order; if any call fails, the error of the
/// lowest-index failing item is returned. Empty input returns
/// `Ok(Vec::new())`.
///
/// # Errors
///
/// Returns the error of the lowest-index item for which `f` failed, if any
/// call fails.
///
/// # Panics
///
/// This function has no panic path of its own for any input. A panic inside
/// `f` propagates out of the scope, like any other scoped thread.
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
    let count = items.len();
    if count == 0 {
        return Ok(Vec::new());
    }

    // Single shared claim queue. Claiming pops the front under the lock, so
    // each item is handed to exactly one worker exactly once, even when
    // some calls fail.
    let queue = Mutex::new(VecDeque::from(items));

    let mut pairs: Vec<(usize, Result<R, E>)> = thread::scope(|scope| {
        // Each worker runs one `f` call at a time, so the number of live
        // threads bounds the number of concurrent `f` calls. Never spawn
        // more threads than items.
        let worker_count = workers.get().min(count);
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(scope.spawn(|| {
                let mut done = Vec::new();
                loop {
                    // Claim under the lock; `f` only runs after the guard
                    // is dropped, so the calls of different workers
                    // overlap instead of serializing on the lock.
                    let claimed = {
                        let mut guard = queue
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        // The queue is drained from the front in input
                        // order, so the number of items already claimed
                        // (`count - remaining`) is the front item's input
                        // index.
                        let index = count - guard.len();
                        guard.pop_front().map(|item| (index, item))
                    };
                    match claimed {
                        Some((index, item)) => done.push((index, f(item))),
                        None => break,
                    }
                }
                done
            }));
        }

        // Join every spawned thread explicitly before the scope ends, so no
        // worker is still running when this function returns. A worker
        // panic is re-raised on this thread so it propagates, like any
        // other scoped thread.
        let mut pairs = Vec::with_capacity(count);
        for handle in handles {
            match handle.join() {
                Ok(done) => pairs.extend(done),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        pairs
    });

    // Claimed indices form a permutation of `0..count`, so sorting
    // restores input order and the first error in that order is the
    // lowest-index failing item.
    pairs.sort_by_key(|(index, _)| *index);

    let mut error = None;
    let mut values = Vec::with_capacity(count);
    for (_, result) in pairs {
        match result {
            Ok(value) => values.push(value),
            Err(err) => {
                if error.is_none() {
                    error = Some(err);
                }
            }
        }
    }

    match error {
        Some(err) => Err(err),
        None => Ok(values),
    }
}
