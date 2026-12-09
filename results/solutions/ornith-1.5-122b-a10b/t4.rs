//! Bounded parallel map with explicit thread ownership.
//!
//! [`run_bounded`] fans the elements of `items` out to a bounded pool of worker
//! threads, invokes `f` on each element exactly once, and joins every worker
//! before returning. Results come back in input order; if any call fails, the
//! error of the lowest-index failing item is returned.

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

/// Applies `f` to every element of `items` using at most `workers` threads.
///
/// Guarantees:
///
/// * At most `workers` calls to `f` run at once, and they run in parallel when
///   `workers > 1` and `items` holds more than one element.
/// * Every element is passed to `f` exactly once, even when some calls return
///   `Err`; a failure neither skips nor re-runs any other element.
/// * On success the results are returned in input order.
/// * On any failure the returned error is that of the lowest-index failing item.
/// * Empty input returns `Ok(Vec::new())`.
///
/// `T` need not be `Clone`: each element is moved into exactly one worker.
///
/// # Panics
///
/// Panics only if `f` itself unwinds; `f` is contractually expected to return a
/// `Result` rather than panic. No panic is reachable from the *contents* of
/// `items` — indices are positional and the shared queue is lock-poison
/// recovered.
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
    let n = items.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    // Shared work queue of (index, item). The index preserves input order and
    // attributes any error to the right item; moving items in avoids `T: Clone`.
    let queue: Arc<Mutex<VecDeque<(usize, T)>>> =
        Arc::new(Mutex::new(items.into_iter().enumerate().collect()));

    // Never spawn more workers than there are items to process.
    let worker_count = workers.get().min(n);

    // Shared view of `f`; a `&F` is `Send` because `F: Sync`, so each worker may
    // call it without `f` itself needing to be `Send`.
    let f_ref = &f;

    // Each worker accumulates into its own local vector, so results never
    // contend on write.
    let mut messages: Vec<(usize, Result<R, E>)> = Vec::with_capacity(n);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let queue = queue.clone();
            handles.push(scope.spawn(move || {
                let mut local: Vec<(usize, Result<R, E>)> = Vec::new();
                loop {
                    // Hold the lock only long enough to claim one item, then
                    // release it before running `f` so calls truly overlap.
                    let claimed = {
                        let mut guard =
                            queue.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                        guard.pop_front()
                    };
                    match claimed {
                        Some((index, item)) => local.push((index, f_ref(item))),
                        None => break,
                    }
                }
                local
            }));
        }

        // Join every worker before leaving the scope. Joining cannot fail: a
        // worker only ever returns its local vector, and the queue lock above is
        // lock-poison recovered.
        for handle in handles {
            messages.extend(handle.join().expect("worker did not panic"));
        }
    });

    // Restore input order and, with it, the lowest-index error.
    messages.sort_unstable_by_key(|pair| pair.0);

    // Index-sorted, so the first `Err` encountered is the lowest-index failure;
    // otherwise every element is collected in order.
    let mut results = Vec::with_capacity(n);
    for (_, outcome) in messages {
        results.push(outcome?);
    }
    Ok(results)
}
