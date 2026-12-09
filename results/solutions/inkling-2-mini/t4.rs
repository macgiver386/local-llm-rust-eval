//! Bounded parallel map over an owned item list.
//!
//! Every spawned worker is joined before [`run_bounded`] returns.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

/// Processes `items` with at most `workers` calls to `f` in flight.
///
/// * Every item is processed exactly once, even if some calls fail.
/// * Calls that fail do not prevent the remaining items from being processed.
/// * On success, returns `Ok` with the results in input order.
/// * If any call fails, returns `Err` with the error of the lowest-index
///   failing item.
/// * An empty `items` yields `Ok(Vec::new())`.
/// * `f` is shared and called from up to `workers` threads concurrently, so it
///   must be `Sync`. Each item is consumed by exactly one call; `T` does not
///   need `Clone`.
/// * Panics in `f` propagate to the caller after all spawned threads are joined.
///
/// All threads are spawned inside `std::thread::scope`, which guarantees every
/// spawned thread is joined before the function returns.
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

    let len = items.len();
    // Ownership of each item stays in one slot; each index is fetched exactly
    // once, so `guard[i].take()` can never return None.
    let slots = Mutex::new(items.into_iter().map(Some).collect::<Vec<Option<T>>>());
    let next = AtomicUsize::new(0);
    let results: Vec<Mutex<Option<Result<R, E>>>> = (0..len).map(|_| Mutex::new(None)).collect();
    let worker_count = workers.get().min(len);

    std::thread::scope(|s| {
        for _ in 0..worker_count {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= len {
                        break;
                    }

                    let item = {
                        let mut guard = lock_recover(&slots);
                        guard[i].take()
                    };
                    let Some(item) = item else {
                        // Unreachable by construction (each index is fetched
                        // exactly once). Skip defensively rather than panic.
                        continue;
                    };

                    let outcome = f(item);

                    let mut guard = lock_recover(&results[i]);
                    *guard = Some(outcome);
                }
            });
        }
    });

    let mut outputs: Vec<R> = Vec::with_capacity(len);
    for slot in &results {
        let outcome = {
            let mut guard = lock_recover(slot);
            guard.take()
        };
        let Some(outcome) = outcome else {
            // Unreachable by construction: every thread joined and stored
            // exactly one outcome for its slot.
            continue;
        };
        let value = outcome?;
        outputs.push(value);
    }

    Ok(outputs)
}

/// Recovers a poisoned guard instead of panicking.
///
/// Locks are never held while `f` runs, so poisoning cannot originate here;
/// this is defense-in-depth for a crash elsewhere and can never fabricate a result.
fn lock_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}
