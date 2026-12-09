//! Bounded parallel map over an owned input vector.
//!
//! A fixed number of worker lanes share the work: every lane owns a contiguous,
//! non-empty chunk of the input outright, and reports its outcomes back through a
//! channel that outlives the lanes. [`std::thread::scope`] owns the threads, so
//! nothing escapes the call and no thread outlives the map.

#![forbid(unsafe_code)]

use std::num::NonZeroUsize;
use std::sync::mpsc;

/// Runs `f` over every element of `items` with at most `workers` calls in flight.
///
/// # Inputs
/// * `items` — the elements to map. They are consumed by value and moved into
///   exactly one lane, so `T` needs no `Clone`.
/// * `workers` — the maximum number of concurrent `f` calls. No lane is created
///   for work that does not exist: the lane count is
///   `workers.get().min(items.len())`, which also keeps an absurd `workers` value
///   from spawning a thread per requested lane.
/// * `f` — the mapping function, shared by all lanes (`F: Sync`).
///
/// # Outputs
/// On success the returned vector holds exactly one result per input element, in
/// input order. An empty input returns `Ok(Vec::new())` and spawns no threads.
///
/// If any call fails, every remaining element is still processed (each element is
/// visited exactly once, failures included) and the error of the lowest-index
/// failing element is returned. Results produced after that point are dropped.
///
/// # Side effects
/// Spawns at most `workers` threads and joins all of them before returning,
/// whether the map succeeded or failed, so no thread, lane-local allocation or
/// borrowed state outlives the call.
///
/// # Panics
/// Panics only when `f` panics; that panic is propagated after the surviving
/// lanes are joined. No element value, index or length can turn an argument into
/// a panic path: chunk bounds are derived from `items.len()`, and the result
/// channel is guaranteed open for the whole scope, which the `expect` calls
/// document rather than use to handle untrusted input.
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
    if total == 0 {
        return Ok(Vec::new());
    }

    let lane_count = workers.get().min(total);

    // Split the input into contiguous, non-empty chunks before spawning anything.
    // Each lane owns its chunk outright, so no element is shared, cloned or
    // revisited, and the chunk offset restores input order after the lanes finish.
    let base = total / lane_count;
    let extra = total % lane_count;
    let mut chunks: Vec<(usize, Vec<T>)> = Vec::with_capacity(lane_count);
    let mut pending = items;
    let mut offset = 0usize;
    for lane in 0..lane_count {
        let len = base + usize::from(lane < extra);
        let remainder = pending.split_off(len);
        chunks.push((offset, pending));
        pending = remainder;
        offset += len;
    }

    let (tx, rx) = mpsc::channel::<(usize, Vec<Result<R, E>>) >();

    std::thread::scope(|scope| {
        let f = &f;
        for (offset, chunk) in chunks {
            let lane_tx = tx.clone();
            scope.spawn(move || {
                let mut outcomes = Vec::with_capacity(chunk.len());
                for element in chunk {
                    outcomes.push(f(element));
                }
                // The receiver lives in the calling frame for the whole scope, so
                // this send cannot fail while a lane is running.
                lane_tx
                    .send((offset, outcomes))
                    .expect("result channel is alive for the lifetime of the scope");
            });
        }
    });

    // One message per lane; the scope has joined every sender, so all are present.
    let mut lanes: Vec<(usize, Vec<Result<R, E>>)> = Vec::with_capacity(lane_count);
    for _ in 0..lane_count {
        lanes.push(rx.recv().expect("every lane reports exactly once"));
    }
    lanes.sort_unstable_by_key(|&(offset, _)| offset);

    let mut results = Vec::with_capacity(total);
    let mut failure: Option<E> = None;
    for (_, outcomes) in lanes {
        for outcome in outcomes {
            if failure.is_some() {
                // Later elements were still processed; only the first failure and
                // the results preceding it are reportable.
                continue;
            }
            match outcome {
                Ok(value) => results.push(value),
                Err(error) => failure = Some(error),
            }
        }
    }

    match failure {
        Some(error) => Err(error),
        None => Ok(results),
    }
}
