//! Bounded executor for expensive blocking work (the Argon2 admission pattern).
//!
//! [`BoundedExecutor::run`] never waits for admission: a call either takes one
//! of the fixed admission permits immediately or fails with
//! [`Refusal::AdmissionFull`], so no unbounded population of waiters can build
//! up. An admitted call then waits for one of the `concurrency` execution
//! permits and runs its work on Tokio's blocking pool. Both permits are held
//! until the work has finished and are released on every path, including a
//! panicking work item and a cancelled (dropped) `run` future.
//! [`BoundedExecutor::close`] fails every waiting and later call with
//! [`Refusal::Closed`] while letting work that is already running complete.

#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use std::sync::Arc;

use tokio::sync::{watch, Semaphore};

/// Typed reason why a [`BoundedExecutor::run`] call produced no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// No admission permit was free; the call was rejected without waiting.
    AdmissionFull,
    /// The executor was closed, or was closed while the call waited for a
    /// concurrency permit.
    Closed,
    /// The work ran on the blocking pool but panicked, or its blocking task
    /// was cancelled, instead of returning a value.
    Failed,
}

/// Shared state of a [`BoundedExecutor`]; each permit pool and the closed flag
/// has exactly one authoritative owner here.
struct Inner {
    /// Bounds admitted calls, waiting or running.
    admission: Arc<Semaphore>,
    /// Bounds the works executing on the blocking pool at the same time.
    concurrency: Arc<Semaphore>,
    /// Initial admission capacity, paired with `admission` to derive the
    /// in-flight count without a second counter that could drift.
    admission_capacity: usize,
    /// Terminal closed flag; `true` once [`BoundedExecutor::close`] has run.
    closed: watch::Sender<bool>,
}

/// Runs expensive blocking work with bounded admission and bounded concurrency.
pub struct BoundedExecutor {
    inner: Arc<Inner>,
}

impl BoundedExecutor {
    /// Creates an executor that admits at most `admission` calls at once and
    /// runs at most `concurrency` of them on the blocking pool at the same
    /// time.
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        // The sender owns the flag; per-call receivers come from `subscribe`.
        // `send_replace` stores the value even when no receiver is alive.
        let (closed, _) = watch::channel(false);
        Self {
            inner: Arc::new(Inner {
                admission: Arc::new(Semaphore::new(admission.get() as usize)),
                concurrency: Arc::new(Semaphore::new(concurrency.get() as usize)),
                admission_capacity: admission.get() as usize,
                closed,
            }),
        }
    }

    /// Runs `work` on Tokio's blocking pool and returns its value.
    ///
    /// A closed executor fails immediately with [`Refusal::Closed`], taking
    /// precedence over a full admission window, which fails immediately with
    /// [`Refusal::AdmissionFull`]. An admitted call waits for a concurrency
    /// permit and fails with [`Refusal::Closed`] if the executor is closed
    /// while it waits. A panicking work item fails with [`Refusal::Failed`].
    /// Work already running when [`close`](Self::close) is called completes and
    /// returns its value normally.
    ///
    /// Both permits are held until the work has finished, even if the returned
    /// future is dropped while the work is still running; dropping the future
    /// while it waits releases the admission permit and removes the queued
    /// waiter. The returned future is `Send`.
    ///
    /// Polling the future outside a Tokio runtime panics, as with any
    /// [`tokio::task::spawn_blocking`] call.
    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        if *self.inner.closed.borrow() {
            return Err(Refusal::Closed);
        }
        // Admission never waits. The admission semaphore itself is never
        // closed, so every error means no permit was free.
        let admission_permit = match self.inner.admission.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => return Err(Refusal::AdmissionFull),
        };
        let concurrency_permit = {
            let mut closed = self.inner.closed.subscribe();
            // `biased` polls the closed flag first, so closing wins over a
            // concurrency permit that became free in the same poll.
            tokio::select! {
                biased;
                _ = closed.wait_for(|&is_closed| is_closed) => return Err(Refusal::Closed),
                permit = self.inner.concurrency.clone().acquire_owned() => match permit {
                    Ok(permit) => permit,
                    // The concurrency semaphore is never closed; unreachable.
                    Err(_) => return Err(Refusal::Closed),
                },
            }
        };
        // Move both permits into the blocking task: they are released exactly
        // when the work finishes, including on unwind, and keep holding
        // capacity if this future is dropped while the work is still running.
        let join = tokio::task::spawn_blocking(move || {
            let _admission_held = admission_permit;
            let _concurrency_held = concurrency_permit;
            work()
        });
        // A panicking work item surfaces here as a join error.
        join.await.map_err(|_| Refusal::Failed)
    }

    /// Closes the executor: every waiting call and every later call fails with
    /// [`Refusal::Closed`], while work already running completes normally and
    /// still holds its permits until finished. Closing more than once has no
    /// additional effect.
    pub fn close(&self) {
        self.inner.closed.send_replace(true);
    }

    /// Returns the number of admitted calls currently holding an admission
    /// permit, waiting or running.
    ///
    /// Derived from the admission semaphore itself, so the count cannot drift
    /// from the permits actually held; permits are only ever acquired and
    /// released, never added, so the subtraction cannot underflow.
    pub fn in_flight(&self) -> usize {
        self.inner.admission_capacity - self.inner.admission.available_permits()
    }
}
