//! Bounded executor for expensive blocking work (the Argon2 admission pattern).
//!
//! [`BoundedExecutor`] gates every call through two [`Semaphore`] pools and
//! runs the admitted work on tokio's blocking pool via
//! `tokio::task::spawn_blocking`:
//!
//! - *admission* (capacity `admission`): acquired without waiting, so an
//!   overloaded executor rejects with [`Refusal::AdmissionFull`] instead of
//!   building up an unbounded population of waiters;
//! - *concurrency* (capacity `concurrency`): at most this many closures run
//!   at the same time; admitted calls wait for a permit here.
//!
//! [`BoundedExecutor::close`] is sticky: every waiting call and every later
//! call fails with [`Refusal::Closed`], while work already running completes
//! and returns its result normally.

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tokio::sync::Semaphore;

/// Why a call to [`BoundedExecutor::run`] did not produce a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The admission pool was full when the call arrived; the call was not queued.
    AdmissionFull,
    /// The executor was closed before or while the call was waiting.
    Closed,
    /// The admitted closure panicked while running on the blocking pool.
    Failed,
}

/// Bounded executor for expensive blocking work.
///
/// An admitted call holds one admission permit (counted by
/// [`BoundedExecutor::in_flight`]) from admission until the call returns, on
/// every path: success, [`Refusal::Failed`], [`Refusal::Closed`] and dropping
/// the returned future (cancellation).
pub struct BoundedExecutor {
    /// One permit per admitted call. No permits are ever added to this pool
    /// after construction, so `capacity - available_permits()` is exactly the
    /// number of admitted calls currently waiting or running.
    admission: Semaphore,
    /// One permit per running closure. `Arc` because
    /// [`Semaphore::acquire_owned`] consumes an `Arc`.
    concurrency: Arc<Semaphore>,
    /// Total number of admission permits.
    admission_capacity: usize,
    /// Sticky flag set by [`BoundedExecutor::close`].
    closed: AtomicBool,
}

impl BoundedExecutor {
    /// Creates an executor that runs at most `concurrency` closures at the
    /// same time and admits at most `admission` calls at once.
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        // The only width conversion in this type, done once at the boundary;
        // `as usize` on a `u32` never panics.
        let concurrency = concurrency.get() as usize;
        let admission = admission.get() as usize;
        Self {
            admission: Semaphore::new(admission),
            concurrency: Arc::new(Semaphore::new(concurrency)),
            admission_capacity: admission,
            closed: AtomicBool::new(false),
        }
    }

    /// Admits and runs `work` on the blocking pool.
    ///
    /// Returns [`Refusal::AdmissionFull`] immediately when the admission pool
    /// is full (admission never waits), [`Refusal::Closed`] when the executor
    /// was closed before or while the call waited, [`Refusal::Failed`] when
    /// `work` panics, and otherwise the closure's value once it has completed.
    /// The returned future is `Send`.
    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        // Closed is sticky and wins over admission: every call after close()
        // reports Closed even when the admission pool is full.
        if self.closed.load(Ordering::Acquire) {
            return Err(Refusal::Closed);
        }

        // Non-waiting admission (the Argon2 pattern): reject immediately so
        // an unbounded population of admitted-but-not-running waiters cannot
        // build up behind a slow concurrency pool. The permit stays bound to
        // `_admitted` until this call returns, so it is released on success,
        // refusal and cancellation alike.
        let _admitted = match self.admission.try_acquire() {
            Ok(admitted) => admitted,
            Err(_) => {
                // close() may have landed between the flag check above and
                // this failed admission; Closed still wins over AdmissionFull.
                if self.closed.load(Ordering::Acquire) {
                    return Err(Refusal::Closed);
                }
                return Err(Refusal::AdmissionFull);
            }
        };

        // Wait for one of the concurrency permits. The wait always
        // terminates: running closures release their permit when they finish,
        // and close() releases extra permits that wake every admitted waiter
        // so the closed-flag check below can run.
        let _permit = self.concurrency.clone().acquire_owned().await;

        // A call that was waiting while the executor closed must not start
        // work. Both permits drop here and the call reports Closed.
        if self.closed.load(Ordering::Acquire) {
            return Err(Refusal::Closed);
        }

        // Run on the blocking pool, never on an async worker thread. Both
        // permits (`_admitted` and `_permit`) are held until the closure has
        // returned; their `Drop` impls release them on every path, including a
        // panic and a dropped (cancelled) run future.
        let outcome = tokio::task::spawn_blocking(move || work()).await;
        // A `JoinError` means the closure panicked; spawn_blocking catches it.
        match outcome {
            Ok(value) => Ok(value),
            Err(_) => Err(Refusal::Failed),
        }
    }

    /// Closes the executor.
    ///
    /// Every call waiting for a concurrency permit and every later call fails
    /// with [`Refusal::Closed`]; work already running completes and its call
    /// returns the result normally. Idempotent.
    pub fn close(&self) {
        // Set the flag before releasing permits so that every call woken by
        // the release observes the closed state.
        self.closed.store(true, Ordering::Release);

        // Release one extra permit per admission slot into the concurrency
        // pool to wake the admitted calls waiting for it. Each woken call
        // re-checks the flag, returns Closed and drops the briefly held
        // permit; that drop re-wakes the next waiter, so the drain
        // propagates to every waiter, including calls admitted concurrently
        // with close(). The amount is capped by the pool's remaining
        // headroom so the internal permit count can never overflow.
        let available = self.concurrency.available_permits();
        let headroom = usize::MAX.saturating_sub(available);
        let wake = self.admission_capacity.min(headroom);
        self.concurrency.add_permits(wake);
    }

    /// Number of admitted calls currently holding an admission permit, i.e.
    /// admitted calls that are waiting for a concurrency permit or running
    /// their work.
    pub fn in_flight(&self) -> usize {
        self.admission_capacity - self.admission.available_permits()
    }
}
