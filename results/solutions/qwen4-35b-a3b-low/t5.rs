//! Bounded execution of expensive blocking work.
//!
//! [`BoundedExecutor`] implements the admission pattern used for costly, blocking
//! operations (Argon2 hashing, password verification, archive processing): a call
//! first takes an admission permit without waiting, so an unbounded flood of calls is
//! refused instead of queued, and an admitted call then waits for one of a fixed number
//! of concurrency permits before its work is handed to tokio's blocking pool.

#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::spawn_blocking;

/// Why a call did not produce a work result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// The admission budget is exhausted; the call was refused without waiting.
    AdmissionFull,
    /// The executor is closed, so the call will not start.
    Closed,
    /// The admitted work did not complete, for example because it panicked.
    Failed,
}

/// State shared by the executor handle and by the tasks it starts.
///
/// Both semaphores are behind an [`Arc`] because a running work holds its own permits
/// after the executor handle may already be gone.
struct Inner {
    /// Permits bounding how many calls may be admitted at once.
    admission: Arc<Semaphore>,
    /// Permits bounding how many works run at the same time.
    concurrency: Arc<Semaphore>,
    /// Set by [`BoundedExecutor::close`].
    closed: AtomicBool,
    /// Admitted calls that are waiting or running.
    in_flight: AtomicUsize,
}

/// Releases the in-flight count when the admitted call finishes.
///
/// The guard travels into the blocking task together with both permits, so all three
/// are released exactly when the work finishes, including when the work unwinds.
struct InFlight(Arc<Inner>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Runs expensive blocking work under bounded admission and concurrency budgets.
pub struct BoundedExecutor {
    inner: Arc<Inner>,
}

impl BoundedExecutor {
    /// Creates an executor that runs at most `concurrency` works at the same time and
    /// admits at most `admission` calls at once.
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        Self {
            inner: Arc::new(Inner {
                admission: Arc::new(Semaphore::new(admission.get() as usize)),
                concurrency: Arc::new(Semaphore::new(concurrency.get() as usize)),
                closed: AtomicBool::new(false),
                in_flight: AtomicUsize::new(0),
            }),
        }
    }

    /// Runs `work` on the blocking pool under the admission and concurrency budget.
    ///
    /// Admission is never waited for: [`Refusal::AdmissionFull`] is returned at once
    /// when no admission permit is free, so no queue of waiting callers can build up.
    /// An admitted call then waits for a concurrency permit, is refused with
    /// [`Refusal::Closed`] if the executor closes while it waits, and otherwise runs
    /// `work` on tokio's blocking pool, returning [`Refusal::Failed`] if the work
    /// panics. Both permits are held until the work has finished: dropping the returned
    /// future before the work starts releases them, and dropping it afterwards leaves
    /// the running work to finish while its permits stay held.
    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let admission = match self.acquire_admission() {
            Ok(permit) => permit,
            Err(refusal) => return Err(refusal),
        };
        let in_flight = InFlight(Arc::clone(&self.inner));
        let concurrency = self.acquire_concurrency().await?;
        if self.is_closed() {
            // Both permits are released when these locals go out of scope.
            return Err(Refusal::Closed);
        }

        let handle = spawn_blocking(move || {
            // Held until the work has finished, also while it unwinds.
            let _held = (in_flight, admission, concurrency);
            work()
        });
        match handle.await {
            Ok(value) => Ok(value),
            Err(_) => Err(Refusal::Failed),
        }
    }

    /// Closes the executor.
    ///
    /// Calls waiting for a permit and calls arriving later are refused with
    /// [`Refusal::Closed`]; work that already runs finishes and its call returns the
    /// work result normally. Closing an already closed executor does nothing.
    pub fn close(&self) {
        if self.inner.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        // Closing the semaphores wakes every waiter and refuses every later acquisition,
        // while permits already held by running work stay valid until the work ends.
        self.inner.concurrency.close();
        self.inner.admission.close();
    }

    /// Returns how many admitted calls are waiting or running.
    pub fn in_flight(&self) -> usize {
        self.inner.in_flight.load(Ordering::Acquire)
    }

    /// Takes one admission permit without waiting.
    fn acquire_admission(&self) -> Result<OwnedSemaphorePermit, Refusal> {
        if self.is_closed() {
            return Err(Refusal::Closed);
        }
        match self.inner.admission.clone().try_acquire_owned() {
            Ok(permit) => Ok(permit),
            Err(_) if self.is_closed() => Err(Refusal::Closed),
            Err(_) => Err(Refusal::AdmissionFull),
        }
    }

    /// Waits for one concurrency permit, refusing as soon as the executor closes.
    ///
    /// [`BoundedExecutor::close`] closes the semaphore, which resolves this wait with
    /// [`Refusal::Closed`] instead of leaving the caller queued behind the running work.
    async fn acquire_concurrency(&self) -> Result<OwnedSemaphorePermit, Refusal> {
        match self.inner.concurrency.clone().acquire_owned().await {
            Ok(permit) => {
                if self.is_closed() {
                    // The permit is released when this local goes out of scope.
                    Err(Refusal::Closed)
                } else {
                    Ok(permit)
                }
            }
            // The semaphore is closed, so the executor is closed.
            Err(_) => Err(Refusal::Closed),
        }
    }

    /// Returns whether [`BoundedExecutor::close`] has been called.
    fn is_closed(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }
}
