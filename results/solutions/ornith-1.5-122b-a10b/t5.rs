//! Bounded executor for expensive blocking work — the Argon2 admission pattern.
//!
//! A call is first admitted through a *non-waiting* gate (at most `admission`
//! calls may be in flight at once); an admitted call then waits for one of
//! `concurrency` slots and runs on Tokio's blocking pool. See [`BoundedExecutor`].

#![forbid(unsafe_code)]

use std::num::NonZeroU32;
use std::sync::Arc;

use tokio::sync::{AcquireError, Semaphore, TryAcquireError};

/// Why a call to [`BoundedExecutor::run`] was refused instead of executed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// No admission permit was free, so the call was refused without queuing.
    AdmissionFull,
    /// The executor was closed before the call finished admitting.
    Closed,
    /// The admitted work panicked on the blocking pool.
    Failed,
}

/// Admission-bound, concurrency-bound executor for blocking work.
pub struct BoundedExecutor {
    // Non-waiting admission gate: at most `admission_permits` calls hold a permit
    // while waiting for a concurrency slot or while running.
    admission: Arc<Semaphore>,
    // Concurrency limit: at most `concurrency` admitted calls run at the same time.
    concurrency: Arc<Semaphore>,
    // Frozen admission capacity; the single reference used by `in_flight`.
    admission_permits: usize,
}

impl BoundedExecutor {
    /// Create an executor allowing `concurrency` simultaneous blocking tasks and
    /// `admission` outstanding admitted (in-flight) calls.
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        let admission_permits = admission.get() as usize;
        Self {
            admission: Arc::new(Semaphore::new(admission_permits)),
            concurrency: Arc::new(Semaphore::new(concurrency.get() as usize)),
            admission_permits,
        }
    }

    /// Admit and run `work` on Tokio's blocking pool.
    ///
    /// Refuses with [`Refusal::AdmissionFull`] immediately when no admission
    /// permit is free (never queuing a waiter), with [`Refusal::Closed`] if the
    /// executor is or becomes closed during admission or while waiting for a
    /// concurrency slot, and with [`Refusal::Failed`] if `work` panics. Both
    /// permits are held for the entire run and released on every exit path,
    /// including panic and cancellation. The returned future is `Send`.
    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        // 1. Non-waiting admission: a closed or full gate refuses without queuing.
        // The permit is bound and kept alive so RAII releases it on every exit.
        let _admission_permit = match self.admission.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(TryAcquireError::NoPermits) => return Err(Refusal::AdmissionFull),
            Err(TryAcquireError::Closed) => return Err(Refusal::Closed),
        };

        // 2. Wait for a concurrency slot; a close during the wait fails the call.
        // The permit is bound and kept alive so RAII releases it on every exit.
        let _concurrency_permit = match self.concurrency.clone().acquire_owned().await {
            Ok(permit) => permit,
            Err(AcquireError { .. }) => return Err(Refusal::Closed),
        };

        // 3. Run on the blocking pool with both permits held. `work` is moved
        //    directly (it is already `FnOnce() -> T`); a panic inside `work` is
        //    captured by the JoinHandle instead of unwinding here.
        let handle = tokio::task::spawn_blocking(work);

        // 4. Await completion; both permits drop via RAII on every exit path.
        match handle.await {
            Ok(result) => Ok(result),
            Err(_) => Err(Refusal::Failed),
        }
    }

    /// Close the executor: every waiting or later call thereafter returns
    /// [`Refusal::Closed`], while work already running finishes and reports its
    /// result normally. Safe to call more than once and from any thread.
    pub fn close(&self) {
        self.admission.close();
        self.concurrency.close();
    }

    /// Number of admitted calls currently holding an admission permit (waiting
    /// for a concurrency slot or running).
    pub fn in_flight(&self) -> usize {
        self.admission_permits - self.admission.available_permits()
    }
}
