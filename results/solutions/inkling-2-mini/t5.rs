//! Bounded executor for expensive blocking work: Argon2-admission pattern.

use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::{Semaphore, watch};

/// Coarse refusal returned by [`BoundedExecutor::run`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// No admission permit was available without waiting.
    AdmissionFull,
    /// The executor is closed; the call was refused before running.
    Closed,
    /// The blocking task failed (panic or task error).
    Failed,
}

/// Keeps `in_flight` consistent with the admission permit's lifetime.
struct AdmissionGuard {
    counter: Arc<AtomicUsize>,
}

impl AdmissionGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self { counter }
    }
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Runs expensive blocking work with bounded admission and concurrency.
///
/// Admission is non-waiting: a call either takes an admission permit
/// immediately or is refused. An admitted call waits for a concurrency permit,
/// then hands the work to tokio's blocking pool. Both permits are held until
/// the work has finished and are released on every path (panic, future
/// dropped while waiting, or normal completion).
///
/// [`close`](Self::close) refuses every later call and waits-for-concurrency
/// calls; work already running completes and its call returns normally.
pub struct BoundedExecutor {
    admission: Arc<Semaphore>,
    concurrency: Arc<Semaphore>,
    closed: watch::Sender<bool>,
    admitted: Arc<AtomicUsize>,
}

impl BoundedExecutor {
    /// Creates an executor with `concurrency` simultaneous works and `admission`
    /// admitted-but-not-yet-running slots in total.
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        let (closed, _initial) = watch::channel(false);
        Self {
            admission: Arc::new(Semaphore::new(admission.get() as usize)),
            concurrency: Arc::new(Semaphore::new(concurrency.get() as usize)),
            closed,
            admitted: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Executes `work` on the blocking pool, returning the work result or a
    /// refusal. Never runs the work on an async worker thread.
    ///
    /// The future is `Send`. If it is dropped while waiting for a concurrency
    /// permit, the admission permit is released and no task is spawned; if it
    /// is dropped while awaiting the blocking task, the work continues and its
    /// permits are held until it finishes.
    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let mut closed_rx = self.closed.subscribe();

        // Admission: non-waiting.
        if *closed_rx.borrow() {
            return Err(Refusal::Closed);
        }

        let admission_permit = match self.admission.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(_) => {
                if *closed_rx.borrow() {
                    return Err(Refusal::Closed);
                }
                return Err(Refusal::AdmissionFull);
            }
        };

        let admission_guard = AdmissionGuard::new(self.admitted.clone());

        // Wait for a concurrency permit; close wins the race.
        let permit = tokio::select! {
            permit = self.concurrency.clone().acquire_owned() => permit,
            _ = closed_rx.changed() => return Err(Refusal::Closed),
        };

        let concurrency_permit = match permit {
            Ok(permit) => {
                if *closed_rx.borrow() {
                    return Err(Refusal::Closed);
                }
                permit
            }
            Err(_) => return Err(Refusal::Closed),
        };

        let handle = tokio::task::spawn_blocking(move || {
            let _admission_permit = admission_permit;
            let _admission_guard = admission_guard;
            let _concurrency_permit = concurrency_permit;

            work()
        });

        match handle.await {
            Ok(value) => Ok(value),
            Err(_) => Err(Refusal::Failed),
        }
    }

    /// Closes the executor. Waiting calls and later calls return
    /// [`Refusal::Closed`]; work already running completes normally. Idempotent.
    pub fn close(&self) {
        let _ = self.closed.send(true);
    }

    /// Number of admitted calls currently holding an admission permit,
    /// waiting or running.
    pub fn in_flight(&self) -> usize {
        self.admitted.load(Ordering::Acquire)
    }
}
