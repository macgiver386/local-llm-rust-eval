use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    AdmissionFull,
    Closed,
    Failed,
}

pub struct BoundedExecutor {
    admission: Semaphore,
    concurrency: Semaphore,
    closed: AtomicBool,
    admission_count: usize,
}

impl BoundedExecutor {
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        let admission_count = admission.get() as usize;
        Self {
            admission: Semaphore::new(admission_count),
            concurrency: Semaphore::new(concurrency.get() as usize),
            closed: AtomicBool::new(false),
            admission_count,
        }
    }

    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        // 1. Check if the executor is closed before attempting admission.
        if self.closed.load(Ordering::Acquire) {
            return Err(Refusal::Closed);
        }

        // Non-waiting admission: take one admission permit immediately.
        let admission_permit = match self.admission.try_acquire() {
            Ok(permit) => permit,
            Err(_) => return Err(Refusal::AdmissionFull),
        };

        // Double-check close after acquiring admission permit.
        if self.closed.load(Ordering::Acquire) {
            drop(admission_permit);
            return Err(Refusal::Closed);
        }

        // 2. Wait for a concurrency permit.
        let concurrency_permit = match self.concurrency.acquire().await {
            Ok(permit) => permit,
            Err(_) => {
                // Task was cancelled (future dropped) while waiting.
                drop(admission_permit);
                return Err(Refusal::Closed);
            }
        };

        // Double-check close after acquiring concurrency permit.
        if self.closed.load(Ordering::Acquire) {
            drop(concurrency_permit);
            drop(admission_permit);
            return Err(Refusal::Closed);
        }

        // 3. Spawn work on tokio's blocking pool.
        let handle = tokio::task::spawn_blocking(work);

        // Await the work result.
        let result = match handle.await {
            Ok(value) => Ok(value),
            Err(_) => Err(Refusal::Failed),
        };

        // Both permits are released after the work has finished (every path).
        drop(concurrency_permit);
        drop(admission_permit);

        result
    }

    /// Close the executor. Subsequent `run` calls return `Err(Closed)`.
    /// Calls already admitted and waiting/running complete normally.
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    /// Number of admitted calls currently holding an admission permit
    /// (waiting for concurrency or running work).
    pub fn in_flight(&self) -> usize {
        self.admission_count - self.admission.available_permits()
    }
}
