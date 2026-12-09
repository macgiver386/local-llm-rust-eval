use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    AdmissionFull,
    Closed,
    Failed,
}

struct AdmissionPermit {
    permit: Option<OwnedSemaphorePermit>,
    in_flight: Arc<AtomicUsize>,
}

impl Drop for AdmissionPermit {
    fn drop(&mut self) {
        if let Some(permit) = self.permit.take() {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            drop(permit);
        }
    }
}

pub struct BoundedExecutor {
    admission: Arc<Semaphore>,
    concurrency: Arc<Semaphore>,
    in_flight: Arc<AtomicUsize>,
}

impl BoundedExecutor {
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        Self {
            admission: Arc::new(Semaphore::new(admission.get() as usize)),
            concurrency: Arc::new(Semaphore::new(concurrency.get() as usize)),
            in_flight: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let admission_arc = Arc::clone(&self.admission);
        let admission_permit = match admission_arc.try_acquire_owned() {
            Ok(permit) => permit,
            Err(TryAcquireError::Closed) => return Err(Refusal::Closed),
            Err(_) => return Err(Refusal::AdmissionFull),
        };

        self.in_flight.fetch_add(1, Ordering::SeqCst);
        let mut admission = AdmissionPermit {
            permit: Some(admission_permit),
            in_flight: Arc::clone(&self.in_flight),
        };

        let concurrency_arc = Arc::clone(&self.concurrency);
        let concurrency_permit = match concurrency_arc.acquire_owned().await {
            Ok(permit) => permit,
            Err(_) => {
                drop(admission);
                return Err(Refusal::Closed);
            }
        };

        let handle = tokio::task::spawn_blocking(move || work());

        match handle.await {
            Ok(result) => {
                drop(concurrency_permit);
                drop(admission);
                Ok(result)
            }
            Err(_) => {
                drop(concurrency_permit);
                drop(admission);
                Err(Refusal::Failed)
            }
        }
    }

    pub fn close(&self) {
        let admission = Arc::clone(&self.admission);
        admission.close();
        let concurrency = Arc::clone(&self.concurrency);
        concurrency.close();
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }
}
