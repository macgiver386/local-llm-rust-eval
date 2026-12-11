use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolError {
    Closed,
    InvalidUnits,
    Busy,
    TaskPanicked,
}

struct Inner {
    capacity: u32,
    sem: Arc<Semaphore>,
    closed: AtomicBool,
}

#[derive(Clone)]
pub struct LeasePool {
    inner: Arc<Inner>,
}

impl LeasePool {
    pub fn new(capacity: NonZeroU32) -> Self {
        let cap = capacity.get();
        Self {
            inner: Arc::new(Inner {
                capacity: cap,
                sem: Arc::new(Semaphore::new(cap as usize)),
                closed: AtomicBool::new(false),
            }),
        }
    }

    pub fn capacity(&self) -> u32 {
        self.inner.capacity
    }

    pub fn in_use(&self) -> u32 {
        let avail = u32::try_from(self.inner.sem.available_permits()).unwrap_or(self.inner.capacity);
        self.inner.capacity.saturating_sub(avail)
    }

    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
    }

    pub async fn run_with_lease<T, F>(&self, units: u32, work: F) -> Result<T, PoolError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(PoolError::Closed);
        }
        if units == 0 || units > self.inner.capacity {
            return Err(PoolError::InvalidUnits);
        }

        let permit = Arc::clone(&self.inner.sem)
            .try_acquire_many_owned(units)
            .map_err(|_| PoolError::Busy)?;

        // Move the owned permit into the blocking task so cancellation of the
        // awaiting caller keeps the units held until `work` finishes or panics.
        let handle = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            work()
        });

        handle.await.map_err(|_| PoolError::TaskPanicked)
    }
}
