//! Bounded admission and concurrency control for expensive blocking work.
//!
//! [`BoundedExecutor`] implements the project's Argon2 admission pattern: an
//! expensive blocking operation must run on the runtime's blocking pool rather
//! than on an async worker thread, and a saturated executor must refuse new
//! work at once instead of letting waiters pile up without bound. Two
//! independent bounds are enforced:
//!
//! * **admission** — how many calls may be admitted at the same time. Taking an
//!   admission permit never waits, so refusal is immediate.
//! * **concurrency** — how many works may run at the same time. An admitted
//!   call waits here for a slot, and that wait is cancellable.

use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::{Semaphore, TryAcquireError};

/// Why a [`BoundedExecutor::run`] call was refused.
///
/// A refusal means no part of the work ran, and no admission slot is held by
/// the caller afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// No admission permit was free, so the admission gate was saturated and
    /// the call was refused without waiting.
    AdmissionFull,
    /// The executor was closed, either before the call started or while it
    /// waited for a concurrency slot.
    Closed,
    /// The work panicked. The panic is captured by the join handle and never
    /// unwinds into the caller.
    Failed,
}

/// Bounded executor for expensive blocking work.
///
/// Two independent bounds hold over the lifetime of a call:
///
/// * `admission` bounds how many admitted calls may exist at the same time. The
///   admission gate never waits, so a saturated executor refuses a new call at
///   once instead of queueing waiters that could grow without bound.
/// * `concurrency` bounds how many works may run at the same time. An admitted
///   call waits here for a slot, and that wait is cancellable.
///
/// [`BoundedExecutor::close`] closes both gates: later calls, and calls already
/// waiting for a concurrency slot, are refused with [`Refusal::Closed`], while
/// work already running completes and returns its result normally.
///
/// The executor is cheap to share: it holds only semaphores and atomic counters,
/// so a single instance can be wrapped in an [`Arc`] by the caller and handed to
/// many tasks.
pub struct BoundedExecutor {
    /// Bounds the number of admitted calls. Held as an [`Arc`] because owned
    /// permits, which outlive the call that takes them, can only be acquired
    /// from an `Arc<Semaphore>`.
    admission: Arc<Semaphore>,
    /// Bounds the number of concurrently running works. Held as an [`Arc`] for
    /// the same reason. Closing it wakes admitted calls that are waiting for a
    /// slot so they are refused instead of waiting for a slot that will never
    /// be granted.
    concurrency: Arc<Semaphore>,
    /// Admitted calls currently holding an admission permit, waiting or running.
    in_flight: AtomicUsize,
    /// Closed state. `Semaphore` exposes `close` but no way to query whether it
    /// is closed, and the closed state must be known before any permit is taken
    /// so that a closed executor is refused with [`Refusal::Closed`] rather than
    /// [`Refusal::AdmissionFull`].
    closed: AtomicBool,
}

impl BoundedExecutor {
    /// Creates an executor with the given bounds.
    ///
    /// `concurrency` is the maximum number of works that may run at the same
    /// time; `admission` is the maximum number of admitted calls. Both are at
    /// least one. The executor starts open.
    ///
    /// # Panics
    ///
    /// Does not panic: `NonZeroU32` rules out a zero bound, and the `u32` to
    /// `usize` widening is exact on every supported target.
    pub fn new(concurrency: NonZeroU32, admission: NonZeroU32) -> Self {
        Self {
            admission: Arc::new(Semaphore::new(admission.get() as usize)),
            concurrency: Arc::new(Semaphore::new(concurrency.get() as usize)),
            in_flight: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        }
    }

    /// Admits `work` and runs it on the runtime's blocking pool under both
    /// bounds.
    ///
    /// Refusals, in order:
    ///
    /// 1. The executor is closed: [`Refusal::Closed`].
    /// 2. No admission permit is free: [`Refusal::AdmissionFull`], returned
    ///    without waiting so that waiters cannot accumulate without bound.
    /// 3. The executor is closed while the call waits for a concurrency slot:
    ///    [`Refusal::Closed`].
    ///
    /// `work` runs on the runtime's blocking pool, never on an async worker
    /// thread, and both permits are held until the work has finished. A panic
    /// inside `work` is captured by the join handle and reported as
    /// [`Refusal::Failed`]; it never unwinds into the caller.
    ///
    /// Both permits and the in-flight count are released on every exit path,
    /// including cancellation of this future while it waits. Cancelling after
    /// the work has started cannot stop the blocking task; the slot is
    /// reclaimed immediately, so an orphaned work may briefly exceed the
    /// concurrency bound.
    ///
    /// # Panics
    ///
    /// Does not panic on any path, including when `work` panics.
    ///
    /// The returned future is [`Send`].
    pub async fn run<F, T>(&self, work: F) -> Result<T, Refusal>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        if self.closed.load(Ordering::Acquire) {
            return Err(Refusal::Closed);
        }

        // Admission is deliberately non-waiting: a saturated gate refuses at
        // once instead of letting waiters pile up without bound. The gate is
        // also closed by `BoundedExecutor::close`, so closing between the check
        // above and this call still surfaces as a closed refusal rather than
        // admitting new work.
        let _admission = match self.admission.clone().try_acquire_owned() {
            Ok(permit) => permit,
            Err(TryAcquireError::NoPermits) => return Err(Refusal::AdmissionFull),
            Err(TryAcquireError::Closed) => return Err(Refusal::Closed),
        };

        // Counted as in flight for as long as the admission permit is held. The
        // guard releases the count when this future finishes or is dropped.
        let _in_flight = InFlightGuard::admitted(&self.in_flight);

        // An admitted call now waits for a concurrency slot. `close` closes this
        // gate, so a wait interrupted by a close is refused with `Closed`
        // instead of waiting for a slot that will never be granted. The wait is
        // cancellable: dropping this future cancels the acquire and releases the
        // admission permit and the in-flight count.
        let _concurrency = match self.concurrency.clone().acquire_owned().await {
            Ok(permit) => permit,
            // The only failure of an untimed acquire is a closed gate.
            Err(_) => return Err(Refusal::Closed),
        };

        // The work runs on the blocking pool. A panicking work is reported
        // through the join handle, so the permits are released on that path as
        // well. `close` is not re-checked here: work that has started runs to
        // completion and reports its result normally.
        match tokio::task::spawn_blocking(work).await {
            Ok(value) => Ok(value),
            Err(_) => Err(Refusal::Failed),
        }
    }

    /// Closes the executor.
    ///
    /// Every later call, and every call already waiting for a concurrency slot,
    /// is refused with [`Refusal::Closed`]. Work already running completes and
    /// returns its result normally. Calling this more than once is harmless.
    ///
    /// # Panics
    ///
    /// Does not panic.
    pub fn close(&self) {
        // Recorded first so that a call passing the closed check above can never
        // take an admission permit from an executor that is being closed
        // concurrently.
        self.closed.store(true, Ordering::Release);
        // Closing both gates refuses later calls and wakes admitted calls that
        // are waiting for a concurrency slot. Both calls are idempotent.
        self.admission.close();
        self.concurrency.close();
    }

    /// Number of admitted calls currently holding an admission permit.
    ///
    /// Counts calls waiting for a concurrency slot as well as calls whose work
    /// is running.
    ///
    /// # Panics
    ///
    /// Does not panic.
    pub fn in_flight(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }
}

/// Releases the in-flight count on every exit path of an admitted call.
///
/// The decrement lives in [`Drop`] rather than at each `return` so that a
/// cancelled `run` future releases the count — and, with it, the admission
/// permit — too. The guard borrows the counter, which outlives every admitted
/// call because the executor owns it.
struct InFlightGuard<'a> {
    counter: &'a AtomicUsize,
}

impl<'a> InFlightGuard<'a> {
    /// Counts one more admitted call.
    fn admitted(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self { counter }
    }
}

impl<'a> Drop for InFlightGuard<'a> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}
