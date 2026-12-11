#!/usr/bin/env python3
"""Stage 3 Curriculum: Tokio Async Concurrency, Graceful Shutdown & Cancellation Safety (6 tasks).
Validates every reference solution with cargo build + clippy -D clippy::all + cargo test + 0 panic paths,
then writes data/curriculum_stage3.jsonl.
"""
from __future__ import annotations

import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "holdout_eval"))
import run_holdout  # noqa: E402

TOKIO_DEP = 'tokio = { version = "=1.53.1", default-features = false, features = ["rt-multi-thread", "macros", "sync", "time"] }\n'
TOKIO_NOTE = "std and the tokio crate (1.53, features rt-multi-thread, macros, sync, time) only"

STAGE_TASKS = [
    {
        "task_id": "c3_01",
        "spec": r"""Implement a cancellation-safe Tokio bounded blocking gate (`BlockingGate`) using an owned semaphore permit.

pub enum GateError { Closed, Full, Panicked }
pub struct BlockingGate { ... }

impl BlockingGate {
    pub fn new(max_concurrent: std::num::NonZeroUsize) -> Self;
    pub fn in_flight(&self) -> usize;
    pub fn close(&self);
    pub async fn execute<T, F>(&self, f: F) -> Result<T, GateError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static;
}

`GateError` derives `Debug, Clone, Copy, PartialEq, Eq`. `BlockingGate` derives `Clone` (cheap shared handle).

Rules:
1. If closed -> `Err(GateError::Closed)` immediately.
2. Non-waiting admission: try acquiring 1 permit immediately; if none available -> `Err(GateError::Full)`.
3. Run `f` on `tokio::task::spawn_blocking`. Move the owned permit into the blocking closure so that if the caller's future is dropped while `f` is still running, the permit stays held (`in_flight()` still counts it and admission stays full) until `f` returns or panics.
4. Panic in `f` -> release permit and return `Err(GateError::Panicked)`.
5. `close()` is idempotent; in-flight work finishes and releases permits.""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use std::sync::{Arc, Barrier};
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_keeps_permit_until_blocking_finishes() {
    let gate = BlockingGate::new(NonZeroUsize::new(1).unwrap());
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let g2 = gate.clone();
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);

    let caller = tokio::spawn(async move {
        let _ = g2.execute(move || { e2.wait(); r2.wait(); 7 }).await;
    });

    tokio::task::spawn_blocking(move || entered.wait()).await.unwrap();
    caller.abort();
    let _ = caller.await;
    tokio::time::sleep(Duration::from_millis(25)).await;

    assert_eq!(gate.in_flight(), 1);
    assert_eq!(gate.execute(|| 1).await, Err(GateError::Full));

    tokio::task::spawn_blocking(move || release.wait()).await.unwrap();
    for _ in 0..20 {
        if gate.in_flight() == 0 { break; }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(gate.in_flight(), 0);
    assert_eq!(gate.execute(|| 9).await, Ok(9));
    gate.close();
    assert_eq!(gate.execute(|| 1).await, Err(GateError::Closed));
}
""",
        "ref": r"""use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateError {
    Closed,
    Full,
    Panicked,
}

struct Inner {
    cap: usize,
    sem: Arc<Semaphore>,
    closed: AtomicBool,
}

#[derive(Clone)]
pub struct BlockingGate {
    inner: Arc<Inner>,
}

impl BlockingGate {
    pub fn new(max_concurrent: NonZeroUsize) -> Self {
        let cap = max_concurrent.get();
        Self {
            inner: Arc::new(Inner {
                cap,
                sem: Arc::new(Semaphore::new(cap)),
                closed: AtomicBool::new(false),
            }),
        }
    }

    pub fn in_flight(&self) -> usize {
        self.inner.cap.saturating_sub(self.inner.sem.available_permits())
    }

    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
    }

    pub async fn execute<T, F>(&self, f: F) -> Result<T, GateError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(GateError::Closed);
        }
        let permit = Arc::clone(&self.inner.sem)
            .try_acquire_owned()
            .map_err(|_| GateError::Full)?;

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            f()
        })
        .await
        .map_err(|_| GateError::Panicked)
    }
}
""",
    },
    {
        "task_id": "c3_02",
        "spec": r"""Implement a cancellation-safe Tokio weighted memory-budget executor (`BudgetExecutor`).

pub enum BudgetError { Closed, InvalidCost, Exhausted, Panicked }
pub struct BudgetExecutor { ... }

impl BudgetExecutor {
    pub fn new(total_budget: std::num::NonZeroU32) -> Self;
    pub fn available(&self) -> u32;
    pub fn close(&self);
    pub async fn run<T, F>(&self, cost: u32, f: F) -> Result<T, BudgetError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static;
}

`BudgetError` derives `Debug, Clone, Copy, PartialEq, Eq`. `BudgetExecutor` derives `Clone`.

Rules:
1. Check `Closed` first -> `Err(BudgetError::Closed)`.
2. Check `cost == 0 || cost > total_budget` -> `Err(BudgetError::InvalidCost)`.
3. Try non-waiting weighted permit acquisition (`try_acquire_many_owned(cost)`); if insufficient -> `Err(BudgetError::Exhausted)`.
4. Move the owned permit into `tokio::task::spawn_blocking` so caller cancellation keeps the budget reserved until `f` finishes or panics.
5. Panic in `f` -> release budget and return `Err(BudgetError::Panicked)`.""",
        "tests": r"""use super::*;
use std::num::NonZeroU32;
use std::sync::{Arc, Barrier};
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn budget_and_cancellation() {
    let ex = BudgetExecutor::new(NonZeroU32::new(10).unwrap());
    assert_eq!(ex.available(), 10);
    assert_eq!(ex.run(0, || 1).await, Err(BudgetError::InvalidCost));
    assert_eq!(ex.run(11, || 1).await, Err(BudgetError::InvalidCost));

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let ex2 = ex.clone();
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);

    let caller = tokio::spawn(async move {
        let _ = ex2.run(7, move || { e2.wait(); r2.wait(); 1 }).await;
    });
    tokio::task::spawn_blocking(move || entered.wait()).await.unwrap();
    caller.abort();
    let _ = caller.await;
    tokio::time::sleep(Duration::from_millis(25)).await;

    assert_eq!(ex.available(), 3);
    assert_eq!(ex.run(4, || 1).await, Err(BudgetError::Exhausted));
    assert_eq!(ex.run(3, || 5).await, Ok(5));

    tokio::task::spawn_blocking(move || release.wait()).await.unwrap();
    for _ in 0..20 {
        if ex.available() == 10 { break; }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(ex.available(), 10);
}
""",
        "ref": r"""use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    Closed,
    InvalidCost,
    Exhausted,
    Panicked,
}

struct Inner {
    total: u32,
    sem: Arc<Semaphore>,
    closed: AtomicBool,
}

#[derive(Clone)]
pub struct BudgetExecutor {
    inner: Arc<Inner>,
}

impl BudgetExecutor {
    pub fn new(total_budget: NonZeroU32) -> Self {
        let total = total_budget.get();
        Self {
            inner: Arc::new(Inner {
                total,
                sem: Arc::new(Semaphore::new(total as usize)),
                closed: AtomicBool::new(false),
            }),
        }
    }

    pub fn available(&self) -> u32 {
        u32::try_from(self.inner.sem.available_permits()).unwrap_or(self.inner.total)
    }

    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
    }

    pub async fn run<T, F>(&self, cost: u32, f: F) -> Result<T, BudgetError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(BudgetError::Closed);
        }
        if cost == 0 || cost > self.inner.total {
            return Err(BudgetError::InvalidCost);
        }
        let permit = Arc::clone(&self.inner.sem)
            .try_acquire_many_owned(cost)
            .map_err(|_| BudgetError::Exhausted)?;

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            f()
        })
        .await
        .map_err(|_| BudgetError::Panicked)
    }
}
""",
    },
    {
        "task_id": "c3_03",
        "spec": r"""Implement a Tokio bounded task tracker with non-waiting `try_spawn` and graceful drain (`close` + `wait_idle`).

pub enum TrackerError { Closed, Full }
pub struct TaskTracker { ... }

impl TaskTracker {
    pub fn new(max_tasks: std::num::NonZeroUsize) -> Self;
    pub fn active(&self) -> usize;
    pub fn try_spawn<F>(&self, fut: F) -> Result<(), TrackerError>
    where
        F: std::future::Future<Output = ()> + Send + 'static;
    pub fn close(&self);
    pub async fn wait_idle(&self);
}

`TrackerError` derives `Debug, Clone, Copy, PartialEq, Eq`. `TaskTracker` derives `Clone`.

Rules:
1. `try_spawn`: if closed -> `Err(TrackerError::Closed)`. If `active() == max_tasks` -> `Err(TrackerError::Full)`. Otherwise acquire a permit immediately, spawn the future on Tokio, and hold the permit inside the spawned task until it completes (or panics), waking `wait_idle` when active reaches 0.
2. `close()` prevents new spawns (idempotent).
3. `wait_idle()` returns immediately if `active() == 0`; otherwise asynchronously waits until `active() == 0` (must not busy-spin; use `tokio::sync::Notify` and never hold a lock across `.await`).""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use tokio::sync::oneshot;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn spawn_limit_and_drain() {
    let tr = TaskTracker::new(NonZeroUsize::new(1).unwrap());
    let (tx, rx) = oneshot::channel::<()>();
    assert_eq!(tr.try_spawn(async move { let _ = rx.await; }), Ok(()));
    assert_eq!(tr.active(), 1);
    assert_eq!(tr.try_spawn(async {}), Err(TrackerError::Full));
    tr.close();
    assert_eq!(tr.try_spawn(async {}), Err(TrackerError::Closed));

    let tr2 = tr.clone();
    let waiter = tokio::spawn(async move { tr2.wait_idle().await });
    let _ = tx.send(());
    waiter.await.unwrap();
    assert_eq!(tr.active(), 0);
}
""",
        "ref": r"""use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerError {
    Closed,
    Full,
}

struct Inner {
    sem: Arc<Semaphore>,
    active: AtomicUsize,
    closed: AtomicBool,
    idle: Notify,
}

struct ActiveGuard {
    inner: Arc<Inner>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        if self.inner.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.inner.idle.notify_waiters();
        }
    }
}

#[derive(Clone)]
pub struct TaskTracker {
    inner: Arc<Inner>,
}

impl TaskTracker {
    pub fn new(max_tasks: NonZeroUsize) -> Self {
        Self {
            inner: Arc::new(Inner {
                sem: Arc::new(Semaphore::new(max_tasks.get())),
                active: AtomicUsize::new(0),
                closed: AtomicBool::new(false),
                idle: Notify::new(),
            }),
        }
    }

    pub fn active(&self) -> usize {
        self.inner.active.load(Ordering::Acquire)
    }

    pub fn try_spawn<F>(&self, fut: F) -> Result<(), TrackerError>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(TrackerError::Closed);
        }
        let permit = Arc::clone(&self.inner.sem)
            .try_acquire_owned()
            .map_err(|_| TrackerError::Full)?;
        self.inner.active.fetch_add(1, Ordering::AcqRel);
        let guard = ActiveGuard {
            inner: Arc::clone(&self.inner),
            _permit: permit,
        };
        tokio::spawn(async move {
            let _guard = guard;
            fut.await;
        });
        Ok(())
    }

    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
    }

    pub async fn wait_idle(&self) {
        loop {
            let notified = self.inner.idle.notified();
            if self.inner.active.load(Ordering::Acquire) == 0 {
                return;
            }
            notified.await;
        }
    }
}
""",
    },
    {
        "task_id": "c3_04",
        "spec": r"""Implement a cancellation-safe Tokio per-key AND global concurrency limiter (`KeyedBlockingPool`).

pub enum KeyPoolError { Closed, GlobalBusy, KeyBusy, Panicked }
pub struct KeyedBlockingPool { ... }

impl KeyedBlockingPool {
    pub fn new(max_total: std::num::NonZeroUsize, max_per_key: std::num::NonZeroUsize) -> Self;
    pub fn total_in_flight(&self) -> usize;
    pub fn key_in_flight(&self, key: &str) -> usize;
    pub fn close(&self);
    pub async fn run<T, F>(&self, key: &str, f: F) -> Result<T, KeyPoolError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static;
}

`KeyPoolError` derives `Debug, Clone, Copy, PartialEq, Eq`. `KeyedBlockingPool` derives `Clone`.

Rules:
1. Check `Closed` first -> `Err(KeyPoolError::Closed)`.
2. Non-waiting admission under a short synchronous lock (NEVER held across `.await`):
   - If `total_in_flight >= max_total` -> `Err(KeyPoolError::GlobalBusy)`.
   - If `key_in_flight(key) >= max_per_key` -> `Err(KeyPoolError::KeyBusy)`.
   - Otherwise increment both total and key counters and create an RAII guard moved into `tokio::task::spawn_blocking`.
3. Cancellation safety: if the caller's future is dropped while `f` is running on the blocking thread, the RAII guard MUST keep both total and per-key counts held until `f` finishes or panics (and clean up the key entry from the map when its count returns to 0 so memory stays bounded).
4. Panic in `f` -> guard still drops cleanly and returns `Err(KeyPoolError::Panicked)`.""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use std::sync::{Arc, Barrier};
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn keyed_limits_and_cancellation() {
    let pool = KeyedBlockingPool::new(NonZeroUsize::new(2).unwrap(), NonZeroUsize::new(1).unwrap());
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let p2 = pool.clone();
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);

    let caller = tokio::spawn(async move {
        let _ = p2.run("k1", move || { e2.wait(); r2.wait(); 10 }).await;
    });
    tokio::task::spawn_blocking(move || entered.wait()).await.unwrap();
    caller.abort();
    let _ = caller.await;
    tokio::time::sleep(Duration::from_millis(25)).await;

    assert_eq!(pool.total_in_flight(), 1);
    assert_eq!(pool.key_in_flight("k1"), 1);
    assert_eq!(pool.run("k1", || 1).await, Err(KeyPoolError::KeyBusy));
    assert_eq!(pool.run("k2", || 2).await, Ok(2));

    tokio::task::spawn_blocking(move || release.wait()).await.unwrap();
    for _ in 0..20 {
        if pool.total_in_flight() == 0 { break; }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(pool.total_in_flight(), 0);
    assert_eq!(pool.key_in_flight("k1"), 0);
}
""",
        "ref": r"""use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyPoolError {
    Closed,
    GlobalBusy,
    KeyBusy,
    Panicked,
}

struct State {
    closed: bool,
    total: usize,
    per_key: BTreeMap<String, usize>,
}

struct Inner {
    max_total: usize,
    max_per_key: usize,
    state: Mutex<State>,
}

struct LeaseGuard {
    inner: Arc<Inner>,
    key: String,
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        g.total = g.total.saturating_sub(1);
        let remove = if let Some(cnt) = g.per_key.get_mut(&self.key) {
            *cnt = cnt.saturating_sub(1);
            *cnt == 0
        } else {
            false
        };
        if remove {
            g.per_key.remove(&self.key);
        }
    }
}

#[derive(Clone)]
pub struct KeyedBlockingPool {
    inner: Arc<Inner>,
}

impl KeyedBlockingPool {
    pub fn new(max_total: NonZeroUsize, max_per_key: NonZeroUsize) -> Self {
        Self {
            inner: Arc::new(Inner {
                max_total: max_total.get(),
                max_per_key: max_per_key.get(),
                state: Mutex::new(State {
                    closed: false,
                    total: 0,
                    per_key: BTreeMap::new(),
                }),
            }),
        }
    }

    pub fn total_in_flight(&self) -> usize {
        let g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        g.total
    }

    pub fn key_in_flight(&self, key: &str) -> usize {
        let g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        g.per_key.get(key).copied().unwrap_or(0)
    }

    pub fn close(&self) {
        let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
    }

    pub async fn run<T, F>(&self, key: &str, f: F) -> Result<T, KeyPoolError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let guard = {
            let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            if g.closed {
                return Err(KeyPoolError::Closed);
            }
            if g.total >= self.inner.max_total {
                return Err(KeyPoolError::GlobalBusy);
            }
            let cur_key = g.per_key.get(key).copied().unwrap_or(0);
            if cur_key >= self.inner.max_per_key {
                return Err(KeyPoolError::KeyBusy);
            }
            g.total += 1;
            g.per_key.insert(key.to_string(), cur_key + 1);
            LeaseGuard {
                inner: Arc::clone(&self.inner),
                key: key.to_string(),
            }
        };

        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            f()
        })
        .await
        .map_err(|_| KeyPoolError::Panicked)
    }
}
""",
    },
    {
        "task_id": "c3_05",
        "spec": r"""Implement a Tokio async circuit breaker (`CircuitBreaker`) with explicit `Instant` clock support and single-probe HalfOpen state.

pub enum BreakerState { Closed, Open, HalfOpen }
pub enum CallError<E> { Open, Inner(E) }
pub struct CircuitBreaker { ... }

impl CircuitBreaker {
    pub fn new(failure_threshold: std::num::NonZeroU32, open_duration: std::time::Duration) -> Self;
    pub fn state(&self, now: std::time::Instant) -> BreakerState;
    pub async fn call<T, E, Fut, F>(&self, now: std::time::Instant, op: F) -> Result<T, CallError<E>>
    where
        F: FnOnce() -> Fut,
        Fut: std::future::Future<Output = Result<T, E>>;
}

`BreakerState` derives `Debug, Clone, Copy, PartialEq, Eq`. `CallError<E>` derives `Debug, PartialEq, Eq`. `CircuitBreaker` derives `Clone`.

Rules:
1. Never hold a mutex across `.await`.
2. In `Closed`: allow calls. On `Ok`, reset consecutive failures to 0. On `Err`, increment consecutive failures; if `>= failure_threshold`, transition to `Open { opened_at: now }`.
3. In `Open`: if `now.saturating_duration_since(opened_at) < open_duration`, reject immediately with `Err(CallError::Open)`. Once elapsed `>= open_duration`, transition to `HalfOpen` and admit AT MOST ONE probe call at a time (concurrent callers while probe is in flight get `Err(CallError::Open)`).
4. In `HalfOpen` probe:
   - If probe returns `Ok` -> transition to `Closed` (failures = 0).
   - If probe returns `Err` -> transition back to `Open { opened_at: now }`.
   - Cancellation safety: if the probe future is dropped before completing, release the `probe_in_flight` flag via an RAII guard (staying in `Open`/`HalfOpen` so a future caller can probe again, never deadlocking the breaker!).""",
        "tests": r"""use super::*;
use std::num::NonZeroU32;
use std::time::{Duration, Instant};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn breaker_transitions_and_cancel_probe() {
    let cb = CircuitBreaker::new(NonZeroU32::new(2).unwrap(), Duration::from_secs(5));
    let t0 = Instant::now();
    assert_eq!(cb.state(t0), BreakerState::Closed);

    assert_eq!(cb.call(t0, || async { Err::<(), u32>(1) }).await, Err(CallError::Inner(1)));
    assert_eq!(cb.state(t0), BreakerState::Closed);
    assert_eq!(cb.call(t0, || async { Err::<(), u32>(2) }).await, Err(CallError::Inner(2)));
    assert_eq!(cb.state(t0), BreakerState::Open);
    assert_eq!(cb.call(t0 + Duration::from_secs(1), || async { Ok::<u32, u32>(1) }).await, Err(CallError::Open));

    let t1 = t0 + Duration::from_secs(5);
    assert_eq!(cb.state(t1), BreakerState::HalfOpen);
    assert_eq!(cb.call(t1, || async { Ok::<u32, u32>(42) }).await, Ok(42));
    assert_eq!(cb.state(t1), BreakerState::Closed);
}
""",
        "ref": r"""use std::future::Future;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CallError<E> {
    Open,
    Inner(E),
}

enum InternalState {
    Closed { failures: u32 },
    Open { opened_at: Instant },
    HalfOpen { probe_in_flight: bool, opened_at: Instant },
}

struct Inner {
    threshold: u32,
    open_duration: Duration,
    state: Mutex<InternalState>,
}

struct ProbeGuard {
    inner: Arc<Inner>,
    active: bool,
}

impl Drop for ProbeGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if let InternalState::HalfOpen { probe_in_flight, .. } = &mut *g {
            *probe_in_flight = false;
        }
    }
}

#[derive(Clone)]
pub struct CircuitBreaker {
    inner: Arc<Inner>,
}

impl CircuitBreaker {
    pub fn new(failure_threshold: NonZeroU32, open_duration: Duration) -> Self {
        Self {
            inner: Arc::new(Inner {
                threshold: failure_threshold.get(),
                open_duration,
                state: Mutex::new(InternalState::Closed { failures: 0 }),
            }),
        }
    }

    pub fn state(&self, now: Instant) -> BreakerState {
        let g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        match *g {
            InternalState::Closed { .. } => BreakerState::Closed,
            InternalState::Open { opened_at } => {
                if now.saturating_duration_since(opened_at) >= self.inner.open_duration {
                    BreakerState::HalfOpen
                } else {
                    BreakerState::Open
                }
            }
            InternalState::HalfOpen { .. } => BreakerState::HalfOpen,
        }
    }

    pub async fn call<T, E, Fut, F>(&self, now: Instant, op: F) -> Result<T, CallError<E>>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        let is_probe = {
            let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            match *g {
                InternalState::Closed { .. } => false,
                InternalState::Open { opened_at } => {
                    if now.saturating_duration_since(opened_at) >= self.inner.open_duration {
                        *g = InternalState::HalfOpen {
                            probe_in_flight: true,
                            opened_at,
                        };
                        true
                    } else {
                        return Err(CallError::Open);
                    }
                }
                InternalState::HalfOpen {
                    probe_in_flight,
                    opened_at,
                } => {
                    if probe_in_flight {
                        return Err(CallError::Open);
                    }
                    *g = InternalState::HalfOpen {
                        probe_in_flight: true,
                        opened_at,
                    };
                    true
                }
            }
        };

        let mut guard = ProbeGuard {
            inner: Arc::clone(&self.inner),
            active: is_probe,
        };

        let res = op().await;
        guard.active = false;

        let mut g = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        match res {
            Ok(v) => {
                *g = InternalState::Closed { failures: 0 };
                Ok(v)
            }
            Err(e) => {
                if is_probe {
                    *g = InternalState::Open { opened_at: now };
                } else if let InternalState::Closed { failures } = &mut *g {
                    *failures = failures.saturating_add(1);
                    if *failures >= self.inner.threshold {
                        *g = InternalState::Open { opened_at: now };
                    }
                }
                Err(CallError::Inner(e))
            }
        }
    }
}
""",
    },
    {
        "task_id": "c3_06",
        "spec": r"""Implement a cancellation-safe Tokio timeout-bounded blocking runner (`TimedBlockingRunner`).

pub enum RunError { Closed, Busy, TimedOut, Panicked }
pub struct TimedBlockingRunner { ... }

impl TimedBlockingRunner {
    pub fn new(max_workers: std::num::NonZeroUsize) -> Self;
    pub fn in_use(&self) -> usize;
    pub fn close(&self);
    pub async fn run_timeout<T, F>(
        &self,
        timeout: std::time::Duration,
        work: F,
    ) -> Result<T, RunError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static;
}

`RunError` derives `Debug, Clone, Copy, PartialEq, Eq`. `TimedBlockingRunner` derives `Clone`.

Rules:
1. Check `Closed` first -> `Err(RunError::Closed)`.
2. Non-waiting admission (`try_acquire_owned`); if full -> `Err(RunError::Busy)`.
3. Spawn `work` on `tokio::task::spawn_blocking` with the owned permit moved inside the blocking closure.
4. Await with `tokio::time::timeout(timeout, handle)`:
   - On timeout -> return `Err(RunError::TimedOut)`, while the permit MUST STAY HELD (`in_use()` still includes it) until the still-running blocking thread actually finishes!
   - On panic -> `Err(RunError::Panicked)` (permit released).
   - On completion -> `Ok(val)` (permit released).""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use std::sync::{Arc, Barrier};
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn timeout_keeps_permit_until_blocking_finishes() {
    let runner = TimedBlockingRunner::new(NonZeroUsize::new(1).unwrap());
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);

    let r_clone = runner.clone();
    let fut = tokio::spawn(async move {
        r_clone
            .run_timeout(Duration::from_millis(40), move || {
                e2.wait();
                r2.wait();
                42
            })
            .await
    });

    tokio::task::spawn_blocking(move || entered.wait()).await.unwrap();
    assert_eq!(fut.await.unwrap(), Err(RunError::TimedOut));
    // Blocking thread is still waiting on `release`, so slot MUST still be in use!
    assert_eq!(runner.in_use(), 1);
    assert_eq!(runner.run_timeout(Duration::from_millis(50), || 1).await, Err(RunError::Busy));

    tokio::task::spawn_blocking(move || release.wait()).await.unwrap();
    for _ in 0..20 {
        if runner.in_use() == 0 { break; }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(runner.in_use(), 0);
    assert_eq!(runner.run_timeout(Duration::from_secs(1), || 99).await, Ok(99));
}
""",
        "ref": r"""use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunError {
    Closed,
    Busy,
    TimedOut,
    Panicked,
}

struct Inner {
    cap: usize,
    sem: Arc<Semaphore>,
    closed: AtomicBool,
}

#[derive(Clone)]
pub struct TimedBlockingRunner {
    inner: Arc<Inner>,
}

impl TimedBlockingRunner {
    pub fn new(max_workers: NonZeroUsize) -> Self {
        let cap = max_workers.get();
        Self {
            inner: Arc::new(Inner {
                cap,
                sem: Arc::new(Semaphore::new(cap)),
                closed: AtomicBool::new(false),
            }),
        }
    }

    pub fn in_use(&self) -> usize {
        self.inner.cap.saturating_sub(self.inner.sem.available_permits())
    }

    pub fn close(&self) {
        self.inner.closed.store(true, Ordering::Release);
    }

    pub async fn run_timeout<T, F>(&self, timeout: Duration, work: F) -> Result<T, RunError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        if self.inner.closed.load(Ordering::Acquire) {
            return Err(RunError::Closed);
        }
        let permit = Arc::clone(&self.inner.sem)
            .try_acquire_owned()
            .map_err(|_| RunError::Busy)?;

        let handle = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            work()
        });

        match tokio::time::timeout(timeout, handle).await {
            Ok(Ok(val)) => Ok(val),
            Ok(Err(_)) => Err(RunError::Panicked),
            Err(_) => Err(RunError::TimedOut),
        }
    }
}
""",
    },
]


def main() -> None:
    out_jsonl = ROOT / "data" / "curriculum_stage3.jsonl"
    rows = []
    for t in STAGE_TASKS:
        tid = t["task_id"]
        tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"curr_{tid}_"))
        try:
            (tmp / "src").mkdir()
            (tmp / "Cargo.toml").write_text(run_holdout.CARGO + "\n[dependencies]\n" + TOKIO_DEP)
            (tmp / "src" / "lib.rs").write_text(t["ref"] + "\n#[cfg(test)]\nmod hidden_tests;\n")
            (tmp / "src" / "hidden_tests.rs").write_text(t["tests"])
            b = subprocess.run(["cargo", "build", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")], capture_output=True, text=True, env=run_holdout.ENV)
            assert b.returncode == 0, f"{tid} build failed:\n{b.stderr}"
            c = subprocess.run(
                ["cargo", "clippy", "--lib", "--message-format=short", "--manifest-path", str(tmp / "Cargo.toml"), "--", "-W", "clippy::unwrap_used", "-W", "clippy::expect_used", "-W", "clippy::panic", "-W", "clippy::indexing_slicing"],
                capture_output=True, text=True, env=run_holdout.ENV,
            )
            assert c.returncode == 0, f"{tid} clippy failed:\n{c.stderr}"
            panics = len(re.findall(r"warning: .*(used `unwrap|used `expect|`panic`|indexing may panic|slicing may panic)", c.stderr))
            assert panics == 0, f"{tid} has {panics} panic paths:\n{c.stderr}"
            tt = subprocess.run(["cargo", "test", "--lib", "-q", "--manifest-path", str(tmp / "Cargo.toml")], capture_output=True, text=True, env=run_holdout.ENV)
            assert tt.returncode == 0, f"{tid} tests failed:\n{tt.stdout}\n{tt.stderr}"
            print(f"  OK {tid} (0 panic paths, clippy clean, tests pass)")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        suffix = run_holdout.COMMON.replace("std only (no external crates)", TOKIO_NOTE)
        rows.append(
            {
                "task_id": tid,
                "system": run_holdout.SYSTEM,
                "prompt": t["spec"] + suffix,
                "hidden_tests": t["tests"],
                "cargo_deps": TOKIO_DEP,
            }
        )

    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"WROTE {len(rows)} tasks to {out_jsonl}")


if __name__ == "__main__":
    main()
