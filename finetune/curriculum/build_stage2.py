#!/usr/bin/env python3
"""Stage 2 Curriculum: Stateful Data Structures, Rate Limiting & Sync Concurrency (6 tasks).
Validates every reference solution with cargo build + clippy -D clippy::all + cargo test + 0 panic paths,
then writes data/curriculum_stage2.jsonl.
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

RAYON_DEP = 'rayon = "=1.12.0"\n'

STAGE_TASKS = [
    {
        "task_id": "c2_01",
        "cargo_deps": "",
        "dep_note": None,
        "spec": r"""Implement a bounded TTL + LRU cache (no I/O, time passed explicitly as `Instant`).

pub struct TtlCache<V> { ... }

impl<V> TtlCache<V> {
    pub fn new(capacity: std::num::NonZeroUsize, ttl: std::time::Duration) -> Self;
    pub fn insert(&mut self, key: String, value: V, now: std::time::Instant);
    pub fn get(&mut self, key: &str, now: std::time::Instant) -> Option<&V>;
    pub fn evict_expired(&mut self, now: std::time::Instant) -> usize;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}

Semantics:
- An entry inserted at `t` expires when `now.saturating_duration_since(inserted_at) >= ttl` (if `ttl == Duration::ZERO`, it is immediately expired on subsequent `get`/`evict_expired`).
- `get(key, now)`: if absent -> `None`. If expired -> remove it and return `None`. Otherwise update its `last_used = now` (for LRU) and return `Some(&V)`.
- `insert(key, value, now)`: first purge expired entries (or if key exists overwrite it with new `inserted_at = now`, `last_used = now`). If key is new and `len() == capacity`, evict the entry with the oldest `last_used` (tie-break deterministically by key). Never exceed `capacity`.
- `evict_expired(now)` removes all expired entries and returns the count removed.""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

#[test]
fn lru_and_ttl() {
    let mut c = TtlCache::new(NonZeroUsize::new(2).unwrap(), Duration::from_secs(10));
    let t0 = Instant::now();
    c.insert("a".into(), 1, t0);
    c.insert("b".into(), 2, t0 + Duration::from_secs(1));
    assert_eq!(c.get("a", t0 + Duration::from_secs(2)), Some(&1)); // a is now newer than b
    c.insert("c".into(), 3, t0 + Duration::from_secs(3)); // evicts b
    assert_eq!(c.get("b", t0 + Duration::from_secs(3)), None);
    assert_eq!(c.get("a", t0 + Duration::from_secs(3)), Some(&1));
    assert_eq!(c.evict_expired(t0 + Duration::from_secs(10)), 1); // a expired, c still valid
    assert_eq!(c.len(), 1);
    assert_eq!(c.get("c", t0 + Duration::from_secs(12)), Some(&3));
    assert_eq!(c.get("c", t0 + Duration::from_secs(13)), None);
    assert!(c.is_empty());
}
""",
        "ref": r"""use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

struct Entry<V> {
    value: V,
    inserted_at: Instant,
    last_used: Instant,
}

pub struct TtlCache<V> {
    capacity: usize,
    ttl: Duration,
    entries: BTreeMap<String, Entry<V>>,
}

impl<V> TtlCache<V> {
    pub fn new(capacity: NonZeroUsize, ttl: Duration) -> Self {
        Self {
            capacity: capacity.get(),
            ttl,
            entries: BTreeMap::new(),
        }
    }

    fn is_expired(&self, inserted_at: Instant, now: Instant) -> bool {
        now.saturating_duration_since(inserted_at) >= self.ttl
    }

    pub fn evict_expired(&mut self, now: Instant) -> usize {
        let ttl = self.ttl;
        let before = self.entries.len();
        self.entries
            .retain(|_, e| now.saturating_duration_since(e.inserted_at) < ttl);
        before.saturating_sub(self.entries.len())
    }

    pub fn insert(&mut self, key: String, value: V, now: Instant) {
        self.evict_expired(now);
        if !self.entries.contains_key(&key) && self.entries.len() >= self.capacity {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest {
                self.entries.remove(&k);
            }
        }
        self.entries.insert(
            key,
            Entry {
                value,
                inserted_at: now,
                last_used: now,
            },
        );
    }

    pub fn get(&mut self, key: &str, now: Instant) -> Option<&V> {
        let expired = self
            .entries
            .get(key)
            .is_some_and(|e| self.is_expired(e.inserted_at, now));
        if expired {
            self.entries.remove(key);
            return None;
        }
        let entry = self.entries.get_mut(key)?;
        entry.last_used = now;
        Some(&entry.value)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
""",
    },
    {
        "task_id": "c2_02",
        "cargo_deps": "",
        "dep_note": None,
        "spec": r"""Implement a bounded per-key sliding-window log rate limiter (no I/O, time passed in).

pub enum SlideDecision { Allow, Deny { retry_after: std::time::Duration } }
pub struct SlidingWindowLimiter { ... }

impl SlidingWindowLimiter {
    pub fn new(
        capacity: std::num::NonZeroUsize,
        max_per_window: std::num::NonZeroU32,
        window: std::time::Duration,
    ) -> Self;
    pub fn check(&mut self, key: &str, now: std::time::Instant) -> SlideDecision;
    pub fn tracked_keys(&self) -> usize;
}

`SlideDecision` must derive `Debug, Clone, Copy, PartialEq, Eq`.

Semantics:
- Each tracked key keeps a `VecDeque<Instant>` of timestamps of ALLOWED requests and a `last_seen: Instant`.
- On `check(key, now)`:
  - If `key` is untracked and `tracked_keys() == capacity`, evict the key with oldest `last_seen` first.
  - Prune from the front of `key`'s deque all timestamps `ts` where `now.saturating_duration_since(ts) >= window`.
  - Update `last_seen = now` (for both Allow and Deny).
  - If `deque.len() < max_per_window`: push `now` to back and return `Allow`.
  - Otherwise: let `oldest = deque.front()`; `retry_after = window.saturating_sub(now.saturating_duration_since(oldest))`. Return `Deny { retry_after }` without pushing `now`.
- `tracked_keys()` never exceeds `capacity`.""",
        "tests": r"""use super::*;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

#[test]
fn sliding_window_semantics() {
    let mut lim = SlidingWindowLimiter::new(
        NonZeroUsize::new(2).unwrap(),
        NonZeroU32::new(2).unwrap(),
        Duration::from_secs(10),
    );
    let t0 = Instant::now();
    assert_eq!(lim.check("a", t0), SlideDecision::Allow);
    assert_eq!(lim.check("a", t0 + Duration::from_secs(4)), SlideDecision::Allow);
    assert_eq!(
        lim.check("a", t0 + Duration::from_secs(6)),
        SlideDecision::Deny { retry_after: Duration::from_secs(4) }
    );
    // At t0+10s, t0 falls out, t0+4s remains -> Allow!
    assert_eq!(lim.check("a", t0 + Duration::from_secs(10)), SlideDecision::Allow);
    assert_eq!(
        lim.check("a", t0 + Duration::from_secs(10)),
        SlideDecision::Deny { retry_after: Duration::from_secs(4) }
    );
}
""",
        "ref": r"""use std::collections::{BTreeMap, VecDeque};
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlideDecision {
    Allow,
    Deny { retry_after: Duration },
}

struct KeyState {
    hits: VecDeque<Instant>,
    last_seen: Instant,
}

pub struct SlidingWindowLimiter {
    capacity: usize,
    max_per_window: usize,
    window: Duration,
    keys: BTreeMap<String, KeyState>,
}

impl SlidingWindowLimiter {
    pub fn new(capacity: NonZeroUsize, max_per_window: NonZeroU32, window: Duration) -> Self {
        Self {
            capacity: capacity.get(),
            max_per_window: max_per_window.get() as usize,
            window,
            keys: BTreeMap::new(),
        }
    }

    pub fn tracked_keys(&self) -> usize {
        self.keys.len()
    }

    pub fn check(&mut self, key: &str, now: Instant) -> SlideDecision {
        if !self.keys.contains_key(key) {
            if self.keys.len() >= self.capacity {
                let oldest = self
                    .keys
                    .iter()
                    .min_by_key(|(_, s)| s.last_seen)
                    .map(|(k, _)| k.clone());
                if let Some(k) = oldest {
                    self.keys.remove(&k);
                }
            }
            self.keys.insert(
                key.to_string(),
                KeyState {
                    hits: VecDeque::new(),
                    last_seen: now,
                },
            );
        }

        let Some(state) = self.keys.get_mut(key) else {
            return SlideDecision::Deny {
                retry_after: self.window,
            };
        };

        while let Some(&front) = state.hits.front() {
            if now.saturating_duration_since(front) >= self.window {
                state.hits.pop_front();
            } else {
                break;
            }
        }
        state.last_seen = now;

        if state.hits.len() < self.max_per_window {
            state.hits.push_back(now);
            SlideDecision::Allow
        } else {
            let retry_after = state
                .hits
                .front()
                .map_or(self.window, |&oldest| {
                    self.window.saturating_sub(now.saturating_duration_since(oldest))
                });
            SlideDecision::Deny { retry_after }
        }
    }
}
""",
    },
    {
        "task_id": "c2_03",
        "cargo_deps": "",
        "dep_note": None,
        "spec": r"""Implement a fixed-capacity generic ring buffer `RingBuf<T>` with zero `unsafe` and zero panic paths.

pub struct RingBuf<T> { ... }

impl<T> RingBuf<T> {
    pub fn new(capacity: std::num::NonZeroUsize) -> Self;
    pub fn capacity(&self) -> usize;
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
    pub fn is_full(&self) -> bool;
    pub fn push_checked(&mut self, value: T) -> Result<(), T>;
    pub fn push_overwrite(&mut self, value: T) -> Option<T>;
    pub fn pop(&mut self) -> Option<T>;
    pub fn peek(&self) -> Option<&T>;
    pub fn to_vec_cloned(&self) -> Vec<T> where T: Clone;
}

Semantics:
- `push_checked`: if full, return `Err(value)` without modifying buffer; else append and return `Ok(())`.
- `push_overwrite`: if full, evict oldest element and return `Some(evicted)` while pushing `value`; else push and return `None`.
- `pop`: remove and return oldest element (FIFO).
- `peek`: return reference to oldest element without removing.
- `to_vec_cloned`: return elements in FIFO order (oldest to newest).""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;

#[test]
fn ringbuf_operations() {
    let mut rb = RingBuf::new(NonZeroUsize::new(3).unwrap());
    assert!(rb.is_empty());
    assert_eq!(rb.capacity(), 3);
    assert_eq!(rb.push_checked(1), Ok(()));
    assert_eq!(rb.push_checked(2), Ok(()));
    assert_eq!(rb.push_checked(3), Ok(()));
    assert!(rb.is_full());
    assert_eq!(rb.push_checked(4), Err(4));
    assert_eq!(rb.push_overwrite(4), Some(1));
    assert_eq!(rb.to_vec_cloned(), vec![2, 3, 4]);
    assert_eq!(rb.peek(), Some(&2));
    assert_eq!(rb.pop(), Some(2));
    assert_eq!(rb.pop(), Some(3));
    assert_eq!(rb.pop(), Some(4));
    assert_eq!(rb.pop(), None);
}
""",
        "ref": r"""use std::collections::VecDeque;
use std::num::NonZeroUsize;

pub struct RingBuf<T> {
    cap: usize,
    buf: VecDeque<T>,
}

impl<T> RingBuf<T> {
    pub fn new(capacity: NonZeroUsize) -> Self {
        let cap = capacity.get();
        Self {
            cap,
            buf: VecDeque::with_capacity(cap),
        }
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn is_full(&self) -> bool {
        self.buf.len() == self.cap
    }

    pub fn push_checked(&mut self, value: T) -> Result<(), T> {
        if self.buf.len() >= self.cap {
            return Err(value);
        }
        self.buf.push_back(value);
        Ok(())
    }

    pub fn push_overwrite(&mut self, value: T) -> Option<T> {
        let evicted = if self.buf.len() >= self.cap {
            self.buf.pop_front()
        } else {
            None
        };
        self.buf.push_back(value);
        evicted
    }

    pub fn pop(&mut self) -> Option<T> {
        self.buf.pop_front()
    }

    pub fn peek(&self) -> Option<&T> {
        self.buf.front()
    }

    pub fn to_vec_cloned(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.buf.iter().cloned().collect()
    }
}
""",
    },
    {
        "task_id": "c2_04",
        "cargo_deps": "",
        "dep_note": None,
        "spec": r"""Implement a bounded parallel map-reduce using `std::thread::scope`.

pub fn par_map_fold<T, M, A, E, FM, FF>(
    items: Vec<T>,
    workers: std::num::NonZeroUsize,
    init: A,
    map_fn: FM,
    fold_fn: FF,
) -> Result<A, E>
where
    T: Send,
    M: Send,
    E: Send,
    FM: Fn(T) -> Result<M, E> + Sync,
    FF: Fn(A, M) -> A;

Rules:
1. Empty `items` -> `Ok(init)` without spawning threads.
2. Use `std::thread::scope` with at most `min(workers.get(), items.len())` threads.
3. Every item is processed at most once (and every item is processed when no error occurs); must genuinely execute in parallel when `workers > 1`.
4. If any `map_fn` returns `Err`, return the error of the LOWEST-INDEX failing item.
5. If all succeed, fold the mapped values with `fold_fn` strictly in original input index order starting from `init`.""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use std::sync::Barrier;

#[test]
fn ordered_fold_and_parallelism() {
    let barrier = Barrier::new(2);
    let res: Result<Vec<usize>, ()> = par_map_fold(
        vec![1, 2, 3, 4],
        NonZeroUsize::new(2).unwrap(),
        Vec::new(),
        |x| {
            if x <= 2 {
                barrier.wait();
            }
            Ok(x * 10)
        },
        |mut acc, v| {
            acc.push(v);
            acc
        },
    );
    assert_eq!(res, Ok(vec![10, 20, 30, 40]));
}

#[test]
fn lowest_index_error() {
    let res: Result<usize, usize> = par_map_fold(
        vec![0, 1, 2, 3],
        NonZeroUsize::new(4).unwrap(),
        0,
        |x| if x == 1 || x == 3 { Err(x) } else { Ok(x) },
        |a, b| a + b,
    );
    assert_eq!(res, Err(1));
}
""",
        "ref": r"""use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Mutex;

pub fn par_map_fold<T, M, A, E, FM, FF>(
    items: Vec<T>,
    workers: NonZeroUsize,
    init: A,
    map_fn: FM,
    fold_fn: FF,
) -> Result<A, E>
where
    T: Send,
    M: Send,
    E: Send,
    FM: Fn(T) -> Result<M, E> + Sync,
    FF: Fn(A, M) -> A,
{
    if items.is_empty() {
        return Ok(init);
    }
    let n_threads = workers.get().min(items.len());
    let queue: Mutex<VecDeque<(usize, T)>> = Mutex::new(items.into_iter().enumerate().collect());
    let mapped: Mutex<Vec<(usize, M)>> = Mutex::new(Vec::new());
    let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| loop {
                let next = {
                    let mut g = queue.lock().unwrap_or_else(|e| e.into_inner());
                    g.pop_front()
                };
                let Some((idx, item)) = next else {
                    break;
                };
                match map_fn(item) {
                    Ok(m) => {
                        let mut g = mapped.lock().unwrap_or_else(|e| e.into_inner());
                        g.push((idx, m));
                    }
                    Err(err) => {
                        let mut g = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        let replace = match g.as_ref() {
                            None => true,
                            Some((prev, _)) => idx < *prev,
                        };
                        if replace {
                            *g = Some((idx, err));
                        }
                    }
                }
            });
        }
    });

    if let Some((_, err)) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let mut out = mapped.into_inner().unwrap_or_else(|e| e.into_inner());
    out.sort_by_key(|(idx, _)| *idx);
    Ok(out.into_iter().fold(init, |acc, (_, m)| fold_fn(acc, m)))
}
""",
    },
    {
        "task_id": "c2_05",
        "cargo_deps": "",
        "dep_note": None,
        "spec": r"""Implement a bounded synchronized channel (`BoundedQueue<T>`) using `Mutex` and `Condvar` (std only).

pub enum QueueError<T> { Full(T), Closed(T) }
pub struct BoundedQueue<T> { ... }

impl<T> BoundedQueue<T> {
    pub fn new(capacity: std::num::NonZeroUsize) -> Self;
    pub fn try_push(&self, value: T) -> Result<(), QueueError<T>>;
    pub fn push_blocking(&self, value: T) -> Result<(), T>;
    pub fn pop_blocking(&self) -> Option<T>;
    pub fn close(&self);
    pub fn len(&self) -> usize;
    pub fn is_empty(&self) -> bool;
}

`QueueError<T>` must derive `Debug, PartialEq, Eq`.

Semantics:
- `try_push`: if closed -> `Err(QueueError::Closed(value))`; if full -> `Err(QueueError::Full(value))`; else push and notify one waiting consumer.
- `push_blocking`: wait while full and not closed. If closed -> `Err(value)`. Otherwise push, notify one consumer, return `Ok(())`.
- `pop_blocking`: wait while empty and not closed. If an item is available (even after `close()`), pop it, notify one waiting producer, return `Some(item)`. If empty AND closed -> return `None`.
- `close`: mark closed and notify ALL waiting producers and consumers. Idempotent.""",
        "tests": r"""use super::*;
use std::num::NonZeroUsize;
use std::sync::Arc;

#[test]
fn producer_consumer_and_close() {
    let q = Arc::new(BoundedQueue::new(NonZeroUsize::new(2).unwrap()));
    assert_eq!(q.try_push(1), Ok(()));
    assert_eq!(q.try_push(2), Ok(()));
    assert_eq!(q.try_push(3), Err(QueueError::Full(3)));

    let q2 = Arc::clone(&q);
    let prod = std::thread::spawn(move || {
        assert_eq!(q2.push_blocking(3), Ok(()));
        q2.close();
        assert_eq!(q2.try_push(4), Err(QueueError::Closed(4)));
    });

    let mut got = Vec::new();
    while let Some(v) = q.pop_blocking() {
        got.push(v);
    }
    prod.join().unwrap();
    assert_eq!(got, vec![1, 2, 3]);
    assert!(q.is_empty());
}
""",
        "ref": r"""use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::{Condvar, Mutex};

#[derive(Debug, PartialEq, Eq)]
pub enum QueueError<T> {
    Full(T),
    Closed(T),
}

struct State<T> {
    buf: VecDeque<T>,
    closed: bool,
}

pub struct BoundedQueue<T> {
    cap: usize,
    state: Mutex<State<T>>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<T> BoundedQueue<T> {
    pub fn new(capacity: NonZeroUsize) -> Self {
        let cap = capacity.get();
        Self {
            cap,
            state: Mutex::new(State {
                buf: VecDeque::with_capacity(cap),
                closed: false,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    pub fn try_push(&self, value: T) -> Result<(), QueueError<T>> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err(QueueError::Closed(value));
        }
        if g.buf.len() >= self.cap {
            return Err(QueueError::Full(value));
        }
        g.buf.push_back(value);
        self.not_empty.notify_one();
        Ok(())
    }

    pub fn push_blocking(&self, value: T) -> Result<(), T> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.buf.len() >= self.cap && !g.closed {
            g = self.not_full.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        if g.closed {
            return Err(value);
        }
        g.buf.push_back(value);
        self.not_empty.notify_one();
        Ok(())
    }

    pub fn pop_blocking(&self) -> Option<T> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.buf.is_empty() && !g.closed {
            g = self.not_empty.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        let item = g.buf.pop_front()?;
        self.not_full.notify_one();
        Some(item)
    }

    pub fn close(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }

    pub fn len(&self) -> usize {
        let g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
""",
    },
    {
        "task_id": "c2_06",
        "cargo_deps": RAYON_DEP,
        "dep_note": "std and the rayon crate (1.12) only",
        "spec": r"""Implement a dedicated-pool bounded chunk processor using `rayon`.

pub enum BatchError<E> {
    InvalidWorkers,
    InvalidChunkSize,
    PoolBuild(String),
    Item { index: usize, error: E },
}

pub fn process_in_chunks<T, R, E, F>(
    items: &[T],
    workers: usize,
    chunk_size: usize,
    f: F,
) -> Result<Vec<R>, BatchError<E>>
where
    T: Sync,
    R: Send,
    E: Send,
    F: Fn(&T) -> Result<R, E> + Sync;

`BatchError<E>` must derive `Debug, PartialEq, Eq`.

Rules:
1. Validate `workers`: must be in `1..=64`; otherwise `Err(BatchError::InvalidWorkers)`.
2. Validate `chunk_size`: must be in `1..=1024`; otherwise `Err(BatchError::InvalidChunkSize)`.
3. Empty `items` -> `Ok(Vec::new())` (still after validating `workers` and `chunk_size`).
4. Build a dedicated `rayon::ThreadPoolBuilder::new().num_threads(workers.min(items.len())).build()` (never use the global pool); map build error to `BatchError::PoolBuild`.
5. Process `items` in sequential chunks of at most `chunk_size`; inside each chunk, run `f` in parallel on the dedicated pool.
6. Preserve exact input order on success. If any item fails, return `Err(BatchError::Item { index, error })` for the LOWEST-INDEX failing item in the first failing chunk (do not process later chunks after a chunk fails).""",
        "tests": r"""use super::*;

#[test]
fn validation_and_order() {
    assert_eq!(
        process_in_chunks::<i32, i32, (), _>(&[], 0, 4, |_| Ok(0)),
        Err(BatchError::InvalidWorkers)
    );
    assert_eq!(
        process_in_chunks::<i32, i32, (), _>(&[], 65, 4, |_| Ok(0)),
        Err(BatchError::InvalidWorkers)
    );
    assert_eq!(
        process_in_chunks::<i32, i32, (), _>(&[], 2, 0, |_| Ok(0)),
        Err(BatchError::InvalidChunkSize)
    );
    let data: Vec<i32> = (0..10).collect();
    let out: Result<Vec<i32>, BatchError<()>> = process_in_chunks(&data, 3, 4, |&x| Ok(x * 2));
    assert_eq!(out, Ok((0..10).map(|x| x * 2).collect()));
}

#[test]
fn lowest_index_error_and_stops_later_chunks() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let seen = AtomicUsize::new(0);
    let data: Vec<usize> = (0..12).collect();
    let res: Result<Vec<usize>, BatchError<usize>> = process_in_chunks(&data, 2, 4, |&x| {
        seen.fetch_add(1, Ordering::SeqCst);
        if x == 2 || x == 3 {
            Err(x * 100)
        } else {
            Ok(x)
        }
    });
    assert_eq!(res, Err(BatchError::Item { index: 2, error: 200 }));
    assert!(seen.load(Ordering::SeqCst) <= 4);
}
""",
        "ref": r"""use rayon::prelude::*;

#[derive(Debug, PartialEq, Eq)]
pub enum BatchError<E> {
    InvalidWorkers,
    InvalidChunkSize,
    PoolBuild(String),
    Item { index: usize, error: E },
}

pub fn process_in_chunks<T, R, E, F>(
    items: &[T],
    workers: usize,
    chunk_size: usize,
    f: F,
) -> Result<Vec<R>, BatchError<E>>
where
    T: Sync,
    R: Send,
    E: Send,
    F: Fn(&T) -> Result<R, E> + Sync,
{
    if !(1..=64).contains(&workers) {
        return Err(BatchError::InvalidWorkers);
    }
    if !(1..=1024).contains(&chunk_size) {
        return Err(BatchError::InvalidChunkSize);
    }
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.min(items.len()))
        .build()
        .map_err(|e| BatchError::PoolBuild(e.to_string()))?;

    let mut out = Vec::with_capacity(items.len());
    for (chunk_idx, chunk) in items.chunks(chunk_size).enumerate() {
        let base = chunk_idx.saturating_mul(chunk_size);
        let chunk_results: Vec<Result<R, E>> = pool.install(|| {
            chunk.par_iter().map(&f).collect()
        });
        let mut first_err: Option<(usize, E)> = None;
        let mut ok_vals = Vec::with_capacity(chunk.len());
        for (offset, res) in chunk_results.into_iter().enumerate() {
            match res {
                Ok(v) => ok_vals.push(v),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some((base.saturating_add(offset), e));
                    }
                }
            }
        }
        if let Some((index, error)) = first_err {
            return Err(BatchError::Item { index, error });
        }
        out.extend(ok_vals);
    }
    Ok(out)
}
""",
    },
]


def main() -> None:
    out_jsonl = ROOT / "data" / "curriculum_stage2.jsonl"
    rows = []
    for t in STAGE_TASKS:
        tid = t["task_id"]
        tmp = pathlib.Path(tempfile.mkdtemp(prefix=f"curr_{tid}_"))
        try:
            (tmp / "src").mkdir()
            (tmp / "Cargo.toml").write_text(
                run_holdout.CARGO + ("[dependencies]\n" + t["cargo_deps"] if t["cargo_deps"] else "")
            )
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

        suffix = (
            run_holdout.COMMON.replace("std only (no external crates)", t["dep_note"])
            if t["dep_note"]
            else run_holdout.COMMON
        )
        rows.append(
            {
                "task_id": tid,
                "system": run_holdout.SYSTEM,
                "prompt": t["spec"] + suffix,
                "hidden_tests": t["tests"],
                "cargo_deps": t["cargo_deps"],
            }
        )

    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"WROTE {len(rows)} tasks to {out_jsonl}")


if __name__ == "__main__":
    main()
