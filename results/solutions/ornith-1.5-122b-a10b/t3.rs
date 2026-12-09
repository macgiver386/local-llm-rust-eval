//! A bounded, per-key fixed-window rate limiter with no I/O.
//!
//! [`RateLimiter`] tracks at most `capacity` distinct keys. Each key owns an
//! independent fixed window counting requests up to `max_per_window`. All time
//! is supplied by the caller as [`Instant`], so the limiter never reads a clock
//! and never performs I/O. Every operation is total: no input reaches a panic.

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

/// Outcome of a single [`RateLimiter::check`] evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The request is permitted; the key's window count was incremented.
    Allow,
    /// The request is refused because the key exhausted its window budget.
    ///
    /// `retry_after` is the remaining time until the current window expires.
    Deny {
        /// Minimum time to wait before retrying this key.
        retry_after: Duration,
    },
}

/// Mutable per-key state for the fixed-window counter.
struct KeyState {
    /// Instant at which the current window began.
    window_start: Instant,
    /// Requests consumed in the current window.
    count: u32,
    /// Instant of the most recent check (allowed or denied).
    last_seen: Instant,
}

/// A bounded, per-key fixed-window rate limiter.
///
/// At most `capacity` keys are tracked. Recording a new key while already at
/// capacity evicts the key with the oldest [`KeyState::last_seen`]. Time is
/// caller-supplied; the limiter performs no clock reads and no I/O.
pub struct RateLimiter {
    entries: HashMap<String, KeyState>,
    capacity: usize,
    max_per_window: u32,
    window: Duration,
}

impl RateLimiter {
    /// Creates a limiter tracking up to `capacity` keys, allowing
    /// `max_per_window` requests per key within each `window` period.
    pub fn new(capacity: NonZeroUsize, max_per_window: NonZeroU32, window: Duration) -> Self {
        RateLimiter {
            entries: HashMap::with_capacity(capacity.get()),
            capacity: capacity.get(),
            max_per_window: max_per_window.get(),
            window,
        }
    }

    /// Evaluates a request for `key` observed at time `now`.
    ///
    /// A tracked key whose window has fully elapsed is reset before counting.
    /// A denied check never extends the window but still refreshes `last_seen`.
    /// Total state never exceeds `capacity` keys, and no input reaches a panic.
    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        match self.entries.get_mut(key) {
            Some(state) => {
                // Compare elapsed-since-start to the window rather than adding
                // `window` to `window_start`, which could overflow `Instant`.
                let elapsed = now
                    .checked_duration_since(state.window_start)
                    .unwrap_or(Duration::ZERO);
                if elapsed >= self.window {
                    // Fixed window fully elapsed: begin a fresh one.
                    state.window_start = now;
                    state.count = 0;
                }
                if state.count < self.max_per_window {
                    state.count += 1;
                    state.last_seen = now;
                    Decision::Allow
                } else {
                    // Budget exhausted inside an unexpired window. `elapsed` is
                    // below `window`, so the remainder is a positive span; the
                    // window start is untouched, so the window is not extended.
                    state.last_seen = now;
                    let retry_after = self.window.saturating_sub(elapsed);
                    Decision::Deny { retry_after }
                }
            }
            None => {
                if self.entries.len() == self.capacity {
                    // At capacity: evict the least-recently-seen tracked key.
                    if let Some(evicted) = self.oldest_key() {
                        self.entries.remove(&evicted);
                    }
                }
                self.entries.insert(
                    key.to_owned(),
                    KeyState {
                        window_start: now,
                        count: 1,
                        last_seen: now,
                    },
                );
                Decision::Allow
            }
        }
    }

    /// Number of distinct keys currently tracked.
    pub fn tracked_keys(&self) -> usize {
        self.entries.len()
    }

    /// Key with the oldest `last_seen`, used for eviction; `None` if empty.
    fn oldest_key(&self) -> Option<String> {
        self.entries
            .iter()
            .min_by_key(|(_, state)| state.last_seen)
            .map(|(key, _)| key.clone())
    }
}
