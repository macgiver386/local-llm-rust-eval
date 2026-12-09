//! Bounded per-key fixed-window rate limiter.
//!
//! The limiter is pure state: it performs no clock reads and no I/O. Callers
//! pass the current [`Instant`], which keeps every decision deterministic.
//!
//! # Invariants
//!
//! * At most `capacity` keys are retained; past capacity the key with the
//!   oldest `last_seen` is evicted (ties broken by key so eviction is
//!   deterministic rather than dependent on [`HashMap`] iteration order).
//! * Counters are bounded by `max_per_window`, so a counter can never overflow.
//! * All time arithmetic is overflow-safe: [`Instant`] has no saturating
//!   addition, so an overflowing window end is represented as "no expiry" and a
//!   retry delay that cannot be expressed saturates to [`Duration::MAX`].
//!   No method panics, including for untrusted keys and timestamps.

use std::collections::HashMap;
use std::num::NonZeroU32;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

/// Outcome of a [`RateLimiter::check`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The check was counted against the current window.
    Allow,
    /// The window budget is exhausted.
    Deny {
        /// Time left until the current window closes; never negative.
        retry_after: Duration,
    },
}

/// Fixed-window accounting for one tracked key.
#[derive(Debug, Clone, Copy)]
struct WindowState {
    window_start: Instant,
    count: u32,
    last_seen: Instant,
}

/// Per-key fixed-window limiter bounded to `capacity` tracked keys.
#[derive(Debug, Clone)]
pub struct RateLimiter {
    states: HashMap<String, WindowState>,
    capacity: usize,
    max_per_window: u32,
    window: Duration,
}

impl RateLimiter {
    /// Creates a limiter allowing at most `max_per_window` checks per key per
    /// `window`, retaining at most `capacity` keys.
    pub fn new(
        capacity: NonZeroUsize,
        max_per_window: NonZeroU32,
        window: Duration,
    ) -> Self {
        Self {
            states: HashMap::new(),
            capacity: capacity.get(),
            max_per_window: max_per_window.get(),
            window,
        }
    }

    /// Records one check for `key` at `now` and returns the verdict.
    ///
    /// An untracked key opens a window at `now`. A tracked key whose window has
    /// elapsed opens a fresh window at `now`; a denied check never extends the
    /// existing window. Allowed and denied checks both update `last_seen`.
    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        if self.states.len() >= self.capacity && !self.states.contains_key(key) {
            self.evict_oldest();
        }

        let mut state = match self.states.get(key) {
            Some(existing) => *existing,
            None => WindowState {
                window_start: now,
                count: 0,
                last_seen: now,
            },
        };

        let window_end = window_end(state.window_start, self.window);
        let expired = match window_end {
            Some(end) => now >= end,
            None => false,
        };
        if expired {
            state.window_start = now;
            state.count = 0;
        }

        let decision = if state.count < self.max_per_window {
            // `count < max_per_window <= u32::MAX`, so this cannot overflow.
            state.count += 1;
            Decision::Allow
        } else {
            Decision::Deny {
                retry_after: retry_after(window_end, now),
            }
        };

        state.last_seen = now;
        self.states.insert(key.to_owned(), state);
        decision
    }

    /// Number of keys currently retained; never greater than the capacity.
    pub fn tracked_keys(&self) -> usize {
        self.states.len()
    }

    /// Drops the retained key with the oldest `last_seen`, ties broken by key.
    fn evict_oldest(&mut self) {
        let victim = self
            .states
            .iter()
            .min_by_key(|(key, state)| (state.last_seen, key.as_str()))
            .map(|(key, _)| key.clone());
        if let Some(victim) = victim {
            self.states.remove(&victim);
        }
    }
}

/// Exclusive end instant of the window opened at `window_start`, or `None` when
/// the addition would exceed the representable range. `None` means the window
/// is treated as never expiring, which is the safe (non-panicking, non-resetting)
/// reading of an unrepresentable end instant.
fn window_end(window_start: Instant, window: Duration) -> Option<Instant> {
    window_start.checked_add(window)
}

/// Remaining time until `window_end` as seen from `now`.
///
/// `Instant::saturating_duration_since` clamps a past end to zero, so a stale
/// window never yields a negative delay. An unrepresentable end saturates to
/// [`Duration::MAX`], the largest delay the type can carry.
fn retry_after(window_end: Option<Instant>, now: Instant) -> Duration {
    match window_end {
        Some(end) => end.saturating_duration_since(now),
        None => Duration::MAX,
    }
}
