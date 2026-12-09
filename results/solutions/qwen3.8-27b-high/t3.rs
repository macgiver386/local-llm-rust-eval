//! A bounded per-key fixed-window rate limiter.
//!
//! No I/O is performed; the caller supplies the clock on every
//! [`RateLimiter::check`]. At most `capacity` keys are tracked, and a new key
//! arriving at the bound evicts the key with the oldest `last_seen`
//! (ties broken by lexicographic key order).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

/// The outcome of one rate-limit decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The check consumed one unit of the current window's budget.
    Allow,
    /// The check was refused; the current window is left unchanged.
    Deny {
        /// Time until the current window rolls over. Saturates to
        /// [`Duration::MAX`] when the window end overflows [`Instant`].
        retry_after: Duration,
    },
}

/// Window bookkeeping for one tracked key.
#[derive(Debug, Clone, Copy)]
struct KeyState {
    /// Start of the key's current fixed window.
    window_start: Instant,
    /// Checks allowed within the current window; never exceeds
    /// `max_per_window`, so the increment in [`RateLimiter::check`]
    /// cannot overflow.
    count: u32,
    /// Time of the key's most recent check; drives eviction of the
    /// stalest key.
    last_seen: Instant,
}

/// Per-key fixed-window rate limiter tracking at most a bounded number of keys.
#[derive(Debug)]
pub struct RateLimiter {
    /// Tracked keys and their current window state.
    states: HashMap<String, KeyState>,
    /// Bound on tracked keys; always >= 1.
    capacity: usize,
    /// Allowed checks per key per window; always >= 1.
    max_per_window: u32,
    /// Fixed window length.
    window: Duration,
}

impl RateLimiter {
    /// Creates an empty limiter with the given bounds.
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

    /// Applies the rate limit to `key` at time `now`.
    ///
    /// A tracked key whose window has elapsed (`now >= window_start + window`)
    /// starts a fresh window at `now`. An untracked key starts a window at
    /// `now`, evicting the key with the oldest `last_seen` first when the key
    /// bound is reached. Every check updates the key's `last_seen`; allowed
    /// checks increment the window count, denied checks do not.
    ///
    /// No input can cause a panic: all `Instant` arithmetic uses the checked
    /// forms, `count` is bounded by `max_per_window`, and `retry_after`
    /// saturates to [`Duration::MAX`].
    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        // A tracked key never needs eviction; make room before inserting.
        if !self.states.contains_key(key) && self.states.len() >= self.capacity {
            // `capacity` is non-zero, so a full table is non-empty and an
            // eviction is guaranteed to free a slot; the guard keeps the
            // capacity bound structural rather than assumed.
            if self.evict_oldest().is_none() {
                return Decision::Deny { retry_after: Duration::MAX };
            }
        }

        let state = self
            .states
            .entry(key.to_owned())
            .or_insert(KeyState {
                window_start: now,
                count: 0,
                last_seen: now,
            });

        // A window whose end overflows `Instant` is treated as never
        // expiring: it cannot be reached by any representable `now`.
        if let Some(window_end) = state.window_start.checked_add(self.window) {
            if now >= window_end {
                state.window_start = now;
                state.count = 0;
            }
        }

        if state.count < self.max_per_window {
            state.count += 1;
            state.last_seen = now;
            Decision::Allow
        } else {
            // A refusal does not extend the window. In the reachable cases
            // the window end is >= `now`, so the checked subtraction only
            // saturates in the overflow case above.
            let retry_after = state
                .window_start
                .checked_add(self.window)
                .and_then(|window_end| window_end.checked_duration_since(now))
                .unwrap_or(Duration::MAX);
            state.last_seen = now;
            Decision::Deny { retry_after }
        }
    }

    /// The number of keys currently tracked.
    pub fn tracked_keys(&self) -> usize {
        self.states.len()
    }

    /// Removes and returns the key with the oldest `last_seen`; on ties, the
    /// lexicographically smallest key is removed.
    fn evict_oldest(&mut self) -> Option<String> {
        let victim = self
            .states
            .iter()
            .min_by(|(a_key, a), (b_key, b)| {
                a.last_seen
                    .cmp(&b.last_seen)
                    .then_with(|| a_key.cmp(b_key))
            })
            .map(|(key, _)| key.clone());
        if let Some(key) = victim {
            self.states.remove(&key);
            Some(key)
        } else {
            None
        }
    }
}
