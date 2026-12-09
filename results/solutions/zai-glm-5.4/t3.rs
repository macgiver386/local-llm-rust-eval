//! Bounded per-key fixed-window rate limiting.
//!
//! Pure in-memory accounting: the caller supplies the current time as an
//! [`Instant`] on every check, so the limiter performs no I/O and never reads
//! a clock. Tracked state is bounded by the configured key capacity; when the
//! table is full, admitting a new key evicts the tracked key with the oldest
//! last-seen instant. All time arithmetic saturates, so no key, window or
//! (even non-monotonic) `now` value can reach a panic path.

#![forbid(unsafe_code)]

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

/// Result of a [`RateLimiter::check`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The check consumed one slot in the key's current window.
    Allow,
    /// The key already consumed `max_per_window` slots in its current window.
    Deny {
        /// Time remaining until the key's window expires; saturated to
        /// [`Duration::MAX`] when the window end is not representable.
        retry_after: Duration,
    },
}

/// Fixed-window counters for one tracked key.
#[derive(Debug, Clone)]
struct KeyState {
    key: String,
    window_start: Instant,
    count: u32,
    last_seen: Instant,
}

/// Bounded per-key fixed-window rate limiter.
///
/// Each tracked key allows `max_per_window` checks per `window`. A window
/// starts at the key's first check, or at the check that observes the previous
/// window fully elapsed. Denied checks never extend a window, but every check
/// (allowed or denied) refreshes the key's last-seen instant, which drives
/// eviction once `capacity` keys are tracked.
#[derive(Debug, Clone)]
pub struct RateLimiter {
    capacity: usize,
    max_per_window: u32,
    window: Duration,
    entries: Vec<KeyState>,
}

impl RateLimiter {
    /// Creates a limiter that tracks at most `capacity` keys, each allowing
    /// `max_per_window` checks per `window`. A zero-length window is expired
    /// by every check at or after its start, so it always allows.
    pub fn new(capacity: NonZeroUsize, max_per_window: NonZeroU32, window: Duration) -> Self {
        Self {
            capacity: capacity.get(),
            max_per_window: max_per_window.get(),
            window,
            entries: Vec::new(),
        }
    }

    /// Records a check of `key` at `now` and decides whether it may proceed.
    ///
    /// A tracked key whose window has fully elapsed first starts a fresh
    /// window at `now`. Within a window the first `max_per_window` checks are
    /// allowed and further checks are denied with the time until the window
    /// expires. An untracked key starts a new window at `now`, consumes one
    /// slot and is allowed; when the table is full, the key with the oldest
    /// last-seen instant is evicted first. Never panics.
    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        match self.entries.iter().position(|state| state.key == key) {
            Some(pos) => {
                let state = &mut self.entries[pos];
                if window_elapsed(state.window_start, self.window, now) {
                    state.window_start = now;
                    state.count = 0;
                }
                // Every check, allowed or denied, refreshes liveness so a hot
                // denied key outlives idle keys during eviction. A denial
                // deliberately leaves `window_start` untouched: it must not
                // extend the window.
                state.last_seen = now;
                if state.count < self.max_per_window {
                    state.count += 1;
                    Decision::Allow
                } else {
                    Decision::Deny {
                        retry_after: window_remaining(state.window_start, self.window, now),
                    }
                }
            }
            None => {
                self.insert_new(key, now);
                Decision::Allow
            }
        }
    }

    /// Number of keys currently tracked; never exceeds the configured capacity.
    pub fn tracked_keys(&self) -> usize {
        self.entries.len()
    }

    /// Tracks a previously unseen key with a fresh window at `now` and one
    /// consumed slot, first evicting the key with the oldest last-seen instant
    /// (the earliest such entry on ties) when the table is at capacity.
    fn insert_new(&mut self, key: &str, now: Instant) {
        if self.entries.len() >= self.capacity {
            let oldest = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, state)| state.last_seen)
                .map(|(pos, _)| pos);
            if let Some(pos) = oldest {
                self.entries.remove(pos);
            }
        }
        self.entries.push(KeyState {
            key: key.to_owned(),
            window_start: now,
            count: 1,
            last_seen: now,
        });
    }
}

/// Whether the window starting at `window_start` has fully elapsed at `now`.
/// A window end that is not representable is treated as not yet elapsed.
fn window_elapsed(window_start: Instant, window: Duration, now: Instant) -> bool {
    window_start
        .checked_add(window)
        .is_some_and(|end| now >= end)
}

/// `(window_start + window) - now`, saturating: zero if `now` is already past
/// the window end, [`Duration::MAX`] if the end instant is not representable.
fn window_remaining(window_start: Instant, window: Duration, now: Instant) -> Duration {
    window_start
        .checked_add(window)
        .map_or(Duration::MAX, |end| end.saturating_duration_since(now))
}
