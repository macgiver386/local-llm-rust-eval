//! Bounded per-key fixed-window rate limiter.
//!
//! No I/O and no internal clock: time is passed in as an `Instant` argument to
//! `RateLimiter::check`, never read from an ambient source.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

/// Result of a single rate-limit check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Budget permits this check.
    Allow,
    /// Window exhausted; `retry_after` is the saturated time remaining until the window ends.
    Deny { retry_after: Duration },
}

struct KeyState {
    window_start: Instant,
    count: u32,
    last_seen: Instant,
}

/// Bounded fixed-window rate limiter over per-key state.
///
/// State never exceeds `capacity` keys: inserting a key while full evicts the tracked key
/// with the oldest `last_seen`.
pub struct RateLimiter {
    capacity: usize,
    max_per_window: u32,
    window: Duration,
    entries: BTreeMap<String, KeyState>,
}

impl RateLimiter {
    /// Starts an empty limiter with the given bound and fixed-window parameters.
    pub fn new(capacity: NonZeroUsize, max_per_window: NonZeroU32, window: Duration) -> Self {
        Self {
            capacity: capacity.get(),
            max_per_window: max_per_window.get(),
            window,
            entries: BTreeMap::new(),
        }
    }

    /// Checks and records `now` for `key`. Never panics.
    ///
    /// - An unknown key starts a new window at `now`; if the limiter is already at capacity,
    ///   the oldest-`last_seen` tracked key is evicted first.
    /// - If the window expired (`now >= window_start + window`) the window resets to `now`
    ///   (count 0) before the budget check.
    /// - Within an active window, `Allow` consumes one unit; `Deny` consumes nothing and
    ///   leaves the window untouched.
    /// - Every check (allowed or denied) stamps `last_seen`.
    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        if !self.entries.contains_key(key) && self.entries.len() >= self.capacity {
            // Evict the tracked key with the oldest last_seen; ties break deterministically
            // in sorted-key order (first minimum).
            let victim = self
                .entries
                .iter()
                .min_by(|(_, a), (_, b)| a.last_seen.cmp(&b.last_seen))
                .map(|(k, _)| k.to_string());
            if let Some(victim) = victim {
                self.entries.remove(&victim);
            }
        }

        let window = self.window;
        let max = self.max_per_window;

        let entry = self.entries.entry(key.to_string()).or_insert(KeyState {
            window_start: now,
            count: 0,
            last_seen: now,
        });

        // Expiry via elapsed time avoids any Instant-range overflow panic.
        let window_expired = match now.checked_duration_since(entry.window_start) {
            Some(elapsed) => elapsed >= window,
            None => false,
        };
        if window_expired {
            entry.window_start = now;
            entry.count = 0;
        }
        entry.last_seen = now;

        if entry.count < max {
            entry.count += 1;
            Decision::Allow
        } else {
            // Saturating: clock anomaly or Instant-range overflow yields a bounded value,
            // never a panic.
            let retry_after = entry
                .window_start
                .checked_add(window)
                .map(|end| end.saturating_duration_since(now))
                .unwrap_or(Duration::MAX);
            Decision::Deny { retry_after }
        }
    }

    /// Number of tracked keys; never exceeds the configured capacity.
    pub fn tracked_keys(&self) -> usize {
        self.entries.len()
    }
}
