//! Bounded per-key fixed-window rate limiter.
//!
//! The limiter is pure state: it performs no I/O, never reads a clock itself
//! and owns no background work. Callers pass the current [`Instant`] into
//! [`RateLimiter::check`], which keeps the crate usable from tests, embedded
//! callers and any context that must not observe system state.
//!
//! # Window semantics
//!
//! Each tracked key owns one fixed window made of a `window_start`, a request
//! `count` and a `last_seen` timestamp. A key's window ends once `now` is at
//! least `window` past `window_start`; the next check on that key restarts the
//! window at `now` with a zero count. Checks inside an open window are allowed
//! until the count reaches `max_per_window`, after which they are denied with
//! the time remaining until the window ends. Denied checks never extend a
//! window, but every check — allowed or denied — refreshes `last_seen`, which
//! is the eviction order for the bounded key set.
//!
//! # Bounds and failure behaviour
//!
//! The number of tracked keys never exceeds the [`NonZeroUsize`] capacity given
//! to [`RateLimiter::new`]. Inserting a key beyond that bound evicts the key
//! with the oldest `last_seen`.
//!
//! Window boundaries are compared as elapsed [`Duration`]s rather than as
//! constructed instants, because [`Instant`] cannot be added to a [`Duration`]
//! without risking overflow on an extreme window. All remaining-time arithmetic
//! saturates, so a `Duration::MAX` window or a `now` preceding an existing
//! `window_start` yields a bounded value instead of panicking.

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

/// Outcome of a single [`RateLimiter::check`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// The request was counted against the current window.
    Allow,
    /// The window quota is exhausted and the request was not counted.
    Deny {
        /// Time left until the current window ends, measured from the `now`
        /// passed to [`RateLimiter::check`].
        retry_after: Duration,
    },
}

/// Fixed-window rate limiter tracking at most `capacity` keys at once.
///
/// Keys are plain strings used only as map keys; nothing else about a key is
/// interpreted, stored, logged or returned.
pub struct RateLimiter {
    capacity: NonZeroUsize,
    max_per_window: NonZeroU32,
    window: Duration,
    buckets: HashMap<String, Bucket>,
}

/// Bookkeeping for one tracked key's current window.
struct Bucket {
    /// Start of the current window; requests are counted against it.
    window_start: Instant,
    /// Requests counted in the current window.
    count: u32,
    /// Time of the most recent check for this key. Once the bounded state is
    /// full, this chooses which key is evicted.
    last_seen: Instant,
}

impl RateLimiter {
    /// Creates an empty limiter.
    ///
    /// * `capacity` — maximum number of keys tracked at once. Tracking a new
    ///   key beyond that bound evicts the key with the oldest `last_seen`.
    /// * `max_per_window` — requests allowed per key per window. It is non-zero
    ///   by type, so the first request of a fresh window is always allowed.
    /// * `window` — length of one fixed window.
    ///
    /// # Panics
    ///
    /// Never. Both counts are non-zero by type and the window arithmetic in
    /// [`RateLimiter::check`] saturates.
    pub fn new(
        capacity: NonZeroUsize,
        max_per_window: NonZeroU32,
        window: Duration,
    ) -> Self {
        Self {
            capacity,
            max_per_window,
            window,
            buckets: HashMap::new(),
        }
    }

    /// Records one request for `key` at `now` and returns the decision.
    ///
    /// An untracked key opens a new window at `now` and is allowed. A tracked
    /// key whose window has ended restarts it at `now` before the quota test.
    /// Every call refreshes `last_seen`, allowed or denied; a denial leaves the
    /// window start and the count untouched.
    ///
    /// `key` is untrusted text used only as a map key, so no key value can
    /// reach a panic path here.
    ///
    /// # Panics
    ///
    /// Never, including for an empty key, a zero-length or maximal [`Duration`]
    /// window, and a `now` earlier than an existing `window_start`.
    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        // Tracked key: apply the fixed-window rules to its existing bucket.
        if let Some(bucket) = self.buckets.get_mut(key) {
            // The window ends when `now` is at least `window` past its start.
            // `now` preceding the recorded start means the window is still open
            // for a caller-supplied out-of-order instant.
            if elapsed_between(bucket.window_start, now).is_some_and(|used| used >= self.window) {
                bucket.window_start = now;
                bucket.count = 0;
            }
            // Every check refreshes `last_seen`. A denial leaves `window_start`
            // and `count` untouched, so a denied request never extends the
            // window.
            bucket.last_seen = now;
            if bucket.count < self.max_per_window.get() {
                // Guarded by the comparison above and the quota is non-zero, so
                // the increment cannot overflow `u32`.
                bucket.count += 1;
                return Decision::Allow;
            }
            return Decision::Deny {
                retry_after: remaining_in_window(bucket.window_start, now, self.window),
            };
        }

        // Untracked key: keep the state bounded, then open a fresh window.
        if self.buckets.len() >= self.capacity.get() {
            self.evict_oldest();
        }
        // The quota is non-zero, so the first request of a new window is always
        // allowed and starts the count at one.
        self.buckets.insert(
            key.to_owned(),
            Bucket {
                window_start: now,
                count: 1,
                last_seen: now,
            },
        );
        Decision::Allow
    }

    /// Number of keys currently tracked; never greater than the capacity.
    pub fn tracked_keys(&self) -> usize {
        self.buckets.len()
    }

    /// Drops the tracked key with the oldest `last_seen`.
    ///
    /// Called only while the bounded state is full, so the scan runs over at
    /// most `capacity` keys. Ties on `last_seen` resolve to the
    /// lexicographically smallest key, so eviction does not depend on
    /// [`HashMap`]'s unspecified iteration order.
    fn evict_oldest(&mut self) {
        let mut victim: Option<(String, Instant)> = None;
        for (key, bucket) in &self.buckets {
            let replace = match &victim {
                Some((kept_key, kept_seen)) => {
                    bucket.last_seen < *kept_seen
                        || (bucket.last_seen == *kept_seen && key.as_str() < kept_key.as_str())
                }
                None => true,
            };
            if replace {
                victim = Some((key.clone(), bucket.last_seen));
            }
        }
        if let Some((key, _)) = victim {
            self.buckets.remove(&key);
        }
    }
}

/// Time from `start` up to `now`, or `None` when `now` precedes `start`.
///
/// Using elapsed time instead of an added instant keeps window comparisons
/// overflow-free: [`Instant`] has no saturating addition.
fn elapsed_between(start: Instant, now: Instant) -> Option<Duration> {
    now.checked_duration_since(start)
}

/// Time from `now` until the window that started at `start` ends.
///
/// For an in-window `now` this is `window` less the time already used,
/// saturating at zero. For a `now` preceding `start` the window ends later than
/// it could from `start` alone, so the gap is added to `window`, saturating at
/// [`Duration::MAX`]. Neither path can panic.
fn remaining_in_window(start: Instant, now: Instant, window: Duration) -> Duration {
    match elapsed_between(start, now) {
        Some(used) => window.saturating_sub(used),
        None => {
            let gap = start.checked_duration_since(now).unwrap_or(Duration::ZERO);
            window.saturating_add(gap)
        }
    }
}
