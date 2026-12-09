use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny { retry_after: Duration },
}

struct KeyState {
    window_start: Instant,
    count: u32,
    last_seen: Instant,
}

pub struct RateLimiter {
    capacity: usize,
    max_per_window: u32,
    window: Duration,
    keys: HashMap<String, KeyState>,
}

impl RateLimiter {
    pub fn new(
        capacity: NonZeroUsize,
        max_per_window: NonZeroU32,
        window: Duration,
    ) -> Self {
        Self {
            capacity: capacity.get(),
            max_per_window: max_per_window.get(),
            window,
            keys: HashMap::new(),
        }
    }

    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        // Evict oldest key before inserting a new one if at capacity
        if !self.keys.contains_key(key) && self.keys.len() == self.capacity {
            self.evict_oldest();
        }

        // Insert new key or borrow existing state
        let state = self.keys.entry(key.to_string()).or_insert_with(|| KeyState {
            window_start: now,
            count: 0,
            last_seen: now,
        });

        // Every check updates last_seen
        state.last_seen = now;

        // Reset window if expired or if addition would overflow
        if let Some(window_end) = state.window_start.checked_add(self.window) {
            if now >= window_end {
                state.window_start = now;
                state.count = 0;
            }
        } else {
            // Overflow: treat window as expired
            state.window_start = now;
            state.count = 0;
        }

        if state.count < self.max_per_window {
            state.count += 1;
            Decision::Allow
        } else {
            // Denied: do not extend window; compute retry_after safely.
            // window_end > now is guaranteed here because the expired branch above
            // already reset the window when now >= window_end.
            let retry_after = state
                .window_start
                .checked_add(self.window)
                .map(|window_end| window_end - now)
                .unwrap_or_default();
            Decision::Deny { retry_after }
        }
    }

    pub fn tracked_keys(&self) -> usize {
        self.keys.len()
    }

    fn evict_oldest(&mut self) {
        if let Some(oldest_key) = self
            .keys
            .iter()
            .min_by_key(|(_, state)| state.last_seen)
            .map(|(k, _)| k.clone())
        {
            self.keys.remove(&oldest_key);
        }
    }
}
