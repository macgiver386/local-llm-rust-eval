use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    Deny { retry_after: Duration },
}

struct Entry {
    window_start: Instant,
    count: u32,
    last_seen: Instant,
}

pub struct RateLimiter {
    entries: HashMap<String, Entry>,
    capacity: NonZeroUsize,
    max_per_window: NonZeroU32,
    window: Duration,
}

impl RateLimiter {
    pub fn new(capacity: NonZeroUsize, max_per_window: NonZeroU32, window: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            max_per_window,
            window,
        }
    }

    pub fn check(&mut self, key: &str, now: Instant) -> Decision {
        if let Some(entry) = self.entries.get_mut(key) {
            let elapsed = now
                .checked_duration_since(entry.window_start)
                .unwrap_or(Duration::ZERO);

            if elapsed >= self.window {
                entry.window_start = now;
                entry.count = 0;
            }

            let max = self.max_per_window.get();

            if entry.count < max {
                entry.count = entry.count.saturating_add(1);
                entry.last_seen = now;
                Decision::Allow
            } else {
                let retry_after = self.window.saturating_sub(elapsed);
                entry.last_seen = now;
                Decision::Deny { retry_after }
            }
        } else {
            if self.entries.len() >= self.capacity.get() {
                self.evict_oldest();
            }

            self.entries.insert(
                key.to_owned(),
                Entry {
                    window_start: now,
                    count: 1,
                    last_seen: now,
                },
            );

            Decision::Allow
        }
    }

    pub fn tracked_keys(&self) -> usize {
        self.entries.len()
    }

    fn evict_oldest(&mut self) {
        let oldest_key = {
            let mut oldest: Option<(String, Instant)> = None;

            for (key, entry) in &self.entries {
                let should_replace = match oldest.as_ref() {
                    None => true,
                    Some((candidate_key, candidate_last_seen)) => {
                        entry.last_seen < *candidate_last_seen
                            || (entry.last_seen == *candidate_last_seen
                                && key.as_str() < candidate_key.as_str())
                    }
                };

                if should_replace {
                    oldest = Some((key.clone(), entry.last_seen));
                }
            }

            oldest.map(|(key, _)| key)
        };

        if let Some(key) = oldest_key {
            self.entries.remove(&key);
        }
    }
}
