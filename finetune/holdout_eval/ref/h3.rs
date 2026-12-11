use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

const SCALE: u128 = 1_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BucketDecision {
    Allow { remaining: u32 },
    Deny { retry_after: Duration },
}

struct Entry {
    tokens: u128,
    last_refill: Instant,
    last_seen: Instant,
}

pub struct TokenBucketLimiter {
    capacity: usize,
    burst: u32,
    refill_per_sec: u32,
    entries: BTreeMap<String, Entry>,
}

impl TokenBucketLimiter {
    pub fn new(capacity: NonZeroUsize, burst: NonZeroU32, refill_per_sec: NonZeroU32) -> Self {
        Self {
            capacity: capacity.get(),
            burst: burst.get(),
            refill_per_sec: refill_per_sec.get(),
            entries: BTreeMap::new(),
        }
    }

    pub fn tracked_keys(&self) -> usize {
        self.entries.len()
    }

    pub fn take(&mut self, key: &str, cost: u32, now: Instant) -> BucketDecision {
        let max_tokens = u128::from(self.burst).saturating_mul(SCALE);
        let rate = u128::from(self.refill_per_sec);

        if !self.entries.contains_key(key) {
            if self.entries.len() >= self.capacity {
                let oldest = self
                    .entries
                    .iter()
                    .min_by_key(|(_, e)| e.last_seen)
                    .map(|(k, _)| k.clone());
                if let Some(evict_key) = oldest {
                    self.entries.remove(&evict_key);
                }
            }
            self.entries.insert(
                key.to_string(),
                Entry {
                    tokens: max_tokens,
                    last_refill: now,
                    last_seen: now,
                },
            );
        }

        let Some(entry) = self.entries.get_mut(key) else {
            return BucketDecision::Deny {
                retry_after: Duration::MAX,
            };
        };

        if now > entry.last_refill {
            let elapsed = now.saturating_duration_since(entry.last_refill);
            let added = elapsed.as_nanos().saturating_mul(rate);
            entry.tokens = entry.tokens.saturating_add(added).min(max_tokens);
            entry.last_refill = now;
        }
        entry.last_seen = now;

        if cost > self.burst {
            return BucketDecision::Deny {
                retry_after: Duration::MAX,
            };
        }

        let need = u128::from(cost).saturating_mul(SCALE);
        if entry.tokens >= need {
            entry.tokens = entry.tokens.saturating_sub(need);
            let remaining = u32::try_from(entry.tokens / SCALE).unwrap_or(self.burst);
            BucketDecision::Allow { remaining }
        } else {
            let deficit = need.saturating_sub(entry.tokens);
            let nanos = deficit.saturating_add(rate.saturating_sub(1)) / rate;
            let retry_after = match u64::try_from(nanos) {
                Ok(n) => Duration::from_nanos(n),
                Err(_) => Duration::MAX,
            };
            BucketDecision::Deny { retry_after }
        }
    }
}
