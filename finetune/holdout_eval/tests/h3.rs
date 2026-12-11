use super::*;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

fn nz_usize(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).unwrap()
}

fn nz_u32(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap()
}

#[test]
fn burst_consume_deny_and_refill() {
    let mut lim = TokenBucketLimiter::new(nz_usize(4), nz_u32(5), nz_u32(2));
    let t0 = Instant::now();

    assert_eq!(lim.take("a", 3, t0), BucketDecision::Allow { remaining: 2 });
    assert_eq!(lim.take("a", 2, t0), BucketDecision::Allow { remaining: 0 });
    // Need 1 token at 2 tok/s => 500ms
    assert_eq!(
        lim.take("a", 1, t0),
        BucketDecision::Deny {
            retry_after: Duration::from_millis(500)
        }
    );

    // After 250ms => 0.5 tokens available; need 1 => deficit 0.5 => 250ms left
    let t1 = t0 + Duration::from_millis(250);
    assert_eq!(
        lim.take("a", 1, t1),
        BucketDecision::Deny {
            retry_after: Duration::from_millis(250)
        }
    );

    // After another 250ms (total 500ms) => fractional progress preserved => 1 token available!
    let t2 = t1 + Duration::from_millis(250);
    assert_eq!(lim.take("a", 1, t2), BucketDecision::Allow { remaining: 0 });
}

#[test]
fn cost_exceeding_burst_is_always_denied_max() {
    let mut lim = TokenBucketLimiter::new(nz_usize(2), nz_u32(3), nz_u32(10));
    let t0 = Instant::now();
    assert_eq!(
        lim.take("k", 4, t0),
        BucketDecision::Deny {
            retry_after: Duration::MAX
        }
    );
    // Tokens untouched
    assert_eq!(lim.take("k", 3, t0), BucketDecision::Allow { remaining: 0 });
}

#[test]
fn lru_eviction_and_capacity_bound() {
    let mut lim = TokenBucketLimiter::new(nz_usize(2), nz_u32(2), nz_u32(1));
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_millis(10);
    let t2 = t0 + Duration::from_millis(20);
    let t3 = t0 + Duration::from_millis(30);

    assert_eq!(lim.take("a", 2, t0), BucketDecision::Allow { remaining: 0 });
    assert_eq!(lim.take("b", 2, t1), BucketDecision::Allow { remaining: 0 });
    assert_eq!(lim.tracked_keys(), 2);

    // Touch "a" (even denied) updates last_seen so "b" becomes oldest
    assert!(matches!(lim.take("a", 1, t2), BucketDecision::Deny { .. }));
    // Insert "c" -> evicts "b", keeps "a"
    assert_eq!(lim.take("c", 1, t3), BucketDecision::Allow { remaining: 1 });
    assert_eq!(lim.tracked_keys(), 2);
    // "b" was evicted, so re-inserting "b" starts fresh with full burst 2
    assert_eq!(lim.take("b", 2, t3), BucketDecision::Allow { remaining: 0 });
}

#[test]
fn non_monotonic_time_does_not_panic_or_subtract() {
    let mut lim = TokenBucketLimiter::new(nz_usize(2), nz_u32(4), nz_u32(2));
    let t0 = Instant::now();
    let t1 = t0 + Duration::from_secs(1);
    assert_eq!(lim.take("k", 2, t1), BucketDecision::Allow { remaining: 2 });
    // Calling with earlier timestamp t0 must not panic or reduce tokens
    assert_eq!(lim.take("k", 2, t0), BucketDecision::Allow { remaining: 0 });
}

#[test]
fn ceil_nanoseconds_rounding() {
    // Rate = 3 tok/s => 1 token needs ceil(1_000_000_000 / 3) = 333_333_334 ns
    let mut lim = TokenBucketLimiter::new(nz_usize(1), nz_u32(1), nz_u32(3));
    let t0 = Instant::now();
    assert_eq!(lim.take("k", 1, t0), BucketDecision::Allow { remaining: 0 });
    assert_eq!(
        lim.take("k", 1, t0),
        BucketDecision::Deny {
            retry_after: Duration::from_nanos(333_333_334)
        }
    );
}
