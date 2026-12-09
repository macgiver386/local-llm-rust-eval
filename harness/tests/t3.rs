use super::*;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};
fn rl(cap: usize, max: u32, win_ms: u64) -> RateLimiter {
    RateLimiter::new(NonZeroUsize::new(cap).unwrap(), NonZeroU32::new(max).unwrap(), Duration::from_millis(win_ms))
}
fn ms(t0: Instant, n: u64) -> Instant { t0 + Duration::from_millis(n) }
#[test] fn allow_then_deny_with_retry() {
    let mut l = rl(8, 2, 1000); let t0 = Instant::now();
    assert_eq!(l.check("a", t0), Decision::Allow);
    assert_eq!(l.check("a", ms(t0, 100)), Decision::Allow);
    assert_eq!(l.check("a", ms(t0, 300)), Decision::Deny { retry_after: Duration::from_millis(700) });
}
#[test] fn resets_at_boundary() {
    let mut l = rl(8, 1, 1000); let t0 = Instant::now();
    assert_eq!(l.check("a", t0), Decision::Allow);
    assert_eq!(l.check("a", ms(t0, 999)), Decision::Deny { retry_after: Duration::from_millis(1) });
    assert_eq!(l.check("a", ms(t0, 1000)), Decision::Allow);
    assert_eq!(l.check("a", ms(t0, 1500)), Decision::Deny { retry_after: Duration::from_millis(500) });
}
#[test] fn keys_independent() {
    let mut l = rl(8, 1, 1000); let t0 = Instant::now();
    assert_eq!(l.check("a", t0), Decision::Allow);
    assert_eq!(l.check("b", ms(t0, 1)), Decision::Allow);
    assert!(matches!(l.check("a", ms(t0, 2)), Decision::Deny { .. }));
}
#[test] fn evicts_least_recently_seen() {
    let mut l = rl(2, 1, 10_000); let t0 = Instant::now();
    assert_eq!(l.check("a", t0), Decision::Allow);
    assert_eq!(l.check("b", ms(t0, 1)), Decision::Allow);
    assert!(matches!(l.check("a", ms(t0, 2)), Decision::Deny { .. })); // a seen again (denied)
    assert_eq!(l.check("c", ms(t0, 3)), Decision::Allow);              // evicts b
    assert_eq!(l.tracked_keys(), 2);
    assert!(matches!(l.check("a", ms(t0, 4)), Decision::Deny { .. })); // a kept its state
    assert_eq!(l.check("b", ms(t0, 5)), Decision::Allow);              // b was forgotten
}
#[test] fn state_is_bounded() {
    let mut l = rl(8, 3, 1000); let t0 = Instant::now();
    for i in 0..1000u64 { let k = format!("k{i}"); assert_eq!(l.check(&k, ms(t0, i)), Decision::Allow); }
    assert_eq!(l.tracked_keys(), 8);
}
#[test] fn denied_does_not_extend_window() {
    let mut l = rl(8, 1, 1000); let t0 = Instant::now();
    assert_eq!(l.check("a", t0), Decision::Allow);
    for i in 1..10 { assert!(matches!(l.check("a", ms(t0, i * 100)), Decision::Deny { .. })); }
    assert_eq!(l.check("a", ms(t0, 1000)), Decision::Allow);
}
