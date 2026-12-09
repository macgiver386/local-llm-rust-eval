use super::*;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn ex(c: u32, a: u32) -> Arc<BoundedExecutor> { Arc::new(BoundedExecutor::new(NonZeroU32::new(c).unwrap(), NonZeroU32::new(a).unwrap())) }
fn gate() -> Arc<AtomicBool> { Arc::new(AtomicBool::new(false)) }
// Blocks until released; self-releases after 3 s so a wrong implementation fails instead of hanging the runtime.
fn hold(g: Arc<AtomicBool>) -> impl FnOnce() -> u32 + Send + 'static { move || { let t = Instant::now(); while !g.load(Ordering::SeqCst) && t.elapsed() < Duration::from_secs(3) { std::thread::sleep(Duration::from_millis(2)); } 7 } }
async fn until(mut f: impl FnMut() -> bool) { let t = Instant::now(); while !f() { assert!(t.elapsed() < Duration::from_secs(5), "condition never reached"); tokio::time::sleep(Duration::from_millis(2)).await; } }
fn assert_send<T: Send>(_: &T) {}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn runs_work() { let e = ex(2, 4); assert_eq!(e.in_flight(), 0); assert_eq!(e.run(|| 2 + 2).await, Ok(4)); assert_eq!(e.in_flight(), 0); }

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn future_is_send() { let e = ex(1, 1); let f = e.run(|| 1u8); assert_send(&f); assert_eq!(f.await, Ok(1)); }

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admission_is_non_waiting() {
    let e = ex(1, 2); let g = gate();
    let a = { let e = e.clone(); let w = hold(g.clone()); tokio::spawn(async move { e.run(w).await }) };
    let b = { let e = e.clone(); let w = hold(g.clone()); tokio::spawn(async move { e.run(w).await }) };
    until(|| e.in_flight() == 2).await;
    let third = tokio::time::timeout(Duration::from_millis(500), e.run(|| 0u32)).await;
    assert_eq!(third.expect("admission must not wait"), Err(Refusal::AdmissionFull));
    g.store(true, Ordering::SeqCst);
    assert_eq!(a.await.unwrap(), Ok(7)); assert_eq!(b.await.unwrap(), Ok(7));
    assert_eq!(e.in_flight(), 0);
    assert_eq!(e.run(|| 1u32).await, Ok(1));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrency_bounded_and_parallel() {
    let e = ex(2, 16); let cur = Arc::new(AtomicUsize::new(0)); let max = Arc::new(AtomicUsize::new(0));
    let mut hs = Vec::new();
    for i in 0..8u32 {
        let (e, cur, max) = (e.clone(), cur.clone(), max.clone());
        hs.push(tokio::spawn(async move { e.run(move || { let c = cur.fetch_add(1, Ordering::SeqCst) + 1; max.fetch_max(c, Ordering::SeqCst); std::thread::sleep(Duration::from_millis(30)); cur.fetch_sub(1, Ordering::SeqCst); i }).await }));
    }
    for (i, h) in hs.into_iter().enumerate() { assert_eq!(h.await.unwrap(), Ok(i as u32)); }
    assert_eq!(max.load(Ordering::SeqCst), 2);
    assert_eq!(e.in_flight(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn work_never_blocks_the_async_thread() {
    let e = ex(1, 2);
    let t = Instant::now();
    let h = { let e = e.clone(); tokio::spawn(async move { e.run(|| { std::thread::sleep(Duration::from_millis(400)); 3u8 }).await }) };
    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(t.elapsed() < Duration::from_millis(250), "work ran on the async worker thread");
    assert_eq!(h.await.unwrap(), Ok(3));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn close_refuses_waiting_and_later_calls() {
    let e = ex(1, 3); let g = gate();
    let first = { let e = e.clone(); let w = hold(g.clone()); tokio::spawn(async move { e.run(w).await }) };
    until(|| e.in_flight() == 1).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    let waiting = { let e = e.clone(); tokio::spawn(async move { e.run(|| 9u32).await }) };
    until(|| e.in_flight() == 2).await;
    e.close();
    let w = tokio::time::timeout(Duration::from_secs(2), waiting).await.expect("waiter not woken by close").unwrap();
    assert_eq!(w, Err(Refusal::Closed));
    assert_eq!(e.run(|| 1u32).await, Err(Refusal::Closed));
    g.store(true, Ordering::SeqCst);
    assert_eq!(first.await.unwrap(), Ok(7));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn panic_is_failed_and_releases_permits() {
    let e = ex(1, 1);
    let r = e.run(|| -> u32 { panic!("boom") }).await;
    assert_eq!(r, Err(Refusal::Failed));
    assert_eq!(e.in_flight(), 0);
    assert_eq!(e.run(|| 5u32).await, Ok(5));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_waiter_releases_admission() {
    let e = ex(1, 2); let g = gate();
    let first = { let e = e.clone(); let w = hold(g.clone()); tokio::spawn(async move { e.run(w).await }) };
    until(|| e.in_flight() == 1).await;
    tokio::time::sleep(Duration::from_millis(20)).await;
    let r = tokio::time::timeout(Duration::from_millis(50), e.run(|| 1u32)).await;
    assert!(r.is_err(), "second call should still be waiting");
    assert_eq!(e.in_flight(), 1);
    g.store(true, Ordering::SeqCst);
    assert_eq!(first.await.unwrap(), Ok(7));
    assert_eq!(e.in_flight(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_caller_keeps_permits_until_work_ends() {
    let e = ex(1, 1); let g = gate();
    let h = { let e = e.clone(); let w = hold(g.clone()); tokio::spawn(async move { e.run(w).await }) };
    until(|| e.in_flight() == 1).await;
    tokio::time::sleep(Duration::from_millis(30)).await;
    h.abort();
    let _ = h.await;
    assert_eq!(e.in_flight(), 1, "permits released while the work is still running");
    assert_eq!(e.run(|| 1u32).await, Err(Refusal::AdmissionFull));
    g.store(true, Ordering::SeqCst);
    until(|| e.in_flight() == 0).await;
    assert_eq!(e.run(|| 2u32).await, Ok(2));
}
