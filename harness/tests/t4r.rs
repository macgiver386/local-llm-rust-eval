use super::*;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

fn nz(n: usize) -> NonZeroUsize { NonZeroUsize::new(n).unwrap() }
fn nz32(n: u32) -> NonZeroU32 { NonZeroU32::new(n).unwrap() }

#[test] fn sel_zero_available() { assert_eq!(effective_workers(nz32(4), 0, 0), Err(WorkerSelectionError::InvalidAvailableParallelism)); assert_eq!(effective_workers(nz32(4), 2, 0), Err(WorkerSelectionError::InvalidAvailableParallelism)); }
#[test] fn sel_auto_is_min() { assert_eq!(effective_workers(nz32(4), 0, 16), Ok(nz(4))); assert_eq!(effective_workers(nz32(8), 0, 3), Ok(nz(3))); assert_eq!(effective_workers(nz32(u32::MAX), 0, 5), Ok(nz(5))); }
#[test] fn sel_refuses_widening() { assert_eq!(effective_workers(nz32(4), 5, 64), Err(WorkerSelectionError::ExceedsDeploymentMaximum)); assert_eq!(effective_workers(nz32(4), u32::MAX, 64), Err(WorkerSelectionError::ExceedsDeploymentMaximum)); }
#[test] fn sel_explicit() { assert_eq!(effective_workers(nz32(4), 1, 64), Ok(nz(1))); assert_eq!(effective_workers(nz32(4), 4, 1), Ok(nz(4))); }

#[test] fn windows_in_order() {
    let items: Vec<u32> = (0..10).collect();
    let mut seen = Vec::new();
    let r = run_windowed(&items, nz(3), |x| x * 2, |i, v| { seen.push((i, v)); Ok::<(), ()>(()) });
    assert_eq!(r, Ok(4));
    assert_eq!(seen, vec![(0, vec![0, 2, 4]), (1, vec![6, 8, 10]), (2, vec![12, 14, 16]), (3, vec![18])]);
}
#[test] fn order_survives_completion_order() {
    let items: Vec<u64> = (0..8).collect();
    let mut all = Vec::new();
    let r = run_windowed(&items, nz(4), |x| { std::thread::sleep(Duration::from_millis(40 - 5 * *x % 40)); *x }, |_, v| { all.extend(v); Ok::<(), ()>(()) });
    assert_eq!(r, Ok(2));
    assert_eq!(all, items);
}
#[test] fn empty_input() {
    let items: Vec<u8> = Vec::new();
    let mut calls = 0;
    let r = run_windowed(&items, nz(2), |x| *x, |_, _| { calls += 1; Ok::<(), ()>(()) });
    assert_eq!(r, Ok(0)); assert_eq!(calls, 0);
}
#[test] fn refused_window_stops_later_windows() {
    let items: Vec<u32> = (0..12).collect();
    let worked = AtomicUsize::new(0);
    let mut accepted = Vec::new();
    let r = run_windowed(&items, nz(3), |x| { worked.fetch_add(1, Ordering::SeqCst); *x }, |i, v| { accepted.push(i); if i == 1 { Err("refused") } else { let _ = v; Ok(()) } });
    assert_eq!(r, Err(PoolRunError::Window { index: 1, error: "refused" }));
    assert_eq!(accepted, vec![0, 1]);
    assert_eq!(worked.load(Ordering::SeqCst), 6);
}
#[test] fn bounded_and_parallel() {
    let items: Vec<u32> = (0..12).collect();
    let cur = AtomicUsize::new(0); let max = AtomicUsize::new(0);
    let r = run_windowed(&items, nz(3), |_| { let c = cur.fetch_add(1, Ordering::SeqCst) + 1; max.fetch_max(c, Ordering::SeqCst); std::thread::sleep(Duration::from_millis(30)); cur.fetch_sub(1, Ordering::SeqCst); }, |_, v| { assert!(v.len() <= 3); Ok::<(), ()>(()) });
    assert_eq!(r, Ok(4));
    let m = max.load(Ordering::SeqCst);
    assert!(m <= 3, "max concurrency {m} > workers"); assert!(m >= 2, "never ran in parallel");
}
#[test] fn runs_on_dedicated_named_pool() {
    let items: Vec<u32> = (0..9).collect();
    let names = Mutex::new(std::collections::BTreeSet::new());
    let caller = std::thread::current().id();
    let accept_on_caller = Mutex::new(true);
    let r = run_windowed(&items, nz(3), |_| { std::thread::sleep(Duration::from_millis(10)); names.lock().unwrap().insert(std::thread::current().name().unwrap_or("").to_string()); }, |_, _| { if std::thread::current().id() != caller { *accept_on_caller.lock().unwrap() = false; } Ok::<(), ()>(()) });
    assert_eq!(r, Ok(3));
    let names = names.into_inner().unwrap();
    assert!(!names.is_empty() && names.len() <= 3, "{names:?}");
    assert!(names.iter().all(|n| n.starts_with("evalpool-")), "{names:?}");
    assert!(accept_on_caller.into_inner().unwrap());
}
#[test] fn single_worker_is_sequential() {
    let items: Vec<u32> = (0..5).collect();
    let mut sizes = Vec::new();
    let r = run_windowed(&items, nz(1), |x| x + 1, |_, v| { sizes.push(v); Ok::<(), ()>(()) });
    assert_eq!(r, Ok(5)); assert_eq!(sizes, vec![vec![1], vec![2], vec![3], vec![4], vec![5]]);
}
