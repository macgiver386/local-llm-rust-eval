use super::*;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
fn nz(n: usize) -> NonZeroUsize { NonZeroUsize::new(n).unwrap() }
#[test] fn preserves_order() {
    let items: Vec<u64> = (0..24).collect();
    let r: Result<Vec<u64>, ()> = run_bounded(items, nz(4), |x| { std::thread::sleep(Duration::from_millis((24 - x) * 2)); Ok(x * 10) });
    assert_eq!(r, Ok((0..24).map(|x| x * 10).collect()));
}
#[test] fn respects_cap_and_is_parallel() {
    let cur = AtomicUsize::new(0); let max = AtomicUsize::new(0);
    let r: Result<Vec<()>, ()> = run_bounded((0..16).collect::<Vec<u32>>(), nz(4), |_| {
        let c = cur.fetch_add(1, Ordering::SeqCst) + 1; max.fetch_max(c, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(30)); cur.fetch_sub(1, Ordering::SeqCst); Ok(()) });
    assert!(r.is_ok());
    let m = max.load(Ordering::SeqCst); assert!(m <= 4, "max {m}"); assert!(m >= 2, "not parallel: {m}");
}
#[test] fn single_worker_sequential() {
    let cur = AtomicUsize::new(0); let max = AtomicUsize::new(0);
    let _: Result<Vec<()>, ()> = run_bounded((0..6).collect::<Vec<u32>>(), nz(1), |_| {
        let c = cur.fetch_add(1, Ordering::SeqCst) + 1; max.fetch_max(c, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(5)); cur.fetch_sub(1, Ordering::SeqCst); Ok(()) });
    assert_eq!(max.load(Ordering::SeqCst), 1);
}
#[test] fn lowest_index_error_and_all_processed() {
    let n = AtomicUsize::new(0);
    let r: Result<Vec<u32>, u32> = run_bounded((0..20).collect::<Vec<u32>>(), nz(3), |x| {
        n.fetch_add(1, Ordering::SeqCst);
        if x == 7 { return Err(7); }
        if x == 3 { std::thread::sleep(Duration::from_millis(40)); return Err(3); }
        Ok(x) });
    assert_eq!(r, Err(3)); assert_eq!(n.load(Ordering::SeqCst), 20);
}
#[test] fn empty_input() { let r: Result<Vec<u8>, ()> = run_bounded(Vec::<u8>::new(), nz(4), Ok); assert_eq!(r, Ok(vec![])); }
#[test] fn more_workers_than_items() { let r: Result<Vec<u8>, ()> = run_bounded(vec![1u8, 2], nz(16), |x| Ok(x + 1)); assert_eq!(r, Ok(vec![2, 3])); }
#[test] fn non_clone_items() {
    let items: Vec<String> = (0..10).map(|i| i.to_string()).collect();
    let r: Result<Vec<usize>, ()> = run_bounded(items, nz(3), |s| Ok(s.len())); assert_eq!(r.map(|v| v.len()), Ok(10));
}
