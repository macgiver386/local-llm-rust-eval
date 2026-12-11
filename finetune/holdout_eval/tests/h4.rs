use super::*;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Barrier;
use std::time::Duration;

fn nz(v: usize) -> NonZeroUsize {
    NonZeroUsize::new(v).unwrap()
}

struct NonClone(usize);

#[test]
fn empty_input() {
    let res: Result<Vec<usize>, &'static str> =
        filter_map_bounded(Vec::<NonClone>::new(), nz(4), |_| Ok(Some(1)));
    assert_eq!(res, Ok(Vec::new()));
}

#[test]
fn preserves_order_and_drops_nones() {
    let items: Vec<NonClone> = (0..20).map(NonClone).collect();
    let res: Result<Vec<usize>, ()> = filter_map_bounded(items, nz(4), |x| {
        if x.0 % 2 == 0 {
            Ok(Some(x.0 * 10))
        } else {
            Ok(None)
        }
    });
    let expected: Vec<usize> = (0..20).filter(|x| x % 2 == 0).map(|x| x * 10).collect();
    assert_eq!(res, Ok(expected));
}

#[test]
fn runs_in_parallel_and_respects_worker_cap() {
    let barrier = Barrier::new(3);
    let in_flight = AtomicUsize::new(0);
    let max_seen = AtomicUsize::new(0);

    let items: Vec<NonClone> = (0..9).map(NonClone).collect();
    let res: Result<Vec<usize>, ()> = filter_map_bounded(items, nz(3), |x| {
        let cur = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        max_seen.fetch_max(cur, Ordering::SeqCst);
        if x.0 < 3 {
            barrier.wait();
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
        in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(Some(x.0))
    });
    assert_eq!(res, Ok((0..9).collect()));
    assert!(max_seen.load(Ordering::SeqCst) >= 3);
    assert!(max_seen.load(Ordering::SeqCst) <= 3);
}

#[test]
fn fail_fast_and_lowest_index_error() {
    let started = AtomicUsize::new(0);
    let items: Vec<NonClone> = (0..50).map(NonClone).collect();
    let res: Result<Vec<usize>, usize> = filter_map_bounded(items, nz(2), |x| {
        started.fetch_add(1, Ordering::SeqCst);
        match x.0 {
            0 => {
                std::thread::sleep(Duration::from_millis(25));
                Err(100)
            }
            1 => Err(200),
            _ => {
                std::thread::sleep(Duration::from_millis(10));
                Ok(Some(x.0))
            }
        }
    });
    // Both 0 and 1 failed; lowest index is 0 -> Err(100)
    assert_eq!(res, Err(100));
    // Fail-fast: should NOT have processed all 50 items
    assert!(started.load(Ordering::SeqCst) < 20);
}
