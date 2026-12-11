use super::*;
use std::num::NonZeroU32;
use std::sync::{Arc, Barrier};
use std::time::Duration;

fn nz(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn basic_lease_and_busy_and_invalid() {
    let pool = LeasePool::new(nz(4));
    assert_eq!(pool.capacity(), 4);
    assert_eq!(pool.in_use(), 0);

    assert_eq!(
        pool.run_with_lease(0, || 1).await,
        Err(PoolError::InvalidUnits)
    );
    assert_eq!(
        pool.run_with_lease(5, || 1).await,
        Err(PoolError::InvalidUnits)
    );

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let p2 = pool.clone();
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);

    let handle = tokio::spawn(async move {
        p2.run_with_lease(3, move || {
            e2.wait();
            r2.wait();
            42
        })
        .await
    });

    tokio::task::spawn_blocking(move || entered.wait())
        .await
        .unwrap();

    assert_eq!(pool.in_use(), 3);
    assert_eq!(pool.run_with_lease(2, || 0).await, Err(PoolError::Busy));
    assert_eq!(pool.run_with_lease(1, || 7).await, Ok(7));

    tokio::task::spawn_blocking(move || release.wait())
        .await
        .unwrap();

    assert_eq!(handle.await.unwrap(), Ok(42));
    assert_eq!(pool.in_use(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn panic_releases_units() {
    let pool = LeasePool::new(nz(2));
    let res: Result<(), PoolError> = pool
        .run_with_lease(2, || {
            panic!("boom");
        })
        .await;
    assert_eq!(res, Err(PoolError::TaskPanicked));
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.run_with_lease(2, || 99).await, Ok(99));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn close_rejects_new_and_is_idempotent() {
    let pool = LeasePool::new(nz(2));
    pool.close();
    pool.close();
    // Closed checked before InvalidUnits
    assert_eq!(pool.run_with_lease(0, || 1).await, Err(PoolError::Closed));
    assert_eq!(pool.run_with_lease(1, || 1).await, Err(PoolError::Closed));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_caller_keeps_units_until_blocking_work_ends() {
    let pool = LeasePool::new(nz(2));
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let finished = Arc::new(Barrier::new(2));

    let p2 = pool.clone();
    let e2 = Arc::clone(&entered);
    let r2 = Arc::clone(&release);
    let f2 = Arc::clone(&finished);

    let caller = tokio::spawn(async move {
        let _ = p2
            .run_with_lease(2, move || {
                e2.wait();
                r2.wait();
                f2.wait();
                123
            })
            .await;
    });

    tokio::task::spawn_blocking(move || entered.wait())
        .await
        .unwrap();

    // Cancel the caller while blocking work is still running!
    caller.abort();
    let _ = caller.await;
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Units MUST still be held!
    assert_eq!(pool.in_use(), 2);
    assert_eq!(pool.run_with_lease(1, || 1).await, Err(PoolError::Busy));

    // Now let blocking work finish
    tokio::task::spawn_blocking(move || {
        release.wait();
        finished.wait();
    })
    .await
    .unwrap();

    // Wait briefly for permit drop on blocking thread
    for _ in 0..20 {
        if pool.in_use() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.run_with_lease(2, || 5).await, Ok(5));
}
