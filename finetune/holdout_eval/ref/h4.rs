use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub fn filter_map_bounded<T, R, E, F>(
    items: Vec<T>,
    workers: NonZeroUsize,
    f: F,
) -> Result<Vec<R>, E>
where
    T: Send,
    R: Send,
    E: Send,
    F: Fn(T) -> Result<Option<R>, E> + Sync,
{
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let thread_count = workers.get().min(items.len());
    let queue: Mutex<VecDeque<(usize, T)>> = Mutex::new(items.into_iter().enumerate().collect());
    let results: Mutex<Vec<(usize, R)>> = Mutex::new(Vec::new());
    let first_err: Mutex<Option<(usize, E)>> = Mutex::new(None);
    let stop = AtomicBool::new(false);

    std::thread::scope(|s| {
        for _ in 0..thread_count {
            s.spawn(|| loop {
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let next = {
                    let mut guard = queue.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pop_front()
                };
                let Some((idx, item)) = next else {
                    break;
                };
                match f(item) {
                    Ok(Some(val)) => {
                        let mut guard = results.lock().unwrap_or_else(|e| e.into_inner());
                        guard.push((idx, val));
                    }
                    Ok(None) => {}
                    Err(err) => {
                        stop.store(true, Ordering::Release);
                        let mut guard = first_err.lock().unwrap_or_else(|e| e.into_inner());
                        let replace = match guard.as_ref() {
                            None => true,
                            Some((prev_idx, _)) => idx < *prev_idx,
                        };
                        if replace {
                            *guard = Some((idx, err));
                        }
                    }
                }
            });
        }
    });

    if let Some((_, err)) = first_err.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }

    let mut out = results.into_inner().unwrap_or_else(|e| e.into_inner());
    out.sort_by_key(|(idx, _)| *idx);
    Ok(out.into_iter().map(|(_, v)| v).collect())
}
