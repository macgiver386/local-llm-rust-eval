use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::thread;

pub fn run_bounded<T, R, E, F>(items: Vec<T>, workers: NonZeroUsize, f: F) -> Result<Vec<R>, E>
where
    T: Send,
    R: Send,
    E: Send,
    F: Fn(T) -> Result<R, E> + Sync + Send,
{
    let n = items.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let queue: Mutex<VecDeque<(usize, T)>> = Mutex::new(VecDeque::with_capacity(n));
    for (i, item) in items.into_iter().enumerate() {
        queue.lock().expect("queue mutex not poisoned").push_back((i, item));
    }

    let results: Vec<Mutex<Option<Result<R, E>>>> = (0..n)
        .map(|_| Mutex::new(None))
        .collect();

    thread::scope(|s| {
        for _ in 0..workers.get() {
            let queue = &queue;
            let results = &results;

            s.spawn(move || {
                loop {
                    let (idx, item) = {
                        let mut q = queue.lock().expect("queue mutex not poisoned");
                        match q.pop_front() {
                            Some(val) => val,
                            None => break,
                        }
                    };

                    let result = f(item);
                    results[idx].lock().expect("results mutex not poisoned").replace(result);
                }
            });
        }
    });

    let mut errors: Vec<(usize, E)> = Vec::new();
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let mut result_guard = results[i].lock().expect("results mutex not poisoned");
        match result_guard.take() {
            Some(Ok(r)) => out.push(r),
            Some(Err(e)) => errors.push((i, e)),
            None => unreachable!("all items should be processed"),
        }
    }

    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors[0].1)
    }
}
