use std::num::{NonZeroU32, NonZeroUsize};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    InvalidAvailableParallelism,
    ExceedsDeploymentMaximum,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    Pool,
    Window { index: usize, error: E },
}

pub fn effective_workers(
    maximum: NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }
    if requested == 0 {
        let result = available.min(maximum.get() as usize);
        Ok(NonZeroUsize::new(result).unwrap())
    } else if requested > maximum.get() {
        Err(WorkerSelectionError::ExceedsDeploymentMaximum)
    } else {
        Ok(NonZeroUsize::new(requested as usize).unwrap())
    }
}

pub fn run_windowed<T, R, E, F, G>(
    items: &[T],
    workers: NonZeroUsize,
    work: F,
    mut accept: G,
) -> Result<usize, PoolRunError<E>>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync + Send,
    G: FnMut(usize, Vec<R>) -> Result<(), E>,
{
    if items.is_empty() {
        return Ok(0);
    }

    let workers_count = workers.get();
    let builder = rayon::ThreadPoolBuilder::new()
        .num_threads(workers_count)
        .thread_name(|i| format!("evalpool-{}", i));
    let pool = builder.build().map_err(|_| PoolRunError::Pool)?;

    let windows = items.chunks(workers_count);

    for (window_index, window) in windows.enumerate() {
        let results: Vec<R> = pool.install(|| {
            window.par_iter().map(|item| work(item)).collect()
        });
        accept(window_index, results).map_err(|e| PoolRunError::Window {
            index: window_index,
            error: e,
        })?;
    }

    Ok(windows.len())
}
