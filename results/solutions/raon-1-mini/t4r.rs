use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerSelectionError {
    InvalidAvailableParallelism,
    ExceedsDeploymentMaximum,
}

pub fn effective_workers(
    maximum: NonZeroU32,
    requested: u32,
    available: usize,
) -> Result<NonZeroUsize, WorkerSelectionError> {
    if available == 0 {
        return Err(WorkerSelectionError::InvalidAvailableParallelism);
    }

    let maximum = maximum.get();

    let available_as_u32 = if available >= u32::MAX as usize {
        u32::MAX
    } else {
        available as u32
    };

    if requested == 0 {
        let selected = available_as_u32.min(maximum);
        NonZeroUsize::new(selected as usize)
            .ok_or(WorkerSelectionError::InvalidAvailableParallelism)
    } else if requested > maximum {
        Err(WorkerSelectionError::ExceedsDeploymentMaximum)
    } else {
        let selected = available_as_u32.min(requested);
        NonZeroUsize::new(selected as usize)
            .ok_or(WorkerSelectionError::InvalidAvailableParallelism)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum PoolRunError<E> {
    Pool,
    Window {
        index: usize,
        error: E,
    },
}

static NEXT_POOL_INDEX: AtomicUsize = AtomicUsize::new(0);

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

    let pool_index = NEXT_POOL_INDEX.fetch_add(1, Ordering::Relaxed);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.get())
        .thread_name(move |_| format!("evalpool-{pool_index}"))
        .build()
        .map_err(|_| PoolRunError::Pool)?;

    let total = items.len();
    let mut window_count = 0usize;
    let mut start = 0usize;
    let chunk_size = workers.get();

    while start < total {
        let end = (start + chunk_size).min(total);
        let window = &items[start..end];

        let outcomes = pool.install(|| window.par_iter().map(|item| work(item)).collect::<Vec<R>>());

        if let Err(error) = accept(window_count, outcomes) {
            return Err(PoolRunError::Window {
                index: window_count,
                error,
            });
        }

        window_count += 1;
        start = end;
    }

    Ok(window_count)
}
