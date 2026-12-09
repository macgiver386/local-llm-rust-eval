pub fn run_bounded<T, R, E, F>(items: Vec<T>, workers: std::num::NonZeroUsize, f: F) -> Result<Vec<R>, E>
where
    T: Send,
    R: Send,
    E: Send,
    F: Fn(T) -> Result<R, E> + Sync,
{
    let total = items.len();
    if total == 0 {
        return Ok(Vec::new());
    }

    let worker_count = workers.get().min(total);

    let mut remaining = items;
    let mut chunks: Vec<(usize, Vec<T>)> = Vec::with_capacity(worker_count);
    let mut cursor = 0usize;

    for index in 0..worker_count {
        let take = total / worker_count + usize::from(index < total % worker_count);
        let chunk = remaining.drain(cursor..cursor + take).collect();
        chunks.push((cursor, chunk));
        cursor += take;
    }

    let results = std::sync::Mutex::new((0..total).map(|_| None::<R>).collect::<Vec<_>>());
    let errors = std::sync::Mutex::new((0..total).map(|_| None::<E>).collect::<Vec<_>>());
    let func = &f;

    std::thread::scope(|scope| {
        for (base, chunk) in chunks {
            let results = &results;
            let errors = &errors;
            let func = func;

            scope.spawn(move || {
                for (offset, item) in chunk.into_iter().enumerate() {
                    let index = base + offset;
                    match (*func)(item) {
                        Ok(value) => {
                            let mut guard = results.lock().unwrap();
                            guard[index] = Some(value);
                        }
                        Err(error) => {
                            let mut guard = errors.lock().unwrap();
                            guard[index] = Some(error);
                        }
                    }
                }
            });
        }
    });

    let recovered_errors = match errors.into_inner() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    };

    for error in recovered_errors {
        if let Some(error) = error {
            return Err(error);
        }
    }

    let recovered_results = match results.into_inner() {
        Ok(guard) => guard,
        Err(poison) => poison.into_inner(),
    };

    let mut output = Vec::with_capacity(total);
    for value in recovered_results {
        output.push(value.expect("every item must be recorded exactly once by run_bounded"));
    }

    Ok(output)
}
