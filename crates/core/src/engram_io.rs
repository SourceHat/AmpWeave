use rayon::{ThreadPool, ThreadPoolBuilder};
use std::{sync::OnceLock, thread};

pub(crate) fn readers() -> Option<&'static ThreadPool> {
    const IO_THREADS: usize = 4;
    static READERS: OnceLock<Option<ThreadPool>> = OnceLock::new();
    READERS
        .get_or_init(|| {
            let threads = thread::available_parallelism().ok()?.get().min(IO_THREADS);
            if threads == 1 {
                return None;
            }
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("ampweave-engram-{i}"))
                .build()
                .ok()
        })
        .as_ref()
}
