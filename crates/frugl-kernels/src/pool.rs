//! The threads that run the rows of large kernels.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Blocks of rows per thread. More blocks than threads keep every thread
/// busy when some run slower.
const BLOCKS_PER_THREAD: usize = 4;

/// Polls before a thread stops spinning. Kernels often run back to back and
/// waking a sleeping thread takes longer than many of them.
const SPIN: usize = 20_000;

type Rows<'a> = &'a (dyn Fn(usize, usize) + Sync);

/// What a job runs: its rows, their number and that of its blocks.
struct Job {
    rows: Rows<'static>,
    count: usize,
    blocks: usize,
}

#[derive(Default)]
struct Shared {
    /// `None` once the pool ends.
    job: Mutex<Option<Arc<Job>>>,
    wake: Condvar,
    /// The number of the job in the high 32 bits and the blocks that no
    /// thread took yet in the low ones, so that a thread only takes a block
    /// of the job it has seen.
    next: AtomicU64,
    finished: AtomicUsize,
}

impl Shared {
    /// Runs blocks of the job `number` until none are left.
    fn work(&self, job: &Job, number: u64) {
        let mut v = self.next.load(Ordering::Acquire);
        while v >> 32 == number && v as u32 != 0 {
            let (taken, seen) = (Ordering::AcqRel, Ordering::Acquire);
            if let Err(now) = (self.next).compare_exchange_weak(v, v - 1, taken, seen) {
                v = now;
                continue;
            }
            let i = v as u32 as usize - 1;
            // The caller waits for every block, so a panic here must not
            // leave one unfinished.
            let guard = AbortOnPanic;
            (job.rows)(job.count * i / job.blocks, job.count * (i + 1) / job.blocks);
            std::mem::forget(guard);
            self.finished.fetch_add(1, Ordering::Release);
            v = self.next.load(Ordering::Acquire);
        }
    }

    fn worker(&self) {
        let mut seen = 0;
        loop {
            let changed = |_: &usize| self.next.load(Ordering::Acquire) >> 32 != seen;
            if !(0..SPIN).any(|i| {
                std::hint::spin_loop();
                changed(&i)
            }) {
                let mut job = self.job.lock().unwrap();
                while !changed(&0) {
                    job = self.wake.wait(job).unwrap();
                }
            }
            // The number and the job change together under the lock.
            let (job, number) = {
                let job = self.job.lock().unwrap();
                (job.clone(), self.next.load(Ordering::Acquire) >> 32)
            };
            seen = number;
            let Some(job) = job else {
                return;
            };
            self.work(&job, number);
        }
    }

    /// Makes `job` the next one and gives its number.
    fn publish(&self, job: Option<Arc<Job>>) -> u64 {
        let blocks = job.as_ref().map_or(0, |j| j.blocks as u64);
        let mut slot = self.job.lock().unwrap();
        let number = ((self.next.load(Ordering::Relaxed) >> 32) + 1) & 0xffff_ffff;
        *slot = job;
        self.finished.store(0, Ordering::Relaxed);
        self.next.store(number << 32 | blocks, Ordering::Release);
        self.wake.notify_all();
        number
    }
}

struct AbortOnPanic;

impl Drop for AbortOnPanic {
    fn drop(&mut self) {
        std::process::abort();
    }
}

/// A caller and `threads - 1` workers, which start with the first job.
pub struct Pool {
    threads: usize,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        Pool {
            threads: threads.max(1),
            shared: Arc::default(),
            workers: Vec::new(),
        }
    }

    /// Calls `rows` with ranges that make up `0..count`, at the same time.
    pub fn run(&mut self, count: usize, rows: Rows<'_>) {
        while self.workers.len() + 1 < self.threads {
            let shared = Arc::clone(&self.shared);
            let worker = std::thread::Builder::new().spawn(move || shared.worker());
            match worker {
                Ok(w) => self.workers.push(w),
                Err(_) => self.threads = self.workers.len() + 1,
            }
        }
        if self.threads == 1 || count < 2 {
            return rows(0, count);
        }
        let blocks = count.min(self.threads * BLOCKS_PER_THREAD);
        // SAFETY: only the lifetime changes. A worker calls `rows` only for a
        // block that it took. This function returns after all blocks are
        // finished and no thread can take one again.
        let rows = unsafe { std::mem::transmute::<Rows<'_>, Rows<'static>>(rows) };
        let job = Arc::new(Job {
            rows,
            count,
            blocks,
        });
        let number = self.shared.publish(Some(Arc::clone(&job)));
        self.shared.work(&job, number);
        let mut polls = 0;
        while self.shared.finished.load(Ordering::Acquire) < blocks {
            match polls < SPIN {
                true => std::hint::spin_loop(),
                false => std::thread::yield_now(),
            }
            polls += 1;
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.publish(None);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_runs_once_on_any_number_of_threads() {
        for threads in [1, 2, 5] {
            let mut pool = Pool::new(threads);
            for count in [0, 1, 3, 100, 1000].repeat(20) {
                let seen: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
                pool.run(count, &|lo, hi| {
                    for s in &seen[lo..hi] {
                        s.fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(seen.iter().all(|s| s.load(Ordering::Relaxed) == 1));
            }
        }
    }
    /// A worker that sees a job only when the pool already ends has to end
    /// too. The caller often finishes a job of one row before a worker wakes.
    #[test]
    fn a_pool_ends_while_its_workers_wake() {
        let (done, all) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for _ in 0..3000 {
                Pool::new(4).run(2, &|_, _| {});
            }
            done.send(())
        });
        let wait = std::time::Duration::from_secs(60);
        assert!(all.recv_timeout(wait).is_ok(), "a worker never ended");
    }
}
