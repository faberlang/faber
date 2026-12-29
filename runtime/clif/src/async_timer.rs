//! Explicit cooperative timer jobs for native hosts.
//!
//! This is a host building block, not automatic scheduling of Faber `await`.
//! Only stackless callbacks which yield timer delays are eligible. Each job
//! owns one timer at a time and runs on the scheduler's owning thread.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::time::{Duration, Instant};

use crate::{Arena, producer};

#[cfg(any(
    all(unix, any(target_arch = "x86_64", target_arch = "aarch64")),
    all(windows, target_arch = "x86_64")
))]
mod fiber;
#[cfg(not(any(
    all(unix, any(target_arch = "x86_64", target_arch = "aarch64")),
    all(windows, target_arch = "x86_64")
)))]
#[path = "async_timer/fiber_unsupported.rs"]
mod fiber;
#[cfg(all(
    test,
    any(
        all(unix, any(target_arch = "x86_64", target_arch = "aarch64")),
        all(windows, target_arch = "x86_64")
    )
))]
#[path = "async_timer/fiber_unsupported.rs"]
mod unsupported_test;
pub(crate) use fiber::is_abandonable;
pub use fiber::{__faber_clif_v1_async_timer_suspend, Fiber, suspend as suspend_fiber};

/// A completed job and its producer result.
#[derive(Debug, PartialEq, Eq)]
pub struct Completion {
    pub id: i64,
    pub result: Result<(), i64>,
}

/// Admission or timer protocol error.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Full,
    Unavailable,
    InvalidDelay,
}

/// Single-owner scheduler. Dropping it cancels every parked job.
pub struct TimerJobs {
    arena: *const Arena,
    limit: usize,
    active: HashSet<i64>,
    timers: BinaryHeap<Reverse<(Instant, i64)>>,
}

impl TimerJobs {
    /// The arena must outlive the scheduler and every admitted body.
    ///
    /// # Safety
    /// The arena and callback frames must remain valid until completion or
    /// cancellation, and the scheduler must stay on its creating thread. No
    /// concurrent run may reset the process-wide producer registry while this
    /// scheduler has active jobs.
    pub unsafe fn new(arena: *const Arena, limit: usize) -> Self {
        Self {
            arena,
            limit,
            active: HashSet::new(),
            timers: BinaryHeap::new(),
        }
    }

    /// Admit a cooperative body and run it until its first timer or completion.
    ///
    /// # Safety
    /// `body` and `env` must remain valid until completion or cancellation.
    /// The callback returns 1 with a nonnegative delay in milliseconds, 0 on
    /// completion, or -1 with an error payload. On a nonzero cancellation flag
    /// it must clean up its frame without further user effects.
    pub unsafe fn submit(
        &mut self,
        body: unsafe extern "C" fn(*mut u8, *mut i64, i8) -> i8,
        env: *mut u8,
    ) -> Result<(i64, Option<Completion>), Error> {
        if self.active.len() >= self.limit {
            return Err(Error::Full);
        }
        let id = unsafe {
            producer::__faber_clif_v1_producer_start_stackless(self.arena, Some(body), env)
        };
        if id == 0 {
            return Err(Error::Unavailable);
        }
        self.active.insert(id);
        self.step(id).map(|completion| (id, completion))
    }

    /// Wait for the earliest deadline and resume its owner once.
    pub fn next(&mut self) -> Result<Option<Completion>, Error> {
        let Some(Reverse((deadline, id))) = self.timers.pop() else {
            return Ok(None);
        };
        while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
            std::thread::sleep(remaining);
        }
        self.step(id)
    }

    /// Cancel an admitted job and remove its timer.
    pub fn cancel(&mut self, id: i64) -> bool {
        if !self.active.remove(&id) {
            return false;
        }
        self.timers.retain(|Reverse((_, timer_id))| *timer_id != id);
        unsafe { producer::__faber_clif_v1_producer_finish(self.arena, id) };
        true
    }

    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    fn step(&mut self, id: i64) -> Result<Option<Completion>, Error> {
        let mut value = 0;
        let status = unsafe { producer::__faber_clif_v1_producer_next(self.arena, id, &mut value) };
        match status {
            1 => {
                let deadline = u64::try_from(value)
                    .ok()
                    .and_then(|ms| Instant::now().checked_add(Duration::from_millis(ms)));
                if let Some(deadline) = deadline {
                    self.timers.push(Reverse((deadline, id)));
                    Ok(None)
                } else {
                    self.cancel(id);
                    Err(Error::InvalidDelay)
                }
            }
            _ => {
                self.active.remove(&id);
                Ok(Some(Completion {
                    id,
                    result: if status == 0 { Ok(()) } else { Err(value) },
                }))
            }
        }
    }
}

impl Drop for TimerJobs {
    fn drop(&mut self) {
        while let Some(id) = self.active.iter().next().copied() {
            self.cancel(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Job {
        delay: i64,
        phase: u8,
        completed: bool,
        cancelled: bool,
    }

    unsafe extern "C" fn job(env: *mut u8, output: *mut i64, cancel: i8) -> i8 {
        let job = unsafe { &mut *env.cast::<Job>() };
        if cancel != 0 {
            job.cancelled = true;
            return 0;
        }
        match job.phase {
            0 | 1 => {
                unsafe { *output = if job.phase == 0 { job.delay } else { 1 } };
                job.phase += 1;
                1
            }
            _ => {
                job.completed = true;
                0
            }
        }
    }

    #[test]
    fn timer_jobs_overtake_bound_and_cancel() {
        let mut long = Job {
            delay: 200,
            phase: 0,
            completed: false,
            cancelled: false,
        };
        let mut short = Job {
            delay: 1,
            phase: 0,
            completed: false,
            cancelled: false,
        };
        let mut scheduler = unsafe { TimerJobs::new(std::ptr::null(), 2) };
        let (long_id, first) =
            unsafe { scheduler.submit(job, std::ptr::from_mut(&mut long).cast()) }.unwrap();
        assert!(first.is_none());
        let (short_id, second) =
            unsafe { scheduler.submit(job, std::ptr::from_mut(&mut short).cast()) }.unwrap();
        assert!(second.is_none());
        assert_eq!(
            unsafe { scheduler.submit(job, std::ptr::null_mut()) },
            Err(Error::Full)
        );
        assert_eq!(scheduler.active_len(), 2);
        assert_eq!(scheduler.next().unwrap(), None);
        assert_eq!(
            scheduler.next().unwrap(),
            Some(Completion {
                id: short_id,
                result: Ok(())
            })
        );
        assert!(short.completed);
        assert!(!long.completed);
        assert!(scheduler.cancel(long_id));
        assert!(long.cancelled);
        assert_eq!(scheduler.active_len(), 0);
        assert_eq!(scheduler.next().unwrap(), None);
    }
}
