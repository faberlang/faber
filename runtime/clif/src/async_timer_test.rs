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
