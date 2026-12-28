//! Single-owner timer loop. Run each admitted job to its first suspension,
//! then resume only the job owning the earliest due timer. The admission
//! window bounds parked tasks. Each slot has only one outstanding timer.
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    time::{Duration, Instant},
};

pub trait Job {
    fn new(id: usize, ms: u64) -> Self;
    // Each Pending owns one timer and its completion path.
    fn step(&mut self) -> Option<u64>;
}
pub fn drive<J: Job>(n: usize, window: usize, delay: u64) {
    assert!(n > 0 && window > 0 && delay >= 2);
    let limit = window.min(n);
    let start = Instant::now();
    let mut slots: Vec<Option<(usize, J, u8)>> = (0..limit).map(|_| None).collect();
    let mut timers = BinaryHeap::<Reverse<(Instant, usize)>>::with_capacity(limit);
    let mut next = 0;
    let mut completed = 0;
    let mut peak = 0;
    let mut first = None;
    let mut late = Vec::with_capacity(2 * n);
    let mut sleeps = 0;
    let mut free = Some(0);
    let mut parked_at = None;
    loop {
        let slot = if let Some(slot) = free.take() {
            let ms = if next % 2 == 0 { delay } else { 1 };
            slots[slot] = Some((next, J::new(next, ms), 0));
            next += 1;
            slot
        } else if let Some(Reverse((deadline, slot))) = timers.pop() {
            while let Some(left) = deadline.checked_duration_since(Instant::now()) {
                sleeps += 1;
                std::thread::sleep(left);
            }
            late.push(Instant::now().duration_since(deadline).as_micros() as u64);
            slot
        } else {
            break;
        };
        let (id, job, phase) = slots[slot].as_mut().unwrap();
        if let Some(ms) = job.step() {
            assert!(*phase < 2);
            let expected = if *phase == 0 && *id % 2 == 0 {
                delay
            } else {
                1
            };
            assert_eq!(ms, expected);
            *phase += 1;
            timers.push(Reverse((Instant::now() + Duration::from_millis(ms), slot)));
            peak = peak.max(timers.len());
            if next < limit {
                free = Some(next);
            } else if parked_at.is_none() {
                parked_at = Some(start.elapsed());
            }
        } else {
            assert_eq!(*phase, 2);
            first.get_or_insert((*id, start.elapsed()));
            completed += 1;
            slots[slot] = None;
            if next < n {
                free = Some(slot);
            }
        }
    }
    let elapsed = start.elapsed();
    assert_eq!((completed, peak, late.len()), (n, limit, 2 * n));
    let (first_id, first_time) = first.unwrap();
    if n == 2 && limit == 2 && delay >= 50 {
        assert_eq!(first_id, 1);
    }
    late.sort_unstable();
    eprintln!(
        "jobs={n} window={limit} delay_ms={delay} completed={completed} timers={} peak={peak} fill_us={} first_id={first_id} first_us={} sleeps={sleeps} late_us_p50={} late_us_p99={} late_us_max={} elapsed_us={}",
        late.len(),
        parked_at.unwrap().as_micros(),
        first_time.as_micros(),
        late[late.len() / 2],
        late[late.len() * 99 / 100],
        late.last().unwrap(),
        elapsed.as_micros()
    );
}
