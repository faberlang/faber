use super::*;
use crate::async_timer::{Completion, TimerJobs};

struct Env {
    delay: i64,
    cancelled: bool,
    complete: bool,
}

unsafe extern "C" fn inner(env: *mut c_void) -> i64 {
    let env = unsafe { &mut *env.cast::<Env>() };
    if unsafe { suspend(env.delay) } < 0 {
        env.cancelled = true;
        return -1;
    }
    if unsafe { suspend(1) } < 0 {
        env.cancelled = true;
        return -1;
    }
    0
}

unsafe extern "C" fn outer(env: *mut c_void) -> i64 {
    if unsafe { inner(env) } != 0 {
        return -1;
    }
    unsafe {
        (*env.cast::<Env>()).complete = true;
    }
    0
}

#[test]
fn nested_fibers_overtake_and_cancel_without_threads() {
    let long_arena = Arena::new();
    let short_arena = Arena::new();
    let mut long = Env {
        delay: 200,
        cancelled: false,
        complete: false,
    };
    let mut short = Env {
        delay: 1,
        cancelled: false,
        complete: false,
    };
    let mut long_fiber =
        unsafe { Fiber::new(&long_arena, outer, ptr::from_mut(&mut long).cast()) }.unwrap();
    let mut short_fiber =
        unsafe { Fiber::new(&short_arena, outer, ptr::from_mut(&mut short).cast()) }.unwrap();
    let mut jobs = unsafe { TimerJobs::new(ptr::null(), 2) };
    let (long_id, _) =
        unsafe { jobs.submit(Fiber::step, ptr::from_mut(&mut long_fiber).cast()) }.unwrap();
    let (short_id, _) =
        unsafe { jobs.submit(Fiber::step, ptr::from_mut(&mut short_fiber).cast()) }.unwrap();
    assert_eq!(jobs.next().unwrap(), None);
    assert_eq!(
        jobs.next().unwrap(),
        Some(Completion {
            id: short_id,
            result: Ok(())
        })
    );
    assert!(short.complete);
    assert!(!long.complete);
    assert!(jobs.cancel(long_id));
    assert!(long.cancelled);
    assert!(!long.complete);
    assert_eq!(long_arena.call_depth.get(), 0);
    assert_eq!(short_arena.call_depth.get(), 0);
}

#[test]
fn abandonable_fiber_discards_suspended_stack() {
    let arena = Arena::new();
    let mut env = Env {
        delay: 200,
        cancelled: false,
        complete: false,
    };
    let mut fiber =
        unsafe { Fiber::new_abandonable(&arena, outer, ptr::from_mut(&mut env).cast()) }.unwrap();
    let mut jobs = unsafe { TimerJobs::new(ptr::null(), 1) };
    let (id, _) = unsafe { jobs.submit(Fiber::step, ptr::from_mut(&mut fiber).cast()) }.unwrap();
    assert!(jobs.cancel(id));
    assert!(!env.cancelled);
    assert!(!env.complete);
    assert_eq!(arena.call_depth.get(), 0);
    assert_eq!(__faber_clif_v1_async_timer_suspend(&arena, 1), 0);
}

struct DrainEnv {
    root: *const Arena,
    delay: i64,
    handle: i64,
    done: bool,
}
unsafe extern "C" fn drain_job(raw: *mut c_void) -> i64 {
    let env = unsafe { &mut *raw.cast::<DrainEnv>() };
    let route = b"tempus:dormiet";
    env.handle = unsafe {
        crate::sermo::__faber_clif_v1_sermo_open(env.root, route.as_ptr(), route.len() as i64)
    };
    crate::sermo::__faber_clif_v1_sermo_set_opener_i64(env.root, env.handle, env.delay);
    crate::sermo::__faber_clif_v1_async_timer_drain(env.root, env.handle);
    assert_eq!(
        crate::sermo::__faber_clif_v1_sermo_failed(env.root, env.handle),
        0
    );
    crate::sermo::__faber_clif_v1_sermo_release(env.root, env.handle);
    env.done = true;
    0
}

#[test]
fn timer_drain_cancels_and_tombstones_arena_handle() {
    let arena = Box::new(Arena::new());
    let mut env = DrainEnv {
        root: &*arena,
        delay: 200,
        handle: 0,
        done: false,
    };
    let mut fiber =
        unsafe { Fiber::new_abandonable(env.root, drain_job, ptr::from_mut(&mut env).cast()) }
            .unwrap();
    let mut jobs = unsafe { TimerJobs::new(ptr::null(), 1) };
    let (id, completion) =
        unsafe { jobs.submit(Fiber::step, ptr::from_mut(&mut fiber).cast()) }.unwrap();
    assert_eq!(completion, None);
    assert!(env.handle > 0);
    assert!(jobs.cancel(id));
    assert!(!env.done);
    let handle = env.handle;
    drop(fiber);
    drop(arena);
    assert_eq!(
        crate::sermo::__faber_clif_v1_sermo_failed(ptr::null(), handle),
        1
    );
}

#[test]
fn timer_drain_falls_back_for_negative_delay() {
    let arena = Arena::new();
    let route = b"faber:clock/dormiet";
    let handle = unsafe {
        crate::sermo::__faber_clif_v1_sermo_open(&arena, route.as_ptr(), route.len() as i64)
    };
    crate::sermo::__faber_clif_v1_sermo_set_opener_i64(&arena, handle, -1);
    crate::sermo::__faber_clif_v1_async_timer_drain(&arena, handle);
    assert_eq!(
        crate::sermo::__faber_clif_v1_sermo_failed(&arena, handle),
        1
    );
    crate::sermo::__faber_clif_v1_sermo_release(&arena, handle);
}
