//! Single-owner experiment. Swap only the CLIF producer module in the scratch archive.
//! No coroutine may migrate or outlive its Faber arena. Native Faber frames
//! must return via their cancellation branch, never by unwinding across C.
use super::Arena;
#[cfg(feature = "compact")]
#[path = "compact.rs"]
pub(crate) mod compact;
use corosensei::{Coroutine, CoroutineResult, Yielder, stack::DefaultStack};
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    ffi::c_void,
    ptr,
};
pub type ProducerFn = unsafe extern "C" fn(*mut c_void) -> i64;
type Task = Coroutine<bool, i64, Option<i64>>;
struct Stream {
    root: *const Arena,
    depth: usize,
    body: ProducerFn,
    env: *mut c_void,
    task: Option<Task>,
}
thread_local! {
    static LIVE: RefCell<HashMap<i64,Stream>>=RefCell::new(HashMap::new());
    static NEXT:Cell<i64>=const {Cell::new(1)};
    static EAGER:bool=std::env::var_os("SERMO_EAGER").is_some();
    static CURRENT:Cell<*const Yielder<bool,i64>>=const {Cell::new(ptr::null())};
    static ERROR:Cell<Option<i64>>=const {Cell::new(None)};
    static MAX_LIVE:Cell<usize>=const {Cell::new(0)};
    static MAX_PARKED:Cell<usize>=const {Cell::new(0)};
    static PARKED:Cell<usize>=const {Cell::new(0)};
    static YIELDS:Cell<usize>=const {Cell::new(0)};
}
fn put(id: i64, stream: Stream) {
    LIVE.with_borrow_mut(|live| {
        assert!(live.insert(id, stream).is_none());
        MAX_LIVE.set(MAX_LIVE.get().max(live.len()));
    });
}
impl Stream {
    fn allocate(&mut self) {
        let stack = DefaultStack::new(64 * 1024).expect("probe could not allocate fiber");
        let (body, env) = (self.body, self.env);
        self.task = Some(Coroutine::with_stack(stack, move |y, go: bool| {
            if !go {
                return None;
            }
            CURRENT.set(y);
            // SAFETY: the caller owns env and supplies a valid trampoline for the run.
            let result = unsafe { body(env) };
            ERROR.take().or_else(|| (result != 0).then_some(result))
        }));
    }
    fn resume(&mut self, keep: bool) -> CoroutineResult<i64, Option<i64>> {
        if self.task.is_none() {
            self.allocate();
        }
        let task = self.task.as_mut().unwrap();
        if task.started() {
            PARKED.set(PARKED.get() - 1);
        }
        // SAFETY: the run owns this root until all producers have returned.
        let depth = unsafe { &(*self.root).call_depth };
        let caller = depth.replace(self.depth);
        let previous = CURRENT.replace(ptr::null());
        let saved_error = ERROR.take();
        let result = task.resume(keep);
        if matches!(result, CoroutineResult::Yield(_)) {
            YIELDS.set(YIELDS.get() + 1);
            PARKED.set(PARKED.get() + 1);
            MAX_PARKED.set(MAX_PARKED.get().max(PARKED.get()));
        }
        ERROR.set(saved_error);
        CURRENT.set(previous);
        self.depth = depth.replace(caller);
        result
    }
    fn cancel(mut self) {
        if self.task.as_ref().is_some_and(|t| t.started() && !t.done()) {
            if let CoroutineResult::Yield(_) = self.resume(false) {
                // This would violate the producer ABI. Never force-unwind a C frame.
                std::process::abort();
            }
        }
    }
}
pub(crate) fn reset_producers() {
    #[cfg(feature = "compact")]
    compact::reset();
    let left = LIVE.with_borrow(HashMap::len);
    loop {
        let entries = LIVE.with_borrow_mut(std::mem::take);
        if entries.is_empty() {
            break;
        }
        for s in entries.into_values() {
            s.cancel();
        }
    }
    assert_eq!(PARKED.get(), 0);
    let high = MAX_LIVE.take();
    if high > 0 {
        eprintln!(
            "peak_handles={high} peak_parked={} yielded={} pending_at_reset={left}",
            MAX_PARKED.take(),
            YIELDS.take()
        );
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_start(
    root: *const Arena,
    body: Option<ProducerFn>,
    env: *mut c_void,
) -> i64 {
    let Some(body) = body else { return 0 };
    if root.is_null() {
        return 0;
    }
    let id = NEXT.get();
    let Some(next) = id.checked_add(1) else {
        return 0;
    };
    NEXT.set(next);
    let depth = unsafe { (*root).call_depth.get() };
    let mut stream = Stream {
        root,
        depth,
        body,
        env,
        task: None,
    };
    if EAGER.with(|e| *e) {
        stream.allocate();
    }
    put(id, stream);
    id
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_next(
    _: *const Arena,
    id: i64,
    out: *mut i64,
) -> i8 {
    #[cfg(feature = "compact")]
    if id < 0 {
        let item = compact::next(id);
        if !out.is_null() {
            unsafe { out.write(item.unwrap_or(0)) }
        }
        return i8::from(item.is_some());
    }
    // No borrow across switches. A producer may pull another producer.
    let stream = LIVE.with_borrow_mut(|live| live.remove(&id));
    let (status, value) = if let Some(mut stream) = stream {
        match stream.resume(true) {
            CoroutineResult::Yield(v) => {
                put(id, stream);
                (1, v)
            }
            CoroutineResult::Return(Some(e)) => (-1, e),
            CoroutineResult::Return(None) => (0, 0),
        }
    } else {
        (0, 0)
    };
    if !out.is_null() {
        unsafe { out.write(value) }
    }
    status
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_yield(_: *const Arena, value: i64) -> i8 {
    let y = CURRENT.get();
    if y.is_null() {
        return 0;
    }
    // SAFETY: only the executing coroutine has its yielder installed here.
    let err = ERROR.take();
    let keep = unsafe { (*y).suspend(value) };
    CURRENT.set(y);
    ERROR.set(err);
    if keep { 1 } else { -1 }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_fail(_: *const Arena, value: i64) {
    if !CURRENT.get().is_null() {
        ERROR.set(Some(value));
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_producer_finish(_: *const Arena, id: i64) {
    #[cfg(feature = "compact")]
    if id < 0 {
        compact::finish(id);
        return;
    }
    if let Some(stream) = LIVE.with_borrow_mut(|live| live.remove(&id)) {
        stream.cancel();
    }
}

// The existing Sermo abandonment regression checks that this stays below 64.
// Count every live producer as a conservative bound even though no OS threads are spawned.
#[cfg(test)]
pub(crate) fn active_producer_threads() -> usize {
    LIVE.with_borrow(HashMap::len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct State {
        root: *const Arena,
        effects: Cell<usize>,
    }

    unsafe extern "C" fn inner(env: *mut c_void) -> i64 {
        let state = unsafe { &*env.cast::<State>() };
        state.effects.set(state.effects.get() + 1);
        if unsafe { __faber_clif_v1_producer_yield(state.root, 41) } == 1 {
            state.effects.set(state.effects.get() + 1);
        }
        0
    }
    unsafe extern "C" fn outer(env: *mut c_void) -> i64 {
        let state = unsafe { &*env.cast::<State>() };
        let mut value = 0;
        unsafe {
            let child = __faber_clif_v1_producer_start(state.root, Some(inner), env);
            if __faber_clif_v1_producer_next(state.root, child, &mut value) != 1 {
                return 99;
            }
            if __faber_clif_v1_producer_yield(state.root, value + 1) == 1 {
                __faber_clif_v1_producer_next(state.root, child, &mut value);
                __faber_clif_v1_producer_fail(state.root, 0);
            }
            __faber_clif_v1_producer_finish(state.root, child);
        }
        0
    }
    #[test]
    fn nested_cancellation_resets_and_zero_error() {
        let arena = Arena::new();
        let mut state = State {
            root: &arena,
            effects: Cell::new(0),
        };
        let env = std::ptr::from_mut(&mut state).cast::<c_void>();
        let mut value = 0;
        unsafe {
            let start = || __faber_clif_v1_producer_start(&arena, Some(outer), env);
            let first = start();
            __faber_clif_v1_producer_finish(&arena, first);
            assert_eq!(state.effects.get(), 0);
            let second = start();
            assert_eq!(__faber_clif_v1_producer_next(&arena, second, &mut value), 1);
            assert_eq!(value, 42);
            assert_eq!(active_producer_threads(), 2);
            __faber_clif_v1_producer_finish(&arena, second);
            assert_eq!(active_producer_threads(), 0);
            assert_eq!(state.effects.get(), 1);
            let third = start();
            assert_eq!(__faber_clif_v1_producer_next(&arena, third, &mut value), 1);
            assert_eq!(__faber_clif_v1_producer_next(&arena, third, &mut value), -1);
            assert_eq!(value, 0);
            assert_eq!(state.effects.get(), 3);
            let fourth = start();
            assert_eq!(__faber_clif_v1_producer_next(&arena, fourth, &mut value), 1);
            reset_producers();
            assert_eq!(state.effects.get(), 4);
            assert_eq!(__faber_clif_v1_producer_next(&arena, fourth, &mut value), 0);
            assert_eq!(active_producer_threads(), 0);
        }
    }
}
