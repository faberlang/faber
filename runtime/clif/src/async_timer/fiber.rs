//! Owner-thread fibers for explicitly admitted, cancellation-aware bodies.
use std::cell::Cell;
use std::ffi::c_void;
use std::ptr;

use corosensei::{Coroutine, CoroutineResult, Yielder, stack::DefaultStack};

use crate::Arena;

type Task = Coroutine<bool, i64, i64>;
thread_local! {
    static CURRENT: Cell<*const Yielder<bool, i64>> = const { Cell::new(ptr::null()) };
    static CURRENT_ROOT: Cell<*const Arena> = const { Cell::new(ptr::null()) };
    static ABANDONABLE: Cell<bool> = const { Cell::new(false) };
}

/// A native callback with its own stack and exclusively owned root arena.
///
/// This is an opt-in host interface. Compiled async functions are not yet
/// eligible unless their entire call chain propagates cancellation safely.
pub struct Fiber {
    root: *const Arena,
    depth: usize,
    task: Task,
    abandonable: bool,
}

impl Fiber {
    /// Create a fiber. Its root arena must be exclusive to this job.
    ///
    /// # Safety
    /// `root`, `body`, and `env` must remain valid until the fiber returns or
    /// is cancelled. `body` must propagate cancellation all the way to its
    /// return without further user effects, without suspending again, and
    /// without unwinding across an extern frame. No other job may use `root`
    /// while this fiber exists. The fiber must stay on its owner thread. Its
    /// stable environment is exclusively owned by the job, and jobs must not
    /// mutate or depend on shared argv, process context, or other mutable host
    /// state across a suspension.
    pub unsafe fn new(
        root: *const Arena,
        body: unsafe extern "C" fn(*mut c_void) -> i64,
        env: *mut c_void,
    ) -> std::io::Result<Self> {
        assert!(!root.is_null());
        let stack = DefaultStack::new(64 * 1024)?;
        let depth = unsafe { (*root).call_depth.get() };
        let task = Coroutine::with_stack(stack, move |yielder, run: bool| {
            if !run {
                return 0;
            }
            CURRENT.set(yielder);
            unsafe { body(env) }
        });
        Ok(Self {
            root,
            depth,
            task,
            abandonable: false,
        })
    }

    /// Create a fiber whose suspended stack may be discarded on cancellation.
    ///
    /// # Safety
    /// In addition to `new`'s lifetime, exclusivity and thread requirements
    /// (but without its cancellation-propagation requirement),
    /// every suspended frame must be safe to abandon as with `longjmp`: no
    /// pending destructors, locks, mandatory cleanup, or resources requiring
    /// a return path may be live. The root must be dropped after cancellation.
    /// The host must also ensure jobs cannot mutate or depend on shared argv,
    /// process context, or other mutable host state across suspension. The
    /// callback environment must be stable and exclusively owned by its job.
    /// The host is responsible for proving these conditions for the entire
    /// transitive call graph, including use of the standard clock service;
    /// unsupported jobs must use the ordinary host path.
    pub unsafe fn new_abandonable(
        root: *const Arena,
        body: unsafe extern "C" fn(*mut c_void) -> i64,
        env: *mut c_void,
    ) -> std::io::Result<Self> {
        let mut fiber = unsafe { Self::new(root, body, env)? };
        fiber.abandonable = true;
        Ok(fiber)
    }

    fn resume(&mut self, run: bool) -> CoroutineResult<i64, i64> {
        let depth = unsafe { &(*self.root).call_depth };
        let caller = depth.replace(self.depth);
        let previous = CURRENT.replace(ptr::null());
        let previous_root = CURRENT_ROOT.replace(self.root);
        let previous_abandonable = ABANDONABLE.replace(self.abandonable);
        let result = self.task.resume(run);
        ABANDONABLE.set(previous_abandonable);
        CURRENT_ROOT.set(previous_root);
        CURRENT.set(previous);
        self.depth = depth.replace(caller);
        result
    }

    /// Callback for `TimerJobs::submit`; `env` must point to this stable fiber.
    ///
    /// # Safety
    /// `env` must be a valid, exclusively borrowed `Fiber` through completion
    /// or cancellation; `output` must be writable. Follow `Fiber::new`'s contract.
    pub unsafe extern "C" fn step(env: *mut u8, output: *mut i64, cancel: i8) -> i8 {
        let fiber = unsafe { &mut *env.cast::<Self>() };
        if cancel != 0 && fiber.abandonable {
            // SAFETY: new_abandonable requires longjmp-safe suspended frames.
            unsafe { fiber.task.force_reset() };
            return 0;
        }
        match fiber.resume(cancel == 0) {
            CoroutineResult::Yield(value) if cancel == 0 => {
                unsafe { output.write(value) };
                1
            }
            CoroutineResult::Yield(_) => std::process::abort(),
            CoroutineResult::Return(0) => 0,
            CoroutineResult::Return(error) => {
                unsafe { output.write(error) };
                -1
            }
        }
    }
}

impl Drop for Fiber {
    fn drop(&mut self) {
        // A suspended C frame must never be force-unwound by Coroutine::drop.
        if self.task.started() && !self.task.done() {
            std::process::abort();
        }
    }
}

/// Suspend an explicitly admitted fiber; returns 1 on resume, -1 on
/// cancellation and 0 outside a fiber.
///
/// # Safety
/// Every frame up to the fiber entry must propagate -1 without further user
/// effects and return normally, releasing all owned resources.
pub unsafe fn suspend(milliseconds: i64) -> i8 {
    let yielder = CURRENT.get();
    if yielder.is_null() {
        return 0;
    }
    let run = unsafe { (*yielder).suspend(milliseconds) };
    CURRENT.set(yielder);
    if run { 1 } else { -1 }
}

/// Suspend an opted-in fiber timer, or return zero to use the normal host path.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_async_timer_suspend(root: *const Arena, milliseconds: i64) -> i8 {
    if milliseconds < 0 || root.is_null() || CURRENT_ROOT.get() != root {
        return 0;
    }
    // A cancellation-aware caller must propagate -1; abandonable fibers are
    // discarded without resuming their suspended stacks.
    unsafe { suspend(milliseconds) }
}

pub(crate) fn is_abandonable(root: *const Arena) -> bool {
    !root.is_null() && CURRENT_ROOT.get() == root && ABANDONABLE.get()
}

#[cfg(test)]
#[path = "fiber_test.rs"]
mod tests;
