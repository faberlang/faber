//! Control descriptors that must not survive a fork-only JIT child.

use std::os::fd::RawFd;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

struct Slot {
    occupied: AtomicBool,
    input: AtomicI32,
    output: AtomicI32,
}

impl Slot {
    const fn new() -> Self {
        Self {
            occupied: AtomicBool::new(false),
            input: AtomicI32::new(-1),
            output: AtomicI32::new(-1),
        }
    }

    fn register(
        &'static self,
        input: RawFd,
        output: RawFd,
    ) -> Result<ControlFdGuard, &'static str> {
        if input < 3 || output < 3 || input == output {
            return Err("invalid control descriptors");
        }
        self.occupied
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .map_err(|_| "control descriptors already registered")?;
        self.input.store(input, Ordering::SeqCst);
        self.output.store(output, Ordering::SeqCst);
        Ok(ControlFdGuard { slot: self })
    }
}

static WORKER: Slot = Slot::new();
static PREFLIGHT: Slot = Slot::new();

/// Keeps registration bounded by the lifetime of the actual owned descriptors.
pub(super) struct ControlFdGuard {
    slot: &'static Slot,
}

impl Drop for ControlFdGuard {
    fn drop(&mut self) {
        self.slot.input.store(-1, Ordering::SeqCst);
        self.slot.output.store(-1, Ordering::SeqCst);
        self.slot.occupied.store(false, Ordering::SeqCst);
    }
}

pub(super) fn register_worker(input: RawFd, output: RawFd) -> Result<ControlFdGuard, &'static str> {
    WORKER.register(input, output)
}

#[allow(dead_code)]
pub(super) fn register_preflight(
    input: RawFd,
    output: RawFd,
) -> Result<ControlFdGuard, &'static str> {
    PREFLIGHT.register(input, output)
}

/// Called only in the fork child. The JIT status pipe is allocated separately and is not registered.
#[cfg(feature = "mir-clif")]
pub(super) fn close_in_child() {
    for slot in [&WORKER, &PREFLIGHT] {
        close_pair([
            slot.input.load(Ordering::SeqCst),
            slot.output.load(Ordering::SeqCst),
        ]);
    }
}

#[cfg(any(test, feature = "mir-clif"))]
fn close_pair(descriptors: [RawFd; 2]) {
    for fd in descriptors {
        if fd >= 3 {
            // SAFETY: this is the forked child; the parent retains its own descriptors.
            unsafe {
                libc::close(fd);
            }
        }
    }
}

#[cfg(test)]
#[path = "fork_control_test.rs"]
mod fork_control_test;
