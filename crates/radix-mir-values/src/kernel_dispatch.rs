//! Kernel-dispatch interface and shared tensor-residency bookkeeping for the MIR runner.
//!
//! Under `RunnerKernelPolicy::Dispatch`, call routing in `lib.rs` sends compute-stage functions
//! here, and sends ordinary synchronous functions only within active eligibility permission when
//! claimed by the dispatcher. Calls receive evaluated [`Value`] arguments and a program-local
//! [`MirFunctionId`]; results and mutable-argument replacements return to the ordinary caller
//! write-back path. Device lowering, kernel availability, transport and allocation belong to the
//! dispatcher, not this module. Tensor values attach the resulting residency markers through
//! `TensorValue::mark_device_resident` in `value.rs`.
//!
//! A dispatch can queue work: host reads, effect boundaries and program end are delivery points.
//! Fatal failures return [`RunnerError`]; recoverable faults carry a launch-owner tag for routing
//! by `device_block`. Default trait methods do no device work and do not establish device support.
//!
//! Tensor storage in `value` shares one residency slot among its views. The slot tracks which
//! physical backing ranges are host-current and whether the device copy remains current. A host
//! write first preserves the whole backing, then invalidates the device copy. Callers must pair
//! tokens with their owning hook, provide valid backing ranges, and avoid reentrant hook borrows.
//! Download and busy-read-hook errors are retained for host accessors to retrieve; no diagnostic
//! is emitted here. Hooks can perform device I/O, while the bookkeeping itself only mutates shared,
//! single-threaded `Rc<RefCell<_>>` state. Dropping/replacing a marker does not explicitly free its
//! token; dispatcher implementations own buffer lifetime and teardown.

use crate::{RunnerError, Value};
use radix_lexer::Span;
use radix_mir_core::MirFunctionId;
use std::cell::RefCell;
use std::fmt;
use std::ops::Range;
use std::rc::Rc;

/// Opaque identifier for a device buffer owned by one dispatcher.
///
/// The public tuple field is the dispatcher's raw `u64` identifier, not a host pointer or a
/// program-global identity. No value, including zero, is reserved here; only the owning
/// dispatcher can interpret or validate it. Copying a token does not copy or retain a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceToken(pub u64);

/// Half-open physical backing-element indices, not byte offsets or logical view coordinates.
///
/// A caller must supply an ordered range within the token's storage. This alias performs no
/// validation; an empty range requests no elements. View offsets/strides must be resolved first.
pub type ElementRange = Range<usize>;

/// Shared, single-threaded dispatcher handle retained by tensor residency markers.
///
/// Clones share one mutable dispatcher; a marker's token must belong to that dispatcher. Runner
/// entry points use fallible dispatcher borrowing so reentrant access becomes an error rather
/// than a `RefCell` panic. The pre-write invalidation callback is an exception: a busy dispatcher
/// currently skips that notification. Implementations must not rely on callbacks reborrowing the
/// same hook; retaining a hook retains the dispatcher object, not a distinct buffer reference.
pub type ResidencyHook = Rc<RefCell<dyn KernelDispatcher>>;

/// Recoverable kernel failure already surfaced by a delivery point, awaiting handler routing.
///
/// The payload is the kernel's declared error text plus the tag attached at launch time, not
/// the block active when the device eventually reports the fault. Fatal failures use
/// [`RunnerError`] instead.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceFault {
    /// The text delivered to the owner block's `cape` binding.
    pub text: String,
    /// Dynamic handled-block tag supplied to [`KernelDispatcher::set_launch_owner`].
    ///
    /// This is not a MIR block ID. `None` means the launch had no open owner block, so there is
    /// no owning handler to receive it.
    pub owner: Option<u64>,
}

/// Own kernel execution and device/host coherence on behalf of the runner.
///
/// An implementation knows which program its function IDs describe and owns the buffers named
/// by its tokens. The interpreter provides evaluated arguments and handles caller write-back;
/// the implementation supplies results, residency updates and ordered fault delivery. Launching
/// work need not wait for completion, but subsequent observations must respect program order.
/// Defaults are suitable only where the corresponding residency or deferred-fault capability is
/// unused; they are not fallback implementations of device execution.
pub trait KernelDispatcher {
    /// Execute or enqueue `function` with arguments evaluated in declaration order.
    ///
    /// The ID belongs to the program used to build this dispatcher. Lane builtin parameters
    /// are not ordinary call arguments. The runner checks argument count and requires caller
    /// places for `mut` parameters; dispatch-specific type/shape support remains the
    /// implementation's responsibility. `span` identifies the source call for diagnostics.
    ///
    /// On success, changed `mut` argument slots are written back to caller places, and `None`
    /// denotes the unit result. Shared tensor element writes are visible through their handles.
    /// Dispatch may return before device work completes; faults from queued work arrive through
    /// delivery points rather than necessarily through this return value.
    ///
    /// # Errors
    ///
    /// Returns a [`RunnerError`] for immediate dispatch/capability failures, retaining the
    /// dispatcher's issue code. The runner does not perform ordinary argument-slot write-back
    /// after `Err`; mutations already made through shared handles are not rolled back.
    fn dispatch(
        &mut self,
        function: MirFunctionId,
        args: &mut [Value],
        span: Span,
    ) -> Result<Option<Value>, RunnerError>;

    /// Whether a precompiled device candidate exists for an ordinary synchronous function.
    ///
    /// The runner consults this only within active eligibility permission; async/generator calls
    /// are not candidates. Explicit compute-stage calls bypass the claim probe. `false` keeps an
    /// ordinary call on the interpreter; the default always declines. A `true` result from this
    /// unguarded hook must suffice for every admitted argument set unless
    /// [`Self::claims_dispatch_for_call`] is overridden to apply value-dependent guards.
    fn claims_dispatch(&mut self, _function: MirFunctionId) -> bool {
        false
    }

    /// Select a precompiled candidate after evaluating the receiver and arguments.
    ///
    /// The runner probes ordinary calls only while eligibility permission is active. A claim must
    /// establish all guards before dispatch performs any work; declining must leave the call safe
    /// to interpret without duplicating kernel effects. There is no error result on this probe.
    /// The default delegates to [`Self::claims_dispatch`] and ignores argument values.
    fn claims_dispatch_for_call(&mut self, function: MirFunctionId, _args: &[Value]) -> bool {
        self.claims_dispatch(function)
    }

    /// Optional host prelaunch verification function paired with a dispatched kernel.
    fn prelaunch_check(&self, _function: MirFunctionId) -> Option<MirFunctionId> {
        None
    }

    /// Physical launch-stage count for the most recent [`Self::dispatch`], when reported.
    ///
    /// Multi-stage implementations can expose their expansion to the kernel trace without changing
    /// execution. `None` conventionally denotes a single launch or no reported expansion; the
    /// default reports nothing and cannot prove an actual launch occurred. The runner reads this
    /// immediately after a traced dispatch. It does not validate the count or use it to run MIR.
    fn last_call_stages(&mut self) -> Option<u32> {
        None
    }

    /// Tag the next call's launches with the innermost open dynamic handled block.
    ///
    /// The runner calls this immediately before dispatch. Preserve the tag until any deferred
    /// [`DeviceFault`] is delivered, even if the active block has changed. `None` means no
    /// block is open. The default ignores the tag and is appropriate only without such faults.
    fn set_launch_owner(&mut self, _owner: Option<u64>) {}

    /// Tag launches of the next dispatch with their one-based source-level call ordinal.
    ///
    /// The runner calls this immediately before [`Self::dispatch`] and clears it afterwards,
    /// whether that dispatch succeeds or fails. Implementations must copy the tag onto each
    /// launch they enqueue during that dispatch; a later dispatch's tag does not apply, and
    /// `None` means the launch has no source-level call ordinal (for example a bridge that
    /// dispatches directly rather than through the runner). The default ignores the tag, so
    /// such launches carry no ordinal instead of a fabricated one.
    fn set_call_ordinal(&mut self, _ordinal: Option<u64>) {}

    /// Take the first recoverable kernel error that a delivery point
    /// ([`Self::make_host_current`], [`Self::flush`], [`Self::finish`]) already
    /// surfaced, if any. This does no device work, so the runner may call it
    /// after every statement of a `fac omnia` body; the submit count does not
    /// change. A fatal fault never reaches here: it fails the delivery point.
    ///
    /// # Errors
    ///
    /// Returns a [`RunnerError`] when fault retrieval itself fails. `Ok(None)` means no
    /// recoverable fault is waiting; the default always returns that value.
    fn deliver_faults(&mut self) -> Result<Option<DeviceFault>, RunnerError> {
        Ok(None)
    }

    /// Make the host backing copy current for `token`'s physical element `range` before a read.
    ///
    /// Both token ownership and range validity are caller obligations: no length/layout metadata
    /// accompanies this call. The range is in backing elements, including for a strided view.
    /// Success must make those elements readable, including completing any producer work and
    /// delivering its faults as required. The residency slot caches successful ranges and can
    /// suppress repeat calls. The default succeeds without copying, so an implementation that
    /// marks stale host buffers must override it.
    ///
    /// # Errors
    ///
    /// Returns a [`RunnerError`] when coherence/transfer or fatal fault delivery fails.
    /// The residency slot retains that error for the host accessor; the range is not cached.
    fn make_host_current(
        &mut self,
        _token: DeviceToken,
        _range: ElementRange,
    ) -> Result<(), RunnerError> {
        Ok(())
    }

    /// Invalidate the device copy after host storage has been preserved for an impending write.
    ///
    /// The callback precedes the actual element mutation. The next device use must upload the
    /// host contents instead of trusting the previous device buffer. The default does nothing;
    /// dispatchers that cache device contents must override it.
    fn host_wrote(&mut self, _token: DeviceToken) {}

    /// Complete launched kernels and surface the first pending fault in program order.
    ///
    /// The runner requests this at `ad` effect boundaries and program end, and after a failable
    /// kernel call outside a deferred-error block. It need not run after every ordinary launch.
    ///
    /// # Errors
    ///
    /// Returns a [`RunnerError`] for synchronization failure or a fatal deferred fault.
    /// Recoverable faults are retrieved separately through [`Self::deliver_faults`]. The
    /// default succeeds without waiting.
    fn flush(&mut self) -> Result<(), RunnerError> {
        Ok(())
    }

    /// Finish program execution, making pending work observable and releasing device resources.
    ///
    /// Implementations own cleanup policy, including cleanup after an error. The default only
    /// calls [`Self::flush`] and performs no release. The runner subsequently drains a leftover
    /// recoverable fault and reports it as unhandled if finishing otherwise succeeded.
    ///
    /// # Errors
    ///
    /// The default returns the flush error. Overrides also report teardown failures according
    /// to their implementation's error precedence.
    fn finish(&mut self) -> Result<(), RunnerError> {
        self.flush()
    }
}

/// Sequential element-read tracking for adaptive read-ahead on host loops.
#[derive(Default)]
struct ReadAheadState {
    /// End index of the previous downloaded single-element or read-ahead range.
    last_end: usize,
    /// Consecutive adjacent misses observed at `last_end`.
    streak: u32,
    /// Current read-ahead window in elements (`0` until the streak threshold is reached).
    window: usize,
}

/// Consecutive adjacent misses before sequential read-ahead engages (keeps 1-2
/// sparse/neighbor element reads exact).
const READAHEAD_STREAK_THRESHOLD: u32 = 3;
/// Initial read-ahead window in elements once a sequential scan is detected.
const READAHEAD_INITIAL_WINDOW: usize = 256;
/// Maximum single read-ahead download in elements.
const READAHEAD_MAX_WINDOW: usize = 1_048_576;

/// Device residency of one tensor storage, shared by every view of it.
struct Residency {
    /// Buffer identifier in `hook`'s namespace.
    token: DeviceToken,
    /// False after a host write; true after a new device-residency mark.
    device_current: bool,
    /// Sorted, coalesced backing ranges whose host copy is current.
    host_current: Vec<ElementRange>,
    /// Adaptive sequential read-ahead state for single-element host reads.
    read_ahead: ReadAheadState,
    /// Owning dispatcher, retained as long as this storage is marked resident.
    hook: ResidencyHook,
    /// Last failed host synchronization, retained until taken or the marker is replaced.
    error: Option<RunnerError>,
}

/// Shared optional residency marker stored beside tensor backing data.
///
/// Clones share the marker rather than copying coherence state; `None` means host-only storage.
/// Debug output and equality deliberately hide residency because it is execution bookkeeping,
/// not part of tensor value identity. Methods assume non-reentrant access to this slot itself;
/// conflicting slot borrows can panic even though dispatcher borrows are fallible.
#[derive(Clone, Default)]
pub struct ResidencySlot(Rc<RefCell<Option<Residency>>>);

impl fmt::Debug for ResidencySlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ResidencySlot")
    }
}

// Comparing values must not make device placement or a retained transfer error observable.
impl PartialEq for ResidencySlot {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// Test containment in a single cached range; `insert_range` coalesces adjacent coverage.
fn covered(ranges: &[ElementRange], want: &ElementRange) -> bool {
    ranges
        .iter()
        .any(|range| range.start <= want.start && want.end <= range.end)
}

/// Keep successful host downloads sorted and merge overlap or adjacency.
///
/// Coalescing lets a later read spanning several earlier downloads hit one containment test.
/// Callers provide valid half-open backing ranges; this does not validate or clip them.
fn insert_range(ranges: &mut Vec<ElementRange>, add: ElementRange) {
    ranges.push(add);
    ranges.sort_by_key(|range| range.start);
    let mut merged: Vec<ElementRange> = Vec::with_capacity(ranges.len());
    for range in ranges.drain(..) {
        match merged.last_mut() {
            Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
            _ => merged.push(range),
        }
    }
    *ranges = merged;
}

impl ResidencySlot {
    /// Replace the marker after upload/device production, resetting errors and cached ranges.
    ///
    /// The device copy starts current. `host_current` means the whole host backing agrees;
    /// `0..usize::MAX` is an internal whole-buffer coverage sentinel, never a download request.
    /// Replacing a marker does not flush or release the previous token; its lifetime belongs to
    /// the dispatcher. All views sharing this slot observe the replacement immediately.
    pub fn mark(&self, token: DeviceToken, hook: ResidencyHook, host_current: bool) {
        *self.0.borrow_mut() = Some(Residency {
            token,
            device_current: true,
            #[allow(clippy::single_range_in_vec_init)] // one whole-buffer range
            host_current: if host_current {
                vec![0..usize::MAX]
            } else {
                Vec::new()
            },
            read_ahead: ReadAheadState::default(),
            hook,
            error: None,
        });
    }

    /// Mark the device copy stale while retaining the complete host backing as current.
    /// Host reads therefore need no callback, and the next device bind must upload the host data.
    pub fn mark_device_stale(&self, token: DeviceToken, hook: ResidencyHook) {
        *self.0.borrow_mut() = Some(Residency {
            token,
            device_current: false,
            #[allow(clippy::single_range_in_vec_init)] // one whole-buffer range
            host_current: vec![0..usize::MAX],
            read_ahead: ReadAheadState::default(),
            hook,
            error: None,
        });
    }

    /// Return the token and device-current flag, or `None` for host-only storage.
    ///
    /// A false flag retains the token but requires an upload before reuse on the device.
    pub fn state(&self) -> Option<(DeviceToken, bool)> {
        self.0
            .borrow()
            .as_ref()
            .map(|residency| (residency.token, residency.device_current))
    }

    /// Remove the last host-synchronization error; `None` means no retained failure.
    ///
    /// Taking the error does not change coherence state. A successful retry alone does not
    /// clear a previously retained error; a new mark does.
    pub fn take_error(&self) -> Option<RunnerError> {
        self.0
            .borrow_mut()
            .as_mut()
            .and_then(|residency| residency.error.take())
    }

    /// Host read of a single physical element at `index` within a backing of `backing_len`
    /// elements. Sparse or short neighbor reads download only that element; sustained forward
    /// sequential scans coalesce into exponentially growing read-ahead chunks capped at
    /// `backing_len` and the next already-covered range.
    #[must_use]
    pub fn ensure_host_element(&self, index: usize, backing_len: usize) -> bool {
        let single = index..index.saturating_add(1);
        let fetch = {
            let mut guard = self.0.borrow_mut();
            let Some(residency) = guard.as_mut() else {
                return true;
            };
            if !residency.device_current || covered(&residency.host_current, &single) {
                return true;
            }
            if index < backing_len {
                let state = &mut residency.read_ahead;
                if state.streak > 0 && index == state.last_end {
                    state.streak = state.streak.saturating_add(1);
                } else {
                    state.streak = 1;
                    state.window = 0;
                }
                let fetch_len = if state.streak >= READAHEAD_STREAK_THRESHOLD {
                    let next_window = if state.window == 0 {
                        READAHEAD_INITIAL_WINDOW
                    } else {
                        state.window.saturating_mul(2).min(READAHEAD_MAX_WINDOW)
                    };
                    state.window = next_window;
                    next_window
                } else {
                    1
                };
                let mut end = index.saturating_add(fetch_len).min(backing_len);
                if let Some(next_covered) = residency
                    .host_current
                    .iter()
                    .find(|covered_range| covered_range.start > index)
                {
                    end = end.min(next_covered.start);
                }
                let range = index..end.max(index.saturating_add(1));
                state.last_end = range.end;
                range
            } else {
                single
            }
        };
        self.ensure_host(fetch)
    }

    /// Host read of `range`: download it once if the device copy is the
    /// current one. Returns `false` when the download failed (the error is
    /// retained for `take_error`). Host-only storage, a stale device copy or already
    /// covered ranges need no callback. A busy hook becomes a retained runner error.
    #[must_use]
    pub fn ensure_host(&self, range: ElementRange) -> bool {
        let (token, hook) = {
            let guard = self.0.borrow();
            let Some(residency) = guard.as_ref() else {
                return true;
            };
            if !residency.device_current || covered(&residency.host_current, &range) {
                return true;
            }
            (residency.token, Rc::clone(&residency.hook))
        };
        // Release the slot borrow before calling external code; the callback may touch backing
        // storage. Only successful downloads extend coverage, so a failure remains retryable.
        let result = match hook.try_borrow_mut() {
            Ok(mut dispatcher) => dispatcher.make_host_current(token, range.clone()),
            Err(_) => Err(RunnerError::internal(
                Span::default(),
                "device residency hook is busy during a host read",
            )),
        };
        let mut guard = self.0.borrow_mut();
        let Some(residency) = guard.as_mut() else {
            return true;
        };
        match result {
            Ok(()) => {
                insert_range(&mut residency.host_current, range);
                true
            }
            Err(error) => {
                residency.error = Some(error);
                false
            }
        }
    }

    /// Host write to a backing of `len` elements: the rest of the device data
    /// is downloaded first (the device copy is about to be abandoned), then
    /// the device copy is marked stale before the caller mutates it.
    ///
    /// `len` must be the whole backing length, not a view's length, so untouched device elements
    /// survive invalidation. Returns `false` if preservation fails; the caller must not write
    /// and can retrieve the error with `take_error`. Repeated writes after invalidation
    /// need no further synchronization. Notification is attempted once; a busy hook currently
    /// skips `host_wrote` without returning an error.
    #[must_use]
    pub fn before_write(&self, len: usize) -> bool {
        if self.0.borrow().is_none() {
            return true;
        }
        // Preserve untouched backing elements before abandoning the device copy: synchronizing
        // only the element being changed would lose the remaining device-produced values.
        if !self.ensure_host(0..len) {
            return false;
        }
        let (token, hook) = {
            let mut guard = self.0.borrow_mut();
            let Some(residency) = guard.as_mut() else {
                return true;
            };
            if !residency.device_current {
                return true;
            }
            residency.device_current = false;
            (residency.token, Rc::clone(&residency.hook))
        };
        if let Ok(mut dispatcher) = hook.try_borrow_mut() {
            dispatcher.host_wrote(token);
        }
        true
    }
}

#[cfg(test)]
#[path = "kernel_dispatch_test.rs"]
mod tests;
