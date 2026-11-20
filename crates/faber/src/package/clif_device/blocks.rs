//! Handled device blocks for the JIT host half.
//!
//! A `fac omnia ... cape` region queues its kernel launches and routes a recoverable kernel
//! fault to the `cape` entry of the block that launched it. The interpreter keeps that state
//! in each frame; generated code keeps it here, in one run-wide stack the bridge owns. A
//! function that opens an omnia block reads the stack depth at entry (its base) and passes it
//! to every block operation, so only the blocks above the base are its own; a fault whose owner
//! lies below the base belongs to a caller and is carried until a delivery point in that
//! caller. The routing rules mirror the interpreter's `device_block` module: a normal exit of
//! an omnia block completes queued work and delivers while the block is still open, the error
//! edge closes first and drops faults owned by that block or a newer one, and a fault with no
//! owner is an unhandled kernel error.

use super::{Arena, BridgeState, fail_run, text_cell, with_bridge};
use radix_mir_values::RunnerError;
use radix_mir_values::kernel_dispatch::{DeviceFault, KernelDispatcher};

/// The issue the interpreter reports for a recoverable fault no open block owns.
const ISSUE_DEVICE_KERNEL_FAULT: &str = "E_DEVICE_KERNEL_FAULT";

/// One open handled block.
struct OpenBlock {
    /// Unique per dynamic entry and increasing; the owner tag of its launches.
    id: u64,
    /// `fac omnia`: launches queue instead of waiting at the call.
    omnia: bool,
    /// The MIR block id of its `cape` entry in the opening function.
    handler: u32,
}

/// The run-wide block stack and the fault bookkeeping around it.
#[derive(Default)]
pub(super) struct BlockStack {
    open: Vec<OpenBlock>,
    next_id: u64,
    /// The owner the next launch carries; consumed by that launch.
    next_owner: Option<u64>,
    /// A fault whose owner block is open in a caller, held until that caller delivers.
    carried: Option<DeviceFault>,
    /// The text of the fault the latest routing chose.
    routed: Option<String>,
}

impl BlockStack {
    /// The owner tag for the launch about to happen; absent unless the launching function
    /// named one.
    pub(super) fn take_owner(&mut self) -> Option<u64> {
        self.next_owner.take()
    }

    /// Hold a fault whose owner is not the launching call's own block until a delivery point
    /// finds that owner.
    pub(super) fn carry(&mut self, fault: DeviceFault) {
        self.carried = Some(fault);
    }

    /// Take the fault left over at program end, which no handler can receive.
    pub(super) fn take_carried(&mut self) -> Option<DeviceFault> {
        self.carried.take()
    }

    /// The index of the first block above `base` that carries `owner`.
    fn position(&self, base: usize, owner: u64) -> Option<usize> {
        let base = base.min(self.open.len());
        self.open[base..]
            .iter()
            .position(|block| block.id == owner)
            .map(|index| base + index)
    }
}

/// Complete queued device work; a fatal fault ends the run.
fn flush(arena: &Arena, state: &BridgeState) {
    let Some(dispatcher) = state.dispatcher.as_ref() else {
        return;
    };
    let flushed = dispatcher
        .try_borrow_mut()
        .map_err(|_| {
            RunnerError::internal(Default::default(), "kernel dispatcher is busy")
        })
        .and_then(|mut dispatcher| KernelDispatcher::flush(&mut *dispatcher));
    if let Err(error) = flushed {
        fail_run(arena, state, &error);
    }
}

/// Take the first recoverable fault a delivery point already surfaced; this does no device work.
fn poll(arena: &Arena, state: &BridgeState) -> Option<DeviceFault> {
    let dispatcher = state.dispatcher.as_ref()?;
    let delivered = dispatcher
        .try_borrow_mut()
        .map_err(|_| {
            RunnerError::internal(Default::default(), "kernel dispatcher is busy")
        })
        .and_then(|mut dispatcher| KernelDispatcher::deliver_faults(&mut *dispatcher));
    match delivered {
        Ok(fault) => fault,
        Err(error) => fail_run(arena, state, &error),
    }
}

/// Hand a delivered fault to its owner block. Returns the handler ordinal plus one when a
/// block of the calling function takes it, otherwise zero.
///
/// `discard_from`: a fault owned by that id or a newer one belongs to a block that just closed
/// through its error edge and is dropped.
fn route(
    arena: &Arena,
    state: &mut BridgeState,
    base: usize,
    fault: DeviceFault,
    discard_from: Option<u64>,
) -> i64 {
    let Some(owner) = fault.owner else {
        let error = RunnerError::internal_with_issue(
            Default::default(),
            format!("kernel error with no handler: {}", fault.text),
            ISSUE_DEVICE_KERNEL_FAULT,
        );
        fail_run(arena, state, &error);
    };
    if discard_from.is_some_and(|from| owner >= from) {
        return 0;
    }
    if let Some(index) = state.blocks.position(base, owner) {
        state.blocks.open.truncate(index + 1);
        let handler = state.blocks.open[index].handler;
        state.blocks.routed = Some(fault.text);
        return i64::from(handler) + 1;
    }
    if state.blocks.open.iter().any(|block| block.id == owner) {
        state.blocks.carried = Some(fault);
    }
    // Otherwise the owner already closed: its launches were discarded.
    0
}

/// Take the carried fault first, then any freshly surfaced one, and route it.
fn deliver_and_route(
    arena: &Arena,
    state: &mut BridgeState,
    base: usize,
    discard_from: Option<u64>,
) -> i64 {
    let fault = match state.blocks.carried.take() {
        Some(fault) => Some(fault),
        None => poll(arena, state),
    };
    match fault {
        Some(fault) => route(arena, state, base, fault, discard_from),
        None => 0,
    }
}

/// Open one handled block.
pub(super) unsafe extern "C" fn device_block_enter(arena: *const Arena, omnia: i32, handler: i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        // Owner tags are never reused: queued launches can outlive their block.
        let id = state.blocks.next_id;
        state.blocks.next_id += 1;
        state.blocks.open.push(OpenBlock {
            id,
            omnia: omnia != 0,
            handler: u32::try_from(handler).unwrap_or(u32::MAX),
        });
    });
}

/// The depth of the block stack, which the opening function keeps as its base.
pub(super) unsafe extern "C" fn device_block_depth(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        i64::try_from(state.blocks.open.len()).unwrap_or(i64::MAX)
    })
}

/// Tag the next launch with the innermost block above `base`.
pub(super) unsafe extern "C" fn device_block_owner(arena: *const Arena, base: i64) {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let base = usize::try_from(base).unwrap_or(0).min(state.blocks.open.len());
        state.blocks.next_owner = state.blocks.open[base..].last().map(|block| block.id);
    });
}

/// Close the innermost block above `base`, delivering an omnia block's own fault first.
pub(super) unsafe extern "C" fn device_block_exit(
    arena: *const Arena,
    base: i64,
    error_edge: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let base = usize::try_from(base).unwrap_or(0);
        if state.blocks.open.len() <= base {
            return 0;
        }
        let top = state.blocks.open.last().expect("a block above the base");
        let (id, omnia) = (top.id, top.omnia);
        if error_edge != 0 {
            // The handler is running: the block is closed. Complete its launches and discard
            // what they report; an error owned by an outer block still unwinds to that block.
            state.blocks.open.pop();
            if omnia {
                flush(arena, state);
                return deliver_and_route(arena, state, base, Some(id));
            }
            return match state.blocks.carried.take() {
                Some(fault) => route(arena, state, base, fault, Some(id)),
                None => 0,
            };
        }
        if omnia {
            // Block end, `rumpe`, `perge` or `redde`: deliver while the block is still open so
            // its own error reaches its own handler.
            flush(arena, state);
            let routed = deliver_and_route(arena, state, base, None);
            if routed == 0 {
                state.blocks.open.pop();
            }
            return routed;
        }
        state.blocks.open.pop();
        match state.blocks.carried.take() {
            Some(fault) => route(arena, state, base, fault, None),
            None => 0,
        }
    })
}

/// A delivery point: take a surfaced fault, completing queued launches first when `sync`.
pub(super) unsafe extern "C" fn device_block_deliver(
    arena: *const Arena,
    base: i64,
    sync: i32,
) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let base = usize::try_from(base).unwrap_or(0);
        if state.blocks.open.len() <= base {
            return 0;
        }
        if sync != 0 {
            flush(arena, state);
        }
        deliver_and_route(arena, state, base, None)
    })
}

/// The text of the fault the latest routing chose.
pub(super) unsafe extern "C" fn device_block_error(arena: *const Arena) -> i64 {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        let text = state.blocks.routed.take().unwrap_or_default();
        text_cell(text.as_bytes())
    })
}
