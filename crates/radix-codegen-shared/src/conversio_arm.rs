//! Thread-local instrumentation for conversion emission, not conversion lowering.
//!
//! Emitters open a frame at each conversion and mark its fallback arm when used.
//! Dropping the guard records the frame; nested conversions therefore complete
//! before their parents. `Dedicated` means only that no fallback was marked, not
//! that emission succeeded, the target compiler accepts the text, or execution is
//! correct. A frame is recorded on ordinary drop and on unwinding alike.
//!
//! Records carry optional IDs into the analyzed unit's type arena, not portable
//! type identities. A measurement consumer must retain that arena and collect on
//! the emitting thread. No output text or diagnostics are changed, but recording
//! allocates and retains thread-local memory until cleared or taken.
//!
//! Guards must nest strictly on one thread. Clear or take only after guards have
//! dropped; draining live frames invalidates those guards. This module performs
//! no I/O and does not aggregate across threads.

use radix_types::TypeId;
use std::cell::RefCell;

/// Which conversio arm handled a conversion at emission time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversioArm {
    /// Initial observation: no fallback has been marked for this conversion.
    /// This alone does not prove that a dedicated arm finished successfully.
    Dedicated,
    /// The emitter marked its unspecialized fallback; target validity is unknown.
    Fallback,
}

impl ConversioArm {
    /// Stable machine-readable label: `dedicated` or `fallback`.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Dedicated => "dedicated",
            Self::Fallback => "fallback",
        }
    }
}

/// One completed or drained conversion frame.
///
/// Interpret type IDs only with the originating analysis's type arena. Missing
/// IDs are retained as `None`; the probe does not infer types or validate them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConversioArmRecord {
    /// Which arm handled the conversion.
    pub arm: ConversioArm,
    /// Source type ID; `None` when the caller did not provide a typed source.
    pub source_ty: Option<TypeId>,
    /// Target type ID; `None` when the caller did not provide a lowered target.
    pub target_ty: Option<TypeId>,
}

/// RAII guard recording one `↦` emission. Create it at the top of a backend's
/// conversio entry point; call [`conversio_arm_mark_fallback`] where the
/// backend's unspecialized fallback runs. The frame is recorded on drop.
///
/// Keep the guard on the creating thread and drop guards in reverse creation
/// order. Its depth is relative to that thread's stack, not a unique frame ID.
///
/// # Panics
///
/// With debug assertions enabled, dropping a guard panics if the current stack
/// depth differs from its saved depth, including after a clear/take of live frames.
#[must_use = "dropping the guard records the emission; keep it alive for the conversion's lifetime"]
pub struct ConversioArmGuard {
    depth: usize,
}

thread_local! {
    static FRAMES: RefCell<Vec<ConversioArmRecord>> = const { RefCell::new(Vec::new()) };
    static RECORDS: RefCell<Vec<ConversioArmRecord>> = const { RefCell::new(Vec::new()) };
}

/// Push a `Dedicated` frame and return its lifetime guard on the current thread.
///
/// Both IDs are optional observations, not validation tokens. Keep the guard
/// alive for the whole conversion and obey [`ConversioArmGuard`]'s nesting and
/// thread contract. No target output is produced by this call.
pub fn conversio_arm_begin(
    source_ty: Option<TypeId>,
    target_ty: Option<TypeId>,
) -> ConversioArmGuard {
    let depth = FRAMES.with(|frames| {
        let mut frames = frames.borrow_mut();
        frames.push(ConversioArmRecord {
            arm: ConversioArm::Dedicated,
            source_ty,
            target_ty,
        });
        frames.len()
    });
    ConversioArmGuard { depth }
}

/// Mark the currently emitting conversion as handled by the unspecialized
/// fallback. Call this at the top of the backend's fallback emitter.
///
/// With no active frame this is a no-op; otherwise only the innermost frame on
/// this thread changes. Repeated marks are harmless.
pub fn conversio_arm_mark_fallback() {
    FRAMES.with(|frames| {
        if let Some(frame) = frames.borrow_mut().last_mut() {
            frame.arm = ConversioArm::Fallback;
        }
    });
}

impl Drop for ConversioArmGuard {
    fn drop(&mut self) {
        // Frames strictly nest; the guard's frame is the top one at drop time.
        // Persist it into the records list so `conversio_arm_take` sees it
        // after the emission completes.
        FRAMES.with(|frames| {
            let mut frames = frames.borrow_mut();
            debug_assert!(
                frames.len() == self.depth,
                "conversio arm frames must nest (len {} != depth {})",
                frames.len(),
                self.depth
            );
            if let Some(frame) = frames.pop() {
                RECORDS.with(|records| records.borrow_mut().push(frame));
            }
        });
    }
}

/// Discard completed records and the frame stack on the current thread.
///
/// Call between measurements with no live guards. This does not reset another
/// thread; clearing live frames causes later guard drops to violate nesting.
pub fn conversio_arm_clear() {
    FRAMES.with(|frames| frames.borrow_mut().clear());
    RECORDS.with(|records| records.borrow_mut().clear());
}

/// Drain completed records, then any still-active frames, on the current thread.
///
/// Completed records are in drop order, so nested conversions normally precede
/// their parents. Remaining active frames are appended in stack order. An empty
/// measurement returns an empty vector; both thread-local vectors are emptied.
/// Call after all guards have dropped: draining active frames does not disarm
/// their guards and a later drop violates the stack-depth contract.
#[must_use]
pub fn conversio_arm_take() -> Vec<ConversioArmRecord> {
    let mut records = RECORDS.with(|records| std::mem::take(&mut *records.borrow_mut()));
    // Any frames still in flight (codegen interrupted mid-emission) also
    // belong to this measurement.
    FRAMES.with(|frames| records.extend(std::mem::take(&mut *frames.borrow_mut())));
    records
}

#[cfg(test)]
#[path = "conversio_arm_test.rs"]
mod tests;
