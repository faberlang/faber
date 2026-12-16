//! Per-image test override of the device fold policies.
//!
//! The CPU image plans pointwise fusion and resident right transposes with the
//! production policies. A paired regression builds the same package once under
//! those and once with every fold materialized, so it needs to hold the
//! policies for one image build without a CLI flag or an AIR change. The
//! override is thread-local: a test sets it for the builds it makes on its own
//! thread, and its guard clears it on exit. Nothing outside tests sets it.

use radix_kir_lower::device_program::ResidentTransposePolicy;
use radix_kir_lower::pointwise_fusion::PointwiseFusionPolicy;
use std::cell::{Cell, RefCell};

thread_local! {
    static OVERRIDE: RefCell<Option<DeviceFoldPolicies>> = const { RefCell::new(None) };
    static TAKEN: Cell<u32> = const { Cell::new(0) };
}

/// The two fold policies one device image plans with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFoldPolicies {
    /// Single-use pointwise producer fusion into the consumer's stage.
    pub pointwise: PointwiseFusionPolicy,
    /// Resident right-transpose folding into the product launch, either spelling.
    pub resident_transposes: ResidentTransposePolicy,
}

/// `production`, or the override a test holds on this thread.
pub fn current(production: DeviceFoldPolicies) -> DeviceFoldPolicies {
    OVERRIDE.with(|override_| {
        let held = override_.borrow().unwrap_or(production);
        if held != production {
            TAKEN.with(|taken| taken.set(taken.get() + 1));
        }
        held
    })
}

/// Images built under an override on this thread so far.
#[cfg(feature = "test-device")]
pub fn takes() -> u32 {
    TAKEN.with(Cell::get)
}

/// Hold `policies` for the device images built on this thread until dropped.
#[cfg(feature = "test-device")]
pub fn override_for_test(policies: DeviceFoldPolicies) -> FoldOverrideGuard {
    OVERRIDE.with(|override_| *override_.borrow_mut() = Some(policies));
    FoldOverrideGuard
}

/// Clears the override its constructor set, so a panic in the test cannot leak it.
#[cfg(feature = "test-device")]
#[must_use = "the guard clears the override when dropped"]
pub struct FoldOverrideGuard;

#[cfg(feature = "test-device")]
impl Drop for FoldOverrideGuard {
    fn drop(&mut self) {
        OVERRIDE.with(|override_| *override_.borrow_mut() = None);
    }
}
