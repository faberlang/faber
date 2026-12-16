//! Per-device memory-budget policy — pure functions over discovery facts
//! (gpu-reset R03).
//!
//! The policy is **decided here**, not guessed per backend: a budget is the
//! bytes this device may hand to inference on one device, and its three arms
//! are, in order:
//!
//! 1. **Available first.** When the probe reports
//!    [`DeviceMemory::available_bytes`] (`Some(a)`, e.g. Metal's
//!    `recommendedMaxWorkingSetSize`), the budget is exactly `a`: the
//!    reporter already reserved OS/wired memory, so this policy applies **no
//!    second reserve** on top of a reservation that already happened.
//! 2. **Discrete total, 9/10.** With no availability report and a discrete
//!    device (`unified_memory == false`, e.g. CUDA whose `cuMemGetInfo`
//!    needs a bound context), the budget is `api_total_bytes / 10 * 9` — a
//!    10 % reserve for driver context, allocator overhead and fragmentation.
//! 3. **Unified total, 3/4.** With no availability report and a
//!    unified/shared device (`unified_memory == true`), the budget is
//!    `api_total_bytes / 4 * 3` — a 25 % reserve, because the same pool feeds
//!    host processes and the OS.
//!
//! Division is floor division performed **before** the multiplication, so a
//! `u64` total can never overflow. A zero report yields a zero budget:
//! fail-closed, nothing is admitted and nothing allocates.
//!
//! These policy functions are pure — no device query, no clock, no ambient
//! state — so the registry in a later unit can gate admission on them and
//! tests can pin every arm.
//!
//! An explicit declared budget is accepted only when it does not exceed the
//! driver/runtime API report total, the unreserved ceiling. A zero reported
//! total is fail-closed: derived budgets are zero and every positive declared
//! budget is refused.

use crate::discovery::DeviceMemory;

/// Reserve divisor for a discrete device's API total (10 % held back for
/// driver context, allocator overhead and fragmentation).
const DISCRETE_RESERVE_DIVISOR: u64 = 10;

/// Numerator paired with [`DISCRETE_RESERVE_DIVISOR`] (a discrete device may
/// use 9 of every 10 reported bytes).
const DISCRETE_USABLE_NUMERATOR: u64 = 9;

/// Reserve divisor for a unified/shared device's API total (25 % held back
/// for host processes and the OS on the shared pool).
const UNIFIED_RESERVE_DIVISOR: u64 = 4;

/// Numerator paired with [`UNIFIED_RESERVE_DIVISOR`] (a unified device may
/// use 3 of every 4 reported bytes).
const UNIFIED_USABLE_NUMERATOR: u64 = 3;

/// Bytes this device may budget for inference, from its discovery facts.
///
/// Precedence and reserves are documented at the module level: a reported
/// availability first (no second reserve), otherwise 9/10 of a discrete
/// total, otherwise 3/4 of a unified total. Floor division happens before the
/// multiplication, so no `u64` total can overflow, and a zero report yields a
/// zero budget (fail-closed).
#[must_use]
pub fn usable_budget_bytes(memory: &DeviceMemory, unified_memory: bool) -> u64 {
    if let Some(available_bytes) = memory.available_bytes {
        return available_bytes;
    }
    if unified_memory {
        return memory.api_total_bytes / UNIFIED_RESERVE_DIVISOR * UNIFIED_USABLE_NUMERATOR;
    }
    memory.api_total_bytes / DISCRETE_RESERVE_DIVISOR * DISCRETE_USABLE_NUMERATOR
}

/// The upper safety bound an explicit budget override must stay under: the
/// driver/runtime API report total, unreserved.
///
/// This is a ceiling, never a budget — [`usable_budget_bytes`] is what may be
/// admitted by default.
#[must_use]
pub fn report_ceiling_bytes(memory: &DeviceMemory) -> u64 {
    memory.api_total_bytes
}

/// How a device's inference budget should be selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetRequest {
    /// Derive the budget from availability and the device memory model.
    Derived,
    /// Use an explicit byte count, provided it stays under the report ceiling.
    Declared(u64),
}

/// Facts explaining why a declared budget exceeds the report ceiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetRefusal {
    /// The explicitly requested budget in bytes.
    pub requested_bytes: u64,
    /// The driver/runtime API-reported total in bytes.
    pub ceiling_bytes: u64,
}

/// Resolve a budget request against device memory facts.
///
/// Derived requests use the standard availability/reserve policy. Declared
/// requests are accepted up to and including the API report total.
///
/// # Errors
///
/// Returns [`BudgetRefusal`] when a declared budget exceeds the report
/// ceiling; a derived request never fails.
pub fn resolve_budget(
    request: BudgetRequest,
    memory: &DeviceMemory,
    unified_memory: bool,
) -> Result<u64, BudgetRefusal> {
    match request {
        BudgetRequest::Derived => Ok(usable_budget_bytes(memory, unified_memory)),
        BudgetRequest::Declared(requested_bytes) => {
            let ceiling_bytes = report_ceiling_bytes(memory);
            if requested_bytes <= ceiling_bytes {
                Ok(requested_bytes)
            } else {
                Err(BudgetRefusal {
                    requested_bytes,
                    ceiling_bytes,
                })
            }
        }
    }
}

#[cfg(test)]
#[path = "policy_test.rs"]
mod tests;
