//! AIR value naming helpers: monotonic ID allocation and stable textual names.
//!
//! Provides `AirNameAllocator` for per-function value IDs and `AirNames` for
//! human-readable dump labels. Owns no name resolution, no scoping rules,
//! and no symbol-table management.

use crate::AirValueId;

/// Monotonic allocator for AIR value IDs within one function.
#[derive(Debug, Default)]
pub struct AirNameAllocator {
    next_value: u32,
}

impl AirNameAllocator {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn value(&mut self) -> AirValueId {
        let id = AirValueId(self.next_value);
        self.next_value += 1;
        id
    }
}

/// Stable textual names for AIR dumps and tests.
pub struct AirNames;

impl AirNames {
    #[must_use]
    pub fn value(id: AirValueId) -> String {
        format!("a{}", id.0)
    }
}

/// Symbol pattern for generated AIR-lane backward companion functions.
///
/// `{primal}` is replaced with the primal function name at generation time.
pub const AIR_BACKWARD_SYMBOL_PATTERN: &str = "__faber_grad_v1_{primal}_backward";

/// Build a backward companion symbol name from a primal function name.
#[must_use]
pub fn backward_symbol(primal_name: &str) -> String {
    AIR_BACKWARD_SYMBOL_PATTERN.replace("{primal}", primal_name)
}

#[cfg(test)]
#[path = "names_test.rs"]
mod tests;
