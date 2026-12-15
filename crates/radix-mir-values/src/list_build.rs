//! List construction over MIR value carriers.

use crate::Value;
use std::cell::RefCell;
use std::rc::Rc;

/// Check a source count before allocating a prefilled list.
///
/// A negative or unrepresentable count returns `None` so the caller can take its
/// runtime trap path without converting a negative integer to a large allocation.
pub fn checked_prefill_list(count: i64, value: Value) -> Option<Value> {
    usize::try_from(count)
        .ok()
        .map(|count| prefill_list(count, value))
}

/// Build a list by cloning the supplied value for each element.
///
/// The caller must check that the source count is nonnegative and representable before
/// converting it to `usize`. Cloning a shared carrier preserves its aliases; the resulting
/// outer list itself has fresh storage.
pub fn prefill_list(count: usize, value: Value) -> Value {
    Value::Array(Rc::new(RefCell::new(vec![value; count])))
}

#[cfg(test)]
#[path = "list_build_test.rs"]
mod tests;
