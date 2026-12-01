//! List construction over MIR value carriers.

use crate::Value;
use std::cell::RefCell;
use std::rc::Rc;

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
