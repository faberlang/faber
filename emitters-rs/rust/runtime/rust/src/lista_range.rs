//! Faber `list<T, size lo‥hi>` runtime helpers: a length range on the plain
//! `Vec<T>` carrier.
//!
//! A length range is a store rule, not a different container. The list is an
//! ordinary `Vec<T>`; these helpers apply the range where the list grows,
//! shrinks or is built from another list. Each returns the failure as a
//! `&'static str` so generated code can route it onto the alternate return
//! channel or abort, the same as the interpreter's checked helpers (need
//! 2fc3aac7). A failed call leaves the list unchanged.

/// Message for a push past the maximum of a length range.
pub const PUSH_PAST_MAXIMUM: &str = "list length range: push past the maximum";

/// Message for a removal below the minimum of a length range.
pub const REMOVE_BELOW_MINIMUM: &str = "list length range: removal below the minimum";

/// Message for a list whose length is outside the destination range.
pub const LENGTH_OUT_OF_RANGE: &str = "list to ranged list conversion failed";

/// Append `item` unless the list already holds `max` elements.
///
/// # Errors
/// Returns [`PUSH_PAST_MAXIMUM`] when the list is full; the list is unchanged.
pub fn push<T>(items: &mut Vec<T>, item: T, max: usize) -> Result<(), &'static str> {
    if items.len() >= max {
        return Err(PUSH_PAST_MAXIMUM);
    }
    items.push(item);
    Ok(())
}

/// Remove and return the first element unless the list holds only `min`.
///
/// # Errors
/// Returns [`REMOVE_BELOW_MINIMUM`] at the minimum; the list is unchanged.
pub fn remove_first<T>(items: &mut Vec<T>, min: usize) -> Result<T, &'static str> {
    if items.len() <= min || items.is_empty() {
        return Err(REMOVE_BELOW_MINIMUM);
    }
    Ok(items.remove(0))
}

/// Remove and return the last element unless the list holds only `min`.
///
/// # Errors
/// Returns [`REMOVE_BELOW_MINIMUM`] at the minimum; the list is unchanged.
pub fn remove_last<T>(items: &mut Vec<T>, min: usize) -> Result<T, &'static str> {
    if items.len() <= min {
        return Err(REMOVE_BELOW_MINIMUM);
    }
    items.pop().ok_or(REMOVE_BELOW_MINIMUM)
}

/// Copy `items` into a new list when its length is in `min..=max`
/// (`max` of `None` is `∞`).
///
/// # Errors
/// Returns [`LENGTH_OUT_OF_RANGE`] when the length is outside the range.
pub fn checked<T: Clone>(
    items: &[T],
    min: usize,
    max: Option<usize>,
) -> Result<Vec<T>, &'static str> {
    if items.len() < min || max.is_some_and(|max| items.len() > max) {
        return Err(LENGTH_OUT_OF_RANGE);
    }
    Ok(items.to_vec())
}

#[cfg(test)]
#[path = "lista_range_test.rs"]
mod tests;
