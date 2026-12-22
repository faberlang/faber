//! `lista` window helpers for generated Rust (list range copies).

/// `list[start‥end]` stepped by `step`: a fresh list copied from the window.
///
/// WHY: a range index must lie fully inside the list, exactly as on the MIR
/// runner (`list range {start}‥{end} outside 0‥{len}`); it never clamps. An
/// empty range at the end is allowed. `end` is already exclusive (an inclusive
/// range adds one at the call site); `step` is at least one. The bounds stay
/// widened (`u128`) until the range check and narrow only to copy, so an
/// inclusive end advanced past `usize::MAX` reports its exact successor.
///
/// # Panics
///
/// When `start > end` or `end` is past the last item.
#[must_use]
#[track_caller]
pub fn window<T: Clone>(items: &[T], start: u128, end: u128, step: usize) -> Vec<T> {
    let len = items.len() as u128;
    if start > end || end > len {
        crate::trap::fail(format_args!(
            "list range {start}‥{end} outside 0‥{}",
            items.len()
        ));
    }
    let (Ok(start), Ok(end)) = (usize::try_from(start), usize::try_from(end)) else {
        crate::trap::unreachable("window bounds within the length narrow to usize");
    };
    items[start..end]
        .iter()
        .step_by(step.max(1))
        .cloned()
        .collect()
}

#[cfg(test)]
#[path = "lista_window_test.rs"]
mod tests;
