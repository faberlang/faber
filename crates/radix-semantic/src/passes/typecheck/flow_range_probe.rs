//! Test-only observations of interval state at binding reads during typechecking.
//!
//! `access::check_path` calls `observe` for bindings visible to the checker. Each named read
//! appends an owned interval snapshot to a thread-local log in checker traversal order, not
//! runtime execution order. Flow/producer tests clear the log before analyzing a fixture, then
//! query by resolved spelling. Missing names or an absent interner skip an observation.
//!
//! The log is not analysis state: it never changes facts, HIR, or diagnostics and performs no
//! I/O. It is compiled only for tests and is not cleared automatically between analyses.

#![cfg(test)]

use std::cell::RefCell;

use super::flow_range::IntRange;
use super::*;

thread_local! {
    // Names are owned because the fixture's interner can disappear before assertions run.
    // `None` distinguishes an observed read with no interval from an unobserved read.
    static READS: RefCell<Vec<(String, Option<IntRange>)>> = const { RefCell::new(Vec::new()) };
}

/// Clear only this thread's log; call before each fixture to avoid mixing independent analyses.
pub(super) fn clear_reads() {
    READS.with(|reads| reads.borrow_mut().clear());
}

/// Clone this thread's observations matching a binding's spelling, in observation order.
///
/// An empty vector means no matching observed reads. Each `None` is a real read with no
/// recorded interval; an interval with an absent endpoint is only unbounded on that side.
/// Different shadowed bindings with the same spelling are deliberately not distinguished.
pub(super) fn reads_of(name: &str) -> Vec<Option<IntRange>> {
    READS.with(|reads| {
        reads
            .borrow()
            .iter()
            .filter(|(read, _)| read == name)
            .map(|(_, range)| range.clone())
            .collect()
    })
}

/// Append the current fact for a binding ID belonging to this checker.
/// Resolve its display name from checker-local names first, then resolver symbols. Missing
/// naming data or interner is a silent no-op; a missing fact is recorded as `None`.
pub(super) fn observe(checker: &TypeChecker<'_>, def_id: DefId) {
    // Checker-recorded names take priority; resolver symbols cover bindings whose names
    // were not recorded locally.
    let name = checker.binding_names.get(&def_id).copied().or_else(|| {
        checker
            .resolver
            .get_symbol(def_id)
            .map(|symbol| symbol.name)
    });
    let (Some(interner), Some(name)) = (checker.interner, name) else {
        return;
    };
    let range = checker.range_flow.get(def_id).cloned();
    READS.with(|reads| {
        reads
            .borrow_mut()
            .push((interner.resolve(name).to_owned(), range));
    });
}
