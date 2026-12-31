//! Test-only observations of interval state at binding reads during typechecking.
//!
//! `access::check_path` calls `observe` for bindings visible to the checker. Each named read
//! appends an owned interval snapshot to a thread-local log in checker traversal order, not
//! runtime execution order. Flow/producer tests clear the log before analyzing a fixture, then
//! query by resolved spelling. Missing names or an absent interner skip an observation.
//! Only `check_path`'s already-visible binding branch observes reads, not constants, function
//! names, or resolver fallback. Bare assignment targets bypass it; expressions inside projected
//! targets can still be observed. Snapshots come from `RangeFlow::get`, not `range_of_expr`:
//! declared integer limits and immutable paths' symbolic self-bounds are not added to the log.
//!
//! The log is not analysis state: it never changes facts, HIR, or diagnostics and performs no
//! I/O. It is compiled only for tests and is not cleared automatically between analyses.

use std::cell::{Cell, RefCell};

use super::flow_range::IntRange;
use super::*;

thread_local! {
    // Names are owned because the fixture's interner can disappear before assertions run.
    // `None` distinguishes an observed read with no interval from an unobserved read.
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static READS: RefCell<Vec<(String, Option<IntRange>)>> = const { RefCell::new(Vec::new()) };
}

/// Clear only this thread's log; call before each fixture to avoid mixing independent analyses.
/// Does not reset the checker or any flow facts. Other test threads retain their own logs.
#[doc(hidden)]
pub fn clear_reads() {
    ACTIVE.with(|active| active.set(true));
    READS.with(|reads| reads.borrow_mut().clear());
}

/// Clone this thread's observations matching a binding's spelling, in observation order.
///
/// An empty vector means no matching observed reads. Each `None` is a real read with no
/// recorded interval; an interval with an absent endpoint is only unbounded on that side.
/// Different shadowed bindings with the same spelling are deliberately not distinguished.
/// Querying does not consume entries; the returned clones survive later observations or clears.
#[doc(hidden)]
pub fn reads_of(name: &str) -> Vec<Option<IntRange>> {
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
/// `def_id` must be from this checker's definition namespace, with any symbol resolved by its
/// own interner. The copied interval describes this typing point even if later effects kill it.
pub(super) fn observe(checker: &TypeChecker<'_>, def_id: DefId) {
    if !ACTIVE.with(Cell::get) {
        return;
    }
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
    let range = checker.flow.range_flow.get(def_id).cloned();
    READS.with(|reads| {
        reads
            .borrow_mut()
            .push((interner.resolve(name).to_owned(), range));
    });
}
