//! Route classification for Rust package runtime planning, not runtime dispatch itself.
//!
//! Exact route strings are partitioned into builtin, shared native-leaf, and host-required
//! coverage. `cargo::package_host_selection_diagnostic` rejects the remaining routes before
//! generating a manifest. The predicates only inspect names: they neither validate request
//! payloads nor perform effects. Keep builtin coverage aligned with `runtime/rust/src/frame.rs`;
//! shared native-leaf coverage belongs to `faber_leaf::is_route`. All helpers are compiled only
//! with `hir-rust`; they are not a capability catalog for other output families. Matching is
//! case-sensitive with no trimming or namespace-prefix fallback, and host-required means outside
//! this generated runtime's coverage, not that a usable host provider has been selected.

#[cfg(feature = "hir-rust")]
use std::collections::BTreeSet;

/// Whether a route is handled directly by the generated program's Rust runtime.
///
/// Only `runtime:echo` and the terminal `processus:exi` route match; unknown names return
/// `false`. This is a coverage predicate, not a check that a particular request will succeed.
/// The classifier itself never echoes data or performs the terminal process exit.
#[cfg(feature = "hir-rust")]
pub(crate) fn is_builtin_ad_route(route: &str) -> bool {
    matches!(route, "runtime:echo" | "processus:exi")
}

/// Whether the shared native-leaf catalog recognizes the exact route string.
///
/// Delegates to `faber_leaf::is_route` rather than maintaining a second list of operations.
/// A recognized route may still fail at execution because of its arguments or environment.
/// No leaf implementation is invoked and no platform resource is probed by this predicate.
#[cfg(feature = "hir-rust")]
#[must_use]
pub(crate) fn is_leaf_ad_route(route: &str) -> bool {
    faber_leaf::is_route(route)
}

/// Return a sorted, owned set of routes outside builtin and shared native-leaf coverage.
///
/// The Rust package planner normally supplies its collected non-`runtime:` routes, but this
/// function applies the same exact-name classification to every supplied string. Empty input,
/// or input entirely covered by the two predicates, yields an empty set and no host requirement.
/// This function emits no diagnostic; the manifest planner decides how to report the remainder.
/// The input is not modified. Returned strings retain their original spelling and lexical order;
/// this function does not remove Faber-served routes that the planner handles separately.
#[cfg(feature = "hir-rust")]
pub(crate) fn host_required_routes(routes: &BTreeSet<String>) -> BTreeSet<String> {
    routes
        .iter()
        .filter(|route| !is_builtin_ad_route(route) && !is_leaf_ad_route(route))
        .cloned()
        .collect()
}

#[cfg(all(test, feature = "hir-rust"))]
#[path = "dispatch_test.rs"]
mod tests;
