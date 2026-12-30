//! Module-facing intrinsic catalog and driver-integration tests.
//!
//! `radix-intrinsics` owns the immutable receiver/namespace rows, signature recipes, lookup
//! indexes, and MIR classifications exposed here. Callers provide canonical catalog names and
//! value arities excluding the receiver; type-based lookups also need valid IDs in the matching
//! type arena and acyclic alias/access-marker chains. Locale authorization and argument typing
//! belong to semantic analysis, not to this adapter or catalog membership.
//!
//! The re-exports preserve the owner's miss/ambiguity rules and static-row lifetimes without
//! additional checks. Lookup may lazily initialize synchronized indexes but does not emit
//! diagnostics, load files, or launch tools. A matching row does not establish backend support.
//! See `radix-semantic` for signature interpretation and `radix-mir-lower` for MIR construction;
//! local companion tests exercise those consumers through the module driver.

/// Catalog rows, signature recipes, and queries owned by `radix-intrinsics`, forwarded unchanged.
pub use radix_intrinsics::{
    CatalogGenericParam, INTRINSICS, IntrinsicMirKind, IntrinsicParamKind, IntrinsicReceiver, IntrinsicReturnKind,
    MethodIntrinsic, NAMESPACE_INTRINSICS, NamespaceIntrinsic, NamespaceReturnKind, is_atomic_operator_method,
    is_numeric_bitwise_operator, is_numeric_imperativus_operator, lookup_method, lookup_method_for_type,
    lookup_method_generic, lookup_namespace_method, lookup_namespace_method_by_name, mir_atomic_op, mir_collection_op,
    mir_is_higher_order_lista, receivers_for_type,
};

#[cfg(test)]
#[path = "approximata_test.rs"]
mod approximata_tests;

#[cfg(all(test, feature = "mir-core"))]
#[path = "bijection_ratchet_test.rs"]
mod bijection_ratchet_tests;

#[cfg(test)]
#[path = "operator_methods_test.rs"]
mod operator_methods_tests;

#[cfg(test)]
#[path = "potentia_emit_test.rs"]
mod potentia_emit_tests;

#[cfg(test)]
#[path = "registry_test.rs"]
mod registry_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "text_find_execution_test.rs"]
mod text_find_execution_test;

#[cfg(test)]
#[path = "non_native_conversion_regression_test.rs"]
mod non_native_conversion_regression_test;

#[cfg(test)]
#[path = "non_native_clif_parity_test.rs"]
mod non_native_clif_parity_test;
