//! Intrinsic catalog delegation to the canonical `radix-intrinsics` crate.
//!
//! The Rust backend keeps only target-specific lowering adapters
//! (`expr/call/intrinsics.rs` and siblings). The promoted catalog, its row
//! types, and the lookup surface live in `radix-intrinsics`; this module must
//! not grow parallel tables for promoted intrinsics (audit P6-1).

pub use radix_intrinsics::{
    CatalogGenericDefault, CatalogGenericParam, INTRINSICS, IntrinsicId, IntrinsicMirKind,
    IntrinsicParamKind, IntrinsicReceiver, IntrinsicReturnKind, MethodIntrinsic,
    NAMESPACE_INTRINSICS, NamespaceIntrinsic, NamespaceReturnKind, TENSOR_CONSTRUCTOR_ENTRY,
    is_atomic_operator_method, is_mutating_receiver, is_numeric_bitwise_operator,
    is_numeric_imperativus_operator, lookup_method, lookup_method_for_type,
    lookup_method_for_type_id, lookup_method_generic, lookup_method_named, lookup_namespace_method,
    lookup_namespace_method_by_name, mir_atomic_op, mir_collection_op, mir_is_higher_order_lista,
    receivers_for_type, receivers_for_type_id,
};
pub use radix_types::{MirAtomicOp, MirCollectionOp};
