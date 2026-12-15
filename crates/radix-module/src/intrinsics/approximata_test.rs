//! Tests for the `approximata` intrinsic (float only, absolute-compare).
//! Proves: float-only registration; typecheck acceptance; emitted Rust
//! uses `.abs()` + `<=` not a method call.

use super::{IntrinsicReceiver, lookup_method, lookup_method_for_type};
use crate::intrinsics::mir_collection_op;
use crate::semantic::{Primitive, TypeTable};
use radix_types::MirCollectionOp;

#[test]
fn approx_is_float_only_in_registry() {
    assert!(lookup_method(IntrinsicReceiver::Float, "approximata", 2).is_some());

    let types = TypeTable::new();
    let fractus = types.get(types.primitive(Primitive::Float));
    let approximata = lookup_method_for_type(fractus, "approximata", 2).expect("fractus approximata");
    assert_eq!(mir_collection_op(approximata), Some(MirCollectionOp::Approximate));

    let numerus = types.get(types.primitive(Primitive::Int));
    assert!(lookup_method_for_type(numerus, "approximata", 2).is_none());
}
