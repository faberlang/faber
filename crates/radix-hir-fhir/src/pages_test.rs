//! FHIR wire round-trip tests for `Type::Pages` (schema 86).

use crate::artifact::SCHEMA_VERSION;
use crate::decode::{decode, encode};
use crate::test_support::stub_artifact;
use radix_types::{IndexExpr, Type, TypeTable};

#[test]
fn pages_type_round_trips_through_fhir() {
    const { assert!(SCHEMA_VERSION >= 86) };
    let mut types = TypeTable::new();
    let count4 = types.intern_index(IndexExpr::Literal(4));
    let p4 = types.pages(count4);
    let sym = radix_lexer::Symbol(0);
    let param_n = types.intern_index(IndexExpr::Param(sym));
    let pn = types.pages(param_n);

    let mut artifact = stub_artifact();
    artifact.types = types.snapshot();

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    assert_eq!(artifact, decoded);

    let restored = TypeTable::from_snapshot(decoded.types).expect("restore");
    assert!(matches!(restored.get(p4), Type::Pages { .. }));
    assert!(matches!(restored.get(pn), Type::Pages { .. }));
    assert!(restored.is_aliasing_container(p4));
    assert!(restored.is_bounded_buffer(p4));
    assert_eq!(restored.first_authored_pages(), Some(count4));
}
