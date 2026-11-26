//! FHIR wire round-trip tests for `Type::Words` (schema 85).

use crate::artifact::SCHEMA_VERSION;
use crate::decode::{decode, encode};
use crate::test_support::stub_artifact;
use radix_types::{IndexExpr, Type, TypeTable};

#[test]
fn words_type_round_trips_through_fhir() {
    const { assert!(SCHEMA_VERSION >= 85) };
    let mut types = TypeTable::new();
    let count4 = types.intern_index(IndexExpr::Literal(4));
    let w4 = types.words(count4);
    let sym = radix_lexer::Symbol(0);
    let param_n = types.intern_index(IndexExpr::Param(sym));
    let wn = types.words(param_n);

    let mut artifact = stub_artifact();
    artifact.types = types.snapshot();

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    assert_eq!(artifact, decoded);

    let restored = TypeTable::from_snapshot(decoded.types).expect("restore");
    assert!(matches!(restored.get(w4), Type::Words { .. }));
    assert!(matches!(restored.get(wn), Type::Words { .. }));
    assert_eq!(restored.first_authored_words(), Some(count4));
}
