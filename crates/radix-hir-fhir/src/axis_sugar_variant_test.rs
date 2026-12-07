//! Arg-extremum axis-sugar presentation variants on the FHIR wire (schema 77).

use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{decode_sexp as decode, encode_sexp as encode};
use radix_hir::{HirAxisMethod, HirAxisSugar, HirId};

#[test]
fn arg_extremum_axis_sugar_round_trips() {
    let mut artifact = stub_artifact();
    artifact.presentation.loops.axis_sugar.push(HirAxisSugar {
        id: HirId(0),
        axis: 1,
        method: HirAxisMethod::ArgMax,
    });

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    assert_eq!(
        decoded.presentation.loops.axis_sugar,
        artifact.presentation.loops.axis_sugar
    );
    assert!(crate::artifact::SCHEMA_VERSION >= 77);
}
