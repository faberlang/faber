//! Whole-artifact S-expression envelope round trips and header rejections.
//!
//! Each fixture is a structurally coherent artifact; the tests prove the envelope
//! composes the component codecs losslessly and that the same integrity walk that
//! guards postcard decoding guards the text form. The fixtures place their lone
//! function at the invalid `DefId(0)` sentinel, which the postcard wire tolerates but
//! the text definition-band codec refuses, so the tests remap it into the user band
//! before encoding (and keep the eligibility row keyed to the same definition).

use super::envelope::{decode_sexp, encode_sexp};
use crate::test_support::{selective_import_artifact, stub_artifact};
use radix_types::{DefId, USER_DEF_ID_BASE};

/// Move the fixture's sentinel definition into the encodable user band.
fn banded(mut artifact: crate::HirArtifact) -> crate::HirArtifact {
    let remap = |def: DefId| {
        if def.0 == 0 {
            DefId(USER_DEF_ID_BASE + 1)
        } else {
            def
        }
    };
    for item in &mut artifact.hir.items {
        item.def_id = remap(item.def_id);
    }
    artifact.kernel_eligibility.functions = artifact
        .kernel_eligibility
        .functions
        .into_iter()
        .map(|(def, row)| (remap(def), row))
        .collect();
    artifact
}

fn round_trip(artifact: &crate::HirArtifact) -> crate::HirArtifact {
    let text = encode_sexp(artifact).expect("artifact encodes");
    decode_sexp(&text).expect("artifact decodes")
}

#[test]
fn stub_artifact_round_trips_the_envelope() {
    let artifact = banded(stub_artifact());
    let decoded = round_trip(&artifact);
    assert_eq!(
        decoded, artifact,
        "whole-artifact round trip must be lossless"
    );
}

#[test]
fn selective_import_artifact_round_trips_the_envelope() {
    let artifact = banded(selective_import_artifact());
    let decoded = round_trip(&artifact);
    assert_eq!(
        decoded, artifact,
        "import rows must survive the envelope round trip"
    );
}

#[test]
fn callable_discipline_survives_all_unit_codecs() {
    let mut artifact = banded(stub_artifact());
    artifact
        .callable_discipline
        .push(crate::CallableDisciplineWire {
            key: crate::CallableDisciplineKeyWire::Function(artifact.hir.items[0].def_id),
            authored_pure: false,
            authored_static: false,
            settled_pure: true,
            settled_static: true,
        });
    assert_eq!(round_trip(&artifact), artifact);
    assert_eq!(
        crate::decode(&crate::encode(&artifact).unwrap()).unwrap(),
        artifact
    );
    assert_eq!(
        crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap())
            .unwrap(),
        artifact
    );
}

#[test]
fn callable_discipline_rejects_unknown_and_duplicate_keys() {
    use crate::{CallableDisciplineKeyWire as Key, CallableDisciplineWire, HirArtifactError};

    let mut artifact = banded(stub_artifact());
    let fact = CallableDisciplineWire {
        key: Key::Function(artifact.hir.items[0].def_id),
        authored_pure: false,
        authored_static: false,
        settled_pure: true,
        settled_static: true,
    };
    for invalid_key in [Key::Closure(radix_types::HirId(0)), fact.key] {
        artifact.callable_discipline = vec![
            fact,
            CallableDisciplineWire {
                key: invalid_key,
                ..fact
            },
        ];
        let text = encode_sexp(&artifact).unwrap();
        assert!(matches!(
            decode_sexp(&text),
            Err(HirArtifactError::MalformedSnapshot {
                kind: "callable discipline",
                ..
            })
        ));
    }
}

#[test]
fn envelope_rejects_a_foreign_schema_version() {
    let mut artifact = banded(stub_artifact());
    artifact.schema_version -= 1;
    let text = encode_sexp(&artifact).expect("artifact encodes");
    let error = decode_sexp(&text).expect_err("stale version must be refused");
    assert!(
        matches!(
            error,
            crate::HirArtifactError::UnsupportedSchemaVersion { .. }
        ),
        "expected a schema-version rejection, got {error:?}"
    );
}

#[test]
fn envelope_rejects_a_foreign_wire_shape() {
    let mut artifact = banded(stub_artifact());
    artifact.shape_hash ^= 1;
    let text = encode_sexp(&artifact).expect("artifact encodes");
    let error = decode_sexp(&text).expect_err("shape drift must be refused");
    assert!(
        matches!(error, crate::HirArtifactError::UnsupportedWireShape { .. }),
        "expected a wire-shape rejection, got {error:?}"
    );
}

#[test]
fn envelope_rejects_trailing_text() {
    let artifact = banded(stub_artifact());
    let text = format!(
        "{} (extra)",
        encode_sexp(&artifact).expect("artifact encodes")
    );
    assert!(
        decode_sexp(&text).is_err(),
        "trailing content must be refused"
    );
}

#[test]
fn envelope_rejects_a_dangling_discard_expression() {
    let mut artifact = banded(stub_artifact());
    // The stub module carries exactly one item node (HirId 0); a discard row
    // naming an absent expression must fail the integrity walk after decode.
    artifact.discard_binding_exprs.push(radix_hir::HirId(99));
    let text = encode_sexp(&artifact).expect("artifact encodes");
    assert!(
        decode_sexp(&text).is_err(),
        "a discard row naming no module node must be refused"
    );
}

#[test]
fn sexp_envelope_rejects_malformed_payload_arities() {
    use super::{node, parse_text};
    use handroll::sexp::Sexp;

    fn child<'a>(value: &'a mut Sexp, tag: &str) -> &'a mut Vec<Sexp> {
        let Sexp::List(items) = value else {
            panic!("expected list")
        };
        let value = items.iter_mut().find(|v| matches!(v, Sexp::List(xs) if matches!(xs.first(), Some(Sexp::Symbol(s)) if s == tag))).expect("section exists");
        let Sexp::List(items) = value else {
            unreachable!()
        };
        items
    }
    let text = encode_sexp(&banded(stub_artifact())).unwrap();
    for payload in [
        node("tuple-label", []),
        node("embed", []),
        node(
            "tuple-label",
            [Sexp::Uint(0), Sexp::Str("x".into()), Sexp::Uint(1)],
        ),
    ] {
        let mut document = parse_text(&text).unwrap();
        let Sexp::List(root) = &mut document else {
            panic!("artifact")
        };
        let presentation = root.iter_mut().find(|v| matches!(v, Sexp::List(xs) if matches!(xs.first(), Some(Sexp::Symbol(s)) if s == "presentation"))).unwrap();
        let exprs = child(presentation, "exprs");
        let payloads = exprs.iter_mut().find(|v| matches!(v, Sexp::List(xs) if matches!(xs.first(), Some(Sexp::Symbol(s)) if s == "payloads"))).unwrap();
        let Sexp::List(payloads) = payloads else {
            unreachable!()
        };
        payloads.push(payload);
        assert!(matches!(
            decode_sexp(&document.to_string_pretty()),
            Err(crate::HirArtifactError::MalformedSnapshot { detail, .. }) if detail == "node arity mismatch"
        ));
    }
}

#[test]
fn sexp_envelope_rejects_malformed_authored_type_variants() {
    use super::{node, parse_text};
    use handroll::sexp::Sexp;

    let text = encode_sexp(&banded(stub_artifact())).expect("artifact encodes");
    let valid_slot = node("declared", []);
    let valid_form = node(
        "form",
        [
            Sexp::Uint(0),
            Sexp::Symbol("infer".into()),
            node("args", []),
            Sexp::Nil,
        ],
    );
    let malformed_forms = [
        node(
            "form",
            [
                Sexp::Uint(0),
                node("semantic", []),
                node("args", []),
                Sexp::Nil,
            ],
        ),
        node(
            "form",
            [
                Sexp::Uint(0),
                Sexp::Symbol("infer".into()),
                node("args", [node("range", [])]),
                Sexp::Nil,
            ],
        ),
    ];
    let cases = std::iter::once((node("parameter", []), valid_form)).chain(
        malformed_forms
            .into_iter()
            .map(|form| (valid_slot.clone(), form)),
    );
    for (slot, form) in cases {
        let mut document = parse_text(&text).expect("artifact parses");
        let Sexp::List(root) = &mut document else {
            panic!("artifact")
        };
        let presentation = root.iter_mut().find(|v| matches!(v, Sexp::List(xs) if matches!(xs.first(), Some(Sexp::Symbol(s)) if s == "presentation"))).expect("presentation");
        let Sexp::List(sections) = presentation else {
            unreachable!()
        };
        let authored = sections.iter_mut().find(|v| matches!(v, Sexp::List(xs) if matches!(xs.first(), Some(Sexp::Symbol(s)) if s == "authored-types"))).expect("authored types");
        let Sexp::List(authored) = authored else {
            unreachable!()
        };
        authored.push(node(
            "authored",
            [node("site", [node("hir", [Sexp::Uint(0)]), slot]), form],
        ));
        let error =
            decode_sexp(&document.to_string_pretty()).expect_err("malformed arity rejected");
        assert!(
            matches!(error, crate::HirArtifactError::MalformedSnapshot { detail, .. } if detail == "node arity mismatch")
        );
    }
}

#[test]
fn portable_policy_round_trips_sexp_and_binary_codecs() {
    let mut artifact = banded(stub_artifact());
    artifact.portable_policy = "neutral-v1:reader-digest".to_owned();
    assert_eq!(
        round_trip(&artifact).portable_policy,
        artifact.portable_policy
    );
    let binary = crate::encode(&artifact).unwrap();
    assert_eq!(
        crate::decode(&binary).unwrap().portable_policy,
        artifact.portable_policy
    );
    let msgpack = crate::msgpack::encode_msgpack(&artifact).unwrap();
    assert_eq!(
        crate::msgpack::decode_msgpack(&msgpack)
            .unwrap()
            .portable_policy,
        artifact.portable_policy
    );
}
