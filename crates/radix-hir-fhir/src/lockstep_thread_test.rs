//! A lockstep walk's `thread lane` directive rides the wire as data in every
//! codec: mode and domain round-trip, and the previous schema is refused.
use super::*;
use crate::test_support::stub_artifact;
use radix_hir::*;
use radix_lexer::{Span, Symbol};

fn int_lit(id: u32, value: i64) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value.unsigned_abs())),
        ty: None,
        span: Span::default(),
    }
}

fn threaded_lockstep(thread: Option<HirFilum>, first: Symbol, second: Symbol) -> HirExpression {
    HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![int_lit(21, 1), int_lit(22, 2)],
            coordinates: Vec::new(),
            bindings: vec![(DefId(51), first), (DefId(52), second)],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
            thread,
        },
        ty: None,
        span: Span::default(),
    }
}

fn artifact_with(thread: HirFilum) -> HirArtifact {
    let mut artifact = stub_artifact();
    let function_id = DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.hir.items[0].def_id = function_id;
    artifact.kernel_eligibility.functions[0].0 = function_id;
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact must contain a function");
    };
    function.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Expr(threaded_lockstep(Some(thread), Symbol(0), Symbol(1))),
            span: Span::default(),
        }],
        None,
        Span::default(),
    ));
    artifact
}

#[test]
fn lockstep_thread_mode_and_domain_round_trip_in_both_codecs() {
    for (mode, domain) in [(HirFilumMode::Lane, 7), (HirFilumMode::Group, 44)] {
        let artifact = artifact_with(HirFilum { mode, domain });
        let bytes = crate::encode(&artifact).expect("encode threaded lockstep");
        assert_eq!(
            crate::decode(&bytes).expect("decode threaded lockstep"),
            artifact
        );
        let text = crate::encode_sexp(&artifact).expect("encode threaded lockstep as text");
        assert_eq!(
            crate::decode_sexp(&text).expect("decode threaded lockstep from text"),
            artifact
        );
    }
}

#[test]
fn lockstep_thread_round_trips_through_the_sexp_codec() {
    let mut i = radix_lexer::Interner::new();
    let first = i.intern("a");
    let second = i.intern("b");
    let types = radix_types::TypeTable::new();
    for (mode, domain) in [(HirFilumMode::Lane, 7), (HirFilumMode::Group, 44)] {
        let e = threaded_lockstep(Some(HirFilum { mode, domain }), first, second);
        let wire = crate::sexp::encode_hir_expression(&e, &i).unwrap();
        assert!(
            format!("{wire:?}").contains("thread"),
            "the directive must ride the s-expression: {wire:?}"
        );
        assert_eq!(
            crate::sexp::decode_hir_expression(&wire, &mut i, &types).unwrap(),
            e
        );
    }
    let plain = threaded_lockstep(None, first, second);
    let wire = crate::sexp::encode_hir_expression(&plain, &i).unwrap();
    assert_eq!(
        crate::sexp::decode_hir_expression(&wire, &mut i, &types).unwrap(),
        plain
    );
}

#[test]
fn the_wire_schema_version_covers_the_lockstep_thread_directive() {
    const {
        assert!(
            SCHEMA_VERSION >= 154,
            "the lockstep walk's thread lane rides the wire as data from schema 154"
        );
    }
}

#[test]
fn lockstep_thread_rejects_the_immediately_previous_schema_in_both_codecs() {
    let previous = SCHEMA_VERSION - 1;
    let mut artifact = artifact_with(HirFilum {
        mode: HirFilumMode::Lane,
        domain: 7,
    });
    artifact.schema_version = previous;
    let bytes = crate::decode::encode(&artifact).expect("encode old schema header");
    assert!(matches!(
        crate::decode::decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected })
            if found == previous && expected == SCHEMA_VERSION
    ));
    let bytes = format!("(artifact (header {previous} {}))", artifact.shape_hash);
    assert!(matches!(
        crate::decode_sexp(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected })
            if found == previous && expected == SCHEMA_VERSION
    ));
    let text = crate::encode_sexp(&artifact).expect("encode old schema field");
    assert!(matches!(
        crate::decode_sexp(&text),
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected })
            if found == previous && expected == SCHEMA_VERSION
    ));
}
