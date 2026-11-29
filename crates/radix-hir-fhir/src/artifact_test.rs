use super::*;
use crate::test_support::{selective_import_artifact, stub_artifact, transfer_artifact};

#[test]
fn hir_artifact_round_trip() {
    let original = stub_artifact();
    let bytes = postcard::to_allocvec(&original).expect("serialize HirArtifact");
    let deserialized: HirArtifact = postcard::from_bytes(&bytes).expect("deserialize HirArtifact");
    assert_eq!(original.schema_version, SCHEMA_VERSION);
    assert_eq!(original, deserialized);
}

#[test]
fn test_hook_presentation_round_trips_through_fhir_validation() {
    let mut artifact = stub_artifact();
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact must contain a function");
    };
    function.body = Some(radix_hir::HirBlock::default());
    function.test = Some(radix_hir::HirTestMetadata {
        name: radix_lexer::Symbol(1),
        suite_path: vec![radix_lexer::Symbol(1)],
        modifiers: Vec::new(),
        case_body: Some(radix_hir::HirTestBodyBoundary { start: 0, end: 0 }),
        span: Span::default(),
    });
    artifact
        .presentation
        .test_hooks
        .push(radix_hir::HirTestHook {
            suite_path: vec![radix_lexer::Symbol(1)],
            kind: radix_hir::HirTestHookKind::Postparabit,
            all: true,
            body: radix_hir::HirBlock::default(),
            span: Span::default(),
        });

    let bytes = crate::decode::encode(&artifact).expect("encode test-hook artifact");
    let decoded = crate::decode::decode(&bytes).expect("validate test-hook artifact");
    assert_eq!(decoded.schema_version, SCHEMA_VERSION);
    assert_eq!(decoded.hir.items, artifact.hir.items);
    assert_eq!(
        decoded.presentation.test_hooks,
        artifact.presentation.test_hooks
    );
}

#[test]
fn reduction_node_round_trips_through_fhir_validation() {
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
        HirReductionOp, HirStatement, HirStatementKind,
    };
    use radix_types::{Primitive, TypeTable};

    let mut artifact = stub_artifact();
    let types = TypeTable::new();
    let number_type = types.primitive(Primitive::Numerus);
    artifact.types = types.snapshot();

    let expression = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: Some(number_type),
                span: Span::default(),
            }),
            lockstep: vec![radix_hir::HirReductionLockstep {
                source: HirExpression {
                    id: HirId(4),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                    ty: Some(number_type),
                    span: Span::default(),
                },
                binding: (radix_types::DefId(44), radix_lexer::Symbol(1)),
            }],
            coordinates: Vec::new(),
            walk_coordinates: vec![(radix_types::DefId(45), radix_lexer::Symbol(1))],
            group: None,
            filum: false,
            binding: Some((radix_types::DefId(46), radix_lexer::Symbol(1))),
            filter: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(12),
                    kind: HirStatementKind::Redde(Some(HirExpression {
                        id: HirId(13),
                        kind: HirExpressionKind::Path(radix_types::DefId(46)),
                        ty: Some(number_type),
                        span: Span::default(),
                    })),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            )),
            identity: None,
            mutable: false,
            prelude: vec![HirStatement {
                id: HirId(10),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: radix_types::DefId(46),
                    name: radix_lexer::Symbol(1),
                    ty: Some(number_type),
                    init: Some(HirExpression {
                        id: HirId(11),
                        kind: HirExpressionKind::Path(radix_types::DefId(47)),
                        ty: Some(number_type),
                        span: Span::default(),
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span: Span::default(),
            }],
            raw_binding: Some((radix_types::DefId(47), radix_lexer::Symbol(1))),
        },
        ty: Some(number_type),
        span: Span::default(),
    };
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Expr(expression),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact must contain a function");
    };
    function.body = Some(body);

    let bytes = crate::decode::encode(&artifact).expect("encode Reduction artifact");
    let decoded = crate::decode::decode(&bytes).expect("validate Reduction artifact");
    let radix_hir::HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("decoded artifact must contain a function");
    };
    let HirStatementKind::Expr(expression) = &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!("decoded body must contain an expression");
    };
    assert!(matches!(
        &expression.kind,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            lockstep,
            walk_coordinates,
            prelude,
            raw_binding,
            ..
        } if lockstep.len() == 1
            && lockstep[0].source.id == HirId(4)
            && lockstep[0].binding.0 == radix_types::DefId(44)
            && walk_coordinates.as_slice()
                == [(radix_types::DefId(45), radix_lexer::Symbol(1))]
            && prelude.len() == 1
            && raw_binding == &Some((radix_types::DefId(47), radix_lexer::Symbol(1)))
    ));

    // A reduction nested in a filter contributes its own definitions and nodes.
    let mut nested = expression.clone();
    nested.id = HirId(20);
    let HirExpressionKind::Reduction {
        binding,
        raw_binding,
        prelude,
        body,
        ..
    } = &mut nested.kind
    else {
        unreachable!();
    };
    *binding = Some((radix_types::DefId(146), radix_lexer::Symbol(1)));
    *raw_binding = Some((radix_types::DefId(147), radix_lexer::Symbol(1)));
    let HirStatementKind::Local(local) = &mut prelude[0].kind else {
        unreachable!()
    };
    local.def_id = radix_types::DefId(146);
    local.init.as_mut().unwrap().kind = HirExpressionKind::Path(radix_types::DefId(147));
    let HirStatementKind::Redde(Some(value)) = &mut body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    value.kind = HirExpressionKind::Path(radix_types::DefId(146));
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { filter, .. } = &mut outer.kind else {
        unreachable!()
    };
    *filter = Some(Box::new(nested));
    let bytes = crate::encode(&artifact).unwrap();
    crate::decode(&bytes).expect("nested filter reduction must validate");

    // The same serialized tree can live exclusively in a test hook.
    let mut hook_artifact = artifact.clone();
    let radix_hir::HirItemKind::Function(function) = &mut hook_artifact.hir.items[0].kind else {
        unreachable!()
    };
    let hook_body = function.body.take().unwrap();
    function.body = Some(HirBlock::default());
    function.test = Some(radix_hir::HirTestMetadata {
        name: radix_lexer::Symbol(1),
        suite_path: vec![radix_lexer::Symbol(1)],
        modifiers: Vec::new(),
        case_body: Some(radix_hir::HirTestBodyBoundary { start: 0, end: 0 }),
        span: Span::default(),
    });
    hook_artifact
        .presentation
        .test_hooks
        .push(radix_hir::HirTestHook {
            suite_path: vec![radix_lexer::Symbol(1)],
            kind: radix_hir::HirTestHookKind::Postparabit,
            all: true,
            body: hook_body,
            span: Span::default(),
        });
    let bytes = crate::encode(&hook_artifact).unwrap();
    crate::decode(&bytes).expect("test hook reduction must validate");
    let HirStatementKind::Expr(hook_expr) =
        &mut hook_artifact.presentation.test_hooks[0].body.statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction {
        raw_binding: Some((_, name)),
        ..
    } = &mut hook_expr.kind
    else {
        unreachable!()
    };
    *name = radix_lexer::Symbol(999);
    let bytes = crate::encode(&hook_artifact).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::DanglingIndex {
            kind: "Symbol",
            index: 999,
            ..
        })
    ));

    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction {
        filter: Some(nested),
        ..
    } = &mut outer.kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction {
        raw_binding: Some((_, name)),
        ..
    } = &mut nested.kind
    else {
        unreachable!()
    };
    *name = radix_lexer::Symbol(999);
    let bytes = crate::encode(&artifact).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::DanglingIndex {
            kind: "Symbol",
            index: 999,
            ..
        })
    ));
}

/// IL-3 FHIR inventory row: this crate owns binary postcard/MessagePack
/// artifacts, not a JSON emitter. The binary artifact path preserves an IEEE
/// non-finite carrier; any JSON-facing boundary must reject it explicitly
/// rather than inherit a `null`/`0` coercion.
#[test]
fn non_finite_float_fhir_binary_posture_is_explicit() {
    let mut original = stub_artifact();
    original.hir.entry = Some(radix_hir::HirBlock::simple(
        vec![radix_hir::HirStatement {
            id: radix_hir::HirId(1),
            kind: radix_hir::HirStatementKind::Expr(radix_hir::HirExpression {
                id: radix_hir::HirId(2),
                kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Float(
                    f64::INFINITY,
                )),
                ty: None,
                span: radix_lexer::Span::default(),
            }),
            span: radix_lexer::Span::default(),
        }],
        None,
        radix_lexer::Span::default(),
    ));

    let bytes = postcard::to_allocvec(&original).expect("serialize non-finite binary artifact");
    let decoded: HirArtifact = postcard::from_bytes(&bytes).expect("deserialize binary artifact");
    let Some(radix_hir::HirBlock { statements, .. }) = decoded.hir.entry else {
        panic!("non-finite inventory fixture must carry an entry");
    };
    let radix_hir::HirStatementKind::Expr(expression) = &statements[0].kind else {
        panic!("non-finite inventory fixture must carry an expression");
    };
    let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Float(value)) =
        expression.kind
    else {
        panic!("non-finite inventory fixture must carry a float literal");
    };
    assert!(value.is_infinite(), "binary FHIR must preserve infinity");
}

// ── EOT-2W selective-import wire contract ────────────────────────────────

#[test]
fn selective_import_round_trips_through_postcard() {
    let original = selective_import_artifact();
    let bytes = postcard::to_allocvec(&original).expect("serialize selective HirArtifact");
    let deserialized: HirArtifact = postcard::from_bytes(&bytes).expect("deserialize");
    assert_eq!(original, deserialized);
    let radix_hir::HirItemKind::Import(import) = &deserialized.hir.items[1].kind else {
        panic!("expected import item");
    };
    assert!(import.selective, "selective marker must survive the wire");
    assert_eq!(
        import.items.len(),
        2,
        "ordered member list must survive the wire"
    );
    assert_eq!(import.items[0].name, Symbol(3));
    assert_eq!(import.items[0].alias, Some(Symbol(4)));
    assert_eq!(import.items[1].alias, None);
}

#[test]
fn selective_import_decode_passes_referential_integrity() {
    // decode() runs the schema-version gate plus validate_referential_integrity;
    // the selective binding def ids are registered from the import items, so a
    // valid selective artifact must load rather than fail with DanglingIndex.
    let artifact = selective_import_artifact();
    let bytes = crate::decode::encode(&artifact).expect("encode");
    let decoded = crate::decode::decode(&bytes).expect("selective artifact must validate");
    let radix_hir::HirItemKind::Import(import) = &decoded.hir.items[1].kind else {
        panic!("expected import item");
    };
    assert!(import.selective);
}

// ── EOT-3W transfer wire contract ────────────────────────────────────────

#[test]
fn transfer_round_trips_through_postcard() {
    // The Transfer variant rides the direct-serde HIR payload; its insertion
    // before `Error` shifts later serde ordinals, which is exactly why
    // SCHEMA_VERSION ratcheted to 5.
    let original = transfer_artifact();
    let bytes = postcard::to_allocvec(&original).expect("serialize transfer HirArtifact");
    let deserialized: HirArtifact = postcard::from_bytes(&bytes).expect("deserialize");
    assert_eq!(original, deserialized);
    let radix_hir::HirItemKind::Function(function) = &deserialized.hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = function.body.as_ref().expect("body");
    let radix_hir::HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("expected expr statement");
    };
    let radix_hir::HirExpressionKind::CopyInto { target, value } = &expr.kind else {
        panic!("expected copy-into expression");
    };
    assert!(
        matches!(target.kind, radix_hir::HirExpressionKind::Path(DefId(0))),
        "target must survive the wire"
    );
    assert!(
        matches!(value.kind, radix_hir::HirExpressionKind::Literal(_)),
        "value must survive the wire"
    );
}

#[test]
fn transfer_decode_passes_referential_integrity() {
    // decode() runs the schema-version gate plus validate_referential_integrity:
    // the sink/payload expressions must be collected (ids + defs) so a valid
    // transfer artifact loads rather than failing with DanglingIndex.
    let artifact = transfer_artifact();
    let bytes = crate::decode::encode(&artifact).expect("encode");
    let decoded = crate::decode::decode(&bytes).expect("transfer artifact must validate");
    let radix_hir::HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("expected function item");
    };
    let body = function.body.as_ref().expect("body");
    assert!(
        matches!(
            &body.statements[0].kind,
            radix_hir::HirStatementKind::Expr(radix_hir::HirExpression {
                kind: radix_hir::HirExpressionKind::CopyInto { .. },
                ..
            })
        ),
        "transfer must survive the full decode/validate path"
    );
}

// ── SCR-04 capability provenance round trips ─────────────────────────────

#[test]
fn capability_provenance_round_trips_through_postcard() {
    use crate::artifact::{
        FunctionProvenanceTableWire, FunctionProvenanceWire, LastUseWire, RegionRelationshipWire,
        ReturnedBorrowWire,
    };

    let mut original = stub_artifact();
    original.capability_provenance = FunctionProvenanceTableWire {
        functions: vec![FunctionProvenanceWire {
            function: DefId(0),
            returned_borrow: ReturnedBorrowWire::Parameter(DefId(0)),
            required_regions: vec![RegionRelationshipWire {
                from: DefId(0),
                to: DefId(0),
            }],
            last_uses: vec![LastUseWire {
                borrower: DefId(0),
                site: radix_hir::HirId(0),
            }],
        }],
    };
    let bytes = postcard::to_allocvec(&original).expect("serialize provenance-carrying artifact");
    let deserialized: HirArtifact = postcard::from_bytes(&bytes).expect("deserialize");
    assert_eq!(original, deserialized);
}

#[test]
fn eligibility_markers_round_trip_without_fault_deferral() {
    use radix_hir::{HirBlock, HirBreakableKind, HirItemKind};
    for kind in [HirBreakableKind::FacIdonea, HirBreakableKind::FacIdoneaLoop] {
        assert!(kind.is_eligibility_region());
        assert!(!kind.defers_faults());
        assert!(!kind.is_device_region());
        assert_eq!(kind.is_scope(), kind == HirBreakableKind::FacIdonea);
        let mut artifact = stub_artifact();
        let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("function")
        };
        let mut body = HirBlock::simple(Vec::new(), None, Span::default());
        body.breakable = Some(kind);
        function.body = Some(body);
        let encoded = crate::decode::encode(&artifact).expect("encode");
        let decoded = crate::decode::decode(&encoded).expect("decode");
        assert_eq!(artifact, decoded);
    }
    const { assert!(SCHEMA_VERSION >= 62) };
    assert!(radix_hir::HirBreakableKind::FacOmnia.defers_faults());
    assert!(radix_hir::HirBreakableKind::FacMachina.defers_faults());
}

#[test]
fn the_wire_schema_version_covers_the_thread_lane_directive_shape() {
    const {
        assert!(
            SCHEMA_VERSION >= 90,
            "the `thread lane` directive rides the wire as data (an Itera lane-domain id, \
             a Reduction bool, no Scan field) from schema 90, not as a binder pair"
        );
    }
}

#[test]
fn the_wire_schema_version_covers_the_implied_range_start_flag() {
    const {
        assert!(
            SCHEMA_VERSION >= 92,
            "the Intervallum `implied_start` flag rides the wire as data from schema 92; \
             presentation witnesses and node flags must agree"
        );
    }
}
