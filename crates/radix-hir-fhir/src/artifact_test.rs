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
fn carried_intermediate_ids_round_trip_and_reject_dangling_sites() {
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement,
        HirStatementKind,
    };

    let mut artifact = stub_artifact();
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub function");
    };
    function.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        }],
        None,
        Span::default(),
    ));
    let sites = vec![HirId(1), HirId(3), HirId(u32::MAX - 2)];
    artifact
        .kernel_requirements
        .kernels
        .push(KernelRequirementWire {
            def_id: radix_types::DefId(0),
            name: "main".into(),
            target_reports: vec![],
            carried_intermediates: sites.clone(),
        });
    let bytes = crate::encode(&artifact).unwrap();
    let decoded = crate::decode(&bytes).expect("postcard validates carried sites");
    assert_eq!(
        decoded.kernel_requirements.kernels[0].carried_intermediates,
        sites
    );
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    let decoded = crate::msgpack::decode_msgpack(&bytes).expect("msgpack validates carried sites");
    assert_eq!(
        decoded.kernel_requirements.kernels[0].carried_intermediates,
        sites
    );

    // An in-range hole is not a HIR identity, even when it is below an existing ID.
    artifact.kernel_requirements.kernels[0].carried_intermediates = vec![HirId(2)];
    let bytes = crate::encode(&artifact).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 2,
            ..
        })
    ));
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    assert!(crate::msgpack::decode_msgpack(&bytes).is_err());
}

#[test]
fn generic_call_ids_round_trip_and_reject_dangling_sites() {
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement,
        HirStatementKind,
    };

    let mut artifact = stub_artifact();
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub function");
    };
    function.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        }],
        None,
        Span::default(),
    ));
    artifact
        .resolved_generic_calls
        .push(radix_types::ResolvedGenericCall {
            call_span: Span::new(4, 9),
            call_id: Some(HirId(3)),
            callee: None,
            bindings: vec![],
        });
    let bytes = crate::encode(&artifact).unwrap();
    let decoded = crate::decode(&bytes).expect("postcard validates generic call ids");
    assert_eq!(
        decoded.resolved_generic_calls[0].call_id,
        Some(HirId(3)),
        "the call identity survives the round trip"
    );
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    let decoded =
        crate::msgpack::decode_msgpack(&bytes).expect("msgpack validates generic call ids");
    assert_eq!(decoded.resolved_generic_calls[0].call_id, Some(HirId(3)));

    // An in-range hole is not a HIR identity, even when it is below an existing ID.
    artifact.resolved_generic_calls[0].call_id = Some(HirId(2));
    let bytes = crate::encode(&artifact).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 2,
            ..
        })
    ));
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    assert!(crate::msgpack::decode_msgpack(&bytes).is_err());

    // No identity is permitted for producers that cannot supply a call node.
    artifact.resolved_generic_calls[0].call_id = None;
    let bytes = crate::encode(&artifact).unwrap();
    assert_eq!(
        crate::decode(&bytes).unwrap().resolved_generic_calls[0].call_id,
        None
    );
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    assert_eq!(
        crate::msgpack::decode_msgpack(&bytes)
            .unwrap()
            .resolved_generic_calls[0]
            .call_id,
        None
    );
}

#[test]
fn block_discipline_round_trips_through_fhir() {
    for discipline in [
        radix_syntax::DoDiscipline {
            pure: true,
            readonly: true,
            r#static: true,
        },
        radix_syntax::DoDiscipline::default(),
    ] {
        let mut artifact = stub_artifact();
        let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("stub function");
        };
        function.body = Some(radix_hir::HirBlock::simple(
            vec![],
            Some(Box::new(radix_hir::HirExpression {
                id: radix_hir::HirId(1),
                kind: radix_hir::HirExpressionKind::Block(radix_hir::HirBlock {
                    discipline,
                    breakable: Some(radix_hir::HirBreakableKind::Do),
                    ..Default::default()
                }),
                ty: None,
                span: Span::default(),
            })),
            Span::default(),
        ));
        let bytes = crate::encode(&artifact).expect("encode");
        let decoded = crate::decode(&bytes).expect("decode");
        assert_eq!(decoded.schema_version, SCHEMA_VERSION);
        assert_eq!(decoded.hir, artifact.hir);
        let bytes = crate::msgpack::encode_msgpack(&artifact).expect("msgpack encode");
        let decoded = crate::msgpack::decode_msgpack(&bytes).expect("msgpack decode");
        assert_eq!(decoded.hir, artifact.hir);
    }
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
            kind: radix_hir::HirTestHookKind::TeardownAsync,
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
    let number_type = types.primitive(Primitive::Int);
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
                raw_binding: None,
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
                    kind: HirStatementKind::Return(Some(HirExpression {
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
    artifact
        .presentation
        .reduction_preludes
        .push(radix_hir::HirReductionPrelude {
            reduction: HirId(2),
            locals: vec![HirId(10)],
        });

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
    prelude[0].id = HirId(21);
    let HirStatementKind::Local(local) = &mut prelude[0].kind else {
        unreachable!()
    };
    local.def_id = radix_types::DefId(146);
    local.init.as_mut().unwrap().id = HirId(22);
    local.init.as_mut().unwrap().kind = HirExpressionKind::Path(radix_types::DefId(147));
    let HirStatementKind::Return(Some(value)) = &mut body.as_mut().unwrap().statements[0].kind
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
    artifact
        .presentation
        .reduction_preludes
        .push(radix_hir::HirReductionPrelude {
            reduction: HirId(20),
            locals: vec![HirId(21)],
        });
    let bytes = crate::encode(&artifact).unwrap();
    crate::decode(&bytes).expect("nested filter reduction must validate");

    // A witness omitted for a reduction nested in a filter is rejected on the wire.
    let mut missing_nested = artifact.clone();
    missing_nested
        .presentation
        .reduction_preludes
        .retain(|witness| witness.reduction != HirId(20));
    let bytes = crate::encode(&missing_nested).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::InvalidPresentation {
            issue: "missing_reduction_prelude_witness",
            anchor: 20,
            ..
        })
    ));

    // A second witness for the same nested filter reduction is rejected.
    let mut duplicate_nested = artifact.clone();
    let nested_witness = duplicate_nested
        .presentation
        .reduction_preludes
        .iter()
        .find(|witness| witness.reduction == HirId(20))
        .cloned()
        .expect("nested witness must exist");
    duplicate_nested
        .presentation
        .reduction_preludes
        .push(nested_witness);
    let bytes = crate::encode(&duplicate_nested).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::InvalidPresentation {
            issue: "duplicate_reduction_prelude_witness",
            anchor: 20,
            ..
        })
    ));

    // A nested witness whose owner names an expression inside the filter, not the
    // reduction, is rejected.
    let mut expression_owner = artifact.clone();
    expression_owner
        .presentation
        .reduction_preludes
        .iter_mut()
        .find(|witness| witness.reduction == HirId(20))
        .expect("nested witness must exist")
        .reduction = HirId(22);
    let bytes = crate::encode(&expression_owner).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::InvalidPresentation {
            issue: "reduction_prelude_witness_owner_not_reduction",
            anchor: 22,
            ..
        })
    ));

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
            kind: radix_hir::HirTestHookKind::TeardownAsync,
            all: true,
            body: hook_body,
            span: Span::default(),
        });
    let bytes = crate::encode(&hook_artifact).unwrap();
    crate::decode(&bytes).expect("test hook reduction must validate");

    // A witness omitted for a reduction that lives only in a test hook body is
    // rejected: the required-witness check must reach serialized test hooks.
    let mut hook_missing = hook_artifact.clone();
    hook_missing
        .presentation
        .reduction_preludes
        .retain(|witness| witness.reduction != HirId(20));
    let bytes = crate::encode(&hook_missing).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::InvalidPresentation {
            issue: "missing_reduction_prelude_witness",
            anchor: 20,
            ..
        })
    ));

    // A second witness for a reduction owned by a test hook body is rejected.
    let mut hook_duplicate = hook_artifact.clone();
    let hook_witness = hook_duplicate
        .presentation
        .reduction_preludes
        .iter()
        .find(|witness| witness.reduction == HirId(20))
        .cloned()
        .expect("nested witness must exist");
    hook_duplicate
        .presentation
        .reduction_preludes
        .push(hook_witness);
    let bytes = crate::encode(&hook_duplicate).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::InvalidPresentation {
            issue: "duplicate_reduction_prelude_witness",
            anchor: 20,
            ..
        })
    ));

    // A witness whose owner names an expression inside the test hook body, not a
    // reduction, is rejected there too.
    let mut hook_expression_owner = hook_artifact.clone();
    hook_expression_owner
        .presentation
        .reduction_preludes
        .iter_mut()
        .find(|witness| witness.reduction == HirId(20))
        .expect("nested witness must exist")
        .reduction = HirId(22);
    let bytes = crate::encode(&hook_expression_owner).unwrap();
    assert!(matches!(
        crate::decode(&bytes),
        Err(crate::HirArtifactError::InvalidPresentation {
            issue: "reduction_prelude_witness_owner_not_reduction",
            anchor: 22,
            ..
        })
    ));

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

#[test]
fn reduction_prelude_witness_covers_round_trips_and_malformed_wire() {
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
        HirReductionOp, HirStatement, HirStatementKind,
    };
    use radix_types::{DefId, Primitive, TypeTable};

    fn base_artifact(with_prelude: bool) -> HirArtifact {
        let mut artifact = stub_artifact();
        let types = TypeTable::new();
        let number_type = types.primitive(Primitive::Int);
        artifact.types = types.snapshot();
        let prelude = if with_prelude {
            vec![HirStatement {
                id: HirId(10),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(46),
                    name: radix_lexer::Symbol(1),
                    ty: Some(number_type),
                    init: Some(HirExpression {
                        id: HirId(11),
                        kind: HirExpressionKind::Path(DefId(47)),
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
            }]
        } else {
            Vec::new()
        };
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
                lockstep: Vec::new(),
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: false,
                binding: Some((DefId(46), radix_lexer::Symbol(1))),
                filter: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(12),
                        kind: HirStatementKind::Return(Some(HirExpression {
                            id: HirId(13),
                            kind: HirExpressionKind::Path(DefId(46)),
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
                prelude,
                raw_binding: with_prelude.then_some((DefId(47), radix_lexer::Symbol(1))),
            },
            ty: Some(number_type),
            span: Span::default(),
        };
        let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("stub artifact must contain a function");
        };
        function.body = Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(expression),
                span: Span::default(),
            }],
            None,
            Span::default(),
        ));
        if with_prelude {
            artifact
                .presentation
                .reduction_preludes
                .push(radix_hir::HirReductionPrelude {
                    reduction: HirId(2),
                    locals: vec![HirId(10)],
                });
        }
        artifact
    }

    fn decode_error(artifact: &HirArtifact) -> crate::HirArtifactError {
        let bytes = crate::encode(artifact).expect("encode adversarial artifact");
        crate::decode(&bytes).expect_err("adversarial artifact must be refused")
    }

    fn has_issue(error: &crate::HirArtifactError, expected: &str) -> bool {
        matches!(error, crate::HirArtifactError::InvalidPresentation { issue, .. } if *issue == expected)
    }

    // Empty and nonempty preludes survive both codecs.
    for with_prelude in [false, true] {
        let artifact = base_artifact(with_prelude);
        let postcard = crate::encode(&artifact).expect("postcard encode");
        let decoded = crate::decode(&postcard).expect("postcard decode");
        assert_eq!(
            decoded.presentation.reduction_preludes,
            artifact.presentation.reduction_preludes
        );
        let msgpack = crate::msgpack::encode_msgpack(&artifact).expect("msgpack encode");
        let decoded = crate::msgpack::decode_msgpack(&msgpack).expect("msgpack decode");
        assert_eq!(
            decoded.presentation.reduction_preludes,
            artifact.presentation.reduction_preludes
        );
    }

    // Old-schema artifacts are refused rather than reinterpreted.
    let mut old = base_artifact(true);
    old.schema_version = SCHEMA_VERSION - 1;
    assert!(matches!(
        decode_error(&old),
        crate::HirArtifactError::UnsupportedSchemaVersion { found, expected }
            if found == SCHEMA_VERSION - 1 && expected == SCHEMA_VERSION
    ));

    // Missing and extra witnesses.
    let mut missing = base_artifact(true);
    missing.presentation.reduction_preludes.clear();
    assert!(has_issue(
        &decode_error(&missing),
        "missing_reduction_prelude_witness"
    ));
    let mut extra = base_artifact(false);
    extra
        .presentation
        .reduction_preludes
        .push(radix_hir::HirReductionPrelude {
            reduction: HirId(2),
            locals: Vec::new(),
        });
    assert!(has_issue(
        &decode_error(&extra),
        "reduction_prelude_witness_empty_prelude"
    ));

    // Duplicate witness owners, wrong owner kind, and owner collisions.
    let mut duplicate = base_artifact(true);
    duplicate
        .presentation
        .reduction_preludes
        .push(radix_hir::HirReductionPrelude {
            reduction: HirId(2),
            locals: vec![HirId(10)],
        });
    assert!(has_issue(
        &decode_error(&duplicate),
        "duplicate_reduction_prelude_witness"
    ));
    let mut wrong_owner = base_artifact(true);
    wrong_owner.presentation.reduction_preludes[0].reduction = HirId(3);
    assert!(has_issue(
        &decode_error(&wrong_owner),
        "reduction_prelude_witness_owner_not_reduction"
    ));
    let mut owner_collision = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut owner_collision.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    outer.id = HirId(1);
    owner_collision.presentation.reduction_preludes[0].reduction = HirId(1);
    assert!(has_issue(
        &decode_error(&owner_collision),
        "reduction_prelude_witness_owner_collision"
    ));

    let mut expression_collision = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut expression_collision.hir.items[0].kind
    else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    outer.id = HirId(3);
    expression_collision.presentation.reduction_preludes[0].reduction = HirId(3);
    assert!(has_issue(
        &decode_error(&expression_collision),
        "reduction_prelude_witness_owner_collision"
    ));
    let mut reduction_collision = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut reduction_collision.hir.items[0].kind
    else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let mut twin = outer.clone();
    twin.id = HirId(2);
    let HirExpressionKind::Reduction { filter, .. } = &mut outer.kind else {
        unreachable!()
    };
    *filter = Some(Box::new(twin));
    assert!(has_issue(
        &decode_error(&reduction_collision),
        "reduction_prelude_witness_owner_collision"
    ));

    // A later empty-prelude reduction with the same id must not shadow the earlier nonempty
    // one: the required witness is still reported missing, and a witness naming the repeated
    // owner is refused rather than accepted against whichever occurrence was recorded last.
    let mut shadowed = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut shadowed.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let mut empty_twin = outer.clone();
    let HirExpressionKind::Reduction {
        prelude,
        raw_binding,
        ..
    } = &mut empty_twin.kind
    else {
        unreachable!()
    };
    prelude.clear();
    *raw_binding = None;
    let HirExpressionKind::Reduction { filter, .. } = &mut outer.kind else {
        unreachable!()
    };
    *filter = Some(Box::new(empty_twin));
    assert!(has_issue(
        &decode_error(&shadowed),
        "reduction_prelude_witness_owner_collision"
    ));
    shadowed.presentation.reduction_preludes.clear();
    assert!(has_issue(
        &decode_error(&shadowed),
        "missing_reduction_prelude_witness"
    ));

    // Duplicate and colliding local statement ids, and wrong ordered coverage.
    let mut duplicate_local = base_artifact(true);
    duplicate_local.presentation.reduction_preludes[0].locals = vec![HirId(10), HirId(10)];
    assert!(has_issue(
        &decode_error(&duplicate_local),
        "duplicate_reduction_prelude_local"
    ));
    let mut local_collision = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut local_collision.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &mut outer.kind else {
        unreachable!()
    };
    prelude[0].id = HirId(11);
    local_collision.presentation.reduction_preludes[0].locals = vec![HirId(11)];
    assert!(has_issue(
        &decode_error(&local_collision),
        "reduction_prelude_local_collision"
    ));
    let mut wrong_order = base_artifact(true);
    wrong_order.presentation.reduction_preludes[0].locals = Vec::new();
    assert!(has_issue(
        &decode_error(&wrong_order),
        "reduction_prelude_witness_mismatch"
    ));

    // Raw-binding and prelude-shape invariants.
    let mut no_raw = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut no_raw.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { raw_binding, .. } = &mut outer.kind else {
        unreachable!()
    };
    *raw_binding = None;
    assert!(has_issue(
        &decode_error(&no_raw),
        "reduction_prelude_requires_raw_binding"
    ));
    let mut aliased_raw = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut aliased_raw.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { raw_binding, .. } = &mut outer.kind else {
        unreachable!()
    };
    *raw_binding = Some((DefId(46), radix_lexer::Symbol(1)));
    assert!(has_issue(
        &decode_error(&aliased_raw),
        "reduction_prelude_raw_binding_aliases_authored"
    ));
    let mut uninitialized = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut uninitialized.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &mut outer.kind else {
        unreachable!()
    };
    let HirStatementKind::Local(local) = &mut prelude[0].kind else {
        unreachable!()
    };
    local.init = None;
    assert!(has_issue(
        &decode_error(&uninitialized),
        "reduction_prelude_requires_initialized_local"
    ));
    let mut final_binder = base_artifact(true);
    let radix_hir::HirItemKind::Function(function) = &mut final_binder.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &mut outer.kind else {
        unreachable!()
    };
    let HirStatementKind::Local(local) = &mut prelude[0].kind else {
        unreachable!()
    };
    local.def_id = DefId(48);
    assert!(has_issue(
        &decode_error(&final_binder),
        "reduction_prelude_requires_authored_final_binder"
    ));
}

#[test]
fn lockstep_reduction_prelude_witnesses_validate_per_binder_pairs() {
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal,
        HirReductionLockstep, HirReductionOp, HirStatement, HirStatementKind,
    };
    use radix_lexer::{Span, Symbol};
    use radix_types::{DefId, Primitive, TypeTable};

    const { assert!(SCHEMA_VERSION >= 127) };

    let make_artifact = |convert_primary: bool, convert_extra: bool| {
        let mut artifact = stub_artifact();
        let types = TypeTable::new();
        let number_type = types.primitive(Primitive::Int);
        artifact.types = types.snapshot();
        let mut prelude = Vec::new();
        let mut locals = Vec::new();
        if convert_primary {
            prelude.push(HirStatement {
                id: HirId(10),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(46),
                    name: Symbol(1),
                    ty: Some(number_type),
                    init: Some(HirExpression {
                        id: HirId(11),
                        kind: HirExpressionKind::Path(DefId(47)),
                        ty: Some(number_type),
                        span: Span::default(),
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: Span::default(),
            });
            locals.push(HirId(10));
        }
        if convert_extra {
            prelude.push(HirStatement {
                id: HirId(12),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(44),
                    name: Symbol(1),
                    ty: Some(number_type),
                    init: Some(HirExpression {
                        id: HirId(13),
                        kind: HirExpressionKind::Path(DefId(48)),
                        ty: Some(number_type),
                        span: Span::default(),
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: Span::default(),
            });
            locals.push(HirId(12));
        }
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
                lockstep: vec![HirReductionLockstep {
                    source: HirExpression {
                        id: HirId(4),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                        ty: Some(number_type),
                        span: Span::default(),
                    },
                    binding: (DefId(44), Symbol(1)),
                    raw_binding: convert_extra.then_some((DefId(48), Symbol(1))),
                }],
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: None,
                filum: false,
                binding: Some((DefId(46), Symbol(1))),
                filter: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(5),
                        kind: HirStatementKind::Return(Some(HirExpression {
                            id: HirId(6),
                            kind: HirExpressionKind::Path(DefId(44)),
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
                prelude,
                raw_binding: convert_primary.then_some((DefId(47), Symbol(1))),
            },
            ty: Some(number_type),
            span: Span::default(),
        };
        let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("stub artifact must contain a function");
        };
        function.body = Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(expression),
                span: Span::default(),
            }],
            None,
            Span::default(),
        ));
        if !locals.is_empty() {
            artifact
                .presentation
                .reduction_preludes
                .push(radix_hir::HirReductionPrelude {
                    reduction: HirId(2),
                    locals,
                });
        }
        artifact
    };

    let decode_error = |artifact: &HirArtifact| {
        let bytes = crate::encode(artifact).expect("encode lockstep artifact");
        crate::decode(&bytes).expect_err("malformed lockstep artifact must be refused")
    };
    let has_issue = |error: &crate::HirArtifactError, expected: &str| matches!(error, crate::HirArtifactError::InvalidPresentation { issue, .. } if *issue == expected);

    for (primary, extra) in [(false, true), (true, true), (true, false)] {
        let artifact = make_artifact(primary, extra);
        let postcard = crate::encode(&artifact).expect("postcard encode");
        let decoded = crate::decode(&postcard).expect("postcard decode");
        assert_eq!(
            decoded.presentation.reduction_preludes,
            artifact.presentation.reduction_preludes
        );
        let msgpack = crate::msgpack::encode_msgpack(&artifact).expect("msgpack encode");
        let decoded = crate::msgpack::decode_msgpack(&msgpack).expect("msgpack decode");
        assert_eq!(
            decoded.presentation.reduction_preludes,
            artifact.presentation.reduction_preludes
        );
    }

    // Extra prelude local without extra raw_binding is refused even when primary is converted.
    let mut missing_extra_raw = make_artifact(true, true);
    let radix_hir::HirItemKind::Function(function) = &mut missing_extra_raw.hir.items[0].kind
    else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction {
        lockstep, prelude, ..
    } = &mut outer.kind
    else {
        unreachable!()
    };
    lockstep[0].raw_binding = None;
    let HirStatementKind::Local(local) = &mut prelude[1].kind else {
        unreachable!()
    };
    local.init.as_mut().unwrap().kind = HirExpressionKind::Path(DefId(47));
    assert!(has_issue(
        &decode_error(&missing_extra_raw),
        "reduction_prelude_requires_raw_binding"
    ));

    // Extra raw_binding aliasing the primary authored binder is refused.
    let mut extra_aliases_primary = make_artifact(false, true);
    let radix_hir::HirItemKind::Function(function) = &mut extra_aliases_primary.hir.items[0].kind
    else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction {
        lockstep, prelude, ..
    } = &mut outer.kind
    else {
        unreachable!()
    };
    lockstep[0].raw_binding = Some((DefId(46), Symbol(1)));
    let HirStatementKind::Local(local) = &mut prelude[0].kind else {
        unreachable!()
    };
    local.init.as_mut().unwrap().kind = HirExpressionKind::Path(DefId(46));
    assert!(has_issue(
        &decode_error(&extra_aliases_primary),
        "reduction_prelude_raw_binding_aliases_authored"
    ));

    // Duplicate raw_binding across primary and lockstep is refused.
    let mut duplicate_raw = make_artifact(true, true);
    let radix_hir::HirItemKind::Function(function) = &mut duplicate_raw.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction {
        lockstep, prelude, ..
    } = &mut outer.kind
    else {
        unreachable!()
    };
    lockstep[0].raw_binding = Some((DefId(47), Symbol(1)));
    let HirStatementKind::Local(local) = &mut prelude[1].kind else {
        unreachable!()
    };
    local.init.as_mut().unwrap().kind = HirExpressionKind::Path(DefId(47));
    assert!(has_issue(
        &decode_error(&duplicate_raw),
        "reduction_prelude_raw_binding_aliases_authored"
    ));

    // Swapped prelude order (lockstep local before primary local) is refused.
    let mut swapped = make_artifact(true, true);
    let radix_hir::HirItemKind::Function(function) = &mut swapped.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(outer) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::Reduction { prelude, .. } = &mut outer.kind else {
        unreachable!()
    };
    prelude.swap(0, 1);
    swapped.presentation.reduction_preludes[0].locals.swap(0, 1);
    assert!(has_issue(
        &decode_error(&swapped),
        "reduction_prelude_requires_authored_final_binder"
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

    for returned_borrow in [
        ReturnedBorrowWire::Parameter(DefId(0)),
        ReturnedBorrowWire::Parameters(vec![DefId(0), DefId(1)]),
        ReturnedBorrowWire::Receiver(DefId(0)),
        ReturnedBorrowWire::ReceiverAndParameters {
            receiver: DefId(0),
            parameters: vec![DefId(1)],
        },
    ] {
        let mut original = stub_artifact();
        original.capability_provenance = FunctionProvenanceTableWire {
            functions: vec![FunctionProvenanceWire {
                function: DefId(0),
                returned_borrow,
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
        let bytes =
            postcard::to_allocvec(&original).expect("serialize provenance-carrying artifact");
        let deserialized: HirArtifact = postcard::from_bytes(&bytes).expect("deserialize");
        assert_eq!(original, deserialized);
    }
}

#[test]
fn eligibility_markers_round_trip_without_fault_deferral() {
    use radix_hir::{HirBlock, HirBreakableKind, HirItemKind};
    for kind in [
        HirBreakableKind::DoEligible,
        HirBreakableKind::DoEligibleLoop,
    ] {
        assert!(kind.is_eligibility_region());
        assert!(!kind.defers_faults());
        assert!(!kind.is_device_region());
        assert_eq!(kind.is_scope(), kind == HirBreakableKind::DoEligible);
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
    assert!(radix_hir::HirBreakableKind::DoAll.defers_faults());
    assert!(radix_hir::HirBreakableKind::DoDevice.defers_faults());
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

#[test]
fn converted_binder_witness_codec_and_validation() {
    use radix_hir::{
        HirBlock, HirConversionTarget, HirConvertedBinder, HirExpression as X,
        HirExpressionKind as E, HirForMode, HirId, HirLocal, HirLocalSize, HirStatement as St,
        HirStatementKind as S,
    };
    use radix_lexer::Symbol;
    use radix_types::{DefId, Primitive, TypeTable};
    let mut artifact = stub_artifact();
    let types = TypeTable::new();
    let ty = types.primitive(Primitive::Int);
    artifact.types = types.snapshot();
    let expr = |id, kind| X {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    };
    let local = St {
        id: HirId(5),
        kind: S::Local(HirLocal {
            def_id: DefId(21),
            name: Symbol(1),
            ty: Some(ty),
            init: Some(expr(
                6,
                E::Conversion {
                    source: Box::new(expr(7, E::Path(DefId(20)))),
                    target: HirConversionTarget::Type(ty),
                    params: vec![],
                    recovery: None,
                    route: None,
                    implicit: None,
                },
            )),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::default(),
    };
    let loop_expr = expr(
        2,
        E::For {
            mode: HirForMode::From,
            coordinates: vec![],
            filum: None,
            binding: DefId(20),
            binding_name: Symbol(1),
            binding_ty: Some(ty),
            iter: Box::new(expr(3, E::Array(vec![]))),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![local], None, Span::default()),
            mutable: false,
        },
    );
    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        unreachable!()
    };
    function.body = Some(HirBlock::simple(
        vec![St {
            id: HirId(1),
            kind: S::Expr(loop_expr),
            span: Span::default(),
        }],
        None,
        Span::default(),
    ));
    let witness = HirConvertedBinder {
        expr: HirId(2),
        binder: DefId(20),
        local_stmt: HirId(5),
    };
    artifact.presentation.loops.converted_binders.push(witness);
    let bytes = crate::encode(&artifact).unwrap();
    let decoded = crate::decode(&bytes).unwrap();
    assert_eq!(decoded.presentation.loops.converted_binders, vec![witness]);
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    let decoded = crate::msgpack::decode_msgpack(&bytes).unwrap();
    assert_eq!(decoded.presentation.loops.converted_binders, vec![witness]);

    let check = |bad: &HirArtifact, issue: &str| {
        let bytes = crate::encode(bad).unwrap();
        let error = crate::decode(&bytes).unwrap_err();
        assert!(
            matches!(error, crate::HirArtifactError::InvalidPresentation { issue: found, .. } if found == issue),
            "{error:?}"
        );
        let bytes = crate::msgpack::encode_msgpack(bad).unwrap();
        let error = crate::msgpack::decode_msgpack(&bytes).unwrap_err();
        assert!(
            matches!(error, crate::msgpack::MsgpackError::Invalid(crate::HirArtifactError::InvalidPresentation { issue: found, .. }) if found == issue),
            "{error:?}"
        );
    };
    // Both multi-binder loop forms accept their own head binders.
    for range in [false, true] {
        let mut multi = artifact.clone();
        let radix_hir::HirItemKind::Function(function) = &mut multi.hir.items[0].kind else {
            unreachable!()
        };
        let S::Expr(x) = &mut function.body.as_mut().unwrap().statements[0].kind else {
            unreachable!()
        };
        let E::For { iter, body, .. } = &x.kind else {
            unreachable!()
        };
        let source = (**iter).clone();
        let body = body.clone();
        let mut second = source.clone();
        second.id = HirId(8);
        let bindings = vec![(DefId(20), Symbol(1)), (DefId(22), Symbol(1))];
        x.kind = if range {
            E::ForRange {
                ranges: vec![source, second],
                bindings,
                body,
                mutable: false,
            }
        } else {
            E::ForLockstep {
                sources: vec![source, second],
                coordinates: vec![],
                bindings,
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body,
                mutable: false,
                thread: None,
            }
        };
        let bytes = crate::encode(&multi).unwrap();
        crate::decode(&bytes).expect("multi-binder loop witness");
        multi.presentation.loops.converted_binders[0].binder = DefId(22);
        let bytes = crate::encode(&multi).unwrap();
        crate::decode(&bytes).expect("second head binder witness");
    }
    let mut missing = artifact.clone();
    missing.presentation.loops.converted_binders[0].local_stmt = HirId(999);
    check(&missing, "converted_binder_missing_local");
    let mut missing = artifact.clone();
    missing.presentation.loops.converted_binders[0].expr = HirId(999);
    check(&missing, "converted_binder_missing_owner");

    let mut bad = artifact.clone();
    bad.presentation.loops.converted_binders.push(witness);
    check(&bad, "duplicate_converted_binder");
    let mut bad = artifact.clone();
    bad.presentation.loops.converted_binders[0].binder = DefId(21);
    check(&bad, "converted_binder_not_head");
    let mut bad = artifact.clone();
    bad.presentation.loops.converted_binders[0].expr = HirId(3);
    check(&bad, "converted_binder_owner_not_loop");
    let mut bad = artifact.clone();
    bad.presentation.loops.converted_binders[0].local_stmt = HirId(1);
    check(&bad, "converted_binder_local_not_in_body");
    let mutate_local = |a: &mut HirArtifact, f: fn(&mut St)| {
        let radix_hir::HirItemKind::Function(function) = &mut a.hir.items[0].kind else {
            unreachable!()
        };
        let S::Expr(x) = &mut function.body.as_mut().unwrap().statements[0].kind else {
            unreachable!()
        };
        let E::For { body, .. } = &mut x.kind else {
            unreachable!()
        };
        f(&mut body.statements[0]);
    };
    let mut bad = artifact.clone();
    mutate_local(&mut bad, |stmt| stmt.kind = S::Break);
    check(&bad, "converted_binder_statement_not_local");
    let mut bad = artifact.clone();
    mutate_local(&mut bad, |stmt| {
        let S::Local(local) = &mut stmt.kind else {
            unreachable!()
        };
        local.init = None;
    });
    check(&bad, "converted_binder_local_not_conversion");
    let mut bad = artifact.clone();
    mutate_local(&mut bad, |stmt| {
        let S::Local(local) = &mut stmt.kind else {
            unreachable!()
        };
        local.init.as_mut().unwrap().kind = E::Literal(radix_hir::HirLiteral::Int(0));
    });
    check(&bad, "converted_binder_local_not_conversion");
}

#[test]
fn for_and_lockstep_guards_round_trip_and_validate_prelude_len() {
    use radix_hir::{
        HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLiteral, HirStatement,
        HirStatementKind,
    };
    use radix_types::{DefId, Primitive, TypeTable};

    assert!(SCHEMA_VERSION >= 120);

    let mut artifact = stub_artifact();
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);
    artifact.types = types.snapshot();

    let bool_lit = |id: u32, v: bool| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(v)),
        ty: Some(bool_ty),
        span: Span::default(),
    };
    let int_lit = |id: u32, v: u64| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(v)),
        ty: Some(int_ty),
        span: Span::default(),
    };

    let for_expr = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(50),
            binding_name: radix_lexer::Symbol(1),
            binding_ty: Some(int_ty),
            iter: Box::new(int_lit(11, 1)),
            guard_prelude_len: 0,
            guard: Some(radix_hir::HirLoopGuard {
                polarity: radix_hir::HirLoopGuardPolarity::While,
                cond: Box::new(bool_lit(12, true)),
            }),
            filter: Some(Box::new(bool_lit(13, true))),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
        },
        ty: Some(void_ty),
        span: Span::default(),
    };
    let lockstep_expr = HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![int_lit(21, 1), int_lit(22, 2)],
            coordinates: Vec::new(),
            bindings: vec![
                (DefId(51), radix_lexer::Symbol(1)),
                (DefId(52), radix_lexer::Symbol(1)),
            ],
            guard_prelude_len: 0,
            guard: Some(radix_hir::HirLoopGuard {
                polarity: radix_hir::HirLoopGuardPolarity::Until,
                cond: Box::new(bool_lit(23, false)),
            }),
            filter: Some(Box::new(bool_lit(24, true))),
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
            thread: None,
        },
        ty: Some(void_ty),
        span: Span::default(),
    };

    let radix_hir::HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact must contain a function");
    };
    function.body = Some(HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Expr(for_expr),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Expr(lockstep_expr),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    ));

    let bytes = crate::decode::encode(&artifact).expect("encode guarded loops");
    let decoded = crate::decode::decode(&bytes).expect("decode guarded loops");
    assert_eq!(decoded.hir.items, artifact.hir.items);

    let mut invalid = artifact.clone();
    let radix_hir::HirItemKind::Function(function) = &mut invalid.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(expr) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    let HirExpressionKind::For {
        guard_prelude_len, ..
    } = &mut expr.kind
    else {
        unreachable!()
    };
    *guard_prelude_len = 1;
    let bad_bytes = crate::decode::encode(&invalid).expect("encode invalid guard_prelude_len");
    assert!(
        crate::decode::decode(&bad_bytes).is_err(),
        "guard_prelude_len exceeding body.statements.len() must fail FHIR validation"
    );
}
