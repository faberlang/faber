//! FHIR validation for implied-start range node invariants.

use crate::decode::{decode, encode};
use crate::error::HirArtifactError;
use crate::test_support::stub_artifact;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirRangeKind,
};
use radix_lexer::Span;

fn range_artifact(start: HirLiteral, implied_start: bool) -> crate::artifact::HirArtifact {
    let mut artifact = stub_artifact();
    let range = HirExpression {
        id: HirId(77),
        kind: HirExpressionKind::Range {
            start: Box::new(HirExpression {
                id: HirId(78),
                kind: HirExpressionKind::Literal(start),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(79),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start,
            kind: HirRangeKind::Exclusive,
        },
        ty: None,
        span: Span::default(),
    };
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    function.body = Some(HirBlock::simple(
        Vec::new(),
        Some(Box::new(range)),
        Span::default(),
    ));
    artifact
}

fn roundtrip(start: HirLiteral, implied_start: bool) -> Result<(), HirArtifactError> {
    let artifact = range_artifact(start, implied_start);
    let bytes = encode(&artifact).expect("encode artifact");
    decode(&bytes).map(|_| ())
}

#[test]
fn implied_range_node_requires_literal_zero_start() {
    let error =
        roundtrip(HirLiteral::Int(1), true).expect_err("nonzero implied start must be rejected");
    assert!(matches!(
        error,
        HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        }
    ));
}

#[test]
fn explicit_nonzero_start_is_valid_but_implied_nonzero_is_not() {
    roundtrip(HirLiteral::Int(0), true).expect("implied zero start is valid");
    roundtrip(HirLiteral::Int(1), false).expect("explicit nonzero start is valid");
    assert!(matches!(
        roundtrip(HirLiteral::Bool(false), true),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        })
    ));
}

#[test]
fn nonliteral_zero_start_is_rejected_only_for_implied_ranges() {
    for implied in [true, false] {
        let mut artifact = range_artifact(HirLiteral::Int(0), implied);
        let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        let range = function.body.as_mut().unwrap().expr.as_mut().unwrap();
        let HirExpressionKind::Range { start, .. } = &mut range.kind else {
            panic!("expected interval");
        };
        start.kind = HirExpressionKind::Block(HirBlock::simple(
            Vec::new(),
            Some(Box::new(HirExpression {
                id: HirId(80),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: None,
                span: Span::default(),
            })),
            Span::default(),
        ));
        let postcard = decode(&encode(&artifact).expect("encode postcard"));
        let msgpack = crate::msgpack::decode_msgpack(
            &crate::msgpack::encode_msgpack(&artifact).expect("encode msgpack"),
        );
        if implied {
            assert!(matches!(
                postcard,
                Err(HirArtifactError::InvalidPresentation {
                    issue: "implied_range_start_not_zero",
                    anchor: 77
                })
            ));
            assert!(matches!(
                msgpack,
                Err(crate::msgpack::MsgpackError::Invalid(
                    HirArtifactError::InvalidPresentation {
                        issue: "implied_range_start_not_zero",
                        anchor: 77
                    }
                ))
            ));
        } else {
            postcard.expect("explicit nonliteral start is valid in postcard");
            msgpack.expect("explicit nonliteral start is valid in msgpack");
        }
    }
}

#[test]
fn implied_and_explicit_ranges_survive_both_wire_formats() {
    for (implied_start, inclusive_step) in [(true, true), (false, false)] {
        let mut artifact = range_artifact(HirLiteral::Int(0), implied_start);
        if inclusive_step {
            let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
                panic!("expected function");
            };
            let range = function.body.as_mut().unwrap().expr.as_mut().unwrap();
            let HirExpressionKind::Range {
                kind,
                step,
                step_fact,
                ..
            } = &mut range.kind
            else {
                panic!("expected interval");
            };
            *kind = HirRangeKind::Inclusive;
            *step_fact = radix_hir::HirRangeStepFact::KnownPositive;
            *step = Some(Box::new(HirExpression {
                id: HirId(80),
                kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                ty: None,
                span: Span::default(),
            }));
        }
        let postcard =
            decode(&encode(&artifact).expect("encode postcard")).expect("decode postcard");
        let msgpack = crate::msgpack::decode_msgpack(
            &crate::msgpack::encode_msgpack(&artifact).expect("encode msgpack"),
        )
        .expect("decode msgpack");
        for decoded in [&postcard, &msgpack] {
            let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
                panic!("expected function");
            };
            let range = function.body.as_ref().unwrap().expr.as_ref().unwrap();
            assert_eq!(range.id, HirId(77));
            let HirExpressionKind::Range {
                start,
                end,
                implied_start: actual_implied,
                kind,
                step,
                step_fact,
            } = &range.kind
            else {
                panic!("expected interval");
            };
            assert_eq!(*actual_implied, implied_start);
            if inclusive_step {
                assert_eq!(*step_fact, radix_hir::HirRangeStepFact::KnownPositive);
                assert!(matches!(kind, HirRangeKind::Inclusive));
                assert!(matches!(
                    step.as_deref().map(|expr| &expr.kind),
                    Some(HirExpressionKind::Literal(HirLiteral::Int(2)))
                ));
            } else {
                assert!(matches!(kind, HirRangeKind::Exclusive));
                assert!(step.is_none());
                assert_eq!(*step_fact, radix_hir::HirRangeStepFact::Absent);
            }
            assert!(matches!(
                start.kind,
                HirExpressionKind::Literal(HirLiteral::Int(0))
            ));
            assert!(matches!(
                end.kind,
                HirExpressionKind::Literal(HirLiteral::Int(4))
            ));
        }
    }
}

#[test]
fn implied_negative_end_and_invalid_step_survive_validation() {
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        for negative_step in [false, true] {
            let mut artifact = range_artifact(HirLiteral::Int(0), true);
            let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
                panic!("expected function");
            };
            let range = function.body.as_mut().unwrap().expr.as_mut().unwrap();
            let HirExpressionKind::Range {
                end,
                step,
                kind: range_kind,
                ..
            } = &mut range.kind
            else {
                panic!("expected interval");
            };
            end.kind = HirExpressionKind::Unary(
                radix_hir::HirUnOp::Neg,
                Box::new(HirExpression {
                    id: HirId(81),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(3)),
                    ty: None,
                    span: Span::default(),
                }),
            );
            *range_kind = kind;
            *step = Some(Box::new(HirExpression {
                id: HirId(80),
                kind: if negative_step {
                    HirExpressionKind::Unary(
                        radix_hir::HirUnOp::Neg,
                        Box::new(HirExpression {
                            id: HirId(82),
                            kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                            ty: None,
                            span: Span::default(),
                        }),
                    )
                } else {
                    HirExpressionKind::Literal(HirLiteral::Int(0))
                },
                ty: None,
                span: Span::default(),
            }));
            decode(&encode(&artifact).unwrap()).expect("postcard accepts runtime step validation");
            crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap())
                .expect("msgpack accepts runtime step validation");
        }
    }
}

#[test]
fn msgpack_rejects_invalid_implied_start_but_accepts_explicit_start() {
    let explicit = range_artifact(HirLiteral::Int(1), false);
    let bytes = crate::msgpack::encode_msgpack(&explicit).expect("encode explicit range");
    crate::msgpack::decode_msgpack(&bytes).expect("nonzero explicit start is valid");

    for start in [HirLiteral::Int(1), HirLiteral::Bool(false)] {
        let artifact = range_artifact(start, true);
        let bytes = crate::msgpack::encode_msgpack(&artifact).expect("encode malformed range");
        assert!(matches!(
            crate::msgpack::decode_msgpack(&bytes),
            Err(crate::msgpack::MsgpackError::Invalid(
                HirArtifactError::InvalidPresentation {
                    issue: "implied_range_start_not_zero",
                    anchor: 77
                }
            ))
        ));
    }
}

#[test]
fn method_annotation_ranges_validate_the_implied_start() {
    for (implied, start) in [(false, 1), (true, 0), (true, 1)] {
        let mut artifact = range_artifact(HirLiteral::Int(start), implied);
        let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        let range = function.body.take().unwrap().expr.unwrap();
        let method = radix_hir::HirMethod {
            def_id: radix_hir::DefId(101),
            func: (**function).clone(),
            annotations: vec![radix_hir::HirAnnotation {
                family: radix_lexer::Symbol(0),
                fields: vec![radix_hir::HirAnnotationField {
                    name: radix_lexer::Symbol(1),
                    value: radix_hir::HirAnnotationValue::Expr(range),
                    span: Span::default(),
                }],
                raw_args: Vec::new(),
                has_unpromoted_args: false,
                brace_authored: true,
                contract_id: None,
                span: Span::default(),
            }],
            receiver: radix_hir::HirReceiver::None,
            span: Span::default(),
        };
        artifact.hir.items.push(radix_hir::HirItem {
            annotations: Vec::new(),
            id: HirId(100),
            def_id: radix_hir::DefId(100),
            kind: HirItemKind::Struct(radix_hir::HirStruct {
                name: radix_lexer::Symbol(0),
                type_params: Vec::new(),
                fields: Vec::new(),
                methods: vec![method],
                implements: Vec::new(),
            }),
            span: Span::default(),
        });
        artifact.kernel_eligibility.functions.push((
            radix_hir::DefId(101),
            artifact.kernel_eligibility.functions[0].1.clone(),
        ));
        let result = decode(&encode(&artifact).unwrap());
        let msgpack =
            crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap());
        if implied && start != 0 {
            assert!(
                matches!(
                    result,
                    Err(HirArtifactError::InvalidPresentation {
                        issue: "implied_range_start_not_zero",
                        anchor: 77
                    })
                ),
                "{result:?}"
            );
            assert!(
                matches!(
                    msgpack,
                    Err(crate::msgpack::MsgpackError::Invalid(
                        HirArtifactError::InvalidPresentation {
                            issue: "implied_range_start_not_zero",
                            anchor: 77
                        }
                    ))
                ),
                "{msgpack:?}"
            );
        } else {
            result.expect("valid start accepted by postcard");
            msgpack.expect("valid start accepted by msgpack");
        }
    }
}

#[test]
fn implied_range_parameter_defaults_are_validated() {
    use radix_hir::{HirParam, HirParamMode};
    use radix_lexer::Symbol;
    use radix_types::{DefId, Type, TypeTable, USER_DEF_ID_BASE};

    for (implied, start) in [(false, 1), (true, 0), (true, 1)] {
        for cli in [false, true] {
            let mut artifact = range_artifact(HirLiteral::Int(start), implied);
            let mut types = TypeTable::new();
            let ty = types.intern(Type::Error);
            artifact.types = types.snapshot();
            let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
                panic!("expected function");
            };
            let range = *function.body.take().unwrap().expr.unwrap();
            let param = HirParam {
                def_id: DefId(USER_DEF_ID_BASE + 1),
                name: Symbol(0),
                ty,
                mode: HirParamMode::Owned,
                optional: true,
                sponte: false,
                default: Some(range),
                span: Span::default(),
            };
            if cli {
                function.cli_args = Some(param);
            } else {
                function.params.push(param);
            }
            let result = decode(&encode(&artifact).unwrap());
            let msgpack =
                crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap());
            if implied && start != 0 {
                assert!(
                    matches!(
                        result,
                        Err(HirArtifactError::InvalidPresentation {
                            issue: "implied_range_start_not_zero",
                            anchor: 77
                        })
                    ),
                    "{result:?}"
                );
                assert!(
                    matches!(
                        msgpack,
                        Err(crate::msgpack::MsgpackError::Invalid(
                            HirArtifactError::InvalidPresentation {
                                issue: "implied_range_start_not_zero",
                                anchor: 77
                            }
                        ))
                    ),
                    "{msgpack:?}"
                );
            } else {
                result.expect("valid default in postcard");
                msgpack.expect("valid default in msgpack");
            }
        }
    }
}

#[test]
fn schema_carries_the_intervallum_node_flag() {
    assert!(crate::artifact::SCHEMA_VERSION >= 144);
}

/// A folded module constant keeps its authored body for re-emission; its
/// implied range node invariants apply there too.
fn constant_authored_artifact() -> crate::artifact::HirArtifact {
    let mut artifact = stub_artifact();
    let authored = HirExpression {
        id: HirId(90),
        kind: HirExpressionKind::Range {
            start: Box::new(HirExpression {
                id: HirId(91),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(92),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: None,
        span: Span::default(),
    };
    artifact.hir.items.push(radix_hir::HirItem {
        annotations: Vec::new(),
        id: HirId(93),
        def_id: radix_types::DefId(1),
        kind: HirItemKind::Constant(radix_hir::HirConst {
            name: radix_lexer::Symbol(1),
            ty: None,
            value: HirExpression {
                id: HirId(94),
                kind: HirExpressionKind::Literal(HirLiteral::Int(10)),
                ty: None,
                span: Span::default(),
            },
            mutable: false,
            is_await: false,
            statica: Some(radix_hir::HirStatic {
                authored: Some(Box::new(authored)),
                size_decl: false,
            }),
        }),
        span: Span::default(),
    });
    artifact
}

#[test]
fn folded_authored_range_origin_survives_both_wire_formats() {
    for implied in [true, false] {
        let mut artifact = constant_authored_artifact();
        let HirItemKind::Constant(constant) = &mut artifact.hir.items[1].kind else {
            panic!("expected constant");
        };
        let HirExpressionKind::Range { implied_start, .. } = &mut constant
            .statica
            .as_mut()
            .unwrap()
            .authored
            .as_mut()
            .unwrap()
            .kind
        else {
            panic!("expected interval");
        };
        *implied_start = implied;

        let binary = decode(&encode(&artifact).unwrap()).unwrap();
        let msgpack =
            crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap())
                .unwrap();
        for decoded in [binary, msgpack] {
            let HirItemKind::Constant(constant) = &decoded.hir.items[1].kind else {
                panic!("expected constant");
            };
            let HirExpressionKind::Range { implied_start, .. } = &constant
                .statica
                .as_ref()
                .unwrap()
                .authored
                .as_ref()
                .unwrap()
                .kind
            else {
                panic!("expected interval");
            };
            assert_eq!(*implied_start, implied);
        }
    }
}

#[test]
fn msgpack_checks_implied_start_in_folded_authored_body() {
    let mut artifact = constant_authored_artifact();
    let HirItemKind::Constant(constant) = &mut artifact.hir.items[1].kind else {
        panic!("expected constant");
    };
    let authored = constant
        .statica
        .as_mut()
        .unwrap()
        .authored
        .as_mut()
        .unwrap();
    let HirExpressionKind::Range {
        start, kind, step, ..
    } = &mut authored.kind
    else {
        panic!("expected interval");
    };
    *kind = HirRangeKind::Inclusive;
    *step = Some(Box::new(HirExpression {
        id: HirId(95),
        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
        ty: None,
        span: Span::default(),
    }));
    start.kind = HirExpressionKind::Literal(HirLiteral::Int(1));
    let bytes = crate::msgpack::encode_msgpack(&artifact).unwrap();
    assert!(matches!(
        crate::msgpack::decode_msgpack(&bytes),
        Err(crate::msgpack::MsgpackError::Invalid(
            HirArtifactError::InvalidPresentation {
                issue: "implied_range_start_not_zero",
                anchor: 90
            }
        ))
    ));
}

#[test]
fn folded_module_constant_body_validates_implied_start() {
    let mut artifact = constant_authored_artifact();
    decode(&encode(&artifact).expect("encode artifact")).expect("valid authored body");
    let HirItemKind::Constant(constant) = &mut artifact.hir.items[1].kind else {
        panic!("expected constant");
    };
    let authored = constant
        .statica
        .as_mut()
        .unwrap()
        .authored
        .as_mut()
        .unwrap();
    let HirExpressionKind::Range { start, .. } = &mut authored.kind else {
        panic!("expected interval");
    };
    start.kind = HirExpressionKind::Literal(HirLiteral::Int(1));
    assert!(matches!(
        decode(&encode(&artifact).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 90
        })
    ));
}

#[test]
fn ordered_lockstep_ranges_preserve_zero_provenance() {
    use radix_lexer::Symbol;
    use radix_types::DefId;
    let mut artifact = range_artifact(HirLiteral::Int(0), true);
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function")
    };
    let first = *function.body.as_mut().unwrap().expr.take().unwrap();
    let mut second = first.clone();
    second.id = HirId(80);
    let HirExpressionKind::Range {
        start,
        end,
        implied_start,
        ..
    } = &mut second.kind
    else {
        panic!("range")
    };
    start.id = HirId(81);
    end.id = HirId(82);
    *implied_start = false;
    function.body.as_mut().unwrap().expr = Some(Box::new(HirExpression {
        id: HirId(83),
        ty: None,
        span: Span::default(),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![first, second],
            coordinates: vec![],
            bindings: vec![(DefId(1), Symbol(0)), (DefId(2), Symbol(1))],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![], None, Span::default()),
            mutable: false,
            thread: None,
        },
    }));
    let postcard = decode(&encode(&artifact).unwrap()).unwrap();
    let msgpack =
        crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap())
            .unwrap();
    for decoded in [postcard, msgpack] {
        let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
            panic!("function")
        };
        let HirExpressionKind::ForLockstep { sources, .. } =
            &function.body.as_ref().unwrap().expr.as_ref().unwrap().kind
        else {
            panic!("lockstep")
        };
        assert_eq!(
            sources
                .iter()
                .map(|source| match &source.kind {
                    HirExpressionKind::Range {
                        implied_start,
                        start,
                        ..
                    } => {
                        assert!(matches!(
                            start.kind,
                            HirExpressionKind::Literal(HirLiteral::Int(0))
                        ));
                        *implied_start
                    }
                    _ => panic!("range"),
                })
                .collect::<Vec<_>>(),
            vec![true, false]
        );
    }

    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function")
    };
    let HirExpressionKind::ForLockstep { bindings, .. } =
        &mut function.body.as_mut().unwrap().expr.as_mut().unwrap().kind
    else {
        panic!("lockstep")
    };
    bindings.pop();
    assert!(matches!(
        decode(&encode(&artifact).unwrap()),
        Err(HirArtifactError::MalformedSnapshot { kind: "hir", detail })
            if detail == "lockstep walk requires at least two sources, one binder per source, and at most one coordinate"
    ));
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function")
    };
    let HirExpressionKind::ForLockstep {
        bindings,
        coordinates,
        ..
    } = &mut function.body.as_mut().unwrap().expr.as_mut().unwrap().kind
    else {
        panic!("lockstep")
    };
    bindings.push((DefId(2), Symbol(1)));
    coordinates.extend([(DefId(3), Symbol(0)), (DefId(4), Symbol(1))]);
    assert!(matches!(
        decode(&encode(&artifact).unwrap()),
        Err(HirArtifactError::MalformedSnapshot { kind: "hir", detail })
            if detail == "lockstep walk requires at least two sources, one binder per source, and at most one coordinate"
    ));
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function")
    };
    let HirExpressionKind::ForLockstep {
        sources,
        bindings,
        coordinates,
        ..
    } = &mut function.body.as_mut().unwrap().expr.as_mut().unwrap().kind
    else {
        panic!("lockstep")
    };
    coordinates.clear();
    sources.pop();
    bindings.pop();
    assert!(matches!(
        decode(&encode(&artifact).unwrap()),
        Err(HirArtifactError::MalformedSnapshot { kind: "hir", detail })
            if detail == "lockstep walk requires at least two sources, one binder per source, and at most one coordinate"
    ));
}

#[test]
fn interface_size_annotation_ranges_validate_the_implied_start() {
    for (implied, start) in [(false, 1), (true, 0), (true, 1)] {
        let mut artifact = range_artifact(HirLiteral::Int(start), implied);
        let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        let range = function.body.take().unwrap().expr.unwrap();
        artifact.hir.items.push(radix_hir::HirItem {
            annotations: Vec::new(),
            id: HirId(100),
            def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 9),
            kind: HirItemKind::Interface(radix_hir::HirInterface {
                name: radix_lexer::Symbol(0),
                type_params: Vec::new(),
                sizes: vec![radix_hir::HirInterfaceSize {
                    def_id: radix_types::DefId(42),
                    name: radix_lexer::Symbol(1),
                    annotations: vec![radix_hir::HirAnnotation::with_fields(
                        radix_lexer::Symbol(0),
                        vec![radix_hir::HirAnnotationField {
                            name: radix_lexer::Symbol(1),
                            value: radix_hir::HirAnnotationValue::Expr(range),
                            span: Span::default(),
                        }],
                        Span::default(),
                    )],
                    span: Span::default(),
                }],
                methods: Vec::new(),
            }),
            span: Span::default(),
        });
        let postcard = decode(&encode(&artifact).unwrap());
        let msgpack =
            crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap());
        if implied && start != 0 {
            assert!(
                matches!(
                    postcard,
                    Err(HirArtifactError::InvalidPresentation {
                        issue: "implied_range_start_not_zero",
                        anchor: 77
                    })
                ),
                "{postcard:?}"
            );
            assert!(
                matches!(
                    msgpack,
                    Err(crate::msgpack::MsgpackError::Invalid(
                        HirArtifactError::InvalidPresentation {
                            issue: "implied_range_start_not_zero",
                            anchor: 77
                        }
                    ))
                ),
                "{msgpack:?}"
            );
        } else {
            postcard.expect("valid annotation range in postcard");
            msgpack.expect("valid annotation range in msgpack");
        }
    }
}

#[test]
fn test_hook_ranges_validate_implied_starts_in_both_codecs() {
    for (implied, nonliteral, start_value) in [
        (true, false, 0),
        (true, false, 1),
        (true, true, 0),
        (false, false, 1),
        (false, true, 0),
    ] {
        let mut artifact = range_artifact(HirLiteral::Int(start_value), implied);
        let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        let mut body = function.body.take().unwrap();
        if nonliteral {
            let HirExpressionKind::Range { start, .. } = &mut body.expr.as_mut().unwrap().kind
            else {
                panic!("expected range");
            };
            start.kind = HirExpressionKind::Block(HirBlock::simple(
                Vec::new(),
                Some(Box::new(HirExpression {
                    id: HirId(80),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                    ty: None,
                    span: Span::default(),
                })),
                Span::default(),
            ));
        }
        for (kind, body) in [
            (radix_hir::HirTestHookKind::Setup, HirBlock::default()),
            (radix_hir::HirTestHookKind::TeardownAsync, body),
        ] {
            artifact
                .presentation
                .test_hooks
                .push(radix_hir::HirTestHook {
                    suite_path: vec![radix_lexer::Symbol(1)],
                    kind,
                    all: false,
                    body,
                    span: Span::default(),
                });
        }
        let postcard = decode(&encode(&artifact).unwrap());
        let msgpack =
            crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap());
        if implied && (nonliteral || start_value != 0) {
            assert!(
                matches!(
                    postcard,
                    Err(HirArtifactError::InvalidPresentation {
                        issue: "implied_range_start_not_zero",
                        anchor: 77
                    })
                ),
                "{postcard:?}"
            );
            assert!(
                matches!(
                    msgpack,
                    Err(crate::msgpack::MsgpackError::Invalid(
                        HirArtifactError::InvalidPresentation {
                            issue: "implied_range_start_not_zero",
                            anchor: 77
                        }
                    ))
                ),
                "{msgpack:?}"
            );
        } else {
            postcard.expect("valid hook range in postcard");
            msgpack.expect("valid hook range in msgpack");
        }
    }
}
