use super::{FunctionCodecError, decode_functions, encode_functions, validate_function_scopes};
use crate::nodes::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirMatchArm,
    AirOriginRole, AirParam, AirPattern, AirProgram, AirValueId,
};
use crate::sexp::{
    DOCUMENT_SECTIONS, assemble_document, collect_origins, decode_origins, encode_origins,
    parse_document_sections,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span};
use radix_sexp::sexp::Sexp;
use radix_types::TypeId;

fn span(start: u32, end: u32) -> Span {
    Span { start, end }
}

fn round_trip_program(program: &AirProgram, interner: &mut Interner) -> AirProgram {
    let origins = collect_origins(program).expect("collect origins");
    let encoded = encode_functions(&program.functions, &origins, interner).expect("encode");
    let decoded = decode_functions(&encoded, &origins, interner).expect("decode");
    AirProgram { functions: decoded }
}

#[test]
fn sexp_functions_round_trip_signature_modes_and_anonymous_param() {
    let mut interner = Interner::new();
    let name = interner.intern("scale");
    let named = interner.intern("x");
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(10),
            name,
            params: vec![
                AirParam {
                    value: AirValueId(0),
                    source: DefId(11),
                    name: Some(named),
                    ty: TypeId(1),
                    mode: HirParamMode::Ref,
                    span: span(10, 20),
                },
                AirParam {
                    value: AirValueId(1),
                    source: DefId(12),
                    name: None,
                    ty: TypeId(1),
                    mode: HirParamMode::Owned,
                    span: span(21, 30),
                },
                AirParam {
                    value: AirValueId(2),
                    source: DefId(13),
                    name: Some(interner.intern("axis")),
                    ty: TypeId(2),
                    mode: HirParamMode::Axis,
                    span: span(31, 40),
                },
                AirParam {
                    value: AirValueId(3),
                    source: DefId(14),
                    name: Some(interner.intern("buf")),
                    ty: TypeId(1),
                    mode: HirParamMode::Mut,
                    span: span(41, 50),
                },
                AirParam {
                    value: AirValueId(4),
                    source: DefId(15),
                    name: Some(interner.intern("moved")),
                    ty: TypeId(1),
                    mode: HirParamMode::From,
                    span: span(51, 60),
                },
            ],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::Copy(AirValueId(0)),
                    ty: TypeId(1),
                    span: span(70, 80),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(5)),
                span(65, 90),
            ),
            return_ty: TypeId(1),
            span: span(1, 100),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };

    let decoded = round_trip_program(&program, &mut interner);
    assert_eq!(decoded, program);
    assert!(decoded.functions[0].params[1].name.is_none());
    assert_eq!(decoded.functions[0].params[0].mode, HirParamMode::Ref);
    assert_eq!(decoded.functions[0].params[2].mode, HirParamMode::Axis);
    assert_eq!(decoded.functions[0].params[3].mode, HirParamMode::Mut);
    assert_eq!(decoded.functions[0].params[4].mode, HirParamMode::From);
    validate_function_scopes(&decoded).expect("scopes");
}

#[test]
fn sexp_functions_round_trip_block_if_match_patterns_and_results() {
    let mut interner = Interner::new();
    let name = interner.intern("dispatch");
    let binding_name = interner.intern("n");
    let alias_name = interner.intern("as_n");
    let cond = AirValueId(0);
    let scrutinee = AirValueId(1);
    let then_v = AirValueId(2);
    let else_v = AirValueId(3);
    let arm_v = AirValueId(4);
    let nested_v = AirValueId(5);
    let outer = AirValueId(6);

    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(20),
            name,
            params: vec![
                AirParam {
                    value: cond,
                    source: DefId(21),
                    name: Some(interner.intern("cond")),
                    ty: TypeId(0),
                    mode: HirParamMode::Owned,
                    span: span(5, 10),
                },
                AirParam {
                    value: scrutinee,
                    source: DefId(22),
                    name: Some(interner.intern("value")),
                    ty: TypeId(1),
                    mode: HirParamMode::Owned,
                    span: span(11, 20),
                },
            ],
            body: AirBlock::new(
                vec![AirBinding {
                    value: outer,
                    expr: AirExpr::If {
                        cond,
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: then_v,
                                expr: AirExpr::Literal(AirLiteral::Int(1)),
                                ty: TypeId(1),
                                span: span(40, 50),
                                role: AirOriginRole::Primal,
                            }],
                            Some(then_v),
                            span(35, 55),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: else_v,
                                expr: AirExpr::Match {
                                    scrutinees: vec![scrutinee],
                                    arms: vec![
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Wildcard],
                                            body: AirBlock::new(
                                                vec![AirBinding {
                                                    value: arm_v,
                                                    expr: AirExpr::Block(Box::new(AirBlock::new(
                                                        vec![AirBinding {
                                                            value: nested_v,
                                                            expr: AirExpr::Copy(scrutinee),
                                                            ty: TypeId(1),
                                                            span: span(90, 100),
                                                            role: AirOriginRole::Primal,
                                                        }],
                                                        Some(nested_v),
                                                        span(85, 105),
                                                    ))),
                                                    ty: TypeId(1),
                                                    span: span(80, 110),
                                                    role: AirOriginRole::Primal,
                                                }],
                                                Some(arm_v),
                                                span(75, 115),
                                            ),
                                            span: span(70, 120),
                                        },
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                            body: AirBlock::new(
                                                vec![],
                                                Some(scrutinee),
                                                span(121, 123),
                                            ),
                                            span: span(121, 124),
                                        },
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Alias(
                                                DefId(30),
                                                alias_name,
                                                Box::new(AirPattern::Binding(
                                                    DefId(31),
                                                    binding_name,
                                                )),
                                            )],
                                            body: AirBlock::new(
                                                vec![],
                                                Some(scrutinee),
                                                span(130, 140),
                                            ),
                                            span: span(125, 145),
                                        },
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Variant(
                                                DefId(32),
                                                vec![AirPattern::Wildcard],
                                            )],
                                            body: AirBlock::new(
                                                vec![],
                                                Some(scrutinee),
                                                span(150, 160),
                                            ),
                                            span: span(148, 165),
                                        },
                                    ],
                                },
                                ty: TypeId(1),
                                span: span(60, 170),
                                role: AirOriginRole::Primal,
                            }],
                            Some(else_v),
                            span(58, 175),
                        ))),
                    },
                    ty: TypeId(1),
                    span: span(30, 180),
                    role: AirOriginRole::Primal,
                }],
                Some(outer),
                span(25, 190),
            ),
            return_ty: TypeId(1),
            span: span(1, 200),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };

    let decoded = round_trip_program(&program, &mut interner);
    assert_eq!(decoded, program);
    validate_function_scopes(&decoded).expect("scopes");
}

#[test]
fn sexp_functions_preserves_binding_order_and_origin_roles() {
    let mut interner = Interner::new();
    let name = interner.intern("unrolled");
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(40),
            name,
            params: vec![AirParam {
                value: AirValueId(0),
                source: DefId(41),
                name: Some(interner.intern("x")),
                ty: TypeId(1),
                mode: HirParamMode::Owned,
                span: span(2, 4),
            }],
            body: AirBlock::new(
                vec![
                    AirBinding {
                        value: AirValueId(1),
                        expr: AirExpr::Copy(AirValueId(0)),
                        ty: TypeId(1),
                        span: span(10, 20),
                        role: AirOriginRole::Unroll {
                            loop_span_start: 10,
                            iter: 0,
                        },
                    },
                    AirBinding {
                        value: AirValueId(2),
                        expr: AirExpr::Copy(AirValueId(1)),
                        ty: TypeId(1),
                        span: span(21, 30),
                        role: AirOriginRole::Unroll {
                            loop_span_start: 10,
                            iter: 1,
                        },
                    },
                ],
                Some(AirValueId(2)),
                span(5, 40),
            ),
            return_ty: TypeId(1),
            span: span(1, 50),
            device: false,
            role: AirOriginRole::Lifted {
                closure_span_start: 1,
            },
        }],
    };

    let origins = collect_origins(&program).unwrap();
    let encoded = encode_functions(&program.functions, &origins, &interner).unwrap();
    let text = encoded[0].to_string_compact();
    let first = text.find("v1").expect("first binding");
    let second = text.find("v2").expect("second binding");
    assert!(first < second);

    let decoded = decode_functions(&encoded, &origins, &mut interner).unwrap();
    assert_eq!(decoded[0].role, program.functions[0].role);
    assert_eq!(
        decoded[0].body.bindings[0].role,
        program.functions[0].body.bindings[0].role
    );
    assert_eq!(
        decoded[0].body.bindings[1].role,
        program.functions[0].body.bindings[1].role
    );
}

#[test]
fn sexp_functions_rejects_out_of_scope_value_and_unknown_callee() {
    let mut interner = Interner::new();
    let name = interner.intern("bad");
    let nested_escape = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(50),
            name,
            params: vec![AirParam {
                value: AirValueId(0),
                source: DefId(51),
                name: Some(interner.intern("x")),
                ty: TypeId(1),
                mode: HirParamMode::Owned,
                span: span(1, 2),
            }],
            body: AirBlock::new(
                vec![
                    AirBinding {
                        value: AirValueId(1),
                        expr: AirExpr::Block(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(2),
                                expr: AirExpr::Copy(AirValueId(0)),
                                ty: TypeId(1),
                                span: span(10, 20),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(2)),
                            span(8, 22),
                        ))),
                        ty: TypeId(1),
                        span: span(5, 25),
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: AirValueId(3),
                        // Nested binding v2 must not escape.
                        expr: AirExpr::Copy(AirValueId(2)),
                        ty: TypeId(1),
                        span: span(30, 40),
                        role: AirOriginRole::Primal,
                    },
                ],
                Some(AirValueId(3)),
                span(3, 45),
            ),
            return_ty: TypeId(1),
            span: span(1, 50),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    assert!(matches!(
        validate_function_scopes(&nested_escape),
        Err(FunctionCodecError::DanglingReference { .. })
    ));

    let unknown_callee = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(60),
            name: interner.intern("caller"),
            params: vec![],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(0),
                    expr: AirExpr::Call {
                        callee: DefId(999),
                        args: vec![],
                    },
                    ty: TypeId(1),
                    span: span(10, 20),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(0)),
                span(5, 25),
            ),
            return_ty: TypeId(1),
            span: span(1, 30),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    assert!(matches!(
        validate_function_scopes(&unknown_callee),
        Err(FunctionCodecError::DanglingReference { detail }) if detail.contains("callee")
    ));
}

#[test]
fn sexp_functions_accepts_in_scope_call_to_known_source() {
    let mut interner = Interner::new();
    let callee_name = interner.intern("helper");
    let caller_name = interner.intern("main");
    let program = AirProgram {
        functions: vec![
            AirFunction {
                id: AirFunctionId(0),
                source: DefId(70),
                name: callee_name,
                params: vec![],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(0),
                        expr: AirExpr::Literal(AirLiteral::Int(1)),
                        ty: TypeId(1),
                        span: span(10, 20),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(0)),
                    span(5, 25),
                ),
                return_ty: TypeId(1),
                span: span(1, 30),
                device: false,
                role: AirOriginRole::Primal,
            },
            AirFunction {
                id: AirFunctionId(1),
                source: DefId(71),
                name: caller_name,
                params: vec![],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(0),
                        expr: AirExpr::Call {
                            callee: DefId(70),
                            args: vec![],
                        },
                        ty: TypeId(1),
                        span: span(40, 50),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(0)),
                    span(35, 55),
                ),
                return_ty: TypeId(1),
                span: span(31, 60),
                device: false,
                role: AirOriginRole::Primal,
            },
        ],
    };
    let decoded = round_trip_program(&program, &mut interner);
    assert_eq!(decoded, program);
    validate_function_scopes(&decoded).expect("known callee in scope");
}

#[test]
fn sexp_functions_rejects_handle_gap_and_unknown_mode() {
    let mut interner = Interner::new();
    let origins = vec![crate::sexp::AirOriginEntry {
        def: DefId(1),
        span: span(1, 2),
        role: AirOriginRole::Primal,
    }];
    let gap = Sexp::List(vec![
        Sexp::Symbol("fn".into()),
        Sexp::Symbol("f1".into()),
        Sexp::List(vec![Sexp::Symbol("name".into()), Sexp::Str("x".into())]),
        Sexp::List(vec![
            Sexp::Symbol("source".into()),
            Sexp::List(vec![Sexp::Symbol("def".into()), Sexp::Uint(1)]),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("origin".into()),
            Sexp::Symbol("o0".into()),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("span".into()),
            Sexp::Uint(1),
            Sexp::Uint(2),
        ]),
        Sexp::List(vec![
            Sexp::Symbol("device".into()),
            Sexp::Symbol("false".into()),
        ]),
        Sexp::List(vec![Sexp::Symbol("params".into())]),
        Sexp::List(vec![Sexp::Symbol("ret".into()), Sexp::Symbol("t0".into())]),
        Sexp::List(vec![
            Sexp::Symbol("body".into()),
            Sexp::List(vec![
                Sexp::Symbol("block".into()),
                Sexp::List(vec![
                    Sexp::Symbol("span".into()),
                    Sexp::Uint(1),
                    Sexp::Uint(2),
                ]),
            ]),
        ]),
    ]);
    assert!(matches!(
        decode_functions(&[gap], &origins, &mut interner),
        Err(FunctionCodecError::HandleGap {
            expected: 0,
            found: 1
        })
    ));

    let bad_mode = "\
(fn f0
  (name \"x\")
  (source (def 1))
  (origin o0)
  (span 1 2)
  (device false)
  (params
    (param v0
      (source (def 2))
      (name \"p\")
      (ty t0)
      (mode borrowed)
      (span 3 4)))
  (ret t0)
  (body (block (span 5 6))))";
    let parsed = radix_sexp::sexp::parse(bad_mode).unwrap();
    assert!(matches!(
        decode_functions(&[parsed], &origins, &mut interner),
        Err(FunctionCodecError::Malformed { .. })
    ));
}

#[test]
fn sexp_functions_compose_into_document_section() {
    let mut interner = Interner::new();
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(80),
            name: interner.intern("id"),
            params: vec![AirParam {
                value: AirValueId(0),
                source: DefId(81),
                name: Some(interner.intern("x")),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(2, 3),
            }],
            body: AirBlock::new(vec![], Some(AirValueId(0)), span(4, 5)),
            return_ty: TypeId(0),
            span: span(1, 6),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    let origins = collect_origins(&program).unwrap();
    let origin_body = encode_origins(&origins).unwrap();
    let function_body = encode_functions(&program.functions, &origins, &interner).unwrap();
    let types: [Sexp; 0] = [];
    let companions: [Sexp; 0] = [];
    let document = assemble_document([&types, &origin_body, &function_body, &companions]);
    let text = document.to_string_pretty();
    assert!(text.contains("(device false)"), "{text}");
    let sections = parse_document_sections(&text).unwrap();
    assert_eq!(DOCUMENT_SECTIONS[2], "functions");
    let decoded_origins = decode_origins(&sections[1]).unwrap();
    let decoded_fns = decode_functions(&sections[2], &decoded_origins, &mut interner).unwrap();
    assert_eq!(decoded_fns, program.functions);
}

#[test]
fn sexp_functions_round_trip_and_validate_device_posture() {
    let mut interner = Interner::new();
    let mut make_fn = |id, source, device| AirFunction {
        id: AirFunctionId(id),
        source: DefId(source),
        name: interner.intern(if device { "kernel_fn" } else { "host_fn" }),
        params: vec![],
        body: AirBlock::new(vec![], None, span(10, 20)),
        return_ty: TypeId(0),
        span: span(1, 20),
        device,
        role: AirOriginRole::Primal,
    };
    let program = AirProgram {
        functions: vec![make_fn(0, 10, false), make_fn(1, 11, true)],
    };
    let origins = collect_origins(&program).unwrap();
    let encoded = encode_functions(&program.functions, &origins, &interner).unwrap();
    let rendered = encoded
        .iter()
        .map(Sexp::to_string_pretty)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(rendered.contains("(device false)"), "{rendered}");
    assert!(rendered.contains("(device true)"), "{rendered}");

    let decoded = decode_functions(&encoded, &origins, &mut interner).unwrap();
    assert_eq!(decoded, program.functions);
    assert!(!decoded[0].device);
    assert!(decoded[1].device);

    for bad_device in [
        "",
        "(device maybe)",
        "(device 1)",
        "(device true) (device false)",
    ] {
        let source = format!(
            "\
(fn f0
  (name \"host_fn\")
  (source (def 10))
  (origin o0)
  (span 1 20)
  {bad_device}
  (params)
  (ret t0)
  (body (block (span 10 20))))"
        );
        let parsed = radix_sexp::sexp::parse(&source).unwrap();
        assert!(
            matches!(
                decode_functions(&[parsed], &origins, &mut interner),
                Err(FunctionCodecError::Malformed { .. })
            ),
            "expected malformed error for {bad_device:?}"
        );
    }
}

fn scope_test_program(interner: &mut Interner, body: AirBlock) -> AirProgram {
    AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(100),
            name: interner.intern("scope_test"),
            params: vec![AirParam {
                value: AirValueId(0),
                source: DefId(101),
                name: Some(interner.intern("p0")),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(1, 2),
            }],
            body,
            return_ty: TypeId(0),
            span: span(1, 100),
            device: false,
            role: AirOriginRole::Primal,
        }],
    }
}

#[test]
fn validate_function_scopes_isolates_nested_blocks_branches_and_match_arms() {
    let mut interner = Interner::new();
    let v0 = AirValueId(0);
    let v1 = AirValueId(1);
    let v2 = AirValueId(2);
    let v3 = AirValueId(3);
    let v4 = AirValueId(4);
    let v5 = AirValueId(5);
    let v6 = AirValueId(6);
    let v7 = AirValueId(7);
    let v8 = AirValueId(8);
    let v9 = AirValueId(9);

    let binding = |value: AirValueId, expr: AirExpr| AirBinding {
        value,
        expr,
        ty: TypeId(0),
        span: span(10, 20),
        role: AirOriginRole::Primal,
    };

    let valid = scope_test_program(
        &mut interner,
        AirBlock::new(
            vec![
                binding(v1, AirExpr::Copy(v0)),
                binding(
                    v7,
                    AirExpr::Block(Box::new(AirBlock::new(
                        vec![binding(v2, AirExpr::Copy(v1))],
                        Some(v2),
                        span(20, 30),
                    ))),
                ),
                binding(
                    v8,
                    AirExpr::If {
                        cond: v1,
                        then_block: Box::new(AirBlock::new(
                            vec![binding(v3, AirExpr::Copy(v1))],
                            Some(v3),
                            span(30, 40),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![binding(v4, AirExpr::Copy(v1))],
                            Some(v4),
                            span(40, 50),
                        ))),
                    },
                ),
                binding(
                    v9,
                    AirExpr::Match {
                        scrutinees: vec![v1],
                        arms: vec![
                            AirMatchArm {
                                patterns: vec![AirPattern::Wildcard],
                                body: AirBlock::new(
                                    vec![binding(v5, AirExpr::Copy(v1))],
                                    Some(v5),
                                    span(50, 60),
                                ),
                                span: span(50, 60),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                body: AirBlock::new(
                                    vec![binding(v6, AirExpr::Copy(v1))],
                                    Some(v6),
                                    span(60, 70),
                                ),
                                span: span(60, 70),
                            },
                        ],
                    },
                ),
            ],
            Some(v9),
            span(5, 90),
        ),
    );
    validate_function_scopes(&valid).expect("isolated nested scopes validate");

    // Bindings from any nested block, branch, or arm must not escape to outer result.
    for escaped in [v2, v3, v4, v5, v6] {
        let mut leaking = valid.clone();
        leaking.functions[0].body.result = Some(escaped);
        assert!(
            matches!(
                validate_function_scopes(&leaking),
                Err(FunctionCodecError::DanglingReference { .. })
            ),
            "expected dangling reference for escaped v{}",
            escaped.0
        );
    }

    // Sibling branch isolation: else_block cannot see then_block binding v3.
    let mut sibling_branch_leak = valid.clone();
    if let AirExpr::If {
        else_block: Some(else_block),
        ..
    } = &mut sibling_branch_leak.functions[0].body.bindings[2].expr
    {
        else_block.bindings[0].expr = AirExpr::Copy(v3);
    }
    assert!(matches!(
        validate_function_scopes(&sibling_branch_leak),
        Err(FunctionCodecError::DanglingReference { .. })
    ));

    // Sibling arm isolation: arm 1 cannot see arm 0 binding v5.
    let mut sibling_arm_leak = valid.clone();
    if let AirExpr::Match { arms, .. } = &mut sibling_arm_leak.functions[0].body.bindings[3].expr {
        arms[1].body.bindings[0].expr = AirExpr::Copy(v5);
    }
    assert!(matches!(
        validate_function_scopes(&sibling_arm_leak),
        Err(FunctionCodecError::DanglingReference { .. })
    ));

    // Duplicate value IDs across sibling arms are still rejected as Malformed.
    let mut dup_arm = valid.clone();
    if let AirExpr::Match { arms, .. } = &mut dup_arm.functions[0].body.bindings[3].expr {
        arms[1].body.bindings[0].value = v5;
        arms[1].body.result = Some(v5);
    }
    assert!(matches!(
        validate_function_scopes(&dup_arm),
        Err(FunctionCodecError::Malformed { ref detail }) if detail.contains("duplicate value v5")
    ));

    // Rebinding an outer value ID inside a nested block is rejected as Malformed.
    let mut dup_outer = valid;
    if let AirExpr::Block(inner) = &mut dup_outer.functions[0].body.bindings[1].expr {
        inner.bindings[0].value = v1;
        inner.result = Some(v1);
    }
    assert!(matches!(
        validate_function_scopes(&dup_outer),
        Err(FunctionCodecError::Malformed { ref detail }) if detail.contains("duplicate value v1")
    ));
}

fn wide_scope_program(prefix_len: u32, sibling_count: u32) -> AirProgram {
    let mut interner = Interner::new();
    let param = AirValueId(0);
    let mut next_id = 1_u32;
    let mut next_value = || {
        let id = AirValueId(next_id);
        next_id += 1;
        id
    };

    let mut bindings = Vec::with_capacity((prefix_len + sibling_count * 3) as usize);
    for _ in 0..prefix_len {
        let val = next_value();
        bindings.push(AirBinding {
            value: val,
            expr: AirExpr::Literal(AirLiteral::Int(1)),
            ty: TypeId(0),
            span: span(10, 20),
            role: AirOriginRole::Primal,
        });
    }

    for _ in 0..sibling_count {
        let inner_block_val = next_value();
        let outer_block_val = next_value();
        bindings.push(AirBinding {
            value: outer_block_val,
            expr: AirExpr::Block(Box::new(AirBlock::new(
                vec![AirBinding {
                    value: inner_block_val,
                    expr: AirExpr::Copy(param),
                    ty: TypeId(0),
                    span: span(20, 30),
                    role: AirOriginRole::Primal,
                }],
                Some(inner_block_val),
                span(20, 30),
            ))),
            ty: TypeId(0),
            span: span(20, 30),
            role: AirOriginRole::Primal,
        });

        let then_val = next_value();
        let else_val = next_value();
        let if_val = next_value();
        bindings.push(AirBinding {
            value: if_val,
            expr: AirExpr::If {
                cond: param,
                then_block: Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: then_val,
                        expr: AirExpr::Copy(param),
                        ty: TypeId(0),
                        span: span(30, 40),
                        role: AirOriginRole::Primal,
                    }],
                    Some(then_val),
                    span(30, 40),
                )),
                else_block: Some(Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: else_val,
                        expr: AirExpr::Copy(param),
                        ty: TypeId(0),
                        span: span(40, 50),
                        role: AirOriginRole::Primal,
                    }],
                    Some(else_val),
                    span(40, 50),
                ))),
            },
            ty: TypeId(0),
            span: span(30, 50),
            role: AirOriginRole::Primal,
        });

        let arm0_val = next_value();
        let arm1_val = next_value();
        let match_val = next_value();
        bindings.push(AirBinding {
            value: match_val,
            expr: AirExpr::Match {
                scrutinees: vec![param],
                arms: vec![
                    AirMatchArm {
                        patterns: vec![AirPattern::Wildcard],
                        body: AirBlock::new(
                            vec![AirBinding {
                                value: arm0_val,
                                expr: AirExpr::Copy(param),
                                ty: TypeId(0),
                                span: span(50, 60),
                                role: AirOriginRole::Primal,
                            }],
                            Some(arm0_val),
                            span(50, 60),
                        ),
                        span: span(50, 60),
                    },
                    AirMatchArm {
                        patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                        body: AirBlock::new(
                            vec![AirBinding {
                                value: arm1_val,
                                expr: AirExpr::Copy(param),
                                ty: TypeId(0),
                                span: span(60, 70),
                                role: AirOriginRole::Primal,
                            }],
                            Some(arm1_val),
                            span(60, 70),
                        ),
                        span: span(60, 70),
                    },
                ],
            },
            ty: TypeId(0),
            span: span(50, 70),
            role: AirOriginRole::Primal,
        });
    }

    let result = bindings.last().map(|binding| binding.value);
    scope_test_program(&mut interner, AirBlock::new(bindings, result, span(5, 90)))
}

#[test]
fn validate_function_scopes_allocations_do_not_scale_with_prefix_times_siblings() {
    use crate::scope_allocations_test::measure_allocations;

    let measure = |prefix_len: u32, sibling_count: u32| {
        let program = wide_scope_program(prefix_len, sibling_count);
        let (result, stats) = measure_allocations(|| validate_function_scopes(&program));
        result.expect("wide scope fixture validates");
        stats
    };

    let narrow_n = measure(16, 128);
    let narrow_2n = measure(16, 256);
    let wide_n = measure(1024, 128);
    let wide_2n = measure(1024, 256);

    // 256 siblings * 5 nested scopes = 1,280 nested blocks/branches/arms.
    // Sharing `visible` via the undo stack keeps total allocations logarithmic
    // in total bindings rather than one snapshot per nested scope.
    assert!(
        wide_2n.count < 64,
        "expected O(log(prefix + siblings)) allocations, got {} across 1,280 nested scopes",
        wide_2n.count
    );

    let narrow_delta_bytes = narrow_2n.bytes.saturating_sub(narrow_n.bytes);
    let wide_delta_bytes = wide_2n.bytes.saturating_sub(wide_n.bytes);
    assert!(
        wide_delta_bytes <= narrow_delta_bytes.saturating_mul(4).saturating_add(65_536)
            && wide_delta_bytes < 256 * 1024,
        "wide 2N-N byte delta ({wide_delta_bytes}) scaled with prefix*siblings (narrow delta {narrow_delta_bytes})"
    );
}
