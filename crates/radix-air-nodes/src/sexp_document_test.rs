use super::{
    AirDocument, DocumentCodecError, air_expr_variant_inventory, air_expr_variant_name,
    collect_expr_variant_names, decode_document, decode_document_validated, diagnose_envelope,
    document_from_program, encode_document, round_trip_document, validate_document,
};
use crate::nodes::{
    AirBinding, AirBlock, AirCompanionLink, AirExpr, AirFunction, AirFunctionId, AirLiteral,
    AirMatchArm, AirOriginRole, AirParam, AirPattern, AirProgram, AirTensorOp, AirValueId,
};
use crate::sexp::{
    AirType, EnvelopeError, ExprCodecError, FunctionCodecError, SCHEMA_VERSION, TypeCodecError,
    assemble_document, collect_origins, decode_origins, encode_origins,
};
use radix_hir::{DefId, HirParamMode};
use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::{
    IndexId, TypeId,
    scaled_contraction::{
        AxisSize, GroupWidth, ScaledContraction, ScaledEvidence, ScaledOperand, ScaledOrientation,
    },
};

fn span(start: u32, end: u32) -> radix_lexer::Span {
    radix_lexer::Span { start, end }
}

/// Post-transform fixture: all four origin roles, companion five-field row,
/// nested block/if/match, anonymous param, and several leaf expr families.
fn post_transform_fixture(interner: &mut Interner) -> AirDocument {
    let primal_name = interner.intern("loss");
    let backward_name = interner.intern("loss_grad");
    let lifted_name = interner.intern("lifted_cb");
    let x = interner.intern("x");
    let cot = interner.intern("cot_out");
    let binding = interner.intern("n");

    let types = vec![
        AirType::Width(radix_types::NumericWidth::F64),
        AirType::Bool,
        AirType::Exact,
        AirType::Tensor {
            element: crate::sexp::TypeElement::Width(radix_types::NumericWidth::F64),
            dims: vec![2, 2],
        },
    ];

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(100),
        name: primal_name,
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(110),
                name: Some(x),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(10, 20),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(111),
                name: None, // anonymous reverse-AD style placeholder
                ty: TypeId(0),
                mode: HirParamMode::From,
                span: span(21, 30),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Literal(AirLiteral::Float(1.0)),
                    ty: TypeId(0),
                    span: span(40, 50),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Binary {
                        op: crate::nodes::AirBinOp::Mul,
                        lhs: AirValueId(0),
                        rhs: AirValueId(2),
                    },
                    ty: TypeId(0),
                    span: span(51, 60),
                    role: AirOriginRole::Unroll {
                        loop_span_start: 51,
                        iter: 0,
                    },
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::If {
                        cond: AirValueId(0),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(5),
                                expr: AirExpr::Block(Box::new(AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(6),
                                        expr: AirExpr::Copy(AirValueId(3)),
                                        ty: TypeId(0),
                                        span: span(80, 90),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(6)),
                                    span(75, 95),
                                ))),
                                ty: TypeId(0),
                                span: span(70, 100),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(5)),
                            span(65, 105),
                        )),
                        else_block: Some(Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(7),
                                expr: AirExpr::Match {
                                    scrutinees: vec![AirValueId(0)],
                                    arms: vec![
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Wildcard],
                                            body: AirBlock::new(
                                                vec![AirBinding {
                                                    value: AirValueId(8),
                                                    expr: AirExpr::Call {
                                                        callee: DefId(102),
                                                        args: vec![AirValueId(0)],
                                                    },
                                                    ty: TypeId(0),
                                                    span: span(130, 140),
                                                    role: AirOriginRole::Primal,
                                                }],
                                                Some(AirValueId(8)),
                                                span(125, 145),
                                            ),
                                            span: span(120, 150),
                                        },
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                            body: AirBlock::new(
                                                vec![],
                                                Some(AirValueId(3)),
                                                span(151, 153),
                                            ),
                                            span: span(151, 154),
                                        },
                                        AirMatchArm {
                                            patterns: vec![AirPattern::Binding(DefId(30), binding)],
                                            body: AirBlock::new(
                                                vec![],
                                                Some(AirValueId(3)),
                                                span(160, 170),
                                            ),
                                            span: span(155, 175),
                                        },
                                    ],
                                },
                                ty: TypeId(0),
                                span: span(110, 180),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(7)),
                            span(108, 185),
                        ))),
                    },
                    ty: TypeId(0),
                    span: span(61, 190),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(9),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Abs,
                        args: vec![AirValueId(4)],
                    },
                    ty: TypeId(3),
                    span: span(200, 210),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(13),
                    expr: AirExpr::Literal(AirLiteral::ExactDec(interner.intern("1.0"))),
                    ty: TypeId(2),
                    span: span(210, 211),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(10),
                    expr: AirExpr::Materialize {
                        width: radix_types::NumericWidth::F64,
                        value: AirValueId(13),
                    },
                    ty: TypeId(0),
                    span: span(211, 220),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(11),
                    expr: AirExpr::ShapeSize {
                        shape: IndexId(0),
                        axis: None,
                    },
                    ty: TypeId(0),
                    span: span(221, 230),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(12),
                    expr: AirExpr::Unit,
                    ty: TypeId(1),
                    span: span(231, 235),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(9)),
            span(35, 240),
        ),
        return_ty: TypeId(3),
        span: span(1, 250),
        device: false,
        role: AirOriginRole::Primal,
    };

    let backward = AirFunction {
        id: AirFunctionId(1),
        source: DefId(101),
        name: backward_name,
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(110),
                name: Some(x),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(260, 270),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(112),
                name: Some(cot),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(271, 280),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Copy(AirValueId(1)),
                ty: TypeId(0),
                span: span(300, 320),
                role: AirOriginRole::Vjp {
                    primal_fn: AirFunctionId(0),
                    primal_bind: AirValueId(3),
                },
            }],
            Some(AirValueId(2)),
            span(290, 330),
        ),
        return_ty: TypeId(0),
        span: span(255, 340),
        device: false,
        role: AirOriginRole::Primal,
    };

    let lifted = AirFunction {
        id: AirFunctionId(2),
        source: DefId(102),
        name: lifted_name,
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(113),
            name: Some(interner.intern("arg")),
            ty: TypeId(0),
            mode: HirParamMode::Ref,
            span: span(350, 360),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Array(vec![AirValueId(0)]),
                    ty: TypeId(3),
                    span: span(370, 380),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Tuple(vec![AirValueId(0), AirValueId(0)]),
                    ty: TypeId(0),
                    span: span(381, 390),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::ScaledContraction {
                        contract: Box::new(ScaledContraction {
                            operand: ScaledOperand {
                                weights: TypeId(3),
                                scales: TypeId(3),
                                biases: None,
                            },
                            peer: TypeId(3),
                            element: TypeId(0),
                            orientation: ScaledOrientation::Left,
                            evidence: ScaledEvidence {
                                rows: AxisSize::Literal(2),
                                contracted: AxisSize::Literal(2),
                                groups: 1,
                                group_width: GroupWidth::Literal(2),
                            },
                        }),
                        args: vec![AirValueId(0), AirValueId(0), AirValueId(0)],
                    },
                    ty: TypeId(3),
                    span: span(391, 410),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(0)),
            span(365, 420),
        ),
        return_ty: TypeId(0),
        span: span(345, 430),
        device: false,
        role: AirOriginRole::Lifted {
            closure_span_start: 345,
        },
    };

    let program = AirProgram {
        functions: vec![primal, backward, lifted],
    };
    let companions = vec![AirCompanionLink {
        primal: AirFunctionId(0),
        backward: AirFunctionId(1),
        wrt: vec![AirValueId(0)],
        explicit_wrt: true,
        device: false,
    }];
    document_from_program(program, types, companions).expect("collect origins")
}

#[test]
fn sexp_document_round_trip_post_transform_fixture() {
    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    validate_document(&doc).expect("fixture validates");

    let (first, second, decoded) = round_trip_document(&doc, &mut interner).expect("round trip");
    assert_eq!(first, second, "canonical re-encoding must be stable");
    assert_eq!(decoded.types, doc.types);
    assert_eq!(decoded.origins, doc.origins);
    assert_eq!(decoded.companions, doc.companions);
    assert_eq!(decoded.program, doc.program);

    // All four origin roles appear in the projected table.
    let roles: Vec<_> = doc.origins.iter().map(|o| o.role).collect();
    assert!(roles.iter().any(|r| r.is_primal()));
    assert!(roles.iter().any(|r| r.is_unroll()));
    assert!(roles.iter().any(|r| r.is_lifted()));
    assert!(roles.iter().any(|r| r.is_vjp()));

    // Companion five-field row preserved.
    let link = &decoded.companions[0];
    assert_eq!(link.primal, AirFunctionId(0));
    assert_eq!(link.backward, AirFunctionId(1));
    assert_eq!(link.wrt, vec![AirValueId(0)]);
    assert!(link.explicit_wrt);
    assert!(!link.device);

    assert!(decoded.program.functions[0].params[1].name.is_none());
}

#[test]
fn sexp_document_rejects_unsupported_schema_and_malformed_payloads() {
    let mut interner = Interner::new();
    assert_eq!(
        diagnose_envelope("(air (schema 9) (types) (origins) (functions) (companions))"),
        Err(EnvelopeError::UnsupportedSchema(9))
    );
    assert_eq!(SCHEMA_VERSION, 1);

    let err = decode_document(
        "(air (schema 1) (types) (origins) (functions) (companions) (extra))",
        &mut interner,
    );
    assert!(matches!(
        err,
        Err(DocumentCodecError::Document(
            crate::sexp::DocumentError::Field(crate::sexp::FieldError::UnknownField { .. })
        ))
    ));

    let err = decode_document(
        "(mir (schema 1) (types) (origins) (functions) (companions))",
        &mut interner,
    );
    assert!(matches!(
        err,
        Err(DocumentCodecError::Document(
            crate::sexp::DocumentError::Envelope(EnvelopeError::InvalidEnvelope)
        ))
    ));

    // Malformed types body after a valid envelope.
    let bad_types = "\
(air (schema 1)
  (types (t0))
  (origins)
  (functions)
  (companions))";
    let err = decode_document(bad_types, &mut interner);
    assert!(matches!(err, Err(DocumentCodecError::Types(_))));
}

#[test]
fn sexp_document_rejects_invalid_graphs() {
    let mut interner = Interner::new();
    let mut doc = post_transform_fixture(&mut interner);

    // Out-of-scope value reference.
    doc.program.functions[0].body.bindings[0].expr = AirExpr::Copy(AirValueId(99));
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::Functions(_))
    ));

    // Restore and break companion wrt.
    doc = post_transform_fixture(&mut interner);
    doc.companions[0].wrt = vec![AirValueId(99)];
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::Origins(_))
    ));

    // Restore and break type handle.
    doc = post_transform_fixture(&mut interner);
    doc.program.functions[0].return_ty = TypeId(99);
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::InvalidGraph { .. })
    ));

    // Unknown callee.
    doc = post_transform_fixture(&mut interner);
    doc.program.functions[0].body.bindings.push(AirBinding {
        value: AirValueId(20),
        expr: AirExpr::Call {
            callee: DefId(9999),
            args: vec![],
        },
        ty: TypeId(0),
        span: span(500, 510),
        role: AirOriginRole::Primal,
    });
    // Re-collect origins so the new binding has a table row.
    doc.origins = collect_origins(&doc.program).unwrap();
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::Functions(_))
    ));

    // Origins cleared: functions/bindings no longer resolve through the table.
    doc = post_transform_fixture(&mut interner);
    doc.origins.clear();
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::InvalidGraph { .. })
    ));

    // Origin (def, span) mutated out from under the program.
    doc = post_transform_fixture(&mut interner);
    doc.origins[0].def = DefId(999_999);
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::InvalidGraph { .. })
    ));

    // Tensor element Ref out of range (types-table prior-only rule).
    doc = post_transform_fixture(&mut interner);
    doc.types = vec![AirType::Tensor {
        element: crate::sexp::TypeElement::Ref(99),
        dims: vec![2],
    }];
    // Keep program TypeIds in range for the shrunk table so the Ref is the
    // only failure.
    for function in &mut doc.program.functions {
        function.return_ty = TypeId(0);
        for param in &mut function.params {
            param.ty = TypeId(0);
        }
        rewrite_block_types(&mut function.body, TypeId(0));
    }
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::InvalidGraph { .. })
    ));
}

fn rewrite_block_types(block: &mut AirBlock, ty: TypeId) {
    for binding in &mut block.bindings {
        binding.ty = ty;
        rewrite_expr_types(&mut binding.expr, ty);
    }
}

fn rewrite_expr_types(expr: &mut AirExpr, ty: TypeId) {
    match expr {
        AirExpr::Block(inner) => rewrite_block_types(inner, ty),
        AirExpr::If {
            then_block,
            else_block,
            ..
        } => {
            rewrite_block_types(then_block, ty);
            if let Some(else_block) = else_block.as_mut() {
                rewrite_block_types(else_block, ty);
            }
        }
        AirExpr::Match { arms, .. } => {
            for arm in arms {
                rewrite_block_types(&mut arm.body, ty);
            }
        }
        AirExpr::ScaledContraction { contract, .. } => {
            contract.peer = ty;
            contract.element = ty;
            contract.operand.weights = ty;
            contract.operand.scales = ty;
            if let Some(biases) = contract.operand.biases.as_mut() {
                *biases = ty;
            }
        }
        _ => {}
    }
}

#[test]
fn sexp_document_accepts_reordered_sections() {
    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    let encoded = encode_document(&doc, &interner).unwrap();

    let Sexp::List(mut fields) = encoded else {
        panic!("document must be a list");
    };
    // fields: air, schema, types, origins, functions, companions — reshuffle bodies.
    let companions_sec = fields.remove(5);
    let functions_sec = fields.remove(4);
    let origins_sec = fields.remove(3);
    let types_sec = fields.remove(2);
    fields.push(companions_sec);
    fields.push(functions_sec);
    fields.push(types_sec);
    fields.push(origins_sec);
    let reordered = Sexp::List(fields).to_string_pretty();
    let decoded = decode_document_validated(&reordered, &mut interner).unwrap();
    assert_eq!(decoded.program, doc.program);
}

#[test]
fn sexp_document_audit_live_expr_variants_and_fixture_coverage() {
    // Inventory is exhaustive against AirExpr — adding a variant forces an update
    // of air_expr_variant_name / air_expr_variant_inventory.
    assert_eq!(air_expr_variant_inventory().len(), 20);
    let sample = AirExpr::Unit;
    assert_eq!(air_expr_variant_name(&sample), "Unit");

    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    let seen = collect_expr_variant_names(&doc.program);

    for required in [
        "Copy",
        "Literal",
        "Unit",
        "Binary",
        "Block",
        "If",
        "Match",
        "Call",
        "TensorOp",
        "Materialize",
        "ShapeSize",
        "Array",
        "Tuple",
        "ScaledContraction",
    ] {
        assert!(
            seen.contains(required),
            "fixture missing AirExpr::{required}; seen={seen:?}"
        );
    }

    // Origin role + companion field audit (Done-when: all roles and companion fields).
    let origin_text = encode_origins(&doc.origins)
        .unwrap()
        .iter()
        .map(Sexp::to_string_compact)
        .collect::<String>();
    assert!(origin_text.contains("primal"));
    assert!(origin_text.contains("unroll"));
    assert!(origin_text.contains("lifted"));
    assert!(origin_text.contains("vjp"));

    let companion = encode_document(&doc, &interner)
        .unwrap()
        .to_string_compact();
    for field in ["primal", "backward", "wrt", "explicit_wrt", "device"] {
        assert!(
            companion.contains(field),
            "companion field {field} missing from document"
        );
    }

    // Leaf/tensor/literal codecs remain owned by their section tests; the
    // inventory above ratchets that document integrate keeps naming every
    // live AirExpr variant.
    let _ = decode_origins(&encode_origins(&doc.origins).unwrap()).unwrap();
}

#[test]
fn sexp_document_encode_empty_companions_still_emits_section() {
    let mut interner = Interner::new();
    let mut doc = post_transform_fixture(&mut interner);
    doc.companions.clear();
    let text = encode_document(&doc, &interner).unwrap().to_string_pretty();
    assert!(text.contains("(companions)"));
    let decoded = decode_document_validated(&text, &mut interner).unwrap();
    assert!(decoded.companions.is_empty());
}

fn empty_program() -> AirDocument {
    AirDocument {
        types: Vec::new(),
        origins: Vec::new(),
        program: AirProgram::new(),
        companions: Vec::new(),
    }
}

fn assert_exact_aggregate(err: &DocumentCodecError, detail: &str) {
    match err {
        DocumentCodecError::Types(TypeCodecError::UnsupportedType { detail: got }) => {
            assert_eq!(got, detail);
        }
        other => panic!("expected type diagnostic, got {other:?}"),
    }
}

#[test]
fn sexp_document_rejects_exact_aggregate_members() {
    let mut interner = Interner::new();
    let tuple =
        "(air (schema 1) (types (t0 (exact)) (t1 (tuple t0))) (origins) (functions) (companions))";
    let tensor = "(air (schema 1) (types (t0 (exact)) (t1 (tensor t0 (2)))) (origins) (functions) (companions))";
    assert_exact_aggregate(
        &decode_document_validated(tuple, &mut interner).unwrap_err(),
        "tuple member cannot reference (exact)",
    );
    assert_exact_aggregate(
        &decode_document_validated(tensor, &mut interner).unwrap_err(),
        "tensor element cannot reference (exact)",
    );

    let mut in_memory = empty_program();
    in_memory.types = vec![AirType::Exact, AirType::Tuple(vec![0])];
    assert_exact_aggregate(
        &validate_document(&in_memory).unwrap_err(),
        "tuple member cannot reference (exact)",
    );
    in_memory.types = vec![
        AirType::Exact,
        AirType::Tensor {
            element: crate::sexp::TypeElement::Ref(0),
            dims: vec![2],
        },
    ];
    assert_exact_aggregate(
        &validate_document(&in_memory).unwrap_err(),
        "tensor element cannot reference (exact)",
    );

    // Standalone exact, a prior live member, and the unit tuple stay legal.
    let f32_tuple =
        "(air (schema 1) (types (t0 (f32)) (t1 (tuple t0))) (origins) (functions) (companions))";
    let decoded = decode_document_validated(f32_tuple, &mut interner).unwrap();
    assert_eq!(
        decoded.types,
        vec![
            AirType::Width(radix_types::NumericWidth::F32),
            AirType::Tuple(vec![0]),
        ]
    );

    let mut exact_only = empty_program();
    exact_only.types = vec![AirType::Exact];
    validate_document(&exact_only).unwrap();

    let mut unit = empty_program();
    unit.types = vec![AirType::Tuple(vec![])];
    let text = encode_document(&unit, &interner)
        .unwrap()
        .to_string_pretty();
    let round = decode_document_validated(&text, &mut interner).unwrap();
    assert_eq!(round.types, unit.types);
    let again = encode_document(&round, &interner)
        .unwrap()
        .to_string_pretty();
    assert_eq!(again, text);
}

/// Append a dense origin row cloned from a primal cite, then point only that
/// cite at the clone. The original row stays so a `(def, span, role)` lookup
/// would still find a valid owner.
fn redirect_primal_cite(doc: &mut Sexp, head: &str, span: (u32, u32), wrong_def: bool) {
    let handle = cited_origin(doc, head, span);
    let origins = section_list_mut(doc, "origins");
    let mut row = origins
        .iter()
        .find(|row| origin_handle(row) == Some(handle))
        .cloned()
        .unwrap_or_else(|| panic!("missing origin o{handle}"));
    let new_handle = u32::try_from(origins.len() - 1).expect("origin handle");
    mutate_origin_row(&mut row, new_handle, wrong_def);
    origins.push(row);
    assert!(retarget_cite(doc, head, span, new_handle));
}

fn cited_origin(sexp: &Sexp, head: &str, span: (u32, u32)) -> u32 {
    fn walk(sexp: &Sexp, head: &str, span: (u32, u32)) -> Option<u32> {
        let Sexp::List(parts) = sexp else {
            return None;
        };
        if symbol_is(parts.first(), head) && field_span(parts) == Some(span) {
            return field_origin(parts);
        }
        parts.iter().find_map(|child| walk(child, head, span))
    }
    walk(sexp, head, span).unwrap_or_else(|| panic!("missing {head} at {span:?}"))
}

fn retarget_cite(sexp: &mut Sexp, head: &str, span: (u32, u32), handle: u32) -> bool {
    let Sexp::List(parts) = sexp else {
        return false;
    };
    if symbol_is(parts.first(), head) && field_span(parts) == Some(span) {
        let origin = parts
            .iter_mut()
            .find(|part| headed(part, "origin"))
            .expect("origin field");
        let Sexp::List(fields) = origin else {
            panic!("origin field");
        };
        fields[1] = Sexp::Symbol(format!("o{handle}"));
        return true;
    }
    parts
        .iter_mut()
        .any(|child| retarget_cite(child, head, span, handle))
}

fn mutate_origin_row(row: &mut Sexp, handle: u32, wrong_def: bool) {
    let Sexp::List(parts) = row else {
        panic!("origin row");
    };
    parts[0] = Sexp::Symbol(format!("o{handle}"));
    if wrong_def {
        let def = parts
            .iter_mut()
            .find(|part| headed(part, "def"))
            .expect("def");
        let Sexp::List(fields) = def else {
            panic!("def");
        };
        fields[1] = Sexp::Uint(999);
    } else {
        let span = parts
            .iter_mut()
            .find(|part| headed(part, "span"))
            .expect("span");
        let Sexp::List(fields) = span else {
            panic!("span");
        };
        let Sexp::Uint(end) = fields[2] else {
            panic!("span end");
        };
        fields[2] = Sexp::Uint(end + 1);
    }
}

fn section_list_mut<'a>(doc: &'a mut Sexp, name: &str) -> &'a mut Vec<Sexp> {
    let Sexp::List(top) = doc else {
        panic!("document");
    };
    for item in top.iter_mut() {
        let Sexp::List(parts) = item else {
            continue;
        };
        if symbol_is(parts.first(), name) {
            return parts;
        }
    }
    panic!("missing section {name}");
}

fn field_span(parts: &[Sexp]) -> Option<(u32, u32)> {
    let field = parts.iter().find(|part| headed(part, "span"))?;
    let Sexp::List(fields) = field else {
        return None;
    };
    match fields.as_slice() {
        [_, Sexp::Uint(start), Sexp::Uint(end)] => {
            Some((u32::try_from(*start).ok()?, u32::try_from(*end).ok()?))
        }
        _ => None,
    }
}

fn field_origin(parts: &[Sexp]) -> Option<u32> {
    let field = parts.iter().find(|part| headed(part, "origin"))?;
    let Sexp::List(fields) = field else {
        return None;
    };
    let Sexp::Symbol(name) = fields.get(1)? else {
        return None;
    };
    name.strip_prefix('o')?.parse().ok()
}

fn origin_handle(row: &Sexp) -> Option<u32> {
    let Sexp::List(parts) = row else {
        return None;
    };
    let Sexp::Symbol(name) = parts.first()? else {
        return None;
    };
    name.strip_prefix('o')?.parse().ok()
}

fn headed(sexp: &Sexp, head: &str) -> bool {
    let Sexp::List(parts) = sexp else {
        return false;
    };
    symbol_is(parts.first(), head)
}

fn symbol_is(sexp: Option<&Sexp>, name: &str) -> bool {
    matches!(sexp, Some(Sexp::Symbol(text)) if text == name)
}

#[test]
fn sexp_document_rejects_redirected_origin() {
    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    let encoded = encode_document(&doc, &interner).expect("encode");

    let mut wrong_def = encoded.clone();
    redirect_primal_cite(&mut wrong_def, "fn", (1, 250), true);
    let err = decode_document_validated(&wrong_def.to_string_pretty(), &mut interner)
        .expect_err("wrong-def primal function origin");
    assert!(err.to_string().contains("does not own"), "{err}");

    let mut wrong_span = encoded.clone();
    // Nested primal bind inside the then-block of the fixture if.
    redirect_primal_cite(&mut wrong_span, "bind", (80, 90), false);
    let err = decode_document_validated(&wrong_span.to_string_pretty(), &mut interner)
        .expect_err("wrong-span primal binding origin");
    assert!(err.to_string().contains("does not own"), "{err}");

    let (first, second, decoded) = round_trip_document(&doc, &mut interner).expect("round trip");
    assert_eq!(first, second);
    let roles: Vec<_> = decoded.origins.iter().map(|entry| entry.role).collect();
    assert!(roles.iter().any(|role| role.is_primal()));
    assert!(roles.iter().any(|role| role.is_unroll()));
    assert!(roles.iter().any(|role| role.is_lifted()));
    assert!(roles.iter().any(|role| role.is_vjp()));
    assert_eq!(decoded.program, doc.program);
}

#[test]
fn sexp_companions_validate_wrt_order() {
    // Params are declared v0, v5, v1. Numeric id order is not declaration order.
    let mut interner = Interner::new();

    // Inferred subsequence that decreases numerically (v5 then v1) is valid.
    let inferred = wrt_order_document(
        &mut interner,
        vec![AirValueId(5), AirValueId(1)],
        false,
        true,
    );
    let inferred_text = encode_document(&inferred, &interner)
        .unwrap()
        .to_string_pretty();
    let decoded = decode_document_validated(&inferred_text, &mut interner).unwrap();
    assert_eq!(decoded.companions, inferred.companions);
    assert_eq!(decoded.companions[0].primal, AirFunctionId(0));
    assert_eq!(decoded.companions[0].backward, AirFunctionId(1));
    assert!(decoded.companions[0].device);

    // v1 then v5 rises numerically but falls in declaration position.
    let permuted = inferred_text.replace("(wrt v5 v1)", "(wrt v1 v5)");
    assert!(
        decode_document_validated(&permuted, &mut interner).is_err(),
        "permuted inferred wrt must fail validated decode"
    );
    let duplicated = inferred_text.replace("(wrt v5 v1)", "(wrt v0 v0)");
    assert!(
        decode_document_validated(&duplicated, &mut interner).is_err(),
        "duplicate inferred wrt must fail validated decode"
    );

    let empty = wrt_order_document(&mut interner, vec![], false, false);
    let empty_decoded = decode_document_validated(
        &encode_document(&empty, &interner)
            .unwrap()
            .to_string_pretty(),
        &mut interner,
    )
    .unwrap();
    assert!(empty_decoded.companions[0].wrt.is_empty());
    assert!(!empty_decoded.companions[0].explicit_wrt);
    assert!(!empty_decoded.companions[0].device);
    assert_eq!(empty_decoded.companions[0].primal, AirFunctionId(0));
    assert_eq!(empty_decoded.companions[0].backward, AirFunctionId(1));

    // Explicit v1, v0 keeps written order through validated decode.
    let explicit = wrt_order_document(
        &mut interner,
        vec![AirValueId(1), AirValueId(0)],
        true,
        false,
    );
    let explicit_text = encode_document(&explicit, &interner)
        .unwrap()
        .to_string_pretty();
    assert!(explicit_text.contains("(wrt v1 v0)"));
    let explicit_decoded = decode_document_validated(&explicit_text, &mut interner).unwrap();
    assert_eq!(explicit_decoded.companions, explicit.companions);

    let explicit_dup = explicit_text.replace("(wrt v1 v0)", "(wrt v0 v0)");
    assert!(
        decode_document_validated(&explicit_dup, &mut interner).is_err(),
        "duplicate explicit wrt must fail validated decode"
    );
}

fn wrt_order_document(
    interner: &mut Interner,
    wrt: Vec<AirValueId>,
    explicit_wrt: bool,
    device: bool,
) -> AirDocument {
    let name = interner.intern("primal");
    let back = interner.intern("backward");
    let mut param = |value: u32, source: u32| AirParam {
        value: AirValueId(value),
        source: DefId(source),
        name: Some(interner.intern("p")),
        ty: TypeId(0),
        mode: HirParamMode::Owned,
        span: span(1, 2),
    };
    let function = |id, source: u32, name, params| AirFunction {
        id: AirFunctionId(id),
        source: DefId(source),
        name,
        params,
        body: AirBlock::new(vec![], None, span(1, 4)),
        return_ty: TypeId(0),
        span: span(1, 4),
        device: false,
        role: AirOriginRole::Primal,
    };
    let program = AirProgram {
        functions: vec![
            function(0, 10, name, vec![param(0, 11), param(5, 12), param(1, 13)]),
            function(1, 20, back, vec![]),
        ],
    };
    document_from_program(
        program,
        vec![AirType::Width(radix_types::NumericWidth::F64)],
        vec![AirCompanionLink {
            primal: AirFunctionId(0),
            backward: AirFunctionId(1),
            wrt,
            explicit_wrt,
            device,
        }],
    )
    .expect("document")
}

#[test]
fn sexp_document_assemble_order_matches_canonical_sections() {
    let empty: &[Sexp] = &[];
    let doc = assemble_document([empty, empty, empty, empty]).to_string_compact();
    let types_at = doc.find("(types)").unwrap();
    let origins_at = doc.find("(origins)").unwrap();
    let functions_at = doc.find("(functions)").unwrap();
    let companions_at = doc.find("(companions)").unwrap();
    assert!(types_at < origins_at && origins_at < functions_at && functions_at < companions_at);
}

#[test]
fn sexp_document_rejects_non_dense_function_ids() {
    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    validate_document(&doc).expect("dense fixture");
    for ids in [[0, 1, 1], [0, 1, 3], [0, 2, 1]] {
        let mut invalid = doc.clone();
        for (function, id) in invalid.program.functions.iter_mut().zip(ids) {
            function.id = AirFunctionId(id);
        }
        assert!(
            matches!(
                validate_document(&invalid),
                Err(DocumentCodecError::InvalidGraph { .. })
            ),
            "{ids:?}"
        );
    }
    let mut permuted = doc;
    permuted.program.functions.swap(1, 2);
    assert!(matches!(
        validate_document(&permuted),
        Err(DocumentCodecError::InvalidGraph { .. })
    ));
}

#[test]
fn sexp_document_materialize_types() {
    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    validate_document(&doc).expect("genuine exact operand");
    let mut bad = doc.clone();
    let bindings = &mut bad.program.functions[0].body.bindings;
    let materialize = bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(10))
        .unwrap();
    if let AirExpr::Materialize { value, .. } = &mut materialize.expr {
        *value = AirValueId(2);
    }
    assert!(validate_document(&bad).is_err(), "machine operand");
    let mut bad = doc.clone();
    bad.types
        .push(AirType::Width(radix_types::NumericWidth::F32));
    bad.program.functions[0]
        .body
        .bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(10))
        .unwrap()
        .ty = TypeId(4);
    assert!(validate_document(&bad).is_err(), "wrong result width");
    let mut bad = doc.clone();
    bad.program.functions[0]
        .body
        .bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(13))
        .unwrap()
        .ty = TypeId(0);
    assert!(
        validate_document(&bad).is_err(),
        "machine-typed widthless literal"
    );
    let mut bad = doc.clone();
    bad.program.functions[0]
        .body
        .bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(2))
        .unwrap()
        .ty = TypeId(2);
    assert!(
        validate_document(&bad).is_err(),
        "exact-typed machine literal"
    );
}

#[test]
fn sexp_document_materialize_types_nested() {
    let mut interner = Interner::new();
    let mut doc = post_transform_fixture(&mut interner);
    let bindings = &mut doc.program.functions[0].body.bindings;
    let exact = bindings.remove(
        bindings
            .iter()
            .position(|b| b.value == AirValueId(13))
            .unwrap(),
    );
    let mat = bindings.remove(
        bindings
            .iter()
            .position(|b| b.value == AirValueId(10))
            .unwrap(),
    );
    let AirExpr::If { then_block, .. } = &mut bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(4))
        .unwrap()
        .expr
    else {
        unreachable!()
    };
    let AirExpr::Block(inner) = &mut then_block.bindings[0].expr else {
        unreachable!()
    };
    inner.bindings.extend([exact, mat]);
    let mut doc = document_from_program(doc.program, doc.types, doc.companions).unwrap();
    validate_document(&doc).expect("nested exact operand");
    let AirExpr::If { then_block, .. } = &mut doc.program.functions[0]
        .body
        .bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(4))
        .unwrap()
        .expr
    else {
        unreachable!()
    };
    let AirExpr::Block(inner) = &mut then_block.bindings[0].expr else {
        unreachable!()
    };
    let mat = inner
        .bindings
        .iter_mut()
        .find(|b| b.value == AirValueId(10))
        .unwrap();
    let AirExpr::Materialize { value, .. } = &mut mat.expr else {
        unreachable!()
    };
    *value = AirValueId(2); // Visible from the outer block, but machine-typed.
    assert!(validate_document(&doc).is_err(), "nested machine operand");
}

fn sexp_document_rejects_cross_primal_vjp() {
    let mut interner = Interner::new();
    let mut doc = post_transform_fixture(&mut interner);
    // f0 → f1 stays. f1's result VJP names f2, which also defines v3.
    doc.program.functions[1].body.bindings[0].role = AirOriginRole::Vjp {
        primal_fn: AirFunctionId(2),
        primal_bind: AirValueId(3),
    };
    doc.origins = collect_origins(&doc.program).expect("origins");
    assert!(matches!(
        validate_document(&doc),
        Err(DocumentCodecError::Origins(_))
    ));
    let text = encode_document(&doc, &interner)
        .expect("encode")
        .to_string_pretty();
    assert!(matches!(
        decode_document_validated(&text, &mut interner),
        Err(DocumentCodecError::Origins(_))
    ));

    let mut consistent = shared_id_companions(&mut interner);
    validate_document(&consistent).expect("matching result vjps");
    // Swap backward handles. Parameter and binding ids still resolve.
    consistent.companions[0].backward = AirFunctionId(3);
    consistent.companions[1].backward = AirFunctionId(2);
    assert!(matches!(
        validate_document(&consistent),
        Err(DocumentCodecError::Origins(_))
    ));
    let swapped = encode_document(&consistent, &interner)
        .expect("encode swap")
        .to_string_pretty();
    assert!(matches!(
        decode_document_validated(&swapped, &mut interner),
        Err(DocumentCodecError::Origins(_))
    ));

    let mixed = shared_id_companions(&mut interner);
    let (first, second, decoded) =
        round_trip_document(&mixed, &mut interner).expect("consistent round trip");
    assert_eq!(first, second);
    assert_eq!(decoded.companions, mixed.companions);
    for link in &decoded.companions {
        assert_eq!(link.wrt, vec![AirValueId(0)]);
    }
    assert!(decoded.companions[0].explicit_wrt && !decoded.companions[0].device);
    assert!(!decoded.companions[1].explicit_wrt && decoded.companions[1].device);
    assert!(decoded.companions[2].explicit_wrt && !decoded.companions[2].device);
    let intermediate = &decoded.program.functions[2].body.bindings[0];
    assert_eq!(
        intermediate.role,
        AirOriginRole::Vjp {
            primal_fn: AirFunctionId(1),
            primal_bind: AirValueId(1),
        }
    );
    assert!(
        decoded.program.functions[5].body.bindings[0]
            .role
            .is_primal()
    );
}

/// Two primals share parameter and binding ids. Each backward result VJP names
/// its owner. The first backward also carries an intermediate VJP for the
/// other primal. A third pair has a result with no VJP role.
fn shared_id_companions(interner: &mut Interner) -> AirDocument {
    let types = vec![AirType::Exact];
    let x = interner.intern("x");
    let primal_a = owned_fn(
        interner,
        0,
        10,
        0,
        vec![param(x, 1)],
        vec![binding(AirValueId(1), 2, AirOriginRole::Primal)],
        Some(AirValueId(1)),
    );
    let primal_b = owned_fn(
        interner,
        1,
        20,
        100,
        vec![param(x, 101)],
        vec![binding(AirValueId(1), 102, AirOriginRole::Primal)],
        Some(AirValueId(1)),
    );
    let primal_c = owned_fn(
        interner,
        4,
        50,
        400,
        vec![param(x, 401)],
        vec![binding(AirValueId(1), 402, AirOriginRole::Primal)],
        Some(AirValueId(1)),
    );
    let backward_a = owned_fn(
        interner,
        2,
        30,
        200,
        vec![param(x, 201)],
        vec![
            binding(
                AirValueId(2),
                210,
                AirOriginRole::Vjp {
                    primal_fn: AirFunctionId(1),
                    primal_bind: AirValueId(1),
                },
            ),
            binding(
                AirValueId(3),
                220,
                AirOriginRole::Vjp {
                    primal_fn: AirFunctionId(0),
                    primal_bind: AirValueId(1),
                },
            ),
        ],
        Some(AirValueId(3)),
    );
    let backward_b = owned_fn(
        interner,
        3,
        40,
        300,
        vec![param(x, 301)],
        vec![binding(
            AirValueId(3),
            310,
            AirOriginRole::Vjp {
                primal_fn: AirFunctionId(1),
                primal_bind: AirValueId(1),
            },
        )],
        Some(AirValueId(3)),
    );
    let plain_backward = owned_fn(
        interner,
        5,
        60,
        500,
        vec![param(x, 501)],
        vec![binding(AirValueId(1), 510, AirOriginRole::Primal)],
        Some(AirValueId(1)),
    );
    let program = AirProgram {
        functions: vec![
            primal_a,
            primal_b,
            backward_a,
            backward_b,
            primal_c,
            plain_backward,
        ],
    };
    let companions = vec![
        AirCompanionLink {
            primal: AirFunctionId(0),
            backward: AirFunctionId(2),
            wrt: vec![AirValueId(0)],
            explicit_wrt: true,
            device: false,
        },
        AirCompanionLink {
            primal: AirFunctionId(1),
            backward: AirFunctionId(3),
            wrt: vec![AirValueId(0)],
            explicit_wrt: false,
            device: true,
        },
        AirCompanionLink {
            primal: AirFunctionId(4),
            backward: AirFunctionId(5),
            wrt: vec![AirValueId(0)],
            explicit_wrt: true,
            device: false,
        },
    ];
    document_from_program(program, types, companions).expect("mixed graph")
}

fn owned_fn(
    interner: &mut Interner,
    id: u32,
    source: u32,
    span_at: u32,
    params: Vec<AirParam>,
    bindings: Vec<AirBinding>,
    result: Option<AirValueId>,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(id),
        source: DefId(source),
        name: interner.intern(&format!("f{id}")),
        params,
        body: AirBlock::new(bindings, result, span(span_at, span_at + 40)),
        return_ty: TypeId(0),
        span: span(span_at, span_at + 50),
        device: false,
        role: AirOriginRole::Primal,
    }
}

fn param(name: radix_lexer::Symbol, start: u32) -> AirParam {
    AirParam {
        value: AirValueId(0),
        source: DefId(start),
        name: Some(name),
        ty: TypeId(0),
        mode: HirParamMode::Owned,
        span: span(start, start + 1),
    }
}

fn literal_binding(value: AirValueId, start: u32) -> AirBinding {
    AirBinding {
        value,
        expr: AirExpr::Literal(AirLiteral::Int(1)),
        ty: TypeId(0),
        span: span(start, start + 1),
        role: AirOriginRole::Primal,
    }
}

fn binding(value: AirValueId, start: u32, role: AirOriginRole) -> AirBinding {
    AirBinding {
        value,
        expr: AirExpr::Copy(AirValueId(0)),
        ty: TypeId(0),
        span: span(start, start + 1),
        role,
    }
}

/// Nested scan whose combine is a later lifted binary function. The document
/// also carries a unary function and two functions that share one source, so
/// a combine-only edit can hit each rejection without touching other atoms.
fn nested_scan_document(interner: &mut Interner) -> AirDocument {
    let x = interner.intern("x");
    let init = interner.intern("init");
    let acc = interner.intern("acc");
    let elem = interner.intern("elem");
    let scan = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: interner.intern("scan_host"),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(11),
                name: Some(x),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(10, 11),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(12),
                name: Some(init),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(12, 13),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Block(Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(3),
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Scan {
                                combine: DefId(200),
                            },
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: TypeId(0),
                        span: span(30, 40),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(3)),
                    span(20, 45),
                ))),
                ty: TypeId(0),
                span: span(16, 48),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            span(14, 50),
        ),
        return_ty: TypeId(0),
        span: span(1, 60),
        device: false,
        role: AirOriginRole::Primal,
    };
    let unary = owned_fn(
        interner,
        1,
        100,
        100,
        vec![param(x, 101)],
        vec![binding(AirValueId(1), 110, AirOriginRole::Primal)],
        Some(AirValueId(1)),
    );
    let mut ambiguous_a = owned_fn(
        interner,
        2,
        300,
        200,
        vec![
            param(acc, 201),
            AirParam {
                value: AirValueId(1),
                source: DefId(202),
                name: Some(elem),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(203, 204),
            },
        ],
        vec![binding(AirValueId(2), 210, AirOriginRole::Primal)],
        Some(AirValueId(2)),
    );
    ambiguous_a.body.bindings[0].expr = AirExpr::Copy(AirValueId(0));
    let mut ambiguous_b = owned_fn(
        interner,
        3,
        300,
        300,
        vec![
            param(acc, 301),
            AirParam {
                value: AirValueId(1),
                source: DefId(302),
                name: Some(elem),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(303, 304),
            },
        ],
        vec![binding(AirValueId(2), 310, AirOriginRole::Primal)],
        Some(AirValueId(2)),
    );
    ambiguous_b.body.bindings[0].expr = AirExpr::Copy(AirValueId(1));
    let mut combine = owned_fn(
        interner,
        4,
        200,
        400,
        vec![
            param(acc, 401),
            AirParam {
                value: AirValueId(1),
                source: DefId(402),
                name: Some(elem),
                ty: TypeId(0),
                mode: HirParamMode::Owned,
                span: span(403, 404),
            },
        ],
        vec![binding(AirValueId(2), 410, AirOriginRole::Primal)],
        Some(AirValueId(2)),
    );
    combine.role = AirOriginRole::Lifted {
        closure_span_start: 400,
    };
    combine.body.bindings[0].expr = AirExpr::Binary {
        op: crate::nodes::AirBinOp::Add,
        lhs: AirValueId(0),
        rhs: AirValueId(1),
    };
    document_from_program(
        AirProgram {
            functions: vec![scan, unary, ambiguous_a, ambiguous_b, combine],
        },
        vec![AirType::Width(radix_types::NumericWidth::F64)],
        Vec::new(),
    )
    .expect("nested scan document")
}

fn scan_combine_ids(program: &AirProgram) -> Vec<DefId> {
    fn walk(block: &AirBlock, out: &mut Vec<DefId>) {
        for binding in &block.bindings {
            walk_expr(&binding.expr, out);
        }
    }
    fn walk_expr(expr: &AirExpr, out: &mut Vec<DefId>) {
        match expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Scan { combine },
                ..
            } => out.push(*combine),
            AirExpr::Block(inner) => walk(inner, out),
            AirExpr::If {
                then_block,
                else_block,
                ..
            } => {
                walk(then_block, out);
                if let Some(else_block) = else_block.as_deref() {
                    walk(else_block, out);
                }
            }
            AirExpr::Match { arms, .. } => {
                for arm in arms {
                    walk(&arm.body, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for function in &program.functions {
        walk(&function.body, &mut out);
    }
    out
}

#[test]
fn sexp_document_scan_combine_resolution() {
    let mut interner = Interner::new();
    let doc = nested_scan_document(&mut interner);
    assert!(doc.companions.is_empty());
    let text = encode_document(&doc, &interner)
        .expect("encode")
        .to_string_pretty();
    let marker = "(combine (def 200))";
    assert_eq!(text.matches(marker).count(), 1);
    let decoded = decode_document_validated(&text, &mut interner).expect("forward binary combine");
    assert_eq!(scan_combine_ids(&decoded.program), vec![DefId(200)]);
    let again = encode_document(&decoded, &interner)
        .expect("re-encode")
        .to_string_pretty();
    let round = decode_document_validated(&again, &mut interner).expect("round trip");
    assert_eq!(scan_combine_ids(&round.program), vec![DefId(200)]);

    let reject = |replacement: &str, needle: &str| {
        let edited = text.replace(marker, replacement);
        assert_ne!(edited, text);
        let err = decode_document_validated(&edited, &mut Interner::new()).expect_err(replacement);
        let rendered = err.to_string();
        assert!(rendered.contains(needle), "{replacement} => {rendered}");
    };
    reject("(combine (def 999))", "scan combine (def 999)");
    reject("(combine (def 0))", "scan combine (def 0)");
    reject("(combine (def 300))", "ambiguous scan combine (def 300)");
    reject(
        "(combine (def 100))",
        "scan combine (def 100) must name a two-parameter function",
    );
}

#[test]
fn sexp_document_enforces_fixed_tensor_operand_counts() {
    let mut interner = Interner::new();
    let wire_doc = |tensor_expr: &str| {
        format!(
            r#"(air
  (schema 1)
  (types
    (t0 (f64)))
  (origins
    (o0 (def 10) (span 1 50) (role primal))
    (o1 (def 10) (span 20 30) (role primal))
    (o2 (def 200) (span 60 90) (role primal))
    (o3 (def 200) (span 70 80) (role primal)))
  (functions
    (fn f0
      (name "f")
      (source (def 10))
      (origin o0)
      (span 1 50)
      (device false)
      (params
        (param v0 (source (def 11)) (name "a") (ty t0) (mode owned) (span 2 3))
        (param v1 (source (def 12)) (name "b") (ty t0) (mode owned) (span 4 5))
        (param v2 (source (def 13)) (name "c") (ty t0) (mode owned) (span 6 7))
        (param v3 (source (def 14)) (name "d") (ty t0) (mode owned) (span 8 9)))
      (ret t0)
      (body
        (block
          (span 15 45)
          (bind v4 (ty t0) (origin o1) (span 20 30) {tensor_expr})
          (result v4))))
    (fn f1
      (name "combine")
      (source (def 200))
      (origin o2)
      (span 60 90)
      (device false)
      (params
        (param v0 (source (def 201)) (name "acc") (ty t0) (mode owned) (span 61 62))
        (param v1 (source (def 202)) (name "elem") (ty t0) (mode owned) (span 63 64)))
      (ret t0)
      (body
        (block
          (span 65 85)
          (bind v2 (ty t0) (origin o3) (span 70 80) (binary add v0 v1))
          (result v2)))))
  (companions))"#
        )
    };

    // Valid hand-written forms (fixed and variable) survive validated decode.
    for expr in [
        "(tensor max v0)",
        "(tensor min v0)",
        "(tensor add v0 v1)",
        "(tensor select v0 v1 v2)",
        "(tensor scan v0 v1 (combine (def 200)))",
        "(tensor reshape v0)",
        "(tensor reshape v0 v1)",
        "(tensor concat v0 v1 (axis 0))",
        "(tensor concat v0 v1 v2 (axis 0))",
    ] {
        let text = wire_doc(expr);
        decode_document_validated(&text, &mut interner).expect(expr);
    }

    // Hand-written short and long forms fail closed even when all handles are visible.
    for expr in [
        "(tensor max)",
        "(tensor max v0 v1)",
        "(tensor min)",
        "(tensor min v0 v1)",
        "(tensor add)",
        "(tensor add v0)",
        "(tensor add v0 v1 v2)",
        "(tensor select v0 v1)",
        "(tensor select v0 v1 v2 v3)",
        "(tensor scan v0 (combine (def 200)))",
        "(tensor scan v0 v1 v2 (combine (def 200)))",
    ] {
        let text = wire_doc(expr);
        let decode_err = decode_document(&text, &mut interner)
            .expect_err(&format!("expected Malformed on decode_document for {expr}"));
        assert!(
            matches!(
                &decode_err,
                DocumentCodecError::Functions(FunctionCodecError::Expr(
                    ExprCodecError::Malformed { detail }
                )) if detail.contains("value args")
            ),
            "expected arity Malformed on decode_document for {expr}, got {decode_err:?}"
        );
        let validated_err = decode_document_validated(&text, &mut interner).expect_err(&format!(
            "expected Malformed on decode_document_validated for {expr}"
        ));
        assert!(
            matches!(
                &validated_err,
                DocumentCodecError::Functions(FunctionCodecError::Expr(
                    ExprCodecError::Malformed { detail }
                )) if detail.contains("value args")
            ),
            "expected arity Malformed on decode_document_validated for {expr}, got {validated_err:?}"
        );
    }

    // Direct in-memory validate_document and encode_document checks with all
    // referenced handles bound as parameters.
    let base = decode_document_validated(&wire_doc("(tensor max v0)"), &mut interner)
        .expect("baseline valid document");
    let with_tensor = |op: AirTensorOp, count: u32, nested: bool| {
        let mut doc = base.clone();
        let tensor = AirExpr::TensorOp {
            op,
            args: (0..count).map(AirValueId).collect(),
        };
        if nested {
            doc.program.functions[0].body.bindings[0].expr =
                AirExpr::Block(Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(5),
                        expr: tensor,
                        ty: TypeId(0),
                        span: span(20, 30),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(5)),
                    span(20, 30),
                )));
        } else {
            doc.program.functions[0].body.bindings[0].expr = tensor;
        }
        doc
    };

    for (op, count) in [
        (AirTensorOp::Max, 1),
        (AirTensorOp::Min, 1),
        (AirTensorOp::Add, 2),
        (AirTensorOp::Select, 3),
        (
            AirTensorOp::Scan {
                combine: DefId(200),
            },
            2,
        ),
        (AirTensorOp::Reshape, 1),
        (AirTensorOp::Reshape, 2),
        (AirTensorOp::Expand, 2),
        (AirTensorOp::Concat { axis: 0 }, 2),
        (AirTensorOp::Concat { axis: 0 }, 3),
        (AirTensorOp::CrossEntropyInteger, 2),
        (AirTensorOp::CrossEntropyInteger, 3),
    ] {
        let doc = with_tensor(op, count, false);
        validate_document(&doc).unwrap_or_else(|e| {
            panic!("expected validate_document to accept {op:?} with {count} args, got {e}")
        });
        encode_document(&doc, &interner).unwrap_or_else(|e| {
            panic!("expected encode_document to accept {op:?} with {count} args, got {e}")
        });
    }

    for (op, count) in [
        (AirTensorOp::Max, 0),
        (AirTensorOp::Max, 2),
        (AirTensorOp::Min, 0),
        (AirTensorOp::Min, 2),
        (AirTensorOp::Add, 0),
        (AirTensorOp::Add, 1),
        (AirTensorOp::Add, 3),
        (AirTensorOp::Select, 2),
        (AirTensorOp::Select, 4),
        (
            AirTensorOp::Scan {
                combine: DefId(200),
            },
            1,
        ),
        (
            AirTensorOp::Scan {
                combine: DefId(200),
            },
            3,
        ),
        (
            AirTensorOp::LayerNorm {
                axis: -1,
                epsilon_bits: 0,
                has_gamma: true,
                has_beta: false,
            },
            1,
        ),
        (
            AirTensorOp::LayerNorm {
                axis: -1,
                epsilon_bits: 0,
                has_gamma: true,
                has_beta: false,
            },
            3,
        ),
        (
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: Some(0),
            },
            1,
        ),
        (
            AirTensorOp::RmsNorm {
                axis: 0,
                epsilon_bits: None,
            },
            2,
        ),
    ] {
        for nested in [false, true] {
            let doc = with_tensor(op, count, nested);
            let val_err = validate_document(&doc).expect_err(&format!(
                "expected validate_document Malformed for {op:?} with {count} args (nested={nested})"
            ));
            assert!(
                matches!(
                    &val_err,
                    DocumentCodecError::Functions(FunctionCodecError::Expr(
                        ExprCodecError::Malformed { detail }
                    )) if detail.contains("value args")
                ),
                "expected validate_document arity Malformed for {op:?} with {count} args (nested={nested}), got {val_err:?}"
            );
            let enc_err = encode_document(&doc, &interner).expect_err(&format!(
                "expected encode_document Malformed for {op:?} with {count} args (nested={nested})"
            ));
            assert!(
                matches!(
                    &enc_err,
                    DocumentCodecError::Functions(FunctionCodecError::Expr(
                        ExprCodecError::Malformed { detail }
                    )) if detail.contains("value args")
                ),
                "expected encode_document arity Malformed for {op:?} with {count} args (nested={nested}), got {enc_err:?}"
            );
        }
    }
}

fn call_in_nested_block(
    interner: &mut Interner,
    helper_params: Vec<AirParam>,
    args: Vec<AirValueId>,
    extra_same_source: bool,
) -> AirDocument {
    let arg_name = interner.intern("arg");
    let caller = AirFunction {
        id: AirFunctionId(0),
        source: DefId(71),
        name: interner.intern("caller"),
        params: vec![param(arg_name, 80)],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Block(Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(2),
                        expr: AirExpr::Call {
                            callee: DefId(70),
                            args,
                        },
                        ty: TypeId(0),
                        span: span(30, 40),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(2)),
                    span(20, 45),
                ))),
                ty: TypeId(0),
                span: span(16, 48),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            span(14, 50),
        ),
        return_ty: TypeId(0),
        span: span(1, 60),
        device: false,
        role: AirOriginRole::Primal,
    };
    let helper_body = if helper_params.is_empty() {
        literal_binding(AirValueId(0), 110)
    } else {
        binding(AirValueId(1), 110, AirOriginRole::Primal)
    };
    let helper_result = if helper_params.is_empty() {
        AirValueId(0)
    } else {
        AirValueId(1)
    };
    let helper = owned_fn(
        interner,
        1,
        70,
        100,
        helper_params,
        vec![helper_body],
        Some(helper_result),
    );
    let mut functions = vec![caller, helper];
    if extra_same_source {
        functions.push(owned_fn(
            interner,
            2,
            70,
            200,
            vec![],
            vec![literal_binding(AirValueId(0), 210)],
            Some(AirValueId(0)),
        ));
    }
    document_from_program(
        AirProgram { functions },
        vec![AirType::Width(radix_types::NumericWidth::F64)],
        Vec::new(),
    )
    .expect("call document")
}

fn validated_call_text(doc: &AirDocument, interner: &Interner) -> String {
    encode_document(doc, interner)
        .expect("encode")
        .to_string_pretty()
}

#[test]
fn sexp_document_direct_call_argument_count() {
    let mut interner = Interner::new();
    let unary = vec![param(interner.intern("p"), 90)];
    let visible = AirValueId(0);
    let zero = call_in_nested_block(&mut interner, unary.clone(), vec![], false);
    let one = call_in_nested_block(&mut interner, unary.clone(), vec![visible], false);
    let two = call_in_nested_block(&mut interner, unary, vec![visible, visible], false);
    let zero_text = validated_call_text(&zero, &interner);
    let one_text = validated_call_text(&one, &interner);
    let two_text = validated_call_text(&two, &interner);
    assert!(zero_text.contains("(call (def 70))"));
    assert!(one_text.contains("(call (def 70) v0)"));
    assert!(two_text.contains("(call (def 70) v0 v0)"));

    let zero_err = decode_document_validated(&zero_text, &mut Interner::new())
        .expect_err("zero arguments to a unary helper");
    assert!(
        zero_err
            .to_string()
            .contains("has 0 arguments, function has 1 parameters"),
        "{zero_err}"
    );
    let decoded =
        decode_document_validated(&one_text, &mut Interner::new()).expect("one visible argument");
    match &decoded.program.functions[0].body.bindings[0].expr {
        AirExpr::Block(inner) => match &inner.bindings[0].expr {
            AirExpr::Call { callee, args } => {
                assert_eq!(*callee, DefId(70));
                assert_eq!(args, &[AirValueId(0)]);
            }
            other => panic!("nested expr {other:?}"),
        },
        other => panic!("outer expr {other:?}"),
    }
    assert_eq!(decoded.program.functions[1].params.len(), 1);
    let two_err = decode_document_validated(&two_text, &mut Interner::new())
        .expect_err("two arguments to a unary helper");
    assert!(
        two_err
            .to_string()
            .contains("has 2 arguments, function has 1 parameters"),
        "{two_err}"
    );

    let again = interner.intern("p");
    let other = interner.intern("q");
    let duplicate_one =
        call_in_nested_block(&mut interner, vec![param(again, 91)], vec![visible], true);
    let duplicate_zero = call_in_nested_block(&mut interner, vec![param(other, 92)], vec![], true);
    for (label, doc) in [("one arg", &duplicate_one), ("zero args", &duplicate_zero)] {
        let text = validated_call_text(doc, &interner);
        let err = decode_document_validated(&text, &mut Interner::new()).expect_err(label);
        assert!(
            err.to_string().contains("ambiguous call target (def 70)"),
            "{label}: {err}"
        );
    }

    let mut zero_param_interner = Interner::new();
    let zero_param = call_in_nested_block(&mut zero_param_interner, vec![], vec![], false);
    let zero_param_text = validated_call_text(&zero_param, &zero_param_interner);
    assert!(zero_param_text.contains("(call (def 70))"));
    decode_document_validated(&zero_param_text, &mut Interner::new()).expect("zero-parameter call");
}

fn match_arm(patterns: Vec<AirPattern>, result: AirValueId, start: u32) -> AirMatchArm {
    AirMatchArm {
        patterns,
        body: AirBlock::new(vec![], Some(result), span(start, start + 1)),
        span: span(start, start + 2),
    }
}

fn nested_match_document(interner: &mut Interner, arms: Vec<AirMatchArm>) -> AirDocument {
    let name = interner.intern("nested_match");
    let param = interner.intern("x");
    let other = interner.intern("y");
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(1),
            name,
            params: vec![
                AirParam {
                    value: AirValueId(0),
                    source: DefId(2),
                    name: Some(param),
                    ty: TypeId(0),
                    mode: HirParamMode::Owned,
                    span: span(1, 2),
                },
                AirParam {
                    value: AirValueId(1),
                    source: DefId(3),
                    name: Some(other),
                    ty: TypeId(0),
                    mode: HirParamMode::Owned,
                    span: span(3, 4),
                },
            ],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Block(Box::new(AirBlock::new(
                        vec![AirBinding {
                            value: AirValueId(3),
                            expr: AirExpr::Match {
                                scrutinees: vec![AirValueId(0)],
                                arms,
                            },
                            ty: TypeId(0),
                            span: span(10, 40),
                            role: AirOriginRole::Primal,
                        }],
                        Some(AirValueId(3)),
                        span(9, 41),
                    ))),
                    ty: TypeId(0),
                    span: span(8, 42),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(2)),
                span(5, 45),
            ),
            return_ty: TypeId(0),
            span: span(0, 50),
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    document_from_program(
        program,
        vec![AirType::Width(radix_types::NumericWidth::F64)],
        Vec::new(),
    )
    .expect("nested match document")
}

#[test]
fn sexp_document_rejects_match_arms_with_the_wrong_pattern_count() {
    let mut interner = Interner::new();
    let valid = nested_match_document(
        &mut interner,
        vec![match_arm(vec![AirPattern::Wildcard], AirValueId(0), 20)],
    );
    validate_document(&valid).expect("one pattern per scrutinee");
    let text = encode_document(&valid, &interner)
        .expect("encode")
        .to_string_pretty();
    let marker = "(patterns (wildcard))";
    assert_eq!(text.matches(marker).count(), 1, "{text}");

    let reject_text = |replacement: &str| {
        let edited = text.replace(marker, replacement);
        assert_ne!(edited, text);
        let err = decode_document_validated(&edited, &mut Interner::new()).expect_err(replacement);
        let rendered = err.to_string();
        assert!(
            rendered.contains("top-level patterns"),
            "{replacement} => {rendered}"
        );
    };
    reject_text("(patterns)");
    reject_text("(patterns (wildcard) (wildcard))");

    let reject_graph = |arms: Vec<AirMatchArm>| {
        let mut bad_interner = Interner::new();
        let doc = nested_match_document(&mut bad_interner, arms);
        let err = validate_document(&doc).expect_err("direct graph validation");
        let rendered = err.to_string();
        assert!(rendered.contains("top-level patterns"), "{rendered}");
    };
    reject_graph(vec![match_arm(vec![], AirValueId(0), 20)]);
    reject_graph(vec![match_arm(
        vec![AirPattern::Wildcard, AirPattern::Wildcard],
        AirValueId(0),
        20,
    )]);

    let mut pair_interner = Interner::new();
    let alias = pair_interner.intern("alias");
    let mut paired = nested_match_document(
        &mut pair_interner,
        vec![
            match_arm(
                vec![
                    AirPattern::Wildcard,
                    AirPattern::Literal(AirLiteral::Int(0)),
                ],
                AirValueId(0),
                20,
            ),
            match_arm(
                vec![
                    AirPattern::Literal(AirLiteral::Int(1)),
                    AirPattern::Alias(
                        DefId(9),
                        alias,
                        Box::new(AirPattern::Variant(DefId(10), vec![AirPattern::Wildcard])),
                    ),
                ],
                AirValueId(1),
                30,
            ),
        ],
    );
    // The helper builds a one-scrutinee match; widen it to two scrutinees.
    let AirExpr::Block(inner) = &mut paired.program.functions[0].body.bindings[0].expr else {
        panic!("outer block");
    };
    let AirExpr::Match { scrutinees, .. } = &mut inner.bindings[0].expr else {
        panic!("nested match");
    };
    scrutinees.push(AirValueId(1));
    let (first, second, decoded) =
        round_trip_document(&paired, &mut pair_interner).expect("two-scrutinee round trip");
    assert_eq!(first, second);
    let AirExpr::Block(decoded_inner) = &decoded.program.functions[0].body.bindings[0].expr else {
        panic!("decoded outer block");
    };
    let AirExpr::Match { scrutinees, arms } = &decoded_inner.bindings[0].expr else {
        panic!("decoded match");
    };
    assert_eq!(scrutinees, &vec![AirValueId(0), AirValueId(1)]);
    assert_eq!(arms.len(), 2);
    assert_eq!(arms[0].patterns.len(), 2);
    assert_eq!(arms[1].patterns.len(), 2);
    assert!(matches!(
        &arms[1].patterns[1],
        AirPattern::Alias(_, _, inner) if matches!(inner.as_ref(), AirPattern::Variant(_, fields) if fields == &[AirPattern::Wildcard])
    ));
}

#[test]
fn numeric_scopes_restore_and_scale_with_bindings() {
    use super::FxHashMap;
    use super::{NUMERIC_SCOPE_WRITES, validate_numeric_block};

    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    let original = &doc.program.functions[0].body.bindings;
    let machine = original.iter().find(|b| b.value == AirValueId(2)).unwrap();
    let exact = original.iter().find(|b| b.value == AirValueId(13)).unwrap();
    let mat = original.iter().find(|b| b.value == AirValueId(10)).unwrap();
    let mut shadow = machine.clone();
    shadow.value = exact.value;
    let nested = AirBlock::new(vec![shadow], None, span(0, 0));
    let mut outer = machine.clone();
    outer.value = AirValueId(10000);
    outer.expr = AirExpr::Block(Box::new(nested));
    let block = AirBlock::new(vec![exact.clone(), outer, mat.clone()], None, span(0, 0));
    let mut visible = FxHashMap::default();
    validate_numeric_block(&block, &doc.types, &mut visible).unwrap();
    assert!(visible.is_empty());
    let mut invalid = block.clone();
    if let AirExpr::Materialize { value, .. } = &mut invalid.bindings[2].expr {
        *value = AirValueId(99999);
    }
    visible.insert(exact.value, TypeId(0));
    assert!(validate_numeric_block(&invalid, &doc.types, &mut visible).is_err());
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[&exact.value], TypeId(0));

    let measure = |n: u32| {
        let mut wide = doc.clone();
        let bindings = &mut wide.program.functions[0].body.bindings;
        for i in 0..n {
            let mut b = machine.clone();
            b.value = AirValueId(1000 + i);
            bindings.push(b);
        }
        for i in 0..n {
            let mut b = machine.clone();
            b.value = AirValueId(20000 + i);
            b.expr = AirExpr::Block(Box::new(AirBlock::new(vec![], None, span(0, 0))));
            bindings.push(b);
        }
        wide = document_from_program(wide.program, wide.types, wide.companions).unwrap();
        NUMERIC_SCOPE_WRITES.with(|count| count.set(0));
        validate_document(&wide).unwrap();
        NUMERIC_SCOPE_WRITES.with(std::cell::Cell::get)
    };
    let baseline = measure(0);
    assert_eq!(measure(128) - baseline, 256);
    assert_eq!(measure(256) - baseline, 512);
}

fn wide_numeric_document(prefix_len: u32, sibling_count: u32) -> AirDocument {
    let mut interner = Interner::new();
    let doc = post_transform_fixture(&mut interner);
    let original = &doc.program.functions[0].body.bindings;
    let machine_template = original.iter().find(|b| b.value == AirValueId(2)).unwrap();
    let exact_template = original.iter().find(|b| b.value == AirValueId(13)).unwrap();
    let mat_template = original.iter().find(|b| b.value == AirValueId(10)).unwrap();

    let mut next_id = 100_u32;
    let mut next_value = || {
        let id = AirValueId(next_id);
        next_id += 1;
        id
    };

    let make_exact = |value: AirValueId| {
        let mut exact = exact_template.clone();
        exact.value = value;
        exact
    };
    let make_materialize = |value: AirValueId, operand: AirValueId| {
        let mut mat = mat_template.clone();
        mat.value = value;
        mat.expr = AirExpr::Materialize {
            width: radix_types::NumericWidth::F64,
            value: operand,
        };
        mat
    };
    let make_nested_block = |exact_val: AirValueId, mat_val: AirValueId| {
        AirBlock::new(
            vec![make_exact(exact_val), make_materialize(mat_val, exact_val)],
            Some(mat_val),
            span(200, 210),
        )
    };

    let mut bindings = Vec::new();
    for _ in 0..prefix_len {
        let mut prefix_binding = machine_template.clone();
        prefix_binding.value = next_value();
        bindings.push(prefix_binding);
    }

    let cond = AirValueId(0);
    for _ in 0..sibling_count {
        let b_exact = next_value();
        let b_mat = next_value();
        let mut block_binding = machine_template.clone();
        block_binding.value = next_value();
        block_binding.expr = AirExpr::Block(Box::new(make_nested_block(b_exact, b_mat)));
        bindings.push(block_binding);

        let t_exact = next_value();
        let t_mat = next_value();
        let e_exact = next_value();
        let e_mat = next_value();
        let mut if_binding = machine_template.clone();
        if_binding.value = next_value();
        if_binding.expr = AirExpr::If {
            cond,
            then_block: Box::new(make_nested_block(t_exact, t_mat)),
            else_block: Some(Box::new(make_nested_block(e_exact, e_mat))),
        };
        bindings.push(if_binding);

        let a0_exact = next_value();
        let a0_mat = next_value();
        let a1_exact = next_value();
        let a1_mat = next_value();
        let mut match_binding = machine_template.clone();
        match_binding.value = next_value();
        match_binding.expr = AirExpr::Match {
            scrutinees: vec![cond],
            arms: vec![
                AirMatchArm {
                    patterns: vec![AirPattern::Wildcard],
                    body: make_nested_block(a0_exact, a0_mat),
                    span: span(210, 220),
                },
                AirMatchArm {
                    patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                    body: make_nested_block(a1_exact, a1_mat),
                    span: span(220, 230),
                },
            ],
        };
        bindings.push(match_binding);
    }

    let mut program = doc.program;
    program.functions[0].body.bindings.extend(bindings);
    document_from_program(program, doc.types, doc.companions).expect("wide numeric document")
}

#[test]
fn validate_numeric_block_allocations_do_not_scale_with_prefix_times_siblings() {
    use super::FxHashMap;
    use super::validate_numeric_block;
    use crate::scope_allocations_test::measure_allocations;

    let measure_block = |prefix_len: u32, sibling_count: u32| {
        let doc = wide_numeric_document(prefix_len, sibling_count);
        let mut visible = FxHashMap::default();
        for param in &doc.program.functions[0].params {
            visible.insert(param.value, param.ty);
        }
        let (result, stats) = measure_allocations(|| {
            validate_numeric_block(&doc.program.functions[0].body, &doc.types, &mut visible)
        });
        result.expect("wide numeric block validates");
        stats
    };

    let narrow_n = measure_block(16, 128);
    let narrow_2n = measure_block(16, 256);
    let wide_n = measure_block(1024, 128);
    let wide_2n = measure_block(1024, 256);

    let narrow_delta_bytes = narrow_2n.bytes.saturating_sub(narrow_n.bytes);
    let wide_delta_bytes = wide_2n.bytes.saturating_sub(wide_n.bytes);
    // Each of the 5*128 extra nested scopes allocates only a tiny undo buffer,
    // never cloning the `prefix_len`-entry `visible` map (~16 KiB per clone at 1024).
    assert!(
        wide_delta_bytes <= narrow_delta_bytes.saturating_mul(2).saturating_add(16_384)
            && wide_delta_bytes < 64 * 1024,
        "validate_numeric_block 2N-N bytes ({wide_delta_bytes}) scaled with prefix*siblings (narrow {narrow_delta_bytes})"
    );

    let measure_doc = |prefix_len: u32, sibling_count: u32| {
        let doc = wide_numeric_document(prefix_len, sibling_count);
        let (result, stats) = measure_allocations(|| validate_document(&doc));
        result.expect("wide numeric document validates");
        stats
    };

    let doc_narrow_n = measure_doc(16, 128);
    let doc_narrow_2n = measure_doc(16, 256);
    let doc_wide_n = measure_doc(1024, 128);
    let doc_wide_2n = measure_doc(1024, 256);

    let doc_narrow_delta = doc_narrow_2n.bytes.saturating_sub(doc_narrow_n.bytes);
    let doc_wide_delta = doc_wide_2n.bytes.saturating_sub(doc_wide_n.bytes);
    assert!(
        doc_wide_delta <= doc_narrow_delta.saturating_mul(2).saturating_add(131_072)
            && doc_wide_delta < 512 * 1024,
        "validate_document 2N-N bytes ({doc_wide_delta}) scaled with prefix*siblings (narrow {doc_narrow_delta})"
    );
}
