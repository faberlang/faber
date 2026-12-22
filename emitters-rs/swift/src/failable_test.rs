//! Focused proof that Swift consumes the shared radix-hir failable
//! derivation (F-034 law, derived once in `radix_hir::failable`).

use crate::SwiftCodegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirMethod, HirModule, HirReceiver, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Type, TypeTable};

#[test]
fn new_derives_failable_defs_through_the_shared_home() {
    let mut interner = Interner::new();
    let span = Span::new(0, 0);
    let mut types = TypeTable::new();

    let struct_def = DefId(10);
    let method_def = DefId(11);
    let caller_def = DefId(12);
    let struct_ty = types.intern(Type::Struct(struct_def));

    let throw = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Throw(Box::new(HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::String(interner.intern("no"))),
            ty: None,
            span,
        })),
        ty: None,
        span,
    };
    let method = HirMethod {
        def_id: method_def,
        func: HirFunction {
            name: interner.intern("salte"),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(4),
                    kind: HirStatementKind::Expr(throw),
                    span,
                }],
                None,
                span,
            )),
            is_generator: false,
            is_kernel: false,
            posture: CallablePosture::SyncFinite,
            is_async: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        },
        annotations: Vec::new(),
        receiver: HirReceiver::None,
        span,
    };
    let call = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::MethodCall(
            Box::new(HirExpression {
                id: HirId(20),
                kind: HirExpressionKind::Path(DefId(99)),
                ty: Some(struct_ty),
                span,
            }),
            interner.intern("salte"),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: None,
        span,
    };
    let hir = HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(30),
                def_id: struct_def,
                kind: HirItemKind::Struct(radix_hir::HirStruct {
                    name: interner.intern("Ponto"),
                    type_params: Vec::new(),
                    fields: Vec::new(),
                    methods: vec![method],
                    implements: Vec::new(),
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(31),
                def_id: caller_def,
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: interner.intern("caller"),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    cli_args: None,
                    ret_ty: None,
                    err_ty: None,
                    body: Some(HirBlock::simple(
                        vec![HirStatement {
                            id: HirId(22),
                            kind: HirStatementKind::Expr(call),
                            span,
                        }],
                        None,
                        span,
                    )),
                    is_generator: false,
                    is_kernel: false,
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                    is_arena: false,
                })),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = SwiftCodegen::new(&hir, &types, &interner);
    assert!(
        codegen.is_failable_def(method_def),
        "the throwing method is failable"
    );
    assert!(
        codegen.is_failable_def(caller_def),
        "F-034: method-call propagation reaches the caller through the shared derivation"
    );
}

#[test]
fn failable_scalar_arithmetic_methods_fail_closed_with_not_yet() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirCallArg, HirLiteral};
    use radix_types::Primitive;

    let span = Span::new(0, 0);
    for method_name in [
        "divisa",
        "divida",
        "modulata",
        "modula",
        "power",
        "sinistrata",
        "sinistra",
        "dextrata",
        "dextra",
    ] {
        let mut interner = Interner::new();
        let types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let method = interner.intern(method_name);

        let call = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::MethodCall(
                Box::new(HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(10)),
                    ty: Some(numerus),
                    span,
                }),
                method,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    expr: HirExpression {
                        id: HirId(2),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                        ty: Some(numerus),
                        span,
                    },
                    spread: false,
                    marker: None,
                    span,
                }],
                None,
            ),
            ty: Some(numerus),
            span,
        };
        let hir = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(4),
                    kind: HirStatementKind::Expr(call),
                    span,
                }],
                None,
                span,
            )),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };

        let codegen = SwiftCodegen::new(&hir, &types, &interner);
        let err = codegen
            .generate(&hir, &types, &interner)
            .expect_err("Swift must fail closed on failable scalar arithmetic methods");
        assert!(
            err.args.iter().any(|a| {
                a.name == "issue" && a.value == "swift_failable_scalar_arith_unsupported_not_yet"
            }),
            "{method_name}: {err:?}"
        );
    }
}

#[test]
fn failable_scalar_arithmetic_d64_and_inf_fail_closed_with_not_yet() {
    use radix_codegen_shared::Codegen;
    use radix_hir::{HirCallArg, HirLiteral};
    use radix_types::{NumericWidth, Primitive};

    let span = Span::new(0, 0);
    for width in [NumericWidth::D64, NumericWidth::Inf] {
        for method_name in [
            "divisa",
            "divida",
            "modulata",
            "modula",
            "power",
            "sinistrata",
            "sinistra",
            "dextrata",
            "dextra",
        ] {
            let mut interner = Interner::new();
            let mut types = TypeTable::new();
            let recv_ty = types.sized_numeric(Primitive::Int, width);
            let method = interner.intern(method_name);

            let call = HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::MethodCall(
                    Box::new(HirExpression {
                        id: HirId(1),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(10)),
                        ty: Some(recv_ty),
                        span,
                    }),
                    method,
                    Vec::new(),
                    vec![HirCallArg {
                        name: None,
                        expr: HirExpression {
                            id: HirId(2),
                            kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                            ty: Some(recv_ty),
                            span,
                        },
                        spread: false,
                        marker: None,
                        span,
                    }],
                    None,
                ),
                ty: Some(recv_ty),
                span,
            };
            let hir = HirModule {
                items: Vec::new(),
                entry: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(4),
                        kind: HirStatementKind::Expr(call),
                        span,
                    }],
                    None,
                    span,
                )),
                entry_annotations: Vec::new(),
                entry_args_name: None,
                entry_is_async: false,
            };

            let codegen = SwiftCodegen::new(&hir, &types, &interner);
            let method_id = radix_intrinsics::IntrinsicId::from_canonical_key(method_name);
            use radix_intrinsics::IntrinsicId;
            if method_name == "power"
                || (width == NumericWidth::D64
                    && matches!(
                        method_id,
                        Some(
                            IntrinsicId::Divided
                                | IntrinsicId::Modulo
                                | IntrinsicId::ShiftedLeft
                                | IntrinsicId::ShiftedRight
                        )
                    ))
            {
                let code = codegen
                    .generate(&hir, &types, &interner)
                    .expect("Swift must lower inf power");
                let helper = if width == NumericWidth::Inf {
                    "faberMPow("
                } else if method_id == Some(IntrinsicId::Divided) {
                    "faberDecDiv("
                } else if method_id == Some(IntrinsicId::Modulo) {
                    "faberDecRem("
                } else if matches!(
                    method_id,
                    Some(IntrinsicId::ShiftedLeft | IntrinsicId::ShiftedRight)
                ) {
                    "faberDecShift("
                } else {
                    "faberDecMul("
                };
                assert!(code.code.matches(helper).count() >= 2, "{}", code.code);
                continue;
            }
            let err = codegen
                .generate(&hir, &types, &interner)
                .expect_err("Swift must fail closed on unsupported d64/inf scalar arithmetic");
            let expected_issue = if width == NumericWidth::Inf {
                "inf_target_unsupported_not_yet"
            } else {
                "swift_failable_scalar_arith_unsupported_not_yet"
            };
            assert!(
                err.args
                    .iter()
                    .any(|a| a.name == "issue" && a.value == expected_issue),
                "{width:?} {method_name}: {err:?}"
            );
        }
    }
}
