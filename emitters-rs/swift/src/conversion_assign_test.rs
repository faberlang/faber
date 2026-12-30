//! Radix hints and recoveries survive conversion assignment emission.
use crate::SwiftCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirArrayElement, HirBinOp, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam,
    HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{DefId, NumericWidth, Primitive, TypeId, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    }
}

#[test]
fn conversion_initializers_and_assignments_preserve_radix_and_recovery() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let int = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let span = Span::default();
    let mut statements = Vec::new();
    for (index, (hint, value, recovery)) in [
        (Some("hex"), "ff", 0),
        (Some("bin"), "101", 0),
        (Some("oct"), "17", 0),
        (Some("hex"), "zz", 42),
        (None, "17", 0),
    ]
    .into_iter()
    .enumerate()
    {
        let id = (index as u32) * 10 + 1;
        let def = DefId(id);
        let name = interner.intern(&format!("value{index}"));
        let value = interner.intern(value);
        let params = hint.map(|h| vec![interner.intern(h)]).unwrap_or_default();
        let convert = || {
            expr(
                id + 1,
                HirExpressionKind::ConversionAssign {
                    target: Box::new(expr(id + 2, HirExpressionKind::Path(def), int)),
                    source: Box::new(expr(
                        id + 3,
                        HirExpressionKind::Literal(HirLiteral::String(value)),
                        text,
                    )),
                    recovery: Some(Box::new(expr(
                        id + 4,
                        HirExpressionKind::Literal(HirLiteral::Int(recovery)),
                        int,
                    ))),
                    params: params.clone(),
                },
                int,
            )
        };
        statements.push(HirStatement {
            id: HirId(id + 5),
            kind: HirStatementKind::Local(HirLocal {
                def_id: def,
                name,
                ty: Some(int),
                init: Some(convert()),
                mutable: true,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span,
        });
        statements.push(HirStatement {
            id: HirId(id + 6),
            kind: HirStatementKind::Expr(convert()),
            span,
        });
    }
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    for (index, expected) in [
        "Int32(\"ff\", radix: 16) ?? 0",
        "Int32(\"101\", radix: 2) ?? 0",
        "Int32(\"17\", radix: 8) ?? 0",
        "Int32(\"zz\", radix: 16) ?? 42",
        "Int32(String(describing: \"17\")) ?? 0",
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            code.contains(&format!("var l_value{index}: Int32 = {expected}")),
            "{code}"
        );
        assert!(
            code.contains(&format!("l_value{index} = {expected};")),
            "{code}"
        );
    }
}

fn local_stmt(
    id: u32,
    def: u32,
    name: &str,
    ty: TypeId,
    init: Option<HirExpression>,
    interner: &mut Interner,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name: interner.intern(name),
            ty: Some(ty),
            init,
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::default(),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_fn_item(
    def_id: u32,
    name: &str,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    err_ty: Option<TypeId>,
    is_async: bool,
    body: HirBlock,
    interner: &mut Interner,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id),
        def_id: DefId(def_id),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: interner.intern(name),
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty,
            body: Some(body),
            posture: if is_async {
                CallablePosture::AsyncFinite
            } else {
                CallablePosture::SyncFinite
            },
            is_async,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: Span::default(),
    }
}

fn fn_body<'a>(code: &'a str, fn_name: &str) -> &'a str {
    let start = code
        .find(&format!("func {fn_name}("))
        .unwrap_or_else(|| panic!("missing func {fn_name}:\n{code}"));
    let rest = &code[start..];
    rest.split("\n}\n").next().unwrap_or(rest)
}

fn call_expr(id: u32, callee_def: u32, ret_ty: TypeId) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Call(
            Box::new(expr(
                id + 1,
                HirExpressionKind::Path(DefId(callee_def)),
                ret_ty,
            )),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ret_ty,
    )
}

#[test]
fn throwing_float_conversion_assign_propagates_in_failable_and_handler_contexts() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let signed = types.primitive(Primitive::Int);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let string = types.primitive(Primitive::String);
    let half_even = interner.intern("half_even");
    let span = Span::default();

    let scale_expr = |base: u32, gb_def: DefId| {
        expr(
            base,
            HirExpressionKind::Binary(
                HirBinOp::Mul,
                Box::new(expr(base + 1, HirExpressionKind::Path(gb_def), f64_ty)),
                Box::new(expr(
                    base + 2,
                    HirExpressionKind::Literal(HirLiteral::Float(1_000_000_000.0)),
                    f64_ty,
                )),
            ),
            f64_ty,
        )
    };

    // 1. Discarded throwing conversion-assign in failable function.
    let parse_bytes = make_fn_item(
        10,
        "parse_bytes",
        vec![HirParam {
            def_id: DefId(11),
            name: interner.intern("gb"),
            ty: f64_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        Some(string),
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    12,
                    13,
                    "short_bytes",
                    signed,
                    Some(expr(
                        14,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(15),
                    kind: HirStatementKind::Expr(expr(
                        16,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(17, HirExpressionKind::Path(DefId(13)), signed)),
                            source: Box::new(scale_expr(18, DefId(11))),
                            recovery: None,
                            params: vec![half_even],
                        },
                        signed,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(22),
                    kind: HirStatementKind::Return(Some(expr(
                        23,
                        HirExpressionKind::Path(DefId(13)),
                        signed,
                    ))),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    // 2. Non-discarded throwing conversion-assign in failable function.
    let parse_bytes_plain_stmt = make_fn_item(
        30,
        "parse_bytes_stmt",
        vec![HirParam {
            def_id: DefId(31),
            name: interner.intern("gb"),
            ty: f64_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        Some(string),
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    32,
                    33,
                    "short_bytes",
                    signed,
                    Some(expr(
                        34,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(35),
                    kind: HirStatementKind::Expr(expr(
                        36,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(37, HirExpressionKind::Path(DefId(33)), signed)),
                            source: Box::new(scale_expr(38, DefId(31))),
                            recovery: None,
                            params: vec![half_even],
                        },
                        signed,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(42),
                    kind: HirStatementKind::Return(Some(expr(
                        43,
                        HirExpressionKind::Path(DefId(33)),
                        signed,
                    ))),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    // 3. Discarded throwing conversion-assign inside a do/catch handler context.
    let handle_bytes = make_fn_item(
        50,
        "handle_bytes",
        vec![HirParam {
            def_id: DefId(51),
            name: interner.intern("gb"),
            ty: f64_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        None,
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    52,
                    53,
                    "short_bytes",
                    signed,
                    Some(expr(
                        54,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(55),
                    kind: HirStatementKind::Expr(expr(
                        56,
                        HirExpressionKind::Handled {
                            body: HirBlock::simple(
                                vec![HirStatement {
                                    id: HirId(57),
                                    kind: HirStatementKind::Expr(expr(
                                        58,
                                        HirExpressionKind::ConversionAssign {
                                            target: Box::new(expr(
                                                59,
                                                HirExpressionKind::Path(DefId(53)),
                                                signed,
                                            )),
                                            source: Box::new(scale_expr(60, DefId(51))),
                                            recovery: None,
                                            params: vec![half_even],
                                        },
                                        signed,
                                    )),
                                    span,
                                }],
                                None,
                                span,
                            ),
                            catch: Box::new(HirCatch {
                                binding_def_id: DefId(64),
                                binding_name: interner.intern("err"),
                                binding_ty: Some(string),
                                body: HirBlock::simple(
                                    vec![HirStatement {
                                        id: HirId(65),
                                        kind: HirStatementKind::Return(Some(expr(
                                            66,
                                            HirExpressionKind::Literal(HirLiteral::Int(1)),
                                            signed,
                                        ))),
                                        span,
                                    }],
                                    None,
                                    span,
                                ),
                                span,
                            }),
                        },
                        types.unit(),
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(67),
                    kind: HirStatementKind::Return(Some(expr(
                        68,
                        HirExpressionKind::Path(DefId(53)),
                        signed,
                    ))),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    let hir = HirModule {
        items: vec![parse_bytes, parse_bytes_plain_stmt, handle_bytes],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut codegen = SwiftCodegen::new(&hir, &types, &interner);
    codegen.set_discard_bindings([HirId(16), HirId(58)]);
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;

    let parse_body = fn_body(&code, "parse_bytes");
    assert!(
        parse_body.contains(
            "_ = try ({ () throws in l_short_bytes = try ({ (v: Double) throws -> Int in"
        ),
        "failable discarded conversion-assign must wrap in single `_ = try`: \n{parse_body}"
    );
    assert!(
        !parse_body.contains("_ = _ = "),
        "must not emit duplicate discard prefix:\n{parse_body}"
    );
    assert!(
        !parse_body.contains("({ l_short_bytes = try"),
        "must not leave outer IIFE un-prefixed:\n{parse_body}"
    );

    let stmt_body = fn_body(&code, "parse_bytes_stmt");
    assert!(
        stmt_body
            .contains("try ({ () throws in l_short_bytes = try ({ (v: Double) throws -> Int in"),
        "non-discarded statement must emit outer try without discard prefix:\n{stmt_body}"
    );
    assert!(
        !stmt_body.contains("_ = "),
        "non-discarded statement must not invent `_ =`:\n{stmt_body}"
    );

    let handle_body = fn_body(&code, "handle_bytes");
    assert!(
        handle_body.contains(
            "_ = try ({ () throws in l_short_bytes = try ({ (v: Double) throws -> Int in"
        ),
        "handler-context discarded conversion-assign must wrap in single `_ = try`:\n{handle_body}"
    );
    assert!(
        !handle_body.contains("_ = _ = "),
        "must not emit duplicate discard prefix in handler context:\n{handle_body}"
    );
}

#[test]
fn expression_position_and_chained_conversion_assigns_propagate_without_discard() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let signed = types.primitive(Primitive::Int);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let string = types.primitive(Primitive::String);
    let half_even = interner.intern("half_even");
    let span = Span::default();

    let inner = expr(
        15,
        HirExpressionKind::ConversionAssign {
            target: Box::new(expr(16, HirExpressionKind::Path(DefId(14)), signed)),
            source: Box::new(expr(17, HirExpressionKind::Path(DefId(11)), f64_ty)),
            recovery: None,
            params: vec![half_even],
        },
        signed,
    );
    let outer = expr(
        18,
        HirExpressionKind::ConversionAssign {
            target: Box::new(expr(19, HirExpressionKind::Path(DefId(13)), signed)),
            source: Box::new(inner),
            recovery: None,
            params: vec![half_even],
        },
        signed,
    );
    let chain = make_fn_item(
        10,
        "chain_bytes",
        vec![HirParam {
            def_id: DefId(11),
            name: interner.intern("gb"),
            ty: f64_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        Some(string),
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    12,
                    13,
                    "a",
                    signed,
                    Some(expr(
                        20,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                local_stmt(
                    21,
                    14,
                    "b",
                    signed,
                    Some(expr(
                        22,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(23),
                    kind: HirStatementKind::Return(Some(outer)),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    let hir = HirModule {
        items: vec![chain],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    let body = fn_body(&code, "chain_bytes");
    assert!(
        body.contains("return try ({ () throws in l_a = Int(try ({ () throws in l_b = try ({ (v: Double) throws -> Int in"),
        "chained conversion-assign must propagate throws on both inner and outer IIFEs:\n{body}"
    );
    assert!(
        body.contains("; return l_b })()"),
        "inner chained conversion-assign must retain its returned value:\n{body}"
    );
    assert!(
        body.contains("; return l_a })()"),
        "outer chained conversion-assign must retain its returned value:\n{body}"
    );
    assert!(
        !body.contains("_ ="),
        "expression-position conversion-assign must never emit statement discard:\n{body}"
    );
}

#[test]
fn boxed_collection_conversion_assign_propagates_throwing_source() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let signed = types.primitive(Primitive::Int);
    let string = types.primitive(Primitive::String);
    let list_ty = types.array(signed);
    let span = Span::default();

    let fetch_list = make_fn_item(
        10,
        "fetch_list",
        Vec::new(),
        list_ty,
        Some(string),
        false,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Return(Some(expr(
                    12,
                    HirExpressionKind::Array(Vec::new()),
                    list_ty,
                ))),
                span,
            }],
            None,
            span,
        ),
        &mut interner,
    );

    // Aliasing + conversion reassignment triggers normal collection boxing.
    let rebind = make_fn_item(
        20,
        "rebind_boxed",
        Vec::new(),
        list_ty,
        Some(string),
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    21,
                    22,
                    "xs",
                    list_ty,
                    Some(expr(
                        23,
                        HirExpressionKind::Array(vec![HirArrayElement::Expr(expr(
                            24,
                            HirExpressionKind::Literal(HirLiteral::Int(1)),
                            signed,
                        ))]),
                        list_ty,
                    )),
                    &mut interner,
                ),
                local_stmt(
                    25,
                    26,
                    "alias",
                    list_ty,
                    Some(expr(27, HirExpressionKind::Path(DefId(22)), list_ty)),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(28),
                    kind: HirStatementKind::Expr(expr(
                        29,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(30, HirExpressionKind::Path(DefId(22)), list_ty)),
                            source: Box::new(call_expr(31, 10, list_ty)),
                            recovery: None,
                            params: Vec::new(),
                        },
                        list_ty,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(33),
                    kind: HirStatementKind::Expr(expr(
                        34,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(35, HirExpressionKind::Path(DefId(22)), list_ty)),
                            source: Box::new(expr(
                                36,
                                HirExpressionKind::Array(vec![HirArrayElement::Expr(expr(
                                    37,
                                    HirExpressionKind::Literal(HirLiteral::Int(2)),
                                    signed,
                                ))]),
                                list_ty,
                            )),
                            recovery: None,
                            params: Vec::new(),
                        },
                        list_ty,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(38),
                    kind: HirStatementKind::Return(Some(expr(
                        39,
                        HirExpressionKind::Path(DefId(26)),
                        list_ty,
                    ))),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    let hir = HirModule {
        items: vec![fetch_list, rebind],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    let body = fn_body(&code, "rebind_boxed");
    assert!(
        body.contains("_fabbox_l_xs: FaberRef<[Int]>"),
        "normal alias analysis must box `xs` without manual state mutation:\n{body}"
    );
    assert!(
        body.contains("try ({ () throws in _fabbox_l_xs = FaberRef(try fetch_list() as! [Int]); return l_xs })()"),
        "boxed reassignment with throwing source must propagate throws and preserve FaberRef:\n{body}"
    );
    assert!(
        body.contains("({ _fabbox_l_xs = FaberRef([2] as! [Int]); return l_xs })()"),
        "boxed reassignment without escaping effects must stay plain:\n{body}"
    );
}

#[test]
fn throwing_destination_operand_propagates_and_evaluates_once() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let signed = types.primitive(Primitive::Int);
    let string = types.primitive(Primitive::String);
    let list_ty = types.array(signed);
    let span = Span::default();

    let risky_idx = make_fn_item(
        10,
        "risky_idx",
        Vec::new(),
        signed,
        Some(string),
        false,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Return(Some(expr(
                    12,
                    HirExpressionKind::Literal(HirLiteral::Int(0)),
                    signed,
                ))),
                span,
            }],
            None,
            span,
        ),
        &mut interner,
    );

    let seven = interner.intern("7");
    let assign_idx = make_fn_item(
        20,
        "assign_idx",
        vec![HirParam {
            def_id: DefId(21),
            name: interner.intern("xs"),
            ty: list_ty,
            mode: HirParamMode::Mut,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        Some(string),
        false,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(22),
                kind: HirStatementKind::Return(Some(expr(
                    23,
                    HirExpressionKind::ConversionAssign {
                        target: Box::new(expr(
                            24,
                            HirExpressionKind::Index(
                                Box::new(expr(25, HirExpressionKind::Path(DefId(21)), list_ty)),
                                Box::new(call_expr(26, 10, signed)),
                            ),
                            signed,
                        )),
                        source: Box::new(expr(
                            28,
                            HirExpressionKind::Literal(HirLiteral::String(seven)),
                            string,
                        )),
                        recovery: Some(Box::new(expr(
                            29,
                            HirExpressionKind::Literal(HirLiteral::Int(0)),
                            signed,
                        ))),
                        params: Vec::new(),
                    },
                    signed,
                ))),
                span,
            }],
            None,
            span,
        ),
        &mut interner,
    );

    let hir = HirModule {
        items: vec![risky_idx, assign_idx],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;
    let body = fn_body(&code, "assign_idx");
    assert!(
        body.contains("return try ({ () throws in let _fabidx = try risky_idx();"),
        "throwing destination operand must propagate throws and bind `_fabidx`:\n{body}"
    );
    assert_eq!(
        body.matches("risky_idx()").count(),
        1,
        "throwing destination operand must be evaluated exactly once:\n{body}"
    );
    assert!(
        body.contains("; return p_xs[faberChecked: _fabidx] })()"),
        "return expression must reuse `_fabidx`:\n{body}"
    );
}

#[test]
fn nonthrowing_recovered_and_negative_effect_cases_stay_plain() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let signed = types.primitive(Primitive::Int);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let string = types.primitive(Primitive::String);
    let half_even = interner.intern("half_even");
    let try_text = interner.intern("try risky()");
    let span = Span::default();

    let risky_f64 = make_fn_item(
        10,
        "risky_f64",
        Vec::new(),
        f64_ty,
        Some(string),
        false,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Return(Some(expr(
                    12,
                    HirExpressionKind::Literal(HirLiteral::Float(1.0)),
                    f64_ty,
                ))),
                span,
            }],
            None,
            span,
        ),
        &mut interner,
    );

    // Non-failable function: trap conversion and literal `"try ..."` stay plain.
    let trap_and_literal = make_fn_item(
        20,
        "trap_and_literal",
        vec![HirParam {
            def_id: DefId(21),
            name: interner.intern("gb"),
            ty: f64_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        None,
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    22,
                    23,
                    "x",
                    signed,
                    Some(expr(
                        24,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                local_stmt(
                    25,
                    26,
                    "s",
                    string,
                    Some(expr(
                        27,
                        HirExpressionKind::Literal(HirLiteral::String(try_text)),
                        string,
                    )),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(28),
                    kind: HirStatementKind::Expr(expr(
                        29,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(30, HirExpressionKind::Path(DefId(23)), signed)),
                            source: Box::new(expr(31, HirExpressionKind::Path(DefId(21)), f64_ty)),
                            recovery: None,
                            params: vec![half_even],
                        },
                        signed,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(32),
                    kind: HirStatementKind::Expr(expr(
                        33,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(34, HirExpressionKind::Path(DefId(26)), string)),
                            source: Box::new(expr(
                                35,
                                HirExpressionKind::Literal(HirLiteral::String(try_text)),
                                string,
                            )),
                            recovery: None,
                            params: Vec::new(),
                        },
                        string,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(36),
                    kind: HirStatementKind::Return(Some(expr(
                        37,
                        HirExpressionKind::Path(DefId(23)),
                        signed,
                    ))),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    // Failable function: recovered conversion and locally handled `try?` stay plain.
    let recovered_and_handled = make_fn_item(
        40,
        "recovered_and_handled",
        vec![HirParam {
            def_id: DefId(41),
            name: interner.intern("gb"),
            ty: f64_ty,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span,
        }],
        signed,
        Some(string),
        false,
        HirBlock::simple(
            vec![
                local_stmt(
                    42,
                    43,
                    "x",
                    signed,
                    Some(expr(
                        44,
                        HirExpressionKind::Literal(HirLiteral::Int(0)),
                        signed,
                    )),
                    &mut interner,
                ),
                HirStatement {
                    id: HirId(45),
                    kind: HirStatementKind::Expr(expr(
                        46,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(47, HirExpressionKind::Path(DefId(43)), signed)),
                            source: Box::new(expr(48, HirExpressionKind::Path(DefId(41)), f64_ty)),
                            recovery: Some(Box::new(expr(
                                49,
                                HirExpressionKind::Literal(HirLiteral::Int(0)),
                                signed,
                            ))),
                            params: vec![half_even],
                        },
                        signed,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(50),
                    kind: HirStatementKind::Expr(expr(
                        51,
                        HirExpressionKind::ConversionAssign {
                            target: Box::new(expr(52, HirExpressionKind::Path(DefId(43)), signed)),
                            source: Box::new(expr(
                                53,
                                HirExpressionKind::CallDefault {
                                    body: Box::new(HirBlock::simple(
                                        Vec::new(),
                                        Some(Box::new(call_expr(54, 10, f64_ty))),
                                        span,
                                    )),
                                    default: Box::new(expr(
                                        56,
                                        HirExpressionKind::Literal(HirLiteral::Float(0.0)),
                                        f64_ty,
                                    )),
                                    err_ty: Some(string),
                                },
                                f64_ty,
                            )),
                            recovery: Some(Box::new(expr(
                                57,
                                HirExpressionKind::Literal(HirLiteral::Int(0)),
                                signed,
                            ))),
                            params: vec![half_even],
                        },
                        signed,
                    )),
                    span,
                },
                HirStatement {
                    id: HirId(58),
                    kind: HirStatementKind::Return(Some(expr(
                        59,
                        HirExpressionKind::Path(DefId(43)),
                        signed,
                    ))),
                    span,
                },
            ],
            None,
            span,
        ),
        &mut interner,
    );

    let hir = HirModule {
        items: vec![risky_f64, trap_and_literal, recovered_and_handled],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = SwiftCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .unwrap()
        .code;

    let trap_body = fn_body(&code, "trap_and_literal");
    assert!(
        trap_body.contains("({ l_x = ({ (v: Double) -> Int in"),
        "nonthrowing trap conversion must stay plain:\n{trap_body}"
    );
    assert!(
        trap_body.contains("({ l_s = \"try risky()\"; return l_s })()"),
        "literal `try` text must stay plain:\n{trap_body}"
    );
    assert!(
        !trap_body.contains("() throws in"),
        "trap and literal cases must not emit throwing outer IIFE:\n{trap_body}"
    );

    let rec_body = fn_body(&code, "recovered_and_handled");
    assert!(
        rec_body.contains("({ l_x = ({ (v: Double) -> Int in")
            && rec_body.contains("((try? risky_f64()) ?? 0.0)"),
        "recovered and locally handled `try?` cases must stay plain:\n{rec_body}"
    );
    assert!(
        !rec_body.contains("try ({ () throws in"),
        "recovered and locally handled cases must not emit outer `try`:\n{rec_body}"
    );
}
