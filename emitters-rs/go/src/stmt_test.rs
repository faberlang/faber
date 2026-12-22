//! Go statement-emission regressions over HIR control flow and lexical bindings.

use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::TypeTable;

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: span(),
    }
}

fn stmt(id: u32, expr: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr),
        span: span(),
    }
}

/// Intern the format template first in each hand-built statement fixture.
fn statement_interner() -> Interner {
    let mut interner = Interner::new();
    interner.intern("§");
    interner
}
fn nota(id: u32, value: u64) -> HirStatement {
    let arg = expr(id + 1, HirExpressionKind::Literal(HirLiteral::Int(value)));
    stmt(
        id,
        expr(
            id + 2,
            HirExpressionKind::FormatCall(statement_interner().intern("§"), vec![arg]),
        ),
    )
}

fn block(statements: Vec<HirStatement>) -> HirBlock {
    HirBlock::simple(statements, None, span())
}

/// `si true { nota 1 } secus <else_block>` as a statement.
fn si(id: u32, then_block: HirBlock, else_block: Option<HirBlock>) -> HirExpression {
    expr(
        id,
        HirExpressionKind::If {
            cond: Box::new(expr(
                id + 1,
                HirExpressionKind::Literal(HirLiteral::Bool(true)),
            )),
            then_block,
            then_catch: None,
            else_block,
        },
    )
}

fn emit(statements: Vec<HirStatement>) -> String {
    emit_with(&statement_interner(), statements)
}

fn emit_with(interner: &Interner, statements: Vec<HirStatement>) -> String {
    let types = TypeTable::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: Some(block(statements)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, interner)
        .generate(&hir, &types, interner)
        .expect("Go emits hand-built if chain")
        .code
}

/// An `else` block holding exactly one `if` statement is `else if`, at any
/// depth of the chain.
#[test]
fn else_block_holding_one_if_chains() {
    let inner = si(40, block(vec![nota(50, 2)]), Some(block(vec![nota(60, 3)])));
    let outer = si(
        10,
        block(vec![nota(20, 1)]),
        Some(block(vec![stmt(30, inner)])),
    );
    let code = emit(vec![stmt(1, outer)]);
    assert!(code.contains("} else if true {"), "{code}");
    assert_eq!(code.matches("else").count(), 2, "{code}");
    assert!(
        code.contains("} else {\n") && !code.contains("else {\n        if"),
        "{code}"
    );
}

/// The same chain through the block's tail-expression slot.
#[test]
fn else_block_with_if_tail_expression_chains() {
    let inner = si(40, block(vec![nota(50, 2)]), None);
    let else_block = HirBlock::simple(Vec::new(), Some(Box::new(inner)), span());
    let outer = si(10, block(vec![nota(20, 1)]), Some(else_block));
    let code = emit(vec![stmt(1, outer)]);
    assert!(code.contains("} else if true {"), "{code}");
}

/// An `else` block with a second statement keeps its braces.
#[test]
fn else_block_with_two_statements_is_not_merged() {
    let inner = si(40, block(vec![nota(50, 2)]), None);
    let outer = si(
        10,
        block(vec![nota(20, 1)]),
        Some(block(vec![stmt(30, inner), nota(60, 3)])),
    );
    let code = emit(vec![stmt(1, outer)]);
    assert!(!code.contains("else if"), "{code}");
    assert!(code.contains("} else {\n"), "{code}");
}

fn redde_stmt(id: u32) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Return(None),
        span: span(),
    }
}

/// `x := 5` as a statement, so an `else` arm declares a name.
fn local_x(interner: &mut Interner, id: u32) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: radix_hir::DefId(id),
            name: interner.intern("x"),
            ty: None,
            init: Some(expr(id + 1, HirExpressionKind::Literal(HirLiteral::Int(5)))),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    }
}

/// A `then` arm that returns makes the `else` statements follow the `if`
/// at the enclosing indentation.
#[test]
fn else_after_returning_then_arm_is_outdented() {
    let outer = si(
        10,
        block(vec![nota(20, 1), redde_stmt(25)]),
        Some(block(vec![nota(60, 3), nota(70, 4)])),
    );
    let code = emit(vec![stmt(1, outer)]);
    assert!(!code.contains("else"), "{code}");
    assert!(
        code.contains("return\n    }\n    fmt.Sprintf(\"%v\", 3)\n    fmt.Sprintf(\"%v\", 4)\n"),
        "{code}"
    );
    assert!(!code.contains("\n\n    fmt.Sprintf(\"%v\", 3)"), "{code}");
}

/// A `then` arm that falls through keeps its `else`.
#[test]
fn else_after_open_then_arm_keeps_its_braces() {
    let outer = si(
        10,
        block(vec![nota(20, 1)]),
        Some(block(vec![nota(60, 3), nota(70, 4)])),
    );
    let code = emit(vec![stmt(1, outer)]);
    assert!(code.contains("} else {\n"), "{code}");
}

/// An `else if` after a returning `then` arm stays a chain.
#[test]
fn else_if_after_returning_then_arm_stays_chained() {
    let inner = si(40, block(vec![nota(50, 2)]), Some(block(vec![nota(60, 3)])));
    let outer = si(
        10,
        block(vec![redde_stmt(25)]),
        Some(block(vec![stmt(30, inner)])),
    );
    let code = emit(vec![stmt(1, outer)]);
    assert!(code.contains("} else if true {"), "{code}");
}

/// `discerne 1 { casu 1 { <literal_body> } casu <name> { <binding_body> } }`.
fn discerne_with_arms(
    interner: &mut Interner,
    binder: &str,
    literal_body: Vec<HirStatement>,
    binding_body: Vec<HirStatement>,
) -> String {
    use radix_hir::{DefId, HirMatchArm, HirPattern};
    let arm = |pattern: HirPattern, id: u32, statements: Vec<HirStatement>| HirMatchArm {
        patterns: vec![pattern],
        body: expr(id, HirExpressionKind::Block(block(statements))),
        span: span(),
    };
    let binder = interner.intern(binder);
    let discerne = expr(
        2,
        HirExpressionKind::Match {
            scrutinees: vec![expr(3, HirExpressionKind::Literal(HirLiteral::Int(1)))],
            arms: vec![
                arm(HirPattern::Literal(HirLiteral::Int(1)), 4, literal_body),
                arm(HirPattern::Binding(DefId(7), binder), 5, binding_body),
            ],
            exhaustive: false,
        },
    );
    emit_with(interner, vec![stmt(1, discerne)])
}

/// A `case` body that opens a block only to hold its own statements loses the
/// block: the case clause is already a scope.
#[test]
fn discerne_arm_block_without_shadowing_drops_its_braces() {
    let mut interner = statement_interner();
    let local = local_x(&mut interner, 80);
    let code = discerne_with_arms(
        &mut interner,
        "y",
        vec![nota(10, 1)],
        vec![local, nota(20, 2)],
    );
    assert!(
        code.contains(
            "        case 1:\n            fmt.Sprintf(\"%v\", 1)\n        default:\n            l_y := __radixMatch\n            l_x := 5\n"
        ),
        "{code}"
    );
    assert!(!code.contains("{\n            "), "{code}");
}

fn fac_block(statements: Vec<HirStatement>) -> HirBlock {
    HirBlock {
        breakable: Some(radix_hir::HirBreakableKind::Do),
        ..block(statements)
    }
}

/// T2-G10: a `fac` body that cannot leave early emits as a braced block, not
/// a one-shot `for { …; break }`.
#[test]
fn fac_body_without_rumpe_has_no_one_shot_loop() {
    let body = expr(10, HirExpressionKind::Block(fac_block(vec![nota(20, 1)])));
    let code = emit(vec![stmt(1, body)]);
    assert!(!code.contains("for {"), "{code}");
    assert!(!code.contains("break"), "{code}");
    assert!(
        code.contains("    {\n        fmt.Sprintf(\"%v\", 1)\n    }\n"),
        "{code}"
    );
}

#[test]
fn variant_discerne_with_only_wildcard_binders_omits_case_var() {
    use radix_hir::{
        DefId, HirEnum, HirId, HirItem, HirItemKind, HirMatchArm, HirModule, HirPattern,
        HirVariant, HirVariantField,
    };
    let mut interner = statement_interner();
    let mut types = TypeTable::new();
    let shape = interner.intern("Shape");
    let circle = interner.intern("Circle");
    let r = interner.intern("r");
    let shape_def = DefId(10);
    let circle_def = DefId(11);
    let shape_ty = types.intern(radix_types::Type::Enum(shape_def));

    let enum_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: shape_def,
        kind: HirItemKind::Enum(HirEnum {
            name: shape,
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants: vec![HirVariant {
                def_id: circle_def,
                name: circle,
                fields: vec![HirVariantField {
                    name: r,
                    ty: types.intern(radix_types::Type::Primitive(radix_types::Primitive::Int)),
                    span: span(),
                }],
                span: span(),
            }],
        }),
        span: span(),
    };
    let mut scrutinee = expr(10, HirExpressionKind::Literal(HirLiteral::Int(0)));
    scrutinee.ty = Some(shape_ty);
    let discerne = expr(
        11,
        HirExpressionKind::Match {
            scrutinees: vec![scrutinee],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Variant(circle_def, vec![HirPattern::Wildcard])],
                body: expr(12, HirExpressionKind::Block(block(vec![nota(13, 1)]))),
                span: span(),
            }],
            exhaustive: true,
        },
    );
    let hir = HirModule {
        items: vec![enum_item],
        entry: Some(block(vec![stmt(14, discerne)])),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit variant discerne")
        .code;
    assert!(code.contains("switch any(0).(type) {"), "{code}");
    assert!(!code.contains("c0 :="), "{code}");
}

#[test]
fn failable_sink_into_in_non_failable_frame_aborts_instead_of_returning_err() {
    use radix_hir::{
        DefId, HirConst, HirFunction, HirId, HirItem, HirItemKind, HirMethod, HirModule, HirParam,
        HirParamMode, HirReceiver, HirStruct,
    };
    use radix_syntax::CallablePosture;
    let mut interner = statement_interner();
    let mut types = TypeTable::new();
    let echo = interner.intern("Echo");
    let sink_name = interner.intern("sink");
    let item_name = interner.intern("item");
    let out_name = interner.intern("OUT");
    let echo_def = DefId(10);
    let sink_def = DefId(11);
    let out_def = DefId(12);
    let echo_ty = types.intern(radix_types::Type::Struct(echo_def));
    let str_ty = types.intern(radix_types::Type::Primitive(radix_types::Primitive::String));
    let void_ty = types.intern(radix_types::Type::Primitive(radix_types::Primitive::Void));

    let echo_struct = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: echo_def,
        kind: HirItemKind::Struct(HirStruct {
            name: echo,
            type_params: Vec::new(),
            fields: Vec::new(),
            methods: vec![HirMethod {
                def_id: sink_def,
                annotations: Vec::new(),
                receiver: HirReceiver::Ref,
                func: HirFunction {
                    name: sink_name,
                    type_params: Vec::new(),
                    params: vec![HirParam {
                        def_id: DefId(13),
                        name: item_name,
                        ty: str_ty,
                        mode: HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span: span(),
                    }],
                    cli_args: None,
                    ret_ty: Some(void_ty),
                    err_ty: Some(str_ty),
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    is_generator: false,
                    is_kernel: false,
                    is_arena: false,
                    test: None,
                    field_walk_template: false,
                    field_walk_instance: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                    body: Some(block(Vec::new())),
                },
                span: span(),
            }],
            implements: Vec::new(),
        }),
        span: span(),
    };
    let mut sink_ref = expr(20, HirExpressionKind::Path(out_def));
    sink_ref.ty = Some(echo_ty);
    let mut item_expr = expr(
        21,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("hi"))),
    );
    item_expr.ty = Some(str_ty);
    let sink_into = expr(
        22,
        HirExpressionKind::SinkInto {
            sink: Box::new(sink_ref),
            item: Box::new(item_expr),
        },
    );
    let mut out_init = expr(23, HirExpressionKind::Literal(HirLiteral::Nil));
    out_init.ty = Some(echo_ty);
    let out_const = HirItem {
        annotations: Vec::new(),
        id: HirId(4),
        def_id: out_def,
        kind: HirItemKind::Constant(HirConst {
            name: out_name,
            ty: Some(echo_ty),
            value: out_init,
            mutable: false,
            is_await: false,
            statica: None,
        }),
        span: span(),
    };
    let hir = HirModule {
        items: vec![echo_struct, out_const],
        entry: Some(block(vec![stmt(24, sink_into)])),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit sink-into in main")
        .code;
    assert!(
        code.contains("panic(rt.TrapFailUnhandled(err.Error()))"),
        "{code}"
    );
    assert!(!code.contains("return err"), "{code}");
}

#[test]
fn mixed_wildcard_and_bound_variant_arms_blank_use_case_var_in_wildcard_arm() {
    use radix_hir::{
        DefId, HirEnum, HirId, HirItem, HirItemKind, HirMatchArm, HirModule, HirPattern,
        HirVariant, HirVariantField,
    };
    let mut interner = statement_interner();
    let mut types = TypeTable::new();
    let shape = interner.intern("Shape");
    let circle = interner.intern("Circle");
    let rect = interner.intern("Rect");
    let r = interner.intern("r");
    let w = interner.intern("w");
    let shape_def = DefId(30);
    let circle_def = DefId(31);
    let rect_def = DefId(32);
    let shape_ty = types.intern(radix_types::Type::Enum(shape_def));
    let int_ty = types.intern(radix_types::Type::Primitive(radix_types::Primitive::Int));

    let enum_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: shape_def,
        kind: HirItemKind::Enum(HirEnum {
            name: shape,
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants: vec![
                HirVariant {
                    def_id: circle_def,
                    name: circle,
                    fields: vec![HirVariantField {
                        name: r,
                        ty: int_ty,
                        span: span(),
                    }],
                    span: span(),
                },
                HirVariant {
                    def_id: rect_def,
                    name: rect,
                    fields: vec![HirVariantField {
                        name: w,
                        ty: int_ty,
                        span: span(),
                    }],
                    span: span(),
                },
            ],
        }),
        span: span(),
    };
    let mut scrutinee = expr(10, HirExpressionKind::Literal(HirLiteral::Int(0)));
    scrutinee.ty = Some(shape_ty);
    let discerne = expr(
        11,
        HirExpressionKind::Match {
            scrutinees: vec![scrutinee],
            arms: vec![
                HirMatchArm {
                    patterns: vec![HirPattern::Variant(circle_def, vec![HirPattern::Wildcard])],
                    body: expr(12, HirExpressionKind::Block(block(vec![nota(13, 1)]))),
                    span: span(),
                },
                HirMatchArm {
                    patterns: vec![HirPattern::Variant(
                        rect_def,
                        vec![HirPattern::Binding(DefId(33), w)],
                    )],
                    body: expr(14, HirExpressionKind::Block(block(vec![nota(15, 2)]))),
                    span: span(),
                },
            ],
            exhaustive: true,
        },
    );
    let hir = HirModule {
        items: vec![enum_item],
        entry: Some(block(vec![stmt(16, discerne)])),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let code = GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("emit mixed variant discerne")
        .code;
    assert!(code.contains("switch c0 := any(0).(type) {"), "{code}");
    assert!(
        code.contains("case Circle:\n            _ = c0\n"),
        "{code}"
    );
}
