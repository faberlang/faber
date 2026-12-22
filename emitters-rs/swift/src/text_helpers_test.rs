//! Tests for shared Unicode-scalar text helpers and `CallDefault` (`⊥`)
//! effect-marker emission (`faberlang/faber#152`).

use crate::{OutputMode, RuntimeHelpers, RuntimeTextHelpers, SwiftCodegen, SwiftNeeds};
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirLiteral, HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn arg(e: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        expr: e,
        spread: false,
        marker: None,
        span: Span::new(0, 1),
    }
}

fn block_expr(e: HirExpression) -> HirBlock {
    HirBlock {
        discipline: Default::default(),
        statements: Vec::new(),
        expr: Some(Box::new(e)),
        breakable: None,
        end: None,
        span: Span::new(0, 1),
    }
}

fn emit_module_with_entry(
    entry_expr: HirExpression,
    extra_items: Vec<HirItem>,
    types: &TypeTable,
    interner: &Interner,
) -> crate::SwiftOutput {
    let module = HirModule {
        items: extra_items,
        entry: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![HirStatement {
                id: HirId(900),
                kind: HirStatementKind::Expr(entry_expr),
                span: Span::new(0, 1),
            }],
            expr: None,
            breakable: None,
            end: None,
            span: Span::new(0, 1),
        }),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(&module, types, interner);
    codegen
        .generate(&module, types, interner)
        .expect("module emits")
}

#[test]
fn non_throwing_text_intrinsics_use_private_scalar_helpers_without_array_or_runtime() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let bool_ty = types.primitive(Primitive::Bool);
    let int_ty = types.primitive(Primitive::Int);
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let char_ty = types.bounded_textus(one);
    let opt_char_ty = types.option(char_ty);
    let list_text_ty = types.intern(Type::Array(text_ty));

    let hello = interner.intern("  Héllo ΟΣ  ");
    let needle = interner.intern("ll");
    let comma = interner.intern(",");
    let repl = interner.intern("X");

    let cases: [(&str, &str, Vec<HirCallArg>, TypeId); 6] = [
        (
            "continet",
            "faberTextContains",
            vec![arg(expr(
                20,
                HirExpressionKind::Literal(HirLiteral::String(needle)),
                Some(text_ty),
            ))],
            bool_ty,
        ),
        (
            "accipe",
            "faberTextGet",
            vec![arg(expr(
                21,
                HirExpressionKind::Literal(HirLiteral::Int(1)),
                Some(int_ty),
            ))],
            opt_char_ty,
        ),
        ("minuscula", "faberTextLowercase", vec![], text_ty),
        ("recide", "faberTextTrim", vec![], text_ty),
        (
            "divide",
            "faberTextSplit",
            vec![arg(expr(
                22,
                HirExpressionKind::Literal(HirLiteral::String(comma)),
                Some(text_ty),
            ))],
            list_text_ty,
        ),
        (
            "muta",
            "faberTextReplace",
            vec![
                arg(expr(
                    23,
                    HirExpressionKind::Literal(HirLiteral::String(needle)),
                    Some(text_ty),
                )),
                arg(expr(
                    24,
                    HirExpressionKind::Literal(HirLiteral::String(repl)),
                    Some(text_ty),
                )),
            ],
            text_ty,
        ),
    ];

    for (method_name, helper_name, args, ret_ty) in cases {
        let method_sym = interner.intern(method_name);
        let call = expr(
            10,
            HirExpressionKind::MethodCall(
                Box::new(expr(
                    11,
                    HirExpressionKind::Literal(HirLiteral::String(hello)),
                    Some(text_ty),
                )),
                method_sym,
                Vec::new(),
                args,
                None,
            ),
            Some(ret_ty),
        );
        let out = emit_module_with_entry(call, Vec::new(), &types, &interner);
        assert!(
            out.code.contains(&format!("private func {helper_name}(")),
            "{method_name} must emit private helper {helper_name}:\n{}",
            out.code
        );
        assert!(
            out.code.contains(&format!("{helper_name}(")),
            "{method_name} must call {helper_name}:\n{}",
            out.code
        );
        assert!(
            !out.code.contains("Array("),
            "{method_name} must not copy scalars into Array:\n{}",
            out.code
        );
        assert!(
            !out.code.contains("import FaberRuntime"),
            "non-throwing {method_name} must not require FaberRuntime:\n{}",
            out.code
        );
        assert!(
            !out.code.contains("faberTextSlice"),
            "unrelated helper faberTextSlice must not be emitted for {method_name}:\n{}",
            out.code
        );
    }
}

#[test]
fn text_slice_call_default_emits_single_try_question_and_no_array_copy() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);

    let hello = interner.intern("héllo");
    let empty = interner.intern("");
    let slice_sym = interner.intern("sectio");

    let slice_call = expr(
        10,
        HirExpressionKind::MethodCall(
            Box::new(expr(
                11,
                HirExpressionKind::Literal(HirLiteral::String(hello)),
                Some(text_ty),
            )),
            slice_sym,
            Vec::new(),
            vec![
                arg(expr(
                    12,
                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                    Some(int_ty),
                )),
                arg(expr(
                    13,
                    HirExpressionKind::Literal(HirLiteral::Int(4)),
                    Some(int_ty),
                )),
            ],
            None,
        ),
        Some(text_ty),
    );
    let call_default = expr(
        1,
        HirExpressionKind::CallDefault {
            body: Box::new(block_expr(slice_call)),
            default: Box::new(expr(
                14,
                HirExpressionKind::Literal(HirLiteral::String(empty)),
                Some(text_ty),
            )),
            err_ty: None,
        },
        Some(text_ty),
    );

    let out = emit_module_with_entry(call_default, Vec::new(), &types, &interner);
    assert!(
        out.code.contains("private func faberTextSlice("),
        "slice helper missing:\n{}",
        out.code
    );
    assert!(
        out.code.contains("import FaberRuntime"),
        "slice must import FaberRuntime:\n{}",
        out.code
    );
    assert!(
        out.code
            .contains("((try? faberTextSlice(\"héllo\", 1, 4)) ?? \"\")"),
        "slice CallDefault must emit a single try? without try? try?:\n{}",
        out.code
    );
    assert!(
        !out.code.contains("try? try"),
        "redundant try? try:\n{}",
        out.code
    );
    assert!(
        !out.code.contains("Array("),
        "must not copy scalars into Array:\n{}",
        out.code
    );
}

#[test]
fn failable_call_default_in_main_and_nested_defaults_emit_no_redundant_try_or_try_bang() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let text_ty = types.primitive(Primitive::String);

    let outer_sym = interner.intern("outer");
    let inner_sym = interner.intern("inner");
    let x_sym = interner.intern("x");
    let outer_def = DefId(100);
    let inner_def = DefId(101);
    let x_def = DefId(102);

    let make_fn = |id: u32, def: DefId, name: radix_lexer::Symbol, with_param: bool| HirItem {
        id: HirId(id),
        def_id: def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: Vec::new(),
            params: if with_param {
                vec![HirParam {
                    def_id: x_def,
                    name: x_sym,
                    ty: int_ty,
                    mode: HirParamMode::Owned,
                    default: None,
                    optional: false,
                    sponte: false,
                    span: Span::new(0, 1),
                }]
            } else {
                Vec::new()
            },
            cli_args: None,
            ret_ty: Some(int_ty),
            err_ty: Some(text_ty),
            body: Some(HirBlock {
                discipline: Default::default(),
                statements: vec![HirStatement {
                    id: HirId(id + 10),
                    kind: HirStatementKind::Return(Some(expr(
                        id + 11,
                        HirExpressionKind::Literal(HirLiteral::Int(1)),
                        Some(int_ty),
                    ))),
                    span: Span::new(0, 1),
                }],
                expr: None,
                breakable: None,
                end: None,
                span: Span::new(0, 1),
            }),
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
        annotations: Vec::new(),
        span: Span::new(0, 1),
    };

    // outer(inner() ⊥ 0) ⊥ 9 in `main`
    let inner_default = expr(
        20,
        HirExpressionKind::CallDefault {
            body: Box::new(block_expr(expr(
                21,
                HirExpressionKind::Call(
                    Box::new(expr(22, HirExpressionKind::Path(inner_def), None)),
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
                Some(int_ty),
            ))),
            default: Box::new(expr(
                23,
                HirExpressionKind::Literal(HirLiteral::Int(0)),
                Some(int_ty),
            )),
            err_ty: None,
        },
        Some(int_ty),
    );
    let outer_call = expr(
        30,
        HirExpressionKind::Call(
            Box::new(expr(31, HirExpressionKind::Path(outer_def), None)),
            Vec::new(),
            vec![arg(inner_default)],
            None,
        ),
        Some(int_ty),
    );
    let outer_default = expr(
        40,
        HirExpressionKind::CallDefault {
            body: Box::new(block_expr(outer_call)),
            default: Box::new(expr(
                41,
                HirExpressionKind::Literal(HirLiteral::Int(9)),
                Some(int_ty),
            )),
            err_ty: None,
        },
        Some(int_ty),
    );

    let out = emit_module_with_entry(
        outer_default,
        vec![
            make_fn(1, outer_def, outer_sym, true),
            make_fn(2, inner_def, inner_sym, false),
        ],
        &types,
        &interner,
    );
    assert!(
        out.code
            .contains("((try? outer(x: ((try? inner()) ?? 0))) ?? 9)"),
        "nested CallDefault in main must emit single try? per default and no faberTryBang:\n{}",
        out.code
    );
    assert!(
        !out.code.contains("try? try"),
        "redundant try? try:\n{}",
        out.code
    );
    assert!(
        !out.code.contains("faberTryBang"),
        "handled CallDefault in main must not wrap in faberTryBang:\n{}",
        out.code
    );
}

#[test]
fn text_helper_seed_flows_from_package_member_to_entry() {
    let interner = Interner::new();
    let types = TypeTable::new();
    let empty_module = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let mut seed = RuntimeHelpers::default();
    seed.text = RuntimeTextHelpers {
        uses_trim: true,
        uses_lowercase: true,
        ..RuntimeTextHelpers::default()
    };

    let mut codegen = SwiftCodegen::new(&empty_module, &types, &interner);
    codegen.set_output_mode(OutputMode::Library, Some("Demo"));
    codegen.set_runtime_helper_seed(&SwiftNeeds::default(), seed);
    let out = codegen
        .generate(&empty_module, &types, &interner)
        .expect("seeded library emits");

    assert!(
        out.code.contains("private func faberTextTrim("),
        "{}",
        out.code
    );
    assert!(
        out.code.contains("private func faberTextLowercase("),
        "{}",
        out.code
    );
    assert!(!out.code.contains("faberTextSplit"), "{}", out.code);
    assert!(out.runtime_helpers.text.uses_trim);
    assert!(out.runtime_helpers.text.uses_lowercase);
    assert!(!out.runtime_helpers.text.uses_split);
}
