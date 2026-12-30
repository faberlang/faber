//! Parity tests confirming Rust emission through [`ForGuardView`] matches
//! [`materialize_for_guards`] across `while`/`until`, prelude, filter,
//! handled (`cape`), and deeply nested guarded loop combinations.

use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::for_guards::materialize_for_guards;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirForMode, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirLoopGuard, HirLoopGuardPolarity,
    HirModule, HirRangeKind, HirRangeStepFact, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, TypeId, TypeTable};

use crate::expr::{ExprEmitPolicy, ExprEmitter, generate_block_with_emitter, generate_expr};
use crate::module::RustCodegen;

fn hir_with_expr(fn_name: Symbol, expr: HirExpression) -> HirModule {
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(9000),
            def_id: DefId(9001),
            kind: HirItemKind::Function(Box::new(HirFunction {
                cli_args: None,
                name: fn_name,
                type_params: Vec::new(),
                params: Vec::new(),
                ret_ty: None,
                err_ty: None,
                body: Some(HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(9002),
                        kind: HirStatementKind::Expr(expr),
                        span: Span::new(0, 0),
                    }],
                    None,
                    Span::new(0, 0),
                )),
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
            })),
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn int_lit(id: u32, value: u64, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn path_expr(id: u32, def_id: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(def_id)),
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn cmp_expr(
    id: u32,
    op: HirBinOp,
    lhs: HirExpression,
    rhs: HirExpression,
    bool_ty: TypeId,
) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        ty: Some(bool_ty),
        span: Span::new(0, 0),
    }
}

fn range_expr(id: u32, end: u64, int_ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Range {
            start: Box::new(int_lit(id + 1, 0, int_ty)),
            end: Box::new(int_lit(id + 2, end, int_ty)),
            step: None,
            step_fact: HirRangeStepFact::Unknown,
            kind: HirRangeKind::Exclusive,
            descending: false,
            implied_start: false,
        },
        ty: None,
        span: Span::new(0, 0),
    }
}

fn local_stmt(id: u32, def_id: u32, name: Symbol, init: HirExpression, ty: TypeId) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def_id),
            name,
            ty: Some(ty),
            mutable: false,
            size: radix_hir::HirLocalSize::None,
            is_await: false,
            await_store: None,
            runtime_provided: false,
            init: Some(init),
        }),
        span: Span::new(0, 0),
    }
}

#[test]
fn for_guard_view_matches_materialized_rust_output() {
    let mut interner = Interner::new();
    let fn_name = interner.intern("check_guards");
    let i_name = interner.intern("i");
    let p_name = interner.intern("p");
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);

    let while_guard = HirLoopGuard {
        polarity: HirLoopGuardPolarity::While,
        cond: Box::new(cmp_expr(
            50,
            HirBinOp::Lt,
            path_expr(51, 10, int_ty),
            int_lit(52, 8, int_ty),
            bool_ty,
        )),
    };
    let until_guard = HirLoopGuard {
        polarity: HirLoopGuardPolarity::Until,
        cond: Box::new(cmp_expr(
            60,
            HirBinOp::Gt,
            path_expr(61, 10, int_ty),
            int_lit(62, 5, int_ty),
            bool_ty,
        )),
    };
    let filter_expr = cmp_expr(
        70,
        HirBinOp::NotEq,
        path_expr(71, 10, int_ty),
        int_lit(72, 3, int_ty),
        bool_ty,
    );

    for prelude_len in [0usize, 1] {
        for guard in [None, Some(&while_guard), Some(&until_guard)] {
            for filter in [None, Some(&filter_expr)] {
                let mut stmts = Vec::new();
                if prelude_len == 1 {
                    stmts.push(local_stmt(
                        20,
                        11,
                        p_name,
                        path_expr(21, 10, int_ty),
                        int_ty,
                    ));
                }
                stmts.push(HirStatement {
                    id: HirId(30),
                    kind: HirStatementKind::Expr(path_expr(31, 10, int_ty)),
                    span: Span::new(0, 0),
                });
                let body = HirBlock::simple(stmts, None, Span::new(0, 0));
                let loop_expr = HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::For {
                        mode: HirForMode::Range,
                        coordinates: Vec::new(),
                        binding: DefId(10),
                        binding_name: i_name,
                        binding_ty: Some(int_ty),
                        mutable: false,
                        filum: None,
                        iter: Box::new(range_expr(2, 10, int_ty)),
                        guard_prelude_len: prelude_len,
                        guard: guard.cloned(),
                        filter: filter.cloned().map(Box::new),
                        body: body.clone(),
                    },
                    ty: Some(void_ty),
                    span: Span::new(0, 0),
                };

                let hir = hir_with_expr(fn_name, loop_expr.clone());
                let codegen = RustCodegen::new_with_types(&hir, &interner, &types);

                let mut view_writer = CodeWriter::new();
                generate_expr(
                    &codegen,
                    &loop_expr,
                    &types,
                    &mut view_writer,
                    false,
                    false,
                    false,
                )
                .expect("emit guarded loop via ForGuardView");
                let view_out = view_writer.finish();
                let header_end =
                    view_out.find("s0..e0 } ").expect("range header") + "s0..e0 } ".len();
                let view_body = &view_out[header_end..];

                let mat = materialize_for_guards(&body, prelude_len, guard, filter, Some(void_ty));
                let mut mat_writer = CodeWriter::new();
                let mut emitter = ExprEmitter::new(
                    &codegen,
                    &types,
                    &mut mat_writer,
                    ExprEmitPolicy::new(false, false, false),
                );
                generate_block_with_emitter(&mut emitter, mat.as_ref())
                    .expect("emit materialized guard block");
                let mat_out = mat_writer.finish();

                assert_eq!(
                    view_body, mat_out,
                    "mismatch for prelude_len={prelude_len}, guard={guard:?}, filter={filter:?}"
                );
                if let Some(g) = guard {
                    match g.polarity {
                        HirLoopGuardPolarity::While => {
                            assert!(view_body.contains("if !(l_i < 8)"), "got:\n{view_body}")
                        }
                        HirLoopGuardPolarity::Until => {
                            assert!(view_body.contains("if l_i > 5"), "got:\n{view_body}")
                        }
                    }
                }
                if filter.is_some() {
                    assert!(view_body.contains("if l_i != 3"), "got:\n{view_body}");
                }
                if prelude_len == 1 {
                    let p_pos = view_body
                        .find("let ")
                        .unwrap_or_else(|| panic!("prelude binding missing:\n{view_body}"));
                    if let Some(if_pos) = view_body.find("if ") {
                        assert!(p_pos < if_pos, "prelude must run before guard/filter");
                    }
                }
            }
        }
    }
}

#[test]
fn nested_guarded_for_loops_emit_expected_structure() {
    let mut interner = Interner::new();
    let fn_name = interner.intern("nested_guards");
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);

    let build_nested = |depth: usize, interner: &mut Interner| -> HirExpression {
        let mut body = HirBlock::simple(
            vec![HirStatement {
                id: HirId(9000 - 10),
                kind: HirStatementKind::Expr(int_lit(9000 - 9, 42, int_ty)),
                span: Span::new(0, 0),
            }],
            None,
            Span::new(0, 0),
        );
        for level in (0..depth).rev() {
            let base = ((level + 1) as u32) * 100;
            let binder_def = base + 1;
            let prelude_def = base + 2;
            let binder_sym = interner.intern(&format!("i{level}"));
            let prelude_sym = interner.intern(&format!("p{level}"));
            let polarity = if level % 2 == 0 {
                HirLoopGuardPolarity::While
            } else {
                HirLoopGuardPolarity::Until
            };
            let guard = HirLoopGuard {
                polarity,
                cond: Box::new(cmp_expr(
                    base + 10,
                    HirBinOp::Lt,
                    path_expr(base + 11, prelude_def, int_ty),
                    int_lit(base + 12, (level + 5) as u64, int_ty),
                    bool_ty,
                )),
            };
            let filter = cmp_expr(
                base + 20,
                HirBinOp::NotEq,
                path_expr(base + 21, binder_def, int_ty),
                int_lit(base + 22, level as u64, int_ty),
                bool_ty,
            );
            let loop_body_stmts = if level == 0 {
                vec![
                    local_stmt(
                        base + 40,
                        prelude_def,
                        prelude_sym,
                        path_expr(base + 41, binder_def, int_ty),
                        int_ty,
                    ),
                    body.statements.pop().expect("leaf or inner"),
                ]
            } else {
                vec![
                    local_stmt(
                        base + 40,
                        prelude_def,
                        prelude_sym,
                        path_expr(base + 41, binder_def, int_ty),
                        int_ty,
                    ),
                    HirStatement {
                        id: HirId(base + 50),
                        kind: HirStatementKind::Expr(
                            match body.statements.pop().expect("inner").kind {
                                HirStatementKind::Expr(e) => e,
                                _ => unreachable!(),
                            },
                        ),
                        span: Span::new(0, 0),
                    },
                ]
            };
            let loop_expr = HirExpression {
                id: HirId(base),
                kind: HirExpressionKind::For {
                    mode: HirForMode::Range,
                    coordinates: Vec::new(),
                    binding: DefId(binder_def),
                    binding_name: binder_sym,
                    binding_ty: Some(int_ty),
                    mutable: false,
                    filum: None,
                    iter: Box::new(range_expr(base + 30, 10, int_ty)),
                    guard_prelude_len: 1,
                    guard: Some(guard),
                    filter: Some(Box::new(filter)),
                    body: HirBlock::simple(loop_body_stmts, None, Span::new(0, 0)),
                },
                ty: Some(void_ty),
                span: Span::new(0, 0),
            };
            body = HirBlock::simple(
                vec![HirStatement {
                    id: HirId(base + 60),
                    kind: HirStatementKind::Expr(loop_expr),
                    span: Span::new(0, 0),
                }],
                None,
                Span::new(0, 0),
            );
        }
        match body.statements.pop().expect("outer loop").kind {
            HirStatementKind::Expr(expr) => expr,
            _ => unreachable!(),
        }
    };

    for depth in [3usize, 6] {
        let loop_expr = build_nested(depth, &mut interner);
        let hir = hir_with_expr(fn_name, loop_expr.clone());
        let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
        let mut writer = CodeWriter::new();
        generate_expr(
            &codegen,
            &loop_expr,
            &types,
            &mut writer,
            false,
            false,
            false,
        )
        .expect("emit nested guarded loop");
        let out = writer.finish();
        assert_eq!(out.matches("for l_i").count(), depth, "got:\n{out}");
        assert_eq!(out.matches("break;").count(), depth, "got:\n{out}");
        assert!(out.contains("if !(l_p"), "got:\n{out}");
        assert!(out.contains("if l_p"), "got:\n{out}");
        assert_eq!(out.matches("if l_i").count(), depth, "got:\n{out}");
    }
}

#[test]
fn handled_guarded_for_loop_preserves_guard_and_filter() {
    let mut interner = Interner::new();
    let fn_name = interner.intern("handled_guard");
    let i_name = interner.intern("i");
    let err_name = interner.intern("e");
    let types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let void_ty = types.primitive(Primitive::Void);

    let loop_expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            binding: DefId(10),
            binding_name: i_name,
            binding_ty: Some(int_ty),
            mutable: false,
            filum: None,
            iter: Box::new(range_expr(2, 10, int_ty)),
            guard_prelude_len: 0,
            guard: Some(HirLoopGuard {
                polarity: HirLoopGuardPolarity::While,
                cond: Box::new(cmp_expr(
                    20,
                    HirBinOp::Lt,
                    path_expr(21, 10, int_ty),
                    int_lit(22, 5, int_ty),
                    bool_ty,
                )),
            }),
            filter: Some(Box::new(cmp_expr(
                30,
                HirBinOp::NotEq,
                path_expr(31, 10, int_ty),
                int_lit(32, 2, int_ty),
                bool_ty,
            ))),
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(40),
                    kind: HirStatementKind::Expr(path_expr(41, 10, int_ty)),
                    span: Span::new(0, 0),
                }],
                None,
                Span::new(0, 0),
            ),
        },
        ty: Some(void_ty),
        span: Span::new(0, 0),
    };
    let handled = HirExpression {
        id: HirId(50),
        kind: HirExpressionKind::Handled {
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(51),
                    kind: HirStatementKind::Expr(loop_expr),
                    span: Span::new(0, 0),
                }],
                None,
                Span::new(0, 0),
            ),
            catch: Box::new(HirCatch {
                binding_def_id: DefId(60),
                binding_name: err_name,
                binding_ty: Some(types.primitive(Primitive::String)),
                body: HirBlock::simple(Vec::new(), None, Span::new(0, 0)),
                span: Span::new(0, 0),
            }),
        },
        ty: Some(void_ty),
        span: Span::new(0, 0),
    };

    let hir = hir_with_expr(fn_name, handled.clone());
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &handled, &types, &mut writer, false, false, false)
        .expect("emit handled guarded loop");
    let out = writer.finish();
    let guard_pos = out
        .find("if !(l_i < 5)")
        .unwrap_or_else(|| panic!("while guard in handled loop:\n{out}"));
    let filter_pos = out
        .find("if l_i != 2")
        .unwrap_or_else(|| panic!("filter in handled loop:\n{out}"));
    assert!(
        guard_pos < filter_pos,
        "guard must run before filter: {out}"
    );
    assert!(
        out.contains("break 'fac_loop;"),
        "guard must break handled loop: {out}"
    );

    // Also assert byte-for-byte parity with emitting the materialized block
    // through generate_handled_loop_body_with_emitter.
    let HirExpressionKind::Handled {
        body: handled_body,
        catch,
    } = &handled.kind
    else {
        unreachable!();
    };
    let HirStatementKind::Expr(HirExpression {
        kind:
            HirExpressionKind::For {
                guard_prelude_len,
                guard,
                filter,
                body,
                ..
            },
        ty,
        ..
    }) = &handled_body.statements[0].kind
    else {
        unreachable!();
    };
    let mat = materialize_for_guards(
        body,
        *guard_prelude_len,
        guard.as_ref(),
        filter.as_deref(),
        *ty,
    );
    let mut mat_writer = CodeWriter::new();
    let mut mat_emitter = ExprEmitter::new(
        &codegen,
        &types,
        &mut mat_writer,
        ExprEmitPolicy::new(false, false, false).with_loop_break_label(Some("fac_loop")),
    );
    crate::expr::generate_handled_loop_body_with_emitter(&mut mat_emitter, mat.as_ref(), catch)
        .expect("emit materialized handled body");
    let mat_out = mat_writer.finish();
    let view_inner = out
        .split_once('\n')
        .expect("header newline")
        .1
        .lines()
        .map(|line| line.strip_prefix("    ").unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        view_inner.starts_with(&mat_out),
        "view output should match exact materialized handled body.\nview:\n{view_inner}\nmat:\n{mat_out}"
    );
}
