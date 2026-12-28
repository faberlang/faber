//! Statement blocks stay plain. Value wrappers route supported jumps and
//! refuse jumps whose destination cannot be represented.
//!
//! The end-to-end proof is the `corpus/behavior/bare-block` case; these tests
//! pin the emitter's shape and its named refusal directly on HIR.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use crate::stmt::write_expr_stmt;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirBreakableKind, HirCatch, HirExpression, HirExpressionKind, HirForMode, HirId,
    HirLiteral, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{DefId, Primitive, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn stmt(id: u32, kind: HirStatementKind) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind,
        span: span(),
    }
}

fn int(value: u64, ty: TypeId) -> HirExpression {
    expr(
        2,
        HirExpressionKind::Literal(HirLiteral::Int(value)),
        Some(ty),
    )
}

fn block(
    id: u32,
    statements: Vec<HirStatement>,
    tail: Option<HirExpression>,
    breakable: Option<HirBreakableKind>,
    ty: Option<TypeId>,
) -> HirExpression {
    let mut block = HirBlock::simple(statements, tail.map(Box::new), span());
    block.breakable = breakable;
    expr(id, HirExpressionKind::Block(block), ty)
}

fn for_loop(id: u32, binding_name: Symbol, body: HirBlock, ty: Option<TypeId>) -> HirExpression {
    expr(
        id,
        HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(99),
            binding_name,
            binding_ty: None,
            iter: Box::new(expr(id + 100, HirExpressionKind::Array(Vec::new()), None)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
            mutable: false,
        },
        ty,
    )
}

fn empty_program() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn with_codegen<R>(
    types: &TypeTable,
    interner: &Interner,
    emit: impl FnOnce(&TsCodegen<'_>) -> R,
) -> R {
    let program = empty_program();
    let codegen = TsCodegen::new(&program, types, interner);
    emit(&codegen)
}

#[test]
fn statement_block_emits_plain_braces_not_an_iife() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let numerus = types.primitive(Primitive::Int);
    let plain = block(
        1,
        vec![stmt(3, HirStatementKind::Return(Some(int(7, numerus))))],
        None,
        None,
        None,
    );
    let code = with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        write_expr_stmt(codegen, &plain, &mut writer).expect("statement block emits");
        writer.finish()
    });
    assert!(
        !code.contains("(() =>"),
        "a statement block must not become a closure: {code}"
    );
    assert!(
        code.contains("return 7;"),
        "the redde acts on the enclosing function: {code}"
    );
}

#[test]
fn statement_breakable_block_emits_plain_braces() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let scoped = block(
        1,
        vec![stmt(3, HirStatementKind::Break(None))],
        None,
        Some(HirBreakableKind::Do),
        None,
    );
    let code = with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        write_expr_stmt(codegen, &scoped, &mut writer).expect("breakable statement block emits");
        writer.finish()
    });
    assert!(
        !code.contains("(() =>"),
        "a breakable statement block keeps its plain block: {code}"
    );
    assert!(code.contains("break;"), "{code}");
}

#[test]
fn closure_body_block_keeps_its_return_inside_the_iife() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let numerus = types.primitive(Primitive::Int);
    let body = block(
        2,
        vec![stmt(3, HirStatementKind::Return(Some(int(9, numerus))))],
        None,
        None,
        Some(numerus),
    );
    let closure = expr(
        1,
        HirExpressionKind::Closure(Vec::new(), Some(numerus), None, Box::new(body)),
        Some(numerus),
    );
    let code = with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        generate_expr(codegen, &closure, &mut writer).expect("closure body block still emits");
        writer.finish()
    });
    assert!(
        code.contains("(() =>") && code.contains("return 9;"),
        "the closure body's redde remains the closure's value: {code}"
    );
}

#[test]
fn value_block_refuses_return_without_a_destination() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let numerus = types.primitive(Primitive::Int);
    let value = block(
        1,
        vec![stmt(3, HirStatementKind::Return(Some(int(7, numerus))))],
        None,
        None,
        Some(numerus),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        let error = generate_expr(codegen, &value, &mut writer)
            .expect_err("a value block cannot swallow a function return");
        assert!(
            error.args.iter().any(|arg| {
                arg.name == "issue"
                    && arg.value == "ts_block_value_control_flow_unsupported_not_yet"
            }),
            "{error:?}"
        );
    });
}

#[test]
fn value_block_refuses_break_without_a_destination() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let vacuum = types.primitive(Primitive::Void);
    let value = block(
        1,
        vec![stmt(3, HirStatementKind::Break(None))],
        None,
        None,
        Some(vacuum),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        let error = generate_expr(codegen, &value, &mut writer)
            .expect_err("there is no destination for the break");
        assert!(
            error.args.iter().any(|arg| {
                arg.name == "issue"
                    && arg.value == "ts_block_value_control_flow_unsupported_not_yet"
            }),
            "{error:?}"
        );
    });
}

#[test]
fn value_do_block_owns_its_break() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let value = block(
        1,
        vec![stmt(3, HirStatementKind::Break(None))],
        None,
        Some(HirBreakableKind::Do),
        Some(types.primitive(Primitive::Void)),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        generate_expr(codegen, &value, &mut writer).expect("the do scope owns its break");
        let code = writer.finish();
        assert!(
            code.contains("while (true)") && code.contains("break;"),
            "{code}"
        );
        assert!(!code.contains("catch"), "{code}");
    });
}

#[test]
fn value_block_keeps_a_break_inside_its_nested_loop() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let item = interner.intern("x");
    let vacuum = types.primitive(Primitive::Void);
    let loop_body = HirBlock::simple(vec![stmt(4, HirStatementKind::Break(None))], None, span());
    let value = block(
        1,
        vec![stmt(
            3,
            HirStatementKind::Expr(for_loop(5, item, loop_body, Some(vacuum))),
        )],
        None,
        None,
        Some(vacuum),
    );
    let code = with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        generate_expr(codegen, &value, &mut writer)
            .expect("a nested loop owns its break, so the block still emits");
        writer.finish()
    });
    assert!(code.contains("break;"), "{code}");
}

#[test]
fn value_conditional_arm_refuses_return_without_a_destination() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let numerus = types.primitive(Primitive::Int);
    let bivalens = types.primitive(Primitive::Bool);
    let then_block = HirBlock::simple(
        vec![stmt(3, HirStatementKind::Return(Some(int(7, numerus))))],
        None,
        span(),
    );
    let else_block = HirBlock::simple(Vec::new(), Some(Box::new(int(8, numerus))), span());
    let conditional = expr(
        1,
        HirExpressionKind::If {
            cond: Box::new(expr(
                4,
                HirExpressionKind::Literal(HirLiteral::Bool(true)),
                Some(bivalens),
            )),
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        },
        Some(numerus),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        let error = generate_expr(codegen, &conditional, &mut writer)
            .expect_err("an arm IIFE cannot swallow an enclosing return");
        assert!(
            error.args.iter().any(|arg| {
                arg.name == "issue"
                    && arg.value == "ts_block_value_control_flow_unsupported_not_yet"
            }),
            "{error:?}"
        );
    });
}

#[test]
fn value_block_refuses_continue_without_a_destination() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let vacuum = types.primitive(Primitive::Void);
    let value = block(
        1,
        vec![stmt(3, HirStatementKind::Continue(None))],
        None,
        None,
        Some(vacuum),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        let error = generate_expr(codegen, &value, &mut writer)
            .expect_err("a continue cannot cross the IIFE");
        assert!(
            error.args.iter().any(|arg| {
                arg.name == "issue"
                    && arg.value == "ts_block_value_control_flow_unsupported_not_yet"
            }),
            "{error:?}"
        );
    });
}

#[test]
fn decimal_conditional_arm_refuses_a_return_that_would_leave_the_wrapper() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let decimal = types.primitive(Primitive::Decimal);
    let bivalens = types.primitive(Primitive::Bool);
    let decimal_literal = |id: u32, value: f64| {
        expr(
            id,
            HirExpressionKind::Literal(HirLiteral::Float(value)),
            Some(decimal),
        )
    };
    let decimal_tail = |id: u32| {
        expr(
            id,
            HirExpressionKind::Binary(
                radix_hir::HirBinOp::Add,
                Box::new(decimal_literal(id + 1, 1.0)),
                Box::new(decimal_literal(id + 2, 0.5)),
            ),
            Some(decimal),
        )
    };
    let then_block = HirBlock::simple(
        vec![stmt(
            3,
            HirStatementKind::Return(Some(decimal_literal(4, 1.0))),
        )],
        Some(Box::new(decimal_tail(5))),
        span(),
    );
    let else_block = HirBlock::simple(Vec::new(), Some(Box::new(decimal_tail(8))), span());
    let conditional = expr(
        1,
        HirExpressionKind::If {
            cond: Box::new(expr(
                10,
                HirExpressionKind::Literal(HirLiteral::Bool(true)),
                Some(bivalens),
            )),
            then_block,
            then_catch: None,
            else_block: Some(else_block),
        },
        Some(decimal),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        let error = crate::expr::write_decimal_operand(codegen, &conditional, &mut writer)
            .expect_err("a decimal arm IIFE cannot swallow an enclosing return");
        assert!(
            error.args.iter().any(|arg| {
                arg.name == "issue"
                    && arg.value == "ts_block_value_control_flow_unsupported_not_yet"
            }),
            "{error:?}"
        );
    });
}

fn catch(interner: &mut Interner, body: HirBlock, types: &TypeTable) -> HirCatch {
    HirCatch {
        binding_def_id: DefId(99),
        binding_name: interner.intern("err"),
        binding_ty: Some(types.primitive(Primitive::String)),
        body,
        span: span(),
    }
}

#[test]
fn catching_and_handled_wrappers_refuse_escaping_control_flow() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let number = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let empty = || HirBlock::simple(Vec::new(), Some(Box::new(int(1, number))), span());
    let returning = || {
        HirBlock::simple(
            vec![stmt(3, HirStatementKind::Return(Some(int(7, number))))],
            Some(Box::new(int(1, number))),
            span(),
        )
    };
    let mut cases = Vec::new();
    for position in 0..3 {
        let handler = catch(
            &mut interner,
            if position == 1 { returning() } else { empty() },
            &types,
        );
        cases.push(expr(
            1,
            HirExpressionKind::If {
                cond: Box::new(expr(
                    4,
                    HirExpressionKind::Literal(HirLiteral::Bool(true)),
                    Some(boolean),
                )),
                then_block: if position == 0 { returning() } else { empty() },
                then_catch: Some(Box::new(handler)),
                else_block: Some(if position == 2 { returning() } else { empty() }),
            },
            Some(number),
        ));
    }
    for position in 0..2 {
        let handler = catch(
            &mut interner,
            if position == 1 { returning() } else { empty() },
            &types,
        );
        cases.push(expr(
            1,
            HirExpressionKind::Handled {
                body: if position == 0 { returning() } else { empty() },
                catch: Box::new(handler),
            },
            Some(number),
        ));
    }
    for value in cases {
        with_codegen(&types, &interner, |codegen| {
            let error = generate_expr(codegen, &value, &mut CodeWriter::new())
                .expect_err("wrapper must not swallow return");
            assert!(
                error.args.iter().any(|arg| arg.name == "issue"
                    && arg.value == "ts_block_value_control_flow_unsupported_not_yet"),
                "{error:?}"
            );
        });
    }
}

#[test]
fn catching_else_allows_nested_loop_break_and_closure_return() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let number = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let loop_body = HirBlock::simple(vec![stmt(4, HirStatementKind::Break(None))], None, span());
    let closure_body = block(
        7,
        vec![stmt(8, HirStatementKind::Return(Some(int(9, number))))],
        None,
        None,
        Some(number),
    );
    let closure = expr(
        6,
        HirExpressionKind::Closure(Vec::new(), Some(number), None, Box::new(closure_body)),
        Some(number),
    );
    let item = interner.intern("x");
    let else_block = HirBlock::simple(
        vec![
            stmt(
                3,
                HirStatementKind::Expr(for_loop(5, item, loop_body, None)),
            ),
            stmt(9, HirStatementKind::Expr(closure)),
        ],
        Some(Box::new(int(1, number))),
        span(),
    );
    let empty = || HirBlock::simple(Vec::new(), Some(Box::new(int(1, number))), span());
    let handler = catch(&mut interner, empty(), &types);
    let conditional = expr(
        1,
        HirExpressionKind::If {
            cond: Box::new(expr(
                2,
                HirExpressionKind::Literal(HirLiteral::Bool(true)),
                Some(boolean),
            )),
            then_block: empty(),
            then_catch: Some(Box::new(handler)),
            else_block: Some(else_block),
        },
        Some(number),
    );
    with_codegen(&types, &interner, |codegen| {
        let mut writer = CodeWriter::new();
        generate_expr(codegen, &conditional, &mut writer)
            .expect("nested loop and closure own their control flow");
        let code = writer.finish();
        assert!(
            code.contains("break;") && code.contains("return 9;"),
            "{code}"
        );
    });
}

#[test]
fn statement_handlers_refuse_jumps_out_of_their_wrapped_body() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let boolean = types.primitive(Primitive::Bool);
    for jump in [
        HirStatementKind::Break(None),
        HirStatementKind::Continue(None),
    ] {
        for conditional in [false, true] {
            let body = HirBlock::simple(vec![stmt(3, jump.clone())], None, span());
            let empty = HirBlock::simple(Vec::new(), None, span());
            let handler = catch(&mut interner, empty, &types);
            let kind = if conditional {
                HirExpressionKind::If {
                    cond: Box::new(expr(
                        2,
                        HirExpressionKind::Literal(HirLiteral::Bool(true)),
                        Some(boolean),
                    )),
                    then_block: body,
                    then_catch: Some(Box::new(handler)),
                    else_block: None,
                }
            } else {
                HirExpressionKind::Handled {
                    body,
                    catch: Box::new(handler),
                }
            };
            let value = expr(1, kind, None);
            with_codegen(&types, &interner, |codegen| {
                let error = write_expr_stmt(codegen, &value, &mut CodeWriter::new())
                    .expect_err("jump cannot cross handler wrapper");
                assert!(
                    error.args.iter().any(|arg| arg.name == "issue"
                        && arg.value == "ts_block_value_control_flow_unsupported_not_yet"),
                    "{error:?}"
                );
            });
        }
    }
}

#[test]
fn value_loop_refuses_function_return_but_keeps_loop_local_break() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let item = interner.intern("x");
    let number = types.primitive(Primitive::Int);
    let returning = for_loop(
        1,
        item,
        HirBlock::simple(
            vec![stmt(2, HirStatementKind::Return(Some(int(7, number))))],
            None,
            span(),
        ),
        None,
    );
    let breaking = for_loop(
        3,
        item,
        HirBlock::simple(vec![stmt(4, HirStatementKind::Break(None))], None, span()),
        None,
    );
    with_codegen(&types, &interner, |codegen| {
        let error = generate_expr(codegen, &returning, &mut CodeWriter::new())
            .expect_err("value loop cannot swallow function return");
        assert!(
            error.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "ts_block_value_control_flow_unsupported_not_yet"),
            "{error:?}"
        );
        let mut writer = CodeWriter::new();
        generate_expr(codegen, &breaking, &mut writer).expect("loop owns break");
        assert!(writer.finish().contains("break;"));
    });
}

#[test]
fn statement_handler_refuses_unrouted_continue_in_breakable_body() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let mut body = HirBlock::simple(
        vec![stmt(3, HirStatementKind::Continue(None))],
        None,
        span(),
    );
    body.breakable = Some(HirBreakableKind::Do);
    let handler = catch(
        &mut interner,
        HirBlock::simple(Vec::new(), None, span()),
        &types,
    );
    let value = expr(
        1,
        HirExpressionKind::Handled {
            body,
            catch: Box::new(handler),
        },
        None,
    );
    with_codegen(&types, &interner, |codegen| {
        let error = write_expr_stmt(codegen, &value, &mut CodeWriter::new())
            .expect_err("an unrouted continue must not cross the IIFE");
        assert!(
            error.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "ts_block_value_control_flow_unsupported_not_yet"),
            "{error:?}"
        );
    });
}

#[test]
fn reduction_return_scan_stops_only_at_the_term_body() {
    use radix_hir::{HirReductionLockstep, HirReductionOp};
    use radix_lexer::Symbol;

    let returning = || {
        block(
            10,
            vec![stmt(11, HirStatementKind::Return(None))],
            None,
            None,
            None,
        )
    };
    for site in 0..7 {
        let empty = || expr(12, HirExpressionKind::Empty, None);
        let term = HirBlock::simple(vec![stmt(13, HirStatementKind::Return(None))], None, span());
        let reduction = expr(
            1,
            HirExpressionKind::Reduction {
                op: HirReductionOp::Sum,
                source: Box::new(if site == 1 { returning() } else { empty() }),
                lockstep: vec![HirReductionLockstep {
                    source: if site == 2 { returning() } else { empty() },
                    binding: (DefId(1), Symbol(1)),
                    raw_binding: None,
                }],
                coordinates: Vec::new(),
                walk_coordinates: Vec::new(),
                group: (site == 3).then(|| Box::new(returning())),
                filum: None,
                binding: None,
                filter: (site == 4).then(|| Box::new(returning())),
                body: Some(term),
                identity: (site == 5).then(|| Box::new(returning())),
                mutable: false,
                prelude: if site == 6 {
                    vec![stmt(14, HirStatementKind::Return(None))]
                } else {
                    Vec::new()
                },
                raw_binding: None,
            },
            None,
        );
        let enclosing = HirBlock::simple(Vec::new(), Some(Box::new(reduction)), span());
        assert_eq!(
            crate::stmt::block_contains_return_outside_closure(&enclosing),
            site != 0,
            "site {site}"
        );
    }
}
