//! decimal-widths D5: Python tier proofs for decimal arithmetic whose operand
//! is a conditional or block expression, and the fail-closed `discerne` operand.

use super::*;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirMatchArm, HirModule, HirParam, HirParamMode, HirPattern,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{NumericWidth, Primitive, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn path_expr(id: u32, def_id: DefId, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(ty),
        span: span(),
    }
}

fn param(id: u32, name: Symbol, ty: radix_types::TypeId) -> HirParam {
    HirParam {
        def_id: DefId(id),
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }
}

fn return_fn(
    def_id: DefId,
    name: Symbol,
    params: Vec<HirParam>,
    ret_ty: radix_types::TypeId,
    expr: HirExpression,
    stmt_id: u32,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(stmt_id),
        def_id,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(stmt_id + 1),
                    kind: HirStatementKind::Return(Some(expr)),
                    span: span(),
                }],
                None,
                span(),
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
        span: span(),
    }
}

fn emit(hir: &HirModule, table: &TypeTable, interner: &Interner) -> Result<String, CodegenError> {
    PythonCodegen::new(hir, table, interner)
        .generate(hir, table, interner)
        .map(|output| output.code)
}

/// n5c: `branch(c, a, b) = <branch over (a * b, a)> * b` for a `d64` conditional,
/// block or `discerne` branching construct built from `build(cond, product, a)`.
fn branching_operand_module(
    interner: &mut Interner,
    types: &mut TypeTable,
    build: impl FnOnce(
        HirExpression,
        HirExpression,
        HirExpression,
        radix_types::TypeId,
    ) -> HirExpression,
) -> HirModule {
    let d64 = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let boolean = types.primitive(Primitive::Bool);
    let (c, a, b) = (
        interner.intern("c"),
        interner.intern("a"),
        interner.intern("b"),
    );
    let product = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(path_expr(11, DefId(2), d64)),
            Box::new(path_expr(12, DefId(3), d64)),
        ),
        ty: Some(d64),
        span: span(),
    };
    let branching = build(
        path_expr(14, DefId(1), boolean),
        product,
        path_expr(17, DefId(2), d64),
        d64,
    );
    let scaled = HirExpression {
        id: HirId(18),
        kind: HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(branching),
            Box::new(path_expr(19, DefId(3), d64)),
        ),
        ty: Some(d64),
        span: span(),
    };
    HirModule {
        items: vec![return_fn(
            DefId(100),
            interner.intern("scaled"),
            vec![param(1, c, boolean), param(2, a, d64), param(3, b, d64)],
            d64,
            scaled,
            200,
        )],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn tail_block(tail: HirExpression) -> HirBlock {
    HirBlock::simple(Vec::new(), Some(Box::new(tail)), span())
}

/// n5c: a conditional whose tails are decimal arithmetic, used as an operand of
/// further decimal arithmetic, keeps every tail exact until the store.
#[test]
fn conditional_operand_of_decimal_arithmetic_keeps_branch_tails_exact() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = branching_operand_module(&mut interner, &mut types, |cond, product, a, d64| {
        HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::If {
                cond: Box::new(cond),
                then_block: tail_block(product),
                then_catch: None,
                else_block: Some(tail_block(a)),
            },
            ty: Some(d64),
            span: span(),
        }
    });
    let code = emit(&hir, &types, &interner).expect("python decimal emit succeeds");
    assert!(
        code.contains(
            "return _faber_dec_store(_faber_dec_mul((_faber_dec_mul(_faber_dec_of(p_a), _faber_dec_of(p_b)) if p_c else _faber_dec_of(p_a)), _faber_dec_of(p_b)), \"\", \"\")"
        ),
        "{code}"
    );
}

/// n5c: a conditional whose then tail is `abs` over an exact product keeps
/// the pair exact: the abs flips the sign of the exact carrier, so the
/// enclosing product multiplies the unrounded value and only the store rounds.
#[test]
fn abs_branch_tail_of_decimal_arithmetic_keeps_the_pair_exact() {
    let mut interner = Interner::new();
    let abs = interner.intern("abs");
    let mut types = TypeTable::new();
    let hir = branching_operand_module(&mut interner, &mut types, |cond, product, a, d64| {
        let absolute = HirExpression {
            id: HirId(20),
            kind: HirExpressionKind::MethodCall(
                Box::new(product),
                abs,
                Vec::new(),
                Vec::new(),
                None,
            ),
            ty: Some(d64),
            span: span(),
        };
        HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::If {
                cond: Box::new(cond),
                then_block: tail_block(absolute),
                then_catch: None,
                else_block: Some(tail_block(a)),
            },
            ty: Some(d64),
            span: span(),
        }
    });
    let code = emit(&hir, &types, &interner).expect("python decimal emit succeeds");
    assert!(
        code.contains(
            "((lambda t: _faber_dec_neg(t) if t[0] < 0 else t)(_faber_dec_mul(_faber_dec_of(p_a), _faber_dec_of(p_b))) if p_c else _faber_dec_of(p_a))"
        ),
        "{code}"
    );
}

/// n5c: a conditional whose then tail is a decimal extremum over an exact
/// product keeps the selection unrounded: the enclosing product multiplies the
/// exact scale-16 value and only the store rounds.
#[test]
fn extremum_branch_tail_of_decimal_arithmetic_keeps_the_selection_exact() {
    let mut interner = Interner::new();
    let maximus = interner.intern("maximus");
    let mut types = TypeTable::new();
    let hir = branching_operand_module(&mut interner, &mut types, |cond, product, a, d64| {
        let selection = HirExpression {
            id: HirId(20),
            kind: HirExpressionKind::MethodCall(
                Box::new(product),
                maximus,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: a.clone(),
                    span: span(),
                }],
                None,
            ),
            ty: Some(d64),
            span: span(),
        };
        HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::If {
                cond: Box::new(cond),
                then_block: tail_block(selection),
                then_catch: None,
                else_block: Some(tail_block(a)),
            },
            ty: Some(d64),
            span: span(),
        }
    });
    let code = emit(&hir, &types, &interner).expect("python decimal emit succeeds");
    assert!(
        code.contains(
            "return _faber_dec_store(_faber_dec_mul(((lambda a, b: a if _faber_dec_cmp(a, b) > 0 else b)(_faber_dec_mul(_faber_dec_of(p_a), _faber_dec_of(p_b)), _faber_dec_of(p_a)) if p_c else _faber_dec_of(p_a)), _faber_dec_of(p_b)), \"\", \"\")"
        ),
        "{code}"
    );
}

/// n5c: a block whose tail is decimal arithmetic recurses into that tail.
#[test]
fn block_operand_of_decimal_arithmetic_keeps_tail_exact() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = branching_operand_module(&mut interner, &mut types, |_, product, _, d64| {
        HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::Block(tail_block(product)),
            ty: Some(d64),
            span: span(),
        }
    });
    let code = emit(&hir, &types, &interner).expect("python decimal emit succeeds");
    assert!(
        code.contains(
            "return _faber_dec_store(_faber_dec_mul(_faber_dec_mul(_faber_dec_of(p_a), _faber_dec_of(p_b)), _faber_dec_of(p_b)), \"\", \"\")"
        ),
        "{code}"
    );
}

/// n5c: Python has no `discerne` value emission, so a `discerne` operand still
/// fails closed rather than emitting a rounded or guessed form.
#[test]
fn match_operand_of_decimal_arithmetic_fails_closed_in_python() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let hir = branching_operand_module(&mut interner, &mut types, |cond, product, a, d64| {
        HirExpression {
            id: HirId(13),
            kind: HirExpressionKind::Match {
                scrutinees: vec![cond],
                arms: vec![
                    HirMatchArm {
                        patterns: vec![HirPattern::Literal(HirLiteral::Bool(true))],
                        body: product,
                        span: span(),
                    },
                    HirMatchArm {
                        patterns: vec![HirPattern::Wildcard],
                        body: a,
                        span: span(),
                    },
                ],
                exhaustive: true,
            },
            ty: Some(d64),
            span: span(),
        }
    });
    let err = emit(&hir, &types, &interner).expect_err("python discerne must fail closed");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "discerne"),
        "{err:?}"
    );
}
