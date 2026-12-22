//! Regression tests for closure capture emission in the Go backend.
//!
//! Go closures capture variables by reference, so a closure over a `let mut`
//! loop binder would observe a store the loop body makes after the closure
//! was created. The emitter must hand the closure a per-iteration copy at
//! creation; these tests pin that emitted shape.

use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirId, HirModule, HirParam,
    HirParamMode, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, TypeId, TypeTable};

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

fn program(statements: Vec<HirStatement>) -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit(program: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    GoCodegen::new(program, types, interner)
        .generate(program, types, interner)
        .expect("Go emits a closure over a mutable loop binder")
        .code
}

/// `for from xs let mut x { let _ bump ← (int n) capture → int ∴ n + x }`
fn mutable_binder_closure_program(
    interner: &mut Interner,
    int_ty: TypeId,
    list_ty: TypeId,
    mutable: bool,
) -> (HirModule, Symbol) {
    let x = interner.intern("x");
    let n = interner.intern("n");
    let closure = expr(
        10,
        HirExpressionKind::Closure(
            vec![HirParam {
                def_id: DefId(20),
                name: n,
                ty: int_ty,
                mode: HirParamMode::Owned,
                default: None,
                optional: false,
                sponte: false,
                span: span(),
            }],
            Some(int_ty),
            None,
            Box::new(expr(
                11,
                HirExpressionKind::Binary(
                    HirBinOp::Add,
                    Box::new(expr(12, HirExpressionKind::Path(DefId(20)), Some(int_ty))),
                    Box::new(expr(13, HirExpressionKind::Path(DefId(10)), Some(int_ty))),
                ),
                Some(int_ty),
            )),
        ),
        Some(int_ty),
    );
    let loop_expr = expr(
        2,
        HirExpressionKind::For {
            mode: radix_hir::HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(10),
            binding_name: x,
            binding_ty: Some(int_ty),
            iter: Box::new(expr(3, HirExpressionKind::Array(Vec::new()), Some(list_ty))),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(4),
                    kind: HirStatementKind::Expr(closure),
                    span: span(),
                }],
                None,
                span(),
            ),
            mutable,
        },
        None,
    );
    (
        program(vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Expr(loop_expr),
            span: span(),
        }]),
        x,
    )
}

#[test]
fn clausura_snapshots_mutable_loop_binder_at_creation() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.array(int_ty);
    let (program, _) = mutable_binder_closure_program(&mut interner, int_ty, list_ty, true);
    let code = emit(&program, &types, &interner);
    assert!(
        code.contains("func(int) int { l_x := y"),
        "mutable loop binder capture must snapshot l_x at closure creation: {code}"
    );
    assert!(
        code.contains("}(l_x)"),
        "mutable loop binder capture must pass the outer l_x to the snapshot wrapper: {code}"
    );
}

#[test]
fn clausura_does_not_snapshot_immutable_loop_binder() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let list_ty = types.array(int_ty);
    let (program, _) = mutable_binder_closure_program(&mut interner, int_ty, list_ty, false);
    let code = emit(&program, &types, &interner);
    assert!(
        code.contains("func(p_n int) int {"),
        "the closure is still emitted for an immutable binder: {code}"
    );
    assert!(
        !code.contains("l_x := y"),
        "an immutable loop binder is never rebound and needs no snapshot: {code}"
    );
}
