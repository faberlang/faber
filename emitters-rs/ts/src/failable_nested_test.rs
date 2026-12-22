//! Emit tests for nested failable calls on TypeScript (ts-failprint).
//!
//! TS failable plumbing is statement-level for a local initialiser, a `redde`
//! value and a block tail. A failable call anywhere else inside a protected
//! region (a `print` argument, an operand, a statement of its own) must unwrap
//! — a `Result` object is never a value — and the region must turn the
//! failure back into its own error result.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use handroll::FxHashSet;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    DefId, HirBlock, HirCatch, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem,
    HirItemKind, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, TypeTable};

const FAILABLE: DefId = DefId(50);
fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

/// A module declaring the failable function the calls resolve to.
fn program_with_risky(interner: &mut Interner) -> HirModule {
    let risky = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: FAILABLE,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: interner.intern("risky"),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: radix_syntax::CallablePosture::SyncFinite,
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
    };
    HirModule {
        items: vec![risky],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn failable_call(id: u32, types: &TypeTable) -> HirExpression {
    let number = types.primitive(Primitive::Int);
    let callee = expr(id + 1, HirExpressionKind::Path(FAILABLE), number);
    expr(
        id,
        HirExpressionKind::Call(Box::new(callee), Vec::new(), Vec::new(), None),
        number,
    )
}

/// `fac { <statements>; <tail> } cape err { }` rendered as an expression.
fn handled(
    interner: &mut Interner,
    types: &TypeTable,
    statements: Vec<HirStatement>,
    tail: Option<HirExpression>,
) -> HirExpression {
    let text = types.primitive(Primitive::String);
    let cape = HirCatch {
        binding_def_id: DefId(1),
        binding_name: interner.intern("err"),
        binding_ty: Some(text),
        body: HirBlock::simple(Vec::new(), None, span()),
        span: span(),
    };
    expr(
        1,
        HirExpressionKind::Handled {
            body: HirBlock::simple(statements, tail.map(Box::new), span()),
            catch: Box::new(cape),
        },
        types.primitive(Primitive::Int),
    )
}

fn codegen<'a>(program: &HirModule, types: &'a TypeTable, interner: &'a Interner) -> TsCodegen<'a> {
    let codegen = TsCodegen::new(program, types, interner);
    codegen.set_failable_defs(FxHashSet::from_iter([FAILABLE]));
    // The declaration the calls resolve to publishes a `⇥ text` channel, so
    // its calls are results rather than plain values.
    codegen.set_function_err_ty(FAILABLE, types.primitive(Primitive::String));
    codegen
}

fn closure_over(
    body: HirExpression,
    err_ty: Option<radix_types::TypeId>,
    types: &TypeTable,
) -> HirExpression {
    let number = types.primitive(Primitive::Int);
    expr(
        20,
        HirExpressionKind::Closure(Vec::new(), Some(number), err_ty, Box::new(body)),
        number,
    )
}

fn issue_of(codegen: &TsCodegen<'_>, e: &HirExpression) -> String {
    let mut writer = CodeWriter::new();
    let error = generate_expr(codegen, e, &mut writer).expect_err("expression must fail closed");
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .expect("a named issue")
}

#[test]
fn unhandled_failable_call_in_a_closure_fails_closed() {
    // A closure is its own frame: it has no channel of its own and the
    // enclosing region's sentinel must never be thrown from a body that may
    // run elsewhere. Outside a handler the call has nowhere to leave through
    // (the analyzer rejects it), so the emitter refuses rather than printing a
    // `Result` object.
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let closure = closure_over(failable_call(22, &types), None, &types);
    let statement = HirStatement {
        id: HirId(30),
        kind: HirStatementKind::Expr(closure),
        span: span(),
    };
    let handled = handled(&mut interner, &types, vec![statement], None);
    let program = program_with_risky(&mut interner);

    assert_eq!(
        issue_of(&codegen(&program, &types, &interner), &handled),
        "ts_failable_call_in_closure"
    );
}
