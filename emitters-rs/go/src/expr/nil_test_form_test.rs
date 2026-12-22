//! Emit tests for the `x is none` operand form on Go.
//!
//! An optional is a Go pointer, so a static pointer operand is compared with
//! `nil` directly; wrapping it in `any` would box a typed nil and read it as
//! present. Only an `any`-typed operand needs the reflect form.

use super::*;
use radix_hir::{DefId, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};

fn span() -> Span {
    Span::new(0, 1)
}

/// `x is none` (or `x not is none`) over a local `x` of `operand_ty`.
fn none_test(types: &TypeTable, operand_ty: radix_types::TypeId, positive: bool) -> String {
    let mut interner = Interner::new();
    let name = interner.intern("x");
    let local = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(2),
            name,
            ty: Some(operand_ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, types, &interner);
    let operand = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Path(DefId(2)),
        ty: Some(operand_ty),
        span: span(),
    };
    let check = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::TypeCheck {
            positive,
            expr: Box::new(operand.clone()),
            ty: types.primitive(Primitive::None),
        },
        ty: Some(types.primitive(Primitive::Bool)),
        span: span(),
    };
    assert_eq!(
        nil_test_form(&codegen, &operand),
        expected_form(types.get(operand_ty))
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &check, &mut writer).expect("emits");
    writer.finish()
}

fn expected_form(ty: &Type) -> NilTestForm {
    match ty {
        Type::Option(_) => NilTestForm::Pointer,
        Type::Primitive(Primitive::Value) => NilTestForm::BoxedAny,
        _ => NilTestForm::Plain,
    }
}

#[test]
fn non_nilable_operand_keeps_the_plain_any_test() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let text = none_test(&types, int, true);
    assert_eq!(text, "func(v any) bool { return v == nil }(l_x)");
}

// An optional genus is the genus pointer (`*T`) itself: no value-wrapping
// closure, no dereference after the nil check, no address-of in a chain, and
// a plain `== nil` test. Optionals of non-genus values keep their pointer layer.

// Sites that build or read an optional from a stored genus value return the
// pointer itself; only non-pointer payloads are boxed.
