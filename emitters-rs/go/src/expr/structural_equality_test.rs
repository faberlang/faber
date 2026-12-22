//! Emit tests for `≡` / `≢` over a genus on Go (need 6254642d).
//!
//! A genus is the pointer `*Name`, so Go's `==` is identity (and does not
//! compile over a slice); the runner answers field by field. A genus, an
//! optional genus, or a collection or tuple holding one goes through
//! `rt.OrderEqual`. A genus-free comparison and a `none` test keep `==`.

use super::*;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};

fn span() -> Span {
    Span::new(0, 1)
}

fn compare(
    types: &TypeTable,
    left_ty: radix_types::TypeId,
    right_ty: radix_types::TypeId,
    op: HirBinOp,
) -> String {
    let mut interner = Interner::new();
    let locals: Vec<HirStatement> = [("a", 2_u32, left_ty), ("b", 3, right_ty)]
        .into_iter()
        .map(|(name, def, ty)| HirStatement {
            id: HirId(def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(def),
                name: interner.intern(name),
                ty: Some(ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = GoCodegen::new(hir, types, &interner);
    let path = |id: u32, def: u32, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(ty),
        span: span(),
    };
    let expr = HirExpression {
        id: HirId(9),
        kind: HirExpressionKind::Binary(
            op,
            Box::new(path(7, 2, left_ty)),
            Box::new(path(8, 3, right_ty)),
        ),
        ty: Some(types.primitive(Primitive::Bool)),
        span: span(),
    };
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &expr, &mut writer).expect("emits");
    writer.finish()
}

#[test]
fn genus_equality_is_structural_not_pointer_identity() {
    let mut types = TypeTable::new();
    let genus = types.intern(Type::Struct(DefId(5000)));
    assert_eq!(
        compare(&types, genus, genus, HirBinOp::StrictEq),
        "rt.OrderEqual(l_a, l_b)"
    );
    assert_eq!(
        compare(&types, genus, genus, HirBinOp::StrictNotEq),
        "!rt.OrderEqual(l_a, l_b)"
    );
}

#[test]
fn optional_list_map_and_tuple_of_genus_are_structural() {
    let mut types = TypeTable::new();
    let genus = types.intern(Type::Struct(DefId(5000)));
    let int = types.primitive(Primitive::Int);
    let optional = types.intern(Type::Option(genus));
    let list = types.intern(Type::Array(genus));
    let map = types.intern(Type::Map(int, genus));
    let tuple = types.intern(Type::Tuple(vec![int, genus]));
    for ty in [optional, list, map, tuple] {
        assert_eq!(
            compare(&types, ty, ty, HirBinOp::StrictEq),
            "rt.OrderEqual(l_a, l_b)"
        );
    }
}

#[test]
fn genus_free_equality_keeps_go_equality() {
    let types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    assert_eq!(
        compare(&types, int, int, HirBinOp::StrictEq),
        "(l_a == l_b)"
    );
}
