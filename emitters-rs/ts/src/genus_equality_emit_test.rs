//! Emit pins for structural `≡` / `≢` on the TypeScript target (need
//! 6254642d): a genus, a collection of genus, or an optional genus compares
//! through the deep-equality walk, never `===` identity; scalars, text and a
//! comparison against the `null` literal keep `===`.

use crate::expr::generate_expr;
use crate::module::TsCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirBinOp, HirExpression, HirExpressionKind, HirId, HirModule};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn e(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

fn path(def: u32, ty: TypeId) -> HirExpression {
    e(def, HirExpressionKind::Path(DefId(def)), ty)
}

fn render(types: &TypeTable, op: HirBinOp, lhs: HirExpression, rhs: HirExpression) -> String {
    let scratch = TypeTable::new();
    let bool_ty = scratch.primitive(Primitive::Bool);
    let expr = e(
        91,
        HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        bool_ty,
    );
    let interner = Interner::new();
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = TsCodegen::new(&program, types, &interner);
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &expr, &mut writer).expect("emits");
    writer.finish()
}

#[test]
fn genus_equality_is_a_deep_walk_not_identity() {
    let mut types = TypeTable::new();
    let point = types.intern(Type::Struct(DefId(7)));
    let code = render(&types, HirBinOp::StrictEq, path(1, point), path(2, point));
    assert!(code.contains("Object.keys"), "own-field walk: {code}");
    assert!(
        code.ends_with("(/* unresolved_def */, /* unresolved_def */)"),
        "both operands passed whole: {code}"
    );
    assert!(!code.starts_with('!'), "positive form: {code}");
    let code = render(
        &types,
        HirBinOp::StrictNotEq,
        path(1, point),
        path(2, point),
    );
    assert!(
        code.starts_with("!((a: any, b: any)"),
        "negated form: {code}"
    );
}

#[test]
fn collections_and_optionals_of_genus_are_structural() {
    let mut types = TypeTable::new();
    let point = types.intern(Type::Struct(DefId(7)));
    let list = types.intern(Type::Array(point));
    let optional = types.intern(Type::Option(point));
    let tuple = types.intern(Type::Tuple(vec![point]));
    let variant = types.intern(Type::Enum(DefId(8)));
    for ty in [list, optional, tuple, variant] {
        for op in [HirBinOp::Eq, HirBinOp::StrictNotEq] {
            let code = render(&types, op, path(1, ty), path(2, ty));
            assert!(code.contains("Array.isArray"), "deep walk: {code}");
            assert_eq!(
                code.starts_with('!'),
                matches!(op, HirBinOp::StrictNotEq),
                "{code}"
            );
        }
    }
}

/// A `lista` pair's `≅` / `≇` is one whole-list verdict, so it takes the same
/// deep walk as `≡`; `===` on two separately built lists is identity and says
/// false for equal contents. A genus pair's `≅` keeps its own comparison.
#[test]
fn list_value_equality_is_a_deep_walk_and_a_genus_keeps_its_row() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let list = types.intern(Type::Array(element));
    let point = types.intern(Type::Struct(DefId(7)));
    for (op, negated) in [(HirBinOp::ApproxEq, false), (HirBinOp::ApproxNotEq, true)] {
        let code = render(&types, op, path(1, list), path(2, list));
        assert!(code.contains("Array.isArray"), "list deep walk: {code}");
        assert_eq!(code.starts_with('!'), negated, "{code}");
    }
    let code = render(&types, HirBinOp::ApproxEq, path(1, point), path(2, point));
    assert!(!code.contains("Object.keys"), "genus keeps its row: {code}");
    assert!(code.contains("==="), "plain comparison: {code}");
}
