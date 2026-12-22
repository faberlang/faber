//! Emit tests for the unbounded integer `inf` (F9 rulings 32-46; unit U6g).

use super::*;
use radix_hir::{
    DefId, HirBlock, HirConversionTarget, HirId, HirLocal, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, TypeId};

fn span() -> Span {
    Span::new(0, 1)
}

/// A codegen whose entry block declares one local per `(def, name, type)`.
fn codegen<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
    bindings: &[(u32, &str, TypeId)],
) -> GoCodegen<'a> {
    let locals = bindings
        .iter()
        .map(|(def, name, ty)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: DefId(*def),
                name: interner.intern(name),
                ty: Some(*ty),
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
    GoCodegen::new(hir, types, interner)
}

fn expr(kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(90),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn path(def: u32, ty: TypeId) -> HirExpression {
    expr(HirExpressionKind::Path(DefId(def)), ty)
}

fn sized(types: &mut TypeTable, prim: Primitive, width: NumericWidth) -> TypeId {
    types.intern(Type::SizedNumeric(prim, width))
}

/// Negative: a value already typed `inf` is a `*big.Int` as it stands.
#[test]
fn an_inf_typed_binding_is_not_lifted_again() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf = sized(&mut types, Primitive::Int, NumericWidth::Inf);
    let cg = codegen(&types, &mut interner, &[(2, "wide", inf)]);
    let mut out = CodeWriter::new();
    generate_expr_for_go_type(&cg, &path(2, inf), inf, &mut out).unwrap();
    assert_eq!(out.finish(), "l_wide");
}

/// An explicit `↦` (no implicit store site) from `source` to `target`.
fn convert(
    source: HirExpression,
    target: TypeId,
    params: Vec<radix_lexer::Symbol>,
    recovery: Option<HirExpression>,
) -> HirExpression {
    expr(
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params,
            recovery: recovery.map(Box::new),
            route: None,
            implicit: None,
        },
        target,
    )
}

fn issue_arg<'a>(error: &'a CodegenError, name: &str) -> Option<&'a str> {
    error
        .args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

/// audit1-c: containers, tuples and genus fields that hold an `inf` are all
/// seen, because each of them would key or compare by pointer identity.
#[test]
fn mentions_inf_sees_through_every_container() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf = sized(&mut types, Primitive::Int, NumericWidth::Inf);
    let int = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let list = types.intern(Type::Array(inf));
    let set = types.intern(Type::Set(inf));
    let map = types.intern(Type::Map(text, inf));
    let tuple = types.intern(Type::Tuple(vec![int, inf]));
    let plain_tuple = types.intern(Type::Tuple(vec![int, text]));
    let plain_list = types.intern(Type::Array(int));
    let cg = codegen(&types, &mut interner, &[]);
    for ty in [inf, list, set, map, tuple] {
        assert!(mentions_inf(&cg, ty));
    }
    for ty in [int, text, plain_tuple, plain_list] {
        assert!(!mentions_inf(&cg, ty));
    }
}

/// The fail-closed identity: one stable issue naming the type, the target and
/// the construct.
#[test]
fn unsupported_names_the_construct() {
    let error = inf_not_yet("the `argmaxima` method");
    assert_eq!(
        issue_arg(&error, "issue"),
        Some("inf_target_unsupported_not_yet")
    );
    assert_eq!(issue_arg(&error, "type"), Some("inf"));
    assert_eq!(issue_arg(&error, "target"), Some("go"));
    assert_eq!(
        issue_arg(&error, "construct"),
        Some("the `argmaxima` method")
    );
}

/// A source with no ruling-40 row into `inf` names itself instead of falling
/// to a route that yields no `*big.Int`.
#[test]
fn a_conversion_without_a_row_fails_closed_by_name() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let inf = sized(&mut types, Primitive::Int, NumericWidth::Inf);
    let instant = types.primitive(Primitive::Instant);
    let cg = codegen(&types, &mut interner, &[(2, "when", instant)]);
    let mut writer = CodeWriter::new();
    let error = generate_expr(
        &cg,
        &convert(path(2, instant), inf, vec![], None),
        &mut writer,
    )
    .expect_err("instant ↦ inf has no row");
    assert_eq!(
        issue_arg(&error, "issue"),
        Some("inf_target_unsupported_not_yet")
    );
    assert_eq!(
        issue_arg(&error, "construct"),
        Some("a conversion into `inf` from this source type")
    );
}
