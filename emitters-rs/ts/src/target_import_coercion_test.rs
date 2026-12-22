//! Target-native import scalar doors: an `ignotum` value crossing into a
//! concrete scalar cell emits a real coercion (`Number`/`String`/`Boolean`),
//! never a cast of `unknown`, and the cell's own policy still applies to the
//! coerced value.

use radix_hir::{
    DefId, HirConst, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirImport,
    HirImportItem, HirItem, HirItemKind, HirModule, HirStoreKind, HirStoreSite,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn e(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

/// A foreign value binding; the target import put an `ignotum` type on it.
fn foreign(ty: TypeId) -> HirExpression {
    e(2, HirExpressionKind::Path(DefId(2)), ty)
}

/// The checker's implicit store node (`let T x ← e`).
fn store(source: HirExpression, target: TypeId) -> HirExpression {
    e(
        92,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Declaration,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            }),
        },
        target,
    )
}

/// A module importing one member of a Python module (`DefId(2)` is that
/// member) whose one top-level binding stores the node's value, so the text
/// is the store's own emission.
fn program(interner: &mut Interner, expr: HirExpression) -> HirModule {
    let span = Span::new(0, 1);
    let name = interner.intern("slot");
    let path = interner.intern("math");
    let target = interner.intern("python");
    let member = interner.intern("pi");
    HirModule {
        items: vec![
            HirItem {
                id: HirId(1),
                def_id: DefId(1),
                annotations: Vec::new(),
                kind: HirItemKind::Import(HirImport {
                    path,
                    visibility: Visibility::Private,
                    items: vec![HirImportItem {
                        def_id: DefId(2),
                        name: member,
                        alias: None,
                    }],
                    selective: false,
                    target: Some(target),
                }),
                span,
            },
            HirItem {
                id: HirId(3),
                def_id: DefId(3),
                annotations: Vec::new(),
                kind: HirItemKind::Constant(HirConst {
                    name,
                    ty: expr.ty,
                    value: expr,
                    mutable: false,
                    is_await: false,
                    statica: None,
                }),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit(types: &TypeTable, interner: &mut Interner, expr: HirExpression) -> String {
    let program = program(interner, expr);
    let namespace = interner.intern("faber");
    crate::module::generate_module(&program, types, interner, namespace)
        .expect("the scalar door emits")
        .code
}

#[test]
fn ignotum_into_integer_cell_emits_number() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let unknown = types.primitive(Primitive::Unknown);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let code = emit(&types, &mut interner, store(foreign(unknown), u8_ty));
    assert!(code.contains("Number("), "{code}");
    assert!(
        code.contains("exact.store(Number("),
        "the integer cell's policy still applies: {code}"
    );
}

#[test]
fn ignotum_into_float_cell_emits_number() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let unknown = types.primitive(Primitive::Unknown);
    let trap32 = types.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let code = emit(&types, &mut interner, store(foreign(unknown), trap32));
    assert!(
        code.contains("})(Number("),
        "the float store coerces its source: {code}"
    );
    assert!(
        code.contains("does not fit in `f32`"),
        "the trapping float cell still checks: {code}"
    );
    assert!(!code.contains("parseFloat"), "{code}");
}

#[test]
fn ignotum_into_unchecked_float_cells_emits_number() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let unknown = types.primitive(Primitive::Unknown);
    let bare = types.primitive(Primitive::Float);
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let saturating_f32 = types.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F32,
    ));

    for target in [bare, f64_ty, saturating_f32] {
        let code = emit(&types, &mut interner, store(foreign(unknown), target));
        assert!(
            code.contains("Number("),
            "foreign float value was not coerced: {code}"
        );
        assert!(
            !code.contains("parseFloat"),
            "foreign float value used parseFloat: {code}"
        );
    }
}

#[test]
fn saturating_float_store_clamps_and_traps_nan() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let unknown = types.primitive(Primitive::Unknown);
    for (width, bound) in [
        (NumericWidth::F16, "65504"),
        (
            NumericWidth::BF16,
            "338953138925153550000000000000000000000",
        ),
        (NumericWidth::F32, "340282346638528860000000000000000000000"),
        (NumericWidth::F64, "17976931348623157"),
    ] {
        let target = types.intern(Type::PolicyFloat(FloatPolicy::Saturating, width));
        let code = emit(&types, &mut interner, store(foreign(unknown), target));
        assert!(code.contains("Number.isNaN(__r)"), "{code}");
        assert!(code.contains("saturating<"), "{code}");
        assert!(code.contains("Math.min("), "{code}");
        assert!(code.contains(bound), "{code}");
    }
}

#[test]
fn ignotum_into_text_cell_emits_string() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let unknown = types.primitive(Primitive::Unknown);
    let text = types.primitive(Primitive::String);
    let code = emit(&types, &mut interner, store(foreign(unknown), text));
    assert!(code.contains("String("), "{code}");
}

#[test]
fn ignotum_into_bivalens_cell_emits_boolean() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let unknown = types.primitive(Primitive::Unknown);
    let bivalens = types.primitive(Primitive::Bool);
    let code = emit(&types, &mut interner, store(foreign(unknown), bivalens));
    assert!(code.contains("Boolean("), "{code}");
}
