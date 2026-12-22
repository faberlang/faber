//! Structural `↦` from a target-import `ignotum` value emits an element-wise
//! coercion loop for TypeScript's native array carrier.

use radix_hir::{
    DefId, HirConst, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirImport,
    HirImportItem, HirItem, HirItemKind, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn e(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

fn program(interner: &mut Interner, types: &mut TypeTable, element: TypeId) -> HirModule {
    let unknown = types.primitive(Primitive::Unknown);
    let list = types.intern(Type::Array(element));
    let source = e(2, HirExpressionKind::Path(DefId(2)), unknown);
    let value = e(
        4,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(list),
            route: None,
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        list,
    );
    let span = Span::new(0, 1);
    let name = interner.intern("slot");
    let path = interner.intern("math");
    let target = interner.intern("python");
    let member = interner.intern("arange");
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
                    ty: Some(list),
                    value,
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

/// The element type of the transfer target.
#[derive(Clone, Copy)]
enum Element {
    Primitive(Primitive),
    SizedNumeric(Primitive, NumericWidth),
    ModularWord(NumericWidth),
    SaturatingWord(NumericWidth),
}

impl Element {
    fn build(self, types: &mut TypeTable) -> TypeId {
        match self {
            Self::Primitive(primitive) => types.primitive(primitive),
            Self::SizedNumeric(primitive, width) => {
                types.intern(Type::SizedNumeric(primitive, width))
            }
            Self::ModularWord(width) => types.intern(Type::ModularWord(width)),
            Self::SaturatingWord(width) => types.intern(Type::SaturatingWord(width)),
        }
    }
}

fn emit_result(element: Element) -> Result<String, radix_codegen_shared::CodegenError> {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let element = element.build(&mut types);
    let hir = program(&mut interner, &mut types, element);
    let namespace = interner.intern("faber");
    crate::module::generate_module(&hir, &types, &interner, namespace).map(|output| output.code)
}

fn emit(element: Element) -> String {
    emit_result(element).expect("structural target import emits")
}

#[test]
fn ignotum_into_list_of_integers_emits_array_from() {
    let code = emit(Element::Primitive(Primitive::Int));
    assert!(code.contains("Array.from("), "{code}");
    assert!(code.contains("Number(v)"), "{code}");
}

#[test]
fn ignotum_into_list_of_text_emits_string_loop() {
    let code = emit(Element::Primitive(Primitive::String));
    assert!(code.contains("Array.from("), "{code}");
    assert!(code.contains("String(v)"), "{code}");
}

/// A sized numeric or policy-word element has constraints the element-wise
/// `Number` coercion does not enforce, so the transfer fails closed.
#[test]
fn ignotum_into_list_of_sized_integers_fails_closed() {
    assert!(emit_result(Element::SizedNumeric(Primitive::Int, NumericWidth::U8)).is_err());
}

#[test]
fn ignotum_into_list_of_sized_floats_fails_closed() {
    assert!(emit_result(Element::SizedNumeric(Primitive::Float, NumericWidth::F32)).is_err());
}

#[test]
fn ignotum_into_list_of_wrapping_words_fails_closed() {
    assert!(emit_result(Element::ModularWord(NumericWidth::U8)).is_err());
}

#[test]
fn ignotum_into_list_of_saturating_words_fails_closed() {
    assert!(emit_result(Element::SaturatingWord(NumericWidth::U8)).is_err());
}
