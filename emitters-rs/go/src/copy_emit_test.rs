//! need e1247a54: a `copy` binding, a `copy` parameter and a `← copy x`
//! assignment each hold storage independent of the source on Go. A Go struct
//! assignment shares every slice and map inside it, so a genus is rebuilt
//! field by field; an unmarked binding or assignment still shares; a shape
//! with no copy recipe is refused by name.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirField, HirId, HirItem, HirItemKind, HirLocal,
    HirModule, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, Primitive, SemanticMutability, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

struct Fixture {
    interner: Interner,
    types: TypeTable,
    holder: TypeId,
}

fn fixture(field_extra: Option<&dyn Fn(&mut TypeTable, TypeId) -> TypeId>) -> (Fixture, HirItem) {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let list = types.array(number);
    let tags = types.map(text, number);
    let holder = types.intern(Type::Struct(DefId(30)));
    let field = |interner: &mut Interner, def: u32, name: &str, ty| HirField {
        def_id: DefId(def),
        name: interner.intern(name),
        ty,
        modifier: None,
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: span(),
    };
    let mut fields = vec![
        field(&mut interner, 31, "n", number),
        field(&mut interner, 32, "marks", list),
        field(&mut interner, 33, "tags", tags),
    ];
    if let Some(extra) = field_extra {
        let ty = extra(&mut types, number);
        fields.push(field(&mut interner, 34, "extra", ty));
    }
    let strukt = HirStruct {
        name: interner.intern("Holder"),
        type_params: Vec::new(),
        fields,
        methods: Vec::new(),
        implements: Vec::new(),
    };
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(7),
        def_id: DefId(30),
        kind: HirItemKind::Struct(strukt),
        span: span(),
    };
    (
        Fixture {
            interner,
            types,
            holder,
        },
        item,
    )
}

fn local(
    def: u32,
    name: radix_lexer::Symbol,
    ty: TypeId,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: HirId(def + 100),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name,
            ty: Some(ty),
            init,
            mutable: true,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    }
}

fn emit(
    fx: &Fixture,
    item: HirItem,
    mut items: Vec<HirItem>,
    body: Vec<HirStatement>,
) -> Result<String, String> {
    items.insert(0, item);
    let hir = HirModule {
        items,
        entry: Some(HirBlock::simple(body, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &fx.types, &fx.interner)
        .generate(&hir, &fx.types, &fx.interner)
        .map(|output| output.code)
        .map_err(|err| format!("{err:?}"))
}

fn path(id: u32, def: u32, ty: TypeId) -> HirExpression {
    expr(id, HirExpressionKind::Path(DefId(def)), ty)
}

fn copy_of(types: &mut TypeTable, inner: TypeId) -> TypeId {
    types.intern(Type::Ref(SemanticMutability::Copy, inner))
}

/// A field whose storage the emitter cannot see is refused by name.
#[test]
fn copy_of_a_genus_with_a_dynamic_field_is_refused_by_name() {
    let (mut fx, item) = fixture(Some(&|types, _| types.primitive(Primitive::Value)));
    let (a, b) = (fx.interner.intern("a"), fx.interner.intern("b"));
    let copy_holder = copy_of(&mut fx.types, fx.holder);
    let body = vec![
        local(20, a, fx.holder, None),
        local(21, b, copy_holder, Some(path(1, 20, fx.holder))),
    ];
    let err = emit(&fx, item, Vec::new(), body).expect_err("no copy recipe for a dynamic value");
    assert!(err.contains("go_copy_unsupported_not_yet"), "{err}");
}
