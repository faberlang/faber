//! The `copy` recipe for a dense tensor: the Go carrier `rt.TensorTensor` is a
//! struct value whose `data` and `shape` slices a plain Go assignment shares,
//! so every copy spelling routes through the carrier's `Materialize` and the
//! written-through copy never reaches the source. Matrices now have an
//! explicit carrier-level copy recipe; vectors and sparse carriers remain
//! outside this dense-tensor copy path.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirField, HirId, HirItem, HirItemKind, HirLocal,
    HirModule, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, IndexExpr, Primitive, SemanticMutability, Type, TypeId, TypeTable};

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
    vector: TypeId,
}

fn fixture(field_extra: Option<&dyn Fn(&mut TypeTable, TypeId) -> TypeId>) -> (Fixture, HirItem) {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let width = types.intern_index(IndexExpr::Literal(4));
    let vector = types.vector_with_width(number, width);
    let mut fields = vec![HirField {
        def_id: DefId(31),
        name: interner.intern("n"),
        ty: number,
        modifier: None,
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: span(),
    }];
    if let Some(extra) = field_extra {
        let ty = extra(&mut types, number);
        fields.push(HirField {
            def_id: DefId(32),
            name: interner.intern("grid"),
            ty,
            modifier: None,
            sponte: false,
            annotations: Vec::new(),
            init: None,
            span: span(),
        });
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
            vector,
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

#[test]
fn copy_of_a_vector_is_still_refused_by_name() {
    let (mut fx, item) = fixture(None);
    let (xs, ys) = (fx.interner.intern("xs"), fx.interner.intern("ys"));
    let copy_vector = copy_of(&mut fx.types, fx.vector);
    let body = vec![
        local(20, xs, fx.vector, None),
        local(21, ys, copy_vector, Some(path(1, 20, fx.vector))),
    ];
    let err = emit(&fx, item, Vec::new(), body).expect_err("no copy recipe for a vector");
    assert!(err.contains("go_copy_unsupported_not_yet"), "{err}");
}
