use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirEnum, HirExpression, HirExpressionKind, HirField, HirId, HirItem,
    HirItemKind, HirLocal, HirModule, HirStatement, HirStatementKind, HirStruct, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn item(def: u32, kind: HirItemKind) -> HirItem {
    HirItem {
        id: HirId(def),
        def_id: DefId(def),
        annotations: Vec::new(),
        kind,
        span: span(),
    }
}

fn field(name: Symbol, ty: TypeId) -> HirField {
    HirField {
        def_id: DefId(0),
        name,
        ty,
        modifier: None,
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: span(),
    }
}

fn payload(name: Symbol, ty: TypeId) -> HirVariantField {
    HirVariantField {
        name,
        ty,
        span: span(),
    }
}

fn local(def: u32, name: Symbol, ty: TypeId) -> HirStatement {
    HirStatement {
        id: HirId(100 + def),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name,
            ty: Some(ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    }
}

fn format_of(interner: &mut Interner, def: u32, ty: TypeId) -> HirStatement {
    let arg = HirExpression {
        id: HirId(200 + def),
        kind: HirExpressionKind::Path(DefId(def)),
        ty: Some(ty),
        span: span(),
    };
    let scribe = HirExpression {
        id: HirId(300 + def),
        kind: HirExpressionKind::FormatCall(interner.intern("§"), vec![arg]),
        ty: None,
        span: span(),
    };
    HirStatement {
        id: HirId(400 + def),
        kind: HirStatementKind::Expr(scribe),
        span: span(),
    }
}

/// `genus Point { number x, text y }`, `genus Empty {}`,
/// `genus Rec { littera c, list<text> names, text? opt }`, and
/// `discretio Actum { Click { number x }, Finis }`, printing `p`, `e`, `a`,
/// a `list<Point>`, `r` and a `list<littera>` when `print_values` is set.
fn emit(print_values: bool) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let point_ty = types.intern(Type::Struct(DefId(1)));
    let empty_ty = types.intern(Type::Struct(DefId(2)));
    let actum_ty = types.intern(Type::Enum(DefId(3)));
    let list_ty = types.array(point_ty);
    let rec_ty = types.intern(Type::Struct(DefId(6)));
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let littera = types.intern(Type::BoundedString { capacity: one });
    let names_ty = types.array(text);
    let opt_ty = types.intern(Type::Option(text));
    let chars_ty = types.array(littera);
    let opt_point_ty = types.intern(Type::Option(point_ty));
    let f32_ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    let (point, empty, actum) = (
        interner.intern("Point"),
        interner.intern("Empty"),
        interner.intern("Actum"),
    );
    let (fx, fy) = (interner.intern("x"), interner.intern("y"));
    let (click, finis) = (interner.intern("Click"), interner.intern("Finis"));
    let (lp, le, la, lps) = (
        interner.intern("p"),
        interner.intern("e"),
        interner.intern("a"),
        interner.intern("ps"),
    );
    let (rec, fc, fnames, fopt) = (
        interner.intern("Rec"),
        interner.intern("c"),
        interner.intern("names"),
        interner.intern("opt"),
    );
    let fratio = interner.intern("ratio");
    let (lr, lcs) = (interner.intern("r"), interner.intern("cs"));
    let lo = interner.intern("o");
    let struct_item = |def, name, fields| {
        item(
            def,
            HirItemKind::Struct(HirStruct {
                name,
                type_params: Vec::new(),
                fields,
                methods: Vec::new(),
                implements: Vec::new(),
            }),
        )
    };
    let variant = |def, name, fields| HirVariant {
        def_id: DefId(def),
        name,
        fields,
        span: span(),
    };
    let items = vec![
        struct_item(1, point, vec![field(fx, number), field(fy, text)]),
        struct_item(2, empty, Vec::new()),
        struct_item(
            6,
            rec,
            vec![
                field(fc, littera),
                field(fnames, names_ty),
                field(fopt, opt_ty),
                field(fratio, f32_ty),
            ],
        ),
        item(
            3,
            HirItemKind::Enum(HirEnum {
                name: actum,
                type_params: Vec::new(),
                commune_fields: Vec::new(),
                variants: vec![
                    variant(4, click, vec![payload(fx, number)]),
                    variant(5, finis, Vec::new()),
                ],
            }),
        ),
    ];
    let mut statements = vec![
        local(10, lp, point_ty),
        local(11, le, empty_ty),
        local(12, la, actum_ty),
        local(13, lps, list_ty),
        local(14, lr, rec_ty),
        local(15, lcs, chars_ty),
        local(16, lo, opt_point_ty),
    ];
    if print_values {
        statements.extend([
            format_of(&mut interner, 10, point_ty),
            format_of(&mut interner, 11, empty_ty),
            format_of(&mut interner, 12, actum_ty),
            format_of(&mut interner, 13, list_ty),
            format_of(&mut interner, 14, rec_ty),
            format_of(&mut interner, 15, chars_ty),
            format_of(&mut interner, 16, opt_point_ty),
        ]);
    }
    let hir = HirModule {
        items,
        entry: Some(HirBlock::simple(statements, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    GoCodegen::new(&hir, &types, &interner)
        .generate(&hir, &types, &interner)
        .expect("Go emits hand-built print HIR")
        .code
}

#[test]
fn helpers_are_emitted_only_for_displayed_types() {
    let code = emit(false);
    assert!(!code.contains("faberShow"), "{code}");
}
