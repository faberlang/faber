//! need 77f1a563: an imported class literal that omits a defaulted field emits
//! the declared default.
//!
//! The Go package flattens every module into one `package main`, so the entry
//! file builds `decl.Event { name = "tick" }` as `&Event{…}` against a struct a
//! sibling file declares. The leaf cannot see the sibling HIR, so the dispatch
//! seam installs the resolver's importer-space field tables with
//! [`GoCodegen::set_imported_structs`]. Without them the omitted fields come out
//! as Go zero values: silent wrong values.

use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirId, HirItem, HirLiteral,
    HirLocal, HirModule, HirObjectField, HirObjectKey, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

const EVENT: DefId = DefId(60);
const INNER: DefId = DefId(61);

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
    hir: HirModule,
    structs: Vec<(DefId, Vec<ImportedStructField>)>,
    event_name: Symbol,
    inner_name: Symbol,
}

/// `let decl.Event e ← decl.Event { name = "tick", ... }` with neither class
/// declared in this unit, plus the field tables the resolver would hand over
/// for `Event` (string, int, float, bool, list, optional and nested-class
/// defaults) and `Inner`.
fn fixture(explicit: &[&str]) -> Fixture {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text_ty = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let bivalens = types.primitive(Primitive::Bool);
    let list = types.intern(Type::Array(text_ty));
    let event = types.intern(Type::Struct(EVENT));
    let inner = types.intern(Type::Struct(INNER));

    let event_name = interner.intern("Event");
    let inner_name = interner.intern("Inner");
    let name = interner.intern("name");
    let note = interner.intern("note");
    let count = interner.intern("count");
    let ratio = interner.intern("ratio");
    let live = interner.intern("live");
    let tags = interner.intern("tags");
    let opt = interner.intern("opt");
    let child = interner.intern("child");
    let depth = interner.intern("depth");

    let string = |id: u32, text: &str, interner: &mut Interner| {
        expr(
            id,
            HirExpressionKind::Literal(HirLiteral::String(interner.intern(text))),
            text_ty,
        )
    };
    let tag = |id: u32, text: &str, interner: &mut Interner| {
        HirArrayElement::Expr(string(id, text, interner))
    };
    let field =
        |name: Symbol, ty: TypeId, sponte: bool, init: Option<HirExpression>| ImportedStructField {
            name,
            ty,
            sponte,
            init,
        };

    let event_fields = vec![
        field(name, text_ty, false, Some(string(100, "", &mut interner))),
        field(
            note,
            text_ty,
            false,
            Some(string(101, "declared-default", &mut interner)),
        ),
        field(
            count,
            number,
            false,
            Some(expr(
                102,
                HirExpressionKind::Literal(HirLiteral::Int(5)),
                number,
            )),
        ),
        field(
            ratio,
            float,
            false,
            Some(expr(
                103,
                HirExpressionKind::Literal(HirLiteral::Float(1.5)),
                float,
            )),
        ),
        field(
            live,
            bivalens,
            false,
            Some(expr(
                104,
                HirExpressionKind::Literal(HirLiteral::Bool(true)),
                bivalens,
            )),
        ),
        field(
            tags,
            list,
            false,
            Some(expr(
                105,
                HirExpressionKind::Array(vec![
                    tag(106, "aa", &mut interner),
                    tag(107, "bb", &mut interner),
                ]),
                list,
            )),
        ),
        field(
            opt,
            text_ty,
            true,
            Some(string(108, "optdef", &mut interner)),
        ),
        field(
            child,
            inner,
            false,
            Some(expr(
                109,
                HirExpressionKind::Ascribe {
                    source: Box::new(expr(110, HirExpressionKind::Path(INNER), inner)),
                    target: inner,
                    entries: Some(Vec::new()),
                },
                inner,
            )),
        ),
    ];
    let inner_fields = vec![field(
        depth,
        number,
        false,
        Some(expr(
            111,
            HirExpressionKind::Literal(HirLiteral::Int(3)),
            number,
        )),
    )];

    // The literal names `name` and any `explicit` extras; the rest is omitted.
    let mut entries = vec![HirObjectField {
        key: HirObjectKey::Ident(name),
        value: Some(string(120, "tick", &mut interner)),
    }];
    for extra in explicit {
        assert_eq!(*extra, "note", "only `note` is overridable in this fixture");
        entries.push(HirObjectField {
            key: HirObjectKey::Ident(note),
            value: Some(string(121, "explicit", &mut interner)),
        });
    }
    let literal = expr(
        130,
        HirExpressionKind::Ascribe {
            source: Box::new(expr(131, HirExpressionKind::Path(EVENT), event)),
            target: event,
            entries: Some(entries),
        },
        event,
    );
    let local = HirStatement {
        id: HirId(140),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(62),
            name: interner.intern("e"),
            ty: Some(event),
            init: Some(literal),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = HirModule {
        items: Vec::<HirItem>::new(),
        entry: Some(HirBlock::simple(vec![local], None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    Fixture {
        interner,
        types,
        hir,
        structs: vec![(EVENT, event_fields), (INNER, inner_fields)],
        event_name,
        inner_name,
    }
}

fn emit(fx: &Fixture, install: bool) -> String {
    let mut codegen = GoCodegen::new(&fx.hir, &fx.types, &fx.interner);
    codegen.register_external_def(EVENT, fx.event_name);
    codegen.register_external_def(INNER, fx.inner_name);
    if install {
        codegen.set_imported_structs(fx.structs.clone());
    }
    codegen
        .generate(&fx.hir, &fx.types, &fx.interner)
        .expect("the imported class literal emits")
        .code
}

/// Without the installed tables the leaf has no defaults to apply: the literal
/// names only the written field. This pins what the seam installation fixes.
#[test]
fn without_installed_tables_only_written_fields_are_emitted() {
    let fx = fixture(&[]);
    let code = emit(&fx, false);
    assert!(code.contains(r#"&Event{Name: "tick"}"#), "{code}");
}
