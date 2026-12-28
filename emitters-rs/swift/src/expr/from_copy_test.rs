//! `Genus { … } from source` takes values (need 38a83ac8, rule 5). Swift
//! genera are classes: value-type inherited fields copy on assignment and are
//! printed from the source; supported class fields are copied by value.

use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirExpression, HirExpressionKind, HirField, HirId, HirItem, HirItemKind, HirLiteral, HirModule,
    HirObjectField, HirObjectKey, HirStruct,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{DefId, Primitive, Type, TypeTable};

const CISTA: DefId = DefId(10);
const INTUS: DefId = DefId(11);
const TOKEN: DefId = DefId(12);

fn field(def: u32, name: Symbol, ty: radix_types::TypeId) -> HirField {
    HirField {
        def_id: DefId(def),
        name,
        ty,
        modifier: None,
        sponte: false,
        annotations: vec![],
        init: None,
        span: Span::new(0, 0),
    }
}

fn item(def_id: DefId, name: Symbol, fields: Vec<HirField>) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: HirId(def_id.0),
        def_id,
        kind: HirItemKind::Struct(HirStruct {
            name,
            type_params: vec![],
            implements: vec![],
            fields,
            methods: vec![],
        }),
        span: Span::new(0, 0),
    }
}

fn int_expr(value: u64) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: Span::new(0, 0),
    }
}

struct Fixture {
    codegen: SwiftCodegen<'static>,
    k: Symbol,
    id: Symbol,
    token_ty: radix_types::TypeId,
}

fn fixture() -> Fixture {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let cista = interner.intern("Cista");
    let intus_ty = interner.intern("Intus");
    let k = interner.intern("k");
    let gradus = interner.intern("gradus");
    let intus = interner.intern("intus");
    let n = interner.intern("n");
    let id = interner.intern("id");
    let token = interner.intern("Token");
    let int = types.primitive(Primitive::Int);
    let list_int = types.array(int);
    let intus_type = types.intern(Type::Struct(INTUS));
    let hir = HirModule {
        items: vec![
            item(INTUS, intus_ty, vec![field(30, n, int)]),
            item(
                CISTA,
                cista,
                vec![
                    field(20, k, int),
                    field(21, gradus, list_int),
                    field(22, intus, intus_type),
                ],
            ),
            item(TOKEN, token, vec![field(40, id, int)]),
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let token_ty = types.intern(Type::Struct(TOKEN));
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);
    Fixture {
        codegen,
        k,
        id,
        token_ty,
    }
}

fn from_entries(named: &[Symbol]) -> Vec<HirObjectField> {
    let mut entries = named
        .iter()
        .map(|name| HirObjectField {
            key: HirObjectKey::Ident(*name),
            value: Some(int_expr(9)),
        })
        .collect::<Vec<_>>();
    entries.push(HirObjectField {
        key: HirObjectKey::Spread(int_expr(7)),
        value: None,
    });
    entries
}

fn emit(fixture: &Fixture, named: &[Symbol]) -> Result<String, String> {
    let entries = from_entries(named);
    let source = int_expr(7);
    let mut writer = CodeWriter::new();
    write_struct_update(
        &fixture.codegen,
        CISTA,
        None,
        "Cista",
        &entries,
        &source,
        false,
        &mut writer,
    )
    .map(|()| writer.finish())
    .map_err(|error| error.message)
}

#[test]
fn from_copies_an_inherited_class_instance_field() {
    let fx = fixture();
    let output = emit(&fx, &[fx.k]).expect("class-typed field is copied");
    assert!(
        output.contains("ObjectIdentifier(__faber_source)"),
        "{output}"
    );
    assert!(output.contains("Intus"), "{output}");
}

/// A nominal routed through its provider's package namespace spells that
/// namespace at every construction site: the literal and the plain
/// `HirExpressionKind::Struct` form, and both copy-with-changes spellings
/// (`from source` and `copy`), not only the type positions `type_to_swift`
/// already qualifies.
#[test]
fn routed_nominal_construction_spells_the_provider_namespace() {
    let mut fx = fixture();
    fx.codegen.register_external_namespace(TOKEN, "Kit");
    let id = fx.id;

    let entries = vec![HirObjectField {
        key: HirObjectKey::Ident(id),
        value: Some(int_expr(3)),
    }];
    let source = int_expr(3);
    let mut writer = CodeWriter::new();
    generate_verte_expr(
        &fx.codegen,
        &source,
        fx.token_ty,
        Some(&entries),
        &mut writer,
    )
    .expect("routed literal emits");
    let literal = writer.finish();
    assert!(literal.starts_with("Kit.Token(id: 3)"), "{literal}");

    let mut writer = CodeWriter::new();
    generate_struct_expr(
        &fx.codegen,
        TOKEN,
        Some(fx.token_ty),
        &[(id, int_expr(3))],
        &mut writer,
    )
    .expect("routed plain struct construction emits");
    let plain = writer.finish();
    assert!(plain.starts_with("Kit.Token(id: 3)"), "{plain}");

    let entries = vec![
        HirObjectField {
            key: HirObjectKey::Ident(id),
            value: Some(int_expr(4)),
        },
        HirObjectField {
            key: HirObjectKey::Spread(int_expr(3)),
            value: None,
        },
    ];
    let mut writer = CodeWriter::new();
    generate_verte_expr(
        &fx.codegen,
        &source,
        fx.token_ty,
        Some(&entries),
        &mut writer,
    )
    .expect("routed from-update emits");
    let update = writer.finish();
    assert!(update.starts_with("{ () -> Kit.Token in "), "{update}");
    assert!(update.contains("return Kit.Token(id: "), "{update}");

    let mut writer = CodeWriter::new();
    write_struct_duplicate(&fx.codegen, TOKEN, &source, &mut writer).expect("routed copy emits");
    let duplicate = writer.finish();
    assert!(
        duplicate.starts_with("{ () -> Kit.Token in "),
        "{duplicate}"
    );
    assert!(duplicate.contains("return Kit.Token(id: "), "{duplicate}");
}

/// `Cista<int> { n = 2 } from a` on `class Cista<T> { mut T item; var int n }`
/// (need 47043625): the closure result and its initializer call spell the
/// applied type, and the `T`-typed override takes its own type instead of
/// naming `T` outside the generic declaration.
#[test]
fn from_on_an_applied_generic_struct_spells_the_type_arguments() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let cista = interner.intern("Cista");
    let t = interner.intern("T");
    let item_sym = interner.intern("item");
    let n = interner.intern("n");
    let int = types.primitive(Primitive::Int);
    let param = types.intern(Type::Param(t));
    let base = types.intern(Type::Struct(CISTA));
    let applied = types.intern(Type::Applied(
        base,
        vec![radix_types::AppliedArg::Type(int)],
    ));
    let hir = HirModule {
        items: vec![item(
            CISTA,
            cista,
            vec![field(20, item_sym, param), field(21, n, int)],
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);

    let entries = vec![
        HirObjectField {
            key: HirObjectKey::Ident(item_sym),
            value: Some(int_expr(5)),
        },
        HirObjectField {
            key: HirObjectKey::Spread(int_expr(7)),
            value: None,
        },
    ];
    let source = int_expr(7);
    let mut writer = CodeWriter::new();
    generate_verte_expr(&codegen, &source, applied, Some(&entries), &mut writer)
        .expect("applied generic from-update emits");
    let out = writer.finish();
    assert!(
        out.starts_with("{ () -> Cista<Int> in "),
        "the closure result spells the type arguments: {out}"
    );
    assert!(
        out.contains("return Cista<Int>(item: "),
        "the initializer call spells the type arguments: {out}"
    );
    assert!(
        !out.contains(": T"),
        "no annotation names the genus's own type parameter: {out}"
    );
}

#[test]
fn from_and_copy_deep_copy_class_holding_collection_fields_and_refuse_interfaces() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let box_sym = interner.intern("Box");
    let holder_sym = interner.intern("Holder");
    let iface_sym = interner.intern("Thing");
    let bad_sym = interner.intern("BadHolder");
    let v_sym = interner.intern("v");
    let items_sym = interner.intern("items");
    let things_sym = interner.intern("things");
    let int = types.primitive(Primitive::Int);
    let box_ty = types.intern(Type::Struct(INTUS));
    let list_box_ty = types.array(box_ty);
    let iface_ty = types.intern(Type::Interface(DefId(50)));
    let list_iface_ty = types.array(iface_ty);
    let hir = HirModule {
        items: vec![
            item(INTUS, box_sym, vec![field(30, v_sym, int)]),
            item(CISTA, holder_sym, vec![field(20, items_sym, list_box_ty)]),
            item(TOKEN, bad_sym, vec![field(40, things_sym, list_iface_ty)]),
            HirItem {
                annotations: Vec::new(),
                id: HirId(50),
                def_id: DefId(50),
                kind: HirItemKind::Interface(radix_hir::HirInterface {
                    name: iface_sym,
                    type_params: vec![],
                    sizes: vec![],
                    methods: vec![],
                }),
                span: Span::new(0, 0),
            },
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let types: &'static TypeTable = Box::leak(Box::new(types));
    let interner: &'static mut Interner = Box::leak(Box::new(interner));
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), types, interner);

    let source = int_expr(7);
    let mut writer = CodeWriter::new();
    write_struct_duplicate(&codegen, CISTA, &source, &mut writer)
        .expect("class with list<Box> field copies deeply");
    let out = writer.finish();
    assert!(out.contains(".map { __faber_elem_"), "{out}");
    assert!(out.contains("ObjectIdentifier(__faber_source)"), "{out}");
    assert!(out.contains("let __faber_result = Box(v: "), "{out}");

    let mut bad_writer = CodeWriter::new();
    let err = write_struct_duplicate(&codegen, TOKEN, &source, &mut bad_writer)
        .expect_err("class with list<Interface> field must still refuse");
    assert!(err.message.contains("38a83ac8"), "{}", err.message);
}
