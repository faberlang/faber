//! A-73: the `regex` namespace block is emitted whenever a declaration
//! annotation names the regex or match carrier, not only when a parameter or
//! an expression does. A genus or union-variant field annotation is evaluated
//! when the class body runs, so a missing block is a `NameError` on load.

use crate::PythonCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirEnum, HirField, HirId, HirItem, HirItemKind, HirModule, HirStruct, HirVariant,
    HirVariantField,
};
use radix_lexer::{Interner, Span};
use radix_types::{Primitive, Type, TypeId, TypeTable};

const NAMESPACE: &str = "class regex:";

fn span() -> Span {
    Span::new(0, 1)
}

fn module_of(item: HirItem) -> HirModule {
    HirModule {
        items: vec![item],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

/// A genus `Holder` whose only member is one instance field of type `ty`.
fn struct_with_field(interner: &mut Interner, ty: TypeId) -> HirModule {
    let strukt = HirStruct {
        name: interner.intern("Holder"),
        type_params: Vec::new(),
        fields: vec![HirField {
            def_id: DefId(31),
            name: interner.intern("pattern"),
            ty,
            modifier: None,
            sponte: false,
            annotations: Vec::new(),
            init: None,
            span: span(),
        }],
        methods: Vec::new(),
        implements: Vec::new(),
    };
    module_of(HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(30),
        kind: HirItemKind::Struct(strukt),
        span: span(),
    })
}

/// A union `Holder` whose only variant carries one field of type `ty`.
fn enum_with_variant_field(interner: &mut Interner, ty: TypeId) -> HirModule {
    let variant = HirVariant {
        def_id: DefId(31),
        name: interner.intern("Compiled"),
        fields: vec![HirVariantField {
            name: interner.intern("pattern"),
            ty,
            span: span(),
        }],
        span: span(),
    };
    module_of(HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: DefId(30),
        kind: HirItemKind::Enum(HirEnum {
            name: interner.intern("Holder"),
            type_params: Vec::new(),
            commune_fields: Vec::new(),
            variants: vec![variant],
        }),
        span: span(),
    })
}

fn emit(hir: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    PythonCodegen::new(hir, types, interner)
        .generate(hir, types, interner)
        .map(|output| output.code)
        .expect("holder emits")
}

/// The namespace block must precede the class whose annotation reads it.
fn assert_namespace_before(code: &str, annotation: &str) {
    let block = code
        .find(NAMESPACE)
        .unwrap_or_else(|| panic!("no `{NAMESPACE}` block in:\n{code}"));
    let used = code
        .find(annotation)
        .unwrap_or_else(|| panic!("no `{annotation}` annotation in:\n{code}"));
    assert!(
        block < used,
        "`{annotation}` precedes the namespace:\n{code}"
    );
}

#[test]
fn regex_only_in_record_field_emits_namespace() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let regex = types.primitive(Primitive::Regex);
    let hir = struct_with_field(&mut interner, regex);
    assert_namespace_before(&emit(&hir, &types, &interner), "regex.Regex");
}

#[test]
fn optional_match_only_in_record_field_emits_namespace() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let found = types.primitive(Primitive::Match);
    let optional = types.intern(Type::Option(found));
    let hir = struct_with_field(&mut interner, optional);
    assert_namespace_before(&emit(&hir, &types, &interner), "regex.Match");
}

#[test]
fn regex_list_only_in_record_field_emits_namespace() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let regex = types.primitive(Primitive::Regex);
    let list = types.intern(Type::Array(regex));
    let hir = struct_with_field(&mut interner, list);
    assert_namespace_before(&emit(&hir, &types, &interner), "list[regex.Regex]");
}

#[test]
fn regex_only_in_variant_field_emits_namespace() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let regex = types.primitive(Primitive::Regex);
    let hir = enum_with_variant_field(&mut interner, regex);
    assert_namespace_before(&emit(&hir, &types, &interner), "regex.Regex");
}

#[test]
fn regex_recovery_refusal_has_english_construct_and_stable_issue() {
    use radix_codegen_shared::CodeWriter;
    use radix_hir::{HirExpression, HirExpressionKind};
    let types = TypeTable::new();
    let interner = Interner::new();
    let hir = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = PythonCodegen::new(&hir, &types, &interner);
    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: None,
        span: span(),
    };
    let mut writer = CodeWriter::new();
    let error = crate::regex::write_compile(&codegen, &expr, Some(&expr), &mut writer).unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "construct" && arg.value == "conversion")
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "python_target_unsupported")
    );
    assert!(writer.finish().is_empty());
}
