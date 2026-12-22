//! Target-native import emit goldens: `import ts "node:fs" let fs` lowers to
//! an ES module namespace import, and the binding shape (namespace or
//! selection) picks the form.

use radix_hir::{
    DefId, HirCallArg, HirExpression, HirExpressionKind, HirId, HirImport, HirImportItem, HirItem,
    HirItemKind, HirLiteral, HirModule,
};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::{Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

// Mirrors the Python crate's `target_import_module` helper: one import item in
// a one-item module, so the emitted text is the import statement alone.
fn target_import_module(
    interner: &mut Interner,
    specifier: &str,
    items: &[(&str, Option<&str>)],
    selective: bool,
) -> HirModule {
    let path = interner.intern(specifier);
    let target = interner.intern("ts");
    let items = items
        .iter()
        .enumerate()
        .map(|(idx, (name, alias))| HirImportItem {
            def_id: DefId(2 + u32::try_from(idx).expect("small import index")),
            name: interner.intern(name),
            alias: alias.map(|alias| interner.intern(alias)),
        })
        .collect();
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items,
                selective,
                target: Some(target),
            }),
            span: span(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit(hir: &HirModule, types: &TypeTable, interner: &mut Interner) -> String {
    let namespace = interner.intern("faber");
    crate::module::generate_module(hir, types, interner, namespace)
        .expect("target import emits")
        .code
}

#[test]
fn target_import_unaliased_binding_emits_namespace_import() {
    let mut interner = Interner::new();
    let hir = target_import_module(&mut interner, "node:fs", &[("fs", None)], false);
    let code = emit(&hir, &TypeTable::new(), &mut interner);
    assert!(code.contains(r#"import * as fs from "node:fs";"#), "{code}");
}

#[test]
fn target_import_namespace_binding_emits_star_as() {
    let mut interner = Interner::new();
    let hir = target_import_module(&mut interner, "node:fs", &[("fs", Some("fs"))], false);
    let code = emit(&hir, &TypeTable::new(), &mut interner);
    assert!(code.contains(r#"import * as fs from "node:fs";"#), "{code}");
}

#[test]
fn target_import_selection_emits_named_import() {
    let mut interner = Interner::new();
    let hir = target_import_module(
        &mut interner,
        "node:fs",
        &[
            ("readFileSync", Some("readFile")),
            ("constants", Some("constants")),
        ],
        true,
    );
    let code = emit(&hir, &TypeTable::new(), &mut interner);
    assert!(
        code.contains(
            r#"import { readFileSync as readFile, constants as constants } from "node:fs";"#
        ),
        "{code}"
    );
}

#[test]
fn target_import_node_builtin_emits_ts_ignore_and_local_omits_it() {
    let mut interner = Interner::new();
    let node_hir = target_import_module(&mut interner, "node:path", &[("p", None)], false);
    let node_code = emit(&node_hir, &TypeTable::new(), &mut interner);
    assert!(
        node_code.contains(
            "// @ts-ignore TS2307: the corpus build does not install Node's type declarations.\nimport * as p from \"node:path\";"
        ),
        "{node_code}"
    );

    let local_hir = target_import_module(&mut interner, "./local.js", &[("local", None)], false);
    let local_code = emit(&local_hir, &TypeTable::new(), &mut interner);
    assert!(
        !local_code.contains("@ts-ignore"),
        "non-node target imports must not suppress type errors: {local_code}"
    );
}

fn e(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

/// One namespace binding (`DefId(2)`) plus a top-level constant holding
/// `value`, so the emitted text is the value's own emission.
fn target_import_constant(
    interner: &mut Interner,
    specifier: &str,
    name: &str,
    value: HirExpression,
) -> HirModule {
    let mut module = target_import_module(interner, specifier, &[(name, None)], false);
    let const_name = interner.intern("slot");
    let ty = value.ty;
    module.items.push(HirItem {
        id: HirId(3),
        def_id: DefId(3),
        annotations: Vec::new(),
        kind: HirItemKind::Constant(radix_hir::HirConst {
            name: const_name,
            ty,
            value,
            mutable: false,
            is_await: false,
            statica: None,
        }),
        span: span(),
    });
    module
}

fn call_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr,
        span: span(),
    }
}

/// Console formatting hands the target-native member to the sink. The member reaches the
/// console as the actual argument (through the ordinary `display.value`
/// render), so any scalar door (`Boolean(..)`, `String(..)`) around it breaks
/// this single contiguous assertion (the corpus `ts-target-bound` form).
#[test]
fn target_import_print_delegates_the_rooted_member() {
    let mut interner = Interner::new();
    let types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let sep = interner.intern("sep");
    let member = e(
        30,
        HirExpressionKind::Field(
            Box::new(e(29, HirExpressionKind::Path(DefId(2)), ignotum)),
            sep,
        ),
        ignotum,
    );
    let print = e(
        32,
        HirExpressionKind::SinkInto {
            sink: Box::new(e(
                31,
                HirExpressionKind::Field(
                    Box::new(e(28, HirExpressionKind::Path(DefId(5)), ignotum)),
                    interner.intern("out"),
                ),
                ignotum,
            )),
            item: Box::new(e(
                33,
                HirExpressionKind::FormatCall(interner.intern("§"), vec![member]),
                types.primitive(Primitive::String),
            )),
        },
        ignotum,
    );
    let mut module = target_import_constant(&mut interner, "node:path", "p", print);
    module.items.insert(
        1,
        HirItem {
            id: HirId(4),
            def_id: DefId(4),
            annotations: vec![],
            span: span(),
            kind: HirItemKind::Import(HirImport {
                path: interner.intern("norma:console"),
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(5),
                    name: interner.intern("console"),
                    alias: None,
                }],
                selective: false,
                target: None,
            }),
        },
    );
    let code = emit(&module, &types, &mut interner);
    assert!(
        code.contains(r#"import * as p from "node:path";"#),
        "namespace import: {code}"
    );
    assert!(
        code.contains(r#"console.out.sink(`${display.value(p.sep, "unknown")}`)"#),
        "the member is the actual console argument, no coercion door around it: {code}"
    );
}

/// The corpus `ts-import-forced` structural door: a nested call chain on the
/// target binding emits verbatim inside the element-wise transfer.
#[test]
fn target_import_structural_door_takes_the_verbatim_call_chain() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ignotum = types.primitive(Primitive::Unknown);
    let textus = types.primitive(Primitive::String);
    let list_text = types.intern(Type::Array(textus));
    let normalize = interner.intern("normalize");
    let split = interner.intern("split");
    let unsplit = e(
        20,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("a//b"))),
        textus,
    );
    let normalized = e(
        21,
        HirExpressionKind::MethodCall(
            Box::new(e(22, HirExpressionKind::Path(DefId(2)), ignotum)),
            normalize,
            Vec::new(),
            vec![call_arg(unsplit)],
            None,
        ),
        ignotum,
    );
    let slash = e(
        23,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("/"))),
        textus,
    );
    let parts = e(
        24,
        HirExpressionKind::MethodCall(
            Box::new(normalized),
            split,
            Vec::new(),
            vec![call_arg(slash)],
            None,
        ),
        ignotum,
    );
    let transfer = e(
        25,
        HirExpressionKind::Conversion {
            source: Box::new(parts),
            target: radix_hir::HirConversionTarget::Type(list_text),
            route: None,
            params: Vec::new(),
            recovery: None,
            implicit: None,
        },
        list_text,
    );
    let module = target_import_constant(&mut interner, "node:path", "p", transfer);
    let code = emit(&module, &types, &mut interner);
    assert!(
        code.contains(r#"Array.from(p.normalize("a//b").split("/") as any[], (v) => String(v))"#),
        "the transfer takes the verbatim chain: {code}"
    );
}
