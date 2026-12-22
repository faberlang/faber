//! Target-native imports are refused by the Rust emitter until their lowering
//! has a Rust representation.

use radix_hir::{DefId, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirModule};
use radix_lexer::{Interner, Span};
use radix_syntax::Visibility;
use radix_types::TypeTable;

fn target_import(interner: &mut Interner, target: &str, specifier: &str) -> HirModule {
    let path = interner.intern(specifier);
    let target = interner.intern(target);
    let name = interner.intern("path");
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(1),
            def_id: DefId(1),
            kind: HirItemKind::Import(HirImport {
                path,
                visibility: Visibility::Private,
                items: vec![HirImportItem {
                    def_id: DefId(2),
                    name,
                    alias: None,
                }],
                selective: false,
                target: Some(target),
            }),
            span: Span::new(0, 1),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn rust_target_import_emission_reports_deferred_issue_and_specifier() {
    let mut interner = Interner::new();
    let hir = target_import(&mut interner, "rust", "node:path");
    let error = crate::generate_module(&hir, &TypeTable::new(), &interner)
        .expect_err("target-native imports are not yet lowered to Rust");

    let arg = |name: &str| {
        error
            .args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str())
            .unwrap_or_else(|| panic!("missing {name} argument: {error:?}"))
    };
    assert_eq!(arg("issue"), "rust_target_import_deferred");
    assert_eq!(arg("specifier"), "node:path");
}

#[test]
fn rust_prelude_does_not_synthesize_use_for_target_imports() {
    let mut interner = Interner::new();
    let hir = target_import(&mut interner, "rust", "node:path");
    let codegen = crate::RustCodegen::new(&hir, &interner);
    assert!(crate::prelude::collect_hir_imports(&codegen, &hir, None).is_empty());
}
