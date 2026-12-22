use super::*;

// ── EOT-2W selective-import use-line contract ────────────────────────────

/// `importa ex "./auxilium" fixum saluta ut output, vale` as bare HIR.
fn selective_program(
    interner: &mut radix_lexer::Interner,
    path: &str,
) -> (HirModule, DefId, DefId) {
    use radix_hir::{HirId, HirImport, HirImportItem, HirItem};

    let path_sym = interner.intern(path);
    let saluta = interner.intern("saluta");
    let output = interner.intern("output");
    let vale = interner.intern("vale");

    let program = HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(10),
            def_id: DefId(10),
            kind: HirItemKind::Import(HirImport {
                path: path_sym,
                visibility: radix_syntax::Visibility::Private,
                items: vec![
                    HirImportItem {
                        def_id: DefId(11),
                        name: saluta,
                        alias: Some(output),
                    },
                    HirImportItem {
                        def_id: DefId(12),
                        name: vale,
                        alias: None,
                    },
                ],
                selective: true,
                target: None,
            }),
            span: radix_lexer::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    (program, DefId(11), DefId(12))
}

#[test]
fn selective_imports_emit_imported_value_use_lines() {
    let mut interner = radix_lexer::Interner::new();
    let (program, _, _) = selective_program(&mut interner, "./auxilium");
    let codegen = RustCodegen::new(&program, &interner);

    let imports = collect_hir_imports(&codegen, &program, None);
    assert_eq!(
        imports,
        BTreeSet::from([
            "crate::auxilium::saluta as output".to_owned(),
            "crate::auxilium::vale".to_owned(),
        ]),
        "selective bindings must emit the imported-value `use` form with the \
         caller-owned alias in source order"
    );
}

#[test]
fn selective_import_unused_binding_suppressed_per_binding() {
    // Unused suppression is per binding: only `vale` (DefId 12) is used, so
    // the `saluta` use line disappears while the used binding survives.
    let mut interner = radix_lexer::Interner::new();
    let (program, _, vale_def) = selective_program(&mut interner, "./auxilium");
    let codegen = RustCodegen::new(&program, &interner);

    let used = FxHashSet::from_iter([vale_def]);
    let imports = collect_hir_imports(&codegen, &program, Some(&used));
    assert_eq!(
        imports,
        BTreeSet::from(["crate::auxilium::vale".to_owned()]),
        "only the unused binding may be suppressed"
    );
}

#[test]
fn selective_provider_import_derives_in_crate_module_path() {
    // Provider specifiers (`norma:consolum`) name modules the product
    // assembles in-crate (`crate::consolum::write_line`), so the selective
    // use line derives its module path from the specifier.
    let mut interner = radix_lexer::Interner::new();
    let (program, _, _) = selective_program(&mut interner, "norma:consolum");
    let codegen = RustCodegen::new(&program, &interner);

    let imports = collect_hir_imports(&codegen, &program, None);
    assert_eq!(
        imports,
        BTreeSet::from([
            "crate::consolum::saluta as output".to_owned(),
            "crate::consolum::vale".to_owned(),
        ]),
        "provider selective imports must derive the in-crate module path"
    );
}

#[test]
fn selective_identity_alias_collapses_to_plain_item_use() {
    let mut interner = radix_lexer::Interner::new();
    let vale = interner.intern("vale");
    let program = HirModule {
        items: vec![radix_hir::HirItem {
            annotations: Vec::new(),
            id: radix_hir::HirId(10),
            def_id: DefId(10),
            kind: radix_hir::HirItemKind::Import(radix_hir::HirImport {
                path: interner.intern("./auxilium"),
                visibility: radix_syntax::Visibility::Private,
                items: vec![radix_hir::HirImportItem {
                    def_id: DefId(12),
                    name: vale,
                    alias: Some(vale),
                }],
                selective: true,
                target: None,
            }),
            span: radix_lexer::Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new(&program, &interner);

    let imports = collect_hir_imports(&codegen, &program, None);
    assert_eq!(
        imports,
        BTreeSet::from(["crate::auxilium::vale".to_owned()]),
        "an explicit identity alias must emit the plain item use, not `as`"
    );
}

#[test]
fn selective_use_path_rejects_underivable_specifiers() {
    assert_eq!(
        selective_use_path("./auxilium").as_deref(),
        Some("crate::auxilium")
    );
    assert_eq!(
        selective_use_path("norma:consolum").as_deref(),
        Some("crate::consolum")
    );
    assert_eq!(
        selective_use_path("triga:graph/object").as_deref(),
        Some("crate::graph::object")
    );
    assert_eq!(selective_use_path("norma:"), None, "empty module segment");
    assert_eq!(selective_use_path("@"), None, "external specifier");
}

// ── S-B2 use-line segments derive from the shared module-naming policy ────

#[test]
fn hostile_import_path_segments_cannot_escape_use_line_text() {
    // `importa ex "…"` stores the path verbatim, so a segment carrying `"`,
    // `;`, and space must render through the shared module-naming policy —
    // the same policy that names `pub mod` for the imported file — never raw
    // into `use crate::…;`. Pre-fix, the raw segment lands verbatim in the
    // use line: an item-level Rust injection surface (S-B2).
    let mut interner = radix_lexer::Interner::new();
    let (program, _, _) = selective_program(&mut interner, "./x\"; static I");
    let codegen = RustCodegen::new(&program, &interner);

    let imports = collect_hir_imports(&codegen, &program, None);
    assert_eq!(
        imports,
        BTreeSet::from([
            "crate::x___static_I::saluta as output".to_owned(),
            "crate::x___static_I::vale".to_owned(),
        ]),
        "hostile path segments must derive through the shared module-naming policy"
    );
    for line in &imports {
        let path = line.strip_prefix("crate::").expect("crate-rooted path");
        let path = path
            .split_whitespace()
            .next()
            .expect("path before item name");
        for segment in path.split("::") {
            assert!(
                !segment.contains('"')
                    && !segment.contains(';')
                    && !segment.contains(' ')
                    && segment
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_'),
                "use-line segment must be [A-Za-z0-9_]+ only, got {segment:?} in {line:?}"
            );
        }
    }
}

#[test]
fn hostile_provider_segments_derive_through_shared_sanitizer() {
    // Provider specifiers (`norma:…`) whose module text carries `"`, `;`,
    // space take the provider branch of the path derivation; segments there
    // derive through the same shared policy (S-B2).
    let mut interner = radix_lexer::Interner::new();
    let (program, _, _) = selective_program(&mut interner, "norma:x\"; static I");
    let codegen = RustCodegen::new(&program, &interner);

    let imports = collect_hir_imports(&codegen, &program, None);
    assert_eq!(
        imports,
        BTreeSet::from([
            "crate::x___static_I::saluta as output".to_owned(),
            "crate::x___static_I::vale".to_owned(),
        ]),
        "hostile provider segments must derive through the shared module-naming policy"
    );
}

#[test]
fn import_path_derivation_sanitizes_every_segment() {
    // Hostile shapes: every segment of the derived use-line path is
    // identifier-only.
    assert_eq!(
        normalize_import_path("./x\"; static I"),
        "crate::x___static_I"
    );
    assert_eq!(
        selective_use_path("norma:x\"; static I").as_deref(),
        Some("crate::x___static_I")
    );
    // Degenerate all-hostile input derives the policy's `m` shape — the same
    // name the assembler's `pub mod` emission would give that file.
    assert_eq!(normalize_import_path("./---"), "crate::m");
    // Benign shapes stay byte-identical (regression guard for the policy move).
    assert_eq!(normalize_import_path("./auxilium"), "crate::auxilium");
    assert_eq!(
        selective_use_path("norma:consolum").as_deref(),
        Some("crate::consolum")
    );
    assert_eq!(
        selective_use_path("triga:graph/object").as_deref(),
        Some("crate::graph::object")
    );
}
