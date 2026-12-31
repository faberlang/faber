use super::{detect_module_name_collisions, module_segments_for_file, sanitize_rust_module_ident};
use crate::PackageFile;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

#[test]
fn sanitize_maps_worktree_hyphen_slug_to_valid_ident() {
    assert_eq!(sanitize_rust_module_ident("faber-hir-v1"), "faber_hir_v1");
    assert_eq!(
        sanitize_rust_module_ident("factory/faber-hir-v1"),
        "factory_faber_hir_v1"
    );
    assert_eq!(sanitize_rust_module_ident("echo"), "echo");
    assert_eq!(sanitize_rust_module_ident("123pkg"), "m_123pkg");
    assert_eq!(sanitize_rust_module_ident("---"), "m");
    assert_eq!(sanitize_rust_module_ident(""), "m");
    assert_eq!(sanitize_rust_module_ident("gnu"), "gnu");
}

#[test]
fn module_segments_outside_declared_roots_use_only_stable_leaf_name() {
    let workspace_root = PathBuf::from("/")
        .join("tmp")
        .join("faberlang")
        .join("worktrees")
        .join("faber-hir-v1");
    let source_root = workspace_root.join("pkgs/coreutils/packages/echo");
    let file = workspace_root.join("pkgs/coreutils/common/gnu/format.fab");
    assert_eq!(
        module_segments_for_file(&source_root, &file, None, &BTreeMap::new()),
        vec!["format".to_owned()]
    );
}

#[test]
fn template_modules_use_alias_and_relative_path_with_source_suffix_rules() {
    let root = std::env::temp_dir().join(format!(
        "radix-module-template-name-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let base = root.join("shared");
    fs::create_dir_all(base.join("nested")).unwrap();
    fs::write(base.join("nested/main.fab"), "").unwrap();
    fs::write(base.join("nested/helper.proba"), "").unwrap();
    let templates = BTreeMap::from([("stable-alias".to_owned(), base.clone())]);
    let source_root = root.join("package/src");

    assert_eq!(
        module_segments_for_file(
            &source_root,
            &base.join("nested/main.fab"),
            None,
            &templates,
        ),
        vec!["stable_alias".to_owned(), "nested".to_owned()]
    );
    assert_eq!(
        module_segments_for_file(
            &source_root,
            &base.join("nested/helper.proba"),
            None,
            &templates,
        ),
        vec![
            "stable_alias".to_owned(),
            "nested".to_owned(),
            "helper_proba".to_owned()
        ]
    );
    let _ = fs::remove_dir_all(root);
}

#[test]
fn module_segments_map_proba_to_distinct_test_module() {
    let source_root = PathBuf::from("/pkg/src");
    let product = source_root.join("math.fab");
    let tests = source_root.join("math.proba");
    assert_eq!(
        module_segments_for_file(&source_root, &product, None, &BTreeMap::new()),
        vec!["math".to_owned()]
    );
    assert_eq!(
        module_segments_for_file(&source_root, &tests, None, &BTreeMap::new()),
        vec!["math_proba".to_owned()]
    );
}

#[test]
fn colliding_module_identities_are_refused_with_both_files_named() {
    // Sanitization trims underscores, so `twin_.fab` and `_twin.fab` derive
    // one module identity; the refusal names the identity and both files.
    let parse_file = |path: &str, segments: &[&str]| {
        // Empty body: no keyword surface to read, so pack-less lexing names no locale.
        let lex = radix_module::lexer::lex("");
        let parse = radix_module::parser::parse(lex);
        PackageFile {
            path: PathBuf::from(path),
            module_segments: segments.iter().map(ToString::to_string).collect(),
            raw_source: String::new(),
            source: String::new(),
            body_byte_offset: 0,
            has_program: false,
            ir_sections: Vec::new(),
            section_warnings: Vec::new(),
            frontmatter: None,
            locale_pack: None,
            locale_declared: false,
            edition: radix_module::diagnostics::Edition::DEFAULT,
            program: parse.program.expect("program"),
            interner: parse.interner,
            library_imports: Vec::new(),
            expanded_library_imports: Vec::new(),
            default_import_names: std::collections::BTreeMap::new(),
        }
    };
    let files = vec![
        parse_file("/pkg/src/_twin.fab", &["twin"]),
        parse_file("/pkg/src/twin_.fab", &["twin"]),
    ];
    let collisions = detect_module_name_collisions(&files);
    assert_eq!(collisions.len(), 1, "one collision, not one per file");
    let diag = &collisions[0];
    assert_eq!(diag.code, Some("PKG001"));
    assert!(
        diag.args
            .contains(&radix_module::diagnostics::DiagnosticArg::new(
                "issue",
                "package_module_name_collision"
            ))
    );
    assert!(
        diag.args
            .contains(&radix_module::diagnostics::DiagnosticArg::new(
                "module", "twin"
            ))
    );
    assert!(
        diag.args
            .contains(&radix_module::diagnostics::DiagnosticArg::new(
                "prior",
                "/pkg/src/_twin.fab"
            )),
        "the first file the identity claimed is named: {:?}",
        diag.args
    );
    assert_eq!(diag.file, "/pkg/src/twin_.fab");

    // The entry claims its identity like any other file: a root mod.fab would replace the entry's
    // node and the entry's code would silently drop from every artifact.
    let root_modules = vec![
        parse_file("/pkg/src/main.fab", &[]),
        parse_file("/pkg/src/mod.fab", &[]),
    ];
    let entry_collisions = detect_module_name_collisions(&root_modules);
    assert_eq!(entry_collisions.len(), 1);
    assert!(
        entry_collisions[0]
            .args
            .contains(&radix_module::diagnostics::DiagnosticArg::new(
                "module", "__init__"
            )),
        "the empty identity is refused under its __init__ spelling: {:?}",
        entry_collisions[0].args
    );
    assert_eq!(entry_collisions[0].file, "/pkg/src/mod.fab");

    // Distinct identities collide with nothing.
    let distinct = vec![
        parse_file("/pkg/src/_twin.fab", &["twin"]),
        parse_file("/pkg/src/twin_.fab", &["other"]),
    ];
    assert!(detect_module_name_collisions(&distinct).is_empty());
}
