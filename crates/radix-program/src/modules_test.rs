use super::{detect_module_name_collisions, module_segments_for_file, sanitize_rust_module_ident};
use crate::PackageFile;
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
fn module_segments_sanitize_outside_source_root_absolute_hyphen_path() {
    // Outside-package shared files (e.g. coreutils common/) fall back to the
    // absolute path when strip_prefix fails. Hyphenated worktree slugs must still
    // emit legal Rust module segments.
    let workspace_root = PathBuf::from("/")
        .join("tmp")
        .join("faberlang")
        .join("worktrees")
        .join("faber-hir-v1");
    let source_root = workspace_root.join("pkgs/coreutils/packages/echo");
    let file = workspace_root.join("pkgs/coreutils/common/gnu/format.fab");
    let segments = module_segments_for_file(&source_root, &file, None);
    assert!(
        segments
            .iter()
            .all(|s| s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')),
        "every segment must be a Rust-safe ident, got {segments:?}"
    );
    assert!(
        segments.iter().any(|s| s == "faber_hir_v1"),
        "expected sanitized worktree slug in {segments:?}"
    );
    assert!(
        !segments.iter().any(|s| s.contains('-')),
        "no raw hyphens allowed in {segments:?}"
    );
    assert_eq!(segments.last().map(String::as_str), Some("format"));
}

#[test]
fn module_segments_map_proba_to_distinct_test_module() {
    let source_root = PathBuf::from("/pkg/src");
    let product = source_root.join("math.fab");
    let tests = source_root.join("math.proba");
    assert_eq!(
        module_segments_for_file(&source_root, &product, None),
        vec!["math".to_owned()]
    );
    assert_eq!(
        module_segments_for_file(&source_root, &tests, None),
        vec!["math_proba".to_owned()]
    );
}

#[test]
fn colliding_module_identities_are_refused_with_both_files_named() {
    // Sanitization trims underscores, so `twin_.fab` and `_twin.fab` derive
    // one module identity; the refusal names the identity and both files.
    let parse_file = |path: &str, segments: &[&str]| {
        let lex = radix_module::lexer::lex("");
        let parse = radix_module::parser::parse(lex);
        PackageFile {
            path: PathBuf::from(path),
            module_segments: segments.iter().map(|s| s.to_string()).collect(),
            raw_source: String::new(),
            source: String::new(),
            body_byte_offset: 0,
            frontmatter: None,
            locale_pack: None,
            locale_declared: false,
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
    assert_eq!(diag.code.as_deref(), Some("PKG001"));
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
    assert!(diag.file == "/pkg/src/twin_.fab");

    // The entry claims its identity like any other file: the graph keys nodes
    // by segments, so a root mod.fab would replace the entry's node and the
    // entry's code would silently drop from every artifact.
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
    assert!(entry_collisions[0].file == "/pkg/src/mod.fab");

    // Distinct identities collide with nothing.
    let distinct = vec![
        parse_file("/pkg/src/_twin.fab", &["twin"]),
        parse_file("/pkg/src/twin_.fab", &["other"]),
    ];
    assert!(detect_module_name_collisions(&distinct).is_empty());
}
