//! ON-R12 regression: a `LibraryHomeMissing` failure must render its full
//! message — the specifier and the --library-home setup hint — and a
//! position that exists in the file it names. Guards against the coded
//! empty-body form `error[PKG001:missing_library_home]: <file>:<byte>`,
//! where the renderer drops the message and the byte offset masquerades as
//! a line number.

use crate::import_graph::library_resolve_diagnostic;
use crate::library::{EmbeddedCacheError, LibraryResolver};
use radix_module::diagnostics::{
    DiagnosticId, render_expanded_with_pack, render_plain, render_plain_with_pack,
};
use radix_module::locale::LocalePack;
use radix_module::syntax::StmtKind;
use std::fs;
use std::path::PathBuf;

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "radix-program-library-home-missing-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

#[test]
fn library_home_missing_renders_message_hint_and_real_line() {
    let root = temp_root("render");
    let file = root.join("main.fab");
    let source = "functio main() → vacuum {\n    tacet\n}\n\nimporta ex \"prov:mod\" mod\n";
    fs::write(&file, source).expect("write source");

    // Construct the failure through the resolver with no library home.
    let resolver = LibraryResolver::with_optional_home(None);
    let err = resolver
        .resolve("prov:mod")
        .expect_err("no home must fail closed");

    // Attach the failing import's position with source context, exactly as
    // the package-analysis carriage does (`library_imports_from_cached`).
    let lex = radix_module::lexer::lex_with_locale_pack(
        source,
        &radix_module::locale::latin_locale_pack(),
    );
    assert!(lex.success(), "lex failed");
    let parse = radix_module::parser::parse_with_options(
        lex,
        radix_module::parser::ParseOptions {
            allow_bodyless_functions: false,
            ..radix_module::parser::ParseOptions::default()
        },
    );
    assert!(parse.success(), "parse failed");
    let program = parse.program.expect("program");
    let decl = program
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            StmtKind::Import(decl) if parse.interner.resolve(decl.path) == "prov:mod" => Some(decl),
            _ => None,
        })
        .expect("import decl for prov:mod");

    let diagnostic = library_resolve_diagnostic(&file, err).with_source_context(
        &file.display().to_string(),
        source,
        decl.span,
    );
    let _ = fs::remove_dir_all(&root);

    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::MissingLibraryHome),
        "the failure must stay machine-identifiable: {diagnostic:?}"
    );
    let rendered = render_plain(&diagnostic);
    // Assert on the header line: the source snippet below it names the
    // specifier on its own, which would mask a dropped message.
    let header = rendered.lines().next().unwrap_or("");
    assert!(
        header.contains("prov:mod"),
        "rendered header must name the specifier: {rendered}"
    );
    assert!(
        header.contains("--library-home"),
        "rendered header must carry the setup hint: {rendered}"
    );
    let expected_line = source[..decl.span.start as usize]
        .bytes()
        .filter(|&byte| byte == b'\n')
        .count()
        + 1;
    assert!(
        rendered.contains(&format!("{}:{expected_line}", file.display())),
        "rendered location must be a real 1-based line of the file, \
         not a byte offset: {rendered}"
    );
}

fn load_locale_pack(locale: &str) -> LocalePack {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../locale")
        .join(locale)
        .join("pack.toml");
    let source = fs::read_to_string(&path).expect("read locale pack");
    LocalePack::from_toml_str(&source).expect("parse locale pack")
}

#[test]
fn library_home_missing_with_embedded_cache_error_renders_cache_dir_io_error_and_xdg_hint() {
    let file = PathBuf::from("hello.fab");
    let cache_dir = PathBuf::from("/tmp/ro-home/.cache/faber");
    let io_error = "Permission denied (os error 13)";

    let resolver = LibraryResolver::with_optional_home(None)
        .without_in_tree_home()
        .with_embedded_cache_error(Some(EmbeddedCacheError {
            cache_dir: cache_dir.clone(),
            error: io_error.to_owned(),
        }));
    let err = resolver
        .resolve("norma:console")
        .expect_err("unwritable cache must fail");
    let diagnostic = library_resolve_diagnostic(&file, err);

    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::MissingLibraryHome),
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "cache_dir" && arg.value == cache_dir.display().to_string()),
        "expected cache_dir arg: {:?}",
        diagnostic.args
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "error" && arg.value == io_error),
        "expected error arg: {:?}",
        diagnostic.args
    );

    for locale in ["en", "la"] {
        let pack = load_locale_pack(locale);
        let expanded = render_expanded_with_pack(&diagnostic, &pack).expect("render expanded");
        assert!(
            expanded.contains("ro-home/.cache/faber"),
            "{locale} expanded must name cache dir: {expanded}"
        );
        assert!(
            expanded.contains(io_error),
            "{locale} expanded must name I/O error: {expanded}"
        );
        assert!(
            expanded.contains("XDG_CACHE_HOME"),
            "{locale} expanded must mention XDG_CACHE_HOME: {expanded}"
        );
        assert!(
            !expanded.contains("missing placeholder"),
            "{locale} expanded must not fall back for missing placeholder: {expanded}"
        );

        let plain_pack = render_plain_with_pack(&diagnostic, &pack).expect("render plain");
        assert!(plain_pack.contains("ro-home/.cache/faber"), "{plain_pack}");
        assert!(plain_pack.contains(io_error), "{plain_pack}");
        assert!(plain_pack.contains("XDG_CACHE_HOME"), "{plain_pack}");
    }

    // Without an embedded cache error, optional placeholders stay silent cleanly.
    let plain_err = LibraryResolver::with_optional_home(None)
        .resolve("prov:mod")
        .expect_err("no home must fail");
    let plain_diag = library_resolve_diagnostic(&file, plain_err);
    for locale in ["en", "la"] {
        let pack = load_locale_pack(locale);
        let expanded = render_expanded_with_pack(&plain_diag, &pack).expect("render expanded");
        assert!(
            !expanded.contains("XDG_CACHE_HOME"),
            "{locale} without cache error must not mention XDG_CACHE_HOME: {expanded}"
        );
        assert!(
            !expanded.contains("missing placeholder"),
            "{locale} without cache error must render cleanly: {expanded}"
        );
    }
}
