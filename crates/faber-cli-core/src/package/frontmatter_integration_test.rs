//! Frontmatter integration tests for package loading and compilation.
//!
//! These tests exercise frontmatter peeling, validation, manifest conflict
//! detection, group/sectio module-tree routing, and test-selection defaults
//! at the `load_package` / `compile_package` API level.
//!
//! Unit-level frontmatter tests live in `frontmatter_test.rs`.

use super::library_resolver_from_config;
use super::test_support::{diagnostic_has_arg, diagnostic_has_id, test_temp_dir};
use radix::module::diagnostics::DiagnosticId;
use radix::module::driver::Config;
use radix::program::analyze::AnalysisSeams;
use radix::program::discovery::PackageSpec;
use radix::program::emit::compile_package as compile_package_direct;
use radix::program::library::LibraryResolver;
use std::fs;
use std::path::Path;

fn seams() -> AnalysisSeams {
    crate::package::faber_analysis_seams()
}

fn compile_with_faber_seams(config: &Config, input: &Path) -> radix::module::CompileResult {
    compile_package_direct(config, input, &crate::package::faber_emission_seams())
}

fn discover_package(
    input: &Path,
) -> Result<PackageSpec, Box<radix::module::diagnostics::Diagnostic>> {
    crate::package::discover_package(input)
}

fn load_with_faber_seams(
    spec: &PackageSpec,
    resolver: &LibraryResolver,
) -> Result<Vec<radix::program::PackageFile>, Vec<radix::module::diagnostics::Diagnostic>> {
    let config = Config::default();
    radix::program::analyze::load_package_with_config(
        spec,
        resolver,
        &config,
        false,
        None,
        &seams(),
    )
}

// ---------------------------------------------------------------------------
// Frontmatter peeling
// ---------------------------------------------------------------------------

#[test]
fn load_package_peels_frontmatter_before_parse() {
    let dir = test_temp_dir("frontmatter-peel");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"+++
sectio = "smoke"
group = "demo.entry"
+++

main { print "peeled" }
"#,
    )
    .expect("write entry");

    let config = Config::default();
    let spec = discover_package(&entry).expect("package");
    let files = load_with_faber_seams(&spec, &library_resolver_from_config(&config)).expect("load");
    let file = files
        .iter()
        .find(|file| file.path == entry)
        .expect("entry file");

    assert!(!file.source.contains("+++"));
    assert!(!file.source.contains("sectio"));
    assert!(file.raw_source.contains("+++"));
    assert_eq!(
        file.frontmatter.as_ref().and_then(|fm| fm.sectio()),
        Some("smoke")
    );
    assert_eq!(
        file.frontmatter.as_ref().and_then(|fm| fm.group()),
        Some("demo.entry")
    );
    assert_eq!(file.module_segments, vec!["demo", "entry"]);
}

#[test]
fn load_package_selects_reader_pack_per_file_before_lexing() {
    let dir = test_temp_dir("frontmatter-per-file-locale");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"import from "./latin" latin

main {
    print latin.salutatio()
}
"#,
    )
    .expect("write English entry");
    let latin = dir.join("latin.fab");
    fs::write(
        &latin,
        r#"+++
locale = "la"
+++

functio salutatio() → textus {
    redde "salve"
}
"#,
    )
    .expect("write Latin sibling");

    let config = Config::default();
    let spec = discover_package(&entry).expect("package");
    let files = load_with_faber_seams(&spec, &library_resolver_from_config(&config)).expect("load");
    let entry_file = files
        .iter()
        .find(|file| file.path == entry)
        .expect("entry file");
    let latin_file = files
        .iter()
        .find(|file| file.path == latin)
        .expect("Latin file");

    assert_eq!(
        entry_file
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("en")
    );
    assert_eq!(
        latin_file
            .locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("la")
    );
}

#[test]
fn package_diagnostics_use_physical_frontmatter_lines() {
    let dir = test_temp_dir("frontmatter-diagnostic-lines");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "+++\nlocale = \"en\"\nsectio = \"smoke\"\n+++\n\nmain {\n    print missing\n}\n",
    )
    .expect("write diagnostic fixture");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic_has_id(diagnostic, DiagnosticId::UndefinedName))
        .expect("undefined name diagnostic");
    assert_eq!(diagnostic.line, Some(7));
    assert_eq!(diagnostic.source_line.as_deref(), Some("    print missing"));
    assert!(diagnostic.file.ends_with("main.fab"));
    assert!(diagnostic.phase.to_string().contains("analysis"));
}

// ---------------------------------------------------------------------------
// Frontmatter validation
// ---------------------------------------------------------------------------

#[test]
fn load_package_rejects_invalid_frontmatter_toml() {
    let dir = test_temp_dir("frontmatter-invalid");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r"+++
sectio = 
+++

main {}
",
    )
    .expect("write entry");

    let config = Config::default();
    let spec = discover_package(&entry).expect("package");
    let result = load_with_faber_seams(&spec, &library_resolver_from_config(&config));
    assert!(result.is_err());
    let err = result.err().expect("diagnostics");
    assert!(
        err.iter()
            .any(|diag| diagnostic_has_id(diag, DiagnosticId::InvalidFrontmatter))
    );
}

#[test]
fn load_package_rejects_frontmatter_manifest_build_conflict() {
    let dir = test_temp_dir("frontmatter-manifest-conflict");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "conflict-demo"

[paths]
entry = "main.fab"

[build]
target = "rust"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/main.fab"),
        r#"+++
[build]
target = "ts"
+++

main {}
"#,
    )
    .expect("entry");

    let config = Config::default();
    let spec = discover_package(dir.path()).expect("package");
    let result = load_with_faber_seams(&spec, &library_resolver_from_config(&config));
    assert!(result.is_err());
    let err = result.err().expect("diagnostics");
    assert!(err.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "frontmatter_manifest_override")
            && diagnostic_has_arg(diag, "frontmatter", "[build].target")
            && diagnostic_has_arg(diag, "frontmatter_value", "ts")
            && diagnostic_has_arg(diag, "manifest", "target")
            && diagnostic_has_arg(diag, "manifest_value", "rust")
    }));
}

// ---------------------------------------------------------------------------
// Frontmatter group / module tree
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Frontmatter test selection defaults
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

#[test]
fn load_package_accepts_empty_frontmatter_delimiters() {
    let dir = test_temp_dir("frontmatter-empty");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"+++
+++

main { print "empty-frontmatter" }
"#,
    )
    .expect("write entry");

    let config = Config::default();
    let spec = discover_package(&entry).expect("package");
    let files = load_with_faber_seams(&spec, &library_resolver_from_config(&config)).expect("load");
    let file = files
        .iter()
        .find(|file| file.path == entry)
        .expect("entry file");

    // An empty frontmatter block produces Some(FileFrontmatter({}));
    // the source body is still peeled of the delimiter lines.
    assert!(
        file.frontmatter.is_some(),
        "empty frontmatter produces an empty map"
    );
    assert!(!file.source.contains("+++"));
}

#[test]
fn load_package_accepts_frontmatter_with_only_comment_fields() {
    let dir = test_temp_dir("frontmatter-comment-only");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"+++
# this is a comment
# another comment
+++

main { print "comment-frontmatter" }
"#,
    )
    .expect("write entry");

    let config = Config::default();
    let spec = discover_package(&entry).expect("package");
    let files = load_with_faber_seams(&spec, &library_resolver_from_config(&config)).expect("load");
    let file = files
        .iter()
        .find(|file| file.path == entry)
        .expect("entry file");

    // Comments-only frontmatter produces Some(FileFrontmatter({}));
    assert!(
        file.frontmatter.is_some(),
        "comment-only frontmatter produces an empty map"
    );
    assert!(!file.source.contains("+++"));
}

// ---------------------------------------------------------------------------
// Library packages without paths.entry
// ---------------------------------------------------------------------------
