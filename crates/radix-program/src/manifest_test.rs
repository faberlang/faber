//! Tests for the compiler-view manifest projection (radix-program, `RP2a`).
//!
//! The product-only device-backend projection tests stay in faber (product
//! view); this file covers the moved compiler surface: projection parsing
//! (including tolerance of product-only sections) and build-target mapping.

use crate::manifest::*;
use radix_module::codegen::Target;
use radix_module::diagnostics::Edition;
use radix_module::diagnostics::{DiagnosticId, DiagnosticPhase};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir(label: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("radix-program-manifest-{label}-{nonce}"));
    fs::create_dir_all(&path).expect("create temp dir");
    path
}

#[test]
fn projection_parses_compiler_fields() {
    let manifest: FaberManifest = toml::from_str(
        r#"
[package]
name = "demo"
version = "0.2.0"
edition = "hyginus"

[paths]
source = "src"
entry = "main.fab"

[paths.templates]
gnu = "../common/gnu"

[library]
provider = "demo"

[build]
target = "rust"
kind = "bin"

[locale]
locale = "en"
pack = "packs/en"

[target.rust]
host = "native"
bindings = "bindings.toml"

[target.rust.dependencies]
serde = "1.0"

[dependencies]
norma = "0.1.0"
"#,
    )
    .expect("compiler projection parses");
    assert_eq!(manifest.package.name, "demo");
    assert_eq!(manifest.package.version, "0.2.0");
    assert_eq!(manifest.package.edition, "hyginus");
    assert_eq!(manifest.paths.source, "src");
    assert_eq!(manifest.paths.entry.as_deref(), Some("main.fab"));
    assert_eq!(
        manifest.paths.templates.get("gnu").map(String::as_str),
        Some("../common/gnu")
    );
    let library = manifest.library.expect("library table");
    assert_eq!(library.provider, "demo");
    assert_eq!(manifest.build.target.as_deref(), Some("rust"));
    assert_eq!(manifest.build.kind, "bin");
    assert_eq!(manifest.locale.locale.as_deref(), Some("en"));
    assert_eq!(manifest.locale.pack.as_deref(), Some("packs/en"));
    let rust_target = manifest.target.get("rust").expect("target.rust");
    assert_eq!(rust_target.host, Some(ManifestRustHost::Native));
    assert_eq!(rust_target.bindings.as_deref(), Some("bindings.toml"));
    assert_eq!(
        rust_target.dependencies.get("serde").map(String::as_str),
        Some("1.0")
    );
    assert_eq!(
        manifest.dependencies.get("norma").map(String::as_str),
        Some("0.1.0")
    );
}

#[test]
fn projection_tolerates_product_only_sections() {
    let manifest: FaberManifest = toml::from_str(
        r#"
[package]
name = "demo"

[device]
device = "auto"
steps = 250

[product]
kind = "browser-app"
emit = "typescript"
out = "dist"
templates = "pages"
styles = "styles"
public = "public"
assets_manifest = "assets.json"
controllers_json = "controllers.json"

[format]
policy = "pretty-v1"

[dispatch]
providers = ["norma"]
"#,
    )
    .expect("product-only sections are tolerated by the compiler projection");
    assert_eq!(manifest.package.name, "demo");
    assert!(manifest.dependencies.is_empty());
}

#[test]
fn projection_applies_defaults() {
    let manifest: FaberManifest =
        toml::from_str("[package]\nname = \"demo\"\n").expect("defaults apply");
    assert_eq!(manifest.package.version, "0.1.0");
    assert_eq!(manifest.package.edition, "balbus");
    assert_eq!(manifest.paths.source, "src");
    assert!(manifest.paths.entry.is_none());
    assert!(manifest.paths.templates.is_empty());
    assert!(manifest.library.is_none());
    assert_eq!(manifest.build.kind, "bin");
    assert_eq!(manifest.build.target, None);
    assert_eq!(manifest.build.targets, [] as [String; 0]);
    assert_eq!(manifest.locale.locale, None);
    assert!(manifest.target.is_empty());
    assert!(manifest.dependencies.is_empty());
}

#[test]
fn library_home_paths_key_parses_and_defaults_to_none() {
    let manifest: FaberManifest = toml::from_str(
        "[package]\nname = \"demo\"\n\n[paths]\nsource = \"src\"\nlibrary_home = \"../libs\"\n",
    )
    .expect("library_home key parses");
    assert_eq!(manifest.paths.library_home.as_deref(), Some("../libs"));

    let manifest: FaberManifest =
        toml::from_str("[package]\nname = \"demo\"\n\n[paths]\nsource = \"src\"\n")
            .expect("paths without library_home parses");
    assert!(manifest.paths.library_home.is_none());
}

#[test]
fn projection_rejects_unknown_compiler_fields() {
    let err = toml::from_str::<FaberManifest>(
        r#"
[package]
name = "demo"
namme = "typo"
"#,
    )
    .expect_err("unknown compiler fields fail closed");
    assert!(err.to_string().contains("namme"), "diagnostic: {err:?}");
}

#[test]
fn read_manifest_parses_projection_from_disk() {
    let root = temp_dir("parse");
    let manifest_path = root.join("faber.toml");
    fs::write(
        &manifest_path,
        "[package]\nname = \"demo\"\n\n[device]\ndevice = \"auto\"\n",
    )
    .expect("write manifest");
    let manifest = read_manifest(&manifest_path).expect("read compiler projection");
    assert_eq!(manifest.package.name, "demo");
}

#[test]
fn read_manifest_rejects_missing_file() {
    let path = Path::new("/nonexistent/faber.toml");
    let err = read_manifest(path).expect_err("missing file fails");
    assert_eq!(err.phase, DiagnosticPhase::Io);
    assert_eq!(err.file, path.display().to_string());
}

#[test]
fn build_target_maps_supported_spellings() {
    assert_eq!(
        manifest_build_target(None, Path::new("faber.toml")).expect("portable default"),
        Target::HirFhir
    );
    assert_eq!(
        manifest_build_target(Some("rust"), Path::new("faber.toml")).expect("rust"),
        Target::HirRust
    );
    assert_eq!(
        manifest_build_target(Some("fhir"), Path::new("faber.toml")).expect("fhir"),
        Target::HirFhir
    );
    assert_eq!(
        manifest_build_target(Some("ts"), Path::new("faber.toml")).expect("ts"),
        Target::HirTypeScript
    );
    assert_eq!(
        manifest_build_target(Some("typescript"), Path::new("faber.toml")).expect("typescript"),
        Target::HirTypeScript
    );
    assert_eq!(
        manifest_build_target(Some("scena"), Path::new("faber.toml")).expect("scena"),
        Target::MirScena
    );
    assert_eq!(
        manifest_build_target(Some("clif"), Path::new("faber.toml")).expect("clif"),
        Target::MirClif
    );
    assert!(manifest_build_target(Some("llvm-host"), Path::new("faber.toml")).is_err());
    assert!(manifest_build_target(Some("llvm-text"), Path::new("faber.toml")).is_err());
}

#[test]
fn build_target_rejects_retired_fmir_spellings() {
    for spelling in ["fmir", "fmir-text"] {
        let err = manifest_build_target(Some(spelling), Path::new("faber.toml"))
            .expect_err("retired target must be rejected");
        assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
        assert_eq!(err.issue(), Some("package_build_target_unsupported"));
        assert!(!accepted_arg(&err).split(", ").any(|s| s == spelling));
    }
}

#[test]
fn build_target_trims_spelling() {
    assert_eq!(
        manifest_build_target(Some("  rust  "), Path::new("faber.toml")).expect("trimmed"),
        Target::HirRust
    );
}

#[test]
fn build_target_rejects_unsupported_spelling() {
    let err = manifest_build_target(Some("ada"), Path::new("faber.toml"))
        .expect_err("unsupported value must fail closed");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert_eq!(err.issue(), Some("package_build_target_unsupported"));
    assert_eq!(
        err.args
            .iter()
            .find(|arg| arg.name == "target")
            .map(|arg| arg.value.as_str()),
        Some("ada")
    );
    // The diagnostic names the accepted vocabulary (design note): a rejected
    // spelling must tell the declarer what the manifest does accept.
    let accepted = accepted_arg(&err);
    assert!(accepted.split(", ").any(|spelling| spelling == "go"));
}

fn accepted_arg(err: &radix_module::diagnostics::Diagnostic) -> &str {
    err.args
        .iter()
        .find(|arg| arg.name == "accepted")
        .map(|arg| arg.value.as_str())
        .expect("build-target rejection carries the accepted vocabulary")
}

#[test]
fn build_target_accepts_the_cli_vocabulary() {
    // design note: every canonical spelling the product CLI accepts for `-t` is
    // declarable — the manifest cannot know less than the build command.
    for (spelling, expected) in [
        ("go", Target::HirGo),
        ("swift", Target::HirSwift),
        ("python", Target::HirPython),
        ("faber", Target::HirFaber),
        ("wasm-text", Target::MirWasm),
        ("metal", Target::MirMetal),
        ("c", Target::HirC),
    ] {
        assert_eq!(
            manifest_build_target(Some(spelling), Path::new("faber.toml"))
                .unwrap_or_else(|err| panic!("spelling '{spelling}' rejected: {err:?}")),
            expected
        );
    }
}

#[test]
fn build_target_rejects_internal_targets_with_the_rule_named() {
    // design note: the only exclusions are compiler-internal targets with no
    // package build route, and the diagnostic says why.
    for internal in ["stepper", "amd"] {
        let err = manifest_build_target(Some(internal), Path::new("faber.toml"))
            .expect_err("internal spelling must be rejected");
        assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
        assert_eq!(err.issue(), Some("package_build_target_internal"));
        assert_eq!(
            err.args
                .iter()
                .find(|arg| arg.name == "target")
                .map(|arg| arg.value.as_str()),
            Some(internal)
        );
        // The exclusion rule is the issue identity above; the declarer is
        // still told what the manifest accepts.
        assert!(
            accepted_arg(&err)
                .split(", ")
                .any(|spelling| spelling == "go")
        );
    }
}

fn manifest_with_target_tables(tables: &str) -> FaberManifest {
    toml::from_str(&format!("[package]\nname = \"demo\"\n{tables}")).expect("manifest parses")
}

#[test]
fn target_tables_reject_unknown_key_naming_it_and_the_accepted_spellings() {
    let manifest = manifest_with_target_tables("\n[target.wgsl]\nbindings = \"b.toml\"\n");
    let err = validate_target_tables(&manifest.target, Path::new("faber.toml"))
        .expect_err("an unknown [target.<key>] must fail validation");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert_eq!(err.issue(), Some("package_target_table_unknown"));
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "wgsl")
    );
    assert_eq!(
        err.args
            .iter()
            .find(|arg| arg.name == "target")
            .map(|arg| arg.value.as_str()),
        Some("wgsl")
    );
    let accepted: Vec<&str> = accepted_arg(&err).split(", ").collect();
    assert!(accepted.contains(&"wgsl-text"));
    assert!(accepted.contains(&"rust"));
    assert!(!accepted.contains(&"wgsl"));
}

#[test]
fn target_tables_accept_target_spellings() {
    let manifest = manifest_with_target_tables(
        "\n[target.wgsl-text]\nbindings = \"w.toml\"\n\n[target.rust]\n\n[target.ts]\n\n[target.llvm]\nopt = \"O2\"\nllvm_dir = \"/opt/llvm/bin\"\nclang = \"/opt/llvm/bin/clang\"\ncgu_count = 4\nthinlto = true\n",
    );
    validate_target_tables(&manifest.target, Path::new("faber.toml"))
        .expect("target spellings validate");
    let empty = manifest_with_target_tables("");
    validate_target_tables(&empty.target, Path::new("faber.toml")).expect("no tables validate");
}

#[test]
fn target_tables_accept_llvm_without_adding_builtin_target() {
    assert_eq!(Target::from_spelling("llvm"), None);
    let manifest = manifest_with_target_tables("\n[target.wgsl]\nbindings = \"b.toml\"\n");
    let err = validate_target_tables(&manifest.target, Path::new("faber.toml"))
        .expect_err("unknown table must still fail");
    let accepted: Vec<&str> = accepted_arg(&err).split(", ").collect();
    assert!(accepted.contains(&"llvm"));
    assert!(accepted.contains(&"wasm"));
}

#[test]
fn manifest_edition_accepts_named_editions_and_trims() {
    let path = Path::new("faber.toml");
    assert_eq!(
        manifest_edition("balbus", path).expect("balbus"),
        Edition::Balbus
    );
    assert_eq!(
        manifest_edition("hyginus", path).expect("hyginus"),
        Edition::Hyginus
    );
    assert_eq!(
        manifest_edition("  hyginus  ", path).expect("trimmed hyginus"),
        Edition::Hyginus
    );
}

#[test]
fn manifest_edition_rejects_empty_and_unknown_with_pkg001_issue() {
    let path = Path::new("faber.toml");
    for (raw, expected_edition) in [
        ("", ""),
        ("   ", ""),
        ("2026", "2026"),
        ("Balbus", "Balbus"),
        ("unknown", "unknown"),
    ] {
        let err = manifest_edition(raw, path)
            .expect_err("empty or unknown edition spelling must fail manifest validation");
        assert_eq!(
            err.diagnostic_id,
            Some(DiagnosticId::PackageEditionUnsupported)
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "edition" && arg.value == expected_edition),
            "missing edition arg for raw '{raw}': {:?}",
            err.args
        );
        assert_eq!(accepted_arg(&err), Edition::accepted_names());
    }
}

#[test]
fn manifest_diagnostics_table_validates_groups_flat_codes_and_specificity() {
    use radix_module::diagnostics::{Diagnostic, Severity};
    use std::collections::BTreeMap;

    let path = Path::new("faber.toml");
    let flat_code = DiagnosticId::ImportBindingRetired.code();

    // Even though flat_code (`W...`) sorts alphabetically before `deprecated` in BTreeMap,
    // `validate_diagnostics_table` orders `all` < narrow groups < specific codes so the
    // specific code entry always overrides the group entry.
    let mut table = BTreeMap::new();
    table.insert("all".to_owned(), "warn".to_owned());
    table.insert("deprecated".to_owned(), "deny".to_owned());
    table.insert("perf".to_owned(), "deny".to_owned());
    table.insert(flat_code.to_owned(), "allow".to_owned());

    let policy = validate_diagnostics_table(&table, path).expect("valid [diagnostics] table");
    let allowed_dep = Diagnostic::new(Severity::Info, "retired import").with_code(flat_code);
    let other_dep =
        Diagnostic::new(Severity::Info, "io form").with_code(DiagnosticId::IoFormDeprecated.code());
    let perf_diag =
        Diagnostic::warning("kernel idx").with_code(DiagnosticId::UnprovenKernelIndex.code());

    assert_eq!(policy.resolve_severity(&allowed_dep), None);
    assert_eq!(policy.resolve_severity(&other_dep), Some(Severity::Error));
    assert_eq!(policy.resolve_severity(&perf_diag), Some(Severity::Error));
}

#[test]
fn manifest_diagnostics_table_rejects_unknown_selectors_legacy_slugs_and_bad_levels() {
    use std::collections::BTreeMap;

    let path = Path::new("faber.toml");

    for bad_key in ["no-such-group", "WARN001:unused_variable", ""] {
        let mut table = BTreeMap::new();
        table.insert(bad_key.to_owned(), "warn".to_owned());
        let err = validate_diagnostics_table(&table, path)
            .expect_err("unknown selector or legacy :issue slug must fail");
        assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
        assert_eq!(err.issue(), Some("package_diagnostic_selector_unknown"));
    }

    let mut bad_level = BTreeMap::new();
    bad_level.insert("deprecated".to_owned(), "error".to_owned());
    let err =
        validate_diagnostics_table(&bad_level, path).expect_err("invalid level spelling must fail");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert_eq!(err.issue(), Some("package_diagnostic_level_invalid"));
}

#[test]
fn hyginus_retires_reader_table_and_typescript_target_aliases() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. `[reader]` accepted in Balbus, rejected in Hyginus.
    let balbus_path = dir.path().join("balbus.toml");
    std::fs::write(
        &balbus_path,
        "[package]\nname = \"demo\"\nedition = \"balbus\"\n\n[reader]\nlocale = \"en\"\n",
    )
    .expect("write balbus manifest");
    assert!(read_manifest(&balbus_path).is_ok());

    let hyginus_path = dir.path().join("hyginus.toml");
    std::fs::write(
        &hyginus_path,
        "[package]\nname = \"demo\"\nedition = \"hyginus\"\n\n[reader]\nlocale = \"en\"\n",
    )
    .expect("write hyginus manifest");
    let reader_err = read_manifest(&hyginus_path).expect_err("hyginus must reject [reader]");
    assert_eq!(reader_err.issue(), Some("package_reader_table_retired"));

    // 2. `typescript` target alias accepted in Balbus, rejected in Hyginus (`ts` stays accepted).
    assert_eq!(
        manifest_build_target_for_edition(
            Some("typescript"),
            Edition::Balbus,
            Path::new("faber.toml")
        )
        .expect("balbus accepts typescript alias"),
        Target::HirTypeScript
    );
    let ts_err = manifest_build_target_for_edition(
        Some("typescript"),
        Edition::Hyginus,
        Path::new("faber.toml"),
    )
    .expect_err("hyginus must reject typescript alias");
    assert_eq!(ts_err.issue(), Some("package_build_target_unsupported"));
    assert_eq!(
        manifest_build_target_for_edition(Some("ts"), Edition::Hyginus, Path::new("faber.toml"))
            .expect("hyginus accepts canonical ts"),
        Target::HirTypeScript
    );
}

#[test]
fn manifest_plugin_roles_can_coexist_with_library() {
    let source = r#"
[package]
name = "hybrid"
[library]
provider = "hybrid"
[emitter]
target = "odin"
entry = "emit.fab"
[lifter]
language = "wenyan"
entry = "lift.fab"
[workspace]
members = ["odin", "basic"]
[reader]
locale = "en"
"#;
    let manifest: FaberManifest = toml::from_str(source).unwrap();
    assert_eq!(manifest.library.unwrap().provider, "hybrid");
    assert_eq!(manifest.emitter.unwrap().target, "odin");
    assert_eq!(manifest.lifter.unwrap().language, "wenyan");
    assert_eq!(manifest.workspace.unwrap().members, ["odin", "basic"]);
    assert_eq!(manifest.locale.locale.as_deref(), Some("en"));
    assert!(
        toml::from_str::<FaberManifest>(&source.replace("entry = \"lift.fab\"", "entry = 42"))
            .is_err()
    );
}

#[test]
fn product_and_compiler_read_combined_plugin_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("faber.toml");
    fs::write(
        &path,
        r#"
[package]
name = "hybrid"
[library]
provider = "hybrid"
[emitter]
target = "odin"
entry = "emit.fab"
[lifter]
language = "wenyan"
entry = "lift.fab"
"#,
    )
    .unwrap();
    let compiler = read_manifest(&path).unwrap();
    let product = faber_cli::package::read_manifest(&path).unwrap();
    assert_eq!(compiler.emitter.unwrap().entry, "emit.fab");
    assert_eq!(product.emitter.unwrap().entry, "emit.fab");
    assert_eq!(compiler.lifter.unwrap().language, "wenyan");
    assert_eq!(product.lifter.unwrap().language, "wenyan");
    assert_eq!(product.library.unwrap().provider, "hybrid");
}

#[test]
fn dependencies_table_parses_scoped_aliases_and_direct_pins() {
    let manifest: FaberManifest = toml::from_str(
        r#"
[package]
name = "demo"

[dependencies]
mycode = "@santiagorodruigez/faber-custom-code"
gradus = "@faberlang/gradus@1.0.0"
"@acme/direct" = "2.1.0"
legacy = "0.5.0"
"#,
    )
    .expect("manifest parses");
    let aliases = validate_dependencies_table(&manifest.dependencies, Path::new("faber.toml"))
        .expect("dependencies validate");
    assert_eq!(
        aliases,
        BTreeMap::from([
            ("gradus".to_owned(), "@faberlang/gradus".to_owned()),
            (
                "mycode".to_owned(),
                "@santiagorodruigez/faber-custom-code".to_owned(),
            ),
        ])
    );
    assert_eq!(
        lock_managed_dependencies(&manifest.dependencies),
        BTreeMap::from([("legacy".to_owned(), "0.5.0".to_owned())])
    );
}

#[test]
fn dependencies_table_rejects_aliasing_norma_and_malformed_scoped_entries() {
    let norma_alias = BTreeMap::from([("norma".to_owned(), "@evil/norma".to_owned())]);
    let err = validate_dependencies_table(&norma_alias, Path::new("faber.toml"))
        .expect_err("aliasing norma must fail");
    assert_eq!(err.issue(), Some("reserved_dependency_alias"));

    let bad_target = BTreeMap::from([("mycode".to_owned(), "@onlyowner".to_owned())]);
    let err = validate_dependencies_table(&bad_target, Path::new("faber.toml"))
        .expect_err("malformed scoped target must fail");
    assert_eq!(err.issue(), Some("invalid_dependency_target"));

    let bad_alias = BTreeMap::from([("@foo/bar".to_owned(), "@baz/qux".to_owned())]);
    let err = validate_dependencies_table(&bad_alias, Path::new("faber.toml"))
        .expect_err("scoped alias key must fail");
    assert_eq!(err.issue(), Some("invalid_dependency_alias"));

    let bad_scoped_key = BTreeMap::from([("@bad".to_owned(), "1.0.0".to_owned())]);
    let err = validate_dependencies_table(&bad_scoped_key, Path::new("faber.toml"))
        .expect_err("malformed scoped key must fail");
    assert_eq!(err.issue(), Some("invalid_dependency_name"));
}

#[test]
fn wasm_browser_target_parses_strictly() {
    for target in ["wasm", "wasm-text"] {
        for (value, expected) in [("true", Some(true)), ("false", Some(false))] {
            let source =
                format!("[package]\nname = \"demo\"\n[target.{target}]\nbrowser = {value}\n");
            let manifest: FaberManifest = toml::from_str(&source).unwrap();
            assert_eq!(manifest.target[target].browser, expected);
            validate_target_tables(&manifest.target, Path::new("faber.toml")).unwrap();
        }
        let source = format!("[package]\nname = \"demo\"\n[target.{target}]\nunknown = true\n");
        assert!(toml::from_str::<FaberManifest>(&source).is_err());
        let source = format!("[package]\nname = \"demo\"\n[target.{target}]\nbrowser = \"true\"\n");
        assert!(toml::from_str::<FaberManifest>(&source).is_err());
        let source = format!("[package]\nname = \"demo\"\n[target.{target}]\n");
        let manifest: FaberManifest = toml::from_str(&source).unwrap();
        assert_eq!(manifest.target[target].browser, None);
    }
}
