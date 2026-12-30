//! External-emitter admission must see live mapping operations before portable HIR.
use super::{
    AnalysisSeams, analyze_package, preflight_external_emitter, preflight_external_emitter_node,
};
use crate::discovery::PackageSpec;
use crate::library::LibraryResolver;
use radix_module::codegen::Target;
use radix_module::diagnostics::{Diagnostic, DiagnosticId};
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::locale::LocalePack;
use std::path::Path;

const DEFS: &str = "space Bit { axis bool value ∈ [false, true] }\nspace Logic = Bit → Bit\n";

fn config() -> Config {
    Config::default()
        .with_dev_locale_root()
        .with_target(Target::HirFhir)
        .with_locale_pack(
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
                .unwrap(),
        )
}

fn assert_mapping_error(error: &Diagnostic, target: &str, plugin: &str) {
    assert_eq!(
        error.diagnostic_id(),
        Some(DiagnosticId::CodegenUnsupportedNotYet),
        "{error:?}"
    );
    for (name, value) in [
        ("issue", "function_space_target_unsupported_not_yet"),
        ("target", target),
        ("plugin", plugin),
    ] {
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == value),
            "{error:?}"
        );
    }
    assert!(error.message.contains("finite function-space"), "{error:?}");
    assert!(
        error.span.is_some_and(|span| span.end > span.start),
        "{error:?}"
    );
}

#[test]
fn function_space_preflight_refuses_live_count_lookup_and_closure_on_six_targets() {
    for body in [
        "main { assert Logic.length() ≡ 4 }",
        "main {\n let point<Logic> x ← Logic[2]\n assert x(Bit[0]).value\n}",
        "main {\n let point<Logic> flip ← fn (point<Bit> x) ∴ when x.value then Bit[0] else Bit[1]\n assert flip(Bit[0]).value\n}",
    ] {
        let source = format!("{DEFS}{body}\n");
        let unit = analyze_source(
            &Session::new(config()),
            "mapping.fab",
            &source,
            AnalyzeRequest::default(),
        )
        .unwrap_or_else(|errors| panic!("analysis failed: {errors:?}"));
        for target in ["c", "go", "python", "rust", "swift", "ts"] {
            let plugin = format!("faber-emit-{target}");
            let error =
                preflight_external_emitter_node(Path::new("mapping.fab"), &unit, target, &plugin)
                    .expect_err("live mapping must be refused before target preflight");
            assert_mapping_error(&error, target, &plugin);
            assert_eq!(error.file, "mapping.fab");
        }
    }
}

#[test]
fn function_space_preflight_keeps_declarations_and_ordinary_spaces_usable() {
    for source in [
        format!("{DEFS}main {{ assert 2 + 2 ≡ 4 }}\n"),
        "space Bit { axis bool value ∈ [false, true] }\nmain { assert Bit.length() ≡ 2 }\n"
            .to_owned(),
    ] {
        let unit = analyze_source(
            &Session::new(config()),
            "ordinary.fab",
            &source,
            AnalyzeRequest::default(),
        )
        .unwrap_or_else(|errors| panic!("analysis failed: {errors:?}"));
        for target in ["c", "go", "python", "rust", "swift", "ts"] {
            let plugin = format!("faber-emit-{target}");
            preflight_external_emitter_node(Path::new("ordinary.fab"), &unit, target, &plugin)
                .unwrap_or_else(|error| panic!("{target}: {error:?}"));
        }
    }
}

fn locale(_: &Path, _: Option<&str>) -> Result<Option<LocalePack>, Box<Diagnostic>> {
    Ok(Some(
        LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en")).unwrap(),
    ))
}
fn manifest(_: &PackageSpec) -> Result<(), Box<Diagnostic>> {
    Ok(())
}
fn resolver(_: &Config, _: &Path) -> Result<LibraryResolver, Vec<Diagnostic>> {
    Ok(LibraryResolver::with_optional_home(None))
}

#[test]
fn function_space_preflight_wins_over_other_module_unbounded_type() {
    let dir = tempfile::TempDir::new().unwrap();
    let entry = dir.path().join("main.fab");
    std::fs::write(
        dir.path().join("helper.fab"),
        "@ public\nfn identity(inf x) → inf { return x }\n",
    )
    .unwrap();
    std::fs::write(
        &entry,
        format!("import from \"./helper\"\n{DEFS}main {{ assert Logic.length() ≡ 4 }}\n"),
    )
    .unwrap();
    let seams = AnalysisSeams {
        locale_loader: locale,
        manifest_validator: manifest,
        resolver_for_package: resolver,
    };
    let pkg = analyze_package(&config(), &entry, &seams)
        .unwrap_or_else(|errors| panic!("analysis failed: {errors:?}"));
    let error = preflight_external_emitter(&pkg, "c", "faber-emit-c").unwrap_err();
    assert_mapping_error(&error, "c", "faber-emit-c");
}
