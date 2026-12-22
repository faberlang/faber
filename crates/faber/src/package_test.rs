//! Package manifest, library resolution, compile/build, and reader-config behavior tests.
//!
//! Rendered diagnostic text contracts live in `package_text_contract_test.rs`.
//! Shared temp-dir and diagnostic arg helpers stay local until a second consumer
//! needs them.

use super::{
    ManifestProductEmit, ManifestProductKind, config_with_locale, executed_lane_analysis_target,
    library_resolver_from_config, manifest_build_target_for_input, read_manifest,
    use_package_compiler_from_args, validate_manifest, verify_library_bindings,
};
#[cfg(feature = "mir-clif")]
use super::{cmd::compile_clif_package_input, manifestless_file_declares_non_kernel_import};
use super::{cmd::use_package_compiler, faber_analysis_seams, faber_emission_seams};
use radix::program::analyze::AnalyzedProgram;
use radix::program::discovery::{BuildLayout, PackageSpec, sanitize_crate_name};
use radix::program::emit::compile_package as compile_package_compiler;
#[cfg(feature = "mir-clif")]
use radix::program::emit::compile_package_clif;
use radix::program::test_source_filter::TestSourceFilter;
use std::collections::BTreeMap;
fn analyze_with_faber_seams(
    config: &Config,
    input: &Path,
) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    radix::program::analyze::analyze_package(config, input, &faber_analysis_seams())
}

fn check_with_faber_seams(config: &Config, input: &Path) -> Vec<Diagnostic> {
    radix::program::analyze::check_package(config, input, &faber_analysis_seams())
}

fn compile_with_faber_seams(config: &Config, input: &Path) -> radix::module::CompileResult {
    compile_package_compiler(config, input, &faber_emission_seams())
}

fn discover_package(input: &Path) -> Result<PackageSpec, Box<Diagnostic>> {
    super::discover_package(input)
}

fn load_with_faber_seams(
    spec: &PackageSpec,
    resolver: &LibraryResolver,
    locale_pack: Option<&radix::module::locale::LocalePack>,
    include_proba: bool,
    filter: Option<&TestSourceFilter>,
) -> Result<Vec<radix::program::PackageFile>, Vec<Diagnostic>> {
    let config = locale_pack
        .cloned()
        .map(|pack| Config::default().with_resolved_locale_pack(pack))
        .unwrap_or_default();
    radix::program::analyze::load_package_with_config(
        spec,
        resolver,
        &config,
        include_proba,
        filter,
        &faber_analysis_seams(),
    )
}

use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId, DiagnosticPhase};
use radix::module::driver::Config;
use radix::module::hir::{
    HirItemKind, LibraryBinding, LibraryItem, LibraryItemKind, LibraryProvider,
};
use radix::program::library::{LibraryResolveError, LibraryResolver, ResolvedLibraryModule};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::test_support::{TestDir, diagnostic_has_id, test_temp_dir};

#[cfg(test)]
#[path = "package_cli_test.rs"]
mod package_cli_test;
#[cfg(test)]
#[path = "package_emit_test.rs"]
mod package_emit_test;
#[cfg(test)]
#[path = "package_library_test.rs"]
mod package_library_test;
#[cfg(test)]
#[path = "package_manifest_test.rs"]
mod package_manifest_test;
#[cfg(test)]
#[path = "package_namespace_test.rs"]
mod package_namespace_test;
#[cfg(test)]
#[path = "package_target_test.rs"]
mod package_target_test;

fn diagnostic_has_arg(diag: &Diagnostic, name: &'static str, value: impl Into<String>) -> bool {
    diag.args.contains(&DiagnosticArg::new(name, value))
}

#[test]
fn executed_lane_analysis_target_seam_is_single_valued() {
    // TARGETLANE001 / BUG-F585D081: single-valued precedence is explicit
    // MIR-backed config target > manifest target (including its implicit
    // default) > executed-lane `clif` only without a manifest. Analysis and
    // execution must consume the same fact.
    let dir = test_temp_dir("lane-seam");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("source");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "lane-seam"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "scena"
kind = "bin"
"#,
    )
    .expect("manifest");

    // A default (HIR-direct) config resolves to the manifest target: the
    // package's declared `scena` is propagated to the analysis target.
    assert_eq!(
        super::executed_lane_analysis_target(&Config::default(), dir.path()).unwrap(),
        Target::MirScena,
        "manifest `[build] target = \"scena\"` must propagate to the analysis target"
    );

    // An explicit MIR-backed config target is authoritative (explicit `-t`).
    assert_eq!(
        super::executed_lane_analysis_target(
            &Config::default().with_target(Target::MirClif),
            dir.path()
        )
        .unwrap(),
        Target::MirClif,
        "explicit MIR-backed target must stay authoritative over the manifest"
    );

    // Without a manifest the executed lane falls back to clif.
    let no_manifest = test_temp_dir("lane-seam-no-manifest");
    assert_eq!(
        super::executed_lane_analysis_target(&Config::default(), no_manifest.path()).unwrap(),
        Target::MirClif,
        "only a missing manifest permits the executed-lane fallback"
    );

    // A manifest with no explicit target still owns its implicit `fhir` default.
    let bare = test_temp_dir("lane-seam-bare");
    fs::create_dir_all(bare.join("src")).expect("src");
    fs::write(bare.join("src/main.fab"), "main {}\n").expect("source");
    fs::write(
        bare.join("faber.toml"),
        r#"
[package]
name = "lane-seam-bare"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    assert_eq!(
        super::executed_lane_analysis_target(&Config::default(), bare.path()).unwrap(),
        Target::HirFhir,
        "an existing un-targeted manifest must keep its implicit portable target"
    );
}

#[test]
fn executed_lane_uses_the_manifest_implicit_target() {
    let dir = test_temp_dir("implicit-target-agreement");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("source");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"implicit-target\"\n[paths]\nentry = \"main.fab\"\n",
    )
    .expect("manifest");
    let manifest_target = super::manifest_build_target_for_input(dir.path())
        .expect("valid manifest")
        .expect("manifest exists");
    assert_eq!(manifest_target, Target::HirFhir);
    assert_eq!(
        super::executed_lane_analysis_target(&Config::default(), dir.path()).unwrap(),
        manifest_target,
        "an existing manifest must not be replaced with the executed-lane default"
    );
}

#[test]
fn manifest_declared_targets_keep_their_analysis_identity() {
    let dir = test_temp_dir("declared-target-agreement");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("source");
    let manifest_path = dir.join("faber.toml");
    let spellings = Target::ALL
        .iter()
        .map(ToString::to_string)
        .chain(["typescript".to_owned(), "wasm".to_owned()]);
    for spelling in spellings {
        let expected =
            radix::program::manifest::manifest_build_target(Some(&spelling), &manifest_path);
        fs::write(
            &manifest_path,
            format!(
                "[package]\nname = \"declared-target\"\n[paths]\nentry = \"main.fab\"\n[build]\ntarget = \"{spelling}\"\n"
            ),
        )
        .expect("manifest");
        for input in [
            dir.path(),
            manifest_path.as_path(),
            dir.join("src/main.fab").as_path(),
        ] {
            match &expected {
                Ok(target) => {
                    assert_eq!(
                        super::manifest_build_target_for_input(input).unwrap(),
                        Some(*target),
                        "manifest target {spelling}, input {}",
                        input.display()
                    );
                    assert_eq!(
                        super::executed_lane_analysis_target(&Config::default(), input).unwrap(),
                        *target,
                        "executed target {spelling}, input {}",
                        input.display()
                    );
                }
                Err(_) => {
                    assert!(super::manifest_build_target_for_input(input).is_err());
                    assert!(
                        super::executed_lane_analysis_target(&Config::default(), input).is_err()
                    );
                }
            }
        }
    }
}

// Exercise the real process-exiting package command drivers from a child test
// process, without relying on a possibly stale standalone `faber` executable.
#[test]
fn manifest_target_command_probe() {
    let Some(operation) = std::env::var_os("FABER_MANIFEST_TARGET_PROBE") else {
        return;
    };
    let input = std::env::var("FABER_MANIFEST_TARGET_PROBE_INPUT").expect("probe input");
    match operation.to_str().expect("probe operation") {
        "check" => super::cmd_check_package(
            &radix::services::CheckCommand {
                device_mode: radix::module::driver::DeviceMode::Explicit,
                input: vec![input],
                package: true,
                permissive: false,
                diagnostic_policy: radix::module::driver::DiagnosticPolicy::default(),
                diagnostic_mode: radix::services::DiagnosticMode::Normal,
                diagnostics_locale_pack: None,
                locale: None,
                diagnostics_locale: None,
                edition: None,
            },
            None,
            None,
            false,
            None,
            None,
            None,
            super::KernelPolicy::default(),
        ),
        "build" | "build-explicit" => super::cmd_build(
            radix::services::BuildCommand {
                device_mode: radix::module::driver::DeviceMode::Explicit,
                input,
                out_dir: PathBuf::new(),
                out_dir_explicit: false,
                package: true,
                release: false,
                threads: None,
                target: Target::HirFhir,
                target_explicit: operation.to_str() == Some("build-explicit"),
                diagnostic_policy: radix::module::driver::DiagnosticPolicy::default(),
                locale: None,
                diagnostics_locale: None,
                diagnostic_mode: radix::services::DiagnosticMode::Normal,
                linker: None,
            },
            false,
            false,
            false,
            false,
            false,
            None,
        ),
        other => panic!("unknown probe operation {other}"),
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn package_check_refuses_the_manifest_target_build_refuses() {
    let dir = test_temp_dir("check-build-target-refusal");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("source");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"bad-target\"\n[paths]\nentry = \"main.fab\"\n[build]\nkind = \"lib\"\ntarget = \"ada\"\ntargets = [\"rust\"]\n[library]\nprovider = \"bad-target\"\n",
    )
    .expect("manifest");
    let mut errors = Vec::new();
    for op in ["check", "build", "build-explicit"] {
        let output = Command::new(std::env::current_exe().expect("test executable"))
            .args([
                "--exact",
                "package::tests::manifest_target_command_probe",
                "--nocapture",
            ])
            .env("FABER_MANIFEST_TARGET_PROBE", op)
            .env("FABER_MANIFEST_TARGET_PROBE_INPUT", dir.path())
            .output()
            .expect("run package command probe");
        assert_eq!(output.status.code(), Some(78), "{op}: {output:?}");
        let stderr = String::from_utf8(output.stderr).expect("diagnostic UTF-8");
        assert!(
            stderr.contains("build.target 'ada' is not a build target"),
            "{stderr}"
        );
        errors.push(stderr);
    }
    assert_eq!(
        errors[0], errors[1],
        "check/build must refuse the same manifest fact"
    );
    assert_eq!(
        errors[0], errors[2],
        "an explicit build must also fail closed"
    );

    // A valid explicit override still wins; manifest validation must not turn
    // the manifest into an override of an intentional CLI target.
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"valid-target\"\n[paths]\nentry = \"main.fab\"\n[build]\ntarget = \"clif\"\n",
    )
    .expect("valid manifest");
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "package::tests::manifest_target_command_probe",
            "--nocapture",
        ])
        .env("FABER_MANIFEST_TARGET_PROBE", "build-explicit")
        .env("FABER_MANIFEST_TARGET_PROBE_INPUT", dir.path())
        .output()
        .expect("run explicit build probe");
    assert!(output.status.success(), "valid explicit build: {output:?}");
    let bundle = dir.join("target/faber-hir");
    assert!(bundle.is_dir());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        bundle.to_str().expect("bundle path")
    );
    assert!(bundle.join("faber-hir.toml").is_file());
}

/// The product-default English code pack (en = authority). The transitive
/// loader tests below call `load_package`/`load_package_with_config`
/// directly; they must pass the same default pack the `compile_package*` /
/// `analyze_package` routes apply — not the pack-less (registry-direct)
/// lexing `load_package` would select.
fn english_pack() -> radix::module::locale::LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("en");
    radix::module::locale::LocalePack::from_toml_path(path).expect("load English locale pack")
}

struct CoreutilsLikePackage {
    _workspace: TestDir,
    package: PathBuf,
    src: PathBuf,
    common: PathBuf,
}

fn coreutils_like_package(label: &str) -> CoreutilsLikePackage {
    let workspace = test_temp_dir(label);
    let package = workspace.join("packages").join("echo");
    let src = package.join("src");
    let common = workspace.join("common").join("gnu");
    fs::create_dir_all(&src).expect("create package src");
    fs::create_dir_all(&common).expect("create shared common");
    fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "echo"

[paths]
source = "src"
entry = "main.fab"

[paths.templates]
gnu = "../../common/gnu"
"#,
    )
    .expect("write manifest");
    CoreutilsLikePackage {
        _workspace: workspace,
        package,
        src,
        common,
    }
}

fn library_path_eq(actual: &[String], expected: &[&str]) -> bool {
    actual
        .iter()
        .map(String::as_str)
        .eq(expected.iter().copied())
}

fn library_binding_by_module<'a>(
    analysis: &'a radix::module::driver::AnalyzedModule,
    module_path: &[&str],
) -> &'a LibraryBinding {
    analysis
        .libraries
        .bindings
        .values()
        .find(|binding| library_path_eq(&binding.identity.module_path, module_path))
        .expect("library binding")
}

fn library_item_by_export<'a>(
    analysis: &'a radix::module::driver::AnalyzedModule,
    module_path: &[&str],
    exported_name: &str,
    kind: LibraryItemKind,
) -> &'a LibraryItem {
    analysis
        .libraries
        .items
        .values()
        .find(|item| {
            library_path_eq(&item.identity.module_path, module_path)
                && item.exported_name == exported_name
                && item.kind == kind
        })
        .expect("library item")
}

fn write_zh_locale_pack(root: &Path, name: &str) -> PathBuf {
    let reader = root.join("locale");
    let exemplars = reader.join("exemplars");
    fs::create_dir_all(&exemplars).expect("create reader exemplars");
    fs::write(
        exemplars.join("salve-munde.zh-Hans.fab"),
        "入口 { 输出 \"ok\" }",
    )
    .expect("write exemplar");
    let pack = reader.join(name);
    fs::write(
        &pack,
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
incipit = "入口"
nota = "输出"
functio = "函数"

[diagnostics.W0001]
message = "suggestion: {suggestion}"
help = "use {suggestion}"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("write reader pack");
    pack
}

#[test]
fn compile_package_reports_unresolved_external_imports() {
    let dir = test_temp_dir("external-import");
    let entry = dir.join("main.fab");
    fs::write(&entry, "import from \"lodash\" map\nmain { print \"x\" }").expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "package_import_unsupported_path")
    }));
}

#[test]
fn rust_field_names_manifest_policy_rejects_unknown_values() {
    let dir = test_temp_dir("rust-field-names-invalid");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "field-policy"

[build]
rust_field_names = "camel"
"#,
    )
    .expect("write manifest");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let entry = src.join("main.fab");
    fs::write(&entry, "main { print \"x\" }").expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_id(diag, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(diag, "issue", "invalid_package_manifest")
    }));
}

#[test]
fn rust_target_manifest_accepts_native_host_policy() {
    let dir = test_temp_dir("rust-target-native-host-policy");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "native-host-policy"

[target.rust]
host = "native"
"#,
    )
    .expect("write manifest");

    let manifest = read_manifest(&dir.join("faber.toml")).expect("read manifest");
    assert!(
        manifest
            .target
            .get("rust")
            .and_then(|target| target.host)
            .is_some()
    );
}

#[test]
fn non_rust_target_manifest_rejects_host_policy() {
    let dir = test_temp_dir("non-rust-target-host-policy");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "bad-host-policy"

[paths]
entry = "main.fab"

[target.scena]
host = "native"
"#,
    )
    .expect("write manifest");
    let manifest_path = dir.join("faber.toml");
    let manifest = read_manifest(&manifest_path).expect("read manifest");
    let err = validate_manifest(&manifest, &manifest_path).expect_err("host policy must fail");
    assert!(
        diagnostic_has_id(&err, DiagnosticId::PackageBuildFailed)
            && diagnostic_has_arg(&err, "issue", "invalid_target_host")
    );
}

#[test]
fn manifest_device_steps_values_fail_closed() {
    let dir = test_temp_dir("device-steps-retired");
    let manifest_path = dir.join("faber.toml");
    for value in ["0", "250", "-1", "1.5", "true", "\"100\"", "[]", "{}"] {
        fs::write(
            &manifest_path,
            format!(
                r#"
[package]
name = "device-steps-retired"
[paths]
entry = "main.fab"
[device]
steps = {value}
"#
            ),
        )
        .expect("write manifest");
        let err = read_manifest(&manifest_path).expect_err("steps must be rejected at read time");
        assert_eq!(
            err.diagnostic_id,
            Some(DiagnosticId::PackageDeviceStepsRetired),
            "value: {value}"
        );
        assert_eq!(err.code, Some("E1782"), "value: {value}");
        assert_eq!(
            err.file,
            manifest_path.display().to_string(),
            "value: {value}"
        );
    }
}

#[test]
fn manifest_without_device_steps_reads() {
    let dir = test_temp_dir("device-steps-absent");
    let manifest_path = dir.join("faber.toml");
    fs::write(&manifest_path, "[package]\nname = \"device-steps-absent\"\n[paths]\nentry = \"main.fab\"\n[device]\ndevice = \"cpu\"\n").expect("write manifest");
    let manifest = read_manifest(&manifest_path).expect("read manifest");
    validate_manifest(&manifest, &manifest_path).expect("manifest validates");
    assert!(manifest.device.steps.is_none());
}

// ---------------------------------------------------------------------------
// Transitive library imports (norma: closure + interface provenance)
// ---------------------------------------------------------------------------

fn write_temp_library_fixture(dir: &Path, relative_path: &str, source: &str) {
    let path = dir.join("norma/src").join(format!("{relative_path}.fab"));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create library fixture dir");
    }
    fs::write(path, source).expect("write library fixture");
}

fn config_with_library_home(library_home: &Path) -> Config {
    Config::default().with_library_home(library_home.to_path_buf())
}

#[test]
fn check_package_reports_the_locale_an_undeclared_file_reads_as() {
    // `faber check <file>` takes the package route; the default `en` reading
    // of Latin keywords fails, and the advisory names the locale that fits.
    // Latin surface with guarded iteration and a handled block, no frontmatter.
    let dir = test_temp_dir("undeclared-latin-file");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "incipit {\n    varia signatus i ← 0\n    varia bivalens first ← verum\n    itera ∞ dum first aut i ≺ 10 {\n        first ← falsum\n        fac omnia {\n            i ← i + 1\n            nota \"iteratio §\"(i)\n            si i ≽ 3 {\n                iace \"tertia\"\n            }\n        } cape err {\n            nota \"interceptum\"\n            rumpe\n        }\n    }\n    nota \"finis §\"(i)\n}\n",
    )
    .expect("write entry");

    let (config, _) =
        config_with_locale(Target::HirRust, &entry, None, None).expect("default config");
    let diagnostics = check_with_faber_seams(&config, &entry);

    let note = diagnostics
        .iter()
        .position(|diag| {
            diagnostic_has_id(diag, DiagnosticId::SourceReadsAsOtherLocale)
                && diagnostic_has_arg(diag, "detected", "la")
        })
        .unwrap_or_else(|| panic!("no detected-locale diagnostic: {diagnostics:?}"));
    let first_error = diagnostics
        .iter()
        .position(Diagnostic::is_error)
        .unwrap_or_else(|| panic!("the wrong-locale read must still fail: {diagnostics:?}"));
    assert!(
        note < first_error,
        "the note must precede the errors: {diagnostics:?}"
    );
    assert!(
        !diagnostics[note].is_error(),
        "detection must not be an error"
    );
}
