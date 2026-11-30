//! Package manifest, library resolution, compile/build, and reader-config behavior tests.
//!
//! Rendered diagnostic text contracts live in `package_text_contract_test.rs`.
//! Shared temp-dir and diagnostic arg helpers stay local until a second consumer
//! needs them.

#[cfg(feature = "mir-metal")]
use super::cmd::compile_package_metal_text;
#[cfg(feature = "hir-rust")]
use super::verify_library_binding_shapes;
use super::{
    ManifestProductEmit, ManifestProductKind, config_with_locale, executed_lane_analysis_target,
    library_resolver_from_config, manifest_build_target_for_input, read_manifest,
    use_package_compiler_from_args, validate_manifest, verify_library_bindings,
    with_lowered_package_mir,
};
#[cfg(feature = "hir-ts")]
use super::{build_browser_product, build_browser_product_static_assets};
#[cfg(feature = "mir-clif")]
use super::{cmd::compile_clif_package_input, manifestless_file_declares_non_kernel_import};
use super::{cmd::use_package_compiler, faber_analysis_seams, faber_emission_seams};
#[cfg(feature = "hir-rust")]
use super::{
    emit_generated_crate, emit_generated_crate_with_runtime_plan, invoke_cargo_build,
    package_host_selection_diagnostic,
};
use radix::program::analyze::AnalyzedProgram;
#[cfg(feature = "hir-rust")]
use radix::program::discovery::discover_build_layout;
use radix::program::discovery::{BuildLayout, PackageSpec, sanitize_crate_name};
use radix::program::emit::compile_package as compile_package_compiler;
#[cfg(feature = "mir-clif")]
use radix::program::emit::compile_package_clif;
#[cfg(feature = "hir-go")]
use radix::program::emit::compile_package_result;
#[cfg(feature = "hir-rust")]
use radix::program::emit::package_rust_runtime_plan as package_rust_runtime_plan_compiler;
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

#[cfg(feature = "hir-go")]
fn compile_go_with_faber_seams(
    config: &Config,
    input: &Path,
) -> radix::program::emit::PackageCompileResult {
    compile_package_result(config, input, &faber_emission_seams())
}

#[cfg(feature = "hir-rust")]
fn runtime_plan_with_faber_seams(
    config: &Config,
    input: &Path,
) -> Result<super::RustRuntimePlan, Vec<Diagnostic>> {
    package_rust_runtime_plan_compiler(
        config,
        input,
        &faber_analysis_seams(),
        super::rust_runtime_plan_for_package,
    )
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

use radix::program::library::{LibraryResolveError, LibraryResolver, ResolvedLibraryModule};
use radix::program::mir::test_support::{fmir_image_test_summary, fmir_text_image_test_summary};

fn build_fmir_image_for_faber(
    config: &Config,
    input: &Path,
    argumenta: &[String],
) -> Result<radix::program::mir::PackageFmirImage, Vec<Diagnostic>> {
    radix::program::mir::build_package_fmir_image(
        config,
        input,
        argumenta,
        &super::mir::faber_mir_seams(),
    )
}

fn build_fmir_text_image_for_faber(
    config: &Config,
    input: &Path,
    argumenta: &[String],
) -> Result<radix::program::mir::PackageFmirTextImage, Vec<Diagnostic>> {
    radix::program::mir::build_package_fmir_text_image(
        config,
        input,
        argumenta,
        &super::mir::faber_mir_seams(),
    )
}

fn build_mir_artifact_for_faber(
    config: &Config,
    input: &Path,
    argumenta: &[String],
) -> Result<radix::program::mir::PackageMirArtifact, Vec<Diagnostic>> {
    radix::program::mir::build_package_mir_artifact(
        config,
        input,
        argumenta,
        &super::mir::faber_mir_seams(),
    )
}

fn run_fmir_built_image_for_faber<H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    selection: radix::program::mir::DeviceSelection,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    radix::program::mir::run_package_fmir_built_image(
        config,
        input,
        selection,
        &super::mir::faber_mir_seams(),
        host,
    )
}

fn run_fmir_image_for_faber<H: Host + ?Sized>(
    image: &radix::program::mir::PackageFmirImage,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    radix::program::mir::run_package_fmir_image(image, &super::mir::faber_mir_seams(), host)
}

fn run_fmir_text_image_for_faber<H: Host + ?Sized>(
    image: &radix::program::mir::PackageFmirTextImage,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    radix::program::mir::run_package_fmir_text_image(image, &super::mir::faber_mir_seams(), host)
}

pub(super) fn run_mir_for_faber<H: Host + ?Sized>(
    config: &Config,
    input: &Path,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    radix::program::mir::run_package_mir(config, input, &super::mir::faber_mir_seams(), host)
}

fn run_mir_artifact_for_faber<H: Host + ?Sized>(
    config: &Config,
    artifact: &radix::program::mir::PackageMirArtifact,
    host: &mut H,
) -> Result<(), Vec<Diagnostic>> {
    radix::program::mir::run_package_mir_artifact(
        config,
        artifact,
        &super::mir::faber_mir_seams(),
        host,
    )
}
#[cfg(any(feature = "hir-rust", feature = "hir-go", feature = "hir-ts"))]
use radix::module::Output;
use radix::module::codegen::Target;
use radix::module::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticPhase};
use radix::module::driver::Config;
use radix::module::file_interface::FileExportKind;
use radix::module::hir::{
    HirItemKind, LibraryBinding, LibraryItem, LibraryItemKind, LibraryProvider,
};
use radix::module::mir::{BufferHost, Host, MirDiagnosticKind, MirProvider, RunnerError, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(feature = "hir-go")]
use std::thread;

#[cfg(feature = "hir-ts")]
use super::product::inject_product_failure_at;
use super::test_support::{TestDir, test_temp_dir};

use super::mir;
#[cfg(any(feature = "hir-rust", feature = "hir-go", feature = "hir-ts"))]
use super::runtime_sources;
#[cfg(feature = "hir-go")]
use super::{GoBuildLayout, emit_go_module, invoke_go_build_default};
#[cfg(feature = "hir-rust")]
use super::{RustRuntimePlan, invoke_cargo_build_library, library_link};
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
#[path = "package_mir_artifact_test.rs"]
mod package_mir_artifact_test;
#[cfg(test)]
#[path = "package_namespace_test.rs"]
mod package_namespace_test;
#[cfg(test)]
#[path = "package_target_test.rs"]
mod package_target_test;
#[cfg(test)]
#[path = "package_web_test.rs"]
mod package_web_test;

#[cfg(feature = "hir-rust")]
use package_library_test::transitive_test_diagnostic_facts;
fn diagnostic_has_issue(diag: &Diagnostic, issue: &str) -> bool {
    diag.args.contains(&DiagnosticArg::new("issue", issue))
}

fn diagnostic_has_arg(diag: &Diagnostic, name: &'static str, value: impl Into<String>) -> bool {
    diag.args.contains(&DiagnosticArg::new(name, value))
}

#[test]
fn executed_lane_analysis_target_seam_is_single_valued() {
    // TARGETLANE001 / BUG-F585D081: single-valued precedence is explicit
    // MIR-backed config target > manifest target (including its implicit
    // default) > executed-lane `fmir` only without a manifest. Analysis and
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
edition = "2026"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "fmir"
kind = "bin"
"#,
    )
    .expect("manifest");

    // A default (HIR-direct) config resolves to the manifest target: the
    // package's declared `fmir` is propagated to the analysis target.
    assert_eq!(
        super::executed_lane_analysis_target(&Config::default(), dir.path()).unwrap(),
        Target::MirFmirBinary,
        "manifest `[build] target = \"fmir\"` must propagate to the analysis target"
    );

    // An explicit MIR-backed config target is authoritative (explicit `-t`).
    assert_eq!(
        super::executed_lane_analysis_target(
            &Config::default().with_target(Target::MirFmir),
            dir.path()
        )
        .unwrap(),
        Target::MirFmir,
        "explicit MIR-backed target must stay authoritative over the manifest"
    );

    // A manifest with no explicit target still owns its implicit `fhir` default.
    // The old `fmir` substitution disagreed with build/check for this manifest.
    let bare = test_temp_dir("lane-seam-bare");
    fs::create_dir_all(bare.join("src")).expect("src");
    fs::write(bare.join("src/main.fab"), "main {}\n").expect("source");
    fs::write(
        bare.join("faber.toml"),
        r#"
[package]
name = "lane-seam-bare"
version = "1.0.0"
edition = "2026"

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
                deny_warnings: false,
                deny_codes: Vec::new(),
                diagnostic_mode: radix::services::DiagnosticMode::Normal,
                diagnostics_locale_pack: None,
                locale: None,
                diagnostics_locale: None,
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
                deny_warnings: false,
                deny_codes: Vec::new(),
                locale: None,
                diagnostics_locale: None,
                diagnostic_mode: radix::services::DiagnosticMode::Normal,
            },
            false,
            false,
            false,
            false,
            false,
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
        "[package]\nname = \"valid-target\"\n[paths]\nentry = \"main.fab\"\n[build]\ntarget = \"fmir\"\n",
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
    assert!(dir.join("target/faber-fhir/package.fhirpkg").is_file());
}

#[derive(Debug)]
struct ExitPanic(i32);

#[derive(Default)]
struct ExitRecordingHost {
    buffer: BufferHost,
}

impl ExitRecordingHost {
    fn with_argumenta(argumenta: Vec<String>) -> Self {
        Self {
            buffer: BufferHost::with_argumenta(argumenta),
        }
    }
}

impl Host for ExitRecordingHost {
    fn scribe(&mut self, kind: MirDiagnosticKind, text: &str) -> Result<(), RunnerError> {
        self.buffer.scribe(kind, text)
    }

    fn read_line(&mut self) -> Result<Option<String>, RunnerError> {
        self.buffer.read_line()
    }

    fn read_all(&mut self) -> Result<Option<String>, RunnerError> {
        self.buffer.read_all()
    }

    fn abort(&mut self, reason: &str) -> ! {
        self.buffer.abort(reason)
    }

    fn provider(&mut self, provider: &MirProvider) -> Result<Value, RunnerError> {
        self.buffer.provider(provider)
    }

    fn exit(&mut self, code: i32) -> ! {
        std::panic::panic_any(ExitPanic(code));
    }

    fn argumenta(&self) -> Result<&[String], RunnerError> {
        self.buffer.argumenta()
    }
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

[diagnostics.LOCALE002]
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

#[cfg(feature = "hir-rust")]
fn compile_emit_build_run(entry: &Path) -> String {
    let code = compile_package_rust_code(entry);
    let layout = discover_build_layout(entry).expect("layout");
    emit_generated_crate(&layout, &code, None).expect("emit generated crate");
    let binary = invoke_cargo_build(&layout, false).expect("cargo build");
    let run = Command::new(binary).output().expect("run generated binary");
    assert!(run.status.success(), "generated binary failed: {run:?}");
    String::from_utf8(run.stdout).expect("stdout utf8")
}

#[cfg(feature = "hir-rust")]
fn compile_package_rust_code(entry: &Path) -> String {
    let result = compile_with_faber_seams(&Config::default(), entry);
    assert!(
        result.success(),
        "expected package compile success, got {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    output.code
}

#[test]
fn compile_package_reports_unresolved_external_imports() {
    let dir = test_temp_dir("external-import");
    let entry = dir.join("main.fab");
    fs::write(&entry, "import from \"lodash\" map\nmain { print \"x\" }").expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diagnostic_has_issue(diag, "package_import_unsupported_path"))
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_accepts_empty_source_as_noop() {
    let dir = test_temp_dir("empty-source");
    let entry = dir.join("main.fab");
    fs::write(&entry, "").expect("write empty entry");
    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "empty source should compile as a no-op program, got {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_rust_emit_contains_arm_cape_throw() {
    let dir = test_temp_dir("package-cape-emit");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
fn classify(int x) → string {
    if x ≻ 0 {
        throw "positive"
    } catch e {
        return "caught"
    }
    return "zero"
}

main {
    print classify(1)
}
"#,
    )
    .expect("write cape source");

    let code = compile_package_rust_code(&entry);
    let start = code
        .find("fn classify(p_x: i64) -> String")
        .expect("classify signature");
    let function = code
        .get(start..code.find("\nfn main").expect("main signature"))
        .expect("classify function span");
    assert!(
        !function.contains("fn classify(p_x: i64) -> Result") && !function.contains(".expect("),
        "package emit must contain the arm throw instead of exposing a Result signature/expect:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_rust_cli_emit_contains_arm_cape_throw() {
    let dir = test_temp_dir("package-cape-cli-emit");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
fn classify(int x) → string {
    if x ≻ 0 {
        throw "positive"
    } catch e {
        return "caught"
    }
    return "zero"
}

@ cli "tool"
main args args {
    print classify(1)
}
"#,
    )
    .expect("write CLI cape source");

    let code = compile_package_rust_code(&entry);
    let start = code
        .find("fn classify(p_x: i64) -> String")
        .expect("CLI classify signature");
    let function = code
        .get(start..code.find("\nfn main").expect("CLI main signature"))
        .expect("CLI classify function span");
    assert!(
        !function.contains("fn classify(p_x: i64) -> Result") && !function.contains(".expect("),
        "CLI package emit must preserve the contained arm-cape signature:\n{code}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_resolves_builtin_norma_library_imports_without_local_modules() {
    let dir = test_temp_dir("norma-json-import");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "norma-json-import"
version = "0.1.0"

[paths]
entry = "src/main.fab"
"#,
    )
    .expect("write manifest");
    let entry = dir.join("src").join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json/solve" solve as json_solve

main {
  do {
    let json parsed ← json_solve.parse("{}")
    print parsed
  }
  catch err {
    print err
  }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:json package compile success, got {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("fn parse"));
    assert!(!output.code.contains("norma::json::parse"));
    assert!(!output.code.contains("crate::norma::json"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn build_package_resolves_norma_json_facade_roundtrip() {
    let dir = test_temp_dir("norma-json-build-roundtrip");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json" json

main {
  do {
    let json arr ← json.parse("[1]")
    let string arr_wire ← json.stringify(arr)
    let json obj ← json.parse("{\"a\":1}")
    let string obj_wire ← json.stringify(obj)
    print arr_wire
    print obj_wire
  }
  catch err {
    print err
  }
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected norma:json package compile success, got {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("pub mod json"));
    assert!(output.code.contains("fn parse"));
    assert!(output.code.contains("fn stringify"));
    assert!(output.code.contains("crate::json::solve::parse"));
    assert!(output.code.contains("crate::json::serialize::stringify"));
    assert!(output.code.contains("pub mod solve"));
    assert!(output.code.contains("pub mod serialize"));
    assert!(output.code.contains("fn parse_value"));
    assert!(output.code.contains("fn encode"));
    assert!(
        !output
            .code
            .contains("deferred pending runtime codec dispatch")
    );
    assert!(!output.code.contains("faber::Json::parse"));
    assert!(!output.code.contains(".to_wire()"));
    assert!(!output.code.contains("norma::json::parse"));
    assert!(!output.code.contains("crate::norma::json"));
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "json runtime e2e builds generated Rust; run with ignored integration checks"]
fn run_package_validates_norma_json_object_array_roundtrip() {
    let dir = test_temp_dir("norma-json-run-roundtrip");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:json" json

@ json
class Payload {
  mut string name
  mut list<int> counts
}

main {
  do {
    let string original ← "{\"counts\":[1,2],\"name\":\"Ada\"}"
    let json parsed ← json.parse(original)
    let Payload payload ← parsed ↦ Payload
    let json encoded ← json.parse(original)
    let string wire ← json.stringify(encoded)
    let json reparsed ← json.parse(wire)
    let Payload roundtrip ← reparsed ↦ Payload
    print payload.name
    print payload.counts.longitudo()
    print wire
    print roundtrip.name
    print roundtrip.counts.longitudo()
  }
  catch err {
    print err
  }
}
"#,
    )
    .expect("write entry");

    let stdout = compile_emit_build_run(&entry);
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        vec!["Ada", "2", r#"{"counts":[1,2],"name":"Ada"}"#, "Ada", "2"]
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_package_prefers_locked_norma_interfaces_over_library_home_without_dependency() {
    let dir = test_temp_dir("locked-norma-platform-default");
    let src = dir.join("src");
    let locked_interfaces = dir.join("store").join("norma/0.1.0/interfaces");
    let library_home = dir.join("library-home");
    fs::create_dir_all(&src).expect("create src");
    fs::create_dir_all(locked_interfaces.join("fs")).expect("create locked interfaces");
    fs::create_dir_all(library_home.join("norma/src/fs")).expect("create fallback interfaces");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "locked-norma-platform-default"
version = "0.1.0"

[paths]
entry = "src/main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("faber.lock"),
        format!(
            r#"
[[package]]
name = "norma"
version = "0.1.0"
source = "path"
package_root = "{}"
kind = "source"
target_language = "rust"
target_triple = "host"
target_manifest = "{}"
interface_root = "{}"
artifact = ""
crate = "norma"
rustc = ""
"#,
            dir.join("store/norma/0.1.0").display(),
            dir.join("store/norma/0.1.0/targets/cista.toml").display(),
            locked_interfaces.display(),
        ),
    )
    .expect("write lock");
    fs::write(
        locked_interfaces.join("fs/path.fab"),
        r#"+++
locale = "la"
+++
@ publica
functio locked_label() → textus {
  redde "locked"
}
"#,
    )
    .expect("write locked norma interface");
    fs::write(
        library_home.join("norma/src/fs/path.fab"),
        r#"+++
locale = "la"
+++
@ publica
functio fallback_label() → textus {
  redde "fallback"
}
"#,
    )
    .expect("write fallback norma interface");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:fs/path" path

main {
  print path.locked_label()
}
"#,
    )
    .expect("write entry");

    let result =
        compile_with_faber_seams(&Config::default().with_library_home(library_home), &entry);
    assert!(
        result.success(),
        "expected locked norma platform default compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(output.code.contains("locked_label"));
    assert!(!output.code.contains("fallback_label"));
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "requires a rustfmt binary on PATH; manual formatting proof"]
fn package_emits_rustfmt_clean_generated_main_for_multifile_package() {
    let dir = test_temp_dir("rustfmt-clean-multifile-package");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "./thing" thing

main {
  print thing.label()
}
"#,
    )
    .expect("write entry");
    fs::write(
        dir.join("thing.fab"),
        r#"
@ public
fn label() → string {
  return "ok"
}
"#,
    )
    .expect("write module");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected multifile package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    let layout = discover_build_layout(&entry).expect("layout");
    emit_generated_crate(&layout, &output.code, None).expect("emit generated crate");

    let rustfmt = Command::new("rustfmt")
        .args(["--edition", "2021", "--check"])
        .arg(&layout.generated_rust_entry)
        .output()
        .expect("rustfmt");
    assert!(
        rustfmt.status.success(),
        "generated package main.rs must be rustfmt-clean\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&rustfmt.stdout),
        String::from_utf8_lossy(&rustfmt.stderr)
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_field_names_default_preserves_source_spelling() {
    let dir = test_temp_dir("rust-field-names-preserve");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
class PersonaNova {
  mut string nomenLongum
}

main {
  let _ p ← PersonaNova { nomenLongum = "Marcus" }
  print p.nomenLongum
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("pub nomenLongum: String"));
    assert!(output.code.contains("nomenLongum: \"Marcus\".to_string()"));
    assert!(output.code.contains("p.nomenLongum"));
    assert!(!output.code.contains("nomen_longum"));
}

/// `rust_field_names = "snake_case"` renames the generated Rust identifiers, but
/// a genus and a discretio variant print their construction literal (D2.8,
/// rd4a/pr3), so the source spelling legitimately survives inside the `Debug`
/// `write!` format string. Any other occurrence is an un-renamed identifier.
#[cfg(feature = "hir-rust")]
fn assert_source_field_name_only_in_print_literal(code: &str, source_name: &str) {
    for line in code.lines().filter(|line| line.contains(source_name)) {
        assert!(
            line.contains("write!(f, \""),
            "source field name {source_name:?} survived outside the D2.8 print literal: {line}"
        );
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_field_names_snake_case_manifest_policy_renames_generated_fields() {
    let dir = test_temp_dir("rust-field-names-snake-case");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "field-policy"

[paths]
entry = "main.fab"

[build]
rust_field_names = "snake_case"
"#,
    )
    .expect("write manifest");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"
class PersonaNova {
  mut string nomenLongum
}

main {
  let _ p ← PersonaNova { nomenLongum = "Marcus" }
  print p.nomenLongum
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("pub nomen_longum: String"));
    assert!(output.code.contains("nomen_longum: \"Marcus\".to_string()"));
    assert!(output.code.contains("p.nomen_longum"));
    assert!(!output.code.contains("pub nomenLongum"));
    assert!(!output.code.contains("p.nomenLongum"));
    assert_source_field_name_only_in_print_literal(&output.code, "nomenLongum");
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_field_names_snake_case_manifest_policy_rejects_field_collisions() {
    let dir = test_temp_dir("rust-field-names-snake-case-collision");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "field-policy"

[paths]
entry = "main.fab"

[build]
rust_field_names = "snake_case"
"#,
    )
    .expect("write manifest");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"
class Collidens {
  mut string fooBar
  mut string foo_bar
}

main {
  print "x"
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(result.output.is_none());
    assert!(result.diagnostics.iter().any(|diag| {
        diagnostic_has_issue(diag, "rust_field_name_collision")
            && diagnostic_has_arg(diag, "owner_kind", "genus")
            && diagnostic_has_arg(diag, "owner", "Collidens")
            && diagnostic_has_arg(diag, "previous_field", "fooBar")
            && diagnostic_has_arg(diag, "field", "foo_bar")
            && diagnostic_has_arg(diag, "rust_field", "foo_bar")
    }));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_field_names_snake_case_manifest_policy_renames_variant_fields() {
    let dir = test_temp_dir("rust-field-names-snake-case-variant");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "field-policy"

[paths]
entry = "main.fab"

[build]
rust_field_names = "snake_case"
"#,
    )
    .expect("write manifest");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    let entry = src.join("main.fab");
    fs::write(
        &entry,
        r#"
union Nuntius {
  Clavis { string nomenLongum }
}

fn tracta(Nuntius n) → string {
  match n {
    case Clavis let nomenLongum as captum {
      return captum
    }
  }
}

main {
  let Nuntius n ← variant Clavis { nomenLongum = "Julia" } ∷ Nuntius
  print tracta(n)
}
"#,
    )
    .expect("write entry");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "expected package compile success, got {:?}",
        result
            .diagnostics
            .iter()
            .map(|diag| (diag.code, diag.issue()))
            .collect::<Vec<_>>()
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };

    assert!(output.code.contains("nomen_longum: String"));
    assert!(output.code.contains("nomen_longum: l_captum"));
    assert_source_field_name_only_in_print_literal(&output.code, "nomenLongum");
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
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diagnostic_has_issue(diag, "invalid_package_manifest"))
    );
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
    assert!(diagnostic_has_issue(&err, "invalid_target_host"));
}

#[test]
fn manifest_device_steps_zero_fails_closed() {
    // S5-U5b: `[device] steps = 0` is a contradiction (a RepeatingStep
    // program must drive at least one step) — the manifest validation rejects
    // it at package load, never silently treated as absent.
    let dir = test_temp_dir("device-steps-zero");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "device-steps-zero"

[paths]
entry = "main.fab"

[device]
steps = 0
"#,
    )
    .expect("write manifest");
    let manifest_path = dir.join("faber.toml");
    let manifest = read_manifest(&manifest_path).expect("read manifest");
    let err = validate_manifest(&manifest, &manifest_path)
        .expect_err("a zero declared step count must fail closed");
    assert!(diagnostic_has_issue(&err, "package_device_steps_zero"));
}

#[test]
fn manifest_device_steps_parses_and_validates() {
    // S5-U5b: a positive `[device] steps` parses into the manifest device
    // surface and validates cleanly at package load.
    let dir = test_temp_dir("device-steps-valid");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "device-steps-valid"

[paths]
entry = "main.fab"

[device]
device = "auto"
steps = 250
"#,
    )
    .expect("write manifest");
    let manifest_path = dir.join("faber.toml");
    let manifest = read_manifest(&manifest_path).expect("read manifest");
    validate_manifest(&manifest, &manifest_path).expect("a positive step count validates");
    assert_eq!(manifest.device.steps, Some(250));
}

// S3-U2 cut: this fail-closed proof exercises the device-section builder,
// which compiles only under `device-runtime` (now opt-in, not in
// `full-targets`). Gated to the device feature; exercised by the opt-in
// runner proof (S3-U4).
#[cfg(feature = "device-runtime")]
#[test]
fn package_fmir_image_rejects_device_steps_on_single_run_program() {
    // S5-U5b fail-closed policy: the `[device] steps` channel applies only
    // to a RepeatingStep training program. A SingleRun device package
    // (compute kernels, no training loop) that declares a step count fails
    // package construction closed — never a silently dropped count.
    let dir = test_temp_dir("package-device-steps-single");
    fs::create_dir_all(dir.join("src")).expect("src dir");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "device-steps-single"
version = "0.1.0"
edition = "2026"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "fmir"
kind = "bin"

[device]
device = "auto"
steps = 250
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src").join("main.fab"),
        r"@ kernel
fn summa(tf32[2] x) → f32 {
    return x.sum()
}
",
    )
    .expect("write entry");
    let entry = dir.join("src").join("main.fab");
    let result = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    );
    let diagnostics = result.expect_err("steps on a SingleRun device program must fail closed");
    assert!(
        diagnostics
            .iter()
            .any(|diag| { diagnostic_has_issue(diag, "package_device_steps_not_repeating") })
    );
}

/// `faber build` of a `[device]` package requires Metal-compatible kernels, so
/// a kernel Metal's requirement row refuses (a `u32` product of up to 64 bits,
/// past the signed 64-bit carrier) stops the build by name before any records.
#[cfg(feature = "device-runtime")]
#[test]
fn package_fmir_image_refuses_a_kernel_the_metal_row_refuses() {
    let dir = test_temp_dir("package-device-metal-row");
    fs::create_dir_all(dir.join("src")).expect("src dir");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "device-metal-row"
version = "0.1.0"
edition = "2026"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "fmir"
kind = "bin"

[device]
device = "auto"
"#,
    )
    .expect("write manifest");
    fs::write(
        dir.join("src").join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_wide(tensor<u32, [8]> a, tensor<u32, [8]> b, mut tensor<u32, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x * b[[i]]) / 4294967296
    }
}
main {}
",
    )
    .expect("write entry");
    let entry = dir.join("src").join("main.fab");
    let result = build_fmir_image_for_faber(
        &Config::default().with_target(Target::MirFmirBinary),
        &entry,
        &[],
    );
    let diagnostics = result.expect_err("a kernel Metal refuses must not build a device section");
    assert!(
        diagnostics
            .iter()
            .any(|diag| diagnostic_has_issue(diag, "kernel_target_requirements_not_met")),
        "{diagnostics:?}"
    );
}

/// and the `return Err(format!(...))` a failable string `throw` lowers to in a
/// transitively imported module (`norma:value`'s `require_string`, reached
/// through `norma:fault`, carries one). An output sink returns
/// `Result<(), fault::IoFault>`, so it never produces that `Err` shape; a
/// regression that lowered a sink through `format!` would still fail here.
#[cfg(feature = "hir-rust")]
fn assert_format_macro_only_in_expected_sites(code: &str) {
    // The line sinks append the newline themselves, so `msg + "\n"` lowers
    // to the simple two-part concatenation. Any other formatting inside an
    // output sink is a regression.
    let newline_append =
        |line: &str| line.contains("format!(\"{}{}\",") && line.contains("\"\\n\")");
    for line in code.lines().filter(|line| line.contains("format!(")) {
        assert!(
            line.contains("write!(f, \"")
                || line.trim_start().starts_with("return Err(format!(")
                || newline_append(line),
            "format! outside a D2.8 construction-literal Debug impl, a failable throw, or a newline append: {line}"
        );
    }
    for member in [
        "write_partial",
        "write_bytes",
        "write_line",
        "warn_line",
        "debug_line",
    ] {
        let start = code
            .find(&format!("fn {member}("))
            .unwrap_or_else(|| panic!("expected generated sink fn {member}"));
        let body = &code[start..];
        let end = body.find("\n    }\n").unwrap_or(body.len());
        for line in body[..end].lines().filter(|line| line.contains("format!(")) {
            assert!(
                newline_append(line),
                "output sink {member} lowered through format!: {line}"
            );
        }
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn console_eot4_native_output_sinks_canonical() {
    let dir = test_temp_dir("consolum-eot4-canonical");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:console" const write_partial as partial_sink, write_bytes as bytes_sink, write_line as line_sink, warn_line as warning_sink, debug_line as debug_sink
import from "norma:fault" fault

fn drain_sinks() → void ⇥ fault.IoFault {
  partial_sink("partial")
  partial_sink("chain")
  bytes_sink(|41 42|)
  line_sink("line")
  warning_sink("warning")
  debug_sink("debug")
}

main {
  drain_sinks()
}
"#,
    )
    .expect("write canonical consolum fixture");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "canonical consolum output fixture should compile: {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };

    for member in [
        "write_partial",
        "write_bytes",
        "write_line",
        "warn_line",
        "debug_line",
    ] {
        assert!(
            output.code.contains(&format!("crate::console::{member}")),
            "expected in-crate consolum call for {member}:\n{}",
            output.code
        );
    }
    for route in ["consolum:dic", "consolum:funde", "consolum:mone"] {
        assert!(
            output.code.contains(route),
            "expected consolum provider route {route}:\n{}",
            output.code
        );
    }
    for route in ["consolum:scribe", "consolum:vide"] {
        assert!(
            !output.code.contains(route),
            "retired consolum provider route {route} must be absent:\n{}",
            output.code
        );
    }

    assert!(!output.code.contains("println!"));
    assert_format_macro_only_in_expected_sites(&output.code);
}

#[cfg(feature = "hir-rust")]
#[test]
fn console_eot4_native_output_sinks_la_surface() {
    let dir = test_temp_dir("consolum-eot4-la");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
importa ex "norma:console" fixum dic ut partial_sink
importa ex "norma:console" fixum funde ut bytes_sink
importa ex "norma:console" fixum scribe ut line_sink
importa ex "norma:console" fixum mone ut warning_sink
importa ex "norma:console" fixum vide ut debug_sink
importa ex "norma:fault" fault

functio drain_sinks() → vacuum ⇥ fault.IoFault {
  partial_sink("partial")
  partial_sink("chain")
  bytes_sink(|43 44|)
  line_sink("line")
  warning_sink("warning")
  debug_sink("debug")
}

incipit {
  drain_sinks()
}
"#,
    )
    .expect("write la consolum fixture");

    let la_path = radix::module::locale::workspace_locale_pack_path("la");
    let la_pack =
        radix::module::locale::LocalePack::from_toml_path(la_path).expect("load la locale pack");
    let config = Config::default().with_locale_pack(la_pack);
    let result = compile_with_faber_seams(&config, &entry);
    assert!(
        result.success(),
        "la-surface consolum output fixture should compile: {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };

    for surface in ["dic", "funde", "scribe", "mone", "vide"] {
        assert!(
            output.code.contains(&format!("crate::console::{surface}")),
            "expected la-surface member to lower to in-crate consolum call for {surface}:\n{}",
            output.code
        );
    }
    for route in ["consolum:dic", "consolum:funde", "consolum:mone"] {
        assert!(
            output.code.contains(route),
            "expected la-surface consolum provider route {route}:\n{}",
            output.code
        );
    }
    for route in ["consolum:scribe", "consolum:vide"] {
        assert!(
            !output.code.contains(route),
            "retired la-surface consolum provider route {route} must be absent:\n{}",
            output.code
        );
    }

    assert!(!output.code.contains("println!"));
    assert_format_macro_only_in_expected_sites(&output.code);
}

#[cfg(feature = "hir-rust")]
#[test]
fn console_eot4_input_values_canonical() {
    let dir = test_temp_dir("consolum-eot4-input-canonical");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:console" const read_line as line_reader, read_bytes as bytes_reader

main {
  let string line ← line_reader() coalesce ""
  let list<b8> chunk ← bytes_reader(4) coalesce |00|
}
"#,
    )
    .expect("write canonical consolum input fixture");

    let result = compile_with_faber_seams(&Config::default(), &entry);
    assert!(
        result.success(),
        "canonical consolum input fixture should compile: {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };

    assert!(
        output.code.contains("crate::console::read_line"),
        "expected in-crate read_line call:\n{}",
        output.code
    );
    assert!(
        output.code.contains("crate::console::read_bytes"),
        "expected in-crate read_bytes call:\n{}",
        output.code
    );
    assert!(output.code.contains("fn read_line"));
    assert!(output.code.contains("pub(crate) fn read_bytes"));
    assert!(output.code.contains("consolum:lege"));
    assert!(output.code.contains("consolum:hauri"));
    assert!(
        output.code.contains("consolum:desinit"),
        "expected console readers to probe consolum:desinit before reading:\n{}",
        output.code
    );
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(!output.code.contains("norma::console::read_line"));
    assert!(!output.code.contains("norma::console::read_bytes"));
    assert!(!output.code.contains("crate::norma::hal::console"));
    assert!(!output.code.contains("builtin-claim"));
    assert!(!output.code.contains("builtin-claimed"));
    assert!(!output.code.contains("println!"));
}

#[cfg(feature = "hir-rust")]
#[test]
fn console_eot4_input_values_la_surface() {
    let dir = test_temp_dir("consolum-eot4-input-la");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
importa ex "norma:console" fixum lege ut line_reader
importa ex "norma:console" fixum hauri ut bytes_reader
importa ex "norma:console" fixum scribe ut line_sink
importa ex "norma:console" fixum funde ut bytes_sink
importa ex "norma:fs" fixum lege ut terra_lege

incipit {
  line_sink(line_reader() vel "")
  bytes_sink(bytes_reader(4) vel |00|)
  line_sink(terra_lege("data.txt"))
}
"#,
    )
    .expect("write la consolum input fixture");

    let la_path = radix::module::locale::workspace_locale_pack_path("la");
    let la_pack =
        radix::module::locale::LocalePack::from_toml_path(la_path).expect("load la locale pack");
    let config = Config::default().with_locale_pack(la_pack);
    let result = compile_with_faber_seams(&config, &entry);
    assert!(
        result.success(),
        "la-surface consolum input fixture should compile: {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };

    assert!(
        output
            .code
            .contains("use crate::console::lege as line_reader"),
        "expected la lege to resolve to the console member, not fs:\n{}",
        output.code
    );
    assert!(
        output
            .code
            .contains("use crate::console::hauri as bytes_reader"),
        "expected la hauri to resolve to the consolum member:\n{}",
        output.code
    );
    assert!(
        output.code.contains("use crate::fs::lege as terra_lege"),
        "expected fs lege to stay module-scoped to fs:\n{}",
        output.code
    );
    assert!(output.code.contains("pub(crate) fn read_line"));
    assert!(output.code.contains("pub(crate) fn read_bytes"));
    assert!(
        output.code.contains("crate::fs::lege"),
        "expected fs lege stub to be emitted:\n{}",
        output.code
    );
    assert!(output.code.contains("consolum:lege"));
    assert!(output.code.contains("consolum:hauri"));
    assert!(
        output.code.contains("consolum:desinit"),
        "expected console readers to probe consolum:desinit before reading:\n{}",
        output.code
    );
    assert!(output.code.contains("solum:lege"));
    assert!(output.code.contains("faber::frame::sermo_open"));
    assert!(!output.code.contains("norma::console::read_line"));
    assert!(!output.code.contains("norma::console::read_bytes"));
    assert!(!output.code.contains("crate::norma::hal::console"));
    assert!(!output.code.contains("builtin-claim"));
    assert!(!output.code.contains("builtin-claimed"));
    assert!(!output.code.contains("println!"));
}

#[test]
#[ignore = "runner serves consolum:hauri through faber-leaf process stdin, so BufferHost.with_stdin_bytes is never delivered; at EOF the empty read faults ERR005 IoFault.InvalidArgument on write"]
fn console_eot4_input_interpreted_stdin_roundtrip() {
    let dir = test_temp_dir("consolum-eot4-input-run");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r#"
import from "norma:console" const read_line, read_bytes, write_line, write_bytes
import from "norma:fault" fault

fn echo_line(string msg) → void ⇥ fault.IoFault {
  write_line(msg)
}

fn echo_bytes(list<b8> data) → void ⇥ fault.IoFault {
  write_bytes(data)
}

fn relay() → void ⇥ fault.IoFault {
  echo_line(read_line() coalesce "")
  echo_bytes(read_bytes(4) coalesce |00|)
  echo_line("")
}

main {
  relay()
}
"#,
    )
    .expect("write interpreted consolum input fixture");

    let mut host = BufferHost::default()
        .with_stdin_lines(["salve"])
        .with_stdin_bytes([66, 89, 84, 69]);
    let result = run_mir_for_faber(&Config::default(), &entry, &mut host);
    assert!(
        result.is_ok(),
        "expected consolum input round-trip run success, got {:?}",
        result
            .err()
            .unwrap_or_default()
            .iter()
            .map(|diag| (diag.code, diag.issue(), diag.args.clone()))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        host.stdout_lines,
        vec!["salve".to_owned(), "BYTE".to_owned()]
    );
}

// ---------------------------------------------------------------------------
// Transitive library imports (norma: closure + interface provenance)
// ---------------------------------------------------------------------------

#[cfg(feature = "hir-rust")]
fn repo_norma_source_file(relative_path: &str) -> PathBuf {
    radix::program::library_home()
        .expect("library home resolves in-tree")
        .join("norma/src")
        .join(format!("{relative_path}.fab"))
}

fn write_temp_library_fixture(dir: &Path, relative_path: &str, source: &str) {
    let path = dir.join("norma/src").join(format!("{relative_path}.fab"));
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create library fixture dir");
    }
    fs::write(path, source).expect("write library fixture");
}

#[cfg(feature = "hir-rust")]
fn seed_temp_library_text(library_home: &Path) {
    let source = repo_norma_source_file("text");
    let dest = library_home.join("norma/src/text.fab");
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).expect("create norma dir");
    }
    fs::copy(&source, &dest).expect("copy text.fab into temp library");
}

fn config_with_library_home(library_home: &Path) -> Config {
    Config::default().with_library_home(library_home.to_path_buf())
}

#[test]
fn check_package_reports_the_locale_an_undeclared_file_reads_as() {
    // `faber check <file>` takes the package route; the default `en` reading
    // of Latin keywords fails, and the advisory names the locale that fits.
    // Latin surface copied from corpus/reference/keyword/fac/fac-omnia-dum.fab, no frontmatter.
    let dir = test_temp_dir("undeclared-latin-file");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "incipit {\n    varia numerus i ← 0\n    fac omnia {\n        i ← i + 1\n        nota \"iteratio §\"(i)\n        si i ≽ 3 {\n            iace \"tertia\"\n        }\n    }\n    cape err {\n        nota \"interceptum\"\n    } dum i ≺ 10\n    nota \"finis §\"(i)\n}\n",
    )
    .expect("write entry");

    let (config, _) =
        config_with_locale(Target::HirRust, &entry, None, None).expect("default config");
    let diagnostics = check_with_faber_seams(&config, &entry);

    let note = diagnostics
        .iter()
        .position(|diag| {
            diag.code == Some("LOCALE002")
                && diagnostic_has_issue(diag, "source_reads_as_other_locale")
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
