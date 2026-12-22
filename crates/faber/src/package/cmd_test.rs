use crate::package::test_support::test_temp_dir;
use radix::module::codegen::Target;
use std::fs;

use super::build_layout::{discover_build_layout, is_manifestless_single_file};

#[test]
fn manifest_backed_package_keeps_its_own_target_tree() {
    let package = test_temp_dir("single-pkg");
    let out_dir = test_temp_dir("single-pkg-out");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"keeps-target\"\nversion = \"0.1.0\"\n",
    )
    .expect("manifest");
    let source = package.join("main.fab");
    fs::write(&source, "main { }\n").expect("write source");

    assert!(!is_manifestless_single_file(&source));
    let layout = discover_build_layout(&source, &out_dir).expect("layout");
    assert!(
        layout
            .generated_crate_root
            .starts_with(layout.package_root.join("target"))
    );
}

#[test]
fn emit_single_file_targets_keep_the_direct_compiler_route() {
    let dir = test_temp_dir("emit-direct-single-file");
    let source = dir.path().join("main.fab");
    fs::write(&source, "main { }\n").expect("write source");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"routing\"\nversion = \"0.1.0\"\n",
    )
    .expect("write manifest");

    let input = vec![source.display().to_string()];
    for target in [Target::HirRust, Target::HirFhir, Target::MirWasm] {
        assert!(
            !super::use_package_compiler_for_emit_from_args(target, &input, false),
            "{target} import-free lone .fab emission must use the direct compiler route"
        );
        assert!(
            super::use_package_compiler_for_emit_from_args(target, &input, true),
            "explicit package mode must still use package compilation for {target}"
        );
        assert!(
            super::use_package_compiler_for_emit_from_args(
                target,
                &[dir.path().display().to_string()],
                false,
            ),
            "directory emission must still use package compilation for {target}"
        );
    }
    // Metal text has no direct single-file lane: the merged package consumer
    // is the only route that joins imported concrete device registrations
    // before the Metal emitter runs, so a lone `.fab` takes it too.
    assert!(
        super::use_package_compiler_for_emit_from_args(Target::MirMetal, &input, false),
        "metal-text emission takes the package lane for a lone .fab"
    );
}

#[test]
fn rust_emit_routes_single_file_imports_through_package_discovery() {
    let dir = test_temp_dir("emit-rust-import-routing");
    let sibling = dir.path().join("sibling.fab");
    let sibling_consumer = dir.path().join("sibling-consumer.fab");
    let norma_consumer = dir.path().join("norma-consumer.fab");
    fs::write(&sibling, "@ public\nconst signed BASE = 5\n").expect("write sibling module");
    fs::write(
        &sibling_consumer,
        "import from \"./sibling\" const BASE\nmain { print BASE }\n",
    )
    .expect("write sibling consumer");
    fs::write(
        &norma_consumer,
        "import from \"norma:console\" const print\nmain { print(\"hello\") }\n",
    )
    .expect("write norma consumer");

    for source in [&sibling_consumer, &norma_consumer] {
        assert!(
            super::use_package_compiler_for_emit_from_args(
                Target::HirRust,
                &[source.display().to_string()],
                false,
            ),
            "Rust emission must use package discovery when imports need assembled modules"
        );
    }
}

fn build_command_for(
    input: &std::path::Path,
    explicit: Option<Target>,
) -> radix::services::BuildCommand {
    radix::services::BuildCommand {
        device_mode: radix::module::driver::DeviceMode::Explicit,
        input: input.display().to_string(),
        out_dir: std::path::PathBuf::new(),
        out_dir_explicit: false,
        package: false,
        release: false,
        threads: None,
        target: explicit.unwrap_or(Target::MirClif),
        target_explicit: explicit.is_some(),
        diagnostic_policy: radix::module::driver::DiagnosticPolicy::default(),
        locale: None,
        diagnostics_locale: None,
        diagnostic_mode: radix::services::DiagnosticMode::Normal,
        linker: None,
    }
}

#[test]
fn build_without_a_declared_target_keeps_the_default_target() {
    let dir = test_temp_dir("build-default-target");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("source");
    let manifest = dir.join("faber.toml");
    let body = "[package]\nname = \"p\"\n[paths]\nentry = \"main.fab\"\n";
    fs::write(&manifest, body).expect("manifest");
    assert_eq!(
        super::resolve_build_target(&build_command_for(dir.path(), None), dir.path()),
        Target::MirClif,
        "an omitted manifest target does not become the FHIR identity for a build"
    );

    fs::write(&manifest, format!("{body}[build]\ntarget = \"rust\"\n")).expect("manifest");
    assert_eq!(
        super::resolve_build_target(&build_command_for(dir.path(), None), dir.path()),
        Target::HirRust,
        "a declared manifest target wins over the default"
    );
    assert_eq!(
        super::resolve_build_target(
            &build_command_for(dir.path(), Some(Target::HirGo)),
            dir.path()
        ),
        Target::HirGo,
        "an explicit flag wins over the manifest"
    );

    fs::write(&manifest, format!("{body}[build]\nkind = \"lib\"\n")).expect("manifest");
    assert_eq!(
        super::resolve_build_target(&build_command_for(dir.path(), None), dir.path()),
        Target::HirFhir,
        "a library keeps its package image"
    );
}

#[test]
fn target_not_in_this_build_uses_canonical_spelling_for_every_gated_target() {
    for target in [
        Target::HirFhir,
        Target::MirWasm,
        Target::MirMetal,
        Target::HirGo,
        Target::HirRust,
        Target::HirTypeScript,
    ] {
        let diag = super::super::target_gate::target_not_in_this_build(target);
        assert_eq!(
            diag.diagnostic_id,
            Some(radix::module::diagnostics::DiagnosticId::TargetNotInThisBuild)
        );
        let reported = diag
            .args
            .iter()
            .find(|arg| arg.name == "target")
            .map(|arg| arg.value.as_str());
        assert_eq!(reported, Some(target.as_str()));
    }
}

#[test]
fn rust_is_an_emitted_host_target_for_thread_selection() {
    // `faber build -t rust --threads 1` bakes a fixed lane width into the
    // generated host, so Rust must be selected by the emitted-host gate.
    assert!(super::emitted_host_target(Target::HirRust));
    assert!(super::emitted_host_target(Target::HirGo));
    assert!(!super::emitted_host_target(Target::HirFaber));
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_package_build_lands_inside_the_package_target_dir() {
    // `faber build hello` from the directory containing `hello/` must not link
    // `./hello`, which is the package directory itself.
    let parent = test_temp_dir("clif-package-default");
    let package = parent.join("hello");
    fs::create_dir_all(package.join("src")).expect("src");
    fs::write(package.join("src/main.fab"), "main { }\n").expect("entry");
    fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"hello\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n",
    )
    .expect("manifest");

    let (dir, stem) =
        super::clif_link_destination(&package, std::path::Path::new("."), false, true)
            .expect("package destination");
    assert_eq!(dir, package.join("target/faber/clif"));
    assert_eq!(stem, "hello");
    assert!(!parent.join("hello").is_file());

    let (dir, stem) =
        super::clif_link_destination(&package, std::path::Path::new("dist"), true, true)
            .expect("explicit destination");
    assert_eq!(dir, std::path::PathBuf::from("dist"));
    assert_eq!(stem, "hello");

    // A package-shaped single file keeps the caller's directory and its own stem.
    let single = parent.join("main.fab");
    fs::write(&single, "main { }\n").expect("single-file source");
    let (dir, stem) = super::clif_link_destination(&single, std::path::Path::new("."), false, true)
        .expect("single-file destination");
    assert_eq!(dir, std::path::Path::new("."));
    assert_eq!(stem, "main");
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_package_build_with_explicit_out_dir_uses_manifest_package_name() {
    let parent = test_temp_dir("clif-package-manifest-name");
    let package = parent.join("workspace");
    fs::create_dir_all(package.join("src")).expect("src");
    fs::write(package.join("src/main.fab"), "main { }\n").expect("entry");
    let manifest = package.join("faber.toml");
    fs::write(
        &manifest,
        "[package]\nname = \"ledger\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n",
    )
    .expect("manifest");

    // Directory input with explicit `-o dist` uses `[package] name`, not `workspace`.
    let (dir, stem) =
        super::clif_link_destination(&package, std::path::Path::new("dist"), true, true)
            .expect("explicit dir destination");
    assert_eq!(dir, std::path::PathBuf::from("dist"));
    assert_eq!(stem, "ledger");

    // Manifest file input with explicit `-o dist` also uses `[package] name`, not `faber`.
    let (dir, stem) =
        super::clif_link_destination(&manifest, std::path::Path::new("dist"), true, true)
            .expect("explicit manifest destination");
    assert_eq!(dir, std::path::PathBuf::from("dist"));
    assert_eq!(stem, "ledger");

    // Source file inside a manifest-backed package also uses `[package] name`, not `main`.
    let entry = package.join("src/main.fab");
    let (dir, stem) =
        super::clif_link_destination(&entry, std::path::Path::new("dist"), true, true)
            .expect("explicit package source destination");
    assert_eq!(dir, std::path::PathBuf::from("dist"));
    assert_eq!(stem, "ledger");

    // Manifestless single file with explicit `-o dist` keeps its own file stem.
    let single = parent.join("tool.fab");
    fs::write(&single, "main { }\n").expect("single-file source");
    let (dir, stem) =
        super::clif_link_destination(&single, std::path::Path::new("dist"), true, true)
            .expect("single-file explicit destination");
    assert_eq!(dir, std::path::PathBuf::from("dist"));
    assert_eq!(stem, "tool");
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_package_build_from_parent_directory_writes_inside_the_package() {
    const ROOT: &str = "FABER_CLIF_PACKAGE_DEST_ROOT";
    let package = if let Some(root) = std::env::var_os(ROOT) {
        std::path::PathBuf::from(root)
    } else {
        let parent = test_temp_dir("clif-package-build");
        let package = parent.join("hello");
        fs::create_dir_all(package.join("src")).expect("src");
        fs::write(package.join("src/main.fab"), "main {\n}\n").expect("entry");
        fs::write(
            package.join("faber.toml"),
            "[package]\nname = \"hello\"\nversion = \"0.1.0\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n",
        )
        .expect("manifest");
        let module = module_path!().split_once("::").unwrap().1;
        let test =
            format!("{module}::clif_package_build_from_parent_directory_writes_inside_the_package");
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .current_dir(parent.path())
            .env(ROOT, package.display().to_string())
            .args(["--exact", &test, "--nocapture"])
            .output()
            .expect("run isolated test");
        assert!(
            output.status.success(),
            "child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let expected = package.join("target/faber/clif/hello");
        assert!(
            expected.is_file(),
            "missing {}: stdout={} stderr={}",
            expected.display(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout)
                .contains(&expected.to_string_lossy().to_string()),
            "the build must print the package-local executable path"
        );
        assert!(
            !parent.path().join("hello.o").exists(),
            "the caller's directory must not receive the package object"
        );
        return;
    };
    super::cmd_build(
        radix::services::BuildCommand {
            device_mode: radix::module::driver::DeviceMode::Explicit,
            input: package.display().to_string(),
            out_dir: std::path::PathBuf::from("."),
            out_dir_explicit: false,
            package: true,
            release: false,
            threads: None,
            target: Target::MirClif,
            target_explicit: true,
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
    );
}

#[test]
fn package_build_route_selects_each_package_backend_and_defers_every_other_target() {
    use super::PackageBuildRoute;
    use super::package_build_route;

    let table = [
        (Target::MirScena, Some(PackageBuildRoute::Scena)),
        (Target::HirFhir, Some(PackageBuildRoute::Fhir)),
        (Target::MirWasm, None),
        (Target::MirMetal, Some(PackageBuildRoute::Metal)),
        (Target::HirTypeScript, None),
        (Target::HirGo, None),
        (Target::HirC, None),
        (Target::HirPython, None),
        (Target::MirStepper, None),
        (Target::HirRust, None),
        (Target::HirSwift, None),
        (Target::HirFaber, None),
        (Target::MirClif, None),
        (Target::MirAmd, None),
    ];
    assert_eq!(
        table.len(),
        Target::ALL.len(),
        "every target identity has a route row"
    );
    for (target, expected) in table {
        assert_eq!(
            package_build_route(true, target),
            expected,
            "package route for {target}"
        );
        assert_eq!(
            package_build_route(false, target),
            None,
            "single-file inputs must not take a package route: {target}"
        );
    }
}

#[test]
fn output_build_route_selects_dedicated_outputs_and_emits_every_other_target() {
    use super::OutputBuildRoute;
    use super::output_build_route;

    let table = [
        (Target::MirClif, OutputBuildRoute::Clif),
        (Target::HirRust, OutputBuildRoute::EmittedFile),
        (Target::MirScena, OutputBuildRoute::EmittedFile),
        (Target::MirStepper, OutputBuildRoute::EmittedFile),
        (Target::HirTypeScript, OutputBuildRoute::EmittedFile),
        (Target::HirGo, OutputBuildRoute::EmittedFile),
        (Target::HirSwift, OutputBuildRoute::EmittedFile),
        (Target::HirPython, OutputBuildRoute::EmittedFile),
        (Target::HirC, OutputBuildRoute::EmittedFile),
        (Target::HirFaber, OutputBuildRoute::EmittedFile),
        (Target::HirFhir, OutputBuildRoute::EmittedFile),
        (Target::MirWasm, OutputBuildRoute::EmittedFile),
        (Target::MirAmd, OutputBuildRoute::EmittedFile),
        (Target::MirMetal, OutputBuildRoute::EmittedFile),
    ];
    assert_eq!(
        table.len(),
        Target::ALL.len(),
        "every target identity has a route row"
    );
    for (target, expected) in table {
        assert_eq!(
            output_build_route(target),
            expected,
            "output route for {target}"
        );
    }
}

#[test]
fn check_route_table_covers_precedence_library_exemption_and_stepper_lowering() {
    use super::CheckRouting;
    use super::route_check;

    let cases = [
        (
            false,
            None,
            None,
            None,
            false,
            CheckRouting {
                check_target: Target::MirClif,
                target_explicit: false,
                refusal_target: None,
            },
        ),
        (
            false,
            None,
            Some(Target::HirFhir),
            None,
            false,
            CheckRouting {
                check_target: Target::HirFhir,
                target_explicit: false,
                refusal_target: None,
            },
        ),
        (
            false,
            Some(Target::HirGo),
            Some(Target::HirFhir),
            Some(Target::HirC),
            false,
            CheckRouting {
                check_target: Target::HirGo,
                target_explicit: true,
                refusal_target: Some(Target::HirGo),
            },
        ),
        (
            false,
            Some(Target::MirStepper),
            None,
            None,
            false,
            CheckRouting {
                check_target: Target::MirStepper,
                target_explicit: true,
                refusal_target: Some(Target::MirStepper),
            },
        ),
        (
            true,
            Some(Target::MirStepper),
            None,
            None,
            false,
            CheckRouting {
                check_target: Target::MirStepper,
                target_explicit: true,
                refusal_target: None,
            },
        ),
        (
            false,
            None,
            None,
            Some(Target::HirGo),
            false,
            CheckRouting {
                check_target: Target::MirClif,
                target_explicit: true,
                refusal_target: Some(Target::HirGo),
            },
        ),
        (
            false,
            None,
            None,
            Some(Target::HirGo),
            true,
            CheckRouting {
                check_target: Target::MirClif,
                target_explicit: true,
                refusal_target: None,
            },
        ),
        (
            false,
            Some(Target::HirC),
            None,
            Some(Target::HirGo),
            true,
            CheckRouting {
                check_target: Target::HirC,
                target_explicit: true,
                refusal_target: Some(Target::HirC),
            },
        ),
        (
            false,
            None,
            Some(Target::HirPython),
            Some(Target::HirGo),
            true,
            CheckRouting {
                check_target: Target::HirPython,
                target_explicit: true,
                refusal_target: None,
            },
        ),
    ];
    for (lower, requested, manifest, declared, library, expected) in cases {
        assert_eq!(
            route_check(lower, requested, manifest, declared, library),
            expected,
            "lower={lower} requested={requested:?} manifest={manifest:?} declared={declared:?} library={library}"
        );
    }
}

#[test]
fn check_route_table_is_exhaustive_over_every_combination() {
    use super::route_check;

    let targets = [
        None,
        Some(Target::MirStepper),
        Some(Target::MirClif),
        Some(Target::HirRust),
        Some(Target::HirGo),
    ];
    for lower in [false, true] {
        for requested in targets {
            for manifest in targets {
                for declared in targets {
                    for library in [false, true] {
                        let routing = route_check(lower, requested, manifest, declared, library);
                        assert_eq!(
                            routing.check_target,
                            requested.or(manifest).unwrap_or(Target::MirClif),
                            "analysis target: lower={lower} requested={requested:?} manifest={manifest:?}"
                        );
                        assert_eq!(
                            routing.target_explicit,
                            requested.is_some() || declared.is_some(),
                            "explicit bit: requested={requested:?} declared={declared:?}"
                        );
                        let expected_refusal = if lower && requested == Some(Target::MirStepper) {
                            None
                        } else if requested.is_some() {
                            requested
                        } else if declared.is_some() && !library {
                            declared
                        } else {
                            None
                        };
                        assert_eq!(
                            routing.refusal_target, expected_refusal,
                            "refusal target: lower={lower} requested={requested:?} declared={declared:?} library={library}"
                        );
                    }
                }
            }
        }
    }
}

const SINGLE_FILE_AIR_BACKWARD_SOURCE: &str = r#"@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 {
    return x.sum()
}


main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ grads ← f_bwd(x, 1.0)
}
"#;

fn check_command_for(path: &std::path::Path) -> radix::services::CheckCommand {
    radix::services::CheckCommand {
        device_mode: radix::module::driver::DeviceMode::Explicit,
        input: vec![path.display().to_string()],
        package: false,
        permissive: false,
        diagnostic_policy: radix::module::driver::DiagnosticPolicy::default(),
        diagnostic_mode: radix::services::DiagnosticMode::Normal,
        diagnostics_locale_pack: None,
        locale: None,
        diagnostics_locale: None,
        edition: None,
    }
}

fn check_diagnostics_for(
    input_path: &std::path::Path,
    requested_target: Option<Target>,
) -> (
    super::CheckRouting,
    Vec<radix::module::diagnostics::Diagnostic>,
) {
    let command = check_command_for(input_path);
    let routing = super::resolve_check_routing(input_path, false, requested_target, false);
    let (config, _) = super::resolve_check_config(
        &command,
        input_path,
        false,
        &routing,
        None,
        None,
        super::KernelPolicy::default(),
    );
    let diagnostics = radix::program::analyze::check_package(
        &config,
        input_path,
        &super::super::faber_analysis_seams(),
    );
    (routing, diagnostics)
}

fn assert_has_e1667_for_target(
    diagnostics: &[radix::module::diagnostics::Diagnostic],
    expected_target: &str,
) {
    let diag = diagnostics
        .iter()
        .find(|d| {
            d.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::LaneRequiresMirBackedTarget)
        })
        .unwrap_or_else(|| {
            panic!("expected E1667 (LaneRequiresMirBackedTarget), got: {diagnostics:?}")
        });
    assert_eq!(
        diag.args
            .iter()
            .find(|arg| arg.name == "lane")
            .map(|arg| arg.value.as_str()),
        Some("air"),
        "E1667 lane arg: {diag:?}"
    );
    assert_eq!(
        diag.args
            .iter()
            .find(|arg| arg.name == "target")
            .map(|arg| arg.value.as_str()),
        Some(expected_target),
        "E1667 target arg: {diag:?}"
    );
}

#[test]
fn untargeted_single_file_check_accepts_air_program_while_explicit_hir_targets_refuse_e1667() {
    let dir = test_temp_dir("single-file-air-check");
    let file = dir.join("repro.fab");
    fs::write(&file, SINGLE_FILE_AIR_BACKWARD_SOURCE).expect("write AIR reproducer");

    let (default_routing, default_diags) = check_diagnostics_for(&file, None);
    assert_eq!(default_routing.check_target, Target::MirClif);
    assert!(!default_routing.target_explicit);
    assert_eq!(default_routing.refusal_target, None);
    let default_errors: Vec<_> = default_diags.iter().filter(|d| d.is_error()).collect();
    assert!(
        default_errors.is_empty(),
        "untargeted single-file check must accept valid AIR programs: {default_errors:?}"
    );

    for target in [Target::HirRust, Target::HirPython] {
        let (explicit_routing, explicit_diags) = check_diagnostics_for(&file, Some(target));
        assert_eq!(explicit_routing.check_target, target);
        assert!(explicit_routing.target_explicit);
        assert_eq!(explicit_routing.refusal_target, Some(target));
        assert_has_e1667_for_target(&explicit_diags, target.as_str());
    }
}

#[test]
fn manifest_declared_target_takes_precedence_over_clif_default_on_check() {
    let dir = test_temp_dir("manifest-target-precedence-check");
    fs::create_dir_all(dir.join("src")).expect("create src");
    fs::write(dir.join("src/main.fab"), SINGLE_FILE_AIR_BACKWARD_SOURCE).expect("write source");
    let manifest = dir.join("faber.toml");

    fs::write(
        &manifest,
        r#"[package]
name = "air-rust-manifest"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
target = "rust"
"#,
    )
    .expect("write rust-targeted manifest");

    let (manifest_routing, manifest_diags) = check_diagnostics_for(dir.path(), None);
    assert_eq!(manifest_routing.check_target, Target::HirRust);
    assert!(manifest_routing.target_explicit);
    assert_eq!(manifest_routing.refusal_target, Some(Target::HirRust));
    assert_has_e1667_for_target(&manifest_diags, "rust");

    // Explicit `-t clif` still overrides the manifest target.
    let (override_routing, override_diags) =
        check_diagnostics_for(dir.path(), Some(Target::MirClif));
    assert_eq!(override_routing.check_target, Target::MirClif);
    assert!(override_routing.target_explicit);
    assert_eq!(override_routing.refusal_target, Some(Target::MirClif));
    let override_errors: Vec<_> = override_diags.iter().filter(|d| d.is_error()).collect();
    assert!(
        override_errors.is_empty(),
        "explicit -t clif must override manifest target = rust: {override_errors:?}"
    );

    // A manifest without `[build] target` keeps portable FHIR analysis and accepts AIR.
    fs::write(
        &manifest,
        r#"[package]
name = "air-untargeted-manifest"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write untargeted manifest");

    let (fhir_routing, fhir_diags) = check_diagnostics_for(dir.path(), None);
    assert_eq!(fhir_routing.check_target, Target::HirFhir);
    assert!(!fhir_routing.target_explicit);
    assert_eq!(fhir_routing.refusal_target, None);
    let fhir_errors: Vec<_> = fhir_diags.iter().filter(|d| d.is_error()).collect();
    assert!(
        fhir_errors.is_empty(),
        "untargeted manifest check must accept valid AIR programs: {fhir_errors:?}"
    );
}
