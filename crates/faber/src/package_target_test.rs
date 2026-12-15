use super::*;

#[test]
fn use_package_compiler_keeps_rust_and_metal_fab_on_package_path() {
    let fab = Path::new("main.fab");
    assert!(use_package_compiler(Target::HirRust, fab, false));
    assert!(use_package_compiler(Target::MirScena, fab, false));
    assert!(use_package_compiler(Target::HirFhir, fab, false));
    assert!(use_package_compiler(Target::MirMetal, fab, false));
    assert!(!use_package_compiler(Target::HirTypeScript, fab, false));
    // A plain lone file (here: no such file on disk, so no import to declare)
    // keeps the single-file `clif` and `c` routes; only an import-declaring
    // file is package-shaped for them.
    assert!(!use_package_compiler(Target::MirClif, fab, false));
    assert!(!use_package_compiler(Target::HirC, fab, false));
}

/// The `clif` package build emits a native object through the package-MIR
/// object emitter. A leafless package is inside the CLIF capability subset, so
/// the object must arrive with bytes and no diagnostics.
#[cfg(feature = "mir-clif")]
#[test]
fn clif_package_object_emits_for_a_leafless_package() {
    let dir = test_temp_dir("clif-package-object");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), "main {}\n").expect("entry");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "clif-package-object"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("manifest");
    let entry = dir.join("src/main.fab");

    assert!(use_package_compiler(Target::MirClif, dir.path(), false));
    let (config, _) = config_with_locale(Target::MirClif, &entry, None, None).expect("config");
    let result = compile_package_clif(&config, &entry, &crate::package::mir::faber_mir_seams());
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error()),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    let Some(radix::module::Output::ClifObject(object)) = result.output else {
        panic!("expected a clif object output");
    };
    assert!(!object.bytes.is_empty(), "expected emitted object bytes");
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_file_mode_links_import_declaring_fab_through_the_package_lane() {
    let dir = test_temp_dir("clif-file-mode-import");
    fs::write(
        dir.join("main.fab"),
        r#"import from "./auxilium" auxilium

main {
    print auxilium.saluta("Marcus")
}
"#,
    )
    .expect("entry");
    fs::write(
        dir.join("auxilium.fab"),
        "@ public\nfn saluta(string nomen) → string {\n    return \"Salve, §!\"(nomen)\n}\n\nmain {}\n",
    )
    .expect("sibling");
    fs::write(
        dir.join("latin.fab"),
        r#"+++
locale = "la"
+++
importa ex "./auxilium" auxilium
"#,
    )
    .expect("latin entry");
    fs::write(dir.join("plain.fab"), "main {\n    print 1 + 1\n}\n").expect("plain");

    let entry = dir.join("main.fab");
    let latin = dir.join("latin.fab");
    let plain = dir.join("plain.fab");
    fs::write(
        dir.join("kernel.fab"),
        "import from \"faber:*\" kernel\nmain {}\n",
    )
    .unwrap();
    fs::write(
        dir.join("norma.fab"),
        "import from \"norma:foo\" foo\nmain {}\n",
    )
    .unwrap();
    fs::write(
        dir.join("faber_std.fab"),
        "import from \"faber:foo\" foo\nmain {}\n",
    )
    .unwrap();
    let kernel = dir.join("kernel.fab");
    let norma = dir.join("norma.fab");
    let faber_std = dir.join("faber_std.fab");
    assert!(!manifestless_file_declares_non_kernel_import(&kernel));
    assert!(!manifestless_file_declares_non_kernel_import(&norma));
    assert!(!manifestless_file_declares_non_kernel_import(&faber_std));
    assert!(use_package_compiler(Target::MirClif, &entry, false));
    assert!(use_package_compiler(Target::MirClif, &latin, false));
    assert!(!use_package_compiler(Target::MirClif, &plain, false));
    // Both `norma:` and `faber:` stdlib imports are package-shaped for `clif` (the package
    // emitter links the library bodies); the residual `faber:*` glob alone is not.
    assert!(use_package_compiler(Target::MirClif, &norma, false));
    assert!(use_package_compiler(Target::MirClif, &faber_std, false));
    assert!(!use_package_compiler(Target::MirClif, &kernel, false));

    // The single-file route still declines the imported call by name: the
    // routing above is what links it.
    let single_file = radix::services::compile_cli_path(&entry, false, Target::MirClif);
    assert!(single_file.output.is_none());
    assert!(
        single_file.diagnostics.iter().any(|diagnostic| {
            diagnostic_has_id(diagnostic, DiagnosticId::CodegenSourceReemissionFailed)
                && diagnostic_has_arg(diagnostic, "category", "missing-abi-fact")
                && diagnostic_has_arg(diagnostic, "shape", "external definition call")
        }),
        "{:?}",
        single_file.diagnostics
    );

    let result = compile_clif_package_input(&entry);
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diagnostic| !diagnostic.is_error()),
        "unexpected diagnostics: {:?}",
        result.diagnostics
    );
    let Some(radix::module::Output::ClifObject(object)) = result.output else {
        panic!("expected a clif object output");
    };
    assert!(!object.bytes.is_empty(), "expected emitted object bytes");
}

#[test]
fn use_package_compiler_from_args_honors_force_package_for_probe_targets() {
    let input = vec!["main.fab".to_owned()];
    assert!(use_package_compiler_from_args(
        Target::HirTypeScript,
        &input,
        true
    ));
}

#[test]
fn g4_artifact_plan_is_deterministic_for_analyzed_package() {
    let dir = test_temp_dir("g4-plan");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "g4-plan"
version = "0.1.0"

[paths]
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("entry");
    let package = analyze_with_faber_seams(&Config::default(), &dir).expect("analyze");
    let a = radix::program::artifact_plan::plan_package(&package, Target::HirRust);
    let b = radix::program::artifact_plan::plan_package(&package, Target::HirRust);
    assert!(a.supported);
    assert_eq!(a.to_debug_json().unwrap(), b.to_debug_json().unwrap());
    assert!(a.nodes.iter().any(|n| n.id.starts_with("rust:entry:")));
}

#[test]
fn g4_package_target_rejects_unsupported_after_analysis() {
    let dir = test_temp_dir("g4-reject");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "g4-reject"
version = "0.1.0"

[paths]
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(dir.join("src/main.fab"), "main { }\n").expect("entry");
    let result = compile_with_faber_seams(&Config::default().with_target(Target::MirAmd), &dir);
    assert!(!result.success());
    assert!(result.diagnostics.iter().any(|d| {
        diagnostic_has_id(d, DiagnosticId::PackageTargetUnsupported)
            || (diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "package_target_assembly_pending"))
    }));
}
