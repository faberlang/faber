#[cfg(feature = "hir-rust")]
use super::build_layout::is_manifestless_single_file;
#[cfg(feature = "hir-rust")]
use super::discover_build_layout;
#[cfg(feature = "hir-rust")]
use crate::package::cargo::{RustRuntimePlan, emit_generated_crate_with_runtime_plan};
use crate::package::test_support::test_temp_dir;
use radix::module::codegen::Target;
#[cfg(feature = "hir-rust")]
use std::collections::BTreeSet;
use std::fs;

#[cfg(feature = "hir-rust")]
fn dir_entries(dir: &std::path::Path) -> BTreeSet<String> {
    fs::read_dir(dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn single_file_build_layout_lives_under_out_dir_not_beside_source() {
    let source_dir = test_temp_dir("single-src");
    let out_dir = test_temp_dir("single-out");
    let source = source_dir.join("only.fab");
    fs::write(&source, "main { }\n").expect("write source");

    assert!(is_manifestless_single_file(&source));
    let layout = discover_build_layout(&source, &out_dir).expect("layout");
    let out_root = out_dir.path().to_path_buf();
    assert!(layout.generated_crate_root.starts_with(&out_root));
    assert!(layout.cargo_target_dir.starts_with(&out_root));
    assert!(layout.debug_binary.starts_with(&out_root));

    emit_generated_crate_with_runtime_plan(
        &layout,
        "fn main() {}\n",
        None,
        &RustRuntimePlan::default_generated_crate_plan(),
    )
    .expect("emit generated crate");

    assert!(layout.generated_cargo_manifest.is_file());
    assert_eq!(
        dir_entries(&source_dir),
        BTreeSet::from(["only.fab".to_owned()]),
        "a single-file build must leave the source directory unchanged"
    );
}

#[cfg(feature = "hir-rust")]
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

#[cfg(feature = "hir-rust")]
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

#[cfg(feature = "hir-rust")]
#[test]
fn rust_emit_routes_single_file_imports_through_package_discovery() {
    let dir = test_temp_dir("emit-rust-import-routing");
    let sibling = dir.path().join("sibling.fab");
    let sibling_consumer = dir.path().join("sibling-consumer.fab");
    let norma_consumer = dir.path().join("norma-consumer.fab");
    fs::write(&sibling, "@ public\nconst int BASE = 5\n").expect("write sibling module");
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

#[cfg(feature = "hir-rust")]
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
    }
}

#[cfg(feature = "hir-rust")]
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
fn rust_is_an_emitted_host_target_for_thread_selection() {
    // `faber build -t rust --threads 1` bakes a fixed lane width into the
    // generated host, so Rust must be selected by the emitted-host gate.
    assert!(super::emitted_host_target(Target::HirRust));
    assert!(super::emitted_host_target(Target::HirGo));
    assert!(!super::emitted_host_target(Target::HirFaber));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_host_worker_package_emit_input_preserves_fixed_and_default_policy() {
    use radix::module::driver::{DiagnosticPolicy, HostWorkerCount};

    let dir = test_temp_dir("rust-worker-package-emit");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"lanes\"\nversion = \"0.1.0\"\n[library]\nprovider = \"lanes\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n",
    ).expect("manifest");
    fs::write(
        dir.join("src/lib.fab"),
        r#"+++
locale = "la"
+++
@ nucleum
@ publica
functio lane_host(varia tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        out[i] ← value
    }
}
"#,
    )
    .expect("source");
    let input = vec![dir.path().display().to_string()];
    for (workers, expected, forbidden) in [
        (
            Some(HostWorkerCount::Fixed(
                std::num::NonZeroU32::new(1).unwrap(),
            )),
            "= 1usize; let ",
            "available_parallelism()",
        ),
        (None, "available_parallelism()", "= 1usize; let "),
    ] {
        let (result, _) = super::compile_package_input(
            &input,
            false,
            Target::HirRust,
            None,
            None,
            workers,
            &DiagnosticPolicy::default(),
            super::KernelPolicy::default(),
        );
        let Some(radix::Output::Rust(output)) = result.output else {
            panic!("expected Rust output: {:?}", result.diagnostics);
        };
        assert!(
            output.code.contains(expected),
            "missing policy: {}",
            output.code
        );
        assert!(
            !output.code.contains(forbidden),
            "unexpected policy: {}",
            output.code
        );
    }
}

#[test]
fn an_import_declaring_entry_file_is_package_shaped_for_a_ts_build() {
    let dir = test_temp_dir("ts-build-routing");
    let lib = dir.path().join("lib.fab");
    let entry = dir.path().join("main.fab");
    let plain = dir.path().join("plain.fab");
    fs::write(
        &lib,
        "@ public\nfn greet() → string {\n    return \"hi\"\n}\n",
    )
    .expect("write lib");
    fs::write(
        &entry,
        "import from \"./lib\" let mylib\nmain {\n    print mylib.greet()\n}\n",
    )
    .expect("write entry");
    fs::write(&plain, "main {\n    print 1\n}\n").expect("write plain");

    assert!(super::use_package_compiler_for_build(
        Target::HirTypeScript,
        &entry,
        false,
    ));
    assert!(!super::use_package_compiler_for_build(
        Target::HirTypeScript,
        &plain,
        false,
    ));
    assert!(!super::use_package_compiler_for_build(
        Target::HirGo,
        &plain,
        false,
    ));
    assert!(!super::use_package_compiler(
        Target::HirTypeScript,
        &entry,
        false,
    ));
}

#[test]
fn a_norma_importing_file_is_package_shaped_for_a_ts_and_go_build() {
    // The ts package builder emits the provider module the consumer's
    // `./norma-fs.js` specifier names; the single-file emit route leaves it
    // unresolved and tsc reports TS2307. The go package builder carries the
    // provider's Go file and the namespace binding the consumer spells
    // (`math_`); a single-file emit declares neither.
    let dir = test_temp_dir("ts-build-routing-norma");
    let importa = dir.path().join("importa.fab");
    fs::write(
        &importa,
        "import from \"norma:fs\" let charta\n\nmain {\n    print charta.temp_dir()\n}\n",
    )
    .expect("write norma import");

    assert!(super::use_package_compiler_for_build(
        Target::HirTypeScript,
        &importa,
        false,
    ));
    assert!(super::use_package_compiler_for_build(
        Target::HirGo,
        &importa,
        false,
    ));
    // Emit keeps the single-file lane, and the widening is build-only.
    assert!(!super::use_package_compiler(
        Target::HirTypeScript,
        &importa,
        false,
    ));
    assert!(!super::use_package_compiler(Target::HirGo, &importa, false,));
    assert!(!super::use_package_compiler_for_build(
        Target::HirC,
        &importa,
        false,
    ));
}

#[test]
fn the_norma_json_corpus_case_uses_a_go_package_build() {
    let case = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/type/json/json.fab");
    assert!(case.is_file(), "missing corpus case {}", case.display());
    assert!(super::use_package_compiler_for_build(
        Target::HirGo,
        &case,
        false,
    ));
    // A prelude-only file without imports keeps the single-file lane.
    assert!(!super::use_package_compiler_for_build(
        Target::HirGo,
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference/operator-group/math-word/math-word.fab"),
        false,
    ));
}

#[test]
fn go_import_reference_cases_use_package_builds() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/importa");
    for name in [
        "alias.fab",
        "importa.fab",
        "imported-constant-projection.fab",
        "imported-failable-record-call.fab",
        "imported-record-return.fab",
        "wildcard.fab",
    ] {
        let path = root.join(name);
        assert!(path.is_file(), "missing {}", path.display());
        assert!(
            super::use_package_compiler_for_build(Target::HirGo, &path, false),
            "{name}"
        );
        assert!(
            !super::use_package_compiler(Target::HirGo, &path, false),
            "{name}"
        );
    }
}

#[test]
fn a_local_package_alias_entry_is_package_shaped_for_a_ts_build() {
    // The la frontmatter selects the la reader pack, so the routing probe must
    // match `importa ex "./lib"` there too: this is the corpus case whose
    // emitted sibling module the ts build has to carry.
    let case = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/importa/braced-wildcard-la.fab");
    assert!(case.is_file(), "missing corpus case {}", case.display());

    assert!(super::use_package_compiler_for_build(
        Target::HirTypeScript,
        &case,
        false,
    ));
    assert!(super::use_package_compiler_for_build(
        Target::HirC,
        &case,
        false,
    ));
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_host_worker_build_dispatch_uses_manifest_and_flag_policy() {
    let dir = test_temp_dir("rust-worker-build-dispatch");
    fs::create_dir_all(dir.join("src")).expect("source directory");
    fs::write(
        dir.join("src/lib.fab"),
        r#"+++
locale = "la"
+++
@ nucleum
@ publica
functio lane_host(varia tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        out[i] ← value
    }
}
"#,
    )
    .expect("source");
    let manifest = "[package]\nname = \"lanes\"\nversion = \"0.1.0\"\n[library]\nprovider = \"lanes\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n";
    for (manifest_threads, flag, expected, forbidden) in [
        (None, Some(1), "= 1usize", "available_parallelism()"),
        (Some(3), None, "= 3usize", "available_parallelism()"),
        (Some(3), Some(1), "= 1usize", "available_parallelism()"),
        (None, None, "available_parallelism()", "= 1usize"),
    ] {
        let device =
            manifest_threads.map_or(String::new(), |n| format!("[device]\nthreads = {n}\n"));
        fs::write(dir.join("faber.toml"), format!("{manifest}{device}")).expect("manifest");
        let layout = super::discover_build_layout(dir.path(), dir.path()).expect("layout");
        let mut command = build_command_for(dir.path(), Some(Target::HirRust));
        command.threads = flag;
        super::cmd_build(command, false, false, false, false, false);
        let code = fs::read_to_string(layout.generated_crate_root.join("src/lib.rs"))
            .expect("generated library");
        assert!(code.contains("lane_host"), "missing kernel: {code}");
        assert!(code.contains(expected), "missing {expected}: {code}");
        assert!(!code.contains(forbidden), "unexpected {forbidden}: {code}");
    }
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_host_worker_build_dispatch_no_package_ignores_manifest_threads() {
    const CHILD: &str = "FABER_WORKER_NO_PACKAGE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let cwd = test_temp_dir("rust-worker-isolated-cwd");
        let module = module_path!().split_once("::").unwrap().1;
        let test = format!(
            "{module}::rust_host_worker_build_dispatch_no_package_ignores_manifest_threads"
        );
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .current_dir(cwd.path())
            .env(CHILD, "1")
            .args(["--exact", &test, "--nocapture"])
            .output()
            .expect("run isolated test");
        assert!(
            output.status.success(),
            "child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "child did not run test"
        );
        return;
    }
    let dir = test_temp_dir("rust-worker-build-no-package");
    let stem = dir.path().file_name().unwrap().to_str().unwrap();
    let source = dir.join(format!("{stem}.fab"));
    let layout = radix::program::discovery::BuildLayout::from_package_root(
        &std::env::current_dir().expect("current directory"),
        stem,
    );
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"lanes\"\nversion = \"0.1.0\"\n[device]\nthreads = 3\n",
    )
    .expect("manifest");
    fs::write(
        &source,
        r#"+++
locale = "la"
+++
@ nucleum
@ publica
functio lane_host(varia tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        out[i] ← value
    }
}
"#,
    )
    .expect("source");
    for (flag, expected, forbidden) in [
        (Some(1), "= 1usize", "available_parallelism()"),
        (None, "available_parallelism()", "= 3usize"),
    ] {
        let mut command = build_command_for(&source, Some(Target::HirRust));
        command.out_dir = dir.path().to_path_buf();
        command.threads = flag;
        super::cmd_build(command, false, false, false, false, true);
        let code = fs::read_to_string(layout.generated_crate_root.join("src/lib.rs"))
            .expect("generated Rust");
        assert!(code.contains("lane_host"), "missing kernel: {code}");
        assert!(code.contains(expected), "missing {expected}: {code}");
        assert!(!code.contains(forbidden), "unexpected {forbidden}: {code}");
    }
    fs::remove_dir_all(&layout.generated_crate_root).expect("remove generated crate");
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_host_worker_build_dispatch_linked_library_matches_entry_policy() {
    let root = test_temp_dir("rust-worker-linked-build");
    let lib = root.join("libmath");
    let app = root.join("app");
    for path in ["src", "bindings", "rust"] {
        fs::create_dir_all(lib.join(path)).expect("library directory");
    }
    fs::create_dir_all(app.join("src")).expect("application directory");
    fs::write(
        lib.join("faber.toml"),
        "[package]\nname = \"libmath\"\nversion = \"0.1.0\"\n[library]\nprovider = \"libmath\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[target.rust]\nbindings = \"bindings/rust.toml\"\n",
    ).expect("library manifest");
    fs::write(
        lib.join("src/math.fab"),
        "@ public\nfn double(int n) → int\n",
    )
    .expect("binding declaration");
    let kernel = r#"+++
locale = "la"
+++
@ nucleum
@ publica
functio lane_host(varia tensor<f32, [4]> out, de tensor<f32, [4]> src) → vacuum {
    itera ex src apud [i] filum lane sit value {
        out[i] ← value
    }
}
"#;
    fs::write(
        lib.join("src/lanes.fab"),
        kernel.replace("lane_host", "provider_lane"),
    )
    .expect("provider kernel");
    fs::write(
        lib.join("rust/shim.rs"),
        "pub fn double(n: i64) -> i64 { n * 2 }\n",
    )
    .expect("shim");
    fs::write(lib.join("bindings/rust.toml"), "[functions.\"libmath:math.double\"]\nsymbol = \"crate::shim::double\"\n[shim]\npath = \"rust/shim.rs\"\n").expect("bindings");
    fs::write(app.join("src/lib.fab"), kernel).expect("entry kernel");
    fs::write(app.join("faber.lock"), format!(
        "[[package]]\nname = \"libmath\"\nversion = \"0.1.0\"\nsource = \"path\"\npackage_root = \"{}\"\nkind = \"lib\"\ntarget_language = \"rust\"\ntarget_triple = \"host\"\ntarget_manifest = \"\"\ninterface_root = \"{}\"\nartifact = \"\"\ncrate = \"libmath\"\nrustc = \"\"\n",
        lib.display(), lib.join("src").display(),
    )).expect("lockfile");
    let manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\n[library]\nprovider = \"app\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n[dependencies]\nlibmath = \"0.1.0\"\n";
    for (device, flag, expected, forbidden) in [
        (
            "[device]\nthreads = 3\n",
            Some(1),
            "= 1usize",
            "available_parallelism()",
        ),
        ("", None, "available_parallelism()", "= 1usize"),
    ] {
        fs::write(app.join("faber.toml"), format!("{manifest}{device}")).expect("manifest");
        let layout = super::discover_build_layout(&app, &app).expect("layout");
        let mut command = build_command_for(&app, Some(Target::HirRust));
        command.threads = flag;
        super::cmd_build(command, false, false, false, false, false);
        let cargo_manifest = fs::read_to_string(&layout.generated_cargo_manifest)
            .expect("generated application manifest");
        assert!(
            cargo_manifest.contains("libmath"),
            "missing linked dependency: {cargo_manifest}"
        );
        for (path, lane) in [
            (layout.generated_crate_root.join("src/lib.rs"), "lane_host"),
            (
                layout.generated_crate_root.join("deps/libmath/src/lib.rs"),
                "provider_lane",
            ),
        ] {
            let code = fs::read_to_string(&path).expect("generated Rust");
            assert!(
                code.contains(lane),
                "missing {lane} in {}: {code}",
                path.display()
            );
            assert!(
                code.contains(expected),
                "missing {expected} in {}: {code}",
                path.display()
            );
            assert!(
                !code.contains(forbidden),
                "unexpected {forbidden} in {}: {code}",
                path.display()
            );
        }
    }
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
        },
        false,
        false,
        false,
        false,
        false,
    );
}

#[test]
fn package_build_route_selects_each_package_backend_and_defers_every_other_target() {
    use super::PackageBuildRoute;
    use super::package_build_route;

    let table = [
        (Target::MirScena, Some(PackageBuildRoute::Scena)),
        (Target::HirFhir, Some(PackageBuildRoute::Fhir)),
        (Target::MirWasm, Some(PackageBuildRoute::Wasm)),
        (Target::MirMetal, Some(PackageBuildRoute::Metal)),
        (Target::HirTypeScript, Some(PackageBuildRoute::TypeScript)),
        (Target::HirGo, Some(PackageBuildRoute::Go)),
        (Target::HirC, Some(PackageBuildRoute::C)),
        (Target::HirPython, Some(PackageBuildRoute::Python)),
        (Target::MirStepper, None),
        (Target::HirRust, None),
        (Target::HirSwift, None),
        (Target::HirFaber, None),
        (Target::MirClif, None),
        (Target::MirAmd, None),
        (Target::MirSexp, None),
    ];
    assert_eq!(table.len(), 15, "every target identity has a route row");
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
        (
            Target::MirClif,
            OutputBuildRoute::Clif,
            OutputBuildRoute::Clif,
        ),
        (
            Target::HirRust,
            OutputBuildRoute::PackageRust,
            OutputBuildRoute::SingleFileRust,
        ),
        (
            Target::MirScena,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::MirStepper,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirTypeScript,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirGo,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirSwift,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirPython,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirC,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirFaber,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::HirFhir,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::MirWasm,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::MirAmd,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::MirMetal,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
        (
            Target::MirSexp,
            OutputBuildRoute::EmittedFile,
            OutputBuildRoute::EmittedFile,
        ),
    ];
    assert_eq!(table.len(), 15, "every target identity has a route row");
    for (target, package, single_file) in table {
        assert_eq!(
            output_build_route(true, target),
            package,
            "package output route for {target}"
        );
        assert_eq!(
            output_build_route(false, target),
            single_file,
            "single-file output route for {target}"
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

fn nil() → void {
    pass
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ grads ← f_bwd(x, nil(), 1.0)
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
