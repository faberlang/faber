use super::*;

#[test]
fn use_package_compiler_keeps_rust_and_metal_fab_on_package_path() {
    let fab = Path::new("main.fab");
    assert!(use_package_compiler(Target::HirRust, fab, false));
    assert!(use_package_compiler(Target::MirScena, fab, false));
    assert!(use_package_compiler(Target::MirFmir, fab, false));
    assert!(use_package_compiler(Target::MirFmirBinary, fab, false));
    assert!(use_package_compiler(Target::HirFhir, fab, false));
    assert!(use_package_compiler(Target::MirMetal, fab, false));
    assert!(!use_package_compiler(Target::MirWgsl, fab, false));
    assert!(!use_package_compiler(Target::HirTypeScript, fab, false));
    // A plain lone file (here: no such file on disk, so no import to declare)
    // keeps the single-file `clif` and `c` routes; only an import-declaring
    // file is package-shaped for them.
    assert!(!use_package_compiler(Target::MirClif, fab, false));
    assert!(!use_package_compiler(Target::HirC, fab, false));
}

#[cfg(feature = "mir-metal")]
const EMIT_METAL_KERNEL_MODULE: &str = r#"+++
locale = "en"
+++

@ kernel
@ public
fn square<size M, size N>(tensor<f32, [M, N]> x) → tensor<f32, [M, N]> {
    return x ⊙ x
}
"#;

#[cfg(feature = "mir-metal")]
const EMIT_METAL_HOST_CONSUMER: &str = r#"+++
locale = "en"
+++

import from "./nn" nn

fn main() → void {
    let _ x ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
    let _ r ← nn.square(x)
    print "ok"
}
"#;

/// SGR-U2: `emit -t metal-text` on a `.fab` entry takes the merged-consumer
/// lane — the same source the build branch compiles — instead of
/// `radix-program::emit`, whose artifact plan has no `MirMetal` arm and reports
/// the input as `package_target_unsupported`. The imported kernel prints as KIR
/// Metal text, the form a Metal session compiles.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_entry_emits_imported_kernel_msl() {
    let dir = test_temp_dir("emit-metal-text");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/nn.fab"), EMIT_METAL_KERNEL_MODULE).expect("kernel module");
    fs::write(dir.join("src/main.fab"), EMIT_METAL_HOST_CONSUMER).expect("host consumer");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "emit-metal-text"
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

    assert!(use_package_compiler(Target::MirMetal, &entry, false));
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let code = compile_package_metal_text(&config, &entry).expect("metal-text emit");
    assert!(
        code.contains("kernel void"),
        "expected emitted MSL kernels, got:\n{code}"
    );
}

/// Write a one-file package whose `main.fab` is `source`; return its entry and
/// the temp dir that must outlive it.
#[cfg(feature = "mir-metal")]
fn metal_kernel_package(name: &str, source: &str) -> (PathBuf, impl Sized) {
    let dir = test_temp_dir(name);
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("src/main.fab"), source).expect("entry");
    fs::write(
        dir.join("faber.toml"),
        format!(
            r#"
[package]
name = "{name}"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#
        ),
    )
    .expect("manifest");
    (dir.join("src/main.fab"), dir)
}

/// `faber emit -t metal-text` on a package takes the package lane, which never
/// ran the per-target kernel requirement rows. A `u32` expression with a wide
/// intermediate reached the Metal emitter and was multiplied in a 32-bit
/// `uint` (a silent wrap); the row's refusal now stops it by name. (A narrow
/// intermediate that fits the signed 64-bit carrier is carried and emitted;
/// this `u32` product of up to 64 bits does not fit it.)
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_refuses_a_narrow_expression_with_a_wide_intermediate() {
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-wide-intermediate",
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_wide(tensor<u32, [8]> a, tensor<u32, [8]> b, mut tensor<u32, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x * b[[i]]) / 4294967296
    }
}
main {}
",
    );
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let diagnostics = compile_package_metal_text(&config, &entry)
        .expect_err("a narrow-typed wide intermediate must not emit");
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic_has_id(diagnostic, DiagnosticId::KernelTargetRequirementsNotMet)
        }),
        "{diagnostics:?}"
    );
}

/// The refusal is the row's, not a blanket 64-bit ban: an `i64` kernel whose
/// intermediate is its own 64-bit type is admitted and emitted in `long`.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_still_emits_a_native_64_bit_kernel() {
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-native-i64",
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_sum(tensor<i64, [8]> a, tensor<i64, [8]> b, mut tensor<i64, [8]> out) → void {
    for from a at [i] thread lane let x {
        out[[i]] ← (x ∧ 4294967295) + (b[[i]] ∧ 4294967295)
    }
}
main {}
",
    );
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let code = compile_package_metal_text(&config, &entry).expect("an i64 kernel emits");
    assert!(
        code.contains("device const long* b_b0 [[buffer(0)]]"),
        "the KIR Metal text carries the i64 buffer in `long`:\n{code}"
    );
}

/// The emit command carries no argument vector, so its lowering plans the CLI
/// surface check-only: a required `@ operand` receives its typed stand-in
/// instead of refusing `package_mir_cli_surface_unsupported` before any kernel
/// text prints. The kernels' Metal is the run's: the operand feeds host loop
/// counts, never the kernel bodies.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_package_cli_operand_entry_emits_kernel_msl() {
    let (entry, _dir) = metal_kernel_package(
        "emit-metal-cli-operand",
        "+++\nlocale = \"en\"\n+++\n@ kernel
@ public
fn k_scale(tensor<f32, [4]> a, mut tensor<f32, [4]> t) → void {
    for from a at [i] thread lane let x {
        t[[i]] ← x + x
    }
}

@ cli { name = \"emit-metal-cli-operand\" }
@ operand { type = int, binding = n }
main args args {
    let int n ← args.n
    mut tensor<f32, [4]> t ← tf32[4] {}
    let tensor<f32, [4]> a ← tf32[4] {}
    do device {
        for range 0 ‥ n let step {
            k_scale(a, mut t)
        }
    }
    catch err {
        print \"failed\"
    }
}
",
    );
    let (config, _) = config_with_locale(Target::MirMetal, &entry, None, None).expect("config");
    let code = compile_package_metal_text(&config, &entry).expect("metal-text emit");
    assert!(
        code.contains("kernel void"),
        "expected the CLI operand entry's MSL kernels, got:\n{code}"
    );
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
    let result = compile_package_clif(&config, &entry, &super::mir::faber_mir_seams());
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
        "import from \"faber:kernel\" kernel\nmain {}\n",
    )
    .unwrap();
    fs::write(
        dir.join("norma.fab"),
        "import from \"norma:foo\" foo\nmain {}\n",
    )
    .unwrap();
    let kernel = dir.join("kernel.fab");
    let norma = dir.join("norma.fab");
    assert!(!manifestless_file_declares_non_kernel_import(&kernel));
    assert!(!manifestless_file_declares_non_kernel_import(&norma));
    assert!(use_package_compiler(Target::MirClif, &entry, false));
    assert!(use_package_compiler(Target::MirClif, &latin, false));
    assert!(!use_package_compiler(Target::MirClif, &plain, false));
    // A `norma:` library import is package-shaped for `clif` (the package emitter links the
    // library bodies); a kernel import alone still is not.
    assert!(use_package_compiler(Target::MirClif, &norma, false));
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
        Target::MirWgsl,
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

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "native library link e2e builds generated Rust; run with ignored integration checks"]
fn g4_native_library_links_into_application_build() {
    let root = test_temp_dir("g4-lib-link");
    let lib = root.join("libmath");
    let app = root.join("app");
    fs::create_dir_all(lib.join("src")).expect("lib src");
    fs::create_dir_all(lib.join("bindings")).expect("bindings");
    fs::create_dir_all(lib.join("rust")).expect("rust");
    fs::create_dir_all(app.join("src")).expect("app src");

    fs::write(
        lib.join("faber.toml"),
        r#"[package]
name = "libmath"
version = "0.1.0"
edition = "balbus"

[library]
provider = "libmath"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[target.rust]
bindings = "bindings/rust.toml"
"#,
    )
    .expect("lib manifest");
    fs::write(
        lib.join("src/math.fab"),
        "@ public\nfn double(int n) → int\n",
    )
    .expect("lib source");
    fs::write(
        lib.join("rust/shim.rs"),
        "pub fn double(n: i64) -> i64 { n * 2 }\n",
    )
    .expect("shim");
    fs::write(
        lib.join("bindings/rust.toml"),
        r#"[functions."libmath:math.double"]
symbol = "crate::shim::double"

[shim]
path = "rust/shim.rs"
"#,
    )
    .expect("bindings");

    // Interface root for lock/resolver: same as package source.
    let interface_root = lib.join("src");
    fs::write(
        app.join("faber.toml"),
        r#"[package]
name = "g4-app"
version = "0.1.0"

[paths]
entry = "main.fab"

[dependencies]
libmath = "0.1.0"
"#,
    )
    .expect("app manifest");
    fs::write(
        app.join("faber.lock"),
        format!(
            r#"
[[package]]
name = "libmath"
version = "0.1.0"
source = "path"
package_root = "{package_root}"
kind = "lib"
target_language = "rust"
target_triple = "host"
target_manifest = ""
interface_root = "{interface_root}"
artifact = ""
crate = "libmath"
rustc = ""
"#,
            package_root = lib.display(),
            interface_root = interface_root.display(),
        ),
    )
    .expect("lock");
    fs::write(
        app.join("src/main.fab"),
        r#"
import from "libmath:math" math

main {
  let int n ← math.double(21)
  print n
}
"#,
    )
    .expect("app entry");

    let report = verify_library_binding_shapes(&lib, "rust").expect("library verifies");
    assert_eq!(report.bindings, 1);

    let result = compile_with_faber_seams(&Config::default(), &app);
    assert!(
        result.success(),
        "expected app compile success, got {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    // Calls route through the linked crate, not an inlined panic body.
    assert!(
        output.code.contains("libmath::math::double") || output.code.contains("libmath::double"),
        "expected external library call path, got:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("reached Rust codegen without a body"),
        "bodyless library must not be inlined as panic stubs"
    );

    let layout = discover_build_layout(&app).expect("layout");
    let linked = super::library_link::emit_linked_library_crates(&app, &layout, None)
        .expect("emit library crates");
    assert_eq!(linked.len(), 1);
    assert!(linked[0].crate_root.join("src/lib.rs").is_file());
    assert!(linked[0].crate_root.join("Cargo.toml").is_file());

    let mut plan = runtime_plan_with_faber_seams(&Config::default(), &app).expect("runtime plan");
    plan.library_path_deps = linked
        .into_iter()
        .map(|l| (l.crate_name, l.crate_root))
        .collect();
    let meta = read_manifest(&layout.manifest_path).ok();
    emit_generated_crate_with_runtime_plan(&layout, &output.code, meta.as_ref(), &plan)
        .expect("emit app crate");
    let binary = invoke_cargo_build(&layout, false).expect("cargo build app with library dep");
    assert!(binary.is_file(), "binary missing at {}", binary.display());

    let run = Command::new(&binary).output().expect("run linked binary");
    assert!(
        run.status.success(),
        "run failed: stdout={} stderr={}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8_lossy(&run.stdout);
    assert!(
        stdout.contains("42"),
        "expected doubled value 42, got {stdout:?}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
#[ignore = "toolchain test: spawns rustfmt; run with scripta/toolchain-tests"]
fn g4_relative_lock_paths_resolve_against_app_package_root() {
    // Lock package_root/interface_root may be relative to the app that owns
    // faber.lock — never to the process CWD.
    let root = test_temp_dir("g4-rel-lock");
    let lib = root.join("libmath");
    let app = root.join("app");
    fs::create_dir_all(lib.join("src")).expect("lib src");
    fs::create_dir_all(lib.join("bindings")).expect("bindings");
    fs::create_dir_all(lib.join("rust")).expect("rust");
    fs::create_dir_all(app.join("src")).expect("app src");

    fs::write(
        lib.join("faber.toml"),
        r#"[package]
name = "libmath"
version = "0.1.0"
edition = "balbus"

[library]
provider = "libmath"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]

[target.rust]
bindings = "bindings/rust.toml"
"#,
    )
    .expect("lib manifest");
    fs::write(
        lib.join("src/math.fab"),
        "@ public\nfn double(int n) → int\n",
    )
    .expect("lib source");
    fs::write(
        lib.join("rust/shim.rs"),
        "pub fn double(n: i64) -> i64 { n * 2 }\n",
    )
    .expect("shim");
    fs::write(
        lib.join("bindings/rust.toml"),
        r#"[functions."libmath:math.double"]
symbol = "crate::shim::double"

[shim]
path = "rust/shim.rs"
"#,
    )
    .expect("bindings");

    fs::write(
        app.join("faber.toml"),
        r#"[package]
name = "g4-rel-app"
version = "0.1.0"

[paths]
entry = "main.fab"

[dependencies]
libmath = "0.1.0"
"#,
    )
    .expect("app manifest");
    fs::write(
        app.join("faber.lock"),
        r#"
[[package]]
name = "libmath"
version = "0.1.0"
source = "path"
package_root = "../libmath"
kind = "lib"
target_language = "rust"
target_triple = "host"
target_manifest = ""
interface_root = "../libmath/src"
artifact = ""
crate = "libmath"
rustc = ""
"#,
    )
    .expect("lock");
    fs::write(
        app.join("src/main.fab"),
        r#"
import from "libmath:math" math

main {
  let int n ← math.double(21)
  print n
}
"#,
    )
    .expect("app entry");

    // Call while CWD is not the app root — relative lock paths must still resolve.
    let old = std::env::current_dir().expect("cwd");
    std::env::set_current_dir(&root).expect("chdir root");
    // D1 offline seam: the linked library's faber runtime row falls back to
    // the container-local checkout behind the path override.
    let override_root = root.join("container");
    fs::create_dir_all(override_root.join("runtime/rust")).expect("override runtime");
    super::runtime_sources::set_path_override_for_test(Some(override_root));
    let deps = radix::program::artifact_plan::native_library_deps(&app).expect("native deps");
    assert_eq!(
        deps.len(),
        1,
        "relative package_root should resolve vs app root"
    );
    assert!(
        Path::new(&deps[0].1.package_root).is_absolute(),
        "emit path should be absolute after resolve"
    );
    let layout = discover_build_layout(&app).expect("layout");
    let linked =
        super::library_link::emit_linked_library_crates(&app, &layout, None).expect("emit");
    assert_eq!(linked.len(), 1);
    std::env::set_current_dir(old).expect("restore cwd");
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
    // Wasm is now a supported package target (U6-D); wgsl stays a rejected
    // package target for the fail-closed seam.
    let result = compile_with_faber_seams(&Config::default().with_target(Target::MirWgsl), &dir);
    assert!(!result.success());
    assert!(result.diagnostics.iter().any(|d| {
        diagnostic_has_id(d, DiagnosticId::PackageTargetUnsupported)
            || (diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "package_target_assembly_pending"))
    }));
}

#[cfg(feature = "hir-rust")]
#[cfg(feature = "hir-go")]
#[ignore = "requires a go toolchain on PATH; manual native build proof"]
#[test]
fn g6_go3_single_entry_cli_package_compiles_and_go_builds() {
    let dir = test_temp_dir("g6-go3-true");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "g6-go3-true"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    // SupportedNarrow: fixed exit 0, rest textus only, no options.
    fs::write(
        dir.join("src/main.fab"),
        r#"
@ cli "true"
@ operand rest string ignored
main args args exit 0 {
}
"#,
    )
    .expect("entry");

    let result = compile_with_faber_seams(&Config::default().with_target(Target::HirGo), &dir);
    assert!(
        result.success(),
        "go package compile failed: {:?}",
        result.diagnostics
    );
    let Some(Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(
        output.code.contains("func main()") && output.code.contains("os.Exit(0)"),
        "expected Go CLI main with fixed exit:\n{}",
        output.code
    );
    assert!(
        !output.code.contains("\n    0\n"),
        "fixed CLI exit must not emit a bare numeric statement:\n{}",
        output.code
    );

    let layout = discover_build_layout(&dir).expect("layout");
    let go_layout = super::GoBuildLayout::from_package(&layout);
    super::emit_go_module(&go_layout, &output.code, &[]).expect("emit go");
    let binary = super::invoke_go_build_default(&go_layout).expect("go build");
    assert!(binary.exists(), "binary missing at {}", binary.display());

    let status = Command::new(&binary)
        .args(["ignored", "args"])
        .status()
        .expect("run binary");
    assert_eq!(status.code(), Some(0), "true-style binary should exit 0");
}

#[cfg(feature = "hir-rust")]
#[cfg(feature = "hir-go")]
#[ignore = "requires a go toolchain on PATH; manual native build proof"]
#[test]
fn g6_go4_multi_module_namespace_package_builds() {
    let dir = test_temp_dir("g6-go4-multi");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "g6-go4-multi"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/helper.fab"),
        "@ public\nfn identity(string s) → string {\n  return s\n}\n",
    )
    .expect("helper");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./helper" helper

@ cli "tool"
@ operand rest string ignored
main args args exit 0 {
  let string ? ← helper.identity("x")
}
"#,
    )
    .expect("entry");

    let result = compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &dir);
    let modules = result.go_modules;
    let result = result.compile_result;
    assert!(
        result.success(),
        "go multi-module compile failed: {:?}",
        result.diagnostics
    );
    let Some(Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    assert!(
        output.code.contains("var helper = struct") || output.code.contains("var helper ="),
        "expected namespace var for helper:\n{}",
        output.code
    );
    assert!(
        output.code.contains("Identity:") || output.code.contains("Identity "),
        "expected capitalized Identity field:\n{}",
        output.code
    );

    assert!(!modules.is_empty(), "expected non-entry module files");
    assert!(
        modules
            .iter()
            .any(|(_, body)| body.contains("func identity")),
        "expected identity func in module: {modules:?}"
    );

    let layout = discover_build_layout(&dir).expect("layout");
    let go_layout = super::GoBuildLayout::from_package(&layout);
    super::emit_go_module(&go_layout, &output.code, &modules).expect("emit go");
    let binary = super::invoke_go_build_default(&go_layout).expect("go build");
    let status = Command::new(&binary).status().expect("run");
    assert_eq!(status.code(), Some(0));
}

#[cfg(feature = "hir-go")]
#[test]
fn g6_go4_func_name_collision_fails_closed() {
    let dir = test_temp_dir("g6-go4-collision");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "g6-go4-collision"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    // Two non-entry modules export the same function name.
    fs::write(
        dir.join("src/a.fab"),
        "@ public\nfn identity(string s) → string {\n  return s\n}\n",
    )
    .expect("a");
    fs::write(
        dir.join("src/b.fab"),
        "@ public\nfn identity(string s) → string {\n  return s + \"!\"\n}\n",
    )
    .expect("b");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./a" a
import from "./b" b
@ cli "tool"
@ operand rest string ignored
main args args exit 0 {
  let string ? ← a.identity("x")
  let string __ ← b.identity("y")
}
"#,
    )
    .expect("entry");

    let result = compile_with_faber_seams(&Config::default().with_target(Target::HirGo), &dir);
    assert!(!result.success(), "expected compile failure on collision");
    assert!(
        result.diagnostics.iter().any(|d| {
            diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "package_go_func_name_collision")
        }),
        "expected package_go_func_name_collision: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-go")]
fn write_go_module_package(dir: &Path, pkg_name: &str, func_name: &str) {
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        format!(
            r#"
[package]
name = "{pkg_name}"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#
        ),
    )
    .expect("manifest");
    fs::write(
        dir.join("src/helper.fab"),
        format!("@ public\nfn {func_name}(string s) → string {{\n  return s\n}}\n"),
    )
    .expect("helper");
    fs::write(
        dir.join("src/main.fab"),
        format!(
            r#"
import from "./helper" helper

@ cli "tool"
@ operand rest string ignored
main args args exit 0 {{
  let string ? ← helper.{func_name}("x")
}}
"#
        ),
    )
    .expect("entry");
}

#[cfg(feature = "hir-go")]
#[test]
fn go_compile_failed_call_carries_no_modules_and_leaves_no_side_channel() {
    // Two non-entry modules exporting the same function name fail closed at
    // package assembly (see g6_go4_func_name_collision_fails_closed).
    let bad = test_temp_dir("go-fbr-collision");
    fs::create_dir_all(bad.join("src")).expect("src");
    fs::write(
        bad.join("faber.toml"),
        r#"
[package]
name = "go-fbr-collision"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        bad.join("src/a.fab"),
        "@ public\nfn identity(string s) → string {\n  return s\n}\n",
    )
    .expect("a");
    fs::write(
        bad.join("src/b.fab"),
        "@ public\nfn identity(string s) → string {\n  return s + \"!\"\n}\n",
    )
    .expect("b");
    fs::write(
        bad.join("src/main.fab"),
        r#"
import from "./a" a
import from "./b" b
@ cli "tool"
@ operand rest string ignored
main args args exit 0 {
  let string ? ← a.identity("x")
  let string __ ← b.identity("y")
}
"#,
    )
    .expect("entry");

    let failed = compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &bad);
    assert!(
        !failed.compile_result.success(),
        "expected Go compile failure on name collision"
    );
    assert!(
        failed.go_modules.is_empty(),
        "failed Go compile must carry no modules"
    );

    // A later successful compile must produce exactly its own module set.
    let good = test_temp_dir("go-fbr-good");
    write_go_module_package(&good, "go-fbr-good", "identity");
    let ok = compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &good);
    assert!(ok.compile_result.success(), "good package must compile");
    assert_eq!(ok.go_modules.len(), 1, "expected one sibling module");
    assert!(
        ok.go_modules[0].1.contains("func identity"),
        "expected identity func in module: {:?}",
        ok.go_modules
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn ts_package_emit_folds_sibling_module_into_one_stream() {
    // regio shape (corpus/product/regio): the entry imports `./planum` with no
    // binding, the sibling declares `module geometry`, and the fold must drop
    // the sibling import because the unit body now lives in the same stream.
    let dir = test_temp_dir("ts-fold");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "ts-fold"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/planum.fab"),
        "module geometry\n\n@ public\nfn area(int width, int height) → int {\n  return width * height\n}\n",
    )
    .expect("planum");
    fs::write(
        dir.join("src/main.fab"),
        "import from \"./planum\"\n\nmain {\n  print geometry.area(3, 4)\n}\n",
    )
    .expect("entry");

    let result =
        compile_with_faber_seams(&Config::default().with_target(Target::HirTypeScript), &dir);
    assert!(
        result.success(),
        "expected TS package fold to succeed: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|d| diagnostic_has_arg(
            d,
            "issue",
            "package_target_assembly_pending"
        )),
        "TS fold must not report a pending assembly: {:?}",
        result.diagnostics
    );
    let Some(Output::TypeScript(output)) = result.output else {
        panic!("expected TypeScript output");
    };
    assert!(
        output
            .code
            .lines()
            .any(|line| line.contains("function area")),
        "folded stream must declare area: {}",
        output.code
    );
    assert!(
        !output
            .code
            .lines()
            .any(|line| line.contains("from \"./planum\"")),
        "folded stream must not re-import the sibling: {}",
        output.code
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn ts_package_emit_reports_merge_collision() {
    // Two non-entry units export the same top-level function name; folding them
    // into one stream must fail closed with the named merge diagnostic.
    let dir = test_temp_dir("ts-merge-collision");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "ts-merge-collision"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/a.fab"),
        "@ public\nfn identity(string s) → string {\n  return s\n}\n",
    )
    .expect("a");
    fs::write(
        dir.join("src/b.fab"),
        "@ public\nfn identity(string s) → string {\n  return s + \"!\"\n}\n",
    )
    .expect("b");
    fs::write(
        dir.join("src/main.fab"),
        r#"
import from "./a" a
import from "./b" b
@ cli "tool"
@ operand rest string ignored
main args args exit 0 {
  let string ? ← a.identity("x")
  let string __ ← b.identity("y")
}
"#,
    )
    .expect("entry");

    let result =
        compile_with_faber_seams(&Config::default().with_target(Target::HirTypeScript), &dir);
    assert!(!result.success(), "expected TS merge collision failure");
    assert!(
        result.diagnostics.iter().any(|d| {
            diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "package_ts_merge_collision")
        }),
        "expected package_ts_merge_collision diagnostic: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-go")]
#[test]
fn go_compile_repeated_and_nested_calls_do_not_exchange_modules() {
    let a = test_temp_dir("go-fbr-a");
    write_go_module_package(&a, "go-fbr-a", "alpha");
    let b = test_temp_dir("go-fbr-b");
    write_go_module_package(&b, "go-fbr-b", "beta");

    let first = compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &a);
    assert!(first.compile_result.success(), "package a must compile");
    assert_eq!(first.go_modules.len(), 1, "package a has one sibling");
    assert!(
        first.go_modules[0].1.contains("func alpha"),
        "package a module must carry alpha: {:?}",
        first.go_modules
    );

    // Repeated call for a different package must not clobber the first
    // result's modules.
    let second = compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &b);
    assert!(second.compile_result.success(), "package b must compile");
    assert_eq!(second.go_modules.len(), 1, "package b has one sibling");
    assert!(
        second.go_modules[0].1.contains("func beta"),
        "package b module must carry beta: {:?}",
        second.go_modules
    );
    assert!(
        first.go_modules[0].1.contains("func alpha")
            && !first.go_modules[0].1.contains("func beta"),
        "first result must keep its own modules: {:?}",
        first.go_modules
    );

    // Nested: a compile that runs while earlier results are still held keeps
    // its own modules and leaves the earlier results untouched.
    let third = compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &a);
    assert!(
        third.compile_result.success(),
        "repeat of package a compiles"
    );
    assert_eq!(third.go_modules.len(), 1);
    assert!(
        third.go_modules[0].1.contains("func alpha")
            && !third.go_modules[0].1.contains("func beta"),
        "nested result must carry only its own modules: {:?}",
        third.go_modules
    );
    assert!(
        second.go_modules[0].1.contains("func beta"),
        "held result must be untouched by the nested compile: {:?}",
        second.go_modules
    );
}

#[cfg(feature = "hir-go")]
#[test]
fn go_compile_modules_stay_scoped_across_non_go_compiles() {
    let go_dir = test_temp_dir("go-fbr-scope");
    write_go_module_package(&go_dir, "go-fbr-scope", "alpha");
    let go_result =
        compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &go_dir);
    assert!(go_result.compile_result.success());
    assert!(
        !go_result.go_modules.is_empty(),
        "go result must carry its sibling modules"
    );

    // A Rust package compile in between must not disturb the held Go result
    // and must not gain any Go modules itself.
    let rust_dir = test_temp_dir("go-fbr-rust");
    fs::create_dir_all(rust_dir.join("src")).expect("src");
    fs::write(
        rust_dir.join("faber.toml"),
        r#"
[package]
name = "go-fbr-rust"
version = "0.1.0"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("manifest");
    fs::write(rust_dir.join("src/main.fab"), "main { }\n").expect("entry");
    let rust_result = compile_with_faber_seams(&Config::default(), &rust_dir);
    assert!(rust_result.success(), "rust package must compile");
    assert!(
        matches!(rust_result.output, Some(Output::Rust(_))),
        "expected Rust output for the non-Go compile"
    );

    assert!(
        go_result
            .go_modules
            .iter()
            .any(|(_, body)| body.contains("func alpha")),
        "go result must keep its own modules after a non-Go compile"
    );
}

#[cfg(feature = "hir-go")]
#[test]
fn go_compile_concurrent_calls_do_not_exchange_modules() {
    let a = test_temp_dir("go-fbr-conc-a");
    write_go_module_package(&a, "go-fbr-conc-a", "alpha");
    let b = test_temp_dir("go-fbr-conc-b");
    write_go_module_package(&b, "go-fbr-conc-b", "beta");

    let a_path = a.to_path_buf();
    let b_path = b.to_path_buf();
    let handle_a = thread::spawn(move || {
        compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &a_path)
    });
    let handle_b = thread::spawn(move || {
        compile_go_with_faber_seams(&Config::default().with_target(Target::HirGo), &b_path)
    });
    let result_a = handle_a.join().expect("thread a");
    let result_b = handle_b.join().expect("thread b");

    assert!(
        result_a.compile_result.success(),
        "concurrent a must compile"
    );
    assert!(
        result_b.compile_result.success(),
        "concurrent b must compile"
    );
    assert!(
        result_a
            .go_modules
            .iter()
            .all(|(_, body)| body.contains("func alpha")),
        "concurrent a must carry only its own modules: {:?}",
        result_a.go_modules
    );
    assert!(
        result_b
            .go_modules
            .iter()
            .all(|(_, body)| body.contains("func beta")),
        "concurrent b must carry only its own modules: {:?}",
        result_b.go_modules
    );
    assert!(
        !result_a
            .go_modules
            .iter()
            .any(|(_, body)| body.contains("func beta"))
            && !result_b
                .go_modules
                .iter()
                .any(|(_, body)| body.contains("func alpha")),
        "concurrent compiles must not exchange module output"
    );
}
