//! Product C package build tests: the two-file package builds a native
//! binary with the host C compiler, and the binary's output matches the
//! package-MIR runner — the C target's own parity law. Constructs C cannot
//! express across units stay named refusals.

use super::super::build_recipe;
use super::super::c_build::{CBuildFailure, build_c_program};
use super::super::test_support::test_temp_dir;
use super::super::{discover_build_layout, mir::faber_mir_seams};
use radix::module::codegen::Target;
use radix::module::driver::Config;
use radix::module::mir::BufferHost;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The need's two-file package: `src/util.fab` exports `double`, `src/main.fab`
/// imports it as `u` and calls it from the entry.
const C_UTIL: &str = "@ public\nfn double(int n) → int {\n    return n * 2\n}\n";
const C_MAIN: &str = "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n";

/// A sibling whose export is a constant, not a plain function: calling the
/// member is a read C cannot express across units.
const CONST_UTIL: &str = "@ public\nconst int VALUE = 7\n";
const CONST_MAIN: &str = "import from \"./util\" util as u\n\nmain {\n    print u.VALUE()\n}\n";

fn write_package(dir: &Path, util: &str, main: &str) -> PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "c-two-file"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
"#,
    )
    .expect("write manifest");
    fs::write(src.join("util.fab"), util).expect("write util.fab");
    fs::write(src.join("main.fab"), main).expect("write main.fab");
    src.join("main.fab")
}

/// The first C compiler on PATH, mirroring the build's probe order.
fn host_c_compiler() -> Option<PathBuf> {
    let path = std::env::var_os("PATH");
    ["cc", "gcc", "clang"]
        .iter()
        .find_map(|tool| build_recipe::find_tool(tool, path.as_deref()))
}

/// The package-MIR runner's stdout for the entry, the parity oracle.
fn runner_stdout(entry: &Path) -> Vec<String> {
    let config = Config::default();
    let mut host = BufferHost::default();
    radix::program::mir::run_package_mir(&config, entry, &faber_mir_seams(), &mut host)
        .expect("package MIR run");
    host.stdout_lines
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn two_file_package_binary_output_matches_the_runner() {
    if host_c_compiler().is_none() {
        return; // no host C compiler: the build refuses by name instead
    }
    let dir = test_temp_dir("c-two-file-parity");
    let entry = write_package(&dir, C_UTIL, C_MAIN);

    let layout = discover_build_layout(&entry).expect("layout");
    let config = Config::default().with_target(Target::HirC);
    let program = build_c_program(&config, &entry, &layout, false, None, Default::default())
        .expect("C package build");

    // One translation unit per module: the entry carries `main`, the sibling
    // defines the export with external linkage.
    let c_root = program.binary.parent().and_then(Path::parent);
    let units: Vec<String> = c_root
        .map(|c_root| {
            fs::read_dir(c_root)
                .expect("read C root")
                .filter_map(|entry| entry.ok())
                .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "c"))
                .filter_map(|entry| entry.file_name().into_string().ok())
                .collect()
        })
        .unwrap_or_default();
    assert!(units.contains(&"main.c".to_owned()), "{units:?}");
    assert!(units.contains(&"util.c".to_owned()), "{units:?}");

    let output = Command::new(&program.binary)
        .output()
        .expect("run built binary");
    assert!(
        output.status.success(),
        "built binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let binary_lines: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    assert_eq!(
        binary_lines,
        runner_stdout(&entry),
        "the C binary's output must match the runner"
    );
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn same_width_list_conversion_evaluates_a_call_source_once() {
    if host_c_compiler().is_none() {
        return;
    }
    let dir = test_temp_dir("c-list-conversion-once");
    let source = "class Alpha {\n    const list<int> FIRST = Alpha.SECOND\n    const list<int> SECOND = Beta.VALUE\n}\nclass Beta {\n    const list<int> VALUE = [7]\n}\nfn source() → list<b8> {\n    print \"source\"\n    return [1, 2]\n}\nmain {\n    print Alpha.FIRST\n    let list<u8> result ← source() ↦ list<u8>\n    print result\n}\n";
    let entry = write_package(&dir, "", source);
    let layout = discover_build_layout(&entry).expect("layout");
    let config = Config::default().with_target(Target::HirC);
    let program = build_c_program(&config, &entry, &layout, false, None, Default::default())
        .expect("C package build");
    let output = Command::new(&program.binary)
        .output()
        .expect("run C binary");
    assert!(
        output.status.success(),
        "C binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "[7]\nsource\n[1, 2]\n"
    );
}

#[test]
fn an_import_declaring_entry_file_is_package_shaped_for_a_c_build() {
    let dir = test_temp_dir("c-routing");
    let entry = write_package(&dir, C_UTIL, C_MAIN);
    // The need's invocation shape: `faber build --target c src/main.fab`.
    // The build-only predicate sends the importing file to the C package
    // builder, which links the sibling's translation unit.
    assert!(super::super::cmd::use_package_compiler_for_build(
        Target::HirC,
        &entry,
        false
    ));
    // A plain lone file keeps the single-file C route.
    let plain = dir.join("src").join("plain.fab");
    fs::write(&plain, "main {\n    print 1\n}\n").expect("write plain");
    assert!(!super::super::cmd::use_package_compiler_for_build(
        Target::HirC,
        &plain,
        false
    ));
    // Emit and check share the narrower predicate: the same importing file
    // keeps the single-file emit route and its named import refusal there.
    assert!(!super::super::cmd::use_package_compiler(
        Target::HirC,
        &entry,
        false
    ));
}

#[test]
fn a_const_data_member_import_stays_a_named_refusal() {
    let dir = test_temp_dir("c-const-member-refusal");
    let entry = write_package(&dir, CONST_UTIL, CONST_MAIN);
    let layout = discover_build_layout(&entry).expect("layout");
    let config = Config::default().with_target(Target::HirC);
    let failure = build_c_program(&config, &entry, &layout, false, None, Default::default())
        .expect_err("a const member import must refuse");
    let CBuildFailure::Compilation(diagnostics) = failure else {
        panic!("a const member import refuses at compilation, not at a tool step");
    };
    let diagnostic = diagnostics
        .iter()
        .find(|diagnostic| diagnostic.is_error())
        .expect("an error diagnostic");
    assert!(
        diagnostic.code.as_deref() == Some("CODEGEN001"),
        "{diagnostic:#?}"
    );
    assert!(
        diagnostic
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "c_target_unsupported_not_yet"),
        "the refusal is named: {diagnostic:#?}"
    );
    assert!(
        diagnostic.args.iter().any(|arg| arg.name == "construct"
            && arg.value == "member of an imported module that is not a plain function"),
        "the refusal names the construct: {diagnostic:#?}"
    );
}

/// A1: the importer also defines a private `double` whose body differs from
/// the export's. The built binary must match the package-MIR runner — the
/// import call runs the imported body, the private call the local one.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn a_private_function_sharing_an_imported_name_runs_the_imported_body() {
    if host_c_compiler().is_none() {
        return; // no host C compiler: the build refuses by name instead
    }
    let dir = test_temp_dir("c-a1-private-replaces-import");
    let entry = write_package(
        &dir,
        "@ public\nfn double(int n) → int {\n    return n * 2\n}\n",
        "import from \"./util\" util as u\n\nfn double(int n) → int {\n    return n * 3\n}\n\nmain {\n    print u.double(21)\n    print double(5)\n}\n",
    );

    let layout = discover_build_layout(&entry).expect("layout");
    let config = Config::default().with_target(Target::HirC);
    let program = build_c_program(&config, &entry, &layout, false, None, Default::default())
        .expect("C package build");
    let output = Command::new(&program.binary)
        .output()
        .expect("run built binary");
    assert!(
        output.status.success(),
        "built binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let binary_lines: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_owned)
        .collect();
    let oracle = vec!["42".to_owned(), "15".to_owned()];
    assert_eq!(
        binary_lines, oracle,
        "the imported body runs, not the private one"
    );
    assert_eq!(
        binary_lines,
        runner_stdout(&entry),
        "parity with the runner"
    );
}

/// A5: the C package build answers the warn policy — a warning the policy
/// denies refuses the build before any unit is compiled.
#[test]
fn a_denied_warning_refuses_the_c_package_build() {
    if host_c_compiler().is_none() {
        return; // no host C compiler: the build refuses by name instead
    }
    let dir = test_temp_dir("c-a5-deny-warnings");
    let entry = write_package(
        &dir,
        "@ public\nfn double(int n) → int {\n    return n * 2\n}\n\nfn unused_helper(int n) → int {\n    return n + 1\n}\n",
        "import from \"./util\" util as u\n\nmain {\n    print u.double(21)\n}\n",
    );
    let layout = discover_build_layout(&entry).expect("layout");
    let config = Config::default()
        .with_target(Target::HirC)
        .with_warn_policy(radix::module::driver::WarnPolicy {
            deny_all_warnings: true,
            deny_codes: Vec::new(),
        });
    let failure = build_c_program(&config, &entry, &layout, false, None, Default::default())
        .expect_err("a denied warning must refuse the C package build");
    let CBuildFailure::Compilation(diagnostics) = failure else {
        panic!("a denied warning refuses at compilation, not at a tool step");
    };
    assert!(
        diagnostics.iter().any(
            |diagnostic| diagnostic.code.as_deref() == Some("WARN003") && diagnostic.is_error()
        ),
        "the denied warning is promoted to an error: {diagnostics:#?}"
    );
}

#[test]
fn output_directory_c_failures_fill_every_locale_template_field() {
    let pack = radix::module::locale::LocalePack::from_toml_str(include_str!(
        "../../../../locale/en/pack.toml"
    ))
    .expect("English locale pack");
    for (issue, step) in [
        ("c_compile_failed", "compiling"),
        ("c_link_failed", "linking"),
    ] {
        let diagnostic = super::compiler_output_directory_error(
            Path::new("target/faber/c/out"),
            Path::new("/usr/bin/cc"),
            step,
            issue,
            &std::io::Error::other("permission denied"),
        );
        let rendered = radix::module::diagnostics::render_plain_with_pack(&diagnostic, &pack)
            .unwrap_or_else(|error| panic!("{issue} must render: {error}"));
        assert!(rendered.contains(step), "{rendered}");
        assert!(rendered.contains("/usr/bin/cc"), "{rendered}");
        assert!(rendered.contains("permission denied"), "{rendered}");
        assert!(
            !["{step}", "{compiler}", "{detail}"]
                .iter()
                .any(|hole| rendered.contains(hole)),
            "{issue} retained a template field: {rendered}"
        );
    }
}

/// A PATH without a C compiler fails by name before any file is written.
#[test]
fn a_path_without_a_c_compiler_refuses_by_name() {
    let empty_path = std::env::temp_dir().join("faber-no-cc-on-path");
    std::fs::create_dir_all(&empty_path).expect("create empty PATH dir");
    let failure = super::find_compiler_on_path(Some(empty_path.as_os_str()))
        .expect_err("no compiler may be found on an empty PATH");
    assert!(
        failure
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "c_compiler_unavailable"),
        "the refusal is named: {failure:#?}"
    );
}

/// A successful compile step's warnings are returned, not discarded: the C
/// compiler's stderr reaches the user.
#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn a_successful_compile_step_returns_its_warnings() {
    let Some(compiler) = host_c_compiler() else {
        return; // no host C compiler: nothing to capture warnings from
    };
    let dir = test_temp_dir("c-compile-warning-forwarded");
    let source = dir.join("warns.c");
    fs::write(
        &source,
        "int main(void) {\n    int unused_variable;\n    return 0;\n}\n",
    )
    .expect("write source");
    let object = dir.join("warns.o");
    let args: Vec<&std::ffi::OsStr> = vec![
        std::ffi::OsStr::new("-Wall"),
        std::ffi::OsStr::new("-c"),
        source.as_os_str(),
        std::ffi::OsStr::new("-o"),
        object.as_os_str(),
    ];
    let warnings = super::run_compiler(&compiler, &args, "compiling", "c_compile_failed")
        .expect("the warning-compiling unit still compiles");
    assert!(
        warnings.contains("unused_variable"),
        "the compiler's warning survives the successful step: {warnings}"
    );
}

#[test]
#[ignore = "toolchain test: spawns cc; run with scripta/toolchain-tests"]
fn grid_reduction_package_keeps_output_aliases_and_library_worker_policy() {
    use radix::module::driver::HostWorkerCount;
    use std::num::NonZeroU32;

    assert!(
        host_c_compiler().is_some(),
        "grid ABI proof requires a C compiler"
    );
    let dir = test_temp_dir("c-grid-output-abi");
    let entry = write_package(
        &dir,
        r#"
@ public
kernel total(tensor<f32, [33]> xs, mut tensor<f32, [1]> out) → void {
    let f32 scale ← 2.0
    let f32 total ← reduce via sum from xs at [i] thread lane let x {
        mut f32 term ← x * scale
        if i ≡ 32 { term ← term + 1.0 }
        return term
    }
    out[0] ← total
}
"#,
        r#"
import from "./util" util as u
main {
    mut tensor<f32, [33]> xs ← tf32[33] {}
    mut tensor<f32, [1]> out ← tf32[1] {}
    for range 0 ‥ 33 let i { xs[[i]] ← 1.0 }
    u.total(xs, mut out)
    print out[0]
}
"#,
    );
    let layout = discover_build_layout(&entry).expect("layout");
    let config = Config::default()
        .with_target(Target::HirC)
        .with_host_worker_count(HostWorkerCount::Fixed(NonZeroU32::new(3).unwrap()));
    let program = build_c_program(&config, &entry, &layout, true, None, Default::default())
        .expect("C grid package build");
    let output = Command::new(&program.binary)
        .output()
        .expect("run grid package");
    assert!(output.status.success(), "{:?}", output);
    assert_eq!(output.stdout, b"67.0\n");
    let c_root = program
        .binary
        .parent()
        .and_then(Path::parent)
        .expect("C artifact root");
    let library = fs::read_to_string(c_root.join("util.c")).expect("library C unit");
    assert!(library.contains("return 3U"), "{library}");
    assert!(!library.contains("_SC_NPROCESSORS_ONLN"), "{library}");
}
