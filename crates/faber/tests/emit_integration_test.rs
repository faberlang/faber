//! Subprocess checks for `faber emit`.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::{TempDir, TempPath};

fn run_faber_emit_faber_stdin(source: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "-t", "faber", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber emit");

    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(source.as_bytes())
        .expect("write source");

    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");

    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    let status = child.wait().expect("wait");
    assert!(status.success(), "faber emit -t faber failed: {stderr}");
    stdout
}

fn corpus_root() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

/// Radix-authored reader-locale sample package under `corpus/product/`.
fn reader_locale_example_root(locale: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/reader-locale")
        .join(locale)
}

/// Target for the reader-locale input-shape rejection tests. The rejection happens before any
/// target-specific work, so it holds for every target; the test names a target the build has
/// (generated Rust when `hir-rust` is enabled, else `c` when only `hir-c` is, else the default
/// `clif`) so that a public build reaches the shape check instead of refusing the target first
/// (`target_not_in_this_build`).
fn reader_locale_reject_target() -> &'static str {
    if cfg!(feature = "hir-rust") {
        "rust"
    } else if cfg!(feature = "hir-c") {
        "c"
    } else {
        "clif"
    }
}

fn temp_dir(label: &str) -> TempDir {
    TempDir::new("faber-emit-integration", label)
}

fn write_plain_file(label: &str, contents: &str) -> TempPath {
    let dir = temp_dir(label);
    let path = dir.join("plain.txt");
    fs::write(&path, contents).expect("write plain file");
    TempPath::new(dir, path)
}

fn run_faber(args: &[&str]) -> (String, String, bool) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber emit");

    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");

    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    let status = child.wait().expect("wait");
    (stdout, stderr, status.success())
}

fn run_faber_emit(args: &[&str]) -> (String, String, bool) {
    run_faber(args)
}

fn write_basic_package(label: &str, source: &str) -> TempDir {
    let package = temp_dir(label);
    fs::create_dir_all(package.join("src")).expect("create src");
    fs::write(
        package.join("faber.toml"),
        r#"
[package]
name = "cli-test"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    fs::write(package.join("src/main.fab"), source).expect("write entry");
    package
}

#[cfg(feature = "mir-wgsl")]
#[test]
fn emit_wgsl_text_on_single_fab_file_succeeds() {
    let kernel = corpus_root().join("reference/kernel/vector/kernel.fab");
    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        "wgsl-text",
        kernel.to_str().expect("kernel path"),
    ]);
    assert!(ok, "faber emit -t wgsl-text failed: {stderr}");
    assert!(
        stdout.contains("fn scala"),
        "expected WGSL entry function in output:\n{stdout}"
    );
}

/// A private kernel no host function launches is not a device entry, so the
/// Metal device program builds no kernels. The text artifact refuses by name
/// instead of printing an empty library that silently omits the kernel.
#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_refuses_a_program_with_no_admitted_kernel() {
    let dir = temp_dir("emit-metal-text-no-kernel");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "+++\nlocale = \"en\"\n+++\n@ kernel\nfn scale(f32 x, f32 factor) → f32 {\n    return x * factor\n}\n",
    )
    .expect("write source");

    let (stdout, stderr, ok) = run_faber_in(
        &dir,
        &[
            "emit",
            "-t",
            "metal-text",
            entry.to_str().expect("entry path"),
        ],
    );
    assert!(
        !ok,
        "metal-text must refuse a program with no device kernel, stdout:\n{stdout}"
    );
    let text = format!("{stdout}{stderr}");
    let labels: Vec<&str> = text
        .lines()
        .filter_map(|line| {
            let start = line.find("error[")? + "error[".len();
            let close = line[start..].find(']')? + start;
            Some(&line[start..close])
        })
        .collect();
    assert_eq!(
        labels,
        vec!["E0470"],
        "expected a named refusal, stdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_lowers_a_relaxed_minmod4_kernel_without_binary64() {
    let dir = temp_dir("emit-metal-text-minmod4");
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        r"@ public
kernel minmod4(tensor<f32, [4]> a, tensor<f32, [4]> b, mut tensor<f32, [4]> out) relaxed → void {
    for from a at [i] thread lane let v {
        let vector<f32, size 4> va ← [a[[0]], a[[1]], a[[2]], a[[3]]] ↦ vector<f32, size 4>
        let vector<f32, size 4> vb ← [b[[0]], b[[1]], b[[2]], b[[3]]] ↦ vector<f32, size 4>
        let vector<f32, size 4> product ← va ⊙ vb
        let vector<f32, size 4> zero ← va - va
        let vector<f32, size 4> small ← product
        let vector<f32, size 4> picked ← (product ≼ 0.0) ✓ zero ✗ small
        out[[i]] ← picked[0]
    }
}
",
    )
    .expect("write source");

    let (stdout, stderr, ok) = run_faber_in(
        &dir,
        &[
            "emit",
            "-t",
            "metal-text",
            entry.to_str().expect("entry path"),
        ],
    );
    assert!(ok, "faber emit -t metal-text failed: {stderr}");
    assert!(
        stdout.contains("kernel void"),
        "expected a Metal kernel in:\n{stdout}"
    );
    assert!(
        !stdout.contains("double"),
        "the lane constant must not be binary64:\n{stdout}"
    );
    assert!(
        stdout
            .lines()
            .any(|line| line.trim_end().ends_with("= 0.0f;")),
        "the written 0.0 is a binary32 constant:\n{stdout}"
    );
    assert!(
        stdout.lines().any(|line| line.contains("<= v")),
        "the lane comparison is a float compare:\n{stdout}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn emit_rust_selective_imports_include_their_modules() {
    let corpus = corpus_root().join("reference/keyword/importa");
    for (case, module, selective_use) in [
        (
            "selective-constant.fab",
            "pub mod constantia {",
            "use crate::constantia::BASE;",
        ),
        (
            "selective-import-console-print.fab",
            "pub mod console {",
            "use crate::console::print;",
        ),
    ] {
        let input = corpus.join(case);
        let input_arg = input.to_str().expect("UTF-8 corpus path");
        let (stdout, stderr, success) = run_faber_emit(&["emit", "-t", "rust", input_arg]);
        assert!(success, "faber emit -t rust failed for {case}: {stderr}");
        assert!(
            stdout.contains(module),
            "{case} output lacks module {module}"
        );
        assert!(
            stdout.contains(selective_use),
            "{case} output lacks selective import {selective_use}"
        );
    }
}

/// Run the installed binary against `args` with `dir` as its working
/// directory: the input lives outside the checkout, so nothing in the
/// workspace beside the binary serves the compile.
fn run_faber_in(dir: &Path, args: &[&str]) -> (String, String, bool) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .current_dir(dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber");

    let mut stdout = String::new();
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut stdout)
        .expect("read stdout");

    let mut stderr = String::new();
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut stderr);
    }
    let status = child.wait().expect("wait");

    (stdout, stderr, status.success())
}

/// A single-file Latin WGSL kernel declaring its reader locale in frontmatter
/// (`@ nucleum` device entry).
#[cfg(feature = "mir-wgsl")]
const LA_FRONTMATTER_HADAMARD: &str = "+++\nlocale = \"la\"\n+++\n\n@ nucleum\n@ publica\nfunctio hadamard(tf32[256] sinistra, tf32[256] dextera) → tf32[256] {\n    redde sinistra ⊙ dextera\n}\n";

/// The WGSL emit route passes the same frontmatter-locale test: it forwards
/// the locale base through `compile_wgsl_with_library_bindings`, and a Latin
/// kernel source emits its Latin entry name instead of failing the parse.
#[cfg(feature = "mir-wgsl")]
#[test]
fn emit_wgsl_text_single_file_reads_frontmatter_locale() {
    let dir = temp_dir("emit-wgsl-text-locale");
    let kernel = dir.join("kernel.fab");
    fs::write(&kernel, LA_FRONTMATTER_HADAMARD).expect("write Latin kernel");

    let (stdout, stderr, ok) = run_faber_in(
        &dir,
        &[
            "emit",
            "-t",
            "wgsl-text",
            kernel.to_str().expect("kernel path"),
        ],
    );

    assert!(
        ok,
        "faber emit -t wgsl-text must read the Latin frontmatter file: {stderr}"
    );
    assert!(
        stdout.contains("hadamard"),
        "the emitted WGSL must name the Latin kernel:\n{stdout}"
    );
}

#[cfg(feature = "mir-wgsl")]
#[test]
fn emit_reflection_prints_wgsl_sidecar_json() {
    let kernel = corpus_root().join("reference/kernel/vector/kernel.fab");
    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "--reflection",
        "-t",
        "wgsl-text",
        kernel.to_str().expect("kernel path"),
    ]);
    assert!(ok, "faber emit --reflection failed: {stderr}");
    assert!(
        stdout.contains(r#""target": "wgsl-text""#),
        "expected GPU reflection JSON:\n{stdout}"
    );
    assert!(stdout.contains(r#""entry_name": "scala""#), "{stdout}");
}

#[cfg(feature = "hir-faber")]
#[test]
fn emit_faber_target_routes_to_canonical_faber_output() {
    let output = run_faber_emit_faber_stdin("main {\n  print \"ok\"\n}\n");

    assert!(
        output.contains("main {"),
        "expected Faber output:\n{output}"
    );
    assert!(
        !output.contains("// Generated by radix"),
        "Faber emit must not fall through to Rust output:\n{output}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn package_emit_honors_output_path() {
    let package = write_basic_package(
        "package-emit-output",
        r#"
main {
    print "package emit"
}
"#,
    );
    let output = package.join("out/generated.rs");

    let (stdout, stderr, ok) = run_faber(&[
        "emit",
        "-t",
        "rust",
        "-o",
        output.to_str().expect("output path"),
        package.to_str().expect("package path"),
    ]);

    assert!(ok, "faber package emit failed: {stderr}");
    assert!(
        stdout.is_empty(),
        "emit -o should not write generated code to stdout: {stdout}"
    );
    let emitted = fs::read_to_string(&output).expect("read emitted rust");
    assert!(
        emitted.contains("fn main()"),
        "expected Rust main:\n{emitted}"
    );
    assert!(
        emitted.contains("package emit"),
        "expected package source in output:\n{emitted}"
    );
}

#[test]
fn package_check_no_diagnostics_keeps_coded_compact_headers() {
    let package = write_basic_package(
        "package-check-normal",
        r#"
main {
    let int n ← "not a number"
    print n
}
"#,
    );

    let (normal_stdout, normal_stderr, normal_ok) = run_faber(&[
        "check",
        "--no-diagnostics",
        package.to_str().expect("package path"),
    ]);
    assert!(!normal_ok, "invalid package check should fail");
    assert!(normal_stdout.is_empty());
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: CLI rendered diagnostic contract
    assert!(
        normal_stderr.contains("error[E0900]"),
        "normal diagnostics should use coded compact headers:\n{normal_stderr}"
    );
    assert!(
        !normal_stderr.contains("\nphase:"),
        "compact package check must not render expanded records:\n{normal_stderr}"
    );
}

#[test]
fn package_check_default_diagnostics_includes_phase_and_span() {
    let package = write_basic_package(
        "package-check-expanded",
        r#"
main {
    let int n ← "not a number"
    print n
}
"#,
    );

    let (expanded_stdout, expanded_stderr, expanded_ok) =
        run_faber(&["check", package.to_str().expect("package path")]);
    assert!(!expanded_ok, "invalid package check should fail");
    assert!(expanded_stdout.is_empty());
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: CLI rendered diagnostic contract
    assert!(
        expanded_stderr.contains("error[")
            && expanded_stderr.contains("\nphase:")
            && expanded_stderr.contains("\nspan:"),
        "expanded diagnostics should include phase and span records:\n{expanded_stderr}"
    );
}

#[test]
fn check_reader_locale_accepts_direct_entry_file_input() {
    let example = reader_locale_example_root("th-TH");
    let entry = example.join("src/main.fab");

    let (stdout, stderr, ok) = run_faber(&[
        "check",
        "--locale",
        "th-TH",
        entry.to_str().expect("entry path"),
    ]);

    assert!(ok, "reader-locale entry-file check failed:\n{stderr}");
    assert!(stdout.is_empty(), "check should not write stdout: {stdout}");
    assert!(
        stderr.contains("ok:"),
        "expected check success marker on stderr:\n{stderr}"
    );
}

#[test]
fn check_reader_locale_accepts_manifest_file_input() {
    let example = reader_locale_example_root("th-TH");
    let manifest = example.join("faber.toml");

    let (stdout, stderr, ok) = run_faber(&[
        "check",
        "--locale",
        "th-TH",
        manifest.to_str().expect("manifest path"),
    ]);

    assert!(ok, "reader-locale manifest check failed:\n{stderr}");
    assert!(stdout.is_empty(), "check should not write stdout: {stdout}");
    assert!(
        stderr.contains("ok:"),
        "expected check success marker on stderr:\n{stderr}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn emit_reader_locale_accepts_direct_entry_file_input() {
    let example = reader_locale_example_root("th-TH");
    let entry = example.join("src/main.fab");

    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "--locale",
        "th-TH",
        entry.to_str().expect("entry path"),
    ]);

    assert!(ok, "reader-locale entry-file emit failed:\n{stderr}");
    assert!(
        stdout.contains("fn ต้อนรับ"),
        "expected localized Rust emit output:\n{stdout}"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn emit_reader_locale_accepts_manifest_file_input() {
    let example = reader_locale_example_root("th-TH");
    let manifest = example.join("faber.toml");

    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "--locale",
        "th-TH",
        manifest.to_str().expect("manifest path"),
    ]);

    assert!(ok, "reader-locale manifest emit failed:\n{stderr}");
    assert!(
        stdout.contains("fn ต้อนรับ"),
        "expected localized Rust emit output:\n{stdout}"
    );
}

#[test]
fn emit_reader_locale_rejects_stdin_input() {
    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        reader_locale_reject_target(),
        "--locale",
        "th-TH",
        "-",
    ]);

    assert!(!ok, "reader-locale stdin emit should fail");
    assert!(
        stdout.is_empty(),
        "rejected emit should not write stdout: {stdout}"
    );
    assert!(
        stderr.contains("--locale th-TH requires a package path or .fab entry file"),
        "expected stdin shape rejection, got:\n{stderr}"
    );
}

#[test]
fn emit_reader_locale_rejects_forced_package_stdin_input() {
    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        reader_locale_reject_target(),
        "--package",
        "--locale",
        "th-TH",
        "-",
    ]);

    assert!(!ok, "emit should reject stdin reader-locale package input");
    assert!(
        stdout.is_empty(),
        "rejected emit should not write stdout: {stdout}"
    );
    assert!(
        stderr.contains("--locale th-TH requires a package path or .fab entry file"),
        "expected stdin shape rejection, got:\n{stderr}"
    );
}

#[test]
fn emit_reader_locale_rejects_existing_non_package_file() {
    let plain = write_plain_file("emit-reader-locale-plain-file", "temp");

    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        reader_locale_reject_target(),
        "--locale",
        "th-TH",
        plain.to_str().expect("plain path"),
    ]);

    assert!(
        !ok,
        "emit should reject existing non-package files for reader-locale input"
    );
    assert!(
        stdout.is_empty(),
        "rejected emit should not write stdout: {stdout}"
    );
    assert!(
        stderr.contains("--locale th-TH requires a package path or .fab entry file"),
        "expected reader-locale shape rejection, got:\n{stderr}"
    );
}

#[test]
fn emit_reader_locale_forced_package_rejects_existing_non_package_file() {
    let plain = write_plain_file("emit-reader-locale-force-package", "temp");

    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        reader_locale_reject_target(),
        "--package",
        "--locale",
        "th-TH",
        plain.to_str().expect("plain path"),
    ]);

    assert!(
        !ok,
        "forced package reader-locale should reject existing non-package files"
    );
    assert!(
        stdout.is_empty(),
        "rejected emit should not write stdout: {stdout}"
    );
    assert!(
        stderr.contains("--locale th-TH requires a package path or .fab entry file"),
        "expected reader-locale shape rejection, got:\n{stderr}"
    );
}

#[test]
fn emit_reader_locale_missing_package_path_surfaces_missing_path_error() {
    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        reader_locale_reject_target(),
        "--locale",
        "th-TH",
        "missing-package",
    ]);

    assert!(!ok, "missing package path should fail");
    assert!(
        stdout.is_empty(),
        "missing package path should not write stdout: {stdout}"
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: CLI stderr is the renderer contract for this integration test.
    assert!(
        stderr.contains("error[E0470]"),
        "expected structured missing path diagnostic, got:\n{stderr}"
    );
    assert!(
        stderr.contains("missing-package"),
        "structured missing path diagnostic should name the input, got:\n{stderr}"
    );
    assert!(
        !stderr.contains("No such file or directory"),
        "missing package path should not leak the raw filesystem error, got:\n{stderr}"
    );
}

#[test]
fn emit_reader_locale_rejects_multiple_direct_inputs() {
    let example = reader_locale_example_root("th-TH");
    let entry_a = example.join("src/main.fab");
    let entry_b = example.join("src/lib.fab");

    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        reader_locale_reject_target(),
        "--locale",
        "th-TH",
        entry_a.to_str().expect("entry path"),
        entry_b.to_str().expect("entry path"),
    ]);

    assert!(
        !ok,
        "emit should reject reader-locale when multiple direct inputs are supplied"
    );
    assert!(
        stdout.is_empty(),
        "rejected emit should not write stdout: {stdout}"
    );
    assert!(
        stderr.contains("--locale th-TH requires a package path or .fab entry file"),
        "expected multiple-input reader-locale rejection, got:\n{stderr}"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn emit_faber_target_localizes_reader_locale() {
    // Phase 2: `faber emit -t faber --locale=<X>` emits localized Faber
    // (the old "deferred" rejection is gone). Thai source re-emits in the Thai
    // surface.
    let example = reader_locale_example_root("th-TH");
    let entry = example.join("src/main.fab");

    let (stdout, stderr, ok) = run_faber_emit(&[
        "emit",
        "-t",
        "faber",
        "--locale",
        "th-TH",
        entry.to_str().expect("entry path"),
    ]);

    assert!(ok, "faber emit should succeed with reader locale: {stderr}");
    assert!(
        stdout.contains("ฟังก์ชัน"),
        "localized emit should produce the Thai surface: {stdout}"
    );
    assert!(
        !stdout
            .lines()
            .filter(|line| !line.trim_start().starts_with('#'))
            .any(|line| line.contains("functio")),
        "localized emit should not emit the Latin keyword: {stdout}"
    );
}

/// Package emit failures must render a flat error code with non-empty body
/// (never an empty `error[E....]:` header).
#[cfg(all(feature = "hir-go", feature = "hir-ts", feature = "mir-sexp"))]
#[test]
fn tensor_fragment_package_emit_failures_name_their_issue() {
    let package = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/tensor-fragment/tiny-linear");
    let package = package.to_str().expect("package path");

    for target in ["go", "ts", "sexp"] {
        let (_stdout, stderr, ok) = run_faber_emit(&["emit", "-t", target, package]);
        if ok {
            continue;
        }
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: CLI stderr is the renderer contract for this integration test.
        let labels: Vec<&str> = stderr
            .lines()
            .filter_map(|line| {
                let rest = line.strip_prefix("error[")?;
                rest.split_once(']').map(|(label, _)| label)
            })
            .collect();
        assert!(
            !labels.is_empty()
                && labels.iter().all(|label| {
                    radix::module::diagnostics::is_flat_diagnostic_code(label)
                        && label.starts_with('E')
                }),
            "`faber emit -t {target}` failure must render a flat error code:\n{stderr}"
        );
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: CLI stderr is the renderer contract for this integration test.
        assert!(
            !stderr.lines().any(|line| line.trim_end().ends_with("]:")),
            "`faber emit -t {target}` rendered an empty diagnostic header:\n{stderr}"
        );
    }
}

#[cfg(all(feature = "hir-rust", feature = "hir-go"))]
#[test]
fn warning_only_single_file_emit_succeeds_on_rust_and_go() {
    const SOURCE: &str = "fn unused() → int { return 1 }\nmain { print 0 }\n";
    let dir = temp_dir("warning-only-single-file-emit");
    let input = dir.join("warning.fab");
    fs::write(&input, SOURCE).expect("write warning-only source");
    let path = input.to_str().expect("source path");

    for target in ["rust", "go"] {
        let (stdout, stderr, ok) = run_faber_emit(&["emit", "-t", target, path]);
        assert!(
            ok,
            "faber emit -t {target} should accept warnings: {stderr}"
        );
        assert!(
            !stdout.is_empty(),
            "faber emit -t {target} produced no output"
        );
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
        assert!(
            stderr.contains("W0014"),
            "warning should remain visible: {stderr}"
        );
    }
}

#[cfg(all(feature = "hir-rust", feature = "hir-go"))]
#[test]
fn in_process_single_file_emit_keeps_warning_without_failing() {
    use radix::module::codegen::Target;
    use radix::module::diagnostics::DiagnosticId;

    const SOURCE: &str = "fn unused() → int { return 1 }\nmain { print 0 }\n";
    let dir = temp_dir("warning-only-in-process-emit");
    let input = dir.join("warning.fab");
    fs::write(&input, SOURCE).expect("write warning-only source");
    let inputs = vec![input.to_string_lossy().into_owned()];

    for target in [Target::HirRust, Target::HirGo] {
        let result = radix::services::compile_cli_input(&inputs, false, target);
        assert!(
            result.success(),
            "{target} emission failed: {:?}",
            result.diagnostics
        );
        assert!(result.output.is_some(), "{target} returned no output");
        assert!(
            result.diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id == Some(DiagnosticId::WarnUnusedFunction003)
                    && !diagnostic.is_error()
            }),
            "{target} should retain its unused-function warning: {:?}",
            result.diagnostics
        );
    }
}

#[cfg(feature = "mir-metal")]
#[test]
fn emit_metal_text_b32_shift_and_ranged_store_gate_in_both_routes() {
    let dir = temp_dir("metal-b32-shift");
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(dir.join("faber.toml"), "[package]\nname = \"metal-b32-shift\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n").expect("manifest");
    let entry = dir.join("src/main.fab");
    let source =
        include_str!("../../../corpus/behavior/kernel-raw-bits/b32-right-shift-to-u32/main.fab");
    fs::write(&entry, source).expect("source");
    let path = entry.to_str().expect("path");
    for extra in [None, Some("--no-package")] {
        let mut args = vec!["emit", "-t", "metal-text", path];
        if let Some(flag) = extra {
            args.push(flag);
        }
        let (stdout, stderr, ok) = run_faber_in(&dir, &args);
        assert!(ok, "{extra:?}: {stderr}");
        assert!(
            stdout.contains("kernel void")
                && stdout.contains("uint")
                && stdout.contains(">>")
                && stdout.contains("16"),
            "{stdout}"
        );
    }
    let ranged = source.replace(
        "main {",
        "main {\n    let trapping<i32, 0 ‥ 10> checked ← 3\n    print checked",
    );
    for input in [None, Some("-"), Some("")] {
        for (document, should_succeed) in [(source, true), (ranged.as_str(), false)] {
            let mut args = vec!["emit", "--no-package", "-t", "metal-text"];
            if let Some(input) = input {
                args.push(input);
            }
            let mut child = Command::new(env!("CARGO_BIN_EXE_faber"))
                .current_dir(&dir)
                .args(&args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn emit");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(document.as_bytes())
                .unwrap();
            let output = child.wait_with_output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                output.status.success(),
                should_succeed,
                "{input:?}: {stderr}"
            );
            if should_succeed {
                assert!(
                    stdout.contains("kernel void")
                        && stdout.contains("uint")
                        && stdout.contains(">>")
                        && stdout.contains("16"),
                    "{stdout}"
                );
            } else {
                let labels: Vec<_> = stderr
                    .lines()
                    .filter_map(|line| {
                        let rest = line.strip_prefix("error[")?;
                        rest.split_once(']').map(|(code, _)| code)
                    })
                    .collect();
                assert!(labels.contains(&"E1765"), "{input:?}: {labels:?}");
            }
        }
    }
    fs::write(&entry, ranged).expect("ranged source");
    for extra in [None, Some("--no-package")] {
        let mut args = vec!["emit", "-t", "metal-text", path];
        if let Some(flag) = extra {
            args.push(flag);
        }
        let (stdout, stderr, ok) = run_faber_in(&dir, &args);
        let labels: Vec<_> = stderr
            .lines()
            .filter_map(|line| {
                let rest = line.strip_prefix("error[")?;
                rest.split_once(']').map(|(code, _)| code)
            })
            .collect();
        assert!(!ok, "{extra:?}: {stdout}\n{stderr}");
        assert!(labels.contains(&"E1765"), "{extra:?}: {labels:?}");
    }
}
