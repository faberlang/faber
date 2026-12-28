#![cfg(feature = "private-tests")]
//! Subprocess checks for `faber emit`.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[path = "support/temp.rs"]
mod temp;
use temp::{TempDir, TempPath};

fn run_faber_emit_faber_stdin(source: &str) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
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

/// Radix-authored reader-locale sample package under `corpus/product/`.
fn reader_locale_example_root(locale: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("corpus/product/reader-locale")
        .join(locale)
}

/// Target for the reader-locale input-shape rejection tests. The rejection happens before any
/// target-specific work, so it holds for every target; the test names the default `clif` target
/// so that every build reaches the shape check instead of refusing the target first.
fn reader_locale_reject_target() -> &'static str {
    "clif"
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
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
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
        &["emit", "-t", "metal", entry.to_str().expect("entry path")],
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
        &["emit", "-t", "metal", entry.to_str().expect("entry path")],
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

/// Run the installed binary against `args` with `dir` as its working
/// directory: the input lives outside the checkout, so nothing in the
/// workspace beside the binary serves the compile.
fn path_with_metal_fixture() -> std::ffi::OsString {
    let metal_fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/metal-emitter");
    let path_env = std::env::var_os("PATH").unwrap_or_default();
    std::env::join_paths(std::iter::once(metal_fixture).chain(std::env::split_paths(&path_env)))
        .expect("join PATH with metal emitter fixture")
}

fn run_faber_in(dir: &Path, args: &[&str]) -> (String, String, bool) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .env("PATH", path_with_metal_fixture())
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

#[test]
fn package_check_no_diagnostics_keeps_coded_compact_headers() {
    let package = write_basic_package(
        "package-check-normal",
        r#"
main {
    let signed n ← "not a number"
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
    let signed n ← "not a number"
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
        let mut args = vec!["emit", "-t", "metal", path];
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
            let mut args = vec!["emit", "--no-package", "-t", "metal"];
            if let Some(input) = input {
                args.push(input);
            }
            let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
                .env("PATH", path_with_metal_fixture())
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
        let mut args = vec!["emit", "-t", "metal", path];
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

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_declared_rust_build_routes_through_external_emitter_plugin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("manifest-rust-build-plugin");
    let home = dir.join("home");
    let emitters = home.join(".faber/emitters");
    let pkg = dir.join("demo");
    let out_dir = dir.join("out");
    fs::create_dir_all(&emitters).expect("create emitters dir");
    fs::create_dir_all(pkg.join("src")).expect("create package src");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let caps = format!(
        r#"{{"protocol_version":1,"target":"rust","description":"Mock Rust emitter","output_extension":"rs","supports_package":true,"supports_build":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let plugin_path = emitters.join("faber-emit-rust");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{}'\nelse\n  printf '// mock rust build from %s\\n' \"$1\"\nfi\n",
        caps
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod mock plugin");

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\ntarget = \"rust\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .expect("write source");

    // Plain `faber build <pkg>` with NO `--target` flag must route `[build] target = "rust"`
    // through the external `faber-emit-rust` plugin rather than failing inside radix-program.
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["build", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", &home)
        .output()
        .expect("run faber build");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "manifest-declared rust build must succeed via external plugin:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let artifact = out_dir.join("demo.rs");
    let contents = fs::read_to_string(&artifact)
        .unwrap_or_else(|err| panic!("expected {} from mock plugin: {err}", artifact.display()));
    assert!(
        contents.contains("// mock rust build from emit"),
        "unexpected artifact contents: {contents}"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_declared_c_build_routes_through_external_emitter_plugin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("manifest-c-build-plugin");
    let home = dir.join("home");
    let emitters = home.join(".faber/emitters");
    let pkg = dir.join("demo");
    let out_dir = dir.join("out");
    fs::create_dir_all(&emitters).expect("create emitters dir");
    fs::create_dir_all(pkg.join("src")).expect("create package src");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let caps = format!(
        r#"{{"protocol_version":1,"target":"c","description":"Mock C emitter","output_extension":"c","supports_package":true,"supports_build":true,"supports_run":false,"host_float_widen":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let plugin_path = emitters.join("faber-emit-c");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{}'\nelse\n  printf '/* mock c build from %s */\\n' \"$1\"\nfi\n",
        caps
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod mock plugin");

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\ntarget = \"c\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .expect("write source");

    // Plain `faber build <pkg>` with NO `--target` flag must route `[build] target = "c"`
    // through the external `faber-emit-c` plugin rather than failing inside radix-program.
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["build", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", &home)
        .output()
        .expect("run faber build");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "manifest-declared c build must succeed via external plugin:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let artifact = out_dir.join("demo.c");
    let contents = fs::read_to_string(&artifact)
        .unwrap_or_else(|err| panic!("expected {} from mock plugin: {err}", artifact.display()));
    assert!(
        contents.contains("/* mock c build from emit */"),
        "unexpected artifact contents: {contents}"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_declared_ts_build_routes_through_external_emitter_plugin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("manifest-ts-build-plugin");
    let home = dir.join("home");
    let emitters = home.join(".faber/emitters");
    let pkg = dir.join("demo");
    let out_dir = dir.join("out");
    fs::create_dir_all(&emitters).expect("create emitters dir");
    fs::create_dir_all(pkg.join("src")).expect("create package src");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let caps = format!(
        r#"{{"protocol_version":1,"target":"ts","description":"Mock TypeScript emitter","output_extension":"ts","supports_package":true,"supports_build":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let plugin_path = emitters.join("faber-emit-ts");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{}'\nelse\n  printf '// mock ts build from %s\\n' \"$1\"\nfi\n",
        caps
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod mock plugin");

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\ntarget = \"ts\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .expect("write source");

    // Plain `faber build <pkg>` with NO `--target` flag must route `[build] target = "ts"`
    // through the external `faber-emit-ts` plugin rather than failing inside radix-program.
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["build", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", &home)
        .output()
        .expect("run faber build");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "manifest-declared ts build must succeed via external plugin:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let artifact = out_dir.join("demo.ts");
    let contents = fs::read_to_string(&artifact)
        .unwrap_or_else(|err| panic!("expected {} from mock plugin: {err}", artifact.display()));
    assert!(
        contents.contains("// mock ts build from emit"),
        "unexpected artifact contents: {contents}"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_declared_go_build_routes_through_external_emitter_plugin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("manifest-go-build-plugin");
    let home = dir.join("home");
    let emitters = home.join(".faber/emitters");
    let pkg = dir.join("demo");
    let out_dir = dir.join("out");
    fs::create_dir_all(&emitters).expect("create emitters dir");
    fs::create_dir_all(pkg.join("src")).expect("create package src");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let caps = format!(
        r#"{{"protocol_version":1,"target":"go","description":"Mock Go emitter","output_extension":"go","supports_package":true,"supports_build":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let plugin_path = emitters.join("faber-emit-go");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{}'\nelse\n  printf '// mock go build from %s\\n' \"$1\"\nfi\n",
        caps
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod mock plugin");

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\ntarget = \"go\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .expect("write source");

    // Plain `faber build <pkg>` with NO `--target` flag must route `[build] target = "go"`
    // through the external `faber-emit-go` plugin rather than failing inside radix-program.
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["build", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", &home)
        .output()
        .expect("run faber build");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "manifest-declared go build must succeed via external plugin:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let artifact = out_dir.join("demo.go");
    let contents = fs::read_to_string(&artifact)
        .unwrap_or_else(|err| panic!("expected {} from mock plugin: {err}", artifact.display()));
    assert!(
        contents.contains("// mock go build from emit"),
        "unexpected artifact contents: {contents}"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_declared_swift_build_routes_through_external_emitter_plugin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("manifest-swift-build-plugin");
    let home = dir.join("home");
    let emitters = home.join(".faber/emitters");
    let pkg = dir.join("demo");
    let out_dir = dir.join("out");
    fs::create_dir_all(&emitters).expect("create emitters dir");
    fs::create_dir_all(pkg.join("src")).expect("create package src");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let caps = format!(
        r#"{{"protocol_version":1,"target":"swift","description":"Mock Swift emitter","output_extension":"swift","supports_package":true,"supports_build":true,"supports_run":false,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let plugin_path = emitters.join("faber-emit-swift");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{}'\nelse\n  printf '// mock swift build from %s\\n' \"$1\"\nfi\n",
        caps
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod mock plugin");

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\ntarget = \"swift\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .expect("write source");

    // Plain `faber build <pkg>` with NO `--target` flag must route `[build] target = "swift"`
    // through the external `faber-emit-swift` plugin rather than failing inside radix-program.
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["build", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", &home)
        .output()
        .expect("run faber build");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "manifest-declared swift build must succeed via external plugin:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let artifact = out_dir.join("demo.swift");
    let contents = fs::read_to_string(&artifact)
        .unwrap_or_else(|err| panic!("expected {} from mock plugin: {err}", artifact.display()));
    assert!(
        contents.contains("// mock swift build from emit"),
        "unexpected artifact contents: {contents}"
    );
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn manifest_declared_python_build_routes_through_external_emitter_plugin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = temp_dir("manifest-python-build-plugin");
    let home = dir.join("home");
    let emitters = home.join(".faber/emitters");
    let pkg = dir.join("demo");
    let out_dir = dir.join("out");
    fs::create_dir_all(&emitters).expect("create emitters dir");
    fs::create_dir_all(pkg.join("src")).expect("create package src");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let caps = format!(
        r#"{{"protocol_version":1,"target":"python","description":"Mock Python emitter","output_extension":"py","supports_package":true,"supports_build":true,"package_files_v1":true,"distinct_build_verb":true,"supports_run":false,"host_float_widen":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let plugin_path = emitters.join("faber-emit-python");
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{}'\nelse\n  printf '{{\"entry\":\"main.py\",\"files\":[{{\"path\":\"main.py\",\"text\":\"# mock python build from %s\\\\n\"}}]}}\\n' \"$1\"\nfi\n",
        caps
    );
    fs::write(&plugin_path, script).expect("write mock plugin");
    let mut perms = fs::metadata(&plugin_path).expect("metadata").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&plugin_path, perms).expect("chmod mock plugin");

    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[build]\ntarget = \"python\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nmain {\n    print \"Salve\"\n}\n",
    )
    .expect("write source");

    // Plain `faber build <pkg>` with NO `--target` flag must route `[build] target = "python"`
    // through the external `faber-emit-python` plugin rather than failing inside radix-program.
    let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(["build", "--out-dir"])
        .arg(&out_dir)
        .arg(&pkg)
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", &home)
        .output()
        .expect("run faber build");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "manifest-declared python build must succeed via external plugin:\nstdout: {stdout}\nstderr: {stderr}"
    );
    let artifact = out_dir.join("main.py");
    let contents = fs::read_to_string(&artifact)
        .unwrap_or_else(|err| panic!("expected {} from mock plugin: {err}", artifact.display()));
    assert!(
        contents.contains("# mock python build from build-files"),
        "unexpected artifact contents: {contents}"
    );
}
