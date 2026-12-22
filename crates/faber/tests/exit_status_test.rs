//! The tool's own exit statuses (`faber_cli::exit_status`): 0 success, 64 bad
//! arguments, 65 the source has error diagnostics, 66 an input that cannot be
//! read, 69 a feature this build lacks, 70 an internal render or serialization
//! failure, 73 an output that cannot be written, 78 a bad manifest key or a
//! locale pack that fails to load, 1 only a failure with no known class or an
//! outcome status (format drift, a failing test case, `update --check`).
//!
//! These are statuses of the tool, not of the program it runs; a program's trap
//! status is covered by the run tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const GOOD: &str = "main {\n    print 1\n}\n";
const BAD_SOURCE: &str = "main {\n    print undefined_name\n}\n";
const WARNING_ONLY: &str = "main {\n    let signed unused ← 1\n    print 2\n}\n";

const USAGE: i32 = 64;
const DATA_ERROR: i32 = 65;
const CONFIG: i32 = 78;
const NO_INPUT: i32 = 66;
#[allow(
    dead_code,
    reason = "used only by the tests that lack a default feature"
)]
const UNAVAILABLE: i32 = 69;
const CANT_CREATE: i32 = 73;

fn faber_with_stdin(args: &[&str], stdin: Stdio) -> (Option<i32>, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .stdin(stdin)
        .output()
        .expect("spawn faber");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn faber(args: &[&str]) -> (Option<i32>, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber");
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

fn source(dir: &Path, name: &str, text: &str) -> String {
    let path = dir.join(name);
    fs::write(&path, text).expect("write source");
    path.display().to_string()
}

/// A bin package whose entry is `src/main.fab`.
fn package(dir: &Path, name: &str, manifest_extra: &str, entry: &str) -> PathBuf {
    let root = dir.join(name);
    fs::create_dir_all(&root).expect("package dir");
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"p\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nentry = \"main.fab\"\n\n{manifest_extra}"
        ),
    )
    .expect("write manifest");
    fs::create_dir_all(root.join("src")).expect("src dir");
    fs::write(root.join("src/main.fab"), entry).expect("write entry");
    root
}

#[test]
fn success_and_warnings_alone_exit_zero() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    let warning = source(dir.path(), "warning.fab", WARNING_ONLY);
    let (code, stderr) = faber(&["check", &good]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&["check", &warning]);
    assert_eq!(code, Some(0), "a warning alone is success:\n{stderr}");
}

#[test]
fn source_with_error_diagnostics_exits_65_on_every_source_command() {
    let dir = tempfile::tempdir().expect("scratch");
    let bad = source(dir.path(), "bad.fab", BAD_SOURCE);
    let mut commands = vec![vec!["check", &bad], vec!["run", &bad], vec!["test", &bad]];
    #[cfg(feature = "hir-faber")]
    commands.push(vec!["format", &bad]);
    // The rust-target legs need the private rust leaf: a build without it
    // (the public cut) refuses them with PKG001 before reading the source.
    for args in &commands {
        let (code, stderr) = faber(args);
        assert_eq!(code, Some(DATA_ERROR), "{args:?}:\n{stderr}");
    }
}

#[test]
fn package_source_errors_exit_65() {
    let dir = tempfile::tempdir().expect("scratch");
    let root = package(dir.path(), "bad-package", "", BAD_SOURCE);
    let root = root.to_str().expect("utf8");
    for command in [&["check"][..], &["build"][..], &["run"][..], &["test"][..]] {
        let mut args = command.to_vec();
        args.push(root);
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(DATA_ERROR), "{command:?}:\n{stderr}");
    }
}

#[test]
fn promoted_warnings_exit_65_and_plain_warnings_exit_0() {
    let dir = tempfile::tempdir().expect("scratch");
    let warning = source(dir.path(), "warning.fab", WARNING_ONLY);
    let (code, stderr) = faber(&["check", "--deny-warnings", &warning]);
    assert_eq!(code, Some(DATA_ERROR), "{stderr}");
    let (code, stderr) = faber(&["check", &warning]);
    assert_eq!(code, Some(0), "{stderr}");

    let root = package(dir.path(), "warning-package", "", WARNING_ONLY);
    let root = root.to_str().expect("utf8");
    let (code, stderr) = faber(&["check", "--deny-warnings", root]);
    assert_eq!(code, Some(DATA_ERROR), "{stderr}");
    let (code, stderr) = faber(&["check", root]);
    assert_eq!(code, Some(0), "{stderr}");
}

#[test]
fn init_scaffold_passes_deny_warnings_check() {
    // Regression (W0064): the scaffold printed with the deprecated `print`
    // statement, so a fresh package reported a deprecated I/O form on check.
    let dir = tempfile::tempdir().expect("scratch");
    let root = dir.path().join("demo");
    let root = root.to_str().expect("utf8");
    let (code, stderr) = faber(&["init", root]);
    assert_eq!(code, Some(0), "init failed:\n{stderr}");
    let (code, stderr) = faber(&["check", "--deny-warnings", root]);
    assert_eq!(
        code,
        Some(0),
        "a fresh package must check clean under --deny-warnings:\n{stderr}"
    );
    // Denying the deprecation code itself proves the scaffold no longer emits it.
    let (code, stderr) = faber(&["check", "--deny", "W0064", root]);
    assert_eq!(
        code,
        Some(0),
        "a fresh package must not emit the deprecated I/O form warning:\n{stderr}"
    );
}

#[test]
fn bad_arguments_exit_64() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    for args in [
        vec!["check", "--no-such-flag", &good],
        vec!["check", "--deny", "NOSUCH999", &good],
        vec!["no-such-command"],
        vec![],
        vec!["explain"],
        vec!["format", "--write", "--check", &good],
    ] {
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(USAGE), "{args:?}:\n{stderr}");
    }
    for args in [
        vec!["emit", "--target", "no-such-target", &good],
        vec!["build", "--target", "no-such-target", &good],
    ] {
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(UNAVAILABLE), "{args:?}:\n{stderr}");
    }
}

#[test]
fn help_and_version_still_exit_zero() {
    for args in [["--help"], ["--version"]] {
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(0), "{args:?}:\n{stderr}");
    }
}

#[test]
fn bad_manifest_key_exits_78() {
    let dir = tempfile::tempdir().expect("scratch");
    let root = package(
        dir.path(),
        "bad-manifest",
        "[build]\nkind = \"no-such-kind\"\n",
        GOOD,
    );
    let root = root.to_str().expect("utf8");
    for command in [&["check"][..], &["build"][..], &["run"][..], &["test"][..]] {
        let mut args = command.to_vec();
        args.push(root);
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(CONFIG), "{command:?}:\n{stderr}");
    }
}

#[test]
fn locale_pack_that_fails_to_load_exits_78() {
    let dir = tempfile::tempdir().expect("scratch");
    let root = package(
        dir.path(),
        "missing-pack",
        "[locale]\nlocale = \"en\"\npack = \"no-such-pack.toml\"\n",
        GOOD,
    );
    let root = root.to_str().expect("utf8");
    for command in ["check", "run"] {
        let (code, stderr) = faber(&[command, root]);
        assert_eq!(code, Some(CONFIG), "{command}:\n{stderr}");
    }

    let good = source(dir.path(), "good.fab", GOOD);
    let (code, stderr) = faber(&["check", "--locale", "no-such-locale", &good]);
    assert_eq!(code, Some(CONFIG), "{stderr}");
}

#[test]
fn source_reading_rejects_oversize_and_non_utf8_for_check_and_inspection() {
    let dir = tempfile::tempdir().expect("scratch");
    let oversized = dir.path().join("oversized.txt");
    fs::File::create(&oversized)
        .expect("create sparse source")
        .set_len(radix::program::source_files::MAX_PACKAGE_SOURCE_BYTES + 1)
        .expect("size source beyond the limit");
    let non_utf8 = dir.path().join("non-utf8.txt");
    fs::write(&non_utf8, [0xff, 0xfe]).expect("write invalid UTF-8");

    for args_prefix in [vec!["check"], vec!["debug", "lex"]] {
        for path in [&oversized, &non_utf8] {
            let mut argv = args_prefix.clone();
            argv.push(path.to_str().expect("utf8"));
            let (code, stderr) = faber(&argv);
            assert_eq!(code, Some(DATA_ERROR), "{argv:?}:\n{stderr}");
        }
    }
}

#[test]
fn missing_input_file_or_path_exits_66() {
    let dir = tempfile::tempdir().expect("scratch");
    let missing = dir.path().join("missing.fab");
    let missing = missing.to_str().expect("utf8");
    let missing_package = dir.path().join("no-such-package");
    let missing_package = missing_package.to_str().expect("utf8");
    let commands = vec![
        vec!["check", missing],
        vec!["check", missing_package],
        vec!["debug", "lex", missing],
        vec!["debug", "parse", missing],
        vec!["debug", "hir", missing],
        vec!["run", missing],
        vec!["format", "--stdout", missing],
        vec!["convert", "--to", "la", "--stdout", missing],
        vec!["model", "inspect", missing],
    ];
    // The rust-target leg needs the private rust leaf: a build without it
    // (the public cut) refuses `emit -t rust` with PKG001 before the missing
    // input is ever read.
    for args in &commands {
        let (code, stderr) = faber(args);
        assert_eq!(code, Some(NO_INPUT), "{args:?}:\n{stderr}");
    }
}

#[test]
fn unreadable_stdin_exits_66() {
    // A directory opened for reading fails every read with EISDIR.
    let dir = tempfile::tempdir().expect("scratch");
    for args in [
        vec!["check", "-"],
        vec!["format", "-"],
        vec!["convert", "--to", "la", "-"],
    ] {
        let stdin = fs::File::open(dir.path()).expect("open directory");
        let (code, stderr) = faber_with_stdin(&args, Stdio::from(stdin));
        assert_eq!(code, Some(NO_INPUT), "{args:?}:\n{stderr}");
    }
}

#[test]
fn a_directory_with_no_fab_files_exits_66_and_a_non_fab_path_exits_64() {
    let dir = tempfile::tempdir().expect("scratch");
    let empty = dir.path().join("empty");
    fs::create_dir_all(&empty).expect("dir");
    let (code, stderr) = faber(&["format", empty.to_str().expect("utf8")]);
    assert_eq!(code, Some(NO_INPUT), "{stderr}");
    let text = dir.path().join("notes.txt");
    fs::write(&text, "x").expect("file");
    let (code, stderr) = faber(&["format", text.to_str().expect("utf8")]);
    assert_eq!(code, Some(USAGE), "{stderr}");
}

#[test]
fn source_errors_stay_65_not_66() {
    let dir = tempfile::tempdir().expect("scratch");
    let bad = source(dir.path(), "bad.fab", BAD_SOURCE);
    let (code, stderr) = faber(&["check", &bad]);
    assert_eq!(code, Some(DATA_ERROR), "{stderr}");
}

#[test]
fn write_failures_exit_73() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    let blocker = source(dir.path(), "blocker", "not a directory");
    // Cranelift is available in the public build; the Rust, TypeScript and Go
    // backends are not. Use its object emitter to exercise the output failures.
    #[cfg(feature = "mir-clif")]
    {
        let under_file = format!("{blocker}/out.o");
        let as_dir = dir.path().display().to_string();
        for output in [&under_file, &as_dir] {
            let (code, stderr) = faber(&["emit", "-t", "clif", "-o", output, &good]);
            assert_eq!(code, Some(CANT_CREATE), "emit -o {output}:\n{stderr}");
        }
        // The build route takes an out-dir, not -o; an out-dir under a file
        // fails the same class before any link step runs.
        let under_file_dir = format!("{blocker}/build");
        let (code, stderr) = faber(&[
            "build",
            "--target",
            "clif",
            "--out-dir",
            &under_file_dir,
            &good,
        ]);
        assert_eq!(
            code,
            Some(CANT_CREATE),
            "build --out-dir {under_file_dir}:\n{stderr}"
        );
    }
    // The default rust build leg needs the private rust leaf: a build without
    // it (the public cut) refuses `build` with PKG001 before writing anything.
    let (code, stderr) = faber(&["init", &format!("{blocker}/pkg")]);
    assert_eq!(code, Some(CANT_CREATE), "init:\n{stderr}");
}

// Cranelift is a public target, unlike the Rust backend used by this probe.
#[cfg(feature = "mir-clif")]
#[test]
fn successful_output_file_is_unchanged() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    let out = dir.path().join("nested/out.o");
    let (code, stderr) = faber(&[
        "emit",
        "-t",
        "clif",
        "-o",
        out.to_str().expect("utf8"),
        &good,
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(out.exists());
}

#[cfg(unix)]
#[cfg(feature = "hir-faber")]
#[test]
fn format_write_failure_exits_73_and_drift_exits_1() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().expect("scratch");
    let drifting = source(
        dir.path(),
        "drift.fab",
        "import from \"norma:console\"\nmain {\n      console.out ⇇ \"1\\n\"\n}\n",
    );
    let (code, stderr) = faber(&["format", "--check", &drifting]);
    assert_eq!(
        code,
        Some(1),
        "drift is a report, not a classed failure:\n{stderr}"
    );

    fs::set_permissions(&drifting, fs::Permissions::from_mode(0o444)).expect("read-only");
    // A superuser can write a read-only file; the test only means to force a
    // failed write, so skip when the write still succeeds.
    if fs::OpenOptions::new().write(true).open(&drifting).is_ok() {
        return;
    }
    let (code, stderr) = faber(&["format", "--write", &drifting]);
    assert_eq!(code, Some(CANT_CREATE), "{stderr}");
}

#[cfg(not(feature = "run"))]
#[test]
fn runner_commands_without_the_runner_exit_69() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    for args in [vec!["run", &good], vec!["test", &good]] {
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(UNAVAILABLE), "{args:?}:\n{stderr}");
    }
}

#[cfg(not(feature = "hir-faber"))]
#[test]
fn format_without_hir_faber_exits_69() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    let (code, stderr) = faber(&["format", "--stdout", &good]);
    assert_eq!(code, Some(UNAVAILABLE), "{stderr}");
}

#[cfg(not(feature = "mir-metal"))]
#[test]
fn target_missing_from_the_build_exits_69_not_64() {
    let dir = tempfile::tempdir().expect("scratch");
    let good = source(dir.path(), "good.fab", GOOD);
    let (code, stderr) = faber(&["emit", "-t", "metal-text", &good]);
    assert_eq!(code, Some(UNAVAILABLE), "{stderr}");
    let (code, stderr) = faber(&["emit", "-t", "no-such-target", &good]);
    assert_eq!(code, Some(USAGE), "{stderr}");
}

#[test]
fn diagnostics_policy_cli_exit_status_and_codes() {
    let dir = tempfile::tempdir().expect("scratch");
    let long_b64 = "A".repeat(80);
    let doc_source = format!(
        "const i64 x = 1\n\n+++ base64 stdin sha256:5dcc1b5872dd9ff1c234501f1fefda01f664164e1583c3e1bb3dbea47588ab31\n{long_b64}\n"
    );
    let doc_file = source(dir.path(), "warn_doc.fab", &doc_source);

    let (code, stderr) = faber(&["doc", &doc_file]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(!stderr.is_empty(), "doc should render non-fatal warning");

    let (code, stderr) = faber(&["doc", "--deny", "NO_SUCH_CODE", &doc_file]);
    assert_eq!(code, Some(USAGE), "{stderr}");

    let (code, stderr) = faber(&["doc", "--deny-warnings", "--no-diagnostics", &doc_file]);
    assert_eq!(code, Some(DATA_ERROR), "{stderr}");
    assert!(!stderr.is_empty(), "doc should render promoted error");

    #[cfg(feature = "hir-faber")]
    {
        let fmt_source = "+++ unknown extra\nfoo = 1\n+++\n\nconst i64 x = 1\n";
        let fmt_file = source(dir.path(), "warn_fmt.fab", fmt_source);
        let (code, stderr) = faber(&["format", "--deny-warnings", "--write", &fmt_file]);
        assert_eq!(code, Some(DATA_ERROR), "{stderr}");
        assert!(!stderr.is_empty(), "format should render promoted error");
        assert_eq!(
            fs::read_to_string(&fmt_file).expect("read unchanged file"),
            fmt_source
        );
    }
}

#[test]
fn kernel_policy_cli_routes_honor_flags_and_manifest() {
    let dir = tempfile::tempdir().expect("scratch");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(pkg.join("src")).expect("create src");
    // `@ kernel relaxed` + `sqrt` makes both `--safe` (`metal::fast::sqrt` vs `metal::sqrt`)
    // and `--deterministic` (`#pragma clang fp contract(off)`) directly observable in emitted
    // Metal text.
    let kernel_src = r#"+++
locale = "en"
+++
@ kernel relaxed
@ public
fn copy(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← value
    }
}
main {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        copy(src, mut dst)
    }
    catch err {
        print "failed"
    }
}
"#;
    fs::write(pkg.join("src/main.fab"), kernel_src).expect("write kernel main");
    let base_manifest = "[package]\nname = \"kpol\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n";
    fs::write(pkg.join("faber.toml"), base_manifest).expect("write manifest");
    let pkg_arg = pkg.to_str().expect("utf8 pkg").to_owned();

    // Default emit: bounded determinism (no contraction pragma).
    let out = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "metal-text", &pkg_arg])
        .output()
        .expect("run faber emit default");
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let bounded = String::from_utf8_lossy(&out.stdout);
    assert!(!bounded.contains("#pragma clang fp contract(off)"));

    // CLI `--deterministic` override on emit: disables fp contraction.
    let out = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args([
            "emit",
            "--target",
            "metal-text",
            "--deterministic",
            &pkg_arg,
        ])
        .output()
        .expect("run faber emit deterministic");
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let det_cli = String::from_utf8_lossy(&out.stdout);
    assert!(det_cli.contains("#pragma clang fp contract(off)"));

    // Manifest `[device] deterministic = true` and `safe = true` fallback on emit and build.
    fs::write(
        pkg.join("faber.toml"),
        format!("{base_manifest}\n[device]\nsafe = true\ndeterministic = true\n"),
    )
    .expect("write deterministic manifest");
    let out = Command::new(env!("CARGO_BIN_EXE_faber"))
        .args(["emit", "--target", "metal-text", &pkg_arg])
        .output()
        .expect("run faber emit manifest deterministic");
    assert_eq!(
        out.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("#pragma clang fp contract(off)"));

    let metal_out = dir.path().join("metal_out");
    let (code, stderr) = faber(&[
        "build",
        "--target",
        "metal-text",
        "-o",
        metal_out.to_str().expect("utf8 out"),
        &pkg_arg,
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    let metal_file = fs::read_dir(&metal_out)
        .expect("read metal out dir")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.is_file())
        .expect("built metal file");
    assert!(
        fs::read_to_string(&metal_file)
            .expect("read metal out")
            .contains("#pragma clang fp contract(off)")
    );

    // Observe effective `--device-mode` (a verified local pure helper is admitted in every
    // mode; a host-effecting helper is refused in every mode) across single-file and package
    // `check`, `run --device cpu`, and `test --device cpu`.
    let helper_src = r#"+++
locale = "en"
+++
fn bump(f32 x) → f32 {
    return x + 1.0
}
@ kernel
@ public
fn inc(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← bump(value)
    }
}
main {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        inc(src, mut dst)
    }
    catch err {
        print "failed"
    }
}

+++ faber test
test "runs_kernel" {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        inc(src, mut dst)
    }
    catch err {
        assert false
    }
    assert true
}
"#;
    let helper_file = source(dir.path(), "helper_kernel.fab", helper_src);
    let helper_pkg = dir.path().join("helper_pkg");
    fs::create_dir_all(helper_pkg.join("src")).expect("create helper pkg src");
    fs::write(helper_pkg.join("src/main.fab"), helper_src).expect("write helper pkg main");
    fs::write(helper_pkg.join("faber.toml"), base_manifest).expect("write helper manifest");
    let helper_pkg_arg = helper_pkg.to_str().expect("utf8 helper pkg").to_owned();

    // `check`: default and `--device-mode eligible` both accept the pure helper (both file and package).
    let (code, stderr) = faber(&["check", &helper_file]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&[
        "check",
        "--device-mode",
        "eligible",
        "--safe",
        "--deterministic",
        &helper_file,
    ]);
    assert_eq!(code, Some(0), "{stderr}");

    let (code, stderr) = faber(&["check", &helper_pkg_arg]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&[
        "check",
        "--device-mode",
        "eligible",
        "--safe",
        "--deterministic",
        &helper_pkg_arg,
    ]);
    assert_eq!(code, Some(0), "{stderr}");

    // `run --device cpu`: default and `--device-mode eligible --safe --deterministic` both run.
    let (code, stderr) = faber(&["run", "--device", "cpu", &helper_pkg_arg]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&[
        "run",
        "--device",
        "cpu",
        "--device-mode",
        "eligible",
        "--safe",
        "--deterministic",
        &helper_pkg_arg,
    ]);
    assert_eq!(code, Some(0), "{stderr}");

    // `test --device cpu`: default and `--device-mode eligible --safe --deterministic` both run.
    let (code, stderr) = faber(&["test", "--device", "cpu", &helper_pkg_arg]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&[
        "test",
        "--device",
        "cpu",
        "--device-mode",
        "eligible",
        "--safe",
        "--deterministic",
        &helper_pkg_arg,
    ]);
    assert_eq!(code, Some(0), "{stderr}");

    // A genuinely host-effecting helper (`print`) is not a pure kernel helper: `check` refuses
    // it in both default and eligible mode, and `run`/`test` refuse it before execution.
    let noisy_src = r#"+++
locale = "en"
+++
fn bump(f32 x) → f32 {
    print x
    return x + 1.0
}
@ kernel
@ public
fn inc(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← bump(value)
    }
}
main {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        inc(src, mut dst)
    }
    catch err {
        print "failed"
    }
}
"#;
    let noisy_file = source(dir.path(), "noisy_kernel.fab", noisy_src);
    let noisy_pkg = dir.path().join("noisy_pkg");
    fs::create_dir_all(noisy_pkg.join("src")).expect("create noisy pkg src");
    fs::write(noisy_pkg.join("src/main.fab"), noisy_src).expect("write noisy pkg main");
    fs::write(noisy_pkg.join("faber.toml"), base_manifest).expect("write noisy manifest");
    let noisy_pkg_arg = noisy_pkg.to_str().expect("utf8 noisy pkg").to_owned();

    let (code, _) = faber(&["check", &noisy_file]);
    assert_eq!(code, Some(DATA_ERROR));
    let (code, _) = faber(&[
        "check",
        "--device-mode",
        "eligible",
        "--safe",
        "--deterministic",
        &noisy_file,
    ]);
    assert_eq!(code, Some(DATA_ERROR));
    let (code, _) = faber(&["check", &noisy_pkg_arg]);
    assert_eq!(code, Some(DATA_ERROR));
    let (code, _) = faber(&["run", "--device", "cpu", &noisy_pkg_arg]);
    assert_eq!(code, Some(DATA_ERROR));
    let (code, _) = faber(&["test", "--device", "cpu", &noisy_pkg_arg]);
    assert_eq!(code, Some(DATA_ERROR));
}

#[test]
fn package_policy_cli_routes_and_conflicts() {
    let dir = tempfile::tempdir().expect("scratch");
    let pkg = dir.path().join("pkg");
    fs::create_dir_all(pkg.join("src")).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"pkgpol\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/helper.fab"),
        "+++\nlocale = \"en\"\n+++\n@ public\nfn value() → i64 { return 42 }\n",
    )
    .expect("write helper");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\nimport from \"./helper\" let helper\nmain { print helper.value() }\n\n+++ faber test\nimport from \"./helper\" let helper\ntest \"uses_helper\" {\n    assert helper.value() ≻ 0\n}\n",
    )
    .expect("write main");
    let main_arg = pkg.join("src/main.fab").to_str().expect("utf8").to_owned();
    let pkg_arg = pkg.to_str().expect("utf8").to_owned();

    // Mutually exclusive `--package` and `--no-package` rejected on all five commands.
    for cmd in ["check", "build", "run", "test", "emit"] {
        let (code, _) = faber(&[cmd, "--package", "--no-package", &main_arg]);
        assert_eq!(code, Some(USAGE), "{cmd} conflict");
    }

    // Dead `cost --package` flag is removed.
    let (code, _) = faber(&["cost", "--package", &main_arg]);
    assert_eq!(code, Some(USAGE));

    // Package route resolves sibling import; `--no-package` refuses package discovery.
    let (code, stderr) = faber(&["test", &main_arg]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&["test", "--package", &main_arg]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, _) = faber(&["test", "--no-package", &main_arg]);
    assert_ne!(code, Some(0));
    let (code, _) = faber(&["emit", "--no-package", "-t", "clif", &main_arg]);
    assert_ne!(code, Some(0));

    // Directory inputs rejected under `--no-package`.
    for cmd in ["check", "build", "run", "test"] {
        let (code, _) = faber(&[cmd, "--no-package", &pkg_arg]);
        assert_eq!(code, Some(USAGE), "{cmd} --no-package dir");
    }

    // Standalone file inside a directory with an invalid `faber.toml` fails default package
    // discovery but succeeds under `--no-package`.
    let broken = dir.path().join("broken");
    fs::create_dir_all(&broken).expect("create broken");
    fs::write(broken.join("faber.toml"), "this is = [not valid toml\n").expect("write bad toml");
    let solo = source(&broken, "solo.fab", "main {\n    print \"ok\"\n}\n");
    let solo_proba = source(
        &broken,
        "solo.proba",
        "test \"solo\" {\n    assert true\n}\n",
    );
    let (code, _) = faber(&["check", &solo]);
    assert_ne!(code, Some(0));
    let (code, stderr) = faber(&["check", "--no-package", &solo]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, _) = faber(&["run", &solo]);
    assert_ne!(code, Some(0));
    let (code, stderr) = faber(&["run", "--no-package", &solo]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, _) = faber(&["test", &solo_proba]);
    assert_ne!(code, Some(0));
    let (code, stderr) = faber(&["test", "--no-package", &solo_proba]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, _) = faber(&["emit", "-t", "faber", &solo]);
    assert_ne!(code, Some(0));
    let (code, stderr) = faber(&["emit", "--no-package", "-t", "faber", &solo]);
    assert_eq!(code, Some(0), "{stderr}");

    // Standalone CPU kernel program inside a broken-manifest directory still takes the CPU
    // device-session route under `run --no-package --device cpu`.
    let solo_kernel = source(
        &broken,
        "solo_kernel.fab",
        r#"+++
locale = "en"
+++
@ kernel
@ public
fn copy(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← value
    }
}
main {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        copy(src, mut dst)
    }
    catch err {
        print "failed"
    }
}
"#,
    );
    let (code, stderr) = faber(&["run", "--no-package", "--device", "cpu", &solo_kernel]);
    assert_eq!(code, Some(0), "{stderr}");

    // `check --no-package` supports `--lower` and `--device` in single-file mode while still
    // bypassing broken ancestor manifests.
    let (code, stderr) = faber(&["check", "--no-package", "--lower", &solo]);
    assert_eq!(code, Some(0), "{stderr}");
    let (code, stderr) = faber(&["check", "--no-package", "--device", "cpu", &solo_kernel]);
    assert_eq!(code, Some(0), "{stderr}");

    // Staged `--no-package` diagnostics on `build` and `emit` report the original source path,
    // never the temporary scratch copy.
    let solo_err = source(
        &broken,
        "solo_err.fab",
        "+++\nlocale = \"en\"\n+++\nmain {\n    let number x ← \"not a number\"\n}\n",
    );
    let out_file = dir.path().join("solo_err_out.fab");
    let out_arg = out_file.to_str().expect("utf8").to_owned();
    let (code, stderr) = faber(&[
        "build",
        "--no-package",
        "--target",
        "faber",
        "-o",
        &out_arg,
        &solo_err,
    ]);
    assert_ne!(code, Some(0));
    assert!(
        stderr.contains(&solo_err) && !stderr.contains("no-package-source"),
        "build --no-package diagnostic should reference original path: {stderr}"
    );
    let (code, stderr) = faber(&["emit", "--no-package", "--target", "faber", &solo_err]);
    assert_ne!(code, Some(0));
    assert!(
        stderr.contains(&solo_err) && !stderr.contains("no-package-source"),
        "emit --no-package diagnostic should reference original path: {stderr}"
    );
}

#[test]
fn test_partitions_cli_validation_and_cpu_propagation() {
    let dir = tempfile::tempdir().expect("scratch");
    let pkg = dir.path().join("part_pkg");
    fs::create_dir_all(pkg.join("src")).expect("create src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"parttest\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n",
    )
    .expect("write manifest");
    fs::write(
        pkg.join("src/k.fab"),
        r#"+++
locale = "en"
+++
@ kernel
@ public
fn copy(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let value {
        dst[[i]] ← value
    }
}
"#,
    )
    .expect("write kernel module");
    fs::write(
        pkg.join("src/main.fab"),
        r#"+++
locale = "en"
+++
main {}

+++ faber test
import from "./k" let k
test "runs_partitioned" {
    mut tensor<f32, [4]> dst ← tf32[4] {}
    let tensor<f32, [4]> src ← tf32[4] {}
    do device {
        k.copy(src, mut dst)
    }
    catch err {
        assert false
    }
    assert true
}
"#,
    )
    .expect("write partitioned kernel test");
    let pkg_arg = pkg.to_str().expect("utf8").to_owned();

    // Zero partitions rejected at CLI parse time.
    let (code, _) = faber(&["test", "--device", "cpu", "--partitions", "0", &pkg_arg]);
    assert_eq!(code, Some(USAGE));

    // Incompatible device rejected.
    let (code, _) = faber(&[
        "test",
        "--device",
        "interpreter",
        "--partitions",
        "2",
        &pkg_arg,
    ]);
    assert_eq!(code, Some(USAGE));

    // Positive partitions propagate into CPU execution and pass.
    let (code, stderr) = faber(&[
        "test",
        "--device",
        "cpu",
        "--threads",
        "2",
        "--partitions",
        "2",
        &pkg_arg,
    ]);
    assert_eq!(code, Some(0), "{stderr}");
}

#[test]
fn check_surfaces_base64_section_warnings_across_routes_and_respects_deny_warnings() {
    use radix::module::diagnostics::DiagnosticId;
    use std::io::Write as _;

    let w0005_code = DiagnosticId::Base64LineTooLong.code();
    let w0006_code = DiagnosticId::Base64SectionOverCap.code();

    let long_bytes = vec![b'x'; 60];
    let long_b64 = handroll::base64::encode_wrapped(&long_bytes).replace('\n', "");
    assert!(long_b64.len() > handroll::base64::MIME_LINE_WIDTH);
    let w0005_source = format!(
        "main {{}}\n\n+++ base64 stdout sha256:{}\n{long_b64}\n",
        handroll::sha256_hex(&long_bytes),
    );

    let big_bytes = vec![0u8; radix::module::driver::BASE64_SECTION_CAP + 1];
    let w0006_source = format!(
        "main {{}}\n\n+++ base64 stdout sha256:{}\n{}\n",
        handroll::sha256_hex(&big_bytes),
        handroll::base64::encode_wrapped(&big_bytes),
    );

    let dir = tempfile::tempdir().expect("scratch");
    let w0005_file = source(dir.path(), "w0005.fab", &w0005_source);
    let w0006_file = source(dir.path(), "w0006.fab", &w0006_source);

    let run_stdin = |args: &[&str], input: &str| -> (Option<i32>, String) {
        let mut child = Command::new(env!("CARGO_BIN_EXE_faber"))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn faber with piped stdin");
        child
            .stdin
            .as_mut()
            .expect("open stdin")
            .write_all(input.as_bytes())
            .expect("write stdin");
        let output = child.wait_with_output().expect("wait faber");
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };

    for (code_str, file_arg, raw_source) in [
        (w0005_code, &w0005_file, &w0005_source),
        (w0006_code, &w0006_file, &w0006_source),
    ] {
        let warn_tag = format!("warning[{code_str}]");
        let err_tag = format!("error[{code_str}]");

        // 1. Single-file check, --no-package, and --no-package --lower.
        for extra in [
            vec!["check", "--no-diagnostics"],
            vec!["check", "--no-diagnostics", "--no-package"],
            vec!["check", "--no-diagnostics", "--no-package", "--lower"],
        ] {
            let mut argv = extra.clone();
            argv.push(file_arg);
            let (code, stderr) = faber(&argv);
            assert_eq!(code, Some(0), "{argv:?}:\n{stderr}");
            assert_eq!(
                stderr.matches(&warn_tag).count(),
                1,
                "{argv:?} must emit {warn_tag} once:\n{stderr}"
            );

            let mut deny_argv = extra;
            deny_argv.push("--deny-warnings");
            deny_argv.push(file_arg);
            let (code, stderr) = faber(&deny_argv);
            assert_eq!(code, Some(DATA_ERROR), "{deny_argv:?}:\n{stderr}");
            assert_eq!(
                stderr.matches(&err_tag).count(),
                1,
                "{deny_argv:?} must promote {code_str} to {err_tag} once:\n{stderr}"
            );
        }

        // 2. Stdin check (`faber check -`).
        let (code, stderr) = run_stdin(&["check", "--no-diagnostics", "-"], raw_source);
        assert_eq!(code, Some(0), "stdin check:\n{stderr}");
        assert_eq!(
            stderr.matches(&warn_tag).count(),
            1,
            "stdin check must emit {warn_tag} once:\n{stderr}"
        );

        let (code, stderr) = run_stdin(
            &["check", "--no-diagnostics", "--deny-warnings", "-"],
            raw_source,
        );
        assert_eq!(
            code,
            Some(DATA_ERROR),
            "stdin check --deny-warnings:\n{stderr}"
        );
        assert_eq!(
            stderr.matches(&err_tag).count(),
            1,
            "stdin check --deny-warnings must emit {err_tag} once:\n{stderr}"
        );

        // 3. Parity with `faber doc` and `faber format --stdout`.
        let (code, stderr) = faber(&["doc", "--no-diagnostics", file_arg]);
        assert_eq!(code, Some(0), "doc:\n{stderr}");
        assert_eq!(stderr.matches(&warn_tag).count(), 1, "doc:\n{stderr}");

        let (code, stderr) = faber(&["doc", "--no-diagnostics", "--deny-warnings", file_arg]);
        assert_eq!(code, Some(DATA_ERROR), "doc --deny-warnings:\n{stderr}");
        assert_eq!(
            stderr.matches(&err_tag).count(),
            1,
            "doc --deny-warnings:\n{stderr}"
        );

        #[cfg(feature = "hir-faber")]
        {
            let (code, stderr) = faber(&["format", "--stdout", "--no-diagnostics", file_arg]);
            assert_eq!(code, Some(0), "format --stdout:\n{stderr}");
            assert_eq!(
                stderr.matches(&warn_tag).count(),
                1,
                "format --stdout:\n{stderr}"
            );

            let (code, stderr) = faber(&[
                "format",
                "--stdout",
                "--no-diagnostics",
                "--deny-warnings",
                file_arg,
            ]);
            assert_eq!(
                code,
                Some(DATA_ERROR),
                "format --stdout --deny-warnings:\n{stderr}"
            );
            assert_eq!(
                stderr.matches(&err_tag).count(),
                1,
                "format --stdout --deny-warnings:\n{stderr}"
            );
        }
    }

    // 4. Package check (manifest with declared `[build] target = "clif"`, entry has W0005,
    //    imported module has W0006) surfaces both once without duplication.
    let pkg = dir.path().join("warn_pkg");
    fs::create_dir_all(pkg.join("src")).expect("create pkg src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"warn_pkg\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\ntarget = \"clif\"\n",
    )
    .expect("write pkg manifest");
    fs::write(
        pkg.join("src/main.fab"),
        format!(
            "import from \"./helper\" let helper\n\nmain {{\n    assert helper.n() ≡ 1\n}}\n\n+++ base64 stdout sha256:{}\n{long_b64}\n",
            handroll::sha256_hex(&long_bytes),
        ),
    )
    .expect("write pkg main");
    fs::write(
        pkg.join("src/helper.fab"),
        format!(
            "@ public\nfn n() → signed {{ return 1 }}\n\n+++ base64 stdout sha256:{}\n{}\n",
            handroll::sha256_hex(&big_bytes),
            handroll::base64::encode_wrapped(&big_bytes),
        ),
    )
    .expect("write pkg helper");
    let pkg_arg = pkg.display().to_string();

    let (code, stderr) = faber(&["check", "--no-diagnostics", &pkg_arg]);
    assert_eq!(code, Some(0), "package check:\n{stderr}");
    assert_eq!(
        stderr.matches(&format!("warning[{w0005_code}]")).count(),
        1,
        "package check must emit W0005 once:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(&format!("warning[{w0006_code}]")).count(),
        1,
        "package check must emit W0006 once:\n{stderr}"
    );

    let (code, stderr) = faber(&["check", "--no-diagnostics", "--deny-warnings", &pkg_arg]);
    assert_eq!(
        code,
        Some(DATA_ERROR),
        "package check --deny-warnings:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(&format!("error[{w0005_code}]")).count(),
        1,
        "package check --deny-warnings must emit error[W0005] once:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(&format!("error[{w0006_code}]")).count(),
        1,
        "package check --deny-warnings must emit error[W0006] once:\n{stderr}"
    );

    // 5. Library check (`faber library check --library-home <home> <lib>`).
    let lib_home = dir.path().join("libs");
    let lib_root = lib_home.join("warnlib");
    fs::create_dir_all(lib_root.join("src")).expect("create lib src");
    fs::write(
        lib_root.join("faber.toml"),
        "[package]\nname = \"warnlib\"\nversion = \"0.1.0\"\n\n[library]\nprovider = \"warnlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
    )
    .expect("write lib manifest");
    fs::write(
        lib_root.join("src/a.fab"),
        format!(
            "@ public\nfn a() → signed {{ return 1 }}\n\n+++ base64 stdout sha256:{}\n{long_b64}\n",
            handroll::sha256_hex(&long_bytes),
        ),
    )
    .expect("write lib a");
    fs::write(
        lib_root.join("src/b.fab"),
        format!(
            "@ public\nfn b() → signed {{ return 2 }}\n\n+++ base64 stdout sha256:{}\n{}\n",
            handroll::sha256_hex(&big_bytes),
            handroll::base64::encode_wrapped(&big_bytes),
        ),
    )
    .expect("write lib b");
    let lib_home_arg = lib_home.display().to_string();

    let (code, stderr) = faber(&[
        "library",
        "check",
        "--no-diagnostics",
        "--library-home",
        &lib_home_arg,
        "warnlib",
    ]);
    assert_eq!(code, Some(0), "library check:\n{stderr}");
    assert_eq!(
        stderr.matches(&format!("warning[{w0005_code}]")).count(),
        1,
        "library check must emit W0005 once:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(&format!("warning[{w0006_code}]")).count(),
        1,
        "library check must emit W0006 once:\n{stderr}"
    );

    let (code, stderr) = faber(&[
        "library",
        "check",
        "--no-diagnostics",
        "--deny-warnings",
        "--library-home",
        &lib_home_arg,
        "warnlib",
    ]);
    assert_eq!(
        code,
        Some(DATA_ERROR),
        "library check --deny-warnings:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(&format!("error[{w0005_code}]")).count(),
        1,
        "library check --deny-warnings must emit error[W0005] once:\n{stderr}"
    );
    assert_eq!(
        stderr.matches(&format!("error[{w0006_code}]")).count(),
        1,
        "library check --deny-warnings must emit error[W0006] once:\n{stderr}"
    );
}

#[cfg(feature = "run")]
#[test]
fn check_test_only_file_does_not_execute_it_or_make_it_runnable() {
    let dir = tempfile::tempdir().expect("scratch");
    let path = source(
        dir.path(),
        "only_tests.fab",
        "+++ faber test\ntest \"not run\" { assert false }\n",
    );
    for args in [
        vec!["check", path.as_str()],
        vec!["check", "--no-package", path.as_str()],
    ] {
        let (code, stderr) = faber(&args);
        assert_eq!(code, Some(0), "{stderr}");
        let codes: Vec<_> = stderr
            .lines()
            .filter_map(|line| {
                line.strip_prefix("error[")?
                    .split_once(']')
                    .map(|(code, _)| code)
            })
            .collect();
        assert!(!codes.contains(&"E1740"), "{stderr}");
    }
    let (code, stderr) = faber(&["run", &path]);
    assert_ne!(code, Some(0));
    let codes: Vec<_> = stderr
        .lines()
        .filter_map(|line| {
            line.strip_prefix("error[")?
                .split_once(']')
                .map(|(code, _)| code)
        })
        .collect();
    assert!(codes.contains(&"E1740"), "{stderr}");

    fs::write(&path, "+++ faber test\ntest \"bad\" { missing_name() }\n").unwrap();
    let (code, stderr) = faber(&["check", &path]);
    assert_ne!(code, Some(0));
    let codes: Vec<_> = stderr
        .lines()
        .filter_map(|line| {
            line.strip_prefix("error[")?
                .split_once(']')
                .map(|(code, _)| code)
        })
        .collect();
    assert!(
        codes.contains(&"E0510") || codes.contains(&"E0768"),
        "{stderr}"
    );
}
