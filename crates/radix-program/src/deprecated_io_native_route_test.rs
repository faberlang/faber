//! The real `faber build --no-package` command route for a standalone file that uses the
//! rewritten compatibility I/O: an ambient manifest does not select the roots, a required
//! operand is not demanded at build time, and the emitted object's entry binds process argv.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use radix_module::codegen::Target;
use radix_module::driver::DeviceMode;
use radix_module::services::{BuildCommand, DiagnosticMode};

use crate::test_support::test_temp_dir;

/// Input and output directory for the child process that runs the real build command.
const CHILD_INPUT: &str = "FABER_DEPRECATED_IO_NATIVE_ROUTE_INPUT";
const CHILD_OUT: &str = "FABER_DEPRECATED_IO_NATIVE_ROUTE_OUT";

const CHILD_TEST: &str =
    "deprecated_io_native_route_test::deprecated_io_rewrite_native_build_route_child";

const REQUIRED_OPERAND: &str = r#"@ cli "tool"
@ option name short "n" long "name" type string
@ option { binding = code, long = "code", type = int, coalesce = 0 }
@ operand string input
@ operand rest signed counts
main args args exit args.code {
  print args.input
  print args.name coalesce "none"
  print args.counts
}
"#;

/// An ambient package beside the input: its manifest names a different entry program and
/// denies the compatibility I/O diagnostic, so a route that consulted it would fail.
const AMBIENT_MANIFEST: &str = concat!(
    "[package]\n",
    "name = \"ambient\"\n",
    "version = \"0.1.0\"\n",
    "edition = \"balbus\"\n",
    "\n",
    "[paths]\n",
    "source = \".\"\n",
    "entry = \"other.fab\"\n",
    "\n",
    "[diagnostics]\n",
    "W0064 = \"deny\"\n",
);

const MANIFEST_ROOT: &str = "main { print \"manifest root\" }\n";

/// A declaration the native entry cannot serve: an integer option with a text default.
const INVALID_DECLARATION: &str = r#"@ cli "tool"
@ option count long "count" type signed coalesce "bad"
main args args {
  print args.count
}
"#;

/// Child half of the command-route tests: run `faber build --no-package` to completion.
///
/// The parent sets the environment; an ordinary run of this test without it does nothing.
#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_native_build_route_child() {
    let (Some(input), Some(out)) = (std::env::var_os(CHILD_INPUT), std::env::var_os(CHILD_OUT))
    else {
        return;
    };
    faber_cli::package::cmd_build(
        BuildCommand {
            device_mode: DeviceMode::Explicit,
            input: PathBuf::from(input).display().to_string(),
            out_dir: PathBuf::from(out),
            out_dir_explicit: true,
            package: false,
            release: false,
            threads: None,
            target: Target::MirClif,
            target_explicit: true,
            diagnostic_policy: Default::default(),
            locale: None,
            diagnostics_locale: None,
            diagnostic_mode: DiagnosticMode::Normal,
            linker: None,
        },
        false,
        false,
        false,
        false,
        true,
        None,
    );
}

/// Run the real build command in a child process, with an ambient package beside the input.
#[cfg(feature = "mir-clif")]
fn build_no_package(dir: &Path, name: &str, source: &str) -> (Output, PathBuf) {
    fs::write(dir.join(name), source).unwrap();
    fs::write(dir.join("faber.toml"), AMBIENT_MANIFEST).unwrap();
    fs::write(dir.join("other.fab"), MANIFEST_ROOT).unwrap();
    let out = dir.join("out");
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", CHILD_TEST, "--nocapture"])
        .env(CHILD_INPUT, dir.join(name))
        .env(CHILD_OUT, &out)
        // Keep the embedded Norma materialization inside this test's directory.
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    (output, out)
}

#[cfg(feature = "mir-clif")]
fn render(output: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// `build --no-package` leaves the ambient manifest unread, so its `[diagnostics]` denial of
/// W0064 does not apply, compiles the named file without build-time operands, and writes an
/// object whose entry binds the operand from process argv at launch.
#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_native_build_route_binds_runtime_operands() {
    let dir = test_temp_dir("compat-console-native-route");
    let (output, out) = build_no_package(dir.path(), "main.fab", REQUIRED_OPERAND);
    let (stdout, stderr) = render(&output);
    // Warnings, not the manifest's denied errors, reported against the caller's file rather than
    // the staged copy; no operand is demanded or bound early.
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        stderr.contains("info[W0064]") && stderr.contains("main.fab:7"),
        "status {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        !stderr.contains("error[") && !stderr.contains("compilation failed"),
        "status {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    assert!(
        !stderr.contains("faber-build-single-"),
        "status {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    assert!(
        !stdout.contains("manifest root"),
        "status {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    let object = out.join("main.o");
    let bytes = fs::read(&object).unwrap_or_else(|error| {
        panic!(
            "no object at {}: status {:?}\nstdout: {stdout}\nstderr: {stderr}",
            object.display(),
            output.status
        )
    });
    assert!(!bytes.is_empty());
    // A faber carrying the embedded runtime archive links here and prints the executable;
    // this test's faber does not, so link the very same object against the Cargo-built runtime.
    let executable = if output.status.success() {
        stdout
            .lines()
            .find(|line| line.starts_with(&out.display().to_string()))
            .map_or_else(
                || panic!("stdout: {stdout}\nstderr: {stderr}"),
                PathBuf::from,
            )
    } else {
        assert!(
            stderr.contains("carries no clif runtime"),
            "status {:?}\nstdout: {stdout}\nstderr: {stderr}",
            output.status
        );
        crate::deprecated_io_rewrite_test::link_native_clif_test_object(dir.path(), &bytes)
    };
    for (args, expected, status) in [
        (&["Ada"][..], "Ada\nnone\n[]\n", 0),
        (
            &["--name=λ:猫", "--code=7", "--", "-Grace", "-3", "2"],
            "-Grace\nλ:猫\n[-3, 2]\n",
            7,
        ),
        (&["Lin", "-n", "last", "1"], "Lin\nlast\n[1]\n", 0),
    ] {
        let run = Command::new(&executable).args(args).output().unwrap();
        assert_eq!(run.status.code(), Some(status), "{args:?}: {run:?}");
        assert_eq!(run.stdout, expected.as_bytes(), "{args:?}");
        assert!(run.stderr.is_empty(), "{args:?}: {run:?}");
    }
}

/// `build --no-package` still rejects a declaration the native entry cannot serve, before
/// any object is written.
#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_native_build_route_rejects_invalid_declaration() {
    let dir = test_temp_dir("compat-console-native-route-invalid");
    let (output, out) = build_no_package(dir.path(), "bad.fab", INVALID_DECLARATION);
    let (stdout, stderr) = render(&output);
    assert!(
        !output.status.success(),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(
        !stdout
            .lines()
            .any(|line| line.starts_with(&out.display().to_string())),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        stderr.contains("E1741") && stderr.contains("compilation failed"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("bad.fab")
            && stderr.contains("CLI options beyond root boolean flags and scalar values"),
        "stderr: {stderr}"
    );
    assert!(!out.join("bad.o").exists(), "{out:?}");
}
