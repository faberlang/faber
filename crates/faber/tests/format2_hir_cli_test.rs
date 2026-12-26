#![cfg(feature = "hir-fhir")]
//! End-to-end CLI tests for the explicit `--target hir --hir-format 2` opt-in:
//! - plain/rational golden documents, header/digest shape, representative keyed
//!   records, stdout/`-o` byte parity, repeated-run determinism, and stdin input;
//! - unsupported shapes fail without fallback, stdout/output-file writes, or
//!   cache refreshes;
//! - conflicting options and external plugin dispatch are usage errors before
//!   analysis or stdin; and
//! - legacy 169 and canonical Format 1 outputs keep their pre-change bytes.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const PLAIN_SOURCE: &str =
    include_str!("../../radix-module/tests/fixtures/hir_artifact/format2/plain.fab");
const RATIONAL_SOURCE: &str =
    include_str!("../../radix-module/tests/fixtures/hir_artifact/format2/rational.fab");
const PLAIN_GOLDEN: &str = include_str!("fixtures/format2/plain.format2.golden");
const RATIONAL_GOLDEN: &str = include_str!("fixtures/format2/rational.format2.golden");

// Pre-change SHA-256 digests captured from the origin/main binary before the
// Format 2 CLI opt-in was added. The same fixture basenames reproduce them.
const PLAIN_LEGACY_SHA256: &str =
    "830c15e36f06572dd333f5df597ce279cc64749479216fbe3308217ccd4f41a1";
const RATIONAL_LEGACY_SHA256: &str =
    "cda0c5773e120419ef4f67a4f8cd92aab562cdfe4c7338e5cf5d6dc206180eba";
const PLAIN_CANONICAL1_SHA256: &str =
    "336a6acad874be6a67b40e4d4bbee6edcef69de315a44ad2f16c2029ad1e3bfa";
const RATIONAL_CANONICAL1_SHA256: &str =
    "30e8515b2db8d4eded1bbaf58fd409f9c108cfe76a95cb8d501b66f28831cced";

fn run_faber(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber binary")
}

fn run_faber_with_stdin(args: &[&str], stdin: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber binary");
    child
        .stdin
        .as_mut()
        .expect("piped stdin")
        .write_all(stdin.as_bytes())
        .expect("write stdin");
    child.wait_with_output().expect("wait for faber binary")
}

fn stderr_text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn directory_snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir).expect("read temp directory") {
        let entry = entry.expect("temp directory entry");
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_file() {
            files.insert(name, fs::read(&path).expect("read snapshot file"));
        } else {
            files.insert(format!("{name}/"), Vec::new());
        }
    }
    files
}

fn assert_format2_document_shape(
    document: &str,
    expected_requires: &str,
    representative_snippets: &[&str],
) {
    assert!(
        document.starts_with("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:"),
        "unexpected document header:\n{}",
        document.chars().take(160).collect::<String>()
    );
    let split = radix::module::driver::split_frontmatter(document).expect("frontmatter splits");
    let section = split.hir_section().expect("+++ sexp hir section");
    let digest = section.digest.expect("payload digest");
    assert_eq!(digest.len(), 64, "sha256 digest must be 64 hex characters");
    assert!(
        digest.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "payload digest must be hex: {digest}"
    );
    let payload = section.content;
    assert!(
        payload.starts_with("(\n  hir\n  (format 2 0)\n"),
        "payload must start with a Format 2 envelope:\n{}",
        payload.chars().take(160).collect::<String>()
    );
    assert!(
        payload.contains(expected_requires),
        "missing expected requires row {expected_requires}:\n{}",
        payload.chars().take(200).collect::<String>()
    );
    for snippet in representative_snippets {
        assert!(
            payload.contains(snippet),
            "missing representative record snippet `{snippet}`"
        );
    }
    assert!(
        !document.contains("(artifact"),
        "Format 2 must not emit legacy artifact records"
    );
    assert!(
        !document.contains("(format 1"),
        "Format 2 must not emit Format 1 records"
    );
}

#[test]
fn format2_cli_stdout_output_and_repeated_runs_are_byte_identical_and_match_golden() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plain = dir.path().join("plain.fab");
    let rational = dir.path().join("rational.fab");
    fs::write(&plain, PLAIN_SOURCE).expect("write plain fixture");
    fs::write(&rational, RATIONAL_SOURCE).expect("write rational fixture");

    let plain_arg = plain.to_str().expect("utf-8 plain path");
    let rational_arg = rational.to_str().expect("utf-8 rational path");

    let cases = [
        (
            "plain",
            plain_arg,
            PLAIN_GOLDEN,
            "(requires ())",
            &[
                "(name \"add\")",
                "(name \"sum\")",
                "(kind declaration)",
                "(slot \"sum\")",
                "(def (def hir-synthetic 2))",
                "conversion",
                "binary",
                "add",
            ][..],
        ),
        (
            "rational",
            rational_arg,
            RATIONAL_GOLDEN,
            "(requires (rational-v1))",
            &[
                "(name \"tenth\")",
                "(name \"value\")",
                "(f64-bits 4591870180066957722)",
                "\"0.1\"",
                "float-text",
                "literal",
                "(kind (path (def hir-synthetic 0)))",
            ][..],
        ),
    ];

    for (name, input, golden, requires, snippets) in cases {
        let first = run_faber(&["emit", "--target", "hir", "--hir-format", "2", input]);
        assert!(
            first.status.success(),
            "{name}: Format 2 CLI failed:\n{}",
            stderr_text(&first)
        );
        assert_eq!(
            String::from_utf8(first.stdout.clone()).expect("UTF-8 Format 2 output"),
            golden,
            "{name}: Format 2 output must match the golden fixture"
        );
        assert_format2_document_shape(golden, requires, snippets);

        let second = run_faber(&["emit", "--target", "hir", "--hir-format", "2", input]);
        assert!(second.status.success(), "{name}: repeated run failed");
        assert_eq!(
            first.stdout, second.stdout,
            "{name}: repeated runs must be byte-identical"
        );

        let output_path = dir.path().join(format!("{name}.out.fab"));
        let output_arg = output_path.to_str().expect("utf-8 output path");
        let to_file = run_faber(&[
            "emit",
            "--target",
            "hir",
            "--hir-format",
            "2",
            input,
            "-o",
            output_arg,
        ]);
        assert!(
            to_file.status.success(),
            "{name}: Format 2 -o failed:\n{}",
            stderr_text(&to_file)
        );
        assert!(
            to_file.stdout.is_empty(),
            "{name}: -o must not write to stdout"
        );
        assert_eq!(
            fs::read(&output_path).expect("read Format 2 output"),
            first.stdout,
            "{name}: stdout and -o must be byte-identical"
        );
    }
}

#[test]
fn format2_cli_accepts_stdin_standalone_source() {
    let output = run_faber_with_stdin(
        &["emit", "--target", "hir", "--hir-format", "2", "-"],
        PLAIN_SOURCE,
    );
    assert!(
        output.status.success(),
        "Format 2 stdin emit failed:\n{}",
        stderr_text(&output)
    );
    let document = String::from_utf8(output.stdout).expect("UTF-8 stdin output");
    assert_format2_document_shape(
        &document,
        "(requires ())",
        &["(name \"add\")", "(name \"sum\")", "\"<stdin>\""],
    );
}

#[test]
fn format2_cli_unsupported_shapes_fail_without_fallback_or_writes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cases = [
        (
            "if.fab",
            "fn choose(signed a, signed b) → signed {\n\
             if a ≻ b {\n\
             return a\n\
             }\n\
             return b\n\
             }\n",
            "format 2 at hir/module/items[0]",
            "unsupported expression kind `if`",
        ),
        (
            "struct.fab",
            "class Point {\n\
             let signed x\n\
             }\n\
             fn unused() → signed { return 0 }\n",
            "format 2 at hir/module/items[0]/kind",
            "unsupported item kind `struct`",
        ),
        (
            "console.fab",
            "import from \"norma:console\" let { out }\n\
             fn unused() → signed { return 0 }\n",
            "format 2 at hir/artifact/provider_units",
            "provider_units",
        ),
    ];

    for (name, source, path_fragment, kind_fragment) in cases {
        let input = dir.path().join(name);
        let output_path = dir.path().join(format!("{name}.out.fab"));
        fs::write(&input, source).expect("write unsupported fixture");
        let input_arg = input.to_str().expect("utf-8 input path");
        let output_arg = output_path.to_str().expect("utf-8 output path");
        let before = directory_snapshot(dir.path());

        let stdout_only = run_faber(&["emit", "--target", "hir", "--hir-format", "2", input_arg]);
        assert!(
            !stdout_only.status.success(),
            "{name}: unsupported Format 2 shape must fail"
        );
        assert!(
            stdout_only.stdout.is_empty(),
            "{name}: failed Format 2 emit must print no partial document"
        );
        let stderr = stderr_text(&stdout_only);
        assert!(
            stderr.contains("phase: tool"),
            "{name}: expected tool phase:\n{stderr}"
        );
        assert!(
            stderr.contains(input_arg),
            "{name}: expected file path in diagnostic:\n{stderr}"
        );
        assert!(
            stderr.contains(path_fragment),
            "{name}: expected path diagnostic:\n{stderr}"
        );
        assert!(
            stderr.contains(kind_fragment),
            "{name}: expected unsupported kind:\n{stderr}"
        );
        assert!(
            !stderr.contains("(artifact"),
            "{name}: no legacy fallback:\n{stderr}"
        );
        assert!(
            !stderr.contains("(format 1"),
            "{name}: no Format 1 fallback:\n{stderr}"
        );
        assert_eq!(
            directory_snapshot(dir.path()),
            before,
            "{name}: failed stdout emit must leave input and directory unchanged"
        );

        let with_output = run_faber(&[
            "emit",
            "--target",
            "hir",
            "--hir-format",
            "2",
            input_arg,
            "-o",
            output_arg,
        ]);
        assert!(
            !with_output.status.success(),
            "{name}: unsupported Format 2 -o request must fail"
        );
        assert!(
            with_output.stdout.is_empty(),
            "{name}: failed -o emit must not write stdout"
        );
        assert!(
            !output_path.exists(),
            "{name}: failed -o emit must not create output"
        );
        assert_eq!(fs::read(&input).expect("read input"), source.as_bytes());
        assert_eq!(
            directory_snapshot(dir.path()),
            before,
            "{name}: failed -o emit must leave input and directory unchanged (no cache write)"
        );

        fs::remove_file(&input).expect("remove unsupported fixture");
    }
}

#[test]
fn format2_cli_rejects_conflicting_options_as_usage_errors_before_analysis() {
    let dir = tempfile::tempdir().expect("tempdir");
    let broken = dir.path().join("broken.fab");
    fs::write(&broken, "fn broken(\n").expect("write broken source");
    let broken_arg = broken.to_str().expect("utf-8 broken path");
    let output_path = dir.path().join("conflict.out.fab");
    let output_arg = output_path.to_str().expect("utf-8 output path");
    let before = directory_snapshot(dir.path());

    let cases: &[(&[&str], &str)] = &[
        (
            &["emit", "--target", "hir", "--hir-format", "1", broken_arg],
            "accepts only `2`",
        ),
        (
            &["emit", "--target", "hir", "--hir-format", "3", broken_arg],
            "accepts only `2`",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--cache",
                broken_arg,
            ],
            "cannot be combined with `--cache`",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--internal-hir-canonical",
                broken_arg,
            ],
            "`--internal-hir-canonical`",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--internal-hir-host-float-widen",
                broken_arg,
            ],
            "`--internal-hir-host-float-widen`",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--package",
                broken_arg,
            ],
            "cannot be combined with `--package`",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--format",
                broken_arg,
            ],
            "cannot be combined with",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--linter",
                broken_arg,
            ],
            "cannot be combined with",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--kir-target",
                "cranelift",
                broken_arg,
            ],
            "cannot be combined with",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--threads",
                "2",
                broken_arg,
            ],
            "cannot be combined with",
        ),
        (
            &[
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                "--reflection",
                broken_arg,
            ],
            "cannot be combined with",
        ),
        (
            &["emit", "--target", "air", "--hir-format", "2", broken_arg],
            "only with `emit --target hir`",
        ),
    ];

    for (args, expected) in cases {
        let mut full = args.to_vec();
        full.extend(["-o", output_arg]);
        let output = run_faber(&full);
        assert_eq!(
            output.status.code(),
            Some(faber_cli::exit_status::USAGE),
            "{args:?}: expected usage exit, stderr:\n{}",
            stderr_text(&output)
        );
        assert!(
            output.stdout.is_empty(),
            "{args:?}: usage error must not write stdout"
        );
        assert!(
            !output_path.exists(),
            "{args:?}: usage error must not create output"
        );
        assert!(
            stderr_text(&output).contains(expected),
            "{args:?}: stderr missing `{expected}`:\n{}",
            stderr_text(&output)
        );
        assert_eq!(
            directory_snapshot(dir.path()),
            before,
            "{args:?}: usage error must leave input and directory unchanged"
        );
    }

    let package_dir = dir.path().join("package");
    fs::create_dir(&package_dir).expect("create package dir");
    fs::write(dir.path().join("faber.toml"), "name = \"pkg\"\n").expect("write manifest");
    let package_arg = package_dir.to_str().expect("utf-8 package path");
    let manifest_arg = dir.path().join("faber.toml");
    let manifest_arg = manifest_arg.to_str().expect("utf-8 manifest path");

    for (args, expected) in [
        (
            vec!["emit", "--target", "hir", "--hir-format", "2", package_arg],
            "not a directory or manifest",
        ),
        (
            vec!["emit", "--target", "hir", "--hir-format", "2", manifest_arg],
            "not a directory or manifest",
        ),
        (
            vec![
                "emit",
                "--target",
                "hir",
                "--hir-format",
                "2",
                broken_arg,
                broken_arg,
            ],
            "one standalone source file",
        ),
    ] {
        let output = run_faber(&args);
        assert_eq!(
            output.status.code(),
            Some(faber_cli::exit_status::USAGE),
            "{args:?}: expected usage exit, stderr:\n{}",
            stderr_text(&output)
        );
        assert!(
            output.stdout.is_empty(),
            "{args:?}: usage error must not write stdout"
        );
        assert!(
            stderr_text(&output).contains(expected),
            "{args:?}: stderr missing `{expected}`:\n{}",
            stderr_text(&output)
        );
    }
    assert_eq!(
        fs::read(&broken).expect("read broken input"),
        b"fn broken(\n"
    );
}

#[cfg(unix)]
#[test]
fn format2_cli_external_plugin_dispatch_rejects_selector_before_stdin() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let invoked = dir.path().join("invoked");
    let plugin = dir.path().join("faber-emit-rust");
    fs::write(
        &plugin,
        format!(
            "#!/bin/sh\nprintf 'invoked\\n' > '{}'\nprintf 'partial output\\n'\n",
            invoked.display()
        ),
    )
    .expect("write fake plugin");
    fs::set_permissions(&plugin, fs::Permissions::from_mode(0o755)).expect("chmod fake plugin");

    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(dir.path())
        .env("FABER_BARE_PLUGIN_DIR", dir.path())
        .env("HOME", dir.path())
        .env("PATH", dir.path())
        .args(["emit", "--target", "rust", "--hir-format", "2", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber binary");

    // Keep stdin open: the external route must reject the selector before reading
    // input rather than waiting for an interactive EOF.
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll faber child") {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "external emit waited on stdin instead of rejecting --hir-format"
        );
        std::thread::sleep(Duration::from_millis(20));
    };
    drop(child.stdin.take());
    let output = child.wait_with_output().expect("collect faber output");

    assert_eq!(status.code(), Some(faber_cli::exit_status::USAGE));
    assert!(
        output.stdout.is_empty(),
        "rejected selector must not emit partial output"
    );
    let stderr = stderr_text(&output);
    assert!(
        stderr.contains("--hir-format"),
        "expected selector diagnostic:\n{stderr}"
    );
    assert!(
        stderr.contains("external plugins"),
        "expected external route refusal:\n{stderr}"
    );
    assert!(
        !invoked.exists(),
        "external plugin must never be invoked or read stdin"
    );
}

#[test]
fn legacy_and_canonical_format1_outputs_match_pre_change_bytes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let plain = dir.path().join("plain.fab");
    let rational = dir.path().join("rational.fab");
    fs::write(&plain, PLAIN_SOURCE).expect("write plain fixture");
    fs::write(&rational, RATIONAL_SOURCE).expect("write rational fixture");
    let plain_arg = plain.to_str().expect("utf-8 plain path");
    let rational_arg = rational.to_str().expect("utf-8 rational path");

    for (name, input, legacy_sha, canonical_sha) in [
        (
            "plain",
            plain_arg,
            PLAIN_LEGACY_SHA256,
            PLAIN_CANONICAL1_SHA256,
        ),
        (
            "rational",
            rational_arg,
            RATIONAL_LEGACY_SHA256,
            RATIONAL_CANONICAL1_SHA256,
        ),
    ] {
        let legacy = run_faber(&["emit", "--target", "hir", input]);
        assert!(
            legacy.status.success(),
            "{name}: legacy emit failed:\n{}",
            stderr_text(&legacy)
        );
        assert_eq!(
            handroll::sha256_hex(&legacy.stdout),
            legacy_sha,
            "{name}: default `emit --target hir` output changed from pre-change legacy 169 bytes"
        );
        let legacy_text = String::from_utf8(legacy.stdout).expect("UTF-8 legacy output");
        assert!(
            legacy_text.contains("artifact"),
            "{name}: legacy must keep artifact envelope"
        );
        assert!(
            legacy_text.contains("(header 169 "),
            "{name}: legacy must keep schema 169"
        );

        let canonical = run_faber(&["emit", "--target", "hir", "--internal-hir-canonical", input]);
        assert!(
            canonical.status.success(),
            "{name}: canonical Format 1 emit failed:\n{}",
            stderr_text(&canonical)
        );
        assert_eq!(
            handroll::sha256_hex(&canonical.stdout),
            canonical_sha,
            "{name}: `--internal-hir-canonical` output changed from pre-change Format 1 bytes"
        );
        let canonical_text = String::from_utf8(canonical.stdout).expect("UTF-8 canonical output");
        assert!(
            canonical_text.contains("(format 1)"),
            "{name}: canonical must keep format 1"
        );
        assert!(
            !canonical_text.contains("(format 2 "),
            "{name}: canonical must not switch to Format 2"
        );
    }
}
