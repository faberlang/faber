//! Cargo-built Rust emission coverage for the three leftover #12366 /
//! #12970 corpus cases: each case is prepared to `+++ sexp hir` via `faber`,
//! emitted and built by this crate, then run against its own `+++ text stdout`
//! (and optional `[case.expect]`) record.
//!
//! Skips cleanly when `FABER` / `~/.faber/bin/faber` or the `faber` Rust
//! runtime is unavailable — the same convention as `emit_integration`.

use faber_emit_rust::build::{BuildError, BuildOptions, build_rust_document_with_options};
use faber_emit_rust::document::EmitError;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn find_faber_bin() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FABER") {
        let p = PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".faber/bin/faber");
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/corpus-rust-regression")
        .join(name)
}

fn prepare_hir_from_case(path: &Path) -> Option<String> {
    let faber = find_faber_bin()?;
    // Copy the case outside this crate so `faber` does not walk into the
    // emitter plugin `faber.toml` (unknown `binary` field) and still resolves
    // `console` via the on-disk case path (stdin alone does not).
    let dir = tempfile::tempdir().expect("case tempdir");
    let case = dir
        .path()
        .join(path.file_name().expect("corpus case file name"));
    std::fs::copy(path, &case).expect("copy corpus case");
    let output = Command::new(faber)
        .args(["emit", "--target", "hir"])
        .arg(&case)
        .current_dir(dir.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn faber emit --target hir");
    assert!(
        output.status.success(),
        "faber emit --target hir failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    drop(dir);
    Some(String::from_utf8(output.stdout).expect("UTF-8 HIR document"))
}

struct CaseExpectation {
    stdout: String,
    exit: i32,
    stderr_contains: Option<String>,
}

fn case_expectation(path: &Path) -> CaseExpectation {
    let text = std::fs::read_to_string(path).expect("read corpus case");
    let mut exit = 0;
    let mut stderr_contains = None;
    if let Some(start) = text.find("[case.expect]") {
        let table = &text[start..];
        if let Some(line) = table.lines().find(|line| line.starts_with("exit = ")) {
            exit = line["exit = ".len()..].trim().parse().expect("exit code");
        }
        if let Some(line) = table
            .lines()
            .find(|line| line.starts_with("stderr_contains = "))
        {
            stderr_contains = Some(
                line["stderr_contains = ".len()..]
                    .trim()
                    .trim_matches('"')
                    .to_owned(),
            );
        }
    }
    let stdout = text
        .find("+++ text stdout\n")
        .map(|start| {
            let rest = &text[start + "+++ text stdout\n".len()..];
            rest.find("\n+++ ")
                .map_or(rest, |end| &rest[..end])
                .to_owned()
        })
        .unwrap_or_default();
    CaseExpectation {
        stdout,
        exit,
        stderr_contains,
    }
}

fn emit_and_run(name: &str) -> Option<(String, std::process::Output)> {
    let path = fixture(name);
    let hir = prepare_hir_from_case(&path)?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("case")
        .replace('-', "_");
    let target_dir = tempfile::tempdir().expect("cargo target tempdir");
    let options = BuildOptions {
        crate_name: Some(format!("corpus_{stem}")),
        cargo_target_dir: Some(target_dir.path().to_path_buf()),
        ..BuildOptions::default()
    };
    let built = match build_rust_document_with_options(&hir, &options) {
        Ok(artifact) => artifact,
        Err(BuildError::RuntimeNotFound(_)) => return None,
        Err(BuildError::Emit(EmitError::Codegen(err))) => {
            panic!("{name} must emit Rust: {err:?}")
        }
        Err(err) => panic!("{name} must build emitted Rust: {err}"),
    };
    let dir = tempfile::tempdir().expect("run tempdir");
    let binary = dir.path().join("case");
    {
        let mut file = std::fs::File::create(&binary).expect("create binary");
        file.write_all(&built.bytes).expect("write binary");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&binary).expect("stat").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&binary, perms).expect("chmod");
    }
    let run = Command::new(&binary).output().expect("run binary");
    drop(dir);
    drop(target_dir);
    Some((built.code, run))
}

fn assert_matches_record(name: &str, code: &str, run: std::process::Output) {
    let expected = case_expectation(&fixture(name));
    let stdout = String::from_utf8(run.stdout).expect("UTF-8 stdout");
    let stderr = String::from_utf8(run.stderr).expect("UTF-8 stderr");
    assert_eq!(stdout, expected.stdout, "{name} stdout; stderr:\n{stderr}");
    assert_eq!(
        run.status.code(),
        Some(expected.exit),
        "{name} exit; stderr:\n{stderr}"
    );
    if let Some(needle) = expected.stderr_contains {
        assert!(
            stderr.contains(&needle),
            "{name} stderr must contain {needle:?}: {stderr}"
        );
    }
    assert!(
        !code.contains("compile_error!"),
        "{name} must not emit compile_error!: {code}"
    );
}

#[test]
fn optional_boundaries_preserve_payload_and_checked_indexing() {
    let Some((code, run)) = emit_and_run("optional-boundary.fab") else {
        return;
    };
    assert_matches_record("optional-boundary.fab", &code, run);
}

#[test]
fn optional_element_index_still_traps_when_out_of_bounds() {
    let Some((code, run)) = emit_and_run("optional-index-trap.fab") else {
        return;
    };
    assert_matches_record("optional-index-trap.fab", &code, run);
}

#[test]
fn numeric_conversion_source_compiles_and_preserves_text_parsing() {
    let Some((code, run)) = emit_and_run("numeric-conversion-source.fab") else {
        return;
    };
    assert!(
        !code.contains("l_value.parse::<"),
        "integer values must not be parsed as text: {code}"
    );
    assert!(
        code.contains(".parse::<i64>()"),
        "text must still parse: {code}"
    );
    assert_matches_record("numeric-conversion-source.fab", &code, run);
}

#[test]
fn bare_decimal_conversion_rounds_and_does_not_parse() {
    let Some((code, run)) = emit_and_run("decimal-conversion-source.fab") else {
        return;
    };
    assert!(
        !code.contains(".parse::<i64>()"),
        "decimal must not parse as text: {code}"
    );
    assert_matches_record("decimal-conversion-source.fab", &code, run);
}

/// A mut loop binder rebound inside a value closure gets a closure-private
/// `Cell` (E0594 otherwise); a read-only capture of the same binder stays a
/// plain move copy.
#[test]
fn capture_mut_binder_emits_closure_private_cell_and_matches_stdout() {
    let Some((code, run)) = emit_and_run("capture-mut-binder.fab") else {
        return;
    };
    assert!(
        code.contains("std::cell::Cell::new(l_x)"),
        "the rebinding closure snapshots the binder: {code}"
    );
    assert!(
        code.contains("let l_bump: std::rc::Rc<dyn Fn(i64) -> i64> = std::rc::Rc::new(move |"),
        "the read-only capture stays a plain move: {code}"
    );
    assert_matches_record("capture-mut-binder.fab", &code, run);
}

/// `u64 * u64 → u128` widens natively, and a `u128` BigInt leaf in a wrapping
/// store keeps its native carrier (no Magnus / no wide-int refusal).
#[test]
fn wrapping_product_wide_neighbor_emits_native_u128_and_matches_stdout() {
    let Some((code, run)) = emit_and_run("wrapping-product-wide-neighbor.fab") else {
        return;
    };
    assert!(
        code.contains("((l_a as u128) * (l_b as u128))")
            || code.contains("(l_a as u128) * (l_b as u128)"),
        "the widened product is a native u128 multiply: {code}"
    );
    assert!(
        code.contains("18446744073709551616_u128"),
        "the u128 BigInt leaf stays a native literal: {code}"
    );
    assert_matches_record("wrapping-product-wide-neighbor.fab", &code, run);
}

/// Call-site extents over optional tensor arguments unwrap with `as_ref` and
/// pair an `is_some()` guard so absent arguments skip the boundary check.
#[test]
fn optional_tensor_boundary_emits_option_aware_extents_and_matches_stdout() {
    let Some((code, run)) = emit_and_run("optional-tensor-boundary.fab") else {
        return;
    };
    assert!(
        code.contains(".as_ref().and_then(|tensor| tensor.magnitudines()"),
        "optional tensor extents unwrap before magnitudines: {code}"
    );
    assert!(
        code.contains(".is_some()"),
        "absent optional arguments guard the relation: {code}"
    );
    assert_matches_record("optional-tensor-boundary.fab", &code, run);
}

/// Forwarding a mutable receiver lends its referent, while a local value is
/// borrowed directly. Both calls must update the original counter.
#[test]
fn mutable_self_forward_reborrows_and_matches_stdout() {
    let Some((code, run)) = emit_and_run("mutable-self-forward.fab") else {
        return;
    };
    assert!(code.contains("bump(&mut *self)"), "{code}");
    assert!(code.contains("bump(&mut l_counter)"), "{code}");
    assert_matches_record("mutable-self-forward.fab", &code, run);
}
