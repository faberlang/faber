#![cfg(feature = "hir-fhir")]
//! End-to-end CLI tests for portable HIR workflows in `faber`:
//! - `faber emit --target hir` stdout/`-o` byte parity, cross-CLI canonical parity,
//!   and normal-driver reload + `faber run` without provider source on disk;
//! - `faber emit --target hir --cache` append/replace, preservation of all non-HIR
//!   sections, idempotence, refusal of `-o` and non-authored/broken inputs, and
//!   source-mode `faber debug hir` payload parity;
//! - `faber check --verify-hir` read-only acceptance of exact fresh caches and
//!   deterministic rejection of stale source/import stamps, valid-but-tampered
//!   payloads with matching stamps, missing sections, and failed source analysis.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

fn run_faber(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn faber binary")
}

/// Locate the sibling `radix` binary built in the same target profile, building
/// it into that exact target directory on demand when running `faber` tests in
/// isolation.
fn radix_binary() -> PathBuf {
    let faber_exe = PathBuf::from(env!("CARGO_BIN_EXE_faber-bare"));
    let bin_name = format!("radix{}", std::env::consts::EXE_SUFFIX);
    let sibling = faber_exe.with_file_name(&bin_name);
    if sibling.is_file() {
        return sibling;
    }
    let profile_dir = faber_exe
        .parent()
        .expect("faber binary has a target profile directory");
    let target_dir = profile_dir
        .parent()
        .expect("target profile directory has a target root");
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/faber has workspace root");
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(workspace_root)
        .env("CARGO_TARGET_DIR", target_dir)
        .args([
            "build",
            "--locked",
            "-p",
            "radix-cli",
            "--no-default-features",
            "--features",
            "hir-fhir",
            "--bin",
            "radix",
        ]);
    if profile_dir
        .file_name()
        .is_some_and(|name| name == "release")
    {
        cmd.arg("--release");
    }
    let status = cmd.status().expect("build radix binary for cross-CLI test");
    assert!(
        status.success(),
        "failed to build sibling radix binary for cross-CLI parity test"
    );
    assert!(
        sibling.is_file(),
        "expected built radix binary at {}",
        sibling.display()
    );
    sibling
}

fn run_radix(args: &[&str]) -> Output {
    Command::new(radix_binary())
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn radix binary")
}

#[test]
fn portable_hir_faber_emit_stdout_output_canonical_parity_and_ir_only_run() {
    let dir = tempfile::tempdir().expect("tempdir");
    let helper = dir.path().join("helper.fab");
    let entry = dir.path().join("main.fab");
    let out_file = dir.path().join("out").join("main.ir.fab");

    fs::write(
        &helper,
        "@ public\nfn answer() → signed {\n    return 42\n}\n",
    )
    .expect("write helper");
    let entry_source = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"./helper\" let helper\n",
        "\n",
        "main {\n",
        "    print helper.answer()\n",
        "}\n",
        "\n",
        "+++ faber test\n",
        "test \"not carried into ir-only\" {\n",
        "    assert 1 ≡ 1\n",
        "}\n",
    );
    fs::write(&entry, entry_source).expect("write entry");

    let entry_arg = entry.to_str().expect("utf-8 entry");
    let out_arg = out_file.to_str().expect("utf-8 out");

    let stdout_run = run_faber(&["emit", "--target", "hir", entry_arg]);
    assert!(
        stdout_run.status.success(),
        "faber emit --target hir failed:\n{}",
        String::from_utf8_lossy(&stdout_run.stderr)
    );

    let file_run = run_faber(&["emit", "--target", "hir", entry_arg, "-o", out_arg]);
    assert!(
        file_run.status.success(),
        "faber emit --target hir -o failed:\n{}",
        String::from_utf8_lossy(&file_run.stderr)
    );
    assert!(file_run.stdout.is_empty(), "-o must not write to stdout");

    let file_bytes = fs::read(&out_file).expect("read emitted file");
    assert_eq!(
        stdout_run.stdout, file_bytes,
        "faber emit --target hir stdout and -o must be byte-identical"
    );

    let document = String::from_utf8(file_bytes).expect("UTF-8 portable HIR");
    assert!(document.starts_with("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:"));
    assert!(!document.contains("+++ faber"));

    // Cross-CLI canonical parity: invoke BOTH the actual `faber` and `radix` binaries
    // on the exact same source file (stdout and `-o`) and assert exact byte-for-byte identity.
    let radix_out_file = dir.path().join("out").join("main.radix.ir.fab");
    let radix_out_arg = radix_out_file.to_str().expect("utf-8 radix out");
    let radix_stdout = run_radix(&["emit", "--target", "hir", entry_arg]);
    assert!(
        radix_stdout.status.success(),
        "radix emit --target hir failed:\n{}",
        String::from_utf8_lossy(&radix_stdout.stderr)
    );
    let radix_file_run = run_radix(&["emit", "--target", "hir", entry_arg, "-o", radix_out_arg]);
    assert!(
        radix_file_run.status.success(),
        "radix emit --target hir -o failed:\n{}",
        String::from_utf8_lossy(&radix_file_run.stderr)
    );
    assert!(radix_file_run.stdout.is_empty());
    let radix_file_bytes = fs::read(&radix_out_file).expect("read radix emitted file");
    assert_eq!(
        radix_stdout.stdout, radix_file_bytes,
        "radix stdout and -o must be byte-identical"
    );
    assert_eq!(
        stdout_run.stdout, radix_stdout.stdout,
        "faber emit --target hir and radix emit --target hir must emit byte-identical documents"
    );

    // Delete all authored source files and reload/execute the IR-only artifact through both CLIs.
    fs::remove_file(&helper).expect("remove helper source");
    fs::remove_file(&entry).expect("remove entry source");

    let radix_reload = run_radix(&["check", out_arg]);
    assert!(
        radix_reload.status.success(),
        "radix check failed to reload faber-emitted IR-only .fab:\n{}",
        String::from_utf8_lossy(&radix_reload.stderr)
    );

    let run_ir = run_faber(&["run", out_arg]);
    assert!(
        run_ir.status.success(),
        "faber run failed on emitted IR-only .fab with carried provider:\n{}",
        String::from_utf8_lossy(&run_ir.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run_ir.stdout), "42\n");
}

#[test]
fn portable_hir_cache_append_replace_preserve_sections_idempotence_and_debug_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("dual.fab");
    let original = concat!(
        "+++ toml\r\n",
        "# preserve metadata comment\r\n",
        "locale = \"en\"\r\n",
        "\r\n",
        "+++ faber\r\n",
        "main {\r\n",
        "    let string msg ← \"salve — π\"\r\n",
        "    assert msg ≡ \"salve — π\"\r\n",
        "}\r\n",
        "\r\n",
        "+++ faber test\r\n",
        "test \"keep me\" {\r\n",
        "    assert 1 ≡ 1\r\n",
        "}\r\n",
        "\r\n",
        "+++ text stdout\r\n",
        "salve — π\r\n",
    );
    fs::write(&file, original).expect("write original dual candidate");
    let file_arg = file.to_str().expect("utf-8 path");

    // 1. Explicit append via `--cache`.
    let first = run_faber(&["emit", "--target", "hir", "--cache", file_arg]);
    assert!(
        first.status.success(),
        "first --cache refresh failed:\n{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(first.stdout.is_empty(), "--cache must not print to stdout");

    let after_first = fs::read_to_string(&file).expect("read cached file");
    assert!(
        after_first.starts_with(original),
        "all non-HIR sections, comments, and CRLF endings must be preserved verbatim"
    );
    let split_first =
        radix::module::driver::split_frontmatter(&after_first).expect("cached file splits");
    let hir_first = split_first.hir_section().expect("HIR section appended");
    let first_stamp = hir_first
        .digest
        .expect("freshness stamp written")
        .to_owned();
    let first_payload = hir_first.content.to_owned();

    // 2. Source-mode `faber debug hir` prints the exact canonical S-expression payload (not JSON).
    let debug_run = run_faber(&["debug", "hir", file_arg]);
    assert!(
        debug_run.status.success(),
        "faber debug hir failed:\n{}",
        String::from_utf8_lossy(&debug_run.stderr)
    );
    let debug_stdout = String::from_utf8(debug_run.stdout).expect("UTF-8 debug output");
    assert_eq!(
        debug_stdout, first_payload,
        "source-mode `faber debug hir` must match cached canonical S-expression payload byte-for-byte"
    );

    // 3. Idempotence: refreshing unchanged input produces identical bytes.
    let second = run_faber(&["emit", "--target", "hir", "--cache", file_arg]);
    assert!(
        second.status.success(),
        "second --cache refresh failed:\n{}",
        String::from_utf8_lossy(&second.stderr)
    );
    let after_second = fs::read_to_string(&file).expect("read second cached file");
    assert_eq!(
        after_second, after_first,
        "refreshing unchanged input must be byte-for-byte idempotent"
    );

    // 4. Replacement in place after editing authored source.
    let edited = after_first.replace("salve — π", "ave — τ");
    fs::write(&file, &edited).expect("write edited file");
    let replaced = run_faber(&["emit", "--target", "hir", "--cache", file_arg]);
    assert!(
        replaced.status.success(),
        "replacement --cache refresh failed:\n{}",
        String::from_utf8_lossy(&replaced.stderr)
    );
    let after_replace = fs::read_to_string(&file).expect("read replaced file");
    let split_replace =
        radix::module::driver::split_frontmatter(&after_replace).expect("replaced file splits");
    assert_eq!(
        split_replace.ir_sections().len(),
        1,
        "must replace HIR section in place"
    );
    let hir_replace = split_replace.hir_section().expect("replaced HIR section");
    assert_ne!(
        hir_replace.digest.expect("updated stamp"),
        first_stamp.as_str(),
        "source edit must update the freshness stamp"
    );
    assert!(
        after_replace.contains("# preserve metadata comment\r\n")
            && after_replace.contains("test \"keep me\""),
        "replacement must preserve frontmatter and test sections"
    );

    let verify = run_faber(&["check", "--verify-hir", file_arg]);
    assert!(
        verify.status.success(),
        "check --verify-hir failed after replacement:\n{}",
        String::from_utf8_lossy(&verify.stderr)
    );

    // 5. No-final-newline file: debug output BEFORE `--cache` matches the
    //    post-splice cached payload and debug output AFTER `--cache` byte-for-byte.
    let no_nl = dir.path().join("no_newline.fab");
    fs::write(&no_nl, "main {\n    let signed x ← 1\n    assert x ≡ 1\n}").expect("write no_nl");
    let no_nl_arg = no_nl.to_str().expect("utf-8 no_nl");
    let debug_before = run_faber(&["debug", "hir", no_nl_arg]);
    assert!(
        debug_before.status.success(),
        "debug hir before --cache failed:\n{}",
        String::from_utf8_lossy(&debug_before.stderr)
    );
    let cache_no_nl = run_faber(&["emit", "--target", "hir", "--cache", no_nl_arg]);
    assert!(
        cache_no_nl.status.success(),
        "--cache on no-newline file failed:\n{}",
        String::from_utf8_lossy(&cache_no_nl.stderr)
    );
    let cached_no_nl = fs::read_to_string(&no_nl).expect("read cached no_nl");
    let split_no_nl =
        radix::module::driver::split_frontmatter(&cached_no_nl).expect("split cached no_nl");
    let cached_no_nl_payload = split_no_nl
        .hir_section()
        .expect("HIR section present")
        .content;
    assert_eq!(
        String::from_utf8(debug_before.stdout).expect("UTF-8 debug before"),
        cached_no_nl_payload,
        "debug hir before --cache on a no-newline file must match cached payload byte-for-byte"
    );
    let debug_after = run_faber(&["debug", "hir", no_nl_arg]);
    assert!(debug_after.status.success());
    assert_eq!(
        String::from_utf8(debug_after.stdout).expect("UTF-8 debug after"),
        cached_no_nl_payload,
        "debug hir after --cache on a no-newline file must match cached payload byte-for-byte"
    );
    let verify_no_nl = run_faber(&["check", "--verify-hir", no_nl_arg]);
    assert!(
        verify_no_nl.status.success(),
        "check --verify-hir failed on cached no-newline file:\n{}",
        String::from_utf8_lossy(&verify_no_nl.stderr)
    );
}

#[test]
fn portable_hir_cache_rejects_output_flag_non_authored_and_broken_inputs() {
    let dir = tempfile::tempdir().expect("tempdir");
    let authored = dir.path().join("authored.fab");
    let out_file = dir.path().join("out.fab");
    let ir_only = dir.path().join("ir_only.fab");
    let test_only = dir.path().join("test_only.fab");
    let broken = dir.path().join("broken.fab");

    let authored_src = "main {\n    let signed x ← 7\n    assert x ≡ 7\n}\n";
    fs::write(&authored, authored_src).expect("write authored");

    // Reject `--cache` combined with `-o`.
    let with_output = run_faber(&[
        "emit",
        "--target",
        "hir",
        "--cache",
        authored.to_str().expect("utf-8"),
        "-o",
        out_file.to_str().expect("utf-8"),
    ]);
    assert!(!with_output.status.success(), "--cache must reject -o");
    assert!(
        !out_file.exists(),
        "rejected -o must not create output file"
    );
    assert_eq!(
        fs::read_to_string(&authored).expect("read authored"),
        authored_src,
        "rejected --cache -o must leave input untouched"
    );

    // Reject `--cache` on non-`hir` target.
    let wrong_target = run_faber(&[
        "emit",
        "--target",
        "rust",
        "--cache",
        authored.to_str().expect("utf-8"),
    ]);
    assert!(
        !wrong_target.status.success(),
        "--cache requires --target hir"
    );

    // Create a valid IR-only `.fab`, then verify `--cache` refuses it without modifying it.
    let emitted = run_faber(&[
        "emit",
        "--target",
        "hir",
        authored.to_str().expect("utf-8"),
        "-o",
        ir_only.to_str().expect("utf-8"),
    ]);
    assert!(emitted.status.success());
    let ir_only_before = fs::read_to_string(&ir_only).expect("read ir_only");
    let cache_ir_only = run_faber(&[
        "emit",
        "--target",
        "hir",
        "--cache",
        ir_only.to_str().expect("utf-8"),
    ]);
    assert!(
        !cache_ir_only.status.success(),
        "--cache must reject IR-only input without authored source"
    );
    assert_eq!(
        fs::read_to_string(&ir_only).expect("read ir_only after"),
        ir_only_before
    );

    // Reject test-only `.fab`.
    let test_only_src = "+++ faber test\ntest \"only\" {\n    assert 1 ≡ 1\n}\n";
    fs::write(&test_only, test_only_src).expect("write test_only");
    let cache_test_only = run_faber(&[
        "emit",
        "--target",
        "hir",
        "--cache",
        test_only.to_str().expect("utf-8"),
    ]);
    assert!(
        !cache_test_only.status.success(),
        "--cache must reject test-only input"
    );
    assert_eq!(
        fs::read_to_string(&test_only).expect("read test_only after"),
        test_only_src
    );

    // Reject broken source without rewriting file.
    let broken_src = "main {\n    print missing_value\n}\n";
    fs::write(&broken, broken_src).expect("write broken");
    let cache_broken = run_faber(&[
        "emit",
        "--target",
        "hir",
        "--cache",
        broken.to_str().expect("utf-8"),
    ]);
    assert!(
        !cache_broken.status.success(),
        "--cache must reject broken source"
    );
    assert_eq!(
        fs::read_to_string(&broken).expect("read broken after"),
        broken_src
    );
}

#[test]
fn portable_hir_verify_hir_accepts_fresh_and_rejects_stale_tampered_missing_and_invalid() {
    let dir = tempfile::tempdir().expect("tempdir");
    let helper = dir.path().join("helper.fab");
    let main_file = dir.path().join("main.fab");
    let decoy = dir.path().join("decoy.fab");

    fs::write(
        &helper,
        "@ public\nfn value() → signed {\n    return 10\n}\n",
    )
    .expect("write helper");
    fs::write(
        &main_file,
        "import from \"./helper\" let helper\n\nmain {\n    let signed v ← helper.value()\n    assert v ≻ 0\n}\n",
    )
    .expect("write main");

    let main_arg = main_file.to_str().expect("utf-8 main");

    // 1. Source-only file (missing cache section) must fail verification.
    let missing_cache = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        !missing_cache.status.success(),
        "--verify-hir must reject source-only file missing +++ sexp hir"
    );

    // 2. Refresh cache, then verify fresh cache succeeds read-only.
    let refresh = run_faber(&["emit", "--target", "hir", "--cache", main_arg]);
    assert!(
        refresh.status.success(),
        "refresh failed:\n{}",
        String::from_utf8_lossy(&refresh.stderr)
    );
    let fresh_bytes = fs::read_to_string(&main_file).expect("read fresh dual file");
    let verify_fresh = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        verify_fresh.status.success(),
        "--verify-hir must accept exact fresh cache:\n{}",
        String::from_utf8_lossy(&verify_fresh.stderr)
    );
    assert_eq!(
        fs::read_to_string(&main_file).expect("read after verify"),
        fresh_bytes,
        "--verify-hir must be strictly read-only"
    );

    // 3. Provider body-only edit with unchanged exported interface stays fresh.
    fs::write(
        &helper,
        "@ public\nfn value() → signed {\n    # comment only\n    return 20\n}\n",
    )
    .expect("write body-only helper edit");
    let verify_body_edit = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        verify_body_edit.status.success(),
        "provider body-only edit with unchanged interface must remain fresh:\n{}",
        String::from_utf8_lossy(&verify_body_edit.stderr)
    );

    // 4. Imported exported-interface change must fail verification as stale.
    fs::write(
        &helper,
        "@ public\nfn value() → signed {\n    return 20\n}\n@ public\nfn extra() → signed {\n    return 1\n}\n",
    )
    .expect("write interface-changing helper edit");
    let verify_stale_import = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        !verify_stale_import.status.success(),
        "--verify-hir must reject stale imported-interface stamp"
    );
    assert!(
        String::from_utf8_lossy(&verify_stale_import.stderr).contains("stale"),
        "expected stale diagnostic:\n{}",
        String::from_utf8_lossy(&verify_stale_import.stderr)
    );

    // Restore helper to match fresh_bytes.
    fs::write(
        &helper,
        "@ public\nfn value() → signed {\n    return 10\n}\n",
    )
    .expect("restore helper");

    // 5. Stale source body edit must fail verification.
    let stale_source = fresh_bytes.replace("assert v ≻ 0", "assert v ≻ 1");
    fs::write(&main_file, &stale_source).expect("write stale source");
    let verify_stale_source = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        !verify_stale_source.status.success(),
        "--verify-hir must reject stale source stamp"
    );
    assert_eq!(
        fs::read_to_string(&main_file).expect("read stale source after"),
        stale_source
    );

    // 6. Valid-but-tampered canonical payload WITH the original matching stamp must fail!
    fs::write(
        &decoy,
        "main {\n    let signed x ← 999\n    assert x ≡ 999\n}\n",
    )
    .expect("write decoy");
    let decoy_debug = run_faber(&["debug", "hir", decoy.to_str().expect("utf-8 decoy")]);
    assert!(decoy_debug.status.success());
    let decoy_payload = String::from_utf8(decoy_debug.stdout).expect("UTF-8 decoy payload");
    // Confirm the decoy payload is genuinely valid decodable HIR.
    radix::module::hir::artifact::load_hir_sexp(&decoy_payload)
        .expect("decoy payload must be valid decodable HIR");

    let split_fresh =
        radix::module::driver::split_frontmatter(&fresh_bytes).expect("split fresh dual");
    let original_stamp = split_fresh
        .hir_section()
        .and_then(|section| section.digest)
        .expect("fresh stamp");
    let tampered =
        radix::module::driver::splice_hir_section(&fresh_bytes, original_stamp, &decoy_payload)
            .expect("splice tampered valid payload with original stamp");
    fs::write(&main_file, &tampered).expect("write tampered file");
    let verify_tampered = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        !verify_tampered.status.success(),
        "--verify-hir must fail closed on a valid-but-tampered payload even when the stamp matches"
    );
    assert!(
        String::from_utf8_lossy(&verify_tampered.stderr).contains("differ"),
        "expected payload mismatch diagnostic:\n{}",
        String::from_utf8_lossy(&verify_tampered.stderr)
    );
    assert_eq!(
        fs::read_to_string(&main_file).expect("read tampered after"),
        tampered
    );

    // 7. Missing freshness stamp on `+++ sexp hir` must fail verification.
    let unstamped = fresh_bytes.replace(&format!(" sha256:{original_stamp}"), "");
    fs::write(&main_file, &unstamped).expect("write unstamped dual");
    let verify_unstamped = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        !verify_unstamped.status.success(),
        "--verify-hir must reject unstamped +++ sexp hir"
    );

    // 8. Missing authored source (IR-only `.fab`) must fail verification.
    let ir_only = dir.path().join("ir_only.fab");
    let emit_ir = run_faber(&[
        "emit",
        "--target",
        "hir",
        decoy.to_str().expect("utf-8"),
        "-o",
        ir_only.to_str().expect("utf-8"),
    ]);
    assert!(emit_ir.status.success());
    let verify_ir_only = run_faber(&["check", "--verify-hir", ir_only.to_str().expect("utf-8")]);
    assert!(
        !verify_ir_only.status.success(),
        "--verify-hir must reject IR-only file without authored source"
    );

    // 9. Failed source analysis (broken body with valid HIR cache) must fail verification.
    let broken_dual = fresh_bytes.replace("helper.value()", "unknown_symbol");
    fs::write(&main_file, &broken_dual).expect("write broken dual");
    let verify_broken = run_faber(&["check", "--verify-hir", main_arg]);
    assert!(
        !verify_broken.status.success(),
        "--verify-hir must fail when forced source analysis fails"
    );
}
