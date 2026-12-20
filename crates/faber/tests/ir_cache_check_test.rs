//! End-to-end differential CLI tests for opt-in `FABER_IR_CACHE=1` package `faber check` (`#604`).
//!
//! Compares `FABER_IR_CACHE=1` against `--no-ir-cache` byte-for-byte on stdout, stderr, and exit
//! codes with zero emitter plugins on `PATH`.
#![cfg(all(unix, feature = "hir-fhir"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";

fn faber_cmd(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    // Empty plugin environment: no `faber-emit-*` binary exists anywhere on PATH.
    cmd.env("HOME", home);
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd.env_remove(IR_CACHE_ENV);
    cmd.env_remove(IR_CACHE_BYPASS_ENV);
    cmd
}

fn run_check(
    home: &Path,
    extra_args: &[&str],
    pkg: &Path,
    use_cache: bool,
    bypass_env: bool,
    counts_path: Option<&Path>,
) -> (Output, Option<serde_json::Value>) {
    let mut cmd = faber_cmd(home);
    if use_cache {
        cmd.env(IR_CACHE_ENV, "1");
    }
    if bypass_env {
        cmd.env(IR_CACHE_BYPASS_ENV, "1");
    }
    if let Some(counts) = counts_path {
        cmd.env(PHASE_COUNTS_ENV, counts);
    }
    cmd.arg("check").args(extra_args).arg(pkg);
    let output = cmd.output().unwrap();
    let counts = counts_path
        .filter(|path| path.is_file())
        .map(|path| serde_json::from_slice(&fs::read(path).unwrap()).unwrap());
    (output, counts)
}

fn assert_output_matches(actual: &Output, expected: &Output, context: &str) {
    assert_eq!(
        actual.status.code(),
        expected.status.code(),
        "{context}: exit code mismatch\nactual stderr:\n{}\nexpected stderr:\n{}",
        String::from_utf8_lossy(&actual.stderr),
        String::from_utf8_lossy(&expected.stderr),
    );
    assert_eq!(
        actual.stdout,
        expected.stdout,
        "{context}: stdout mismatch\nactual:\n{}\nexpected:\n{}",
        String::from_utf8_lossy(&actual.stdout),
        String::from_utf8_lossy(&expected.stdout),
    );
    assert_eq!(
        actual.stderr,
        expected.stderr,
        "{context}: stderr mismatch\nactual:\n{}\nexpected:\n{}",
        String::from_utf8_lossy(&actual.stderr),
        String::from_utf8_lossy(&expected.stderr),
    );
}

fn assert_no_plugin_activity(counts: &serde_json::Value) {
    assert_eq!(counts["plugin"]["launches"], 0);
    assert_eq!(counts["plugin"]["capability_probes"], 0);
}

fn check_cache_dir(pkg: &Path) -> PathBuf {
    pkg.join("target/faber/ir/v2")
}

fn write_diamond_package(root: &Path, base_val: i64, main_offset: i64) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond-check\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        src.join("shared.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int {{\n  return {base_val}\n}}\n"
        ),
    )
    .unwrap();
    fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n\
         @ public\nfn left_val() → int {\n  return shared.base() + 1\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n\
         @ public\nfn right_val() → int {\n  return shared.base() + 3\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n\
             import from \"./left\" let left\n\
             import from \"./right\" let right\n\
             main {{\n  let int ? ← left.left_val() + right.right_val() + {main_offset}\n}}\n"
        ),
    )
    .unwrap();
}

fn write_warning_diamond_package(root: &Path, main_offset: i64, shared_has_warning: bool) {
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"warn-check\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [check]\ncomplexity-budget = 0\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    let shared_body = if shared_has_warning {
        "if n ≻ 0 { return n + 1 }\n  if n ≺ 0 { return n - 1 }\n  return 2"
    } else {
        "return n + 2"
    };
    fs::write(
        src.join("shared.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base(int n) → int {{\n  {shared_body}\n}}\n"
        ),
    )
    .unwrap();
    fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n\
         @ public\nfn left_val() → int {\n  return shared.base(2) + 1\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n\
         @ public\nfn right_val() → int {\n  return shared.base(3) + 3\n}\n",
    )
    .unwrap();
    fs::write(
        src.join("main.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n\
             import from \"./left\" let left\n\
             import from \"./right\" let right\n\
             main {{\n  let int ? ← left.left_val() + right.right_val() + {main_offset}\n}}\n"
        ),
    )
    .unwrap();
}

fn find_first_blob_file(blobs_dir: &Path) -> PathBuf {
    let mut stack = vec![blobs_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                return path;
            }
        }
    }
    panic!("no blob files found under {}", blobs_dir.display());
}

#[test]
fn check_ir_cache_warm_noop_leaf_edits_revert_and_corrupt_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let pkg = dir.path().join("pkg");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&counts_dir).unwrap();
    write_diamond_package(&pkg, 2, 0);

    // Reference clean run without cache.
    let (clean, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    assert_eq!(clean.status.code(), Some(0));
    assert!(!check_cache_dir(&pkg).exists());

    // 1. Cold opt-in run populates `target/faber/ir/v2/heads/check.json` without touching build/emit heads.
    let c1 = counts_dir.join("cold.json");
    let (cold, cold_counts) = run_check(&home, &[], &pkg, true, false, Some(&c1));
    let cold_counts = cold_counts.expect("cold phase counts");
    assert_output_matches(&cold, &clean, "cold");
    assert_no_plugin_activity(&cold_counts);
    assert_eq!(cold_counts["preflight"]["modules_analyzed"], 4);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert!(check_cache_dir(&pkg).join("heads/check.json").is_file());
    assert!(!check_cache_dir(&pkg).join("check").exists());
    assert!(!check_cache_dir(&pkg).join("heads/wasm-build.json").exists());
    assert!(!check_cache_dir(&pkg).join("heads/wasm-emit.json").exists());

    // 2. Warm no-op achieves 0 module analyses and exact hit.
    let c2 = counts_dir.join("warm.json");
    let (warm, warm_counts) = run_check(&home, &[], &pkg, true, false, Some(&c2));
    let warm_counts = warm_counts.expect("warm phase counts");
    assert_output_matches(&warm, &clean, "warm no-op");
    assert_no_plugin_activity(&warm_counts);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);

    // 3. Edit leaf provider body (`shared.fab`): F2 summary-skip analyzes only 1/4 modules.
    write_diamond_package(&pkg, 42, 0);
    let (clean_edit1, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    let c3 = counts_dir.join("edit_provider.json");
    let (edit1, edit1_counts) = run_check(&home, &[], &pkg, true, false, Some(&c3));
    let edit1_counts = edit1_counts.expect("edit provider phase counts");
    assert_output_matches(&edit1, &clean_edit1, "provider leaf body edit");
    assert_no_plugin_activity(&edit1_counts);
    assert_eq!(edit1_counts["preflight"]["modules_analyzed"], 1);
    assert_eq!(edit1_counts["preflight"]["modules_skipped_frontend"], 3);
    assert_eq!(edit1_counts["ir_cache"]["generations_published"], 1);

    // 4. Subsequent no-op hits exact cache again with 0 analyses.
    let c4 = counts_dir.join("warm_after_edit1.json");
    let (warm2, warm2_counts) = run_check(&home, &[], &pkg, true, false, Some(&c4));
    let warm2_counts = warm2_counts.expect("warm after edit1 counts");
    assert_output_matches(&warm2, &clean_edit1, "warm after provider edit");
    assert_no_plugin_activity(&warm2_counts);
    assert_eq!(warm2_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm2_counts["ir_cache"]["exact_hits"], 1);

    // 5. Edit entry caller body (`main.fab`): F6 lazy reload analyzes only 1/4 modules.
    write_diamond_package(&pkg, 42, 7);
    let (clean_edit2, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    let c5 = counts_dir.join("edit_caller.json");
    let (edit2, edit2_counts) = run_check(&home, &[], &pkg, true, false, Some(&c5));
    let edit2_counts = edit2_counts.expect("edit caller phase counts");
    assert_output_matches(&edit2, &clean_edit2, "caller leaf body edit");
    assert_no_plugin_activity(&edit2_counts);
    assert_eq!(edit2_counts["preflight"]["modules_analyzed"], 1);
    assert!(
        edit2_counts["preflight"]["modules_reloaded_lazy"]
            .as_u64()
            .unwrap()
            >= 1,
        "expected lazy reload on caller edit: {edit2_counts}"
    );
    assert_eq!(edit2_counts["ir_cache"]["generations_published"], 1);

    // 6. Revert to original sources, confirm exact match and subsequent 0-analysis warm hit.
    write_diamond_package(&pkg, 2, 0);
    let c6 = counts_dir.join("revert.json");
    let (revert, revert_counts) = run_check(&home, &[], &pkg, true, false, Some(&c6));
    let revert_counts = revert_counts.expect("revert counts");
    assert_output_matches(&revert, &clean, "revert");
    assert_no_plugin_activity(&revert_counts);
    let c7 = counts_dir.join("warm_after_revert.json");
    let (warm3, warm3_counts) = run_check(&home, &[], &pkg, true, false, Some(&c7));
    let warm3_counts = warm3_counts.expect("warm after revert counts");
    assert_output_matches(&warm3, &clean, "warm after revert");
    assert_eq!(warm3_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm3_counts["ir_cache"]["exact_hits"], 1);

    // 7. Corrupt a persisted blob and verify fail-closed fallback produces identical output.
    let blob = find_first_blob_file(&check_cache_dir(&pkg).join("blobs"));
    fs::write(&blob, b"corrupt-cache-blob").unwrap();
    let c8 = counts_dir.join("corrupt.json");
    let (corrupt, corrupt_counts) = run_check(&home, &[], &pkg, true, false, Some(&c8));
    let corrupt_counts = corrupt_counts.expect("corrupt counts");
    assert_output_matches(&corrupt, &clean, "corrupt blob recovery");
    assert_no_plugin_activity(&corrupt_counts);
}

#[test]
fn check_ir_cache_warnings_locales_deny_warnings_and_errors_match_clean_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let pkg = dir.path().join("pkg");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&counts_dir).unwrap();
    write_warning_diamond_package(&pkg, 0, true);

    let (clean_expanded, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    assert_eq!(clean_expanded.status.code(), Some(0));
    let clean_stderr = String::from_utf8_lossy(&clean_expanded.stderr);
    assert!(
        clean_stderr.contains("W0046"),
        "expected W0046 in:\n{clean_stderr}"
    );

    let (clean_compact, _) = run_check(
        &home,
        &["--no-ir-cache", "--no-diagnostics"],
        &pkg,
        true,
        false,
        None,
    );
    assert_eq!(clean_compact.status.code(), Some(0));

    let (clean_la, _) = run_check(
        &home,
        &["--no-ir-cache", "--diagnostics-locale", "la"],
        &pkg,
        true,
        false,
        None,
    );
    assert_eq!(clean_la.status.code(), Some(0));
    assert_ne!(clean_la.stderr, clean_expanded.stderr);

    let (clean_deny, _) = run_check(
        &home,
        &["--no-ir-cache", "--deny-warnings"],
        &pkg,
        true,
        false,
        None,
    );
    assert_eq!(clean_deny.status.code(), Some(65));

    // Cold warning-bearing publish.
    let c1 = counts_dir.join("warn_cold.json");
    let (cold, cold_counts) = run_check(&home, &[], &pkg, true, false, Some(&c1));
    let cold_counts = cold_counts.expect("warn cold counts");
    assert_output_matches(&cold, &clean_expanded, "warn cold expanded");
    assert_no_plugin_activity(&cold_counts);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);

    // Warm expanded replay (0 analyses).
    let c2 = counts_dir.join("warn_warm.json");
    let (warm, warm_counts) = run_check(&home, &[], &pkg, true, false, Some(&c2));
    let warm_counts = warm_counts.expect("warn warm counts");
    assert_output_matches(&warm, &clean_expanded, "warn warm expanded");
    assert_no_plugin_activity(&warm_counts);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);

    // Warm compact (`--no-diagnostics`) replay (0 analyses).
    let c3 = counts_dir.join("warn_compact.json");
    let (compact, compact_counts) =
        run_check(&home, &["--no-diagnostics"], &pkg, true, false, Some(&c3));
    let compact_counts = compact_counts.expect("warn compact counts");
    assert_output_matches(&compact, &clean_compact, "warn warm compact");
    assert_eq!(compact_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(compact_counts["ir_cache"]["exact_hits"], 1);

    // Warm `--diagnostics-locale la` re-renders fresh localized warnings with 0 analyses.
    let c4 = counts_dir.join("warn_la.json");
    let (warm_la, la_counts) = run_check(
        &home,
        &["--diagnostics-locale", "la"],
        &pkg,
        true,
        false,
        Some(&c4),
    );
    let la_counts = la_counts.expect("warn la counts");
    assert_output_matches(&warm_la, &clean_la, "warn warm diagnostics-locale la");
    assert_eq!(la_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(la_counts["ir_cache"]["exact_hits"], 1);

    // `--deny-warnings` misses on policy mismatch, exits 65 identically, and preserves prior cache.
    let c5 = counts_dir.join("warn_deny.json");
    let (deny, deny_counts) = run_check(&home, &["--deny-warnings"], &pkg, true, false, Some(&c5));
    let deny_counts = deny_counts.expect("warn deny counts");
    assert_output_matches(&deny, &clean_deny, "warn deny-warnings");
    assert_eq!(deny_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(deny_counts["ir_cache"]["generations_published"], 0);

    // Prior warning-bearing generation is still intact and hits with 0 analyses.
    let c6 = counts_dir.join("warn_still_warm.json");
    let (still_warm, still_warm_counts) = run_check(&home, &[], &pkg, true, false, Some(&c6));
    let still_warm_counts = still_warm_counts.expect("warn still warm counts");
    assert_output_matches(&still_warm, &clean_expanded, "warn still warm");
    assert_eq!(still_warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(still_warm_counts["ir_cache"]["exact_hits"], 1);

    // Clean leaf edit (`main.fab`) on a warning-bearing baseline: F5 lazy reload fails closed on
    // `warning_free == false` providers, falls back cleanly, and matches `--no-ir-cache` byte-for-byte.
    write_warning_diamond_package(&pkg, 5, true);
    let (clean_leaf, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    let c7 = counts_dir.join("warn_leaf_edit.json");
    let (leaf_edit, leaf_counts) = run_check(&home, &[], &pkg, true, false, Some(&c7));
    let leaf_counts = leaf_counts.expect("warn leaf edit counts");
    assert_output_matches(&leaf_edit, &clean_leaf, "warn leaf edit");
    assert_no_plugin_activity(&leaf_counts);
    assert!(
        leaf_counts["ir_cache"]["last_frontend_skip_reason"]
            .as_str()
            .is_some_and(|r| r.contains("warning_free is false")),
        "expected fail-closed warning_free refusal on lazy reload: {leaf_counts}"
    );
    let c7b = counts_dir.join("warn_leaf_warm.json");
    let (leaf_warm, leaf_warm_counts) = run_check(&home, &[], &pkg, true, false, Some(&c7b));
    let leaf_warm_counts = leaf_warm_counts.expect("warn leaf warm counts");
    assert_output_matches(&leaf_warm, &clean_leaf, "warn leaf warm");
    assert_eq!(leaf_warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(leaf_warm_counts["ir_cache"]["exact_hits"], 1);

    // Error-bearing package exits 65 identically and does not overwrite valid generation.
    let src = pkg.join("src");
    fs::write(
        src.join("shared.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base(int n) → int {\n  return \"not-an-int\"\n}\n",
    )
    .unwrap();
    let (clean_err, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    assert_eq!(clean_err.status.code(), Some(65));
    let c8 = counts_dir.join("error_run.json");
    let (cached_err, err_counts) = run_check(&home, &[], &pkg, true, false, Some(&c8));
    let err_counts = err_counts.expect("error counts");
    assert_output_matches(&cached_err, &clean_err, "error package");
    assert_eq!(err_counts["ir_cache"]["generations_published"], 0);
}

#[test]
fn check_ir_cache_respects_source_locale_switch() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let pkg = dir.path().join("pkg_la");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&counts_dir).unwrap();
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"latin-check\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    fs::write(
        pkg.join("src/helper.fab"),
        "@ publica\nfunctio valor() → numerus { redde 7 }\n",
    )
    .unwrap();
    fs::write(
        pkg.join("src/main.fab"),
        "importa ex \"./helper\" sit helper\nincipit { }\n",
    )
    .unwrap();

    let (clean_la, _) = run_check(
        &home,
        &["--no-ir-cache", "--locale", "la"],
        &pkg,
        true,
        false,
        None,
    );
    assert_eq!(
        clean_la.status.code(),
        Some(0),
        "clean --locale la failed:\n{}",
        String::from_utf8_lossy(&clean_la.stderr)
    );

    let c1 = counts_dir.join("la_cold.json");
    let (cold_la, cold_counts) =
        run_check(&home, &["--locale", "la"], &pkg, true, false, Some(&c1));
    let cold_counts = cold_counts.expect("la cold counts");
    assert_output_matches(&cold_la, &clean_la, "latin cold");
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);

    let c2 = counts_dir.join("la_warm.json");
    let (warm_la, warm_counts) =
        run_check(&home, &["--locale", "la"], &pkg, true, false, Some(&c2));
    let warm_counts = warm_counts.expect("la warm counts");
    assert_output_matches(&warm_la, &clean_la, "latin warm");
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);

    // Switching `--locale en` must NOT hit the Latin cache.
    let (clean_en, _) = run_check(
        &home,
        &["--no-ir-cache", "--locale", "en"],
        &pkg,
        true,
        false,
        None,
    );
    assert_eq!(clean_en.status.code(), Some(65));
    let c3 = counts_dir.join("en_miss.json");
    let (cached_en, en_counts) =
        run_check(&home, &["--locale", "en"], &pkg, true, false, Some(&c3));
    let en_counts = en_counts.expect("en miss counts");
    assert_output_matches(&cached_en, &clean_en, "locale switch en");
    assert_eq!(en_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(en_counts["ir_cache"]["generations_published"], 0);
}

#[test]
fn check_ir_cache_exclusions_bypass_standalone_stdin_lower_and_library() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let pkg = dir.path().join("pkg");
    let lib_home = dir.path().join("libs");
    let lib_pkg = lib_home.join("demo");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(lib_pkg.join("src")).unwrap();
    write_diamond_package(&pkg, 2, 0);

    // 1. Default without `FABER_IR_CACHE` creates no cache.
    let (default_out, _) = run_check(&home, &[], &pkg, false, false, None);
    assert_eq!(default_out.status.code(), Some(0));
    assert!(!check_cache_dir(&pkg).exists());

    // 2. `--no-ir-cache` bypasses even when `FABER_IR_CACHE=1`.
    let counts_bypass = dir.path().join("bypass.json");
    let (no_cache_out, no_cache_counts) = run_check(
        &home,
        &["--no-ir-cache"],
        &pkg,
        true,
        false,
        Some(&counts_bypass),
    );
    assert_eq!(no_cache_out.status.code(), Some(0));
    assert!(!check_cache_dir(&pkg).exists());
    assert_eq!(no_cache_counts.unwrap()["ir_cache"]["exact_hits"], 0);

    // 3. `FABER_IR_CACHE_BYPASS=1` bypasses even when `FABER_IR_CACHE=1`.
    let counts_env_bypass = dir.path().join("env_bypass.json");
    let (env_bypass_out, env_bypass_counts) =
        run_check(&home, &[], &pkg, true, true, Some(&counts_env_bypass));
    assert_eq!(env_bypass_out.status.code(), Some(0));
    assert!(!check_cache_dir(&pkg).exists());
    assert_eq!(env_bypass_counts.unwrap()["ir_cache"]["exact_hits"], 0);

    // 4. `--lower` stays uncached.
    let (lower_out, _) = run_check(&home, &["--lower"], &pkg, true, false, None);
    assert_eq!(lower_out.status.code(), Some(0));
    assert!(!check_cache_dir(&pkg).exists());

    // 5. Standalone file stays uncached.
    let standalone_dir = dir.path().join("standalone");
    fs::create_dir_all(&standalone_dir).unwrap();
    let standalone_file = standalone_dir.join("solo.fab");
    fs::write(&standalone_file, "+++\nlocale = \"en\"\n+++\nmain {}\n").unwrap();
    let (solo_out, _) = run_check(&home, &[], &standalone_file, true, false, None);
    assert_eq!(solo_out.status.code(), Some(0));
    assert!(!standalone_dir.join("target").exists());

    // 6. Stdin stays uncached.
    let mut stdin_cmd = faber_cmd(&home);
    stdin_cmd
        .env(IR_CACHE_ENV, "1")
        .args(["check", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = stdin_cmd.spawn().unwrap();
    use std::io::Write;
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"+++\nlocale = \"en\"\n+++\nmain {}\n")
        .unwrap();
    let stdin_out = child.wait_with_output().unwrap();
    assert_eq!(stdin_out.status.code(), Some(0));

    // 7. `faber library check` stays uncached.
    fs::write(
        lib_pkg.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n\
         [library]\nprovider = \"demo\"\n\n\
         [paths]\nsource = \"src\"\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"clif\"]\n",
    )
    .unwrap();
    fs::write(
        lib_pkg.join("src/math.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn one() → int { return 1 }\n",
    )
    .unwrap();
    let lib_out = faber_cmd(&home)
        .env(IR_CACHE_ENV, "1")
        .args(["library", "check", "--library-home"])
        .arg(&lib_home)
        .arg("demo")
        .output()
        .unwrap();
    assert_eq!(
        lib_out.status.code(),
        Some(0),
        "library check failed:\n{}",
        String::from_utf8_lossy(&lib_out.stderr)
    );
    assert!(!lib_pkg.join("target").exists());
}

#[test]
fn check_ir_cache_norma_console_warm_exact_hit_and_fail_closed_skip() {
    let dir = tempfile::tempdir().unwrap();
    let home = dir.path().join("home");
    let pkg = dir.path().join("pkg_norma");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&counts_dir).unwrap();
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"norma-check\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::write(
        pkg.join("src/helper.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn value() → int {\n  return 1\n}\n",
    )
    .unwrap();
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\n\n\
         import from \"./helper\" let helper\n\
         import from \"norma:console\" let console\n\
         main {\n  console.print(\"§\"(helper.value()))\n}\n",
    )
    .unwrap();

    let (clean, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    assert_eq!(clean.status.code(), Some(0));

    let c1 = counts_dir.join("norma_cold.json");
    let (cold, cold_counts) = run_check(&home, &[], &pkg, true, false, Some(&c1));
    let cold_counts = cold_counts.expect("norma cold counts");
    assert_output_matches(&cold, &clean, "norma cold");
    assert_no_plugin_activity(&cold_counts);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);

    // Warm no-op exact hit achieves 0 module analyses even with `norma:console`.
    let c2 = counts_dir.join("norma_warm.json");
    let (warm, warm_counts) = run_check(&home, &[], &pkg, true, false, Some(&c2));
    let warm_counts = warm_counts.expect("norma warm counts");
    assert_output_matches(&warm, &clean, "norma warm");
    assert_no_plugin_activity(&warm_counts);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);

    // Edit `helper.fab` body: `norma:console` transitively imports generic `norma:sink` (`Sink<T>`),
    // so frontend-skip MUST fail closed without weakening library-facts invariants.
    fs::write(
        pkg.join("src/helper.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn value() → int {\n  return 2\n}\n",
    )
    .unwrap();
    let (clean_edit, _) = run_check(&home, &["--no-ir-cache"], &pkg, true, false, None);
    let c3 = counts_dir.join("norma_edit.json");
    let (edit, edit_counts) = run_check(&home, &[], &pkg, true, false, Some(&c3));
    let edit_counts = edit_counts.expect("norma edit counts");
    assert_output_matches(&edit, &clean_edit, "norma edit");
    assert_no_plugin_activity(&edit_counts);
    assert_eq!(edit_counts["preflight"]["modules_analyzed"], 2);
    assert_eq!(
        edit_counts["ir_cache"]["last_frontend_skip_reason"],
        "baseline lacks frontend-skip library facts"
    );
}
