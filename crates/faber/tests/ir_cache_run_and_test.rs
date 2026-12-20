//! End-to-end differential CLI tests for opt-in `FABER_IR_CACHE=1` package `faber test` and
//! `faber run` preflight reuse (`#605`).
#![cfg(all(unix, feature = "run", feature = "hir-fhir"))]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";
const IR_CACHE_ENV: &str = "FABER_IR_CACHE";
const IR_CACHE_BYPASS_ENV: &str = "FABER_IR_CACHE_BYPASS";

fn faber_cmd(home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber"));
    cmd.env("HOME", home);
    cmd.env("PATH", "/usr/bin:/bin");
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd.env_remove(IR_CACHE_ENV);
    cmd.env_remove(IR_CACHE_BYPASS_ENV);
    cmd.stdin(Stdio::null());
    cmd
}

fn run_faber(
    home: &Path,
    args: &[&str],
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
    cmd.args(args);
    let output = cmd.output().expect("spawn faber");
    let counts = counts_path
        .filter(|path| path.is_file())
        .map(|path| serde_json::from_slice(&fs::read(path).expect("read counts")).expect("json"));
    (output, counts)
}

fn normalize_test_json(mut value: serde_json::Value) -> serde_json::Value {
    if let Some(cases) = value
        .get_mut("cases")
        .and_then(serde_json::Value::as_array_mut)
    {
        for case in cases {
            if let Some(obj) = case.as_object_mut() {
                obj.insert("duration_ms".to_owned(), serde_json::json!(0));
            }
        }
    }
    value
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

fn assert_test_json_matches(actual: &Output, expected: &Output, context: &str) {
    assert_eq!(
        actual.status.code(),
        expected.status.code(),
        "{context}: exit code mismatch\nactual stderr:\n{}\nexpected stderr:\n{}",
        String::from_utf8_lossy(&actual.stderr),
        String::from_utf8_lossy(&expected.stderr),
    );
    assert_eq!(
        actual.stderr,
        expected.stderr,
        "{context}: stderr mismatch\nactual:\n{}\nexpected:\n{}",
        String::from_utf8_lossy(&actual.stderr),
        String::from_utf8_lossy(&expected.stderr),
    );
    let actual_json: serde_json::Value =
        serde_json::from_slice(&actual.stdout).expect("actual json");
    let expected_json: serde_json::Value =
        serde_json::from_slice(&expected.stdout).expect("expected json");
    assert_eq!(
        normalize_test_json(actual_json),
        normalize_test_json(expected_json),
        "{context}: normalized test JSON mismatch"
    );
}

fn ir_cache_root(pkg: &Path) -> PathBuf {
    pkg.join("target/faber/ir/v2")
}

fn test_cache_dir(pkg: &Path) -> PathBuf {
    ir_cache_root(pkg)
}

fn check_cache_dir(pkg: &Path) -> PathBuf {
    ir_cache_root(pkg)
}

fn write_diamond_run_package(root: &Path, base_val: i64, main_offset: i64) {
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond-run\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    fs::write(
        src.join("shared.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int {{\n  return {base_val}\n}}\n"
        ),
    )
    .expect("shared");
    fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n\
         @ public\nfn left_val() → int {\n  return shared.base() + 1\n}\n",
    )
    .expect("left");
    fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" let shared\n\
         @ public\nfn right_val() → int {\n  return shared.base() + 3\n}\n",
    )
    .expect("right");
    fs::write(
        src.join("main.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n\
             import from \"./left\" let left\n\
             import from \"./right\" let right\n\
             main {{\n  let int ? ← left.left_val() + right.right_val() + {main_offset}\n}}\n"
        ),
    )
    .expect("main");
}

fn write_test_package(root: &Path, base_val: i64, expected_sum: i64, include_extra_proba: bool) {
    let src = root.join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond-test\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [library]\nprovider = \"diamond-test\"\n\n\
         [paths]\nsource = \"src\"\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    fs::write(
        src.join("lib.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → int {{\n  return {base_val}\n}}\n"
        ),
    )
    .expect("lib");
    fs::write(
        src.join("math.proba"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\nimport from \"./lib\" let lib\n\
             test \"sum_matches\" {{\n  assert lib.base() + 2 ≡ {expected_sum}\n}}\n"
        ),
    )
    .expect("math.proba");
    if include_extra_proba {
        fs::write(
            src.join("other.proba"),
            "+++\nlocale = \"en\"\n+++\n\ntest \"other_ok\" {\n  assert 1 + 1 ≡ 2\n}\n",
        )
        .expect("other.proba");
    }
}

fn write_local_library(lib_dir: &Path, val: i64) {
    let src = lib_dir.join("src");
    fs::create_dir_all(&src).expect("create lib src");
    fs::write(
        lib_dir.join("faber.toml"),
        "[package]\nname = \"myext\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [library]\nprovider = \"myext\"\n\n\
         [paths]\nsource = \"src\"\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("lib manifest");
    fs::write(
        src.join("val.fab"),
        format!(
            "+++\nlocale = \"en\"\n+++\n\n@ public\nfn ext_val() → int {{\n  return {val}\n}}\n"
        ),
    )
    .expect("lib val");
}

#[test]
fn test_ir_cache_cold_warm_invalidation_corrupt_and_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let pkg = dir.path().join("pkg");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&counts_dir).expect("counts");
    write_test_package(&pkg, 40, 42, true);
    let pkg_str = pkg.to_str().expect("utf8 path");

    // 1. Default run without FABER_IR_CACHE creates zero store.
    let (default_out, default_counts) =
        run_faber(&home, &["test", "--json", pkg_str], false, false, None);
    assert_eq!(default_out.status.code(), Some(0));
    assert!(default_counts.is_none());
    assert!(!ir_cache_root(&pkg).exists());

    // 2. Cold run with FABER_IR_CACHE=1 publishes test/ generation and matches default.
    let c1 = counts_dir.join("test_cold.json");
    let (cold_out, cold_counts) =
        run_faber(&home, &["test", "--json", pkg_str], true, false, Some(&c1));
    let cold_counts = cold_counts.expect("cold counts");
    assert_test_json_matches(&cold_out, &default_out, "test cold vs default");
    assert!(test_cache_dir(&pkg).join("heads/test.json").is_file());
    assert!(!test_cache_dir(&pkg).join("test").exists());
    assert_eq!(cold_counts["command"], "test");
    assert_eq!(cold_counts["ir_cache"]["enabled"], true);
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert!(
        cold_counts["preflight"]["modules_analyzed"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );

    // 3. Warm run hits exact preflight cache (0 preflight module analyses).
    let c2 = counts_dir.join("test_warm.json");
    let (warm_out, warm_counts) =
        run_faber(&home, &["test", "--json", pkg_str], true, false, Some(&c2));
    let warm_counts = warm_counts.expect("warm counts");
    assert_test_json_matches(&warm_out, &default_out, "test warm vs default");
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["preflight"]["analyses"], 0);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);

    // 4. Changing --include misses cache (different policy key).
    let c_inc = counts_dir.join("test_include.json");
    let (inc_out, inc_counts) = run_faber(
        &home,
        &["test", "--json", "--include", "math", pkg_str],
        true,
        false,
        Some(&c_inc),
    );
    let inc_counts = inc_counts.expect("include counts");
    assert_eq!(inc_out.status.code(), Some(0));
    assert_eq!(inc_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(inc_counts["ir_cache"]["generations_published"], 1);

    // 5. Editing .proba test source to fail invalidates cleanly and matches --no-ir-cache.
    write_test_package(&pkg, 40, 99, true);
    let (clean_fail, _) = run_faber(
        &home,
        &["test", "--json", "--no-ir-cache", pkg_str],
        true,
        false,
        None,
    );
    assert_eq!(clean_fail.status.code(), Some(1));
    let c_fail = counts_dir.join("test_fail_edit.json");
    let (cached_fail, fail_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_fail),
    );
    let fail_counts = fail_counts.expect("fail counts");
    assert_test_json_matches(&cached_fail, &clean_fail, "test fail after proba edit");
    assert_eq!(fail_counts["exit_status"], 1);
    assert_eq!(fail_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(fail_counts["ir_cache"]["generations_published"], 1);

    // 6. Warm failing test run still hits exact preflight cache and exits 1.
    let c_fail_warm = counts_dir.join("test_fail_warm.json");
    let (warm_fail, warm_fail_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_fail_warm),
    );
    let warm_fail_counts = warm_fail_counts.expect("warm fail counts");
    assert_test_json_matches(&warm_fail, &clean_fail, "test fail warm");
    assert_eq!(warm_fail_counts["exit_status"], 1);
    assert_eq!(warm_fail_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_fail_counts["preflight"]["modules_analyzed"], 0);

    // 7. Editing .fab package source fixes test and invalidates cleanly.
    write_test_package(&pkg, 97, 99, true);
    let c_fab_edit = counts_dir.join("test_fab_edit.json");
    let (fab_edit_out, fab_edit_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_fab_edit),
    );
    let fab_edit_counts = fab_edit_counts.expect("fab edit counts");
    assert_eq!(fab_edit_out.status.code(), Some(0));
    assert_eq!(fab_edit_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(fab_edit_counts["ir_cache"]["generations_published"], 1);

    // 8. Corrupt cache store fails closed to cold analysis with identical output.
    let gen_dir = test_cache_dir(&pkg).join("generations");
    if let Ok(entries) = fs::read_dir(&gen_dir) {
        for entry in entries.flatten() {
            if entry.path().is_file() {
                fs::write(entry.path(), b"corrupt-generation").expect("corrupt gen");
            }
        }
    }
    let c_corrupt = counts_dir.join("test_corrupt.json");
    let (corrupt_out, corrupt_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_corrupt),
    );
    let corrupt_counts = corrupt_counts.expect("corrupt counts");
    assert_eq!(corrupt_out.status.code(), Some(0));
    assert_eq!(corrupt_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(corrupt_counts["ir_cache"]["exact_misses"], 1);

    // 9. Compile error fails closed, matches --no-ir-cache, and publishes zero generations.
    fs::write(
        pkg.join("src/math.proba"),
        "test \"bad\" { let int x ← \"nope\" }\n",
    )
    .expect("write bad proba");
    let (clean_err, _) = run_faber(
        &home,
        &["test", "--json", "--no-ir-cache", pkg_str],
        true,
        false,
        None,
    );
    assert_eq!(clean_err.status.code(), Some(65));
    let c_err = counts_dir.join("test_err.json");
    let (cached_err, err_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_err),
    );
    let err_counts = err_counts.expect("err counts");
    assert_output_matches(&cached_err, &clean_err, "test compile error");
    assert_eq!(err_counts["exit_status"], 65);
    assert_eq!(err_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(err_counts["ir_cache"]["generations_published"], 0);
}

#[test]
fn test_ir_cache_warning_bypass_and_standalone_opt_out() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let pkg = dir.path().join("warn_pkg");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&counts_dir).expect("counts");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"warn-test\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [library]\nprovider = \"warn-test\"\n\n\
         [paths]\nsource = \"src\"\n\n\
         [check]\ncomplexity-budget = 0\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/lib.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn classify(int n) → int {\n\
         if n ≻ 0 { return 1 }\n  if n ≺ 0 { return -1 }\n  return 0\n}\n",
    )
    .expect("lib");
    fs::write(
        pkg.join("src/check.proba"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./lib\" let lib\n\
         test \"pos\" {\n  print lib.classify(5)\n  assert lib.classify(5) ≡ 1\n}\n",
    )
    .expect("proba");
    let pkg_str = pkg.to_str().expect("utf8 path");

    // Bypass via --no-ir-cache creates zero store.
    let c_no_flag = counts_dir.join("test_no_ir_cache.json");
    let (flag_out, flag_counts) = run_faber(
        &home,
        &["test", "--no-ir-cache", pkg_str],
        true,
        false,
        Some(&c_no_flag),
    );
    let flag_counts = flag_counts.expect("no-ir-cache counts");
    assert_eq!(flag_out.status.code(), Some(0));
    assert!(!ir_cache_root(&pkg).exists());
    assert_eq!(flag_counts["ir_cache"]["last_miss_reason"], "bypassed");

    // Bypass via FABER_IR_CACHE_BYPASS=1 creates zero store.
    let c_bypass = counts_dir.join("test_bypass_env.json");
    let (bypass_out, bypass_counts) =
        run_faber(&home, &["test", pkg_str], true, true, Some(&c_bypass));
    let bypass_counts = bypass_counts.expect("bypass counts");
    assert_eq!(bypass_out.status.code(), Some(0));
    assert!(!ir_cache_root(&pkg).exists());
    assert_eq!(bypass_counts["ir_cache"]["last_miss_reason"], "bypassed");

    // Warning-bearing test package cold -> warm exact hit, then --deny-warnings misses & fails.
    let c_warn_cold = counts_dir.join("test_warn_cold.json");
    let (warn_cold, warn_cold_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_warn_cold),
    );
    let warn_cold_counts = warn_cold_counts.expect("warn cold counts");
    assert_eq!(warn_cold.status.code(), Some(0));
    assert_eq!(warn_cold_counts["ir_cache"]["generations_published"], 1);

    let c_warn_warm = counts_dir.join("test_warn_warm.json");
    let (warn_warm, warn_warm_counts) = run_faber(
        &home,
        &["test", "--json", pkg_str],
        true,
        false,
        Some(&c_warn_warm),
    );
    let warn_warm_counts = warn_warm_counts.expect("warn warm counts");
    assert_test_json_matches(&warn_warm, &warn_cold, "test warning warm");
    assert_eq!(warn_warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warn_warm_counts["preflight"]["modules_analyzed"], 0);

    // Switching diagnostic policy (--deny-deprecated) must miss the cached policy digest and match
    // `--no-ir-cache` cleanly (never serving a false hit across policy flags).
    let (deny_clean, _) = run_faber(
        &home,
        &[
            "test",
            "--json",
            "--deny-deprecated",
            "--no-ir-cache",
            pkg_str,
        ],
        true,
        false,
        None,
    );
    let c_deny = counts_dir.join("test_deny.json");
    let (deny_cached, deny_counts) = run_faber(
        &home,
        &["test", "--json", "--deny-deprecated", pkg_str],
        true,
        false,
        Some(&c_deny),
    );
    let deny_counts = deny_counts.expect("deny counts");
    assert_test_json_matches(
        &deny_cached,
        &deny_clean,
        "test deny deprecated policy switch",
    );
    assert_eq!(deny_counts["ir_cache"]["exact_hits"], 0);

    // Standalone .proba file outside any package remains completely uncached.
    let standalone_dir = dir.path().join("standalone");
    fs::create_dir_all(&standalone_dir).expect("standalone dir");
    let standalone_file = standalone_dir.join("solo.proba");
    fs::write(
        &standalone_file,
        "+++\nlocale = \"en\"\n+++\n\ntest \"solo\" {\n  assert 2 + 2 ≡ 4\n}\n",
    )
    .expect("write solo.proba");
    let c_solo = counts_dir.join("test_solo.json");
    let (solo_out, solo_counts) = run_faber(
        &home,
        &["test", standalone_file.to_str().expect("utf8")],
        true,
        false,
        Some(&c_solo),
    );
    assert_eq!(solo_out.status.code(), Some(0));
    assert!(solo_counts.is_none());
    assert!(!standalone_dir.join("target").exists());

    // --no-package on an in-package .proba file remains completely uncached.
    let nopkg_dir = dir.path().join("nopkg_test");
    write_test_package(&nopkg_dir, 40, 42, false);
    let nopkg_solo = nopkg_dir.join("src/solo.proba");
    fs::write(
        &nopkg_solo,
        "+++\nlocale = \"en\"\n+++\n\ntest \"solo\" {\n  assert 2 + 2 ≡ 4\n}\n",
    )
    .expect("write nopkg solo.proba");
    let (nopkg_out, nopkg_counts) = run_faber(
        &home,
        &["test", "--no-package", nopkg_solo.to_str().expect("utf8")],
        true,
        false,
        Some(&counts_dir.join("test_nopkg.json")),
    );
    assert_eq!(nopkg_out.status.code(), Some(0));
    assert!(nopkg_counts.is_none());
    assert!(!ir_cache_root(&nopkg_dir).exists());
}

#[test]
fn run_ir_cache_cold_warm_edit_warning_error_bypass_and_standalone() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let pkg = dir.path().join("run_pkg");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&counts_dir).expect("counts");
    write_diamond_run_package(&pkg, 10, 5);
    let pkg_str = pkg.to_str().expect("utf8");

    // 1. Default run without FABER_IR_CACHE creates zero store.
    let (default_out, default_counts) = run_faber(&home, &["run", pkg_str], false, false, None);
    assert_eq!(default_out.status.code(), Some(0));
    assert!(default_counts.is_none());
    assert!(!ir_cache_root(&pkg).exists());

    // 2. Bypass via --no-ir-cache and FABER_IR_CACHE_BYPASS=1 create zero store.
    let c_flag = counts_dir.join("run_no_ir_cache.json");
    let (flag_out, flag_counts) = run_faber(
        &home,
        &["run", "--no-ir-cache", pkg_str],
        true,
        false,
        Some(&c_flag),
    );
    let flag_counts = flag_counts.expect("run no-ir-cache counts");
    assert_output_matches(&flag_out, &default_out, "run --no-ir-cache");
    assert!(!ir_cache_root(&pkg).exists());
    assert_eq!(flag_counts["ir_cache"]["last_miss_reason"], "bypassed");

    let c_bypass = counts_dir.join("run_bypass_env.json");
    let (bypass_out, bypass_counts) =
        run_faber(&home, &["run", pkg_str], true, true, Some(&c_bypass));
    let bypass_counts = bypass_counts.expect("run bypass counts");
    assert_output_matches(&bypass_out, &default_out, "run bypass env");
    assert!(!ir_cache_root(&pkg).exists());
    assert_eq!(bypass_counts["ir_cache"]["last_miss_reason"], "bypassed");

    // 3. Cold run publishes check/ generation and matches default byte-for-byte.
    let c_cold = counts_dir.join("run_cold.json");
    let (cold_out, cold_counts) = run_faber(&home, &["run", pkg_str], true, false, Some(&c_cold));
    let cold_counts = cold_counts.expect("run cold counts");
    assert_output_matches(&cold_out, &default_out, "run cold vs default");
    assert!(check_cache_dir(&pkg).join("heads/run.json").is_file());
    assert!(!check_cache_dir(&pkg).join("check").exists());
    assert_eq!(cold_counts["command"], "run");
    assert_eq!(cold_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(cold_counts["ir_cache"]["generations_published"], 1);
    assert_eq!(cold_counts["preflight"]["modules_analyzed"], 4);

    // 4. Warm run hits exact cache (0 preflight module analyses).
    let c_warm = counts_dir.join("run_warm.json");
    let (warm_out, warm_counts) = run_faber(&home, &["run", pkg_str], true, false, Some(&c_warm));
    let warm_counts = warm_counts.expect("run warm counts");
    assert_output_matches(&warm_out, &default_out, "run warm vs default");
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["preflight"]["analyses"], 0);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);

    // 5. Runtime arguments do not bust preflight cache.
    let c_args = counts_dir.join("run_args.json");
    let (args_out, args_counts) = run_faber(
        &home,
        &["run", pkg_str, "--", "hello", "world"],
        true,
        false,
        Some(&c_args),
    );
    let args_counts = args_counts.expect("run args counts");
    assert_eq!(args_out.status.code(), Some(0));
    assert_eq!(args_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(args_counts["preflight"]["modules_analyzed"], 0);

    // 6. Editing leaf main.fab lazily reloads unchanged diamond providers (only 1 analyzed).
    write_diamond_run_package(&pkg, 10, 10);
    let (clean_edit, _) = run_faber(&home, &["run", "--no-ir-cache", pkg_str], true, false, None);
    let c_edit = counts_dir.join("run_edit.json");
    let (edit_out, edit_counts) = run_faber(&home, &["run", pkg_str], true, false, Some(&c_edit));
    let edit_counts = edit_counts.expect("run edit counts");
    assert_output_matches(&edit_out, &clean_edit, "run after leaf edit");
    assert_eq!(edit_counts["preflight"]["modules_analyzed"], 1);
    assert_eq!(edit_counts["preflight"]["modules_reloaded_lazy"], 3);
    assert_eq!(edit_counts["ir_cache"]["generations_published"], 1);

    // 7. Compile error matches --no-ir-cache byte-for-byte and publishes nothing.
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nmain {\n  let int x ← \"bad\"\n}\n",
    )
    .expect("bad main");
    let (clean_err, _) = run_faber(&home, &["run", "--no-ir-cache", pkg_str], true, false, None);
    assert_eq!(clean_err.status.code(), Some(65));
    let c_err = counts_dir.join("run_err.json");
    let (cached_err, err_counts) = run_faber(&home, &["run", pkg_str], true, false, Some(&c_err));
    let err_counts = err_counts.expect("run err counts");
    assert_output_matches(&cached_err, &clean_err, "run compile error");
    assert_eq!(err_counts["exit_status"], 65);
    assert_eq!(err_counts["ir_cache"]["generations_published"], 0);

    // 8. Standalone .fab file outside any package remains completely uncached.
    let solo_dir = dir.path().join("solo_run");
    fs::create_dir_all(&solo_dir).expect("solo_run dir");
    let solo_file = solo_dir.join("solo.fab");
    fs::write(
        &solo_file,
        "+++\nlocale = \"en\"\n+++\n\nmain {\n  print 123\n}\n",
    )
    .expect("solo.fab");
    let c_solo = counts_dir.join("run_solo.json");
    let (solo_out, solo_counts) = run_faber(
        &home,
        &["run", solo_file.to_str().expect("utf8")],
        true,
        false,
        Some(&c_solo),
    );
    assert_eq!(solo_out.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&solo_out.stdout).trim(), "123");
    assert!(solo_counts.is_none());
    assert!(!solo_dir.join("target").exists());

    // 9. --no-package on an in-package file remains completely uncached.
    let nopkg_dir = dir.path().join("nopkg_run");
    fs::create_dir_all(&nopkg_dir).expect("nopkg_run dir");
    fs::write(
        nopkg_dir.join("faber.toml"),
        "[package]\nname = \"np\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \".\"\nentry = \"main.fab\"\n",
    )
    .expect("manifest");
    fs::write(
        nopkg_dir.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nmain {\n  print 7\n}\n",
    )
    .expect("main.fab");
    let (nopkg_out, nopkg_counts) = run_faber(
        &home,
        &[
            "run",
            "--no-package",
            nopkg_dir.join("main.fab").to_str().expect("utf8"),
        ],
        true,
        false,
        Some(&counts_dir.join("run_nopkg.json")),
    );
    assert_eq!(nopkg_out.status.code(), Some(0));
    assert!(nopkg_counts.is_none());
    assert!(!ir_cache_root(&nopkg_dir).exists());
}

#[test]
fn run_and_test_ir_cache_invalidate_on_library_edit() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let lib_home = dir.path().join("libs");
    let lib_dir = lib_home.join("myext");
    let pkg = dir.path().join("consumer");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&counts_dir).expect("counts");
    fs::create_dir_all(pkg.join("src")).expect("src");

    write_local_library(&lib_dir, 11);
    fs::write(
        pkg.join("faber.toml"),
        format!(
            "[package]\nname = \"ext-consumer\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"{}\"\n\n\
             [locale]\nlocale = \"en\"\n",
            lib_home.display()
        ),
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"myext:val\" let val\n\
         main {\n  print val.ext_val() * 2\n}\n",
    )
    .expect("main.fab");
    fs::write(
        pkg.join("src/ext.proba"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"myext:val\" let val\n\
         test \"ext_val\" {\n  assert val.ext_val() ≡ 11\n}\n",
    )
    .expect("ext.proba");
    let pkg_str = pkg.to_str().expect("utf8");

    // Warm both run and test caches.
    let (r1, rc1) = run_faber(
        &home,
        &["run", pkg_str],
        true,
        false,
        Some(&counts_dir.join("lib_run_cold.json")),
    );
    assert_eq!(r1.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&r1.stdout).trim(), "22");
    assert_eq!(rc1.expect("rc1")["ir_cache"]["generations_published"], 1);

    let (t1, tc1) = run_faber(
        &home,
        &["test", pkg_str],
        true,
        false,
        Some(&counts_dir.join("lib_test_cold.json")),
    );
    assert_eq!(t1.status.code(), Some(0));
    assert_eq!(tc1.expect("tc1")["ir_cache"]["generations_published"], 1);

    // Edit the imported library source file; both run and test must invalidate cleanly.
    write_local_library(&lib_dir, 25);

    let (r2, rc2) = run_faber(
        &home,
        &["run", pkg_str],
        true,
        false,
        Some(&counts_dir.join("lib_run_after_edit.json")),
    );
    let rc2 = rc2.expect("rc2");
    assert_eq!(r2.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&r2.stdout).trim(), "50");
    assert_eq!(rc2["ir_cache"]["exact_hits"], 0);
    assert_eq!(rc2["ir_cache"]["generations_published"], 1);

    let (t2, tc2) = run_faber(
        &home,
        &["test", pkg_str],
        true,
        false,
        Some(&counts_dir.join("lib_test_after_edit.json")),
    );
    let tc2 = tc2.expect("tc2");
    assert_eq!(t2.status.code(), Some(1));
    assert_eq!(tc2["ir_cache"]["exact_hits"], 0);
    assert_eq!(tc2["ir_cache"]["generations_published"], 1);
}

#[test]
fn run_ir_cache_warning_and_deny_warnings_match_clean() {
    let dir = tempfile::tempdir().expect("tempdir");
    let home = dir.path().join("home");
    let pkg = dir.path().join("warn_run");
    let counts_dir = dir.path().join("counts");
    fs::create_dir_all(&home).expect("home");
    fs::create_dir_all(&counts_dir).expect("counts");
    fs::create_dir_all(pkg.join("src")).expect("src");
    fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"warn-run\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [check]\ncomplexity-budget = 0\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("manifest");
    fs::write(
        pkg.join("src/main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nfn branch(int n) → int {\n\
         if n ≻ 0 { return 1 }\n  if n ≺ 0 { return -1 }\n  return 0\n}\n\n\
         main {\n  print branch(3)\n}\n",
    )
    .expect("main.fab");
    let pkg_str = pkg.to_str().expect("utf8");

    let (clean_ok, _) = run_faber(&home, &["run", "--no-ir-cache", pkg_str], true, false, None);
    assert_eq!(clean_ok.status.code(), Some(0));
    let (cold_ok, cold_counts) = run_faber(
        &home,
        &["run", pkg_str],
        true,
        false,
        Some(&counts_dir.join("warn_run_cold.json")),
    );
    assert_output_matches(&cold_ok, &clean_ok, "warn run cold");
    assert_eq!(
        cold_counts.expect("cold")["ir_cache"]["generations_published"],
        1
    );

    let (warm_ok, warm_counts) = run_faber(
        &home,
        &["run", pkg_str],
        true,
        false,
        Some(&counts_dir.join("warn_run_warm.json")),
    );
    let warm_counts = warm_counts.expect("warm");
    assert_output_matches(&warm_ok, &clean_ok, "warn run warm");
    assert_eq!(warm_counts["ir_cache"]["exact_hits"], 1);
    assert_eq!(warm_counts["preflight"]["modules_analyzed"], 0);

    let (clean_deny, _) = run_faber(
        &home,
        &["run", "--deny-deprecated", "--no-ir-cache", pkg_str],
        true,
        false,
        None,
    );
    assert_eq!(clean_deny.status.code(), Some(65));
    let (cached_deny, deny_counts) = run_faber(
        &home,
        &["run", "--deny-deprecated", pkg_str],
        true,
        false,
        Some(&counts_dir.join("warn_run_deny.json")),
    );
    let deny_counts = deny_counts.expect("deny");
    assert_output_matches(&cached_deny, &clean_deny, "warn run --deny-deprecated");
    assert_eq!(deny_counts["exit_status"], 65);
    assert_eq!(deny_counts["ir_cache"]["exact_hits"], 0);
    assert_eq!(deny_counts["ir_cache"]["generations_published"], 0);
}
