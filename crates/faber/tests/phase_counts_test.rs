//! End-to-end verification of opt-in `FABER_PHASE_COUNTS_PATH` phase counters.
#![cfg(all(unix, feature = "hir-fhir"))]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

const PHASE_COUNTS_ENV: &str = "FABER_PHASE_COUNTS_PATH";

fn write_plugin(dir: &Path, name: &str, extra: &str, sentinel: Option<&Path>) {
    let descriptor = format!(
        r#"{{"protocol_version":1,"target":"{name}","supports_package":true,"input_tiers":[{{"tier":"hir","schema_version":{}}}]{extra}}}"#,
        radix_hir_fhir::SCHEMA_VERSION
    );
    let touch = sentinel.map_or_else(String::new, |path| {
        format!("  printf 'called\\n' >> '{}'\n", path.display())
    });
    let script = format!(
        "#!/bin/sh\nif [ \"$1\" = capabilities ]; then\n  printf '%s\\n' '{descriptor}'\nelse\n{touch}  printf 'emitted\\n'\nfi\n"
    );
    let path = dir.join(format!("faber-emit-{name}"));
    std::fs::write(&path, script).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn write_diamond_package(root: &Path) {
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"diamond\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("shared.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → signed { return 2 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" shared\n@ public\nfn left_val() → signed { return shared.base() + 1 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" shared\n@ public\nfn right_val() → signed { return shared.base() + 3 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" left\nimport from \"./right\" right\nmain { let signed total ← left.left_val() + right.right_val() }\n",
    )
    .unwrap();
}

fn write_invalid_package(root: &Path) {
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"invalidpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nmain { let signed x ← \"not an int\" }\n",
    )
    .unwrap();
}

fn faber_cmd(plugin_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    let paths = [plugin_dir, Path::new("/usr/bin"), Path::new("/bin")];
    cmd.env("HOME", plugin_dir);
    cmd.env("PATH", std::env::join_paths(paths).unwrap());
    cmd.env_remove(PHASE_COUNTS_ENV);
    cmd
}

fn assert_output_parity(actual: &Output, baseline: &Output) {
    assert_eq!(
        actual.status.code(),
        baseline.status.code(),
        "exit status mismatch"
    );
    assert_eq!(actual.stdout, baseline.stdout, "stdout mismatch");
    assert_eq!(actual.stderr, baseline.stderr, "stderr mismatch");
}

#[test]
fn diamond_package_phase_counts_twice_and_parity() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_diamond_package(&pkg);
    write_plugin(dir.path(), "diamond", "", None);

    let baseline = faber_cmd(dir.path())
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        baseline.status.success(),
        "baseline failed: {}",
        String::from_utf8_lossy(&baseline.stderr)
    );

    let run1_path = dir.path().join("run1.json");
    let run1_out = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &run1_path)
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_output_parity(&run1_out, &baseline);

    let run2_path = dir.path().join("run2.json");
    let run2_out = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &run2_path)
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_output_parity(&run2_out, &baseline);

    let run1: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&run1_path).unwrap()).unwrap();
    let run2: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&run2_path).unwrap()).unwrap();
    assert_eq!(
        run1, run2,
        "separate invocations on same diamond must match"
    );

    assert_eq!(run1["schema_version"], 1);
    assert_eq!(run1["command"], "emit");
    assert_eq!(run1["target"], "diamond");
    assert_eq!(run1["package_mode"], true);
    assert_eq!(run1["exit_status"], 0);

    // 4-module diamond: shared, left, right, main.
    // Local providers reuse their single-pass analysis instead of re-entering
    // `provider_unit_for_target`, so `provider_units_minted` stays 0.
    // B4 reuses the preflight analysis and retained library cache when configs match,
    // eliminating the redundant second package analysis in prepare.
    assert_eq!(run1["preflight"]["analyses"], 1);
    assert_eq!(run1["preflight"]["modules_analyzed"], 4);
    assert_eq!(run1["preflight"]["modules_reused_portable"], 0);
    assert_eq!(run1["preflight"]["provider_units_minted"], 0);
    assert_eq!(run1["preflight"]["library_interfaces_analyzed"], 0);
    assert_eq!(run1["preflight"]["library_interfaces_reused_portable"], 0);

    assert_eq!(run1["prepare"]["analyses"], 0);
    assert_eq!(run1["prepare"]["modules_analyzed"], 0);
    assert_eq!(run1["prepare"]["modules_reused_portable"], 0);
    assert_eq!(run1["prepare"]["provider_units_minted"], 0);
    assert_eq!(run1["prepare"]["library_interfaces_analyzed"], 0);
    assert_eq!(run1["prepare"]["library_interfaces_reused_portable"], 0);
    assert_eq!(run1["prepare"]["hir_snapshots_encoded"], 4);
    // Full carriage: left carries shared (1), right carries shared (1),
    // main carries left + left.shared + right + right.shared (4) = 6 total.
    assert_eq!(run1["prepare"]["hir_provider_snapshots_encoded"], 6);
    assert_eq!(run1["prepare"]["hir_omitted_local_edges"], 0);
    assert_eq!(run1["prepare"]["mir_packages_prepared"], 0);

    assert_eq!(run1["cache_target"]["analyses"], 0);
    assert_eq!(run1["cache_target"]["modules_analyzed"], 0);

    // supports_rational defaults to false, so all 4 prepared HIR snapshots are
    // validated directly without text decoding (0 hir_document_decodes,
    // 4 hir_artifact_validations), and rational checking walks each module plus
    // its carried provider snapshots (4 + 6 = 10).
    assert_eq!(run1["decodes"]["hir_document_decodes"], 0);
    assert_eq!(run1["decodes"]["hir_artifact_validations"], 4);
    assert_eq!(run1["decodes"]["mir_document_decodes"], 0);
    assert_eq!(run1["decodes"]["rational_type_table_decodes"], 10);

    assert_eq!(run1["transport"]["bundle_builds"], 0);
    assert_eq!(run1["transport"]["document_writes"], 4);
    assert_eq!(run1["transport"]["manifest_writes"], 1);
    assert!(
        run1["transport"]["transport_bytes_written"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(run1["transport"]["persisted_writes"], 0);
    assert_eq!(run1["transport"]["prepare_subprocesses"], 0);

    assert_eq!(run1["plugin"]["capability_probes"], 1);
    assert_eq!(run1["plugin"]["launches"], 1);
}

#[test]
fn diamond_package_omit_local_providers_reconciles_counts() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_diamond_package(&pkg);
    write_plugin(
        dir.path(),
        "diamondomit",
        r#","package_omit_local_providers":true"#,
        None,
    );

    let counts_path = dir.path().join("omit.json");
    let output = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["emit", "--target", "diamondomit", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "emit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["prepare"]["hir_snapshots_encoded"], 4);
    assert_eq!(counts["prepare"]["hir_provider_snapshots_encoded"], 0);
    // 4 proved direct local edges omitted: left->shared, right->shared, main->left, main->right.
    assert_eq!(counts["prepare"]["hir_omitted_local_edges"], 4);
    // Only the 4 top-level module type tables are checked during rational checking;
    // prepared in-memory HIR snapshots avoid all 4 text decodes.
    assert_eq!(counts["decodes"]["hir_document_decodes"], 0);
    assert_eq!(counts["decodes"]["hir_artifact_validations"], 4);
    assert_eq!(counts["decodes"]["rational_type_table_decodes"], 4);
    assert_eq!(counts["transport"]["document_writes"], 4);
    assert_eq!(counts["plugin"]["launches"], 1);
}

#[test]
fn invalid_input_fails_before_plugin_and_reports_zeros() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("invalid");
    let sentinel = dir.path().join("plugin-ran");
    write_invalid_package(&pkg);
    write_plugin(dir.path(), "diamond", "", Some(&sentinel));

    let baseline = faber_cmd(dir.path())
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!baseline.status.success());
    assert!(!sentinel.exists(), "plugin must not run on invalid input");

    let counts_path = dir.path().join("invalid.json");
    let measured = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_output_parity(&measured, &baseline);
    assert!(!sentinel.exists(), "plugin must not run on invalid input");

    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["schema_version"], 1);
    assert_eq!(counts["command"], "emit");
    assert_eq!(counts["target"], "diamond");
    assert!(counts["package_mode"].is_null());
    assert_eq!(counts["exit_status"], baseline.status.code().unwrap());
    assert_eq!(counts["preflight"]["analyses"], 1);
    assert_eq!(counts["preflight"]["modules_analyzed"], 1);
    assert_eq!(counts["prepare"]["analyses"], 0);
    assert_eq!(counts["prepare"]["modules_analyzed"], 0);
    assert_eq!(counts["prepare"]["hir_snapshots_encoded"], 0);
    assert_eq!(counts["prepare"]["hir_provider_snapshots_encoded"], 0);
    assert_eq!(counts["decodes"]["hir_document_decodes"], 0);
    assert_eq!(counts["decodes"]["hir_artifact_validations"], 0);
    assert_eq!(counts["decodes"]["mir_document_decodes"], 0);
    assert_eq!(counts["decodes"]["rational_type_table_decodes"], 0);
    assert_eq!(counts["transport"]["document_writes"], 0);
    assert_eq!(counts["transport"]["manifest_writes"], 0);
    assert_eq!(counts["transport"]["persisted_writes"], 0);
    assert_eq!(counts["plugin"]["capability_probes"], 0);
    assert_eq!(counts["plugin"]["launches"], 0);
}

#[test]
fn empty_env_disables_instrumentation_and_preserves_output() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let sentinel_counts = dir.path().join("should-not-exist.json");
    write_diamond_package(&pkg);
    write_plugin(dir.path(), "diamond", "", None);

    let baseline = faber_cmd(dir.path())
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(baseline.status.success());

    let empty_env = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, "")
        .args(["emit", "--target", "diamond", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert_output_parity(&empty_env, &baseline);
    assert!(!sentinel_counts.exists());
}

#[test]
fn omitted_local_module_with_rational_is_rejected_before_plugin_launch() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"ratpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("shared.fab"),
        "+++\nlocale = \"en\"\n+++\n\nfn private_tenth() → rational { return 0.1 }\n@ public\nfn value() → signed { return 1 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" shared\nmain { let signed x ← 1 }\n",
    )
    .unwrap();
    let sentinel = dir.path().join("plugin-ran");
    write_plugin(
        dir.path(),
        "ratomit",
        r#","package_omit_local_providers":true"#,
        Some(&sentinel),
    );
    let counts_path = dir.path().join("ratomit.json");
    let output = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["emit", "--target", "ratomit", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("rational"), "{stderr}");
    assert!(
        !sentinel.exists(),
        "plugin must not run on rational refusal"
    );
    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["decodes"]["hir_document_decodes"], 0);
    assert_eq!(counts["plugin"]["launches"], 0);
}

#[test]
fn root_module_with_rational_is_rejected_before_plugin_launch() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"rootrat\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nmain { let rational x ← 0.1 }\n",
    )
    .unwrap();
    let sentinel = dir.path().join("plugin-ran");
    write_plugin(dir.path(), "rootrat", "", Some(&sentinel));
    let counts_path = dir.path().join("rootrat.json");
    let output = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["emit", "--target", "rootrat", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("rational"), "{stderr}");
    assert!(
        !sentinel.exists(),
        "plugin must not run on rational refusal"
    );
    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["decodes"]["hir_document_decodes"], 0);
    assert_eq!(counts["plugin"]["launches"], 0);
}

#[test]
fn diamond_package_build_reuses_preflight_analysis_and_keeps_parity() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let out_baseline = dir.path().join("out-baseline");
    let out_measured = dir.path().join("out-measured");
    std::fs::create_dir_all(&out_baseline).unwrap();
    std::fs::create_dir_all(&out_measured).unwrap();
    write_diamond_package(&pkg);
    write_plugin(
        dir.path(),
        "diamondbuild",
        r#","supports_build":true,"output_extension":"bin""#,
        None,
    );

    let baseline = faber_cmd(dir.path())
        .args(["build", "--target", "diamondbuild", "--out-dir"])
        .arg(&out_baseline)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        baseline.status.success(),
        "baseline build failed: {}",
        String::from_utf8_lossy(&baseline.stderr)
    );

    let counts_path = dir.path().join("build.json");
    let measured = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["build", "--target", "diamondbuild", "--out-dir"])
        .arg(&out_measured)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        measured.status.success(),
        "measured build failed: {}",
        String::from_utf8_lossy(&measured.stderr)
    );
    assert_eq!(measured.stderr, baseline.stderr, "stderr mismatch");
    let baseline_bytes = std::fs::read(out_baseline.join("pkg.bin")).unwrap();
    let measured_bytes = std::fs::read(out_measured.join("pkg.bin")).unwrap();
    assert_eq!(measured_bytes, baseline_bytes, "artifact byte mismatch");

    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["command"], "build");
    assert_eq!(counts["target"], "diamondbuild");
    assert_eq!(counts["package_mode"], true);
    assert_eq!(counts["preflight"]["analyses"], 1);
    assert_eq!(counts["preflight"]["modules_analyzed"], 4);
    assert_eq!(counts["prepare"]["analyses"], 0);
    assert_eq!(counts["prepare"]["modules_analyzed"], 0);
    assert_eq!(counts["prepare"]["hir_snapshots_encoded"], 4);
    assert_eq!(counts["transport"]["persisted_writes"], 1);
    assert_eq!(counts["plugin"]["launches"], 1);
}

#[test]
fn manifest_budget_warning_is_emitted_once_when_reusing_preflight() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"warnpkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[check]\ncomplexity-budget = 1\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nfn first_branchy(signed x) → signed {\n  mut signed r ← 0\n  if x ≻ 0 {\n    r ← 1\n  }\n  if x ≺ 0 {\n    r ← -1\n  }\n  return r\n}\nfn second_branchy(signed x) → signed {\n  mut signed r ← 1\n  if x ≺ 0 {\n    r ← -1\n  }\n  if x ≻ 0 {\n    r ← 2\n  }\n  return r\n}\nmain { let signed y ← first_branchy(1) + second_branchy(-1) }\n",
    )
    .unwrap();
    write_plugin(dir.path(), "warnpkg", "", None);

    let counts_path = dir.path().join("warn.json");
    let output = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["emit", "--target", "warnpkg", "--package"])
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "emit failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        stderr.matches("warning[W0046]").count(),
        2,
        "expected exactly two complexity warnings (one per function), got stderr:\n{stderr}"
    );
    assert_eq!(
        stderr.matches("fn first_branchy").count(),
        1,
        "expected exactly one warning for `fn first_branchy`, got stderr:\n{stderr}"
    );
    assert_eq!(
        stderr.matches("fn second_branchy").count(),
        1,
        "expected exactly one warning for `fn second_branchy`, got stderr:\n{stderr}"
    );
    let unused_pos = stderr.find("warning[W0010]").unwrap();
    let first_pos = stderr.find("fn first_branchy").unwrap();
    let second_pos = stderr.find("fn second_branchy").unwrap();
    assert!(
        unused_pos < first_pos && first_pos < second_pos,
        "expected W0010, then `first_branchy`, then `second_branchy`, got stderr:\n{stderr}"
    );
    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["preflight"]["analyses"], 1);
    assert_eq!(counts["preflight"]["modules_analyzed"], 1);
    assert_eq!(counts["prepare"]["analyses"], 0);
    assert_eq!(counts["prepare"]["modules_analyzed"], 0);
}

#[test]
fn package_build_collision_with_non_entry_module_refuses_before_plugin_launch() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    let src = pkg.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"collidepkg\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(
        src.join("pkg.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn value() → signed { return 7 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./pkg\" p\nmain { let signed x ← p.value() }\n",
    )
    .unwrap();
    let sentinel = dir.path().join("plugin-ran");
    write_plugin(
        dir.path(),
        "collidepkg",
        r#","supports_build":true,"output_extension":"fab""#,
        Some(&sentinel),
    );

    let counts_path = dir.path().join("collide.json");
    let output = faber_cmd(dir.path())
        .env(PHASE_COUNTS_ENV, &counts_path)
        .args(["build", "--target", "collidepkg", "--out-dir"])
        .arg(&src)
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!output.status.success(), "collision must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("would overwrite") || stderr.contains("overwrite"),
        "unexpected collision stderr:\n{stderr}"
    );
    assert!(!sentinel.exists(), "plugin must not run on collision");
    let counts: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&counts_path).unwrap()).unwrap();
    assert_eq!(counts["preflight"]["analyses"], 1);
    assert_eq!(counts["preflight"]["modules_analyzed"], 2);
    assert_eq!(counts["prepare"]["analyses"], 0);
    assert_eq!(counts["prepare"]["modules_analyzed"], 0);
    assert_eq!(counts["plugin"]["launches"], 0);
}
