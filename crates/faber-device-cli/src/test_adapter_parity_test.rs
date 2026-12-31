//! Host-vs-device adapter parity tests verifying identical selection, reporting, and exit status
//! between `faber_cli_core::commands::test` (host adapter) and `faber_device_cli::test_cmd`.

use std::fs;
use std::num::NonZeroU32;
use std::path::Path;

use crate::package;
use crate::test_cmd::DeviceSessionOptions;
use crate::test_report::{RunMetadata, emit_text_report, json_report_value};
use crate::test_selection::TestRunOptions;
use proba::{CaseOutcome, ProbaReport};
use radix::program::test_source_filter::TestSourceFilter;

fn write_manifest(root: &Path, name: &str, targets: &str) {
    fs::create_dir_all(root.join("src")).expect("mkdir src");
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[library]\nprovider = \"{name}\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [{targets}]\n"
        ),
    )
    .expect("write manifest");
}

fn package_config(root: &Path) -> radix::module::driver::Config {
    let target = package::executed_lane_analysis_target(&package::product_locale_base(), root)
        .expect("analysis target");
    let (config, _) = package::config_with_locale(target, root, None, None).expect("config");
    config
}

fn fixed_metadata(report: &ProbaReport) -> RunMetadata {
    let mut metadata = RunMetadata::default();
    for (idx, result) in report.results.iter().enumerate() {
        metadata.record_duration(result, (idx as u128 + 1) * 10);
    }
    metadata
}

fn capture_text(
    report: &ProbaReport,
    nocapture: bool,
    metadata: &RunMetadata,
    list: bool,
) -> (Vec<String>, Vec<String>, Vec<(&'static str, String)>) {
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let combined = std::cell::RefCell::new(Vec::new());
    emit_text_report(
        report,
        nocapture,
        metadata,
        list,
        |line| {
            stdout.push(line.to_owned());
            combined.borrow_mut().push(("out", line.to_owned()));
        },
        |line| {
            stderr.push(line.to_owned());
            combined.borrow_mut().push(("err", line.to_owned()));
        },
    );
    (stdout, stderr, combined.into_inner())
}

fn roundtrip_json(report: &ProbaReport, metadata: &RunMetadata, list: bool) -> serde_json::Value {
    let text = serde_json::to_string_pretty(&json_report_value(report, metadata, list))
        .expect("serialize test report");
    serde_json::from_str(&text).expect("parse serialized test report")
}

fn selected_keys(report: &ProbaReport) -> Vec<String> {
    report
        .results
        .iter()
        .map(|r| format!("{}::{}", r.unit_path.display(), r.display_path()))
        .collect()
}

#[test]
fn host_adapter_refuses_kernel_while_device_adapter_runs_explicit_cpu_session() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write_manifest(root, "kernel_parity", "\"rust\"");
    fs::write(
        root.join("src/main.fab"),
        r#"+++ toml
locale = "en"
+++ faber
main {}
+++ faber test
@ public
kernel fill(mut tensor<i32, [2]> y) → void {
    for from y at [i] thread lane { y[[i]] ← 7 }
}
test "host_ok" {
    assert 2 + 2 ≡ 4 ∷ i32
}
test "runs_kernel" {
    mut tensor<i32, [2]> out ← ti32[2] {}
    fill(mut out)
    assert out[[0]] ≡ 7 ∷ i32
}
test "runs_kernel_again" {
    mut tensor<i32, [2]> out ← ti32[2] {}
    fill(mut out)
    assert out[[1]] ≡ 7 ∷ i32
}
"#,
    )
    .expect("main.fab");
    let config = package_config(root);
    let options = TestRunOptions {
        jobs: 2,
        ..TestRunOptions::default()
    };

    let (host_report, host_unmatched, _) =
        faber_cli_core::commands::test::run_package_with_options(
            &config, root, &options, None, false, false,
        )
        .expect("host-only package run");
    assert!(!host_unmatched);
    assert_eq!(host_report.passed(), 1, "{host_report:?}");
    assert_eq!(host_report.blocked(), 2, "{host_report:?}");
    assert_eq!(host_report.failed(), 0, "{host_report:?}");
    for row in &host_report.results {
        if row.name.starts_with("runs_kernel") {
            assert!(
                matches!(&row.outcome, CaseOutcome::Blocked { reason } if reason.contains("device kernels require device-runtime")),
                "{row:?}"
            );
        }
    }

    let (device_report, device_unmatched, _) = crate::test_cmd::run_package_with_options(
        &config,
        root,
        &options,
        DeviceSessionOptions::cpu(NonZeroU32::new(1)),
        None,
        false,
        false,
    )
    .expect("device package run with explicit CPU session");
    assert!(!device_unmatched);
    assert_eq!(device_report.passed(), 3, "{device_report:?}");
    assert_eq!(device_report.blocked(), 0, "{device_report:?}");
    assert_eq!(device_report.failed(), 0, "{device_report:?}");
}

#[test]
fn host_and_device_adapters_match_json_text_and_exit_status() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write_manifest(root, "report_parity", "\"rust\"");

    fs::write(
        root.join("src/cases.proba"),
        r#"+++ toml
locale = "en"
+++ faber
describe "suite" {
    test "normal" { assert 1 + 1 ≡ 2 }
    test "skipped" skip "deferred" { assert 1 ≡ 2 }
    test "failed" { assert 1 ≡ 2 }
}
"#,
    )
    .expect("cases.proba");
    fs::write(
        root.join("src/blocked.proba"),
        "fn unsupported(matrix<f32, [2, 3]> m) → any {\n    return m.invert()\n}\n\ntest \"blocked\" {\n    assert 1 ≡ 1\n}\n",
    )
    .expect("blocked.proba");

    let config = package_config(root);

    let scenarios = [
        (
            "normal",
            TestRunOptions {
                jobs: 1,
                filters: vec!["normal".to_owned()],
                ..TestRunOptions::default()
            },
            0,
            1,
            0,
            0,
            0,
        ),
        (
            "skipped",
            TestRunOptions {
                jobs: 1,
                filters: vec!["skipped".to_owned()],
                ..TestRunOptions::default()
            },
            0,
            0,
            0,
            0,
            1,
        ),
        (
            "failed",
            TestRunOptions {
                jobs: 1,
                filters: vec!["failed".to_owned()],
                ..TestRunOptions::default()
            },
            1,
            0,
            1,
            0,
            0,
        ),
        (
            "blocked",
            TestRunOptions {
                jobs: 1,
                filters: vec!["blocked".to_owned()],
                ..TestRunOptions::default()
            },
            1,
            0,
            0,
            1,
            0,
        ),
        (
            "list",
            TestRunOptions {
                list: true,
                ..TestRunOptions::default()
            },
            0,
            0,
            0,
            0,
            4,
        ),
        (
            "mixed",
            TestRunOptions {
                jobs: 1,
                ..TestRunOptions::default()
            },
            1,
            1,
            1,
            1,
            1,
        ),
    ];

    for (label, options, expected_exit, passed, failed, blocked, skipped) in scenarios {
        let (host_report, host_unmatched, _) =
            faber_cli_core::commands::test::run_package_with_options(
                &config, root, &options, None, false, false,
            )
            .expect("host adapter run");
        let (device_report, device_unmatched, _) = crate::test_cmd::run_package_with_options(
            &config,
            root,
            &options,
            DeviceSessionOptions::default(),
            None,
            false,
            false,
        )
        .expect("device adapter run");

        assert!(!host_unmatched, "{label}");
        assert!(!device_unmatched, "{label}");

        let host_exit = i32::from(!host_report.success());
        let device_exit = i32::from(!device_report.success());
        assert_eq!(host_exit, expected_exit, "{label}: host exit");
        assert_eq!(device_exit, expected_exit, "{label}: device exit");

        let host_meta = fixed_metadata(&host_report);
        let device_meta = fixed_metadata(&device_report);

        let host_json = roundtrip_json(&host_report, &host_meta, options.list);
        let device_json = roundtrip_json(&device_report, &device_meta, options.list);
        assert_eq!(host_json, device_json, "{label}: JSON mismatch");
        assert_eq!(host_json["passed"], passed, "{label}: passed count");
        assert_eq!(host_json["failed"], failed, "{label}: failed count");
        assert_eq!(host_json["blocked"], blocked, "{label}: blocked count");
        assert_eq!(host_json["skipped"], skipped, "{label}: skipped count");

        let host_text = capture_text(&host_report, false, &host_meta, options.list);
        let device_text = capture_text(&device_report, false, &device_meta, options.list);
        assert_eq!(host_text, device_text, "{label}: text snapshot mismatch");
    }
}

fn assert_adapters_agree(
    config: &radix::module::driver::Config,
    root: &Path,
    options: &TestRunOptions,
    filter: Option<&TestSourceFilter>,
    include_ignored: bool,
    focused: bool,
    expected_unmatched: bool,
) -> Vec<String> {
    let (host_report, host_unmatched, _) =
        faber_cli_core::commands::test::run_package_with_options(
            config,
            root,
            options,
            filter,
            include_ignored,
            focused,
        )
        .expect("host adapter succeeds");
    let (device_report, device_unmatched, _) = crate::test_cmd::run_package_with_options(
        config,
        root,
        options,
        DeviceSessionOptions::default(),
        filter,
        include_ignored,
        focused,
    )
    .expect("device adapter succeeds");

    assert_eq!(host_unmatched, expected_unmatched);
    assert_eq!(device_unmatched, expected_unmatched);
    let host_keys = selected_keys(&host_report);
    let device_keys = selected_keys(&device_report);
    assert_eq!(
        host_keys, device_keys,
        "adapters diverged for options={options:?} filter={filter:?} include_ignored={include_ignored} focused={focused}"
    );
    host_keys
}

#[test]
fn host_and_device_adapters_select_identical_names_and_order() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path();
    write_manifest(root, "selection_parity", "\"fhir\"");

    fs::write(
        root.join("src/alpha.proba"),
        r#"+++ toml
locale = "en"
+++ faber
describe "math" {
    test "adds" tag "fast" { assert 1 + 1 ≡ 2 }
    test "adds_more" { assert 2 + 2 ≡ 4 }
    test "skipped_math" skip "later" { assert 1 ≡ 2 }
}
"#,
    )
    .expect("alpha.proba");
    fs::write(
        root.join("src/beta.proba"),
        r#"+++ toml
locale = "en"
+++ faber
test "beta_root" { assert true }
describe "io" {
    test "reads" { assert true }
}
"#,
    )
    .expect("beta.proba");
    fs::write(
        root.join("src/excluded.proba"),
        r#"+++ toml
locale = "en"
+++ faber
test "should_exclude" { assert true }
"#,
    )
    .expect("excluded.proba");

    let config = package_config(root);
    let rel = |keys: Vec<String>| -> Vec<String> {
        let prefix = format!("{}/", root.display());
        keys.into_iter()
            .map(|k| k.strip_prefix(&prefix).unwrap_or(&k).to_owned())
            .collect()
    };

    let list_all = TestRunOptions {
        list: true,
        ..TestRunOptions::default()
    };
    assert_eq!(
        rel(assert_adapters_agree(
            &config, root, &list_all, None, false, false, false
        )),
        [
            "src/alpha.proba::math/adds",
            "src/alpha.proba::math/adds_more",
            "src/alpha.proba::math/skipped_math",
            "src/beta.proba::beta_root",
            "src/beta.proba::io/reads",
            "src/excluded.proba::should_exclude",
        ]
    );

    let include_exclude = TestSourceFilter {
        include: vec!["*.proba".to_owned()],
        exclude: vec!["*excluded*".to_owned()],
    };
    assert_eq!(
        rel(assert_adapters_agree(
            &config,
            root,
            &list_all,
            Some(&include_exclude),
            false,
            false,
            false,
        )),
        [
            "src/alpha.proba::math/adds",
            "src/alpha.proba::math/adds_more",
            "src/alpha.proba::math/skipped_math",
            "src/beta.proba::beta_root",
            "src/beta.proba::io/reads",
        ]
    );
    let unmatched = TestSourceFilter {
        include: vec!["src/does_not_exist.proba".to_owned()],
        exclude: vec![],
    };
    assert!(
        assert_adapters_agree(
            &config,
            root,
            &list_all,
            Some(&unmatched),
            false,
            false,
            true,
        )
        .is_empty()
    );

    let exact_match = TestRunOptions {
        list: true,
        filters: vec!["math/adds".to_owned()],
        exact: true,
        ..TestRunOptions::default()
    };
    assert_eq!(
        rel(assert_adapters_agree(
            &config,
            root,
            &exact_match,
            None,
            false,
            false,
            false,
        )),
        ["src/alpha.proba::math/adds"]
    );
    let file_scoped = TestRunOptions {
        list: true,
        filters: vec!["src/alpha.proba::adds_more".to_owned()],
        exact: false,
        ..TestRunOptions::default()
    };
    assert_eq!(
        rel(assert_adapters_agree(
            &config,
            root,
            &file_scoped,
            None,
            false,
            false,
            false,
        )),
        ["src/alpha.proba::math/adds_more"]
    );
    let with_skip = TestRunOptions {
        list: true,
        filters: vec!["add".to_owned()],
        skips: vec!["more".to_owned()],
        ..TestRunOptions::default()
    };
    assert_eq!(
        rel(assert_adapters_agree(
            &config, root, &with_skip, None, false, false, false,
        )),
        ["src/alpha.proba::math/adds"]
    );

    let tag_filter = TestRunOptions {
        list: true,
        filters: vec!["skipped_math".to_owned()],
        ..TestRunOptions::default()
    };
    for include_ignored in [false, true] {
        assert_eq!(
            rel(assert_adapters_agree(
                &config,
                root,
                &tag_filter,
                None,
                include_ignored,
                false,
                false,
            )),
            ["src/alpha.proba::math/skipped_math"]
        );
    }

    assert!(assert_adapters_agree(&config, root, &list_all, None, false, true, false).is_empty());

    let miss = TestRunOptions {
        list: true,
        filters: vec!["no_such_case".to_owned()],
        ..TestRunOptions::default()
    };
    assert!(assert_adapters_agree(&config, root, &miss, None, false, false, false).is_empty());

    let focus_dir = tempfile::tempdir().expect("focus tempdir");
    let focus_root = focus_dir.path();
    write_manifest(focus_root, "focus_parity", "\"fhir\"");
    fs::write(
        focus_root.join("src/a.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"unfocused_a\" { assert true }\ntest \"focused_a\" only { assert true }\n",
    )
    .expect("a.proba");
    fs::write(
        focus_root.join("src/b.proba"),
        "+++ toml\nlocale = \"en\"\n+++ faber\ntest \"unfocused_b\" { assert true }\n",
    )
    .expect("b.proba");
    let focus_config = package_config(focus_root);
    let focus_prefix = format!("{}/", focus_root.display());
    let focus_keys: Vec<String> = assert_adapters_agree(
        &focus_config,
        focus_root,
        &list_all,
        None,
        false,
        false,
        false,
    )
    .into_iter()
    .map(|k| k.strip_prefix(&focus_prefix).unwrap_or(&k).to_owned())
    .collect();
    assert_eq!(focus_keys, ["src/a.proba::focused_a"]);

    let run_opts = TestRunOptions {
        jobs: 1,
        filters: vec!["adds".to_owned(), "skipped_math".to_owned()],
        ..TestRunOptions::default()
    };
    for include_ignored in [false, true] {
        assert_eq!(
            rel(assert_adapters_agree(
                &config,
                root,
                &run_opts,
                None,
                include_ignored,
                false,
                false,
            )),
            [
                "src/alpha.proba::math/adds",
                "src/alpha.proba::math/adds_more",
                "src/alpha.proba::math/skipped_math",
            ]
        );
    }
}
