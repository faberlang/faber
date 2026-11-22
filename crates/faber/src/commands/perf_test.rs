use super::{ScenarioResult, interleaved_order, parse_manifest, percentile, render_table};
use clap::Parser;
use std::process::Command;

const VALID: &str = r#"
version = 1
cases_dir = "."
[baseline]
setup = "echo setup"
run = "echo run"
[[variant]]
name = "one"
directory = "faber"
device = "cpu"
[input]
command = "printf '%s\\n' {size} > {output}"
[sizes.smoke]
parameters = "1"
[sizes.medium]
parameters = "2"
[sizes.large]
parameters = "3"
[check]
command = "cmp {output} {reference}"
[timing]
warmups = 1
repetitions = 3
"#;

#[test]
fn cli_parses_perf_options() {
    let cli = crate::cli::Cli::try_parse_from([
        "faber",
        "perf",
        "performance",
        "--size",
        "smoke",
        "--variant",
        "scalar",
        "--reps",
        "2",
        "--json",
        "perf.jsonl",
        "--on",
        "runpod",
    ])
    .expect("perf command arguments");
    let Some(crate::cli::Command::Perf(args)) = cli.command else {
        panic!("expected perf arguments");
    };
    assert_eq!(args.directory, std::path::PathBuf::from("performance"));
    assert_eq!(args.size, "smoke");
    assert_eq!(args.variant.as_deref(), Some("scalar"));
    assert_eq!(args.reps, Some(2));
    assert_eq!(args.json, Some(std::path::PathBuf::from("perf.jsonl")));
    assert_eq!(args.on, Some(crate::cli::PerfRemote::Runpod));
}

#[test]
fn cli_parses_droplet_remote_perf() {
    let cli = crate::cli::Cli::try_parse_from(["faber", "perf", "performance", "--on", "droplet"])
        .expect("remote perf arguments");
    let Some(crate::cli::Command::Perf(args)) = cli.command else {
        panic!("expected perf arguments");
    };
    assert_eq!(args.on, Some(crate::cli::PerfRemote::Droplet));
}

#[test]
fn manifest_parses_all_declared_keys_and_optional_build_flags() {
    let with_flags = VALID.replace(
        "device = \"cpu\"",
        "device = \"gpu\"\nbuild_flags = [\"--deny-warnings\"]",
    );
    let manifest = parse_manifest(&with_flags).expect("valid strict perf manifest");
    assert_eq!(manifest.variant[0].build_flags, ["--deny-warnings"]);
    assert_eq!(manifest.variant[0].device, "gpu");
}

#[test]
fn every_documented_performance_scenario_has_a_valid_manifest() {
    let performance =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../performance");
    let mut scenario_count = 0;
    for entry in std::fs::read_dir(&performance).expect("performance directory") {
        let scenario = entry.expect("scenario entry").path();
        if !scenario.join("README.md").is_file() {
            continue;
        }
        scenario_count += 1;
        let manifest_path = scenario.join("perf.toml");
        assert!(
            manifest_path.is_file(),
            "documented scenario {} must have perf.toml",
            scenario.display()
        );
        let text = std::fs::read_to_string(&manifest_path).expect("scenario manifest");
        let manifest = parse_manifest(&text).expect("valid scenario manifest");
        let cases_root = scenario.join(&manifest.cases_dir);
        for variant in manifest.variant {
            assert!(
                cases_root
                    .join(variant.directory)
                    .join("faber.toml")
                    .is_file(),
                "{} variant {} must refer to a Faber package",
                scenario.display(),
                variant.name
            );
        }
        if let Some(input) = manifest.input.file {
            assert!(cases_root.join(input).is_file(), "fixed input must exist");
        }
    }
    let manifests = super::discover_manifests(&performance).expect("manifest discovery");
    assert_eq!(manifests.len(), scenario_count);
}

#[test]
fn manifest_rejects_missing_required_keys_and_unknown_keys() {
    let missing = VALID.replace("run = \"echo run\"\n", "");
    assert!(
        parse_manifest(&missing).is_err(),
        "missing baseline run must fail"
    );

    let unknown_root = VALID.replace("[baseline]", "unrecognized = true\n[baseline]");
    assert!(
        parse_manifest(&unknown_root).is_err(),
        "unknown root key must fail"
    );

    let unknown_nested = VALID.replace("device = \"cpu\"", "device = \"cpu\"\nextra = true");
    assert!(
        parse_manifest(&unknown_nested).is_err(),
        "unknown variant key must fail"
    );
}

#[test]
fn manifest_rejects_incomplete_size_grid_and_unsafe_package_paths() {
    let missing_large = VALID.replace("[sizes.large]\nparameters = \"3\"\n", "");
    assert!(parse_manifest(&missing_large).is_err());
    let unsafe_path = VALID.replace("directory = \"faber\"", "directory = \"../faber\"");
    assert!(parse_manifest(&unsafe_path).is_err());
}

#[test]
#[ignore = "toolchain test: spawns a shell; run with scripta/toolchain-tests"]
fn fake_processes_run_in_rotating_interleaved_order() {
    let participants = vec![
        "baseline".to_owned(),
        "faber-a".to_owned(),
        "faber-b".to_owned(),
    ];
    let mut observed = Vec::new();
    for round in 0..3 {
        for name in interleaved_order(&participants, round) {
            let output = Command::new("sh")
                .args(["-c", "printf '%s' \"$1\"", "fake-perf", &name])
                .output()
                .expect("fake participant process");
            assert!(output.status.success());
            observed.push(String::from_utf8(output.stdout).expect("fake output"));
        }
    }
    assert_eq!(
        observed,
        [
            "baseline", "faber-a", "faber-b", "faber-a", "faber-b", "baseline", "faber-b",
            "baseline", "faber-a",
        ]
    );
}

#[test]
fn percentile_and_table_report_ratio_and_check_verdict() {
    let result = ScenarioResult {
        name: "sample".to_owned(),
        variant: "fast".to_owned(),
        size: "smoke".to_owned(),
        baseline_samples: vec![2.0, 4.0, 6.0],
        samples: vec![4.0, 8.0, 12.0],
        passed: false,
        commit: "abc".to_owned(),
        host: "studio".to_owned(),
        load_average: vec![1.0, 2.0, 3.0],
    };
    assert!((percentile(&result.samples, 0.1) - 4.8).abs() < f64::EPSILON * 10.0);
    let table = render_table(&[result]);
    assert!(table.contains("above 1 means Faber is slower"));
    assert!(table.contains("| sample/fast | 8.000000 | 4.800000 | 11.200000 | 2.000 | FAIL |"));
}

#[test]
fn shell_commands_receive_current_faber_executable_path() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let path = scratch.path();
    let output = super::execute_shell_raw(
        "test -x \"$FABER_BIN\"",
        path,
        path,
        &path.join("input"),
        &path.join("output"),
        &path.join("reference"),
        "smoke",
        "1",
        path,
    )
    .expect("shell command");
    assert!(output.status.success());
}

#[test]
fn jsonl_rows_retain_host_load_and_all_measurements() {
    let row = ScenarioResult {
        name: "sample".to_owned(),
        variant: "loop".to_owned(),
        size: "smoke".to_owned(),
        baseline_samples: vec![1.0, 2.0],
        samples: vec![2.0, 3.0],
        passed: true,
        commit: "commit".to_owned(),
        host: "host".to_owned(),
        load_average: vec![0.5, 1.0, 1.5],
    };
    let json = serde_json::to_value(super::json_row(&row, "cpu")).expect("JSON row");
    assert_eq!(json["samples_seconds"], serde_json::json!([2.0, 3.0]));
    assert_eq!(json["commit"], "commit");
    assert_eq!(json["host"], "host");
    assert_eq!(
        json["load_average_at_start"],
        serde_json::json!([0.5, 1.0, 1.5])
    );
}
