use super::{
    ScenarioResult, TwinResult, interleaved_order, parse_manifest, percentile, render_table,
    variant_passed,
};
use clap::Parser;
use std::process::Command;

const VALID: &str = r#"
version = 1
id = "sample"
input = "faber"

[perf]
cases_dir = "."
[perf.baseline]
setup = "echo setup"
run = "echo run"
[[perf.variant]]
name = "one"
directory = "faber"
device = "cpu"
[perf.input]
command = "printf '%s\\n' {size} > {output}"
[perf.sizes.smoke]
parameters = "1"
[perf.sizes.medium]
parameters = "2"
[perf.sizes.large]
parameters = "3"
[perf.check]
command = "cmp {output} {reference}"
[perf.timing]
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
    assert_eq!(
        args.directory,
        Some(std::path::PathBuf::from("performance"))
    );
    assert_eq!(args.size, "smoke");
    assert_eq!(args.variant.as_deref(), Some("scalar"));
    assert_eq!(args.reps, Some(2));
    assert_eq!(args.json, Some(std::path::PathBuf::from("perf.jsonl")));
    assert_eq!(args.on, Some(crate::cli::PerfRemote::Runpod));
}

#[test]
fn cli_parses_compare_and_corpus_perf_options() {
    let compare_cli =
        crate::cli::Cli::try_parse_from(["faber", "perf", "--compare", "base.json", "cand.json"])
            .expect("perf --compare arguments");
    let Some(crate::cli::Command::Perf(compare_args)) = compare_cli.command else {
        panic!("expected perf arguments");
    };
    assert_eq!(compare_args.directory, None);
    assert_eq!(
        compare_args.compare,
        vec![
            std::path::PathBuf::from("base.json"),
            std::path::PathBuf::from("cand.json")
        ]
    );

    let corpus_cli = crate::cli::Cli::try_parse_from([
        "faber",
        "perf",
        "corpus/bench",
        "--targets",
        "clif-jit,c",
        "--threads",
        "1,8",
        "--domain",
        "numerics",
        "--case",
        "integer-loop",
        "--warmup",
        "1",
        "--reps",
        "5",
        "--max-load",
        "4.0",
    ])
    .expect("corpus perf arguments");
    let Some(crate::cli::Command::Perf(c_args)) = corpus_cli.command else {
        panic!("expected perf arguments");
    };
    assert_eq!(c_args.targets, vec!["clif-jit", "c"]);
    assert_eq!(c_args.threads, vec![1, 8]);
    assert_eq!(c_args.domain, vec!["numerics"]);
    assert_eq!(c_args.case, vec!["integer-loop"]);
    assert_eq!(c_args.warmup, Some(1));
    assert_eq!(c_args.max_load, Some(4.0));
}

#[test]
fn compare_sample_maps_judges_gain_noise_and_regression() {
    let mut base = std::collections::BTreeMap::new();
    base.insert(
        "integer-loop/clif-jit".to_owned(),
        vec![100.0, 101.0, 100.0, 99.0, 100.0],
    );
    let mut cand_gain = std::collections::BTreeMap::new();
    cand_gain.insert(
        "integer-loop/clif-jit".to_owned(),
        vec![80.0, 81.0, 80.0, 79.0, 80.0],
    );
    let (verdicts, keep) = super::compare_sample_maps(&base, &cand_gain).expect("valid compare");
    assert!(keep);
    assert_eq!(verdicts[0].verdict, "gain");

    let mut cand_flat = std::collections::BTreeMap::new();
    cand_flat.insert(
        "integer-loop/clif-jit".to_owned(),
        vec![98.0, 99.0, 98.0, 97.0, 98.0],
    );
    let (verdicts_flat, keep_flat) =
        super::compare_sample_maps(&base, &cand_flat).expect("valid flat compare");
    assert!(!keep_flat);
    assert_eq!(verdicts_flat[0].verdict, "within-noise");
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
fn case_toml_with_perf_section_parses_and_extracts_window_ns() {
    let case_toml = r#"
version = 1
id = "01-saxpy"
category = "elementwise"
input = "faber"
args = ["-", "1", "1", "0", "32"]

[expect]
check_only = true

[perf]
protocol = "window_ns"
[perf.baseline]
setup = "echo setup"
run = "echo run"
[[perf.variant]]
name = "metal-lane"
directory = "faber"
device = "metal"
mode = "run-device"
[perf.input]
command = "printf '%s\\n' {size} > {output}"
[perf.sizes.smoke]
parameters = "1024"
[perf.sizes.medium]
parameters = "65536"
[perf.sizes.large]
parameters = "1048576"
[perf.check]
command = "cmp {output} {reference}"
[perf.timing]
warmups = 1
repetitions = 3
"#;
    let manifest = parse_manifest(case_toml).expect("valid case.toml with [perf]");
    assert_eq!(manifest.protocol, "window_ns");
    assert_eq!(manifest.variant[0].device, "metal");
    assert_eq!(manifest.variant[0].mode, "run-device");

    let stdout = b"gpu-perf: first_rep_ns 500000\ngpu-perf: window_ns 200000000\ngpu-perf: window_ns 400000000\n";
    let sample = super::extract_windows(stdout).expect("window_ns parsed");
    assert_eq!(sample.windows_s.len(), 2);
    assert_eq!(sample.first_rep_s, Some(0.0005));
    assert!((super::median(&sample.windows_s) - 0.3).abs() < 1e-9);
    let json_receipt = br#"gpu-perf: result {"windows_ns":[100000000,200000000]}"#;
    let parsed_json = super::extract_windows(json_receipt).expect("JSON result parsed");
    assert_eq!(parsed_json.windows_s, [0.1, 0.2]);
}

#[test]
fn every_documented_performance_scenario_has_a_valid_manifest() {
    let bench_gpu =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/bench-gpu");
    let mut scenario_count = 0;
    for entry in std::fs::read_dir(&bench_gpu).expect("corpus/bench-gpu directory") {
        let scenario = entry.expect("scenario entry").path();
        if !scenario.is_dir() {
            continue;
        }
        let manifest_path = scenario.join("case.toml");
        if !manifest_path.is_file() {
            assert!(
                !scenario.join("README.md").is_file(),
                "documented scenario {} must have case.toml",
                scenario.display()
            );
            continue;
        }
        scenario_count += 1;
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
    let manifests = super::discover_manifests(&bench_gpu).expect("manifest discovery");
    assert_eq!(manifests.len(), scenario_count);
    assert_eq!(scenario_count, 22);
}

#[test]
fn manifest_rejects_missing_required_keys_and_unknown_keys() {
    let missing = VALID.replace("run = \"echo run\"\n", "");
    assert!(
        parse_manifest(&missing).is_err(),
        "missing baseline run must fail"
    );

    let unknown_root = VALID.replace("[perf.baseline]", "unrecognized = true\n[perf.baseline]");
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
    let missing_large = VALID.replace("[perf.sizes.large]\nparameters = \"3\"\n", "");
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

#[cfg(unix)]
fn fake_variant(
    temp: &tempfile::TempDir,
    name: &str,
    script: &str,
) -> (super::Variant, std::path::PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let artifact = temp.path().join(name);
    std::fs::write(&artifact, format!("#!/bin/sh\n{script}\n")).expect("fake executable");
    let mut permissions = std::fs::metadata(&artifact)
        .expect("fake metadata")
        .permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&artifact, permissions).expect("make fake executable");
    (
        super::Variant {
            name: name.to_owned(),
            directory: std::path::PathBuf::from("fake"),
            build_flags: Vec::new(),
            device: "cpu".to_owned(),
            mode: "build-rust".to_owned(),
        },
        artifact,
    )
}

#[cfg(unix)]
#[test]
fn window_protocol_keeps_all_fake_process_windows_and_first_rep() {
    let temp = tempfile::tempdir().expect("fake variant directory");
    let script = "printf 'gpu-perf: first_rep_ns 1234000\\n'; i=1; while [ $i -le 10 ]; do printf 'gpu-perf: window_ns %s\\n' $((i * 100000000)); i=$((i + 1)); done";
    let (variant, artifact) = fake_variant(&temp, "fake-windows", script);
    let input = temp.path().join("input");
    let output = temp.path().join("output");
    std::fs::write(&input, "").expect("input");
    let sample = super::run_variant(
        &std::env::current_exe().expect("test executable"),
        &variant,
        &artifact,
        "window_ns",
        &input,
        &output,
        temp.path(),
        temp.path(),
    )
    .expect("variant windows");
    assert_eq!(sample.windows_s.len(), 10);
    assert_eq!(sample.first_rep_s, Some(0.001234));
    assert!((sample.seconds - 0.55).abs() < 1e-9);
}

#[cfg(unix)]
#[test]
fn window_protocol_rejects_fake_variant_without_windows() {
    let temp = tempfile::tempdir().expect("fake variant directory");
    let (variant, artifact) = fake_variant(&temp, "silent-variant", "printf 'no receipt\\n'");
    let input = temp.path().join("input");
    let output = temp.path().join("output");
    std::fs::write(&input, "").expect("input");
    let result = super::run_variant(
        &std::env::current_exe().expect("test executable"),
        &variant,
        &artifact,
        "window_ns",
        &input,
        &output,
        temp.path(),
        temp.path(),
    );
    assert!(result.is_err());
    assert!(
        result
            .expect_err("no window receipt must fail")
            .contains("silent-variant")
    );
}

#[test]
fn window_protocol_allows_silent_untimed_baseline_without_wall_sample() {
    let temp = tempfile::tempdir().expect("fake baseline directory");
    let input = temp.path().join("input");
    let output = temp.path().join("oracle.out");
    std::fs::write(&input, "").expect("input");
    let sample = super::run_one(
        "oracle",
        "printf 'oracle\\n' > {output}",
        "window_ns",
        temp.path(),
        temp.path(),
        &input,
        &output,
        "smoke",
        "1",
        temp.path(),
        false,
    )
    .expect("silent oracle baseline is allowed");
    assert!(sample.is_none());
    assert!(!super::baseline_is_timed("window_ns", sample.as_ref()));
    let timed_output = temp.path().join("timed.out");
    let timed_result = super::run_one(
        "baseline",
        "printf 'oracle\\n' > {output}",
        "window_ns",
        temp.path(),
        temp.path(),
        &input,
        &timed_output,
        "smoke",
        "1",
        temp.path(),
        true,
    );
    assert!(timed_result.is_err());

    let row = ScenarioResult {
        name: "placement".to_owned(),
        variant: "metal".to_owned(),
        size: "smoke".to_owned(),
        baseline_samples: Vec::new(),
        samples: vec![0.25],
        windows_seconds: vec![vec![0.2, 0.3]],
        baseline_windows_seconds: Vec::new(),
        first_rep_seconds: vec![Some(0.01)],
        ratios: std::collections::BTreeMap::new(),
        twins: Vec::new(),
        baseline_timed: false,
        passed: true,
        commit: "head".to_owned(),
        git_dirty: false,
        compiler: super::compiler_identity().expect("compiler identity"),
        power: super::power_state(),
        host: "test".to_owned(),
        load_average: Vec::new(),
    };
    let json = serde_json::to_value(super::json_row(&row, "metal")).expect("untimed JSON row");
    assert_eq!(json["baseline_timed"], false);
    assert_eq!(json["baseline_samples_seconds"], serde_json::json!([]));
    assert!(json["ratio_to_baseline"].is_null());
}

#[test]
fn percentile_and_table_report_ratio_and_check_verdict() {
    let result = ScenarioResult {
        name: "sample".to_owned(),
        variant: "fast".to_owned(),
        size: "smoke".to_owned(),
        baseline_samples: vec![2.0, 4.0, 6.0],
        samples: vec![4.0, 8.0, 12.0],
        windows_seconds: Vec::new(),
        baseline_windows_seconds: Vec::new(),
        first_rep_seconds: Vec::new(),
        ratios: std::collections::BTreeMap::new(),
        twins: Vec::new(),
        baseline_timed: true,
        passed: false,
        commit: "abc".to_owned(),
        git_dirty: true,
        compiler: super::compiler_identity().expect("compiler identity"),
        power: super::power_state(),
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
        windows_seconds: vec![vec![2.0, 3.0]],
        baseline_windows_seconds: vec![vec![1.0, 2.0]],
        first_rep_seconds: vec![Some(0.1)],
        ratios: std::collections::BTreeMap::new(),
        twins: Vec::new(),
        baseline_timed: true,
        passed: true,
        commit: "commit".to_owned(),
        git_dirty: true,
        compiler: super::compiler_identity().expect("compiler identity"),
        power: super::power_state(),
        host: "host".to_owned(),
        load_average: vec![0.5, 1.0, 1.5],
    };
    let json = serde_json::to_value(super::json_row(&row, "cpu")).expect("JSON row");
    assert_eq!(json["samples_seconds"], serde_json::json!([2.0, 3.0]));
    assert_eq!(json["windows_seconds"], serde_json::json!([[2.0, 3.0]]));
    assert_eq!(
        json["baseline_windows_seconds"],
        serde_json::json!([[1.0, 2.0]])
    );
    assert_eq!(json["first_rep_seconds"], serde_json::json!([0.1]));
    assert_eq!(json["schema"], 2);
    assert_eq!(json["git"]["dirty"], true);
    let compiler_hash = json["compiler"]["sha256"].as_str().unwrap();
    assert_eq!(compiler_hash.len(), 64);
    assert!(compiler_hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert_eq!(json["commit"], "commit");
    assert_eq!(json["host"], "host");
    assert_eq!(
        json["load_average_at_start"],
        serde_json::json!([0.5, 1.0, 1.5])
    );
}

fn twin_manifest() -> String {
    format!(
        "{VALID}\n[[perf.twin]]\nname = \"torch_mps\"\nrun = \"python3 twin/torch_mps.py {{input}} {{output}}\"\n"
    )
}

fn fake_twin_result(name: &str, samples: Vec<f64>, passed: bool) -> TwinResult {
    TwinResult {
        name: name.to_owned(),
        samples,
        windows_seconds: vec![vec![0.1, 0.2]],
        first_rep_seconds: vec![Some(0.01)],
        passed,
    }
}

fn fake_scenario_result(
    passed: bool,
    samples: Vec<f64>,
    ratios: std::collections::BTreeMap<String, f64>,
    twins: Vec<TwinResult>,
) -> ScenarioResult {
    ScenarioResult {
        name: "01-saxpy".to_owned(),
        variant: "metal".to_owned(),
        size: "smoke".to_owned(),
        baseline_samples: vec![1.0, 2.0, 3.0],
        samples,
        windows_seconds: Vec::new(),
        baseline_windows_seconds: Vec::new(),
        first_rep_seconds: Vec::new(),
        ratios,
        twins,
        baseline_timed: true,
        passed,
        commit: "commit".to_owned(),
        git_dirty: false,
        compiler: super::compiler_identity().expect("compiler identity"),
        power: super::power_state(),
        host: "host".to_owned(),
        load_average: Vec::new(),
    }
}

#[test]
fn manifest_parses_optional_twin_entries() {
    let manifest = parse_manifest(&twin_manifest()).expect("valid manifest with a twin");
    assert_eq!(manifest.twin.len(), 1);
    assert_eq!(manifest.twin[0].name, "torch_mps");
    assert_eq!(
        manifest.twin[0].run,
        "python3 twin/torch_mps.py {input} {output}"
    );

    let without_twin = parse_manifest(VALID).expect("valid manifest without twins");
    assert!(without_twin.twin.is_empty());
}

#[test]
fn manifest_rejects_unknown_twin_keys_and_duplicate_twin_names() {
    let unknown_key =
        twin_manifest().replace("run = \"python3", "tier = \"primary\"\nrun = \"python3");
    assert!(
        parse_manifest(&unknown_key).is_err(),
        "unknown key inside [[perf.twin]] must fail"
    );

    let duplicate_name = format!(
        "{}[[perf.twin]]\nname = \"torch_mps\"\nrun = \"echo again\"\n",
        twin_manifest()
    );
    assert!(
        parse_manifest(&duplicate_name).is_err(),
        "duplicate twin name must fail"
    );

    let empty_run = twin_manifest().replace(
        "run = \"python3 twin/torch_mps.py {input} {output}\"",
        "run = \" \"",
    );
    assert!(
        parse_manifest(&empty_run).is_err(),
        "empty twin run must fail"
    );
}

#[test]
fn twin_windows_and_ratios_are_recorded() {
    let temp = tempfile::tempdir().expect("fake twin directory");
    let input = temp.path().join("input");
    let output = temp.path().join("twin.out");
    std::fs::write(&input, "").expect("input");
    let script = "printf 'out\\n' > {output}; printf 'gpu-perf: first_rep_ns 2000000\\n'; i=1; while [ $i -le 10 ]; do printf 'gpu-perf: window_ns %s\\n' $((i * 100000000)); i=$((i + 1)); done";
    let sample = super::run_one(
        "torch_mps",
        script,
        "window_ns",
        temp.path(),
        temp.path(),
        &input,
        &output,
        "smoke",
        "1",
        temp.path(),
        true,
    )
    .expect("twin windows")
    .expect("twin sample");
    assert_eq!(sample.windows_s.len(), 10);
    assert_eq!(sample.first_rep_s, Some(0.002));
    assert!((sample.seconds - 0.55).abs() < 1e-9);

    let twin = TwinResult {
        name: "torch_mps".to_owned(),
        samples: vec![sample.seconds],
        windows_seconds: vec![sample.windows_s.clone()],
        first_rep_seconds: vec![sample.first_rep_s],
        passed: true,
    };
    let ratios = super::twin_ratios(&[1.1], std::slice::from_ref(&twin));
    assert!((ratios["torch_mps"] - 2.0).abs() < 1e-9);

    let result = fake_scenario_result(true, vec![1.1], ratios, vec![twin]);
    let json = serde_json::to_value(super::json_row(&result, "metal")).expect("twin JSON row");
    let ratio = json["ratios"]["torch_mps"].as_f64().expect("ratio");
    assert!((ratio - 2.0).abs() < 1e-9);
    assert_eq!(json["twins"][0]["name"], "torch_mps");
    assert_eq!(
        json["twins"][0]["windows_seconds"],
        serde_json::json!([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]])
    );
    assert_eq!(
        json["twins"][0]["first_rep_seconds"],
        serde_json::json!([0.002])
    );
    assert_eq!(json["twins"][0]["check"], "pass");
}

#[test]
fn twin_output_failing_the_check_fails_the_scenario() {
    let temp = tempfile::tempdir().expect("fake twin directory");
    let input = temp.path().join("input");
    let reference = temp.path().join("reference.out");
    let output = temp.path().join("twin.out");
    std::fs::write(&input, "").expect("input");
    std::fs::write(&reference, "expected\n").expect("reference");
    std::fs::write(&output, "different\n").expect("twin output");
    let passed = super::check_one(
        "cmp {output} {reference}",
        temp.path(),
        temp.path(),
        &output,
        &reference,
        &input,
        "smoke",
        "1",
        temp.path(),
    )
    .expect("twin check");
    assert!(!passed, "mismatched twin output must fail its check");

    let twin = fake_twin_result("torch_mps", vec![0.5], passed);
    assert!(
        !variant_passed(true, true, std::slice::from_ref(&twin)),
        "a failed twin check must fail the scenario"
    );
    let result = fake_scenario_result(
        variant_passed(true, true, std::slice::from_ref(&twin)),
        vec![0.5],
        std::collections::BTreeMap::new(),
        vec![twin.clone()],
    );
    let json = serde_json::to_value(super::json_row(&result, "metal")).expect("twin JSON row");
    assert_eq!(json["check"], "fail");
    assert_eq!(json["twins"][0]["check"], "fail");
}
