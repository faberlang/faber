use super::{
    CompilerIdentity, ScenarioResult, SelectedScenario, Size, TwinResult, band_for,
    interleaved_order, not_attempted_row, parse_manifest, percentile, pre_run_refusal,
    preflight_cause, preflight_or_rows, refuse_above_load_gate, render_table, run_report,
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
        "bench-suite",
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
    let temp = tempfile::tempdir().expect("temp perf root");
    let root = temp.path();
    std::fs::create_dir_all(root.join("receipts")).expect("receipts dir");

    let one = root.join("01-saxpy");
    std::fs::create_dir_all(one.join("faber")).expect("01-saxpy variant dir");
    std::fs::write(one.join("README.md"), "# 01-saxpy\n").expect("readme");
    std::fs::write(
        one.join("faber/faber.toml"),
        "[package]\nname = \"saxpy\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n",
    )
    .expect("faber.toml");
    std::fs::write(one.join("case.toml"), VALID).expect("01-saxpy case.toml");

    let two = root.join("02-fixed-input");
    std::fs::create_dir_all(two.join("faber")).expect("02-fixed-input variant dir");
    std::fs::write(two.join("README.md"), "# 02-fixed-input\n").expect("readme");
    std::fs::write(
        two.join("faber/faber.toml"),
        "[package]\nname = \"fixed\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n",
    )
    .expect("faber.toml");
    std::fs::write(two.join("input.txt"), "42\n").expect("fixed input");
    let two_manifest = VALID.replace(
        "[perf.input]\ncommand = \"printf '%s\\\\n' {size} > {output}\"",
        "[perf.input]\nfile = \"input.txt\"",
    );
    std::fs::write(two.join("case.toml"), &two_manifest).expect("02-fixed-input case.toml");

    for scenario in [&one, &two] {
        let text = std::fs::read_to_string(scenario.join("case.toml")).expect("scenario manifest");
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
    let manifests = super::discover_manifests(root).expect("manifest discovery");
    assert_eq!(manifests.len(), 2);
}

#[test]
fn bench_gpu_manifest_validation_covers_synthetic_suite() {
    let temp = tempfile::tempdir().expect("temp bench-gpu root");
    let root = temp.path();
    std::fs::create_dir_all(root.join("receipts")).expect("receipts dir");
    for name in [
        "01-saxpy",
        "02-grid-reduce",
        "03-scan",
        "04-gemm",
        "05-gemv",
        "06-rows",
        "07-a2-microsim",
        "09-placement",
        "extra-scenario",
    ] {
        let scenario = root.join(name);
        std::fs::create_dir_all(scenario.join("faber")).expect("variant dir");
        std::fs::write(scenario.join("README.md"), format!("# {name}\n")).expect("readme");
        std::fs::write(
            scenario.join("faber/faber.toml"),
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n"),
        )
        .expect("faber.toml");
        std::fs::write(scenario.join("case.toml"), VALID).expect("case.toml");
    }
    let expected = bench_gpu_expected_manifests(root).expect("documented bench-gpu scenarios");
    assert_eq!(
        expected.len(),
        9,
        "expected synthetic bench-gpu scenario manifest set"
    );
    validate_manifest_suite(root, &expected.into_iter().collect::<Vec<_>>())
        .expect("all documented scenarios have valid manifests");
}

#[test]
fn bench_gpu_manifest_validation_rejects_broken_suites() {
    let (temp, manifest) = bench_gpu_manifest_fixture();
    std::fs::remove_file(&manifest).expect("remove manifest");
    let error = validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest))
        .expect_err("missing manifest must fail");
    assert!(error.contains("case.toml"), "{error}");

    let (temp, manifest) = bench_gpu_manifest_fixture();
    std::fs::write(&manifest, "[perf\n").expect("write malformed manifest");
    assert!(validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest)).is_err());

    let (temp, manifest) = bench_gpu_manifest_fixture();
    std::fs::write(
        &manifest,
        "version = 1\nid = \"sample\"\ninput = \"faber\"\n",
    )
    .expect("write manifest without perf section");
    assert!(validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest)).is_err());

    let (temp, manifest) = bench_gpu_manifest_fixture();
    let invalid_variant = VALID.replace("directory = \"faber\"", "directory = \"missing\"");
    std::fs::write(&manifest, invalid_variant).expect("write invalid variant manifest");
    let error = validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest))
        .expect_err("missing variant package must fail");
    assert!(error.contains("variant"), "{error}");

    let (temp, manifest) = bench_gpu_manifest_fixture();
    let invalid_variant = VALID.replace("device = \"cpu\"", "device = \"unknown\"");
    std::fs::write(&manifest, invalid_variant).expect("write invalid variant manifest");
    assert!(validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest)).is_err());

    let (temp, manifest) = bench_gpu_manifest_fixture();
    let fixed_input = VALID.replace(
        "[perf.input]\ncommand = \"printf '%s\\\\n' {size} > {output}\"",
        "[perf.input]\nfile = \"input.txt\"",
    );
    assert_ne!(
        fixed_input, VALID,
        "fixed-input manifest fixture replacement"
    );
    std::fs::write(&manifest, fixed_input).expect("write fixed-input manifest");
    let error = validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest))
        .expect_err("missing fixed input must fail");
    assert!(error.contains("input.txt"), "{error}");

    let (temp, manifest) = bench_gpu_manifest_fixture();
    let unexpected = temp.path().join("undocumented");
    std::fs::create_dir_all(&unexpected).expect("undocumented scenario dir");
    std::fs::write(unexpected.join("case.toml"), VALID).expect("undocumented manifest");
    let error = validate_manifest_suite(temp.path(), std::slice::from_ref(&manifest))
        .expect_err("unexpected discovered manifest must fail");
    assert!(error.contains("discovery mismatch"), "{error}");
}

fn bench_gpu_expected_manifests(
    root: &std::path::Path,
) -> Result<std::collections::BTreeSet<std::path::PathBuf>, String> {
    let mut scenarios = std::collections::BTreeSet::new();
    for entry in std::fs::read_dir(root).map_err(|error| format!("{}: {error}", root.display()))? {
        let entry = entry.map_err(|error| format!("{}: {error}", root.display()))?;
        if entry
            .file_type()
            .map_err(|error| error.to_string())?
            .is_dir()
            && entry.file_name() != "receipts"
            && entry.path().join("README.md").is_file()
        {
            scenarios.insert(entry.path());
        }
    }
    for name in [
        "01-saxpy",
        "02-grid-reduce",
        "03-scan",
        "04-gemm",
        "05-gemv",
        "06-rows",
        "07-a2-microsim",
        "09-placement",
    ] {
        scenarios.insert(root.join(name));
    }
    Ok(scenarios
        .into_iter()
        .map(|scenario| scenario.join("case.toml"))
        .collect())
}

fn validate_manifest_suite(
    root: &std::path::Path,
    expected: &[std::path::PathBuf],
) -> Result<(), String> {
    for manifest_path in expected {
        let scenario = manifest_path.parent().expect("manifest scenario directory");
        let text = std::fs::read_to_string(manifest_path)
            .map_err(|error| format!("{}: cannot read case.toml: {error}", scenario.display()))?;
        let manifest = parse_manifest(&text)
            .map_err(|error| format!("{}: invalid case.toml: {error}", scenario.display()))?;
        let cases_root = scenario.join(&manifest.cases_dir);
        for variant in &manifest.variant {
            let package = cases_root.join(&variant.directory).join("faber.toml");
            if !package.is_file() {
                return Err(format!(
                    "{}: variant {} package manifest is missing: {}",
                    scenario.display(),
                    variant.name,
                    package.display()
                ));
            }
        }
        if let Some(input) = &manifest.input.file {
            let input_path = cases_root.join(input);
            if !input_path.is_file() {
                return Err(format!(
                    "{}: fixed input is missing: {}",
                    scenario.display(),
                    input_path.display()
                ));
            }
        }
    }

    let expected: std::collections::BTreeSet<_> = expected.iter().cloned().collect();
    let discovered: std::collections::BTreeSet<_> =
        super::discover_manifests(root)?.into_iter().collect();
    if expected != discovered {
        let missing: Vec<_> = expected.difference(&discovered).collect();
        let unexpected: Vec<_> = discovered.difference(&expected).collect();
        return Err(format!(
            "manifest discovery mismatch: missing {missing:?}; unexpected {unexpected:?}"
        ));
    }
    Ok(())
}

fn bench_gpu_manifest_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    let temp = tempfile::tempdir().expect("temp bench-gpu root");
    let scenario = temp.path().join("sample");
    std::fs::create_dir_all(scenario.join("faber")).expect("variant package directory");
    std::fs::write(scenario.join("README.md"), "# sample\n").expect("scenario README");
    std::fs::write(
        scenario.join("faber/faber.toml"),
        "[package]\nname = \"sample\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n",
    )
    .expect("variant package manifest");
    let manifest = scenario.join("case.toml");
    std::fs::write(&manifest, VALID).expect("valid scenario manifest");
    (temp, manifest)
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

/// The corpus timing path keeps the discarded warm-up's wall time as the cold `first_rep`
/// beside the sampled repetitions.
#[cfg(unix)]
#[test]
fn recorded_command_reports_first_rep_beside_sampled_repetitions() {
    let temp = tempfile::tempdir().expect("fake recorded-command directory");
    let script = "printf 'hi'";
    let (_variant, artifact) = fake_variant(&temp, "fake-recorded", script);
    let command = serde_json::json!({
        "argv": [artifact.to_string_lossy()],
        "cwd": temp.path().to_string_lossy(),
    });
    let (samples, first_rep, stdout) =
        super::time_recorded_command(&command, 1, 2, temp.path()).expect("recorded command runs");
    assert_eq!(samples.len(), 2);
    assert!(samples.iter().all(|sample| *sample > 0.0));
    let cold = first_rep.expect("the first run is reported");
    assert!(cold > 0.0);
    assert_eq!(stdout, b"hi");
    // A second receipt over the same command still verifies one stdout across all runs.
    let (again, cold_again, stdout_again) =
        super::time_recorded_command(&command, 1, 2, temp.path()).expect("recorded command reruns");
    assert_eq!(again.len(), 2);
    assert!(cold_again.expect("the rerun reports its first run") > 0.0);
    assert_eq!(stdout_again, b"hi");
}

/// Every timing the threaded clif-jit cell records is written on the same
/// three-decimal grid as `samples_ms` and `median_ms`.
#[cfg(unix)]
#[test]
fn threaded_clif_jit_cell_rounds_first_rep_like_samples_and_median() {
    let temp = tempfile::tempdir().expect("fake threaded-command directory");
    let (_variant, artifact) = fake_variant(&temp, "fake-threaded", "printf 'hi'");
    let command = serde_json::json!({
        "argv": [
            artifact.to_string_lossy(),
            "run",
            "--target",
            "clif-jit",
            "case.fab",
        ],
        "cwd": temp.path().to_string_lossy(),
    });
    let cell = super::time_threaded_clif_jit(&command, 2, b"hi", 1, 2, temp.path());
    assert_eq!(cell["status"], "pass");
    let on_grid = |value: f64| {
        let scaled = value * 1000.0;
        (scaled - scaled.round()).abs() < 1e-9
    };
    let first = cell["first_rep_ms"]
        .as_f64()
        .expect("the threaded cell records its cold run");
    assert!(
        on_grid(first),
        "first_rep_ms {first} is not rounded to 3 decimals"
    );
    for sample in cell["samples_ms"].as_array().expect("samples are recorded") {
        assert!(on_grid(sample.as_f64().expect("numeric sample")));
    }
    assert!(on_grid(
        cell["median_ms"]
            .as_f64()
            .expect("the threaded cell records its median")
    ));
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
        None,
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
        None,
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

fn perf_args(argv: &[&str]) -> crate::cli::PerfArgs {
    let cli = crate::cli::Cli::try_parse_from(std::iter::once("faber").chain(argv.iter().copied()))
        .expect("perf arguments");
    let Some(crate::cli::Command::Perf(args)) = cli.command else {
        panic!("expected perf arguments");
    };
    args
}

fn release_identity() -> CompilerIdentity {
    CompilerIdentity {
        path: "/bin/faber".to_owned(),
        sha256: "0".repeat(64),
        profile: "release",
    }
}

fn selected_scenario(name: &str) -> SelectedScenario {
    let manifest = parse_manifest(VALID).expect("scenario manifest");
    SelectedScenario {
        manifest_path: std::path::PathBuf::from(format!("/{name}/case.toml")),
        scenario_root: std::path::PathBuf::from(format!("/{name}")),
        manifest,
        size_name: "medium".to_owned(),
        size: Size {
            parameters: "2".to_owned(),
        },
        selected: Vec::new(),
    }
}

fn receipt_row(
    scenario: &str,
    variant: &str,
    median: f64,
    ratio_to_baseline: Option<f64>,
    twin_ratios: &[(&str, f64)],
) -> serde_json::Value {
    let ratios: serde_json::Map<String, serde_json::Value> = twin_ratios
        .iter()
        .map(|(name, ratio)| (name.to_string(), serde_json::json!(ratio)))
        .collect();
    serde_json::json!({
        "schema": 2,
        "scenario": scenario,
        "variant": variant,
        "device": "cpu",
        "size": "medium",
        "median_seconds": median,
        "ratio_to_baseline": ratio_to_baseline,
        "ratios": ratios,
        "twins": [],
        "check": "pass",
        "host": "studio",
        "windows_seconds": [[median]],
        "first_rep_seconds": [null],
    })
}

fn write_receipts(temp: &tempfile::TempDir, rows: &[serde_json::Value]) -> std::path::PathBuf {
    let path = temp.path().join("receipts.jsonl");
    let text = rows
        .iter()
        .map(|row| serde_json::to_string(row).expect("receipt row"))
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, text + "\n").expect("receipts file");
    path
}

#[derive(Clone, Debug, PartialEq)]
struct ParsedRow {
    case: String,
    variant: String,
    tier: String,
    host: String,
    ratio: Option<f64>,
    band: String,
    dominant: String,
}

fn parse_report_rows(markdown: &str) -> Vec<ParsedRow> {
    markdown
        .lines()
        .filter(|line| {
            line.starts_with("| ") && !line.contains("---") && !line.contains("| case |")
        })
        .map(|line| {
            let cells: Vec<&str> = line.trim_matches('|').split('|').map(str::trim).collect();
            assert_eq!(cells.len(), 7, "report row cells: {line}");
            ParsedRow {
                case: cells[0].to_owned(),
                variant: cells[1].to_owned(),
                tier: cells[2].to_owned(),
                host: cells[3].to_owned(),
                ratio: cells[4].parse::<f64>().ok(),
                band: cells[5].to_owned(),
                dominant: cells[6].to_owned(),
            }
        })
        .collect()
}

#[test]
fn cli_parses_require_host_report_and_out() {
    let args = perf_args(&[
        "perf",
        "bench-gpu-suite",
        "--require-host",
        "example-host",
        "--max-load",
        "2",
        "--json",
        "rows.jsonl",
    ]);
    assert_eq!(args.require_host.as_deref(), Some("example-host"));
    let report_args = perf_args(&["perf", "--report", "a.jsonl", "b.jsonl", "--output", "g.md"]);
    assert_eq!(report_args.report.len(), 2);
    assert_eq!(report_args.output, Some(std::path::PathBuf::from("g.md")));
    assert_eq!(report_args.directory, None);
    let short_out = perf_args(&["perf", "--report", "a.jsonl", "-o", "short.md"]);
    assert_eq!(short_out.output, Some(std::path::PathBuf::from("short.md")));
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "perf", "--output", "g.md"]).is_err(),
        "--output requires --report"
    );
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "perf", "-o", "g.md"]).is_err(),
        "-o requires --report"
    );
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "perf", "--report", "a.jsonl", "--out", "g.md"])
            .is_err(),
        "retired --out must be rejected"
    );
    assert!(
        crate::cli::Cli::try_parse_from(["faber", "perf", "dir", "--report", "a.jsonl"]).is_err(),
        "--report conflicts with a directory"
    );
    assert!(
        crate::cli::Cli::try_parse_from([
            "faber",
            "perf",
            "--report",
            "a.jsonl",
            "--require-host",
            "studio"
        ])
        .is_err(),
        "--report conflicts with --require-host"
    );
}

#[test]
fn report_bands_at_boundaries() {
    assert_eq!(band_for(1.25), "parity");
    assert_eq!(band_for(1.250001), "near");
    assert_eq!(band_for(2.0), "near");
    assert_eq!(band_for(2.000001), "gap");
    assert_eq!(band_for(5.0), "gap");
    assert_eq!(band_for(5.000001), "far");
}

#[test]
fn report_renders_baseline_and_twin_tiers_and_a_slow_ratio_exits_zero() {
    let temp = tempfile::tempdir().expect("temp directory");
    let receipts = write_receipts(
        &temp,
        &[receipt_row(
            "01-elementwise",
            "tensor",
            2.0,
            Some(10.0),
            &[("torch_mps", 4.0)],
        )],
    );
    let out = temp.path().join("report.md");
    let args = perf_args(&[
        "perf",
        "--report",
        receipts.to_str().expect("utf8 path"),
        "--output",
        out.to_str().expect("utf8 path"),
    ]);
    assert!(
        run_report(&args).is_ok(),
        "a slow ratio never affects the report exit status"
    );
    let rows = parse_report_rows(&std::fs::read_to_string(&out).expect("report file"));
    let baseline = rows
        .iter()
        .find(|row| row.tier == "baseline")
        .expect("baseline tier row");
    assert_eq!(baseline.case, "01-elementwise");
    assert_eq!(baseline.ratio, Some(10.0));
    assert_eq!(baseline.band, "far");
    let twin = rows
        .iter()
        .find(|row| row.tier == "torch_mps")
        .expect("twin tier row");
    assert_eq!(twin.ratio, Some(4.0));
    assert_eq!(twin.band, "gap");
}

#[test]
fn report_fail_row_exits_nonzero() {
    let temp = tempfile::tempdir().expect("temp directory");
    let mut row = receipt_row("01-elementwise", "tensor", 1.0, Some(1.0), &[]);
    row["check"] = serde_json::json!("fail");
    let receipts = write_receipts(&temp, &[row]);
    let args = perf_args(&["perf", "--report", receipts.to_str().expect("utf8 path")]);
    assert!(run_report(&args).is_err(), "a check=fail row must fail");
}

#[test]
fn report_not_attempted_row_is_carried_through_and_exits_nonzero() {
    let temp = tempfile::tempdir().expect("temp directory");
    let row = serde_json::json!({
        "schema": 2,
        "scenario": "01-elementwise",
        "size": "medium",
        "verdict": "not-attempted",
        "host": "studio",
        "cause": "power state is battery, expected ac",
    });
    let receipts = write_receipts(&temp, &[row]);
    let out = temp.path().join("report.md");
    let args = perf_args(&[
        "perf",
        "--report",
        receipts.to_str().expect("utf8 path"),
        "--output",
        out.to_str().expect("utf8 path"),
    ]);
    assert!(
        run_report(&args).is_err(),
        "a not-attempted row must fail the report"
    );
    let markdown = std::fs::read_to_string(&out).expect("report file");
    assert!(markdown.contains("NOT ATTEMPTED 01-elementwise on host studio"));
    assert!(markdown.contains("power state is battery, expected ac"));
}

#[test]
fn report_always_lists_case_08_blocked() {
    let temp = tempfile::tempdir().expect("temp directory");
    let receipts = write_receipts(&temp, &[]);
    let out = temp.path().join("report.md");
    let args = perf_args(&[
        "perf",
        "--report",
        receipts.to_str().expect("utf8 path"),
        "--output",
        out.to_str().expect("utf8 path"),
    ]);
    assert!(run_report(&args).is_ok());
    let rows = parse_report_rows(&std::fs::read_to_string(&out).expect("report file"));
    let blocked = rows
        .iter()
        .find(|row| row.case == "08-a2-full")
        .expect("blocked row");
    assert_eq!(blocked.band, "blocked");
}

#[test]
fn report_placement_rows_are_relative_to_p1() {
    let temp = tempfile::tempdir().expect("temp directory");
    let receipts = write_receipts(
        &temp,
        &[
            receipt_row("09-placement", "p1", 1.0, None, &[]),
            receipt_row("09-placement", "p8", 2.0, None, &[]),
            receipt_row("09-placement", "p32", 4.5, None, &[]),
        ],
    );
    let out = temp.path().join("report.md");
    let args = perf_args(&[
        "perf",
        "--report",
        receipts.to_str().expect("utf8 path"),
        "--output",
        out.to_str().expect("utf8 path"),
    ]);
    assert!(run_report(&args).is_ok());
    let rows = parse_report_rows(&std::fs::read_to_string(&out).expect("report file"));
    let ratio = |variant: &str| -> (f64, &str) {
        let row = rows
            .iter()
            .find(|row| row.variant == variant)
            .unwrap_or_else(|| panic!("{variant} row"));
        assert_eq!(row.case, "09-placement");
        assert_eq!(row.tier, "p1");
        (row.ratio.expect("ratio"), row.band.as_str())
    };
    assert_eq!(ratio("p1"), (1.0, "parity"));
    assert_eq!(ratio("p8"), (2.0, "near"));
    assert_eq!(ratio("p32"), (4.5, "gap"));
}

#[test]
fn report_launch_bound_rows_sort_with_case_07_ranking_within_it() {
    let temp = tempfile::tempdir().expect("temp directory");
    let mut gemv = receipt_row("07-gemv", "metal", 0.0001, Some(0.00005), &[]);
    gemv["windows_seconds"] = serde_json::json!([vec![0.000005_f64; 20]]);
    let elementwise = receipt_row("01-elementwise", "tensor", 0.5, Some(0.4), &[]);
    let receipts = write_receipts(&temp, &[gemv, elementwise]);
    let out = temp.path().join("report.md");
    let args = perf_args(&[
        "perf",
        "--report",
        receipts.to_str().expect("utf8 path"),
        "--output",
        out.to_str().expect("utf8 path"),
    ]);
    assert!(run_report(&args).is_ok());
    let rows = parse_report_rows(&std::fs::read_to_string(&out).expect("report file"));
    let launch_bound: Vec<&ParsedRow> = rows
        .iter()
        .filter(|row| row.dominant == "launch-bound")
        .collect();
    assert!(
        !launch_bound.is_empty() && launch_bound.iter().all(|row| row.case == "07-gemv"),
        "case 07 ranks within the launch-bound rows"
    );
    let position = |row: &ParsedRow| rows.iter().position(|candidate| candidate == row);
    let throughput = rows
        .iter()
        .find(|row| row.case == "01-elementwise")
        .expect("throughput row");
    assert_eq!(throughput.dominant, "throughput");
    assert!(
        position(throughput) < position(launch_bound[0]),
        "rows sort by dominant seconds, throughput first"
    );
}

#[test]
fn preflight_names_the_first_failing_cause_in_order() {
    let args = perf_args(&[
        "perf",
        "bench-gpu-suite",
        "--require-host",
        "studio",
        "--max-load",
        "2",
    ]);
    let scenarios = vec![selected_scenario("01-elementwise")];
    let debug_identity = CompilerIdentity {
        path: "/bin/faber".to_owned(),
        sha256: "0".repeat(64),
        profile: "debug",
    };
    assert_eq!(
        preflight_cause(
            &args,
            &scenarios,
            "battery",
            &[9.0],
            &release_identity(),
            true
        ),
        Some("power state is battery, expected ac".to_owned())
    );
    assert_eq!(
        preflight_cause(&args, &scenarios, "ac", &[3.0], &debug_identity, true),
        Some("refuse: 1-minute load average 3.00 exceeds --max-load 2.00".to_owned())
    );
    assert_eq!(
        preflight_cause(&args, &scenarios, "ac", &[1.0], &debug_identity, true),
        Some("compiler profile is debug, expected release".to_owned())
    );
    assert_eq!(
        preflight_cause(&args, &scenarios, "ac", &[1.0], &release_identity(), true),
        Some("git tree is dirty".to_owned())
    );
    assert_eq!(
        preflight_cause(&args, &scenarios, "ac", &[1.0], &release_identity(), false),
        None,
        "a clean cpu-only host with AC power, load within the gate, and a release compiler passes"
    );
}

#[test]
fn preflight_writes_one_not_attempted_row_per_scenario_and_fails() {
    let temp = tempfile::tempdir().expect("temp directory");
    let json = temp.path().join("rows.jsonl");
    let args = perf_args(&[
        "perf",
        "bench-gpu-suite",
        "--require-host",
        "studio",
        "--json",
        json.to_str().expect("utf8 path"),
    ]);
    let scenarios = vec![
        selected_scenario("01-elementwise"),
        selected_scenario("02-reduce"),
    ];
    let result = preflight_or_rows(
        &args,
        &scenarios,
        "studio",
        "battery",
        &[1.0],
        &release_identity(),
        false,
    );
    assert!(result.is_err(), "a failed preflight must fail the command");
    let text = std::fs::read_to_string(&json).expect("not-attempted rows");
    let rows: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSONL row"))
        .collect();
    assert_eq!(rows.len(), 2, "one row per selected scenario");
    for (row, scenario) in rows.iter().zip([&"01-elementwise", &"02-reduce"]) {
        assert_eq!(row["verdict"], "not-attempted");
        assert_eq!(row["host"], "studio");
        assert_eq!(row["cause"], "power state is battery, expected ac");
        assert_eq!(row["scenario"], *scenario);
    }
    let clean = temp.path().join("clean.jsonl");
    let clean_args = perf_args(&[
        "perf",
        "bench-gpu-suite",
        "--require-host",
        "studio",
        "--json",
        clean.to_str().expect("utf8 path"),
    ]);
    assert!(
        preflight_or_rows(
            &clean_args,
            &scenarios,
            "studio",
            "ac",
            &[1.0],
            &release_identity(),
            false,
        )
        .is_ok()
    );
    assert!(!clean.exists(), "a passing preflight writes no rows");
}

#[test]
fn require_host_with_load_above_the_gate_writes_rows_instead_of_refusing_early() {
    let temp = tempfile::tempdir().expect("temp directory");
    let json = temp.path().join("rows.jsonl");
    let args = perf_args(&[
        "perf",
        "bench-gpu-suite",
        "--require-host",
        "studio",
        "--max-load",
        "2",
        "--json",
        json.to_str().expect("utf8 path"),
    ]);
    let scenarios = vec![selected_scenario("01-elementwise")];
    let result = pre_run_refusal(&args, &scenarios, "ac", &[9.0], &release_identity(), false);
    let error = result.expect_err("a load above the gate must fail the command");
    assert_eq!(
        error,
        "require-host studio preflight failed: refuse: 1-minute load average 9.00 exceeds --max-load 2.00"
    );
    let text = std::fs::read_to_string(&json).expect("not-attempted rows before the refusal");
    let rows: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("JSONL row"))
        .collect();
    assert_eq!(rows.len(), 1, "one row per selected scenario");
    assert_eq!(rows[0]["verdict"], "not-attempted");
    assert_eq!(rows[0]["host"], "studio");
    assert_eq!(
        rows[0]["cause"],
        "refuse: 1-minute load average 9.00 exceeds --max-load 2.00"
    );
}

#[test]
fn bare_max_load_gate_refuses_without_writing_rows() {
    let temp = tempfile::tempdir().expect("temp directory");
    let json = temp.path().join("rows.jsonl");
    let args = perf_args(&[
        "perf",
        "bench-gpu-suite",
        "--max-load",
        "2",
        "--json",
        json.to_str().expect("utf8 path"),
    ]);
    let scenarios = vec![selected_scenario("01-elementwise")];
    let result = pre_run_refusal(&args, &scenarios, "ac", &[3.0], &release_identity(), false);
    assert_eq!(
        result.expect_err("the bare gate must fail the command"),
        "refuse: 1-minute load average 3.00 exceeds --max-load 2.00"
    );
    assert!(!json.exists(), "the bare gate writes no rows");
    assert!(refuse_above_load_gate(None, &[9.0]).is_ok());
    assert!(refuse_above_load_gate(Some(2.0), &[1.0]).is_ok());
    assert!(
        refuse_above_load_gate(Some(2.0), &[]).is_ok(),
        "no load reading never refuses"
    );
}

#[test]
fn not_attempted_row_names_the_declared_host_and_cause() {
    let scenario = selected_scenario("01-elementwise");
    let row = not_attempted_row(&scenario, "example-host", "git tree is dirty");
    assert_eq!(row["verdict"], "not-attempted");
    assert_eq!(row["host"], "example-host");
    assert_eq!(row["cause"], "git tree is dirty");
    assert_eq!(row["scenario"], "01-elementwise");
}

#[test]
fn resolve_commit_falls_back_to_embedded_commit_outside_git_checkout() {
    let temp = tempfile::tempdir().expect("temp directory");
    assert_eq!(
        super::resolve_commit_with(temp.path(), Some("abc1234")),
        "abc1234"
    );
    assert_eq!(
        super::resolve_commit_with(temp.path(), Some("  abc1234 \n")),
        "abc1234"
    );
    assert_eq!(super::resolve_commit_with(temp.path(), Some("")), "unknown");
    assert_eq!(super::resolve_commit_with(temp.path(), None), "unknown");
}

#[test]
fn source_policy_remote_perf_rejects_explicit_home_before_launch() {
    for provider in ["runpod", "droplet"] {
        let cli = crate::cli::Cli::try_parse_from([
            "faber",
            "perf",
            "suite",
            "--on",
            provider,
            "--library-home",
            "custom-home",
        ])
        .expect("parse perf");
        let Some(crate::cli::Command::Perf(args)) = cli.command else {
            panic!("expected perf");
        };
        assert_eq!(
            super::run_perf(&args).expect_err("remote override must be refused"),
            "--library-home is not supported with remote perf (--on)"
        );
    }
}

#[test]
fn strip_auxiliary_entry_sections_preserves_leading_toml_and_strips_test_sections() {
    let temp = tempfile::tempdir().expect("temp directory");
    let source = temp.path().join("src_pkg");
    let dest = temp.path().join("dst_pkg");
    std::fs::create_dir_all(source.join("src")).expect("create source dir");
    std::fs::create_dir_all(dest.join("src")).expect("create dest dir");
    std::fs::write(
        source.join("faber.toml"),
        "[package]\nname = \"demo\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .expect("write manifest");
    std::fs::write(
        dest.join("src/main.fab"),
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit { nota 1 }\n\n+++ faber test\nprobatio \"t\" { nota 2 }\n",
    )
    .expect("write entry");

    super::strip_auxiliary_entry_sections(&source, &dest).expect("leading toml + faber admitted");
    let stripped = std::fs::read_to_string(dest.join("src/main.fab")).expect("read stripped");
    assert_eq!(
        stripped,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit { nota 1 }\n\n"
    );

    std::fs::write(dest.join("src/main.fab"), "+++ toml\nlocale = \"la\"\n")
        .expect("write toml only");
    let err = super::strip_auxiliary_entry_sections(&source, &dest)
        .expect_err("toml without faber section must fail");
    assert!(err.contains("does not start with a Faber source section"));
}
