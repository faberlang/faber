//! Per-directory performance manifest loading, release builds, and interleaved comparisons for
//! `faber perf`.
//!
//! `perf.toml` is a strict version-1 manifest with `cases_dir` (relative root for package/input
//! paths), `[baseline]`, `[[variant]]`, `[input]`, `[sizes.smoke|medium|large]`, `[check]`, and
//! `[timing]`; unknown keys are rejected. `[baseline]` requires `setup` and `run` shell commands;
//! setup is invoked once per scenario and must be idempotent, while run receives `{input}`,
//! `{output}`, and `{size}` substitutions. `[[variant]]` requires a unique `name`, a relative Faber
//! package `directory`, and a `device` of `cpu` or `gpu`; optional `build_flags` is an array of
//! extra arguments to `faber build` (which always gets `--release`).
//! `[input]` requires exactly one of `command` or `file`: command generates `{input}` and accepts
//! `{output}` and `{size}`, while file is copied to a temporary input. `[sizes.smoke]`,
//! `[sizes.medium]`, and `[sizes.large]` each require a `parameters` string. It is made available
//! as `{size}` and is split on whitespace into Faber executable arguments. `[check]` requires a
//! command that compares `{output}` with `{reference}` for `{input}`; `{size}` is also available.
//! `{size_name}`, `{scratch}`, and `{root}` are also available to shell commands for selecting
//! scenario-specific helpers and temporary files. Shell commands also receive the path to the
//! running Faber executable in `FABER_BIN`, so baseline setup can build a baseline package.
//! Temporary build copies retain only the entry's first Faber code section, so accompanying test
//! and golden-output sections do not create duplicate package sections in the benchmark executable. `[timing]` requires nonnegative `warmups` and positive `repetitions`; `--reps` overrides the
//! latter. All commands run from the scenario directory through `/bin/sh`; paths substituted into
//! command strings are shell-quoted. Build scratch and generated package copies live under TMPDIR.
//!
//! A directory containing `perf.toml` runs that scenario; a parent directory discovers every
//! descendant manifest. Setup runs once, variants compile in release, and each warm-up and measured
//! repetition executes baseline and selected variants in fresh processes in a rotating interleaved
//! order. Warm-ups are discarded. Every generated output, including warm-ups and the reference,
//! is checked outside its timed interval. Check failures are reported in the table and make the
//! command fail; timing values are observations and never gate success. JSON output is JSONL, one
//! row per variant, and carries all samples, summary statistics, commit, host, and start load. The
//! manifest loader, directory walker, bounded process-group runner, and JSONL writer are shared
//! with `faber corpus`; timing, the comparison table, and performance-specific ratio summaries are
//! owned by `faber perf`.

use super::corpus::shared::{self, ChildError, directory_entries, parse_toml, run_bounded};
use crate::cli::PerfArgs;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::Duration;
use std::time::Instant;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    cases_dir: PathBuf,
    baseline: Baseline,
    variant: Vec<Variant>,
    input: Input,
    sizes: BTreeMap<String, Size>,
    check: Check,
    timing: Timing,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Baseline {
    setup: String,
    run: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Variant {
    name: String,
    directory: PathBuf,
    #[serde(default)]
    build_flags: Vec<String>,
    device: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    command: Option<String>,
    file: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Size {
    parameters: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Check {
    command: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Timing {
    warmups: usize,
    repetitions: usize,
}

#[derive(Clone, Debug)]
struct ScenarioResult {
    name: String,
    variant: String,
    size: String,
    baseline_samples: Vec<f64>,
    samples: Vec<f64>,
    passed: bool,
    commit: String,
    host: String,
    load_average: Vec<f64>,
}

#[derive(Serialize)]
struct JsonRow<'a> {
    scenario: &'a str,
    variant: &'a str,
    device: &'a str,
    size: &'a str,
    baseline_samples_seconds: &'a [f64],
    samples_seconds: &'a [f64],
    baseline_median_seconds: f64,
    median_seconds: f64,
    p10_seconds: f64,
    p90_seconds: f64,
    ratio_to_baseline: f64,
    check: &'static str,
    commit: &'a str,
    host: &'a str,
    load_average_at_start: &'a [f64],
}

/// Parse and reject malformed or incomplete scenario manifests before performing any effects.
fn parse_manifest(text: &str) -> Result<Manifest, String> {
    let manifest: Manifest = parse_toml(text, "invalid perf.toml")?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    if manifest.version != 1 {
        return Err(format!(
            "unsupported perf.toml version {}",
            manifest.version
        ));
    }
    validate_cases_dir(&manifest.cases_dir)?;
    if manifest.baseline.setup.trim().is_empty() || manifest.baseline.run.trim().is_empty() {
        return Err("[baseline].setup and [baseline].run must not be empty".to_owned());
    }
    if manifest.variant.is_empty() {
        return Err("at least one [[variant]] entry is required".to_owned());
    }
    let mut names = BTreeSet::new();
    for variant in &manifest.variant {
        if variant.name.trim().is_empty()
            || !variant.name.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
            })
            || !names.insert(&variant.name)
        {
            return Err(format!(
                "variant name is empty or duplicated: {:?}",
                variant.name
            ));
        }
        validate_relative_path(&variant.directory, "variant.directory")?;
        if !matches!(variant.device.as_str(), "cpu" | "gpu") {
            return Err(format!(
                "variant {} device must be cpu or gpu",
                variant.name
            ));
        }
    }
    if manifest.input.command.is_some() == manifest.input.file.is_some() {
        return Err("[input] requires exactly one of command or file".to_owned());
    }
    if let Some(command) = &manifest.input.command {
        if command.trim().is_empty() {
            return Err("[input].command must not be empty".to_owned());
        }
    }
    if let Some(file) = &manifest.input.file {
        validate_relative_path(file, "input.file")?;
    }
    let expected_sizes =
        BTreeSet::from(["smoke".to_owned(), "medium".to_owned(), "large".to_owned()]);
    if manifest.sizes.keys().cloned().collect::<BTreeSet<_>>() != expected_sizes {
        return Err("[sizes] must define exactly smoke, medium, and large".to_owned());
    }
    if manifest
        .sizes
        .values()
        .any(|size| size.parameters.trim().is_empty())
    {
        return Err("size parameters must not be empty".to_owned());
    }
    if manifest.check.command.trim().is_empty() {
        return Err("[check].command must not be empty".to_owned());
    }
    if manifest.timing.repetitions == 0 {
        return Err("[timing].repetitions must be positive".to_owned());
    }
    Ok(())
}

fn validate_cases_dir(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return Err("cases_dir must be a relative path without traversal".to_owned());
    }
    Ok(())
}

fn validate_relative_path(path: &Path, key: &str) -> Result<(), String> {
    if path.as_os_str().is_empty()
        || path.is_absolute()
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(format!(
            "{key} must be a nonempty relative path without traversal"
        ));
    }
    Ok(())
}

/// Entry point called by command dispatch; parse, run selected scenarios, print results, and fail
/// only for execution/configuration errors or an output-check failure.
pub(super) fn cmd_perf(args: &PerfArgs) {
    match run_perf(args) {
        Ok(()) => {}
        Err(error) => {
            eprintln!("error: {error}");
            std::process::exit(1);
        }
    }
}

fn run_perf(args: &PerfArgs) -> Result<(), String> {
    if let Some(provider) = args.on {
        return run_remote_perf(args, provider);
    }
    let root = std::env::current_dir().map_err(|error| error.to_string())?;
    let manifests = discover_manifests(&args.directory)?;
    if manifests.is_empty() {
        return Err(format!(
            "no perf.toml found under {}",
            args.directory.display()
        ));
    }
    let commit = git_value(&root, &["rev-parse", "HEAD"]).unwrap_or_else(|_| "unknown".to_owned());
    let host = host_name();
    let load_average = host_load_average();
    let mut results = Vec::new();
    let mut json_rows: Vec<serde_json::Value> = Vec::new();
    for manifest_path in manifests {
        let scenario_root = manifest_path
            .parent()
            .ok_or_else(|| format!("invalid manifest path {}", manifest_path.display()))?;
        let text = fs::read_to_string(&manifest_path)
            .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
        let manifest = parse_manifest(&text)
            .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
        let size = manifest
            .sizes
            .get(&args.size)
            .ok_or_else(|| format!("{} has no size {:?}", manifest_path.display(), args.size))?;
        let selected: Vec<_> = manifest
            .variant
            .iter()
            .filter(|variant| {
                args.variant
                    .as_ref()
                    .is_none_or(|name| &variant.name == name)
            })
            .collect();
        if selected.is_empty() {
            if args.variant.is_some() {
                continue;
            }
            return Err(format!(
                "{} has no selected variant",
                manifest_path.display()
            ));
        }
        let scenario_results = run_scenario(
            scenario_root,
            &manifest,
            &selected,
            &args.size,
            size,
            args.reps
                .map_or(manifest.timing.repetitions, |value| value as usize),
            manifest.timing.warmups,
            &commit,
            &host,
            &load_average,
            &root,
        )?;
        for result in scenario_results {
            let variant = selected
                .iter()
                .find(|variant| variant.name == result.variant)
                .ok_or_else(|| "internal variant selection mismatch".to_owned())?;
            let row = json_row(&result, &variant.device);
            json_rows.push(serde_json::to_value(row).map_err(|error| error.to_string())?);
            results.push(result);
        }
    }
    if results.is_empty() {
        return Err(format!(
            "no matching variants found for {:?}",
            args.variant.as_deref().unwrap_or("all")
        ));
    }
    print_table(&results);
    if let Some(path) = &args.json {
        shared::write_jsonl(path, &json_rows)?;
    }
    if results.iter().any(|result| !result.passed) {
        return Err("one or more output checks failed".to_owned());
    }
    Ok(())
}

fn run_remote_perf(args: &PerfArgs, provider: crate::cli::PerfRemote) -> Result<(), String> {
    let root = std::env::current_dir().map_err(|error| error.to_string())?;
    let helper = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripta/perf_remote.py");
    let mut command = Command::new("python3");
    command
        .arg(helper)
        .arg("--provider")
        .arg(match provider {
            crate::cli::PerfRemote::Runpod => "runpod",
            crate::cli::PerfRemote::Droplet => "droplet",
        })
        .arg("--directory")
        .arg(&args.directory)
        .arg("--size")
        .arg(&args.size)
        .current_dir(&root);
    if let Some(variant) = &args.variant {
        command.arg("--variant").arg(variant);
    }
    if let Some(reps) = args.reps {
        command.arg("--reps").arg(reps.to_string());
    }
    if let Some(json) = &args.json {
        command.arg("--json").arg(json);
    }
    let output = command
        .output()
        .map_err(|error| format!("cannot start remote performance harness: {error}"))?;
    if !output.stdout.is_empty() {
        print!("{}", String::from_utf8_lossy(&output.stdout));
    }
    if !output.stderr.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
    }
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "remote performance harness failed ({})",
            output.status
        ))
    }
}

fn discover_manifests(path: &Path) -> Result<Vec<PathBuf>, String> {
    let root = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(path)
    };
    if root.join("perf.toml").is_file() {
        return Ok(vec![root.join("perf.toml")]);
    }
    let mut found = Vec::new();
    discover_under(&root, &mut found)?;
    found.sort();
    Ok(found)
}

fn discover_under(root: &Path, found: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        directory_entries(root).map_err(|error| format!("{}: {error}", root.display()))?;
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        if name == "target" || name == ".git" || name.to_string_lossy().starts_with('.') {
            continue;
        }
        if path.is_dir() {
            discover_under(&path, found)?;
        } else if name == "perf.toml" {
            found.push(path);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_scenario(
    scenario_root: &Path,
    manifest: &Manifest,
    variants: &[&Variant],
    size_name: &str,
    size: &Size,
    repetitions: usize,
    warmups: usize,
    commit: &str,
    host: &str,
    load_average: &[f64],
    repo_root: &Path,
) -> Result<Vec<ScenarioResult>, String> {
    let tmp = std::env::var_os("TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let scratch = tempfile::Builder::new()
        .prefix("faber-perf-")
        .tempdir_in(tmp)
        .map_err(|error| format!("cannot create TMPDIR scratch: {error}"))?;
    let input_path = scratch.path().join("input.dat");
    let reference_path = scratch.path().join("reference.out");
    let cases_root = scenario_root.join(&manifest.cases_dir);
    execute_shell(
        &manifest.baseline.setup,
        scenario_root,
        scratch.path(),
        &input_path,
        &reference_path,
        size_name,
        &size.parameters,
        repo_root,
    )?;
    generate_input(
        manifest,
        scenario_root,
        scratch.path(),
        &input_path,
        size_name,
        &size.parameters,
        repo_root,
    )?;
    if !input_path.is_file() {
        return Err(format!(
            "input generator did not create {}",
            input_path.display()
        ));
    }

    let compiler = std::env::current_exe().map_err(|error| error.to_string())?;
    let mut built = Vec::new();
    for variant in variants {
        let source = cases_root.join(&variant.directory);
        if !source.join("faber.toml").is_file() {
            return Err(format!(
                "variant {} package has no faber.toml: {}",
                variant.name,
                source.display()
            ));
        }
        let package = scratch.path().join("packages").join(&variant.name);
        copy_package(&source, &package)?;
        strip_auxiliary_entry_sections(&source, &package)?;
        let mut command = Command::new(&compiler);
        command
            .arg("build")
            .arg(&package)
            .arg("--target")
            .arg("rust")
            .arg("--release");
        command.args(&variant.build_flags);
        command.current_dir(repo_root);
        command.env("CARGO_TARGET_DIR", scratch.path().join("cargo-target"));
        let output = run_bounded(&mut command, Stdio::null(), Duration::from_secs(600)).map_err(
            |error| describe_child(&error, &format!("release build for {}", variant.name)),
        )?;
        require_success(&output, &format!("release build for {}", variant.name))?;
        let cargo_toml = fs::read_to_string(package.join("target/faber/Cargo.toml"))
            .map_err(|error| format!("{} generated no Cargo manifest: {error}", variant.name))?;
        let cargo_value: toml::Value =
            toml::from_str(&cargo_toml).map_err(|error| error.to_string())?;
        let binary_name = cargo_value
            .get("package")
            .and_then(|value| value.get("name"))
            .and_then(toml::Value::as_str)
            .ok_or_else(|| format!("{} generated package has no name", variant.name))?;
        let executable_name = if cfg!(windows) {
            format!("{binary_name}.exe")
        } else {
            binary_name.to_owned()
        };
        let binary = package.join("target/release").join(executable_name);
        if !binary.is_file() {
            return Err(format!(
                "release build for {} did not create {}",
                variant.name,
                binary.display()
            ));
        }
        built.push(((*variant).clone(), binary));
    }

    // One untimed baseline run establishes the independent reference file. Its output is also checked.
    run_one(
        "baseline",
        &manifest.baseline.run,
        scenario_root,
        scratch.path(),
        &input_path,
        &reference_path,
        size_name,
        &size.parameters,
        repo_root,
        false,
    )?;
    let baseline_reference = scratch.path().join("reference-checked.out");
    fs::copy(&reference_path, &baseline_reference).map_err(|error| error.to_string())?;
    let mut baseline_checks_ok = check_one(
        &manifest.check.command,
        scenario_root,
        scratch.path(),
        &reference_path,
        &baseline_reference,
        &input_path,
        size_name,
        &size.parameters,
        repo_root,
    )?;
    let mut variant_checks: BTreeMap<String, bool> = built
        .iter()
        .map(|(variant, _)| (variant.name.clone(), true))
        .collect();
    let mut baseline_samples = Vec::with_capacity(repetitions);
    let mut variant_samples: BTreeMap<String, Vec<f64>> = built
        .iter()
        .map(|(variant, _)| (variant.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let participants = built
        .iter()
        .map(|(variant, _)| variant.name.as_str())
        .collect::<Vec<_>>();
    let mut names = vec!["baseline".to_owned()];
    names.extend(participants.iter().map(|name| (*name).to_owned()));
    for index in 0..(warmups + repetitions) {
        for participant in interleaved_order(&names, index) {
            let is_baseline = participant == "baseline";
            let output_path = scratch
                .path()
                .join(format!("run-{index}-{participant}.out"));
            let elapsed = if is_baseline {
                run_one(
                    "baseline",
                    &manifest.baseline.run,
                    scenario_root,
                    scratch.path(),
                    &input_path,
                    &output_path,
                    size_name,
                    &size.parameters,
                    repo_root,
                    true,
                )?
            } else {
                let (_, binary) = built
                    .iter()
                    .find(|(variant, _)| variant.name == participant)
                    .ok_or_else(|| format!("unknown participant {participant}"))?;
                run_binary(
                    binary,
                    &input_path,
                    &output_path,
                    scenario_root,
                    scratch.path(),
                )?
            };
            let passed = check_one(
                &manifest.check.command,
                scenario_root,
                scratch.path(),
                &output_path,
                &baseline_reference,
                &input_path,
                size_name,
                &size.parameters,
                repo_root,
            )?;
            if is_baseline {
                baseline_checks_ok &= passed;
            } else if let Some(checks) = variant_checks.get_mut(&participant) {
                *checks &= passed;
            }
            if index >= warmups {
                if is_baseline {
                    baseline_samples.push(elapsed);
                } else {
                    variant_samples
                        .get_mut(&participant)
                        .ok_or_else(|| "missing variant samples".to_owned())?
                        .push(elapsed);
                }
            }
        }
    }
    let mut results = Vec::new();
    for (variant, _) in built {
        results.push(ScenarioResult {
            name: scenario_root
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            variant: variant.name.clone(),
            size: size_name.to_owned(),
            baseline_samples: baseline_samples.clone(),
            samples: variant_samples.remove(&variant.name).unwrap_or_default(),
            passed: baseline_checks_ok && variant_checks.remove(&variant.name).unwrap_or(false),
            commit: commit.to_owned(),
            host: host.to_owned(),
            load_average: load_average.to_vec(),
        });
    }
    Ok(results)
}

fn generate_input(
    manifest: &Manifest,
    scenario: &Path,
    scratch: &Path,
    input: &Path,
    size_name: &str,
    parameters: &str,
    root: &Path,
) -> Result<(), String> {
    if let Some(command) = &manifest.input.command {
        execute_shell(
            command, scenario, scratch, input, input, size_name, parameters, root,
        )?;
    } else if let Some(file) = &manifest.input.file {
        let cases_root = scenario.join(&manifest.cases_dir);
        fs::copy(cases_root.join(file), input)
            .map_err(|error| format!("copy input {}: {error}", file.display()))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    label: &str,
    template: &str,
    scenario: &Path,
    scratch: &Path,
    input: &Path,
    output: &Path,
    size_name: &str,
    parameters: &str,
    root: &Path,
    timed: bool,
) -> Result<f64, String> {
    let started = Instant::now();
    let child = execute_shell_raw(
        template, scenario, scratch, input, output, output, size_name, parameters, root,
    )?;
    require_success(&child, &format!("{label} run"))?;
    let elapsed = started.elapsed().as_secs_f64();
    if !output.is_file() {
        return Err(format!(
            "{label} command did not create {}",
            output.display()
        ));
    }
    if timed { Ok(elapsed) } else { Ok(0.0) }
}

fn run_binary(
    binary: &Path,
    input: &Path,
    output: &Path,
    scenario: &Path,
    scratch: &Path,
) -> Result<f64, String> {
    let args = fs::read_to_string(input).map_err(|error| error.to_string())?;
    let started = Instant::now();
    let mut command = Command::new(binary);
    command
        .args(args.split_whitespace())
        .current_dir(scenario)
        .env("CARGO_TARGET_DIR", scratch.join("cargo-target"));
    let result = run_bounded(&mut command, Stdio::null(), Duration::from_secs(120))
        .map_err(|error| describe_child(&error, &format!("variant {}", binary.display())))?;
    let elapsed = started.elapsed().as_secs_f64();
    if !result.status.success() {
        return Err(format!(
            "variant {} failed ({}): {}",
            binary.display(),
            result.status,
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    fs::write(output, result.stdout).map_err(|error| error.to_string())?;
    Ok(elapsed)
}

fn check_one(
    command: &str,
    scenario: &Path,
    scratch: &Path,
    output: &Path,
    reference: &Path,
    input: &Path,
    size_name: &str,
    parameters: &str,
    root: &Path,
) -> Result<bool, String> {
    let result = execute_shell_raw(
        command, scenario, scratch, input, output, reference, size_name, parameters, root,
    )?;
    if !result.status.success() {
        eprintln!(
            "check command failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    Ok(result.status.success())
}

#[allow(clippy::too_many_arguments)]
fn execute_shell(
    command_text: &str,
    cwd: &Path,
    scratch: &Path,
    input: &Path,
    output: &Path,
    size_name: &str,
    parameters: &str,
    root: &Path,
) -> Result<Output, String> {
    let output = execute_shell_raw(
        command_text,
        cwd,
        scratch,
        input,
        output,
        output,
        size_name,
        parameters,
        root,
    )?;
    if output.status.success() {
        Ok(output)
    } else {
        Err(format!(
            "command {command_text:?} failed ({}): {}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_shell_raw(
    command_text: &str,
    cwd: &Path,
    scratch: &Path,
    input: &Path,
    output: &Path,
    reference: &Path,
    size_name: &str,
    parameters: &str,
    root: &Path,
) -> Result<Output, String> {
    let replacements = [
        ("{input}", shell_quote(input)),
        ("{output}", shell_quote(output)),
        ("{reference}", shell_quote(reference)),
        ("{size}", shell_quote_text(parameters)),
        ("{size_name}", shell_quote_text(size_name)),
        ("{scratch}", shell_quote(scratch)),
        ("{root}", shell_quote(root)),
    ];
    let mut command = command_text.to_owned();
    for (placeholder, value) in replacements {
        command = command.replace(placeholder, &value);
    }
    let mut process = Command::new("sh");
    process
        .arg("-c")
        .arg(&command)
        .current_dir(cwd)
        .env("CARGO_TARGET_DIR", scratch.join("cargo-target"));
    let faber = std::env::current_exe().map_err(|error| error.to_string())?;
    process.env("FABER_BIN", faber);
    let result = run_bounded(&mut process, Stdio::null(), Duration::from_secs(120))
        .map_err(|error| describe_child(&error, &format!("command {command_text:?}")))?;
    Ok(result)
}

fn shell_quote(path: &Path) -> String {
    shell_quote_text(&path.to_string_lossy())
}
fn shell_quote_text(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

fn describe_child(error: &ChildError, what: &str) -> String {
    error.describe(what)
}

fn require_success(output: &Output, what: &str) -> Result<(), String> {
    if output.status.success() {
        Ok(())
    } else {
        Err(format!(
            "{what} failed ({}): {}{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        ))
    }
}

fn strip_auxiliary_entry_sections(source: &Path, destination: &Path) -> Result<(), String> {
    let manifest_text =
        fs::read_to_string(source.join("faber.toml")).map_err(|error| error.to_string())?;
    let manifest: toml::Value =
        toml::from_str(&manifest_text).map_err(|error| error.to_string())?;
    let source_root = manifest
        .get("paths")
        .and_then(|paths| paths.get("source"))
        .and_then(toml::Value::as_str)
        .unwrap_or("src");
    let entry = manifest
        .get("paths")
        .and_then(|paths| paths.get("entry"))
        .and_then(toml::Value::as_str)
        .unwrap_or("main.fab");
    let entry_path = Path::new(source_root).join(entry);
    let path = destination.join(&entry_path);
    let content =
        fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut lines = content.lines();
    let Some(header) = lines.next() else {
        return Err(format!("{} is empty", path.display()));
    };
    if !header.starts_with("+++") {
        return Ok(());
    }
    if !header.starts_with("+++ faber") {
        return Err(format!(
            "{} does not start with a Faber source section",
            path.display()
        ));
    }
    let mut source_only = vec![header];
    for line in lines {
        if line.starts_with("+++") {
            break;
        }
        source_only.push(line);
    }
    fs::write(&path, format!("{}\n", source_only.join("\n")))
        .map_err(|error| format!("{}: {error}", path.display()))
}

fn copy_package(source: &Path, destination: &Path) -> Result<(), String> {
    fs::create_dir_all(destination).map_err(|error| error.to_string())?;
    for entry in fs::read_dir(source).map_err(|error| format!("{}: {error}", source.display()))? {
        let entry = entry.map_err(|error| error.to_string())?;
        let name = entry.file_name();
        if name == "target" || name == ".git" {
            continue;
        }
        let from = entry.path();
        let to = destination.join(name);
        if from.is_dir() {
            copy_package(&from, &to)?;
        } else {
            fs::copy(&from, &to).map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// Deterministic rotating order keeps each fresh-process observation interleaved while shifting
/// which competitor receives the first or last position on successive rounds.
fn interleaved_order(names: &[String], round: usize) -> Vec<String> {
    if names.is_empty() {
        return Vec::new();
    }
    let shift = round % names.len();
    names[shift..]
        .iter()
        .chain(names[..shift].iter())
        .cloned()
        .collect()
}

fn percentile(values: &[f64], percentile: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let position = percentile * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f64)
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

fn print_table(results: &[ScenarioResult]) {
    print!("{}", render_table(results));
}

fn render_table(results: &[ScenarioResult]) -> String {
    let mut table = String::from(
        "Ratio = Faber variant median / baseline median; above 1 means Faber is slower.\n| Scenario / variant | Median (s) | p10 (s) | p90 (s) | Ratio | Check |\n| --- | ---: | ---: | ---: | ---: | :---: |\n",
    );
    for result in results {
        let base = median(&result.baseline_samples);
        let mid = median(&result.samples);
        table.push_str(&format!(
            "| {}/{} | {:.6} | {:.6} | {:.6} | {:.3} | {} |\n",
            result.name,
            result.variant,
            mid,
            percentile(&result.samples, 0.1),
            percentile(&result.samples, 0.9),
            mid / base,
            if result.passed { "PASS" } else { "FAIL" }
        ));
    }
    table
}

fn json_row<'a>(result: &'a ScenarioResult, device: &'a str) -> JsonRow<'a> {
    let baseline_median = median(&result.baseline_samples);
    let variant_median = median(&result.samples);
    JsonRow {
        scenario: &result.name,
        variant: &result.variant,
        device,
        size: &result.size,
        baseline_samples_seconds: &result.baseline_samples,
        samples_seconds: &result.samples,
        baseline_median_seconds: baseline_median,
        median_seconds: variant_median,
        p10_seconds: percentile(&result.samples, 0.1),
        p90_seconds: percentile(&result.samples, 0.9),
        ratio_to_baseline: variant_median / baseline_median,
        check: if result.passed { "pass" } else { "fail" },
        commit: &result.commit,
        host: &result.host,
        load_average_at_start: &result.load_average,
    }
}

fn git_value(root: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .map_err(|error| error.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn host_name() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| {
            Command::new("hostname")
                .output()
                .ok()
                .filter(|output| output.status.success())
                .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned())
                .unwrap_or_else(|| std::env::consts::OS.to_owned())
        })
}

fn host_load_average() -> Vec<f64> {
    #[cfg(unix)]
    {
        let mut values = [0.0_f64; 3];
        // `getloadavg` is an observation only; an unavailable value is encoded as an empty list.
        let count = unsafe { libc::getloadavg(values.as_mut_ptr(), values.len() as libc::c_int) };
        if count > 0 {
            let count = count as usize;
            return values[..count].to_vec();
        }
    }
    Vec::new()
}

#[cfg(test)]
#[path = "perf_test.rs"]
mod perf_test;
