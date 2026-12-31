//! Per-directory performance manifest loading, release builds, and interleaved comparisons for
//! `faber perf`.
//!
//! Each benchmark scenario is described by a `[perf]` table in its `case.toml` (with `version = 1`
//! and optional `cases_dir`, defaulting to `.`) containing `[perf.baseline]`, `[[perf.variant]]`,
//! `[perf.input]`, `[perf.sizes.smoke|medium|large]`, `[perf.check]`, and `[perf.timing]`; unknown
//! keys are rejected. `[perf.baseline]` requires `setup` and `run` shell commands; setup is invoked
//! once per scenario and must be idempotent, while run receives `{input}`, `{output}`, and `{size}`
//! substitutions. `[[perf.variant]]` requires a unique `name`, a relative Faber package `directory`,
//! and a `device` of `cpu`, `gpu`, `metal`, or `cuda`; optional `build_flags` is an array of extra
//! arguments to `faber build` (which always gets `--release`), and optional `mode` selects
//! `"build-rust"` (default) or `"run-device"`. `[[perf.twin]]` declares an optional timed
//! reference implementation with a unique `name` and a `run` shell command; twins join the same
//! interleaved order, obey the same window rules, are checked against the same reference, and
//! report their own raw samples beside each variant's `ratios` (variant median / twin median).
//! `[perf.input]` requires exactly one of `command` or `file`: command generates `{input}` and
//! accepts `{output}` and `{size}`, while file is copied to a temporary input. `[perf.sizes.smoke]`,
//! `[perf.sizes.medium]`, and `[perf.sizes.large]` each require a `parameters` string. It is made
//! available as `{size}` and is split on whitespace into Faber executable arguments. `[perf.check]`
//! requires a command that compares `{output}` with `{reference}` for `{input}`; `{size}` is also
//! available. `{size_name}`, `{scratch}`, and `{root}` are also available to shell commands for
//! selecting scenario-specific helpers and temporary files. Shell commands also receive the path to
//! the running Faber executable in `FABER_BIN`, so baseline setup can build a baseline package.
//! Temporary build copies retain only the entry's first Faber code section, so accompanying test
//! and golden-output sections do not create duplicate package sections in the benchmark executable.
//! `[perf.timing]` requires nonnegative `warmups` and positive `repetitions`; `--reps` overrides
//! the latter. All commands run from the scenario directory through `/bin/sh`; paths substituted
//! into command strings are shell-quoted. Build scratch and generated package copies live under
//! TMPDIR.
//!
//! A directory containing a `case.toml` with `[perf]` runs that scenario; a parent directory
//! discovers every descendant scenario manifest, while a corpus suite without `[perf.baseline]`
//! (such as `corpus/bench`) or a single `.fab` file runs cross-target timing via `corpus.toml` and
//! `+++ toml` `[perf]` sections. Its JSON cells record `samples_ms`, `median_ms`, and the first
//! (cold) run's `first_rep_ms`, so a report can attribute growth to process startup or steady
//! execution. Setup runs once, variants compile in release, and each warm-up and
//! measured repetition executes baseline and selected variants in fresh processes in a rotating
//! interleaved order. Warm-ups are discarded. Every generated output, including warm-ups and the
//! reference, is checked outside its timed interval. Check failures are reported in the table and
//! make the command fail; timing values are observations and never gate success. JSONL schema 2
//! rows retain the existing fields and add raw per-process `windows_seconds`,
//! `baseline_windows_seconds`, and `first_rep_seconds`, baseline timing status, compiler
//! path/SHA-256/profile, Git head/dirty status, and power state. With `protocol = "window_ns"`,
//! samples are the median of reported windows; a Faber variant or timed baseline without windows
//! fails by name. An untimed baseline (such as a silent oracle) has no samples or ratio. Window
//! protocols never fall back to external wall time; `protocol = "wall"` measures process wall time.
//! The manifest loader, directory walker, bounded process-group runner, and JSONL writer are
//! shared with `faber corpus`; timing, the comparison table, and performance-specific ratio
//! summaries are owned by `faber perf`.
//!
//! `--require-host <label>` preflights every selected scenario before any scenario effect: AC
//! power, the 1-minute load average within `--max-load`, a release compiler profile, a clean Git
//! tree, and — when a selected variant declares `device = "metal"` — Metal availability, probed
//! by running the smallest selected package through `faber run --device metal` (where
//! `E_DEVICE_UNAVAILABLE` or exit status 2 means unavailable). The first failing cause writes one
//! `{"verdict":"not-attempted","host":<label>,"cause":...}` JSONL row per selected scenario to
//! `--json` and fails the command; without the flag, behavior is unchanged.
//!
//! `--report <files...>` reads schema 2 and not-attempted receipt rows and renders a Markdown gap
//! report instead of running anything: one row per case x tier (the baseline plus each twin) x
//! host, ratio = Faber median / tier median, bands <=1.25 parity, <=2 near, <=5 gap, >5 far, and a
//! dominant term — cold excess (first rep minus the median window), launch-bound share (per-rep
//! time at or below one 10 us device-launch-latency floor per recorded window; omitted without
//! window receipts), or throughput (the rest) — chosen as the largest. Rows sort by dominant
//! seconds so launch-bound cases rank within the launch-bound block; scenario 09-placement
//! reports each variant over the same host's p1; a `08-a2-full | blocked` row always prints;
//! not-attempted rows are carried through. The report exits 0 whatever the ratios are and exits
//! nonzero when a row has check=fail or verdict=not-attempted.

use crate::cli::PerfArgs;
use crate::corpus_shared::{
    self as shared, ChildError, directory_entries, parse_toml, run_bounded,
};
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
    #[serde(default = "default_version")]
    version: u32,
    #[serde(default = "default_cases_dir")]
    cases_dir: PathBuf,
    #[serde(default = "default_protocol")]
    protocol: String,
    baseline: Baseline,
    variant: Vec<Variant>,
    #[serde(default)]
    twin: Vec<Twin>,
    input: Input,
    sizes: BTreeMap<String, Size>,
    check: Check,
    timing: Timing,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CaseManifestWithPerf {
    version: u32,
    #[serde(default, rename = "id")]
    _id: Option<String>,
    #[serde(default, rename = "category")]
    _category: Option<String>,
    #[serde(default, rename = "input")]
    _input: Option<PathBuf>,
    #[serde(default, rename = "args")]
    _args: Vec<String>,
    #[serde(default, rename = "skip_targets")]
    _skip_targets: Vec<String>,
    #[serde(default, rename = "expect")]
    _expect: Option<toml::Value>,
    #[serde(default = "default_cases_dir")]
    cases_dir: PathBuf,
    perf: Manifest,
}

fn default_version() -> u32 {
    1
}

fn default_cases_dir() -> PathBuf {
    PathBuf::from(".")
}

fn default_protocol() -> String {
    "wall".to_owned()
}

fn default_variant_mode() -> String {
    "build-rust".to_owned()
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
    #[serde(default = "default_variant_mode")]
    mode: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Twin {
    name: String,
    run: String,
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

#[derive(Clone, Debug, Default)]
struct WindowSample {
    first_rep_s: Option<f64>,
    windows_s: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct TwinResult {
    name: String,
    samples: Vec<f64>,
    windows_seconds: Vec<Vec<f64>>,
    first_rep_seconds: Vec<Option<f64>>,
    passed: bool,
}

#[derive(Clone, Debug)]
struct ProcessSample {
    seconds: f64,
    windows_s: Vec<f64>,
    first_rep_s: Option<f64>,
}

#[derive(Clone, Debug)]
struct CompilerIdentity {
    path: String,
    sha256: String,
    profile: &'static str,
}

#[derive(Clone, Debug)]
struct ScenarioResult {
    name: String,
    variant: String,
    size: String,
    baseline_samples: Vec<f64>,
    samples: Vec<f64>,
    windows_seconds: Vec<Vec<f64>>,
    baseline_windows_seconds: Vec<Vec<f64>>,
    first_rep_seconds: Vec<Option<f64>>,
    ratios: BTreeMap<String, f64>,
    twins: Vec<TwinResult>,
    baseline_timed: bool,
    passed: bool,
    commit: String,
    git_dirty: bool,
    compiler: CompilerIdentity,
    power: &'static str,
    host: String,
    load_average: Vec<f64>,
}

#[derive(Serialize)]
struct CompilerJson<'a> {
    path: &'a str,
    sha256: &'a str,
    profile: &'a str,
}

#[derive(Serialize)]
struct GitJson<'a> {
    head: &'a str,
    dirty: bool,
}

#[derive(Serialize)]
struct TwinJson<'a> {
    name: &'a str,
    samples_seconds: &'a [f64],
    windows_seconds: &'a [Vec<f64>],
    first_rep_seconds: &'a [Option<f64>],
    median_seconds: Option<f64>,
    ratio_to_baseline: Option<f64>,
    check: &'static str,
}

#[derive(Serialize)]
struct JsonRow<'a> {
    schema: u32,
    scenario: &'a str,
    variant: &'a str,
    device: &'a str,
    size: &'a str,
    baseline_samples_seconds: &'a [f64],
    samples_seconds: &'a [f64],
    windows_seconds: &'a [Vec<f64>],
    baseline_windows_seconds: &'a [Vec<f64>],
    first_rep_seconds: &'a [Option<f64>],
    baseline_timed: bool,
    baseline_median_seconds: Option<f64>,
    median_seconds: f64,
    p10_seconds: f64,
    p90_seconds: f64,
    ratio_to_baseline: Option<f64>,
    ratios: &'a BTreeMap<String, f64>,
    twins: Vec<TwinJson<'a>>,
    check: &'static str,
    commit: &'a str,
    git: GitJson<'a>,
    compiler: CompilerJson<'a>,
    power: &'a str,
    host: &'a str,
    load_average_at_start: &'a [f64],
}

/// Parse and reject malformed or incomplete scenario manifests before performing any effects.
/// Expects a `case.toml` manifest carrying a `[perf]` table.
fn parse_manifest(text: &str) -> Result<Manifest, String> {
    let wrapper: CaseManifestWithPerf = parse_toml(text, "invalid case.toml [perf] manifest")?;
    let mut manifest = wrapper.perf;
    manifest.version = wrapper.version;
    if manifest.cases_dir == PathBuf::from(".") && wrapper.cases_dir != PathBuf::from(".") {
        manifest.cases_dir = wrapper.cases_dir;
    }
    validate_manifest(&manifest)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &Manifest) -> Result<(), String> {
    if manifest.version != 1 {
        return Err(format!(
            "unsupported case.toml version {}",
            manifest.version
        ));
    }
    if !matches!(manifest.protocol.as_str(), "wall" | "window_ns") {
        return Err(format!(
            "unsupported perf protocol {:?} (expected \"wall\" or \"window_ns\")",
            manifest.protocol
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
        if !matches!(variant.device.as_str(), "cpu" | "gpu" | "metal" | "cuda") {
            return Err(format!(
                "variant {} device must be cpu, gpu, metal, or cuda",
                variant.name
            ));
        }
        if !matches!(variant.mode.as_str(), "build-rust" | "run-device") {
            return Err(format!(
                "variant {} mode must be build-rust or run-device",
                variant.name
            ));
        }
    }
    let mut twin_names = BTreeSet::new();
    for twin in &manifest.twin {
        if twin.name.trim().is_empty()
            || !twin.name.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '-' | '_')
            })
            || !twin_names.insert(&twin.name)
        {
            return Err(format!("twin name is empty or duplicated: {:?}", twin.name));
        }
        if twin.name == "baseline"
            || manifest
                .variant
                .iter()
                .any(|variant| variant.name == twin.name)
        {
            return Err(format!(
                "twin name collides with the baseline or a variant: {:?}",
                twin.name
            ));
        }
        if twin.run.trim().is_empty() {
            return Err(format!("twin {} run must not be empty", twin.name));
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
    if !args.compare.is_empty() {
        return run_compare_receipts(&args.compare[0], &args.compare[1]);
    }
    if !args.report.is_empty() {
        return run_report(args);
    }
    let directory = args
        .directory
        .as_ref()
        .ok_or_else(|| "a scenario directory, corpus suite, or .fab file is required".to_owned())?;
    if let Some(provider) = args.on {
        if args.library.library_home.is_some() {
            return Err("--library-home is not supported with remote perf (--on)".to_owned());
        }
        return run_remote_perf(args, directory, provider);
    }
    let root = std::env::current_dir().map_err(|error| error.to_string())?;
    let library_home = args
        .library
        .library_home
        .as_deref()
        .map(faber_cli::package::absolutize_path);
    let resolved = if directory.is_absolute() {
        directory.clone()
    } else {
        root.join(directory)
    };
    let manifests = discover_manifests(directory).unwrap_or_default();
    if manifests.is_empty() {
        if resolved.extension().is_some_and(|ext| ext == "fab")
            || resolved.join("corpus.toml").is_file()
        {
            return run_corpus_perf(args, directory, &root);
        }
        return Err(format!(
            "no case.toml [perf], corpus.toml, or .fab input found under {}",
            directory.display()
        ));
    }
    let commit = resolve_commit(&root);
    let git_dirty = git_value(&root, &["status", "--porcelain"])
        .map(|status| !status.is_empty())
        .unwrap_or(false);
    let compiler = compiler_identity()?;
    let power = power_state();
    let host = host_name();
    let load_average = host_load_average();
    let scenarios = select_scenarios(&manifests, args.variant.as_deref(), &args.size)?;
    pre_run_refusal(args, &scenarios, power, &load_average, &compiler, git_dirty)?;
    let mut results = Vec::new();
    let mut json_rows: Vec<serde_json::Value> = Vec::new();
    for scenario in &scenarios {
        let selected: Vec<_> = scenario.selected.iter().collect();
        let scenario_results = run_scenario(
            &scenario.scenario_root,
            &scenario.manifest,
            &selected,
            &args.size,
            &scenario.size,
            args.reps
                .map_or(scenario.manifest.timing.repetitions, |value| value as usize),
            args.warmup
                .map_or(scenario.manifest.timing.warmups, |value| value as usize),
            &commit,
            git_dirty,
            &compiler,
            power,
            &host,
            &load_average,
            &root,
            library_home.as_deref(),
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

/// One discovered scenario manifest with its size table entry and the variants selected for this
/// run; shared by the preflight gate and the run loop so both see the same scenario set.
struct SelectedScenario {
    #[allow(dead_code)]
    manifest_path: PathBuf,
    scenario_root: PathBuf,
    manifest: Manifest,
    size_name: String,
    size: Size,
    selected: Vec<Variant>,
}

impl SelectedScenario {
    /// The scenario's report and receipt name: its directory's file name, as `run_scenario` uses.
    fn name(&self) -> String {
        self.scenario_root
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned()
    }

    fn variant_package(&self, variant: &Variant) -> PathBuf {
        self.scenario_root
            .join(&self.manifest.cases_dir)
            .join(&variant.directory)
    }
}

/// Parse every discovered manifest and apply `--variant` selection before any scenario runs, so a
/// preflight refusal can name one row per selected scenario.
fn select_scenarios(
    manifests: &[PathBuf],
    variant_filter: Option<&str>,
    size_name: &str,
) -> Result<Vec<SelectedScenario>, String> {
    let mut scenarios = Vec::new();
    for manifest_path in manifests {
        let scenario_root = manifest_path
            .parent()
            .ok_or_else(|| format!("invalid manifest path {}", manifest_path.display()))?
            .to_path_buf();
        let text = fs::read_to_string(manifest_path)
            .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
        let manifest = parse_manifest(&text)
            .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
        let size = manifest
            .sizes
            .get(size_name)
            .ok_or_else(|| format!("{} has no size {:?}", manifest_path.display(), size_name))?
            .clone();
        let selected: Vec<Variant> = manifest
            .variant
            .iter()
            .filter(|variant| variant_filter.is_none_or(|name| variant.name == name))
            .cloned()
            .collect();
        if selected.is_empty() {
            if variant_filter.is_some() {
                continue;
            }
            return Err(format!(
                "{} has no selected variant",
                manifest_path.display()
            ));
        }
        scenarios.push(SelectedScenario {
            manifest_path: manifest_path.clone(),
            scenario_root,
            manifest,
            size_name: size_name.to_owned(),
            size,
            selected,
        });
    }
    Ok(scenarios)
}

/// The pre-run refusal both modes share, applied after scenario selection. With `--require-host`
/// the preflight owns every cause, the load gate included, so a failing check writes one
/// `not-attempted` row per selected scenario before the command fails; without the flag only the
/// bare `--max-load` gate refuses. The probes are parameters so a test can drive the ordering
/// with a load above the gate without the real power, load and compiler probes.
fn pre_run_refusal(
    args: &PerfArgs,
    scenarios: &[SelectedScenario],
    power: &'static str,
    load_average: &[f64],
    compiler: &CompilerIdentity,
    git_dirty: bool,
) -> Result<(), String> {
    if let Some(label) = args.require_host.as_deref() {
        return preflight_or_rows(
            args,
            scenarios,
            label,
            power,
            load_average,
            compiler,
            git_dirty,
        );
    }
    refuse_above_load_gate(args.max_load, load_average)
}

/// The bare `--max-load` gate without `--require-host`; under the flag the same cause is reported
/// by the preflight through `not-attempted` rows instead of a refusal before any rows exist.
fn refuse_above_load_gate(gate: Option<f64>, load_average: &[f64]) -> Result<(), String> {
    if let Some(gate) = gate {
        if let Some(&load_1m) = load_average.first() {
            if load_1m > gate {
                return Err(format!(
                    "refuse: 1-minute load average {load_1m:.2} exceeds --max-load {gate:.2}"
                ));
            }
        }
    }
    Ok(())
}

/// Preflight the declared host before any scenario effect; on the first failing cause, write one
/// `not-attempted` row per selected scenario to `--json` and fail the command. Without a failing
/// cause the run proceeds unchanged.
fn preflight_or_rows(
    args: &PerfArgs,
    scenarios: &[SelectedScenario],
    label: &str,
    power: &'static str,
    load_average: &[f64],
    compiler: &CompilerIdentity,
    git_dirty: bool,
) -> Result<(), String> {
    let Some(cause) = preflight_cause(args, scenarios, power, load_average, compiler, git_dirty)
    else {
        return Ok(());
    };
    if let Some(path) = &args.json {
        let rows: Vec<serde_json::Value> = scenarios
            .iter()
            .map(|scenario| not_attempted_row(scenario, label, &cause))
            .collect();
        shared::write_jsonl(path, &rows)?;
    }
    Err(format!("require-host {label} preflight failed: {cause}"))
}

/// The first failing preflight cause, in the order AC power, load gate, release compiler, clean
/// tree, Metal availability for selected `device = "metal"` variants.
fn preflight_cause(
    args: &PerfArgs,
    scenarios: &[SelectedScenario],
    power: &'static str,
    load_average: &[f64],
    compiler: &CompilerIdentity,
    git_dirty: bool,
) -> Option<String> {
    if power != "ac" {
        return Some(format!("power state is {power}, expected ac"));
    }
    if let Some(gate) = args.max_load {
        if let Some(&load_1m) = load_average.first() {
            if load_1m > gate {
                return Some(format!(
                    "refuse: 1-minute load average {load_1m:.2} exceeds --max-load {gate:.2}"
                ));
            }
        }
    }
    if compiler.profile != "release" {
        return Some(format!(
            "compiler profile is {}, expected release",
            compiler.profile
        ));
    }
    if git_dirty {
        return Some("git tree is dirty".to_owned());
    }
    metal_probe_cause(scenarios)
}

/// Probe Metal by running the smallest selected `device = "metal"` package through the running
/// executable's `run --device metal`; `E_DEVICE_UNAVAILABLE` or exit status 2 means unavailable.
fn metal_probe_cause(scenarios: &[SelectedScenario]) -> Option<String> {
    let candidate = scenarios
        .iter()
        .flat_map(|scenario| {
            scenario
                .selected
                .iter()
                .filter(|variant| variant.device == "metal")
                .map(move |variant| (scenario, variant))
        })
        .min_by_key(|(scenario, variant)| scenario.variant_package(variant).as_os_str().len())?;
    let (scenario, variant) = candidate;
    let package = scenario.variant_package(variant);
    let Some(mut command) = crate::cli_reentry_command().ok() else {
        return Some("metal probe could not locate the running executable".to_owned());
    };
    let Ok(output) = command
        .args(["run", "--device", "metal"])
        .arg(&package)
        .output()
    else {
        return Some(format!(
            "metal probe of {} could not start",
            package.display()
        ));
    };
    let stderr = String::from_utf8_lossy(&output.stderr);
    if output.status.code() == Some(2)
        || output.status.code() == Some(faber_cli::exit_status::UNAVAILABLE)
        || stderr.contains("E_DEVICE_UNAVAILABLE")
    {
        return Some(format!(
            "metal is unavailable: probe of {} exited {}",
            package.display(),
            output.status
        ));
    }
    if !output.status.success() {
        return Some(format!(
            "metal probe of {} failed ({})",
            package.display(),
            output.status
        ));
    }
    None
}

/// The receipt row a refused scenario leaves behind: the declared host label and the first
/// failing preflight cause, with nothing measured.
fn not_attempted_row(scenario: &SelectedScenario, label: &str, cause: &str) -> serde_json::Value {
    serde_json::json!({
        "schema": 2,
        "scenario": scenario.name(),
        "size": scenario.size_name,
        "verdict": "not-attempted",
        "host": label,
        "cause": cause,
    })
}

fn run_remote_perf(
    args: &PerfArgs,
    directory: &Path,
    provider: crate::cli::PerfRemote,
) -> Result<(), String> {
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
        .arg(directory)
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

fn has_perf_section(path: &Path) -> bool {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| toml::from_str::<toml::Value>(&text).ok())
        .is_some_and(|val| val.get("perf").is_some())
}

fn discover_manifests(path: &Path) -> Result<Vec<PathBuf>, String> {
    let root = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| error.to_string())?
            .join(path)
    };
    if root.join("case.toml").is_file() && has_perf_section(&root.join("case.toml")) {
        return Ok(vec![root.join("case.toml")]);
    }
    let mut found = Vec::new();
    discover_under(&root, &mut found)?;
    found.sort();
    Ok(found)
}

fn discover_under(root: &Path, found: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        directory_entries(root).map_err(|error| format!("{}: {error}", root.display()))?;
    let has_case_perf =
        root.join("case.toml").is_file() && has_perf_section(&root.join("case.toml"));
    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        if name == "target" || name == ".git" || name.to_string_lossy().starts_with('.') {
            continue;
        }
        if path.is_dir() {
            discover_under(&path, found)?;
        } else if name == "case.toml" && has_case_perf {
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
    git_dirty: bool,
    compiler_identity: &CompilerIdentity,
    power: &'static str,
    host: &str,
    load_average: &[f64],
    repo_root: &Path,
    library_home: Option<&Path>,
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
        if variant.mode == "run-device" {
            built.push(((*variant).clone(), package));
        } else {
            let mut command = crate::cli_command_for(&compiler);
            command
                .arg("build")
                .arg(&package)
                .arg("--target")
                .arg("rust")
                .arg("--release");
            command.args(&variant.build_flags);
            if let Some(home) = library_home {
                command.arg("--library-home").arg(home);
            }
            command.current_dir(repo_root);
            command.env("CARGO_TARGET_DIR", scratch.path().join("cargo-target"));
            let output = run_bounded(&mut command, Stdio::null(), Duration::from_secs(600))
                .map_err(|error| {
                    describe_child(&error, &format!("release build for {}", variant.name))
                })?;
            require_success(&output, &format!("release build for {}", variant.name))?;
            let cargo_toml =
                fs::read_to_string(package.join("target/faber/Cargo.toml")).map_err(|error| {
                    format!("{} generated no Cargo manifest: {error}", variant.name)
                })?;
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
    }

    // One untimed baseline run establishes the independent reference file. In window mode it
    // also determines whether this baseline provides usable timing receipts at all.
    let baseline_reference_sample = run_one(
        "baseline",
        &manifest.baseline.run,
        &manifest.protocol,
        scenario_root,
        scratch.path(),
        &input_path,
        &reference_path,
        size_name,
        &size.parameters,
        repo_root,
        false,
    )?;
    let baseline_timed = baseline_is_timed(&manifest.protocol, baseline_reference_sample.as_ref());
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
    let mut twin_checks: BTreeMap<String, bool> = manifest
        .twin
        .iter()
        .map(|twin| (twin.name.clone(), true))
        .collect();
    let mut baseline_samples = Vec::with_capacity(repetitions);
    let mut baseline_windows_seconds = Vec::with_capacity(repetitions);
    let mut variant_samples: BTreeMap<String, Vec<f64>> = built
        .iter()
        .map(|(variant, _)| (variant.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let mut variant_windows: BTreeMap<String, Vec<Vec<f64>>> = built
        .iter()
        .map(|(variant, _)| (variant.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let mut variant_first_rep: BTreeMap<String, Vec<Option<f64>>> = built
        .iter()
        .map(|(variant, _)| (variant.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let mut twin_samples: BTreeMap<String, Vec<f64>> = manifest
        .twin
        .iter()
        .map(|twin| (twin.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let mut twin_windows: BTreeMap<String, Vec<Vec<f64>>> = manifest
        .twin
        .iter()
        .map(|twin| (twin.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let mut twin_first_rep: BTreeMap<String, Vec<Option<f64>>> = manifest
        .twin
        .iter()
        .map(|twin| (twin.name.clone(), Vec::with_capacity(repetitions)))
        .collect();
    let mut names = vec!["baseline".to_owned()];
    names.extend(built.iter().map(|(variant, _)| variant.name.clone()));
    names.extend(manifest.twin.iter().map(|twin| twin.name.clone()));
    for index in 0..(warmups + repetitions) {
        for participant in interleaved_order(&names, index) {
            let is_baseline = participant == "baseline";
            let twin = manifest.twin.iter().find(|twin| twin.name == participant);
            let output_path = scratch
                .path()
                .join(format!("run-{index}-{participant}.out"));
            let sample = if is_baseline {
                run_one(
                    "baseline",
                    &manifest.baseline.run,
                    &manifest.protocol,
                    scenario_root,
                    scratch.path(),
                    &input_path,
                    &output_path,
                    size_name,
                    &size.parameters,
                    repo_root,
                    baseline_timed,
                )?
            } else if let Some(twin) = twin {
                run_one(
                    &twin.name,
                    &twin.run,
                    &manifest.protocol,
                    scenario_root,
                    scratch.path(),
                    &input_path,
                    &output_path,
                    size_name,
                    &size.parameters,
                    repo_root,
                    manifest.protocol == "window_ns",
                )?
            } else {
                let (variant, artifact_path) = built
                    .iter()
                    .find(|(variant, _)| variant.name == participant)
                    .ok_or_else(|| format!("unknown participant {participant}"))?;
                Some(run_variant(
                    &compiler,
                    variant,
                    artifact_path,
                    &manifest.protocol,
                    &input_path,
                    &output_path,
                    scenario_root,
                    scratch.path(),
                    library_home,
                )?)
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
            } else if twin.is_some() {
                if let Some(checks) = twin_checks.get_mut(&participant) {
                    *checks &= passed;
                }
            } else if let Some(checks) = variant_checks.get_mut(&participant) {
                *checks &= passed;
            }
            if index >= warmups {
                if is_baseline {
                    if baseline_timed {
                        let sample = sample.ok_or_else(|| {
                            "baseline produced no timed sample after establishing timing".to_owned()
                        })?;
                        baseline_samples.push(sample.seconds);
                        if manifest.protocol == "window_ns" {
                            baseline_windows_seconds.push(sample.windows_s);
                        }
                    }
                } else if twin.is_some() {
                    let sample = sample
                        .ok_or_else(|| format!("twin {participant} produced no process sample"))?;
                    twin_samples
                        .get_mut(&participant)
                        .ok_or_else(|| "missing twin samples".to_owned())?
                        .push(sample.seconds);
                    if manifest.protocol == "window_ns" {
                        twin_windows
                            .get_mut(&participant)
                            .ok_or_else(|| "missing twin windows".to_owned())?
                            .push(sample.windows_s);
                        twin_first_rep
                            .get_mut(&participant)
                            .ok_or_else(|| "missing twin first-rep samples".to_owned())?
                            .push(sample.first_rep_s);
                    }
                } else {
                    let sample = sample.ok_or_else(|| {
                        format!("variant {participant} produced no process sample")
                    })?;
                    variant_samples
                        .get_mut(&participant)
                        .ok_or_else(|| "missing variant samples".to_owned())?
                        .push(sample.seconds);
                    if manifest.protocol == "window_ns" {
                        variant_windows
                            .get_mut(&participant)
                            .ok_or_else(|| "missing variant windows".to_owned())?
                            .push(sample.windows_s);
                        variant_first_rep
                            .get_mut(&participant)
                            .ok_or_else(|| "missing variant first-rep samples".to_owned())?
                            .push(sample.first_rep_s);
                    }
                }
            }
        }
    }
    let twin_results: Vec<TwinResult> = manifest
        .twin
        .iter()
        .map(|twin| TwinResult {
            name: twin.name.clone(),
            samples: twin_samples.remove(&twin.name).unwrap_or_default(),
            windows_seconds: twin_windows.remove(&twin.name).unwrap_or_default(),
            first_rep_seconds: twin_first_rep.remove(&twin.name).unwrap_or_default(),
            passed: twin_checks.remove(&twin.name).unwrap_or(false),
        })
        .collect();
    let mut results = Vec::new();
    for (variant, _) in built {
        let samples = variant_samples.remove(&variant.name).unwrap_or_default();
        let ratios = twin_ratios(&samples, &twin_results);
        results.push(ScenarioResult {
            name: scenario_root
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            variant: variant.name.clone(),
            size: size_name.to_owned(),
            baseline_samples: baseline_samples.clone(),
            samples,
            windows_seconds: variant_windows.remove(&variant.name).unwrap_or_default(),
            baseline_windows_seconds: baseline_windows_seconds.clone(),
            first_rep_seconds: variant_first_rep.remove(&variant.name).unwrap_or_default(),
            ratios,
            twins: twin_results.clone(),
            baseline_timed,
            passed: variant_passed(
                baseline_checks_ok,
                variant_checks.remove(&variant.name).unwrap_or(false),
                &twin_results,
            ),
            commit: commit.to_owned(),
            git_dirty,
            compiler: compiler_identity.clone(),
            power,
            host: host.to_owned(),
            load_average: load_average.to_vec(),
        });
    }
    Ok(results)
}

/// A variant passes only when the baseline, its own output, and every declared twin pass their
/// checks; a twin mismatch therefore fails the scenario.
fn variant_passed(baseline_checks_ok: bool, variant_check: bool, twins: &[TwinResult]) -> bool {
    baseline_checks_ok && variant_check && twins.iter().all(|twin| twin.passed)
}

/// Each recorded twin contributes its median beside the variant's median so a report can compare
/// the same Faber variant against every shipped reference tier.
fn twin_ratios(variant_samples: &[f64], twins: &[TwinResult]) -> BTreeMap<String, f64> {
    let variant_median = median_option(variant_samples);
    twins
        .iter()
        .filter_map(|twin| {
            let twin_median = median_option(&twin.samples)?;
            Some((twin.name.clone(), variant_median? / twin_median))
        })
        .collect()
}

fn baseline_is_timed(protocol: &str, initial_sample: Option<&ProcessSample>) -> bool {
    protocol != "window_ns" || initial_sample.is_some()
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

fn extract_windows(stdout: &[u8]) -> Option<WindowSample> {
    let text = String::from_utf8_lossy(stdout);
    let mut sample = WindowSample::default();
    let mut json_windows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("gpu-perf: first_rep_ns ") {
            if let Ok(ns) = rest.trim().parse::<f64>() {
                if ns.is_finite() && ns >= 0.0 {
                    sample.first_rep_s = Some(ns / 1_000_000_000.0);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("gpu-perf: window_ns ") {
            if let Ok(ns) = rest.trim().parse::<f64>() {
                if ns.is_finite() && ns >= 0.0 {
                    sample.windows_s.push(ns / 1_000_000_000.0);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("gpu-perf: result ") {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(rest.trim()) {
                if let Some(windows) = value
                    .get("windows_ns")
                    .and_then(serde_json::Value::as_array)
                {
                    json_windows.extend(windows.iter().filter_map(|item| {
                        let ns = item.as_f64()?;
                        (ns.is_finite() && ns >= 0.0).then_some(ns / 1_000_000_000.0)
                    }));
                }
            }
        }
    }
    if !json_windows.is_empty() {
        sample.windows_s = json_windows;
    }
    (sample.first_rep_s.is_some() || !sample.windows_s.is_empty()).then_some(sample)
}

#[allow(clippy::too_many_arguments)]
fn run_one(
    label: &str,
    template: &str,
    protocol: &str,
    scenario: &Path,
    scratch: &Path,
    input: &Path,
    output: &Path,
    size_name: &str,
    parameters: &str,
    root: &Path,
    timed: bool,
) -> Result<Option<ProcessSample>, String> {
    let started = Instant::now();
    let child = execute_shell_raw(
        template, scenario, scratch, input, output, output, size_name, parameters, root,
    )?;
    require_success(&child, &format!("{label} run"))?;
    let wall_elapsed = started.elapsed().as_secs_f64();
    if !output.is_file() {
        return Err(format!(
            "{label} command did not create {}",
            output.display()
        ));
    }
    if protocol == "window_ns" {
        let file_bytes = fs::read(output).unwrap_or_default();
        let windows = extract_windows(&child.stdout).or_else(|| extract_windows(&file_bytes));
        let Some(windows) = windows.filter(|sample| !sample.windows_s.is_empty()) else {
            if timed {
                return Err(format!("{label} produced no gpu-perf window_ns samples"));
            }
            return Ok(None);
        };
        return Ok(Some(ProcessSample {
            seconds: median(&windows.windows_s),
            windows_s: windows.windows_s,
            first_rep_s: windows.first_rep_s,
        }));
    }
    Ok(Some(ProcessSample {
        seconds: wall_elapsed,
        windows_s: Vec::new(),
        first_rep_s: None,
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_variant(
    compiler: &Path,
    variant: &Variant,
    artifact_or_package: &Path,
    protocol: &str,
    input: &Path,
    output: &Path,
    scenario: &Path,
    scratch: &Path,
    library_home: Option<&Path>,
) -> Result<ProcessSample, String> {
    let raw_args = fs::read_to_string(input).map_err(|error| error.to_string())?;
    let sanitized_args: Vec<String> = raw_args
        .replace("{output}", &output.to_string_lossy())
        .replace("{out}", &output.to_string_lossy())
        .replace("{input}", &input.to_string_lossy())
        .split_whitespace()
        .map(|tok| {
            if let Some((_, val)) = tok.split_once('=') {
                if !tok.starts_with('-') {
                    return val.to_owned();
                }
            }
            tok.to_owned()
        })
        .collect();
    let started = Instant::now();
    let mut command = if variant.mode == "run-device" {
        let mut cmd = crate::cli_command_for(compiler);
        let device = match variant.device.as_str() {
            "gpu" => "metal",
            other => other,
        };
        cmd.arg("run")
            .arg("--device")
            .arg(device)
            .args(&variant.build_flags);
        if let Some(home) = library_home {
            cmd.arg("--library-home").arg(home);
        }
        cmd.arg(artifact_or_package).arg("--");
        cmd
    } else {
        Command::new(artifact_or_package)
    };
    command
        .args(&sanitized_args)
        .current_dir(scenario)
        .env("CARGO_TARGET_DIR", scratch.join("cargo-target"));
    let result = run_bounded(&mut command, Stdio::null(), Duration::from_secs(120))
        .map_err(|error| describe_child(&error, &format!("variant {}", variant.name)))?;
    let wall_elapsed = started.elapsed().as_secs_f64();
    if !result.status.success() {
        return Err(format!(
            "variant {} failed ({}): {}",
            variant.name,
            result.status,
            String::from_utf8_lossy(&result.stderr)
        ));
    }
    if !output.is_file() {
        fs::write(output, &result.stdout).map_err(|error| error.to_string())?;
    }
    if protocol == "window_ns" {
        let windows = extract_windows(&result.stdout)
            .filter(|sample| !sample.windows_s.is_empty())
            .ok_or_else(|| {
                format!(
                    "variant {} produced no gpu-perf window_ns samples",
                    variant.name
                )
            })?;
        return Ok(ProcessSample {
            seconds: median(&windows.windows_s),
            windows_s: windows.windows_s,
            first_rep_s: windows.first_rep_s,
        });
    }
    Ok(ProcessSample {
        seconds: wall_elapsed,
        windows_s: Vec::new(),
        first_rep_s: None,
    })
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

#[path = "perf_reentry.rs"]
mod perf_reentry;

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
    let invocation = crate::cli_reentry::cli_reentry().map_err(|error| error.to_string())?;
    let adapter = perf_reentry::Adapter::new(&invocation)?;
    process.env("FABER_BIN", adapter.path());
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
    let mut kept = Vec::new();
    let mut current_header = header;
    let mut saw_faber = false;
    loop {
        if current_header.starts_with("+++ toml") {
            kept.push(current_header);
            let mut next_header = None;
            for line in lines.by_ref() {
                if line.starts_with("+++") {
                    next_header = Some(line);
                    break;
                }
                kept.push(line);
            }
            let Some(next) = next_header else {
                break;
            };
            current_header = next;
            continue;
        }
        if current_header == "+++ faber"
            || current_header.starts_with("+++ faber ")
                && !current_header.starts_with("+++ faber test")
        {
            saw_faber = true;
            kept.push(current_header);
            for line in lines.by_ref() {
                if line.starts_with("+++") {
                    break;
                }
                kept.push(line);
            }
            break;
        }
        return Err(format!(
            "{} does not start with a Faber source section",
            path.display()
        ));
    }
    if !saw_faber {
        return Err(format!(
            "{} does not start with a Faber source section",
            path.display()
        ));
    }
    fs::write(&path, format!("{}\n", kept.join("\n")))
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
        let base = median_option(&result.baseline_samples);
        let mid = median(&result.samples);
        let ratio_text =
            base.map_or_else(|| "-".to_owned(), |seconds| format!("{:.3}", mid / seconds));
        table.push_str(&format!(
            "| {}/{} | {:.6} | {:.6} | {:.6} | {} | {} |\n",
            result.name,
            result.variant,
            mid,
            percentile(&result.samples, 0.1),
            percentile(&result.samples, 0.9),
            ratio_text,
            if result.passed { "PASS" } else { "FAIL" }
        ));
        for twin in &result.twins {
            let Some(twin_median) = median_option(&twin.samples) else {
                continue;
            };
            let twin_ratio = base.map_or_else(
                || "-".to_owned(),
                |seconds| format!("{:.3}", twin_median / seconds),
            );
            table.push_str(&format!(
                "| {}/{} (twin) | {:.6} | {:.6} | {:.6} | {} | {} |\n",
                result.name,
                twin.name,
                twin_median,
                percentile(&twin.samples, 0.1),
                percentile(&twin.samples, 0.9),
                twin_ratio,
                if twin.passed { "PASS" } else { "FAIL" }
            ));
        }
    }
    table
}

fn median_option(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| median(values))
}

fn json_row<'a>(result: &'a ScenarioResult, device: &'a str) -> JsonRow<'a> {
    let baseline_median = median_option(&result.baseline_samples);
    let variant_median = median(&result.samples);
    let twins = result
        .twins
        .iter()
        .map(|twin| {
            let twin_median = median_option(&twin.samples);
            TwinJson {
                name: &twin.name,
                samples_seconds: &twin.samples,
                windows_seconds: &twin.windows_seconds,
                first_rep_seconds: &twin.first_rep_seconds,
                median_seconds: twin_median,
                ratio_to_baseline: twin_median
                    .zip(baseline_median)
                    .map(|(twin_seconds, baseline_seconds)| twin_seconds / baseline_seconds),
                check: if twin.passed { "pass" } else { "fail" },
            }
        })
        .collect();
    JsonRow {
        schema: 2,
        scenario: &result.name,
        variant: &result.variant,
        device,
        size: &result.size,
        baseline_samples_seconds: &result.baseline_samples,
        samples_seconds: &result.samples,
        windows_seconds: &result.windows_seconds,
        baseline_windows_seconds: &result.baseline_windows_seconds,
        first_rep_seconds: &result.first_rep_seconds,
        baseline_timed: result.baseline_timed,
        baseline_median_seconds: baseline_median,
        median_seconds: variant_median,
        p10_seconds: percentile(&result.samples, 0.1),
        p90_seconds: percentile(&result.samples, 0.9),
        ratio_to_baseline: baseline_median.map(|baseline| variant_median / baseline),
        ratios: &result.ratios,
        twins,
        check: if result.passed { "pass" } else { "fail" },
        commit: &result.commit,
        git: GitJson {
            head: &result.commit,
            dirty: result.git_dirty,
        },
        compiler: CompilerJson {
            path: &result.compiler.path,
            sha256: &result.compiler.sha256,
            profile: result.compiler.profile,
        },
        power: result.power,
        host: &result.host,
        load_average_at_start: &result.load_average,
    }
}

fn resolve_commit(root: &Path) -> String {
    #[cfg(feature = "run")]
    let embedded = super::run_stats::build_commit();
    #[cfg(not(feature = "run"))]
    let embedded: Option<String> = None;
    resolve_commit_with(root, embedded.as_deref())
}

pub(super) fn resolve_commit_with(root: &Path, embedded: Option<&str>) -> String {
    git_value(root, &["rev-parse", "HEAD"])
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .or_else(|| {
            embedded
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "unknown".to_owned())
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

fn compiler_identity() -> Result<CompilerIdentity, String> {
    let path = std::env::current_exe().map_err(|error| error.to_string())?;
    let bytes =
        fs::read(&path).map_err(|error| format!("read compiler {}: {error}", path.display()))?;
    Ok(CompilerIdentity {
        path: path.to_string_lossy().into_owned(),
        sha256: handroll::sha256_hex(bytes),
        profile: if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    })
}

fn power_state() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        let Ok(output) = Command::new("pmset").args(["-g", "batt"]).output() else {
            return "unknown";
        };
        if !output.status.success() {
            return "unknown";
        }
        let text = String::from_utf8_lossy(&output.stdout);
        if text.contains("AC Power") {
            "ac"
        } else if text.contains("Battery Power") {
            "battery"
        } else {
            "unknown"
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        "unknown"
    }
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

#[derive(Clone, Debug, Default, Deserialize)]
struct SuitePerfDefaults {
    warmups: Option<usize>,
    repetitions: Option<usize>,
    targets: Option<Vec<String>>,
    threads: Option<Vec<u32>>,
}

fn load_suite_perf_defaults(input: &Path) -> SuitePerfDefaults {
    let corpus_toml = if input.join("corpus.toml").is_file() {
        input.join("corpus.toml")
    } else {
        return SuitePerfDefaults::default();
    };
    fs::read_to_string(corpus_toml)
        .ok()
        .and_then(|text| toml::from_str::<toml::Value>(&text).ok())
        .and_then(|val| val.get("perf").cloned())
        .and_then(|perf| perf.try_into::<SuitePerfDefaults>().ok())
        .unwrap_or_default()
}

fn run_corpus_perf(args: &PerfArgs, input: &Path, root: &Path) -> Result<(), String> {
    let resolved = if input.is_absolute() {
        input.to_path_buf()
    } else {
        root.join(input)
    };
    let defaults = load_suite_perf_defaults(&resolved);
    let is_suite = resolved.join("corpus.toml").is_file();
    let targets = if !args.targets.is_empty() {
        args.targets.clone()
    } else if let Some(suite_targets) = defaults.targets {
        suite_targets
    } else if is_suite {
        vec![
            "c".to_owned(),
            "rust".to_owned(),
            "clif-jit".to_owned(),
            "clif".to_owned(),
            "go".to_owned(),
            "swift".to_owned(),
            "ts".to_owned(),
            "python".to_owned(),
        ]
    } else {
        vec!["clif-jit".to_owned(), "rust".to_owned()]
    };
    let thread_counts = if !args.threads.is_empty() {
        args.threads.clone()
    } else if let Some(suite_threads) = defaults.threads {
        suite_threads
    } else if is_suite {
        vec![1, 8]
    } else {
        Vec::new()
    };
    let warmups = args
        .warmup
        .map(|w| w as usize)
        .or(defaults.warmups)
        .unwrap_or(1);
    let repetitions = args
        .reps
        .map(|r| r as usize)
        .or(defaults.repetitions)
        .unwrap_or(5);
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let max_load = args
        .max_load
        .unwrap_or_else(|| (cpus as f64 / 2.0).max(2.0));
    let load_start = host_load_average().first().copied();
    if let Some(load) = load_start {
        if load > max_load {
            return Err(format!(
                "refuse: load average {load:.2} is above the gate {max_load:.2}"
            ));
        }
    }
    let commit = resolve_commit(root);
    let dirty = git_value(root, &["status", "--porcelain"])
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let host = host_name();
    let compiler = std::env::current_exe().map_err(|error| error.to_string())?;
    let mut columns = Vec::new();
    for target in &targets {
        columns.push(target.clone());
        if target == "clif-jit" {
            for count in &thread_counts {
                columns.push(format!("clif-jit@{count}"));
            }
        }
    }
    let mut case_order: Vec<String> = Vec::new();
    let mut results: BTreeMap<String, BTreeMap<String, serde_json::Value>> = BTreeMap::new();
    for target in &targets {
        let rows = query_corpus_rows(&compiler, input, target, args, root)?;
        for row in rows {
            let case = row
                .get("case")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("case")
                .to_owned();
            if !case_order.contains(&case) {
                case_order.push(case.clone());
            }
            let status = row
                .get("status")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("fail");
            if status != "pass" {
                let cell = serde_json::json!({
                    "status": status,
                    "reason": row.get("reason").cloned().unwrap_or(serde_json::Value::Null),
                });
                results
                    .entry(case)
                    .or_default()
                    .insert(target.clone(), cell);
                continue;
            }
            let Some(cmd_obj) = row.get("command") else {
                let cell = serde_json::json!({
                    "status": "untimed",
                    "reason": "the row records no run command",
                });
                results
                    .entry(case)
                    .or_default()
                    .insert(target.clone(), cell);
                continue;
            };
            match time_recorded_command(cmd_obj, warmups, repetitions, root) {
                Ok((samples_ms, first_rep_ms, verified_stdout)) => {
                    let med = (median(&samples_ms) * 1000.0).round() / 1000.0;
                    let rounded: Vec<f64> = samples_ms
                        .iter()
                        .map(|s| (s * 1000.0).round() / 1000.0)
                        .collect();
                    let cell = serde_json::json!({
                        "status": "pass",
                        "samples_ms": rounded,
                        "median_ms": med,
                        "first_rep_ms": first_rep_ms.map(|s| (s * 1000.0).round() / 1000.0),
                    });
                    results
                        .entry(case.clone())
                        .or_default()
                        .insert(target.clone(), cell);
                    if target == "clif-jit" {
                        for &count in &thread_counts {
                            let col_name = format!("clif-jit@{count}");
                            let t_cell = time_threaded_clif_jit(
                                cmd_obj,
                                count,
                                &verified_stdout,
                                warmups,
                                repetitions,
                                root,
                            );
                            results
                                .entry(case.clone())
                                .or_default()
                                .insert(col_name, t_cell);
                        }
                    }
                }
                Err(reason) => {
                    let cell = serde_json::json!({
                        "status": "error",
                        "reason": reason,
                    });
                    results
                        .entry(case)
                        .or_default()
                        .insert(target.clone(), cell);
                }
            }
        }
    }
    let load_end = host_load_average().first().copied();
    if let Some(load) = load_end {
        if load > max_load {
            return Err(format!(
                "refuse: end load average {load:.2} is above the gate {max_load:.2}"
            ));
        }
    }
    print!(
        "{}",
        render_corpus_perf_table(&case_order, &columns, &results)
    );
    if let Some(json_path) = &args.json {
        let payload = serde_json::json!({
            "schema": 2,
            "faber": compiler.to_string_lossy(),
            "repeat": repetitions,
            "warmup": warmups,
            "targets": targets,
            "threads": thread_counts,
            "git": { "head": commit, "dirty": dirty },
            "host": { "node": host, "system": std::env::consts::OS, "cpus": cpus },
            "max_load": max_load,
            "load": { "start": load_start, "end": load_end },
            "results": results,
        });
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        if let Some(parent) = json_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(json_path, format!("{text}\n")).map_err(|e| e.to_string())?;
    }
    let settled = ["pass", "refused", "not-applicable"];
    let any_failed = results.values().any(|row| {
        row.values().any(|cell| {
            let st = cell
                .get("status")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("error");
            !settled.contains(&st)
        })
    });
    if any_failed {
        return Err("one or more target benchmark cells failed".to_owned());
    }
    Ok(())
}

fn query_corpus_rows(
    compiler: &Path,
    input: &Path,
    target: &str,
    args: &PerfArgs,
    root: &Path,
) -> Result<Vec<serde_json::Value>, String> {
    let mut cmd = crate::cli_command_for(compiler);
    cmd.arg("corpus")
        .arg(input)
        .arg("--target")
        .arg(target)
        .arg("--release")
        .current_dir(root);
    if let Some(home) = args.library.library_home.as_deref() {
        cmd.arg("--library-home")
            .arg(faber_cli::package::absolutize_path(home));
    }
    for d in &args.domain {
        cmd.arg("--domain").arg(d);
    }
    for c in &args.category {
        cmd.arg("--category").arg(c);
    }
    for c in &args.case {
        cmd.arg("--case").arg(c);
    }
    let output = run_bounded(&mut cmd, Stdio::null(), Duration::from_secs(600))
        .map_err(|e| describe_child(&e, &format!("corpus build/verify on {target}")))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut rows = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if val.get("type").and_then(serde_json::Value::as_str) == Some("case") {
                rows.push(val);
            }
        }
    }
    if rows.is_empty() {
        return Err(format!(
            "corpus {target}: produced no case rows ({})",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    Ok(rows)
}

/// Time a corpus-recorded command: `warmup` discarded runs, then `repeat` sampled runs, all
/// full processes. Besides the samples, the first run's wall time is reported as the cold
/// `first_rep` (page-in, first compile) so a report can attribute growth to process startup
/// or steady execution; the median that gates comparisons is unchanged.
fn time_recorded_command(
    command: &serde_json::Value,
    warmup: usize,
    repeat: usize,
    root: &Path,
) -> Result<(Vec<f64>, Option<f64>, Vec<u8>), String> {
    let argv = command
        .get("argv")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "missing argv in recorded command".to_owned())?
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if argv.is_empty() {
        return Err("empty argv in recorded command".to_owned());
    }
    let cwd = command
        .get("cwd")
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| root.to_path_buf());
    let mut expected: Option<Vec<u8>> = None;
    let mut samples = Vec::with_capacity(repeat);
    let mut first_rep_ms: Option<f64> = None;
    for index in 0..(warmup + repeat) {
        let mut child = crate::cli_command_for(Path::new(&argv[0]));
        child.args(&argv[1..]).current_dir(&cwd);
        let started = Instant::now();
        let output = run_bounded(&mut child, Stdio::null(), Duration::from_secs(120))
            .map_err(|e| describe_child(&e, &argv[0]))?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        if index == 0 {
            first_rep_ms = Some(elapsed_ms);
        }
        if !output.status.success() {
            return Err(format!(
                "exit {}: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        if let Some(ref exp) = expected {
            if &output.stdout != exp {
                return Err("stdout changed between runs".to_owned());
            }
        } else {
            expected = Some(output.stdout);
        }
        if index >= warmup {
            samples.push(elapsed_ms);
        }
    }
    Ok((samples, first_rep_ms, expected.unwrap_or_default()))
}

fn time_threaded_clif_jit(
    command: &serde_json::Value,
    count: u32,
    verified_stdout: &[u8],
    warmup: usize,
    repeat: usize,
    root: &Path,
) -> serde_json::Value {
    let Some(argv_arr) = command.get("argv").and_then(serde_json::Value::as_array) else {
        return serde_json::json!({ "status": "untimed", "reason": "missing argv" });
    };
    let argv: Vec<String> = argv_arr
        .iter()
        .filter_map(serde_json::Value::as_str)
        .map(str::to_owned)
        .collect();
    if argv.len() < 4 || argv[1] != "run" || argv[2] != "--target" || argv[3] != "clif-jit" {
        return serde_json::json!({
            "status": "untimed",
            "reason": "the clif-jit command has an unexpected shape",
        });
    }
    let mut rest = Vec::new();
    let mut skip = false;
    for arg in &argv[4..] {
        if skip {
            skip = false;
            continue;
        }
        if arg == "--device" {
            skip = true;
            continue;
        }
        if arg.starts_with("--device=") {
            continue;
        }
        rest.push(arg.clone());
    }
    let mut threaded_argv = vec![
        argv[0].clone(),
        "run".to_owned(),
        "--target".to_owned(),
        "clif-jit".to_owned(),
        "--device".to_owned(),
        "cpu".to_owned(),
        "--threads".to_owned(),
        count.to_string(),
    ];
    threaded_argv.extend(rest);
    let threaded = serde_json::json!({
        "argv": threaded_argv,
        "cwd": command.get("cwd").cloned().unwrap_or(serde_json::Value::Null),
    });
    match time_recorded_command(&threaded, warmup, repeat, root) {
        Ok((samples_ms, first_rep_ms, stdout)) => {
            if stdout != verified_stdout {
                return serde_json::json!({
                    "status": "error",
                    "reason": format!("output differs from the verified clif-jit run at {count} threads"),
                });
            }
            let med = (median(&samples_ms) * 1000.0).round() / 1000.0;
            let rounded: Vec<f64> = samples_ms
                .iter()
                .map(|s| (s * 1000.0).round() / 1000.0)
                .collect();
            serde_json::json!({
                "status": "pass",
                "samples_ms": rounded,
                "median_ms": med,
                "first_rep_ms": first_rep_ms.map(|s| (s * 1000.0).round() / 1000.0),
            })
        }
        Err(reason) => serde_json::json!({ "status": "error", "reason": reason }),
    }
}

fn render_corpus_perf_table(
    cases: &[String],
    columns: &[String],
    results: &BTreeMap<String, BTreeMap<String, serde_json::Value>>,
) -> String {
    let name_width = cases
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(4)
        .max("geomean ratio".len());
    let mut out = format!("{:<width$}", "case", width = name_width);
    for col in columns {
        out.push_str(&format!("{col:>18}"));
    }
    out.push('\n');
    out.push_str(&"-".repeat(name_width + 18 * columns.len()));
    out.push('\n');
    let mut ratios: BTreeMap<String, Vec<f64>> =
        columns.iter().map(|c| (c.clone(), Vec::new())).collect();
    for case in cases {
        let cells = results.get(case);
        let fastest = cells
            .and_then(|map| {
                map.values()
                    .filter_map(|c| c.get("median_ms").and_then(serde_json::Value::as_f64))
                    .reduce(f64::min)
            })
            .filter(|&v| v > 0.0);
        out.push_str(&format!("{case:<width$}", width = name_width));
        for col in columns {
            let cell = cells.and_then(|m| m.get(col));
            let text = if let Some(med) =
                cell.and_then(|c| c.get("median_ms").and_then(serde_json::Value::as_f64))
            {
                let ratio = fastest.map_or(1.0, |f| med / f);
                if let Some(vec) = ratios.get_mut(col) {
                    vec.push(ratio);
                }
                format!("{med:.1} ({ratio:.1}x)")
            } else {
                cell.and_then(|c| c.get("status").and_then(serde_json::Value::as_str))
                    .unwrap_or("-")
                    .to_owned()
            };
            out.push_str(&format!("{text:>18}"));
        }
        out.push('\n');
    }
    out.push_str(&format!("{:<width$}", "geomean ratio", width = name_width));
    for col in columns {
        let vals = ratios.get(col).map(Vec::as_slice).unwrap_or(&[]);
        if vals.is_empty() {
            out.push_str(&format!("{:>18}", "-"));
        } else {
            let mean = (vals.iter().map(|v| v.ln()).sum::<f64>() / vals.len() as f64).exp();
            let count = if vals.len() == cases.len() {
                String::new()
            } else {
                format!(" ({}/{})", vals.len(), cases.len())
            };
            out.push_str(&format!("{:>18}", format!("{mean:.2}x{count}")));
        }
    }
    out.push('\n');
    out
}

fn dispersion_pct(samples: &[f64]) -> Result<f64, String> {
    if samples.len() < 3 {
        return Err(format!(
            "comparisons require at least 3 samples per row (got {})",
            samples.len()
        ));
    }
    let med = median(samples);
    if med <= 0.0 {
        return Err("median must be positive".to_owned());
    }
    let p25 = percentile(samples, 0.25);
    let p75 = percentile(samples, 0.75);
    Ok((p75 - p25) / med * 100.0)
}

#[derive(Clone, Debug, PartialEq)]
struct CompareRowVerdict {
    key: String,
    base_median: f64,
    cand_median: f64,
    gain_pct: f64,
    threshold_pct: f64,
    verdict: &'static str,
}

fn compare_sample_maps(
    base_rows: &BTreeMap<String, Vec<f64>>,
    cand_rows: &BTreeMap<String, Vec<f64>>,
) -> Result<(Vec<CompareRowVerdict>, bool), String> {
    if base_rows.is_empty() {
        return Err("receipt contains no comparable timed rows".to_owned());
    }
    let mut verdicts = Vec::new();
    let mut any_gain = false;
    let mut any_regression = false;
    for (key, b_samples) in base_rows {
        let Some(c_samples) = cand_rows.get(key) else {
            return Err(format!("candidate receipt is missing row {key:?}"));
        };
        let b_med = median(b_samples);
        let c_med = median(c_samples);
        let gain_pct = (b_med - c_med) / b_med * 100.0;
        let nb = dispersion_pct(b_samples)?;
        let nc = dispersion_pct(c_samples)?;
        let threshold_pct = nb.max(nc);
        let verdict = if gain_pct >= 10.0 && gain_pct > threshold_pct {
            any_gain = true;
            "gain"
        } else if -gain_pct > threshold_pct {
            any_regression = true;
            "regression"
        } else {
            "within-noise"
        };
        verdicts.push(CompareRowVerdict {
            key: key.clone(),
            base_median: b_med,
            cand_median: c_med,
            gain_pct,
            threshold_pct,
            verdict,
        });
    }
    Ok((verdicts, any_gain && !any_regression))
}

fn extract_receipt_rows(path: &Path) -> Result<(String, BTreeMap<String, Vec<f64>>), String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut rows = BTreeMap::new();
    let mut host = String::from("unknown");
    if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&text) {
        if let Some(h) = doc
            .get("host")
            .and_then(|h| h.get("node").or(Some(h)))
            .and_then(serde_json::Value::as_str)
        {
            host = h.to_owned();
        }
        if let Some(arr) = doc.get("results").and_then(serde_json::Value::as_array) {
            for item in arr {
                let case = item
                    .get("case")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("case");
                let target = item
                    .get("target")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("target");
                if let Some(reps) = item.get("rep_ms").and_then(serde_json::Value::as_array) {
                    let vals: Vec<f64> =
                        reps.iter().filter_map(serde_json::Value::as_f64).collect();
                    if !vals.is_empty() {
                        rows.insert(format!("{case}/{target}"), vals);
                    }
                }
            }
        } else if let Some(map) = doc.get("results").and_then(serde_json::Value::as_object) {
            for (case, targets) in map {
                if let Some(tmap) = targets.as_object() {
                    for (target, cell) in tmap {
                        if let Some(samples) =
                            cell.get("samples_ms").and_then(serde_json::Value::as_array)
                        {
                            let vals: Vec<f64> = samples
                                .iter()
                                .filter_map(serde_json::Value::as_f64)
                                .collect();
                            if !vals.is_empty() {
                                rows.insert(format!("{case}/{target}"), vals);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let row: serde_json::Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("{}: invalid JSONL: {e}", path.display()))?;
            if let Some(h) = row.get("host").and_then(serde_json::Value::as_str) {
                host = h.to_owned();
            }
            let scenario = row
                .get("scenario")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("scenario");
            let variant = row
                .get("variant")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("variant");
            if let Some(samples) = row
                .get("samples_seconds")
                .and_then(serde_json::Value::as_array)
            {
                let vals: Vec<f64> = samples
                    .iter()
                    .filter_map(serde_json::Value::as_f64)
                    .map(|s| s * 1000.0)
                    .collect();
                if !vals.is_empty() {
                    rows.insert(format!("{scenario}/{variant}"), vals);
                }
            }
        }
    }
    Ok((host, rows))
}

fn run_compare_receipts(base_path: &Path, cand_path: &Path) -> Result<(), String> {
    let (base_host, base_rows) = extract_receipt_rows(base_path)?;
    let (cand_host, cand_rows) = extract_receipt_rows(cand_path)?;
    if base_host != cand_host {
        return Err(format!(
            "refuse: different hosts ({base_host} vs {cand_host})"
        ));
    }
    let (verdicts, keep) = compare_sample_maps(&base_rows, &cand_rows)?;
    println!(
        "{:<28} {:>10} {:>10} {:>8} {:>8}  verdict",
        "row", "base ms", "cand ms", "gain %", "noise %"
    );
    for v in &verdicts {
        println!(
            "{:<28} {:>10.3} {:>10.3} {:>+8.1} {:>8.1}  {}",
            v.key, v.base_median, v.cand_median, v.gain_pct, v.threshold_pct, v.verdict
        );
    }
    println!("\nverdict: {}", if keep { "KEEP" } else { "DISCARD" });
    if keep {
        Ok(())
    } else {
        Err("candidate discarded (no row cleared the 10% gain floor without regression)".to_owned())
    }
}

/// One rendered gap-report row: a case x tier x host comparison with its band and dominant term.
#[derive(Clone, Debug, PartialEq)]
struct ReportRow {
    case: String,
    variant: String,
    tier: String,
    host: String,
    ratio: Option<f64>,
    band: &'static str,
    dominant: &'static str,
    dominant_seconds: f64,
}

/// A carried-through receipt row whose scenario never ran.
#[derive(Clone, Debug, PartialEq)]
struct NotAttemptedLine {
    scenario: String,
    host: String,
    cause: String,
}

/// Per-window device-launch-latency floor for the launch-bound dominant term: the per-rep time
/// explainable by launch latency is capped at one floor per recorded window.
const LAUNCH_FLOOR_SECONDS: f64 = 10e-6;

/// Band labels for a tier ratio: <=1.25 parity, <=2 near, <=5 gap, >5 far.
fn band_for(ratio: f64) -> &'static str {
    if ratio <= 1.25 {
        "parity"
    } else if ratio <= 2.0 {
        "near"
    } else if ratio <= 5.0 {
        "gap"
    } else {
        "far"
    }
}

/// The largest dominant-term candidate for one schema 2 receipt row: cold excess (first rep minus
/// the median window), the launch-bound share (per-rep time at or below one launch-latency floor
/// per recorded window; omitted without window receipts), and throughput (the rest). Ties keep
/// the earlier throughput reading.
fn dominant_term(row: &serde_json::Value) -> (&'static str, f64) {
    let median_seconds = row
        .get("median_seconds")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let windows: Vec<f64> = row
        .get("windows_seconds")
        .and_then(serde_json::Value::as_array)
        .map(|reps| {
            reps.iter()
                .filter_map(serde_json::Value::as_array)
                .flat_map(|windows| windows.iter().filter_map(serde_json::Value::as_f64))
                .collect()
        })
        .unwrap_or_default();
    let first_reps: Vec<f64> = row
        .get("first_rep_seconds")
        .and_then(serde_json::Value::as_array)
        .map(|reps| reps.iter().filter_map(serde_json::Value::as_f64).collect())
        .unwrap_or_default();
    let cold = if first_reps.is_empty() {
        0.0
    } else {
        let window_median = if windows.is_empty() {
            0.0
        } else {
            median(&windows)
        };
        (median(&first_reps) - window_median).max(0.0)
    };
    let launch = if windows.is_empty() {
        0.0
    } else {
        median_seconds
            .min(LAUNCH_FLOOR_SECONDS * windows.len() as f64)
            .max(0.0)
    };
    let throughput = (median_seconds - launch).max(0.0);
    let mut best: (&'static str, f64) = ("throughput", throughput);
    if !windows.is_empty() && launch > best.1 {
        best = ("launch-bound", launch);
    }
    if cold > best.1 {
        best = ("cold", cold);
    }
    best
}

fn row_str<'a>(row: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    row.get(key).and_then(serde_json::Value::as_str)
}

/// Group receipt rows into report rows: one per case x tier (the baseline plus each twin named in
/// the `ratios` map) x host, each 09-placement variant over the same host's p1, and the carried
/// not-attempted lines. Returns the rows sorted by dominant seconds (so launch-bound cases rank
/// within the launch-bound block), the carried lines, and whether any row failed a check or never
/// ran.
fn build_report(receipts: &[serde_json::Value]) -> (Vec<ReportRow>, Vec<NotAttemptedLine>, bool) {
    let mut p1_medians: BTreeMap<(String, String), f64> = BTreeMap::new();
    for row in receipts {
        let Some(scenario) = row_str(row, "scenario") else {
            continue;
        };
        if !scenario.starts_with("09-placement") || row_str(row, "variant") != Some("p1") {
            continue;
        }
        if let (Some(host), Some(median)) = (
            row_str(row, "host"),
            row.get("median_seconds")
                .and_then(serde_json::Value::as_f64),
        ) {
            p1_medians.insert((scenario.to_owned(), host.to_owned()), median);
        }
    }
    let mut rows = Vec::new();
    let mut not_attempted = Vec::new();
    let mut failed = false;
    for row in receipts {
        if row_str(row, "verdict") == Some("not-attempted") {
            not_attempted.push(NotAttemptedLine {
                scenario: row_str(row, "scenario").unwrap_or("?").to_owned(),
                host: row_str(row, "host").unwrap_or("?").to_owned(),
                cause: row_str(row, "cause").unwrap_or("unspecified").to_owned(),
            });
            failed = true;
            continue;
        }
        let Some(scenario) = row_str(row, "scenario") else {
            continue;
        };
        if row_str(row, "check") == Some("fail") {
            failed = true;
        }
        let host = row_str(row, "host").unwrap_or("?");
        let variant = row_str(row, "variant").unwrap_or("?");
        let (dominant, dominant_seconds) = dominant_term(row);
        if scenario.starts_with("09-placement") {
            let ratio = p1_medians
                .get(&(scenario.to_owned(), host.to_owned()))
                .and_then(|&p1| {
                    row.get("median_seconds")
                        .and_then(serde_json::Value::as_f64)
                        .map(|median| median / p1)
                });
            rows.push(ReportRow {
                case: scenario.to_owned(),
                variant: variant.to_owned(),
                tier: "p1".to_owned(),
                host: host.to_owned(),
                ratio,
                band: ratio.map_or("-", band_for),
                dominant,
                dominant_seconds,
            });
            continue;
        }
        let mut tiers = vec![(
            "baseline".to_owned(),
            row.get("ratio_to_baseline")
                .and_then(serde_json::Value::as_f64),
        )];
        if let Some(ratios) = row.get("ratios").and_then(serde_json::Value::as_object) {
            for (twin, ratio) in ratios {
                tiers.push((twin.clone(), ratio.as_f64()));
            }
        }
        for (tier, ratio) in tiers {
            let Some(ratio) = ratio else {
                continue;
            };
            rows.push(ReportRow {
                case: scenario.to_owned(),
                variant: variant.to_owned(),
                tier,
                host: host.to_owned(),
                ratio: Some(ratio),
                band: band_for(ratio),
                dominant,
                dominant_seconds,
            });
        }
    }
    rows.sort_by(|a, b| {
        b.dominant_seconds
            .partial_cmp(&a.dominant_seconds)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.case.cmp(&b.case))
            .then_with(|| a.variant.cmp(&b.variant))
            .then_with(|| a.tier.cmp(&b.tier))
            .then_with(|| a.host.cmp(&b.host))
    });
    (rows, not_attempted, failed)
}

/// Render the gap report: the always-present `08-a2-full | blocked` row, the sorted comparison
/// rows, and one NOT ATTEMPTED line per carried receipt row.
fn render_report(rows: &[ReportRow], not_attempted: &[NotAttemptedLine]) -> String {
    let mut report = String::from(
        "# perf gap report\n\nRatio = Faber median / tier median; bands: <=1.25 parity, \
         <=2 near, <=5 gap, >5 far. Dominant term: cold excess (first rep minus median window), \
         launch-bound share (per-rep time at or below the device-launch-latency floor), or \
         throughput (the rest).\n\n| case | variant | tier | host | ratio | band | dominant |\n\
         | --- | --- | --- | --- | ---: | :---: | :--- |\n",
    );
    report.push_str("| 08-a2-full | - | - | - | - | blocked | - |\n");
    for row in rows {
        let ratio = row
            .ratio
            .map_or_else(|| "-".to_owned(), |ratio| format!("{ratio:.3}"));
        report.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            row.case, row.variant, row.tier, row.host, ratio, row.band, row.dominant
        ));
    }
    for line in not_attempted {
        report.push_str(&format!(
            "\nNOT ATTEMPTED {} on host {}: {}\n",
            line.scenario, line.host, line.cause
        ));
    }
    report
}

/// `--report <files...>`: read schema 2 and not-attempted receipt rows, render the gap report to
/// stdout or `--out`, and fail when a row has check=fail or verdict=not-attempted. Ratios never
/// affect the exit status.
fn run_report(args: &PerfArgs) -> Result<(), String> {
    let mut receipts = Vec::new();
    for path in &args.report {
        let text =
            fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
        for (index, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let row: serde_json::Value = serde_json::from_str(line).map_err(|error| {
                format!("{}:{}: invalid JSONL: {error}", path.display(), index + 1)
            })?;
            receipts.push(row);
        }
    }
    let (rows, not_attempted, failed) = build_report(&receipts);
    let markdown = render_report(&rows, &not_attempted);
    if let Some(out) = &args.output {
        if let Some(parent) = out.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
        fs::write(out, markdown).map_err(|error| format!("{}: {error}", out.display()))?;
    } else {
        print!("{markdown}");
    }
    if failed {
        return Err("report has a check=fail or not-attempted row".to_owned());
    }
    Ok(())
}

#[cfg(test)]
#[path = "perf_test.rs"]
mod perf_test;
