#![cfg(feature = "private-tests")]
use super::*;
use crate::cli::RunArgs;
use faber_cli::package::DeviceChoice;
use radix::module::diagnostics::{DiagnosticArg, DiagnosticId};
use radix::program::mir::DeviceSelection;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::Command;

struct TestTempDir(tempfile::TempDir);

impl Deref for TestTempDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        self.0.path()
    }
}

fn temp_dir(label: &str) -> TestTempDir {
    TestTempDir(
        tempfile::Builder::new()
            .prefix(&format!("faber-run-{label}-"))
            .tempdir()
            .expect("create temp dir"),
    )
}

fn resolve_route_selection(
    args: &RunArgs,
    input_path: &Path,
) -> Result<DeviceSelection, Box<radix::module::diagnostics::Diagnostic>> {
    resolve_route_options(args, input_path).map(|(selection, _)| selection)
}

fn run_args(path: PathBuf, device: Option<DeviceChoice>) -> RunArgs {
    RunArgs {
        cluster: None,
        token_file: None,
        local_partitions: None,
        join_timeout_ms: None,
        partition_budget_bytes: None,
        worker_port: None,
        advertise_addr: None,
        cluster_device: None,
        cluster_mesh: None,
        kernel: crate::cli::KernelPolicyArgs::default(),
        path,
        routing: crate::cli::PackageRoutingArgs::default(),
        library: crate::cli::LibraryHomeArgs::default(),
        target: None,
        source: crate::cli::SourcePolicyArgs::default(),
        device,
        threads: None,
        partitions: None,
        stream_chunk_bytes: None,
        stats: false,
        stats_file: None,
        shuffle_seed: None,
        debug: false,
        no_ir_cache: false,
        diagnostics: crate::cli::DiagnosticsArgs::default(),
        args: Vec::new(),
    }
}

// ── interpret-path input classification ─────────────────────────────────

#[test]
fn single_fab_file_detection() {
    let fab = PathBuf::from("script.fab");
    assert!(is_single_fab_file(&fab) || !fab.exists());
    assert!(!is_single_fab_file(Path::new(".")));
}

#[test]
fn hello_world_is_single_fab_file() {
    let fab = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/keyword/incipit/salve-munde.fab");
    assert!(is_single_fab_file(&fab));
}

#[test]
fn nonexistent_path_is_not_single_fab_file() {
    assert!(!is_single_fab_file(Path::new("/nonexistent/path.fab")));
}

// ── S1-5 device selection: precedence (CLI > manifest > auto) ────────────

fn write_manifest(dir: &Path, device_value: Option<&str>) {
    let device_line = match device_value {
        Some(device) => format!("device = \"{device}\"\n"),
        None => String::new(),
    };
    std::fs::write(
        dir.join("faber.toml"),
        format!(
            "[package]\nname = \"device-precedence\"\nversion = \"0.1.0\"\nedition = \"1\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[device]\n{device_line}"
        ),
    )
    .expect("write manifest");
}

#[test]
fn route_selection_cli_flag_overrides_manifest() {
    let dir = temp_dir("device-cli-overrides-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("metal"));
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cpu));
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Cpu);
}

#[test]
fn route_selection_manifest_used_when_no_cli_flag() {
    let dir = temp_dir("device-manifest-used");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("cuda"));
    let args = run_args(dir.to_path_buf(), None);
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Cuda);
}

#[test]
fn route_selection_defaults_to_cpu_without_manifest_key() {
    let dir = temp_dir("device-default-cpu");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let args = run_args(dir.to_path_buf(), None);
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Cpu);
}

#[test]
fn route_selection_defaults_to_cpu_without_manifest() {
    let dir = temp_dir("device-no-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    let args = run_args(dir.to_path_buf(), None);
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Cpu);
}

#[test]
fn route_selection_rejects_retired_auto_manifest_device() {
    let dir = temp_dir("device-auto-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("auto"));
    let args = run_args(dir.to_path_buf(), None);
    let err = resolve_route_selection(&args, &dir).expect_err("retired auto must fail closed");
    assert!(err.args.contains(&DiagnosticArg::new("device", "auto")));
    assert!(
        err.args
            .contains(&DiagnosticArg::new("key", "device.device"))
    );
    let rendered = radix::module::diagnostics::render_plain(&err);
    assert!(
        rendered.contains("cpu")
            && rendered.contains("metal")
            && rendered.contains("cuda")
            && rendered.contains("amd"),
        "expected supported devices in diagnostic: {rendered}"
    );
}

#[test]
fn route_selection_rejects_invalid_manifest_device() {
    let dir = temp_dir("device-invalid-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("rocm"));
    let args = run_args(dir.to_path_buf(), None);
    let err = resolve_route_selection(&args, &dir).expect_err("invalid value must fail closed");
    assert!(err.args.contains(&DiagnosticArg::new("device", "rocm")));
    assert!(
        err.args
            .contains(&DiagnosticArg::new("key", "device.device"))
    );
}

#[test]
fn route_selection_invalid_manifest_with_cli_flag_is_ignored() {
    // Precedence: the CLI flag wins, so an invalid manifest value never
    // blocks a package run that names the device explicitly.
    let dir = temp_dir("device-cli-overrides-invalid-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("rocm"));
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cpu));
    let selection = resolve_route_selection(&args, &dir).expect("CLI flag wins");
    assert_eq!(selection, DeviceSelection::Cpu);
}

#[test]
fn route_selection_cpu_flag_selects_the_cpu_route() {
    let dir = temp_dir("device-cpu-cli");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cpu));
    let selection = resolve_route_selection(&args, &dir).expect("cpu resolves");
    assert_eq!(selection, DeviceSelection::Cpu);
}

#[test]
fn route_selection_reference_flag_selects_the_reference_route() {
    let dir = temp_dir("device-reference-cli");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Interpreter));
    let selection = resolve_route_selection(&args, &dir).expect("reference resolves");
    assert_eq!(selection, DeviceSelection::Interpreter);
    // Same route semantics as `cpu` today.
    assert_eq!(
        selection.kernel_lowering(),
        DeviceSelection::Cpu.kernel_lowering()
    );
    assert_eq!(
        radix::program::mir::selection_kernel_policy(selection),
        radix::program::mir::selection_kernel_policy(DeviceSelection::Cpu)
    );

    let manifest_dir = temp_dir("device-reference-manifest");
    std::fs::write(manifest_dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&manifest_dir, Some("interpreter"));
    let manifest_args = run_args(manifest_dir.to_path_buf(), None);
    assert_eq!(
        resolve_route_selection(&manifest_args, &manifest_dir).expect("manifest reference"),
        DeviceSelection::Interpreter
    );
}

#[test]
fn route_selection_manifest_cpu_selects_the_cpu_route() {
    let dir = temp_dir("device-cpu-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("cpu"));
    let args = run_args(dir.to_path_buf(), None);
    let selection = resolve_route_selection(&args, &dir).expect("manifest cpu resolves");
    assert_eq!(selection, DeviceSelection::Cpu);

    // The CLI flag still wins over a manifest `cpu`.
    let cuda_args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cuda));
    assert_eq!(
        resolve_route_selection(&cuda_args, &dir).expect("CLI flag wins"),
        DeviceSelection::Cuda
    );
}

#[test]
fn route_selection_retired_backend_key_is_refused_naming_device() {
    let dir = temp_dir("device-retired-backend-key");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    std::fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"retired-key\"\nversion = \"0.1.0\"\nedition = \"1\"\n\n[paths]\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[device]\nbackend = \"auto\"\n",
    )
    .expect("write manifest");
    let args = run_args(dir.to_path_buf(), None);
    let err = resolve_route_selection(&args, &dir).expect_err("retired key must fail closed");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert!(err.args.contains(&DiagnosticArg::new(
        "issue",
        "package_device_backend_renamed"
    )));
    assert!(
        err.args
            .contains(&DiagnosticArg::new("replacement_key", "device")),
        "names the new key: {:?}",
        err.args
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn run_rejects_the_retired_backend_flag() {
    let dir = temp_dir("device-retired-backend-flag");
    std::fs::write(dir.join("main.fab"), "main { print 1 }\n").expect("write entry");
    let output = run_faber_binary(&dir, &["--backend", "metal"]);
    assert_eq!(output.status.code(), Some(64), "clap usage error");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("unexpected argument '--backend'"),
        "unknown-argument error: {stderr}"
    );
}

// ── RSM-4: fail-closed stats + device-route refusal (CLI hook) ───────────

#[test]
fn route_selection_allows_stats_with_explicit_device() {
    // gpu-reset C2-U6c (D4): a dispatching run reports host rows and device
    // receipt data, so the stats request no longer refuses at route resolution.
    let dir = temp_dir("stats-device-allowed");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("metal"));

    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Metal));
    args.stats = true;
    assert_eq!(
        resolve_route_selection(&args, &dir).expect("stats + metal resolves"),
        DeviceSelection::Metal
    );

    let mut file_args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cuda));
    file_args.stats_file = Some(dir.join("allowed.json"));
    assert_eq!(
        resolve_route_selection(&file_args, &dir).expect("stats-file + cuda resolves"),
        DeviceSelection::Cuda
    );
}

#[test]
fn route_selection_allows_stats_with_absent_cpu_or_interpreter_device() {
    let dir = temp_dir("stats-cpu-allowed");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);

    let mut manifest_args = run_args(dir.to_path_buf(), None);
    manifest_args.stats = true;
    assert_eq!(
        resolve_route_selection(&manifest_args, &dir).expect("absent device resolves to cpu"),
        DeviceSelection::Cpu
    );

    // `cpu` runs the interpreter the meter measures, so stats are allowed.
    let mut cpu_args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cpu));
    cpu_args.stats = true;
    assert_eq!(
        resolve_route_selection(&cpu_args, &dir).expect("cpu keeps the interpreted route"),
        DeviceSelection::Cpu
    );

    // `interpreter` is the same interpreted route.
    let mut reference_args = run_args(dir.to_path_buf(), Some(DeviceChoice::Interpreter));
    reference_args.stats = true;
    assert_eq!(
        resolve_route_selection(&reference_args, &dir)
            .expect("reference keeps the interpreted route"),
        DeviceSelection::Interpreter
    );
}

// ── `--threads` worker-count route contract (prior work, CD-1) ────────

#[test]
fn run_threads_requires_the_cpu_route() {
    let dir = temp_dir("threads-requires-cpu");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Interpreter));
    args.threads = Some(2);
    let err =
        resolve_route_selection(&args, &dir).expect_err("threads with reference must fail closed");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert!(
        err.args
            .contains(&DiagnosticArg::new("issue", "E_THREADS_REQUIRES_CPU"))
    );
    assert!(
        err.args
            .contains(&DiagnosticArg::new("device", "interpreter"))
    );
}

#[test]
fn run_threads_passes_on_the_cpu_route() {
    let dir = temp_dir("threads-cpu-route");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cpu));
    args.threads = Some(2);
    assert_eq!(
        resolve_route_options(&args, &dir).expect("route options resolve"),
        (DeviceSelection::Cpu, std::num::NonZeroU32::new(2))
    );
}

// ── `--partitions` route contract (rule 18 CPU spanning) ──────────────────

#[test]
fn run_partitions_requires_the_cpu_route() {
    let dir = temp_dir("partitions-requires-cpu");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Interpreter));
    args.partitions = Some(2);
    let err = resolve_route_selection(&args, &dir)
        .expect_err("partitions with reference must fail closed");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert!(
        err.args
            .contains(&DiagnosticArg::new("issue", "E_PARTITIONS_REQUIRES_CPU"))
    );
    assert!(
        err.args
            .contains(&DiagnosticArg::new("device", "interpreter"))
    );
}

#[test]
fn run_partitions_pass_on_the_cpu_route_and_shape_the_device() {
    let dir = temp_dir("partitions-cpu-route");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cpu));
    assert_eq!(
        cpu_device_shape(&args, None),
        package::mir::CpuDeviceShape::default(),
        "no flags: the route default workers over one partition"
    );
    args.threads = Some(6);
    args.partitions = Some(3);
    assert_eq!(
        resolve_route_selection(&args, &dir).expect("partitions with cpu passes"),
        DeviceSelection::Cpu
    );
    // No manifest key here, so the resolved count is the flag's.
    let shape = cpu_device_shape(&args, std::num::NonZeroU32::new(6));
    assert_eq!(shape.workers, std::num::NonZeroU32::new(6));
    assert_eq!(shape.partitions.get(), 3);
}

#[test]
fn run_partitions_pass_on_the_cuda_and_default_cpu_routes() {
    let dir = temp_dir("partitions-cuda-route");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Cuda));
    args.partitions = Some(2);
    assert_eq!(
        resolve_route_selection(&args, &dir).expect("partitions with cuda passes"),
        DeviceSelection::Cuda
    );
    assert_eq!(cpu_device_shape(&args, None).partitions.get(), 2);
    // Omitted `--device` defaults explicitly to `cpu`, which supports spanning.
    let mut default_cpu = run_args(dir.to_path_buf(), None);
    default_cpu.partitions = Some(2);
    assert_eq!(
        resolve_route_selection(&default_cpu, &dir).expect("omitted device defaults to cpu"),
        DeviceSelection::Cpu
    );
}

#[test]
fn route_selection_reads_amd_from_the_manifest_and_the_cli() {
    let dir = temp_dir("device-amd-selection");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, Some("amd"));
    let args = run_args(dir.to_path_buf(), None);
    assert_eq!(
        resolve_route_selection(&args, &dir).expect("manifest amd"),
        DeviceSelection::Amd
    );
    write_manifest(&dir, Some("cuda"));
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Amd));
    assert_eq!(
        resolve_route_selection(&args, &dir).expect("the CLI flag wins"),
        DeviceSelection::Amd
    );
}

#[test]
fn run_partitions_on_amd_accept_one_and_refuse_more_by_name() {
    let dir = temp_dir("partitions-amd-route");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let mut args = run_args(dir.to_path_buf(), Some(DeviceChoice::Amd));
    args.partitions = Some(1);
    assert_eq!(
        resolve_route_selection(&args, &dir).expect("one partition is the whole device"),
        DeviceSelection::Amd
    );
    args.partitions = Some(2);
    let err = resolve_route_selection(&args, &dir).expect_err("amd spanning is not built");
    assert_eq!(
        err.diagnostic_id,
        Some(DiagnosticId::AmdPartitionsUnsupported)
    );
    assert!(err.args.contains(&DiagnosticArg::new("device", "amd")));
    assert!(err.args.contains(&DiagnosticArg::new("partitions", "2")));
}

#[test]
fn run_emitted_host_target_accepts_threads_and_ignored_partitions() {
    let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
        "faber",
        "run",
        "--target",
        "go",
        "x.fab",
        "--threads",
        "4",
        "--partitions",
        "3",
    ])
    .expect("emitted host targets accept --threads and --partitions");
    let Some(crate::cli::Command::Run(args)) = parsed.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.threads, Some(4));
    assert_eq!(args.partitions, Some(3));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn emitted_target_reference_device_refuses_threads_by_issue_name() {
    let dir = temp_dir("emitted-reference-threads");
    let source = dir.join("main.fab");
    std::fs::write(&source, "main { print 1 }\n").expect("write entry");
    let output = run_faber_binary(
        &dir,
        &[
            "--target",
            "ts",
            "--device",
            "interpreter",
            "--threads",
            "2",
        ],
    );
    assert!(!output.status.success(), "reference plus threads must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("E_THREADS_REQUIRES_CPU"), "{stderr}");
}

#[test]
fn build_accepts_threads_for_emitted_targets() {
    let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
        "faber",
        "build",
        "-t",
        "python",
        "--threads",
        "4",
        "x.fab",
    ])
    .expect("build accepts emitted-host --threads");
    let Some(crate::cli::Command::Build(args)) = parsed.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(args.threads, Some(4));
}

#[test]
fn run_threads_clap_accepts_positive_and_rejects_zero() {
    let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
        "faber",
        "run",
        "x.fab",
        "--threads",
        "3",
    ])
    .expect("parse --threads 3");
    let Some(crate::cli::Command::Run(args)) = parsed.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.threads, Some(3));

    let error = <crate::cli::Cli as clap::Parser>::try_parse_from([
        "faber",
        "run",
        "x.fab",
        "--threads",
        "0",
    ])
    .expect_err("--threads 0 is out of range");
    assert_eq!(error.kind(), clap::error::ErrorKind::ValueValidation);
}

#[test]
fn run_stream_chunk_bytes_clap_accepts_the_flag_and_defaults_to_absent() {
    let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from([
        "faber",
        "run",
        "x.fab",
        "--stream-chunk-bytes",
        "4096",
    ])
    .expect("parse --stream-chunk-bytes 4096");
    let Some(crate::cli::Command::Run(args)) = parsed.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.stream_chunk_bytes, Some(4096));

    let parsed = <crate::cli::Cli as clap::Parser>::try_parse_from(["faber", "run", "x.fab"])
        .expect("parse without stream chunk flag");
    let Some(crate::cli::Command::Run(args)) = parsed.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.stream_chunk_bytes, None);
}

#[test]
#[ignore = "toolchain test: runs the faber binary; the pipeline verifies the clif-jit cpu command"]
fn clif_jit_stats_file_writes_all_cold_start_phases_for_a_bare_fab() {
    let dir = temp_dir("clif-jit-cold-start");
    let stats = dir.join("stats.json");
    let stats_arg = stats.to_str().expect("UTF-8 stats path");
    let entry = dir.join("collatz.fab");
    std::fs::write(
        &entry,
        "+++\nlocale = \"en\"\n+++\nmain {\n    mut signed sum ← 0\n    for exclusive 64 let i {\n        sum ← sum + i\n    }\n    print sum\n}\n",
    )
    .expect("write bare fab fixture");
    let output = Command::new(crate::commands::format_test::faber_binary())
        .arg("run")
        .arg("--target")
        .arg("clif-jit")
        .arg(&entry)
        .arg("--stats-file")
        .arg(stats_arg)
        .output()
        .expect("run faber binary");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let artifact: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&stats).expect("stats file")).expect("stats JSON");
    assert_eq!(artifact["kind"], "faber-run-stats");
    for field in [
        "package_analysis_ns",
        "mir_lowering_ns",
        "host_compile_ns",
        "execution_ns",
    ] {
        assert!(
            artifact["cold_start"][field].as_u64().is_some(),
            "missing {field}"
        );
    }
}

#[test]
#[ignore = "toolchain test: runs the faber binary; unsupported stats routes must refuse before execution"]
fn clif_jit_stats_file_refuses_no_package_inputs_without_artifact() {
    let dir = temp_dir("clif-jit-stats-no-package");
    let entry = dir.join("main.fab");
    let stats = dir.join("stats.json");
    std::fs::write(&entry, "main { print \"must-not-run\" }\n").expect("write source");
    let diagnostic = faber_cli::engine_route::host_interpreter_diagnostic(
        &faber_cli::engine_route::HostFallback::Stats,
    );
    for compact in [false, true] {
        let mut command = Command::new(crate::commands::format_test::faber_binary());
        command
            .arg("run")
            .arg("--target")
            .arg("clif-jit")
            .arg("--no-package");
        if compact {
            command.arg("--no-diagnostics");
        }
        let output = command
            .arg(&entry)
            .arg("--stats-file")
            .arg(&stats)
            .output()
            .expect("run faber binary");
        assert!(!output.status.success());
        let expected = if compact {
            // Normal mode with no pack renders the refusal through the engine route.
            faber_cli::engine_route::render(&diagnostic)
        } else {
            faber_cli::postprocess::render_expanded_host_refusal(&diagnostic, None)
        };
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(&expected), "{stderr}");
        assert!(!String::from_utf8_lossy(&output.stdout).contains("must-not-run"));
        assert!(!stats.exists(), "refusal must not leave a phase artifact");
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn run_reports_engine_for_explicit_clif_and_reference_routes() {
    let dir = temp_dir("engine-lines");
    let entry = dir.join("main.fab");
    std::fs::write(&entry, r#"main { print "route" }"#).expect("write source");

    let clif = run_faber_binary(&entry, &["--target", "clif-jit"]);
    assert!(
        clif.status.success(),
        "{}",
        String::from_utf8_lossy(&clif.stderr)
    );
    assert!(
        String::from_utf8_lossy(&clif.stderr)
            .lines()
            .any(|line| line == "engine: clif-jit"),
        "explicit JIT route line is unconditional: {}",
        String::from_utf8_lossy(&clif.stderr)
    );

    let default_jit = run_faber_binary(&entry, &[]);
    assert!(
        default_jit.status.success(),
        "{}",
        String::from_utf8_lossy(&default_jit.stderr)
    );
    assert!(
        String::from_utf8_lossy(&default_jit.stderr)
            .lines()
            .any(|line| line == "engine: clif-jit"),
        "default JIT handoff is named: {}",
        String::from_utf8_lossy(&default_jit.stderr)
    );
}

/// Drive the cargo-built `faber` binary (never PATH) for the process-level
/// refusal proofs: nonzero exit, naming diagnostic, and no stats artifact.
fn run_faber_binary(package: &Path, flags: &[&str]) -> std::process::Output {
    Command::new(crate::commands::format_test::faber_binary())
        .arg("run")
        .args(flags)
        .arg(package)
        .output()
        .expect("run faber binary")
}

fn assert_no_stats_artifact(output: &std::process::Output, stats_file: &Path) {
    assert!(
        !output
            .stdout
            .windows(crate::commands::run_stats::STATS_MARKER.len())
            .any(|window| window == crate::commands::run_stats::STATS_MARKER.as_bytes()),
        "refusal must emit no stdout stats"
    );
    assert!(
        !stats_file.exists(),
        "refusal must emit no stats file: {}",
        stats_file.display()
    );
}

/// D4 (gpu-reset C2): stats with an explicit device are no longer refused for
/// being stats. The binary either dispatches (hosts with an admitted device;
/// host rows plus the `device: dispatched (measured)` marker) or fails
/// closed for the device (no admitted device, or a build without
/// `device-runtime`); it never emits the retired stats refusal.
fn assert_stats_device_run_follows_d4(output: &std::process::Output, stats_file: &Path) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("run_stats_device_route_unsupported")
            && !stderr.contains("require the interpreted CPU route"),
        "the retired stats/device refusal must not appear: {stderr}"
    );
    if output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            stdout.contains("device: dispatched (measured)") || stats_file.exists(),
            "a dispatching stats run must report the D4 marker: {stdout}"
        );
    } else {
        assert_no_stats_artifact(output, stats_file);
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn route_stats_cli_device_run_follows_d4_without_the_retired_refusal() {
    let dir = temp_dir("stats-cli-device-metal-cli-d4");
    std::fs::write(dir.join("main.fab"), "main { print 1 }\n").expect("write entry");

    let stats_file = dir.join("stats.json");
    let file_arg = stats_file.to_str().expect("UTF-8 stats path");
    let output = run_faber_binary(
        &dir,
        &["--stats", "--stats-file", file_arg, "--device", "metal"],
    );
    assert_stats_device_run_follows_d4(&output, &stats_file);
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn route_stats_manifest_device_run_follows_d4_without_the_retired_refusal() {
    let dir = temp_dir("stats-manifest-metal-d4");
    std::fs::create_dir_all(dir.join("src")).expect("create src");
    std::fs::write(dir.join("src/main.fab"), "main { print 1 }\n").expect("write entry");
    std::fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "stats-manifest-metal"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"

[device]
device = "metal"
"#,
    )
    .expect("write manifest");

    let stats_file = dir.join("stats.json");
    let file_arg = stats_file.to_str().expect("UTF-8 stats path");
    let output = run_faber_binary(&dir, &["--stats", "--stats-file", file_arg]);
    assert_stats_device_run_follows_d4(&output, &stats_file);
}

// ── the kernel safe switch (operator ruling 2026-10-28) ──────────────────

fn safe_package(label: &str, device_table: &str) -> TestTempDir {
    let dir = temp_dir(label);
    std::fs::create_dir_all(dir.join("src")).expect("create src");
    std::fs::write(dir.join("src/main.fab"), "main { print 1 }\n").expect("write entry");
    std::fs::write(
        dir.join("faber.toml"),
        format!(
            "[package]\nname = \"safe-switch\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n\
             [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n{device_table}"
        ),
    )
    .expect("write manifest");
    dir
}

#[test]
fn the_safe_flag_lowers_kernels_to_the_default_tier() {
    let dir = safe_package("safe-flag", "");
    let unsafe_config = script_package_config(
        &dir,
        None,
        None,
        radix::module::driver::DeviceMode::Explicit,
        KernelSwitches {
            safe: false,
            deterministic: false,
            providers: None,
            stream_chunk_bytes: None,
            no_package: false,
        },
    )
    .expect("config")
    .0;
    assert!(!unsafe_config.deny_kernel_tiers);
    let safe_config = script_package_config(
        &dir,
        None,
        None,
        radix::module::driver::DeviceMode::Explicit,
        KernelSwitches {
            safe: true,
            deterministic: false,
            providers: None,
            stream_chunk_bytes: None,
            no_package: false,
        },
    )
    .expect("config")
    .0;
    assert!(safe_config.deny_kernel_tiers);
}

#[test]
fn the_manifest_device_safe_key_lowers_kernels_to_the_default_tier() {
    let on = safe_package("safe-manifest-on", "[device]\nsafe = true\n");
    let config = script_package_config(
        &on,
        None,
        None,
        radix::module::driver::DeviceMode::Explicit,
        KernelSwitches {
            safe: false,
            deterministic: false,
            providers: None,
            stream_chunk_bytes: None,
            no_package: false,
        },
    )
    .expect("config")
    .0;
    assert!(config.deny_kernel_tiers);

    let off = safe_package("safe-manifest-off", "[device]\nsafe = false\n");
    let config = script_package_config(
        &off,
        None,
        None,
        radix::module::driver::DeviceMode::Explicit,
        KernelSwitches {
            safe: false,
            deterministic: false,
            providers: None,
            stream_chunk_bytes: None,
            no_package: false,
        },
    )
    .expect("config")
    .0;
    assert!(!config.deny_kernel_tiers);
}

#[test]
fn the_safe_flag_can_only_lower_a_tier_never_raise_one() {
    // `safe = false` in the manifest does not undo `--safe`.
    let off = safe_package("safe-flag-over-manifest", "[device]\nsafe = false\n");
    let config = script_package_config(
        &off,
        None,
        None,
        radix::module::driver::DeviceMode::Explicit,
        KernelSwitches {
            safe: true,
            deterministic: false,
            providers: None,
            stream_chunk_bytes: None,
            no_package: false,
        },
    )
    .expect("config")
    .0;
    assert!(config.deny_kernel_tiers);
}

#[test]
fn the_deterministic_flag_and_manifest_key_make_kernels_deterministic() {
    let off = safe_package("deterministic-off", "");
    let switches = |deterministic| KernelSwitches {
        safe: false,
        deterministic,
        providers: None,
        stream_chunk_bytes: None,
        no_package: false,
    };
    let config = |dir: &std::path::Path, deterministic| {
        script_package_config(
            dir,
            None,
            None,
            radix::module::driver::DeviceMode::Explicit,
            switches(deterministic),
        )
        .expect("config")
        .0
    };
    assert!(!config(&off, false).deterministic_kernels);
    assert!(config(&off, true).deterministic_kernels);
    let on = safe_package("deterministic-manifest", "[device]\ndeterministic = true\n");
    assert!(config(&on, false).deterministic_kernels);
}

// ── single-file @ cli operand binding ────────────────────

/// The shared `@ cli` fixture both process-level tests run: a single file that
/// must route through the same CLI analysis package mode uses.
fn write_single_file_cli_tool(dir: &Path) -> PathBuf {
    let entry = dir.join("tool.fab");
    std::fs::write(
        &entry,
        "+++\nlocale = \"en\"\n+++\n\n@ cli \"greeter\"\n@ operand string who\nmain args args {\n  print args.who\n}\n",
    )
    .expect("write single-file @ cli tool");
    entry
}

/// The single-file run must bind `@ cli` operands through the shared package
/// CLI planning: `-- Anna` after the entry path reaches `args.who`.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_cli_run_binds_operands_after_double_dash() {
    let dir = temp_dir("single-file-cli");
    let entry = write_single_file_cli_tool(&dir);
    let entry = entry.to_str().expect("UTF-8 entry path");

    let output = Command::new(crate::commands::format_test::faber_binary())
        .args(["run", entry, "--", "Anna"])
        .output()
        .expect("run faber binary");

    assert!(
        output.status.success(),
        "single-file @ cli run must bind the operand: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "Anna\n");
}

/// A single-file `@ cli` run with no operand value must refuse, not silently
/// run with an unbound operand. The identity is asserted by code and issue
/// (reader-locale D7 renders the compact identity; message prose is in the
/// pack and `--no-diagnostics` preserves that compact form), naming the CLI
/// surface that shared package planning rejected.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_cli_run_missing_operand_refuses_by_name() {
    let dir = temp_dir("single-file-cli");
    let entry = write_single_file_cli_tool(&dir);
    let entry = entry.to_str().expect("UTF-8 entry path");

    let output = Command::new(crate::commands::format_test::faber_binary())
        .args(["run", entry])
        .output()
        .expect("run faber binary");

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "a missing CLI operand must refuse, got stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI stderr renderer contract.
    assert!(
        stderr.contains(&format!(
            "error[{}]",
            DiagnosticId::PackageMirCliSurfaceUnsupported.code()
        )),
        "missing operand must refuse with the CLI-surface diagnostic: {stderr}"
    );
}

// ── single-file run exit codes end to end ────────────────

/// A plain single-file run (`main exit N`, no `@ cli`) must apply the entry
/// exit code as the process status, with the body running first.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_exit_code_literal() {
    let dir = temp_dir("single-file-exit-literal");
    let entry = dir.join("gate.fab");
    std::fs::write(
        &entry,
        "+++\nlocale = \"en\"\n+++\n\nmain exit 3 { print \"hi\" }\n",
    )
    .expect("write single-file literal exit");
    let entry = entry.to_str().expect("UTF-8 entry path");

    let output = Command::new(crate::commands::format_test::faber_binary())
        .args(["run", entry])
        .output()
        .expect("run faber binary");

    assert_eq!(output.status.code(), Some(3));
    assert_eq!(String::from_utf8_lossy(&output.stdout), "hi\n");
}

/// A single-file `@ cli` run whose entry exit is an expression (`main args a
/// exit code() + 1`) must evaluate the expression and apply it as the process
/// status, not drop it or fall back to the planned constant.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn single_file_exit_code_cli_expression() {
    let dir = temp_dir("single-file-exit-expr");
    let entry = dir.join("expr.fab");
    std::fs::write(
        &entry,
        "+++\nlocale = \"en\"\n+++\n\nfn code() \u{2192} int { return 5 }\n\n@ cli { name = \"x\" }\n\nmain args a exit code() + 1 {\n  print \"cli\"\n}\n",
    )
    .expect("write single-file CLI exit expression");
    let entry = entry.to_str().expect("UTF-8 entry path");

    let output = Command::new(crate::commands::format_test::faber_binary())
        .args(["run", entry])
        .output()
        .expect("run faber binary");

    assert_eq!(output.status.code(), Some(6));
    assert_eq!(String::from_utf8_lossy(&output.stdout), "cli\n");
}

#[test]
fn fmir_image_input_error_refuses_both_image_forms_without_runner_hint() {
    let dir = temp_dir("fmir-image-input");
    let binary = dir.join("image.fmir");
    let text = dir.join("image.fmir.txt");
    let source = dir.join("main.fab");
    for path in [&binary, &text, &source] {
        std::fs::write(path, b"x").expect("write file");
    }
    for image in [&binary, &text] {
        let message = fmir_image_input_error(image).expect("image refused");
        assert!(message.contains("not a runnable input for `faber run`"));
        assert!(message.contains("faber run <package>"));
        assert!(!message.contains("__fmir-run"));
    }
    assert!(fmir_image_input_error(&source).is_none());
    assert!(fmir_image_input_error(&dir.join("missing.fmir")).is_none());
}

#[cfg(feature = "device")]
#[test]
fn device_mode_source_run_config_retains_selected_policy() {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/kernel-eligibility-spike");
    for input in [
        &package,
        &package.join("faber.toml"),
        &package.join("src/main.fab"),
    ] {
        for mode in [
            radix::module::driver::DeviceMode::Explicit,
            radix::module::driver::DeviceMode::Eligible,
        ] {
            let config = script_package_config(
                input,
                None,
                None,
                mode,
                KernelSwitches {
                    safe: false,
                    deterministic: false,
                    providers: None,
                    stream_chunk_bytes: None,
                    no_package: false,
                },
            )
            .expect("source config")
            .0;
            assert_eq!(config.device_mode, mode);
        }
    }
}

// ── default-engine routing: which options would reach the interpreter, and why (refused) ─────

#[cfg(feature = "mir-clif")]
mod default_engine_fallback_tests {
    use super::*;
    use faber_cli::engine_route::HostFallback;

    /// The reason the no-target route would land `path` on the interpreter, which `cmd_run`
    /// refuses with `ENGINE001`; `None` for the oracle or a failure the interpreter route reports
    /// itself before any program code runs.
    fn interpreter_reason(args: &RunArgs, path: &Path) -> Option<HostFallback> {
        default_engine_route(
            args,
            path,
            radix::services::DiagnosticMode::Normal,
            &radix::module::driver::DiagnosticPolicy::default(),
        )
    }

    fn plain_file(label: &str, text: &str) -> (TestTempDir, PathBuf) {
        let dir = temp_dir(label);
        let path = dir.join("main.fab");
        std::fs::write(&path, text).expect("write source");
        (dir, path)
    }

    #[test]
    fn the_reference_device_is_the_oracle_and_names_no_fallback() {
        let (_dir, path) = plain_file("oracle", "main { print 1 }\n");
        let mut args = run_args(path.clone(), Some(DeviceChoice::Interpreter));
        assert_eq!(interpreter_reason(&args, &path), None);
        // The oracle stays quiet even when other interpreter-only options ride along.
        args.stats = true;
        args.shuffle_seed = Some(3);
        assert_eq!(interpreter_reason(&args, &path), None);
    }

    #[test]
    fn interpreter_only_options_name_their_reason() {
        let (_dir, path) = plain_file("options", "main { print 1 }\n");
        let mut args = run_args(path.clone(), None);
        args.stats = true;
        assert_eq!(interpreter_reason(&args, &path), Some(HostFallback::Stats));
        args.stats = false;
        args.stats_file = Some(PathBuf::from("stats.json"));
        assert_eq!(interpreter_reason(&args, &path), Some(HostFallback::Stats));
        args.stats_file = None;
        args.shuffle_seed = Some(7);
        assert_eq!(
            interpreter_reason(&args, &path),
            Some(HostFallback::ShuffleSeed)
        );
    }

    #[test]
    #[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
    fn a_jit_compile_decline_is_refused_unless_reference_is_explicit() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference/type/sermo/sermo-channel.fab")
            .canonicalize()
            .expect("known Cranelift-declined corpus source");
        let refused = run_faber_binary(&path, &[]);
        assert_eq!(refused.status.code(), Some(69), "{refused:?}");
        assert!(refused.stdout.is_empty(), "the program never ran");
        let stderr = String::from_utf8_lossy(&refused.stderr);
        let engine_refused = format!("error[{}]", DiagnosticId::EngineRefused.code());
        assert!(
            stderr.lines().any(|line| line.starts_with(&engine_refused)),
            "{stderr}"
        );

        let reason = HostFallback::JitDeclined("test decline detail".to_owned());
        let diagnostic = faber_cli::engine_route::host_interpreter_diagnostic(&reason);
        assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::EngineRefused));
        assert!(diagnostic.args.contains(&DiagnosticArg::new(
            "detail",
            "clif-jit declined: test decline detail"
        )));
        // Reference guidance is the renderer's contract; code, issue and detail identify
        // this refusal independently of the diagnostic wording.
    }

    #[test]
    fn a_zip_archive_names_the_package_route() {
        let dir = temp_dir("archive");
        let archive = dir.join("pack.zip");
        std::fs::write(&archive, b"not read by the routing probe").expect("write archive");
        let args = run_args(archive.clone(), None);
        assert_eq!(
            interpreter_reason(&args, &archive),
            Some(HostFallback::Archive)
        );
    }

    #[test]
    fn a_sibling_import_the_package_preparation_cannot_resolve_is_left_to_the_interpreter() {
        // The JIT prepares a lone file with sibling imports through the package route;
        // when that preparation fails, it returns a direct refusal rather than announcing a
        // host-interpreter fallback (`ENGINE001`).
        let (_imports_dir, imports) = plain_file(
            "sibling-import",
            "import from \"./jobs\" jobs\n\nmain { print jobs.answer() }\n",
        );
        let decline = package::run_default_engine_or_decline(
            &imports,
            None,
            None,
            package::KernelPolicy {
                device_mode: radix::module::driver::DeviceMode::Explicit,
                safe: false,
                deterministic: false,
                providers: None,
            },
            package::HostRunRouting {
                package: false,
                no_package: false,
            },
            &[],
            false,
            package::EngineBanner::Quiet,
            None,
        );
        match decline {
            package::DefaultDecline::Refused(diagnostics) => {
                assert!(
                    !diagnostics.is_empty(),
                    "missing sibling import must surface its preparation diagnostic"
                );
            }
            package::DefaultDecline::Announce(reason) => {
                panic!("missing sibling import must not trigger host fallback: {reason:?}");
            }
        }
    }

    #[test]
    fn package_runner_traps_use_the_shared_one_line_text() {
        let diagnostics = [
            Diagnostic::error("integer overflow")
                .with_id(DiagnosticId::PackageBuildFailed)
                .with_arg("exit_status", "70"),
            Diagnostic::error("list range 0‥9 outside 0‥3")
                .with_id(DiagnosticId::PackageBuildFailed)
                .with_arg("exit_status", "70"),
        ];
        assert_eq!(
            runner_trap_lines(&diagnostics),
            Some(vec![
                "error: integer overflow".to_owned(),
                "error: list range 0‥9 outside 0‥3".to_owned(),
            ])
        );
    }

    #[test]
    fn aborts_and_non_trap_package_diagnostics_keep_their_renderer() {
        let abort = Diagnostic::error("abort: assertion failed")
            .with_id(DiagnosticId::PackageBuildFailed)
            .with_arg("exit_status", "70");
        assert_eq!(runner_trap_lines(&[abort]), None);

        let ordinary =
            Diagnostic::error("invalid manifest").with_id(DiagnosticId::PackageBuildFailed);
        assert_eq!(runner_trap_lines(&[ordinary]), None);
    }

    #[test]
    fn a_route_error_and_a_test_only_file_are_left_to_the_interpreter_to_report() {
        let (_path_dir, path) = plain_file("route-error", "main { print 1 }\n");
        let mut args = run_args(path.clone(), Some(DeviceChoice::Metal));
        args.threads = Some(2);
        assert_eq!(
            interpreter_reason(&args, &path),
            None,
            "`--threads` outside the cpu device is a usage error the interpreter route reports"
        );
        let (_test_only_dir, test_only) = plain_file(
            "test-only",
            "+++ faber test\nfn answer() \u{2192} int { return 42 }\n",
        );
        assert!(
            package::manifestless_file_is_test_only(&test_only),
            "test-only single files must be identified so `faber run` refuses them"
        );
    }
}

#[test]
fn amd_is_a_device_choice_on_the_command_line() {
    use clap::Parser;
    let cli = crate::cli::Cli::try_parse_from(["faber", "run", "--device", "amd", "."])
        .expect("faber run accepts --device amd");
    let Some(crate::cli::Command::Run(args)) = cli.command else {
        panic!("not a run command");
    };
    assert_eq!(args.device, Some(DeviceChoice::Amd));
    assert_eq!(DeviceChoice::Amd.spelling(), "amd");
    assert_eq!(DeviceChoice::Amd.run_target_spelling(), None);
    assert_eq!(
        DeviceChoice::from_spelling(DeviceChoice::Amd.spelling()),
        Some(DeviceChoice::Amd)
    );
    // `faber check --device amd` reaches the advice path too.
    crate::cli::Cli::try_parse_from(["faber", "check", "--device", "amd", "."])
        .expect("faber check accepts --device amd");
}

#[test]
fn native_providers_flag_overrides_manifest_and_no_package_ignores_it() {
    let dir = safe_package("providers-none", "[device]\nproviders = \"none\"\n");
    let switches = |providers, no_package| KernelSwitches {
        safe: false,
        deterministic: false,
        providers,
        stream_chunk_bytes: None,
        no_package,
    };
    let config = |providers, no_package| {
        script_package_config(
            &dir,
            None,
            None,
            radix::module::driver::DeviceMode::Explicit,
            switches(providers, no_package),
        )
        .expect("config")
        .0
    };
    assert!(config(None, false).providers_none);
    assert!(!config(Some(package::ProvidersChoice::Auto), false).providers_none);
    assert!(!config(None, true).providers_none);
    assert!(config(Some(package::ProvidersChoice::None), true).providers_none);
}

#[path = "run_embedded_library_test.rs"]
mod embedded_library_test;

#[test]
fn cli_fixture_argument_status_and_streams() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/reference/annotation/cli/cli.fab");
    for (args, status, stdout, stderr) in [
        (vec!["greet", "Ana"], 0, "7\nSalve, Ana!\n", ""),
        (
            vec!["greet"],
            64,
            "",
            "error: missing operand 'nomen'\nUsage: exemplum greet [OPTIONS] <nomen>\n",
        ),
        (
            vec!["greet", "Ana", "--verbose"],
            0,
            "7\nverbose\nSalve, Ana!\n",
            "",
        ),
        (vec!["--version"], 0, "0.1.0\n", ""),
        (
            vec!["greet", "Ana", "--bogus"],
            64,
            "",
            "error: unknown option '--bogus'\nUsage: exemplum greet [OPTIONS] <nomen>\n",
        ),
    ] {
        let output = Command::new(crate::commands::format_test::faber_binary())
            .arg("run")
            .arg(&fixture)
            .arg("--")
            .args(&args)
            .output()
            .expect("run CLI fixture");
        assert_eq!(output.status.code(), Some(status), "{args:?}");
        assert_eq!(String::from_utf8_lossy(&output.stdout), stdout, "{args:?}");
        let raw_stderr = String::from_utf8_lossy(&output.stderr);
        let program_stderr = if status == 0 {
            raw_stderr
                .strip_prefix("engine: clif-jit\n")
                .unwrap_or(raw_stderr.as_ref())
        } else {
            raw_stderr.as_ref()
        };
        assert_eq!(program_stderr, stderr, "{args:?}");
    }
}
