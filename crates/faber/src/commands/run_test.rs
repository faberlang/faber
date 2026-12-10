use super::*;
use crate::cli::RunArgs;
use faber_cli::package::DeviceChoice;
use radix::module::diagnostics::{DiagnosticArg, DiagnosticId};
use radix::module::mir::RunSourceError;
use radix::program::mir::DeviceSelection;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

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
fn interpret_package_input_detects_directory_manifest_and_manifest_entry() {
    let dir = temp_dir("package-input");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create src");
    std::fs::write(
        dir.join("faber.toml"),
        r#"
[package]
name = "run-policy"

[paths]
source = "src"
entry = "main.fab"
"#,
    )
    .expect("write manifest");
    let entry = src.join("main.fab");
    std::fs::write(&entry, "incipit { nota 1 }").expect("write entry");

    assert!(is_package_interpret_input(&dir));
    assert!(is_package_interpret_input(&dir.join("faber.toml")));
    assert!(is_package_interpret_input(&entry));
}

#[test]
fn interpret_package_input_detects_manifestless_import_entry() {
    let dir = temp_dir("manifestless-package-input");
    let entry = dir.join("main.fab");
    std::fs::write(
        &entry,
        r#"import from "./thing" thing

main { print thing.label() }
"#,
    )
    .expect("write entry");

    assert!(is_package_interpret_input(&entry));
}

#[test]
fn interpret_package_input_leaves_kernel_imports_as_single_source() {
    let dir = temp_dir("kernel-script-input");
    for (name, import) in [
        ("module.fab", r#"import from "faber:processus" processus"#),
        ("glob.fab", r#"import from "faber:*" faber"#),
    ] {
        let entry = dir.join(name);
        std::fs::write(&entry, format!("{import}\n\nmain {{ print 1 }}\n")).expect("write entry");

        assert!(!is_package_interpret_input(&entry));
    }
}

#[test]
fn interpret_package_input_leaves_manifestless_file_as_single_source() {
    let dir = temp_dir("single-file-input");
    let entry = dir.join("script.fab");
    std::fs::write(&entry, "incipit { nota 1 }").expect("write entry");

    assert!(!is_package_interpret_input(&entry));
}

#[test]
fn nonexistent_path_is_not_single_fab_file() {
    assert!(!is_single_fab_file(Path::new("/nonexistent/path.fab")));
}

#[test]
fn is_package_interpret_input_rejects_nonexistent_path() {
    assert!(!is_package_interpret_input(Path::new("/nonexistent/dir")));
    assert!(!is_package_interpret_input(Path::new(
        "/nonexistent/file.fab"
    )));
}

#[test]
fn is_package_interpret_input_accepts_empty_directory_for_package_route() {
    let dir = temp_dir("empty-dir");
    assert!(is_package_interpret_input(&dir));
}

#[test]
fn is_package_interpret_input_accepts_directory_without_manifest_or_entry_for_package_route() {
    let dir = temp_dir("no-manifest");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create src");
    // No faber.toml, no .fab files
    assert!(is_package_interpret_input(&dir));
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
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Auto));
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Auto);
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
fn route_selection_defaults_to_auto_without_manifest_key() {
    let dir = temp_dir("device-default-auto");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);
    let args = run_args(dir.to_path_buf(), None);
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Auto);
}

#[test]
fn route_selection_defaults_to_auto_without_manifest() {
    let dir = temp_dir("device-no-manifest");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    let args = run_args(dir.to_path_buf(), None);
    let selection = resolve_route_selection(&args, &dir).expect("resolves");
    assert_eq!(selection, DeviceSelection::Auto);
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
    let args = run_args(dir.to_path_buf(), Some(DeviceChoice::Auto));
    let selection = resolve_route_selection(&args, &dir).expect("CLI flag wins");
    assert_eq!(selection, DeviceSelection::Auto);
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
        selection.kernel_policy(),
        DeviceSelection::Cpu.kernel_policy()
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
fn route_selection_allows_stats_with_auto_or_absent_device() {
    let dir = temp_dir("stats-auto-allowed");
    std::fs::write(dir.join("main.fab"), "incipit {\n}\n").expect("write entry");
    write_manifest(&dir, None);

    let mut auto_args = run_args(dir.to_path_buf(), Some(DeviceChoice::Auto));
    auto_args.stats = true;
    assert_eq!(
        resolve_route_selection(&auto_args, &dir).expect("auto stays on the CPU route"),
        DeviceSelection::Auto
    );

    let mut manifest_args = run_args(dir.to_path_buf(), None);
    manifest_args.stats = true;
    assert_eq!(
        resolve_route_selection(&manifest_args, &dir).expect("absent device resolves"),
        DeviceSelection::Auto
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

// ── `--threads` worker-count route contract (need, CD-1) ────────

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
fn run_partitions_pass_on_the_cuda_route_and_still_refuse_auto() {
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
    // `auto` is not a spanning selection: the flag is refused, not ignored.
    let mut auto = run_args(dir.to_path_buf(), Some(DeviceChoice::Auto));
    auto.partitions = Some(2);
    let err = resolve_route_selection(&auto, &dir).expect_err("auto refuses --partitions");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
    assert!(
        err.args
            .contains(&DiagnosticArg::new("issue", "E_PARTITIONS_REQUIRES_CPU"))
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
        "ts",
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
    assert_eq!(
        resolve_emitted_host_workers(&args, &args.path),
        radix::module::driver::HostWorkerCount::Fixed(std::num::NonZeroU32::new(4).unwrap()),
    );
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

#[cfg(feature = "device-runtime")]
#[test]
fn configured_faulting_lane_kernel_records_the_stream_fallback_id() {
    let package = temp_dir("stream-fault-fallback");
    std::fs::create_dir(package.join("src")).expect("create package source directory");
    std::fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"stream-fault-fallback\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write package manifest");
    std::fs::write(
        package.join("src/main.fab"),
        r#"@ public
kernel faulting(tensor<f32, [8]> src, mut tensor<f32, [8]> dst) → void ⇥ string {
    for from src at [i] thread lane let v {
        if v ≺ 0.0 { throw "negative lane" }
        dst[[i]] ← v
    }
}

main {
    let tensor<f32, [8]> src ← tf32[8] {}
    mut tensor<f32, [8]> dst ← tf32[8] {}
    faulting(src, mut dst)
}
"#,
    )
    .expect("write fault-declaring lane kernel");
    let package_path: &Path = &package;
    let mut args = run_args(package_path.to_path_buf(), Some(DeviceChoice::Cpu));
    args.stream_chunk_bytes = Some(4);
    let (selection, workers) =
        resolve_route_options(&args, package_path).expect("CPU route options");
    let chunk = package::resolve_stream_chunk_bytes(args.stream_chunk_bytes, package_path)
        .expect("CLI streaming limit")
        .expect("streaming configured");
    let (config, _) = script_package_config(
        package_path,
        args.source.locale.as_deref(),
        args.diagnostics.diagnostics_locale.as_deref(),
        args.kernel.device_mode.to_compiler(),
        KernelSwitches {
            safe: args.kernel.safe,
            deterministic: args.kernel.deterministic,
            providers: None,
            stream_chunk_bytes: Some(chunk),
            no_package: false,
        },
    )
    .expect("command package configuration");
    let mut registry = package::mir::cpu_device_registry(workers);
    let mut host = radix_mir_values::BufferHost::default();
    let run = package::mir::run_package_on_device_session_shaped(
        &config,
        package_path,
        selection,
        &mut registry,
        &mut host,
        false,
        cpu_device_shape(&args, workers),
    )
    .unwrap_or_else(|failure| panic!("configured device run failed: {:?}", failure.diagnostics));
    assert!(
        run.device
            .stream
            .fallbacks
            .iter()
            .any(|fallback| fallback.reason == "fault_record"),
        "the configured throwing lane kernel has a stream fallback: {:?}",
        run.device.stream.fallbacks
    );
}

#[cfg(all(feature = "device-runtime", target_os = "macos"))]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn strict_jit_stats_report_metal_runtime_counters_without_per_launch_timing() {
    if radix_device_metal::system_devices().is_empty() {
        eprintln!("no Metal device enumerated; skipping strict JIT statistics proof");
        return;
    }
    const PROGRAM: &str = r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e {
        out[[i]] ← 1.0
    }
}

main {
    let tensor<f32, [4]> d ← tf32[4] {}
    mut tensor<f32, [4]> s ← tf32[4] {}
    for range 0 ‥ 3 let n {
        fill(d, mut s)
    }
    print s[[0]]
}
"#;
    let dir = tempfile::tempdir().expect("private temp directory");
    let entry = dir.path().join("main.fab");
    std::fs::write(&entry, PROGRAM).expect("write launch-heavy program");

    let strict = run_faber_binary(dir.path(), &["--device", "metal", "--stats"]);
    assert!(
        strict.status.success(),
        "{}",
        String::from_utf8_lossy(&strict.stderr)
    );
    let stderr = String::from_utf8_lossy(&strict.stderr);
    assert!(
        !stderr.contains(DiagnosticId::EngineRefused.code()),
        "strict JIT run fell back: {stderr}"
    );
    let strict_stdout = String::from_utf8_lossy(&strict.stdout);
    let marker = strict_stdout
        .find(crate::commands::run_stats::STATS_MARKER)
        .expect("--stats emits the run artifact");
    let strict_json = strict_stdout[marker + crate::commands::run_stats::STATS_MARKER.len()..]
        .trim()
        .lines()
        .next()
        .expect("stats JSON line");
    let strict_artifact: serde_json::Value =
        serde_json::from_str(strict_json).expect("JIT stats JSON");

    let file = dir.path().join("strict-stats.json");
    let file_arg = file.to_str().expect("UTF-8 stats path");
    let file_run = run_faber_binary(dir.path(), &["--device", "metal", "--stats-file", file_arg]);
    assert!(
        file_run.status.success(),
        "{}",
        String::from_utf8_lossy(&file_run.stderr)
    );
    assert!(file.exists(), "--stats-file writes the same run artifact");
    let file_artifact: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&file).expect("read stats file"))
            .expect("stats-file JSON");

    // `--shuffle-seed` is an interpreter-only option: without `--device interpreter` the run is
    // refused before any kernel launches, never measured on the interpreter.
    let interpreted = run_faber_binary(
        dir.path(),
        &["--device", "metal", "--shuffle-seed", "0", "--stats"],
    );
    assert_eq!(interpreted.status.code(), Some(69));
    assert!(
        String::from_utf8_lossy(&interpreted.stderr)
            .contains(&format!("error[{}]", DiagnosticId::EngineRefused.code())),
        "{}",
        String::from_utf8_lossy(&interpreted.stderr)
    );

    let counters = |artifact: &serde_json::Value| {
        let runtime = &artifact["device"]["runtime"];
        let cpu_launches = runtime["cpu_launch_count"]
            .as_u64()
            .expect("CPU launch count");
        let gpu_launches = runtime["gpu_launch_count"]
            .as_u64()
            .expect("GPU launch count");
        let launches = runtime["launch_count"]
            .as_u64()
            .expect("total launch count");
        assert_eq!(launches, cpu_launches + gpu_launches);
        (
            cpu_launches,
            gpu_launches,
            launches,
            runtime["command_submit_count"]
                .as_u64()
                .expect("submit count"),
            runtime["blocking_wait_count"].as_u64().expect("wait count"),
        )
    };
    let strict_counters = counters(&strict_artifact);
    assert_eq!(strict_counters.0, 0, "Metal has no CPU dispatches");
    assert_eq!(strict_counters.1, 3, "three physical kernel launches");
    assert_eq!(strict_counters.2, 3, "total launch count is CPU plus GPU");
    assert!(
        strict_counters.3 > 0,
        "at least one command buffer was submitted"
    );
    assert!(
        strict_counters.4 > 0,
        "the host read back after device work"
    );
    assert!(
        strict_artifact["device"]["runtime"]["blocking_wait_ns"]
            .as_u64()
            .is_some()
    );
    assert_eq!(strict_counters, counters(&file_artifact));
    let timed_launches = strict_artifact["device"]["timed_launches"]
        .as_u64()
        .expect("timed launch count");
    let untimed_launches = strict_artifact["device"]["untimed_launches"]
        .as_u64()
        .expect("untimed launch count");
    assert_eq!(
        timed_launches + untimed_launches,
        strict_counters.2,
        "timing coverage classifies every physical GPU launch"
    );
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
        "+++\nlocale = \"en\"\n+++\nmain {\n    mut int sum ← 0\n    for exclusive 64 let i {\n        sum ← sum + i\n    }\n    print sum\n}\n",
    )
    .expect("write bare fab fixture");
    let output = Command::new(crate::commands::format_test::faber_binary())
        .arg("run")
        .arg("--target")
        .arg("clif-jit")
        .arg("--device")
        .arg("cpu")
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
            .arg("--device")
            .arg("cpu")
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

    let runner = run_faber_binary(&entry, &["--device", "interpreter"]);
    assert!(
        runner.status.success(),
        "{}",
        String::from_utf8_lossy(&runner.stderr)
    );
    assert!(
        String::from_utf8_lossy(&runner.stderr)
            .lines()
            .any(|line| line == "engine: interpreter"),
        "reference route line is explicit: {}",
        String::from_utf8_lossy(&runner.stderr)
    );
}

#[cfg(feature = "device-runtime")]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn run_kernel_stats_include_engine_and_cpu_worker_partition_counts() {
    let dir = temp_dir("kernel-engine-stats");
    let src = dir.join("src");
    std::fs::create_dir_all(&src).expect("create source directory");
    std::fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "engine-stats"
version = "0.1.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[build]
kind = "bin"
"#,
    )
    .expect("write manifest");
    std::fs::write(
        src.join("main.fab"),
        r#"@ kernel
@ public
fn fill<size N>(tensor<f32, [N]> dom, mut tensor<f32, [N]> out) → void {
    for from dom at [i] thread lane let e { out[[i]] ← 1.0 }
}
main {
    let tensor<f32, [4]> d ← tf32[4] {}
    mut tensor<f32, [4]> s ← tf32[4] {}
    for range 0 ‥ 3 let n { fill(d, mut s) }
    print s[[0]]
}
"#,
    )
    .expect("write kernel program");
    let stats_file = dir.join("run-stats.json");
    let stats_path = stats_file.to_str().expect("UTF-8 stats path");
    let output = run_faber_binary(
        &dir,
        &[
            "--device",
            "cpu",
            "--partitions",
            "2",
            "--stats",
            "--stats-file",
            stats_path,
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.lines().any(|line| line == "engine: clif-jit"),
        "{stderr}"
    );
    assert!(
        stderr.lines().any(|line| line.starts_with("kernels: cpu,")),
        "{stderr}"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json = stdout
        .lines()
        .find(|line| line.starts_with("{\"kind\":\"faber-run-stats\","))
        .expect("--stats JSON line");
    let from_stdout: serde_json::Value = serde_json::from_str(json).expect("stdout JSON");
    let from_file: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&stats_file).expect("read --stats-file artifact"))
            .expect("stats-file JSON");
    for artifact in [&from_stdout, &from_file] {
        assert_eq!(artifact["host_engine"], "clif-jit");
        assert_eq!(artifact["kernel_engine"], "cpu");
        assert!(artifact["workers"].as_u64().unwrap_or(0) > 0);
        assert_eq!(artifact["partitions"], 2);
    }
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

// ── run dispatch: the package-MIR runner with a selection ────────────────

#[test]
fn package_mir_run_with_selection_auto_stays_on_cpu_route() {
    let dir = temp_dir("selection-auto-cpu");
    let entry = dir.join("main.fab");
    std::fs::write(&entry, "main { print \"cpu\" }\n").expect("write entry");

    let mut host = radix::module::mir::BufferHost::default();
    radix::program::mir::run_package_mir_with_selection(
        &radix::module::driver::Config::default(),
        &entry,
        DeviceSelection::Auto,
        &faber_cli::package::mir::faber_mir_seams(),
        &mut host,
    )
    .expect("auto selection must keep the CPU route");

    assert_eq!(host.stdout_lines, vec!["cpu".to_owned()]);
    assert!(!dir.join("target/faber/Cargo.toml").exists());
}

// ── single-file runner ExitCode ──────────────────────────────────────────

fn run_single_file(path: &Path) -> Result<ExitCode, RunSourceError> {
    run_single_file_under(path, DeviceSelection::Auto, Vec::new()).0
}

fn run_single_file_under(
    path: &Path,
    selection: DeviceSelection,
    arguments: Vec<String>,
) -> (Result<ExitCode, RunSourceError>, Vec<String>) {
    let source = std::fs::read_to_string(path).expect("read single-file source");
    let config = script_package_config(
        path,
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
    .expect("single-file config")
    .0;
    let config = match selection.kernel_lowering() {
        radix::module::mir::KernelLowering::Host => config.with_host_kernels(),
        radix::module::mir::KernelLowering::Device => config,
    };
    let session = radix::module::driver::Session::new(config);
    let mut host = radix::module::mir::BufferHost::with_argumenta(arguments);
    let result = crate::script::run_with_session(
        &session,
        &path.display().to_string(),
        &source,
        &mut host,
        selection,
    );
    (result, host.stdout_lines)
}

#[test]
fn single_file_kernel_runs_under_selection() {
    let dir = temp_dir("single-file-kernel-selection");
    let entry = dir.join("softmax.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ kernel
@ public
fn sm<size R, size C>(tensor<f32, [R, C]> x) → tensor<f32, [R, C]> {
    return x.softmax()
}

@ cli "softmax-runtime"
@ operand int rows
@ operand int cols
main args args {
    let int rows ← args.rows
    let int cols ← args.cols
    let size R ← rows
    let size C ← cols
    mut tensor<f32, [R, C]> x ← tf32[R, C] {}
    mut tensor<f32, [R, C]> y ← sm(x)
    print y[[0, 0]]
}
"#,
    )
    .expect("write single-file kernel");

    for selection in [DeviceSelection::Cpu] {
        let (result, stdout) =
            run_single_file_under(&entry, selection, vec!["2".to_owned(), "8".to_owned()]);
        assert!(result.is_ok());
        assert!(stdout.join("\n").contains("0.125"));
    }
}

#[test]
fn single_file_run_process_code_propagates_runner_exit() {
    let dir = temp_dir("single-file-exit");
    let entry = dir.join("gate.fab");
    std::fs::write(
        &entry,
        r#"
import from "norma:process" process

main {
    process.exit_process(7)
}
"#,
    )
    .expect("write single-file gate");

    assert!(!is_package_interpret_input(&entry));
    let result = run_single_file(&entry);
    assert_eq!(single_file_run_process_code(result), 7);
}

#[test]
fn single_file_run_process_code_success_is_zero() {
    let dir = temp_dir("single-file-success");
    let entry = dir.join("ok.fab");
    std::fs::write(&entry, "main { print 1 }\n").expect("write single-file success");

    assert!(!is_package_interpret_input(&entry));
    let result = run_single_file(&entry);
    assert_eq!(single_file_run_process_code(result), 0);
}

#[test]
fn single_file_run_process_code_frontend_error_is_data_error() {
    let diagnostic = Diagnostic::error("unknown name")
        .with_phase(radix::module::diagnostics::DiagnosticPhase::Resolve);
    let error = RunSourceError::Frontend(vec![diagnostic]);
    assert_eq!(single_file_run_process_code(Err(error)), 65);
}

#[test]
fn single_file_run_process_code_unclassed_failure_is_one() {
    let error = RunSourceError::Frontend(Vec::new());
    assert_eq!(single_file_run_process_code(Err(error)), 1);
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

// ── source admission: record-element tensor ──────────────

/// A `tensor<Block, [n]>` source fixture must pass admission, lower, and run
/// on the reference runner: the host constructs the tensor of genus values,
/// indexes one element and reads its narrow scalar field and an element of
/// its fixed-array field. No GPU is needed.
#[test]
fn record_tensor_index_and_field_read_runs_in_reference() {
    let dir = temp_dir("record-tensor-reference");
    let entry = dir.join("blocks.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ public
class Block {
    let f16 scale
    let list<int, size 2> values
}

@ public
fn read_blocks(tensor<Block, [2]> blocks, mut tensor<f32, [2]> out) → void {
    for from blocks at [i] let b {
        out[[i]] ← (b.scale ↦ f32) + (b.values[0] ↦ f32)
    }
}

main {
    let list<Block> rows ← [Block { scale = 1.5 ↦ f16, values = [3, 4] ↦ list<int, size 2> }, Block { scale = 2.5 ↦ f16, values = [5, 6] ↦ list<int, size 2> }]
    mut tensor<Block, [2]> blocks ← rows ↦ tensor<Block, [2]>
    mut tensor<f32, [2]> out ← tf32[2] {}
    read_blocks(blocks, mut out)
    print out[[0]]
    print out[[1]]
}
"#,
    )
    .expect("write record-tensor fixture");

    let (result, stdout) = run_single_file_under(&entry, DeviceSelection::Interpreter, Vec::new());
    assert!(result.is_ok(), "reference run failed: {result:?}");
    assert_eq!(stdout, vec!["4.5".to_owned(), "7.5".to_owned()]);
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

// Exercise dispatch in this freshly built test process, including process exits.
#[test]
fn device_mode_command_probe() {
    let Ok(argv) = std::env::var("FABER_DEVICE_MODE_PROBE") else {
        return;
    };
    let argv: Vec<String> = serde_json::from_str(&argv).expect("probe arguments");
    let cli = <crate::cli::Cli as clap::Parser>::try_parse_from(argv).expect("probe CLI");
    crate::commands::dispatch(cli.command.expect("probe command"));
}

#[cfg(all(feature = "device", feature = "mir-fmir"))]
#[test]
fn device_mode_source_commands_admit_verified_helpers_and_refuse_host_effects() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/kernel-eligibility-spike/src/main.fab");
    let root = temp_dir("device-mode-source");
    let source = std::fs::read_to_string(&fixture).expect("fixture");
    // Verified local helpers compose in every device mode, so every command
    // succeeds and `run` reaches main.
    let verified = root.join("verified.fab");
    std::fs::write(
        &verified,
        source.replace("main {", "main {\n    print \"entered-main\""),
    )
    .expect("verified source");
    // A host-needing helper stays host-usable but is refused at the device
    // call, so every command fails before execution.
    let refused = root.join("host-effect.fab");
    std::fs::write(
        &refused,
        source
            .replace(
                "dst[i] ← affine_helper(value)",
                "dst[i] ← host_effect(value)",
            )
            .replace("main {", "main {\n    print \"entered-main\""),
    )
    .expect("host-effect source");
    for (input, expect_success) in [(&verified, true), (&refused, false)] {
        for command in ["check", "build", "run"] {
            for mode in ["explicit", "eligible"] {
                let mut argv = vec![
                    "faber".to_owned(),
                    command.to_owned(),
                    input.display().to_string(),
                    format!("--device-mode={mode}"),
                    "--no-diagnostics".to_owned(),
                ];
                if command == "build" {
                    argv.extend([
                        "--target=fmir".to_owned(),
                        "--out-dir".to_owned(),
                        root.display().to_string(),
                    ]);
                }
                if command == "run" {
                    argv.push("--device=interpreter".to_owned());
                }
                let output = Command::new(std::env::current_exe().expect("test executable"))
                    .args([
                        "--exact",
                        "commands::run::tests::device_mode_command_probe",
                        "--nocapture",
                    ])
                    .env(
                        "FABER_DEVICE_MODE_PROBE",
                        serde_json::to_string(&argv).expect("arguments"),
                    )
                    .output()
                    .expect("probe");
                assert_eq!(
                    output.status.success(),
                    expect_success,
                    "{argv:?}: {output:?}"
                );
                if expect_success {
                    if command == "run" {
                        assert!(String::from_utf8_lossy(&output.stdout).contains("entered-main"));
                    }
                } else {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    // ALLOW_DIAGNOSTIC_RENDER_TEXT: subprocess CLI exposes refusal identity only through rendered stderr.
                    assert!(
                        stderr.contains(DiagnosticId::KernelHostCall.code())
                            || stderr.contains(DiagnosticId::KernelHostEffect.code())
                            || stderr.contains(DiagnosticId::LaneIndependenceUnproven.code()),
                        "{stderr}"
                    );
                    assert!(!String::from_utf8_lossy(&output.stdout).contains("entered-main"));
                }
            }
        }
    }
    // TestTempDir owns this scratch tree and removes it on every exit path.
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
        default_engine_route(args, path, radix::services::DiagnosticMode::Normal)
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

        let reference = run_faber_binary(&path, &["--device", "interpreter"]);
        assert_eq!(reference.status.code(), Some(0), "{reference:?}");
        assert_eq!(reference.stdout, b"salve\n1\nvale\n");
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

    #[cfg(feature = "hir-rust")]
    #[test]
    fn a_sibling_import_the_package_preparation_cannot_resolve_is_left_to_the_interpreter() {
        // The JIT prepares a lone file with sibling imports like the interpreter's package route;
        // when that preparation fails, the interpreter route reports the same failure itself.
        let (_imports_dir, imports) = plain_file(
            "sibling-import",
            "import from \"./jobs\" jobs\n\nmain { print jobs.answer() }\n",
        );
        assert_eq!(
            interpreter_reason(&run_args(imports.clone(), None), &imports),
            None
        );
    }

    #[test]
    fn package_runner_traps_print_their_shared_one_line_text() {
        let package = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/norma/trap-messages/math-shift-overflow");
        let output = run_faber_binary(&package, &["--device", "interpreter"]);
        assert_eq!(output.status.code(), Some(70));
        let trap_lines = String::from_utf8_lossy(&output.stderr)
            .lines()
            .filter(|line| !line.starts_with("engine:"))
            .map(str::to_owned)
            .collect::<Vec<_>>();
        assert_eq!(trap_lines, ["error: integer overflow"]);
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
        assert_eq!(
            interpreter_reason(&run_args(test_only.clone(), None), &test_only),
            None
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
fn record_tensor_lane_kernel_executes_on_cpu_via_le_and_helper_calls() {
    let dir = temp_dir("record-tensor-cpu-lane");
    let entry = dir.join("blocks.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ public
class Block {
    let f16 scale
    let list<i8, size 4> quants
}

@ kernel
fn decode_lane(Block b, i32 k) → f32 {
    let f16 s ← b.scale
    let i8 q ← b.quants[k]
    return (s ↦ f32) * (q ↦ f32)
}

@ public
kernel sum_blocks(tensor<Block, [2]> blocks, mut tensor<f32, [2]> out) → void {
    for from blocks at [i] thread lane let b {
        mut f32 acc ← 0.0 ↦ f32
        for exclusive 4 let k {
            acc ← acc + decode_lane(b, k ↦ i32)
        }
        out[[i]] ← acc
    }
}

@ public
kernel direct_and_view_sum(tensor<Block, [2]> blocks, mut tensor<f32, [2]> out) → void {
    for from out at [i] thread lane let ? {
        let Block b ← blocks[[i]]
        let f32 first ← (blocks[[i]].scale ↦ f32) * (blocks[[i]].quants[0] ↦ f32)
        let f32 last ← (b.scale ↦ f32) * (b.quants[3] ↦ f32)
        out[[i]] ← first + last
    }
}

main {
    let list<b8> raw ← |00 3e 02 ff 03 04 00 b8 fe 04 06 fd|
    let tensor<Block, [2]> blocks ← raw ↦ tensor<Block, [2]> via le
    mut tensor<f32, [2]> out ← tf32[2] {}
    sum_blocks(blocks, mut out)
    print out[[0]]
    print out[[1]]
    direct_and_view_sum(blocks, mut out)
    print out[[0]]
    print out[[1]]
}
"#,
    )
    .expect("write record-tensor cpu lane fixture");

    let (result, stdout) = run_single_file_under(&entry, DeviceSelection::Cpu, Vec::new());
    assert!(result.is_ok(), "CPU device run failed: {result:?}");
    assert_eq!(
        stdout,
        vec![
            "12.0".to_owned(),
            "-2.5".to_owned(),
            "9.0".to_owned(),
            "2.5".to_owned()
        ]
    );

    let corpus_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/record-tensor");
    for (case, expected) in [
        ("kernel-q8-block-via-le", vec!["12.0", "-2.5"]),
        ("kernel-q8-0-32-via-le", vec!["12.0", "-2.5"]),
        ("kernel-helper-and-narrow-locals", vec!["11.0", "-33.0"]),
    ] {
        let case_path = corpus_root.join(case).join("main.fab");
        let (result, stdout) = run_single_file_under(&case_path, DeviceSelection::Cpu, Vec::new());
        assert!(result.is_ok(), "CPU corpus {case} failed: {result:?}");
        assert_eq!(stdout, expected, "CPU corpus {case}");
    }
}

#[test]
fn record_tensor_array_index_past_capacity_faults_on_cpu() {
    let dir = temp_dir("record-tensor-cpu-oob");
    let entry = dir.join("oob.fab");
    std::fs::write(
        &entry,
        r#"+++
locale = "en"
+++

@ public
class Block {
    let f16 scale
    let list<i8, size 4> quants
}

@ public
kernel read_oob(tensor<Block, [2]> blocks, i32 k, mut tensor<f32, [2]> out) → void {
    for from blocks at [i] thread lane let b {
        out[[i]] ← (b.scale ↦ f32) * (b.quants[k] ↦ f32)
    }
}

main {
    let list<b8> raw ← |00 3e 02 ff 03 04 00 b8 fe 04 06 fd|
    let tensor<Block, [2]> blocks ← raw ↦ tensor<Block, [2]> via le
    mut tensor<f32, [2]> out ← tf32[2] {}
    read_oob(blocks, 4 ↦ i32, mut out)
    print out[[0]]
}
"#,
    )
    .expect("write record-tensor cpu oob fixture");

    let (result, _stdout) = run_single_file_under(&entry, DeviceSelection::Cpu, Vec::new());
    assert!(
        result.is_err(),
        "out-of-bounds array field read must fail on CPU device"
    );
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

#[cfg(all(feature = "device-runtime", target_os = "macos"))]
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn cpu_product_stats_name_the_selected_provider_class() {
    let dir = tempfile::tempdir().expect("private temp directory");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"@ public
kernel multiply(tf32[128, 128] a, tf32[128, 128] b, mut tf32[128, 128] out) → void {
    out ⇇ a.matmul(b)
}
main {
    let tf32[128, 128] a ← tf32[128, 128] {}
    let tf32[128, 128] b ← tf32[128, 128] {}
    mut tf32[128, 128] out ← tf32[128, 128] {}
    multiply(a, b, mut out)
    print out[[0, 0]]
}
"#,
    )
    .expect("write product program");
    for (flags, suffix) in [
        (vec!["--device", "cpu", "--stats"], ".routine_gemm"),
        (
            vec!["--device", "cpu", "--stats", "--providers", "auto"],
            ".routine_gemm",
        ),
        (
            vec!["--device", "cpu", "--stats", "--providers", "none"],
            ".cpu_row",
        ),
        (
            vec!["--device", "cpu", "--stats", "--deterministic"],
            ".cpu_row",
        ),
    ] {
        let output = run_faber_binary(&entry, &flags);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        let json = stdout
            .lines()
            .find(|line| line.starts_with("{\"kind\":\"faber-run-stats\","))
            .expect("stats JSON line");
        let stats: serde_json::Value = serde_json::from_str(json).expect("stats JSON");
        let launches = stats["device"]["kir"]["launches"]
            .as_array()
            .expect("KIR launches");
        assert!(
            launches.iter().any(|launch| launch["class"]
                .as_str()
                .is_some_and(|name| name.ends_with(suffix))),
            "expected {suffix}: {launches:?}"
        );
        if suffix == ".cpu_row" {
            assert!(
                launches.iter().all(|launch| !launch["class"]
                    .as_str()
                    .is_some_and(|name| name.ends_with(".routine_gemm"))),
                "routine must not launch with providers disabled or deterministic: {launches:?}"
            );
        }
    }
}

#[path = "run_embedded_library_test.rs"]
mod embedded_library_test;
