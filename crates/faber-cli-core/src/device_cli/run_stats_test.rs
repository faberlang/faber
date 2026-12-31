use super::{self as run_stats, RunStatsArtifact};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const STATS_FIXTURE: &str = r#"
{
  "kind": "faber-run-stats",
  "format_version": 1,
  "generated_at": "2026-08-28T23:00:00Z",
  "faber": { "version": "1.12.0", "commit": null },
  "package": { "name": "fixture", "entry": "src/main.fab" },
  "route": "scena",
  "run": { "wall_ms": 17, "exit": 0 },
  "meter": {
    "clock": "monotonic-ns",
    "durations": { "method": "reservoir", "size": 256, "exact": false },
    "self_time": "child-subtracted via call stack",
    "note": "diagnostic only — never a bench-gate input"
  },
  "functions": [
    {
      "module": "fixture::lib",
      "name": "work",
      "calls": 2,
      "total_ns": 120,
      "self_ns": 80,
      "p50_ns": 50,
      "p95_ns": 70,
      "max_ns": 70
    }
  ],
  "intrinsics": [
    { "name": "convert", "calls": 1, "total_ns": 10, "self_ns": 10, "p95_ns": 10 }
  ]
}
"#;

fn fixture_artifact() -> RunStatsArtifact {
    serde_json::from_str(STATS_FIXTURE).expect("binding fixture must deserialize")
}

fn write_package(name: &str, source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("faber-run-stats-{name}-"))
        .tempdir()
        .expect("create temp package");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("create src");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"stats-fixture\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n",
    )
    .expect("write manifest");
    fs::write(src.join("main.fab"), source).expect("write source");
    let path = dir.path().to_path_buf();
    (dir, path)
}

fn faber_binary_with_device_plugin() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("workspace root");
        let status = Command::new(env!("CARGO"))
            .current_dir(&root)
            .args(["build", "--locked", "-p", "faber", "--bin", "faber"])
            .status()
            .expect("build faber");
        assert!(status.success(), "cargo build failed");
        let target_dir = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("target"));
        target_dir
            .join("debug")
            .join(format!("faber{}", std::env::consts::EXE_SUFFIX))
    })
}

fn run_faber_with_flags(package: &Path, flags: &[&str]) -> Output {
    Command::new(faber_binary_with_device_plugin())
        .arg("run")
        .args(flags)
        .arg(package)
        .output()
        .expect("run faber")
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn kernel_free_device_selection_with_stats_is_refused_before_launch_with_no_artifact() {
    use radix::module::diagnostics::DiagnosticId;

    let refusal_code = format!("error[{}]", DiagnosticId::EngineRefused.code());

    // The manifest selects Metal, but this fixture has no kernel to dispatch. Run statistics for
    // a kernel-free program require the interpreter, so the default route must refuse rather than
    // silently fall back to it.
    let (dir, package) = write_package("device-refusal", "main { print 1 }\n");
    fs::write(
        dir.path().join("faber.toml"),
        r#"[package]
name = "stats-fixture"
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
    .expect("write device manifest");

    let output_dir = tempfile::tempdir().expect("create stats output directory");
    let stats_file = output_dir.path().join("refused.json");
    let stats_arg = stats_file.to_str().expect("UTF-8 stats path");
    let output = run_faber_with_flags(&package, &["--stats", "--stats-file", stats_arg]);
    assert!(
        !output.status.success(),
        "kernel-free device route + stats request must refuse: {:?}",
        output.status
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&refusal_code),
        "a kernel-free device selection with stats must fail closed with {refusal_code}: {stderr}"
    );
    assert!(
        !output
            .stdout
            .windows(run_stats::STATS_MARKER.len())
            .any(|window| window == run_stats::STATS_MARKER.as_bytes())
    );
    assert!(
        !stats_file.exists(),
        "refusal must emit no artifact: {}",
        stats_file.display()
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn stats_file_reports_the_preparation_failure_instead_of_the_stats_refusal() {
    // A package that fails preparation must report its own diagnostic on the stats route; the
    // stats sink never turns a preparation failure into the interpreter-only refusal.
    let (_dir, package) = write_package("stats-prepare-failure", "main { print missing }\n");
    let output_dir = tempfile::tempdir().expect("create stats output directory");
    let stats_file = output_dir.path().join("stats.json");
    let stats_arg = stats_file.to_str().expect("UTF-8 stats path");
    use radix::module::diagnostics::DiagnosticId;

    let diagnostic = format!("error[{}]", DiagnosticId::UndefinedName.code());
    let engine_refused = format!("error[{}]", DiagnosticId::EngineRefused.code());
    for flags in [
        vec!["--device", "cpu", "--stats"],
        vec!["--device", "cpu", "--stats-file", stats_arg],
    ] {
        let output = run_faber_with_flags(&package, &flags);
        assert!(!output.status.success(), "preparation must fail: {flags:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&diagnostic),
            "the preparation diagnostic must reach stderr: {stderr}"
        );
        assert!(
            !stderr.contains(&engine_refused),
            "the stats route must not mask the failure as an engine refusal: {stderr}"
        );
        assert!(
            !stats_file.exists(),
            "a preparation failure emits no stats artifact: {}",
            stats_file.display()
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn stats_file_reports_invalid_mir_for_cpu_package() {
    // A tuple element resolves to the runtime-carried tensor aggregate, whose indexed read
    // has no device-view projection contract. The failure is independent of conversion lowering.
    let source = r#"kernel pick(tensor<tuple<f32, i32>, [4]> t, i32 x) → f32 {
    return t[x][0]
}
@ public
kernel k(tensor<tuple<f32, i32>, [4]> t) → f32 {
    return pick(t, 1)
}
main { print 0 }
"#;
    let (_dir, package) = write_package("stats-invalid-mir", source);
    let output_dir = tempfile::tempdir().expect("create stats output directory");
    let stats_file = output_dir.path().join("stats.json");
    let stats_arg = stats_file.to_str().expect("UTF-8 stats path");
    use radix::module::diagnostics::DiagnosticId;

    let diagnostic = format!("error[{}]", DiagnosticId::PackageBuildFailed.code());
    let engine_refused = format!("error[{}]", DiagnosticId::EngineRefused.code());
    for flags in [
        vec!["--device", "cpu", "--stats"],
        vec!["--device", "cpu", "--stats-file", stats_arg],
    ] {
        let output = run_faber_with_flags(&package, &flags);
        assert!(
            !output.status.success(),
            "MIR validation must fail: {flags:?}"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&diagnostic),
            "the MIR validation diagnostic must reach stderr: {stderr}"
        );
        assert!(
            !stderr.contains(&engine_refused),
            "the stats route must not mask the MIR failure: {stderr}"
        );
        assert!(
            !stats_file.exists(),
            "MIR validation emits no stats artifact: {}",
            stats_file.display()
        );
    }
}

/// A CPU run refuses a kernel KIR does not lower at admission, before any launch, so it writes
/// no stats artifact. The classed `device.kir` rows are pinned by the receipt-to-artifact tests
/// (`session_dispatch_test`, and the `device_stats_artifact` tests here), which build the receipt
/// the artifact schema reads.
#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn cpu_kir_only_refusal_writes_no_stats_artifact() {
    let source = r#"@ public
kernel project<size N, size K>(tf32[N, K] w, tf32[K] x, mut tf32[N] y) → void {
    y ⇇ w ⋅ x
}

main {
    mut tf32[9, 7] w ← empty
    let tf32[7] x ← empty
    mut tf32[9] y ← empty
    project(w, x, mut y)
    print 0
}
"#;
    let (_dir, package) = write_package("stats-cpu-kir-refusal", source);
    let output_dir = tempfile::tempdir().expect("create stats output directory");
    let stats_file = output_dir.path().join("stats.json");
    let output = run_faber_with_flags(
        &package,
        &[
            "--device",
            "cpu",
            "--stats-file",
            stats_file.to_str().expect("UTF-8 stats path"),
        ],
    );
    assert!(
        !output.status.success(),
        "a kernel KIR does not lower refuses the run: {:?}",
        output.status
    );
    assert_eq!(
        output.status.code(),
        Some(69),
        "the unavailable exits as sysexits EX_UNAVAILABLE: {:?}",
        output.status
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("E_DEVICE_UNSUPPORTED"),
        "the admission refusal names its code: {stderr}"
    );
    assert!(
        stderr.contains("launches only through KIR"),
        "the refusal names the kir-only route: {stderr}"
    );
    assert!(
        !stats_file.exists(),
        "a failure before launch emits no stats artifact: {}",
        stats_file.display()
    );
}

/// CPU phase values retain measured zero separately from an absent sample.
#[test]
fn cpu_work_schema_distinguishes_measured_zero_from_no_sample() {
    let work = run_stats::DeviceCpuWorkMetadata {
        logical_calls: 0,
        stage_launches: 0,
        planned_chunks: 0,
        started_chunks: 0,
        completed_chunks: 0,
        observed_chunks: 0,
        unobserved_chunks: 0,
        evaluator_invocations: 0,
        native_evaluations: 0,
        idle_chunks: 0,
        submissions: 0,
        queue_residence_ns: None,
        pool_wall_ns: Some(0),
        runtime_binding_decode_ns: None,
        binding_decode_ns: None,
        workspace_setup_ns: None,
        evaluation_ns: None,
        write_encode_ns: None,
        validation_writeback_ns: None,
    };
    let value = serde_json::to_value(&work).expect("CPU work JSON");
    assert_eq!(value["pool_wall_ns"], 0);
    assert!(value.get("evaluation_ns").is_none());
    let decoded: run_stats::DeviceCpuWorkMetadata =
        serde_json::from_value(value).expect("CPU work schema");
    assert_eq!(decoded.pool_wall_ns, Some(0));
    assert_eq!(decoded.evaluation_ns, None);
}

#[test]
fn old_cpu_partition_receipts_decode_without_fabricating_phase_timings() {
    let mut value = serde_json::json!({
        "partitions": 1,
        "workers": 1,
        "memory_model": "shared-store",
        "launch_log_bound": 64,
        "logged_launches": 0,
        "unlogged_launches": 0,
        "entries": [],
        "launches": []
    });
    let decoded: run_stats::DeviceCpuPartitionMetadata =
        serde_json::from_value(value.take()).expect("legacy CPU partition schema");
    assert_eq!(decoded.work, None);
}

/// The CPU runtime's partition coverage schema: scheduled and completed
/// per-partition workgroup ranges, distinct, with the shared-store memory
/// model and CPU counters/timings as an optional extension.
#[test]
fn device_cpu_partition_stats_carry_scheduled_and_completed_coverage() {
    use faber_device_runtime::radix_device_core::runtime::{
        CpuEntryCoverage, CpuLaunchCoverage, CpuLaunchPartitionCoverage, CpuMemoryModel,
        CpuPartitionStats,
    };
    let stats = CpuPartitionStats {
        partitions: 2,
        workers: 4,
        worker_priorities: Vec::new(),
        memory_model: CpuMemoryModel::SharedStore,
        launch_log_bound: 64,
        logged_launches: 1,
        unlogged_launches: 0,
        entries: vec![CpuEntryCoverage {
            entry: "k17".to_owned(),
            launches: 1,
            logged_launches: 1,
            scheduled_workgroups: 100,
            completed_workgroups: 100,
            complete_launches: 1,
            faulted_launches: 0,
            evaluation_ns: Some(42),
        }],
        launches: vec![CpuLaunchCoverage {
            launch: 3,
            entry: "k17".to_owned(),
            workgroups: 100,
            partitions: vec![
                CpuLaunchPartitionCoverage {
                    partition: 0,
                    scheduled: 0..50,
                    completed: 0..50,
                },
                CpuLaunchPartitionCoverage {
                    partition: 1,
                    scheduled: 50..100,
                    completed: 50..100,
                },
            ],
            complete: true,
            faulted: false,
        }],
        work: faber_device_runtime::radix_device_core::runtime::CpuWorkStats {
            logical_calls: 2,
            stage_launches: 3,
            planned_chunks: 4,
            started_chunks: 4,
            completed_chunks: 4,
            observed_chunks: 4,
            unobserved_chunks: 0,
            evaluator_invocations: 3,
            native_evaluations: 0,
            idle_chunks: 1,
            submissions: 1,
            queue_residence_ns: Some(101),
            pool_wall_ns: Some(202),
            runtime_binding_decode_ns: Some(303),
            binding_decode_ns: Some(404),
            workspace_setup_ns: Some(505),
            evaluation_ns: Some(606),
            write_encode_ns: Some(707),
            validation_writeback_ns: Some(808),
        },
    };
    // The schema mapping itself is field access inside `from_receipt`; this
    // local twin pins the same field names the artifact prints.
    let runtime = run_stats::DeviceCpuPartitionMetadata {
        worker_priorities: Vec::new(),
        partitions: stats.partitions,
        workers: stats.workers,
        memory_model: stats.memory_model.as_str().to_owned(),
        launch_log_bound: stats.launch_log_bound,
        logged_launches: stats.logged_launches,
        unlogged_launches: stats.unlogged_launches,
        entries: stats
            .entries
            .iter()
            .map(|entry| run_stats::DeviceCpuEntryCoverage {
                entry: entry.entry.clone(),
                launches: entry.launches,
                logged_launches: entry.logged_launches,
                scheduled_workgroups: entry.scheduled_workgroups,
                completed_workgroups: entry.completed_workgroups,
                complete_launches: entry.complete_launches,
                faulted_launches: entry.faulted_launches,
                evaluation_ns: entry.evaluation_ns,
            })
            .collect(),
        launches: stats
            .launches
            .iter()
            .map(|launch| run_stats::DeviceCpuLaunchCoverage {
                launch: launch.launch,
                entry: launch.entry.clone(),
                workgroups: launch.workgroups,
                partitions: launch
                    .partitions
                    .iter()
                    .map(|row| run_stats::DeviceCpuLaunchPartitionCoverage {
                        partition: row.partition,
                        scheduled: [row.scheduled.start, row.scheduled.end],
                        completed: [row.completed.start, row.completed.end],
                    })
                    .collect(),
                complete: launch.complete,
                faulted: launch.faulted,
            })
            .collect(),
        work: Some(run_stats::DeviceCpuWorkMetadata {
            logical_calls: stats.work.logical_calls,
            stage_launches: stats.work.stage_launches,
            planned_chunks: stats.work.planned_chunks,
            started_chunks: stats.work.started_chunks,
            completed_chunks: stats.work.completed_chunks,
            observed_chunks: stats.work.observed_chunks,
            unobserved_chunks: stats.work.unobserved_chunks,
            evaluator_invocations: stats.work.evaluator_invocations,
            native_evaluations: stats.work.native_evaluations,
            idle_chunks: stats.work.idle_chunks,
            submissions: stats.work.submissions,
            queue_residence_ns: stats.work.queue_residence_ns,
            pool_wall_ns: stats.work.pool_wall_ns,
            runtime_binding_decode_ns: stats.work.runtime_binding_decode_ns,
            binding_decode_ns: stats.work.binding_decode_ns,
            workspace_setup_ns: stats.work.workspace_setup_ns,
            evaluation_ns: stats.work.evaluation_ns,
            write_encode_ns: stats.work.write_encode_ns,
            validation_writeback_ns: stats.work.validation_writeback_ns,
        }),
    };
    let value = serde_json::to_value(&runtime).expect("cpu partitions JSON");
    assert_eq!(value["partitions"], 2);
    assert_eq!(value["workers"], 4);
    assert_eq!(value["memory_model"], "shared-store");
    assert_eq!(value["launch_log_bound"], 64);
    assert_eq!(value["unlogged_launches"], 0);
    assert_eq!(value["launches"][0]["launch"], 3);
    assert_eq!(value["launches"][0]["complete"], true);
    assert_eq!(value["work"]["logical_calls"], 2);
    assert_eq!(value["work"]["stage_launches"], 3);
    assert_eq!(value["work"]["evaluator_invocations"], 3);
    assert_eq!(value["work"]["observed_chunks"], 4);
    assert_eq!(value["work"]["unobserved_chunks"], 0);
    assert_eq!(value["work"]["submissions"], 1);
    assert_eq!(value["work"]["evaluation_ns"], 606);
    assert_eq!(value["work"]["validation_writeback_ns"], 808);
    assert_eq!(value["work"]["runtime_binding_decode_ns"], 303);
    let mut legacy = value.clone();
    legacy
        .as_object_mut()
        .expect("CPU partition object")
        .remove("work");
    let old: run_stats::DeviceCpuPartitionMetadata =
        serde_json::from_value(legacy).expect("legacy CPU partition schema");
    assert_eq!(old.work, None, "old receipts have unavailable CPU timings");
    assert_eq!(
        value["launches"][0]["partitions"][0]["scheduled"],
        serde_json::json!([0, 50])
    );
    assert_eq!(
        value["launches"][0]["partitions"][1]["completed"],
        serde_json::json!([50, 100])
    );
    assert_eq!(value["entries"][0]["scheduled_workgroups"], 100);
    let decoded: run_stats::DeviceCpuPartitionMetadata =
        serde_json::from_value(value).expect("cpu partitions schema");
    assert_eq!(decoded, runtime);
    let mut artifact = fixture_artifact();
    artifact.device = Some(run_stats::DeviceMetadata {
        cluster: None,
        kir: None,
        kir_prepare: None,
        stream: run_stats::DeviceStreamMetadata::default(),
        admit_ns: 1,
        prepare_ns: 1,
        host_compile_ns: Some(1),
        image_build_ns: 1,
        module_compile_ns: 1,
        execution_ns: 1,
        gpu_busy_ns: 0,
        gpu_timing: "unavailable".to_owned(),
        timed_launches: 0,
        untimed_launches: 1,
        gpu_timer_available: Some(false),
        gpu_sample_launch_capacity: None,
        host_encode_ns: 1,
        launch_plan_ns: Some(0),
        launch_submit_ns: Some(1),
        host_blocked_ns: Some(0),
        transfer_write_api_ns: 1,
        transfer_read_api_ns: 1,
        host_fresh_output_bytes: 0,
        uploads: 1,
        downloads: 1,
        uploaded_bytes: 4,
        device_cleared_bytes: 0,
        downloaded_bytes: 4,
        runtime: run_stats::DeviceRuntimeMetadata {
            cpu_launch_count: 1,
            gpu_launch_count: 0,
            launch_count: 1,
            command_submit_count: 1,
            blocking_wait_count: 1,
            blocking_wait_ns: 0,
            live_modules: 1,
            live_buffers: 1,
            allocated_bytes: 4,
            peak_allocated_bytes: 4,
            buffer_alloc_count: 1,
            buffer_release_count: 0,
            buffer_pool_hits: 0,
            buffer_pool_buffers: 0,
            buffer_pool_bytes: 0,
            host_to_device_bytes: 4,
            device_to_host_bytes: 4,
            span: None,
            cpu_partitions: Some(runtime),
            gpu_steps: Vec::new(),
        },
        entries: Vec::new(),
    });
    let encoded = run_stats::encode(&artifact).expect("encode");
    let decoded: RunStatsArtifact = serde_json::from_str(&encoded).expect("round trip");
    assert_eq!(decoded, artifact);
    // An artifact from before the block reads as absent.
    let mut value: Value = serde_json::from_str(&encoded).expect("JSON");
    value["device"]["runtime"]
        .as_object_mut()
        .expect("runtime")
        .remove("cpu_partitions");
    let old: RunStatsArtifact = serde_json::from_value(value).expect("old artifact decodes");
    assert_eq!(old.device.expect("device").runtime.cpu_partitions, None);
}

/// A spanned logical device (rule 18) reports its partition traffic and
/// launch modes under `device.runtime.span`, with each fallback named; an
/// unspanned device's artifact has no `span` key at all.
#[test]
fn device_span_stats_appear_only_for_a_spanned_device() {
    use faber_device_runtime::radix_device_core::runtime::{
        SpanEntryStats, SpanFallback, SpanStats,
    };
    let span = SpanStats {
        partitions: 3,
        moved_bytes: 96,
        transfers: 6,
        replica_write_bytes: 32,
        split_launches: 2,
        replicated_launches: 1,
        first_launches: 1,
        syncs: Vec::new(),
        peer_bytes: 64,
        host_staged_bytes: 32,
        entries: vec![
            SpanEntryStats {
                entry: "gradus".to_owned(),
                split_launches: 2,
                ..SpanEntryStats::default()
            },
            SpanEntryStats {
                entry: "summa".to_owned(),
                first_launches: 1,
                fallback: Some(SpanFallback::WritesNotLaneLocal),
                ..SpanEntryStats::default()
            },
        ],
        ..SpanStats::default()
    };
    let runtime = |span| run_stats::DeviceRuntimeMetadata {
        cpu_launch_count: 0,
        gpu_launch_count: 4,
        launch_count: 4,
        command_submit_count: 1,
        blocking_wait_count: 1,
        blocking_wait_ns: 0,
        live_modules: 1,
        live_buffers: 2,
        allocated_bytes: 0,
        peak_allocated_bytes: 0,
        buffer_alloc_count: 0,
        buffer_release_count: 0,
        buffer_pool_hits: 0,
        buffer_pool_buffers: 0,
        buffer_pool_bytes: 0,
        host_to_device_bytes: 16,
        device_to_host_bytes: 8,
        span,
        cpu_partitions: None,
        gpu_steps: Vec::new(),
    };
    let spanned = runtime(Some(run_stats::device_span_metadata_from_stats(&span)));
    let value = serde_json::to_value(&spanned).expect("spanned JSON");
    assert_eq!(value["span"]["moved_bytes"], 96);
    assert_eq!(value["span"]["replica_write_bytes"], 32);
    assert_eq!(value["span"]["replicated_launches"], 1);
    assert_eq!(
        value["span"]["entries"][1]["fallback"],
        "writes-not-lane-local"
    );
    assert!(value["span"]["entries"][0].get("fallback").is_none());
    let decoded: run_stats::DeviceRuntimeMetadata =
        serde_json::from_value(value).expect("spanned schema");
    assert_eq!(decoded, spanned);
    let plain = serde_json::to_value(runtime(None)).expect("plain JSON");
    assert!(plain.get("span").is_none(), "{plain}");
}

/// A span entry's `source` names its origin function while `entry` stays a
/// per-build ID. Unmatched entries have no key, and an artifact written before
/// the field still decodes.
#[test]
fn device_span_entries_carry_their_origin_source_name() {
    use faber_device_runtime::radix_device_core::runtime::{SpanEntryStats, SpanStats};
    let span = SpanStats {
        partitions: 2,
        split_launches: 1,
        entries: vec![
            SpanEntryStats {
                entry: "k17".to_owned(),
                split_launches: 1,
                ..SpanEntryStats::default()
            },
            SpanEntryStats {
                entry: "k18_combine".to_owned(),
                split_launches: 1,
                ..SpanEntryStats::default()
            },
        ],
        ..SpanStats::default()
    };
    let sources = std::collections::BTreeMap::from([
        ("k17".to_owned(), "integra".to_owned()),
        ("k18_combine".to_owned(), "integra".to_owned()),
    ]);
    let metadata = run_stats::device_span_metadata_from_stats(&span).with_entry_sources(&sources);
    let value = serde_json::to_value(&metadata).expect("span JSON");
    assert_eq!(value["entries"][0]["source"], "integra");
    assert_eq!(value["entries"][1]["source"], "integra");
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(value).expect("source schema");
    assert_eq!(decoded, metadata);

    let unmatched = run_stats::device_span_metadata_from_stats(&SpanStats {
        partitions: 2,
        split_launches: 1,
        entries: vec![SpanEntryStats {
            entry: "k19".to_owned(),
            split_launches: 1,
            ..SpanEntryStats::default()
        }],
        ..SpanStats::default()
    })
    .with_entry_sources(&sources);
    let value = serde_json::to_value(&unmatched).expect("span JSON");
    assert!(value["entries"][0].get("source").is_none(), "{value}");

    let old = serde_json::json!({
        "partitions": 2, "moved_bytes": 0, "transfers": 0, "replica_write_bytes": 0,
        "split_launches": 1, "replicated_launches": 0, "first_launches": 0,
        "entries": [{"entry": "k", "split_launches": 1, "replicated_launches": 0, "first_launches": 0}]
    });
    let old: run_stats::DeviceSpanMetadata = serde_json::from_value(old).expect("old artifact");
    assert!(old.entries[0].source.is_none());
}

/// The planner audit's stats schema: per-kind syncs under
/// `span.syncs` and per entry, and one `span.avoidable[]` row per classified
/// (entry, kind) the run synced. Every field name is pinned, and an artifact
/// written before the audit (no `syncs`, no `avoidable`) still decodes.
#[test]
fn device_span_stats_carry_the_sync_audit_schema() {
    use faber_device_runtime::radix_device_core::runtime::{
        SpanEntryStats, SpanStats, SpanSyncKind, SpanSyncStats,
    };
    let row = |kind, count, bytes, blocked_ns| SpanSyncStats {
        kind,
        count,
        bytes,
        peer_bytes: 0,
        cluster_peer_bytes: 0,
        blocked_ns,
    };
    let gather = row(SpanSyncKind::OwnWriteGather, 2, 32, 700);
    let wait = row(SpanSyncKind::HostWaitAll, 1, 0, 300);
    let partials = row(SpanSyncKind::PartialsAllGather, 2, 8, 90);
    let span = SpanStats {
        partitions: 2,
        moved_bytes: 40,
        transfers: 4,
        split_launches: 2,
        syncs: vec![gather, partials, wait],
        entries: vec![
            SpanEntryStats {
                entry: "k1".to_owned(),
                split_launches: 1,
                syncs: vec![gather, wait],
                ..SpanEntryStats::default()
            },
            SpanEntryStats {
                entry: "k2".to_owned(),
                split_launches: 1,
                syncs: vec![partials],
                ..SpanEntryStats::default()
            },
        ],
        ..SpanStats::default()
    };
    let classes = [
        crate::package::mir::SpanAvoidable {
            entry: "k1".to_owned(),
            kind: "own-write-gather",
            avoidable: "unbounded-read",
            detail: Some("no read set".to_owned()),
        },
        crate::package::mir::SpanAvoidable {
            entry: "k2".to_owned(),
            kind: "partials-all-gather",
            avoidable: "fusable-with-previous",
            detail: Some("k1".to_owned()),
        },
        // Classified, never synced: no row.
        crate::package::mir::SpanAvoidable {
            entry: "k1".to_owned(),
            kind: "first-broadcast",
            avoidable: "first-fallback",
            detail: Some("recipe".to_owned()),
        },
    ];
    let metadata = run_stats::device_span_metadata_from_stats(&span).with_avoidable(&classes);
    let value = serde_json::to_value(&metadata).expect("span JSON");
    assert_eq!(
        value["syncs"],
        serde_json::json!([
            {"kind": "own-write-gather", "count": 2, "bytes": 32, "blocked_ns": 700},
            {"kind": "partials-all-gather", "count": 2, "bytes": 8, "blocked_ns": 90},
            {"kind": "host-wait-all", "count": 1, "bytes": 0, "blocked_ns": 300},
        ])
    );
    assert_eq!(
        value["entries"][0]["syncs"][1],
        serde_json::json!({"kind": "host-wait-all", "count": 1, "bytes": 0, "blocked_ns": 300})
    );
    assert_eq!(
        value["avoidable"],
        serde_json::json!([
            {
                "entry": "k1", "kind": "own-write-gather", "avoidable": "unbounded-read",
                "detail": "no read set", "count": 2, "bytes": 32, "blocked_ns": 700
            },
            {
                "entry": "k2", "kind": "partials-all-gather", "avoidable": "fusable-with-previous",
                "detail": "k1", "count": 2, "bytes": 8, "blocked_ns": 90
            },
        ])
    );
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(value).expect("audit schema");
    assert_eq!(decoded, metadata);

    // An artifact from before the audit has neither field.
    let old = serde_json::json!({
        "partitions": 2, "moved_bytes": 0, "transfers": 0, "replica_write_bytes": 0,
        "split_launches": 1, "replicated_launches": 0, "first_launches": 0,
        "entries": [{"entry": "k", "split_launches": 1, "replicated_launches": 0, "first_launches": 0}]
    });
    let old: run_stats::DeviceSpanMetadata = serde_json::from_value(old).expect("old artifact");
    assert!(old.syncs.is_empty() && old.avoidable.is_empty());
    let plain = serde_json::to_value(&old).expect("JSON");
    assert!(plain.get("syncs").is_none() && plain.get("avoidable").is_none());
}

/// The transport audit: peer and host-staged bytes apart,
/// the class chosen for every ordered pair with what moved over it, and the
/// device-to-device copies with their measured dependency latency. A sync row
/// carries `peer_bytes` only when some bytes moved device to device, an
/// artifact from before the transport work still decodes, and a run with no
/// peer copy has no `peer` key.
#[test]
fn device_span_stats_carry_the_transport_audit() {
    use faber_device_runtime::radix_device_core::runtime::{
        PeerCopyStats, PeerLinkClass, SpanLinkStats, SpanStats, SpanSyncKind, SpanSyncStats,
    };
    let span = SpanStats {
        partitions: 2,
        moved_bytes: 100,
        transfers: 3,
        peer_bytes: 60,
        host_staged_bytes: 40,
        syncs: vec![SpanSyncStats {
            kind: SpanSyncKind::OwnWriteGather,
            count: 3,
            bytes: 100,
            peer_bytes: 60,
            cluster_peer_bytes: 0,
            blocked_ns: 5,
        }],
        links: vec![
            SpanLinkStats {
                from: 0,
                to: 1,
                class: PeerLinkClass::Peer,
                transfers: 2,
                bytes: 60,
            },
            SpanLinkStats {
                from: 1,
                to: 0,
                class: PeerLinkClass::HostStaged,
                transfers: 1,
                bytes: 40,
            },
        ],
        peer: PeerCopyStats {
            copies: 2,
            bytes: 60,
            timed: 2,
            dependency_us: 90,
            max_dependency_us: 70,
        },
        ..SpanStats::default()
    };
    let metadata = run_stats::device_span_metadata_from_stats(&span);
    let value = serde_json::to_value(&metadata).expect("span JSON");
    assert_eq!(value["peer_bytes"], 60);
    assert_eq!(value["host_staged_bytes"], 40);
    assert_eq!(
        value["links"],
        serde_json::json!([
            {"from": 0, "to": 1, "class": "peer", "transfers": 2, "bytes": 60},
            {"from": 1, "to": 0, "class": "host-staged", "transfers": 1, "bytes": 40},
        ])
    );
    assert_eq!(
        value["peer"],
        serde_json::json!({
            "copies": 2, "bytes": 60, "timed": 2, "dependency_us": 90, "max_dependency_us": 70
        })
    );
    assert_eq!(
        value["syncs"][0],
        serde_json::json!({
            "kind": "own-write-gather", "count": 3, "bytes": 100, "peer_bytes": 60,
            "blocked_ns": 5
        })
    );
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(value).expect("transport schema");
    assert_eq!(decoded, metadata);

    let host_only = run_stats::device_span_metadata_from_stats(&SpanStats {
        partitions: 2,
        ..SpanStats::default()
    });
    let value = serde_json::to_value(&host_only).expect("span JSON");
    assert!(value.get("peer").is_none(), "{value}");
    assert!(value.get("links").is_none(), "{value}");
    // An artifact from before the transport audit has none of the new keys.
    let old = serde_json::json!({
        "partitions": 2, "moved_bytes": 8, "transfers": 1, "replica_write_bytes": 0,
        "split_launches": 1, "replicated_launches": 0, "first_launches": 0,
        "entries": []
    });
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(old).expect("pre-transport artifact");
    assert_eq!((decoded.peer_bytes, decoded.host_staged_bytes), (0, 0));
    assert_eq!(decoded.network_bytes, 0);
    assert!(decoded.links.is_empty() && decoded.peer.is_none());

    // ClusterPeer bytes serialize as `network_bytes` on sync rows apart from `peer_bytes`.
    let clustered = SpanStats {
        partitions: 4,
        moved_bytes: 140,
        transfers: 4,
        peer_bytes: 40,
        cluster_peer_bytes: 80,
        host_staged_bytes: 20,
        syncs: vec![SpanSyncStats {
            kind: SpanSyncKind::HaloExchange,
            count: 4,
            bytes: 140,
            peer_bytes: 40,
            cluster_peer_bytes: 80,
            blocked_ns: 12,
        }],
        ..SpanStats::default()
    };
    let clustered_meta = run_stats::device_span_metadata_from_stats(&clustered);
    let clustered_json = serde_json::to_value(&clustered_meta).expect("clustered JSON");
    assert_eq!(
        clustered_json["syncs"][0],
        serde_json::json!({
            "kind": "halo-exchange",
            "count": 4,
            "bytes": 140,
            "peer_bytes": 40,
            "network_bytes": 80,
            "blocked_ns": 12
        })
    );
    let clustered_decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(clustered_json).expect("clustered decode");
    assert_eq!(clustered_decoded, clustered_meta);

    let cluster_span = run_stats::device_span_metadata_from_stats(&SpanStats {
        partitions: 4,
        moved_bytes: 160,
        peer_bytes: 60,
        cluster_peer_bytes: 100,
        ..SpanStats::default()
    });
    let cluster_value = serde_json::to_value(&cluster_span).expect("cluster span JSON");
    assert_eq!(cluster_value["peer_bytes"], 60);
    assert_eq!(cluster_value["network_bytes"], 100);
    let cluster_decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(cluster_value).expect("cluster span roundtrip");
    assert_eq!(cluster_decoded, cluster_span);
}

/// The owned-slab rows: `span.capacity` and
/// `span.placement[]` with every field name pinned; a replica row has no
/// `axis`, `align` or `halo_bytes`, a run on a device that does not allocate
/// per partition has no `capacity`, and an artifact from before them decodes.
#[test]
fn device_span_stats_carry_the_capacity_and_placement_rows() {
    use faber_device_runtime::radix_device_core::runtime::{
        LayoutKind, SpanCapacity, SpanPlacement, SpanStats,
    };
    let span = SpanStats {
        partitions: 2,
        capacity: Some(SpanCapacity {
            sum_budget: 512,
            min_budget: 256,
            replicated_bytes: 64,
            slab_bytes: 384,
            peak_per_partition: vec![288, 288],
        }),
        placement: vec![
            SpanPlacement {
                buffer: 3,
                bytes: 384,
                layout: LayoutKind::Slab,
                axis: Some(0),
                align_rows: Some(8),
                shares: vec![192, 192],
                halo_bytes: 16,
                forced_by: None,
            },
            SpanPlacement {
                buffer: 4,
                bytes: 64,
                layout: LayoutKind::Replica,
                axis: None,
                align_rows: None,
                shares: vec![64, 64],
                halo_bytes: 0,
                forced_by: Some("bump binding 1 (single-lane)".to_owned()),
            },
        ],
        ..SpanStats::default()
    };
    let metadata = run_stats::device_span_metadata_from_stats(&span);
    let value = serde_json::to_value(&metadata).expect("span JSON");
    assert_eq!(
        value["capacity"],
        serde_json::json!({
            "sum_budget": 512, "min_budget": 256, "replicated_bytes": 64,
            "slab_bytes": 384, "peak_per_partition": [288, 288]
        })
    );
    assert_eq!(
        value["placement"][0],
        serde_json::json!({
            "buffer": 3, "bytes": 384, "layout": "slab", "axis": 0, "align": 8,
            "shares": [192, 192], "halo_bytes": 16
        })
    );
    assert_eq!(
        value["placement"][1],
        serde_json::json!({
            "buffer": 4, "bytes": 64, "layout": "replica", "shares": [64, 64],
            "forced_by": "bump binding 1 (single-lane)"
        })
    );
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(value).expect("slab schema");
    assert_eq!(decoded, metadata);

    let plain = serde_json::to_value(run_stats::device_span_metadata_from_stats(&SpanStats {
        partitions: 2,
        ..SpanStats::default()
    }))
    .expect("span JSON");
    assert!(plain.get("capacity").is_none(), "{plain}");
    assert!(plain.get("placement").is_none(), "{plain}");
    let old = serde_json::json!({
        "partitions": 2, "moved_bytes": 8, "transfers": 1, "replica_write_bytes": 0,
        "split_launches": 1, "replicated_launches": 0, "first_launches": 0,
        "entries": []
    });
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(old).expect("pre-slab artifact");
    assert!(decoded.capacity.is_none() && decoded.placement.is_empty());

    // Asymmetric nested leaf peaks and empty/missing vectors round-trip unchanged.
    for peaks in [vec![100, 1, 7, 42], vec![64], Vec::new()] {
        let nested = SpanStats {
            partitions: 4,
            capacity: Some(SpanCapacity {
                sum_budget: 4096,
                min_budget: 512,
                replicated_bytes: 0,
                slab_bytes: 150,
                peak_per_partition: peaks.clone(),
            }),
            ..SpanStats::default()
        };
        let meta = run_stats::device_span_metadata_from_stats(&nested);
        let json = serde_json::to_value(&meta).expect("nested span JSON");
        assert_eq!(
            json["capacity"]["peak_per_partition"],
            serde_json::json!(peaks)
        );
        let round_trip: run_stats::DeviceSpanMetadata =
            serde_json::from_value(json).expect("round-trip nested span");
        assert_eq!(
            round_trip.capacity.expect("capacity").peak_per_partition,
            peaks
        );
    }
}

#[test]
fn cluster_stats_projection_keeps_process_identity_and_completed_ranges() {
    use faber_device_runtime::radix_device_core::runtime::{
        ClusterLaunchStats, ClusterPartitionStats, ClusterStats, ClusterWorkerStats,
    };
    let stats = ClusterStats {
        worker_image_sha256: [9; 32],
        field_bytes: 960,
        network_field_bytes: 384,
        configured_workers: 3,
        global_partitions: 6,
        global_threads: 18,
        completed_logical_calls: 49,
        workers: vec![ClusterWorkerStats {
            worker_id: 7,
            incarnation: [3; 16],
            process_id: 1234,
            threads: 6,
            configured_threads: 6,
            partitions: vec![ClusterPartitionStats {
                id: 2,
                threads: 3,
                configured_threads: 3,
                allocated_bytes: 80,
                completed_launches: 24,
                gpu_busy_ns: 123_456,
                ..Default::default()
            }],
            launches: vec![ClusterLaunchStats {
                partition: 2,
                entry: "advance".to_owned(),
                logical_call: 11,
                start: 344,
                len: 172,
                completion: 93,
            }],
            completed_launches: 24,
            module_uploads: 1,
            artifact_bytes: 512,
            ..Default::default()
        }],
    };
    let projected = run_stats::device_cluster_metadata_from_stats(&stats);
    let value = serde_json::to_value(&projected).unwrap();
    assert_eq!(value["workers"][0]["worker_id"], 7);
    assert_eq!(value["workers"][0]["process_id"], 1234);
    assert_eq!(value["workers"][0]["threads"], 6);
    assert_eq!(value["workers"][0]["module_uploads"], 1);
    assert_eq!(value["workers"][0]["artifact_bytes"], 512);
    assert_eq!(value["workers"][0]["partitions"][0]["id"], 2);
    assert_eq!(value["workers"][0]["partitions"][0]["gpu_busy_ns"], 123_456);
    assert_eq!(value["workers"][0]["launches"][0]["start"], 344);
    assert_eq!(value["workers"][0]["launches"][0]["len"], 172);
    assert_eq!(value["workers"][0]["launches"][0]["logical_call"], 11);
    assert_eq!(value["field_bytes"], 960);
    assert_eq!(value["network_field_bytes"], 384);
    assert_eq!(value["worker_image_sha256"], "09".repeat(32));
    let decoded: run_stats::DeviceClusterMetadata = serde_json::from_value(value).unwrap();
    assert_eq!(decoded, projected);
}

#[test]
fn device_kir_prepare_projection_round_trips_and_defaults_absent_on_old_device_json() {
    use crate::device_cli::mir_session::{
        DeviceGpuTiming, DeviceRunReceipt, KirSessionPrepareReceipt,
    };
    let mut batch_sizes = std::collections::BTreeMap::new();
    batch_sizes.insert(1, 2);
    batch_sizes.insert(2, 1);
    let receipt = DeviceRunReceipt {
        step_counts: Vec::new(),
        host_compile_ns: 0,
        admit_ns: 1,
        prepare_ns: 2,
        package_analysis_ns: 0,
        mir_lowering_ns: 0,
        image_kernel_construction_ns: std::collections::BTreeMap::new(),
        image_entry_sources: std::collections::BTreeMap::new(),
        image_build_ns: 3,
        image_kernel_count: 2,
        image_build_ns_per_kernel: 1,
        image_emission_ns: 0,
        image_ptx_compile_ns: 0,
        metal_library_compile_ns: 0,
        metal_pipeline_compile_ns: 0,
        module_compile_ns: 4,
        execution_ns: 5,
        runtime: Default::default(),
        uploads: 0,
        downloads: 0,
        uploaded_bytes: 0,
        device_cleared_bytes: 0,
        downloaded_bytes: 0,
        host_encode_ns: 0,
        launch_plan_ns: 0,
        launch_submit_ns: 0,
        host_blocked_ns: 0,
        transfer_write_api_ns: 0,
        cuda_driver_module_load_ns: 0,
        model_upload_ns: 0,
        model_bytes_uploaded: 0,
        transfer_read_api_ns: 0,
        host_fresh_output_bytes: 0,
        gpu_timing: DeviceGpuTiming::Unavailable,
        span_avoidable: Vec::new(),
        kir_launches: Vec::new(),
        kir_not_yet: Vec::new(),
        kir_stage_launches: 0,
        old_path: Vec::new(),
        stream: Default::default(),
        kir_prepare: Some(KirSessionPrepareReceipt {
            total_ns: 900,
            classification_lowering_ns: 100,
            input_serialize_ns: 50,
            discovery_capability_ns: 150,
            child_invoke_ns: 400,
            response_parse_validate_ns: 80,
            sink_finalize_ns: 70,
            residual_ns: 50,
            image_kernel_count: 2,
            prepared_class_programs: 2,
            emit_batch_sizes: batch_sizes,
            capability_processes: 3,
            emit_processes: 3,
            distinct_launched_entries: 1,
        }),
    };
    let projected = run_stats::device_metadata_from_receipt(&receipt);
    let mut value = serde_json::to_value(&projected).expect("serialize device metadata");
    assert_eq!(value["kir_prepare"]["total_ns"], 900);
    assert_eq!(value["kir_prepare"]["emit_processes"], 3);
    assert_eq!(value["kir_prepare"]["capability_processes"], 3);
    assert_eq!(value["kir_prepare"]["emit_batch_sizes"]["1"], 2);
    assert_eq!(value["kir_prepare"]["emit_batch_sizes"]["2"], 1);
    assert_eq!(value["kir_prepare"]["distinct_launched_entries"], 1);
    let round_tripped: run_stats::DeviceMetadata =
        serde_json::from_value(value.clone()).expect("round-trip device metadata");
    assert_eq!(round_tripped, projected);

    value
        .as_object_mut()
        .expect("device object")
        .remove("kir_prepare");
    let older: run_stats::DeviceMetadata =
        serde_json::from_value(value).expect("deserialize older device metadata");
    assert_eq!(older.kir_prepare, None);
}

#[test]
fn with_avoidable_preserves_first_entry_and_sync_semantics() {
    use faber_device_runtime::radix_device_core::runtime::{
        SpanEntryStats, SpanStats, SpanSyncKind, SpanSyncStats,
    };

    let sync = |kind, count, bytes, blocked_ns| SpanSyncStats {
        kind,
        count,
        bytes,
        peer_bytes: 0,
        cluster_peer_bytes: 0,
        blocked_ns,
    };
    let class =
        |entry: &str, kind, avoidable, detail: Option<&str>| crate::package::mir::SpanAvoidable {
            entry: entry.to_owned(),
            kind,
            avoidable,
            detail: detail.map(str::to_owned),
        };
    let linear_join = |mut metadata: run_stats::DeviceSpanMetadata,
                       classes: &[crate::package::mir::SpanAvoidable]| {
        for item in classes {
            let counters = metadata
                .entries
                .iter()
                .find(|entry| entry.entry == item.entry)
                .and_then(|entry| entry.syncs.iter().find(|row| row.kind == item.kind));
            if let Some(row) = counters {
                metadata
                    .avoidable
                    .push(run_stats::DeviceSpanAvoidableMetadata {
                        entry: item.entry.clone(),
                        kind: item.kind.to_owned(),
                        avoidable: item.avoidable.to_owned(),
                        detail: item.detail.clone(),
                        count: row.count,
                        bytes: row.bytes,
                        blocked_ns: row.blocked_ns,
                    });
            }
        }
        metadata
    };

    let span = SpanStats {
        partitions: 2,
        entries: vec![
            // First "dup" entry wins over both its own duplicate kind and the second "dup" entry.
            SpanEntryStats {
                entry: "dup".to_owned(),
                split_launches: 1,
                syncs: vec![
                    sync(SpanSyncKind::OwnWriteGather, 2, 32, 700),
                    sync(SpanSyncKind::OwnWriteGather, 99, 999, 9999),
                ],
                ..SpanEntryStats::default()
            },
            // Second "dup" entry adds a kind absent from the first entry; it must not bleed in.
            SpanEntryStats {
                entry: "dup".to_owned(),
                split_launches: 1,
                syncs: vec![
                    sync(SpanSyncKind::OwnWriteGather, 88, 888, 8888),
                    sync(SpanSyncKind::PartialsAllGather, 5, 50, 500),
                ],
                ..SpanEntryStats::default()
            },
            // First "empty-first" entry has no syncs; the duplicate must not satisfy lookups.
            SpanEntryStats {
                entry: "empty-first".to_owned(),
                split_launches: 1,
                ..SpanEntryStats::default()
            },
            SpanEntryStats {
                entry: "empty-first".to_owned(),
                split_launches: 1,
                syncs: vec![sync(SpanSyncKind::HostWaitAll, 3, 0, 30)],
                ..SpanEntryStats::default()
            },
            // Zero-counter sync rows are preserved when matched.
            SpanEntryStats {
                entry: "zero".to_owned(),
                split_launches: 1,
                syncs: vec![sync(SpanSyncKind::HostWaitAll, 0, 0, 0)],
                ..SpanEntryStats::default()
            },
        ],
        ..SpanStats::default()
    };

    let classes = vec![
        class("zero", "host-wait-all", "first-fallback", None),
        class("dup", "partials-all-gather", "fusable-with-previous", None),
        class(
            "dup",
            "own-write-gather",
            "unbounded-read",
            Some("first row"),
        ),
        class("missing", "own-write-gather", "unbounded-read", None),
        class("empty-first", "host-wait-all", "first-fallback", None),
        class(
            "dup",
            "own-write-gather",
            "unbounded-read",
            Some("duplicate row"),
        ),
    ];

    let mut base = run_stats::device_span_metadata_from_stats(&span);
    base.avoidable.push(run_stats::DeviceSpanAvoidableMetadata {
        entry: "preexisting".to_owned(),
        kind: "host-wait-all".to_owned(),
        avoidable: "first-fallback".to_owned(),
        detail: Some("kept".to_owned()),
        count: 1,
        bytes: 0,
        blocked_ns: 10,
    });

    let actual = base.clone().with_avoidable(&classes);
    let expected = linear_join(base, &classes);
    assert_eq!(actual, expected);
    assert_eq!(
        serde_json::to_value(&actual).expect("actual JSON"),
        serde_json::json!({
            "partitions": 2,
            "moved_bytes": 0,
            "transfers": 0,
            "replica_write_bytes": 0,
            "split_launches": 0,
            "replicated_launches": 0,
            "first_launches": 0,
            "peer_bytes": 0,
            "host_staged_bytes": 0,
            "entries": [
                {
                    "entry": "dup",
                    "split_launches": 1,
                    "replicated_launches": 0,
                    "first_launches": 0,
                    "syncs": [
                        { "kind": "own-write-gather", "count": 2, "bytes": 32, "blocked_ns": 700 },
                        { "kind": "own-write-gather", "count": 99, "bytes": 999, "blocked_ns": 9999 }
                    ]
                },
                {
                    "entry": "dup",
                    "split_launches": 1,
                    "replicated_launches": 0,
                    "first_launches": 0,
                    "syncs": [
                        { "kind": "own-write-gather", "count": 88, "bytes": 888, "blocked_ns": 8888 },
                        { "kind": "partials-all-gather", "count": 5, "bytes": 50, "blocked_ns": 500 }
                    ]
                },
                {
                    "entry": "empty-first",
                    "split_launches": 1,
                    "replicated_launches": 0,
                    "first_launches": 0
                },
                {
                    "entry": "empty-first",
                    "split_launches": 1,
                    "replicated_launches": 0,
                    "first_launches": 0,
                    "syncs": [
                        { "kind": "host-wait-all", "count": 3, "bytes": 0, "blocked_ns": 30 }
                    ]
                },
                {
                    "entry": "zero",
                    "split_launches": 1,
                    "replicated_launches": 0,
                    "first_launches": 0,
                    "syncs": [
                        { "kind": "host-wait-all", "count": 0, "bytes": 0, "blocked_ns": 0 }
                    ]
                }
            ],
            "avoidable": [
                {
                    "entry": "preexisting",
                    "kind": "host-wait-all",
                    "avoidable": "first-fallback",
                    "detail": "kept",
                    "count": 1,
                    "bytes": 0,
                    "blocked_ns": 10
                },
                {
                    "entry": "zero",
                    "kind": "host-wait-all",
                    "avoidable": "first-fallback",
                    "count": 0,
                    "bytes": 0,
                    "blocked_ns": 0
                },
                {
                    "entry": "dup",
                    "kind": "own-write-gather",
                    "avoidable": "unbounded-read",
                    "detail": "first row",
                    "count": 2,
                    "bytes": 32,
                    "blocked_ns": 700
                },
                {
                    "entry": "dup",
                    "kind": "own-write-gather",
                    "avoidable": "unbounded-read",
                    "detail": "duplicate row",
                    "count": 2,
                    "bytes": 32,
                    "blocked_ns": 700
                }
            ]
        })
    );

    // Repeated calls append without merging; empty calls preserve existing rows unchanged.
    let repeated = actual.clone().with_avoidable(&classes[..1]);
    assert_eq!(repeated.avoidable.len(), actual.avoidable.len() + 1);
    assert_eq!(repeated.avoidable[4], repeated.avoidable[1]);
    assert_eq!(repeated.clone().with_avoidable(&[]), repeated);
    let empty_entries = run_stats::device_span_metadata_from_stats(&SpanStats {
        partitions: 2,
        ..SpanStats::default()
    });
    assert!(empty_entries.with_avoidable(&classes).avoidable.is_empty());

    // Parity against the linear reference across N and 2N entries with duplicates and misses.
    for count in [64usize, 128] {
        let mut entries = Vec::with_capacity(count * 2);
        let mut many_classes = Vec::with_capacity(count * 2);
        for index in 0..count {
            let name = format!("k{index}");
            entries.push(SpanEntryStats {
                entry: name.clone(),
                split_launches: 1,
                syncs: vec![
                    sync(SpanSyncKind::OwnWriteGather, index as u64, 16, 10),
                    sync(SpanSyncKind::OwnWriteGather, (index + 1000) as u64, 99, 99),
                ],
                ..SpanEntryStats::default()
            });
            entries.push(SpanEntryStats {
                entry: name.clone(),
                split_launches: 1,
                syncs: vec![sync(SpanSyncKind::PartialsAllGather, 7, 7, 7)],
                ..SpanEntryStats::default()
            });
            if index % 3 == 0 {
                many_classes.push(class(
                    &name,
                    "partials-all-gather",
                    "fusable-with-previous",
                    None,
                ));
            }
            many_classes.push(class(&name, "own-write-gather", "unbounded-read", None));
            if index % 5 == 0 {
                many_classes.push(class(
                    &name,
                    "own-write-gather",
                    "unbounded-read",
                    Some("again"),
                ));
            }
            if index % 7 == 0 {
                many_classes.push(class(
                    &format!("missing-{index}"),
                    "host-wait-all",
                    "first-fallback",
                    None,
                ));
            }
        }
        many_classes.reverse();
        let meta = run_stats::device_span_metadata_from_stats(&SpanStats {
            partitions: 2,
            entries,
            ..SpanStats::default()
        });
        assert_eq!(
            serde_json::to_value(meta.clone().with_avoidable(&many_classes)).expect("indexed JSON"),
            serde_json::to_value(linear_join(meta, &many_classes)).expect("linear JSON"),
        );
    }
}
