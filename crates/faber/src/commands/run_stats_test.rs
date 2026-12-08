use super::run_stats::{
    self, FunctionMetadata, IntrinsicMetadata, PackageMetadata, RunStatsArtifact,
};
use radix_mir_values::{FunctionStats, IntrinsicStats, RunnerStats};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

// Fixture version tracks the faber release; companion to 9c824f051 per
// operator 1.10 release sequence.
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

/// Named-consumer fixture (en package surface): a hot loop function, one
/// runtime textus→int convert-assign, and a generator call, so the
/// metered artifact carries discovery targets for every row family the meter
/// emits on the CPU route.
const CONSUMER_FIXTURE: &str = r#"
fn digits() generator → int {
    yield 7
}

fn bump(int n) → int {
    return n + 1
}

main {
    mut int total ← 0
    for exclusive 12 {
        total ← bump(total)
    }
    mut string raw ← "41"
    mut int parsed ↤ raw
    total ← bump(parsed)
    print "total=", total
    print digits()
}
"#;

fn fixture_artifact() -> RunStatsArtifact {
    serde_json::from_str(STATS_FIXTURE).expect("binding fixture must deserialize")
}

fn faber_binary() -> PathBuf {
    super::format_test::faber_binary()
}

fn write_package(label: &str, source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::Builder::new()
        .prefix(&format!("faber-run-stats-{label}-"))
        .tempdir()
        .expect("create package directory");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("create source directory");
    fs::write(
        dir.path().join("faber.toml"),
        r#"
[package]
name = "stats-fixture"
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
    let entry = src.join("main.fab");
    fs::write(&entry, source).expect("write source");
    (dir, entry)
}

fn run_faber(package: &Path, flags: &[&str]) -> Output {
    run_faber_with_route(package, flags)
}

fn run_faber_with_route(package: &Path, flags: &[&str]) -> Output {
    Command::new(faber_binary())
        .arg("run")
        // Host-only statistics fixtures intentionally exercise the reference route.
        .args(["--device", "interpreter"])
        .args(flags)
        .arg(package)
        .output()
        .expect("run faber")
}

/// Keep fixture device selection untouched for checks of non-reference routes.
fn run_faber_with_flags(package: &Path, flags: &[&str]) -> Output {
    Command::new(faber_binary())
        .arg("run")
        .args(flags)
        .arg(package)
        .output()
        .expect("run faber")
}

fn framed_artifact(stdout: &[u8]) -> (Vec<u8>, RunStatsArtifact) {
    let marker = format!("{}\n", run_stats::STATS_MARKER);
    let marker = marker.as_bytes();
    let start = stdout
        .windows(marker.len())
        .position(|window| window == marker)
        .expect("stats marker");
    assert_eq!(
        stdout
            .windows(marker.len())
            .filter(|window| *window == marker)
            .count(),
        1,
        "stats marker must occur once"
    );
    let prefix = stdout[..start].to_vec();
    let json = &stdout[start + marker.len()..];
    let mut stream = serde_json::Deserializer::from_slice(json).into_iter::<RunStatsArtifact>();
    let artifact = stream
        .next()
        .expect("one framed JSON object")
        .expect("schema-valid framed JSON");
    assert!(
        stream.next().is_none(),
        "framing must contain one JSON object"
    );
    (prefix, artifact)
}

#[test]
fn engine_route_fields_round_trip_host_decline_and_kernel_shape() {
    let artifact = fixture_artifact().with_engine(
        "interpreter",
        Some("clif-jit declined: @ cli entry".to_owned()),
        Some(super::run_stats::KernelEngineMetadata {
            engine: "cpu".to_owned(),
            workers: 4,
            partitions: 2,
        }),
    );
    let encoded = run_stats::encode(&artifact).expect("encode engine metadata");
    let value: Value = serde_json::from_str(&encoded).expect("engine metadata JSON");
    assert_eq!(value["host_engine"], "interpreter");
    assert_eq!(value["decline_reason"], "clif-jit declined: @ cli entry");
    assert_eq!(value["kernel_engine"], "cpu");
    assert_eq!(value["workers"], 4);
    assert_eq!(value["partitions"], 2);
    let decoded: RunStatsArtifact = serde_json::from_str(&encoded).expect("round trip");
    assert_eq!(decoded, artifact);
}

#[test]
fn civil_date_converts_negative_zero_and_positive_day_counts() {
    let cases = [
        (-719_893, (-1, 1, 1)),
        (-719_529, (-1, 12, 31)),
        (-719_469, (0, 2, 29)),
        (0, (1970, 1, 1)),
        (11_016, (2000, 2, 29)),
    ];

    for (days, expected) in cases {
        assert_eq!(run_stats::civil_date(days), expected, "day count {days}");
    }
}

#[test]
fn schema_round_trip_pins_binding_fields_and_intrinsic_surface() {
    let artifact = fixture_artifact();
    assert_eq!(artifact.kind, "faber-run-stats");
    assert_eq!(artifact.format_version, 1);
    assert_eq!(artifact.generated_at, "2026-08-28T23:00:00Z");
    assert_eq!(artifact.faber.version, "1.12.0");
    assert_eq!(artifact.faber.commit, None);
    assert_eq!(artifact.package.name, "fixture");
    assert_eq!(artifact.package.entry, "src/main.fab");
    assert_eq!(artifact.route, "scena");
    assert_eq!(artifact.run.wall_ms, 17);
    assert_eq!(artifact.run.exit, 0);
    assert_eq!(artifact.meter.clock, "monotonic-ns");
    assert_eq!(artifact.meter.durations.method, "reservoir");
    assert_eq!(artifact.meter.durations.size, 256);
    assert!(!artifact.meter.durations.exact);
    assert_eq!(artifact.meter.self_time, "child-subtracted via call stack");
    assert_eq!(
        artifact.meter.note,
        "diagnostic only — never a bench-gate input"
    );
    assert_eq!(artifact.functions.len(), 1);
    assert_eq!(
        artifact.functions[0],
        FunctionMetadata {
            module: "fixture::lib".to_owned(),
            name: "work".to_owned(),
            calls: 2,
            total_ns: 120,
            self_ns: 80,
            p50_ns: 50,
            p95_ns: 70,
            max_ns: 70,
        }
    );
    assert_eq!(artifact.intrinsics.len(), 1);
    assert_eq!(
        artifact.intrinsics[0],
        IntrinsicMetadata {
            name: "convert".to_owned(),
            calls: 1,
            total_ns: 10,
            self_ns: 10,
            p95_ns: 10,
        }
    );

    let value: Value = serde_json::from_str(STATS_FIXTURE).expect("fixture JSON");
    let mut keys = value["intrinsics"][0]
        .as_object()
        .expect("intrinsic object")
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    keys.sort();
    assert_eq!(keys, vec!["calls", "name", "p95_ns", "self_ns", "total_ns"]);
    let encoded = run_stats::encode(&artifact).expect("encode schema");
    let decoded: RunStatsArtifact = serde_json::from_str(&encoded).expect("round trip schema");
    assert_eq!(decoded, artifact);
}

#[test]
fn device_stats_artifact_round_trips_counters_phases_and_entries() {
    let mut artifact = fixture_artifact();
    assert_eq!(artifact.device, None);
    let fixture_encoded = run_stats::encode(&artifact).expect("encode legacy fixture");
    let fixture_value: Value = serde_json::from_str(&fixture_encoded).expect("legacy JSON");
    assert!(fixture_value.get("device").is_none());

    artifact.device = Some(run_stats::DeviceMetadata {
        cluster: None,
        kir: Some(run_stats::DeviceKirMetadata {
            launches: vec![],
            not_yet: vec![
                run_stats::DeviceKirNotYetMetadata {
                    entry: "k0".into(),
                    form: "lane".into(),
                    class: Some("internal".into()),
                },
                run_stats::DeviceKirNotYetMetadata {
                    entry: "k1".into(),
                    form: "lane".into(),
                    class: Some("impossible".into()),
                },
            ],
            stage_launches: 0,
            old_path: vec![
                run_stats::DeviceOldPathMetadata {
                    entry: "k0".into(),
                    target: "cpu".into(),
                    calls: 1,
                    launches: 1,
                    reason: "lane".into(),
                    class: Some("internal".into()),
                },
                run_stats::DeviceOldPathMetadata {
                    entry: "k1".into(),
                    target: "cpu".into(),
                    calls: 1,
                    launches: 1,
                    reason: "other".into(),
                    class: None,
                },
                run_stats::DeviceOldPathMetadata {
                    entry: "k2".into(),
                    target: "cpu".into(),
                    calls: 1,
                    launches: 1,
                    reason: "lane".into(),
                    class: Some("not_yet".into()),
                },
            ],
        }),
        stream: run_stats::DeviceStreamMetadata {
            chunk_bytes: 512,
            inter_chunk_idle_ns: Some(42),
            launches: 3,
            chunks: 5,
            h2d_bytes: 2048,
            d2h_bytes: 1024,
            fallbacks: vec![run_stats::DeviceStreamFallbackMetadata {
                entry: "k0".to_owned(),
                reason: "fault_record".to_owned(),
                calls: 2,
            }],
        },
        admit_ns: 11,
        prepare_ns: 12,
        host_compile_ns: Some(23),
        image_build_ns: 13,
        module_compile_ns: 14,
        execution_ns: 15,
        gpu_busy_ns: 18,
        gpu_timing: "per-launch".to_owned(),
        timed_launches: 3,
        untimed_launches: 1,
        gpu_timer_available: Some(true),
        gpu_sample_launch_capacity: Some(1_024),
        host_encode_ns: 16,
        launch_plan_ns: Some(3),
        launch_submit_ns: Some(4),
        host_blocked_ns: Some(20),
        transfer_write_api_ns: 21,
        transfer_read_api_ns: 22,
        host_fresh_output_bytes: 96,
        uploads: 2,
        downloads: 1,
        uploaded_bytes: 64,
        device_cleared_bytes: 0,
        downloaded_bytes: 32,
        runtime: run_stats::DeviceRuntimeMetadata {
            cpu_launch_count: 0,
            gpu_launch_count: 4,
            launch_count: 4,
            command_submit_count: 5,
            blocking_wait_count: 6,
            blocking_wait_ns: 17,
            live_modules: 7,
            live_buffers: 8,
            allocated_bytes: 128,
            peak_allocated_bytes: 256,
            buffer_alloc_count: 3,
            buffer_release_count: 1,
            buffer_pool_hits: 9,
            buffer_pool_buffers: 1,
            buffer_pool_bytes: 64,
            host_to_device_bytes: 64,
            device_to_host_bytes: 32,
            span: None,
            cpu_partitions: None,
            gpu_steps: vec![run_stats::DeviceGpuStepMetadata {
                launches: 4,
                timed_launches: 3,
                gpu_busy_ns: 18,
                wall_ns: Some(25),
                idle_ns: Some(7),
            }],
        },
        entries: vec![
            run_stats::DeviceEntryMetadata {
                entry: "quadratum".to_owned(),
                launches: 2,
                gpu_us: 19,
            },
            run_stats::DeviceEntryMetadata {
                entry: "cubus".to_owned(),
                launches: 1,
                gpu_us: 23,
            },
        ],
    });

    let encoded = run_stats::encode(&artifact).expect("encode device artifact");
    let mut value: Value = serde_json::from_str(&encoded).expect("device artifact JSON");
    assert!(value["device"].is_object());
    assert_eq!(value["device"]["kir"]["not_yet"][0]["class"], "internal");
    assert_eq!(value["device"]["kir"]["not_yet"][1]["class"], "impossible");
    assert_eq!(value["device"]["kir"]["old_path"][0]["class"], "internal");
    assert!(value["device"]["kir"]["old_path"][1].get("class").is_none());
    assert_eq!(value["device"]["kir"]["old_path"][2]["class"], "not_yet");
    assert_eq!(value["device"]["entries"][0]["entry"], "quadratum");
    assert_eq!(value["device"]["gpu_busy_ns"], 18);
    assert_eq!(value["device"]["host_encode_ns"], 16);
    assert_eq!(value["device"]["host_compile_ns"], 23);
    assert_eq!(value["device"]["launch_plan_ns"], 3);
    assert_eq!(value["device"]["launch_submit_ns"], 4);
    assert_eq!(value["device"]["host_blocked_ns"], 20);
    assert_eq!(value["device"]["transfer_write_api_ns"], 21);
    assert_eq!(value["device"]["transfer_read_api_ns"], 22);
    assert_eq!(value["device"]["host_fresh_output_bytes"], 96);
    assert_eq!(value["device"]["gpu_timer_available"], true);
    assert_eq!(value["device"]["gpu_sample_launch_capacity"], 1_024);
    assert_eq!(value["device"]["stream"]["launches"], 3);
    assert_eq!(value["device"]["stream"]["chunk_bytes"], 512);
    assert_eq!(value["device"]["stream"]["inter_chunk_idle_ns"], 42);
    // The interim `eligible` counter is gone: stats artifacts no longer carry it.
    assert!(value["device"]["stream"].get("eligible").is_none());
    assert_eq!(
        value["device"]["stream"]["fallbacks"][0]["reason"],
        "fault_record"
    );
    assert_eq!(value["device"]["runtime"]["cpu_launch_count"], 0);
    assert_eq!(value["device"]["runtime"]["gpu_launch_count"], 4);
    assert_eq!(value["device"]["runtime"]["launch_count"], 4);
    assert_eq!(
        value["device"]["runtime"]["cpu_launch_count"]
            .as_u64()
            .unwrap()
            + value["device"]["runtime"]["gpu_launch_count"]
                .as_u64()
                .unwrap(),
        value["device"]["runtime"]["launch_count"].as_u64().unwrap()
    );
    assert_eq!(value["device"]["runtime"]["buffer_alloc_count"], 3);
    assert_eq!(value["device"]["runtime"]["buffer_release_count"], 1);
    assert_eq!(value["device"]["runtime"]["buffer_pool_hits"], 9);
    assert_eq!(value["device"]["runtime"]["buffer_pool_bytes"], 64);
    assert_eq!(value["device"]["runtime"]["gpu_steps"][0]["idle_ns"], 7);
    assert_eq!(value["device"]["runtime"]["gpu_steps"][0]["wall_ns"], 25);
    let decoded: RunStatsArtifact = serde_json::from_str(&encoded).expect("device schema");
    assert_eq!(decoded, artifact);

    let device = value["device"].as_object_mut().expect("device object");
    device.remove("gpu_timer_available");
    device.remove("gpu_sample_launch_capacity");
    device.remove("host_blocked_ns");
    device.remove("host_compile_ns");
    device.remove("launch_plan_ns");
    device.remove("launch_submit_ns");
    device.remove("transfer_write_api_ns");
    device.remove("transfer_read_api_ns");
    device.remove("host_fresh_output_bytes");
    device.remove("stream");
    let runtime = device
        .get_mut("runtime")
        .and_then(|runtime| runtime.as_object_mut())
        .expect("runtime object");
    runtime.remove("buffer_alloc_count");
    runtime.remove("buffer_release_count");
    runtime.remove("buffer_pool_hits");
    runtime.remove("buffer_pool_buffers");
    runtime.remove("buffer_pool_bytes");
    runtime.remove("cpu_launch_count");
    runtime.remove("gpu_launch_count");
    value["device"]["runtime"]
        .as_object_mut()
        .expect("runtime object")
        .remove("gpu_steps");
    value["device"]["kir"]["not_yet"][0]
        .as_object_mut()
        .unwrap()
        .remove("class");
    value["device"]["kir"]["old_path"][0]
        .as_object_mut()
        .unwrap()
        .remove("class");
    let old_decoded: RunStatsArtifact =
        serde_json::from_value(value).expect("old device artifact without sampling metadata");
    let old_device = old_decoded.device.expect("old device metadata");
    let old_kir = old_device.kir.as_ref().unwrap();
    assert_eq!(old_kir.not_yet[0].class, None);
    assert_eq!(old_kir.old_path[0].class, None);
    assert_eq!(old_kir.old_path[1].class, None);
    assert_eq!(old_device.gpu_timer_available, None);
    assert_eq!(old_device.gpu_sample_launch_capacity, None);
    assert_eq!(
        old_device.stream,
        run_stats::DeviceStreamMetadata::default()
    );
    assert!(old_device.runtime.gpu_steps.is_empty());
    // An artifact from before the encode/blocked split reads as unsplit: its
    // `host_encode_ns` still includes the waits.
    assert_eq!(old_device.host_blocked_ns, None);
    assert_eq!(old_device.host_compile_ns, None);
    assert_eq!(old_device.launch_plan_ns, None);
    assert_eq!(old_device.launch_submit_ns, None);
    assert_eq!(old_device.transfer_write_api_ns, 0);
    assert_eq!(old_device.transfer_read_api_ns, 0);
    assert_eq!(old_device.host_encode_ns, 16);
    // An artifact from before the fresh-twin deferral reads as zero: no host
    // twin bytes were materialized (launches allocated them eagerly then).
    assert_eq!(old_device.host_fresh_output_bytes, 0);
    // An artifact from before the allocation counters reads them as zero.
    assert_eq!(old_device.runtime.buffer_alloc_count, 0);
    assert_eq!(old_device.runtime.buffer_release_count, 0);
    assert_eq!(old_device.runtime.buffer_pool_hits, 0);
}

/// Cold-start metadata newer fields round-trip, and an artifact written
/// before they existed reads as no driver-load, no model upload, and no
/// session reuse.
#[test]
fn cold_start_driver_load_model_upload_and_session_reuse_round_trip_and_default_to_zero() {
    let mut artifact = fixture_artifact();
    artifact.cold_start = Some(run_stats::ColdStartMetadata {
        host_compile_ns: 1,
        package_analysis_ns: 2,
        mir_lowering_ns: 3,
        image_kernel_construction_ns: std::collections::BTreeMap::new(),
        image_build_ns: 5,
        image_kernel_count: 2,
        image_build_ns_per_kernel: 2,
        emission_ns: 6,
        ptx_compile_ns: 7,
        metal_library_compile_ns: 8,
        metal_pipeline_compile_ns: 9,
        module_compile_ns: 10,
        cuda_driver_module_load_ns: 11,
        model_upload_ns: 12,
        model_bytes_uploaded: 96,
        session_reuse: false,
        execution_ns: 13,
    });
    let encoded = run_stats::encode(&artifact).expect("encode cold-start artifact");
    let decoded: RunStatsArtifact = serde_json::from_str(&encoded).expect("cold-start schema");
    assert_eq!(decoded, artifact);

    let mut value: Value = serde_json::from_str(&encoded).expect("cold-start JSON");
    assert_eq!(value["cold_start"]["cuda_driver_module_load_ns"], 11);
    assert_eq!(value["cold_start"]["model_upload_ns"], 12);
    assert_eq!(value["cold_start"]["model_bytes_uploaded"], 96);
    assert_eq!(value["cold_start"]["session_reuse"], false);
    let cold_start = value
        .get_mut("cold_start")
        .and_then(|cold_start| cold_start.as_object_mut())
        .expect("cold-start object");
    cold_start.remove("cuda_driver_module_load_ns");
    cold_start.remove("model_upload_ns");
    cold_start.remove("model_bytes_uploaded");
    cold_start.remove("session_reuse");
    let old_decoded: RunStatsArtifact =
        serde_json::from_value(value).expect("artifact without the driver-load fields");
    let old_cold_start = old_decoded.cold_start.expect("old cold-start metadata");
    assert_eq!(old_cold_start.cuda_driver_module_load_ns, 0);
    assert_eq!(old_cold_start.model_upload_ns, 0);
    assert_eq!(old_cold_start.model_bytes_uploaded, 0);
    assert!(!old_cold_start.session_reuse);
}

#[test]
fn schema_conversion_sorts_function_and_intrinsic_arrays_deterministically() {
    let artifact = RunStatsArtifact::with_generated_at(
        PackageMetadata {
            name: "fixture".to_owned(),
            entry: "src/main.fab".to_owned(),
        },
        RunnerStats {
            functions: vec![
                FunctionStats {
                    module: "z".to_owned(),
                    name: "b".to_owned(),
                    calls: 1,
                    total_ns: 2,
                    self_ns: 2,
                    p50_ns: 2,
                    p95_ns: 2,
                    max_ns: 2,
                },
                FunctionStats {
                    module: "a".to_owned(),
                    name: "z".to_owned(),
                    calls: 1,
                    total_ns: 1,
                    self_ns: 1,
                    p50_ns: 1,
                    p95_ns: 1,
                    max_ns: 1,
                },
            ],
            intrinsics: vec![
                IntrinsicStats {
                    name: "zeta".to_owned(),
                    calls: 1,
                    total_ns: 2,
                    self_ns: 2,
                    p95_ns: 2,
                },
                IntrinsicStats {
                    name: "assert".to_owned(),
                    calls: 1,
                    total_ns: 1,
                    self_ns: 1,
                    p95_ns: 1,
                },
            ],
        },
        0,
        0,
        "2026-08-28T23:00:00Z".to_owned(),
    );

    assert_eq!(
        artifact
            .functions
            .iter()
            .map(|row| (row.module.as_str(), row.name.as_str()))
            .collect::<Vec<_>>(),
        vec![("a", "z"), ("z", "b")]
    );
    assert_eq!(
        artifact
            .intrinsics
            .iter()
            .map(|row| row.name.as_str())
            .collect::<Vec<_>>(),
        vec!["assert", "zeta"]
    );
    let first = run_stats::encode(&artifact).expect("encode first artifact");
    let second = run_stats::encode(&artifact).expect("encode second artifact");
    assert_eq!(first, second, "same observations must produce stable JSON");
}

#[test]
fn package_metadata_uses_manifest_name_and_relative_entry() {
    let (dir, entry) = write_package("metadata", "main { print 1 }\n");
    let metadata = run_stats::package_metadata(&entry).expect("package metadata");
    assert_eq!(metadata.name, "stats-fixture");
    assert_eq!(metadata.entry, "src/main.fab");
    assert_eq!(entry, dir.path().join("src/main.fab"));
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn success_stats_frames_output_and_writes_equivalent_dual_sink_artifact() {
    let (_dir, package) = write_package("success", "main { print 42 }\n");
    let plain = run_faber(&package, &[]);
    assert!(plain.status.success(), "plain run failed: {:?}", plain);
    assert_eq!(
        plain.stdout, b"42\n",
        "the unstatsed run output is the byte-identical baseline"
    );

    let file_dir = tempfile::tempdir().expect("create stats output directory");
    let stats_file = file_dir.path().join("run.json");
    let file_arg = stats_file.to_str().expect("UTF-8 stats path");
    let file_only = run_faber(&package, &["--stats-file", file_arg]);
    assert!(
        file_only.status.success(),
        "file-only stats run failed: {:?}",
        file_only
    );
    assert_eq!(
        file_only.stdout, plain.stdout,
        "file-only stats must preserve ordinary stdout byte-for-byte"
    );
    let file_artifact: RunStatsArtifact =
        serde_json::from_slice(&fs::read(&stats_file).expect("stats file")).expect("file schema");
    assert_eq!(file_artifact.run.exit, 0);
    assert!(!file_artifact.meter.durations.exact);

    let dual_file = file_dir.path().join("dual.json");
    let dual_arg = dual_file.to_str().expect("UTF-8 dual stats path");
    let dual = run_faber(&package, &["--stats", "--stats-file", dual_arg]);
    assert!(dual.status.success(), "dual stats run failed: {dual:?}");
    let (prefix, stdout_artifact) = framed_artifact(&dual.stdout);
    assert_eq!(
        prefix, plain.stdout,
        "stats framing must preserve output prefix"
    );
    let disk_artifact: RunStatsArtifact =
        serde_json::from_slice(&fs::read(&dual_file).expect("dual stats file"))
            .expect("dual file schema");
    assert_eq!(stdout_artifact, disk_artifact);
    assert_eq!(stdout_artifact.package.name, "stats-fixture");
    assert_eq!(stdout_artifact.package.entry, "src/main.fab");
    assert_eq!(stdout_artifact.route, "scena");
    assert_eq!(stdout_artifact.faber.version, env!("CARGO_PKG_VERSION"));
}

#[test]
fn build_commit_maps_empty_to_none_and_populates_artifact_metadata() {
    assert_eq!(run_stats::build_commit_from(None), None);
    assert_eq!(run_stats::build_commit_from(Some("")), None);
    assert_eq!(run_stats::build_commit_from(Some("   \n")), None);
    assert_eq!(
        run_stats::build_commit_from(Some("deadbeef")),
        Some("deadbeef".to_owned())
    );
    assert_eq!(
        run_stats::build_commit_from(Some("  deadbeef \n")),
        Some("deadbeef".to_owned())
    );

    let artifact = RunStatsArtifact::with_generated_at(
        PackageMetadata {
            name: "fixture".to_owned(),
            entry: "src/main.fab".to_owned(),
        },
        RunnerStats::default(),
        1,
        0,
        "2026-08-28T23:00:00Z".to_owned(),
    );
    assert_eq!(artifact.faber.commit, run_stats::build_commit());
    if let Some(embedded) = option_env!("FABER_BUILD_COMMIT").filter(|v| !v.trim().is_empty()) {
        assert_eq!(artifact.faber.commit.as_deref(), Some(embedded.trim()));
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn runtime_error_emits_stats_before_cli_failure_for_both_sinks() {
    let (_dir, package) = write_package(
        "runtime-error",
        "main {\n    print \"before\"\n    let list<int> base ← [1, 2]\n    print base[5]\n}\n",
    );
    let output_dir = tempfile::tempdir().expect("create stats output directory");
    let stats_file = output_dir.path().join("runtime.json");
    let stats_arg = stats_file.to_str().expect("UTF-8 stats path");
    let output = run_faber(&package, &["--stats", "--stats-file", stats_arg]);
    assert!(!output.status.success(), "runtime error must fail the CLI");
    let (prefix, stdout_artifact) = framed_artifact(&output.stdout);
    assert_eq!(prefix, b"before\n");
    // The recorded exit is the process status: the program-logic class (70).
    assert_eq!(stdout_artifact.run.exit, 70);
    let disk_artifact: RunStatsArtifact =
        serde_json::from_slice(&fs::read(&stats_file).expect("runtime stats file"))
            .expect("runtime file schema");
    assert_eq!(disk_artifact, stdout_artifact);
    assert!(
        !output.stderr.is_empty(),
        "runtime diagnostic must be reported after stats emission"
    );
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn pre_execution_and_single_source_failures_emit_no_artifact() {
    let (_compile_dir, compile_package) =
        write_package("compile-error", "main { print missing }\n");
    let output_dir = tempfile::tempdir().expect("create stats output directory");
    let compile_file = output_dir.path().join("compile.json");
    let compile_arg = compile_file.to_str().expect("UTF-8 compile stats path");
    let compile = run_faber(&compile_package, &["--stats", "--stats-file", compile_arg]);
    assert!(!compile.status.success());
    assert!(
        !compile
            .stdout
            .windows(run_stats::STATS_MARKER.len())
            .any(|window| { window == run_stats::STATS_MARKER.as_bytes() })
    );
    assert!(
        !compile_file.exists(),
        "compile failure must emit no artifact"
    );

    let source_dir = tempfile::tempdir().expect("create single-source directory");
    let source = source_dir.path().join("single.fab");
    fs::write(&source, "main { print 1 }\n").expect("write single source");
    let refused_file = source_dir.path().join("single.json");
    for (flags, artifact_path) in [
        (vec!["--stats"], None),
        (
            vec![
                "--stats-file",
                refused_file.to_str().expect("UTF-8 single stats path"),
            ],
            Some(refused_file.as_path()),
        ),
    ] {
        let output = run_faber(&source, &flags);
        assert!(!output.status.success(), "single-source stats must refuse");
        assert!(
            output
                .stderr
                .windows(b"single `.fab` file".len())
                .any(|window| window == b"single `.fab` file"),
            "single-source refusal must be clear: {output:?}"
        );
        assert!(
            !output
                .stdout
                .windows(run_stats::STATS_MARKER.len())
                .any(|window| window == run_stats::STATS_MARKER.as_bytes())
        );
        assert!(
            artifact_path.is_none_or(|path| !path.exists()),
            "single-source refusal must emit no artifact"
        );
    }
}

#[test]
#[ignore = "toolchain test: spawns cargo (builds the faber binary) and faber; run with scripta/toolchain-tests"]
fn named_consumer_proof_discovers_hot_function_conversion_and_cursor_rows() {
    let (_dir, package) = write_package("consumer", CONSUMER_FIXTURE);
    let plain = run_faber(&package, &[]);
    assert!(plain.status.success(), "plain run failed: {plain:?}");

    let stats = run_faber(&package, &["--stats"]);
    assert!(stats.status.success(), "stats run failed: {stats:?}");
    let (prefix, artifact) = framed_artifact(&stats.stdout);
    assert_eq!(
        prefix, plain.stdout,
        "consumer framing must preserve program output"
    );

    // Binding posture on the real artifact: approximate reservoir, verbatim
    // diagnostic-only note, deterministic function ordering.
    assert!(!artifact.meter.durations.exact);
    assert_eq!(
        artifact.meter.note,
        "diagnostic only — never a bench-gate input"
    );
    assert!(artifact.functions.windows(2).all(|pair| {
        (pair[0].module.as_str(), pair[0].name.as_str())
            < (pair[1].module.as_str(), pair[1].name.as_str())
    }));

    // Discovery: the hot loop function (12 iterations + one convert-fed
    // call), the cursor generator (one row per invocation), and the entry
    // frame.
    let bump = artifact
        .functions
        .iter()
        .find(|row| row.name == "bump")
        .expect("hot function row");
    assert_eq!(bump.calls, 13);
    let digits = artifact
        .functions
        .iter()
        .find(|row| row.name == "digits")
        .expect("cursor generator row");
    assert_eq!(digits.calls, 1, "one function row per generator invocation");
    let entry = artifact
        .functions
        .iter()
        .find(|row| row.name == "incipit")
        .expect("entry frame row");
    assert_eq!(entry.calls, 1);
    assert!(
        artifact
            .functions
            .iter()
            .all(|row| row.self_ns <= row.total_ns),
        "self time is child-subtracted, never exceeding total"
    );

    // Discovery: conversion and cursor intrinsic rows; intrinsic rows are
    // higher-order leaves, so self_ns equals total_ns.
    let convert = artifact
        .intrinsics
        .iter()
        .find(|row| row.name == "convert")
        .expect("conversion row from the runtime textus→int convert-assign");
    // Since N4 U5 (1f2ecc1a1) every checked integer store is a `Convert` node
    // and meters under the same `convert` row: 13 `n + 1` returns in `bump`
    // + 12 `i ← i + 1` stores + the one runtime `↤` = 26.
    assert_eq!(convert.calls, 13 + 12 + 1);
    let cursor = artifact
        .intrinsics
        .iter()
        .find(|row| row.name == "cursor_stream")
        .expect("cursor stream row from the generator call");
    assert_eq!(cursor.calls, 1);
    assert!(
        artifact.intrinsics.iter().any(|row| row.name == "cede"),
        "generator yield row"
    );
    assert!(
        artifact
            .intrinsics
            .iter()
            .all(|row| row.self_ns == row.total_ns),
        "intrinsic rows carry the leaf self-time approximation"
    );
}

#[cfg(feature = "device-runtime")]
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

#[cfg(feature = "device-runtime")]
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

#[cfg(feature = "device-runtime")]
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
#[cfg(feature = "device-runtime")]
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
#[cfg(feature = "device-runtime")]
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

#[cfg(feature = "device-runtime")]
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
#[cfg(feature = "device-runtime")]
#[test]
fn device_cpu_partition_stats_carry_scheduled_and_completed_coverage() {
    use radix_device_core::runtime::{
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
        work: radix_device_core::runtime::CpuWorkStats {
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
#[cfg(feature = "device-runtime")]
#[test]
fn device_span_stats_appear_only_for_a_spanned_device() {
    use radix_device_core::runtime::{SpanEntryStats, SpanFallback, SpanStats};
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
    let spanned = runtime(Some(run_stats::DeviceSpanMetadata::from_stats(&span)));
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
#[cfg(feature = "device-runtime")]
#[test]
fn device_span_entries_carry_their_origin_source_name() {
    use radix_device_core::runtime::{SpanEntryStats, SpanStats};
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
    let metadata = run_stats::DeviceSpanMetadata::from_stats(&span).with_entry_sources(&sources);
    let value = serde_json::to_value(&metadata).expect("span JSON");
    assert_eq!(value["entries"][0]["source"], "integra");
    assert_eq!(value["entries"][1]["source"], "integra");
    let decoded: run_stats::DeviceSpanMetadata =
        serde_json::from_value(value).expect("source schema");
    assert_eq!(decoded, metadata);

    let unmatched = run_stats::DeviceSpanMetadata::from_stats(&SpanStats {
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

/// The planner audit's stats schema (need, U3): per-kind syncs under
/// `span.syncs` and per entry, and one `span.avoidable[]` row per classified
/// (entry, kind) the run synced. Every field name is pinned, and an artifact
/// written before the audit (no `syncs`, no `avoidable`) still decodes.
#[cfg(all(feature = "device-runtime", feature = "run"))]
#[test]
fn device_span_stats_carry_the_sync_audit_schema() {
    use faber_cli::package::mir::SpanAvoidable;
    use radix_device_core::runtime::{SpanEntryStats, SpanStats, SpanSyncKind, SpanSyncStats};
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
        SpanAvoidable {
            entry: "k1".to_owned(),
            kind: "own-write-gather",
            avoidable: "unbounded-read",
            detail: Some("no read set".to_owned()),
        },
        SpanAvoidable {
            entry: "k2".to_owned(),
            kind: "partials-all-gather",
            avoidable: "fusable-with-previous",
            detail: Some("k1".to_owned()),
        },
        // Classified, never synced: no row.
        SpanAvoidable {
            entry: "k1".to_owned(),
            kind: "first-broadcast",
            avoidable: "first-fallback",
            detail: Some("recipe".to_owned()),
        },
    ];
    let metadata = run_stats::DeviceSpanMetadata::from_stats(&span).with_avoidable(&classes);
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

/// The transport audit (need, U5): peer and host-staged bytes apart,
/// the class chosen for every ordered pair with what moved over it, and the
/// device-to-device copies with their measured dependency latency. A sync row
/// carries `peer_bytes` only when some bytes moved device to device, an
/// artifact from before the transport work still decodes, and a run with no
/// peer copy has no `peer` key.
#[cfg(feature = "device-runtime")]
#[test]
fn device_span_stats_carry_the_transport_audit() {
    use radix_device_core::runtime::{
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
    let metadata = run_stats::DeviceSpanMetadata::from_stats(&span);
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

    let host_only = run_stats::DeviceSpanMetadata::from_stats(&SpanStats {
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
    let clustered_meta = run_stats::DeviceSpanMetadata::from_stats(&clustered);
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

    let cluster_span = run_stats::DeviceSpanMetadata::from_stats(&SpanStats {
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

/// The owned-slab rows (need, S4): `span.capacity` and
/// `span.placement[]` with every field name pinned; a replica row has no
/// `axis`, `align` or `halo_bytes`, a run on a device that does not allocate
/// per partition has no `capacity`, and an artifact from before them decodes.
#[cfg(feature = "device-runtime")]
#[test]
fn device_span_stats_carry_the_capacity_and_placement_rows() {
    use radix_device_core::runtime::{LayoutKind, SpanCapacity, SpanPlacement, SpanStats};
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
    let metadata = run_stats::DeviceSpanMetadata::from_stats(&span);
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

    let plain = serde_json::to_value(run_stats::DeviceSpanMetadata::from_stats(&SpanStats {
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
}

#[cfg(feature = "device-runtime")]
#[test]
fn cluster_stats_projection_keeps_process_identity_and_completed_ranges() {
    use radix_device_core::runtime::{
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
    let projected = run_stats::DeviceClusterMetadata::from_stats(&stats);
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

/// The `device.kir` block round-trips, names every launched class program,
/// and omits an empty not-yet list.
#[test]
fn the_kir_launch_block_round_trips() {
    let kir = run_stats::DeviceKirMetadata {
        launches: vec![run_stats::DeviceKirLaunchMetadata {
            entry: "k3".into(),
            class: "k3.narrow".into(),
            target: "nvptx-sm80".into(),
            calls: 2,
        }],
        not_yet: Vec::new(),
        stage_launches: 0,
        old_path: Vec::new(),
    };
    let text = serde_json::to_string(&kir).unwrap();
    assert!(!text.contains("not_yet"), "{text}");
    assert!(!text.contains("old_path"), "{text}");
    assert!(!text.contains("stage_launches"), "{text}");
    let back: run_stats::DeviceKirMetadata = serde_json::from_str(&text).unwrap();
    assert_eq!(back, kir);
}

/// The old-path rows round-trip beside the KIR launches, and a block written before they
/// existed still reads.
#[test]
fn the_old_path_rows_round_trip() {
    let kir = run_stats::DeviceKirMetadata {
        launches: Vec::new(),
        not_yet: Vec::new(),
        stage_launches: 3,
        old_path: vec![run_stats::DeviceOldPathMetadata {
            entry: "k0".into(),
            target: "cpu".into(),
            calls: 4,
            launches: 4,
            reason: "the CPU device runs matrix product kernels on their native body".into(),
            class: None,
        }],
    };
    let text = serde_json::to_string(&kir).unwrap();
    let back: run_stats::DeviceKirMetadata = serde_json::from_str(&text).unwrap();
    assert_eq!(back, kir);
    let before: run_stats::DeviceKirMetadata = serde_json::from_str(r#"{"launches":[]}"#).unwrap();
    assert!(before.old_path.is_empty() && before.stage_launches == 0);
}

#[test]
fn run_stats_cpu_entry_evaluation_roundtrip_optional() {
    let mut entry = run_stats::DeviceCpuEntryCoverage {
        entry: "wave_speed".into(),
        launches: 1,
        logged_launches: 1,
        scheduled_workgroups: 4,
        completed_workgroups: 4,
        complete_launches: 1,
        faulted_launches: 0,
        evaluation_ns: Some(42),
    };
    let value = serde_json::to_value(&entry).unwrap();
    assert_eq!(value["evaluation_ns"], 42);
    assert_eq!(
        serde_json::from_value::<run_stats::DeviceCpuEntryCoverage>(value).unwrap(),
        entry
    );
    entry.evaluation_ns = None;
    let value = serde_json::to_value(&entry).unwrap();
    assert!(value.get("evaluation_ns").is_none());
    assert_eq!(
        serde_json::from_value::<run_stats::DeviceCpuEntryCoverage>(value).unwrap(),
        entry
    );
}

#[test]
fn stream_metadata_untimed_and_legacy_defaults() {
    let metadata = run_stats::DeviceStreamMetadata::default();
    let value = serde_json::to_value(&metadata).unwrap();
    assert!(value.get("inter_chunk_idle_ns").is_none());
    assert!(value.get("chunk_bytes").is_none());
    let decoded: run_stats::DeviceStreamMetadata = serde_json::from_value(value).unwrap();
    assert_eq!(decoded, metadata);
    let old: run_stats::DeviceStreamMetadata = serde_json::from_str(r#"{"launches":1}"#).unwrap();
    assert_eq!(old.chunk_bytes, 0);
    assert_eq!(old.inter_chunk_idle_ns, None);
}
