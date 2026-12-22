#![cfg(feature = "private-tests")]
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
fn digits() generator → signed {
    yield 7
}

fn bump(signed n) → signed {
    return n + 1
}

main {
    mut signed total ← 0
    for exclusive 12 {
        total ← bump(total)
    }
    mut string raw ← "41"
    mut signed parsed ↤ raw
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
        kir_prepare: None,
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
        kir_prepare: None,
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
        "main {\n    print \"before\"\n    let list<signed> base ← [1, 2]\n    print base[5]\n}\n",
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
        .expect("conversion row from the runtime textus→signed convert-assign");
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

#[test]
fn kir_prepare_metadata_round_trips_and_defaults_on_older_artifacts() {
    let mut batch_sizes = std::collections::BTreeMap::new();
    batch_sizes.insert(1, 2);
    batch_sizes.insert(2, 1);
    let kir_prepare = run_stats::DeviceKirPrepareMetadata {
        total_ns: 1_500,
        classification_lowering_ns: 150,
        input_serialize_ns: 50,
        discovery_capability_ns: 150,
        child_invoke_ns: 500,
        response_parse_validate_ns: 90,
        sink_finalize_ns: 160,
        residual_ns: 400,
        image_kernel_count: 2,
        prepared_class_programs: 2,
        emit_batch_sizes: batch_sizes,
        capability_processes: 3,
        emit_processes: 3,
        distinct_launched_entries: 1,
    };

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
        kir_prepare: Some(kir_prepare.clone()),
        session_reuse: false,
        execution_ns: 13,
    });
    let encoded = run_stats::encode(&artifact).expect("encode kir_prepare artifact");
    let decoded: RunStatsArtifact = serde_json::from_str(&encoded).expect("decode kir_prepare");
    assert_eq!(decoded, artifact);
    let round_tripped = decoded
        .cold_start
        .expect("cold_start")
        .kir_prepare
        .expect("kir_prepare");
    assert_eq!(
        round_tripped.classification_lowering_ns
            + round_tripped.input_serialize_ns
            + round_tripped.discovery_capability_ns
            + round_tripped.child_invoke_ns
            + round_tripped.response_parse_validate_ns
            + round_tripped.sink_finalize_ns
            + round_tripped.residual_ns,
        round_tripped.total_ns
    );
    assert_eq!(
        round_tripped.emit_batch_sizes.values().sum::<u64>(),
        round_tripped.emit_processes
    );

    // Older artifact without kir_prepare on cold_start deserializes as None (unavailable).
    let mut value: Value = serde_json::from_str(&encoded).expect("parse JSON");
    value
        .get_mut("cold_start")
        .and_then(|cs| cs.as_object_mut())
        .expect("cold_start object")
        .remove("kir_prepare");
    let old_decoded: RunStatsArtifact =
        serde_json::from_value(value).expect("older artifact without kir_prepare");
    assert_eq!(
        old_decoded.cold_start.expect("cold_start").kir_prepare,
        None
    );

    // Partial older DeviceKirPrepareMetadata defaults missing fields to zero/empty.
    let partial: run_stats::DeviceKirPrepareMetadata =
        serde_json::from_str(r#"{"total_ns":42}"#).expect("partial kir_prepare");
    assert_eq!(partial.total_ns, 42);
    assert_eq!(partial.emit_processes, 0);
    assert!(partial.emit_batch_sizes.is_empty());
    assert_eq!(partial.distinct_launched_entries, 0);
}
