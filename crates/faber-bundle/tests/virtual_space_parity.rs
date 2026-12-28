//! End-to-end virtual-space device parity and generated-kernel inspection (#3059).
//!
//! Runs `corpus/device/virtual-space-parity` on CPU KIR and (when available) live
//! Apple Metal hardware, compares every output against an independent host oracle,
//! asserts zero fallback (`old_path`), and inspects emitted MSL and PTX text for
//! dummy inputs, host staging, unexpected product-sized temporaries, and launch counts.

#![cfg(all(feature = "emit-metal", feature = "emit-cuda"))]

use faber_cli::cli_surface::{
    DeviceKernelsArgs, DiagnosticsArgs, KernelPolicyArgs, LibraryHomeArgs, PackageRoutingArgs,
    RunArgs, SourcePolicyArgs,
};
use faber_cli::device_cli::commands::cmd_debug_device_kernels;
use faber_cli::device_cli::run_cmd::cmd_run;
use faber_cli::package::DeviceChoice;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const WORKER_MODE_ENV: &str = "FABER_VIRTUAL_SPACE_PARITY_WORKER";
const WORKER_STATS_ENV: &str = "FABER_VIRTUAL_SPACE_PARITY_STATS";
const WORKER_PKG_ENV: &str = "FABER_VIRTUAL_SPACE_PARITY_PKG";

fn parity_package_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device/virtual-space-parity")
        .canonicalize()
        .expect("locate corpus/device/virtual-space-parity")
}

/// Independent host reference computed directly from the mathematical domain definitions
/// in `corpus/device/virtual-space-parity/src/main.fab`, without running Faber code.
fn independent_host_oracle() -> Vec<String> {
    let edges = [2_u64, 4, 8];
    let channels = [1_u64, 3, 4];
    let mut grid = [[999_u64; 3]; 3];
    let mut patch_sum = 0_u64;
    let mut patch_f32 = 0.0_f32;
    let mut best_patch: Option<(u64, u64, u64)> = None;
    for (i, &e) in edges.iter().enumerate() {
        for (j, &c) in channels.iter().enumerate() {
            if 16 % e != 0 || (e == 4 && c == 3) {
                continue;
            }
            let samples = e * e * c;
            grid[i][j] = samples;
            patch_sum += samples;
            patch_f32 += (samples as f32) * 0.25_f32;
            if best_patch.is_none_or(|(best, _, _)| samples > best) {
                best_patch = Some((samples, e, c));
            }
        }
    }

    let rows_axis = [1_i64, 2, 3];
    let cols_axis = [10_i64, 20, 30];
    let mut nested = [-7_i64; 3];
    for (i, &r) in rows_axis.iter().enumerate() {
        if r == 2 {
            continue;
        }
        let mut acc = 0_i64;
        for &c in &cols_axis {
            if c == 20 {
                continue;
            }
            acc += r * c;
        }
        nested[i] = acc;
    }

    let delta_sum: i32 = [1, 2, 4].iter().sum();
    let generic_cell = |i: i32, j: i32| delta_sum + i * 10 + j;

    let tied_x = [9_i64, -4, 2];
    let tied_y = [3_i64, 1];
    let mut best_tied: Option<(i64, i64, i64)> = None;
    for &x in &tied_x {
        for &y in &tied_y {
            if x == 9 {
                continue;
            }
            let score = if x == 9 { 100 } else { 1 };
            if best_tied.is_none_or(|(best, _, _)| score > best) {
                best_tied = Some((score, x, y));
            }
        }
    }

    let wx = [10_i64, 20, 30];
    let wy = [5_i64, 7, 9];
    let mut row_best: [Option<(i64, usize)>; 3] = [None; 3];
    let mut col_best: [Option<(i64, usize)>; 3] = [None; 3];
    for (i, &x) in wx.iter().enumerate() {
        for (j, &y) in wy.iter().enumerate() {
            if x == 20 || (x == 10 && y == 5) {
                continue;
            }
            let row_score = if y == 5 { 100 } else { 1 };
            if row_best[i].is_none_or(|(best, _)| row_score > best) {
                row_best[i] = Some((row_score, j));
            }
            if col_best[j].is_none_or(|(best, _)| x < best) {
                col_best[j] = Some((x, i));
            }
        }
    }

    let large_sum: i64 = (0_i64..1_000_000).filter(|n| n % 1000 == 0).count() as i64;
    let (best_samples, best_edge, best_ch) = best_patch.expect("Patches non-empty");
    let (_, tied_best_x, tied_best_y) = best_tied.expect("Tied non-empty");

    vec![
        format!(
            "writes: {} {} {} | {} {} {} | {} {} {}",
            grid[0][0],
            grid[0][1],
            grid[0][2],
            grid[1][0],
            grid[1][1],
            grid[1][2],
            grid[2][0],
            grid[2][1],
            grid[2][2]
        ),
        format!("nested: {} {} {}", nested[0], nested[1], nested[2]),
        format!(
            "generic: {} {} {} {}",
            generic_cell(0, 0),
            generic_cell(1, 2),
            generic_cell(0, 1),
            generic_cell(3, 2)
        ),
        format!("sum: {patch_sum}"),
        format!("f32: {patch_f32:.1}"),
        format!("winner_patch: {best_edge} {best_ch} {best_samples}"),
        format!("winner_tied: {tied_best_x} {tied_best_y}"),
        format!(
            "group_row: {} {} {}",
            row_best[0].map_or(-1, |(_, j)| j as i64),
            row_best[1].map_or(-1, |(_, j)| j as i64),
            row_best[2].map_or(-1, |(_, j)| j as i64),
        ),
        format!(
            "group_col: {} {} {}",
            col_best[0].map_or(-1, |(_, i)| i as i64),
            col_best[1].map_or(-1, |(_, i)| i as i64),
            col_best[2].map_or(-1, |(_, i)| i as i64),
        ),
        format!("large: {large_sum}"),
    ]
}

fn program_lines(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter(|line| {
            !line.starts_with("engine:")
                && !line.starts_with("device:")
                && !line.starts_with("kernels:")
                && !line.starts_with("running ")
                && !line.starts_with("test ")
                && !line.is_empty()
        })
        .map(str::to_owned)
        .collect()
}

fn assert_matches_oracle(actual: &[String], expected: &[String], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: line count mismatch:\nactual={actual:#?}\nexpected={expected:#?}"
    );
    for (idx, (got, want)) in actual.iter().zip(expected).enumerate() {
        if let (Some(g), Some(w)) = (got.strip_prefix("f32: "), want.strip_prefix("f32: ")) {
            let gf: f64 = g.parse().expect("parse actual f32");
            let wf: f64 = w.parse().expect("parse expected f32");
            let tol = 1e-5 * (1.0 + wf.abs());
            assert!(
                (gf - wf).abs() <= tol,
                "{label} line {idx}: got {gf}, want {wf} (tol {tol})"
            );
        } else {
            assert_eq!(got, want, "{label} line {idx} mismatch");
        }
    }
}

fn run_worker(mode: &str, pkg: &Path, stats: Option<&Path>) -> Output {
    let exe = std::env::current_exe().expect("current test exe");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", "parity_worker", "--nocapture"])
        .env(WORKER_MODE_ENV, mode)
        .env(WORKER_PKG_ENV, pkg)
        .stdin(Stdio::null());
    if let Some(stats) = stats {
        cmd.env(WORKER_STATS_ENV, stats);
    }
    cmd.output().expect("spawn parity worker")
}

fn assert_kir_only_launches(stats_path: &Path, expected_target: &str, label: &str) {
    let stats: serde_json::Value =
        serde_json::from_slice(&std::fs::read(stats_path).expect("read stats JSON"))
            .expect("parse stats JSON");
    let kir = &stats["device"]["kir"];
    let launches = kir["launches"]
        .as_array()
        .expect("device.kir.launches array");
    assert_eq!(
        launches.len(),
        11,
        "{label}: expected 11 launched KIR kernel entries, got {launches:?}"
    );
    for entry in launches {
        let target = entry["target"].as_str().unwrap_or("");
        assert!(
            target.starts_with(expected_target),
            "{label}: unexpected target in {entry}"
        );
    }
    assert!(
        kir.get("old_path")
            .is_none_or(|rows| rows.as_array().is_some_and(Vec::is_empty)),
        "{label}: fallback recorded in device.kir.old_path: {kir}"
    );
    let runtime = &stats["device"]["runtime"];
    eprintln!(
        "[{label}] kir_entries={} stage_launches={} cpu_launches={} gpu_launches={} peak_allocated_bytes={} host_fresh_output_bytes={} uploaded_bytes={} downloaded_bytes={}",
        launches.len(),
        kir["stage_launches"],
        runtime["cpu_launch_count"],
        runtime["gpu_launch_count"],
        runtime["peak_allocated_bytes"],
        stats["device"]["host_fresh_output_bytes"],
        stats["device"]["uploads"],
        stats["device"]["downloaded_bytes"],
    );
}

#[test]
fn parity_worker() {
    let Ok(mode) = std::env::var(WORKER_MODE_ENV) else {
        return;
    };
    let pkg = PathBuf::from(std::env::var(WORKER_PKG_ENV).expect("worker pkg"));
    faber_cli::package::register_clif_runtime();
    faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    faber_emitter_api::register(&faber_emit_cuda::PLUGIN);
    #[cfg(feature = "emit-amd")]
    faber_emitter_api::register(&faber_emit_amd::PLUGIN);
    match mode.as_str() {
        "cpu" | "metal" => {
            let stats_file = std::env::var_os(WORKER_STATS_ENV).map(PathBuf::from);
            let device = if mode == "metal" {
                DeviceChoice::Metal
            } else {
                DeviceChoice::Cpu
            };
            let args = RunArgs {
                cluster: None,
                token_file: None,
                local_partitions: None,
                join_timeout_ms: None,
                partition_budget_bytes: None,
                worker_port: None,
                advertise_addr: None,
                cluster_device: None,
                cluster_mesh: None,
                kernel: KernelPolicyArgs::default(),
                diagnostics: DiagnosticsArgs::default(),
                path: pkg,
                routing: PackageRoutingArgs::default(),
                library: LibraryHomeArgs::default(),
                target: None,
                source: SourcePolicyArgs::default(),
                device: Some(device),
                threads: None,
                partitions: None,
                stream_chunk_bytes: None,
                stats: false,
                stats_file,
                shuffle_seed: None,
                debug: false,
                no_ir_cache: true,
                args: Vec::new(),
            };
            cmd_run(&args);
        }
        "inspect" => {
            cmd_debug_device_kernels(&DeviceKernelsArgs { input: pkg });
        }
        other => panic!("unknown worker mode: {other}"),
    }
}

#[test]
fn virtual_space_cpu_and_metal_match_oracle_and_inspect_msl_ptx() {
    let pkg = parity_package_dir();
    let expected = independent_host_oracle();
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. CPU KIR execution vs independent host oracle.
    let cpu_stats = dir.path().join("cpu-stats.json");
    let cpu = run_worker("cpu", &pkg, Some(&cpu_stats));
    let cpu_stdout = String::from_utf8_lossy(&cpu.stdout);
    let cpu_stderr = String::from_utf8_lossy(&cpu.stderr);
    assert!(
        cpu.status.success(),
        "CPU KIR failed: stdout={cpu_stdout}\nstderr={cpu_stderr}"
    );
    let cpu_lines = program_lines(&cpu_stdout);
    assert_matches_oracle(&cpu_lines, &expected, "cpu-kir");
    assert_kir_only_launches(&cpu_stats, "cranelift", "cpu-kir");

    // 2. Live Apple Metal GPU execution vs independent host oracle (no fallback).
    if cfg!(target_os = "macos") {
        let metal_stats = dir.path().join("metal-stats.json");
        let metal = run_worker("metal", &pkg, Some(&metal_stats));
        let metal_stdout = String::from_utf8_lossy(&metal.stdout);
        let metal_stderr = String::from_utf8_lossy(&metal.stderr);
        if !metal.status.success()
            && (metal_stderr.contains("no metal device")
                || metal_stderr.contains("no `metal` device"))
        {
            eprintln!("[metal-gpu] skipped: no live Metal device available on this host");
        } else {
            assert!(
                metal.status.success(),
                "Metal KIR failed: stdout={metal_stdout}\nstderr={metal_stderr}"
            );
            let metal_lines = program_lines(&metal_stdout);
            assert_matches_oracle(&metal_lines, &expected, "metal-gpu");
            assert_eq!(metal_lines, cpu_lines, "Metal and CPU KIR outputs diverged");
            assert_kir_only_launches(&metal_stats, "metal", "metal-gpu");
        }
    } else {
        eprintln!("[metal-gpu] skipped: non-macOS host");
    }

    // 3. Compilation and source inspection across MSL, PTX, and other KIR targets.
    let inspect = run_worker("inspect", &pkg, None);
    let inspect_stdout = String::from_utf8_lossy(&inspect.stdout);
    let inspect_stderr = String::from_utf8_lossy(&inspect.stderr);
    assert!(
        inspect.status.success(),
        "device-kernels inspect failed: stderr={inspect_stderr}"
    );
    let sections: Vec<&str> = inspect_stdout.split("\nkernel ").collect();
    assert!(
        inspect_stdout.contains("target metal"),
        "expected Metal target emission in inspect output"
    );
    assert!(
        inspect_stdout.contains("target nvptx-sm80"),
        "expected NVPTX PTX target emission in inspect output"
    );
    assert!(
        inspect_stdout.contains("kernel void kir_k0("),
        "expected fill_patches MSL kernel kir_k0"
    );
    assert!(
        inspect_stdout.contains("kernel void kir_k1("),
        "expected nested_row_sums MSL kernel kir_k1"
    );
    assert!(
        inspect_stdout.contains(".visible .entry kir_k0(")
            || inspect_stdout.contains(".entry kir_k0("),
        "expected fill_patches PTX entry kir_k0"
    );
    assert!(
        inspect_stdout.contains(".visible .entry kir_k23_virtual_partials(")
            || inspect_stdout.contains(".entry kir_k23_virtual_partials("),
        "expected large_virtual_sum PTX entry kir_k23_virtual_partials"
    );

    // Check k0 (fill_patches) and k1 (nested_row_sums): single launch, single output buffer,
    // no dummy input buffer, no product-sized scratch.
    let k0_section = sections
        .iter()
        .find(|s| s.starts_with("kernel k0\n") || s.starts_with("k0\n"))
        .expect("k0 inspect section");
    assert!(
        !k0_section.contains("[[buffer(1)]]"),
        "fill_patches (k0) must not bind a dummy input buffer:\n{k0_section}"
    );
    assert!(
        !k0_section.contains("scratch "),
        "fill_patches (k0) must not allocate scratch:\n{k0_section}"
    );

    let k1_section = sections
        .iter()
        .find(|s| s.starts_with("k1\n"))
        .expect("k1 inspect section");
    assert!(
        !k1_section.contains("[[buffer(1)]]"),
        "nested_row_sums (k1) must not bind a dummy input buffer:\n{k1_section}"
    );
    assert!(
        !k1_section.contains("scratch "),
        "nested_row_sums (k1) must not allocate scratch:\n{k1_section}"
    );

    // Check k23 (large_virtual_sum over 1,000,000 points): fused 1D virtual reduction with NO
    // 1,000,000-element source buffer or virtual_terms staging scratch.
    let k23_section = sections
        .iter()
        .find(|s| s.starts_with("k23\n"))
        .expect("k23 inspect section");
    assert!(
        !k23_section.contains("virtual_terms") && !k23_section.contains("virtual_membership"),
        "large_virtual_sum (k23) must stay fused without 1M-element staging buffers:\n{k23_section}"
    );
    assert!(
        k23_section.contains("scratch virtual_partials: i64[1024]"),
        "large_virtual_sum (k23) should allocate only bounded 1024-entry partials scratch:\n{k23_section}"
    );
    assert!(
        !k23_section.contains("call.uni"),
        "large_virtual_sum (k23) PTX must not call host helpers:\n{k23_section}"
    );

    eprintln!(
        "[inspect] total_lines={} kernels_inspected={}",
        inspect_stdout.lines().count(),
        sections.len()
    );
    for (label, section) in [
        ("k0 (fill_patches)", k0_section),
        ("k1 (nested_row_sums)", k1_section),
        ("k23 (large_virtual_sum)", k23_section),
    ] {
        eprintln!("--- {label} (first 80 lines) ---");
        for line in section.lines().take(80) {
            eprintln!("{line}");
        }
    }
}
