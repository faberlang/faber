//! CPU device execution preserves binary64 kernel values across worker and
//! partition shapes (device-limits ruling 1, 2026-10-31).
//!
//! The fixture distinguishes authored binary64 values, inferred integer
//! true-division results (`÷` over `i32` and `i64`), and once-only rounding at
//! an explicitly `f32` destination (ruling 51's store rule must not move).
//! Every CPU lane is compared with the reference route, and the partition
//! coverage counters prove device execution, so a reference fallback cannot
//! certify the result.

use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use std::path::PathBuf;

/// One binary64-preserving kernel over 35 lanes, embedded so this regression
/// does not depend on corpus paths during the corpus consolidation move.
const F64_CPU_SOURCE: &str = r#"
@ kernel
@ public
fn precision(
    tensor<f64, [35]> source,
    tensor<i32, [35]> narrow,
    tensor<i64, [35]> wide,
    mut tensor<f64, [35]> authored,
    mut tensor<f64, [35]> divided32,
    mut tensor<f64, [35]> divided64,
    mut tensor<f32, [35]> rounded
) → void {
    for from source at [i] thread lane let value {
        let f64 shifted ← value + 0.5
        let _ quotient32 ← narrow[[i]] ÷ 2
        let _ quotient64 ← wide[[i]] ÷ 2
        let f32 above ← 1.00000005960464477539062501 + 0.0
        authored[[i]] ← shifted
        divided32[[i]] ← quotient32
        divided64[[i]] ← quotient64
        rounded[[i]] ← above
    }
}

main {
    mut tensor<f64, [35]> source ← tf64[35] {}
    mut tensor<i32, [35]> narrow ← ti32[35] {}
    mut tensor<i64, [35]> wide ← ti64[35] {}
    mut tensor<f64, [35]> authored ← tf64[35] {}
    mut tensor<f64, [35]> divided32 ← tf64[35] {}
    mut tensor<f64, [35]> divided64 ← tf64[35] {}
    mut tensor<f32, [35]> rounded ← tf32[35] {}
    for range 0 ‥ 35 let i {
        source[[i]] ← 16777217.0 + (i ↦ f64)
        narrow[[i]] ← (16777217 + i) ↦ i32
        wide[[i]] ← 33554433 + i
    }
    precision(source, narrow, wide, mut authored, mut divided32, mut divided64, mut rounded)
    for range 0 ‥ 35 let i {
        print authored[[i]]
        print divided32[[i]]
        print divided64[[i]]
        print rounded[[i]]
    }
}
"#;

/// First four printed lanes: binary64 `16777217.5`, the `i32` and `i64` true
/// divisions `8388608.5` and `16777216.5`, and the once-rounded `f32`
/// `1.0000001` (`1 + 2⁻²³`; binary32 storage would print `16777218`-style
/// losses on the first three).
const FIRST_LANES: [&str; 4] = ["16777217.5", "8388608.5", "16777216.5", "1.0000001"];

fn entry_for(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("faber-f64-cpu-{name}-{}", std::process::id()));
    std::fs::create_dir_all(root.join("src")).expect("temp dir");
    let entry = root.join("src").join("main.fab");
    std::fs::write(&entry, F64_CPU_SOURCE).expect("write source");
    entry
}

#[test]
fn f64_cpu_matches_expected_across_worker_and_partition_counts() {
    let entry = entry_for("lanes");
    let mut reference: Option<Vec<String>> = None;

    // Uneven lane counts and more partitions than workers exercise tails
    // without relying on the machine's default parallelism.
    for workers in [1_u32, 2, 4] {
        for partitions in [1_u32, 3, 8] {
            let mut req = request(&entry, ClifTestTarget::Cpu, &[]);
            req.cpu_workers = Some(workers);
            req.partitions = Some(partitions);
            let run = run_package(req);
            assert_eq!(
                run.exit_status, 0,
                "CPU/{workers}/{partitions} binary64 run failed: {}",
                run.stderr
            );
            let receipt = run
                .runtime_receipt
                .as_ref()
                .expect("CPU execution records partition coverage");
            assert_eq!(
                run.stdout_lines.len(),
                140,
                "35 lanes print four values each"
            );
            for (printed, expected) in run.stdout_lines.iter().take(4).zip(FIRST_LANES) {
                assert_eq!(
                    printed, expected,
                    "CPU/{workers}/{partitions} must keep binary64"
                );
            }
            if let Some(ref baseline) = reference {
                assert_eq!(
                    &run.stdout_lines, baseline,
                    "CPU/{workers}/{partitions} must preserve every lane"
                );
            } else {
                reference = Some(run.stdout_lines.clone());
            }
            assert_eq!(receipt.cpu_workers_observed, u64::from(workers));
            assert_eq!(receipt.cpu_partitions_observed, u64::from(partitions));
            assert_eq!(receipt.cpu_logical_calls, 1);
            assert!(receipt.cpu_stage_launches > 0, "no reference fallback");
            assert!(receipt.cpu_completed_chunks > 0, "device work completed");
        }
    }
}
