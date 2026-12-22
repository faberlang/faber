#![cfg(feature = "private-tests")]
//! The A2 ladder on a physical Metal device (gpu-reset acceptance A2, rung 1).
//!
//! `corpus/device/a2-flood-rungs` carries A2 per-lane kernels (the real
//! `depth_plane`, plus `speed_of` / `clip_dry` helpers copied verbatim) over
//! `tensor<vector<f32, size 4>, [H, W]>` and `tensor<f32, [H, W]>` with A2's real
//! 84-byte align-4 `params.Params` genus. The kernels call kernel helpers (rule 12.7
//! inlining), use scalar `abs` / `maximum` / `sqrt`, read vector lanes and
//! rebuild a `vector<f32, size 4>`. The output must equal what the sequential
//! oracle (`faber run --device cpu`) prints. Rung 3 adds `advance`, a kernel
//! with no lane loop that runs as one lane. Skips without a Metal device.

use super::lane_copy_hw_test::{run_on_metal, try_run_on_metal_receipt};
use crate::package::clif_device::test_support::{
    ClifRuntimeReceipt, ClifTestTarget, request, run_package,
};
use faber_device_runtime::radix_device_core::runtime::RuntimeStats;
use std::path::{Path, PathBuf};

fn device_package(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/device")
        .join(name)
}

fn reduced_grid_source_package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../crates/faber/tests/fixtures/a2-flood-reduced")
}

/// `faber run --device cpu corpus/device/a2-flood-rungs`, captured 2026-10-08.
const RUNG1_ORACLE: [f64; 9] = [
    -2.1,
    9.8,
    6.145_608_4,
    9.95806,
    0.0,
    9.8,
    134.75,
    198.70235,
    142.1,
];

/// Rung 1 agrees with the oracle within the kernel float tolerance
/// (`radix_kir::KERNEL_ATOL` / `KERNEL_RTOL`; `radix-kir`'s charter section
/// "The default tier"): the emitter's `sqrt` and `/`
/// are approximate (`fast::sqrt`, a guarded `fast::divide`), so a result may sit an
/// ulp from the correctly rounded one the CPU oracle prints.
#[test]
fn a2_rung1_per_lane_kernels_match_the_sequential_oracle() {
    let Some((stdout, _)) = run_on_metal(&device_package("a2-flood-rungs"), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout.len(), RUNG1_ORACLE.len(), "one line per result");
    for (index, (line, want)) in stdout.iter().zip(RUNG1_ORACLE).enumerate() {
        let got: f64 = line
            .parse()
            .unwrap_or_else(|_| panic!("result {index}: {line:?} is not a number"));
        assert!(
            (got - want).abs() <= radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * want.abs(),
            "result {index}: metal {got} vs oracle {want}"
        );
    }
}

/// What the A2 stencil case prints on any device that meets its error budget:
/// the number of depth and clock values outside the budget, which is zero. The
/// case judges its own values against an independent binary64 reference
/// (`corpus/device/a2-flood-stencil/src/main.fab` derives the budget), so
/// the output is the same on every device and in both modes.
const STENCIL_VERDICT: [&str; 2] = [
    "a2-flood-stencil depth_outside_budget 0",
    "a2-flood-stencil clock_outside_budget 0",
];

/// Rungs 2 and 3: A2's real stencil kernels (`init_state`, potential, stage1,
/// stage2, `depth_plane` with fetch, `open_ghost`, `geo_at`, recon, hll, minmod,
/// finish and the rest inlined) on Metal give a depth plane after 20 steps, and
/// `advance`, a kernel with no `thread lane` loop that runs as one sequential
/// lane, gives a clock, each within the case's derived error budget of the
/// independent f64 reference.
#[test]
fn a2_rung2_stencil_kernels_and_rung3_advance_meet_their_error_budget() {
    let Some((stdout, _)) = run_on_metal(&device_package("a2-flood-stencil"), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, STENCIL_VERDICT);
}

/// Rung 3 proper: `do all { for ... { advance; potential; stage1; stage2;
/// wave_speed } }` with no host read between steps; the final depth plane and
/// the clock meet the same budget (the loop run prints the same verdict).
///
/// `wave_speed` is a grid reduction whose term calls `speed_of`, which calls
/// `vel` (an early return): the term lowers to its own MIR function (C4-8 U5),
/// the composition pass inlines the helpers inside it, and the Metal emitter
/// emits it as a `static inline` helper called from the reduction's first stage.
#[test]
fn a2_rung3_loop_with_wave_speed_and_advance_meets_its_error_budget() {
    let Some((stdout, _)) = run_on_metal(&device_package("a2-flood-stencil"), &["loop"]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(stdout, STENCIL_VERDICT);
}

/// `faber run --device cpu corpus/device/c4-single-lane`, the sequential oracle
/// (and a numpy recomputation), captured 2026-10-08: a no-loop kernel with a
/// scalar parameter, a `mut tensor<f32, [8]>` read and written in the same
/// body, a fixed `for range 0..3` loop and an if/else, called twice.
#[test]
fn single_lane_kernel_with_read_modify_write_matches_the_sequential_oracle() {
    let Some((stdout, _)) = run_on_metal(&device_package("c4-single-lane"), &[]) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    assert_eq!(
        stdout,
        ["14.5", "18.0", "21.5", "4.0", "7.5", "9.5", "17.5", "28.0"]
    );
}

/// The depth plane of the reduced-grid A2 oracle, from the independent f64
/// JavaScript port (`corpus/acceptance/a2-flood/crosscheck/ref.js`) run on the
/// synthetic 8 x 8 inputs below for 20 steps with a 1.5 h flip and 0.5 h core:
/// `node ref.js <dir> 20 1.5 0.5 ref.f32`, captured 2026-10-08.
const REDUCED_GRID_REFERENCE: [f32; 64] = [
    202.846_9, 52.189_175, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 203.193_54, 52.381_992, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 203.401, 51.074_924, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 204.615_98, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 204.665_65, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 204.497_74, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 203.556_73, 54.432_713, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 202.608_49,
    52.343_388, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// The 2 x 2 geo lattice (lat, lon, gamma, unused per node) of the synthetic
/// inputs: the first nodes of the real `geo.f32`, as `mkgrid.py` copies them.
const REDUCED_GRID_GEO: [f32; 16] = [
    0.659_688_8,
    -1.750_741_5,
    0.115_205_28,
    0.0,
    0.660_252_33,
    -1.744_501_5,
    0.112_245_69,
    0.0,
    0.654_640_26,
    -1.750_038_5,
    0.114_652_35,
    0.0,
    0.655_201_6,
    -1.743_816_4,
    0.111_705_78,
    0.0,
];

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The synthetic grid of `mkgrid.py` for `n` = 8: ocean in the west sloping
/// to -200 m, land rising in the east, a small island.
fn reduced_grid_inputs(dir: &Path, n: usize) {
    let mut elev = Vec::new();
    let mut kinds = Vec::new();
    for y in 0..n {
        for x in 0..n {
            let (xf, yf, nf) = (x as f64, y as f64, n as f64);
            let mut z = if xf < nf * 0.6 {
                -200.0 + 6.0 * xf * (200.0 / nf)
            } else {
                5.0 + 40.0 * (xf - nf * 0.6)
            };
            if (xf - nf * 0.3).powi(2) + (yf - nf * 0.5).powi(2) < 4.0 {
                z = 8.0;
            }
            elev.push(z as f32);
            kinds.push(u8::from(z < 0.0));
        }
    }
    std::fs::write(dir.join("elev.f32"), f32_bytes(&elev)).expect("elev");
    std::fs::write(dir.join("ocean.u8"), &kinds).expect("ocean");
    std::fs::write(dir.join("geo.f32"), f32_bytes(&REDUCED_GRID_GEO)).expect("geo");
    std::fs::write(
        dir.join("terrain.json"),
        format!(
            "{{\"width\":{n},\"height\":{n},\"cell\":2000,\"geo\":{{\"step\":16,\"width\":2,\"height\":2}}}}"
        ),
    )
    .expect("terrain");
}

/// The A2 flood package copied with exactly the three tiny-run constants of
/// `params.fab` rewritten (what `oracle.sh` does): 20 steps, 1.5 h flip,
/// 0.5 h core. `kernels`, `main` and `load` run unmodified.
fn reduced_grid_package(dir: &Path) -> PathBuf {
    let from = reduced_grid_source_package();
    let pkg = dir.join("pkg");
    std::fs::create_dir_all(pkg.join("src")).expect("pkg dir");
    std::fs::copy(from.join("faber.toml"), pkg.join("faber.toml")).expect("manifest");
    for entry in std::fs::read_dir(from.join("src")).expect("src") {
        let path = entry.expect("entry").path();
        let mut text = std::fs::read_to_string(&path).expect("source");
        if path.file_name().is_some_and(|name| name == "params.fab") {
            for (old, new) in [
                ("const signed STEPS = 109185", "const signed STEPS = 20"),
                (
                    "const float FLIP_DURATION_HOURS = 36.0",
                    "const float FLIP_DURATION_HOURS = 1.5",
                ),
                (
                    "const float FLIP_CORE_HOURS = 6.0",
                    "const float FLIP_CORE_HOURS = 0.5",
                ),
            ] {
                assert!(text.contains(old), "pinned constant moved: {old}");
                text = text.replace(old, new);
            }
        }
        std::fs::write(pkg.join("src").join(path.file_name().expect("name")), text)
            .expect("copy source");
    }
    pkg
}

/// The device run's shape, for a failure report: what the run did (launches,
/// submits, blocking waits, device time) and the full depth field it produced.
/// A non-finite cell is a wrong result, so the report carries the raw bit
/// pattern: the value alone cannot tell a stale read from arithmetic overflow.
fn reduced_grid_failure_report(cells: &[f32], stats: RuntimeStats) -> String {
    let field: Vec<String> = cells
        .iter()
        .map(|cell| {
            if cell.is_finite() {
                format!("{cell}")
            } else {
                format!("{} ({:#010x})", cell, cell.to_bits())
            }
        })
        .collect();
    format!(
        "depth field [{}]; device run: {} launches in {} submits, {} blocking waits \
         ({} ms blocked, {} ms device busy, {} buffer allocs, {} releases)",
        field.join(", "),
        stats.gpu_launch_count,
        stats.command_submit_count,
        stats.blocking_wait_count,
        stats.blocking_wait_ns / 1_000_000,
        stats.gpu_busy_ns / 1_000_000,
        stats.buffer_alloc_count,
        stats.buffer_release_count,
    )
}

/// The reduced-grid A2 oracle on Metal (`oracle.sh 8 20 1.5 0.5` with
/// `--device metal`): the real `corpus/acceptance/a2-flood` package, the real
/// 109,185-step constants replaced by 20 steps, synthetic 8 x 8 inputs. The
/// all-cell depth field must match the independent f64 port within A2's
/// 0.01 m bound (recorded max error 2.90e-4 m).
///
/// Repeat independent package runs and compare their raw output bits. A single
/// oracle pass cannot distinguish a fixed arithmetic deviation from a result
/// that changes with GPU scheduling; repetitions keep that distinction in the
/// gate instead of relying on a one-off loaded-studio reproduction.
#[test]
fn a2_reduced_grid_oracle_on_metal_is_within_the_acceptance_bound() {
    const REPETITIONS: usize = 3;
    let mut first_result_bits: Option<Vec<u32>> = None;
    for run in 0..REPETITIONS {
        let scratch = tempfile::tempdir().expect("scratch dir");
        let inputs = scratch.path().join("inputs");
        std::fs::create_dir_all(&inputs).expect("inputs dir");
        reduced_grid_inputs(&inputs, 8);
        let pkg = reduced_grid_package(scratch.path());
        let out = scratch.path().join("depth.f32");
        let args = [
            inputs.to_str().expect("utf8 path"),
            out.to_str().expect("utf8 path"),
        ];
        let Some((_stdout, stats)) = run_on_metal(&pkg, &args) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let bytes = std::fs::read(&out).expect("the program writes the depth field");
        assert_eq!(bytes.len(), 4 * REDUCED_GRID_REFERENCE.len());
        let cells: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes")))
            .collect();
        let report = || format!("run {run}: {}", reduced_grid_failure_report(&cells, stats));
        let mut worst = 0.0_f64;
        for (index, (got, want)) in cells.iter().zip(REDUCED_GRID_REFERENCE).enumerate() {
            assert!(got.is_finite(), "cell {index} is not finite: {}", report());
            worst = worst.max(f64::from((got - want).abs()));
        }
        assert!(
            worst <= 0.01,
            "max abs depth error {worst} m exceeds 0.01 m: {}",
            report()
        );

        let bits: Vec<u32> = cells.iter().map(|cell| cell.to_bits()).collect();
        if let Some(first) = &first_result_bits {
            assert_eq!(
                bits,
                *first,
                "repeated Metal runs produced different depth bits: {}",
                report()
            );
        } else {
            first_result_bits = Some(bits);
        }
    }
}

fn run_reduced_grid_on_metal_shaped(partitions: u32) -> Option<(Vec<u8>, ClifRuntimeReceipt)> {
    let info = faber_device_runtime::radix_device_metal::system_devices()
        .into_iter()
        .next()?;
    faber_device_runtime::radix_device_metal::SystemMetalDriver::open(info.registry_id).ok()?;
    let scratch = tempfile::tempdir().expect("scratch dir");
    let inputs = scratch.path().join("inputs");
    std::fs::create_dir_all(&inputs).expect("inputs dir");
    reduced_grid_inputs(&inputs, 8);
    let pkg = reduced_grid_package(scratch.path());
    let out = scratch.path().join("depth.f32");
    let args = [
        inputs.to_str().expect("utf8 path"),
        out.to_str().expect("utf8 path"),
    ];
    let mut req = request(&pkg, ClifTestTarget::MetalSpan, &args);
    req.partitions = Some(partitions);
    let run = run_package(req);
    assert_eq!(
        run.exit_status, 0,
        "Metal/{partitions} failed: {}",
        run.stderr
    );
    let receipt = run
        .runtime_receipt
        .expect("Metal run emitted runtime receipt");
    Some((std::fs::read(out).expect("depth output"), receipt))
}

#[test]
fn a2_reduced_grid_oracle_on_metal_at_two_partitions_is_within_the_acceptance_bound() {
    let mut first_bits = None;
    for partitions in [1, 2] {
        let Some((bytes, receipt)) = run_reduced_grid_on_metal_shaped(partitions) else {
            eprintln!("no Metal device: skipped");
            return;
        };
        let stats = receipt.to_runtime_stats();
        assert_eq!(bytes.len(), 4 * REDUCED_GRID_REFERENCE.len());
        let cells: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four bytes")))
            .collect();
        let report = || {
            format!(
                "partitions {partitions}: {}",
                reduced_grid_failure_report(&cells, stats.clone())
            )
        };
        for (index, (got, want)) in cells.iter().zip(REDUCED_GRID_REFERENCE).enumerate() {
            assert!(
                got.is_finite() && (got - want).abs() <= 0.01,
                "cell {index}: {got} vs {want}: {}",
                report()
            );
        }
        let bits: Vec<u32> = cells.iter().map(|cell| cell.to_bits()).collect();
        if let Some(first) = &first_bits {
            // GridReduce splits, but CFL uses order-exact max and depth is written per lane.
            assert_eq!(&bits, first, "partitioned depth differs: {}", report());
            assert!(
                receipt
                    .span
                    .as_ref()
                    .is_some_and(|span| span.split_launches > 0),
                "no split launches: {}",
                report()
            );
        } else {
            first_bits = Some(bits);
        }
    }
}

/// The initialization computes wave speed once, and each of the 20 steps
/// computes it again: the step loop is `advance`, `potential` (every
/// `POTENTIAL_EVERY` = 10 steps), `stage1`, `stage2` and `wave_speed`, so the
/// pinned shape is (3 × 20 + 2 + 20) / 20 = 4.1 launches per step. Sampling
/// also performs reductions (their terms capture tensors, so they keep a
/// `_terms` stage), which is why the CFL entry is identified by its invocation
/// count rather than assumed to be the only reduction.
#[test]
fn a2_reduced_grid_wave_speed_is_one_launch_each_step() {
    let scratch = tempfile::tempdir().expect("scratch dir");
    let inputs = scratch.path().join("inputs");
    std::fs::create_dir_all(&inputs).expect("inputs dir");
    reduced_grid_inputs(&inputs, 8);
    let pkg = reduced_grid_package(scratch.path());
    let out = scratch.path().join("depth.f32");
    let args = [
        inputs.to_str().expect("utf8 path"),
        out.to_str().expect("utf8 path"),
    ];
    let Some((_, outcome)) = try_run_on_metal_receipt(&pkg, &args) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let receipt = outcome.expect("a Metal session");
    assert_a2_launch_shape(&receipt.launch_log_entries);
    let bytes = std::fs::read(out).expect("depth output");
    assert_eq!(bytes.len(), 4 * REDUCED_GRID_REFERENCE.len());
    for (chunk, want) in bytes.chunks_exact(4).zip(REDUCED_GRID_REFERENCE) {
        let got = f32::from_le_bytes(chunk.try_into().expect("four bytes"));
        assert!(
            got.is_finite() && (got - want).abs() <= 0.01,
            "depth {got} vs {want}"
        );
    }
}

fn assert_a2_launch_shape(launches: &[String]) {
    let mut counts = std::collections::BTreeMap::new();
    for entry in launches {
        if let Some(id) = entry
            .strip_prefix("kir_k")
            .and_then(|s| s.strip_suffix("_reduce"))
        {
            if !id.is_empty() && id.chars().all(|c| c.is_ascii_digit()) {
                *counts.entry(entry.as_str()).or_insert(0usize) += 1;
            }
        }
    }
    let candidates: Vec<_> = counts.iter().filter(|(_, count)| **count == 21).collect();
    assert_eq!(
        candidates.len(),
        1,
        "expected initialization and 20 CFL reductions: {counts:?}; {launches:?}"
    );
    let prefix = candidates[0]
        .0
        .strip_suffix("_reduce")
        .expect("reduce suffix");
    assert!(
        !launches
            .iter()
            .any(|entry| entry == &format!("{prefix}_terms")
                || entry == &format!("{prefix}_combine")),
        "CFL reduction has extra stages: {launches:?}"
    );
    // The lane kernels of a step are plain `kir_k<id>` entries (no stage
    // suffix). `advance`, `stage1` and `stage2` launch exactly once per step
    // each (20 steps); every other plain kernel (the two `init_state` calls,
    // `potential`, the final `depth_plane`) launches at most twice for the
    // whole run. And nothing launches a partials/combine pair: every reduction
    // in this program is bounded and non-deterministic, so each is one pass
    // (CFL) or a `_terms` stage plus one pass (sampling terms capture
    // tensors). A lane kernel that regains stages or a staged reduction breaks
    // one of these counts.
    let mut plain_counts: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    for entry in launches {
        if entry
            .strip_prefix("kir_k")
            .is_some_and(|rest| rest.chars().all(|c| c.is_ascii_digit()))
        {
            *plain_counts.entry(entry.as_str()).or_insert(0) += 1;
        }
    }
    assert_eq!(
        plain_counts.values().filter(|count| **count == 20).count(),
        3,
        "advance, stage1 and stage2 launch once per step each: {plain_counts:?}"
    );
    for (entry, count) in &plain_counts {
        assert!(
            *count == 20 || *count <= 2,
            "plain kernel {entry} launches {count} times, but a step kernel is 20 \
             and the rest at most init/potential's two: {plain_counts:?}"
        );
    }
    assert!(
        !launches
            .iter()
            .any(|entry| entry.ends_with("_combine") || entry.ends_with("_partials")),
        "no A2 reduction keeps a partials/combine pair on Metal: {launches:?}"
    );
    // Sampling stages must already occur in the initial sample, before the
    // first step kernel. Bound their total invocations as well.
    let first_step = launches
        .iter()
        .position(|entry| plain_counts.get(entry.as_str()) == Some(&20))
        .expect("step kernel");
    let mut other_counts = std::collections::BTreeMap::new();
    for entry in launches {
        if !plain_counts.contains_key(entry.as_str()) && entry.as_str() != *candidates[0].0 {
            *other_counts.entry(entry.as_str()).or_insert(0usize) += 1;
        }
    }
    for (entry, count) in other_counts {
        assert!(
            launches[..first_step]
                .iter()
                .any(|initial| initial == entry),
            "unclassified stage {entry}: {launches:?}"
        );
        assert!(
            count <= 2,
            "unexpected repeated stage {entry}: {count}; {launches:?}"
        );
    }
}

#[test]
fn a2_launch_shape_rejects_extra_step_stages() {
    let mut launches = Vec::new();
    for (entry, count) in [
        ("kir_k0_reduce", 21),
        ("kir_k4_terms", 2),
        ("kir_k4_reduce", 2),
        ("kir_k1", 20),
        ("kir_k2", 20),
        ("kir_k3", 20),
    ] {
        launches.extend(std::iter::repeat_n(entry.to_owned(), count));
    }
    assert_a2_launch_shape(&launches);
    for entry in ["kir_k5_terms", "kir_k5_reduce", "kir_k5_other"] {
        let mut extra = launches.clone();
        extra.extend(std::iter::repeat_n(entry.to_owned(), 20));
        assert!(std::panic::catch_unwind(|| assert_a2_launch_shape(&extra)).is_err());
    }
}
