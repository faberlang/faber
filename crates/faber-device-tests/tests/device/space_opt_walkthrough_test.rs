//! Space Optimization 7.4 (`#3110`): Executable documentation verification
//! and reproducible measured evidence table for `docs/spaces/calibration-walkthrough.md`.
//!
//! Zero embedded Faber source strings or temporary `.fab` files: loads
//! `docs/spaces/calibration.fab`, `docs/spaces/calibration-walkthrough.md`,
//! and `corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab` directly from disk.

#[path = "../support/faber_bin.rs"]
mod faber_bin;

use super::space_opt_hw_test::{extended_dials_plan, make_spec};
use crate::package::device::space_opt_dispatch::{
    SpaceOptDeviceBudgetConfig, SpaceOptInvokeInputs,
};
use faber_device_runtime::device::space_opt_reconcile::{
    SpaceOptCoverageKind, SpaceOptExecutionTier, SpaceOptReconcileConfig,
    SpaceOptRunReconciliation, reconcile_cpu_kir_routes_with_config,
};
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_prep::{
    SpaceOptPrepSource, SpaceOptRowAtom, SpaceOptRowConstAtom, SpaceOptRowResidual,
};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceScratchLimits, MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan, MirDeviceTieBreak,
    MirDeviceUnaryFactor, MirFactorCaptureId, MirLocalId,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn find_faber_bare_bin() -> PathBuf {
    if let Some(explicit) = std::env::var_os("CARGO_BIN_EXE_faber-bare") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return p;
        }
    }
    let exe = std::env::current_exe().expect("current test exe");
    let profile_dir = exe
        .parent()
        .and_then(Path::parent)
        .expect("target/<profile>");
    let candidate = profile_dir.join(format!("faber-bare{}", std::env::consts::EXE_SUFFIX));
    if candidate.is_file() {
        return candidate;
    }
    faber_bin::faber_bin().to_path_buf()
}

fn find_site<'a>(sites: &'a [Value], owner: &str) -> &'a Value {
    sites
        .iter()
        .find(|entry| entry["owner_function"].as_str() == Some(owner))
        .unwrap_or_else(|| panic!("missing space optimization site for `{owner}` in {sites:?}"))
}

#[test]
fn space_opt_7_4_docs_calibration_example_runs_and_inspects_cleanly() {
    let root = repo_root();
    let cal_fab = root.join("docs/spaces/calibration.fab");
    let walkthrough_md = root.join("docs/spaces/calibration-walkthrough.md");
    let corpus_fab = root.join("corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab");

    assert!(cal_fab.is_file(), "missing {}", cal_fab.display());
    assert!(
        walkthrough_md.is_file(),
        "missing {}",
        walkthrough_md.display()
    );
    assert!(corpus_fab.is_file(), "missing {}", corpus_fab.display());

    let faber = find_faber_bare_bin();

    // 1. Type/lint check with --deny W0046.
    let check = Command::new(&faber)
        .args(["check", "--library-home", "native", "--deny", "W0046"])
        .arg(&cal_fab)
        .output()
        .expect("run faber-bare check");
    assert!(
        check.status.success(),
        "check failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );

    // 2. Run on clif-jit normal and --deterministic and verify identical expected outputs.
    let run_norm = Command::new(&faber)
        .args(["run", "--target", "clif-jit"])
        .arg(&cal_fab)
        .output()
        .expect("run faber-bare clif-jit");
    assert!(
        run_norm.status.success(),
        "run failed:\n{}",
        String::from_utf8_lossy(&run_norm.stderr)
    );
    let run_det = Command::new(&faber)
        .args(["run", "--target", "clif-jit", "--deterministic"])
        .arg(&cal_fab)
        .output()
        .expect("run faber-bare clif-jit --deterministic");
    assert!(
        run_det.status.success(),
        "deterministic run failed:\n{}",
        String::from_utf8_lossy(&run_det.stderr)
    );
    assert_eq!(run_norm.stdout, run_det.stdout);

    let stdout = String::from_utf8_lossy(&run_norm.stdout);
    for expected_line in [
        "dials min=1 argmin=(0,3,2) ord=5",
        "dials_hole argmin=(2,3,0) ord=15",
        "extended_dials score=1 argmin=(0,3,2) ord=5",
        "weak_bound score=7 argmin=(0,0,0) ord=0",
        "two_row t1 min=4 argmin=(5,2,3) ord=111",
        "two_row t2 min=4 argmin=(10,3,3) ord=215",
        "declines cubic=0 guarded_div_min=4 argmin=(4,1) ord=4",
    ] {
        assert!(
            stdout.contains(expected_line),
            "missing `{expected_line}` in stdout:\n{stdout}"
        );
    }

    // 3. Run `faber cost` and `faber cost --json` and verify inspection fields.
    let cost_human = Command::new(&faber)
        .arg("cost")
        .arg(&cal_fab)
        .output()
        .expect("run faber-bare cost");
    assert!(
        cost_human.status.success(),
        "cost failed:\n{}",
        String::from_utf8_lossy(&cost_human.stderr)
    );
    let human_str = String::from_utf8_lossy(&cost_human.stdout);
    assert!(
        human_str.contains("\nspace optimizations:\n"),
        "{human_str}"
    );
    assert!(
        human_str.contains(
            "selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)"
        ),
        "{human_str}"
    );
    assert!(!human_str.contains("measured pruning"), "{human_str}");

    let cost_json = Command::new(&faber)
        .args(["cost", "--json"])
        .arg(&cal_fab)
        .output()
        .expect("run faber-bare cost --json");
    assert!(
        cost_json.status.success(),
        "cost --json failed:\n{}",
        String::from_utf8_lossy(&cost_json.stderr)
    );
    let json_raw = String::from_utf8_lossy(&cost_json.stdout);
    let payload: Value = serde_json::from_str(json_raw.trim()).expect("valid JSON from cost");
    let sites = payload["space_optimizations"]
        .as_array()
        .expect("space_optimizations array");
    assert!(!sites.is_empty());

    let dials = find_site(sites, "dials_argmin");
    assert_eq!(
        dials["compile_time"]["extents"],
        serde_json::json!([3, 3, 2])
    );
    assert_eq!(
        dials["compile_time"]["algebraic_legality"]["potential_layout_cells"],
        30
    );

    let has_bounded = sites
        .iter()
        .any(|s| s["compile_time"]["selected_route"].as_str() == Some("bounded"));
    assert!(
        has_bounded,
        "expected at least one bounded site in {sites:?}"
    );

    let cubic = find_site(sites, "cubic_decline_min");
    assert_eq!(cubic["compile_time"]["selected_route"], "direct");
    assert_eq!(
        cubic["compile_time"]["decline_category"],
        "unsupported-higher-order-product"
    );

    for div_owner in ["guarded_div_min", "guarded_div_argmin"] {
        let div_site = find_site(sites, div_owner);
        assert_eq!(div_site["compile_time"]["selected_route"], "direct");
        assert_eq!(
            div_site["compile_time"]["decline_category"],
            "unproven-trap"
        );
    }

    for site in sites {
        assert_eq!(
            site["runtime"]["selectivity"],
            "unmeasured (compile-time inspection; pruning depends on runtime inputs)"
        );
    }

    // 4. Verify walkthrough markdown references exact landed fixtures & real commands cleanly.
    let doc = std::fs::read_to_string(&walkthrough_md).expect("read calibration-walkthrough.md");
    assert!(!doc.trim().is_empty(), "walkthrough doc must be non-empty");
    for required in [
        "docs/spaces/calibration.fab",
        "space-opt-7-3.fab",
        "space-opt-7-4.fab",
        "space-opt-6-8",
        "faber cost docs/spaces/calibration.fab",
        "faber cost --json docs/spaces/calibration.fab",
    ] {
        assert!(
            doc.contains(required),
            "walkthrough doc missing required reference `{required}`"
        );
    }
    let home_prefix = concat!("/", "Users", "/");
    assert!(
        !doc.contains(home_prefix),
        "walkthrough doc must not contain local home paths"
    );
    let reached_routes: BTreeSet<&str> = sites
        .iter()
        .filter_map(|s| s["compile_time"]["selected_route"].as_str())
        .collect();
    println!(
        "space_opt_7_4_docs_calibration: sites={} routes={:?} doc_bytes={}",
        sites.len(),
        reached_routes,
        doc.len()
    );
}

fn weak_bound_extended_dials_plan() -> MirDeviceSpaceFactorPlan {
    let mut plan = extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin);
    plan.proven_score_range = MirDeviceIntRange { lo: 7, hi: 7 };
    plan.proven_intermediate_hull = MirDeviceIntRange { lo: 7, hi: 7 };
    plan.constant = MirDeviceConstantFactor {
        slice: MirDeviceFactorSlice {
            offset_cells: 0,
            len_cells: 1,
            offset_bytes: 0,
            len_bytes: 8,
        },
        terms: vec![MirDeviceFactorTerm::Constant { value: 7 }],
        proven_range: MirDeviceIntRange { lo: 7, hi: 7 },
    };
    plan.unary.clear();
    plan.pairs.clear();
    plan.scratch.logical_cell_count = 1;
    plan.scratch.padded_total_bytes = 8;
    plan
}

fn grid_512_two_row_source() -> SpaceOptPrepSource {
    let (e0, e1, e2) = (16u64, 8u64, 4u64);
    let (u0, u1, u2) = (1u64, 1 + e0, 1 + e0 + e1);
    let (p01, p02, p12) = (u2 + e2, u2 + e2 + e0 * e1, u2 + e2 + e0 * e1 + e0 * e2);
    let total_cells = p12 + e1 * e2;
    let slice = |off: u64, len: u64| MirDeviceFactorSlice {
        offset_cells: off,
        len_cells: len,
        offset_bytes: off * 8,
        len_bytes: len * 8,
    };
    let u_fac = |axis: u32, ext: u64, off: u64, sq: i64, lin: i64| MirDeviceUnaryFactor {
        axis,
        extent: ext,
        slice: slice(off, ext),
        terms: vec![
            MirDeviceFactorTerm::AxisSquare { axis, coeff: sq },
            MirDeviceFactorTerm::AxisLinear { axis, coeff: lin },
        ],
        proven_range: MirDeviceIntRange { lo: -400, hi: 800 },
    };
    let p_fac = |l: u32, r: u32, le: u64, re: u64, off: u64, coeff: i64| MirDevicePairFactor {
        left_axis: l,
        right_axis: r,
        left_extent: le,
        right_extent: re,
        slice: slice(off, le * re),
        terms: vec![MirDeviceFactorTerm::AxisPairProduct {
            left_axis: l,
            right_axis: r,
            coeff,
        }],
        proven_range: MirDeviceIntRange { lo: -400, hi: 400 },
    };
    let plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::ArgMin,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ArgPointCoordinates { rank: 3 },
        ordered_extents: vec![e0, e1, e2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: e0,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: e1,
            },
            MirDeviceAxisDomain::Range {
                start: 0,
                step: 1,
                len: e2,
            },
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: vec![MirDeviceFactorCapture {
            id: MirFactorCaptureId(0),
            term_capture_index: 0,
            param_local: MirLocalId(10),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 1,
                elem_width: MirDeviceIntWidth::I64,
                shape: vec![2],
            },
        }],
        table_cell_width: MirDeviceIntWidth::I64,
        accumulator_width: MirDeviceIntWidth::I64,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange {
            lo: -5000,
            hi: 10000,
        },
        proven_intermediate_hull: MirDeviceIntRange {
            lo: -6000,
            hi: 11000,
        },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1),
            terms: vec![MirDeviceFactorTerm::Constant { value: 0 }],
            proven_range: MirDeviceIntRange { lo: 0, hi: 0 },
        },
        unary: vec![
            u_fac(0, e0, u0, 2, -4),
            u_fac(1, e1, u1, 5, 2),
            u_fac(2, e2, u2, 2, -4),
        ],
        pairs: vec![
            p_fac(0, 1, e0, e1, p01, -2),
            p_fac(0, 2, e0, e2, p02, 4),
            p_fac(1, 2, e1, e2, p12, -2),
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: 8,
            alignment_bytes: 8,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: total_cells,
            padded_total_bytes: total_cells * 8,
        },
    };
    let make_res = |c0, c1, c2| SpaceOptRowResidual {
        weight: None,
        constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
            capture: MirFactorCaptureId(0),
            row_dim: 0,
            coeff: -1,
        }],
        axis_atoms: BTreeMap::from([
            (0, vec![SpaceOptRowAtom::AxisValue { coeff: c0 }]),
            (1, vec![SpaceOptRowAtom::AxisValue { coeff: c1 }]),
            (2, vec![SpaceOptRowAtom::AxisValue { coeff: c2 }]),
        ]),
    };
    SpaceOptPrepSource::RowResiduals {
        plan,
        capture_names: vec!["targets".to_owned()],
        row_extent: 2,
        scalar_constant: 0,
        residuals: vec![make_res(1, 1, 1), make_res(1, -2, 1)],
    }
}

fn tier_label(tier: &SpaceOptExecutionTier) -> &'static str {
    match tier {
        SpaceOptExecutionTier::HostClif => "HostClif",
        SpaceOptExecutionTier::CpuKir => "CpuKir",
        SpaceOptExecutionTier::MetalEmissionOnly => "MetalEmissionOnly",
        SpaceOptExecutionTier::MetalHardware => "MetalHardware",
        SpaceOptExecutionTier::Skipped { .. } => "Skipped",
    }
}

fn print_rec_row(case: &str, route_lbl: &str, rec: &SpaceOptRunReconciliation) {
    let scored = rec
        .measured
        .uniquely_scored_points
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let excl = rec
        .measured
        .certified_exclusions
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let holes = rec
        .measured
        .static_holes
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let score = rec
        .winner_score
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    let ord = rec
        .winner_ordinal
        .map_or_else(|| "-".to_owned(), |v| v.to_string());
    println!(
        "{:<22} {:<20} {:<10} {:>6} {:>4} {:>6} {:>5} {:>5} {:>9} {:>9} {:>8} {:>9} {:>4}/{}",
        case,
        route_lbl,
        tier_label(&rec.tier),
        score,
        ord,
        scored,
        excl,
        holes,
        rec.timings.prep_ns,
        rec.timings.synchronized_search_ns,
        rec.timings.replay_ns,
        rec.measured.peak_scratch_bytes,
        rec.sync_count,
        rec.readback_count,
    );
}

#[test]
fn space_opt_7_4_reproducible_measured_evidence_table() {
    let budget = SpaceOptDeviceBudgetConfig::default();
    let cfg = SpaceOptReconcileConfig::default();

    println!(
        "\n{:<22} {:<20} {:<10} {:>6} {:>4} {:>6} {:>5} {:>5} {:>9} {:>9} {:>8} {:>9} {}",
        "case",
        "route",
        "tier",
        "score",
        "ord",
        "scored",
        "excl",
        "holes",
        "prep_ns",
        "search_ns",
        "replay_ns",
        "scratch_B",
        "sync/rd"
    );

    // 1. Extended Dials ([4, 3, 2] = 24 points, a = 9).
    let ext_spec = make_spec(
        "ext_dials_24",
        SpaceOptPrepSource::FromMirPlan {
            plan: extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let ext_rep = reconcile_cpu_kir_routes_with_config(
        &ext_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_: u64| true),
        &cfg,
    )
    .expect("ExtendedDials reconciliation");
    assert_eq!(ext_rep.direct_host.winner_score, Some(1));
    assert_eq!(ext_rep.direct_host.winner_ordinal, Some(5));
    assert_eq!(
        ext_rep.direct_host.measured.uniquely_scored_points,
        Some(24)
    );
    assert_eq!(ext_rep.direct_host.measured.certified_exclusions, Some(0));
    assert_eq!(
        ext_rep.dense_device.measured.uniquely_scored_points,
        Some(24)
    );
    assert_eq!(ext_rep.dense_device.measured.certified_exclusions, Some(0));
    assert_eq!(ext_rep.bounded_device.winner_score, Some(1));
    assert_eq!(ext_rep.bounded_device.winner_ordinal, Some(5));
    assert_eq!(
        ext_rep.bounded_device.measured.uniquely_scored_points,
        Some(18)
    );
    assert_eq!(
        ext_rep.bounded_device.measured.certified_exclusions,
        Some(6)
    );
    assert_eq!(18 + 6, 24);
    print_rec_row("ext_dials_24", "DirectHost", &ext_rep.direct_host);
    print_rec_row("ext_dials_24", "DenseDevice", &ext_rep.dense_device);
    print_rec_row("ext_dials_24", "BoundedDevice", &ext_rep.bounded_device);

    // 2. Weak-bound Extended Dials ([4, 3, 2] = 24 points, all-equal 7).
    let weak_spec = make_spec(
        "weak_dials_24",
        SpaceOptPrepSource::FromMirPlan {
            plan: weak_bound_extended_dials_plan(),
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );
    let weak_rep = reconcile_cpu_kir_routes_with_config(
        &weak_spec,
        &SpaceOptInvokeInputs::default(),
        &budget,
        Some(|_: u64| true),
        &cfg,
    )
    .expect("Weak-bound ExtendedDials reconciliation");
    assert_eq!(weak_rep.bounded_device.winner_score, Some(7));
    assert_eq!(weak_rep.bounded_device.winner_ordinal, Some(0));
    assert_eq!(
        weak_rep.bounded_device.measured.uniquely_scored_points,
        Some(24)
    );
    assert_eq!(
        weak_rep.bounded_device.measured.certified_exclusions,
        Some(0)
    );
    print_rec_row("weak_dials_24", "DirectHost", &weak_rep.direct_host);
    print_rec_row("weak_dials_24", "DenseDevice", &weak_rep.dense_device);
    print_rec_row("weak_dials_24", "BoundedDevice", &weak_rep.bounded_device);

    // 3. Larger two-row calibration control ([16, 8, 4] = 512 points, RowResiduals).
    let grid_spec = make_spec(
        "two_row_512",
        grid_512_two_row_source(),
        ArgCoords::RowMajor { rank: 3 },
    );
    let target_bytes: Vec<u8> = [2i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let grid_inputs = SpaceOptInvokeInputs::default().with_buffer("targets", &target_bytes);
    let grid_rep = reconcile_cpu_kir_routes_with_config(
        &grid_spec,
        &grid_inputs,
        &budget,
        Some(|_: u64| true),
        &cfg,
    )
    .expect("512-point two-row RowResiduals reconciliation");
    assert_eq!(
        grid_rep.direct_host.measured.uniquely_scored_points,
        Some(512)
    );
    assert_eq!(grid_rep.direct_host.measured.certified_exclusions, Some(0));
    assert_eq!(
        grid_rep.dense_device.measured.uniquely_scored_points,
        Some(512)
    );
    assert_eq!(grid_rep.dense_device.measured.certified_exclusions, Some(0));
    let SpaceOptCoverageKind::ExactSmallDomain(cov) = &grid_rep.bounded_device.coverage else {
        panic!(
            "expected ExactSmallDomain coverage via reconcile_small_domain_coverage, got {:?}",
            grid_rep.bounded_device.coverage
        );
    };
    assert!(cov.uniquely_scored_points < 512, "{cov:?}");
    assert!(cov.certified_exclusions > 0, "{cov:?}");
    assert_eq!(
        cov.uniquely_scored_points + cov.certified_exclusions,
        512,
        "{cov:?}"
    );
    assert_eq!(
        grid_rep.bounded_device.winner_score,
        grid_rep.direct_host.winner_score
    );
    assert_eq!(
        grid_rep.bounded_device.winner_ordinal,
        grid_rep.direct_host.winner_ordinal
    );

    let uninst = grid_rep
        .uninstrumented_bounded
        .as_ref()
        .expect("uninstrumented bounded control");
    assert_eq!(uninst.reconciliation.sync_count, 1);
    assert_eq!(uninst.reconciliation.readback_count, 1);
    assert!(!uninst.reconciliation.instrumentation_enabled);
    assert!(uninst.counter_bytes_overhead > 0);
    assert_eq!(
        grid_rep.bounded_device.measured.peak_scratch_bytes - uninst.allocated_device_bytes,
        uninst.counter_bytes_overhead
    );

    print_rec_row("two_row_512", "DirectHost", &grid_rep.direct_host);
    print_rec_row("two_row_512", "DenseDevice", &grid_rep.dense_device);
    print_rec_row("two_row_512", "BoundedDevice", &grid_rep.bounded_device);
    print_rec_row("two_row_512", "BoundedUninst", &uninst.reconciliation);
    println!(
        "two_row_512 uninstrumented_control: sync={} readback={} uninst_bytes={} inst_bytes={} counter_overhead_bytes={}",
        uninst.reconciliation.sync_count,
        uninst.reconciliation.readback_count,
        uninst.allocated_device_bytes,
        uninst.instrumented_allocated_device_bytes,
        uninst.counter_bytes_overhead
    );
}
