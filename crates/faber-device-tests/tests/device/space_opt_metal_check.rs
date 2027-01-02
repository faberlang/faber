//! Metal MSL structural inspection and optional physical Metal hardware checks
//! for Space Optimization 6.8 (`#3106`).

use super::{extended_dials_plan, make_spec, space_opt_package, uneven_195_plan};
use crate::package::clif_device::test_support::{ClifTestTarget, request, run_package};
use crate::package::test_support::stdout_section_lines;
use faber_device_runtime::device::space_opt_dispatch::*;
use faber_emit_metal::document::emit_msl_programs;
#[cfg(target_os = "macos")]
use radix::module::codegen::Target as CodegenTarget;
#[cfg(target_os = "macos")]
use radix::module::driver::Config;
use radix_kir::Target;
use radix_kir_lower::grid_reduce::ArgCoords;
use radix_kir_lower::space_opt_prep::SpaceOptPrepSource;
#[cfg(target_os = "macos")]
use radix_mir::kernel_entry_name;
use radix_mir::{MirDeviceSpaceExtremumOp, MirDeviceSpaceFactorPlan};
#[cfg(target_os = "macos")]
use std::collections::BTreeMap;
use std::path::Path;

fn extract_kernel_chunks(msl: &str) -> Vec<(&str, &str)> {
    msl.split("kernel void ")
        .skip(1)
        .map(|chunk| {
            let header = chunk.lines().next().unwrap_or("");
            let name = header.split('(').next().unwrap_or("").trim();
            (name, chunk)
        })
        .collect()
}

fn assert_uniform_barriers_and_post_barrier_faults(label: &str, name: &str, body: &str) {
    if let (Some(fault), Some(bar)) = (
        body.find("kir_fault_write"),
        body.rfind("threadgroup_barrier("),
    ) {
        assert!(
            bar < fault,
            "{label} `{name}` fault before barrier:\n{body}"
        );
    }
    for line in body.lines().filter(|l| l.contains("threadgroup_barrier(")) {
        assert!(
            line.starts_with("    threadgroup_barrier("),
            "{label} `{name}` non-uniform barrier: {line:?}\n{body}"
        );
    }
}

fn assert_tie_break_comparison(label: &str, name: &str, body: &str) {
    let has_tie = body
        .lines()
        .any(|line| line.contains("==") && line.contains('<') && line.contains("&&"));
    assert!(
        has_tie,
        "{label} `{name}` missing `==` + `<` ordinal tie-break comparison:\n{body}"
    );
}

pub(super) fn inspect_metal_msl(
    name: &str,
    plan: MirDeviceSpaceFactorPlan,
    suffix_size: u64,
    domain_capacity: u64,
) -> u64 {
    let expected_factor_cells = plan.scratch.logical_cell_count;
    let metal = Target::metal();
    let spec = make_spec(
        name,
        SpaceOptPrepSource::FromMirPlan {
            plan,
            capture_names: Vec::new(),
        },
        ArgCoords::RowMajor { rank: 3 },
    );

    // 1. BoundedTiled single program -> Metal MSL
    let bounded_budget = SpaceOptDeviceBudgetConfig::default();
    let SpaceOptDeviceRoute::BoundedTiled(tile_plan) =
        plan_device_space_opt_route(&spec, &metal, &bounded_budget).expect("metal bounded route")
    else {
        panic!("{name}: expected Metal BoundedTiled");
    };
    let bounded_prog = build_bounded_single_program(&spec, &tile_plan, &metal, &bounded_budget)
        .expect("metal bounded single program");
    for s in &bounded_prog.scratch {
        let len = s.len.literal().expect("literal").expect("bounded len");
        if s.name == "factor_table" {
            assert_eq!(len, expected_factor_cells, "{name}: factor_table len");
        } else {
            assert!(
                len < domain_capacity,
                "{name}: bounded scratch `{}` len={len} >= domain_capacity={domain_capacity}",
                s.name
            );
        }
    }
    let bounded_msl =
        emit_msl_programs(&[(bounded_prog, metal.clone())], false).expect("bounded MSL");
    let bounded_chunks = extract_kernel_chunks(&bounded_msl);

    let prep_chunks: Vec<_> = bounded_chunks
        .iter()
        .filter(|(k, _)| k.ends_with("_prep"))
        .collect();
    let bounds_chunks: Vec<_> = bounded_chunks
        .iter()
        .filter(|(k, _)| k.contains("prefix_bounds"))
        .collect();
    let sp_chunks: Vec<_> = bounded_chunks
        .iter()
        .filter(|(k, _)| k.contains("suffix_partials"))
        .collect();
    let cb_chunks: Vec<_> = bounded_chunks
        .iter()
        .filter(|(k, _)| k.contains("combine"))
        .collect();

    assert!(!prep_chunks.is_empty(), "{name}: missing prep kernel");
    assert!(
        !bounds_chunks.is_empty(),
        "{name}: missing prefix_bounds kernel"
    );
    assert!(
        !sp_chunks.is_empty(),
        "{name}: missing suffix_partials kernel"
    );
    assert!(!cb_chunks.is_empty(), "{name}: missing combine kernel");

    let suffix_lit = format!("{suffix_size}ul");
    let cap_bound_lit = format!("< {domain_capacity}ul");

    for &(kname, sp_body) in &sp_chunks {
        assert!(!sp_body.trim().is_empty(), "{name}: empty `{kname}`");
        let active_pos = sp_body
            .find("active_count[")
            .unwrap_or_else(|| panic!("{name} `{kname}` missing active_count[ read:\n{sp_body}"));
        let for_pos = sp_body
            .find("for (")
            .unwrap_or_else(|| panic!("{name} `{kname}` missing active for loop:\n{sp_body}"));
        let surv_pos = sp_body
            .find("survivor_ids[")
            .unwrap_or_else(|| panic!("{name} `{kname}` missing survivor_ids[ read:\n{sp_body}"));
        assert!(
            active_pos < for_pos && for_pos < surv_pos,
            "{name} `{kname}` must check active_count before loop and read survivor_ids inside:\n{sp_body}"
        );
        assert!(
            sp_body.contains(&suffix_lit),
            "{name} `{kname}` missing suffix_size scaling `{suffix_lit}`:\n{sp_body}"
        );
        assert!(
            !sp_body.contains(&cap_bound_lit),
            "{name} `{kname}` must not loop over full capacity `{cap_bound_lit}`:\n{sp_body}"
        );
        assert!(
            sp_body.contains("factor_table["),
            "{name} `{kname}` missing factor_table[ reads:\n{sp_body}"
        );
        assert!(
            sp_body.contains("threadgroup long") && sp_body.contains("threadgroup ulong"),
            "{name} `{kname}` missing threadgroup long/ulong shared buffers:\n{sp_body}"
        );
        assert_tie_break_comparison(name, kname, sp_body);
        assert!(
            !sp_body.contains("kir_fault_write"),
            "{name} `{kname}` must never fault before barriers:\n{sp_body}"
        );
        assert_uniform_barriers_and_post_barrier_faults(name, kname, sp_body);
    }

    for &(kname, cb_body) in &cb_chunks {
        assert!(!cb_body.trim().is_empty(), "{name}: empty `{kname}`");
        assert!(
            cb_body.contains("long") && cb_body.contains("ulong"),
            "{name} `{kname}` missing signed long/ulong arithmetic:\n{cb_body}"
        );
        if cb_body.contains("threadgroup ") {
            assert!(
                cb_body.contains("threadgroup long")
                    && cb_body.contains("threadgroup ulong")
                    && cb_body.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"),
                "{name} `{kname}` multi-thread combine missing shared long/ulong or barrier:\n{cb_body}"
            );
        }
        assert_tie_break_comparison(name, kname, cb_body);
        assert_uniform_barriers_and_post_barrier_faults(name, kname, cb_body);
    }

    // 2. DenseFactored -> Metal MSL
    let dense_budget = SpaceOptDeviceBudgetConfig {
        route_preference: SpaceOptDeviceRoutePreference::ForceDense,
        ..Default::default()
    };
    let dense_route =
        plan_device_space_opt_route(&spec, &metal, &dense_budget).expect("metal dense");
    assert!(
        matches!(dense_route, SpaceOptDeviceRoute::DenseFactored(_)),
        "{name}: expected DenseFactored"
    );
    let SpaceOptStagedBundle::DenseFactored {
        program: dense_prog,
        ..
    } = build_staged_bundle(&spec, &dense_route, &dense_budget, &metal).expect("dense bundle")
    else {
        unreachable!();
    };
    for s in &dense_prog.scratch {
        let len = s.len.literal().expect("literal").expect("dense len");
        if s.name == "factor_table" {
            assert_eq!(len, expected_factor_cells, "{name}: dense factor_table len");
        } else {
            assert!(
                len < domain_capacity,
                "{name}: dense scratch `{}` len={len} >= domain_capacity={domain_capacity}",
                s.name
            );
        }
    }
    let dense_msl = emit_msl_programs(&[(dense_prog, metal)], false).expect("dense MSL");
    let dense_chunks = extract_kernel_chunks(&dense_msl);
    assert_eq!(
        dense_chunks.len(),
        3,
        "{name}: expected 3 dense kernels (prep, fold, combine), got {:?}",
        dense_chunks.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    assert!(
        dense_chunks.iter().any(|(k, _)| k.ends_with("_prep")),
        "{name}: dense MSL missing prep kernel"
    );
    let (_, dense_fold_body) = dense_chunks[1];
    let (_, dense_combine_body) = dense_chunks[2];
    assert!(
        dense_fold_body.contains("factor_table[")
            && dense_fold_body.contains("threadgroup long")
            && dense_fold_body.contains("threadgroup ulong"),
        "{name}: dense fold missing factor_table[ or threadgroup long/ulong"
    );
    assert_tie_break_comparison(name, dense_chunks[1].0, dense_fold_body);
    assert_tie_break_comparison(name, dense_chunks[2].0, dense_combine_body);
    assert_uniform_barriers_and_post_barrier_faults(name, dense_chunks[1].0, dense_fold_body);
    assert_uniform_barriers_and_post_barrier_faults(name, dense_chunks[2].0, dense_combine_body);

    let &(sp_name, sp_body) = sp_chunks[0];
    let excerpt = sp_body.lines().take(44).collect::<Vec<_>>().join("\n");
    println!(
        "=== Metal MSL inspection ({name}, kernel={sp_name}, bounded_scratch={}B, tile_len={}, total_prefixes={}) ===\nkernel void {excerpt}\n...",
        tile_plan.peak_scratch_bytes, tile_plan.tile_len, tile_plan.total_prefixes
    );
    tile_plan.peak_scratch_bytes
}

pub(super) fn run_metal_msl_and_hardware_suite() {
    let dials_bytes = inspect_metal_msl(
        "dials_ext_metal",
        extended_dials_plan(MirDeviceSpaceExtremumOp::ArgMin),
        6,
        24,
    );
    let uneven_bytes = inspect_metal_msl(
        "uneven_195_metal",
        uneven_195_plan(MirDeviceSpaceExtremumOp::ArgMin),
        15,
        195,
    );
    println!(
        "metal_msl_emission_only = PASS (dials_ext={dials_bytes}B, uneven_195={uneven_bytes}B)"
    );

    let pkg = space_opt_package();
    let expected_stdout = stdout_section_lines(&pkg.join("src/main.fab"));
    let cpu_run = run_package(request(&pkg, ClifTestTarget::Cpu, &[]));
    let cpu_receipt = cpu_run
        .runtime_receipt
        .clone()
        .expect("CPU device run must emit a runtime receipt");
    assert_eq!(cpu_receipt.kir_not_yet_count, 0, "{cpu_receipt:?}");
    assert!(
        !cpu_receipt.kir_launches.is_empty(),
        "CPU device run must launch KIR kernels: {cpu_receipt:?}"
    );
    let cpu_stdout = cpu_run
        .into_stdout_or_err()
        .expect("CPU device run of corpus/device/space-opt-6-8 must succeed");
    assert_eq!(
        cpu_stdout, expected_stdout,
        "CPU device stdout must match +++ text stdout"
    );

    let metal_run = run_package(request(&pkg, ClifTestTarget::Metal, &[]));
    if metal_run.is_no_device() {
        println!("metal_hw_skipped = SKIPPED (no Metal device)");
        return;
    }
    if metal_run.exit_status == 0 {
        let metal_receipt = metal_run
            .runtime_receipt
            .clone()
            .expect("Metal hardware run must emit a runtime receipt");
        assert!(
            metal_receipt.gpu_launch_count > 0,
            "Metal run must record GPU launches: {metal_receipt:?}"
        );
        assert_eq!(metal_receipt.kir_not_yet_count, 0, "{metal_receipt:?}");
        let metal_stdout = metal_run
            .into_stdout_or_err()
            .expect("Metal hardware run stdout");
        assert_eq!(
            metal_stdout, cpu_stdout,
            "Metal hardware stdout must match CPU device stdout line-for-line"
        );
        println!(
            "metal_hw_executed = EXECUTED_PASS ({} stdout lines matched CPU, gpu_launches={})",
            metal_stdout.len(),
            metal_receipt.gpu_launch_count
        );
        return;
    }

    let err = metal_run
        .into_stdout_or_err()
        .expect_err("failed metal run");
    if !err.contains("no executable `faber-emit-metal`") {
        panic!("Metal hardware run of corpus/device/space-opt-6-8 failed: {err}");
    }

    println!("metal_hw_subprocess = SKIPPED (no standalone faber-emit-metal binary in PATH)");
    run_in_process_metal_hardware_check(&pkg);
}

#[cfg(target_os = "macos")]
fn run_in_process_metal_hardware_check(pkg: &Path) {
    use faber_cli::device_cli::mir_session::{
        CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
    };
    use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
    use faber_device_runtime::radix_device_metal::{
        MetalRuntime, SystemMetalDriver, system_devices,
    };
    use radix::module::lexer::Span;
    use radix::program::mir::{DeviceSelection, with_interpreted_bound_package_mir};
    use radix_mir_values::kernel_dispatch::ResidencyHook;
    use radix_mir_values::value::TensorValue;
    use radix_mir_values::{BufferHost, Value};
    use std::cell::RefCell;
    use std::rc::Rc;

    let Some(info) = system_devices().into_iter().next() else {
        println!("metal_hw_skipped = SKIPPED (no Metal device)");
        return;
    };
    let device_name = info.name.clone();
    let Ok(driver) = SystemMetalDriver::open(info.registry_id) else {
        println!("metal_hw_skipped = SKIPPED (Metal device open failed)");
        return;
    };

    faber_cli::emitter_protocol::faber_emitter_api::register(&faber_emit_metal::PLUGIN);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));

    let config = Config::default().with_target(CodegenTarget::MirClif);
    let mut host = BufferHost::default();
    with_interpreted_bound_package_mir(
        &config,
        pkg,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                pkg,
                DeviceSelection::Metal,
                &mut registry,
                CpuDeviceShape::default(),
            )?;
            let built = session_dispatcher(pkg, admitted, lowered, validated)?;
            let dispatcher = built.dispatcher;
            assert!(
                dispatcher.borrow().refused.is_empty(),
                "{:?}",
                dispatcher.borrow().refused
            );

            let kernel_ids: Vec<_> = dispatcher.borrow().kernels.keys().copied().collect();
            let by_name: BTreeMap<String, _> = validated
                .program()
                .functions
                .iter()
                .filter(|f| kernel_ids.contains(&f.id))
                .map(|f| (kernel_entry_name(f, &lowered.interner), f.id))
                .collect();

            let hook: ResidencyHook = dispatcher.clone();
            let expected_scalars = [
                ("dials_min", 1i64),
                ("dials_max", 49),
                ("ext_dials_min", 1),
                ("weak_bound_min", 7),
                ("uneven_min", 2),
                ("uneven_max", 213),
                ("hole_min", 1),
                ("empty_min", -999),
            ];
            for (kname, want) in expected_scalars {
                let fn_id = *by_name.get(kname).unwrap_or_else(|| panic!("missing `{kname}`"));
                let out = hook
                    .borrow_mut()
                    .dispatch(fn_id, &mut [], Span::default())
                    .expect("Metal dispatch");
                assert_eq!(out, Some(Value::Int(want)), "Metal `{kname}` mismatch");
            }

            let expected_points = [
                ("dials_argmin", [0i64, 3, 2]),
                ("dials_argmax", [2, 0, 2]),
                ("ext_dials_argmin", [0, 3, 2]),
                ("weak_bound_argmin", [0, 0, 0]),
                ("uneven_argmin", [3, 2, 1]),
                ("uneven_argmax", [12, 0, 0]),
                ("hole_argmin", [2, 3, 0]),
            ];
            for (kname, want) in expected_points {
                let fn_id = *by_name.get(kname).unwrap_or_else(|| panic!("missing `{kname}`"));
                let out = hook
                    .borrow_mut()
                    .dispatch(fn_id, &mut [], Span::default())
                    .expect("Metal argmin/argmax dispatch");
                assert_eq!(
                    out,
                    Some(Value::Tuple(vec![
                        Value::Int(want[0]),
                        Value::Int(want[1]),
                        Value::Int(want[2]),
                    ])),
                    "Metal `{kname}` point mismatch"
                );
            }

            let empty_argmin_id = *by_name
                .get("empty_argmin")
                .expect("missing `empty_argmin`");
            let empty_out = hook
                .borrow_mut()
                .dispatch(empty_argmin_id, &mut [], Span::default())
                .expect("Metal `empty_argmin` dispatch");
            assert_eq!(
                empty_out,
                Some(Value::Nil),
                "Metal `empty_argmin` must return None"
            );

            let shifted_id = *by_name
                .get("uneven_shifted_min")
                .expect("missing `uneven_shifted_min`");
            let shifted_results: Vec<i64> = [(4i64, 2i64, 0i64), (15i64, 7i64, 18i64)]
                .into_iter()
                .map(|(ta, tb, want)| {
                    let tensor = Value::Tensor(Rc::new(RefCell::new(
                        TensorValue::try_contiguous(
                            vec![Value::Int(ta), Value::Int(tb)],
                            vec![2],
                        )
                        .expect("tensor"),
                    )));
                    let out = hook
                        .borrow_mut()
                        .dispatch(shifted_id, &mut [tensor], Span::default())
                        .expect("Metal `uneven_shifted_min` dispatch");
                    assert_eq!(
                        out,
                        Some(Value::Int(want)),
                        "Metal `uneven_shifted_min` ({ta}, {tb})"
                    );
                    want
                })
                .collect();
            assert_ne!(shifted_results[0], shifted_results[1]);

            let receipt = dispatcher.borrow().receipt();
            assert!(receipt.kir_not_yet.is_empty(), "{:?}", receipt.kir_not_yet);
            assert_eq!(receipt.runtime.cpu_launch_count, 0, "{receipt:?}");
            assert!(receipt.runtime.gpu_launch_count > 0, "{receipt:?}");

            println!(
                "metal_hw_in_process = EXECUTED_PASS (device={device_name}, kernels=18, gpu_launches={}, cpu_launches={})",
                receipt.runtime.gpu_launch_count,
                receipt.runtime.cpu_launch_count
            );
            Ok(())
        },
    )
    .unwrap_or_else(|diags| panic!("Metal session build failed: {diags:?}"));
}

#[cfg(not(target_os = "macos"))]
fn run_in_process_metal_hardware_check(_pkg: &Path) {
    println!("metal_hw_skipped = SKIPPED (non-macOS host)");
}
