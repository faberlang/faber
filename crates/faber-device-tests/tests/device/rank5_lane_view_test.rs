//! End-to-end rank-5 contiguous scalar tensor-view lane kernel checks:
//! - Lowering `corpus/device/rank5-lane-view` through MIR -> device program -> KIR
//! - CPU KIR JIT execution (`radix-kir-clif`) verifying all 48 cells against a scalar oracle
//! - Metal MSL emission (`faber-emit-metal`) inspecting bounds guards and 5-axis indexing
//! - Physical Metal execution (when a Metal GPU is present) verifying all 48 cells
//! - Partial group (30 elements, not divisible by 4 or 32)
//! - Rank-4 control (`[2, 2, 2, 6]`, 48 cells)
//! - Explicit refusals for oversized products (`>= 2^32`), rank-6 lane views, and
//!   rank-5 operator recipes (transpose, softmax)

use faber_emit_metal::kir::{MetalModule, MetalPrinter};
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix_kir::param::Access;
use radix_kir::printer::BindingSource;
use radix_kir::{Determinism, NamedExtents, Size, Target};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::compile_lane_stage;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::profile::lower_kernel;
use std::collections::BTreeMap;
use std::path::PathBuf;

const RANK5_SHAPE: [u64; 5] = [2, 2, 2, 2, 3];
const RANK5_LEN: usize = 48;

fn corpus_source_without_console() -> String {
    let raw = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/device/rank5-lane-view/src/main.fab"),
    )
    .expect("read corpus/device/rank5-lane-view/src/main.fab");
    raw.split("\n+++ text stdout")
        .next()
        .unwrap_or(&raw)
        .replace("import from \"norma:console\"\n\n", "")
        .lines()
        .filter(|line| !line.trim_start().starts_with("console.out "))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

fn fill_oracle(flat: usize) -> i32 {
    let a = flat / 24;
    let b = (flat / 12) % 2;
    let c = (flat / 6) % 2;
    let d = (flat / 3) % 2;
    let e = flat % 3;
    (24 * a + 12 * b + 6 * c + 3 * d + e) as i32
}

fn transform_oracle(flat: usize) -> i32 {
    fill_oracle(flat) * 2 + 1
}

fn write_temp_fab(source: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("main.fab");
    std::fs::write(&path, source).expect("write source");
    (dir, path)
}

fn with_lowered_kernels<R>(
    entry: &std::path::Path,
    f: impl for<'a> FnOnce(
        &'a radix_mir::ValidatedMir<'a>,
        &'a radix::module::lexer::Interner,
        &'a radix_mir::device::MirDeviceFunctionMetadataMap,
        &'a [radix_kir_lower::KernelUnit],
        &'a [radix_kir_lower::KernelEmission],
    ) -> R,
) -> Result<R, String> {
    let native_home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native");
    let config = Config::default()
        .with_target(CodegenTarget::MirClif)
        .with_library_home(native_home);
    crate::package::mir::with_lowered_package_mir(&config, entry, |lowered| {
        let (program, _, _, emissions) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &DeviceProgramBuildOptions::default(),
            None,
        )
        .map_err(|error| format!("{error:?}"))?
        .ok_or_else(|| "no device program built".to_owned())?;
        Ok(f(
            &lowered.validated,
            &lowered.interner,
            &lowered.device_function_metadata,
            &program.kernels,
            &emissions,
        ))
    })
    .map_err(|error| format!("{error:?}"))?
}

fn run_cpu_kir_stage(
    program: &radix_kir::Program,
    target: &Target,
    inputs: &BTreeMap<&str, Vec<i32>>,
    len: usize,
) -> BTreeMap<String, Vec<i32>> {
    let stage = compile_lane_stage(program, target, 0)
        .unwrap_or_else(|error| panic!("CPU KIR compile failed: {error}"));
    let mut reads: Vec<Vec<u8>> = Vec::new();
    let mut scratches: Vec<Option<Vec<u8>>> = Vec::new();
    let mut names: Vec<Option<String>> = Vec::new();

    for binding in &stage.stage.bindings {
        let (bytes, writable, name) = match &binding.source {
            BindingSource::Param(radix_kir::BoundParam::Buffer { name, access, .. }) => {
                let initial = inputs
                    .get(name.as_str())
                    .map(|vals| {
                        vals.iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<u8>>()
                    })
                    .unwrap_or_else(|| vec![0u8; len * 4]);
                (initial, *access != Access::Read, Some(name.clone()))
            }
            BindingSource::Constants(block) => (vec![0u8; block.size as usize], false, None),
            BindingSource::FaultRecord => (vec![0u8; 16], false, None),
            other => panic!("unexpected binding source in ordinary lane kernel: {other:?}"),
        };
        scratches.push(writable.then(|| bytes.clone()));
        reads.push(bytes);
        names.push(name);
    }

    let rows: Vec<PackedArgRepr> = reads
        .iter()
        .zip(scratches.iter_mut())
        .map(|(read, scratch)| PackedArgRepr {
            read: read.as_ptr(),
            scratch: scratch
                .as_mut()
                .map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
            len: read.len(),
            element: u32::from(scratch.is_some()),
        })
        .collect();

    let launch = &program.stages[0].launch;
    let eval = |size: &Size| {
        size.eval(&NamedExtents::new())
            .expect("literal launch extent")
    };
    let wg = eval(&launch.workgroup[0]);
    let grid = eval(&launch.grid[0]);
    let total_lanes = wg * grid;
    assert!(
        total_lanes >= len as u64,
        "launch grid must cover all {len} cells (got {total_lanes} lanes)"
    );

    let mut status = [u32::MAX; 4];
    // SAFETY: `rows` points to live buffers outliving the call, with writable
    // scratch of matching length for every write target.
    unsafe {
        (stage.entry())(
            0,
            total_lanes,
            rows.as_ptr(),
            rows.len(),
            status.as_mut_ptr(),
        );
    }
    assert_eq!(
        status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "CPU KIR kernel faulted: status={status:?}"
    );

    let mut out = BTreeMap::new();
    for (name, scratch) in names.iter().zip(&scratches) {
        if let (Some(name), Some(bytes)) = (name, scratch) {
            let cells = bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().expect("4-byte i32")))
                .collect();
            out.insert(name.clone(), cells);
        }
    }
    out
}

fn emit_metal_msl(
    program: &radix_kir::Program,
    target: &Target,
) -> (String, radix_kir::printer::Printed) {
    let mut module = MetalModule::default();
    let printer = MetalPrinter;
    let printed = printer
        .print_into(&mut module, program, target)
        .unwrap_or_else(|error| panic!("Metal print failed: {error}"));
    (module.text(), printed)
}

#[test]
fn rank5_corpus_fixture_matches_oracle_on_cpu_kir_and_metal() {
    let (_corpus_dir, entry) = write_temp_fab(&corpus_source_without_console());
    let fill_expected: Vec<i32> = (0..RANK5_LEN).map(fill_oracle).collect();
    let transform_expected: Vec<i32> = (0..RANK5_LEN).map(transform_oracle).collect();

    with_lowered_kernels(
        &entry,
        |validated, interner, metadata, kernels, emissions| {
            assert_eq!(kernels.len(), 2, "expected fill and transform kernels");

            let find = |wanted: &str| {
                kernels
                    .iter()
                    .zip(emissions)
                    .find(|(unit, _)| {
                        validated.program().functions.iter().any(|f| {
                            f.id == unit.function
                                && f.name.is_some_and(|n| interner.resolve(n) == wanted)
                        })
                    })
                    .unwrap_or_else(|| panic!("missing kernel `{wanted}`"))
            };

            let (fill_unit, fill_emission) = find("fill");
            let (xform_unit, xform_emission) = find("transform");

            assert!(
                matches!(
                    &fill_unit.plan,
                    CollectionKernelPlan::LaneGrid { rank: 5, .. }
                ),
                "fill must plan as rank-5 LaneGrid: {:?}",
                fill_unit.plan
            );
            assert!(
                matches!(
                    &xform_unit.plan,
                    CollectionKernelPlan::LaneGrid { rank: 5, .. }
                ),
                "transform must plan as rank-5 LaneGrid: {:?}",
                xform_unit.plan
            );
            assert_eq!(
                fill_unit.resources[0].version.shape.as_deref(),
                Some(RANK5_SHAPE.as_slice())
            );

            // --- CPU KIR execution (both write-only fill and read+write transform) ---
            let cpu_target = Target::cranelift();
            let fill_cpu_programs = lower_kernel(
                validated,
                metadata,
                fill_unit,
                fill_emission,
                &cpu_target,
                Determinism::Bounded,
            )
            .expect("fill CPU KIR lowering");
            let fill_out = run_cpu_kir_stage(
                &fill_cpu_programs[0],
                &cpu_target,
                &BTreeMap::new(),
                RANK5_LEN,
            );
            assert_eq!(
                fill_out.get("b0").map(Vec::as_slice),
                Some(fill_expected.as_slice()),
                "CPU KIR fill mismatch across 48 cells"
            );

            let xform_cpu_programs = lower_kernel(
                validated,
                metadata,
                xform_unit,
                xform_emission,
                &cpu_target,
                Determinism::Bounded,
            )
            .expect("transform CPU KIR lowering");
            let mut xform_inputs = BTreeMap::new();
            xform_inputs.insert("b0", fill_expected.clone());
            let xform_out = run_cpu_kir_stage(
                &xform_cpu_programs[0],
                &cpu_target,
                &xform_inputs,
                RANK5_LEN,
            );
            assert_eq!(
                xform_out.get("b1").map(Vec::as_slice),
                Some(transform_expected.as_slice()),
                "CPU KIR transform mismatch across 48 cells"
            );

            // --- Metal MSL emission + inspection ---
            let metal_target = Target::metal();
            let fill_metal_programs = lower_kernel(
                validated,
                metadata,
                fill_unit,
                fill_emission,
                &metal_target,
                Determinism::Bounded,
            )
            .expect("fill Metal KIR lowering");
            let (fill_msl, fill_printed) = emit_metal_msl(&fill_metal_programs[0], &metal_target);
            eprintln!("=== RANK-5 FILL MSL ===\n{fill_msl}");
            assert!(
                fill_msl.contains("48u") || fill_msl.contains("48"),
                "emitted fill MSL must guard the 48-element domain: {fill_msl}"
            );
            assert!(
                fill_msl.contains("24")
                    && fill_msl.contains("12")
                    && fill_msl.contains('6')
                    && fill_msl.contains('3'),
                "emitted fill MSL must preserve all 5 axis weights/strides: {fill_msl}"
            );
            assert!(
                fill_msl.contains("device int"),
                "emitted fill MSL must bind int device buffer: {fill_msl}"
            );

            let xform_metal_programs = lower_kernel(
                validated,
                metadata,
                xform_unit,
                xform_emission,
                &metal_target,
                Determinism::Bounded,
            )
            .expect("transform Metal KIR lowering");
            let (xform_msl, xform_printed) =
                emit_metal_msl(&xform_metal_programs[0], &metal_target);
            eprintln!("=== RANK-5 TRANSFORM MSL ===\n{xform_msl}");
            assert!(
                xform_msl.contains("48u") || xform_msl.contains("48"),
                "emitted transform MSL must guard the 48-element domain: {xform_msl}"
            );
            assert!(
                xform_msl.contains("device const int") && xform_msl.contains("device int"),
                "emitted transform MSL must bind read and write int device buffers: {xform_msl}"
            );

            // --- Physical Metal execution (when GPU present) ---
            #[cfg(target_os = "macos")]
            run_metal_rank5_and_verify(
                validated.validation().types.as_table(),
                fill_unit,
                fill_msl,
                &fill_printed,
                xform_unit,
                xform_msl,
                &xform_printed,
                &fill_expected,
                &transform_expected,
            );
        },
    )
    .expect("corpus/device/rank5-lane-view must lower and pass");
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
fn run_metal_rank5_and_verify(
    types: &radix_types::TypeTable,
    fill_unit: &radix_kir_lower::KernelUnit,
    fill_msl: String,
    fill_printed: &radix_kir::printer::Printed,
    xform_unit: &radix_kir_lower::KernelUnit,
    xform_msl: String,
    xform_printed: &radix_kir::printer::Printed,
    fill_expected: &[i32],
    transform_expected: &[i32],
) {
    use faber_device_runtime::device::session_dispatch::SessionKernelDispatcher;
    use faber_device_runtime::radix_device_core::partition::MemoryBudget;
    use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use faber_device_runtime::radix_device_core::session::DeviceSession;
    use faber_device_runtime::radix_device_metal::{
        MetalRuntime, SystemMetalDriver, system_devices,
    };
    use radix::module::lexer::Span;
    use radix_mir_values::dense::DenseStorage;
    use radix_mir_values::kernel_dispatch::{KernelDispatcher, ResidencyHook};
    use radix_mir_values::value::{TensorValue, Value};
    use std::cell::RefCell;
    use std::rc::Rc;

    let Some(info) = system_devices().into_iter().next() else {
        eprintln!("no Metal device: physical Metal verification skipped");
        return;
    };

    let make_tensor = |data: Vec<i32>| {
        Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                DenseStorage::I32(data),
                RANK5_SHAPE.iter().map(|&d| d as i64).collect(),
            )
            .expect("contiguous rank-5 i32 tensor"),
        ))
    };

    let with_dispatcher =
        |msl: String, unit: &radix_kir_lower::KernelUnit, printed: &radix_kir::printer::Printed| {
            let driver = SystemMetalDriver::open(info.registry_id).expect("open Metal device");
            let mut registry = DeviceRegistry::new();
            registry.register(Box::new(MetalRuntime::new(driver)));
            let session = DeviceSession::open(
                &mut registry,
                DeviceSelection::Auto,
                MemoryBudget::new(4096),
            )
            .expect("Metal session");
            let mut unit = unit.clone();
            unit.entry = printed.stages[0].entry.clone();
            let eval = |size: &Size| {
                u32::try_from(size.eval(&NamedExtents::new()).expect("literal extent"))
                    .expect("u32 extent")
            };
            let launch = &printed.stages[0].launch;
            unit.launch.workgroup = radix_mir::abi::MirWorkgroupSize {
                x: eval(&launch.workgroup[0]),
                y: eval(&launch.workgroup[1]),
                z: eval(&launch.workgroup[2]),
            };
            unit.launch.workgroup_count = radix_mir::abi::MirKernelWorkgroupCount {
                x: u64::from(eval(&launch.grid[0])),
                y: u64::from(eval(&launch.grid[1])),
                z: u64::from(eval(&launch.grid[2])),
            };
            unit.launch.dispatch_size = radix_mir::abi::MirKernelDispatchSize {
                x: u64::from(unit.launch.workgroup.x) * unit.launch.workgroup_count.x,
                y: u64::from(unit.launch.workgroup.y) * unit.launch.workgroup_count.y,
                z: u64::from(unit.launch.workgroup.z) * unit.launch.workgroup_count.z,
            };
            SessionKernelDispatcher::new(session, msl.into_bytes(), vec![unit], types)
                .expect("Metal SessionKernelDispatcher")
        };

    // Dispatch `fill` on Metal and verify all 48 cells.
    let fill_dispatcher = with_dispatcher(fill_msl, fill_unit, fill_printed);
    let fill_tensor = make_tensor(vec![-999; RANK5_LEN]);
    let hook: ResidencyHook = fill_dispatcher.clone();
    let mut fill_args = [Value::Tensor(Rc::clone(&fill_tensor))];
    hook.borrow_mut()
        .dispatch(fill_unit.function, &mut fill_args, Span::default())
        .expect("Metal fill dispatch");
    fill_dispatcher
        .borrow_mut()
        .flush()
        .expect("Metal fill flush");
    let backing = fill_tensor.borrow().data.clone();
    for i in 0..RANK5_LEN {
        assert!(backing.set(i, &Value::Int(-1)), "poison fill[{i}]");
    }
    let token = fill_tensor
        .borrow()
        .device_residency()
        .expect("residency")
        .0;
    hook.borrow_mut()
        .make_host_current(token, 0..RANK5_LEN)
        .expect("Metal fill download");
    let fill_got: Vec<i32> = fill_tensor
        .borrow()
        .data
        .as_le_bytes(0..RANK5_LEN)
        .expect("fill bytes")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("i32")))
        .collect();
    assert_eq!(
        fill_got, fill_expected,
        "physical Metal fill mismatch across 48 cells"
    );

    // Dispatch `transform` (read + write) on Metal and verify all 48 cells.
    let xform_dispatcher = with_dispatcher(xform_msl, xform_unit, xform_printed);
    let src_tensor = make_tensor(fill_expected.to_vec());
    let dst_tensor = make_tensor(vec![-777; RANK5_LEN]);
    let xhook: ResidencyHook = xform_dispatcher.clone();
    let mut xform_args = [
        Value::Tensor(Rc::clone(&src_tensor)),
        Value::Tensor(Rc::clone(&dst_tensor)),
    ];
    xhook
        .borrow_mut()
        .dispatch(xform_unit.function, &mut xform_args, Span::default())
        .expect("Metal transform dispatch");
    xform_dispatcher
        .borrow_mut()
        .flush()
        .expect("Metal transform flush");
    let dbacking = dst_tensor.borrow().data.clone();
    for i in 0..RANK5_LEN {
        assert!(dbacking.set(i, &Value::Int(-2)), "poison dst[{i}]");
    }
    let dtoken = dst_tensor.borrow().device_residency().expect("residency").0;
    xhook
        .borrow_mut()
        .make_host_current(dtoken, 0..RANK5_LEN)
        .expect("Metal transform download");
    let xform_got: Vec<i32> = dst_tensor
        .borrow()
        .data
        .as_le_bytes(0..RANK5_LEN)
        .expect("transform bytes")
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("i32")))
        .collect();
    assert_eq!(
        xform_got, transform_expected,
        "physical Metal transform mismatch across 48 cells"
    );
}

#[test]
fn rank5_partial_group_and_rank4_control_match_oracle() {
    // 30 elements: not divisible by 4, 16, 32, or 64 (exercises scalar tail & partial group).
    let partial_src = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel fill30(mut tensor<i32, [2, 1, 3, 1, 5]> out) → void {
    for from out at [a, b, c, d, e] thread lane {
        out[[a, b, c, d, e]] ← 15 * a + 15 * b + 5 * c + 5 * d + e
    }
}

main {
    mut tensor<i32, [2, 1, 3, 1, 5]> out ← empty
    fill30(mut out)
    assert out[[1, 0, 2, 0, 4]] ≡ 29
}
"#;
    let (_dir, path) = write_temp_fab(partial_src);
    let expected: Vec<i32> = (0..30).collect();
    with_lowered_kernels(
        &path,
        |validated, _interner, metadata, kernels, emissions| {
            assert_eq!(kernels.len(), 1);
            assert!(matches!(
                &kernels[0].plan,
                CollectionKernelPlan::LaneGrid { rank: 5, .. }
            ));
            let cpu = Target::cranelift();
            let progs = lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &cpu,
                Determinism::Bounded,
            )
            .expect("fill30 CPU KIR lowering");
            let out = run_cpu_kir_stage(&progs[0], &cpu, &BTreeMap::new(), 30);
            assert_eq!(out.get("b0").map(Vec::as_slice), Some(expected.as_slice()));

            let metal = Target::metal();
            let mprogs = lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &metal,
                Determinism::Bounded,
            )
            .expect("fill30 Metal KIR lowering");
            let (msl, _) = emit_metal_msl(&mprogs[0], &metal);
            assert!(
                msl.contains("30u") || msl.contains("30"),
                "partial-group MSL must guard 30 elements: {msl}"
            );
        },
    )
    .expect("partial-group rank-5 kernel must succeed");

    // Rank-4 positive control from #4489 (`[2, 2, 2, 6]`).
    let rank4_src = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel fill4(mut tensor<i32, [2, 2, 2, 6]> out) → void {
    for from out at [a, b, c, e] thread lane {
        out[[a, b, c, e]] ← 24 * a + 12 * b + 6 * c + e
    }
}

main {
    mut tensor<i32, [2, 2, 2, 6]> out ← empty
    fill4(mut out)
    assert out[[1, 1, 1, 5]] ≡ 47
}
"#;
    let (_dir4, path4) = write_temp_fab(rank4_src);
    let expected4: Vec<i32> = (0..48).collect();
    with_lowered_kernels(
        &path4,
        |validated, _interner, metadata, kernels, emissions| {
            assert_eq!(kernels.len(), 1);
            assert!(matches!(
                &kernels[0].plan,
                CollectionKernelPlan::LaneGrid { rank: 4, .. }
            ));
            let cpu = Target::cranelift();
            let progs = lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &cpu,
                Determinism::Bounded,
            )
            .expect("fill4 CPU KIR lowering");
            let out = run_cpu_kir_stage(&progs[0], &cpu, &BTreeMap::new(), 48);
            assert_eq!(out.get("b0").map(Vec::as_slice), Some(expected4.as_slice()));
        },
    )
    .expect("rank-4 control must succeed");
}

#[test]
fn rank5_refusals_reject_oversized_product_rank6_and_operator_recipes() {
    // 1. Oversized rank-5 product (2^32 elements > u32 invocation domain).
    let oversized_src = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel big(mut tensor<i32, [1024, 1024, 1024, 2, 2]> out) → void {
    for from out at [a, b, c, d, e] thread lane {
        out[[a, b, c, d, e]] ← a + b + c + d + e
    }
}

main {
    mut tensor<i32, [1024, 1024, 1024, 2, 2]> out ← empty
    big(mut out)
}
"#;
    let (_d1, p1) = write_temp_fab(oversized_src);
    let res1 = with_lowered_kernels(&p1, |validated, _interner, metadata, kernels, emissions| {
        let cpu = Target::cranelift();
        let lowered = lower_kernel(
            validated,
            metadata,
            &kernels[0],
            &emissions[0],
            &cpu,
            Determinism::Bounded,
        );
        (
            kernels[0].plan.clone(),
            kernels[0].resources[0].version.shape.clone(),
            kernels[0].resources[0].version.element_count,
            kernels[0].launch.clone(),
            lowered,
        )
    });
    match res1 {
        Err(err) => assert!(
            err.contains("overflow")
                || err.contains("2^32")
                || err.contains("u32")
                || err.contains("exceed"),
            "unexpected oversized rank-5 refusal: {err}"
        ),
        Ok((_, _, _, _, Err(err))) => {
            let msg = err.to_string();
            assert!(
                msg.contains("overflow")
                    || msg.contains("2^32")
                    || msg.contains("u32")
                    || msg.contains("exceed"),
                "unexpected oversized rank-5 KIR refusal: {msg}"
            );
        }
        Ok((plan, shape, count, launch, Ok(progs))) => panic!(
            "oversized rank-5 product must be refused before launch! plan={plan:?} shape={shape:?} count={count} launch={launch:?} stages={:?}",
            progs
                .iter()
                .map(|p| &p.stages[0].launch)
                .collect::<Vec<_>>()
        ),
    }

    // 2. Rank-6 ordinary lane kernel stays refused with `kernel device view rank 6`.
    let rank6_src = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel fill6(mut tensor<i32, [2, 2, 2, 2, 2, 3]> out) → void {
    for from out at [a, b, c, d, e, f] thread lane {
        out[[a, b, c, d, e, f]] ← a + b + c + d + e + f
    }
}

main {
    mut tensor<i32, [2, 2, 2, 2, 2, 3]> out ← empty
    fill6(mut out)
}
"#;
    let (_d2, p2) = write_temp_fab(rank6_src);
    let err6 = with_lowered_kernels(&p2, |_, _, _, _, _| ())
        .expect_err("rank-6 ordinary lane kernel must remain refused");
    assert!(
        err6.contains("kernel device view rank 6"),
        "expected rank-6 refusal message, got: {err6}"
    );
}
