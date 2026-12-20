#![cfg(feature = "private-tests")]
//! The CPU device launches only through KIR (operator decision 2026-11-20): a kernel KIR does not
//! take is refused by name with its reason, before any launch, instead of running a native body.
//! The device runtime is the CPU's own with an engine that runs nothing: only what the dispatcher
//! asks of it is observed.

use super::session_dispatch_fixture_test::receipt_unit;
use super::*;
use faber_device_runtime::radix_device_core::backend::DeviceClass;
use faber_device_runtime::radix_device_core::policy::BudgetRequest;
use faber_device_runtime::radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use faber_device_runtime::radix_device_cpu::{ClosureEngine, CpuRuntime};
use std::num::{NonZeroU32, NonZeroUsize};

const KA: MirFunctionId = MirFunctionId(1);

fn cpu_session() -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CpuRuntime::new(
        Arc::new(ClosureEngine::new().with_kernel("ka", |_| Ok(()))),
        NonZeroUsize::new(1).expect("one worker"),
    )));
    let opened = registry
        .open_partitioned(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(1 << 20),
            Some(NonZeroU32::new(1).expect("one worker")),
            NonZeroU32::new(1).expect("one partition"),
        )
        .expect("CPU runtime opens");
    DeviceSession::from_opened(opened).expect("session opens")
}

fn host_tensor(values: &[f64], shape: Vec<i64>) -> Value {
    let data = values.iter().map(|v| Value::Float(*v)).collect();
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous(data, shape).expect("tensor"),
    )))
}

/// A dispatcher on a CPU session holding one elementwise kernel, `ka`, that KIR is not given.
fn dispatcher_with_one_kernel() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = TypeTable::new();
    let kernels = vec![receipt_unit(KA, "ka", &mut types)];
    SessionKernelDispatcher::new(cpu_session(), b"ka".to_vec(), kernels, &types)
        .expect("dispatcher")
}

#[test]
fn a_kernel_kir_does_not_take_fails_by_name_on_the_cpu_and_launches_nothing() {
    let dispatcher = dispatcher_with_one_kernel();
    // The run route installs KIR's units on every CPU session; none took `ka`.
    dispatcher
        .borrow_mut()
        .set_kir_units(crate::package::device::KirRowUnits::default());
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor(&[1.0; 4], vec![4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("a kernel without a KIR program is refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(error.arg("kernel"), Some("ka"));
    assert_eq!(error.arg("refusal"), Some("kir_only"));
    assert_eq!(error.arg("device_class"), Some("cpu"));
    assert!(
        error
            .arg("reason")
            .is_some_and(|reason| reason.contains("no KIR recipe took this")),
        "the reason the old-path row carried: {:?}",
        error.arg("reason")
    );
    assert_eq!(error.exit_status(), 65, "capability refusal is EX_DATAERR");
    let receipt = dispatcher.borrow().receipt();
    assert_eq!(receipt.runtime.launch_count, 0, "nothing launched");
    assert!(receipt.launch_log.is_empty());
    assert!(receipt.old_path.is_empty(), "no old-path row: it never ran");
}

#[test]
fn direct_kir_launch_without_stream_keeps_class_selection_refusals() {
    let mut types = TypeTable::new();
    let unit = receipt_unit(KA, "ka", &mut types);
    let dispatcher = dispatcher_with_one_kernel();
    let mut dispatcher = dispatcher.borrow_mut();
    let mut extents = radix_kir::ExtentBindings::new();
    let mut slots = Vec::new();
    let error = dispatcher
        .launch_kir_bound(
            KA,
            &unit,
            &[],
            &[vec![4], vec![1]],
            &[],
            Span::default(),
            &mut extents,
            &mut slots,
        )
        .expect_err("an empty class set must be refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED);
    assert_eq!(error.arg("refusal_class"), Some("impossible"));
    let explicit = dispatcher
        .launch_kir_bound_streamed(
            KA,
            &unit,
            &[],
            &[vec![4], vec![1]],
            &[],
            Span::default(),
            &mut extents,
            &mut slots,
            None,
        )
        .expect_err("an explicit absent plan must also refuse");
    assert_eq!(error.issue, explicit.issue);
    assert_eq!(error.arg("refusal_class"), explicit.arg("refusal_class"));
    assert_eq!(dispatcher.receipt().runtime.launch_count, 0);
}

#[test]
fn a_form_kir_declined_is_the_refusal_reason_on_the_cpu() {
    let dispatcher = dispatcher_with_one_kernel();
    let mut units = crate::package::device::KirRowUnits::default();
    units.not_yet.push((
        "ka".to_owned(),
        "a fused input".to_owned(),
        super::DeviceRefusalClass::NotYet,
    ));
    dispatcher.borrow_mut().set_kir_units(units);
    assert!(
        dispatcher.borrow().refused_kernels().contains_key(&KA),
        "the run is refused at admission with the form KIR named"
    );
    let hook: ResidencyHook = dispatcher.clone();
    let mut args = [host_tensor(&[1.0; 4], vec![4])];
    let error = hook
        .borrow_mut()
        .dispatch(KA, &mut args, Span::default())
        .expect_err("refused");
    assert_eq!(error.issue, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(error.arg("kernel"), Some("ka"));
    assert_eq!(error.arg("reason"), Some("a fused input"));
    assert_eq!(error.arg("refusal"), Some("kir_only"));
    assert_eq!(error.exit_status(), 65, "capability refusal is EX_DATAERR");
    assert_eq!(dispatcher.borrow().receipt().runtime.launch_count, 0);
}

/// A run-time shaped product is a form the GEMV reader declines, and the row it records carries
/// that refusal's class (`not_yet`), which is the class the `device.kir` run-stats rows report.
/// The package-source route through the CLI is the registered toolchain test
/// (`run_stats_test::cpu_kir_only_refusal_writes_no_stats_artifact`); this is its producer-side
/// unit test.
#[cfg(feature = "device-runtime")]
#[test]
fn a_run_time_shaped_product_is_a_not_yet_row_with_its_class_on_the_cpu() {
    use crate::package::device::kir_gemv_units;
    use faber_device_runtime::radix_device_core::discovery::{
        ComputeCapability, DeviceCapabilities, DtypeSurface,
    };
    use radix_kir_lower::device_plan_compiler::LibraryOperation;
    use radix_kir_lower::kernel_plan::{
        MatMulClass, MatMulDims, MatMulPlan, MatMulSharedMemory, OobPaddingPolicy,
        SharedMemoryLayout,
    };
    use radix_mir::abi::{
        MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
        MirKernelResourceRole, MirKernelSignature, MirWorkgroupSize,
    };
    use radix_mir::{MirFunction, MirType};

    let ty = MirType::semantic(radix_types::TypeId(0));
    let resource = |binding, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    // The reader admits the plan before it reads the body: a run-time shaped product is a
    // not-yet form, so the emission's body stays empty.
    let emission = radix_kir_lower::KernelEmission {
        function: MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: Vec::new(),
            return_ty: ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        },
        signature: MirKernelSignature {
            function: MirFunctionId(0),
            input: resource(
                0,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
            ),
            extra_inputs: Vec::new(),
            output: resource(
                2,
                MirKernelResourceRole::Output,
                MirKernelResourceAccess::Write,
            ),
            extra_outputs: Vec::new(),
            accumulation_buffers: Vec::new(),
            builtin_inputs: Vec::new(),
            called_builtins: Vec::new(),
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        types: None,
    };
    let shared = SharedMemoryLayout {
        element_byte_width: 4,
        slot_count: 1,
        buffer_name: "wg".to_owned(),
    };
    let unit = radix_kir_lower::KernelUnit {
        function: MirFunctionId(0),
        entry: "project".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: radix_kir_lower::CollectionKernelPlan::TiledMatMul(MatMulPlan {
            dims: MatMulDims::Runtime {
                class: MatMulClass::Gemv,
            },
            m: 0,
            k: 0,
            n: 0,
            left_layout: radix_mir::MirScalarLayout::F32,
            right_layout: radix_mir::MirScalarLayout::F32,
            tile: 1,
            workgroup_x: 1,
            workgroup_y: 1,
            shared_memory: MatMulSharedMemory {
                shared_a: shared.clone(),
                shared_b: shared,
            },
            barriers: Vec::new(),
            oob_padding: OobPaddingPolicy::ZeroFill,
            batch: 1,
            right_batch: 1,
            right_transposed: false,
            right_view: None,
        }),
        resources: Vec::new(),
        launch: radix_kir_lower::KernelLaunchPlan {
            workgroup: radix_mir::MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: radix_mir::MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: radix_mir::MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    };
    let emissions = std::collections::BTreeMap::from([(unit.entry.clone(), emission)]);
    let printed = kir_gemv_units(
        &[unit],
        &emissions,
        &radix::module::semantic::TypeTable::new(),
        &radix_mir::device::MirDeviceFunctionMetadataMap::default(),
        radix_kir::Determinism::Bounded,
        (
            DeviceClass::Cpu,
            DeviceCapabilities {
                compute_capability: ComputeCapability { major: 0, minor: 0 },
                sm_count: 0,
                dtype_surface: DtypeSurface::empty(),
                max_threads_per_workgroup: 0,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 0,
                unified_memory: false,
            },
        ),
        None,
        &mut crate::package::device::ModuleSink::dry(),
    )
    .expect("the GEMV selection runs");
    assert_eq!(printed.not_yet.len(), 1, "{:?}", printed.not_yet);
    let (named, form, class) = &printed.not_yet[0];
    assert_eq!(named, "project", "the row names the product");
    assert!(
        form.contains("run-time shaped"),
        "the form KIR named: {form}"
    );
    assert_eq!(
        *class,
        super::DeviceRefusalClass::NotYet,
        "the class the stats row reports"
    );
}

/// The AIR-lane VJP package: its generated companion `loss_backward` returns tuple results over
/// tensor parameters, a signature the native-body ABI cannot bind (`parameter N has no binding`).
fn air_lane_vjp() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/air-lane-vjp")
}

/// The CPU image decides admission by KIR ownership, as CUDA does: a kernel the native-body ABI
/// cannot bind is admitted and owned by KIR, and the CPU image binds no kernel of its own.
#[test]
fn a_kernel_the_native_abi_cannot_bind_is_admitted_and_owned_by_kir_on_the_cpu_image() {
    use crate::package::device::image::{DeviceImageBackend, device_image_for_lowered};
    let config = radix::module::driver::Config::default()
        .with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_lowered_package_mir(&config, &air_lane_vjp(), |lowered| {
        let (image, omitted, _) = device_image_for_lowered(lowered, DeviceImageBackend::Cpu, None)
            .map_err(|diagnostics| format!("device image: {diagnostics:?}"))?;
        assert!(omitted.is_empty(), "nothing is omitted: {omitted:?}");
        assert!(!image.kernels.is_empty(), "the kernels are admitted");
        for (_, unit) in &image.kernels {
            assert!(
                image.kir_owned.contains(&unit.entry),
                "`{}` is KIR's: {:?}",
                unit.entry,
                image.kir_owned
            );
            assert!(
                image
                    .cpu
                    .as_ref()
                    .is_some_and(|cpu| !cpu.admits(&unit.entry)),
                "`{}` is bound to no native-body executor",
                unit.entry
            );
        }
        Ok::<(), String>(())
    })
    .expect("the package lowers")
    .expect("the image builds");
}

/// Exercise the dispatcher's zero-initialized scratch with a native CPU KIR stage.
#[cfg(feature = "mir-clif")]
#[test]
fn zero_scratch_is_cleared_between_executing_cpu_kir_calls() {
    use faber_device_runtime::radix_device_core::partition::MemoryBudget;
    use faber_device_runtime::radix_device_core::registry::DeviceRegistry;
    use faber_device_runtime::radix_device_core::registry::DeviceSelection;
    use radix::module::driver::Config;
    use radix_kir::build::expr::{add, group_size_x, group_x, lit_u32, mul, thread_x};
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{KernelTier, Launch, ScalarType, ScratchInit, Size, Target};
    use std::num::NonZeroUsize;

    let dir = tempfile::tempdir().expect("package");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"@ kernel
@ public
fn fill(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let old { out[[i]] ← 1.0 }
}
@ cli "scratch-probe"
main args args { mut tensor<f32, [4]> out ← tf32[4] {} fill(mut out) }
"#,
    )
    .expect("write package");
    let config = Config::default().with_target(radix::module::codegen::Target::MirClif);
    crate::package::mir::with_check_lowered_package_mir(&config, &entry, |lowered| {
        let (image, _, _) = crate::package::device::image::device_image_for_lowered(
            lowered,
            crate::package::device::DeviceImageBackend::Cpu,
            None,
        )
        .expect("CPU image");
        let unit = image.kernels[0].1.clone();
        let cpu = image.cpu.as_ref().expect("CPU image token").clone();
        let target = Target::cranelift();
        let mut program = ProgramBuilder::new("zero_scratch_probe", &target, KernelTier::Default);
        let scratch = program.scratch("counter", ScalarType::U32, Size::lit(1), ScratchInit::Zero);
        let mut kernel = KernelBuilder::new("zero_scratch_probe");
        kernel.lane_domain();
        let index = kernel.bind(add(mul(group_x(), group_size_x()), thread_x()));
        kernel.store(
            scratch.at(index.clone()),
            add(scratch.load(index), lit_u32(1)),
        );
        program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
        let mut sink = crate::package::device::ModuleSink::cpu(cpu.artifact());
        let (record, module) = crate::package::device::kir_target::print_class_into(
            &program.build(),
            &target,
            &mut sink,
            None,
        )
        .expect("compile CPU KIR");
        let mut units = crate::package::device::KirRowUnits::default();
        units.units.insert(
            unit.entry.clone(),
            crate::package::device::kir_target::KirPrinted {
                function: unit.function,
                classes: vec![(record, module)],
            },
        );
        let (modules, table) = sink
            .finish_cpu(&units.units, &units.gather_sites)
            .expect("CPU stages");
        units.modules = modules;
        cpu.install_kir(table).expect("install KIR");
        let engine = crate::package::device::CpuLaneEngine::shared();
        engine.install(&cpu);
        units.cpu_image = Some(cpu);
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(
            faber_device_runtime::radix_device_cpu::CpuRuntime::new(
                engine,
                NonZeroUsize::new(1).unwrap(),
            ),
        ));
        let session = DeviceSession::open(
            &mut registry,
            DeviceSelection::Class(DeviceClass::Cpu),
            MemoryBudget::new(8 << 20),
        )
        .expect("CPU session");
        let dispatcher = SessionKernelDispatcher::with_kir_owned_and_records(
            session,
            image.artifact,
            vec![unit.clone()],
            &image.kir_owned,
            lowered.validated.validation().types.as_table(),
            HashMap::new(),
        )
        .expect("dispatcher");
        let mut dispatcher = dispatcher.borrow_mut();
        dispatcher.set_kir_units(units);
        let classes = dispatcher.kir.get(&unit.entry).expect("KIR class").clone();
        let mut results = Vec::new();
        let mut handles = Vec::new();
        for call in 0..3 {
            if call == 2 {
                // Simulate a prior larger call: even the unused tail of its eight-byte
                // buffer must be cleared for this four-byte scratch declaration.
                let old = dispatcher
                    .kir_scratch
                    .remove(&(classes[0].class_id, 0))
                    .unwrap();
                dispatcher.session.release(old.0).expect("release scratch");
                let grown = dispatcher.session.alloc(8).expect("grow scratch");
                dispatcher
                    .session
                    .write(grown, 0, &[5, 0, 0, 0, 0xff, 0xff, 0xff, 0xff])
                    .expect("dirty scratch");
                dispatcher
                    .kir_scratch
                    .insert((classes[0].class_id, 0), (grown, 8));
            }
            let mut extents = radix_kir::ExtentBindings::default();
            let mut slots = Vec::new();
            dispatcher
                .launch_kir_bound(
                    unit.function,
                    &unit,
                    &classes,
                    &[],
                    &[],
                    Span::default(),
                    &mut extents,
                    &mut slots,
                )
                .expect("execute KIR stage");
            handles.push(slots[0].0);
            let bytes = dispatcher
                .session
                .read(slots[0].0, 0, slots[0].1)
                .expect("read scratch");
            let value = u32::from_le_bytes(bytes[..4].try_into().expect("one word"));
            assert_eq!(value, 1, "call {call} observes a zero counter");
            results.push(value);
            if call == 2 {
                assert_eq!(&bytes[4..], &[0; 4], "the full grown range is cleared");
            }
        }
        assert_eq!(handles[0], handles[1], "the second call reuses scratch");
        assert_eq!(results, [1, 1, 1], "each stage observes a zero counter");
        let receipt = dispatcher.receipt();
        assert_eq!(receipt.kir_stage_launches, 3);
        assert_eq!(receipt.launch_log.len(), 3);
        assert_eq!(dispatcher.kir_launches.get(&unit.entry), Some(&vec![3]));
    })
    .expect("lower package");
}

/// Single-partition CPU streaming routes eligible `SplitLanes` kernels through
/// `stream_lanes` without whole-buffer uploads, preserves exact output across
/// chunks, and materializes a streamed output via one whole upload on a
/// follow-on non-eligible (`fault_record`) call.
#[test]
fn cpu_lane_stream_request_falls_back_and_preserves_output() {
    use crate::package::mir::{
        CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
    };
    use radix::module::{codegen::Target, driver::Config};
    use radix_mir_values::{
        BufferHost,
        dense::{DenseKind, DenseStorage},
    };

    let dir = tempfile::tempdir().expect("package");
    let entry = dir.path().join("main.fab");
    std::fs::write(
        &entry,
        r#"@ public
kernel copy_lanes(tensor<f32, [8192]> src, mut tensor<f32, [8192]> dst) → void {
    for from src at [i] thread lane let v { dst[[i]] ← v + 1.0 }
}
@ kernel
@ public
fn floor_lanes(tensor<f32, [8192]> x, mut tensor<i32, [8192]> oi) → void ⇥ string {
    for from x at [i] thread lane let v { oi[[i]] ← v ↦ i32 via floor }
}
main {
    mut tensor<f32, [8192]> src ← tf32[8192] {}
    mut tensor<f32, [8192]> dst ← tf32[8192] {}
    mut tensor<i32, [8192]> oi ← ti32[8192] {}
    copy_lanes(src, mut dst)
    do {
        floor_lanes(dst, mut oi)
    }
    catch err {
        print err
    }
}
"#,
    )
    .expect("source");
    let config = Config::default().with_target(Target::MirClif);
    for streaming in [false, true] {
        let mut host = BufferHost::default();
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(CpuRuntime::new(
            crate::package::device::CpuLaneEngine::shared(),
            NonZeroUsize::new(1).unwrap(),
        )));
        radix::program::mir::with_interpreted_bound_package_mir(
            &config,
            &entry,
            &mut host,
            &faber_mir_seams(),
            |lowered, validated, _, _| {
                let mut admitted = open_device_session(
                    &entry,
                    radix::program::mir::DeviceSelection::Cpu,
                    &mut registry,
                    CpuDeviceShape::default(),
                )?;
                admitted.stream_chunk_bytes =
                    streaming.then(|| std::num::NonZeroU64::new(4096).unwrap());
                let dispatcher =
                    session_dispatcher(&entry, admitted, lowered, validated)?.dispatcher;
                let copy_fn = dispatcher
                    .borrow()
                    .kernels
                    .iter()
                    .find(|(_, bindings)| {
                        bindings
                            .iter()
                            .any(|binding| binding.unit.entry.contains("copy_lanes"))
                    })
                    .map(|(id, _)| *id)
                    .expect("copy_lanes kernel");
                let floor_fn = dispatcher
                    .borrow()
                    .kernels
                    .iter()
                    .find(|(_, bindings)| {
                        bindings
                            .iter()
                            .any(|binding| binding.unit.entry.contains("floor_lanes"))
                    })
                    .map(|(id, _)| *id)
                    .expect("floor_lanes kernel");
                let tensor = |data| {
                    Value::Tensor(Rc::new(RefCell::new(
                        TensorValue::try_contiguous_typed(DenseStorage::F32(data), vec![8192])
                            .unwrap(),
                    )))
                };
                let mut args = [
                    tensor((0..8192).map(|v| v as f32).collect()),
                    tensor(vec![0.0; 8192]),
                ];
                let hook: ResidencyHook = dispatcher.clone();
                hook.borrow_mut()
                    .dispatch(copy_fn, &mut args, Span::default())
                    .expect("CPU launch");
                let Value::Tensor(output) = &args[1] else {
                    panic!("output tensor")
                };
                let values = output.borrow().logical_values().expect("read output");
                assert_eq!(
                    values,
                    (0..8192)
                        .map(|v| Value::Float(f64::from(v + 1)))
                        .collect::<Vec<_>>()
                );
                let receipt = dispatcher.borrow().receipt();
                if streaming {
                    assert_eq!(receipt.stream.launches, 1, "{:?}", receipt.stream);
                    assert!(receipt.stream.chunks > 1, "{:?}", receipt.stream);
                    assert!(receipt.stream.fallbacks.is_empty(), "{:?}", receipt.stream);
                    assert_eq!(dispatcher.borrow().transfers().uploads, 0);
                    let (token, current) = output
                        .borrow()
                        .device_residency()
                        .expect("streamed output carries residency token");
                    assert!(!current, "streamed output stays host-authoritative");
                    assert!(matches!(
                        dispatcher.borrow().residency.get_resolved(token.0),
                        Some((_, super::Residency::Streamed(_)))
                    ));

                    // Follow-on non-eligible call (`fault_record`) materializes the
                    // streamed output through a single whole upload (`Streamed -> Resident`).
                    let mut floor_args = [
                        args[1].clone(),
                        Value::Tensor(Rc::new(RefCell::new(
                            TensorValue::try_contiguous_typed(
                                DenseStorage::fresh_zeros(DenseKind::I32, 8192),
                                vec![8192],
                            )
                            .unwrap(),
                        ))),
                    ];
                    hook.borrow_mut()
                        .dispatch(floor_fn, &mut floor_args, Span::default())
                        .expect("follow-on fault-declaring launch");
                    let Value::Tensor(floored) = &floor_args[1] else {
                        panic!("floored output tensor")
                    };
                    let floored_values = floored.borrow().logical_values().expect("read floored");
                    assert_eq!(
                        floored_values,
                        (0..8192)
                            .map(|v| Value::Int(i64::from(v + 1)))
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(dispatcher.borrow().transfers().uploads, 1);
                    let (materialized_token, _) = output
                        .borrow()
                        .device_residency()
                        .expect("materialized output carries resident token");
                    assert!(matches!(
                        dispatcher
                            .borrow()
                            .residency
                            .get_resolved(materialized_token.0),
                        Some((_, super::Residency::Resident(_)))
                    ));
                    let after = dispatcher.borrow().receipt();
                    assert!(
                        after
                            .stream
                            .fallbacks
                            .iter()
                            .any(|row| row.reason == "fault_record" && row.calls == 1),
                        "{:?}",
                        after.stream
                    );

                    // Now that `dst` (`args[1]`) is device-current `Resident`, passing it
                    // as a `mut` target disqualifies streaming (`input_device_current`).
                    {
                        let d = dispatcher.borrow();
                        let copy_binding = &d.kernels.get(&copy_fn).expect("copy_lanes binding")[0];
                        assert!(matches!(
                            d.stream_decision(
                                &copy_binding.unit,
                                &copy_binding.kinds,
                                &args,
                                &[],
                                None,
                            ),
                            super::stream_dispatch::StreamDecision::Fallback(
                                super::stream_dispatch::StreamFallback::InputDeviceCurrent
                            )
                        ));
                        // A partial view `mut` target (`offset != 0` or `elements != data.len()`)
                        // must also disqualify streaming so untouched backing elements are safe.
                        let oversized = TensorValue::try_contiguous_typed(
                            DenseStorage::F32(vec![0.0; 16384]),
                            vec![16384],
                        )
                        .unwrap();
                        let partial = oversized.sliced_axis_zero(8192, 16384, 1).unwrap();
                        let partial_args = [
                            args[0].clone(),
                            Value::Tensor(Rc::new(RefCell::new(partial))),
                        ];
                        assert!(matches!(
                            d.stream_decision(
                                &copy_binding.unit,
                                &copy_binding.kinds,
                                &partial_args,
                                &[],
                                None,
                            ),
                            super::stream_dispatch::StreamDecision::Fallback(
                                super::stream_dispatch::StreamFallback::FactsUnproven(_)
                            )
                        ));
                    }
                } else {
                    assert_eq!(receipt.stream.launches, 0);
                    assert_eq!(receipt.stream.chunks, 0);
                    assert!(receipt.stream.fallbacks.is_empty());
                }
                Ok(())
            },
        )
        .expect("package preparation");
    }
}
