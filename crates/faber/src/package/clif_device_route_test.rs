//! Regression coverage for explicit Cranelift device admission.

use super::*;
#[cfg(target_os = "macos")]
use radix_device_core::backend::{DeviceBackend, DeviceClass};
#[cfg(target_os = "macos")]
use radix_device_core::registry::DeviceRegistry;
// The Metal runtime is a macOS-only optional dependency; the fake-driver tests below
// and the CPU JIT coverage stay available on every target.
#[cfg(target_os = "macos")]
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};

#[test]
fn tensor_sum_axis_rows_bridge_computes_both_axes_in_f32() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-sum-axis-bridge"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = tensor_value_kind(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
                .into_iter()
                .map(Value::Float)
                .collect(),
            Some(DenseKind::F32),
            vec![2, 3],
            Span::default(),
        )
        .expect("f32 matrix");
        let source = with_bridge(arena, |state| {
            let Value::Tensor(source) = source else {
                panic!("tensor carrier")
            };
            tensor_handle(state, &source)
        });
        // SAFETY: the registered source and result kind are valid for this live arena.
        let columns = unsafe {
            super::tensor_rows::tensor_rows(
                arena,
                source,
                9,
                0,
                0.0,
                0,
                abi::device::DENSE_KIND_F32,
            )
        };
        with_bridge(arena, |state| {
            let columns = lookup_tensor(arena, state, columns);
            assert_eq!(columns.borrow().shape, [3]);
            assert_eq!(columns.borrow().data.kind(), Some(DenseKind::F32));
            assert_eq!(
                columns.borrow().logical_values().expect("column sums"),
                [5.0, 7.0, 9.0].map(Value::Float)
            );
        });
        // SAFETY: the same registered source and result kind are valid for this live arena.
        let rows = unsafe {
            super::tensor_rows::tensor_rows(
                arena,
                source,
                9,
                1,
                0.0,
                0,
                abi::device::DENSE_KIND_F32,
            )
        };
        with_bridge(arena, |state| {
            let rows = lookup_tensor(arena, state, rows);
            assert_eq!(rows.borrow().shape, [2]);
            assert_eq!(rows.borrow().data.kind(), Some(DenseKind::F32));
            assert_eq!(
                rows.borrow().logical_values().expect("row sums"),
                [6.0, 15.0].map(Value::Float)
            );
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the C ABI and retains no arena pointers.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[cfg(target_os = "macos")]
#[test]
fn explicit_clif_jit_route_admits_a_non_cpu_device_and_names_an_unavailable_one() {
    let driver = FakeMetalDriver::with_devices(vec![MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
    }]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));
    let admitted = open_selected_device_session_from_registry(
        Path::new("explicit-metal.fab"),
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut registry,
    )
    .expect("the explicit JIT route admits the selected Metal runtime");
    assert_eq!(
        admitted.device.0,
        DeviceClass::Backend(DeviceBackend::Metal)
    );
    assert!(
        admitted
            .receipt
            .starts_with("device: selected backend `metal`")
    );

    let mut unavailable = DeviceRegistry::new();
    let diagnostic = match open_selected_device_session_from_registry(
        Path::new("explicit-metal.fab"),
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut unavailable,
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("an unavailable explicit device must fail closed"),
    };
    assert_eq!(
        diagnostic[0].diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceUnavailable)
    );
    assert!(
        diagnostic[0]
            .args
            .iter()
            .any(|arg| { arg.name == "device_class" && arg.value == "metal" })
    );
}

/// The JIT route reports the sources its image carries, so stats rows keep the origin
/// function rather than only the per-build entry ID.
#[test]
fn jit_device_stats_report_image_entry_sources() {
    let receipt = crate::package::device::DispatcherReceipt {
        runtime: Default::default(),
        transfers: Default::default(),
        transfer_timing: Default::default(),
        peak_host_transfer_staging_bytes: 0,
        host_transfer_memory_scope: Default::default(),
        host_fresh_output_bytes: 0,
        launch_log: Vec::new(),
        host_encode_ns: 0,
        launch_plan_ns: 0,
        launch_submit_ns: 0,
        host_blocked_ns: 0,
        driver_module_load_ns: 0,
        span_avoidable: Vec::new(),
        kir_launches: Vec::new(),
        kir_not_yet: Vec::new(),
        kir_stage_launches: 0,
        old_path: Vec::new(),
        stream: Default::default(),
    };
    let phases = JitBuildPhases {
        image_entry_sources: [("k17".to_owned(), "integra".to_owned())]
            .into_iter()
            .collect(),
        ..JitBuildPhases::default()
    };
    let reported = Rc::new(RefCell::new(None));
    let reporter: JitStatsReporter = {
        let reported = Rc::clone(&reported);
        Rc::new(move |receipt, _, _| *reported.borrow_mut() = Some(receipt))
    };
    emit_jit_device_stats(&reporter, &receipt, None, 0, &phases);
    let reported = reported.borrow().clone().expect("reported receipt");
    assert_eq!(
        reported.image_entry_sources.get("k17").map(String::as_str),
        Some("integra")
    );
}

#[test]
fn record_tensor_field_store_writes_back_owned_rows() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        use radix::module::lexer::{Interner, Span};
        use radix_mir::{
            MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
            MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
        };
        use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

        let mut types = TypeTable::new();
        let integer16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
        let integer8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
        let four = types.intern_index(IndexExpr::Literal(4));
        let array = types.bounded_array(integer8, four);
        let def = DefId(9812);
        let record_ty = types.intern(Type::Struct(def));
        let two = types.intern_index(IndexExpr::Literal(2));
        let tensor_type = types.intern(Type::Tensor(record_ty, two));
        let void = types.primitive(Primitive::Void);
        let mut interner = Interner::new();
        let n = interner.intern("n");
        let values = interner.intern("values");
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            handroll::FxHashMap::from_iter([
                (n, MirType::semantic(integer16)),
                (values, MirType::semantic(array)),
            ]),
        );
        context.struct_field_order.insert(def, vec![n, values]);
        let function = MirFunctionId(0);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: function,
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(tensor_type),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: MirType::semantic(void),
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let validated = ValidatedMir::new(program, context).expect("valid record tensor MIR");
        let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
        assert!(
            record_layouts.contains_key(&record_ty),
            "record layout metadata was not resolved"
        );
        assert!(
            record_cells.contains_key(&def),
            "record cell schema was not resolved"
        );
        install_host_tensors(
            Vec::new(),
            PathBuf::from("record-tensor-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        BRIDGE.with(|bridge| {
            let mut bridge = bridge.borrow_mut();
            let state = bridge.as_mut().expect("bridge installed");
            state.value_specs.record_layouts = record_layouts;
            state.value_specs.record_cells = record_cells;
        });

        let bytes = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row0 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row1 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            for byte in [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7, 8] {
                push_cell(arena, bytes, abi::TAG_INT as i32, byte);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            push_cell(arena, row0, abi::TAG_INT as i32, 0);
            push_cell(arena, row1, abi::TAG_INT as i32, 1);
            let tensor = tensor_from_record_bytes(arena, bytes, shape, i64::from(record_ty.0));
            assert_ne!(tensor, 0);
            let record_handle = tensor_get(arena, tensor, row1);
            let record = record_handle as *mut faber_rt_clif::Record;
            let name = text_cell(b"n") as *const u8;
            faber_rt_clif::__faber_clif_v1_record_set(
                arena,
                record,
                0,
                name,
                abi::TAG_INT as i32,
                99,
            );
            tensor_set(arena, tensor, row1, abi::TAG_STRUCT as i32, record_handle);
            let updated = tensor_get(arena, tensor, row1) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, updated, 0),
                99
            );
            let array_bits = faber_rt_clif::__faber_clif_v1_record_get(arena, updated, 1);
            let array_values = list_cells(arena, array_bits as *mut List)
                .into_iter()
                .map(|(_, bits)| bits)
                .collect::<Vec<_>>();
            assert_eq!(array_values, [5, 6, 7, 8]);
            let untouched = tensor_get(arena, tensor, row0) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, untouched, 0),
                1
            );

            let short = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for byte in [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7] {
                push_cell(arena, short, abi::TAG_INT as i32, byte);
            }
            assert_eq!(
                tensor_from_record_bytes(arena, short, shape, i64::from(record_ty.0)),
                0
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn record_tensor_with_f16_field_roundtrips_binary32_cell() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        use radix::module::lexer::{Interner, Span};
        use radix_mir::{
            MirBlock, MirBlockId, MirFunction, MirFunctionId, MirLocalId, MirParam, MirParamMode,
            MirProgram, MirTerminator, MirTerminatorKind, MirValidationContext, ValidatedMir,
        };
        use radix_types::{DefId, IndexExpr, NumericWidth, Primitive, Type, TypeTable};

        let mut types = TypeTable::new();
        let fractus16 = types.sized_numeric(Primitive::Float, NumericWidth::F16);
        let integer16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
        let def = DefId(9813);
        let record_ty = types.intern(Type::Struct(def));
        let two = types.intern_index(IndexExpr::Literal(2));
        let tensor_type = types.intern(Type::Tensor(record_ty, two));
        let void = types.primitive(Primitive::Void);
        let mut interner = Interner::new();
        let scale = interner.intern("scale");
        let n = interner.intern("n");
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            handroll::FxHashMap::from_iter([
                (scale, MirType::semantic(fractus16)),
                (n, MirType::semantic(integer16)),
            ]),
        );
        context.struct_field_order.insert(def, vec![scale, n]);
        let function = MirFunctionId(0);
        let program = MirProgram {
            functions: vec![MirFunction {
                id: function,
                source: None,
                name: None,
                params: vec![MirParam {
                    local: MirLocalId(0),
                    name: None,
                    ty: MirType::semantic(tensor_type),
                    mode: MirParamMode::Owned,
                    span: Span::default(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: MirType::semantic(void),
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let validated = ValidatedMir::new(program, context).expect("valid record tensor MIR");
        let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
        assert!(
            record_layouts.contains_key(&record_ty),
            "f16-field record layout was dropped"
        );
        assert!(
            record_cells
                .get(&def)
                .is_some_and(|spec| matches!(spec.fields[0].2, FieldCell::Scalar(tag) if tag == abi::TAG_FLOAT32 as i32)),
            "f16 fields use the binary32 host cell carrier"
        );
        install_host_tensors(
            Vec::new(),
            PathBuf::from("record-tensor-f16-field-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        BRIDGE.with(|bridge| {
            let mut bridge = bridge.borrow_mut();
            let state = bridge.as_mut().expect("bridge installed");
            state.value_specs.record_layouts = record_layouts;
            state.value_specs.record_cells = record_cells;
        });
        // Packed rows of { scale: f16, n: i16 }: 0x3C00 = 1.0, 0x4000 = 2.0.
        let bytes = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            for byte in [0x00, 0x3C, 7, 0, 0x00, 0x40, 9, 0] {
                push_cell(arena, bytes, abi::TAG_INT as i32, byte);
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            let tensor = tensor_from_record_bytes(arena, bytes, shape, i64::from(record_ty.0));
            assert_ne!(tensor, 0, "record layout must decode raw rows");
            let index = faber_rt_clif::__faber_clif_v1_list_new(arena);
            push_cell(arena, index, abi::TAG_INT as i32, 1);
            let record_handle = tensor_get(arena, tensor, index);
            let record = record_handle as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, record, 0),
                i64::from_ne_bytes(2.0_f64.to_bits().to_ne_bytes())
            );
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, record, 1),
                9
            );
            faber_rt_clif::__faber_clif_v1_record_set(
                arena,
                record,
                0,
                text_cell(b"scale") as *const u8,
                abi::TAG_FLOAT32 as i32,
                i64::from_ne_bytes(3.5_f64.to_bits().to_ne_bytes()),
            );
            tensor_set(arena, tensor, index, abi::TAG_STRUCT as i32, record_handle);
            let roundtripped = tensor_get(arena, tensor, index) as *mut faber_rt_clif::Record;
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, roundtripped, 0),
                i64::from_ne_bytes(3.5_f64.to_bits().to_ne_bytes())
            );
            assert_eq!(
                faber_rt_clif::__faber_clif_v1_record_get(arena, roundtripped, 1),
                9
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn clif_jit_runs_f16_kernel_gemv_on_cpu_without_refusal() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let input = root.join("corpus/behavior/device-f16/f16-kernel-gemv/main.fab");
    let mut host = radix_mir_values::BufferHost::default();
    let status = radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        &radix::module::driver::Config::default(),
        &input,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, _exit_code, _host, _| {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let admitted = open_selected_device_session(
                &input,
                DeviceSelection::Cpu,
                CpuDeviceShape::default(),
            )
            .expect("cpu device session");
            let dispatcher =
                crate::package::mir::session_dispatcher(&input, admitted, lowered, validated)
                    .expect("session dispatcher");
            let targets = dispatcher
                .dispatcher
                .borrow()
                .dispatch_targets()
                .into_iter()
                .collect::<handroll::FxHashSet<_>>();
            let declined = dispatcher
                .dispatcher
                .borrow()
                .declined()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let prelaunch_checks = dispatcher
                .dispatcher
                .borrow()
                .prelaunch_checks_map()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let mut symbols = faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let device_route = radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: targets.clone(),
                prelaunch_checks,
                declined,
            };
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route)
                    .expect("f16 host+kernel program must not be declined by CLIF-JIT");
            let specs = build_dispatch_value_specs(validated, interner, &targets);
            install(
                Rc::clone(&dispatcher.dispatcher),
                Vec::new(),
                false,
                input.clone(),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                None,
                specs,
                JitBuildPhases::default(),
            );
            let status = unsafe { faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            Ok(status)
        },
    )
    .expect("f16-kernel-gemv package execution");
    assert_eq!(status, 0);
}

/// Run one size-generic reduction case through the clif-jit host half and the CPU
/// device session, and return the host entry status without a reference fallback.
fn run_size_generic_reduction_on_cpu(input: &Path) -> i32 {
    let mut host = radix_mir_values::BufferHost::default();
    radix::program::mir::with_interpreted_bound_package_mir_with_timing(
        &radix::module::driver::Config::default(),
        input,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, _exit_code, _host, _| {
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let admitted = open_selected_device_session(
                input,
                DeviceSelection::Cpu,
                CpuDeviceShape::default(),
            )
            .expect("cpu device session");
            let dispatcher =
                crate::package::mir::session_dispatcher(input, admitted, lowered, validated)
                    .expect("session dispatcher");
            let targets = dispatcher
                .dispatcher
                .borrow()
                .dispatch_targets()
                .into_iter()
                .collect::<handroll::FxHashSet<_>>();
            let declined = dispatcher
                .dispatcher
                .borrow()
                .declined()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let prelaunch_checks = dispatcher
                .dispatcher
                .borrow()
                .prelaunch_checks_map()
                .into_iter()
                .collect::<handroll::FxHashMap<_, _>>();
            let mut symbols = faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let device_route = radix_mir_clif::capability::DeviceRoute {
                dispatch_targets: targets.clone(),
                prelaunch_checks,
                declined,
            };
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route)
                    .expect("the reduction host+kernel program is emitted");
            let specs = build_dispatch_value_specs(validated, interner, &targets);
            install(
                Rc::clone(&dispatcher.dispatcher),
                Vec::new(),
                false,
                input.to_path_buf(),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::Normal,
                    pack: None,
                },
                None,
                specs,
                JitBuildPhases::default(),
            );
            let status = unsafe { faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
            Ok(status)
        },
    )
    .expect("size-generic reduction package execution")
}

/// Re-run `test` in a child process and compare its captured program stdout with the case's
/// unchanged `+++ text stdout` section.
fn assert_reduction_stdout(test: &str, input: &Path) {
    const CHILD: &str = "FABER_SIZE_GENERIC_REDUCTION_CHILD";
    const BEGIN: &str = "FABER_REDUCTION_PROGRAM_STDOUT_BEGIN";
    const END: &str = "FABER_REDUCTION_PROGRAM_STDOUT_END";
    if std::env::var_os(CHILD).is_some() {
        use std::io::Write;
        println!("{BEGIN}");
        std::io::stdout().flush().expect("flush stdout marker");
        let status = run_size_generic_reduction_on_cpu(input);
        std::io::stdout().flush().expect("flush program stdout");
        println!("{END}");
        assert_eq!(status, 0);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::{test}",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run size-generic reduction child");
    assert!(output.status.success(), "child run failed: {output:?}");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    let program_stdout = stdout
        .split_once(&format!("{BEGIN}\n"))
        .expect("program stdout start marker")
        .1
        .split_once(&format!("{END}\n"))
        .expect("program stdout end marker")
        .0;
    assert_eq!(
        program_stdout,
        crate::package::test_support::stdout_section(input),
        "program stdout: {stdout:?}"
    );
}

/// The CPU clif-jit route runs all five call-instantiated axis reductions and prints the
/// case's unchanged stdout oracle for both concrete shapes.
#[test]
fn clif_jit_runs_the_size_generic_axis_reduction_on_cpu() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let input = root.join(
        "corpus/reference/kernel/size-generic-axis-reduction/size-generic-axis-reduction.fab",
    );
    assert_reduction_stdout(
        "clif_jit_runs_the_size_generic_axis_reduction_on_cpu",
        &input,
    );
}

/// The whole-tensor size-generic sibling remains admitted and prints its unchanged oracle.
#[test]
fn clif_jit_runs_the_size_generic_reduction_sibling_on_cpu() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root");
    let input =
        root.join("corpus/reference/kernel/size-generic-reduction/size-generic-reduction.fab");
    assert_reduction_stdout(
        "clif_jit_runs_the_size_generic_reduction_sibling_on_cpu",
        &input,
    );
}
