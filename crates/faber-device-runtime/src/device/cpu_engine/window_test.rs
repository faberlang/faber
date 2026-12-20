use super::super::super::element::ScalarKind;
use super::super::{CpuImage, CpuKernelBuild, CpuLaneEngine, CpuLanePlan, cpu_image};
use super::*;
use radix::module::lexer::Interner;
use radix_device_core::runtime::BufferWindow;
use radix_types::{IndexExpr, Primitive, Type, TypeTable};
use std::sync::Arc;

#[test]
fn private_tensor_maps_global_coordinates_to_only_resident_bytes() {
    let bytes: Vec<u8> = [10i32, 20, 30, 40]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let descriptor = BufferWindow {
        binding: 0,
        logical_bytes: 4_000_000_000,
        origin_bytes: 2_000_000_000,
    };
    let kind = ElementKind {
        scalar: ScalarKind::I32,
        lanes: None,
    };
    let Value::Tensor(value) =
        decode_window_bytes(&bytes, &descriptor, 0, kind, vec![1_000_000_000])
            .expect("private view")
    else {
        panic!("tensor expected");
    };
    let tensor = value.borrow();
    assert_eq!(tensor.data.len(), 4, "no global-sized allocation");
    assert_eq!(tensor.shape, vec![1_000_000_000]);
    assert!(matches!(tensor.value_at(500_000_000), Some(Value::Int(10))));
    assert!(matches!(tensor.value_at(500_000_003), Some(Value::Int(40))));
    assert!(tensor.value_at(499_999_999).is_none());
    assert!(tensor.value_at(500_000_004).is_none());
    tensor
        .set_value_at(500_000_002, Value::Int(99))
        .expect("owned store");
    assert!(matches!(tensor.value_at(500_000_002), Some(Value::Int(99))));
    assert!(tensor.set_value_at(0, Value::Int(1)).is_none());
}

#[test]
fn private_tensor_rejects_unaligned_or_inconsistent_extent() {
    let kind = ElementKind {
        scalar: ScalarKind::I32,
        lanes: None,
    };
    for (logical_bytes, origin_bytes, bytes) in [
        (16, 1, vec![0; 4]),
        (16, 12, vec![0; 8]),
        (20, 0, vec![0; 4]),
        (16, 0, vec![0; 3]),
    ] {
        let descriptor = BufferWindow {
            binding: 0,
            logical_bytes,
            origin_bytes,
        };
        assert!(decode_window_bytes(&bytes, &descriptor, 0, kind, vec![4]).is_err());
    }
}

#[test]
fn an_imported_private_window_launch_is_refused_not_interpreted() {
    use radix::module::lexer::Span;
    use radix_device_core::backend::DeviceClass;
    use radix_device_core::policy::BudgetRequest;
    use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use radix_device_core::runtime::{Arg, LaunchGeometry, LaunchWindow, ModuleSource};
    use radix_mir::*;
    use std::num::NonZeroUsize;
    let mut types = TypeTable::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let shape = types.intern_index(IndexExpr::Literal(1_000_000_000));
    let tensor = MirType::semantic(types.intern(Type::Tensor(int.semantic_id(), shape)));
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor,
                mode: MirParamMode::MutRef,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: int,
                mode: MirParamMode::Lane,
                span: Span::default(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: true,
                span: Span::default(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: int,
                mutable: false,
                span: Span::default(),
            },
        ],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Index(lane.clone())],
                    },
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(lane),
                        ty: int,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: Span::default(),
    };
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Owned(Arc::new(interner.clone()));
    let validated = ValidatedMir::new(
        MirProgram {
            functions: vec![function],
        },
        context,
    )
    .expect("device MIR validates");
    let image = cpu_image(
        &validated,
        vec![(
            "fill".to_owned(),
            Ok(CpuKernelBuild {
                kernel: CpuKernel {
                    #[cfg(feature = "mir-clif")]
                    native: None,
                    function: MirFunctionId(0),
                    entry: "fill".to_owned(),
                    plan: CpuLanePlan::Grid { domain: 0 },
                    builtins: vec![MirKernelBuiltinInput {
                        local: MirLocalId(1),
                        source_name: None,
                        builtin: MirKernelBuiltin::GlobalInvocationX,
                        ty: int,
                    }],
                    params: vec![CpuParam::Tensor {
                        kind: ElementKind {
                            scalar: ScalarKind::I64,
                            lanes: None,
                        },
                        rank: 1,
                        written: true,
                    }],
                    write_maps: None,
                    outputs: vec![],
                    scratch_slots: 0,
                    fault_record: None,
                    recoverable: vec![],
                    checked_slots: Vec::new(),
                },
                extents: vec![],
                aliases: vec![],
            }),
        )],
        interner,
    )
    .expect("image");
    let portable = image.export_portable().expect("export");
    drop(image);
    let image = Arc::new(CpuImage::import_portable(&portable).expect("import"));
    let engine = Arc::new(CpuLaneEngine::default());
    engine.install(&image);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(radix_device_cpu::CpuRuntime::new(
        engine,
        NonZeroUsize::new(2).expect("workers"),
    )));
    let mut runtime = registry
        .open(
            DeviceSelection::Class(DeviceClass::Cpu),
            BudgetRequest::Declared(64),
        )
        .expect("CPU opens")
        .runtime;
    let module = runtime
        .compile(&ModuleSource::new(
            image.artifact(),
            vec!["fill".to_owned()],
        ))
        .expect("module");
    let buffer = runtime.alloc(32).expect("only four resident cells");
    let extent = 1_000_000_000u32.to_le_bytes();
    let args = [
        Arg::Buffer {
            id: buffer.id,
            offset_bytes: 0,
            span_bytes: 32,
        },
        Arg::Bytes(&extent),
    ];
    let window = LaunchWindow {
        buffers: vec![BufferWindow {
            binding: 0,
            logical_bytes: 8_000_000_000,
            origin_bytes: 4_000_000_000,
        }],
        lane_start: 500_000_000,
        lane_end: 500_000_004,
    };
    runtime
        .launch_windowed(
            module,
            "fill",
            &args,
            LaunchGeometry::new([4, 1, 1], [1, 1, 1]),
            &window,
        )
        .expect("launch");
    // Private-window launches have no native lane executor, and the interpreted lane engine is
    // never a fallback: the launch is refused by kernel name (`ENGINE002`) when it executes.
    let error = runtime
        .read(buffer, 0, 32)
        .expect_err("a private-window launch is refused, not interpreted");
    assert_eq!(error.code, radix_device_core::error::E_DEVICE_KERNEL_FAULT);
    assert!(error.has_arg("code", "ENGINE002"), "{error:?}");
    assert!(error.has_arg("issue", "refused"), "{error:?}");
    assert!(error.has_arg("kernel", "fill"), "{error:?}");
    assert!(
        error.has_arg(
            "detail",
            "private-window launches have no native lane executor"
        ),
        "{error:?}"
    );
}
