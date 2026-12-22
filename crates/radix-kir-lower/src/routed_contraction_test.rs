use super::*;
use radix_kir::validate;
use radix_kir_oracle::{Buffer, FaultKind, Memory, run};

#[test]
fn routed_contraction_runtime_buffers_and_faults() {
    let spec = RoutedSpec {
        name: "routed".into(),
        bank: "bank".into(),
        ids: "ids".into(),
        gates: "gates".into(),
        x: "x".into(),
        output: "output".into(),
        extents: [2, 2, 3, 2, 2].map(Size::lit),
        elem: ScalarType::F32,
        signed_ids: true,
        determinism: Determinism::Deterministic,
    };
    let target = Target::cranelift();
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    validate(&program, &target).unwrap();
    let make = |ids: &[i32], gates: &[f32]| {
        Memory::new()
            .with_buffer("bank", Buffer::from_f32(&[1., 0., 0., 1., 2., 0., 0., 3.]))
            .with_buffer("ids", Buffer::from_i32(ids))
            .with_buffer("gates", Buffer::from_f32(gates))
            .with_buffer("x", Buffer::from_f32(&[1., 2., 3., 4.]))
            .with_buffer("output", Buffer::from_f32(&[0.; 4]))
    };
    let mut first = make(&[1, 0, 1, 0, 1, 0], &[1., 1., 1., 1., 1., 1.]);
    assert_eq!(run(&program, &mut first).unwrap().fault, None);
    assert_eq!(
        first.buffer("output").unwrap().f32s(),
        vec![5., 14., 12., 20.]
    );
    let mut second = make(&[0, 0, 0, 1, 1, 1], &[1., 0., 0., 0., 1., 0.]);
    assert_eq!(run(&program, &mut second).unwrap().fault, None);
    assert_eq!(
        second.buffer("output").unwrap().f32s(),
        vec![1., 2., 6., 12.]
    );
    for bad in [-1, 2, 3] {
        let mut memory = make(&[bad, 0, 0, 0, 0, 0], &[0.; 6]);
        assert!(matches!(
            run(&program, &mut memory).unwrap().fault.map(|f| f.kind),
            Some(FaultKind::Explicit {
                code: radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS,
                ..
            })
        ));
    }
    let mut alias = spec.clone();
    alias.extents[2] = Size::lit(2);
    alias.gates = alias.x.clone();
    let program = build(&alias, &target, KernelTier::Default).unwrap();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("bank", Buffer::from_f32(&[1., 0., 0., 1., 2., 0., 0., 3.]))
        .with_buffer("ids", Buffer::from_i32(&[0, 1, 0, 1]))
        .with_buffer("x", Buffer::from_f32(&[1., 2., 3., 4.]))
        .with_buffer("output", Buffer::from_f32(&[0.; 4]));
    assert_eq!(run(&program, &mut memory).unwrap().fault, None);
    assert_eq!(
        memory.buffer("output").unwrap().f32s(),
        vec![5., 14., 33., 60.]
    );
}

#[test]
fn routed_contraction_dynamic_shapes_f64_and_unsigned_faults() {
    let spec = RoutedSpec {
        name: "dynamic".into(),
        bank: "bank".into(),
        ids: "ids".into(),
        gates: "gates".into(),
        x: "x".into(),
        output: "output".into(),
        extents: [
            Size::extent("bank", 0),
            Size::extent("ids", 0),
            Size::extent("ids", 1),
            Size::extent("bank", 1),
            Size::extent("bank", 2),
        ],
        elem: ScalarType::F64,
        signed_ids: false,
        determinism: Determinism::Deterministic,
    };
    let target = Target::cranelift();
    let program = build(&spec, &target, KernelTier::Default).unwrap();
    validate(&program, &target).unwrap();
    let f64_buffer = |values: &[f64]| {
        Buffer::from_bytes(
            ScalarType::F64,
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        )
    };
    let make = |ids: &[u32], gates: &[f64]| {
        Memory::new()
            .with_buffer("bank", f64_buffer(&[4., 4.5, 12., 4., 0., 0., 0., 0.]))
            .with_buffer("ids", Buffer::from_u32(ids))
            .with_buffer("gates", f64_buffer(gates))
            .with_buffer("x", f64_buffer(&[1., 0., 0., 1.]))
            .with_buffer("output", f64_buffer(&[0.; 4]))
            .with_extent("bank", 0, 2)
            .with_extent("bank", 1, 2)
            .with_extent("bank", 2, 2)
            .with_extent("ids", 0, 2)
            .with_extent("ids", 1, 1)
    };
    let mut memory = make(&[0, 0], &[1., 1.]);
    assert_eq!(run(&program, &mut memory).unwrap().fault, None);
    assert_eq!(
        memory
            .buffer("output")
            .unwrap()
            .bytes()
            .chunks_exact(8)
            .map(|v| f64::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>(),
        vec![4., 12., 4.5, 4.]
    );
    for bad in [2, 3] {
        let mut memory = make(&[0, bad], &[1., 0.]);
        assert!(matches!(
            run(&program, &mut memory).unwrap().fault.map(|f| f.kind),
            Some(FaultKind::Explicit {
                code: radix_kir::FAULT_FATAL_GATHER_BOUNDS,
                ..
            })
        ));
    }
    for axis in 0..5 {
        let mut memory = make(&[0, 0], &[1., 1.]);
        let (buffer, dim) = [
            ("bank", 0),
            ("ids", 0),
            ("ids", 1),
            ("bank", 1),
            ("bank", 2),
        ][axis];
        memory = memory.with_extent(buffer, dim, 0);
        assert!(matches!(
            run(&program, &mut memory).unwrap().fault.map(|f| f.kind),
            Some(FaultKind::Explicit {
                code: radix_kir::FAULT_FATAL_BOUNDS,
                ..
            })
        ));
    }
}

#[test]
fn routed_contraction_mir_emission() {
    let source = r#"+++
locale = "en"
+++
@ public
kernel route(tf32[2, 2, 2] bank, ti32[2, 3] ids, tf32[2, 3] gates, tf32[2, 2] x) → tf32[2, 2] {
    return bank.routed(ids, gates, x)
}
main { }
"#;
    let unit = radix_module::program::analyze_prepared_program_name(
        &radix_module::driver::Session::new(
            radix_module::driver::Config::default()
                .with_target(radix_module::codegen::Target::HirTypeScript),
        ),
        "routed.fab",
        source,
    )
    .unwrap();
    let lowered = radix_module::mir::lower_analyzed_unit(
        unit.application_view(),
        radix_module::mir::MirLoweringOptions::default(),
    )
    .unwrap();
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(device.kernels.len(), 1);
    let programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &Target::cranelift(),
        Determinism::Deterministic,
    )
    .unwrap();
    radix_kir::validate(&programs[0], &Target::cranelift()).unwrap();
    let metal = Target::metal();
    let metal_programs = crate::profile::lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &metal,
        Determinism::Deterministic,
    )
    .unwrap();
    radix_kir::validate(&metal_programs[0], &metal).unwrap();
    let signature = &emissions[0].signature;
    let bindings: Vec<_> = std::iter::once(&signature.input)
        .chain(&signature.extra_inputs)
        .filter(|r| r.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|r| format!("b{}", r.binding))
        .collect();
    assert_eq!(bindings.len(), 4);
    let output = format!("b{}", signature.output.binding);
    let mut memory = Memory::new()
        .with_buffer(
            &bindings[0],
            Buffer::from_f32(&[1., 0., 0., 1., 2., 0., 0., 3.]),
        )
        .with_buffer(&bindings[1], Buffer::from_i32(&[1, 0, 1, 0, 1, 0]))
        .with_buffer(&bindings[2], Buffer::from_f32(&[1.; 6]))
        .with_buffer(&bindings[3], Buffer::from_f32(&[1., 2., 3., 4.]))
        .with_buffer(&output, Buffer::from_f32(&[0.; 4]));
    assert_eq!(run(&programs[0], &mut memory).unwrap().fault, None);
    assert_eq!(
        memory.buffer(&output).unwrap().f32s(),
        vec![5., 14., 12., 20.]
    );
    let mut invalid = Memory::new()
        .with_buffer(
            &bindings[0],
            Buffer::from_f32(&[1., 0., 0., 1., 2., 0., 0., 3.]),
        )
        .with_buffer(&bindings[1], Buffer::from_i32(&[2, 0, 1, 0, 1, 0]))
        .with_buffer(&bindings[2], Buffer::from_f32(&[0.; 6]))
        .with_buffer(&bindings[3], Buffer::from_f32(&[1., 2., 3., 4.]))
        .with_buffer(&output, Buffer::from_f32(&[0.; 4]));
    assert!(matches!(
        run(&programs[0], &mut invalid)
            .unwrap()
            .fault
            .map(|f| f.kind),
        Some(FaultKind::Explicit {
            code: radix_kir::FAULT_FATAL_GATHER_SIGNED_BOUNDS,
            ..
        })
    ));

    // Generic dimensions become runtime tensor-axis witnesses during MIR finalization.
    let dynamic = r#"+++
locale = "en"
+++
@ public
kernel route<size E, size T, size K, size O, size I>(tf32[E, O, I] bank, ti32[T, K] ids, tf32[T, K] gates, tf32[T, I] x) → tf32[T, O] {
    let tf32[E, O, I] b ← bank
    return b.routed(ids, gates, x)
}
fn dim(signed x) → signed { return x }
main {
    let size T ← dim(2)
    let size O ← dim(2)
    let size E ← dim(2)
    let size K ← dim(3)
    let size I ← dim(2)
    let tf32[size E, size O, size I] bank ← tf32[size E, size O, size I] {}
    let ti32[size T, size K] ids ← ti32[size T, size K] {}
    let tf32[size T, size K] gates ← tf32[size T, size K] {}
    let tf32[size T, size I] x ← tf32[size T, size I] {}
    let tf32[size T, size O] y ← route(bank, ids, gates, x)
    let _ inferred ← route(bank, ids, gates, x)
}
"#;
    let unit = radix_module::program::analyze_prepared_program_name(
        &radix_module::driver::Session::new(
            radix_module::driver::Config::default()
                .with_target(radix_module::codegen::Target::HirTypeScript),
        ),
        "dynamic.fab",
        dynamic,
    )
    .unwrap();
    let dynamic = radix_module::mir::lower_analyzed_unit(
        unit.application_view(),
        radix_module::mir::MirLoweringOptions::default(),
    )
    .unwrap();
    let dynamic_contract = dynamic
        .validated
        .program()
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.statements)
        .find_map(|s| match &s.kind {
            radix_mir::MirStatementKind::RuntimeCall { call, .. } => match &call.intrinsic {
                radix_mir::MirIntrinsic::RoutedContraction(contract) => Some(contract),
                _ => None,
            },
            _ => None,
        })
        .unwrap();
    assert!(
        dynamic_contract
            .extents
            .iter()
            .all(|axis| matches!(axis, radix_types::routed_contraction::RoutedAxis::Runtime)),
        "{dynamic_contract:?}"
    );
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &dynamic.validated,
        &dynamic.interner,
        &dynamic.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &dynamic.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(device.kernels.len(), 1);
    let dynamic_programs = crate::profile::lower_kernel(
        &dynamic.validated,
        &dynamic.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &Target::cranelift(),
        Determinism::Deterministic,
    )
    .unwrap();
    validate(&dynamic_programs[0], &Target::cranelift()).unwrap();

    let dynamic_signature = &emissions[0].signature;
    let dynamic_bindings: Vec<_> = std::iter::once(&dynamic_signature.input)
        .chain(&dynamic_signature.extra_inputs)
        .filter(|r| r.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|r| format!("b{}", r.binding))
        .collect();
    assert_eq!(dynamic_bindings.len(), 4);
    let dynamic_output = format!("b{}", dynamic_signature.output.binding);
    let mut dynamic_memory = Memory::new()
        .with_buffer(
            &dynamic_bindings[0],
            Buffer::from_f32(&[1., 0., 0., 1., 2., 0., 0., 3.]),
        )
        .with_buffer(&dynamic_bindings[1], Buffer::from_i32(&[1, 0, 1, 0, 1, 0]))
        .with_buffer(&dynamic_bindings[2], Buffer::from_f32(&[1.; 6]))
        .with_buffer(&dynamic_bindings[3], Buffer::from_f32(&[1., 2., 3., 4.]))
        .with_buffer(&dynamic_output, Buffer::from_f32(&[0.; 4]))
        .with_extent(&dynamic_bindings[0], 0, 2)
        .with_extent(&dynamic_bindings[0], 1, 2)
        .with_extent(&dynamic_bindings[0], 2, 2)
        .with_extent(&dynamic_bindings[1], 1, 3)
        .with_extent(&dynamic_bindings[1], 0, 2);
    assert_eq!(
        run(&dynamic_programs[0], &mut dynamic_memory)
            .unwrap()
            .fault,
        None
    );
    assert_eq!(
        dynamic_memory.buffer(&dynamic_output).unwrap().f32s(),
        vec![5., 14., 12., 20.]
    );
    dynamic_memory = dynamic_memory.with_extent(&dynamic_bindings[1], 1, 0);
    assert!(matches!(
        run(&dynamic_programs[0], &mut dynamic_memory)
            .unwrap()
            .fault
            .map(|fault| fault.kind),
        Some(FaultKind::Explicit {
            code: radix_kir::FAULT_FATAL_BOUNDS,
            ..
        })
    ));

    // Parameter order is not the intrinsic operand order, and a shared
    // gates/x tensor needs only one input binding.
    for (parameters, call) in [
        (
            "ti32[2, 3] ids, tf32[2, 2, 2] bank, tf32[2, 3] gates, tf32[2, 2] x",
            "bank.routed(ids, gates, x)",
        ),
        (
            "tf32[2, 2, 2] bank, ti32[2, 2] ids, tf32[2, 2] x",
            "bank.routed(ids, x, x)",
        ),
    ] {
        let variant = format!(
            "+++\nlocale = \"en\"\n+++\n@ public\nkernel route({parameters}) → tf32[2, 2] {{ return {call} }}\nmain {{ }}\n"
        );
        let unit = radix_module::program::analyze_prepared_program_name(
            &radix_module::driver::Session::new(
                radix_module::driver::Config::default()
                    .with_target(radix_module::codegen::Target::HirTypeScript),
            ),
            "variant.fab",
            &variant,
        )
        .unwrap();
        let lowered = radix_module::mir::lower_analyzed_unit(
            unit.application_view(),
            radix_module::mir::MirLoweringOptions::default(),
        )
        .unwrap();
        let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            None,
            crate::device_program::DeviceProgramLifetime::SingleRun,
            &lowered.device_function_metadata,
            &crate::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .unwrap();
        let programs = crate::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            &device.kernels[0],
            &emissions[0],
            &Target::cranelift(),
            Determinism::Deterministic,
        )
        .unwrap();
        validate(&programs[0], &Target::cranelift()).unwrap();
    }

    // An unrelated body must not inherit the routed mixed-shape ABI.
    for body in [
        "return x",
        "let _ ignored ← bank.routed(ids, gates, x)\n    return x",
    ] {
        let unrelated = source.replace("return bank.routed(ids, gates, x)", body);
        let unit = radix_module::program::analyze_prepared_program_name(
            &radix_module::driver::Session::new(
                radix_module::driver::Config::default()
                    .with_target(radix_module::codegen::Target::HirTypeScript),
            ),
            "unrelated.fab",
            &unrelated,
        )
        .unwrap();
        let unrelated = radix_module::mir::lower_analyzed_unit(
            unit.application_view(),
            radix_module::mir::MirLoweringOptions::default(),
        )
        .unwrap();
        assert!(
            crate::device_program::build_device_program_with_emissions(
                &unrelated.validated,
                &unrelated.interner,
                &unrelated.companions,
                None,
                crate::device_program::DeviceProgramLifetime::SingleRun,
                &unrelated.device_function_metadata,
                &crate::device_program::DeviceProgramBuildOptions::default(),
                None,
            )
            .is_err()
        );
    }

    use radix_air::{
        AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam,
        AirProgram, AirValueId,
    };
    use radix_air_bridge::{AirToMirContext, to_mir_program};
    use radix_hir::{DefId, HirParamMode};
    use radix_lexer::{Span, Symbol};
    use radix_mir::{
        MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess as A,
        MirKernelResourceKind as K, MirKernelResourceRole as R, MirKernelSignature, MirLocalId,
        MirType, MirWorkgroupSize,
    };
    use radix_types::{IndexExpr, NumericWidth, Primitive, TypeId, TypeTable};
    use std::collections::BTreeMap;
    fn tensor(types: &mut TypeTable, elem: TypeId, dims: &[u64]) -> TypeId {
        let axes = dims
            .iter()
            .map(|d| types.intern_index(IndexExpr::Literal(*d)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        types.tensor_with_shape(elem, shape)
    }
    let mut types = TypeTable::new();
    let f = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let u = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let bank = tensor(&mut types, f, &[2, 2, 2]);
    let ids = tensor(&mut types, u, &[2, 1]);
    let gates = tensor(&mut types, f, &[2, 1]);
    let x = tensor(&mut types, f, &[2, 2]);
    let result = tensor(&mut types, f, &[2, 2]);
    let contract = radix_semantic::routed_contraction::validate_routed_contraction(
        &types, bank, ids, gates, x, result,
    )
    .unwrap();
    let span = Span::default();
    let args: Vec<_> = (0..4).map(AirValueId).collect();
    let params = contract
        .argument_types()
        .enumerate()
        .map(|(n, ty)| AirParam {
            value: args[n],
            source: DefId(n as u32),
            name: None,
            ty,
            mode: HirParamMode::Owned,
            span,
        })
        .collect();
    let result_value = AirValueId(4);
    let air = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(0),
            name: Symbol(0),
            params,
            body: AirBlock::new(
                vec![
                    AirBinding {
                        value: AirValueId(5),
                        expr: AirExpr::Copy(args[0]),
                        ty: bank,
                        span,
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: AirValueId(6),
                        expr: AirExpr::Copy(AirValueId(5)),
                        ty: bank,
                        span,
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: result_value,
                        expr: AirExpr::RoutedContraction {
                            contract: Box::new(contract),
                            args: vec![AirValueId(6), args[1], args[2], args[3]],
                        },
                        ty: result,
                        span,
                        role: AirOriginRole::Primal,
                    },
                ],
                Some(result_value),
                span,
            ),
            return_ty: result,
            span,
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    radix_air::validate_program(&air).unwrap();
    let mut direct_air = air.clone();
    let direct_body = &mut direct_air.functions[0].body;
    direct_body.bindings.drain(..2);
    let AirExpr::RoutedContraction { args, .. } = &mut direct_body.bindings[0].expr else {
        panic!("expected routed call");
    };
    args[0] = AirValueId(0);
    radix_air::validate_program(&direct_air).unwrap();
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).unwrap();
    radix_mir::validate_program(&mir, &radix_mir::MirValidationContext::new(&types)).unwrap();
    let direct_mir = to_mir_program(&direct_air, &context).unwrap();
    radix_mir::validate_program(&direct_mir, &radix_mir::MirValidationContext::new(&types))
        .unwrap();
    let function = mir.functions[0].clone();
    let resource = |binding: u32, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: K::StorageBuffer,
        role,
        access,
        element_ty: MirType::semantic(if binding == 1 { u } else { f }),
        element_count: [8, 2, 2, 4, 4][binding as usize],
        source_local: local,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let mut inputs = function
        .params
        .iter()
        .enumerate()
        .map(|(n, param)| resource(n as u32, R::Input, A::Read, Some(param.local)));
    let input = inputs.next().unwrap();
    let extra_inputs = inputs.collect();
    let emission = crate::KernelEmission {
        function,
        signature: MirKernelSignature {
            function: radix_mir::MirFunctionId(0),
            input,
            extra_inputs,
            output: resource(4, R::Output, A::Write, Some(MirLocalId(6))),
            extra_outputs: vec![],
            accumulation_buffers: vec![],
            builtin_inputs: vec![],
            called_builtins: vec![],
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
        },
        types: None,
    };
    let elems = BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::U32),
        (2, ScalarType::F32),
        (3, ScalarType::F32),
        (4, ScalarType::F32),
    ]);
    let target = Target::cranelift();
    // The original direct-parameter form remains admissible as well.
    let mut direct = emission.clone();
    direct.function = direct_mir.functions[0].clone();
    direct.signature.output.source_local = Some(MirLocalId(4));
    let direct_program = lower_emission(
        "routed",
        &direct,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .unwrap();
    validate(&direct_program, &target).unwrap();

    // A call destination must not overwrite a live input: the isolated device
    // recipe only writes its output and cannot preserve that MIR side effect.
    let mut overwrite_call = direct.clone();
    let radix_mir::MirStatementKind::RuntimeCall { destination, .. } =
        &mut overwrite_call.function.blocks[0].statements[0].kind
    else {
        panic!("expected routed call");
    };
    *destination = Some(radix_mir::MirPlace::local(MirLocalId(3)));
    overwrite_call.signature.output.source_local = Some(MirLocalId(3));
    overwrite_call.function.blocks[0].terminator.kind = radix_mir::MirTerminatorKind::Return(Some(
        radix_mir::MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(3))),
    ));
    assert!(
        lower_emission(
            "routed",
            &overwrite_call,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .is_err()
    );

    let mut overwrite_copy = direct.clone();
    let mut copy = emission.function.blocks[0].statements[0].clone();
    let radix_mir::MirStatementKind::Assign { place, value } = &mut copy.kind else {
        panic!("expected copy");
    };
    *place = radix_mir::MirPlace::local(MirLocalId(3));
    value.ty = overwrite_copy.function.return_ty;
    value.kind = radix_mir::MirValueKind::Operand(radix_mir::MirOperand::Place(
        radix_mir::MirPlace::local(MirLocalId(4)),
    ));
    overwrite_copy.function.blocks[0].statements.push(copy);
    overwrite_copy.signature.output.source_local = Some(MirLocalId(3));
    overwrite_copy.function.blocks[0].terminator.kind = radix_mir::MirTerminatorKind::Return(Some(
        radix_mir::MirOperand::Place(radix_mir::MirPlace::local(MirLocalId(3))),
    ));
    assert!(
        lower_emission(
            "routed",
            &overwrite_copy,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .is_err()
    );

    // Reassigning a copied slot is not a pure forwarding chain.
    let mut reassigned = emission.clone();
    let copy = reassigned.function.blocks[0].statements[0].clone();
    reassigned.function.blocks[0].statements.insert(1, copy);
    assert!(
        lower_emission(
            "routed",
            &reassigned,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .is_err()
    );
    // An assignment to a parameter is not a disposable alias either.
    let mut overwrite = emission.clone();
    let radix_mir::MirStatementKind::Assign { place, .. } =
        &mut overwrite.function.blocks[0].statements[0].kind
    else {
        panic!("expected copied input");
    };
    *place = radix_mir::MirPlace::local(MirLocalId(0));
    assert!(
        lower_emission(
            "routed",
            &overwrite,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .is_err()
    );
    let program = lower_emission(
        "routed",
        &emission,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Deterministic,
    )
    .unwrap();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[4., 4.5, 12., 4., 0., 0., 0., 0.]))
        .with_buffer("b1", Buffer::from_u32(&[0, 0]))
        .with_buffer("b2", Buffer::from_f32(&[1., 1.]))
        .with_buffer("b3", Buffer::from_f32(&[1., 0., 0., 1.]))
        .with_buffer("b4", Buffer::from_f32(&[0.; 4]));
    assert_eq!(run(&program, &mut memory).unwrap().fault, None);
    assert_eq!(memory.buffer("b4").unwrap().f32s(), vec![4., 12., 4.5, 4.]);
    assert_eq!(run(&direct_program, &mut memory).unwrap().fault, None);
    assert_eq!(memory.buffer("b4").unwrap().f32s(), vec![4., 12., 4.5, 4.]);
    let mut wrong_output = emission.clone();
    wrong_output.signature.output.source_local = Some(MirLocalId(0));
    assert!(
        lower_emission(
            "routed",
            &wrong_output,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic,
        )
        .is_err()
    );
    let mut fused = emission.clone();
    let second = fused.function.blocks[0].statements.last().unwrap().clone();
    fused.function.blocks[0].statements.push(second);
    assert!(
        lower_emission(
            "routed",
            &fused,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Deterministic
        )
        .is_err()
    );
}
