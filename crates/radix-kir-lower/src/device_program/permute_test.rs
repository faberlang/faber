use super::*;
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, run};

fn tensor3(types: &mut TypeTable, dims: [u64; 3]) -> MirType {
    let element = f32(types).semantic_id();
    let dims = dims
        .into_iter()
        .map(|n| types.intern_index(IndexExpr::Literal(n)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

#[test]
fn permute_materializes_rank_three_through_constructor() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let function = device_function(
        1,
        &mut interner,
        "permute",
        &[(0, "x", input_ty), (1, "y", output_ty)],
        &[0],
        vec![permute_swap_statement(&[1, 2, 0], 0, 1, output_ty)],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        vec![],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    let CollectionKernelPlan::Permute(plan) = &program.kernels[0].plan else {
        panic!("missing permute plan");
    };
    assert_eq!(plan.dims, [2, 3, 4]);
    assert_eq!(plan.map, [1, 2, 0]);
    assert_eq!(
        crate::recipes::recipe_of_plan(&program.kernels[0].plan).unwrap(),
        crate::recipes::Recipe::Lane
    );
    assert_eq!(
        emissions[0].signature.input.source_local,
        Some(MirLocalId(0))
    );
    assert_eq!(
        emissions[0].signature.output.source_local,
        Some(MirLocalId(1))
    );
    let unit = &program.kernels[0];
    let shapes = unit
        .resources
        .iter()
        .map(|r| r.version.shape.clone().unwrap())
        .collect::<Vec<_>>();
    let geometry =
        crate::device_program::launch_geometry::geometry_for_call(unit, &shapes).unwrap();
    assert_eq!(geometry.block, [64, 1, 1]);
    assert_eq!(geometry.grid, [1, 1, 1]);
    let mut wrong = shapes.clone();
    let output_index = unit
        .resources
        .iter()
        .position(|r| r.access == MirKernelResourceAccess::Write)
        .unwrap();
    wrong[output_index] = vec![2, 3, 4];
    assert!(crate::device_program::launch_geometry::geometry_for_call(unit, &wrong).is_err());
    let mut wrong_unit = unit.clone();
    wrong_unit.launch.workgroup.x = 32;
    assert!(
        crate::device_program::launch_geometry::geometry_for_call(&wrong_unit, &shapes).is_err()
    );
    let mut wrong_unit = unit.clone();
    let input_index = unit
        .resources
        .iter()
        .position(|r| r.access == MirKernelResourceAccess::Read)
        .unwrap();
    wrong_unit.resources[output_index].buffer = wrong_unit.resources[input_index].buffer.clone();
    assert!(
        crate::device_program::launch_geometry::geometry_for_call(&wrong_unit, &shapes).is_err()
    );
    let mut wrong_unit = unit.clone();
    wrong_unit.resources.push(wrong_unit.resources[0].clone());
    let mut extra_shapes = shapes.clone();
    extra_shapes.push(shapes[0].clone());
    assert!(
        crate::device_program::launch_geometry::geometry_for_call(&wrong_unit, &extra_shapes)
            .is_err()
    );
    let emission = &emissions[0];
    let context = MirValidationContext::new(&types);
    let derive = |signature: &radix_mir::MirKernelSignature| {
        crate::device_program_plans::kernel_plan_for_function(
            &emission.function,
            signature,
            &context,
        )
    };
    assert_eq!(
        derive(&emission.signature).unwrap().as_ref(),
        Some(&program.kernels[0].plan)
    );
    let mut invalid_signature = emission.signature.clone();
    invalid_signature.output.element_count -= 1;
    assert!(derive(&invalid_signature).is_err());
    invalid_signature = emission.signature.clone();
    invalid_signature.input.binding = invalid_signature.output.binding;
    assert!(derive(&invalid_signature).is_err());
    invalid_signature = emission.signature.clone();
    invalid_signature.input.source_local = Some(MirLocalId(1));
    assert!(derive(&invalid_signature).is_err());
    invalid_signature = emission.signature.clone();
    invalid_signature.output.source_local = Some(MirLocalId(0));
    assert!(derive(&invalid_signature).is_err());
    invalid_signature = emission.signature.clone();
    invalid_signature.workgroup.x = 32;
    assert!(derive(&invalid_signature).is_err());
    invalid_signature = emission.signature.clone();
    invalid_signature
        .extra_inputs
        .push(invalid_signature.input.clone());
    assert!(derive(&invalid_signature).is_err());
    invalid_signature = emission.signature.clone();
    invalid_signature
        .accumulation_buffers
        .push(invalid_signature.output.clone());
    assert!(derive(&invalid_signature).is_err());
    let kernel = crate::lane::LaneKernel {
        name: "permute",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &kernel,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let input: Vec<_> = (0..24).map(|x| x as f32).collect();
    let expected: Vec<_> = (0..3)
        .flat_map(|y| (0..4).flat_map(move |z| (0..2).map(move |x| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
    let result = run(&kir, &mut memory).unwrap();
    assert!(result.fault.is_none());
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn permute_composes_two_live_rank_three_calls() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let function = device_function(
        1,
        &mut interner,
        "compose",
        &[(0, "x", input_ty), (1, "p", view_ty), (2, "q", output_ty)],
        &[0],
        vec![
            permute_swap_statement(&[1, 0, 2], 0, 1, view_ty),
            permute_swap_statement(&[0, 2, 1], 1, 2, output_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    let CollectionKernelPlan::Permute(plan) = &program.kernels[0].plan else {
        panic!("missing composed plan");
    };
    assert_eq!(plan.dims, [2, 3, 4]);
    assert_eq!(plan.map, [1, 2, 0]);
    let emission = &emissions[0];
    assert_eq!(emission.signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(emission.signature.output.source_local, Some(MirLocalId(2)));
    let context = MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "compose",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &kernel,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let input: Vec<_> = (0..24).map(|x| x as f32).collect();
    let expected: Vec<_> = (0..3)
        .flat_map(|y| (0..4).flat_map(move |z| (0..2).map(move |x| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
    let result = run(&kir, &mut memory).unwrap();
    assert!(result.fault.is_none());
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn permute_plan_rejects_invalid_maps_extents_counts_and_index_limits() {
    use crate::kernel_plan::PermutePlan;
    let good = PermutePlan {
        dims: vec![2, 3, 4],
        map: vec![1, 2, 0],
        elements: 24,
        workgroup: 64,
    };
    let check = |plan| CollectionKernelPlan::Permute(plan).validate();
    assert!(check(good.clone()).is_ok());
    let mut cases = Vec::new();
    let mut plan = good.clone();
    plan.map = vec![];
    cases.push(plan);
    let mut plan = good.clone();
    plan.map = vec![1, 1, 0];
    cases.push(plan);
    let mut plan = good.clone();
    plan.map = vec![1, 3, 0];
    cases.push(plan);
    let mut plan = good.clone();
    plan.dims[0] = 0;
    cases.push(plan);
    let mut plan = good.clone();
    plan.elements = 23;
    cases.push(plan);
    let mut plan = good.clone();
    plan.workgroup = 0;
    cases.push(plan);
    let mut plan = good.clone();
    plan.dims = vec![u64::MAX, 2];
    plan.map = vec![1, 0];
    cases.push(plan);
    let mut plan = good.clone();
    plan.dims = vec![1; 256];
    plan.map = (0..=u8::MAX).collect();
    plan.elements = 1;
    cases.push(plan);
    let mut plan = good;
    plan.dims = vec![u64::from(u32::MAX) + 1];
    plan.map = vec![0];
    plan.elements = u64::from(u32::MAX) + 1;
    cases.push(plan);
    for plan in cases {
        assert!(check(plan).is_err());
    }
}

#[test]
fn permute_hands_logical_order_scratch_to_softmax() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let view_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let function = device_function(
        1,
        &mut interner,
        "permute_softmax",
        &[
            (0, "x", input_ty),
            (1, "view", view_ty),
            (2, "result", view_ty),
        ],
        &[0],
        vec![
            permute_swap_statement(&[1, 0], 0, 1, view_ty),
            collection_statement(MirCollectionOp::TensorSoftmax, &[1], 2, view_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![],
        view_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::Permute(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    assert_eq!(
        emissions[0].signature.output.source_local,
        Some(MirLocalId(1))
    );
    assert_eq!(
        emissions[1].signature.input.source_local,
        Some(MirLocalId(1))
    );
    let resource = |stage: usize, binding| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap()
    };
    let output = resource(0, emissions[0].signature.output.binding);
    let input = resource(1, emissions[1].signature.input.binding);
    assert_eq!(output.buffer.id, input.buffer.id);
    assert_eq!(output.buffer.lifetime, BufferLifetime::PerStep);
    assert!(
        !program
            .results
            .iter()
            .any(|result| result.buffer.id == output.buffer.id)
    );
    assert_eq!(output.version.shape.as_deref(), Some(&[3, 2][..]));
    assert_eq!(input.version.shape.as_deref(), Some(&[3, 2][..]));

    let target = Target::cranelift();
    let context = MirValidationContext::new(&types);
    let first = &emissions[0];
    let lane = crate::lane::LaneKernel {
        name: "permute_scratch",
        function: &first.function,
        signature: &first.signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let copy = crate::lane::lower_tensor_kernel(
        &lane,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&copy, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[0., 1., 2., 3., 4., 5.]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&copy, &mut memory).unwrap().fault.is_none());
    let scratch = memory.buffer("b1").unwrap().f32s().to_vec();
    assert_eq!(scratch, [0., 3., 1., 4., 2., 5.]);

    let row_plan = &program.kernels[1].plan;
    let operands = crate::recipes::row_operands(&emissions[1], row_plan).unwrap();
    let elements = std::collections::BTreeMap::from([
        (operands.input, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let rows = crate::recipes::lower_row_kernel(
        "permuted_softmax",
        row_plan,
        &operands,
        &elements,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    assert_eq!(rows.len(), 1);
    radix_kir::validate(&rows[0], &target).unwrap();
    let input_name = crate::recipes::buffer_name(operands.input);
    let output_name = crate::recipes::buffer_name(operands.output);
    let mut memory = Memory::new()
        .with_buffer(&input_name, Buffer::from_f32(&scratch))
        .with_buffer(&output_name, Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&rows[0], &mut memory).unwrap().fault.is_none());
    let low = 1.0f32 / (1.0 + 3.0f32.exp());
    let high = 1.0 - low;
    for (actual, expected) in memory
        .buffer(&output_name)
        .unwrap()
        .f32s()
        .iter()
        .zip([low, high, low, high, low, high])
    {
        assert!(
            actual.is_finite() && (actual - expected).abs() < 1e-6,
            "{actual} != {expected}"
        );
    }
}

#[test]
fn permute_observed_intermediate_is_not_bypassed() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [2, 4, 3]);
    let tuple_ty =
        MirType::semantic(types.tuple(vec![view_ty.semantic_id(), output_ty.semantic_id()]));
    let (construct, temp) = tuple_construct(&[1, 2], tuple_ty);
    let function = device_function(
        1,
        &mut interner,
        "observed",
        &[
            (0, "x", input_ty),
            (1, "p", view_ty),
            (2, "result", output_ty),
            (3, "q", input_ty),
        ],
        &[0],
        vec![
            permute_swap_statement(&[1, 0, 2], 0, 1, view_ty),
            permute_swap_statement(&[1, 0, 2], 1, 3, input_ty),
            permute_swap_statement(&[0, 2, 1], 3, 2, output_ty),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(
        matches!(&program.kernels[0].plan, CollectionKernelPlan::Permute(p) if p.map == [1, 0, 2])
    );
    assert!(
        matches!(&program.kernels[1].plan, CollectionKernelPlan::Permute(p) if p.dims == [3, 2, 4] && p.map == [1, 2, 0])
    );
    let resource = |stage: usize, binding| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap()
    };
    assert_eq!(
        resource(0, emissions[0].signature.output.binding).buffer.id,
        resource(1, emissions[1].signature.input.binding).buffer.id
    );
    assert_ne!(
        resource(0, emissions[0].signature.output.binding).buffer.id,
        resource(1, emissions[1].signature.output.binding).buffer.id
    );
    for stage in 0..2 {
        let id = resource(stage, emissions[stage].signature.output.binding)
            .buffer
            .id;
        assert!(
            program.results.iter().any(|result| result.buffer.id == id),
            "missing observed stage {stage}"
        );
    }
    let input: Vec<_> = (0..24).map(|x| x as f32).collect();
    let first_expected: Vec<_> = (0..3)
        .flat_map(|y| (0..2).flat_map(move |x| (0..4).map(move |z| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let second_expected: Vec<_> = (0..2)
        .flat_map(|x| (0..4).flat_map(move |z| (0..3).map(move |y| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let target = Target::cranelift();
    let mut source = input;
    for (stage, expected) in [first_expected, second_expected].iter().enumerate() {
        let emission = &emissions[stage];
        let stage_types = emission
            .types
            .clone()
            .map(|snapshot| TypeTable::from_snapshot(snapshot).unwrap());
        let context = MirValidationContext::new(stage_types.as_ref().unwrap_or(&types));
        let derived = crate::device_program_plans::kernel_plan_for_function(
            &emission.function,
            &emission.signature,
            &context,
        )
        .unwrap();
        assert_eq!(derived.as_ref(), Some(&program.kernels[stage].plan));
        let kernel = crate::lane::LaneKernel {
            name: "observed",
            function: &emission.function,
            signature: &emission.signature,
            context: &context,
            domain: Some(0),
            rank: 3,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let kir = crate::lane::lower_tensor_kernel(
            &kernel,
            &program.kernels[stage].plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        radix_kir::validate(&kir, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&source))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
        let result = run(&kir, &mut memory).unwrap();
        assert!(result.fault.is_none());
        source = memory.buffer("b1").unwrap().f32s().to_vec();
        assert_eq!(&source, expected);
    }
}

#[test]
fn permute_composes_through_whole_buffer_forwards() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let temp = radix_mir::MirTempId(0);
    let mut first = permute_swap_statement(&[1, 0, 2], 3, 1, view_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut first.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let forward = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(1),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Temp(temp)),
                ty: view_ty,
                span: span(),
            },
        },
        span: span(),
    };
    let function = device_function(
        1,
        &mut interner,
        "forwards",
        &[
            (0, "x", input_ty),
            (1, "p", view_ty),
            (2, "q", output_ty),
            (3, "xcopy", input_ty),
        ],
        &[0],
        vec![
            copy_statement(3, 0, input_ty),
            first,
            forward,
            permute_swap_statement(&[0, 2, 1], 1, 2, output_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: view_ty,
            span: span(),
        }],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    assert!(
        matches!(&program.kernels[0].plan, CollectionKernelPlan::Permute(p) if p.dims == [2, 3, 4] && p.map == [1, 2, 0])
    );
    let emission = &emissions[0];
    assert_eq!(emission.signature.input.source_local, Some(MirLocalId(0)));
    let context = MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "forwards",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &kernel,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let input: Vec<_> = (0..24).map(|x| x as f32).collect();
    let expected: Vec<_> = (0..3)
        .flat_map(|y| (0..4).flat_map(move |z| (0..2).map(move |x| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn permute_dead_temp_does_not_change_contiguous_elementwise_plan() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let view_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let temp = radix_mir::MirTempId(0);
    let mut dead = permute_swap_statement(&[1, 0], 0, 1, view_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut dead.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let function = device_function(
        1,
        &mut interner,
        "dead_view",
        &[(0, "x", input_ty), (2, "y", input_ty)],
        &[0],
        vec![
            dead,
            collection_statement(MirCollectionOp::TensorAdd, &[0, 0], 2, input_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: view_ty,
            span: span(),
        }],
        input_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    assert_eq!(program.kernels[0].plan, CollectionKernelPlan::Elementwise);
    assert!(!emissions[0].function.blocks[0].statements.iter().any(|statement|
        matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::TensorPermute(_)))));
    let emission = &emissions[0];
    let context = MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "dead_view",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &kernel,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[2., 4., 6., 8., 10., 12.]
    );
}

#[test]
fn permute_writes_explicit_output_parameter() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let output_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let void = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "output",
        &[
            (0, "x", input_ty),
            (1, "out", output_ty),
            (2, "view", output_ty),
        ],
        &[0, 1],
        vec![
            permute_swap_statement(&[1, 0], 0, 2, output_ty),
            copy_statement(1, 2, output_ty),
        ],
        None,
        vec![],
        void,
        true,
    );
    function.params[1].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::Permute(_)
    ));
    let emission = &emissions[0];
    assert_eq!(emission.signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(emission.signature.output.source_local, Some(MirLocalId(1)));
    let context = MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "output",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &kernel,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[0., 1., 2., 3., 4., 5.]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[0., 3., 1., 4., 2., 5.]
    );
}

#[test]
fn permute_returns_a_temporary_directly() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let output_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let temp = radix_mir::MirTempId(0);
    let mut call = permute_swap_statement(&[1, 0], 0, 1, output_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut call.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let function = device_function(
        1,
        &mut interner,
        "returned_temp",
        &[(0, "x", input_ty)],
        &[0],
        vec![call],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: output_ty,
            span: span(),
        }],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::Permute(_)
    ));
    let emission = &emissions[0];
    let context = MirValidationContext::new(&types);
    let kernel = crate::lane::LaneKernel {
        name: "returned_temp",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &kernel,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[0., 1., 2., 3., 4., 5.]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[0., 3., 1., 4., 2., 5.]
    );
}

#[test]
fn permute_does_not_compose_through_observed_parameter() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let mut function = device_function(
        1,
        &mut interner,
        "observed_param",
        &[(0, "x", input_ty), (1, "p", view_ty), (2, "q", output_ty)],
        &[0],
        vec![
            permute_swap_statement(&[1, 0, 2], 0, 1, view_ty),
            permute_swap_statement(&[0, 2, 1], 1, 2, output_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![],
        output_ty,
        true,
    );
    let link = |f: &MirFunction| {
        crate::kernel_plan::permute_chain_link(
            f,
            &f.blocks[0].statements[0],
            &f.blocks[0].statements[1],
        )
    };
    assert!(link(&function));
    function.params.push(MirParam {
        local: MirLocalId(1),
        name: None,
        ty: view_ty,
        mode: MirParamMode::MutRef,
        span: span(),
    });
    assert!(
        !link(&function),
        "the parameter is independently observable even with one body read"
    );
}

#[test]
fn permute_census_counts_conversion_recovery_reads() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let mut function = device_function(
        1,
        &mut interner,
        "recovery_read",
        &[
            (0, "x", input_ty),
            (1, "p", view_ty),
            (2, "q", output_ty),
            (3, "other", view_ty),
            (4, "converted", view_ty),
        ],
        &[0, 3],
        vec![
            permute_swap_statement(&[1, 0, 2], 0, 1, view_ty),
            permute_swap_statement(&[0, 2, 1], 1, 2, output_ty),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(4))),
                    call: radix_mir::MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(radix_mir::MirConversion {
                            store: None,
                            flavor: radix_mir::MirConversionFlavor::Runtime,
                            source_ty: view_ty,
                            target_ty: view_ty,
                            params: vec![],
                            recovery: Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                            recovery_block: None,
                            struct_defaults: vec![],
                        }),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(3)))],
                        return_ty: view_ty,
                    },
                },
                span: span(),
            },
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![],
        output_ty,
        true,
    );
    // The recovery is outside call.args but is a valid MIR operand and an observer.
    validated(&types, vec![function.clone()]);
    let statements = &function.blocks[0].statements;
    assert!(!crate::kernel_plan::permute_chain_link(
        &function,
        &statements[0],
        &statements[1]
    ));
    function.blocks[0].statements.remove(1);
    assert!(crate::device_program_plans::permute_statement_is_live(
        &function,
        &function.blocks[0].statements[0],
    ));
}

#[test]
fn permute_pointwise_tail_runs_as_a_separate_kernel() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let output_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let function = device_function(
        1,
        &mut interner,
        "permute_add",
        &[(0, "x", input_ty), (1, "p", output_ty), (2, "y", output_ty)],
        &[0],
        vec![
            permute_swap_statement(&[1, 0], 0, 1, output_ty),
            collection_statement(MirCollectionOp::TensorAdd, &[1, 1], 2, output_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::Permute(_)
    ));
    assert_eq!(program.kernels[1].plan, CollectionKernelPlan::Elementwise);
    let buffer = |stage: usize, binding| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap()
            .buffer
            .id
    };
    assert_eq!(
        buffer(0, emissions[0].signature.output.binding),
        buffer(1, emissions[1].signature.input.binding)
    );
    let target = Target::cranelift();
    let mut data = vec![0., 1., 2., 3., 4., 5.];
    for (stage, expected) in [vec![0., 3., 1., 4., 2., 5.], vec![0., 6., 2., 8., 4., 10.]]
        .iter()
        .enumerate()
    {
        let emission = &emissions[stage];
        let restored = emission
            .types
            .clone()
            .map(|snapshot| TypeTable::from_snapshot(snapshot).unwrap());
        let context = MirValidationContext::new(restored.as_ref().unwrap_or(&types));
        let lane = crate::lane::LaneKernel {
            name: "permute_add",
            function: &emission.function,
            signature: &emission.signature,
            context: &context,
            domain: Some(0),
            rank: 2,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let kir = crate::lane::lower_tensor_kernel(
            &lane,
            &program.kernels[stage].plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        radix_kir::validate(&kir, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&data))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
        assert!(run(&kir, &mut memory).unwrap().fault.is_none());
        data = memory.buffer("b1").unwrap().f32s().to_vec();
        assert_eq!(&data, expected);
    }
}

#[test]
fn permute_uses_ceiling_dispatch_for_more_than_one_workgroup() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 17]);
    let output_ty = tensor3(&mut types, [17, 2, 3]);
    let function = device_function(
        1,
        &mut interner,
        "large_permute",
        &[(0, "x", input_ty), (1, "y", output_ty)],
        &[0],
        vec![permute_swap_statement(&[2, 0, 1], 0, 1, output_ty)],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        vec![],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    let unit = &program.kernels[0];
    let shapes: Vec<_> = unit
        .resources
        .iter()
        .map(|r| r.version.shape.clone().unwrap())
        .collect();
    let geometry =
        crate::device_program::launch_geometry::geometry_for_call(unit, &shapes).unwrap();
    assert_eq!(geometry.grid, [2, 1, 1]);
    assert_eq!(geometry.block, [64, 1, 1]);
    let emission = &emissions[0];
    let context = MirValidationContext::new(&types);
    let lane = crate::lane::LaneKernel {
        name: "large_permute",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &lane,
        &unit.plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let input: Vec<_> = (0..102).map(|x| x as f32).collect();
    let expected: Vec<_> = (0..17)
        .flat_map(|z| (0..2).flat_map(move |x| (0..3).map(move |y| (x * 51 + y * 17 + z) as f32)))
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 102));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn permute_does_not_copy_in_place_over_its_source() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let ty = rank2_tensor_ty(&mut types, [3, 3]);
    let void = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "in_place",
        &[(0, "x", ty)],
        &[0],
        vec![permute_swap_statement(&[1, 0], 0, 0, ty)],
        None,
        vec![],
        void,
        true,
    );
    function.params[0].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);
    let built = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &Default::default(),
        None,
    );
    let Err(crate::device_program::DeviceProgramBuildError::Decomposition { detail, .. }) = built
    else {
        panic!("in-place permutation must not alias its input and output");
    };
    assert!(detail.contains("reads its output parameter"), "{detail}");
}

#[test]
fn permute_retains_an_independent_mutable_output_write() {
    for independent_first in [false, true] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
        let view_ty = rank2_tensor_ty(&mut types, [3, 2]);
        let mut function = device_function(
            1,
            &mut interner,
            "independent_write",
            &[
                (0, "x", input_ty),
                (1, "view", view_ty),
                (2, "out", input_ty),
            ],
            &[0, 2],
            if independent_first {
                vec![
                    copy_statement(2, 0, input_ty),
                    permute_swap_statement(&[1, 0], 0, 1, view_ty),
                ]
            } else {
                vec![
                    permute_swap_statement(&[1, 0], 0, 1, view_ty),
                    copy_statement(2, 0, input_ty),
                ]
            },
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            vec![],
            view_ty,
            true,
        );
        function.params[1].mode = MirParamMode::MutRef;
        let validated = validated(&types, vec![function]);
        let (program, semantics, emissions) =
            crate::device_program::build_device_program_with_emissions(
                &validated,
                &interner,
                &MirCompanionMap::default(),
                None,
                DeviceProgramLifetime::SingleRun,
                &fixture_metadata(&validated.program().functions),
                &Default::default(),
                None,
            )
            .unwrap();
        program.validate_with_semantics(&semantics).unwrap();
        assert_eq!(program.kernels.len(), 2);
        let permute_stage = usize::from(independent_first);
        assert!(matches!(
            program.kernels[permute_stage].plan,
            CollectionKernelPlan::Permute(_)
        ));
        assert_eq!(
            program.kernels[1 - permute_stage].plan,
            CollectionKernelPlan::Elementwise
        );
        let target = Target::cranelift();
        let input = [0., 1., 2., 3., 4., 5.];
        for stage in 0..2 {
            let expected = if stage == permute_stage {
                [0., 3., 1., 4., 2., 5.]
            } else {
                input
            };
            let emission = &emissions[stage];
            let stage_types = emission
                .types
                .clone()
                .map(|snapshot| TypeTable::from_snapshot(snapshot).unwrap());
            let context = MirValidationContext::new(stage_types.as_ref().unwrap_or(&types));
            let kernel = crate::lane::LaneKernel {
                name: "independent",
                function: &emission.function,
                signature: &emission.signature,
                context: &context,
                domain: Some(0),
                rank: 2,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            };
            let kir = crate::lane::lower_tensor_kernel(
                &kernel,
                &program.kernels[stage].plan,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap();
            radix_kir::validate(&kir, &target).unwrap();
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_f32(&input))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
            assert!(run(&kir, &mut memory).unwrap().fault.is_none());
            assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
        }
        assert_ne!(
            program.kernels[0].resources[1].buffer.id,
            program.kernels[1].resources[1].buffer.id
        );
        for kernel in &program.kernels {
            let output = kernel
                .resources
                .iter()
                .find(|r| r.access == MirKernelResourceAccess::Write)
                .unwrap();
            assert!(
                program
                    .results
                    .iter()
                    .any(|result| result.buffer.id == output.buffer.id)
            );
        }
    }
}

#[test]
fn permute_preserves_axis_identity_for_equal_extents() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let ty = rank2_tensor_ty(&mut types, [3, 3]);
    let function = device_function(
        1,
        &mut interner,
        "equal_axes",
        &[(0, "x", ty), (1, "y", ty)],
        &[0],
        vec![permute_swap_statement(&[1, 0], 0, 1, ty)],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        vec![],
        ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert!(
        matches!(&program.kernels[0].plan, CollectionKernelPlan::Permute(p) if p.map == [1, 0])
    );
    let emission = &emissions[0];
    let context = MirValidationContext::new(&types);
    let lane = crate::lane::LaneKernel {
        name: "equal_axes",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &lane,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_f32(&[0., 1., 2., 3., 4., 5., 6., 7., 8.]),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 9));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(
        memory.buffer("b1").unwrap().f32s(),
        &[0., 3., 6., 1., 4., 7., 2., 5., 8.]
    );
}

#[test]
fn permute_temp_forward_hands_off_to_row_recipe() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let view_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let temp = radix_mir::MirTempId(0);
    let mut first = permute_swap_statement(&[1, 0], 0, 1, view_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut first.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let forward = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(1),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Temp(temp)),
                ty: view_ty,
                span: span(),
            },
        },
        span: span(),
    };
    let function = device_function(
        1,
        &mut interner,
        "temp_row",
        &[(0, "x", input_ty), (1, "p", view_ty), (2, "y", view_ty)],
        &[0],
        vec![
            first,
            forward,
            collection_statement(MirCollectionOp::TensorSoftmax, &[1], 2, view_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: view_ty,
            span: span(),
        }],
        view_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::Permute(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    let buffer = |stage: usize, binding| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap()
            .buffer
            .id
    };
    assert_eq!(
        buffer(0, emissions[0].signature.output.binding),
        buffer(1, emissions[1].signature.input.binding)
    );
}

#[test]
fn permute_temp_direct_hands_off_to_row_recipe() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let view_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let temp = radix_mir::MirTempId(0);
    let mut first = permute_swap_statement(&[1, 0], 0, 1, view_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut first.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let mut softmax = collection_statement(MirCollectionOp::TensorSoftmax, &[1], 2, view_ty);
    let MirStatementKind::RuntimeCall { call, .. } = &mut softmax.kind else {
        unreachable!()
    };
    call.args[0] = MirOperand::Temp(temp);
    let function = device_function(
        1,
        &mut interner,
        "temp_row_direct",
        &[(0, "x", input_ty), (1, "p", view_ty), (2, "y", view_ty)],
        &[0],
        vec![first, softmax],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: view_ty,
            span: span(),
        }],
        view_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::Permute(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    let buffer = |stage: usize, binding| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap()
            .buffer
            .id
    };
    assert_eq!(
        buffer(0, emissions[0].signature.output.binding),
        buffer(1, emissions[1].signature.input.binding)
    );
    let target = Target::cranelift();
    let emission = &emissions[0];
    let restored = emission
        .types
        .clone()
        .map(|snapshot| TypeTable::from_snapshot(snapshot).unwrap());
    let context = MirValidationContext::new(restored.as_ref().unwrap_or(&types));
    let lane = crate::lane::LaneKernel {
        name: "temp_row_direct",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let copy = crate::lane::lower_tensor_kernel(
        &lane,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&copy, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[0., 1., 2., 3., 4., 5.]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&copy, &mut memory).unwrap().fault.is_none());
    let scratch = memory.buffer("b1").unwrap().f32s().to_vec();
    assert_eq!(scratch, [0., 3., 1., 4., 2., 5.]);
    let operands = crate::recipes::row_operands(&emissions[1], &program.kernels[1].plan).unwrap();
    let elems = std::collections::BTreeMap::from([
        (operands.input, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let rows = crate::recipes::lower_row_kernel(
        "temp_row_softmax",
        &program.kernels[1].plan,
        &operands,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    assert_eq!(rows.len(), 1);
    radix_kir::validate(&rows[0], &target).unwrap();
    let input_name = crate::recipes::buffer_name(operands.input);
    let output_name = crate::recipes::buffer_name(operands.output);
    let mut memory = Memory::new()
        .with_buffer(&input_name, Buffer::from_f32(&scratch))
        .with_buffer(&output_name, Buffer::zeroed(ScalarType::F32, 6));
    assert!(run(&rows[0], &mut memory).unwrap().fault.is_none());
    let low = 1.0f32 / (1.0 + 3.0f32.exp());
    for (actual, expected) in memory.buffer(&output_name).unwrap().f32s().iter().zip([
        low,
        1.0 - low,
        low,
        1.0 - low,
        low,
        1.0 - low,
    ]) {
        assert!(actual.is_finite() && (actual - expected).abs() < 1e-6);
    }
}

#[test]
fn permute_composes_direct_temporary_views() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let temp = radix_mir::MirTempId(0);
    let mut first = permute_swap_statement(&[1, 0, 2], 0, 1, view_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut first.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let mut second = permute_swap_statement(&[0, 2, 1], 1, 2, output_ty);
    let MirStatementKind::RuntimeCall { call, .. } = &mut second.kind else {
        unreachable!()
    };
    call.args[0] = MirOperand::Temp(temp);
    let function = device_function(
        1,
        &mut interner,
        "temp_compose",
        &[(0, "x", input_ty), (1, "p", view_ty), (2, "q", output_ty)],
        &[0],
        vec![first, second],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: view_ty,
            span: span(),
        }],
        output_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 1);
    assert!(
        matches!(&program.kernels[0].plan, CollectionKernelPlan::Permute(p) if p.dims == [2, 3, 4] && p.map == [1, 2, 0])
    );
    let emission = &emissions[0];
    let restored = emission
        .types
        .clone()
        .map(|snapshot| TypeTable::from_snapshot(snapshot).unwrap());
    let context = MirValidationContext::new(restored.as_ref().unwrap_or(&types));
    let lane = crate::lane::LaneKernel {
        name: "temp_compose",
        function: &emission.function,
        signature: &emission.signature,
        context: &context,
        domain: Some(0),
        rank: 3,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let kir = crate::lane::lower_tensor_kernel(
        &lane,
        &program.kernels[0].plan,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    radix_kir::validate(&kir, &target).unwrap();
    let input: Vec<_> = (0..24).map(|x| x as f32).collect();
    let expected: Vec<_> = (0..3)
        .flat_map(|y| (0..4).flat_map(move |z| (0..2).map(move |x| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&input))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
    assert!(run(&kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(memory.buffer("b1").unwrap().f32s(), expected);
}

#[test]
fn permute_temporary_observed_before_second_view_is_not_bypassed() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = tensor3(&mut types, [2, 3, 4]);
    let view_ty = tensor3(&mut types, [3, 2, 4]);
    let output_ty = tensor3(&mut types, [3, 4, 2]);
    let tuple_ty =
        MirType::semantic(types.tuple(vec![view_ty.semantic_id(), output_ty.semantic_id()]));
    let temp = radix_mir::MirTempId(1);
    let mut first = permute_swap_statement(&[1, 0, 2], 0, 1, view_ty);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut first.kind else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(temp));
    let mut second = permute_swap_statement(&[0, 2, 1], 1, 2, output_ty);
    let MirStatementKind::RuntimeCall { call, .. } = &mut second.kind else {
        unreachable!()
    };
    call.args[0] = MirOperand::Temp(temp);
    let (mut construct, tuple_temp) = tuple_construct(&[1, 2], tuple_ty);
    let MirStatementKind::Construct { aggregate, .. } = &mut construct.kind else {
        unreachable!()
    };
    let radix_mir::MirAggregateFields::Ordered(items) = &mut aggregate.fields else {
        unreachable!()
    };
    items[0] = radix_mir::MirAggregateItem::Operand(MirOperand::Temp(temp));
    let function = device_function(
        1,
        &mut interner,
        "temp_observed",
        &[(0, "x", input_ty), (1, "p", view_ty), (2, "q", output_ty)],
        &[0],
        vec![first, second, construct],
        Some(MirOperand::Temp(tuple_temp)),
        vec![
            radix_mir::MirTemp {
                id: tuple_temp,
                ty: tuple_ty,
                span: span(),
            },
            radix_mir::MirTemp {
                id: temp,
                ty: view_ty,
                span: span(),
            },
        ],
        tuple_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &Default::default(),
            None,
        )
        .unwrap();
    program.validate_with_semantics(&semantics).unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(
        matches!(&program.kernels[0].plan, CollectionKernelPlan::Permute(p) if p.map == [1, 0, 2])
    );
    assert!(
        matches!(&program.kernels[1].plan, CollectionKernelPlan::Permute(p) if p.map == [0, 2, 1])
    );
    let buffer = |stage: usize, binding| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|r| r.binding.binding == binding)
            .unwrap()
            .buffer
            .id
    };
    assert_eq!(
        buffer(0, emissions[0].signature.output.binding),
        buffer(1, emissions[1].signature.input.binding)
    );
    assert_ne!(
        buffer(0, emissions[0].signature.output.binding),
        buffer(1, emissions[1].signature.output.binding)
    );
    for stage in 0..2 {
        let id = buffer(stage, emissions[stage].signature.output.binding);
        assert!(
            program.results.iter().any(|result| result.buffer.id == id),
            "missing observed temporary stage {stage}"
        );
    }
    let first_expected: Vec<_> = (0..3)
        .flat_map(|y| (0..2).flat_map(move |x| (0..4).map(move |z| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let second_expected: Vec<_> = (0..3)
        .flat_map(|y| (0..4).flat_map(move |z| (0..2).map(move |x| (x * 12 + y * 4 + z) as f32)))
        .collect();
    let target = Target::cranelift();
    let mut source: Vec<_> = (0..24).map(|x| x as f32).collect();
    for (stage, expected) in [first_expected, second_expected].iter().enumerate() {
        let emission = &emissions[stage];
        let restored = emission
            .types
            .clone()
            .map(|snapshot| TypeTable::from_snapshot(snapshot).unwrap());
        let context = MirValidationContext::new(restored.as_ref().unwrap_or(&types));
        let lane = crate::lane::LaneKernel {
            name: "temp_observed",
            function: &emission.function,
            signature: &emission.signature,
            context: &context,
            domain: Some(0),
            rank: 3,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        };
        let kir = crate::lane::lower_tensor_kernel(
            &lane,
            &program.kernels[stage].plan,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        radix_kir::validate(&kir, &target).unwrap();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&source))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 24));
        assert!(run(&kir, &mut memory).unwrap().fault.is_none());
        source = memory.buffer("b1").unwrap().f32s().to_vec();
        assert_eq!(&source, expected);
    }
}

#[test]
fn permute_does_not_compose_through_an_observed_statement_value() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let source = tensor3(&mut types, [2, 3, 4]);
    let view = tensor3(&mut types, [3, 2, 4]);
    let output = tensor3(&mut types, [3, 4, 2]);
    let forward = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(101),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                    MirLocalId(1),
                ))),
                ty: view,
                span: span(),
            },
        },
        span: span(),
    };
    let observation = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(4)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(102),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Value(radix_mir::MirValueId(
                    101,
                ))),
                ty: view,
                span: span(),
            },
        },
        span: span(),
    };
    let function = device_function(
        1,
        &mut interner,
        "observed_value",
        &[
            (0, "x", source),
            (1, "p", view),
            (2, "forward", view),
            (3, "q", output),
            (4, "observed", view),
        ],
        &[0],
        vec![
            permute_swap_statement(&[1, 0, 2], 0, 1, view),
            forward,
            permute_swap_statement(&[0, 2, 1], 2, 3, output),
            observation,
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        vec![],
        output,
        true,
    );
    validated(&types, vec![function.clone()]);
    assert!(!crate::kernel_plan::permute_chain_link(
        &function,
        &function.blocks[0].statements[0],
        &function.blocks[0].statements[2],
    ));
}
