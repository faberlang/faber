use super::*;
use crate::product::RightLayout;
use crate::product_recipe::{lower_product_kernel, product_operands};
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, run};

fn tensor(types: &mut TypeTable, dims: &[u64]) -> MirType {
    let element = f32(types).semantic_id();
    let dims = dims
        .iter()
        .map(|&n| types.intern_index(IndexExpr::Literal(n)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

fn select_slab(statement: &mut MirStatement) {
    let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind else {
        unreachable!()
    };
    let MirOperand::Place(place) = &mut call.args[0] else {
        unreachable!()
    };
    place
        .projections
        .push(radix_mir::MirProjection::Index(MirOperand::Constant(
            radix_mir::MirConstant::Int(1),
        )));
}

#[test]
fn permute_product_reads_the_original_projected_backing() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let backing = tensor(&mut types, &[2, 7, 2, 5]);
    let intermediate = tensor(&mut types, &[2, 7, 5]);
    let logical = tensor(&mut types, &[2, 5, 7]);
    let left_ty = tensor(&mut types, &[2, 2, 3, 5]);
    let result = tensor(&mut types, &[2, 2, 3, 7]);
    let mut select = permute_swap_statement(&[1, 0, 2], 0, 2, intermediate);
    select_slab(&mut select);
    let function = device_function(
        1,
        &mut interner,
        "strided_product",
        &[
            (0, "w", backing),
            (1, "a", left_ty),
            (2, "p", intermediate),
            (3, "q", logical),
            (4, "y", result),
            (5, "forward", intermediate),
        ],
        &[0, 1],
        vec![
            select,
            copy_statement(5, 2, intermediate),
            permute_swap_statement(&[0, 2, 1], 5, 3, logical),
            collection_statement(MirCollectionOp::TensorMatMul, &[1, 3], 4, result),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
        vec![],
        result,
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
    assert_eq!(program.launches.len(), 1);
    let [unit] = program.kernels.as_slice() else {
        panic!("unexpected permutation materialization")
    };
    let CollectionKernelPlan::TiledMatMul(plan) = &unit.plan else {
        panic!("not a product")
    };
    assert_eq!((plan.batch, plan.right_batch), (4, 2));
    let view = plan.right_view.as_ref().unwrap();
    assert_eq!(view.source, MirLocalId(0));
    assert_eq!(view.view.dims(), [2, 5, 7]);
    assert_eq!(view.view.strides(), [5, 1, 10]);
    assert_eq!(view.view.offset(), 70);
    assert_eq!(
        crate::recipes::recipe_of_plan(&unit.plan).unwrap(),
        crate::recipes::Recipe::Product
    );
    let emission = &emissions[0];
    let operands = product_operands(emission, &unit.plan).unwrap();
    assert_eq!(
        operands.layout,
        RightLayout::Strided {
            stride_batch: 5,
            stride_k: 1,
            stride_n: 10,
            offset: 70
        }
    );
    assert_eq!(
        emission.signature.extra_inputs[0].source_local,
        Some(MirLocalId(0))
    );
    assert_eq!(operands.right, emission.signature.extra_inputs[0].binding);
    assert_eq!(unit.resources.len(), 3);
    let resource = unit
        .resources
        .iter()
        .find(|r| r.binding.binding == operands.right)
        .unwrap();
    assert_eq!(resource.version.shape.as_deref(), Some(&[2, 7, 2, 5][..]));
    assert_eq!(resource.version.element_count, 140);
    assert_eq!(resource.buffer.role, BufferRole::Input);
    assert_eq!(resource.buffer.name, "w");
    let mut shapes = unit
        .resources
        .iter()
        .map(|r| r.version.shape.clone().unwrap())
        .collect::<Vec<_>>();
    assert!(crate::device_program::launch_geometry::geometry_for_call(unit, &shapes).is_ok());
    shapes[1] = vec![2, 5, 7, 2]; // Same flat count, wrong physical layout.
    assert!(crate::device_program::launch_geometry::geometry_for_call(unit, &shapes).is_err());

    let target = Target::cranelift();
    let elems = [operands.left, operands.right, operands.output]
        .map(|binding| (binding, ScalarType::F32))
        .into_iter()
        .collect();
    let kir = lower_product_kernel(
        &unit.entry,
        &unit.plan,
        operands.clone(),
        None,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    let [kir] = kir.as_slice() else {
        panic!("unexpected product classes")
    };
    assert_eq!(kir.stages.len(), 1);
    assert!(kir.scratch.is_empty());
    radix_kir::validate(kir, &target).unwrap();
    let backing: Vec<_> = (0..140).map(|i| (i + 1) as f32).collect();
    let left: Vec<_> = (0..60).map(|i| (i % 7 + 1) as f32).collect();
    let dense: Vec<_> = (0..2)
        .flat_map(|b| (0..5).flat_map(move |p| (0..7).map(move |c| 70 + (c * 2 + b) * 5 + p)))
        .map(|i| backing[i])
        .collect();
    let mut expected = Vec::new();
    for b in 0..4 {
        for row in 0..3 {
            for c in 0..7 {
                expected.push(
                    (0..5)
                        .map(|p| left[(b * 3 + row) * 5 + p] * dense[((b / 2) * 5 + p) * 7 + c])
                        .sum::<f32>(),
                );
            }
        }
    }
    let mut memory = Memory::new()
        .with_buffer(
            &crate::recipes::buffer_name(operands.left),
            Buffer::from_f32(&left),
        )
        .with_buffer(
            &crate::recipes::buffer_name(operands.right),
            Buffer::from_f32(&backing),
        )
        .with_buffer(
            &crate::recipes::buffer_name(operands.output),
            Buffer::zeroed(ScalarType::F32, expected.len()),
        );
    assert!(run(kir, &mut memory).unwrap().fault.is_none());
    assert_eq!(
        memory
            .buffer(&crate::recipes::buffer_name(operands.output))
            .unwrap()
            .f32s(),
        expected
    );
}

#[test]
fn permute_product_materializes_an_independently_returned_right_operand() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let backing = tensor(&mut types, &[7, 5, 2]);
    let logical = tensor(&mut types, &[2, 5, 7]);
    let left = tensor(&mut types, &[2, 3, 5]);
    let result = tensor(&mut types, &[2, 3, 7]);
    let tuple = MirType::semantic(types.tuple(vec![logical.semantic_id(), result.semantic_id()]));
    let (construct, temp) = tuple_construct(&[2, 3], tuple);
    let function = device_function(
        1,
        &mut interner,
        "observed_right",
        &[
            (0, "w", backing),
            (1, "a", left),
            (2, "observed", logical),
            (3, "y", result),
        ],
        &[1, 0],
        vec![
            permute_swap_statement(&[2, 1, 0], 0, 2, logical),
            collection_statement(MirCollectionOp::TensorMatMul, &[1, 2], 3, result),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: tuple,
            span: span(),
        }],
        tuple,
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
    let [copy, product] = program.kernels.as_slice() else {
        panic!("expected the copy and product")
    };
    assert!(matches!(&copy.plan, CollectionKernelPlan::Permute(plan) if plan.map == [2, 1, 0]));
    let operands = product_operands(&emissions[1], &product.plan).unwrap();
    assert_eq!(operands.layout, RightLayout::RowMajor);
    let materialized = copy
        .resources
        .iter()
        .find(|r| r.access == MirKernelResourceAccess::Write)
        .unwrap();
    let right = product
        .resources
        .iter()
        .find(|r| r.binding.binding == operands.right)
        .unwrap();
    assert_eq!(materialized.buffer.id, right.buffer.id);
    assert!(
        program
            .results
            .iter()
            .any(|result| result.buffer.id == materialized.buffer.id)
    );
}

#[test]
fn permute_projected_return_names_unsupported_materialization() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let backing = tensor(&mut types, &[2, 7, 5, 2]);
    let logical = tensor(&mut types, &[2, 5, 7]);
    let mut select = permute_swap_statement(&[2, 1, 0], 0, 1, logical);
    select_slab(&mut select);
    let function = device_function(
        1,
        &mut interner,
        "observed_projected",
        &[(0, "w", backing), (1, "observed", logical)],
        &[0],
        vec![select],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        vec![],
        logical,
        true,
    );
    let validated = validated(&types, vec![function]);
    let error = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &Default::default(),
        None,
    )
    .unwrap_err();
    assert!(
        matches!(error, crate::device_program::DeviceProgramBuildError::Decomposition { detail, .. }
        if detail.contains("a projected tensor permute without an in-place consumer or materialization"))
    );
}

#[test]
fn permute_product_materializes_nonuniform_flat_batch_strides() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let backing = tensor(&mut types, &[3, 2, 5, 7]);
    let logical = tensor(&mut types, &[2, 3, 5, 7]);
    let left = tensor(&mut types, &[2, 3, 4, 5]);
    let result = tensor(&mut types, &[2, 3, 4, 7]);
    let function = device_function(
        1,
        &mut interner,
        "nonuniform_batch",
        &[
            (0, "w", backing),
            (1, "a", left),
            (2, "view", logical),
            (3, "y", result),
        ],
        &[1, 0],
        vec![
            permute_swap_statement(&[1, 0, 2, 3], 0, 2, logical),
            collection_statement(MirCollectionOp::TensorMatMul, &[1, 2], 3, result),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        vec![],
        result,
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
    let [copy, product] = program.kernels.as_slice() else {
        panic!("expected the copy and product")
    };
    assert!(matches!(&copy.plan, CollectionKernelPlan::Permute(plan) if plan.map == [1, 0, 2, 3]));
    let operands = product_operands(&emissions[1], &product.plan).unwrap();
    assert_eq!(operands.layout, RightLayout::RowMajor);
    let materialized = copy
        .resources
        .iter()
        .find(|r| r.access == MirKernelResourceAccess::Write)
        .unwrap();
    let right = product
        .resources
        .iter()
        .find(|r| r.binding.binding == operands.right)
        .unwrap();
    assert_eq!(materialized.buffer.id, right.buffer.id);
}
