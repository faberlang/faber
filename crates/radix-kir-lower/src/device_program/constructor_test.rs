// Fixture casts are small known-in-range numbers.
#![allow(clippy::cast_possible_truncation)]
use crate::device_program::build_device_program;
use crate::device_program::cycle_from;
use crate::device_program::{
    BufferId, BufferLifetime, BufferRole, DeviceGradientLink, DeviceProgram, DeviceProgramLifetime,
    DeviceStepSource, DeviceTrainableParam, DeviceTrainingFacts, LaunchId, ObservationCadence,
    TrainingLeafPath,
};
use crate::device_semantics::{
    DeviceSemantics, LosslessMirCompanionEntry, MirCompanionSelectedInput,
    MirCompanionSelectedOutput, SemanticValueOrigin,
};
use crate::kernel_plan::CollectionKernelPlan;
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_mir::abi::{MirKernelResourceAccess, MirKernelResourceKind};
use radix_mir::device::MirCompanionMap;
use radix_mir::device::{
    MirDeviceFunctionMetadata, MirDeviceFunctionMetadataMap, MirRefusedBackends,
};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCollectionOp, MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility,
    MirIntrinsic, MirKernelShaderStage, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirSyntheticFunctionIdentity, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
    ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

fn f32(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn rank1_tensor_ty(types: &mut TypeTable, count: u64) -> MirType {
    let f32_id = f32(types).semantic_id();
    let len = types.intern_index(IndexExpr::Literal(count));
    MirType::semantic(types.intern(Type::Tensor(f32_id, len)))
}

fn u32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32))
}

fn vacuum_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Primitive(Primitive::Void)))
}

/// `out[id] ← value` — the indexed store that makes a vacuum-return kernel
/// an indexed-view kernel (the ABI's output param carries the store target's
/// identity).
fn index_store_statement(out: u32, index: u32, value: u32, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: radix_mir::MirPlaceBase::Local(MirLocalId(out)),
                projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                    MirPlace::local(MirLocalId(index)),
                ))],
            },
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(0),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                    MirLocalId(value),
                ))),
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

/// `destination ← source` — a plain copy of a local into another local or an
/// output parameter (`y ⇇ d`).
fn copy_statement(destination: u32, source: u32, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(destination)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(destination),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                    MirLocalId(source),
                ))),
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

pub(super) fn rank2_tensor_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f32_id = f32(types).semantic_id();
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
}

/// A rank-2 `f32` tensor whose axes are bound at run time: each entry is the
/// scalar-parameter id of a `RuntimeExtentId::ScalarParameter` extent.
fn rank2_tensor_ty_runtime(types: &mut TypeTable, dims: [u32; 2]) -> MirType {
    let f32_id = f32(types).semantic_id();
    let dim_ids = dims
        .iter()
        .map(|&parameter| {
            types.intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::ScalarParameter { parameter },
            ))
        })
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
}

fn span() -> Span {
    Span::default()
}

pub(super) fn collection_statement(
    op: MirCollectionOp,
    args: &[u32],
    destination: u32,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: args
                    .iter()
                    .map(|&local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                    .collect(),
                return_ty: ty,
            },
        },
        span: span(),
    }
}

fn axis_sum_statement(source: u32, destination: u32, axis: i64, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(source))),
                    MirOperand::Constant(radix_mir::MirConstant::Int(axis)),
                ],
                return_ty: ty,
            },
        },
        span: span(),
    }
}

/// A tuple-construct statement binding `locals` into a fresh temp, plus the
/// temp's id — the multi-output return shape the ABI flattens into distinct
/// output resources.
pub(super) fn tuple_construct(locals: &[u32], ty: MirType) -> (MirStatement, radix_mir::MirTempId) {
    let temp = radix_mir::MirTempId(0);
    (
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(temp),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty,
                    fields: MirAggregateFields::Ordered(
                        locals
                            .iter()
                            .map(|&local| {
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                    MirLocalId(local),
                                )))
                            })
                            .collect(),
                    ),
                },
            },
            span: span(),
        },
        temp,
    )
}

/// Assemble a single-block function from params (named, in order) and
/// statements; every statement destination is typed in the locals table from
/// its producing statement's return type (the plan/signature passes read the
/// preserved local tables).
#[allow(clippy::too_many_arguments)]
pub(super) fn device_function(
    id: u32,
    interner: &mut Interner,
    name: &str,
    named_locals: &[(u32, &str, MirType)],
    params: &[u32],
    statements: Vec<MirStatement>,
    return_operand: Option<MirOperand>,
    temps: Vec<radix_mir::MirTemp>,
    return_ty: MirType,
    compute: bool,
) -> MirFunction {
    let locals = named_locals
        .iter()
        .map(|&(id, name, ty)| MirLocal {
            id: MirLocalId(id),
            name: Some(interner.intern(name)),
            ty,
            mutable: false,
            span: span(),
        })
        .collect::<Vec<_>>();
    // Statement destinations beyond the named table default to the function
    // return type (fixtures type every producer explicitly or return it).
    let param_ty = |wanted: u32| {
        named_locals
            .iter()
            .find(|&&(id, _, _)| id == wanted)
            .map_or(return_ty, |&(_, _, ty)| ty)
    };
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: Some(interner.intern(name)),
        params: params
            .iter()
            .map(|&id| MirParam {
                local: MirLocalId(id),
                name: named_locals
                    .iter()
                    .find(|&&(local, _, _)| local == id)
                    .map(|&(_, name, _)| interner.intern(name)),
                ty: param_ty(id),
                mode: MirParamMode::Owned,
                span: span(),
            })
            .collect(),
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(return_operand),
                span: span(),
            },
            span: span(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: compute.then_some(MirKernelShaderStage::Compute),
        span: span(),
    }
}

/// Explicit carrier rows for the fixture's compute-stage functions: under
/// the KCM-05 explicit-facts admission law a fixture declares its device
/// kernels through the carrier (public rows — the named-entry analog) instead
/// of relying on the compute stage alone.
pub(super) fn fixture_metadata(functions: &[MirFunction]) -> MirDeviceFunctionMetadataMap {
    functions
        .iter()
        .filter(|function| function.shader_stage == Some(MirKernelShaderStage::Compute))
        .map(|function| {
            (
                function.id,
                MirDeviceFunctionMetadata {
                    identity: MirSyntheticFunctionIdentity {
                        parent: MirFunctionId(0),
                        ordinal: 0,
                    },
                    role: radix_mir::MirDeviceRole::Kernel,
                    shader_stage: MirKernelShaderStage::Compute,
                    visibility: MirFunctionVisibility::Public,
                    origin: MirFunctionOrigin::Source,
                    lane_domain_local: None,
                    lane_domain_field: None,
                    lane_region_mode: Default::default(),
                    group_outer_axes: None,
                    refused_backends: MirRefusedBackends::default(),
                    width_refusal: None,
                    tier: radix_mir::device::KernelTier::Default,
                    prelaunch: None,
                    symbol_suffix: None,
                    hidden_size_start: None,
                },
            )
        })
        .collect()
}

pub(super) fn validated(types: &TypeTable, functions: Vec<MirFunction>) -> ValidatedMir<'_> {
    ValidatedMir::new(MirProgram { functions }, MirValidationContext::new(types))
        .expect("the constructor fixture validates")
}

#[test]
fn read_only_vacuum_kernel_builds_a_single_lane_program() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 4);
    let function = device_function(
        1,
        &mut interner,
        "read_only",
        &[(0, "a", tensor), (1, "b", tensor)],
        &[0, 1],
        Vec::new(),
        None,
        Vec::new(),
        vacuum_ty(&mut types),
        true,
    );
    let validated = validated(&types, vec![function]);
    let metadata = fixture_metadata(&validated.program().functions);

    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect("a read-only void kernel materializes as one sequential kernel");

    assert_eq!(program.kernels.len(), 1);
    let kernel = &program.kernels[0];
    assert_eq!(kernel.plan, CollectionKernelPlan::SingleLane);
    assert_eq!(kernel.resources.len(), 2);
    assert!(
        kernel
            .resources
            .iter()
            .all(|resource| resource.access == MirKernelResourceAccess::Read),
        "a read-only kernel carries no write slot"
    );
    assert!(
        program.results.is_empty(),
        "a void kernel observes no output buffer"
    );
    assert_eq!(kernel.launch.dispatch_size.x, 1);
    assert_eq!(kernel.launch.workgroup.x, 1);
}

/// The constructor's launch rows follow the same explicit visibility gate
/// as HIR entry-role selection: a public named entry is materialized, while an
/// unmarked named helper stays available only to composition and never reaches
/// the program's kernel, launch, or ABI rows.
#[test]
fn constructor_excludes_private_named_helpers_from_device_program() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let scalar = f32(&mut types);
    let mut public = device_function(
        1,
        &mut interner,
        "public_entry",
        &[(0, "value", scalar)],
        &[0],
        Vec::new(),
        Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
        Vec::new(),
        scalar,
        true,
    );
    public.source = Some(DefId(1));
    let mut private = device_function(
        2,
        &mut interner,
        "private_helper",
        &[(0, "value", scalar)],
        &[0],
        Vec::new(),
        Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
        Vec::new(),
        scalar,
        true,
    );
    private.source = Some(DefId(2));
    let validated = validated(&types, vec![public, private]);
    let mut metadata = fixture_metadata(&validated.program().functions);
    metadata
        .get_mut(&MirFunctionId(2))
        .expect("private named helper has a source metadata row")
        .visibility = MirFunctionVisibility::Private;

    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect("public named entry materializes");

    assert_eq!(
        program.kernels.len(),
        1,
        "only the public entry has a kernel row"
    );
    assert_eq!(program.kernels[0].function, MirFunctionId(1));
    // ca2499dc: the entry is the compiler-owned `k<function id>`; the
    // author's `public_entry` spelling never reaches device source.
    assert_eq!(program.kernels[0].entry, "k1");
    assert_eq!(
        program.launches.len(),
        1,
        "only the public entry is launched"
    );
    assert_eq!(
        program.results.len(),
        1,
        "only the public entry has ABI results"
    );
    assert!(
        program
            .kernels
            .iter()
            .all(|kernel| kernel.function != MirFunctionId(2)),
        "private named helper must be absent from kernel/ABI rows"
    );
}

#[test]
fn constructor_rejects_conflicting_shapes_for_one_buffer_version() {
    let first = vec![2, 3];
    let second = vec![3, 2];
    let error = crate::device_program::reconcile_resource_shapes([
        (BufferId(7), Some(first.as_slice())),
        (BufferId(7), None),
        (BufferId(7), Some(second.as_slice())),
    ])
    .expect_err("one buffer version cannot carry contradictory shape facts");
    assert!(matches!(
        error,
        crate::device_program::DeviceProgramBuildError::BufferShape {
            buffer: BufferId(7),
            first,
            second,
        } if first == "Some([2, 3])" && second == "Some([3, 2])"
    ));
}

#[test]
fn multiple_reductions_construct_output_resources_with_their_own_shapes() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let matrix = rank2_tensor_ty(&mut types, [2, 3]);
    let rows = rank1_tensor_ty(&mut types, 3);
    let columns = rank1_tensor_ty(&mut types, 2);
    let tuple_ty = MirType::semantic(types.tuple(vec![
        rows.semantic_id(),
        rows.semantic_id(),
        columns.semantic_id(),
    ]));
    let (construct, tuple_temp) = tuple_construct(&[1, 2, 3], tuple_ty);
    let function = device_function(
        1,
        &mut interner,
        "three_reductions",
        &[
            (0, "source", matrix),
            (1, "rows_first", rows),
            (2, "rows_second", rows),
            (3, "columns", columns),
        ],
        &[0],
        vec![
            axis_sum_statement(0, 1, 0, rows),
            axis_sum_statement(0, 2, 0, rows),
            axis_sum_statement(0, 3, 1, columns),
            construct,
        ],
        Some(MirOperand::Temp(tuple_temp)),
        vec![radix_mir::MirTemp {
            id: tuple_temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let metadata = fixture_metadata(&validated.program().functions);
    let (program, _) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect("multiple reductions must materialize distinct output shapes");

    assert!(program.kernels.len() >= 2, "{:#?}", program.kernels);
    let outputs = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .collect::<Vec<_>>();
    assert_eq!(outputs.len(), 3);
    assert_ne!(outputs[0].buffer.id, outputs[1].buffer.id);
    assert_ne!(outputs[0].buffer.id, outputs[2].buffer.id);
    assert_ne!(outputs[1].buffer.id, outputs[2].buffer.id);
    let output_shapes = outputs
        .iter()
        .map(|output| {
            assert_eq!(output.version.version, 1);
            output.version.shape.clone()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        output_shapes,
        vec![Some(vec![3]), Some(vec![3]), Some(vec![2])]
    );
}

#[test]
fn split_recipes_constructs_axis_reductions_over_distinct_input_shapes() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let matrix = rank2_tensor_ty(&mut types, [2, 3]);
    let repeated_matrix = rank2_tensor_ty(&mut types, [5, 3]);
    let other_matrix = rank2_tensor_ty(&mut types, [4, 2]);
    let rows = rank1_tensor_ty(&mut types, 3);
    let columns = rank1_tensor_ty(&mut types, 4);
    let tuple_ty = MirType::semantic(types.tuple(vec![
        rows.semantic_id(),
        rows.semantic_id(),
        columns.semantic_id(),
    ]));
    let (construct, tuple_temp) = tuple_construct(&[1, 2, 3], tuple_ty);
    let function = device_function(
        1,
        &mut interner,
        "three_reductions",
        &[
            (0, "source", matrix),
            (1, "rows_first", rows),
            (2, "rows_second", rows),
            (3, "columns", columns),
            (4, "other_source", other_matrix),
            (5, "repeated_source", repeated_matrix),
        ],
        &[0, 4, 5],
        vec![
            axis_sum_statement(0, 1, 0, rows),
            axis_sum_statement(5, 2, 0, rows),
            axis_sum_statement(4, 3, 1, columns),
            construct,
        ],
        Some(MirOperand::Temp(tuple_temp)),
        vec![radix_mir::MirTemp {
            id: tuple_temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let metadata = fixture_metadata(&validated.program().functions);
    let mut options = crate::device_program::DeviceProgramBuildOptions::default();
    options.split_recipes = true;
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &metadata,
            &options,
            None,
        )
        .expect("multiple reductions must materialize distinct output shapes");

    assert!(program.kernels.len() >= 2, "{:#?}", program.kernels);
    for (local, shape) in [(0, vec![2, 3]), (5, vec![5, 3]), (4, vec![4, 2])] {
        let resource = emissions
            .iter()
            .zip(&program.kernels)
            .find_map(|(emission, kernel)| {
                std::iter::once(&emission.signature.input)
                    .chain(&emission.signature.extra_inputs)
                    .find(|binding| binding.source_local == Some(MirLocalId(local)))
                    .and_then(|binding| {
                        kernel.resources.iter().find(|resource| {
                            resource.binding.group == binding.group
                                && resource.binding.binding == binding.binding
                        })
                    })
            })
            .expect("each reduction source has a resource");
        assert_eq!(resource.version.version, 1);
        assert_eq!(resource.version.shape, Some(shape));
    }
    let outputs = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .collect::<Vec<_>>();
    assert_eq!(outputs.len(), 3);
    assert_ne!(outputs[0].buffer.id, outputs[1].buffer.id);
    assert_ne!(outputs[0].buffer.id, outputs[2].buffer.id);
    assert_ne!(outputs[1].buffer.id, outputs[2].buffer.id);
    let output_shapes = outputs
        .iter()
        .map(|output| {
            assert_eq!(output.version.version, 1);
            output.version.shape.clone()
        })
        .collect::<Vec<_>>();
    assert_eq!(
        output_shapes,
        vec![Some(vec![3]), Some(vec![3]), Some(vec![4])]
    );
    program
        .validate_with_semantics(&semantics)
        .expect("reduction resources pass the shared semantic gate");
}

#[test]
fn split_recipes_constructs_full_sums_over_distinct_input_shapes() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let matrix = rank2_tensor_ty(&mut types, [2, 3]);
    let repeated_matrix = rank2_tensor_ty(&mut types, [5, 3]);
    let other_matrix = rank2_tensor_ty(&mut types, [4, 2]);
    let rows = f32(&mut types);
    let columns = rows;
    let tuple_ty = MirType::semantic(types.tuple(vec![
        rows.semantic_id(),
        rows.semantic_id(),
        columns.semantic_id(),
    ]));
    let (construct, tuple_temp) = tuple_construct(&[1, 2, 3], tuple_ty);
    let function = device_function(
        1,
        &mut interner,
        "three_reductions",
        &[
            (0, "source", matrix),
            (1, "rows_first", rows),
            (2, "rows_second", rows),
            (3, "columns", columns),
            (4, "other_source", other_matrix),
            (5, "repeated_source", repeated_matrix),
        ],
        &[0, 4, 5],
        vec![
            collection_statement(MirCollectionOp::Sum, &[0], 1, rows),
            collection_statement(MirCollectionOp::Sum, &[5], 2, rows),
            collection_statement(MirCollectionOp::Sum, &[4], 3, columns),
            construct,
        ],
        Some(MirOperand::Temp(tuple_temp)),
        vec![radix_mir::MirTemp {
            id: tuple_temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        true,
    );
    let validated = validated(&types, vec![function]);
    let metadata = fixture_metadata(&validated.program().functions);
    let mut options = crate::device_program::DeviceProgramBuildOptions::default();
    options.split_recipes = true;
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &metadata,
            &options,
            None,
        )
        .expect("multiple reductions must materialize distinct output shapes");

    assert!(program.kernels.len() >= 2, "{:#?}", program.kernels);
    for (local, shape) in [(0, vec![2, 3]), (5, vec![5, 3]), (4, vec![4, 2])] {
        let resource = emissions
            .iter()
            .zip(&program.kernels)
            .find_map(|(emission, kernel)| {
                std::iter::once(&emission.signature.input)
                    .chain(&emission.signature.extra_inputs)
                    .find(|binding| binding.source_local == Some(MirLocalId(local)))
                    .and_then(|binding| {
                        kernel.resources.iter().find(|resource| {
                            resource.binding.group == binding.group
                                && resource.binding.binding == binding.binding
                        })
                    })
            })
            .expect("each reduction source has a resource");
        assert_eq!(resource.version.version, 1);
        assert_eq!(resource.version.shape, Some(shape));
    }
    let outputs = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter())
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .collect::<Vec<_>>();
    assert_eq!(outputs.len(), 3);
    assert_ne!(outputs[0].buffer.id, outputs[1].buffer.id);
    assert_ne!(outputs[0].buffer.id, outputs[2].buffer.id);
    assert_ne!(outputs[1].buffer.id, outputs[2].buffer.id);
    let output_shapes = outputs
        .iter()
        .map(|output| {
            assert_eq!(output.version.version, 1);
            output.version.shape.clone()
        })
        .collect::<Vec<_>>();
    assert_eq!(output_shapes, vec![None, None, None]);
    program
        .validate_with_semantics(&semantics)
        .expect("reduction resources pass the shared semantic gate");
}

#[test]
fn constructor_returns_program_and_semantics_from_validated_mir() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let scalar = f32(&mut types);
    let local = MirLocal {
        id: MirLocalId(10),
        name: None,
        ty: scalar,
        mutable: true,
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(1),
            source: None,
            name: Some(interner.intern("scale_kernel")),
            params: vec![MirParam {
                local: local.id,
                name: None,
                ty: scalar,
                mode: MirParamMode::Owned,
                span: Span::default(),
            }],
            locals: vec![local],
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::<MirStatement>::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(10),
                    )))),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: scalar,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: Some(MirKernelShaderStage::Compute),
            span: Span::default(),
        }],
    };
    let validated = ValidatedMir::new(program, MirValidationContext::new(&types))
        .expect("the constructor fixture validates");

    let (device_program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the constructor derives the device program");

    assert_eq!(device_program.kernels.len(), 1);
    // ca2499dc: entries are the neutral `k<function id>`, not the source name.
    assert_eq!(device_program.kernels[0].entry, "k1");
    assert_eq!(device_program.launches.len(), 1);
    assert_eq!(device_program.results.len(), 1);
    assert_eq!(semantics.values.len(), 2);
    assert_eq!(semantics.bindings.len(), 2);
    assert_eq!(semantics.dependencies.len(), 0);
    device_program
        .validate_with_semantics(&semantics)
        .expect("constructor output passes the shared semantic gate");
}

/// Spec `stage-2-device-program-materialization` §4 H1 / B6: the real
/// Faber-lowered MLP body materializes through the GENERIC decomposition
/// path as four children — never a composed one-kernel shortcut. The
/// fixture ships unnamed with no shader stage; the constructor selects
/// named Compute-stage functions and resolves entry names through the
/// interner, so a mutable copy carries both facts explicitly.
#[test]
fn device_program_composed_body_materializes_four_generic_children() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut function = super::composed_mlp_real_lowered_function(&mut types);
    function.name = Some(interner.intern("composed_mlp"));
    function.shader_stage = Some(MirKernelShaderStage::Compute);
    // The fixture's collection results carry the lowering's alias type ids;
    // the full MIR validator requires plain tensor results (`type_kind`
    // does not look through `Type::Alias`), so normalize each call's return
    // type to its alias target on the mutable copy.
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind
                && let Type::Alias(_, inner) = types.get(call.return_ty.semantic_id())
            {
                call.return_ty = MirType::semantic(*inner);
            }
        }
    }
    // The real lowering names its locals; the fixture ships unnamed for the
    // plan-pass tests. These names are display text only; source-local
    // identities keep distinct slots apart.
    let local_names: [(u32, &str); 10] = [
        (0, "x"),
        (1, "gate_weight"),
        (2, "up_weight"),
        (3, "down_weight"),
        (4, "down"),
        (5, "seed"),
        (6, "gate"),
        (7, "up"),
        (8, "activated"),
        (9, "fused"),
    ];
    for (id, name) in local_names {
        let symbol = interner.intern(name);
        if let Some(param) = function
            .params
            .iter_mut()
            .find(|param| param.local == MirLocalId(id))
        {
            param.name = Some(symbol);
        }
        if let Some(local) = function
            .locals
            .iter_mut()
            .find(|local| local.id == MirLocalId(id))
        {
            local.name = Some(symbol);
        }
    }
    let validated = validated(&types, vec![function]);
    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the composed MLP body materializes through the generic path");

    let mut observations = Vec::new();
    let (observed, observed_semantics) =
        crate::device_program::build_device_program_with_options_and_observer(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &crate::device_program::DeviceProgramBuildOptions::default(),
            Some(&mut |id, elapsed| observations.push((id, elapsed))),
        )
        .expect("observing construction preserves admission");
    assert_eq!(observed, program, "observation must not change the image");
    assert_eq!(observed_semantics, semantics);
    assert_eq!(observations.len(), 1, "one source kernel, not four units");
    assert_eq!(observations[0].0, MirFunctionId(0));
    assert!(!observations[0].1.is_zero());

    // Four children with deterministic entries and plans by position: the
    // gate matmul, the up matmul, the elementwise SiLU join, the down matmul.
    assert_eq!(program.kernels.len(), 4);
    let entries: Vec<&str> = program
        .kernels
        .iter()
        .map(|kernel| kernel.entry.as_str())
        .collect();
    // The fixture function is `MirFunctionId(0)`; ca2499dc makes each
    // subchain entry the neutral `k<function id>__<subchain index>`.
    assert_eq!(entries, ["k0__0", "k0__1", "k0__2", "k0__3"]);
    for (kernel, wants_matmul) in program.kernels.iter().zip([true, true, false, true]) {
        let plan_matches = if wants_matmul {
            matches!(kernel.plan, CollectionKernelPlan::TiledMatMul(_))
        } else {
            matches!(kernel.plan, CollectionKernelPlan::Elementwise)
        };
        assert!(
            plan_matches,
            "kernel {} carries the wrong plan",
            kernel.entry
        );
    }

    // Four launches, each bound to exactly its kernel.
    assert_eq!(program.launches.len(), 4);
    let launch_id = |kernel_index: usize| {
        let bound: Vec<_> = program
            .launches
            .iter()
            .filter(|launch| launch.kernel_index == kernel_index)
            .collect();
        assert_eq!(
            bound.len(),
            1,
            "kernel {kernel_index} has exactly one launch"
        );
        bound[0].id
    };
    let (gate, up, join, down) = (launch_id(0), launch_id(1), launch_id(2), launch_id(3));

    // A buffer's semantic origin, resolved through the value bindings.
    let origin_of = |buffer: BufferId| {
        let binding = semantics
            .bindings
            .iter()
            .find(|binding| binding.buffer == buffer)
            .expect("every program buffer has a semantic binding");
        semantics
            .values
            .iter()
            .find(|value| value.id == binding.value)
            .expect("every binding has a semantic value")
            .origin
            .clone()
    };

    // Roots: neither gate nor up carries an incoming edge.
    assert!(
        semantics
            .dependencies
            .iter()
            .all(|edge| edge.consumer != gate && edge.consumer != up),
        "gate and up are independent roots"
    );

    // Join: exactly two producer edges — the gate result (local 6) and the
    // up result (local 7) — on distinct buffers.
    let join_edges: Vec<_> = semantics
        .dependencies
        .iter()
        .filter(|edge| edge.consumer == join)
        .collect();
    assert_eq!(join_edges.len(), 2, "the join consumes both roots");
    assert_ne!(join_edges[0].buffer, join_edges[1].buffer);
    let join_origins: Vec<_> = join_edges
        .iter()
        .map(|edge| origin_of(edge.buffer))
        .collect();
    assert!(join_origins.contains(&SemanticValueOrigin::MirLocal {
        function: MirFunctionId(0),
        local: 6,
    }));
    assert!(join_origins.contains(&SemanticValueOrigin::MirLocal {
        function: MirFunctionId(0),
        local: 7,
    }));

    // Negative: no gate → up edge in either direction.
    assert!(
        !semantics.dependencies.iter().any(|edge| {
            (edge.producer == gate && edge.consumer == up)
                || (edge.producer == up && edge.consumer == gate)
        }),
        "gate and up are never serialized against each other"
    );

    // Down: exactly one incoming edge from the join (the fused activation).
    let down_edges: Vec<_> = semantics
        .dependencies
        .iter()
        .filter(|edge| edge.consumer == down)
        .collect();
    assert_eq!(down_edges.len(), 1);
    assert_eq!(down_edges[0].producer, join);

    // The MutRef output param (local 4) binds as the program's final
    // result, produced by the down child's launch.
    let output_origin = SemanticValueOrigin::MirLocal {
        function: MirFunctionId(0),
        local: 4,
    };
    let result = program
        .results
        .iter()
        .find(|result| origin_of(result.buffer.id) == output_origin)
        .expect("the MutRef output param binds as the program result");
    assert_eq!(result.produced_by, down);

    program
        .validate_with_semantics(&semantics)
        .expect("the four-child program passes the shared semantic gate");
}

// ── DPSC-U4a gap 1: the decomposition fallback (oracle: faber
//    device_test.rs `device_program_constructor_decomposes_transformer_
//    recipe_subchain`) ────────────────────────────────────────────────────

/// A multi-recipe body (`m = x.matmul(w); s = m.softmax()`) whose
/// whole-function ABI synthesis fails (the matmul return-buffer
/// element-count law) decomposes at the recipe boundary into one kernel per
/// subchain; the transformer-recipe subchain (softmax) dispatches its
/// signature through the P1 seam and carries the `RowSoftmax` plan with the
/// transformer-shaped resource layout — never the generic return-buffer ABI.
#[test]
fn constructor_decomposes_multi_recipe_body_into_subchain_kernels() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x8 = rank2_tensor_ty(&mut types, [2, 8]);
    let w8 = rank2_tensor_ty(&mut types, [8, 2]);
    let m2 = rank2_tensor_ty(&mut types, [2, 2]);
    let function = device_function(
        1,
        &mut interner,
        "mixio",
        &[(0, "x", x8), (1, "w", w8), (2, "m", m2), (3, "s", m2)],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 2, m2),
            collection_statement(MirCollectionOp::TensorSoftmax, &[2], 3, m2),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        m2,
        true,
    );
    let validated = validated(&types, vec![function]);

    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the multi-recipe body decomposes instead of failing closed");

    assert_eq!(
        program.kernels.len(),
        2,
        "matmul + softmax subchain kernels"
    );
    let softmax_kernel = program
        .kernels
        .iter()
        // ca2499dc: function 1's second subchain is `k1__1`.
        .find(|kernel| kernel.entry == "k1__1")
        .expect("the softmax subchain kernel exists");
    assert!(matches!(
        softmax_kernel.plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    // The transformer-shaped emission signature: the recipe operand input at
    // binding 0 and the primary output at binding 1, both at the [2,2]
    // device-view element count.
    let element_counts: Vec<(u32, u64)> = softmax_kernel
        .resources
        .iter()
        .map(|resource| (resource.binding.binding, resource.version.element_count))
        .collect();
    assert!(
        element_counts
            .iter()
            .any(|&(binding, count)| binding == 0 && count == 4),
        "the recipe operand input binds at 0 with the [2,2] count: {element_counts:?}"
    );
    assert!(
        element_counts
            .iter()
            .any(|&(binding, count)| binding == 1 && count == 4),
        "the primary output binds at 1 with the [2,2] count: {element_counts:?}"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the decomposed program passes the shared semantic gate");
}

/// A split row stage, elementwise stage, and axis reduction are materialized as separate kernels;
/// buffer identity and typed shape carry each dependency through the constructor.
#[test]
fn constructor_splits_row_elementwise_reduction_with_buffer_dependencies() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let r1 = rank1_tensor_ty(&mut types, 4);
    let reduction = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(4))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Constant(radix_mir::MirConstant::Int(1)),
                ],
                return_ty: r1,
            },
        },
        span: span(),
    };
    let function = device_function(
        1,
        &mut interner,
        "row_loss",
        &[
            (0, "x", r2),
            (1, "y", r2),
            (2, "probabilities", r2),
            (3, "weighted", r2),
            (4, "loss", r1),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorSoftmax, &[0], 2, r2),
            collection_statement(MirCollectionOp::TensorMul, &[2, 1], 3, r2),
            reduction,
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
        Vec::new(),
        r1,
        true,
    );
    let validated = validated(&types, vec![function]);
    let mut options = crate::device_program::DeviceProgramBuildOptions::default();
    options.split_recipes = true;
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .expect("the fused row-loss body becomes three kernels");
    assert_eq!(program.kernels.len(), 3);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::Elementwise
    ));
    assert!(matches!(
        program.kernels[2].plan,
        CollectionKernelPlan::AxisReduction(_)
    ));
    assert_eq!(emissions.len(), 3);
    // The standalone reduction dispatches its reduced output domain, not
    // the 16-cell input domain.
    assert_eq!(emissions[2].signature.input.element_count, 16);
    assert_eq!(emissions[2].signature.output.element_count, 4);
    assert_eq!(program.kernels[2].launch.dispatch_size.x, 4);
    // Axis reductions use a staged fold, so the single-launch geometry API
    // must refuse rather than guess a pointwise launch.
    let reduction = &program.kernels[2];
    let shapes = reduction
        .resources
        .iter()
        .map(|resource| match resource.access {
            radix_mir::abi::MirKernelResourceAccess::Read => vec![4, 4],
            radix_mir::abi::MirKernelResourceAccess::Write => vec![4],
            _ => panic!("unexpected reduction resource"),
        })
        .collect::<Vec<_>>();
    let error = crate::device_program::launch_geometry::geometry_for_call(reduction, &shapes)
        .expect_err("axis fold is not a single launch");
    assert_eq!(
        error.code,
        crate::device_program::launch_geometry::GEOMETRY_PLAN_NOT_COVERED
    );

    let buffer_for_local = |stage: usize, local: MirLocalId| {
        let emission = &emissions[stage];
        let kernel = &program.kernels[stage];
        let binding = std::iter::once(&emission.signature.input)
            .chain(&emission.signature.extra_inputs)
            .chain(std::iter::once(&emission.signature.output))
            .chain(&emission.signature.extra_outputs)
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_local == Some(local)
            })
            .expect("the source local is a storage resource");
        kernel
            .resources
            .iter()
            .find(|resource| {
                resource.binding.group == binding.group
                    && resource.binding.binding == binding.binding
            })
            .expect("the signature resource has a program buffer")
    };
    let row_output = buffer_for_local(0, MirLocalId(2));
    let elementwise_input = buffer_for_local(1, MirLocalId(2));
    assert_eq!(row_output.buffer.id, elementwise_input.buffer.id);
    assert_eq!(row_output.version.shape, Some(vec![4, 4]));
    assert_eq!(elementwise_input.version.shape, Some(vec![4, 4]));
    let elementwise_output = buffer_for_local(1, MirLocalId(3));
    let reduction_input = buffer_for_local(2, MirLocalId(3));
    assert_eq!(elementwise_output.buffer.id, reduction_input.buffer.id);
    assert_eq!(elementwise_output.version.shape, Some(vec![4, 4]));
    assert_eq!(reduction_input.version.shape, Some(vec![4, 4]));
    let reduction_output = buffer_for_local(2, MirLocalId(4));
    assert_eq!(reduction_output.version.shape, Some(vec![4]));
    program
        .validate_with_semantics(&semantics)
        .expect("the staged dependencies validate");
}

/// Each kernel's emission is the body, signature and subchain types it was
/// emitted from: for a decomposed function, the subchain's own synthetic body
/// (one recipe statement) and a signature whose resources are the kernel's
/// own bindings, in kernel order.
#[test]
fn constructor_returns_each_kernels_emission_in_kernel_order() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x8 = rank2_tensor_ty(&mut types, [2, 8]);
    let w8 = rank2_tensor_ty(&mut types, [8, 2]);
    let m2 = rank2_tensor_ty(&mut types, [2, 2]);
    let function = device_function(
        1,
        &mut interner,
        "mixio",
        &[(0, "x", x8), (1, "w", w8), (2, "m", m2), (3, "s", m2)],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 2, m2),
            collection_statement(MirCollectionOp::TensorSoftmax, &[2], 3, m2),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        m2,
        true,
    );
    let validated = validated(&types, vec![function]);
    let (program, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(emissions.len(), program.kernels.len());
    for (kernel, emission) in program.kernels.iter().zip(&emissions) {
        // A subchain carries the decomposition's types.
        assert!(emission.types.is_some(), "{}", kernel.entry);
        // The signature's storage bindings are the kernel's resources.
        let mut bindings: Vec<u32> = std::iter::once(&emission.signature.input)
            .chain(&emission.signature.extra_inputs)
            .chain(std::iter::once(&emission.signature.output))
            .chain(&emission.signature.extra_outputs)
            .filter(|r| r.kind == radix_mir::abi::MirKernelResourceKind::StorageBuffer)
            .map(|r| r.binding)
            .collect();
        bindings.sort_unstable();
        let mut resources: Vec<u32> = kernel.resources.iter().map(|r| r.binding.binding).collect();
        resources.sort_unstable();
        assert_eq!(bindings, resources, "{}", kernel.entry);
    }
    let softmax = program
        .kernels
        .iter()
        .position(|kernel| kernel.entry == "k1__1")
        .unwrap();
    let body = &emissions[softmax].function;
    let collections: Vec<_> = body
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call.intrinsic.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        collections,
        vec![radix_mir::MirIntrinsic::Collection(
            MirCollectionOp::TensorSoftmax
        )],
        "the softmax subchain's own body"
    );
}

/// A runtime-shaped elementwise tail: two matmuls (`m = a ⋅ b`, `n = a ⋅ c`)
/// write run-time-shaped locals, and the elementwise join `out = m + n`
/// writes the run-time-shaped mut out param. The whole-function ABI refuses
/// the run-time dims, so the body decomposes at the recipe boundaries; the
/// join subchain is elementwise-only and must take the runtime-aware
/// elementwise emission signature instead of the literal-only ABI synthesis
/// (which cannot size a run-time-shaped buffer).
#[test]
fn constructor_decomposes_a_runtime_shaped_elementwise_tail() {
    use crate::kernel_plan::MatMulDims;
    use radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT;

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    // The run-time-extent ABI binds each consumed axis as a `u32` extent
    // resource, so the fixture's type table carries that width.
    let _extent = u32_ty(&mut types);
    let a = rank2_tensor_ty_runtime(&mut types, [0, 1]);
    let b = rank2_tensor_ty_runtime(&mut types, [1, 2]);
    let out = rank2_tensor_ty_runtime(&mut types, [0, 2]);
    let mut function = device_function(
        1,
        &mut interner,
        "mlp",
        &[
            (0, "a", a),
            (1, "b", b),
            (2, "c", b),
            (3, "out", out),
            (4, "m", out),
            (5, "n", out),
        ],
        &[0, 1, 2, 3],
        vec![
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 4, out),
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 2], 5, out),
            collection_statement(MirCollectionOp::TensorAdd, &[4, 5], 3, out),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        out,
        true,
    );
    // `out` is the written destination (the MLP's mut out param).
    function.params[3].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);

    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the runtime-shaped tail decomposes instead of failing closed");

    assert_eq!(
        program.kernels.len(),
        3,
        "two matmul subchain kernels plus the elementwise tail: {:?}",
        program
            .kernels
            .iter()
            .map(|kernel| (kernel.entry.as_str(), kernel.plan.clone()))
            .collect::<Vec<_>>()
    );
    let matmul_kernel = program
        .kernels
        .iter()
        .find(|kernel| matches!(kernel.plan, CollectionKernelPlan::TiledMatMul(_)))
        .expect("the matmul subchain kernel exists");
    let CollectionKernelPlan::TiledMatMul(plan) = &matmul_kernel.plan else {
        panic!("the matmul subchain carries the tiled matmul plan");
    };
    assert!(
        matches!(plan.dims, MatMulDims::Runtime { .. }),
        "the run-time dims survive into the matmul plan: {:?}",
        plan.dims
    );
    assert!(
        matmul_kernel
            .resources
            .iter()
            .any(|resource| resource.version.element_count == RUNTIME_SHAPED_ELEMENT_COUNT),
        "the matmul resources carry the runtime marker"
    );
    let emitted_resource_names: std::collections::BTreeSet<_> = matmul_kernel
        .resources
        .iter()
        .map(|resource| resource.buffer.name.as_str())
        .collect();
    assert!(
        ["a", "b", "m"]
            .into_iter()
            .all(|name| emitted_resource_names.contains(name)),
        "the decomposed matmul keeps each operand/output resource identity: {emitted_resource_names:?}"
    );
    assert!(
        matmul_kernel.resources.iter().all(|resource| {
            resource.version.element_count == RUNTIME_SHAPED_ELEMENT_COUNT
                && resource.version.shape.is_none()
        }),
        "every emitted matmul storage resource remains run-time shaped"
    );

    // The emission signature carries each runtime axis separately, even
    // though the device-program storage buffers retain only the flattened
    // launch-time marker.
    let source = &validated.program().functions[0];
    let runtime_parameters = |ty: MirType| {
        let Type::Tensor(_, shape) = types.get(ty.semantic_id()) else {
            panic!("expected tensor type")
        };
        let IndexExpr::Tuple(dims) = types.get_index(*shape) else {
            panic!("expected rank-two tuple shape")
        };
        dims.iter()
            .map(|&dim| match types.get_index(dim) {
                IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter { parameter }) => {
                    *parameter
                }
                other => panic!("expected runtime scalar parameter axis, got {other:?}"),
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(runtime_parameters(source.params[0].ty), vec![0, 1]);
    assert_eq!(runtime_parameters(source.params[1].ty), vec![1, 2]);
    assert_eq!(runtime_parameters(source.locals[3].ty), vec![0, 2]);
    let decomposition =
        crate::kernel_decomposition::decompose_kernel_function(source, validated.validation())
            .expect("the runtime fixture decomposes into recipe subchains");
    let first_subchain = &decomposition.subchains[0];
    let subchain = decomposition.subchain_function(source, 0, &types);
    let contract = radix_mir::abi::collection_op_contract(&subchain, validated.validation())
        .expect("the decomposed matmul contract resolves")
        .expect("the subchain has a matmul contract");
    let signature = crate::device_program_plans::subchain_signature_for_emission_with_source(
        &subchain,
        &contract,
        validated.validation(),
        &first_subchain.outputs,
        Some(source),
    )
    .expect("the runtime matmul subchain emission signature resolves");
    let runtime_axes: Vec<_> = signature
        .resources()
        .filter_map(|resource| match resource.kind {
            MirKernelResourceKind::TensorAxisExtent {
                tensor_binding,
                axis,
            } => Some((tensor_binding, axis)),
            _ => None,
        })
        .collect();
    assert_eq!(runtime_axes, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);

    let tail = program
        .kernels
        .iter()
        .find(|kernel| kernel.entry == "k1__2")
        .expect("the elementwise tail subchain kernel exists");
    assert_eq!(tail.plan, CollectionKernelPlan::Elementwise);
    assert!(
        !tail.resources.is_empty()
            && tail
                .resources
                .iter()
                .all(|resource| resource.version.element_count == RUNTIME_SHAPED_ELEMENT_COUNT),
        "every tail resource binds the runtime marker: {:?}",
        tail.resources
            .iter()
            .map(|resource| resource.version.element_count)
            .collect::<Vec<_>>()
    );
    assert!(
        tail.resources
            .iter()
            .all(|resource| resource.version.shape.is_none()),
        "a run-time-shaped buffer carries no literal shape"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the decomposed program passes the shared semantic gate");
}

#[test]
fn constructor_preserves_explicit_output_for_fused_transpose() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input = rank2_tensor_ty(&mut types, [65, 33]);
    let output = rank2_tensor_ty(&mut types, [33, 65]);
    let vacuum = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "transpose_neg",
        &[
            (0, "a", input),
            (1, "b", output),
            (2, "t", output),
            (3, "v", output),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorTranspose, &[0], 2, output),
            collection_statement(MirCollectionOp::TensorNeg, &[2], 3, output),
            copy_statement(1, 3, output),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    function.params[1].mode = MirParamMode::MutRef;
    let mut wrong_output = function.clone();
    wrong_output.params[1].ty = input;
    wrong_output.locals[1].ty = input;
    crate::device_program_plans::explicit_transpose_subchain_signature(
        &wrong_output,
        MirLocalId(1),
        &radix_mir::abi::CollectionOpContract::Transpose { m: 65, n: 33 },
        &MirValidationContext::new(&types),
    )
    .expect_err("a destination with the input shape is not a transpose output");
    let validated = validated(&types, vec![function]);
    let (program, _) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("fused transpose with an explicit output is admitted");
    assert_eq!(program.kernels.len(), 1);
    let outputs: Vec<_> = program.kernels[0]
        .resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .map(|resource| resource.buffer.name.as_str())
        .collect();
    assert_eq!(outputs, vec!["b"]);
}

#[test]
fn explicit_transpose_fused_temp_destination() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input = rank2_tensor_ty(&mut types, [65, 33]);
    let output = rank2_tensor_ty(&mut types, [33, 65]);
    let vacuum = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "transpose_neg",
        &[
            (0, "a", input),
            (1, "b", output),
            (2, "t", output),
            (3, "v", output),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorTranspose, &[0], 2, output),
            collection_statement(MirCollectionOp::TensorNeg, &[2], 3, output),
            copy_statement(1, 3, output),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    function.params[1].mode = MirParamMode::MutRef;
    let temp = radix_mir::MirTempId(0);
    function.temps.push(radix_mir::MirTemp {
        id: temp,
        ty: output,
        span: span(),
    });
    if let MirStatementKind::RuntimeCall { destination, .. } =
        &mut function.blocks[0].statements[0].kind
    {
        *destination = Some(MirPlace::temp(temp));
    } else {
        panic!("expected transpose");
    }
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind {
        call.args[0] = MirOperand::Temp(temp);
    } else {
        panic!("expected elementwise tail");
    }
    let signature = crate::device_program_plans::explicit_transpose_subchain_signature(
        &function,
        MirLocalId(1),
        &radix_mir::abi::CollectionOpContract::Transpose { m: 65, n: 33 },
        &MirValidationContext::new(&types),
    )
    .expect("fused temp transpose signature");
    assert_eq!(signature.input.source_local, Some(MirLocalId(0)));
    assert_eq!(signature.output.source_local, Some(MirLocalId(1)));
    let mut wrong_output = function.clone();
    wrong_output.params[1].ty = input;
    wrong_output.locals[1].ty = input;
    crate::device_program_plans::explicit_transpose_subchain_signature(
        &wrong_output,
        MirLocalId(1),
        &radix_mir::abi::CollectionOpContract::Transpose { m: 65, n: 33 },
        &MirValidationContext::new(&types),
    )
    .expect_err("a destination with the input shape is not a transpose output");
    wrong_output.locals[3].ty = input;
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut wrong_output.blocks[0].statements[1].kind
    {
        call.return_ty = input;
    }
    if let MirStatementKind::Assign { value, .. } = &mut wrong_output.blocks[0].statements[2].kind {
        value.ty = input;
    }
    let mut options = crate::device_program::DeviceProgramBuildOptions::default();
    options.split_recipes = true;
    let wrong_validated = validated(&types, vec![wrong_output]);
    let rejected = crate::device_program::build_device_program_with_emissions(
        &wrong_validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&wrong_validated.program().functions),
        &options,
        None,
    );
    let error = rejected.expect_err("production options reject an incompatible output shape");
    assert!(
        format!("{error:?}").contains("transpose output type differs from its result"),
        "{error:?}"
    );
    let mut discarded = function.clone();
    if let MirStatementKind::RuntimeCall { destination, .. } =
        &mut discarded.blocks[0].statements[0].kind
    {
        *destination = None;
    }
    let errors = ValidatedMir::new(
        MirProgram {
            functions: vec![discarded],
        },
        MirValidationContext::new(&types),
    )
    .expect_err("a discarded transpose result is rejected before construction");
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "mir_validation_non_vacuum_result_has_no_destination")
    );
    let validated = validated(&types, vec![function]);
    let (program, _, _) = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &options,
        None,
    )
    .expect("fused transpose with an explicit output is admitted");
    assert_eq!(program.kernels.len(), 1);
    let outputs: Vec<_> = program.kernels[0]
        .resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .map(|resource| resource.buffer.name.as_str())
        .collect();
    assert_eq!(outputs, vec!["b"]);
}

/// An indexed-view kernel `(x, w, v, b, mut y, id) → vacuum` with two matmuls
/// and a fused bias tail (`c = x·w; e = c·v; d = e + b; y ⇇ d`): the body
/// decomposes into one kernel per matmul, and the store to `y` must land in
/// the final subchain's output instead of a dead local.
#[test]
fn constructor_binds_the_final_subchain_to_the_explicit_output_parameter() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x = rank2_tensor_ty(&mut types, [4, 3]);
    let w = rank2_tensor_ty(&mut types, [3, 2]);
    let v = rank2_tensor_ty(&mut types, [2, 2]);
    let r2 = rank2_tensor_ty(&mut types, [4, 2]);
    let id = u32_ty(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "linear_two",
        &[
            (0, "x", x),
            (1, "w", w),
            (2, "v", v),
            (3, "b", r2),
            (4, "y", r2),
            (5, "id", id),
            (6, "c", r2),
            (7, "e", r2),
            (8, "d", r2),
        ],
        &[0, 1, 2, 3, 4, 5],
        vec![
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 6, r2),
            collection_statement(MirCollectionOp::TensorMatMul, &[6, 2], 7, r2),
            collection_statement(MirCollectionOp::TensorAdd, &[7, 3], 8, r2),
            copy_statement(4, 8, r2),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    function.params[4].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);

    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the two-matmul output-parameter body decomposes instead of failing closed");

    assert_eq!(program.kernels.len(), 2, "one kernel per matmul");
    let names = |kernel: usize, access: MirKernelResourceAccess| -> Vec<(u32, String)> {
        program.kernels[kernel]
            .resources
            .iter()
            .filter(|resource| resource.access == access)
            .map(|resource| (resource.binding.binding, resource.buffer.name.clone()))
            .collect()
    };
    assert_eq!(
        names(0, MirKernelResourceAccess::Write),
        vec![(2, "c".to_owned())],
        "the first matmul's product is the carried data-flow buffer"
    );
    assert_eq!(
        names(1, MirKernelResourceAccess::Read),
        vec![
            (0, "c".to_owned()),
            (1, "v".to_owned()),
            (2, "b".to_owned())
        ],
        "the final kernel reads the carried product, the right operand and the fused bias"
    );
    assert_eq!(
        names(1, MirKernelResourceAccess::Write),
        vec![(3, "y".to_owned())],
        "the final kernel's output is the declared output parameter, not the recipe result"
    );
    // `y` is the caller's buffer, the `c` buffer is shared by both kernels.
    let written = |kernel: usize| {
        program.kernels[kernel]
            .resources
            .iter()
            .find(|resource| resource.access == MirKernelResourceAccess::Write)
            .map(|resource| resource.buffer.id)
            .expect("each kernel writes one buffer")
    };
    let carried = program.kernels[1]
        .resources
        .iter()
        .find(|resource| resource.binding.binding == 0)
        .map(|resource| resource.buffer.id)
        .expect("the final kernel reads the carried product");
    assert_eq!(written(0), carried, "kernel 1 reads what kernel 0 wrote");
    assert_ne!(
        written(1),
        carried,
        "the output parameter is its own buffer"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the decomposed program passes the shared semantic gate");
}

#[test]
fn constructor_binds_each_independent_elementwise_output_parameter() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank2_tensor_ty(&mut types, [2, 2]);
    let vacuum = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "moments",
        &[
            (0, "x", tensor),
            (1, "m", tensor),
            (2, "v", tensor),
            (3, "sum", tensor),
            (4, "product", tensor),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorAdd, &[0, 0], 3, tensor),
            copy_statement(1, 3, tensor),
            collection_statement(MirCollectionOp::TensorMul, &[0, 0], 4, tensor),
            copy_statement(2, 4, tensor),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    function.params[1].mode = MirParamMode::MutRef;
    function.params[2].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);
    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("independent same-domain output stores fuse into one kernel");
    // Both stores share one domain (`[2, 2]`), so the whole-function ABI binds the
    // second `mut` output as an extra output: one kernel, two distinct write bindings.
    assert_eq!(program.kernels.len(), 1);
    let writes = |kernel: usize| -> Vec<&str> {
        program.kernels[kernel]
            .resources
            .iter()
            .filter(|resource| resource.access == MirKernelResourceAccess::Write)
            .map(|resource| resource.buffer.name.as_str())
            .collect()
    };
    assert_eq!(writes(0), vec!["m", "v"], "one kernel writes `m` and `v`");
}

/// A kernel that stores two independent whole-tensor outputs of one domain and also
/// returns a scalar: the stores fuse into one kernel with both write bindings, and the
/// scalar return keeps its own kernel with a one-cell output.
#[test]
fn constructor_fuses_output_stores_beside_a_scalar_entry_return() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank2_tensor_ty(&mut types, [2, 2]);
    let scalar = f32(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "moments",
        &[
            (0, "x", tensor),
            (1, "m", tensor),
            (2, "v", tensor),
            (3, "sum", tensor),
            (4, "product", tensor),
            (5, "total", scalar),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorAdd, &[0, 0], 3, tensor),
            copy_statement(1, 3, tensor),
            collection_statement(MirCollectionOp::TensorMul, &[0, 0], 4, tensor),
            copy_statement(2, 4, tensor),
            collection_statement(MirCollectionOp::Sum, &[0], 5, scalar),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
        Vec::new(),
        scalar,
        true,
    );
    function.params[1].mode = MirParamMode::MutRef;
    function.params[2].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);
    let (program, _semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &crate::device_program::DeviceProgramBuildOptions::default(),
            None,
        )
        .expect("independent output stores beside a scalar return build");
    assert_eq!(
        program.kernels.len(),
        2,
        "one fused store kernel and the scalar return"
    );
    let writes = |kernel: usize| -> Vec<&str> {
        program.kernels[kernel]
            .resources
            .iter()
            .filter(|resource| resource.access == MirKernelResourceAccess::Write)
            .map(|resource| resource.buffer.name.as_str())
            .collect()
    };
    assert_eq!(
        writes(0),
        vec!["m", "v"],
        "the first kernel writes both outputs"
    );
    assert_eq!(
        emissions[0].signature.extra_outputs.len(),
        1,
        "the second store is the fused kernel's extra output"
    );
    assert_eq!(
        emissions[0].signature.extra_outputs[0].source_local,
        Some(MirLocalId(2))
    );
    assert_eq!(
        writes(1).len(),
        1,
        "the scalar kernel writes one result buffer"
    );
    assert_eq!(
        emissions[1].signature.output.element_count, 1,
        "the scalar return keeps its one-cell result"
    );
}

/// Two `mut` outputs of the same element count but different shapes are not one
/// domain: no single dispatch covers both exactly, so each store keeps its own
/// kernel and write binding.
#[test]
fn constructor_keeps_separate_kernels_for_output_stores_of_different_domains() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank2_tensor_ty(&mut types, [2, 2]);
    let flat = rank2_tensor_ty(&mut types, [1, 4]);
    let vacuum = vacuum_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "moments",
        &[
            (0, "x", tensor),
            (1, "m", tensor),
            (2, "v", flat),
            (3, "sum", tensor),
            (4, "product", flat),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorAdd, &[0, 0], 3, tensor),
            copy_statement(1, 3, tensor),
            collection_statement(MirCollectionOp::TensorMul, &[0, 0], 4, flat),
            copy_statement(2, 4, flat),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    function.params[1].mode = MirParamMode::MutRef;
    function.params[2].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);
    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("stores of different domains keep one kernel per output");
    assert_eq!(program.kernels.len(), 2, "no fusion across domains");
    let writes = |kernel: usize| -> Vec<&str> {
        program.kernels[kernel]
            .resources
            .iter()
            .filter(|resource| resource.access == MirKernelResourceAccess::Write)
            .map(|resource| resource.buffer.name.as_str())
            .collect()
    };
    assert_eq!(writes(0), vec!["m"], "the first kernel writes `m` only");
    assert_eq!(writes(1), vec!["v"], "the second kernel writes `v` only");
}

/// A store to the output parameter that no kernel can carry (the first
/// matmul's subchain holds it, the second returns `e`) fails closed at the
/// constructor with a named refusal instead of dropping the store.
#[test]
fn constructor_refuses_an_output_subchain_that_also_feeds_a_later_one() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x = rank2_tensor_ty(&mut types, [4, 3]);
    let w = rank2_tensor_ty(&mut types, [3, 2]);
    let v = rank2_tensor_ty(&mut types, [2, 2]);
    let r2 = rank2_tensor_ty(&mut types, [4, 2]);
    let id = u32_ty(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "linear_two",
        &[
            (0, "x", x),
            (1, "w", w),
            (2, "v", v),
            (4, "y", r2),
            (5, "id", id),
            (6, "c", r2),
            (7, "e", r2),
        ],
        &[0, 1, 2, 4, 5],
        vec![
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 6, r2),
            copy_statement(4, 6, r2),
            collection_statement(MirCollectionOp::TensorMatMul, &[6, 2], 7, r2),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(7)))),
        Vec::new(),
        r2,
        true,
    );
    function.params[3].mode = MirParamMode::MutRef;
    let validated = validated(&types, vec![function]);

    let error = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect_err("the subchain storing `y` also produces `c` for the second matmul");
    assert!(
        error.to_string().contains("has no second output"),
        "named refusal: {error}"
    );
}

// ── DPSC-U4a gap 3: dependency-ordered launches (oracle: faber
//    device_test.rs `launches_follow_carried_dependencies_not_declaration_
//    order`) ─────────────────────────────────────────────────────────────

/// Parameter names of the reversed-chain kernels (NAMEJOIN NJ2): buffer
/// identity comes from the host value, never from these names, so a fixture
/// may name them anything.
struct ChainNames {
    /// `recollige(medius, result, id)` and its scalar local.
    consumer: [&'static str; 4],
    /// `collige(a, medius, id)` and its scalar local.
    producer: [&'static str; 4],
}

const ORIGINAL_CHAIN_NAMES: ChainNames = ChainNames {
    consumer: ["medius", "result", "id", "total"],
    producer: ["a", "medius", "id", "total"],
};

/// Every kernel parameter renamed (distinct from the originals AND from each
/// other across the two kernels).
const RENAMED_CHAIN_NAMES: ChainNames = ChainNames {
    consumer: ["mid_in", "res_out", "lane_c", "acc_c"],
    producer: ["src_a", "mid_out", "lane_p", "acc_p"],
};

/// A host `Call` statement of `callee` with bare-local arguments.
fn host_call(callee: u32, args: &[u32]) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: radix_mir::MirCallee::Function(MirFunctionId(callee)),
            args: args
                .iter()
                .map(|&local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                .collect(),
        },
        span: span(),
    }
}

/// The reversed chain WITH a host (the NJ2 shape of the faber
/// `u4-reversed-chain` oracle): kernels DECLARED consumer-first, then a host
/// `main` with locals a[1024], medius[4], result[1] and an id that calls
/// `collige(a, medius, id)` then `recollige(medius, result, id)`.
fn reversed_chain_functions(
    types: &mut TypeTable,
    interner: &mut Interner,
    names: &ChainNames,
) -> Vec<MirFunction> {
    let r1024 = rank1_tensor_ty(types, 1024);
    let r4 = rank1_tensor_ty(types, 4);
    let r1 = rank1_tensor_ty(types, 1);
    let scalar = f32(types);
    let index = u32_ty(types);
    let vacuum = vacuum_ty(types);
    // Declared first: recollige(medius, result, id) — reduces medius and
    // stores into result.
    let consumer = device_function(
        1,
        interner,
        "recollige",
        &[
            (0, names.consumer[0], r4),
            (1, names.consumer[1], r1),
            (2, names.consumer[2], index),
            (3, names.consumer[3], scalar),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::Sum, &[0], 3, scalar),
            index_store_statement(1, 2, 3, scalar),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    // Declared second: collige(a, medius, id) — reduces a (1024 → 4 partials,
    // the medius count) and stores into medius.
    let producer = device_function(
        2,
        interner,
        "collige",
        &[
            (0, names.producer[0], r1024),
            (1, names.producer[1], r4),
            (2, names.producer[2], index),
            (3, names.producer[3], scalar),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::Sum, &[0], 3, scalar),
            index_store_statement(1, 2, 3, scalar),
        ],
        None,
        Vec::new(),
        vacuum,
        true,
    );
    // The host passes ONE value (`medius`, local 21) as collige's output and
    // as recollige's input: that value identity wires the buffer.
    let main = device_function(
        3,
        interner,
        "main",
        &[
            (20, "a", r1024),
            (21, "medius", r4),
            (22, "result", r1),
            (23, "id", index),
        ],
        &[],
        vec![host_call(2, &[20, 21, 23]), host_call(1, &[21, 22, 23])],
        None,
        Vec::new(),
        vacuum,
        false,
    );
    vec![consumer, producer, main]
}

fn build_reversed_chain(names: &ChainNames) -> (DeviceProgram, DeviceSemantics) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let functions = reversed_chain_functions(&mut types, &mut interner, names);
    let validated = validated(&types, functions);
    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the reversed chain builds");
    (program, semantics)
}

/// The launch sequence follows the carried producer/consumer dependency
/// graph, never kernel declaration order: a chain DECLARED backwards
/// (consumer first) still executes producer → consumer. The chain is wired by
/// the host value `medius`, which the kernels name differently.
#[test]
fn constructor_launch_sequence_follows_dependencies_not_declaration_order() {
    let (program, semantics) = build_reversed_chain(&RENAMED_CHAIN_NAMES);

    // recollige is DECLARED first (kernel 0, launch id 1) but DEPENDS on
    // collige's write of the host value: the execution sequence runs
    // collige's launch (id 2, kernel 1) before recollige's (id 1, kernel 0).
    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| (launch.id.0, launch.kernel_index))
            .collect::<Vec<_>>(),
        vec![(2, 1), (1, 0)],
        "the launch sequence follows the carried dependency, not declaration order"
    );
    assert_eq!(semantics.roots, vec![crate::device_program::LaunchId(2)]);
    let medius_edges: Vec<_> = semantics
        .dependencies
        .iter()
        .filter(|edge| edge.buffer.0 == 1)
        .collect();
    assert_eq!(
        medius_edges.len(),
        1,
        "one medius producer→consumer edge: {:?}",
        semantics.dependencies
    );
    assert_eq!(medius_edges[0].producer, crate::device_program::LaunchId(2));
    assert_eq!(medius_edges[0].consumer, crate::device_program::LaunchId(1));
    program
        .validate_with_semantics(&semantics)
        .expect("the reordered program passes the shared semantic gate");
}

// ── prior work: a host loop's in-place update is a loop carry, not a
//    cycle ────────────────────────────────────────────────────────────────

/// A host `Call` statement of `callee` with bare-local arguments whose result
/// lands in `destination`.
fn host_call_into(callee: u32, args: &[u32], destination: u32) -> MirStatement {
    let mut call = host_call(callee, args);
    if let MirStatementKind::Call {
        destination: slot, ..
    } = &mut call.kind
    {
        *slot = Some(MirPlace::local(MirLocalId(destination)));
    }
    call
}

/// The host-loop shape of an in-place weight update: elementwise kernels
/// DECLARED `upd(y) → w` first and `fwd(w) → y` second, and a host `main`
/// whose body is `y = fwd(w)` then `w = upd(y)`. With `looped` the body sits in
/// a loop (`bb0 → bb1 ⇄ bb2`, exit `bb3`); without it the body runs once.
fn in_place_update_functions(
    types: &mut TypeTable,
    interner: &mut Interner,
    looped: bool,
) -> Vec<MirFunction> {
    let r4 = rank1_tensor_ty(types, 4);
    let kernel = |interner: &mut Interner,
                  id: u32,
                  name: &str,
                  input: &'static str,
                  output: &'static str| {
        device_function(
            id,
            interner,
            name,
            &[(0, input, r4), (1, output, r4)],
            &[0],
            vec![collection_statement(
                MirCollectionOp::TensorMul,
                &[0, 0],
                1,
                r4,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            Vec::new(),
            r4,
            true,
        )
    };
    let upd = kernel(interner, 1, "upd", "y_in", "w_out");
    let fwd = kernel(interner, 2, "fwd", "w_in", "y_out");
    let mut main = device_function(
        3,
        interner,
        "main",
        &[(20, "w", r4), (21, "y", r4)],
        &[],
        vec![host_call_into(2, &[20], 21), host_call_into(1, &[21], 20)],
        None,
        Vec::new(),
        vacuum_ty(types),
        false,
    );
    if looped {
        let goto = |target: u32| MirTerminator {
            kind: MirTerminatorKind::Goto(MirBlockId(target)),
            span: span(),
        };
        let block = |id: u32, statements: Vec<MirStatement>, terminator: MirTerminator| MirBlock {
            id: MirBlockId(id),
            statements,
            terminator,
            span: span(),
        };
        let body = std::mem::take(&mut main.blocks[0].statements);
        main.blocks = vec![
            block(0, Vec::new(), goto(1)),
            block(
                1,
                Vec::new(),
                MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(radix_mir::MirConstant::Bool(true)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: span(),
                },
            ),
            block(2, body, goto(1)),
            block(
                3,
                Vec::new(),
                MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
            ),
        ];
    }
    vec![upd, fwd, main]
}

fn build_in_place_update(
    looped: bool,
) -> Result<(DeviceProgram, DeviceSemantics), crate::device_program::DeviceProgramBuildError> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let functions = in_place_update_functions(&mut types, &mut interner, looped);
    let validated = validated(&types, functions);
    build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .map(|(program, semantics)| (program, semantics))
}

/// A reader writes an unrelated result, then a later writer replaces its
/// input. The writer is declared first so only host call order can put the
/// read before the overwrite; no data-flow edge connects the two launches.
fn independent_reuse_functions(
    types: &mut TypeTable,
    interner: &mut Interner,
    writer_output_local: u32,
) -> Vec<MirFunction> {
    let r4 = rank1_tensor_ty(types, 4);
    let vacuum = vacuum_ty(types);
    let writer = device_function(
        1,
        interner,
        "writer",
        &[(0, "replacement", r4), (1, "next", r4)],
        &[0],
        vec![collection_statement(
            MirCollectionOp::TensorAdd,
            &[0, 0],
            1,
            r4,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        Vec::new(),
        r4,
        true,
    );
    let reader = device_function(
        2,
        interner,
        "reader",
        &[(0, "old", r4), (1, "stage", r4)],
        &[0],
        vec![collection_statement(
            MirCollectionOp::TensorAdd,
            &[0, 0],
            1,
            r4,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        Vec::new(),
        r4,
        true,
    );
    let main = device_function(
        3,
        interner,
        "main",
        &[
            (20, "old", r4),
            (21, "replacement", r4),
            (22, "stage", r4),
            (23, "new", r4),
        ],
        &[],
        vec![
            host_call_into(2, &[20], 22),
            host_call_into(1, &[21], writer_output_local),
        ],
        None,
        Vec::new(),
        vacuum,
        false,
    );
    vec![writer, reader, main]
}

fn build_independent_reuse()
-> Result<(DeviceProgram, DeviceSemantics), crate::device_program::DeviceProgramBuildError> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let functions = independent_reuse_functions(&mut types, &mut interner, 20);
    let validated = validated(&types, functions);
    build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .map(|(program, semantics)| (program, semantics))
}

fn build_disjoint_host_order()
-> Result<(DeviceProgram, DeviceSemantics), crate::device_program::DeviceProgramBuildError> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let functions = independent_reuse_functions(&mut types, &mut interner, 23);
    let validated = validated(&types, functions);
    build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .map(|(program, semantics)| (program, semantics))
}

/// A host read remains ahead of a later overwrite even when no generated
/// value edge connects the two calls.
#[test]
fn sequential_buffer_reuse_orders_independent_calls_before_overwrite() {
    let (program, semantics) =
        build_independent_reuse().expect("independent calls preserve their host order");
    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| (launch.id.0, launch.kernel_index))
            .collect::<Vec<_>>(),
        vec![(2, 1), (1, 0)],
        "reader runs before the writer despite the reversed declaration order"
    );
    assert_eq!(
        semantics.ordering_dependencies,
        vec![crate::device_semantics::LaunchOrderDependency {
            caller: MirFunctionId(3),
            before: LaunchId(2),
            after: LaunchId(1),
        }],
        "the hazard is recorded separately from value flow"
    );
    let mut region_semantics = semantics.clone();
    region_semantics.observations.clear();
    assert_eq!(
        region_semantics.derive_prepared_regions(
            &program
                .launches
                .iter()
                .map(|launch| launch.id)
                .collect::<Vec<_>>(),
        ),
        vec![crate::device_program::PreparedRegion {
            id: crate::device_program::RegionId(0),
            launches: vec![LaunchId(2), LaunchId(1)],
        }],
        "the read-before-overwrite hazard must keep both launches in one ordered region"
    );
    let actual_regions = semantics.derive_prepared_regions(
        &program
            .launches
            .iter()
            .map(|launch| launch.id)
            .collect::<Vec<_>>(),
    );
    assert_eq!(
        actual_regions
            .iter()
            .flat_map(|region| region.launches.iter().copied())
            .collect::<Vec<_>>(),
        vec![LaunchId(2), LaunchId(1)],
        "observation splitting still emits the earlier read region before the overwrite"
    );
    assert!(
        semantics.dependencies.is_empty(),
        "call ordering does not invent a value dependency"
    );
    let reversed = vec![crate::device_program::PreparedRegion {
        id: crate::device_program::RegionId(0),
        launches: vec![LaunchId(1), LaunchId(2)],
    }];
    assert!(
        matches!(
            semantics.validate_regions(&[LaunchId(1), LaunchId(2)], &reversed),
            Err(
                crate::device_program::DeviceProgramError::RegionOrderViolation {
                    caller: MirFunctionId(3),
                    before: LaunchId(2),
                    after: LaunchId(1),
                }
            )
        ),
        "region validation rejects a sequence that reverses its hazard"
    );
    assert_eq!(
        semantics.roots,
        vec![
            crate::device_program::LaunchId(2),
            crate::device_program::LaunchId(1),
        ],
        "independent roots retain the ordered launch sequence"
    );
    let reader = program
        .kernels
        .iter()
        .find(|kernel| kernel.function == MirFunctionId(2))
        .expect("reader kernel");
    let old = reader
        .resources
        .iter()
        .find(|resource| resource.access == MirKernelResourceAccess::Read)
        .expect("reader consumes old")
        .buffer
        .id;
    assert_eq!(
        semantics
            .initializations
            .iter()
            .find(|fact| fact.buffer == old)
            .map(|fact| fact.policy),
        Some(crate::device_semantics::InitializationPolicy::HostProvided),
        "the initial read is uploaded before the later write"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the ordered roots and their initialization validate together");
}

#[test]
fn host_order_candidates_require_a_shared_buffer_with_a_write() {
    let (mut program, _) = build_independent_reuse().expect("shared-buffer fixture builds");
    assert_eq!(
        crate::device_program::host_order_candidate_pairs(&program),
        BTreeSet::from([(LaunchId(1), LaunchId(2)), (LaunchId(2), LaunchId(1))]),
        "shared read/write access is a host-order candidate"
    );

    let reader = program
        .kernels
        .iter()
        .find(|kernel| kernel.function == MirFunctionId(2))
        .expect("reader kernel");
    let shared_buffer = reader
        .resources
        .iter()
        .find(|resource| resource.access == MirKernelResourceAccess::Read)
        .expect("reader consumes old")
        .buffer
        .id;
    let writer = program
        .kernels
        .iter_mut()
        .find(|kernel| kernel.function == MirFunctionId(1))
        .expect("writer kernel");
    writer
        .resources
        .iter_mut()
        .find(|resource| resource.buffer.id == shared_buffer)
        .expect("writer overwrites old")
        .access = MirKernelResourceAccess::Read;
    assert!(
        crate::device_program::host_order_candidate_pairs(&program).is_empty(),
        "read/read sharing is not an overwrite hazard"
    );
}

#[test]
fn host_call_order_does_not_order_disjoint_buffers() {
    let (program, semantics) = build_disjoint_host_order().expect("disjoint calls build");
    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| (launch.id.0, launch.kernel_index))
            .collect::<Vec<_>>(),
        vec![(1, 0), (2, 1)],
        "disjoint calls retain deterministic declaration order, not host-call order"
    );
    assert!(
        semantics.ordering_dependencies.is_empty(),
        "disjoint buffers do not create order dependencies"
    );
}

#[test]
fn caller_local_host_orders_may_form_a_nonfatal_union_cycle() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 4);
    let vacuum = vacuum_ty(&mut types);
    let caller = |id, name, sequence: &[u32], interner: &mut Interner| {
        device_function(
            id,
            interner,
            name,
            &[(20, "shared", tensor), (21, "stage", tensor)],
            &[],
            sequence
                .iter()
                .map(|&kernel| host_call_into(kernel, &[20], 21))
                .collect(),
            None,
            Vec::new(),
            vacuum,
            false,
        )
    };
    let hosts = vec![
        caller(10, "f", &[1, 2], &mut interner),
        caller(11, "g", &[2, 3], &mut interner),
        caller(12, "h", &[3, 1], &mut interner),
    ];
    let host_program = MirProgram { functions: hosts };
    let wiring = crate::device_program::host_wiring::collect_host_wiring(
        &host_program,
        &BTreeSet::from([MirFunctionId(1), MirFunctionId(2), MirFunctionId(3)]),
    );

    let (mut program, _) = build_independent_reuse().expect("base launch fixture builds");
    let shared = program.kernels[0]
        .resources
        .iter()
        .find(|resource| resource.access == MirKernelResourceAccess::Write)
        .expect("writer output resource")
        .clone();
    for kernel in &mut program.kernels {
        kernel.resources = vec![crate::device_program::DeviceResource {
            access: MirKernelResourceAccess::Write,
            ..shared.clone()
        }];
    }
    let mut third = program.kernels[0].clone();
    third.function = MirFunctionId(3);
    third.entry = "third".to_owned();
    program.kernels[0].function = MirFunctionId(1);
    program.kernels[1].function = MirFunctionId(2);
    program.kernels.push(third);
    program.launches = vec![
        crate::device_program::LaunchUnit {
            id: LaunchId(1),
            kernel_index: 0,
        },
        crate::device_program::LaunchUnit {
            id: LaunchId(2),
            kernel_index: 1,
        },
        crate::device_program::LaunchUnit {
            id: LaunchId(3),
            kernel_index: 2,
        },
    ];

    let order_edges = crate::device_program::retained_host_order_dependencies(&program, &wiring);
    assert_eq!(
        order_edges,
        vec![
            crate::device_semantics::LaunchOrderDependency {
                caller: MirFunctionId(10),
                before: LaunchId(1),
                after: LaunchId(2),
            },
            crate::device_semantics::LaunchOrderDependency {
                caller: MirFunctionId(11),
                before: LaunchId(2),
                after: LaunchId(3),
            },
            crate::device_semantics::LaunchOrderDependency {
                caller: MirFunctionId(12),
                before: LaunchId(3),
                after: LaunchId(1),
            },
        ],
        "f, g, and h contribute their own retained orders"
    );
    let launches = crate::device_program::dependency_ordered_launches(&program, &[], &wiring)
        .expect("a cycle created only by unioning caller-local orders is not a refusal");
    assert_eq!(
        launches.iter().map(|launch| launch.id).collect::<Vec<_>>(),
        vec![LaunchId(1), LaunchId(2), LaunchId(3)],
        "the flat launch inventory is not any caller's execution schedule"
    );
    let semantics = DeviceSemantics {
        roots: vec![LaunchId(1), LaunchId(2), LaunchId(3)],
        ordering_dependencies: order_edges,
        ..DeviceSemantics::default()
    };
    semantics
        .validate(&[LaunchId(1), LaunchId(2), LaunchId(3)])
        .expect("order-only cycles are not value-flow cycles");
    assert_eq!(
        semantics.derive_prepared_regions(&[LaunchId(1), LaunchId(2), LaunchId(3)]),
        vec![crate::device_program::PreparedRegion {
            id: crate::device_program::RegionId(0),
            launches: vec![LaunchId(1), LaunchId(2), LaunchId(3)],
        }],
        "the cyclic union retains connectivity, but is not a usable execution schedule"
    );
    for (caller, scope_launches, expected) in [
        (
            MirFunctionId(10),
            vec![LaunchId(1), LaunchId(2)],
            vec![LaunchId(1), LaunchId(2)],
        ),
        (
            MirFunctionId(11),
            vec![LaunchId(2), LaunchId(3)],
            vec![LaunchId(2), LaunchId(3)],
        ),
        (
            MirFunctionId(12),
            vec![LaunchId(3), LaunchId(1)],
            vec![LaunchId(3), LaunchId(1)],
        ),
    ] {
        let scoped = semantics.derive_prepared_regions_for_caller(caller, &scope_launches);
        let order = scoped
            .iter()
            .flat_map(|region| region.launches.iter().copied())
            .collect::<Vec<_>>();
        assert_eq!(order, expected, "caller {caller:?} keeps its full order");
        semantics
            .validate_regions_for_caller(caller, &scope_launches, &scoped)
            .expect("each caller-local schedule validates independently");
    }
    let bad = vec![crate::device_program::PreparedRegion {
        id: crate::device_program::RegionId(0),
        launches: vec![LaunchId(2), LaunchId(1)],
    }];
    assert!(matches!(
        semantics
            .validate_regions_for_caller(MirFunctionId(10), &[LaunchId(1), LaunchId(2)], &bad,),
        Err(
            crate::device_program::DeviceProgramError::RegionOrderViolation {
                caller: MirFunctionId(10),
                before: LaunchId(1),
                after: LaunchId(2),
            }
        )
    ));
    let regions = semantics.derive_prepared_regions(&[LaunchId(1), LaunchId(2), LaunchId(3)]);
    assert!(
        matches!(
            semantics.validate_regions(&[LaunchId(1), LaunchId(2), LaunchId(3)], &regions),
            Err(
                crate::device_program::DeviceProgramError::RegionOrderViolation {
                    caller: MirFunctionId(12),
                    before: LaunchId(3),
                    after: LaunchId(1),
                }
            )
        ),
        "the context-free union must not pass as an execution schedule by dropping h's order"
    );
}

/// `fwd(w, y)` then `upd(y, w)` in a host loop: `fwd` reads the `w` that `upd`
/// wrote one iteration earlier. That edge is the loop carry, so the launch
/// sequence is the call order (`fwd` before `upd`), although `upd` is declared
/// first, and only the in-iteration `y` edge remains.
#[test]
fn an_in_place_update_in_a_host_loop_is_a_loop_carry_not_a_cycle() {
    let (program, semantics) = build_in_place_update(true).expect("a loop-carried update builds");
    // fwd is declared second (kernel 1, launch id 2) and runs first.
    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| (launch.id.0, launch.kernel_index))
            .collect::<Vec<_>>(),
        vec![(2, 1), (1, 0)],
        "the launch sequence follows the host call order"
    );
    assert_eq!(semantics.roots, vec![crate::device_program::LaunchId(2)]);
    assert_eq!(
        semantics
            .dependencies
            .iter()
            .map(|edge| (edge.producer.0, edge.consumer.0))
            .collect::<Vec<_>>(),
        vec![(2, 1)],
        "only the in-iteration y edge orders a launch: {:?}",
        semantics.dependencies
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the loop-carried program passes the shared semantic gate");
}

/// An unrelated caller's mutually exclusive branch arms have an RPO order opposite to the
/// loop body. That rank must not borrow reachability from the loop and manufacture a cycle.
#[test]
fn caller_order_witnesses_remain_scoped_during_construction() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut functions = in_place_update_functions(&mut types, &mut interner, true);
    let mut branch_host = functions[2].clone();
    branch_host.id = MirFunctionId(4);
    branch_host.name = Some(interner.intern("branch_host"));
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    };
    branch_host.blocks = vec![
        block(
            0,
            Vec::new(),
            MirTerminatorKind::Branch {
                condition: MirOperand::Constant(radix_mir::MirConstant::Bool(true)),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            },
        ),
        block(
            1,
            vec![host_call_into(2, &[20], 21)],
            MirTerminatorKind::Return(None),
        ),
        block(
            2,
            vec![host_call_into(1, &[21], 20)],
            MirTerminatorKind::Return(None),
        ),
    ];
    functions.push(branch_host);
    let validated = validated(&types, functions);
    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("a branch-only caller cannot turn the other caller's loop carry into a cycle");

    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| launch.id)
            .collect::<Vec<_>>(),
        vec![LaunchId(2), LaunchId(1)]
    );
    assert_eq!(
        semantics
            .dependencies
            .iter()
            .map(|edge| (edge.producer, edge.consumer))
            .collect::<Vec<_>>(),
        vec![(LaunchId(2), LaunchId(1))],
        "the within-iteration value flow remains; only the loop carry is omitted"
    );
    assert_eq!(semantics.roots, vec![LaunchId(2)]);
    program
        .validate_with_semantics(&semantics)
        .expect("caller-scoped ordering and value dependencies validate together");
}

/// `fwd(w, y)` then `upd(y, w)` is an ordinary sequential reuse: `fwd` consumes
/// the caller's initial `w`, then `upd` overwrites it. Only the `y` generation
/// produced by `fwd` orders the second launch.
#[test]
fn sequential_buffer_reuse_preserves_initial_generation_and_call_order() {
    let (program, semantics) =
        build_in_place_update(false).expect("a later write does not precede the initial read");
    let fwd = program
        .kernels
        .iter()
        .find(|kernel| kernel.function == MirFunctionId(2))
        .expect("fwd kernel");
    let old = fwd
        .resources
        .iter()
        .find(|resource| resource.access == MirKernelResourceAccess::Read)
        .expect("fwd reads old")
        .buffer
        .id;
    let stage = fwd
        .resources
        .iter()
        .find(|resource| resource.access == MirKernelResourceAccess::Write)
        .expect("fwd writes stage")
        .buffer
        .id;

    assert_eq!(
        program
            .launches
            .iter()
            .map(|launch| (launch.id.0, launch.kernel_index))
            .collect::<Vec<_>>(),
        vec![(2, 1), (1, 0)],
        "host call order puts fwd before upd"
    );
    assert_eq!(
        semantics
            .dependencies
            .iter()
            .map(|edge| (edge.producer, edge.consumer, edge.buffer))
            .collect::<Vec<_>>(),
        vec![(
            crate::device_program::LaunchId(2),
            crate::device_program::LaunchId(1),
            stage,
        )],
        "the stage generation orders upd; the later old write is not a producer of fwd's input"
    );
    assert_eq!(
        semantics
            .initializations
            .iter()
            .find(|fact| fact.buffer == old)
            .map(|fact| fact.policy),
        Some(crate::device_semantics::InitializationPolicy::HostProvided),
        "old starts from its caller-provided value"
    );
    assert_eq!(
        semantics
            .initializations
            .iter()
            .find(|fact| fact.buffer == stage)
            .map(|fact| fact.policy),
        Some(crate::device_semantics::InitializationPolicy::KernelInitialized),
        "stage is first defined by fwd"
    );
    let old_value = semantics
        .bindings
        .iter()
        .find(|binding| binding.buffer == old)
        .expect("old value binding")
        .value;
    let stage_value = semantics
        .bindings
        .iter()
        .find(|binding| binding.buffer == stage)
        .expect("stage value binding")
        .value;
    assert_eq!(
        semantics
            .generations
            .iter()
            .filter(|generation| generation.value == old_value)
            .map(|generation| (generation.generation, generation.produced_by))
            .collect::<Vec<_>>(),
        vec![(1, crate::device_program::LaunchId(1))],
        "upd produces old generation 1 after fwd consumes its initial generation"
    );
    assert_eq!(
        semantics
            .generations
            .iter()
            .filter(|generation| generation.value == stage_value)
            .map(|generation| (generation.generation, generation.produced_by))
            .collect::<Vec<_>>(),
        vec![(1, crate::device_program::LaunchId(2))],
        "fwd produces the stage generation consumed by upd"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("initialization, generations and dependencies validate together");
}

/// The two-kernel mutual-overwrite cycle: `react` reads `old` and writes
/// `stage`, `finish` reads `stage` and writes `old`, and the host calls
/// `react`, `finish`, `react` again — the second `react` consumes the `old`
/// `finish` overwrote, while `finish` consumes `stage` from `react`: neither
/// call can go first.
fn mutual_overwrite_cycle_functions(
    types: &mut TypeTable,
    interner: &mut Interner,
) -> Vec<MirFunction> {
    let r4 = rank1_tensor_ty(types, 4);
    let kernel = |interner: &mut Interner,
                  id: u32,
                  name: &str,
                  input: &'static str,
                  output: &'static str| {
        device_function(
            id,
            interner,
            name,
            &[(0, input, r4), (1, output, r4)],
            &[0],
            vec![collection_statement(
                MirCollectionOp::TensorAdd,
                &[0, 0],
                1,
                r4,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            Vec::new(),
            r4,
            true,
        )
    };
    let react = kernel(interner, 1, "react", "old_in", "stage_out");
    let finish = kernel(interner, 2, "finish", "stage_in", "old_out");
    let main = device_function(
        3,
        interner,
        "main",
        &[(20, "old", r4), (21, "stage", r4)],
        &[],
        vec![
            host_call_into(1, &[20], 21),
            host_call_into(2, &[21], 20),
            host_call_into(1, &[20], 21),
        ],
        None,
        Vec::new(),
        vacuum_ty(types),
        false,
    );
    vec![react, finish, main]
}

/// A genuine mutual-overwrite cycle fails construction with a witness that
/// names the buffer and the writing and reading kernel calls — not a bare
/// graph sentence.
#[test]
fn a_mutual_overwrite_cycle_names_buffer_and_both_calls() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let functions = mutual_overwrite_cycle_functions(&mut types, &mut interner);
    let validated = validated(&types, functions);
    let error = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect_err("a mutual overwrite cycle cannot be ordered");
    let crate::device_program::DeviceProgramBuildError::LaunchOrder { witness } = error else {
        panic!("expected a launch-order cycle, got {error:?}");
    };
    // The fixture's kernels are built from bare collection statements (no
    // param-linked source local), so the buffer keeps the role-based
    // fallback name; a source-level kernel names its parameter instead
    // (proved end to end in the faber device tests).
    assert_eq!(
        witness.buffer.as_ref().map(|(_, name)| name.as_str()),
        Some("output_1"),
        "the witness names the buffer that closes the loop: {witness:?}"
    );
    assert_eq!(witness.writer.function_name.as_deref(), Some("react"));
    assert_eq!(witness.reader.function_name.as_deref(), Some("finish"));
    assert_eq!(witness.writer.function, MirFunctionId(1));
    assert_eq!(witness.reader.function, MirFunctionId(2));
    // The host calls live in `main`, the package entry: the spans are
    // entry-file provenanced and a route may qualify them with file and
    // line. Kernels declared before `main` keep their first host call.
    assert!(
        witness
            .writer
            .host_call
            .is_some_and(|call| call.in_entry_function && call.host == MirFunctionId(3))
    );
    assert!(
        witness
            .reader
            .host_call
            .is_some_and(|call| call.in_entry_function && call.host == MirFunctionId(3))
    );
}

// ── DPSC-U4a gap 2 + 4 fixtures: a minimal training program (forward loss,
//    generated companion, train_step) mirroring the faber S5-U5 oracle ────

const FORWARD_FN: u32 = 1;
const STEP_FN: u32 = 2;
const COMPANION_FN: u32 = 3;
const PRIMAL_DEF: DefId = DefId(8);
const COMPANION_DEF: DefId = DefId(9);

/// loss(x, w) = x*w — the device-resident forward (its return output is the
/// declared per-step observation).
fn forward_function(types: &mut TypeTable, interner: &mut Interner) -> MirFunction {
    let r2 = rank1_tensor_ty(types, 2);
    device_function(
        FORWARD_FN,
        interner,
        "loss",
        &[(0, "x", r2), (1, "w", r2), (2, "product", r2)],
        &[0, 1],
        vec![collection_statement(
            MirCollectionOp::TensorMul,
            &[0, 1],
            2,
            r2,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
        Vec::new(),
        r2,
        true,
    )
}

/// `train_step(w`, gw) = (w - gw) — the optimizer step; its tuple update
/// output aliases the parameter buffer (the in-place update, S5-U5).
fn train_step_function(types: &mut TypeTable, interner: &mut Interner) -> MirFunction {
    let r2 = rank1_tensor_ty(types, 2);
    let tuple_ty = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let (construct, temp) = tuple_construct(&[2], tuple_ty);
    device_function(
        STEP_FN,
        interner,
        "train_step",
        &[(0, "w", r2), (1, "gw", r2), (2, "nw", r2)],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorSub, &[0, 1], 2, r2),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        false,
    )
}

/// The generated backward companion: `loss_backward(x`, w, upstream) =
/// (gx, gw) — a tuple gradient return whose slots the gradient-flow link
/// feeds into the `train_step`.
/// The compute flag selects the companion's shader stage, so post-GT12 drivers
/// can run it as Compute.
fn companion_function(
    types: &mut TypeTable,
    interner: &mut Interner,
    compute: bool,
) -> MirFunction {
    let r2 = rank1_tensor_ty(types, 2);
    let tuple_ty = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let (construct, temp) = tuple_construct(&[3, 4], tuple_ty);
    let mut function = device_function(
        COMPANION_FN,
        interner,
        "loss_backward",
        &[
            (0, "x", r2),
            (1, "w", r2),
            (2, "upstream", r2),
            (3, "gx", r2),
            (4, "gw", r2),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 2], 3, r2),
            collection_statement(MirCollectionOp::TensorMul, &[1, 2], 4, r2),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        compute,
    );
    function.source = Some(COMPANION_DEF);
    function
}

fn training_companions(tensor_id: TypeId) -> MirCompanionMap {
    let mut map = MirCompanionMap::default();
    map.insert(LosslessMirCompanionEntry {
        primal: PRIMAL_DEF,
        companion: COMPANION_DEF,
        derivative: radix_mir::device::MirCompanionDerivativeKind::ReverseModeVjp,
        device_resident: true,
        selected_inputs: vec![
            MirCompanionSelectedInput {
                param: DefId(100),
                position: 0,
                ty: tensor_id,
                gradient_slot: 0,
                gradient_plan: None,
            },
            MirCompanionSelectedInput {
                param: DefId(101),
                position: 1,
                ty: tensor_id,
                gradient_slot: 1,
                gradient_plan: None,
            },
        ],
        selected_outputs: vec![MirCompanionSelectedOutput {
            position: 0,
            ty: tensor_id,
            upstream_gradient_ty: tensor_id,
        }],
    });
    map
}

fn training_facts() -> DeviceTrainingFacts {
    DeviceTrainingFacts {
        device_function_ids: vec![MirFunctionId(STEP_FN)],
        persistent_buffers: BTreeSet::from_iter([(
            MirFunctionId(STEP_FN),
            MirLocalId(0),
            TrainingLeafPath::default(),
        )]),
        trainable: vec![DeviceTrainableParam {
            step_function: MirFunctionId(STEP_FN),
            param_position: 0,
            update_output: 0,
            param_path: TrainingLeafPath::default(),
            update_path: TrainingLeafPath::default(),
            selected_by: None,
            companion_input: None,
        }],
        gradients: vec![DeviceGradientLink {
            step_function: MirFunctionId(STEP_FN),
            gradient_position: 1,
            companion: COMPANION_DEF,
            gradient_slot: 1,
            producer_path: TrainingLeafPath::default(),
            consumer_path: TrainingLeafPath::default(),
        }],
        ..Default::default()
    }
}

/// The three training kernels without a host caller.
fn training_functions_without_host(
    types: &mut TypeTable,
    interner: &mut Interner,
    compute_companion: bool,
) -> Vec<MirFunction> {
    let forward = forward_function(types, interner);
    let step = train_step_function(types, interner);
    let companion = companion_function(types, interner, compute_companion);
    vec![forward, step, companion]
}

/// A host `main` that calls the forward, companion, and step with one host
/// local for the persistent parameter `w`.
fn training_host_main(types: &mut TypeTable, interner: &mut Interner) -> MirFunction {
    let r2 = rank1_tensor_ty(types, 2);
    let companion_result = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let step_result = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    device_function(
        4,
        interner,
        "main",
        &[
            (20, "x", r2),
            (21, "w", r2),
            (22, "loss", r2),
            (23, "gw", r2),
            (24, "companion_result", companion_result),
            (25, "step_result", step_result),
        ],
        &[],
        vec![
            host_call_into(FORWARD_FN, &[20, 21], 22),
            host_call_into(COMPANION_FN, &[20, 21, 23], 24),
            host_call_into(STEP_FN, &[21, 23], 25),
        ],
        None,
        Vec::new(),
        vacuum_ty(types),
        false,
    )
}

/// The three training kernels plus a host caller whose calls all pass the
/// same persistent-parameter local.
fn training_functions(
    types: &mut TypeTable,
    interner: &mut Interner,
    compute_companion: bool,
) -> Vec<MirFunction> {
    let mut functions = training_functions_without_host(types, interner, compute_companion);
    functions.push(training_host_main(types, interner));
    functions
}

/// `compute_companion` selects the companion's shader stage (Compute when true).
fn training_fixture<R>(
    compute_companion: bool,
    run: impl FnOnce(&Interner, &ValidatedMir<'_>, &MirCompanionMap) -> R,
) -> R {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let functions = training_functions(&mut types, &mut interner, compute_companion);
    let companions = training_companions(tensor_id);
    let validated = validated(&types, functions);
    run(&interner, &validated, &companions)
}

/// Build a training fixture from an explicit function set.
fn build_training_functions(
    types: &TypeTable,
    interner: &Interner,
    functions: Vec<MirFunction>,
    companions: &MirCompanionMap,
    facts: &DeviceTrainingFacts,
) -> Result<(DeviceProgram, DeviceSemantics), crate::device_program::DeviceProgramBuildError> {
    let validated = validated(types, functions);
    build_device_program(
        &validated,
        interner,
        companions,
        Some(facts),
        DeviceProgramLifetime::RepeatingStep,
        &fixture_metadata(&validated.program().functions),
    )
    .map(|(program, semantics)| (program, semantics))
}

/// `train_step(w, gw, src) = (w - gw)` with the source param read into a
/// scratch product, so the source keeps a plain read slot and the update
/// tuple shape is unchanged.
fn train_step_function_with_source(types: &mut TypeTable, interner: &mut Interner) -> MirFunction {
    let r2 = rank1_tensor_ty(types, 2);
    let tuple_ty = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let (construct, temp) = tuple_construct(&[3], tuple_ty);
    device_function(
        STEP_FN,
        interner,
        "train_step",
        &[
            (0, "w", r2),
            (1, "gw", r2),
            (2, "src", r2),
            (3, "nw", r2),
            (4, "scratch", r2),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorSub, &[0, 1], 3, r2),
            collection_statement(MirCollectionOp::TensorMul, &[2, 3], 4, r2),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        false,
    )
}

/// A per-step source input keeps `PerStep` buffer lifetime while the persistent
/// parameter stays `PerProgram` with its in-place update alias intact.
#[test]
fn training_source_input_is_step_scoped_and_param_stays_resident() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let facts = DeviceTrainingFacts {
        sources: vec![DeviceStepSource {
            step_function: MirFunctionId(STEP_FN),
            source_position: 2,
            source_local: MirLocalId(2),
        }],
        ..training_facts()
    };
    let forward = forward_function(&mut types, &mut interner);
    let step = train_step_function_with_source(&mut types, &mut interner);
    let companion = companion_function(&mut types, &mut interner, false);
    let r2 = rank1_tensor_ty(&mut types, 2);
    let companion_result = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let step_result = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let main = device_function(
        4,
        &mut interner,
        "main",
        &[
            (20, "x", r2),
            (21, "w", r2),
            (22, "loss", r2),
            (23, "gw", r2),
            (24, "companion_result", companion_result),
            (25, "step_result", step_result),
            (26, "src", r2),
        ],
        &[],
        vec![
            host_call_into(FORWARD_FN, &[20, 21], 22),
            host_call_into(COMPANION_FN, &[20, 21, 23], 24),
            host_call_into(STEP_FN, &[21, 23, 26], 25),
        ],
        None,
        Vec::new(),
        vacuum_ty(&mut types),
        false,
    );
    let functions = vec![forward, step, companion, main];

    let (program, _semantics) =
        build_training_functions(&types, &interner, functions, &companions, &facts)
            .expect("the training program with a source builds");
    program.validate().expect("the program validates");

    let step_kernel = program
        .kernels
        .iter()
        .find(|kernel| kernel.function == MirFunctionId(STEP_FN))
        .expect("the train_step kernel exists");
    let param_id = step_kernel
        .resources
        .iter()
        .find(|resource| resource.buffer.name == "w")
        .expect("the step kernel reads the param")
        .buffer
        .id;
    let source_id = step_kernel
        .resources
        .iter()
        .find(|resource| resource.buffer.name == "src")
        .expect("the step kernel reads the source")
        .buffer
        .id;
    assert_ne!(param_id, source_id, "the source does not join the param");
    let source_slots: Vec<_> = step_kernel
        .resources
        .iter()
        .filter(|resource| resource.buffer.id == source_id)
        .collect();
    assert!(!source_slots.is_empty());
    for slot in &source_slots {
        assert_eq!(
            slot.buffer.lifetime,
            BufferLifetime::PerStep,
            "the source buffer is per-step, never frozen per-program"
        );
        assert_ne!(
            slot.buffer.role,
            BufferRole::InOut,
            "the source is not persistent InOut state"
        );
    }
    let param_slots: Vec<_> = step_kernel
        .resources
        .iter()
        .filter(|resource| resource.buffer.id == param_id)
        .collect();
    assert_eq!(
        param_slots.len(),
        2,
        "the update alias is intact: the param buffer keeps its read and write slots"
    );
    for slot in &param_slots {
        assert_eq!(
            slot.buffer.lifetime,
            BufferLifetime::PerProgram,
            "the param buffer stays resident"
        );
    }
}

/// A step with two independently read sources.
fn train_step_function_with_two_sources(
    types: &mut TypeTable,
    interner: &mut Interner,
) -> MirFunction {
    let r2 = rank1_tensor_ty(types, 2);
    let tuple_ty = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let (construct, temp) = tuple_construct(&[3], tuple_ty);
    device_function(
        STEP_FN,
        interner,
        "train_step",
        &[
            (0, "w", r2),
            (1, "gw", r2),
            (2, "src", r2),
            (3, "nw", r2),
            (4, "scratch", r2),
            (5, "src2", r2),
            (6, "scratch2", r2),
        ],
        &[0, 1, 2, 5],
        vec![
            collection_statement(MirCollectionOp::TensorSub, &[0, 1], 3, r2),
            collection_statement(MirCollectionOp::TensorMul, &[2, 3], 4, r2),
            collection_statement(MirCollectionOp::TensorMul, &[5, 3], 6, r2),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![radix_mir::MirTemp {
            id: temp,
            ty: tuple_ty,
            span: span(),
        }],
        tuple_ty,
        false,
    )
}

/// Distinct lockstep source inputs must not alias one another or the parameter.
#[test]
fn training_lockstep_sources_are_distinct_step_scoped_buffers() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let facts = DeviceTrainingFacts {
        sources: vec![
            DeviceStepSource {
                step_function: MirFunctionId(STEP_FN),
                source_position: 2,
                source_local: MirLocalId(2),
            },
            DeviceStepSource {
                step_function: MirFunctionId(STEP_FN),
                source_position: 3,
                source_local: MirLocalId(5),
            },
        ],
        ..training_facts()
    };
    let forward = forward_function(&mut types, &mut interner);
    let step = train_step_function_with_two_sources(&mut types, &mut interner);
    let companion = companion_function(&mut types, &mut interner, false);
    let r2 = rank1_tensor_ty(&mut types, 2);
    let companion_result = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let step_result = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let main = device_function(
        4,
        &mut interner,
        "main",
        &[
            (20, "x", r2),
            (21, "w", r2),
            (22, "loss", r2),
            (23, "gw", r2),
            (24, "companion_result", companion_result),
            (25, "step_result", step_result),
            (26, "src", r2),
            (27, "src2", r2),
        ],
        &[],
        vec![
            host_call_into(FORWARD_FN, &[20, 21], 22),
            host_call_into(COMPANION_FN, &[20, 21, 23], 24),
            host_call_into(STEP_FN, &[21, 23, 26, 27], 25),
        ],
        None,
        Vec::new(),
        vacuum_ty(&mut types),
        false,
    );
    let functions = vec![forward, step, companion, main];

    let (program, _semantics) =
        build_training_functions(&types, &interner, functions, &companions, &facts)
            .expect("the training program with a source builds");
    program.validate().expect("the program validates");

    let step_kernel = program
        .kernels
        .iter()
        .find(|kernel| kernel.function == MirFunctionId(STEP_FN))
        .expect("the train_step kernel exists");
    let param_id = step_kernel
        .resources
        .iter()
        .find(|resource| resource.buffer.name == "w")
        .expect("the step kernel reads the param")
        .buffer
        .id;
    let source_id = step_kernel
        .resources
        .iter()
        .find(|resource| resource.buffer.name == "src")
        .expect("the step kernel reads the source")
        .buffer
        .id;
    assert_ne!(param_id, source_id, "the source does not join the param");
    let source2 = step_kernel
        .resources
        .iter()
        .find(|resource| resource.buffer.name == "src2")
        .expect("the step kernel reads the second source");
    assert_ne!(
        source2.buffer.id, source_id,
        "lockstep sources stay distinct"
    );
    assert_ne!(
        source2.buffer.id, param_id,
        "the second source is not the parameter"
    );
    assert_eq!(source2.buffer.lifetime, BufferLifetime::PerStep);
    assert_ne!(source2.buffer.role, BufferRole::InOut);
    let source_slots: Vec<_> = step_kernel
        .resources
        .iter()
        .filter(|resource| resource.buffer.id == source_id)
        .collect();
    assert!(!source_slots.is_empty());
    for slot in &source_slots {
        assert_eq!(
            slot.buffer.lifetime,
            BufferLifetime::PerStep,
            "the source buffer is per-step, never frozen per-program"
        );
        assert_ne!(
            slot.buffer.role,
            BufferRole::InOut,
            "the source is not persistent InOut state"
        );
    }
    let param_slots: Vec<_> = step_kernel
        .resources
        .iter()
        .filter(|resource| resource.buffer.id == param_id)
        .collect();
    assert_eq!(
        param_slots.len(),
        2,
        "the update alias is intact: the param buffer keeps its read and write slots"
    );
    for slot in &param_slots {
        assert_eq!(
            slot.buffer.lifetime,
            BufferLifetime::PerProgram,
            "the param buffer stays resident"
        );
    }
}

/// Rename every parameter and local, keeping IDs and types unchanged.
fn rename_every_param_and_local(functions: &mut [MirFunction], interner: &mut Interner) {
    for function in functions {
        for param in &mut function.params {
            param.name =
                Some(interner.intern(&format!("renamed_p_{}_{}", function.id.0, param.local.0)));
        }
        for local in &mut function.locals {
            local.name =
                Some(interner.intern(&format!("renamed_l_{}_{}", function.id.0, local.id.0)));
        }
    }
}

/// A host `Call` with arbitrary operand arguments and an optional destination.
fn host_call_with(callee: u32, args: Vec<MirOperand>, destination: Option<u32>) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: destination.map(|local| MirPlace::local(MirLocalId(local))),
            callee: radix_mir::MirCallee::Function(MirFunctionId(callee)),
            args,
        },
        span: span(),
    }
}

/// Renaming every training parameter and local changes only the names the
/// built program carries.
#[test]
fn training_program_is_invariant_under_parameter_and_local_renaming() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let facts = training_facts();

    let original = training_functions(&mut types, &mut interner, false);
    let (mut original_program, mut original_semantics) =
        build_training_functions(&types, &interner, original, &companions, &facts)
            .expect("the original training program builds");

    let mut renamed = training_functions(&mut types, &mut interner, false);
    rename_every_param_and_local(&mut renamed, &mut interner);
    let (mut renamed_program, mut renamed_semantics) =
        build_training_functions(&types, &interner, renamed, &companions, &facts)
            .expect("the renamed training program builds");

    let names = |program: &DeviceProgram| -> Vec<String> {
        program
            .kernels
            .iter()
            .flat_map(|kernel| kernel.resources.iter().map(|r| r.buffer.name.clone()))
            .collect()
    };
    assert_ne!(
        names(&original_program),
        names(&renamed_program),
        "the rename really changed the names carried by the program"
    );

    blank_names(&mut original_program, &mut original_semantics);
    blank_names(&mut renamed_program, &mut renamed_semantics);
    assert_eq!(
        original_program, renamed_program,
        "the training program differs by more than names"
    );
    assert_eq!(
        original_semantics, renamed_semantics,
        "the training semantics differ by more than names"
    );
}

/// Two same-named reads reached by different host locals stay separate buffers
/// in a device-resident program.
#[test]
fn device_resident_same_named_reads_with_different_host_values_stay_separate() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let forward = forward_function(&mut types, &mut interner);
    let companion = companion_function(&mut types, &mut interner, false);
    let r2 = rank1_tensor_ty(&mut types, 2);
    let companion_result = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let main = device_function(
        4,
        &mut interner,
        "main",
        &[
            (20, "x", r2),
            (21, "w", r2),
            (22, "loss", r2),
            (23, "upstream", r2),
            (24, "companion_result", companion_result),
            (25, "v", r2),
        ],
        &[],
        vec![
            host_call_into(FORWARD_FN, &[20, 21], 22),
            host_call_into(COMPANION_FN, &[20, 25, 23], 24),
        ],
        None,
        Vec::new(),
        vacuum_ty(&mut types),
        false,
    );
    let validated = validated(&types, vec![forward, companion, main]);
    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the device-resident program builds");

    let read_buffer = |function: u32| {
        program
            .kernels
            .iter()
            .find(|kernel| kernel.function == MirFunctionId(function))
            .and_then(|kernel| {
                kernel
                    .resources
                    .iter()
                    .find(|resource| {
                        resource.buffer.name == "w"
                            && resource.access == MirKernelResourceAccess::Read
                    })
                    .map(|resource| resource.buffer.id)
            })
            .expect("the kernel reads a slot named w")
    };
    assert_ne!(
        read_buffer(FORWARD_FN),
        read_buffer(COMPANION_FN),
        "different host locals keep same-named reads on separate buffers"
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the program passes the shared semantic gate");
}

/// A training program with no host caller has no host evidence for its
/// persistent parameter reads.
#[test]
fn training_persistent_reads_without_a_host_caller_fail() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let facts = training_facts();
    let functions = training_functions_without_host(&mut types, &mut interner, false);

    let error = build_training_functions(&types, &interner, functions, &companions, &facts)
        .expect_err("the persistent read has no host caller");
    assert!(
        matches!(
            error,
            crate::device_program::DeviceProgramBuildError::UnjoinedPersistentRead { kernel, position }
                if kernel == MirFunctionId(STEP_FN) && position == 0
        ),
        "expected the step's persistent slot, got {error:?}"
    );
}

/// A call with an operand the collector cannot identify leaves the read
/// unjoined to the persistent parameter.
#[test]
fn training_persistent_read_with_an_unknown_operand_fails() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let facts = training_facts();
    let mut functions = training_functions_without_host(&mut types, &mut interner, false);
    let r2 = rank1_tensor_ty(&mut types, 2);
    let companion_result = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let step_result = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let main = device_function(
        4,
        &mut interner,
        "main",
        &[
            (20, "x", r2),
            (21, "w", r2),
            (22, "loss", r2),
            (23, "gw", r2),
            (24, "companion_result", companion_result),
            (25, "step_result", step_result),
            (26, "loss_unknown", r2),
            (28, "unknown_input", r2),
        ],
        &[],
        vec![
            copy_statement(28, 21, r2),
            host_call_into(FORWARD_FN, &[20, 21], 22),
            host_call_with(
                FORWARD_FN,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(20))),
                    MirOperand::Value(radix_mir::MirValueId(28)),
                ],
                Some(26),
            ),
            host_call_into(COMPANION_FN, &[20, 21, 23], 24),
            host_call_into(STEP_FN, &[21, 23], 25),
        ],
        None,
        Vec::new(),
        vacuum_ty(&mut types),
        false,
    );
    functions.push(main);

    let error = build_training_functions(&types, &interner, functions, &companions, &facts)
        .expect_err("an unknown operand leaves the persistent read unjoined");
    assert!(
        matches!(
            error,
            crate::device_program::DeviceProgramBuildError::UnjoinedPersistentRead { kernel, position }
                if kernel == MirFunctionId(FORWARD_FN) && position == 1
        ),
        "expected the forward's w slot, got {error:?}"
    );
}

/// A second call to the persistent read with a different host local also
/// leaves it unjoined.
#[test]
fn training_persistent_read_with_a_different_host_local_fails() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor_id = rank1_tensor_ty(&mut types, 2).semantic_id();
    let companions = training_companions(tensor_id);
    let facts = training_facts();
    let mut functions = training_functions_without_host(&mut types, &mut interner, false);
    let r2 = rank1_tensor_ty(&mut types, 2);
    let companion_result = MirType::semantic(types.tuple(vec![r2.semantic_id(), r2.semantic_id()]));
    let step_result = MirType::semantic(types.tuple(vec![r2.semantic_id()]));
    let main = device_function(
        4,
        &mut interner,
        "main",
        &[
            (20, "x", r2),
            (21, "w", r2),
            (22, "loss", r2),
            (23, "gw", r2),
            (24, "companion_result", companion_result),
            (25, "v", r2),
            (26, "loss_v", r2),
            (27, "step_result", step_result),
        ],
        &[],
        vec![
            host_call_into(FORWARD_FN, &[20, 21], 22),
            host_call_into(FORWARD_FN, &[20, 25], 26),
            host_call_into(COMPANION_FN, &[20, 21, 23], 24),
            host_call_into(STEP_FN, &[21, 23], 27),
        ],
        None,
        Vec::new(),
        vacuum_ty(&mut types),
        false,
    );
    functions.push(main);

    let error = build_training_functions(&types, &interner, functions, &companions, &facts)
        .expect_err("a second host local leaves the persistent read unjoined");
    assert!(
        matches!(
            error,
            crate::device_program::DeviceProgramBuildError::UnjoinedPersistentRead { kernel, position }
                if kernel == MirFunctionId(FORWARD_FN) && position == 1
        ),
        "expected the forward's w slot, got {error:?}"
    );
}

// ── DPSC-U4a gap 2: param-update/gradient aliasing (oracle: faber
//    device_test.rs `repeating_step_constructor_materializes_training_
//    program`) ───────────────────────────────────────────────────────────

/// The `train_step` kernel binds the trainable param as an `InOut` slot AND
/// aliases its update output slot to the same buffer (the in-place update);
/// the param is `PerProgram` with `HostProvided` init and carries no
/// dependency edge (persistent state); the gradient input aliases the
/// companion's gradient output buffer (the backward → `train_step` edge).
#[test]
fn constructor_aliases_param_updates_and_gradients() {
    let facts = training_facts();

    training_fixture(false, |interner, validated, companions| {
        let (program, semantics) = build_device_program(
            validated,
            interner,
            companions,
            Some(&facts),
            DeviceProgramLifetime::RepeatingStep,
            &fixture_metadata(&validated.program().functions),
        )
        .expect("the training program builds");

        program.validate().expect("constructed program validates");
        let step_kernel = program
            .kernels
            .iter()
            .find(|kernel| kernel.function == MirFunctionId(STEP_FN))
            .expect("the train_step kernel exists");
        assert_eq!(step_kernel.entry, "k2", "the step entry is neutral k<id>");

        // The trainable param `w` projects to ONE buffer with a read slot and
        // a write slot in the step kernel (the in-place update).
        let param_id = step_kernel
            .resources
            .iter()
            .find(|resource| resource.buffer.name == "w")
            .expect("the step kernel reads the param")
            .buffer
            .id;
        let slots: Vec<_> = step_kernel
            .resources
            .iter()
            .filter(|resource| resource.buffer.id == param_id)
            .collect();
        assert_eq!(
            slots.len(),
            2,
            "the train_step kernel reads and writes the param buffer (in-place update)"
        );
        for slot in &slots {
            assert_eq!(slot.buffer.role, BufferRole::InOut);
            assert_eq!(slot.buffer.lifetime, BufferLifetime::PerProgram);
        }
        assert!(
            slots
                .iter()
                .any(|slot| slot.access == MirKernelResourceAccess::Read)
                && slots
                    .iter()
                    .any(|slot| slot.access == MirKernelResourceAccess::Write),
            "the param buffer has a read slot and a write slot in the step kernel"
        );

        // The forward kernel reads the param as a plain read of the same buffer.
        let forward_kernel = program
            .kernels
            .iter()
            .find(|kernel| kernel.function == MirFunctionId(FORWARD_FN))
            .expect("the forward kernel exists");
        assert_eq!(
            forward_kernel.entry, "k1",
            "the forward entry is neutral k<id>"
        );
        let forward_reads: Vec<_> = forward_kernel
            .resources
            .iter()
            .filter(|resource| resource.buffer.id == param_id)
            .collect();
        assert!(
            !forward_reads.is_empty()
                && forward_reads
                    .iter()
                    .all(|slot| slot.access == MirKernelResourceAccess::Read),
            "the forward reads the param without writing it"
        );

        // The gradient input `gw` aliases the companion's gradient output
        // buffer (the backward → train_step data-flow edge).
        let companion_kernel = program
            .kernels
            .iter()
            .find(|kernel| kernel.function == MirFunctionId(COMPANION_FN))
            .expect("the companion kernel exists");
        assert_eq!(
            companion_kernel.entry, "k3",
            "the companion entry is neutral k<id>"
        );
        let gw_buffer = step_kernel
            .resources
            .iter()
            .find(|resource| resource.buffer.name == "gw")
            .expect("the step kernel reads the gradient")
            .buffer
            .id;
        assert!(
            companion_kernel
                .resources
                .iter()
                .any(|resource| resource.buffer.id == gw_buffer
                    && resource.access == MirKernelResourceAccess::Write),
            "the companion's gradient write and the step's gradient read are one buffer"
        );

        // The params mint HostProvided init (never ZeroFill despite the InOut
        // access) and carry no dependency edge (the persistent-state
        // exclusion).
        for fact in &semantics.initializations {
            if fact.buffer == param_id {
                assert_eq!(
                    fact.policy,
                    crate::device_semantics::InitializationPolicy::HostProvided,
                    "the param buffer is HostProvided, copied in exactly once"
                );
            }
        }
        assert!(
            !semantics
                .dependencies
                .iter()
                .any(|edge| edge.buffer == param_id),
            "no param edge rides the dependency graph (persistent state)"
        );
    });
}

// ── DPSC-U4a gap 4: S5A-U1 declared cadence/results ─────────────────────

/// The DECLARED observation cadence set: the forward's return output (the
/// loss) is the single `PerStep` result; the final params are declared
/// `EndOfRun`.
#[test]
fn constructor_declares_observation_cadence() {
    let facts = training_facts();

    training_fixture(false, |interner, validated, companions| {
        let (program, _semantics) = build_device_program(
            validated,
            interner,
            companions,
            Some(&facts),
            DeviceProgramLifetime::RepeatingStep,
            &fixture_metadata(&validated.program().functions),
        )
        .expect("the training program builds");

        assert_eq!(program.lifetime, DeviceProgramLifetime::RepeatingStep);

        // The single PerStep observation: the forward's return output.
        let per_step: Vec<_> = program
            .results
            .iter()
            .filter(|result| result.cadence == ObservationCadence::PerStep)
            .collect();
        assert_eq!(per_step.len(), 1, "one per-step loss observation");
        assert_eq!(per_step[0].buffer.role, BufferRole::Output);

        // The params are declared EndOfRun finals (alongside the final
        // forward / gradient outputs — every other written final).
        let end_of_run: Vec<_> = program
            .results
            .iter()
            .filter(|result| result.cadence == ObservationCadence::EndOfRun)
            .collect();
        assert!(
            end_of_run.iter().any(|result| result.buffer.name == "w"),
            "the final params are declared EndOfRun: {:?}",
            program.results
        );
    });
}

/// S5A-U1 forward-set purity: a device-resident companion that carries the
/// compute stage (the post-GT12 driver shape) is still NOT a forward kernel —
/// it is admitted through the companion map, not a metadata row, and the
/// per-step observation must stay the FORWARD kernel's return output, never
/// the companion's first gradient write.
#[test]
fn forward_set_excludes_compute_stage_companions_from_per_step_observation() {
    let facts = training_facts();

    training_fixture(true, |interner, validated, companions| {
        // Metadata covers the forward and step kernels only: the real driver
        // admits the companion through the companion map, not a metadata row.
        let declared: Vec<MirFunction> = validated
            .program()
            .functions
            .iter()
            .filter(|function| function.id != MirFunctionId(COMPANION_FN))
            .cloned()
            .collect();
        let metadata = fixture_metadata(&declared);

        let (program, _semantics) = build_device_program(
            validated,
            interner,
            companions,
            Some(&facts),
            DeviceProgramLifetime::RepeatingStep,
            &metadata,
        )
        .expect("the training program builds with a compute-stage companion");

        let per_step: Vec<_> = program
            .results
            .iter()
            .filter(|result| result.cadence == ObservationCadence::PerStep)
            .collect();
        assert_eq!(per_step.len(), 1, "one per-step loss observation");
        // The forward's return local (`product`, local 2) is the kernel's
        // ABI output — `output_2` — never the companion's first gradient
        // write (`gx`).
        assert_eq!(
            per_step[0].buffer.name, "output_2",
            "the observation is the forward's return output, not the companion's `gx` write: {:?}",
            program.results
        );
        let launch = program
            .launches
            .iter()
            .find(|launch| launch.id == per_step[0].produced_by)
            .expect("the observation's producing launch exists");
        assert_eq!(
            program.kernels[launch.kernel_index].function,
            MirFunctionId(FORWARD_FN),
            "the observed output is produced by the forward kernel"
        );
    });
}

/// The empty-device-set early return keeps the caller-supplied lifetime:
/// training facts plus `RepeatingStep` yield the empty program with that
/// lifetime, not a `SingleRun` downgrade.
#[test]
fn empty_device_set_keeps_the_supplied_repeating_step_lifetime() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let scalar = f32(&mut types);
    let host_only = device_function(
        1,
        &mut interner,
        "host_only",
        &[(0, "value", scalar)],
        &[0],
        Vec::new(),
        Some(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
        Vec::new(),
        scalar,
        false,
    );
    let validated = validated(&types, vec![host_only]);
    let facts = DeviceTrainingFacts::default();

    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        Some(&facts),
        DeviceProgramLifetime::RepeatingStep,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("a program with no device body builds the empty pair");

    assert!(program.kernels.is_empty(), "no device body, no kernels");
    assert_eq!(
        program.lifetime,
        DeviceProgramLifetime::RepeatingStep,
        "the supplied lifetime is kept, not downgraded"
    );
}

/// An elementwise-only body is ONE whole-function kernel whose resources bind
/// in the source parameter order — the order every emitter lays out the
/// kernel's buffer indices in. `rk(x, v) = v ⊙ v + x` reads `v` before `x`;
/// the read-order decomposition synthetic would bind `v` at slot 0 while the
/// emitted kernel reads `x` there, silently swapping the operands on device.
#[test]
fn elementwise_only_body_binds_resources_in_source_param_order() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 8);
    let mut function = device_function(
        1,
        &mut interner,
        "rk",
        &[
            (0, "x", tensor),
            (1, "v", tensor),
            (2, "t", tensor),
            (3, "r", tensor),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[1, 1], 2, tensor),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 0], 3, tensor),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        tensor,
        true,
    );
    function.source = Some(DefId(1));
    let validated = validated(&types, vec![function]);

    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("elementwise body materializes");

    assert_eq!(program.kernels.len(), 1);
    let kernel = &program.kernels[0];
    assert_eq!(kernel.plan, CollectionKernelPlan::Elementwise);
    let slots: Vec<(u32, &str, BufferRole)> = kernel
        .resources
        .iter()
        .map(|resource| {
            (
                resource.binding.binding,
                resource.buffer.name.as_str(),
                resource.buffer.role,
            )
        })
        .collect();
    assert_eq!(
        slots[..2],
        [(0, "x", BufferRole::Input), (1, "v", BufferRole::Input)],
        "input slots must follow the source parameter order"
    );
    assert_eq!(slots.len(), 3);
    assert_eq!(slots[2].0, 2);
    assert_eq!(slots[2].2, BufferRole::Output);
}

fn lane_assign(
    place: MirPlace,
    id: u32,
    kind: radix_mir::MirValueKind,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(id),
                kind,
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

/// A lane form's domain comes from the exact `for from src` source, not the
/// first readable ABI resource. `other` precedes `src` and has a different
/// shape; the constructor must preserve source identity through the carrier.
#[test]
fn lane_grid_plan_is_selected_for_the_lane_form_shape() {
    use radix_mir::{MirBinOp, MirTemp, MirTempId, MirValueKind};
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let other_tensor = rank1_tensor_ty(&mut types, 3);
    let tensor = rank2_tensor_ty(&mut types, [7, 5]);
    let u32t = u32_ty(&mut types);
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let float = f32(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let local = |id: u32| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let temp = |id: u32| MirOperand::Temp(MirTempId(id));
    let binary = |op, lhs, rhs| MirValueKind::Binary { op, lhs, rhs };
    let temps: Vec<MirTemp> = [
        (0, u32t),
        (1, u32t),
        (2, u32t),
        (3, boolean),
        (4, u32t),
        (5, u32t),
        (6, u32t),
        (7, float),
    ]
    .into_iter()
    .map(|(id, ty)| MirTemp {
        id: MirTempId(id),
        ty,
        span: span(),
    })
    .collect();
    let index = |base: u32, at: MirOperand| MirPlace {
        base: radix_mir::MirPlaceBase::Local(MirLocalId(base)),
        projections: vec![radix_mir::MirProjection::Index(at)],
    };
    let entry = vec![
        lane_assign(
            MirPlace::temp(MirTempId(0)),
            0,
            MirValueKind::TensorExtent {
                tensor: local(1),
                axis: 0,
            },
            u32t,
        ),
        lane_assign(
            MirPlace::temp(MirTempId(1)),
            1,
            MirValueKind::TensorExtent {
                tensor: local(1),
                axis: 1,
            },
            u32t,
        ),
        lane_assign(
            MirPlace::temp(MirTempId(2)),
            2,
            binary(MirBinOp::Mul, temp(0), temp(1)),
            u32t,
        ),
        lane_assign(
            MirPlace::temp(MirTempId(3)),
            3,
            binary(MirBinOp::Lt, local(3), temp(2)),
            boolean,
        ),
    ];
    let body = vec![
        lane_assign(
            MirPlace::temp(MirTempId(4)),
            4,
            binary(MirBinOp::Div, local(3), temp(1)),
            u32t,
        ),
        lane_assign(
            MirPlace::temp(MirTempId(5)),
            5,
            binary(MirBinOp::Mod, local(3), temp(1)),
            u32t,
        ),
        lane_assign(
            MirPlace::temp(MirTempId(6)),
            6,
            binary(MirBinOp::Add, temp(4), temp(5)),
            u32t,
        ),
        lane_assign(
            MirPlace::temp(MirTempId(7)),
            7,
            MirValueKind::Operand(MirOperand::Place(index(1, local(3)))),
            float,
        ),
        lane_assign(index(2, local(3)), 8, MirValueKind::Operand(temp(7)), float),
    ];
    let block = |id: u32, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    };
    let names = [
        interner.intern("other"),
        interner.intern("src"),
        interner.intern("dst"),
        interner.intern("lane"),
    ];
    let fn_name = interner.intern("lane_copy");
    let param = |id: u32, ty, mode| MirParam {
        local: MirLocalId(id),
        name: Some(names[id as usize]),
        ty,
        mode,
        span: span(),
    };
    let local_decl = |id: u32, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    };
    let function = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: Some(fn_name),
        params: vec![
            param(0, other_tensor, MirParamMode::Ref),
            param(1, tensor, MirParamMode::Ref),
            param(2, tensor, MirParamMode::MutRef),
            param(3, u32t, MirParamMode::Lane),
        ],
        locals: vec![
            local_decl(0, other_tensor, false),
            local_decl(1, tensor, false),
            local_decl(2, tensor, true),
            local_decl(3, u32t, false),
        ],
        temps,
        blocks: vec![
            block(
                0,
                entry,
                MirTerminatorKind::Branch {
                    condition: temp(3),
                    then_block: MirBlockId(1),
                    else_block: MirBlockId(2),
                },
            ),
            block(1, body, MirTerminatorKind::Goto(MirBlockId(2))),
            block(2, Vec::new(), MirTerminatorKind::Return(None)),
        ],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: span(),
    };
    let validated = validated(&types, vec![function]);

    // The ABI signature synthesis accepts the shape: inputs, output, builtin.
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect("the lane-form shape has an ABI signature");
    assert_eq!(signature.builtin_inputs.len(), 1);
    assert_eq!(signature.builtin_inputs[0].local, MirLocalId(3));

    let mut metadata = fixture_metadata(&validated.program().functions);
    metadata
        .get_mut(&MirFunctionId(1))
        .expect("source kernel metadata")
        .lane_domain_local = Some(MirLocalId(1));

    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect("the lane-form kernel materializes");
    assert_eq!(program.kernels.len(), 1);
    let kernel = &program.kernels[0];
    assert_eq!(
        kernel.plan,
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(1),
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        }
    );
    assert_eq!(kernel.resources[0].buffer.name, "other");
    assert_eq!(kernel.resources[0].access, MirKernelResourceAccess::Read);
    assert_eq!(kernel.resources[1].buffer.name, "src");
    assert_eq!(kernel.resources[1].access, MirKernelResourceAccess::Read);
    assert_eq!(kernel.resources[2].buffer.name, "dst");
    assert_eq!(kernel.resources[2].access, MirKernelResourceAccess::Write);

    // Group metadata selects cooperative ownership of the same named source.
    metadata
        .get_mut(&MirFunctionId(1))
        .unwrap()
        .lane_region_mode = radix_mir::device::MirThreadRegionMode::Group;
    metadata
        .get_mut(&MirFunctionId(1))
        .unwrap()
        .group_outer_axes = Some(2);
    let (group, _) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect("group metadata selects the group plan");
    assert_eq!(
        group.kernels[0].plan,
        CollectionKernelPlan::LaneGrid {
            source_resource: Some(1),
            rank: 2,
            nested_workgroup: None,
            group_outer_axes: Some(2),
            head_axes: vec![],
        }
    );

    // A carried prefix is retained exactly, never rounded up to the source rank.
    metadata
        .get_mut(&MirFunctionId(1))
        .unwrap()
        .group_outer_axes = Some(1);
    let (prefix, _) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect("valid prefix is retained");
    assert!(matches!(
        prefix.kernels[0].plan,
        CollectionKernelPlan::LaneGrid {
            rank: 2,
            group_outer_axes: Some(1),
            ..
        }
    ));
    for axes in [None, Some(0), Some(3)] {
        metadata
            .get_mut(&MirFunctionId(1))
            .unwrap()
            .group_outer_axes = axes;
        assert!(
            build_device_program(
                &validated,
                &interner,
                &MirCompanionMap::default(),
                None,
                DeviceProgramLifetime::SingleRun,
                &metadata,
            )
            .is_err(),
            "invalid axis count {axes:?}"
        );
    }
}

/// gpu-reset A2 rung 3: a void function with no `Lane` parameter, no index
/// parameter and one `mut` tensor is sequential. It gets a signature with no
/// builtin input and a 1x1x1 dispatch, and the constructor selects
/// `SingleLane`; the same shape with a trailing `u32` index parameter (the
/// positional `input*/output/index` form) is not single-lane.
#[test]
fn single_lane_plan_is_selected_for_a_function_with_no_lane_loop() {
    use radix_mir::{MirTemp, MirTempId, MirValueKind};
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 8);
    let u32t = u32_ty(&mut types);
    let float = f32(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let temp = |id: u32| MirOperand::Temp(MirTempId(id));
    let index = |base: u32, at: u32| MirPlace {
        base: radix_mir::MirPlaceBase::Local(MirLocalId(base)),
        projections: vec![radix_mir::MirProjection::Index(MirOperand::Constant(
            radix_mir::MirConstant::Int(i64::from(at)),
        ))],
    };
    let body = vec![
        lane_assign(
            MirPlace::temp(MirTempId(0)),
            0,
            MirValueKind::Operand(MirOperand::Place(index(1, 3))),
            float,
        ),
        lane_assign(index(1, 5), 1, MirValueKind::Operand(temp(0)), float),
    ];
    let make = |interner: &mut Interner, with_index: bool| {
        let names = ["scale", "t", "i"].map(|name| interner.intern(name));
        let param = |id: u32, ty, mode| MirParam {
            local: MirLocalId(id),
            name: Some(names[id as usize]),
            ty,
            mode,
            span: span(),
        };
        let local_decl = |id: u32, ty, mutable| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable,
            span: span(),
        };
        let mut params = vec![
            param(0, float, MirParamMode::Ref),
            param(1, tensor, MirParamMode::MutRef),
        ];
        let mut locals = vec![local_decl(0, float, false), local_decl(1, tensor, true)];
        if with_index {
            params.push(param(2, u32t, MirParamMode::Ref));
            locals.push(local_decl(2, u32t, false));
        }
        MirFunction {
            id: MirFunctionId(1),
            source: Some(DefId(1)),
            name: Some(interner.intern("advance")),
            params,
            locals,
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: float,
                span: span(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: body.clone(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: span(),
                },
                span: span(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: Some(MirKernelShaderStage::Compute),
            span: span(),
        }
    };

    let indexed = make(&mut interner, true);
    let validated_indexed = validated(&types, vec![indexed]);
    assert!(
        !radix_mir::abi::MirKernelSignature::is_single_lane_form(
            &validated_indexed.program().functions[0],
            validated_indexed.validation()
        ),
        "a trailing u32 index parameter is the positional indexed form"
    );

    let function = make(&mut interner, false);
    let validated = validated(&types, vec![function]);
    assert!(radix_mir::abi::MirKernelSignature::is_single_lane_form(
        &validated.program().functions[0],
        validated.validation()
    ));
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect("the single-lane shape has an ABI signature");
    assert_eq!(signature.builtin_inputs.len(), 0);
    assert_eq!(
        (
            signature.dispatch_size.x,
            signature.dispatch_size.y,
            signature.dispatch_size.z
        ),
        (1, 1, 1)
    );
    assert_eq!(signature.output.binding, 1);
    assert_eq!(signature.input.binding, 0);

    let (program, _semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("the single-lane kernel materializes");
    assert_eq!(program.kernels.len(), 1);
    let kernel = &program.kernels[0];
    assert_eq!(kernel.plan, CollectionKernelPlan::SingleLane);
    assert_eq!(
        (
            kernel.launch.workgroup_count.x,
            kernel.launch.workgroup.x,
            kernel.launch.workgroup.y,
            kernel.launch.workgroup.z
        ),
        (1, 1, 1, 1),
        "one thread"
    );
}

/// gpu-reset C4-2e-a: the lane-copy shape (params `src`, `mut dst`, `Lane`)
/// whose single block reads the given `(parameter local, axis)` pairs through
/// `TensorExtent`, in the given order, and returns. Only the signature matters
/// to the callers, so the body is the extent reads alone.
fn lane_copy_with_extent_reads(reads: &[(u32, u32)]) -> (TypeTable, Interner, MirFunction) {
    use radix_mir::{MirTemp, MirTempId, MirValueKind};
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank2_tensor_ty(&mut types, [7, 5]);
    let u32t = u32_ty(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let temps: Vec<MirTemp> = (0..reads.len() as u32)
        .map(|id| MirTemp {
            id: MirTempId(id),
            ty: u32t,
            span: span(),
        })
        .collect();
    let statements: Vec<MirStatement> = reads
        .iter()
        .enumerate()
        .map(|(index, &(tensor_local, axis))| {
            lane_assign(
                MirPlace::temp(MirTempId(index as u32)),
                index as u32,
                MirValueKind::TensorExtent {
                    tensor: MirOperand::Place(MirPlace::local(MirLocalId(tensor_local))),
                    axis,
                },
                u32t,
            )
        })
        .collect();
    let names = [
        interner.intern("src"),
        interner.intern("dst"),
        interner.intern("lane"),
    ];
    let fn_name = interner.intern("lane_copy_extents");
    let param = |id: u32, ty, mode| MirParam {
        local: MirLocalId(id),
        name: Some(names[id as usize]),
        ty,
        mode,
        span: span(),
    };
    let local_decl = |id: u32, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    };
    let function = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: Some(fn_name),
        params: vec![
            param(0, tensor, MirParamMode::Ref),
            param(1, tensor, MirParamMode::MutRef),
            param(2, u32t, MirParamMode::Lane),
        ],
        locals: vec![
            local_decl(0, tensor, false),
            local_decl(1, tensor, true),
            local_decl(2, u32t, false),
        ],
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: span(),
    };
    (types, interner, function)
}

#[test]
fn lockstep_head_preserves_whole_signature_refusal() {
    let (mut types, interner, mut function) = lane_copy_with_extent_reads(&[]);
    let element = f32(&mut types).semantic_id();
    let dimensions = (0..5)
        .map(|_| types.intern_index(IndexExpr::Literal(2)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dimensions));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    for index in 0..2 {
        function.params[index].ty = tensor;
        function.locals[index].ty = tensor;
    }
    let validated = validated(&types, vec![function]);
    let expected =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect_err("rank-five view is not admitted")
        .message;
    let mut metadata = fixture_metadata(&validated.program().functions);
    metadata
        .get_mut(&MirFunctionId(1))
        .unwrap()
        .lane_region_mode = radix_mir::device::MirThreadRegionMode::LaneProduct;
    let error = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &metadata,
    )
    .expect_err("lockstep cannot decompose a refused signature");
    assert!(matches!(
        error,
        crate::device_program::DeviceProgramBuildError::KernelAbi { detail, .. } if detail == expected
    ));
}

/// The signature's resources in dispatcher-slot (binding) order, as
/// `(binding, kind)`.
fn lane_signature_slots(reads: &[(u32, u32)]) -> Vec<(u32, MirKernelResourceKind)> {
    let (types, interner, function) = lane_copy_with_extent_reads(reads);
    let validated = validated(&types, vec![function]);
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect("the lane-form shape has an ABI signature");
    let mut slots: Vec<(u32, MirKernelResourceKind)> = signature
        .resources()
        .map(|resource| (resource.binding, resource.kind))
        .collect();
    slots.sort_by_key(|(binding, _)| *binding);
    slots
}

/// Parameter order spec for [`lane_signature_bindings`]: `i` input tensor,
/// `m` `mut` output tensor, `s` f32 scalar. A Lane parameter always follows.
fn lane_signature_bindings(
    order: &str,
) -> Vec<(Option<String>, u32, radix_mir::abi::MirKernelResourceRole)> {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank2_tensor_ty(&mut types, [7, 5]);
    let scalar = f32(&mut types);
    let u32t = u32_ty(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let mut params = Vec::new();
    let mut locals = Vec::new();
    for (index, kind) in order.chars().enumerate() {
        let (ty, mode, mutable) = match kind {
            'i' => (tensor, MirParamMode::Ref, false),
            'm' => (tensor, MirParamMode::MutRef, true),
            's' => (scalar, MirParamMode::Owned, false),
            other => panic!("unknown param kind {other}"),
        };
        let id = index as u32;
        params.push(MirParam {
            local: MirLocalId(id),
            name: Some(interner.intern(&format!("p{index}"))),
            ty,
            mode,
            span: span(),
        });
        locals.push(MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable,
            span: span(),
        });
    }
    let lane_id = order.len() as u32;
    params.push(MirParam {
        local: MirLocalId(lane_id),
        name: Some(interner.intern("lane")),
        ty: u32t,
        mode: MirParamMode::Lane,
        span: span(),
    });
    locals.push(MirLocal {
        id: MirLocalId(lane_id),
        name: None,
        ty: u32t,
        mutable: false,
        span: span(),
    });
    let fn_name = interner.intern("lane_order");
    let function = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: Some(fn_name),
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: span(),
    };
    let validated = validated(&types, vec![function]);
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect("the lane-form shape has an ABI signature");
    // Binding order; each entry names its source parameter.
    signature
        .resources_by_binding()
        .map(|resource| {
            (
                resource.source_name.clone(),
                resource.binding,
                resource.role,
            )
        })
        .collect()
}

/// Assert the bindings equal the declared parameter order (`p0`, `p1`, ...)
/// with the given roles, so the binding index IS the parameter index.
fn assert_declared_order(order: &str) {
    use radix_mir::abi::MirKernelResourceRole::{Input, Output};
    let got = lane_signature_bindings(order);
    let want: Vec<_> = order
        .chars()
        .enumerate()
        .map(|(index, kind)| {
            (
                Some(format!("p{index}")),
                index as u32,
                if kind == 'm' { Output } else { Input },
            )
        })
        .collect();
    assert_eq!(got, want, "order `{order}`");
}

#[test]
fn lane_output_may_follow_a_scalar() {
    assert_declared_order("ism");
}

#[test]
fn lane_scalar_may_follow_the_output() {
    assert_declared_order("ims");
}

#[test]
fn lane_two_scalars_interleave_with_tensors() {
    assert_declared_order("sisim");
    assert_declared_order("simss");
    assert_declared_order("sism");
    assert_declared_order("sims");
}

#[test]
fn lane_two_inputs_with_a_scalar_between() {
    assert_declared_order("isim");
}

/// A kernel whose only input is a scalar (`seed(mut w, i32 salt)`) is a
/// count-one input beside the `mut` tensor, not a tensor device view.
#[test]
fn lane_output_with_only_a_scalar_input() {
    assert_declared_order("ms");
    assert_declared_order("sm");
}

#[test]
fn lane_output_may_come_first() {
    assert_declared_order("mi");
    assert_declared_order("mis");
}

#[test]
fn tensor_extent_reads_become_trailing_count_one_extent_resources() {
    // Reads arrive out of order and src axis 0 twice: the resources are
    // ordered by tensor parameter then axis, and deduplicated.
    let (types, interner, function) =
        lane_copy_with_extent_reads(&[(1, 1), (0, 1), (0, 0), (0, 0)]);
    let validated = validated(&types, vec![function]);
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect("signature");
    let mut resources: Vec<_> = signature.resources().collect();
    resources.sort_by_key(|resource| resource.binding);
    let kinds: Vec<_> = resources
        .iter()
        .map(|resource| (resource.binding, resource.kind))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (0, MirKernelResourceKind::StorageBuffer),
            (1, MirKernelResourceKind::StorageBuffer),
            (
                2,
                MirKernelResourceKind::TensorAxisExtent {
                    tensor_binding: 0,
                    axis: 0
                }
            ),
            (
                3,
                MirKernelResourceKind::TensorAxisExtent {
                    tensor_binding: 0,
                    axis: 1
                }
            ),
            (
                4,
                MirKernelResourceKind::TensorAxisExtent {
                    tensor_binding: 1,
                    axis: 1
                }
            ),
        ]
    );
    for extent in &resources[2..] {
        assert_eq!(extent.element_count, 1);
        assert_eq!(extent.role, radix_mir::abi::MirKernelResourceRole::Input);
        assert_eq!(extent.access, MirKernelResourceAccess::Read);
        assert_eq!(extent.element_ty, resources[2].element_ty);
    }
    assert_eq!(signature.builtin_inputs.len(), 1);
}

#[test]
fn repeated_tensor_extent_read_is_one_resource() {
    let slots = lane_signature_slots(&[(0, 0), (0, 0)]);
    assert_eq!(
        slots,
        vec![
            (0, MirKernelResourceKind::StorageBuffer),
            (1, MirKernelResourceKind::StorageBuffer),
            (
                2,
                MirKernelResourceKind::TensorAxisExtent {
                    tensor_binding: 0,
                    axis: 0
                }
            ),
        ]
    );
}

#[test]
fn kernel_without_tensor_extent_reads_has_no_extent_resources() {
    let slots = lane_signature_slots(&[]);
    assert_eq!(
        slots,
        vec![
            (0, MirKernelResourceKind::StorageBuffer),
            (1, MirKernelResourceKind::StorageBuffer),
        ]
    );
}

/// A lane-form kernel may declare several `mut` outputs: the first is the
/// output, the rest are `extra_outputs`, and every resource binds at its
/// declared parameter position `(mut a, dom, mut b, lane)` -> 0 / 1 / 2.
#[test]
fn lane_form_with_two_mut_outputs_binds_every_resource_at_its_declared_position() {
    use radix_mir::MirValueKind;
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 8);
    let u32t = u32_ty(&mut types);
    let float = f32(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(3)));
    let index = |base: u32| MirPlace {
        base: radix_mir::MirPlaceBase::Local(MirLocalId(base)),
        projections: vec![radix_mir::MirProjection::Index(lane.clone())],
    };
    let read = MirValueKind::Operand(MirOperand::Place(index(1)));
    let body = vec![
        lane_assign(index(0), 0, read.clone(), float),
        lane_assign(index(2), 1, read, float),
    ];
    let names = ["a", "dom", "b", "lane"].map(|name| interner.intern(name));
    let param = |id: u32, ty, mode| MirParam {
        local: MirLocalId(id),
        name: Some(names[id as usize]),
        ty,
        mode,
        span: span(),
    };
    let local_decl = |id: u32, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: span(),
    };
    let function = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: Some(interner.intern("two_out")),
        params: vec![
            param(0, tensor, MirParamMode::MutRef),
            param(1, tensor, MirParamMode::Ref),
            param(2, tensor, MirParamMode::MutRef),
            param(3, u32t, MirParamMode::Lane),
        ],
        locals: vec![
            local_decl(0, tensor, true),
            local_decl(1, tensor, false),
            local_decl(2, tensor, true),
            local_decl(3, u32t, false),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: body,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: span(),
    };
    let validated = validated(&types, vec![function]);
    let signature =
        radix_mir::abi::MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &validated.program().functions[0],
            validated.validation(),
            &interner,
        )
        .expect("a lane-form kernel with two `mut` outputs has an ABI signature");
    assert_eq!(signature.output.binding, 0);
    assert_eq!(signature.input.binding, 1);
    assert_eq!(signature.extra_outputs.len(), 1);
    assert_eq!(signature.extra_outputs[0].binding, 2);
    assert_eq!(
        signature.extra_outputs[0].access,
        MirKernelResourceAccess::Write
    );
    assert_eq!(signature.extra_outputs[0].source_local, Some(MirLocalId(2)));
    assert_eq!(signature.builtin_inputs.len(), 1);
    assert_eq!(signature.dispatch_size.x, 8);
}

/// If the exact source cannot be reconstructed, the build error points to the
/// lane kernel and the call site that requested it rather than an earlier
/// kernel in the launch chain.
#[test]
fn missing_lane_domain_error_names_the_kernel_and_call_site() {
    use radix_mir::MirValueKind;
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 8);
    let float = f32(&mut types);
    let u32t = u32_ty(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let lane = MirOperand::Place(MirPlace::local(MirLocalId(2)));
    let output = MirPlace {
        base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![radix_mir::MirProjection::Index(lane)],
    };
    let kernel = MirFunction {
        id: MirFunctionId(1),
        source: Some(DefId(1)),
        name: Some(interner.intern("missing_domain_kernel")),
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: Some(interner.intern("unused_domain")),
                ty: tensor,
                mode: MirParamMode::Ref,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: Some(interner.intern("out")),
                ty: tensor,
                mode: MirParamMode::MutRef,
                span: span(),
            },
            MirParam {
                local: MirLocalId(2),
                name: Some(interner.intern("lane")),
                ty: u32t,
                mode: MirParamMode::Lane,
                span: span(),
            },
        ],
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor,
                mutable: false,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor,
                mutable: true,
                span: span(),
            },
            MirLocal {
                id: MirLocalId(2),
                name: None,
                ty: u32t,
                mutable: false,
                span: span(),
            },
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![lane_assign(
                output,
                0,
                MirValueKind::Operand(MirOperand::Constant(radix_mir::MirConstant::Float(1.0))),
                float,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: span(),
    };
    let caller = device_function(
        2,
        &mut interner,
        "same_module_caller",
        &[(10, "domain", tensor), (11, "out", tensor)],
        &[10, 11],
        vec![host_call(1, &[10, 11])],
        None,
        Vec::new(),
        vacuum,
        false,
    );
    let validated = validated(&types, vec![kernel, caller]);
    let error = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect_err("an unused domain input cannot be guessed as the lane source");
    let rendered = error.to_string();
    assert!(
        matches!(
            &error,
            crate::device_program::DeviceProgramBuildError::KernelAbi { function, .. }
                if *function == MirFunctionId(1)
        ),
        "the error belongs to the selected lane kernel: {error:?}"
    );
    assert!(rendered.contains("missing_domain_kernel"), "{rendered}");
    assert!(rendered.contains("same_module_caller"), "{rendered}");
    assert!(rendered.contains("bytes 0..0"), "{rendered}");
    assert!(
        rendered.contains("lane kernel has no carried lane-domain source identity"),
        "{rendered}"
    );
}

/// A single-lane kernel `name(tensor x, mut tensor y)`: both slots carry the
/// declared names `x` and `y`, which are display text, so two kernels' slots
/// would collide only if names joined buffers.
fn single_lane_xy_kernel(
    id: u32,
    interner: &mut Interner,
    name: &str,
    tensor: MirType,
    float: MirType,
    vacuum: MirType,
) -> MirFunction {
    single_lane_named_kernel(id, interner, name, ["x", "y"], tensor, float, vacuum)
}

/// A single-lane kernel `name(tensor <names[0]>, mut tensor <names[1]>)`.
fn single_lane_named_kernel(
    id: u32,
    interner: &mut Interner,
    name: &str,
    names: [&str; 2],
    tensor: MirType,
    float: MirType,
    vacuum: MirType,
) -> MirFunction {
    let read = radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace {
        base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![radix_mir::MirProjection::Index(MirOperand::Constant(
            radix_mir::MirConstant::Int(3),
        ))],
    }));
    let store = MirPlace {
        base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![radix_mir::MirProjection::Index(MirOperand::Constant(
            radix_mir::MirConstant::Int(5),
        ))],
    };
    let names = names.map(|name| interner.intern(name));
    let param = |local: u32, mode| MirParam {
        local: MirLocalId(local),
        name: Some(names[local as usize]),
        ty: tensor,
        mode,
        span: span(),
    };
    let local_decl = |local: u32, mutable| MirLocal {
        id: MirLocalId(local),
        name: None,
        ty: tensor,
        mutable,
        span: span(),
    };
    MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(id)),
        name: Some(interner.intern(name)),
        params: vec![param(0, MirParamMode::Ref), param(1, MirParamMode::MutRef)],
        locals: vec![local_decl(0, false), local_decl(1, true)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![lane_assign(store, 0, read, float)],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span: span(),
    }
}

/// Two `SingleRun` kernels that declare the same slot names and shapes own
/// their slots: names are decoration only and never join buffers, so four
/// distinct buffers result.
#[test]
fn single_run_kernels_with_the_same_slot_names_never_share_a_buffer() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 8);
    let float = f32(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let k1 = single_lane_xy_kernel(1, &mut interner, "k1", tensor, float, vacuum);
    let k2 = single_lane_xy_kernel(2, &mut interner, "k2", tensor, float, vacuum);
    let validated = validated(&types, vec![k1, k2]);
    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("both kernels materialize");
    assert_eq!(program.kernels.len(), 2);
    let ids: BTreeSet<BufferId> = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter().map(|resource| resource.buffer.id))
        .collect();
    assert_eq!(ids.len(), 4, "x and y of each kernel are their own buffers");
    program
        .validate_with_semantics(&semantics)
        .expect("the program passes the shared semantic gate");
}

/// A kernel's `y` writer and an unrelated kernel's `y` reader never share a
/// buffer when the host passes DIFFERENT values: buffer identity is the host
/// value, never the parameter name. Four buffers, no dependency edge.
#[test]
fn writer_in_one_kernel_and_unrelated_reader_of_the_same_name_in_another_never_share_a_buffer() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank1_tensor_ty(&mut types, 8);
    let float = f32(&mut types);
    let vacuum = vacuum_ty(&mut types);
    let index = u32_ty(&mut types);
    // k1(x, mut y) writes `y`; k2(y, mut z) reads a slot ALSO named `y`.
    let k1 = single_lane_named_kernel(1, &mut interner, "k1", ["x", "y"], tensor, float, vacuum);
    let k2 = single_lane_named_kernel(2, &mut interner, "k2", ["y", "z"], tensor, float, vacuum);
    let main = device_function(
        3,
        &mut interner,
        "main",
        &[
            (20, "h1", tensor),
            (21, "h2", tensor),
            (22, "h3", tensor),
            (23, "h4", tensor),
            (24, "unused", index),
        ],
        &[],
        vec![host_call(1, &[20, 21]), host_call(2, &[22, 23])],
        None,
        Vec::new(),
        vacuum,
        false,
    );
    let validated = validated(&types, vec![k1, k2, main]);
    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("both kernels materialize");
    assert_eq!(program.kernels.len(), 2);
    let ids: BTreeSet<BufferId> = program
        .kernels
        .iter()
        .flat_map(|kernel| kernel.resources.iter().map(|resource| resource.buffer.id))
        .collect();
    assert_eq!(ids.len(), 4, "k1.y and k2.y are different host values");
    assert!(
        semantics.dependencies.is_empty(),
        "no producer→consumer edge: {:?}",
        semantics.dependencies
    );
    program
        .validate_with_semantics(&semantics)
        .expect("the program passes the shared semantic gate");
}

/// Clear every diagnostic name a built program carries (buffer identities of
/// kernel resources and results, semantic value names).
fn blank_names(program: &mut DeviceProgram, semantics: &mut DeviceSemantics) {
    for kernel in &mut program.kernels {
        for resource in &mut kernel.resources {
            resource.buffer.name.clear();
        }
    }
    for result in &mut program.results {
        result.buffer.name.clear();
    }
    for value in &mut semantics.values {
        value.name.clear();
    }
}

/// The acceptance test of the value-identity rule: renaming every kernel
/// parameter changes nothing about the built program except the names in it.
#[test]
fn renaming_every_kernel_parameter_changes_only_names() {
    let (original_program, original_semantics) = build_reversed_chain(&ORIGINAL_CHAIN_NAMES);
    let (renamed_program, renamed_semantics) = build_reversed_chain(&RENAMED_CHAIN_NAMES);

    let names = |program: &DeviceProgram| -> Vec<String> {
        program
            .kernels
            .iter()
            .flat_map(|kernel| kernel.resources.iter().map(|r| r.buffer.name.clone()))
            .collect()
    };
    assert_ne!(
        names(&original_program),
        names(&renamed_program),
        "the rename really changed the names carried by the program"
    );
    assert_ne!(
        original_semantics
            .values
            .iter()
            .map(|value| value.name.clone())
            .collect::<Vec<_>>(),
        renamed_semantics
            .values
            .iter()
            .map(|value| value.name.clone())
            .collect::<Vec<_>>(),
        "the rename really changed the semantic value names"
    );

    let (mut program_a, mut semantics_a) = (original_program, original_semantics);
    let (mut program_b, mut semantics_b) = (renamed_program, renamed_semantics);
    blank_names(&mut program_a, &mut semantics_a);
    blank_names(&mut program_b, &mut semantics_b);
    assert_eq!(
        program_a, program_b,
        "the device program differs by more than names"
    );
    assert_eq!(
        semantics_a, semantics_b,
        "the device semantics differ by more than names"
    );
    // The chain is real in both: the medius buffer has one edge.
    assert_eq!(semantics_a.dependencies.len(), 1);
}

fn cycle_launch(id: u32) -> LaunchId {
    LaunchId(id)
}

/// A long acyclic chain completes without recursion or quadratic path scans.
#[test]
fn a_long_acyclic_launch_chain_walks_without_recursing() {
    const LENGTH: u32 = 100_000;
    let mut dependents: BTreeMap<LaunchId, BTreeSet<LaunchId>> = BTreeMap::new();
    for id in 0..LENGTH - 1 {
        dependents.insert(
            cycle_launch(id),
            [cycle_launch(id + 1)].into_iter().collect(),
        );
    }
    let mut visited = BTreeSet::new();
    let mut path = Vec::new();
    assert_eq!(
        cycle_from(cycle_launch(0), &dependents, &mut visited, &mut path),
        None
    );
    assert!(path.is_empty(), "the walk unwinds its path: {path:?}");
}

/// A back edge in a long chain returns precisely the closed cycle slice.
#[test]
fn a_back_edge_over_a_long_chain_closes_the_exact_cycle() {
    const LENGTH: u32 = 50_000;
    const CYCLE_START: u32 = LENGTH - 10;
    let mut dependents: BTreeMap<LaunchId, BTreeSet<LaunchId>> = BTreeMap::new();
    for id in 0..LENGTH - 1 {
        dependents.insert(
            cycle_launch(id),
            [cycle_launch(id + 1)].into_iter().collect(),
        );
    }
    dependents
        .entry(cycle_launch(LENGTH - 1))
        .or_default()
        .insert(cycle_launch(CYCLE_START));
    let mut visited = BTreeSet::new();
    let mut path = Vec::new();
    let cycle =
        cycle_from(cycle_launch(0), &dependents, &mut visited, &mut path).unwrap_or_default();
    let expected: Vec<LaunchId> = (CYCLE_START..LENGTH).map(cycle_launch).collect();
    assert_eq!(cycle, expected);
}

/// A source local keeps one program buffer across the units of its function.
/// The parameter `w` has no name, so its slot name is the binding-based
/// fallback: `input_1` in the first unit and `input_0` in the second. The
/// second unit asks for `input_0`, which no earlier buffer of that function
/// carries, and must still resolve to the buffer its local is bound to rather
/// than mint a fresh one that no earlier unit produces.
#[test]
fn a_local_binding_keeps_one_buffer_across_its_function_units() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let square = rank2_tensor_ty(&mut types, [2, 2]);
    let function_with_unnamed_w = |id: u32, interner: &mut Interner| {
        let mut function = device_function(
            id,
            interner,
            "twice",
            &[
                (0, "x", square),
                (1, "w", square),
                (2, "c", square),
                (3, "e", square),
            ],
            &[0, 1],
            vec![
                collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 2, square),
                collection_statement(MirCollectionOp::TensorMatMul, &[1, 2], 3, square),
            ],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
            Vec::new(),
            square,
            true,
        );
        function.params[1].name = None;
        function.locals[1].name = None;
        function
    };
    let first = function_with_unnamed_w(1, &mut interner);
    let second = function_with_unnamed_w(2, &mut interner);
    let validated = validated(&types, vec![first, second]);
    let facts = DeviceTrainingFacts::default();

    let (program, semantics) = build_device_program(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        Some(&facts),
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
    )
    .expect("two decomposed functions build");

    for function in [MirFunctionId(1), MirFunctionId(2)] {
        let w_buffers: BTreeSet<BufferId> = program
            .kernels
            .iter()
            .filter(|kernel| kernel.function == function)
            .flat_map(|kernel| {
                kernel
                    .resources
                    .iter()
                    .filter(|resource| {
                        resource.access == MirKernelResourceAccess::Read
                            && resource.buffer.name.starts_with("input_")
                    })
                    .map(|resource| resource.buffer.id)
            })
            .collect();
        assert_eq!(
            w_buffers.len(),
            1,
            "function {function:?}: the unnamed `w` is one buffer in both units: {w_buffers:?}"
        );
    }
    program
        .validate_with_semantics(&semantics)
        .expect("the program passes the shared semantic gate");
}

#[test]
fn constructor_splits_cross_entropy_gradient_tuple() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let tensor = rank2_tensor_ty(&mut types, [2, 4]);
    let scalar = f32(&mut types);
    let tuple = MirType::semantic(types.tuple(vec![tensor.semantic_id(), tensor.semantic_id()]));
    let (construct, temp) = tuple_construct(&[8, 9], tuple);
    let mut function = device_function(
        1,
        &mut interner,
        "loss_backward",
        &[
            (0, "logits", tensor),
            (1, "targets", tensor),
            (2, "upstream", scalar),
            (3, "batch", scalar),
            (4, "probabilities", tensor),
            (5, "diff", tensor),
            (6, "divided", tensor),
            (7, "seed", tensor),
            (8, "gradient", tensor),
            (9, "other", tensor),
            (10, "zero", scalar),
            (11, "loss", scalar),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorCruxEntropia, &[0, 1], 11, scalar),
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(3)),
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(3),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                            radix_mir::MirConstant::Float(2.0),
                        )),
                        ty: scalar,
                        span: span(),
                    },
                },
                span: span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(10)),
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(10),
                        kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(
                            radix_mir::MirConstant::Float(0.0),
                        )),
                        ty: scalar,
                        span: span(),
                    },
                },
                span: span(),
            },
            collection_statement(MirCollectionOp::TensorSoftmax, &[0], 4, tensor),
            collection_statement(MirCollectionOp::TensorSub, &[4, 1], 5, tensor),
            collection_statement(MirCollectionOp::TensorDiv, &[5, 3], 6, tensor),
            collection_statement(MirCollectionOp::TensorFill, &[0, 2], 7, tensor),
            collection_statement(MirCollectionOp::TensorMul, &[7, 6], 8, tensor),
            collection_statement(MirCollectionOp::TensorFill, &[1, 10], 9, tensor),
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
    function.source = Some(DefId(0x8000_0001));
    let validated = validated(&types, vec![function]);
    let mut options = crate::device_program::DeviceProgramBuildOptions::default();
    options.split_recipes = true;
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .expect("cross-entropy gradient stages build");
    assert_eq!(program.kernels.len(), 2);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::Elementwise
    ));
    assert_eq!(emissions.len(), 2);
    let row = &emissions[0].signature;
    let tail = &emissions[1].signature;
    assert_eq!(row.output.source_local, Some(MirLocalId(4)));
    assert_eq!(tail.input.source_local, Some(MirLocalId(4)));
    let bound_buffer = |stage: usize, binding: u32| {
        program.kernels[stage]
            .resources
            .iter()
            .find(|resource| resource.binding.binding == binding)
            .expect("signature binding is materialized")
            .buffer
            .id
    };
    assert_eq!(
        bound_buffer(0, row.output.binding),
        bound_buffer(1, tail.input.binding)
    );
    let upstream = tail
        .extra_inputs
        .iter()
        .find(|input| input.source_local == Some(MirLocalId(2)))
        .expect("scalar upstream is retained");
    assert_eq!(upstream.element_count, 1);
    assert_eq!(tail.output.source_local, Some(MirLocalId(8)));
    assert_eq!(tail.extra_outputs.len(), 1);
    assert_eq!(tail.extra_outputs[0].source_local, Some(MirLocalId(9)));
    assert_ne!(
        bound_buffer(1, tail.output.binding),
        bound_buffer(1, tail.extra_outputs[0].binding)
    );
    let tail_statements = &emissions[1].function.blocks[0].statements;
    let operations: Vec<_> = tail_statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call.intrinsic.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        operations,
        vec![
            MirIntrinsic::Collection(MirCollectionOp::TensorSub),
            MirIntrinsic::Collection(MirCollectionOp::TensorDiv),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
            MirIntrinsic::Collection(MirCollectionOp::TensorMul),
            MirIntrinsic::Collection(MirCollectionOp::TensorFill),
        ]
    );
    for (local, literal) in [(3, 2.0), (10, 0.0)] {
        assert!(tail_statements.iter().any(|statement| matches!(
            &statement.kind,
            MirStatementKind::Assign { place, value: radix_mir::MirValue { kind: radix_mir::MirValueKind::Operand(MirOperand::Constant(radix_mir::MirConstant::Float(value))), .. } }
                if *place == MirPlace::local(MirLocalId(local)) && *value == literal
        )), "scalar literal for local {local} survives");
    }
    program
        .validate_with_semantics(&semantics)
        .expect("staged program validates");
}

#[test]
fn constructor_computed_resident_transpose_materializes_source() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x = rank2_tensor_ty(&mut types, [8, 16]);
    let b = rank2_tensor_ty(&mut types, [4, 16]);
    let bt = rank2_tensor_ty(&mut types, [16, 4]);
    let y = rank2_tensor_ty(&mut types, [8, 4]);
    let function = device_function(
        1,
        &mut interner,
        "computed_view",
        &[
            (0, "x", x),
            (1, "b", b),
            (2, "c", b),
            (3, "product", b),
            (4, "view", bt),
            (5, "result", y),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[1, 2], 3, b),
            collection_statement(MirCollectionOp::TensorTranspose, &[3], 4, bt),
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 4], 5, y),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
        Vec::new(),
        y,
        true,
    );
    let validated = validated(&types, vec![function]);
    let portable = crate::device_program::DeviceProgramBuildOptions::default();
    let (unfused, _, _) = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &portable,
        None,
    )
    .unwrap();
    assert_eq!(unfused.kernels.len(), 3);
    assert!(matches!(
        unfused.kernels[1].plan,
        CollectionKernelPlan::Transpose(_)
    ));
    assert!(
        matches!(&unfused.kernels[2].plan, CollectionKernelPlan::TiledMatMul(plan) if !plan.right_transposed)
    );
    let options = crate::device_program::DeviceProgramBuildOptions {
        resident_transposes: crate::device_program::ResidentTransposePolicy::Fold,
        ..Default::default()
    };
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &options,
            None,
        )
        .unwrap();
    assert_eq!(program.kernels.len(), 2);
    assert!(
        matches!(&program.kernels[1].plan, CollectionKernelPlan::TiledMatMul(plan) if plan.right_transposed)
    );
    assert_eq!(
        emissions[1].signature.extra_inputs[0].source_local,
        Some(MirLocalId(3))
    );
    let buffer = |stage: usize| {
        let signature = &emissions[stage].signature;
        let binding = std::iter::once(&signature.input)
            .chain(&signature.extra_inputs)
            .chain(std::iter::once(&signature.output))
            .chain(&signature.extra_outputs)
            .find(|resource| {
                resource.kind == MirKernelResourceKind::StorageBuffer
                    && resource.source_local == Some(MirLocalId(3))
            })
            .unwrap();
        program.kernels[stage]
            .resources
            .iter()
            .find(|resource| {
                resource.binding.group == binding.group
                    && resource.binding.binding == binding.binding
            })
            .unwrap()
            .buffer
            .id
    };
    assert_eq!(buffer(0), buffer(1));
    program.validate_with_semantics(&semantics).unwrap();
}

/// A runtime call staging the rank-2 permute swap: `wt <- permute([1, 0], w)`.
fn permute_swap_statement(
    map: &[usize],
    source: u32,
    destination: u32,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorPermute(
                    radix_mir::MirTensorPermute::from_usizes(map).expect("fixture map"),
                ),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(source)))],
                return_ty: ty,
            },
        },
        span: span(),
    }
}

/// `wt = permute([1, 0], w); y = matmul(x, wt)` — the resident rank-2 permute swap over
/// an unwritten kernel parameter validates and builds as ONE matmul kernel whose right
/// operand binds the physical source parameter out-major: no separate permute launch,
/// and the fold needs no opt-in because the swap has no recipe of its own.
#[test]
fn constructor_folds_resident_permute_swap_into_one_matmul_kernel() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x = rank2_tensor_ty(&mut types, [8, 16]);
    let w = rank2_tensor_ty(&mut types, [4, 16]);
    let wt = rank2_tensor_ty(&mut types, [16, 4]);
    let y = rank2_tensor_ty(&mut types, [8, 4]);
    let function = device_function(
        1,
        &mut interner,
        "permuted_view",
        &[(0, "x", x), (1, "w", w), (2, "view", wt), (3, "result", y)],
        &[0, 1],
        vec![
            permute_swap_statement(&[1, 0], 1, 2, wt),
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 2], 3, y),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        Vec::new(),
        y,
        true,
    );
    let validated = validated(&types, vec![function]);
    let portable = crate::device_program::DeviceProgramBuildOptions::default();
    let (program, semantics, emissions) =
        crate::device_program::build_device_program_with_emissions(
            &validated,
            &interner,
            &MirCompanionMap::default(),
            None,
            DeviceProgramLifetime::SingleRun,
            &fixture_metadata(&validated.program().functions),
            &portable,
            None,
        )
        .unwrap();
    assert_eq!(
        program.kernels.len(),
        1,
        "the permuted view is no launch of its own"
    );
    assert!(
        matches!(&program.kernels[0].plan, CollectionKernelPlan::TiledMatMul(plan) if plan.right_transposed),
        "the product reads its permuted right operand out-major: {:?}",
        program.kernels[0].plan
    );
    assert_eq!(
        emissions[0].signature.extra_inputs[0].source_local,
        Some(MirLocalId(1)),
        "the right operand resource binds the source parameter w"
    );
    let emission_statements = &emissions[0].function.blocks[0].statements;
    assert!(
        emission_statements
            .iter()
            .any(|statement| matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                if matches!(&call.intrinsic, MirIntrinsic::TensorPermute(map) if map.as_slice() == [1, 0]))),
        "the folded swap statement stays in the emission body for the product recipe"
    );
    program.validate_with_semantics(&semantics).unwrap();
}

/// `wt ← permute([1, 0], w); wt ⇇ temp; y ← x ⋅ wt` — the let-forward body shape the real
/// lowering emits: the call stages its swap into a temp, a bare forward binds that temp
/// into the local `wt`, and the product reads the local. The forwarded swap still rides
/// its product as ONE matmul kernel whose right operand binds the physical source
/// parameter out-major, under both resident-transpose opt-in settings, because the swap
/// has no recipe of its own.
#[test]
fn constructor_folds_forwarded_permute_swap_into_one_matmul_kernel() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let x = rank2_tensor_ty(&mut types, [8, 16]);
    let w = rank2_tensor_ty(&mut types, [4, 16]);
    let wt = rank2_tensor_ty(&mut types, [16, 4]);
    let y = rank2_tensor_ty(&mut types, [8, 4]);
    let mut swap = permute_swap_statement(&[1, 0], 1, 2, wt);
    let MirStatementKind::RuntimeCall { destination, .. } = &mut swap.kind else {
        panic!("expected the view call");
    };
    *destination = Some(MirPlace::temp(radix_mir::MirTempId(0)));
    let forward = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(2)),
            value: radix_mir::MirValue {
                id: radix_mir::MirValueId(2),
                kind: radix_mir::MirValueKind::Operand(MirOperand::Temp(radix_mir::MirTempId(0))),
                ty: wt,
                span: span(),
            },
        },
        span: span(),
    };
    let function = device_function(
        1,
        &mut interner,
        "permuted_view_forward",
        &[(0, "x", x), (1, "w", w), (2, "view", wt), (3, "result", y)],
        &[0, 1],
        vec![
            swap,
            forward,
            collection_statement(MirCollectionOp::TensorMatMul, &[0, 2], 3, y),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        vec![radix_mir::MirTemp {
            id: radix_mir::MirTempId(0),
            ty: wt,
            span: span(),
        }],
        y,
        true,
    );
    let validated = validated(&types, vec![function]);
    for options in [
        crate::device_program::DeviceProgramBuildOptions::default(),
        crate::device_program::DeviceProgramBuildOptions {
            resident_transposes: crate::device_program::ResidentTransposePolicy::Fold,
            ..Default::default()
        },
    ] {
        let (program, semantics, emissions) =
            crate::device_program::build_device_program_with_emissions(
                &validated,
                &interner,
                &MirCompanionMap::default(),
                None,
                DeviceProgramLifetime::SingleRun,
                &fixture_metadata(&validated.program().functions),
                &options,
                None,
            )
            .unwrap();
        assert_eq!(
            program.kernels.len(),
            1,
            "the forwarded permuted view is no launch of its own"
        );
        assert!(
            matches!(&program.kernels[0].plan, CollectionKernelPlan::TiledMatMul(plan) if plan.right_transposed),
            "the product reads its forwarded permuted right operand out-major: {:?}",
            program.kernels[0].plan
        );
        assert_eq!(
            emissions[0].signature.extra_inputs[0].source_local,
            Some(MirLocalId(1)),
            "the right operand resource binds the source parameter w"
        );
        let emission_statements = &emissions[0].function.blocks[0].statements;
        assert!(
            emission_statements
                .iter()
                .any(|statement| matches!(&statement.kind, MirStatementKind::RuntimeCall { call, .. }
                    if matches!(&call.intrinsic, MirIntrinsic::TensorPermute(map) if map.as_slice() == [1, 0]))),
            "the folded swap statement stays in the emission body for the product recipe"
        );
        assert!(
            emission_statements.iter().any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { place, value }
                    if *place == MirPlace::local(MirLocalId(2))
                        && matches!(
                            &value.kind,
                            radix_mir::MirValueKind::Operand(MirOperand::Temp(temp))
                                if *temp == radix_mir::MirTempId(0)
                        )
            )),
            "the forward binding the swap temp into its local stays in the emission body"
        );
        program.validate_with_semantics(&semantics).unwrap();
    }
    let (materialized_program, _, _) = crate::device_program::build_device_program_with_emissions(
        &validated,
        &interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &crate::device_program::DeviceProgramBuildOptions {
            resident_transposes: crate::device_program::ResidentTransposePolicy::Materialized,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(
        materialized_program.kernels.len(),
        2,
        "Materialized must keep the permute swap in its own stage"
    );
    assert!(
        materialized_program.kernels.iter().all(|kernel| {
            !matches!(
                &kernel.plan,
                CollectionKernelPlan::TiledMatMul(plan) if plan.right_transposed
            )
        }),
        "Materialized must not fold the permute swap into a right_transposed product"
    );
}

#[path = "constructor_training_conflicts_test.rs"]
mod training_conflicts_test;

#[path = "permute_test.rs"]
mod permute_test;

#[path = "permute_handoff_test.rs"]
mod permute_handoff_test;

#[path = "constructor_resident_view_test.rs"]
mod constructor_resident_view_test;

#[path = "permute_product_test.rs"]
mod permute_product_test;

#[path = "widened_product_test.rs"]
mod widened_product_test;

#[path = "constructor_rk_loop_test.rs"]
mod constructor_rk_loop_test;

#[path = "constructor_i16_test.rs"]
mod constructor_i16_test;

#[path = "constructor_record_training_test.rs"]
mod record_training_tests;
