use super::*;
use crate::kernel_decomposition::{KernelDecomposition, KernelSubchain};
use radix_lexer::Span;
use radix_mir::abi::MirClassResourceOrigin;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirLocal, MirParam, MirParamMode, MirPlace, MirStatement, MirTerminator, MirTerminatorKind,
};

fn output(local: u32, field: Option<u32>) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding: 0,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Output,
        access: MirKernelResourceAccess::Write,
        element_ty: MirType::semantic(radix_types::TypeId(0)),
        element_count: 2,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: field.map(|field| MirClassResourceOrigin::TensorField(Symbol(field))),
    }
}

fn chain(output: u32) -> KernelSubchain {
    KernelSubchain {
        statements: Vec::new(),
        plan: CollectionKernelPlan::Elementwise,
        elementwise_plan: None,
        consumes: Vec::new(),
        produced: Some(MirLocalId(output)),
        outputs: vec![MirLocalId(output)],
        output_param: None,
        extra_output_params: Vec::new(),
    }
}

#[test]
fn record_carried_fold_decomposed_output_paths() {
    let mut decomposition = KernelDecomposition::default();
    decomposition.subchains = vec![chain(7), chain(7), chain(8)];
    let mut outputs = SubchainOutputBuffers::default();
    outputs.record(0, 0, &output(7, Some(10)), BufferId(21));
    outputs.record(1, 0, &output(7, Some(11)), BufferId(22));
    outputs.record(2, 0, &output(8, Some(10)), BufferId(23));
    outputs.record(0, 1, &output(9, None), BufferId(24));
    assert_eq!(outputs.tensor_for(0, 0, MirLocalId(9)), Some(BufferId(24)));
    assert_eq!(outputs.tensor_for(0, 1, MirLocalId(99)), None);
    assert_eq!(
        outputs.leaves_for(&decomposition, MirLocalId(7)),
        vec![
            (TrainingLeafPath(vec![Symbol(10)]), BufferId(21)),
            (TrainingLeafPath(vec![Symbol(11)]), BufferId(22)),
        ]
    );
    // Conflicting resources within one subchain do not acquire a last-writer alias.
    let mut conflicting = SubchainOutputBuffers::default();
    conflicting.record(0, 0, &output(7, Some(10)), BufferId(21));
    conflicting.record(0, 1, &output(7, Some(10)), BufferId(31));
    assert!(
        conflicting
            .leaves_for(&decomposition, MirLocalId(7))
            .is_empty()
    );
    // Equal-shaped siblings cannot both claim one output buffer.
    let mut collapsed = SubchainOutputBuffers::default();
    collapsed.record(0, 0, &output(7, Some(10)), BufferId(21));
    collapsed.record(1, 0, &output(7, Some(11)), BufferId(21));
    assert!(
        collapsed
            .leaves_for(&decomposition, MirLocalId(7))
            .is_empty()
    );
    // Unknown field origin still invalidates positional matching in that subchain.
    let mut unknown = output(8, Some(12));
    unknown.source_local = None;
    outputs.record(2, 1, &unknown, BufferId(26));
    let mut plain = output(8, None);
    plain.source_local = None;
    outputs.record(2, 0, &plain, BufferId(27));
    assert_eq!(outputs.tensor_for(2, 0, MirLocalId(8)), None);
    outputs.record(3, 0, &plain, BufferId(28));
    assert_eq!(outputs.tensor_for(3, 0, MirLocalId(8)), Some(BufferId(28)));

    // An unexposed writer is not evidence for a returned leaf and must not be
    // ignored in favour of an earlier exposed generation.
    outputs.record(2, 2, &output(7, Some(11)), BufferId(29));
    assert_eq!(
        outputs.leaves_for(&decomposition, MirLocalId(7)),
        vec![(TrainingLeafPath(vec![Symbol(10)]), BufferId(21))]
    );
    // A second writer for one leaf must not overwrite or silently select its sibling.
    outputs.record(1, 1, &output(7, Some(10)), BufferId(25));
    assert_eq!(
        outputs.leaves_for(&decomposition, MirLocalId(7)),
        Vec::new()
    );
}

fn tuple_construct(locals: &[u32], ty: MirType) -> (MirStatement, radix_mir::MirTempId) {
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
            span: Span::default(),
        },
        temp,
    )
}

fn fixture_function(
    id: u32,
    interner: &mut Interner,
    name: &str,
    named_locals: &[(u32, &str, MirType)],
    params: &[u32],
    body: (
        Vec<MirStatement>,
        Option<MirOperand>,
        Vec<radix_mir::MirTemp>,
    ),
    return_ty: MirType,
) -> MirFunction {
    let (statements, return_operand, temps) = body;
    let locals = named_locals
        .iter()
        .map(|&(id, name, ty)| MirLocal {
            id: MirLocalId(id),
            name: Some(interner.intern(name)),
            ty,
            mutable: false,
            span: Span::default(),
        })
        .collect::<Vec<_>>();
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
                span: Span::default(),
            })
            .collect(),
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(return_operand),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn record_carried_fold_registers_flattened_sibling_gradients() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let left = interner.intern("left");
    let right = interner.intern("right");
    let missing = interner.intern("missing");
    // The ABI reports field provenance for nominal class parameters, not
    // structural records. This is a narrow constructor-seam test.
    let record = MirType::semantic(types.intern(Type::Struct(DefId(42))));
    let element = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, extent)));
    let tuple = MirType::semantic(types.tuple(vec![record.semantic_id(), tensor.semantic_id()]));
    let (construct, temp) = tuple_construct(&[7, 8], tuple);
    let mut companion = fixture_function(
        1,
        &mut interner,
        "companion",
        &[(7, "result", record), (8, "tensor_result", tensor)],
        &[],
        (
            vec![construct],
            Some(MirOperand::Temp(temp)),
            vec![radix_mir::MirTemp {
                id: temp,
                ty: tuple,
                span: Default::default(),
            }],
        ),
        tuple,
    );
    companion.source = Some(DefId(9));
    let step = fixture_function(
        2,
        &mut interner,
        "step",
        &[(0, "gradient", record), (1, "tensor_gradient", tensor)],
        &[0, 1],
        (vec![], None, vec![]),
        record,
    );
    let program = radix_mir::MirProgram {
        functions: vec![companion, step],
    };
    let validation = MirValidationContext::new(&types);
    let metadata = MirDeviceFunctionMetadataMap::default();
    let companions = MirCompanionMap::default();
    let wiring = collect_host_wiring(&program, &BTreeSet::new());
    let mut builder = KernelBuilder::new(
        &interner,
        &program,
        &metadata,
        &validation,
        &companions,
        None,
        BTreeMap::new(),
        wiring,
        BTreeMap::new(),
    );
    builder
        .companion_gradient_slots
        .insert(9, BTreeSet::from([0, 1]));
    for field in [left, right, missing] {
        let path = TrainingLeafPath(vec![field]);
        builder
            .gradient_links
            .insert((MirFunctionId(2), 0, path.clone()), (9, 0, path));
    }
    builder.gradient_links.insert(
        (MirFunctionId(2), 1, TrainingLeafPath::default()),
        (9, 1, TrainingLeafPath::default()),
    );
    let mut decomposition = KernelDecomposition::default();
    decomposition.subchains = vec![chain(7), chain(7)];
    decomposition.subchains[0].outputs.push(MirLocalId(8));
    let mut outputs = SubchainOutputBuffers::default();
    outputs.record(0, 0, &output(7, Some(left.0)), BufferId(21));
    outputs.record(1, 0, &output(7, Some(right.0)), BufferId(22));
    outputs.record(0, 2, &output(8, None), BufferId(24));
    builder.record_subchain_gradient_buffers(&program.functions[0], &decomposition, &outputs);
    let mut input = output(0, Some(left.0));
    input.role = MirKernelResourceRole::Input;
    input.access = MirKernelResourceAccess::Read;
    assert_eq!(
        builder.gradient_alias(&program.functions[1], &input, &TrainingLeafPath(vec![left])),
        Some(BufferId(21))
    );
    input.class_origin = Some(MirClassResourceOrigin::TensorField(right));
    assert_eq!(
        builder.gradient_alias(
            &program.functions[1],
            &input,
            &TrainingLeafPath(vec![right])
        ),
        Some(BufferId(22))
    );
    input.class_origin = Some(MirClassResourceOrigin::TensorField(missing));
    assert_eq!(
        builder.gradient_alias(
            &program.functions[1],
            &input,
            &TrainingLeafPath(vec![missing])
        ),
        None
    );
    let mut tensor_input = output(1, None);
    tensor_input.role = MirKernelResourceRole::Input;
    tensor_input.access = MirKernelResourceAccess::Read;
    assert_eq!(
        builder.gradient_alias(
            &program.functions[1],
            &tensor_input,
            &TrainingLeafPath::default()
        ),
        Some(BufferId(24))
    );
    // A resource's field and the full producer slot are both required; a
    // coincidentally equal-shaped output or unrelated function cannot consume it.
    let left_path = TrainingLeafPath(vec![left]);
    input.class_origin = Some(MirClassResourceOrigin::TensorField(left));
    input.role = MirKernelResourceRole::Output;
    assert_eq!(
        builder.gradient_alias(&program.functions[1], &input, &left_path),
        None
    );
    input.role = MirKernelResourceRole::Input;
    assert_eq!(
        builder.gradient_alias(&program.functions[0], &input, &left_path),
        None
    );
    builder.gradient_links.insert(
        (MirFunctionId(2), 0, left_path.clone()),
        (9, 99, left_path.clone()),
    );
    assert_eq!(
        builder.gradient_alias(&program.functions[1], &input, &left_path),
        None
    );
    assert_eq!(builder.resolved_gradient_leaves.len(), 2);
    assert!(
        !builder
            .gradient_buffers
            .contains_key(&(9, 0, TrainingLeafPath::default()))
    );

    // Decomposition's tuple trace discards projections. A projected result must
    // never register all fields of its base as if it returned the whole record.
    let mut projected = program.functions[0].clone();
    let MirStatementKind::Construct { aggregate, .. } = &mut projected.blocks[0].statements[0].kind
    else {
        panic!("tuple")
    };
    let radix_mir::MirAggregateFields::Ordered(items) = &mut aggregate.fields else {
        panic!("tuple fields")
    };
    let radix_mir::MirAggregateItem::Operand(MirOperand::Place(place)) = &mut items[0] else {
        panic!("place")
    };
    place
        .projections
        .push(radix_mir::MirProjection::Field(left));
    builder.gradient_buffers.clear();
    builder.record_subchain_gradient_buffers(&projected, &decomposition, &outputs);
    assert!(
        !builder
            .gradient_buffers
            .contains_key(&(9, 0, TrainingLeafPath(vec![left])))
    );
    assert_eq!(
        builder
            .gradient_buffers
            .get(&(9, 1, TrainingLeafPath::default())),
        Some(&BufferId(24))
    );

    // Two constructions of the result slot do not establish a unique producer.
    let mut ambiguous = program.functions[0].clone();
    let duplicate = ambiguous.blocks[0].statements[0].clone();
    ambiguous.blocks[0].statements.push(duplicate);
    builder.gradient_buffers.clear();
    builder.record_subchain_gradient_buffers(&ambiguous, &decomposition, &outputs);
    assert!(
        !builder
            .gradient_buffers
            .contains_key(&(9, 0, TrainingLeafPath(vec![left])))
    );
}
