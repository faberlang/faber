//! Private scalar-helper variant proofs and host-form preservation regressions.

use super::*;
use crate::fragment_composition::{ExpansionBudget, compose_with_metadata};

fn scalar_function(id: u32, ty: MirType, callee: Option<u32>) -> MirFunction {
    let span = Span::default();
    let statement = callee.map_or_else(
        || MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Binary {
                    op: MirBinOp::Mul,
                    lhs: MirOperand::Constant(MirConstant::Float(2.0)),
                    rhs: MirOperand::Constant(MirConstant::Float(3.0)),
                },
                ty,
                span,
            },
        },
        |callee| MirStatementKind::Call {
            destination: Some(MirPlace::temp(MirTempId(0))),
            callee: MirCallee::definition(DefId(callee)),
            args: Vec::new(),
        },
    );
    MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(id)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp { id: MirTempId(0), ty, span }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement { kind: statement, span }],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))), span },
            span,
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn root_metadata() -> MirDeviceFunctionMetadataMap {
    FxHashMap::from_iter([(
        MirFunctionId(0),
        MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity { parent: MirFunctionId(0), ordinal: 0 },
            role: MirDeviceRole::Kernel,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Public,
            origin: MirFunctionOrigin::Source,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            group_outer_axes: None,
            refused_backends: MirRefusedBackends::default(),
            width_refusal: None,
            tier: KernelTier::Default,
            prelaunch: None,
            symbol_suffix: None,
            hidden_size_start: None,
        },
    )])
}

fn f32_types() -> (TypeTable, MirType) {
    let mut types = TypeTable::new();
    let ty = types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    (types, MirType::semantic(ty))
}

fn scalar_function_with_calls(id: u32, ty: MirType, targets: &[u32]) -> MirFunction {
    let mut function = scalar_function(id, ty, targets.first().copied());
    if let Some(first) = targets.first() {
        for target in &targets[1..] {
            let mut statement = function.blocks[0].statements[0].clone();
            if let MirStatementKind::Call { callee, .. } = &mut statement.kind {
                *callee = MirCallee::definition(DefId(*target));
            }
            function.blocks[0].statements.push(statement);
        }
        if let MirStatementKind::Call { callee, .. } = &mut function.blocks[0].statements[0].kind {
            *callee = MirCallee::definition(DefId(*first));
        }
    }
    function
}

#[test]
fn guarded_candidates_match_batch_closure_on_branching_cycles_and_missing_edges() {
    let (types, ty) = f32_types();
    let functions = vec![
        scalar_function_with_calls(1, ty, &[2]),
        scalar_function_with_calls(2, ty, &[1]),
        scalar_function_with_calls(3, ty, &[99]),
        scalar_function_with_calls(4, ty, &[3]),
        scalar_function_with_calls(5, ty, &[]),
        scalar_function_with_calls(6, ty, &[2, 5]),
        scalar_function_with_calls(7, ty, &[5, 5]),
        scalar_function_with_calls(8, ty, &[9]),
        scalar_function_with_calls(9, ty, &[8, 3]),
    ];
    let program = MirProgram { functions };
    let initial: FxHashSet<_> = (1..=9).map(MirFunctionId).collect();
    let sources: FxHashMap<_, _> = program
        .functions
        .iter()
        .map(|function| (function.source.expect("fixture source"), function.id))
        .collect();
    let mut batch = initial.clone();
    loop {
        let rejected: Vec<_> = program
            .functions
            .iter()
            .filter(|function| batch.contains(&function.id))
            .filter(|function| {
                direct_callees(function)
                    .iter()
                    .any(|callee| resolve(callee, &sources).is_none_or(|id| !batch.contains(&id)))
            })
            .map(|function| function.id)
            .collect();
        if rejected.is_empty() {
            break;
        }
        for id in rejected {
            batch.remove(&id);
        }
    }
    let guarded = guarded_candidates(
        &types,
        &program,
        &MirDeviceFunctionMetadataMap::default(),
        &initial.iter().map(|id| DefId(id.0)).collect(),
        &FxHashSet::default(),
    );
    assert_eq!(guarded.candidates, batch);
    assert_eq!(
        guarded.candidates,
        FxHashSet::from_iter([
            MirFunctionId(1),
            MirFunctionId(2),
            MirFunctionId(5),
            MirFunctionId(6),
            MirFunctionId(7)
        ])
    );
    // Every rejected edge is retained, including both sides of a rejected
    // cycle. Accepted cycles and repeated calls to accepted candidates are quiet.
    let expected_edges = [(3, 99), (4, 3), (9, 3), (8, 9), (9, 8)];
    assert_eq!(guarded.rejections.len(), expected_edges.len());
    for (caller, callee) in expected_edges {
        assert!(guarded.rejections.contains(&KernelEligibilityRejection {
            source: Some(DefId(caller)),
            function: Some(MirFunctionId(caller)),
            span: Span::default(),
            reason: KernelEligibilityRejectionReason::Dependency(MirCallee::definition(DefId(callee))),
        }));
    }
}

#[test]
fn dependency_rejections_retain_unresolved_and_non_candidate_callees() {
    let (types, ty) = f32_types();
    let span = Span::new(10, 20);
    for callee in [
        MirCallee::definition(DefId(99)),
        MirCallee::Function(MirFunctionId(99)),
        MirCallee::definition(DefId(5)),
        MirCallee::Function(MirFunctionId(5)),
    ] {
        let mut caller = scalar_function(1, ty, Some(99));
        caller.span = span;
        if let MirStatementKind::Call { callee: target, .. } = &mut caller.blocks[0].statements[0].kind {
            *target = callee.clone();
        }
        let program =
            MirProgram { functions: vec![caller, scalar_function(5, ty, None), scalar_function(6, ty, None)] };
        let guarded = guarded_candidates(
            &types,
            &program,
            &MirDeviceFunctionMetadataMap::default(),
            &FxHashSet::from_iter([DefId(1), DefId(6)]),
            &FxHashSet::default(),
        );
        assert_eq!(guarded.candidates, FxHashSet::from_iter([MirFunctionId(6)]));
        assert_eq!(
            guarded.rejections,
            vec![KernelEligibilityRejection {
                source: Some(DefId(1)),
                function: Some(MirFunctionId(1)),
                span,
                reason: KernelEligibilityRejectionReason::Dependency(callee),
            }]
        );
    }
}

#[test]
fn kernel_eligibility_closure_work_is_linear_on_a_large_rejected_chain() {
    let (types, ty) = f32_types();
    let count = 4_000_u32;
    let mut functions: Vec<_> = (1..=count)
        .map(|id| scalar_function(id, ty, Some(if id == count { 50_000 } else { id + 1 })))
        .collect();
    let unrelated = 60_000;
    functions.push(scalar_function(unrelated, ty, None));
    let program = MirProgram { functions };
    let proven: FxHashSet<_> = (1..=count)
        .chain(std::iter::once(unrelated))
        .map(DefId)
        .collect();
    let guarded = guarded_candidates(
        &types,
        &program,
        &MirDeviceFunctionMetadataMap::default(),
        &proven,
        &FxHashSet::default(),
    );

    assert_eq!(guarded.candidates, FxHashSet::from_iter([MirFunctionId(unrelated)]));
    let vertices = count as usize + 1;
    let edges = count as usize;
    assert_eq!(guarded.work.candidate_bodies, vertices);
    assert_eq!(guarded.work.dependency_edges, edges);
    assert!(guarded.work.candidate_bodies + guarded.work.dependency_edges <= 4 * (vertices + edges));
}

#[test]
fn optional_tensor_failures_are_attributed_while_required_failures_stay_fatal() {
    let source = DefId(77);
    let function = MirFunctionId(12);
    let span = Span::new(4, 9);
    let lowering_error = MirError::unsupported(span, "tensor regression");
    let optional = inferred_tensor_lowering_failure(false, source, function, span, vec![lowering_error.clone()])
        .expect("optional failure becomes a retained report");
    assert_eq!(optional.source, Some(source));
    assert_eq!(optional.function, Some(function));
    assert_eq!(optional.span, span);
    assert!(matches!(
        optional.reason,
        KernelEligibilityRejectionReason::TensorLowering(errors) if errors == vec![lowering_error.clone()]
    ));
    assert_eq!(
        inferred_tensor_lowering_failure(true, source, function, span, vec![lowering_error.clone()]),
        Err(vec![lowering_error])
    );

    let allocation = inferred_tensor_allocation_failure(false, source, function, span)
        .expect("optional allocation failure is retained");
    assert_eq!(allocation.source, Some(source));
    assert_eq!(allocation.function, Some(function));
    assert_eq!(allocation.span, span);
    assert_eq!(allocation.reason, KernelEligibilityRejectionReason::FunctionIdExhaustion);
    let fatal = inferred_tensor_allocation_failure(true, source, function, span)
        .expect_err("required allocation failure must be fatal");
    assert_eq!(
        fatal[0].issue,
        "unsupported_mir_lowering_inferred_tensor_helper_function_id_exhaustion"
    );
}

#[test]
fn tensor_invariant_exits_retain_identity_and_remain_fatal_when_required() {
    let source = DefId(88);
    let function = MirFunctionId(23);
    let span = Span::new(14, 19);

    let missing_host = inferred_tensor_missing_host_body(false, source, span)
        .expect("optional missing-host-body invariant is retained");
    assert_eq!(missing_host.source, Some(source));
    assert_eq!(missing_host.function, None);
    assert_eq!(missing_host.span, span);
    assert_eq!(missing_host.reason, KernelEligibilityRejectionReason::MissingHostBody);
    let fatal =
        inferred_tensor_missing_host_body(true, source, span).expect_err("required missing host body must be fatal");
    assert_eq!(fatal[0].span, span);
    assert_eq!(
        fatal[0].issue,
        "unsupported_mir_lowering_inferred_tensor_helper_has_no_host_mir_body"
    );

    let missing_return = inferred_tensor_missing_return_type(false, source, function, span)
        .expect("optional missing-return-type invariant is retained");
    assert_eq!(missing_return.source, Some(source));
    assert_eq!(missing_return.function, Some(function));
    assert_eq!(missing_return.span, span);
    assert_eq!(missing_return.reason, KernelEligibilityRejectionReason::MissingReturnType);
    let fatal = inferred_tensor_missing_return_type(true, source, function, span)
        .expect_err("required missing return type must be fatal");
    assert_eq!(fatal[0].span, span);
    assert_eq!(
        fatal[0].issue,
        "unsupported_mir_lowering_inferred_tensor_helper_has_no_return_type"
    );
}

#[test]
fn demand_clones_only_device_chain_and_preserves_host_calls() {
    let (types, ty) = f32_types();
    let mut program = MirProgram {
        functions: vec![
            scalar_function(0, ty, Some(1)),
            scalar_function(1, ty, Some(2)),
            scalar_function(2, ty, None),
            scalar_function(3, ty, Some(1)),
            {
                let mut function = scalar_function(4, ty, None);
                function.span = Span::new(40, 44);
                function
            },
        ],
    };
    let host_originals = program.functions[1..].to_vec();
    let mut metadata = root_metadata();
    let rejections = materialize_proven(
        &types,
        &mut program,
        &mut metadata,
        &FxHashSet::from_iter([DefId(1), DefId(2), DefId(4)]),
    )
    .expect("guarded helpers materialize");
    assert!(rejections.iter().any(|row| {
        row.source == Some(DefId(4))
            && row.function == Some(MirFunctionId(4))
            && row.span == Span::new(40, 44)
            && row.reason == KernelEligibilityRejectionReason::NotRequested
    }));
    assert!(!rejections.iter().any(|row| {
        row.source == Some(DefId(4)) && row.reason == KernelEligibilityRejectionReason::UnsupportedRepresentation
    }));
    assert_eq!(&program.functions[1..5], host_originals.as_slice());
    assert_eq!(program.functions.len(), 7);
    assert_eq!(
        direct_callees(&program.functions[0]),
        vec![MirCallee::Function(MirFunctionId(5))]
    );
    assert_eq!(
        direct_callees(&program.functions[5]),
        vec![MirCallee::Function(MirFunctionId(6))]
    );
    assert!(program.functions[5..].iter().all(|f| f.source.is_none()));
    for (variant, parent) in [(5, 1), (6, 2)] {
        let row = metadata
            .get(&MirFunctionId(variant))
            .expect("variant metadata");
        assert_eq!(row.identity.parent, MirFunctionId(parent));
        assert_eq!(row.origin, MirFunctionOrigin::InferredKernelHelper);
        assert_eq!(row.role, MirDeviceRole::Fragment);
        assert_eq!(row.visibility, MirFunctionVisibility::Private);
        assert_eq!(row.tier, KernelTier::Default);
    }
    let roles = FxHashMap::from_iter([(DefId(0), MirDeviceRole::Kernel)]);
    let instantiation_errors = crate::fragment_instantiation::check_with_metadata(
        &program.functions,
        &[],
        &MirLayoutTable::from_types(&types),
        &types,
        &roles,
        &metadata,
    );
    assert!(instantiation_errors.is_empty(), "{instantiation_errors:?}");
    let errors = compose_with_metadata(
        &mut program.functions,
        &[],
        &roles,
        &metadata,
        ExpansionBudget::DOCUMENTED_DEFAULTS,
        None,
        &FxHashSet::from_iter([DefId(0)]),
    );
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(direct_callees(&program.functions[0]), Vec::<radix_mir::MirCallee>::new());
    for original in host_originals {
        assert_eq!(program.functions.iter().find(|f| f.id == original.id), Some(&original));
    }
}

#[test]
fn unsupported_mir_refuses_entire_dependent_chain() {
    let (types, ty) = f32_types();
    let mut invalid = scalar_function(2, ty, None);
    invalid.blocks[0].terminator.kind = MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Float(0.0)));
    let mut program = MirProgram {
        functions: vec![
            scalar_function(0, ty, Some(1)),
            scalar_function(1, ty, Some(2)),
            invalid,
        ],
    };
    let originals = program.functions.clone();
    let rejections = materialize_proven(
        &types,
        &mut program,
        &mut root_metadata(),
        &FxHashSet::from_iter([DefId(1), DefId(2)]),
    )
    .expect("unsupported bodies remain host functions");
    assert!(rejections.iter().any(|row| {
        row.source == Some(DefId(2)) && row.reason == KernelEligibilityRejectionReason::UnsupportedRepresentation
    }));
    assert!(rejections.iter().any(|row| {
        row.source == Some(DefId(1)) && matches!(row.reason, KernelEligibilityRejectionReason::Dependency(_))
    }));
    assert_eq!(program.functions, originals);
}

#[test]
fn prepared_variant_is_removed_with_an_attributable_rejection() {
    let (types, ty) = f32_types();
    let parent = scalar_function(1, ty, None);
    let mut variant = scalar_function(2, ty, None);
    variant.source = None;
    let mut metadata = MirDeviceFunctionMetadataMap::default();
    metadata.insert(
        variant.id,
        MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity { parent: parent.id, ordinal: 0 },
            role: MirDeviceRole::Fragment,
            shader_stage: MirKernelShaderStage::Compute,
            visibility: MirFunctionVisibility::Private,
            origin: MirFunctionOrigin::InferredKernelHelper,
            lane_domain_local: None,
            lane_domain_field: None,
            lane_region_mode: Default::default(),
            group_outer_axes: None,
            refused_backends: MirRefusedBackends::default(),
            width_refusal: None,
            tier: KernelTier::Default,
            prelaunch: None,
            symbol_suffix: None,
            hidden_size_start: None,
        },
    );
    let mut program = MirProgram { functions: vec![parent.clone(), variant] };
    let rejections = materialize_proven(&types, &mut program, &mut metadata, &FxHashSet::default())
        .expect("stale prepared variants are safely removed");
    assert_eq!(program.functions, vec![parent.clone()]);
    assert!(!metadata.contains_key(&MirFunctionId(2)));
    assert_eq!(
        rejections,
        vec![KernelEligibilityRejection {
            source: parent.source,
            function: Some(parent.id),
            span: parent.span,
            reason: KernelEligibilityRejectionReason::NotProven,
        }]
    );
}

#[test]
fn prepared_variant_removal_preserves_each_dependency_reason_without_duplicates() {
    let (types, ty) = f32_types();
    let mut invalid = scalar_function(3, ty, None);
    invalid.blocks[0].terminator.kind = MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Float(0.0)));
    let mut originals = vec![
        scalar_function_with_calls(1, ty, &[2, 99]),
        scalar_function(2, ty, Some(3)),
        invalid,
    ];
    for function in &mut originals {
        function.span = Span::new(function.id.0 * 10, function.id.0 * 10 + 5);
    }
    let mut program = MirProgram { functions: originals.clone() };
    let mut metadata = MirDeviceFunctionMetadataMap::default();
    for (parent, id) in [(1, 4), (2, 5)] {
        let mut variant = scalar_function(id, ty, None);
        variant.source = None;
        metadata.insert(
            variant.id,
            MirDeviceFunctionMetadata {
                identity: MirSyntheticFunctionIdentity { parent: MirFunctionId(parent), ordinal: 0 },
                role: MirDeviceRole::Fragment,
                shader_stage: MirKernelShaderStage::Compute,
                visibility: MirFunctionVisibility::Private,
                origin: MirFunctionOrigin::InferredKernelHelper,
                lane_domain_local: None,
                lane_domain_field: None,
                lane_region_mode: Default::default(),
                group_outer_axes: None,
                refused_backends: MirRefusedBackends::default(),
                width_refusal: None,
                tier: KernelTier::Default,
                prelaunch: None,
                symbol_suffix: None,
                hidden_size_start: None,
            },
        );
        program.functions.push(variant);
    }
    let rejections = materialize_proven(
        &types,
        &mut program,
        &mut metadata,
        &FxHashSet::from_iter([DefId(1), DefId(2), DefId(3)]),
    )
    .expect("rejected prepared variants leave the host chain intact");
    assert_eq!(program.functions, originals);
    assert!(metadata.is_empty());
    let expected = [
        (
            &originals[0],
            KernelEligibilityRejectionReason::Dependency(MirCallee::definition(DefId(99))),
        ),
        (
            &originals[0],
            KernelEligibilityRejectionReason::Dependency(MirCallee::definition(DefId(2))),
        ),
        (
            &originals[1],
            KernelEligibilityRejectionReason::Dependency(MirCallee::definition(DefId(3))),
        ),
        (&originals[2], KernelEligibilityRejectionReason::UnsupportedRepresentation),
    ];
    assert_eq!(
        rejections.len(),
        expected.len(),
        "variant removal must not duplicate guard reports"
    );
    for (function, reason) in expected {
        assert!(rejections.contains(&KernelEligibilityRejection {
            source: function.source,
            function: Some(function.id),
            span: function.span,
            reason,
        }));
    }
}

#[test]
fn guard_refuses_non_scalar_representation_and_runtime_forms() {
    let (types, ty) = f32_types();
    let function = scalar_function(1, ty, None);
    assert!(scalar_body(&types, &function));
    let mut projected = function.clone();
    if let MirStatementKind::Assign { value, .. } = &mut projected.blocks[0].statements[0].kind {
        value.kind = MirValueKind::TensorExtent { tensor: MirOperand::Temp(MirTempId(0)), axis: 0 };
    }
    assert!(!scalar_body(&types, &projected));
    let mut control = function.clone();
    control.blocks.push(control.blocks[0].clone());
    assert!(!scalar_body(&types, &control));
    let mut reference = function;
    reference.params.push(MirParam {
        local: MirLocalId(0),
        name: None,
        ty,
        mode: MirParamMode::Ref,
        span: Span::default(),
    });
    assert!(!scalar_body(&types, &reference));
}
