//! C2 proof: hand-built MIR fixtures drive the capability classifier
//! (goal `radix-mir-clif`, unit C2).

use crate::capability::{
    SLUG_CLIF_POLICY, classify_with_interner, classify_with_types, gap_constructor_slugs,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::*;
use radix_types::AppliedArg;
use radix_types::Type;
use radix_types::vocabulary::Lowerability;
use radix_types::{InstansPrecision, NumericWidth, Primitive, SemanticMutability, TypeTable};

fn sample_span() -> Span {
    Span::default()
}

fn ty(types: &TypeTable, primitive: Primitive) -> MirType {
    MirType::semantic(types.primitive(primitive))
}

struct FunctionShape {
    params: Vec<MirParam>,
    locals: Vec<MirLocal>,
    temps: Vec<MirTemp>,
    statements: Vec<MirStatement>,
    terminator: MirTerminatorKind,
    return_ty: MirType,
    error_ty: Option<MirType>,
    is_async: bool,
    is_generator: bool,
}

#[allow(clippy::too_many_lines)]
fn single_function(shape: FunctionShape) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: shape.params,
            locals: shape.locals,
            temps: shape.temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: shape.statements,
                terminator: MirTerminator {
                    kind: shape.terminator,
                    span: sample_span(),
                },
                span: sample_span(),
            }],
            return_ty: shape.return_ty,
            error_ty: shape.error_ty,
            is_async: shape.is_async,
            is_generator: shape.is_generator,
            is_arena: false,
            shader_stage: None,
            span: sample_span(),
        }],
    }
}

fn minimal(shape: FunctionShape) -> (MirProgram, TypeTable) {
    let types = TypeTable::new();
    let program = single_function(FunctionShape {
        return_ty: ty(&types, Primitive::Void),
        ..shape
    });
    (program, types)
}

fn local(id: u32, ty: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: sample_span(),
    }
}

fn param(id: u32, ty: MirType) -> MirParam {
    MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span: sample_span(),
    }
}

#[test]
fn object_emission_names_kernels_and_explains_the_missing_device_route() {
    let types = TypeTable::new();
    let vacuum = ty(&types, Primitive::Void);
    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut interner = Interner::new();
    let fill = interner.intern("fill");
    program.functions[0].name = Some(fill);
    program.functions[0].shader_stage = Some(MirKernelShaderStage::Compute);

    let verdict = classify_with_interner(&program, &types, &interner);
    assert_eq!(verdict.gaps()[0].slug(), SLUG_CLIF_POLICY);
    assert_eq!(
        verdict.gaps()[0].shape(),
        "shader function `fill` requires a device dispatch route; CLIF object emission cannot dispatch device kernels"
    );
}

#[test]
fn scalar_core_is_capable() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let float = ty(&types, Primitive::Float);
    let bivalens = ty(&types, Primitive::Bool);
    let program = single_function(FunctionShape {
        params: vec![param(0, number)],
        locals: vec![local(1, number), local(2, float), local(3, bivalens)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Int(1)),
                        },
                        ty: number,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(0)),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Branch {
            condition: MirOperand::Place(MirPlace::local(MirLocalId(3))),
            then_block: MirBlockId(0),
            else_block: MirBlockId(0),
        },
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(verdict.is_capable(), "scalar core must pass: {verdict:?}");
}

#[test]
fn text_local_is_capable() {
    let types = TypeTable::new();
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, ty(&types, Primitive::String))],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "text is inside the subset: {verdict:?}"
    );
}

#[test]
fn compact_scalar_field_local_is_capable_and_other_field_forms_are_refused() {
    let mut types = TypeTable::new();
    let f64_elem = types.primitive(Primitive::Float);
    let f16_elem = types.sized_numeric(Primitive::Float, NumericWidth::F16);
    let domain = radix_types::SpaceRef::Named(radix_hir::DefId(42));
    let axis_extent = types.intern_index(radix_types::IndexExpr::Literal(3));
    types.register_space_domain(
        radix_hir::DefId(42),
        radix_types::SpaceDomainSpec {
            space_def_id: radix_hir::DefId(42),
            type_param_names: vec![],
            axes: vec![radix_types::SpaceAxisSpec {
                name: radix_lexer::Interner::new().intern("id"),
                def_id: radix_hir::DefId(142),
                origin: None,
                order: 0,
                ty: types.primitive(Primitive::Int),
                domain: radix_types::SpaceAxisDomain::Values(vec![
                    radix_types::SpaceAxisValue::Int(10),
                    radix_types::SpaceAxisValue::Int(20),
                    radix_types::SpaceAxisValue::Int(30),
                ]),
                extent: axis_extent,
                requires_runtime_uniqueness_check: false,
            }],
            predicate: radix_types::SpacePredicateExpr::Value(radix_types::SpaceAxisValue::Bool(
                true,
            )),
            methods: vec![],
        },
    );
    let unregistered_domain = radix_types::SpaceRef::Named(radix_hir::DefId(77));
    let mapping_id = radix_hir::DefId(99);
    types.register_space_mapping(
        mapping_id,
        radix_types::space::SpaceMappingSpec {
            type_param_names: vec![],
            domain: domain.clone(),
            codomain: domain.clone(),
            alias: None,
        },
    );
    let mapping_ref = radix_types::SpaceRef::Named(mapping_id);
    let mapping_point_elem = types.intern(Type::Point(mapping_ref.clone()));

    let compact_scalar = MirType::semantic(types.intern(Type::Field {
        domain: domain.clone(),
        element: f64_elem,
        layout: radix_types::FieldLayout::Compact,
    }));
    let masked = MirType::semantic(types.intern(Type::Field {
        domain: domain.clone(),
        element: f64_elem,
        layout: radix_types::FieldLayout::Masked,
    }));
    let masked_unregistered = MirType::semantic(types.intern(Type::Field {
        domain: unregistered_domain,
        element: f64_elem,
        layout: radix_types::FieldLayout::Masked,
    }));
    let mapping_point_field = MirType::semantic(types.intern(Type::Field {
        domain: domain.clone(),
        element: mapping_point_elem,
        layout: radix_types::FieldLayout::Compact,
    }));
    let masked_mapping_point_field = MirType::semantic(types.intern(Type::Field {
        domain: domain.clone(),
        element: mapping_point_elem,
        layout: radix_types::FieldLayout::Masked,
    }));
    let f16_field = MirType::semantic(types.intern(Type::Field {
        domain,
        element: f16_elem,
        layout: radix_types::FieldLayout::Compact,
    }));
    let mapping_domain_field = MirType::semantic(types.intern(Type::Field {
        domain: mapping_ref,
        element: f64_elem,
        layout: radix_types::FieldLayout::Compact,
    }));

    let make_program = |field_ty| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, field_ty)],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };

    assert!(
        classify_with_types(&make_program(compact_scalar), &types)
            .gaps()
            .is_empty(),
        "compact scalar field must be admitted on CLIF (#4442)"
    );

    let masked_verdict = classify_with_types(&make_program(masked), &types);
    assert!(
        masked_verdict.gaps().is_empty(),
        "positional rectangular masked scalar field must be admitted on CLIF (#4443): {:?}",
        masked_verdict.gaps()
    );
    let masked_unreg_verdict = classify_with_types(&make_program(masked_unregistered), &types);
    let masked_unreg_gaps = masked_unreg_verdict.gaps();
    assert_eq!(masked_unreg_gaps.len(), 1);
    assert_eq!(
        masked_unreg_gaps[0].slug(),
        "clif_masked_field_domain_not_yet"
    );

    let point_verdict = classify_with_types(&make_program(mapping_point_field), &types);
    assert!(
        point_verdict.gaps().is_empty(),
        "compact bounded mapping-point field must be admitted on CLIF (#4444): {:?}",
        point_verdict.gaps()
    );

    let masked_point_verdict =
        classify_with_types(&make_program(masked_mapping_point_field), &types);
    let masked_point_gaps = masked_point_verdict.gaps();
    assert_eq!(masked_point_gaps.len(), 1);
    assert_eq!(masked_point_gaps[0].slug(), "clif_field_element_not_yet");

    let f16_verdict = classify_with_types(&make_program(f16_field), &types);
    let f16_gaps = f16_verdict.gaps();
    assert_eq!(f16_gaps.len(), 1);
    assert_eq!(f16_gaps[0].slug(), "clif_field_element_not_yet");

    let map_domain_verdict = classify_with_types(&make_program(mapping_domain_field), &types);
    let map_domain_gaps = map_domain_verdict.gaps();
    assert_eq!(map_domain_gaps.len(), 1);
    assert_eq!(
        map_domain_gaps[0].slug(),
        "clif_field_mapping_domain_not_yet"
    );
}

#[test]
fn scalar_text_one_and_map_of_scalar_text_one_are_capable() {
    let mut types = TypeTable::new();
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let string_one = types.intern(Type::BoundedString { capacity: one });
    let number = types.primitive(Primitive::Int);
    let map = MirType::semantic(types.map(number, string_one));
    let vacuum = ty(&types, Primitive::Void);
    let shape = |local_ty: MirType| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, local_ty)],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };
    let program = shape(MirType::semantic(string_one));
    assert!(classify_with_types(&program, &types).is_capable());

    let program = shape(map);
    assert!(
        classify_with_types(&program, &types).is_capable(),
        "map of string[1] uses Rep::Text and is capable"
    );
}

/// A pre-pass not-yet refusal names its construct, while a device value stays a policy refusal.
#[test]
fn not_yet_gaps_carry_their_construct_slug_and_device_shapes_stay_policy() {
    let mut types = TypeTable::new();
    let sized =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Float, NumericWidth::D64)));
    let vacuum = ty(&types, Primitive::Void);
    let shape = |local_ty: MirType| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, local_ty)],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };

    let verdict = classify_with_types(&shape(sized), &types);
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "one gap expected: {gaps:?}");
    assert_eq!(gaps[0].shape(), "sized numeric value");
    assert_eq!(gaps[0].slug(), "clif_sized_numeric_not_yet");

    let rows = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor =
        MirType::semantic(types.intern(Type::Tensor(types.primitive(Primitive::Float), rows)));
    let verdict = classify_with_types(&shape(tensor), &types);
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "one device gap expected: {gaps:?}");
    assert_eq!(gaps[0].slug(), SLUG_CLIF_POLICY);
}

/// The not-yet constructor is the only one whose slug ends in `_not_yet`.
#[test]
fn gap_construct_slugs_follow_the_not_yet_convention() {
    for (construct, slug) in gap_constructor_slugs() {
        if construct == "not_yet" {
            assert_eq!(slug, "clif_construct_not_yet");
            assert!(slug.ends_with("_not_yet"), "{construct}: {slug}");
        } else {
            assert!(!slug.ends_with("_not_yet"), "{construct}: {slug}");
        }
    }
}

#[test]
fn gaps_keep_storage_order() {
    let mut types = TypeTable::new();
    let numerus_id = types.primitive(Primitive::Int);
    let nested = types.intern(radix_types::Type::Atomic(numerus_id));
    let stack = MirType::semantic(types.intern(radix_types::Type::Stack(nested)));
    let policy = MirType::semantic(types.intern(radix_types::Type::PolicyFloat(
        radix_types::FloatPolicy::Trapping,
        radix_types::NumericWidth::F64,
    )));
    let program = single_function(FunctionShape {
        params: vec![param(0, stack)],
        locals: vec![local(1, policy)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "one device gap expected: {gaps:?}");
    assert_eq!(gaps[0].shape(), "device value");
    assert_eq!(gaps[0].slug(), SLUG_CLIF_POLICY);

    let policy_program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(1, policy)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    assert!(
        classify_with_types(&policy_program, &types).is_capable(),
        "policy floats use the CLIF float carrier"
    );
}

/// A tensor edge policy slot is compiler metadata that monomorphization can leave on a
/// reachable body after built-in resolutions have become policy codes. A device route admits
/// that slot; without a route it keeps the device family refusal, and an atomic slot stays
/// refused on both because the bridge has no storage contract for it.
#[test]
fn device_route_admits_tensor_edge_policy_slots_but_not_atomic_slots() {
    let mut types = TypeTable::new();
    let policy = MirType::semantic(types.intern(Type::TensorEdgePolicy(
        radix_types::BuiltinTensorEdgePolicy::Clamp,
    )));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, policy)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let plain = classify_with_types(&program, &types);
    assert_eq!(plain.gaps().len(), 1);
    assert_eq!(plain.gaps()[0].shape(), "device value");
    assert_eq!(plain.gaps()[0].slug(), SLUG_CLIF_POLICY);

    let route = crate::capability::DeviceRoute::default();
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed.is_capable(),
        "the route admits the policy slot: {routed:?}"
    );

    let mut types = TypeTable::new();
    let atomic = MirType::semantic(types.intern(Type::Atomic(types.primitive(Primitive::Int))));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, atomic)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert_eq!(routed.gaps().len(), 1);
    assert_eq!(routed.gaps()[0].shape(), "device value");
    assert_eq!(routed.gaps()[0].slug(), SLUG_CLIF_POLICY);
}

#[test]
fn generic_enum_applications_are_record_values() {
    let mut types = TypeTable::new();
    let enum_def = radix_hir::DefId(91);
    let enum_ty = types.intern(Type::Enum(enum_def));
    let number = types.primitive(Primitive::Int);
    let applied = types.intern(Type::Applied(
        enum_ty,
        vec![radix_types::AppliedArg::Type(number)],
    ));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, MirType::semantic(applied))],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(verdict.is_capable(), "generic enum value: {verdict:?}");
}

#[test]
fn list_queue_and_stack_types_are_capable() {
    let mut types = TypeTable::new();
    let numerus_id = types.primitive(Primitive::Int);
    let list = MirType::semantic(types.array(numerus_id));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, list)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "a list of numbers is inside the subset: {verdict:?}"
    );

    let queue = MirType::semantic(types.queue(numerus_id));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, queue)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "an unbounded queue rides the list carrier: {verdict:?}"
    );

    let stack = MirType::semantic(types.intern(radix_types::Type::Stack(numerus_id)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, stack)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "a stack of numbers uses the list carrier: {verdict:?}"
    );

    let capacity = types.intern_index(radix_types::IndexExpr::Literal(2));
    for collection_type in [
        types.bounded_queue(numerus_id, capacity),
        types.bounded_stack(numerus_id, capacity),
    ] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, MirType::semantic(collection_type))],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = classify_with_types(&program, &types);
        assert!(verdict.is_capable(), "bounded collection: {verdict:?}");
    }
}

#[test]
fn sparse_tensor_type_names_its_clif_policy_refusal() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let row = types.intern_index(radix_types::IndexExpr::Literal(2));
    let column = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![row, column]));
    let sparse = MirType::semantic(types.sparsa_with_shape(element, shape));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, sparse)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "sparse tensor");
    assert_eq!(verdict.gaps()[0].slug(), SLUG_CLIF_POLICY);

    let route = crate::capability::DeviceRoute::default();
    let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        verdict.is_capable(),
        "sparse values use the host tensor bridge: {verdict:?}"
    );
}

#[test]
fn unresolved_param_type_names_layout_gap() {
    let mut types = TypeTable::new();
    let param_ty = MirType::semantic(types.intern(Type::Param(Symbol(1))));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, param_ty)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "unresolved type");
    assert_eq!(verdict.gaps()[0].slug(), "missing-layout-fact");
}

#[test]
fn try_call_is_capable() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, number)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::TryCall {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(0)),
            args: Vec::new(),
            ok_block: MirBlockId(0),
            error_place: MirPlace::local(MirLocalId(0)),
            error_block: MirBlockId(0),
        },
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "try_call is inside the subset: {verdict:?}"
    );
}

#[test]
fn error_typed_function_is_capable() {
    let types = TypeTable::new();
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::Int)),
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "an error channel is inside the subset: {verdict:?}"
    );
}

#[test]
fn runtime_stdin_reads_are_supported() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    for intrinsic in [MirIntrinsic::ReadAll] {
        let (program, types) = minimal(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, number)],
            temps: Vec::new(),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: intrinsic.clone(),
                        args: Vec::new(),
                        return_ty: ty(&types, Primitive::Void),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });

        let verdict = classify_with_types(&program, &types);
        assert!(
            verdict.is_capable(),
            "stdin read {intrinsic:?} is supported: {verdict:?}"
        );
    }
}

#[test]
fn runtime_read_all_is_supported() {
    let types = TypeTable::new();
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ReadAll,
                    args: Vec::new(),
                    return_ty: ty(&types, Primitive::Void),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "stdin whole-stream reads are supported: {verdict:?}"
    );
}

#[test]
fn provider_call_decline_names_the_package_route() {
    let mut interner = Interner::new();
    let module = interner.intern("norma:text");
    let name = interner.intern("reverse");
    let types = TypeTable::new();
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Provider(MirProvider {
                kind: MirProviderKind::Package,
                module: vec![module],
                name,
            }),
            Vec::new(),
            ty(&types, Primitive::Void),
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_interner(&program, &types, &interner);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(
        verdict.gaps()[0].shape(),
        "provider call package:norma:text::reverse"
    );
    // Without the interner the same call keeps the generic family decline.
    let fallback = classify_with_types(&program, &types);
    assert_eq!(fallback.gaps().len(), 1);
    assert_eq!(fallback.gaps()[0].shape(), "runtime call Provider");
}

#[test]
fn process_argv_provider_is_admitted_without_a_device_route() {
    let mut interner = Interner::new();
    let module = interner.intern("processus");
    let name = interner.intern("argv");
    let types = TypeTable::new();
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Provider(MirProvider {
                kind: MirProviderKind::Kernel(radix_mir::KernelModule::Process),
                module: vec![module],
                name,
            }),
            Vec::new(),
            ty(&types, Primitive::Void),
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_interner(&program, &types, &interner);
    assert!(
        verdict.is_capable(),
        "the runtime serves the captured process arguments: {verdict:?}"
    );
}

#[test]
fn clif_object_admits_shared_storage_transpose_views() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let row = types.intern_index(radix_types::IndexExpr::Literal(2));
    let column = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![row, column]));
    let transposed_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![column, row]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let transposed = MirType::semantic(types.intern(Type::Tensor(element, transposed_shape)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, transposed)],
        temps: Vec::new(),
        statements: vec![radix_mir::MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: radix_mir::MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: transposed,
                },
            },
            span: Span::default(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let route = crate::capability::DeviceRoute::default();
    let jit_verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        jit_verdict.is_capable(),
        "the JIT bridge supports views: {jit_verdict:?}"
    );

    let object_verdict =
        crate::capability::classify_with_types_and_device_for_object(&program, &types, &route);
    assert!(
        object_verdict.is_capable(),
        "the CLIF object runtime must admit shared-storage transpose views: {object_verdict:?}"
    );

    let interner = Interner::new();
    let mut context = radix_mir::MirValidationContext::new(&types);
    context.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = radix_mir::ValidatedMir::new(program, context).expect("valid transpose MIR");
    let object = crate::emit_object_with_device(&validated, &interner, &route)
        .expect("CLIF object emission must succeed for TensorTranspose");
    let symbol = crate::abi::device::TENSOR_TRANSPOSE.name.as_bytes();
    assert!(
        object
            .bytes
            .windows(symbol.len())
            .any(|window| window == symbol),
        "emitted object must reference {}",
        crate::abi::device::TENSOR_TRANSPOSE.name
    );
}

#[test]
fn clif_route_admits_custom_edge_policies_but_object_refuses_them() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let text = types.primitive(Primitive::String);
    let text_tensor = MirType::semantic(types.intern(Type::Tensor(text, shape)));
    let offsets = MirType::semantic(types.array(integer));
    let vacuum = ty(&types, Primitive::Void);
    let route = crate::capability::DeviceRoute::default();
    let classify = |policy: MirEdgePolicy, object: bool, tensor| {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, tensor), local(2, offsets)],
            temps: Vec::new(),
            statements: vec![
                runtime_call(
                    MirIntrinsic::Collection(MirCollectionOp::TensorShift),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    tensor,
                ),
                runtime_call(
                    MirIntrinsic::TensorEdgePolicy(policy),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    tensor,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        if object {
            crate::capability::classify_with_types_and_device_for_object(&program, &types, &route)
        } else {
            crate::capability::classify_with_types_and_device(&program, &types, &route)
        }
    };
    for policy in [
        MirBuiltinEdgePolicy::Clamp,
        MirBuiltinEdgePolicy::Reflect,
        MirBuiltinEdgePolicy::Wrap,
    ] {
        for tensor in [tensor, text_tensor] {
            let verdict = classify(MirEdgePolicy::Builtin(policy), false, tensor);
            assert!(
                verdict.is_capable(),
                "the bridge resolves {policy:?}: {verdict:?}"
            );
        }
    }
    // The JIT bridge accepts custom callbacks; the object runtime still refuses them.
    for transform in [None, Some(MirFunctionId(1))] {
        let policy = MirEdgePolicy::Custom {
            policy_def: radix_hir::DefId(7),
            remap: MirFunctionId(0),
            transform,
        };
        for tensor in [tensor, text_tensor] {
            let verdict = classify(policy.clone(), false, tensor);
            assert!(verdict.is_capable(), "custom bridge policy: {verdict:?}");
            let verdict = classify(policy.clone(), true, tensor);
            assert_eq!(verdict.gaps().len(), 1);
            assert_eq!(
                verdict.gaps()[0].shape(),
                "tensor edge custom policy (unavailable on clif object runtime)"
            );
            assert_eq!(verdict.gaps()[0].slug(), SLUG_CLIF_POLICY);
        }
    }
}

#[test]
fn host_tensor_route_admits_construction_element_access_and_sum() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let index_list = MirType::semantic(types.array(integer));
    let float = MirType::semantic(float);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, tensor),
            local(1, index_list),
            local(2, float),
            local(3, ty(&types, Primitive::Int)),
        ],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Tensor,
                        ty: tensor,
                        fields: MirAggregateFields::Ordered(Vec::new()),
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                tensor,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                float,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ],
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::Sum),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                float,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object_verdict = classify_with_types(&program, &types);
    assert_eq!(
        object_verdict.gaps()[0].shape(),
        "device value (tensor): conversion requires the device bridge",
        "the primary object refusal should name the tensor family and missing bridge"
    );

    let route = crate::capability::DeviceRoute::default();
    let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        verdict.is_capable(),
        "host tensor bridge shapes: {verdict:?}"
    );
}

#[test]
fn host_tensor_sum_axis_admits_float_kinds_and_refuses_integer_kinds() {
    let route = crate::capability::DeviceRoute::default();
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let integer = types.primitive(Primitive::Int);
    let rows = types.intern_index(radix_types::IndexExpr::Literal(2));
    let columns = types.intern_index(radix_types::IndexExpr::Literal(3));
    let matrix_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let vector_shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![columns]));
    let matrix_tensor_of = |types: &mut TypeTable, element| {
        MirType::semantic(types.intern(Type::Tensor(element, matrix_shape)))
    };
    let vector_tensor_of = |types: &mut TypeTable, element| {
        MirType::semantic(types.intern(Type::Tensor(element, vector_shape)))
    };
    let float_matrix = matrix_tensor_of(&mut types, float);
    let float_vector = vector_tensor_of(&mut types, float);
    let integer_matrix = matrix_tensor_of(&mut types, integer);
    let integer_vector = vector_tensor_of(&mut types, integer);
    let rank_one = MirType::semantic(types.intern(Type::Tensor(float, rows)));
    let vacuum = ty(&types, Primitive::Void);
    let program = |receiver, result| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, receiver), local(1, result)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                result,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };
    let floats = program(float_matrix, float_vector);
    let verdict = crate::capability::classify_with_types_and_device(&floats, &types, &route);
    assert!(
        verdict.is_capable(),
        "f64 axis sums are admitted: {verdict:?}"
    );
    let object = crate::emit_program_with_device(
        &floats,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &crate::StructMeta::default(),
        Some(&route),
    )
    .expect("the host route lowers TensorSumAxis");
    let symbol = "__faber_clif_v1_tensor_rows";
    assert!(
        object
            .bytes
            .windows(symbol.len())
            .any(|window| window == symbol.as_bytes()),
        "sum_axis lowering must import the tensor row bridge"
    );

    let integers = program(integer_matrix, integer_vector);
    let verdict = crate::capability::classify_with_types_and_device(&integers, &types, &route);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(
        verdict.gaps()[0].shape(),
        "tensor sum axis requires rank-2 f32/f64 tensors"
    );
    let rank_one = program(rank_one, rank_one);
    let verdict = crate::capability::classify_with_types_and_device(&rank_one, &types, &route);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(
        verdict.gaps()[0].shape(),
        "tensor sum axis requires rank-2 f32/f64 tensors"
    );
}

/// The route admits the elementwise arithmetic, comparison, mask-logic, matrix
/// product and coalesce lifts; without one, each stays a named subset refusal the
/// object route can quote. Coalescing rides optional-element tensors over a dense
/// inner carrier, and an optional element over a non-dense inner stays refused.
#[test]
fn host_tensor_route_admits_arithmetic_and_refuses_other_lifts() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let float_value = MirType::semantic(float);
    let route = crate::capability::DeviceRoute::default();

    let lift = |op: MirLiftOp| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, tensor), local(2, float_value)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::TensorLift(op),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                tensor,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };
    for op in [
        MirLiftOp::Add,
        MirLiftOp::Sub,
        MirLiftOp::Mul,
        MirLiftOp::Div,
        MirLiftOp::Mod,
        MirLiftOp::Neg,
        MirLiftOp::TrueDiv,
        MirLiftOp::Max,
        MirLiftOp::Min,
        MirLiftOp::Eq,
        MirLiftOp::NotEq,
        MirLiftOp::Lt,
        MirLiftOp::Gt,
        MirLiftOp::LtEq,
        MirLiftOp::GtEq,
        MirLiftOp::Not,
        MirLiftOp::And,
        MirLiftOp::Or,
    ] {
        let program = lift(op);
        let plain = classify_with_types(&program, &types);
        assert!(
            plain
                .gaps()
                .iter()
                .any(|gap| gap.shape().contains("TensorLift")),
            "no route refuses the lift by name: {:?}",
            plain.gaps()
        );
        let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(routed.is_capable(), "route admits {op:?}: {routed:?}");
    }

    // WHY: coalescing needs optional-element tensors; its own admission (and the plain
    // route's refusal of every lift) is proven by the dedicated optional-element test below.
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let optional_integer = types.intern(Type::Option(integer));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let holey = MirType::semantic(types.intern(Type::Tensor(optional_integer, extent)));
    let whole = MirType::semantic(types.intern(Type::Tensor(integer, extent)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, holey), local(1, whole)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                holey,
            ),
            runtime_call(
                MirIntrinsic::TensorLift(MirLiftOp::Coalesce),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                whole,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let plain = classify_with_types(&program, &types);
    assert!(
        plain
            .gaps()
            .iter()
            .any(|gap| gap.shape().contains("TensorLift")),
        "no route refuses the coalesce lift by name: {:?}",
        plain.gaps()
    );
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed.is_capable(),
        "route admits an optional-element tensor and its coalesce: {routed:?}"
    );

    // An optional element over a non-dense inner carrier still has no bridge storage,
    // so the route keeps that tensor family refused by name.
    let mut types = TypeTable::new();
    let optional_text = types.intern(Type::Option(types.primitive(Primitive::String)));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let textual = MirType::semantic(types.intern(Type::Tensor(optional_text, extent)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, textual)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed
            .gaps()
            .iter()
            .any(|gap| gap.shape().contains("device value (tensor)")),
        "the route keeps a non-dense optional element refused: {:?}",
        routed.gaps()
    );

    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let row = types.intern_index(radix_types::IndexExpr::Literal(2));
    let rows = types.intern_index(radix_types::IndexExpr::Tuple(vec![row, row]));
    let matrix = MirType::semantic(types.intern(Type::Tensor(float, rows)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, matrix), local(1, matrix)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
            ],
            matrix,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let plain = classify_with_types(&program, &types);
    assert!(
        plain
            .gaps()
            .iter()
            .any(|gap| gap.shape().contains("TensorMatMul")),
        "no route refuses the matrix product by name: {:?}",
        plain.gaps()
    );
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed.is_capable(),
        "route admits the matrix product: {routed:?}"
    );
}

/// The route admits an explicit integer tensor narrowing (`n / 2 ↦ tensor<i16, [4]>`)
/// as the shared-cell retag the runner defines; without one it stays a named refusal,
/// like every other host-tensor conversion.
#[test]
fn host_tensor_route_admits_explicit_integer_tensor_retags() {
    let mut types = TypeTable::new();
    let narrow = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let wide = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let decimal = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let narrow_tensor = MirType::semantic(types.intern(Type::Tensor(narrow, shape)));
    let wide_tensor = MirType::semantic(types.intern(Type::Tensor(wide, shape)));
    let decimal_tensor = MirType::semantic(types.intern(Type::Tensor(decimal, shape)));
    let route = crate::capability::DeviceRoute::default();

    let retag = |source: MirType, target: MirType| {
        single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, source), local(1, target)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                explicit_conversion(source, target),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                target,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        })
    };

    let program = retag(wide_tensor, narrow_tensor);
    let plain = classify_with_types(&program, &types);
    assert!(
        !plain.is_capable(),
        "no route keeps host-tensor conversions refused: {:?}",
        plain.gaps()
    );
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed.is_capable(),
        "route admits the integer retag: {routed:?}"
    );

    let program = retag(narrow_tensor, decimal_tensor);
    let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        routed
            .gaps()
            .iter()
            .any(|gap| gap.shape().contains("Convert")),
        "the route keeps a decimal retag refused by name: {:?}",
        routed.gaps()
    );
}

#[test]
fn packed_word_conversions_preserve_device_route_guard() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(3));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let word = types.bits(radix_types::BitsWidth::B32);
    let words = MirType::semantic(types.array(word));
    let route = crate::capability::DeviceRoute::default();
    for (source, target) in [(tensor, words), (words, tensor)] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, source), local(1, target)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                explicit_conversion(source, target),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                target,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(routed.is_capable(), "device route: {routed:?}");
        let object = classify_with_types(&program, &types);
        let expected = if source == tensor {
            "runtime call Convert Runtime explicit Tensor->Array"
        } else {
            "runtime call Convert Runtime explicit Array->Tensor"
        };
        assert!(
            object.gaps().iter().any(|gap| gap.shape() == expected),
            "object route must refuse by name: {object:?}"
        );
    }
}

#[test]
fn host_tensor_route_admits_reductions_with_optional_results() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(float, extent)));
    let optional_float = MirType::semantic(types.intern(Type::Option(float)));
    let route = crate::capability::DeviceRoute::default();

    for op in [MirCollectionOp::TensorMax, MirCollectionOp::TensorMin] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor), local(1, optional_float)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Collection(op),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                optional_float,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let routed = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(routed.is_capable(), "route admits {op:?}: {routed:?}");
    }
}

#[test]
fn aggregate_construction_names_gap() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, number)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tensor,
                    ty: number,
                    fields: MirAggregateFields::Ordered(Vec::new()),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "device construction");
}

#[test]
fn object_tensor_refusal_names_the_missing_device_conversion_bridge() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(integer, extent)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(
        verdict.gaps()[0].shape(),
        "device value (tensor): conversion requires the device bridge"
    );
}

#[test]
fn host_tensor_open_data_conversion_is_capable_without_a_device_route() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let shape = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(integer, shape)));
    let valor = ty(&types, Primitive::Value);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor), local(1, valor)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Cast,
                        source_ty: tensor,
                        target_ty: valor,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    return_ty: valor,
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "a tensor participating in supported open-data boxing uses the host bridge: {verdict:?}"
    );
}

#[test]
fn vector_value_and_construction_are_capable() {
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let width = types.intern_index(radix_types::IndexExpr::Literal(3));
    let vector = MirType::semantic(types.intern(Type::Vector(float, width)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, vector)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(MirLocalId(0)),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Vector,
                    ty: vector,
                    fields: MirAggregateFields::Ordered(vec![
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(1.0))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(2.0))),
                        MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(3.0))),
                    ]),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    assert!(classify_with_types(&program, &types).is_capable());
}

#[test]
fn place_projection_names_gap() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, number)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: vec![MirProjection::MatrixCell { row: 0, column: 0 }],
                },
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    ty: number,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "place projection");
}

#[test]
fn closure_callee_is_capable() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, number)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Closure(MirClosureCallee {
                    function: MirFunctionId(0),
                    environment: MirOperand::Constant(MirConstant::Int(0)),
                    environment_id: MirClosureEnvironmentId(0),
                }),
                args: Vec::new(),
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "a captured closure call is inside the subset: {verdict:?}"
    );
}

#[test]
fn device_constant_is_policy_gap() {
    let types = TypeTable::new();
    let float = ty(&types, Primitive::Float);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, float)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::ShapeSize {
                        shape: radix_types::IndexId(0),
                        axis: None,
                    })),
                    ty: float,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "device constant");
    assert_eq!(verdict.gaps()[0].slug(), SLUG_CLIF_POLICY);
}

#[test]
fn bit_operation_names_gap() {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, number)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Binary {
                        op: MirBinOp::BitAnd,
                        lhs: MirOperand::Constant(MirConstant::Int(1)),
                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                    },
                    ty: ty(&types, Primitive::Float),
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "bit operation");
}

#[test]
fn sermo_inbound_cursor_is_capable_when_its_marker_result_is_unused() {
    let mut types = TypeTable::new();
    let element = ty(&types, Primitive::Int);
    let cursor = MirType::semantic(types.intern(Type::Cursor(element.semantic_id())));
    let destination = MirPlace::temp(MirTempId(0));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: cursor,
            span: sample_span(),
        }],
        statements: vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Channel(MirSermoOp::Cursor {
                        frame: radix_hir::DefId(1),
                    }),
                    args: Vec::new(),
                    return_ty: cursor,
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "the inbound loop pulls from the receiver and leaves its cursor marker unused: {verdict:?}"
    );
}

#[test]
fn sermo_inbound_cursor_bound_then_iterated_is_refused() {
    let mut types = TypeTable::new();
    let element = ty(&types, Primitive::Int);
    let cursor = MirType::semantic(types.intern(Type::Cursor(element.semantic_id())));
    let array = MirType::semantic(types.intern(Type::Array(element.semantic_id())));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, cursor)],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: cursor,
                span: sample_span(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: array,
                span: sample_span(),
            },
        ],
        statements: vec![
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Channel(MirSermoOp::Cursor {
                            frame: radix_hir::DefId(1),
                        }),
                        args: Vec::new(),
                        return_ty: cursor,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                        ty: cursor,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Channel(MirSermoOp::DrainCursor),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        return_ty: array,
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict
            .gaps()
            .iter()
            .any(|gap| gap.shape() == "sermo inbound cursor stream"),
        "a bound cursor would reach the eager list drain and must remain refused: {verdict:?}"
    );
}

fn cursor_stream_gaps(stepped: bool) -> Vec<String> {
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let (program, types) = minimal(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, number)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                        callee: radix_hir::DefId(0),
                        stepped,
                    }),
                    args: Vec::new(),
                    return_ty: ty(&types, Primitive::Void),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    classify_with_types(&program, &types)
        .gaps()
        .iter()
        .map(|gap| gap.shape().to_owned())
        .collect()
}

#[test]
fn stepped_cursor_stream_names_gap() {
    assert_eq!(
        cursor_stream_gaps(true),
        ["stepped cursor stream (requires lazy generator suspension)"]
    );
}

#[test]
fn unstepped_cursor_stream_is_capable() {
    assert_eq!(cursor_stream_gaps(false), [] as [String; 0]);
}

#[test]
fn async_cursor_type_reuses_the_list_carrier() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let alternate = types.primitive(Primitive::Void);
    let cursor = MirType::semantic(types.async_cursor(element, alternate));
    let verdict = local_verdict(&types, cursor);
    assert!(verdict.is_capable(), "an async cursor carrier: {verdict:?}");
}

fn local_verdict(types: &TypeTable, local_ty: MirType) -> radix_types::vocabulary::Lowerability {
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, local_ty)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    classify_with_types(&program, types)
}

#[test]
fn none_typed_local_is_capable() {
    let types = TypeTable::new();
    let verdict = local_verdict(&types, ty(&types, Primitive::None));
    assert!(verdict.is_capable(), "the type of null: {verdict:?}");
    let verdict = local_verdict(&types, ty(&types, Primitive::Unknown));
    assert!(verdict.is_capable(), "an unknown value: {verdict:?}");
}

#[test]
fn bounded_text_is_capable_and_bounded_bytes_are_not() {
    let mut types = TypeTable::new();
    let capacity = types.intern_index(radix_types::IndexExpr::Literal(8));
    let text = MirType::semantic(types.bounded_textus(capacity));
    let ascii = MirType::semantic(types.bounded_ascii(capacity));
    for ty in [text, ascii] {
        let verdict = local_verdict(&types, ty);
        assert!(verdict.is_capable(), "a bounded text: {verdict:?}");
    }
    let bytes = MirType::semantic(types.bounded_octeti(capacity));
    let verdict = local_verdict(&types, bytes);
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    assert_eq!(gaps[0].shape(), "byte buffer value");
}

#[test]
fn references_are_values_or_shared_handles() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let read_only = MirType::semantic(types.reference(SemanticMutability::Immutable, number));
    let verdict = local_verdict(&types, read_only);
    assert!(verdict.is_capable(), "a read-only borrow: {verdict:?}");

    let shared = MirType::semantic(types.reference(SemanticMutability::Mutable, list));
    let verdict = local_verdict(&types, shared);
    assert!(verdict.is_capable(), "a mutable list handle: {verdict:?}");

    let scalar = MirType::semantic(types.reference(SemanticMutability::Mutable, number));
    let verdict = local_verdict(&types, scalar);
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    assert_eq!(gaps[0].shape(), "reference value");
}

#[test]
fn nested_mutable_list_reference_is_refused_by_capability() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let inner = types.reference(SemanticMutability::Mutable, list);
    let nested = types.reference(SemanticMutability::Mutable, inner);
    let verdict = local_verdict(&types, MirType::semantic(nested));
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    assert_eq!(gaps[0].shape(), "reference value");

    // A second mutable wrapper must not make a scalar reference admissible either.
    let scalar = types.reference(SemanticMutability::Mutable, number);
    let nested_scalar = types.reference(SemanticMutability::Mutable, scalar);
    let verdict = local_verdict(&types, MirType::semantic(nested_scalar));
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    assert_eq!(gaps[0].shape(), "reference value");
}

#[test]
fn valor_to_struct_collection_extraction_is_admitted_for_native_lowering() {
    let mut types = TypeTable::new();
    let valor = ty(&types, Primitive::Value);
    let genus = MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(42))));
    let program = single_function(FunctionShape {
        params: vec![param(0, valor)],
        locals: vec![local(1, genus)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            explicit_conversion(valor, genus),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            genus,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "valor-to-genus collection extraction: {verdict:?}"
    );
}

/// `sermo` is a builtin frame struct; the classifier recognizes a conversation
/// handle by the `SermoOpen` result type, so the fixture only needs one builtin
/// struct identity to stand in for it.
fn conversation_handle(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.intern(Type::Struct(radix_hir::DefId(1))))
}

/// An applied directional view type (`meus`/`tuus` shape) over the given builtin definition.
fn directional_view(types: &mut TypeTable, def: radix_hir::DefId) -> MirType {
    let base = types.intern(Type::Struct(def));
    let text = types.intern(Type::Primitive(Primitive::String));
    MirType::semantic(types.intern(Type::Applied(base, vec![AppliedArg::Type(text)])))
}

fn runtime_call(
    intrinsic: MirIntrinsic,
    args: Vec<MirOperand>,
    return_ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty,
            },
        },
        span: sample_span(),
    }
}

fn explicit_conversion(source_ty: MirType, target_ty: MirType) -> MirIntrinsic {
    MirIntrinsic::Convert(MirConversion {
        store: None,
        flavor: MirConversionFlavor::Runtime,
        source_ty,
        target_ty,
        params: Vec::new(),
        recovery: None,
        recovery_block: None,
        struct_defaults: Vec::new(),
    })
}

fn conversation_materialization_program(
    handle: MirType,
    target: MirType,
    vacuum: MirType,
) -> MirProgram {
    single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, target)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                explicit_conversion(handle, target),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                target,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    })
}

#[test]
fn sync_scalar_conversation_is_capable() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, number)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
                vacuum,
            ),
            runtime_call(
                explicit_conversion(handle, number),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                number,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "the sync scalar conversation is inside the subset: {verdict:?}"
    );
}

#[test]
fn conversation_void_materialization_is_capable() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let program = conversation_materialization_program(handle, vacuum, vacuum);

    assert_eq!(classify_with_types(&program, &types), Lowerability::Capable);
}

#[test]
fn conversation_release_storage_marker_is_capable_without_an_abi_row() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            vacuum,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    assert_eq!(classify_with_types(&program, &types), Lowerability::Capable);
}

#[test]
fn conversation_instant_materialization_is_capable() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let instant = types.primitive(Primitive::Instant);
    let sized_instant = types.sized_instans(InstansPrecision::Nanos);
    let instant_alias = types.intern(Type::Alias(radix_hir::DefId(22), sized_instant));
    let nested_instant_alias = types.intern(Type::Alias(radix_hir::DefId(23), instant_alias));

    for target in [instant, sized_instant, instant_alias, nested_instant_alias] {
        let target = MirType::semantic(target);
        let program = conversation_materialization_program(handle, target, vacuum);
        assert_eq!(classify_with_types(&program, &types), Lowerability::Capable);
    }
}

#[test]
fn received_frame_is_inside_the_subset() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let frame_type = types.intern(Type::Struct(radix_hir::DefId(9)));
    let frame = MirType::semantic(types.option(frame_type));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, frame)],
        temps: Vec::new(),
        statements: vec![
            // Admitted calls do not mask the unsupported resource-ID operation, and the
            // remaining gap stays in statement order.
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                explicit_conversion(handle, number),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                number,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Receive {
                    frame: radix_hir::DefId(9),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                frame,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::ResourceId),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::String(Symbol(22))),
                ],
                number,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    let gaps = verdict.gaps();
    assert_eq!(gaps.len(), 1, "one gap expected: {gaps:?}");
    assert_eq!(gaps[0].shape(), "runtime call Sermo(ResourceId)");
    assert_eq!(gaps[0].slug(), "clif_runtime_call_not_yet");
}

#[test]
fn the_close_family_is_inside_the_subset() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let bivalens = ty(&types, Primitive::Bool);
    let text = ty(&types, Primitive::String);
    let vacuum = ty(&types, Primitive::Void);
    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, bivalens), local(2, text)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Close),
                vec![receiver.clone()],
                bivalens,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::CloseFailed),
                vec![receiver.clone()],
                bivalens,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::CloseError),
                vec![receiver],
                text,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.gaps().is_empty(),
        "open, close, close-failed and close-error are inside the CLIF subset: {:?}",
        verdict.gaps()
    );
}

#[test]
fn the_outbound_flush_and_finish_family_is_inside_the_subset() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let status = MirType::semantic(types.intern(Type::Enum(radix_hir::DefId(7))));
    // The outbound view carries its frame payload as an applied argument, so the
    // finish admission resolves the receiver through the applied base definition.
    let view = directional_view(&mut types, radix_hir::DefId(2));
    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view), local(2, status)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::SendView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Flush),
                vec![receiver.clone()],
                vacuum,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Finish),
                vec![receiver],
                status,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.gaps().is_empty(),
        "open, view, flush and an outbound finish are inside the CLIF subset: {:?}",
        verdict.gaps()
    );
}

#[test]
fn outbound_send_is_admitted_in_the_channel_subset() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let view = directional_view(&mut types, radix_hir::DefId(2));
    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::SendView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Send),
                vec![receiver, MirOperand::Constant(MirConstant::Int(3))],
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.gaps().is_empty(),
        "outbound send is inside the CLIF subset: {:?}",
        verdict.gaps()
    );
}

#[test]
fn the_inbound_finish_uses_the_shared_finish_capability() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let status = MirType::semantic(types.intern(Type::Enum(radix_hir::DefId(7))));
    // The views share one `Finish` tag; this program only derives the inbound one.
    let view = directional_view(&mut types, radix_hir::DefId(3));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, view), local(2, status)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                handle,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                view,
            ),
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Finish),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                status,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "the inbound view uses the shared finish lowering: {:?}",
        verdict.gaps()
    );
}

#[test]
fn explicit_json_and_value_documents_decode_into_a_struct() {
    let mut types = TypeTable::new();
    let vacuum = ty(&types, Primitive::Void);
    let record = MirType::semantic(types.intern(Type::Struct(radix_types::DefId(7))));
    for (name, source) in [
        ("json", ty(&types, Primitive::Json)),
        ("valor", ty(&types, Primitive::Value)),
    ] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, source), local(1, record)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                explicit_conversion(source, record),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                record,
            )],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = classify_with_types(&program, &types);
        assert!(
            verdict.gaps().is_empty(),
            "a {name} document decoded into a struct is inside the CLIF subset: {:?}",
            verdict.gaps()
        );
    }
}

#[test]
fn conversation_scalar_and_open_data_materializations_are_capable() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let bivalens = ty(&types, Primitive::Bool);
    let float = ty(&types, Primitive::Float);
    let value = ty(&types, Primitive::Value);
    let byte_element = types.intern(Type::Bits(radix_types::BitsWidth::B8));
    let bytes = MirType::semantic(types.intern(Type::Array(byte_element)));
    let texts = MirType::semantic(types.intern(Type::Array(types.primitive(Primitive::String))));
    for (name, target) in [
        ("textus", text),
        ("bivalens", bivalens),
        ("fractus", float),
        ("valor", value),
        ("lista<b8>", bytes),
        ("lista<textus>", texts),
    ] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, handle), local(1, target)],
            temps: Vec::new(),
            statements: vec![
                runtime_call(
                    MirIntrinsic::ChannelOpen,
                    vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                    handle,
                ),
                runtime_call(
                    explicit_conversion(handle, target),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    target,
                ),
            ],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });

        let verdict = classify_with_types(&program, &types);
        assert!(
            verdict.gaps().is_empty(),
            "a {name} materialization is inside the CLIF subset: {:?}",
            verdict.gaps()
        );
    }
}

#[test]
fn mut_union_parameter_is_capable_through_aliases() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let union = types.intern(Type::Union(vec![number, text]));
    let alias = types.intern(Type::Alias(radix_hir::DefId(51), union));
    for ty in [union, alias] {
        let parameter = MirParam {
            local: MirLocalId(0),
            name: None,
            ty: MirType::semantic(ty),
            mode: MirParamMode::MutRef,
            span: Span::default(),
        };
        let program = single_function(FunctionShape {
            params: vec![parameter],
            locals: Vec::new(),
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: self::ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let verdict = classify_with_types(&program, &types);
        assert!(
            verdict.gaps().is_empty(),
            "a `mut` union parameter crosses by address like any other mutable parameter: {:?}",
            verdict.gaps()
        );
    }
}

#[test]
fn b64_u64_bitcasts_and_wide_consumers_are_capable() {
    let mut types = TypeTable::new();
    let bits = MirType::semantic(types.intern(Type::Bits(radix_types::BitsWidth::B64)));
    let unsigned = MirType::semantic(types.intern(Type::SizedNumeric(
        Primitive::Int,
        radix_types::NumericWidth::U64,
    )));
    let text = ty(&types, Primitive::String);
    let vacuum = ty(&types, Primitive::Void);
    let handle = conversation_handle(&mut types);
    let view = directional_view(&mut types, radix_hir::DefId(2));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, view), local(1, handle)],
        temps: vec![
            MirTemp {
                id: MirTempId(0),
                ty: unsigned,
                span: sample_span(),
            },
            MirTemp {
                id: MirTempId(1),
                ty: bits,
                span: sample_span(),
            },
            MirTemp {
                id: MirTempId(2),
                ty: text,
                span: sample_span(),
            },
        ],
        statements: vec![
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ChannelOpen,
                        args: vec![MirOperand::Constant(MirConstant::String(Symbol(21)))],
                        return_ty: handle,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Channel(MirSermoOp::SendView),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                        return_ty: view,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: explicit_conversion(bits, unsigned),
                        args: vec![MirOperand::Constant(MirConstant::UInt(1))],
                        return_ty: unsigned,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(1))),
                    call: MirRuntimeCall {
                        intrinsic: explicit_conversion(unsigned, bits),
                        args: vec![MirOperand::Temp(MirTempId(0))],
                        return_ty: bits,
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(2))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::FormatString {
                            template: Symbol(0),
                        },
                        args: vec![MirOperand::Temp(MirTempId(0))],
                        return_ty: text,
                    },
                },
                span: sample_span(),
            },
            runtime_call(
                MirIntrinsic::Channel(MirSermoOp::Send),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Temp(MirTempId(2)),
                ],
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
        return_ty: unsigned,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = classify_with_types(&program, &types);
    assert!(verdict.gaps().is_empty(), "{:?}", verdict.gaps());
}

#[test]
fn i64_edge_loop_is_lowered() {
    // The guarded i64-edge walk as the MIR lowering emits it: an inclusive
    // admission comparison against an i64::MAX bound, a backward edge, and a
    // counter advance that only runs under the carrier-headroom guard. The
    // walk must lower natively: the guard keeps `counter + stride` inside
    // the i64 local, so the old structural refusal (the endpoint sentinel
    // cannot fit an i64 counter) is obsolete.
    let types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let bivalens = ty(&types, Primitive::Bool);

    let assign = |place, kind, result_ty| MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(0),
                kind,
                ty: result_ty,
                span: sample_span(),
            },
        },
        span: sample_span(),
    };
    let binary = |op, lhs, rhs| MirValueKind::Binary { op, lhs, rhs };

    let index = MirPlace::local(MirLocalId(0));
    let end = MirPlace::local(MirLocalId(1));
    let stride = MirPlace::local(MirLocalId(2));
    let blocks = vec![
        MirBlock {
            id: MirBlockId(0),
            statements: vec![
                assign(
                    index.clone(),
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(
                        9_223_372_036_854_775_800,
                    ))),
                    number,
                ),
                assign(
                    end.clone(),
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(i64::MAX))),
                    number,
                ),
                assign(
                    stride.clone(),
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                    number,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(1)),
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(1),
            statements: vec![assign(
                MirPlace::temp(MirTempId(0)),
                binary(
                    MirBinOp::LtEq,
                    MirOperand::Place(index.clone()),
                    MirOperand::Place(end.clone()),
                ),
                bivalens,
            )],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(0)),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(4),
                },
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(2),
            statements: vec![
                assign(
                    MirPlace::temp(MirTempId(1)),
                    binary(
                        MirBinOp::Sub,
                        MirOperand::Constant(MirConstant::Int(i64::MAX)),
                        MirOperand::Place(stride.clone()),
                    ),
                    number,
                ),
                assign(
                    MirPlace::temp(MirTempId(2)),
                    binary(
                        MirBinOp::LtEq,
                        MirOperand::Place(index.clone()),
                        MirOperand::Temp(MirTempId(1)),
                    ),
                    bivalens,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: MirOperand::Temp(MirTempId(2)),
                    then_block: MirBlockId(3),
                    else_block: MirBlockId(4),
                },
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(3),
            statements: vec![
                assign(
                    MirPlace::temp(MirTempId(3)),
                    binary(
                        MirBinOp::Add,
                        MirOperand::Place(index.clone()),
                        MirOperand::Place(stride.clone()),
                    ),
                    number,
                ),
                assign(
                    index.clone(),
                    MirValueKind::Operand(MirOperand::Temp(MirTempId(3))),
                    number,
                ),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(1)),
                span: sample_span(),
            },
            span: sample_span(),
        },
        MirBlock {
            id: MirBlockId(4),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: sample_span(),
            },
            span: sample_span(),
        },
    ];
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![local(0, number), local(1, number), local(2, number)],
            temps: vec![
                MirTemp {
                    id: MirTempId(0),
                    ty: bivalens,
                    span: sample_span(),
                },
                MirTemp {
                    id: MirTempId(1),
                    ty: number,
                    span: sample_span(),
                },
                MirTemp {
                    id: MirTempId(2),
                    ty: bivalens,
                    span: sample_span(),
                },
                MirTemp {
                    id: MirTempId(3),
                    ty: number,
                    span: sample_span(),
                },
            ],
            blocks,
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: sample_span(),
        }],
    };

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.gaps().is_empty(),
        "the guarded edge walk is capable: {:?}",
        verdict.gaps()
    );

    let interner = Interner::new();
    crate::emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &crate::StructMeta::default(),
    )
    .expect("the guarded i64-edge loop lowers natively");
}

#[test]
fn host_decimal_tensor_route_admits_element_access() {
    // A stored d64 cell is its i64 mantissa (the device transport's own
    // identification), so a decimal-element tensor is a bridge tensor the
    // same way the integer widths are; the store policy lives at the cell
    // sites. The object route keeps refusing the tensor family itself.
    let mut types = TypeTable::new();
    let decimal = types.sized_numeric(Primitive::Int, NumericWidth::D64);
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
    let tensor = MirType::semantic(types.intern(Type::Tensor(decimal, extent)));
    let index_list = MirType::semantic(types.array(integer));
    let element = MirType::semantic(decimal);
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, tensor),
            local(1, index_list),
            local(2, element),
            local(3, ty(&types, Primitive::Int)),
        ],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                tensor,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                element,
            ),
            runtime_call(
                MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    MirOperand::Place(MirPlace::local(MirLocalId(2))),
                ],
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object_verdict = classify_with_types(&program, &types);
    assert_eq!(
        object_verdict.gaps()[0].shape(),
        "device value (tensor): conversion requires the device bridge",
        "the primary object refusal should name the tensor family and missing bridge"
    );

    let route = crate::capability::DeviceRoute::default();
    let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(
        verdict.is_capable(),
        "decimal tensor bridge shapes: {verdict:?}"
    );
}

#[test]
fn clif_admits_a_ledger_of_supported_key_and_value_types() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let ledger = MirType::semantic(types.ledger(text, number));
    let program = single_function(FunctionShape {
        params: vec![param(0, ledger)],
        locals: Vec::new(),
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let verdict = classify_with_types(&program, &types);
    assert!(
        verdict.is_capable(),
        "supported ledger should lower: {verdict:?}"
    );
}

#[test]
fn record_tensor_is_admitted_only_under_the_device_route() {
    let mut types = TypeTable::new();
    let record = types.intern(Type::Struct(radix_hir::DefId(42)));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(record, extent)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let route = crate::capability::DeviceRoute::default();
    let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(verdict.is_capable(), "record tensor bridge: {verdict:?}");
    assert_eq!(
        crate::lower::record_tensor_kind_code(&types, record),
        Some(crate::abi::device::TENSOR_KIND_RECORD)
    );
    let object = classify_with_types(&program, &types);
    assert_eq!(
        object.gaps()[0].shape(),
        "device value (tensor): conversion requires the device bridge"
    );
}

#[test]
fn trapping_f32_tensor_bridge_admits_f32_backing_without_raw_dense_byte_alias() {
    let mut types = TypeTable::new();
    let trapping_f32 = types.intern(Type::PolicyFloat(
        radix_types::FloatPolicy::Trapping,
        NumericWidth::F32,
    ));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(2));
    let tensor = MirType::semantic(types.intern(Type::Tensor(trapping_f32, extent)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let route = crate::capability::DeviceRoute::default();
    let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(verdict.is_capable(), "trapping<f32> bridge: {verdict:?}");
    assert_eq!(
        crate::lower::tensor_kind_code(&types, trapping_f32),
        Some(crate::abi::device::DENSE_KIND_F32)
    );
    assert_eq!(crate::lower::dense_kind_code(&types, trapping_f32), None);
}

#[test]
fn half_float_tensor_bridge_admits_boxed_cells_without_claiming_a_dense_byte_layout() {
    for (width, expected_code) in [
        (NumericWidth::F16, crate::abi::device::TENSOR_KIND_F16),
        (NumericWidth::BF16, crate::abi::device::TENSOR_KIND_BF16),
    ] {
        let mut types = TypeTable::new();
        let half = types.sized_numeric(Primitive::Float, width);
        let extent = types.intern_index(radix_types::IndexExpr::Literal(4));
        let tensor = MirType::semantic(types.intern(Type::Tensor(half, extent)));
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, tensor)],
            temps: Vec::new(),
            statements: Vec::new(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: ty(&types, Primitive::Void),
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let route = crate::capability::DeviceRoute::default();
        let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(verdict.is_capable(), "{width:?} bridge: {verdict:?}");
        assert_eq!(
            crate::lower::tensor_kind_code(&types, half),
            Some(expected_code)
        );
        assert_eq!(crate::lower::dense_kind_code(&types, half), None);
        let object = classify_with_types(&program, &types);
        assert_eq!(
            object.gaps()[0].shape(),
            "device value (tensor): conversion requires the device bridge"
        );
    }
}

#[test]
fn packed_integer_kind_rejects_all_out_of_range_widths() {
    use crate::abi::device::{
        PACKED_FLOAT_KIND_BASE, PACKED_KIND_BASE, packed_float_kind_of, packed_kind_code,
        packed_kind_of,
    };

    for signed in [false, true] {
        for bits in 64..=u8::MAX {
            assert_eq!(
                packed_kind_code(bits, signed),
                None,
                "bits={bits}, signed={signed}"
            );
        }
    }
    // Float payloads must never decode as packed integers, including the largest
    // accepted signed integer code immediately below the float namespace.
    for code in (PACKED_KIND_BASE + 128)..=(PACKED_FLOAT_KIND_BASE + 2048) {
        assert_eq!(packed_kind_of(code), None, "code={code}");
    }
    assert_eq!(packed_float_kind_of(PACKED_KIND_BASE + 127), None);
}

#[test]
fn packed_tensor_elements_carry_width_and_signedness_outside_the_sparse_codes() {
    // The packed codes never collide with a sparse kind, the decode refuses the width-0 gap,
    // and the admitted widths round-trip exactly as `non_native_int_width` admits them.
    for sparse in 0..=crate::abi::device::TENSOR_KIND_F16 {
        assert_eq!(crate::abi::device::packed_kind_of(sparse), None);
    }
    assert_eq!(crate::abi::device::packed_kind_code(0, false), None);
    assert_eq!(crate::abi::device::packed_kind_code(1, true), None);
    assert_eq!(
        crate::abi::device::packed_kind_of(crate::abi::device::PACKED_KIND_BASE + 3),
        None
    );
    assert_eq!(crate::abi::device::packed_kind_of(i64::MIN), None);
    assert_eq!(crate::abi::device::packed_kind_code(64, false), None);
    assert_eq!(crate::abi::device::packed_kind_code(64, true), None);
    for bits in 1_u8..=63 {
        let unsigned = crate::abi::device::packed_kind_code(bits, false).expect("u admitted");
        assert_eq!(
            crate::abi::device::packed_kind_of(unsigned),
            Some((bits, false))
        );
        assert!(unsigned > crate::abi::device::TENSOR_KIND_F16);
        if bits >= 2 {
            let signed = crate::abi::device::packed_kind_code(bits, true).expect("i admitted");
            assert_eq!(
                crate::abi::device::packed_kind_of(signed),
                Some((bits, true))
            );
            assert_ne!(signed, unsigned);
            assert!(signed > crate::abi::device::TENSOR_KIND_F16);
        }
    }
    // Verify the entire integer kind namespace, including holes and the adjacent float
    // namespace, rather than only checking the codes produced by the encoder.
    for code in 0..=crate::abi::device::PACKED_FLOAT_KIND_BASE {
        let decoded = crate::abi::device::packed_kind_of(code);
        if let Some((bits, signed)) = decoded {
            assert_eq!(
                crate::abi::device::packed_kind_code(bits, signed),
                Some(code)
            );
            assert_eq!(crate::abi::device::packed_float_kind_of(code), None);
        } else {
            assert!(
                code < crate::abi::device::PACKED_KIND_BASE + 2
                    || code == crate::abi::device::PACKED_KIND_BASE + 3
                    || code > crate::abi::device::PACKED_KIND_BASE + 127
            );
        }
    }
    assert_eq!(crate::abi::device::packed_kind_of(i64::MAX), None);
    // Every sparse code keeps its old spelling: packed admission adds no member to the table.
    assert_eq!(crate::abi::device::DENSE_KIND_F32, 0);
    assert_eq!(crate::abi::device::TENSOR_KIND_F16, 15);

    // A packed element is admitted as a device value under its packed code and refused on
    // the object route, and the code derivation follows the element type.
    let mut types = TypeTable::new();
    let packed = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(4));
    let extent = types.intern_index(radix_types::IndexExpr::Literal(8));
    let tensor = MirType::semantic(types.intern(Type::Tensor(packed, extent)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, tensor)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let route = crate::capability::DeviceRoute::default();
    let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
    assert!(verdict.is_capable(), "packed tensor bridge: {verdict:?}");
    let code = crate::lower::packed_tensor_kind_code(&types, packed);
    assert_eq!(
        code,
        Some(crate::abi::device::packed_kind_code(4, false).unwrap())
    );
    assert_eq!(crate::lower::tensor_kind_code(&types, packed), None);
    assert_eq!(crate::lower::dense_kind_code(&types, packed), None);
    assert_eq!(
        crate::lower::rep_of(&types, MirType::semantic(packed)),
        Ok(crate::lower::Rep::Int)
    );
    let packed_tensor_ty = types.intern(Type::Tensor(packed, extent));
    let tensor_rep = crate::lower::rep_of(&types, MirType::semantic(packed_tensor_ty));
    assert_eq!(tensor_rep, Ok(crate::lower::Rep::Tensor));
    let object = classify_with_types(&program, &types);
    assert_eq!(
        object.gaps()[0].shape(),
        "device value (tensor): conversion requires the device bridge"
    );
}

#[test]
fn ledger_types_share_map_capabilities_in_parameters_and_nested_values() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let ledger = types.intern(Type::Ledger(text, number));
    let optional = types.intern(Type::Option(ledger));
    let list = types.array(ledger);
    let reference = types.intern(Type::Ref(SemanticMutability::Mutable, ledger));
    let program = single_function(FunctionShape {
        params: vec![param(0, MirType::semantic(ledger))],
        locals: vec![
            local(1, MirType::semantic(optional)),
            local(2, MirType::semantic(list)),
            local(3, MirType::semantic(reference)),
        ],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
            MirLocalId(0),
        )))),
        return_ty: MirType::semantic(ledger),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = classify_with_types(&program, &types);
    assert!(verdict.is_capable(), "{verdict:?}");
}

#[test]
fn only_unique_synchronous_acyclic_literal_yields_can_be_materialized_eagerly() {
    use crate::capability::finite_pure_generator_source;
    let types = TypeTable::new();
    let source = radix_hir::DefId(90_005);
    let number = ty(&types, Primitive::Int);
    let vacuum = ty(&types, Primitive::Void);
    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Suspend,
                    args: vec![MirOperand::Constant(MirConstant::Int(7))],
                    return_ty: vacuum,
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: number,
        error_ty: None,
        is_async: false,
        is_generator: true,
    });
    program.functions[0].source = Some(source);
    assert!(finite_pure_generator_source(&program, source));
    let mut other = program.functions[0].clone();
    other.id = MirFunctionId(1);
    program.functions.push(other);
    assert!(!finite_pure_generator_source(&program, source));
    program.functions.pop();
    program.functions[0].is_async = true;
    assert!(!finite_pure_generator_source(&program, source));
    program.functions[0].is_async = false;
    program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Goto(MirBlockId(0));
    assert!(!finite_pure_generator_source(&program, source));
    program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    if let MirStatementKind::RuntimeCall { call, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    {
        call.intrinsic = MirIntrinsic::Panic;
    }
    assert!(!finite_pure_generator_source(&program, source));
}

#[test]
fn matrix_values_construction_and_literal_cells_are_host_capable() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let rows = types.intern_index(radix_types::IndexExpr::Literal(2));
    let columns = types.intern_index(radix_types::IndexExpr::Literal(3));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![rows, columns]));
    let matrix = MirType::semantic(types.intern(Type::Matrix(number.semantic_id(), shape)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, matrix), local(1, number)],
        temps: Vec::new(),
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(MirLocalId(0)),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Matrix,
                        ty: matrix,
                        fields: MirAggregateFields::Ordered(
                            (0..6)
                                .map(|n| {
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Int(n),
                                    ))
                                })
                                .collect(),
                        ),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![MirProjection::MatrixCell { row: 1, column: 2 }],
                        })),
                        ty: number,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    assert!(classify_with_types(&program, &types).is_capable());
}

#[test]
fn matrix_with_non_literal_shape_keeps_a_named_gap() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let not_a_shape = types.intern_index(radix_types::IndexExpr::Literal(2));
    let matrix = MirType::semantic(types.intern(Type::Matrix(number.semantic_id(), not_a_shape)));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, matrix)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps()[0].shape(), "matrix non-literal shape");
}

#[test]
fn host_lane_launch_is_capable_with_its_body_reachable() {
    let types = TypeTable::new();
    let vacuum = ty(&types, Primitive::Void);
    let mut program = single_function(FunctionShape {
        params: vec![],
        locals: vec![],
        temps: vec![],
        statements: vec![runtime_call(
            MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                body: MirFunctionId(1),
                captures: vec![],
                min_parallel_lanes: 2,
            }),
            vec![MirOperand::Constant(MirConstant::Int(3))],
            vacuum,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut body = program.functions[0].clone();
    body.id = MirFunctionId(1);
    if let MirStatementKind::RuntimeCall { call, .. } = &mut body.blocks[0].statements[0].kind
        && let MirIntrinsic::HostLaneLaunch(launch) = &mut call.intrinsic
    {
        launch.body = MirFunctionId(2);
    } else {
        panic!("expected host lane launch");
    }
    let mut nested_body = body.clone();
    nested_body.id = MirFunctionId(2);
    nested_body.blocks[0].statements.clear();
    let mut unrelated = nested_body.clone();
    unrelated.id = MirFunctionId(3);
    program.functions.extend([body, nested_body, unrelated]);
    let reachable = crate::capability::reachable_from(&program, Some(MirFunctionId(0)));
    assert!(reachable.contains(&MirFunctionId(1)));
    assert!(reachable.contains(&MirFunctionId(2)));
    assert!(!reachable.contains(&MirFunctionId(3)));
    let verdict = classify_with_types(&program, &types);
    assert!(verdict.is_capable(), "{verdict:?}");
}

#[test]
fn reachable_from_with_device_skips_dispatch_target_bodies_but_keeps_prelaunch_and_host_calls() {
    use radix_mir::{MirCallee, MirKernelShaderStage, MirValidationContext, ValidatedMir};

    let types = TypeTable::new();
    let void_ty = ty(&types, Primitive::Void);
    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: Vec::new(),
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(None),
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let mut kernel_entry = program.functions[0].clone();
    kernel_entry.id = MirFunctionId(1);
    kernel_entry.shader_stage = Some(MirKernelShaderStage::Compute);
    kernel_entry.blocks[0].statements = vec![MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(2)),
            args: Vec::new(),
        },
        span: sample_span(),
    }];

    let mut device_helper = kernel_entry.clone();
    device_helper.id = MirFunctionId(2);
    device_helper.blocks[0].statements.clear();

    let mut prelaunch = program.functions[0].clone();
    prelaunch.id = MirFunctionId(3);
    prelaunch.blocks[0].statements.clear();

    program
        .functions
        .extend([kernel_entry, device_helper, prelaunch]);

    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(1));
    route
        .prelaunch_checks
        .insert(MirFunctionId(1), MirFunctionId(3));

    let reachable = crate::capability::reachable_from_with_device(
        &program,
        Some(MirFunctionId(0)),
        Some(&route),
    );
    assert!(reachable.contains(&MirFunctionId(0)));
    assert!(reachable.contains(&MirFunctionId(1)));
    assert!(reachable.contains(&MirFunctionId(3)));
    assert!(!reachable.contains(&MirFunctionId(2)));

    let mut host_calls_helper = program.clone();
    host_calls_helper.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(2)),
                args: Vec::new(),
            },
            span: sample_span(),
        });

    let validated = ValidatedMir::new(program, MirValidationContext::new(&types))
        .expect("valid device-dispatched MIR");
    let interner = Interner::new();
    let verdict = crate::capability::classify_clif_reachable(
        &validated,
        Some(MirFunctionId(0)),
        &interner,
        Some(&route),
    );
    assert!(verdict.is_capable(), "{verdict:?}");

    // A direct host call to the unadmitted helper kernel must still be rejected.
    let validated_bad = ValidatedMir::new(host_calls_helper, MirValidationContext::new(&types))
        .expect("valid host-call MIR");
    let bad_verdict = crate::capability::classify_clif_reachable(
        &validated_bad,
        Some(MirFunctionId(0)),
        &interner,
        Some(&route),
    );
    assert!(!bad_verdict.is_capable());
}

#[path = "capability_elementary_math_test.rs"]
mod capability_elementary_math_test;

#[path = "capability_complex_tensor_test.rs"]
mod complex_tensor_test;

#[test]
fn rational_identity_has_named_clif_refusal() {
    let mut types = TypeTable::new();
    let rational = MirType::semantic(types.rational());
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, rational)],
        temps: Vec::new(),
        statements: Vec::new(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = classify_with_types(&program, &types);
    assert_eq!(verdict.gaps().len(), 1);
    assert_eq!(verdict.gaps()[0].shape(), "rational type");
}

#[test]
fn shared_reachability_matches_clif_on_equivalent_inputs_and_records_conservative_superset() {
    use radix_hir::DefId;
    use radix_mir::{
        ArtifactRoots, MirCallee, MirClosureValue, MirCursorStream, MirHostLaneCaptureMode,
        MirHostLaneLaunch, MirIntrinsic, MirRuntimeCall, MirValue, MirValueId, MirValueKind,
        ReachabilityReason, program_reachability,
    };
    use std::collections::BTreeSet;

    let types = TypeTable::new();
    let void_ty = ty(&types, Primitive::Void);
    let span = sample_span();
    let make_fn = |id: u32, source: Option<u32>, statements: Vec<MirStatement>| MirFunction {
        id: MirFunctionId(id),
        source: source.map(DefId),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    // Equivalent fixture: direct call, cycle (1 <-> 2), Definition call, function constant,
    // HostLaneLaunch, CursorStream, and uncalled private helper (6).
    let program = MirProgram {
        functions: vec![
            make_fn(
                0,
                None,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: None,
                            callee: MirCallee::Function(MirFunctionId(1)),
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::Call {
                            destination: None,
                            callee: MirCallee::Definition {
                                source: DefId(300),
                                type_args: Vec::new(),
                            },
                            args: Vec::new(),
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                                    body: MirFunctionId(4),
                                    captures: vec![MirHostLaneCaptureMode::Owned],
                                    min_parallel_lanes: 1,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::Function(
                                    MirFunctionId(5),
                                ))],
                                return_ty: void_ty,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                                    callee: DefId(301),
                                    stepped: false,
                                }),
                                args: Vec::new(),
                                return_ty: void_ty,
                            },
                        },
                        span,
                    },
                ],
            ),
            make_fn(
                1,
                Some(101),
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(2)),
                        args: Vec::new(),
                    },
                    span,
                }],
            ),
            make_fn(
                2,
                Some(102),
                vec![MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: Vec::new(),
                    },
                    span,
                }],
            ),
            make_fn(3, Some(300), Vec::new()),
            make_fn(4, Some(304), Vec::new()),
            make_fn(5, Some(305), Vec::new()),
            make_fn(6, Some(306), Vec::new()), // uncalled private helper
            make_fn(7, Some(301), Vec::new()),
        ],
    };

    let clif_set: BTreeSet<MirFunctionId> =
        crate::capability::reachable_from(&program, Some(MirFunctionId(0)))
            .into_iter()
            .collect();
    let shared = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    let shared_set: BTreeSet<MirFunctionId> = shared.reachable_ids().collect();
    assert_eq!(shared_set, clif_set);
    assert!(!shared.is_reachable(MirFunctionId(6)));
    assert_eq!(
        shared.reason(MirFunctionId(7)),
        Some(ReachabilityReason::CursorStream {
            caller: MirFunctionId(0),
            callee: DefId(301),
        })
    );

    // Multi-entry parity: SelectedTests matches reachable_from_entries_with_device.
    let clif_multi: BTreeSet<MirFunctionId> =
        crate::capability::reachable_from_entries_with_device(
            &program,
            &[MirFunctionId(1), MirFunctionId(3)],
            None,
        )
        .into_iter()
        .collect();
    let shared_multi: BTreeSet<MirFunctionId> = program_reachability(
        &program,
        &ArtifactRoots::selected_tests([MirFunctionId(1), MirFunctionId(3)]),
    )
    .reachable_ids()
    .collect();
    assert_eq!(shared_multi, clif_multi);

    // Conservative difference: CLIF's DirectCallees omits MirValueKind::Closure bodies and keeps
    // only the last specialization per DefId, whereas program_reachability retains both.
    let mut conservative_program = program;
    conservative_program
        .functions
        .push(make_fn(8, Some(300), Vec::new()));
    conservative_program
        .functions
        .push(make_fn(9, Some(309), Vec::new()));
    conservative_program.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Closure(MirClosureValue {
                        function: MirFunctionId(9),
                        environment: MirOperand::Constant(MirConstant::Unit),
                        environment_id: radix_mir::MirClosureEnvironmentId(0),
                    }),
                    ty: void_ty,
                    span,
                },
            },
            span,
        });
    let clif_conservative: BTreeSet<MirFunctionId> =
        crate::capability::reachable_from(&conservative_program, Some(MirFunctionId(0)))
            .into_iter()
            .collect();
    let shared_conservative: BTreeSet<MirFunctionId> = program_reachability(
        &conservative_program,
        &ArtifactRoots::executable([MirFunctionId(0)]),
    )
    .reachable_ids()
    .collect();
    assert!(clif_conservative.is_subset(&shared_conservative));
    // CLIF keeps only the last DefId(300) (fn 8) and omits closure fn 9; shared keeps 3, 8, 9.
    assert!(!clif_conservative.contains(&MirFunctionId(3)));
    assert!(!clif_conservative.contains(&MirFunctionId(9)));
    assert!(shared_conservative.contains(&MirFunctionId(3)));
    assert!(shared_conservative.contains(&MirFunctionId(8)));
    assert!(shared_conservative.contains(&MirFunctionId(9)));
}
