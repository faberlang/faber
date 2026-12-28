//! Companion unit tests for `device/safe.rs`: reduction/scan helper discovery, cross-function
//! scope isolation, tensor-entry policy, constant-text throw channels, and place projection rules.

use super::{
    SHAPE_DEVICE_MULTI_BLOCK_CFG, SHAPE_DEVICE_PLACE_PROJECTION, SHAPE_FAILABLE_DEVICE_FN,
    SHAPE_GENUS_LOCAL_NESTED, SHAPE_GENUS_PARAM, SHAPE_KERNEL_HOST_TENSOR_STORAGE,
    SHAPE_KERNEL_SPARSE_STORAGE, SHAPE_RETURN_ERROR_DEVICE_TERMINATOR, classify_device_safe,
    classify_device_safe_for_target_entry, reduction_term_functions,
};
use crate::device::{MirDeviceContext, MirDeviceRole};
use crate::validate::ValidatedMir;
use crate::{
    Lowerability, MirBlock, MirBlockId, MirConstant, MirDeviceViewLayout, MirFilumForm,
    MirFilumGroupKey, MirFilumGroupOp, MirFilumReduceOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirLayoutKind, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace,
    MirPlaceBase, MirProgram, MirProjection, MirReduceOp, MirRuntimeCall, MirScalarLayout,
    MirScanGroupAxis, MirScanGroupOp, MirScanOp, MirScanTotal, MirStatement, MirStatementKind,
    MirTensorLocusLayout, MirTensorStorageLayout, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn span() -> Span {
    Span::default()
}

fn vacuum_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Void))
}

fn f32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn i64_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64))
}

fn i32_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32))
}

fn text_ty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::String))
}

fn gap_shapes(result: Lowerability) -> Vec<String> {
    match result {
        Lowerability::Capable => Vec::new(),
        Lowerability::Rejected(gaps) => {
            gaps.into_iter().map(|gap| gap.shape().to_owned()).collect()
        }
    }
}

fn empty_void_function(id: MirFunctionId, return_ty: MirType) -> MirFunction {
    MirFunction {
        id,
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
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
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    }
}

fn kernel_context(ids: impl IntoIterator<Item = MirFunctionId>) -> MirDeviceContext {
    MirDeviceContext {
        by_function_id: FxHashMap::from_iter(ids.into_iter().map(|id| (id, MirDeviceRole::Kernel))),
        ..MirDeviceContext::default()
    }
}

#[test]
fn reduction_term_functions_discovers_filum_reduce_and_scan_helpers() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let i32_t = i32_ty(&mut types);

    let term_fn = MirFunctionId(10);
    let key_fn_a = MirFunctionId(11);
    let key_fn_b = MirFunctionId(12);
    let scan_term_fn = MirFunctionId(20);
    let scan_axis_fn = MirFunctionId(21);

    let filum_call = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: MirReduceOp::Sum,
                    form: MirFilumForm::Grid,
                    filum_binder: None,
                    term_binder: MirLocalId(0),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 32,
                    term_body: Vec::new(),
                    term_captures: Some(1),
                    term_result: MirLocalId(0),
                    term_ty: f32_t,
                    group: Some(MirFilumGroupOp {
                        dimensions: vec![4, 4],
                        result_element_ty: f32_t,
                        keys: vec![
                            MirFilumGroupKey {
                                captures: 1,
                                key_ty: i32_t,
                            },
                            MirFilumGroupKey {
                                captures: 0,
                                key_ty: i32_t,
                            },
                        ],
                    }),
                }),
                args: vec![
                    MirOperand::Constant(MirConstant::Int(0)), // source
                    MirOperand::Constant(MirConstant::Int(1)), // term capture
                    MirOperand::Constant(MirConstant::Function(term_fn)), // term helper
                    MirOperand::Constant(MirConstant::Int(2)), // key 0 capture
                    MirOperand::Constant(MirConstant::Function(key_fn_a)), // key 0 helper
                    MirOperand::Constant(MirConstant::Function(key_fn_b)), // key 1 helper (0 captures)
                ],
                return_ty: f32_t,
            },
        },
        span: span(),
    };

    let scan_call = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Scan(MirScanOp {
                    ordered: false,
                    op: MirReduceOp::Sum,
                    total: MirScanTotal::Inclusive,
                    reverse: false,
                    rank: 1,
                    term_ty: f32_t,
                    result_element_ty: f32_t,
                    term_captures: 1,
                    group: Some(MirScanGroupOp {
                        axes: vec![MirScanGroupAxis {
                            min: 0,
                            extent: 4,
                            key_ty: i32_t,
                            captures: 1,
                        }],
                    }),
                }),
                args: vec![
                    MirOperand::Constant(MirConstant::Int(0)), // source
                    MirOperand::Constant(MirConstant::Int(9)), // term capture
                    MirOperand::Constant(MirConstant::Function(scan_term_fn)), // scan term helper
                    MirOperand::Constant(MirConstant::Int(7)), // axis 0 capture
                    MirOperand::Constant(MirConstant::Function(scan_axis_fn)), // axis 0 helper
                ],
                return_ty: f32_t,
            },
        },
        span: span(),
    };

    let mut host = empty_void_function(MirFunctionId(0), void_t);
    host.blocks[0].statements = vec![filum_call, scan_call];

    let program = MirProgram {
        functions: vec![host],
    };

    let discovered = reduction_term_functions(&program);
    assert!(discovered.contains(&term_fn));
    assert!(discovered.contains(&key_fn_a));
    assert!(discovered.contains(&key_fn_b));
    assert!(discovered.contains(&scan_term_fn));
    assert!(discovered.contains(&scan_axis_fn));
    assert_eq!(discovered.len(), 5);
}

#[test]
fn reduction_term_functions_ignores_overflowing_or_truncated_group_counts() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let i32_t = i32_ty(&mut types);

    let overflow_call = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: MirReduceOp::Sum,
                    form: MirFilumForm::Grid,
                    filum_binder: None,
                    term_binder: MirLocalId(0),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 32,
                    term_body: Vec::new(),
                    term_captures: Some(0),
                    term_result: MirLocalId(0),
                    term_ty: f32_t,
                    group: Some(MirFilumGroupOp {
                        dimensions: vec![4],
                        result_element_ty: f32_t,
                        keys: vec![MirFilumGroupKey {
                            captures: u32::MAX,
                            key_ty: i32_t,
                        }],
                    }),
                }),
                args: vec![MirOperand::Constant(MirConstant::Function(MirFunctionId(
                    99,
                )))],
                return_ty: f32_t,
            },
        },
        span: span(),
    };

    let mut host = empty_void_function(MirFunctionId(0), void_t);
    host.blocks[0].statements = vec![overflow_call];
    let program = MirProgram {
        functions: vec![host],
    };

    assert!(reduction_term_functions(&program).is_empty());
}

#[test]
fn lane_form_allowances_never_leak_into_following_unstructured_device_function() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let i64_t = i64_ty(&mut types);
    let len = types.intern_index(IndexExpr::Literal(4));
    let tensor_f32_id = types.intern(Type::Tensor(f32_t.semantic_id(), len));
    let tensor_f32_t = MirType::semantic(tensor_f32_id);

    // Function 0: Lane-form device function where i64 local is admitted.
    let lane_fn = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_f32_t,
            mode: MirParamMode::Lane,
            span: span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: i64_t,
            mutable: false,
            span: span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                        ty: i64_t,
                        span: span(),
                    },
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: void_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    // Function 1: Unselected host function with an unsupported text local (must be skipped).
    let text_t = text_ty(&mut types);
    let mut host_fn = empty_void_function(MirFunctionId(1), void_t);
    host_fn.locals.push(MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: text_t,
        mutable: false,
        span: span(),
    });

    // Function 2: Non-lane, non-single-lane device function with an irreducible multi-block CFG
    // and an i64 parameter — neither lane_form nor structured_cfg from Function 0 may leak here.
    let unstructured_fn = MirFunction {
        id: MirFunctionId(2),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: f32_t,
                mode: MirParamMode::Owned,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: i64_t,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![
            MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(1),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Branch {
                        condition: MirOperand::Constant(MirConstant::Bool(true)),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(2),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Goto(MirBlockId(1)),
                    span: span(),
                },
                span: span(),
            },
            MirBlock {
                id: MirBlockId(3),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                        MirLocalId(0),
                    )))),
                    span: span(),
                },
                span: span(),
            },
        ],
        return_ty: f32_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![lane_fn, host_fn, unstructured_fn],
    };
    let mut validation = MirValidationContext::new(&types);
    validation.layouts.set_type_layout(
        tensor_f32_id,
        MirLayoutKind::DeviceView(MirDeviceViewLayout::device_handle_row_major(
            MirScalarLayout::F32,
            1,
        )),
    );

    let device = kernel_context([MirFunctionId(0), MirFunctionId(2)]);
    let validated = ValidatedMir::new(program, validation).expect("valid MIR");
    let shapes = gap_shapes(classify_device_safe(&validated, &device));

    assert!(
        shapes.iter().any(|s| s == SHAPE_DEVICE_MULTI_BLOCK_CFG),
        "expected unstructured multi-block gap, got {shapes:?}"
    );
    assert!(
        shapes.iter().any(|s| s == "kernel scalar layout i64"),
        "expected i64 refusal in unstructured device fn, got {shapes:?}"
    );
    assert!(
        !shapes.iter().any(|s| s.contains("Textus")),
        "unselected host function must not produce gaps: {shapes:?}"
    );
}

#[test]
fn target_entry_policy_admits_host_owned_view_but_always_refuses_sparse() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let len = types.intern_index(IndexExpr::Literal(4));
    let host_tensor_id = types.intern(Type::Tensor(f32_t.semantic_id(), len));
    let host_tensor_t = MirType::semantic(host_tensor_id);

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: host_tensor_t,
            mode: MirParamMode::Owned,
            span: span(),
        }],
        locals: Vec::new(),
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
        return_ty: void_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![func],
    };
    let device = kernel_context([MirFunctionId(0)]);

    // 1. Host-owned dense tensor view: refused by strict gate, admitted by target-entry gate.
    let validation_host = MirValidationContext::new(&types);
    let validated_host = ValidatedMir::new(program.clone(), validation_host).expect("valid MIR");
    let strict_shapes = gap_shapes(classify_device_safe(&validated_host, &device));
    assert!(
        strict_shapes
            .iter()
            .any(|s| s == SHAPE_KERNEL_HOST_TENSOR_STORAGE),
        "strict gate must refuse host-owned tensor view, got {strict_shapes:?}"
    );
    assert_eq!(
        classify_device_safe_for_target_entry(&validated_host, &device),
        Lowerability::Capable
    );

    // 2. Sparse storage: refused by BOTH strict and target-entry gates.
    let mut validation_sparse = MirValidationContext::new(&types);
    let mut sparse_view = MirDeviceViewLayout::device_handle_row_major(MirScalarLayout::F32, 1);
    sparse_view.storage = MirTensorStorageLayout::Sparse;
    sparse_view.locus = MirTensorLocusLayout::Host;
    validation_sparse
        .layouts
        .set_type_layout(host_tensor_id, MirLayoutKind::DeviceView(sparse_view));
    let validated_sparse = ValidatedMir::new(program, validation_sparse).expect("valid MIR");
    assert!(
        gap_shapes(classify_device_safe(&validated_sparse, &device))
            .iter()
            .any(|s| s == SHAPE_KERNEL_SPARSE_STORAGE)
    );
    assert!(
        gap_shapes(classify_device_safe_for_target_entry(
            &validated_sparse,
            &device
        ))
        .iter()
        .any(|s| s == SHAPE_KERNEL_SPARSE_STORAGE)
    );
}

#[test]
fn failable_device_function_distinguishes_constant_text_channel_from_disallowed_error() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let text_t = text_ty(&mut types);
    let i64_t = i64_ty(&mut types);

    // Text-error function with no throws -> ThrowChannel::ConstantText { slots: [] } -> Capable.
    let mut text_error_fn = empty_void_function(MirFunctionId(0), void_t);
    text_error_fn.error_ty = Some(text_t);

    let program_ok = MirProgram {
        functions: vec![text_error_fn],
    };
    let device = kernel_context([MirFunctionId(0)]);

    let validated_ok =
        ValidatedMir::new(program_ok, MirValidationContext::new(&types)).expect("valid MIR");
    assert_eq!(
        classify_device_safe(&validated_ok, &device),
        Lowerability::Capable
    );

    // Non-text error function returning an error -> ThrowChannel::Disallowed -> ABI gaps.
    let mut bad_error_fn = empty_void_function(MirFunctionId(0), void_t);
    bad_error_fn.error_ty = Some(i64_t);
    bad_error_fn.blocks[0].terminator = MirTerminator {
        kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(1))),
        span: span(),
    };
    let program_bad = MirProgram {
        functions: vec![bad_error_fn],
    };
    let validated_bad =
        ValidatedMir::new(program_bad, MirValidationContext::new(&types)).expect("valid MIR");
    let shapes = gap_shapes(classify_device_safe(&validated_bad, &device));
    assert!(shapes.iter().any(|s| s == SHAPE_FAILABLE_DEVICE_FN));
    assert!(
        shapes
            .iter()
            .any(|s| s == SHAPE_RETURN_ERROR_DEVICE_TERMINATOR)
    );
}

#[test]
fn non_lane_device_function_refuses_disallowed_field_projection() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let mut interner = radix_lexer::Interner::new();
    let sym = interner.intern("x");
    let record_ty = MirType::semantic(types.intern(Type::Record(FxHashMap::from_iter([(
        sym,
        f32_t.semantic_id(),
    )]))));

    let place = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Field(sym)],
    };
    let mut func = empty_void_function(MirFunctionId(0), void_t);
    func.params.push(MirParam {
        local: MirLocalId(1),
        name: None,
        ty: f32_t,
        mode: MirParamMode::Owned,
        span: span(),
    });
    func.locals.push(MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: record_ty,
        mutable: true,
        span: span(),
    });
    func.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
                ty: f32_t,
                span: span(),
            },
        },
        span: span(),
    });

    let program = MirProgram {
        functions: vec![func],
    };
    let device = kernel_context([MirFunctionId(0)]);

    let validated =
        ValidatedMir::new(program, MirValidationContext::new(&types)).expect("valid MIR");
    let shapes = gap_shapes(classify_device_safe(&validated, &device));
    assert!(shapes.iter().any(|s| s == SHAPE_DEVICE_PLACE_PROJECTION));
}

#[test]
fn cyclic_class_param_is_refused_via_struct_layout_recursion_stack() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let len = types.intern_index(IndexExpr::Literal(4));
    let tensor_f32_id = types.intern(Type::Tensor(f32_t.semantic_id(), len));
    let tensor_f32_t = MirType::semantic(tensor_f32_id);

    let mut interner = radix_lexer::Interner::new();
    let field_b = interner.intern("b");
    let field_a = interner.intern("a");

    let def_a = radix_hir::DefId(101);
    let def_b = radix_hir::DefId(102);
    let ty_a = MirType::semantic(types.intern(Type::Struct(def_a)));
    let ty_b = MirType::semantic(types.intern(Type::Struct(def_b)));

    // Lane-form kernel reading `p.b` on a mutually recursive class pair `A -> B -> A`.
    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: tensor_f32_t,
                mode: MirParamMode::Lane,
                span: span(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: ty_a,
                mode: MirParamMode::Owned,
                span: span(),
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: ty_b,
            mutable: true,
            span: span(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(2)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::Field(field_b)],
                        })),
                        ty: ty_b,
                        span: span(),
                    },
                },
                span: span(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: span(),
            },
            span: span(),
        }],
        return_ty: void_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![func],
    };
    let mut validation = MirValidationContext::new(&types);
    validation.layouts.set_type_layout(
        tensor_f32_id,
        MirLayoutKind::DeviceView(MirDeviceViewLayout::device_handle_row_major(
            MirScalarLayout::F32,
            1,
        )),
    );
    validation.struct_field_order.insert(def_a, vec![field_b]);
    validation
        .struct_fields
        .insert(def_a, FxHashMap::from_iter([(field_b, ty_b)]));
    validation.struct_field_order.insert(def_b, vec![field_a]);
    validation
        .struct_fields
        .insert(def_b, FxHashMap::from_iter([(field_a, ty_a)]));

    let device = kernel_context([MirFunctionId(0)]);
    let validated = ValidatedMir::new(program, validation).expect("valid MIR");
    let shapes = gap_shapes(classify_device_safe(&validated, &device));
    let expected = format!(
        "{SHAPE_GENUS_PARAM}: {}",
        crate::StructLayoutRefusal::NestedClass.reason()
    );
    assert!(
        shapes.iter().any(|s| s == &expected),
        "expected class recursion-stack refusal `{expected}`, got {shapes:?}"
    );
}

#[test]
fn nested_genus_local_is_refused_without_recursing() {
    let mut types = TypeTable::new();
    let void_t = vacuum_ty(&mut types);
    let f32_t = f32_ty(&mut types);
    let len = types.intern_index(IndexExpr::Literal(4));
    let tensor_f32_id = types.intern(Type::Tensor(f32_t.semantic_id(), len));
    let tensor_f32_t = MirType::semantic(tensor_f32_id);

    let mut interner = radix_lexer::Interner::new();
    let field_self = interner.intern("next");
    let def_self = radix_hir::DefId(201);
    let ty_self = MirType::semantic(types.intern(Type::Struct(def_self)));

    let func = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor_f32_t,
            mode: MirParamMode::Lane,
            span: span(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: ty_self,
            mutable: false,
            span: span(),
        }],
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
        return_ty: void_t,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: span(),
    };

    let program = MirProgram {
        functions: vec![func],
    };
    let mut validation = MirValidationContext::new(&types);
    validation.layouts.set_type_layout(
        tensor_f32_id,
        MirLayoutKind::DeviceView(MirDeviceViewLayout::device_handle_row_major(
            MirScalarLayout::F32,
            1,
        )),
    );
    validation
        .struct_field_order
        .insert(def_self, vec![field_self]);
    validation
        .struct_fields
        .insert(def_self, FxHashMap::from_iter([(field_self, ty_self)]));

    let device = kernel_context([MirFunctionId(0)]);
    let validated = ValidatedMir::new(program, validation).expect("valid MIR");
    let shapes = gap_shapes(classify_device_safe(&validated, &device));
    assert!(
        shapes.iter().any(|s| s == SHAPE_GENUS_LOCAL_NESTED),
        "expected depth-1 local nested-genus refusal, got {shapes:?}"
    );
}

#[test]
fn packed_device_view_read_is_safe() {
    for width in [NumericWidth::UnsignedBits(6), NumericWidth::SignedBits(3)] {
        let mut types = TypeTable::new();
        let void = vacuum_ty(&mut types);
        let element = types.sized_numeric(Primitive::Int, width);
        let shape = types.intern_index(IndexExpr::Literal(4));
        let tensor_id = types.tensor_with_shape(element, shape);
        let tensor = MirType::semantic(tensor_id);
        let mut function = empty_void_function(MirFunctionId(0), void);
        function.params.push(MirParam {
            local: MirLocalId(0),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span: span(),
        });
        let carrier = MirType::semantic(types.sized_numeric(
            Primitive::Int,
            if width == NumericWidth::UnsignedBits(6) {
                NumericWidth::U32
            } else {
                NumericWidth::I32
            },
        ));
        function.locals.push(MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: carrier,
            mutable: true,
            span: span(),
        });
        function.blocks[0].statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(1)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: vec![MirProjection::Index(MirOperand::Constant(
                            MirConstant::Int(0),
                        ))],
                    })),
                    ty: carrier,
                    span: span(),
                },
            },
            span: span(),
        });
        let mut validation = MirValidationContext::new(&types);
        let original = validation.layouts.layout_for_type(tensor).unwrap();
        let MirLayoutKind::DeviceView(view) = original.kind else {
            panic!("view")
        };
        let mut handle = MirDeviceViewLayout::device_handle_row_major(MirScalarLayout::F32, 1);
        handle.element = view.element;
        validation
            .layouts
            .set_type_layout(tensor_id, MirLayoutKind::DeviceView(handle));
        let validated = ValidatedMir::new(
            MirProgram {
                functions: vec![function],
            },
            validation,
        )
        .expect("valid MIR");
        let result = classify_device_safe(&validated, &kernel_context([MirFunctionId(0)]));
        assert!(
            result.is_capable(),
            "packed read-only parameter: {:?}",
            gap_shapes(result)
        );
    }
}
