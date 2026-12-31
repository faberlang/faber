//! Structural safety of the shared GEMV row-tile and binding contract.

use crate::abi::{MirKernelResourceKind, MirKernelSignature};
use crate::shared_gemv::{SharedGemvProduct, SharedInputGemvPlan, shared_input_gemv_plan};
use crate::{
    MirBlock, MirBlockId, MirCollectionOp, MirDeviceViewLayout, MirFunction, MirFunctionId,
    MirIntrinsic, MirLayoutKind, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{
    IndexExpr, IndexId, NumericWidth, Primitive, RuntimeExtentId, Type, TypeId, TypeTable,
};

#[path = "shared_gemv_empty_test.rs"]
mod empty_tests;

fn plan() -> SharedInputGemvPlan {
    SharedInputGemvPlan {
        input: 2,
        width: 7,
        products: vec![
            SharedGemvProduct {
                weight: 1,
                output: 0,
                rows: 9,
            },
            SharedGemvProduct {
                weight: 4,
                output: 3,
                rows: 3,
            },
        ],
    }
}

#[test]
fn shared_gemv_tiles_never_cross_a_weight_or_output_boundary() {
    let p = plan();
    assert!(p.is_valid());
    assert_eq!(p.tiles(), Some(3));
    // Tile two is the second matrix, not the missing rows of the first tile.
    assert_ne!(p.tiles(), Some((9_u64 + 3).div_ceil(8)));
}

#[test]
fn shared_gemv_rejects_zero_overflow_and_written_operand_aliases() {
    let p = plan();
    let mut bad = p.clone();
    bad.width = 0;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[0].rows = 0;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.width = u64::MAX;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[1].output = bad.products[0].output;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[0].output = p.input;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products[0].weight = p.products[1].output;
    assert!(!bad.is_valid());
    bad = p.clone();
    bad.products.truncate(1);
    assert!(!bad.is_valid());
}

#[test]
fn shared_gemv_target_row_tiles_are_checked_and_keep_buffer_boundaries() {
    let p = plan();
    assert_eq!(p.tiles_for_rows(4), Some(4));
    assert_eq!(p.tiles_for_rows(2), Some(7));
    assert_eq!(p.tiles_for_rows(0), None);
}

/// Two independent products over one shared input, every parameter a plain
/// host tensor (`tensor`): the host-owned, host-locus view that kernel
/// admission admits only through the target-entry opt-in.
///
/// `functio f(o0: mut &tf32[6], w0: &tf32[6,16], w1: &tf32[3,16], x: &tf32[16], o1: mut &tf32[3])`
/// with body `t0 ← w0·x; o0 ← t0; t1 ← w1·x; o1 ← t1; redde`.
fn host_owned_shared_gemv_function(types: &mut TypeTable) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let tensor = |types: &mut TypeTable, dims: &[u64]| {
        let dim_ids = dims
            .iter()
            .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
            .collect::<Vec<_>>();
        let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
        MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
    };
    let out0 = tensor(types, &[6]);
    let weight0 = tensor(types, &[6, 16]);
    let weight1 = tensor(types, &[3, 16]);
    let input = tensor(types, &[16]);
    let out1 = tensor(types, &[3]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let param = |local, ty, mode| MirParam {
        local,
        name: None,
        ty,
        mode,
        span,
    };
    let local_entry = |local, ty| MirLocal {
        id: local,
        name: None,
        ty,
        mutable: false,
        span,
    };
    let product = |temp, weight, out_ty, out_local| {
        [
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(temp))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                        args: vec![
                            MirOperand::Place(MirPlace::local(weight)),
                            MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        ],
                        return_ty: out_ty,
                    },
                },
                span,
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(out_local),
                    value: MirValue {
                        id: MirValueId(temp),
                        kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(temp))),
                        ty: out_ty,
                        span,
                    },
                },
                span,
            },
        ]
    };
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: vec![
            param(MirLocalId(0), out0, MirParamMode::MutRef),
            param(MirLocalId(1), weight0, MirParamMode::Ref),
            param(MirLocalId(2), weight1, MirParamMode::Ref),
            param(MirLocalId(3), input, MirParamMode::Ref),
            param(MirLocalId(4), out1, MirParamMode::MutRef),
        ],
        locals: vec![
            local_entry(MirLocalId(0), out0),
            local_entry(MirLocalId(1), weight0),
            local_entry(MirLocalId(2), weight1),
            local_entry(MirLocalId(3), input),
            local_entry(MirLocalId(4), out1),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: product(0, MirLocalId(1), out0, MirLocalId(0))
                .into_iter()
                .chain(product(1, MirLocalId(2), out1, MirLocalId(4)))
                .collect(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn shared_gemv_host_owned_entry_requires_caller_opt_in() {
    let mut types = TypeTable::new();
    let function = host_owned_shared_gemv_function(&mut types);
    let validation = MirValidationContext::new(&types);

    // The planner follows the caller's policy, not a hardcoded opt-in.
    assert!(shared_input_gemv_plan(&function, &validation, false).is_none());
    assert!(shared_input_gemv_plan(&function, &validation, true).is_some());

    // The policy consult is the `buffer_element_type` call: host-owned
    // host-locus tensors carry the storage/locus refusal without the opt-in
    // and are admitted as ordinary views with it.
    let input_ty = function.params[3].ty;
    let refused_element = crate::abi::buffer_element_type(input_ty, &validation, false)
        .expect_err("host-owned tensor parameters must refuse without target-entry opt-in");
    assert_eq!(
        refused_element.issue, "mir_kernel_tensor_storage_locus_unsupported",
        "the refusal is the storage/locus code, not an incidental fallback error"
    );
    assert!(crate::abi::buffer_element_type(input_ty, &validation, true).is_ok());

    // Consequently the device-only storage-buffer constructors, which never
    // opt in, no longer admit this body; before the policy was threaded they
    // returned the shared-GEMV signature for it. The refusal surfaces through
    // the fallback form gate, because two mutable outputs have no other
    // representable ABI shape.
    assert!(MirKernelSignature::storage_buffer_kernel(&function, &validation).is_err());
    assert!(
        MirKernelSignature::storage_buffer_kernel_with_interner(
            &function,
            &validation,
            &Interner::new(),
        )
        .is_err()
    );

    // With the target-entry opt-in the same body is admitted as the
    // shared-input GEMV ABI: eight-row tiles of two products.
    let admitted = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
        &function,
        &validation,
        &Interner::new(),
    )
    .expect("target-entry opt-in admits the host-owned shared-input GEMV");
    assert_eq!(
        admitted.workgroup,
        crate::MirWorkgroupSize { x: 8, y: 8, z: 1 }
    );
    assert_eq!(
        admitted.dispatch_size,
        crate::MirKernelDispatchSize { x: 1, y: 2, z: 1 }
    );
    assert_eq!(admitted.resources().count(), 5);
}

#[test]
fn shared_gemv_device_handle_entry_keeps_default_admission() {
    // Neighbour case: the same body over device-handle tensors must keep the
    // no-opt-in constructor and planner, so threading the policy does not
    // over-refuse the device-only path.
    let mut types = TypeTable::new();
    let function = host_owned_shared_gemv_function(&mut types);
    let mut validation = MirValidationContext::new(&types);
    for index in 0..types.type_count() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "TypeId is u32 by design; type_count is bounded by u32::MAX"
        )]
        let ty = TypeId(index as u32);
        let Ok(layout) = validation.layouts.layout_for_type(MirType::semantic(ty)) else {
            continue;
        };
        let MirLayoutKind::DeviceView(view) = layout.kind else {
            continue;
        };
        validation.layouts.set_type_layout(
            ty,
            MirLayoutKind::DeviceView(MirDeviceViewLayout::device_handle_row_major(
                MirScalarLayout::F32,
                view.rank,
            )),
        );
    }
    let plan = shared_input_gemv_plan(&function, &validation, false)
        .expect("device-handle shared-input GEMV needs no opt-in");
    assert_eq!(plan.products.len(), 2);
    let signature = MirKernelSignature::storage_buffer_kernel(&function, &validation)
        .expect("the no-opt-in constructor admits the device-handle body");
    assert_eq!(signature.dispatch_size.y, 2);
}

/// Build a three-output QKV shared-input body with caller-supplied index nodes
/// for `(q_rows, kv_rows, width)`, using `IndexExpr::Tuple` for weights and
/// either a tuple or direct scalar index for vectors.
fn qkv_shared_gemv_function(
    types: &mut TypeTable,
    q_rows: IndexId,
    kv_rows: IndexId,
    width: IndexId,
    rank1_scalar_index: bool,
) -> MirFunction {
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let tensor_2d = |types: &mut TypeTable, r: IndexId, c: IndexId| {
        let shape = types.intern_index(IndexExpr::Tuple(vec![r, c]));
        MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
    };
    let tensor_1d = |types: &mut TypeTable, n: IndexId| {
        let shape = if rank1_scalar_index {
            n
        } else {
            types.intern_index(IndexExpr::Tuple(vec![n]))
        };
        MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
    };
    let wq_ty = tensor_2d(types, q_rows, width);
    let wk_ty = tensor_2d(types, kv_rows, width);
    let wv_ty = tensor_2d(types, kv_rows, width);
    let x_ty = tensor_1d(types, width);
    let q_ty = tensor_1d(types, q_rows);
    let k_ty = tensor_1d(types, kv_rows);
    let v_ty = tensor_1d(types, kv_rows);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let param = |local, ty, mode| MirParam {
        local,
        name: None,
        ty,
        mode,
        span,
    };
    let local_entry = |local, ty| MirLocal {
        id: local,
        name: None,
        ty,
        mutable: false,
        span,
    };
    let product = |temp, weight, out_ty, out_local| {
        [
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(temp))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                        args: vec![
                            MirOperand::Place(MirPlace::local(weight)),
                            MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        ],
                        return_ty: out_ty,
                    },
                },
                span,
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(out_local),
                    value: MirValue {
                        id: MirValueId(temp),
                        kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(temp))),
                        ty: out_ty,
                        span,
                    },
                },
                span,
            },
        ]
    };
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: vec![
            param(MirLocalId(0), wq_ty, MirParamMode::Ref),
            param(MirLocalId(1), wk_ty, MirParamMode::Ref),
            param(MirLocalId(2), wv_ty, MirParamMode::Ref),
            param(MirLocalId(3), x_ty, MirParamMode::Ref),
            param(MirLocalId(4), q_ty, MirParamMode::MutRef),
            param(MirLocalId(5), k_ty, MirParamMode::MutRef),
            param(MirLocalId(6), v_ty, MirParamMode::MutRef),
        ],
        locals: vec![
            local_entry(MirLocalId(0), wq_ty),
            local_entry(MirLocalId(1), wk_ty),
            local_entry(MirLocalId(2), wv_ty),
            local_entry(MirLocalId(3), x_ty),
            local_entry(MirLocalId(4), q_ty),
            local_entry(MirLocalId(5), k_ty),
            local_entry(MirLocalId(6), v_ty),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: product(0, MirLocalId(0), q_ty, MirLocalId(4))
                .into_iter()
                .chain(product(1, MirLocalId(1), k_ty, MirLocalId(5)))
                .chain(product(2, MirLocalId(2), v_ty, MirLocalId(6)))
                .collect(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn shared_gemv_admits_generic_size_instantiation_with_resolvable_extents() {
    let mut types = TypeTable::new();
    // Instantiation-resolvable size expressions: Q = 2 * 5 = 10, KV = 16 / 4 = 4, D = 12 + 4 = 16.
    let five = types.intern_index(IndexExpr::Literal(5));
    let q_rows = types.intern_index(IndexExpr::Scale {
        base: five,
        factor: 2,
    });
    let sixteen = types.intern_index(IndexExpr::Literal(16));
    let kv_rows = types.intern_index(IndexExpr::Divide {
        numerator: sixteen,
        divisor: 4,
    });
    let twelve = types.intern_index(IndexExpr::Literal(12));
    let four = types.intern_index(IndexExpr::Literal(4));
    let width = types.intern_index(IndexExpr::Add {
        lhs: twelve,
        rhs: four,
    });

    for rank1_scalar_index in [false, true] {
        let function =
            qkv_shared_gemv_function(&mut types, q_rows, kv_rows, width, rank1_scalar_index);
        let validation = MirValidationContext::new(&types);
        let plan = shared_input_gemv_plan(&function, &validation, true)
            .expect("resolvable generic-size instantiation must be admitted");
        assert_eq!(plan.input, 3);
        assert_eq!(plan.width, 16);
        assert_eq!(
            plan.products,
            vec![
                SharedGemvProduct {
                    weight: 0,
                    output: 4,
                    rows: 10,
                },
                SharedGemvProduct {
                    weight: 1,
                    output: 5,
                    rows: 4,
                },
                SharedGemvProduct {
                    weight: 2,
                    output: 6,
                    rows: 4,
                },
            ]
        );
        // Whole-function ABI must carry all 7 buffers and NO runtime-extent binding.
        let signature = MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
            &function,
            &validation,
            &Interner::new(),
        )
        .expect("resolved generic-size shared-input GEMV has a valid ABI");
        assert_eq!(signature.resources().count(), 7);
        assert!(
            signature
                .resources()
                .all(|r| r.kind == MirKernelResourceKind::StorageBuffer),
            "shared-input GEMV ABI must never add runtime-extent bindings"
        );
        assert_eq!(
            crate::abi::kernel_param_shape(Some(MirLocalId(0)), &function, &validation),
            Some(vec![10, 16])
        );
        assert_eq!(
            crate::abi::kernel_param_shape(Some(MirLocalId(5)), &function, &validation),
            Some(vec![4])
        );
    }
}

#[test]
fn shared_gemv_refuses_unresolvable_generic_and_runtime_extents() {
    // Unresolved size parameter (`IndexExpr::Param`), runtime extent (`IndexExpr::Runtime`),
    // symbolic expression containing a size parameter, and non-integral division must all
    // decline admission so the body keeps decomposition without adding runtime-extent bindings.
    let mut types = TypeTable::new();
    let lit16 = types.intern_index(IndexExpr::Literal(16));
    let lit8 = types.intern_index(IndexExpr::Literal(8));
    let lit7 = types.intern_index(IndexExpr::Literal(7));
    let param_q = types.intern_index(IndexExpr::Param(Symbol(1)));
    let runtime_d = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
        radix_types::DefId(1),
    )));
    let param_half = types.intern_index(IndexExpr::Divide {
        numerator: param_q,
        divisor: 2,
    });
    let non_integral = types.intern_index(IndexExpr::Divide {
        numerator: lit7,
        divisor: 2,
    });

    for (label, q, kv, d) in [
        ("unresolved size param", param_q, lit8, lit16),
        ("runtime width extent", lit8, lit8, runtime_d),
        ("symbolic param divide", lit8, param_half, lit16),
        ("non-integral division", lit8, non_integral, lit16),
    ] {
        let function = qkv_shared_gemv_function(&mut types, q, kv, d, false);
        let validation = MirValidationContext::new(&types);
        assert!(
            shared_input_gemv_plan(&function, &validation, true).is_none(),
            "{label} must not be admitted as a shared-input GEMV"
        );
    }
}

#[test]
fn shared_gemv_admits_f16_and_bf16_weights_and_rejects_integers() {
    for (label, weight_prim, weight_width, expected_admitted) in [
        ("f16 weights", Primitive::Float, NumericWidth::F16, true),
        ("bf16 weights", Primitive::Float, NumericWidth::BF16, true),
        ("i32 weights", Primitive::Int, NumericWidth::I32, false),
    ] {
        let mut types = TypeTable::new();
        let w_elem = types.sized_numeric(weight_prim, weight_width);
        let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let q = types.intern_index(IndexExpr::Literal(10));
        let kv = types.intern_index(IndexExpr::Literal(4));
        let d = types.intern_index(IndexExpr::Literal(16));
        let mut function = qkv_shared_gemv_function(&mut types, q, kv, d, false);
        let tensor_2d = |types: &mut TypeTable, r: IndexId, c: IndexId| {
            let shape = types.intern_index(IndexExpr::Tuple(vec![r, c]));
            MirType::semantic(types.intern(Type::Tensor(w_elem, shape)))
        };
        let wq_ty = tensor_2d(&mut types, q, d);
        let wk_ty = tensor_2d(&mut types, kv, d);
        let wv_ty = tensor_2d(&mut types, kv, d);
        for (idx, ty) in [(0, wq_ty), (1, wk_ty), (2, wv_ty)] {
            function.params[idx].ty = ty;
            function.locals[idx].ty = ty;
        }
        let validation = MirValidationContext::new(&types);
        let plan = shared_input_gemv_plan(&function, &validation, true);
        assert_eq!(
            plan.is_some(),
            expected_admitted,
            "{label}: unexpected shared_input_gemv_plan admission"
        );
        if expected_admitted {
            let sig = crate::shared_gemv::signature(&function, &validation, None, true)
                .expect("signature for admitted half/bf16 shared GEMV");
            assert_eq!(sig.input.element_ty, MirType::semantic(w_elem));
            assert_eq!(sig.output.element_ty, MirType::semantic(f32_id));
        }
    }
}
