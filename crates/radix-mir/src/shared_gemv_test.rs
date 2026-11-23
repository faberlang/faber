//! Structural safety of the shared GEMV row-tile and binding contract.

use crate::abi::MirKernelSignature;
use crate::shared_gemv::{SharedGemvProduct, SharedInputGemvPlan, shared_input_gemv_plan};
use crate::{
    MirBlock, MirBlockId, MirCollectionOp, MirDeviceViewLayout, MirFunction, MirFunctionId,
    MirIntrinsic, MirLayoutKind, MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode,
    MirPlace, MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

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
    let f32_id = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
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
    let vacuum = MirType::semantic(types.primitive(Primitive::Vacuum));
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
