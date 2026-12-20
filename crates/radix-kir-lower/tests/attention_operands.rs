//! Fused attention from MIR to KIR: the operand bindings read from an emitted
//! kernel body and signature, the spec they make, and the by-name refusals.
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target, validate};
use radix_kir_lower::attention_operands::{
    ScaleOperand, attention_form, attention_operands, attention_spec, lower_attention_kernel,
};
use radix_kir_lower::kernel_plan::BatchedAttentionKind;
use radix_kir_lower::{CollectionKernelPlan, KernelEmission, LowerError};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::BTreeMap;

/// The context-sequence-major attention kind of the call ABI.
const KIND_CONTEXT: i64 = 5;

fn tensor(types: &mut TypeTable, elem: (Primitive, NumericWidth), dims: &[u64]) -> MirType {
    let elem = types.sized_numeric(elem.0, elem.1);
    let shape = if let [only] = dims {
        types.intern_index(IndexExpr::Literal(*only))
    } else {
        let dims: Vec<_> = dims
            .iter()
            .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
            .collect();
        types.intern_index(IndexExpr::Tuple(dims))
    };
    MirType::semantic(types.intern(Type::Tensor(elem, shape)))
}

const F32: (Primitive, NumericWidth) = (Primitive::Float, NumericWidth::F32);
const U32: (Primitive, NumericWidth) = (Primitive::Int, NumericWidth::U32);

/// The fused attention call over `[kv_heads, q_per_kv, rows, head_dim]`
/// queries and `[kv_heads, capacity, head_dim]` keys and values, with a
/// cursor when `cursor` is set.
fn program(
    types: &mut TypeTable,
    [kv_heads, q_per_kv, head_dim]: [u64; 3],
    rows: u64,
    capacity: u64,
    cursor: bool,
) -> MirProgram {
    let hidden = kv_heads * q_per_kv * head_dim;
    let q = tensor(types, F32, &[kv_heads, q_per_kv, rows, head_dim]);
    let k = tensor(types, F32, &[kv_heads, capacity, head_dim]);
    let output = tensor(types, F32, &[rows, hidden]);
    let cursor_ty = tensor(types, U32, &[4]);
    let u32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let param = |local: u32, ty: MirType| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let mut params = vec![param(0, q), param(1, k), param(2, k)];
    let mut args: Vec<MirOperand> = (0..3)
        .map(|local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
        .collect();
    let mut next = 3;
    if cursor {
        params.push(param(next, cursor_ty));
        args.push(MirOperand::Place(MirPlace::local(MirLocalId(next))));
        next += 1;
    }
    params.push(param(next, output));
    params.push(param(next + 1, u32_ty));
    let int = |value: u64| MirOperand::Constant(MirConstant::Int(value.cast_signed()));
    args.extend([
        MirOperand::Constant(MirConstant::Float(0.125)),
        int(KIND_CONTEXT.unsigned_abs()),
        int(kv_heads),
        int(q_per_kv),
        int(rows),
        int(head_dim),
        int(hidden),
    ]);
    let locals = params
        .iter()
        .map(|p| MirLocal {
            id: p.local,
            name: None,
            ty: p.ty,
            mutable: false,
            span,
        })
        .collect();
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: Some(radix_hir::DefId(1)),
            name: None,
            params,
            locals,
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(next))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(
                                MirCollectionOp::TensorBatchedAttention,
                            ),
                            args,
                            return_ty: output,
                        },
                    },
                    span,
                }],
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
        }],
    }
}

/// The emission and plan the device program builder derives for it.
fn emission(
    heads: [u64; 3],
    rows: u64,
    capacity: u64,
    cursor: bool,
) -> (KernelEmission, CollectionKernelPlan, Vec<(u32, ScalarType)>) {
    let mut types = TypeTable::new();
    let program = program(&mut types, heads, rows, capacity, cursor);
    let validation = MirValidationContext::new(&types);
    let validated = ValidatedMir::new(program, validation).expect("validates");
    let function = &validated.program().functions[0];
    let contract = radix_mir::abi::collection_op_contract(function, validated.validation())
        .expect("contract")
        .expect("a contract");
    let signature = radix_kir_lower::device_program_plans::contract_shape_signature(
        function,
        &contract,
        validated.validation(),
    )
    .expect("signature");
    let plan = radix_kir_lower::device_program_plans::kernel_plan_for_function(
        function,
        &signature,
        validated.validation(),
    )
    .expect("plan")
    .expect("a plan");
    // Every tensor operand is f32 but the cursor.
    let elems = signature
        .resources()
        .filter(|r| r.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|r| {
            let elem = if cursor && Some(r.binding) == cursor_binding(&signature) {
                ScalarType::U32
            } else {
                ScalarType::F32
            };
            (r.binding, elem)
        })
        .collect();
    (
        KernelEmission {
            function: function.clone(),
            signature,
            types: None,
        },
        plan,
        elems,
    )
}

fn cursor_binding(signature: &radix_mir::MirKernelSignature) -> Option<u32> {
    signature.extra_inputs.get(2).map(|r| r.binding)
}

#[test]
fn the_live_form_reads_its_operands_from_the_body() {
    let (emission, plan, elems) = emission([2, 3, 64], 9, 9, false);
    let operands = attention_operands(&emission, &plan).expect("operands");
    assert_eq!(operands.cursor, None);
    assert_eq!(operands.scale, ScaleOperand::Literal(0.125));
    assert!(!operands.rows_runtime && !operands.capacity_runtime);
    let spec = attention_spec(
        "attention",
        &plan,
        &operands,
        &elems.into_iter().collect::<BTreeMap<_, _>>(),
        Determinism::Bounded,
    )
    .expect("spec");
    assert_eq!(spec.query_rows, Size::lit(9));
    assert_eq!(spec.capacity, Size::lit(9));
    assert_eq!((spec.kv_heads, spec.q_per_kv, spec.head_dim), (2, 3, 64));
}

#[test]
fn the_prefix_form_reads_its_cursor_and_cache_capacity() {
    let (emission, plan, elems) = emission([5, 3, 64], 1, 76, true);
    let operands = attention_operands(&emission, &plan).expect("operands");
    assert!(operands.cursor.is_some());
    let elems: BTreeMap<_, _> = elems.into_iter().collect();
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let classes = lower_attention_kernel(
            "attention",
            &plan,
            &operands,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("lowers");
        assert_eq!(classes.len(), 1);
        validate(&classes[0], &target).expect("validates");
    }
    let spec = attention_spec("attention", &plan, &operands, &elems, Determinism::Bounded).unwrap();
    assert_eq!(spec.capacity, Size::lit(76));
    assert_eq!(spec.query_rows, Size::lit(1));
}

#[test]
fn a_cache_shaped_key_with_no_cursor_is_refused_by_name() {
    let (emission, plan, elems) = emission([2, 3, 64], 4, 16, false);
    let operands = attention_operands(&emission, &plan).expect("operands");
    let error = attention_spec(
        "attention",
        &plan,
        &operands,
        &elems.into_iter().collect(),
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(matches!(error, LowerError::Shape { .. }), "{error}");
    assert!(error.to_string().contains("cursor"), "{error}");
}

#[test]
fn the_unfused_kinds_are_refused_by_name() {
    for (kind, name) in [
        (
            BatchedAttentionKind::ProjectionQ,
            "batched attention projection",
        ),
        (
            BatchedAttentionKind::ProjectionK,
            "batched attention projection",
        ),
        (
            BatchedAttentionKind::ProjectionV,
            "batched attention projection",
        ),
        (BatchedAttentionKind::Scores, "batched attention scores"),
        (
            BatchedAttentionKind::Softmax,
            "batched attention causal softmax",
        ),
    ] {
        assert_eq!(attention_form(kind), Some(name));
    }
    assert_eq!(
        attention_form(BatchedAttentionKind::ContextSequenceMajor),
        None
    );
    let (emission, plan, _) = emission([2, 3, 64], 9, 9, false);
    let CollectionKernelPlan::BatchedAttention(mut inner) = plan else {
        panic!("a batched attention plan");
    };
    inner.kind = BatchedAttentionKind::Scores;
    let error =
        attention_operands(&emission, &CollectionKernelPlan::BatchedAttention(inner)).unwrap_err();
    assert!(
        matches!(error, LowerError::NotYet { recipe } if recipe == "batched attention scores"),
        "{error}"
    );
}
