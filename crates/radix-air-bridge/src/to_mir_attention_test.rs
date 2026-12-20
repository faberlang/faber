//! Batched attention's AIR-to-MIR operand layout.
//!
//! The causal node carries its axes; the bridge spells the fused
//! context-sequence-major kind and the five explicit axes as trailing
//! constants, materializes a literal scale as the float constant the fused
//! consumer inlines, and keeps a run-time scale as the caller's scalar place.
//! The full policy has no kernel and fails closed by name.

use crate::{AirToMirContext, to_mir_program};
use radix_air::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirOriginRole,
    AirParam, AirProgram, AirTensorOp, AirUnOp, AirValueId,
};
use radix_hir::{DefId, HirParamMode};
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::attention_operands::{
    ScaleOperand, attention_operands, attention_spec, lower_attention_kernel,
};
use radix_kir_lower::{CollectionKernelPlan, KernelEmission};
use radix_lexer::{Span, Symbol};
use radix_mir::{MirConstant, MirIntrinsic, MirOperand, MirPlaceBase, MirStatementKind};
use radix_types::{BuiltinAttentionPolicy, IndexExpr, NumericWidth, Primitive, TypeTable};

fn attention_fixture(policy: BuiltinAttentionPolicy) -> (TypeTable, AirProgram) {
    attention_fixture_with_scale(policy, Some(AirExpr::Literal(AirLiteral::Float(0.125))))
}

/// The same call with the scale written by the fixture: a literal in the tuned
/// form, or `None` for the run-time f32 kernel parameter the caller supplies.
fn attention_fixture_with_scale(
    policy: BuiltinAttentionPolicy,
    scale: Option<AirExpr>,
) -> (TypeTable, AirProgram) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dim = |types: &mut TypeTable, value: u64| types.intern_index(IndexExpr::Literal(value));
    let [kv, qpk, rows, head_dim, capacity] = [2, 2, 3, 4, 3].map(|value| dim(&mut types, value));
    let q_shape = types.intern_index(IndexExpr::Tuple(vec![kv, qpk, rows, head_dim]));
    let kv_shape = types.intern_index(IndexExpr::Tuple(vec![kv, capacity, head_dim]));
    let hidden = dim(&mut types, 16);
    let out_shape = types.intern_index(IndexExpr::Tuple(vec![rows, hidden]));
    let q_ty = types.tensor_with_shape(f32_ty, q_shape);
    let kv_ty = types.tensor_with_shape(f32_ty, kv_shape);
    let out_ty = types.tensor_with_shape(f32_ty, out_shape);
    let span = Span::new(0, 10);
    let tensor_param = |value, ty| AirParam {
        value: AirValueId(value),
        source: DefId(value),
        name: Some(Symbol(value)),
        ty,
        mode: HirParamMode::Owned,
        span,
    };
    let dynamic_scale = scale.is_none();
    // A run-time scale is the f32 kernel parameter itself — the source lane's
    // path value reuses the parameter — so the call names its AIR value
    // directly and adds no binding for it.
    let (scale_bindings, scale_arg) = match scale {
        Some(scale) => (
            vec![AirBinding {
                value: AirValueId(3),
                expr: scale,
                ty: f32_ty,
                span,
                role: AirOriginRole::Primal,
            }],
            AirValueId(3),
        ),
        None => (Vec::new(), AirValueId(5)),
    };
    let mut bindings = scale_bindings;
    bindings.push(AirBinding {
        value: AirValueId(4),
        expr: AirExpr::TensorOp {
            op: AirTensorOp::BatchedAttention {
                policy,
                kv_heads: 2,
                q_per_kv: 2,
                seq: 3,
                head_dim: 4,
                hidden: 16,
            },
            args: vec![AirValueId(0), AirValueId(1), AirValueId(2), scale_arg],
        },
        ty: out_ty,
        span,
        role: AirOriginRole::Primal,
    });
    bindings.shrink_to_fit();
    let function = AirFunction {
        id: AirFunctionId(0),
        source: DefId(7),
        name: Symbol(7),
        params: [
            vec![
                tensor_param(0, q_ty),
                tensor_param(1, kv_ty),
                tensor_param(2, kv_ty),
            ],
            if dynamic_scale {
                vec![tensor_param(5, f32_ty)]
            } else {
                Vec::new()
            },
        ]
        .concat(),
        body: AirBlock::new(bindings, Some(AirValueId(4)), span),
        return_ty: out_ty,
        span,
        device: false,
        role: AirOriginRole::Primal,
    };
    (
        types,
        AirProgram {
            functions: vec![function],
        },
    )
}

#[test]
fn causal_attention_lowers_to_the_fused_call_with_axis_constants() {
    let (types, air) = attention_fixture(BuiltinAttentionPolicy::Causal);
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("causal attention should lower");
    let calls: Vec<_> = mir.functions[0].blocks[0]
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .collect();
    let call = calls
        .iter()
        .find(|call| {
            call.intrinsic
                == MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorBatchedAttention)
        })
        .expect("fused batched-attention call");
    assert_eq!(call.args.len(), 10, "[q, k, v, scale] + kind + five axes");
    assert_eq!(
        call.args[3],
        MirOperand::Constant(MirConstant::Float(0.125)),
        "a literal scale crosses as the exact float constant"
    );
    let leading_places = call
        .args
        .iter()
        .take_while(|operand| matches!(operand, MirOperand::Place(_)))
        .count();
    assert_eq!(leading_places, 3, "[q, k, v] and no invocation cursor");
    let constants: Vec<i64> = call.args[4..]
        .iter()
        .map(|operand| match operand {
            MirOperand::Constant(MirConstant::Int(value)) => *value,
            other => panic!("unexpected trailing operand {other:?}"),
        })
        .collect();
    assert_eq!(constants, [5, 2, 2, 3, 4, 16]);
}

/// The lowered MIR as the fused consumer reads it: the bridge's emitted call,
/// in the kernel-body shape an emission has, through the derived signature and
/// plan to the KIR classes the launch uses.
#[test]
fn causal_attention_call_is_read_by_the_fused_consumer() {
    let (types, mut air) = attention_fixture(BuiltinAttentionPolicy::Causal);
    let bindings = &mut air.functions[0].body.bindings;
    let ty = bindings[0].ty;
    let span = bindings[0].span;
    bindings.insert(
        1,
        AirBinding {
            value: AirValueId(6),
            expr: AirExpr::Copy(AirValueId(3)),
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    bindings.insert(
        2,
        AirBinding {
            value: AirValueId(7),
            expr: AirExpr::Unary {
                op: AirUnOp::Neg,
                operand: AirValueId(6),
            },
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    if let AirExpr::TensorOp { args, .. } = &mut bindings[3].expr {
        args[3] = AirValueId(7);
    }
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("causal attention should lower");
    let (emission, plan) = fused_attention_emission(&types, mir);
    assert!(matches!(plan, CollectionKernelPlan::BatchedAttention(_)));
    let operands = attention_operands(&emission, &plan).expect("operands");
    assert_eq!(
        operands.cursor, None,
        "the scale is not consumed as the invocation cursor"
    );
    assert_eq!(operands.scale, ScaleOperand::Literal(-0.125));
    let elems = emission
        .signature
        .resources()
        .filter(|resource| resource.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|resource| (resource.binding, radix_kir::ScalarType::F32))
        .collect();
    let spec =
        attention_spec("attention", &plan, &operands, &elems, Determinism::Bounded).expect("spec");
    assert_eq!((spec.kv_heads, spec.q_per_kv, spec.head_dim), (2, 2, 4));
    let classes = lower_attention_kernel(
        "attention",
        &plan,
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the fused attention kernel lowers");
    assert_eq!(classes.len(), 1);
    radix_kir::validate(&classes[0], &Target::metal()).expect("the KIR validates");
    check_attention_output(&classes[0], &operands, None, -0.125, -0.125);
}

/// A run-time scale stays the caller's scalar place: the fused consumer binds
/// it as an f32 kernel resource, and the supplied value reaches the computed
/// attention output.
#[test]
fn a_runtime_scale_is_bound_by_the_fused_consumer() {
    let (types, air) = attention_fixture_with_scale(BuiltinAttentionPolicy::Causal, None);
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("a run-time scale lowers");
    let call = mir.functions[0].blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. }
                if call.intrinsic
                    == MirIntrinsic::Collection(
                        radix_mir::MirCollectionOp::TensorBatchedAttention,
                    ) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("fused attention call");
    assert_eq!(call.args.len(), 10, "[q, k, v, scale] + kind + five axes");
    let scale_local = mir.functions[0].params[3].local;
    assert!(
        matches!(&call.args[3], MirOperand::Place(place) if place.base == MirPlaceBase::Local(scale_local) && place.projections.is_empty()),
        "the caller's scale is the fourth operand, got {:?}",
        call.args[3]
    );
    let (emission, plan) = fused_attention_emission(&types, mir);
    let operands = attention_operands(&emission, &plan).expect("operands");
    let ScaleOperand::Binding(scale) = operands.scale else {
        panic!("a run-time scale must be bound, got {:?}", operands.scale);
    };
    let elems = emission
        .signature
        .resources()
        .filter(|resource| resource.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|resource| (resource.binding, radix_kir::ScalarType::F32))
        .collect();
    let spec =
        attention_spec("attention", &plan, &operands, &elems, Determinism::Bounded).expect("spec");
    assert_eq!((spec.kv_heads, spec.q_per_kv, spec.head_dim), (2, 2, 4));
    assert_eq!(
        spec.scale,
        radix_kir_lower::attention::AttentionScale::Scalar(radix_kir_lower::recipes::buffer_name(
            scale
        ))
    );
    let classes = lower_attention_kernel(
        "attention",
        &plan,
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the fused attention kernel lowers");
    radix_kir::validate(&classes[0], &Target::metal()).expect("the KIR validates");
    for scale_value in [0.5_f32, -0.125] {
        check_attention_output(
            &classes[0],
            &operands,
            Some(scale),
            scale_value,
            scale_value,
        );
    }
}

fn check_attention_output(
    class: &radix_kir::Program,
    operands: &radix_kir_lower::attention_operands::AttentionOperands,
    scale_binding: Option<u32>,
    input_value: f32,
    scale_value: f32,
) {
    let name = radix_kir_lower::recipes::buffer_name;
    let q: Vec<f32> = (0..48)
        .map(|index| {
            if index % 4 == 0 {
                ((index / 4) % 3 + 1) as f32
            } else {
                0.0
            }
        })
        .collect();
    let k: Vec<f32> = (0..24)
        .map(|index| {
            if index % 4 == 0 {
                ((index / 4) % 3 + 1) as f32
            } else {
                0.0
            }
        })
        .collect();
    let v: Vec<f32> = (0..24)
        .map(|index| (((index / 4) % 3) * 10 + index % 4) as f32)
        .collect();
    {
        let mut mem = radix_kir_oracle::Memory::new()
            .with_buffer(&name(operands.q), radix_kir_oracle::Buffer::from_f32(&q))
            .with_buffer(&name(operands.k), radix_kir_oracle::Buffer::from_f32(&k))
            .with_buffer(&name(operands.v), radix_kir_oracle::Buffer::from_f32(&v))
            .with_buffer(
                &name(operands.out),
                radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F32, 48),
            );
        if let Some(scale) = scale_binding {
            mem = mem.with_scalar(&name(scale), radix_kir_oracle::Value::F32(input_value));
        }
        radix_kir_oracle::run(class, &mut mem).expect("CPU KIR oracle");
        let got = mem.buffer(&name(operands.out)).expect("output").f32s();
        for row in 0..3_usize {
            let weights: Vec<f64> = (0..=row)
                .map(|token| {
                    (f64::from(scale_value) * (row as f64 + 1.0) * (token as f64 + 1.0)).exp()
                })
                .collect();
            let total: f64 = weights.iter().sum();
            for head in 0..4_usize {
                let group = head / 2;
                for d in 0..4_usize {
                    let expected: f64 = weights
                        .iter()
                        .enumerate()
                        .map(|(token, weight)| weight * f64::from(v[(group * 3 + token) * 4 + d]))
                        .sum::<f64>()
                        / total;
                    let index = row * 16 + head * 4 + d;
                    assert!(
                        (f64::from(got[index]) - expected).abs() < 1e-5,
                        "scale {scale_value}, row {row}, head {head}, element {d}: {} vs {expected}",
                        got[index]
                    );
                }
            }
        }
    }
}

/// Lower the fixture MIR through the fused consumer to validated KIR classes,
/// the operands, and the caller's scale scalar binding.
fn computed_scale_kernel(
    types: &TypeTable,
    mir: radix_mir::MirProgram,
) -> (
    Vec<radix_kir::Program>,
    radix_kir_lower::attention_operands::AttentionOperands,
    u32,
) {
    let (emission, plan) = fused_attention_emission(types, mir);
    let operands = attention_operands(&emission, &plan).expect("computed operands");
    let elems = emission
        .signature
        .resources()
        .filter(|resource| resource.kind == radix_mir::MirKernelResourceKind::StorageBuffer)
        .map(|resource| (resource.binding, radix_kir::ScalarType::F32))
        .collect();
    let classes = lower_attention_kernel(
        "attention",
        &plan,
        &operands,
        &elems,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("computed scale kernel");
    radix_kir::validate(&classes[0], &Target::metal()).expect("KIR validates");
    let scale = emission
        .signature
        .extra_inputs
        .iter()
        .find(|r| r.source_local == Some(emission.function.params[3].local))
        .unwrap()
        .binding;
    (classes, operands, scale)
}

#[test]
fn a_computed_runtime_scale_reaches_attention() {
    let (types, mut air) = attention_fixture_with_scale(BuiltinAttentionPolicy::Causal, None);
    let ty = air.functions[0].params[3].ty;
    let bindings = &mut air.functions[0].body.bindings;
    let span = bindings[0].span;
    bindings.insert(
        0,
        AirBinding {
            value: AirValueId(6),
            expr: AirExpr::Copy(AirValueId(5)),
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    bindings.insert(
        1,
        AirBinding {
            value: AirValueId(7),
            expr: AirExpr::Binary {
                op: AirBinOp::Mul,
                lhs: AirValueId(6),
                rhs: AirValueId(5),
            },
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    if let AirExpr::TensorOp { args, .. } = &mut bindings[2].expr {
        args[3] = AirValueId(7);
    }
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("computed scale lowers");
    let (classes, operands, scale) = computed_scale_kernel(&types, mir);
    for input in [0.5_f32, -0.75] {
        check_attention_output(&classes[0], &operands, Some(scale), input, input * input);
    }
}

/// A scale computed inside a nested AIR block — a producer outside the call's
/// own binding list — flattens into the statement stream and reaches the fused
/// computation: the kernel computes with `s * s` from the caller's scalar.
#[test]
fn a_scale_computed_in_a_nested_block_reaches_attention() {
    let (types, mut air) = attention_fixture_with_scale(BuiltinAttentionPolicy::Causal, None);
    let ty = air.functions[0].params[3].ty;
    let span = air.functions[0].body.span;
    air.functions[0].body.bindings.insert(
        0,
        AirBinding {
            value: AirValueId(3),
            expr: AirExpr::Block(Box::new(AirBlock::new(
                vec![
                    AirBinding {
                        value: AirValueId(6),
                        expr: AirExpr::Copy(AirValueId(5)),
                        ty,
                        span,
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: AirValueId(7),
                        expr: AirExpr::Binary {
                            op: AirBinOp::Mul,
                            lhs: AirValueId(6),
                            rhs: AirValueId(5),
                        },
                        ty,
                        span,
                        role: AirOriginRole::Primal,
                    },
                ],
                Some(AirValueId(7)),
                span,
            ))),
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    if let AirExpr::TensorOp { args, .. } = &mut air.functions[0].body.bindings[1].expr {
        args[3] = AirValueId(3);
    }
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("a nested-block scale lowers");
    let (classes, operands, scale) = computed_scale_kernel(&types, mir);
    for input in [0.5_f32, -0.75] {
        check_attention_output(&classes[0], &operands, Some(scale), input, input * input);
    }
}

/// A literal scale computed inside a nested block still crosses as the exact
/// float constant, and its flattened definitions are removed as dead.
#[test]
fn a_literal_scale_from_a_nested_block_still_inlines() {
    let (types, mut air) = attention_fixture(BuiltinAttentionPolicy::Causal);
    let block = &mut air.functions[0].body;
    let ty = block.bindings[0].ty;
    let span = block.span;
    block.bindings[0].expr = AirExpr::Block(Box::new(AirBlock::new(
        vec![AirBinding {
            value: AirValueId(6),
            expr: AirExpr::Literal(AirLiteral::Float(0.125)),
            ty,
            span,
            role: AirOriginRole::Primal,
        }],
        Some(AirValueId(6)),
        span,
    )));
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("nested literal scale lowers");
    let statements = &mir.functions[0].blocks[0].statements;
    assert_eq!(
        statements.len(),
        1,
        "nested literal defs fold and are removed as dead"
    );
    assert!(
        matches!(&statements[0].kind, MirStatementKind::RuntimeCall { call, .. }
            if call.args[3] == MirOperand::Constant(MirConstant::Float(0.125))),
        "the nested-block literal crosses as the exact constant"
    );
    radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types))
        .expect("MIR validates");
}

/// Branching scale production still needs MIR CFG: refused fail-closed under
/// the not-yet issue identity, never silently dropped or mis-lowered.
#[test]
fn a_branching_scale_form_is_still_refused_by_name() {
    let (types, mut air) = attention_fixture_with_scale(BuiltinAttentionPolicy::Causal, None);
    let ty = air.functions[0].params[3].ty;
    let span = air.functions[0].body.span;
    air.functions[0].body.bindings.insert(
        0,
        AirBinding {
            value: AirValueId(3),
            expr: AirExpr::Literal(AirLiteral::Bool(true)),
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    air.functions[0].body.bindings.insert(
        1,
        AirBinding {
            value: AirValueId(7),
            expr: AirExpr::If {
                cond: AirValueId(3),
                then_block: Box::new(AirBlock::new(Vec::new(), Some(AirValueId(5)), span)),
                else_block: None,
            },
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    if let AirExpr::TensorOp { args, .. } = &mut air.functions[0].body.bindings[2].expr {
        args[3] = AirValueId(7);
    }
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let error = to_mir_program(&air, &context).expect_err("branching scale is refused");
    assert!(
        error
            .iter()
            .any(|e| e.issue == "air_to_mir_unsupported_not_yet"),
        "named refusal, got {error:?}"
    );
}

#[test]
fn unrelated_runtime_computation_is_not_discarded() {
    let (types, mut air) = attention_fixture_with_scale(BuiltinAttentionPolicy::Causal, None);
    let ty = air.functions[0].params[3].ty;
    let bindings = &mut air.functions[0].body.bindings;
    let span = bindings[0].span;
    bindings.insert(
        0,
        AirBinding {
            value: AirValueId(6),
            expr: AirExpr::Unary {
                op: AirUnOp::Neg,
                operand: AirValueId(5),
            },
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("attention lowers");
    let (emission, plan) = fused_attention_emission(&types, mir);
    assert!(
        attention_operands(&emission, &plan).is_err(),
        "unrelated computation must not be silently erased"
    );
}

// The emitted call must be read as attention: its scale as a constant or a
// scalar place, never as the invocation cursor. Adapt the result to the
// output-parameter ABI, retaining every emitted statement.
fn fused_attention_emission(
    types: &TypeTable,
    mut mir: radix_mir::MirProgram,
) -> (KernelEmission, CollectionKernelPlan) {
    let source = &mir.functions[0];
    let statement = source.blocks[0]
        .statements
        .iter()
        .find(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic
                        == MirIntrinsic::Collection(
                            radix_mir::MirCollectionOp::TensorBatchedAttention
                        )
            )
        })
        .cloned()
        .expect("the bridge emitted the fused call");
    let destination = match &statement.kind {
        MirStatementKind::RuntimeCall {
            destination: Some(destination),
            ..
        } => destination.clone(),
        other => panic!("unexpected statement {other:?}"),
    };
    let MirPlaceBase::Local(output) = destination.base else {
        panic!("a plain local destination, got {destination:?}");
    };
    debug_assert!(destination.projections.is_empty());
    let out_ty = source
        .locals
        .iter()
        .find(|local| local.id == output)
        .expect("the destination local")
        .ty;
    let span = statement.span;
    let params = source
        .params
        .iter()
        .cloned()
        .chain(std::iter::once(radix_mir::MirParam {
            local: output,
            name: None,
            ty: out_ty,
            mode: radix_mir::MirParamMode::Owned,
            span,
        }))
        .collect::<Vec<_>>();
    let locals = source.locals.clone();
    let function = radix_mir::MirFunction {
        id: source.id,
        source: source.source,
        name: source.name,
        params,
        locals,
        temps: source.temps.clone(),
        blocks: vec![radix_mir::MirBlock {
            id: radix_mir::MirBlockId(0),
            statements: source.blocks[0].statements.clone(),
            terminator: radix_mir::MirTerminator {
                kind: radix_mir::MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: radix_mir::MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: mir.functions[0].span,
    };
    mir.functions[0] = function;
    let validation = radix_mir::MirValidationContext::new(types);
    let validated = radix_mir::ValidatedMir::new(mir, validation).expect("the MIR validates");
    let function = &validated.program().functions[0];
    let decomposition =
        radix_kir_lower::decompose_kernel_function(function, validated.validation())
            .expect("decomposition");
    assert_eq!(decomposition.subchains.len(), 1);
    let contract = radix_mir::abi::collection_op_contract(function, validated.validation())
        .expect("contract")
        .expect("an attention contract");
    let signature = radix_kir_lower::device_program_plans::subchain_signature_for_emission(
        function,
        &contract,
        validated.validation(),
        &[],
    )
    .expect("signature");
    let plan = radix_kir_lower::device_program_plans::kernel_plan_for_function(
        function,
        &signature,
        validated.validation(),
    )
    .expect("plan")
    .expect("a batched attention plan");
    let emission = KernelEmission {
        function: function.clone(),
        signature,
        types: None,
    };
    (emission, plan)
}

#[test]
fn full_attention_policy_fails_closed_at_lowering() {
    let (types, air) = attention_fixture(BuiltinAttentionPolicy::Full);
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let error = to_mir_program(&air, &context).expect_err("full attention has no kernel");
    assert!(
        error
            .iter()
            .any(|e| e.issue == "attention_policy_full_unsupported"),
        "named refusal, got {error:?}"
    );
}

// Uses on either side of attention and the return keep their definitions.
#[test]
fn attention_scale_shared_uses_remain_defined() {
    let (types, mut air) = attention_fixture(BuiltinAttentionPolicy::Causal);
    let block = &mut air.functions[0].body;
    let ty = block.bindings[0].ty;
    let span = block.span;
    block.bindings.insert(
        1,
        AirBinding {
            value: AirValueId(6),
            expr: AirExpr::Copy(AirValueId(3)),
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    block.bindings.push(AirBinding {
        value: AirValueId(7),
        expr: AirExpr::Copy(AirValueId(3)),
        ty,
        span,
        role: AirOriginRole::Primal,
    });
    block.result = Some(AirValueId(7));
    air.functions[0].return_ty = ty;
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("shared scale lowers");
    let statements = &mir.functions[0].blocks[0].statements;
    assert_eq!(statements.len(), 4, "literal and both uses must remain");
    assert!(
        matches!(&statements[0].kind, MirStatementKind::Assign { value, .. } if matches!(value.kind, radix_mir::MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.125)))))
    );
    radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types))
        .expect("shared scale MIR validates");
}

#[test]
fn attention_scale_chain_preserves_a_shared_parent() {
    let (types, mut air) = attention_fixture(BuiltinAttentionPolicy::Causal);
    let block = &mut air.functions[0].body;
    let ty = block.bindings[0].ty;
    let span = block.span;
    block.bindings.insert(
        1,
        AirBinding {
            value: AirValueId(6),
            expr: AirExpr::Unary {
                op: AirUnOp::Neg,
                operand: AirValueId(3),
            },
            ty,
            span,
            role: AirOriginRole::Primal,
        },
    );
    if let AirExpr::TensorOp { args, .. } = &mut block.bindings[2].expr {
        args[3] = AirValueId(6);
    }
    block.result = Some(AirValueId(3));
    air.functions[0].return_ty = ty;
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&air, &context).expect("shared parent lowers");
    let statements = &mir.functions[0].blocks[0].statements;
    assert_eq!(
        statements.len(),
        2,
        "dead negation is removed, returned literal remains"
    );
    assert!(
        matches!(&statements[0].kind, MirStatementKind::Assign { value, .. } if matches!(value.kind, radix_mir::MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(0.125)))))
    );
    radix_mir::ValidatedMir::new(mir, radix_mir::MirValidationContext::new(&types))
        .expect("returned literal MIR validates");
}
