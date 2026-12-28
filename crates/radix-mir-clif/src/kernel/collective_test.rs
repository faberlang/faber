//! Execute the generated entries with poisoned outputs, including cancellation,
//! empty scans, exclusive/reverse traversal, and intermediate binary32 rounding.

use super::abi;

use super::*;
use crate::kernel::lower::inspect_chunk;
use radix_lexer::{Interner, Span};
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

#[derive(Clone, Copy)]
enum Probe {
    Copy,
    Fill,
    FillTensor {
        /// A rank-one receiver filled by a rank-zero fill tensor (otherwise a
        /// rank-two receiver filled by rank-one rows).
        scalar_rows: bool,
        /// The fill's extent reads the column scalar, so its shape mismatches
        /// the receiver's prefix at run time (with `scalar_rows`, the fill
        /// carries a whole extra axis instead and declines at compile).
        mismatched: bool,
    },
    Transpose,
    UnaryExp,
    TypedExp,
    Product,
    Lift,
    MaskSelect {
        threshold: f64,
        op: MirLiftOp,
        reverse: bool,
    },
    MaskInput,
    LiftScalar {
        op: MirLiftOp,
    },
    LiftPair {
        op: MirLiftOp,
    },
    DeclaredSum,
    CollectionSum,
    Scan {
        exclusive: bool,
        reverse: bool,
        guarded: bool,
        guarded_key: bool,
    },
    /// A select with rank-zero tensor operands: which argument slot holds the
    /// rank-zero tensor decides the probe (or a rank-two branch declines).
    BroadcastSelect(BroadcastRole),
    /// A select whose rank-zero mask precedes a gather result: the domain is
    /// the gather's result shape, whose cell count differs from the table's.
    GatherBroadcast,
    /// A rank-1 i32 id vector gathered through a rank-2 f32 table, written
    /// straight to the output. `exp` adds `exp(source)` to the gather, so an
    /// overflowing exp faults before a bad id is reached.
    Gather {
        exp: bool,
    },
}

#[derive(Clone, Copy)]
enum BroadcastRole {
    /// The mask is a rank-zero comparison; it broadcasts across the tensor
    /// branch, which carries the domain as the first select argument.
    ZeroMask,
    /// The yes branch is a rank-zero tensor, the select's middle argument.
    ZeroYes,
    /// The no branch is a rank-zero tensor, the select's last argument.
    ZeroNo,
    /// The mask ORs a tensor comparison with a rank-zero flag comparison.
    MixedMask,
    /// The yes branch is rank two: a compile-time rank mismatch, never a run.
    RankClash,
}

fn compile(probe: Probe) -> LaneKernelJit {
    compile_with_width(probe, false)
}

/// Build the probe's `LaneKernelRequest` and hand it to `finish`: the
/// compiled entry, or a test-side IR inspection of the same lowering.
fn with_request<T>(
    probe: Probe,
    wide: bool,
    finish: impl FnOnce(&LaneKernelRequest<'_>) -> T,
) -> T {
    with_request_ids_width(probe, wide, NumericWidth::I32, finish)
}

fn with_request_ids_width<T>(
    probe: Probe,
    wide: bool,
    ids_width: NumericWidth,
    finish: impl FnOnce(&LaneKernelRequest<'_>) -> T,
) -> T {
    with_request_mode(probe, wide, ids_width, false, finish)
}

fn with_request_mode<T>(
    probe: Probe,
    wide: bool,
    ids_width: NumericWidth,
    in_place: bool,
    finish: impl FnOnce(&LaneKernelRequest<'_>) -> T,
) -> T {
    let span = Span::default();
    let mut types = TypeTable::new();
    let (width, codec) = if wide {
        (NumericWidth::F64, CellCodec::F64)
    } else {
        (NumericWidth::F32, CellCodec::F32)
    };
    let element = types.sized_numeric(Primitive::Float, width);
    let float = MirType::semantic(element);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let dims: &[u64] = if matches!(
        probe,
        Probe::Transpose
            | Probe::FillTensor {
                scalar_rows: false,
                ..
            }
    ) {
        if in_place { &[2, 2] } else { &[2, 3] }
    } else if matches!(probe, Probe::GatherBroadcast | Probe::Gather { .. }) {
        &[2, 2]
    } else {
        &[4]
    };
    let axes = dims
        .iter()
        .map(|n| types.intern_index(IndexExpr::Literal(*n)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(axes));
    let tensor = MirType::semantic(types.tensor_with_shape(element, shape));
    let result_tensor = if matches!(probe, Probe::Transpose) {
        let axes = dims
            .iter()
            .rev()
            .map(|n| types.intern_index(IndexExpr::Literal(*n)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        MirType::semantic(types.tensor_with_shape(element, shape))
    } else {
        tensor
    };
    let bool_element = types.primitive(Primitive::Bool);
    let bool_tensor = MirType::semantic(types.tensor_with_shape(bool_element, shape));
    // A rank-zero tensor carries one cell with no axes: the select broadcast
    // operand. The rank-two type has no broadcast against a rank-one mask.
    let point_shape = types.intern_index(IndexExpr::Tuple(Vec::new()));
    let point = MirType::semantic(types.tensor_with_shape(element, point_shape));
    let bool_point = MirType::semantic(types.tensor_with_shape(bool_element, point_shape));
    let clash_axes = [2_u64, 3]
        .iter()
        .map(|n| types.intern_index(IndexExpr::Literal(*n)))
        .collect();
    let clash_shape = types.intern_index(IndexExpr::Tuple(clash_axes));
    let clash = MirType::semantic(types.tensor_with_shape(element, clash_shape));
    // The gather broadcast's operands: a rank-two table of three rows and a
    // rank-one u32 id vector of two ids, so the gather result holds fewer
    // cells than the table it reads.
    let table_axes = [3_u64, 2]
        .iter()
        .map(|n| types.intern_index(IndexExpr::Literal(*n)))
        .collect();
    let table_shape = types.intern_index(IndexExpr::Tuple(table_axes));
    let gather_table = MirType::semantic(types.tensor_with_shape(element, table_shape));
    let ids_element = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let ids_axes = [2_u64]
        .iter()
        .map(|n| types.intern_index(IndexExpr::Literal(*n)))
        .collect();
    let ids_shape = types.intern_index(IndexExpr::Tuple(ids_axes));
    let gather_ids = MirType::semantic(types.tensor_with_shape(ids_element, ids_shape));
    // The plain gather probe normally takes i32 ids; alternate widths exercise
    // the validator before a kernel request can be constructed.
    let ids_element = types.sized_numeric(Primitive::Int, ids_width);
    let gather_probe_ids = MirType::semantic(types.tensor_with_shape(ids_element, ids_shape));
    // The row fill operand: rank-one rows of the receiver's last axis, or one
    // rank-zero cell expanding across a rank-one receiver.
    let fill_tensor = if let Probe::FillTensor { scalar_rows, .. } = probe {
        let axes = if scalar_rows {
            Vec::new()
        } else {
            vec![types.intern_index(IndexExpr::Literal(2))]
        };
        let shape = types.intern_index(IndexExpr::Tuple(axes));
        MirType::semantic(types.tensor_with_shape(element, shape))
    } else {
        tensor
    };
    let local = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    let param = |id, ty| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Ref,
        span,
    };
    let scalar_result = matches!(probe, Probe::DeclaredSum | Probe::CollectionSum);
    let two_tensor = matches!(
        probe,
        Probe::LiftPair { .. }
            | Probe::MaskSelect { .. }
            | Probe::MaskInput
            | Probe::FillTensor { .. }
            | Probe::BroadcastSelect(_)
    );
    let input_ty = if matches!(probe, Probe::MaskInput) {
        bool_tensor
    } else if matches!(probe, Probe::BroadcastSelect(BroadcastRole::ZeroMask)) {
        point
    } else if matches!(probe, Probe::GatherBroadcast | Probe::Gather { .. }) {
        gather_table
    } else {
        tensor
    };
    let result_ty = if scalar_result { float } else { result_tensor };
    // The second tensor parameter's type: rank zero for the broadcast branch
    // probes, rank two for the clash decline, the receiver's shape otherwise.
    let second_ty = match probe {
        Probe::FillTensor { .. } => fill_tensor,
        Probe::GatherBroadcast => gather_ids,
        Probe::Gather { .. } => gather_probe_ids,
        Probe::BroadcastSelect(
            BroadcastRole::ZeroYes | BroadcastRole::ZeroNo | BroadcastRole::MixedMask,
        ) => point,
        Probe::BroadcastSelect(BroadcastRole::RankClash) => clash,
        _ => tensor,
    };
    let mut statements = Vec::new();
    let mut functions = Vec::new();
    let intrinsic = match probe {
        Probe::Copy
        | Probe::UnaryExp
        | Probe::MaskSelect { .. }
        | Probe::MaskInput
        | Probe::BroadcastSelect(_)
        | Probe::GatherBroadcast
        | Probe::Gather { .. } => None,
        Probe::Fill | Probe::FillTensor { .. } => {
            Some(MirIntrinsic::Collection(MirCollectionOp::TensorFill))
        }
        Probe::Transpose => Some(MirIntrinsic::Collection(MirCollectionOp::TensorTranspose)),
        Probe::TypedExp => Some(MirIntrinsic::Collection(MirCollectionOp::TensorMath(
            radix_types::MirMathFunction::Exp,
        ))),
        Probe::Product => Some(MirIntrinsic::Collection(MirCollectionOp::TensorMul)),
        Probe::Lift => Some(MirIntrinsic::TensorLift(MirLiftOp::Mul)),
        Probe::LiftScalar { op } => Some(MirIntrinsic::TensorLift(op)),
        Probe::LiftPair { op } => Some(MirIntrinsic::TensorLift(op)),
        Probe::CollectionSum => Some(MirIntrinsic::Collection(MirCollectionOp::Sum)),
        Probe::DeclaredSum => Some(MirIntrinsic::ThreadReduce(MirFilumReduceOp {
            virtual_domain: None,
            ordered: false,
            op: MirReduceOp::Sum,
            form: MirFilumForm::Declared,
            filum_binder: None,
            term_binder: MirLocalId(1),
            term_binder_name: None,
            coordinates: vec![MirFilumCoordinate {
                local: MirLocalId(2),
                name: None,
            }],
            lane_width: 32,
            term_body: vec![],
            term_captures: None,
            term_result: MirLocalId(1),
            term_ty: float,
            group: None,
        })),
        Probe::Scan {
            exclusive,
            reverse,
            guarded,
            guarded_key,
        } => {
            functions.push(MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![param(0, integer), param(1, float)],
                locals: vec![],
                temps: if guarded {
                    vec![MirTemp {
                        id: MirTempId(0),
                        ty: float,
                        span,
                    }]
                } else {
                    vec![]
                },
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: if guarded {
                        vec![MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Unary {
                                        op: MirUnOp::Exp,
                                        operand: local(1),
                                    },
                                    ty: float,
                                    span,
                                },
                            },
                            span,
                        }]
                    } else {
                        vec![]
                    },
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(if guarded {
                            MirOperand::Temp(MirTempId(0))
                        } else {
                            local(1)
                        })),
                        span,
                    },
                    span,
                }],
                return_ty: float,
                error_ty: None,
                is_async: false,
                is_generator: false,
                is_arena: false,
                shader_stage: None,
                span,
            });
            if guarded_key {
                functions.push(MirFunction {
                    id: MirFunctionId(2),
                    source: None,
                    name: None,
                    params: vec![param(0, integer)],
                    locals: vec![],
                    temps: vec![MirTemp {
                        id: MirTempId(0),
                        ty: integer,
                        span,
                    }],
                    blocks: vec![MirBlock {
                        id: MirBlockId(0),
                        statements: vec![MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(MirTempId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    ty: integer,
                                    span,
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Mod,
                                        lhs: local(0),
                                        rhs: MirOperand::Constant(MirConstant::Int(2)),
                                    },
                                },
                            },
                            span,
                        }],
                        terminator: MirTerminator {
                            kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                            span,
                        },
                        span,
                    }],
                    return_ty: integer,
                    error_ty: None,
                    is_async: false,
                    is_generator: false,
                    is_arena: false,
                    shader_stage: None,
                    span,
                });
            }
            Some(MirIntrinsic::Scan(MirScanOp {
                ordered: false,
                op: MirReduceOp::Sum,
                total: if exclusive {
                    MirScanTotal::Exclusive
                } else {
                    MirScanTotal::Inclusive
                },
                reverse,
                rank: 1,
                term_ty: float,
                result_element_ty: float,
                term_captures: 0,
                group: guarded_key.then(|| MirScanGroupOp {
                    axes: vec![MirScanGroupAxis {
                        min: 0,
                        extent: 2,
                        key_ty: integer,
                        captures: 0,
                    }],
                }),
            }))
        }
    };
    if let Some(intrinsic) = intrinsic {
        let mut args = vec![local(0)];
        if matches!(
            probe,
            Probe::Product | Probe::Lift | Probe::LiftScalar { .. } | Probe::Fill
        ) {
            args.push(MirOperand::Constant(MirConstant::Float(
                1.0 + 2_f64.powi(-24),
            )));
        }
        if matches!(probe, Probe::LiftPair { .. } | Probe::FillTensor { .. }) {
            args.push(local(1));
        }
        if let Probe::Scan { guarded_key, .. } = probe {
            args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                1,
            ))));
            if guarded_key {
                args.push(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                    2,
                ))));
            }
        }
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(0))),
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty: result_ty,
                },
            },
            span,
        });
    }
    if matches!(probe, Probe::MaskSelect { .. } | Probe::MaskInput) {
        let temp = |id| MirOperand::Temp(MirTempId(id));
        let constant = |value| MirOperand::Constant(MirConstant::Float(value));
        let (mask, reverse) = if let Probe::MaskSelect {
            threshold,
            op,
            reverse,
        } = probe
        {
            statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(op),
                        args: vec![local(0), constant(threshold)],
                        return_ty: bool_tensor,
                    },
                },
                span,
            });
            (temp(0), reverse)
        } else {
            (local(0), false)
        };
        for (id, op, args, return_ty) in [
            (1, MirLiftOp::Not, vec![mask.clone()], bool_tensor),
            (2, MirLiftOp::Or, vec![mask.clone(), temp(1)], bool_tensor),
            (3, MirLiftOp::And, vec![mask, temp(2)], bool_tensor),
            (
                4,
                MirLiftOp::Select,
                if reverse {
                    vec![temp(3), constant(0.0), local(1)]
                } else {
                    vec![temp(3), local(1), constant(0.0)]
                },
                tensor,
            ),
        ] {
            statements.push(MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(id))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(op),
                        args,
                        return_ty,
                    },
                },
                span,
            });
        }
    }
    if let Probe::BroadcastSelect(role) = probe {
        let temp = |id| MirOperand::Temp(MirTempId(id));
        let constant = |value| MirOperand::Constant(MirConstant::Float(value));
        let mut call =
            |id: u32, intrinsic: MirIntrinsic, args: Vec<MirOperand>, return_ty: MirType| {
                statements.push(MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(id))),
                        call: MirRuntimeCall {
                            intrinsic,
                            args,
                            return_ty,
                        },
                    },
                    span,
                });
            };
        // The tensor half of the mask; the rank-zero flag ORs into it when mixed.
        call(
            0,
            MirIntrinsic::TensorLift(MirLiftOp::Gt),
            vec![local(0), constant(0.0)],
            if matches!(role, BroadcastRole::ZeroMask) {
                bool_point
            } else {
                bool_tensor
            },
        );
        if matches!(role, BroadcastRole::MixedMask) {
            call(
                1,
                MirIntrinsic::TensorLift(MirLiftOp::Gt),
                vec![local(1), constant(0.0)],
                bool_point,
            );
            call(
                2,
                MirIntrinsic::TensorLift(MirLiftOp::Or),
                vec![temp(0), temp(1)],
                bool_tensor,
            );
        }
        // The select: the mask (the OR when mixed), then its branches. The
        // rank-zero operand sits in each argument slot across the roles.
        let (mask, yes, no) = match role {
            BroadcastRole::ZeroMask | BroadcastRole::ZeroYes | BroadcastRole::RankClash => {
                (temp(0), local(1), constant(0.0))
            }
            BroadcastRole::ZeroNo => (temp(0), constant(0.0), local(1)),
            BroadcastRole::MixedMask => (temp(2), constant(3.0), constant(0.0)),
        };
        call(
            4,
            MirIntrinsic::TensorLift(MirLiftOp::Select),
            vec![mask, yes, no],
            tensor,
        );
    }
    if let Probe::Gather { exp } = probe {
        let temp = |id| MirOperand::Temp(MirTempId(id));
        let call = |id: u32, intrinsic: MirIntrinsic, args: Vec<MirOperand>| MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(id))),
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty: tensor,
                },
            },
            span,
        };
        statements.push(call(
            0,
            MirIntrinsic::Collection(MirCollectionOp::TensorGather),
            vec![local(0), local(1)],
        ));
        if exp {
            // The legacy unary exp form (not the TensorMath intrinsic) is
            // the one that faults on an overflow past the binary64 limit.
            statements.push(MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Unary {
                            op: MirUnOp::Exp,
                            operand: local(3),
                        },
                        ty: tensor,
                        span,
                    },
                },
                span,
            });
            statements.push(call(
                2,
                MirIntrinsic::TensorLift(MirLiftOp::Add),
                vec![temp(1), temp(0)],
            ));
        }
    }
    if matches!(probe, Probe::GatherBroadcast) {
        let mut call =
            |id: u32, intrinsic: MirIntrinsic, args: Vec<MirOperand>, return_ty: MirType| {
                statements.push(MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(id))),
                        call: MirRuntimeCall {
                            intrinsic,
                            args,
                            return_ty,
                        },
                    },
                    span,
                });
            };
        // The table holds three rows of two cells; the two ids pick two
        // rows, so the gather result holds fewer cells than the table.
        call(
            0,
            MirIntrinsic::Collection(MirCollectionOp::TensorGather),
            vec![local(0), local(1)],
            result_ty,
        );
        // The rank-zero mask precedes the gather result in the select's args.
        call(
            1,
            MirIntrinsic::TensorLift(MirLiftOp::Select),
            vec![
                local(2),
                MirOperand::Temp(MirTempId(0)),
                MirOperand::Constant(MirConstant::Float(0.0)),
            ],
            result_ty,
        );
    }
    if matches!(probe, Probe::UnaryExp) {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(MirTempId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Unary {
                        op: MirUnOp::Exp,
                        operand: local(0),
                    },
                    ty: tensor,
                    span,
                },
            },
            span,
        });
    }
    if matches!(probe, Probe::UnaryExp | Probe::TypedExp) {
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorAdd),
                    args: vec![
                        MirOperand::Temp(MirTempId(0)),
                        MirOperand::Constant(MirConstant::Float(1.0)),
                    ],
                    return_ty: result_ty,
                },
            },
            span,
        });
    }
    let result = if let Probe::Gather { exp } = probe {
        let id = if exp { 2 } else { 0 };
        MirOperand::Temp(MirTempId(id))
    } else if matches!(
        probe,
        Probe::MaskSelect { .. } | Probe::MaskInput | Probe::BroadcastSelect(_)
    ) {
        MirOperand::Temp(MirTempId(4))
    } else if matches!(
        probe,
        Probe::UnaryExp | Probe::TypedExp | Probe::GatherBroadcast
    ) {
        MirOperand::Temp(MirTempId(1))
    } else if matches!(probe, Probe::Copy) {
        local(0)
    } else {
        MirOperand::Temp(MirTempId(0))
    };
    if in_place {
        statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(90),
                    kind: MirValueKind::Operand(result.clone()),
                    ty: result_ty,
                    span,
                },
            },
            span,
        });
    }
    let void = MirType::semantic(types.primitive(Primitive::Void));
    functions.insert(
        0,
        MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: if let Probe::Gather { exp } = probe {
                let mut params = vec![param(0, gather_table), param(1, gather_probe_ids)];
                if exp {
                    params.push(param(3, tensor));
                }
                params
            } else if matches!(probe, Probe::GatherBroadcast) {
                vec![
                    param(0, gather_table),
                    param(1, gather_ids),
                    param(2, bool_point),
                ]
            } else if two_tensor {
                vec![
                    param(0, input_ty),
                    param(
                        1,
                        if matches!(probe, Probe::FillTensor { .. }) {
                            fill_tensor
                        } else {
                            second_ty
                        },
                    ),
                ]
            } else {
                vec![param(0, tensor)]
            },
            locals: if let Probe::Gather { exp } = probe {
                let mut locals = vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: gather_table,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: gather_probe_ids,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(2),
                        name: None,
                        ty: integer,
                        mutable: true,
                        span,
                    },
                ];
                if exp {
                    locals.push(MirLocal {
                        id: MirLocalId(3),
                        name: None,
                        ty: tensor,
                        mutable: false,
                        span,
                    });
                }
                locals
            } else if matches!(probe, Probe::GatherBroadcast) {
                vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: gather_table,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: gather_ids,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(2),
                        name: None,
                        ty: bool_point,
                        mutable: false,
                        span,
                    },
                ]
            } else {
                vec![
                    MirLocal {
                        id: MirLocalId(0),
                        name: None,
                        ty: input_ty,
                        mutable: false,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(1),
                        name: None,
                        ty: if matches!(probe, Probe::FillTensor { .. }) {
                            fill_tensor
                        } else if two_tensor {
                            second_ty
                        } else {
                            float
                        },
                        mutable: !two_tensor,
                        span,
                    },
                    MirLocal {
                        id: MirLocalId(2),
                        name: None,
                        ty: integer,
                        mutable: true,
                        span,
                    },
                ]
            },
            temps: (0..if matches!(
                probe,
                Probe::MaskSelect { .. } | Probe::MaskInput | Probe::BroadcastSelect(_)
            ) {
                5
            } else if matches!(probe, Probe::Gather { exp: true }) {
                3
            } else {
                2
            })
                .map(|id| MirTemp {
                    id: MirTempId(id),
                    ty: if matches!(probe, Probe::MaskSelect { .. } | Probe::MaskInput) && id < 4 {
                        bool_tensor
                    } else if let Probe::BroadcastSelect(role) = probe
                        && id < 4
                    {
                        match (id, role) {
                            (0, BroadcastRole::ZeroMask) | (1, BroadcastRole::MixedMask) => {
                                bool_point
                            }
                            _ => bool_tensor,
                        }
                    } else {
                        result_ty
                    },
                    span,
                })
                .collect(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(if in_place { None } else { Some(result) }),
                    span,
                },
                span,
            }],
            return_ty: if in_place { void } else { result_ty },
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        },
    );
    let validated = ValidatedMir::new(MirProgram { functions }, MirValidationContext::new(&types))
        .expect("valid collective probe");
    let interner = Interner::new();
    finish(&LaneKernelRequest {
        validated: &validated,
        types: &types,
        interner: &interner,
        function: MirFunctionId(0),
        params: {
            let mut params = vec![ParamSeed::Tensor {
                local: MirLocalId(0),
                binding: 0,
            }];
            if let Probe::Gather { exp } = probe {
                params.push(ParamSeed::Tensor {
                    local: MirLocalId(1),
                    binding: 1,
                });
                if exp {
                    params.push(ParamSeed::Tensor {
                        local: MirLocalId(3),
                        binding: 2,
                    });
                }
            } else if matches!(probe, Probe::GatherBroadcast) {
                params.push(ParamSeed::Tensor {
                    local: MirLocalId(1),
                    binding: 1,
                });
                params.push(ParamSeed::Tensor {
                    local: MirLocalId(2),
                    binding: 2,
                });
            } else if two_tensor {
                params.push(ParamSeed::Tensor {
                    local: MirLocalId(1),
                    binding: 1,
                });
            }
            params
        },
        bindings: {
            let mut bindings = vec![BindingFact::Tensor {
                codec: if matches!(probe, Probe::MaskInput) {
                    CellCodec::Bool
                } else {
                    codec
                },
                extent_args: match probe {
                    Probe::Transpose => vec![2, 3],
                    Probe::GatherBroadcast => vec![4, 5],
                    Probe::Gather { exp } => {
                        if exp {
                            vec![4, 5]
                        } else {
                            vec![3, 4]
                        }
                    }
                    Probe::FillTensor {
                        scalar_rows: false, ..
                    } => vec![3, 4],
                    Probe::FillTensor { .. } => vec![3],
                    Probe::LiftPair { .. } | Probe::MaskSelect { .. } | Probe::MaskInput => vec![3],
                    Probe::BroadcastSelect(BroadcastRole::ZeroMask) => Vec::new(),
                    Probe::BroadcastSelect(_) => vec![3],
                    _ => vec![2],
                },
            }];
            if two_tensor {
                let extent_args = match probe {
                    Probe::FillTensor {
                        scalar_rows: true,
                        mismatched: true,
                    } => vec![3, 4],
                    Probe::FillTensor {
                        mismatched: true, ..
                    } => vec![4],
                    Probe::FillTensor {
                        scalar_rows: true, ..
                    } => Vec::new(),
                    Probe::FillTensor { .. } => vec![3],
                    Probe::BroadcastSelect(
                        BroadcastRole::ZeroYes | BroadcastRole::ZeroNo | BroadcastRole::MixedMask,
                    ) => Vec::new(),
                    Probe::BroadcastSelect(BroadcastRole::RankClash) => vec![3, 4],
                    Probe::Gather { exp } => {
                        if exp {
                            vec![6]
                        } else {
                            vec![5]
                        }
                    }
                    _ => vec![4],
                };
                bindings.push(BindingFact::Tensor { codec, extent_args });
            }
            if matches!(probe, Probe::GatherBroadcast) {
                // Binding 1 holds the u32 id vector, binding 2 the rank-zero
                // bool mask cell. The extent scalars sit at bindings 4 and 5
                // (the table's rows and columns) and 6 (the id count).
                bindings.push(BindingFact::Tensor {
                    codec: CellCodec::U32,
                    extent_args: vec![6],
                });
                bindings.push(BindingFact::Tensor {
                    codec: CellCodec::Bool,
                    extent_args: Vec::new(),
                });
            }
            if let Probe::Gather { exp } = probe {
                // Binding 1 holds the i32 id vector; the exp operand's own
                // rank-2 source sits at binding 2 when present.
                bindings.push(BindingFact::Tensor {
                    codec: CellCodec::I32,
                    extent_args: vec![if exp { 6 } else { 5 }],
                });
                if exp {
                    bindings.push(BindingFact::Tensor {
                        codec,
                        extent_args: vec![7, 8],
                    });
                }
            }
            bindings.push(BindingFact::Output { codec });
            bindings.push(BindingFact::Scalar {
                codec: CellCodec::U32,
            });
            if matches!(
                probe,
                Probe::Transpose
                    | Probe::LiftPair { .. }
                    | Probe::MaskSelect { .. }
                    | Probe::MaskInput
                    | Probe::BroadcastSelect(_)
                    | Probe::FillTensor { .. }
                    | Probe::GatherBroadcast
                    | Probe::Gather { .. }
            ) {
                bindings.push(BindingFact::Scalar {
                    codec: CellCodec::U32,
                });
            }
            if matches!(probe, Probe::GatherBroadcast) {
                bindings.push(BindingFact::Scalar {
                    codec: CellCodec::U32,
                });
            }
            if matches!(probe, Probe::Gather { .. }) {
                // The id count, then the exp operand's two extents.
                bindings.push(BindingFact::Scalar {
                    codec: CellCodec::U32,
                });
                if matches!(probe, Probe::Gather { exp: true }) {
                    bindings.push(BindingFact::Scalar {
                        codec: CellCodec::U32,
                    });
                    bindings.push(BindingFact::Scalar {
                        codec: CellCodec::U32,
                    });
                }
            }
            bindings
        },
        recoverable: vec![],
        checked_slots: vec![],
    })
}

fn compile_with_width(probe: Probe, wide: bool) -> LaneKernelJit {
    with_request(probe, wide, |request| {
        compile_lane_kernel(request)
            .unwrap_or_else(|reason| panic!("native collective must compile: {reason}"))
    })
}

fn run(probe: Probe, input: &[f32], output_len: usize) -> ([u32; 3], Vec<f32>) {
    let extents = if matches!(probe, Probe::Transpose) {
        vec![2, 3]
    } else {
        vec![u32::try_from(input.len()).expect("small probe")]
    };
    run_shaped(probe, input, output_len, &extents)
}

fn run_pair(probe: Probe, left: &[f32], right: &[f32], output_len: usize) -> ([u32; 3], Vec<f32>) {
    let kernel = compile(probe);
    let mut output = vec![-99.0_f32; output_len];
    let extents = [
        u32::try_from(left.len()).expect("small probe"),
        u32::try_from(right.len()).expect("small probe"),
    ];
    let status = run_cells(&kernel, &[left, right], &mut output, &extents);
    (status, output)
}

fn run_shaped(
    probe: Probe,
    input: &[f32],
    output_len: usize,
    extents: &[u32],
) -> ([u32; 3], Vec<f32>) {
    let kernel = compile(probe);
    let mut output = vec![-99.0_f32; output_len];
    let status = run_cells(&kernel, &[input], &mut output, extents);
    (status, output)
}

fn run_cells<T>(
    kernel: &LaneKernelJit,
    inputs: &[&[T]],
    output: &mut [T],
    extents: &[u32],
) -> [u32; 3] {
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let mut args: Vec<abi::PackedArgRepr> = inputs
        .iter()
        .map(|input| read(input.as_ptr().cast(), std::mem::size_of_val(*input)))
        .collect();
    args.push(read(output.as_ptr().cast(), std::mem::size_of_val(output)));
    args.extend(
        extents
            .iter()
            .map(|extent| read(std::ptr::from_ref(extent).cast(), 4)),
    );
    let output_slot = inputs.len();
    args[output_slot].scratch = output.as_mut_ptr().cast();
    args[output_slot].element = u32::try_from(std::mem::size_of::<T>()).expect("small cell");
    let mut status = [99_u32; 3];
    // SAFETY: the descriptors and their read/scratch allocations outlive the native call;
    // only the disjoint output is writable, and status exposes exactly three words.
    unsafe {
        (kernel.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    status
}

#[test]
fn native_tensor_copy_publishes_every_cell_and_checks_output_length() {
    let input = [1.0, -0.0, -3.0, 4.0];
    let (status, result) = run(Probe::Copy, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(
        result.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
        input.map(f32::to_bits)
    );
    let (status, result) = run(Probe::Copy, &input, 3);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(result, [-99.0; 3]);
}

#[test]
fn tensor_lift_checks_each_operand_descriptor_against_the_domain() {
    let kernel = compile(Probe::LiftPair { op: MirLiftOp::Add });
    let left = [1.0_f32, 2.0, 3.0, 4.0];
    let short = [10.0_f32, 20.0];
    let mut output = [-99.0_f32; 4];
    let status = run_cells(&kernel, &[&left, &short], &mut output, &[4, 4]);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(output, [11.0, 22.0, -99.0, -99.0]);

    let long = [10.0_f32, 20.0, 30.0, 40.0, 50.0];
    let mut output = [-99.0_f32; 4];
    let status = run_cells(&kernel, &[&left, &long], &mut output, &[4, 4]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [11.0, 22.0, 33.0, 44.0]);
}

#[test]
fn the_copy_proof_selects_a_guard_free_fast_loop_beside_the_checked_one() {
    // The whole-tensor copy proves the loop once: the AND-ed flag (two
    // bands) branches to a flat unchecked loop whose body recomputes no
    // descriptor total, while the checked loop beside it keeps its per-cell
    // guards. The source total and reused target precheck join the checked
    // body's two guards for four udivs in all; the proof adds
    // two unsigned `ule` span compares against the two `uge` guards.
    let inspection = with_request(Probe::Copy, false, |request| {
        inspect_chunk(request).unwrap_or_else(|reason| panic!("copy inspection failed: {reason}"))
    });
    let ir = inspection.ir;
    assert_eq!(
        ir.matches("band").count(),
        2,
        "one AND-ed proof flag:\n{ir}"
    );
    assert_eq!(
        ir.matches("udiv").count(),
        4,
        "hoisted totals plus the checked body's guards:\n{ir}"
    );
    assert_eq!(
        ir.matches("icmp.i64 ule").count(),
        2,
        "the proof's span compares:\n{ir}"
    );
    assert_eq!(
        ir.matches("icmp.i64 uge").count(),
        2,
        "the checked loop keeps its guards:\n{ir}"
    );
}

/// The block labels a jump or branch line names.
fn jump_labels(line: &str) -> Vec<String> {
    line.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|word| {
            word.strip_prefix("block").is_some_and(|digits| {
                !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit())
            })
        })
        .map(str::to_owned)
        .collect()
}

/// The IR blocks the rank-2 fast loop reaches from its dispatch branch: the
/// outer row loop, the inner column loop and their exit, never the checked
/// loop beside them.
fn fast_loop_blocks(ir: &str) -> Vec<String> {
    let mut blocks: Vec<(String, String)> = Vec::new();
    for line in ir.lines() {
        if line.starts_with("block") && line.contains(':') {
            let label = line.split(['(', ':']).next().unwrap_or_default().to_owned();
            blocks.push((label, String::new()));
        } else if let Some((_, text)) = blocks.last_mut() {
            text.push_str(line);
            text.push('\n');
        }
    }
    let has_jump = |text: &str, label: &str| {
        text.lines()
            .filter(|line| line.contains("jump") || line.contains("brif"))
            .any(|line| jump_labels(line).iter().any(|named| named == label))
    };
    let body = blocks
        .iter()
        .find(|(_, text)| text.contains("urem"))
        .map(|(label, _)| label.clone())
        .expect("the checked loop takes a remainder");
    let head = blocks
        .iter()
        .find(|(label, text)| *label != body && has_jump(text, &body))
        .map(|(label, _)| label.clone())
        .expect("the checked loop head");
    let dispatch = blocks
        .iter()
        .find(|(label, text)| *label != head && has_jump(text, &head))
        .expect("the dispatch branch");
    let fast_head = dispatch
        .1
        .lines()
        .filter(|line| line.contains("brif"))
        .find_map(|line| jump_labels(line).into_iter().find(|named| *named != head))
        .expect("the fast loop branch");
    // The loop's own blocks are emitted after its head; the done block it
    // exits to is not, so a target numbered below the head ends the walk.
    let head_number = |label: &str| -> u32 {
        label
            .strip_prefix("block")
            .and_then(|digits| digits.parse().ok())
            .unwrap_or(u32::MAX)
    };
    let mut reached = vec![fast_head.clone()];
    let mut index = 0;
    while index < reached.len() {
        let label = reached[index].clone();
        index += 1;
        let text = &blocks
            .iter()
            .find(|(name, _)| *name == label)
            .expect("a reachable block")
            .1;
        for line in text
            .lines()
            .filter(|line| line.contains("jump") || line.contains("brif"))
        {
            for named in jump_labels(line) {
                let inside = named == fast_head || head_number(&named) >= head_number(&fast_head);
                if inside && named != head && !reached.contains(&named) {
                    reached.push(named);
                }
            }
        }
    }
    reached
        .iter()
        .map(|label| {
            blocks
                .iter()
                .find(|(name, _)| name == label)
                .map(|(_, text)| text.clone())
                .expect("a fast loop block")
        })
        .collect()
}

#[test]
fn gather_rank_two_f32_rejects_64_bit_ids_before_lowering() {
    for width in [NumericWidth::I64, NumericWidth::U64] {
        let result = std::panic::catch_unwind(|| {
            with_request_ids_width(Probe::Gather { exp: false }, false, width, |_| {
                panic!("64-bit gather ids reached lowering")
            });
        });
        let payload = result.expect_err("64-bit ids must be refused");
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .expect("validation panic message");
        assert!(
            message.contains("gather ids is not a tensor<i32 | u32, [n]>"),
            "unexpected refusal for {width:?}: {message}"
        );
    }
}

#[test]
fn rank_two_fast_loops_divide_no_cell_and_prove_their_extent_product() {
    // The nested row/column fast loop addresses every cell from the flat
    // index it carries, so the blocks it reaches hold no udiv/urem: those
    // stay in the checked loop beside it. The proof also gains the rank-2
    // conjunct, one overflow-checked `ext0*ext1 == count` compare.
    // Transpose: its size check, its proof, and the rank-2 conjunct.
    // Gather: its two proof products and the rank-2 conjunct.
    for (probe, products) in [
        (Probe::Transpose, 3),
        (Probe::GatherBroadcast, 3),
        (Probe::Gather { exp: false }, 3),
    ] {
        let inspection = with_request(probe, false, |request| {
            inspect_chunk(request)
                .unwrap_or_else(|reason| panic!("tensor inspection failed: {reason}"))
        });
        let ir = inspection.ir;
        let fast: String = fast_loop_blocks(&ir).join("\n");
        assert!(
            !fast.contains("udiv") && !fast.contains("urem"),
            "the fast loop divides no cell:\n{fast}"
        );
        if matches!(probe, Probe::Transpose) {
            assert_eq!(
                fast.matches(" = imul.i64 ").count(),
                3,
                "only the per-row flat offset and two byte addresses multiply; transpose offsets are carried:\n{fast}"
            );
        }
        assert_eq!(
            ir.matches("umul_overflow").count(),
            products,
            "the proof and the rank-2 conjunct check each product:\n{ir}"
        );
    }
}

#[test]
fn over_long_rank1_descriptor_copies_the_domain_and_keeps_the_size_faults() {
    // Four cells behind a two-cell domain: the copy's loop bound is the
    // logical extent, so the descriptor's extra cells are never read and the
    // copy succeeds through the proven fast loop.
    let input = [1.0_f32, -0.0, -3.0, 4.0];
    let (status, result) = run_shaped(Probe::Copy, &input, 2, &[2]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(
        result.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
        [input[0], input[1]].map(f32::to_bits)
    );
    // A receiver longer than the domain still faults at the size check.
    let (status, result) = run_shaped(Probe::Copy, &input, 4, &[2]);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(result, [-99.0; 4]);
}

#[test]
fn tensor_lift_and_collection_keep_their_distinct_operand_rounding() {
    let input = [1.5, -1.5, 0.0, 3.0];
    let (status, collection) = run(Probe::Product, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the oracle rounds the exact binary64 product at the binary32 cell store"
    )]
    let expected = input.map(|value| (f64::from(value) * (1.0 + 2_f64.powi(-24))) as f32);
    assert_eq!(collection, expected);
    let (status, lifted) = run(Probe::Lift, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(lifted, input);
    assert_ne!(collection, lifted);
}

#[test]
fn tensor_lift_arithmetic_computes_natively_in_binary32() {
    let pairs: &[(&str, f32, f32)] = &[
        ("subnormals", f32::from_bits(1), f32::from_bits(0x007F_FFFF)),
        ("near overflow", f32::MAX, 1.999_999_9),
        ("tie to even", 1.0 + 2_f32.powi(-23), 2_f32.powi(-24)),
        ("inexact", 1.0, 3.0),
        ("opposite zeros", 0.0, -0.0),
        ("negative zeros", -0.0, -0.0),
        ("positive zero with finite", 0.0, 3.0),
        ("negative zero with finite", -0.0, -3.0),
        ("infinities", f32::INFINITY, f32::NEG_INFINITY),
        ("finite with positive infinity", 1.0, f32::INFINITY),
        ("finite with negative infinity", -1.0, f32::NEG_INFINITY),
        ("not a number on left", f32::NAN, 1.0),
        ("not a number on right", 1.0, f32::NAN),
    ];
    for op in [
        MirLiftOp::Add,
        MirLiftOp::Sub,
        MirLiftOp::Mul,
        MirLiftOp::Div,
    ] {
        for (name, left, right) in pairs {
            let (status, output) = run_pair(Probe::LiftPair { op }, &[*left], &[*right], 1);
            assert_eq!(status[0], abi::STATUS_OK, "{op:?} {name}");
            #[allow(
                clippy::cast_possible_truncation,
                reason = "the oracle rounds the exact binary64 operation at the binary32 result"
            )]
            let oracle = match op {
                MirLiftOp::Add => (f64::from(*left) + f64::from(*right)) as f32,
                MirLiftOp::Sub => (f64::from(*left) - f64::from(*right)) as f32,
                MirLiftOp::Mul => (f64::from(*left) * f64::from(*right)) as f32,
                MirLiftOp::Div => (f64::from(*left) / f64::from(*right)) as f32,
                _ => unreachable!("the lift pair probe covers only + - * /"),
            };
            if left.is_nan() || right.is_nan() || oracle.is_nan() {
                assert!(output[0].is_nan(), "{op:?} {name}");
            } else {
                assert_eq!(output[0].to_bits(), oracle.to_bits(), "{op:?} {name}");
            }
        }
    }
}

#[test]
fn tensor_lift_arithmetic_rounds_wide_scalar_operands_to_binary32() {
    let right = 1.0 + 2_f64.powi(-24);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the scalar constant is rounded to its binary32 operand before arithmetic"
    )]
    let rounded_right = right as f32;
    let cases = [
        (MirLiftOp::Add, -1.0_f32),
        (MirLiftOp::Sub, 1.0_f32),
        (MirLiftOp::Mul, 1.5_f32),
        (MirLiftOp::Div, 1.0_f32),
    ];
    for (op, input) in cases {
        let (status, output) = run(Probe::LiftScalar { op }, &[input], 1);
        assert_eq!(status[0], abi::STATUS_OK, "{op:?}");
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the oracle rounds the binary64 result to its binary32 tensor cell"
        )]
        let oracle = match op {
            MirLiftOp::Add => (f64::from(input) + f64::from(rounded_right)) as f32,
            MirLiftOp::Sub => (f64::from(input) - f64::from(rounded_right)) as f32,
            MirLiftOp::Mul => (f64::from(input) * f64::from(rounded_right)) as f32,
            MirLiftOp::Div => (f64::from(input) / f64::from(rounded_right)) as f32,
            _ => unreachable!("the scalar probe covers only + - * /"),
        };
        #[allow(
            clippy::cast_possible_truncation,
            reason = "the comparison models using the wide scalar without operand rounding"
        )]
        let unrounded_oracle = match op {
            MirLiftOp::Add => (f64::from(input) + right) as f32,
            MirLiftOp::Sub => (f64::from(input) - right) as f32,
            MirLiftOp::Mul => (f64::from(input) * right) as f32,
            MirLiftOp::Div => (f64::from(input) / right) as f32,
            _ => unreachable!("the scalar probe covers only + - * /"),
        };
        assert_ne!(
            oracle.to_bits(),
            unrounded_oracle.to_bits(),
            "{op:?} probe must detect missing operand rounding"
        );
        assert_eq!(output[0].to_bits(), oracle.to_bits(), "{op:?}");
    }
}

#[test]
fn declared_float_sum_is_exact_across_cancellation_and_releases_its_state() {
    let (status, output) = run(Probe::DeclaredSum, &[1.0e20, 1.0, -1.0e20, 2.0], 1);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [3.0]);
}

#[test]
fn native_scan_prefixes_are_exact_in_both_directions_and_empty_is_safe() {
    let input = [1.0e20_f32, 1.0, -1.0e20, 2.0];
    for exclusive in [false, true] {
        for reverse in [false, true] {
            let probe = Probe::Scan {
                exclusive,
                reverse,
                guarded: false,
                guarded_key: false,
            };
            let (status, output) = run(probe, &input, 4);
            assert_eq!(status[0], abi::STATUS_OK);
            let mut sum = ExactF64Sum::default();
            let mut expected = [0_f32; 4];
            for position in 0..4 {
                let index = if reverse { 3 - position } else { position };
                if exclusive {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "the oracle rounds the exact binary64 total at the binary32 cell store"
                    )]
                    let prefix = sum.total().expect("finite sum") as f32;
                    expected[index] = prefix;
                }
                sum.add(f64::from(input[index])).expect("finite term");
                if !exclusive {
                    #[allow(
                        clippy::cast_possible_truncation,
                        reason = "the oracle rounds the exact binary64 total at the binary32 cell store"
                    )]
                    let prefix = sum.total().expect("finite sum") as f32;
                    expected[index] = prefix;
                }
            }
            assert_eq!(output, expected, "exclusive={exclusive}, reverse={reverse}");
            let (status, output) = run(probe, &[], 0);
            assert_eq!(status[0], abi::STATUS_OK);
            assert_eq!(output, Vec::<f32>::new());
        }
    }
}

#[test]
fn rectangular_transpose_copies_all_cells_and_checks_descriptor_sizes() {
    let input = [1.0, -0.0, 3.0, 4.0, 5.0, -6.0];
    let (status, output) = run(Probe::Transpose, &input, 6);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(
        output.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        [1.0_f32, 4.0, -0.0, 5.0, 3.0, -6.0].map(f32::to_bits)
    );
    for (cells, len, axes) in [
        (&input[..5], 6, [2, 3]),
        (&input[..], 5, [2, 3]),
        (&input[..], 6, [3, 3]),
    ] {
        let (status, output) = run_shaped(Probe::Transpose, cells, len, &axes);
        assert_eq!(status[0], abi::STATUS_FATAL);
        assert_eq!(output, vec![-99.0; len]);
    }
    for axes in [[0, 3], [2, 0], [0, 0]] {
        let (status, output) = run_shaped(Probe::Transpose, &[], 0, &axes);
        assert_eq!(status[0], abi::STATUS_OK);
        assert_eq!(output, Vec::<f32>::new());
    }
}

#[test]
fn rectangular_transpose_additional_shapes_preserve_flat_order() {
    let input: Vec<f32> = (0..15).map(|i| i as f32).collect();
    let (status, output) = run_shaped(Probe::Transpose, &input, 15, &[3, 5]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(
        output,
        [
            0.0, 5.0, 10.0, 1.0, 6.0, 11.0, 2.0, 7.0, 12.0, 3.0, 8.0, 13.0, 4.0, 9.0, 14.0
        ]
    );

    let (status, output) = run_shaped(Probe::Transpose, &input[..5], 5, &[1, 5]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, input[..5]);

    let (status, output) = run_shaped(Probe::Transpose, &input[..5], 5, &[5, 1]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, input[..5]);
}

#[test]
fn unary_tensor_exp_keeps_wide_intermediates_and_checks_overflow() {
    let input = [-4.44_f32, 2.0, -1.0, 1.0];
    let (status, unary) = run(Probe::UnaryExp, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the oracle rounds the exact binary64 total at the binary32 cell store"
    )]
    let expected = input.map(|value| (f64::from(value).exp() + 1.0) as f32);
    assert_eq!(unary, expected);
    let (status, typed) = run(Probe::TypedExp, &input, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the typed exp stores its intermediate in a binary32 cell"
    )]
    let exp32 = |value: f32| f64::from(value).exp() as f32;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the oracle rounds the exact binary64 sum at the binary32 cell store"
    )]
    let expected = input.map(|value| (f64::from(exp32(value)) + 1.0) as f32);
    assert_eq!(typed, expected);
    assert_ne!(unary, typed);
    let (status, output) = run(Probe::UnaryExp, &[1000.0; 4], 4);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(output, [-99.0; 4]);
}

#[test]
fn dense_collection_sum_is_exact_empty_safe_and_follows_ieee_nonfinite_rules() {
    let (status, output) = run(Probe::CollectionSum, &[1.0e20, 1.0, -1.0e20, 2.0], 1);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [3.0]);
    let (status, output) = run(Probe::CollectionSum, &[], 1);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0.0]);
    for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let (status, output) = run(Probe::CollectionSum, &[value, 1.0, 2.0, 3.0], 1);
        assert_eq!(status[0], abi::STATUS_OK);
        if value.is_nan() {
            assert!(output[0].is_nan());
        } else {
            assert_eq!(output[0].to_bits(), value.to_bits());
        }
    }
}

#[test]
fn dense_collection_sum_accepts_unaligned_snapshot_bytes() {
    let kernel = compile(Probe::CollectionSum);
    let mut bytes = vec![0_u8];
    for value in [1.0e20_f32, 1.0, -1.0e20, 2.0] {
        bytes.extend(value.to_ne_bytes());
    }
    let mut output = [-99.0_f32];
    let extent = 4_u32;
    let args = [
        abi::PackedArgRepr {
            read: bytes[1..].as_ptr(),
            scratch: std::ptr::null_mut(),
            len: 16,
            element: 0,
        },
        abi::PackedArgRepr {
            read: output.as_ptr().cast(),
            scratch: output.as_mut_ptr().cast(),
            len: 4,
            element: 4,
        },
        abi::PackedArgRepr {
            read: std::ptr::from_ref(&extent).cast(),
            scratch: std::ptr::null_mut(),
            len: 4,
            element: 0,
        },
    ];
    let mut status = [99_u32; 3];
    // SAFETY: the byte snapshots and the disjoint writable output/status outlive the call.
    unsafe {
        (kernel.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [3.0]);
}

#[test]
fn unary_tensor_exp_input_guard_matches_libm_at_the_binary64_overflow_boundary() {
    let kernel = compile_with_width(Probe::UnaryExp, true);
    let limit = 709.782_712_893_384_f64;
    assert!(limit.exp().is_finite());
    assert!(limit.next_up().exp().is_infinite());
    for input in [
        [limit.next_down(), limit, -1000.0, f64::NEG_INFINITY],
        [-0.0, 0.0, -1.0, 1.0],
    ] {
        let mut output = [-99.0; 4];
        let status = run_cells(&kernel, &[&input], &mut output, &[4]);
        assert_eq!(status[0], abi::STATUS_OK);
        assert_eq!(output, input.map(|x| x.exp() + 1.0));
    }
    for input in [limit.next_up(), f64::INFINITY, f64::NAN] {
        let mut output = [-99.0; 4];
        let status = run_cells(&kernel, &[&[input; 4]], &mut output, &[4]);
        assert_eq!(status[0], abi::STATUS_FATAL);
        assert_eq!(output, [-99.0; 4]);
    }
    // The empty tensor still carries its descriptor row: a launch has one
    // binding per kernel argument, so the input list holds one empty slice.
    let empty: [f64; 0] = [];
    let status = run_cells::<f64>(&kernel, &[&empty], &mut [], &[0]);
    assert_eq!(status[0], abi::STATUS_OK);
}

#[test]
fn tensor_fill_scalar_uses_receiver_shape() {
    let (status, output) = run(Probe::Fill, &[f32::NAN, f32::INFINITY, -1.0, 0.0], 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [1.0; 4]);
    let (status, output) = run(Probe::Fill, &[], 0);
    assert_eq!(status[0], abi::STATUS_OK);
    assert!(output.is_empty());
}

#[test]
fn tensor_fill_row_broadcast_fills_rank_two_rows() {
    let kernel = compile(Probe::FillTensor {
        scalar_rows: false,
        mismatched: false,
    });
    let receiver = [0.0_f32; 6];
    let fill = [1.5_f32, -2.5];
    let mut output = [-99.0_f32; 6];
    let status = run_cells(&kernel, &[&receiver, &fill], &mut output, &[2, 3]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [1.5, 1.5, 1.5, -2.5, -2.5, -2.5]);
    // The broadcast copies fill cells without arithmetic, so special values
    // reach the output with their bits intact, one row per fill cell.
    let nan = f32::from_bits(0x7fc0_a5a5);
    let fill = [-0.0_f32, nan];
    let mut output = [9.0_f32; 6];
    let status = run_cells(&kernel, &[&receiver, &fill], &mut output, &[2, 3]);
    assert_eq!(status[0], abi::STATUS_OK);
    for cell in &output[..3] {
        assert_eq!(cell.to_bits(), (-0.0_f32).to_bits());
    }
    for cell in &output[3..] {
        assert_eq!(cell.to_bits(), nan.to_bits());
    }
    // A zero-sized last axis, or no rows at all, leaves no cells to write and
    // never divides by the empty axis.
    let status = run_cells::<f32>(&kernel, &[&[], &[]], &mut [], &[2, 0]);
    assert_eq!(status[0], abi::STATUS_OK);
    let status = run_cells::<f32>(&kernel, &[&[], &[]], &mut [], &[0, 3]);
    assert_eq!(status[0], abi::STATUS_OK);
}

#[test]
fn tensor_fill_row_broadcast_expands_a_rank_zero_fill() {
    let kernel = compile(Probe::FillTensor {
        scalar_rows: true,
        mismatched: false,
    });
    let receiver = [0.0_f32; 4];
    let fill = [2.5_f32];
    let mut output = [-99.0_f32; 4];
    let status = run_cells(&kernel, &[&receiver, &fill], &mut output, &[4]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [2.5; 4]);
    // No rows: the rank-zero cell is never indexed.
    let status = run_cells::<f32>(&kernel, &[&[], &fill], &mut [], &[0]);
    assert_eq!(status[0], abi::STATUS_OK);
}

#[test]
fn tensor_fill_row_broadcast_is_fatal_on_a_prefix_mismatch() {
    let kernel = compile(Probe::FillTensor {
        scalar_rows: false,
        mismatched: true,
    });
    let receiver = [0.0_f32; 6];
    // The fill's extent reads the column scalar: three rows against a
    // receiver whose prefix holds two.
    let fill = [9.0_f32; 3];
    let mut output = [-99.0_f32; 6];
    let status = run_cells(&kernel, &[&receiver, &fill], &mut output, &[2, 3]);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(output, [-99.0; 6]);
}

#[test]
#[should_panic(expected = "kernel tensor operand rank mismatch")]
fn tensor_fill_row_broadcast_declines_a_wrong_rank_fill() {
    // A rank-two fill against a rank-one receiver has no row shape.
    compile(Probe::FillTensor {
        scalar_rows: true,
        mismatched: true,
    });
}

#[test]
fn tensor_mask_select_and_logic_preserve_selected_special_values() {
    let mask_input = [1.0, -1.0, 2.0, -2.0];
    let cotangent = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY, f32::INFINITY];
    let (status, output) = run_pair(
        Probe::MaskSelect {
            threshold: 0.0,
            op: MirLiftOp::Gt,
            reverse: false,
        },
        &mask_input,
        &cotangent,
        4,
    );
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [f32::INFINITY, 0.0, f32::NEG_INFINITY, 0.0]);
    let (status, output) = run_pair(
        Probe::MaskSelect {
            threshold: 0.0,
            op: MirLiftOp::Gt,
            reverse: false,
        },
        &mask_input,
        &cotangent[..3],
        4,
    );
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(output, [-99.0; 4]);
}

#[test]
fn tensor_mask_comparison_does_not_round_a_scalar_to_the_tensor_width() {
    let mask_input = [1.0, 1.0 + f32::EPSILON, f32::NAN, 2.0];
    let cotangent = [3.0; 4];
    let (status, output) = run_pair(
        Probe::MaskSelect {
            threshold: 1.0 + 2_f64.powi(-24),
            op: MirLiftOp::Gt,
            reverse: false,
        },
        &mask_input,
        &cotangent,
        4,
    );
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0.0, 3.0, 0.0, 3.0]);
}

#[test]
fn tensor_mask_comparisons_and_reverse_select() {
    let inputs = [f32::NAN, -1.0, 0.0, 1.0];
    let values = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 4.0];
    for (op, selected) in [
        (MirLiftOp::Lt, [false, true, false, false]),
        (MirLiftOp::Gt, [false, false, false, true]),
        (MirLiftOp::LtEq, [false, true, true, false]),
        (MirLiftOp::GtEq, [false, false, true, true]),
        (MirLiftOp::Eq, [false, false, true, false]),
        (MirLiftOp::NotEq, [true, true, false, true]),
    ] {
        for reverse in [false, true] {
            let (status, output) = run_pair(
                Probe::MaskSelect {
                    threshold: 0.0,
                    op,
                    reverse,
                },
                &inputs,
                &values,
                4,
            );
            assert_eq!(status[0], abi::STATUS_OK);
            for i in 0..4 {
                let expected = if selected[i] != reverse {
                    values[i]
                } else {
                    0.0
                };
                assert_eq!(
                    output[i].to_bits(),
                    expected.to_bits(),
                    "{op:?} {reverse} lane {i}"
                );
            }
        }
    }
    // Both peer arguments may be the same input buffer.
    let (status, output) = run_pair(
        Probe::MaskSelect {
            threshold: 0.0,
            op: MirLiftOp::Gt,
            reverse: false,
        },
        &inputs,
        &inputs,
        4,
    );
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn tensor_mask_select_wide_float_keeps_selected_nan() {
    let probe = Probe::MaskSelect {
        threshold: 0.0,
        op: MirLiftOp::Gt,
        reverse: false,
    };
    let kernel = compile_with_width(probe, true);
    let mask = [1.0_f64, -1.0, 1.0, -1.0];
    let values = [f64::NAN, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let mut output = [-99.0_f64; 4];
    let status = run_cells(&kernel, &[&mask, &values], &mut output, &[4, 4]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert!(output[0].is_nan());
    assert_eq!(&output[1..], &[0.0, f64::INFINITY, 0.0]);
}

#[test]
fn tensor_mask_select_accepts_boolean_tensor_input() {
    // Bool cells are four bytes with the flag in the low byte.
    let mask = [f32::from_bits(1), 0.0, f32::from_bits(1), 0.0];
    let values = [f32::NAN, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let (status, output) = run_pair(Probe::MaskInput, &mask, &values, 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert!(output[0].is_nan());
    assert_eq!(&output[1..], &[0.0, f32::INFINITY, 0.0]);
}

#[test]
fn tensor_mask_select_broadcasts_a_rank_zero_mask() {
    // The rank-zero mask is the select's first argument; the tensor branch
    // carries the domain. A true flag selects every lane, bits intact.
    let kernel = compile(Probe::BroadcastSelect(BroadcastRole::ZeroMask));
    let point = [1.0_f32];
    let payload = f32::from_bits(0x7fc0_a5a5);
    let values = [payload, 0.0, f32::NEG_INFINITY, 2.5];
    let mut output = [-99.0_f32; 4];
    let status = run_cells(&kernel, &[&point, &values], &mut output, &[1, 4]);
    assert_eq!(status[0], abi::STATUS_OK);
    for (cell, value) in output.iter().zip(&values) {
        assert_eq!(cell.to_bits(), value.to_bits());
    }
    // A false flag selects the zero constant into every lane.
    let point = [-1.0_f32];
    let status = run_cells(&kernel, &[&point, &values], &mut output, &[1, 4]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0.0; 4]);
}

#[test]
fn tensor_mask_select_broadcasts_a_rank_zero_branch_on_both_sides() {
    let flags = [1.0_f32, -1.0, 2.0, -2.0];
    let point = [f32::from_bits(0x7fc0_a5a5)];
    let mut output = [-99.0_f32; 4];
    // The rank-zero yes branch is the select's middle argument.
    let kernel = compile(Probe::BroadcastSelect(BroadcastRole::ZeroYes));
    let status = run_cells(&kernel, &[&flags, &point], &mut output, &[4, 1]);
    assert_eq!(status[0], abi::STATUS_OK);
    for lane in 0..4 {
        if flags[lane] > 0.0 {
            assert_eq!(output[lane].to_bits(), point[0].to_bits());
        } else {
            assert_eq!(output[lane], 0.0);
        }
    }
    // The rank-zero no branch is the select's last argument.
    let kernel = compile(Probe::BroadcastSelect(BroadcastRole::ZeroNo));
    let status = run_cells(&kernel, &[&flags, &point], &mut output, &[4, 1]);
    assert_eq!(status[0], abi::STATUS_OK);
    for lane in 0..4 {
        if flags[lane] > 0.0 {
            assert_eq!(output[lane], 0.0);
        } else {
            assert_eq!(output[lane].to_bits(), point[0].to_bits());
        }
    }
}

#[test]
fn tensor_mask_select_broadcasts_a_rank_zero_mask_through_mixed_logic() {
    // The mask ORs a tensor comparison with a rank-zero flag comparison, so
    // the rank-zero operand broadcasts inside the logic, not only the select.
    let kernel = compile(Probe::BroadcastSelect(BroadcastRole::MixedMask));
    let flags = [-1.0_f32, -2.0, 3.0, -4.0];
    let mut output = [-99.0_f32; 4];
    let true_flag = [1.0_f32];
    let status = run_cells(&kernel, &[&flags, &true_flag], &mut output, &[4, 1]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [3.0; 4]);
    let false_flag = [-1.0_f32];
    let status = run_cells(&kernel, &[&flags, &false_flag], &mut output, &[4, 1]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0.0, 0.0, 3.0, 0.0]);
}

/// Runs the gather broadcast probe: an f32 table, a u32 id vector, a bool
/// mask cell, then the extents [rows, cols, id count] as trailing scalars.
fn run_gather_broadcast(
    kernel: &LaneKernelJit,
    table: &[f32],
    ids: &[u32],
    mask: &[u32],
    output: &mut [f32],
    extents: &[u32],
) -> [u32; 3] {
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let mut args: Vec<abi::PackedArgRepr> = vec![
        read(table.as_ptr().cast(), std::mem::size_of_val(table)),
        read(ids.as_ptr().cast(), std::mem::size_of_val(ids)),
        read(mask.as_ptr().cast(), std::mem::size_of_val(mask)),
        read(output.as_ptr().cast(), std::mem::size_of_val(output)),
    ];
    args[3].scratch = output.as_mut_ptr().cast();
    args[3].element = u32::try_from(std::mem::size_of::<f32>()).expect("small cell");
    args.extend(
        extents
            .iter()
            .map(|extent| read(std::ptr::from_ref(extent).cast(), 4)),
    );
    let mut status = [99_u32; 3];
    // SAFETY: the descriptors and their read/scratch allocations outlive the
    // native call; only the disjoint output is writable, and status exposes
    // exactly three words.
    unsafe {
        (kernel.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    status
}

#[test]
fn tensor_mask_select_broadcasts_a_rank_zero_mask_over_a_gather() {
    // A rank-zero mask precedes the gather result in the select's arguments,
    // so the loop bound must come from the gather's result (ids*cols cells),
    // not the table it reads (rows*cols): three table rows against two
    // gathered rows would fault a table-count bound.
    let kernel = compile(Probe::GatherBroadcast);
    let table = [10.0_f32, 11.0, 20.0, 21.0, 30.0, 31.0];
    let ids = [2_u32, 0];
    let true_mask = [1_u32];
    let mut output = [-99.0_f32; 4];
    let status = run_gather_broadcast(&kernel, &table, &ids, &true_mask, &mut output, &[3, 2, 2]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [30.0, 31.0, 10.0, 11.0]);
    // A false mask selects the zero branch into every gathered cell.
    let false_mask = [0_u32];
    let mut output = [-99.0_f32; 4];
    let status = run_gather_broadcast(&kernel, &table, &ids, &false_mask, &mut output, &[3, 2, 2]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [0.0; 4]);
    // The output-length guard still refuses a mismatched result buffer.
    let mut short = [-99.0_f32; 3];
    let status = run_gather_broadcast(&kernel, &table, &ids, &true_mask, &mut short, &[3, 2, 2]);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(short, [-99.0; 3]);
    // An id past the table's rows keeps the gather-bounds fault inside the
    // broadcast loop, before any cell is stored.
    let out_of_range = [3_u32, 0];
    let mut output = [-99.0_f32; 4];
    let status = run_gather_broadcast(
        &kernel,
        &table,
        &out_of_range,
        &true_mask,
        &mut output,
        &[3, 2, 2],
    );
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(status[2], abi::FATAL_GATHER_BOUNDS);
    assert_eq!(output, [-99.0; 4]);
}

/// Run the plain gather probe: a rank-2 f32 table, a rank-1 i32 id vector,
/// and an optional rank-2 f32 exp operand before the output.
fn run_gather(
    kernel: &LaneKernelJit,
    table: &[f32],
    ids: &[i32],
    source: Option<&[f32]>,
    output: &mut [f32],
    extents: &[u32],
) -> [u32; 3] {
    let read = |ptr, len| abi::PackedArgRepr {
        read: ptr,
        scratch: std::ptr::null_mut(),
        len,
        element: 0,
    };
    let mut args: Vec<abi::PackedArgRepr> = vec![
        read(table.as_ptr().cast(), std::mem::size_of_val(table)),
        read(ids.as_ptr().cast(), std::mem::size_of_val(ids)),
    ];
    if let Some(source) = source {
        args.push(read(source.as_ptr().cast(), std::mem::size_of_val(source)));
    }
    let output_slot = args.len();
    args.push(read(output.as_ptr().cast(), std::mem::size_of_val(output)));
    args[output_slot].scratch = output.as_mut_ptr().cast();
    args[output_slot].element = u32::try_from(std::mem::size_of::<f32>()).expect("small cell");
    args.extend(
        extents
            .iter()
            .map(|extent| read(std::ptr::from_ref(extent).cast(), 4)),
    );
    let mut status = [99_u32; 3];
    // SAFETY: the descriptors and their read/scratch allocations outlive the
    // native call; only the disjoint output is writable, and status exposes
    // exactly three words.
    unsafe {
        (kernel.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
    }
    status
}

#[test]
fn rank_two_gather_reads_i32_ids_per_row_and_writes_flat_order() {
    let kernel = compile(Probe::Gather { exp: false });
    let table = [10.0_f32, 11.0, 20.0, 21.0, 30.0, 31.0];
    let mut output = [-99.0_f32; 4];
    let status = run_gather(&kernel, &table, &[2_i32, 0], None, &mut output, &[3, 2, 2]);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [30.0, 31.0, 10.0, 11.0]);

    // A bad id on the second row stops after the first row's cells.
    let mut output = [-99.0_f32; 4];
    let status = run_gather(&kernel, &table, &[0_i32, 3], None, &mut output, &[3, 2, 2]);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(status[2], abi::FATAL_GATHER_BOUNDS);
    assert_eq!(output, [10.0, 11.0, -99.0, -99.0]);

    // Zero tokens writes nothing.
    let mut empty = [];
    let status = run_gather(&kernel, &table, &[], None, &mut empty, &[3, 2, 0]);
    assert_eq!(status[0], abi::STATUS_OK);

    // Zero columns with an id count past the descriptor's cells is an empty
    // domain: no id is read and no cell written.
    let status = run_gather(&kernel, &[], &[], None, &mut empty, &[3, 0, 2]);
    assert_eq!(status[0], abi::STATUS_OK);
}

#[test]
fn gather_exp_overflow_faults_before_a_bad_id() {
    // The exp operand is the lift's first argument, so its overflow faults
    // with the arithmetic status before the gather's bad second id is read.
    let kernel = compile(Probe::Gather { exp: true });
    let table = [10.0_f32, 11.0, 20.0, 21.0, 30.0, 31.0];
    let source = [1000.0_f32; 4];
    let mut output = [-99.0_f32; 4];
    let status = run_gather(
        &kernel,
        &table,
        &[0_i32, 3],
        Some(&source),
        &mut output,
        &[3, 2, 2, 2, 2],
    );
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(status[2], abi::FATAL_ARITHMETIC);
    assert_eq!(output, [-99.0; 4]);
}

#[test]
fn gather_fault_preserves_completed_rows_and_empty_domains_do_not_read_ids() {
    let kernel = compile(Probe::GatherBroadcast);
    let table = [10.0_f32, 11.0, 20.0, 21.0, 30.0, 31.0];
    let mask = [1_u32];
    let mut output = [-99.0_f32; 4];
    let status = run_gather_broadcast(&kernel, &table, &[2, 3], &mask, &mut output, &[3, 2, 2]);
    assert_eq!(status[0], abi::STATUS_FATAL);
    assert_eq!(status[2], abi::FATAL_GATHER_BOUNDS);
    assert_eq!(output, [30.0, 31.0, -99.0, -99.0]);

    let mut empty = [];
    let status = run_gather_broadcast(&kernel, &table, &[], &mask, &mut empty, &[3, 2, 0]);
    assert_eq!(status[0], abi::STATUS_OK);
    // An empty column domain must not read even a short ids descriptor.
    let status = run_gather_broadcast(&kernel, &[], &[], &mask, &mut empty, &[3, 0, 2]);
    assert_eq!(status[0], abi::STATUS_OK);
}

#[test]
#[should_panic(expected = "kernel tensor operand rank mismatch")]
fn tensor_mask_select_declines_an_incompatible_nonzero_rank_branch() {
    // A rank-two branch has no broadcast against the rank-one mask domain.
    compile(Probe::BroadcastSelect(BroadcastRole::RankClash));
}

#[test]
fn scan_fault_relay_preserves_live_scope_on_continuation() {
    let probe = Probe::Scan {
        exclusive: false,
        reverse: false,
        guarded: true,
        guarded_key: false,
    };
    let (status, output) = run(probe, &[0.0, 0.0], 2);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [1.0, 2.0]);
    let (status, _) = run(probe, &[1000.0], 1);
    assert_eq!(status[0], abi::STATUS_FATAL);
}

#[test]
fn scan_faulting_key_relay_preserves_live_scope() {
    let probe = Probe::Scan {
        exclusive: false,
        reverse: false,
        guarded: false,
        guarded_key: true,
    };
    let (status, output) = run(probe, &[1.0, 2.0, 3.0, 4.0], 4);
    assert_eq!(status[0], abi::STATUS_OK);
    assert_eq!(output, [1.0, 2.0, 4.0, 6.0]);
}

#[test]
fn in_place_final_add_reads_sources_and_updates_same_buffer() {
    with_request_mode(
        Probe::LiftPair { op: MirLiftOp::Add },
        false,
        NumericWidth::I32,
        true,
        |request| {
            let kernel = compile_lane_kernel(request).expect("in-place addition compiles");
            let mut x = [1.0_f32, -2.0, 3.5, 8.0];
            let y = [4.0_f32, 5.0, -1.5, 2.0];
            let extent = 4_u32;
            let ptr = x.as_mut_ptr();
            let read = |ptr, len| abi::PackedArgRepr {
                read: ptr,
                scratch: std::ptr::null_mut(),
                len,
                element: 0,
            };
            let args = [
                abi::PackedArgRepr {
                    read: ptr.cast(),
                    scratch: ptr.cast(),
                    len: 16,
                    element: 4,
                },
                read(y.as_ptr().cast(), 16),
                read(std::ptr::null(), 0),
                read(std::ptr::from_ref(&extent).cast(), 4),
                read(std::ptr::from_ref(&extent).cast(), 4),
            ];
            let mut status = [99_u32; 3];
            // SAFETY: descriptors and buffers live throughout the call; only x is writable.
            unsafe {
                (kernel.entry())(0, 1, args.as_ptr(), args.len(), status.as_mut_ptr());
            }
            assert_eq!(status[0], abi::STATUS_OK);
            assert_eq!(x, [5.0, 3.0, 2.0, 10.0]);
        },
    );
}

#[test]
fn in_place_transpose_is_refused() {
    with_request_mode(
        Probe::Transpose,
        false,
        NumericWidth::I32,
        true,
        |request| {
            let error = match compile_lane_kernel(request) {
                Ok(_) => panic!("transpose must decline"),
                Err(error) => error,
            };
            assert!(
                error.contains("kernel bulk source is written by the body"),
                "{error}"
            );
        },
    );
}
