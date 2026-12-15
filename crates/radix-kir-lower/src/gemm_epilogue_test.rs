//! The GEMM epilogue recognizer over statement chains that follow a product.

use super::gemm_epilogue::{
    ConcatenatedShape, EpilogueCalls, GemmEpilogue, PairedWeightForm, lower_fused_gemm_tile,
    recognize, recognize_chain, recognize_concatenated_chain, recognize_matmul_block,
    recognize_paired, recognize_paired_chain,
};
use radix_kir::{Determinism, KernelTier, Stmt, Target};
use radix_lexer::Span;
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirCallee,
    MirCollectionOp, MirConstant, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirRuntimeCall, MirScalarLayout, MirStatement, MirStatementKind, MirType, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{DefId, TypeId};

const CALLS: EpilogueCalls = EpilogueCalls {
    silu: DefId(11),
    sigmoid: DefId(12),
};

fn place(local: u32) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(local)),
        projections: Vec::new(),
    }
}

fn read(local: u32) -> MirOperand {
    MirOperand::Place(place(local))
}

fn assign(id: u32, destination: u32, kind: MirValueKind) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::Assign {
            place: place(destination),
            value: MirValue {
                id: MirValueId(id),
                span: Span::default(),
                kind,
                ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

fn binary(id: u32, destination: u32, op: MirBinOp, lhs: u32, rhs: u32) -> MirStatement {
    assign(
        id,
        destination,
        MirValueKind::Binary {
            op,
            lhs: read(lhs),
            rhs: read(rhs),
        },
    )
}

fn call(destination: u32, callee: DefId, arg: u32) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::Call {
            destination: Some(place(destination)),
            callee: MirCallee::Definition {
                source: callee,
                type_args: Vec::new(),
            },
            args: vec![read(arg)],
        },
    }
}

/// The product statement stands at index 0 as a placeholder: recognition starts after it.
fn product_statement() -> MirStatement {
    assign(0, 1, MirValueKind::Operand(read(9)))
}

fn chain(tail: Vec<MirStatement>) -> Vec<MirStatement> {
    let mut stmts = vec![product_statement()];
    stmts.extend(tail);
    stmts
}

#[test]
fn bias_chain_is_recognized_with_its_operand() {
    let stmts = chain(vec![binary(1, 2, MirBinOp::Add, 1, 3)]);
    assert_eq!(
        recognize(&stmts, &place(1), MirScalarLayout::F32, false, &CALLS),
        Some(GemmEpilogue::Bias {
            bias: read(3).clone()
        })
    );
    assert_eq!(
        recognize(&stmts, &place(1), MirScalarLayout::F16, false, &CALLS),
        Some(GemmEpilogue::Bias { bias: read(3) })
    );
}

#[test]
fn bias_then_silu_is_recognized_in_order() {
    let stmts = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        call(4, CALLS.silu, 2),
    ]);
    assert_eq!(
        recognize(&stmts, &place(1), MirScalarLayout::F32, false, &CALLS),
        Some(GemmEpilogue::BiasSilu {
            bias: read(3).clone()
        })
    );
}

#[test]
fn silu_alone_is_recognized() {
    let stmts = chain(vec![call(2, CALLS.silu, 1)]);
    assert_eq!(
        recognize(&stmts, &place(1), MirScalarLayout::F32, false, &CALLS),
        Some(GemmEpilogue::Silu)
    );
}

#[test]
fn scaled_residual_accumulate_is_recognized_and_refused_under_deterministic() {
    let stmts = chain(vec![
        binary(1, 2, MirBinOp::Mul, 5, 1),
        binary(2, 4, MirBinOp::Add, 4, 2),
    ]);
    assert_eq!(
        recognize(&stmts, &place(1), MirScalarLayout::F32, false, &CALLS),
        Some(GemmEpilogue::ScaledResidual {
            residual: place(4),
            scale: read(5)
        })
    );
    assert_eq!(
        recognize(&stmts, &place(1), MirScalarLayout::F32, true, &CALLS),
        None
    );
}

#[test]
fn paired_swiglu_and_glu_are_recognized_with_and_without_bias() {
    // gate = silu(a) * b
    let swiglu = chain(vec![
        call(3, CALLS.silu, 1),
        binary(2, 4, MirBinOp::Mul, 3, 2),
    ]);
    let paired = |stmts: &[MirStatement]| {
        recognize_paired(
            stmts,
            &place(1),
            &place(2),
            MirScalarLayout::F32,
            false,
            &CALLS,
        )
    };
    assert_eq!(
        paired(&swiglu),
        Some(GemmEpilogue::PairedSwiGLU {
            bias_a: None,
            bias_b: None
        })
    );
    // gate = (a + ba) ; up = (b + bb) ; y = silu(gate) * up  (concatenated weights)
    let biased = chain(vec![
        binary(1, 3, MirBinOp::Add, 1, 6),
        binary(2, 5, MirBinOp::Add, 2, 7),
        call(8, CALLS.silu, 3),
        binary(4, 4, MirBinOp::Mul, 8, 5),
    ]);
    assert_eq!(
        paired(&biased),
        Some(GemmEpilogue::PairedSwiGLU {
            bias_a: Some(read(6)),
            bias_b: Some(read(7))
        })
    );
    let glu = chain(vec![
        call(3, CALLS.sigmoid, 2),
        binary(2, 4, MirBinOp::Mul, 1, 3),
    ]);
    assert_eq!(
        paired(&glu),
        Some(GemmEpilogue::PairedGlu {
            bias_a: None,
            bias_b: None
        })
    );
    assert_eq!(
        recognize_paired(
            &glu,
            &place(1),
            &place(2),
            MirScalarLayout::F32,
            true,
            &CALLS
        ),
        None
    );
}

#[test]
fn copy_extent_and_construct_consumers_fall_back() {
    // A copy `x = product` after the bias add is a second consumer of the product:
    // the product must still be materialized, so recognition refuses the chain.
    let copied = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        assign(2, 6, MirValueKind::Operand(read(1))),
    ]);
    assert_eq!(
        recognize(&copied, &place(1), MirScalarLayout::F32, false, &CALLS),
        None
    );
    // A Value-form copy naming the product's MirValueId is the same second consumer.
    let value_copied = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        assign(
            2,
            6,
            MirValueKind::Operand(MirOperand::Value(MirValueId(0))),
        ),
    ]);
    assert_eq!(
        recognize(
            &value_copied,
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );
    // An unresolved Value id cannot be proven unused: fail closed.
    let unresolved = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        assign(
            2,
            6,
            MirValueKind::Operand(MirOperand::Value(MirValueId(99))),
        ),
    ]);
    assert_eq!(
        recognize(&unresolved, &place(1), MirScalarLayout::F32, false, &CALLS),
        None
    );
    // A TensorExtent reading the biased intermediate is a second consumer of it.
    let extended = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        assign(
            2,
            6,
            MirValueKind::TensorExtent {
                tensor: read(2),
                axis: 0,
            },
        ),
        call(4, CALLS.silu, 2),
    ]);
    assert_eq!(
        recognize(&extended, &place(1), MirScalarLayout::F32, false, &CALLS),
        None
    );
    // A Construct aggregate carrying the product is a second consumer of it.
    let constructed = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        MirStatement {
            span: Span::default(),
            kind: MirStatementKind::Construct {
                destination: place(6),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty: MirType::semantic(TypeId(0)),
                    fields: MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(read(1))]),
                },
            },
        },
    ]);
    assert_eq!(
        recognize(&constructed, &place(1), MirScalarLayout::F32, false, &CALLS),
        None
    );
}

#[test]
fn multi_consumer_intermediate_and_unsupported_layout_fall_back() {
    // The biased product feeds two consumers.
    let shared = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        binary(2, 4, MirBinOp::Mul, 2, 2),
        binary(3, 5, MirBinOp::Add, 2, 4),
    ]);
    assert_eq!(
        recognize(&shared, &place(1), MirScalarLayout::F32, false, &CALLS),
        None
    );
    // The product itself has two readers.
    let twice = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        binary(2, 4, MirBinOp::Mul, 1, 1),
    ]);
    assert_eq!(
        recognize(&twice, &place(1), MirScalarLayout::F32, false, &CALLS),
        None
    );
    assert_eq!(
        recognize(&shared, &place(1), MirScalarLayout::F32, true, &CALLS),
        None
    );
    // A layout the fragment row lacks.
    let bias = chain(vec![binary(1, 2, MirBinOp::Add, 1, 3)]);
    assert_eq!(
        recognize(&bias, &place(1), MirScalarLayout::I32, false, &CALLS),
        None
    );
}

/// `destination = source[start:end]`: an axis-zero `TensorSlice` view of `source`.
fn slice(destination: u32, source: u32, start: i64, end: i64) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
                args: vec![
                    read(source),
                    MirOperand::Constant(MirConstant::Int(start)),
                    MirOperand::Constant(MirConstant::Int(end)),
                ],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

/// `destination = source[start:end:step]`: a stepped axis-zero `TensorSlice` view of `source`.
fn slice_stepped(destination: u32, source: u32, start: i64, end: i64, step: i64) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSlice),
                args: vec![
                    read(source),
                    MirOperand::Constant(MirConstant::Int(start)),
                    MirOperand::Constant(MirConstant::Int(end)),
                    MirOperand::Constant(MirConstant::Int(step)),
                ],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

/// Construct an ordered metadata array (`starts`, `ends`, `steps`, `keeps`, `inclusives`).
fn array_construct(destination: u32, items: Vec<MirOperand>) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::Construct {
            destination: place(destination),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Array,
                ty: MirType::semantic(TypeId(0)),
                fields: MirAggregateFields::Ordered(
                    items.into_iter().map(MirAggregateItem::Operand).collect(),
                ),
            },
        },
    }
}

fn int_op(v: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(v))
}

fn bool_op(v: bool) -> MirOperand {
    MirOperand::Constant(MirConstant::Bool(v))
}

/// `destination = TensorSliceNd(source, starts, ends, steps, keeps, inclusives)`.
fn slice_nd(
    destination: u32,
    source: u32,
    starts: u32,
    ends: u32,
    steps: u32,
    keeps: u32,
    inclusives: u32,
) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd),
                args: vec![
                    read(source),
                    read(starts),
                    read(ends),
                    read(steps),
                    read(keeps),
                    read(inclusives),
                ],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

fn matmul(destination: u32, lhs: u32, rhs: u32) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMatMul),
                args: vec![read(lhs), read(rhs)],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

fn transpose(destination: u32, src: u32) -> MirStatement {
    MirStatement {
        span: Span::default(),
        kind: MirStatementKind::RuntimeCall {
            destination: Some(place(destination)),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                args: vec![read(src)],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
    }
}

/// Build a 2D `[M, 2N]` `TensorSliceNd` column-split SwiGLU or GLU chain following `product = place(1)`.
fn nd_concatenated_chain(
    rows: i64,
    half: i64,
    inclusive: bool,
    glu: bool,
    with_bias: bool,
) -> Vec<MirStatement> {
    let row_end = if inclusive { rows - 1 } else { rows };
    let a_end = if inclusive { half - 1 } else { half };
    let b_end = if inclusive { 2 * half - 1 } else { 2 * half };
    let mut tail = vec![
        // Shared unit-step, keep-both-axes, and inclusive-flag lists.
        array_construct(20, vec![int_op(1), int_op(1)]),
        array_construct(21, vec![bool_op(true), bool_op(true)]),
        array_construct(22, vec![bool_op(inclusive), bool_op(inclusive)]),
        // First half: p[[0..rows, 0..half]]
        array_construct(23, vec![int_op(0), int_op(0)]),
        array_construct(24, vec![int_op(row_end), int_op(a_end)]),
        slice_nd(3, 1, 23, 24, 20, 21, 22),
        // Second half: p[[0..rows, half..2*half]]
        array_construct(25, vec![int_op(0), int_op(half)]),
        array_construct(26, vec![int_op(row_end), int_op(b_end)]),
        slice_nd(4, 1, 25, 26, 20, 21, 22),
    ];
    let (a_ref, b_ref) = if with_bias {
        tail.push(binary(1, 30, MirBinOp::Add, 3, 40));
        tail.push(binary(2, 31, MirBinOp::Add, 4, 41));
        (30, 31)
    } else {
        (3, 4)
    };
    if glu {
        tail.push(call(5, CALLS.sigmoid, b_ref));
        tail.push(binary(6, 7, MirBinOp::Mul, a_ref, 5));
    } else {
        tail.push(call(5, CALLS.silu, a_ref));
        tail.push(binary(6, 7, MirBinOp::Mul, 5, b_ref));
    }
    chain(tail)
}

#[test]
fn concatenated_product_1d_slice_views_are_recognized_for_swiglu_and_glu() {
    // Rank-1 `[2N]` concatenated product split into `[0..4)` and `[4..8)` via `TensorSlice`.
    let swiglu = chain(vec![
        slice(3, 1, 0, 4),
        slice(4, 1, 4, 8),
        call(5, CALLS.silu, 3),
        binary(6, 7, MirBinOp::Mul, 5, 4),
    ]);
    let fused = recognize_chain(&swiglu, &place(1), MirScalarLayout::F32, false, &CALLS)
        .expect("concatenated 1D SwiGLU must fuse");
    assert_eq!(
        fused.epilogue,
        GemmEpilogue::PairedSwiGLU {
            bias_a: None,
            bias_b: None
        }
    );
    assert_eq!(
        fused.paired_weights,
        Some(PairedWeightForm::Concatenated { half_width: 4 })
    );
    assert_eq!(fused.destination, place(7));
    assert_eq!(fused.consumed_stmts, swiglu.len());
    // Product, both slice views, and SiLU intermediate are eliminated (not materialized).
    assert_eq!(
        fused.eliminated,
        vec![place(1), place(3), place(4), place(5)]
    );
    assert_eq!(
        recognize(&swiglu, &place(1), MirScalarLayout::F16, false, &CALLS),
        Some(GemmEpilogue::PairedSwiGLU {
            bias_a: None,
            bias_b: None
        })
    );
    // Passing the same product twice to the two-product recognizer still refuses.
    assert_eq!(
        recognize_paired(
            &swiglu,
            &place(1),
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );

    // GLU with reversed slice order (`[4..8)` before `[0..4)`), explicit step 1, biases, and commuted multiply.
    let glu_biased = chain(vec![
        slice_stepped(4, 1, 4, 8, 1),
        slice_stepped(3, 1, 0, 4, 1),
        binary(1, 10, MirBinOp::Add, 4, 13),
        binary(2, 11, MirBinOp::Add, 3, 12),
        call(5, CALLS.sigmoid, 10),
        binary(6, 7, MirBinOp::Mul, 5, 11),
    ]);
    let fused_glu = recognize_concatenated_chain(
        &glu_biased,
        &place(1),
        Some(ConcatenatedShape {
            rows: None,
            cols: 8,
        }),
        MirScalarLayout::F32,
        false,
        &CALLS,
    )
    .expect("concatenated 1D biased GLU must fuse");
    assert_eq!(
        fused_glu.epilogue,
        GemmEpilogue::PairedGlu {
            bias_a: Some(read(12)),
            bias_b: Some(read(13)),
        }
    );
    assert_eq!(
        fused_glu.paired_weights,
        Some(PairedWeightForm::Concatenated { half_width: 4 })
    );
    assert_eq!(
        fused_glu.eliminated,
        vec![place(1), place(3), place(4), place(10), place(11), place(5)]
    );
}

#[test]
fn concatenated_product_2d_slice_nd_column_halves_are_recognized() {
    // Cohere-style `[M=138, 2N=4608]` concatenated product split along columns into `[0..2304)` and `[2304..4608)`.
    let shape = ConcatenatedShape {
        rows: Some(138),
        cols: 4608,
    };
    let swiglu = nd_concatenated_chain(138, 2304, false, false, true);
    let fused = recognize_concatenated_chain(
        &swiglu,
        &place(1),
        Some(shape),
        MirScalarLayout::F32,
        false,
        &CALLS,
    )
    .expect("2D TensorSliceNd concatenated biased SwiGLU must fuse");
    assert_eq!(
        fused.epilogue,
        GemmEpilogue::PairedSwiGLU {
            bias_a: Some(read(40)),
            bias_b: Some(read(41)),
        }
    );
    assert_eq!(
        fused.paired_weights,
        Some(PairedWeightForm::Concatenated { half_width: 2304 })
    );
    assert_eq!(fused.destination, place(7));
    assert_eq!(fused.consumed_stmts, swiglu.len());
    assert_eq!(
        fused.eliminated,
        vec![place(1), place(3), place(4), place(30), place(31), place(5)]
    );

    // Inclusive bounds (`0..=137`, `0..=7`, `8..=15`) with GLU.
    let glu = nd_concatenated_chain(138, 8, true, true, false);
    let fused_glu = recognize_concatenated_chain(
        &glu,
        &place(1),
        Some(ConcatenatedShape {
            rows: Some(138),
            cols: 16,
        }),
        MirScalarLayout::F16,
        false,
        &CALLS,
    )
    .expect("2D inclusive TensorSliceNd concatenated GLU must fuse");
    assert_eq!(
        fused_glu.epilogue,
        GemmEpilogue::PairedGlu {
            bias_a: None,
            bias_b: None,
        }
    );
    assert_eq!(
        fused_glu.paired_weights,
        Some(PairedWeightForm::Concatenated { half_width: 8 })
    );
    assert_eq!(
        fused_glu.eliminated,
        vec![place(1), place(3), place(4), place(5)]
    );
}

#[test]
fn matmul_block_recognizes_both_paired_weight_forms_and_eliminates_intermediates() {
    // Form 1: separate paired weights `W_gate` (11), `W_up` (12) sharing input `X` (10).
    let separate = vec![
        matmul(1, 10, 11),
        matmul(2, 10, 12),
        binary(1, 3, MirBinOp::Add, 1, 13),
        binary(2, 4, MirBinOp::Add, 2, 14),
        call(5, CALLS.silu, 3),
        binary(3, 6, MirBinOp::Mul, 5, 4),
    ];
    let sep = recognize_matmul_block(&separate, MirScalarLayout::F32, false, &CALLS)
        .expect("separate paired weights must fuse");
    assert_eq!(sep.paired_weights, Some(PairedWeightForm::Separate));
    assert_eq!(
        sep.epilogue,
        GemmEpilogue::PairedSwiGLU {
            bias_a: Some(read(13)),
            bias_b: Some(read(14)),
        }
    );
    assert_eq!(sep.destination, place(6));
    assert_eq!(sep.consumed_stmts, separate.len());
    assert_eq!(
        sep.eliminated,
        vec![place(1), place(2), place(3), place(4), place(5)]
    );

    // Form 2a: pre-sliced concatenated `[2N, K]` weight `W` (20) sliced into `w_gate`, `w_up`,
    // transposed, and multiplied against shared `X` (10).
    let presliced = vec![
        slice(21, 20, 0, 8),
        slice(22, 20, 8, 16),
        transpose(23, 21),
        transpose(24, 22),
        matmul(1, 10, 23),
        matmul(2, 10, 24),
        call(5, CALLS.sigmoid, 2),
        binary(3, 6, MirBinOp::Mul, 1, 5),
    ];
    let pre = recognize_matmul_block(&presliced, MirScalarLayout::F32, false, &CALLS)
        .expect("pre-sliced concatenated weight GLU must fuse");
    assert_eq!(
        pre.paired_weights,
        Some(PairedWeightForm::Concatenated { half_width: 8 })
    );
    assert_eq!(
        pre.epilogue,
        GemmEpilogue::PairedGlu {
            bias_a: None,
            bias_b: None,
        }
    );
    assert_eq!(pre.destination, place(6));
    assert_eq!(pre.consumed_stmts, presliced.len());
    assert_eq!(
        pre.eliminated,
        vec![
            place(21),
            place(22),
            place(23),
            place(24),
            place(1),
            place(2),
            place(5),
        ]
    );

    // Form 2b: single `TensorMatMul(X, W_concat)` followed by 2D `TensorSliceNd` column halves.
    let mut output_split = vec![matmul(1, 10, 20)];
    output_split.extend(
        nd_concatenated_chain(138, 8, false, false, false)
            .into_iter()
            .skip(1),
    );
    let split = recognize_matmul_block(&output_split, MirScalarLayout::F32, false, &CALLS)
        .expect("output-split concatenated matmul SwiGLU must fuse");
    assert_eq!(
        split.paired_weights,
        Some(PairedWeightForm::Concatenated { half_width: 8 })
    );
    assert_eq!(split.destination, place(7));
    assert_eq!(split.consumed_stmts, output_split.len());
    assert_eq!(
        split.eliminated,
        vec![place(1), place(3), place(4), place(5)]
    );
}

#[test]
fn concatenated_and_paired_fallbacks_reject_multi_consumer_deterministic_shape_type_and_dependency()
{
    // 1. Deterministic execution refuses concatenated SwiGLU and GLU.
    let valid_1d = chain(vec![
        slice(3, 1, 0, 4),
        slice(4, 1, 4, 8),
        call(5, CALLS.silu, 3),
        binary(6, 7, MirBinOp::Mul, 5, 4),
    ]);
    assert_eq!(
        recognize(&valid_1d, &place(1), MirScalarLayout::F32, true, &CALLS),
        None
    );
    let valid_2d = nd_concatenated_chain(16, 8, false, true, false);
    assert_eq!(
        recognize_concatenated_chain(
            &valid_2d,
            &place(1),
            Some(ConcatenatedShape {
                rows: Some(16),
                cols: 16
            }),
            MirScalarLayout::F32,
            true,
            &CALLS
        ),
        None
    );

    // 2. Multi-consumer concatenated product (extra reader copies `p`) falls back.
    let mut extra_product_reader = valid_1d.clone();
    extra_product_reader.push(assign(10, 99, MirValueKind::Operand(read(1))));
    assert_eq!(
        recognize(
            &extra_product_reader,
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );

    // 3. Multi-consumer half-slice (extra reader observes gate half `3`) falls back.
    let mut extra_half_reader = valid_1d.clone();
    extra_half_reader.push(assign(10, 99, MirValueKind::Operand(read(3))));
    assert_eq!(
        recognize(
            &extra_half_reader,
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );

    // 4. Multi-consumer TensorSliceNd metadata list falls back.
    let mut extra_meta_reader = valid_2d.clone();
    extra_meta_reader.push(assign(10, 99, MirValueKind::Operand(read(20))));
    assert_eq!(
        recognize(
            &extra_meta_reader,
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );

    // 5. Incompatible shapes / slice bounds: overlap, gap, unequal width, non-zero start, step != 1.
    for bad in [
        // Overlapping: [0..4) and [3..8)
        chain(vec![
            slice(3, 1, 0, 4),
            slice(4, 1, 3, 8),
            call(5, CALLS.silu, 3),
            binary(6, 7, MirBinOp::Mul, 5, 4),
        ]),
        // Gap: [0..4) and [5..9)
        chain(vec![
            slice(3, 1, 0, 4),
            slice(4, 1, 5, 9),
            call(5, CALLS.silu, 3),
            binary(6, 7, MirBinOp::Mul, 5, 4),
        ]),
        // Unequal halves: [0..4) and [4..10)
        chain(vec![
            slice(3, 1, 0, 4),
            slice(4, 1, 4, 10),
            call(5, CALLS.silu, 3),
            binary(6, 7, MirBinOp::Mul, 5, 4),
        ]),
        // Non-zero start: [2..6) and [6..10)
        chain(vec![
            slice(3, 1, 2, 6),
            slice(4, 1, 6, 10),
            call(5, CALLS.silu, 3),
            binary(6, 7, MirBinOp::Mul, 5, 4),
        ]),
        // Non-unit step
        chain(vec![
            slice_stepped(3, 1, 0, 4, 2),
            slice_stepped(4, 1, 4, 8, 1),
            call(5, CALLS.silu, 3),
            binary(6, 7, MirBinOp::Mul, 5, 4),
        ]),
    ] {
        assert_eq!(
            recognize(&bad, &place(1), MirScalarLayout::F32, false, &CALLS),
            None
        );
    }

    // 6. Shape mismatches against known `ConcatenatedShape`:
    // Partial slice (slices cover 8 cols of a 12-col product).
    assert_eq!(
        recognize_concatenated_chain(
            &valid_1d,
            &place(1),
            Some(ConcatenatedShape {
                rows: None,
                cols: 12
            }),
            MirScalarLayout::F32,
            false,
            &CALLS,
        ),
        None
    );
    // Axis-0 `TensorSlice` refused on a 2D `[M, 2N]` product (axis 0 is rows, not columns).
    assert_eq!(
        recognize_concatenated_chain(
            &valid_1d,
            &place(1),
            Some(ConcatenatedShape {
                rows: Some(16),
                cols: 8
            }),
            MirScalarLayout::F32,
            false,
            &CALLS,
        ),
        None
    );
    // Wrong row extent in 2D `TensorSliceNd` (slices cover 16 rows of a 32-row product).
    assert_eq!(
        recognize_concatenated_chain(
            &valid_2d,
            &place(1),
            Some(ConcatenatedShape {
                rows: Some(32),
                cols: 16
            }),
            MirScalarLayout::F32,
            false,
            &CALLS,
        ),
        None
    );
    // Dropped axis (`keep = false`) in `TensorSliceNd`.
    let dropped_axis = chain(vec![
        array_construct(20, vec![int_op(1), int_op(1)]),
        array_construct(21, vec![bool_op(false), bool_op(true)]),
        array_construct(22, vec![bool_op(false), bool_op(false)]),
        array_construct(23, vec![int_op(0), int_op(0)]),
        array_construct(24, vec![int_op(1), int_op(4)]),
        slice_nd(3, 1, 23, 24, 20, 21, 22),
        array_construct(25, vec![int_op(0), int_op(4)]),
        array_construct(26, vec![int_op(1), int_op(8)]),
        slice_nd(4, 1, 25, 26, 20, 21, 22),
        call(5, CALLS.silu, 3),
        binary(6, 7, MirBinOp::Mul, 5, 4),
    ]);
    assert_eq!(
        recognize(
            &dropped_axis,
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );

    // 7. Incompatible types (`I32`, `Bf16`, `F64`).
    for bad_layout in [
        MirScalarLayout::I32,
        MirScalarLayout::Bf16,
        MirScalarLayout::F64,
    ] {
        assert_eq!(
            recognize(&valid_1d, &place(1), bad_layout, false, &CALLS),
            None
        );
    }

    // 8. Incompatible dependencies:
    // Two matmuls with DIFFERENT left operands (`x1` vs `x2`) do not share `X`.
    let unshared_x = vec![
        matmul(1, 10, 11),
        matmul(2, 99, 12),
        call(5, CALLS.silu, 1),
        binary(3, 6, MirBinOp::Mul, 5, 2),
    ];
    assert_eq!(
        recognize_matmul_block(&unshared_x, MirScalarLayout::F32, false, &CALLS),
        None
    );
    // Second matmul depends on first matmul's output (`b = x @ a`).
    let dependent_pair = vec![
        matmul(1, 10, 11),
        matmul(2, 10, 1),
        call(5, CALLS.silu, 1),
        binary(3, 6, MirBinOp::Mul, 5, 2),
    ];
    assert_eq!(
        recognize_matmul_block(&dependent_pair, MirScalarLayout::F32, false, &CALLS),
        None
    );
    // Scaled residual where `scale` aliases `residual`.
    let aliased_scale = chain(vec![
        binary(1, 2, MirBinOp::Mul, 4, 1),
        binary(2, 4, MirBinOp::Add, 4, 2),
    ]);
    assert_eq!(
        recognize(
            &aliased_scale,
            &place(1),
            MirScalarLayout::F32,
            false,
            &CALLS
        ),
        None
    );
}

#[test]
fn fused_epilogues_lower_to_single_stage_metal_kir_without_materializing_intermediates() {
    let metal = Target::metal();
    let check_program =
        |name: &str, fused: &super::gemm_epilogue::FusedEpilogue, expected_params: &[&str]| {
            let program = lower_fused_gemm_tile(
                name,
                fused,
                &metal,
                KernelTier::Default,
                Determinism::Bounded,
                0.5,
            )
            .expect("fused epilogue must lower to Metal KIR");
            // Single launch, zero scratch buffers, and only the live input/output buffers (no intermediates).
            assert_eq!(program.stages.len(), 1, "{name}: must stay one launch");
            assert!(
                program.scratch.is_empty(),
                "{name}: must not allocate scratch buffers"
            );
            let kernel = program.stages[0].kernel().expect("kernel stage");
            let param_names: Vec<&str> = kernel
                .params
                .iter()
                .filter_map(|p| match p {
                    radix_kir::Param::Buffer { name, .. } => Some(name.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(
                param_names, expected_params,
                "{name}: unexpected buffer params"
            );
            // Must contain a `Stmt::FragStore` carrying `Some(epilogue)`.
            assert!(
                kernel.body.iter().any(|stmt| matches!(
                    stmt,
                    Stmt::FragStore {
                        epilogue: Some(_),
                        ..
                    }
                )),
                "{name}: missing fused FragStore epilogue"
            );
            radix_kir::validate::validate(&program, &metal)
                .unwrap_or_else(|e| panic!("{name}: KIR validation failed: {e:?}"));
        };

    // 1. Bias + SiLU.
    let bias_silu_stmts = chain(vec![
        binary(1, 2, MirBinOp::Add, 1, 3),
        call(4, CALLS.silu, 2),
    ]);
    let bias_silu = recognize_chain(
        &bias_silu_stmts,
        &place(1),
        MirScalarLayout::F32,
        false,
        &CALLS,
    )
    .unwrap();
    check_program("bias_silu", &bias_silu, &["x", "w", "bias", "out"]);

    // 2. Scaled residual (in-place on `residual`, no separate `out` or scaled intermediate).
    let res_stmts = chain(vec![
        binary(1, 2, MirBinOp::Mul, 5, 1),
        binary(2, 4, MirBinOp::Add, 4, 2),
    ]);
    let res = recognize_chain(&res_stmts, &place(1), MirScalarLayout::F32, false, &CALLS).unwrap();
    check_program("scaled_residual", &res, &["x", "w", "residual"]);

    // 3. Separate paired weights SwiGLU with biases (`w_gate`, `w_up` sharing `x`).
    let sep_stmts = chain(vec![
        binary(1, 3, MirBinOp::Add, 1, 6),
        binary(2, 5, MirBinOp::Add, 2, 7),
        call(8, CALLS.silu, 3),
        binary(4, 4, MirBinOp::Mul, 8, 5),
    ]);
    let sep = recognize_paired_chain(
        &sep_stmts,
        &place(1),
        &place(2),
        MirScalarLayout::F32,
        false,
        &CALLS,
    )
    .unwrap();
    check_program(
        "paired_separate_swiglu",
        &sep,
        &["x", "w_gate", "w_up", "bias_a", "bias_b", "out"],
    );

    // 4. Concatenated `[2N, K]` weight GLU (`w_concat` only, no `[M, 2N]` intermediate).
    let concat_stmts = nd_concatenated_chain(8, 8, false, true, false);
    let concat = recognize_concatenated_chain(
        &concat_stmts,
        &place(1),
        Some(ConcatenatedShape {
            rows: Some(8),
            cols: 16,
        }),
        MirScalarLayout::F32,
        false,
        &CALLS,
    )
    .unwrap();
    check_program("paired_concat_glu", &concat, &["x", "w_concat", "out"]);

    // 5. Strict determinism and targets without fragments refuse fused lowering cleanly.
    assert!(
        lower_fused_gemm_tile(
            "strict_concat",
            &concat,
            &metal,
            KernelTier::Default,
            Determinism::Deterministic,
            1.0,
        )
        .is_none()
    );
    assert!(
        lower_fused_gemm_tile(
            "strict_residual",
            &res,
            &metal,
            KernelTier::Default,
            Determinism::Deterministic,
            0.5,
        )
        .is_none()
    );
    assert!(
        lower_fused_gemm_tile(
            "wgsl_no_frag",
            &bias_silu,
            &Target::wgsl(),
            KernelTier::Default,
            Determinism::Bounded,
            1.0,
        )
        .is_none()
    );
}

#[test]
fn recognized_epilogue_converts_to_the_kir_carrier() {
    let place = radix_kir::Place::Buffer {
        param: "bias".to_owned(),
        index: Box::new(radix_kir::build::expr::lit_u32(0)),
    };
    let by_place = |_: &MirOperand| Some(place.clone());
    let by_expr = |_: &MirOperand| Some(radix_kir::build::expr::lit_f32(0.5));
    let by_mir = |_: &MirPlace| Some(place.clone());
    assert_eq!(
        GemmEpilogue::BiasSilu { bias: read(3) }.to_kir(&by_place, &by_expr, &by_mir, None),
        Some(radix_kir::FragEpilogue::BiasSilu {
            place: place.clone()
        })
    );
    assert_eq!(
        GemmEpilogue::Silu.to_kir(&by_place, &by_expr, &by_mir, None),
        Some(radix_kir::FragEpilogue::Silu)
    );
    // An unresolved operand refuses conversion so the chain lowers unfused.
    let none = |_: &MirOperand| None;
    assert_eq!(
        GemmEpilogue::Bias { bias: read(3) }.to_kir(&none, &by_expr, &by_mir, None),
        None
    );
    assert_eq!(
        GemmEpilogue::PairedGlu {
            bias_a: None,
            bias_b: None
        }
        .to_kir(&by_place, &by_expr, &by_mir, Some(radix_kir::FragId(4))),
        Some(radix_kir::FragEpilogue::PairedGlu {
            gate: radix_kir::FragId(4),
            bias_a: None,
            bias_b: None
        })
    );
}
