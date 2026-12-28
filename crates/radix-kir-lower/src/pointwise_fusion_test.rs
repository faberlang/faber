use super::tests::{collection_statement, device_function, rank2_tensor_ty};
use crate::kernel_decomposition::decompose_kernel_function_split_with_boundaries;
use crate::pointwise_fusion::{
    PointwiseFusionCandidate,
    PointwiseFusionPolicy::{self, ForceMaterialized, Optimized},
    analyze_pointwise_fusion,
};
use radix_mir::{MirCollectionOp, MirValidationContext};
use radix_types::TypeTable;
use std::collections::BTreeSet;

/// `t = a * b; u = t + c` over rank-2 `f32` tensors, with optional extra statements.
fn pointwise_body(types: &mut TypeTable, extra: Vec<MirCollectionOp>) -> radix_mir::MirFunction {
    let r2 = rank2_tensor_ty(types, [4, 4]);
    let mut statements = vec![
        collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2.clone()),
        collection_statement(MirCollectionOp::TensorAdd, &[2, 3], 4, r2.clone()),
    ];
    statements.extend(
        extra
            .into_iter()
            .map(|op| collection_statement(op, &[2, 3], 5, r2.clone())),
    );
    device_function(
        &[(0, r2.clone()), (1, r2.clone()), (3, r2.clone())],
        statements,
        Some(4),
        r2,
    )
}

fn candidate(
    policy: PointwiseFusionPolicy,
    function: &radix_mir::MirFunction,
    types: &TypeTable,
) -> Option<PointwiseFusionCandidate> {
    let validation = MirValidationContext::new(types);
    analyze_pointwise_fusion(function, &validation, policy)
        .candidates
        .into_iter()
        .next()
}

#[test]
fn companion_pointwise_single_use_producer_folds_only_when_optimized() {
    let mut types = TypeTable::default();
    let function = pointwise_body(&mut types, vec![]);
    let candidate = candidate(Optimized, &function, &types)
        .expect("a single-use producer read by a returned pointwise consumer is a candidate");
    assert_eq!(
        candidate,
        PointwiseFusionCandidate {
            producer: 0,
            consumer: 1,
            fold: true
        }
    );
    let validation = MirValidationContext::new(&types);
    let forced = analyze_pointwise_fusion(&function, &validation, ForceMaterialized);
    assert!(
        !forced.candidates[0].fold,
        "the control materializes the same pair"
    );
    assert_eq!(forced.forced_boundaries(), BTreeSet::from([1]));
}

#[test]
fn companion_pointwise_shared_or_returned_producer_is_not_a_candidate() {
    let mut types = TypeTable::default();
    // A second consumer reads the producer: it must retain storage.
    let shared = pointwise_body(&mut types, vec![MirCollectionOp::TensorSub]);
    for policy in [Optimized, ForceMaterialized] {
        assert!(
            candidate(policy, &shared, &types).is_some_and(|c| !c.fold),
            "a shared producer keeps storage under {policy:?}"
        );
    }
    // The producer itself is returned alongside its consumer's read.
    let mut types = TypeTable::default();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let returned = device_function(
        &[(0, r2.clone()), (1, r2.clone()), (3, r2.clone())],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 3], 4, r2.clone()),
        ],
        Some(2),
        r2,
    );
    assert!(
        candidate(Optimized, &returned, &types).is_some_and(|c| !c.fold),
        "a returned producer keeps storage"
    );
}

#[test]
fn companion_pointwise_redefined_producer_or_intervening_operand_write_is_not_a_candidate() {
    let mut types = TypeTable::default();
    let redefined = pointwise_body(&mut types, vec![MirCollectionOp::TensorMul]);
    assert!(
        candidate(Optimized, &redefined, &types).is_some_and(|c| !c.fold),
        "a second definition of the producer's slot blocks the fold"
    );
    let mut types = TypeTable::default();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let intervening = device_function(
        &[(0, r2.clone()), (1, r2.clone()), (3, r2.clone())],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2.clone()),
            // A plain forward of an operand the consumer reads: not pointwise, and it
            // rewrites that operand between the pair.
            radix_mir::MirStatement {
                kind: radix_mir::MirStatementKind::Assign {
                    place: radix_mir::MirPlace::local(radix_mir::MirLocalId(3)),
                    value: radix_mir::MirValue {
                        id: radix_mir::MirValueId(0),
                        kind: radix_mir::MirValueKind::Operand(radix_mir::MirOperand::Place(
                            radix_mir::MirPlace::local(radix_mir::MirLocalId(0)),
                        )),
                        ty: r2.clone(),
                        span: radix_lexer::Span::default(),
                    },
                },
                span: radix_lexer::Span::default(),
            },
            collection_statement(MirCollectionOp::TensorAdd, &[2, 3], 4, r2.clone()),
        ],
        Some(4),
        r2,
    );
    assert!(
        candidate(Optimized, &intervening, &types).is_some_and(|c| !c.fold),
        "a write to the consumer's operand between the pair blocks the fold"
    );
}

#[test]
fn companion_pointwise_non_f32_shape_mismatch_unsupported_op_and_repeated_operand_materialize() {
    use radix_mir::MirType;
    use radix_types::{IndexExpr, NumericWidth, Primitive, Type};

    let mut types = TypeTable::default();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let f64_id = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim4, dim4]));
    let r2_f64 = MirType::semantic(types.intern(Type::Tensor(f64_id, shape)));
    let f64_fn = device_function(
        &[
            (0, r2_f64.clone()),
            (1, r2_f64.clone()),
            (3, r2_f64.clone()),
        ],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2_f64.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 3], 4, r2_f64.clone()),
        ],
        Some(4),
        r2_f64,
    );
    let validation = MirValidationContext::new(&types);
    assert!(
        analyze_pointwise_fusion(&f64_fn, &validation, Optimized)
            .forced_boundaries()
            .contains(&1)
    );

    let r2_mismatch = rank2_tensor_ty(&mut types, [1, 4]);
    let mismatch_fn = device_function(
        &[
            (0, r2_mismatch.clone()),
            (1, r2_mismatch.clone()),
            (3, r2.clone()),
        ],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2_mismatch),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 3], 4, r2.clone()),
        ],
        Some(4),
        r2.clone(),
    );
    let validation = MirValidationContext::new(&types);
    assert!(
        analyze_pointwise_fusion(&mismatch_fn, &validation, Optimized)
            .forced_boundaries()
            .contains(&1)
    );

    let div_fn = device_function(
        &[(0, r2.clone()), (1, r2.clone()), (3, r2.clone())],
        vec![
            collection_statement(MirCollectionOp::TensorDiv, &[0, 1], 2, r2.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 3], 4, r2.clone()),
        ],
        Some(4),
        r2.clone(),
    );
    let validation = MirValidationContext::new(&types);
    assert!(
        !analyze_pointwise_fusion(&div_fn, &validation, Optimized)
            .forced_boundaries()
            .contains(&1)
    );

    let repeated_fn = device_function(
        &[(0, r2.clone()), (1, r2.clone())],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[2, 2], 3, r2.clone()),
        ],
        Some(3),
        r2,
    );
    let validation = MirValidationContext::new(&types);
    for policy in [Optimized, ForceMaterialized] {
        assert!(
            analyze_pointwise_fusion(&repeated_fn, &validation, policy)
                .forced_boundaries()
                .contains(&1),
            "repeated operand t + t must materialize under {policy:?}"
        );
    }
}

#[test]
fn companion_pointwise_materialized_boundary_splits_the_pointwise_stage() {
    let mut types = TypeTable::default();
    let function = pointwise_body(&mut types, vec![]);
    let validation = MirValidationContext::new(&types);
    let limit = radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT;
    let fused = decompose_kernel_function_split_with_boundaries(
        &function,
        &validation,
        limit,
        false,
        true,
        false,
        &BTreeSet::new(),
    )
    .expect("the pointwise pair decomposes");
    assert_eq!(
        fused.subchains.len(),
        1,
        "an optimized pair shares one stage"
    );
    let materialized = decompose_kernel_function_split_with_boundaries(
        &function,
        &validation,
        limit,
        false,
        true,
        false,
        &BTreeSet::from([1]),
    )
    .expect("the materialized pair decomposes");
    assert_eq!(
        materialized.subchains.len(),
        2,
        "the control gives the producer its own stage"
    );
}

#[test]
fn widened_pointwise_chain_obeys_fusion_policy() {
    let mut types = TypeTable::default();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let function = device_function(
        &[(0, r2.clone()), (1, r2.clone()), (3, r2.clone())],
        vec![
            collection_statement(MirCollectionOp::TensorMul, &[0, 1], 2, r2.clone()),
            collection_statement(MirCollectionOp::TensorDiv, &[2, 3], 4, r2.clone()),
            collection_statement(MirCollectionOp::TensorAdd, &[4, 3], 5, r2.clone()),
        ],
        Some(5),
        r2,
    );
    let validation = MirValidationContext::new(&types);
    for (policy, expected) in [(Optimized, 1), (ForceMaterialized, 3)] {
        let decision = analyze_pointwise_fusion(&function, &validation, policy);
        let decomposition = decompose_kernel_function_split_with_boundaries(
            &function,
            &validation,
            radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
            false,
            true,
            false,
            &decision.forced_boundaries(),
        )
        .expect("the pointwise chain decomposes");
        assert_eq!(decomposition.subchains.len(), expected, "{policy:?}");
    }
}
