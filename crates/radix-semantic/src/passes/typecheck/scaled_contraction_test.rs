//! Scaled-operand validation over typed fixtures: identity preservation across
//! every ruled orientation, and refusal of each invalid evidence class.

use radix_lexer::Interner;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

use super::flow_range::RangeFlow;
use crate::scaled_contraction::{
    AxisSize, GroupWidth, NoFacts, ScaledContractionError as E, ScaledOperand, ScaledOrientation,
    validate_scaled_contraction,
};
use crate::tensor_type_directed::CountTerm;

fn tensor(
    types: &mut TypeTable,
    elem: radix_types::TypeId,
    axes: Vec<IndexExpr>,
) -> radix_types::TypeId {
    let ids: Vec<_> = axes
        .into_iter()
        .map(|axis| types.intern_index(axis))
        .collect();
    let shape = if ids.len() == 1 {
        ids[0]
    } else {
        types.intern_index(IndexExpr::Tuple(ids))
    };
    types.tensor_with_shape(elem, shape)
}

fn static_case() -> (
    TypeTable,
    ScaledOperand,
    Vec<(ScaledOrientation, radix_types::TypeId)>,
) {
    let mut types = TypeTable::new();
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let w = tensor(
        &mut types,
        i8,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(8)],
    );
    let scales = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(2)],
    );
    let biases = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(2)],
    );
    let x = tensor(&mut types, f32, vec![IndexExpr::Literal(8)]);
    let b = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(8), IndexExpr::Literal(3)],
    );
    let a = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(5), IndexExpr::Literal(8)],
    );
    let dy = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(5), IndexExpr::Literal(4)],
    );
    let x4 = tensor(&mut types, f32, vec![IndexExpr::Literal(4)]);
    let b4 = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(3)],
    );
    let peers = vec![
        (ScaledOrientation::Left, x),
        (ScaledOrientation::Left, b),
        (ScaledOrientation::TransposedLeft, x4),
        (ScaledOrientation::TransposedLeft, b4),
        (ScaledOrientation::TransposedRight, a),
        (ScaledOrientation::TransposedRight, x),
        (ScaledOrientation::UntransposedRight, dy),
        (ScaledOrientation::UntransposedRight, x4),
    ];
    (
        types,
        ScaledOperand {
            weights: w,
            scales,
            biases: Some(biases),
        },
        peers,
    )
}

#[test]
fn scaled_contraction_static_evidence_preserves_operand_identity_in_every_orientation() {
    let (types, operand, peers) = static_case();
    for (orientation, peer) in peers {
        let validated = validate_scaled_contraction(&types, operand, peer, orientation, &NoFacts)
            .unwrap_or_else(|e| panic!("{orientation:?}: {e:?}"));
        assert_eq!(validated.operand, operand, "{orientation:?}");
        assert_eq!(validated.orientation, orientation);
        assert_eq!(validated.element, operand_scales_elem(&types, operand));
        assert_eq!(
            validated.evidence,
            crate::scaled_contraction::ScaledEvidence {
                rows: AxisSize::Literal(4),
                contracted: AxisSize::Literal(8),
                groups: 2,
                group_width: GroupWidth::Literal(4),
            },
            "{orientation:?}"
        );
    }
}

fn operand_scales_elem(types: &TypeTable, operand: ScaledOperand) -> radix_types::TypeId {
    match types.get(operand.scales) {
        radix_types::Type::Tensor(elem, _) => *elem,
        _ => panic!("scales must be a tensor"),
    }
}

#[test]
fn scaled_contraction_optional_bias_identity_is_preserved_or_absent() {
    let (types, operand, peers) = static_case();
    let (orientation, peer) = peers[0];
    let with = validate_scaled_contraction(&types, operand, peer, orientation, &NoFacts).unwrap();
    assert_eq!(with.operand.biases, operand.biases);
    let without = ScaledOperand {
        biases: None,
        ..operand
    };
    let validated =
        validate_scaled_contraction(&types, without, peer, orientation, &NoFacts).unwrap();
    assert_eq!(validated.operand.biases, None);
    assert_eq!(validated.operand.weights, operand.weights);
    assert_eq!(validated.operand.scales, operand.scales);
}

#[test]
fn scaled_contraction_rejects_invalid_rank_rows_groups_and_bias_shape() {
    let (mut types, operand, peers) = static_case();
    let (orientation, peer) = peers[0];
    let f32 = operand_scales_elem(&types, operand);
    let rank3 = tensor(
        &mut types,
        f32,
        vec![
            IndexExpr::Literal(4),
            IndexExpr::Literal(8),
            IndexExpr::Literal(1),
        ],
    );
    let wrong_rows = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(5), IndexExpr::Literal(2)],
    );
    let wrong_groups = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(4)],
    );
    let zero_groups = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(0)],
    );
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let bias_other_elem = tensor(
        &mut types,
        u8,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(2)],
    );
    let i16 = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let scale_int = tensor(
        &mut types,
        i16,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(2)],
    );
    let text = types.intern(radix_types::Type::Primitive(Primitive::String));
    let w_text = tensor(
        &mut types,
        text,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(8)],
    );
    let check =
        |o: ScaledOperand| validate_scaled_contraction(&types, o, peer, orientation, &NoFacts);
    for (bad, expected) in [
        (
            ScaledOperand {
                weights: rank3,
                ..operand
            },
            E::WeightsRank,
        ),
        (
            ScaledOperand {
                scales: rank3,
                ..operand
            },
            E::ScalesRank,
        ),
        (
            ScaledOperand {
                biases: Some(rank3),
                ..operand
            },
            E::BiasRank,
        ),
        (
            ScaledOperand {
                scales: wrong_rows,
                ..operand
            },
            E::ScaleRows,
        ),
        (
            ScaledOperand {
                biases: Some(wrong_groups),
                ..operand
            },
            E::BiasShape,
        ),
        (
            ScaledOperand {
                scales: zero_groups,
                biases: None,
                ..operand
            },
            E::ZeroGroups,
        ),
        (
            ScaledOperand {
                biases: Some(bias_other_elem),
                ..operand
            },
            E::BiasElement,
        ),
        (
            ScaledOperand {
                scales: scale_int,
                biases: None,
                ..operand
            },
            E::ScaleElement,
        ),
        (
            ScaledOperand {
                weights: w_text,
                biases: None,
                ..operand
            },
            E::WeightsElement,
        ),
    ] {
        assert_eq!(check(bad).unwrap_err(), expected);
    }
    // The unchanged operand over the same peers is still admitted.
    assert!(check(operand).is_ok());
}

#[test]
fn scaled_contraction_rejects_mismatched_contracting_extents_and_peer_rank() {
    let (mut types, operand, peers) = static_case();
    let f32 = operand_scales_elem(&types, operand);
    // [N, K] ⋅ [K'] with K' != K
    let short = tensor(&mut types, f32, vec![IndexExpr::Literal(7)]);
    // [M, K'] ⋅ [N, K]⊺ with K' != K
    let narrow = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(5), IndexExpr::Literal(7)],
    );
    // [M, N'] ⋅ [N, K] with N' != N
    let wide = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(5), IndexExpr::Literal(5)],
    );
    let batched = tensor(
        &mut types,
        f32,
        vec![
            IndexExpr::Literal(2),
            IndexExpr::Literal(8),
            IndexExpr::Literal(3),
        ],
    );
    let check = |peer, orientation| {
        validate_scaled_contraction(&types, operand, peer, orientation, &NoFacts)
    };
    assert_eq!(
        check(short, ScaledOrientation::Left).unwrap_err(),
        E::ContractExtent
    );
    assert_eq!(
        check(narrow, ScaledOrientation::TransposedRight).unwrap_err(),
        E::ContractExtent
    );
    assert_eq!(
        check(wide, ScaledOrientation::UntransposedRight).unwrap_err(),
        E::ContractExtent
    );
    assert_eq!(
        check(short, ScaledOrientation::TransposedLeft).unwrap_err(),
        E::ContractExtent
    );
    for orientation in [
        ScaledOrientation::Left,
        ScaledOrientation::TransposedLeft,
        ScaledOrientation::TransposedRight,
        ScaledOrientation::UntransposedRight,
    ] {
        assert_eq!(
            check(batched, orientation).unwrap_err(),
            E::PeerRank,
            "{orientation:?}"
        );
    }
    assert_eq!(
        check(f32, ScaledOrientation::Left).unwrap_err(),
        E::PeerRank
    );
    // The admitted peers still pass, so the refusals above are the extents' own.
    for (orientation, peer) in peers {
        assert!(check(peer, orientation).is_ok(), "{orientation:?}");
    }
}

#[test]
fn scaled_contraction_rejects_known_non_divisibility_and_unresolved_proof() {
    let (mut types, operand, peers) = static_case();
    let (orientation, _) = peers[0];
    let f32 = operand_scales_elem(&types, operand);
    let i8 = match types.get(operand.weights) {
        radix_types::Type::Tensor(elem, _) => *elem,
        _ => unreachable!(),
    };
    // K = 9, G = 2: literal non-divisibility.
    let w9 = tensor(
        &mut types,
        i8,
        vec![IndexExpr::Literal(4), IndexExpr::Literal(9)],
    );
    let peer9 = tensor(&mut types, f32, vec![IndexExpr::Literal(9)]);
    assert_eq!(
        validate_scaled_contraction(
            &types,
            ScaledOperand {
                weights: w9,
                ..operand
            },
            peer9,
            orientation,
            &NoFacts
        )
        .unwrap_err(),
        E::NotDivisible
    );
    // K = k (a size parameter), G = 2, no dominating fact: unresolved.
    let mut interner = Interner::new();
    let k = interner.intern("K");
    let wk = tensor(
        &mut types,
        i8,
        vec![IndexExpr::Literal(4), IndexExpr::Param(k)],
    );
    let peer_k = tensor(&mut types, f32, vec![IndexExpr::Param(k)]);
    let symbolic = ScaledOperand {
        weights: wk,
        ..operand
    };
    assert_eq!(
        validate_scaled_contraction(&types, symbolic, peer_k, orientation, &NoFacts).unwrap_err(),
        E::Unresolved
    );
    // An unrelated dominating equality does not prove this K.
    let mut flow = RangeFlow::default();
    let w = interner.intern("W");
    flow.assume_equal_counts(
        CountTerm {
            coefficient: 1,
            factors: vec![w],
        },
        CountTerm {
            coefficient: 6,
            factors: vec![],
        },
    );
    assert_eq!(
        validate_scaled_contraction(&types, symbolic, peer_k, orientation, &flow).unwrap_err(),
        E::Unresolved
    );
    // A dominating `k == 2 * w` proves K % G == 0 and names the group width.
    flow.assume_equal_counts(
        CountTerm {
            coefficient: 1,
            factors: vec![k],
        },
        CountTerm {
            coefficient: 2,
            factors: vec![w],
        },
    );
    let validated =
        validate_scaled_contraction(&types, symbolic, peer_k, orientation, &flow).unwrap();
    assert_eq!(validated.operand.weights, wk);
    assert_eq!(validated.evidence.groups, 2);
    assert_eq!(
        validated.evidence.group_width,
        GroupWidth::Quotient(CountTerm {
            coefficient: 1,
            factors: vec![w]
        })
    );
    // Another size parameter with no fact of its own: the `k` fact does not transfer.
    let (other, other_peer) = {
        let p = interner.intern("P");
        let wp = tensor(
            &mut types,
            i8,
            vec![IndexExpr::Literal(4), IndexExpr::Param(p)],
        );
        let pp = tensor(&mut types, f32, vec![IndexExpr::Param(p)]);
        (
            ScaledOperand {
                weights: wp,
                ..operand
            },
            pp,
        )
    };
    assert_eq!(
        validate_scaled_contraction(&types, other, other_peer, orientation, &flow).unwrap_err(),
        E::Unresolved
    );
}

#[test]
fn scaled_contraction_undominated_evidence_does_not_prove_divisibility() {
    let (mut types, operand, peers) = static_case();
    let (orientation, _) = peers[0];
    let f32 = operand_scales_elem(&types, operand);
    let i8 = match types.get(operand.weights) {
        radix_types::Type::Tensor(elem, _) => *elem,
        _ => unreachable!(),
    };
    let mut interner = Interner::new();
    let k = interner.intern("K");
    let w = interner.intern("W");
    let wk = tensor(
        &mut types,
        i8,
        vec![IndexExpr::Literal(4), IndexExpr::Param(k)],
    );
    let peer_k = tensor(&mut types, f32, vec![IndexExpr::Param(k)]);
    let symbolic = ScaledOperand {
        weights: wk,
        ..operand
    };
    let fact = (
        CountTerm {
            coefficient: 1,
            factors: vec![k],
        },
        CountTerm {
            coefficient: 2,
            factors: vec![w],
        },
    );
    // Either spelling of the same dominating assertion is one canonical fact.
    for (left, right) in [
        (fact.0.clone(), fact.1.clone()),
        (fact.1.clone(), fact.0.clone()),
    ] {
        let mut flow = RangeFlow::default();
        let recorded = flow.assume_equal_counts(left, right);
        assert!(
            validate_scaled_contraction(&types, symbolic, peer_k, orientation, &flow).is_ok(),
            "a dominating `k == 2 * w` proves the groups"
        );
        // Retracted at the assertion's block end, it no longer dominates: unresolved.
        if let Some(pair) = recorded {
            flow.retract_equal_counts(&pair);
        }
        assert_eq!(
            validate_scaled_contraction(&types, symbolic, peer_k, orientation, &flow).unwrap_err(),
            E::Unresolved
        );
    }
    // A fresh engine (the assertion elsewhere, not dominating) proves nothing.
    assert_eq!(
        validate_scaled_contraction(&types, symbolic, peer_k, orientation, &RangeFlow::default())
            .unwrap_err(),
        E::Unresolved
    );
}

#[test]
fn scaled_contraction_group_facts_quotient_requires_the_group_factor() {
    let mut interner = Interner::new();
    let k = interner.intern("K");
    let w = interner.intern("W");
    let g = CountTerm {
        coefficient: 2,
        factors: vec![],
    };
    let two_w = CountTerm {
        coefficient: 2,
        factors: vec![w],
    };
    assert_eq!(
        crate::scaled_contraction::quotient_of(&two_w, &g),
        Some(CountTerm {
            coefficient: 1,
            factors: vec![w]
        })
    );
    let three_w = CountTerm {
        coefficient: 3,
        factors: vec![w],
    };
    assert_eq!(crate::scaled_contraction::quotient_of(&three_w, &g), None);
    let bare_k = CountTerm {
        coefficient: 1,
        factors: vec![k],
    };
    assert_eq!(crate::scaled_contraction::quotient_of(&bare_k, &g), None);
}

#[test]
fn scaled_contraction_untransposed_rhs_proves_physical_k_not_rows() {
    let (mut types, operand, _) = static_case();
    let mut interner = Interner::new();
    let n = interner.intern("N");
    let k = interner.intern("K");
    let w = interner.intern("W");
    let row_width = interner.intern("R");
    let f32 = operand_scales_elem(&types, operand);
    let i8 = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let weights = tensor(
        &mut types,
        i8,
        vec![IndexExpr::Param(n), IndexExpr::Param(k)],
    );
    let scales = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Param(n), IndexExpr::Literal(2)],
    );
    let peer = tensor(
        &mut types,
        f32,
        vec![IndexExpr::Literal(5), IndexExpr::Param(n)],
    );
    let operand = ScaledOperand {
        weights,
        scales,
        biases: None,
    };
    let check = |facts| {
        validate_scaled_contraction(
            &types,
            operand,
            peer,
            ScaledOrientation::UntransposedRight,
            facts,
        )
    };
    let term = |coefficient, symbol| CountTerm {
        coefficient,
        factors: vec![symbol],
    };
    let mut facts = RangeFlow::default();
    facts.assume_equal_counts(term(1, n), term(2, row_width));
    assert_eq!(check(&facts).unwrap_err(), E::Unresolved);

    // The valid fact is enough even without any divisibility fact about N.
    let mut facts = RangeFlow::default();
    facts.assume_equal_counts(term(1, k), term(2, w));
    let evidence = check(&facts).unwrap().evidence;
    assert_eq!(evidence.rows, AxisSize::Parameter(n));
    assert_eq!(evidence.contracted, AxisSize::Parameter(k));
    assert_eq!(evidence.group_width, GroupWidth::Quotient(term(1, w)));
}

#[test]
fn scaled_contraction_every_refusal_names_a_distinct_registered_diagnostic() {
    use radix_diagnostics::DiagnosticId;
    let refusals = [
        E::WeightsRank,
        E::WeightsElement,
        E::ScalesRank,
        E::ScaleElement,
        E::ScaleRows,
        E::ZeroGroups,
        E::BiasRank,
        E::BiasElement,
        E::BiasShape,
        E::PeerRank,
        E::ContractExtent,
        E::NotDivisible,
        E::Unresolved,
    ];
    let codes: Vec<String> = refusals
        .iter()
        .map(|refusal| refusal.diagnostic().code().to_string())
        .collect();
    let mut unique = codes.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), refusals.len(), "{codes:?}");
    for code in &codes {
        assert!(code.starts_with("E1"), "{code}");
    }
    assert_eq!(
        DiagnosticId::from_code("E1893"),
        Some(DiagnosticId::ScaledWeightsRank)
    );
    assert_eq!(
        DiagnosticId::from_code("E1905"),
        Some(DiagnosticId::ScaledUnresolved)
    );
}
