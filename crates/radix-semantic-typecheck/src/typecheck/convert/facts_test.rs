use super::*;

#[test]
fn symbolic_integer_facts_do_not_claim_a_width() {
    let mut types = radix_types::TypeTable::new();
    let width = types.intern_index(radix_types::IndexExpr::Param(radix_lexer::Symbol(1)));
    let signed = types.symbolic_signed(width);
    let unsigned = types.symbolic_unsigned(width);
    let signed = numeric_fact(types.get(signed)).unwrap().family;
    let unsigned = numeric_fact(types.get(unsigned)).unwrap().family;
    let bare_signed = numeric_fact(&Type::Primitive(Primitive::Signed))
        .unwrap()
        .family;
    let bare_unsigned = numeric_fact(&Type::Primitive(Primitive::Unsigned))
        .unwrap()
        .family;
    assert!(matches!(
        signed,
        NumericFactFamily::SignedInt { rank: None }
    ));
    assert!(matches!(
        unsigned,
        NumericFactFamily::UnsignedInt { rank: None }
    ));
    assert!(matches!(
        bare_signed,
        NumericFactFamily::SignedInt { rank: Some(64) }
    ));
    assert!(matches!(
        bare_unsigned,
        NumericFactFamily::UnsignedInt { rank: Some(64) }
    ));
    let small = numeric_fact(&Type::SizedNumeric(Primitive::Int, NumericWidth::U8))
        .unwrap()
        .family;
    assert!(small.integer_flows_into(bare_signed));
    assert!(!bare_unsigned.integer_flows_into(bare_signed));
    assert!(!signed.admits(bare_signed));
    assert!(!bare_signed.admits(signed));
    assert!(!unsigned.integer_flows_into(bare_signed));
    assert!(!bare_unsigned.admits(unsigned));
    assert!(signed.integer_flows_into(NumericFactFamily::Unbounded));
    assert!(unsigned.integer_flows_into(NumericFactFamily::Unbounded));
}

/// A stable spelling for a family class, for assertion messages.
fn family_label(family: &NumericFactFamily) -> &'static str {
    match family {
        NumericFactFamily::SignedInt { .. } => "signed-signed",
        NumericFactFamily::UnsignedInt { .. } => "unsigned-signed",
        NumericFactFamily::Modular { .. } => "modular",
        NumericFactFamily::ModularSigned { .. } => "modular-signed",
        NumericFactFamily::SaturatingSigned { .. } => "saturating-signed",
        NumericFactFamily::SaturatingUnsigned { .. } => "saturating-unsigned",
        NumericFactFamily::Float { .. } => "float",
        NumericFactFamily::Decimal => "decimal",
        NumericFactFamily::Unbounded => "inf",
    }
}

/// Representatives of every `NumericFactFamily` class: two differing
/// concrete ranks per rankable family so the truth table exercises widening
/// and narrowing, plus the rank-less shape where a family has one.
fn fact_family_table() -> [NumericFactFamily; 19] {
    [
        NumericFactFamily::SignedInt { rank: Some(8) },
        NumericFactFamily::SignedInt { rank: Some(16) },
        NumericFactFamily::SignedInt { rank: None },
        NumericFactFamily::UnsignedInt { rank: Some(8) },
        NumericFactFamily::UnsignedInt { rank: Some(16) },
        NumericFactFamily::UnsignedInt { rank: None },
        NumericFactFamily::Modular { rank: 8 },
        NumericFactFamily::Modular { rank: 16 },
        NumericFactFamily::ModularSigned { rank: 8 },
        NumericFactFamily::ModularSigned { rank: 16 },
        NumericFactFamily::SaturatingSigned { rank: 8 },
        NumericFactFamily::SaturatingSigned { rank: 16 },
        NumericFactFamily::SaturatingUnsigned { rank: 8 },
        NumericFactFamily::SaturatingUnsigned { rank: 16 },
        NumericFactFamily::Float { rank: Some(1) },
        NumericFactFamily::Float { rank: Some(2) },
        NumericFactFamily::Float { rank: None },
        NumericFactFamily::Decimal,
        NumericFactFamily::Unbounded,
    ]
}

/// Bounded truth-table proof over every `NumericFactFamily` pairing: the
/// widening and admission relations agree with their closed-form rules on
/// the whole domain. The matches in `integer_flows_into` and `admits` are
/// exhaustive, so a newly added family fails to compile until its row is
/// decided and this table grows a class with it.
#[test]
fn numeric_fact_family_truth_table_matches_the_closed_form() {
    let integer_like = |family: &NumericFactFamily| {
        matches!(
            family,
            NumericFactFamily::SignedInt { .. }
                | NumericFactFamily::UnsignedInt { .. }
                | NumericFactFamily::Modular { .. }
                | NumericFactFamily::ModularSigned { .. }
                | NumericFactFamily::SaturatingSigned { .. }
                | NumericFactFamily::SaturatingUnsigned { .. }
                | NumericFactFamily::Unbounded
        )
    };
    let same_family = |a: &NumericFactFamily, b: &NumericFactFamily| {
        matches!(
            (a, b),
            (
                NumericFactFamily::SignedInt { .. },
                NumericFactFamily::SignedInt { .. }
            ) | (
                NumericFactFamily::UnsignedInt { .. },
                NumericFactFamily::UnsignedInt { .. }
            ) | (
                NumericFactFamily::Modular { .. },
                NumericFactFamily::Modular { .. }
            ) | (
                NumericFactFamily::ModularSigned { .. },
                NumericFactFamily::ModularSigned { .. }
            ) | (
                NumericFactFamily::SaturatingSigned { .. },
                NumericFactFamily::SaturatingSigned { .. }
            ) | (
                NumericFactFamily::SaturatingUnsigned { .. },
                NumericFactFamily::SaturatingUnsigned { .. }
            ) | (
                NumericFactFamily::Float { .. },
                NumericFactFamily::Float { .. }
            ) | (NumericFactFamily::Decimal, NumericFactFamily::Decimal)
        )
    };
    for from in fact_family_table() {
        for into in fact_family_table() {
            let flows = from.integer_flows_into(into);
            let admits = from.admits(into);
            if !integer_like(&from) {
                // Float and decimal sources never flow into a trapping
                // integer family.
                assert!(!flows, "{} -> {}", family_label(&from), family_label(&into));
            }
            if into == NumericFactFamily::Unbounded {
                // Every integer family flows into `inf` exactly; only the
                // unbounded integer families admit into it.
                assert_eq!(flows, integer_like(&from), "{} -> inf", family_label(&from));
                assert_eq!(
                    admits,
                    matches!(
                        from,
                        NumericFactFamily::SignedInt { .. }
                            | NumericFactFamily::UnsignedInt { .. }
                            | NumericFactFamily::Unbounded
                    ),
                    "{} admits inf",
                    family_label(&from)
                );
                continue;
            }
            if !integer_like(&into) {
                assert!(!flows, "{} -> {}", family_label(&from), family_label(&into));
            }
            if !same_family(&from, &into) {
                // Cross-family pairings refuse admission; widening through
                // `integer_flows_into` is judged only inside the integer
                // families.
                assert!(
                    !admits,
                    "{} admits {}",
                    family_label(&from),
                    family_label(&into)
                );
                continue;
            }
            // Same family: the rank rules decide, with `inf` and decimal
            // handled above.
            let expected = match (&from, &into) {
                (
                    NumericFactFamily::SignedInt { rank: a }
                    | NumericFactFamily::UnsignedInt { rank: a },
                    NumericFactFamily::SignedInt { rank: b }
                    | NumericFactFamily::UnsignedInt { rank: b },
                ) => matches!((a, b), (Some(x), Some(y)) if x <= y),
                (NumericFactFamily::Float { rank: a }, NumericFactFamily::Float { rank: b }) => {
                    matches!((a, b), (Some(x), Some(y)) if x <= y)
                }
                (
                    NumericFactFamily::Modular { rank: a }
                    | NumericFactFamily::ModularSigned { rank: a }
                    | NumericFactFamily::SaturatingSigned { rank: a }
                    | NumericFactFamily::SaturatingUnsigned { rank: a },
                    NumericFactFamily::Modular { rank: b }
                    | NumericFactFamily::ModularSigned { rank: b }
                    | NumericFactFamily::SaturatingSigned { rank: b }
                    | NumericFactFamily::SaturatingUnsigned { rank: b },
                ) => a <= b,
                _ => true,
            };
            assert_eq!(
                admits,
                expected,
                "{} admits {}",
                family_label(&from),
                family_label(&into)
            );
            // Widening inside a trapping family flows by rank; narrowing
            // does not. Wrapping and saturating words and rank-less shapes
            // flow only into `inf`, never into a bounded family.
            let flow_expected = match (&from, &into) {
                (
                    NumericFactFamily::SignedInt { rank: Some(a) },
                    NumericFactFamily::SignedInt { rank: Some(b) },
                )
                | (
                    NumericFactFamily::UnsignedInt { rank: Some(a) },
                    NumericFactFamily::UnsignedInt { rank: Some(b) },
                ) => a <= b,
                _ => false,
            };
            assert_eq!(
                flows,
                flow_expected,
                "{} -> {}",
                family_label(&from),
                family_label(&into)
            );
        }
    }
}

/// Explicit integer-flow ordering across families: unsigned sources need a
/// strictly higher rank to flow into a signed target, signed sources never
/// flow into unsigned ones, no family flows into a wrapping or saturating
/// word, and rank-less or non-integer sources flow nowhere bounded.
#[test]
fn integer_flows_across_families_follow_rank_ordering() {
    let flows = |from: NumericFactFamily, into: NumericFactFamily| from.integer_flows_into(into);
    // Unsigned into signed: strictly higher rank only.
    assert!(flows(
        NumericFactFamily::UnsignedInt { rank: Some(8) },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::UnsignedInt { rank: Some(16) },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::UnsignedInt { rank: Some(8) },
        NumericFactFamily::SignedInt { rank: Some(8) }
    ));
    assert!(!flows(
        NumericFactFamily::UnsignedInt { rank: Some(16) },
        NumericFactFamily::SignedInt { rank: Some(8) }
    ));
    assert!(!flows(
        NumericFactFamily::UnsignedInt { rank: Some(8) },
        NumericFactFamily::SignedInt { rank: None }
    ));
    // Signed into signed: equal or wider rank.
    assert!(flows(
        NumericFactFamily::SignedInt { rank: Some(8) },
        NumericFactFamily::SignedInt { rank: Some(8) }
    ));
    assert!(flows(
        NumericFactFamily::SignedInt { rank: Some(8) },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::SignedInt { rank: Some(16) },
        NumericFactFamily::SignedInt { rank: Some(8) }
    ));
    // Signed never flows into an unsigned family.
    assert!(!flows(
        NumericFactFamily::SignedInt { rank: Some(8) },
        NumericFactFamily::UnsignedInt { rank: Some(16) }
    ));
    // Word families carry their rank into trapping targets: unsigned
    // families strictly, signed families equally or wider.
    assert!(flows(
        NumericFactFamily::Modular { rank: 8 },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::Modular { rank: 8 },
        NumericFactFamily::SignedInt { rank: Some(8) }
    ));
    assert!(flows(
        NumericFactFamily::Modular { rank: 16 },
        NumericFactFamily::UnsignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::Modular { rank: 16 },
        NumericFactFamily::UnsignedInt { rank: Some(8) }
    ));
    assert!(flows(
        NumericFactFamily::ModularSigned { rank: 16 },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::ModularSigned { rank: 16 },
        NumericFactFamily::SignedInt { rank: Some(8) }
    ));
    assert!(flows(
        NumericFactFamily::SaturatingSigned { rank: 8 },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(flows(
        NumericFactFamily::SaturatingUnsigned { rank: 8 },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::SaturatingUnsigned { rank: 16 },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    // No family flows into a wrapping or saturating word, not even the same
    // family at a wider rank.
    assert!(!flows(
        NumericFactFamily::SignedInt { rank: Some(8) },
        NumericFactFamily::Modular { rank: 16 }
    ));
    assert!(!flows(
        NumericFactFamily::UnsignedInt { rank: Some(8) },
        NumericFactFamily::ModularSigned { rank: 16 }
    ));
    assert!(!flows(
        NumericFactFamily::Modular { rank: 8 },
        NumericFactFamily::Modular { rank: 16 }
    ));
    assert!(!flows(
        NumericFactFamily::ModularSigned { rank: 8 },
        NumericFactFamily::ModularSigned { rank: 16 }
    ));
    assert!(!flows(
        NumericFactFamily::SaturatingSigned { rank: 8 },
        NumericFactFamily::SaturatingSigned { rank: 16 }
    ));
    assert!(!flows(
        NumericFactFamily::SaturatingUnsigned { rank: 8 },
        NumericFactFamily::SaturatingUnsigned { rank: 16 }
    ));
    // Rank-less and non-integer sources flow nowhere bounded.
    assert!(!flows(
        NumericFactFamily::SignedInt { rank: None },
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::UnsignedInt { rank: None },
        NumericFactFamily::UnsignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::Float { rank: Some(2) },
        NumericFactFamily::SignedInt { rank: Some(64) }
    ));
    assert!(!flows(
        NumericFactFamily::Float { rank: None },
        NumericFactFamily::UnsignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::Decimal,
        NumericFactFamily::SignedInt { rank: Some(64) }
    ));
    assert!(!flows(
        NumericFactFamily::Unbounded,
        NumericFactFamily::SignedInt { rank: Some(16) }
    ));
    assert!(!flows(
        NumericFactFamily::Unbounded,
        NumericFactFamily::UnsignedInt { rank: Some(16) }
    ));
}
