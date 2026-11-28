//! Concrete size snapshots lower through the same range checks as literals.

use radix_lexer::{Interner, Span};
use radix_syntax::{GenericArgExpr, Ident, RangeArgExpr, RangeBoundExpr, RangeKind};
use radix_types::{
    IntPolicy, NumericWidth, Primitive, Type, TypeTable, WidthLowerIssue, lower_ranged_word,
    lower_ranged_word_with_sizes,
};

fn literal(value: i128) -> RangeBoundExpr {
    RangeBoundExpr::Literal {
        value,
        span: Span::default(),
    }
}

fn size(interner: &mut Interner, name: &str, offset: i128) -> RangeBoundExpr {
    RangeBoundExpr::Affine {
        name: Ident {
            name: interner.intern(name),
            span: Span::default(),
        },
        lifted: false,
        offset,
        span: Span::default(),
    }
}

fn args(
    interner: &mut Interner,
    width: &str,
    lo: RangeBoundExpr,
    hi: RangeBoundExpr,
    kind: RangeKind,
) -> Vec<GenericArgExpr> {
    vec![
        GenericArgExpr::Name(Ident {
            name: interner.intern(width),
            span: Span::default(),
        }),
        GenericArgExpr::Range(RangeArgExpr {
            lo,
            hi,
            kind,
            sized: false,
            span: Span::default(),
        }),
    ]
}

#[test]
fn size_witness_range_resolves_both_affine_ends_for_every_policy() {
    let mut interner = Interner::new();
    let lo = size(&mut interner, "A", -2);
    let hi = size(&mut interner, "B", -1);
    let params = args(&mut interner, "i32", lo, hi, RangeKind::Exclusive);
    let mut types = TypeTable::new();
    for policy in [
        IntPolicy::Trapping,
        IntPolicy::Wrapping,
        IntPolicy::Saturating,
    ] {
        let ty = lower_ranged_word_with_sizes(
            policy,
            &params,
            &interner,
            &mut types,
            &mut |ident| match interner.resolve(ident.name) {
                "A" => Some(1),
                "B" => Some(8),
                _ => None,
            },
            &mut |_| None,
            &mut |issue| panic!("unexpected issue: {issue:?}"),
        )
        .expect("ranged syntax");
        assert_eq!(
            types.ranged_int_parts(ty),
            Some((policy, NumericWidth::I32, -1, 6))
        );
        assert_eq!(ty, types.ranged_int(policy, NumericWidth::I32, -1, 6));
    }
}

#[test]
fn size_witness_range_named_inclusive_end_keeps_the_snapshot() {
    let mut interner = Interner::new();
    let hi = RangeBoundExpr::Name {
        name: Ident {
            name: interner.intern("A"),
            span: Span::default(),
        },
        lifted: true,
        span: Span::default(),
    };
    let params = args(&mut interner, "u64", literal(0), hi, RangeKind::Inclusive);
    let mut types = TypeTable::new();
    let ty = lower_ranged_word_with_sizes(
        IntPolicy::Trapping,
        &params,
        &interner,
        &mut types,
        &mut |_| Some(u64::MAX - 1),
        &mut |_| None,
        &mut |issue| panic!("{issue:?}"),
    )
    .expect("ranged syntax");
    assert_eq!(
        types.ranged_int_parts(ty),
        Some((
            IntPolicy::Trapping,
            NumericWidth::U64,
            0,
            i128::from(u64::MAX - 1)
        ))
    );
}

#[test]
fn size_witness_range_full_width_canonicalizes_after_affine_resolution() {
    let mut interner = Interner::new();
    let hi = size(&mut interner, "A", 1);
    let params = args(&mut interner, "u8", literal(0), hi, RangeKind::Exclusive);
    let mut types = TypeTable::new();
    let ty = lower_ranged_word_with_sizes(
        IntPolicy::Trapping,
        &params,
        &interner,
        &mut types,
        &mut |_| Some(255),
        &mut |_| None,
        &mut |issue| panic!("{issue:?}"),
    )
    .expect("ranged syntax");
    assert_eq!(
        ty,
        types.sized_numeric(Primitive::Numerus, NumericWidth::U8)
    );
}

#[test]
fn size_witness_range_unresolved_names_stay_refused() {
    let mut interner = Interner::new();
    let hi = size(&mut interner, "n", -1);
    let params = args(&mut interner, "u8", literal(0), hi, RangeKind::Exclusive);
    let mut types = TypeTable::new();
    let mut issues = Vec::new();
    let ty = lower_ranged_word_with_sizes(
        IntPolicy::Trapping,
        &params,
        &interner,
        &mut types,
        &mut |_| None,
        &mut |_| None,
        &mut |issue| issues.push(issue),
    )
    .expect("ranged syntax");
    assert!(matches!(types.get(ty), Type::Error));
    assert_eq!(issues, [WidthLowerIssue::RangedBoundNotConstant]);
    issues.clear();
    let ty = lower_ranged_word(
        IntPolicy::Trapping,
        &params,
        &interner,
        &mut types,
        &mut |issue| issues.push(issue),
    )
    .expect("ranged syntax");
    assert!(matches!(types.get(ty), Type::Error));
    assert_eq!(issues, [WidthLowerIssue::RangedBoundNotConstant]);
}

#[test]
fn size_witness_range_keeps_const_snapshot_behavior_unruled() {
    for (snapshot, offset, expected) in [
        (256, 1, WidthLowerIssue::RangedOutsideWidth),
        (1, i128::MAX, WidthLowerIssue::RangedOutsideWidth),
        (0, i128::MIN, WidthLowerIssue::RangedEmpty),
    ] {
        let mut interner = Interner::new();
        let hi = size(&mut interner, "A", offset);
        let params = args(&mut interner, "u8", literal(0), hi, RangeKind::Exclusive);
        let mut types = TypeTable::new();
        let mut issues = Vec::new();
        let ty = lower_ranged_word_with_sizes(
            IntPolicy::Trapping,
            &params,
            &interner,
            &mut types,
            &mut |_| Some(snapshot),
            &mut |_| None,
            &mut |issue| issues.push(issue),
        )
        .expect("ranged syntax");
        assert!(matches!(types.get(ty), Type::Error));
        assert_eq!(issues, [expected]);
    }
}

#[test]
fn size_witness_range_non_ranged_path_has_no_effects() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    assert_eq!(
        lower_ranged_word_with_sizes(
            IntPolicy::Trapping,
            &[],
            &interner,
            &mut types,
            &mut |_| panic!("must not resolve a name"),
            &mut |_| panic!("must not resolve a size index"),
            &mut |_| panic!("must not report")
        ),
        None
    );
}

fn name(interner: &mut Interner, text: &str) -> RangeBoundExpr {
    RangeBoundExpr::Name {
        name: Ident {
            name: interner.intern(text),
            span: Span::default(),
        },
        lifted: true,
        span: Span::default(),
    }
}

#[test]
fn size_index_ends_intern_a_witness_range_with_inclusive_terms() {
    for policy in [
        IntPolicy::Trapping,
        IntPolicy::Wrapping,
        IntPolicy::Saturating,
    ] {
        let mut interner = Interner::new();
        let symbol = interner.intern("A");
        let hi = name(&mut interner, "A");
        let params = args(&mut interner, "u8", literal(0), hi, RangeKind::Exclusive);
        let mut types = TypeTable::new();
        let hi_index = types.intern_index(radix_types::IndexExpr::Param(symbol));
        let ty = lower_ranged_word_with_sizes(
            policy,
            &params,
            &interner,
            &mut types,
            &mut |_| None,
            &mut |_| Some(hi_index),
            &mut |issue| panic!("unexpected issue: {issue:?}"),
        )
        .expect("ranged syntax");
        let (got_policy, width, got_lo, got_hi) =
            types.witness_ranged_parts(ty).expect("witness range");
        assert_eq!(got_policy, policy);
        assert_eq!(width, NumericWidth::U8);
        assert_eq!(types.get_index(got_lo), &radix_types::IndexExpr::Literal(0));
        let radix_types::IndexExpr::Affine { base, offset } = types.get_index(got_hi) else {
            panic!("exclusive high end should be an affine inclusive term");
        };
        assert_eq!(*offset, -1);
        assert_eq!(
            types.get_index(*base),
            &radix_types::IndexExpr::Param(symbol)
        );
    }
}

#[test]
fn size_index_interns_inverted_affine_witness_for_every_policy() {
    for policy in [
        IntPolicy::Trapping,
        IntPolicy::Wrapping,
        IntPolicy::Saturating,
    ] {
        let mut interner = Interner::new();
        let symbol = interner.intern("A");
        let hi = size(&mut interner, "A", -1);
        let params = args(&mut interner, "u8", literal(1), hi, RangeKind::Exclusive);
        let mut types = TypeTable::new();
        let hi_index = types.intern_index(radix_types::IndexExpr::Param(symbol));
        let ty = lower_ranged_word_with_sizes(
            policy,
            &params,
            &interner,
            &mut types,
            &mut |_| None,
            &mut |_| Some(hi_index),
            &mut |issue| panic!("unexpected issue: {issue:?}"),
        )
        .expect("ranged syntax");
        let (got_policy, width, got_lo, got_hi) =
            types.witness_ranged_parts(ty).expect("witness range");
        assert_eq!(got_policy, policy);
        assert_eq!(width, NumericWidth::U8);
        assert_eq!(types.get_index(got_lo), &radix_types::IndexExpr::Literal(1));
        assert_eq!(
            types.get_index(got_hi),
            &radix_types::IndexExpr::Affine {
                base: hi_index,
                offset: -2
            }
        );
    }
}

#[test]
fn size_value_snapshot_wins_over_a_size_index() {
    let mut interner = Interner::new();
    let hi = name(&mut interner, "A");
    let params = args(&mut interner, "u8", literal(0), hi, RangeKind::Exclusive);
    let mut types = TypeTable::new();
    let ty = lower_ranged_word_with_sizes(
        IntPolicy::Trapping,
        &params,
        &interner,
        &mut types,
        &mut |_| Some(8),
        &mut |_| panic!("the static snapshot must win"),
        &mut |issue| panic!("unexpected issue: {issue:?}"),
    )
    .expect("ranged syntax");
    assert_eq!(
        types.ranged_int_parts(ty),
        Some((IntPolicy::Trapping, NumericWidth::U8, 0, 7))
    );
}

#[test]
fn witness_range_checks_its_literal_part_against_the_width() {
    for (lo, expected) in [
        (literal(300), WidthLowerIssue::RangedOutsideWidth),
        (literal(-1), WidthLowerIssue::RangedUnsignedNegative),
    ] {
        let mut interner = Interner::new();
        let hi = name(&mut interner, "A");
        let params = args(&mut interner, "u8", lo, hi, RangeKind::Inclusive);
        let mut types = TypeTable::new();
        let hi_index = types.intern_index(radix_types::IndexExpr::Literal(8));
        let mut issues = Vec::new();
        let ty = lower_ranged_word_with_sizes(
            IntPolicy::Trapping,
            &params,
            &interner,
            &mut types,
            &mut |_| None,
            &mut |_| Some(hi_index),
            &mut |issue| issues.push(issue),
        )
        .expect("ranged syntax");
        assert!(matches!(types.get(ty), Type::Error));
        assert_eq!(issues, [expected]);
    }
}

#[test]
fn witness_range_structural_equality_uses_index_terms() {
    let mut interner = Interner::new();
    let symbol = interner.intern("A");
    let mut types = TypeTable::new();
    let zero = types.intern_index(radix_types::IndexExpr::Literal(0));
    let a1 = types.intern_index(radix_types::IndexExpr::Param(symbol));
    let a2 = types.intern_index(radix_types::IndexExpr::Param(symbol));
    let a3 = types.intern_index(radix_types::IndexExpr::Affine {
        base: zero,
        offset: 8,
    });
    let a = types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, a1);
    let b = types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, a2);
    assert!(types.equals(a, b));
    let c = types.witness_ranged_int(IntPolicy::Trapping, NumericWidth::I32, zero, a3);
    assert_ne!(types.witness_ranged_parts(a), types.witness_ranged_parts(c));
    assert!(types.witness_ranged_parts(c).is_some());
    assert_eq!(types.ranged_int_parts(a), None);
}
