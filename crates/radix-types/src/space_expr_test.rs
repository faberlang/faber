use std::cmp::Ordering;
use std::collections::HashMap;

use super::*;

#[test]
fn space_power_laws_and_unknown_exponent() -> Result<(), SpaceExprLimit> {
    let mut arena = SpaceExprArena::default();
    let zero = arena.constant(SpaceCount::ZERO)?;
    let one = arena.constant(SpaceCount::ONE)?;
    let two = arena.constant(SpaceCount::from(2))?;
    let n = arena.symbol("N")?;
    assert_eq!(arena.power(zero, zero)?, one);
    assert_eq!(arena.power(two, zero)?, one);
    assert_eq!(arena.power(zero, two)?, zero);
    assert_eq!(arena.power(one, n)?, one);
    let unresolved = arena.power(zero, n)?;
    assert_ne!(unresolved, zero);
    assert_ne!(unresolved, one);
    let substituted =
        arena.substitute(unresolved, &HashMap::from([("N".into(), SpaceCount::ZERO)]))?;
    assert_eq!(substituted, one);
    let substituted = arena.substitute(
        unresolved,
        &HashMap::from([("N".into(), SpaceCount::from(9))]),
    )?;
    assert_eq!(substituted, zero);
    Ok(())
}

#[test]
fn space_large_powers_remain_factored() -> Result<(), SpaceExprLimit> {
    let mut arena = SpaceExprArena::default();
    let two = arena.constant(SpaceCount::from(2))?;
    let exponent = arena.constant(
        "30000000000000000000000000000000000000000000000000000000000"
            .parse()
            .map_err(|_| SpaceExprLimit)?,
    )?;
    let big = arena.power(two, exponent)?;
    let rendered = arena.render(big, 256)?;
    assert!(rendered.starts_with("(2 ^ 300000"));
    assert_eq!(arena.materialize(big, 4096), None);
    let nested = arena.power(two, big)?;
    assert!(arena.render(nested, 512)?.starts_with("(2 ^ (2 ^ "));
    assert_eq!(arena.materialize(nested, 4096), None);
    Ok(())
}

#[test]
fn space_sharing_rendering_substitution_and_comparison() -> Result<(), SpaceExprLimit> {
    let mut arena = SpaceExprArena::default();
    let n = arena.symbol("N")?;
    assert_eq!(n, arena.symbol("N")?);
    let three = arena.constant(SpaceCount::from(3))?;
    let product = arena.product(n, three)?;
    assert_eq!(product, arena.product(n, three)?);
    assert_eq!(arena.render(product, 32)?, "(N × 3)");
    assert!(arena.render(product, 5).is_err());
    assert_eq!(arena.compare(product, product, 0), Some(Ordering::Equal));
    assert_eq!(arena.compare(product, three, 128), None);
    let resolved =
        arena.substitute(product, &HashMap::from([("N".into(), SpaceCount::from(4))]))?;
    assert_eq!(arena.materialize(resolved, 128), Some(SpaceCount::from(12)));
    assert_eq!(arena.compare(resolved, three, 128), Some(Ordering::Greater));
    assert_eq!(arena.compare(resolved, three, 2), None);
    assert_ne!(
        SpaceMemberCount::Exact(product),
        SpaceMemberCount::UnknownPredicate
    );
    Ok(())
}

#[test]
fn space_repeated_dag_work_is_bounded() -> Result<(), SpaceExprLimit> {
    let mut arena = SpaceExprArena::default();
    let mut expr = arena.symbol("N")?;
    for _ in 0..100 {
        expr = arena.product(expr, expr)?;
    }
    assert!(arena.render(expr, 1024).is_err());
    assert_eq!(arena.compare(expr, expr, 0), Some(Ordering::Equal));
    let replaced = arena.substitute(expr, &HashMap::from([("N".into(), SpaceCount::from(2))]))?;
    assert_eq!(arena.materialize(replaced, 4096), None);
    assert!(arena.render(replaced, 1024).is_err());
    Ok(())
}

#[test]
fn space_power_budget_boundaries_and_proven_positive_exponents() -> Result<(), SpaceExprLimit> {
    let mut arena = SpaceExprArena::default();
    let zero = arena.constant(SpaceCount::ZERO)?;
    let two = arena.constant(SpaceCount::from(2))?;
    let exponent = arena.constant(SpaceCount::from(4096))?;
    let power = arena.power(two, exponent)?;
    assert_eq!(arena.materialize(power, 4096), None);
    assert_eq!(
        arena.materialize(power, 4097).map(|n| n.bit_len()),
        Some(4097)
    );
    assert_eq!(arena.power(zero, power)?, zero);
    let n = arena.symbol("N")?;
    let unresolved = arena.power(zero, n)?;
    assert_ne!(unresolved, zero);
    Ok(())
}

#[test]
fn count_lower_bound_is_concrete_and_saturating() {
    let mut arena = SpaceExprArena::default();
    let zero = arena.constant(SpaceCount::ZERO).unwrap();
    let one = arena.constant(SpaceCount::ONE).unwrap();
    let two = arena.constant(SpaceCount::from(2)).unwrap();
    let exponent = arena.constant(SpaceCount::from(131_072)).unwrap();
    let huge = arena.power(two, exponent).unwrap();
    let cap = 1_u128 << 64;
    assert!(arena.proves_at_least(huge, cap));
    assert!(!arena.proves_at_least(one, cap));
    assert!(!arena.proves_at_least(zero, 1));
    assert!(arena.proves_at_least(one, 1));
    let product = arena.product(huge, zero).unwrap();
    assert!(!arena.proves_at_least(product, 1));
    let symbol = arena.symbol("n").unwrap();
    let unknown = arena.power(two, symbol).unwrap();
    assert!(!arena.proves_at_least(unknown, cap));
    let n64 = arena.constant(SpaceCount::from(64)).unwrap();
    let exact_bound = arena.power(two, n64).unwrap();
    assert!(arena.proves_at_least(exact_bound, cap));
    assert!(!arena.proves_at_least(exact_bound, cap + 1));
    assert!(arena.proves_at_least(huge, 0));
    assert!(!arena.proves_at_least(unknown, 0));
}

#[test]
fn relation_count_laws_and_factored_huge_counts() -> Result<(), SpaceExprLimit> {
    let mut arena = SpaceExprArena::default();
    let zero = arena.constant(SpaceCount::ZERO)?;
    let two = arena.constant(SpaceCount::from(2))?;
    let three = arena.constant(SpaceCount::from(3))?;
    let exact_3x2 =
        arena.relation_count(SpaceMemberCount::Exact(three), SpaceMemberCount::Exact(two))?;
    let SpaceMemberCount::Exact(id_3x2) = exact_3x2 else {
        panic!("expected exact 3×2 relation count");
    };
    assert_eq!(arena.materialize(id_3x2, 64), Some(SpaceCount::from(64)));

    // Either endpoint empty yields exactly one empty relation, even with unknown or huge peer.
    let exp = arena.constant(SpaceCount::from(5000))?;
    let huge = arena.power(two, exp)?;
    for (left, right) in [
        (
            SpaceMemberCount::Exact(zero),
            SpaceMemberCount::Exact(three),
        ),
        (
            SpaceMemberCount::Exact(three),
            SpaceMemberCount::Exact(zero),
        ),
        (SpaceMemberCount::Exact(zero), SpaceMemberCount::Exact(huge)),
        (SpaceMemberCount::Exact(huge), SpaceMemberCount::Exact(zero)),
        (
            SpaceMemberCount::Exact(zero),
            SpaceMemberCount::UnknownPredicate,
        ),
        (
            SpaceMemberCount::UnknownPredicate,
            SpaceMemberCount::Exact(zero),
        ),
    ] {
        let count = arena.relation_count(left, right)?;
        let SpaceMemberCount::Exact(id) = count else {
            panic!("expected exact empty relation count");
        };
        assert_eq!(arena.materialize(id, 64), Some(SpaceCount::ONE));
    }

    // Huge relation counts remain factored without allocating the expanded integer.
    let SpaceMemberCount::Exact(huge_rel) =
        arena.relation_count(SpaceMemberCount::Exact(huge), SpaceMemberCount::Exact(huge))?
    else {
        panic!("expected exact factored huge relation count");
    };
    assert_eq!(
        arena.render(huge_rel, 128)?,
        "(2 ^ ((2 ^ 5000) × (2 ^ 5000)))"
    );
    assert_eq!(arena.materialize(huge_rel, 4096), None);

    // Symbolic endpoints preserve ordered product inside the exponent.
    let n = arena.symbol("N")?;
    let m = arena.symbol("M")?;
    let SpaceMemberCount::Exact(sym_rel) =
        arena.relation_count(SpaceMemberCount::Exact(n), SpaceMemberCount::Exact(m))?
    else {
        panic!("expected symbolic relation count");
    };
    assert_eq!(arena.render(sym_rel, 64)?, "(2 ^ (N × M))");
    assert!(!arena.is_concrete(sym_rel));

    // Unknown nonempty endpoint stays unknown.
    assert_eq!(
        arena.relation_count(
            SpaceMemberCount::UnknownPredicate,
            SpaceMemberCount::Exact(three),
        )?,
        SpaceMemberCount::UnknownPredicate
    );
    Ok(())
}
