//! Range loops and the output kinds that share a statement position.

use crate::test_support::{emitted, run_c};

#[test]
fn an_inclusive_walk_to_the_cap_uses_the_checked_native_counter() {
    // The checked update holds at the endpoint instead of overflowing after it.
    let code = emitted("main {\n    for range 0…9223372036854775807 let i {\n    }\n}");
    assert!(code.contains("for (int64_t faber_r0"), "{code}");
    assert!(
        code.contains("faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 1, &faber_done0)"),
        "{code}"
    );
}

/// An implied zero start never descends: negative ends hold no members and a
/// zero inclusive end runs once, while an explicit two-bound walk keeps the
/// bounds' direction (`0 ‥ -3` still descends).
#[test]
fn implied_ranges_ascend_but_explicit_ranges_keep_their_direction() {
    let code = emitted(
        "fn walk(int n) {\n    for exclusive n let i { print i }\n    for inclusive n let j { print j }\n    for range 0 ‥ -3 let k { print k }\n}\nmain { walk(-3) }",
    );
    assert_eq!(code.matches(" = true;").count(), 2, "{code}");
    assert!(code.contains("!faber_done0 && (faber_u0 ? faber_r0 < (int64_t)faber_e0 : faber_r0 > (int64_t)faber_e0)"), "{code}");
    assert!(code.contains("!faber_done1 && (faber_u1 ? faber_r1 <= (int64_t)faber_e1 : faber_r1 >= (int64_t)faber_e1)"), "{code}");
    // The explicit two-bound walk folds to a descending native loop.
    assert!(
        code.contains("faber_r2 > (int64_t)faber_e2; faber_r2 -= 1"),
        "{code}"
    );
}

/// Even an implied range that can hold no member still validates its written
/// stride: the positivity abort precedes the (empty) walk.
#[test]
fn empty_implied_range_still_checks_its_runtime_step() {
    let code = emitted(
        "main {\n    let int n ← -1\n    let int stride ← -2\n    for exclusive n step stride let i { print i }\n}",
    );
    let check = code
        .find("range step must be positive")
        .expect("step check");
    let walk = code.find("faber_r0 =").expect("counted range loop");
    assert!(check < walk, "{code}");
    assert!(code.contains("const bool faber_u0 = true;"), "{code}");
}

/// Zero and negative implied bounds execute as their member sets: empty for
/// negative ends, once for an inclusive zero end, and the explicit two-bound
/// reduction still sums its descending member sequence.
#[test]
fn implied_zero_bounds_execute_as_ascending_member_sets() {
    let source = "main {\n    let int bound ← -3\n    let int zero ← 0\n    for exclusive bound let i { print i }\n    for inclusive bound let j { print j }\n    for exclusive zero let k { print k }\n    for inclusive zero let m { print m }\n    for range 0 ‥ -3 let p { print p }\n    print reduce via sum exclusive bound let q { return q * q }\n    print reduce via sum inclusive zero let r { return r + 1 }\n    print reduce via sum from 0 ‥ -3 let s { return s }\n}";
    assert_eq!(
        run_c(source),
        "0\n0\n-1\n-2\n0\n1\n-3\n",
        "negative implied bounds are empty, inclusive zero runs once, explicit walks descend"
    );
}

/// Bounds and strides are held once even when an implied range is empty.
#[test]
fn implied_empty_range_evaluates_bound_and_step_once() {
    let source = "fn bound() → int { print 11\n return -1 }\nfn stride() → int { print 22\n return 2 }\nmain {\n    for inclusive bound() step stride() let i { print i }\n    for range 3 … 0 step 2 let j { print j }\n}";
    assert_eq!(run_c(source), "11\n22\n3\n1\n");
}
