//! Ranged integer stores on the C leaf (`policy<W, lo ‥ hi>`): the range
//! applies at the store, before the width policy, on every store site that
//! names a slot (declaration, assignment, argument, return).

use crate::test_support::{inline, program, rejected_construct, run_c_output_with};

const FLAGS: &[&str] = &[
    "-pedantic",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wno-unused-variable",
];

fn run(name: &str, source: &str) -> std::process::Output {
    run_c_output_with(&program(name, &inline(source)), FLAGS)
}

#[test]
fn a_ranged_clamp_reaches_both_ends_of_the_range() {
    let output = run(
        "ranged-clamp.fab",
        "main {\n    let saturating<u8, 0 ‥ 100> above ← 300\n    let saturating<u8, 0 ‥ 100> below ← -5\n    let saturating<u8, 0 ‥ 100> inside ← 99\n    let saturating<i16, -3 ‥ 4> signed_low ← -9\n    let saturating<i16, -3 ‥ 4> signed_high ← 40\n    print above\n    print below\n    print inside\n    print signed_low\n    print signed_high\n}",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "99\n0\n99\n-3\n3\n"
    );
}

#[test]
fn a_ranged_wrap_reduces_by_the_span_after_exact_arithmetic() {
    // `300 + 300` is exact until the store: the span reduces 600 to 0, where a
    // width-first reduction would have produced 88. A negative value folds in.
    let output = run(
        "ranged-wrap.fab",
        "main {\n    mut wrapping<u8, 0 ‥ 100> cell ← 250\n    print cell\n    cell ← 300 + 300\n    print cell\n    cell ← -7\n    print cell\n    cell ← 7\n    print cell\n}",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "50\n0\n93\n7\n");
}

#[test]
fn an_extreme_constant_folds_into_a_wrapping_cell() {
    // The checker folds each literal product under `int` constant arithmetic
    // and applies the cell's policy to the result through the shared
    // `IntPolicy::wrap_range`; a constant near `i128::MAX` with a negative `lo`
    // used to overflow `value - lo` and panic the checker. The folded stores
    // emit no run-time helper and print the folded constants.
    let code = program(
        "ranged-wrap-fold.fab",
        &inline(
            "main {\n    let wrapping<i8, 5 ‥ 100> low ← -4611686018427387904 * 4611686018427387904 * 8\n    let wrapping<i8, -5 ‥ 90> high ← 4611686018427387903 * 4611686018427387905 * 8 + 7\n    print low\n    print high\n}",
        ),
    );
    assert!(
        !code.contains("faber_ranged_wrapping("),
        "the stores fold:\n{code}"
    );
    let output = run_c_output_with(&code, FLAGS);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "17\n77\n");
}

#[test]
fn a_large_inf_source_traps_into_a_ranged_cell_by_name() {
    // `2^127` is past the exact conversion carrier: the trapping cell reports
    // the value, the cell and the store, not the carrier.
    let output = run(
        "ranged-inf-large.fab",
        "fn take(inf value) → inf {\n    return value\n}\nmain {\n    print 1\n    let trapping<u8, 0 ‥ 5> narrow ← take(170141183460469231731687303715884105728)\n    print narrow\n}",
    );
    assert!(!output.status.success(), "a trapping range must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            "170141183460469231731687303715884105728 does not fit in `trapping<u8, 0‥5>` (declaration of `narrow`)"
        ),
        "{stderr}"
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "1\n");
}

#[test]
fn a_ranged_trap_names_the_cell_and_the_store() {
    let output = run(
        "ranged-trap.fab",
        "fn runtime_extent(int value) → int {\n    return value\n}\nmain {\n    let trapping<u16, 1 ‥ 10> narrow ← 9\n    print narrow\n    let trapping<u16, 1 ‥ 10> wide ← runtime_extent(11)\n    print wide\n}",
    );
    assert!(!output.status.success(), "a trapping range must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("11 does not fit in `trapping<u16, 1‥10>` (declaration of `wide`)"),
        "{stderr}"
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "9\n");
}

#[test]
fn argument_and_return_stores_apply_the_range() {
    // The argument store clamps `70 + 70` at the return and traps the
    // out-of-range run-time argument before the callee runs.
    let output = run(
        "ranged-sites.fab",
        "fn runtime_extent(int value) → int {\n    return value\n}\nfn twice(saturating<u8, 0 ‥ 100> v) → saturating<u8, 0 ‥ 100> {\n    return v + v\n}\nfn narrow(trapping<u8, 0 ‥ 5> v) → u8 {\n    return v\n}\nmain {\n    print twice(70)\n    print narrow(4)\n    print narrow(runtime_extent(7))\n}",
    );
    assert!(
        !output.status.success(),
        "an out-of-range argument must fail"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("7 does not fit in `trapping<u8, 0‥5>` (argument"),
        "{stderr}"
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "99\n4\n");
}

#[test]
fn a_class_field_store_applies_the_range() {
    // A field literal must already be in range (the checker rejects a known
    // out-of-range constant there); a run-time field assignment clamps.
    let output = run(
        "ranged-field.fab",
        "fn runtime(int value) → int {\n    return value\n}\nclass Cell {\n    mut saturating<u8, 0 ‥ 100> v\n}\nmain {\n    mut Cell c ← Cell { v = 40 }\n    print c.v\n    c.v ← runtime(500)\n    print c.v\n}",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "40\n99\n");
}

#[test]
fn an_unbounded_source_enters_a_ranged_cell() {
    // `inf` clamps into a saturating range exactly and traps a trapping one by
    // name; a ranged wrapping cell has no span reduction for a magnus yet.
    let output = run(
        "ranged-inf.fab",
        "fn runtime_exact(int value) → inf {\n    return value\n}\nmain {\n    let inf big ← 300\n    let saturating<u8, 0 ‥ 100> clamped ← big\n    print clamped\n    let trapping<u8, 0 ‥ 5> narrow ← runtime_exact(7)\n    print narrow\n}",
    );
    assert!(!output.status.success(), "a trapping range must fail");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("7 does not fit in `trapping<u8, 0‥5>` (declaration of `narrow`)"),
        "{stderr}"
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout), "99\n");
    assert_eq!(
        rejected_construct(
            "ranged-inf-wrap.fab",
            &inline(
                "main {\n    let inf big ← 300\n    let wrapping<u8, 0 ‥ 100> reduced ← big\n    print reduced\n}"
            )
        ),
        "unbounded integer into a ranged wrapping cell"
    );
}

#[test]
fn a_witness_ended_range_still_refuses_by_name() {
    let source = inline(
        "fn runtime_extent(int value) → int {\n    return value\n}\nmain {\n    let size N ← runtime_extent(3)\n    let trapping<u8, 1 ‥ N> cell ← 2\n    print cell\n}",
    );
    let result = crate::test_support::compile_c("ranged-witness.fab", &source);
    assert!(result.output.is_none());
    let diagnostic = result
        .diagnostics
        .iter()
        .find(|d| d.code == Some("E1765"))
        .expect("the witness range refuses");
    assert!(
        diagnostic
            .args
            .iter()
            .any(|a| a.name == "issue" && a.value == "ranged_witness_store_not_built_not_yet"),
        "{:?}",
        diagnostic.args
    );
}

#[test]
fn ranged_cells_outside_scalar_slots_refuse_by_name() {
    for (name, body, construct) in [
        (
            "ranged-list.fab",
            "main {\n    let list<saturating<u8, 0 ‥ 100>> xs ← [1]\n    print xs\n}",
            "list of ranged integers",
        ),
        (
            "ranged-conversio.fab",
            "main {\n    let u8 plain ← 3\n    let saturating<u8, 0 ‥ 100> cell ← plain ↦ saturating<u8, 0 ‥ 100>\n    print cell\n}",
            "conversion into a ranged integer cell",
        ),
    ] {
        assert_eq!(rejected_construct(name, &inline(body)), construct, "{name}");
    }
}
