//! d11-6 U5: exact integers, floor division, shifts, `¬`, store policies and
//! exact cross-family comparison, end to end through the MIR runner. Each test
//! names the ruling it pins; the values are the delivery spec's §4.4 probes.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn run(body: &str) -> (Vec<String>, Vec<(String, String)>) {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = format!("incipit {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    let errors = match run_source(&session, "exact.fab", &source, &mut host) {
        Ok(()) => Vec::new(),
        Err(RunSourceError::Stepper(errors)) => errors.into_iter().map(|e| (e.issue, e.message)).collect(),
        Err(other) => panic!("{body}: {other:?}"),
    };
    (host.stdout_lines, errors)
}

fn ok(body: &str) -> Vec<String> {
    let (out, errors) = run(body);
    assert!(errors.is_empty(), "{body}: {errors:?}");
    out
}

fn trap(body: &str) -> (Vec<String>, String, String) {
    let (out, errors) = run(body);
    let (issue, message) = errors
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no trap: {body}"));
    (out, issue, message)
}

#[test]
fn inferred_slot_trap_names_the_source_expression() {
    // ruling 19(i): the message points at the inferring expression.
    let (_, _, message) = trap("varia u8 a ← 200\nvaria _ total ← a + 1\ntotal ← total + 100000");
    assert!(message.contains("inferred"), "{message}");
    assert!(message.contains("from `a + 1`"), "{message}");
    assert!(!message.contains("bytes"), "{message}");
}

#[test]
fn negated_i64_min_constant_fits_every_64_bit_slot() {
    // lw2 (rulings 12, 21): `-2^63` is an exact constant that fits `i64`; only
    // the magnitude is out of range. One below it is a compile error in a
    // trapping slot and follows the slot's policy in a saturating one.
    assert_eq!(
        ok(
            "sit saturatus<i64> x ← -9223372036854775808\nvaria saturatus<i64> y ← -9223372036854775808\nsit i64 z ← -9223372036854775808\nsit numerus w ← -9223372036854775808\nnota x\nnota y\nnota z\nnota w"
        ),
        ["-9223372036854775808"; 4]
    );
    assert_eq!(
        ok("sit saturatus<i64> x ← -9223372036854775809\nnota x"),
        ["-9223372036854775808"]
    );
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = "incipit {\nsit numerus z ← -9223372036854775809\nnota z\n}\n";
    let mut host = BufferHost::default();
    assert!(run_source(&session, "exact.fab", source, &mut host).is_err());
}

#[test]
fn sum_at_the_cap_is_a_checked_store() {
    // f1s (ruling 21): a `summa` sits at the 64-bit cap, so returning it as
    // `int` checks the store; a small sum returns fine.
    let functions =
        "functio total(tensor<i64, [3]> a) → numerus {\n  redde reducta via summa ex a sit s {\n    redde s\n  }\n}\n";
    let run_total = |values: &str| {
        let session = Session::new(
            Config::default()
                .with_target(Target::HirTypeScript)
                .with_latin_locale(),
        );
        let source = format!(
            "{functions}incipit {{\nsit lista<i64> v ← [{values}]\nnota \"a\"\nnota total(v ↦ tensor<i64, [3]>)\n}}\n"
        );
        let mut host = BufferHost::default();
        let result = run_source(&session, "reducta.fab", &source, &mut host);
        (host.stdout_lines, result)
    };
    let (out, result) = run_total("1, 2, 0");
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(out, ["a", "3"]);
    let (out, result) = run_total("9223372036854775807, 9223372036854775807, 0");
    let Err(RunSourceError::Stepper(errors)) = result else {
        panic!("no trap: {result:?}");
    };
    assert_eq!(out, ["a"]);
    assert_eq!(errors[0].issue, "implicit_store_out_of_range");
}

#[test]
fn sum_accumulates_exactly_and_checks_at_the_store() {
    // sm1: the running total is exact (2^64 - 2 is inside the exact range);
    // only the store of the result into its slot applies the slot policy.
    let functions =
        "functio total(tensor<i64, [3]> a) → numerus {\n  redde reducta via summa ex a sit s {\n    redde s\n  }\n}\n";
    let run_total = |values: &str| {
        let session = Session::new(
            Config::default()
                .with_target(Target::HirTypeScript)
                .with_latin_locale(),
        );
        let source =
            format!("{functions}incipit {{\nsit lista<i64> v ← [{values}]\nnota total(v ↦ tensor<i64, [3]>)\n}}\n");
        let mut host = BufferHost::default();
        let result = run_source(&session, "reducta.fab", &source, &mut host);
        (host.stdout_lines, result)
    };
    let max = "9223372036854775807";
    let (out, result) = run_total(&format!("{max}, {max}, -{max}"));
    assert!(result.is_ok(), "{result:?}");
    assert_eq!(out, [max]);
    let (out, result) = run_total(&format!("{max}, {max}, {max}"));
    let Err(RunSourceError::Stepper(errors)) = result else {
        panic!("no trap: {out:?} {result:?}");
    };
    assert_eq!(errors[0].issue, "runner_numerus_overflow");
}

#[test]
fn in_place_twin_yields_no_value() {
    // ss1a: the imperative form mutates and returns nothing, so it is not an
    // initializer.
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = "incipit {\nvaria numerus x ← 1\nsit numerus y ← x.adde(1)\nnota y\n}\n";
    let mut host = BufferHost::default();
    let Err(RunSourceError::Frontend(diagnostics)) = run_source(&session, "value.fab", source, &mut host) else {
        panic!("using an in-place twin as a value must not analyze");
    };
    let text = format!("{diagnostics:?}");
    assert!(text.contains("expression_type_mismatch"), "{text}");
    assert!(text.contains("initializer_annotation_mismatch"), "{text}");
}
