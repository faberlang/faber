//! Need: `x ↦ int via Floor|Ceil|HalfEven|Trunc` on the MIR runner.
//! The `via` hint rides in the conversion's `params`; the runner rounds with
//! it and then applies the range and NaN check, so a value outside the target
//! or a NaN fails on the error channel and `⊥` recovers it.

use super::{BufferHost, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};

fn run_lines(name: &str, body: &str) -> Vec<String> {
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}\n");
    let mut host = BufferHost::default();
    run_source(
        &Session::new(Config::default().with_target(Target::HirRust)),
        name,
        &source,
        &mut host,
    )
    .unwrap_or_else(|error| panic!("{name} must run: {error:?}"));
    host.stdout_lines
}

/// One function per source family that prints the four modes of one value
/// into `i32`, in the order Floor, Ceil, HalfEven, Trunc.
const MODES: &str = r#"
fn float_modes(f64 x) → string {
    let i32 fl ← x ↦ i32 via Floor ⊥ 99
    let i32 ce ← x ↦ i32 via Ceil ⊥ 99
    let i32 he ← x ↦ i32 via HalfEven ⊥ 99
    let i32 tr ← x ↦ i32 via Trunc ⊥ 99
    return "§ § § §"(fl, ce, he, tr)
}

fn decimal_modes(d64 x) → string {
    let i32 fl ← x ↦ i32 via Floor ⊥ 99
    let i32 ce ← x ↦ i32 via Ceil ⊥ 99
    let i32 he ← x ↦ i32 via HalfEven ⊥ 99
    let i32 tr ← x ↦ i32 via Trunc ⊥ 99
    return "§ § § §"(fl, ce, he, tr)
}
"#;

#[test]
fn float_modes_round_ties_negatives_and_fractions() {
    let body = format!(
        "{MODES}\nmain {{\n\
         print float_modes(2.5)\n\
         print float_modes(3.5)\n\
         print float_modes(-2.5)\n\
         print float_modes(-0.5)\n\
         print float_modes(0.5)\n\
         print float_modes(3.7)\n\
         print float_modes(-3.7)\n\
         print float_modes(4.0)\n}}"
    );
    assert_eq!(
        run_lines("rounding-float-modes.fab", &body),
        [
            "2 3 2 2",
            "3 4 4 3",
            "-3 -2 -2 -2",
            "-1 0 0 0",
            "0 1 0 0",
            "3 4 4 3",
            "-4 -3 -4 -3",
            "4 4 4 4",
        ]
    );
}

#[test]
fn decimal_modes_round_ties_negatives_and_fractions() {
    let body = format!(
        "{MODES}\nmain {{\n\
         print decimal_modes(2.5)\n\
         print decimal_modes(3.5)\n\
         print decimal_modes(-2.5)\n\
         print decimal_modes(-0.5)\n\
         print decimal_modes(0.5)\n\
         print decimal_modes(3.7)\n\
         print decimal_modes(-3.7)\n\
         print decimal_modes(4.0)\n}}"
    );
    assert_eq!(
        run_lines("rounding-decimal-modes.fab", &body),
        [
            "2 3 2 2",
            "3 4 4 3",
            "-3 -2 -2 -2",
            "-1 0 0 0",
            "0 1 0 0",
            "3 4 4 3",
            "-4 -3 -4 -3",
            "4 4 4 4",
        ]
    );
}

