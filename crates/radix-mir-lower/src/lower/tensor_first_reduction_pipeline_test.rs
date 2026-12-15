#![cfg(feature = "private-tests")]
//! Pipeline coverage for tensor-first aligned reductions.

use super::{dump_program, range_lockstep_pipeline_test::with_lowered_case_mode_and_interner};

#[test]
fn tensor_first_joined_reduction_lowers_through_pipeline() {
    let source = r#"
fn values() → tensor<int, [3]> { return [10, 11, 12] ↦ tensor<int, [3]> }
fn first() → int { return reduce via sum from values() with 3 … 1 let x with i { return x + i } }
fn control() → int { return reduce via sum from 3 … 1 with values() let i with x { return x + i } }
fn third() → int { return reduce via sum from values() with exclusive 3 with 3 … 1 let x with i with j { return x + i + j } }
fn empty(tensor<int, [0]> a) → int { return reduce via sum from a with exclusive 0 let x with i { return x + i } }
fn selected(tensor<int, [3]> a) → int ∪ none { return reduce via first from a with exclusive 3 let x with i { return i ≡ 1 } }
fn converted(tensor<int, [3]> a) → f32 { return reduce via sum from a with exclusive 3 let x ↦ f32 with i { return x + (i ↦ f32) } }
fn converted_extra(tensor<int, [3]> a) → f32 { return reduce via sum from a with exclusive 3 let x with i ↦ f32 { return (x ↦ f32) + i } }
fn positional(tensor<int, [3]> a) → int { return reduce via argmax from a with exclusive 3 let x with i { return x + i } }
fn positional_empty(tensor<int, [0]> a) → int ∪ none { return reduce via argmin from a with exclusive 0 let x with i { return x + i } }
fn positional_identity(tensor<int, [0]> a) → int { return reduce via argmax from a with exclusive 0 let x with i { return x + i } coalesce 7 }
fn second(tensor<int, [3]> a, tensor<int, [3]> b) → int { return reduce via sum from a with b with exclusive 3 let x with y with i { return x + y + i } }
fn ordered(tensor<int, [1]> a) → int {
    return reduce via sum from a with exclusive ((9223372036854775807 + 1) - 9223372036854775807) let x with i { return x + i }
}
"#;
    with_lowered_case_mode_and_interner(source, "en", true, true, |validated, interner| {
        let _ = interner;
        let dump = dump_program(validated.program());
        let overflow = dump
            .find("const int 9223372036854775807 + const int 1")
            .expect(&dump);
        let capture = dump[..overflow].rfind("= _0:").expect(&dump);
        assert!(capture < overflow, "{dump}");
        assert!(dump.contains("tensor_get"), "{dump}");
    });
}
