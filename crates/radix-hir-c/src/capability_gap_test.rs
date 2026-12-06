//! Guard: `corpus/reference` programs the C leaf cannot lower yet grade as gaps.
//!
//! WHY: the corpus summary grades a refusal by whether its issue ends in
//! `_not_yet` (`crates/faber/src/commands/corpus.rs`, `RefusalClass::from_issue`).
//! A valid source program that reaches a missing lowering path is a capability
//! gap, so it must report the gap identity rather than the permanent `never`
//! that `unsupported` alone reports. The cases below are the reference cases
//! that reached such a path; each is compiled through the real driver, so a
//! lowered path (which would emit a program) and a reverted classification both
//! change the result.

use crate::error::UNSUPPORTED_ISSUE;
use crate::test_support::{compile_c, inline};

/// Return the `E1765` refusals of one compilation, asserting their identity.
///
/// Panics when a refusal carries the permanent identity instead of its gap twin.
fn gaps(name: &str, source: &str) -> Vec<String> {
    let result = compile_c(name, source);
    let mut constructs = Vec::new();
    for diagnostic in &result.diagnostics {
        if diagnostic.code != Some("E1765") {
            continue;
        }
        let arg = |wanted: &str| {
            diagnostic
                .args
                .iter()
                .find(|arg| arg.name == wanted)
                .map_or_else(
                    || panic!("missing diagnostic arg {wanted} for {name}"),
                    |arg| arg.value.clone(),
                )
        };
        assert_eq!(
            arg("issue"),
            radix_codegen_shared::not_yet_issue(UNSUPPORTED_ISSUE),
            "{name} is a missing lowering path, not a permanent target limit"
        );
        assert_eq!(arg("target"), "c");
        constructs.push(arg("construct"));
    }
    constructs
}

/// Compile one reference-case body and return its single gap's construct.
fn gap_of_body(name: &str, body: &str) -> String {
    let constructs = gaps(name, &inline(body));
    assert_eq!(constructs.len(), 1, "{name}: {constructs:?}");
    constructs.into_iter().next().unwrap_or_default()
}

/// Compile one reference-case file and return its single gap's construct.
fn gap_of_case(name: &str, source: &str, expected: &str) {
    let constructs = gaps(name, source);
    assert_eq!(constructs, [expected.to_owned()], "{name}");
}

#[test]
fn a_reduction_expression_over_a_tensor_is_a_gap() {
    let construct = gap_of_body(
        "mean-sugar.fab",
        "main {\n    let list<f32> flat ← [3.0, 1.0]\n    let tf32[2] a ← flat ↦ tensor<f32, [2]>\n    let f32 viaSum ← reduce via sum from a / 2.0\n    print viaSum\n}",
    );
    assert_eq!(construct, "range loop over a value that is not a range");
}

#[test]
fn a_wide_integer_tensor_coordinate_is_a_gap() {
    let construct = gap_of_body(
        "index-width.fab",
        "main {\n    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]\n    let tf32[2, 2] grid ← flat ↦ tensor<f32, [2, 2]>\n    let list<u32> index ← [0, 0]\n    print grid[index] is none\n}",
    );
    assert_eq!(construct, "tensor coordinate that is not an integer tuple");
}

#[test]
fn a_modular_word_method_is_a_gap() {
    gap_of_case(
        "modular-word-u8.fab",
        include_str!("../../../corpus/reference/operator-group/modulus-u8/modular-word-u8.fab"),
        "method call on a value that is not a list",
    );
}

#[test]
fn a_tensor_to_list_conversion_of_another_element_class_is_a_gap() {
    gap_of_case(
        "bits-tensor-bytes.fab",
        include_str!("../../../corpus/reference/conversio/bits/bits-tensor-bytes.fab"),
        "tensor-to-list element class mismatch",
    );
}

#[test]
fn a_field_of_a_caught_error_is_a_gap() {
    gap_of_case(
        "fac-cape.fab",
        include_str!("../../../corpus/reference/keyword/fac/fac-cape.fab"),
        "field access on a value that is not a genus or record",
    );
}

#[test]
fn a_size_argument_generic_call_is_a_gap() {
    gap_of_case(
        "call-size-args.fab",
        include_str!(
            "../../../corpus/reference/concept/generic-call-size-arguments/call-size-args.fab"
        ),
        "call to a function outside the program",
    );
}

#[test]
fn a_bounded_list_conversion_of_another_element_class_is_a_gap() {
    gap_of_case(
        "conversio-lista-signed-bits-bounded.fab",
        include_str!(
            "../../../corpus/reference/operator-group/conversion/conversio-lista-signed-bits-bounded.fab"
        ),
        "conversion to a bounded list of another element class",
    );
}

#[test]
fn a_gate_law_approximate_equality_across_classes_is_a_gap() {
    gap_of_case(
        "gate-law-totality.fab",
        include_str!(
            "../../../corpus/reference/operator-group/gate-law-totality/gate-law-totality.fab"
        ),
        "approximate equality between different classes",
    );
}

#[test]
fn a_closure_field_call_is_a_gap() {
    gap_of_case(
        "field-closure.fab",
        include_str!("../../../corpus/reference/operator-group/therefore/field-closure.fab"),
        "method the genus does not declare",
    );
}

/// Every cited reference case refuses only as a gap, or now emits a program.
///
/// This is the corpus-level finish line: a permanent `c_target_unsupported`
/// refusal on any of these cases fails the test, and a lowered case simply has
/// no refusal left to check.
#[test]
fn every_cited_reference_case_grades_as_a_gap_not_a_permanent_limit() {
    let cases: [(&str, &str); 23] = [
        (
            "mean-sugar.fab",
            include_str!("../../../corpus/reference/concept/mean-sugar/mean-sugar.fab"),
        ),
        (
            "reducta-ops.fab",
            include_str!("../../../corpus/reference/concept/reducta-ops/reducta-ops.fab"),
        ),
        (
            "reducta-ops-en.fab",
            include_str!("../../../corpus/reference/concept/reducta-ops-en/reducta-ops-en.fab"),
        ),
        (
            "no-apud.fab",
            include_str!("../../../corpus/reference/concept/summa/no-apud.fab"),
        ),
        (
            "store-exact-intermediate.fab",
            include_str!("../../../corpus/reference/method/tensor/store-exact-intermediate.fab"),
        ),
        (
            "optional-converted-compare.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-converted-compare.fab"
            ),
        ),
        (
            "optional-nested-record.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-nested-record.fab"
            ),
        ),
        (
            "optional-nested-shared-record.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-nested-shared-record.fab"
            ),
        ),
        (
            "optional-record-compare.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-record-compare.fab"
            ),
        ),
        (
            "modular-word-u8.fab",
            include_str!("../../../corpus/reference/operator-group/modulus-u8/modular-word-u8.fab"),
        ),
        (
            "modular-word-u16.fab",
            include_str!(
                "../../../corpus/reference/operator-group/modulus-u16/modular-word-u16.fab"
            ),
        ),
        (
            "modular-word.fab",
            include_str!("../../../corpus/reference/operator-group/modulus-u32/modular-word.fab"),
        ),
        (
            "modular-word-u64.fab",
            include_str!(
                "../../../corpus/reference/operator-group/modulus-u64/modular-word-u64.fab"
            ),
        ),
        (
            "computed-source.fab",
            include_str!("../../../corpus/reference/concept/host-lane-launch/computed-source.fab"),
        ),
        (
            "index-width.fab",
            include_str!("../../../corpus/reference/type/tensor/index-width.fab"),
        ),
        (
            "optional-body-locals.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-body-locals.fab"
            ),
        ),
        (
            "optional-f32-payload.fab",
            include_str!(
                "../../../corpus/reference/concept/range-head-sugar-en/optional-f32-payload.fab"
            ),
        ),
        (
            "call-size-args.fab",
            include_str!(
                "../../../corpus/reference/concept/generic-call-size-arguments/call-size-args.fab"
            ),
        ),
        (
            "bits-tensor-bytes.fab",
            include_str!("../../../corpus/reference/conversio/bits/bits-tensor-bytes.fab"),
        ),
        (
            "fac-cape.fab",
            include_str!("../../../corpus/reference/keyword/fac/fac-cape.fab"),
        ),
        (
            "conversio-lista-signed-bits-bounded.fab",
            include_str!(
                "../../../corpus/reference/operator-group/conversion/conversio-lista-signed-bits-bounded.fab"
            ),
        ),
        (
            "gate-law-totality.fab",
            include_str!(
                "../../../corpus/reference/operator-group/gate-law-totality/gate-law-totality.fab"
            ),
        ),
        (
            "field-closure.fab",
            include_str!("../../../corpus/reference/operator-group/therefore/field-closure.fab"),
        ),
    ];
    for (name, source) in cases {
        let result = compile_c(name, source);
        let refusals = gaps(name, source);
        assert!(
            result.output.is_some() || !refusals.is_empty(),
            "{name} neither emits a program nor states its gap"
        );
    }
}

/// These source cases still reach missing C lowering, not permanent language exclusions.
#[test]
fn reference_generic_size_and_ranged_policy_gaps() {
    gap_of_case(
        "signed-param.fab",
        include_str!("../../../corpus/reference/concept/signed-param/signed-param.fab"),
        "generic function",
    );
    gap_of_case(
        "size-law.fab",
        include_str!("../../../corpus/reference/concept/size-law/size-law.fab"),
        "tensor shape generic parameter without a C value",
    );
    for (name, source, policy) in [
        (
            "generic-bound-store.fab",
            include_str!("../../../corpus/reference/concept/store-policy/generic-bound-store.fab"),
            "trapping<u16, lo ‥ hi>",
        ),
        (
            "store-policy.fab",
            include_str!("../../../corpus/reference/concept/store-policy/store-policy.fab"),
            "saturating<u8, lo ‥ hi>",
        ),
    ] {
        let result = compile_c(name, source);
        assert!(result.output.is_none(), "{name}");
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.code == Some("E1765"))
            .expect(name);
        for (key, value) in [
            ("issue", "ranged_policy_target_unsupported_not_yet"),
            ("target", "HirC"),
            ("type", policy),
        ] {
            assert!(
                diagnostic
                    .args
                    .iter()
                    .any(|a| a.name == key && a.value == value),
                "{name}: {:?}",
                diagnostic.args
            );
        }
    }
}
