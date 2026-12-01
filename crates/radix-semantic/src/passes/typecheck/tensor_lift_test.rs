//! Tensor elementwise lifting (gpu-reset rule 15, faber-language-decisions K4):
//! `+ - * / % ÷ ⊔ ⊓`, comparisons, `et`/`aut`/`non`, the `✓ ✗` select and `vel`
//! lift over tensors against a scalar or a same-shape tensor. Element widths
//! follow F9: the scalar rule per element, never a second tensor model.
//!
//! Every rejection is pinned by kind (SEM code), `issue` and args.

use crate::test_support::analyze_source_la;

use crate::{SemanticError, SemanticErrorKind};

const FAMILY_CROSSING: &str = "numeric_family_crossing_requires_conversio";

const NUMERIC_ELEMENT_REQUIRED: &str = "tensor_arithmetic_numeric_element_required";

const EXACT_EQUALITY: &str = "equality_exact_types_required";

const BOOLEAN_OPERANDS_REQUIRED: &str = "boolean_operands_required";

fn accepts(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}\n{source}",
        result.diagnostics
    );
}

fn issue_of(err: &SemanticError) -> Option<&str> {
    err.args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

/// Reject with an error of `kind` carrying `issue` and every `(name, value)` in `args`.
fn rejects(source: &str, kind: SemanticErrorKind, issue: &str, args: &[(&str, &str)]) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted:\n{source}"
    );
    let found = result.diagnostics.iter().any(|err| {
        err.is_error()
            && err.kind == kind
            && issue_of(err) == Some(issue)
            && args.iter().all(|(name, value)| {
                err.args
                    .iter()
                    .any(|arg| arg.name == *name && arg.value == *value)
            })
    });
    assert!(
        found,
        "expected {kind:?} issue `{issue}` args {args:?}, got: {:?}\n{source}",
        result.diagnostics
    );
}

fn operands_invalid(source: &str, issue: &str) {
    rejects(source, SemanticErrorKind::OperandTypesInvalid, issue, &[]);
}

// --- arithmetic against a scalar -------------------------------------------

/// Tensor multiplication and division point to the rule's alternatives;
/// remainder says it lifts only against a scalar.
#[test]
fn tensor_times_tensor_rejects_with_the_rule_alternatives() {
    operands_invalid(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> { redde a * b }",
        "tensor_multiply_requires_glyph",
    );
    for (op, issue) in [
        ("/", "elementwise_division_requires_glyph"),
        ("%", "elementwise_remainder_requires_scalar"),
    ] {
        rejects(
            &format!(
                "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> {{ redde a {op} b }}"
            ),
            SemanticErrorKind::OperandTypesInvalid,
            issue,
            &[("kind", "tensor")],
        );
    }
}

#[test]
fn family_crossing_needs_a_conversion() {
    operands_invalid(
        "functio f(tensor<f32, [2]> a, numerus n) → tensor<f32, [2]> { redde a + n }",
        FAMILY_CROSSING,
    );
    operands_invalid(
        "functio f(tensor<numerus, [2]> a, f64 x) → tensor<numerus, [2]> { redde a * x }",
        FAMILY_CROSSING,
    );
}

#[test]
fn u64_with_a_signed_element_has_no_lossless_join() {
    operands_invalid(
        "functio f(tensor<u64, [2]> a, tensor<i64, [2]> b) → tensor<i64, [2]> { redde a + b }",
        "u64_signed_arithmetic_requires_conversion",
    );
}

#[test]
fn non_numeric_elements_do_not_lift() {
    operands_invalid(
        "functio f(tensor<textus, [2]> a) → tensor<textus, [2]> { redde a + 1 }",
        NUMERIC_ELEMENT_REQUIRED,
    );
    operands_invalid(
        "functio f(tensor<bivalens, [2]> a) → tensor<bivalens, [2]> { redde -a }",
        "tensor_arithmetic_numeric_element_required",
    );
}

#[test]
fn runtime_suffix_bias_plain_addition_typechecks_but_other_shapes_stay_rejected() {
    rejects(
        "functio f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias) → tensor<f32, [B, D]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
    accepts(
        "nucleum f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias, in tensor<f32, [B, D]> o) { o ⇇ x + bias }",
    );
    accepts(
        "functio f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias) → tensor<f32, [B, D]> { redde x.addita_bias(bias) }",
    );
    for expression in ["bias + x", "x - bias", "bias - x"] {
        rejects(
            &format!(
                "functio f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias) → tensor<f32, [B, D]> {{ redde {expression} }}"
            ),
            SemanticErrorKind::TypeMismatch,
            "incompatible_tensor_index",
            &[],
        );
        rejects(
            &format!(
                "nucleum f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias, in tensor<f32, [B, D]> o) {{ o ⇇ {expression} }}"
            ),
            SemanticErrorKind::TypeMismatch,
            "incompatible_tensor_index",
            &[],
        );
    }
    rejects(
        "nucleum f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [B]> bias, in tensor<f32, [B, D]> o) { o ⇇ x + bias }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
    rejects(
        "nucleum f<magnitudo D>(tensor<f32, [D, D]> x, tensor<f32, [D]> bias, in tensor<f32, [D, D]> o) { o ⇇ x + bias }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
    rejects(
        "functio f(tensor<f32, [2, 3]> x, tensor<f32, [3]> bias) → tensor<f32, [2, 3]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
    rejects(
        "functio f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [B]> bias) → tensor<f32, [B, D]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
    rejects(
        "functio f<magnitudo D>(tensor<f32, [D, D]> x, tensor<f32, [D]> bias) → tensor<f32, [D, D]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
}

#[test]
fn same_shape_runtime_tensor_addition_still_typechecks() {
    accepts(
        "functio f<magnitudo N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → tensor<f32, [N]> { redde a + b }",
    );
}

#[test]
fn same_shape_is_required_between_tensors() {
    rejects(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [3, 2]> b) → tensor<f32, [2, 2]> { redde a ÷ b }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
}

// --- true division ----------------------------------------------------------

#[test]
fn true_division_lifts_on_any_shape_with_ruling_23_widths() {
    // Floats keep their width.
    accepts("functio f(tensor<f32, [2]> a) → tensor<f32, [2]> { redde a ÷ 2.0 }");
    accepts("functio f(tensor<f32, [2]> a, tensor<f32, [2]> b) → tensor<f32, [2]> { redde a ÷ b }");
    // 8 and 16 bit integers divide to f32; 32/64 bit to f64.
    accepts(
        r"functio f(tensor<u8, [2]> a, tensor<u8, [2]> b) → tensor<f32, [2]> { redde a ÷ b }
functio g(tensor<i16, [2]> a, tensor<u8, [2]> b) → tensor<f32, [2]> { redde a ÷ b }
functio h(tensor<i32, [2]> a, tensor<i32, [2]> b) → tensor<f64, [2]> { redde a ÷ b }
functio i(tensor<numerus, [2]> a) → tensor<f64, [2]> { redde a ÷ 3 }
functio j(tensor<u8, [2]> a) → tensor<f32, [2]> { redde a ÷ 2 }
functio k(tensor<u8, [2]> a) → tensor<f32, [2]> { redde 100 ÷ a }
functio l(tensor<u8, [2]> a, i16 s) → tensor<f32, [2]> { redde a ÷ s }",
    );
    // The result is never an integer tensor, and f64 does not narrow to f32.
    rejects(
        "functio f(tensor<u8, [2]> a, tensor<u8, [2]> b) → tensor<u8, [2]> { redde a ÷ b }",
        SemanticErrorKind::TypeMismatch,
        "return_type_mismatch",
        &[],
    );
    rejects(
        "functio f(tensor<i32, [2]> a, tensor<i32, [2]> b) → tensor<f32, [2]> { redde a ÷ b }",
        SemanticErrorKind::TypeMismatch,
        "return_type_mismatch",
        &[],
    );
}

// --- extrema ----------------------------------------------------------------

#[test]
fn extrema_lift_tensor_against_tensor() {
    accepts(
        r"functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> { redde a ⊔ b }
functio g(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> { redde a ⊓ b }
functio h(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> { redde a ⊔ 2.5 }
functio i(tensor<u8, [2]> a, tensor<u16, [2]> b) → tensor<u16, [2]> { redde a ⊔ b }",
    );
    rejects(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [3, 2]> b) → tensor<f32, [2, 2]> { redde a ⊔ b }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
}

// --- comparisons -------------------------------------------------------------

#[test]
fn comparisons_produce_a_boolean_tensor() {
    // Relational operators lift per element to a boolean mask; `.eq`/`.neq`
    // produce explicit boolean masks; `≅ ≇ ≈ ≉` reduce to one `bivalens`.
    for op in ["≺", "≻", "≼", "≽"] {
        accepts(&format!(
            "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<bivalens, [2, 2]> {{ redde a {op} b }}"
        ));
    }
    for op in ["≺", "≻", "≼", "≽"] {
        accepts(&format!(
            "functio f(tensor<f32, [2, 2]> a) → tensor<bivalens, [2, 2]> {{ redde a {op} 0.0 }}"
        ));
        accepts(&format!(
            "functio f(tensor<f32, [2, 2]> a) → tensor<bivalens, [2, 2]> {{ redde 1.0 {op} a }}"
        ));
    }
    for method in ["eq", "neq"] {
        accepts(&format!(
            "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<bivalens, [2, 2]> {{ redde a.{method}(b) }}"
        ));
        accepts(&format!(
            "functio f(tensor<f32, [2, 2]> a) → tensor<bivalens, [2, 2]> {{ redde a.{method}(0.0) }}"
        ));
    }
    for op in ["≅", "≇", "≈", "≉"] {
        accepts(&format!(
            "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → bivalens {{ redde a {op} b }}"
        ));
    }
    accepts("functio f(tensor<u8, [3]> a) → tensor<bivalens, [3]> { redde a ≻ 100 }");
    // Relational ordering results are tensors, never scalars.
    rejects(
        "functio f(tensor<f32, [2]> a, tensor<f32, [2]> b) → bivalens { redde a ≻ b }",
        SemanticErrorKind::TypeMismatch,
        "return_type_mismatch",
        &[],
    );
}

#[test]
fn exact_equality_needs_identical_elements_and_value_equality_does_not() {
    rejects(
        "functio f(tensor<u8, [2]> a, tensor<u16, [2]> b) → bivalens { redde a ≡ b }",
        SemanticErrorKind::TypeMismatch,
        EXACT_EQUALITY,
        &[],
    );
    accepts("functio f(tensor<u8, [2]> a, tensor<u16, [2]> b) → bivalens { redde a ≅ b }");
    accepts(
        "functio f(tensor<u8, [2]> a, tensor<u16, [2]> b) → tensor<bivalens, [2]> { redde a.eq(b) }",
    );
    accepts(
        "functio f(tensor<i32, [2]> a, tensor<f32, [2]> b) → tensor<bivalens, [2]> { redde a ≺ b }",
    );
}

#[test]
fn approximate_comparison_on_tensors_produces_bool() {
    for op in ["≈", "≉"] {
        accepts(&format!(
            "functio f(tensor<f32, [2]> a, tensor<f32, [2]> b) → bivalens {{ redde a {op} b }}"
        ));
    }
}

#[test]
fn comparison_shapes_must_match() {
    rejects(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [3, 2]> b) → tensor<bivalens, [2, 2]> { redde a ≻ b }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
}

// --- logic and select --------------------------------------------------------

#[test]
fn logic_lifts_over_boolean_tensors() {
    accepts(
        r"functio f(tensor<bivalens, [2]> a, tensor<bivalens, [2]> b) → tensor<bivalens, [2]> { redde a et b }
functio g(tensor<bivalens, [2]> a, tensor<bivalens, [2]> b) → tensor<bivalens, [2]> { redde a aut b }
functio h(tensor<bivalens, [2]> a) → tensor<bivalens, [2]> { redde non a }
functio i(tensor<bivalens, [2]> a) → tensor<bivalens, [2]> { redde a et verum }
functio j(tensor<f32, [2]> a, tensor<f32, [2]> b) → tensor<bivalens, [2]> { redde (a ≻ b) aut (a ≺ b) }",
    );
    operands_invalid(
        "functio f(tensor<f32, [2]> a, tensor<f32, [2]> b) → tensor<bivalens, [2]> { redde a et b }",
        BOOLEAN_OPERANDS_REQUIRED,
    );
    operands_invalid(
        "functio f(tensor<f32, [2]> a) → tensor<bivalens, [2]> { redde non a }",
        "boolean_operand_required",
    );
}

#[test]
fn select_needs_a_boolean_mask_and_same_shape_branches() {
    rejects(
        "functio f(tensor<f32, [2]> a) → tensor<f32, [2]> { redde a ✓ a ✗ a }",
        SemanticErrorKind::OperandTypesInvalid,
        "condition_must_be_bivalens",
        &[],
    );
    rejects(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [3, 2]> b) → tensor<f32, [2, 2]> { redde (a ≻ a) ✓ a ✗ b }",
        SemanticErrorKind::TypeMismatch,
        "incompatible_tensor_index",
        &[],
    );
}

// --- vel ----------------------------------------------------------------------

/// Ruling 2026-11-16: a plain `vel` acts on the whole tensor, which is never nihil.
#[test]
fn plain_vel_on_a_tensor_is_an_error() {
    rejects(
        "functio f(tensor<numerus ∪ nihil, [2]> a) → tensor<numerus, [2]> { redde a vel 0 }",
        SemanticErrorKind::TypeMismatch,
        "tensor_coalesce_requires_each",
        &[],
    );
}

/// `vel singula v` fills each nihil cell with one value of the cell's type.
#[test]
fn vel_singula_fills_each_nihil_cell() {
    accepts(
        "functio f(tensor<numerus ∪ nihil, [2]> a) → tensor<numerus, [2]> { redde a vel singula 0 }",
    );
}

#[test]
fn vel_singula_on_a_tensor_with_non_nullable_elements_is_an_error() {
    rejects(
        "functio f(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> { redde a vel singula 0.0 }",
        SemanticErrorKind::TypeMismatch,
        "tensor_coalesce_element_nullable_required",
        &[],
    );
}

#[test]
fn vel_singula_needs_a_tensor() {
    rejects(
        "functio f(f32 ∪ nihil a) → f32 { redde a vel singula 0.0 }",
        SemanticErrorKind::TypeMismatch,
        "coalesce_each_requires_tensor",
        &[],
    );
}

#[test]
fn fallback_type_must_match_the_element() {
    rejects(
        "functio f(tensor<numerus ∪ nihil, [2]> a) → tensor<numerus, [2]> { redde a vel singula \"x\" }",
        SemanticErrorKind::TypeMismatch,
        "coalesce_fallback_type_mismatch",
        &[],
    );
}

// --- the implicit store narrows a wider tensor element ----------------------

/// A tensor store of a wider integer narrows at the store, checked per element
/// exactly like the scalar store: `n / 2` over `tensor<i16, [4]>` is
/// `tensor<i32, [4]>`, and landing it back in the slot is implicit (the explicit
/// `↦` stays optional). The rule reaches the return position and a local slot.
#[test]
fn implicit_tensor_store_narrows_the_element_like_scalars() {
    accepts("functio f(tensor<i16, [4]> n) → tensor<i16, [4]> { redde n / 2 }");
    accepts(
        "functio g(tensor<i16, [4]> n) → tensor<i16, [4]> {\n\
         sit tensor<i16, [4]> t ← n / 2\n\
         redde t\n}",
    );
    // A family crossing still refuses; the store does not smuggle `f32` into `i16`.
    rejects(
        "functio h(tensor<f32, [4]> n) → tensor<i16, [4]> { redde n }",
        SemanticErrorKind::TypeMismatch,
        "expression_type_mismatch",
        &[],
    );
}
