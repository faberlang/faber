//! Tensor elementwise lifting (gpu-reset rule 15, faber-language-decisions K4):
//! `+ - * / % ÷ ⊔ ⊓`, comparisons, `et`/`aut`/`non`, the `✓ ✗` select and `vel`
//! lift over tensors against a scalar or a same-shape tensor. Element widths
//! follow F9: the scalar rule per element, never a second tensor model.
//!
//! Every rejection is pinned by kind (SEM code), `issue` and args.

use crate::test_support::analyze_source_la;

use crate::SemanticErrorKind;
use radix_diagnostics::DiagnosticId;

const FAMILY_CROSSING: DiagnosticId = DiagnosticId::NumericFamilyCrossingRequiresConversion;

const NUMERIC_ELEMENT_REQUIRED: DiagnosticId = DiagnosticId::TensorArithmeticNumericElementRequired;

const EXACT_EQUALITY: DiagnosticId = DiagnosticId::EqualityExactTypesRequired;

const BOOLEAN_OPERANDS_REQUIRED: DiagnosticId = DiagnosticId::SemanticBooleanOperandsRequired011;

fn accepts(source: &str) {
    let result = analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}\n{source}",
        result.diagnostics
    );
}

/// Reject with an error of `kind` carrying `id` and every `(name, value)` in `args`.
fn rejects(source: &str, kind: SemanticErrorKind, id: DiagnosticId, args: &[(&str, &str)]) {
    let result = analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected typecheck failure, but source was accepted:\n{source}"
    );
    let found = result.diagnostics.iter().any(|err| {
        err.is_error()
            && err.kind == kind
            && err.diagnostic_id == Some(id)
            && args.iter().all(|(name, value)| {
                err.args
                    .iter()
                    .any(|arg| arg.name == *name && arg.value == *value)
            })
    });
    assert!(
        found,
        "expected {kind:?} {id:?} args {args:?}, got: {:?}\n{source}",
        result.diagnostics
    );
}

fn operands_invalid(source: &str, id: DiagnosticId) {
    rejects(source, SemanticErrorKind::OperandTypesInvalid, id, &[]);
}

// --- arithmetic against a scalar -------------------------------------------

/// Tensor multiplication and division point to the rule's alternatives;
/// remainder says it lifts only against a scalar.
#[test]
fn tensor_times_tensor_rejects_with_the_rule_alternatives() {
    operands_invalid(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> { redde a * b }",
        DiagnosticId::TensorMultiplyRequiresGlyph,
    );
    for (op, id) in [
        ("/", DiagnosticId::ElementwiseDivisionRequiresGlyph),
        ("%", DiagnosticId::ElementwiseRemainderRequiresScalar),
    ] {
        rejects(
            &format!(
                "functio f(tensor<f32, [2, 2]> a, tensor<f32, [2, 2]> b) → tensor<f32, [2, 2]> {{ redde a {op} b }}"
            ),
            SemanticErrorKind::OperandTypesInvalid,
            id,
            &[("kind", "tensor")],
        );
    }
}

#[test]
fn family_crossing_needs_a_conversion() {
    operands_invalid(
        "functio f(tensor<f32, [2]> a, signatus n) → tensor<f32, [2]> { redde a + n }",
        FAMILY_CROSSING,
    );
    operands_invalid(
        "functio f(tensor<signatus, [2]> a, f64 x) → tensor<signatus, [2]> { redde a * x }",
        FAMILY_CROSSING,
    );
}

#[test]
fn u64_with_a_signed_element_widens_losslessly_to_i128() {
    let fixture = crate::test_support::analyze_ok_la(
        "functio f(tensor<u64, [2]> a, tensor<i64, [2]> b) → tensor<i128, [2]> { redde a + b }",
    );
    assert!(fixture.is_ok());
}

#[test]
fn non_numeric_elements_do_not_lift() {
    operands_invalid(
        "functio f(tensor<textus, [2]> a) → tensor<textus, [2]> { redde a + 1 }",
        NUMERIC_ELEMENT_REQUIRED,
    );
    operands_invalid(
        "functio f(tensor<bivalens, [2]> a) → tensor<bivalens, [2]> { redde -a }",
        NUMERIC_ELEMENT_REQUIRED,
    );
}

#[test]
fn runtime_suffix_bias_plain_addition_typechecks_but_other_shapes_stay_rejected() {
    rejects(
        "functio f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias) → tensor<f32, [B, D]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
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
            DiagnosticId::IncompatibleTensorIndex,
            &[],
        );
        rejects(
            &format!(
                "nucleum f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [D]> bias, in tensor<f32, [B, D]> o) {{ o ⇇ {expression} }}"
            ),
            SemanticErrorKind::TypeMismatch,
            DiagnosticId::IncompatibleTensorIndex,
            &[],
        );
    }
    rejects(
        "nucleum f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [B]> bias, in tensor<f32, [B, D]> o) { o ⇇ x + bias }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        "nucleum f<magnitudo D>(tensor<f32, [D, D]> x, tensor<f32, [D]> bias, in tensor<f32, [D, D]> o) { o ⇇ x + bias }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        "functio f(tensor<f32, [2, 3]> x, tensor<f32, [3]> bias) → tensor<f32, [2, 3]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        "functio f<magnitudo B, magnitudo D>(tensor<f32, [B, D]> x, tensor<f32, [B]> bias) → tensor<f32, [B, D]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
    rejects(
        "functio f<magnitudo D>(tensor<f32, [D, D]> x, tensor<f32, [D]> bias) → tensor<f32, [D, D]> { redde x + bias }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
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
        DiagnosticId::IncompatibleTensorIndex,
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
functio i(tensor<signatus, [2]> a) → tensor<f64, [2]> { redde a ÷ 3 }
functio j(tensor<u8, [2]> a) → tensor<f32, [2]> { redde a ÷ 2 }
functio k(tensor<u8, [2]> a) → tensor<f32, [2]> { redde 100 ÷ a }
functio l(tensor<u8, [2]> a, i16 s) → tensor<f32, [2]> { redde a ÷ s }",
    );
    // The result is never an integer tensor, and f64 does not narrow to f32.
    rejects(
        "functio f(tensor<u8, [2]> a, tensor<u8, [2]> b) → tensor<u8, [2]> { redde a ÷ b }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
        &[],
    );
    rejects(
        "functio f(tensor<i32, [2]> a, tensor<i32, [2]> b) → tensor<f32, [2]> { redde a ÷ b }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::ReturnTypeMismatch,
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
        DiagnosticId::IncompatibleTensorIndex,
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
        DiagnosticId::ReturnTypeMismatch,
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
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
}

// --- logic and select --------------------------------------------------------

#[test]
fn logic_lifts_over_boolean_tensors() {
    accepts(
        r"functio f(tensor<bivalens, [2]> a, tensor<bivalens, [2]> b) → tensor<bivalens, [2]> { redde a et b }
functio g(tensor<bivalens, [2]> a, tensor<bivalens, [2]> b) → tensor<bivalens, [2]> { redde a aut b }
functio h(tensor<bivalens, [2]> a) → tensor<bivalens, [2]> { redde ¬ a }
functio i(tensor<bivalens, [2]> a) → tensor<bivalens, [2]> { redde a et verum }
functio j(tensor<f32, [2]> a, tensor<f32, [2]> b) → tensor<bivalens, [2]> { redde (a ≻ b) aut (a ≺ b) }",
    );
    operands_invalid(
        "functio f(tensor<f32, [2]> a, tensor<f32, [2]> b) → tensor<bivalens, [2]> { redde a et b }",
        BOOLEAN_OPERANDS_REQUIRED,
    );
    operands_invalid(
        "functio f(tensor<f32, [2]> a) → tensor<bivalens, [2]> { redde ¬ a }",
        DiagnosticId::SemanticBooleanOperandRequired011,
    );
}

#[test]
fn select_needs_a_boolean_mask_and_same_shape_branches() {
    rejects(
        "functio f(tensor<f32, [2]> a) → tensor<f32, [2]> { redde a ✓ a ✗ a }",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::ConditionMustBeBool,
        &[],
    );
    rejects(
        "functio f(tensor<f32, [2, 2]> a, tensor<f32, [3, 2]> b) → tensor<f32, [2, 2]> { redde (a ≻ a) ✓ a ✗ b }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
        &[],
    );
}

// --- vel ----------------------------------------------------------------------

/// Ruling 2026-11-16: a plain `vel` acts on the whole tensor, which is never nihil.
#[test]
fn plain_vel_on_a_tensor_is_an_error() {
    rejects(
        "functio f(tensor<signatus ∪ nihil, [2]> a) → tensor<signatus, [2]> { redde a vel 0 }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::TensorCoalesceRequiresEach,
        &[],
    );
}

/// `vel singula v` fills each nihil cell with one value of the cell's type.
#[test]
fn vel_singula_fills_each_nihil_cell() {
    accepts(
        "functio f(tensor<signatus ∪ nihil, [2]> a) → tensor<signatus, [2]> { redde a vel singula 0 }",
    );
}

#[test]
fn vel_singula_on_a_tensor_with_non_nullable_elements_is_an_error() {
    rejects(
        "functio f(tensor<f32, [2, 2]> a) → tensor<f32, [2, 2]> { redde a vel singula 0.0 }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::TensorCoalesceElementNullableRequired,
        &[],
    );
}

#[test]
fn vel_singula_needs_a_tensor() {
    rejects(
        "functio f(f32 ∪ nihil a) → f32 { redde a vel singula 0.0 }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CoalesceEachRequiresTensor,
        &[],
    );
}

#[test]
fn fallback_type_must_match_the_element() {
    rejects(
        "functio f(tensor<signatus ∪ nihil, [2]> a) → tensor<signatus, [2]> { redde a vel singula \"x\" }",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CoalesceFallbackTypeMismatch,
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
        DiagnosticId::ExpressionTypeMismatch,
        &[],
    );
}
