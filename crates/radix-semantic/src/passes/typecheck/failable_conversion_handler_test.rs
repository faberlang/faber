//! design note: a failable `↦` must be handled.
//!
//! A failable conversion needs a `⊥` default, an enclosing catch (`fac/cape`
//! or `capta`), or an enclosing function that declares `⇥ E`; otherwise it is
//! `SEM011:failable_conversion_requires_handler`, the rule failable calls
//! already meet. The `incipit` (main) body itself is exempt for conversions
//! and for failable calls (an unhandled failure directly there panics on
//! every backend, fi6c). Helpers called from main, closures and
//! `praefixum` are never exempt. Conversions that
//! cannot fail (widening, constants proven to fit, `↦` into policy words) are
//! never rejected. Assertions are structured (code, issue, args).

use crate::test_support::{self, analyze_source_la, assert_accepts_la, assert_rejects_with_id_la};
use crate::types::{Primitive, Type};
use radix_types::{IndexExpr, NumericWidth};

const ISSUE: &str = "failable_conversio_requires_handler";
const FAILABLE_FN: &str = "functio f(signatus x) → signatus ⇥ textus {\n    redde x\n}\n\n";

fn arg<'a>(err: &'a crate::SemanticError, name: &str) -> Option<&'a str> {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

// --- the new error -------------------------------------------------------

#[test]
fn unhandled_narrowing_in_a_plain_function_is_rejected_with_structured_facts() {
    let result = analyze_source_la("functio g(signatus x) → u8 {\n    redde x ↦ u8\n}\n");
    let err = result
        .diagnostics
        .iter()
        .find(|err| {
            err.is_error()
                && (err).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler)
        })
        .unwrap_or_else(|| panic!("expected {ISSUE}, got {:?}", result.diagnostics));
    assert_eq!(err.kind, crate::SemanticErrorKind::OperandTypesInvalid); // SEM011
    assert_eq!(arg(err, "source"), Some("signatus"));
    assert_eq!(arg(err, "target"), Some("u8"));
    assert!(test_support::args_have_no_legacy_message(&err.args));
}

#[test]
fn every_failable_conversion_kind_is_rejected_without_a_handler() {
    for (param, target) in [
        ("textus", "signatus"),
        ("fractus", "signatus"),
        ("signatus", "u8"),
        ("u16", "u8"),
        ("d64", "i32"),
    ] {
        // prior work: a float or decimal source names its rounding.
        let via = if matches!(param, "fractus" | "d64") {
            " via trunc"
        } else {
            ""
        };
        assert_rejects_with_id_la(
            &format!("functio g({param} x) → {target} {{\n    redde x ↦ {target}{via}\n}}\n"),
            radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
        );
    }
}

#[test]
fn registered_row_with_a_declared_channel_uses_the_same_rule() {
    // The user-row path shares the funnel: unhandled in a plain function.
    assert_rejects_with_id_la(
        concat!(
            "genus Mensura { varia signatus valor }\n",
            "genus Positiva { varia signatus valor }\n",
            "@ conversio\n",
            "functio adPositiva(Mensura m) → Positiva ⇥ textus { redde Positiva { valor = m.valor } }\n",
            "functio g(Mensura m) → Positiva {\n    redde m ↦ Positiva\n}\n",
        ),
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

// --- the three covers ----------------------------------------------------

#[test]
fn try_catch_covers_the_conversion() {
    assert_accepts_la(concat!(
        "functio g(signatus x) → signatus {\n",
        "    fac {\n        redde x ↦ u8\n    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
}

#[test]
fn capture_covers_the_conversion() {
    assert_accepts_la(concat!(
        "functio g(textus s) → vacuum {\n",
        "    sit _ r ← capta { s ↦ u8 }\n    nota r\n",
        "}\n",
    ));
}

#[test]
fn a_handler_does_not_leak_past_its_boundary() {
    assert_rejects_with_id_la(
        concat!(
            "functio g(textus s) → signatus {\n",
            "    sit _ r ← capta { s ↦ u8 }\n    nota r\n",
            "    sit u8 y ← s ↦ u8\n    redde 0\n",
            "}\n",
        ),
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn closures_do_not_inherit_the_enclosing_error_channel_or_main() {
    // A closure is its own frame: errors do not unwind through it, so it
    // needs its own handler even inside main or a `⇥` function.
    assert_rejects_with_id_la(
        "incipit {\n    sit _ h ← functio (signatus x) ∴ x ↦ u8\n    nota h(1)\n}\n",
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
    assert_rejects_with_id_la(
        concat!(
            "functio g() → vacuum ⇥ textus {\n",
            "    sit _ h ← functio (signatus x) ∴ x ↦ u8\n    nota h(1)\n",
            "}\n",
        ),
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

// --- main is exempt, helpers called from main are not --------------------

#[test]
fn main_body_is_exempt_for_failable_calls() {
    // design note: an unhandled failable call directly in main panics (fi6c), as a
    // failable conversion there does.
    assert_accepts_la(&format!(
        "{FAILABLE_FN}incipit {{\n    sit signatus n ← f(1)\n    nota n\n}}\n"
    ));
    assert_accepts_la(&format!("{FAILABLE_FN}incipit {{\n    nota f(1)\n}}\n"));
}

#[test]
fn closures_in_main_do_not_inherit_the_call_exemption() {
    assert_rejects_with_id_la(
        &format!(
            "{FAILABLE_FN}incipit {{\n    sit _ h ← functio (signatus x) ∴ f(x)\n    nota h(1)\n}}\n"
        ),
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn helper_called_from_main_is_not_exempt_for_failable_calls() {
    assert_rejects_with_id_la(
        &format!(
            "{FAILABLE_FN}functio g() → signatus {{\n    redde f(1)\n}}\n\nincipit {{\n    nota g()\n}}\n"
        ),
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

#[test]
fn a_failable_call_in_a_plain_function_still_needs_a_handler() {
    assert_rejects_with_id_la(
        &format!("{FAILABLE_FN}functio g() → signatus {{\n    redde f(1)\n}}\n"),
        radix_diagnostics::DiagnosticId::FailableCallRequiresHandler,
    );
}

// --- conversions that cannot fail are never rejected ---------------------

#[test]
fn policy_word_targets_are_exempt() {
    assert_accepts_la(concat!(
        "functio g(signatus x) → modulus<u8> {\n",
        "    sit saturatus<u8> s ← x ↦ saturatus<u8>\n",
        "    redde x ↦ modulus<u8>\n",
        "}\n",
    ));
}

// --- float into a policy word -----------------------------

/// A float into a `wrapping`/`saturating` word fails at NaN and ±∞, so a
/// direct `fac/cape` types its catch binding `ConversioFault`.
#[test]
fn float_into_policy_word_types_the_catch_binding_as_conversion_fault() {
    for word in ["modulus<u8>", "saturatus<u8>"] {
        let program = |binding: &str| {
            format!(
                "functio g(fractus x) → vacuum {{\n    fac {{\n        sit {word} w ← x ↦ {word} via trunc\n        nota w\n    }} cape err {{\n        {binding}\n    }}\n}}\n"
            )
        };
        // No written family name or annotation may supply the binding's type.
        let (unit, bindings) = super::caught_union_test::cape_bindings(&program("nota err"));
        let family = crate::builtins::faults::def_id(
            &unit.resolver,
            &unit.interner,
            crate::builtins::faults::FaultFamilyKind::Conversio,
        )
        .expect("conversion registers its own fault family");
        assert_eq!(bindings.len(), 1);
        assert_eq!(unit.types.get(bindings[0]), &Type::Enum(family), "{word}");
        assert_accepts_la(&program("sit ConversioFault s ← err\n        nota s"));
        let rejected = analyze_source_la(&program("sit signatus n ← err\n        nota n"));
        assert!(
            rejected
                .diagnostics
                .iter()
                .any(crate::error::SemanticError::is_error),
            "{word}: catch binding must be ConversioFault, got {:?}",
            rejected.diagnostics
        );
    }
}

// --- tensor element narrowing (need 724) ---------------------------------

/// Destructure `trapped<R, T>` into its two slots.
fn trapped_slots(
    result: &test_support::AnalyzedFixture,
    ty: crate::TypeId,
) -> (crate::TypeId, crate::TypeId) {
    let Type::Applied(base, args) = result.types.get(ty).clone() else {
        panic!(
            "expected the tagged trapped application, got {:?}",
            result.types.get(ty)
        );
    };
    assert!(
        matches!(result.types.get(base), Type::Enum(_)),
        "the trapped application's base must be the builtin genus"
    );
    let [
        radix_types::AppliedArg::Type(success),
        radix_types::AppliedArg::Type(error),
    ] = args[..]
    else {
        panic!("trapped takes exactly two type arguments");
    };
    (success, error)
}

fn is_tensor_of(
    result: &test_support::AnalyzedFixture,
    ty: crate::TypeId,
    width: NumericWidth,
) -> bool {
    let Type::Tensor(element, shape) = result.types.get(ty) else {
        return false;
    };
    let extent_is_two = match result.types.get_index(*shape) {
        IndexExpr::Tuple(parts) if parts.len() == 1 => {
            matches!(result.types.get_index(parts[0]), IndexExpr::Literal(2))
        }
        _ => false,
    };
    extent_is_two
        && matches!(
            result.types.get(*element),
            Type::SizedNumeric(Primitive::Int, found) if *found == width
        )
}

fn is_primitive(
    result: &test_support::AnalyzedFixture,
    ty: crate::TypeId,
    primitive: Primitive,
) -> bool {
    matches!(result.types.get(ty), Type::Primitive(found) if *found == primitive)
}

#[test]
fn tensor_narrowing_inside_trap_accumulates_a_conversion_fault_channel() {
    // A tensor element narrowing is failable exactly like its scalar pair, so
    // the trap captures it as a `ConversioFault` member rather than an empty channel.
    let result = analyze_source_la(concat!(
        "incipit {\n",
        "    sit tensor<i16, [2]> wide ← [1, 2] ↦ tensor<i16, [2]>\n",
        "    sit _ r ← capta { wide ↠ i8 }\n",
        "    nota r\n",
        "}\n",
    ));
    assert!(
        !result.diagnostics.iter().any(|diag| diag.is_error()),
        "a trapped tensor narrowing checks green: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|diag| !diag.is_error()
            && (diag).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnTrapErrorChannelEmpty036)),
        "the failable narrowing fills the channel: {:?}",
        result.diagnostics
    );
    let tys = test_support::entry_local_tys(&result);
    let (success, error) = trapped_slots(&result, tys[1]);
    assert!(
        is_tensor_of(&result, success, NumericWidth::I8),
        "R must be the written tensor<i8, [2]> target, got {:?} / {:?}",
        result.types.get(success),
        result.types.get(error)
    );
    assert!(
        matches!(result.types.get(error), Type::Enum(def) if Some(*def) == crate::builtins::faults::def_id(&result.resolver, &result.interner, crate::builtins::faults::FaultFamilyKind::Conversio)),
        "T must be the canonical conversion fault"
    );
}

#[test]
fn tensor_widening_inside_trap_keeps_the_channel_empty() {
    // Widening cannot fail, so the trap's T slot stays `numquam` and the
    // empty-channel warning still fires.
    let result = analyze_source_la(concat!(
        "incipit {\n",
        "    sit tensor<i8, [2]> narrow ← [1, 2] ↦ tensor<i8, [2]>\n",
        "    sit _ r ← capta { narrow ↠ i16 }\n",
        "    nota r\n",
        "}\n",
    ));
    assert!(
        !result.diagnostics.iter().any(|diag| diag.is_error()),
        "an infallible trap body is legal, only warned: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|diag| !diag.is_error()
            && (diag).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::WarnTrapErrorChannelEmpty036)),
        "expected the empty-channel warning for the infallible widening: {:?}",
        result.diagnostics
    );
    let tys = test_support::entry_local_tys(&result);
    let (success, error) = trapped_slots(&result, tys[1]);
    assert!(
        is_tensor_of(&result, success, NumericWidth::I16),
        "got {:?}",
        result.types.get(success)
    );
    assert!(
        is_primitive(&result, error, Primitive::Never),
        "the empty error channel types as numquam"
    );
}

#[test]
fn unhandled_tensor_narrowing_outside_main_needs_a_handler() {
    assert_rejects_with_id_la(
        concat!(
            "functio g(tensor<i16, [2]> wide) → vacuum {\n",
            "    sit tensor<i8, [2]> narrow ← wide ↠ i8\n",
            "    nota narrow\n",
            "}\n",
        ),
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn tensor_narrowing_is_accepted_under_a_declared_text_channel() {
    assert_accepts_la(concat!(
        "functio g(tensor<i16, [2]> wide) → tensor<i8, [2]> ⇥ textus {\n",
        "    redde wide ↠ i8\n",
        "}\n",
    ));
}

// A kernel lane body is outside the main frame, so a run-time index narrowing
// needs its own handler; it takes the inline `⊥` default the same way a host
// helper does (no kernel exemption from design note).

const KERNEL_FILL: &str = concat!(
    "@ nucleum\n",
    "@ publica\n",
    "functio fill<magnitudo R, magnitudo K>(varia tensor<u32, [R, K]> w) → vacuum {\n",
    "    itera ex w apud [r, c] filum lane sit old {\n",
    "        w[[r, c]] ← (r * K + c + 1) ↦ u32",
);

#[test]
fn a_kernel_lane_narrowing_with_an_inline_default_is_accepted() {
    assert_accepts_la(&format!("{KERNEL_FILL} ⊥ 0\n    }}\n}}\n"));
}

#[test]
fn a_kernel_lane_narrowing_without_a_handler_is_rejected() {
    assert_rejects_with_id_la(
        &format!("{KERNEL_FILL}\n    }}\n}}\n"),
        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn anonymous_fn_effect_only_error_channel_is_local() {
    assert_accepts_la("functio g() → vacuum { sit _ h ← functio () ⇥ textus ergo iace \"malum\" }");
    assert_rejects_with_id_la(
        "functio g() → vacuum ⇥ textus { sit _ h ← functio () ergo iace \"malum\" }",
        radix_diagnostics::DiagnosticId::ThrowRequiresAlternateExit,
    );
}

#[test]
fn declared_conversion_channels_require_the_family_unless_standalone_legacy() {
    for channel in [
        "ConversioFault",
        "ConversioFault ∪ textus",
        "textus",
        "ignotum",
    ] {
        assert_accepts_la(&format!(
            "typus E = {channel}\nfunctio f(textus s) → u8 ⇥ E {{ redde s ↦ u8 }}\n"
        ));
    }
    assert_rejects_with_id_la(
        "functio f(textus s) → u8 ⇥ textus ∪ signatus { redde s ↦ u8 }",
        radix_diagnostics::DiagnosticId::ConversionFailureChannelFaultRequired,
    );
}
