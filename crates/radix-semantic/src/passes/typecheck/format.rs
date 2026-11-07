//! Typecheck the literal-spec `¶` format expression and recover with the `textus` type.
//!
//! The parser enforces a string-literal specification; HIR lowering carries its interned
//! `Symbol` alongside the value expression. This module checks that value, resolves its type,
//! and delegates subject classification, parsing, and compatibility to
//! `radix_types::format_spec`. Rendering and target lowering live elsewhere. HIR retains the
//! literal symbol rather than a parsed specification; this checker does not cache a layout.
//!
//! Invalid subjects/specifications append structured operand diagnostics, but the expression
//! still receives `textus` so surrounding checks can continue. An existing error type suppresses
//! a second diagnostic. Without an interner, subject checking still runs but specification
//! validation is skipped. Symbols and types must belong to the checker's companion arenas.
//! Subject classification precedes parsing, so an unsupported type wins over malformed spec
//! text. The helper adds no failable-call/error-sink requirement of its own, but checking the
//! value still applies ordinary effect and error rules. No value is rendered and no I/O occurs.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;
use radix_types::format_spec::{
    FormatSpecError, FormatSubject, format_subject, parse_format_spec, validate_format_spec,
};

/// Specification text cannot be parsed as the shared format grammar.
const ISSUE_FORMAT_SPEC_MALFORMED: &str = "format_spec_malformed";
/// A parsed layout part is incompatible with this subject; diagnostics also name `part`.
const ISSUE_FORMAT_SPEC_PART_INVALID: &str = "format_spec_part_invalid";
/// This subject requires a named preset rather than a layout specification.
const ISSUE_FORMAT_SPEC_PRESET_REQUIRED: &str = "format_spec_preset_required";
/// A named preset was supplied for a subject that does not accept one.
const ISSUE_FORMAT_SPEC_PRESET_NOT_ALLOWED: &str = "format_spec_preset_not_allowed";
/// The value type is outside the shared formatter's builtin subject families.
const ISSUE_FORMAT_TYPE_UNSUPPORTED: &str = "format_type_unsupported";

/// Check the value and literal specification of a format expression, always returning `textus`.
///
/// `spec` must resolve in the checker's interner when present; `span` is the whole format
/// expression used for diagnostics. Checking annotates/rewrites `value` as usual. Unsupported
/// subjects and parser/validator failures append named operand errors, including the rejected
/// `part` when applicable. An error-typed value or absent interner skips spec validation;
/// returning a type alone therefore does not prove a valid specification.
///
/// # Errors
///
/// Specification failures are appended to the checker, not returned as `Result`. At most one
/// format-specific error is added per call; checking `value` may independently add diagnostics.
/// The diagnostic uses `span` rather than the literal's own span, which this HIR form does not
/// retain separately.
pub(super) fn check_format_expr(
    checker: &mut TypeChecker<'_>,
    value: &mut HirExpression,
    spec: Symbol,
    span: Span,
) -> TypeId {
    let value_ty = checker.check_expr(value);
    let text_type = checker.text_type();
    let resolved = checker.resolve_inferred_type(value_ty);
    // Keep a stable result type during recovery without cascading a subject error from a
    // value whose own checking already failed.
    if matches!(checker.types.get(resolved), Type::Error) {
        return text_type;
    }
    let subject = format_subject(checker.types, resolved);
    if matches!(subject, FormatSubject::Unsupported) {
        checker.invalid_operand_types(ISSUE_FORMAT_TYPE_UNSUPPORTED, span);
        return text_type;
    }
    let Some(text) = checker
        .interner
        .map(|interner| interner.resolve(spec).to_owned())
    else {
        return text_type;
    };
    // Parse once with the shared grammar, then validate parts against the subject. This keeps
    // semantic diagnostic categories aligned with the formatter used by downstream consumers.
    let result = parse_format_spec(&text).and_then(|parsed| validate_format_spec(&parsed, subject));
    match result {
        Ok(()) => {}
        Err(FormatSpecError::Malformed) => {
            checker.invalid_operand_types(ISSUE_FORMAT_SPEC_MALFORMED, span);
        }
        Err(FormatSpecError::PartNotAllowed(part)) => checker.invalid_operand_types_with_args(
            ISSUE_FORMAT_SPEC_PART_INVALID,
            span,
            &[("part", part.as_str().to_owned())],
        ),
        Err(FormatSpecError::PresetRequired) => {
            checker.invalid_operand_types(ISSUE_FORMAT_SPEC_PRESET_REQUIRED, span);
        }
        Err(FormatSpecError::PresetNotAllowed) => {
            checker.invalid_operand_types(ISSUE_FORMAT_SPEC_PRESET_NOT_ALLOWED, span);
        }
    }
    text_type
}
