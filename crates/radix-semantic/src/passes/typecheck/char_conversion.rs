//! Type admission and failure handling for `littera` conversions and the `Code` hint.
//!
//! `convert.rs` supplies checked source and resolved target types from the same
//! arena, interned hint symbols, and an optional inline recovery expression.
//! This module selects digit/text or code-point rows; it does not inspect values
//! or implement runtime conversion. A `littera` is one Unicode scalar, not a byte
//! or an arbitrary grapheme. Ordinary widening to `textus` remains in `convert.rs`.
//!
//! Integer-to-`ascii` is infallible digit text. Integer-to-`littera`,
//! `littera`-to-integer, and bare `textus`-to-`littera` require failure handling.
//! `Code` instead admits `littera`-to-`u32` infallibly and integer-to-`littera`
//! fallibly. Decimal and floating widths are not integer sources here.
//!
//! A recognized row checks recovery against the target, or uses the text failure
//! channel for a failable row. Diagnostics accumulate; the target type can still
//! be returned after a handler error. An unsupported `Code` pair returns the
//! error type rather than falling through, and does not check recovery here.
//! Row selection produces no route side table or rewritten conversion node:
//! `convert.rs` retains the HIR conversion for downstream consumers. There is
//! no I/O or runtime execution.

use super::{HirExpression, NumericWidth, Primitive, Symbol, Type, TypeChecker, TypeId};
use radix_types::TypeTable;

/// Whether a selected conversion row requires a recovery or alternate-exit channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LitteraRow {
    /// The conversion needs no failure-channel check, even without recovery.
    Infallible,
    /// Without inline recovery, conversion failure must use the active text channel.
    Failable,
}

/// Whether `ty` is an exact-length single-scalar text or ASCII type (`string[1]` or `ascii[1]`).
fn is_scalar_text_one(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::BoundedString { capacity } | Type::BoundedAscii { capacity }
            if matches!(types.get_index(*capacity), crate::IndexExpr::Literal(1))
    )
}

/// Select the concrete code-point row, including its failure-channel behavior.
///
/// Both types must already be resolved in `types`. An unsupported pair is a
/// terminal code-hint mismatch, not an ordinary text-conversion fallback.
pub(crate) fn code_point_conversion_row(
    types: &TypeTable,
    source: TypeId,
    target: TypeId,
) -> Option<LitteraRow> {
    let target_ty = types.get(target);
    if is_scalar_text_one(types, source)
        && matches!(
            target_ty,
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32)
        )
    {
        return Some(LitteraRow::Infallible);
    }
    let integer_source = match types.get(source) {
        Type::Primitive(Primitive::Int | Primitive::Signed) => true,
        Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
        _ => false,
    };
    if integer_source && is_scalar_text_one(types, target) {
        return Some(LitteraRow::Failable);
    }
    None
}

impl TypeChecker<'_> {
    /// Try the text/scalar conversion rows before ordinary conversion dispatch.
    ///
    /// The caller supplies a resolved target and hint symbols from the matching
    /// interner. `None` means no text row and no recognized `Code` hint, allowing
    /// dispatch to continue without row-specific checks. Resolution may still
    /// compress substitutions. `Some(error_type)` diagnoses a forbidden `Code`
    /// pair. Any other `Some` preserves the target even if recovery or
    /// failure-channel checking emitted errors.
    ///
    /// `recovery == None` requests propagation for failable rows, not a default
    /// value. Supplied recovery is typechecked even for infallible rows and may
    /// update HIR and inference state through the ordinary store checker. Missing
    /// or incompatible propagation channels and incompatible defaults append
    /// diagnostics; a returned target type is not evidence of successful admission.
    pub(super) fn check_littera_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        params: &[Symbol],
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<TypeId> {
        let source = self.resolve_inferred_type(source_ty);
        // Once recognized, Code selects code-point semantics. Falling back to
        // digit/text conversion on a bad pair would silently discard the hint.
        let row = if self.conversion_has_code_hint(params) {
            let Some(row) = code_point_conversion_row(self.types, source, target_resolved) else {
                self.invalid_conversion(
                    radix_diagnostics::DiagnosticId::CodeHintPairMismatch,
                    span,
                );
                return Some(self.error_type);
            };
            row
        } else if !params.is_empty() {
            // Non-`code` hints (e.g. `hex` on `littera ↦ u32` or `42 ↦ ascii via hex`)
            // belong to later hint-aware rows and the fallback hint validator.
            return None;
        } else {
            self.littera_text_row(source, target_resolved)?
        };
        // Even an infallible row's authored default must be typed: downstream
        // HIR consumers must not receive an unchecked recovery subtree.
        match (row, recovery) {
            (_, Some(recovery)) => self.note_conversion_recovery_checked(recovery, target_resolved),
            (LitteraRow::Failable, None) => {
                self.check_conversion_failure_channel(source, target_resolved, span);
            }
            (LitteraRow::Infallible, None) => {}
        }
        Some(target_resolved)
    }

    /// Classify supported digit/text pairs, returning `None` for ordinary fallthrough.
    ///
    /// Wider bounded strings and wrapped text are not accepted by these
    /// single-scalar tests. Widening `string[1]`/`ascii[1]` to `textus` belongs to
    /// the general dispatcher.
    fn littera_text_row(&self, source: TypeId, target: TypeId) -> Option<LitteraRow> {
        let integer_source = self.is_integer_number(source);
        if integer_source && self.is_bare_ascii(target) {
            return Some(LitteraRow::Infallible);
        }
        if integer_source && (self.is_string_one(target) || self.is_bounded_ascii_one(target)) {
            return Some(LitteraRow::Failable);
        }
        if (self.is_string_one(source) || self.is_bounded_ascii_one(source))
            && self.is_integer_number(target)
        {
            return Some(LitteraRow::Failable);
        }
        None
    }

    /// Recognize bare or nondecimal sized `numerus` after alias/inference resolution.
    ///
    /// This intentionally does not reuse the broader operator-category predicate:
    /// policy words, ranged integers, and access wrappers are not matched here.
    fn is_integer_number(&self, ty: TypeId) -> bool {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Primitive(Primitive::Int | Primitive::Signed) => true,
            Type::SizedNumeric(Primitive::Int, width) => !width.is_decimal(),
            _ => false,
        }
    }

    /// Test an already resolved type for unbounded ASCII, excluding `ascii<N>`.
    fn is_bare_ascii(&self, ty: TypeId) -> bool {
        matches!(self.types.get(ty), Type::Primitive(Primitive::Ascii))
    }

    /// Find a recognized code-point hint spelling; false without an interner.
    ///
    /// This is a membership test, not validation of all hints or their count.
    fn conversion_has_code_hint(&self, params: &[Symbol]) -> bool {
        let Some(interner) = self.interner else {
            return false;
        };
        params
            .iter()
            .any(|param| crate::numeric_width::is_code_point_hint(interner.resolve(*param)))
    }
}
