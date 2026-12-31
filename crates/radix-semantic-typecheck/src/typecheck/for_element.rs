//! Loop binding types for value (`itera ex`) and key/index (`itera de`) iteration.
//!
//! The caller resolves aliases and inference, peels access markers, and handles
//! range (`itera ab`) typing and coordinate checks. This module selects a binding
//! type and reports unsupported sources; it does not probe user-defined iteration
//! methods or guarantee backend support. Set and text value iteration also intern
//! carrier types required by MIR lowering.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirForMode;
use radix_lexer::Span;

impl TypeChecker<'_> {
    /// Intern and return `numerus<u8>` for byte iteration and indexing.
    /// This is distinct from text scalars and bounded-buffer bit-vector elements;
    /// bounds and diagnostics are handled by the caller.
    pub fn byte_element_type(&mut self) -> TypeId {
        self.types.sized_numeric(Primitive::Int, NumericWidth::U8)
    }

    /// Select a loop binding type from a normalized source type and mode.
    ///
    /// The caller resolves aliases/inference, peels access markers, and handles
    /// `Ab`. `Ex` selects elements (map/ledger values); `De` selects keys or
    /// numeric indices for recognized collections. Cursors require `Ex`; enums
    /// admit only `Ex` and bind their own type. User-defined iteration methods
    /// are not considered.
    ///
    /// Unsupported sources emit a mismatch at `span` and return `error_type`;
    /// an incoming error type propagates silently. Collection element types are
    /// returned as-is, including inference or error types. Set/text `Ex` also
    /// intern carriers used by lowering. This selects the declared tensor element,
    /// not a sub-tensor, and does not establish backend support.
    pub(super) fn itera_element_type(
        &mut self,
        dispatch_ty: TypeId,
        mode: HirForMode,
        span: Span,
    ) -> TypeId {
        let ex = matches!(mode, HirForMode::From);
        match self.types.get(dispatch_ty).clone() {
            // Recovery: the source already carries a diagnostic.
            Type::Error => self.error_type,
            Type::Array(inner) if ex => inner,
            Type::Map(_, value) | Type::Ledger(_, value) if ex => value,
            Type::Map(key, _) | Type::Ledger(key, _) => key,
            // The enclosing loop checker/later lowering own cursor stepping and
            // alternate exits; neither changes the value bound by one successful step.
            Type::Cursor(inner) | Type::AsyncCursor(inner, _) if ex => inner,
            // Enum value iteration binds members as their own nominal type;
            // key/index iteration has no corresponding enum surface.
            Type::Enum(_) if ex => dispatch_ty,
            Type::Space(def_id) if ex => self.types.point(radix_types::SpaceRef::Named(def_id)),
            Type::Cursor(_) | Type::AsyncCursor(_, _) => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::CursorIterationRequiresOwn,
                    span,
                );
                self.error_type
            }
            // Element typing does not establish a walk for every shape. The
            // caller owns coordinate admission; lowering can still decline an
            // unsupported collection or shape without inventing an element type.
            Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Tensor(inner, _)
            | Type::Matrix(inner, _)
            | Type::Vector(inner, _)
            | Type::Sparse(inner, _)
                if ex =>
            {
                inner
            }
            // MIR walks a `copia` through a `lista<T>` snapshot; intern the row
            // for that lowering.
            Type::Set(inner) if ex => {
                self.types.array(inner);
                inner
            }
            Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } if ex => {
                self.byte_element_type()
            }
            Type::Primitive(Primitive::String) | Type::BoundedString { .. } if ex => {
                let element = self.string_one_type();
                // MIR walks unbounded text through the cord cursor drained to
                // a list; intern both rows for that lowering.
                self.types.cursor(element);
                self.types.array(element);
                element
            }
            Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. } if ex => {
                let element = self.ascii_one_type();
                // MIR walks unbounded ASCII through the cord cursor drained to
                // a list; intern both rows for that lowering.
                self.types.cursor(element);
                self.types.array(element);
                element
            }
            // Keep maps out of this numeric fallback: their keys can be nonnumeric
            // or tuple-valued, and the keyed cases above must preserve those types.
            // Index iteration has a numeric binding type even for sources whose
            // index walk is not currently represented in MIR lowering.
            ref kind if matches!(mode, HirForMode::Ref) && is_iterable_kind(kind) => {
                self.number_type()
            }
            _ => {
                self.error_id(
                    SemanticErrorKind::TypeMismatch,
                    radix_diagnostics::DiagnosticId::ForLoopSourceNotIterable,
                    span,
                );
                self.error_type
            }
        }
    }
}

/// Recognize source types eligible for the fallback `De` numeric index type.
/// Cursors and enums are excluded because their mode-specific handling above
/// either returns an element for `Ex` or diagnoses the unsupported mode. Maps
/// and ledgers are handled earlier to preserve their key types.
fn is_iterable_kind(kind: &Type) -> bool {
    matches!(
        kind,
        Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Set(_)
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Tensor(_, _)
            | Type::Matrix(_, _)
            | Type::Vector(_, _)
            | Type::Sparse(_, _)
            | Type::Primitive(Primitive::String | Primitive::Ascii | Primitive::Bytes)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
    )
}
