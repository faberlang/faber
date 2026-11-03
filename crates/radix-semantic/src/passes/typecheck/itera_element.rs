//! Loop binding types for value (`itera ex`) and key/index (`itera de`) iteration.
//!
//! The expression checker supplies a source type after resolving outer inference/aliases
//! and peeling access markers, then installs the returned type on the loop binding.
//! Range (`itera ab`) typing, `apud` coordinate mode/arity checks, and binder scopes live
//! in `TypeChecker::check_itera_expr` in `expr`. IDs belong to the checker's type arena;
//! this module neither inspects the source expression nor expands applied aliases itself.
//!
//! Unsupported sources emit a type-mismatch issue and return `error_type`, never an
//! invented element type. An incoming error type is propagated silently. Successful
//! dispatch establishes a binding type, not support for every source shape in a backend.
//! Set and text value iteration also intern carriers needed by `radix-mir-lower`'s
//! read-only type-table lookups in `lower/control.rs`. All effects are in-memory types
//! and diagnostics; there is no file access, tool invocation, or value iteration here.
//! Execution order and iteration mechanics belong to lowering and runtime consumers.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_hir::HirIteraMode;
use radix_lexer::Span;

use super::expr::ISSUE_CURSOR_ITERATION_REQUIRES_EX;

/// Issue emitted when source-type dispatch has no iteration surface for the mode.
///
/// Reported as `TypeMismatch` at the source expression span. Cursor mode errors
/// have their own issue, so an `Ex`-only source need not use this generic refusal.
pub(super) const ISSUE_ITERA_SOURCE_NOT_ITERABLE: &str = "itera_source_not_iterable";

impl TypeChecker<'_> {
    /// Return the arena's `littera` type for text iteration and text cursors.
    ///
    /// The element denotes one Unicode scalar, not a UTF-8 byte. ASCII scalar
    /// indexing uses this same type; general text indexing is checked separately
    /// in `access` and does not inherit this result. No diagnostic is emitted.
    /// This only supplies the element carrier; it does not intern cursor or list
    /// wrappers needed by a particular iteration or intrinsic operation.
    pub fn text_element_type(&mut self) -> TypeId {
        self.littera_type()
    }

    /// Intern the unsigned eight-bit numeric type for byte iteration and indexing.
    ///
    /// Returns `numerus<u8>` in this checker's arena, independently of buffer
    /// capacity or text encoding. No bounds check or diagnostic is performed.
    /// This is a numeric byte, distinct from a text scalar and from the bit-vector
    /// element carrier accepted for bounded byte buffers by `check_list_extend`.
    pub fn byte_element_type(&mut self) -> TypeId {
        self.types
            .sized_numeric(Primitive::Numerus, NumericWidth::U8)
    }

    /// Select the loop binding type from a normalized source and iteration mode.
    ///
    /// Callers must resolve aliases/inference and peel access markers before
    /// passing `dispatch_ty`, and handle `Ab` separately. `Ex` selects elements
    /// (map/ledger values); `De` selects map/ledger keys or `numerus` indices for
    /// other recognized collections. Cursors require `Ex`; enums admit only
    /// `Ex` and return the enum type itself. Generic and nominal struct types
    /// are not probed for user-defined iteration methods.
    ///
    /// Unsupported dispatch emits an issue at `span` and returns `error_type`;
    /// an existing error type adds no issue. A returned collection element can
    /// itself be an inference or error type: this helper does not finalize or
    /// validate it. Empty collections use the same type-based rule as nonempty
    /// ones; no runtime length or shape extent is read.
    ///
    /// Set/text `Ex` cases also intern snapshot/cursor carrier types for lowering.
    /// This does not check coordinate arity, cursor error/async handling, iteration
    /// order, or backend support. A tensor source binds its declared element here,
    /// not a sub-tensor selected from its leading axis.
    pub(super) fn itera_element_type(
        &mut self,
        dispatch_ty: TypeId,
        mode: HirIteraMode,
        span: Span,
    ) -> TypeId {
        let ex = matches!(mode, HirIteraMode::Ex);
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
            Type::Cursor(_) | Type::AsyncCursor(_, _) => {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_CURSOR_ITERATION_REQUIRES_EX,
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
            | Type::Sparsa(inner, _)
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
            Type::Primitive(Primitive::Octeti) | Type::BoundedOcteti { .. } if ex => {
                self.byte_element_type()
            }
            Type::Primitive(Primitive::Textus | Primitive::Ascii)
            | Type::BoundedTextus { .. }
            | Type::BoundedAscii { .. }
                if ex =>
            {
                let element = self.text_element_type();
                // MIR walks unbounded text through the cord cursor drained to
                // a list; intern both rows for that lowering.
                self.types.cursor(element);
                self.types.array(element);
                element
            }
            // Keep maps out of this numeric fallback: their keys can be nonnumeric
            // or tuple-valued, and the keyed cases above must preserve those types.
            // Index iteration has a numeric binding type even for sources whose
            // index walk is not currently represented in MIR lowering.
            ref kind if matches!(mode, HirIteraMode::De) && is_iterable_kind(kind) => {
                self.numerus_type()
            }
            _ => {
                self.error_issue(
                    SemanticErrorKind::TypeMismatch,
                    ISSUE_ITERA_SOURCE_NOT_ITERABLE,
                    span,
                );
                self.error_type
            }
        }
    }
}

/// Recognize collection/text sources eligible for the fallback `De` index type.
///
/// Cursors and enums are intentionally absent: their mode-specific branches
/// above either return an element for `Ex` or issue a diagnostic. Maps/ledgers
/// are recognized but handled earlier so their key type is never replaced by
/// a numeric index. This predicate promises neither an execution order nor an
/// implemented lowering route, and does not recurse through wrapper types.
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
            | Type::Sparsa(_, _)
            | Type::Primitive(Primitive::Textus | Primitive::Ascii | Primitive::Octeti)
            | Type::BoundedTextus { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedOcteti { .. }
    )
}
