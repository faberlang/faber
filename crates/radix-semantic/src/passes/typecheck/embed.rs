//! Expected-type admission for build-time file embeds in HIR expression checking.
//!
//! `check_insere` selects the representation from a direct `textus`, `octeti`, or
//! `lista<b8>` slot after outer substitution/alias resolution. Placement restrictions
//! belong to `crate::lower::insere`; this module assumes it receives lowered HIR.
//! It does not inspect contents, peel access/optional wrappers, read files, or validate
//! UTF-8. After successful typechecking, the semantic coordinator runs
//! `crate::passes::insere_fold` to replace embeds using driver-supplied file contents.
//!
//! The expression dispatcher supplies the path symbol, expected type from the same arena,
//! and source span, then records the returned type on HIR. No expectation or an open
//! monomorphic root produces a required-type diagnostic. Other unsupported slots produce
//! an invalid-type diagnostic but retain their resolved type for recovery; an existing
//! error type suppresses cascades. Admission proves only representation compatibility,
//! not that the file is available or its bytes can be decoded. Diagnostics are the only
//! mutation here, apart from substitution path compression; there is no process I/O.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;

/// Diagnostic for no expected representation or an unresolved monomorphic root.
const ISSUE_INSERE_TYPE_REQUIRED: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::EmbedTypeRequired;
/// Diagnostic for a slot outside the accepted forms, including other kinds of holes.
const ISSUE_INSERE_TYPE_INVALID: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::EmbedTypeInvalid;

/// Admit a file embed using only its expected slot type, without touching the file.
///
/// `path` must belong to the checker's interner when one is present; without an
/// interner, the diagnostic's `path` argument is empty. `expected == None` and an
/// unresolved monomorphic hole both report `insere_type_required` and return the
/// checker error type. Other unsupported types report `insere_type_invalid` and
/// return the resolved slot type to avoid a second store mismatch. Union and marker
/// holes follow that invalid-type path rather than receiving the required-type issue.
/// No inference variable is bound here to choose a representation on the caller's behalf.
///
/// Only the expected root is resolved. A byte-list element must already be a direct
/// `Bits(B8)` entry: an alias or substituted hole in that element is not normalized here.
/// Accepted slots return their resolved type unchanged. An existing error slot
/// returns the error type without another diagnostic. Rejections append an
/// `InsereInvalid` error at `span`; the caller, not this helper, annotates HIR.
///
/// # Panics
///
/// Panics if a visited type ID is outside the checker's arena. Alias/substitution
/// chains must terminate, as required by `resolve_inferred_type`.
pub(super) fn check_insere(
    checker: &mut TypeChecker<'_>,
    path: Symbol,
    expected: Option<TypeId>,
    span: Span,
) -> TypeId {
    let resolved = expected.map(|ty| checker.resolve_inferred_type(ty));
    let (issue, recovered) = match resolved {
        None => (ISSUE_INSERE_TYPE_REQUIRED, checker.error_type),
        Some(ty) => match checker.types.get(ty) {
            Type::Primitive(Primitive::String | Primitive::Bytes) => return ty,
            // A byte list uses the same raw-byte payload as `octeti`, not text decoding.
            // Require its element representation now rather than infer it from file bytes.
            Type::Array(element)
                if matches!(
                    checker.types.get(*element),
                    Type::Bits(radix_types::BitsWidth::B8)
                ) =>
            {
                return ty;
            }
            // An erroring slot already reported its own fault.
            Type::Error => return checker.error_type,
            Type::Infer(_) => (ISSUE_INSERE_TYPE_REQUIRED, checker.error_type),
            // A rejected slot still supplies the recovery type, even if it is a
            // union/marker hole: this diagnostic owns the representation refusal,
            // so ordinary store checking should not add a second mismatch.
            _ => (ISSUE_INSERE_TYPE_INVALID, ty),
        },
    };
    let path = checker
        .interner
        .map(|interner| interner.resolve(path).to_owned())
        .unwrap_or_default();
    checker.error_id_with_args(
        SemanticErrorKind::InsereInvalid,
        issue,
        span,
        &[("path", path)],
    );
    recovered
}
