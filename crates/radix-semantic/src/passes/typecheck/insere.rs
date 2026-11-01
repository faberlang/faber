//! Expected-type admission for build-time file embeds in HIR expression checking.
//!
//! `check_insere` accepts direct `textus`, `octeti`, and `lista<b8>` slots after
//! substitution/alias resolution. It does not infer a file representation from contents,
//! peel structural wrappers, read files, or validate UTF-8. The semantic coordinator runs
//! `crate::passes::insere_fold` after successful typechecking to consume the supplied
//! file contents and replace typed embeds with literals.
//!
//! The expression dispatcher supplies the path symbol, expected type from the same arena,
//! and source span, then records the returned type on HIR. Missing/open slots produce a
//! required-type diagnostic; unsupported concrete slots produce an invalid-type diagnostic
//! but retain that slot's type for recovery. An existing error type suppresses cascades.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;

/// Diagnostic for an absent or unresolved expected representation.
const ISSUE_INSERE_TYPE_REQUIRED: &str = "insere_type_required";
/// Diagnostic for a concrete slot that cannot represent an embedded file.
const ISSUE_INSERE_TYPE_INVALID: &str = "insere_type_invalid";

/// Admit a file embed using only its expected slot type, without touching the file.
///
/// `path` must belong to the checker's interner when one is present; without an
/// interner, the diagnostic's `path` argument is empty. `expected == None` and an
/// unresolved monomorphic hole both report `insere_type_required` and return the
/// checker error type. Other unsupported types report `insere_type_invalid` and
/// return the resolved slot type to avoid a second store mismatch.
///
/// Accepted slots return their resolved type unchanged. An existing error slot
/// returns the error type without another diagnostic. Rejections append an
/// `InsereInvalid` error at `span`; the caller, not this helper, annotates HIR.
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
            Type::Primitive(Primitive::Textus | Primitive::Octeti) => return ty,
            // A byte list uses the same raw-byte payload as `octeti`, not text decoding.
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
            // The slot is concrete but cannot hold a file: recover as the
            // slot's own type so the store check adds no second error.
            _ => (ISSUE_INSERE_TYPE_INVALID, ty),
        },
    };
    let path = checker
        .interner
        .map(|interner| interner.resolve(path).to_owned())
        .unwrap_or_default();
    checker.error_issue_with_args(
        SemanticErrorKind::InsereInvalid,
        issue,
        span,
        &[("path", path)],
    );
    recovered
}
