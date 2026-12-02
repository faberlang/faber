//! Recognition of compiler-owned contract roles on Norma interfaces.
//!
//! An interface's source name is not its compiler role. This module recognizes statement
//! markers such as `@ radix contract "ordering"` and returns a `RadixContractRole`, preserving
//! the role across renaming and import through a file interface. AST and lowered-HIR readers
//! require symbols from the supplied interner; they neither resolve names nor register roles.
//!
//! `radix_lane` delegates statement-level syntax and placement validation here before lowering.
//! Recognized malformed AST markers append structured `AnnotationInvalid` diagnostics, while
//! unrelated annotations are left to their own validators. HIR lookup instead skips malformed
//! markers and returns the first valid role: it assumes validation was performed upstream and
//! is not a second admission gate. Invalid interner handles can panic as internal misuse.
//!
//! Local signature validation, duplicate role claims, conformance, and operator dispatch live
//! in `passes::typecheck::{ordering,closing,sinking}`. Imported roles also travel as resolver
//! metadata rather than requiring consumers to parse source again. This parser authenticates
//! neither Norma ownership nor imported signatures. It performs no I/O or shared-state mutation.
//!
//! These markers are distinct from user annotation contracts in `annotation_contract` and
//! from the class-level `contract` profile in `evm_contract`. Canonical family, directive, role,
//! and method strings are compiler metadata, not localized diagnostic prose.

use crate::{SemanticError, SemanticErrorKind};
use radix_hir::HirAnnotation;
use radix_lexer::{Interner, Span, TokenKind};
use radix_syntax::{Annotation, AnnotationKind, AnnotationStmt};

/// Directive token identifying a contract marker after the `radix` family name.
///
/// Recognition requires an identifier token with this exact canonical spelling.
pub const CONTRACT_DIRECTIVE: &str = "contract";

/// Canonical comparison method name, owned by `radix_types::ordering::ORDERING_METHOD`.
pub use radix_types::ordering::ORDERING_METHOD;

/// Canonical method name required by closing-contract signature validation.
///
/// This is the callable name, not the `closing` annotation payload or a localized surface.
pub const CLOSING_METHOD: &str = "close";

/// Canonical item-write method name required by sinking-contract validation.
///
/// A sinking interface must also supply the method named by `SINKING_FLUSH_METHOD`.
pub const SINKING_METHOD: &str = "sink";
/// Canonical flush method name required alongside the sinking item-write method.
pub const SINKING_FLUSH_METHOD: &str = "flush";

/// Compiler-recognized role named by a contract marker.
///
/// A parsed role identifies intended behavior, not proof that the interface has
/// the required methods or that it is the unique claimant of that role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadixContractRole {
    /// Three-way `compare(T other) → numerus`, used by ordered comparisons.
    Ordering,
    /// `close() → bivalens ⇥ textus`, used for explicit resource closing.
    /// Signature and built-in `sermo` conformance checks live in typecheck.
    Closing,
    /// `sink(T item) → vacuum ⇥ E` and `flush() → vacuum ⇥ E` for sink dispatch.
    ///
    /// Each method must have an alternate exit, but typecheck permits their error types to
    /// differ. Recognition here checks only the `sinking` payload, not either signature.
    Sinking,
}

impl RadixContractRole {
    /// Recognize an exact canonical role string.
    ///
    /// Returns `None` for unknown, differently cased, or whitespace-padded names;
    /// this function does not localize names or construct diagnostics.
    #[must_use]
    pub fn parse(role: &str) -> Option<Self> {
        match role {
            "ordering" => Some(Self::Ordering),
            "closing" => Some(Self::Closing),
            "sinking" => Some(Self::Sinking),
            _ => None,
        }
    }

    /// Return the canonical marker payload, accepted unchanged by `parse`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ordering => "ordering",
            Self::Closing => "closing",
            Self::Sinking => "sinking",
        }
    }
}

/// Parse one AST annotation as `@ radix contract "<role>"`.
///
/// `interner` must own the annotation's symbols. Only statement annotations
/// whose family is `radix` and whose first argument is the identifier `contract`
/// are recognized; all other forms return `None` without diagnostics. In particular,
/// braced fields do not substitute for the statement payload, and missing or non-identifier
/// directives are not claimed by this reader.
///
/// `Some(Ok(role))` recognizes exactly two arguments: the directive and a known
/// string payload. It does not check placement, source ownership, or signature.
///
/// # Errors
///
/// `Some(Err(error))` reports `AnnotationInvalid`: `radix_contract_role_missing`
/// for the wrong argument count or a non-string payload, and
/// `radix_contract_unknown_role` for an unrecognized string. Count errors use
/// the annotation span; payload errors use the payload token span. This function returns
/// the diagnostic to its caller; it does not emit or accumulate it globally.
///
/// # Panics
///
/// Panics if an inspected family, directive, or string-payload symbol is outside `interner`.
#[must_use]
pub fn role_from_ast(
    annotation: &Annotation,
    interner: &Interner,
) -> Option<Result<RadixContractRole, SemanticError>> {
    let AnnotationKind::Statement(stmt) = &annotation.kind else {
        return None;
    };
    role_from_stmt(stmt, annotation.span, interner)
}

/// Keep the three outcomes distinct: unrelated directives are not errors here,
/// while a recognized `contract` directive owns its malformed payload diagnostic.
fn role_from_stmt(
    stmt: &AnnotationStmt,
    span: Span,
    interner: &Interner,
) -> Option<Result<RadixContractRole, SemanticError>> {
    if !stmt
        .family
        .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
    {
        return None;
    }
    let directive = stmt.args.first()?;
    let TokenKind::Ident(word) = directive.kind else {
        return None;
    };
    if interner.resolve(word) != CONTRACT_DIRECTIVE {
        return None;
    }
    // An extra token invalidates the whole directive, not just a suffix to ignore. Use the
    // annotation span for arity because no single payload token accounts for that failure.
    if stmt.args.len() != 2 {
        return Some(Err(contract_error(
            span,
            radix_diagnostics::DiagnosticId::RadixContractRoleMissing,
        )));
    }
    let value = &stmt.args[1];
    let TokenKind::String(role) = value.kind else {
        return Some(Err(contract_error(
            value.span,
            radix_diagnostics::DiagnosticId::RadixContractRoleMissing,
        )));
    };
    let role_text = interner.resolve(role);
    Some(RadixContractRole::parse(role_text).ok_or_else(|| {
        contract_error(
            value.span,
            radix_diagnostics::DiagnosticId::RadixContractUnknownRole,
        )
        .with_arg("role", role_text)
    }))
}

/// Find the first well-formed contract role in lowered annotations.
///
/// The annotations' family and raw argument tokens must use `interner`. Returns
/// `None` for an empty slice or when no annotation has the exact recognized
/// two-token payload. Malformed and unknown markers are silently skipped, even
/// if a later annotation is valid. No placement, uniqueness, or signature checks
/// are performed; callers requiring validation must retain the AST diagnostics. If several
/// valid markers occur, annotation order selects one role; this is not a uniqueness check.
/// Only `family` and `raw_args` participate: normalized fields and resolved annotation-contract
/// identities are not consulted. Local typecheck registration reads this result; file-interface
/// imports can carry the already extracted role separately in resolver metadata.
///
/// # Panics
///
/// Panics if an inspected family, directive, or string-payload symbol is outside `interner`.
#[must_use]
pub fn role_from_hir(
    annotations: &[HirAnnotation],
    interner: &Interner,
) -> Option<RadixContractRole> {
    annotations.iter().find_map(|annotation| {
        if !radix_syntax::AnnotationFamily::from_symbol(annotation.family, interner)
            .is_some_and(radix_syntax::AnnotationFamily::is_faber_or_radix)
        {
            return None;
        }
        // Lowering keeps the directive and payload as raw tokens. Requiring their exact shape
        // avoids mistaking another radix directive or a malformed marker for a role claim.
        let [directive, value] = annotation.raw_args.as_slice() else {
            return None;
        };
        let (TokenKind::Ident(word), TokenKind::String(role)) = (&directive.kind, &value.kind)
        else {
            return None;
        };
        if interner.resolve(*word) != CONTRACT_DIRECTIVE {
            return None;
        }
        RadixContractRole::parse(interner.resolve(*role))
    })
}

/// Validate every `@ radix contract` on one declaration statement.
///
/// `on_implendum` must reflect the declaration kind: only interfaces may carry
/// a role. Append parse errors or `radix_contract_placement` to `errors`, leaving
/// previous diagnostics intact. Each marker is independent; repeated markers on the same
/// declaration are not compared. Typecheck owns interface signatures and conflicting
/// declarations claiming a role. Unrelated annotations are ignored. A malformed
/// marker contributes its parse diagnostic rather than an additional placement diagnostic;
/// placement is meaningful only once a role has been recognized successfully. This helper
/// checks only the supplied carrier list, so callers must choose which declaration and member
/// lists to submit; it does not walk their owners or bodies.
pub(crate) fn validate_declaration(
    annotations: &[Annotation],
    on_implendum: bool,
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        match role_from_ast(annotation, interner) {
            None => {}
            Some(Err(error)) => errors.push(error),
            Some(Ok(_)) if on_implendum => {}
            Some(Ok(_)) => errors.push(contract_error(
                annotation.span,
                radix_diagnostics::DiagnosticId::RadixContractPlacement,
            )),
        }
    }
}

/// Construct a structured annotation error with the caller's diagnostic ID and span.
/// The shared annotation argument keeps AST and typecheck failures in one family.
pub(crate) fn contract_error(span: Span, id: radix_diagnostics::DiagnosticId) -> SemanticError {
    SemanticError::from_id(id, SemanticErrorKind::AnnotationInvalid, span)
        .with_arg("annotation", "@ radix contract")
}
