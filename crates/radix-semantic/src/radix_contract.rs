//! Recognition of compiler-owned contract roles on Norma interfaces.
//!
//! Ordinary interface names are not compiler identity. An `implendum` can carry
//! `@ radix contract "ordering"`, `"closing"`, or `"sinking"` so its role survives
//! renaming and import through a file interface. This module parses that marker
//! from AST tokens and lowered HIR annotations using their matching interner.
//!
//! `radix_lane` calls declaration validation for syntax and placement; it appends
//! structured annotation diagnostics without rewriting the AST. HIR lookup is
//! deliberately non-diagnostic: malformed markers are ignored there, so lookup
//! is not a substitute for AST validation. Signature shape, duplicate role claims,
//! conformance, and operator behavior belong to typecheck's `ordering`, `closing`,
//! and `sinking` modules, not to this parser. No files or processes are touched.
//!
//! The marker is compiler-owned metadata, not an application annotation API.
//! This module does not authenticate a marker's source as Norma. Recognition compares canonical
//! `radix`, `contract`, and role strings, not localized display text. Symbols must be valid in
//! the supplied interner; invalid handles can panic, while well-formed unknown role strings
//! follow the AST error or HIR skip policy above.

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
    /// `sink(T item) → vacuum ⇥ E` and `flush() → vacuum ⇥ E`.
    /// Typecheck validates the interface shape for sink dispatch.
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
/// are recognized; all other forms return `None` without diagnostics.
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
    if interner.resolve(stmt.name.name) != "radix" {
        return None;
    }
    let directive = stmt.args.first()?;
    let TokenKind::Ident(word) = directive.kind else {
        return None;
    };
    if interner.resolve(word) != CONTRACT_DIRECTIVE {
        return None;
    }
    let (Some(value), 2) = (stmt.args.get(1), stmt.args.len()) else {
        return Some(Err(contract_error(span, "radix_contract_role_missing")));
    };
    let TokenKind::String(role) = value.kind else {
        return Some(Err(contract_error(
            value.span,
            "radix_contract_role_missing",
        )));
    };
    let role_text = interner.resolve(role);
    Some(RadixContractRole::parse(role_text).ok_or_else(|| {
        contract_error(value.span, "radix_contract_unknown_role").with_arg("role", role_text)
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
        if interner.resolve(annotation.family) != "radix" {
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
        (interner.resolve(*word) == CONTRACT_DIRECTIVE)
            .then(|| RadixContractRole::parse(interner.resolve(*role)))
            .flatten()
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
/// placement is meaningful only once a role has been recognized successfully.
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
            Some(Ok(_)) => errors.push(contract_error(annotation.span, "radix_contract_placement")),
        }
    }
}

/// Construct a structured annotation error with the caller's issue and span.
/// The shared annotation argument keeps AST and typecheck failures in one family.
pub(crate) fn contract_error(span: Span, issue: &'static str) -> SemanticError {
    SemanticError::structured(SemanticErrorKind::AnnotationInvalid, span)
        .with_arg("issue", issue)
        .with_arg("annotation", "@ radix contract")
}
