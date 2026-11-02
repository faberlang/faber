//! Visibility marker validation and tier extraction for file namespaces and members.
//!
//! Reads parsed declarations and their matching interner; extraction helpers also
//! accept normalized HIR annotation families. Top-level declarations default to
//! module-private, while `genus` members default to public. Validation diagnoses
//! conflicting tiers and reserved `@ protecta`; ordinary member `@ publica` is
//! redundant, except on contract methods where it selects ABI entries.
//!
//! This is an AST scan, not an export resolver or access checker. Export surfaces
//! are built in `radix-module`'s `program::export_surface` and consumed by package
//! analysis in `radix-program`. Typecheck's `member_privacy` enforces member access.
//! Helpers do not make conflicting input valid: their first-match behavior is
//! recovery, not conflict resolution. Braced and statement carriers are recognized by family
//! name only; visibility extraction does not validate their payload tokens.
//!
//! `check` returns all findings, including warnings, without mutating syntax or
//! side tables and without I/O. The semantic coordinator runs it under the lint
//! configuration gate and decides fatality by diagnostic severity, not `Err` alone.
//! Disabling that gate skips this validation, not the extraction helpers or access checks.
//! Invalid interner handles are internal misuse and can panic rather than become diagnostics.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_lexer::{Interner, Span};
use radix_syntax::{
    Annotation, AnnotationKind, ClassMemberKind, MemberVisibility, Program, Stmt, StmtKind,
};

const ISSUE_REDUNDANT_MEMBER_PUBLICA: &str = "redundant_member_publica";

/// Canonical visibility marker recognized by the file-namespace model.
///
/// The same markers describe declarations and members, but defaults and access
/// policy differ. A tier alone is not proof that a consumer may import a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisibilityTier {
    /// `@ publica`: public export tier; also the default for unmarked members.
    Publica,
    /// `@ interna`: package-internal export or member tier.
    Interna,
    /// `@ privata`: module-private for declarations, owner-private for members.
    /// Unmarked top-level declarations use this tier, unlike unmarked members.
    Privata,
}

/// Catch the dedicated syntax kind and preserved token forms of the reserved marker.
fn is_protecta(annotation: &Annotation, interner: &Interner) -> bool {
    matches!(annotation.kind, AnnotationKind::Protecta)
        || radix_syntax::annotation_has_protecta(annotation, interner)
}

/// Recognize canonical family names; unknown or noncanonical strings have no tier.
fn tier_for_name(name: &str) -> Option<VisibilityTier> {
    match name {
        "publica" => Some(VisibilityTier::Publica),
        "interna" => Some(VisibilityTier::Interna),
        "privata" => Some(VisibilityTier::Privata),
        _ => None,
    }
}

/// Resolve a visibility annotation to its tier. Handles keyword forms
/// (`@ publica` under the Latin surface, `@ public` under reader aliases) and
/// the canonical braced/statement names preserved in the AST. `interner` must
/// own their symbols; unrelated annotation kinds and names return `None`.
fn visibility_tier(annotation: &Annotation, interner: &Interner) -> Option<VisibilityTier> {
    match &annotation.kind {
        AnnotationKind::Publica => Some(VisibilityTier::Publica),
        AnnotationKind::Interna => Some(VisibilityTier::Interna),
        AnnotationKind::Privata => Some(VisibilityTier::Privata),
        AnnotationKind::Braced(braced) => tier_for_name(interner.resolve(braced.name.name)),
        AnnotationKind::Statement(stmt) => tier_for_name(interner.resolve(stmt.name.name)),
        _ => None,
    }
}

/// Keep diagnostic arguments canonical rather than dependent on the reader locale.
fn tier_spelling(tier: VisibilityTier) -> &'static str {
    match tier {
        VisibilityTier::Publica => "@ publica",
        VisibilityTier::Interna => "@ interna",
        VisibilityTier::Privata => "@ privata",
    }
}

/// Return the first explicit public or package-internal marker on a statement.
///
/// Only `stmt.annotations` are inspected, using their matching interner. `None`
/// means there is no export marker: unmarked and explicitly private declarations
/// are both module-private. This does not inspect declaration kind or resolve
/// imports. On conflicting input it skips private markers and selects the first
/// export marker; `check` must diagnose that conflict separately.
///
/// # Panics
///
/// Panics if an inspected braced/statement family symbol is outside `interner`.
#[must_use]
pub fn statement_export_tier(stmt: &Stmt, interner: &Interner) -> Option<VisibilityTier> {
    stmt.annotations.iter().find_map(|annotation| {
        let tier = visibility_tier(annotation, interner)?;
        (tier != VisibilityTier::Privata).then_some(tier)
    })
}

/// Whether a top-level statement carries an explicit `@ privata` marker.
///
/// Inspect only the statement's annotations with their matching interner. `false`
/// includes unmarked declarations, not just public ones; conflicts do not suppress
/// a private marker. Library interface construction uses this distinction to keep
/// unmarked nominal types available for public signature snapshots. Importability
/// is decided separately by the package export filter.
///
/// # Panics
///
/// Panics if an inspected braced/statement family symbol is outside `interner`.
#[must_use]
pub fn has_private_visibility_annotation(stmt: &Stmt, interner: &Interner) -> bool {
    stmt.annotations
        .iter()
        .any(|annotation| visibility_tier(annotation, interner) == Some(VisibilityTier::Privata))
}

/// Append one reserved-marker error per occurrence without stopping the scan.
fn push_protecta_diagnostics(
    annotations: &[Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    for annotation in annotations {
        if is_protecta(annotation, interner) {
            errors.push(
                SemanticError::structured(SemanticErrorKind::AnnotationInvalid, annotation.span)
                    .with_arg("issue", "protecta_reserved")
                    .with_arg("annotation", "@ protecta")
                    .with_arg("publica", "@ publica")
                    .with_arg("privata", "@ privata"),
            );
        }
    }
}

/// Reject `@ protecta` and report a declaration that mixes distinct
/// visibility tiers (`@ publica @ privata`). Duplicate same-tier annotations
/// are harmless and stay silent. Only the first two distinct tiers are named in
/// the conflict diagnostic, whose span points to the second distinct marker.
fn check_declaration_visibility(
    annotations: &[Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
) {
    push_protecta_diagnostics(annotations, interner, errors);
    let mut tiers: Vec<(VisibilityTier, Span)> = Vec::new();
    for annotation in annotations {
        if let Some(tier) = visibility_tier(annotation, interner)
            && !tiers.iter().any(|(seen, _)| *seen == tier)
        {
            tiers.push((tier, annotation.span));
        }
    }
    if tiers.len() > 1 {
        let (first, _) = tiers[0];
        let (second, span) = tiers[1];
        errors.push(
            SemanticError::structured(SemanticErrorKind::ConflictingVisibility, span)
                .with_arg("issue", "conflicting_visibility")
                .with_arg("first", tier_spelling(first))
                .with_arg("second", tier_spelling(second)),
        );
    }
}

/// Warn on redundant member `@ publica` and reject a `genus` member that
/// mixes distinct visibility tiers. Access enforcement belongs to typecheck;
/// `public_is_abi_entry` suppresses redundancy warnings, not malformed-marker errors.
fn check_genus_member_annotations(
    annotations: &[Annotation],
    interner: &Interner,
    errors: &mut Vec<SemanticError>,
    public_is_abi_entry: bool,
) {
    check_declaration_visibility(annotations, interner, errors);
    // In the opt-in compiler contract profile, explicit public methods select
    // ABI entries. Their marker carries meaning beyond ordinary visibility.
    if public_is_abi_entry {
        return;
    }
    for annotation in annotations {
        if visibility_tier(annotation, interner) == Some(VisibilityTier::Publica) {
            errors.push(
                SemanticError::structured(
                    SemanticErrorKind::Warning(WarningKind::RedundantMemberVisibility),
                    annotation.span,
                )
                .with_arg("issue", ISSUE_REDUNDANT_MEMBER_PUBLICA)
                .with_arg("annotation", tier_spelling(VisibilityTier::Publica)),
            );
        }
    }
}

/// Translate a parsed tier to the member access model without applying defaults.
fn member_visibility_for_tier(tier: VisibilityTier) -> MemberVisibility {
    match tier {
        VisibilityTier::Publica => MemberVisibility::Publica,
        VisibilityTier::Interna => MemberVisibility::Interna,
        VisibilityTier::Privata => MemberVisibility::Privata,
    }
}

/// Extract a `genus` member's visibility from parsed annotations.
///
/// Symbols must belong to `interner`. Unmarked members, including an empty slice,
/// are public. The first recognized marker wins; conflicting tiers and reserved
/// markers require separate validation by `check`. No access decision is made here.
/// The helper handles one carrier list; callers combining member and method lists must
/// decide their precedence rather than expecting this function to merge them.
///
/// # Panics
///
/// Panics if an inspected braced/statement family symbol is outside `interner`.
#[must_use]
pub fn member_visibility(annotations: &[Annotation], interner: &Interner) -> MemberVisibility {
    annotations
        .iter()
        .find_map(|annotation| visibility_tier(annotation, interner))
        .map_or(MemberVisibility::Publica, member_visibility_for_tier)
}

/// Extract a member's visibility from normalized HIR annotation families.
///
/// The caller must supply the lowering interner and canonical family names.
/// Returns the first recognized tier, defaulting to public for an empty slice or
/// no recognized marker. Raw argument tokens are not inspected. As with the AST
/// helper, this does not diagnose conflicts or establish access permission.
///
/// # Panics
///
/// Panics if an inspected annotation family symbol is outside `interner`.
#[must_use]
pub fn hir_member_visibility(
    annotations: &[radix_hir::HirAnnotation],
    interner: &Interner,
) -> MemberVisibility {
    annotations
        .iter()
        .find_map(|annotation| tier_for_name(interner.resolve(annotation.family)))
        .map_or(MemberVisibility::Publica, member_visibility_for_tier)
}

/// Canonical annotation spelling of a member visibility, for diagnostic arguments.
///
/// Returns a static string including `@ `; this does not render a localized message.
#[must_use]
pub fn member_visibility_spelling(visibility: MemberVisibility) -> &'static str {
    match visibility {
        MemberVisibility::Publica => tier_spelling(VisibilityTier::Publica),
        MemberVisibility::Interna => tier_spelling(VisibilityTier::Interna),
        MemberVisibility::Privata => tier_spelling(VisibilityTier::Privata),
    }
}

/// Inspect top-level and declaration-owned marker lists separately.
///
/// Class members and their method declarations each retain annotations; interfaces
/// only receive the reserved-marker check on methods. Function bodies and nested
/// statements are deliberately outside this scan's traversal. Tiers on different carrier
/// lists are not compared with one another, even when both lists describe the same method.
fn check_stmt(stmt: &Stmt, interner: &Interner, errors: &mut Vec<SemanticError>) {
    check_declaration_visibility(&stmt.annotations, interner, errors);
    match &stmt.kind {
        StmtKind::Func(func) => check_declaration_visibility(&func.annotations, interner, errors),
        StmtKind::Class(class) => {
            let is_contract = stmt.annotations.iter().any(|annotation| {
                crate::evm_contract::is_contract_annotation(annotation, interner)
            });
            for member in &class.members {
                let public_is_abi_entry =
                    is_contract && matches!(member.kind, ClassMemberKind::Method(_));
                check_genus_member_annotations(
                    &member.annotations,
                    interner,
                    errors,
                    public_is_abi_entry,
                );
                if let ClassMemberKind::Method(method) = &member.kind {
                    check_genus_member_annotations(
                        &method.annotations,
                        interner,
                        errors,
                        public_is_abi_entry,
                    );
                }
            }
        }
        StmtKind::Interface(iface) => {
            for method in &iface.methods {
                push_protecta_diagnostics(&method.annotations, interner, errors);
            }
        }
        _ => {}
    }
}

/// Scan top-level parsed declarations and their immediate member annotations.
///
/// `interner` must own all symbols in `program`. Does not recurse into bodies,
/// rewrite markers, or set visibility side tables. `Ok(())` means this scan found
/// nothing; it does not certify export visibility or member access.
///
/// # Errors
///
/// Returns a nonempty list of `SemanticError` findings for reserved `@ protecta`,
/// conflicting tiers on one checked annotation list, and redundant member
/// `@ publica`. The last is a warning, so `Err` does not necessarily mean semantic
/// failure. All visited lists are scanned; repeated same-tier markers are silent.
/// Interface methods are checked only for the reserved marker, and public methods
/// on contract classes do not receive the redundancy warning.
///
/// # Panics
///
/// Panics if annotation inspection reaches a symbol outside `interner`. Supplying another
/// interner with in-range handles can silently select different marker names instead.
pub fn check(program: &Program, interner: &Interner) -> Result<(), Vec<SemanticError>> {
    let mut errors = Vec::new();
    for stmt in &program.statements {
        check_stmt(stmt, interner, &mut errors);
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
