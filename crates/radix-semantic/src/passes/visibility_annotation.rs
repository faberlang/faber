//! Visibility marker validation and tier extraction for file namespaces and members.
//!
//! Reads parsed declarations and their matching interner; extraction helpers also accept
//! canonical annotation families produced by HIR lowering. Top-level declarations default to
//! module-private, while `genus` members default to public. No helper changes annotations or
//! installs visibility facts: callers copy the extracted tier into their own declaration tables.
//!
//! Validation diagnoses conflicting tiers and reserved `@ protecta`. Ordinary member `@ publica`
//! is redundant, except on methods of a class marked with the `contract` annotation family,
//! where explicit public visibility selects ABI entries. That class profile is separate from
//! interface roles named by `@ radix contract` in `radix_contract`.
//!
//! This is an AST scan, not an export resolver or access checker. Export surfaces are built
//! in `radix-module`'s `program::export_surface` and consumed by package analysis in
//! `radix-program`. Access enforcement lives in `passes::typecheck::member_privacy`.
//! Extraction's first-match behavior is recovery, not conflict resolution: it neither rejects
//! conflicting input nor validates braced/statement payloads beyond their family names.
//!
//! `check` scans top-level statements and immediate declaration/member annotation lists, not
//! bodies. It returns all findings, including warnings, without I/O or shared-state mutation.
//! The semantic coordinator in `lib.rs` invokes it after typechecking under the lint gate;
//! diagnostic severity, not `Err` alone, decides failure. Skipping that gate does not skip
//! extraction or access enforcement. Invalid interner handles can panic as internal misuse.

use crate::{SemanticError, SemanticErrorKind, WarningKind};
use radix_lexer::{Interner, Span};
use radix_syntax::{
    Annotation, AnnotationFamily, AnnotationKind, ClassMemberKind, MemberVisibility, Program, Stmt,
    StmtKind,
};

/// Stable issue argument for the redundant-public-member warning, independent of rendering.
/// Canonical visibility marker recognized by the file-namespace model.
///
/// The same markers describe declarations and members, but defaults and access
/// policy differ. A tier alone is not proof that a consumer may import a name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisibilityTier {
    /// `@ publica`: public export tier; also the default for unmarked members.
    Public,
    /// `@ interna`: package-internal export or member tier.
    Internal,
    /// `@ privata`: module-private for declarations, owner-private for members.
    /// Unmarked top-level declarations use this tier, unlike unmarked members.
    Private,
}

/// Catch the dedicated syntax kind and preserved token forms of the reserved marker.
fn is_protecta(annotation: &Annotation, interner: &Interner) -> bool {
    matches!(annotation.kind, AnnotationKind::Protected)
        || radix_syntax::annotation_has_protecta(annotation, interner)
}

/// Recognize canonical family names; unknown or noncanonical strings have no tier.
fn tier_for_name(name: &str) -> Option<VisibilityTier> {
    match AnnotationFamily::from_canonical_name(name)? {
        AnnotationFamily::Public => Some(VisibilityTier::Public),
        AnnotationFamily::Internal => Some(VisibilityTier::Internal),
        AnnotationFamily::Private => Some(VisibilityTier::Private),
        _ => None,
    }
}

/// Resolve a visibility annotation to its tier. Handles keyword forms
/// (`@ publica` under the Latin surface, `@ public` under reader aliases) and
/// the canonical braced/statement names preserved in the AST. `interner` must
/// own their symbols; unrelated annotation kinds and names return `None`.
fn visibility_tier(annotation: &Annotation, interner: &Interner) -> Option<VisibilityTier> {
    match &annotation.kind {
        AnnotationKind::Public => Some(VisibilityTier::Public),
        AnnotationKind::Internal => Some(VisibilityTier::Internal),
        AnnotationKind::Private => Some(VisibilityTier::Private),
        AnnotationKind::Braced(braced) => tier_for_name(interner.resolve(braced.name.name)),
        AnnotationKind::Statement(stmt) => tier_for_name(interner.resolve(stmt.name.name)),
        _ => None,
    }
}

/// Keep diagnostic arguments canonical rather than dependent on the reader locale.
fn tier_spelling(tier: VisibilityTier) -> String {
    match tier {
        VisibilityTier::Public => AnnotationFamily::Public.at_label(),
        VisibilityTier::Internal => AnnotationFamily::Internal.at_label(),
        VisibilityTier::Private => AnnotationFamily::Private.at_label(),
    }
}

/// Return the first explicit public or package-internal marker on a statement.
///
/// Only `stmt.annotations` are inspected, using their matching interner. `None`
/// means there is no export marker: unmarked and explicitly private declarations
/// are both module-private. This does not inspect declaration kind or resolve
/// imports. On conflicting input it skips private markers and selects the first
/// export marker; [`check`] must diagnose that conflict separately. In particular, this
/// helper never returns `Some(VisibilityTier::Private)`; callers wanting an effective tier
/// must supply the module-private default themselves.
///
/// # Panics
///
/// Panics if an inspected braced/statement family symbol is outside `interner`.
#[must_use]
pub fn statement_export_tier(stmt: &Stmt, interner: &Interner) -> Option<VisibilityTier> {
    stmt.annotations.iter().find_map(|annotation| {
        let tier = visibility_tier(annotation, interner)?;
        (tier != VisibilityTier::Private).then_some(tier)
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
        .any(|annotation| visibility_tier(annotation, interner) == Some(VisibilityTier::Private))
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
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::ProtectedReserved,
                    SemanticErrorKind::AnnotationInvalid,
                    annotation.span,
                )
                .with_arg("annotation", AnnotationFamily::Protected.at_label())
                .with_arg(
                    AnnotationFamily::Public.canonical_name(),
                    AnnotationFamily::Public.at_label(),
                )
                .with_arg(
                    AnnotationFamily::Private.canonical_name(),
                    AnnotationFamily::Private.at_label(),
                ),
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
            SemanticError::from_id(
                radix_diagnostics::DiagnosticId::ConflictingVisibility,
                SemanticErrorKind::ConflictingVisibility,
                span,
            )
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
        if visibility_tier(annotation, interner) == Some(VisibilityTier::Public) {
            errors.push(
                SemanticError::from_id(
                    radix_diagnostics::DiagnosticId::RedundantMemberPublic,
                    SemanticErrorKind::Warning(WarningKind::RedundantMemberVisibility),
                    annotation.span,
                )
                .with_arg("annotation", tier_spelling(VisibilityTier::Public)),
            );
        }
    }
}

/// Translate a parsed tier to the member access model without applying defaults.
fn member_visibility_for_tier(tier: VisibilityTier) -> MemberVisibility {
    match tier {
        VisibilityTier::Public => MemberVisibility::Public,
        VisibilityTier::Internal => MemberVisibility::Internal,
        VisibilityTier::Private => MemberVisibility::Private,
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
        .map_or(MemberVisibility::Public, member_visibility_for_tier)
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
        .map_or(MemberVisibility::Public, member_visibility_for_tier)
}

/// Return the first explicit public or package-internal marker on an HIR item.
#[must_use]
pub fn hir_item_export_tier(
    annotations: &[radix_hir::HirAnnotation],
    interner: &Interner,
) -> Option<VisibilityTier> {
    annotations.iter().find_map(|annotation| {
        let tier = tier_for_name(interner.resolve(annotation.family))?;
        (tier != VisibilityTier::Private).then_some(tier)
    })
}

/// Canonical annotation spelling of a member visibility, for diagnostic arguments.
///
/// Returns a canonical label including `@ `; this does not render a localized message.
#[must_use]
pub fn member_visibility_spelling(visibility: MemberVisibility) -> String {
    match visibility {
        MemberVisibility::Public => tier_spelling(VisibilityTier::Public),
        MemberVisibility::Internal => tier_spelling(VisibilityTier::Internal),
        MemberVisibility::Private => tier_spelling(VisibilityTier::Private),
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
/// `interner` must own all symbols in `program`. Does not recurse into bodies, rewrite markers,
/// or set visibility side tables. `Ok(())` means this scan found nothing; it does not certify
/// export visibility or member access. Declaration and member lists are independent: markers
/// attached to different lists on one method are not merged for conflict checking. Findings
/// follow statement/member traversal order, with reserved
/// markers reported before a list's conflict and redundancy findings.
///
/// # Errors
///
/// Returns a nonempty list of `SemanticError` findings for reserved `@ protecta`,
/// conflicting tiers on one checked annotation list, and redundant member
/// `@ publica`. The last is a warning, so `Err` does not necessarily mean semantic
/// failure. All visited lists are scanned. Repeated same-tier markers do not conflict,
/// but each ordinary member `@ publica` still contributes its own redundancy warning.
/// Interface methods are checked only for the reserved marker, and public methods
/// on classes recognized by `evm_contract::is_contract_annotation` do not receive that warning;
/// this exemption does not itself validate the class profile's payload or target.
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
