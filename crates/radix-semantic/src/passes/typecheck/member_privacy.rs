//! Genus member visibility checks at reads, writes, and calls.
//!
//! Collection supplies field/method visibility tables, and imported declaration
//! metadata supplies `cross_package_structs`. `item.rs` sets `current_member_owner`
//! around a genus's methods and field defaults: private access requires that
//! exact owner, even for another instance. Internal access instead requires that
//! the owner is not marked cross-package. Unmarked members are public.
//!
//! Access and call checking pass resolved receiver types and member symbols from
//! the same arena/interner. Union accesses check each declared member; overlapping
//! union writes additionally require equal declared visibility. Missing members
//! are skipped here, leaving existence and type compatibility to `access.rs` and
//! `call.rs`. Construction literals use separate rules in `aggregate.rs`: setting
//! or copying private fields during construction is not an access checked here.
//!
//! Denials append `MemberInaccessible` diagnostics without rewriting HIR or
//! declarations. The checks return no admission token: access/call checking keeps
//! its computed type for recovery, and the accumulated errors prevent success.
//! Union expansion may intern variant types, and type resolution may compress
//! substitutions. No files, processes, or runtime checks are involved.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use crate::passes::visibility_annotation::{hir_member_visibility, member_visibility_spelling};
use radix_syntax::MemberVisibility;

/// Access operation used to choose the diagnostic for an unreachable member.
///
/// This does not encode mutability or existence: callers check those separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MemberAccess {
    /// Observe a field, including a callable field used as a callee.
    Read,
    /// Store through a field after construction.
    Write,
    /// Invoke a declared method, not a function-valued field (which uses `Read`).
    Call,
}

/// Issue for an overlapping union write whose declarations disagree on visibility.
const ISSUE_UNION_MEMBER_VISIBILITY_DIFFERS: &str = "union_member_visibility_differs";

/// Select the internal/private denial issue for the operation.
///
/// Called only after reachability fails; public visibility uses the private
/// fallback arm but cannot be denied by `member_reachable`.
fn denied_issue(visibility: MemberVisibility, access: MemberAccess) -> &'static str {
    match (visibility, access) {
        (MemberVisibility::Interna, MemberAccess::Read) => "member_interna_read",
        (MemberVisibility::Interna, MemberAccess::Write) => "member_interna_write",
        (MemberVisibility::Interna, MemberAccess::Call) => "member_interna_call",
        (_, MemberAccess::Read) => "member_private_read",
        (_, MemberAccess::Write) => "member_private_write",
        (_, MemberAccess::Call) => "member_private_call",
    }
}

impl TypeChecker<'_> {
    /// Interpret local member annotations using the visibility annotation pass's rules.
    ///
    /// Returns public visibility without an interner. Annotation validation is
    /// separate; this helper does not report malformed or conflicting annotations.
    pub(super) fn hir_member_visibility(
        &self,
        annotations: &[radix_hir::HirAnnotation],
    ) -> MemberVisibility {
        self.interner.map_or(MemberVisibility::Publica, |interner| {
            hir_member_visibility(annotations, interner)
        })
    }

    /// Apply owner identity for private access and import provenance for internal access.
    ///
    /// `current_member_owner == None` grants no private access. An owner absent
    /// from `cross_package_structs` is treated as same-package, so imported
    /// provenance must be collected before access checks. Same-owner comparison
    /// uses the nominal declaration ID, not the receiver expression or its generic
    /// arguments; another instance of the same genus has the same private boundary.
    fn member_reachable(&self, owner: DefId, visibility: MemberVisibility) -> bool {
        match visibility {
            MemberVisibility::Publica => true,
            MemberVisibility::Privata => self.current_member_owner == Some(owner),
            MemberVisibility::Interna => !self.cross_package_structs.contains(&owner),
        }
    }

    /// Recover the owner's diagnostic name, or an empty string without resolver/interner data.
    fn nominal_display_name(&self, def_id: DefId) -> String {
        self.resolver
            .get_symbol(def_id)
            .and_then(|symbol| {
                self.interner
                    .map(|interner| interner.resolve(symbol.name).to_owned())
            })
            .unwrap_or_default()
    }

    /// Append a denial diagnostic if the supplied declaration is unreachable here.
    ///
    /// The caller must provide the actual declaring `owner` and its visibility;
    /// this helper does not look up or validate the member. Successful access has
    /// no effect. A denial names the member and owner and uses `access` to select
    /// the issue, while traversal continues. It neither tests nor grants write
    /// permission: field modifiers and receiver access markers are checked by
    /// the access/call paths independently of visibility.
    pub(super) fn check_member_visibility(
        &mut self,
        owner: DefId,
        name: Symbol,
        visibility: MemberVisibility,
        access: MemberAccess,
        span: radix_lexer::Span,
    ) {
        if self.member_reachable(owner, visibility) {
            return;
        }
        let error = SemanticError::structured(SemanticErrorKind::MemberInaccessible, span)
            .with_arg("issue", denied_issue(visibility, access))
            .with_arg("member", self.member_display_name(name))
            .with_arg("owner", self.nominal_display_name(owner));
        self.errors.push(error);
    }

    /// Return the declaring genus and field visibility without checking reachability.
    ///
    /// Uses ordinary struct extraction (aliases, references, applied bases, but
    /// not options). `None` means a non-struct receiver or missing struct/field
    /// metadata, not a visibility denial. No diagnostic is emitted.
    pub(super) fn struct_field_visibility(
        &self,
        ty: TypeId,
        name: Symbol,
    ) -> Option<(DefId, MemberVisibility)> {
        let struct_def = self.struct_def_from_type(ty)?;
        let field = self.structs.get(&struct_def)?.fields.get(&name)?;
        Some((struct_def, field.visibility))
    }

    /// Check reachability for every declared field reached by this receiver type.
    ///
    /// Expands unions, options, and enum variants through `union_members_of`, or
    /// checks the original receiver when expansion is unavailable. Missing fields
    /// are ignored here. Multiple unreachable declarations can each emit an error;
    /// no successful arm suppresses another arm's denial.
    pub(super) fn check_field_visibility(
        &mut self,
        object_ty: TypeId,
        name: Symbol,
        access: MemberAccess,
        span: radix_lexer::Span,
    ) {
        let receivers = self
            .union_members_of(object_ty)
            .unwrap_or_else(|| vec![object_ty]);
        for receiver in receivers {
            if let Some((owner, visibility)) = self.struct_field_visibility(receiver, name) {
                self.check_member_visibility(owner, name, visibility, access, span);
            }
        }
    }

    /// Check each nominal method declaration reached by a receiver or its union members.
    ///
    /// Non-struct receivers and absent methods are skipped; this does not check
    /// interface or intrinsic visibility. A declared method with no visibility
    /// entry defaults to public. Denials use the call operation and accumulate.
    pub(super) fn check_method_visibility(
        &mut self,
        receiver_ty: TypeId,
        name: Symbol,
        span: radix_lexer::Span,
    ) {
        let receivers = self
            .union_members_of(receiver_ty)
            .unwrap_or_else(|| vec![receiver_ty]);
        for receiver in receivers {
            let Some(owner) = self.struct_def_from_type(receiver) else {
                continue;
            };
            let Some(info) = self.structs.get(&owner) else {
                continue;
            };
            if !info.methods.contains_key(&name) {
                continue;
            }
            let visibility = info
                .method_visibility
                .get(&name)
                .copied()
                .unwrap_or_default();
            self.check_member_visibility(owner, name, visibility, MemberAccess::Call, span);
        }
    }

    /// Require one declared visibility across all union members that contain the field.
    ///
    /// `members` is the caller's constituent list, not a receiver to expand here.
    /// Zero or one matching declaration succeeds, as do equal visibilities. On
    /// disagreement, append one diagnostic listing each declaration in input
    /// order. This compares visibility only: each arm's actual reachability,
    /// field existence, and writable type remain separate checks.
    pub(super) fn check_union_write_visibility(
        &mut self,
        members: &[TypeId],
        name: Symbol,
        span: radix_lexer::Span,
    ) {
        // Retain every declaring arm for a complete diagnostic. Reachability of
        // one arm cannot choose a visibility tier for a write through the overlap.
        let declared: Vec<(TypeId, MemberVisibility)> = members
            .iter()
            .filter_map(|member| {
                self.struct_field_visibility(*member, name)
                    .map(|(_, visibility)| (*member, visibility))
            })
            .collect();
        let Some(&(_, first)) = declared.first() else {
            return;
        };
        if declared.iter().all(|(_, visibility)| *visibility == first) {
            return;
        }
        let detail = declared
            .iter()
            .map(|(member, visibility)| {
                format!(
                    "`{}` in {}",
                    member_visibility_spelling(*visibility),
                    self.display_union_constituent(*member)
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let error = SemanticError::structured(SemanticErrorKind::MemberInaccessible, span)
            .with_arg("issue", ISSUE_UNION_MEMBER_VISIBILITY_DIFFERS)
            .with_arg("member", self.member_display_name(name))
            .with_arg("detail", detail);
        self.errors.push(error);
    }
}
