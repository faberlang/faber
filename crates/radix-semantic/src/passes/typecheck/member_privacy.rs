//! Genus member visibility checks at reads, writes, calls, and construction.
//!
//! Collection supplies field/method visibility tables, and imported declaration
//! metadata supplies `other_module_structs` and `cross_package_structs`.
//! `@ privata` is module-scoped: accessible within the defining file (the
//! genus's own methods, same-file functions, and co-located `+++ faber test`
//! sections) and hidden from every other module. `@ interna` is package-scoped:
//! accessible within the defining package and hidden across packages. Unmarked
//! members are public.
//!
//! Construction literals `Genus { ... }` and updates `Genus { ... } from source`
//! (and structural `record ↦ Genus` conversions) require every instance field
//! of `Genus` to be visible at the site; static `const` members are excluded.
//!
//! Access and call checking pass resolved receiver types and member symbols from
//! the same arena/interner. Union accesses check each declared member; overlapping
//! union writes additionally require equal declared visibility. Missing members
//! are skipped here, leaving existence and type compatibility to `access.rs`,
//! `call.rs`, and `aggregate.rs`.
//!
//! Denials append `MemberInaccessible` diagnostics without rewriting HIR or
//! declarations. The checks return no admission token: access/call checking keeps
//! its computed type for recovery, and the accumulated errors prevent success.
//! Union expansion may intern variant types, and type resolution may compress
//! substitutions.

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
    /// Construct a genus value via `Genus { ... }` or `Genus { ... } from source`.
    Construct,
}

/// Select the internal/private denial diagnostic for the operation.
///
/// Called only after reachability fails; public visibility uses the private
/// fallback arm but cannot be denied by `member_reachable`.
fn denied_diagnostic_id(
    visibility: MemberVisibility,
    access: MemberAccess,
) -> radix_diagnostics::DiagnosticId {
    match (visibility, access) {
        (MemberVisibility::Internal, MemberAccess::Read) => {
            radix_diagnostics::DiagnosticId::MemberInternalRead
        }
        (MemberVisibility::Internal, MemberAccess::Write) => {
            radix_diagnostics::DiagnosticId::MemberInternalWrite
        }
        (MemberVisibility::Internal, MemberAccess::Call) => {
            radix_diagnostics::DiagnosticId::MemberInternalCall
        }
        (MemberVisibility::Internal, MemberAccess::Construct) => {
            radix_diagnostics::DiagnosticId::MemberInternalConstruct
        }
        (_, MemberAccess::Read) => radix_diagnostics::DiagnosticId::MemberPrivateRead,
        (_, MemberAccess::Write) => radix_diagnostics::DiagnosticId::MemberPrivateWrite,
        (_, MemberAccess::Call) => radix_diagnostics::DiagnosticId::MemberPrivateCall,
        (_, MemberAccess::Construct) => radix_diagnostics::DiagnosticId::MemberPrivateConstruct,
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
        self.interner.map_or(MemberVisibility::Public, |interner| {
            hir_member_visibility(annotations, interner)
        })
    }

    /// Apply module provenance for private access and package provenance for internal access.
    ///
    /// Local structs and structs self-imported by a co-located `+++ faber test`
    /// section are absent from `other_module_structs`, so `@ privata` admits
    /// the whole defining module. An owner absent from `cross_package_structs`
    /// is treated as same-package, so imported provenance must be collected
    /// before access checks.
    pub(super) fn member_reachable(&self, owner: DefId, visibility: MemberVisibility) -> bool {
        match visibility {
            MemberVisibility::Public => true,
            MemberVisibility::Private => !self.imports.other_module_structs.contains(&owner),
            MemberVisibility::Internal => !self.imports.cross_package_structs.contains(&owner),
        }
    }

    /// Require every instance field of `owner` to be visible at a construction or `from` site.
    ///
    /// Both `Genus { ... }` and `Genus { ... } from source` are legal only where
    /// every instance field of `Genus` is visible; static `const` members are
    /// excluded because they are type-level constants, not per-instance state.
    /// Checks fields in declaration order (`struct_field_order`) and reports the
    /// first unreachable field with `MemberAccess::Construct`.
    pub(super) fn check_struct_construction_visibility(
        &mut self,
        owner: DefId,
        span: radix_lexer::Span,
    ) -> bool {
        let field_order: Vec<Symbol> =
            if let Some(order) = self.nominals.struct_field_order.get(&owner) {
                order.clone()
            } else if let Some(info) = self.nominals.structs.get(&owner) {
                let mut names: Vec<Symbol> = info
                    .fields
                    .iter()
                    .filter(|(_, field)| field.modifier != Some(radix_syntax::FieldModifier::Const))
                    .map(|(&name, _)| name)
                    .collect();
                names.sort_by(|left, right| {
                    self.member_display_name(*left)
                        .cmp(&self.member_display_name(*right))
                });
                names
            } else {
                return true;
            };
        for name in field_order {
            let Some(visibility) = self
                .nominals
                .structs
                .get(&owner)
                .and_then(|info| info.fields.get(&name))
                .map(|field| field.visibility)
            else {
                continue;
            };
            if !self.member_reachable(owner, visibility) {
                self.check_member_visibility(
                    owner,
                    name,
                    visibility,
                    MemberAccess::Construct,
                    span,
                );
                return false;
            }
        }
        true
    }

    /// Enforce field visibility on structural `record ↦ Genus` and `Genus ↦ record` conversions.
    ///
    /// Constructing a genus from a record requires every instance field to be
    /// visible (`MemberAccess::Construct`); projecting a genus to a record
    /// reads every instance field (`MemberAccess::Read`).
    pub(super) fn check_record_genus_conversion_visibility(
        &mut self,
        source_ty: TypeId,
        target_ty: TypeId,
        span: radix_lexer::Span,
    ) {
        let source = self.resolve_inferred_type(source_ty);
        let target = self.resolve_inferred_type(target_ty);
        match (
            self.types.get(source).clone(),
            self.types.get(target).clone(),
        ) {
            (Type::Record(_), Type::Struct(owner)) => {
                self.check_struct_construction_visibility(owner, span);
            }
            (Type::Struct(owner), Type::Record(_)) => {
                let order = self
                    .nominals
                    .struct_field_order
                    .get(&owner)
                    .cloned()
                    .unwrap_or_default();
                for name in order {
                    if let Some(visibility) = self
                        .nominals
                        .structs
                        .get(&owner)
                        .and_then(|info| info.fields.get(&name))
                        .map(|field| field.visibility)
                        && !self.member_reachable(owner, visibility)
                    {
                        self.check_member_visibility(
                            owner,
                            name,
                            visibility,
                            MemberAccess::Read,
                            span,
                        );
                        break;
                    }
                }
            }
            _ => {}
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
        let error = SemanticError::from_id(
            denied_diagnostic_id(visibility, access),
            SemanticErrorKind::MemberInaccessible,
            span,
        )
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
        let field = self.nominals.structs.get(&struct_def)?.fields.get(&name)?;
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
            let Some(info) = self.nominals.structs.get(&owner) else {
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
        let error = SemanticError::from_id(
            radix_diagnostics::DiagnosticId::UnionMemberVisibilityDiffers,
            SemanticErrorKind::MemberInaccessible,
            span,
        )
        .with_arg("member", self.member_display_name(name))
        .with_arg("detail", detail);
        self.errors.push(error);
    }
}
