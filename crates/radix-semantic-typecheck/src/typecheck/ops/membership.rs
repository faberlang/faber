//! Range, collection, and point-in-space membership (`∈`/`∉` and `∋`/`∌`).
//!
//! `expr.rs` intercepts membership binary operators and delegates forward `∈`/`∉` to
//! `check_membership` and reverse `∋`/`∌` to `check_reverse_membership` before calling
//! `check_binary`. Forward membership resolves whether the right operand is an
//! `intervallum` (rewriting to `InRange`/`NotInRange`), a space, or a collection (rewriting to
//! `Between`/`NotBetween`). Reverse membership preserves `Contains`/`NotContains` and written
//! operand order (carrier on the left, member on the right), reuses the same space, range, and
//! collection checks, and supports symmetric literal substring containment over text carriers
//! (`string`, `ascii`, `string[N]`, `ascii[N]`) matching `text.contains(needle)`.

use crate::passes::typecheck::TypeChecker;
use crate::{NumericWidth, Primitive, SemanticErrorKind, Type, TypeId};
use radix_hir::{DefId, HirBinOp, HirExpression, HirId};
use radix_lexer::Span;
use radix_types::AbsenceAwarePredicate;

impl TypeChecker<'_> {
    /// Typecheck reverse membership (`∋`/`∌`) from the left operand's static carrier.
    ///
    /// Both operands are checked in written order (preserving space-source handling
    /// on the left carrier) without rewriting the operator or swapping operands.
    /// Non-text carriers mirror forward `∈`/`∉`: nominal/dependent spaces, ranges,
    /// lists (including bounded/ranged), sets, maps, ledgers, and text carriers
    /// (`string`, `ascii`, `string[N]`, `ascii[N]`) via literal substring containment.
    pub(in crate::typecheck) fn check_reverse_membership(
        &mut self,
        expr_id: HirId,
        _op: HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
        _span: Span,
    ) -> TypeId {
        self.types.absence_aware_predicates.remove(&expr_id.0);
        let lhs_ty = if let Some(space_ty) = self.space_iteration_source_type(lhs) {
            lhs.ty = Some(space_ty);
            space_ty
        } else if self.is_bound_family_call_expr(lhs) {
            self.with_bound_space_source(|tc| tc.check_expr(lhs))
        } else {
            self.check_expr(lhs)
        };
        let rhs_ty = self.check_expr(rhs);
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        let lhs_payload = self.peeled_value_carrier(lhs_ty);
        let rhs_payload = self.peeled_value_carrier(rhs_ty);
        if let Type::Space(space_def) = self.types.get(lhs_payload).clone() {
            self.check_space_membership(space_def, lhs.span, rhs_payload, rhs.span);
            return self.bool_type();
        }
        if let Some(bound) = self.intervallum_bound_type(lhs_ty) {
            self.check_range_membership_operand(rhs_ty, bound, rhs.span);
            return self.bool_type();
        }
        let carrier_ty = match self.absence_aware_field_predicate_inner(lhs, lhs_ty) {
            Some(inner) => {
                self.types.absence_aware_predicates.insert(
                    expr_id.0,
                    AbsenceAwarePredicate {
                        lhs: true,
                        rhs: false,
                    },
                );
                inner
            }
            None => lhs_ty,
        };
        self.check_membership_carrier(rhs, carrier_ty, rhs.span, lhs.span);
        self.bool_type()
    }

    /// Resolve `∈`/`∉` from the right operand's static carrier.
    ///
    /// The caller supplies a membership operator and mutable resolved-HIR operands.
    /// Both operands are checked first. An `intervallum` selects `InRange`/`NotInRange`
    /// and uses range admission; other carriers select `Between`/`NotBetween` and use
    /// `check_membership_rhs`. Negation is preserved even when rechecking a node whose
    /// operator was already resolved. This prevents lowering from having to guess
    /// whether membership means range or collection containment.
    /// Returns `bivalens` after a normal admission, including after operand
    /// diagnostics; a bottom operand yields that never type instead, matching other
    /// eager comparisons, while still rewriting the membership operator for the
    /// unreachable edge. The four membership variants are the caller's precondition,
    /// not checked here: another operator would also be overwritten as non-negated
    /// membership.
    ///
    /// # Errors
    ///
    /// Range-bound or collection/key incompatibility is reported through diagnostics,
    /// not the result type. The operator remains rewritten even after a rejection.
    pub(in crate::typecheck) fn check_membership(
        &mut self,
        expr_id: HirId,
        op: &mut HirBinOp,
        lhs: &mut HirExpression,
        rhs: &mut HirExpression,
    ) -> TypeId {
        self.types.absence_aware_predicates.remove(&expr_id.0);
        let negated = matches!(*op, HirBinOp::NotBetween | HirBinOp::NotInRange);
        let lhs_ty = self.check_expr(lhs);
        let rhs_ty = if let Some(space_ty) = self.space_iteration_source_type(rhs) {
            rhs.ty = Some(space_ty);
            space_ty
        } else if self.is_bound_family_call_expr(rhs) {
            self.with_bound_space_source(|tc| tc.check_expr(rhs))
        } else {
            self.check_expr(rhs)
        };
        let range_bound = self.intervallum_bound_type(rhs_ty);
        if range_bound.is_some() {
            *op = if negated {
                HirBinOp::NotInRange
            } else {
                HirBinOp::InRange
            };
        } else {
            *op = if negated {
                HirBinOp::NotBetween
            } else {
                HirBinOp::Between
            };
        }
        if let Some(bottom) = self.eager_bottom(lhs_ty, rhs_ty) {
            return bottom;
        }
        let lhs_payload = self.peeled_value_carrier(lhs_ty);
        let rhs_payload = self.peeled_value_carrier(rhs_ty);
        if let Type::Space(space_def) = self.types.get(rhs_payload).clone() {
            self.check_space_membership(space_def, rhs.span, lhs_payload, lhs.span);
            return self.bool_type();
        }
        if let Some(bound) = range_bound {
            self.check_range_membership_operand(lhs_ty, bound, lhs.span);
        } else {
            let carrier_ty = match self.absence_aware_field_predicate_inner(rhs, rhs_ty) {
                Some(inner) => {
                    self.types.absence_aware_predicates.insert(
                        expr_id.0,
                        AbsenceAwarePredicate {
                            lhs: false,
                            rhs: true,
                        },
                    );
                    inner
                }
                None => rhs_ty,
            };
            self.check_membership_rhs(lhs, carrier_ty, lhs.span, rhs.span);
        }
        self.bool_type()
    }

    /// Check point-in-space membership compatibility for both `p ∈ S` and `S ∋ p`.
    fn check_space_membership(
        &mut self,
        space_def: DefId,
        space_span: Span,
        point_payload: TypeId,
        point_span: Span,
    ) {
        if !self.check_dependent_space_host_admission(space_def, space_span) {
            return;
        }
        let compatible = match self.types.get(point_payload).clone() {
            Type::Point(source) => {
                if let Some(target_domain) = self.types.space_domain(space_def).cloned() {
                    self.types
                        .resolve_space_ref_domain_readonly(&source)
                        .ok()
                        .flatten()
                        .is_some_and(|source_domain| {
                            source_domain
                                .set_operation(
                                    &target_domain,
                                    radix_syntax::SpaceBinOp::Intersection,
                                    self.types,
                                )
                                .is_ok()
                        })
                } else if let Some((_, target_axes)) = self.space_axis_summary(space_def) {
                    let source_axes = self
                        .types
                        .resolve_space_ref_domain_readonly(&source)
                        .ok()
                        .flatten()
                        .map(|dom| {
                            dom.axes
                                .into_iter()
                                .map(|a| (a.name, a.ty))
                                .collect::<Vec<_>>()
                        })
                        .or_else(|| match &source {
                            radix_types::SpaceRef::Named(src_def) => {
                                self.space_axis_summary(*src_def).map(|(_, axes)| axes)
                            }
                            radix_types::SpaceRef::Apply { base, .. } => match base.as_ref() {
                                radix_types::SpaceRef::Named(src_def) => {
                                    self.space_axis_summary(*src_def).map(|(_, axes)| axes)
                                }
                                _ => None,
                            },
                            _ => None,
                        });
                    source_axes.is_some_and(|src_axes| {
                        src_axes.len() == target_axes.len()
                            && src_axes
                                .iter()
                                .zip(&target_axes)
                                .all(|((sn, st), (tn, tt))| sn == tn && self.types.equals(*st, *tt))
                    })
                } else {
                    false
                }
            }
            _ => false,
        };
        if !compatible {
            self.error_id(
                SemanticErrorKind::TypeMismatch,
                radix_diagnostics::DiagnosticId::SpaceSetIncompatible,
                point_span,
            );
        }
    }

    /// Validate collection membership against a known element or key type.
    ///
    /// IDs and spans belong to this analysis. After resolving aliases/substitutions
    /// and peeling an access marker, lists (including bounded/ranged forms), sets,
    /// maps, and ledgers are admitted. Maps and ledgers test keys, not values. Both
    /// the left operand and element/key slot have at most one access marker peeled
    /// (`unify_carrier_assign`) and their payloads are assignment-unified, diagnosed
    /// at the left span on mismatch.
    ///
    /// Probe the right carrier or its immediate element/key before unification so a
    /// left operand cannot supply the missing type of an empty collection. Inference,
    /// union, and marker holes are diagnosed as unresolved; an outer error type also
    /// counts as unresolved, but an error element/key is left to earlier diagnostics.
    /// This probe is not a recursive search for holes in nested types.
    ///
    /// A checked integer member narrower than an integer element/key is retyped to the
    /// slot before unification (`widen_narrow_integer_member`), so the member HIR leaves
    /// this analysis at the collection's carrier.
    ///
    /// # Errors
    ///
    /// Text carriers (bounded or not) validate the probe against `textus` and diagnose
    /// mismatches with `membership_operand_type_mismatch`; other unsupported carriers use
    /// `membership_requires_collection`. Unresolved probed types use
    /// `membership_operand_unresolved`. Right-side rejections append a `TypeMismatch`
    /// issue at `rhs_span` with the original right type as `found`; element/key/probe
    /// unification diagnoses at `lhs_span`. No success flag is returned; apart from the
    /// narrowed-integer widening, no source expression is rewritten by this helper.
    pub(in crate::typecheck) fn check_membership_rhs(
        &mut self,
        lhs: &mut HirExpression,
        rhs_ty: TypeId,
        lhs_span: Span,
        rhs_span: Span,
    ) {
        self.check_membership_carrier(lhs, rhs_ty, lhs_span, rhs_span);
    }

    /// Shared carrier validation for forward (`∈`/`∉`) and reverse (`∋`/`∌`).
    fn check_membership_carrier(
        &mut self,
        member: &mut HirExpression,
        carrier_ty: TypeId,
        member_span: Span,
        carrier_span: Span,
    ) {
        let member_ty = member.ty.unwrap_or(self.error_type);
        let (_, payload) = self
            .types
            .peel_access_marker(self.resolve_inferred_type(carrier_ty));
        let payload = self.resolve_inferred_type(payload);
        let shape = self.types.get(payload).clone();
        let probed = match &shape {
            Type::Array(elem)
            | Type::Set(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some(*elem),
            Type::Map(key, _) | Type::Ledger(key, _) => Some(*key),
            _ => None,
        };
        let unresolved = match probed {
            // The unresolved probe must precede unification: the candidate element
            // must not infer the collection's missing element/key type from membership.
            Some(probed) => self.is_unresolved_membership_type(probed, false),
            None => self.is_unresolved_membership_type(payload, true),
        };
        if unresolved {
            self.reject_membership_operand(
                radix_diagnostics::DiagnosticId::MembershipOperandUnresolved,
                carrier_ty,
                carrier_span,
            );
            return;
        }
        match shape {
            Type::Array(elem)
            | Type::Set(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => {
                let member_ty = self.widen_narrow_integer_member(member, member_ty, elem);
                self.unify_carrier_assign(
                    member_ty,
                    elem,
                    member_span,
                    radix_diagnostics::DiagnosticId::MembershipOperandTypeMismatch,
                );
            }
            Type::Map(key, _) | Type::Ledger(key, _) => {
                let member_ty = self.widen_narrow_integer_member(member, member_ty, key);
                self.unify_carrier_assign(
                    member_ty,
                    key,
                    member_span,
                    radix_diagnostics::DiagnosticId::MembershipOperandTypeMismatch,
                );
            }
            Type::Primitive(Primitive::String | Primitive::Ascii)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. } => {
                // Symmetric literal substring containment matches `text.contains(needle)`.
                let text_ty = self.text_type();
                self.unify_carrier_assign(
                    member_ty,
                    text_ty,
                    member_span,
                    radix_diagnostics::DiagnosticId::MembershipOperandTypeMismatch,
                );
            }
            _ => self.reject_membership_operand(
                radix_diagnostics::DiagnosticId::MembershipRequiresCollection,
                carrier_ty,
                carrier_span,
            ),
        }
    }

    /// Retype a narrowed integer member to the collection's integer element or key slot.
    ///
    /// The range rule types integer expressions such as `seed % 400009` at their smallest
    /// width, while a collection's membership call is built at the element carrier, so a
    /// plain same-family integer member narrower than an integer slot is retyped to the
    /// slot when the widening is lossless. Assignment already admits that pair, and the
    /// member HIR then carries the slot type, so lowering and every backend read the
    /// carrier the collection stores. Float and decimal slots, policy-family members,
    /// and non-lossless crossings keep the authored type and are diagnosed by the
    /// unification below. Sets the member's checked type to the slot and returns the
    /// type to unify: the slot when retyped, otherwise the supplied `lhs_ty`.
    fn widen_narrow_integer_member(
        &mut self,
        lhs: &mut HirExpression,
        lhs_ty: TypeId,
        slot: TypeId,
    ) -> TypeId {
        let member = self
            .types
            .peel_access_marker(self.resolve_inferred_type(lhs_ty))
            .1;
        let slot_resolved = self
            .types
            .peel_access_marker(self.resolve_inferred_type(slot))
            .1;
        let (Some(member_shape), Some(slot_shape)) = (
            self.numeric_shape(member),
            self.numeric_shape(slot_resolved),
        ) else {
            return lhs_ty;
        };
        let (Some(mw), Some(sw)) = (member_shape.width, slot_shape.width) else {
            return lhs_ty;
        };
        if member_shape.prim != Primitive::Int
            || slot_shape.prim != Primitive::Int
            || member_shape.family != slot_shape.family
            || mw == sw
            || !NumericWidth::is_widening_assignable(mw, sw)
        {
            return lhs_ty;
        }
        lhs.ty = Some(slot);
        slot
    }

    /// Report a rejected membership right operand with its type as `found`.
    fn reject_membership_operand(
        &mut self,
        issue: radix_diagnostics::DiagnosticId,
        rhs_ty: TypeId,
        span: Span,
    ) {
        let found = self.format_type_for_diagnostic(rhs_ty);
        self.error_id_with_args(
            SemanticErrorKind::TypeMismatch,
            issue,
            span,
            &[("found", found)],
        );
    }

    /// Whether a membership right operand (or its element or key type) is an
    /// unresolved inference state rather than a type. `error_counts` adds the
    /// error type, which only the right operand itself reports.
    fn is_unresolved_membership_type(&self, ty: TypeId, error_counts: bool) -> bool {
        let resolved = self.resolve_inferred_type(ty);
        match self.types.get(resolved) {
            Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => true,
            Type::Error => error_counts,
            _ => false,
        }
    }
}
