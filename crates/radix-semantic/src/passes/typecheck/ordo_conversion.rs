//! Built-in `ordo` conversion selection and ordered discriminant-route construction.
//!
//! Before body checking, `collect_ordo_members` joins local HIR enum identities/names
//! with authored member values in `HirPresentation`, storing facts in `ordo_members`.
//! Both inputs and all type/definition/symbol IDs must belong to the same analysis.
//! Missing enum/name matches are skipped without diagnostics; an ordinary or unindexed
//! enum has no `ordo` rows here. General conversion precedence, user conversions, and
//! failure-channel checks live in `convert.rs`.
//!
//! After earlier conversion handlers decline, `convert.rs` asks for one of three rows:
//! `Ordo ↦ numerus` (discriminant), `numerus ↦ Ordo` (first matching discriminant), or
//! `Ordo ↦ textus` (member name). Only the reverse numeric row is failable. Numeric and
//! text peers must be the bare primitive carriers recognized below, not sized variants.
//! A numeric discriminant starts at zero, follows authored integers, and advances with
//! wrapping `i64` addition. String-valued members leave the counter unchanged and prevent
//! numeric rows. Declaration order is retained so duplicate numeric values probe only
//! the first member on the reverse row.
//!
//! `None` delegates to the remaining conversion rules. A recognized row returns its
//! result type and an optional `HirConversionRoute::Enum`, which the caller writes onto
//! HIR for later HIR consumers or MIR lowering. Unsupported recovery or string/numeric
//! combinations append a diagnostic and return `(error_type, None)`. Recovery checking
//! and propagation checking can instead append diagnostics while a route is retained;
//! a route alone is not proof of successful analysis.
//!
//! Collection replaces entries for encountered definitions, not the whole fact table.
//! Checking can annotate recovery HIR and mutate inference/failure-channel state through
//! `convert.rs`; route construction only reads the facts. No files or processes are
//! touched and no runtime conversion is executed here.

use super::{
    DefId, FxHashMap, HirExpression, HirItemKind, HirModule, Primitive, Symbol, Type, TypeChecker,
    TypeId,
};
use radix_hir::{
    HirConversionRoute, HirEnumConversionMember, HirEnumConversionRow, HirEnumValuePresentation,
    HirPresentation,
};

/// A numeric `ordo` row met a string-valued member: a member spelled as
/// `= "text"` has no discriminant, so only the `textus` row applies.
pub(super) const ISSUE_ORDO_CONVERSION_STRING_MEMBER: &str = "ordo_conversio_string_member";
/// A `⊥` recovery on a row that cannot fail (`Ordo ↦ numerus`,
/// `Ordo ↦ textus`).
pub(super) const ISSUE_ORDO_CONVERSION_RECOVERY_UNSUPPORTED: &str =
    "ordo_conversio_recovery_unsupported";

/// Authored member metadata retained before conversion checking.
///
/// A fact is not a resolved route: implicit discriminants and duplicate reverse probes
/// are handled by `ordo_route_members`. Definition IDs and symbols use the same analysis
/// as the HIR enum and its presentation sidecar; facts remain in authored member order.
#[derive(Debug, Clone)]
pub struct OrdoMemberFact {
    /// Variant definition identity shared by the HIR enum, presentation entry, and route.
    pub variant: DefId,
    /// Member name in the analysis's interner, copied from the matching HIR variant.
    /// Text conversion uses this name, not a string initializer's payload.
    pub name: Symbol,
    /// Authored integer/string initializer, or `None` for an implicit discriminant.
    /// Integers reset the sequence; an absent initializer takes the current counter,
    /// initially zero. A string has no numeric discriminant and does not advance it;
    /// this field alone does not establish numeric-row eligibility for the whole enum.
    pub value: Option<HirEnumValuePresentation>,
}

impl TypeChecker<'_> {
    /// Index local `ordo` members by joining presentation values with HIR enum names.
    ///
    /// Call before body/conversion checking with HIR and presentation from the same
    /// lowering. Definition IDs identify the enum and its variants; names come from HIR,
    /// while initializer values and member order come from `presentation.ordo_enums`.
    /// Missing matching enum items or variant names are silently skipped. An enum with
    /// no matched members receives an empty vector, not a missing entry.
    ///
    /// Replaces `ordo_members` entries for encountered enum definitions without clearing
    /// other entries, rewriting either input, resolving discriminants, or diagnosing
    /// malformed pairs. The configured typecheck wrapper starts with a fresh checker;
    /// callers reusing one must not assume this resets its entire fact table.
    pub fn collect_ordo_members(&mut self, hir: &HirModule, presentation: &HirPresentation) {
        for ordo in &presentation.decls.ordo_enums {
            let Some(names) = hir.items.iter().find_map(|item| match &item.kind {
                HirItemKind::Enum(enum_item) if item.def_id == ordo.def_id => Some(
                    enum_item
                        .variants
                        .iter()
                        .map(|variant| (variant.def_id, variant.name))
                        .collect::<FxHashMap<_, _>>(),
                ),
                _ => None,
            }) else {
                continue;
            };
            let facts = ordo
                .members
                .iter()
                .filter_map(|member| {
                    Some(OrdoMemberFact {
                        variant: member.def_id,
                        name: *names.get(&member.def_id)?,
                        value: member.value.clone(),
                    })
                })
                .collect();
            self.ordo_members.insert(ordo.def_id, facts);
        }
    }

    /// Return the enum definition for an indexed `ordo` after outer inference resolution.
    /// `None` includes ordinary enums and missing fact-table entries. Does not peel access
    /// markers or expand applied carriers; the caller must provide an eligible value type.
    pub(super) fn ordo_def(&self, ty: TypeId) -> Option<DefId> {
        match self.types.get(self.resolve_inferred_type(ty)) {
            Type::Enum(def_id) if self.ordo_members.contains_key(def_id) => Some(*def_id),
            _ => None,
        }
    }

    /// Whether `ty` is a bare `numerus` (no sized width): the source of the
    /// failable `numerus ↦ Ordo` row.
    fn is_plain_number(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(Primitive::Int)
        )
    }

    /// Whether `ty` is a bare `textus`: the target of the infallible
    /// `Ordo ↦ textus` row.
    fn is_plain_text(&self, ty: TypeId) -> bool {
        matches!(
            self.types.get(self.resolve_inferred_type(ty)),
            Type::Primitive(Primitive::String)
        )
    }

    /// Whether the pair selects the potentially failable reverse numeric row.
    /// Requires a plain `numerus` source and an indexed target enum, not proof that its
    /// members permit numeric conversion or that recovery/propagation is valid.
    pub(super) fn is_ordo_from_number(&self, source_ty: TypeId, target_ty: TypeId) -> bool {
        self.is_plain_number(source_ty) && self.ordo_def(target_ty).is_some()
    }

    /// Select and check one built-in `ordo` conversion row.
    ///
    /// Source and target IDs must belong to this analysis, with `ordo_members` populated
    /// before checking. `None` means no row and leaves recovery HIR untouched. `Some`
    /// contains the result type and route the caller must record on the conversion HIR.
    /// Missing recovery means use the general propagation-channel checker, including its
    /// entry-frame policy, for `numerus ↦ Ordo`; a present recovery is checked in place
    /// against the target. Infallible rows reject recovery without checking its expression.
    ///
    /// Unsupported recovery or numeric conversion of string-valued members returns
    /// `(error_type, None)` with a named conversion diagnostic. Recovery/propagation
    /// checking runs before member-route construction and can emit diagnostics while
    /// `(target_resolved, Some(route))` is still returned. There is no rollback, and a
    /// route is not evidence that the analysis has no errors. No runtime value is probed.
    pub(super) fn check_ordo_conversion(
        &mut self,
        source_ty: TypeId,
        target_resolved: TypeId,
        recovery: Option<&mut HirExpression>,
        span: radix_lexer::Span,
    ) -> Option<(TypeId, Option<HirConversionRoute>)> {
        let (row, ordo) = if let Some(ordo) = self.ordo_def(source_ty) {
            if self.is_plain_number(target_resolved) {
                (HirEnumConversionRow::ToInt, ordo)
            } else if self.is_plain_text(target_resolved) {
                (HirEnumConversionRow::ToString, ordo)
            } else {
                return None;
            }
        } else if self.is_ordo_from_number(source_ty, target_resolved) {
            (
                HirEnumConversionRow::FromInt,
                self.ordo_def(target_resolved)?,
            )
        } else {
            return None;
        };

        match (row, recovery) {
            (HirEnumConversionRow::FromInt, Some(recovery)) => {
                self.note_conversion_recovery_checked(recovery, target_resolved);
            }
            (HirEnumConversionRow::FromInt, None) => {
                self.check_conversion_propagation_channel(source_ty, target_resolved, span);
            }
            (_, Some(_)) => {
                self.invalid_conversion(ISSUE_ORDO_CONVERSION_RECOVERY_UNSUPPORTED, span);
                return Some((self.error_type, None));
            }
            (_, None) => {}
        }

        let Some(members) = self.ordo_route_members(ordo, row) else {
            self.invalid_conversion(ISSUE_ORDO_CONVERSION_STRING_MEMBER, span);
            return Some((self.error_type, None));
        };
        Some((
            target_resolved,
            Some(HirConversionRoute::Enum { row, members }),
        ))
    }

    /// Build declaration-ordered route members, resolving implicit numeric discriminants.
    ///
    /// `None` means missing enum facts or any string initializer on a numeric row. An
    /// indexed enum with no facts yields `Some(Vec::new())`. `ToTextus` retains every
    /// member's name, with `None` values for string members. `FromNumerus` suppresses
    /// duplicate numeric probes with `value == None`, leaving their member identities in
    /// the vector so the first declared matching value wins. Explicit values and the
    /// wrapping next-value counter are resolved before duplicate suppression; a duplicate
    /// still controls the following implicit value. This helper emits no diagnostics.
    fn ordo_route_members(
        &self,
        ordo: DefId,
        row: HirEnumConversionRow,
    ) -> Option<Vec<HirEnumConversionMember>> {
        let facts = self.ordo_members.get(&ordo)?;
        // The counter already denotes the next implicit value, initially zero. Strings
        // leave it untouched; numeric values advance with the implementation's i64 wrap.
        let mut next = 0i64;
        let mut members = Vec::with_capacity(facts.len());
        for fact in facts {
            let value = match fact.value {
                Some(HirEnumValuePresentation::String(_)) => {
                    if row != HirEnumConversionRow::ToString {
                        return None;
                    }
                    None
                }
                Some(HirEnumValuePresentation::Integer(value)) => Some(value),
                None => Some(next),
            };
            if let Some(value) = value {
                next = value.wrapping_add(1);
            }
            // `numerus ↦ Ordo` selects the first member with the value; a
            // later duplicate can never be chosen, so it carries no probe.
            let value = if row == HirEnumConversionRow::FromInt
                && value.is_some()
                && members
                    .iter()
                    .any(|member: &HirEnumConversionMember| member.value == value)
            {
                None
            } else {
                value
            };
            members.push(HirEnumConversionMember {
                variant: fact.variant,
                name: fact.name,
                value,
            });
        }
        Some(members)
    }
}
