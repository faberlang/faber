//! Semantic eligibility checks for map/ledger keys and set elements.
//!
//! Declaration checking in `item.rs` and local checking in `stmt.rs` pass a
//! type from this checker's arena and a diagnostic span. This module finds
//! collections in the structural forms handled below and appends `TypeMismatch`
//! diagnostics when a key or element fails the recursive eligibility predicate.
//! It does not implement hashing, select a target representation, or rewrite HIR.
//!
//! Nominal key checks require the collected struct and enum-field side tables.
//! Cycles, missing nominal metadata, generic parameters, inference holes, and
//! other unmatched type forms are admitted, not evidence of a concrete hashing
//! implementation. In particular this is not a finalizer for generic instances.
//! Callers check nominal field declarations separately rather than searching
//! nominal definitions for nested collection declarations in this traversal.
//! Only diagnostics are mutated; there is no I/O or process execution. Arena
//! IDs must be valid for this analysis. Later semantic passes and consumers
//! must still reject an error-bearing analyzed module.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;

/// Issue emitted when a map or ledger key fails semantic hash eligibility.
pub(super) const ISSUE_TABULA_KEY_NOT_HASHABLE: &str = "tabula_key_not_hashable";
/// Issue emitted when a set element fails semantic hash eligibility.
pub(super) const ISSUE_COPIA_ELEMENT_NOT_HASHABLE: &str = "copia_element_not_hashable";

impl TypeChecker<'_> {
    /// Diagnose ineligible collection keys/elements reachable through `ty`.
    ///
    /// The caller supplies a valid arena type and the span of its declaration
    /// or binding. Each distinct reachable collection `TypeId` contributes at
    /// most one issue; several issues may share the supplied span. No issues
    /// means this traversal found no violation, not that every generic or
    /// unhandled type is concretely hashable. Does not resolve inference,
    /// mutate types/HIR, or stop declaration checking.
    pub(super) fn check_hashable_keys(&mut self, ty: TypeId, span: Span) {
        let mut found = Vec::new();
        self.collect_key_violations(ty, &mut FxHashSet::default(), &mut found);
        for issue in found {
            self.error_issue(SemanticErrorKind::TypeMismatch, issue, span);
        }
    }

    /// Collect violations through the structural constructors matched below.
    ///
    /// Nominal fields' own collection declarations are checked at the field,
    /// not expanded by this walk. `seen` is global to the traversal, so shared
    /// child types do not duplicate diagnostics; `found` preserves traversal
    /// order but may contain the same issue for distinct collection types.
    fn collect_key_violations(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
        found: &mut Vec<&'static str>,
    ) {
        if !seen.insert(ty) {
            return;
        }
        let children: Vec<TypeId> = match self.types.get(ty) {
            Type::Map(key, value) | Type::Ledger(key, value) => {
                // A fresh predicate visit set keeps one key's recursive nominal
                // graph from masking a violation in a separate collection key.
                if !self.is_hashable(*key, &mut FxHashSet::default()) {
                    found.push(ISSUE_TABULA_KEY_NOT_HASHABLE);
                }
                vec![*key, *value]
            }
            Type::Set(element) => {
                if !self.is_hashable(*element, &mut FxHashSet::default()) {
                    found.push(ISSUE_COPIA_ELEMENT_NOT_HASHABLE);
                }
                vec![*element]
            }
            Type::Array(inner)
            | Type::Queue(inner)
            | Type::Stack(inner)
            | Type::Option(inner)
            | Type::Cursor(inner)
            | Type::Promissum(inner)
            | Type::Ref(_, inner)
            | Type::Alias(_, inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::BoundedQueue { element: inner, .. }
            | Type::BoundedStack { element: inner, .. } => vec![*inner],
            Type::Tuple(parts) | Type::Union(parts) => parts.clone(),
            Type::Applied(base, args) => std::iter::once(*base)
                .chain(args.iter().filter_map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => Some(*id),
                    radix_types::AppliedArg::Size(_) => None,
                }))
                .collect(),
            _ => Vec::new(),
        };
        for child in children {
            self.collect_key_violations(child, seen, found);
        }
    }

    /// Apply the key/element predicate, admitting already visited type nodes.
    ///
    /// Primitive/sized `Fractus`, dynamic documents, regex/match values, and the
    /// listed collection, callable, atomic, async/iterator forms are refused.
    /// Options, references, aliases, tuples, unions, nominal fields, and applied
    /// type arguments recurse; applied size arguments do not affect this test.
    /// Every unmatched type form is accepted, including unresolved witnesses.
    ///
    /// `seen` is shared across branches: a recursive nominal cycle succeeds
    /// provisionally, while other reachable fields can still reject the root.
    /// This reads declared fields, not fields specialized with applied args.
    fn is_hashable(&self, ty: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(ty) {
            return true;
        }
        match self.types.get(ty).clone() {
            Type::Primitive(
                Primitive::Fractus
                | Primitive::Valor
                | Primitive::Json
                | Primitive::Regex
                | Primitive::Match,
            )
            | Type::SizedNumeric(Primitive::Fractus, _)
            | Type::Array(_)
            | Type::BoundedArray { .. }
            | Type::RangedArray { .. }
            | Type::Map(_, _)
            | Type::Ledger(_, _)
            | Type::Set(_)
            | Type::Queue(_)
            | Type::BoundedQueue { .. }
            | Type::Stack(_)
            | Type::BoundedStack { .. }
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparsa(_, _)
            | Type::Atomic(_)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Promissum(_)
            | Type::PromissumFailable(_, _)
            | Type::Func(_) => false,
            Type::Option(inner) | Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.is_hashable(inner, seen)
            }
            Type::Tuple(parts) | Type::Union(parts) => {
                parts.iter().all(|part| self.is_hashable(*part, seen))
            }
            Type::Struct(def_id) => self.nominal_fields_hashable(def_id, seen),
            Type::Enum(def_id) => self.variant_fields_hashable(def_id, seen),
            Type::Applied(base, args) => {
                self.is_hashable(base, seen)
                    && args.iter().all(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => self.is_hashable(*id, seen),
                        radix_types::AppliedArg::Size(_) => true,
                    })
            }
            _ => true,
        }
    }

    /// Require all registered struct fields to pass the same predicate.
    /// Missing metadata and an empty field map both succeed; collection setup
    /// must have populated `structs` for a meaningful nominal-field check.
    fn nominal_fields_hashable(&self, def_id: DefId, seen: &mut FxHashSet<TypeId>) -> bool {
        let Some(info) = self.structs.get(&def_id) else {
            return true;
        };
        info.fields
            .values()
            .all(|field| self.is_hashable(field.ty, seen))
    }

    /// Require every registered payload field of this enum's variants to pass.
    /// Variants without field rows are skipped. No registered variants or no
    /// payload fields succeeds; the caller relies on earlier metadata collection.
    fn variant_fields_hashable(&self, enum_def: DefId, seen: &mut FxHashSet<TypeId>) -> bool {
        self.variant_parent
            .iter()
            .filter(|(_, parent)| **parent == enum_def)
            .filter_map(|(variant, _)| self.variant_fields.get(variant))
            .flatten()
            .copied()
            .all(|field| self.is_hashable(field, seen))
    }
}
