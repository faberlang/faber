//! Declaration-time eligibility checks for map/ledger keys and set elements.
//!
//! Function parameters and struct fields in `item.rs`, and explicitly typed locals
//! in `stmt.rs`, supply an arena type and a diagnostic span. This module searches
//! selected structural forms for collections, then tests each key or element with
//! a separate recursive predicate. Violations append `TypeMismatch` diagnostics;
//! traversal continues to find violations inside nested collections. The outer
//! search does not expand nominal definitions: struct fields are checked at their
//! declarations, while the key predicate reads struct and enum payload metadata.
//!
//! This is a negative semantic screen, not a finalizer for generic instances or a
//! proof of runtime hashing support. Cycles, missing nominal metadata, unresolved
//! witnesses, and unmatched forms are admitted. Collection discovery and key
//! eligibility have different traversal coverage, documented by their helpers.
//! These checks neither resolve inference nor substitute applied arguments into
//! nominal fields.
//!
//! IDs must belong to this checker's arena; meaningful nominal checks need the
//! collected `structs`, `variant_parent`, and `variant_fields` tables. Invalid IDs
//! can panic in arena accessors. Only diagnostics are mutated: no HIR/type rewrite,
//! hashing implementation, file access, or process execution occurs here. Later
//! semantic passes may continue, but an error-bearing analysis must not be handed
//! to HIR emission or MIR lowering as a successfully analyzed module.

#[allow(clippy::wildcard_imports)]
// parent module provides shared imports for typechecking
use super::*;
use radix_lexer::Span;

/// Issue emitted when a map or ledger key fails semantic hash eligibility.
pub(super) const ISSUE_TABULA_KEY_NOT_HASHABLE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::MapKeyNotHashable;
/// Issue emitted when a set element fails semantic hash eligibility.
pub(super) const ISSUE_COPIA_ELEMENT_NOT_HASHABLE: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::CopiaElementNotHashable;

impl TypeChecker<'_> {
    /// Diagnose ineligible collection keys/elements reachable through `ty`.
    ///
    /// The caller supplies a valid arena type and the span of its declaration
    /// or binding. Each distinct reachable collection `TypeId` contributes at
    /// most one issue; several issues may share the supplied span. No issues
    /// means this traversal found no violation, not that every generic or
    /// unhandled type is concretely hashable. Does not resolve inference,
    /// mutate types/HIR, or stop declaration checking. Deduplication is local to
    /// this invocation; checking the same type at another declaration can emit
    /// the same issue again. A rejected key does not suppress discovery of
    /// collection violations nested in that key or in its associated value.
    pub(super) fn check_hashable_keys(&mut self, ty: TypeId, span: Span) {
        let mut found = Vec::new();
        self.collect_key_violations(ty, &mut FxHashSet::default(), &mut found);
        for issue in found {
            self.error_id(SemanticErrorKind::TypeMismatch, issue, span);
        }
    }

    /// Collect violations through the structural constructors matched below.
    ///
    /// Nominal definitions are not expanded by this walk; struct fields' own
    /// collection declarations are checked at the field by `item.rs`. `seen` is
    /// global to the traversal, so shared child types do not duplicate diagnostics;
    /// `found` preserves traversal order but may contain the same issue for
    /// distinct collection types. This search does not enter records, intersections,
    /// function signatures, tensor elements, or the two-channel async forms.
    fn collect_key_violations(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
        found: &mut Vec<radix_diagnostics::DiagnosticId>,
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
            | Type::Promise(inner)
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
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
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
    /// Primitive/sized `Float`, dynamic documents, regex/match values, and the
    /// listed collection, callable, atomic, async/iterator forms are refused.
    /// Options, references, aliases, tuples, unions, nominal fields, and applied
    /// type arguments recurse; applied size arguments do not affect this test.
    /// Every unmatched type form is accepted, including unresolved witnesses,
    /// records, and intersections; it is not enough to add a constructor only
    /// to the collection-discovery traversal to change key eligibility.
    ///
    /// `seen` is shared across branches: a recursive nominal cycle succeeds
    /// provisionally, while other reachable fields can still reject the root.
    /// This reads declared fields, not fields specialized with applied args.
    /// For an applied nominal, both its unspecialized base and every type argument
    /// must pass, even when a particular type argument is unused by its fields.
    fn is_hashable(&self, ty: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
        if !seen.insert(ty) {
            return true;
        }
        match self.types.get(ty) {
            Type::Primitive(
                Primitive::Float
                | Primitive::Value
                | Primitive::Json
                | Primitive::Regex
                | Primitive::Match,
            )
            | Type::SizedNumeric(Primitive::Float, _)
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
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Complex(_)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Func(_) => false,
            Type::Option(inner) | Type::Ref(_, inner) | Type::Alias(_, inner) => {
                self.is_hashable(*inner, seen)
            }
            Type::Tuple(parts) | Type::Union(parts) => {
                parts.iter().all(|part| self.is_hashable(*part, seen))
            }
            Type::Struct(def_id) => self.nominal_fields_hashable(*def_id, seen),
            Type::Enum(def_id) => self.variant_fields_hashable(*def_id, seen),
            Type::Applied(base, args) => {
                self.is_hashable(*base, seen)
                    && args.iter().all(|arg| match arg {
                        radix_types::AppliedArg::Type(id) => self.is_hashable(*id, seen),
                        radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => {
                            true
                        }
                    })
            }
            // The fallback admits unknown witnesses as well as unmatched concrete
            // constructors; it is not a closed catalog of runtime hashing support.
            _ => true,
        }
    }

    /// Require all registered struct fields to pass the same predicate.
    /// Missing metadata and an empty field map both succeed; collection setup
    /// must have populated `structs` for a meaningful nominal-field check.
    fn nominal_fields_hashable(&self, def_id: DefId, seen: &mut FxHashSet<TypeId>) -> bool {
        let Some(info) = self.nominals.structs.get(&def_id) else {
            return true;
        };
        info.fields
            .values()
            .all(|field| self.is_hashable(field.ty, seen))
    }

    /// Require every registered payload field of this enum's variants to pass.
    /// Variants without field rows are skipped. No registered variants or no
    /// payload fields succeeds; the caller relies on earlier metadata collection.
    /// Every variant participates, not just a currently constructed variant.
    fn variant_fields_hashable(&self, enum_def: DefId, seen: &mut FxHashSet<TypeId>) -> bool {
        self.variants
            .variant_parent
            .iter()
            .filter(|(_, parent)| **parent == enum_def)
            .filter_map(|(variant, _)| self.variants.variant_fields.get(variant))
            .flatten()
            .copied()
            .all(|field| self.is_hashable(field, seen))
    }
}
