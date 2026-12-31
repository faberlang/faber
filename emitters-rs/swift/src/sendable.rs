//! Conservative Swift `Sendable` eligibility analysis based on emitted Swift
//! stored representations.
//!
//! Only representations whose Swift carriers are known to conform to `Sendable`
//! without `@unchecked Sendable`, unsafe escapes, or new global isolation are
//! marked eligible:
//!
//! - Named structural records (`Type::Record`) whose stored fields are all
//!   eligible and acyclic.
//! - Non-generic value enums (`HirEnum`) — both plain unit enums and enums with
//!   provably safe associated payloads (including `commune` fields and nested
//!   safe records, enums, or tagged unions) — with no cycles.
//! - Synthesized tagged value-union carriers (`enum __U_...`) whose member
//!   types are all eligible and acyclic.
//! - Safe scalar, string, bounded byte/ASCII/string, instant, optional, tuple,
//!   value-collection, immutable/own/copy reference, and acyclic alias types.
//!
//! Remaining conservative exclusions (stay ineligible / omit `: Sendable`):
//!
//! - Nominal classes (`Type::Struct`) keep reference semantics and are never
//!   converted to structs.
//! - Generic enums (any type parameter in `typus_params`), `Type::Param`, and
//!   generic applications (`Type::Applied`) omit unconditional `: Sendable`.
//! - Unresolved or cross-module `Type::Enum` references absent from the
//!   current module's `enum_items` table.
//! - Direct, mutual, or container-mediated recursive/cyclic type, alias, and
//!   enum graphs (`indirect enum`, `Array<Self>`, etc.).
//! - Protocol existentials (`Type::Interface` and shared-protocol class
//!   unions), closures (`Type::Func`), mutable reference boxes (`FaberRef<T>`),
//!   `Magnus` (`NumericWidth::Inf`), `FaberSizedInstans`, `Any?` (`Unknown`),
//!   `Regex`/`Match`/`JSON`/`Value`, tensors/matrices/cursors/promises, empty
//!   tuples, tuple hash keys, unnamed records, and inference/error types.
//!
//! Structural records (`src/types.rs`) and enums / tagged union carriers
//! (`src/decl.rs`) share [`SendableAnalyzer`] so eligibility rules live in one
//! place.

use crate::SwiftCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirEnum, HirTypeParam};
use radix_types::{NumericWidth, Primitive, SemanticMutability, Type, TypeId};

/// Cycle-safe, conservative analyzer for Swift `Sendable` eligibility.
///
/// Tracks active DFS nodes to terminate safely on recursive or cyclic graphs
/// and memoizes cycle-free results so shared DAG nodes are checked once.
pub(crate) struct SendableAnalyzer<'a, 'b> {
    codegen: &'a SwiftCodegen<'b>,
    active_types: FxHashSet<TypeId>,
    active_defs: FxHashSet<DefId>,
    active_enums: FxHashSet<DefId>,
    memo_types: FxHashMap<TypeId, bool>,
    memo_enums: FxHashMap<DefId, bool>,
}

impl<'a, 'b> SendableAnalyzer<'a, 'b> {
    pub(crate) fn new(codegen: &'a SwiftCodegen<'b>) -> Self {
        Self {
            codegen,
            active_types: FxHashSet::default(),
            active_defs: FxHashSet::default(),
            active_enums: FxHashSet::default(),
            memo_types: FxHashMap::default(),
            memo_enums: FxHashMap::default(),
        }
    }

    /// Return whether `type_id` lowers to a Swift stored representation known
    /// to conform to `Sendable`.
    #[allow(dead_code)]
    pub(crate) fn is_sendable(&mut self, type_id: TypeId) -> bool {
        self.check_type(type_id).0
    }

    /// Return whether every type in `types` lowers to a `Sendable` Swift
    /// representation.
    #[allow(dead_code)]
    pub(crate) fn all_sendable(&mut self, types: impl IntoIterator<Item = TypeId>) -> bool {
        let mut all_ok = true;
        for ty in types {
            if !self.check_type(ty).0 {
                all_ok = false;
                break;
            }
        }
        all_ok
    }

    /// Return whether the structural record at `type_id` is eligible for an
    /// unconditional `: Sendable` conformance.
    ///
    /// A record is eligible only when it has a named emitted carrier, every
    /// stored field is eligible, and the graph contains no cycles. The emitted
    /// `__faber_written_order: [String]` metadata field is always `Sendable`.
    pub(crate) fn record_is_sendable(&mut self, type_id: TypeId) -> bool {
        matches!(self.codegen.types.get(type_id), Type::Record(_)) && self.check_type(type_id).0
    }

    /// Return whether the emitted value enum `(def_id, enum_item)` is eligible
    /// for an unconditional `: Sendable` conformance.
    ///
    /// Eligible enums are non-generic, contain no cycles (direct, mutual, or
    /// through nested containers/records/aliases), and have only `Sendable`
    /// `commune` and variant payload fields.
    pub(crate) fn enum_is_sendable(&mut self, def_id: DefId, enum_item: &HirEnum) -> bool {
        self.check_enum_item(def_id, enum_item).0
    }

    /// Return whether the synthesized tagged value-union carrier for `members`
    /// is eligible for an unconditional `: Sendable` conformance.
    pub(crate) fn union_is_sendable(&mut self, members: &[TypeId]) -> bool {
        self.codegen.is_tagged_union(members) && self.check_all(members.iter().copied()).0
    }

    /// Evaluate `(is_sendable, saw_cycle)` for an enum definition referenced by
    /// `def_id`. Unresolved or cross-module definitions stay ineligible.
    fn check_enum_def(&mut self, def_id: DefId) -> (bool, bool) {
        let Some(enum_item) = self.codegen.enum_item(def_id) else {
            return (false, false);
        };
        self.check_enum_item(def_id, enum_item)
    }

    /// Evaluate `(is_sendable, saw_cycle)` for a concrete emitted enum item.
    ///
    /// Results that depended on an active cycle back-edge are never memoized,
    /// matching [`Self::check_type`].
    fn check_enum_item(&mut self, def_id: DefId, enum_item: &HirEnum) -> (bool, bool) {
        if let Some(&cached) = self.memo_enums.get(&def_id) {
            return (cached, false);
        }
        // Generic enums cannot receive unconditional `: Sendable` without
        // proving constraints on every type parameter.
        if HirTypeParam::typus_params(&enum_item.type_params)
            .next()
            .is_some()
        {
            return (false, false);
        }
        if !self.active_enums.insert(def_id) {
            return (false, true);
        }
        let field_types = enum_item
            .commune_fields
            .iter()
            .chain(
                enum_item
                    .variants
                    .iter()
                    .flat_map(|variant| variant.fields.iter()),
            )
            .map(|field| field.ty);
        let result = self.check_all(field_types);
        self.active_enums.remove(&def_id);
        if !result.1 {
            self.memo_enums.insert(def_id, result.0);
        }
        result
    }

    /// Evaluate `(is_sendable, saw_cycle)` for `type_id`.
    ///
    /// Results that depended on an active cycle back-edge are never memoized,
    /// keeping cache entries pure global facts about `type_id`.
    fn check_type(&mut self, type_id: TypeId) -> (bool, bool) {
        if let Some(&cached) = self.memo_types.get(&type_id) {
            return (cached, false);
        }
        if !self.active_types.insert(type_id) {
            return (false, true);
        }
        let result = self.check_type_uncached(type_id);
        self.active_types.remove(&type_id);
        if !result.1 {
            self.memo_types.insert(type_id, result.0);
        }
        result
    }

    fn check_all(&mut self, types: impl IntoIterator<Item = TypeId>) -> (bool, bool) {
        let mut saw_cycle = false;
        for ty in types {
            let (ok, cyclic) = self.check_type(ty);
            saw_cycle |= cyclic;
            if !ok {
                return (false, saw_cycle);
            }
        }
        (true, saw_cycle)
    }

    fn check_type_uncached(&mut self, type_id: TypeId) -> (bool, bool) {
        match self.codegen.types.get(type_id) {
            Type::Space(_) | Type::Point(_) | Type::Field { .. } => (false, false),
            Type::Primitive(prim) => (primitive_is_sendable(*prim), false),
            Type::Bits(width) => (!width.is_non_byte(), false),
            Type::SizedNumeric(prim, width) => (sized_numeric_is_sendable(*prim, *width), false),
            Type::ModularWord(width) => (modular_word_is_sendable(*width), false),
            Type::SaturatingWord(width) => {
                (sized_numeric_is_sendable(Primitive::Int, *width), false)
            }
            Type::PolicyFloat(_, width) => {
                (sized_numeric_is_sendable(Primitive::Float, *width), false)
            }
            Type::BoundedAscii { .. } | Type::BoundedBytes { .. } => (true, false),
            // Emitted as `public final class FaberBoundedString: ..., Sendable`.
            Type::BoundedString { .. } => (true, false),
            // `FaberSizedInstans` is an internal helper without explicit `: Sendable`.
            Type::SizedInstant(_) => (false, false),
            // Value collections: Swift arrays, dictionaries, and sets are conditionally `Sendable`.
            Type::Array(elem)
            | Type::Queue(elem)
            | Type::Stack(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::BoundedQueue { element: elem, .. }
            | Type::BoundedStack { element: elem, .. }
            | Type::Vector(elem, _)
            | Type::Sparse(elem, _)
            | Type::Option(elem)
            | Type::Range(elem, _) => self.check_type(*elem),
            Type::Set(elem) => {
                if is_tuple_hash_key(self.codegen, *elem) {
                    (false, false)
                } else {
                    self.check_type(*elem)
                }
            }
            Type::Map(key, value) => {
                if is_tuple_hash_key(self.codegen, *key) {
                    (false, false)
                } else {
                    self.check_all([*key, *value])
                }
            }
            Type::Tuple(elems) if !elems.is_empty() => self.check_all(elems.iter().copied()),
            Type::Tuple(_) => (false, false),
            // Optional union (`T ∪ none`) lowers to Swift `T?`.
            // Tagged value unions lower to synthesized `enum __U_...` carriers
            // and are eligible iff every member type is eligible.
            // Shared-protocol class existentials and empty unions stay ineligible.
            Type::Union(members) => match optional_union_payload(self.codegen, members) {
                Some(payload) => self.check_type(payload),
                None if self.codegen.is_tagged_union(members) => {
                    self.check_all(members.iter().copied())
                }
                None => (false, false),
            },
            // Only named emitted structural records can carry `: Sendable`;
            // unnamed/partially solved records stay ineligible.
            Type::Record(fields) => {
                if self.codegen.record_type_name(type_id).is_none() {
                    return (false, false);
                }
                self.check_all(fields.values().copied())
            }
            // Local emitted value enums are eligible when non-generic, acyclic,
            // and all `commune` / variant payload fields are eligible.
            Type::Enum(def_id) => self.check_enum_def(*def_id),
            // `mut` references box through non-Sendable `FaberRef<T>`.
            // `own`/`copy`/`ref` erase at codegen to the inner Swift representation.
            Type::Ref(marker, inner) => {
                if *marker == SemanticMutability::Mutable {
                    (false, false)
                } else {
                    self.check_type(*inner)
                }
            }
            // Follow aliases with cycle protection on `DefId`.
            Type::Alias(def_id, inner) => {
                if !self.active_defs.insert(*def_id) {
                    return (false, true);
                }
                let result = self.check_type(*inner);
                self.active_defs.remove(def_id);
                result
            }
            // Classes have reference semantics; protocols, closures, generics,
            // mutable reference boxes, runtime carriers without `: Sendable`,
            // and unresolved types stay ineligible.
            Type::Struct(_)
            | Type::Interface(_)
            | Type::Applied(_, _)
            | Type::Func(_)
            | Type::Param(_)
            | Type::Matrix(_, _)
            | Type::Tensor(_, _)
            | Type::Cursor(_)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::AsyncCursor(_, _)
            | Type::Atomic(_)
            | Type::Heap { .. }
            | Type::Ledger(_, _)
            | Type::Rational
            | Type::Complex(_)
            | Type::Pages { .. }
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::RangedFloat { .. }
            | Type::RangedArray { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::TensorEdgePolicy(_)
            | Type::Intersection(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => (false, false),
        }
    }
}

/// Return whether the structural record at `type_id` should emit `: Sendable`.
pub(crate) fn record_is_sendable(codegen: &SwiftCodegen<'_>, type_id: TypeId) -> bool {
    SendableAnalyzer::new(codegen).record_is_sendable(type_id)
}

/// Return whether the emitted value enum `(def_id, enum_item)` should emit `: Sendable`.
pub(crate) fn enum_is_sendable(
    codegen: &SwiftCodegen<'_>,
    def_id: DefId,
    enum_item: &HirEnum,
) -> bool {
    SendableAnalyzer::new(codegen).enum_is_sendable(def_id, enum_item)
}

/// Return whether the synthesized tagged value-union carrier for `members`
/// should emit `: Sendable`.
pub(crate) fn union_is_sendable(codegen: &SwiftCodegen<'_>, members: &[TypeId]) -> bool {
    SendableAnalyzer::new(codegen).union_is_sendable(members)
}

fn primitive_is_sendable(prim: Primitive) -> bool {
    matches!(
        prim,
        Primitive::Int
            | Primitive::Signed
            | Primitive::Decimal
            | Primitive::Unsigned
            | Primitive::Float
            | Primitive::Bool
            | Primitive::String
            | Primitive::Void
            | Primitive::None
            | Primitive::Never
            | Primitive::Ascii
            | Primitive::Bytes
            | Primitive::Instant
    )
}

fn sized_numeric_is_sendable(prim: Primitive, width: NumericWidth) -> bool {
    match prim {
        // `NumericWidth::Inf` lowers to `FaberRuntime.Magnus`, which does not declare `Sendable`.
        Primitive::Int => matches!(
            width,
            NumericWidth::I8
                | NumericWidth::I16
                | NumericWidth::I32
                | NumericWidth::I64
                | NumericWidth::D64
                | NumericWidth::SignedBits(128)
                | NumericWidth::U8
                | NumericWidth::U16
                | NumericWidth::U32
                | NumericWidth::U64
                | NumericWidth::UnsignedBits(128)
        ),
        Primitive::Float => matches!(
            width,
            NumericWidth::F16 | NumericWidth::F32 | NumericWidth::F64
        ),
        _ => false,
    }
}

fn modular_word_is_sendable(width: NumericWidth) -> bool {
    // `NumericWidth::Inf` lowers to `FaberRuntime.Magnus`, which does not declare `Sendable`.
    matches!(
        width,
        NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
            | NumericWidth::U64
            | NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::I64
    )
}

fn optional_union_payload(codegen: &SwiftCodegen<'_>, members: &[TypeId]) -> Option<TypeId> {
    if members.len() != 2 {
        return None;
    }
    let nihil_count = members
        .iter()
        .filter(|member| {
            matches!(
                codegen.types.get(**member),
                Type::Primitive(Primitive::None)
            )
        })
        .count();
    if nihil_count != 1 {
        return None;
    }
    members
        .iter()
        .copied()
        .find(|member| !matches!(codegen.types.get(*member), Type::Primitive(Primitive::None)))
}

fn is_tuple_hash_key(codegen: &SwiftCodegen<'_>, key: TypeId) -> bool {
    let mut ty = key;
    let mut seen = FxHashSet::default();
    while seen.insert(ty) {
        match codegen.types.get(ty) {
            Type::Ref(_, inner) | Type::Alias(_, inner) => ty = *inner,
            Type::Tuple(_) => return true,
            _ => return false,
        }
    }
    // Alias cycle: conservatively treat as invalid key.
    true
}

#[cfg(test)]
#[path = "sendable_test.rs"]
mod tests;
