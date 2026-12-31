//! Reusable lookup index for generic type and shape substitution against one [`TypeTable`].
//!
//! Keeps exact `Type` fingerprint buckets, a secondary structural bucket consistent with
//! [`super::type_matches_candidate`] (avoiding full-table fallback scans across non-hash-consed
//! `IndexId`s or aliased child `TypeId`s), and a structural `IndexExpr` bucket for
//! `find_existing_index`.

use super::{index_expr_matches, index_id_at, type_matches_candidate};
use handroll::{FxHashMap, FxHashSet, FxHasher};
use radix_types::{IndexExpr, IndexId, Type, TypeId, TypeTable};
use std::cell::{Cell, RefCell};
use std::hash::{Hash, Hasher};

/// Reusable candidate lookup index for instantiation in one semantic type table.
///
/// Hash buckets use structural fingerprints containing child `TypeId` identities; collisions are
/// checked with the module's candidate matcher, not trusted as equality. A secondary structural
/// bucket handles matches whose children are semantically equal but have different IDs or
/// non-hash-consed `IndexId`s. This matcher is not a general type canonicalizer: outer
/// constructors must match and only its listed forms are supported. In particular, interval steps
/// and function generic declaration lists are not compared. Reuse through this index is not an
/// independent proof of full semantic equality.
///
/// The index follows its table: every lookup first publishes the arena entries appended since the
/// previous lookup, in arena order, so the buckets always equal those of a fresh [`Self::build`].
/// One index can therefore serve a whole pass, however the table grows in between; growth that did
/// not go through the indexed interning path also discards the resolution memo, so a held index
/// answers exactly as a freshly built one would. The arena is append-only; an index must still stay
/// paired with its original table.
///
/// Interior mutability memoizes both hits and misses through shared references. Indexed mutable
/// instantiation records new types and drops misses, keeping hits. It does not own the arena.
#[derive(Default)]
pub struct ExistingTypeIndex {
    // Preserve all hash collisions and verify candidates against the accompanying table.
    by_fingerprint: RefCell<FxHashMap<u64, Vec<TypeId>>>,
    // Secondary bucket keyed only by outer discriminant, lengths, exact non-TypeId fields, and
    // structural IndexExpr hashes. Avoids full-table scans when a candidate differs only in child
    // TypeId aliases or non-hash-consed IndexIds.
    by_structural: RefCell<FxHashMap<u64, Vec<TypeId>>>,
    // Length of the arena prefix already published to `by_fingerprint`.
    indexed_len: Cell<usize>,
    // Structural hash bucket for IndexExpr arena entries, avoiding linear scans in
    // `find_existing_index`.
    by_index_hash: RefCell<FxHashMap<u64, Vec<IndexId>>>,
    // Length of the index arena prefix already published to `by_index_hash`.
    indexed_index_len: Cell<usize>,
    // Candidate to first accepted match. A hit stays valid while the arena only grows through the
    // indexed interning path, because new entries are appended after every earlier match.
    resolved: RefCell<FxHashMap<Type, TypeId>>,
    // Candidates with no supported match. Valid only until the arena grows.
    missed: RefCell<FxHashSet<Type>>,
}

impl ExistingTypeIndex {
    /// Index all currently interned semantic types, initially with an empty candidate memo.
    ///
    /// Construction scans `types` in arena order without interning nodes. The resulting IDs are
    /// meaningful only with that table; no borrow ties the index's lifetime to the table, so the
    /// caller must enforce the affinity rule on [`ExistingTypeIndex`].
    #[must_use]
    pub fn build(types: &TypeTable) -> Self {
        let index = Self::default();
        index.publish_appended(types);
        index
    }

    /// Publish arena entries appended since the last publication, in arena order. Returns whether
    /// anything was published. A table shorter than the published prefix cannot be this index's
    /// table; start over rather than answer from foreign IDs.
    fn publish_appended(&self, types: &TypeTable) -> bool {
        let end = types.type_count();
        let mut start = self.indexed_len.get();
        let index_end = types.index_count();
        let mut index_start = self.indexed_index_len.get();
        let mut changed = false;
        if end < start || index_end < index_start {
            self.by_fingerprint.borrow_mut().clear();
            self.by_structural.borrow_mut().clear();
            self.by_index_hash.borrow_mut().clear();
            self.resolved.borrow_mut().clear();
            self.missed.borrow_mut().clear();
            start = 0;
            index_start = 0;
        }
        if start < end {
            let mut by_fingerprint = self.by_fingerprint.borrow_mut();
            let mut by_structural = self.by_structural.borrow_mut();
            // PERF: pre-reserve for appended arena entries to avoid repeated rehashes on large tables.
            by_fingerprint.reserve(end - start);
            by_structural.reserve(end - start);
            for index in start..end {
                let id = type_id_at(index);
                let ty = types.get(id);
                by_fingerprint
                    .entry(type_fingerprint(ty))
                    .or_default()
                    .push(id);
                if let Some(structural_key) = structural_type_bucket(types, ty) {
                    by_structural.entry(structural_key).or_default().push(id);
                }
            }
            self.indexed_len.set(end);
            changed = true;
        }
        if index_start < index_end {
            let mut by_index_hash = self.by_index_hash.borrow_mut();
            by_index_hash.reserve(index_end - index_start);
            for index in index_start..index_end {
                let id = index_id_at(index);
                by_index_hash
                    .entry(index_structural_fingerprint(types, types.get_index(id)))
                    .or_default()
                    .push(id);
            }
            self.indexed_index_len.set(index_end);
            changed = true;
        }
        changed
    }

    /// Catch up with the table before a lookup. An entry appended outside the indexed interning
    /// path can be a better bucket match than a memoized scan result, and can turn a memoized
    /// miss into a hit, so publishing one drops the memo.
    fn sync(&self, types: &TypeTable) {
        if self.publish_appended(types) {
            self.resolved.borrow_mut().clear();
            self.missed.borrow_mut().clear();
        }
    }

    /// Memoize the first accepted bucket candidate, then fall back to the structural bucket.
    ///
    /// `None` means no supported match was found, not that semantic equivalence is impossible.
    pub(super) fn find(&self, types: &TypeTable, candidate: &Type) -> Option<TypeId> {
        self.sync(types);
        if let Some(&resolution) = self.resolved.borrow().get(candidate) {
            return Some(resolution);
        }
        if self.missed.borrow().contains(candidate) {
            return None;
        }
        let fingerprint = type_fingerprint(candidate);
        let resolution = self
            .by_fingerprint
            .borrow()
            .get(&fingerprint)
            .into_iter()
            .flatten()
            .find_map(|&id| type_matches_candidate(types, id, candidate).then_some(id))
            .or_else(|| {
                // Equals-based matches can differ in child TypeId identity or
                // non-hash-consed IndexId from the fingerprint key; restrict
                // the fallback scan to candidates sharing the structural bucket.
                let structural_key = structural_type_bucket(types, candidate)?;
                self.by_structural
                    .borrow()
                    .get(&structural_key)
                    .into_iter()
                    .flatten()
                    .copied()
                    .find(|&id| type_matches_candidate(types, id, candidate))
            });
        if let Some(id) = resolution {
            self.resolved.borrow_mut().insert(candidate.clone(), id);
        } else {
            self.missed.borrow_mut().insert(candidate.clone());
        }
        resolution
    }

    /// Find an existing index entry matching `candidate` structurally in arena order.
    pub(super) fn find_index(&self, types: &TypeTable, candidate: &IndexExpr) -> Option<IndexId> {
        self.sync(types);
        let key = index_structural_fingerprint(types, candidate);
        self.by_index_hash
            .borrow()
            .get(&key)
            .into_iter()
            .flatten()
            .copied()
            .find(|&id| index_expr_matches(types, id, candidate))
    }

    /// Publish an interned candidate and invalidate misses that growth may have made obsolete.
    ///
    /// Earlier hits remain valid because this path only appends semantic nodes.
    pub(super) fn record_intern(&self, types: &TypeTable, candidate: &Type, id: TypeId) {
        self.publish_appended(types);
        self.missed.borrow_mut().clear();
        self.resolved.borrow_mut().insert(candidate.clone(), id);
    }
}

/// Convert a scan ordinal under the arena's existing u32-sized identity assumption.
pub(super) fn type_id_at(index: usize) -> TypeId {
    // TypeId is a u32 arena index by design (radix-types::types).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "TypeId is a u32 arena index by design"
    )]
    TypeId(index as u32)
}

/// Bucket key only: semantic candidate matching must still check every hash hit.
fn type_fingerprint(ty: &Type) -> u64 {
    let mut hasher = FxHasher::default();
    ty.hash(&mut hasher);
    hasher.finish()
}

/// Secondary structural bucket key consistent with `type_matches_candidate`.
///
/// Hashes only outer discriminant, lengths, exact `==` leaves, and structural `IndexExpr`
/// contents (never raw `TypeId` or `IndexId` handles). Returns `None` for variants that either
/// cannot match across different `type_fingerprint`s (no child `TypeId`/`IndexId`) or are not
/// supported by `type_matches_candidate`.
fn structural_type_bucket(types: &TypeTable, ty: &Type) -> Option<u64> {
    let mut hasher = FxHasher::default();
    std::mem::discriminant(ty).hash(&mut hasher);
    match ty {
        // Leaves without child TypeId/IndexId: a fingerprint miss proves no match exists.
        Type::Primitive(_)
        | Type::SizedNumeric(_, _)
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::Error => return None,
        // Variants not accepted by `type_matches_candidate`.
        Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::TensorEdgePolicy(_)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. }
        | Type::Rational => return None,
        Type::Map(_, _)
        | Type::Ledger(_, _)
        | Type::Array(_)
        | Type::Set(_)
        | Type::Promise(_)
        | Type::Cursor(_)
        | Type::Queue(_)
        | Type::Stack(_)
        | Type::Range(_, _)
        | Type::Option(_)
        | Type::Atomic(_)
        | Type::Complex(_)
        | Type::AsyncCursor(_, _)
        | Type::PromiseFailable(_, _) => {}
        Type::Record(fields) => {
            fields.len().hash(&mut hasher);
        }
        Type::Heap {
            element: _,
            capacity,
            direction,
        } => {
            direction.hash(&mut hasher);
            capacity.is_some().hash(&mut hasher);
            if let Some(cap) = capacity {
                hash_index_expr(types, *cap, &mut hasher);
            }
        }
        Type::Tensor(_, shape)
        | Type::Vector(_, shape)
        | Type::Matrix(_, shape)
        | Type::Sparse(_, shape) => {
            hash_index_expr(types, *shape, &mut hasher);
        }
        Type::RangedArray {
            element: _,
            min,
            max,
        } => {
            min.hash(&mut hasher);
            max.hash(&mut hasher);
        }
        Type::BoundedArray {
            element: _,
            capacity,
        }
        | Type::BoundedQueue {
            element: _,
            capacity,
        }
        | Type::BoundedStack {
            element: _,
            capacity,
        }
        | Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => {
            hash_index_expr(types, *capacity, &mut hasher);
        }
        Type::Ref(mode, _) => {
            mode.hash(&mut hasher);
        }
        Type::Alias(def, _) => {
            def.hash(&mut hasher);
        }
        Type::Func(sig) => {
            sig.params.len().hash(&mut hasher);
            sig.err.is_some().hash(&mut hasher);
            sig.is_async.hash(&mut hasher);
            sig.is_generator.hash(&mut hasher);
            for param in &sig.params {
                param.mode.hash(&mut hasher);
                param.optional.hash(&mut hasher);
                param.sponte.hash(&mut hasher);
            }
        }
        Type::Applied(_, args) => {
            args.len().hash(&mut hasher);
            for arg in args {
                match arg {
                    radix_types::AppliedArg::Type(_) => 0u8.hash(&mut hasher),
                    radix_types::AppliedArg::Size(index) => {
                        1u8.hash(&mut hasher);
                        hash_index_expr(types, *index, &mut hasher);
                    }
                    radix_types::AppliedArg::Policy(policy) => {
                        2u8.hash(&mut hasher);
                        policy.hash(&mut hasher);
                    }
                }
            }
        }
        Type::Union(members) | Type::Intersection(members) => {
            members.len().hash(&mut hasher);
        }
        Type::Tuple(elems) => {
            elems.len().hash(&mut hasher);
        }
        Type::Space(_) => {}
        Type::Point(space) | Type::Field { domain: space, .. } => {
            fn hash_space(types: &TypeTable, space: &radix_types::SpaceRef, hasher: &mut FxHasher) {
                std::mem::discriminant(space).hash(hasher);
                match space {
                    radix_types::SpaceRef::Named(_) => {}
                    radix_types::SpaceRef::Specialize { base, args } => {
                        hash_space(types, base, hasher);
                        args.len().hash(hasher);
                        for arg in args {
                            match arg {
                                radix_types::AppliedArg::Type(_) => 0u8.hash(hasher),
                                radix_types::AppliedArg::Size(index) => {
                                    1u8.hash(hasher);
                                    hash_index_expr(types, *index, hasher);
                                }
                                radix_types::AppliedArg::Policy(policy) => {
                                    2u8.hash(hasher);
                                    policy.hash(hasher);
                                }
                            }
                        }
                    }
                    radix_types::SpaceRef::Refine { base, span }
                    | radix_types::SpaceRef::Apply { base, span } => {
                        hash_space(types, base, hasher);
                        span.hash(hasher);
                    }
                    radix_types::SpaceRef::Mapping { domain, codomain } => {
                        hash_space(types, domain, hasher);
                        hash_space(types, codomain, hasher);
                    }
                    radix_types::SpaceRef::Binder {
                        op,
                        domain,
                        body,
                        span,
                    } => {
                        op.hash(hasher);
                        hash_space(types, domain, hasher);
                        hash_space(types, body, hasher);
                        span.hash(hasher);
                    }
                    radix_types::SpaceRef::Relation { left, right } => {
                        hash_space(types, left, hasher);
                        hash_space(types, right, hasher);
                    }
                    radix_types::SpaceRef::Binary { left, op, right } => {
                        hash_space(types, left, hasher);
                        op.hash(hasher);
                        hash_space(types, right, hasher);
                    }
                }
            }
            hash_space(types, space, &mut hasher);
            if let Type::Field { layout, .. } = ty {
                layout.hash(&mut hasher);
            }
        }
    }
    Some(hasher.finish())
}

/// Hash an `IndexExpr` structurally so terms accepted by `TypeTable::index_equals` always collide.
fn index_structural_fingerprint(types: &TypeTable, expr: &IndexExpr) -> u64 {
    let mut hasher = FxHasher::default();
    hash_index_expr_value(types, expr, &mut hasher);
    hasher.finish()
}

/// Hash an `IndexExpr` by ID so terms accepted by `TypeTable::index_equals` always collide.
fn hash_index_expr(types: &TypeTable, id: IndexId, hasher: &mut FxHasher) {
    hash_index_expr_value(types, types.get_index(id), hasher);
}

/// Hash an `IndexExpr` value structurally.
fn hash_index_expr_value(types: &TypeTable, expr: &IndexExpr, hasher: &mut FxHasher) {
    match expr {
        IndexExpr::Literal(value) => {
            0u8.hash(hasher);
            value.hash(hasher);
        }
        IndexExpr::Param(sym) => {
            1u8.hash(hasher);
            sym.hash(hasher);
        }
        IndexExpr::Runtime(origin) => {
            2u8.hash(hasher);
            origin.hash(hasher);
        }
        IndexExpr::Affine { base, offset } => {
            3u8.hash(hasher);
            offset.hash(hasher);
            hash_index_expr(types, *base, hasher);
        }
        IndexExpr::Divide { numerator, divisor } => {
            4u8.hash(hasher);
            divisor.hash(hasher);
            hash_index_expr(types, *numerator, hasher);
        }
        IndexExpr::Add { lhs, rhs } => {
            5u8.hash(hasher);
            hash_index_expr(types, *lhs, hasher);
            hash_index_expr(types, *rhs, hasher);
        }
        IndexExpr::Subtract { lhs, rhs } => {
            6u8.hash(hasher);
            hash_index_expr(types, *lhs, hasher);
            hash_index_expr(types, *rhs, hasher);
        }
        IndexExpr::Scale { base, factor } => {
            7u8.hash(hasher);
            factor.hash(hasher);
            hash_index_expr(types, *base, hasher);
        }
        IndexExpr::Infer(var) => {
            8u8.hash(hasher);
            var.hash(hasher);
        }
        IndexExpr::Unspecified => {
            9u8.hash(hasher);
        }
        IndexExpr::Tuple(dims) => {
            10u8.hash(hasher);
            dims.len().hash(hasher);
            for dim in dims {
                hash_index_expr(types, *dim, hasher);
            }
        }
        IndexExpr::LengthRange { .. } => {
            11u8.hash(hasher);
        }
    }
}
