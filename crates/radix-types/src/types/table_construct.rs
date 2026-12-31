use super::*;

impl TypeTable {
    /// Find an existing `lista<T>` id for the given element type, if one was interned.
    #[must_use]
    pub fn find_array(&self, element: TypeId) -> Option<TypeId> {
        self.intern_map.get(&Type::Array(element)).copied()
    }

    /// Return an existing or freshly interned `lista<T>` id.
    pub fn ensure_array(&mut self, element: TypeId) -> TypeId {
        self.find_array(element)
            .unwrap_or_else(|| self.array(element))
    }

    /// Rebuild a resolved union, removing its uninhabited members.
    ///
    /// Call only after union diagnostics have been checked. An empty input is
    /// preserved for callers that use it as an unresolved or erroneous shape.
    pub fn union_absorb_never(&mut self, mut members: Vec<TypeId>) -> TypeId {
        let never = self.primitive(Primitive::Never);
        if members.iter().any(|&member| !self.equals(member, never)) {
            members.retain(|&member| !self.equals(member, never));
        }
        if members.len() == 1
            || (!members.is_empty() && members.iter().all(|&m| self.equals(m, never)))
        {
            members[0]
        } else {
            self.intern(Type::Union(members))
        }
    }

    /// Allocate `T ∪ nihil` as an optional type.
    pub fn option(&mut self, inner: TypeId) -> TypeId {
        self.intern(Type::Option(inner))
    }

    /// Intern a structural record from named fields.
    ///
    /// Field order is not part of the identity: records hash in sorted key
    /// order and compare by name lookup, so declarations differing only in
    /// field order share one entry.
    pub fn record(&mut self, fields: impl IntoIterator<Item = (LexSymbol, TypeId)>) -> TypeId {
        self.intern(Type::Record(fields.into_iter().collect()))
    }

    /// Intern an ordered positional aggregate (`iuncta`); element order is
    /// significant, unlike record fields.
    pub fn tuple(&mut self, elements: Vec<TypeId>) -> TypeId {
        self.intern(Type::Tuple(elements))
    }

    /// Find an existing interned tuple with exactly these elements, in order.
    ///
    /// Read-only companion of [`Self::tuple`] for callers holding `&self`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_tuple(&self, elements: &[TypeId]) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::Tuple(existing) if existing == elements)
                .then_some(TypeId(index as u32))
        })
    }

    /// Intern the empty tuple as the unit type.
    pub fn unit(&mut self) -> TypeId {
        self.find_tuple(&[])
            .unwrap_or_else(|| self.tuple(Vec::new()))
    }

    /// If `ty` is a nullable carrier (`T ∪ nihil` union or `Option<T>`), return
    /// the non-null payload type. Alias chains are traversed. Returns `None` for
    /// non-nullable types, unions whose non-null arm count is not exactly one,
    /// or cyclic Alias chains (fail-closed).
    #[must_use]
    pub fn nullable_inner(&self, ty: TypeId) -> Option<TypeId> {
        let mut seen = FxHashSet::default();
        self.nullable_inner_with_seen(ty, &mut seen)
    }

    /// Path-local Alias cycle guard for [`Self::nullable_inner`].
    ///
    /// `seen` tracks `Type::Alias` nodes on the current peel path. Insert before
    /// descending; a second encounter of the same `TypeId` means a cycle and
    /// returns `None` instead of overflowing the stack.
    pub(super) fn nullable_inner_with_seen(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> Option<TypeId> {
        match self.get(ty) {
            Type::Option(inner) => Some(*inner),
            Type::Union(members) => {
                let nihil = self.primitive(Primitive::None);
                if !members.iter().any(|m| self.equals(*m, nihil)) {
                    return None;
                }
                let others: Vec<TypeId> = members
                    .iter()
                    .copied()
                    .filter(|member| !self.equals(*member, nihil))
                    .collect();
                (others.len() == 1).then_some(others[0])
            }
            Type::Alias(_, inner) => {
                if !seen.insert(ty) {
                    return None;
                }
                let inner = *inner;
                self.nullable_inner_with_seen(inner, seen)
            }
            _ => None,
        }
    }

    /// Intern an access-discipline wrapper ([`Type::Ref`]) around `inner`.
    ///
    /// This is how a `ref`/`mut`/`own`/`copy` fact is stored; see
    /// [`SemanticMutability`] for the disciplines. Prefer
    /// [`Self::access_marker`] when starting from the marker spelling.
    pub fn reference(&mut self, mutability: SemanticMutability, inner: TypeId) -> TypeId {
        self.intern(Type::Ref(mutability, inner))
    }

    /// Intern an access-discipline marker wrapping `inner`.
    pub fn access_marker(&mut self, marker: AccessMarker, inner: TypeId) -> TypeId {
        self.reference(marker.mutability(), inner)
    }

    /// Peel aliases and at most one access-marker wrapper.
    ///
    /// Returns the marker fact (if present) and the carrier payload. Used by
    /// mode-scoped checks so payload typing stays independent of `ref`/`mut`/`own`.
    #[must_use]
    pub fn peel_access_marker(&self, ty: TypeId) -> (Option<AccessMarker>, TypeId) {
        let mut id = ty;
        let mut marker = None;
        loop {
            match self.get(id) {
                Type::Alias(_, inner) => id = *inner,
                Type::Ref(mutability, inner) if marker.is_none() => {
                    marker = Some(mutability.access_marker());
                    id = *inner;
                }
                _ => return (marker, id),
            }
        }
    }

    /// The member type of a by-value pair of identical binary float scalars.
    /// A borrowed tuple or a tuple containing references may alias storage.
    #[must_use]
    pub fn binary_float_pair_member(&self, ty: TypeId) -> Option<TypeId> {
        let (None, ty) = self.peel_access_marker(ty) else {
            return None;
        };
        let Type::Tuple(members) = self.get(ty) else {
            return None;
        };
        let [a, b] = members.as_slice() else {
            return None;
        };
        let (None, member) = self.peel_access_marker(*a) else {
            return None;
        };
        (*a == *b
            && matches!(
                self.get(member),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(
                        Primitive::Float,
                        NumericWidth::F16
                            | NumericWidth::BF16
                            | NumericWidth::F32
                            | NumericWidth::F64
                    )
            ))
        .then_some(*a)
    }

    /// Whether `ty` carries a declared `ref` access fact.
    #[must_use]
    pub fn is_ref_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Ref))
    }

    /// Whether `ty` carries a declared `mut` access fact.
    #[must_use]
    pub fn is_mut_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Mut))
    }

    /// Whether `ty` carries a declared `mut` or `own` access fact.
    #[must_use]
    pub fn is_mut_or_own_view(&self, ty: TypeId) -> bool {
        matches!(
            self.peel_access_marker(ty).0,
            Some(AccessMarker::Mut | AccessMarker::Own)
        )
    }

    /// Whether `ty` is a declared `own` destination (`own` / `penes`).
    ///
    /// `copy` elaborates to `own` but is a different acquisition event, so it
    /// is not an own-bind destination.
    #[must_use]
    pub fn is_own_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Own))
    }

    /// Whether `ty` is a declared duplicate-then-own acquisition (`copy`).
    #[must_use]
    pub fn is_copy_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Copy))
    }

    /// Whether `ty` is an exclusive value that transfers on own-bind.
    ///
    /// `copy` elaborates to `own`, so a copy binding is a transferable
    /// source. Unmarked / `ref` / `mut` are not.
    #[must_use]
    pub fn is_exclusive_value(&self, ty: TypeId) -> bool {
        matches!(
            self.peel_access_marker(ty).0,
            Some(AccessMarker::Own | AccessMarker::Copy)
        )
    }

    /// Whether `ty` is an aliasing container.
    ///
    /// Bounded explicit-value buffers are excluded. Use
    /// [`Self::binds_by_sharing`] when deciding unmarked binding behavior.
    /// Aliases peel; access markers do not. Register-class vectors and
    /// matrices are values without container handles.
    #[must_use]
    pub fn is_aliasing_container(&self, ty: TypeId) -> bool {
        match self.get(ty) {
            Type::Alias(_, inner) => self.is_aliasing_container(*inner),
            Type::Array(_)
            | Type::RangedArray { max: None, .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::Heap { capacity: None, .. }
            | Type::Map(..)
            | Type::Ledger(..)
            | Type::Set(_)
            | Type::Tensor(..)
            | Type::Sparse(..)
            | Type::Pages { .. } => true,
            _ => false,
        }
    }

    /// Whether `ty` is a bounded buffer: a fixed-capacity list, an upper-bounded
    /// length-range list, a bounded byte buffer, a bounded `queue`/`stack`,
    /// or a `pages[N]` buffer. Aliases and one access marker peel
    /// ([`Self::peel_access_marker`]); an open upper bound is not fixed storage.
    /// Unbounded collections, immutable `string[N]`/`ascii[N]` values, scalars,
    /// register-class `vector`/`matrix` values and maps are not bounded buffers.
    #[must_use]
    pub fn is_bounded_buffer(&self, ty: TypeId) -> bool {
        let (_, carrier) = self.peel_access_marker(ty);
        match self.get(carrier) {
            Type::Alias(_, inner) => self.is_bounded_buffer(*inner),
            Type::BoundedArray { .. } | Type::RangedArray { max: Some(_), .. } => true,
            Type::BoundedBytes { .. } => true,
            Type::BoundedQueue { .. } => true,
            Type::BoundedStack { .. } => true,
            Type::Pages { .. } => true,
            _ => false,
        }
    }

    /// Whether `ty` is a fixed-length text carrier (`string[N]` or `ascii[N]`).
    /// Aliases and one access marker peel.
    #[must_use]
    pub fn is_bounded_text(&self, ty: TypeId) -> bool {
        let (_, carrier) = self.peel_access_marker(ty);
        match self.get(carrier) {
            Type::Alias(_, inner) => self.is_bounded_text(*inner),
            Type::BoundedString { .. } | Type::BoundedAscii { .. } => true,
            _ => false,
        }
    }

    /// Whether `ty` belongs to the bounded explicit-value family. Aliases and
    /// access markers peel; unrelated fixed-capacity Pages are excluded.
    #[must_use]
    pub fn is_explicit_value(&self, ty: TypeId) -> bool {
        self.is_explicit_value_inner(ty, false, false, &mut FxHashSet::default())
    }

    /// Explicit values also remain explicit when wrapped in an option.
    #[must_use]
    pub fn is_explicit_value_through_option(&self, ty: TypeId) -> bool {
        self.is_explicit_value_inner(ty, true, false, &mut FxHashSet::default())
    }

    pub(super) fn is_explicit_value_inner(
        &self,
        ty: TypeId,
        through_option: bool,
        marked: bool,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match self.get(ty) {
            Type::Alias(_, inner) => {
                self.is_explicit_value_inner(*inner, through_option, marked, seen)
            }
            Type::Ref(_, inner) if !marked => {
                self.is_explicit_value_inner(*inner, through_option, true, seen)
            }
            Type::BoundedArray { .. }
            | Type::RangedArray { max: Some(_), .. }
            | Type::BoundedBytes { .. }
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. } => true,
            _ if through_option => self
                .nullable_inner(ty)
                .is_some_and(|inner| self.is_explicit_value_inner(inner, true, false, seen)),
            _ => false,
        }
    }

    /// [`Self::is_aliasing_container`] peeled through `T ∪ nihil`.
    #[must_use]
    pub fn is_aliasing_container_through_option(&self, ty: TypeId) -> bool {
        self.is_aliasing_container(ty)
            || self
                .nullable_inner(ty)
                .is_some_and(|inner| self.is_aliasing_container_through_option(inner))
    }

    /// Whether `ty` is a register-class `vector`/`matrix` value: lanes held
    /// directly, with no storage handle, so every store copies the whole value
    /// (`b ← a` copies, like a scalar). Aliases peel; an option of one is not
    /// one (the option carries the cell).
    #[must_use]
    pub fn is_register_class_value(&self, ty: TypeId) -> bool {
        match self.get(ty) {
            Type::Alias(_, inner) => self.is_register_class_value(*inner),
            Type::Vector(..) | Type::Matrix(..) => true,
            _ => false,
        }
    }

    /// Whether an unmarked bind of `ty` shares its source's storage instead of
    /// taking a value of its own.
    ///
    /// This independently excludes bounded explicit values. Register-class
    /// values also copy rather than share; Pages and unbounded containers
    /// remain sharing.
    #[must_use]
    pub fn binds_by_sharing(&self, ty: TypeId) -> bool {
        self.is_aliasing_container(ty) && !self.is_explicit_value(ty)
    }

    /// [`Self::binds_by_sharing`] peeled through `T ∪ nihil`: an unmarked bind
    /// of an optional container aliases the container place through the
    /// option, and an optional register-class value still copies.
    #[must_use]
    pub fn binds_by_sharing_through_option(&self, ty: TypeId) -> bool {
        self.binds_by_sharing(ty)
            || self
                .nullable_inner(ty)
                .is_some_and(|inner| self.binds_by_sharing_through_option(inner))
    }

    /// Silent values reject `ref`/`mut`/`own`/`copy` markers: the widthless
    /// scalars, and the register-class `vector`/`matrix` (a `vector` binds by
    /// copy like a scalar, and `ref` is refused as for scalars).
    ///
    /// Referential types (collections, buffers, `textus`/`octeti`, tensors,
    /// genus instances) keep the marker. Aliases peel. Inference holes do not
    /// reject — the carrier is not yet known.
    #[must_use]
    pub fn is_scalar_for_access_marker(&self, ty: TypeId) -> bool {
        match self.get(ty) {
            Type::Alias(_, inner) => self.is_scalar_for_access_marker(*inner),
            Type::Primitive(prim) => matches!(
                prim,
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Decimal
                    | Primitive::Bool
                    | Primitive::None
                    | Primitive::Void
                    | Primitive::Never
                    | Primitive::Instant
            ),
            Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::SizedNumeric(_, _)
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
            | Type::Complex(_)
            | Type::Rational
            | Type::SizedInstant(_) => true,
            _ => false,
        }
    }

    /// Intern the host rational type.
    pub fn rational(&mut self) -> TypeId {
        self.intern(Type::Rational)
    }

    /// Allocate a `lista<T>` semantic collection.
    pub fn array(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Array(element))
    }

    /// Allocate a `lista<T, magnitudo N>` bounded array. Distinct from unbounded [`Type::Array`].
    ///
    /// A bounded list of raw bits (`b8`), including aliases, is the bounded byte buffer and
    /// lowers to [`Type::BoundedOcteti`]; every other element type interns a
    /// [`Type::BoundedArray`].
    pub fn bounded_array(&mut self, element: TypeId, capacity: IndexId) -> TypeId {
        let mut carrier = element;
        if matches!(self.get(carrier), Type::Alias(..)) {
            let mut seen = FxHashSet::default();
            while seen.insert(carrier) {
                match self.get(carrier) {
                    Type::Alias(_, inner) => carrier = *inner,
                    _ => break,
                }
            }
        }
        if matches!(self.get(carrier), Type::Bits(BitsWidth::B8)) {
            return self.bounded_octeti(capacity);
        }
        self.intern(Type::BoundedArray { element, capacity })
    }

    /// Allocate a `lista<T, magnitudo lo…hi>` length range. The range is
    /// inclusive and `max` is `None` for no upper end. A range that is
    /// `0…∞` *is* [`Type::Array`] and `0…N` *is* the bounded list, so the
    /// sugar forms keep one identity.
    pub fn ranged_array(&mut self, element: TypeId, min: u64, max: Option<u64>) -> TypeId {
        match (min, max) {
            (0, None) => self.array(element),
            (0, Some(max)) => {
                let capacity = self.intern_index(IndexExpr::Literal(max));
                self.bounded_array(element, capacity)
            }
            _ => self.intern(Type::RangedArray { element, min, max }),
        }
    }

    /// Allocate an unbounded `queue<T>` collection.
    pub fn queue(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Queue(element))
    }

    /// Allocate a bounded `queue<T, N>` collection.
    pub fn bounded_queue(&mut self, element: TypeId, capacity: IndexId) -> TypeId {
        self.intern(Type::BoundedQueue { element, capacity })
    }

    /// Allocate an unbounded `stack<T>` collection.
    pub fn stack(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Stack(element))
    }

    /// Allocate a bounded `stack<T, N>` collection.
    pub fn bounded_stack(&mut self, element: TypeId, capacity: IndexId) -> TypeId {
        self.intern(Type::BoundedStack { element, capacity })
    }

    /// Allocate a `heap<T[, size N][, via asc | desc]>` priority queue.
    /// `capacity` is `None` for the unbounded form and `direction` carries the
    /// pop order (ascending is the family default).
    pub fn heap(
        &mut self,
        element: TypeId,
        capacity: Option<IndexId>,
        direction: HeapDirection,
    ) -> TypeId {
        self.intern(Type::Heap {
            element,
            capacity,
            direction,
        })
    }

    /// Allocate a `textus<N>` bounded Unicode buffer.
    pub fn bounded_textus(&mut self, capacity: IndexId) -> TypeId {
        let capacity = if matches!(self.get_index(capacity), IndexExpr::Literal(1)) {
            self.interval_step_one()
        } else {
            capacity
        };
        self.intern(Type::BoundedString { capacity })
    }

    /// Allocate an `ascii<N>` bounded ASCII buffer.
    pub fn bounded_ascii(&mut self, capacity: IndexId) -> TypeId {
        let capacity = if matches!(self.get_index(capacity), IndexExpr::Literal(1)) {
            self.interval_step_one()
        } else {
            capacity
        };
        self.intern(Type::BoundedAscii { capacity })
    }

    /// Allocate a `lista<b8, magnitudo N>` bounded byte buffer.
    pub fn bounded_octeti(&mut self, capacity: IndexId) -> TypeId {
        self.intern(Type::BoundedBytes { capacity })
    }

    /// Allocate a `tabula<K, V>` semantic collection.
    pub fn map(&mut self, key: TypeId, value: TypeId) -> TypeId {
        self.intern(Type::Map(key, value))
    }

    /// Allocate a `tabulae<K, V>` ledger (an insertion-ordered map).
    pub fn ledger(&mut self, key: TypeId, value: TypeId) -> TypeId {
        self.intern(Type::Ledger(key, value))
    }

    /// Allocate a `copia<T>` semantic collection.
    pub fn set(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Set(element))
    }

    /// Allocate a `promissum<T>` semantic collection.
    pub fn promissum(&mut self, inner: TypeId) -> TypeId {
        self.intern(Type::Promise(inner))
    }

    /// Allocate a promise, canonicalizing an uninhabited alternate channel away.
    pub fn promissum_failable(&mut self, success: TypeId, alternate: TypeId) -> TypeId {
        if self.equals(alternate, self.primitive(Primitive::Never)) {
            self.promissum(success)
        } else {
            self.intern(Type::PromiseFailable(success, alternate))
        }
    }

    /// Allocate a `cursor<T>` semantic collection.
    pub fn cursor(&mut self, inner: TypeId) -> TypeId {
        self.intern(Type::Cursor(inner))
    }

    /// Allocate an async cursor semantic stream with item and alternate channels.
    pub fn async_cursor(&mut self, item: TypeId, alternate: TypeId) -> TypeId {
        self.intern(Type::AsyncCursor(item, alternate))
    }

    /// Allocate a fresh `IndexVar` for surface `_` / inference holes in types.
    pub fn fresh_index_infer_var(&mut self) -> crate::index::IndexVar {
        let var = crate::index::IndexVar(self.next_index_var);
        self.next_index_var += 1;
        var
    }

    /// Allocate a fresh `PolicyVar` for surface `via _` policy inference holes.
    pub fn fresh_policy_var(&self) -> crate::policy_inference::PolicyVar {
        crate::policy_inference::PolicyVar::from_index(
            self.next_policy_var.replace(self.next_policy_var.get() + 1) as usize,
        )
    }

    /// Append an index expression and return its arena id.
    ///
    /// Index expressions are not hash-consed: structurally equal expressions
    /// get distinct ids, and [`Self::index_equals`] is the structural
    /// comparison. There is intentionally no lookup path.
    #[allow(clippy::cast_possible_truncation)]
    pub fn intern_index(&mut self, expr: IndexExpr) -> IndexId {
        let id = IndexId(self.indices.len() as u32);
        self.indices.push(expr);
        id
    }

    /// The index expression at `id`.
    ///
    /// # Panics
    ///
    /// Panics when `id` is out of bounds for this table's index arena.
    #[must_use]
    pub fn get_index(&self, id: IndexId) -> &IndexExpr {
        &self.indices[id.0 as usize]
    }

    /// Look up an already-interned `IndexExpr::Affine { base, offset }` whose
    /// base matches `target_base` directly or structurally, without mutating the arena.
    #[must_use]
    pub fn find_affine_index(&self, target_base: IndexId, target_offset: i128) -> Option<IndexId> {
        let want_base = self.get_index(target_base);
        self.indices
            .iter()
            .enumerate()
            .find_map(|(i, expr)| match expr {
                IndexExpr::Affine { base, offset }
                    if *offset == target_offset
                        && (*base == target_base || self.get_index(*base) == want_base) =>
                {
                    u32::try_from(i).ok().map(IndexId)
                }
                _ => None,
            })
    }

    /// Look up an already-interned `IndexExpr::Unspecified` handle without mutating the arena.
    #[must_use]
    pub fn find_unspecified_index(&self) -> Option<IndexId> {
        self.indices.iter().enumerate().find_map(|(i, expr)| {
            matches!(expr, IndexExpr::Unspecified)
                .then(|| u32::try_from(i).ok().map(IndexId))
                .flatten()
        })
    }

    /// Number of interned index expressions.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Allocate the memoized unspecified-shape marker (`IndexExpr::Unspecified`).
    ///
    /// Used by interface index snapshots and unsupported-type lowering where a
    /// shape slot has no concrete value.
    pub fn unspecified_shape(&mut self) -> IndexId {
        if let Some(id) = self.unspecified_shape {
            return id;
        }
        let id = self.intern_index(IndexExpr::Unspecified);
        self.unspecified_shape = Some(id);
        id
    }

    /// Allocate a rank-0 shape `[]`.
    pub fn rank0_shape(&mut self) -> IndexId {
        self.intern_index(IndexExpr::Tuple(Vec::new()))
    }

    /// Allocate a `tensor<T, Figura>` semantic collection.
    pub fn tensor_with_shape(&mut self, element: TypeId, shape: IndexId) -> TypeId {
        self.intern(Type::Tensor(element, shape))
    }

    /// Allocate a `vector<T, size N>` semantic register vector.
    pub fn vector_with_width(&mut self, element: TypeId, width: IndexId) -> TypeId {
        self.intern(Type::Vector(element, width))
    }

    /// Allocate a `matrix<T, [R, C]>` semantic register matrix.
    pub fn matrix_with_shape(&mut self, element: TypeId, shape: IndexId) -> TypeId {
        self.intern(Type::Matrix(element, shape))
    }

    /// Allocate a `sparsa<T, Figura>` semantic collection.
    pub fn sparsa_with_shape(&mut self, element: TypeId, shape: IndexId) -> TypeId {
        self.intern(Type::Sparse(element, shape))
    }

    /// Allocate an `atomic<T>` storage-sensitive cell type.
    pub fn atomic(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Atomic(element))
    }

    /// Allocate a nominal computational space identity (`spatium`).
    pub fn space(&mut self, def_id: DefId) -> TypeId {
        self.intern(Type::Space(def_id))
    }

    /// Allocate a `punctum<S>` / `point<S>` type over a resolved space reference.
    pub fn point(&mut self, space: SpaceRef) -> TypeId {
        self.intern(Type::Point(space))
    }

    /// Substitute `space` witness parameters inside a [`SpaceRef`], rewriting
    /// nested `Specialize` domain witnesses (`Type::Space`) and `Type::Point`
    /// arguments while leaving `Type::Param` and `IndexId` slots untouched.
    pub fn substitute_space_ref_witnesses(
        &mut self,
        space: &SpaceRef,
        space_witnesses: &FxHashMap<DefId, SpaceRef>,
    ) -> SpaceRef {
        if space_witnesses.is_empty() {
            return space.clone();
        }
        match space {
            SpaceRef::Named(def_id) => space_witnesses
                .get(def_id)
                .cloned()
                .unwrap_or_else(|| SpaceRef::Named(*def_id)),
            SpaceRef::Specialize { base, args } => {
                let base = self.substitute_space_ref_witnesses(base, space_witnesses);
                let args = args
                    .iter()
                    .map(|arg| match *arg {
                        AppliedArg::Type(ty) => {
                            AppliedArg::Type(self.substitute_space_family_type(
                                ty,
                                space_witnesses,
                                &FxHashMap::default(),
                            ))
                        }
                        other => other,
                    })
                    .collect();
                SpaceRef::Specialize {
                    base: Box::new(base),
                    args,
                }
            }
            SpaceRef::Refine { base, span } => SpaceRef::Refine {
                base: Box::new(self.substitute_space_ref_witnesses(base, space_witnesses)),
                span: *span,
            },
            SpaceRef::Apply { base, span } => SpaceRef::Apply {
                base: Box::new(self.substitute_space_ref_witnesses(base, space_witnesses)),
                span: *span,
            },
            SpaceRef::Mapping { domain, codomain } => SpaceRef::Mapping {
                domain: Box::new(self.substitute_space_ref_witnesses(domain, space_witnesses)),
                codomain: Box::new(self.substitute_space_ref_witnesses(codomain, space_witnesses)),
            },
            SpaceRef::Binder {
                op,
                domain,
                body,
                span,
            } => SpaceRef::Binder {
                op: *op,
                domain: Box::new(self.substitute_space_ref_witnesses(domain, space_witnesses)),
                body: Box::new(self.substitute_space_ref_witnesses(body, space_witnesses)),
                span: *span,
            },
            SpaceRef::Binary { left, op, right } => SpaceRef::Binary {
                left: Box::new(self.substitute_space_ref_witnesses(left, space_witnesses)),
                op: *op,
                right: Box::new(self.substitute_space_ref_witnesses(right, space_witnesses)),
            },
            SpaceRef::Relation { left, right } => SpaceRef::Relation {
                left: Box::new(self.substitute_space_ref_witnesses(left, space_witnesses)),
                right: Box::new(self.substitute_space_ref_witnesses(right, space_witnesses)),
            },
        }
    }

    /// Substitute `space` witnesses (`DefId -> SpaceRef`) and `point` type
    /// parameters (`LexSymbol -> TypeId`) independently without introducing
    /// implicit links between the two parameter kinds.
    pub fn substitute_space_family_type(
        &mut self,
        ty: TypeId,
        space_witnesses: &FxHashMap<DefId, SpaceRef>,
        point_witnesses: &FxHashMap<LexSymbol, TypeId>,
    ) -> TypeId {
        match self.get(ty).clone() {
            Type::Param(sym) => point_witnesses.get(&sym).copied().unwrap_or(ty),
            Type::Space(def_id) => match space_witnesses.get(&def_id) {
                Some(SpaceRef::Named(target)) => self.space(*target),
                _ => ty,
            },
            Type::Point(space) => {
                let space = self.substitute_space_ref_witnesses(&space, space_witnesses);
                self.point(space)
            }
            Type::Field {
                domain,
                element,
                layout,
            } => {
                let domain = self.substitute_space_ref_witnesses(&domain, space_witnesses);
                let element =
                    self.substitute_space_family_type(element, space_witnesses, point_witnesses);
                self.intern(Type::Field {
                    domain,
                    element,
                    layout,
                })
            }
            Type::Ref(mode, inner) => {
                let inner =
                    self.substitute_space_family_type(inner, space_witnesses, point_witnesses);
                self.intern(Type::Ref(mode, inner))
            }
            Type::Option(inner) => {
                let inner =
                    self.substitute_space_family_type(inner, space_witnesses, point_witnesses);
                self.option(inner)
            }
            Type::Tuple(members) => {
                let members = members
                    .into_iter()
                    .map(|m| self.substitute_space_family_type(m, space_witnesses, point_witnesses))
                    .collect();
                self.intern(Type::Tuple(members))
            }
            Type::Array(inner) => {
                let inner =
                    self.substitute_space_family_type(inner, space_witnesses, point_witnesses);
                self.intern(Type::Array(inner))
            }
            _ => ty,
        }
    }

    /// Structural equality for computational space references inside [`Type::Point`].
    #[must_use]
    pub fn space_refs_equal(&self, a: &SpaceRef, b: &SpaceRef) -> bool {
        let mut visited = FxHashSet::default();
        self.space_refs_equal_inner(a, b, &mut visited, 0)
    }

    fn space_refs_equal_inner(
        &self,
        a: &SpaceRef,
        b: &SpaceRef,
        visited: &mut FxHashSet<(SpaceRef, SpaceRef)>,
        depth: usize,
    ) -> bool {
        if depth >= 128 {
            return false;
        }
        if let (Some((a_left, a_right)), Some((b_left, b_right))) = (
            self.direct_relation_endpoints(a),
            self.direct_relation_endpoints(b),
        ) {
            return self.space_refs_equal_inner(a_left, b_left, visited, depth + 1)
                && self.space_refs_equal_inner(a_right, b_right, visited, depth + 1);
        }
        match (a, b) {
            (SpaceRef::Apply { span: a_span, .. }, SpaceRef::Apply { span: b_span, .. }) => {
                self.space_application_compatibility(*a_span, *b_span)
                    == crate::SpaceFamilyCompatibility::Equivalent
            }
            (SpaceRef::Apply { .. }, _) | (_, SpaceRef::Apply { .. }) => false,
            (SpaceRef::Named(a_def), SpaceRef::Named(b_def)) if a_def == b_def => true,
            (a_ref, b_ref)
                if self.resolve_space_binder_spec(a_ref).is_some()
                    && self.resolve_space_binder_spec(b_ref).is_some() =>
            {
                if !visited.insert((a_ref.clone(), b_ref.clone())) {
                    return false;
                }
                let (Some(sa), Some(sb)) = (
                    self.resolve_space_binder_spec(a_ref),
                    self.resolve_space_binder_spec(b_ref),
                ) else {
                    return false;
                };
                if sa.op != sb.op
                    || !self.space_refs_equal_inner(&sa.domain, &sb.domain, visited, depth + 1)
                {
                    return false;
                }
                match (&sa.body_fiber, &sb.body_fiber) {
                    (
                        Some(crate::SpaceBinderFiber::Constant(ca)),
                        Some(crate::SpaceBinderFiber::Constant(cb)),
                    ) => self.space_refs_equal_inner(ca, cb, visited, depth + 1),
                    (
                        Some(crate::SpaceBinderFiber::ConstantDomain { domain: da, .. }),
                        Some(crate::SpaceBinderFiber::ConstantDomain { domain: db, .. }),
                    ) => {
                        let (Ok(ab), Ok(ba)) = (
                            da.set_operation(db, radix_syntax::SpaceBinOp::Difference, self),
                            db.set_operation(da, radix_syntax::SpaceBinOp::Difference, self),
                        ) else {
                            return false;
                        };
                        matches!(
                            (ab.metrics(self), ba.metrics(self)),
                            (Ok(ab_m), Ok(ba_m))
                                if matches!(
                                    (&ab_m.cardinality, &ba_m.cardinality),
                                    (
                                        crate::SpaceCardinality::Exact(l),
                                        crate::SpaceCardinality::Exact(r)
                                    ) if *l == crate::space_count::SpaceCount::ZERO
                                        && *r == crate::space_count::SpaceCount::ZERO
                                )
                        )
                    }
                    (
                        Some(crate::SpaceBinderFiber::Family {
                            root_def_id: ra,
                            generic_args: ga,
                            binder_param_index: ia,
                            ..
                        }),
                        Some(crate::SpaceBinderFiber::Family {
                            root_def_id: rb,
                            generic_args: gb,
                            binder_param_index: ib,
                            ..
                        }),
                    ) => {
                        ra == rb
                            && ia == ib
                            && ga.len() == gb.len()
                            && ga
                                .iter()
                                .zip(gb.iter())
                                .all(|(x, y)| self.applied_args_equal(*x, *y))
                    }
                    (None, None) => {
                        sa.span == sb.span
                            && self.space_refs_equal_inner(&sa.body, &sb.body, visited, depth + 1)
                    }
                    _ => false,
                }
            }
            (SpaceRef::Named(a_def), SpaceRef::Named(b_def)) => a_def == b_def,
            (
                SpaceRef::Specialize {
                    base: a_base,
                    args: a_args,
                },
                SpaceRef::Specialize {
                    base: b_base,
                    args: b_args,
                },
            ) => {
                a_args.len() == b_args.len()
                    && self.space_refs_equal_inner(a_base, b_base, visited, depth + 1)
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a_arg, b_arg)| self.applied_args_equal(*a_arg, *b_arg))
            }
            (
                SpaceRef::Refine {
                    base: a_base,
                    span: a_span,
                },
                SpaceRef::Refine {
                    base: b_base,
                    span: b_span,
                },
            ) => {
                a_span == b_span && self.space_refs_equal_inner(a_base, b_base, visited, depth + 1)
            }
            (
                SpaceRef::Mapping {
                    domain: a_domain,
                    codomain: a_codomain,
                },
                SpaceRef::Mapping {
                    domain: b_domain,
                    codomain: b_codomain,
                },
            ) => {
                self.space_refs_equal_inner(a_domain, b_domain, visited, depth + 1)
                    && self.space_refs_equal_inner(a_codomain, b_codomain, visited, depth + 1)
            }
            (
                SpaceRef::Relation {
                    left: a_left,
                    right: a_right,
                },
                SpaceRef::Relation {
                    left: b_left,
                    right: b_right,
                },
            ) => {
                self.space_refs_equal_inner(a_left, b_left, visited, depth + 1)
                    && self.space_refs_equal_inner(a_right, b_right, visited, depth + 1)
            }
            (
                SpaceRef::Binary {
                    left: a_left,
                    op: a_op,
                    right: a_right,
                },
                SpaceRef::Binary {
                    left: b_left,
                    op: b_op,
                    right: b_right,
                },
            ) => {
                a_op == b_op
                    && self.space_refs_equal_inner(a_left, b_left, visited, depth + 1)
                    && self.space_refs_equal_inner(a_right, b_right, visited, depth + 1)
            }
            _ => false,
        }
    }

    /// Allocate a `complex<T>` (`la`: `complexus<T>`) value type.
    ///
    /// Canonicalizes bare `Primitive::Fractus` to `SizedNumeric(Fractus, F64)` so
    /// `cf64`, `complex<f64>`, `complex<float>`, and `complex<float[11, 52]>` share
    /// a single `TypeId`.
    pub fn complex(&mut self, component: TypeId) -> TypeId {
        let canonical = match self.get(component) {
            Type::Primitive(Primitive::Float) => {
                self.sized_numeric(Primitive::Float, NumericWidth::F64)
            }
            _ => component,
        };
        self.intern(Type::Complex(canonical))
    }

    /// Component float type of `complex<T>`, peeling type aliases.
    #[must_use]
    pub fn complex_component(&self, ty: TypeId) -> Option<TypeId> {
        match self.get(ty) {
            Type::Complex(component) => Some(*component),
            Type::Alias(_, inner) => self.complex_component(*inner),
            _ => None,
        }
    }

    /// Concrete [`FloatFormat`] of a `complex<T>` component, when `T` is a concrete binary float.
    #[must_use]
    pub fn complex_float_format(&self, ty: TypeId) -> Option<crate::FloatFormat> {
        let component = self.complex_component(ty)?;
        self.binary_float_format(component)
    }

    /// Concrete [`FloatFormat`] of a bare binary float type (`f16`, `bf16`, `f32`, `f64`,
    /// `float[S, E, M]`, or bare `fractus`), peeling aliases. Returns `None` for non-floats,
    /// policy/ranged wrappers, and symbolic floats.
    #[must_use]
    pub fn binary_float_format(&self, ty: TypeId) -> Option<crate::FloatFormat> {
        match self.get(ty) {
            Type::Alias(_, inner) => self.binary_float_format(*inner),
            Type::Primitive(Primitive::Float) => Some(crate::FloatFormat::F64),
            Type::SizedNumeric(Primitive::Float, width) => width.float_format(),
            _ => None,
        }
    }

    /// Whether two index expressions describe the same compile-time term.
    ///
    /// Structural, not id-based: index expressions are not hash-consed, so
    /// equal terms usually hold different ids. Recurses through affine bases,
    /// exact divisions and tuple dimensions; different surface forms are
    /// never equal (for example a literal is not an affine offset of it).
    #[must_use]
    pub fn index_equals(&self, a: IndexId, b: IndexId) -> bool {
        if a == b {
            return true;
        }
        match (self.get_index(a), self.get_index(b)) {
            (IndexExpr::Literal(la), IndexExpr::Literal(lb)) => la == lb,
            (IndexExpr::Param(pa), IndexExpr::Param(pb)) => pa == pb,
            (IndexExpr::Runtime(a), IndexExpr::Runtime(b)) => a == b,
            (
                IndexExpr::Affine {
                    base: a_base,
                    offset: a_offset,
                },
                IndexExpr::Affine {
                    base: b_base,
                    offset: b_offset,
                },
            ) => a_offset == b_offset && self.index_equals(*a_base, *b_base),
            (
                IndexExpr::Divide {
                    numerator: a_numerator,
                    divisor: a_divisor,
                },
                IndexExpr::Divide {
                    numerator: b_numerator,
                    divisor: b_divisor,
                },
            ) => a_divisor == b_divisor && self.index_equals(*a_numerator, *b_numerator),
            (
                IndexExpr::Add {
                    lhs: a_lhs,
                    rhs: a_rhs,
                },
                IndexExpr::Add {
                    lhs: b_lhs,
                    rhs: b_rhs,
                },
            )
            | (
                IndexExpr::Subtract {
                    lhs: a_lhs,
                    rhs: a_rhs,
                },
                IndexExpr::Subtract {
                    lhs: b_lhs,
                    rhs: b_rhs,
                },
            ) => self.index_equals(*a_lhs, *b_lhs) && self.index_equals(*a_rhs, *b_rhs),
            (
                IndexExpr::Scale {
                    base: a_base,
                    factor: a_factor,
                },
                IndexExpr::Scale {
                    base: b_base,
                    factor: b_factor,
                },
            ) => a_factor == b_factor && self.index_equals(*a_base, *b_base),
            (IndexExpr::Infer(va), IndexExpr::Infer(vb)) => va == vb,
            (IndexExpr::Unspecified, IndexExpr::Unspecified) => true,
            (IndexExpr::Tuple(a_dims), IndexExpr::Tuple(b_dims)) => {
                a_dims.len() == b_dims.len()
                    && a_dims
                        .iter()
                        .zip(b_dims.iter())
                        .all(|(a_dim, b_dim)| self.index_equals(*a_dim, *b_dim))
            }
            _ => false,
        }
    }

    /// Allocate an `intervallum<T>` interval over bound type `T` with step 1.
    pub fn intervallum(&mut self, bound: TypeId) -> TypeId {
        let step = self.interval_step_one();
        self.intervallum_with_step(bound, step)
    }

    /// Allocate an `intervallum<T, S>` interval with a compile-time step index.
    ///
    /// An explicit step of `Literal(1)` canonicalizes to the same interned
    /// step as [`Self::intervallum`], so both spellings share one `TypeId`.
    pub fn intervallum_with_step(&mut self, bound: TypeId, step: IndexId) -> TypeId {
        let step = if matches!(self.get_index(step), IndexExpr::Literal(1)) {
            self.interval_step_one()
        } else {
            step
        };
        self.intern(Type::Range(bound, step))
    }

    /// Intern (once) and return the shared `Literal(1)` step index.
    pub(super) fn interval_step_one(&mut self) -> IndexId {
        if let Some(id) = self.interval_step_one {
            return id;
        }
        let id = self.intern_index(IndexExpr::Literal(1));
        self.interval_step_one = Some(id);
        id
    }

    /// Allocate a sized `numerus<W>` / `fractus<W>` primitive.
    pub fn sized_numeric(&mut self, prim: Primitive, width: NumericWidth) -> TypeId {
        self.intern(Type::SizedNumeric(prim, width))
    }

    /// Allocate a plain integer width the checker inferred from an exact
    /// arithmetic interval, not one the source authored.
    ///
    /// A target without a suitable carrier must refuse inferred wide values too;
    /// [`Self::sized_numeric`] additionally records source-authored widths.
    pub fn inferred_int(&mut self, width: NumericWidth) -> TypeId {
        self.intern_unmarked(Type::SizedNumeric(Primitive::Int, width))
    }

    /// Intern a concrete parameterized integer, or return `None` for a static
    /// symbolic extent. Invalid or non-static extents are rejected.
    pub fn concrete_parameterized_integer(
        &mut self,
        width: IndexId,
        signed: bool,
    ) -> Result<Option<TypeId>, WidthLowerIssue> {
        let width = NumericWidth::parameterized_integer_index(width, signed, self)?;
        Ok(width.map(|width| self.sized_numeric(Primitive::Int, width)))
    }

    /// Allocate a ranged integer cell (`policy<W, lo…hi>`, inclusive ends).
    ///
    /// A range that is the whole width interns as the plain form the range
    /// abbreviates: `trapping<u8, 0…255>` is `u8`, `saturating<u8, 0…255>` is
    /// `saturating<u8>`, `wrapping<u8, 0…255>` is `wrapping<u8>`. Callers have
    /// already checked that `lo ≼ hi` lies inside the width's range.
    pub fn ranged_int(
        &mut self,
        policy: IntPolicy,
        width: NumericWidth,
        lo: i128,
        hi: i128,
    ) -> TypeId {
        if width.integer_range() == Some((lo, hi)) {
            return match policy {
                IntPolicy::Trapping => self.sized_numeric(Primitive::Int, width),
                IntPolicy::Wrapping => self.intern(Type::ModularWord(width)),
                IntPolicy::Saturating => self.intern(Type::SaturatingWord(width)),
            };
        }
        // The plain form the cell refines is interned with it, so a read-only
        // checker can find it again (`ranged_int_base_existing`).
        if let Some((width_lo, width_hi)) = width.integer_range() {
            self.ranged_int(policy, width, width_lo, width_hi);
        }
        self.intern(Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        })
    }

    /// Allocate a ranged integer cell whose inclusive ends are size-witness
    /// index terms.
    ///
    /// Both ends literal delegates to [`Self::ranged_int`], keeping one concrete
    /// representation for fully static ranges. Any other pair interns
    /// [`Type::WitnessRangedInt`]; identity is the policy, width and the two
    /// index terms compared structurally by [`Self::index_equals`].
    pub fn witness_ranged_int(
        &mut self,
        policy: IntPolicy,
        width: NumericWidth,
        lo: IndexId,
        hi: IndexId,
    ) -> TypeId {
        if let (IndexExpr::Literal(lo_value), IndexExpr::Literal(hi_value)) =
            (self.get_index(lo), self.get_index(hi))
        {
            return self.ranged_int(policy, width, i128::from(*lo_value), i128::from(*hi_value));
        }
        // The plain form the cell refines is interned with it, so a read-only
        // checker can find it again (`ranged_int_base_existing`).
        if let Some((width_lo, width_hi)) = width.integer_range() {
            self.ranged_int(policy, width, width_lo, width_hi);
        }
        self.intern(Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        })
    }

    /// The policy, width and inclusive index ends of a witness ranged integer
    /// cell, aliases peeled. `None` for concrete ranged cells and every other
    /// type.
    #[must_use]
    pub fn witness_ranged_parts(
        &self,
        ty: TypeId,
    ) -> Option<(IntPolicy, NumericWidth, IndexId, IndexId)> {
        match self.get(ty) {
            Type::WitnessRangedInt {
                policy,
                width,
                lo,
                hi,
            } => Some((*policy, *width, *lo, *hi)),
            Type::Alias(_, inner) => self.witness_ranged_parts(*inner),
            _ => None,
        }
    }

    /// The policy, width and inclusive range of a ranged integer cell, aliases
    /// peeled. `None` for every other type, including the plain forms.
    #[must_use]
    pub fn ranged_int_parts(&self, ty: TypeId) -> Option<(IntPolicy, NumericWidth, i128, i128)> {
        match self.get(ty) {
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => Some((*policy, *width, *lo, *hi)),
            Type::Alias(_, inner) => self.ranged_int_parts(*inner),
            _ => None,
        }
    }

    /// The plain type a ranged integer refines: `u8` for a trapping cell,
    /// `wrapping<u8>` or `saturating<u8>` otherwise. Any other type is itself.
    ///
    /// WHY: arithmetic is exact and a range applies only at a store, so a value
    /// read from a ranged cell computes as its width.
    pub fn ranged_int_base(&mut self, ty: TypeId) -> TypeId {
        let parts = self
            .ranged_int_parts(ty)
            .map(|(policy, width, _, _)| (policy, width))
            .or_else(|| {
                self.witness_ranged_parts(ty)
                    .map(|(policy, width, _, _)| (policy, width))
            });
        match parts {
            Some((policy, width)) => {
                let (lo, hi) = width.integer_range().unwrap_or((0, 0));
                self.ranged_int(policy, width, lo, hi)
            }
            None => ty,
        }
    }

    /// [`Self::ranged_int_base`] for a read-only caller. Every ranged cell is
    /// interned together with the plain form it refines, so the lookup finds
    /// it; a type that is not a ranged cell is itself.
    #[must_use]
    pub fn ranged_int_base_existing(&self, ty: TypeId) -> TypeId {
        let Some((policy, width)) = self
            .ranged_int_parts(ty)
            .map(|(policy, width, _, _)| (policy, width))
            .or_else(|| {
                self.witness_ranged_parts(ty)
                    .map(|(policy, width, _, _)| (policy, width))
            })
        else {
            return ty;
        };
        let candidate = match policy {
            IntPolicy::Trapping => Type::SizedNumeric(Primitive::Int, width),
            IntPolicy::Wrapping => Type::ModularWord(width),
            IntPolicy::Saturating => Type::SaturatingWord(width),
        };
        self.find_equal(&candidate).unwrap_or(ty)
    }
}
