use super::*;

impl TypeTable {
    /// Create a table with every primitive seeded and nothing else.
    ///
    /// Seeding runs in a fixed order, so the same primitive gets the same id
    /// in every table built this way; compound ids are table-local from there
    /// on.
    #[must_use]
    pub fn new() -> Self {
        let mut table = Self {
            types: Vec::new(),
            has_family_applications: false,
            intern_map: FxHashMap::default(),
            indices: Vec::new(),
            assoc_size_value_indices: FxHashMap::default(),
            primitives: FxHashMap::default(),
            unspecified_shape: None,
            interval_step_one: None,
            next_index_var: 0,
            next_policy_var: std::cell::Cell::new(0),
            policy_solutions: FxHashMap::default(),
            equals_memo: RefCell::new(FxHashMap::default()),
            assignable_memo: RefCell::new(FxHashMap::default()),
            find_equal_memo: RefCell::new(FxHashMap::default()),
            first_modular_word: None,
            first_authored_pages: None,
            first_authored_non_native_int: None,
            first_wide_int: None,
            first_authored_wide_int: None,
            first_over_128_int: None,
            first_authored_over_128_int: None,
            first_wide_bits: None,
            first_over_128_bits: None,
            authored_bits: 0,
            authored_page_width: false,
            default_record_holes: FxHashSet::default(),
            default_empty_record_holes: FxHashSet::default(),
            variant_parent: FxHashMap::default(),
            resolved_generic_calls: Vec::new(),
            ordering_contract: None,
            ordering_contract_bindings: handroll::FxHashSet::default(),
            closing_contract: None,
            sinking_contract: None,
            sinking_contract_bindings: handroll::FxHashSet::default(),
            field_walk_instance_names: FxHashMap::default(),
            field_walk_instance_templates: FxHashMap::default(),
            conversion_policy_verdicts: FxHashMap::default(),
            forwarded_builtin_policy_words: FxHashMap::default(),
            scaled_contractions: FxHashMap::default(),
            tensor_permutations: FxHashMap::default(),
            named_group_reductions: FxHashMap::default(),
            absence_aware_predicates: FxHashMap::default(),
            space_domains: FxHashMap::default(),
            space_mappings: FxHashMap::default(),
            space_relations: FxHashMap::default(),
            space_binders: FxHashMap::default(),
            space_binder_exprs: FxHashMap::default(),
            space_families: FxHashMap::default(),
            space_dependent_domains: FxHashMap::default(),
            space_method_bodies: FxHashMap::default(),
            space_applications: FxHashMap::default(),
            space_refinements: FxHashMap::default(),
            imported_space_refinements: FxHashMap::default(),
            reserved_space_refinements: FxHashSet::default(),
            next_imported_space_refinement: Some(u32::MAX),
        };

        for prim in REQUIRED_PRIMITIVES {
            let id = table.intern(Type::Primitive(prim));
            table.primitives.insert(prim, id);
        }

        table
    }

    /// Store a type in this table and return its local `TypeId`.
    ///
    /// Structurally equal types canonicalize to a single `TypeId` so that
    /// representation identity implies semantic equality. Lookup is O(1) via
    /// the content-addressed `Self::intern_map` (hash-cons). Identity uses
    /// derived `PartialEq` (strict structural, not [`equals`](Self::equals))
    /// because alias peeling and numeric coercion must not collapse distinct
    /// representations into one entry.
    ///
    /// Union and intersection members are sorted by `TypeId` ordinal before
    /// insertion so member-order-insensitive shapes share one arena entry.
    #[allow(clippy::cast_possible_truncation)]
    pub fn intern(&mut self, ty: Type) -> TypeId {
        if self.first_authored_wide_int.is_none()
            && let Some(width) = Self::wide_int_width(&ty)
        {
            self.first_authored_wide_int = Some(width);
        }
        if self.first_authored_over_128_int.is_none()
            && let Some(width) = Self::over_128_int_width(&ty)
        {
            self.first_authored_over_128_int = Some(width);
        }
        if let Type::Bits(width) = &ty {
            self.authored_bits |= Self::bits_mask(*width);
            self.authored_page_width |= *width == BitsWidth::Width(1024);
            if width.is_wide() && self.first_wide_bits.is_none() {
                self.first_wide_bits = Some(*width);
            }
            if width.is_over_128() && self.first_over_128_bits.is_none() {
                self.first_over_128_bits = Some(*width);
            }
        }
        self.intern_unmarked(ty)
    }

    /// Whether the page-block width was interned through the authored path.
    #[must_use]
    pub fn authored_page_width(&self) -> bool {
        self.authored_page_width
    }

    /// Intern the compiler-generated page-block carrier without marking it authored.
    pub fn page_block_carrier(&mut self) -> TypeId {
        self.intern_unmarked(Type::Bits(BitsWidth::Width(1024)))
    }

    // One `authored_bits` flag per raw-bits width `1..=64`: bit `W - 1`.
    pub(super) const fn bits_mask(width: BitsWidth) -> u64 {
        let bits = width.bits();
        if bits >= 1 && bits <= 64 {
            1_u64 << (bits - 1)
        } else {
            0
        }
    }

    /// The narrowest raw-bits width a module wrote through [`Self::intern`],
    /// `None` when only the `octeti` byte list (or nothing) names one. O(1)
    /// probe used by backend rejection.
    #[must_use]
    pub fn first_authored_bits(&self) -> Option<BitsWidth> {
        if self.authored_bits != 0 {
            let width = u16::try_from(self.authored_bits.trailing_zeros() + 1).ok()?;
            return BitsWidth::from_bits(width);
        }
        self.first_wide_bits
    }

    /// The narrowest non-byte-aligned raw-bits width (`bits[1]`..`bits[63]` excluding
    /// `8`, `16`, `32`) or wide raw-bits width (`> 64`) a module wrote through [`Self::intern`],
    /// or `None` when only `b8`, `b16`, `b32`, `b64` were authored. O(1) probe.
    #[must_use]
    pub fn first_non_byte_bits(&self) -> Option<BitsWidth> {
        const BYTE_MASK: u64 = (1_u64 << 7) | (1_u64 << 15) | (1_u64 << 31) | (1_u64 << 63);
        let non_byte = self.authored_bits & !BYTE_MASK;
        if non_byte != 0 {
            let width = u16::try_from(non_byte.trailing_zeros() + 1).ok()?;
            return BitsWidth::from_bits(width);
        }
        self.first_wide_bits
    }

    /// First interned wide raw-bits width (`> 64` bits), if any.
    #[must_use]
    pub fn first_wide_bits(&self) -> Option<BitsWidth> {
        self.first_wide_bits
    }

    /// First interned wide raw-bits width above 128 bits (`> 128`), if any.
    #[must_use]
    pub fn first_over_128_bits(&self) -> Option<BitsWidth> {
        self.first_over_128_bits
    }

    /// First non-byte-aligned raw-bits width excluding `{8, 16, 32, 64, 128}` (for targets
    /// like Rust that admit `b8`, `b16`, `b32`, `b64`, and `b128`).
    #[must_use]
    pub fn first_non_byte_up_to_128_bits(&self) -> Option<BitsWidth> {
        const BYTE_MASK: u64 = (1_u64 << 7) | (1_u64 << 15) | (1_u64 << 31) | (1_u64 << 63);
        let non_byte = self.authored_bits & !BYTE_MASK;
        if non_byte != 0 {
            let width = u16::try_from(non_byte.trailing_zeros() + 1).ok()?;
            return BitsWidth::from_bits(width);
        }
        let first_wide = self.first_wide_bits?;
        if first_wide.bits_u16() < 128 {
            return Some(first_wide);
        }
        self.types.iter().find_map(|ty| match ty {
            Type::Bits(width) if width.bits_u16() > 64 && width.bits_u16() < 128 => Some(*width),
            _ => None,
        })
    }

    /// Intern without recording an authored raw-bits width.
    ///
    /// [`Self::intern`] marks `authored_bits` so device gates can tell a
    /// source-written `bN` marker from compiler-seeded bits; the seeded byte
    /// element of the `octeti` list goes through here. Also records the first
    /// interned modular-word width for the O(1) backend probe.
    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn intern_unmarked(&mut self, ty: Type) -> TypeId {
        if matches!(&ty, Type::Point(space) | Type::Field { domain: space, .. } if space.has_application())
        {
            self.has_family_applications = true;
        }
        let ty = Self::canonicalize_for_intern(ty);
        if let Type::Point(space) | Type::Field { domain: space, .. } = &ty {
            crate::space::collect_space_refinement_spans(
                space,
                &mut self.reserved_space_refinements,
            );
        }
        if let Some(&id) = self.intern_map.get(&ty) {
            return id;
        }
        if self.first_modular_word.is_none()
            && let Type::ModularWord(width) = &ty
        {
            self.first_modular_word = Some(*width);
        }
        if self.first_authored_pages.is_none()
            && let Type::Pages { count } = &ty
        {
            self.first_authored_pages = Some(*count);
        }
        if self.first_authored_non_native_int.is_none()
            && let Some(width) = Self::non_native_int_width(&ty)
        {
            self.first_authored_non_native_int = Some(width);
        }
        if self.first_wide_int.is_none()
            && let Some(width) = Self::wide_int_width(&ty)
        {
            self.first_wide_int = Some(width);
        }
        if self.first_over_128_int.is_none()
            && let Some(width) = Self::over_128_int_width(&ty)
        {
            self.first_over_128_int = Some(width);
        }
        if self.first_wide_bits.is_none()
            && let Type::Bits(width) = &ty
            && width.is_wide()
        {
            self.first_wide_bits = Some(*width);
        }
        if self.first_over_128_bits.is_none()
            && let Type::Bits(width) = &ty
            && width.is_over_128()
        {
            self.first_over_128_bits = Some(*width);
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(ty.clone());
        self.intern_map.insert(ty, id);
        id
    }

    /// Width of the first interned modular-word type, if any.
    ///
    /// O(1) probe used by backend rejection.
    #[must_use]
    pub fn first_modular_word_width(&self) -> Option<NumericWidth> {
        self.first_modular_word
    }

    /// Page count of the first interned [`Type::Pages`] type, if any.
    ///
    /// O(1) probe used by backend rejection (`pages_gate`).
    #[must_use]
    pub fn first_authored_pages(&self) -> Option<IndexId> {
        self.first_authored_pages
    }

    pub(super) fn non_native_int_width(ty: &Type) -> Option<NumericWidth> {
        match ty {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_non_native_int() =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    pub(super) fn wide_int_width(ty: &Type) -> Option<NumericWidth> {
        match ty {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_wide_int() =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    pub(super) fn over_128_int_width(ty: &Type) -> Option<NumericWidth> {
        match ty {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_over_128_int() =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    /// First interned non-native integer width (`u1`..`u63`, `i2`..`i63` excluding
    /// `{8, 16, 32}`), if any.
    ///
    /// O(1) probe used by backend rejection (`non_native_int_gate`).
    #[must_use]
    pub fn first_authored_non_native_int(&self) -> Option<NumericWidth> {
        self.first_authored_non_native_int
    }

    /// First interned wide integer width (`> 64` bits), if any.
    #[must_use]
    pub fn first_wide_int(&self) -> Option<NumericWidth> {
        self.first_wide_int
    }

    /// First wide integer width the source authored, ignoring inferred
    /// arithmetic intermediates.
    #[must_use]
    pub fn first_authored_wide_int(&self) -> Option<NumericWidth> {
        self.first_authored_wide_int
    }

    /// First source-authored integer wider than 128 bits, ignoring inferred widths.
    #[must_use]
    pub fn first_authored_over_128_int(&self) -> Option<NumericWidth> {
        self.first_authored_over_128_int
    }

    /// First interned wide integer width above 128 bits (`> 128`), if any.
    #[must_use]
    pub fn first_over_128_int(&self) -> Option<NumericWidth> {
        self.first_over_128_int
    }

    /// First integer family outside the exact signed host intermediate carrier.
    #[must_use]
    pub fn first_unsupported_exact_int(&self) -> Option<NumericWidth> {
        self.types.iter().find_map(|ty| match ty {
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => Some(NumericWidth::Inf),
            Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(65..=128)) => None,
            _ => Self::wide_int_width(ty),
        })
    }

    /// First interned [`Type::PolicyFloat`] cell, if any.
    ///
    /// Linear scan used by backend gates: a target without a policy-float
    /// lowering fails closed on the presence of a cell, each with its own
    /// named issue.
    #[must_use]
    pub fn first_policy_float(&self) -> Option<(FloatPolicy, NumericWidth)> {
        self.types.iter().find_map(|ty| match ty {
            Type::PolicyFloat(policy, width) => Some((*policy, *width)),
            _ => None,
        })
    }

    /// First interned [`Type::SaturatingWord`] width, if any.
    ///
    /// Linear scan used by backend rejection (targets without a clamp lowering).
    #[must_use]
    pub fn first_saturating_word_width(&self) -> Option<NumericWidth> {
        self.types.iter().find_map(|ty| match ty {
            Type::SaturatingWord(width) => Some(*width),
            _ => None,
        })
    }

    /// Normalize a type for hash-cons insertion without changing semantic meaning.
    pub(super) fn canonicalize_for_intern(ty: Type) -> Type {
        match ty {
            Type::Union(mut members) => {
                members.sort_unstable_by_key(|id| id.0);
                Type::Union(members)
            }
            Type::Intersection(mut members) => {
                members.sort_unstable_by_key(|id| id.0);
                Type::Intersection(members)
            }
            other => other,
        }
    }

    /// Find an existing interned type by exact structural identity (the
    /// read-only twin of [`Self::intern`]).
    ///
    /// Unlike [`Self::find_equal`], this probes `intern_map` directly without
    /// peeling `Type::Alias` or applying numeric coercion, so immutable
    /// callers recover the exact `TypeId` that [`Self::intern`] produced.
    #[must_use]
    pub fn find_interned(&self, candidate: &Type) -> Option<TypeId> {
        match candidate {
            Type::Union(_) | Type::Intersection(_) => {
                let canonical = Self::canonicalize_for_intern(candidate.clone());
                self.intern_map.get(&canonical).copied()
            }
            _ => self.intern_map.get(candidate).copied(),
        }
    }

    /// Find an existing interned type that is semantically equal to `candidate`.
    ///
    /// Uses [`equals`](Self::equals) for comparison so alias peeling and numeric
    /// coercion are honored. Callers that hold `&TypeTable` (immutable) and
    /// cannot call [`intern`](Self::intern) use this to locate the canonical
    /// entry for a candidate constructed from existing child `TypeId`s.
    ///
    /// Results are memoized per candidate (**positive only**): the first
    /// semantic match is cached, so repeated queries for the same shape return
    /// O(1). The cache is valid for the lifetime of the table — the arena is
    /// append-only, so a cached match can never go stale. Misses are not cached
    /// because a later [`Self::intern`] may append a matching type.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_equal(&self, candidate: &Type) -> Option<TypeId> {
        // Shared probe borrow is scoped to this `if let`; it is dropped before
        // any mutable borrow below, and `type_equal` never re-enters
        // `find_equal`, so there is no `RefCell` double-borrow or reentrancy.
        if let Some(&cached) = self.find_equal_memo.borrow().get(candidate) {
            return Some(cached);
        }
        let found = self.types.iter().enumerate().find_map(|(index, existing)| {
            self.type_equal(existing, candidate)
                .then_some(TypeId(index as u32))
        });
        if let Some(id) = found {
            self.find_equal_memo
                .borrow_mut()
                .insert(candidate.clone(), id);
        }
        found
    }

    /// The interned type at `id`.
    ///
    /// # Panics
    ///
    /// Panics when `id` is out of bounds for this table. Ids come from this
    /// table's own allocation or from a validated snapshot, so a panic here
    /// means a foreign table's id or a corrupt one.
    #[must_use]
    pub fn get(&self, id: TypeId) -> &Type {
        &self.types[id.0 as usize]
    }

    /// Read-only access to the complete type arena, in stable `TypeId` order.
    #[must_use]
    pub fn types(&self) -> &[Type] {
        &self.types
    }

    /// Mark `var` as an inferred hole that a bare `{ field = value }` literal
    /// left without a type slot. The checker reads the mark to default the
    /// hole to a record shaped by the literal's fields.
    pub fn mark_default_record_hole(&mut self, var: InferVar) {
        self.default_record_holes.insert(var.0);
    }

    /// Whether `ty` is an inference hole marked by a bare `{ field = value }`
    /// literal (see [`Self::mark_default_record_hole`]). An explicit `_ { … }`
    /// hole is unmarked and keeps failing closed without an expected type.
    #[must_use]
    pub fn is_default_record_hole(&self, ty: TypeId) -> bool {
        matches!(self.get(ty), Type::Infer(var) if self.default_record_holes.contains(&var.0))
    }

    /// Whether `ty` is an inference hole marked by an explicit `record<*>`
    /// constructor, so its empty field list can infer the empty record type.
    #[must_use]
    pub fn is_default_empty_record_hole(&self, ty: TypeId) -> bool {
        matches!(self.get(ty), Type::Infer(var) if self.default_empty_record_holes.contains(&var.0))
    }

    /// Mark `var` as an explicit `record<*>` inference hole. Its empty field
    /// list uniquely determines the empty record type, unlike bare `{}`.
    pub fn mark_default_empty_record_hole(&mut self, var: InferVar) {
        self.default_empty_record_holes.insert(var.0);
    }

    /// Number of interned types, including the seeded primitives.
    #[must_use]
    pub fn type_count(&self) -> usize {
        self.types.len()
    }

    /// Capture the table-local semantic type arena for MIR image execution.
    #[must_use]
    pub fn snapshot(&self) -> TypeTableSnapshot {
        let mut projections: Vec<_> = self
            .assoc_size_value_indices
            .iter()
            .map(|(&path, &(base, index))| (path, base, index))
            .collect();
        projections.sort_by_key(|(path, _, _)| path.0);
        let mut policy_words: Vec<_> = self
            .forwarded_builtin_policy_words
            .iter()
            .map(|(&id, words)| (id, words.clone()))
            .collect();
        policy_words.sort_by_key(|(id, _)| *id);
        TypeTableSnapshot {
            forwarded_builtin_policy_words: policy_words,
            types: self.types.clone(),
            indices: self.indices.clone(),
            assoc_size_value_indices: projections,
            unspecified_shape: self.unspecified_shape,
            next_index_var: self.next_index_var,
            authored_bits: self.authored_bits,
            authored_page_width: self.authored_page_width,
            authored_over_128_int: Some(AuthoredOver128Int {
                first: self.first_authored_over_128_int,
            }),
            authored_wide_int: None,
        }
    }

    /// Retain the witnesses from a successful typecheck of this arena.
    pub fn record_policy_solutions(
        &mut self,
        inference: &crate::policy_inference::PolicyInference,
    ) {
        for index in 0..self.next_policy_var.get() {
            let var = crate::policy_inference::PolicyVar::from_index(index as usize);
            if let Some(witness @ (GenericPolicyArg::Policy(_) | GenericPolicyArg::Param(_))) =
                inference.witness(var)
            {
                self.policy_solutions.insert(var, witness);
            }
        }
    }

    /// Snapshot the full arena, substituting proven policy witnesses in old
    /// instantiation slots. The live arena remains append-only and the wire
    /// keeps every existing ID. Genuinely unsolved slots are left untouched.
    #[must_use]
    pub fn snapshot_with_resolved_policies(&self) -> TypeTableSnapshot {
        let mut snapshot = self.snapshot();
        if !self.policy_solutions.is_empty() {
            for ty in &mut snapshot.types {
                if let Type::Applied(_, arguments) = ty {
                    for argument in arguments {
                        if let AppliedArg::Policy(GenericPolicyArg::Infer(var)) = argument
                            && let Some(&witness) = self.policy_solutions.get(var)
                        {
                            *argument = AppliedArg::Policy(witness);
                        }
                    }
                }
            }
        }
        snapshot
    }

    /// Rebuild a type table from a serialized MIR image snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error if a required primitive type is missing or the
    /// unspecified-shape index is out of bounds or mis-typed.
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_snapshot(snapshot: TypeTableSnapshot) -> Result<Self, String> {
        if let Some(Some(width)) = snapshot.authored_over_128_int()
            && (!width.is_over_128_int()
                || !snapshot
                    .types
                    .iter()
                    .any(|ty| Self::over_128_int_width(ty) == Some(width)))
        {
            return Err("authored wide integer is absent from the type arena".to_owned());
        }
        let mut primitives = FxHashMap::default();
        for (index, ty) in snapshot.types.iter().enumerate() {
            if let Type::Primitive(prim) = ty {
                primitives.insert(*prim, TypeId(index as u32));
            }
        }
        for prim in REQUIRED_PRIMITIVES {
            if !primitives.contains_key(&prim) {
                return Err(format!("missing primitive type {prim:?}"));
            }
        }
        if let Some(shape) = snapshot.unspecified_shape {
            let Some(expr) = snapshot.indices.get(shape.0 as usize) else {
                return Err("unspecified shape index is out of bounds".to_owned());
            };
            if !matches!(expr, IndexExpr::Unspecified) {
                return Err(
                    "unspecified shape index does not reference an unspecified shape".to_owned(),
                );
            }
        }
        let types_len = snapshot.types.len();
        let indices_len = snapshot.indices.len();
        for (index, ty) in snapshot.types.iter().enumerate() {
            if !type_refs_in_bounds(ty, types_len, indices_len) {
                return Err(format!(
                    "snapshot type {index} references an out-of-bounds TypeId or IndexId"
                ));
            }
        }
        for (index, expr) in snapshot.indices.iter().enumerate() {
            if !index_refs_in_bounds(expr, indices_len) {
                return Err(format!(
                    "snapshot index {index} references an out-of-bounds IndexId"
                ));
            }
        }
        let mut assoc_size_value_indices = FxHashMap::default();
        for &(path, base, index) in &snapshot.assoc_size_value_indices {
            if path.0 == 0
                || base.0 == 0
                || path == DefId::INVALID
                || base == DefId::INVALID
                || !matches!(
                    snapshot.indices.get(index.0 as usize),
                    Some(IndexExpr::Param(_))
                )
                || assoc_size_value_indices
                    .insert(path, (base, index))
                    .is_some()
            {
                return Err("invalid associated-size value projection in snapshot".to_owned());
            }
        }
        let mut intern_map = FxHashMap::default();
        let mut first_modular_word = None;
        let mut first_authored_pages = None;
        let mut first_authored_non_native_int = None;
        let mut first_wide_int = None;
        let mut first_authored_wide_int = None;
        let mut first_over_128_int = None;
        let mut first_wide_bits = None;
        let mut first_over_128_bits = None;
        // The arena cannot tell an authored `b8` from the seeded `octeti` byte
        // list, so the snapshot carries which widths were authored.
        let authored_bits = snapshot.authored_bits;
        let authored_page_width = snapshot.authored_page_width;
        for (index, ty) in snapshot.types.iter().enumerate() {
            // First occupancy wins — matches historical linear-scan first match.
            intern_map.entry(ty.clone()).or_insert(TypeId(index as u32));
            if first_modular_word.is_none()
                && let Type::ModularWord(width) = ty
            {
                first_modular_word = Some(*width);
            }
            if first_authored_pages.is_none()
                && let Type::Pages { count } = ty
            {
                first_authored_pages = Some(*count);
            }
            if first_authored_non_native_int.is_none()
                && let Some(width) = Self::non_native_int_width(ty)
            {
                first_authored_non_native_int = Some(width);
            }
            if first_wide_int.is_none()
                && let Some(width) = Self::wide_int_width(ty)
            {
                first_wide_int = Some(width);
                // A snapshot's arena cannot tell an authored wide width from an
                // inferred one; refuse conservatively with the authored probe.
                first_authored_wide_int = Some(width);
            }
            if first_over_128_int.is_none()
                && let Some(width) = Self::over_128_int_width(ty)
            {
                first_over_128_int = Some(width);
            }
            if first_wide_bits.is_none()
                && let Type::Bits(width) = ty
                && width.is_wide()
            {
                first_wide_bits = Some(*width);
            }
            if first_over_128_bits.is_none()
                && let Type::Bits(width) = ty
                && width.is_over_128()
            {
                first_over_128_bits = Some(*width);
            }
        }
        if let Some(first) = snapshot.authored_wide_int {
            if let Some(width) = first
                && !snapshot
                    .types
                    .iter()
                    .any(|ty| Self::wide_int_width(ty) == Some(width))
            {
                return Err("snapshot authored-wide width is absent from the type arena".to_owned());
            }
            first_authored_wide_int = first;
        }
        let interval_step_one = snapshot
            .indices
            .iter()
            .position(|expr| matches!(expr, IndexExpr::Literal(1)))
            .map(|index| IndexId(index as u32));
        let mut reserved_space_refinements = FxHashSet::default();
        for ty in &snapshot.types {
            if let Type::Point(space) | Type::Field { domain: space, .. } = ty {
                crate::space::collect_space_refinement_spans(
                    space,
                    &mut reserved_space_refinements,
                );
            }
        }
        let has_family_applications = snapshot
            .types
            .iter()
            .any(|ty| matches!(ty, Type::Point(space) | Type::Field { domain: space, .. } if space.has_application()));
        Ok(Self {
            types: snapshot.types,
            has_family_applications,
            intern_map,
            indices: snapshot.indices,
            assoc_size_value_indices,
            primitives,
            unspecified_shape: snapshot.unspecified_shape,
            interval_step_one,
            next_index_var: snapshot.next_index_var,
            next_policy_var: std::cell::Cell::new(0),
            policy_solutions: FxHashMap::default(),
            equals_memo: RefCell::new(FxHashMap::default()),
            assignable_memo: RefCell::new(FxHashMap::default()),
            find_equal_memo: RefCell::new(FxHashMap::default()),
            first_modular_word,
            first_authored_pages,
            first_authored_non_native_int,
            first_wide_int,
            first_authored_wide_int,
            first_over_128_int,
            first_authored_over_128_int: snapshot
                .authored_over_128_int
                .map_or(first_over_128_int, |value| value.first),
            first_wide_bits,
            first_over_128_bits,
            authored_bits,
            authored_page_width,
            default_record_holes: FxHashSet::default(),
            default_empty_record_holes: FxHashSet::default(),
            variant_parent: FxHashMap::default(),
            resolved_generic_calls: Vec::new(),
            ordering_contract: None,
            ordering_contract_bindings: handroll::FxHashSet::default(),
            closing_contract: None,
            sinking_contract: None,
            sinking_contract_bindings: handroll::FxHashSet::default(),
            field_walk_instance_names: FxHashMap::default(),
            field_walk_instance_templates: FxHashMap::default(),
            conversion_policy_verdicts: FxHashMap::default(),
            forwarded_builtin_policy_words: snapshot
                .forwarded_builtin_policy_words
                .into_iter()
                .collect(),
            scaled_contractions: FxHashMap::default(),
            tensor_permutations: FxHashMap::default(),
            named_group_reductions: FxHashMap::default(),
            absence_aware_predicates: FxHashMap::default(),
            space_domains: FxHashMap::default(),
            space_mappings: FxHashMap::default(),
            space_relations: FxHashMap::default(),
            space_binders: FxHashMap::default(),
            space_binder_exprs: FxHashMap::default(),
            space_families: FxHashMap::default(),
            space_dependent_domains: FxHashMap::default(),
            space_method_bodies: FxHashMap::default(),
            space_applications: FxHashMap::default(),
            space_refinements: FxHashMap::default(),
            imported_space_refinements: FxHashMap::default(),
            reserved_space_refinements,
            next_imported_space_refinement: Some(u32::MAX),
        })
    }

    /// The seeded id of `prim`.
    ///
    /// Every [`Primitive`] variant is interned by [`Self::new`] and required
    /// by [`Self::from_snapshot`], so on any well-formed table the lookup is
    /// total and the id is stable across tables built the same way.
    ///
    /// # Panics
    ///
    /// Panics if the primitive was never seeded, which cannot happen on a
    /// table built through [`Self::new`] or [`Self::from_snapshot`].
    #[must_use]
    pub fn primitive(&self, prim: Primitive) -> TypeId {
        self.primitives[&prim]
    }

    /// Intern one compiler-owned tensor edge-policy marker type. These marker
    /// types select `limes` behavior and have no runtime value representation.
    pub fn tensor_edge_policy(&mut self, policy: BuiltinTensorEdgePolicy) -> TypeId {
        self.intern(Type::TensorEdgePolicy(policy))
    }

    /// Read a builtin edge-policy marker from a type identity, peeling aliases.
    #[must_use]
    pub fn tensor_edge_policy_kind(&self, id: TypeId) -> Option<BuiltinTensorEdgePolicy> {
        let mut resolved = id;
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = self.get(resolved) {
            if !seen.insert(resolved) {
                return None;
            }
            resolved = *inner;
        }
        match self.get(resolved) {
            Type::TensorEdgePolicy(policy) => Some(*policy),
            _ => None,
        }
    }

    /// Whether a type contains a compiler-owned policy marker anywhere in its
    /// value shape. Such markers may select intrinsic behavior but cannot be
    /// stored, passed as values, or nested inside runtime payloads.
    #[must_use]
    pub fn contains_tensor_edge_policy(&self, id: TypeId) -> bool {
        fn visit(types: &TypeTable, id: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
            if !seen.insert(id) {
                return false;
            }
            let child = |child, seen: &mut FxHashSet<TypeId>| visit(types, child, seen);
            match types.get(id) {
                Type::TensorEdgePolicy(_) => true,
                Type::Array(inner)
                | Type::Queue(inner)
                | Type::Stack(inner)
                | Type::Set(inner)
                | Type::Promise(inner)
                | Type::Cursor(inner)
                | Type::Atomic(inner)
                | Type::Complex(inner)
                | Type::Range(inner, _)
                | Type::Option(inner)
                | Type::Ref(_, inner)
                | Type::Alias(_, inner) => child(*inner, seen),
                Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. }
                | Type::BoundedQueue { element, .. }
                | Type::BoundedStack { element, .. }
                | Type::Heap { element, .. }
                | Type::Tensor(element, _)
                | Type::Vector(element, _)
                | Type::Matrix(element, _)
                | Type::Sparse(element, _) => child(*element, seen),
                Type::Map(key, value)
                | Type::Ledger(key, value)
                | Type::PromiseFailable(key, value)
                | Type::AsyncCursor(key, value) => child(*key, seen) || child(*value, seen),
                Type::Record(fields) => fields.values().any(|field| child(*field, seen)),
                Type::Func(sig) => {
                    child(sig.ret, seen)
                        || sig.err.is_some_and(|err| child(err, seen))
                        || sig.params.iter().any(|param| child(param.ty, seen))
                        || sig.type_params.iter().any(|param| {
                            matches!(&param.default, Some(SemanticGenericParamDefault::Type(ty)) if child(*ty, seen))
                        })
                }
                Type::Applied(base, args) => {
                    child(*base, seen)
                        || args.iter().any(|arg| {
                            matches!(arg, AppliedArg::Type(ty) if child(*ty, seen))
                        })
                }
                Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                    members.iter().any(|member| child(*member, seen))
                }
                Type::Point(space) | Type::Field { domain: space, .. } => {
                    fn space_visit(
                        types: &TypeTable,
                        space: &SpaceRef,
                        seen: &mut FxHashSet<TypeId>,
                    ) -> bool {
                        match space {
                            SpaceRef::Named(_) => false,
                            SpaceRef::Specialize { base, args } => {
                                space_visit(types, base, seen)
                                    || args.iter().any(|arg| {
                                        matches!(arg, AppliedArg::Type(ty) if visit(types, *ty, seen))
                                    })
                            }
                            SpaceRef::Refine { base, .. } | SpaceRef::Apply { base, .. } => space_visit(types, base, seen),
                            SpaceRef::Mapping { domain: left, codomain: right }
                            | SpaceRef::Binder { domain: left, body: right, .. }
                            | SpaceRef::Binary { left, right, .. } | SpaceRef::Relation { left, right } => {
                                space_visit(types, left, seen) || space_visit(types, right, seen)
                            }
                        }
                    }
                    space_visit(types, space, seen)
                        || matches!(types.get(id), Type::Field { element, .. } if child(*element, seen))
                }
                Type::Rational
                | Type::Primitive(_)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::BoundedBytes { .. }
                | Type::SizedNumeric(_, _)
                | Type::Bits(_)
                | Type::Pages { .. }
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
                | Type::SizedInstant(_)
                | Type::Struct(_)
                | Type::Enum(_)
                | Type::Interface(_)
                | Type::Space(_)
                | Type::Param(_)
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Error => false,
            }
        }
        visit(self, id, &mut FxHashSet::default())
    }

    /// Whether a type contains a family application whose witness is unresolved.
    #[must_use]
    pub fn contains_family_application(&self, id: TypeId) -> bool {
        if !self.has_family_applications {
            return false;
        }
        if !matches!(
            self.get(id),
            Type::Point(_)
                | Type::Field { .. }
                | Type::Array(_)
                | Type::Queue(_)
                | Type::Stack(_)
                | Type::Set(_)
                | Type::Promise(_)
                | Type::Cursor(_)
                | Type::Atomic(_)
                | Type::Complex(_)
                | Type::Range(_, _)
                | Type::Option(_)
                | Type::Ref(_, _)
                | Type::Alias(_, _)
                | Type::Tensor(_, _)
                | Type::Vector(_, _)
                | Type::Matrix(_, _)
                | Type::Sparse(_, _)
                | Type::BoundedArray { .. }
                | Type::RangedArray { .. }
                | Type::BoundedQueue { .. }
                | Type::BoundedStack { .. }
                | Type::Heap { .. }
                | Type::Map(_, _)
                | Type::Ledger(_, _)
                | Type::PromiseFailable(_, _)
                | Type::AsyncCursor(_, _)
                | Type::Record(_)
                | Type::Func(_)
                | Type::Applied(_, _)
                | Type::Union(_)
                | Type::Tuple(_)
                | Type::Intersection(_)
        ) {
            return false;
        }
        fn visit(types: &TypeTable, id: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
            if !seen.insert(id) {
                return false;
            }
            let child = |id, seen: &mut FxHashSet<TypeId>| visit(types, id, seen);
            fn space_visit(
                types: &TypeTable,
                space: &SpaceRef,
                seen: &mut FxHashSet<TypeId>,
            ) -> bool {
                match space {
                    SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => true,
                    SpaceRef::Named(_) => false,
                    SpaceRef::Specialize { base, args } => {
                        space_visit(types, base, seen)
                            || args.iter().any(
                                |arg| matches!(arg, AppliedArg::Type(t) if visit(types, *t, seen)),
                            )
                    }
                    SpaceRef::Refine { base, .. } => space_visit(types, base, seen),
                    SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | SpaceRef::Binary { left, right, .. }
                    | SpaceRef::Relation { left, right } => {
                        space_visit(types, left, seen) || space_visit(types, right, seen)
                    }
                }
            }
            match types.get(id) {
                Type::Point(space) => space_visit(types, space, seen),
                Type::Field { domain, element, .. } => space_visit(types, domain, seen) || child(*element, seen),
                Type::Array(t) | Type::Queue(t) | Type::Stack(t) | Type::Set(t)
                | Type::Promise(t) | Type::Cursor(t) | Type::Atomic(t) | Type::Complex(t)
                | Type::Range(t, _) | Type::Option(t) | Type::Ref(_, t) | Type::Alias(_, t)
                | Type::Tensor(t, _) | Type::Vector(t, _) | Type::Matrix(t, _) | Type::Sparse(t, _)
                | Type::BoundedArray { element: t, .. } | Type::RangedArray { element: t, .. }
                | Type::BoundedQueue { element: t, .. } | Type::BoundedStack { element: t, .. }
                | Type::Heap { element: t, .. } => child(*t, seen),
                Type::Map(a, b) | Type::Ledger(a, b) | Type::PromiseFailable(a, b)
                | Type::AsyncCursor(a, b) => child(*a, seen) || child(*b, seen),
                Type::Record(fields) => fields.values().any(|t| child(*t, seen)),
                Type::Func(sig) => child(sig.ret, seen)
                    || sig.err.is_some_and(|t| child(t, seen))
                    || sig.params.iter().any(|p| child(p.ty, seen))
                    || sig.type_params.iter().any(|p| matches!(&p.default, Some(SemanticGenericParamDefault::Type(t)) if child(*t, seen))),
                Type::Applied(base, args) => child(*base, seen) || args.iter().any(|arg|
                    matches!(arg, AppliedArg::Type(t) if child(*t, seen))),
                Type::Union(ts) | Type::Tuple(ts) | Type::Intersection(ts) =>
                    ts.iter().any(|t| child(*t, seen)),
                _ => false,
            }
        }
        visit(self, id, &mut FxHashSet::default())
    }

    /// Canonical sort key for union-member dedup.
    ///
    /// `Vec::dedup_by(equals)` only removes **adjacent** equals-equal members,
    /// so the sort must place semantically-equal members next to each other.
    /// The raw `TypeId` ordinal does not do that: a `typus` alias and the type
    /// it resolves to are distinct arena entries whose ordinals can be
    /// separated by unrelated members (aliases are interned during resolve,
    /// after the low-ordinal primitives), even though
    /// [`TypeTable::equals`] peels aliases.
    ///
    /// The key is the member with its top-level alias chain fully peeled,
    /// plus the `numerus` ↔ `numerus<i64>` / `fractus` ↔ `fractus<f64>`
    /// coercion pairs mapped to their primitive spelling (mirroring the
    /// coercion arms in `type_equal`). Key identity refines `equals` in the
    /// direction the sort needs: `equals(a, b)` implies `key(a) == key(b)`,
    /// so every equals-true pair ends up adjacent and the subsequent
    /// `dedup_by(equals)` removes all but the first. The converse need not
    /// hold — same-key members that are not `equals`-equal are merely
    /// adjacent and are kept by `equals`.
    ///
    /// The alias peel terminates by cycle detection (a visited set), not a
    /// fixed hop bound: acyclic chains of any depth peel fully — matching the
    /// unbounded peel in [`equals`](Self::equals), so `equals(a, b)` implies
    /// `key(a) == key(b)` is STRUCTURAL for all acyclic inputs. A cyclic
    /// chain terminates on the first revisited `TypeId` (resolution rejects
    /// alias cycles with SEM007 before lowering reaches this point; the
    /// guard is structural rather than a depth heuristic). O(alias-depth)
    /// per member.
    #[must_use]
    pub fn union_member_sort_key(&self, id: TypeId) -> TypeId {
        let mut resolved = id;
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = self.get(resolved) {
            if !seen.insert(resolved) {
                break;
            }
            resolved = *inner;
        }
        match self.get(resolved) {
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::I64) => {
                self.primitive(Primitive::Int)
            }
            Type::Primitive(Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => {
                self.primitive(Primitive::Unsigned)
            }
            Type::Primitive(Primitive::Decimal)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::D64) => {
                self.primitive(Primitive::Decimal)
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
                self.primitive(Primitive::Float)
            }
            _ => resolved,
        }
    }

    /// The interned [`Type::Struct`] entry for `def_id`, if this table holds one.
    ///
    /// Nominal entries are interned when a `genus` declaration is resolved,
    /// so `None` means the declaration was never lowered into this table.
    /// Linear scan over the arena.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_struct(&self, def_id: DefId) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::Struct(found) if *found == def_id).then_some(TypeId(index as u32))
        })
    }
}
