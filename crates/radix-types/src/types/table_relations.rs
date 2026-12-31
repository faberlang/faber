use super::*;

impl TypeTable {
    /// Allocate a raw-bits `bN` type.
    pub fn bits(&mut self, width: BitsWidth) -> TypeId {
        self.intern(Type::Bits(width))
    }

    /// Allocate a 4 KiB page-aligned buffer `paginae[N]` / `pN` type.
    pub fn pages(&mut self, count: IndexId) -> TypeId {
        self.intern(Type::Pages { count })
    }

    /// Allocate `lista<b8>`, the type the retired `octeti` word, the
    /// `|de ad be ef|` literal and `insere` of a file produce.
    pub fn octeti_list(&mut self) -> TypeId {
        // Seeded without marking the width: the byte list is the host-carried
        // `octeti` word, not an authored `b8` (device gates key on the latter).
        let byte = self.intern_unmarked(Type::Bits(BitsWidth::B8));
        self.array(byte)
    }

    /// Allocate a ranged float cell (`trapping|saturating<W, lo…hi>`).
    ///
    /// Endpoints are stored as `f64` bits after rounding to `width`; negative zero is
    /// canonicalized to positive zero. Range validation belongs to `resolve_ranged_float`.
    pub fn ranged_float(
        &mut self,
        policy: FloatPolicy,
        width: NumericWidth,
        lo: f64,
        hi: f64,
        hi_inclusive: bool,
    ) -> TypeId {
        let round = |value: f64| {
            if !value.is_finite() {
                return value;
            }
            if let Some(format) = width.float_format() {
                if format.is_exponent_only() {
                    return if value == 0.0 { 0.0 } else { value };
                }
                let rounded = format.round_f64(value);
                return if rounded == 0.0 { 0.0 } else { rounded };
            }
            if value == 0.0 { 0.0 } else { value }
        };
        // Always intern the plain policy-float form beside a ranged cell so a
        // read-only checker can find it again (`ranged_float_base_existing`).
        self.intern(Type::PolicyFloat(policy, width));
        self.intern(Type::RangedFloat {
            policy,
            width,
            lo: round(lo).to_bits(),
            hi: round(hi).to_bits(),
            hi_inclusive,
        })
    }

    /// Allocate a symbolic parameterized binary float (`float[S, E, M]` when at least one
    /// parameter depends on a generic `size` parameter). If all three indices are concrete
    /// literals forming a valid [`FloatFormat`], canonicalizes to `Type::SizedNumeric`.
    pub fn symbolic_float(&mut self, sign: IndexId, exp: IndexId, mant: IndexId) -> TypeId {
        if let (IndexExpr::Literal(s), IndexExpr::Literal(e), IndexExpr::Literal(m)) = (
            self.get_index(sign).clone(),
            self.get_index(exp).clone(),
            self.get_index(mant).clone(),
        ) && let (Some(signed), Ok(exp_bits), Ok(mant_bits)) = (
            match s {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            },
            u8::try_from(e),
            u8::try_from(m),
        ) && let Some(width) = NumericWidth::float_bits(signed, exp_bits, mant_bits)
        {
            return self.sized_numeric(Primitive::Float, width);
        }
        self.intern(Type::SymbolicFloat { sign, exp, mant })
    }

    /// Allocate a symbolic parameterized signed integer (`signed[W]` when the width
    /// depends on a generic `size` parameter). If `width` evaluates to a concrete valid
    /// signed integer width (`2..=65535`), canonicalizes to `Type::SizedNumeric`.
    pub fn symbolic_signed(&mut self, width: IndexId) -> TypeId {
        if let Ok(Some(resolved)) = NumericWidth::parameterized_integer_index(width, true, self) {
            return self.sized_numeric(Primitive::Int, resolved);
        }
        self.intern(Type::SymbolicSigned { width })
    }

    /// Allocate a symbolic parameterized unsigned integer (`unsigned[W]` when the width
    /// depends on a generic `size` parameter). If `width` evaluates to a concrete valid
    /// unsigned integer width (`1..=65535`), canonicalizes to `Type::SizedNumeric`.
    pub fn symbolic_unsigned(&mut self, width: IndexId) -> TypeId {
        if let Ok(Some(resolved)) = NumericWidth::parameterized_integer_index(width, false, self) {
            return self.sized_numeric(Primitive::Int, resolved);
        }
        self.intern(Type::SymbolicUnsigned { width })
    }

    /// Allocate a symbolic parameterized raw-bits type (`bits[W]` when the width
    /// depends on generic `size` parameters, e.g. `bits[S + E + M]`). If `width`
    /// evaluates to a concrete valid raw-bits width (`1..=64`), canonicalizes to `Type::Bits`.
    pub fn symbolic_bits(&mut self, width: IndexId) -> TypeId {
        if let Ok(Some(resolved)) = BitsWidth::parameterized_bits_index(width, self) {
            return self.bits(resolved);
        }
        self.intern(Type::SymbolicBits { width })
    }

    /// Allocate a symbolic parameterized fixed-point decimal (`decimal[W, S]` when width
    /// or scale depends on a generic `size` parameter), returning `Err` if both indices
    /// evaluate to concrete extents that violate the decimal format bounds.
    pub fn try_symbolic_decimal(
        &mut self,
        width: IndexId,
        scale: IndexId,
    ) -> Result<TypeId, crate::WidthLowerIssue> {
        match NumericWidth::parameterized_decimal_indices(width, scale, self)? {
            Some(resolved) => Ok(self.sized_numeric(Primitive::Int, resolved)),
            None => Ok(self.intern(Type::SymbolicDecimal { width, scale })),
        }
    }

    /// Allocate a symbolic parameterized fixed-point decimal (`decimal[W, S]` when width
    /// or scale depends on a generic `size` parameter). If both indices evaluate to a concrete
    /// valid [`DecimalFormat`], canonicalizes to `Type::SizedNumeric`; invalid concrete pairs
    /// stay wrapped in `Type::SymbolicDecimal` so semantic instantiation checks diagnose them
    /// with `SEM008:param_decimal_invalid_format`.
    pub fn symbolic_decimal(&mut self, width: IndexId, scale: IndexId) -> TypeId {
        match self.try_symbolic_decimal(width, scale) {
            Ok(id) => id,
            Err(_) => self.intern(Type::SymbolicDecimal { width, scale }),
        }
    }

    /// Policy, width, rounded endpoint bits and upper-end posture of a ranged float; aliases peeled.
    #[must_use]
    pub fn ranged_float_parts(
        &self,
        ty: TypeId,
    ) -> Option<(FloatPolicy, NumericWidth, u64, u64, bool)> {
        match self.get(ty) {
            Type::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => Some((*policy, *width, *lo, *hi, *hi_inclusive)),
            Type::Alias(_, inner) => self.ranged_float_parts(*inner),
            _ => None,
        }
    }

    /// The plain policy-float type refined by a ranged float cell; any other type is itself.
    pub fn ranged_float_base(&mut self, ty: TypeId) -> TypeId {
        match self.ranged_float_parts(ty) {
            Some((policy, width, ..)) => self.intern(Type::PolicyFloat(policy, width)),
            None => ty,
        }
    }

    /// [`Self::ranged_float_base`] for a read-only caller. Every ranged float cell is
    /// interned together with the plain policy float it refines, so the lookup finds it;
    /// a type that is not a ranged float cell is itself.
    #[must_use]
    pub fn ranged_float_base_existing(&self, ty: TypeId) -> TypeId {
        let Some((policy, width, ..)) = self.ranged_float_parts(ty) else {
            return ty;
        };
        self.find_equal(&Type::PolicyFloat(policy, width))
            .unwrap_or(ty)
    }

    /// Allocate `instans<N>` with an explicit precision marker.
    pub fn sized_instans(&mut self, precision: InstansPrecision) -> TypeId {
        self.intern(Type::SizedInstant(precision))
    }

    /// Return an existing sized-numeric id if one is already interned.
    ///
    /// WHY: codegen holds `&TypeTable` (immutable) and cannot intern. The bytes
    /// unify path routes bytes receivers through the list codegen path with a
    /// `numerus<u8>` element type; this lookup finds that id without mutation.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_sized_numeric(&self, prim: Primitive, width: NumericWidth) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::SizedNumeric(p, w) if *p == prim && *w == width)
                .then_some(TypeId(index as u32))
        })
    }

    /// Return an existing `ascii[1]` id if one is already interned.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_bounded_ascii_one(&self) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::BoundedAscii { capacity } if matches!(self.get_index(*capacity), IndexExpr::Literal(1)))
                .then_some(TypeId(index as u32))
        })
    }

    /// Return an existing `string[1]` (`textus[1]`) id if one is already interned.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_bounded_string_one(&self) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::BoundedString { capacity } if matches!(self.get_index(*capacity), IndexExpr::Literal(1)))
                .then_some(TypeId(index as u32))
        })
    }

    /// Remove an uninhabited optional error channel, including transparent aliases.
    /// Open type parameters remain present until their substitution is known.
    #[must_use]
    pub fn inhabited_error_channel(&self, err: Option<TypeId>) -> Option<TypeId> {
        err.filter(|&ty| !self.equals(ty, self.primitive(Primitive::Never)))
    }

    /// Intern a callable's contract type from `sig`; a structurally identical
    /// signature already present shares its entry.
    pub fn function(&mut self, sig: FuncSig) -> TypeId {
        self.intern(Type::Func(sig))
    }

    /// Return whether two table-local type IDs describe the same semantic shape.
    ///
    /// Results are memoized by ordered pair so recursive structural walks do
    /// not repeat work for the same `(TypeId, TypeId)`. The memo is valid for
    /// the lifetime of the table: adding new interned types does not change
    /// [`type_equal`](Self::type_equal) for existing pairs.
    #[must_use]
    pub fn equals(&self, a: TypeId, b: TypeId) -> bool {
        if self.contains_family_application(a) || self.contains_family_application(b) {
            return self.type_equal(self.get(a), self.get(b));
        }
        if a == b {
            return true;
        }
        let key = if a.0 <= b.0 { (a, b) } else { (b, a) };
        if let Some(&cached) = self.equals_memo.borrow().get(&key) {
            return cached;
        }
        let result = self.type_equal(self.get(a), self.get(b));
        self.equals_memo.borrow_mut().insert(key, result);
        result
    }

    /// Compare two checked application arguments: types by [`Self::equals`],
    /// sizes by [`Self::index_equals`], policies by exact equality; distinct sorts never match.
    pub(crate) fn applied_args_equal(&self, a: AppliedArg, b: AppliedArg) -> bool {
        match (a, b) {
            (AppliedArg::Type(a), AppliedArg::Type(b)) => self.equals(a, b),
            (AppliedArg::Size(a), AppliedArg::Size(b)) => self.index_equals(a, b),
            (AppliedArg::Policy(a), AppliedArg::Policy(b)) => a == b,
            (AppliedArg::Type(_), AppliedArg::Size(_) | AppliedArg::Policy(_))
            | (AppliedArg::Size(_), AppliedArg::Type(_) | AppliedArg::Policy(_))
            | (AppliedArg::Policy(_), AppliedArg::Type(_) | AppliedArg::Size(_)) => false,
        }
    }

    /// Compare two type values structurally, using [`equals`](Self::equals) for
    /// child `TypeId`s so alias peeling and numeric coercion are honored. The
    /// comparison core is [`Self::type_equal_with_seen`]; this entry point
    /// starts a fresh alias-path guard per comparison.
    ///
    /// Cyclic alias chains (`typus A = B` / `typus B = A`) fail closed through
    /// [`Self::type_equal_with_seen`] instead of overflowing the stack.
    pub(super) fn type_equal(&self, a: &Type, b: &Type) -> bool {
        let mut seen = FxHashSet::default();
        self.type_equal_with_seen(a, b, &mut seen)
    }

    /// Structural comparison core with an alias-path cycle guard.
    ///
    /// `seen` tracks the interned reference pair currently on the comparison
    /// path. Types are interned, so `&Type` identity is stable per id; a
    /// repeated pair on one path means a cyclic alias chain and returns
    /// `false` (fail-closed), mirroring [`Self::nullable_inner_with_seen`].
    #[allow(clippy::too_many_lines, clippy::match_same_arms)]
    pub(super) fn type_equal_with_seen(
        &self,
        a: &Type,
        b: &Type,
        seen: &mut FxHashSet<(usize, usize)>,
    ) -> bool {
        let key = (
            std::ptr::from_ref(a) as usize,
            std::ptr::from_ref(b) as usize,
        );
        if !seen.insert(key) {
            return false;
        }
        match (a, b) {
            (Type::Rational, Type::Rational) => true,
            (Type::Primitive(pa), Type::Primitive(pb)) => {
                pa == pb
                    || matches!(
                        (pa, pb),
                        (Primitive::Int, Primitive::Signed) | (Primitive::Signed, Primitive::Int)
                    )
            }
            (Type::SizedNumeric(pa, aw), Type::SizedNumeric(pb, bw)) => pa == pb && aw == bw,
            (Type::Bits(aw), Type::Bits(bw)) => aw == bw,
            (Type::ModularWord(aw), Type::ModularWord(bw))
            | (Type::SaturatingWord(aw), Type::SaturatingWord(bw)) => aw == bw,
            (
                Type::RangedInt {
                    policy: ap,
                    width: aw,
                    lo: alo,
                    hi: ahi,
                },
                Type::RangedInt {
                    policy: bp,
                    width: bw,
                    lo: blo,
                    hi: bhi,
                },
            ) => ap == bp && aw == bw && alo == blo && ahi == bhi,
            (
                Type::WitnessRangedInt {
                    policy: ap,
                    width: aw,
                    lo: alo,
                    hi: ahi,
                },
                Type::WitnessRangedInt {
                    policy: bp,
                    width: bw,
                    lo: blo,
                    hi: bhi,
                },
            ) => {
                ap == bp
                    && aw == bw
                    && self.index_equals(*alo, *blo)
                    && self.index_equals(*ahi, *bhi)
            }
            (Type::PolicyFloat(ap, aw), Type::PolicyFloat(bp, bw)) => ap == bp && aw == bw,
            (
                Type::RangedFloat {
                    policy: ap,
                    width: aw,
                    lo: alo,
                    hi: ahi,
                    hi_inclusive: ai,
                },
                Type::RangedFloat {
                    policy: bp,
                    width: bw,
                    lo: blo,
                    hi: bhi,
                    hi_inclusive: bi,
                },
            ) => ap == bp && aw == bw && alo == blo && ahi == bhi && ai == bi,
            (
                Type::SymbolicFloat {
                    sign: a_s,
                    exp: a_e,
                    mant: a_m,
                },
                Type::SymbolicFloat {
                    sign: b_s,
                    exp: b_e,
                    mant: b_m,
                },
            ) => {
                self.index_equals(*a_s, *b_s)
                    && self.index_equals(*a_e, *b_e)
                    && self.index_equals(*a_m, *b_m)
            }
            (Type::SymbolicSigned { width: a }, Type::SymbolicSigned { width: b })
            | (Type::SymbolicUnsigned { width: a }, Type::SymbolicUnsigned { width: b }) => {
                crate::index_terms_linear_equal(*a, *b, self)
            }
            (Type::SymbolicBits { width: a }, Type::SymbolicBits { width: b }) => {
                crate::index_terms_linear_equal(*a, *b, self)
            }
            (
                Type::SymbolicDecimal {
                    width: a_w,
                    scale: a_s,
                },
                Type::SymbolicDecimal {
                    width: b_w,
                    scale: b_s,
                },
            ) => self.index_equals(*a_w, *b_w) && self.index_equals(*a_s, *b_s),
            (Type::SizedInstant(ap), Type::SizedInstant(bp)) => ap == bp,
            // Bare seconds default and explicit `instans<N>` are distinct semantic types.
            (Type::Primitive(Primitive::Instant), Type::SizedInstant(_))
            | (Type::SizedInstant(_), Type::Primitive(Primitive::Instant)) => false,
            (
                Type::Primitive(Primitive::Int | Primitive::Signed),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
            )
            | (
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
                Type::Primitive(Primitive::Int | Primitive::Signed),
            ) => true,
            (
                Type::Primitive(Primitive::Unsigned),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
            )
            | (
                Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
                Type::Primitive(Primitive::Unsigned),
            ) => true,
            (
                Type::Primitive(Primitive::Decimal),
                Type::SizedNumeric(Primitive::Int, NumericWidth::D64),
            )
            | (
                Type::SizedNumeric(Primitive::Int, NumericWidth::D64),
                Type::Primitive(Primitive::Decimal),
            ) => true,
            (
                Type::Primitive(Primitive::Float),
                Type::SizedNumeric(Primitive::Float, NumericWidth::F64),
            )
            | (
                Type::SizedNumeric(Primitive::Float, NumericWidth::F64),
                Type::Primitive(Primitive::Float),
            ) => true,
            (Type::Tensor(ae, a_shape), Type::Tensor(be, b_shape)) => {
                self.equals(*ae, *be) && self.index_equals(*a_shape, *b_shape)
            }
            (Type::Vector(ae, a_width), Type::Vector(be, b_width)) => {
                self.equals(*ae, *be) && self.index_equals(*a_width, *b_width)
            }
            (Type::Matrix(ae, a_shape), Type::Matrix(be, b_shape)) => {
                self.equals(*ae, *be) && self.index_equals(*a_shape, *b_shape)
            }
            (Type::Sparse(ae, a_shape), Type::Sparse(be, b_shape)) => {
                self.equals(*ae, *be) && self.index_equals(*a_shape, *b_shape)
            }
            (Type::Atomic(ae), Type::Atomic(be)) => self.equals(*ae, *be),
            (Type::Complex(ae), Type::Complex(be)) => self.equals(*ae, *be),
            (Type::Range(ae, a_step), Type::Range(be, b_step)) => {
                self.equals(*ae, *be) && self.index_equals(*a_step, *b_step)
            }
            (Type::Array(ae), Type::Array(be))
            | (Type::Option(ae), Type::Option(be))
            | (Type::Set(ae), Type::Set(be))
            | (Type::Promise(ae), Type::Promise(be))
            | (Type::Cursor(ae), Type::Cursor(be))
            | (Type::Queue(ae), Type::Queue(be))
            | (Type::Stack(ae), Type::Stack(be)) => self.equals(*ae, *be),
            (
                Type::Heap {
                    element: ae,
                    capacity: ac,
                    direction: ad,
                },
                Type::Heap {
                    element: be,
                    capacity: bc,
                    direction: bd,
                },
            ) => {
                self.equals(*ae, *be)
                    && ad == bd
                    && match (ac, bc) {
                        (None, None) => true,
                        (Some(ac), Some(bc)) => self.index_equals(*ac, *bc),
                        _ => false,
                    }
            }
            (
                Type::BoundedArray {
                    element: ae,
                    capacity: ac,
                },
                Type::BoundedArray {
                    element: be,
                    capacity: bc,
                },
            ) => self.equals(*ae, *be) && self.index_equals(*ac, *bc),
            (
                Type::RangedArray {
                    element: ae,
                    min: a_min,
                    max: a_max,
                },
                Type::RangedArray {
                    element: be,
                    min: b_min,
                    max: b_max,
                },
            ) => self.equals(*ae, *be) && a_min == b_min && a_max == b_max,
            (
                Type::BoundedQueue {
                    element: ae,
                    capacity: ac,
                },
                Type::BoundedQueue {
                    element: be,
                    capacity: bc,
                },
            )
            | (
                Type::BoundedStack {
                    element: ae,
                    capacity: ac,
                },
                Type::BoundedStack {
                    element: be,
                    capacity: bc,
                },
            ) => self.equals(*ae, *be) && self.index_equals(*ac, *bc),
            (Type::BoundedString { capacity: ac }, Type::BoundedString { capacity: bc })
            | (Type::BoundedAscii { capacity: ac }, Type::BoundedAscii { capacity: bc })
            | (Type::BoundedBytes { capacity: ac }, Type::BoundedBytes { capacity: bc })
            | (Type::Pages { count: ac }, Type::Pages { count: bc }) => self.index_equals(*ac, *bc),
            (Type::PromiseFailable(at, ae), Type::PromiseFailable(bt, be)) => {
                self.equals(*at, *bt) && self.equals(*ae, *be)
            }
            (Type::AsyncCursor(ai, ae), Type::AsyncCursor(bi, be)) => {
                self.equals(*ai, *bi) && self.equals(*ae, *be)
            }
            (Type::Map(ak, av), Type::Map(bk, bv))
            | (Type::Ledger(ak, av), Type::Ledger(bk, bv)) => {
                self.equals(*ak, *bk) && self.equals(*av, *bv)
            }
            (Type::Record(a_fields), Type::Record(b_fields)) => {
                a_fields.len() == b_fields.len()
                    && a_fields.iter().all(|(name, a_ty)| {
                        b_fields
                            .get(name)
                            .is_some_and(|b_ty| self.equals(*a_ty, *b_ty))
                    })
            }
            (Type::Tuple(a_elems), Type::Tuple(b_elems)) => {
                a_elems.len() == b_elems.len()
                    && a_elems
                        .iter()
                        .zip(b_elems.iter())
                        .all(|(a_elem, b_elem)| self.equals(*a_elem, *b_elem))
            }
            (Type::Ref(am, ai), Type::Ref(bm, bi)) => am == bm && self.equals(*ai, *bi),
            (Type::Struct(a_def), Type::Struct(b_def))
            | (Type::Enum(a_def), Type::Enum(b_def))
            | (Type::Interface(a_def), Type::Interface(b_def))
            | (Type::Space(a_def), Type::Space(b_def)) => a_def == b_def,
            (Type::Point(a_space), Type::Point(b_space)) => self.space_refs_equal(a_space, b_space),
            (
                Type::Field {
                    domain: a,
                    element: ae,
                    layout: al,
                },
                Type::Field {
                    domain: b,
                    element: be,
                    layout: bl,
                },
            ) => al == bl && self.space_refs_equal(a, b) && self.equals(*ae, *be),
            (Type::Alias(_, a_inner), _) => self.type_equal_with_seen(self.get(*a_inner), b, seen),
            (_, Type::Alias(_, b_inner)) => self.type_equal_with_seen(a, self.get(*b_inner), seen),
            (Type::Func(a_sig), Type::Func(b_sig)) => {
                a_sig.is_capturing == b_sig.is_capturing
                    && a_sig.is_pure == b_sig.is_pure
                    && a_sig.is_readonly == b_sig.is_readonly
                    && a_sig.is_static == b_sig.is_static
                    && self.func_sig_base_equal(a_sig, b_sig)
            }
            (Type::Param(a_name), Type::Param(b_name)) => a_name == b_name,
            (Type::Applied(a_base, a_args), Type::Applied(b_base, b_args)) => {
                a_args.len() == b_args.len()
                    && self.equals(*a_base, *b_base)
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a_arg, b_arg)| self.applied_args_equal(*a_arg, *b_arg))
            }
            (Type::Infer(a_var), Type::Infer(b_var)) => a_var == b_var,
            (Type::InferUnion(a_var), Type::InferUnion(b_var)) => a_var == b_var,
            (
                Type::MarkerHole {
                    family: af,
                    var: av,
                },
                Type::MarkerHole {
                    family: bf,
                    var: bv,
                },
            ) => af == bf && av == bv,
            (Type::Union(a_types), Type::Union(b_types)) => {
                self.union_members_equal(a_types, b_types)
            }
            (Type::Intersection(a_types), Type::Intersection(b_types)) => {
                self.union_members_equal(a_types, b_types)
            }
            (Type::Error, Type::Error) => true,
            _ => false,
        }
    }

    /// Unordered multiset equality of union/intersection member lists.
    ///
    /// Each member must consume a distinct `equals`-equal partner. Tries a
    /// keyed grouping first ([`Self::union_member_sort_key`] runs put
    /// equal-semantic members next to each other) and falls back to the full
    /// semantic matcher below when the keyed path cannot establish equality.
    pub(super) fn union_members_equal(&self, a_types: &[TypeId], b_types: &[TypeId]) -> bool {
        if a_types.len() != b_types.len() {
            return self.union_members_equal_semantic(a_types, b_types);
        }
        if a_types.is_empty() {
            return true;
        }

        // Sort by the semantic key used for union deduplication. Semantically
        // equal members usually share a key, so matching can stay within
        // corresponding key runs instead of scanning the entire other union.
        let mut a_sorted: Vec<TypeId> = a_types.to_vec();
        let mut b_sorted: Vec<TypeId> = b_types.to_vec();
        a_sorted.sort_unstable_by_key(|id| (self.union_member_sort_key(*id).0, id.0));
        b_sorted.sort_unstable_by_key(|id| (self.union_member_sort_key(*id).0, id.0));

        // Fast path: identical TypeId multisets (common after hash-cons).
        if a_sorted == b_sorted {
            return true;
        }

        // Equal keys are only a necessary condition: aliases and numeric
        // coercions still need semantic matching, and duplicate members must
        // consume distinct entries on the other side. A keyed-path failure
        // must fall back because equals can coerce at any nesting depth.
        let mut a_start = 0;
        let mut b_start = 0;
        let keyed_match =
            'keyed: {
                while a_start < a_sorted.len() {
                    let a_key = self.union_member_sort_key(a_sorted[a_start]);
                    let a_end = a_sorted[a_start..]
                        .iter()
                        .position(|id| self.union_member_sort_key(*id) != a_key)
                        .map_or(a_sorted.len(), |offset| a_start + offset);

                    if b_start == b_sorted.len()
                        || self.union_member_sort_key(b_sorted[b_start]) != a_key
                    {
                        break 'keyed false;
                    }
                    let b_end = b_sorted[b_start..]
                        .iter()
                        .position(|id| self.union_member_sort_key(*id) != a_key)
                        .map_or(b_sorted.len(), |offset| b_start + offset);
                    if a_end - a_start != b_end - b_start {
                        break 'keyed false;
                    }

                    let mut matched = vec![false; b_end - b_start];
                    for a_ty in &a_sorted[a_start..a_end] {
                        let Some(index) = b_sorted[b_start..b_end].iter().enumerate().find_map(
                            |(index, b_ty)| {
                                (!matched[index] && self.equals(*a_ty, *b_ty)).then_some(index)
                            },
                        ) else {
                            break 'keyed false;
                        };
                        matched[index] = true;
                    }

                    a_start = a_end;
                    b_start = b_end;
                }
                b_start == b_sorted.len()
            };

        if keyed_match {
            return true;
        }

        self.union_members_equal_semantic(a_types, b_types)
    }

    /// Full semantic multiset matching used when the keyed positive path cannot
    /// establish equality. The key is only an optimization and never proves
    /// inequality because nested coercions can make different keys equal.
    pub(super) fn union_members_equal_semantic(
        &self,
        a_types: &[TypeId],
        b_types: &[TypeId],
    ) -> bool {
        if a_types.len() != b_types.len() {
            return false;
        }
        if a_types.is_empty() {
            return true;
        }

        let mut a_sorted: Vec<TypeId> = a_types.to_vec();
        let mut b_sorted: Vec<TypeId> = b_types.to_vec();
        a_sorted.sort_unstable_by_key(|id| id.0);
        b_sorted.sort_unstable_by_key(|id| id.0);

        if a_sorted == b_sorted {
            return true;
        }

        let mut matched = vec![false; b_sorted.len()];
        for a_ty in &a_sorted {
            let Some(index) = b_sorted.iter().enumerate().find_map(|(index, b_ty)| {
                (!matched[index] && self.equals(*a_ty, *b_ty)).then_some(index)
            }) else {
                return false;
            };
            matched[index] = true;
        }

        true
    }

    /// Compare two declared type-parameter constraints: `OneOf` sets as
    /// unordered member lists, `Implet` witnesses contract-by-contract in
    /// declared order with argument-wise type equality.
    pub(super) fn type_param_constraint_equal(
        &self,
        a: &TypeParamConstraint,
        b: &TypeParamConstraint,
    ) -> bool {
        match (a, b) {
            (TypeParamConstraint::Any, TypeParamConstraint::Any) => true,
            (TypeParamConstraint::Float, TypeParamConstraint::Float)
            | (TypeParamConstraint::Signed, TypeParamConstraint::Signed)
            | (TypeParamConstraint::Unsigned, TypeParamConstraint::Unsigned)
            | (TypeParamConstraint::Bits, TypeParamConstraint::Bits)
            | (TypeParamConstraint::Word, TypeParamConstraint::Word)
            | (TypeParamConstraint::Page, TypeParamConstraint::Page)
            | (TypeParamConstraint::Decimal, TypeParamConstraint::Decimal) => true,
            (TypeParamConstraint::OneOf(a_types), TypeParamConstraint::OneOf(b_types)) => {
                self.union_members_equal(a_types, b_types)
            }
            (TypeParamConstraint::Implements(a_refs), TypeParamConstraint::Implements(b_refs)) => {
                a_refs.len() == b_refs.len()
                    && a_refs.iter().zip(b_refs).all(|(a_ref, b_ref)| {
                        a_ref.contract == b_ref.contract
                            && a_ref.args.len() == b_ref.args.len()
                            && a_ref
                                .args
                                .iter()
                                .zip(&b_ref.args)
                                .all(|(a_arg, b_arg)| self.equals(*a_arg, *b_arg))
                    })
            }
            _ => false,
        }
    }

    /// Compare two generic-parameter defaults: the kinds must match and the
    /// values be equal; a declared default equals only a declared default.
    pub(super) fn generic_param_defaults_equal(
        &self,
        a: Option<&SemanticGenericParamDefault>,
        b: Option<&SemanticGenericParamDefault>,
    ) -> bool {
        match (a, b) {
            (
                Some(SemanticGenericParamDefault::Type(a_ty)),
                Some(SemanticGenericParamDefault::Type(b_ty)),
            ) => self.equals(*a_ty, *b_ty),
            (
                Some(SemanticGenericParamDefault::Size(a_value)),
                Some(SemanticGenericParamDefault::Size(b_value)),
            ) => a_value == b_value,
            (
                Some(SemanticGenericParamDefault::PolicyName(a_member)),
                Some(SemanticGenericParamDefault::PolicyName(b_member)),
            ) => a_member == b_member,
            (
                Some(SemanticGenericParamDefault::Policy(a_policy)),
                Some(SemanticGenericParamDefault::Policy(b_policy)),
            ) => a_policy == b_policy,
            (None, None) => true,
            _ => false,
        }
    }

    /// Return whether a value of type `from` can be used where `to` is expected.
    ///
    /// This is a semantic compatibility relation, not identity. It encodes the
    /// language's implicit widening and optional/union acceptance rules while
    /// keeping `ignotum` one-way: concrete values may flow into it, but unknown
    /// values do not silently become concrete.
    #[must_use]
    #[allow(clippy::match_same_arms)]
    pub fn is_assignable(&self, from: TypeId, to: TypeId) -> bool {
        if self.contains_family_application(from) || self.contains_family_application(to) {
            return self.is_assignable_inner(from, to);
        }
        if self.equals(from, to) {
            return true;
        }
        // Directional key: `is_assignable(a, b)` and `is_assignable(b, a)` are
        // distinct queries (widening / optional / `ignotum`-sink rules are
        // one-way), so unlike `equals_memo` the pair is NOT min/max ordered.
        let key = (from, to);
        if let Some(&cached) = self.assignable_memo.borrow().get(&key) {
            return cached;
        }

        let result = self.is_assignable_inner(from, to);
        self.assignable_memo.borrow_mut().insert(key, result);
        result
    }

    pub(crate) fn invalidate_assignability_memo(&self) {
        self.assignable_memo.borrow_mut().clear();
    }

    pub(crate) fn invalidate_equals_memo(&self) {
        self.equals_memo.borrow_mut().clear();
    }

    /// Unmemoized recursion core of [`Self::is_assignable`].
    ///
    /// Holds the structural match body; recursive calls re-enter the memoized
    /// [`Self::is_assignable`], so every subquery is cached too. Split out so the
    /// memo plumbing does not count toward the pedantic `too_many_lines` gate
    /// on the public entry point.
    #[allow(clippy::match_same_arms, clippy::too_many_lines)]
    pub(super) fn is_assignable_inner(&self, from: TypeId, to: TypeId) -> bool {
        let from_ty = self.get(from);
        let to_ty = self.get(to);

        match (from_ty, to_ty) {
            (Type::Point(source), Type::Point(destination)) => {
                self.space_ref_subset(source, destination) == Some(true)
            }
            // Peel alias wrappers so numeric/instans carrier rules fire on
            // the underlying type.
            (Type::Alias(_, a_inner), _) => self.is_assignable(*a_inner, to),
            (_, Type::Alias(_, b_inner)) => self.is_assignable(from, *b_inner),

            // `ignotum` is an unknown sink: values can flow into it, but not out without cast/narrowing.
            (Type::Primitive(Primitive::Unknown), _) => false,
            // `ignotum` accepts any concrete value; must fire before tighter rejections.
            (_, Type::Primitive(Primitive::Unknown)) => true,

            (Type::Union(from_types), _) => from_types
                .iter()
                .all(|member| self.is_assignable(*member, to)),

            (_, Type::Union(to_types)) => to_types
                .iter()
                .any(|member| self.is_assignable(from, *member)),

            // `nihil` can satisfy optional destinations without inventing a concrete inner value.
            (Type::Primitive(Primitive::None), Type::Option(_)) => true,

            (Type::Option(from_inner), Type::Option(to_inner)) => {
                self.is_assignable(*from_inner, *to_inner)
            }

            // WHY: bare `←` may assign `Option<T>` into `T`; Rust codegen unwraps.
            // Tuples are NOT defaultable: rejecting bare unwrap of Option<iuncta<...>>.
            (Type::Option(from_inner), _) if matches!(self.get(*from_inner), Type::Tuple(_)) => {
                false
            }
            (Type::Option(from_inner), _) => self.is_assignable(*from_inner, to),

            (_, Type::Option(inner)) => self.is_assignable(from, *inner),

            // Numeric widening is implicit; narrowing remains an explicit operation.
            (from_ty, to_ty) if is_numeric_carrier(from_ty) && is_numeric_carrier(to_ty) => {
                is_numeric_assignable(self, from, to)
            }

            // WHY: coarse→fine instans widening is lossless; fine→coarse requires `↦`.
            (from_ty, to_ty) if is_instans_carrier(from_ty) && is_instans_carrier(to_ty) => {
                is_instans_assignable(self, from, to)
            }

            // ASCII machine text widens to Unicode `textus`. A character
            // literal `'x'` is `ascii<1>` (`BoundedAscii { capacity: 1 }`)
            // and uses the same payload widening. Multi-char `ascii<N>`
            // reaches text through the explicit bounded-string conversion,
            // not implicit widening.
            (from_ty, Type::Primitive(Primitive::String))
                if self.ascii_payload_widens_to_textus_ty(from_ty) =>
            {
                true
            }

            // Scalar Faber values widen into dynamic `valor` for captured template params.
            (
                Type::Primitive(
                    Primitive::None
                    | Primitive::Bool
                    | Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Decimal
                    | Primitive::String
                    | Primitive::Ascii,
                ),
                Type::Primitive(Primitive::Value),
            ) => true,
            (
                Type::SizedNumeric(Primitive::Int | Primitive::Float, _),
                Type::Primitive(Primitive::Value),
            ) => true,
            (Type::Array(_) | Type::Map(_, _), Type::Primitive(Primitive::Value)) => true,
            // The internal byte-buffer carrier widens to `valor` like any list.
            (Type::Primitive(Primitive::Bytes), Type::Primitive(Primitive::Value)) => true,
            // Exact-length text/ASCII carriers widen to `valor` like `string` / `ascii`.
            (
                Type::BoundedString { .. } | Type::BoundedAscii { .. },
                Type::Primitive(Primitive::Value),
            ) => true,

            (
                Type::SymbolicFloat {
                    sign: a_s,
                    exp: a_e,
                    mant: a_m,
                },
                Type::SymbolicFloat {
                    sign: b_s,
                    exp: b_e,
                    mant: b_m,
                },
            ) => {
                self.index_equals(*a_s, *b_s)
                    && self.index_equals(*a_e, *b_e)
                    && self.index_equals(*a_m, *b_m)
            }
            // As for concrete integer widening, these flows are lossless and node-free.
            (Type::SymbolicSigned { width: a }, Type::SymbolicSigned { width: b })
            | (Type::SymbolicUnsigned { width: a }, Type::SymbolicUnsigned { width: b }) => {
                crate::index_terms_linear_const_delta(*a, *b, self).is_some_and(|delta| delta <= 0)
                    || crate::index_terms_linear_equal(*a, *b, self)
            }
            (Type::SymbolicUnsigned { width: a }, Type::SymbolicSigned { width: b }) => {
                crate::index_terms_linear_const_delta(*a, *b, self).is_some_and(|delta| delta < 0)
            }
            (Type::SymbolicBits { width: a }, Type::SymbolicBits { width: b }) => {
                crate::index_terms_linear_equal(*a, *b, self)
            }
            (
                Type::SymbolicDecimal {
                    width: a_w,
                    scale: a_s,
                },
                Type::SymbolicDecimal {
                    width: b_w,
                    scale: b_s,
                },
            ) => self.index_equals(*a_w, *b_w) && self.index_equals(*a_s, *b_s),
            (
                Type::SymbolicFloat { .. }
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. },
                Type::Primitive(Primitive::Value),
            ) => true,

            // Complex value types are invariant in their component float width;
            // explicit `↦` converts between component widths.
            (Type::Complex(from_elem), Type::Complex(to_elem)) => self.equals(*from_elem, *to_elem),
            (Type::Complex(_), Type::Primitive(Primitive::Value)) => true,

            // Structural assignability: type-argument positions are invariant
            // everywhere. A container of one element type never stands in for
            // a container of another, because the shared storage would be
            // written through the wrong policy. Fresh literals are not
            // affected: their elements are stores into the expected element
            // type and are typed before they get here.

            // Applied: generic application is invariant (type args are structural).
            (Type::Applied(_, _), Type::Applied(_, _)) => self.equals(from, to),

            (Type::Tuple(from_elems), Type::Tuple(to_elems)) => {
                from_elems.len() == to_elems.len()
                    && from_elems
                        .iter()
                        .zip(to_elems.iter())
                        .all(|(f, t)| self.equals(*f, *t))
            }

            // Steps are part of the type identity: assigning across steps is a
            // type error, never a silent conversion.
            (Type::Range(from_bound, from_step), Type::Range(to_bound, to_step)) => {
                self.index_equals(*from_step, *to_step)
                    && self.is_assignable(*from_bound, *to_bound)
            }

            (Type::Array(from_elem), Type::Array(to_elem))
            | (Type::Set(from_elem), Type::Set(to_elem))
            | (Type::Promise(from_elem), Type::Promise(to_elem))
            | (Type::Cursor(from_elem), Type::Cursor(to_elem))
            | (Type::Queue(from_elem), Type::Queue(to_elem))
            | (Type::Stack(from_elem), Type::Stack(to_elem)) => self.equals(*from_elem, *to_elem),

            // A heap's element, direction and capacity are all invariant: a
            // descending heap is never assignable to an ascending one.
            (
                Type::Heap {
                    element: from_elem,
                    capacity: from_cap,
                    direction: from_dir,
                },
                Type::Heap {
                    element: to_elem,
                    capacity: to_cap,
                    direction: to_dir,
                },
            ) => {
                self.equals(*from_elem, *to_elem)
                    && from_dir == to_dir
                    && match (from_cap, to_cap) {
                        (None, None) => true,
                        (Some(from_cap), Some(to_cap)) => self.index_equals(*from_cap, *to_cap),
                        _ => false,
                    }
            }

            // Infallible promissum<T> widens to promissum<T ⇥ E> (numquam bottom).
            (Type::PromiseFailable(ft, fe), Type::PromiseFailable(tt, te)) => {
                self.equals(*ft, *tt) && self.equals(*fe, *te)
            }
            (Type::Promise(ft), Type::PromiseFailable(tt, _te)) => self.equals(*ft, *tt),
            // Failable promises do not narrow to infallible (erases the alternate channel).
            (Type::PromiseFailable(_, _), Type::Promise(_)) => false,

            (Type::AsyncCursor(fi, fe), Type::AsyncCursor(ti, te)) => {
                self.equals(*fi, *ti) && self.equals(*fe, *te)
            }

            (Type::Map(from_key, from_val), Type::Map(to_key, to_val))
            | (Type::Ledger(from_key, from_val), Type::Ledger(to_key, to_val)) => {
                self.equals(*from_key, *to_key) && self.equals(*from_val, *to_val)
            }

            // Indexed containers: element, shape and width all invariant.
            (Type::Tensor(from_elem, from_shape), Type::Tensor(to_elem, to_shape))
            | (Type::Vector(from_elem, from_shape), Type::Vector(to_elem, to_shape))
            | (Type::Matrix(from_elem, from_shape), Type::Matrix(to_elem, to_shape))
            | (Type::Sparse(from_elem, from_shape), Type::Sparse(to_elem, to_shape)) => {
                self.equals(*from_elem, *to_elem) && self.index_equals(*from_shape, *to_shape)
            }

            // Bounded buffers: element invariant, capacity invariant except
            // for ascii's directional widening rule. Bare primitives are not
            // assignable to or from bounded forms; the one-byte char carrier
            // (`'x'` as `ascii<1>`) is the sole implicit bridge into bare
            // ascii.
            (
                Type::BoundedArray {
                    element: from_elem,
                    capacity: from_cap,
                },
                Type::BoundedArray {
                    element: to_elem,
                    capacity: to_cap,
                },
            ) => self.equals(*from_elem, *to_elem) && self.index_equals(*from_cap, *to_cap),
            (
                Type::RangedArray {
                    element: from_elem,
                    min: from_min,
                    max: from_max,
                },
                Type::RangedArray {
                    element: to_elem,
                    min: to_min,
                    max: to_max,
                },
            ) => self.equals(*from_elem, *to_elem) && from_min == to_min && from_max == to_max,
            (
                Type::BoundedQueue {
                    element: from_elem,
                    capacity: from_cap,
                },
                Type::BoundedQueue {
                    element: to_elem,
                    capacity: to_cap,
                },
            )
            | (
                Type::BoundedStack {
                    element: from_elem,
                    capacity: from_cap,
                },
                Type::BoundedStack {
                    element: to_elem,
                    capacity: to_cap,
                },
            ) => self.equals(*from_elem, *to_elem) && self.index_equals(*from_cap, *to_cap),
            (
                Type::BoundedString { capacity: from_cap },
                Type::BoundedString { capacity: to_cap },
            )
            | (
                Type::BoundedAscii { capacity: from_cap },
                Type::BoundedAscii { capacity: to_cap },
            )
            | (
                Type::BoundedBytes { capacity: from_cap },
                Type::BoundedBytes { capacity: to_cap },
            )
            | (Type::Pages { count: from_cap }, Type::Pages { count: to_cap }) => {
                self.index_equals(*from_cap, *to_cap)
            }
            (Type::BoundedString { .. }, Type::Primitive(Primitive::String))
            | (Type::BoundedAscii { .. }, Type::Primitive(Primitive::Ascii)) => true,

            // Function subtyping: `capture-free <: capturing`, `pure <: impure`,
            // `readonly <: mutable-capable`, and `static <: allocating`.
            (Type::Func(from_sig), Type::Func(to_sig)) => {
                (to_sig.is_capturing || !from_sig.is_capturing)
                    && (!to_sig.is_pure || from_sig.is_pure)
                    && (!to_sig.is_readonly || from_sig.is_readonly)
                    && (!to_sig.is_static || from_sig.is_static)
                    && self.func_sig_base_equal(from_sig, to_sig)
            }

            _ => false,
        }
    }

    /// Compare two function signatures ignoring `is_capturing`, `is_pure`, `is_readonly`,
    /// and `is_static` qualifiers.
    pub(super) fn func_sig_base_equal(&self, a_sig: &FuncSig, b_sig: &FuncSig) -> bool {
        a_sig.type_params.len() == b_sig.type_params.len()
            && a_sig
                .type_params
                .iter()
                .zip(b_sig.type_params.iter())
                .all(|(a_param, b_param)| {
                    a_param.name == b_param.name
                        && a_param.sort == b_param.sort
                        && self
                            .type_param_constraint_equal(&a_param.constraint, &b_param.constraint)
                        && self.generic_param_defaults_equal(
                            a_param.default.as_ref(),
                            b_param.default.as_ref(),
                        )
                })
            && a_sig.params.len() == b_sig.params.len()
            && a_sig
                .params
                .iter()
                .zip(b_sig.params.iter())
                .all(|(a_param, b_param)| {
                    a_param.mode == b_param.mode
                        && a_param.optional == b_param.optional
                        && a_param.sponte == b_param.sponte
                        && self.equals(a_param.ty, b_param.ty)
                })
            && self.equals(a_sig.ret, b_sig.ret)
            && match (a_sig.err, b_sig.err) {
                (Some(a_err), Some(b_err)) => self.equals(a_err, b_err),
                (None, None) => true,
                _ => false,
            }
            && a_sig.is_async == b_sig.is_async
            && a_sig.is_generator == b_sig.is_generator
    }

    /// Whether an ASCII payload widens implicitly to `textus`.
    ///
    /// Bare `ascii` and the one-scalar string `'x'` (`ascii<1>`) qualify.
    /// Multi-char `ascii<N>` does not widen implicitly; the bounded-string
    /// conversion owns bounded→unbounded conversion explicitly.
    #[must_use]
    pub fn ascii_payload_widens_to_textus(&self, from: TypeId) -> bool {
        self.ascii_payload_widens_to_textus_ty(self.get(from))
    }

    /// Value-level core of [`Self::ascii_payload_widens_to_textus`]: aliases
    /// peel, and only bare `ascii` or `ascii<1>` qualify.
    pub(super) fn ascii_payload_widens_to_textus_ty(&self, from_ty: &Type) -> bool {
        match from_ty {
            Type::Alias(_, inner) => self.ascii_payload_widens_to_textus(*inner),
            Type::Primitive(Primitive::Ascii) => true,
            Type::BoundedAscii { capacity } => {
                matches!(self.get_index(*capacity), IndexExpr::Literal(1))
            }
            _ => false,
        }
    }
}
