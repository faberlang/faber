//! Bounded, observation-local observed-group key table and field carrier (`#5052`, `#4944`).
//!
//! For an admitted input `S` and non-null integer grouping function `g`, the logical
//! result domain is the image `g(S)`:
//!
//! - Sized strictly by `input_bound` (the input cardinality bound), never by the
//!   numeric key span (`max_key - min_key`).
//! - Each observed key receives one compact result slot (`MemberOrdinal`) in `0..len`.
//!   Numeric gaps never synthesize missing groups, and empty input yields an empty domain.
//! - Presence is tracked by an independent LSB-first validity bitmask (matching
//!   [`MaskedFieldDomainLayout`]), so an observed group whose accumulator totals zero is
//!   strictly distinct from an absent or unpopulated slot.
//! - State is strictly local to a single observation (`#4961`): no global registry,
//!   dictionary surface, serialization format, or snapshot state is introduced here.
//! - Group order is unspecified; callers compare independent observations by key
//!   ([`ObservedGroupField::same_observed_entries`]), never by slot or iteration order.

use crate::space::{
    EXACT_COUNT_BUDGET, FieldAddress, MaskedFieldDomainLayout, MemberOrdinal, SpaceAxisDomain,
    SpaceAxisSpec, SpaceAxisValue, SpaceDecodeError, SpaceDomainSpec, SpacePredicateExpr,
};
use crate::{DefId, IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_lexer::Symbol as LexSymbol;

/// Maximum alias/access-marker hops followed when classifying a grouping key type.
const MAX_KEY_PEEL_STEPS: usize = 64;

/// One resolved record/class member projection bound in a [`NamedGroupReductionPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NamedGroupKeySpec {
    /// Synthetic `DefId` bound to the grouping key value inside `filter` and `body`.
    pub key_def_id: DefId,
    /// Resolved readable record/class member name symbol to project from each row.
    pub field_name: LexSymbol,
    /// Validated bounded non-null integer key type.
    pub key_ty: TypeId,
    /// Validated fixed integer width fitting in `i128`.
    pub key_width: NumericWidth,
}

/// Resolved named record/class member grouped reduction plan (`#4948`, `#4949`).
///
/// Supports one or more keys in authored `per [...]` order:
/// - `slot_key_tys.len() == 1` produces `map<slot_key_tys[0], value_ty>`.
/// - `slot_key_tys.len() >= 2` produces `map<tuple<slot_key_tys...>, value_ty>`.
///
/// Recorded by typechecking on [`TypeTable::named_group_reductions`] keyed by the
/// reduction expression's `HirId.0`, and consumed by MIR lowering so it never has
/// to re-resolve member projections or guess field symbols.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedGroupReductionPlan {
    /// Resolved readable record/class member projections to bind per row before
    /// `filter` and `body` (in authored `per [...]` order, unique by `key_def_id`).
    pub member_keys: Vec<NamedGroupKeySpec>,
    /// Validated bounded non-null integer key types in authored `per [...]` slot order.
    pub slot_key_tys: Vec<TypeId>,
    /// Result map key type (`slot_key_tys[0]` for one key, `tuple<...>` for two or more).
    pub map_key_ty: TypeId,
    /// Result cell payload type stored per observed key (`map<map_key_ty, value_ty>` value).
    pub value_ty: TypeId,
}

/// Reason a candidate grouping key type cannot use the initial bounded integer carrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObservedGroupKeyError {
    /// Nullable (`option<T>`) grouping keys are outside the initial non-null subset (`#4944`).
    NullableKey,
    /// Union-typed grouping keys are outside the initial non-null integer subset.
    UnionKey,
    /// Unbounded (`inf`) integers have no fixed bounded representation.
    UnboundedInteger,
    /// Fixed integer width does not fit inside `i128` (for example `u128` or >128-bit integers).
    WidthExceedsI128(NumericWidth),
    /// Non-integer or non-trapping integer type (float, bool, text, wrapping/saturating, aggregate).
    NotSupportedInteger,
    /// Alias chain exceeded [`MAX_KEY_PEEL_STEPS`].
    AliasCycle,
}

/// Errors returned by [`ObservedGroupKeyTable`] and [`ObservedGroupField`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservedGroupError {
    /// Unsupported grouping key type.
    KeyType(ObservedGroupKeyError),
    /// `input_bound` exceeds the host index range, byte-size limit, or [`EXACT_COUNT_BUDGET`].
    InvalidInputBound {
        /// Requested input bound.
        input_bound: usize,
    },
    /// Key value lies outside the declared fixed integer width range.
    KeyOutOfWidthRange {
        /// Observed key value.
        key: i128,
        /// Declared integer width.
        width: NumericWidth,
    },
    /// Inserting another distinct key would exceed `input_bound`.
    CapacityExceeded {
        /// Fixed upper bound on distinct keys.
        input_bound: usize,
    },
    /// Slot index is outside the table's interned slot range `0..len`.
    SlotOutOfRange {
        /// Queried compact slot.
        slot: MemberOrdinal,
        /// Current number of interned keys.
        len: usize,
    },
    /// Slot index exists in the key table, but its validity bit is unset (no value observed).
    SlotAbsent {
        /// Queried compact slot.
        slot: MemberOrdinal,
    },
    /// Key was not observed (or its validity bit is unset).
    AbsentKey {
        /// Queried semantic key value.
        key: i128,
    },
    /// Checked accumulator or index arithmetic overflowed.
    Overflow,
    /// Constructing or decoding the corresponding [`SpaceDomainSpec`] failed.
    Decode(SpaceDecodeError),
}

impl From<ObservedGroupKeyError> for ObservedGroupError {
    fn from(err: ObservedGroupKeyError) -> Self {
        Self::KeyType(err)
    }
}

impl From<SpaceDecodeError> for ObservedGroupError {
    fn from(err: SpaceDecodeError) -> Self {
        Self::Decode(err)
    }
}

/// Validate that `ty` is a bounded, non-null integer type supported by the initial
/// observed-group carrier (`#5052`, `#4944`).
///
/// Accepts plain `int`/`signed`/`unsigned`, fixed-width trapping integers fitting in
/// `i128` (`i8..=i64`, `u8..=u64`, `signed[2..=128]`, `unsigned[1..=127]`), trapping
/// ranged integers, and aliases/access-marker wrappers around them.
///
/// # Errors
/// Returns [`ObservedGroupKeyError`] for nullable, union, unbounded, oversized, or
/// non-integer key types.
pub fn classify_observed_group_key_type(
    types: &TypeTable,
    ty: TypeId,
) -> Result<NumericWidth, ObservedGroupKeyError> {
    let mut current = ty;
    for _ in 0..MAX_KEY_PEEL_STEPS {
        let (_, unpeeled) = types.peel_access_marker(current);
        current = unpeeled;
        match types.get(current) {
            Type::Alias(_, inner) => current = *inner,
            Type::Option(_) => return Err(ObservedGroupKeyError::NullableKey),
            Type::Union(_) => return Err(ObservedGroupKeyError::UnionKey),
            Type::Primitive(Primitive::Int | Primitive::Signed) => return Ok(NumericWidth::I64),
            Type::Primitive(Primitive::Unsigned) => return Ok(NumericWidth::U64),
            Type::SizedNumeric(Primitive::Int, width)
            | Type::RangedInt {
                policy: IntPolicy::Trapping,
                width,
                ..
            }
            | Type::WitnessRangedInt {
                policy: IntPolicy::Trapping,
                width,
                ..
            } => {
                if width.is_unbounded() {
                    return Err(ObservedGroupKeyError::UnboundedInteger);
                }
                if width.integer_range().is_some() {
                    return Ok(*width);
                }
                return Err(ObservedGroupKeyError::WidthExceedsI128(*width));
            }
            _ => return Err(ObservedGroupKeyError::NotSupportedInteger),
        }
    }
    Err(ObservedGroupKeyError::AliasCycle)
}

/// Checked, observation-local bijection between observed integer keys and compact
/// result slots (`MemberOrdinal` in `0..len`).
///
/// Memory is strictly bounded by `input_bound`, never by the numeric key span.
#[derive(Debug, Clone)]
pub struct ObservedGroupKeyTable {
    key_ty: TypeId,
    key_width: NumericWidth,
    input_bound: usize,
    keys: Vec<i128>,
    slot_by_key: FxHashMap<i128, MemberOrdinal>,
}

impl ObservedGroupKeyTable {
    /// Allocate a new key table bounded to at most `input_bound` distinct keys.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::KeyType`] for unsupported key types or
    /// [`ObservedGroupError::InvalidInputBound`] if `input_bound` exceeds `i64::MAX`,
    /// host `isize` byte capacity, or [`EXACT_COUNT_BUDGET`].
    pub fn new(
        input_bound: usize,
        key_ty: TypeId,
        types: &TypeTable,
    ) -> Result<Self, ObservedGroupError> {
        let key_width = classify_observed_group_key_type(types, key_ty)?;
        validate_input_bound(input_bound, std::mem::size_of::<i128>())?;
        Ok(Self {
            key_ty,
            key_width,
            input_bound,
            keys: Vec::with_capacity(input_bound),
            slot_by_key: FxHashMap::with_capacity_and_hasher(input_bound, Default::default()),
        })
    }

    /// Semantic type identity of keys stored in this table.
    #[must_use]
    pub const fn key_ty(&self) -> TypeId {
        self.key_ty
    }

    /// Validated fixed integer width of keys stored in this table.
    #[must_use]
    pub const fn key_width(&self) -> NumericWidth {
        self.key_width
    }

    /// Maximum number of distinct keys admitted by this table (the input bound).
    #[must_use]
    pub const fn input_bound(&self) -> usize {
        self.input_bound
    }

    /// Allocated slot capacity (always equal to `input_bound`, never key span).
    #[must_use]
    pub fn slot_capacity(&self) -> usize {
        self.keys.capacity()
    }

    /// Number of distinct observed keys currently interned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether zero keys have been observed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Slice of observed keys indexed by compact slot ordinal (`0..len`).
    #[must_use]
    pub fn keys(&self) -> &[i128] {
        &self.keys
    }

    /// Validate that `key` falls inside the table's declared integer width range.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::KeyOutOfWidthRange`] if `key` is out of range.
    pub fn validate_key_value(&self, key: i128) -> Result<(), ObservedGroupError> {
        let Some((lo, hi)) = self.key_width.integer_range() else {
            return Err(ObservedGroupError::KeyType(
                ObservedGroupKeyError::WidthExceedsI128(self.key_width),
            ));
        };
        if key < lo || key > hi {
            return Err(ObservedGroupError::KeyOutOfWidthRange {
                key,
                width: self.key_width,
            });
        }
        Ok(())
    }

    /// Look up or assign the compact slot for `key`.
    ///
    /// Returns `(slot, is_new)`. Repeated keys reuse their existing slot without
    /// consuming additional capacity.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::KeyOutOfWidthRange`] if `key` falls outside the
    /// declared width or [`ObservedGroupError::CapacityExceeded`] if inserting a new
    /// key would exceed `input_bound`.
    pub fn intern_key(&mut self, key: i128) -> Result<(MemberOrdinal, bool), ObservedGroupError> {
        self.validate_key_value(key)?;
        if let Some(&slot) = self.slot_by_key.get(&key) {
            return Ok((slot, false));
        }
        if self.keys.len() >= self.input_bound {
            return Err(ObservedGroupError::CapacityExceeded {
                input_bound: self.input_bound,
            });
        }
        let slot = MemberOrdinal(
            u128::try_from(self.keys.len()).map_err(|_| ObservedGroupError::Overflow)?,
        );
        self.keys.push(key);
        self.slot_by_key.insert(key, slot);
        Ok((slot, true))
    }

    /// Look up the compact slot for an already-interned key.
    #[must_use]
    pub fn slot_for_key(&self, key: i128) -> Option<MemberOrdinal> {
        self.slot_by_key.get(&key).copied()
    }

    /// Translate an already-interned key to a compact [`FieldAddress`].
    #[must_use]
    pub fn address_for_key(&self, key: i128) -> Option<FieldAddress> {
        self.slot_for_key(key).map(FieldAddress::CompactOrdinal)
    }

    /// Recover the exact semantic key stored at compact slot `slot`.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::SlotOutOfRange`] when `slot` is outside `0..len`.
    pub fn key_for_slot(&self, slot: MemberOrdinal) -> Result<i128, ObservedGroupError> {
        let index = usize::try_from(slot.0).map_err(|_| ObservedGroupError::SlotOutOfRange {
            slot,
            len: self.keys.len(),
        })?;
        self.keys
            .get(index)
            .copied()
            .ok_or(ObservedGroupError::SlotOutOfRange {
                slot,
                len: self.keys.len(),
            })
    }

    /// Materialize the observed image `g(S)` as a reusable [`SpaceDomainSpec`].
    ///
    /// Axis positions match this table's compact slot ordinals 1-to-1, so
    /// `encode_value(k)` and `decode_index(slot)` agree with `slot_for_key` and
    /// `key_for_slot`. Empty observations yield an empty domain of exact cardinality 0.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::Overflow`] if `len()` does not fit in `u64`.
    pub fn to_space_domain(
        &self,
        types: &mut TypeTable,
        space_def_id: DefId,
        axis_def_id: DefId,
        axis_name: LexSymbol,
    ) -> Result<SpaceDomainSpec, ObservedGroupError> {
        let count = u64::try_from(self.keys.len()).map_err(|_| ObservedGroupError::Overflow)?;
        let extent = types.intern_index(IndexExpr::Literal(count));
        let values = self.keys.iter().copied().map(SpaceAxisValue::Int).collect();
        let axis = SpaceAxisSpec {
            def_id: axis_def_id,
            origin: None,
            name: axis_name,
            order: 0,
            ty: self.key_ty,
            domain: SpaceAxisDomain::Values(values),
            extent,
            requires_runtime_uniqueness_check: false,
        };
        Ok(SpaceDomainSpec {
            space_def_id,
            type_param_names: Vec::new(),
            axes: vec![axis],
            methods: Vec::new(),
            predicate: SpacePredicateExpr::bool(true),
        })
    }
}

/// Bounded, observation-local field keyed by observed non-null integer identities.
///
/// Stores cell payloads densely in `0..len` (bounded by `input_bound`, never key span)
/// and tracks cell presence in a separate LSB-first packed validity bitmask matching
/// [`MaskedFieldDomainLayout`]. A present group whose value is zero stays strictly
/// distinct from an absent key or a reserved-but-unpopulated slot.
#[derive(Debug, Clone)]
pub struct ObservedGroupField<T> {
    key_table: ObservedGroupKeyTable,
    values: Vec<Option<T>>,
    present_bits: Vec<u8>,
    present_count: usize,
}

impl<T> ObservedGroupField<T> {
    /// Create an empty observed-group field over an initialized key table.
    ///
    /// Any keys already interned in `key_table` receive aligned, unpopulated slots
    /// (`is_present_slot` is `false` until observed or explicitly populated).
    #[must_use]
    pub fn new(key_table: ObservedGroupKeyTable) -> Self {
        let bound = key_table.input_bound();
        let slot_count = key_table.len();
        let mut values = Vec::with_capacity(bound.max(slot_count));
        values.resize_with(slot_count, || None);
        Self {
            key_table,
            values,
            present_bits: vec![0u8; bound.max(slot_count).div_ceil(8)],
            present_count: 0,
        }
    }

    /// Create an empty observed-group field bounded to `input_bound` distinct keys.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError`] if `key_ty` is unsupported or `input_bound` is invalid.
    pub fn with_input_bound(
        input_bound: usize,
        key_ty: TypeId,
        types: &TypeTable,
    ) -> Result<Self, ObservedGroupError> {
        let key_table = ObservedGroupKeyTable::new(input_bound, key_ty, types)?;
        validate_input_bound(input_bound, std::mem::size_of::<Option<T>>())?;
        Ok(Self::new(key_table))
    }

    /// Borrow the underlying key-to-slot table.
    #[must_use]
    pub const fn key_table(&self) -> &ObservedGroupKeyTable {
        &self.key_table
    }

    /// Number of interned key slots (including any reserved-but-unpopulated slots).
    #[must_use]
    pub fn len(&self) -> usize {
        self.key_table.len()
    }

    /// Number of slots with their independent validity bit set.
    #[must_use]
    pub const fn present_count(&self) -> usize {
        self.present_count
    }

    /// Whether no observed present groups exist in this field.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.present_count == 0
    }

    /// Hard upper bound on distinct keys (the input bound).
    #[must_use]
    pub const fn input_bound(&self) -> usize {
        self.key_table.input_bound()
    }

    /// Allocated slot capacity (equal to `input_bound`, never key span).
    #[must_use]
    pub fn slot_capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Raw LSB-first packed presence bitmask sized to `input_bound.div_ceil(8)`.
    #[must_use]
    pub fn mask_bits(&self) -> &[u8] {
        &self.present_bits
    }

    /// Whether `slot` is in range and has its independent validity bit set.
    #[must_use]
    pub fn is_present_slot(&self, slot: MemberOrdinal) -> bool {
        let Ok(index) = usize::try_from(slot.0) else {
            return false;
        };
        bit_is_set(&self.present_bits, index) && self.values.get(index).is_some_and(Option::is_some)
    }

    /// Whether `key` has been observed and has its independent validity bit set.
    #[must_use]
    pub fn is_present_key(&self, key: i128) -> bool {
        self.key_table
            .slot_for_key(key)
            .is_some_and(|slot| self.is_present_slot(slot))
    }

    /// Reserve a slot for `key` with an unpopulated placeholder value (validity bit stays `0`).
    ///
    /// This keeps slot identity independent of payload content: reading the reserved slot
    /// before a value is observed fails with [`ObservedGroupError::SlotAbsent`].
    ///
    /// # Errors
    /// Returns [`ObservedGroupError`] if `key` is out of width range or exceeds `input_bound`.
    pub fn reserve_slot(
        &mut self,
        key: i128,
        placeholder: T,
    ) -> Result<(MemberOrdinal, bool), ObservedGroupError> {
        let (slot, is_new) = self.key_table.intern_key(key)?;
        if is_new {
            self.values.push(Some(placeholder));
        }
        Ok((slot, is_new))
    }

    /// Store `value` into an already-interned slot and mark its validity bit present.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::SlotOutOfRange`] if `slot` is outside `0..len`.
    pub fn set_slot_value(
        &mut self,
        slot: MemberOrdinal,
        value: T,
    ) -> Result<(), ObservedGroupError> {
        let index = usize::try_from(slot.0).map_err(|_| ObservedGroupError::SlotOutOfRange {
            slot,
            len: self.values.len(),
        })?;
        let Some(cell) = self.values.get_mut(index) else {
            return Err(ObservedGroupError::SlotOutOfRange {
                slot,
                len: self.values.len(),
            });
        };
        *cell = Some(value);
        if !bit_is_set(&self.present_bits, index) {
            set_bit(&mut self.present_bits, index);
            self.present_count += 1;
        }
        Ok(())
    }

    /// Observe a contribution for `key`.
    ///
    /// If `key` already has a present value, updates it in place via `combine`.
    /// If `key` is new (or previously reserved without a value), stores `init` and sets
    /// its validity bit independent of whether `init` equals zero.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError`] if key validation, capacity bounds, or `combine` fail.
    pub fn observe_with(
        &mut self,
        key: i128,
        init: T,
        combine: impl FnOnce(&mut T) -> Result<(), ObservedGroupError>,
    ) -> Result<MemberOrdinal, ObservedGroupError> {
        let (slot, is_new) = self.key_table.intern_key(key)?;
        let index = usize::try_from(slot.0).map_err(|_| ObservedGroupError::Overflow)?;
        if is_new {
            self.values.push(Some(init));
            set_bit(&mut self.present_bits, index);
            self.present_count += 1;
        } else if bit_is_set(&self.present_bits, index) {
            let cell = self
                .values
                .get_mut(index)
                .and_then(Option::as_mut)
                .ok_or(ObservedGroupError::SlotAbsent { slot })?;
            combine(cell)?;
        } else {
            let len = self.values.len();
            let cell = self
                .values
                .get_mut(index)
                .ok_or(ObservedGroupError::SlotOutOfRange { slot, len })?;
            *cell = Some(init);
            set_bit(&mut self.present_bits, index);
            self.present_count += 1;
        }
        Ok(slot)
    }

    /// Read the observed value for `key`, returning `None` if absent or unpopulated.
    #[must_use]
    pub fn get_by_key(&self, key: i128) -> Option<&T> {
        let slot = self.key_table.slot_for_key(key)?;
        let index = usize::try_from(slot.0).ok()?;
        if !bit_is_set(&self.present_bits, index) {
            return None;
        }
        self.values.get(index)?.as_ref()
    }

    /// Read the observed value for `key`, guarding absent and unpopulated reads.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::AbsentKey`] if `key` was never observed or
    /// [`ObservedGroupError::SlotAbsent`] if its slot exists with its validity bit unset.
    pub fn get_checked_by_key(&self, key: i128) -> Result<&T, ObservedGroupError> {
        let Some(slot) = self.key_table.slot_for_key(key) else {
            return Err(ObservedGroupError::AbsentKey { key });
        };
        self.get_by_slot(slot).map(|(_, value)| value)
    }

    /// Read `(key, &value)` at compact slot `slot`, guarding out-of-range and absent slots.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::SlotOutOfRange`] or [`ObservedGroupError::SlotAbsent`].
    pub fn get_by_slot(&self, slot: MemberOrdinal) -> Result<(i128, &T), ObservedGroupError> {
        let key = self.key_table.key_for_slot(slot)?;
        let index = usize::try_from(slot.0).map_err(|_| ObservedGroupError::SlotOutOfRange {
            slot,
            len: self.values.len(),
        })?;
        let slot_entry = self
            .values
            .get(index)
            .ok_or(ObservedGroupError::SlotOutOfRange {
                slot,
                len: self.values.len(),
            })?;
        if !bit_is_set(&self.present_bits, index) {
            return Err(ObservedGroupError::SlotAbsent { slot });
        }
        let value = slot_entry
            .as_ref()
            .ok_or(ObservedGroupError::SlotAbsent { slot })?;
        Ok((key, value))
    }

    /// Translate an observed, present key into its compact [`FieldAddress`].
    #[must_use]
    pub fn address_for_key(&self, key: i128) -> Option<FieldAddress> {
        let slot = self.key_table.slot_for_key(key)?;
        self.is_present_slot(slot)
            .then_some(FieldAddress::CompactOrdinal(slot))
    }

    /// Iterate over present entries `(key, slot, &value)`. Order is unspecified (`#4944`).
    pub fn iter_present(&self) -> impl Iterator<Item = (i128, MemberOrdinal, &T)> {
        self.key_table
            .keys()
            .iter()
            .copied()
            .zip(self.values.iter())
            .enumerate()
            .filter_map(|(index, (key, value))| {
                if bit_is_set(&self.present_bits, index) {
                    value
                        .as_ref()
                        .map(|val| (key, MemberOrdinal(index as u128), val))
                } else {
                    None
                }
            })
    }

    /// Compare two independent observations strictly by key membership and cell value,
    /// ignoring internal slot assignment and iteration order (`#4944`).
    #[must_use]
    pub fn same_observed_entries(&self, other: &Self) -> bool
    where
        T: PartialEq,
    {
        if self.present_count != other.present_count {
            return false;
        }
        self.iter_present()
            .all(|(key, _, value)| other.get_by_key(key) == Some(value))
    }

    /// Export this field's validity bitmask as a reusable [`MaskedFieldDomainLayout`]
    /// sized to the observed slot count (`len`, never key span).
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::Overflow`] if `len` does not fit in `u64`.
    pub fn to_masked_layout(&self) -> Result<MaskedFieldDomainLayout, ObservedGroupError> {
        let len = self.len();
        let capacity = u64::try_from(len).map_err(|_| ObservedGroupError::Overflow)?;
        let byte_len = len.div_ceil(8);
        let mut mask_bits = self.present_bits[..byte_len].to_vec();
        if let Some(last) = mask_bits.last_mut() {
            let rem = len & 7;
            if rem != 0 {
                *last &= (1u8 << rem) - 1;
            }
        }
        Ok(MaskedFieldDomainLayout {
            shape: vec![capacity],
            capacity,
            mask_bits,
        })
    }

    /// Materialize the observed key image `g(S)` as a reusable [`SpaceDomainSpec`].
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::Overflow`] if `len` does not fit in `u64`.
    pub fn to_observed_space_domain(
        &self,
        types: &mut TypeTable,
        space_def_id: DefId,
        axis_def_id: DefId,
        axis_name: LexSymbol,
    ) -> Result<SpaceDomainSpec, ObservedGroupError> {
        self.key_table
            .to_space_domain(types, space_def_id, axis_def_id, axis_name)
    }
}

impl ObservedGroupField<i64> {
    /// Observe one checked `i64` additive contribution for `key`.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::Overflow`] on signed `i64` overflow or any key/capacity error.
    pub fn observe_sum_i64(
        &mut self,
        key: i128,
        delta: i64,
    ) -> Result<MemberOrdinal, ObservedGroupError> {
        self.observe_with(key, delta, |acc| {
            *acc = acc.checked_add(delta).ok_or(ObservedGroupError::Overflow)?;
            Ok(())
        })
    }
}

impl ObservedGroupField<i128> {
    /// Observe one checked `i128` additive contribution for `key`.
    ///
    /// # Errors
    /// Returns [`ObservedGroupError::Overflow`] on signed `i128` overflow or any key/capacity error.
    pub fn observe_sum_i128(
        &mut self,
        key: i128,
        delta: i128,
    ) -> Result<MemberOrdinal, ObservedGroupError> {
        self.observe_with(key, delta, |acc| {
            *acc = acc.checked_add(delta).ok_or(ObservedGroupError::Overflow)?;
            Ok(())
        })
    }
}

pub(crate) fn validate_input_bound(
    input_bound: usize,
    elem_bytes: usize,
) -> Result<(), ObservedGroupError> {
    let fits_i64 = i64::try_from(input_bound).is_ok();
    let fits_budget = u128::try_from(input_bound).is_ok_and(|n| n <= EXACT_COUNT_BUDGET);
    let fits_bytes = input_bound
        .checked_mul(elem_bytes)
        .is_some_and(|bytes| isize::try_from(bytes).is_ok());
    if !(fits_i64 && fits_budget && fits_bytes) {
        return Err(ObservedGroupError::InvalidInputBound { input_bound });
    }
    Ok(())
}

#[inline]
fn bit_is_set(bits: &[u8], index: usize) -> bool {
    bits.get(index >> 3)
        .is_some_and(|byte| (byte & (1u8 << (index & 7))) != 0)
}

#[inline]
fn set_bit(bits: &mut [u8], index: usize) {
    if let Some(byte) = bits.get_mut(index >> 3) {
        *byte |= 1u8 << (index & 7);
    }
}
