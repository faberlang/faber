//! Typed finite axis domains and specialization for computational spaces (`spatium`).
//!
//! `TypeTable` records one [`SpaceDomainSpec`] per checked `spatium` declaration,
//! retaining axis declaration order, declared coordinate types, finite domain values
//! or bounded integer ranges, and symbolic or concrete extents. Downstream passes
//! (constraints, methods, shape/cardinality queries, specialization, and MIR lowering)
//! consume this shared representation rather than re-interpreting raw HIR expressions.

use crate::index::{
    IndexArithmeticError, IndexExpr, IndexId, add_index_constant, add_index_terms,
    divide_index_exact, evaluate_index_dimension, index_terms_linear_equal, scale_index,
    subtract_index_terms,
};
use crate::space_count::SpaceCount;
use crate::{AppliedArg, DefId, Primitive, SpaceRef, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};

use radix_lexer::{Interner, Symbol as LexSymbol};
use serde::{Deserialize, Serialize};

pub(crate) fn collect_space_refinement_spans(space: &SpaceRef, out: &mut FxHashSet<(u32, u32)>) {
    match space {
        SpaceRef::Named(_) => {}
        SpaceRef::Specialize { base, .. } | SpaceRef::Apply { base, .. } => {
            collect_space_refinement_spans(base, out)
        }
        SpaceRef::Refine { base, span } => {
            out.insert(*span);
            collect_space_refinement_spans(base, out);
        }
        SpaceRef::Mapping { domain, codomain }
        | SpaceRef::Binder {
            domain,
            body: codomain,
            ..
        } => {
            collect_space_refinement_spans(domain, out);
            collect_space_refinement_spans(codomain, out);
        }
        SpaceRef::Binary { left, right, .. } | SpaceRef::Relation { left, right } => {
            collect_space_refinement_spans(left, out);
            collect_space_refinement_spans(right, out);
        }
    }
}

/// Consumer-local deduplication key for an imported [`SpaceRef::Refine`] witness.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ImportedSpaceRefinementKey {
    /// Stable provider/package/module identity of the owning interface, when known.
    pub interface_identity: Option<(String, Option<String>, Vec<String>)>,
    /// Imported base space reference, keeping identity-less imports of distinct spaces separate.
    pub base: SpaceRef,
    /// Producer source byte range `(start, end)` of the refinement block.
    pub source_span: (u32, u32),
    /// Normalized membership predicate in the consumer's symbol/definition space.
    pub predicate: SpacePredicateExpr,
}

/// Structured point coordinate value produced by decoding a nested ordinary space axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpacePointValue {
    /// Domain identity of the coordinate value (the axis's declared point type under
    /// Ruling 5, or the source domain when decoded directly from [`SpaceAxisDomain::Space`]).
    pub space: SpaceRef,
    /// Inner coordinate values in declaration order of `space`.
    pub coordinates: Vec<SpaceAxisValue>,
}

/// Static compile-time value of a coordinate or bound in a finite space axis domain.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceAxisValue {
    /// Exact integer constant (signed or unsigned).
    Int(i128),
    /// Parameter-dependent natural expression (for example `Side`, `Side / 2`, `Side + 1`).
    SizeExpr(IndexId),
    /// Finite IEEE-754 float bit pattern with `-0.0` canonicalized to `+0.0`.
    FloatBits(u64),
    /// Boolean literal value.
    Bool(bool),
    /// String or ASCII literal value as interned text.
    Text(LexSymbol),
    /// Unit enum variant definition identity (`Enum.Variant`).
    EnumVariant(DefId),
    /// Explicit `nihil` / `null` literal.
    Nil,
    /// Structured coordinate value belonging to a nested ordinary space domain.
    Point(SpacePointValue),
}

impl SpaceAxisValue {
    /// Canonicalize `-0.0` to `+0.0` so signed zero compares equal as an axis coordinate.
    #[must_use]
    pub fn canonical_f64_bits(value: f64) -> u64 {
        if value == 0.0 {
            0.0_f64.to_bits()
        } else {
            value.to_bits()
        }
    }

    /// Extract a concrete integer value if this value does not depend on unbound parameters.
    #[must_use]
    pub fn as_i128(&self, types: &TypeTable) -> Option<i128> {
        match self {
            Self::Int(value) => Some(*value),
            Self::SizeExpr(index_id) => evaluate_index_dimension(*index_id, types)
                .ok()
                .flatten()
                .and_then(|v| i128::try_from(v).ok()),
            Self::FloatBits(_)
            | Self::Bool(_)
            | Self::Text(_)
            | Self::EnumVariant(_)
            | Self::Nil
            | Self::Point(_) => None,
        }
    }

    /// Substitute `size` parameters into this coordinate value, folding concrete results.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if parameter substitution produces a negative
    /// extent, division by zero, non-integral division, or overflow.
    pub fn substitute(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &mut TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        match self {
            Self::SizeExpr(index_id) => {
                let substituted = substitute_index_expr(types, *index_id, subst)?;
                match evaluate_index_dimension(substituted, types)? {
                    Some(concrete) => i128::try_from(concrete)
                        .map(Self::Int)
                        .map_err(|_| IndexArithmeticError::Overflow),
                    None => Ok(Self::SizeExpr(substituted)),
                }
            }
            Self::Point(point) => {
                let mut coordinates = Vec::with_capacity(point.coordinates.len());
                for coord in &point.coordinates {
                    coordinates.push(coord.substitute(subst, types)?);
                }
                Ok(Self::Point(SpacePointValue {
                    space: point.space.clone(),
                    coordinates,
                }))
            }
            other => Ok(other.clone()),
        }
    }

    /// Substitute `size` parameters into this coordinate value without mutating `types`.
    ///
    /// Concrete results fold into [`Self::Int`]; bare parameter references map directly to
    /// their bound [`IndexId`]s.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if parameter substitution produces invalid arithmetic.
    pub fn substitute_readonly(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        match self {
            Self::SizeExpr(index_id) => {
                match evaluate_index_dimension_with_subst(*index_id, types, subst)? {
                    Some(concrete) => i128::try_from(concrete)
                        .map(Self::Int)
                        .map_err(|_| IndexArithmeticError::Overflow),
                    None => {
                        if let IndexExpr::Param(sym) = types.get_index(*index_id)
                            && let Some(&replacement) = subst.get(sym)
                        {
                            return Ok(Self::SizeExpr(replacement));
                        }
                        if index_expr_references_subst(*index_id, types, subst) {
                            Err(IndexArithmeticError::NotScalar)
                        } else {
                            Ok(Self::SizeExpr(*index_id))
                        }
                    }
                }
            }
            Self::Point(point) => {
                let mut coordinates = Vec::with_capacity(point.coordinates.len());
                for coord in &point.coordinates {
                    coordinates.push(coord.substitute_readonly(subst, types)?);
                }
                Ok(Self::Point(SpacePointValue {
                    space: point.space.clone(),
                    coordinates,
                }))
            }
            other => Ok(other.clone()),
        }
    }

    /// Format this value for diagnostic reporting.
    #[must_use]
    pub fn display_key(&self, interner: &Interner, types: &TypeTable) -> String {
        match self {
            Self::Int(value) => value.to_string(),
            Self::SizeExpr(index_id) => match evaluate_index_dimension(*index_id, types) {
                Ok(Some(concrete)) => concrete.to_string(),
                _ => format_index_expr(types, *index_id, interner),
            },
            Self::FloatBits(bits) => f64::from_bits(*bits).to_string(),
            Self::Bool(value) => value.to_string(),
            Self::Text(sym) => format!("{:?}", interner.resolve(*sym)),
            Self::EnumVariant(def_id) => format!("variant#{}", def_id.0),
            Self::Nil => "nil".to_owned(),
            Self::Point(point) => {
                let parts: Vec<String> = point
                    .coordinates
                    .iter()
                    .map(|coord| coord.display_key(interner, types))
                    .collect();
                format!("point({})", parts.join(", "))
            }
        }
    }

    /// Check whether any embedded [`IndexId`] is in bounds of `indices_len`.
    #[must_use]
    pub fn refs_in_bounds(&self, indices_len: usize) -> bool {
        match self {
            Self::SizeExpr(index_id) => (index_id.0 as usize) < indices_len,
            Self::Point(point) => {
                space_ref_index_refs_in_bounds(&point.space, indices_len)
                    && point
                        .coordinates
                        .iter()
                        .all(|coord| coord.refs_in_bounds(indices_len))
            }
            Self::Int(_)
            | Self::FloatBits(_)
            | Self::Bool(_)
            | Self::Text(_)
            | Self::EnumVariant(_)
            | Self::Nil => true,
        }
    }
}

/// Finite domain representation of one `spatium` axis.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceAxisDomain {
    /// Explicit finite ordered coordinate list (`[2, 4, 8]`, `[2, Side]`, etc.).
    Values(Vec<SpaceAxisValue>),
    /// Bounded integer range (`0 ‥ Side`, `1 … N`, `0 ‥ 10 per 2`).
    IntRange {
        /// Lower bound expression.
        start: SpaceAxisValue,
        /// Upper bound expression.
        end: SpaceAxisValue,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride (defaults to `1`).
        step: u64,
    },
    /// Admitted finite ordinary space or mapping domain supplying point coordinates
    /// (`axis point<D> a ∈ S`).
    ///
    /// Under Rulings 2 and 3, a named point- or function-valued axis contributes
    /// exactly one logical dimension with extent equal to the inner domain's
    /// admitted member count (`S.length()`) rather than expanding into one axis
    /// per key or inner coordinate. Under Ruling 5, every admitted member of the
    /// source must satisfy the axis's declared coordinate type.
    Space(SpaceRef),
}

impl SpaceAxisDomain {
    /// Whether this domain contains any unresolved `size`-parameterized coordinate values
    /// in an explicit list (which could collide dynamically if not statically specialized).
    #[must_use]
    pub fn has_symbolic_list_values(&self) -> bool {
        match self {
            Self::Values(values) => values
                .iter()
                .any(|value| matches!(value, SpaceAxisValue::SizeExpr(_))),
            Self::IntRange { .. } | Self::Space(_) => false,
        }
    }

    /// Find the first statically detectable duplicate coordinate in this domain, if any.
    ///
    /// Concrete constants, equivalent symbolic expressions (`Side` vs `Side + 0`), and
    /// matching literal scalars are all detected. Strict positive-step integer ranges never
    /// contain duplicate coordinates.
    #[must_use]
    pub fn find_static_duplicate(&self, types: &TypeTable) -> Option<(usize, SpaceAxisValue)> {
        let Self::Values(values) = self else {
            return None;
        };
        let mut seen_ints: FxHashSet<i128> = FxHashSet::default();
        let mut seen_floats: FxHashSet<u64> = FxHashSet::default();
        let mut seen_bools: FxHashSet<bool> = FxHashSet::default();
        let mut seen_texts: FxHashSet<LexSymbol> = FxHashSet::default();
        let mut seen_variants: FxHashSet<DefId> = FxHashSet::default();
        let mut seen_nil = false;
        let mut seen_symbolic: Vec<IndexId> = Vec::new();

        for (index, value) in values.iter().enumerate() {
            if let Some(int_val) = value.as_i128(types) {
                if !seen_ints.insert(int_val) {
                    return Some((index, value.clone()));
                }
                continue;
            }
            match value {
                SpaceAxisValue::Int(v) => {
                    if !seen_ints.insert(*v) {
                        return Some((index, value.clone()));
                    }
                }
                SpaceAxisValue::SizeExpr(idx) => {
                    if seen_symbolic
                        .iter()
                        .any(|prev| index_terms_linear_equal(*prev, *idx, types))
                    {
                        return Some((index, value.clone()));
                    }
                    seen_symbolic.push(*idx);
                }
                SpaceAxisValue::FloatBits(bits) => {
                    if !seen_floats.insert(*bits) {
                        return Some((index, value.clone()));
                    }
                }
                SpaceAxisValue::Bool(b) => {
                    if !seen_bools.insert(*b) {
                        return Some((index, value.clone()));
                    }
                }
                SpaceAxisValue::Text(sym) => {
                    if !seen_texts.insert(*sym) {
                        return Some((index, value.clone()));
                    }
                }
                SpaceAxisValue::EnumVariant(def_id) => {
                    if !seen_variants.insert(*def_id) {
                        return Some((index, value.clone()));
                    }
                }
                SpaceAxisValue::Nil => {
                    if seen_nil {
                        return Some((index, value.clone()));
                    }
                    seen_nil = true;
                }
                SpaceAxisValue::Point(_) => {}
            }
        }
        None
    }

    /// Compute the symbolic or concrete cardinality of this axis domain.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if extent computation overflows `u64`.
    pub fn compute_extent(&self, types: &mut TypeTable) -> Result<IndexId, IndexArithmeticError> {
        match self {
            Self::Values(values) => Ok(types.intern_index(IndexExpr::Literal(values.len() as u64))),
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                if let (Some(lo), Some(hi)) = (start.as_i128(types), end.as_i128(types)) {
                    let count = compute_int_range_count(lo, hi, *inclusive, *step)?;
                    return Ok(types.intern_index(IndexExpr::Literal(count)));
                }
                if *step == 1 {
                    match (start, end) {
                        (SpaceAxisValue::Int(0), SpaceAxisValue::SizeExpr(end_idx)) => {
                            if !*inclusive {
                                return Ok(*end_idx);
                            }
                            return add_index_constant(types, *end_idx, 1);
                        }
                        (SpaceAxisValue::Int(1), SpaceAxisValue::SizeExpr(end_idx))
                            if *inclusive =>
                        {
                            // For every natural `N >= 0`: `1 … 0` has 0 elements and `1 … N` has N.
                            return Ok(*end_idx);
                        }
                        (SpaceAxisValue::SizeExpr(s), SpaceAxisValue::SizeExpr(e))
                            if index_terms_linear_equal(*s, *e, types) =>
                        {
                            return Ok(
                                types.intern_index(IndexExpr::Literal(u64::from(*inclusive)))
                            );
                        }
                        _ => {}
                    }
                }
                Ok(types.unspecified_shape())
            }
            Self::Space(source_ref) => {
                // Ruling 3: a nested point or mapping axis has extent equal to the inner
                // domain's admitted member count (`Inner.length()`), computed without
                // expanding any coordinate list or key set.
                if crate::space_mapping::is_mapping_ref(source_ref, types) {
                    let mut arena = crate::space_expr::SpaceExprArena::default();
                    return match crate::space_mapping::member_count(source_ref, types, &mut arena) {
                        Ok(Some(crate::space_expr::SpaceMemberCount::Exact(id)))
                            if arena.is_concrete(id) =>
                        {
                            let extent = arena
                                .materialize(id, 64)
                                .and_then(|count| count.to_u128())
                                .and_then(|v| u64::try_from(v).ok());
                            Ok(match extent {
                                Some(extent) => types.intern_index(IndexExpr::Literal(extent)),
                                None => types.unspecified_shape(),
                            })
                        }
                        Ok(_)
                        | Err(
                            crate::space_mapping::MappingCountError::Specialize(_)
                            | crate::space_mapping::MappingCountError::Recursion
                            | crate::space_mapping::MappingCountError::ExpressionLimit
                            | crate::space_mapping::MappingCountError::BudgetExceeded,
                        ) => Ok(types.unspecified_shape()),
                        Err(
                            crate::space_mapping::MappingCountError::Arithmetic(err)
                            | crate::space_mapping::MappingCountError::Capacity(
                                SpaceCapacityError::Arithmetic(err),
                            ),
                        ) => Err(err),
                    };
                }
                let Some(inner) = types
                    .resolve_space_ref_domain_readonly(source_ref)
                    .ok()
                    .flatten()
                else {
                    return Ok(types.unspecified_shape());
                };
                let metrics = match inner.metrics(types) {
                    Ok(metrics) => metrics,
                    Err(SpaceCapacityError::Arithmetic(err)) => return Err(err),
                };
                let Some(count) = metrics.cardinality.exact() else {
                    return Ok(types.unspecified_shape());
                };
                match count.to_u128().and_then(|v| u64::try_from(v).ok()) {
                    Some(extent) => Ok(types.intern_index(IndexExpr::Literal(extent))),
                    None => Ok(types.unspecified_shape()),
                }
            }
        }
    }

    /// Check whether every embedded [`IndexId`] is in bounds of `indices_len`.
    #[must_use]
    pub fn refs_in_bounds(&self, indices_len: usize) -> bool {
        match self {
            Self::Values(values) => values.iter().all(|v| v.refs_in_bounds(indices_len)),
            Self::IntRange { start, end, .. } => {
                start.refs_in_bounds(indices_len) && end.refs_in_bounds(indices_len)
            }
            Self::Space(source) => space_ref_index_refs_in_bounds(source, indices_len),
        }
    }
}

fn space_ref_index_refs_in_bounds(space: &SpaceRef, indices_len: usize) -> bool {
    match space {
        SpaceRef::Named(_) => true,
        SpaceRef::Specialize { base, args } => {
            space_ref_index_refs_in_bounds(base, indices_len)
                && args.iter().all(|arg| match arg {
                    AppliedArg::Size(id) => (id.0 as usize) < indices_len,
                    AppliedArg::Type(_) | AppliedArg::Policy(_) => true,
                })
        }
        SpaceRef::Refine { base, .. } | SpaceRef::Apply { base, .. } => {
            space_ref_index_refs_in_bounds(base, indices_len)
        }
        SpaceRef::Mapping {
            domain: left,
            codomain: right,
        }
        | SpaceRef::Binder {
            domain: left,
            body: right,
            ..
        }
        | SpaceRef::Binary { left, right, .. }
        | SpaceRef::Relation { left, right } => {
            space_ref_index_refs_in_bounds(left, indices_len)
                && space_ref_index_refs_in_bounds(right, indices_len)
        }
    }
}

/// Portable identity of an axis or method in its defining space and module.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceMemberOrigin {
    /// Provider identity.
    pub provider: String,
    /// Optional package identity.
    pub package: Option<String>,
    /// Defining module path.
    pub module_path: Vec<String>,
    /// Defining space name.
    pub space: String,
    /// Original axis or method name.
    pub member: String,
}

/// Typed, declaration-ordered metadata for one axis of a `spatium`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceAxisSpec {
    /// Resolved axis definition identity (`HirSpaceAxis::def_id`).
    pub def_id: DefId,
    /// Defining member identity when reconstructed from a portable interface.
    #[serde(default)]
    pub origin: Option<SpaceMemberOrigin>,
    /// Axis coordinate name in the matching interner.
    pub name: LexSymbol,
    /// Zero-based declaration position matching `HirSpaceDecl::axes`.
    pub order: u32,
    /// Resolved coordinate element type (`Primitive::Unsigned` for `size`, or an ordinary type).
    pub ty: TypeId,
    /// Finite domain definition (values list or bounded integer range).
    pub domain: SpaceAxisDomain,
    /// Symbolic or concrete cardinality (number of coordinate choices along this axis).
    pub extent: IndexId,
    /// Whether a dynamic runtime check is required to reject duplicate coordinates
    /// if unresolved symbolic `size` parameters remain in an explicit list domain.
    pub requires_runtime_uniqueness_check: bool,
}

/// Typed metadata for one zero-argument expression method of a `spatium`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceMethodSpec {
    /// Resolved method definition identity (`HirSpaceMethod::def_id`).
    pub def_id: DefId,
    /// Defining member identity when reconstructed from a portable interface.
    #[serde(default)]
    pub origin: Option<SpaceMemberOrigin>,
    /// Method name in the matching interner.
    pub name: LexSymbol,
    /// Zero-based declaration position matching `HirSpaceDecl::methods`.
    pub order: u32,
    /// Resolved declared result type.
    pub return_ty: TypeId,
    /// Enclosing space axes referenced by this method (direct or transitive),
    /// deduplicated and ordered by axis declaration order.
    pub axis_deps: Vec<DefId>,
    /// Original method size parameters and their current specialized index expressions.
    pub size_bindings: Vec<(LexSymbol, IndexId)>,
}

/// Name collision in a Cartesian product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceProductError {
    /// A generic operand has not been specialized.
    Unspecialized,
    /// Both sides expose the same axis name or identity.
    Axis(LexSymbol),
    /// A method conflicts with another method or an axis.
    Method(LexSymbol),
}

/// Incompatible operands for a set operation on space coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceSetError {
    /// A generic operand has not been specialized.
    Unspecialized,
    /// The operands do not describe the same axes and positions.
    IncompatibleAxes,
    /// The operands do not expose the same method bindings.
    IncompatibleMethods,
}

/// Relation between two compatible spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceRelation {
    /// Equal members.
    Equal,
    /// Unequal members.
    NotEqual,
    /// Proper subset.
    Subset,
    /// Subset or equal.
    SubsetEq,
    /// Proper superset.
    Superset,
    /// Superset or equal.
    SupersetEq,
}

impl SpaceRelation {
    /// Authored Unicode operator glyph for diagnostics.
    #[must_use]
    pub const fn glyph(self) -> &'static str {
        match self {
            Self::Equal => "≡",
            Self::NotEqual => "≢",
            Self::Subset => "⊂",
            Self::SubsetEq => "⊆",
            Self::Superset => "⊃",
            Self::SupersetEq => "⊇",
        }
    }
}

/// Four-way Ruling 4 classification for storing an individual point value into
/// a destination `point<Dest>` slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointStoreCompatibility {
    /// Membership is statically proven; no runtime check is required.
    ProvenFit,
    /// Compatible origins, but the value (or every source member) violates the
    /// destination membership invariant. Reject at compile time, even with `←`.
    ProvenViolation,
    /// Compatible origins, membership neither proven nor disproven statically.
    /// Record a checked destination-membership obligation for host lowering (`#4479`).
    UnresolvedCompatible,
    /// Unrelated/incompatible space origins. Preserve the existing type-mismatch error.
    Incompatible,
}

/// Native dense scalar element kinds admitted by initial compact scalar fields
/// on the host runtime (`#4442`).
///
/// Excludes boxed/widened elements (`f16`, `bf16`, `i8`, `i16`, `u16`, complex,
/// text), decimals, bit-packed integers/floats, and bounded mapping points (`#4444`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactScalarFieldKind {
    /// IEEE binary32 (`4` bytes, `4`-byte aligned).
    F32,
    /// IEEE binary64 (`8` bytes, `8`-byte aligned).
    F64,
    /// Signed 32-bit integer (`4` bytes, `4`-byte aligned).
    I32,
    /// Signed 64-bit integer (`8` bytes, `8`-byte aligned).
    I64,
    /// Unsigned 8-bit integer (`1` byte, `1`-byte aligned).
    U8,
    /// Unsigned 32-bit integer (`4` bytes, `4`-byte aligned).
    U32,
    /// Unsigned 64-bit integer (`8` bytes, `8`-byte aligned).
    U64,
    /// Boolean byte (`1` byte, `1`-byte aligned; strictly `0` or `1`).
    Bool,
}

impl CompactScalarFieldKind {
    /// Element storage size in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::U8 | Self::Bool => 1,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Required element backing alignment in bytes.
    #[must_use]
    pub const fn elem_align(self) -> u64 {
        self.elem_bytes()
    }
}

/// Classify a field element type as one of the native dense scalar kinds
/// supported by compact host field views (`#4442`).
#[must_use]
pub fn compact_scalar_field_kind(
    types: &TypeTable,
    element: TypeId,
) -> Option<CompactScalarFieldKind> {
    use crate::{BitsWidth, NumericWidth, Primitive, Type};
    let mut current = types.peel_access_marker(element).1;
    loop {
        match types.get(current) {
            Type::Alias(_, inner) => current = types.peel_access_marker(*inner).1,
            Type::Primitive(Primitive::Bool) => return Some(CompactScalarFieldKind::Bool),
            Type::Primitive(Primitive::Float) => return Some(CompactScalarFieldKind::F64),
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                return Some(CompactScalarFieldKind::I64);
            }
            Type::Primitive(Primitive::Unsigned) => return Some(CompactScalarFieldKind::U64),
            Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => {
                return Some(CompactScalarFieldKind::F32);
            }
            Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
                return Some(CompactScalarFieldKind::F64);
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::I32) => {
                return Some(CompactScalarFieldKind::I32);
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::I64) => {
                return Some(CompactScalarFieldKind::I64);
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::U8) | Type::Bits(BitsWidth::B8) => {
                return Some(CompactScalarFieldKind::U8);
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::U32) | Type::Bits(BitsWidth::B32) => {
                return Some(CompactScalarFieldKind::U32);
            }
            Type::SizedNumeric(Primitive::Int, NumericWidth::U64) | Type::Bits(BitsWidth::B64) => {
                return Some(CompactScalarFieldKind::U64);
            }
            _ => return None,
        }
    }
}

/// Positional layout and packed validity bitmask for a concrete rectangular
/// masked domain-indexed field (`#4443`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskedFieldDomainLayout {
    /// Base rectangular extents in declared axis order (length = rank >= 1).
    pub shape: Vec<u64>,
    /// Product of `shape` (number of dense positions in the rectangular base).
    pub capacity: u64,
    /// LSB-first packed validity bitmask of length `capacity.div_ceil(8)`.
    pub mask_bits: Vec<u8>,
}

/// Errors returned when validating a domain for rectangular masked field layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskedFieldDomainError {
    /// Function/mapping spaces have no rectangular positional layout.
    MappingDomain,
    /// Unresolved, dependent/ragged, or non-concrete domain.
    NotPositional,
    /// Shape/capacity exceeds `EXACT_COUNT_BUDGET`, host index width, or byte count overflows.
    LayoutInvalid,
}

fn check_masked_field_shape_from_spec(
    types: &TypeTable,
    spec: &SpaceDomainSpec,
    kind: CompactScalarFieldKind,
) -> Result<(Vec<u64>, u64), MaskedFieldDomainError> {
    if spec.axes.is_empty() {
        return Err(MaskedFieldDomainError::NotPositional);
    }
    let metrics = spec
        .metrics_with_budget(types, EXACT_COUNT_BUDGET)
        .map_err(|_| MaskedFieldDomainError::LayoutInvalid)?;
    let mut shape = Vec::with_capacity(metrics.shape.len());
    let mut capacity: u64 = 1;
    for dim in metrics.shape {
        let Some(dim_u64) = dim else {
            return Err(MaskedFieldDomainError::LayoutInvalid);
        };
        if i64::try_from(dim_u64).is_err() {
            return Err(MaskedFieldDomainError::LayoutInvalid);
        }
        capacity = capacity
            .checked_mul(dim_u64)
            .ok_or(MaskedFieldDomainError::LayoutInvalid)?;
        shape.push(dim_u64);
    }
    if i64::try_from(capacity).is_err() || u128::from(capacity) > EXACT_COUNT_BUDGET {
        return Err(MaskedFieldDomainError::LayoutInvalid);
    }
    let byte_ok = usize::try_from(capacity)
        .ok()
        .and_then(|n| n.checked_mul(usize::try_from(kind.elem_bytes()).ok()?))
        .is_some_and(|bytes| isize::try_from(bytes).is_ok());
    if !byte_ok {
        return Err(MaskedFieldDomainError::LayoutInvalid);
    }
    Ok((shape, capacity))
}

fn resolve_positional_masked_spec(
    types: &TypeTable,
    domain: &SpaceRef,
) -> Result<SpaceDomainSpec, MaskedFieldDomainError> {
    if crate::space_mapping::is_mapping_ref(domain, types) {
        return Err(MaskedFieldDomainError::MappingDomain);
    }
    if let SpaceRef::Named(id) = domain
        && types
            .space_dependent_domain(*id)
            .is_some_and(|dep| dep.has_axis_domain_dependency())
    {
        return Err(MaskedFieldDomainError::NotPositional);
    }
    if let SpaceRef::Specialize { base, .. } = domain
        && let SpaceRef::Named(base_id) = base.as_ref()
        && let Some(family) = types.space_family(*base_id)
        && family
            .dependent_domain
            .as_ref()
            .is_some_and(|dep| dep.has_axis_domain_dependency())
    {
        return Err(MaskedFieldDomainError::NotPositional);
    }
    match types.resolve_space_ref_domain_readonly(domain) {
        Ok(Some(spec)) => Ok(spec),
        _ => Err(MaskedFieldDomainError::NotPositional),
    }
}

/// Validate a domain's positional rectangular shape for a masked field without
/// enumerating its per-position mask bits (`#4443`).
///
/// # Errors
/// Returns [`MaskedFieldDomainError`] for mapping, dependent/ragged, non-concrete,
/// or overflowing domains.
pub fn masked_field_domain_shape(
    types: &TypeTable,
    domain: &SpaceRef,
    kind: CompactScalarFieldKind,
) -> Result<Vec<u64>, MaskedFieldDomainError> {
    let spec = resolve_positional_masked_spec(types, domain)?;
    let (shape, _) = check_masked_field_shape_from_spec(types, &spec, kind)?;
    Ok(shape)
}

/// Compute the positional rectangular shape and LSB-first packed validity bitmask
/// for a masked field domain (`#4443`).
///
/// # Errors
/// Returns [`MaskedFieldDomainError`] for mapping, dependent/ragged, non-concrete,
/// overflowing, or statically undecodable domains.
pub fn masked_field_domain_layout(
    types: &TypeTable,
    domain: &SpaceRef,
    kind: CompactScalarFieldKind,
) -> Result<MaskedFieldDomainLayout, MaskedFieldDomainError> {
    let spec = resolve_positional_masked_spec(types, domain)?;
    let (shape, capacity) = check_masked_field_shape_from_spec(types, &spec, kind)?;
    let byte_len = usize::try_from(capacity)
        .map_err(|_| MaskedFieldDomainError::LayoutInvalid)?
        .div_ceil(8);
    let mut mask_bits = vec![0u8; byte_len];
    for pos in 0..capacity {
        let point = spec
            .decode_dense_position(DensePosition(u128::from(pos)), types)
            .map_err(|_| MaskedFieldDomainError::LayoutInvalid)?;
        if point.is_member {
            let idx = usize::try_from(pos).map_err(|_| MaskedFieldDomainError::LayoutInvalid)?;
            mask_bits[idx >> 3] |= 1u8 << (idx & 7);
        }
    }
    Ok(MaskedFieldDomainLayout {
        shape,
        capacity,
        mask_bits,
    })
}

/// Nullable element kinds admitted by compact host field views (`#4963`):
/// stored in a dense `TENSOR_KIND_OPT` backing (`0` for `none`, live `Present` box
/// pointer when present) so presence and payload are strictly distinct (including
/// `none` vs `0` and `none` vs present `""`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactNullableFieldKind {
    /// Nullable native dense scalar (`Option<T>`).
    Scalar(CompactScalarFieldKind),
    /// Nullable UTF-8 `string` (`Option<string>`).
    String,
}

/// Classify a field element type as a host-supported nullable compact element
/// (`T ∪ none` over a native dense scalar or `string`, `#4963`).
#[must_use]
pub fn compact_nullable_field_kind(
    types: &TypeTable,
    element: TypeId,
) -> Option<CompactNullableFieldKind> {
    use crate::{Primitive, Type};
    let peeled = types.peel_access_marker(element).1;
    let inner = types.nullable_inner(peeled)?;
    let mut current = types.peel_access_marker(inner).1;
    loop {
        match types.get(current) {
            Type::Alias(_, next) => current = types.peel_access_marker(*next).1,
            Type::Primitive(Primitive::String) => return Some(CompactNullableFieldKind::String),
            _ => {
                return compact_scalar_field_kind(types, current)
                    .map(CompactNullableFieldKind::Scalar);
            }
        }
    }
}

/// Element kinds admitted by compact host field views (`#4442`, `#4444`, `#4963`):
/// native dense scalars, bounded finite mapping points stored as canonical
/// fixed-width unsigned ordinals while preserving nominal `point<M>` identity,
/// or nullable scalars/`string` backed by `TENSOR_KIND_OPT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactFieldElementKind {
    /// Native dense scalar cell (`#4442`).
    Scalar(CompactScalarFieldKind),
    /// Bounded finite mapping point packed into an unsigned dense carrier (`#4444`).
    MappingPoint(crate::space_mapping_point::BoundedMappingPointElement),
    /// Nullable dense scalar or `string` stored in a boxed optional carrier (`#4963`).
    Nullable(CompactNullableFieldKind),
}

impl CompactFieldElementKind {
    /// Element storage size in bytes.
    #[must_use]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::Scalar(kind) => kind.elem_bytes(),
            Self::MappingPoint(mapping) => mapping.carrier.elem_bytes(),
            Self::Nullable(_) => 8,
        }
    }

    /// Required element backing alignment in bytes.
    #[must_use]
    pub const fn elem_align(self) -> u64 {
        match self {
            Self::Scalar(kind) => kind.elem_align(),
            Self::MappingPoint(mapping) => mapping.carrier.elem_align(),
            Self::Nullable(_) => 8,
        }
    }

    /// Native dense backing scalar kind for runtime validation, or `None` for
    /// boxed optional (`TENSOR_KIND_OPT`) nullable fields.
    #[must_use]
    pub const fn backing_scalar_kind(self) -> Option<CompactScalarFieldKind> {
        match self {
            Self::Scalar(kind) => Some(kind),
            Self::MappingPoint(mapping) => Some(match mapping.carrier {
                crate::space_mapping_point::MappingPointCarrier::U8 => CompactScalarFieldKind::U8,
                crate::space_mapping_point::MappingPointCarrier::U32 => CompactScalarFieldKind::U32,
                crate::space_mapping_point::MappingPointCarrier::U64 => CompactScalarFieldKind::U64,
            }),
            Self::Nullable(_) => None,
        }
    }

    /// Runtime validation bound for `TENSOR_VALIDATE_COMPACT_FIELD`.
    /// Returns `0` when no upper-bound scan is required.
    #[must_use]
    pub const fn validation_cardinality_limit(self) -> u64 {
        match self {
            Self::Scalar(_) | Self::Nullable(_) => 0,
            Self::MappingPoint(mapping) => mapping.validation_cardinality_limit(),
        }
    }

    /// Verify that a backing tensor's element type matches this field element's
    /// required storage representation without weakening domain identity.
    #[must_use]
    pub fn matches_backing_element(
        self,
        types: &TypeTable,
        src_elem: TypeId,
        dst_elem: TypeId,
    ) -> bool {
        match self {
            Self::Scalar(kind) => {
                compact_scalar_field_kind(types, src_elem) == Some(kind)
                    && types.equals(src_elem, dst_elem)
            }
            Self::MappingPoint(mapping) => {
                crate::space_mapping_point::is_exact_mapping_carrier_type(
                    types,
                    src_elem,
                    mapping.carrier,
                )
            }
            Self::Nullable(kind) => {
                compact_nullable_field_kind(types, src_elem) == Some(kind)
                    && types.equals(src_elem, dst_elem)
            }
        }
    }
}

/// Classify a field element type as a host-supported compact scalar, bounded
/// finite mapping point, or nullable scalar/`string` element (`#4442`, `#4444`, `#4963`).
#[must_use]
pub fn compact_field_element_kind(
    types: &TypeTable,
    element: TypeId,
) -> Option<CompactFieldElementKind> {
    if let Some(kind) = compact_scalar_field_kind(types, element) {
        return Some(CompactFieldElementKind::Scalar(kind));
    }
    if let Some(kind) = compact_nullable_field_kind(types, element) {
        return Some(CompactFieldElementKind::Nullable(kind));
    }
    crate::space_mapping_point::bounded_mapping_point_element(types, element)
        .map(CompactFieldElementKind::MappingPoint)
}

/// Return the physical element type stored inside a compact field's backing tensor:
/// `element` itself for dense scalars and nullable elements, or the already-interned
/// fixed-width unsigned carrier (`u8`/`u32`/`u64`) for bounded mapping points.
#[must_use]
pub fn compact_field_carrier_type(types: &TypeTable, element: TypeId) -> Option<TypeId> {
    match compact_field_element_kind(types, element)? {
        CompactFieldElementKind::Scalar(_) | CompactFieldElementKind::Nullable(_) => Some(element),
        CompactFieldElementKind::MappingPoint(mapping) => {
            let width = mapping.carrier.numeric_width();
            types
                .find_sized_numeric(crate::Primitive::Int, width)
                .or_else(|| {
                    (mapping.carrier == crate::space_mapping_point::MappingPointCarrier::U64)
                        .then(|| types.primitive(crate::Primitive::Unsigned))
                })
        }
    }
}

/// Translated physical address in a field's backing layout for a key interpreted
/// in the field's receiving domain `D` (never in a narrower subset `Sub`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldAddress {
    /// Compact 1-D backing: physical element slot = `D.ordinal(p)`.
    CompactOrdinal(MemberOrdinal),
    /// Rectangular masked backing: physical coordinates = `D.indices(p)` at
    /// row-major dense position `dense_position` inside `D`'s base shape.
    MaskedPosition {
        /// Row-major dense position (`0..D.capacity()`) inside `D`'s base shape.
        dense_position: DensePosition,
        /// Zero-based axis indices in `D`'s declaration order.
        axis_indices: Vec<u64>,
    },
}

/// Error returned while proving a field key domain or translating a key into a
/// field's backing layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldTranslateError {
    /// Key domain is unrelated to or incompatible with the field domain
    /// (including equal-sized distinct spaces).
    IncompatibleDomain,
    /// Key domain shares compatible origins with the field domain, but subset
    /// containment is not proven.
    UnprovedTransport,
    /// Key coordinates or member are excluded by the key or field domain.
    InvalidMembership,
    /// A nested point coordinate's original domain is incompatible with or not
    /// proven contained in the expected axis domain.
    NestedDomainMismatch {
        /// Zero-based axis order containing the mismatched nested coordinate.
        axis_order: u32,
    },
    /// Domain decoding, cardinality, or budget check failed.
    Decode(SpaceDecodeError),
    /// Specializing a parameterized space failed.
    Specialize(SpaceSpecializeError),
}

/// Unary operator in a normalized static `spatium` membership predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpacePredicateUnOp {
    /// Logical negation (`!` / `non`).
    Not,
    /// Arithmetic negation (`-`).
    Neg,
    /// Bitwise complement (`~`).
    BitNot,
}

/// Binary operator in a normalized static `spatium` membership predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpacePredicateBinOp {
    /// Short-circuit logical conjunction (`&&` / `and` / `et`).
    And,
    /// Short-circuit logical disjunction (`||` / `or` / `aut`).
    Or,
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`): floor division on integers, IEEE-754 division on floats.
    Div,
    /// True division (`÷`): produces IEEE-754 `f64`.
    TrueDiv,
    /// Remainder (`%`): floor remainder on integers, IEEE-754 remainder on floats.
    Mod,
    /// Bitwise AND (`&`).
    BitAnd,
    /// Bitwise OR (`|`).
    BitOr,
    /// Bitwise XOR (`^`).
    BitXor,
    /// Left shift (`<<`).
    Shl,
    /// Right shift (`>>`).
    Shr,
    /// Value equality (`==` / `≡` / `===` / `≅` / `is`).
    Eq,
    /// Negated value equality (`!=` / `≢` / `!==` / `≇` / `is not`).
    NotEq,
    /// Less than (`<` / `≺`).
    Lt,
    /// Less than or equal (`<=` / `≼`).
    LtEq,
    /// Greater than (`>` / `≻`).
    Gt,
    /// Greater than or equal (`>=` / `≽`).
    GtEq,
}

/// One resolved projection step from a nested point coordinate into its inner space domain.
///
/// Steps after the root outer axis order are inner-domain relative and are therefore
/// never shifted by outer Cartesian product (`×`) axis offsets.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpacePredicateProjectionStep {
    /// Inner coordinate axis selected by zero-based declaration order in the inner domain.
    Axis {
        /// Zero-based declaration order inside the current inner domain.
        order: u32,
        /// Inner axis coordinate name in the matching interner.
        name: LexSymbol,
    },
    /// Zero-argument inner point method selected by zero-based declaration order.
    Method {
        /// Zero-based declaration order inside the current inner domain.
        order: u32,
        /// Inner method name in the matching interner.
        name: LexSymbol,
    },
}

/// Normalized static membership predicate expression over space axes, constants, and `size` params.
///
/// A constrained space domain represents the conjunction of every `with` (`cum`) predicate
/// and the negation of every whole `without` (`sine`) predicate. Unconstrained spaces use
/// `SpacePredicateExpr::bool(true)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpacePredicateExpr {
    /// Compile-time constant scalar or `size`-parameterized value.
    Value(SpaceAxisValue),
    /// Reference to an axis coordinate by zero-based declaration order (`0..axes.len()`).
    Axis(u32),
    /// Typed projection path starting from an outer coordinate axis (`0..axes.len()`).
    ///
    /// `axis` is shifted by [`Self::offset_axes`] when composed in a Cartesian product (`×`),
    /// while `steps` remain relative to the inner domain of `axes[axis]`.
    Projection {
        /// Outer coordinate axis index (zero-based declaration order).
        axis: u32,
        /// Non-empty sequence of inner axis or zero-argument method steps.
        steps: Vec<SpacePredicateProjectionStep>,
        /// Resolved static result type of the full projection path.
        ty: TypeId,
    },
    /// Unary operator application.
    Unary {
        /// Unary operator.
        op: SpacePredicateUnOp,
        /// Operand expression.
        operand: Box<Self>,
    },
    /// Binary operator application.
    Binary {
        /// Binary operator.
        op: SpacePredicateBinOp,
        /// Left operand expression.
        lhs: Box<Self>,
        /// Right operand expression.
        rhs: Box<Self>,
    },
    /// Static integer range membership (`value ∈ start‥end [per step]` or `∉`).
    InRange {
        /// Candidate scalar expression.
        value: Box<Self>,
        /// Range lower bound expression.
        start: Box<Self>,
        /// Range upper bound expression.
        end: Box<Self>,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
    /// Static finite list membership (`value ∈ [e1, e2, ...]` or `∉`).
    InList {
        /// Candidate scalar expression.
        value: Box<Self>,
        /// Candidate set elements.
        elements: Vec<Self>,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
}

impl SpacePredicateExpr {
    /// Shift axis references when this predicate becomes the right side of a product.
    pub fn offset_axes(&mut self, offset: u32) {
        match self {
            Self::Value(_) => {}
            Self::Axis(axis) | Self::Projection { axis, .. } => *axis += offset,
            Self::Unary { operand, .. } => operand.offset_axes(offset),
            Self::Binary { lhs, rhs, .. } => {
                lhs.offset_axes(offset);
                rhs.offset_axes(offset);
            }
            Self::InRange {
                value, start, end, ..
            } => {
                value.offset_axes(offset);
                start.offset_axes(offset);
                end.offset_axes(offset);
            }
            Self::InList {
                value, elements, ..
            } => {
                value.offset_axes(offset);
                for element in elements {
                    element.offset_axes(offset);
                }
            }
        }
    }

    /// Construct a constant boolean predicate leaf.
    #[must_use]
    pub const fn bool(value: bool) -> Self {
        Self::Value(SpaceAxisValue::Bool(value))
    }

    /// Construct a logical negation (`!operand`).
    #[must_use]
    pub fn not(operand: Self) -> Self {
        Self::Unary {
            op: SpacePredicateUnOp::Not,
            operand: Box::new(operand),
        }
    }

    /// Construct a short-circuit logical conjunction (`lhs && rhs`).
    #[must_use]
    pub fn and(lhs: Self, rhs: Self) -> Self {
        Self::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Construct a short-circuit logical disjunction (`lhs || rhs`).
    #[must_use]
    pub fn or(lhs: Self, rhs: Self) -> Self {
        Self::Binary {
            op: SpacePredicateBinOp::Or,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    /// Combine two predicates by conjunction, eliding trivial `true` identity operands.
    #[must_use]
    pub fn conjoin(lhs: Self, rhs: Self) -> Self {
        if matches!(lhs, Self::Value(SpaceAxisValue::Bool(true))) {
            rhs
        } else if matches!(rhs, Self::Value(SpaceAxisValue::Bool(true))) {
            lhs
        } else {
            Self::and(lhs, rhs)
        }
    }

    /// Combine an ordered sequence of normalized constraint predicates into one conjunction.
    #[must_use]
    pub fn conjunction(clauses: impl IntoIterator<Item = Self>) -> Self {
        let mut iter = clauses.into_iter();
        let Some(first) = iter.next() else {
            return Self::bool(true);
        };
        iter.fold(first, Self::and)
    }

    /// Substitute `size` generic parameters into this predicate expression.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if substituting a `size` argument triggers invalid
    /// index arithmetic or overflow.
    pub fn substitute(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &mut TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        match self {
            Self::Value(val) => val.substitute(subst, types).map(Self::Value),
            Self::Axis(order) => Ok(Self::Axis(*order)),
            Self::Projection { axis, steps, ty } => Ok(Self::Projection {
                axis: *axis,
                steps: steps.clone(),
                ty: *ty,
            }),
            Self::Unary { op, operand } => Ok(Self::Unary {
                op: *op,
                operand: Box::new(operand.substitute(subst, types)?),
            }),
            Self::Binary { op, lhs, rhs } => Ok(Self::Binary {
                op: *op,
                lhs: Box::new(lhs.substitute(subst, types)?),
                rhs: Box::new(rhs.substitute(subst, types)?),
            }),
            Self::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => Ok(Self::InRange {
                value: Box::new(value.substitute(subst, types)?),
                start: Box::new(start.substitute(subst, types)?),
                end: Box::new(end.substitute(subst, types)?),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            }),
            Self::InList {
                value,
                elements,
                negated,
            } => {
                let mut next_elements = Vec::with_capacity(elements.len());
                for elem in elements {
                    next_elements.push(elem.substitute(subst, types)?);
                }
                Ok(Self::InList {
                    value: Box::new(value.substitute(subst, types)?),
                    elements: next_elements,
                    negated: *negated,
                })
            }
        }
    }

    /// Substitute `size` parameters into this predicate expression without mutating `types`.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if substituting a `size` argument triggers invalid
    /// index arithmetic or overflow.
    pub fn substitute_readonly(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        match self {
            Self::Value(val) => val.substitute_readonly(subst, types).map(Self::Value),
            Self::Axis(order) => Ok(Self::Axis(*order)),
            Self::Projection { axis, steps, ty } => Ok(Self::Projection {
                axis: *axis,
                steps: steps.clone(),
                ty: *ty,
            }),
            Self::Unary { op, operand } => Ok(Self::Unary {
                op: *op,
                operand: Box::new(operand.substitute_readonly(subst, types)?),
            }),
            Self::Binary { op, lhs, rhs } => Ok(Self::Binary {
                op: *op,
                lhs: Box::new(lhs.substitute_readonly(subst, types)?),
                rhs: Box::new(rhs.substitute_readonly(subst, types)?),
            }),
            Self::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => Ok(Self::InRange {
                value: Box::new(value.substitute_readonly(subst, types)?),
                start: Box::new(start.substitute_readonly(subst, types)?),
                end: Box::new(end.substitute_readonly(subst, types)?),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            }),
            Self::InList {
                value,
                elements,
                negated,
            } => {
                let mut next_elements = Vec::with_capacity(elements.len());
                for elem in elements {
                    next_elements.push(elem.substitute_readonly(subst, types)?);
                }
                Ok(Self::InList {
                    value: Box::new(value.substitute_readonly(subst, types)?),
                    elements: next_elements,
                    negated: *negated,
                })
            }
        }
    }

    /// Partially evaluate this predicate with known constant coordinates (`Some`) and
    /// runtime/unknown coordinates (`None`), respecting left-to-right short-circuiting.
    ///
    /// Returns `Some(true)` if statically guaranteed satisfied, `Some(false)` if statically
    /// guaranteed violated, or `None` if evaluation depends on an unknown coordinate or
    /// runtime-trapping arithmetic.
    #[must_use]
    pub fn eval_partial(
        &self,
        coords: &[Option<SpaceAxisValue>],
        types: Option<&TypeTable>,
    ) -> Option<bool> {
        match eval_predicate_expr_partial(self, coords, types) {
            Some(SpaceAxisValue::Bool(result)) => Some(result),
            _ => None,
        }
    }

    /// Check whether every embedded [`IndexId`] is in bounds of `indices_len`.
    #[must_use]
    pub fn refs_in_bounds(&self, indices_len: usize) -> bool {
        match self {
            Self::Value(val) => val.refs_in_bounds(indices_len),
            Self::Axis(_) | Self::Projection { .. } => true,
            Self::Unary { operand, .. } => operand.refs_in_bounds(indices_len),
            Self::Binary { lhs, rhs, .. } => {
                lhs.refs_in_bounds(indices_len) && rhs.refs_in_bounds(indices_len)
            }
            Self::InRange {
                value, start, end, ..
            } => {
                value.refs_in_bounds(indices_len)
                    && start.refs_in_bounds(indices_len)
                    && end.refs_in_bounds(indices_len)
            }
            Self::InList {
                value, elements, ..
            } => {
                value.refs_in_bounds(indices_len)
                    && elements.iter().all(|elem| elem.refs_in_bounds(indices_len))
            }
        }
    }

    /// Return `true` if this predicate references any coordinate axis.
    #[must_use]
    pub fn mentions_axis(&self) -> bool {
        match self {
            Self::Value(_) => false,
            Self::Axis(_) | Self::Projection { .. } => true,
            Self::Unary { operand, .. } => operand.mentions_axis(),
            Self::Binary { lhs, rhs, .. } => lhs.mentions_axis() || rhs.mentions_axis(),
            Self::InRange {
                value, start, end, ..
            } => value.mentions_axis() || start.mentions_axis() || end.mentions_axis(),
            Self::InList {
                value, elements, ..
            } => value.mentions_axis() || elements.iter().any(Self::mentions_axis),
        }
    }

    /// Return `true` if this predicate contains an unresolved `size`-parameterized expression.
    #[must_use]
    pub fn has_unbound_size_param(&self, types: Option<&TypeTable>) -> bool {
        match self {
            Self::Value(SpaceAxisValue::SizeExpr(index_id)) => types
                .and_then(|t| evaluate_index_dimension(*index_id, t).ok().flatten())
                .is_none(),
            Self::Value(_) | Self::Axis(_) | Self::Projection { .. } => false,
            Self::Unary { operand, .. } => operand.has_unbound_size_param(types),
            Self::Binary { lhs, rhs, .. } => {
                lhs.has_unbound_size_param(types) || rhs.has_unbound_size_param(types)
            }
            Self::InRange {
                value, start, end, ..
            } => {
                value.has_unbound_size_param(types)
                    || start.has_unbound_size_param(types)
                    || end.has_unbound_size_param(types)
            }
            Self::InList {
                value, elements, ..
            } => {
                value.has_unbound_size_param(types)
                    || elements
                        .iter()
                        .any(|elem| elem.has_unbound_size_param(types))
            }
        }
    }

    /// Return `true` if this expression contains operations that could trap at evaluation time
    /// (division, modulo, bit-shifts, or non-positive range strides).
    #[must_use]
    fn may_trap_in_short_circuit(&self) -> bool {
        match self {
            Self::Value(_) | Self::Axis(_) => false,
            Self::Projection { .. } => true,
            Self::Unary { operand, .. } => operand.may_trap_in_short_circuit(),
            Self::Binary { op, lhs, rhs } => {
                matches!(
                    op,
                    SpacePredicateBinOp::Div
                        | SpacePredicateBinOp::TrueDiv
                        | SpacePredicateBinOp::Mod
                        | SpacePredicateBinOp::Shl
                        | SpacePredicateBinOp::Shr
                ) || lhs.may_trap_in_short_circuit()
                    || rhs.may_trap_in_short_circuit()
            }
            Self::InRange {
                value,
                start,
                end,
                step,
                ..
            } => {
                *step == 0
                    || value.may_trap_in_short_circuit()
                    || start.may_trap_in_short_circuit()
                    || end.may_trap_in_short_circuit()
            }
            Self::InList {
                value, elements, ..
            } => {
                value.may_trap_in_short_circuit()
                    || elements.iter().any(Self::may_trap_in_short_circuit)
            }
        }
    }

    /// Fold this predicate to a static boolean if its truth value is known without
    /// enumerating axis coordinates (for example `true`, `false`, `!true`, `with false`,
    /// `without true`, or constant scalar comparisons).
    #[must_use]
    pub fn constant_bool(&self, types: Option<&TypeTable>) -> Option<bool> {
        if !self.mentions_axis() && !self.has_unbound_size_param(types) {
            return match eval_predicate_expr(self, &[], types) {
                Ok(SpaceAxisValue::Bool(b)) => Some(b),
                _ => None,
            };
        }
        match self {
            Self::Value(SpaceAxisValue::Bool(b)) => Some(*b),
            Self::Unary {
                op: SpacePredicateUnOp::Not,
                operand,
            } => operand.constant_bool(types).map(|b| !b),
            Self::Binary {
                op: SpacePredicateBinOp::And,
                lhs,
                rhs,
            } => match lhs.constant_bool(types) {
                Some(false) => Some(false),
                Some(true) => rhs.constant_bool(types),
                None => {
                    if rhs.constant_bool(types) == Some(false)
                        && !lhs.has_unbound_size_param(types)
                        && !lhs.may_trap_in_short_circuit()
                    {
                        Some(false)
                    } else {
                        None
                    }
                }
            },
            Self::Binary {
                op: SpacePredicateBinOp::Or,
                lhs,
                rhs,
            } => match lhs.constant_bool(types) {
                Some(true) => Some(true),
                Some(false) => rhs.constant_bool(types),
                None => {
                    if rhs.constant_bool(types) == Some(true)
                        && !lhs.has_unbound_size_param(types)
                        && !lhs.may_trap_in_short_circuit()
                    {
                        Some(true)
                    } else {
                        None
                    }
                }
            },
            _ => None,
        }
    }
}

/// Failure while evaluating a [`SpaceDomainSpec`]'s normalized membership predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpacePredicateEvalError {
    /// Coordinate slice length did not match `axes.len()`.
    ArityMismatch {
        /// Expected axis count.
        expected: usize,
        /// Provided coordinate count.
        actual: usize,
    },
    /// Predicate or coordinate referenced an unbound `size` generic parameter.
    UnboundSizeParam,
    /// Predicate referenced an axis ordinal outside `coords`.
    InvalidAxis(u32),
    /// Evaluation encountered division or modulo by zero.
    DivideByZero,
    /// Evaluation encountered integer overflow, non-finite float, or invalid shift count.
    ArithmeticOverflow,
    /// Operand values were incompatible with the operator.
    TypeMismatch,
    /// Root predicate did not evaluate to a Boolean value.
    NonBooleanResult,
    /// Predicate evaluation encountered a nested point-axis domain not yet supported here.
    UnsupportedDomain,
}

/// Typed axis-domain signature of a `spatium` (declaration or specialized domain).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceDomainSpec {
    /// Defining space declaration identity.
    pub space_def_id: DefId,
    /// Generic parameter names in declaration order (e.g. `[Side]`).
    pub type_param_names: Vec<LexSymbol>,
    /// Axes in declaration order (`0..axes.len()`).
    pub axes: Vec<SpaceAxisSpec>,
    /// Zero-argument expression methods in declaration order (`0..methods.len()`).
    #[serde(default)]
    pub methods: Vec<SpaceMethodSpec>,
    /// Normalized static membership predicate (`Bool(true)` when unconstrained).
    pub predicate: SpacePredicateExpr,
}

/// Checked finite mapping declaration, retaining the two operand identities.
/// Unlike a rectangular domain this has no axes of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceMappingSpec {
    /// Declaration parameters in source order, for later specialization.
    pub type_param_names: Vec<LexSymbol>,
    /// Input space.
    pub domain: SpaceRef,
    /// Output space.
    pub codomain: SpaceRef,
    /// An alias retains its original reference and specialization scope.
    /// When present it is authoritative over the operand snapshots.
    pub alias: Option<SpaceRef>,
}

/// Immutable runtime value witness supplied to a space family application.
///
/// Distinct from [`AppliedArg::Size`]: identity is keyed by binding [`DefId`],
/// never by source spelling or numeric ordinal payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpaceWitnessArg {
    /// Resolved binding identity of the immutable witness in scope.
    pub def_id: DefId,
    /// Semantic type of the supplied witness argument.
    pub ty: TypeId,
}

/// Declared generic/witness parameter of a parameterized space family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceFamilyParam {
    /// Generic parameter definition identity.
    pub def_id: DefId,
    /// Declared parameter name (used only for diagnostics and display).
    pub name: LexSymbol,
    /// Explicit `space`/`point` witness kind when authored.
    pub kind: Option<radix_syntax::SpaceParamKind>,
    /// Whether this parameter is a compile-time `size` witness.
    pub is_size: bool,
}

/// Declared immutable value parameter of a space family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceFamilyValueParam {
    /// Parameter definition identity inside the family declaration.
    pub def_id: DefId,
    /// Declared parameter name (used only for diagnostics and display).
    pub name: LexSymbol,
    /// Declared parameter type (may reference generic `space T` / `point P` witnesses).
    pub ty: TypeId,
    /// Whether the family's axes, constraints, or methods reference this parameter.
    pub used: bool,
}

/// Checked signature and equivalence metadata for a space family or partial alias.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceFamilySpec {
    /// Canonical root family declaration (follows partial alias chains).
    pub root_def_id: DefId,
    /// Pre-bound generic/size/witness arguments accumulated by partial specialization aliases.
    pub partial_args: Vec<AppliedArg>,
    /// Generic/witness parameters still awaiting specialization at this family head.
    pub params: Vec<SpaceFamilyParam>,
    /// Immutable value parameters awaiting application.
    pub value_params: Vec<SpaceFamilyValueParam>,
    /// Checked domain when the family body does not depend on any value parameter
    /// (may still retain generic `size` parameters substituted through `partial_args`).
    pub constant_domain: Option<SpaceDomainSpec>,
    /// Normalized dependent body when the family references value parameters or earlier axes.
    pub dependent_domain: Option<crate::space_dependent::DependentSpaceSpec>,
}

/// Checked scoped evidence attached to a [`SpaceRef::Apply`] anchor.
///
/// Under Revised Ruling 8, a family application creates no new nominal domain:
/// compatibility compares canonical root family, generic args, immutable witness
/// [`DefId`]s, and — when provably value-independent — normalized [`SpaceDomainSpec`]s.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceApplicationWitness {
    /// Canonical root family declaration identity (resolved through partial aliases).
    pub root_def_id: DefId,
    /// Applied generic/size/witness arguments in `root_def_id`'s parameter order.
    pub generic_args: Vec<AppliedArg>,
    /// Immutable runtime value arguments in `root_def_id`'s value parameter order.
    pub value_args: Vec<SpaceWitnessArg>,
    /// Indices of value arguments actually referenced by the family definition.
    /// Empty means the applied domain is provably constant with respect to its arguments.
    pub dependent_value_args: Vec<usize>,
    /// Checked local domain when independent of all value arguments (after generic specialization).
    pub constant_domain: Option<SpaceDomainSpec>,
}

/// Checked descriptor for a dependent sum (`∑ t ∈ B { F(t) }`) or dependent
/// product / section (`∏ t ∈ B { F(t) }`) space expression (`#4425`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceBinderSpec {
    /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
    pub op: radix_syntax::SpaceBinderOp,
    /// Resolved base domain space reference (`B`).
    pub domain: SpaceRef,
    /// Resolved binder parameter identity (`t`).
    pub binder_def_id: DefId,
    /// Binder parameter name in the matching interner.
    pub binder_name: LexSymbol,
    /// Fiber domain reference (`F(t)` or constant `C`).
    pub body: SpaceRef,
    /// Resolved fiber classification (constant domain/ref, dependent family, or nested binder).
    pub body_fiber: Option<SpaceBinderFiber>,
    /// Source span `(start, end)` of the binder expression.
    pub span: (u32, u32),
}

impl SpaceBinderSpec {
    /// Return the fiber [`SpaceRef`] used for the stored payload field of a
    /// dependent sum (`∑`) point, or `None` for products and nested binders.
    #[must_use]
    pub fn sum_point_member_space(&self) -> Option<&SpaceRef> {
        if self.op != radix_syntax::SpaceBinderOp::Sum {
            return None;
        }
        match self.body_fiber.as_ref()? {
            SpaceBinderFiber::Constant(fiber_ref) => Some(fiber_ref),
            SpaceBinderFiber::ConstantDomain { .. } | SpaceBinderFiber::Family { .. } => {
                Some(&self.body)
            }
            SpaceBinderFiber::Nested => None,
        }
    }
}

/// Resolved fiber descriptor for a dependent binder body (`#4425`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceBinderFiber {
    /// Constant fiber space reference independent of the binder variable.
    Constant(SpaceRef),
    /// Family whose definition is provably independent of its value parameter.
    ConstantDomain {
        /// Canonical root family declaration identity.
        root_def_id: DefId,
        /// Pre-bound generic/size arguments accumulated through partial aliases.
        generic_args: Vec<AppliedArg>,
        /// Specialized local domain shared by all base points.
        domain: SpaceDomainSpec,
    },
    /// Dependent family applied directly to the binder variable (`t`).
    Family {
        /// Canonical root family declaration identity.
        root_def_id: DefId,
        /// Pre-bound generic/size arguments accumulated through partial aliases.
        generic_args: Vec<AppliedArg>,
        /// Normalized dependent domain specification (already specialized for `generic_args`).
        dependent_domain: Option<crate::space_dependent::DependentSpaceSpec>,
        /// Value parameter definition receiving the binder point.
        binder_param_def_id: Option<DefId>,
        /// Value parameter index receiving the binder point.
        binder_param_index: usize,
        /// Value parameter type expected for the binder point.
        binder_param_ty: TypeId,
    },
    /// Nested dependent binder body (`∑`/`∏` inside `∑`/`∏`).
    Nested,
}

/// Explicit three-valued compatibility result for dependent space references.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceFamilyCompatibility {
    /// Provably equivalent (same canonical family with identical dependent witnesses,
    /// or provably equivalent constant local domains).
    Equivalent,
    /// Provably incompatible (different root domains, mismatched axis domains/types,
    /// or non-equivalent constant member sets — even with equal cardinality).
    Incompatible,
    /// Equality cannot be established statically (e.g., value-dependent family with
    /// distinct or unregistered witness bindings).
    Unknown,
}

/// Failure while resolving or specializing a `spatium` domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceSpecializeError {
    /// Generic argument count did not match `type_param_names`.
    ArityMismatch,
    /// A `size` parameter received a non-`Size` applied argument.
    SortMismatch,
    /// A set expression combines incompatible axes or method bindings.
    IncompatibleSpaceOperands,
    /// Substituting a concrete `size` caused invalid index arithmetic (e.g. negative or non-integral).
    Arithmetic {
        /// Name of the failing axis.
        axis_name: LexSymbol,
        /// Zero-based declaration order of the failing axis.
        axis_order: u32,
        /// Underlying arithmetic failure.
        error: IndexArithmeticError,
    },
    /// Substituting a `size` parameter into the space predicate caused invalid index arithmetic.
    PredicateArithmetic(IndexArithmeticError),
    /// A concrete coordinate or range bound fell outside the axis's declared numeric type.
    ValueOutOfTypeRange {
        /// Name of the failing axis.
        axis_name: LexSymbol,
        /// Zero-based declaration order of the failing axis.
        axis_order: u32,
        /// Concrete out-of-range integer value.
        value: i128,
        /// Axis coordinate type.
        ty: TypeId,
    },
    /// Substituting concrete `size` arguments produced duplicate coordinates on an axis.
    DuplicateCoordinate {
        /// Name of the failing axis.
        axis_name: LexSymbol,
        /// Zero-based declaration order of the failing axis.
        axis_order: u32,
        /// Duplicate coordinate value.
        value: SpaceAxisValue,
    },
}

/// Default maximum rectangular bounding capacity (`65_536`) for exact constrained-domain
/// cardinality counting via streaming odometer iteration.
pub const EXACT_COUNT_BUDGET: u128 = 65_536;

/// Failure while computing the shape or rectangular bounding capacity of a [`SpaceDomainSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceCapacityError {
    /// Evaluating an axis extent failed with an index arithmetic error.
    Arithmetic(IndexArithmeticError),
}

/// Reason why a [`SpaceDomainSpec`]'s exact valid-member count (`cardinality`) was not
/// computed statically.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceCardinalityUnknownReason {
    /// Axis extents or the membership predicate still depend on unbound `size` parameters
    /// or unresolved symbolic expressions.
    Symbolic,
    /// Constrained space's rectangular capacity `bound` exceeds the counting iteration `limit`.
    BudgetExceeded {
        /// Concrete rectangular product (`capacity`) of the bounding box.
        bound: SpaceCount,
        /// Configured iteration budget limit.
        limit: u128,
    },
    /// Evaluating the membership predicate on a coordinate tuple failed (for example,
    /// division by zero or arithmetic overflow).
    PredicateError(SpacePredicateEvalError),
}

/// Exact or explicitly deferred valid-member count (`cardinality`) of a [`SpaceDomainSpec`].
///
/// Bounding rectangular `capacity` is never substituted for an unknown constrained count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceCardinality {
    /// Exact number of domain coordinates satisfying the space predicate.
    Exact(SpaceCount),
    /// Exact count was not determined; carries the explicit reason without approximation.
    Unknown {
        /// Why the exact count is unknown or deferred.
        reason: SpaceCardinalityUnknownReason,
    },
}

impl SpaceCardinality {
    /// Return the exact valid-member count if known, without narrowing.
    #[must_use]
    pub const fn exact(&self) -> Option<&SpaceCount> {
        match self {
            Self::Exact(count) => Some(count),
            Self::Unknown { .. } => None,
        }
    }

    /// Return `true` when the exact valid-member count is known.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        matches!(self, Self::Exact(_))
    }

    /// Return `true` when the valid-member count is unknown or deferred.
    #[must_use]
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown { .. })
    }

    /// Return the reason why the exact count is unknown, if applicable.
    #[must_use]
    pub const fn reason(&self) -> Option<&SpaceCardinalityUnknownReason> {
        match self {
            Self::Exact(_) => None,
            Self::Unknown { reason } => Some(reason),
        }
    }
}

/// Combined rank, symbolic/concrete extents, rectangular capacity, and valid-member
/// cardinality derived from one shared [`SpaceDomainSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpaceDomainMetrics {
    /// Number of coordinate axes (`rank`) in declaration order.
    pub rank: usize,
    /// Symbolic or concrete extent `IndexId` per axis in declaration order.
    pub extents: Vec<IndexId>,
    /// Concrete per-axis extent when statically known (`None` for symbolic axes).
    pub shape: Vec<Option<u64>>,
    /// Rectangular product of all axis extents when every axis is concrete (`None` when symbolic).
    pub capacity: Option<SpaceCount>,
    /// Exact valid-member count when known, or explicit `Unknown { reason }` when deferred.
    pub cardinality: SpaceCardinality,
}

impl SpaceDomainMetrics {
    /// Return the concrete shape vector when every axis extent is statically known.
    #[must_use]
    pub fn concrete_shape(&self) -> Option<Vec<u64>> {
        self.shape.iter().copied().collect()
    }
}

impl SpaceDomainSpec {
    /// Combine membership on the same typed, positioned axes.
    pub fn set_operation(
        &self,
        right: &Self,
        op: radix_syntax::SpaceBinOp,
        types: &TypeTable,
    ) -> Result<Self, SpaceSetError> {
        if !self.type_param_names.is_empty() || !right.type_param_names.is_empty() {
            return Err(SpaceSetError::Unspecialized);
        }
        if self.axes.len() != right.axes.len()
            || !self.axes.iter().zip(&right.axes).all(|(a, b)| {
                same_space_member(a.def_id, &a.origin, b.def_id, &b.origin)
                    && a.name == b.name
                    && a.order == b.order
                    && types.equals(a.ty, b.ty)
                    && compatible_axis_domains(&a.domain, &b.domain, types)
            })
        {
            return Err(SpaceSetError::IncompatibleAxes);
        }
        if self.methods.len() != right.methods.len()
            || !self.methods.iter().zip(&right.methods).all(|(a, b)| {
                same_space_member(a.def_id, &a.origin, b.def_id, &b.origin)
                    && a.name == b.name
                    && types.equals(a.return_ty, b.return_ty)
                    && a.axis_deps.len() == b.axis_deps.len()
                    && a.axis_deps
                        .iter()
                        .zip(&b.axis_deps)
                        .all(|(left, right_dep)| {
                            let left_pos = self.axes.iter().position(|axis| axis.def_id == *left);
                            let right_pos =
                                right.axes.iter().position(|axis| axis.def_id == *right_dep);
                            left_pos.is_some() && left_pos == right_pos
                        })
                    && a.size_bindings.len() == b.size_bindings.len()
                    && a.size_bindings
                        .iter()
                        .zip(&b.size_bindings)
                        .all(|((an, ai), (bn, bi))| {
                            an == bn && compatible_size_indices(*ai, *bi, types)
                        })
            })
        {
            return Err(SpaceSetError::IncompatibleMethods);
        }
        let mut result = self.clone();
        result.predicate = match op {
            radix_syntax::SpaceBinOp::Union => {
                SpacePredicateExpr::or(self.predicate.clone(), right.predicate.clone())
            }
            radix_syntax::SpaceBinOp::Intersection => {
                SpacePredicateExpr::conjoin(self.predicate.clone(), right.predicate.clone())
            }
            radix_syntax::SpaceBinOp::Difference => SpacePredicateExpr::conjoin(
                self.predicate.clone(),
                SpacePredicateExpr::not(right.predicate.clone()),
            ),
            radix_syntax::SpaceBinOp::Product => return Err(SpaceSetError::IncompatibleAxes),
        };
        Ok(result)
    }

    /// Combine independent axes, methods, and predicates in Cartesian product order.
    /// Rejects unspecialized operands and conflicting axis or method names.
    pub fn product(&self, right: &Self) -> Result<Self, SpaceProductError> {
        if !self.type_param_names.is_empty() || !right.type_param_names.is_empty() {
            return Err(SpaceProductError::Unspecialized);
        }
        for axis in &right.axes {
            if self.axes.iter().any(|left| {
                left.name == axis.name
                    || same_space_member(left.def_id, &left.origin, axis.def_id, &axis.origin)
            }) {
                return Err(SpaceProductError::Axis(axis.name));
            }
        }
        for method in &self.methods {
            if right.axes.iter().any(|axis| axis.name == method.name)
                || right.methods.iter().any(|other| {
                    other.name == method.name
                        || same_space_member(
                            other.def_id,
                            &other.origin,
                            method.def_id,
                            &method.origin,
                        )
                })
            {
                return Err(SpaceProductError::Method(method.name));
            }
        }
        for method in &right.methods {
            if self.axes.iter().any(|axis| axis.name == method.name) {
                return Err(SpaceProductError::Method(method.name));
            }
        }
        let mut axes = self.axes.clone();
        let offset = axes.len() as u32;
        axes.extend(right.axes.iter().cloned().map(|mut axis| {
            axis.order += offset;
            axis
        }));
        let mut predicate = right.predicate.clone();
        predicate.offset_axes(offset);
        let mut methods = self.methods.clone();
        let method_offset = methods.len() as u32;
        methods.extend(right.methods.iter().cloned().map(|mut method| {
            method.order += method_offset;
            method
        }));
        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: self.type_param_names.clone(),
            axes,
            methods,
            predicate: SpacePredicateExpr::conjoin(self.predicate.clone(), predicate),
        })
    }

    /// Number of coordinate axes (rank) in this space.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    /// Extents of every axis in declaration order.
    #[must_use]
    pub fn extents(&self) -> Vec<IndexId> {
        self.axes.iter().map(|axis| axis.extent).collect()
    }

    /// Look up an axis specification by its coordinate name.
    #[must_use]
    pub fn axis(&self, name: LexSymbol) -> Option<&SpaceAxisSpec> {
        self.axes.iter().find(|axis| axis.name == name)
    }

    /// Look up an axis specification by its resolved `DefId`.
    #[must_use]
    pub fn axis_by_def(&self, def_id: DefId) -> Option<&SpaceAxisSpec> {
        self.axes.iter().find(|axis| axis.def_id == def_id)
    }

    /// Look up a method specification by its method name.
    #[must_use]
    pub fn method(&self, name: LexSymbol) -> Option<&SpaceMethodSpec> {
        self.methods.iter().find(|method| method.name == name)
    }

    /// Look up a method specification by its resolved `DefId`.
    #[must_use]
    pub fn method_by_def(&self, def_id: DefId) -> Option<&SpaceMethodSpec> {
        self.methods.iter().find(|method| method.def_id == def_id)
    }

    /// Specialize this parameterized domain with concrete or symbolic applied arguments.
    ///
    /// Substitutes every `size` parameter in each axis's domain and in the normalized
    /// membership predicate, checks concrete integer values against each axis's declared
    /// numeric type, rejects duplicate coordinates as soon as known, and recomputes
    /// per-axis extents in declaration order.
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] if arity/sorts mismatch, arithmetic fails, a concrete
    /// value exceeds its axis type's range, or specialization introduces duplicate coordinates.
    pub fn specialize(
        &self,
        args: &[AppliedArg],
        types: &mut TypeTable,
    ) -> Result<Self, SpaceSpecializeError> {
        if self.type_param_names.len() != args.len() {
            return Err(SpaceSpecializeError::ArityMismatch);
        }
        let mut subst = FxHashMap::default();
        for (&param_name, arg) in self.type_param_names.iter().zip(args.iter()) {
            match arg {
                AppliedArg::Size(index_id) => {
                    subst.insert(param_name, *index_id);
                }
                AppliedArg::Type(_) | AppliedArg::Policy(_) => {
                    return Err(SpaceSpecializeError::SortMismatch);
                }
            }
        }

        let mut specialized_axes = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let specialized_domain = match &axis.domain {
                SpaceAxisDomain::Values(values) => {
                    let mut new_values = Vec::with_capacity(values.len());
                    for value in values {
                        let next_value = value.substitute(&subst, types).map_err(|error| {
                            SpaceSpecializeError::Arithmetic {
                                axis_name: axis.name,
                                axis_order: axis.order,
                                error,
                            }
                        })?;
                        if let Some(concrete) = next_value.as_i128(types)
                            && !value_fits_axis_type(types, axis.ty, concrete)
                        {
                            return Err(SpaceSpecializeError::ValueOutOfTypeRange {
                                axis_name: axis.name,
                                axis_order: axis.order,
                                value: concrete,
                                ty: axis.ty,
                            });
                        }
                        new_values.push(next_value);
                    }
                    SpaceAxisDomain::Values(new_values)
                }
                SpaceAxisDomain::IntRange {
                    start,
                    end,
                    inclusive,
                    step,
                } => {
                    let next_start = start.substitute(&subst, types).map_err(|error| {
                        SpaceSpecializeError::Arithmetic {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            error,
                        }
                    })?;
                    let next_end = end.substitute(&subst, types).map_err(|error| {
                        SpaceSpecializeError::Arithmetic {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            error,
                        }
                    })?;
                    if let Some(concrete) = next_start.as_i128(types)
                        && !value_fits_axis_type(types, axis.ty, concrete)
                    {
                        return Err(SpaceSpecializeError::ValueOutOfTypeRange {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            value: concrete,
                            ty: axis.ty,
                        });
                    }
                    if let Some(concrete) = next_end.as_i128(types)
                        && !value_fits_axis_type(types, axis.ty, concrete)
                    {
                        return Err(SpaceSpecializeError::ValueOutOfTypeRange {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            value: concrete,
                            ty: axis.ty,
                        });
                    }
                    SpaceAxisDomain::IntRange {
                        start: next_start,
                        end: next_end,
                        inclusive: *inclusive,
                        step: *step,
                    }
                }
                SpaceAxisDomain::Space(source) => SpaceAxisDomain::Space(source.clone()),
            };

            if let Some((_, dup_value)) = specialized_domain.find_static_duplicate(types) {
                return Err(SpaceSpecializeError::DuplicateCoordinate {
                    axis_name: axis.name,
                    axis_order: axis.order,
                    value: dup_value,
                });
            }

            let extent = specialized_domain.compute_extent(types).map_err(|error| {
                SpaceSpecializeError::Arithmetic {
                    axis_name: axis.name,
                    axis_order: axis.order,
                    error,
                }
            })?;
            let requires_runtime_uniqueness_check = specialized_domain.has_symbolic_list_values();

            specialized_axes.push(SpaceAxisSpec {
                def_id: axis.def_id,
                origin: axis.origin.clone(),
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain: specialized_domain,
                extent,
                requires_runtime_uniqueness_check,
            });
        }

        let predicate = self
            .predicate
            .substitute(&subst, types)
            .map_err(SpaceSpecializeError::PredicateArithmetic)?;

        let mut methods = self.methods.clone();
        for method in &mut methods {
            for (_, index) in &mut method.size_bindings {
                *index = substitute_index_expr(types, *index, &subst)
                    .map_err(SpaceSpecializeError::PredicateArithmetic)?;
            }
        }

        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes: specialized_axes,
            methods,
            predicate,
        })
    }

    /// Specialize this parameterized domain without mutating `types` (preserving symbolic
    /// `axis.extent` handles when reading from immutable type tables).
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] under the same conditions as [`Self::specialize`].
    pub fn specialize_readonly(
        &self,
        args: &[AppliedArg],
        types: &TypeTable,
    ) -> Result<Self, SpaceSpecializeError> {
        if self.type_param_names.len() != args.len() {
            return Err(SpaceSpecializeError::ArityMismatch);
        }
        let mut subst = FxHashMap::default();
        for (&param_name, arg) in self.type_param_names.iter().zip(args.iter()) {
            match arg {
                AppliedArg::Size(index_id) => {
                    subst.insert(param_name, *index_id);
                }
                AppliedArg::Type(_) | AppliedArg::Policy(_) => {
                    return Err(SpaceSpecializeError::SortMismatch);
                }
            }
        }

        let mut specialized_axes = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let specialized_domain = match &axis.domain {
                SpaceAxisDomain::Values(values) => {
                    let mut new_values = Vec::with_capacity(values.len());
                    for value in values {
                        let next_value =
                            value.substitute_readonly(&subst, types).map_err(|error| {
                                SpaceSpecializeError::Arithmetic {
                                    axis_name: axis.name,
                                    axis_order: axis.order,
                                    error,
                                }
                            })?;
                        if let Some(concrete) = next_value.as_i128(types)
                            && !value_fits_axis_type(types, axis.ty, concrete)
                        {
                            return Err(SpaceSpecializeError::ValueOutOfTypeRange {
                                axis_name: axis.name,
                                axis_order: axis.order,
                                value: concrete,
                                ty: axis.ty,
                            });
                        }
                        new_values.push(next_value);
                    }
                    SpaceAxisDomain::Values(new_values)
                }
                SpaceAxisDomain::IntRange {
                    start,
                    end,
                    inclusive,
                    step,
                } => {
                    let next_start = start.substitute_readonly(&subst, types).map_err(|error| {
                        SpaceSpecializeError::Arithmetic {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            error,
                        }
                    })?;
                    let next_end = end.substitute_readonly(&subst, types).map_err(|error| {
                        SpaceSpecializeError::Arithmetic {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            error,
                        }
                    })?;
                    if let Some(concrete) = next_start.as_i128(types)
                        && !value_fits_axis_type(types, axis.ty, concrete)
                    {
                        return Err(SpaceSpecializeError::ValueOutOfTypeRange {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            value: concrete,
                            ty: axis.ty,
                        });
                    }
                    if let Some(concrete) = next_end.as_i128(types)
                        && !value_fits_axis_type(types, axis.ty, concrete)
                    {
                        return Err(SpaceSpecializeError::ValueOutOfTypeRange {
                            axis_name: axis.name,
                            axis_order: axis.order,
                            value: concrete,
                            ty: axis.ty,
                        });
                    }
                    SpaceAxisDomain::IntRange {
                        start: next_start,
                        end: next_end,
                        inclusive: *inclusive,
                        step: *step,
                    }
                }
                SpaceAxisDomain::Space(source) => SpaceAxisDomain::Space(source.clone()),
            };

            if let Some((_, dup_value)) = specialized_domain.find_static_duplicate(types) {
                return Err(SpaceSpecializeError::DuplicateCoordinate {
                    axis_name: axis.name,
                    axis_order: axis.order,
                    value: dup_value,
                });
            }

            let requires_runtime_uniqueness_check = specialized_domain.has_symbolic_list_values();
            let extent = match &specialized_domain {
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::SizeExpr(end_idx),
                    inclusive: false,
                    step: 1,
                }
                | SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(1),
                    end: SpaceAxisValue::SizeExpr(end_idx),
                    inclusive: true,
                    step: 1,
                } => *end_idx,
                SpaceAxisDomain::IntRange {
                    start: SpaceAxisValue::Int(0),
                    end: SpaceAxisValue::SizeExpr(end_idx),
                    inclusive: true,
                    step: 1,
                } => types
                    .find_affine_index(*end_idx, 1)
                    .or_else(|| types.find_unspecified_index())
                    .unwrap_or(axis.extent),
                _ => match types.get_index(axis.extent) {
                    IndexExpr::Param(name) => subst.get(name).copied().unwrap_or(axis.extent),
                    IndexExpr::Affine { base, offset } => {
                        let next_base = match types.get_index(*base) {
                            IndexExpr::Param(name) => subst.get(name).copied(),
                            _ => None,
                        };
                        match next_base {
                            Some(new_base) => types
                                .find_affine_index(new_base, *offset)
                                .or_else(|| types.find_unspecified_index())
                                .unwrap_or(axis.extent),
                            None => axis.extent,
                        }
                    }
                    _ => axis.extent,
                },
            };

            specialized_axes.push(SpaceAxisSpec {
                def_id: axis.def_id,
                origin: axis.origin.clone(),
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain: specialized_domain,
                extent,
                requires_runtime_uniqueness_check,
            });
        }

        let predicate = self
            .predicate
            .substitute_readonly(&subst, types)
            .map_err(SpaceSpecializeError::PredicateArithmetic)?;

        let mut methods = self.methods.clone();
        for method in &mut methods {
            for (_, index) in &mut method.size_bindings {
                if let IndexExpr::Param(name) = types.get_index(*index) {
                    *index = subst.get(name).copied().unwrap_or(*index);
                } else if index_expr_references_subst(*index, types, &subst) {
                    return Err(SpaceSpecializeError::PredicateArithmetic(
                        IndexArithmeticError::NotScalar,
                    ));
                }
            }
        }

        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes: specialized_axes,
            methods,
            predicate,
        })
    }

    /// Evaluate the normalized membership predicate at concrete axis coordinates `coords`
    /// (in declaration order `0..axes.len()`).
    ///
    /// Returns `Err(SpacePredicateEvalError::UnboundSizeParam)` if the domain or coordinates
    /// still contain unresolved `size`-parameterized expressions.
    ///
    /// # Errors
    /// Returns [`SpacePredicateEvalError`] if `coords` arity mismatches, an unbound `size`
    /// parameter remains, evaluation divides by zero or overflows, or types mismatch.
    pub fn eval_predicate(
        &self,
        coords: &[SpaceAxisValue],
    ) -> Result<bool, SpacePredicateEvalError> {
        self.eval_predicate_inner(coords, None)
    }

    /// Evaluate the normalized membership predicate at `coords`, resolving any [`SpaceAxisValue::SizeExpr`]
    /// nodes through `types`.
    ///
    /// # Errors
    /// Returns [`SpacePredicateEvalError`] under the same conditions as [`Self::eval_predicate`].
    pub fn eval_predicate_with_types(
        &self,
        coords: &[SpaceAxisValue],
        types: &TypeTable,
    ) -> Result<bool, SpacePredicateEvalError> {
        self.eval_predicate_inner(coords, Some(types))
    }

    fn eval_predicate_inner(
        &self,
        coords: &[SpaceAxisValue],
        types: Option<&TypeTable>,
    ) -> Result<bool, SpacePredicateEvalError> {
        if coords.len() != self.axes.len() {
            return Err(SpacePredicateEvalError::ArityMismatch {
                expected: self.axes.len(),
                actual: coords.len(),
            });
        }
        match eval_predicate_expr(&self.predicate, coords, types)? {
            SpaceAxisValue::Bool(result) => Ok(result),
            _ => Err(SpacePredicateEvalError::NonBooleanResult),
        }
    }

    /// Per-axis concrete extents (`Some(len)` when known, `None` when symbolic) in declaration order.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError::Arithmetic`] if evaluating any concrete axis extent fails.
    pub fn shape(&self, types: &TypeTable) -> Result<Vec<Option<u64>>, SpaceCapacityError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        self.shape_with_budget_visited(types, EXACT_COUNT_BUDGET, &mut visited, &mut memo)
    }

    fn shape_with_budget_visited(
        &self,
        types: &TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
        memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
    ) -> Result<Vec<Option<u64>>, SpaceCapacityError> {
        let mut out = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            match axis_extent_with_budget(axis, types, budget, visited, memo) {
                AxisExtentResult::Concrete(n) => out.push(Some(n)),
                AxisExtentResult::Deferred(_) => out.push(None),
                AxisExtentResult::Arithmetic(err) => {
                    return Err(SpaceCapacityError::Arithmetic(err));
                }
            }
        }
        Ok(out)
    }

    /// Concrete shape vector when every axis extent is statically known, or `Ok(None)` if any
    /// axis remains symbolic.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError::Arithmetic`] if evaluating any axis extent fails.
    pub fn concrete_shape(
        &self,
        types: &TypeTable,
    ) -> Result<Option<Vec<u64>>, SpaceCapacityError> {
        Ok(self.shape(types)?.into_iter().collect())
    }

    /// Rectangular bounding capacity (product of axis extents) when every axis extent is concrete,
    /// or `Ok(None)` when any axis extent remains symbolic.
    ///
    /// Computed in `O(rank)` multiplications without point enumeration.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError::Arithmetic`] if evaluating an axis extent fails.
    pub fn capacity(&self, types: &TypeTable) -> Result<Option<SpaceCount>, SpaceCapacityError> {
        let shape = self.shape(types)?;
        compute_capacity_from_shape(&shape)
    }

    /// Exact or explicitly deferred valid-member count (`cardinality`) using [`EXACT_COUNT_BUDGET`].
    ///
    /// Never substitutes rectangular `capacity` for an unknown constrained count.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents fails.
    pub fn cardinality(&self, types: &TypeTable) -> Result<SpaceCardinality, SpaceCapacityError> {
        self.cardinality_with_budget(types, EXACT_COUNT_BUDGET)
    }

    /// Exact or explicitly deferred valid-member count (`cardinality`) with an explicit
    /// iteration `budget` for constrained non-trivial predicates.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents fails.
    pub fn cardinality_with_budget(
        &self,
        types: &TypeTable,
        budget: u128,
    ) -> Result<SpaceCardinality, SpaceCapacityError> {
        Ok(self.metrics_with_budget(types, budget)?.cardinality)
    }

    /// Compute rank, extents, concrete/symbolic shape, rectangular capacity, and valid-member
    /// cardinality from this domain using [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents fails.
    pub fn metrics(&self, types: &TypeTable) -> Result<SpaceDomainMetrics, SpaceCapacityError> {
        self.metrics_with_budget(types, EXACT_COUNT_BUDGET)
    }

    /// Compute rank, extents, concrete/symbolic shape, rectangular capacity, and valid-member
    /// cardinality from this domain with an explicit iteration `budget` for constrained spaces.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents fails.
    pub fn metrics_with_budget(
        &self,
        types: &TypeTable,
        budget: u128,
    ) -> Result<SpaceDomainMetrics, SpaceCapacityError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        self.metrics_with_budget_visited(types, budget, &mut visited, &mut memo)
    }

    fn metrics_with_budget_visited(
        &self,
        types: &TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
        memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
    ) -> Result<SpaceDomainMetrics, SpaceCapacityError> {
        let rank = self.rank();
        let extents = self.extents();
        let mut shape = Vec::with_capacity(rank);
        let mut deferred_reason: Option<SpaceCardinalityUnknownReason> = None;
        for axis in &self.axes {
            match axis_extent_with_budget(axis, types, budget, visited, memo) {
                AxisExtentResult::Concrete(n) => shape.push(Some(n)),
                AxisExtentResult::Deferred(reason) => {
                    if deferred_reason.is_none() {
                        deferred_reason = Some(reason);
                    }
                    shape.push(None);
                }
                AxisExtentResult::Arithmetic(err) => {
                    return Err(SpaceCapacityError::Arithmetic(err));
                }
            }
        }
        let capacity = compute_capacity_from_shape(&shape)?;
        let cardinality = self.compute_cardinality_from_parts(
            &shape,
            capacity.as_ref(),
            deferred_reason,
            types,
            budget,
            visited,
            memo,
        );
        Ok(SpaceDomainMetrics {
            rank,
            extents,
            shape,
            capacity,
            cardinality,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_cardinality_from_parts(
        &self,
        shape: &[Option<u64>],
        capacity: Option<&SpaceCount>,
        deferred_reason: Option<SpaceCardinalityUnknownReason>,
        types: &TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
        memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
    ) -> SpaceCardinality {
        match self.predicate.constant_bool(Some(types)) {
            Some(false) => return SpaceCardinality::Exact(SpaceCount::ZERO),
            Some(true) => {
                return match capacity {
                    Some(cap) => SpaceCardinality::Exact(cap.clone()),
                    None => SpaceCardinality::Unknown {
                        reason: deferred_reason.unwrap_or(SpaceCardinalityUnknownReason::Symbolic),
                    },
                };
            }
            None => {}
        }

        let Some(cap) = capacity else {
            return SpaceCardinality::Unknown {
                reason: deferred_reason.unwrap_or(SpaceCardinalityUnknownReason::Symbolic),
            };
        };

        if cap == &SpaceCount::ZERO {
            return SpaceCardinality::Exact(SpaceCount::ZERO);
        }

        if self.predicate.has_unbound_size_param(Some(types)) {
            return SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::Symbolic,
            };
        }

        if cap > &SpaceCount::from(budget) {
            return SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound: cap.clone(),
                    limit: budget,
                },
            };
        }

        let concrete_extents: Vec<u64> = shape
            .iter()
            .map(|e| e.expect("capacity is Some so every axis extent is concrete"))
            .collect();
        self.count_constrained_streaming(&concrete_extents, types, budget, visited, memo)
    }

    /// Stream over the concrete rectangular product using a single O(rank) odometer buffer
    /// (zero cross-product allocation) and count points satisfying `self.predicate`.
    fn count_constrained_streaming(
        &self,
        concrete_extents: &[u64],
        types: &TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
        memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
    ) -> SpaceCardinality {
        let rank = self.axes.len();
        let mut cursors =
            match build_axis_cursors(&self.axes, concrete_extents, types, budget, visited, memo) {
                Ok(cursors) => cursors,
                Err(SpaceDecodeError::SymbolicDomain) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::Symbolic,
                    };
                }
                Err(SpaceDecodeError::BudgetExceeded { bound, limit }) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                            bound: SpaceCount::from(bound),
                            limit,
                        },
                    };
                }
                Err(SpaceDecodeError::PredicateError(err)) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::PredicateError(err),
                    };
                }
                Err(SpaceDecodeError::UnsupportedNestedDomain) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::PredicateError(
                            SpacePredicateEvalError::UnsupportedDomain,
                        ),
                    };
                }
                Err(SpaceDecodeError::Overflow | SpaceDecodeError::Arithmetic(_)) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::PredicateError(
                            SpacePredicateEvalError::ArithmeticOverflow,
                        ),
                    };
                }
                Err(_) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::Symbolic,
                    };
                }
            };

        let mut indices = vec![0_u64; rank];
        let mut coords = Vec::with_capacity(rank);
        for (dim, axis) in self.axes.iter().enumerate() {
            match cursors[dim].value_at(0, axis, Some(types), budget, visited) {
                Ok(val) => coords.push(val),
                Err(err) => return decode_error_to_cardinality(err),
            }
        }

        let mut valid_count = 0_u128;
        loop {
            match self.eval_predicate_with_types(&coords, types) {
                Ok(true) => valid_count += 1,
                Ok(false) => {}
                Err(SpacePredicateEvalError::UnboundSizeParam) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::Symbolic,
                    };
                }
                Err(err) => {
                    return SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::PredicateError(err),
                    };
                }
            }

            if rank == 0 {
                break;
            }
            let mut advanced = false;
            for dim in (0..rank).rev() {
                indices[dim] += 1;
                if indices[dim] < concrete_extents[dim] {
                    match cursors[dim].value_at(
                        indices[dim],
                        &self.axes[dim],
                        Some(types),
                        budget,
                        visited,
                    ) {
                        Ok(val) => coords[dim] = val,
                        Err(err) => return decode_error_to_cardinality(err),
                    }
                    advanced = true;
                    break;
                }
                indices[dim] = 0;
                match cursors[dim].value_at(0, &self.axes[dim], Some(types), budget, visited) {
                    Ok(val) => coords[dim] = val,
                    Err(err) => return decode_error_to_cardinality(err),
                }
            }
            if !advanced {
                break;
            }
        }

        SpaceCardinality::Exact(SpaceCount::from(valid_count))
    }

    /// Resolve all concrete `SizeExpr` nodes in axes and predicate into `SpaceAxisValue::Int`,
    /// returning `Err(SpaceDecodeError::SymbolicDomain)` if any axis extent, coordinate value,
    /// range bound, or predicate expression still depends on an unbound `size` parameter.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if any axis or predicate expression remains symbolic or
    /// fails concrete arithmetic.
    pub fn resolve_concrete(&self, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        let mut resolved_axes = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let ext = match axis_extent_with_budget(
                axis,
                types,
                EXACT_COUNT_BUDGET,
                &mut visited,
                &mut memo,
            ) {
                AxisExtentResult::Concrete(ext) => ext,
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound,
                    limit,
                }) => {
                    return Err(SpaceDecodeError::BudgetExceeded {
                        bound: bound.to_u128().unwrap_or(u128::MAX),
                        limit,
                    });
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(err)) => {
                    return Err(SpaceDecodeError::from_predicate_error(err));
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::Symbolic) => {
                    return Err(SpaceDecodeError::SymbolicDomain);
                }
                AxisExtentResult::Arithmetic(err) => {
                    return Err(map_index_error(err));
                }
            };
            let _ = ext;
            let resolved_domain = axis.domain.resolve_concrete(types)?;
            resolved_axes.push(SpaceAxisSpec {
                def_id: axis.def_id,
                origin: axis.origin.clone(),
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain: resolved_domain,
                extent: axis.extent,
                requires_runtime_uniqueness_check: false,
            });
        }
        let resolved_predicate = match self.predicate.constant_bool(Some(types)) {
            Some(value) => SpacePredicateExpr::bool(value),
            None => self.predicate.resolve_concrete(types)?,
        };
        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes: resolved_axes,
            methods: self.methods.clone(),
            predicate: resolved_predicate,
        })
    }

    /// Build the `O(rank)` checked row-major dense layout for this space without materializing
    /// any product table.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::SymbolicDomain`] if any axis extent is symbolic, or
    /// [`SpaceDecodeError::Overflow`] / [`SpaceDecodeError::Arithmetic`] if computing extents
    /// or dense strides overflows `u128`.
    pub fn dense_layout(&self, types: &TypeTable) -> Result<SpaceDenseLayout, SpaceDecodeError> {
        SpaceDenseLayout::from_spec(self, types)
    }

    /// Build a reusable [`SpaceCoordinateCodec`] over this domain and `types`.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as [`Self::dense_layout`].
    pub fn coordinate_codec<'a>(
        &'a self,
        types: &'a TypeTable,
    ) -> Result<SpaceCoordinateCodec<'a>, SpaceDecodeError> {
        SpaceCoordinateCodec::new(self, types)
    }

    /// Compute row-major checked dense strides (`[S_0, ..., S_{n-1}]`) in `O(rank)` without
    /// materializing any product table.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::SymbolicDomain`] if any axis extent is symbolic, or
    /// [`SpaceDecodeError::Overflow`] / [`SpaceDecodeError::Arithmetic`] if extent or stride
    /// multiplication overflows `u128`.
    pub fn dense_strides(&self, types: &TypeTable) -> Result<Vec<u128>, SpaceDecodeError> {
        Ok(self.dense_layout(types)?.strides)
    }

    /// Decode a dense linear position (`0..capacity`) into zero-based axis indices in
    /// declaration order without materializing a product table.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::SymbolicDomain`], [`SpaceDecodeError::EmptyDomain`],
    /// [`SpaceDecodeError::DensePositionOutOfRange`], or [`SpaceDecodeError::Overflow`].
    pub fn decode_dense_indices(
        &self,
        dense_pos: DensePosition,
        types: &TypeTable,
    ) -> Result<Vec<u64>, SpaceDecodeError> {
        self.dense_layout(types)?.decode_indices(dense_pos)
    }

    /// Encode zero-based axis indices in declaration order into a dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::SymbolicDomain`], [`SpaceDecodeError::RankMismatch`],
    /// [`SpaceDecodeError::AxisIndexOutOfRange`], or [`SpaceDecodeError::Overflow`].
    pub fn encode_dense_indices(
        &self,
        indices: &[u64],
        types: &TypeTable,
    ) -> Result<DensePosition, SpaceDecodeError> {
        self.dense_layout(types)?.encode_indices(indices)
    }

    /// Decode zero-based axis indices in declaration order into typed [`SpaceAxisValue`]
    /// coordinates, preserving authored axis value order.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::RankMismatch`], [`SpaceDecodeError::AxisIndexOutOfRange`],
    /// [`SpaceDecodeError::SymbolicDomain`], [`SpaceDecodeError::Overflow`], or
    /// [`SpaceDecodeError::Arithmetic`].
    pub fn decode_axis_indices(
        &self,
        indices: &[u64],
        types: &TypeTable,
    ) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
        decode_axis_indices_impl(&self.axes, indices, Some(types))
    }

    /// Encode typed coordinate values in declaration order into their dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::RankMismatch`], [`SpaceDecodeError::CoordinateNotInDomain`],
    /// [`SpaceDecodeError::SymbolicDomain`], [`SpaceDecodeError::Overflow`], or
    /// [`SpaceDecodeError::Arithmetic`].
    pub fn encode_coordinates(
        &self,
        coords: &[SpaceAxisValue],
        types: &TypeTable,
    ) -> Result<DensePosition, SpaceDecodeError> {
        let layout = self.dense_layout(types)?;
        let indices = encode_coordinates_impl(&self.axes, coords, Some(types))?;
        layout.encode_indices(&indices)
    }

    /// Decode a dense linear position into zero-based axis indices, typed coordinate values,
    /// and checked predicate membership (`is_member`), allowing traversals to test membership
    /// before executing user code.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `dense_pos` is out of
    /// range, extent arithmetic overflows, or evaluating the predicate fails.
    pub fn decode_dense_position(
        &self,
        dense_pos: DensePosition,
        types: &TypeTable,
    ) -> Result<DecodedSpacePoint, SpaceDecodeError> {
        self.coordinate_codec(types)?.decode_position(dense_pos)
    }

    /// Check whether zero-based axis indices in declaration order lie within each axis and
    /// satisfy the space's normalized membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any index is out of range, the domain
    /// is symbolic, or predicate evaluation fails.
    pub fn check_membership_indices(
        &self,
        indices: &[u64],
        types: &TypeTable,
    ) -> Result<bool, SpaceDecodeError> {
        let coords = self.decode_axis_indices(indices, types)?;
        self.eval_predicate_with_types(&coords, types)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Check whether typed coordinate values in declaration order belong to their respective
    /// axis domains and satisfy the space's normalized membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any coordinate is not in its axis
    /// domain, the domain is symbolic, or predicate evaluation fails.
    pub fn check_membership_coords(
        &self,
        coords: &[SpaceAxisValue],
        types: &TypeTable,
    ) -> Result<bool, SpaceDecodeError> {
        let _ = encode_coordinates_impl(&self.axes, coords, Some(types))?;
        self.eval_predicate_with_types(coords, types)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Convert a rectangular [`DensePosition`] into its compact [`MemberOrdinal`] using
    /// [`EXACT_COUNT_BUDGET`] for constrained domains.
    ///
    /// Returns `Ok(None)` when `dense_pos` is in the rectangular bounding box (`0..capacity`)
    /// but masked out by the space predicate. Unconstrained domains resolve in `O(1)` time
    /// as an exact identity without iteration.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `dense_pos` is out of
    /// range, capacity overflows, a constrained domain exceeds `EXACT_COUNT_BUDGET`, or
    /// predicate evaluation fails.
    pub fn dense_position_to_member_ordinal(
        &self,
        dense_pos: DensePosition,
        types: &TypeTable,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        self.dense_position_to_member_ordinal_with_budget(dense_pos, types, EXACT_COUNT_BUDGET)
    }

    /// Convert a rectangular [`DensePosition`] into its compact [`MemberOrdinal`] with an
    /// explicit `budget` bound for non-trivial constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`Self::dense_position_to_member_ordinal`].
    pub fn dense_position_to_member_ordinal_with_budget(
        &self,
        dense_pos: DensePosition,
        types: &TypeTable,
        budget: u128,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        self.coordinate_codec(types)?
            .dense_position_to_member_ordinal_with_budget(dense_pos, budget)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] using
    /// [`EXACT_COUNT_BUDGET`] for constrained domains.
    ///
    /// Unconstrained domains resolve in `O(1)` time as an exact identity without iteration.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `ordinal >= cardinality`,
    /// capacity overflows, a constrained domain exceeds `EXACT_COUNT_BUDGET`, or predicate
    /// evaluation fails.
    pub fn member_ordinal_to_dense_position(
        &self,
        ordinal: MemberOrdinal,
        types: &TypeTable,
    ) -> Result<DensePosition, SpaceDecodeError> {
        self.member_ordinal_to_dense_position_with_budget(ordinal, types, EXACT_COUNT_BUDGET)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] with an
    /// explicit `budget` bound for non-trivial constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`Self::member_ordinal_to_dense_position`].
    pub fn member_ordinal_to_dense_position_with_budget(
        &self,
        ordinal: MemberOrdinal,
        types: &TypeTable,
        budget: u128,
    ) -> Result<DensePosition, SpaceDecodeError> {
        self.coordinate_codec(types)?
            .member_ordinal_to_dense_position_with_budget(ordinal, budget)
    }
}

/// Row-major dense linear position (`0..capacity`) within a space's rectangular bounding box,
/// including coordinates masked out by `with`/`without` constraints.
///
/// Kept as a distinct newtype from [`MemberOrdinal`] so dense traversal indices and compact
/// valid-member ordinals cannot be confused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DensePosition(pub u128);

impl DensePosition {
    /// Return the underlying linear dense position index.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }
}

/// Compact zero-based ordinal (`0..cardinality`) counting only valid space members that
/// satisfy the space's membership predicate.
///
/// Kept as a distinct newtype from [`DensePosition`] so compact member ordinals and rectangular
/// dense positions cannot be confused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MemberOrdinal(pub u128);

impl MemberOrdinal {
    /// Return the underlying compact member ordinal.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }
}

/// Failure while computing dense strides, decoding/encoding coordinates, checking domain
/// membership, or converting between [`DensePosition`] and [`MemberOrdinal`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceDecodeError {
    /// An axis extent, coordinate value, range bound, or membership predicate still depends
    /// on an unbound `size` generic parameter or unresolved symbolic expression.
    SymbolicDomain,
    /// The space's rectangular bounding box is empty (`capacity == 0`), so no dense positions
    /// exist to decode.
    EmptyDomain,
    /// Checked `u128` or `i128` stride, capacity, or coordinate arithmetic overflowed.
    Overflow,
    /// Evaluating an axis extent or bound failed with an index arithmetic error.
    Arithmetic(IndexArithmeticError),
    /// Supplied axis-index or coordinate slice length did not match the space's rank.
    RankMismatch {
        /// Expected number of axes (`axes.len()`).
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Dense linear position was outside `0..capacity`.
    DensePositionOutOfRange {
        /// Supplied dense linear position.
        position: DensePosition,
        /// Concrete rectangular bounding capacity.
        capacity: u128,
    },
    /// Compact member ordinal was outside `0..cardinality`.
    MemberOrdinalOutOfRange {
        /// Supplied compact member ordinal.
        ordinal: MemberOrdinal,
        /// Exact number of valid members in the space.
        cardinality: u128,
    },
    /// Zero-based axis index was outside `0..extent` on axis `axis_order`.
    AxisIndexOutOfRange {
        /// Zero-based axis declaration order (`0..axes.len()`).
        axis_order: u32,
        /// Supplied axis index.
        index: u64,
        /// Concrete extent of that axis.
        extent: u64,
    },
    /// Supplied typed coordinate value does not belong to the finite domain of axis `axis_order`.
    CoordinateNotInDomain {
        /// Zero-based axis declaration order (`0..axes.len()`).
        axis_order: u32,
        /// Supplied coordinate value.
        value: SpaceAxisValue,
    },
    /// Constrained domain's rectangular bounding `bound` exceeded `limit` while converting
    /// between [`DensePosition`] and [`MemberOrdinal`].
    BudgetExceeded {
        /// Concrete rectangular bounding capacity of the domain.
        bound: u128,
        /// Configured iteration budget limit.
        limit: u128,
    },
    /// Evaluating the space's normalized membership predicate failed.
    PredicateError(SpacePredicateEvalError),
    /// An axis draws coordinates from a nested named space domain whose element encoding,
    /// decoding, or concrete lowering is not yet implemented.
    UnsupportedNestedDomain,
}

impl From<SpaceCapacityError> for SpaceDecodeError {
    fn from(err: SpaceCapacityError) -> Self {
        match err {
            SpaceCapacityError::Arithmetic(IndexArithmeticError::Overflow) => Self::Overflow,
            SpaceCapacityError::Arithmetic(err) => Self::Arithmetic(err),
        }
    }
}

impl SpaceDecodeError {
    /// Convert a [`SpacePredicateEvalError`] into the matching [`SpaceDecodeError`].
    #[must_use]
    pub const fn from_predicate_error(err: SpacePredicateEvalError) -> Self {
        match err {
            SpacePredicateEvalError::UnboundSizeParam => Self::SymbolicDomain,
            SpacePredicateEvalError::ArityMismatch { expected, actual } => {
                Self::RankMismatch { expected, actual }
            }
            other => Self::PredicateError(other),
        }
    }
}

/// Decoded point at one dense linear position in a [`SpaceDomainSpec`].
///
/// Always carries rectangular `axis_indices` and typed `coordinates` together with
/// `is_member`, allowing traversals to test membership before running user code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedSpacePoint {
    /// Row-major dense linear position (`0..capacity`).
    pub dense_position: DensePosition,
    /// Zero-based axis indices (`0..extent_i`) in declaration order.
    pub axis_indices: Vec<u64>,
    /// Typed axis coordinate values in declaration order.
    pub coordinates: Vec<SpaceAxisValue>,
    /// Whether `coordinates` satisfies the space's normalized membership predicate.
    pub is_member: bool,
}

/// Checked row-major rectangular layout for a concrete [`SpaceDomainSpec`], stored in `O(rank)`
/// memory without materializing a product table.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceDenseLayout {
    /// Concrete per-axis extents in declaration order (`0..rank`).
    pub extents: Vec<u64>,
    /// Row-major dense strides in declaration order (`strides[n - 1] = 1` for non-empty
    /// domains; unreachable suffixes on empty domains fall back to `0` on overflow).
    pub strides: Vec<u128>,
    /// Checked product of all axis extents (`1` for rank 0; `0` when any axis extent is `0`).
    pub capacity: u128,
}

impl SpaceDenseLayout {
    /// Construct a checked row-major layout from concrete per-axis extents.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::Overflow`] if the rectangular capacity or any reachable
    /// row-major stride overflows `u128`.
    pub fn from_extents(extents: Vec<u64>) -> Result<Self, SpaceDecodeError> {
        let rank = extents.len();
        let has_zero = extents.contains(&0);
        let mut strides = vec![0_u128; rank];
        if has_zero {
            let mut running = 1_u128;
            for i in (0..rank).rev() {
                strides[i] = running;
                running = running.checked_mul(u128::from(extents[i])).unwrap_or(0);
            }
            return Ok(Self {
                extents,
                strides,
                capacity: 0,
            });
        }
        let mut running = 1_u128;
        for i in (0..rank).rev() {
            strides[i] = running;
            running = running
                .checked_mul(u128::from(extents[i]))
                .ok_or(SpaceDecodeError::Overflow)?;
        }
        Ok(Self {
            extents,
            strides,
            capacity: running,
        })
    }

    /// Construct a checked row-major layout from a [`SpaceDomainSpec`] and [`TypeTable`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::SymbolicDomain`] if any axis extent is symbolic, or
    /// [`SpaceDecodeError::Overflow`] / [`SpaceDecodeError::Arithmetic`] if computing extents
    /// or dense strides overflows `u128`.
    pub fn from_spec(spec: &SpaceDomainSpec, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        Self::from_spec_with_budget_visited(
            spec,
            types,
            EXACT_COUNT_BUDGET,
            &mut visited,
            &mut memo,
        )
    }

    fn from_spec_with_budget_visited(
        spec: &SpaceDomainSpec,
        types: &TypeTable,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
        memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
    ) -> Result<Self, SpaceDecodeError> {
        let shape = spec
            .shape_with_budget_visited(types, budget, visited, memo)
            .map_err(SpaceDecodeError::from)?;
        let mut extents = Vec::with_capacity(shape.len());
        for ext in shape {
            let Some(concrete) = ext else {
                return Err(SpaceDecodeError::SymbolicDomain);
            };
            extents.push(concrete);
        }
        Self::from_extents(extents)
    }

    /// Number of axes (`rank`) in this layout.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.extents.len()
    }

    /// Checked rectangular bounding capacity (`∏ extents`).
    #[must_use]
    pub const fn capacity(&self) -> u128 {
        self.capacity
    }

    /// Return `true` when the rectangular bounding box is empty (`capacity == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.capacity == 0
    }

    /// First dense position (`DensePosition(0)`), or `None` when the domain is empty.
    #[must_use]
    pub const fn first_position(&self) -> Option<DensePosition> {
        if self.capacity > 0 {
            Some(DensePosition(0))
        } else {
            None
        }
    }

    /// Last dense position (`DensePosition(capacity - 1)`), or `None` when the domain is empty.
    #[must_use]
    pub const fn last_position(&self) -> Option<DensePosition> {
        match self.capacity.checked_sub(1) {
            Some(last) => Some(DensePosition(last)),
            None => None,
        }
    }

    /// Decode a dense linear position (`0..capacity`) into zero-based axis indices in
    /// declaration order.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::EmptyDomain`] when `capacity == 0`,
    /// [`SpaceDecodeError::DensePositionOutOfRange`] when `pos >= capacity`, or
    /// [`SpaceDecodeError::Overflow`] if an index exceeds `u64`.
    pub fn decode_indices(&self, pos: DensePosition) -> Result<Vec<u64>, SpaceDecodeError> {
        if self.capacity == 0 {
            return Err(SpaceDecodeError::EmptyDomain);
        }
        if pos.0 >= self.capacity {
            return Err(SpaceDecodeError::DensePositionOutOfRange {
                position: pos,
                capacity: self.capacity,
            });
        }
        let mut rem = pos.0;
        let mut indices = Vec::with_capacity(self.extents.len());
        for (&stride, &extent) in self.strides.iter().zip(self.extents.iter()) {
            let q = rem / stride;
            rem %= stride;
            let idx = u64::try_from(q).map_err(|_| SpaceDecodeError::Overflow)?;
            debug_assert!(idx < extent);
            indices.push(idx);
        }
        Ok(indices)
    }

    /// Encode zero-based axis indices in declaration order into a dense linear position
    /// (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError::RankMismatch`] if `indices.len() != rank()`,
    /// [`SpaceDecodeError::AxisIndexOutOfRange`] if any `indices[i] >= extents[i]`, or
    /// [`SpaceDecodeError::Overflow`] if `u128` arithmetic overflows.
    pub fn encode_indices(&self, indices: &[u64]) -> Result<DensePosition, SpaceDecodeError> {
        if indices.len() != self.extents.len() {
            return Err(SpaceDecodeError::RankMismatch {
                expected: self.extents.len(),
                actual: indices.len(),
            });
        }
        let mut pos = 0_u128;
        for (axis_idx, ((&idx, &extent), &stride)) in indices
            .iter()
            .zip(self.extents.iter())
            .zip(self.strides.iter())
            .enumerate()
        {
            if idx >= extent {
                let axis_order = u32::try_from(axis_idx).map_err(|_| SpaceDecodeError::Overflow)?;
                return Err(SpaceDecodeError::AxisIndexOutOfRange {
                    axis_order,
                    index: idx,
                    extent,
                });
            }
            let term = u128::from(idx)
                .checked_mul(stride)
                .ok_or(SpaceDecodeError::Overflow)?;
            pos = pos.checked_add(term).ok_or(SpaceDecodeError::Overflow)?;
        }
        Ok(DensePosition(pos))
    }
}

/// Precomputed checked coordinate codec borrowing a [`SpaceDomainSpec`] and [`TypeTable`].
///
/// Caches [`SpaceDenseLayout`] in `O(rank)` memory so repeated decoding, encoding, and
/// membership tests avoid recomputing extents or strides and never materialize a product table.
#[derive(Clone)]
pub struct SpaceCoordinateCodec<'a> {
    spec: &'a SpaceDomainSpec,
    types: &'a TypeTable,
    layout: SpaceDenseLayout,
}

impl std::fmt::Debug for SpaceCoordinateCodec<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpaceCoordinateCodec")
            .field("spec", &self.spec)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl<'a> SpaceCoordinateCodec<'a> {
    /// Construct a checked codec for `spec`, validating concrete axis extents and computing
    /// row-major strides in `O(rank)`.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if any axis extent is symbolic or stride multiplication
    /// overflows `u128`.
    pub fn new(spec: &'a SpaceDomainSpec, types: &'a TypeTable) -> Result<Self, SpaceDecodeError> {
        let layout = SpaceDenseLayout::from_spec(spec, types)?;
        Ok(Self {
            spec,
            types,
            layout,
        })
    }

    /// Borrow the underlying [`SpaceDomainSpec`].
    #[must_use]
    pub const fn spec(&self) -> &'a SpaceDomainSpec {
        self.spec
    }

    /// Borrow the precomputed [`SpaceDenseLayout`].
    #[must_use]
    pub const fn layout(&self) -> &SpaceDenseLayout {
        &self.layout
    }

    /// Number of axes (`rank`) in the space.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    /// Concrete per-axis extents in declaration order.
    #[must_use]
    pub fn extents(&self) -> &[u64] {
        &self.layout.extents
    }

    /// Row-major checked dense strides in declaration order.
    #[must_use]
    pub fn strides(&self) -> &[u128] {
        &self.layout.strides
    }

    /// Checked rectangular bounding capacity (`∏ extents`).
    #[must_use]
    pub const fn capacity(&self) -> u128 {
        self.layout.capacity()
    }

    /// Return `true` when the rectangular bounding box is empty (`capacity == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// Decode a dense linear position (`0..capacity`) into zero-based axis indices.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty or `pos >= capacity`.
    pub fn decode_indices(&self, pos: DensePosition) -> Result<Vec<u64>, SpaceDecodeError> {
        self.layout.decode_indices(pos)
    }

    /// Encode zero-based axis indices into a dense linear position (`0..capacity`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches or any index exceeds its axis extent.
    pub fn encode_indices(&self, indices: &[u64]) -> Result<DensePosition, SpaceDecodeError> {
        self.layout.encode_indices(indices)
    }

    /// Decode zero-based axis indices into typed [`SpaceAxisValue`] coordinates in declaration
    /// order.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any index is out of range, or any axis
    /// value remains symbolic.
    pub fn decode_axis_indices(
        &self,
        indices: &[u64],
    ) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
        decode_axis_indices_impl(&self.spec.axes, indices, Some(self.types))
    }

    /// Encode typed coordinates in declaration order into their dense linear position.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any coordinate is absent from its axis
    /// domain, or any axis value remains symbolic.
    pub fn encode_coordinates(
        &self,
        coords: &[SpaceAxisValue],
    ) -> Result<DensePosition, SpaceDecodeError> {
        let indices = encode_coordinates_impl(&self.spec.axes, coords, Some(self.types))?;
        self.layout.encode_indices(&indices)
    }

    /// Decode a dense linear position into indices, typed coordinates, and checked predicate
    /// membership (`is_member`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is empty or symbolic, `pos >= capacity`, or
    /// evaluating the predicate fails.
    pub fn decode_position(
        &self,
        pos: DensePosition,
    ) -> Result<DecodedSpacePoint, SpaceDecodeError> {
        let axis_indices = self.layout.decode_indices(pos)?;
        let coordinates = self.decode_axis_indices(&axis_indices)?;
        let is_member = self
            .spec
            .eval_predicate_with_types(&coordinates, self.types)
            .map_err(SpaceDecodeError::from_predicate_error)?;
        Ok(DecodedSpacePoint {
            dense_position: pos,
            axis_indices,
            coordinates,
            is_member,
        })
    }

    /// Decode the first rectangular point (`DensePosition(0)`), or `Ok(None)` when empty.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if decoding or predicate evaluation fails.
    pub fn first_point(&self) -> Result<Option<DecodedSpacePoint>, SpaceDecodeError> {
        match self.layout.first_position() {
            Some(pos) => self.decode_position(pos).map(Some),
            None => Ok(None),
        }
    }

    /// Decode the last rectangular point (`DensePosition(capacity - 1)`), or `Ok(None)` when
    /// empty.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if decoding or predicate evaluation fails.
    pub fn last_point(&self) -> Result<Option<DecodedSpacePoint>, SpaceDecodeError> {
        match self.layout.last_position() {
            Some(pos) => self.decode_position(pos).map(Some),
            None => Ok(None),
        }
    }

    /// Check whether zero-based axis indices satisfy each axis bound and the normalized
    /// membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any index is out of range, the domain
    /// is symbolic, or predicate evaluation fails.
    pub fn check_membership_indices(&self, indices: &[u64]) -> Result<bool, SpaceDecodeError> {
        let coords = self.decode_axis_indices(indices)?;
        self.spec
            .eval_predicate_with_types(&coords, self.types)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Check whether typed coordinates belong to their axis domains and satisfy the normalized
    /// membership predicate.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if rank mismatches, any coordinate is absent from its axis
    /// domain, the domain is symbolic, or predicate evaluation fails.
    pub fn check_membership_coords(
        &self,
        coords: &[SpaceAxisValue],
    ) -> Result<bool, SpaceDecodeError> {
        let _ = encode_coordinates_impl(&self.spec.axes, coords, Some(self.types))?;
        self.spec
            .eval_predicate_with_types(coords, self.types)
            .map_err(SpaceDecodeError::from_predicate_error)
    }

    /// Convert a [`DensePosition`] into its compact [`MemberOrdinal`] using [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`SpaceDomainSpec::dense_position_to_member_ordinal`].
    pub fn dense_position_to_member_ordinal(
        &self,
        pos: DensePosition,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        self.dense_position_to_member_ordinal_with_budget(pos, EXACT_COUNT_BUDGET)
    }

    /// Convert a [`DensePosition`] into its compact [`MemberOrdinal`] with an explicit
    /// iteration `budget` for non-trivial constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `pos >= capacity`,
    /// `capacity > budget` for a non-trivial constrained domain, or predicate evaluation fails.
    pub fn dense_position_to_member_ordinal_with_budget(
        &self,
        pos: DensePosition,
        budget: u128,
    ) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
        dense_position_to_member_ordinal_impl(
            self.spec,
            &self.layout,
            pos,
            Some(self.types),
            budget,
        )
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] using
    /// [`EXACT_COUNT_BUDGET`].
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] under the same conditions as
    /// [`SpaceDomainSpec::member_ordinal_to_dense_position`].
    pub fn member_ordinal_to_dense_position(
        &self,
        ordinal: MemberOrdinal,
    ) -> Result<DensePosition, SpaceDecodeError> {
        self.member_ordinal_to_dense_position_with_budget(ordinal, EXACT_COUNT_BUDGET)
    }

    /// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] with an
    /// explicit iteration `budget` for non-trivial constrained domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `ordinal >= cardinality`,
    /// `capacity > budget` for a non-trivial constrained domain, or predicate evaluation fails.
    pub fn member_ordinal_to_dense_position_with_budget(
        &self,
        ordinal: MemberOrdinal,
        budget: u128,
    ) -> Result<DensePosition, SpaceDecodeError> {
        member_ordinal_to_dense_position_impl(
            self.spec,
            &self.layout,
            ordinal,
            Some(self.types),
            budget,
        )
    }
}

impl SpaceAxisDomain {
    /// Resolve any `SizeExpr` nodes in this axis domain into concrete `SpaceAxisValue::Int`,
    /// returning `Err(SpaceDecodeError::SymbolicDomain)` if any unbound parameter remains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if an expression remains symbolic or arithmetic fails.
    pub fn resolve_concrete(&self, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        match self {
            Self::Values(values) => {
                let mut resolved = Vec::with_capacity(values.len());
                for val in values {
                    resolved.push(resolve_concrete_axis_value(val, Some(types))?);
                }
                Ok(Self::Values(resolved))
            }
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                if *step == 0 {
                    return Err(SpaceDecodeError::Arithmetic(
                        IndexArithmeticError::DivideByZero,
                    ));
                }
                let lo = resolve_concrete_int(start, Some(types))?;
                let hi = resolve_concrete_int(end, Some(types))?;
                let _ =
                    compute_int_range_count(lo, hi, *inclusive, *step).map_err(map_index_error)?;
                Ok(Self::IntRange {
                    start: SpaceAxisValue::Int(lo),
                    end: SpaceAxisValue::Int(hi),
                    inclusive: *inclusive,
                    step: *step,
                })
            }
            Self::Space(source_ref) => {
                let mut visited = FxHashSet::default();
                resolve_concrete_nested_space(source_ref, types, &mut visited)?;
                Ok(Self::Space(source_ref.clone()))
            }
        }
    }

    /// Decode a zero-based axis index (`0..extent`) into its typed coordinate value,
    /// preserving authored value order for `Values` lists and using checked arithmetic for
    /// `IntRange`.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if `idx >= extent`, the domain is symbolic, or arithmetic
    /// overflows.
    pub fn decode_index(
        &self,
        axis_order: u32,
        idx: u64,
        types: Option<&TypeTable>,
    ) -> Result<SpaceAxisValue, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        self.decode_index_for_axis(
            axis_order,
            idx,
            None,
            types,
            EXACT_COUNT_BUDGET,
            &mut visited,
        )
    }

    fn decode_index_for_axis(
        &self,
        axis_order: u32,
        idx: u64,
        declared_space: Option<&SpaceRef>,
        types: Option<&TypeTable>,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<SpaceAxisValue, SpaceDecodeError> {
        match self {
            Self::Values(values) => {
                let extent = u64::try_from(values.len()).map_err(|_| SpaceDecodeError::Overflow)?;
                if idx >= extent {
                    return Err(SpaceDecodeError::AxisIndexOutOfRange {
                        axis_order,
                        index: idx,
                        extent,
                    });
                }
                let slot = usize::try_from(idx).map_err(|_| SpaceDecodeError::Overflow)?;
                resolve_concrete_axis_value(&values[slot], types)
            }
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                if *step == 0 {
                    return Err(SpaceDecodeError::Arithmetic(
                        IndexArithmeticError::DivideByZero,
                    ));
                }
                let lo = resolve_concrete_int(start, types)?;
                let hi = resolve_concrete_int(end, types)?;
                let extent =
                    compute_int_range_count(lo, hi, *inclusive, *step).map_err(map_index_error)?;
                if idx >= extent {
                    return Err(SpaceDecodeError::AxisIndexOutOfRange {
                        axis_order,
                        index: idx,
                        extent,
                    });
                }
                let offset = u128::from(idx)
                    .checked_mul(u128::from(*step))
                    .ok_or(SpaceDecodeError::Overflow)?;
                let coord = lo
                    .checked_add_unsigned(offset)
                    .ok_or(SpaceDecodeError::Overflow)?;
                Ok(SpaceAxisValue::Int(coord))
            }
            Self::Space(source_ref) => {
                let Some(types) = types else {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                };
                decode_nested_index(
                    source_ref,
                    declared_space,
                    axis_order,
                    idx,
                    types,
                    budget,
                    visited,
                )
            }
        }
    }

    /// Check statically whether a constant `val` belongs to this axis domain.
    ///
    /// Returns `Ok(Some(true))` if statically guaranteed present, `Ok(Some(false))` if
    /// statically guaranteed absent, or `Ok(None)` if symbolic domain terms prevent a
    /// definitive static decision.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if evaluating concrete arithmetic bounds fails.
    pub fn contains_value_static(
        &self,
        val: &SpaceAxisValue,
        types: Option<&TypeTable>,
    ) -> Result<Option<bool>, SpaceDecodeError> {
        let candidate = match resolve_concrete_axis_value(val, types) {
            Ok(v) => v,
            Err(SpaceDecodeError::SymbolicDomain) => return Ok(None),
            Err(err) => return Err(err),
        };
        match self {
            Self::Values(values) => {
                let mut has_symbolic = false;
                for elem in values {
                    match resolve_concrete_axis_value(elem, types) {
                        Ok(resolved_elem) => {
                            if axis_values_strictly_equal(&resolved_elem, &candidate) {
                                return Ok(Some(true));
                            }
                        }
                        Err(SpaceDecodeError::SymbolicDomain) => {
                            has_symbolic = true;
                        }
                        Err(err) => return Err(err),
                    }
                }
                if has_symbolic {
                    Ok(None)
                } else {
                    Ok(Some(false))
                }
            }
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                if *step == 0 {
                    return Err(SpaceDecodeError::Arithmetic(
                        IndexArithmeticError::DivideByZero,
                    ));
                }
                let SpaceAxisValue::Int(v) = candidate else {
                    return Ok(Some(false));
                };
                let lo = match resolve_concrete_int(start, types) {
                    Ok(v) => Some(v),
                    Err(SpaceDecodeError::SymbolicDomain) => None,
                    Err(err) => return Err(err),
                };
                if let Some(lo_val) = lo
                    && v < lo_val
                {
                    return Ok(Some(false));
                }
                let hi = match resolve_concrete_int(end, types) {
                    Ok(v) => Some(v),
                    Err(SpaceDecodeError::SymbolicDomain) => None,
                    Err(err) => return Err(err),
                };
                if let Some(hi_val) = hi {
                    let above = if *inclusive { v > hi_val } else { v >= hi_val };
                    if above {
                        return Ok(Some(false));
                    }
                }
                let (Some(lo_val), Some(hi_val)) = (lo, hi) else {
                    return Ok(None);
                };
                let extent = compute_int_range_count(lo_val, hi_val, *inclusive, *step)
                    .map_err(map_index_error)?;
                if extent == 0 {
                    return Ok(Some(false));
                }
                let diff = lo_val.abs_diff(v);
                if diff % u128::from(*step) != 0 {
                    return Ok(Some(false));
                }
                let idx = u64::try_from(diff / u128::from(*step))
                    .map_err(|_| SpaceDecodeError::Overflow)?;
                Ok(Some(idx < extent))
            }
            Self::Space(source_ref) => {
                let Some(types) = types else {
                    return Ok(None);
                };
                let SpaceAxisValue::Point(point) = &candidate else {
                    return match types.resolve_space_ref_domain_readonly(source_ref) {
                        Ok(Some(_)) => Ok(Some(false)),
                        Ok(None) | Err(_) => Ok(None),
                    };
                };
                let mut visited = FxHashSet::default();
                match encode_nested_value(
                    source_ref,
                    None,
                    0,
                    &SpaceAxisValue::Point(point.clone()),
                    types,
                    EXACT_COUNT_BUDGET,
                    &mut visited,
                ) {
                    Ok(_) => Ok(Some(true)),
                    Err(SpaceDecodeError::CoordinateNotInDomain { .. }) => Ok(Some(false)),
                    Err(
                        SpaceDecodeError::SymbolicDomain
                        | SpaceDecodeError::BudgetExceeded { .. }
                        | SpaceDecodeError::UnsupportedNestedDomain,
                    ) => Ok(None),
                    Err(err) => Err(err),
                }
            }
        }
    }

    /// Encode a typed coordinate value into its zero-based axis index (`0..extent`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the domain is symbolic or `val` does not belong to
    /// this axis domain.
    pub fn encode_value(
        &self,
        axis_order: u32,
        val: &SpaceAxisValue,
        types: Option<&TypeTable>,
    ) -> Result<u64, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        self.encode_value_for_axis(
            axis_order,
            val,
            None,
            types,
            EXACT_COUNT_BUDGET,
            &mut visited,
        )
    }

    fn encode_value_for_axis(
        &self,
        axis_order: u32,
        val: &SpaceAxisValue,
        declared_space: Option<&SpaceRef>,
        types: Option<&TypeTable>,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<u64, SpaceDecodeError> {
        let candidate = resolve_concrete_axis_value(val, types)?;
        match self {
            Self::Values(values) => {
                let mut resolved_values = Vec::with_capacity(values.len());
                for elem in values {
                    resolved_values.push(resolve_concrete_axis_value(elem, types)?);
                }
                for (pos, elem) in resolved_values.iter().enumerate() {
                    if axis_values_strictly_equal(elem, &candidate) {
                        return u64::try_from(pos).map_err(|_| SpaceDecodeError::Overflow);
                    }
                }
                Err(SpaceDecodeError::CoordinateNotInDomain {
                    axis_order,
                    value: candidate,
                })
            }
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                if *step == 0 {
                    return Err(SpaceDecodeError::Arithmetic(
                        IndexArithmeticError::DivideByZero,
                    ));
                }
                let lo = resolve_concrete_int(start, types)?;
                let hi = resolve_concrete_int(end, types)?;
                let extent =
                    compute_int_range_count(lo, hi, *inclusive, *step).map_err(map_index_error)?;
                let SpaceAxisValue::Int(v) = candidate else {
                    return Err(SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: candidate,
                    });
                };
                if extent == 0 {
                    return Err(SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: SpaceAxisValue::Int(v),
                    });
                }
                let in_bounds = if *inclusive {
                    lo <= v && v <= hi
                } else {
                    lo <= v && v < hi
                };
                if !in_bounds {
                    return Err(SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: SpaceAxisValue::Int(v),
                    });
                }
                let diff = lo.abs_diff(v);
                if diff % u128::from(*step) != 0 {
                    return Err(SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: SpaceAxisValue::Int(v),
                    });
                }
                let idx = u64::try_from(diff / u128::from(*step))
                    .map_err(|_| SpaceDecodeError::Overflow)?;
                if idx >= extent {
                    return Err(SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: SpaceAxisValue::Int(v),
                    });
                }
                Ok(idx)
            }
            Self::Space(source_ref) => {
                let Some(types) = types else {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                };
                encode_nested_value(
                    source_ref,
                    declared_space,
                    axis_order,
                    &candidate,
                    types,
                    budget,
                    visited,
                )
            }
        }
    }
}

impl SpaceAxisSpec {
    /// Concrete cardinality of this axis, or `Ok(None)` if symbolic.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError::Arithmetic`] if evaluating the axis extent fails.
    pub fn concrete_extent(&self, types: &TypeTable) -> Result<Option<u64>, SpaceCapacityError> {
        axis_concrete_extent(self, types)
    }

    /// Whether `self` and `other` identify the same declared axis, matching
    /// either consumer-local [`DefId`] or portable [`SpaceMemberOrigin`] across
    /// imports and aliases.
    #[must_use]
    pub fn same_identity(&self, other: &Self) -> bool {
        same_space_member(self.def_id, &self.origin, other.def_id, &other.origin)
    }

    /// Decode zero-based index `idx` (`0..extent`) on this axis into its typed coordinate
    /// value, preserving authored value order for list domains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the axis is symbolic, `idx >= extent`, or arithmetic
    /// overflows.
    pub fn decode_index(
        &self,
        idx: u64,
        types: &TypeTable,
    ) -> Result<SpaceAxisValue, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        let extent =
            match axis_extent_with_budget(self, types, EXACT_COUNT_BUDGET, &mut visited, &mut memo)
            {
                AxisExtentResult::Concrete(extent) => extent,
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound,
                    limit,
                }) => {
                    return Err(SpaceDecodeError::BudgetExceeded {
                        bound: bound.to_u128().unwrap_or(u128::MAX),
                        limit,
                    });
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(err)) => {
                    return Err(SpaceDecodeError::from_predicate_error(err));
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::Symbolic) => {
                    return Err(SpaceDecodeError::SymbolicDomain);
                }
                AxisExtentResult::Arithmetic(err) => {
                    return Err(map_index_error(err));
                }
            };
        if idx >= extent {
            return Err(SpaceDecodeError::AxisIndexOutOfRange {
                axis_order: self.order,
                index: idx,
                extent,
            });
        }
        let declared_space = axis_ty_space_ref(self.ty, types);
        self.domain.decode_index_for_axis(
            self.order,
            idx,
            declared_space.as_ref(),
            Some(types),
            EXACT_COUNT_BUDGET,
            &mut visited,
        )
    }

    /// Encode typed coordinate `val` into its zero-based axis index (`0..extent`).
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if the axis is symbolic or `val` does not belong to this
    /// axis domain.
    pub fn encode_value(
        &self,
        val: &SpaceAxisValue,
        types: &TypeTable,
    ) -> Result<u64, SpaceDecodeError> {
        let mut visited = FxHashSet::default();
        let mut memo = FxHashMap::default();
        let _ =
            match axis_extent_with_budget(self, types, EXACT_COUNT_BUDGET, &mut visited, &mut memo)
            {
                AxisExtentResult::Concrete(extent) => extent,
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound,
                    limit,
                }) => {
                    return Err(SpaceDecodeError::BudgetExceeded {
                        bound: bound.to_u128().unwrap_or(u128::MAX),
                        limit,
                    });
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(err)) => {
                    return Err(SpaceDecodeError::from_predicate_error(err));
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::Symbolic) => {
                    return Err(SpaceDecodeError::SymbolicDomain);
                }
                AxisExtentResult::Arithmetic(err) => {
                    return Err(map_index_error(err));
                }
            };
        let declared_space = axis_ty_space_ref(self.ty, types);
        self.domain.encode_value_for_axis(
            self.order,
            val,
            declared_space.as_ref(),
            Some(types),
            EXACT_COUNT_BUDGET,
            &mut visited,
        )
    }
}

impl SpacePredicateExpr {
    /// Resolve any concrete `SizeExpr` leaves in this predicate into `SpaceAxisValue::Int`,
    /// returning `Err(SpaceDecodeError::SymbolicDomain)` if any unbound parameter remains.
    ///
    /// # Errors
    /// Returns [`SpaceDecodeError`] if an unbound `SizeExpr` remains or index evaluation fails.
    pub fn resolve_concrete(&self, types: &TypeTable) -> Result<Self, SpaceDecodeError> {
        match self {
            Self::Value(val) => resolve_concrete_axis_value(val, Some(types)).map(Self::Value),
            Self::Axis(order) => Ok(Self::Axis(*order)),
            Self::Projection { axis, steps, ty } => Ok(Self::Projection {
                axis: *axis,
                steps: steps.clone(),
                ty: *ty,
            }),
            Self::Unary { op, operand } => Ok(Self::Unary {
                op: *op,
                operand: Box::new(operand.resolve_concrete(types)?),
            }),
            Self::Binary { op, lhs, rhs } => Ok(Self::Binary {
                op: *op,
                lhs: Box::new(lhs.resolve_concrete(types)?),
                rhs: Box::new(rhs.resolve_concrete(types)?),
            }),
            Self::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => Ok(Self::InRange {
                value: Box::new(value.resolve_concrete(types)?),
                start: Box::new(start.resolve_concrete(types)?),
                end: Box::new(end.resolve_concrete(types)?),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            }),
            Self::InList {
                value,
                elements,
                negated,
            } => {
                let mut resolved_elements = Vec::with_capacity(elements.len());
                for elem in elements {
                    resolved_elements.push(elem.resolve_concrete(types)?);
                }
                Ok(Self::InList {
                    value: Box::new(value.resolve_concrete(types)?),
                    elements: resolved_elements,
                    negated: *negated,
                })
            }
        }
    }
}

/// Decode zero-based axis indices into typed coordinate values across `axes`.
///
/// Exposed in `radix-types::space` for concrete lowering descriptors whose `axes` already have
/// resolved concrete domains.
///
/// # Errors
/// Returns [`SpaceDecodeError`] if `indices.len() != axes.len()`, any index exceeds its axis
/// extent, or any axis value remains symbolic.
pub fn decode_axis_indices_with_optional_types(
    axes: &[SpaceAxisSpec],
    indices: &[u64],
    types: Option<&TypeTable>,
) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
    decode_axis_indices_impl(axes, indices, types)
}

/// Encode typed coordinate values into zero-based axis indices across `axes`.
///
/// # Errors
/// Returns [`SpaceDecodeError`] if `coords.len() != axes.len()`, any coordinate is not in
/// its axis domain, or any axis value remains symbolic.
pub fn encode_coordinates_with_optional_types(
    axes: &[SpaceAxisSpec],
    coords: &[SpaceAxisValue],
    types: Option<&TypeTable>,
) -> Result<Vec<u64>, SpaceDecodeError> {
    encode_coordinates_impl(axes, coords, types)
}

/// Convert a [`DensePosition`] into its compact [`MemberOrdinal`] given `spec`, `layout`,
/// optional `types`, and constrained-domain iteration `budget`.
///
/// # Errors
/// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `pos >= capacity`,
/// `capacity > budget` for a non-trivial constrained domain, or predicate evaluation fails.
pub fn dense_position_to_member_ordinal_with_layout(
    spec: &SpaceDomainSpec,
    layout: &SpaceDenseLayout,
    pos: DensePosition,
    types: Option<&TypeTable>,
    budget: u128,
) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
    dense_position_to_member_ordinal_impl(spec, layout, pos, types, budget)
}

/// Convert a compact [`MemberOrdinal`] into its rectangular [`DensePosition`] given `spec`,
/// `layout`, optional `types`, and constrained-domain iteration `budget`.
///
/// # Errors
/// Returns [`SpaceDecodeError`] if the domain is symbolic or empty, `ordinal >= cardinality`,
/// `capacity > budget` for a non-trivial constrained domain, or predicate evaluation fails.
pub fn member_ordinal_to_dense_position_with_layout(
    spec: &SpaceDomainSpec,
    layout: &SpaceDenseLayout,
    ordinal: MemberOrdinal,
    types: Option<&TypeTable>,
    budget: u128,
) -> Result<DensePosition, SpaceDecodeError> {
    member_ordinal_to_dense_position_impl(spec, layout, ordinal, types, budget)
}

fn map_index_error(err: IndexArithmeticError) -> SpaceDecodeError {
    match err {
        IndexArithmeticError::Overflow => SpaceDecodeError::Overflow,
        other => SpaceDecodeError::Arithmetic(other),
    }
}

fn resolve_concrete_axis_value(
    value: &SpaceAxisValue,
    types: Option<&TypeTable>,
) -> Result<SpaceAxisValue, SpaceDecodeError> {
    match value {
        SpaceAxisValue::SizeExpr(index_id) => {
            let Some(types) = types else {
                return Err(SpaceDecodeError::SymbolicDomain);
            };
            match evaluate_index_dimension(*index_id, types) {
                Ok(Some(concrete)) => Ok(SpaceAxisValue::Int(i128::from(concrete))),
                Ok(None) => Err(SpaceDecodeError::SymbolicDomain),
                Err(err) => Err(map_index_error(err)),
            }
        }
        other => Ok(other.clone()),
    }
}

fn resolve_concrete_int(
    value: &SpaceAxisValue,
    types: Option<&TypeTable>,
) -> Result<i128, SpaceDecodeError> {
    match resolve_concrete_axis_value(value, types)? {
        SpaceAxisValue::Int(v) => Ok(v),
        _ => Err(SpaceDecodeError::PredicateError(
            SpacePredicateEvalError::TypeMismatch,
        )),
    }
}

fn space_set_specialize_error(error: SpaceSetError) -> SpaceSpecializeError {
    match error {
        SpaceSetError::Unspecialized => SpaceSpecializeError::ArityMismatch,
        SpaceSetError::IncompatibleAxes | SpaceSetError::IncompatibleMethods => {
            SpaceSpecializeError::IncompatibleSpaceOperands
        }
    }
}

/// Whether two space member declarations denote the same axis or method,
/// matching either consumer-local [`DefId`] or portable [`SpaceMemberOrigin`].
#[must_use]
pub fn same_space_member(
    a: DefId,
    a_origin: &Option<SpaceMemberOrigin>,
    b: DefId,
    b_origin: &Option<SpaceMemberOrigin>,
) -> bool {
    a == b || matches!((a_origin, b_origin), (Some(a), Some(b)) if a == b)
}

fn compatible_size_indices(a: IndexId, b: IndexId, types: &TypeTable) -> bool {
    match (
        evaluate_index_dimension(a, types),
        evaluate_index_dimension(b, types),
    ) {
        (Ok(Some(a)), Ok(Some(b))) => a == b,
        _ => types.index_equals(a, b),
    }
}

fn compatible_axis_values(lhs: &SpaceAxisValue, rhs: &SpaceAxisValue, types: &TypeTable) -> bool {
    if let (Some(a), Some(b)) = (lhs.as_i128(types), rhs.as_i128(types)) {
        return a == b;
    }
    match (lhs, rhs) {
        (SpaceAxisValue::SizeExpr(a), SpaceAxisValue::SizeExpr(b)) => types.index_equals(*a, *b),
        _ => axis_values_strictly_equal(lhs, rhs),
    }
}

fn compatible_axis_domains(
    lhs: &SpaceAxisDomain,
    rhs: &SpaceAxisDomain,
    types: &TypeTable,
) -> bool {
    match (lhs, rhs) {
        (SpaceAxisDomain::Values(a), SpaceAxisDomain::Values(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(x, y)| compatible_axis_values(x, y, types))
        }
        (
            SpaceAxisDomain::IntRange {
                start: a,
                end: b,
                inclusive: ai,
                step: as_,
            },
            SpaceAxisDomain::IntRange {
                start: c,
                end: d,
                inclusive: bi,
                step: bs,
            },
        ) => {
            ai == bi
                && as_ == bs
                && compatible_axis_values(a, c, types)
                && compatible_axis_values(b, d, types)
        }
        (SpaceAxisDomain::Space(a), SpaceAxisDomain::Space(b)) => types.space_refs_equal(a, b),
        _ => false,
    }
}

fn axis_values_strictly_equal(lhs: &SpaceAxisValue, rhs: &SpaceAxisValue) -> bool {
    match (lhs, rhs) {
        (SpaceAxisValue::Int(a), SpaceAxisValue::Int(b)) => a == b,
        (SpaceAxisValue::FloatBits(a), SpaceAxisValue::FloatBits(b)) => {
            let fa = f64::from_bits(*a);
            let fb = f64::from_bits(*b);
            !fa.is_nan()
                && !fb.is_nan()
                && SpaceAxisValue::canonical_f64_bits(fa) == SpaceAxisValue::canonical_f64_bits(fb)
        }
        (SpaceAxisValue::Bool(a), SpaceAxisValue::Bool(b)) => a == b,
        (SpaceAxisValue::Text(a), SpaceAxisValue::Text(b)) => a == b,
        (SpaceAxisValue::EnumVariant(a), SpaceAxisValue::EnumVariant(b)) => a == b,
        (SpaceAxisValue::Nil, SpaceAxisValue::Nil) => true,
        (SpaceAxisValue::Point(a), SpaceAxisValue::Point(b)) => {
            a.space == b.space
                && a.coordinates.len() == b.coordinates.len()
                && a.coordinates
                    .iter()
                    .zip(&b.coordinates)
                    .all(|(x, y)| axis_values_strictly_equal(x, y))
        }
        _ => false,
    }
}

/// Maximum nesting depth for recursive ordinary space-axis resolution and metrics evaluation.
pub const MAX_NESTED_SPACE_DEPTH: usize = 64;

#[derive(Clone)]
enum AxisExtentResult {
    Concrete(u64),
    Deferred(SpaceCardinalityUnknownReason),
    Arithmetic(IndexArithmeticError),
}

fn axis_ty_space_ref(ty: TypeId, types: &TypeTable) -> Option<SpaceRef> {
    let (_, mut current) = types.peel_access_marker(ty);
    let mut depth = 0;
    while let Type::Alias(_, inner) = types.get(current) {
        if depth > 64 {
            return None;
        }
        depth += 1;
        current = types.peel_access_marker(*inner).1;
    }
    match types.get(current) {
        Type::Point(space_ref) => Some(space_ref.clone()),
        _ => None,
    }
}

fn axis_extent_with_budget(
    axis: &SpaceAxisSpec,
    types: &TypeTable,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
    memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
) -> AxisExtentResult {
    if let SpaceAxisDomain::Space(source_ref) = &axis.domain {
        if let Some(cached) = memo.get(source_ref) {
            return cached.clone();
        }
        if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(source_ref.clone()) {
            return AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(
                SpacePredicateEvalError::UnsupportedDomain,
            ));
        }
        let inner_result = match types.resolve_space_ref_domain_readonly(source_ref) {
            Ok(Some(inner)) if inner.type_param_names.is_empty() => {
                match inner.metrics_with_budget_visited(types, budget, visited, memo) {
                    Ok(metrics) => match metrics.cardinality {
                        SpaceCardinality::Exact(count) => {
                            match count.to_u128().and_then(|v| u64::try_from(v).ok()) {
                                Some(extent) => Some(AxisExtentResult::Concrete(extent)),
                                None => Some(AxisExtentResult::Deferred(
                                    SpaceCardinalityUnknownReason::Symbolic,
                                )),
                            }
                        }
                        SpaceCardinality::Unknown { reason } => {
                            Some(AxisExtentResult::Deferred(reason))
                        }
                    },
                    Err(SpaceCapacityError::Arithmetic(err)) => {
                        Some(AxisExtentResult::Arithmetic(err))
                    }
                }
            }
            _ => None,
        };
        visited.remove(source_ref);
        if let Some(result) = inner_result {
            if !matches!(
                result,
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(
                    SpacePredicateEvalError::UnsupportedDomain
                ))
            ) {
                memo.insert(source_ref.clone(), result.clone());
            }
            return result;
        }
    }
    match axis_concrete_extent(axis, types) {
        Ok(Some(extent)) => AxisExtentResult::Concrete(extent),
        Ok(None) => AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::Symbolic),
        Err(SpaceCapacityError::Arithmetic(err)) => AxisExtentResult::Arithmetic(err),
    }
}

fn resolve_concrete_nested_space(
    source_ref: &SpaceRef,
    types: &TypeTable,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<SpaceDomainSpec, SpaceDecodeError> {
    if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(source_ref.clone()) {
        return Err(SpaceDecodeError::UnsupportedNestedDomain);
    }
    let result = (|| {
        let inner = match types.resolve_space_ref_domain_readonly(source_ref) {
            Ok(Some(spec)) => spec,
            Ok(None) => return Err(SpaceDecodeError::UnsupportedNestedDomain),
            Err(
                SpaceSpecializeError::Arithmetic { error, .. }
                | SpaceSpecializeError::PredicateArithmetic(error),
            ) => return Err(map_index_error(error)),
            Err(_) => return Err(SpaceDecodeError::SymbolicDomain),
        };
        if !inner.type_param_names.is_empty() {
            return Err(SpaceDecodeError::SymbolicDomain);
        }
        ensure_all_axis_values_concrete_visited(&inner.axes, Some(types), visited)?;
        if inner.predicate.constant_bool(Some(types)).is_none()
            && inner.predicate.has_unbound_size_param(Some(types))
        {
            return Err(SpaceDecodeError::SymbolicDomain);
        }
        Ok(inner)
    })();
    visited.remove(source_ref);
    result
}

fn map_wide_decode_error(err: WideSpaceDecodeError) -> SpaceDecodeError {
    match err {
        WideSpaceDecodeError::Decode(err) => err,
        WideSpaceDecodeError::BudgetExceeded { bound, limit } => SpaceDecodeError::BudgetExceeded {
            bound: bound.to_u128().unwrap_or(u128::MAX),
            limit,
        },
        WideSpaceDecodeError::PositionOutOfRange { .. }
        | WideSpaceDecodeError::OrdinalOutOfRange { .. }
        | WideSpaceDecodeError::AxisIndexOutOfRange { .. } => SpaceDecodeError::Overflow,
    }
}

fn decode_error_to_cardinality(err: SpaceDecodeError) -> SpaceCardinality {
    match err {
        SpaceDecodeError::SymbolicDomain => SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::Symbolic,
        },
        SpaceDecodeError::BudgetExceeded { bound, limit } => SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                bound: SpaceCount::from(bound),
                limit,
            },
        },
        SpaceDecodeError::PredicateError(err) => SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::PredicateError(err),
        },
        SpaceDecodeError::UnsupportedNestedDomain => SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::PredicateError(
                SpacePredicateEvalError::UnsupportedDomain,
            ),
        },
        SpaceDecodeError::Overflow | SpaceDecodeError::Arithmetic(_) => SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::PredicateError(
                SpacePredicateEvalError::ArithmeticOverflow,
            ),
        },
        _ => SpaceCardinality::Unknown {
            reason: SpaceCardinalityUnknownReason::Symbolic,
        },
    }
}

fn decode_nested_index(
    source_ref: &SpaceRef,
    declared_space: Option<&SpaceRef>,
    axis_order: u32,
    idx: u64,
    types: &TypeTable,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<SpaceAxisValue, SpaceDecodeError> {
    if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(source_ref.clone()) {
        return Err(SpaceDecodeError::UnsupportedNestedDomain);
    }
    let result = (|| {
        let inner_spec = match types.resolve_space_ref_domain_readonly(source_ref) {
            Ok(Some(spec)) => spec,
            Ok(None) => return Err(SpaceDecodeError::UnsupportedNestedDomain),
            Err(
                SpaceSpecializeError::Arithmetic { error, .. }
                | SpaceSpecializeError::PredicateArithmetic(error),
            ) => return Err(map_index_error(error)),
            Err(_) => return Err(SpaceDecodeError::SymbolicDomain),
        };
        if !inner_spec.type_param_names.is_empty() {
            return Err(SpaceDecodeError::SymbolicDomain);
        }
        let inner_codec =
            SpaceWideCoordinateCodec::new_with_budget_visited(&inner_spec, types, budget, visited)?;
        if inner_codec.layout.capacity == SpaceCount::ZERO {
            return Err(SpaceDecodeError::AxisIndexOutOfRange {
                axis_order,
                index: idx,
                extent: 0,
            });
        }
        let inner_ord = WideMemberOrdinal(SpaceCount::from(u128::from(idx)));
        let inner_dense = inner_codec
            .member_ordinal_to_dense_position_with_visited(&inner_ord, budget, visited)
            .map_err(|err| match err {
                WideSpaceDecodeError::OrdinalOutOfRange { cardinality, .. } => {
                    SpaceDecodeError::AxisIndexOutOfRange {
                        axis_order,
                        index: idx,
                        extent: cardinality
                            .to_u128()
                            .and_then(|v| u64::try_from(v).ok())
                            .unwrap_or(u64::MAX),
                    }
                }
                other => map_wide_decode_error(other),
            })?;
        let inner_point = inner_codec
            .decode_position_with_visited(&inner_dense, budget, visited)
            .map_err(map_wide_decode_error)?;
        Ok(SpaceAxisValue::Point(SpacePointValue {
            space: declared_space.unwrap_or(source_ref).clone(),
            coordinates: inner_point.coordinates,
        }))
    })();
    visited.remove(source_ref);
    result
}

fn encode_nested_value(
    source_ref: &SpaceRef,
    declared_space: Option<&SpaceRef>,
    axis_order: u32,
    val: &SpaceAxisValue,
    types: &TypeTable,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<u64, SpaceDecodeError> {
    if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(source_ref.clone()) {
        return Err(SpaceDecodeError::UnsupportedNestedDomain);
    }
    let result = (|| {
        let inner_spec = match types.resolve_space_ref_domain_readonly(source_ref) {
            Ok(Some(spec)) => spec,
            Ok(None) => return Err(SpaceDecodeError::UnsupportedNestedDomain),
            Err(
                SpaceSpecializeError::Arithmetic { error, .. }
                | SpaceSpecializeError::PredicateArithmetic(error),
            ) => return Err(map_index_error(error)),
            Err(_) => return Err(SpaceDecodeError::SymbolicDomain),
        };
        if !inner_spec.type_param_names.is_empty() {
            return Err(SpaceDecodeError::SymbolicDomain);
        }
        let SpaceAxisValue::Point(point) = val else {
            return Err(SpaceDecodeError::CoordinateNotInDomain {
                axis_order,
                value: val.clone(),
            });
        };
        let expected_dest = declared_space.unwrap_or(source_ref);
        let domain_compatible = types.space_refs_equal(&point.space, expected_dest)
            || types.space_refs_equal(&point.space, source_ref)
            || (declared_space.is_some()
                && types.space_ref_subset(&point.space, expected_dest) == Some(true));
        if !domain_compatible {
            return Err(SpaceDecodeError::CoordinateNotInDomain {
                axis_order,
                value: val.clone(),
            });
        }
        // Preserve the nested point's original domain: if it carries a narrower
        // or distinct domain from `source_ref`, its own membership must also hold
        // so widening through a parent axis cannot launder an excluded member.
        if !types.space_refs_equal(&point.space, source_ref) {
            if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(point.space.clone()) {
                return Err(SpaceDecodeError::UnsupportedNestedDomain);
            }
            let own_member = (|| {
                let point_spec = match types.resolve_space_ref_domain_readonly(&point.space) {
                    Ok(Some(spec)) => spec,
                    Ok(None) => return Err(SpaceDecodeError::UnsupportedNestedDomain),
                    Err(
                        SpaceSpecializeError::Arithmetic { error, .. }
                        | SpaceSpecializeError::PredicateArithmetic(error),
                    ) => return Err(map_index_error(error)),
                    Err(_) => return Err(SpaceDecodeError::SymbolicDomain),
                };
                if !point_spec.type_param_names.is_empty() {
                    return Err(SpaceDecodeError::SymbolicDomain);
                }
                let point_codec = SpaceWideCoordinateCodec::new_with_budget_visited(
                    &point_spec,
                    types,
                    budget,
                    visited,
                )?;
                let point_dense = point_codec.encode_coordinates_with_visited(
                    &point.coordinates,
                    budget,
                    visited,
                )?;
                point_codec
                    .dense_position_to_member_ordinal_with_visited(&point_dense, budget, visited)
                    .map_err(map_wide_decode_error)
                    .map(|ord| ord.is_some())
            })();
            visited.remove(&point.space);
            match own_member {
                Ok(true) => {}
                Ok(false)
                | Err(
                    SpaceDecodeError::CoordinateNotInDomain { .. }
                    | SpaceDecodeError::RankMismatch { .. }
                    | SpaceDecodeError::AxisIndexOutOfRange { .. },
                ) => {
                    return Err(SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: val.clone(),
                    });
                }
                Err(other) => return Err(other),
            }
        }
        let inner_codec =
            SpaceWideCoordinateCodec::new_with_budget_visited(&inner_spec, types, budget, visited)?;
        if inner_codec.layout.capacity == SpaceCount::ZERO {
            return Err(SpaceDecodeError::CoordinateNotInDomain {
                axis_order,
                value: val.clone(),
            });
        }
        let inner_dense = inner_codec
            .encode_coordinates_with_visited(&point.coordinates, budget, visited)
            .map_err(|err| match err {
                SpaceDecodeError::CoordinateNotInDomain { .. }
                | SpaceDecodeError::RankMismatch { .. }
                | SpaceDecodeError::AxisIndexOutOfRange { .. } => {
                    SpaceDecodeError::CoordinateNotInDomain {
                        axis_order,
                        value: val.clone(),
                    }
                }
                other => other,
            })?;
        let inner_ord = inner_codec
            .dense_position_to_member_ordinal_with_visited(&inner_dense, budget, visited)
            .map_err(map_wide_decode_error)?;
        let Some(WideMemberOrdinal(count)) = inner_ord else {
            return Err(SpaceDecodeError::CoordinateNotInDomain {
                axis_order,
                value: val.clone(),
            });
        };
        count
            .to_u128()
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(SpaceDecodeError::Overflow)
    })();
    visited.remove(source_ref);
    result
}

enum AxisCursor {
    Direct,
    UnconstrainedSpace {
        source_space: SpaceRef,
        dest_space: SpaceRef,
        inner_spec: SpaceDomainSpec,
        inner_layout: SpaceWideDenseLayout,
    },
    ConstrainedSpace {
        source_space: SpaceRef,
        dest_space: SpaceRef,
        inner_spec: SpaceDomainSpec,
        inner_layout: SpaceWideDenseLayout,
        next_dense: SpaceCount,
        next_ordinal: u64,
        cached: Option<Vec<SpaceAxisValue>>,
        cache_enabled: bool,
    },
}

impl AxisCursor {
    fn value_at(
        &mut self,
        index: u64,
        axis: &SpaceAxisSpec,
        types: Option<&TypeTable>,
        budget: u128,
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<SpaceAxisValue, SpaceDecodeError> {
        match self {
            Self::Direct => axis
                .domain
                .decode_index_for_axis(axis.order, index, None, types, budget, visited),
            Self::UnconstrainedSpace {
                source_space,
                dest_space,
                inner_spec,
                inner_layout,
            } => {
                let Some(types) = types else {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                };
                if !visited.insert(source_space.clone()) {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                }
                let res = (|| {
                    let pos = WideDensePosition(SpaceCount::from(u128::from(index)));
                    let inner_indices = inner_layout
                        .decode_indices(&pos)
                        .map_err(map_wide_decode_error)?;
                    let coordinates = decode_axis_indices_impl_with_budget_visited(
                        &inner_spec.axes,
                        &inner_indices,
                        Some(types),
                        budget,
                        visited,
                    )?;
                    Ok(SpaceAxisValue::Point(SpacePointValue {
                        space: dest_space.clone(),
                        coordinates,
                    }))
                })();
                visited.remove(source_space);
                res
            }
            Self::ConstrainedSpace {
                source_space,
                dest_space,
                inner_spec,
                inner_layout,
                next_dense,
                next_ordinal,
                cached,
                cache_enabled,
            } => {
                if let Some(cache) = cached.as_ref()
                    && let Some(val) = cache.get(index as usize)
                {
                    return Ok(val.clone());
                }
                let Some(types) = types else {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                };
                if index < *next_ordinal {
                    *next_dense = SpaceCount::ZERO;
                    *next_ordinal = 0;
                }
                if !visited.insert(source_space.clone()) {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                }
                let res = (|| {
                    while *next_dense < inner_layout.capacity {
                        let cur_dense = WideDensePosition(next_dense.clone());
                        *next_dense = &*next_dense + &SpaceCount::ONE;
                        let inner_indices = inner_layout
                            .decode_indices(&cur_dense)
                            .map_err(map_wide_decode_error)?;
                        let coordinates = decode_axis_indices_impl_with_budget_visited(
                            &inner_spec.axes,
                            &inner_indices,
                            Some(types),
                            budget,
                            visited,
                        )?;
                        let is_member = inner_spec
                            .eval_predicate_with_types(&coordinates, types)
                            .map_err(SpaceDecodeError::from_predicate_error)?;
                        if is_member {
                            let val = SpaceAxisValue::Point(SpacePointValue {
                                space: dest_space.clone(),
                                coordinates,
                            });
                            let found_ord = *next_ordinal;
                            *next_ordinal += 1;
                            if *cache_enabled {
                                let cache = cached.get_or_insert_with(Vec::new);
                                if cache.len() == found_ord as usize {
                                    cache.push(val.clone());
                                }
                            }
                            if found_ord == index {
                                return Ok(val);
                            }
                        }
                    }
                    Err(SpaceDecodeError::AxisIndexOutOfRange {
                        axis_order: axis.order,
                        index,
                        extent: *next_ordinal,
                    })
                })();
                visited.remove(source_space);
                res
            }
        }
    }
}

fn build_axis_cursors(
    axes: &[SpaceAxisSpec],
    extents: &[u64],
    types: &TypeTable,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
    memo: &mut FxHashMap<SpaceRef, AxisExtentResult>,
) -> Result<Vec<AxisCursor>, SpaceDecodeError> {
    let mut cursors = Vec::with_capacity(axes.len());
    let mut prior_product = 1_u128;
    for (axis, &extent) in axes.iter().zip(extents.iter()) {
        let cursor = match &axis.domain {
            SpaceAxisDomain::Values(_) | SpaceAxisDomain::IntRange { .. } => AxisCursor::Direct,
            SpaceAxisDomain::Space(source_ref) => {
                if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(source_ref.clone()) {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                }
                let built = (|| {
                    let inner_spec = match types.resolve_space_ref_domain_readonly(source_ref) {
                        Ok(Some(spec)) => spec,
                        Ok(None) => return Err(SpaceDecodeError::UnsupportedNestedDomain),
                        Err(
                            SpaceSpecializeError::Arithmetic { error, .. }
                            | SpaceSpecializeError::PredicateArithmetic(error),
                        ) => return Err(map_index_error(error)),
                        Err(_) => return Err(SpaceDecodeError::SymbolicDomain),
                    };
                    if !inner_spec.type_param_names.is_empty() {
                        return Err(SpaceDecodeError::SymbolicDomain);
                    }
                    let inner_layout = SpaceWideDenseLayout::from_spec_with_budget_visited(
                        &inner_spec,
                        types,
                        budget,
                        visited,
                        memo,
                    )?;
                    let dest_space =
                        axis_ty_space_ref(axis.ty, types).unwrap_or_else(|| source_ref.clone());
                    match inner_spec.predicate.constant_bool(Some(types)) {
                        Some(true) => Ok(AxisCursor::UnconstrainedSpace {
                            source_space: source_ref.clone(),
                            dest_space,
                            inner_spec,
                            inner_layout,
                        }),
                        Some(false) => Err(SpaceDecodeError::EmptyDomain),
                        None => {
                            if inner_spec.predicate.has_unbound_size_param(Some(types)) {
                                return Err(SpaceDecodeError::SymbolicDomain);
                            }
                            if inner_layout.capacity > SpaceCount::from(budget) {
                                return Err(SpaceDecodeError::BudgetExceeded {
                                    bound: inner_layout.capacity.to_u128().unwrap_or(u128::MAX),
                                    limit: budget,
                                });
                            }
                            // Only cache compact inner points when an outer dimension repeats this
                            // axis (`prior_product > 1`). The cached length is `extent <= budget`,
                            // never the cross product.
                            Ok(AxisCursor::ConstrainedSpace {
                                source_space: source_ref.clone(),
                                dest_space,
                                inner_spec,
                                inner_layout,
                                next_dense: SpaceCount::ZERO,
                                next_ordinal: 0,
                                cached: None,
                                cache_enabled: prior_product > 1,
                            })
                        }
                    }
                })();
                visited.remove(source_ref);
                built?
            }
        };
        cursors.push(cursor);
        prior_product = prior_product.saturating_mul(u128::from(extent));
    }
    Ok(cursors)
}

fn ensure_all_axis_values_concrete_visited(
    axes: &[SpaceAxisSpec],
    types: Option<&TypeTable>,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<(), SpaceDecodeError> {
    for axis in axes {
        match &axis.domain {
            SpaceAxisDomain::Values(values) => {
                for val in values {
                    let _ = resolve_concrete_axis_value(val, types)?;
                }
            }
            SpaceAxisDomain::IntRange { start, end, .. } => {
                let _ = resolve_concrete_int(start, types)?;
                let _ = resolve_concrete_int(end, types)?;
            }
            SpaceAxisDomain::Space(source_ref) => {
                let Some(types) = types else {
                    return Err(SpaceDecodeError::UnsupportedNestedDomain);
                };
                resolve_concrete_nested_space(source_ref, types, visited)?;
            }
        }
    }
    Ok(())
}

fn decode_axis_indices_impl(
    axes: &[SpaceAxisSpec],
    indices: &[u64],
    types: Option<&TypeTable>,
) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
    let mut visited = FxHashSet::default();
    decode_axis_indices_impl_with_budget_visited(
        axes,
        indices,
        types,
        EXACT_COUNT_BUDGET,
        &mut visited,
    )
}

fn decode_axis_indices_impl_with_budget_visited(
    axes: &[SpaceAxisSpec],
    indices: &[u64],
    types: Option<&TypeTable>,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<Vec<SpaceAxisValue>, SpaceDecodeError> {
    if indices.len() != axes.len() {
        return Err(SpaceDecodeError::RankMismatch {
            expected: axes.len(),
            actual: indices.len(),
        });
    }
    let mut memo = FxHashMap::default();
    let mut coords = Vec::with_capacity(axes.len());
    for (axis, &idx) in axes.iter().zip(indices.iter()) {
        let declared_space = if let Some(types) = types {
            match axis_extent_with_budget(axis, types, budget, visited, &mut memo) {
                AxisExtentResult::Concrete(_) => {}
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound,
                    limit,
                }) => {
                    return Err(SpaceDecodeError::BudgetExceeded {
                        bound: bound.to_u128().unwrap_or(u128::MAX),
                        limit,
                    });
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(err)) => {
                    return Err(SpaceDecodeError::from_predicate_error(err));
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::Symbolic) => {
                    return Err(SpaceDecodeError::SymbolicDomain);
                }
                AxisExtentResult::Arithmetic(err) => {
                    return Err(map_index_error(err));
                }
            }
            axis_ty_space_ref(axis.ty, types)
        } else {
            None
        };
        coords.push(axis.domain.decode_index_for_axis(
            axis.order,
            idx,
            declared_space.as_ref(),
            types,
            budget,
            visited,
        )?);
    }
    Ok(coords)
}

fn encode_coordinates_impl(
    axes: &[SpaceAxisSpec],
    coords: &[SpaceAxisValue],
    types: Option<&TypeTable>,
) -> Result<Vec<u64>, SpaceDecodeError> {
    let mut visited = FxHashSet::default();
    encode_coordinates_impl_with_budget_visited(
        axes,
        coords,
        types,
        EXACT_COUNT_BUDGET,
        &mut visited,
    )
}

fn encode_coordinates_impl_with_budget_visited(
    axes: &[SpaceAxisSpec],
    coords: &[SpaceAxisValue],
    types: Option<&TypeTable>,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<Vec<u64>, SpaceDecodeError> {
    if coords.len() != axes.len() {
        return Err(SpaceDecodeError::RankMismatch {
            expected: axes.len(),
            actual: coords.len(),
        });
    }
    let mut memo = FxHashMap::default();
    let mut indices = Vec::with_capacity(axes.len());
    for (axis, val) in axes.iter().zip(coords.iter()) {
        let declared_space = if let Some(types) = types {
            match axis_extent_with_budget(axis, types, budget, visited, &mut memo) {
                AxisExtentResult::Concrete(_) => {}
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound,
                    limit,
                }) => {
                    return Err(SpaceDecodeError::BudgetExceeded {
                        bound: bound.to_u128().unwrap_or(u128::MAX),
                        limit,
                    });
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::PredicateError(err)) => {
                    return Err(SpaceDecodeError::from_predicate_error(err));
                }
                AxisExtentResult::Deferred(SpaceCardinalityUnknownReason::Symbolic) => {
                    return Err(SpaceDecodeError::SymbolicDomain);
                }
                AxisExtentResult::Arithmetic(err) => {
                    return Err(map_index_error(err));
                }
            }
            axis_ty_space_ref(axis.ty, types)
        } else {
            None
        };
        indices.push(axis.domain.encode_value_for_axis(
            axis.order,
            val,
            declared_space.as_ref(),
            types,
            budget,
            visited,
        )?);
    }
    Ok(indices)
}

fn dense_position_to_member_ordinal_impl(
    spec: &SpaceDomainSpec,
    layout: &SpaceDenseLayout,
    pos: DensePosition,
    types: Option<&TypeTable>,
    budget: u128,
) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
    let mut visited = FxHashSet::default();
    dense_position_to_member_ordinal_impl_visited(spec, layout, pos, types, budget, &mut visited)
}

fn dense_position_to_member_ordinal_impl_visited(
    spec: &SpaceDomainSpec,
    layout: &SpaceDenseLayout,
    pos: DensePosition,
    types: Option<&TypeTable>,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<Option<MemberOrdinal>, SpaceDecodeError> {
    if layout.capacity == 0 {
        return Err(SpaceDecodeError::EmptyDomain);
    }
    if pos.0 >= layout.capacity {
        return Err(SpaceDecodeError::DensePositionOutOfRange {
            position: pos,
            capacity: layout.capacity,
        });
    }
    ensure_all_axis_values_concrete_visited(&spec.axes, types, visited)?;

    match spec.predicate.constant_bool(types) {
        Some(true) => return Ok(Some(MemberOrdinal(pos.0))),
        Some(false) => return Ok(None),
        None => {}
    }

    if spec.predicate.has_unbound_size_param(types) {
        return Err(SpaceDecodeError::SymbolicDomain);
    }
    if layout.capacity > budget {
        return Err(SpaceDecodeError::BudgetExceeded {
            bound: layout.capacity,
            limit: budget,
        });
    }

    let rank = spec.axes.len();
    let mut memo = FxHashMap::default();
    let mut cursors = match types {
        Some(types) => build_axis_cursors(
            &spec.axes,
            &layout.extents,
            types,
            budget,
            visited,
            &mut memo,
        )?,
        None => (0..rank).map(|_| AxisCursor::Direct).collect(),
    };
    let mut indices = vec![0_u64; rank];
    let mut coords = Vec::with_capacity(rank);
    for (dim, axis) in spec.axes.iter().enumerate() {
        coords.push(cursors[dim].value_at(0, axis, types, budget, visited)?);
    }

    let mut cur_dense = 0_u128;
    let mut member_count = 0_u128;
    loop {
        let is_member = spec
            .eval_predicate_inner(&coords, types)
            .map_err(SpaceDecodeError::from_predicate_error)?;
        if cur_dense == pos.0 {
            return Ok(if is_member {
                Some(MemberOrdinal(member_count))
            } else {
                None
            });
        }
        if is_member {
            member_count += 1;
        }
        cur_dense += 1;

        if !advance_odometer_with_cursors(
            &spec.axes,
            &layout.extents,
            &mut cursors,
            &mut indices,
            &mut coords,
            types,
            budget,
            visited,
        )? {
            break;
        }
    }

    Err(SpaceDecodeError::DensePositionOutOfRange {
        position: pos,
        capacity: layout.capacity,
    })
}

fn member_ordinal_to_dense_position_impl(
    spec: &SpaceDomainSpec,
    layout: &SpaceDenseLayout,
    ordinal: MemberOrdinal,
    types: Option<&TypeTable>,
    budget: u128,
) -> Result<DensePosition, SpaceDecodeError> {
    let mut visited = FxHashSet::default();
    member_ordinal_to_dense_position_impl_visited(
        spec,
        layout,
        ordinal,
        types,
        budget,
        &mut visited,
    )
}

fn member_ordinal_to_dense_position_impl_visited(
    spec: &SpaceDomainSpec,
    layout: &SpaceDenseLayout,
    ordinal: MemberOrdinal,
    types: Option<&TypeTable>,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<DensePosition, SpaceDecodeError> {
    if layout.capacity == 0 {
        return Err(SpaceDecodeError::EmptyDomain);
    }
    ensure_all_axis_values_concrete_visited(&spec.axes, types, visited)?;

    match spec.predicate.constant_bool(types) {
        Some(true) => {
            if ordinal.0 >= layout.capacity {
                return Err(SpaceDecodeError::MemberOrdinalOutOfRange {
                    ordinal,
                    cardinality: layout.capacity,
                });
            }
            return Ok(DensePosition(ordinal.0));
        }
        Some(false) => {
            return Err(SpaceDecodeError::MemberOrdinalOutOfRange {
                ordinal,
                cardinality: 0,
            });
        }
        None => {}
    }

    if spec.predicate.has_unbound_size_param(types) {
        return Err(SpaceDecodeError::SymbolicDomain);
    }
    if layout.capacity > budget {
        return Err(SpaceDecodeError::BudgetExceeded {
            bound: layout.capacity,
            limit: budget,
        });
    }

    let rank = spec.axes.len();
    let mut memo = FxHashMap::default();
    let mut cursors = match types {
        Some(types) => build_axis_cursors(
            &spec.axes,
            &layout.extents,
            types,
            budget,
            visited,
            &mut memo,
        )?,
        None => (0..rank).map(|_| AxisCursor::Direct).collect(),
    };
    let mut indices = vec![0_u64; rank];
    let mut coords = Vec::with_capacity(rank);
    for (dim, axis) in spec.axes.iter().enumerate() {
        coords.push(cursors[dim].value_at(0, axis, types, budget, visited)?);
    }

    let mut cur_dense = 0_u128;
    let mut member_count = 0_u128;
    loop {
        let is_member = spec
            .eval_predicate_inner(&coords, types)
            .map_err(SpaceDecodeError::from_predicate_error)?;
        if is_member {
            if member_count == ordinal.0 {
                return Ok(DensePosition(cur_dense));
            }
            member_count += 1;
        }
        cur_dense += 1;

        if !advance_odometer_with_cursors(
            &spec.axes,
            &layout.extents,
            &mut cursors,
            &mut indices,
            &mut coords,
            types,
            budget,
            visited,
        )? {
            break;
        }
    }

    Err(SpaceDecodeError::MemberOrdinalOutOfRange {
        ordinal,
        cardinality: member_count,
    })
}

#[allow(clippy::too_many_arguments)]
fn advance_odometer_with_cursors(
    axes: &[SpaceAxisSpec],
    extents: &[u64],
    cursors: &mut [AxisCursor],
    indices: &mut [u64],
    coords: &mut [SpaceAxisValue],
    types: Option<&TypeTable>,
    budget: u128,
    visited: &mut FxHashSet<SpaceRef>,
) -> Result<bool, SpaceDecodeError> {
    let rank = axes.len();
    if rank == 0 {
        return Ok(false);
    }
    for dim in (0..rank).rev() {
        indices[dim] += 1;
        if indices[dim] < extents[dim] {
            coords[dim] =
                cursors[dim].value_at(indices[dim], &axes[dim], types, budget, visited)?;
            return Ok(true);
        }
        indices[dim] = 0;
        coords[dim] = cursors[dim].value_at(0, &axes[dim], types, budget, visited)?;
    }
    Ok(false)
}

fn axis_concrete_extent(
    axis: &SpaceAxisSpec,
    types: &TypeTable,
) -> Result<Option<u64>, SpaceCapacityError> {
    if matches!(types.get_index(axis.extent), IndexExpr::Unspecified) {
        return Ok(None);
    }
    match evaluate_index_dimension(axis.extent, types) {
        Ok(opt) => Ok(opt),
        Err(IndexArithmeticError::NotScalar) => Ok(None),
        Err(err) => Err(SpaceCapacityError::Arithmetic(err)),
    }
}

fn compute_capacity_from_shape(
    shape: &[Option<u64>],
) -> Result<Option<SpaceCount>, SpaceCapacityError> {
    let mut all_concrete = true;
    let mut has_zero = false;
    for extent in shape {
        match extent {
            Some(0) => has_zero = true,
            Some(_) => {}
            None => all_concrete = false,
        }
    }
    if !all_concrete {
        return Ok(None);
    }
    if has_zero {
        return Ok(Some(SpaceCount::ZERO));
    }
    let mut product = SpaceCount::ONE;
    for extent in shape.iter().flatten() {
        product = &product * &SpaceCount::from(u128::from(*extent));
    }
    Ok(Some(product))
}

pub(crate) fn resolve_predicate_value(
    value: &SpaceAxisValue,
    types: Option<&TypeTable>,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    match value {
        SpaceAxisValue::SizeExpr(index_id) => {
            let Some(types) = types else {
                return Err(SpacePredicateEvalError::UnboundSizeParam);
            };
            match evaluate_index_dimension(*index_id, types) {
                Ok(Some(concrete)) => i128::try_from(concrete)
                    .map(SpaceAxisValue::Int)
                    .map_err(|_| SpacePredicateEvalError::ArithmeticOverflow),
                Ok(None) => Err(SpacePredicateEvalError::UnboundSizeParam),
                Err(IndexArithmeticError::DivideByZero) => {
                    Err(SpacePredicateEvalError::DivideByZero)
                }
                Err(_) => Err(SpacePredicateEvalError::ArithmeticOverflow),
            }
        }
        other => Ok(other.clone()),
    }
}

pub(crate) fn eval_predicate_expr(
    expr: &SpacePredicateExpr,
    coords: &[SpaceAxisValue],
    types: Option<&TypeTable>,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    match expr {
        SpacePredicateExpr::Value(val) => resolve_predicate_value(val, types),
        SpacePredicateExpr::Axis(order) => {
            let coord = coords
                .get(*order as usize)
                .ok_or(SpacePredicateEvalError::InvalidAxis(*order))?;
            resolve_predicate_value(coord, types)
        }
        SpacePredicateExpr::Projection { axis, steps, .. } => {
            let mut current = coords
                .get(*axis as usize)
                .ok_or(SpacePredicateEvalError::InvalidAxis(*axis))?;
            for step in steps {
                match step {
                    SpacePredicateProjectionStep::Axis { order, .. } => {
                        let SpaceAxisValue::Point(point) = current else {
                            return Err(SpacePredicateEvalError::TypeMismatch);
                        };
                        current = point
                            .coordinates
                            .get(*order as usize)
                            .ok_or(SpacePredicateEvalError::InvalidAxis(*order))?;
                    }
                    SpacePredicateProjectionStep::Method { .. } => {
                        return Err(SpacePredicateEvalError::UnsupportedDomain);
                    }
                }
            }
            resolve_predicate_value(current, types)
        }
        SpacePredicateExpr::Unary { op, operand } => {
            let val = eval_predicate_expr(operand, coords, types)?;
            match (op, val) {
                (SpacePredicateUnOp::Not, SpaceAxisValue::Bool(b)) => Ok(SpaceAxisValue::Bool(!b)),
                (SpacePredicateUnOp::Neg, SpaceAxisValue::Int(v)) => v
                    .checked_neg()
                    .map(SpaceAxisValue::Int)
                    .ok_or(SpacePredicateEvalError::ArithmeticOverflow),
                (SpacePredicateUnOp::Neg, SpaceAxisValue::FloatBits(bits)) => {
                    let negated = -f64::from_bits(bits);
                    if negated.is_finite() {
                        Ok(SpaceAxisValue::FloatBits(
                            SpaceAxisValue::canonical_f64_bits(negated),
                        ))
                    } else {
                        Err(SpacePredicateEvalError::ArithmeticOverflow)
                    }
                }
                (SpacePredicateUnOp::BitNot, SpaceAxisValue::Int(v)) => Ok(SpaceAxisValue::Int(!v)),
                _ => Err(SpacePredicateEvalError::TypeMismatch),
            }
        }
        SpacePredicateExpr::Binary { op, lhs, rhs } => match op {
            SpacePredicateBinOp::And => {
                let SpaceAxisValue::Bool(lb) = eval_predicate_expr(lhs, coords, types)? else {
                    return Err(SpacePredicateEvalError::TypeMismatch);
                };
                if !lb {
                    return Ok(SpaceAxisValue::Bool(false));
                }
                let SpaceAxisValue::Bool(rb) = eval_predicate_expr(rhs, coords, types)? else {
                    return Err(SpacePredicateEvalError::TypeMismatch);
                };
                Ok(SpaceAxisValue::Bool(rb))
            }
            SpacePredicateBinOp::Or => {
                let SpaceAxisValue::Bool(lb) = eval_predicate_expr(lhs, coords, types)? else {
                    return Err(SpacePredicateEvalError::TypeMismatch);
                };
                if lb {
                    return Ok(SpaceAxisValue::Bool(true));
                }
                let SpaceAxisValue::Bool(rb) = eval_predicate_expr(rhs, coords, types)? else {
                    return Err(SpacePredicateEvalError::TypeMismatch);
                };
                Ok(SpaceAxisValue::Bool(rb))
            }
            _ => {
                let lval = eval_predicate_expr(lhs, coords, types)?;
                let rval = eval_predicate_expr(rhs, coords, types)?;
                eval_predicate_binary(*op, &lval, &rval, types)
            }
        },
        SpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => {
            if *step == 0 {
                return Err(SpacePredicateEvalError::DivideByZero);
            }
            let SpaceAxisValue::Int(v) = eval_predicate_expr(value, coords, types)? else {
                return Err(SpacePredicateEvalError::TypeMismatch);
            };
            let SpaceAxisValue::Int(lo) = eval_predicate_expr(start, coords, types)? else {
                return Err(SpacePredicateEvalError::TypeMismatch);
            };
            let SpaceAxisValue::Int(hi) = eval_predicate_expr(end, coords, types)? else {
                return Err(SpacePredicateEvalError::TypeMismatch);
            };
            let in_bounds = if *inclusive {
                lo <= v && v <= hi
            } else {
                lo <= v && v < hi
            };
            let in_range = in_bounds && (lo.abs_diff(v) % u128::from(*step)) == 0;
            Ok(SpaceAxisValue::Bool(if *negated {
                !in_range
            } else {
                in_range
            }))
        }
        SpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => {
            let candidate = eval_predicate_expr(value, coords, types)?;
            let mut found = false;
            for elem in elements {
                let elem_val = eval_predicate_expr(elem, coords, types)?;
                if values_equal(&candidate, &elem_val, types)? {
                    found = true;
                    break;
                }
            }
            Ok(SpaceAxisValue::Bool(if *negated { !found } else { found }))
        }
    }
}

fn eval_predicate_expr_partial(
    expr: &SpacePredicateExpr,
    coords: &[Option<SpaceAxisValue>],
    types: Option<&TypeTable>,
) -> Option<SpaceAxisValue> {
    match expr {
        SpacePredicateExpr::Value(val) => resolve_predicate_value(val, types).ok(),
        SpacePredicateExpr::Axis(order) => {
            let coord = coords.get(*order as usize)?.as_ref()?;
            resolve_predicate_value(coord, types).ok()
        }
        SpacePredicateExpr::Projection { axis, steps, .. } => {
            let mut current = coords.get(*axis as usize)?.as_ref()?;
            for step in steps {
                match step {
                    SpacePredicateProjectionStep::Axis { order, .. } => {
                        let SpaceAxisValue::Point(point) = current else {
                            return None;
                        };
                        current = point.coordinates.get(*order as usize)?;
                    }
                    SpacePredicateProjectionStep::Method { .. } => {
                        return None;
                    }
                }
            }
            resolve_predicate_value(current, types).ok()
        }
        SpacePredicateExpr::Unary { op, operand } => {
            let val = eval_predicate_expr_partial(operand, coords, types)?;
            match (op, val) {
                (SpacePredicateUnOp::Not, SpaceAxisValue::Bool(b)) => {
                    Some(SpaceAxisValue::Bool(!b))
                }
                (SpacePredicateUnOp::Neg, SpaceAxisValue::Int(v)) => {
                    v.checked_neg().map(SpaceAxisValue::Int)
                }
                (SpacePredicateUnOp::Neg, SpaceAxisValue::FloatBits(bits)) => {
                    let negated = -f64::from_bits(bits);
                    if negated.is_finite() {
                        Some(SpaceAxisValue::FloatBits(
                            SpaceAxisValue::canonical_f64_bits(negated),
                        ))
                    } else {
                        None
                    }
                }
                (SpacePredicateUnOp::BitNot, SpaceAxisValue::Int(v)) => {
                    Some(SpaceAxisValue::Int(!v))
                }
                _ => None,
            }
        }
        SpacePredicateExpr::Binary { op, lhs, rhs } => match op {
            SpacePredicateBinOp::And => match eval_predicate_expr_partial(lhs, coords, types) {
                Some(SpaceAxisValue::Bool(false)) => Some(SpaceAxisValue::Bool(false)),
                Some(SpaceAxisValue::Bool(true)) => eval_predicate_expr_partial(rhs, coords, types),
                None => match eval_predicate_expr_partial(rhs, coords, types) {
                    Some(SpaceAxisValue::Bool(false)) => Some(SpaceAxisValue::Bool(false)),
                    _ => None,
                },
                _ => None,
            },
            SpacePredicateBinOp::Or => match eval_predicate_expr_partial(lhs, coords, types) {
                Some(SpaceAxisValue::Bool(true)) => Some(SpaceAxisValue::Bool(true)),
                Some(SpaceAxisValue::Bool(false)) => {
                    eval_predicate_expr_partial(rhs, coords, types)
                }
                None => match eval_predicate_expr_partial(rhs, coords, types) {
                    Some(SpaceAxisValue::Bool(true)) => Some(SpaceAxisValue::Bool(true)),
                    _ => None,
                },
                _ => None,
            },
            _ => {
                let lval = eval_predicate_expr_partial(lhs, coords, types)?;
                let rval = eval_predicate_expr_partial(rhs, coords, types)?;
                eval_predicate_binary(*op, &lval, &rval, types).ok()
            }
        },
        SpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => {
            if *step == 0 {
                return None;
            }
            let SpaceAxisValue::Int(v) = eval_predicate_expr_partial(value, coords, types)? else {
                return None;
            };
            let SpaceAxisValue::Int(lo) = eval_predicate_expr_partial(start, coords, types)? else {
                return None;
            };
            let SpaceAxisValue::Int(hi) = eval_predicate_expr_partial(end, coords, types)? else {
                return None;
            };
            let in_bounds = if *inclusive {
                lo <= v && v <= hi
            } else {
                lo <= v && v < hi
            };
            let in_range = in_bounds && (lo.abs_diff(v) % u128::from(*step)) == 0;
            Some(SpaceAxisValue::Bool(if *negated {
                !in_range
            } else {
                in_range
            }))
        }
        SpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => {
            let candidate = eval_predicate_expr_partial(value, coords, types)?;
            let mut found = false;
            for elem in elements {
                let elem_val = eval_predicate_expr_partial(elem, coords, types)?;
                if values_equal(&candidate, &elem_val, types).ok()? {
                    found = true;
                    break;
                }
            }
            Some(SpaceAxisValue::Bool(if *negated { !found } else { found }))
        }
    }
}

pub(crate) fn eval_predicate_binary(
    op: SpacePredicateBinOp,
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
    types: Option<&TypeTable>,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    match op {
        SpacePredicateBinOp::Eq => values_equal(lhs, rhs, types).map(SpaceAxisValue::Bool),
        SpacePredicateBinOp::NotEq => {
            values_equal(lhs, rhs, types).map(|eq| SpaceAxisValue::Bool(!eq))
        }
        SpacePredicateBinOp::Lt
        | SpacePredicateBinOp::LtEq
        | SpacePredicateBinOp::Gt
        | SpacePredicateBinOp::GtEq => eval_predicate_order(op, lhs, rhs).map(SpaceAxisValue::Bool),
        SpacePredicateBinOp::TrueDiv => {
            let lf = value_to_f64(lhs)?;
            let rf = value_to_f64(rhs)?;
            if rf == 0.0 {
                return Err(SpacePredicateEvalError::DivideByZero);
            }
            let out = lf / rf;
            if out.is_finite() {
                Ok(SpaceAxisValue::FloatBits(
                    SpaceAxisValue::canonical_f64_bits(out),
                ))
            } else {
                Err(SpacePredicateEvalError::ArithmeticOverflow)
            }
        }
        SpacePredicateBinOp::Add
        | SpacePredicateBinOp::Sub
        | SpacePredicateBinOp::Mul
        | SpacePredicateBinOp::Div
        | SpacePredicateBinOp::Mod => eval_predicate_arith(op, lhs, rhs),
        SpacePredicateBinOp::BitAnd
        | SpacePredicateBinOp::BitOr
        | SpacePredicateBinOp::BitXor
        | SpacePredicateBinOp::Shl
        | SpacePredicateBinOp::Shr => eval_predicate_bitwise(op, lhs, rhs),
        SpacePredicateBinOp::And | SpacePredicateBinOp::Or => {
            unreachable!("short-circuit logical operators handled before binary evaluation")
        }
    }
}

fn eval_predicate_arith(
    op: SpacePredicateBinOp,
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    match (lhs, rhs) {
        (SpaceAxisValue::Int(a), SpaceAxisValue::Int(b)) => {
            let out = match op {
                SpacePredicateBinOp::Add => a.checked_add(*b),
                SpacePredicateBinOp::Sub => a.checked_sub(*b),
                SpacePredicateBinOp::Mul => a.checked_mul(*b),
                SpacePredicateBinOp::Div => {
                    if *b == 0 {
                        return Err(SpacePredicateEvalError::DivideByZero);
                    }
                    floor_div_i128(*a, *b)
                }
                SpacePredicateBinOp::Mod => {
                    if *b == 0 {
                        return Err(SpacePredicateEvalError::DivideByZero);
                    }
                    let q = floor_div_i128(*a, *b)
                        .ok_or(SpacePredicateEvalError::ArithmeticOverflow)?;
                    b.checked_mul(q).and_then(|prod| a.checked_sub(prod))
                }
                _ => unreachable!("non-arithmetic op"),
            };
            out.map(SpaceAxisValue::Int)
                .ok_or(SpacePredicateEvalError::ArithmeticOverflow)
        }
        (SpaceAxisValue::FloatBits(abits), SpaceAxisValue::FloatBits(bbits)) => {
            let a = f64::from_bits(*abits);
            let b = f64::from_bits(*bbits);
            if matches!(op, SpacePredicateBinOp::Div | SpacePredicateBinOp::Mod) && b == 0.0 {
                return Err(SpacePredicateEvalError::DivideByZero);
            }
            let out = match op {
                SpacePredicateBinOp::Add => a + b,
                SpacePredicateBinOp::Sub => a - b,
                SpacePredicateBinOp::Mul => a * b,
                SpacePredicateBinOp::Div => a / b,
                SpacePredicateBinOp::Mod => a % b,
                _ => unreachable!("non-arithmetic op"),
            };
            if out.is_finite() {
                Ok(SpaceAxisValue::FloatBits(
                    SpaceAxisValue::canonical_f64_bits(out),
                ))
            } else {
                Err(SpacePredicateEvalError::ArithmeticOverflow)
            }
        }
        _ => Err(SpacePredicateEvalError::TypeMismatch),
    }
}

fn eval_predicate_bitwise(
    op: SpacePredicateBinOp,
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    let (SpaceAxisValue::Int(a), SpaceAxisValue::Int(b)) = (lhs, rhs) else {
        return Err(SpacePredicateEvalError::TypeMismatch);
    };
    let out = match op {
        SpacePredicateBinOp::BitAnd => a & b,
        SpacePredicateBinOp::BitOr => a | b,
        SpacePredicateBinOp::BitXor => a ^ b,
        SpacePredicateBinOp::Shl => {
            let shift =
                u32::try_from(*b).map_err(|_| SpacePredicateEvalError::ArithmeticOverflow)?;
            if shift >= 128 {
                if *a == 0 {
                    0
                } else {
                    return Err(SpacePredicateEvalError::ArithmeticOverflow);
                }
            } else {
                a.checked_mul(1_i128 << shift)
                    .ok_or(SpacePredicateEvalError::ArithmeticOverflow)?
            }
        }
        SpacePredicateBinOp::Shr => {
            let shift =
                u32::try_from(*b).map_err(|_| SpacePredicateEvalError::ArithmeticOverflow)?;
            if shift >= 127 {
                if *a < 0 { -1 } else { 0 }
            } else {
                a >> shift
            }
        }
        _ => unreachable!("non-bitwise op"),
    };
    Ok(SpaceAxisValue::Int(out))
}

fn eval_predicate_order(
    op: SpacePredicateBinOp,
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
) -> Result<bool, SpacePredicateEvalError> {
    let cmp = match (lhs, rhs) {
        (SpaceAxisValue::Int(a), SpaceAxisValue::Int(b)) => a.cmp(b),
        (SpaceAxisValue::FloatBits(abits), SpaceAxisValue::FloatBits(bbits)) => {
            let a = f64::from_bits(*abits);
            let b = f64::from_bits(*bbits);
            a.partial_cmp(&b)
                .ok_or(SpacePredicateEvalError::TypeMismatch)?
        }
        (SpaceAxisValue::Int(a), SpaceAxisValue::FloatBits(bbits)) => {
            let b = f64::from_bits(*bbits);
            (*a as f64)
                .partial_cmp(&b)
                .ok_or(SpacePredicateEvalError::TypeMismatch)?
        }
        (SpaceAxisValue::FloatBits(abits), SpaceAxisValue::Int(b)) => {
            let a = f64::from_bits(*abits);
            a.partial_cmp(&(*b as f64))
                .ok_or(SpacePredicateEvalError::TypeMismatch)?
        }
        _ => return Err(SpacePredicateEvalError::TypeMismatch),
    };
    Ok(match op {
        SpacePredicateBinOp::Lt => cmp.is_lt(),
        SpacePredicateBinOp::LtEq => cmp.is_le(),
        SpacePredicateBinOp::Gt => cmp.is_gt(),
        SpacePredicateBinOp::GtEq => cmp.is_ge(),
        _ => unreachable!("non-ordering op"),
    })
}

pub(crate) fn values_equal(
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
    types: Option<&TypeTable>,
) -> Result<bool, SpacePredicateEvalError> {
    match (lhs, rhs) {
        (SpaceAxisValue::Int(a), SpaceAxisValue::Int(b)) => Ok(a == b),
        (SpaceAxisValue::FloatBits(a), SpaceAxisValue::FloatBits(b)) => {
            Ok(f64::from_bits(*a) == f64::from_bits(*b))
        }
        (SpaceAxisValue::Int(a), SpaceAxisValue::FloatBits(b)) => {
            Ok((*a as f64) == f64::from_bits(*b))
        }
        (SpaceAxisValue::FloatBits(a), SpaceAxisValue::Int(b)) => {
            Ok(f64::from_bits(*a) == (*b as f64))
        }
        (SpaceAxisValue::Bool(a), SpaceAxisValue::Bool(b)) => Ok(a == b),
        (SpaceAxisValue::Text(a), SpaceAxisValue::Text(b)) => Ok(a == b),
        (SpaceAxisValue::EnumVariant(a), SpaceAxisValue::EnumVariant(b)) => Ok(a == b),
        (SpaceAxisValue::Nil, SpaceAxisValue::Nil) => Ok(true),
        (SpaceAxisValue::Nil, _) | (_, SpaceAxisValue::Nil) => Ok(false),
        (SpaceAxisValue::Point(a), SpaceAxisValue::Point(b)) => {
            let same_domain = match types {
                Some(types) => types.space_refs_equal(&a.space, &b.space),
                None => a.space == b.space,
            };
            if !same_domain || a.coordinates.len() != b.coordinates.len() {
                return Ok(false);
            }
            for (lhs_coord, rhs_coord) in a.coordinates.iter().zip(&b.coordinates) {
                if !values_equal(lhs_coord, rhs_coord, types)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Err(SpacePredicateEvalError::TypeMismatch),
    }
}

fn value_to_f64(value: &SpaceAxisValue) -> Result<f64, SpacePredicateEvalError> {
    match value {
        SpaceAxisValue::Int(v) => Ok(*v as f64),
        SpaceAxisValue::FloatBits(bits) => Ok(f64::from_bits(*bits)),
        _ => Err(SpacePredicateEvalError::TypeMismatch),
    }
}

fn floor_div_i128(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    Some(if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    })
}

/// Compute the exact element count of an integer range with positive stride `step`.
///
/// # Errors
/// Returns [`IndexArithmeticError::DivideByZero`] if `step == 0`, or
/// [`IndexArithmeticError::Overflow`] if the cardinality exceeds `u64::MAX`.
pub fn compute_int_range_count(
    lo: i128,
    hi: i128,
    inclusive: bool,
    step: u64,
) -> Result<u64, IndexArithmeticError> {
    if step == 0 {
        return Err(IndexArithmeticError::DivideByZero);
    }
    let step_u128 = u128::from(step);
    let count_u128 = if inclusive {
        if hi < lo {
            0
        } else {
            let diff = lo.abs_diff(hi);
            (diff / step_u128) + 1
        }
    } else if hi <= lo {
        0
    } else {
        let diff = lo.abs_diff(hi);
        ((diff - 1) / step_u128) + 1
    };
    u64::try_from(count_u128).map_err(|_| IndexArithmeticError::Overflow)
}

/// Check whether `value` lies within the representable domain of an integer axis type.
#[must_use]
pub fn value_fits_axis_type(types: &TypeTable, ty: TypeId, value: i128) -> bool {
    let (_, mut current) = types.peel_access_marker(ty);
    let mut depth = 0;
    while let Type::Alias(_, inner) = types.get(current) {
        if depth > 64 {
            return true;
        }
        depth += 1;
        current = types.peel_access_marker(*inner).1;
    }
    match types.get(current) {
        Type::Primitive(Primitive::Unsigned) => 0 <= value && value <= i128::from(u64::MAX),
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            i128::from(i64::MIN) <= value && value <= i128::from(i64::MAX)
        }
        Type::SizedNumeric(Primitive::Int, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => {
            if let Some((lo, hi)) = width.integer_range() {
                lo <= value && value <= hi
            } else {
                width.contains_magnus(&crate::Magnus::from_i128(value))
            }
        }
        Type::RangedInt { width, lo, hi, .. } => {
            let in_width = if let Some((wlo, whi)) = width.integer_range() {
                wlo <= value && value <= whi
            } else {
                width.contains_magnus(&crate::Magnus::from_i128(value))
            };
            in_width && *lo <= value && value <= *hi
        }
        Type::SymbolicUnsigned { .. } => value >= 0,
        _ => true,
    }
}

/// Substitute [`IndexExpr::Param`] nodes using `subst` and fold concrete arithmetic.
///
/// # Errors
/// Returns [`IndexArithmeticError`] if folding encounters division by zero, negative
/// natural results, non-integral division, or overflow.
pub fn substitute_index_expr(
    types: &mut TypeTable,
    idx: IndexId,
    subst: &FxHashMap<LexSymbol, IndexId>,
) -> Result<IndexId, IndexArithmeticError> {
    match types.get_index(idx).clone() {
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => Ok(idx),
        IndexExpr::Param(sym) => Ok(subst.get(&sym).copied().unwrap_or(idx)),
        IndexExpr::Affine { base, offset } => {
            let new_base = substitute_index_expr(types, base, subst)?;
            add_index_constant(types, new_base, offset)
        }
        IndexExpr::Divide { numerator, divisor } => {
            let new_num = substitute_index_expr(types, numerator, subst)?;
            divide_index_exact(types, new_num, divisor)
        }
        IndexExpr::Add { lhs, rhs } => {
            let new_lhs = substitute_index_expr(types, lhs, subst)?;
            let new_rhs = substitute_index_expr(types, rhs, subst)?;
            add_index_terms(types, new_lhs, new_rhs)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let new_lhs = substitute_index_expr(types, lhs, subst)?;
            let new_rhs = substitute_index_expr(types, rhs, subst)?;
            subtract_index_terms(types, new_lhs, new_rhs)
        }
        IndexExpr::Scale { base, factor } => {
            let new_base = substitute_index_expr(types, base, subst)?;
            scale_index(types, new_base, factor)
        }
        IndexExpr::Tuple(items) => {
            let mut next = Vec::with_capacity(items.len());
            for item in items {
                next.push(substitute_index_expr(types, item, subst)?);
            }
            Ok(types.intern_index(IndexExpr::Tuple(next)))
        }
    }
}

fn format_index_expr(types: &TypeTable, idx: IndexId, interner: &Interner) -> String {
    match types.get_index(idx) {
        IndexExpr::Literal(v) => v.to_string(),
        IndexExpr::Param(sym) => interner.resolve(*sym).to_owned(),
        IndexExpr::Affine { base, offset } => {
            let b = format_index_expr(types, *base, interner);
            if *offset >= 0 {
                format!("({b} + {offset})")
            } else {
                format!("({b} - {})", offset.unsigned_abs())
            }
        }
        IndexExpr::Divide { numerator, divisor } => {
            format!(
                "({} / {divisor})",
                format_index_expr(types, *numerator, interner)
            )
        }
        IndexExpr::Add { lhs, rhs } => format!(
            "({} + {})",
            format_index_expr(types, *lhs, interner),
            format_index_expr(types, *rhs, interner)
        ),
        IndexExpr::Subtract { lhs, rhs } => format!(
            "({} - {})",
            format_index_expr(types, *lhs, interner),
            format_index_expr(types, *rhs, interner)
        ),
        IndexExpr::Scale { base, factor } => {
            format!("({factor} * {})", format_index_expr(types, *base, interner))
        }
        IndexExpr::Tuple(items) => {
            let rendered: Vec<String> = items
                .iter()
                .map(|item| format_index_expr(types, *item, interner))
                .collect();
            format!("[{}]", rendered.join(", "))
        }
        IndexExpr::Runtime(_) => "<runtime>".to_owned(),
        IndexExpr::LengthRange { .. } => "<range>".to_owned(),
        IndexExpr::Infer(_) => "_".to_owned(),
        IndexExpr::Unspecified => "*".to_owned(),
    }
}

fn evaluate_index_dimension_with_subst(
    id: IndexId,
    types: &TypeTable,
    subst: &FxHashMap<LexSymbol, IndexId>,
) -> Result<Option<u64>, IndexArithmeticError> {
    match types.get_index(id) {
        IndexExpr::Literal(value) => Ok(Some(*value)),
        IndexExpr::Param(sym) => match subst.get(sym) {
            Some(&replacement) => {
                let empty = FxHashMap::default();
                evaluate_index_dimension_with_subst(replacement, types, &empty)
            }
            None => Ok(None),
        },
        IndexExpr::Affine { base, offset } => {
            let Some(base) = evaluate_index_dimension_with_subst(*base, types, subst)? else {
                return Ok(None);
            };
            let value = i128::from(base)
                .checked_add(*offset)
                .ok_or(IndexArithmeticError::Overflow)?;
            if value < 0 {
                return Err(IndexArithmeticError::Negative);
            }
            Ok(Some(
                u64::try_from(value).map_err(|_| IndexArithmeticError::Overflow)?,
            ))
        }
        IndexExpr::Divide { numerator, divisor } => {
            if *divisor == 0 {
                return Err(IndexArithmeticError::DivideByZero);
            }
            let Some(numerator) = evaluate_index_dimension_with_subst(*numerator, types, subst)?
            else {
                return Ok(None);
            };
            if numerator % *divisor != 0 {
                return Err(IndexArithmeticError::NonIntegral);
            }
            Ok(Some(numerator / *divisor))
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = evaluate_index_dimension_with_subst(*lhs, types, subst)?;
            let rhs = evaluate_index_dimension_with_subst(*rhs, types, subst)?;
            let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
                return Ok(None);
            };
            lhs.checked_add(rhs)
                .ok_or(IndexArithmeticError::Overflow)
                .map(Some)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = evaluate_index_dimension_with_subst(*lhs, types, subst)?;
            let rhs = evaluate_index_dimension_with_subst(*rhs, types, subst)?;
            let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
                return Ok(None);
            };
            lhs.checked_sub(rhs)
                .ok_or(IndexArithmeticError::Negative)
                .map(Some)
        }
        IndexExpr::Scale { base, factor } => {
            let Some(base) = evaluate_index_dimension_with_subst(*base, types, subst)? else {
                return Ok(None);
            };
            base.checked_mul(*factor)
                .ok_or(IndexArithmeticError::Overflow)
                .map(Some)
        }
        IndexExpr::Runtime(_) | IndexExpr::LengthRange { .. } | IndexExpr::Infer(_) => Ok(None),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified => Err(IndexArithmeticError::NotScalar),
    }
}

fn index_expr_references_subst(
    id: IndexId,
    types: &TypeTable,
    subst: &FxHashMap<LexSymbol, IndexId>,
) -> bool {
    match types.get_index(id) {
        IndexExpr::Param(sym) => subst.contains_key(sym),
        IndexExpr::Affine { base, .. }
        | IndexExpr::Divide {
            numerator: base, ..
        }
        | IndexExpr::Scale { base, .. } => index_expr_references_subst(*base, types, subst),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_expr_references_subst(*lhs, types, subst)
                || index_expr_references_subst(*rhs, types, subst)
        }
        IndexExpr::Tuple(items) => items
            .iter()
            .any(|item| index_expr_references_subst(*item, types, subst)),
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => false,
    }
}

impl TypeTable {
    /// Evaluate a static space relation; `None` means it cannot be proven within the budget.
    #[must_use]
    pub fn space_ref_relation(
        &self,
        left: &SpaceRef,
        right: &SpaceRef,
        relation: SpaceRelation,
    ) -> Option<bool> {
        if relation == SpaceRelation::SubsetEq {
            return self.space_ref_subset(left, right);
        }
        if relation == SpaceRelation::SupersetEq {
            return self.space_ref_subset(right, left);
        }
        let ab = self.space_ref_subset(left, right);
        let ba = self.space_ref_subset(right, left);
        match relation {
            SpaceRelation::SubsetEq => ab,
            SpaceRelation::SupersetEq => ba,
            SpaceRelation::Equal => match (ab, ba) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            SpaceRelation::NotEqual => match (ab, ba) {
                (Some(false), _) | (_, Some(false)) => Some(true),
                (Some(true), Some(true)) => Some(false),
                _ => None,
            },
            SpaceRelation::Subset => match (ab, ba) {
                (Some(false), _) | (_, Some(true)) => Some(false),
                (Some(true), Some(false)) => Some(true),
                _ => None,
            },
            SpaceRelation::Superset => match (ab, ba) {
                (_, Some(false)) | (Some(true), _) => Some(false),
                (Some(false), Some(true)) => Some(true),
                _ => None,
            },
        }
    }

    /// Prove whether every member of `source` is also a member of `destination`.
    /// Unknown or incompatible domains return `None` rather than granting containment.
    #[must_use]
    pub fn space_ref_subset(&self, source: &SpaceRef, destination: &SpaceRef) -> Option<bool> {
        if self.space_refs_equal(source, destination) {
            return Some(true);
        }
        if let (SpaceRef::Apply { span: a_span, .. }, SpaceRef::Apply { span: b_span, .. }) =
            (source, destination)
        {
            return match self.space_application_compatibility(*a_span, *b_span) {
                SpaceFamilyCompatibility::Equivalent => Some(true),
                SpaceFamilyCompatibility::Incompatible => Some(false),
                SpaceFamilyCompatibility::Unknown => None,
            };
        }
        if source.has_application() || destination.has_application() {
            return None;
        }
        if let (Some((sl, sr)), Some((dl, dr))) = (
            self.direct_relation_endpoints(source),
            self.direct_relation_endpoints(destination),
        ) {
            if self.is_relation_ref(sl)
                || self.is_relation_ref(sr)
                || self.is_relation_ref(dl)
                || self.is_relation_ref(dr)
            {
                return None;
            }
            return match (
                self.space_ref_relation(sl, dl, SpaceRelation::Equal),
                self.space_ref_relation(sr, dr, SpaceRelation::Equal),
            ) {
                (Some(true), Some(true)) => Some(true),
                _ => None,
            };
        }
        if !self.space_ref_refinements_known(source)
            || !self.space_ref_refinements_known(destination)
        {
            return None;
        }
        let source = self.resolve_space_ref_domain_readonly(source).ok()??;
        let destination = self.resolve_space_ref_domain_readonly(destination).ok()??;
        let difference = source
            .set_operation(&destination, radix_syntax::SpaceBinOp::Difference, self)
            .ok()?;
        if matches!(
            destination.predicate,
            SpacePredicateExpr::Value(SpaceAxisValue::Bool(true))
        ) || matches!(
            source.predicate,
            SpacePredicateExpr::Value(SpaceAxisValue::Bool(false))
        ) || predicate_has_conjunct(&source.predicate, &destination.predicate)
        {
            return Some(true);
        }
        match difference.metrics(self).ok()?.cardinality {
            SpaceCardinality::Exact(count) => Some(count == SpaceCount::ZERO),
            SpaceCardinality::Unknown { .. } => None,
        }
    }

    /// Return whether `source` and `destination` refer to compatible space origins
    /// (same axis structure, origins, types, domains, and method bindings).
    #[must_use]
    pub fn space_refs_compatible(&self, source: &SpaceRef, destination: &SpaceRef) -> bool {
        if let (SpaceRef::Apply { span: a_span, .. }, SpaceRef::Apply { span: b_span, .. }) =
            (source, destination)
        {
            return self.space_application_compatibility(*a_span, *b_span)
                == SpaceFamilyCompatibility::Equivalent;
        }
        if source.has_application() || destination.has_application() {
            return false;
        }
        if self.space_refs_equal(source, destination) {
            return true;
        }
        if !self.space_ref_refinements_known(source)
            || !self.space_ref_refinements_known(destination)
        {
            return false;
        }
        let (Ok(Some(source)), Ok(Some(destination))) = (
            self.resolve_space_ref_domain_readonly(source),
            self.resolve_space_ref_domain_readonly(destination),
        ) else {
            return false;
        };
        source
            .set_operation(&destination, radix_syntax::SpaceBinOp::Intersection, self)
            .is_ok()
    }

    /// Return whether the intersection of compatible `source` and `destination`
    /// spaces is provably empty (`Some(true)`), provably nonempty (`Some(false)`),
    /// or unknown/incompatible (`None`).
    #[must_use]
    pub fn space_ref_intersection_empty(
        &self,
        source: &SpaceRef,
        destination: &SpaceRef,
    ) -> Option<bool> {
        if !self.space_ref_refinements_known(source)
            || !self.space_ref_refinements_known(destination)
        {
            return None;
        }
        let source = self.resolve_space_ref_domain_readonly(source).ok()??;
        let destination = self.resolve_space_ref_domain_readonly(destination).ok()??;
        let intersection = source
            .set_operation(&destination, radix_syntax::SpaceBinOp::Intersection, self)
            .ok()?;
        if matches!(
            intersection.predicate,
            SpacePredicateExpr::Value(SpaceAxisValue::Bool(false))
        ) {
            return Some(true);
        }
        match intersection.metrics(self).ok()?.cardinality {
            SpaceCardinality::Exact(count) => Some(count == SpaceCount::ZERO),
            SpaceCardinality::Unknown { .. } => None,
        }
    }

    /// Classify an individual point store from `source` into `destination` under
    /// Ruling 4 without altering the type-only [`Self::space_ref_subset`] relation.
    ///
    /// A failed global containment proof (`None` from `space_ref_subset`) never
    /// proves an individual value invalid: compatible origins with unknown
    /// membership return [`PointStoreCompatibility::UnresolvedCompatible`].
    #[must_use]
    pub fn classify_point_store(
        &self,
        source: &SpaceRef,
        destination: &SpaceRef,
    ) -> PointStoreCompatibility {
        let subset = self.space_ref_subset(source, destination);
        if subset == Some(true) {
            return PointStoreCompatibility::ProvenFit;
        }
        if !self.space_refs_compatible(source, destination) {
            return PointStoreCompatibility::Incompatible;
        }
        if subset == Some(false)
            && self.space_ref_intersection_empty(source, destination) == Some(true)
        {
            return PointStoreCompatibility::ProvenViolation;
        }
        PointStoreCompatibility::UnresolvedCompatible
    }

    /// Prove that every key in `key_domain` can be safely interpreted in `field_domain`.
    ///
    /// Unlike general `point` stores (Ruling 4), field indexing requires a proven
    /// subset relation (`key_domain ⊆ field_domain`). Equal-sized unrelated spaces
    /// return [`FieldTranslateError::IncompatibleDomain`], and compatible origins
    /// without a containment proof return [`FieldTranslateError::UnprovedTransport`].
    ///
    /// # Errors
    /// Returns [`FieldTranslateError::IncompatibleDomain`] or
    /// [`FieldTranslateError::UnprovedTransport`] when containment is not proven.
    pub fn prove_field_key_domain(
        &self,
        key_domain: &SpaceRef,
        field_domain: &SpaceRef,
    ) -> Result<(), FieldTranslateError> {
        if self.space_ref_subset(key_domain, field_domain) == Some(true) {
            return Ok(());
        }
        if self.space_refs_compatible(key_domain, field_domain) {
            Err(FieldTranslateError::UnprovedTransport)
        } else {
            Err(FieldTranslateError::IncompatibleDomain)
        }
    }

    /// Translate typed coordinates belonging to `key_domain` into a physical
    /// [`FieldAddress`] in `field_domain` under `layout`.
    ///
    /// Coordinates are validated against `key_domain` (preserving nested component
    /// domains) and then re-encoded in `field_domain`, never reusing a subset's
    /// local ordinal as a parent offset.
    ///
    /// # Errors
    /// Returns [`FieldTranslateError`] if domain containment is unproved, any nested
    /// coordinate loses or mismatches its domain, membership fails, or decoding fails.
    pub fn translate_field_coords(
        &self,
        key_domain: &SpaceRef,
        coords: &[SpaceAxisValue],
        field_domain: &SpaceRef,
        layout: crate::FieldLayout,
    ) -> Result<FieldAddress, FieldTranslateError> {
        self.prove_field_key_domain(key_domain, field_domain)?;
        let key_spec = self
            .resolve_space_ref_domain_readonly(key_domain)
            .map_err(FieldTranslateError::Specialize)?
            .ok_or(FieldTranslateError::IncompatibleDomain)?;
        let field_spec = self
            .resolve_space_ref_domain_readonly(field_domain)
            .map_err(FieldTranslateError::Specialize)?
            .ok_or(FieldTranslateError::IncompatibleDomain)?;
        let mut visited = FxHashSet::default();
        self.validate_nested_coord_domains(&key_spec, coords, &mut visited)?;
        match key_spec.check_membership_coords(coords, self) {
            Ok(true) => {}
            Ok(false)
            | Err(
                SpaceDecodeError::CoordinateNotInDomain { .. }
                | SpaceDecodeError::RankMismatch { .. }
                | SpaceDecodeError::AxisIndexOutOfRange { .. },
            ) => return Err(FieldTranslateError::InvalidMembership),
            Err(err) => return Err(FieldTranslateError::Decode(err)),
        }
        let field_dense = field_spec
            .encode_coordinates(coords, self)
            .map_err(|err| match err {
                SpaceDecodeError::CoordinateNotInDomain { .. }
                | SpaceDecodeError::RankMismatch { .. }
                | SpaceDecodeError::AxisIndexOutOfRange { .. } => {
                    FieldTranslateError::InvalidMembership
                }
                other => FieldTranslateError::Decode(other),
            })?;
        let Some(field_ordinal) = field_spec
            .dense_position_to_member_ordinal(field_dense, self)
            .map_err(FieldTranslateError::Decode)?
        else {
            return Err(FieldTranslateError::InvalidMembership);
        };
        match layout {
            crate::FieldLayout::Compact => Ok(FieldAddress::CompactOrdinal(field_ordinal)),
            crate::FieldLayout::Masked => {
                let axis_indices = field_spec
                    .decode_dense_indices(field_dense, self)
                    .map_err(FieldTranslateError::Decode)?;
                Ok(FieldAddress::MaskedPosition {
                    dense_position: field_dense,
                    axis_indices,
                })
            }
        }
    }

    /// Translate a compact local ordinal in `key_domain` into a physical
    /// [`FieldAddress`] in `field_domain` under `layout`.
    ///
    /// Decodes `key_ordinal` in `key_domain` first and then re-encodes the resulting
    /// coordinates in `field_domain`. For a filtered subset `Sub ⊆ Parent`, local
    /// ordinal `1` (e.g. `id = 30` when `20` is excluded) translates to parent
    /// position `2`, never parent slot `1`.
    ///
    /// # Errors
    /// Returns [`FieldTranslateError`] if domain containment is unproved, decoding
    /// fails, or membership fails.
    pub fn translate_field_key_ordinal(
        &self,
        key_domain: &SpaceRef,
        key_ordinal: MemberOrdinal,
        field_domain: &SpaceRef,
        layout: crate::FieldLayout,
    ) -> Result<FieldAddress, FieldTranslateError> {
        self.prove_field_key_domain(key_domain, field_domain)?;
        let key_spec = self
            .resolve_space_ref_domain_readonly(key_domain)
            .map_err(FieldTranslateError::Specialize)?
            .ok_or(FieldTranslateError::IncompatibleDomain)?;
        let key_dense = key_spec
            .member_ordinal_to_dense_position(key_ordinal, self)
            .map_err(|err| match err {
                SpaceDecodeError::MemberOrdinalOutOfRange { .. } => {
                    FieldTranslateError::InvalidMembership
                }
                other => FieldTranslateError::Decode(other),
            })?;
        let key_point = key_spec
            .decode_dense_position(key_dense, self)
            .map_err(FieldTranslateError::Decode)?;
        if !key_point.is_member {
            return Err(FieldTranslateError::InvalidMembership);
        }
        self.translate_field_coords(key_domain, &key_point.coordinates, field_domain, layout)
    }

    fn validate_nested_coord_domains(
        &self,
        spec: &SpaceDomainSpec,
        coords: &[SpaceAxisValue],
        visited: &mut FxHashSet<SpaceRef>,
    ) -> Result<(), FieldTranslateError> {
        if coords.len() != spec.axes.len() {
            return Err(FieldTranslateError::InvalidMembership);
        }
        for (axis, coord) in spec.axes.iter().zip(coords.iter()) {
            let SpaceAxisDomain::Space(source_ref) = &axis.domain else {
                continue;
            };
            let SpaceAxisValue::Point(point) = coord else {
                return Err(FieldTranslateError::InvalidMembership);
            };
            let declared_space = axis_ty_space_ref(axis.ty, self);
            let expected_dest = declared_space.as_ref().unwrap_or(source_ref);
            let compatible = self.space_refs_equal(&point.space, expected_dest)
                || self.space_refs_equal(&point.space, source_ref)
                || (declared_space.is_some()
                    && self.space_ref_subset(&point.space, expected_dest) == Some(true));
            if !compatible {
                return Err(FieldTranslateError::NestedDomainMismatch {
                    axis_order: axis.order,
                });
            }
            if visited.len() >= MAX_NESTED_SPACE_DEPTH || !visited.insert(point.space.clone()) {
                return Err(FieldTranslateError::Decode(
                    SpaceDecodeError::UnsupportedNestedDomain,
                ));
            }
            let nested_res = (|| {
                let point_spec = self
                    .resolve_space_ref_domain_readonly(&point.space)
                    .map_err(FieldTranslateError::Specialize)?
                    .ok_or(FieldTranslateError::IncompatibleDomain)?;
                self.validate_nested_coord_domains(&point_spec, &point.coordinates, visited)?;
                if !self.space_refs_equal(&point.space, source_ref) {
                    match point_spec.check_membership_coords(&point.coordinates, self) {
                        Ok(true) => {}
                        Ok(false)
                        | Err(
                            SpaceDecodeError::CoordinateNotInDomain { .. }
                            | SpaceDecodeError::RankMismatch { .. }
                            | SpaceDecodeError::AxisIndexOutOfRange { .. },
                        ) => return Err(FieldTranslateError::InvalidMembership),
                        Err(err) => return Err(FieldTranslateError::Decode(err)),
                    }
                }
                Ok(())
            })();
            visited.remove(&point.space);
            nested_res?;
        }
        Ok(())
    }

    /// Statically test whether a point from a compatible origin with known
    /// coordinate subset `coords` belongs to `destination`.
    ///
    /// Returns `Some(true)` when membership is proven, `Some(false)` when a
    /// coordinate violates an axis domain or the membership predicate evaluates
    /// to `false`, and `None` when membership remains unresolved.
    #[must_use]
    pub fn check_space_point_membership_static(
        &self,
        destination: &SpaceRef,
        coords: &[Option<SpaceAxisValue>],
    ) -> Option<bool> {
        if !self.space_ref_refinements_known(destination) {
            return None;
        }
        let dest = self.resolve_space_ref_domain_readonly(destination).ok()??;
        if coords.len() != dest.axes.len() {
            return None;
        }
        let mut all_known_in_domain = true;
        for (axis, coord) in dest.axes.iter().zip(coords) {
            let Some(val) = coord else {
                continue;
            };
            match axis.domain.contains_value_static(val, Some(self)) {
                Ok(Some(false)) => return Some(false),
                Ok(Some(true)) => {}
                Ok(None) | Err(_) => all_known_in_domain = false,
            }
        }
        match dest.predicate.eval_partial(coords, Some(self)) {
            Some(false) => Some(false),
            Some(true) if all_known_in_domain => Some(true),
            Some(true) | None => None,
        }
    }

    fn space_ref_refinements_known(&self, space: &SpaceRef) -> bool {
        match space {
            SpaceRef::Named(_) => true,
            SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => false,
            SpaceRef::Specialize { base, .. } => self.space_ref_refinements_known(base),
            SpaceRef::Refine { base, span } => {
                self.space_refinement(*span).is_some() && self.space_ref_refinements_known(base)
            }
            SpaceRef::Mapping {
                domain: left,
                codomain: right,
            }
            | SpaceRef::Binary { left, right, .. }
            | SpaceRef::Relation { left, right } => {
                self.space_ref_refinements_known(left) && self.space_ref_refinements_known(right)
            }
        }
    }

    /// Register checked declaration-ordered axis domains for `space_def_id`.
    pub fn register_space_domain(&mut self, space_def_id: DefId, spec: SpaceDomainSpec) {
        for axis in &spec.axes {
            if let SpaceAxisDomain::Space(source) = &axis.domain {
                collect_space_refinement_spans(source, &mut self.reserved_space_refinements);
            }
        }
        self.space_domains.insert(space_def_id, spec);
        self.invalidate_assignability_memo();
    }

    /// Remove a checked domain, invalidating cached directional type relations.
    pub fn remove_space_domain(&mut self, space_def_id: DefId) -> Option<SpaceDomainSpec> {
        let removed = self.space_domains.remove(&space_def_id);
        self.invalidate_assignability_memo();
        removed
    }

    /// Copy transient checked space facts from another type table sharing the same arena IDs.
    pub fn copy_space_metadata_from(&mut self, other: &Self) {
        self.space_domains.clone_from(&other.space_domains);
        self.space_mappings.clone_from(&other.space_mappings);
        self.space_relations.clone_from(&other.space_relations);
        self.space_binders.clone_from(&other.space_binders);
        self.space_binder_exprs
            .clone_from(&other.space_binder_exprs);
        self.space_families.clone_from(&other.space_families);
        self.space_dependent_domains
            .clone_from(&other.space_dependent_domains);
        self.space_method_bodies
            .clone_from(&other.space_method_bodies);
        self.space_applications
            .clone_from(&other.space_applications);
        self.space_refinements.clone_from(&other.space_refinements);
        self.imported_space_refinements
            .clone_from(&other.imported_space_refinements);
        self.reserved_space_refinements
            .extend(other.reserved_space_refinements.iter().copied());
        self.next_imported_space_refinement = self
            .next_imported_space_refinement
            .zip(other.next_imported_space_refinement)
            .map(|(left, right)| left.min(right));
        self.invalidate_assignability_memo();
    }

    /// Rehome interner-local symbols in checked space facts while keeping arena IDs unchanged.
    /// The caller must also remap symbols in the matching type and index arenas.
    pub fn remap_space_metadata_symbols(&mut self, mut remap: impl FnMut(LexSymbol) -> LexSymbol) {
        fn value(value: &mut SpaceAxisValue, remap: &mut impl FnMut(LexSymbol) -> LexSymbol) {
            match value {
                SpaceAxisValue::Text(symbol) => *symbol = remap(*symbol),
                SpaceAxisValue::Point(point) => {
                    for coord in &mut point.coordinates {
                        value_inner(coord, remap);
                    }
                }
                _ => {}
            }
        }
        fn value_inner(value: &mut SpaceAxisValue, remap: &mut impl FnMut(LexSymbol) -> LexSymbol) {
            match value {
                SpaceAxisValue::Text(symbol) => *symbol = remap(*symbol),
                SpaceAxisValue::Point(point) => {
                    for coord in &mut point.coordinates {
                        value_inner(coord, remap);
                    }
                }
                _ => {}
            }
        }
        fn predicate(
            expr: &mut SpacePredicateExpr,
            remap: &mut impl FnMut(LexSymbol) -> LexSymbol,
        ) {
            match expr {
                SpacePredicateExpr::Value(v) => value(v, remap),
                SpacePredicateExpr::Axis(_) => {}
                SpacePredicateExpr::Projection { steps, .. } => {
                    for step in steps {
                        match step {
                            SpacePredicateProjectionStep::Axis { name, .. }
                            | SpacePredicateProjectionStep::Method { name, .. } => {
                                *name = remap(*name);
                            }
                        }
                    }
                }
                SpacePredicateExpr::Unary { operand, .. } => predicate(operand, remap),
                SpacePredicateExpr::Binary { lhs, rhs, .. } => {
                    predicate(lhs, remap);
                    predicate(rhs, remap);
                }
                SpacePredicateExpr::InRange {
                    value, start, end, ..
                } => {
                    predicate(value, remap);
                    predicate(start, remap);
                    predicate(end, remap);
                }
                SpacePredicateExpr::InList {
                    value, elements, ..
                } => {
                    predicate(value, remap);
                    for element in elements {
                        predicate(element, remap);
                    }
                }
            }
        }
        fn bound_expr(
            expr: &mut crate::space_dependent::SpaceBoundExpr,
            remap: &mut impl FnMut(LexSymbol) -> LexSymbol,
        ) {
            use crate::space_dependent::SpaceBoundExpr;
            match expr {
                SpaceBoundExpr::Value(v) => value(v, remap),
                SpaceBoundExpr::Binder(_) => {}
                SpaceBoundExpr::Projection { steps, .. } => {
                    for step in steps {
                        match step {
                            SpacePredicateProjectionStep::Axis { name, .. }
                            | SpacePredicateProjectionStep::Method { name, .. } => {
                                *name = remap(*name);
                            }
                        }
                    }
                }
                SpaceBoundExpr::Unary { operand, .. } => bound_expr(operand, remap),
                SpaceBoundExpr::Binary { lhs, rhs, .. } => {
                    bound_expr(lhs, remap);
                    bound_expr(rhs, remap);
                }
                SpaceBoundExpr::InRange {
                    value, start, end, ..
                } => {
                    bound_expr(value, remap);
                    bound_expr(start, remap);
                    bound_expr(end, remap);
                }
                SpaceBoundExpr::InList {
                    value, elements, ..
                } => {
                    bound_expr(value, remap);
                    for element in elements {
                        bound_expr(element, remap);
                    }
                }
            }
        }
        fn domain_spec(
            domain: &mut SpaceDomainSpec,
            remap: &mut impl FnMut(LexSymbol) -> LexSymbol,
        ) {
            for name in &mut domain.type_param_names {
                *name = remap(*name);
            }
            for axis in &mut domain.axes {
                axis.name = remap(axis.name);
                match &mut axis.domain {
                    SpaceAxisDomain::Values(values) => {
                        for v in values {
                            value(v, remap);
                        }
                    }
                    SpaceAxisDomain::IntRange { start, end, .. } => {
                        value(start, remap);
                        value(end, remap);
                    }
                    SpaceAxisDomain::Space(_) => {}
                }
            }
            for method in &mut domain.methods {
                method.name = remap(method.name);
                for (name, _) in &mut method.size_bindings {
                    *name = remap(*name);
                }
            }
            predicate(&mut domain.predicate, remap);
        }
        fn dependent_spec(
            dep: &mut crate::space_dependent::DependentSpaceSpec,
            remap: &mut impl FnMut(LexSymbol) -> LexSymbol,
        ) {
            use crate::space_dependent::DependentAxisDomain;
            for name in &mut dep.type_param_names {
                *name = remap(*name);
            }
            for axis in &mut dep.axes {
                axis.name = remap(axis.name);
                match &mut axis.domain {
                    DependentAxisDomain::Values(values) => {
                        for expr in values {
                            bound_expr(expr, remap);
                        }
                    }
                    DependentAxisDomain::IntRange { start, end, .. } => {
                        bound_expr(start, remap);
                        bound_expr(end, remap);
                    }
                    DependentAxisDomain::Space(_) => {}
                }
            }
            bound_expr(&mut dep.predicate, remap);
        }
        fn binder_spec(
            binder: &mut SpaceBinderSpec,
            remap: &mut impl FnMut(LexSymbol) -> LexSymbol,
        ) {
            binder.binder_name = remap(binder.binder_name);
            match binder.body_fiber.as_mut() {
                Some(SpaceBinderFiber::ConstantDomain { domain, .. }) => {
                    domain_spec(domain, remap);
                }
                Some(SpaceBinderFiber::Family {
                    dependent_domain: Some(dep),
                    ..
                }) => {
                    dependent_spec(dep, remap);
                }
                _ => {}
            }
        }
        for domain in self.space_domains.values_mut() {
            domain_spec(domain, &mut remap);
        }
        for mapping in self.space_mappings.values_mut() {
            for name in &mut mapping.type_param_names {
                *name = remap(*name);
            }
        }
        for binder in self.space_binders.values_mut() {
            binder_spec(binder, &mut remap);
        }
        for binder in self.space_binder_exprs.values_mut() {
            binder_spec(binder, &mut remap);
        }
        for family in self.space_families.values_mut() {
            for param in &mut family.params {
                param.name = remap(param.name);
            }
            for param in &mut family.value_params {
                param.name = remap(param.name);
            }
            if let Some(domain) = &mut family.constant_domain {
                domain_spec(domain, &mut remap);
            }
            if let Some(dep) = &mut family.dependent_domain {
                dependent_spec(dep, &mut remap);
            }
        }
        for dep in self.space_dependent_domains.values_mut() {
            dependent_spec(dep, &mut remap);
        }
        for body in self.space_method_bodies.values_mut() {
            predicate(body, &mut remap);
        }
        for witness in self.space_applications.values_mut() {
            if let Some(domain) = &mut witness.constant_domain {
                domain_spec(domain, &mut remap);
            }
        }
        for refinement in self.space_refinements.values_mut() {
            predicate(refinement, &mut remap);
        }
        if !self.imported_space_refinements.is_empty() {
            let old = std::mem::take(&mut self.imported_space_refinements);
            self.imported_space_refinements = old
                .into_iter()
                .map(|(mut key, span)| {
                    predicate(&mut key.predicate, &mut remap);
                    (key, span)
                })
                .collect();
        }
        self.invalidate_assignability_memo();
    }

    /// Whether the table carries checked space facts omitted from portable snapshots.
    #[must_use]
    pub fn has_space_metadata(&self) -> bool {
        !self.space_domains.is_empty()
            || !self.space_mappings.is_empty()
            || !self.space_relations.is_empty()
            || !self.space_binders.is_empty()
            || !self.space_binder_exprs.is_empty()
            || !self.space_families.is_empty()
            || !self.space_dependent_domains.is_empty()
            || !self.space_method_bodies.is_empty()
            || !self.space_applications.is_empty()
            || !self.space_refinements.is_empty()
    }

    /// Register checked signature and equivalence metadata for a space family or partial alias.
    pub fn register_space_family(&mut self, id: DefId, spec: SpaceFamilySpec) {
        self.space_families.insert(id, spec);
        self.invalidate_equals_memo();
        self.invalidate_assignability_memo();
    }

    /// Remove checked signature and equivalence metadata for a space family or partial alias.
    pub fn remove_space_family(&mut self, id: DefId) -> Option<SpaceFamilySpec> {
        let removed = self.space_families.remove(&id);
        self.invalidate_equals_memo();
        self.invalidate_assignability_memo();
        removed
    }

    /// Register a checked dependent sum or product binder declaration (`#4425`).
    pub fn register_space_binder(&mut self, id: DefId, spec: SpaceBinderSpec) {
        collect_space_refinement_spans(&spec.domain, &mut self.reserved_space_refinements);
        collect_space_refinement_spans(&spec.body, &mut self.reserved_space_refinements);
        self.space_binders.insert(id, spec);
        self.invalidate_equals_memo();
        self.invalidate_assignability_memo();
    }

    /// Look up a declared dependent sum or product binder descriptor.
    #[must_use]
    pub fn space_binder(&self, id: DefId) -> Option<&SpaceBinderSpec> {
        self.space_binders.get(&id)
    }

    /// Remove a declared dependent sum or product binder descriptor.
    pub fn remove_space_binder(&mut self, id: DefId) -> Option<SpaceBinderSpec> {
        let removed = self.space_binders.remove(&id);
        self.invalidate_equals_memo();
        self.invalidate_assignability_memo();
        removed
    }

    /// Register an inline dependent binder anchor keyed by source span `(start, end)`.
    pub fn register_space_binder_expr(&mut self, span: (u32, u32), spec: SpaceBinderSpec) {
        self.has_family_applications = true;
        collect_space_refinement_spans(&spec.domain, &mut self.reserved_space_refinements);
        collect_space_refinement_spans(&spec.body, &mut self.reserved_space_refinements);
        self.space_binder_exprs.insert(span, spec);
        self.invalidate_equals_memo();
        self.invalidate_assignability_memo();
    }

    /// Look up an inline dependent binder descriptor by source span.
    #[must_use]
    pub fn space_binder_expr(&self, span: (u32, u32)) -> Option<&SpaceBinderSpec> {
        self.space_binder_exprs.get(&span)
    }

    /// Resolve a [`SpaceRef`] to its registered [`SpaceBinderSpec`], if it directly
    /// denotes a dependent sum or product binder.
    #[must_use]
    pub fn resolve_space_binder_spec(&self, space: &SpaceRef) -> Option<&SpaceBinderSpec> {
        match space {
            SpaceRef::Named(id) => self.space_binders.get(id),
            SpaceRef::Binder { span, .. } => self.space_binder_exprs.get(span),
            _ => None,
        }
    }

    /// Whether a reference directly denotes a declared or inline dependent binder.
    #[must_use]
    pub fn is_binder_ref(&self, space: &SpaceRef) -> bool {
        self.resolve_space_binder_spec(space).is_some() || matches!(space, SpaceRef::Binder { .. })
    }

    /// Whether a reference directly denotes a dependent sum (`∑`) binder.
    #[must_use]
    pub fn is_dependent_sum_ref(&self, space: &SpaceRef) -> bool {
        self.resolve_space_binder_spec(space)
            .is_some_and(|spec| spec.op == radix_syntax::SpaceBinderOp::Sum)
    }

    /// Return `[base_point_ty, member_point_ty]` for a tagged dependent sum (`∑`)
    /// point when both constituent point types are already interned in this table.
    #[must_use]
    pub fn dependent_sum_point_fields(&self, space: &SpaceRef) -> Option<[TypeId; 2]> {
        let spec = self.resolve_space_binder_spec(space)?;
        let member_space = spec.sum_point_member_space()?;
        let base_ty = self.find_equal(&Type::Point(spec.domain.clone()))?;
        let member_ty = self.find_equal(&Type::Point(member_space.clone()))?;
        Some([base_ty, member_ty])
    }

    /// Look up checked metadata for a space family or partial alias.
    #[must_use]
    pub fn space_family(&self, id: DefId) -> Option<&SpaceFamilySpec> {
        self.space_families.get(&id)
    }

    /// Register a normalized dependent body for a non-family space whose later axes
    /// depend on strictly earlier axes (`#4421`).
    pub fn register_space_dependent_domain(
        &mut self,
        id: DefId,
        spec: crate::space_dependent::DependentSpaceSpec,
    ) {
        self.space_dependent_domains.insert(id, spec);
    }

    /// Look up a normalized dependent body for a non-family space declaration.
    #[must_use]
    pub fn space_dependent_domain(
        &self,
        id: DefId,
    ) -> Option<&crate::space_dependent::DependentSpaceSpec> {
        self.space_dependent_domains.get(&id)
    }

    /// Register the normalized pure body of a validated zero-argument `spatium` method
    /// so dependent bounds referencing `p.method()` can evaluate deterministically (`#4421`).
    pub fn register_space_method_body(
        &mut self,
        space_def_id: DefId,
        method_order: u32,
        body: SpacePredicateExpr,
    ) {
        self.space_method_bodies
            .insert((space_def_id, method_order), body);
    }

    /// Look up the normalized pure body of a validated zero-argument `spatium` method.
    #[must_use]
    pub fn space_method_body(
        &self,
        space_def_id: DefId,
        method_order: u32,
    ) -> Option<&SpacePredicateExpr> {
        self.space_method_bodies.get(&(space_def_id, method_order))
    }

    /// Register scoped witness evidence for a [`SpaceRef::Apply`] source anchor.
    pub fn register_space_application(
        &mut self,
        span: (u32, u32),
        witness: SpaceApplicationWitness,
    ) {
        self.has_family_applications = true;
        self.space_applications.insert(span, witness);
        self.invalidate_equals_memo();
        self.invalidate_assignability_memo();
    }

    /// Look up scoped witness evidence for a [`SpaceRef::Apply`] source anchor.
    #[must_use]
    pub fn space_application(&self, span: (u32, u32)) -> Option<&SpaceApplicationWitness> {
        self.space_applications.get(&span)
    }

    /// Iterate registered scoped witness applications in this table.
    pub fn space_applications(
        &self,
    ) -> impl Iterator<Item = ((u32, u32), &SpaceApplicationWitness)> {
        self.space_applications
            .iter()
            .map(|(&span, witness)| (span, witness))
    }

    /// Evaluate compatibility between two [`SpaceRef::Apply`] witnesses under Revised Ruling 8.
    ///
    /// Equal cardinality alone never yields [`SpaceFamilyCompatibility::Equivalent`], and
    /// unregistered or distinct-witness value-dependent applications return
    /// [`SpaceFamilyCompatibility::Unknown`].
    #[must_use]
    pub fn space_application_compatibility(
        &self,
        a_span: (u32, u32),
        b_span: (u32, u32),
    ) -> SpaceFamilyCompatibility {
        let (Some(wa), Some(wb)) = (
            self.space_applications.get(&a_span),
            self.space_applications.get(&b_span),
        ) else {
            return SpaceFamilyCompatibility::Unknown;
        };

        if wa.root_def_id == wb.root_def_id {
            let generic_equal = wa.generic_args.len() == wb.generic_args.len()
                && wa
                    .generic_args
                    .iter()
                    .zip(wb.generic_args.iter())
                    .all(|(a, b)| self.applied_args_equal(*a, *b));
            if generic_equal {
                if wa.dependent_value_args.is_empty() && wb.dependent_value_args.is_empty() {
                    return SpaceFamilyCompatibility::Equivalent;
                }
                if wa.dependent_value_args == wb.dependent_value_args
                    && wa.value_args.len() == wb.value_args.len()
                    && wa.dependent_value_args.iter().all(|&idx| {
                        wa.value_args
                            .get(idx)
                            .zip(wb.value_args.get(idx))
                            .is_some_and(|(va, vb)| {
                                va.def_id == vb.def_id && self.equals(va.ty, vb.ty)
                            })
                    })
                {
                    return SpaceFamilyCompatibility::Equivalent;
                }
                return SpaceFamilyCompatibility::Unknown;
            }
        }

        if let (Some(da), Some(db)) = (&wa.constant_domain, &wb.constant_domain) {
            return constant_domains_compatibility(da, db, self);
        }

        if wa.root_def_id == wb.root_def_id
            && wa.generic_args.len() == wb.generic_args.len()
            && wa
                .generic_args
                .iter()
                .zip(wb.generic_args.iter())
                .any(|(a, b)| {
                    matches!(
                        (a, b),
                        (AppliedArg::Size(ia), AppliedArg::Size(ib))
                            if matches!(
                                (self.get_index(*ia), self.get_index(*ib)),
                                (IndexExpr::Literal(la), IndexExpr::Literal(lb)) if la != lb
                            )
                    )
                })
        {
            return SpaceFamilyCompatibility::Incompatible;
        }

        SpaceFamilyCompatibility::Unknown
    }
}

fn constant_domains_compatibility(
    a: &SpaceDomainSpec,
    b: &SpaceDomainSpec,
    types: &TypeTable,
) -> SpaceFamilyCompatibility {
    let (Ok(ab), Ok(ba)) = (
        a.set_operation(b, radix_syntax::SpaceBinOp::Difference, types),
        b.set_operation(a, radix_syntax::SpaceBinOp::Difference, types),
    ) else {
        return SpaceFamilyCompatibility::Incompatible;
    };
    let (Ok(ab_metrics), Ok(ba_metrics)) = (ab.metrics(types), ba.metrics(types)) else {
        return SpaceFamilyCompatibility::Unknown;
    };
    match (ab_metrics.cardinality, ba_metrics.cardinality) {
        (SpaceCardinality::Exact(left), SpaceCardinality::Exact(right)) => {
            if left == SpaceCount::ZERO && right == SpaceCount::ZERO {
                SpaceFamilyCompatibility::Equivalent
            } else {
                SpaceFamilyCompatibility::Incompatible
            }
        }
        _ => SpaceFamilyCompatibility::Unknown,
    }
}

impl TypeTable {
    /// Register an ordered relation descriptor without admitting its operations.
    pub fn register_space_relation(&mut self, id: DefId, relation: SpaceRef) {
        collect_space_refinement_spans(&relation, &mut self.reserved_space_refinements);
        self.space_relations.insert(id, relation);
        self.invalidate_assignability_memo();
    }

    /// Look up a declared relation descriptor.
    #[must_use]
    pub fn space_relation(&self, id: DefId) -> Option<&SpaceRef> {
        self.space_relations.get(&id)
    }

    /// Remove an invalid or stale relation descriptor.
    pub fn remove_space_relation(&mut self, id: DefId) -> Option<SpaceRef> {
        let removed = self.space_relations.remove(&id);
        self.invalidate_assignability_memo();
        removed
    }

    /// Whether a reference contains a declared or inline relation domain.
    #[must_use]
    pub fn is_relation_ref(&self, space: &SpaceRef) -> bool {
        match space {
            SpaceRef::Relation { .. } => true,
            SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => false,
            SpaceRef::Named(id) => self.space_relation(*id).is_some(),
            SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
                self.is_relation_ref(base)
            }
            SpaceRef::Mapping { domain, codomain } => {
                self.is_relation_ref(domain) || self.is_relation_ref(codomain)
            }
            SpaceRef::Binary { left, right, .. } => {
                self.is_relation_ref(left) || self.is_relation_ref(right)
            }
        }
    }

    /// Resolve a direct relation reference (following named aliases with cycle
    /// detection) to its borrowed `(left, right)` endpoint references.
    #[must_use]
    pub fn direct_relation_endpoints<'a>(
        &'a self,
        space: &'a SpaceRef,
    ) -> Option<(&'a SpaceRef, &'a SpaceRef)> {
        let mut current = space;
        for _ in 0..128 {
            match current {
                SpaceRef::Relation { left, right } => return Some((left, right)),
                SpaceRef::Named(id) => current = self.space_relation(*id)?,
                SpaceRef::Specialize { .. }
                | SpaceRef::Refine { .. }
                | SpaceRef::Binary { .. }
                | SpaceRef::Mapping { .. }
                | SpaceRef::Apply { .. }
                | SpaceRef::Binder { .. } => return None,
            }
        }
        None
    }

    /// Register checked finite mapping metadata without manufacturing axes.
    pub fn register_space_mapping(&mut self, id: DefId, mapping: SpaceMappingSpec) {
        collect_space_refinement_spans(&mapping.domain, &mut self.reserved_space_refinements);
        collect_space_refinement_spans(&mapping.codomain, &mut self.reserved_space_refinements);
        if let Some(alias) = &mapping.alias {
            collect_space_refinement_spans(alias, &mut self.reserved_space_refinements);
        }
        self.space_mappings.insert(id, mapping);
        self.invalidate_assignability_memo();
    }

    /// Look up checked mapping metadata.
    #[must_use]
    pub fn space_mapping(&self, id: DefId) -> Option<&SpaceMappingSpec> {
        self.space_mappings.get(&id)
    }

    /// Remove checked mapping metadata, invalidating cached directional type relations.
    pub fn remove_space_mapping(&mut self, id: DefId) -> Option<SpaceMappingSpec> {
        let removed = self.space_mappings.remove(&id);
        self.invalidate_assignability_memo();
        removed
    }

    /// Iterate checked domains in this table's identity space.
    pub fn space_domains(&self) -> impl Iterator<Item = (DefId, &SpaceDomainSpec)> {
        self.space_domains.iter().map(|(&id, domain)| (id, domain))
    }

    /// Iterate normalized inline refinements in this table's source-span space.
    pub fn space_refinements(&self) -> impl Iterator<Item = ((u32, u32), &SpacePredicateExpr)> {
        self.space_refinements
            .iter()
            .map(|(&span, predicate)| (span, predicate))
    }

    /// Look up the checked domain specification for `space_def_id`, if registered.
    #[must_use]
    pub fn space_domain(&self, space_def_id: DefId) -> Option<&SpaceDomainSpec> {
        self.space_domains.get(&space_def_id)
    }

    /// Reserve a distinct consumer-local refinement identity, including for unknown predicates.
    /// Point references are indexed when interned and when a snapshot is restored.
    pub fn reserve_imported_space_refinement(&mut self) -> Option<(u32, u32)> {
        while let Some(id) = self.next_imported_space_refinement {
            self.next_imported_space_refinement = id.checked_sub(1);
            let candidate = (id, id);
            if self.reserved_space_refinements.insert(candidate) {
                return Some(candidate);
            }
        }
        None
    }

    /// Look up a previously reserved consumer-local refinement witness for an imported key.
    #[must_use]
    pub fn imported_space_refinement(
        &self,
        key: &ImportedSpaceRefinementKey,
    ) -> Option<(u32, u32)> {
        self.imported_space_refinements.get(key).copied()
    }

    /// Record a consumer-local refinement witness and its normalized predicate for `key`.
    pub fn register_imported_space_refinement(
        &mut self,
        key: ImportedSpaceRefinementKey,
        span: (u32, u32),
        predicate: SpacePredicateExpr,
    ) {
        self.imported_space_refinements.insert(key, span);
        self.register_space_refinement(span, predicate);
    }

    /// Register a normalized static membership predicate for a [`SpaceRef::Refine`] span.
    pub fn register_space_refinement(&mut self, span: (u32, u32), predicate: SpacePredicateExpr) {
        self.reserved_space_refinements.insert(span);
        self.space_refinements.insert(span, predicate);
        self.invalidate_assignability_memo();
    }

    /// Look up the normalized predicate recorded for a [`SpaceRef::Refine`] span, if any.
    #[must_use]
    pub fn space_refinement(&self, span: (u32, u32)) -> Option<&SpacePredicateExpr> {
        self.space_refinements.get(&span)
    }

    /// Look up the base declared [`SpaceDomainSpec`] referenced by `space`, ignoring
    /// specialization/refinement transforms (axis names, declaration order, and axis types
    /// are invariant across `Specialize`/`Refine`).
    #[must_use]
    pub fn space_ref_base_domain(&self, space: &SpaceRef) -> Option<&SpaceDomainSpec> {
        match space {
            SpaceRef::Named(def_id) => self.space_domains.get(def_id),
            SpaceRef::Specialize { base, .. } | SpaceRef::Refine { base, .. } => {
                self.space_ref_base_domain(base)
            }
            SpaceRef::Mapping { .. }
            | SpaceRef::Binary { .. }
            | SpaceRef::Relation { .. }
            | SpaceRef::Apply { .. }
            | SpaceRef::Binder { .. } => None,
        }
    }

    /// Return ordered axis `(name, ty)` metadata for `space` when it refers to a
    /// concrete domain, direct dependent-axis declaration, or space family (including
    /// `Specialize`, `Refine`, and `Apply` wrappers).
    #[must_use]
    pub fn space_ref_axes(&self, space: &SpaceRef) -> Option<Vec<(LexSymbol, TypeId)>> {
        match space {
            SpaceRef::Named(def_id) => {
                if let Some(domain) = self.space_domains.get(def_id) {
                    return Some(domain.axes.iter().map(|a| (a.name, a.ty)).collect());
                }
                if let Some(dep) = self.space_dependent_domains.get(def_id) {
                    return Some(dep.axes.iter().map(|a| (a.name, a.ty)).collect());
                }
                let fam = self.space_families.get(def_id)?;
                if let Some(dep) = &fam.dependent_domain {
                    return Some(dep.axes.iter().map(|a| (a.name, a.ty)).collect());
                }
                fam.constant_domain
                    .as_ref()
                    .map(|dom| dom.axes.iter().map(|a| (a.name, a.ty)).collect())
            }
            SpaceRef::Specialize { base, .. }
            | SpaceRef::Refine { base, .. }
            | SpaceRef::Apply { base, .. } => self.space_ref_axes(base),
            SpaceRef::Mapping { .. }
            | SpaceRef::Binary { .. }
            | SpaceRef::Relation { .. }
            | SpaceRef::Binder { .. } => None,
        }
    }

    /// Read-only equivalent of [`Self::resolve_space_ref_domain`].
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] if specializing a parameterized space fails.
    pub fn resolve_space_ref_domain_readonly(
        &self,
        space: &SpaceRef,
    ) -> Result<Option<SpaceDomainSpec>, SpaceSpecializeError> {
        match space {
            SpaceRef::Named(def_id) => Ok(self.space_domains.get(def_id).cloned()),
            SpaceRef::Mapping { .. }
            | SpaceRef::Relation { .. }
            | SpaceRef::Apply { .. }
            | SpaceRef::Binder { .. } => Ok(None),
            SpaceRef::Specialize { base, args } => {
                let Some(base_spec) = self.resolve_space_ref_domain_readonly(base)? else {
                    return Ok(None);
                };
                base_spec.specialize_readonly(args, self).map(Some)
            }
            SpaceRef::Refine { base, span } => {
                let Some(mut base_spec) = self.resolve_space_ref_domain_readonly(base)? else {
                    return Ok(None);
                };
                let Some(refine_pred) = self.space_refinements.get(span).cloned() else {
                    return Ok(None);
                };
                base_spec.predicate = SpacePredicateExpr::conjoin(base_spec.predicate, refine_pred);
                Ok(Some(base_spec))
            }
            SpaceRef::Binary { left, op, right } => {
                let left = self.resolve_space_ref_domain_readonly(left)?;
                let right = self.resolve_space_ref_domain_readonly(right)?;
                match (left, right, op) {
                    (Some(left), Some(right), radix_syntax::SpaceBinOp::Product) => {
                        Ok(left.product(&right).ok())
                    }
                    (Some(left), Some(right), op) => left
                        .set_operation(&right, *op, self)
                        .map(Some)
                        .map_err(space_set_specialize_error),
                    _ => Ok(None),
                }
            }
        }
    }

    /// Resolve a [`SpaceRef`] (named, specialized, or refined) to its specialized [`SpaceDomainSpec`].
    ///
    /// Returns `Ok(None)` when a declaration has no registered domain, while still
    /// checking nested specializations and compatible set operands.
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] if specializing a parameterized space fails.
    pub fn resolve_space_ref_domain(
        &mut self,
        space: &SpaceRef,
    ) -> Result<Option<SpaceDomainSpec>, SpaceSpecializeError> {
        match space {
            SpaceRef::Named(def_id) => Ok(self.space_domains.get(def_id).cloned()),
            SpaceRef::Mapping { .. }
            | SpaceRef::Relation { .. }
            | SpaceRef::Apply { .. }
            | SpaceRef::Binder { .. } => Ok(None),
            SpaceRef::Specialize { base, args } => {
                let Some(base_spec) = self.resolve_space_ref_domain(base)? else {
                    return Ok(None);
                };
                base_spec.specialize(args, self).map(Some)
            }
            SpaceRef::Refine { base, span } => {
                let Some(mut base_spec) = self.resolve_space_ref_domain(base)? else {
                    return Ok(None);
                };
                let Some(refine_pred) = self.space_refinements.get(span).cloned() else {
                    return Ok(None);
                };
                base_spec.predicate = SpacePredicateExpr::conjoin(base_spec.predicate, refine_pred);
                Ok(Some(base_spec))
            }
            SpaceRef::Binary { left, op, right } => {
                let left = self.resolve_space_ref_domain(left)?;
                let right = self.resolve_space_ref_domain(right)?;
                match (left, right, op) {
                    (Some(left), Some(right), radix_syntax::SpaceBinOp::Product) => {
                        Ok(left.product(&right).ok())
                    }
                    (Some(left), Some(right), op) => left
                        .set_operation(&right, *op, self)
                        .map(Some)
                        .map_err(space_set_specialize_error),
                    _ => Ok(None),
                }
            }
        }
    }

    /// Compute domain metrics (rank, extents, shape, capacity, cardinality) for a registered
    /// `spatium` declaration using [`EXACT_COUNT_BUDGET`], if registered.
    #[must_use]
    pub fn space_domain_metrics(
        &self,
        space_def_id: DefId,
    ) -> Option<Result<SpaceDomainMetrics, SpaceCapacityError>> {
        self.space_domains
            .get(&space_def_id)
            .map(|spec| spec.metrics(self))
    }

    /// Compute domain metrics for a registered `spatium` declaration with a custom iteration
    /// `budget` for constrained spaces, if registered.
    #[must_use]
    pub fn space_domain_metrics_with_budget(
        &self,
        space_def_id: DefId,
        budget: u128,
    ) -> Option<Result<SpaceDomainMetrics, SpaceCapacityError>> {
        self.space_domains
            .get(&space_def_id)
            .map(|spec| spec.metrics_with_budget(self, budget))
    }
}

fn predicate_has_conjunct(source: &SpacePredicateExpr, target: &SpacePredicateExpr) -> bool {
    if source == target {
        return true;
    }
    match source {
        SpacePredicateExpr::Binary {
            op: SpacePredicateBinOp::And,
            lhs,
            rhs,
        } => predicate_has_conjunct(lhs, target) || predicate_has_conjunct(rhs, target),
        _ => false,
    }
}

#[path = "space_wide.rs"]
mod wide;
pub use wide::{
    SpaceWideCoordinateCodec, SpaceWideDenseLayout, SpaceWideExtentLayout, WideDecodedSpacePoint,
    WideDensePosition, WideMemberOrdinal, WideSpaceDecodeError,
};
