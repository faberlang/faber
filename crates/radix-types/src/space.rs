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
use crate::{AppliedArg, DefId, Primitive, SpaceRef, Type, TypeId, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Interner, Symbol as LexSymbol};
use serde::{Deserialize, Serialize};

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
            | Self::Nil => None,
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
        }
    }

    /// Check whether any embedded [`IndexId`] is in bounds of `indices_len`.
    #[must_use]
    pub fn refs_in_bounds(&self, indices_len: usize) -> bool {
        match self {
            Self::SizeExpr(index_id) => (index_id.0 as usize) < indices_len,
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
            Self::IntRange { .. } => false,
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
        }
    }
}

/// Typed, declaration-ordered metadata for one axis of a `spatium`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SpaceAxisSpec {
    /// Resolved axis definition identity (`HirSpaceAxis::def_id`).
    pub def_id: DefId,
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
    /// Method name in the matching interner.
    pub name: LexSymbol,
    /// Zero-based declaration position matching `HirSpaceDecl::methods`.
    pub order: u32,
    /// Resolved declared result type.
    pub return_ty: TypeId,
    /// Enclosing space axes referenced by this method (direct or transitive),
    /// deduplicated and ordered by axis declaration order.
    pub axis_deps: Vec<DefId>,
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
    pub methods: Vec<SpaceMethodSpec>,
}

/// Failure while specializing a parameterized `spatium` domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceSpecializeError {
    /// Generic argument count did not match `type_param_names`.
    ArityMismatch,
    /// A `size` parameter received a non-`Size` applied argument.
    SortMismatch,
    /// Substituting a concrete `size` caused invalid index arithmetic (e.g. negative or non-integral).
    Arithmetic {
        /// Name of the failing axis.
        axis_name: LexSymbol,
        /// Zero-based declaration order of the failing axis.
        axis_order: u32,
        /// Underlying arithmetic failure.
        error: IndexArithmeticError,
    },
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

impl SpaceDomainSpec {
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
    /// Substitutes every `size` parameter in each axis's domain, checks concrete integer
    /// values against the axis's declared numeric type, rejects duplicate coordinates as
    /// soon as known, and recomputes per-axis extents in declaration order.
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
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain: specialized_domain,
                extent,
                requires_runtime_uniqueness_check,
            });
        }

        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes: specialized_axes,
            methods: self.methods.clone(),
        })
    }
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

impl TypeTable {
    /// Register checked declaration-ordered axis domains for `space_def_id`.
    pub fn register_space_domain(&mut self, space_def_id: DefId, spec: SpaceDomainSpec) {
        self.space_domains.insert(space_def_id, spec);
    }

    /// Look up the checked domain specification for `space_def_id`, if registered.
    #[must_use]
    pub fn space_domain(&self, space_def_id: DefId) -> Option<&SpaceDomainSpec> {
        self.space_domains.get(&space_def_id)
    }

    /// Resolve a [`SpaceRef`] (named, specialized, or refined) to its specialized [`SpaceDomainSpec`].
    ///
    /// Returns `Ok(None)` when the underlying space declaration has no registered local
    /// domain (for example, an imported space without domain metadata or a binary algebra
    /// expression handled by later passes), while still validating any nested `Specialize`
    /// operands inside binary expressions.
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] if specializing a parameterized space fails.
    pub fn resolve_space_ref_domain(
        &mut self,
        space: &SpaceRef,
    ) -> Result<Option<SpaceDomainSpec>, SpaceSpecializeError> {
        match space {
            SpaceRef::Named(def_id) => Ok(self.space_domains.get(def_id).cloned()),
            SpaceRef::Specialize { base, args } => {
                let Some(base_spec) = self.resolve_space_ref_domain(base)? else {
                    return Ok(None);
                };
                base_spec.specialize(args, self).map(Some)
            }
            SpaceRef::Refine { base, .. } => self.resolve_space_ref_domain(base),
            SpaceRef::Binary { left, right, .. } => {
                let _ = self.resolve_space_ref_domain(left)?;
                let _ = self.resolve_space_ref_domain(right)?;
                Ok(None)
            }
        }
    }
}
