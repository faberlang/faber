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

    /// Check whether every embedded [`IndexId`] is in bounds of `indices_len`.
    #[must_use]
    pub fn refs_in_bounds(&self, indices_len: usize) -> bool {
        match self {
            Self::Value(val) => val.refs_in_bounds(indices_len),
            Self::Axis(_) => true,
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
            Self::Axis(_) => true,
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
            Self::Value(_) | Self::Axis(_) => false,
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
    /// Normalized static membership predicate (`Bool(true)` when unconstrained).
    pub predicate: SpacePredicateExpr,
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
    /// Multiplying concrete axis extents overflowed `u128`.
    Overflow,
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
        bound: u128,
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
    Exact(u128),
    /// Exact count was not determined; carries the explicit reason without approximation.
    Unknown {
        /// Why the exact count is unknown or deferred.
        reason: SpaceCardinalityUnknownReason,
    },
}

impl SpaceCardinality {
    /// Return the exact valid-member count if known.
    #[must_use]
    pub const fn exact(&self) -> Option<u128> {
        match self {
            Self::Exact(count) => Some(*count),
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
    pub capacity: Option<u128>,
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

        let predicate = self
            .predicate
            .substitute(&subst, types)
            .map_err(SpaceSpecializeError::PredicateArithmetic)?;

        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes: specialized_axes,
            methods: self.methods.clone(),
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
        let mut out = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            out.push(axis_concrete_extent(axis, types)?);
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
    /// Computed in `O(rank)` time using checked `u128` multiplication without point enumeration.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError::Overflow`] if multiplying concrete axis extents overflows
    /// `u128`, or [`SpaceCapacityError::Arithmetic`] if evaluating an axis extent fails.
    pub fn capacity(&self, types: &TypeTable) -> Result<Option<u128>, SpaceCapacityError> {
        let shape = self.shape(types)?;
        compute_capacity_from_shape(&shape)
    }

    /// Exact or explicitly deferred valid-member count (`cardinality`) using [`EXACT_COUNT_BUDGET`].
    ///
    /// Never substitutes rectangular `capacity` for an unknown constrained count.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents or rectangular capacity fails/overflows.
    pub fn cardinality(&self, types: &TypeTable) -> Result<SpaceCardinality, SpaceCapacityError> {
        self.cardinality_with_budget(types, EXACT_COUNT_BUDGET)
    }

    /// Exact or explicitly deferred valid-member count (`cardinality`) with an explicit
    /// iteration `budget` for constrained non-trivial predicates.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents or rectangular capacity fails/overflows.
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
    /// Returns [`SpaceCapacityError`] if computing axis extents or rectangular capacity fails/overflows.
    pub fn metrics(&self, types: &TypeTable) -> Result<SpaceDomainMetrics, SpaceCapacityError> {
        self.metrics_with_budget(types, EXACT_COUNT_BUDGET)
    }

    /// Compute rank, extents, concrete/symbolic shape, rectangular capacity, and valid-member
    /// cardinality from this domain with an explicit iteration `budget` for constrained spaces.
    ///
    /// # Errors
    /// Returns [`SpaceCapacityError`] if computing axis extents or rectangular capacity fails/overflows.
    pub fn metrics_with_budget(
        &self,
        types: &TypeTable,
        budget: u128,
    ) -> Result<SpaceDomainMetrics, SpaceCapacityError> {
        let rank = self.rank();
        let extents = self.extents();
        let shape = self.shape(types)?;
        let capacity = compute_capacity_from_shape(&shape)?;
        let cardinality = self.compute_cardinality_from_parts(&shape, capacity, types, budget);
        Ok(SpaceDomainMetrics {
            rank,
            extents,
            shape,
            capacity,
            cardinality,
        })
    }

    fn compute_cardinality_from_parts(
        &self,
        shape: &[Option<u64>],
        capacity: Option<u128>,
        types: &TypeTable,
        budget: u128,
    ) -> SpaceCardinality {
        match self.predicate.constant_bool(Some(types)) {
            Some(false) => return SpaceCardinality::Exact(0),
            Some(true) => {
                return match capacity {
                    Some(cap) => SpaceCardinality::Exact(cap),
                    None => SpaceCardinality::Unknown {
                        reason: SpaceCardinalityUnknownReason::Symbolic,
                    },
                };
            }
            None => {}
        }

        let Some(cap) = capacity else {
            return SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::Symbolic,
            };
        };

        if self.predicate.has_unbound_size_param(Some(types)) {
            return SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::Symbolic,
            };
        }

        if cap > budget {
            return SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound: cap,
                    limit: budget,
                },
            };
        }

        if cap == 0 {
            return SpaceCardinality::Exact(0);
        }

        let concrete_extents: Vec<u64> = shape
            .iter()
            .map(|e| e.expect("capacity is Some so every axis extent is concrete"))
            .collect();
        self.count_constrained_streaming(&concrete_extents, types)
    }

    /// Stream over the concrete rectangular product using a single O(rank) odometer buffer
    /// (zero point-table allocation) and count points satisfying `self.predicate`.
    fn count_constrained_streaming(
        &self,
        concrete_extents: &[u64],
        types: &TypeTable,
    ) -> SpaceCardinality {
        let rank = self.axes.len();
        let mut indices = vec![0_u64; rank];
        let mut coords = Vec::with_capacity(rank);
        for axis in &self.axes {
            match axis_value_at(&axis.domain, 0, types) {
                Ok(val) => coords.push(val),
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
                    match axis_value_at(&self.axes[dim].domain, indices[dim], types) {
                        Ok(val) => coords[dim] = val,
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
                    advanced = true;
                    break;
                }
                indices[dim] = 0;
                match axis_value_at(&self.axes[dim].domain, 0, types) {
                    Ok(val) => coords[dim] = val,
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
            }
            if !advanced {
                break;
            }
        }

        SpaceCardinality::Exact(valid_count)
    }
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

fn compute_capacity_from_shape(shape: &[Option<u64>]) -> Result<Option<u128>, SpaceCapacityError> {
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
        return Ok(Some(0));
    }
    let mut product = 1_u128;
    for extent in shape.iter().flatten() {
        product = product
            .checked_mul(u128::from(*extent))
            .ok_or(SpaceCapacityError::Overflow)?;
    }
    Ok(Some(product))
}

fn axis_value_at(
    domain: &SpaceAxisDomain,
    index: u64,
    types: &TypeTable,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    match domain {
        SpaceAxisDomain::Values(values) => {
            let idx =
                usize::try_from(index).map_err(|_| SpacePredicateEvalError::ArithmeticOverflow)?;
            values
                .get(idx)
                .cloned()
                .ok_or(SpacePredicateEvalError::ArithmeticOverflow)
        }
        SpaceAxisDomain::IntRange { start, step, .. } => {
            let Some(lo) = start.as_i128(types) else {
                return Err(SpacePredicateEvalError::UnboundSizeParam);
            };
            let offset = u128::from(index)
                .checked_mul(u128::from(*step))
                .ok_or(SpacePredicateEvalError::ArithmeticOverflow)?;
            let coord = lo
                .checked_add_unsigned(offset)
                .ok_or(SpacePredicateEvalError::ArithmeticOverflow)?;
            Ok(SpaceAxisValue::Int(coord))
        }
    }
}

fn resolve_predicate_value(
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

fn eval_predicate_expr(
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
                eval_predicate_binary(*op, &lval, &rval)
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
                if values_equal(&candidate, &elem_val)? {
                    found = true;
                    break;
                }
            }
            Ok(SpaceAxisValue::Bool(if *negated { !found } else { found }))
        }
    }
}

fn eval_predicate_binary(
    op: SpacePredicateBinOp,
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
) -> Result<SpaceAxisValue, SpacePredicateEvalError> {
    match op {
        SpacePredicateBinOp::Eq => values_equal(lhs, rhs).map(SpaceAxisValue::Bool),
        SpacePredicateBinOp::NotEq => values_equal(lhs, rhs).map(|eq| SpaceAxisValue::Bool(!eq)),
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

fn values_equal(
    lhs: &SpaceAxisValue,
    rhs: &SpaceAxisValue,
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
