//! Normalized finite dependent bounds and evaluation helpers for bounded space families
//! and spaces whose later axes depend on strictly earlier axes (`#4421`).
//!
//! Dependencies are tracked by resolved binder identity ([`DefId`]), never source spelling.
//! Evaluation reuses [`TypeTable`] metadata and normalized space method bodies established by
//! `check_space_methods`, rejecting non-finite, negative, out-of-range, duplicate, or missing
//! binder values at application time.

use crate::index::{
    IndexArithmeticError, IndexExpr, IndexId, add_index_terms, divide_index_exact, scale_index,
    subtract_index_terms,
};
use crate::space::{
    DensePosition, EXACT_COUNT_BUDGET, SpaceAxisDomain, SpaceAxisSpec, SpaceAxisValue,
    SpaceCapacityError, SpaceCardinality, SpaceCardinalityUnknownReason, SpaceDomainMetrics,
    SpaceDomainSpec, SpacePredicateBinOp, SpacePredicateEvalError, SpacePredicateExpr,
    SpacePredicateProjectionStep, SpacePredicateUnOp, SpaceSpecializeError, eval_predicate_binary,
    eval_predicate_expr, resolve_predicate_value, value_fits_axis_type, values_equal,
};
use crate::space_count::SpaceCount;
use crate::{DefId, Primitive, SpaceRef, Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_lexer::Symbol as LexSymbol;

/// Resolved binder identity referenced by a normalized dependent space bound or filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpaceBoundBinder {
    /// Immutable value witness parameter declared in a space family head.
    ValueParam {
        /// Resolved parameter definition identity.
        def_id: DefId,
        /// Zero-based position in the family's `value_params`.
        index: u32,
    },
    /// Strictly earlier coordinate axis in the same space declaration.
    Axis {
        /// Resolved axis definition identity.
        def_id: DefId,
        /// Zero-based declaration order in `axes`.
        order: u32,
    },
}

impl SpaceBoundBinder {
    /// Return the resolved definition identity of this binder.
    #[must_use]
    pub const fn def_id(self) -> DefId {
        match self {
            Self::ValueParam { def_id, .. } | Self::Axis { def_id, .. } => def_id,
        }
    }
}

/// Normalized pure, deterministic expression admitted in dependent axis domains
/// and family membership filters (`#4421`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SpaceBoundExpr {
    /// Compile-time constant scalar or `size`-parameterized value.
    Value(SpaceAxisValue),
    /// Reference to an immutable value parameter or strictly earlier axis by [`DefId`].
    Binder(SpaceBoundBinder),
    /// Typed projection path from a point-valued binder through inner axes and
    /// zero-argument space methods proved pure by `check_space_methods`.
    Projection {
        /// Root binder identity (value parameter or strictly earlier axis).
        binder: SpaceBoundBinder,
        /// Non-empty sequence of inner axis or zero-argument method steps.
        steps: Vec<SpacePredicateProjectionStep>,
        /// Resolved static result type of the full projection path.
        ty: TypeId,
    },
    /// Unary scalar or boolean operator.
    Unary {
        /// Unary operator.
        op: SpacePredicateUnOp,
        /// Operand expression.
        operand: Box<Self>,
    },
    /// Binary scalar or boolean operator.
    Binary {
        /// Binary operator.
        op: SpacePredicateBinOp,
        /// Left operand expression.
        lhs: Box<Self>,
        /// Right operand expression.
        rhs: Box<Self>,
    },
    /// Static finite integer range membership (`value ∈ start‥end [per step]` or `∉`).
    InRange {
        /// Candidate scalar expression.
        value: Box<Self>,
        /// Lower bound expression.
        start: Box<Self>,
        /// Upper bound expression.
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

impl SpaceBoundExpr {
    /// Construct a constant boolean leaf.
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

    /// Combine normalized clauses with left-associated logical conjunction,
    /// returning `Bool(true)` when empty.
    #[must_use]
    pub fn conjunction(clauses: Vec<Self>) -> Self {
        let mut iter = clauses.into_iter();
        let Some(first) = iter.next() else {
            return Self::bool(true);
        };
        iter.fold(first, |lhs, rhs| Self::Binary {
            op: SpacePredicateBinOp::And,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        })
    }

    /// Append every distinct binder [`DefId`] referenced by this expression in discovery order.
    pub fn collect_deps(&self, out: &mut Vec<DefId>) {
        match self {
            Self::Value(_) => {}
            Self::Binder(binder) | Self::Projection { binder, .. } => {
                let id = binder.def_id();
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            Self::Unary { operand, .. } => operand.collect_deps(out),
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_deps(out);
                rhs.collect_deps(out);
            }
            Self::InRange {
                value, start, end, ..
            } => {
                value.collect_deps(out);
                start.collect_deps(out);
                end.collect_deps(out);
            }
            Self::InList {
                value, elements, ..
            } => {
                value.collect_deps(out);
                for elem in elements {
                    elem.collect_deps(out);
                }
            }
        }
    }

    /// Return `true` if this expression references any strictly earlier axis binder.
    #[must_use]
    pub fn references_any_axis(&self) -> bool {
        match self {
            Self::Value(_) => false,
            Self::Binder(SpaceBoundBinder::ValueParam { .. })
            | Self::Projection {
                binder: SpaceBoundBinder::ValueParam { .. },
                ..
            } => false,
            Self::Binder(SpaceBoundBinder::Axis { .. })
            | Self::Projection {
                binder: SpaceBoundBinder::Axis { .. },
                ..
            } => true,
            Self::Unary { operand, .. } => operand.references_any_axis(),
            Self::Binary { lhs, rhs, .. } => lhs.references_any_axis() || rhs.references_any_axis(),
            Self::InRange {
                value, start, end, ..
            } => {
                value.references_any_axis()
                    || start.references_any_axis()
                    || end.references_any_axis()
            }
            Self::InList {
                value, elements, ..
            } => value.references_any_axis() || elements.iter().any(Self::references_any_axis),
        }
    }

    /// Substitute compile-time `size` parameters into any embedded [`SpaceAxisValue::SizeExpr`].
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if substitution produces invalid index arithmetic.
    pub fn substitute_sizes(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &mut TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        Ok(match self {
            Self::Value(val) => Self::Value(val.substitute(subst, types)?),
            Self::Binder(binder) => Self::Binder(*binder),
            Self::Projection { binder, steps, ty } => Self::Projection {
                binder: *binder,
                steps: steps.clone(),
                ty: *ty,
            },
            Self::Unary { op, operand } => Self::Unary {
                op: *op,
                operand: Box::new(operand.substitute_sizes(subst, types)?),
            },
            Self::Binary { op, lhs, rhs } => Self::Binary {
                op: *op,
                lhs: Box::new(lhs.substitute_sizes(subst, types)?),
                rhs: Box::new(rhs.substitute_sizes(subst, types)?),
            },
            Self::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => Self::InRange {
                value: Box::new(value.substitute_sizes(subst, types)?),
                start: Box::new(start.substitute_sizes(subst, types)?),
                end: Box::new(end.substitute_sizes(subst, types)?),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            },
            Self::InList {
                value,
                elements,
                negated,
            } => {
                let mut new_elems = Vec::with_capacity(elements.len());
                for elem in elements {
                    new_elems.push(elem.substitute_sizes(subst, types)?);
                }
                Self::InList {
                    value: Box::new(value.substitute_sizes(subst, types)?),
                    elements: new_elems,
                    negated: *negated,
                }
            }
        })
    }

    /// Substitute compile-time `size` parameters without mutating `types`.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if substitution produces invalid arithmetic or a
    /// compound symbolic expression that cannot be represented without interning.
    pub fn substitute_sizes_readonly(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        Ok(match self {
            Self::Value(val) => Self::Value(val.substitute_readonly(subst, types)?),
            Self::Binder(binder) => Self::Binder(*binder),
            Self::Projection { binder, steps, ty } => Self::Projection {
                binder: *binder,
                steps: steps.clone(),
                ty: *ty,
            },
            Self::Unary { op, operand } => Self::Unary {
                op: *op,
                operand: Box::new(operand.substitute_sizes_readonly(subst, types)?),
            },
            Self::Binary { op, lhs, rhs } => Self::Binary {
                op: *op,
                lhs: Box::new(lhs.substitute_sizes_readonly(subst, types)?),
                rhs: Box::new(rhs.substitute_sizes_readonly(subst, types)?),
            },
            Self::InRange {
                value,
                start,
                end,
                inclusive,
                step,
                negated,
            } => Self::InRange {
                value: Box::new(value.substitute_sizes_readonly(subst, types)?),
                start: Box::new(start.substitute_sizes_readonly(subst, types)?),
                end: Box::new(end.substitute_sizes_readonly(subst, types)?),
                inclusive: *inclusive,
                step: *step,
                negated: *negated,
            },
            Self::InList {
                value,
                elements,
                negated,
            } => {
                let mut new_elems = Vec::with_capacity(elements.len());
                for elem in elements {
                    new_elems.push(elem.substitute_sizes_readonly(subst, types)?);
                }
                Self::InList {
                    value: Box::new(value.substitute_sizes_readonly(subst, types)?),
                    elements: new_elems,
                    negated: *negated,
                }
            }
        })
    }

    /// Extract a concrete integer constant if this expression contains no binders and
    /// evaluates directly via `types`.
    #[must_use]
    pub fn as_const_i128(&self, types: &TypeTable) -> Option<i128> {
        match self {
            Self::Value(val) => val.as_i128(types),
            _ => None,
        }
    }
}

/// Normalized finite domain of an axis that may depend on immutable value witnesses
/// or strictly earlier axes (`#4421`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependentAxisDomain {
    /// Explicit finite ordered coordinate list.
    Values(Vec<SpaceBoundExpr>),
    /// Bounded integer range with finite (possibly dependent) endpoints.
    IntRange {
        /// Lower bound expression.
        start: SpaceBoundExpr,
        /// Upper bound expression.
        end: SpaceBoundExpr,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride (defaults to `1`).
        step: u64,
    },
    /// Admitted finite ordinary space or mapping domain supplying point coordinates.
    Space(SpaceRef),
}

impl DependentAxisDomain {
    /// Append every distinct binder [`DefId`] referenced by this domain in discovery order.
    pub fn collect_deps(&self, out: &mut Vec<DefId>) {
        match self {
            Self::Values(values) => {
                for expr in values {
                    expr.collect_deps(out);
                }
            }
            Self::IntRange { start, end, .. } => {
                start.collect_deps(out);
                end.collect_deps(out);
            }
            Self::Space(_) => {}
        }
    }

    /// Return `true` if this domain depends on any strictly earlier axis binder.
    #[must_use]
    pub fn depends_on_earlier_axis(&self) -> bool {
        match self {
            Self::Values(values) => values.iter().any(SpaceBoundExpr::references_any_axis),
            Self::IntRange { start, end, .. } => {
                start.references_any_axis() || end.references_any_axis()
            }
            Self::Space(_) => false,
        }
    }

    /// Substitute compile-time `size` parameters into this domain.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if substitution produces invalid index arithmetic.
    pub fn substitute_sizes(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &mut TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        Ok(match self {
            Self::Values(values) => {
                let mut next = Vec::with_capacity(values.len());
                for expr in values {
                    next.push(expr.substitute_sizes(subst, types)?);
                }
                Self::Values(next)
            }
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => Self::IntRange {
                start: start.substitute_sizes(subst, types)?,
                end: end.substitute_sizes(subst, types)?,
                inclusive: *inclusive,
                step: *step,
            },
            Self::Space(source) => Self::Space(source.clone()),
        })
    }

    /// Substitute compile-time `size` parameters without mutating `types`.
    ///
    /// # Errors
    /// Returns [`IndexArithmeticError`] if substitution produces invalid arithmetic or a
    /// compound symbolic expression that cannot be represented without interning.
    pub fn substitute_sizes_readonly(
        &self,
        subst: &FxHashMap<LexSymbol, IndexId>,
        types: &TypeTable,
    ) -> Result<Self, IndexArithmeticError> {
        Ok(match self {
            Self::Values(values) => {
                let mut next = Vec::with_capacity(values.len());
                for expr in values {
                    next.push(expr.substitute_sizes_readonly(subst, types)?);
                }
                Self::Values(next)
            }
            Self::IntRange {
                start,
                end,
                inclusive,
                step,
            } => Self::IntRange {
                start: start.substitute_sizes_readonly(subst, types)?,
                end: end.substitute_sizes_readonly(subst, types)?,
                inclusive: *inclusive,
                step: *step,
            },
            Self::Space(source) => Self::Space(source.clone()),
        })
    }
}

/// Normalized dependent axis descriptor retaining binder dependencies by [`DefId`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependentAxisSpec {
    /// Resolved axis definition identity.
    pub def_id: DefId,
    /// Axis coordinate name in the matching interner.
    pub name: LexSymbol,
    /// Zero-based declaration order.
    pub order: u32,
    /// Resolved coordinate element type.
    pub ty: TypeId,
    /// Normalized domain definition.
    pub domain: DependentAxisDomain,
    /// Distinct binder [`DefId`]s referenced by this axis's domain in discovery order.
    pub deps: Vec<DefId>,
}

/// Normalized dependent space body stored on [`crate::SpaceFamilySpec`] and for
/// non-family spaces whose later axes depend on strictly earlier axes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependentSpaceSpec {
    /// Defining space declaration identity.
    pub space_def_id: DefId,
    /// Compile-time generic parameter names in declaration order.
    pub type_param_names: Vec<LexSymbol>,
    /// Axes in declaration order (`0..axes.len()`).
    pub axes: Vec<DependentAxisSpec>,
    /// Normalized membership predicate (`SpaceBoundExpr::bool(true)` when unconstrained).
    pub predicate: SpaceBoundExpr,
    /// Distinct family value-parameter [`DefId`]s referenced anywhere in axes or predicate.
    pub value_param_deps: Vec<DefId>,
}

/// Result of evaluating capacity and exact admitted member count for a bound
/// [`DependentSpaceSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependentSpaceMetrics {
    /// Number of logical axes.
    pub rank: usize,
    /// Per-axis concrete extent when rectangular (independent of earlier axes).
    pub shape: Option<Vec<u64>>,
    /// Fixed/rectangular capacity when axes do not depend on earlier axes.
    pub capacity: Option<SpaceCount>,
    /// Exact admitted member count (respecting filters and inner filtered sources).
    pub cardinality: SpaceCardinality,
    /// Number of candidate member steps enumerated while computing `cardinality`.
    /// Zero when resolved in O(1) without enumerating candidates.
    pub enumerated_steps: u128,
}

/// Failure while substituting or evaluating a [`DependentSpaceSpec`] at application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceDependentEvalError {
    /// A referenced value parameter or earlier axis was not supplied.
    MissingBinder(DefId),
    /// A projection step referenced an out-of-bounds axis index.
    InvalidAxis(u32),
    /// A domain or filter depended on a feature outside host evaluation (e.g. un-normalized method).
    UnsupportedDomain,
    /// A projection or operator received a value of an unexpected runtime type.
    TypeMismatch,
    /// A predicate did not evaluate to a boolean.
    NonBooleanResult,
    /// An integer range endpoint did not evaluate to an integer.
    NonIntegerBound,
    /// An unsigned/size axis bound evaluated to a negative integer.
    NegativeBound(i128),
    /// Evaluating a bound or predicate divided by zero.
    DivideByZero,
    /// Evaluating a bound or predicate overflowed.
    Overflow,
    /// An unbound `size` parameter remained.
    UnboundSizeParam,
    /// A concrete coordinate fell outside the axis's declared numeric type.
    ValueOutOfTypeRange {
        /// Axis coordinate name.
        axis_name: LexSymbol,
        /// Out-of-range integer value.
        value: i128,
        /// Declared coordinate type.
        ty: TypeId,
    },
    /// Concrete evaluation produced duplicate coordinates on a `Values` axis.
    DuplicateCoordinate {
        /// Axis coordinate name.
        axis_name: LexSymbol,
        /// Duplicate value.
        value: SpaceAxisValue,
    },
    /// Ragged axis dependency requires `metrics_with_values` rather than rectangular `instantiate`.
    RaggedAxisDomain,
    /// Underlying index arithmetic error.
    Arithmetic(IndexArithmeticError),
    /// Underlying capacity error.
    Capacity(SpaceCapacityError),
    /// Underlying specialization error.
    Specialize(SpaceSpecializeError),
    /// Underlying predicate evaluation error.
    Predicate(SpacePredicateEvalError),
}

impl From<SpacePredicateEvalError> for SpaceDependentEvalError {
    fn from(err: SpacePredicateEvalError) -> Self {
        match err {
            SpacePredicateEvalError::DivideByZero => Self::DivideByZero,
            SpacePredicateEvalError::ArithmeticOverflow => Self::Overflow,
            SpacePredicateEvalError::TypeMismatch => Self::TypeMismatch,
            SpacePredicateEvalError::NonBooleanResult => Self::NonBooleanResult,
            SpacePredicateEvalError::UnboundSizeParam => Self::UnboundSizeParam,
            SpacePredicateEvalError::UnsupportedDomain => Self::UnsupportedDomain,
            other => Self::Predicate(other),
        }
    }
}

impl From<IndexArithmeticError> for SpaceDependentEvalError {
    fn from(err: IndexArithmeticError) -> Self {
        Self::Arithmetic(err)
    }
}

impl From<SpaceCapacityError> for SpaceDependentEvalError {
    fn from(err: SpaceCapacityError) -> Self {
        Self::Capacity(err)
    }
}

impl From<SpaceSpecializeError> for SpaceDependentEvalError {
    fn from(err: SpaceSpecializeError) -> Self {
        Self::Specialize(err)
    }
}

impl DependentSpaceSpec {
    /// Return `true` if any axis domain depends on a strictly earlier axis.
    #[must_use]
    pub fn has_axis_domain_dependency(&self) -> bool {
        self.axes
            .iter()
            .any(|axis| axis.domain.depends_on_earlier_axis())
    }

    /// Substitute compile-time `size` arguments matching `type_param_names`.
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] if arity, sort, or index arithmetic fails.
    pub fn specialize_sizes(
        &self,
        args: &[crate::AppliedArg],
        types: &mut TypeTable,
    ) -> Result<Self, SpaceSpecializeError> {
        if self.type_param_names.len() != args.len() {
            return Err(SpaceSpecializeError::ArityMismatch);
        }
        let mut subst = FxHashMap::default();
        for (&name, &arg) in self.type_param_names.iter().zip(args.iter()) {
            let crate::AppliedArg::Size(id) = arg else {
                return Err(SpaceSpecializeError::SortMismatch);
            };
            subst.insert(name, id);
        }
        let mut axes = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let domain = axis
                .domain
                .substitute_sizes(&subst, types)
                .map_err(|error| SpaceSpecializeError::Arithmetic {
                    axis_name: axis.name,
                    axis_order: axis.order,
                    error,
                })?;
            axes.push(DependentAxisSpec {
                def_id: axis.def_id,
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain,
                deps: axis.deps.clone(),
            });
        }
        let predicate = self
            .predicate
            .substitute_sizes(&subst, types)
            .map_err(SpaceSpecializeError::PredicateArithmetic)?;
        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes,
            predicate,
            value_param_deps: self.value_param_deps.clone(),
        })
    }

    /// Substitute compile-time `size` arguments matching `type_param_names` without
    /// mutating `types`.
    ///
    /// Mirrors [`SpaceDomainSpec::specialize_readonly`]: concrete results fold cleanly,
    /// bare parameter references rewrite to existing `IndexId`s in `types`, and compound
    /// symbolic expressions return [`SpaceSpecializeError::Arithmetic`] instead of
    /// interning dangling IDs into a scratch table.
    ///
    /// # Errors
    /// Returns [`SpaceSpecializeError`] if arity, sort, or index arithmetic fails.
    pub fn specialize_sizes_readonly(
        &self,
        args: &[crate::AppliedArg],
        types: &TypeTable,
    ) -> Result<Self, SpaceSpecializeError> {
        if self.type_param_names.len() != args.len() {
            return Err(SpaceSpecializeError::ArityMismatch);
        }
        let mut subst = FxHashMap::default();
        for (&name, &arg) in self.type_param_names.iter().zip(args.iter()) {
            let crate::AppliedArg::Size(id) = arg else {
                return Err(SpaceSpecializeError::SortMismatch);
            };
            subst.insert(name, id);
        }
        let mut axes = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let domain = axis
                .domain
                .substitute_sizes_readonly(&subst, types)
                .map_err(|error| SpaceSpecializeError::Arithmetic {
                    axis_name: axis.name,
                    axis_order: axis.order,
                    error,
                })?;
            axes.push(DependentAxisSpec {
                def_id: axis.def_id,
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain,
                deps: axis.deps.clone(),
            });
        }
        let predicate = self
            .predicate
            .substitute_sizes_readonly(&subst, types)
            .map_err(SpaceSpecializeError::PredicateArithmetic)?;
        Ok(Self {
            space_def_id: self.space_def_id,
            type_param_names: Vec::new(),
            axes,
            predicate,
            value_param_deps: self.value_param_deps.clone(),
        })
    }

    /// Instantiate a non-ragged dependent space into a concrete [`SpaceDomainSpec`]
    /// for the supplied immutable `value_bindings` (keyed by binder [`DefId`]).
    ///
    /// # Errors
    /// Returns [`SpaceDependentEvalError`] if any required binder is missing, a bound is
    /// negative/non-integer/out-of-range, a `Values` axis produces duplicates, or a later
    /// axis domain depends on an earlier axis (use [`Self::metrics_with_values`] for ragged domains).
    pub fn instantiate(
        &self,
        value_bindings: &FxHashMap<DefId, SpaceAxisValue>,
        types: &mut TypeTable,
    ) -> Result<SpaceDomainSpec, SpaceDependentEvalError> {
        if self.has_axis_domain_dependency() {
            return Err(SpaceDependentEvalError::RaggedAxisDomain);
        }
        let mut axes = Vec::with_capacity(self.axes.len());
        for axis in &self.axes {
            let domain = instantiate_axis_domain(axis, value_bindings, types)?;
            let extent = domain.compute_extent(types)?;
            axes.push(SpaceAxisSpec {
                def_id: axis.def_id,
                origin: None,
                name: axis.name,
                order: axis.order,
                ty: axis.ty,
                domain,
                extent,
                requires_runtime_uniqueness_check: false,
            });
        }
        let predicate = bind_predicate_to_static(&self.predicate, value_bindings, types)?;
        Ok(SpaceDomainSpec {
            space_def_id: self.space_def_id,
            type_param_names: self.type_param_names.clone(),
            axes,
            methods: Vec::new(),
            predicate,
        })
    }

    /// Evaluate exact capacity and admitted member count for `value_bindings`.
    ///
    /// - For fixed-axis domains filtered by a dependent predicate (`M = 8` filtered by `index < n`),
    ///   `capacity` stays `Some(8)` while `cardinality` is `Exact(min(8, n))`.
    /// - For direct dependent extent axes (`exclusive n`), `capacity` and `cardinality` are both
    ///   `Exact(n)`.
    /// - For ragged domains (later axes depending on earlier axes, including inner filtered sources),
    ///   `capacity` is `None` and `cardinality` sums admitted points across all fibers within `budget`.
    ///
    /// # Errors
    /// Returns [`SpaceDependentEvalError`] if evaluation fails or a bound is invalid.
    pub fn metrics_with_values(
        &self,
        value_bindings: &FxHashMap<DefId, SpaceAxisValue>,
        types: &mut TypeTable,
    ) -> Result<DependentSpaceMetrics, SpaceDependentEvalError> {
        self.metrics_with_values_and_budget(value_bindings, types, EXACT_COUNT_BUDGET)
    }

    /// Like [`Self::metrics_with_values`] with an explicit enumeration `budget`.
    ///
    /// # Errors
    /// Returns [`SpaceDependentEvalError`] if evaluation fails or a bound is invalid.
    pub fn metrics_with_values_and_budget(
        &self,
        value_bindings: &FxHashMap<DefId, SpaceAxisValue>,
        types: &mut TypeTable,
        budget: u128,
    ) -> Result<DependentSpaceMetrics, SpaceDependentEvalError> {
        if !self.has_axis_domain_dependency() {
            let domain = self.instantiate(value_bindings, types)?;
            let metrics: SpaceDomainMetrics = domain.metrics_with_budget(types, budget)?;
            let shape = metrics.shape.into_iter().collect();
            let enumerated_steps = if domain.predicate.constant_bool(Some(types)).is_none() {
                metrics
                    .capacity
                    .as_ref()
                    .and_then(SpaceCount::to_u128)
                    .unwrap_or(budget.saturating_add(1))
            } else {
                0
            };
            return Ok(DependentSpaceMetrics {
                rank: metrics.rank,
                shape,
                capacity: metrics.capacity,
                cardinality: metrics.cardinality,
                enumerated_steps,
            });
        }
        self.metrics_with_values_and_budget_readonly(value_bindings, types, budget)
    }

    /// Read-only cardinality evaluation that does not mutate `types` or intern `IndexId`s.
    ///
    /// # Errors
    /// Returns [`SpaceDependentEvalError`] if evaluation fails or a bound is invalid.
    pub fn metrics_with_values_and_budget_readonly(
        &self,
        value_bindings: &FxHashMap<DefId, SpaceAxisValue>,
        types: &TypeTable,
        budget: u128,
    ) -> Result<DependentSpaceMetrics, SpaceDependentEvalError> {
        let is_ragged = self.has_axis_domain_dependency();
        let mut inner_steps: u128 = 0;
        let (shape, capacity, pred_const) = if !is_ragged {
            let mut extents = Vec::with_capacity(self.axes.len());
            let mut cap = SpaceCount::ONE;
            let mut all_known = true;
            let mut shape_vec = Vec::with_capacity(self.axes.len());
            let mut remaining = budget;
            for axis in &self.axes {
                let domain = instantiate_axis_domain(axis, value_bindings, types)?;
                let extent = match &domain {
                    SpaceAxisDomain::Values(values) => Some(SpaceCount::from(values.len() as u128)),
                    SpaceAxisDomain::IntRange {
                        start,
                        end,
                        inclusive,
                        step,
                    } => {
                        if let (Some(lo), Some(hi)) = (start.as_i128(types), end.as_i128(types)) {
                            Some(SpaceCount::from(u128::from(
                                crate::space::compute_int_range_count(lo, hi, *inclusive, *step)?,
                            )))
                        } else {
                            None
                        }
                    }
                    SpaceAxisDomain::Space(source_ref) => {
                        match types.resolve_space_ref_domain_readonly(source_ref)? {
                            Some(spec) if spec.type_param_names.is_empty() => {
                                let metrics = spec.metrics_with_budget(types, remaining)?;
                                if spec.predicate.constant_bool(Some(types)).is_none() {
                                    let steps = metrics
                                        .capacity
                                        .as_ref()
                                        .and_then(SpaceCount::to_u128)
                                        .unwrap_or_else(|| remaining.saturating_add(1));
                                    if steps > remaining {
                                        return Ok(DependentSpaceMetrics {
                                            rank: self.axes.len(),
                                            shape: None,
                                            capacity: None,
                                            cardinality: SpaceCardinality::Unknown {
                                                reason:
                                                    SpaceCardinalityUnknownReason::BudgetExceeded {
                                                        bound: SpaceCount::from(
                                                            inner_steps.saturating_add(steps),
                                                        ),
                                                        limit: budget,
                                                    },
                                            },
                                            enumerated_steps: inner_steps.saturating_add(steps),
                                        });
                                    }
                                    remaining = remaining.saturating_sub(steps);
                                    inner_steps = inner_steps.saturating_add(steps);
                                }
                                match metrics.cardinality {
                                    SpaceCardinality::Exact(count) => count
                                        .to_u128()
                                        .and_then(|v| u64::try_from(v).ok())
                                        .map(|u| SpaceCount::from(u128::from(u))),
                                    SpaceCardinality::Unknown {
                                        reason:
                                            reason @ SpaceCardinalityUnknownReason::BudgetExceeded {
                                                ..
                                            },
                                    } => {
                                        return Ok(DependentSpaceMetrics {
                                            rank: self.axes.len(),
                                            shape: None,
                                            capacity: None,
                                            cardinality: SpaceCardinality::Unknown { reason },
                                            enumerated_steps: inner_steps,
                                        });
                                    }
                                    SpaceCardinality::Unknown { .. } => None,
                                }
                            }
                            _ => None,
                        }
                    }
                };
                match extent {
                    Some(count) => {
                        if let Some(u) = count.to_u128().and_then(|v| u64::try_from(v).ok()) {
                            shape_vec.push(u);
                        } else {
                            all_known = false;
                        }
                        cap = &cap * &count;
                        extents.push(count);
                    }
                    None => all_known = false,
                }
            }
            let predicate = bind_predicate_to_static(&self.predicate, value_bindings, types)?;
            let pred_const = predicate.constant_bool(Some(types));
            let shape = (all_known && shape_vec.len() == self.axes.len()).then_some(shape_vec);
            let capacity = (extents.len() == self.axes.len()).then_some(cap);
            (shape, capacity, pred_const)
        } else {
            (None, None, None)
        };

        if !is_ragged
            && pred_const == Some(true)
            && let Some(cap) = capacity.clone()
        {
            return Ok(DependentSpaceMetrics {
                rank: self.axes.len(),
                shape,
                capacity: Some(cap.clone()),
                cardinality: SpaceCardinality::Exact(cap),
                enumerated_steps: inner_steps,
            });
        }
        if !is_ragged && pred_const == Some(false) {
            return Ok(DependentSpaceMetrics {
                rank: self.axes.len(),
                shape,
                capacity,
                cardinality: SpaceCardinality::Exact(SpaceCount::ZERO),
                enumerated_steps: inner_steps,
            });
        }

        let mut env = value_bindings.clone();
        let mut steps: u128 = inner_steps;
        let mut admitted: u128 = 0;
        let exceeded = !count_ragged_members(
            &self.axes,
            0,
            &self.predicate,
            &mut env,
            types,
            budget,
            &mut steps,
            &mut admitted,
        )?;
        let cardinality = if exceeded {
            SpaceCardinality::Unknown {
                reason: SpaceCardinalityUnknownReason::BudgetExceeded {
                    bound: SpaceCount::from(steps),
                    limit: budget,
                },
            }
        } else {
            SpaceCardinality::Exact(SpaceCount::from(admitted))
        };
        Ok(DependentSpaceMetrics {
            rank: self.axes.len(),
            shape,
            capacity,
            cardinality,
            enumerated_steps: steps,
        })
    }
}

/// Evaluate a [`SpaceBoundExpr`] against concrete binder values and [`TypeTable`] metadata.
///
/// # Errors
/// Returns [`SpaceDependentEvalError`] if a binder is missing, a projection targets a
/// non-point or un-normalized method, or an arithmetic/type error occurs.
pub fn eval_space_bound_expr(
    expr: &SpaceBoundExpr,
    bindings: &FxHashMap<DefId, SpaceAxisValue>,
    types: &TypeTable,
) -> Result<SpaceAxisValue, SpaceDependentEvalError> {
    match expr {
        SpaceBoundExpr::Value(val) => Ok(resolve_predicate_value(val, Some(types))?),
        SpaceBoundExpr::Binder(binder) => {
            let val = bindings
                .get(&binder.def_id())
                .ok_or_else(|| SpaceDependentEvalError::MissingBinder(binder.def_id()))?;
            Ok(resolve_predicate_value(val, Some(types))?)
        }
        SpaceBoundExpr::Projection { binder, steps, .. } => {
            let mut current = bindings
                .get(&binder.def_id())
                .cloned()
                .ok_or_else(|| SpaceDependentEvalError::MissingBinder(binder.def_id()))?;
            for step in steps {
                let SpaceAxisValue::Point(point) = current else {
                    return Err(SpaceDependentEvalError::TypeMismatch);
                };
                match step {
                    SpacePredicateProjectionStep::Axis { order, .. } => {
                        current = point
                            .coordinates
                            .get(*order as usize)
                            .cloned()
                            .ok_or(SpaceDependentEvalError::InvalidAxis(*order))?;
                    }
                    SpacePredicateProjectionStep::Method { order, .. } => {
                        let space_def_id = point_base_space_def(&point.space)
                            .ok_or(SpaceDependentEvalError::UnsupportedDomain)?;
                        let body = types
                            .space_method_body(space_def_id, *order)
                            .ok_or(SpaceDependentEvalError::UnsupportedDomain)?;
                        current = eval_predicate_expr(body, &point.coordinates, Some(types))?;
                    }
                }
            }
            Ok(resolve_predicate_value(&current, Some(types))?)
        }
        SpaceBoundExpr::Unary { op, operand } => {
            let val = eval_space_bound_expr(operand, bindings, types)?;
            match (op, val) {
                (SpacePredicateUnOp::Not, SpaceAxisValue::Bool(b)) => Ok(SpaceAxisValue::Bool(!b)),
                (SpacePredicateUnOp::Neg, SpaceAxisValue::Int(v)) => v
                    .checked_neg()
                    .map(SpaceAxisValue::Int)
                    .ok_or(SpaceDependentEvalError::Overflow),
                (SpacePredicateUnOp::Neg, SpaceAxisValue::FloatBits(bits)) => {
                    let negated = -f64::from_bits(bits);
                    if negated.is_finite() {
                        Ok(SpaceAxisValue::FloatBits(
                            SpaceAxisValue::canonical_f64_bits(negated),
                        ))
                    } else {
                        Err(SpaceDependentEvalError::Overflow)
                    }
                }
                (SpacePredicateUnOp::BitNot, SpaceAxisValue::Int(v)) => Ok(SpaceAxisValue::Int(!v)),
                _ => Err(SpaceDependentEvalError::TypeMismatch),
            }
        }
        SpaceBoundExpr::Binary { op, lhs, rhs } => match op {
            SpacePredicateBinOp::And => {
                let SpaceAxisValue::Bool(lb) = eval_space_bound_expr(lhs, bindings, types)? else {
                    return Err(SpaceDependentEvalError::TypeMismatch);
                };
                if !lb {
                    return Ok(SpaceAxisValue::Bool(false));
                }
                let SpaceAxisValue::Bool(rb) = eval_space_bound_expr(rhs, bindings, types)? else {
                    return Err(SpaceDependentEvalError::TypeMismatch);
                };
                Ok(SpaceAxisValue::Bool(rb))
            }
            SpacePredicateBinOp::Or => {
                let SpaceAxisValue::Bool(lb) = eval_space_bound_expr(lhs, bindings, types)? else {
                    return Err(SpaceDependentEvalError::TypeMismatch);
                };
                if lb {
                    return Ok(SpaceAxisValue::Bool(true));
                }
                let SpaceAxisValue::Bool(rb) = eval_space_bound_expr(rhs, bindings, types)? else {
                    return Err(SpaceDependentEvalError::TypeMismatch);
                };
                Ok(SpaceAxisValue::Bool(rb))
            }
            _ => {
                let lval = eval_space_bound_expr(lhs, bindings, types)?;
                let rval = eval_space_bound_expr(rhs, bindings, types)?;
                Ok(eval_predicate_binary(*op, &lval, &rval, Some(types))?)
            }
        },
        SpaceBoundExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => {
            if *step == 0 {
                return Err(SpaceDependentEvalError::DivideByZero);
            }
            let SpaceAxisValue::Int(v) = eval_space_bound_expr(value, bindings, types)? else {
                return Err(SpaceDependentEvalError::TypeMismatch);
            };
            let SpaceAxisValue::Int(lo) = eval_space_bound_expr(start, bindings, types)? else {
                return Err(SpaceDependentEvalError::TypeMismatch);
            };
            let SpaceAxisValue::Int(hi) = eval_space_bound_expr(end, bindings, types)? else {
                return Err(SpaceDependentEvalError::TypeMismatch);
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
        SpaceBoundExpr::InList {
            value,
            elements,
            negated,
        } => {
            let candidate = eval_space_bound_expr(value, bindings, types)?;
            let mut found = false;
            for elem in elements {
                let elem_val = eval_space_bound_expr(elem, bindings, types)?;
                if values_equal(&candidate, &elem_val, Some(types))? {
                    found = true;
                    break;
                }
            }
            Ok(SpaceAxisValue::Bool(if *negated { !found } else { found }))
        }
    }
}

fn point_base_space_def(space: &SpaceRef) -> Option<DefId> {
    match space {
        SpaceRef::Named(def_id) => Some(*def_id),
        SpaceRef::Specialize { base, .. }
        | SpaceRef::Refine { base, .. }
        | SpaceRef::Apply { base, .. } => point_base_space_def(base),
        SpaceRef::Mapping { .. }
        | SpaceRef::Binder { .. }
        | SpaceRef::Binary { .. }
        | SpaceRef::Relation { .. } => None,
    }
}

fn instantiate_axis_domain(
    axis: &DependentAxisSpec,
    bindings: &FxHashMap<DefId, SpaceAxisValue>,
    types: &TypeTable,
) -> Result<SpaceAxisDomain, SpaceDependentEvalError> {
    match &axis.domain {
        DependentAxisDomain::Values(exprs) => {
            let mut values = Vec::with_capacity(exprs.len());
            for expr in exprs {
                let val = eval_space_bound_expr(expr, bindings, types)?;
                check_value_in_axis_type(axis.name, axis.ty, &val, types)?;
                values.push(val);
            }
            let domain = SpaceAxisDomain::Values(values);
            if let Some((_, dup)) = domain.find_static_duplicate(types) {
                return Err(SpaceDependentEvalError::DuplicateCoordinate {
                    axis_name: axis.name,
                    value: dup,
                });
            }
            Ok(domain)
        }
        DependentAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => {
            let start_val = eval_space_bound_expr(start, bindings, types)?;
            let end_val = eval_space_bound_expr(end, bindings, types)?;
            let (SpaceAxisValue::Int(lo), SpaceAxisValue::Int(hi)) = (start_val, end_val) else {
                return Err(SpaceDependentEvalError::NonIntegerBound);
            };
            if is_unsigned_axis_type(axis.ty, types) {
                if lo < 0 {
                    return Err(SpaceDependentEvalError::NegativeBound(lo));
                }
                if hi < 0 {
                    return Err(SpaceDependentEvalError::NegativeBound(hi));
                }
            }
            if *step == 0 {
                return Err(SpaceDependentEvalError::DivideByZero);
            }
            if lo <= hi && (*inclusive || lo < hi) {
                check_int_in_axis_type(axis.name, axis.ty, lo, types)?;
                let last_check = if *inclusive {
                    hi
                } else {
                    hi.checked_sub(1).ok_or(SpaceDependentEvalError::Overflow)?
                };
                if lo <= last_check {
                    check_int_in_axis_type(axis.name, axis.ty, last_check, types)?;
                }
            }
            Ok(SpaceAxisDomain::IntRange {
                start: SpaceAxisValue::Int(lo),
                end: SpaceAxisValue::Int(hi),
                inclusive: *inclusive,
                step: *step,
            })
        }
        DependentAxisDomain::Space(source) => Ok(SpaceAxisDomain::Space(source.clone())),
    }
}

fn bind_predicate_to_static(
    expr: &SpaceBoundExpr,
    bindings: &FxHashMap<DefId, SpaceAxisValue>,
    types: &TypeTable,
) -> Result<SpacePredicateExpr, SpaceDependentEvalError> {
    if !expr.references_any_axis() {
        let val = eval_space_bound_expr(expr, bindings, types)?;
        return Ok(SpacePredicateExpr::Value(val));
    }
    Ok(match expr {
        SpaceBoundExpr::Value(val) => {
            SpacePredicateExpr::Value(resolve_predicate_value(val, Some(types))?)
        }
        SpaceBoundExpr::Binder(SpaceBoundBinder::ValueParam { def_id, .. }) => {
            let val = bindings
                .get(def_id)
                .ok_or(SpaceDependentEvalError::MissingBinder(*def_id))?;
            SpacePredicateExpr::Value(resolve_predicate_value(val, Some(types))?)
        }
        SpaceBoundExpr::Binder(SpaceBoundBinder::Axis { order, .. }) => {
            SpacePredicateExpr::Axis(*order)
        }
        SpaceBoundExpr::Projection {
            binder: SpaceBoundBinder::ValueParam { .. },
            ..
        } => {
            let val = eval_space_bound_expr(expr, bindings, types)?;
            SpacePredicateExpr::Value(val)
        }
        SpaceBoundExpr::Projection {
            binder: SpaceBoundBinder::Axis { order, .. },
            steps,
            ty,
        } => SpacePredicateExpr::Projection {
            axis: *order,
            steps: steps.clone(),
            ty: *ty,
        },
        SpaceBoundExpr::Unary { op, operand } => SpacePredicateExpr::Unary {
            op: *op,
            operand: Box::new(bind_predicate_to_static(operand, bindings, types)?),
        },
        SpaceBoundExpr::Binary { op, lhs, rhs } => SpacePredicateExpr::Binary {
            op: *op,
            lhs: Box::new(bind_predicate_to_static(lhs, bindings, types)?),
            rhs: Box::new(bind_predicate_to_static(rhs, bindings, types)?),
        },
        SpaceBoundExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => SpacePredicateExpr::InRange {
            value: Box::new(bind_predicate_to_static(value, bindings, types)?),
            start: Box::new(bind_predicate_to_static(start, bindings, types)?),
            end: Box::new(bind_predicate_to_static(end, bindings, types)?),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        },
        SpaceBoundExpr::InList {
            value,
            elements,
            negated,
        } => {
            let mut bound = Vec::with_capacity(elements.len());
            for elem in elements {
                bound.push(bind_predicate_to_static(elem, bindings, types)?);
            }
            SpacePredicateExpr::InList {
                value: Box::new(bind_predicate_to_static(value, bindings, types)?),
                elements: bound,
                negated: *negated,
            }
        }
    })
}

fn is_unsigned_axis_type(ty: TypeId, types: &TypeTable) -> bool {
    let (_, inner) = types.peel_access_marker(ty);
    match types.get(inner) {
        Type::Primitive(Primitive::Unsigned) => true,
        Type::SizedNumeric(Primitive::Int, width) => width.is_unsigned_int(),
        _ => false,
    }
}

fn check_value_in_axis_type(
    axis_name: LexSymbol,
    ty: TypeId,
    val: &SpaceAxisValue,
    types: &TypeTable,
) -> Result<(), SpaceDependentEvalError> {
    if let SpaceAxisValue::Int(v) = val {
        check_int_in_axis_type(axis_name, ty, *v, types)?;
    }
    Ok(())
}

fn check_int_in_axis_type(
    axis_name: LexSymbol,
    ty: TypeId,
    value: i128,
    types: &TypeTable,
) -> Result<(), SpaceDependentEvalError> {
    if !value_fits_axis_type(types, ty, value) {
        return Err(SpaceDependentEvalError::ValueOutOfTypeRange {
            axis_name,
            value,
            ty,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn count_ragged_members(
    axes: &[DependentAxisSpec],
    depth: usize,
    predicate: &SpaceBoundExpr,
    env: &mut FxHashMap<DefId, SpaceAxisValue>,
    types: &TypeTable,
    budget: u128,
    steps: &mut u128,
    admitted: &mut u128,
) -> Result<bool, SpaceDependentEvalError> {
    if depth == axes.len() {
        let SpaceAxisValue::Bool(ok) = eval_space_bound_expr(predicate, env, types)? else {
            return Err(SpaceDependentEvalError::NonBooleanResult);
        };
        if ok {
            *admitted = admitted
                .checked_add(1)
                .ok_or(SpaceDependentEvalError::Overflow)?;
        }
        return Ok(true);
    }

    let axis = &axes[depth];
    let domain = instantiate_axis_domain(axis, env, types)?;
    let values = enumerate_axis_domain_values(&domain, types, budget, steps)?;
    let Some(values) = values else {
        return Ok(false);
    };
    for value in values {
        *steps = steps
            .checked_add(1)
            .ok_or(SpaceDependentEvalError::Overflow)?;
        if *steps > budget {
            return Ok(false);
        }
        env.insert(axis.def_id, value);
        if !count_ragged_members(
            axes,
            depth + 1,
            predicate,
            env,
            types,
            budget,
            steps,
            admitted,
        )? {
            env.remove(&axis.def_id);
            return Ok(false);
        }
    }
    env.remove(&axis.def_id);
    Ok(true)
}

fn enumerate_axis_domain_values(
    domain: &SpaceAxisDomain,
    types: &TypeTable,
    budget: u128,
    steps: &mut u128,
) -> Result<Option<Vec<SpaceAxisValue>>, SpaceDependentEvalError> {
    match domain {
        SpaceAxisDomain::Values(values) => {
            if (*steps).saturating_add(values.len() as u128) > budget {
                return Ok(None);
            }
            Ok(Some(values.clone()))
        }
        SpaceAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => {
            let (Some(lo), Some(hi)) = (start.as_i128(types), end.as_i128(types)) else {
                return Err(SpaceDependentEvalError::NonIntegerBound);
            };
            if *step == 0 {
                return Err(SpaceDependentEvalError::DivideByZero);
            }
            let step_i = i128::from(*step);
            let mut out = Vec::new();
            let mut cur = lo;
            while if *inclusive { cur <= hi } else { cur < hi } {
                if (out.len() as u128).saturating_add(*steps) >= budget {
                    return Ok(None);
                }
                out.push(SpaceAxisValue::Int(cur));
                match cur.checked_add(step_i) {
                    Some(next) => cur = next,
                    None => break,
                }
            }
            Ok(Some(out))
        }
        SpaceAxisDomain::Space(source_ref) => {
            let Some(inner) = types.resolve_space_ref_domain_readonly(source_ref)? else {
                return Err(SpaceDependentEvalError::UnsupportedDomain);
            };
            let Some(capacity) = inner.capacity(types)? else {
                return Err(SpaceDependentEvalError::UnsupportedDomain);
            };
            let total = capacity
                .to_u128()
                .ok_or(SpaceDependentEvalError::Overflow)?;
            if total > budget {
                return Ok(None);
            }
            let codec = inner
                .coordinate_codec(types)
                .map_err(|_| SpaceDependentEvalError::UnsupportedDomain)?;
            let mut out = Vec::new();
            for pos in 0..total {
                let point = codec
                    .decode_position(DensePosition(pos))
                    .map_err(|_| SpaceDependentEvalError::UnsupportedDomain)?;
                if point.is_member {
                    out.push(SpaceAxisValue::Point(crate::SpacePointValue {
                        space: source_ref.clone(),
                        coordinates: point.coordinates,
                    }));
                }
            }
            Ok(Some(out))
        }
    }
}

/// Maximum number of base-fiber prefix entries allowed when building or streaming
/// a bounded dependent sum (`∑ t ∈ B { F(t) }`) layout (`#4426`).
pub const DEPENDENT_SUM_PREFIX_BUDGET: usize = 4096;

/// Errors raised when constructing or querying a bounded dependent sum prefix table (`#4426`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DependentSumError {
    /// Base fiber count exceeded [`DEPENDENT_SUM_PREFIX_BUDGET`] (or caller limit).
    PrefixBudgetExceeded {
        /// Requested number of base fibers.
        fibers: usize,
        /// Configured maximum number of base fibers.
        budget: usize,
    },
    /// Cumulative prefix offset overflowed `u128` (or `i64` for host-indexed sums).
    PrefixOverflow,
    /// Global ordinal was at or past the end of the dependent sum.
    OutOfRange {
        /// Requested global ordinal.
        ordinal: u128,
        /// Total admitted member count across all fibers.
        total: u128,
    },
    /// Base ordinal or local fiber ordinal was invalid (e.g., empty fiber or past-end local ordinal).
    InvalidBaseMemberPairing {
        /// Base fiber ordinal.
        base_ordinal: usize,
        /// Requested local ordinal inside the fiber.
        local_ordinal: u128,
        /// Admitted member count of the fiber (when `base_ordinal` is in range).
        fiber_len: Option<u128>,
    },
    /// Prefix table invariants were violated.
    UnsupportedDomain,
}

/// Bounded prefix-offset table for a finite dependent sum (`∑ t ∈ B { F(t) }`) (`#4426`).
///
/// `offsets` has length `fiber_count + 1` with `offsets[0] == 0`,
/// `offsets[k + 1] == offsets[k] + |F(b_k)|`, and `offsets[fiber_count] == total`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependentSumPrefixTable {
    offsets: Vec<u128>,
}

impl DependentSumPrefixTable {
    /// Build a prefix table from per-fiber admitted counts, enforcing `max_entries`
    /// and checked `u128` prefix addition.
    ///
    /// # Errors
    /// Returns [`DependentSumError::PrefixBudgetExceeded`] when `fiber_counts.len() > max_entries`,
    /// or [`DependentSumError::PrefixOverflow`] when cumulative addition overflows `u128`.
    pub fn from_fiber_counts(
        fiber_counts: &[u128],
        max_entries: usize,
    ) -> Result<Self, DependentSumError> {
        if fiber_counts.len() > max_entries {
            return Err(DependentSumError::PrefixBudgetExceeded {
                fibers: fiber_counts.len(),
                budget: max_entries,
            });
        }
        let mut offsets = Vec::with_capacity(fiber_counts.len() + 1);
        offsets.push(0);
        let mut running: u128 = 0;
        for &count in fiber_counts {
            running = running
                .checked_add(count)
                .ok_or(DependentSumError::PrefixOverflow)?;
            offsets.push(running);
        }
        Ok(Self { offsets })
    }

    /// Build a prefix table enforcing both `max_entries` and signed `i64` host-index range.
    ///
    /// # Errors
    /// Returns [`DependentSumError::PrefixBudgetExceeded`] or [`DependentSumError::PrefixOverflow`].
    pub fn from_fiber_counts_i64(
        fiber_counts: &[u128],
        max_entries: usize,
    ) -> Result<Self, DependentSumError> {
        let table = Self::from_fiber_counts(fiber_counts, max_entries)?;
        if table.total() > i64::MAX as u128 {
            return Err(DependentSumError::PrefixOverflow);
        }
        Ok(table)
    }

    /// Total admitted member count across all fibers.
    #[must_use]
    pub fn total(&self) -> u128 {
        self.offsets.last().copied().unwrap_or(0)
    }

    /// Prefix offsets slice (`len == fiber_count + 1`).
    #[must_use]
    pub fn offsets(&self) -> &[u128] {
        &self.offsets
    }

    /// Recover `(base_ordinal, local_ordinal)` for `global_ordinal`, skipping empty fibers.
    ///
    /// # Errors
    /// Returns [`DependentSumError::OutOfRange`] when `global_ordinal >= self.total()`.
    pub fn lookup(&self, global_ordinal: u128) -> Result<(usize, u128), DependentSumError> {
        let total = self.total();
        if global_ordinal >= total {
            return Err(DependentSumError::OutOfRange {
                ordinal: global_ordinal,
                total,
            });
        }
        // Binary search for the rightmost offset <= global_ordinal; because empty fibers
        // duplicate offsets, `partition_point(|&o| o <= g) - 1` always lands on a nonempty fiber.
        let idx = self.offsets.partition_point(|&off| off <= global_ordinal) - 1;
        Ok((idx, global_ordinal - self.offsets[idx]))
    }

    /// Compute the compact global ordinal for `(base_ordinal, local_ordinal)`.
    ///
    /// # Errors
    /// Returns [`DependentSumError::InvalidBaseMemberPairing`] when `base_ordinal` is out
    /// of range, the fiber is empty, or `local_ordinal >= fiber_len`.
    pub fn inverse(
        &self,
        base_ordinal: usize,
        local_ordinal: u128,
    ) -> Result<u128, DependentSumError> {
        if base_ordinal + 1 >= self.offsets.len() {
            return Err(DependentSumError::InvalidBaseMemberPairing {
                base_ordinal,
                local_ordinal,
                fiber_len: None,
            });
        }
        let start = self.offsets[base_ordinal];
        let end = self.offsets[base_ordinal + 1];
        let fiber_len = end - start;
        if local_ordinal >= fiber_len {
            return Err(DependentSumError::InvalidBaseMemberPairing {
                base_ordinal,
                local_ordinal,
                fiber_len: Some(fiber_len),
            });
        }
        start
            .checked_add(local_ordinal)
            .ok_or(DependentSumError::PrefixOverflow)
    }
}

/// Convert a normalized [`SpaceBoundExpr`] into an [`IndexId`] when it uses only
/// compile-time integer leaves and linear `size` arithmetic.
#[must_use]
pub fn bound_expr_to_size_index(expr: &SpaceBoundExpr, types: &mut TypeTable) -> Option<IndexId> {
    match expr {
        SpaceBoundExpr::Value(SpaceAxisValue::Int(val)) => {
            let n = u64::try_from(*val).ok()?;
            Some(types.intern_index(IndexExpr::Literal(n)))
        }
        SpaceBoundExpr::Value(SpaceAxisValue::SizeExpr(id)) => Some(*id),
        SpaceBoundExpr::Binary { op, lhs, rhs } => match op {
            SpacePredicateBinOp::Add => {
                let l = bound_expr_to_size_index(lhs, types)?;
                let r = bound_expr_to_size_index(rhs, types)?;
                add_index_terms(types, l, r).ok()
            }
            SpacePredicateBinOp::Sub => {
                let l = bound_expr_to_size_index(lhs, types)?;
                let r = bound_expr_to_size_index(rhs, types)?;
                subtract_index_terms(types, l, r).ok()
            }
            SpacePredicateBinOp::Mul => {
                if let Some(f) = rhs.as_const_i128(types).and_then(|v| u64::try_from(v).ok()) {
                    let base = bound_expr_to_size_index(lhs, types)?;
                    scale_index(types, base, f).ok()
                } else if let Some(f) = lhs.as_const_i128(types).and_then(|v| u64::try_from(v).ok())
                {
                    let base = bound_expr_to_size_index(rhs, types)?;
                    scale_index(types, base, f).ok()
                } else {
                    None
                }
            }
            SpacePredicateBinOp::Div => {
                let d = rhs
                    .as_const_i128(types)
                    .and_then(|v| u64::try_from(v).ok())?;
                let num = bound_expr_to_size_index(lhs, types)?;
                divide_index_exact(types, num, d).ok()
            }
            _ => None,
        },
        _ => None,
    }
}
