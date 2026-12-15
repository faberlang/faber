//! Structured index identities for sizes, capacities, and tensor shapes.
//!
//! Semantic lowering stores [`IndexExpr`] nodes in the index arena of [`crate::TypeTable`].
//! Expressions name constants, size parameters, runtime origins, arithmetic obligations, or
//! inference holes; a tuple gives ordered shape axes. This module owns term construction,
//! concrete evaluation, broadcast-cotangent axis selection, and explicit-size spellings.
//! Solving inference, proving runtime relations, and emitting checks belong to consumers.
//!
//! Every handle and nested handle must refer into the supplied table, with acyclic arithmetic
//! edges. Symbols need the corresponding interner; local runtime-expression IDs need their
//! originating HIR/call context. Helpers do not validate these namespaces. Invalid handles
//! can panic, and cycles are not detected. Concrete arithmetic errors are returned without
//! diagnostics; unknown scalar leaves remain `None`, never an invented extent. Mutating
//! helpers append arena nodes and do not roll back on error. No I/O occurs here.
//!
//! Keep `Unspecified` (omitted shape) distinct from an empty tuple (known rank zero).
//! `radix-semantic` consumes these terms for shape checking; MIR lowering carries runtime
//! extent identities into executable shape checks rather than reparsing display strings.

use crate::DefId;
use radix_lexer::Symbol as LexSymbol;
use serde::{Deserialize, Serialize};

/// Table-local handle into the index arena of a [`crate::TypeTable`].
///
/// The public `u32` field is an arena offset, not a portable shape identity. Construction
/// does not check bounds. Equal offsets from unrelated tables need not denote equal terms;
/// use the matching table's structural comparison when comparing separately stored terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexId(pub u32);

/// Identity of an index inference metavariable within its inference context.
///
/// The public numeric field names a hole, not an [`IndexId`] arena entry or a known extent.
/// Solvers must preserve its namespace when substituting or merging terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexVar(pub u32);

/// Origin of one dimension whose value is supplied at runtime.
///
/// The variants distinguish scalar dimension values from axes read from
/// tensor carriers. HIR-local expression and call-argument identities stay
/// local to one analyzed unit; function-parameter identities use declaration
/// order so public callable shapes can cross module boundaries without
/// serializing producer-local `DefId`s.
///
/// Numeric parameter/argument positions and axis indices are zero-based. Field paths are
/// ordered outer-to-inner symbols from the matching interner; an empty path has no field
/// projection. This enum records origins but neither reads a value nor checks axis bounds.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuntimeExtentId {
    /// A scalar runtime binding whose integer value is an extent.
    ScalarBinding(DefId),
    /// A scalar function argument used directly as a dimension, in parameter
    /// declaration order (`parameter`, zero-based). This form is portable across module
    /// interfaces when the callable parameter order is preserved.
    ScalarParameter { parameter: u32 },
    /// Axis `axis` of the tensor named by `binding`, both in the analyzed unit's context.
    TensorBindingAxis { binding: DefId, axis: u32 },
    /// An axis read from a tensor field rooted at a record-valued binding.
    TensorFieldAxis {
        /// Root record binding in the analyzed definition namespace.
        binding: DefId,
        /// Ordered outer-to-inner field path in the accompanying interner.
        fields: Vec<LexSymbol>,
        /// Zero-based axis of the tensor reached by the field path.
        axis: u32,
    },
    /// Scalar HIR node `expression` used as an extent, local to one analyzed unit.
    ScalarExpression { expression: u32 },
    /// Axis `axis` read from HIR tensor expression `expression`, local to one unit.
    ExpressionAxis { expression: u32, axis: u32 },
    /// An axis read from a tensor field inside an expression-produced record.
    ExpressionFieldAxis {
        /// Root HIR expression identity in the originating analyzed unit.
        expression: u32,
        /// Ordered outer-to-inner field path in the accompanying interner.
        fields: Vec<LexSymbol>,
        /// Zero-based axis of the tensor reached by the field path.
        axis: u32,
    },
    /// Axis `axis` of call argument `argument`, after evaluation in that call's context.
    CallArgumentAxis { argument: u32, axis: u32 },
    /// Axis `axis` of the first element of call argument `argument`, a list of tensors.
    CallArgumentElementAxis { argument: u32, axis: u32 },
    /// An axis of a tensor field inside a call's already-evaluated argument.
    CallArgumentFieldAxis {
        /// Zero-based position in this call's evaluated argument list.
        argument: u32,
        /// Ordered outer-to-inner field path in the accompanying interner.
        fields: Vec<LexSymbol>,
        /// Zero-based axis of the tensor reached by the field path.
        axis: u32,
    },
    /// Axis `axis` of formal tensor `parameter`, in function declaration order.
    FunctionParameterAxis { parameter: u32, axis: u32 },
    /// An axis of a tensor field reached from a formal record parameter.
    FunctionParameterFieldAxis {
        /// Zero-based position in the function's declaration-ordered parameters.
        parameter: u32,
        /// Ordered outer-to-inner field path in the accompanying interner.
        fields: Vec<LexSymbol>,
        /// Zero-based axis of the tensor reached by the field path.
        axis: u32,
    },
    /// Axis `axis` of the first element of formal `list<tensor<..>>` parameter `parameter`, in
    /// function declaration order. It carries a size that appears only inside the element type
    /// of a list parameter. Reading it needs a non-empty list.
    FunctionParameterElementAxis { parameter: u32, axis: u32 },
    /// Axis `axis` of the first element of the list named by `binding`, in the analyzed unit's
    /// context: the binding-based counterpart of [`Self::FunctionParameterElementAxis`].
    TensorBindingElementAxis { binding: DefId, axis: u32 },
}

/// A natural-number index term in the semantic type system.
///
/// Tuple nodes represent rank-n shapes (`[N, M]`). An empty tuple is rank-0
/// (`tensor<T, []>`). [`IndexExpr::Unspecified`] is an internal bridge for
/// omitted `tensor<T>` shapes, not a known rank-zero shape. Arithmetic may be symbolic;
/// direct construction does not enforce positive divisors or valid natural results.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexExpr {
    /// Compile-time natural literal, including `0`.
    Literal(u64),
    /// Declared size parameter from `magnitudo N` in a generic parameter list.
    Param(LexSymbol),
    /// Runtime-origin extent whose identity points at a scalar or carrier axis.
    Runtime(RuntimeExtentId),
    /// Length constrained to the inclusive interval `[min, max]`; `None` has no upper bound.
    /// `inclusive` retains whether the authored high endpoint used `…` or `‥` for emission.
    /// This is a shape fact, not a statically evaluable dimension.
    LengthRange {
        min: u64,
        max: Option<u64>,
        inclusive: bool,
    },
    /// Add a signed constant to another natural-number term.
    ///
    /// The term remains symbolic while its base is unknown. Evaluation reports
    /// a negative or overflowing natural when the base becomes concrete. `base` is a
    /// same-table scalar term; `offset` is a signed additive constant.
    Affine { base: IndexId, offset: i128 },
    /// Divide a term by a positive natural constant, requiring exact division
    /// whenever the numerator is known. `numerator` is a same-table scalar term and
    /// `divisor` must be nonzero; direct variant construction can violate this requirement.
    Divide { numerator: IndexId, divisor: u64 },
    /// Ordered axis terms; an empty vector is a known rank-zero shape.
    Tuple(Vec<IndexId>),
    /// Inference hole whose constraints and eventual substitution belong to the solver.
    Infer(IndexVar),
    /// Internal sentinel for an omitted shape; not a scalar extent or an inference proof.
    Unspecified,
    /// Sum of two natural-number index terms (`S + E`, `S + E + M`).
    /// Appended to preserve earlier serialized discriminants.
    Add { lhs: IndexId, rhs: IndexId },
    /// Difference of two natural-number index terms (`W - S`).
    /// Appended to preserve earlier serialized discriminants.
    Subtract { lhs: IndexId, rhs: IndexId },
    /// Multiply a natural-number index term by a positive natural constant (`32 * N`).
    /// Appended to preserve earlier serialized discriminants.
    Scale { base: IndexId, factor: u64 },
}

/// Failure while evaluating or constructing natural-number index arithmetic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexArithmeticError {
    /// The division term or requested operation has a zero divisor.
    DivideByZero,
    /// A concrete affine result is below zero.
    Negative,
    /// A known numerator is not exactly divisible by its divisor.
    NonIntegral,
    /// A combined signed offset or concrete natural result exceeds its carrier range.
    Overflow,
    /// The term is a tuple shape or the unspecified bridge, not one dimension.
    NotScalar,
}

/// Evaluate an index term when all of its leaves are statically known.
///
/// Returns `Ok(None)` for parameters, runtime extents, and inference holes.
/// Exact division and natural-number range are checked for concrete terms. A zero divisor
/// is rejected even if its numerator is symbolic. Unknown bases defer their affine-range
/// checks until a later evaluation; `Ok(None)` is not proof that every instantiation is valid.
///
/// The root and all visited children must be valid same-table handles with acyclic edges.
///
/// # Errors
/// Returns an error for non-scalar terms, negative or overflowing extents,
/// division by zero, or a non-integral quotient.
///
/// # Panics
/// Panics for an out-of-bounds visited index. Cyclic terms are not detected.
pub fn evaluate_index_dimension(
    index_id: IndexId,
    types: &crate::TypeTable,
) -> Result<Option<u64>, IndexArithmeticError> {
    match types.get_index(index_id) {
        IndexExpr::Literal(value) => Ok(Some(*value)),
        IndexExpr::Affine { base, offset } => {
            let Some(base) = evaluate_index_dimension(*base, types)? else {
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
            let Some(numerator) = evaluate_index_dimension(*numerator, types)? else {
                return Ok(None);
            };
            if numerator % *divisor != 0 {
                return Err(IndexArithmeticError::NonIntegral);
            }
            Ok(Some(numerator / *divisor))
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = evaluate_index_dimension(*lhs, types)?;
            let rhs = evaluate_index_dimension(*rhs, types)?;
            let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
                return Ok(None);
            };
            lhs.checked_add(rhs)
                .ok_or(IndexArithmeticError::Overflow)
                .map(Some)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = evaluate_index_dimension(*lhs, types)?;
            let rhs = evaluate_index_dimension(*rhs, types)?;
            let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
                return Ok(None);
            };
            lhs.checked_sub(rhs)
                .ok_or(IndexArithmeticError::Negative)
                .map(Some)
        }
        IndexExpr::Scale { base, factor } => {
            let Some(base) = evaluate_index_dimension(*base, types)? else {
                return Ok(None);
            };
            base.checked_mul(*factor)
                .ok_or(IndexArithmeticError::Overflow)
                .map(Some)
        }
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_) => Ok(None),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified => Err(IndexArithmeticError::NotScalar),
    }
}

/// Add a signed constant to an index term, folding known values and combining
/// adjacent affine offsets.
///
/// Returns a table-local literal for a concrete result, otherwise a structured symbolic
/// term. May append an affine node even if subsequent evaluation fails; there is no rollback.
///
/// # Errors
/// Returns an error for non-scalar terms or invalid concrete arithmetic,
/// including negative or overflowing results.
///
/// # Panics
/// Panics for an out-of-bounds visited index. Arithmetic edges must be acyclic.
pub fn add_index_constant(
    types: &mut crate::TypeTable,
    base: IndexId,
    amount: i128,
) -> Result<IndexId, IndexArithmeticError> {
    let term = compose_index_affine_constant(types, base, amount)?;
    match evaluate_index_dimension(term, types)? {
        Some(value) => Ok(types.intern_index(IndexExpr::Literal(value))),
        None => Ok(term),
    }
}

/// Compose an affine offset without validating intermediate natural range.
///
/// Surface `Figura` is an unbounded constant expression whose final dimension
/// must be natural: `0 - 1 + 1` is therefore zero, while `0 - 1` is invalid.
/// Lowerers use this helper across a complete additive chain, then call
/// [`evaluate_index_dimension`] once at the expression boundary. Division
/// remains a separate exactness boundary. This helper combines at most the outer affine
/// node with `amount`; it does not evaluate the resulting natural or recursively normalize
/// arbitrary manually constructed chains. Zero combined offset returns the base unchanged;
/// otherwise a new arena term is appended.
///
/// # Errors
/// Returns an error for a tuple/unspecified base after peeling the outer affine node,
/// or an overflowing combined `i128` offset.
///
/// # Panics
/// Panics if the base or peeled base handle is outside the supplied table.
pub fn compose_index_affine_constant(
    types: &mut crate::TypeTable,
    base: IndexId,
    amount: i128,
) -> Result<IndexId, IndexArithmeticError> {
    let (base, amount) = match types.get_index(base) {
        IndexExpr::Affine {
            base: affine_base,
            offset: previous,
        } => (
            *affine_base,
            previous
                .checked_add(amount)
                .ok_or(IndexArithmeticError::Overflow)?,
        ),
        _ => (base, amount),
    };
    if matches!(
        types.get_index(base),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified
    ) {
        return Err(IndexArithmeticError::NotScalar);
    }
    if amount == 0 {
        Ok(base)
    } else {
        Ok(types.intern_index(IndexExpr::Affine {
            base,
            offset: amount,
        }))
    }
}

/// Add two scalar index terms, folding concrete operands and normalizing literal
/// offsets onto [`IndexExpr::Affine`].
///
/// # Errors
/// Returns an error for non-scalar operands or concrete arithmetic overflow.
pub fn add_index_terms(
    types: &mut crate::TypeTable,
    lhs: IndexId,
    rhs: IndexId,
) -> Result<IndexId, IndexArithmeticError> {
    if matches!(
        types.get_index(lhs),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified
    ) || matches!(
        types.get_index(rhs),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified
    ) {
        return Err(IndexArithmeticError::NotScalar);
    }
    if let IndexExpr::Literal(c) = types.get_index(rhs) {
        return add_index_constant(types, lhs, i128::from(*c));
    }
    if let IndexExpr::Literal(c) = types.get_index(lhs) {
        return add_index_constant(types, rhs, i128::from(*c));
    }
    let term = types.intern_index(IndexExpr::Add { lhs, rhs });
    match evaluate_index_dimension(term, types)? {
        Some(value) => Ok(types.intern_index(IndexExpr::Literal(value))),
        None => Ok(term),
    }
}

/// Subtract one scalar index term from another, folding concrete operands and
/// normalizing a literal right-hand side onto [`IndexExpr::Affine`].
///
/// # Errors
/// Returns an error for non-scalar operands or a concrete negative/overflowing result.
pub fn subtract_index_terms(
    types: &mut crate::TypeTable,
    lhs: IndexId,
    rhs: IndexId,
) -> Result<IndexId, IndexArithmeticError> {
    if matches!(
        types.get_index(lhs),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified
    ) || matches!(
        types.get_index(rhs),
        IndexExpr::Tuple(_) | IndexExpr::Unspecified
    ) {
        return Err(IndexArithmeticError::NotScalar);
    }
    if let IndexExpr::Literal(c) = types.get_index(rhs) {
        return add_index_constant(types, lhs, -i128::from(*c));
    }
    let term = types.intern_index(IndexExpr::Subtract { lhs, rhs });
    match evaluate_index_dimension(term, types)? {
        Some(value) => Ok(types.intern_index(IndexExpr::Literal(value))),
        None => Ok(term),
    }
}

/// Compare two scalar index terms up to additive commutativity, associativity,
/// and constant folding (for example `S + E + M == M + E + S` and `1 + E + M == E + M + 1`).
#[must_use]
pub fn index_terms_linear_equal(a: IndexId, b: IndexId, types: &crate::TypeTable) -> bool {
    if types.index_equals(a, b) {
        return true;
    }
    let mut terms_a = Vec::new();
    let mut const_a = 0_i128;
    if !collect_linear_terms(a, 1, types, &mut terms_a, &mut const_a) {
        return false;
    }
    let mut terms_b = Vec::new();
    let mut const_b = 0_i128;
    if !collect_linear_terms(b, 1, types, &mut terms_b, &mut const_b) {
        return false;
    }
    if const_a != const_b {
        return false;
    }
    let mut net: Vec<(IndexId, i128)> = Vec::new();
    for (id, coeff) in terms_a {
        add_linear_coeff(&mut net, id, coeff, types);
    }
    for (id, coeff) in terms_b {
        add_linear_coeff(&mut net, id, -coeff, types);
    }
    net.into_iter().all(|(_, coeff)| coeff == 0)
}

/// Return the constant difference when all symbolic linear terms cancel.
#[must_use]
pub fn index_terms_linear_const_delta(
    a: IndexId,
    b: IndexId,
    types: &crate::TypeTable,
) -> Option<i128> {
    let mut terms = Vec::new();
    let mut constant = 0_i128;
    if !collect_linear_terms(a, 1, types, &mut terms, &mut constant)
        || !collect_linear_terms(b, -1, types, &mut terms, &mut constant)
    {
        return None;
    }
    let mut net: Vec<(IndexId, i128)> = Vec::new();
    for (id, coeff) in terms {
        if let Some((_, value)) = net
            .iter_mut()
            .find(|(other, _)| types.index_equals(*other, id))
        {
            *value = value.checked_add(coeff)?;
        } else {
            net.push((id, coeff));
        }
    }
    net.iter().all(|(_, coeff)| *coeff == 0).then_some(constant)
}

fn add_linear_coeff(
    terms: &mut Vec<(IndexId, i128)>,
    id: IndexId,
    delta: i128,
    types: &crate::TypeTable,
) {
    if delta == 0 {
        return;
    }
    if let Some((_, coeff)) = terms
        .iter_mut()
        .find(|(existing, _)| types.index_equals(*existing, id))
    {
        *coeff += delta;
    } else {
        terms.push((id, delta));
    }
}

fn collect_linear_terms(
    id: IndexId,
    sign: i128,
    types: &crate::TypeTable,
    terms: &mut Vec<(IndexId, i128)>,
    constant: &mut i128,
) -> bool {
    match types.get_index(id) {
        IndexExpr::Literal(v) => {
            let Some(scaled) = i128::from(*v).checked_mul(sign) else {
                return false;
            };
            let Some(next) = constant.checked_add(scaled) else {
                return false;
            };
            *constant = next;
            true
        }
        IndexExpr::Affine { base, offset } => {
            let Some(scaled) = offset.checked_mul(sign) else {
                return false;
            };
            let Some(next) = constant.checked_add(scaled) else {
                return false;
            };
            *constant = next;
            collect_linear_terms(*base, sign, types, terms, constant)
        }
        IndexExpr::Add { lhs, rhs } => {
            collect_linear_terms(*lhs, sign, types, terms, constant)
                && collect_linear_terms(*rhs, sign, types, terms, constant)
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let Some(opposite) = sign.checked_neg() else {
                return false;
            };
            collect_linear_terms(*lhs, sign, types, terms, constant)
                && collect_linear_terms(*rhs, opposite, types, terms, constant)
        }
        IndexExpr::Scale { base, factor } => {
            let Some(scaled) = i128::from(*factor).checked_mul(sign) else {
                return false;
            };
            collect_linear_terms(*base, scaled, types, terms, constant)
        }
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::Divide { .. }
        | IndexExpr::Infer(_) => {
            terms.push((id, sign));
            true
        }
        IndexExpr::Tuple(_) | IndexExpr::LengthRange { .. } | IndexExpr::Unspecified => false,
    }
}

/// Scale an index term by a positive constant, folding known literals and nested scales.
///
/// # Errors
/// Returns an error for non-scalar terms or overflowing concrete arithmetic.
pub fn scale_index(
    types: &mut crate::TypeTable,
    base: IndexId,
    factor: u64,
) -> Result<IndexId, IndexArithmeticError> {
    if factor == 1 {
        return Ok(base);
    }
    match evaluate_index_dimension(base, types)? {
        Some(value) => {
            let scaled = value
                .checked_mul(factor)
                .ok_or(IndexArithmeticError::Overflow)?;
            Ok(types.intern_index(IndexExpr::Literal(scaled)))
        }
        None => {
            if let IndexExpr::Scale {
                base: inner,
                factor: inner_factor,
            } = *types.get_index(base)
            {
                let combined = inner_factor
                    .checked_mul(factor)
                    .ok_or(IndexArithmeticError::Overflow)?;
                return Ok(types.intern_index(IndexExpr::Scale {
                    base: inner,
                    factor: combined,
                }));
            }
            Ok(types.intern_index(IndexExpr::Scale { base, factor }))
        }
    }
}

/// Divide an index term by a positive constant, folding known values and
/// retaining a structured exact-division obligation for symbolic terms.
///
/// A symbolic numerator with divisor one is returned unchanged; otherwise success appends
/// a literal or division node. A retained division is an obligation for later substitution
/// or runtime checking, not proof that arbitrary runtime values divide exactly.
///
/// # Errors
/// Returns an error for zero divisors, non-integral quotients, or invalid
/// concrete numerator arithmetic, including a non-scalar numerator.
///
/// # Panics
/// Panics for an out-of-bounds visited index. Arithmetic edges must be acyclic.
pub fn divide_index_exact(
    types: &mut crate::TypeTable,
    numerator: IndexId,
    divisor: u64,
) -> Result<IndexId, IndexArithmeticError> {
    if divisor == 0 {
        return Err(IndexArithmeticError::DivideByZero);
    }
    match evaluate_index_dimension(numerator, types)? {
        Some(value) => {
            if value % divisor != 0 {
                return Err(IndexArithmeticError::NonIntegral);
            }
            Ok(types.intern_index(IndexExpr::Literal(value / divisor)))
        }
        None => {
            if divisor == 1 {
                Ok(numerator)
            } else {
                Ok(types.intern_index(IndexExpr::Divide { numerator, divisor }))
            }
        }
    }
}

impl IndexExpr {
    /// Test only this node for the omitted-shape sentinel; no child traversal or solving.
    #[must_use]
    pub fn is_unspecified(&self) -> bool {
        matches!(self, Self::Unspecified)
    }

    /// Test only this node for an inference-hole variant, without consulting solver state.
    #[must_use]
    pub fn is_infer(&self) -> bool {
        matches!(self, Self::Infer(_))
    }
}

/// Extract ordered concrete dimensions, evaluating affine/exact-division terms as needed.
///
/// A scalar root yields a one-element vector; a tuple yields its dimensions, including
/// `Some(vec![])` for rank zero. This does not mutate or solve the index arena.
///
/// Returns `None` when a dimension is symbolic (`Param`, `Runtime`, `Infer`, or
/// `Unspecified`), when its arithmetic has no concrete value (non-integral
/// division, a negative offset, or overflow), or when the value does not fit
/// the target `i64` representation. Nested tuple dimensions also return `None`.
///
/// # Panics
/// Panics for an out-of-bounds visited index. Arithmetic edges must be acyclic.
#[must_use]
pub fn i64s_from_literal_index(index_id: IndexId, types: &crate::TypeTable) -> Option<Vec<i64>> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. } => Some(vec![
            i64::try_from(evaluate_index_dimension(index_id, types).ok()??).ok()?,
        ]),
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| i64::try_from(evaluate_index_dimension(*dim, types).ok()??).ok())
            .collect(),
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

/// Compute which axes need sum-reduction when reducing a broadcast result
/// cotangent back to an operand's original shape.
///
/// Returns `None` if the shapes are not broadcast-compatible. Returns
/// `Some(axes)` where `axes` is a list of axis indices in operand-local
/// space (0-indexed from the operand's own rank, not the padded rank).
///
/// Axes are ascending and include only existing operand axes that expand from a literal
/// one. Leading axes introduced by left-padding are deliberately omitted: consumers must
/// account for rank removal separately. `Some(vec![])` means no existing axis needs reduction,
/// not necessarily that operand and result have equal rank.
///
/// A non-tuple term counts as rank one and [`IndexExpr::Unspecified`] as rank zero. Non-one
/// dimensions must compare equal via the table's structural index equality; symbolic
/// constraints are not solved and arithmetic expressions are not evaluated to recognize one.
///
/// # Panics
/// Panics for an out-of-bounds visited index. Compared term graphs must be acyclic.
#[must_use]
pub fn compute_cotangent_reduction_axes(
    operand_shape: IndexId,
    result_shape: IndexId,
    types: &crate::TypeTable,
) -> Option<Vec<usize>> {
    let op_dims = dims_from_shape(operand_shape, types);
    let res_dims = dims_from_shape(result_shape, types);

    let op_rank = op_dims.len();
    let res_rank = res_dims.len();
    let rank = op_rank.max(res_rank);
    let op_pad = rank - op_rank;
    let res_pad = rank - res_rank;

    let mut axes = Vec::new();
    for pos in 0..rank {
        // Short-circuit: a padded position has no operand dimension to index.
        let op_dim_is_one = pos < op_pad || is_literal_one(op_dims[pos - op_pad], types);

        let res_dim_is_one = pos < res_pad || is_literal_one(res_dims[pos - res_pad], types);

        // A broadcast result is never smaller than its operand: a result dim
        // of one against a non-one operand dim (including a left-padded
        // result against a present operand dim) is not compatible.
        if res_dim_is_one && !op_dim_is_one {
            return None;
        }

        if op_dim_is_one && !res_dim_is_one {
            if pos < op_pad {
                continue;
            }
            axes.push(pos - op_pad);
        } else if !op_dim_is_one
            && !res_dim_is_one
            && !types.index_equals(op_dims[pos - op_pad], res_dims[pos - res_pad])
        {
            return None;
        }
    }

    Some(axes)
}

/// Present shape roots uniformly for right-aligned broadcast comparison, without changing
/// the arena. The omitted-shape bridge contributes no axes, unlike a symbolic scalar.
fn dims_from_shape(shape_id: IndexId, types: &crate::TypeTable) -> Vec<IndexId> {
    match types.get_index(shape_id) {
        IndexExpr::Tuple(dims) => dims.clone(),
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Affine { .. }
        | IndexExpr::Divide { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Infer(_) => vec![shape_id],
        IndexExpr::Unspecified => vec![],
    }
}

/// Broadcasting expands only a stored literal one here; no inference/evaluation is attempted.
fn is_literal_one(id: IndexId, types: &crate::TypeTable) -> bool {
    matches!(types.get_index(id), IndexExpr::Literal(1))
}

/// Parse a capacity spelling represented as a named type argument, such as `8` in `ascii<8>`.
///
/// Accepts a nonempty ASCII digit string fitting `u64`, including leading zeros. Empty text,
/// overflow, whitespace, signs, and radix prefixes return `None`; callers decide whether a
/// nonliteral name denotes a size parameter or is an invalid capacity.
#[must_use]
pub fn parse_natural_capacity(name: &str) -> Option<u64> {
    if !name.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    name.parse().ok()
}

/// Spelling prefix that marks a call's explicit size argument. An explicit
/// argument list carries types, sizes, and policies in one `Vec<TypeId>`, so a size is a
/// `Type::Param` whose name is this prefix (the stable registry key of the
/// `size` marker, which every reader locale spells its own way) followed by
/// the operand: a natural (`magnitudo 4`), a bracketed shape of naturals
/// (`magnitudo [2, 3]`), or a name (`magnitudo n`, a caller `size` param or
/// an in-scope value read at run time). A plain `Param` is a type.
pub const EXPLICIT_SIZE_MARKER: &str = "magnitudo ";

/// Spelling prefix that marks a call's explicit policy argument (`via sum`, `via V`).
///
/// Mirrors [`EXPLICIT_SIZE_MARKER`]: an explicit call generic-argument list transports
/// types, sizes, and policies in one `Vec<TypeId>`. A `Type::Param` whose interned
/// spelling starts with this prefix carries a compile-time policy operand rather than
/// a type.
pub const EXPLICIT_POLICY_MARKER: &str = "via ";

/// Internal marker for a policy identity resolved after locale-sensitive admission.
pub const RESOLVED_POLICY_MARKER: &str = "via \0";

/// Mark a resolved policy identity for locale-independent source emission.
#[must_use]
pub fn spell_resolved_policy(operand: &str) -> String {
    format!("{RESOLVED_POLICY_MARKER}{operand}")
}

/// Prefix an explicit policy operand for transport as a `Type::Param` name.
#[must_use]
pub fn spell_explicit_policy(operand: &str) -> String {
    format!("{EXPLICIT_POLICY_MARKER}{operand}")
}

/// Interpret a marked policy `Type::Param` spelling, borrowing the policy or parameter name.
///
/// Returns `None` for an absent marker or empty operand.
#[must_use]
pub fn parse_explicit_policy(spelling: &str) -> Option<&str> {
    let operand = spelling
        .strip_prefix(RESOLVED_POLICY_MARKER)
        .or_else(|| spelling.strip_prefix(EXPLICIT_POLICY_MARKER))?;
    (!operand.is_empty()).then_some(operand)
}

/// Encode the base and member of an associated size as an opaque symbolic index.
///
/// Lengths are UTF-8 byte counts, so arbitrary component strings remain distinct.
#[must_use]
pub fn spell_assoc_size(base: &str, member: &str) -> String {
    format!(
        "\0assoc_size:{}:{}:{}{}",
        base.len(),
        member.len(),
        base,
        member
    )
}

/// Decode an associated-size symbolic index, borrowing both components.
///
/// Only the canonical encoding produced by [`spell_assoc_size`] is accepted.
#[must_use]
pub fn parse_assoc_size(spelling: &str) -> Option<(&str, &str)> {
    let rest = spelling.strip_prefix("\0assoc_size:")?;
    let (base_len, rest) = rest.split_once(':')?;
    let (member_len, payload) = rest.split_once(':')?;
    let base_count: usize = base_len.parse().ok()?;
    let member_count: usize = member_len.parse().ok()?;
    if base_count.to_string() != base_len
        || member_count.to_string() != member_len
        || base_count.checked_add(member_count)? != payload.len()
    {
        return None;
    }
    Some((payload.get(..base_count)?, payload.get(base_count..)?))
}

/// The operand a call's explicit size argument names, read back from the
/// spelling [`spell_explicit_size`] writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExplicitSize<'a> {
    /// `size 4`: a compile-time natural.
    Natural(u64),
    /// `size [2, 3]`: a compile-time shape of naturals (`[]` is rank 0).
    Shape(Vec<u64>),
    /// `size n`: a caller `size` param or an in-scope value.
    Name(&'a str),
}

/// Prefix an explicit size operand for transport as a `Type::Param` name.
///
/// Copies the operand verbatim without validating or normalizing it. Callers must supply a
/// natural, canonical shape spelling, or valid name if that interpretation is required.
#[must_use]
pub fn spell_explicit_size(operand: &str) -> String {
    format!("{EXPLICIT_SIZE_MARKER}{operand}")
}

/// Interpret a marked `Type::Param` spelling, borrowing names from the input string.
///
/// Returns `None` for an absent marker or empty operand. Tries a natural first, then a
/// canonical shape spelling, then treats any other nonempty operand as `Name`. Malformed
/// numeric/shape-looking text therefore falls back to a name; name validity is not checked.
#[must_use]
pub fn parse_explicit_size(spelling: &str) -> Option<ExplicitSize<'_>> {
    let operand = spelling.strip_prefix(EXPLICIT_SIZE_MARKER)?;
    if let Some(value) = parse_natural_capacity(operand) {
        return Some(ExplicitSize::Natural(value));
    }
    if let Some(dims) = parse_spelled_shape(operand) {
        return Some(ExplicitSize::Shape(dims));
    }
    (!operand.is_empty()).then_some(ExplicitSize::Name(operand))
}

/// Spell a whole compile-time shape (`size [2, 3]`) as the operand of a
/// marked size argument: `[2, 3]`, or `[]` for rank 0.
/// [`parse_spelled_shape`] reads it back.
#[must_use]
pub fn spell_natural_shape(dims: &[u64]) -> String {
    let parts = dims.iter().map(u64::to_string).collect::<Vec<_>>();
    format!("[{}]", parts.join(", "))
}

/// Read back a [`spell_natural_shape`] spelling: `[` natural dimensions
/// separated by exactly `, ` `]`. `[]` yields an empty vector. Leading zeros in dimensions
/// are accepted, but extra whitespace, empty dimensions, or a dimension outside `u64`
/// returns `None`; this is not a general shape-expression parser.
#[must_use]
pub fn parse_spelled_shape(name: &str) -> Option<Vec<u64>> {
    let inner = name.strip_prefix('[')?.strip_suffix(']')?;
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(", ")
        .map(parse_natural_capacity)
        .collect::<Option<Vec<_>>>()
}

#[cfg(test)]
#[path = "index_linear_test.rs"]
mod linear_tests;
