//! Pure type, shape, operator, and HIR-shape classification helpers for
//! `kernel_requirements`.
//!
//! All functions in this module are stateless queries over [`TypeTable`],
//! [`HirBlock`], [`HirExpression`], and [`TypeFacts`]; they emit no diagnostics
//! and mutate no analysis state.

use super::range::{AbstractRange, WIDE_INTEGER_MAX, WIDE_INTEGER_MIN, add, subtract};
use super::report::{KernelRangeExpr, KernelValueRange};
use crate::{NumericWidth, Primitive, Type, TypeId, TypeTable};
use handroll::FxHashMap;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirItemKind, HirModule,
    HirStatementKind, HirUnOp,
};
use radix_types::{IndexExpr, IndexId, evaluate_index_dimension};

/// Struct and enum member types of the module, so width recording can see
/// through named types without re-reading the HIR items.
#[derive(Debug, Default)]
pub(super) struct TypeFacts {
    /// Member types per definition: a struct's fields, or an enum's common
    /// fields followed by every variant's.
    pub(super) fields: FxHashMap<DefId, Vec<TypeId>>,
}

impl TypeFacts {
    /// Collect the member types of every struct and enum item.
    pub(super) fn from_hir(hir: &HirModule) -> Self {
        let mut facts = Self::default();
        for item in &hir.items {
            match &item.kind {
                HirItemKind::Struct(strukt) => {
                    facts.fields.insert(
                        item.def_id,
                        strukt.fields.iter().map(|field| field.ty).collect(),
                    );
                }
                HirItemKind::Enum(enumeration) => {
                    facts.fields.insert(
                        item.def_id,
                        enumeration
                            .commune_fields
                            .iter()
                            .chain(
                                enumeration
                                    .variants
                                    .iter()
                                    .flat_map(|variant| variant.fields.iter()),
                            )
                            .map(|field| field.ty)
                            .collect(),
                    );
                }
                _ => {}
            }
        }
        facts
    }
}

/// Whether an expression's scalar type is the decimal width `d64`.
pub(super) fn is_d64_type(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            types.get(numeric_scalar_type(ty, types)),
            Type::SizedNumeric(_, NumericWidth::D64)
        )
    })
}

pub(super) fn witness_index_range_expr(
    index: IndexId,
    types: &TypeTable,
) -> Option<KernelRangeExpr> {
    match evaluate_index_dimension(index, types) {
        Ok(Some(value)) => Some(KernelRangeExpr::Constant(From::from(value))),
        Err(_) => None,
        Ok(None) => match types.get_index(index) {
            IndexExpr::Param(_) | IndexExpr::Runtime(_) => Some(KernelRangeExpr::Shape(index)),
            IndexExpr::Affine { base, offset } => {
                let base_expr = witness_index_range_expr(*base, types)?;
                if *offset < 0 {
                    let sub = (*offset).checked_neg()?;
                    Some(subtract(base_expr, KernelRangeExpr::Constant(sub)))
                } else {
                    Some(add(base_expr, KernelRangeExpr::Constant(*offset)))
                }
            }
            _ => None,
        },
    }
}

/// The constant range of an integer type: unsized `numerus` is the 64-bit
/// exact carrier, aliases resolve, and non-integer types have no range.
pub(super) fn type_range(ty: TypeId, types: &TypeTable) -> Option<KernelValueRange> {
    let ty = numeric_scalar_type(ty, types);
    let width = match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => NumericWidth::I64,
        Type::SizedNumeric(Primitive::Numerus, width)
        | Type::ModularWord(width)
        | Type::SaturatingWord(width) => *width,
        Type::WitnessRangedInt { width, lo, hi, .. } => {
            if let (Some(minimum), Some(maximum)) = (
                witness_index_range_expr(*lo, types),
                witness_index_range_expr(*hi, types),
            ) {
                return Some(KernelValueRange { minimum, maximum });
            }
            *width
        }
        Type::RangedInt { lo, hi, .. } => {
            return Some(KernelValueRange {
                minimum: KernelRangeExpr::Constant(*lo),
                maximum: KernelRangeExpr::Constant(*hi),
            });
        }
        Type::Alias(_, target) => return type_range(*target, types),
        _ => return None,
    };
    let (minimum, maximum) = width.integer_range()?;
    Some(KernelValueRange {
        minimum: KernelRangeExpr::Constant(minimum),
        maximum: KernelRangeExpr::Constant(maximum),
    })
}

/// The storage cell of an integer type as `(width, constant slot range,
/// wrapping, saturating)`, through tensor-like element projection, refs, and
/// aliases. `None` for non-integer types and widths with no integer range
/// (floats, `d64`, `inf`).
pub(super) fn integer_slot(
    ty: TypeId,
    types: &TypeTable,
) -> Option<(NumericWidth, KernelValueRange, bool, bool)> {
    let ty = numeric_scalar_type(ty, types);
    let (width, wrapping, saturating) = match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => (NumericWidth::I64, false, false),
        Type::SizedNumeric(Primitive::Numerus, width) => (*width, false, false),
        Type::ModularWord(width) => (*width, true, false),
        Type::SaturatingWord(width) => (*width, false, true),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            return Some((
                *width,
                KernelValueRange {
                    minimum: KernelRangeExpr::Constant(*lo),
                    maximum: KernelRangeExpr::Constant(*hi),
                },
                matches!(policy, radix_types::IntPolicy::Wrapping),
                matches!(policy, radix_types::IntPolicy::Saturating),
            ));
        }
        Type::WitnessRangedInt { policy, width, .. } => (
            *width,
            matches!(policy, radix_types::IntPolicy::Wrapping),
            matches!(policy, radix_types::IntPolicy::Saturating),
        ),
        Type::Alias(_, target) => return integer_slot(*target, types),
        _ => return None,
    };
    let (minimum, maximum) = width.integer_range()?;
    Some((
        width,
        KernelValueRange {
            minimum: KernelRangeExpr::Constant(minimum),
            maximum: KernelRangeExpr::Constant(maximum),
        },
        wrapping,
        saturating,
    ))
}

/// The fixed integer carrier width in bits, excluding non-integer and unbounded formats.
pub(super) fn integer_width_bits(width: NumericWidth) -> Option<u32> {
    width.int_bit_width().map(u32::from)
}

/// Whether a type is an integer value cell of any policy (exact, wrapping,
/// or saturating).
pub(super) fn is_integer_value_type(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| integer_slot(ty, types).is_some())
}

/// Whether a type is a whole numeric container (tensor, vector, matrix,
/// sparsa, list): a store into it is not a scalar store.
pub(super) fn is_numeric_container(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(..)
        | Type::Vector(..)
        | Type::Matrix(..)
        | Type::Sparsa(..)
        | Type::Array(..)
        | Type::BoundedArray { .. } => true,
        Type::Alias(_, target) | Type::Ref(_, target) => is_numeric_container(*target, types),
        _ => false,
    }
}

/// Whether a slot can hold any proven sub-range without demanding its own
/// lane: unsized `int` (the 64-bit carrier) or a container of it. A
/// range-only value stored into such a slot stays range-only.
pub(super) fn is_range_narrowable_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Primitive(Primitive::Numerus) => true,
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::Ref(_, element)
        | Type::Alias(_, element) => is_range_narrowable_type(*element, types),
        _ => false,
    }
}

/// Whether a unary operator on a wrapping word reduces at the word's own
/// width (`-` and `~`), so the result range is the word's range.
pub(super) fn is_modular_unary(ty: Option<TypeId>, op: HirUnOp, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            (types.get(numeric_scalar_type(ty, types)), op),
            (Type::ModularWord(_), HirUnOp::Neg | HirUnOp::BitNot)
        )
    })
}

/// Whether a binary operator on a wrapping word reduces at the word's own
/// width, so the result range is the word's range: the arithmetic and
/// bitwise set.
pub(super) fn is_modular_binary(ty: Option<TypeId>, op: HirBinOp, types: &TypeTable) -> bool {
    if !ty.is_some_and(|ty| {
        matches!(
            types.get(numeric_scalar_type(ty, types)),
            Type::ModularWord(_)
        )
    }) {
        return false;
    }
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

/// Whether the scalar type is a wrapping word, whatever the operator.
pub(super) fn is_modular_type(ty: Option<TypeId>, types: &TypeTable) -> bool {
    ty.is_some_and(|ty| {
        matches!(
            types.get(numeric_scalar_type(ty, types)),
            Type::ModularWord(_)
        )
    })
}

/// The narrow-lane carrier of a wrapping word whose exact intermediates are
/// checked when an observer reads them. A wrapping word reduces once, at the
/// store; the exact value in between lives in the host's 64-bit intermediate
/// range, so an intermediate outside the word's own carrier needs
/// a 64-bit lane. A 64-bit word has no narrower carrier.
pub(super) fn modular_carrier_bounds(
    ty: Option<TypeId>,
    types: &TypeTable,
) -> Option<(i128, i128)> {
    let ty = numeric_scalar_type(ty?, types);
    match types.get(ty) {
        Type::ModularWord(NumericWidth::I32) => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        Type::ModularWord(NumericWidth::U32) => Some((0, i128::from(u32::MAX))),
        Type::ModularWord(NumericWidth::I64 | NumericWidth::U64) => {
            Some((WIDE_INTEGER_MIN, WIDE_INTEGER_MAX))
        }
        _ => None,
    }
}

/// Whether a type is a tensor (through refs and aliases).
pub(super) fn is_tensor_type(ty: TypeId, types: &TypeTable) -> bool {
    match types.get(ty) {
        Type::Tensor(..) => true,
        Type::Alias(_, target) | Type::Ref(_, target) => is_tensor_type(*target, types),
        _ => false,
    }
}

/// Project elementwise numeric types before deriving lane ranges or policies.
/// Follows tensors, vectors, matrices, sparse tensors, refs, and aliases;
/// lists are not projected here. Keeping this in one place makes a `divisa`
/// divisor use its element range rather than an unknown aggregate range.
pub(super) fn numeric_scalar_type(ty: TypeId, types: &TypeTable) -> TypeId {
    match types.get(ty) {
        Type::Alias(_, target) => numeric_scalar_type(*target, types),
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _)
        | Type::Ref(_, element) => numeric_scalar_type(*element, types),
        _ => ty,
    }
}

/// The operators that read the exact value of their operands rather than
/// reducing homomorphically modulo a carrier: comparisons, division,
/// remainder, and right shift. One of these forces every modular
/// intermediate in its operand trees to fit the carrier.
pub(super) fn is_non_homomorphic_observer(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Eq
            | HirBinOp::NotEq
            | HirBinOp::ApproxEq
            | HirBinOp::ApproxNotEq
            | HirBinOp::FuzzyEq
            | HirBinOp::FuzzyNotEq
            | HirBinOp::StrictEq
            | HirBinOp::StrictNotEq
            | HirBinOp::Lt
            | HirBinOp::LtEq
            | HirBinOp::Gt
            | HirBinOp::GtEq
            | HirBinOp::InRange
            | HirBinOp::Between
            | HirBinOp::NotInRange
            | HirBinOp::NotBetween
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::Shr
    )
}

/// The binary operators whose integer result is a new exact value whose
/// range must itself be checked.
pub(super) fn is_integer_value_operator(op: HirBinOp) -> bool {
    matches!(
        op,
        HirBinOp::Add
            | HirBinOp::Sub
            | HirBinOp::Mul
            | HirBinOp::Div
            | HirBinOp::Mod
            | HirBinOp::BitAnd
            | HirBinOp::BitOr
            | HirBinOp::BitXor
            | HirBinOp::Shl
            | HirBinOp::Shr
    )
}

/// Whether a block unconditionally diverges (`redde`, `iace`, `mori`, or branching
/// where every arm diverges), so a false guard `si cond { throw ... }` propagates.
pub(super) fn block_always_diverges(block: &HirBlock) -> bool {
    if block.expr.as_deref().is_some_and(expr_always_diverges) {
        return true;
    }
    block.statements.iter().any(|stmt| match &stmt.kind {
        HirStatementKind::Redde(_)
        | HirStatementKind::ReddeFilum(_)
        | HirStatementKind::ReduceNext(_)
        | HirStatementKind::ReduceStop
        | HirStatementKind::Siste => true,
        HirStatementKind::Expr(expr) => expr_always_diverges(expr),
        _ => false,
    })
}

fn expr_always_diverges(expr: &HirExpression) -> bool {
    match &expr.kind {
        HirExpressionKind::Throw(_) | HirExpressionKind::Panic(_) => true,
        HirExpressionKind::Block(block) => block_always_diverges(block),
        HirExpressionKind::Si {
            then_block,
            else_block: Some(else_block),
            ..
        } => block_always_diverges(then_block) && block_always_diverges(else_block),
        _ => false,
    }
}

pub(super) fn is_prelaunch_scalar_param_ty(types: &TypeTable, mut ty: TypeId) -> bool {
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Primitive(
                Primitive::Numerus
                | Primitive::Fractus
                | Primitive::Bivalens
                | Primitive::Textus
                | Primitive::Vacuum,
            )
            | Type::SizedNumeric(..)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::Enum(_) => return true,
            _ => return false,
        }
    }
}

pub(super) fn single_prelaunch_error_expr(block: &HirBlock) -> Option<&HirExpression> {
    if block.expr.is_none()
        && let [stmt] = block.statements.as_slice()
        && let HirStatementKind::Expr(expr) = &stmt.kind
        && let HirExpressionKind::Throw(inner) | HirExpressionKind::Panic(inner) = &expr.kind
    {
        return Some(inner);
    }
    None
}

/// The per-axis index expressions of a tensor-like type, empty for
/// non-tensors and for an unspecified shape.
pub(super) fn shape_dimensions(ty: TypeId, types: &TypeTable) -> Vec<IndexId> {
    let shape = match types.get(ty) {
        Type::Tensor(_, shape)
        | Type::Vector(_, shape)
        | Type::Matrix(_, shape)
        | Type::Sparsa(_, shape) => *shape,
        Type::Alias(_, target) | Type::Ref(_, target) => {
            return shape_dimensions(*target, types);
        }
        _ => return Vec::new(),
    };
    match types.get_index(shape) {
        IndexExpr::Tuple(dimensions) => dimensions.clone(),
        IndexExpr::Unspecified => Vec::new(),
        _ => vec![shape],
    }
}

/// The `[0, extent - 1]` coordinate range of one axis: constant for a known
/// extent, symbolic in the extent for an unknown one, and unknown for a zero
/// extent or an unevaluable one.
pub(super) fn coordinate_range(dimension: IndexId, types: &TypeTable) -> AbstractRange {
    match evaluate_index_dimension(dimension, types) {
        Ok(Some(extent)) if extent > 0 => AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: KernelRangeExpr::Constant(i128::from(extent - 1)),
        })),
        Ok(Some(0)) | Err(_) => AbstractRange::unknown(),
        _ => AbstractRange(Some(KernelValueRange {
            minimum: KernelRangeExpr::Constant(0),
            maximum: subtract(
                KernelRangeExpr::Shape(dimension),
                KernelRangeExpr::Constant(1),
            ),
        })),
    }
}

/// The element type of a container type, through refs and aliases.
pub(super) fn tensor_element(ty: TypeId, types: &TypeTable) -> Option<TypeId> {
    match types.get(ty) {
        Type::Tensor(element, _)
        | Type::Vector(element, _)
        | Type::Matrix(element, _)
        | Type::Sparsa(element, _)
        | Type::Array(element)
        | Type::BoundedArray { element, .. } => Some(*element),
        Type::Ref(_, target) | Type::Alias(_, target) => tensor_element(*target, types),
        _ => None,
    }
}
