//! Bridge parsed `Figura` shape syntax to the semantic index arena and diagnostic text.
//!
//! Resolution and HIR type lowering use these helpers to construct `IndexExpr` terms in a
//! caller-owned `TypeTable`. Syntax names must belong to the resolver's symbol namespace; returned
//! `IndexId`s remain local to that table. Inference and unification live in `index_infer` and
//! `index_unify`; runtime extent capture is handled by HIR lowering in `lower/types.rs`, not by
//! this syntax helper. Rank and width restrictions for tensor, matrix, and vector type positions
//! also belong to callers: constructing a tuple here does not validate a particular type family.
//!
//! Lowering preserves tuple order, creates a fresh variable for each inference hole, and checks
//! concrete arithmetic at expression boundaries. Failures return static message strings for
//! callers to turn into source diagnostics; prior arena allocations are not rolled back.
//! Formatting and literal extraction only read the supplied arena. Formatting can show internal
//! sentinels and runtime identities, so it is not a lossless source serializer. The shared
//! `radix-types` index helpers own arithmetic evaluation; resolution and lowering translate the
//! message strings here into diagnostic identities, including named arithmetic reasons. No helper
//! here reads files, reports diagnostics directly, or executes tools.

use super::index::{IndexExpr, IndexId};
use super::{Resolver, SymbolKind, TypeTable};
use radix_lexer::Interner;
use radix_syntax::{LiftExtent, ShapeExpr};
use radix_types::{
    IndexArithmeticError, compose_index_affine_constant, divide_index_exact,
    evaluate_index_dimension,
};

/// Diagnostic text for a tensor type missing its element type and shape arguments.
pub const TENSOR_INCOMPLETE_MSG: &str =
    "tensor requires element type and Figura; use tensor<T, Figura>";
/// Diagnostic text for a tensor type with an element type but no explicit shape.
pub const TENSOR_MISSING_FIGURA_MSG: &str =
    "tensor requires a Figura shape; use tensor<T, []> for rank-0";
/// Diagnostic text for a sparse type missing its element type and shape arguments.
pub const SPARSA_INCOMPLETE_MSG: &str =
    "sparsa requires element type and Figura; use sparsa<T, Figura>";
/// Diagnostic text for a sparse type with an element type but no explicit shape.
pub const SPARSA_MISSING_FIGURA_MSG: &str =
    "sparsa requires a Figura shape; use sparsa<T, []> for rank-0";

/// Diagnostic text when a shape name has no resolvable symbol entry.
pub const FIGURA_UNKNOWN_INDEX_MSG: &str = "unknown index variable in Figura";
/// Diagnostic text when a type parameter is used where an index parameter is required.
pub const FIGURA_TYPE_PARAM_IN_INDEX_MSG: &str = "type parameter cannot appear in index position";
/// Diagnostic text for a resolved non-index name, also used for a negative lifted extent.
pub const FIGURA_NOT_INDEX_PARAM_MSG: &str = "name does not refer to an index parameter";
/// Diagnostic text for a lifted bracketed shape outside a call type-argument context.
pub const FIGURA_LIFT_SHAPE_MSG: &str =
    "a bracketed shape after `size` is only admitted in a call's type-argument list";
/// Diagnostic text for an exact-division term with a zero divisor.
pub const FIGURA_ARITHMETIC_DIVIDE_BY_ZERO_MSG: &str = "Figura divisor must be greater than zero";
/// Diagnostic text for a concrete arithmetic result below the natural-number range.
pub const FIGURA_ARITHMETIC_NEGATIVE_MSG: &str = "Figura expression produces a negative extent";
/// Diagnostic text for a concrete division with a nonzero remainder.
pub const FIGURA_ARITHMETIC_NON_INTEGRAL_MSG: &str = "Figura division must divide evenly";
/// Diagnostic text for an overflowing affine offset or a result outside the `u64` extent range.
pub const FIGURA_ARITHMETIC_OVERFLOW_MSG: &str =
    "Figura expression exceeds the natural-number range";
/// Diagnostic text when dimension arithmetic receives a tuple or unspecified-shape sentinel.
pub const FIGURA_ARITHMETIC_NOT_SCALAR_MSG: &str = "Figura arithmetic requires a scalar dimension";

/// Map shared arithmetic failures onto the static strings consumed by semantic type lowering.
pub(crate) fn figura_arithmetic_error_message(error: IndexArithmeticError) -> &'static str {
    match error {
        IndexArithmeticError::DivideByZero => FIGURA_ARITHMETIC_DIVIDE_BY_ZERO_MSG,
        IndexArithmeticError::Negative => FIGURA_ARITHMETIC_NEGATIVE_MSG,
        IndexArithmeticError::NonIntegral => FIGURA_ARITHMETIC_NON_INTEGRAL_MSG,
        IndexArithmeticError::Overflow => FIGURA_ARITHMETIC_OVERFLOW_MSG,
        IndexArithmeticError::NotScalar => FIGURA_ARITHMETIC_NOT_SCALAR_MSG,
    }
}

/// Recover the named diagnostic reason from one of this module's arithmetic message strings.
///
/// Matching is exact; `None` leaves other type-lowering failures on their ordinary diagnostic path.
/// Keep this reverse mapping synchronized with `figura_arithmetic_error_message`: callers use
/// it to attach a named arithmetic reason rather than treating the string as localized prose.
pub(crate) fn figura_arithmetic_reason(message: &str) -> Option<&'static str> {
    match message {
        FIGURA_ARITHMETIC_DIVIDE_BY_ZERO_MSG => Some("division by zero"),
        FIGURA_ARITHMETIC_NEGATIVE_MSG => Some("negative extent"),
        FIGURA_ARITHMETIC_NON_INTEGRAL_MSG => Some("non-integral division"),
        FIGURA_ARITHMETIC_OVERFLOW_MSG => Some("extent overflow"),
        FIGURA_ARITHMETIC_NOT_SCALAR_MSG => Some("non-scalar dimension"),
        _ => None,
    }
}

/// Resolve the literal bounds of a tensor shape length range using list-range rules.
pub(crate) fn resolve_shape_length_range(
    range: &radix_syntax::RangeArgExpr,
) -> Result<(u64, Option<u64>, bool), &'static str> {
    use radix_syntax::{RangeBoundExpr, RangeKind};
    let end = |bound: &RangeBoundExpr| match bound {
        RangeBoundExpr::Literal { value, .. } => Some(radix_types::RangeEnd::Value(*value)),
        RangeBoundExpr::Unbounded { negative: true, .. } => Some(radix_types::RangeEnd::NegInf),
        RangeBoundExpr::Unbounded {
            negative: false, ..
        } => Some(radix_types::RangeEnd::PosInf),
        RangeBoundExpr::Name { .. }
        | RangeBoundExpr::Affine { .. }
        | RangeBoundExpr::Float { .. } => None,
    };
    let (Some(low), Some(high)) = (end(&range.lo), end(&range.hi)) else {
        return Err(radix_types::WidthLowerIssue::RANGED_LIST_BOUND_NOT_CONSTANT);
    };
    let inclusive = matches!(range.kind, RangeKind::Inclusive);
    let (min, max) = radix_types::resolve_ranged_list(low, high, inclusive)
        .map_err(radix_types::WidthLowerIssue::issue)?;
    Ok((min, max, inclusive))
}

/// Lower parsed shape syntax into the caller's index arena without solving symbolic dimensions.
///
/// Names are looked up in the resolver's current scope and must denote index parameters. The
/// resolver and syntax must share symbols. Literals remain `u64` naturals, tuples preserve source
/// dimension order (including an empty rank-0 tuple), and each `_` allocates a fresh inference
/// variable. Successful `IndexId`s are valid only with the supplied `types` table. Index terms
/// are appended rather than hash-consed: repeated equal literals can have unequal IDs, so compare
/// terms structurally rather than interpreting numeric ID inequality as shape inequality.
///
/// Concrete affine and exact-division terms are folded; symbolic terms retain their obligations
/// for inference and later checks. This function may append terms and inference variables even
/// when a later child fails. It does not bind runtime scalar expressions as index parameters.
/// The first failing child ends a tuple's lowering; no partial tuple ID is returned. Nested tuples
/// are represented as supplied, rather than flattened or checked for scalar axis membership.
///
/// # Errors
/// Returns static diagnostic text for an unknown name, a type parameter or other non-index
/// binding, a negative or bracketed lifted extent, or invalid arithmetic. Arithmetic errors
/// include a zero divisor, negative/overflowing concrete extent, non-integral division, and
/// a non-scalar operand. No source diagnostic is emitted here.
pub fn lower_figura_expr(
    figura: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<IndexId, &'static str> {
    match figura {
        ShapeExpr::Infer => {
            let var = types.fresh_index_infer_var();
            Ok(types.intern_index(IndexExpr::Infer(var)))
        }
        ShapeExpr::Literal(value) => Ok(types.intern_index(IndexExpr::Literal(*value))),
        ShapeExpr::Proj {
            base,
            member,
            symbol,
            ..
        } => {
            let id = resolver
                .lookup_type(base.name)
                .ok_or(FIGURA_NOT_INDEX_PARAM_MSG)?;
            if !resolver
                .assoc_size_projection(id, member.name)
                .is_some_and(|matches| !matches.is_empty())
            {
                return Err(FIGURA_NOT_INDEX_PARAM_MSG);
            }
            Ok(types.intern_index(IndexExpr::Param(*symbol)))
        }
        ShapeExpr::Var(ident) => {
            let symbol = resolve_index_param(ident.name, resolver)?;
            match symbol.kind {
                SymbolKind::IndexParam => Ok(types.intern_index(IndexExpr::Param(ident.name))),
                SymbolKind::TypeParam => Err(FIGURA_TYPE_PARAM_IN_INDEX_MSG),
                SymbolKind::Local => resolver
                    .visible_module_static_size(ident.name)
                    .map(|value| types.intern_index(IndexExpr::Literal(value)))
                    .ok_or(FIGURA_NOT_INDEX_PARAM_MSG),
                _ => Err(FIGURA_NOT_INDEX_PARAM_MSG),
            }
        }
        ShapeExpr::Lift(extent) => match &**extent {
            LiftExtent::Infer => lower_figura_expr(&ShapeExpr::Infer, resolver, types),
            LiftExtent::Literal(value) => Ok(types.intern_index(IndexExpr::Literal(*value))),
            LiftExtent::Name(ident) => {
                // This resolver-only helper preserves index meaning, not the authored lift.
                // Runtime values and lift-context admission require the HIR lowerer's scopes.
                lower_figura_expr(&ShapeExpr::Var(ident.clone()), resolver, types)
            }
            LiftExtent::Proj {
                base,
                member,
                span,
                symbol,
            } => lower_figura_expr(
                &ShapeExpr::Proj {
                    base: base.clone(),
                    member: member.clone(),
                    span: *span,
                    symbol: *symbol,
                },
                resolver,
                types,
            ),
            LiftExtent::Paren(term) => lower_figura_expr(term, resolver, types),
            LiftExtent::Negative { .. } => Err(FIGURA_NOT_INDEX_PARAM_MSG),
            LiftExtent::Shape(_) => Err(FIGURA_LIFT_SHAPE_MSG),
        },
        ShapeExpr::Range(range) => {
            let (min, max, inclusive) = resolve_shape_length_range(range)?;
            Ok(types.intern_index(IndexExpr::LengthRange {
                min,
                max,
                inclusive,
            }))
        }
        ShapeExpr::Add(_, _) | ShapeExpr::Subtract(_, _) => {
            lower_figura_affine_expr(figura, resolver, types)
        }
        ShapeExpr::AddExpr(lhs, rhs) => {
            let lhs = lower_figura_expr(lhs, resolver, types)?;
            let rhs = lower_figura_expr(rhs, resolver, types)?;
            radix_types::add_index_terms(types, lhs, rhs).map_err(figura_arithmetic_error_message)
        }
        ShapeExpr::SubtractExpr(lhs, rhs) => {
            let lhs = lower_figura_expr(lhs, resolver, types)?;
            let rhs = lower_figura_expr(rhs, resolver, types)?;
            radix_types::subtract_index_terms(types, lhs, rhs)
                .map_err(figura_arithmetic_error_message)
        }
        ShapeExpr::Divide(value, divisor) => {
            // Validate the numerator before dividing: outer affine cancellation must not erase
            // a non-integral inner division or another arithmetic obligation.
            let numerator = lower_figura_expr(value, resolver, types)?;
            divide_index_exact(types, numerator, *divisor).map_err(figura_arithmetic_error_message)
        }
        ShapeExpr::Tuple(dims) => {
            let lowered = dims
                .iter()
                .map(|dim| lower_figura_expr(dim, resolver, types))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(types.intern_index(IndexExpr::Tuple(lowered)))
        }
    }
}

/// Combine a complete additive chain before checking its final natural-number range.
///
/// Checking intermediate subtraction would incorrectly reject canceling offsets such as
/// `0 - 1 + 1`. Recursive base lowering still validates division before outer cancellation.
/// Lifts and parenthesized terms stop flattening too, so cancellation does not cross their
/// separate lowering boundary. A symbolic result retains an affine obligation, not a range proof.
fn lower_figura_affine_expr(
    figura: &ShapeExpr,
    resolver: &Resolver,
    types: &mut TypeTable,
) -> Result<IndexId, &'static str> {
    let mut offset = 0i128;
    let base_expr =
        flatten_figura_affine(figura, &mut offset).map_err(figura_arithmetic_error_message)?;
    let base = lower_figura_expr(base_expr, resolver, types)?;
    let term = compose_index_affine_constant(types, base, offset)
        .map_err(figura_arithmetic_error_message)?;
    match evaluate_index_dimension(term, types).map_err(figura_arithmetic_error_message)? {
        Some(value) => Ok(types.intern_index(IndexExpr::Literal(value))),
        None => Ok(term),
    }
}

/// Peel adjacent additions/subtractions into a signed offset and return the borrowed base.
///
/// Accumulates into the caller's existing offset rather than resetting it. Stops at any other
/// form, including division and lifts; these keep their own lowering boundaries. The offset may
/// already have changed when checked `i128` arithmetic returns `Overflow`. Processing the outer
/// node first is safe because every offset is additive; no base is evaluated during this walk.
///
/// # Errors
/// Returns `IndexArithmeticError::Overflow` if accumulating any visited offset exceeds `i128`.
pub(crate) fn flatten_figura_affine<'a>(
    figura: &'a ShapeExpr,
    offset: &mut i128,
) -> Result<&'a ShapeExpr, IndexArithmeticError> {
    match figura {
        ShapeExpr::Add(value, amount) => {
            *offset = offset
                .checked_add(i128::from(*amount))
                .ok_or(IndexArithmeticError::Overflow)?;
            flatten_figura_affine(value, offset)
        }
        ShapeExpr::Subtract(value, amount) => {
            *offset = offset
                .checked_sub(i128::from(*amount))
                .ok_or(IndexArithmeticError::Overflow)?;
            flatten_figura_affine(value, offset)
        }
        _ => Ok(figura),
    }
}

/// Find a scoped symbol without classifying its kind; the caller distinguishes type/index names.
///
/// A missing scope binding or missing symbol-table entry shares the unknown-index diagnostic.
fn resolve_index_param(
    name: radix_lexer::Symbol,
    resolver: &Resolver,
) -> Result<&super::Symbol, &'static str> {
    let def_id = resolver.lookup(name).ok_or(FIGURA_UNKNOWN_INDEX_MSG)?;
    resolver.get_symbol(def_id).ok_or(FIGURA_UNKNOWN_INDEX_MSG)
}

/// Extract concrete dimensions as signed host values, evaluating affine and division terms too.
///
/// Delegates to [`radix_types::i64s_from_literal_index`]. A scalar becomes a one-element vector;
/// a tuple preserves axis order, and a rank-0 empty tuple becomes `Some(Vec::new())`. `None`
/// means at least one term is symbolic, unspecified, non-scalar, invalid arithmetic, or larger
/// than `i64::MAX`. No partial dimension vector is returned. Zero is a valid dimension; even
/// successful extraction does not check a type family's rank, positivity, or allocation limits.
/// Arithmetic failure is deliberately collapsed into `None`, not reported as a diagnostic.
///
/// # Panics
/// Panics if `index_id` or a traversed child is out of bounds in `types`. The index graph must
/// be acyclic, as expected for terms produced by the lowering helpers.
#[must_use]
pub fn i64s_from_literal_index(index_id: IndexId, types: &TypeTable) -> Option<Vec<i64>> {
    radix_types::i64s_from_literal_index(index_id, types)
}

/// Format an index term with shape brackets and precedence-preserving arithmetic parentheses.
///
/// `index_id` and all child terms must belong to `types`; parameter symbols must belong to
/// `interner`. An empty tuple prints as `[]`. Inference holes and the unspecified sentinel both
/// print as `_`, losing their distinct identities. Runtime terms print debug placeholders of
/// the form `<runtime:...>`, not reparsable source. No inference substitution is performed. The
/// formatter does not evaluate arithmetic or reject invalid manually constructed terms, such as
/// division by zero: use lowering/evaluation for validation rather than reading formatted text.
///
/// # Panics
/// Panics if a traversed index or parameter symbol is out of bounds in its arena. The term graph
/// must be acyclic; this formatter has no cycle detection.
#[must_use]
pub fn format_figura(index_id: IndexId, types: &TypeTable, interner: &Interner) -> String {
    format_figura_at_precedence(index_id, types, interner, 0).0
}

/// Return text and binding strength so only weaker child expressions acquire parentheses.
///
/// Affine terms bind below division, which binds below atoms. Keeping precedence separate from
/// the text avoids parsing rendered dimensions and preserves the grouping of an affine numerator.
fn format_figura_at_precedence(
    index_id: IndexId,
    types: &TypeTable,
    interner: &Interner,
    parent_precedence: u8,
) -> (String, u8) {
    let text = match types.get_index(index_id) {
        IndexExpr::Literal(value) => value.to_string(),
        IndexExpr::Param(symbol) => {
            let name = interner.resolve(*symbol);
            radix_types::parse_assoc_size(name).map_or_else(
                || name.to_owned(),
                |(base, member)| format!("{base}.{member}"),
            )
        }
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => {
            let glyph = if *inclusive { "…" } else { "‥" };
            let high = max.map_or_else(
                || "∞".to_owned(),
                |value| {
                    let endpoint = if *inclusive { value } else { value + 1 };
                    endpoint.to_string()
                },
            );
            format!("{min} {glyph} {high}")
        }
        IndexExpr::Runtime(source) => format!("<runtime:{source:?}>"),
        IndexExpr::Affine { base, offset } if *offset == 0 => {
            // A zero offset contributes no operator. Preserve the base's actual binding strength
            // so a surrounding division still groups an additive base when necessary.
            return format_figura_at_precedence(*base, types, interner, parent_precedence);
        }
        IndexExpr::Affine { base, offset } => {
            let (base, _) = format_figura_at_precedence(*base, types, interner, 1);
            if *offset < 0 {
                format!("{base} - {}", offset.unsigned_abs())
            } else {
                format!("{base} + {offset}")
            }
        }
        IndexExpr::Add { lhs, rhs } => {
            let (lhs, _) = format_figura_at_precedence(*lhs, types, interner, 1);
            let (rhs, _) = format_figura_at_precedence(*rhs, types, interner, 1);
            format!("{lhs} + {rhs}")
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let (lhs, _) = format_figura_at_precedence(*lhs, types, interner, 1);
            let (rhs, _) = format_figura_at_precedence(*rhs, types, interner, 2);
            format!("{lhs} - {rhs}")
        }
        IndexExpr::Divide { numerator, divisor } => {
            let (numerator, _) = format_figura_at_precedence(*numerator, types, interner, 2);
            format!("{numerator} / {divisor}")
        }
        IndexExpr::Scale { base, factor } => {
            let (base, _) = format_figura_at_precedence(*base, types, interner, 2);
            format!("{factor} * {base}")
        }
        IndexExpr::Tuple(dims) if dims.is_empty() => "[]".to_owned(),
        IndexExpr::Tuple(dims) => {
            let parts = dims
                .iter()
                .map(|dim| format_figura_at_precedence(*dim, types, interner, 0).0)
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{parts}]")
        }
        IndexExpr::Infer(_) | IndexExpr::Unspecified => "_".to_owned(),
    };
    let precedence = match types.get_index(index_id) {
        IndexExpr::Affine { .. } => 1,
        IndexExpr::Divide { .. } | IndexExpr::Scale { .. } => 2,
        _ => 3,
    };
    if precedence < parent_precedence {
        (format!("({text})"), precedence)
    } else {
        (text, precedence)
    }
}
