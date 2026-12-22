//! Compile-time index helpers for tensor/vector emission.
//!
//! Provides `i64s_from_literal_index` and `format_figura` for rendering `IndexExpr`
//! values as Rust scalar or bracket-delimited dimension strings.
use radix_types::{IndexExpr, IndexId, TypeTable};

#[must_use]
pub fn i64s_from_literal_index(index_id: IndexId, types: &TypeTable) -> Option<Vec<i64>> {
    match types.get_index(index_id) {
        IndexExpr::Literal(_)
        | IndexExpr::Affine { .. }
        | IndexExpr::Scale { .. }
        | IndexExpr::Add { .. }
        | IndexExpr::Subtract { .. }
        | IndexExpr::Divide { .. } => {
            let value = radix_types::evaluate_index_dimension(index_id, types).ok()??;
            Some(vec![i64::try_from(value).ok()?])
        }
        IndexExpr::Tuple(dims) => {
            let mut out = Vec::with_capacity(dims.len());
            for dim in dims {
                let value = radix_types::evaluate_index_dimension(*dim, types).ok()??;
                out.push(i64::try_from(value).ok()?);
            }
            Some(out)
        }
        IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => None,
    }
}

#[must_use]
pub fn format_figura(
    index_id: IndexId,
    types: &TypeTable,
    interner: &radix_lexer::Interner,
) -> String {
    match types.get_index(index_id) {
        IndexExpr::Literal(value) => value.to_string(),
        IndexExpr::Param(symbol) => interner.resolve(*symbol).to_owned(),
        IndexExpr::Runtime(source) => format!("runtime<{source:?}>"),
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => {
            let glyph = if *inclusive { "…" } else { "‥" };
            let high = max.map_or_else(
                || "∞".to_owned(),
                |value| (if *inclusive { value } else { value + 1 }).to_string(),
            );
            format!("{min} {glyph} {high}")
        }
        IndexExpr::Affine { base, offset } => {
            let base = format_figura(*base, types, interner);
            if *offset < 0 {
                format!("({base} - {})", offset.unsigned_abs())
            } else {
                format!("({base} + {offset})")
            }
        }
        IndexExpr::Add { lhs, rhs } => format!(
            "({} + {})",
            format_figura(*lhs, types, interner),
            format_figura(*rhs, types, interner)
        ),
        IndexExpr::Subtract { lhs, rhs } => format!(
            "({} - {})",
            format_figura(*lhs, types, interner),
            format_figura(*rhs, types, interner)
        ),
        IndexExpr::Scale { base, factor } => {
            format!("({} * {factor})", format_figura(*base, types, interner))
        }
        IndexExpr::Divide { numerator, divisor } => {
            format!(
                "({} / {divisor})",
                format_figura(*numerator, types, interner)
            )
        }
        IndexExpr::Tuple(dims) if dims.is_empty() => "[]".to_owned(),
        IndexExpr::Tuple(dims) => {
            let parts = dims
                .iter()
                .map(|dim| format_figura(*dim, types, interner))
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{parts}]")
        }
        IndexExpr::Infer(_) | IndexExpr::Unspecified => "_".to_owned(),
    }
}
