//! Static shape contract shared by source and AIR attention lowering.

use crate::{IndexExpr, Type, TypeId, TypeTable};

/// Infer the fused ABI axes from Q `[kv, q_per_kv, seq, dim]` and K/V
/// `[kv, seq, dim]`. Shapes must be static and representable in MIR.
///
/// # Errors
/// Returns `attention_shape_unsupported` for incompatible or non-static shapes.
pub fn attention_axes(types: &TypeTable, operands: [TypeId; 3]) -> Result<[i64; 5], &'static str> {
    attention_axes_for_cache(types, operands, false)
}

/// Infer attention axes, allowing cache capacity to differ from query rows when cached.
/// Cached query rows may be empty or runtime-shaped; runtime rows use a placeholder axis.
///
/// # Errors
/// Returns `attention_shape_unsupported` for incompatible or non-static shapes.
pub fn attention_axes_for_cache(
    types: &TypeTable,
    operands: [TypeId; 3],
    cached: bool,
) -> Result<[i64; 5], &'static str> {
    const ISSUE: &str = "attention_shape_unsupported";
    fn dims(types: &TypeTable, ty: TypeId) -> Option<Vec<crate::IndexId>> {
        let shape = match types.get(ty) {
            Type::Tensor(_, shape) => shape,
            Type::Alias(_, target) => return dims(types, *target),
            _ => return None,
        };
        match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => Some(dims.clone()),
            _ => None,
        }
    }
    let [q, k, v] = operands.map(|ty| dims(types, ty));
    let (Some(q), Some(k), Some(v)) = (q, k, v) else {
        return Err(ISSUE);
    };
    let ([kv, qpk, seq, dim], [kkv, kseq, kdim], [vkv, vseq, vdim]) =
        (q.as_slice(), k.as_slice(), v.as_slice())
    else {
        return Err(ISSUE);
    };
    let literal = |id| match types.get_index(id) {
        IndexExpr::Literal(n) if *n > 0 => Some(*n),
        _ => None,
    };
    let query_rows = match types.get_index(*seq) {
        IndexExpr::Literal(n) if cached || *n > 0 => Some(*n),
        // The actual query extent travels through the signature's axis binding.
        // The positive value is only a structural placeholder in the MIR plan.
        IndexExpr::Param(_) | IndexExpr::Runtime(_) if cached => Some(1),
        _ => None,
    };
    let (Some(kv), Some(qpk), Some(seq), Some(dim)) =
        (literal(*kv), literal(*qpk), query_rows, literal(*dim))
    else {
        return Err(ISSUE);
    };
    if literal(*kkv) != Some(kv)
        || literal(*vkv) != Some(kv)
        || literal(*kdim) != Some(dim)
        || literal(*vdim) != Some(dim)
        || !types.index_equals(*kseq, *vseq)
        || matches!(types.get_index(*kseq), IndexExpr::Literal(0))
        || (!cached && literal(*kseq) != Some(seq))
    {
        return Err(ISSUE);
    }
    let hidden = kv
        .checked_mul(qpk)
        .and_then(|n| n.checked_mul(dim))
        .ok_or(ISSUE)?;
    let [a, b, c, d, e] = [kv, qpk, seq, dim, hidden].map(|n| i64::try_from(n).map_err(|_| ISSUE));
    Ok([a?, b?, c?, d?, e?])
}
