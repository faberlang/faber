//! Static shape contract shared by source and AIR attention lowering.

use crate::{IndexExpr, Type, TypeId, TypeTable};

/// Infer the fused ABI axes from Q `[kv, q_per_kv, seq, dim]` and K/V
/// `[kv, seq, dim]`. Shapes must be static and representable in MIR.
///
/// # Errors
/// Returns `attention_shape_unsupported` for incompatible or non-static shapes.
pub fn attention_axes(types: &TypeTable, operands: [TypeId; 3]) -> Result<[i64; 5], &'static str> {
    const ISSUE: &str = "attention_shape_unsupported";
    fn dims(types: &TypeTable, ty: TypeId) -> Option<Vec<u64>> {
        let shape = match types.get(ty) {
            Type::Tensor(_, shape) => shape,
            Type::Alias(_, target) => return dims(types, *target),
            _ => return None,
        };
        match types.get_index(*shape) {
            IndexExpr::Literal(n) => Some(vec![*n]),
            IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| match types.get_index(*dim) {
                    IndexExpr::Literal(n) => Some(*n),
                    _ => None,
                })
                .collect(),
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
    if [*kv, *qpk, *seq, *dim].contains(&0)
        || kv != kkv
        || kv != vkv
        || seq != kseq
        || seq != vseq
        || dim != kdim
        || dim != vdim
    {
        return Err(ISSUE);
    }
    let hidden = kv
        .checked_mul(*qpk)
        .and_then(|n| n.checked_mul(*dim))
        .ok_or(ISSUE)?;
    let [a, b, c, d, e] =
        [*kv, *qpk, *seq, *dim, hidden].map(|n| i64::try_from(n).map_err(|_| ISSUE));
    Ok([a?, b?, c?, d?, e?])
}
