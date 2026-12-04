//! Carried reductions and sort scopes.
use super::*;
use radix_hir::*;
use radix_types::TypeTable;

fn binding(v: &(DefId, Symbol), i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "binding",
        [encode_def_id(v.0)?, encode_symbol(v.1, i)],
    ))
}
fn read_binding(v: &Sexp, i: &mut Interner) -> Result<(DefId, Symbol), HirArtifactError> {
    let a = children(v, "binding", 2)?;
    Ok((decode_def_id(&a[0])?, decode_symbol(&a[1], i)?))
}
fn block(v: &HirBlock, i: &Interner) -> Result<Sexp, HirArtifactError> {
    encode_hir_block(v, i, &|e| encode_hir_expression(e, i))
}
fn read_block(v: &Sexp, i: &mut Interner, types: &TypeTable) -> Result<HirBlock, HirArtifactError> {
    super::hir_body::decode_typed_block(v, i, &|e, i| decode_hir_expression(e, i, types), types)
}
pub(super) fn encode_reduce(v: &HirExpressionKind, i: &Interner) -> Result<Sexp, HirArtifactError> {
    use HirExpressionKind as K;
    match v {
        K::CarriedReduction { init, carry, walk } => Ok(node(
            "carried-reduction",
            [
                encode_hir_expression(init, i)?,
                binding(carry, i)?,
                encode_hir_expression(walk, i)?,
            ],
        )),
        K::CarriedReduce {
            init,
            carry,
            state_ty,
            levels,
            nest,
        } => Ok(node(
            "carried-reduce",
            [
                encode_hir_expression(init, i)?,
                binding(carry, i)?,
                state_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
                encode_u64(u64::try_from(*levels).map_err(|_| invalid("level count overflow"))?),
                encode_hir_expression(nest, i)?,
            ],
        )),
        K::Sort {
            direction,
            source_mode,
            source,
            binding: b,
            body,
            mutable,
        } => Ok(node(
            "sort",
            [
                match direction {
                    HirSortDirection::Ascending => node("ascending", []),
                    HirSortDirection::Descending => node("descending", []),
                    HirSortDirection::Param(s) => node("parameter", [encode_symbol(*s, i)]),
                },
                Sexp::Symbol(
                    match source_mode {
                        HirSortSource::Values => "values",
                        HirSortSource::Keys => "keys",
                    }
                    .into(),
                ),
                encode_hir_expression(source, i)?,
                b.as_ref().map_or(Ok(Sexp::Nil), |b| binding(b, i))?,
                body.as_ref().map_or(Ok(Sexp::Nil), |b| block(b, i))?,
                Sexp::Bool(*mutable),
            ],
        )),
        _ => Err(invalid("expected reduction or sort")),
    }
}
pub(super) fn decode_reduce(
    tag: &str,
    a: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<HirExpressionKind, HirArtifactError> {
    use HirExpressionKind as K;
    Ok(match (tag, a) {
        ("carried-reduction", [init, carry, walk]) => K::CarriedReduction {
            init: Box::new(decode_hir_expression(init, i, types)?),
            carry: read_binding(carry, i)?,
            walk: Box::new(decode_hir_expression(walk, i, types)?),
        },
        ("carried-reduce", [init, carry, ty, levels, nest]) => {
            let state_ty = if matches!(ty, Sexp::Nil) {
                None
            } else {
                let ty = TypeId(index_number(ty)?);
                if ty.0 as usize >= types.type_count() {
                    return Err(invalid("state type outside table"));
                }
                Some(ty)
            };
            K::CarriedReduce {
                init: Box::new(decode_hir_expression(init, i, types)?),
                carry: read_binding(carry, i)?,
                state_ty,
                levels: usize::try_from(decode_u64(levels)?)
                    .map_err(|_| invalid("level count overflow"))?,
                nest: Box::new(decode_hir_expression(nest, i, types)?),
            }
        }
        ("sort", [direction, mode, source, b, body, Sexp::Bool(mutable)]) => {
            let direction = match index_tag(direction)? {
                ("ascending", []) => HirSortDirection::Ascending,
                ("descending", []) => HirSortDirection::Descending,
                ("parameter", [s]) => HirSortDirection::Param(decode_symbol(s, i)?),
                _ => return Err(invalid("unknown sort direction")),
            };
            let source_mode = match mode {
                Sexp::Symbol(s) if s == "values" => HirSortSource::Values,
                Sexp::Symbol(s) if s == "keys" => HirSortSource::Keys,
                _ => return Err(invalid("unknown sort source")),
            };
            K::Sort {
                direction,
                source_mode,
                source: Box::new(decode_hir_expression(source, i, types)?),
                binding: if matches!(b, Sexp::Nil) {
                    None
                } else {
                    Some(read_binding(b, i)?)
                },
                body: if matches!(body, Sexp::Nil) {
                    None
                } else {
                    Some(read_block(body, i, types)?)
                },
                mutable: *mutable,
            }
        }
        _ => return Err(invalid("unknown reduction or sort arity")),
    })
}
