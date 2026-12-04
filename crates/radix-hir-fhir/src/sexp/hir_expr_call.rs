//! Call arguments and explicit type arguments.
use super::*;
use radix_hir::{HirArgMarker, HirCallArg};
use radix_types::TypeTable;

fn marker(v: Option<HirArgMarker>) -> Sexp {
    match v {
        None => Sexp::Nil,
        Some(v) => Sexp::Symbol(
            match v {
                HirArgMarker::Ref => "ref",
                HirArgMarker::Mut => "mut",
                HirArgMarker::Own => "own",
                HirArgMarker::Copy => "copy",
                HirArgMarker::Axis => "axis",
            }
            .into(),
        ),
    }
}
fn read_marker(v: &Sexp) -> Result<Option<HirArgMarker>, HirArtifactError> {
    Ok(match v {
        Sexp::Nil => None,
        Sexp::Symbol(s) if s == "ref" => Some(HirArgMarker::Ref),
        Sexp::Symbol(s) if s == "mut" => Some(HirArgMarker::Mut),
        Sexp::Symbol(s) if s == "own" => Some(HirArgMarker::Own),
        Sexp::Symbol(s) if s == "copy" => Some(HirArgMarker::Copy),
        Sexp::Symbol(s) if s == "axis" => Some(HirArgMarker::Axis),
        _ => return Err(invalid("unknown argument marker")),
    })
}
pub(super) fn encode_call_args(
    types: &[TypeId],
    args: &[HirCallArg],
    error: Option<DefId>,
    i: &Interner,
) -> Result<[Sexp; 3], HirArtifactError> {
    Ok([
        node("types", types.iter().map(|t| encode_u64(t.0.into()))),
        node(
            "arguments",
            args.iter()
                .map(|a| {
                    Ok(node(
                        "argument",
                        [
                            a.name.map_or(Sexp::Nil, |s| encode_symbol(s, i)),
                            Sexp::Bool(a.spread),
                            marker(a.marker),
                            encode_hir_expression(&a.expr, i)?,
                            encode_span(a.span),
                        ],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?,
        ),
        error.map_or(Ok(Sexp::Nil), encode_def_id)?,
    ])
}
pub(super) fn decode_call_args(
    t: &Sexp,
    a: &Sexp,
    e: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<(Vec<TypeId>, Vec<HirCallArg>, Option<DefId>), HirArtifactError> {
    let (tag, ts) = index_tag(t)?;
    if tag != "types" {
        return Err(invalid("expected call types"));
    }
    let ts = ts
        .iter()
        .map(|v| {
            let ty = TypeId(index_number(v)?);
            if ty.0 as usize >= types.type_count() {
                return Err(invalid("call type outside table"));
            }
            Ok(ty)
        })
        .collect::<Result<_, HirArtifactError>>()?;
    let (tag, args) = index_tag(a)?;
    if tag != "arguments" {
        return Err(invalid("expected call arguments"));
    }
    let args = args
        .iter()
        .map(|v| {
            let a = children(v, "argument", 5)?;
            let spread = match a[1] {
                Sexp::Bool(v) => v,
                _ => return Err(invalid("expected spread boolean")),
            };
            Ok(HirCallArg {
                name: if matches!(a[0], Sexp::Nil) {
                    None
                } else {
                    Some(decode_symbol(&a[0], i)?)
                },
                spread,
                marker: read_marker(&a[2])?,
                expr: decode_hir_expression(&a[3], i, types)?,
                span: decode_span(&a[4])?,
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok((
        ts,
        args,
        if matches!(e, Sexp::Nil) {
            None
        } else {
            Some(decode_def_id(e)?)
        },
    ))
}
