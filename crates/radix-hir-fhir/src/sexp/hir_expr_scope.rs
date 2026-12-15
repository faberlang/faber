//! Scoped catch payloads for expression forms.
use super::*;
use radix_hir::HirCatch;
use radix_types::TypeTable;

pub(super) fn encode_catch(c: &HirCatch, i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "catch",
        [
            encode_def_id(c.binding_def_id)?,
            encode_symbol(c.binding_name, i),
            c.binding_ty.map_or(Sexp::Nil, |ty| encode_u64(ty.0.into())),
            encode_hir_block(&c.body, i, &|e| encode_hir_expression(e, i))?,
            encode_span(c.span),
        ],
    ))
}
pub(super) fn decode_catch(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<HirCatch, HirArtifactError> {
    let a = children(v, "catch", 5)?;
    let binding_ty = if matches!(a[2], Sexp::Nil) {
        None
    } else {
        let ty = TypeId(index_number(&a[2])?);
        if ty.0 as usize >= types.type_count() {
            return Err(invalid("catch type outside table"));
        }
        Some(ty)
    };
    Ok(HirCatch {
        binding_def_id: decode_def_id(&a[0])?,
        binding_name: decode_symbol(&a[1], i)?,
        binding_ty,
        body: super::hir_body::decode_typed_block(
            &a[3],
            i,
            &|v, i| decode_hir_expression(v, i, types),
            types,
        )?,
        span: decode_span(&a[4])?,
    })
}

pub(super) fn read_type(v: &Sexp, types: &TypeTable) -> Result<TypeId, HirArtifactError> {
    let ty = TypeId(index_number(v)?);
    if ty.0 as usize >= types.type_count() {
        return Err(invalid("parameter type outside table"));
    }
    Ok(ty)
}
pub(super) fn optional_type(
    v: &Sexp,
    types: &TypeTable,
) -> Result<Option<TypeId>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        Ok(None)
    } else {
        Ok(Some(read_type(v, types)?))
    }
}
pub(super) fn encode_closure(
    params: &[radix_hir::HirParam],
    ret: Option<TypeId>,
    err: Option<TypeId>,
    body: &radix_hir::HirExpression,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let params = params
        .iter()
        .map(|p| encode_param(p, i))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node(
        "closure",
        [
            node("parameters", params),
            ret.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            err.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            encode_hir_expression(body, i)?,
        ],
    ))
}
pub(super) fn decode_closure(
    a: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<radix_hir::HirExpressionKind, HirArtifactError> {
    use radix_hir::HirExpressionKind as K;
    let [params, ret, err, body] = a else {
        return Err(invalid("invalid closure payload"));
    };
    let (tag, params) = index_tag(params)?;
    if tag != "parameters" {
        return Err(invalid("expected closure parameters"));
    }
    let params = params
        .iter()
        .map(|p| decode_param(p, i, types))
        .collect::<Result<_, _>>()?;
    Ok(K::Closure(
        params,
        optional_type(ret, types)?,
        optional_type(err, types)?,
        Box::new(decode_hir_expression(body, i, types)?),
    ))
}

/// Encode a callable parameter, including its optional default expression.
///
/// # Errors
/// Rejects invalid nested identities.
pub fn encode_param(p: &radix_hir::HirParam, i: &Interner) -> Result<Sexp, HirArtifactError> {
    use radix_hir::HirParamMode as M;
    Ok(node(
        "parameter",
        [
            encode_def_id(p.def_id)?,
            encode_symbol(p.name, i),
            encode_u64(p.ty.0.into()),
            Sexp::Symbol(
                match p.mode {
                    M::Owned => "owned",
                    M::Ref => "ref",
                    M::Mut => "mut",
                    M::From => "from",
                    M::Axis => "axis",
                }
                .into(),
            ),
            Sexp::Bool(p.optional),
            Sexp::Bool(p.sponte),
            p.default
                .as_ref()
                .map_or(Ok(Sexp::Nil), |v| encode_hir_expression(v, i))?,
            encode_span(p.span),
        ],
    ))
}

/// Decode a callable parameter against the destination type table.
///
/// # Errors
/// Rejects malformed nodes and out-of-table types.
pub fn decode_param(
    p: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<radix_hir::HirParam, HirArtifactError> {
    use radix_hir::{HirParam, HirParamMode as M};
    let a = children(p, "parameter", 8)?;
    let mode = match &a[3] {
        Sexp::Symbol(s) if s == "owned" => M::Owned,
        Sexp::Symbol(s) if s == "ref" => M::Ref,
        Sexp::Symbol(s) if s == "mut" => M::Mut,
        Sexp::Symbol(s) if s == "from" => M::From,
        Sexp::Symbol(s) if s == "axis" => M::Axis,
        _ => return Err(invalid("unknown parameter mode")),
    };
    let boolean = |v: &Sexp| {
        if let Sexp::Bool(b) = v {
            Ok(*b)
        } else {
            Err(invalid("expected parameter boolean"))
        }
    };
    Ok(HirParam {
        def_id: decode_def_id(&a[0])?,
        name: decode_symbol(&a[1], i)?,
        ty: read_type(&a[2], types)?,
        mode,
        optional: boolean(&a[4])?,
        sponte: boolean(&a[5])?,
        default: if matches!(a[6], Sexp::Nil) {
            None
        } else {
            Some(decode_hir_expression(&a[6], i, types)?)
        },
        span: decode_span(&a[7])?,
    })
}
