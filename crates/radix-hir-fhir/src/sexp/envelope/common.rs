use super::*;

pub(in crate::sexp) fn hir_id(v: radix_hir::HirId) -> Sexp {
    encode_u64(u64::from(v.0))
}

pub(in crate::sexp) fn read_hir_id(v: &Sexp) -> Result<radix_hir::HirId, HirArtifactError> {
    Ok(radix_hir::HirId(index_number(v)?))
}

pub(super) fn anchor(v: &HirSourceAnchorId) -> Sexp {
    encode_u64(u64::from(v.0))
}

pub(super) fn read_anchor(v: &Sexp) -> Result<HirSourceAnchorId, HirArtifactError> {
    Ok(HirSourceAnchorId(index_number(v)?))
}

pub(super) fn ty_id(v: TypeId) -> Sexp {
    encode_u64(u64::from(v.0))
}

pub(super) fn read_ty_id(v: &Sexp) -> Result<TypeId, HirArtifactError> {
    Ok(TypeId(index_number(v)?))
}

pub(super) fn read_i64(v: &Sexp) -> Result<i64, HirArtifactError> {
    i64::try_from(decode_i128(v)?).map_err(|_| invalid("signed integer out of range"))
}

pub(in crate::sexp) fn text(v: &str) -> Sexp {
    Sexp::Str(v.to_owned())
}

pub(in crate::sexp) fn read_text(v: &Sexp) -> Result<String, HirArtifactError> {
    match v {
        Sexp::Str(s) => Ok(s.clone()),
        _ => Err(invalid("expected text")),
    }
}

pub(super) fn optional_text(v: &Option<String>) -> Sexp {
    v.as_deref().map_or(Sexp::Nil, text)
}

pub(super) fn read_optional_text(v: &Sexp) -> Result<Option<String>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        Ok(None)
    } else {
        Ok(Some(read_text(v)?))
    }
}

pub(super) fn bool_atom(v: bool) -> Sexp {
    Sexp::Bool(v)
}

pub(super) fn read_bool(v: &Sexp) -> Result<bool, HirArtifactError> {
    match v {
        Sexp::Bool(b) => Ok(*b),
        _ => Err(invalid("expected boolean")),
    }
}

pub(super) fn symbols<'a>(
    values: impl IntoIterator<Item = &'a Symbol>,
    interner: &Interner,
) -> Sexp {
    node(
        "symbols",
        values.into_iter().map(|s| encode_symbol(*s, interner)),
    )
}

pub(super) fn read_symbols(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<Symbol>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "symbols" {
        return Err(invalid("expected symbols node"));
    }
    rest.iter().map(|v| decode_symbol(v, interner)).collect()
}

pub(super) fn deprecation(value: &DeprecationWire) -> Sexp {
    node(
        "deprecation",
        [
            optional_text(&value.since),
            optional_text(&value.note),
            optional_text(&value.replace),
            optional_text(&value.retired),
        ],
    )
}

pub(super) fn read_deprecation(value: &Sexp) -> Result<DeprecationWire, HirArtifactError> {
    let args = children(value, "deprecation", 4)?;
    Ok(DeprecationWire {
        since: read_optional_text(&args[0])?,
        note: read_optional_text(&args[1])?,
        replace: read_optional_text(&args[2])?,
        retired: read_optional_text(&args[3])?,
    })
}

// ---------------------------------------------------------------------------
// Presentation
// ---------------------------------------------------------------------------

pub(super) fn owner_ref(v: Option<&HirOwnerRef>) -> Result<Sexp, HirArtifactError> {
    Ok(match v {
        None => Sexp::Nil,
        Some(HirOwnerRef::Hir(id)) => node("hir", [hir_id(*id)]),
        Some(HirOwnerRef::Def(def_id)) => encode_def_id(*def_id)?,
    })
}

pub(super) fn read_owner_ref(v: &Sexp) -> Result<Option<HirOwnerRef>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        return Ok(None);
    }
    let (tag, rest) = index_tag(v)?;
    Ok(Some(match (tag, rest) {
        ("hir", [id]) => HirOwnerRef::Hir(read_hir_id(id)?),
        ("def", [_, _]) => HirOwnerRef::Def(decode_def_id(v)?),
        _ => return Err(invalid("expected owner reference")),
    }))
}
