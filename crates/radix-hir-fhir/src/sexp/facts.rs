//! Function fact tables in canonical definition order.
use super::*;
use crate::{CaptureFactWire, CaptureModeWire, FunctionFactTableWire, FunctionFactWire};

fn rows<'a>(value: &'a Sexp, expected: &str) -> Result<&'a [Sexp], HirArtifactError> {
    let (tag, values) = index_tag(value)?;
    if tag != expected {
        return Err(invalid("unexpected function fact section"));
    }
    Ok(values)
}

fn fact(value: &FunctionFactWire) -> Result<Sexp, HirArtifactError> {
    let mut edges = value.call_edges.clone();
    edges.sort_unstable_by_key(|id| id.0);
    let mut captures = value.captures.clone();
    captures.sort_by_key(|row| row.def_id.0);
    let mut params = value.param_modes.clone();
    params.sort_by_key(|row| row.0.0);
    Ok(node(
        "fact",
        [
            Sexp::Bool(value.has_direct_failure),
            Sexp::Bool(value.may_fail),
            Sexp::Bool(value.is_async),
            Sexp::Bool(value.is_generator),
            Sexp::Bool(value.requires_await),
            node(
                "calls",
                edges
                    .into_iter()
                    .map(encode_def_id)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "captures",
                captures
                    .iter()
                    .map(|row| {
                        Ok(node(
                            "capture",
                            [
                                encode_def_id(row.def_id)?,
                                Sexp::Symbol(
                                    match row.mode {
                                        CaptureModeWire::Read => "read",
                                        CaptureModeWire::Mutate => "mutate",
                                        CaptureModeWire::Consume => "consume",
                                    }
                                    .into(),
                                ),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "parameters",
                params
                    .iter()
                    .map(|(id, mode)| {
                        Ok(node(
                            "parameter",
                            [encode_def_id(*id)?, encode_semantic_param_mode(*mode)],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            value
                .err_ty
                .map_or(Sexp::Nil, |id| encode_u64(u64::from(id.0))),
        ],
    ))
}

fn boolean(value: &Sexp) -> Result<bool, HirArtifactError> {
    match value {
        Sexp::Bool(b) => Ok(*b),
        _ => Err(invalid("expected function fact boolean")),
    }
}
fn read_fact(value: &Sexp) -> Result<FunctionFactWire, HirArtifactError> {
    let a = children(value, "fact", 9)?;
    let captures = rows(&a[6], "captures")?
        .iter()
        .map(|row| {
            let c = children(row, "capture", 2)?;
            let mode = match &c[1] {
                Sexp::Symbol(s) if s == "read" => CaptureModeWire::Read,
                Sexp::Symbol(s) if s == "mutate" => CaptureModeWire::Mutate,
                Sexp::Symbol(s) if s == "consume" => CaptureModeWire::Consume,
                _ => return Err(invalid("unknown capture mode")),
            };
            Ok(CaptureFactWire {
                def_id: decode_def_id(&c[0])?,
                mode,
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    let params = rows(&a[7], "parameters")?
        .iter()
        .map(|row| {
            let p = children(row, "parameter", 2)?;
            Ok((decode_def_id(&p[0])?, decode_semantic_param_mode(&p[1])?))
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok(FunctionFactWire {
        has_direct_failure: boolean(&a[0])?,
        may_fail: boolean(&a[1])?,
        is_async: boolean(&a[2])?,
        is_generator: boolean(&a[3])?,
        requires_await: boolean(&a[4])?,
        call_edges: rows(&a[5], "calls")?
            .iter()
            .map(decode_def_id)
            .collect::<Result<_, _>>()?,
        captures,
        param_modes: params,
        err_ty: if matches!(a[8], Sexp::Nil) {
            None
        } else {
            Some(TypeId(index_number(&a[8])?))
        },
    })
}

/// Encode function and entry facts, sorting all map- and set-derived rows by definition.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_function_facts(value: &FunctionFactTableWire) -> Result<Sexp, HirArtifactError> {
    let mut entries: Vec<_> = value.entries.iter().collect();
    entries.sort_by_key(|(id, _)| id.0);
    Ok(node(
        "function-facts",
        [
            node(
                "entries",
                entries
                    .into_iter()
                    .map(|(id, f)| Ok(node("entry", [encode_def_id(*id)?, fact(f)?])))
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            value
                .entry
                .as_ref()
                .map(fact)
                .transpose()?
                .unwrap_or(Sexp::Nil),
        ],
    ))
}

/// Decode function facts; references must be checked against the artifact arenas.
///
/// # Errors
/// Rejects malformed rows and identities.
pub fn decode_function_facts(value: &Sexp) -> Result<FunctionFactTableWire, HirArtifactError> {
    let a = children(value, "function-facts", 2)?;
    let entries = rows(&a[0], "entries")?
        .iter()
        .map(|row| {
            let e = children(row, "entry", 2)?;
            Ok((decode_def_id(&e[0])?, read_fact(&e[1])?))
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok(FunctionFactTableWire {
        entries,
        entry: if matches!(a[1], Sexp::Nil) {
            None
        } else {
            Some(read_fact(&a[1])?)
        },
    })
}
