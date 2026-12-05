//! GPU builtin identity rows.
use super::*;
use crate::GpuBuiltinWire as G;

fn name(value: G) -> &'static str {
    match value {
        G::GlobalInvocationX => "global-invocation-x",
        G::GlobalInvocationY => "global-invocation-y",
        G::GlobalInvocationZ => "global-invocation-z",
        G::GlobalInvocationId => "global-invocation-id",
        G::WorkgroupIdX => "workgroup-id-x",
        G::WorkgroupIdY => "workgroup-id-y",
        G::WorkgroupIdZ => "workgroup-id-z",
        G::WorkgroupId => "workgroup-id",
        G::LocalInvocationIdX => "local-invocation-id-x",
        G::LocalInvocationIdY => "local-invocation-id-y",
        G::LocalInvocationIdZ => "local-invocation-id-z",
        G::LocalInvocationId => "local-invocation-id",
        G::WorkgroupSizeX => "workgroup-size-x",
        G::WorkgroupSizeY => "workgroup-size-y",
        G::WorkgroupSizeZ => "workgroup-size-z",
    }
}
fn read_name(value: &Sexp) -> Result<G, HirArtifactError> {
    let Sexp::Symbol(value) = value else {
        return Err(invalid("expected gpu builtin"));
    };
    Ok(match value.as_str() {
        "global-invocation-x" => G::GlobalInvocationX,
        "global-invocation-y" => G::GlobalInvocationY,
        "global-invocation-z" => G::GlobalInvocationZ,
        "global-invocation-id" => G::GlobalInvocationId,
        "workgroup-id-x" => G::WorkgroupIdX,
        "workgroup-id-y" => G::WorkgroupIdY,
        "workgroup-id-z" => G::WorkgroupIdZ,
        "workgroup-id" => G::WorkgroupId,
        "local-invocation-id-x" => G::LocalInvocationIdX,
        "local-invocation-id-y" => G::LocalInvocationIdY,
        "local-invocation-id-z" => G::LocalInvocationIdZ,
        "local-invocation-id" => G::LocalInvocationId,
        "workgroup-size-x" => G::WorkgroupSizeX,
        "workgroup-size-y" => G::WorkgroupSizeY,
        "workgroup-size-z" => G::WorkgroupSizeZ,
        _ => return Err(invalid("unknown gpu builtin")),
    })
}

/// Encode builtin assignments in definition order.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_gpu_builtins(rows: &[(DefId, G)]) -> Result<Sexp, HirArtifactError> {
    let mut rows = rows.iter().collect::<Vec<_>>();
    rows.sort_by_key(|(id, _)| id.0);
    let rows = rows
        .into_iter()
        .map(|(id, builtin)| {
            Ok(node(
                "builtin",
                [encode_def_id(*id)?, Sexp::Symbol(name(*builtin).into())],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node("gpu-builtins", rows))
}

/// Decode builtin assignments. Definition references still need artifact integrity validation.
///
/// # Errors
/// Rejects malformed rows, invalid identities, and unknown builtin names.
pub fn decode_gpu_builtins(value: &Sexp) -> Result<Vec<(DefId, G)>, HirArtifactError> {
    let (tag, rows) = index_tag(value)?;
    if tag != "gpu-builtins" {
        return Err(invalid("expected gpu builtins"));
    }
    rows.iter()
        .map(|row| {
            let a = children(row, "builtin", 2)?;
            Ok((decode_def_id(&a[0])?, read_name(&a[1])?))
        })
        .collect()
}
