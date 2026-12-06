//! Borrow provenance summaries in canonical function order.
use super::*;
use crate::{
    FunctionProvenanceTableWire, FunctionProvenanceWire, LastUseWire, RegionRelationshipWire,
    ReturnedBorrowWire,
};

/// Encode provenance in function order, preserving each row's fact order.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_provenance(value: &FunctionProvenanceTableWire) -> Result<Sexp, HirArtifactError> {
    let mut rows = value.functions.iter().collect::<Vec<_>>();
    rows.sort_by_key(|row| row.function.0);
    let rows = rows
        .into_iter()
        .map(|row| {
            let returned = match &row.returned_borrow {
                ReturnedBorrowWire::None => node("none", []),
                ReturnedBorrowWire::Parameter(id) => node("parameter", [encode_def_id(*id)?]),
                ReturnedBorrowWire::Parameters(ids) => node(
                    "parameters",
                    ids.iter()
                        .map(|id| encode_def_id(*id))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                ReturnedBorrowWire::Definition(id) => node("definition", [encode_def_id(*id)?]),
                ReturnedBorrowWire::Receiver(id) => node("receiver", [encode_def_id(*id)?]),
                ReturnedBorrowWire::ReceiverAndParameters {
                    receiver,
                    parameters,
                } => {
                    let mut ids = vec![encode_def_id(*receiver)?];
                    ids.extend(
                        parameters
                            .iter()
                            .map(|id| encode_def_id(*id))
                            .collect::<Result<Vec<_>, _>>()?,
                    );
                    node("receiver-and-parameters", ids)
                }
            };
            let regions = row
                .required_regions
                .iter()
                .map(|r| {
                    Ok(node(
                        "region",
                        [encode_def_id(r.from)?, encode_def_id(r.to)?],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?;
            let uses = row
                .last_uses
                .iter()
                .map(|r| {
                    Ok(node(
                        "use",
                        [encode_def_id(r.borrower)?, encode_u64(u64::from(r.site.0))],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?;
            Ok(node(
                "function",
                [
                    encode_def_id(row.function)?,
                    returned,
                    node("regions", regions),
                    node("last-uses", uses),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node("provenance", rows))
}

/// Decode provenance summaries; enclosing artifact validation checks all references.
///
/// # Errors
/// Rejects malformed rows and invalid identities.
pub fn decode_provenance(value: &Sexp) -> Result<FunctionProvenanceTableWire, HirArtifactError> {
    let (tag, rows) = index_tag(value)?;
    if tag != "provenance" {
        return Err(invalid("expected provenance"));
    }
    let mut functions = Vec::with_capacity(rows.len());
    for row in rows {
        let args = children(row, "function", 4)?;
        let function = decode_def_id(&args[0])?;
        let (tag, values) = index_tag(&args[1])?;
        let returned_borrow = match (tag, values) {
            ("none", []) => ReturnedBorrowWire::None,
            ("parameter", [id]) => ReturnedBorrowWire::Parameter(decode_def_id(id)?),
            ("definition", [id]) => ReturnedBorrowWire::Definition(decode_def_id(id)?),
            ("receiver", [id]) => ReturnedBorrowWire::Receiver(decode_def_id(id)?),
            ("receiver-and-parameters", [receiver, parameters @ ..]) if !parameters.is_empty() => {
                ReturnedBorrowWire::ReceiverAndParameters {
                    receiver: decode_def_id(receiver)?,
                    parameters: parameters
                        .iter()
                        .map(decode_def_id)
                        .collect::<Result<Vec<_>, _>>()?,
                }
            }
            ("parameters", ids) if ids.len() >= 2 => ReturnedBorrowWire::Parameters(
                ids.iter()
                    .map(decode_def_id)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            _ => return Err(invalid("invalid returned borrow")),
        };
        let (tag, regions) = index_tag(&args[2])?;
        if tag != "regions" {
            return Err(invalid("expected regions"));
        }
        let required_regions = regions
            .iter()
            .map(|r| {
                let a = children(r, "region", 2)?;
                Ok(RegionRelationshipWire {
                    from: decode_def_id(&a[0])?,
                    to: decode_def_id(&a[1])?,
                })
            })
            .collect::<Result<Vec<_>, HirArtifactError>>()?;
        let (tag, uses) = index_tag(&args[3])?;
        if tag != "last-uses" {
            return Err(invalid("expected last uses"));
        }
        let last_uses = uses
            .iter()
            .map(|r| {
                let a = children(r, "use", 2)?;
                Ok(LastUseWire {
                    borrower: decode_def_id(&a[0])?,
                    site: radix_hir::HirId(index_number(&a[1])?),
                })
            })
            .collect::<Result<Vec<_>, HirArtifactError>>()?;
        functions.push(FunctionProvenanceWire {
            function,
            returned_borrow,
            required_regions,
            last_uses,
        });
    }
    Ok(FunctionProvenanceTableWire { functions })
}
