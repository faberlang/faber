//! Runtime shape obligations and generic-size witnesses.
use super::*;
use crate::{
    CallSizeBindingsWire, FunctionSizeBindingsWire, RuntimeSizeBindingWire,
    ShapeCallObligationsWire, ShapeFunctionObligationsWire, ShapeObligationTableWire,
    ShapeRelationBoundaryWire as Boundary, ShapeRelationWire, ShapeStoreObligationsWire,
};
use radix_hir::HirId;

fn number(v: u32) -> Sexp {
    encode_u64(u64::from(v))
}
fn relations(rows: &[ShapeRelationWire]) -> Sexp {
    node(
        "relations",
        rows.iter().map(|r| {
            node(
                "relation",
                [
                    number(r.left.0),
                    number(r.right.0),
                    encode_span(r.span),
                    Sexp::Symbol(
                        match r.boundary {
                            Boundary::Call => "call",
                            Boundary::FunctionEntry => "function-entry",
                            Boundary::FunctionReturn => "function-return",
                            Boundary::Store => "store",
                        }
                        .into(),
                    ),
                ],
            )
        }),
    )
}
fn bindings(rows: &[RuntimeSizeBindingWire]) -> Sexp {
    node(
        "bindings",
        rows.iter().map(|r| {
            node(
                "binding",
                [
                    number(r.parameter),
                    number(r.witness.0),
                    encode_span(r.span),
                ],
            )
        }),
    )
}
fn rows<'a>(value: &'a Sexp, expected: &str) -> Result<&'a [Sexp], HirArtifactError> {
    let (tag, entries) = index_tag(value)?;
    if tag != expected {
        return Err(invalid("unexpected shape section"));
    }
    Ok(entries)
}
fn decode_relations(value: &Sexp) -> Result<Vec<ShapeRelationWire>, HirArtifactError> {
    rows(value, "relations")?
        .iter()
        .map(|r| {
            let a = children(r, "relation", 4)?;
            let boundary = match &a[3] {
                Sexp::Symbol(s) => match s.as_str() {
                    "call" => Boundary::Call,
                    "function-entry" => Boundary::FunctionEntry,
                    "function-return" => Boundary::FunctionReturn,
                    "store" => Boundary::Store,
                    _ => return Err(invalid("invalid shape boundary")),
                },
                _ => return Err(invalid("invalid shape boundary")),
            };
            Ok(ShapeRelationWire {
                left: IndexId(index_number(&a[0])?),
                right: IndexId(index_number(&a[1])?),
                span: decode_span(&a[2])?,
                boundary,
            })
        })
        .collect()
}
fn decode_bindings(value: &Sexp) -> Result<Vec<RuntimeSizeBindingWire>, HirArtifactError> {
    rows(value, "bindings")?
        .iter()
        .map(|r| {
            let a = children(r, "binding", 3)?;
            Ok(RuntimeSizeBindingWire {
                parameter: index_number(&a[0])?,
                witness: IndexId(index_number(&a[1])?),
                span: decode_span(&a[2])?,
            })
        })
        .collect()
}

/// Encode shape facts in canonical site order while preserving nested fact order.
///
/// # Errors
/// Rejects invalid function definition identities.
pub fn encode_shape_obligations(
    value: &ShapeObligationTableWire,
) -> Result<Sexp, HirArtifactError> {
    let mut calls: Vec<_> = value.calls.iter().collect();
    calls.sort_by_key(|r| r.call.0);
    let mut call_sizes: Vec<_> = value.call_size_bindings.iter().collect();
    call_sizes.sort_by_key(|r| r.call.0);
    let mut functions: Vec<_> = value.functions.iter().collect();
    functions.sort_by_key(|r| r.function.0);
    let mut stores: Vec<_> = value.stores.iter().collect();
    stores.sort_by_key(|r| r.initializer.0);
    let mut function_sizes: Vec<_> = value.function_size_bindings.iter().collect();
    function_sizes.sort_by_key(|r| r.function.0);
    let mut proven = value.proven_indexes.clone();
    proven.sort_by_key(|id| id.0);
    let mut sections = vec![
        node(
            "calls",
            calls
                .iter()
                .map(|r| node("call", [number(r.call.0), relations(&r.relations)])),
        ),
        node(
            "call-size-bindings",
            call_sizes
                .iter()
                .map(|r| node("call", [number(r.call.0), bindings(&r.bindings)])),
        ),
        node(
            "functions",
            functions
                .iter()
                .map(|r| {
                    Ok(node(
                        "function",
                        [encode_def_id(r.function)?, relations(&r.relations)],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?,
        ),
        node(
            "stores",
            stores
                .iter()
                .map(|r| node("store", [number(r.initializer.0), relations(&r.relations)])),
        ),
        node(
            "function-size-bindings",
            function_sizes
                .iter()
                .map(|r| {
                    Ok(node(
                        "function",
                        [encode_def_id(r.function)?, bindings(&r.bindings)],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?,
        ),
        node("proven-indexes", proven.iter().map(|id| number(id.0))),
    ];
    for (tag, ids) in [
        ("proven-slices", &value.proven_slices),
        ("proven-ats", &value.proven_ats),
        ("suffix-slices", &value.suffix_slices),
    ] {
        if !ids.is_empty() {
            let mut sorted = ids.clone();
            sorted.sort_by_key(|id| id.0);
            sections.push(node(tag, sorted.iter().map(|id| number(id.0))));
        }
    }
    Ok(node("shape-obligations", sections))
}

/// Decode shape facts; enclosing artifact validation checks references and uniqueness.
///
/// # Errors
/// Rejects malformed nodes, invalid identities and out-of-range offsets.
pub fn decode_shape_obligations(
    value: &Sexp,
) -> Result<ShapeObligationTableWire, HirArtifactError> {
    let (tag, a) = index_tag(value)?;
    if tag != "shape-obligations" || a.len() < 6 {
        return Err(invalid("unexpected shape-obligations node"));
    }
    let mut proven_slices = None;
    let mut proven_ats = None;
    let mut suffix_slices = None;
    let decode_id_list = |entries: &[Sexp]| -> Result<Vec<HirId>, HirArtifactError> {
        entries
            .iter()
            .map(|r| Ok(HirId(index_number(r)?)))
            .collect()
    };
    for extra in &a[6..] {
        let (extra_tag, entries) = index_tag(extra)?;
        let slot = match extra_tag {
            "proven-slices" => &mut proven_slices,
            "proven-ats" => &mut proven_ats,
            "suffix-slices" => &mut suffix_slices,
            _ => return Err(invalid("unexpected shape section")),
        };
        if slot.is_some() {
            return Err(invalid("duplicate shape section"));
        }
        *slot = Some(decode_id_list(entries)?);
    }
    Ok(ShapeObligationTableWire {
        calls: rows(&a[0], "calls")?
            .iter()
            .map(|r| {
                let v = children(r, "call", 2)?;
                Ok(ShapeCallObligationsWire {
                    call: HirId(index_number(&v[0])?),
                    relations: decode_relations(&v[1])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        call_size_bindings: rows(&a[1], "call-size-bindings")?
            .iter()
            .map(|r| {
                let v = children(r, "call", 2)?;
                Ok(CallSizeBindingsWire {
                    call: HirId(index_number(&v[0])?),
                    bindings: decode_bindings(&v[1])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        functions: rows(&a[2], "functions")?
            .iter()
            .map(|r| {
                let v = children(r, "function", 2)?;
                Ok(ShapeFunctionObligationsWire {
                    function: decode_def_id(&v[0])?,
                    relations: decode_relations(&v[1])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        stores: rows(&a[3], "stores")?
            .iter()
            .map(|r| {
                let v = children(r, "store", 2)?;
                Ok(ShapeStoreObligationsWire {
                    initializer: HirId(index_number(&v[0])?),
                    relations: decode_relations(&v[1])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        function_size_bindings: rows(&a[4], "function-size-bindings")?
            .iter()
            .map(|r| {
                let v = children(r, "function", 2)?;
                Ok(FunctionSizeBindingsWire {
                    function: decode_def_id(&v[0])?,
                    bindings: decode_bindings(&v[1])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        proven_indexes: decode_id_list(rows(&a[5], "proven-indexes")?)?,
        proven_slices: proven_slices.unwrap_or_default(),
        proven_ats: proven_ats.unwrap_or_default(),
        suffix_slices: suffix_slices.unwrap_or_default(),
    })
}

/// Encode compiler-recognized contract identities and selective-import bindings.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_contract_roles(value: &crate::ContractRolesWire) -> Result<Sexp, HirArtifactError> {
    let optional = |id: Option<DefId>| id.map_or(Ok(Sexp::Nil), encode_def_id);
    let ordered = |ids: &[DefId]| -> Result<Vec<Sexp>, HirArtifactError> {
        let mut ids = ids.to_vec();
        ids.sort_by_key(|id| id.0);
        ids.into_iter().map(encode_def_id).collect()
    };
    Ok(node(
        "contract-roles",
        [
            node("ordering", [optional(value.ordering)?]),
            node("ordering-bindings", ordered(&value.ordering_bindings)?),
            node("closing", [optional(value.closing)?]),
            node("sinking", [optional(value.sinking)?]),
            node("sinking-bindings", ordered(&value.sinking_bindings)?),
        ],
    ))
}

/// Decode compiler-recognized contract identities; artifact validation checks references.
///
/// # Errors
/// Rejects malformed nodes and invalid definition identities.
pub fn decode_contract_roles(value: &Sexp) -> Result<crate::ContractRolesWire, HirArtifactError> {
    let a = children(value, "contract-roles", 5)?;
    let optional = |value: &Sexp| {
        if matches!(value, Sexp::Nil) {
            Ok(None)
        } else {
            decode_def_id(value).map(Some)
        }
    };
    Ok(crate::ContractRolesWire {
        ordering: optional(&children(&a[0], "ordering", 1)?[0])?,
        ordering_bindings: rows(&a[1], "ordering-bindings")?
            .iter()
            .map(decode_def_id)
            .collect::<Result<_, _>>()?,
        closing: optional(&children(&a[2], "closing", 1)?[0])?,
        sinking: optional(&children(&a[3], "sinking", 1)?[0])?,
        sinking_bindings: rows(&a[4], "sinking-bindings")?
            .iter()
            .map(decode_def_id)
            .collect::<Result<_, _>>()?,
    })
}
