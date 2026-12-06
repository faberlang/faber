//! Tensor edge dispatch, shift provenance, and ordering facts.
use super::*;
use crate::*;
use radix_hir::{HirId, WordDivisionPolicy, WordRouteFact};

fn num(n: u32) -> Sexp {
    encode_u64(u64::from(n))
}
fn rows<'a>(v: &'a Sexp, tag: &str) -> Result<&'a [Sexp], HirArtifactError> {
    let (actual, rows) = index_tag(v)?;
    if actual != tag {
        return Err(invalid("unexpected edge section"));
    }
    Ok(rows)
}
fn policy(v: ResolvedTensorEdgePolicyWire) -> Result<Sexp, HirArtifactError> {
    use ResolvedTensorEdgePolicyWire::*;
    Ok(match v {
        Builtin(p) => node("builtin", [encode_builtin_tensor_edge_policy(p)]),
        Custom {
            policy_def,
            remap,
            transform,
        } => node(
            "custom",
            [
                encode_def_id(policy_def)?,
                encode_def_id(remap)?,
                transform.map_or(Ok(Sexp::Nil), encode_def_id)?,
            ],
        ),
        Deferred { policy_type } => node("deferred", [num(policy_type.0)]),
    })
}
fn decode_policy(v: &Sexp) -> Result<ResolvedTensorEdgePolicyWire, HirArtifactError> {
    use ResolvedTensorEdgePolicyWire::*;
    let (tag, args) = index_tag(v)?;
    match (tag, args) {
        ("builtin", [p]) => Ok(Builtin(decode_builtin_tensor_edge_policy(p)?)),
        ("custom", [p, r, t]) => Ok(Custom {
            policy_def: decode_def_id(p)?,
            remap: decode_def_id(r)?,
            transform: if matches!(t, Sexp::Nil) {
                None
            } else {
                Some(decode_def_id(t)?)
            },
        }),
        ("deferred", [t]) => Ok(Deferred {
            policy_type: TypeId(index_number(t)?),
        }),
        _ => Err(invalid("invalid edge policy")),
    }
}
fn context(v: TensorShiftContextWire) -> Sexp {
    node(
        "context",
        [num(v.source_shape.0), num(v.shift_expression.0)],
    )
}
fn decode_context(v: &Sexp) -> Result<TensorShiftContextWire, HirArtifactError> {
    let a = children(v, "context", 2)?;
    Ok(TensorShiftContextWire {
        source_shape: IndexId(index_number(&a[0])?),
        shift_expression: HirId(index_number(&a[1])?),
    })
}
fn rank(n: usize) -> Result<Sexp, HirArtifactError> {
    Ok(encode_u64(
        u64::try_from(n).map_err(|_| invalid("rank overflow"))?,
    ))
}
fn decode_rank(v: &Sexp) -> Result<usize, HirArtifactError> {
    usize::try_from(decode_u64(v)?).map_err(|_| invalid("rank overflow"))
}
fn requirement(r: &TensorEdgePolicyRequirementWire) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "requirement",
        [num(r.policy_type.0), num(r.element_type.0), rank(r.rank)?],
    ))
}

pub(super) fn function_requirements(
    row: &TensorEdgePolicyFunctionRequirementsWire,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "function",
        [
            encode_def_id(row.function)?,
            node(
                "requirements",
                row.requirements
                    .iter()
                    .map(requirement)
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ],
    ))
}

pub(super) fn read_function_requirements(
    value: &Sexp,
) -> Result<TensorEdgePolicyFunctionRequirementsWire, HirArtifactError> {
    let a = children(value, "function", 2)?;
    Ok(TensorEdgePolicyFunctionRequirementsWire {
        function: decode_def_id(&a[0])?,
        requirements: rows(&a[1], "requirements")?
            .iter()
            .map(|r| {
                let a = children(r, "requirement", 3)?;
                Ok(TensorEdgePolicyRequirementWire {
                    policy_type: TypeId(index_number(&a[0])?),
                    element_type: TypeId(index_number(&a[1])?),
                    rank: decode_rank(&a[2])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
    })
}

/// Encode edge facts in canonical key order, retaining declaration-order discriminants.
///
/// # Errors
/// Rejects invalid definition identities and ranks outside the wire range.
pub fn encode_tensor_edge_policies(
    v: &TensorEdgePolicyTableWire,
) -> Result<Sexp, HirArtifactError> {
    let mut calls = v.calls.clone();
    calls.sort_by_key(|r| r.call.0);
    let mut shifted = v.shifted_expressions.clone();
    shifted.sort_by_key(|r| r.0);
    let mut views = v.shifted_view_expressions.clone();
    views.sort_by_key(|r| r.0.0);
    let mut bindings = v.shifted_bindings.clone();
    bindings.sort_by_key(|r| r.0);
    let mut binding_views = v.shifted_view_bindings.clone();
    binding_views.sort_by_key(|r| r.0.0);
    let mut contexts = v.limes_contexts.clone();
    contexts.sort_by_key(|r| r.0.0);
    let mut functions = v.function_requirements.clone();
    functions.sort_by_key(|r| r.function.0);
    let mut providers = v.provider_impls.clone();
    providers.sort_by_key(|r| (r.policy_type.0, r.element_type.0, r.rank));
    let mut order = v.ordo_order.clone();
    order.sort_by_key(|r| r.lhs.0);
    let mut routes = v.word_routes.clone();
    routes.sort_by_key(|r| r.site.0);
    Ok(node(
        "tensor-edge-policies",
        [
            node(
                "calls",
                calls
                    .iter()
                    .map(|r| Ok(node("call", [num(r.call.0), policy(r.policy)?])))
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node("shifted-expressions", shifted.iter().map(|r| num(r.0))),
            node(
                "shifted-view-expressions",
                views
                    .iter()
                    .map(|(id, c)| node("view", [num(id.0), context(*c)])),
            ),
            node(
                "shifted-bindings",
                bindings
                    .iter()
                    .map(|id| encode_def_id(*id))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            node(
                "shifted-view-bindings",
                binding_views
                    .iter()
                    .map(|(id, c)| Ok(node("view", [encode_def_id(*id)?, context(*c)])))
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "checked-call-contexts",
                contexts
                    .iter()
                    .map(|(id, c)| node("context-at", [num(id.0), context(*c)])),
            ),
            node(
                "function-requirements",
                functions
                    .iter()
                    .map(|r| {
                        let mut req = r.requirements.clone();
                        req.sort_by_key(|r| (r.policy_type.0, r.element_type.0, r.rank));
                        Ok(node(
                            "function",
                            [
                                encode_def_id(r.function)?,
                                node(
                                    "requirements",
                                    req.iter().map(requirement).collect::<Result<Vec<_>, _>>()?,
                                ),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "provider-impls",
                providers
                    .iter()
                    .map(|r| {
                        Ok(node(
                            "provider",
                            [
                                num(r.policy_type.0),
                                num(r.element_type.0),
                                rank(r.rank)?,
                                policy(r.policy)?,
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "ordering-comparisons",
                order
                    .iter()
                    .map(|r| {
                        Ok(node(
                            "comparison",
                            [
                                num(r.lhs.0),
                                node(
                                    "variants",
                                    r.rows
                                        .iter()
                                        .map(|(id, n)| {
                                            Ok(node(
                                                "variant",
                                                [encode_def_id(*id)?, encode_i128(i128::from(*n))],
                                            ))
                                        })
                                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                                ),
                            ],
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            ),
            node(
                "word-routes",
                routes.iter().map(|r| {
                    node(
                        "route",
                        [
                            num(r.site.0),
                            Sexp::Symbol(
                                match r.route.policy {
                                    WordDivisionPolicy::Modular => "modular",
                                }
                                .into(),
                            ),
                            encode_numeric_width(r.route.width),
                        ],
                    )
                }),
            ),
        ],
    ))
}

/// Decode edge facts; artifact validation checks referenced arenas and catalog invariants.
///
/// # Errors
/// Rejects malformed nodes, invalid definition identities and out-of-range numbers.
pub fn decode_tensor_edge_policies(
    v: &Sexp,
) -> Result<TensorEdgePolicyTableWire, HirArtifactError> {
    let a = children(v, "tensor-edge-policies", 10)?;
    Ok(TensorEdgePolicyTableWire {
        calls: rows(&a[0], "calls")?
            .iter()
            .map(|r| {
                let a = children(r, "call", 2)?;
                Ok(TensorEdgePolicyCallWire {
                    call: HirId(index_number(&a[0])?),
                    policy: decode_policy(&a[1])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        shifted_expressions: rows(&a[1], "shifted-expressions")?
            .iter()
            .map(|r| Ok(HirId(index_number(r)?)))
            .collect::<Result<_, HirArtifactError>>()?,
        shifted_view_expressions: rows(&a[2], "shifted-view-expressions")?
            .iter()
            .map(|r| {
                let a = children(r, "view", 2)?;
                Ok((HirId(index_number(&a[0])?), decode_context(&a[1])?))
            })
            .collect::<Result<_, HirArtifactError>>()?,
        shifted_bindings: rows(&a[3], "shifted-bindings")?
            .iter()
            .map(decode_def_id)
            .collect::<Result<_, _>>()?,
        shifted_view_bindings: rows(&a[4], "shifted-view-bindings")?
            .iter()
            .map(|r| {
                let a = children(r, "view", 2)?;
                Ok((decode_def_id(&a[0])?, decode_context(&a[1])?))
            })
            .collect::<Result<_, HirArtifactError>>()?,
        limes_contexts: rows(&a[5], "checked-call-contexts")?
            .iter()
            .map(|r| {
                let a = children(r, "context-at", 2)?;
                Ok((HirId(index_number(&a[0])?), decode_context(&a[1])?))
            })
            .collect::<Result<_, HirArtifactError>>()?,
        function_requirements: rows(&a[6], "function-requirements")?
            .iter()
            .map(read_function_requirements)
            .collect::<Result<_, _>>()?,
        provider_impls: rows(&a[7], "provider-impls")?
            .iter()
            .map(|r| {
                let a = children(r, "provider", 4)?;
                Ok(TensorEdgePolicyProviderImplWire {
                    policy_type: TypeId(index_number(&a[0])?),
                    element_type: TypeId(index_number(&a[1])?),
                    rank: decode_rank(&a[2])?,
                    policy: decode_policy(&a[3])?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        ordo_order: rows(&a[8], "ordering-comparisons")?
            .iter()
            .map(|r| {
                let a = children(r, "comparison", 2)?;
                Ok(OrdoOrderComparisonWire {
                    lhs: HirId(index_number(&a[0])?),
                    rows: rows(&a[1], "variants")?
                        .iter()
                        .map(|r| {
                            let a = children(r, "variant", 2)?;
                            Ok((
                                decode_def_id(&a[0])?,
                                i64::try_from(decode_i128(&a[1])?)
                                    .map_err(|_| invalid("discriminant overflow"))?,
                            ))
                        })
                        .collect::<Result<_, HirArtifactError>>()?,
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
        word_routes: rows(&a[9], "word-routes")?
            .iter()
            .map(|r| {
                let a = children(r, "route", 3)?;
                let policy = match &a[1] {
                    Sexp::Symbol(s) if s == "modular" => WordDivisionPolicy::Modular,
                    _ => return Err(invalid("invalid word division policy")),
                };
                Ok(WordRouteWire {
                    site: HirId(index_number(&a[0])?),
                    route: WordRouteFact {
                        policy,
                        width: decode_numeric_width(&a[2])?,
                    },
                })
            })
            .collect::<Result<_, HirArtifactError>>()?,
    })
}
