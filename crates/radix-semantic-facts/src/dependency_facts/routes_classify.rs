//! Route expression classification, operand role extraction, and built-in normalization.
//!
//! Only `HirExpressionKind::Route` nodes enter this classifier; ordinary string
//! literals that happen to look like routes are never inspected here.

use super::routes::{
    RouteEvidence, RouteEvidenceKind, RouteIdentity, RouteOperandEvidence, RouteOperandRole,
    RouteOperandValue, StaticHandlerOp,
};
use super::types::IncompleteEvidenceReason;
use crate::passes::routes::{ad_route_is_reserved, ad_route_shape_is_valid, route_is_scoped};
use radix_hir::{
    HirArrayElement, HirExpression, HirExpressionKind, HirId, HirLiteral, HirPresentation,
};
use radix_lexer::{Interner, Symbol};

/// Output of classifying one `HirExpressionKind::Route` node.
pub struct RouteClassification {
    pub evidence: Vec<RouteEvidence>,
    pub incomplete_reason: Option<IncompleteEvidenceReason>,
}

/// Classify a `HirExpressionKind::Route` node without touching ordinary string literals.
pub fn classify_route_expr(
    expr_id: HirId,
    route_sym: Symbol,
    opener: Option<&HirExpression>,
    interner: &Interner,
    presentation: Option<&HirPresentation>,
) -> RouteClassification {
    let expanded = interner.resolve(route_sym);
    let authored = presentation
        .and_then(|pres| {
            pres.exprs
                .route_texts()
                .find(|rt| rt.expr == expr_id)
                .map(|rt| rt.text)
        })
        .map_or(expanded, |sym| interner.resolve(sym));
    let route = RouteIdentity::from_spellings(authored, expanded);

    if !ad_route_shape_is_valid(expanded) {
        return unresolved(route, "invalid_route_shape");
    }
    if let Some(op) = static_handler_op(&route.canonical) {
        return classify_static_lookup(route, op, opener, interner);
    }
    if let Some(dest_slots) = transport_destination_slots(&route.canonical) {
        return classify_transport_op(route, dest_slots, opener, interner);
    }
    if is_builtin_route(&route.canonical) {
        return classify_with_generic_opener(
            route,
            RouteEvidenceKind::BuiltinOperation,
            opener,
            interner,
        );
    }
    if route_is_scoped(&route.canonical) {
        return classify_with_generic_opener(
            route,
            RouteEvidenceKind::ScopedExternalDestination,
            opener,
            interner,
        );
    }
    unresolved(route, "unclassified_route")
}

fn unresolved(route: RouteIdentity, reason: &str) -> RouteClassification {
    RouteClassification {
        evidence: vec![RouteEvidence {
            route,
            kind: RouteEvidenceKind::Unresolved {
                reason: reason.to_owned(),
            },
            operands: Vec::new(),
        }],
        incomplete_reason: Some(IncompleteEvidenceReason::DynamicRoute),
    }
}

fn finish_with_optional_unresolved(
    route: RouteIdentity,
    kind: RouteEvidenceKind,
    operands: Vec<RouteOperandEvidence>,
    extra_unresolved: Option<String>,
) -> RouteClassification {
    let mut evidence = vec![RouteEvidence {
        route: route.clone(),
        kind,
        operands,
    }];
    let incomplete_reason = if let Some(reason) = extra_unresolved {
        evidence.push(RouteEvidence {
            route,
            kind: RouteEvidenceKind::Unresolved { reason },
            operands: Vec::new(),
        });
        Some(IncompleteEvidenceReason::UnresolvedRouteOperand)
    } else {
        None
    };
    RouteClassification {
        evidence,
        incomplete_reason,
    }
}

fn classify_with_generic_opener(
    route: RouteIdentity,
    kind: RouteEvidenceKind,
    opener: Option<&HirExpression>,
    interner: &Interner,
) -> RouteClassification {
    let (operands, unsupported) = classify_generic_opener(opener, interner);
    finish_with_optional_unresolved(route, kind, operands, unsupported)
}

fn classify_static_lookup(
    route: RouteIdentity,
    op: StaticHandlerOp,
    opener: Option<&HirExpression>,
    interner: &Interner,
) -> RouteClassification {
    let mut operands = Vec::new();
    let mut extra_unresolved = None;

    match opener.map(unwrap_transparent_expr) {
        None => {
            operands.push(RouteOperandEvidence {
                index: 0,
                role: RouteOperandRole::LocalHandlerTarget,
                value: RouteOperandValue::Missing,
            });
            extra_unresolved = Some("missing_static_handler_target".to_owned());
        }
        Some(expr) => match &expr.kind {
            HirExpressionKind::Array(elems) => {
                if elems.is_empty() {
                    operands.push(RouteOperandEvidence {
                        index: 0,
                        role: RouteOperandRole::LocalHandlerTarget,
                        value: RouteOperandValue::Missing,
                    });
                    extra_unresolved = Some("missing_static_handler_target".to_owned());
                }
                for (idx, elem) in elems.iter().enumerate() {
                    let role = if idx == 0 {
                        RouteOperandRole::LocalHandlerTarget
                    } else {
                        RouteOperandRole::OpenerPayload
                    };
                    let (value, reason) = classify_array_element(elem, interner);
                    operands.push(RouteOperandEvidence {
                        index: crate::ordinal_u32(idx),
                        role,
                        value,
                    });
                    if let Some(reason) = reason {
                        extra_unresolved.get_or_insert(reason);
                    }
                }
            }
            HirExpressionKind::Error => {
                operands.push(RouteOperandEvidence {
                    index: 0,
                    role: RouteOperandRole::LocalHandlerTarget,
                    value: RouteOperandValue::Dynamic,
                });
                extra_unresolved = Some("error_operand".to_owned());
            }
            _ => {
                operands.push(RouteOperandEvidence {
                    index: 0,
                    role: RouteOperandRole::LocalHandlerTarget,
                    value: operand_value_from_expr(expr, interner),
                });
            }
        },
    }

    let dynamic_target = operands.iter().any(|operand| {
        operand.role == RouteOperandRole::LocalHandlerTarget
            && !matches!(operand.value, RouteOperandValue::LiteralString(_))
    });
    finish_with_optional_unresolved(
        route,
        RouteEvidenceKind::StaticHandlerLookup { op, dynamic_target },
        operands,
        extra_unresolved,
    )
}

fn classify_transport_op(
    route: RouteIdentity,
    dest_slots: &[usize],
    opener: Option<&HirExpression>,
    interner: &Interner,
) -> RouteClassification {
    let mut operands = Vec::new();
    let mut extra_unresolved = None;

    match opener.map(unwrap_transparent_expr) {
        Some(expr) => match &expr.kind {
            HirExpressionKind::Array(elems) => {
                for (idx, elem) in elems.iter().enumerate() {
                    let role = if dest_slots.contains(&idx) {
                        RouteOperandRole::TransportDestinationPayload
                    } else {
                        RouteOperandRole::OpenerPayload
                    };
                    let (value, reason) = classify_array_element(elem, interner);
                    operands.push(RouteOperandEvidence {
                        index: crate::ordinal_u32(idx),
                        role,
                        value,
                    });
                    if let Some(reason) = reason {
                        extra_unresolved.get_or_insert(reason);
                    }
                }
                for &slot in dest_slots {
                    if slot >= elems.len() {
                        operands.push(RouteOperandEvidence {
                            index: crate::ordinal_u32(slot),
                            role: RouteOperandRole::TransportDestinationPayload,
                            value: RouteOperandValue::Missing,
                        });
                        extra_unresolved
                            .get_or_insert_with(|| "missing_transport_destination".to_owned());
                    }
                }
            }
            HirExpressionKind::Error => {
                for &slot in dest_slots {
                    operands.push(RouteOperandEvidence {
                        index: crate::ordinal_u32(slot),
                        role: RouteOperandRole::TransportDestinationPayload,
                        value: RouteOperandValue::Dynamic,
                    });
                }
                extra_unresolved = Some("error_operand".to_owned());
            }
            _ => {
                for &slot in dest_slots {
                    operands.push(RouteOperandEvidence {
                        index: crate::ordinal_u32(slot),
                        role: RouteOperandRole::TransportDestinationPayload,
                        value: RouteOperandValue::Dynamic,
                    });
                }
                extra_unresolved = Some("non_array_transport_opener".to_owned());
            }
        },
        None => {
            for &slot in dest_slots {
                operands.push(RouteOperandEvidence {
                    index: crate::ordinal_u32(slot),
                    role: RouteOperandRole::TransportDestinationPayload,
                    value: RouteOperandValue::Missing,
                });
            }
            extra_unresolved = Some("missing_transport_destination".to_owned());
        }
    }

    finish_with_optional_unresolved(
        route,
        RouteEvidenceKind::BuiltinOperation,
        operands,
        extra_unresolved,
    )
}

fn classify_generic_opener(
    opener: Option<&HirExpression>,
    interner: &Interner,
) -> (Vec<RouteOperandEvidence>, Option<String>) {
    let Some(expr) = opener.map(unwrap_transparent_expr) else {
        return (Vec::new(), None);
    };
    if matches!(expr.kind, HirExpressionKind::Error) {
        return (
            vec![RouteOperandEvidence {
                index: 0,
                role: RouteOperandRole::OpenerPayload,
                value: RouteOperandValue::Dynamic,
            }],
            Some("error_operand".to_owned()),
        );
    }
    if let HirExpressionKind::Array(elems) = &expr.kind {
        let mut operands = Vec::with_capacity(elems.len());
        let mut unsupported = None;
        for (idx, elem) in elems.iter().enumerate() {
            let (value, reason) = classify_array_element(elem, interner);
            operands.push(RouteOperandEvidence {
                index: crate::ordinal_u32(idx),
                role: RouteOperandRole::OpenerPayload,
                value,
            });
            if let Some(reason) = reason {
                unsupported.get_or_insert(reason);
            }
        }
        return (operands, unsupported);
    }
    (
        vec![RouteOperandEvidence {
            index: 0,
            role: RouteOperandRole::OpenerPayload,
            value: operand_value_from_expr(expr, interner),
        }],
        None,
    )
}

fn classify_array_element(
    elem: &HirArrayElement,
    interner: &Interner,
) -> (RouteOperandValue, Option<String>) {
    match elem {
        HirArrayElement::Expr(expr) => {
            let inner = unwrap_transparent_expr(expr);
            if matches!(inner.kind, HirExpressionKind::Error) {
                (RouteOperandValue::Dynamic, Some("error_operand".to_owned()))
            } else {
                (operand_value_from_expr(inner, interner), None)
            }
        }
        HirArrayElement::Spread(_) => (
            RouteOperandValue::Dynamic,
            Some("spread_operand".to_owned()),
        ),
        HirArrayElement::Infer(_) => (RouteOperandValue::Dynamic, Some("infer_operand".to_owned())),
    }
}

fn operand_value_from_expr(expr: &HirExpression, interner: &Interner) -> RouteOperandValue {
    match &unwrap_transparent_expr(expr).kind {
        HirExpressionKind::Literal(HirLiteral::String(sym)) => {
            RouteOperandValue::LiteralString(interner.resolve(*sym).to_owned())
        }
        _ => RouteOperandValue::Dynamic,
    }
}

fn unwrap_transparent_expr(mut expr: &HirExpression) -> &HirExpression {
    loop {
        match &expr.kind {
            HirExpressionKind::Conversion {
                source,
                route,
                recovery,
                ..
            } if recovery.is_none() && route.is_none() => expr = source,
            HirExpressionKind::Widen { operand, .. } => expr = operand,
            HirExpressionKind::Ref(_, inner) | HirExpressionKind::Deref(inner) => expr = inner,
            _ => return expr,
        }
    }
}

fn static_handler_op(canonical: &str) -> Option<StaticHandlerOp> {
    match canonical {
        "runtime:invoke_static_route" => Some(StaticHandlerOp::Invoke),
        "runtime:has_static_route" => Some(StaticHandlerOp::Has),
        _ => None,
    }
}

pub fn transport_destination_slots(canonical: &str) -> Option<&'static [usize]> {
    match canonical {
        "faber:channel/call" | "faber:channel/open" => Some(&[0, 1]),
        "faber:mesh/call_async" => Some(&[2]),
        "faber:mesh/call_named" => Some(&[3]),
        "faber:mesh/open_named" => Some(&[2]),
        _ => None,
    }
}

fn is_builtin_route(canonical: &str) -> bool {
    ad_route_is_reserved(canonical)
        || radix_target::Leaf::from_route(canonical).is_some()
        || canonical.split([':', '/']).next().is_some_and(|prefix| {
            matches!(prefix, "db" | "file_reader" | "seratura" | "package_fs")
        })
}

pub fn legacy_leaf_family(route: &str) -> Option<String> {
    let prefix = if let Some(rest) = route.strip_prefix("faber:") {
        rest.split('/').next()?
    } else {
        route.split([':', '/']).next()?
    };
    match prefix {
        "file_reader" | "seratura" | "package_fs" => Some("fs".to_owned()),
        _ => None,
    }
}

pub fn normalize_builtin_route(route: &str) -> Option<String> {
    match route {
        "runtime:echo" | "faber:echo" => return Some("faber:echo".to_owned()),
        "processus:exi" | "faber:exit" => return Some("faber:exit".to_owned()),
        _ => {}
    }
    if let Some(rest) = route.strip_prefix("faber:") {
        if let Some((family, op)) = rest.split_once('/')
            && !op.is_empty()
        {
            if family == "stdio" {
                return Some(format!("faber:console/{op}"));
            }
            return Some(route.to_owned());
        }
        return Some(route.to_owned());
    }
    let (prefix, op) = route.split_once([':', '/'])?;
    if op.is_empty() {
        return None;
    }
    let canonical_family = match prefix {
        "consolum" => "console",
        "solum" => "fs",
        "package_fs" => "package_fs",
        "seratura" => "lock",
        "file_reader" => "file_reader",
        "db" => "db",
        "processus" => "process",
        "tempus" => "clock",
        "aleator" => "entropy",
        "caelum" => "tcp",
        "http" => "http",
        "websocket" => "websocket",
        "machina" => "machine",
        "channel" => "channel",
        "mesh" => "mesh",
        _ => return None,
    };
    Some(format!("faber:{canonical_family}/{op}"))
}

#[cfg(test)]
#[path = "routes_classify_test.rs"]
mod tests;
