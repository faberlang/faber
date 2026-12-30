//! A deliberately small, structural totality proof for finite mapping closures.
//!
//! The proof admits no captures or calls. It accepts identity and constant
//! ordinal lookups in the exact codomain, and one conditional whose test reads
//! a Boolean input axis. Nested conditional results are not admitted.
//! All other operations fail closed. Handles must belong to `types`.

use radix_types::{Primitive, SpaceRef, Type, TypeTable};

use crate::{
    DefId, HirBlock, HirExpression, HirExpressionKind as E, HirLiteral, HirParam, HirParamMode,
    HirStatementKind, HirUnOp,
};

/// Resolve unspecialized mapping aliases without guessing about generic arguments.
pub fn mapping_operands(space: &SpaceRef, types: &TypeTable) -> Option<(SpaceRef, SpaceRef)> {
    let mut current = space;
    for _ in 0..128 {
        match current {
            SpaceRef::Mapping { domain, codomain } => {
                return Some(((**domain).clone(), (**codomain).clone()));
            }
            SpaceRef::Named(id) => {
                let spec = types.space_mapping(*id)?;
                if !spec.type_param_names.is_empty() {
                    return None;
                }
                if let Some(alias) = &spec.alias {
                    current = alias;
                } else {
                    return Some((spec.domain.clone(), spec.codomain.clone()));
                }
            }
            _ => return None,
        }
    }
    None
}

/// Prove a checked closure body total and contained in the declared codomain.
/// No external bindings, calls, loops, mutation, conversions or failure paths
/// are accepted. Exact member counts prove each literal lookup in bounds.
pub fn admits(
    params: &[HirParam],
    body: &HirExpression,
    domain: &SpaceRef,
    codomain: &SpaceRef,
    types: &TypeTable,
) -> bool {
    let [param] = params else {
        return false;
    };
    if param.mode != HirParamMode::Owned
        || param.optional
        || param.sponte
        || param.default.is_some()
    {
        return false;
    }
    if !matches!(types.get(param.ty), Type::Point(actual) if types.space_refs_equal(actual, domain))
    {
        return false;
    }
    result(body, param.def_id, domain, codomain, types, 0, true)
}

fn result(
    expr: &HirExpression,
    param: DefId,
    domain: &SpaceRef,
    codomain: &SpaceRef,
    types: &TypeTable,
    depth: usize,
    can_branch: bool,
) -> bool {
    if depth >= 128 {
        return false;
    }
    match &expr.kind {
        E::Path(id) => *id == param && types.space_ref_subset(domain, codomain) == Some(true),
        E::Index(object, index) => {
            let Some(Type::Space(space)) = object.ty.map(|ty| types.get(ty)) else {
                return false;
            };
            // A type annotation does not prove that evaluating a receiver is
            // effect-free. Only the declaration path itself is admitted.
            if !matches!(object.kind, E::Path(id) if id == *space) {
                return false;
            }
            let output = SpaceRef::Named(*space);
            if !types.space_refs_equal(&output, codomain) {
                return false;
            }
            let n = match index.kind {
                E::Literal(HirLiteral::Int(n)) => n,
                E::Literal(HirLiteral::IntText { value, .. }) => value,
                _ => return false,
            };
            let Some(Ok(metrics)) = types.space_domain_metrics(*space) else {
                return false;
            };
            metrics.cardinality.exact().is_some_and(|count| {
                count > &radix_types::space_count::SpaceCount::from(u128::from(n))
            })
        }
        E::Block(block) => {
            result_block(block, param, domain, codomain, types, depth + 1, can_branch)
        }
        E::If {
            cond,
            then_block,
            then_catch: None,
            else_block: Some(other),
        } if can_branch => {
            condition(cond, param, domain, types, depth + 1)
                && result_block(then_block, param, domain, codomain, types, depth + 1, false)
                && result_block(other, param, domain, codomain, types, depth + 1, false)
        }
        _ => false,
    }
}

fn result_block(
    block: &HirBlock,
    param: DefId,
    domain: &SpaceRef,
    codomain: &SpaceRef,
    types: &TypeTable,
    depth: usize,
    can_branch: bool,
) -> bool {
    if depth >= 128 || block.breakable.is_some() {
        return false;
    }
    match (block.statements.as_slice(), &block.expr) {
        ([], Some(expr)) => result(expr, param, domain, codomain, types, depth + 1, can_branch),
        ([stmt], None) => {
            matches!(&stmt.kind, HirStatementKind::Return(Some(expr)) if result(expr, param, domain, codomain, types, depth + 1, can_branch))
        }
        _ => false,
    }
}

fn condition(
    expr: &HirExpression,
    param: DefId,
    domain: &SpaceRef,
    types: &TypeTable,
    depth: usize,
) -> bool {
    if depth >= 128 {
        return false;
    }
    match &expr.kind {
        E::Literal(HirLiteral::Bool(_)) => true,
        E::Unary(HirUnOp::Not, inner) => condition(inner, param, domain, types, depth + 1),
        E::Field(base, name) if matches!(base.kind, E::Path(id) if id == param) => {
            let Ok(Some(spec)) = types.resolve_space_ref_domain_readonly(domain) else {
                return false;
            };
            spec.axes.iter().any(|axis| {
                axis.name == *name && matches!(types.get(axis.ty), Type::Primitive(Primitive::Bool))
            })
        }
        _ => false,
    }
}
