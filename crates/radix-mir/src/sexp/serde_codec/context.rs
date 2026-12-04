use super::CodecError;
use radix_types::{IndexExpr, Type, TypeTable};

// Consumers of validated MIR recursively evaluate index terms and peel type wrappers.
// Check these graphs before entering the validator, which assumes both terminate.
pub(super) fn check_arena(
    types: &TypeTable,
    bounds: super::ReferenceBounds,
) -> Result<(), CodecError> {
    let snapshot = types.snapshot();
    let wrappers = snapshot
        .types()
        .iter()
        .map(|ty| match ty {
            Type::Alias(_, id) | Type::Ref(_, id) | Type::Applied(id, _) => vec![id.0 as usize],
            _ => Vec::new(),
        })
        .collect::<Vec<_>>();
    check_graph(&wrappers, "type wrapper")?;
    let indices = snapshot
        .indices()
        .iter()
        .map(|expr| match expr {
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => vec![base.0 as usize],
            IndexExpr::Divide { numerator, .. } => vec![numerator.0 as usize],
            IndexExpr::Tuple(items) => items.iter().map(|id| id.0 as usize).collect(),
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                vec![lhs.0 as usize, rhs.0 as usize]
            }
            _ => Vec::new(),
        })
        .collect::<Vec<_>>();
    check_graph(&indices, "index")?;
    // Wrapper and index checks above preserve their specific cycle diagnostics.
    // The snapshot validator also checks references inside every other type form.
    TypeTable::from_snapshot(snapshot.clone()).map_err(|message| CodecError { message })?;
    // Walk the serialized snapshot with the same bounds as the program, including
    // symbols nested in type and index expressions when an interner is supplied.
    let _: radix_types::TypeTableSnapshot = serde::Deserialize::deserialize(super::Deserializer {
        value: super::to_sexp(&snapshot)?,
        bounds: Some(bounds),
        dynamic_integer: None,
        root_struct: None,
        path: Vec::new(),
    })?;
    Ok(())
}

fn check_graph(edges: &[Vec<usize>], kind: &str) -> Result<(), CodecError> {
    // Iterative DFS avoids making hostile arena depth a call-stack limit.
    let mut state = vec![0_u8; edges.len()];
    for root in 0..edges.len() {
        if state[root] != 0 {
            continue;
        }
        state[root] = 1;
        let mut stack = vec![(root, 0)];
        while let Some((node, next)) = stack.last_mut() {
            if *next == edges[*node].len() {
                state[*node] = 2;
                stack.pop();
                continue;
            }
            let target = edges[*node][*next];
            *next += 1;
            if target >= edges.len() {
                return Err(CodecError {
                    message: format!(
                        "{kind} ID {target} out of range ({kind} count {})",
                        edges.len()
                    ),
                });
            }
            match state[target] {
                0 => {
                    state[target] = 1;
                    stack.push((target, 0));
                }
                1 => {
                    return Err(CodecError {
                        message: format!("cyclic {kind} references"),
                    });
                }
                _ => {}
            }
        }
    }
    Ok(())
}

// Metadata is supplied separately by the caller today, but it is just as capable
// of carrying dangling IDs as the decoded program. Check it before validation
// follows schemas or closure captures into the arena.
pub(super) fn check_metadata(
    context: &crate::MirValidationContext<'_>,
    bounds: super::ReferenceBounds,
) -> Result<(), CodecError> {
    fn check<T: serde::Serialize + serde::de::DeserializeOwned>(
        value: &T,
        bounds: super::ReferenceBounds,
    ) -> Result<(), CodecError> {
        let _: T = serde::Deserialize::deserialize(super::Deserializer {
            value: super::to_sexp(value)?,
            bounds: Some(bounds),
            dynamic_integer: None,
            root_struct: None,
            path: Vec::new(),
        })?;
        Ok(())
    }
    check(&context.struct_fields, bounds)?;
    check(&context.variant_fields, bounds)?;
    check(&context.closure_environments, bounds)?;
    check(&context.struct_field_order, bounds)?;
    check(&context.variant_field_order, bounds)?;
    check(&context.struct_type_params, bounds)?;
    check(&context.enum_type_params, bounds)?;
    check(&context.optional_struct_fields, bounds)?;
    check(&context.nullable_struct_fields, bounds)?;
    check(&context.mutable_struct_fields, bounds)?;
    check(&context.json_struct_field_keys, bounds)?;
    for id in context.scalar_value_domains.keys() {
        check(id, bounds)?;
    }
    for signature in context.functions.values() {
        for param in &signature.params {
            check(&param.ty, bounds)?;
        }
        check(&signature.return_ty, bounds)?;
        check(&signature.error_ty, bounds)?;
    }
    Ok(())
}
