use super::CodecError;
use radix_types::{IndexExpr, Type, TypeTable};

// Consumers of validated MIR recursively evaluate index terms and peel type wrappers.
// Check these graphs before entering the validator, which assumes both terminate.
pub(super) fn check_arena(types: &TypeTable) -> Result<(), CodecError> {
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
    check_graph(&indices, "index")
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
