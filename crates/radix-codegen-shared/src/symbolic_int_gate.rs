//! Detection of symbolic integer widths reachable from explicit type roots.
//!
//! This helper does not discover roots in HIR or perform target admission.

use radix_types::{AppliedArg, SemanticGenericParamDefault, Type, TypeId, TypeTable};
use std::collections::HashSet;

/// Find a symbolic integer inside the supplied type graph, including nested types.
///
/// Roots and all reachable type IDs must belong to `types`. Nominal declaration
/// bodies are not stored in the type arena and must be supplied separately.
///
/// # Panics
///
/// Panics if a reachable type ID is not in `types`.
pub fn symbolic_int_in_types(
    types: &TypeTable,
    roots: impl IntoIterator<Item = TypeId>,
) -> Option<&'static str> {
    let mut seen = HashSet::new();
    let mut pending: Vec<_> = roots.into_iter().collect();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match types.get(id) {
            Type::SymbolicSigned { .. } => return Some("signed[W]"),
            Type::SymbolicUnsigned { .. } => return Some("unsigned[W]"),
            Type::Array(t)
            | Type::Queue(t)
            | Type::Stack(t)
            | Type::Set(t)
            | Type::Promise(t)
            | Type::Cursor(t)
            | Type::Atomic(t)
            | Type::Complex(t)
            | Type::Range(t, _)
            | Type::Option(t)
            | Type::Ref(_, t)
            | Type::Alias(_, t)
            | Type::BoundedArray { element: t, .. }
            | Type::RangedArray { element: t, .. }
            | Type::BoundedQueue { element: t, .. }
            | Type::BoundedStack { element: t, .. }
            | Type::Tensor(t, _)
            | Type::Vector(t, _)
            | Type::Matrix(t, _)
            | Type::Sparse(t, _) => pending.push(*t),
            Type::Map(a, b)
            | Type::Ledger(a, b)
            | Type::PromiseFailable(a, b)
            | Type::AsyncCursor(a, b) => pending.extend([*a, *b]),
            Type::Record(fields) => pending.extend(fields.values().copied()),
            Type::Func(sig) => {
                pending.push(sig.ret);
                pending.extend(sig.err);
                pending.extend(sig.params.iter().map(|p| p.ty));
                pending.extend(sig.type_params.iter().filter_map(|p| match &p.default {
                    Some(SemanticGenericParamDefault::Type(t)) => Some(*t),
                    _ => None,
                }));
            }
            Type::Applied(base, args) => {
                pending.push(*base);
                pending.extend(args.iter().filter_map(|arg| match arg {
                    AppliedArg::Type(t) => Some(*t),
                    _ => None,
                }));
            }
            Type::Union(members) | Type::Intersection(members) | Type::Tuple(members) => {
                pending.extend(members.iter().copied())
            }
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::Words { .. }
            | Type::Pages { .. }
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SymbolicFloat { .. }
            | Type::SizedInstant(_)
            | Type::Struct(_)
            | Type::Enum(_)
            | Type::Interface(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Error => {}
        }
    }
    None
}

#[cfg(test)]
#[path = "symbolic_int_gate_test.rs"]
mod tests;
