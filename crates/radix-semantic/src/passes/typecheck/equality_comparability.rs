//! Structural equality field screening.

#[allow(clippy::wildcard_imports)]
use super::*;

#[allow(dead_code)] // The comparison gate is added separately.
impl TypeChecker<'_> {
    /// Report whether a known non-comparable type is reachable, and its field name
    /// when it has one. Cycles, unresolved and unknown forms are admitted.
    ///
    /// This is not an admission decision: applied arguments are not substituted
    /// into fields, and variant order is currently definition-id order rather
    /// than declaration order. No comparison operator calls this walk yet.
    pub(super) fn equality_non_comparable_field(&self, ty: TypeId) -> (bool, Option<Symbol>) {
        self.equality_field_walk(ty, &mut FxHashSet::default())
    }

    // The boolean records refusal even when a non-nominal component has no name.
    fn equality_field_walk(
        &self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> (bool, Option<Symbol>) {
        if !seen.insert(ty) {
            return (false, None);
        }
        let walk = |ty, seen: &mut FxHashSet<TypeId>| self.equality_field_walk(ty, seen);
        match self.types.get(ty) {
            Type::Primitive(
                Primitive::Value | Primitive::Json | Primitive::Regex | Primitive::Match,
            )
            | Type::Set(_)
            | Type::Tensor(_, _)
            | Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::Sparse(_, _)
            | Type::Atomic(_)
            | Type::Cursor(_)
            | Type::AsyncCursor(_, _)
            | Type::Promise(_)
            | Type::PromiseFailable(_, _)
            | Type::Func(_)
            | Type::Interface(_) => (true, None),
            Type::Option(t)
            | Type::Ref(_, t)
            | Type::Alias(_, t)
            | Type::Array(t)
            | Type::Queue(t)
            | Type::Stack(t)
            | Type::Range(t, _)
            | Type::Complex(t)
            | Type::BoundedArray { element: t, .. }
            | Type::RangedArray { element: t, .. }
            | Type::BoundedQueue { element: t, .. }
            | Type::BoundedStack { element: t, .. } => walk(*t, seen),
            Type::Map(k, v) | Type::Ledger(k, v) => {
                let first = walk(*k, seen);
                if first.0 { first } else { walk(*v, seen) }
            }
            Type::Tuple(parts) | Type::Union(parts) => parts
                .iter()
                .map(|t| walk(*t, seen))
                .find(|r| r.0)
                .unwrap_or((false, None)),
            Type::Struct(def) => {
                if let (Some(info), Some(order)) =
                    (self.structs.get(def), self.struct_field_order.get(def))
                {
                    for name in order {
                        if let Some(field) = info.fields.get(name) {
                            let (bad, nested) = walk(field.ty, seen);
                            if bad {
                                return (true, nested.or(Some(*name)));
                            }
                        }
                    }
                }
                (false, None)
            }
            Type::Enum(def) => {
                let mut variants: Vec<_> = self
                    .variant_parent
                    .iter()
                    .filter_map(|(v, p)| (p == def).then_some(*v))
                    .collect();
                variants.sort_by_key(|v| v.0);
                for variant in variants {
                    if let (Some(fields), Some(names)) = (
                        self.variant_fields.get(&variant),
                        self.variant_field_names.get(&variant),
                    ) {
                        for (field, name) in fields.iter().zip(names) {
                            let (bad, nested) = walk(*field, seen);
                            if bad {
                                return (true, nested.or(Some(*name)));
                            }
                        }
                    }
                }
                (false, None)
            }
            Type::Applied(base, args) => {
                let result = walk(*base, seen);
                if result.0 {
                    return result;
                }
                for arg in args {
                    if let radix_types::AppliedArg::Type(t) = arg {
                        let result = walk(*t, seen);
                        if result.0 {
                            return result;
                        }
                    }
                }
                (false, None)
            }
            // These forms were previously admitted by the fallback. Keep that
            // behavior explicit until the comparison gate can resolve them.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::Record(_)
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
            | Type::SizedInstant(_)
            | Type::Param(_)
            | Type::Infer(_)
            | Type::InferUnion(_)
            | Type::MarkerHole { .. }
            | Type::Intersection(_)
            | Type::Error
            | Type::SymbolicFloat { .. } => (false, None),
        }
    }
}
