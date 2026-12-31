//! Structural equality field screening.

#[allow(clippy::wildcard_imports)]
use super::*;

impl TypeChecker<'_> {
    /// Report whether a known non-comparable type is reachable, and its field name
    /// when it has one. Cycles, unresolved and unknown forms are admitted; an
    /// exhausted walk budget fails closed as non-comparable.
    ///
    /// Variants are visited in definition-id order rather than declaration order.
    pub(super) fn equality_non_comparable_field(&mut self, ty: TypeId) -> (bool, Option<Symbol>) {
        self.equality_field_walk(ty, &mut FxHashSet::default())
    }

    // The boolean records refusal even when a non-nominal component has no name.
    fn equality_field_walk(
        &mut self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> (bool, Option<Symbol>) {
        let ty = self.resolve_inferred_type(ty);
        // A node already on the walk is a cycle and admits, and it is decided
        // even at the budget boundary: checking the budget first would reject
        // a recursive type revisited on a path that already holds 256 nodes or
        // 128 applications. Recursive applications can grow their witnesses
        // indefinitely, so keep a separate overall bound as a stack guard,
        // without charging ordinary wrappers against the tighter application
        // budget. An exhausted budget leaves comparability undecided, so it
        // fails closed (reported non-comparable) instead of silently
        // admitting.
        if seen.contains(&ty) {
            return (false, None);
        }
        let budget_exhausted = seen.len() >= 256
            || (matches!(self.types.get(ty), Type::Applied(_, _))
                && seen
                    .iter()
                    .filter(|id| matches!(self.types.get(**id), Type::Applied(_, _)))
                    .count()
                    >= 128);
        if budget_exhausted {
            return (true, None);
        }
        seen.insert(ty);
        let result = self.equality_field_walk_inner(ty, seen);
        seen.remove(&ty);
        result
    }

    fn equality_field_walk_inner(
        &mut self,
        ty: TypeId,
        seen: &mut FxHashSet<TypeId>,
    ) -> (bool, Option<Symbol>) {
        match self.types.get(ty).clone() {
            Type::Rational
            | Type::Primitive(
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
            | Type::Interface(_)
            // A heap has no element order to compare: two heaps that yield the
            // same removals may hold different internal layouts, and no
            // target carrier implements heap equality.
            | Type::Heap { .. } => (true, None),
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
            | Type::BoundedStack { element: t, .. } => self.equality_field_walk(t, seen),
            Type::Map(k, v) | Type::Ledger(k, v) => {
                let first = self.equality_field_walk(k, seen);
                if first.0 {
                    first
                } else {
                    self.equality_field_walk(v, seen)
                }
            }
            Type::Tuple(parts) | Type::Union(parts) => parts
                .iter()
                .map(|t| self.equality_field_walk(*t, seen))
                .find(|r| r.0)
                .unwrap_or((false, None)),
            Type::Record(fields) => {
                let mut fields: Vec<_> = fields.into_iter().collect();
                fields.sort_by_key(|(name, _)| name.0);
                fields
                    .into_iter()
                    .find_map(|(name, ty)| {
                        let (bad, nested) = self.equality_field_walk(ty, seen);
                        bad.then_some((true, nested.or(Some(name))))
                    })
                    .unwrap_or((false, None))
            }
            Type::Struct(def) | Type::Enum(def) => self.equality_nominal_fields(def, None, seen),
            Type::Applied(base, args) => match self.types.get(base) {
                Type::Struct(def) | Type::Enum(def) => {
                    self.equality_nominal_fields(*def, Some(&args), seen)
                }
                _ => self.equality_field_walk(base, seen),
            },
            // These forms were previously admitted by the fallback. Keep that
            // behavior explicit until the comparison gate can resolve them.
            Type::Primitive(_)
            | Type::TensorEdgePolicy(_)
            | Type::BoundedString { .. }
            | Type::BoundedAscii { .. }
            | Type::BoundedBytes { .. }
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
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
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Space(_)
            | Type::Point(_)
            | Type::Field { .. } => (false, None),
        }
    }
    /// Inspect stored fields after substituting an applied nominal's witnesses.
    fn equality_nominal_fields(
        &mut self,
        def: DefId,
        args: Option<&[radix_types::AppliedArg]>,
        seen: &mut FxHashSet<TypeId>,
    ) -> (bool, Option<Symbol>) {
        let mut fields = Vec::new();
        if let (Some(info), Some(order)) = (
            self.nominals.structs.get(&def),
            self.nominals.struct_field_order.get(&def),
        ) {
            for name in order {
                if let Some(field) = info.fields.get(name)
                    && field.modifier != Some(radix_syntax::FieldModifier::Const)
                {
                    fields.push((field.ty, *name));
                }
            }
        } else {
            let mut variants: Vec<_> = self
                .variants
                .variant_parent
                .iter()
                .filter_map(|(variant, parent)| (*parent == def).then_some(*variant))
                .collect();
            variants.sort_by_key(|variant| variant.0);
            for variant in variants {
                if let (Some(types), Some(names)) = (
                    self.variants.variant_fields.get(&variant),
                    self.variants.variant_field_names.get(&variant),
                ) {
                    fields.extend(types.iter().copied().zip(names.iter().copied()));
                }
            }
        }
        let mut variables = FxHashMap::default();
        let mut shapes = FxHashMap::default();
        if let Some(args) = args {
            if let Some(params) = self.nominals.type_params_by_def.get(&def) {
                for (param, arg) in params.iter().zip(args) {
                    match arg {
                        radix_types::AppliedArg::Type(ty) => {
                            variables.insert(*param, *ty);
                        }
                        radix_types::AppliedArg::Size(size) => {
                            shapes.insert(*param, *size);
                        }
                        radix_types::AppliedArg::Policy(_) => {}
                    }
                }
            }
        }
        for (ty, name) in fields {
            let ty = if args.is_some() {
                self.substitute_type_params(ty, &mut variables, Some(&mut shapes))
            } else {
                ty
            };
            let (bad, nested) = self.equality_field_walk(ty, seen);
            if bad {
                return (true, nested.or(Some(name)));
            }
        }
        (false, None)
    }
}
