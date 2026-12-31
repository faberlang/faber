use super::CodecError;
use radix_types::{
    AppliedArg, IndexExpr, SemanticGenericParamDefault, Type, TypeParamConstraint, TypeTable,
};

// Consumers recursively evaluate index terms, peel wrappers and compare composite types.
// Check these graphs before entering the validator, which assumes they terminate.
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
    // Structural equality and assignability also recurse through composite types.
    // Nominal recursion goes through definition IDs, not cyclic arena edges.
    let type_edges = snapshot
        .types()
        .iter()
        .map(|ty| {
            let mut ids = Vec::new();
            let mut add = |id: radix_types::TypeId| ids.push(id.0 as usize);
            match ty {
                Type::Array(id)
                | Type::Queue(id)
                | Type::Stack(id)
                | Type::Set(id)
                | Type::Promise(id)
                | Type::Cursor(id)
                | Type::Atomic(id)
                | Type::Complex(id)
                | Type::Option(id)
                | Type::Ref(_, id)
                | Type::Alias(_, id)
                | Type::Range(id, _)
                | Type::Tensor(id, _)
                | Type::Vector(id, _)
                | Type::Matrix(id, _)
                | Type::Sparse(id, _) => add(*id),
                Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. }
                | Type::BoundedQueue { element, .. }
                | Type::BoundedStack { element, .. }
                | Type::Heap { element, .. } => add(*element),
                Type::Map(a, b)
                | Type::Ledger(a, b)
                | Type::PromiseFailable(a, b)
                | Type::AsyncCursor(a, b) => {
                    add(*a);
                    add(*b);
                }
                Type::Record(fields) => fields.values().copied().for_each(&mut add),
                Type::Tuple(items) | Type::Union(items) | Type::Intersection(items) => {
                    items.iter().copied().for_each(&mut add)
                }
                Type::Applied(base, args) => {
                    add(*base);
                    for arg in args {
                        if let AppliedArg::Type(id) = arg {
                            add(*id);
                        }
                    }
                }
                Type::Func(sig) => {
                    add(sig.ret);
                    if let Some(id) = sig.err {
                        add(id);
                    }
                    for param in &sig.params {
                        add(param.ty);
                    }
                    for param in &sig.type_params {
                        if let Some(SemanticGenericParamDefault::Type(id)) = &param.default {
                            add(*id);
                        }
                        match &param.constraint {
                            TypeParamConstraint::OneOf(items) => {
                                items.iter().copied().for_each(&mut add)
                            }
                            TypeParamConstraint::Implements(items) => {
                                for item in items {
                                    item.args.iter().copied().for_each(&mut add);
                                }
                            }
                            TypeParamConstraint::Any
                            | TypeParamConstraint::Float
                            | TypeParamConstraint::Signed
                            | TypeParamConstraint::Unsigned
                            | TypeParamConstraint::Bits
                            | TypeParamConstraint::Word
                            | TypeParamConstraint::Page
                            | TypeParamConstraint::Decimal => {}
                        }
                    }
                }
                Type::Rational
                | Type::Primitive(_)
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
                | Type::Struct(_)
                | Type::Enum(_)
                | Type::Interface(_)
                | Type::Param(_)
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::SymbolicFloat { .. }
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. }
                | Type::Space(_)
                | Type::Error => {}
                Type::Point(space) | Type::Field { domain: space, .. } => {
                    fn add_space(
                        space: &radix_types::SpaceRef,
                        add: &mut impl FnMut(radix_types::TypeId),
                    ) {
                        match space {
                            radix_types::SpaceRef::Named(_) => {}
                            radix_types::SpaceRef::Specialize { base, args } => {
                                add_space(base, add);
                                for arg in args {
                                    if let radix_types::AppliedArg::Type(ty) = arg {
                                        add(*ty);
                                    }
                                }
                            }
                            radix_types::SpaceRef::Refine { base, .. }
                            | radix_types::SpaceRef::Apply { base, .. } => add_space(base, add),
                            radix_types::SpaceRef::Mapping {
                                domain: left,
                                codomain: right,
                            }
                            | radix_types::SpaceRef::Binder {
                                domain: left,
                                body: right,
                                ..
                            }
                            | radix_types::SpaceRef::Binary { left, right, .. }
                            | radix_types::SpaceRef::Relation { left, right } => {
                                add_space(left, add);
                                add_space(right, add);
                            }
                        }
                    }
                    add_space(space, &mut add);
                    if let Type::Field { element, .. } = ty {
                        add(*element);
                    }
                }
            }
            ids
        })
        .collect::<Vec<_>>();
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
    check_graph(&type_edges, "type")?;
    // nullable_inner indexes its non-null arm eagerly, even when there is none.
    // Refuse such unions before the validator can inspect them.
    let none = types.primitive(radix_types::Primitive::None);
    for ty in snapshot.types() {
        if let Type::Union(members) = ty
            && !members.is_empty()
            && members.iter().all(|member| types.equals(*member, none))
        {
            return Err(CodecError {
                message: "nullable union has no non-null arm".into(),
            });
        }
    }
    // Walk the serialized snapshot with the same bounds as the program, including
    // symbols nested in type and index expressions when an interner is supplied.
    super::bounds_check::check_bounds(&snapshot, bounds)?;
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

// Companion metadata can carry dangling IDs just like the decoded program.
// Check it before validation
// follows schemas or closure captures into the arena.
pub(super) fn check_metadata(
    context: &crate::MirValidationContext<'_>,
    bounds: super::ReferenceBounds,
) -> Result<(), CodecError> {
    fn check<T: serde::Serialize>(
        value: &T,
        bounds: super::ReferenceBounds,
    ) -> Result<(), CodecError> {
        super::bounds_check::check_bounds(value, bounds)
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
