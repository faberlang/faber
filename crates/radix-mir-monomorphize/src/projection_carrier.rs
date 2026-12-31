//! Deterministic hidden scalar carriers for runtime associated-size projections.
//!
//! When an ordinary host generic function carries a projected extent such as `M.N`
//! inside a generated `TensorShapeCheck` and the checked nominal supply for `M` is
//! a runtime witness, the instantiated callee receives that runtime value through
//! an appended hidden integer formal rather than through declaration-ordered
//! `shape_args`. Both call-site rewriting and instance staging derive the exact
//! same carrier layout from the template's own executable projection uses and
//! checked nominal bindings.

use super::FxHashSet;
use radix_lexer::{Interner, Symbol};
use radix_mir::{
    MirConstant, MirFunction, MirGenericBindings, MirIntrinsic, MirOperand, MirPlace,
    MirStatementKind,
};
use radix_semantic_core::{IndexExpr, IndexId, Type, TypeId, TypeTable};

/// Deterministic runtime scalar carrier layout for one generic instance's
/// associated-size projections.
#[derive(Debug, Default)]
pub struct ProjectionCarrierPlan {
    /// `(projection_symbol, param_ordinal)` for each checked runtime projection
    /// referenced by a `TensorShapeCheck` `ShapeSize` operand in the template.
    pub symbol_params: Vec<(Symbol, u32)>,
    /// Newly appended hidden scalar formals `(resolved_witness, param_ordinal)`
    /// in ascending parameter-ordinal order after authored and ordinary hidden
    /// parameters.
    pub appended_carriers: Vec<(IndexId, u32)>,
    /// All runtime projection witnesses `(resolved_witness, param_ordinal)`
    /// carried by this instance (both reused and appended), for downstream
    /// forwarding lookup.
    pub witness_params: Vec<(IndexId, u32)>,
}

/// Collect distinct associated-size projection symbols referenced as `ShapeSize`
/// operands inside `TensorShapeCheck` calls in `template`, in deterministic
/// block/statement/argument order.
pub fn collect_template_projection_shape_sizes(
    template: &MirFunction,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<Symbol> {
    let mut projections = Vec::new();
    for block in &template.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            if !matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) {
                continue;
            }
            for arg in &call.args {
                let MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }) = arg else {
                    continue;
                };
                let IndexExpr::Param(symbol) = types.get_index(*shape) else {
                    continue;
                };
                if radix_types::parse_assoc_size(interner.resolve(*symbol)).is_some()
                    && !projections.contains(symbol)
                {
                    projections.push(*symbol);
                }
            }
        }
    }
    // Marked value reads are emitted as a dedicated assignment so they can
    // share the same carrier plan as shape checks and explicit forwarding.
    for block in &template.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Assign { value, .. } = &statement.kind
                && let radix_mir::MirValueKind::Operand(MirOperand::Constant(
                    MirConstant::ShapeSize { shape, axis: None },
                )) = &value.kind
                && let IndexExpr::Param(symbol) = types.get_index(*shape)
                && radix_types::parse_assoc_size(interner.resolve(*symbol)).is_some()
                && !projections.contains(symbol)
            {
                projections.push(*symbol);
            }
        }
    }
    // Explicit generic size arguments also require a carrier, even when no
    // projected value or tensor shape is read in the enclosing body.
    for block in &template.blocks {
        for callee in block
            .statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Call { callee, .. } => Some(callee),
                _ => None,
            })
            .chain(match &block.terminator.kind {
                radix_mir::MirTerminatorKind::TryCall { callee, .. } => Some(callee),
                _ => None,
            })
        {
            let radix_mir::MirCallee::Definition { type_args, .. } = callee else {
                continue;
            };
            for arg in type_args {
                let Type::Param(marked) = types.get(arg.semantic_id()) else {
                    continue;
                };
                let Some(radix_types::ExplicitSize::Name(name)) =
                    radix_types::parse_explicit_size(interner.resolve(*marked))
                else {
                    continue;
                };
                if radix_types::parse_assoc_size(name).is_some()
                    && let Some(symbol) = interner.lookup(name)
                    && !projections.contains(&symbol)
                {
                    projections.push(symbol);
                }
            }
        }
    }
    projections
}

/// Collect distinct associated-size projection symbols referenced anywhere in
/// `template`'s declared types or `TensorShapeCheck` `ShapeSize` operands.
pub fn collect_template_projection_symbols(
    template: &MirFunction,
    types: &TypeTable,
    interner: &Interner,
) -> Vec<Symbol> {
    let mut projections = collect_template_projection_shape_sizes(template, types, interner);
    let mut seen_types = FxHashSet::default();
    for param in &template.params {
        collect_type_projection_symbols(
            types,
            interner,
            param.ty.semantic_id(),
            &mut seen_types,
            &mut projections,
        );
    }
    for local in &template.locals {
        collect_type_projection_symbols(
            types,
            interner,
            local.ty.semantic_id(),
            &mut seen_types,
            &mut projections,
        );
    }
    for temp in &template.temps {
        collect_type_projection_symbols(
            types,
            interner,
            temp.ty.semantic_id(),
            &mut seen_types,
            &mut projections,
        );
    }
    collect_type_projection_symbols(
        types,
        interner,
        template.return_ty.semantic_id(),
        &mut seen_types,
        &mut projections,
    );
    if let Some(error_ty) = template.error_ty {
        collect_type_projection_symbols(
            types,
            interner,
            error_ty.semantic_id(),
            &mut seen_types,
            &mut projections,
        );
    }
    projections
}

/// Resolve one encoded projection `M.N` against `type_bindings` using checked
/// nominal metadata only. Missing metadata or an unbound base returns `None`.
pub fn resolve_checked_projection(
    resolver: &radix_semantic_core::scope::Resolver,
    interner: &Interner,
    scratch: &mut TypeTable,
    type_bindings: &MirGenericBindings,
    symbol: Symbol,
) -> Option<IndexId> {
    let (base, member) = radix_types::parse_assoc_size(interner.resolve(symbol))?;
    let base = interner.lookup(base)?;
    let member = interner.lookup(member)?;
    let ty = type_bindings.get(&base)?.semantic_id();
    resolver.resolve_assoc_size(ty, member, scratch)
}

/// Map an index from a cloned `scratch` arena back to an already-interned handle
/// in `types`, checking the direct ordinal first in O(1).
pub fn find_existing_index(
    scratch: &TypeTable,
    index: IndexId,
    types: &TypeTable,
) -> Option<IndexId> {
    if usize::try_from(index.0).is_ok_and(|ordinal| ordinal < types.index_count())
        && types.get_index(index) == scratch.get_index(index)
    {
        return Some(index);
    }
    let target = scratch.get_index(index);
    (0..types.index_count()).find_map(|ordinal| {
        let candidate = IndexId(u32::try_from(ordinal).ok()?);
        (types.get_index(candidate) == target).then_some(candidate)
    })
}

/// Derive the deterministic hidden-carrier layout for `template`'s runtime
/// associated-size projections without scanning unrelated interned types.
pub fn plan_projection_carriers(
    template: &MirFunction,
    types: &TypeTable,
    resolver: &radix_semantic_core::scope::Resolver,
    interner: &Interner,
    type_bindings: &MirGenericBindings,
    existing_carriers: &[(IndexId, u32)],
    base_param_count: usize,
) -> Option<ProjectionCarrierPlan> {
    let projections = collect_template_projection_shape_sizes(template, types, interner);
    if projections.is_empty() {
        return Some(ProjectionCarrierPlan::default());
    }
    let mut witness_params = existing_carriers.to_vec();
    let mut symbol_params = Vec::new();
    let mut appended_carriers = Vec::new();
    let mut next_param = base_param_count;
    let mut scratch = types.clone();
    for symbol in projections {
        let witness =
            resolve_checked_projection(resolver, interner, &mut scratch, type_bindings, symbol)?;
        if !super::index_contains_runtime_extent(&scratch, witness, &mut FxHashSet::default()) {
            // Static supplies stay on the existing constant-folding path.
            continue;
        }
        let existing_witness = find_existing_index(&scratch, witness, types)?;
        if let Some(&(_, formal)) = witness_params
            .iter()
            .find(|(candidate, _)| types.index_equals(*candidate, existing_witness))
        {
            symbol_params.push((symbol, formal));
        } else {
            let formal = u32::try_from(next_param).ok()?;
            next_param = next_param.checked_add(1)?;
            appended_carriers.push((existing_witness, formal));
            witness_params.push((existing_witness, formal));
            symbol_params.push((symbol, formal));
        }
    }
    Some(ProjectionCarrierPlan {
        symbol_params,
        appended_carriers,
        witness_params,
    })
}

/// Replace runtime projection `ShapeSize` operands inside generated
/// `TensorShapeCheck` calls with `MirOperand::Place` reads of their assigned
/// hidden scalar formals, preserving argument positions and relations.
pub fn rewrite_projection_shape_check_operands(
    types: &TypeTable,
    function: &mut MirFunction,
    symbol_params: &[(Symbol, u32)],
) {
    if symbol_params.is_empty() {
        return;
    }
    for block in &mut function.blocks {
        for statement in &mut block.statements {
            if let MirStatementKind::Assign { value, .. } = &mut statement.kind
                && let radix_mir::MirValueKind::Operand(operand) = &mut value.kind
                && let MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }) = operand
                && let IndexExpr::Param(symbol) = types.get_index(*shape)
                && let Some((_, formal)) = symbol_params
                    .iter()
                    .find(|(candidate, _)| candidate == symbol)
                && let Some(param) = usize::try_from(*formal)
                    .ok()
                    .and_then(|position| function.params.get(position))
            {
                *operand = MirOperand::Place(MirPlace::local(param.local));
            }
            let MirStatementKind::RuntimeCall { call, .. } = &mut statement.kind else {
                continue;
            };
            if !matches!(call.intrinsic, MirIntrinsic::TensorShapeCheck(_)) {
                continue;
            }
            for arg in &mut call.args {
                let MirOperand::Constant(MirConstant::ShapeSize { shape, axis: None }) = arg else {
                    continue;
                };
                let IndexExpr::Param(symbol) = types.get_index(*shape) else {
                    continue;
                };
                let Some(&(_, formal)) = symbol_params
                    .iter()
                    .find(|(candidate, _)| candidate == symbol)
                else {
                    continue;
                };
                let Some(param) = usize::try_from(formal)
                    .ok()
                    .and_then(|position| function.params.get(position))
                else {
                    continue;
                };
                *arg = MirOperand::Place(MirPlace::local(param.local));
            }
        }
    }
}

/// Resolve checked call-site projection obligations and alpha-rename forwarded
/// generic type-parameter projections (such as `M.N` -> `A.N` when `M` is bound
/// to caller parameter `A`) using only the projections actually present in
/// `relations`.
pub fn substitute_call_assoc_size_projections(
    types: &mut TypeTable,
    resolver: &radix_semantic_core::scope::Resolver,
    interner: &mut Interner,
    type_bindings: &MirGenericBindings,
    relations: &mut [radix_semantic_core::ShapeRelation],
) {
    let mut symbols = Vec::new();
    for relation in relations.iter() {
        collect_index_projection_symbols(types, interner, relation.left, &mut symbols);
        collect_index_projection_symbols(types, interner, relation.right, &mut symbols);
    }
    if symbols.is_empty() {
        return;
    }
    let mut projections = radix_mir::generic::MirShapeBindings::default();
    for symbol in symbols {
        let Some((base, member)) = radix_types::parse_assoc_size(interner.resolve(symbol)) else {
            continue;
        };
        let Some(base_sym) = interner.lookup(base) else {
            continue;
        };
        let Some(ty) = type_bindings
            .get(&base_sym)
            .map(|bound| bound.semantic_id())
        else {
            continue;
        };
        let (_, peeled) = types.peel_access_marker(ty);
        if let Type::Param(caller_param) = *types.get(peeled) {
            let spelled = radix_types::spell_assoc_size(interner.resolve(caller_param), member);
            let renamed = interner.intern(&spelled);
            let renamed_index = types.intern_index(IndexExpr::Param(renamed));
            projections.insert(symbol, renamed_index);
        } else if let Some(member_sym) = interner.lookup(member)
            && let Some(witness) = resolver.resolve_assoc_size(ty, member_sym, types)
        {
            projections.insert(symbol, witness);
        }
    }
    if projections.is_empty() {
        return;
    }
    for relation in relations {
        relation.left =
            radix_mir::generic::substitute_index_params(types, relation.left, &projections);
        relation.right =
            radix_mir::generic::substitute_index_params(types, relation.right, &projections);
    }
}

fn collect_index_projection_symbols(
    types: &TypeTable,
    interner: &Interner,
    index: IndexId,
    out: &mut Vec<Symbol>,
) {
    match types.get_index(index) {
        IndexExpr::Param(symbol) => {
            if radix_types::parse_assoc_size(interner.resolve(*symbol)).is_some()
                && !out.contains(symbol)
            {
                out.push(*symbol);
            }
        }
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
            collect_index_projection_symbols(types, interner, *base, out);
        }
        IndexExpr::Divide { numerator, .. } => {
            collect_index_projection_symbols(types, interner, *numerator, out);
        }
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            collect_index_projection_symbols(types, interner, *lhs, out);
            collect_index_projection_symbols(types, interner, *rhs, out);
        }
        IndexExpr::Tuple(members) => {
            for &member in members {
                collect_index_projection_symbols(types, interner, member, out);
            }
        }
        IndexExpr::Literal(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => {}
    }
}

fn collect_type_projection_symbols(
    types: &TypeTable,
    interner: &Interner,
    ty: TypeId,
    seen: &mut FxHashSet<TypeId>,
    out: &mut Vec<Symbol>,
) {
    if !seen.insert(ty) {
        return;
    }
    match types.get(ty) {
        Type::Field {
            domain, element, ..
        } => {
            fn visit_space(
                types: &TypeTable,
                interner: &Interner,
                space: &radix_types::SpaceRef,
                seen: &mut FxHashSet<TypeId>,
                out: &mut Vec<Symbol>,
            ) {
                use radix_types::{AppliedArg, SpaceRef};
                match space {
                    SpaceRef::Named(_) => {}
                    SpaceRef::Specialize { base, args } => {
                        visit_space(types, interner, base, seen, out);
                        for arg in args {
                            match arg {
                                AppliedArg::Type(id) => {
                                    collect_type_projection_symbols(types, interner, *id, seen, out)
                                }
                                AppliedArg::Size(id) => {
                                    collect_index_projection_symbols(types, interner, *id, out)
                                }
                                AppliedArg::Policy(_) => {}
                            }
                        }
                    }
                    SpaceRef::Refine { base, .. } | SpaceRef::Apply { base, .. } => {
                        visit_space(types, interner, base, seen, out)
                    }
                    SpaceRef::Mapping {
                        domain: left,
                        codomain: right,
                    }
                    | SpaceRef::Binder {
                        domain: left,
                        body: right,
                        ..
                    }
                    | SpaceRef::Binary { left, right, .. }
                    | SpaceRef::Relation { left, right } => {
                        visit_space(types, interner, left, seen, out);
                        visit_space(types, interner, right, seen, out);
                    }
                }
            }
            visit_space(types, interner, domain, seen, out);
            collect_type_projection_symbols(types, interner, *element, seen, out);
        }
        Type::Tensor(inner, shape)
        | Type::Vector(inner, shape)
        | Type::Matrix(inner, shape)
        | Type::Sparse(inner, shape) => {
            collect_index_projection_symbols(types, interner, *shape, out);
            collect_type_projection_symbols(types, interner, *inner, seen, out);
        }
        Type::Array(inner)
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Atomic(inner)
        | Type::Complex(inner)
        | Type::Range(inner, _)
        | Type::Option(inner)
        | Type::Ref(_, inner)
        | Type::Alias(_, inner) => {
            collect_type_projection_symbols(types, interner, *inner, seen, out);
        }
        Type::RangedArray { element, .. } => {
            collect_type_projection_symbols(types, interner, *element, seen, out);
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            collect_index_projection_symbols(types, interner, *capacity, out);
            collect_type_projection_symbols(types, interner, *element, seen, out);
        }
        Type::Heap {
            element, capacity, ..
        } => {
            if let Some(capacity) = capacity {
                collect_index_projection_symbols(types, interner, *capacity, out);
            }
            collect_type_projection_symbols(types, interner, *element, seen, out);
        }
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => {
            collect_index_projection_symbols(types, interner, *capacity, out);
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            collect_index_projection_symbols(types, interner, *sign, out);
            collect_index_projection_symbols(types, interner, *exp, out);
            collect_index_projection_symbols(types, interner, *mant, out);
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => {
            collect_index_projection_symbols(types, interner, *width, out);
        }
        Type::SymbolicDecimal { width, scale } => {
            collect_index_projection_symbols(types, interner, *width, out);
            collect_index_projection_symbols(types, interner, *scale, out);
        }
        Type::Map(key, value)
        | Type::Ledger(key, value)
        | Type::PromiseFailable(key, value)
        | Type::AsyncCursor(key, value) => {
            collect_type_projection_symbols(types, interner, *key, seen, out);
            collect_type_projection_symbols(types, interner, *value, seen, out);
        }
        Type::Record(fields) => {
            for &field_ty in fields.values() {
                collect_type_projection_symbols(types, interner, field_ty, seen, out);
            }
        }
        Type::Tuple(elements) => {
            for &element in elements {
                collect_type_projection_symbols(types, interner, element, seen, out);
            }
        }
        Type::Func(sig) => {
            for param in &sig.params {
                collect_type_projection_symbols(types, interner, param.ty, seen, out);
            }
            collect_type_projection_symbols(types, interner, sig.ret, seen, out);
            if let Some(err) = sig.err {
                collect_type_projection_symbols(types, interner, err, seen, out);
            }
        }
        Type::Applied(base, args) => {
            collect_type_projection_symbols(types, interner, *base, seen, out);
            for arg in args {
                match arg {
                    radix_types::AppliedArg::Type(id) => {
                        collect_type_projection_symbols(types, interner, *id, seen, out);
                    }
                    radix_types::AppliedArg::Size(id) => {
                        collect_index_projection_symbols(types, interner, *id, out);
                    }
                    radix_types::AppliedArg::Policy(_) => {}
                }
            }
        }
        Type::Union(members) | Type::Intersection(members) => {
            for &member in members {
                collect_type_projection_symbols(types, interner, member, seen, out);
            }
        }
        Type::Param(_)
        | Type::Rational
        | Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::ModularWord(_)
        | Type::Bits(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Space(_)
        | Type::Point(_)
        | Type::Error => {}
    }
}

/// Resolve only projections backed by checked nominal metadata for this instance.
pub fn bind_assoc_size_projections(
    types: &mut TypeTable,
    resolver: &radix_semantic_core::scope::Resolver,
    interner: &radix_lexer::Interner,
    type_bindings: &MirGenericBindings,
    shape_bindings: &mut radix_mir::generic::MirShapeBindings,
) {
    let projections: Vec<_> = (0..types.index_count())
        .filter_map(|index| {
            let id = IndexId(u32::try_from(index).ok()?);
            let IndexExpr::Param(symbol) = types.get_index(id) else {
                return None;
            };
            let (base, member) = radix_types::parse_assoc_size(interner.resolve(*symbol))?;
            let base = interner.lookup(base)?;
            let member = interner.lookup(member)?;
            let ty = type_bindings.get(&base)?.semantic_id();
            Some((*symbol, ty, member))
        })
        .collect();
    for (symbol, ty, member) in projections {
        // Encoded projections are rigid, not inferable shape parameters.
        shape_bindings.remove(&symbol);
        if let Some(witness) = resolver.resolve_assoc_size(ty, member, types) {
            shape_bindings.insert(symbol, witness);
        }
    }
}
