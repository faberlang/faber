//! Proof for the narrow opaque map carrier: empty construction and direct forwarding only.
//!
//! No map element is represented by this proof. Inspect every stored body, including bodies
//! outside the entry-reachable set, so a direct call cannot hide an element operation.

use handroll::FxHashMap;
use radix_mir_core::visit::MirVisitor;
use radix_mir_core::{
    MirAggregateFields, MirAggregateKind, MirCallee, MirFunction, MirIntrinsic, MirOperand,
    MirPlace, MirPlaceBase, MirProgram, MirSermoOp, MirStatementKind, MirTerminatorKind, MirType,
    MirValueId, MirValueKind,
};
use radix_types::{Type, TypeId, TypeTable};

fn resolve(types: &TypeTable, mut id: TypeId) -> TypeId {
    while let Type::Alias(_, inner) = types.get(id) {
        id = *inner;
    }
    id
}

/// Only maps whose direct value is a concrete intersection of interfaces get this carrier.
pub(crate) fn opaque_map(types: &TypeTable, ty: MirType) -> Option<TypeId> {
    let id = resolve(types, ty.semantic_id());
    let Type::Map(_, value) = types.get(id) else {
        return None;
    };
    let Type::Intersection(members) = types.get(resolve(types, *value)) else {
        return None;
    };
    (!members.is_empty()
        && members
            .iter()
            .all(|member| matches!(types.get(resolve(types, *member)), Type::Interface(_))))
    .then_some(id)
}

struct Uses<'a> {
    slots: &'a [(MirPlaceBase, TypeId)],
    values: &'a FxHashMap<MirValueId, TypeId>,
    count: usize,
}

impl Uses<'_> {
    fn place_type(&self, place: &MirPlace) -> Option<TypeId> {
        self.slots
            .iter()
            .find(|(base, _)| *base == place.base)
            .map(|(_, ty)| *ty)
    }
    fn operand_type(&self, operand: &MirOperand) -> Option<TypeId> {
        match operand {
            MirOperand::Place(place) if place.projections.is_empty() => self.place_type(place),
            MirOperand::Temp(id) => self
                .slots
                .iter()
                .find(|(base, _)| *base == MirPlaceBase::Temp(*id))
                .map(|(_, ty)| *ty),
            MirOperand::Value(id) => self.values.get(id).copied(),
            _ => None,
        }
    }
}
impl MirVisitor for Uses<'_> {
    fn visit_place(&mut self, place: &MirPlace) {
        if self.place_type(place).is_some() {
            self.count += 1;
        }
        radix_mir_core::visit::walk_place(self, place);
    }
    fn visit_operand(&mut self, operand: &MirOperand) {
        if matches!(operand, MirOperand::Temp(_) | MirOperand::Value(_))
            && self.operand_type(operand).is_some()
        {
            self.count += 1;
        }
        radix_mir_core::visit::walk_operand(self, operand);
    }
}

fn slots(types: &TypeTable, f: &MirFunction) -> Vec<(MirPlaceBase, TypeId)> {
    f.params
        .iter()
        .map(|p| (MirPlaceBase::Local(p.local), p.ty))
        .chain(f.locals.iter().map(|p| (MirPlaceBase::Local(p.id), p.ty)))
        .chain(f.temps.iter().map(|p| (MirPlaceBase::Temp(p.id), p.ty)))
        .filter_map(|(base, ty)| opaque_map(types, ty).map(|id| (base, id)))
        .collect()
}

fn target<'a>(program: &'a MirProgram, callee: &MirCallee) -> Option<&'a MirFunction> {
    let mut found = program.functions.iter().filter(|f| match callee {
        MirCallee::Function(id) => f.id == *id,
        MirCallee::Definition { source, type_args } => {
            type_args.is_empty() && f.source == Some(*source)
        }
        _ => false,
    });
    let first = found.next()?;
    found.next().is_none().then_some(first)
}

/// An opaque handle may only be constructed empty, copied unchanged, or passed to a unique
/// in-program function with the identical parameter type. Everything else fails closed.
pub(crate) fn safe_program(
    types: &TypeTable,
    program: &MirProgram,
    device: Option<&super::DeviceRoute>,
) -> bool {
    // Most programs have no candidate slots. Do not scan all their statements or alter
    // any of the ordinary recursive type checks.
    if !program
        .functions
        .iter()
        .any(|f| !slots(types, f).is_empty())
    {
        return false;
    }
    let has_opaque_params = program.functions.iter().any(|f| {
        f.params
            .iter()
            .any(|param| opaque_map(types, param.ty).is_some())
    });
    for f in &program.functions {
        if (f.is_async || f.is_generator) && !slots(types, f).is_empty() {
            return false;
        }
        if opaque_map(types, f.return_ty).is_some()
            || f.error_ty.is_some_and(|ty| opaque_map(types, ty).is_some())
        {
            return false;
        }
        if f.params.iter().any(|p| {
            opaque_map(types, p.ty).is_some()
                && (p.mode != radix_mir_core::MirParamMode::Owned
                    || device.is_some_and(|route| route.dispatch_targets.contains(&f.id)))
        }) {
            return false;
        }
        let slots = slots(types, f);
        for block in &f.blocks {
            // Value IDs are block-local and may be redefined; mirror the validator's
            // statement-order scope instead of consulting future or overwritten values.
            let mut values = FxHashMap::default();
            for statement in &block.statements {
                let mut uses = Uses {
                    slots: &slots,
                    values: &values,
                    count: 0,
                };
                uses.visit_stmt(statement);
                let allowed = match &statement.kind {
                    MirStatementKind::Construct {
                        destination,
                        aggregate,
                    } if uses.place_type(destination).is_some()
                        || opaque_map(types, aggregate.ty).is_some() =>
                    {
                        destination.projections.is_empty()
                            && uses.place_type(destination) == opaque_map(types, aggregate.ty)
                            && aggregate.kind == MirAggregateKind::Map
                            && matches!(&aggregate.fields, MirAggregateFields::Keyed(entries) if entries.is_empty())
                            && uses.count == 1
                    }
                    MirStatementKind::Assign { place, value }
                        if uses.place_type(place).is_some()
                            || opaque_map(types, value.ty).is_some() =>
                    {
                        place.projections.is_empty()
                            && uses.place_type(place) == opaque_map(types, value.ty)
                            && matches!(&value.kind, MirValueKind::Operand(operand) if uses.operand_type(operand) == uses.place_type(place))
                            && uses.count == 2
                    }
                    // This scope marker is erased by CLIF and never inspects the map.
                    MirStatementKind::RuntimeCall {
                        destination: None,
                        call,
                    } if matches!(
                        call.intrinsic,
                        MirIntrinsic::Channel(MirSermoOp::ReleaseStorage)
                    ) && call.args.len() == 1
                        && uses.operand_type(&call.args[0]).is_some() =>
                    {
                        uses.count == 1
                    }
                    MirStatementKind::Call {
                        destination,
                        callee,
                        args,
                    } => {
                        // An indirect call might target an opaque-map parameter even when
                        // the argument is a projection, whose type is not a direct slot.
                        if has_opaque_params
                            && matches!(callee, MirCallee::Value(_) | MirCallee::Closure(_))
                        {
                            return false;
                        }
                        let Some(target) = target(program, callee) else {
                            if uses.count != 0 {
                                return false;
                            }
                            continue;
                        };
                        let has_opaque_param = target
                            .params
                            .iter()
                            .any(|param| opaque_map(types, param.ty).is_some());
                        if uses.count == 0 && !has_opaque_param {
                            continue;
                        }
                        if target.shader_stage.is_some()
                            || destination
                                .as_ref()
                                .is_some_and(|p| uses.place_type(p).is_some())
                            || args.len() != target.params.len()
                        {
                            return false;
                        }
                        let mut count = 0;
                        for (arg, param) in args.iter().zip(&target.params) {
                            let arg_ty = uses.operand_type(arg);
                            let param_ty = opaque_map(types, param.ty);
                            if arg_ty.is_some() || param_ty.is_some() {
                                if arg_ty.is_none()
                                    || arg_ty != param_ty
                                    || param.mode != radix_mir_core::MirParamMode::Owned
                                {
                                    return false;
                                }
                                count += 1;
                            }
                        }
                        uses.count == count
                    }
                    _ => uses.count == 0,
                };
                if !allowed {
                    return false;
                }
                if let MirStatementKind::Assign { value, .. } = &statement.kind {
                    if let Some(ty) = opaque_map(types, value.ty) {
                        values.insert(value.id, ty);
                    } else {
                        values.remove(&value.id);
                    }
                }
            }
            if let MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind
                && ((has_opaque_params
                    && matches!(callee, MirCallee::Value(_) | MirCallee::Closure(_)))
                    || target(program, callee).is_some_and(|function| {
                        function
                            .params
                            .iter()
                            .any(|param| opaque_map(types, param.ty).is_some())
                    }))
            {
                return false;
            }
            let mut uses = Uses {
                slots: &slots,
                values: &values,
                count: 0,
            };
            uses.visit_terminator(&block.terminator);
            if uses.count != 0 {
                return false;
            }
        }
    }
    true
}
