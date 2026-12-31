//! Resolve and compose static permutation materialization plans from MIR.

use super::plan::{CollectionKernelPlan, PermutePlan};
use super::validate::validate_permute_plan;
use radix_mir::tensor_type::{Dim, tensor_dims};
use radix_mir::{
    MirFunction, MirOperand, MirPlaceBase, MirStatementKind, MirValidationContext, MirValueKind,
};

/// Count every structural operand read of a slot, including callees and recovery paths.
/// Unlike `read_analysis`, this is conservative enough to prove a view is unobserved.
pub(crate) fn permute_slot_read_count(function: &MirFunction, slot: &MirPlaceBase) -> usize {
    use radix_mir::visit::{MirVisitor, walk_operand};

    struct Reads<'a> {
        slot: &'a MirPlaceBase,
        count: usize,
    }
    impl MirVisitor for Reads<'_> {
        fn visit_operand(&mut self, operand: &MirOperand) {
            let base = match operand {
                MirOperand::Place(place) => Some(place.base.clone()),
                MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
                _ => None,
            };
            if base.as_ref() == Some(self.slot) {
                self.count += 1;
            }
            walk_operand(self, operand);
        }
    }
    let mut reads = Reads { slot, count: 0 };
    reads.visit_function(function);
    reads.count
}

/// Resolve the first permutation's operand through preceding whole-buffer moves.
/// Any other prefix is refused instead of guessing which storage was bound.
pub(crate) fn permute_input_origin(
    function: &MirFunction,
    selected: &radix_mir::MirStatement,
) -> Option<radix_mir::MirLocalId> {
    let [block] = function.blocks.as_slice() else {
        return None;
    };
    let mut origins: Vec<(MirPlaceBase, radix_mir::MirLocalId)> = function
        .params
        .iter()
        .map(|param| (MirPlaceBase::Local(param.local), param.local))
        .collect();
    let operand_base = |operand: &MirOperand| match operand {
        MirOperand::Place(place) if place.projections.is_empty() => Some(place.base.clone()),
        MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
        _ => None,
    };
    for statement in &block.statements {
        if std::ptr::eq(statement, selected) {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            let [source] = call.args.as_slice() else {
                return None;
            };
            let source = operand_base(source)?;
            return origins
                .iter()
                .find(|(slot, _)| *slot == source)
                .map(|(_, local)| *local);
        }
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return None;
        };
        if !place.projections.is_empty() {
            return None;
        }
        let MirValueKind::Operand(operand) = &value.kind else {
            return None;
        };
        let origin = operand_base(operand).and_then(|source| {
            origins
                .iter()
                .find(|(slot, _)| *slot == source)
                .map(|(_, local)| *local)
        });
        origins.retain(|(slot, _)| *slot != place.base);
        if let Some(origin) = origin {
            origins.push((place.base.clone(), origin));
        }
    }
    None
}

/// Whether a whole local still carries the selected permutation result after its moves.
pub(crate) fn permute_result_reaches_local(
    function: &MirFunction,
    selected: &radix_mir::MirStatement,
    output: radix_mir::MirLocalId,
) -> bool {
    let [block] = function.blocks.as_slice() else {
        return false;
    };
    let Some(start) = block
        .statements
        .iter()
        .position(|s| std::ptr::eq(s, selected))
    else {
        return false;
    };
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        ..
    } = &selected.kind
    else {
        return false;
    };
    if !destination.projections.is_empty() {
        return false;
    }
    let mut aliases = vec![destination.base.clone()];
    for statement in &block.statements[start + 1..] {
        let from = match &statement.kind {
            MirStatementKind::Assign { value, .. } => match &value.kind {
                MirValueKind::Operand(MirOperand::Place(place)) if place.projections.is_empty() => {
                    Some(place.base.clone())
                }
                MirValueKind::Operand(MirOperand::Temp(temp)) => Some(MirPlaceBase::Temp(*temp)),
                _ => None,
            },
            _ => None,
        };
        let carries = from.is_some_and(|source| aliases.contains(&source));
        if let Some(destination) = radix_mir::read_analysis::statement_destination_place(statement)
        {
            aliases.retain(|slot| *slot != destination.base);
            if carries && destination.projections.is_empty() {
                aliases.push(destination.base.clone());
            }
        }
    }
    aliases.contains(&MirPlaceBase::Local(output))
}

/// An assignment result can be observed through its value ID, not just its destination slot.
pub(crate) fn permute_forward_value_is_read(
    function: &MirFunction,
    id: radix_mir::MirValueId,
) -> bool {
    struct ValueUse {
        id: radix_mir::MirValueId,
        found: bool,
    }
    impl radix_mir::visit::MirVisitor for ValueUse {
        fn visit_operand(&mut self, operand: &MirOperand) {
            if matches!(operand, MirOperand::Value(id) if *id == self.id) {
                self.found = true;
            }
            radix_mir::visit::walk_operand(self, operand);
        }
    }
    let mut observer = ValueUse { id, found: false };
    radix_mir::visit::MirVisitor::visit_function(&mut observer, function);
    observer.found
}

/// Whether two view calls are connected only by unobserved whole-buffer moves.
#[doc(hidden)]
pub fn permute_chain_link(
    function: &MirFunction,
    previous: &radix_mir::MirStatement,
    next: &radix_mir::MirStatement,
) -> bool {
    let Some(block) = function
        .blocks
        .iter()
        .find(|block| block.statements.iter().any(|s| std::ptr::eq(s, previous)))
    else {
        return false;
    };
    let Some(start) = block
        .statements
        .iter()
        .position(|s| std::ptr::eq(s, previous))
    else {
        return false;
    };
    let Some(end) = block.statements.iter().position(|s| std::ptr::eq(s, next)) else {
        return false;
    };
    if end <= start {
        return false;
    }
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        ..
    } = &previous.kind
    else {
        return false;
    };
    if !destination.projections.is_empty() {
        return false;
    }
    let mut current = destination.base.clone();
    let single_read = |slot: &MirPlaceBase| {
        if let MirPlaceBase::Local(local) = slot
            && function.params.iter().any(|param| param.local == *local)
        {
            return false;
        }
        permute_slot_read_count(function, slot) == 1
    };
    let operand_base = |operand: &MirOperand| match operand {
        MirOperand::Place(place) if place.projections.is_empty() => Some(place.base.clone()),
        MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
        _ => None,
    };
    for statement in &block.statements[start + 1..end] {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return false;
        };
        let MirValueKind::Operand(operand) = &value.kind else {
            return false;
        };
        if permute_forward_value_is_read(function, value.id)
            || !place.projections.is_empty()
            || operand_base(operand).as_ref() != Some(&current)
            || !single_read(&current)
        {
            return false;
        }
        current = place.base.clone();
    }
    let MirStatementKind::RuntimeCall { call, .. } = &next.kind else {
        return false;
    };
    matches!(call.args.as_slice(), [source] if operand_base(source).as_ref() == Some(&current))
        && single_read(&current)
}

impl CollectionKernelPlan {
    /// Build a materialization recipe from the actual typed permutation call.
    #[must_use]
    pub fn from_permute_statement(
        function: &MirFunction,
        statement: &radix_mir::MirStatement,
        validation: &MirValidationContext<'_>,
    ) -> Option<CollectionKernelPlan> {
        let MirStatementKind::RuntimeCall {
            destination: Some(destination),
            call,
        } = &statement.kind
        else {
            return None;
        };
        let radix_mir::MirIntrinsic::TensorPermute(map) = &call.intrinsic else {
            return None;
        };
        if !destination.projections.is_empty() {
            return None;
        }
        let [source] = call.args.as_slice() else {
            return None;
        };
        if !match source {
            MirOperand::Temp(_) => true,
            MirOperand::Place(place) => place.projections.is_empty(),
            _ => false,
        } {
            return None;
        }
        let source_ty = radix_mir::local_ty::operand_ty(function, source)?;
        let source_element = radix_mir::abi::tensor_element_type(source_ty, validation)?;
        let output_element = radix_mir::abi::tensor_element_type(call.return_ty, validation)?;
        if source_element != output_element {
            return None;
        }
        let destination_ty =
            radix_mir::local_ty::operand_ty(function, &MirOperand::Place(destination.clone()))?;
        if radix_mir::abi::tensor_element_type(destination_ty, validation)? != output_element
            || tensor_dims(destination_ty, validation).ok()?
                != tensor_dims(call.return_ty, validation).ok()?
        {
            return None;
        }
        let dims = tensor_dims(source_ty, validation)
            .ok()?
            .into_iter()
            .map(Dim::literal)
            .collect::<Option<Vec<_>>>()?;
        let result = tensor_dims(call.return_ty, validation)
            .ok()?
            .into_iter()
            .map(Dim::literal)
            .collect::<Option<Vec<_>>>()?;
        if result.len() != map.as_slice().len()
            || dims.len() != result.len()
            || !map
                .as_slice()
                .iter()
                .enumerate()
                .all(|(j, &i)| dims.get(i as usize) == result.get(j))
        {
            return None;
        }
        let elements = dims.iter().try_fold(1u64, |n, &dim| n.checked_mul(dim))?;
        let plan = PermutePlan {
            dims,
            map: map.as_slice().to_vec(),
            elements,
            workgroup: crate::lane::LANE_WORKGROUP as u32,
        };
        validate_permute_plan(&plan).ok()?;
        Some(CollectionKernelPlan::Permute(plan))
    }

    /// Compose consecutive, single-use permutation calls, each checked against its own types.
    /// Callers must establish that intermediate results are not independently observed.
    #[must_use]
    pub(crate) fn from_permute_chain(
        function: &MirFunction,
        statements: &[&radix_mir::MirStatement],
        validation: &MirValidationContext<'_>,
    ) -> Option<CollectionKernelPlan> {
        let mut composed: Option<PermutePlan> = None;
        let mut previous: Option<&radix_mir::MirStatement> = None;
        for statement in statements {
            if let Some(previous) = previous
                && !permute_chain_link(function, previous, statement)
            {
                return None;
            }
            let MirStatementKind::RuntimeCall {
                destination: Some(_),
                ..
            } = &statement.kind
            else {
                return None;
            };
            let CollectionKernelPlan::Permute(next) =
                Self::from_permute_statement(function, statement, validation)?
            else {
                return None;
            };
            if let Some(plan) = &mut composed {
                plan.map = next
                    .map
                    .iter()
                    .map(|&axis| plan.map.get(axis as usize).copied())
                    .collect::<Option<Vec<_>>>()?;
            } else {
                composed = Some(next);
            }
            previous = Some(statement);
        }
        let plan = composed?;
        validate_permute_plan(&plan).ok()?;
        Some(CollectionKernelPlan::Permute(plan))
    }
}
