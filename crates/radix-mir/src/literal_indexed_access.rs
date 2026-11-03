//! Literal-coordinate storage facts for device-kernel admission.
//!
//! Given a MIR function and its companion type arena, build an optional side table identifying
//! literal coordinate arrays, direct slot aliases, tensor-get option slots, and one returned
//! tensor. Recognized accesses have statically in-bounds row-major offsets; the collected writes
//! must cover every offset of the returned tensor. [`crate::device`] uses these facts to exempt
//! recognized list/option carriers from ordinary runtime-value admission. This is not lowering
//! or general MIR validation, and it does not itself materialize lists or emit device code.
//!
//! Slot IDs are scoped to the input function. Types/indices must be valid and alias/index graphs
//! acyclic; malformed visited arena IDs can panic. Queries otherwise fail with `None`/`false`,
//! without diagnostics, MIR mutation, or I/O. Plans must be rebuilt after function/type changes.
//!
//! Alias and write collection scan stored blocks, not execution paths: they do not prove
//! reaching definitions, dominance, or complete writes on every return path. Operand-use checks
//! track storage bases rather than following `MirOperand::Value` definitions. Consumers must
//! establish the required control-flow and definition-order properties separately.

use crate::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp, MirConstant,
    MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirOptionOp, MirPlace, MirPlaceBase,
    MirRuntimeCall, MirStatementKind, MirTempId, MirTerminatorKind, MirType, MirValueKind,
    figura::i64s_from_literal_index,
};
use handroll::{FxHashMap, FxHashSet};
use radix_types::{Type, TypeTable};

/// Identity of a whole local or temporary storage slot in one MIR function.
///
/// This is not a projected place or computed value ID. Carry the owning function with it;
/// identical numeric IDs in another function identify unrelated storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MirSlot {
    /// Local storage, including a parameter bound to a local ID.
    Local(MirLocalId),
    /// Compiler-created temporary storage in the same function.
    Temp(MirTempId),
}

impl MirSlot {
    /// Extract a whole storage base, or `None` if any projection is present.
    ///
    /// Does not check declaration existence or follow aliases. Rejecting projections keeps
    /// a coordinate list or option carrier distinct from a read of one of its components.
    #[must_use]
    pub fn from_place(place: &MirPlace) -> Option<Self> {
        if !place.projections.is_empty() {
            return None;
        }
        Some(match place.base {
            MirPlaceBase::Local(local) => Self::Local(local),
            MirPlaceBase::Temp(temp) => Self::Temp(temp),
        })
    }

    /// Extract an unprojected place base or a direct temporary operand.
    ///
    /// Computed value IDs, constants, and projected places return `None`; no declaration
    /// or alias lookup is performed.
    #[must_use]
    pub fn from_operand(operand: &MirOperand) -> Option<Self> {
        match operand {
            MirOperand::Place(place) => Self::from_place(place),
            MirOperand::Temp(temp) => Some(Self::Temp(*temp)),
            MirOperand::Value(_) | MirOperand::Constant(_) => None,
        }
    }
}

/// Cached literal-index analysis for an unchanged function and its type arena.
///
/// Construction checks the structural subset documented by `for_function`; this is not a
/// validation token or a path-sensitive proof. All stored slots are function-scoped, and
/// coordinate vectors/element counts use logical cells, not byte offsets or layout strides.
#[derive(Debug, Clone)]
pub struct LiteralIndexedAccessPlan {
    /// Last direct copy seen for each destination, before transitive resolution.
    aliases: FxHashMap<MirSlot, MirSlot>,
    /// Literal coordinate vectors keyed by resolved construction destination.
    indices: FxHashMap<MirSlot, Vec<u64>>,
    /// Resolved destinations of recognized tensor gets, whether read later or not.
    get_results: FxHashSet<MirSlot>,
    /// One alias-resolved slot shared by all value-bearing returns.
    returned_output: MirSlot,
    /// Checked product of the returned tensor's concrete dimensions.
    output_elements: u64,
}

impl LiteralIndexedAccessPlan {
    /// Analyze literal arrays and tensor get/set calls throughout the stored block sequence.
    ///
    /// Every array construction must be an unprojected destination with ordered, nonnegative
    /// integer constants and no spreads. Every tensor get/set must have a literal coordinate
    /// carrier of matching rank, a concrete tensor receiver, and an in-bounds offset fitting
    /// `u64`. Gets need whole-slot destinations; sets must address the returned output.
    /// Value-bearing returns must resolve to one tensor slot. At least one get/set is required,
    /// and distinct collected set offsets must fill the output's checked shape product.
    /// Repeated writes are allowed; this does not require each carrier/get result to be used.
    ///
    /// Inspected operand-base reads of index carriers are limited to copies and index argument
    /// position one of get/set calls. Get-result reads are limited to copies and the value side
    /// of `Coalesce`, not its fallback. Use checking does not follow value IDs, recursively
    /// inspect projection-index operands, or establish execution paths. Direct copies use the
    /// last mapping encountered, regardless of other slot definitions.
    /// `Return(None)` and non-return terminators do not select an output.
    ///
    /// Returns `None` for a failed check, missing required declaration/shape/output, traversed
    /// alias cycle, or arithmetic/host-size overflow. An unrelated nonliteral array also refuses
    /// the plan.
    /// No diagnostic distinguishes these causes; callers retain their ordinary refusal path.
    ///
    /// # Panics
    /// Panics on out-of-range visited type/index IDs in `types`. Type/index alias graphs must
    /// be acyclic, and the function must use that arena. This does not validate arbitrary MIR.
    #[must_use]
    pub fn for_function(function: &MirFunction, types: &TypeTable) -> Option<Self> {
        let aliases = direct_slot_aliases(function);
        let mut indices = FxHashMap::default();
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Construct {
                    destination,
                    aggregate,
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(aggregate.kind, MirAggregateKind::Array) {
                    continue;
                }
                // Treat every array as a prospective coordinate carrier: an unsupported list
                // cannot silently survive as an untracked runtime value on this admission path.
                let slot = MirSlot::from_place(destination)?;
                let values = literal_array_values(&aggregate.fields)?;
                indices.insert(resolve_slot(slot, &aliases)?, values);
            }
        }

        let returned_output = returned_tensor_slot(function, types, &aliases)?;
        let output_dims = tensor_shape(slot_ty(function, returned_output)?, types)?;
        let output_elements = output_dims
            .iter()
            .try_fold(1_u64, |count, dim| count.checked_mul(*dim))?;
        let mut get_results = FxHashSet::default();
        let mut set_offsets = FxHashSet::default();
        let mut access_count = 0_usize;
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { destination, call } = &statement.kind else {
                    continue;
                };
                let MirIntrinsic::Collection(
                    op @ (MirCollectionOp::TensorGet | MirCollectionOp::TensorSet),
                ) = call.intrinsic
                else {
                    continue;
                };
                access_count += 1;
                let offset = literal_call_offset(function, call, types, &aliases, &indices)?;
                if let MirCollectionOp::TensorGet = op {
                    let destination = MirSlot::from_place(destination.as_ref()?)?;
                    get_results.insert(resolve_slot(destination, &aliases)?);
                } else {
                    // Only writes to the returned carrier can establish its output coverage;
                    // a write to a separate tensor must not contribute an offset.
                    let receiver =
                        resolve_slot(MirSlot::from_operand(call.args.first()?)?, &aliases)?;
                    if receiver != returned_output || offset >= output_elements {
                        return None;
                    }
                    set_offsets.insert(offset);
                }
            }
        }
        // Deduplication permits overwrites but not holes. This compares the union of stored
        // writes, not the writes executed on each control-flow path.
        if access_count == 0
            || set_offsets.len() != usize::try_from(output_elements).ok()?
            || !(0..output_elements).all(|offset| set_offsets.contains(&offset))
        {
            return None;
        }
        if !index_uses_are_exact(function, &aliases, &indices)
            || !get_uses_are_exact(function, &aliases, &get_results)
        {
            return None;
        }
        Some(Self {
            aliases,
            indices,
            get_results,
            returned_output,
            output_elements,
        })
    }

    /// Follow the collected direct-copy chain to its final storage slot.
    ///
    /// Unmapped IDs resolve to themselves, even if undeclared; `None` means an alias cycle.
    /// Resolution is not a reaching-definition query and does not observe assignment order.
    #[must_use]
    pub fn resolve_slot(&self, slot: MirSlot) -> Option<MirSlot> {
        resolve_slot(slot, &self.aliases)
    }

    /// Whether a whole place resolves to a collected literal coordinate-array slot.
    ///
    /// Projections, cyclic aliases, and unrecorded slots return `false`. This classifies a
    /// carrier, not whether it has the right rank for any particular access.
    #[must_use]
    pub fn is_index_slot(&self, place: &MirPlace) -> bool {
        MirSlot::from_place(place)
            .and_then(|slot| self.resolve_slot(slot))
            .is_some_and(|slot| self.indices.contains_key(&slot))
    }

    /// Whether a slot resolves to a recognized tensor-get destination.
    ///
    /// Copies share the classification; unknown slots and cyclic aliases return `false`.
    /// No particular get, payload type, or later coalesce is identified by this predicate.
    #[must_use]
    pub fn is_get_slot(&self, slot: MirSlot) -> bool {
        self.resolve_slot(slot)
            .is_some_and(|slot| self.get_results.contains(&slot))
    }

    /// Recompute a checked row-major element offset from the call's first two arguments.
    ///
    /// `function` and `types` must be the unchanged inputs used to build this plan. The receiver
    /// must resolve to a concrete tensor and argument one to a recorded coordinate carrier.
    /// Returns `None` for missing arguments/declarations, unsupported shapes/carriers, cyclic
    /// aliases, rank mismatch, out-of-bounds coordinates, or `u64` arithmetic overflow.
    /// The intrinsic tag, remaining arguments, and membership in the scanned calls are not
    /// checked here; callers must ensure this is a tensor get/set call they intend to lower.
    ///
    /// # Panics
    /// Panics on out-of-range visited type/index IDs. Alias/index graphs must be acyclic.
    #[must_use]
    pub fn literal_offset(
        &self,
        function: &MirFunction,
        call: &MirRuntimeCall,
        types: &TypeTable,
    ) -> Option<u64> {
        literal_call_offset(function, call, types, &self.aliases, &self.indices)
    }

    /// Return the resolved tensor slot common to the analyzed value-bearing returns.
    ///
    /// The ID belongs to the original function; this does not prove that every path returns it.
    #[must_use]
    pub fn returned_output(&self) -> MirSlot {
        self.returned_output
    }

    /// Return the output shape's checked product in logical elements, not bytes.
    ///
    /// Rank zero has product one; a zero extent yields zero. This is a static shape fact,
    /// not a count of writes guaranteed to execute on every path.
    #[must_use]
    pub fn output_elements(&self) -> u64 {
        self.output_elements
    }
}

/// Accept only ordered integer operands: evaluating expressions or spreads would turn a
/// compile-time coordinate carrier into an unsupported runtime list. Empty rank-zero lists pass.
fn literal_array_values(fields: &MirAggregateFields) -> Option<Vec<u64>> {
    let MirAggregateFields::Ordered(items) = fields else {
        return None;
    };
    items
        .iter()
        .map(|item| match item {
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(value))) => {
                u64::try_from(*value).ok()
            }
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::UInt(value))) => {
                Some(*value)
            }
            MirAggregateItem::Operand(_) | MirAggregateItem::Spread(_) => None,
        })
        .collect()
}

/// Collect whole-slot operand copies, with the last stored copy winning per destination.
/// Noncopy writes do not kill mappings; this is a structural shortcut, not dataflow analysis.
fn direct_slot_aliases(function: &MirFunction) -> FxHashMap<MirSlot, MirSlot> {
    let mut aliases = FxHashMap::default();
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            let Some(destination) = MirSlot::from_place(place) else {
                continue;
            };
            let MirValueKind::Operand(source) = &value.kind else {
                continue;
            };
            let Some(source) = MirSlot::from_operand(source) else {
                continue;
            };
            aliases.insert(destination, source);
        }
    }
    aliases
}

/// Bound transitive traversal with a visited set so self-copies and longer cycles refuse
/// rather than hang. No declaration lookup is needed to resolve an unmapped terminal slot.
fn resolve_slot(mut slot: MirSlot, aliases: &FxHashMap<MirSlot, MirSlot>) -> Option<MirSlot> {
    let mut seen = FxHashSet::default();
    while let Some(next) = aliases.get(&slot).copied() {
        if !seen.insert(slot) {
            return None;
        }
        slot = next;
    }
    Some(slot)
}

/// Find a slot declaration by ID, preferring parameters over locals; sparse IDs are not indices.
/// Missing declarations refuse the plan rather than selecting a tensor type by guesswork.
fn slot_ty(function: &MirFunction, slot: MirSlot) -> Option<MirType> {
    match slot {
        MirSlot::Local(local) => function
            .params
            .iter()
            .find(|param| param.local == local)
            .map(|param| param.ty)
            .or_else(|| {
                function
                    .locals
                    .iter()
                    .find(|entry| entry.id == local)
                    .map(|entry| entry.ty)
            }),
        MirSlot::Temp(temp) => function
            .temps
            .iter()
            .find(|entry| entry.id == temp)
            .map(|entry| entry.ty),
    }
}

/// Peel type aliases and require concrete nonnegative dimensions fitting the shared `i64`
/// shape representation, then convert to unsigned coordinates. This imposes no positive-rank rule.
fn tensor_shape(ty: MirType, types: &TypeTable) -> Option<Vec<u64>> {
    let mut semantic = ty.semantic_id();
    loop {
        match types.get(semantic) {
            Type::Alias(_, inner) => semantic = *inner,
            Type::Tensor(_, shape) => {
                return i64s_from_literal_index(*shape, types)?
                    .into_iter()
                    .map(u64::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .ok();
            }
            _ => return None,
        }
    }
}

/// Require at least one value-bearing return, all naming the same alias-resolved tensor.
/// Other terminators are ignored here; neither reachability nor return-type agreement is proved.
fn returned_tensor_slot(
    function: &MirFunction,
    types: &TypeTable,
    aliases: &FxHashMap<MirSlot, MirSlot>,
) -> Option<MirSlot> {
    let mut returned = None;
    for block in &function.blocks {
        let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
            continue;
        };
        let slot = resolve_slot(MirSlot::from_operand(operand)?, aliases)?;
        tensor_shape(slot_ty(function, slot)?, types)?;
        if returned.replace(slot).is_some_and(|prior| prior != slot) {
            return None;
        }
    }
    returned
}

/// Use logical row-major recurrence, checking each axis before multiplying/adding. Matching
/// rank prevents partial coordinates from being mistaken for a complete tensor element access.
fn literal_call_offset(
    function: &MirFunction,
    call: &MirRuntimeCall,
    types: &TypeTable,
    aliases: &FxHashMap<MirSlot, MirSlot>,
    indices: &FxHashMap<MirSlot, Vec<u64>>,
) -> Option<u64> {
    let receiver = resolve_slot(MirSlot::from_operand(call.args.first()?)?, aliases)?;
    let dims = tensor_shape(slot_ty(function, receiver)?, types)?;
    let index = resolve_slot(MirSlot::from_operand(call.args.get(1)?)?, aliases)?;
    let coordinates = indices.get(&index)?;
    if coordinates.len() != dims.len() {
        return None;
    }
    coordinates
        .iter()
        .zip(dims)
        .try_fold(0_u64, |offset, (coordinate, dim)| {
            if *coordinate >= dim {
                None
            } else {
                offset.checked_mul(dim)?.checked_add(*coordinate)
            }
        })
}

/// Restrict observed index-slot reads to alias copies and argument one of tensor get/set.
/// Projected reads still count as base-slot reads so a carrier cannot escape by projection.
fn index_uses_are_exact(
    function: &MirFunction,
    aliases: &FxHashMap<MirSlot, MirSlot>,
    indices: &FxHashMap<MirSlot, Vec<u64>>,
) -> bool {
    let index_slots = indices.keys().copied().collect::<FxHashSet<_>>();
    function.blocks.iter().all(|block| {
        block.statements.iter().all(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let is_alias = matches!(&value.kind, MirValueKind::Operand(source)
                    if MirSlot::from_place(place).is_some_and(|dest| resolve_slot(dest, aliases).is_some_and(|slot| indices.contains_key(&slot)))
                    && MirSlot::from_operand(source).is_some_and(|source| resolve_slot(source, aliases).is_some_and(|slot| indices.contains_key(&slot))));
                is_alias || !value_reads_slots(&value.kind, aliases, &index_slots)
            }
            MirStatementKind::RuntimeCall { call, .. } => call.args.iter().enumerate().all(|(position, operand)| {
                let is_index = operand_base_slot(operand)
                    .and_then(|slot| resolve_slot(slot, aliases))
                    .is_some_and(|slot| indices.contains_key(&slot));
                !is_index
                    || (position == 1
                        && matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorGet | MirCollectionOp::TensorSet)))
            }),
            MirStatementKind::Construct { aggregate, .. } => !aggregate
                .fields
                .operands()
                .into_iter()
                .any(|operand| operand_resolves_into(operand, aliases, &index_slots)),
            MirStatementKind::Call { args, .. } => !args
                .iter()
                .any(|operand| operand_resolves_into(operand, aliases, &index_slots)),
        }) && !terminator_reads_set(&block.terminator.kind, aliases, &index_slots)
    })
}

/// Permit get-result copies and coalescing only on the optional-value side. A get in the
/// fallback would still need a runtime option representation, which this subset cannot provide.
fn get_uses_are_exact(
    function: &MirFunction,
    aliases: &FxHashMap<MirSlot, MirSlot>,
    gets: &FxHashSet<MirSlot>,
) -> bool {
    function.blocks.iter().all(|block| {
        block.statements.iter().all(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                let is_alias = matches!(&value.kind, MirValueKind::Operand(source)
                    if MirSlot::from_place(place).is_some_and(|dest| resolve_slot(dest, aliases).is_some_and(|slot| gets.contains(&slot)))
                    && MirSlot::from_operand(source).is_some_and(|source| resolve_slot(source, aliases).is_some_and(|slot| gets.contains(&slot))));
                let is_coalesce = matches!(&value.kind, MirValueKind::Option(MirOptionOp::Coalesce { value, fallback })
                    if operand_resolves_into(value, aliases, gets)
                    && !operand_resolves_into(fallback, aliases, gets));
                is_alias || is_coalesce || !value_reads_slots(&value.kind, aliases, gets)
            }
            MirStatementKind::RuntimeCall { call, .. } => !call
                .args
                .iter()
                .any(|operand| operand_resolves_into(operand, aliases, gets)),
            MirStatementKind::Construct { aggregate, .. } => !aggregate
                .fields
                .operands()
                .into_iter()
                .any(|operand| operand_resolves_into(operand, aliases, gets)),
            MirStatementKind::Call { args, .. } => !args
                .iter()
                .any(|operand| operand_resolves_into(operand, aliases, gets)),
        }) && !terminator_reads_set(&block.terminator.kind, aliases, gets)
    })
}

/// Inspect storage-bearing operands of a value without chasing other value IDs. This relies
/// on MIR value ordering being checked separately; it is not an expression dependency closure.
fn value_reads_slots(
    value: &MirValueKind,
    aliases: &FxHashMap<MirSlot, MirSlot>,
    slots: &FxHashSet<MirSlot>,
) -> bool {
    match value {
        MirValueKind::Operand(operand)
        | MirValueKind::Unary { operand, .. }
        | MirValueKind::TensorExtent {
            tensor: operand, ..
        } => operand_resolves_into(operand, aliases, slots),
        MirValueKind::Binary { lhs, rhs, .. } => {
            operand_resolves_into(lhs, aliases, slots) || operand_resolves_into(rhs, aliases, slots)
        }
        MirValueKind::Option(op) => match op {
            MirOptionOp::Some(value)
            | MirOptionOp::IsNil(value)
            | MirOptionOp::IsNotNil(value)
            | MirOptionOp::Unwrap { value, .. } => operand_resolves_into(value, aliases, slots),
            MirOptionOp::Coalesce { value, fallback } => {
                operand_resolves_into(value, aliases, slots)
                    || operand_resolves_into(fallback, aliases, slots)
            }
            MirOptionOp::Chain { base, .. } => operand_resolves_into(base, aliases, slots),
            MirOptionOp::None => false,
        },
        MirValueKind::Closure(closure) => {
            operand_resolves_into(&closure.environment, aliases, slots)
        }
    }
}

/// Include projected places in escape detection, unlike whole-carrier construction/extraction.
/// Constants and computed value IDs have no storage base directly visible to this query.
fn operand_base_slot(operand: &MirOperand) -> Option<MirSlot> {
    match operand {
        MirOperand::Place(place) => Some(match place.base {
            MirPlaceBase::Local(local) => MirSlot::Local(local),
            MirPlaceBase::Temp(temp) => MirSlot::Temp(temp),
        }),
        MirOperand::Temp(temp) => Some(MirSlot::Temp(*temp)),
        MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

/// Test a directly visible storage base against an alias-normalized tracked set.
/// Cyclic aliases cannot establish membership and are treated as an unrecognized read.
fn operand_resolves_into(
    operand: &MirOperand,
    aliases: &FxHashMap<MirSlot, MirSlot>,
    slots: &FxHashSet<MirSlot>,
) -> bool {
    operand_base_slot(operand)
        .and_then(|slot| resolve_slot(slot, aliases))
        .is_some_and(|slot| slots.contains(&slot))
}

/// Prevent tracked carriers from becoming return values, branch selectors, or try-call
/// arguments. Destinations and control-flow targets are writes/edges, not reads in this check.
fn terminator_reads_set(
    terminator: &MirTerminatorKind,
    aliases: &FxHashMap<MirSlot, MirSlot>,
    slots: &FxHashSet<MirSlot>,
) -> bool {
    match terminator {
        MirTerminatorKind::Return(Some(operand))
        | MirTerminatorKind::ReturnError(operand)
        | MirTerminatorKind::Branch {
            condition: operand, ..
        }
        | MirTerminatorKind::Switch { value: operand, .. } => {
            operand_resolves_into(operand, aliases, slots)
        }
        MirTerminatorKind::TryCall { args, .. } => args
            .iter()
            .any(|operand| operand_resolves_into(operand, aliases, slots)),
        MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable
        | MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread => false,
    }
}
