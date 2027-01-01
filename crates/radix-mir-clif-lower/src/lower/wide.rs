//! Wide-carrier integer lowering between MIR values and the native runtime ABI.
//!
//! The parent `lower.rs` dispatches integer arithmetic here when the result has a cap type
//! (`int`, `i64`, or `u64`) or an operand already uses CLIF `I128`. The intended exact interval is
//! `[-2^63, 2^64 - 1]`: an intermediate can exceed `i64::MAX` without immediately becoming a slot
//! overflow. Typed store policies and checked narrow-carrier operations remain in the parent;
//! this file does not change semantic types or decide whether a value fits a declared slot.
//!
//! Inputs are function-local CLIF integer values in `I64` or `I128`, assumed to lie in the exact
//! interval, plus MIR types from the matching table for temporary selection. `Rep::Int` alone does
//! not identify the carrier: `is_wide` reads the CLIF data-flow type. `wide_temps` selects
//! arithmetic-only temporary candidates; function setup excludes shared cells and environments
//! before declaring `I128` slots. Integer locals and other integer slots retain the `I64` carrier.
//! `scalar_wide` in the parent preserves intermediates; `scalar` narrows for consumers needing
//! `I64`.
//!
//! Emission updates the current function's `narrow` provenance set and tracks known-huge unsigned
//! literals that cannot be narrowed into mutable ABI slots. It may declare runtime imports and
//! trap-text data. The hidden arena must already be bound before runtime-call emission. Inline
//! explicit guards or bounds proofs; general multiplication and division use the two-half ABI in
//! `abi.rs` and helpers in `runtime/clif/src/lib.rs`. Runtime division returns without a local
//! range guard; see `wide_arithmetic` for that path's current limitation. A runtime high-half
//! result uses process-global state and must be consumed before another wide call.
//!
//! Unsupported operations and import/emission failures return `Decline` without diagnostics or
//! rollback. Runtime checks trap when the generated program executes, not while lowering. No files
//! are written and no tools or generated code run here. Callers abandon a declined function; the
//! enclosing lowerer seals any blocks created by guards.

use handroll::FxHashSet;

use super::{
    BitsWidth, Decline, FunctionLower, InstBuilder, IntCC, Lowered, MirBinOp, MirCallee,
    MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand,
    MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirStatementKind, MirTempId,
    MirTerminatorKind, MirType, MirUnOp, MirValueId, MirValueKind, NumericWidth, Primitive, Rep,
    RuntimeSymbol, Slot, Type, TypeTable, Value, abi, closure, rep_of, resolve, trap_text, types,
};
use radix_runtime_contract::trap::Trap;

/// Inclusive lower bound of the intended exact interval, the union of `i64` and `u64` ranges.
const EXACT_MIN: i128 = i64::MIN as i128;
/// Inclusive upper bound of the intended exact interval; representable in `i128`, not in `i64`.
const EXACT_MAX: i128 = u64::MAX as i128;

/// Test whether a semantic type selects cap-width integer arithmetic.
///
/// Bare host integers and sized `i64`/`u64` select the wide path because intermediates can leave `i64`
/// while staying exact. Narrower integer types and modular/saturating words return false, although
/// the parent can still route an already-wide operand here. Alias chains are resolved; layout IDs
/// are not consulted. `ty` must belong to `table`; an invalid semantic ID can panic in lookup.
pub(super) fn cap_int(table: &TypeTable, ty: MirType) -> bool {
    matches!(
        resolve(table, ty.semantic_id()),
        Type::Primitive(primitive) if super::bare_integer(*primitive).is_some()
    ) || matches!(
        resolve(table, ty.semantic_id()),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I64 | NumericWidth::U64)
            // A saturating 64-bit successor at its maximum is an exact value its store clamps,
            // and the saturating `u64` word keeps its clamp endpoint `u64::MAX` whole.
            | Type::SaturatingWord(NumericWidth::I64 | NumericWidth::U64)
    )
}

/// Recognize integer arithmetic and bit operations that produce an integer, not a comparison.
///
/// This classification emits nothing and is independent of operand types. `wide_temps` combines
/// it with declared types; the parent's integer dispatch combines it with the cap/carrier test.
/// False means another dispatch path is needed, such as `wide_compare`, not necessarily refusal.
pub(super) fn arithmetic(op: MirBinOp) -> bool {
    matches!(
        op.without_word_route(),
        MirBinOp::Add
            | MirBinOp::Sub
            | MirBinOp::Mul
            | MirBinOp::Div
            | MirBinOp::Mod
            | MirBinOp::BitAnd
            | MirBinOp::BitOr
            | MirBinOp::BitXor
            | MirBinOp::Shl
            | MirBinOp::Shr
    )
}

/// Whether a conversion reads a raw 64-bit pattern or a byte list as `u64`, whose upper half no
/// `i64` carries.
fn bits_to_u64(table: &TypeTable, conversion: &radix_mir_core::MirConversion) -> bool {
    let target_is_u64 = super::is_trapping_u64(resolve(table, conversion.target_ty.semantic_id()));
    conversion.store.is_none()
        && ((matches!(
            resolve(table, conversion.source_ty.semantic_id()),
            Type::Bits(BitsWidth::B64)
        ) && target_is_u64)
            || super::bytes_u64_read(
                table,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            )
            || (matches!(
                resolve(table, conversion.source_ty.semantic_id()),
                Type::Primitive(Primitive::String | Primitive::Ascii)
            ) && target_is_u64))
}

/// A decimal/other-radix text parsed into a full-range `u64` exact carrier.
fn text_to_u64(table: &TypeTable, conversion: &radix_mir_core::MirConversion) -> bool {
    conversion.store.is_none()
        && matches!(
            resolve(table, conversion.source_ty.semantic_id()),
            Type::Primitive(Primitive::String)
        )
        && super::is_trapping_u64(resolve(table, conversion.target_ty.semantic_id()))
}

/// Whether a conversion preserves the full value of a modular `u64` in an exact `u64` slot.
fn wrapping_u64_to_u64(table: &TypeTable, conversion: &radix_mir_core::MirConversion) -> bool {
    conversion.store.is_none()
        && super::wrapping_u64_to_u64(
            table,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        )
}

/// Whether a statement converts the tracked exact `u64` to a trapping integer or the unbounded
/// integer: a consumer that keeps the full value, so it ends the exact flow without narrowing it.
fn exact_u64_consumer(
    table: &TypeTable,
    statement: &radix_mir_core::MirStatement,
    slots: &handroll::FxHashSet<Slot>,
    values: &handroll::FxHashSet<MirValueId>,
) -> bool {
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        return false;
    };
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        return false;
    };
    if conversion.store.is_some()
        || call.args.len() != 1
        || (super::u64_to_trapping_int(
            table,
            conversion.source_ty.semantic_id(),
            conversion.target_ty.semantic_id(),
        )
        .is_none()
            && !u64_to_unbounded_int(table, conversion)
            && !super::u64_value_conversion(
                table,
                conversion.source_ty.semantic_id(),
                conversion.target_ty.semantic_id(),
            ))
    {
        return false;
    }
    // A recovery that reads the tracked value would be a second consumer.
    let mut recovery = TrackedReads {
        slots,
        values,
        hit: false,
    };
    if let Some(operand) = &conversion.recovery {
        radix_mir_core::visit::MirVisitor::visit_operand(&mut recovery, operand);
    }
    !recovery.hit
}

/// Whether a conversion hands the exact `u64` to the unbounded integer, whose lowering reads the
/// wide carrier whole, so the conversion consumes the exact value without narrowing it.
fn u64_to_unbounded_int(table: &TypeTable, conversion: &radix_mir_core::MirConversion) -> bool {
    matches!(
        resolve(table, conversion.target_ty.semantic_id()),
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf)
            | Type::ModularWord(NumericWidth::Inf)
            | Type::SaturatingWord(NumericWidth::Inf)
    )
}

/// Whether a runtime call is a checked store of a `u64` or wide integer into a slot carried as `u64` (`c ↑`).
fn u64_store_convert(table: &TypeTable, call: &radix_mir_core::MirRuntimeCall) -> bool {
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        return false;
    };
    let source_wide = matches!(
        resolve(table, conversion.source_ty.semantic_id()),
        Type::SizedNumeric(Primitive::Int, w)
            | Type::ModularWord(w)
            | Type::SaturatingWord(w)
            | Type::RangedInt { width: w, .. }
            | Type::WitnessRangedInt { width: w, .. }
            if w.is_wide_int()
    );
    conversion.store.is_some()
        && call.args.len() == 1
        && (is_u64_sized(table, conversion.source_ty) || source_wide)
        && is_u64_carried(table, conversion.target_ty)
}

/// Whether a type holds an exact `u64`: bare unsigned, sized `u64`, or its saturating word, whose
/// clamp endpoint `u64::MAX` still exceeds `i64::MAX`.
fn is_u64_carried(table: &TypeTable, ty: MirType) -> bool {
    is_u64_sized(table, ty)
        || matches!(
            resolve(table, ty.semantic_id()),
            Type::SaturatingWord(NumericWidth::U64)
        )
}

/// Whether a type is bare unsigned or sized `u64`, needing more than the `i64` carrier.
pub(super) fn is_u64_sized(table: &TypeTable, ty: MirType) -> bool {
    super::is_trapping_u64(resolve(table, ty.semantic_id()))
}

/// The call flows that need explicit tracking to preserve an exact `u64` pattern.
///
/// The native ABI carries `u64` as its 64-bit pattern, including values above `i64::MAX`.
/// These facts additionally track bit-pattern producers and their consumers through checked
/// conversions and exact arithmetic, where not every intermediate has a `u64` type.
#[derive(Debug, Default)]
pub(crate) struct PatternFacts {
    /// Functions returning an exact `u64` as its pattern.
    pub(super) returns: handroll::FxHashSet<MirFunctionId>,
    /// `(function, parameter index)` pairs that take the pattern of an exact `u64`.
    pub(super) params: handroll::FxHashSet<(MirFunctionId, usize)>,
    /// Definition calls resolve only when exactly one body has that source.
    definitions: handroll::FxHashMap<radix_hir::DefId, Option<MirFunctionId>>,
}

impl PatternFacts {
    /// Whether `function` returns its result as an exact `u64` pattern.
    pub(super) fn returns(&self, function: MirFunctionId) -> bool {
        self.returns.contains(&function)
    }

    /// Whether `function` takes parameter `index` as an exact `u64` pattern.
    pub(super) fn param(&self, function: MirFunctionId, index: usize) -> bool {
        self.params.contains(&(function, index))
    }
}

/// The exact-value plan for a function's `b64 ↦ u64` conversions, with the temporaries that stay
/// `I128` (`wide_temps`) and, when every conversion's flow stays exact, the slots of the plan.
///
/// A raw 64-bit pattern read as `u64` can exceed `i64::MAX`, so the conversion is admitted only
/// where `bit_pattern_flow` shows the value reaches nothing that would narrow it. The plan
/// is void if one of its slots is a parameter, a closure cell or an environment slot, none of
/// which can be declared `I128`. A function with no such conversion has an empty plan.
pub(super) fn bit_pattern_plan(
    table: &TypeTable,
    function: &MirFunction,
    cells: &FxHashSet<Slot>,
    environments: &FxHashSet<Slot>,
    environment_local: Option<MirLocalId>,
    facts: &PatternFacts,
    may_return: bool,
) -> (FxHashSet<MirTempId>, Option<FxHashSet<Slot>>) {
    let destinations = bit_pattern_destinations(table, function, facts);
    let wide_temps = wide_temps(table, function, &destinations.clone().unwrap_or_default());
    let plan = destinations
        .and_then(|destinations| {
            bit_pattern_flow(
                table,
                function,
                &destinations,
                &wide_temps,
                facts,
                may_return,
                None,
            )
        })
        .filter(|plan| {
            plan.iter().all(|slot| {
                !cells.contains(slot)
                    && !environments.contains(slot)
                    && match slot {
                        Slot::Local(id) => {
                            !function.params.iter().any(|param| param.local == *id)
                                && environment_local != Some(*id)
                        }
                        Slot::Temp(_) => true,
                    }
            })
        });
    (wide_temps, plan)
}

/// Whether every `b64 ↦ u64` conversion in `function` keeps an exact flow, as lowering will plan
/// it; the capability pass uses this to name the conversion a gap only where lowering declines it.
pub(crate) fn bit_pattern_admitted(
    table: &TypeTable,
    function: &MirFunction,
    facts: &PatternFacts,
) -> bool {
    if bit_pattern_destinations(table, function, facts).is_some_and(|found| found.is_empty()) {
        return true;
    }
    let (cells, environments) = closure::construction_slots(function);
    bit_pattern_plan(
        table,
        function,
        &cells,
        &environments,
        None,
        facts,
        facts.returns(function.id),
    )
    .1
    .is_some()
}

impl PatternFacts {
    /// Collect the functions of `program` that pass an exact `u64` as its pattern.
    ///
    /// A parameter qualifies when its reads stay in checked conversions or a proven exact return
    /// flow. A return qualifies when it is an exact flow of a conversion, byte-list read, or
    /// returned `u64` shift. Callers that cannot keep the result exact decline instead.
    pub(crate) fn of_program(table: &TypeTable, program: &MirProgram) -> Self {
        let mut facts = Self::default();
        for function in &program.functions {
            if let Some(source) = function.source {
                facts
                    .definitions
                    .entry(source)
                    .and_modify(|id| *id = None)
                    .or_insert(Some(function.id));
            }
        }
        for function in &program.functions {
            let (cells, _) = closure::construction_slots(function);
            for index in 0..function.params.len() {
                if u64_pattern_param(table, function, index, &cells) {
                    facts.params.insert((function.id, index));
                }
            }
        }
        // Direct-call results can themselves be returned by wrappers. Grow the set from
        // independently proven sources until no further wrapper can be proven exact.
        loop {
            let mut changed = false;
            for function in &program.functions {
                if facts.returns(function.id)
                    || function.is_generator
                    || !is_u64_sized(table, function.return_ty)
                {
                    continue;
                }
                let (cells, environments) = closure::construction_slots(function);
                let (_, plan) =
                    bit_pattern_plan(table, function, &cells, &environments, None, &facts, true);
                if plan.is_some_and(|plan| returns_tracked(function, &plan)) {
                    changed |= facts.returns.insert(function.id);
                }
            }
            if !changed {
                break;
            }
        }
        // Returning a tracked exact value also allows parameters whose entire
        // use graph stays in the same exact arithmetic and return flow.
        for function in &program.functions {
            if !facts.returns(function.id) {
                continue;
            }
            let (cells, environments) = closure::construction_slots(function);
            let destinations =
                bit_pattern_destinations(table, function, &facts).unwrap_or_default();
            let temps = wide_temps(table, function, &destinations);
            let (_, base_plan) =
                bit_pattern_plan(table, function, &cells, &environments, None, &facts, true);
            let Some(base_plan) = base_plan else {
                continue;
            };
            for (index, param) in function.params.iter().enumerate() {
                let slot = Slot::Local(param.local);
                if matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref)
                    && is_u64_sized(table, param.ty)
                    && !cells.contains(&slot)
                    && !environments.contains(&slot)
                    && function.blocks.iter().all(|block| {
                        let writes = |place: &MirPlace| FunctionLower::base_slot(place) == slot;
                        block
                            .statements
                            .iter()
                            .all(|statement| match &statement.kind {
                                MirStatementKind::Assign { place, .. } => !writes(place),
                                MirStatementKind::Call { destination, .. }
                                | MirStatementKind::RuntimeCall { destination, .. } => {
                                    !destination.as_ref().is_some_and(writes)
                                }
                                MirStatementKind::Construct { destination, .. } => {
                                    !writes(destination)
                                }
                            })
                            && !matches!(&block.terminator.kind,
                            MirTerminatorKind::TryCall { destination, error_place, .. }
                                if destination.as_ref().is_some_and(writes) || writes(error_place))
                            && !matches!(&block.terminator.kind,
                            MirTerminatorKind::Return(Some(MirOperand::Place(place))) if writes(place))
                    })
                    && bit_pattern_flow(
                        table,
                        function,
                        &destinations,
                        &temps,
                        &facts,
                        true,
                        Some(slot),
                    )
                    .is_some_and(|plan| {
                        plan.iter().all(|tracked| {
                            (*tracked == slot || base_plan.contains(tracked))
                                && !cells.contains(tracked)
                                && !environments.contains(tracked)
                                && match tracked {
                                    Slot::Local(id) if *tracked != slot => {
                                        !function.params.iter().any(|param| param.local == *id)
                                    }
                                    _ => true,
                                }
                        })
                    })
                {
                    facts.params.insert((function.id, index));
                }
            }
        }
        facts
    }
}

/// The callee of a direct call, when the call names one.
fn direct_callee(callee: &MirCallee, facts: &PatternFacts) -> Option<MirFunctionId> {
    match callee {
        MirCallee::Function(id) => Some(*id),
        MirCallee::Definition { source, type_args } if type_args.is_empty() => {
            facts.definitions.get(source).copied().flatten()
        }
        _ => None,
    }
}

/// Whether every tracked argument of a direct call lands on a parameter that takes the exact
/// value as its pattern, with the callee operand itself reading nothing tracked.
fn pattern_call_consumer(
    callee: &MirCallee,
    args: &[MirOperand],
    slots: &handroll::FxHashSet<Slot>,
    values: &handroll::FxHashSet<MirValueId>,
    facts: &PatternFacts,
) -> bool {
    let Some(id) = direct_callee(callee, facts) else {
        return false;
    };
    args.iter().enumerate().all(|(index, arg)| {
        let mut reads = TrackedReads {
            slots,
            values,
            hit: false,
        };
        radix_mir_core::visit::MirVisitor::visit_operand(&mut reads, arg);
        !reads.hit || (facts.param(id, index) && !matches!(arg, MirOperand::Constant(_)))
    })
}

/// Whether any value returned by `function` is one of the tracked exact slots.
pub(super) fn returns_tracked(function: &MirFunction, slots: &handroll::FxHashSet<Slot>) -> bool {
    let values = handroll::FxHashSet::default();
    function.blocks.iter().any(|block| {
        let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
            return false;
        };
        let mut reads = TrackedReads {
            slots,
            values: &values,
            hit: false,
        };
        radix_mir_core::visit::MirVisitor::visit_operand(&mut reads, operand);
        reads.hit
    })
}

/// Whether a by-value `u64` parameter is read only by range-checked conversions to an integer,
/// never written, so its pattern can be zero-extended at each read.
pub(super) fn u64_pattern_param(
    table: &TypeTable,
    function: &MirFunction,
    index: usize,
    cells: &handroll::FxHashSet<Slot>,
) -> bool {
    let Some(param) = function.params.get(index) else {
        return false;
    };
    if !matches!(param.mode, MirParamMode::Owned | MirParamMode::Ref)
        || function.is_generator
        || !is_u64_sized(table, param.ty)
    {
        return false;
    }
    let slot = Slot::Local(param.local);
    if cells.contains(&slot) {
        return false;
    }
    let slots: handroll::FxHashSet<Slot> = std::iter::once(slot).collect();
    let values = handroll::FxHashSet::default();
    let writes = |place: &MirPlace| FunctionLower::base_slot(place) == slot;
    for block in &function.blocks {
        for statement in &block.statements {
            let destination = match &statement.kind {
                MirStatementKind::Assign { place, .. } => Some(place),
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                MirStatementKind::Construct { destination, .. } => Some(destination),
            };
            if destination.is_some_and(writes) {
                return false;
            }
            let mut reads = TrackedReads {
                slots: &slots,
                values: &values,
                hit: false,
            };
            radix_mir_core::visit::MirVisitor::visit_stmt(&mut reads, statement);
            if reads.hit && !exact_u64_consumer(table, statement, &slots, &values) {
                return false;
            }
        }
        let mut reads = TrackedReads {
            slots: &slots,
            values: &values,
            hit: false,
        };
        radix_mir_core::visit::MirVisitor::visit_terminator(&mut reads, &block.terminator);
        if reads.hit {
            return false;
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
            && (destination.as_ref().is_some_and(writes) || writes(error_place))
        {
            return false;
        }
    }
    true
}

/// Exact conversion, pattern-call, and returned-shift destinations, or `None` for a
/// destination the exact-value flow cannot hold (no destination, a local or a projected place).
///
/// Empty means the function has no such source. The destinations feed [`wide_temps`], which
/// then keeps those temporaries exact instead of removing runtime-call definitions.
pub(super) fn bit_pattern_destinations(
    table: &TypeTable,
    function: &MirFunction,
    facts: &PatternFacts,
) -> Option<handroll::FxHashSet<MirTempId>> {
    let mut destinations = handroll::FxHashSet::default();
    // A returned u64 shift can also produce a value above i64::MAX. Track its
    // result through the same checked pattern ABI used by wide conversions.
    if is_u64_sized(table, function.return_ty) {
        for block in &function.blocks {
            let MirTerminatorKind::Return(Some(MirOperand::Temp(id))) = &block.terminator.kind
            else {
                continue;
            };
            if block.statements.iter().any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Assign { place, value }
                        if place.base == MirPlaceBase::Temp(*id)
                            && place.projections.is_empty()
                            && matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Shl, .. })
                )
            }) {
                destinations.insert(*id);
            }
        }
    }
    let mut track = |destination: &Option<MirPlace>| match destination {
        Some(MirPlace {
            base: MirPlaceBase::Temp(id),
            projections,
        }) if projections.is_empty() => {
            destinations.insert(*id);
            true
        }
        _ => false,
    };
    for block in &function.blocks {
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::RuntimeCall { destination, call } => {
                    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
                        continue;
                    };
                    if (bits_to_u64(table, conversion)
                        || wrapping_u64_to_u64(table, conversion)
                        || text_to_u64(table, conversion))
                        && !track(destination)
                    {
                        return None;
                    }
                }
                // A call returning an exact `u64` pattern defines an exact value as well.
                MirStatementKind::Call {
                    destination,
                    callee,
                    ..
                } if destination.is_some()
                    && direct_callee(callee, facts).is_some_and(|id| facts.returns(id))
                    && !track(destination) =>
                {
                    return None;
                }
                _ => {}
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            callee,
            ..
        } = &block.terminator.kind
            && destination.is_some()
            && direct_callee(callee, facts).is_some_and(|id| facts.returns(id))
            && !track(destination)
        {
            return None;
        }
    }
    Some(destinations)
}

/// Finds the operands of a statement or terminator that read a tracked exact value.
struct TrackedReads<'a> {
    slots: &'a handroll::FxHashSet<Slot>,
    values: &'a handroll::FxHashSet<MirValueId>,
    hit: bool,
}

impl radix_mir_core::visit::MirVisitor for TrackedReads<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Place(place) => {
                self.hit |= self.slots.contains(&FunctionLower::base_slot(place));
            }
            MirOperand::Temp(id) => self.hit |= self.slots.contains(&Slot::Temp(*id)),
            MirOperand::Value(id) => self.hit |= self.values.contains(id),
            MirOperand::Constant(_) => {}
        }
        radix_mir_core::visit::walk_operand(self, operand);
    }
}

/// Follows exact `u64` sources to every consumer.
///
/// A raw 64-bit pattern read as `u64` can exceed `i64::MAX`, which no `I64` slot carries. The
/// conversion is therefore admitted only when everything derived from it stays exact: it flows
/// through copies and integer arithmetic, bit and shift results (themselves tracked), arithmetic
/// into a wide (`> 64`-bit) integer handle, range-checked integer conversions, wide formatting,
/// pattern calls or an exact `u64` return. Any other consumer would narrow the value at run time,
/// so the conversion declines before execution instead of trapping on some bit patterns.
///
/// On success returns the tracked slots; the caller declares the locals among them `I128` (the
/// tracked temporaries are already in `wide_temps`). A tracked local is defined by plain
/// assignments only: no call, conversion or construction writes it.
pub(super) fn bit_pattern_flow(
    table: &TypeTable,
    function: &MirFunction,
    destinations: &handroll::FxHashSet<MirTempId>,
    wide_temps: &handroll::FxHashSet<MirTempId>,
    facts: &PatternFacts,
    may_return: bool,
    initial_slot: Option<Slot>,
) -> Option<handroll::FxHashSet<Slot>> {
    let mut slots: handroll::FxHashSet<Slot> =
        destinations.iter().map(|id| Slot::Temp(*id)).collect();
    slots.extend(initial_slot);
    let mut values: handroll::FxHashSet<MirValueId> = handroll::FxHashSet::default();
    loop {
        let (slots_before, values_before) = (slots.len(), values.len());
        for block in &function.blocks {
            for statement in &block.statements {
                let mut reads = TrackedReads {
                    slots: &slots,
                    values: &values,
                    hit: false,
                };
                radix_mir_core::visit::MirVisitor::visit_stmt(&mut reads, statement);
                if !reads.hit {
                    continue;
                }
                // A checked u64 store conversion preserves its exact value for the
                // subsequent assignment; track that result and its consumers too.
                if let MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } = &statement.kind
                    && u64_store_convert(table, call)
                    && place.projections.is_empty()
                    && let MirPlaceBase::Temp(id) = place.base
                    && let MirIntrinsic::Convert(conversion) = &call.intrinsic
                    && conversion.recovery.is_none()
                    && conversion.recovery_block.is_none()
                {
                    slots.insert(Slot::Temp(id));
                    continue;
                }
                // A range-checked conversion to an integer consumes the exact value whole.
                if exact_u64_consumer(table, statement, &slots, &values) {
                    continue;
                }
                // Reading an exact u64 as its same-width b64 pattern preserves all 64 bits.
                if wide_u64_bits_consumer(table, statement) {
                    continue;
                }
                // A wide formatter also consumes exact values without narrowing them.
                if wide_text_consumer(statement) {
                    continue;
                }
                // So does a call that takes the exact value as a pattern.
                if let MirStatementKind::Call { callee, args, .. } = &statement.kind
                    && pattern_call_consumer(callee, args, &slots, &values, facts)
                {
                    continue;
                }
                let MirStatementKind::Assign { place, value } = &statement.kind else {
                    return None;
                };
                let mut destination_reads = TrackedReads {
                    slots: &slots,
                    values: &values,
                    hit: false,
                };
                radix_mir_core::visit::MirVisitor::visit_place(&mut destination_reads, place);
                if destination_reads.hit {
                    return None;
                }
                let derived = match &value.kind {
                    // Comparisons consume the exact value and produce a boolean.
                    MirValueKind::Binary { op, .. } if is_comparison(*op) => false,
                    MirValueKind::Binary { op, .. } if arithmetic(*op) => true,
                    MirValueKind::Unary {
                        op: MirUnOp::Neg | MirUnOp::BitNot,
                        ..
                    }
                    | MirValueKind::Operand(MirOperand::Temp(_) | MirOperand::Value(_)) => true,
                    MirValueKind::Operand(MirOperand::Place(source))
                        if source.projections.is_empty() =>
                    {
                        true
                    }
                    _ => return None,
                };
                if derived {
                    if !place.projections.is_empty() {
                        // Storing an exact `u64` into a `tensor<u64, [...]>` element checks
                        // `[0, u64::MAX]` in `FunctionLower::assign` and keeps all 64 bits
                        // (including bit 63) through `write_projected`.
                        if u64_tensor_element_destination(table, function, place) {
                            continue;
                        }
                        return None;
                    }
                    // Arithmetic into a wide (`> 64`-bit) integer destination consumes the exact
                    // value whole: the operands are promoted into limbs and the handle keeps the
                    // full value, so no `I128` slot is needed and later consumers narrow it only
                    // through the limbs' checked conversions.
                    if matches!(&value.kind, MirValueKind::Binary { op, .. } if arithmetic(*op))
                        && wide_int_destination(table, function, place)
                        && matches!(resolve(table, value.ty.semantic_id()), Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int())
                    {
                        continue;
                    }
                    slots.insert(FunctionLower::base_slot(place));
                    values.insert(value.id);
                }
            }
            let mut reads = TrackedReads {
                slots: &slots,
                values: &values,
                hit: false,
            };
            radix_mir_core::visit::MirVisitor::visit_terminator(&mut reads, &block.terminator);
            if reads.hit {
                let consumed = match &block.terminator.kind {
                    // A function that returns the exact value hands over its pattern.
                    MirTerminatorKind::Return(Some(_)) => {
                        may_return && is_u64_sized(table, function.return_ty)
                    }
                    MirTerminatorKind::TryCall { callee, args, .. } => {
                        pattern_call_consumer(callee, args, &slots, &values, facts)
                    }
                    _ => false,
                };
                if !consumed {
                    return None;
                }
            }
        }
        if (slots.len(), values.len()) == (slots_before, values_before) {
            break;
        }
    }
    // Every tracked temporary keeps the exact carrier; every tracked local is written only by
    // assignments (a conversion or call result lands in an `I64` slot).
    let mut locals = handroll::FxHashSet::default();
    for slot in &slots {
        match slot {
            Slot::Temp(id) if !wide_temps.contains(id) => return None,
            Slot::Temp(_) => {}
            Slot::Local(id) => {
                locals.insert(*id);
            }
        }
    }
    for block in &function.blocks {
        for statement in &block.statements {
            let destination = match &statement.kind {
                MirStatementKind::Call { destination, .. }
                | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                MirStatementKind::Construct { destination, .. } => Some(destination),
                MirStatementKind::Assign { .. } => None,
            };
            if destination.is_some_and(
                |place| matches!(place.base, MirPlaceBase::Local(id) if locals.contains(&id)),
            ) {
                return None;
            }
        }
        if let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = &block.terminator.kind
        {
            let writes_local = |place: &MirPlace| matches!(place.base, MirPlaceBase::Local(id) if locals.contains(&id));
            if destination.as_ref().is_some_and(writes_local) || writes_local(error_place) {
                return None;
            }
        }
    }
    Some(slots)
}

/// Whether a runtime conversion exposes an exact `u64` as its same-width b64 pattern.
fn wide_u64_bits_consumer(table: &TypeTable, statement: &radix_mir_core::MirStatement) -> bool {
    let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        return false;
    };
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        return false;
    };
    conversion.store.is_none()
        && conversion.recovery.is_none()
        && call.args.len() == 1
        && super::is_trapping_u64(resolve(table, conversion.source_ty.semantic_id()))
        && matches!(
            resolve(table, conversion.target_ty.semantic_id()),
            Type::Bits(BitsWidth::B64)
        )
}

/// Whether a formatter consumes an exact integer through a wide display path.
fn wide_text_consumer(statement: &radix_mir_core::MirStatement) -> bool {
    matches!(
        &statement.kind,
        MirStatementKind::RuntimeCall { call, .. }
            if matches!(
                &call.intrinsic,
                MirIntrinsic::FormatString { .. }
                    | MirIntrinsic::FormatValue { .. }
            )
    )
}

/// Comparison operators, whose result is a boolean rather than an integer.
fn is_comparison(op: MirBinOp) -> bool {
    matches!(
        op,
        MirBinOp::Eq
            | MirBinOp::NotEq
            | MirBinOp::Lt
            | MirBinOp::Gt
            | MirBinOp::LtEq
            | MirBinOp::GtEq
    )
}

/// A wide (`> 64`-bit) fixed-integer destination: the slot holds a limbs handle, and the value
/// read from a tracked exact operand is promoted whole into it (`WIDE_LIMBS_FROM_I128`), so the
/// exact value survives without an `I128` slot and later consumers narrow it only through the
/// limbs' own checked conversions.
/// The declared semantic type of `place`'s base local, parameter, or temporary.
fn place_base_type(function: &MirFunction, place: &MirPlace) -> Option<MirType> {
    match place.base {
        MirPlaceBase::Temp(id) => function
            .temps
            .iter()
            .find(|temp| temp.id == id)
            .map(|temp| temp.ty),
        MirPlaceBase::Local(id) => function
            .locals
            .iter()
            .find(|local| local.id == id)
            .map(|local| local.ty)
            .or_else(|| {
                function
                    .params
                    .iter()
                    .find(|param| param.local == id)
                    .map(|param| param.ty)
            }),
    }
}

/// Whether `place` addresses a single element of a `tensor<u64, [...]>` whose store checks
/// `[0, u64::MAX]` and preserves the full 64-bit pattern.
fn u64_tensor_element_destination(
    table: &TypeTable,
    function: &MirFunction,
    place: &MirPlace,
) -> bool {
    if !matches!(
        place.projections.as_slice(),
        [radix_mir_core::MirProjection::Index(_) | radix_mir_core::MirProjection::ProvenIndex(_)]
    ) {
        return false;
    }
    let Some(base_ty) = place_base_type(function, place) else {
        return false;
    };
    let mut ty = table.peel_access_marker(base_ty.semantic_id()).1;
    loop {
        match table.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
            Type::Tensor(element, _) => {
                return is_u64_sized(table, MirType::semantic(*element));
            }
            _ => return false,
        }
    }
}

fn wide_int_destination(table: &TypeTable, function: &MirFunction, place: &MirPlace) -> bool {
    let ty = place_base_type(function, place);
    ty.is_some_and(|ty| {
        matches!(
            resolve(table, ty.semantic_id()),
            Type::SizedNumeric(Primitive::Int, width) if width.is_wide_int()
        )
    })
}

/// Recognize a list-of-`int` sum whose exact result can flow to a checked store.
fn exact_integer_list_sum(
    table: &TypeTable,
    function: &MirFunction,
    call: &radix_mir_core::MirRuntimeCall,
) -> bool {
    if !matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::Sum)
    ) || !cap_int(table, call.return_ty)
    {
        return false;
    }
    let Some(MirOperand::Place(place)) = call.args.first() else {
        return false;
    };
    let source = match place.base {
        MirPlaceBase::Local(id) => function
            .locals
            .iter()
            .find(|local| local.id == id)
            .map(|local| local.ty),
        MirPlaceBase::Temp(id) => function
            .temps
            .iter()
            .find(|temp| temp.id == id)
            .map(|temp| temp.ty),
    };
    let Some(source) = source else {
        return false;
    };
    let element = match resolve(table, source.semantic_id()) {
        Type::Array(element)
        | Type::BoundedArray { element, .. }
        | Type::RangedArray { element, .. }
        | Type::Queue(element)
        | Type::Stack(element)
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => *element,
        _ => return false,
    };
    match resolve(table, element) {
        Type::Primitive(primitive) => super::bare_integer(*primitive).is_some(),
        Type::ModularWord(NumericWidth::U64)
        | Type::RangedInt {
            width: NumericWidth::U64,
            ..
        }
        | Type::WitnessRangedInt {
            width: NumericWidth::U64,
            ..
        } => true,
        _ => false,
    }
}

/// Select function-local integer temporaries eligible to retain `I128` intermediates.
///
/// A candidate has a cap type with integer representation, and every observed definition must be
/// unprojected arithmetic, negation/bit-not, an integer constant, an exact list sum, or a copy of
/// another candidate. Other calls, construction, projected writes, and either result of a
/// `TryCall` remove the destination's base temporary. Removals iterate to a fixed point because a
/// disqualified source invalidates its copies.
///
/// The returned IDs belong only to `function`; an empty set means no eligible temporaries, not a
/// lowering failure. The parent separately excludes captured cells and environment slots before
/// declaring wide variables. Integer locals and parameters are never selected. This is a carrier
/// analysis, not a proof of initialization, semantic validity, or runtime range safety.
/// `function` must use types from `table`; invalid type IDs can panic in lookup. Inputs are not
/// mutated, and a type whose representation declines is simply excluded from the candidate set.
pub(super) fn wide_temps(
    table: &TypeTable,
    function: &MirFunction,
    bit_pattern_dests: &handroll::FxHashSet<MirTempId>,
) -> handroll::FxHashSet<MirTempId> {
    use handroll::FxHashSet;
    let mut candidates: FxHashSet<MirTempId> = function
        .temps
        .iter()
        .filter(|temp| cap_int(table, temp.ty) && rep_of(table, temp.ty) == Ok(Rep::Int))
        .map(|temp| temp.id)
        .collect();
    // Inspect the base even for a projected destination: sharing one carrier for the whole
    // temporary is unsafe if any write needs an ordinary projected/store representation.
    let temp_of = |place: &MirPlace| match place.base {
        MirPlaceBase::Temp(id) => Some(id),
        MirPlaceBase::Local(_) => None,
    };
    // Start with all cap-typed candidates so mutually dependent copy chains can survive; only
    // incompatible definitions remove them. A forward scan alone would depend on block order.
    loop {
        let mut removed = Vec::new();
        for block in &function.blocks {
            for statement in &block.statements {
                match &statement.kind {
                    MirStatementKind::Assign { place, value } => {
                        let Some(id) = temp_of(place) else { continue };
                        let arithmetic = place.projections.is_empty()
                            && match &value.kind {
                                MirValueKind::Binary { op, .. } => arithmetic(*op),
                                MirValueKind::Unary { op, .. } => {
                                    // Negation and bit-not compute exact
                                    // values too, so a temporary they define
                                    // is still arithmetic-only.
                                    matches!(op, MirUnOp::Neg | MirUnOp::BitNot)
                                }
                                MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(_) | MirConstant::UInt(_),
                                )) => true,
                                // A copy of another candidate keeps the chain.
                                MirValueKind::Operand(MirOperand::Temp(source)) => {
                                    candidates.contains(source)
                                }
                                MirValueKind::Operand(MirOperand::Place(source)) => {
                                    source.projections.is_empty()
                                        && temp_of(source).is_some_and(|s| candidates.contains(&s))
                                }
                                _ => false,
                            };
                        if !arithmetic {
                            removed.push(id);
                        }
                    }
                    MirStatementKind::Call { destination, .. } => {
                        removed.extend(
                            destination
                                .as_ref()
                                .and_then(temp_of)
                                .filter(|id| !bit_pattern_dests.contains(id)),
                        );
                    }
                    MirStatementKind::RuntimeCall { destination, call } => {
                        // Exact integer-list sums remain wide until a subsequent typed store
                        // applies the declaration's checked overflow diagnostic.
                        let exact_sum = exact_integer_list_sum(table, function, call);
                        // A checked `u64` store keeps the exact carrier, so a successor past
                        // `i64::MAX` (`c ↑`) reaches its slot whole.
                        let exact_store = u64_store_convert(table, call);
                        removed.extend(destination.as_ref().and_then(temp_of).filter(|id| {
                            !bit_pattern_dests.contains(id) && !exact_sum && !exact_store
                        }));
                    }
                    MirStatementKind::Construct { destination, .. } => {
                        removed.extend(temp_of(destination));
                    }
                }
            }
            if let MirTerminatorKind::TryCall {
                destination,
                error_place,
                ..
            } = &block.terminator.kind
            {
                removed.extend(
                    destination
                        .as_ref()
                        .and_then(temp_of)
                        .filter(|id| !bit_pattern_dests.contains(id)),
                );
                removed.extend(temp_of(error_place));
            }
        }
        // Removing one candidate can break a later copy that read it, so
        // repeat until a round removes nothing.
        let before = candidates.len();
        for id in removed {
            candidates.remove(&id);
        }
        if candidates.len() == before {
            return candidates;
        }
    }
}

impl FunctionLower<'_, '_> {
    /// Test whether a value in the current function has CLIF type `I128`.
    ///
    /// MIR types and `Rep::Int` do not distinguish the carrier. The caller must supply a live value
    /// from this function's data-flow graph; this is neither an integer-kind nor a range check.
    pub(super) fn is_wide(&self, value: Value) -> bool {
        self.builder.func.dfg.value_type(value) == types::I128
    }

    /// Clamp a signed integer into `[low, high]`, the `smax`-then-`smin` of a
    /// saturating store. Narrower carriers keep the native instructions; a wide
    /// value goes through [`Self::wide_pick`].
    pub(super) fn clamp_signed(&mut self, value: Value, low: Value, high: Value) -> Value {
        if !self.is_wide(value) {
            let raised = self.builder.ins().smax(value, low);
            return self.builder.ins().smin(raised, high);
        }
        let raised = self.wide_pick(IntCC::SignedLessThan, value, low);
        self.wide_pick(IntCC::SignedGreaterThan, raised, high)
    }

    /// `b` when `value cc b` holds, else `value`, on `I128`: with `SignedLessThan`
    /// it is `smax`, with `SignedGreaterThan` `smin`.
    ///
    /// Cranelift 0.136's x86-64 backend cannot lower `smin`/`smax` on `I128`,
    /// and its mid-end rewrites `select(icmp(cc, x, y), y, x)` back into them
    /// for every type (`opts/selects.isle`). `select_spectre_guard` is not
    /// subject to those rewrites and lowers for `I128`, so it keeps the clamp
    /// compilable; its semantics are those of `select`.
    pub(super) fn wide_pick(&mut self, cc: IntCC, value: Value, b: Value) -> Value {
        let take = self.builder.ins().icmp(cc, value, b);
        self.builder.ins().select_spectre_guard(take, b, value)
    }

    /// Sign-extend an `I64` integer to `I128`, or preserve an already-wide value.
    ///
    /// The caller supplies an integer from this function with one of those carriers. New extensions
    /// enter the `narrow` provenance set, proving their mathematical values fit `i64` and allowing
    /// fast multiplication/division. Existing wide values are returned unchanged, without adding
    /// that proof even if their runtime values happen to fit. This does not enforce the exact
    /// range.
    pub(super) fn widen(&mut self, value: Value) -> Value {
        if self.is_wide(value) {
            return value;
        }
        let wide = self.builder.ins().sextend(types::I128, value);
        self.int_carriers.record_narrow_wide(wide);
        wide
    }

    /// Emit an `I128` constant by joining low and high `I64` halves with `iconcat`.
    ///
    /// CLIF `iconst` cannot directly carry an `i128` immediate. The halves preserve all bits,
    /// independent of host endianness. This accepts any `i128` without a range guard or provenance
    /// marking; callers decide whether to require exactness and add any needed range guard.
    pub(super) fn wide_const(&mut self, value: i128) -> Value {
        let bytes = value.to_le_bytes();
        let low = i64::from_le_bytes(std::array::from_fn(|index| bytes[index]));
        let low = self.builder.ins().iconst(types::I64, low);
        let high = self.builder.ins().iconst(types::I64, (value >> 64) as i64);
        self.builder.ins().iconcat(low, high)
    }

    /// Emit zero in `I128` for wide-slot initialization during function setup.
    ///
    /// Giving every wide variable an entry definition satisfies CLIF's variable construction on
    /// every path; it is not a substitute for MIR validation of source initialization.
    pub(super) fn wide_zero(&mut self) -> Value {
        self.wide_const(0)
    }

    /// Emit a signed inclusive exact-range check for an `I128` value in this function.
    ///
    /// Out-of-range execution uses the shared integer-overflow trap text. The value and its carrier
    /// remain unchanged on the continuation path. Returns `Decline` only if emitting the trap path
    /// fails; an out-of-range runtime value is not itself a compiler error.
    pub(super) fn range_guard(&mut self, value: Value) -> Lowered<()> {
        let low = self.wide_const(EXACT_MIN);
        let high = self.wide_const(EXACT_MAX);
        let below = self.builder.ins().icmp(IntCC::SignedLessThan, value, low);
        let above = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, value, high);
        let outside = self.builder.ins().bor(below, above);
        self.trap_if(outside, trap_text::NUMERUS_OVERFLOW)
    }

    /// Emit only the lower exact-range check, for a result whose operands prove the upper edge
    /// unreachable: the sum or difference of two sign-extended `i64`s stays at or below
    /// `EXACT_MAX`, so only leaving the interval from below can trap.
    ///
    /// Out-of-range execution and failure reporting follow [`Self::range_guard`].
    fn range_guard_below(&mut self, value: Value) -> Lowered<()> {
        let low = self.wide_const(EXACT_MIN);
        let below = self.builder.ins().icmp(IntCC::SignedLessThan, value, low);
        self.trap_if(below, trap_text::NUMERUS_OVERFLOW)
    }

    /// Preserve an `I64` integer or emit checked narrowing from `I128` to `I64`.
    ///
    /// The caller supplies a function-local integer in one of those carriers. A known unsigned
    /// literal beyond `i64` declines here when a mutable parameter must be written back through an
    /// `i64` ABI address; other wide values produce a runtime overflow trap if sign-extending their
    /// low half would change the value. This checks the carrier bound, not a destination's declared
    /// numeric width or store policy.
    ///
    /// # Errors
    ///
    /// Returns `Decline` only if trap-path emission fails. A dynamic range violation traps when
    /// executed rather than failing compilation.
    pub(super) fn narrow(&mut self, value: Value) -> Lowered<Value> {
        if !self.is_wide(value) {
            return Ok(value);
        }
        if self.int_carriers.is_huge_value(value) {
            return Err(crate::lower::decline_not_yet!(
                "integer_constant_beyond_i64",
                "integer constant beyond i64"
            ));
        }
        // The value fits exactly when re-extending the low half reproduces it.
        let low = self.builder.ins().ireduce(types::I64, value);
        let back = self.builder.ins().sextend(types::I128, low);
        let differs = self.builder.ins().icmp(IntCC::NotEqual, back, value);
        self.trap_if(differs, trap_text::NUMERUS_OVERFLOW)?;
        Ok(low)
    }

    /// Adapt an integer to its destination's physical carrier, not its declared store policy.
    ///
    /// `wide` must reflect the destination's membership in `wide_slots`: true preserves or widens
    /// to `I128`, false uses checked `I64` narrowing. The value belongs to this function and must
    /// already use an integer carrier. Widening adds provenance but no range guard; typed-slot
    /// width, wrapping, and saturation decisions remain with the parent's store logic.
    ///
    /// # Errors
    ///
    /// Narrowing declines for a known-huge literal that cannot pass through an `i64` mutable
    /// parameter ABI, or when trap-path emission fails. Dynamic narrowing overflow traps only when
    /// executed.
    pub(super) fn fit_int(&mut self, value: Value, wide: bool) -> Lowered<Value> {
        if wide {
            Ok(self.widen(value))
        } else {
            self.narrow(value)
        }
    }

    /// Split an `I128` value into `(low, high)` `I64` halves for the runtime ABI.
    ///
    /// The value must belong to this function and already be wide; no widening or range check is
    /// performed. The halves are bit patterns, not two independently signed numeric operands.
    pub(super) fn split_wide(&mut self, value: Value) -> (Value, Value) {
        self.builder.ins().isplit(value)
    }

    /// Whether one split `I128` value is the sign extension of its low `I64` half.
    ///
    /// The halves come from [`Self::split_wide`] on one wide value, so equality with the shifted
    /// low half proves the mathematical value fits `i64`. The result is a `bool` carrier; no
    /// blocks are created and the input values are unchanged.
    fn low_is_sign_extension(&mut self, low: Value, high: Value) -> Value {
        let sixty_three = self.builder.ins().iconst(types::I64, 63);
        let sign = self.builder.ins().sshr(low, sixty_three);
        self.builder.ins().icmp(IntCC::Equal, sign, high)
    }

    /// Emit a wide-runtime call followed by high-half retrieval, returning one `I128` value.
    ///
    /// `symbol`/`args` must use the ABI in which the ordinary C return is the low `I64` half and
    /// `WIDE_HI` exposes the high half of that same operation. The hidden arena is added by
    /// `call_runtime`; it is not part of `args`. Missing results or import failures decline.
    /// No local range guard is applied to the reassembled value.
    ///
    /// The two emitted calls must remain ordered: another wide call would replace the high half.
    /// That slot is process-global, not arena-local; adjacency alone does not make interleaved or
    /// concurrent program execution safe. This helper only emits calls; it does not run the
    /// runtime.
    pub(super) fn runtime_wide(
        &mut self,
        symbol: &RuntimeSymbol,
        args: &[Value],
    ) -> Lowered<Value> {
        let low = self
            .call_runtime(symbol, args)?
            .ok_or_else(|| Decline::new("wide arithmetic result"))?;
        let high = self
            .call_runtime(&abi::WIDE_HI, &[])?
            .ok_or_else(|| Decline::new("wide arithmetic result"))?;
        Ok(self.builder.ins().iconcat(low, high))
    }

    /// Emit arithmetic or a bit operation on exact `I64`/`I128` integer operands.
    ///
    /// Both inputs belong to this function and must already lie in the exact interval. Inline
    /// results are range-guarded unless their bounds follow directly from the operands. Two values
    /// recorded as sign-extended `i64` operands can use a single `imul` because their product fits
    /// `i128`; products without that provenance check the carrier at run time, so operands that
    /// are sign-extended `i64`s still take the inline multiply and only values beyond `i64` keep
    /// `WIDE_MUL`, whose runtime helper checks both `i128` overflow and the exact interval.
    ///
    /// Division/remainder with two proven-narrow inputs uses `floor_div_exact`, including the valid
    /// `2^63` quotient of `i64::MIN / -1`. Other inputs use `WIDE_DIV` because CLIF has no `I128`
    /// division. That runtime result bypasses the local guard; the current runtime helper checks
    /// zero divisors but not the result's exact range. Thus this path does not establish the same
    /// output-range invariant as the inline operations.
    ///
    /// # Errors
    ///
    /// Returns `Decline` for non-arithmetic operators, including comparisons, and for runtime/trap
    /// emission failures. Overflow, zero division, and negative shifts are generated runtime traps,
    /// not compiler errors. Comparisons belong to `wide_compare`.
    pub(super) fn wide_arithmetic(&mut self, op: MirBinOp, a: Value, b: Value) -> Lowered<Value> {
        self.wide_arithmetic_with_message(op, a, b, trap_text::NUMERUS_DIVISION_FAILED, None)
    }

    /// Emit integer arithmetic with a caller-selected zero-divisor diagnostic.
    pub(super) fn wide_arithmetic_with_message(
        &mut self,
        op: MirBinOp,
        a: Value,
        b: Value,
        zero_message: &'static str,
        constant_divisor: Option<i64>,
    ) -> Lowered<Value> {
        let (a, b) = (self.widen(a), self.widen(b));
        // `wide_values` records the wide values `widen` produced, so after the two
        // widens it tells whether both operands are mathematically `i64`s.
        let both_narrow =
            self.int_carriers.is_narrow_wide(a) && self.int_carriers.is_narrow_wide(b);
        let result = match op {
            // PERF: two sign-extended `i64`s cannot reach past the exact interval's
            // upper edge — `i64::MAX + i64::MAX` is `EXACT_MAX - 1` and a difference
            // tops out at `EXACT_MAX` itself — so the proven-narrow add and
            // subtract guard only the lower edge; any other operand pair keeps
            // both edges.
            MirBinOp::Add | MirBinOp::Sub if both_narrow => {
                let computed = if op == MirBinOp::Add {
                    self.builder.ins().iadd(a, b)
                } else {
                    self.builder.ins().isub(a, b)
                };
                self.range_guard_below(computed)?;
                return Ok(computed);
            }
            MirBinOp::Add => self.builder.ins().iadd(a, b),
            MirBinOp::Sub => self.builder.ins().isub(a, b),
            // Two `i64` operands cannot overflow the `i128` product; the
            // range guard below is the only check it needs.
            MirBinOp::Mul if both_narrow => self.builder.ins().imul(a, b),
            MirBinOp::Mul => {
                // PERF: an operand without the static sign-extension proof is an `i64`
                // at run time in nearly every product, so a dynamic carrier check
                // routes the common case to the inline multiply and leaves the runtime
                // `i128` helper to values that are wide in fact. Two sign-extended `i64`s
                // cannot overflow the `i128` product, so the range guard on the inline
                // arm is the only check the fast path needs; the runtime arm traps on
                // `i128` overflow and on leaving the exact interval itself.
                let (alo, ahi) = self.split_wide(a);
                let (blo, bhi) = self.split_wide(b);
                let a_fits = self.low_is_sign_extension(alo, ahi);
                let b_fits = self.low_is_sign_extension(blo, bhi);
                let fits = self.builder.ins().band(a_fits, b_fits);
                let slow = self.builder.create_block();
                let join = self.builder.create_block();
                self.builder.append_block_param(join, types::I128);
                let fast = self.builder.create_block();
                self.builder.ins().brif(fits, fast, &[], slow, &[]);
                self.builder.switch_to_block(fast);
                let inline = self.builder.ins().imul(a, b);
                self.range_guard(inline)?;
                self.builder.ins().jump(join, &[inline.into()]);
                self.builder.switch_to_block(slow);
                let runtime = self.runtime_wide(&abi::WIDE_MUL, &[alo, ahi, blo, bhi])?;
                self.builder.ins().jump(join, &[runtime.into()]);
                self.builder.switch_to_block(join);
                return Ok(self.builder.block_params(join)[0]);
            }
            MirBinOp::Div | MirBinOp::Mod => {
                let remainder = op == MirBinOp::Mod;
                // In-carrier operands take the exact `i64` floor path; a
                // wide operand needs the runtime divide.
                if both_narrow {
                    let a64 = self.builder.ins().ireduce(types::I64, a);
                    let b64 = self.builder.ins().ireduce(types::I64, b);
                    return self.floor_div_exact(
                        a64,
                        b64,
                        remainder,
                        zero_message,
                        constant_divisor,
                    );
                }
                // PERF: an operand without the static sign-extension proof is an `i64`
                // at run time in nearly every division, so a dynamic carrier check
                // routes the common case to the inline floor path and leaves the
                // runtime `i128` divide to values that are wide in fact.
                let (alo, ahi) = self.split_wide(a);
                let (blo, bhi) = self.split_wide(b);
                let a_fits = self.low_is_sign_extension(alo, ahi);
                let b_fits = self.low_is_sign_extension(blo, bhi);
                let fits = self.builder.ins().band(a_fits, b_fits);
                let slow = self.builder.create_block();
                let join = self.builder.create_block();
                self.builder.append_block_param(join, types::I128);
                let fast = self.builder.create_block();
                self.builder.ins().brif(fits, fast, &[], slow, &[]);
                self.builder.switch_to_block(fast);
                let a64 = self.builder.ins().ireduce(types::I64, a);
                let b64 = self.builder.ins().ireduce(types::I64, b);
                let inline =
                    self.floor_div_exact(a64, b64, remainder, zero_message, constant_divisor)?;
                self.builder.ins().jump(join, &[inline.into()]);
                self.builder.switch_to_block(slow);
                let flag = self.builder.ins().iconst(types::I32, i64::from(remainder));
                let runtime = self.runtime_wide(&abi::WIDE_DIV, &[alo, ahi, blo, bhi, flag])?;
                self.builder.ins().jump(join, &[runtime.into()]);
                self.builder.switch_to_block(join);
                return Ok(self.builder.block_params(join)[0]);
            }
            MirBinOp::BitAnd => self.builder.ins().band(a, b),
            MirBinOp::BitOr => self.builder.ins().bor(a, b),
            MirBinOp::BitXor => self.builder.ins().bxor(a, b),
            MirBinOp::Shl => return self.wide_shift_left(a, b),
            MirBinOp::Shr => return self.wide_shift_right(a, b),
            MirBinOp::Eq
            | MirBinOp::NotEq
            | MirBinOp::Lt
            | MirBinOp::Gt
            | MirBinOp::LtEq
            | MirBinOp::GtEq
            | MirBinOp::And
            | MirBinOp::Or
            | MirBinOp::Coalesce
            | MirBinOp::DivWord(_)
            | MirBinOp::ModWord(_) => {
                return Err(crate::lower::decline_not_yet!(
                    "integer_operation",
                    "integer operation"
                ));
            }
        };
        self.range_guard(result)?;
        Ok(result)
    }

    /// Emit floor division (`remainder == false`) or floor remainder of two `I64` inputs as `I128`.
    ///
    /// The operands belong to this function. Every result fits the exact interval, even `i64::MIN /
    /// -1 == 2^63`. A stand-in divisor of 1 avoids that hardware overflow before wide negation
    /// corrects the quotient. Nonzero remainders with opposite operand signs adjust the truncating
    /// quotient/remainder to floor semantics, so the remainder follows the divisor's sign. Zero
    /// division emits a trap; only failure to emit that check returns `Decline`.
    fn floor_div_exact(
        &mut self,
        a: Value,
        b: Value,
        remainder: bool,
        zero_message: &'static str,
        constant_divisor: Option<i64>,
    ) -> Lowered<Value> {
        if let Some(divisor) = constant_divisor {
            let computed = self.floor_div_positive_constant(a, divisor, remainder)?;
            return Ok(self.builder.ins().sextend(types::I128, computed));
        }
        let zero = self.builder.ins().iconst(types::I64, 0);
        let is_zero = self.builder.ins().icmp(IntCC::Equal, b, zero);
        self.trap_if(is_zero, zero_message)?;
        let minus_one = self.builder.ins().iconst(types::I64, -1);
        let is_minus_one = self.builder.ins().icmp(IntCC::Equal, b, minus_one);
        // Divide by 1 where the divisor is -1: sdiv would trap on i64::MIN,
        // and the result is put right below.
        let one = self.builder.ins().iconst(types::I64, 1);
        let safe = self.builder.ins().select(is_minus_one, one, b);
        let quotient = self.builder.ins().sdiv(a, safe);
        let rest = self.builder.ins().srem(a, safe);
        // Truncating division floors by dropping one from the quotient when
        // a remainder is left and the operands' signs differ.
        let rest_nonzero = self.builder.ins().icmp(IntCC::NotEqual, rest, zero);
        let signs = self.builder.ins().bxor(rest, safe);
        let signs_differ = self.builder.ins().icmp(IntCC::SignedLessThan, signs, zero);
        let adjust = self.builder.ins().band(rest_nonzero, signs_differ);
        let adjust_wide = self.builder.ins().uextend(types::I64, adjust);
        let floored = self.builder.ins().isub(quotient, adjust_wide);
        let floored_rest = {
            let corrected = self.builder.ins().iadd(rest, safe);
            self.builder.ins().select(adjust, corrected, rest)
        };
        if remainder {
            let chosen = self.builder.ins().select(is_minus_one, zero, floored_rest);
            return Ok(self.builder.ins().sextend(types::I128, chosen));
        }
        // The quotient of a division by -1 is -a; negated wide, because
        // -i64::MIN is 2^63.
        let wide_a = self.builder.ins().sextend(types::I128, a);
        let negated = self.builder.ins().ineg(wide_a);
        let wide_floored = self.builder.ins().sextend(types::I128, floored);
        Ok(self
            .builder
            .ins()
            .select(is_minus_one, negated, wide_floored))
    }

    /// Emit exact multiplication by a power of two for `I128` operands in the exact interval.
    ///
    /// Negative counts and results outside the exact interval trap. Any count above 64 overflows
    /// for a nonzero input (even magnitude one reaches at least `2^65`); zero remains zero for any
    /// nonnegative count. Reducing only that zero-input case to a count of zero avoids CLIF's
    /// masked shift-count behavior. The result is guarded after a reverse-shift check for lost
    /// `i128` bits. Returns `Decline` on trap-path emission failure, leaving any earlier emission
    /// in place.
    fn wide_shift_left(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.wide_const(0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, trap_text::NEGATIVE_SHIFT_COUNT)?;
        let limit = self.wide_const(64);
        let large = self
            .builder
            .ins()
            .icmp(IntCC::SignedGreaterThan, count, limit);
        let nonzero = self.builder.ins().icmp(IntCC::NotEqual, a, zero);
        let too_far = self.builder.ins().band(large, nonzero);
        self.trap_fault_if(too_far, Trap::ShiftCountTooLarge)?;
        let bounded = self.builder.ins().select(large, zero, count);
        let amount = self.builder.ins().ireduce(types::I64, bounded);
        // Bits carried past the 128-bit register vanish without a flag, so
        // the shift is undone and compared: it was exact precisely when the
        // value round-trips. The range guard after it catches a result that
        // fits `i128` but not the exact range.
        let moved = self.builder.ins().ishl(a, amount);
        let back = self.builder.ins().sshr(moved, amount);
        let lost = self.builder.ins().icmp(IntCC::NotEqual, back, a);
        self.trap_if(lost, trap_text::NUMERUS_OVERFLOW)?;
        self.range_guard(moved)?;
        Ok(moved)
    }

    /// Emit floor division by a power of two for `I128` operands in the exact interval.
    ///
    /// Negative counts emit a trap; counts above 127 clamp to 127, preserving only the sign rather
    /// than wrapping the count through CLIF's low-seven-bit masking. A nonnegative arithmetic
    /// right shift of an exact input stays exact, so no result-range guard is needed.
    /// Returns `Decline` only on trap-path emission failure.
    fn wide_shift_right(&mut self, a: Value, count: Value) -> Lowered<Value> {
        let zero = self.wide_const(0);
        let negative = self.builder.ins().icmp(IntCC::SignedLessThan, count, zero);
        self.trap_if(negative, trap_text::NEGATIVE_SHIFT_COUNT)?;
        let limit = self.wide_const(127);
        let bounded = self.wide_pick(IntCC::SignedGreaterThan, count, limit);
        let amount = self.builder.ins().ireduce(types::I64, bounded);
        Ok(self.builder.ins().sshr(a, amount))
    }

    /// Emit a comparison of two function-local integers, returning CLIF's `I8` boolean.
    ///
    /// Inputs must have `I64`/`I128` carriers and already be exact. If either is wide, sign-extend
    /// the other so `icmp` sees equal widths; this can update narrow provenance but emits no trap.
    /// `cc` is used verbatim. Mathematical ordering over the exact interval requires signed
    /// conditions, even for values above `i64::MAX` that now live in the positive part of `I128`.
    pub(super) fn wide_compare(&mut self, cc: IntCC, a: Value, b: Value) -> Value {
        let (a, b) = if self.is_wide(a) || self.is_wide(b) {
            (self.widen(a), self.widen(b))
        } else {
            (a, b)
        };
        self.builder.ins().icmp(cc, a, b)
    }

    /// Emit wide negation of a function-local exact `I64`/`I128` integer.
    ///
    /// `-i64::MIN == 2^63` fits the exact interval and negation cannot overflow `i128`. Negating a
    /// positive value above `2^63` does leave the exact interval, so the result still needs a
    /// guard.
    ///
    /// # Errors
    ///
    /// Returns `Decline` if guard emission fails; out-of-range execution traps instead.
    pub(super) fn wide_negate(&mut self, value: Value) -> Lowered<Value> {
        let value = self.widen(value);
        let negated = self.builder.ins().ineg(value);
        self.range_guard(negated)?;
        Ok(negated)
    }

    /// Emit the infinite two's-complement bit complement of a function-local exact integer.
    ///
    /// Inputs use `I64` or `I128`; widening then `bnot` implements `-x - 1`. For an exact input,
    /// values at or above `2^63` have complements below the lower bound, requiring a result guard.
    ///
    /// # Errors
    ///
    /// Returns `Decline` if guard emission fails; out-of-range execution traps instead.
    pub(super) fn wide_bit_not(&mut self, value: Value) -> Lowered<Value> {
        let value = self.widen(value);
        let flipped = self.builder.ins().bnot(value);
        self.range_guard(flipped)?;
        Ok(flipped)
    }

    /// Emit conversion of a function-local `I128` integer to a runtime text handle.
    ///
    /// The input must already be wide; passing halves avoids narrowing values above `i64::MAX`.
    /// The runtime allocates text in the hidden arena when executed, not while compiling.
    /// `Some(handle)` is the successful ABI result; `None` is only the generic `call_runtime` shape
    /// and cannot occur with the current `TEXT_FROM_WIDE` descriptor, which declares one return.
    ///
    /// # Errors
    ///
    /// Returns `Decline` if runtime import declaration fails.
    ///
    /// # Panics
    ///
    /// Panics if function setup has not installed the hidden arena parameter.
    pub(super) fn text_from_wide(&mut self, value: Value) -> Lowered<Option<Value>> {
        let (low, high) = self.split_wide(value);
        self.call_runtime(&abi::TEXT_FROM_WIDE, &[low, high])
    }
}

#[cfg(test)]
#[path = "wide_test.rs"]
mod wide_test;
