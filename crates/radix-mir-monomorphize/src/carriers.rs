//! Device lowering of integer intermediates that need the 64-bit carrier.
//!
//! Faber computes integer expressions exactly and applies a cell's width only at the store
//! (numeric model: math happens without width until it is stored). The range rule types `x * 3`
//! over an `i32` as `i32`, and on the host that type names a 64-bit carrier until a store node
//! checks it. Device lowering emits no store nodes, so a device would compute the expression at
//! its 32-bit width and wrap. The semantic kernel-requirement pass knows exactly which
//! expressions can leave the 32-bit envelope (it proves the rest fit from guards, loop bounds and
//! shapes); it records each one that fits the signed 64-bit carrier by HIR identity
//! (`KernelRequirement::carried_intermediates`). This pass makes those carriers explicit in MIR:
//!
//! - each flagged integer value, and each integer value computed from a carried one, takes the
//!   `i64` type, as does the temp holding it;
//! - where a carried value lands in a narrower integer cell, a checked store node (`Convert` with
//!   a store site) narrows it, trapping when it does not fit, as the host's store does; a
//!   `wrapping` cell reduces it with an ordinary conversion instead;
//! - an explicit conversion of a carried value converts from the carrier;
//! - a carried value passed to a call or returned is narrowed the same way first.
//!
//! Every value the semantic pass proved fits keeps its own width, so kernels without flagged
//! intermediates lower exactly as before.

use handroll::{FxHashMap, FxHashSet};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lexer::{Span, Symbol};
use radix_mir::{
    MirBinOp, MirCollectionOp, MirConversion, MirConversionFlavor, MirFunction, MirFunctionId,
    MirIntrinsic, MirOperand, MirPlace, MirPlaceBase, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminatorKind, MirType, MirUnOp, MirValueId,
    MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

/// Copy function-local carried-intermediate seed sets from each source helper to its cloned
/// specialization.
pub fn copy_helper_seed_clones(
    seeds: &mut FxHashMap<MirFunctionId, FxHashSet<MirValueId>>,
    clones: &[(MirFunctionId, MirFunctionId)],
) {
    for (source, clone) in clones {
        if let Some(values) = seeds.get(source).cloned() {
            seeds.insert(*clone, values);
        }
    }
}

/// Give the flagged value IDs in each function the `i64` carrier and check narrowing stores.
/// Value IDs are local to a function and must not seed other functions.
pub fn carry_flagged_intermediates(
    seeds: &FxHashMap<MirFunctionId, FxHashSet<MirValueId>>,
    types: &mut TypeTable,
    program: &mut MirProgram,
) {
    if seeds.values().all(FxHashSet::is_empty) {
        return;
    }
    let carrier =
        MirType::semantic(types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64)));
    for function in &mut program.functions {
        if let Some(values) = seeds.get(&function.id) {
            carry_function(function, values, types, carrier);
        }
    }
}

/// How a narrow integer cell takes a carried value.
#[derive(Clone, Copy)]
enum Cell {
    /// A plain (trapping) integer: a checked store.
    Checked,
    /// A `wrapping` word: an ordinary conversion reduces the value.
    Wrapping,
}

/// The cell kind of a type narrower than the carrier, or `None` for any other type.
fn narrow_cell(ty: MirType, types: &TypeTable) -> Option<Cell> {
    match types.get(ty.semantic_id()) {
        Type::SizedNumeric(Primitive::Int, width) if is_narrow(*width) => Some(Cell::Checked),
        Type::ModularWord(width) if is_narrow(*width) => Some(Cell::Wrapping),
        Type::Alias(_, target) => narrow_cell(MirType::semantic(*target), types),
        _ => None,
    }
}

fn is_narrow(width: NumericWidth) -> bool {
    matches!(
        width,
        NumericWidth::I8
            | NumericWidth::I16
            | NumericWidth::I32
            | NumericWidth::U8
            | NumericWidth::U16
            | NumericWidth::U32
    )
}

/// Whether a value computes an integer from its operands (arithmetic, a copy, a negation).
pub fn is_integer_computation(kind: &MirValueKind) -> bool {
    match kind {
        MirValueKind::Operand(_)
        | MirValueKind::Unary {
            op: MirUnOp::Neg, ..
        } => true,
        MirValueKind::Binary { op, .. } => matches!(
            op,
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
        ),
        _ => false,
    }
}

fn operand_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Temp(temp) => Some(temp),
            MirPlaceBase::Local(_) => None,
        },
        _ => None,
    }
}

fn value_operands(kind: &MirValueKind) -> Vec<&MirOperand> {
    match kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => vec![operand],
        MirValueKind::Binary { lhs, rhs, .. } => vec![lhs, rhs],
        _ => Vec::new(),
    }
}

/// The function's state while carriers are introduced.
struct Carrying {
    carrier: MirType,
    /// Carried temps and the narrow type each had.
    carried: FxHashMap<MirTempId, MirType>,
    /// Carried value IDs (an operand may name a value directly) and the narrow type each had.
    carried_values: FxHashMap<MirValueId, MirType>,
    next_temp: u32,
    next_value: u32,
}

impl Carrying {
    fn reads_carried(&self, operand: &MirOperand) -> bool {
        match operand {
            MirOperand::Value(id) => self.carried_values.contains_key(id),
            _ => operand_temp(operand).is_some_and(|temp| self.carried.contains_key(&temp)),
        }
    }

    /// The narrow type a carried operand had, if it is carried.
    fn carried_type(&self, operand: &MirOperand) -> Option<MirType> {
        if let MirOperand::Value(id) = operand {
            return self.carried_values.get(id).copied();
        }
        operand_temp(operand).and_then(|temp| self.carried.get(&temp).copied())
    }

    fn fresh_temp(&mut self, function: &mut MirFunction, ty: MirType, span: Span) -> MirTempId {
        let id = MirTempId(self.next_temp);
        self.next_temp += 1;
        function.temps.push(MirTemp { id, ty, span });
        id
    }

    fn fresh_value(&mut self) -> MirValueId {
        let id = MirValueId(self.next_value);
        self.next_value += 1;
        id
    }

    /// The statement narrowing `value` (carried) into `destination` of type `ty`.
    fn narrowing(
        &self,
        destination: MirPlace,
        value: MirOperand,
        ty: MirType,
        cell: Cell,
        site: HirStoreSite,
        span: Span,
    ) -> MirStatement {
        let store = match cell {
            Cell::Checked => Some(site),
            Cell::Wrapping => None,
        };
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(MirConversion {
                        store,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: self.carrier,
                        target_ty: ty,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    args: vec![value],
                    return_ty: ty,
                },
            },
            span,
        }
    }
}

fn place_type(function: &MirFunction, types: &TypeTable, place: &MirPlace) -> Option<MirType> {
    let base = match place.base {
        MirPlaceBase::Local(local) => function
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
            })?,
        MirPlaceBase::Temp(temp) => function.temp_ty(temp)?,
    };
    match place.projections.as_slice() {
        [] => Some(base),
        [radix_mir::MirProjection::Index(_) | radix_mir::MirProjection::ProvenIndex(_)] => {
            match types.get(base.semantic_id()) {
                Type::Tensor(element, _) => Some(MirType::semantic(*element)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// The name a store trap reports for a place: its local, when it has one.
fn place_slot(function: &MirFunction, place: &MirPlace) -> Option<Symbol> {
    let MirPlaceBase::Local(local) = place.base else {
        return None;
    };
    function
        .locals
        .iter()
        .find(|entry| entry.id == local)
        .and_then(|entry| entry.name)
}

fn site(kind: HirStoreKind, slot: Option<Symbol>) -> HirStoreSite {
    HirStoreSite {
        kind,
        slot,
        inferred_from: None,
        inferred_text: None,
    }
}

fn carry_function(
    function: &mut MirFunction,
    seeds: &FxHashSet<MirValueId>,
    types: &TypeTable,
    carrier: MirType,
) {
    let next_temp = function
        .temps
        .iter()
        .map(|temp| temp.id.0 + 1)
        .max()
        .unwrap_or(0);
    let next_value = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. } => Some(value.id.0 + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    let mut state = Carrying {
        carrier,
        carried: FxHashMap::default(),
        carried_values: FxHashMap::default(),
        next_temp,
        next_value,
    };

    // 1. Seed and propagate: a flagged integer computation, or one reading a carried value, is
    //    carried. Propagation reaches a fixed point within one pass per chain link.
    loop {
        let mut changed = false;
        for statement in function
            .blocks
            .iter_mut()
            .flat_map(|block| &mut block.statements)
        {
            match &mut statement.kind {
                MirStatementKind::Assign { place, value } => {
                    if value.ty == carrier || !is_integer_computation(&value.kind) {
                        continue;
                    }
                    let flagged = seeds.contains(&value.id)
                        && !matches!(value.kind, MirValueKind::Operand(_));
                    let reads = value_operands(&value.kind)
                        .iter()
                        .any(|operand| state.reads_carried(operand));
                    if !(flagged || reads) || narrow_cell(value.ty, types).is_none() {
                        continue;
                    }
                    let narrow = value.ty;
                    value.ty = carrier;
                    state.carried_values.insert(value.id, narrow);
                    if place.projections.is_empty()
                        && let MirPlaceBase::Temp(temp) = place.base
                    {
                        state.carried.insert(temp, narrow);
                    }
                    changed = true;
                }
                MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } => {
                    let extremum = matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(
                            MirCollectionOp::Minimum
                                | MirCollectionOp::Maximum
                                | MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Abs)
                        )
                    );
                    if !extremum
                        || call.return_ty == carrier
                        || narrow_cell(call.return_ty, types).is_none()
                        || !call.args.iter().any(|operand| state.reads_carried(operand))
                    {
                        continue;
                    }
                    let narrow = call.return_ty;
                    call.return_ty = carrier;
                    if place.projections.is_empty()
                        && let MirPlaceBase::Temp(temp) = place.base
                    {
                        state.carried.insert(temp, narrow);
                    }
                    changed = true;
                }
                _ => {}
            }
        }
        if !changed {
            break;
        }
    }
    if state.carried.is_empty() && state.carried_values.is_empty() {
        return;
    }
    for temp in &mut function.temps {
        if state.carried.contains_key(&temp.id) {
            temp.ty = carrier;
        }
    }

    // 2. Narrow at every place a carried value leaves the carrier.
    let carried_temps: FxHashSet<MirTempId> = state.carried.keys().copied().collect();
    let mut blocks = std::mem::take(&mut function.blocks);
    for block in &mut blocks {
        let statements = std::mem::take(&mut block.statements);
        let mut rebuilt = Vec::with_capacity(statements.len());
        for mut statement in statements {
            let span = statement.span;
            match &mut statement.kind {
                // A carried value stored into a narrower local or cell (a carried temp's own
                // assignment stays as it is).
                MirStatementKind::Assign { place, value } if value.ty == carrier => {
                    let into_carried_temp = place.projections.is_empty()
                        && matches!(place.base, MirPlaceBase::Temp(temp) if carried_temps.contains(&temp));
                    let cell_ty = place_type(function, types, place);
                    if let (false, Some(cell_ty)) = (into_carried_temp, cell_ty)
                        && let Some(cell) = narrow_cell(cell_ty, types)
                    {
                        let temp = state.fresh_temp(function, carrier, span);
                        let destination = place.clone();
                        let slot = place_slot(function, &destination);
                        let mut computed = value.clone();
                        computed.id = state.fresh_value();
                        rebuilt.push(MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::temp(temp),
                                value: computed,
                            },
                            span,
                        });
                        // Narrow into a temp of the cell's type, then store it plainly: a
                        // checked conversion writes a whole value, not a projected cell.
                        let narrowed = state.fresh_temp(function, cell_ty, span);
                        rebuilt.push(state.narrowing(
                            MirPlace::temp(narrowed),
                            MirOperand::Temp(temp),
                            cell_ty,
                            cell,
                            site(HirStoreKind::Assignment, slot),
                            span,
                        ));
                        let id = state.fresh_value();
                        rebuilt.push(MirStatement {
                            kind: MirStatementKind::Assign {
                                place: destination,
                                value: radix_mir::MirValue {
                                    id,
                                    kind: MirValueKind::Operand(MirOperand::Temp(narrowed)),
                                    ty: cell_ty,
                                    span,
                                },
                            },
                            span,
                        });
                        continue;
                    }
                }
                // An explicit conversion of a carried value converts from the carrier.
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Convert(_))
                        && call
                            .args
                            .first()
                            .is_some_and(|operand| state.reads_carried(operand)) =>
                {
                    if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic
                        && narrow_cell(conversion.source_ty, types).is_some()
                    {
                        conversion.source_ty = carrier;
                    }
                }
                // The carrier pass runs after ordinary lowering, so an uncarried peer may
                // still have the narrow storage type even though the call now returns i64.
                MirStatementKind::RuntimeCall {
                    destination: Some(place),
                    call,
                } if place.projections.is_empty()
                    && matches!(place.base, MirPlaceBase::Temp(temp) if state.carried.get(&temp).is_some_and(|ty|
                            matches!(types.get(types.peel_access_marker(ty.semantic_id()).1),
                                Type::SizedNumeric(Primitive::Int, NumericWidth::I8 | NumericWidth::I16 | NumericWidth::I32))))
                    && call.return_ty == carrier
                    && matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(
                            MirCollectionOp::Minimum | MirCollectionOp::Maximum
                        )
                    ) =>
                {
                    for arg in &mut call.args {
                        if state.reads_carried(arg) {
                            continue;
                        }
                        let source = match arg {
                            MirOperand::Temp(temp) => function.temp_ty(*temp),
                            MirOperand::Place(place) => place_type(function, types, place),
                            _ => None,
                        };
                        let Some(source) = source else { continue };
                        if !matches!(
                            types.get(types.peel_access_marker(source.semantic_id()).1),
                            Type::SizedNumeric(
                                Primitive::Int,
                                NumericWidth::I8 | NumericWidth::I16 | NumericWidth::I32
                            )
                        ) {
                            continue;
                        }
                        let temp = state.fresh_temp(function, carrier, span);
                        rebuilt.push(MirStatement {
                            kind: MirStatementKind::RuntimeCall {
                                destination: Some(MirPlace::temp(temp)),
                                call: MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(MirConversion {
                                        store: None,
                                        flavor: MirConversionFlavor::Runtime,
                                        source_ty: source,
                                        target_ty: carrier,
                                        params: Vec::new(),
                                        recovery: None,
                                        recovery_block: None,
                                        struct_defaults: Vec::new(),
                                    }),
                                    args: vec![arg.clone()],
                                    return_ty: carrier,
                                },
                            },
                            span,
                        });
                        *arg = MirOperand::Temp(temp);
                    }
                }
                // Other carried calls already have their intended carrier.
                MirStatementKind::RuntimeCall { call, .. } if call.return_ty == carrier => {}
                // Any other consumer of a carried value (a call argument, another intrinsic)
                // takes it back at its narrow type through a checked store first.
                MirStatementKind::Call { args, .. }
                | MirStatementKind::RuntimeCall {
                    call: MirRuntimeCall { args, .. },
                    ..
                } => {
                    for arg in args.iter_mut() {
                        let Some(narrow) = state.carried_type(arg) else {
                            continue;
                        };
                        let Some(cell) = narrow_cell(narrow, types) else {
                            continue;
                        };
                        let temp = state.fresh_temp(function, narrow, span);
                        rebuilt.push(state.narrowing(
                            MirPlace::temp(temp),
                            arg.clone(),
                            narrow,
                            cell,
                            site(HirStoreKind::Argument, None),
                            span,
                        ));
                        *arg = MirOperand::Temp(temp);
                    }
                }
                _ => {}
            }
            rebuilt.push(statement);
        }
        // A carried value returned: narrowed to the return type first.
        if let MirTerminatorKind::Return(Some(operand)) = &mut block.terminator.kind
            && state.reads_carried(operand)
            && let Some(cell) = narrow_cell(function.return_ty, types)
        {
            let span = block.terminator.span;
            let temp = state.fresh_temp(function, function.return_ty, span);
            rebuilt.push(state.narrowing(
                MirPlace::temp(temp),
                operand.clone(),
                function.return_ty,
                cell,
                site(HirStoreKind::Return, None),
                span,
            ));
            *operand = MirOperand::Temp(temp);
        }
        block.statements = rebuilt;
    }
    function.blocks = blocks;
}
