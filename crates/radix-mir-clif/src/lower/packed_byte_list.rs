//! Private eligibility analysis for packed local byte-list (`list<b8>`) buffers.
//!
//! Issue #240 (part of Epic #225) bounds the #241 packed byte-list fast path to a
//! closed use set over one local owned unbounded `list<b8>`:
//!
//! 1. **Fresh construction:** `Construct { Array, Ordered(operands) }` directly into
//!    `Local(l)` or transferred linearly from a single-def, single-use, same-block
//!    temporary `Temp(t)`. No spreads (`MirAggregateItem::Spread`).
//! 2. **Append:** `MirCollectionOp::Append` with `destination: None`, receiver
//!    `Place(Local(l), [])`, and a value operand that does not reference `l`.
//! 3. **Length:** `MirCollectionOp::Length` with receiver `Place(Local(l), [])` and
//!    a destination that does not target `l`.
//! 4. **Scalar indexed read:**
//!    - `MirPlace { base: Local(l), projections: [Index(i) | ProvenIndex(i)] }` in a
//!      read-only value position (the form `radix-mir-lower` emits for `buf[i]`), or
//!    - `MirCollectionOp::Index` with receiver `Place(Local(l), [])`, a non-tuple
//!      index operand that does not reference `l`, a `b8` result type (excluding
//!      range slices `buf[a‥b]` and optional `buf.get(i)`), and a destination that
//!      does not target `l`.
//!
//! Everything else is closed by default and disqualifies the local: parameters,
//! `ref list<b8>` borrowed carriers, bounded/ranged byte arrays, generic or optional
//! element types, aliases, block-local `MirValueId` reuse, escapes through calls,
//! returns, aggregates, closures, options, control flow, conversions, raw views
//! (`ByteViewChecked`, `TextBytesView`), indexed writes, and any other collection
//! operation (`ReverseInPlace`, `RemoveFirst`, `RemoveLast`, `AppendEncodedBytes`,
//! `AppendImmutable`, `Slice`, `Sort`, `Contains`, `Compare`, `Take`, etc.).
//!
//! # Backend-local representation and obligations for #241
//!
//! This module does **not** change runtime layout or codegen; the public list ABI
//! (`FaberClifListHeader` / `FaberClifListCell`) remains untouched. For #241:
//!
//! - **Carrier:** private 24-byte `#[repr(C)]` `PackedByteList` header holding
//!   `items: *mut u8`, `len: usize`, `capacity: usize` (matching `ArenaBuf<u8>`),
//!   1 byte per capacity slot, zero per-element tags, zero `wide_storage` header.
//! - **Empty list:** `items = dangling`, `len = 0`, `capacity = 0` (0 element bytes;
//!   first push allocates initial capacity, e.g. 4 or 16 bytes — 16 B matches the
//!   minimum chunk-aligned allocation cost while keeping 1 B/slot accounting explicit).
//! - **Growth:** geometric doubling inside the owning `Arena` (never freed while
//!   running, identical lifetime law to `ArenaBuf<T>`), checked byte count arithmetic
//!   routing overflow to `out_of_memory()`.
//! - **Byte values `0` and `255`:** store `value as u8` (matching `mask_pattern` for
//!   `Rep::Int` inputs; note `operand.rs::bits_constant` does not mask constants, so
//!   narrowing at the `u8` store truncates safely for valid `b8` constants). Reads
//!   must **zero-extend** (`uextend.i64` / `uload8.i64`) so `255` reads as `255`,
//!   never sign-extended `-1`, and `0` stays distinct from absent/null.
//! - **Bounds & index conversion:** match `operand.rs::integer_index_for_operand`
//!   (`u64` values above `i64::MAX` clamp to `i64::MAX` so they trap as
//!   `LIST_INDEX_OUT_OF_BOUNDS` rather than `NEGATIVE_INDEX`). Unproven `Index(i)`
//!   compares `index < len` unsigned (rejecting both negative and `>= len` indices)
//!   and calls the cold trap helper (`Trap::NegativeIndex` vs
//!   `Trap::ListIndexOutOfBounds` via `index_out_of_bounds(index)`). `ProvenIndex(i)`
//!   may elide the branch because MIR guarantees `0 <= i < len`.
//! - **Error recovery / unwinding:** admitted ops cannot raise recoverable errors
//!   (`Append` is infallible dynamic push; `Length` is infallible; `Index` traps
//!   fatally on OOB), so no alternate-exit rollback is required. Any function with
//!   `TryCall` error edges that do not touch `l` keeps `l` intact on the arena.
//! - **Async / generator / shader exclusion:** functions with `is_async`,
//!   `is_generator`, or `shader_stage.is_some()` are excluded because suspended
//!   frames and device kernels own separate storage/ABI lifetimes.

use handroll::{FxHashMap, FxHashSet};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlockId, MirCallee,
    MirCollectionOp, MirConversion, MirFunction, MirIntrinsic, MirLocalId, MirOperand,
    MirOptionChainLink, MirOptionOp, MirPlace, MirPlaceBase, MirProjection, MirRuntimeCall,
    MirStatement, MirStatementKind, MirTempId, MirTerminatorKind, MirValue, MirValueId,
    MirValueKind,
};
use radix_types::{BitsWidth, Type, TypeId, TypeTable};

/// Observed closed-set usage counts for one eligible private `list<b8>` local.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PackedByteListFacts {
    /// Number of fresh `Array` constructions initializing this local (always `>= 1`).
    pub(crate) construction_count: usize,
    /// Number of `MirCollectionOp::Append` calls mutating this local.
    pub(crate) append_count: usize,
    /// Number of `MirCollectionOp::Length` reads on this local.
    pub(crate) length_count: usize,
    /// Number of scalar `b8` indexed reads (projection and `MirCollectionOp::Index`).
    pub(crate) index_read_count: usize,
    /// Subset of `index_read_count` carried by `MirProjection::ProvenIndex`.
    pub(crate) proven_index_read_count: usize,
}

/// First reason a candidate `list<b8>` local was excluded from the packed fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PackedByteListRejection {
    /// The enclosing function is async, a generator, or a shader/kernel stage.
    UnsupportedFunctionKind,
    /// The local is a function parameter and crosses the incoming ABI.
    IsParameter,
    /// The local's semantic type is not an owned unbounded `list<b8>`.
    NotOwnedUnboundedByteList,
    /// The local was never written by an admitted fresh `Array` construction.
    NoFreshConstruction,
    /// Construction used `MirAggregateItem::Spread` or non-ordered fields.
    SpreadConstruction,
    /// Fresh-construction temp handoff was not single-def, single-use, same-block, and ordered.
    TempNotLinear,
    /// The local was copied into/from another slot, or its `Assign` value ID was reused.
    AliasedByAssignment,
    /// The local escaped through `Return` or `ReturnError`.
    EscapesReturn,
    /// The local crossed a `Call`, `TryCall`, or `HostLaneLaunch` boundary (including generic/ref ABI).
    EscapesCall,
    /// The local was stored in an aggregate or captured in a closure environment.
    EscapesAggregate,
    /// The local was passed to a `MirOptionOp`.
    EscapesOption,
    /// The local was used in a `Unary`, `Binary`, `Closure`, or `TensorExtent` value.
    EscapesValueOp,
    /// The local was used in a `Branch` or `Switch` terminator operand.
    EscapesControlFlow,
    /// The local was passed to `MirIntrinsic::Convert`.
    EscapesConversion,
    /// The local was exposed to a borrowed/raw byte view (`ByteViewChecked`, `TextBytesView`).
    EscapesRawView,
    /// An element of the local was written (`buf[i] ← v` or call destination `buf[i]`).
    IndexedWrite,
    /// The local was used in a projection other than a single `[Index]` or `[ProvenIndex]`.
    UnsupportedProjection,
    /// A `MirCollectionOp::Index` call used a tuple/range index or non-`b8` result type.
    RangeOrNonByteIndex,
    /// The local was passed to a `MirCollectionOp` outside `{Append, Length, Index}`.
    UnsupportedCollectionOp(MirCollectionOp),
    /// The local was passed to an intrinsic outside the closed use set.
    UnsupportedIntrinsic,
    /// An admitted operation referenced the local inside its own argument, index, or destination.
    SelfReferentialOp,
}

/// Result of analyzing one `MirFunction` for packed local `list<b8>` eligibility.
#[derive(Debug, Default)]
pub(crate) struct PackedByteListAnalysis {
    eligible: FxHashMap<MirLocalId, PackedByteListFacts>,
    rejected: FxHashMap<MirLocalId, PackedByteListRejection>,
    temp_owners: FxHashMap<MirTempId, MirLocalId>,
}

impl PackedByteListAnalysis {
    /// Analyze `function` against `types` and classify every declared local.
    pub(crate) fn analyze(function: &MirFunction, types: &TypeTable) -> Self {
        let mut analysis = Self::default();
        let params: FxHashSet<MirLocalId> = function.params.iter().map(|p| p.local).collect();
        let unsupported_fn =
            function.is_async || function.is_generator || function.shader_stage.is_some();

        let mut candidates = FxHashSet::default();
        let mut facts: FxHashMap<MirLocalId, PackedByteListFacts> = FxHashMap::default();
        let mut local_types: FxHashMap<MirLocalId, TypeId> = FxHashMap::default();
        for local in &function.locals {
            local_types.insert(local.id, local.ty.semantic_id());
            if params.contains(&local.id) {
                analysis
                    .rejected
                    .insert(local.id, PackedByteListRejection::IsParameter);
                continue;
            }
            if !is_owned_unbounded_byte_list(types, local.ty.semantic_id()) {
                analysis
                    .rejected
                    .insert(local.id, PackedByteListRejection::NotOwnedUnboundedByteList);
                continue;
            }
            if unsupported_fn {
                analysis
                    .rejected
                    .insert(local.id, PackedByteListRejection::UnsupportedFunctionKind);
                continue;
            }
            candidates.insert(local.id);
            facts.insert(local.id, PackedByteListFacts::default());
        }

        if candidates.is_empty() {
            return analysis;
        }

        let summary = FunctionUseSummary::collect(function);
        let mut temp_types: FxHashMap<MirTempId, TypeId> = FxHashMap::default();
        for temp in &function.temps {
            temp_types.insert(temp.id, temp.ty.semantic_id());
        }
        let ctx = AnalysisContext {
            types,
            local_types: &local_types,
            temp_types: &temp_types,
            candidates: &candidates,
            summary: &summary,
        };
        let mut state = AnalysisState {
            facts,
            rejected: analysis.rejected,
            pending_temp_owners: FxHashMap::default(),
        };

        for block in &function.blocks {
            for (stmt_index, statement) in block.statements.iter().enumerate() {
                ctx.visit_statement(block.id, stmt_index, statement, &mut state);
            }
            ctx.visit_terminator(&block.terminator.kind, &mut state);
        }

        for local in candidates {
            if state.rejected.contains_key(&local) {
                continue;
            }
            if let Some(record) = state.facts.get(&local) {
                if record.construction_count == 0 {
                    state
                        .rejected
                        .insert(local, PackedByteListRejection::NoFreshConstruction);
                } else {
                    analysis.eligible.insert(local, *record);
                }
            }
        }
        for (temp, owner) in state.pending_temp_owners {
            if analysis.eligible.contains_key(&owner) {
                analysis.temp_owners.insert(temp, owner);
            }
        }
        analysis.rejected = state.rejected;
        analysis
    }

    /// Eligible locals and their observed closed-set usage counts.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn eligible(&self) -> &FxHashMap<MirLocalId, PackedByteListFacts> {
        &self.eligible
    }

    /// All admitted storage slots: eligible locals and their linear construction handoff temps.
    pub(crate) fn admitted_slots(&self) -> FxHashSet<super::Slot> {
        let mut slots = FxHashSet::default();
        for &local in self.eligible.keys() {
            slots.insert(super::Slot::Local(local));
        }
        for &temp in self.temp_owners.keys() {
            slots.insert(super::Slot::Temp(temp));
        }
        slots
    }

    /// Owning eligible local for a linear construction handoff temporary, if any.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn temp_owner(&self, temp: MirTempId) -> Option<MirLocalId> {
        self.temp_owners.get(&temp).copied()
    }

    /// Facts for one local if it is eligible for the packed byte-list fast path.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn facts(&self, local: MirLocalId) -> Option<PackedByteListFacts> {
        self.eligible.get(&local).copied()
    }

    /// Primary rejection reason for one local, or `None` if it is eligible.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn rejection(&self, local: MirLocalId) -> Option<PackedByteListRejection> {
        self.rejected.get(&local).copied()
    }
}

/// Strip `Type::Alias` only; references (`Type::Ref`) must NOT be peeled.
fn resolve_through_alias(table: &TypeTable, mut id: TypeId) -> &Type {
    loop {
        match table.get(id) {
            Type::Alias(_, inner) => id = *inner,
            other => return other,
        }
    }
}

/// True iff `id` is strictly an owned unbounded `list<b8>` (no `ref`, no bounds, no option).
fn is_owned_unbounded_byte_list(table: &TypeTable, id: TypeId) -> bool {
    match resolve_through_alias(table, id) {
        Type::Array(element) => is_byte_type(table, *element),
        _ => false,
    }
}

fn is_byte_type(table: &TypeTable, id: TypeId) -> bool {
    matches!(resolve_through_alias(table, id), Type::Bits(BitsWidth::B8))
}

fn is_tuple_type(table: &TypeTable, id: TypeId) -> bool {
    matches!(resolve_through_alias(table, id), Type::Tuple(_))
}

#[derive(Debug, Clone, Copy)]
struct TempDef<'a> {
    block: MirBlockId,
    stmt_index: usize,
    aggregate: Option<&'a MirAggregate>,
}

#[derive(Debug, Default)]
struct FunctionUseSummary<'a> {
    temp_writes: FxHashMap<MirTempId, usize>,
    temp_reads: FxHashMap<MirTempId, usize>,
    temp_defs: FxHashMap<MirTempId, TempDef<'a>>,
    value_reads: FxHashSet<MirValueId>,
    /// Block and statement index where each `MirValueId` was defined (for alias tracking).
    value_defs: FxHashMap<MirValueId, TypeId>,
}

impl<'a> FunctionUseSummary<'a> {
    fn collect(function: &'a MirFunction) -> Self {
        let mut summary = Self::default();
        for block in &function.blocks {
            for (stmt_index, statement) in block.statements.iter().enumerate() {
                summary.record_statement(block.id, stmt_index, statement);
            }
            summary.record_terminator(&block.terminator.kind);
        }
        summary
    }

    fn record_statement(
        &mut self,
        block: MirBlockId,
        stmt_index: usize,
        statement: &'a MirStatement,
    ) {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                self.record_write_place(place);
                self.value_defs.insert(value.id, value.ty.semantic_id());
                self.record_value(value);
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(dest) = destination {
                    self.record_write_place(dest);
                }
                self.record_callee(callee);
                for arg in args {
                    self.record_operand(arg);
                }
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(dest) = destination {
                    self.record_write_place(dest);
                }
                self.record_runtime_call(call);
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                if destination.projections.is_empty()
                    && let MirPlaceBase::Temp(temp) = destination.base
                {
                    *self.temp_writes.entry(temp).or_insert(0) += 1;
                    self.temp_defs.insert(
                        temp,
                        TempDef {
                            block,
                            stmt_index,
                            aggregate: Some(aggregate),
                        },
                    );
                } else {
                    self.record_write_place(destination);
                }
                self.record_aggregate(aggregate);
            }
        }
    }

    fn record_terminator(&mut self, terminator: &'a MirTerminatorKind) {
        match terminator {
            MirTerminatorKind::Return(Some(operand))
            | MirTerminatorKind::ReturnError(operand)
            | MirTerminatorKind::Branch {
                condition: operand, ..
            }
            | MirTerminatorKind::Switch { value: operand, .. } => self.record_operand(operand),
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                if let Some(dest) = destination {
                    self.record_write_place(dest);
                }
                self.record_write_place(error_place);
                self.record_callee(callee);
                for arg in args {
                    self.record_operand(arg);
                }
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => {}
        }
    }

    fn record_write_place(&mut self, place: &'a MirPlace) {
        if let MirPlaceBase::Temp(temp) = place.base {
            *self.temp_writes.entry(temp).or_insert(0) += 1;
            if !place.projections.is_empty() {
                // Ensure a projected write is never treated as a fresh whole-temp array def.
                self.temp_defs.remove(&temp);
            }
        }
        self.record_projections(&place.projections);
    }

    fn record_projections(&mut self, projections: &'a [MirProjection]) {
        for projection in projections {
            match projection {
                MirProjection::Index(idx) | MirProjection::ProvenIndex(idx) => {
                    self.record_operand(idx);
                }
                MirProjection::Field(_)
                | MirProjection::VariantField { .. }
                | MirProjection::ClosureCapture { .. }
                | MirProjection::SharedCell
                | MirProjection::VectorLane(_)
                | MirProjection::MatrixCell { .. }
                | MirProjection::ComplexPart(_) => {}
            }
        }
    }

    fn record_value(&mut self, value: &'a MirValue) {
        match &value.kind {
            MirValueKind::Operand(op) => self.record_operand(op),
            MirValueKind::Closure(closure) => self.record_operand(&closure.environment),
            MirValueKind::Unary { operand, .. } => self.record_operand(operand),
            MirValueKind::Binary { lhs, rhs, .. } => {
                self.record_operand(lhs);
                self.record_operand(rhs);
            }
            MirValueKind::Option(option_op) => self.record_option_op(option_op),
            MirValueKind::TensorExtent { tensor, .. } => self.record_operand(tensor),
        }
    }

    fn record_option_op(&mut self, option_op: &'a MirOptionOp) {
        match option_op {
            MirOptionOp::None => {}
            MirOptionOp::Some(op)
            | MirOptionOp::IsNil(op)
            | MirOptionOp::IsNotNil(op)
            | MirOptionOp::Unwrap { value: op, .. } => self.record_operand(op),
            MirOptionOp::Coalesce { value, fallback } => {
                self.record_operand(value);
                self.record_operand(fallback);
            }
            MirOptionOp::Chain { base, link } => {
                self.record_operand(base);
                match link {
                    MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
                    MirOptionChainLink::Index(op) => self.record_operand(op),
                    MirOptionChainLink::Call { callee, args } => {
                        self.record_callee(callee);
                        for arg in args {
                            self.record_operand(arg);
                        }
                    }
                }
            }
        }
    }

    fn record_callee(&mut self, callee: &'a MirCallee) {
        match callee {
            MirCallee::Function(_) | MirCallee::Definition { .. } => {}
            MirCallee::Closure(closure) => self.record_operand(&closure.environment),
            MirCallee::Value(op) => self.record_operand(op),
        }
    }

    fn record_runtime_call(&mut self, call: &'a MirRuntimeCall) {
        for arg in &call.args {
            self.record_operand(arg);
        }
        if let MirIntrinsic::Convert(conv) = &call.intrinsic {
            self.record_conversion(conv);
        }
    }

    fn record_conversion(&mut self, conv: &'a MirConversion) {
        if let Some(recovery) = &conv.recovery {
            self.record_operand(recovery);
        }
        for default in &conv.struct_defaults {
            for field in &default.fields {
                self.record_operand(&field.value);
            }
        }
    }

    fn record_aggregate(&mut self, aggregate: &'a MirAggregate) {
        match &aggregate.fields {
            MirAggregateFields::Ordered(items) => {
                for item in items {
                    match item {
                        MirAggregateItem::Operand(op) | MirAggregateItem::Spread(op) => {
                            self.record_operand(op);
                        }
                    }
                }
            }
            MirAggregateFields::Named(items) => {
                for item in items {
                    self.record_operand(&item.value);
                }
            }
            MirAggregateFields::Keyed(items) => {
                for item in items {
                    self.record_operand(&item.key);
                    self.record_operand(&item.value);
                }
            }
        }
    }

    fn record_operand(&mut self, operand: &'a MirOperand) {
        match operand {
            MirOperand::Temp(temp) => {
                *self.temp_reads.entry(*temp).or_insert(0) += 1;
            }
            MirOperand::Place(place) => {
                if let MirPlaceBase::Temp(temp) = place.base {
                    *self.temp_reads.entry(temp).or_insert(0) += 1;
                }
                self.record_projections(&place.projections);
            }
            MirOperand::Value(id) => {
                self.value_reads.insert(*id);
            }
            MirOperand::Constant(_) => {}
        }
    }
}

struct AnalysisContext<'a> {
    types: &'a TypeTable,
    local_types: &'a FxHashMap<MirLocalId, TypeId>,
    temp_types: &'a FxHashMap<MirTempId, TypeId>,
    candidates: &'a FxHashSet<MirLocalId>,
    summary: &'a FunctionUseSummary<'a>,
}

struct AnalysisState {
    facts: FxHashMap<MirLocalId, PackedByteListFacts>,
    rejected: FxHashMap<MirLocalId, PackedByteListRejection>,
    pending_temp_owners: FxHashMap<MirTempId, MirLocalId>,
}

impl AnalysisState {
    fn reject(&mut self, local: MirLocalId, reason: PackedByteListRejection) {
        self.rejected.entry(local).or_insert(reason);
    }

    fn record_construction(&mut self, local: MirLocalId) {
        if let Some(entry) = self.facts.get_mut(&local) {
            entry.construction_count += 1;
        }
    }

    fn record_append(&mut self, local: MirLocalId) {
        if let Some(entry) = self.facts.get_mut(&local) {
            entry.append_count += 1;
        }
    }

    fn record_length(&mut self, local: MirLocalId) {
        if let Some(entry) = self.facts.get_mut(&local) {
            entry.length_count += 1;
        }
    }

    fn record_index_read(&mut self, local: MirLocalId, proven: bool) {
        if let Some(entry) = self.facts.get_mut(&local) {
            entry.index_read_count += 1;
            if proven {
                entry.proven_index_read_count += 1;
            }
        }
    }
}

impl<'a> AnalysisContext<'a> {
    fn is_candidate(&self, local: MirLocalId) -> bool {
        self.candidates.contains(&local)
    }

    fn operand_is_tuple(&self, operand: &MirOperand) -> bool {
        let ty = match operand {
            MirOperand::Place(place) if place.projections.is_empty() => match place.base {
                MirPlaceBase::Local(id) => self.local_types.get(&id).copied(),
                MirPlaceBase::Temp(id) => self.temp_types.get(&id).copied(),
            },
            MirOperand::Temp(id) => self.temp_types.get(id).copied(),
            MirOperand::Value(id) => self.summary.value_defs.get(id).copied(),
            MirOperand::Place(_) | MirOperand::Constant(_) => None,
        };
        ty.is_some_and(|id| is_tuple_type(self.types, id))
    }

    fn visit_statement(
        &self,
        block: MirBlockId,
        stmt_index: usize,
        statement: &MirStatement,
        state: &mut AnalysisState,
    ) {
        match &statement.kind {
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => self.visit_construct(destination, aggregate, state),
            MirStatementKind::Assign { place, value } => {
                self.visit_assign(block, stmt_index, place, value, state);
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                self.visit_runtime_call(destination.as_ref(), call, state);
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(dest) = destination {
                    self.visit_write_place(dest, state);
                }
                self.visit_callee(callee, PackedByteListRejection::EscapesCall, state);
                for arg in args {
                    self.visit_operand(arg, PackedByteListRejection::EscapesCall, state);
                }
            }
        }
    }

    fn visit_construct(
        &self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        state: &mut AnalysisState,
    ) {
        if let MirPlaceBase::Local(local) = destination.base
            && self.is_candidate(local)
        {
            if !destination.projections.is_empty() {
                self.visit_write_place(destination, state);
                self.visit_aggregate_operands(aggregate, None, state);
                return;
            }
            if !self.validate_fresh_array_aggregate(local, aggregate, state) {
                return;
            }
            self.visit_aggregate_operands(aggregate, Some(local), state);
            state.record_construction(local);
            return;
        }
        self.visit_write_place(destination, state);
        self.visit_aggregate_operands(aggregate, None, state);
    }

    fn validate_fresh_array_aggregate(
        &self,
        owner: MirLocalId,
        aggregate: &MirAggregate,
        state: &mut AnalysisState,
    ) -> bool {
        if aggregate.kind != MirAggregateKind::Array
            || !is_owned_unbounded_byte_list(self.types, aggregate.ty.semantic_id())
        {
            state.reject(owner, PackedByteListRejection::NotOwnedUnboundedByteList);
            return false;
        }
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            state.reject(owner, PackedByteListRejection::SpreadConstruction);
            return false;
        };
        for item in items {
            match item {
                MirAggregateItem::Spread(_) => {
                    state.reject(owner, PackedByteListRejection::SpreadConstruction);
                    return false;
                }
                MirAggregateItem::Operand(op) => {
                    if operand_mentions_local(op, owner) {
                        state.reject(owner, PackedByteListRejection::SelfReferentialOp);
                        return false;
                    }
                }
            }
        }
        true
    }

    fn visit_aggregate_operands(
        &self,
        aggregate: &MirAggregate,
        skip_self_check: Option<MirLocalId>,
        state: &mut AnalysisState,
    ) {
        match &aggregate.fields {
            MirAggregateFields::Ordered(items) => {
                for item in items {
                    let op = match item {
                        MirAggregateItem::Operand(op) | MirAggregateItem::Spread(op) => op,
                    };
                    if let Some(owner) = skip_self_check
                        && operand_mentions_local(op, owner)
                    {
                        state.reject(owner, PackedByteListRejection::SelfReferentialOp);
                        continue;
                    }
                    self.visit_operand(op, PackedByteListRejection::EscapesAggregate, state);
                }
            }
            MirAggregateFields::Named(items) => {
                for item in items {
                    self.visit_operand(
                        &item.value,
                        PackedByteListRejection::EscapesAggregate,
                        state,
                    );
                }
            }
            MirAggregateFields::Keyed(items) => {
                for item in items {
                    self.visit_operand(&item.key, PackedByteListRejection::EscapesAggregate, state);
                    self.visit_operand(
                        &item.value,
                        PackedByteListRejection::EscapesAggregate,
                        state,
                    );
                }
            }
        }
    }

    fn visit_assign(
        &self,
        block: MirBlockId,
        stmt_index: usize,
        place: &MirPlace,
        value: &MirValue,
        state: &mut AnalysisState,
    ) {
        if let MirPlaceBase::Local(local) = place.base
            && self.is_candidate(local)
        {
            if !place.projections.is_empty() {
                self.visit_write_place(place, state);
                self.visit_value(value, state);
                return;
            }
            if self.summary.value_reads.contains(&value.id) {
                state.reject(local, PackedByteListRejection::AliasedByAssignment);
                return;
            }
            let MirValueKind::Operand(MirOperand::Temp(temp)) = value.kind else {
                state.reject(local, PackedByteListRejection::AliasedByAssignment);
                self.visit_value(value, state);
                return;
            };
            let writes = self.summary.temp_writes.get(&temp).copied().unwrap_or(0);
            let reads = self.summary.temp_reads.get(&temp).copied().unwrap_or(0);
            let Some(def) = self.summary.temp_defs.get(&temp) else {
                state.reject(local, PackedByteListRejection::AliasedByAssignment);
                return;
            };
            let Some(aggregate) = def.aggregate else {
                state.reject(local, PackedByteListRejection::AliasedByAssignment);
                return;
            };
            if writes != 1 || reads != 1 || def.block != block || def.stmt_index >= stmt_index {
                state.reject(local, PackedByteListRejection::TempNotLinear);
                return;
            }
            if !self.validate_fresh_array_aggregate(local, aggregate, state) {
                return;
            }
            state.pending_temp_owners.insert(temp, local);
            state.record_construction(local);
            return;
        }
        self.visit_write_place(place, state);
        self.visit_value(value, state);
    }

    fn visit_runtime_call(
        &self,
        destination: Option<&MirPlace>,
        call: &MirRuntimeCall,
        state: &mut AnalysisState,
    ) {
        if let Some(dest) = destination {
            self.visit_write_place(dest, state);
        }
        match &call.intrinsic {
            MirIntrinsic::Collection(MirCollectionOp::Append) => {
                if let [MirOperand::Place(receiver), elem] = call.args.as_slice()
                    && receiver.projections.is_empty()
                    && let MirPlaceBase::Local(local) = receiver.base
                    && self.is_candidate(local)
                {
                    if destination.is_some() {
                        state.reject(
                            local,
                            PackedByteListRejection::UnsupportedCollectionOp(
                                MirCollectionOp::Append,
                            ),
                        );
                    } else if operand_mentions_local(elem, local) {
                        state.reject(local, PackedByteListRejection::SelfReferentialOp);
                    } else {
                        state.record_append(local);
                    }
                    self.visit_operand(
                        elem,
                        PackedByteListRejection::UnsupportedCollectionOp(MirCollectionOp::Append),
                        state,
                    );
                    return;
                }
                for arg in &call.args {
                    self.visit_operand(
                        arg,
                        PackedByteListRejection::UnsupportedCollectionOp(MirCollectionOp::Append),
                        state,
                    );
                }
            }
            MirIntrinsic::Collection(MirCollectionOp::Length) => {
                if let [MirOperand::Place(receiver)] = call.args.as_slice()
                    && receiver.projections.is_empty()
                    && let MirPlaceBase::Local(local) = receiver.base
                    && self.is_candidate(local)
                {
                    if destination.is_some_and(|dest| place_mentions_local(dest, local)) {
                        state.reject(local, PackedByteListRejection::SelfReferentialOp);
                    } else {
                        state.record_length(local);
                    }
                    return;
                }
                for arg in &call.args {
                    self.visit_operand(
                        arg,
                        PackedByteListRejection::UnsupportedCollectionOp(MirCollectionOp::Length),
                        state,
                    );
                }
            }
            MirIntrinsic::Collection(MirCollectionOp::Index) => {
                if let [MirOperand::Place(receiver), index] = call.args.as_slice()
                    && receiver.projections.is_empty()
                    && let MirPlaceBase::Local(local) = receiver.base
                    && self.is_candidate(local)
                {
                    if !is_byte_type(self.types, call.return_ty.semantic_id())
                        || self.operand_is_tuple(index)
                    {
                        state.reject(local, PackedByteListRejection::RangeOrNonByteIndex);
                    } else if operand_mentions_local(index, local)
                        || destination.is_some_and(|dest| place_mentions_local(dest, local))
                    {
                        state.reject(local, PackedByteListRejection::SelfReferentialOp);
                    } else {
                        state.record_index_read(local, false);
                    }
                    self.visit_operand(
                        index,
                        PackedByteListRejection::UnsupportedCollectionOp(MirCollectionOp::Index),
                        state,
                    );
                    return;
                }
                for arg in &call.args {
                    self.visit_operand(
                        arg,
                        PackedByteListRejection::UnsupportedCollectionOp(MirCollectionOp::Index),
                        state,
                    );
                }
            }
            MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked)
            | MirIntrinsic::TextBytesView => {
                for arg in &call.args {
                    self.visit_operand(arg, PackedByteListRejection::EscapesRawView, state);
                }
            }
            MirIntrinsic::Collection(op) => {
                let reason = PackedByteListRejection::UnsupportedCollectionOp(*op);
                for arg in &call.args {
                    self.visit_operand(arg, reason, state);
                }
            }
            MirIntrinsic::Convert(conv) => {
                for arg in &call.args {
                    self.visit_operand(arg, PackedByteListRejection::EscapesConversion, state);
                }
                if let Some(recovery) = &conv.recovery {
                    self.visit_operand(recovery, PackedByteListRejection::EscapesConversion, state);
                }
                for default in &conv.struct_defaults {
                    for field in &default.fields {
                        self.visit_operand(
                            &field.value,
                            PackedByteListRejection::EscapesConversion,
                            state,
                        );
                    }
                }
            }
            MirIntrinsic::HostLaneLaunch(_) => {
                for arg in &call.args {
                    self.reject_any_mention(arg, PackedByteListRejection::EscapesCall, state);
                }
            }
            MirIntrinsic::DeviceBlock(_)
            | MirIntrinsic::Assert
            | MirIntrinsic::FormatString { .. }
            | MirIntrinsic::FormatValue { .. }
            | MirIntrinsic::CharClassification(_)
            | MirIntrinsic::Atomic(_)
            | MirIntrinsic::Panic
            | MirIntrinsic::Provider(_)
            | MirIntrinsic::ChannelOpen
            | MirIntrinsic::ChannelSetOpener
            | MirIntrinsic::Channel(_)
            | MirIntrinsic::ReadAll
            | MirIntrinsic::Suspend
            | MirIntrinsic::GpuBuiltin(_)
            | MirIntrinsic::CursorStream(_)
            | MirIntrinsic::Gradient(_)
            | MirIntrinsic::TypeCheck(_)
            | MirIntrinsic::TensorShapeCheck(_)
            | MirIntrinsic::TensorShapeSize(_)
            | MirIntrinsic::ThreadReduce(_)
            | MirIntrinsic::Scan(_)
            | MirIntrinsic::Duplicate
            | MirIntrinsic::TensorLift(_)
            | MirIntrinsic::Pow
            | MirIntrinsic::TensorEdgePolicy(_)
            | MirIntrinsic::VectorOp(_)
            | MirIntrinsic::EligibilityScope(_)
            | MirIntrinsic::Abort
            | MirIntrinsic::Complex(_)
            | MirIntrinsic::ShapedCompare(_)
            | MirIntrinsic::TensorPermute(_)
            | MirIntrinsic::ScaledContraction(_)
            | MirIntrinsic::RoutedContraction(_)
            | MirIntrinsic::WordBit(_) => {
                for arg in &call.args {
                    self.visit_operand(arg, PackedByteListRejection::UnsupportedIntrinsic, state);
                }
            }
        }
    }

    fn visit_terminator(&self, terminator: &MirTerminatorKind, state: &mut AnalysisState) {
        match terminator {
            MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
                self.visit_operand(operand, PackedByteListRejection::EscapesReturn, state);
            }
            MirTerminatorKind::Branch {
                condition: operand, ..
            }
            | MirTerminatorKind::Switch { value: operand, .. } => {
                self.visit_operand(operand, PackedByteListRejection::EscapesControlFlow, state);
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                if let Some(dest) = destination {
                    self.visit_write_place(dest, state);
                }
                self.visit_write_place(error_place, state);
                self.visit_callee(callee, PackedByteListRejection::EscapesCall, state);
                for arg in args {
                    self.visit_operand(arg, PackedByteListRejection::EscapesCall, state);
                }
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => {}
        }
    }

    fn visit_write_place(&self, place: &MirPlace, state: &mut AnalysisState) {
        if let MirPlaceBase::Local(local) = place.base
            && self.is_candidate(local)
        {
            let reason = match place.projections.as_slice() {
                [] => PackedByteListRejection::AliasedByAssignment,
                [MirProjection::Index(_) | MirProjection::ProvenIndex(_)] => {
                    PackedByteListRejection::IndexedWrite
                }
                _ => PackedByteListRejection::UnsupportedProjection,
            };
            state.reject(local, reason);
        }
        self.visit_projections(&place.projections, state);
    }

    fn visit_projections(&self, projections: &[MirProjection], state: &mut AnalysisState) {
        for projection in projections {
            match projection {
                MirProjection::Index(idx) | MirProjection::ProvenIndex(idx) => {
                    self.visit_operand(idx, PackedByteListRejection::EscapesValueOp, state);
                }
                MirProjection::Field(_)
                | MirProjection::VariantField { .. }
                | MirProjection::ClosureCapture { .. }
                | MirProjection::SharedCell
                | MirProjection::VectorLane(_)
                | MirProjection::MatrixCell { .. }
                | MirProjection::ComplexPart(_) => {}
            }
        }
    }

    fn visit_value(&self, value: &MirValue, state: &mut AnalysisState) {
        match &value.kind {
            MirValueKind::Operand(op) => {
                self.visit_operand(op, PackedByteListRejection::AliasedByAssignment, state);
            }
            MirValueKind::Closure(closure) => {
                self.visit_operand(
                    &closure.environment,
                    PackedByteListRejection::EscapesAggregate,
                    state,
                );
            }
            MirValueKind::Unary { operand, .. } => {
                self.visit_operand(operand, PackedByteListRejection::EscapesValueOp, state);
            }
            MirValueKind::Binary { lhs, rhs, .. } => {
                self.visit_operand(lhs, PackedByteListRejection::EscapesValueOp, state);
                self.visit_operand(rhs, PackedByteListRejection::EscapesValueOp, state);
            }
            MirValueKind::Option(option_op) => self.visit_option_op(option_op, state),
            MirValueKind::TensorExtent { tensor, .. } => {
                self.visit_operand(tensor, PackedByteListRejection::EscapesValueOp, state);
            }
        }
    }

    fn visit_option_op(&self, option_op: &MirOptionOp, state: &mut AnalysisState) {
        match option_op {
            MirOptionOp::None => {}
            MirOptionOp::Some(op)
            | MirOptionOp::IsNil(op)
            | MirOptionOp::IsNotNil(op)
            | MirOptionOp::Unwrap { value: op, .. } => {
                self.visit_operand(op, PackedByteListRejection::EscapesOption, state);
            }
            MirOptionOp::Coalesce { value, fallback } => {
                self.visit_operand(value, PackedByteListRejection::EscapesOption, state);
                self.visit_operand(fallback, PackedByteListRejection::EscapesOption, state);
            }
            MirOptionOp::Chain { base, link } => {
                self.reject_any_mention(base, PackedByteListRejection::EscapesOption, state);
                match link {
                    MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
                    MirOptionChainLink::Index(op) => {
                        self.reject_any_mention(op, PackedByteListRejection::EscapesOption, state);
                    }
                    MirOptionChainLink::Call { callee, args } => {
                        self.visit_callee(callee, PackedByteListRejection::EscapesOption, state);
                        for arg in args {
                            self.reject_any_mention(
                                arg,
                                PackedByteListRejection::EscapesOption,
                                state,
                            );
                        }
                    }
                }
            }
        }
    }

    fn visit_callee(
        &self,
        callee: &MirCallee,
        reason: PackedByteListRejection,
        state: &mut AnalysisState,
    ) {
        match callee {
            MirCallee::Function(_) | MirCallee::Definition { .. } => {}
            MirCallee::Closure(closure) => {
                self.visit_operand(
                    &closure.environment,
                    PackedByteListRejection::EscapesAggregate,
                    state,
                );
            }
            MirCallee::Value(op) => self.visit_operand(op, reason, state),
        }
    }

    /// Inspect a read operand: single `[Index]` / `[ProvenIndex]` reads on a candidate
    /// `list<b8>` produce scalar `b8` values and are admitted; every other use disqualifies.
    fn visit_operand(
        &self,
        operand: &MirOperand,
        whole_local_reason: PackedByteListRejection,
        state: &mut AnalysisState,
    ) {
        match operand {
            MirOperand::Place(place) => {
                if let MirPlaceBase::Local(local) = place.base
                    && self.is_candidate(local)
                {
                    match place.projections.as_slice() {
                        [MirProjection::Index(idx)] => {
                            if operand_mentions_local(idx, local) {
                                state.reject(local, PackedByteListRejection::SelfReferentialOp);
                            } else {
                                state.record_index_read(local, false);
                            }
                            self.visit_operand(idx, PackedByteListRejection::EscapesValueOp, state);
                        }
                        [MirProjection::ProvenIndex(idx)] => {
                            if operand_mentions_local(idx, local) {
                                state.reject(local, PackedByteListRejection::SelfReferentialOp);
                            } else {
                                state.record_index_read(local, true);
                            }
                            self.visit_operand(idx, PackedByteListRejection::EscapesValueOp, state);
                        }
                        [] => state.reject(local, whole_local_reason),
                        _ => {
                            state.reject(local, PackedByteListRejection::UnsupportedProjection);
                            self.visit_projections(&place.projections, state);
                        }
                    }
                    return;
                }
                self.visit_projections(&place.projections, state);
            }
            MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(_) => {}
        }
    }

    fn reject_any_mention(
        &self,
        operand: &MirOperand,
        reason: PackedByteListRejection,
        state: &mut AnalysisState,
    ) {
        if let MirOperand::Place(place) = operand {
            if let MirPlaceBase::Local(local) = place.base
                && self.is_candidate(local)
            {
                state.reject(local, reason);
            }
            for projection in &place.projections {
                if let MirProjection::Index(idx) | MirProjection::ProvenIndex(idx) = projection {
                    self.reject_any_mention(idx, reason, state);
                }
            }
        }
    }
}

fn place_mentions_local(place: &MirPlace, target: MirLocalId) -> bool {
    if place.base == MirPlaceBase::Local(target) {
        return true;
    }
    place.projections.iter().any(|projection| match projection {
        MirProjection::Index(idx) | MirProjection::ProvenIndex(idx) => {
            operand_mentions_local(idx, target)
        }
        MirProjection::Field(_)
        | MirProjection::VariantField { .. }
        | MirProjection::ClosureCapture { .. }
        | MirProjection::SharedCell
        | MirProjection::VectorLane(_)
        | MirProjection::MatrixCell { .. }
        | MirProjection::ComplexPart(_) => false,
    })
}

fn operand_mentions_local(operand: &MirOperand, target: MirLocalId) -> bool {
    match operand {
        MirOperand::Place(place) => place_mentions_local(place, target),
        MirOperand::Temp(_) | MirOperand::Value(_) | MirOperand::Constant(_) => false,
    }
}

// Field displacements of `runtime/clif/src/packed_byte_list.rs::PackedByteList`
// (`#[repr(C)]` wrapping `ArenaBuf<u8>`) on 64-bit hosts, pinned there by compile-time assertions.
const PACKED_ITEMS_OFFSET: i32 = 0;
const PACKED_LEN_OFFSET: i32 = 8;
const PACKED_CAP_OFFSET: i32 = 16;

impl super::FunctionLower<'_, '_> {
    /// True iff `slot` is a proven packed byte-list local or its linear construction handoff temp.
    pub(in crate::lower) fn is_packed_byte_list_slot(&self, slot: super::Slot) -> bool {
        self.packed_byte_lists.contains(&slot)
    }

    /// True iff `place` addresses a whole packed byte-list slot without projections.
    pub(in crate::lower) fn is_packed_byte_list_place(&self, place: &MirPlace) -> bool {
        place.projections.is_empty()
            && self.is_packed_byte_list_slot(super::FunctionLower::base_slot(place))
    }

    /// True iff `operand` names a whole packed byte-list slot.
    pub(in crate::lower) fn is_packed_byte_list_operand(&self, operand: &MirOperand) -> bool {
        matches!(operand, MirOperand::Place(place) if self.is_packed_byte_list_place(place))
    }

    /// Construct a fresh packed byte list (empty or literal elements) into `destination`.
    pub(in crate::lower) fn construct_packed_byte_list(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
    ) -> super::Lowered<()> {
        use super::{Decline, InstBuilder, Rep, abi};
        let element = self.element_type(aggregate.ty)?;
        let MirAggregateFields::Ordered(items) = &aggregate.fields else {
            return Err(Decline::new("packed byte list fields"));
        };
        let list = self
            .call_runtime(&abi::PACKED_BYTE_LIST_NEW, &[])?
            .ok_or_else(|| Decline::new("packed byte list new result"))?;
        for item in items {
            let MirAggregateItem::Operand(operand) = item else {
                return Err(Decline::new("packed byte list spread"));
            };
            let (value, _) = self.element_operand(operand, element)?;
            let byte = self
                .builder
                .ins()
                .ireduce(cranelift_codegen::ir::types::I8, value);
            self.inline_packed_byte_list_push(list, byte)?;
        }
        let (variable, slot_rep) = self.place_slot(destination)?;
        if slot_rep != Rep::List {
            return Err(Decline::new("packed byte list destination representation"));
        }
        self.builder.def_var(variable, list);
        Ok(())
    }

    /// Lower closed-set collection operations (`Append`, `Length`, scalar `Index`) on a packed local.
    pub(in crate::lower) fn collection_packed_byte_list(
        &mut self,
        destination: Option<&MirPlace>,
        op: MirCollectionOp,
        args: &[MirOperand],
        receiver: &MirOperand,
    ) -> super::Lowered<()> {
        use super::{Decline, InstBuilder, MemFlagsData, Rep, types};
        let (handle, _) = self.scalar(receiver)?;
        match op {
            MirCollectionOp::Append => {
                let [_, item] = args else {
                    return Err(Decline::new("packed byte list append arity"));
                };
                if destination.is_some() {
                    return Err(Decline::new("packed byte list append destination"));
                }
                let element = self.element_type(self.operand_type(receiver)?)?;
                let (value, _) = self.element_operand(item, element)?;
                let byte = self.builder.ins().ireduce(types::I8, value);
                self.inline_packed_byte_list_push(handle, byte)
            }
            MirCollectionOp::Length => {
                let len = self.builder.ins().load(
                    types::I64,
                    MemFlagsData::new(),
                    handle,
                    PACKED_LEN_OFFSET,
                );
                self.finish_collection(destination, (Some(len), Rep::Int))
            }
            MirCollectionOp::Index => {
                let [_, index] = args else {
                    return Err(Decline::new("packed byte list index arity"));
                };
                let (index_val, index_rep) = self.scalar(index)?;
                if index_rep == Rep::Tuple {
                    return Err(Decline::new("packed byte list range index"));
                }
                let index = self.integer_index_for_operand(index, index_val, index_rep)?;
                let Some(destination) = destination else {
                    return Err(Decline::new("packed byte list index without destination"));
                };
                let byte = self.inline_packed_byte_list_get(handle, index)?;
                self.finish_collection(Some(destination), (Some(byte), Rep::Bits(BitsWidth::B8)))
            }
            other => Err(Decline::new(format!(
                "unsupported packed byte list operation {other:?}"
            ))),
        }
    }

    /// Lower a scalar `[Index]` or `[ProvenIndex]` read on a packed local, zero-extending `u8 -> i64`.
    pub(in crate::lower) fn read_packed_byte_list_place(
        &mut self,
        place: &MirPlace,
        handle: cranelift_codegen::ir::Value,
    ) -> super::Lowered<(cranelift_codegen::ir::Value, super::Rep)> {
        use super::{Decline, Rep};
        let [projection] = place.projections.as_slice() else {
            return Err(Decline::new("packed byte list projection shape"));
        };
        let (index, proven) = match projection {
            MirProjection::Index(index) => (index, false),
            MirProjection::ProvenIndex(index) => (index, true),
            _ => return Err(Decline::new("packed byte list projection kind")),
        };
        let (index_val, index_rep) = self.scalar(index)?;
        if index_rep == Rep::Tuple {
            return Err(Decline::new("packed byte list range projection"));
        }
        let index = self.integer_index_for_operand(index, index_val, index_rep)?;
        let byte = if proven {
            self.inline_packed_byte_list_get_unchecked(handle, index)
        } else {
            self.inline_packed_byte_list_get(handle, index)?
        };
        Ok((byte, Rep::Bits(BitsWidth::B8)))
    }

    /// Push one `i8` byte inline when `length < capacity`; call runtime only on cold growth.
    fn inline_packed_byte_list_push(
        &mut self,
        list: cranelift_codegen::ir::Value,
        byte: cranelift_codegen::ir::Value,
    ) -> super::Lowered<()> {
        use super::{InstBuilder, IntCC, MemFlagsData, abi, types};
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, PACKED_LEN_OFFSET);
        let cap = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, PACKED_CAP_OFFSET);
        let has_room = self.builder.ins().icmp(IntCC::UnsignedLessThan, len, cap);

        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder.ins().brif(has_room, fast, &[], slow, &[]);

        self.builder.switch_to_block(fast);
        let items =
            self.builder
                .ins()
                .load(types::I64, MemFlagsData::new(), list, PACKED_ITEMS_OFFSET);
        let addr = self.builder.ins().iadd(items, len);
        self.builder.ins().store(MemFlagsData::new(), byte, addr, 0);
        let next = self.builder.ins().iadd_imm_s(len, 1);
        self.builder
            .ins()
            .store(MemFlagsData::new(), next, list, PACKED_LEN_OFFSET);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(slow);
        self.call_runtime(&abi::PACKED_BYTE_LIST_PUSH, &[list, byte])?;
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        Ok(())
    }

    /// Load one byte zero-extended to `i64`, branching to the cold runtime trap helper on OOB.
    fn inline_packed_byte_list_get(
        &mut self,
        list: cranelift_codegen::ir::Value,
        index: cranelift_codegen::ir::Value,
    ) -> super::Lowered<cranelift_codegen::ir::Value> {
        use super::{BlockArg, Decline, InstBuilder, IntCC, MemFlagsData, abi, types};
        let len = self
            .builder
            .ins()
            .load(types::I64, MemFlagsData::new(), list, PACKED_LEN_OFFSET);
        let in_bounds = self.builder.ins().icmp(IntCC::UnsignedLessThan, index, len);

        let hit = self.builder.create_block();
        let miss = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(miss);
        self.builder.append_block_param(done, types::I64);
        self.builder.ins().brif(in_bounds, hit, &[], miss, &[]);

        self.builder.switch_to_block(hit);
        let byte = self.inline_packed_byte_list_get_unchecked(list, index);
        self.builder.ins().jump(done, &[BlockArg::Value(byte)]);

        self.builder.switch_to_block(miss);
        let byte = self
            .call_runtime(&abi::PACKED_BYTE_LIST_GET, &[list, index])?
            .ok_or_else(|| Decline::new("packed byte list get result"))?;
        self.builder.ins().jump(done, &[BlockArg::Value(byte)]);

        self.builder.switch_to_block(done);
        Ok(self.builder.block_params(done)[0])
    }

    /// Load one byte zero-extended to `i64` for a MIR-proven in-bounds index.
    fn inline_packed_byte_list_get_unchecked(
        &mut self,
        list: cranelift_codegen::ir::Value,
        index: cranelift_codegen::ir::Value,
    ) -> cranelift_codegen::ir::Value {
        use super::{InstBuilder, MemFlagsData, types};
        let items =
            self.builder
                .ins()
                .load(types::I64, MemFlagsData::new(), list, PACKED_ITEMS_OFFSET);
        let addr = self.builder.ins().iadd(items, index);
        self.builder
            .ins()
            .uload8(types::I64, MemFlagsData::new(), addr, 0)
    }
}

#[cfg(test)]
#[path = "packed_byte_list_test.rs"]
mod packed_byte_list_test;
