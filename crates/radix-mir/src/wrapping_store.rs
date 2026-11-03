//! Read-only analysis of arithmetic feeding whole-cell wrapping stores in MIR.
//!
//! Given one [`MirFunction`] and its matching [`TypeTable`], this module reports which
//! exact-integer arithmetic temporaries an emitter may compute modulo the destination's
//! word width. It produces side facts, not rewritten MIR or emitted code. HIR-to-MIR
//! construction belongs to `radix-mir-lower`; structural and type checks belong to
//! [`crate::validate`]. No layout table or other analysis side table is consumed.
//!
//! Reduction modulo 2^W commutes with addition, subtraction, multiplication, bitwise
//! operations on infinite two's complement, negation, complement, and left shift with an
//! unchanged count. When the chain's only observation is a final plain `wrapping<W>`
//! store, early reduction therefore preserves the stored value. Division, remainder,
//! and right shift need the exact input: reducing their operands first can change the
//! low bits of their results.
//!
//! The analysis deliberately recognizes only a restricted region:
//!
//! - The root is a one-argument store conversion or an operand assignment into a plain
//!   fixed-width wrapping cell. Both require an unprojected destination; ranged and
//!   saturating cells and unbounded wrapping types are not destinations for this analysis.
//! - Every admitted chain edge has one counted read and one write across the entire
//!   function, including unreachable blocks. Its defining assignment must precede its
//!   consumer in the store's block. Cross-block chains and projected reads are refused.
//!   Value-ID operands count as observations of known temp definitions, but the chain
//!   walker follows only direct temps and unprojected temp places, not value-ID edges.
//! - Only exact-integer result types and the reduction-preserving operations above are
//!   claimed. Copies are traversed but not claimed. Other computations are leaves: a
//!   refusal stops that branch, not arithmetic already admitted nearer the store.
//! - A left shift's count is never traversed. It is an exact semantic parameter, not a
//!   ring element: reducing a count of 2^64 + 5 to 5 changes the shift. An emitter must
//!   retain count validation even when it reduces the shifted value.
//!
//! Callers supply coherent MIR declarations and semantic types, function-wide unique
//! assignment value IDs, and terminating alias chains. These assumptions are not checked
//! here; in particular, alias resolution has no cycle detector. The returned IDs and
//! statement indices belong to that function snapshot; rerun the analysis after changing
//! it. Unsupported shapes receive no reduction claim rather than a diagnostic. The pass
//! only allocates in-memory tables and results: it does not mutate the input, access
//! files, or launch processes. An invalid inspected type ID can panic in `TypeTable::get`;
//! this is not an error-recovery or validation entry point.
//!
//! [`wrapping_store_regions`] builds the facts; [`wrapping_reduce_width`] looks up a
//! temporary's claim. Consumers retain their normal arithmetic path for unclaimed
//! temporaries and remain responsible for actual reduction and the final store policy.
//! A claim establishes a stored-value reduction opportunity, not permission to reorder
//! effects, remove runtime checks, or treat an unchanged shift count as a machine-width
//! masked count. The analysis does not choose a backend carrier or rewrite copies.

use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBinOp, MirBlock, MirBlockId, MirCallee,
    MirFunction, MirIntrinsic, MirOperand, MirOptionChainLink, MirOptionOp, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirTerminatorKind,
    MirUnOp, MirValue, MirValueId, MirValueKind, local_ty,
};
use handroll::{FxHashMap, FxHashSet};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

/// Arithmetic reduction facts rooted at one explicit whole-cell wrapping store.
///
/// Results from [`wrapping_store_regions`] contain at least one arithmetic temporary.
/// All IDs refer to the analyzed function, and all statement indices refer to its
/// unchanged block contents. This is a data record, not a MIR validation token; a
/// caller constructing or modifying one must preserve the analysis invariants. In
/// particular, `width` must be a fixed integer width and `temps` must contain only
/// admitted arithmetic definitions, not the root store's destination or transparent
/// copies. Deriving or cloning this record does not validate its contents.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrappingStoreRegion {
    /// Function-local block ID holding the store and every accepted chain definition;
    /// this is not an index into the function's block vector.
    pub block: MirBlockId,
    /// Zero-based index of the store in the identified block's statement vector,
    /// excluding its terminator.
    pub statement: usize,
    /// Recognition form of the root statement, not the source-level store position.
    pub site: WrappingStoreSite,
    /// Fixed signed or unsigned integer width of the wrapping destination. Its
    /// bit count `W` defines the modulus 2^W; signedness retains the cell's policy
    /// interpretation rather than changing which arithmetic operations are admitted.
    pub width: NumericWidth,
    /// Function-local arithmetic temporary IDs, without duplicates, in backward
    /// depth-first walk order: consumer before its inputs, left input before right.
    /// Copies may connect members but are not listed, so this is neither a complete
    /// list of traversed temporaries nor a forward evaluation schedule. Every member
    /// is defined before its sole consumer in [`Self::block`].
    ///
    /// Excludes shift-count-only inputs and value-ID-only edges, even when those
    /// operands identify temporaries elsewhere in the same block.
    pub temps: Vec<MirTempId>,
}

/// The recognized MIR form of a wrapping store that roots a reduction region.
///
/// These distinguish statement shapes only; the analysis does not perform either
/// store or validate its source-language legality.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrappingStoreSite {
    /// A runtime call to [`MirIntrinsic::Convert`] with a present `store` site,
    /// exactly one argument, a plain fixed-width wrapping target type, and a present
    /// unprojected destination. The store site's source position (declaration,
    /// assignment, argument, return, field, or element) does not affect recognition;
    /// the conversion's target type determines the reduction width.
    Conversion,
    /// An assignment whose value is a single operand and whose unprojected local
    /// or temporary destination has a declared plain fixed-width wrapping type.
    /// Arithmetic written directly in the assignment is not this form: it must
    /// arrive through the operand's earlier temporary definition.
    SlotAssign,
}

/// Find nonempty arithmetic reduction regions for the function's wrapping stores.
///
/// Regions follow `function.blocks` vector order, then increasing statement index;
/// block IDs need not be sorted. Each claimed temporary belongs to at most one region
/// because every traversed edge must be its temporary's only counted read. Stores
/// without admitted arithmetic, including constants and copy-only chains, are omitted.
/// An empty result means no reduction was established, not that no wrapping store exists.
/// A refused intermediate stops only its own branch; consumers nearer the store may
/// still be claimed.
///
/// The caller must supply well-formed MIR and its own semantic type table, including
/// valid numeric-family/width combinations and terminating alias chains. Assignment
/// value IDs must be unique across the function: the internal value-to-temp map is
/// function-wide even though MIR value operands are usable only within their block.
/// These requirements are not validated here. A missing destination declaration
/// prevents plain-slot recognition; conversion recognition instead trusts `target_ty`.
/// Chain membership checks the defining value's result type rather than rechecking
/// its operands or its destination declaration against that type.
///
/// Read/write counts are syntactic and conservative: they include unreachable code,
/// conversion recovery/default operands, projected accesses, and `TryCall` edge writes.
/// No feasibility or cross-block dataflow analysis permits sharing a temporary between
/// regions. Value-ID reads can disqualify a temp, but value-ID edges are never followed
/// to admit arithmetic; such a store can legitimately yield no region.
///
/// This only reads the function and types, produces no diagnostics, and does no I/O.
/// Results must be discarded after changing the function's statements or type facts.
///
/// # Panics
///
/// Panics in `TypeTable::get` if an inspected semantic type ID, including one reached
/// through an alias, is out of bounds for `types`.
#[must_use]
pub fn wrapping_store_regions(
    function: &MirFunction,
    types: &TypeTable,
) -> Vec<WrappingStoreRegion> {
    let uses = TempUses::collect(function);
    let mut regions = Vec::new();
    for block in &function.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let Some((site, width, root)) = store_site(function, types, statement) else {
                continue;
            };
            let temps = walk_chain(types, &uses, block, index, root);
            if temps.is_empty() {
                continue;
            }
            regions.push(WrappingStoreRegion {
                block: block.id,
                statement: index,
                site,
                width,
                temps,
            });
        }
    }
    regions
}

/// Look up the destination width claimed for a temporary in precomputed regions.
///
/// Use regions from [`wrapping_store_regions`] for the same unchanged function as
/// `temp`; IDs alone do not carry function identity. `None` means no region lists the
/// temporary, including for an empty slice, and gives no permission to reduce it.
///
/// Generated claims are disjoint. For caller-constructed or modified records with
/// overlapping claims, this returns the first matching region's width without checking
/// agreement. The lookup scans regions and their member vectors; it neither reanalyzes
/// MIR nor mutates the records. An empty member vector in a caller-supplied record
/// contributes no match, even though the analysis never emits such a record.
#[must_use]
pub fn wrapping_reduce_width(
    regions: &[WrappingStoreRegion],
    temp: MirTempId,
) -> Option<NumericWidth> {
    regions
        .iter()
        .find(|region| region.temps.contains(&temp))
        .map(|region| region.width)
}

/// Recognize a store root and borrow its incoming operand without following its uses.
///
/// Returns the recognition form and destination width with that operand. `None` means
/// the statement is not an admitted store shape or its destination type is unsuitable;
/// ordinary calls and constructors are not analyzed as implicit stores here.
fn store_site<'a>(
    function: &MirFunction,
    types: &TypeTable,
    statement: &'a MirStatement,
) -> Option<(WrappingStoreSite, NumericWidth, &'a MirOperand)> {
    match &statement.kind {
        MirStatementKind::RuntimeCall { destination, call } => {
            conversion_store_site(types, destination.as_ref(), call)
        }
        MirStatementKind::Assign { place, value } => {
            assign_store_site(function, types, place, value)
        }
        MirStatementKind::Call { .. } | MirStatementKind::Construct { .. } => None,
    }
}

/// Recognize a store conversion using its target semantic type, not a destination lookup.
///
/// Requires `Convert`, a present `store` marker, one argument, a plain modular word
/// target, and an unprojected destination. Any failed condition returns `None`; the
/// returned root borrows the call's argument. Flavor, source store position, and the
/// destination's declared type are not checked here and must already be coherent MIR.
fn conversion_store_site<'a>(
    types: &TypeTable,
    destination: Option<&'a MirPlace>,
    call: &'a MirRuntimeCall,
) -> Option<(WrappingStoreSite, NumericWidth, &'a MirOperand)> {
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        return None;
    };
    // The marker distinguishes destination-policy stores from explicit conversions
    // and proven-fit casts, which are not roots for this analysis.
    conversion.store.as_ref()?;
    let width = modular_word_width(types, conversion.target_ty.semantic_id())?;
    let [value] = call.args.as_slice() else {
        return None;
    };
    // A field or element write is outside the whole-cell proof, even when the
    // conversion's target is a word. A discarded result has no landing at all.
    match destination {
        Some(place) if place.projections.is_empty() => {}
        _ => return None,
    }
    Some((WrappingStoreSite::Conversion, width, value))
}

/// Recognize a whole-slot operand assignment from the destination's declared type.
///
/// Local lookup includes parameters before declared locals; temporary lookup uses
/// `function.temps`. Projections, missing declarations, non-word destinations, or a
/// value that computes rather than forwards an operand return `None`. The successful
/// root borrows the assignment value, leaving chain traversal to `walk_chain`.
fn assign_store_site<'a>(
    function: &MirFunction,
    types: &TypeTable,
    place: &MirPlace,
    value: &'a MirValue,
) -> Option<(WrappingStoreSite, NumericWidth, &'a MirOperand)> {
    if !place.projections.is_empty() {
        return None;
    }
    let width = match place.base {
        MirPlaceBase::Local(local) => {
            modular_word_width(types, local_ty::local_ty(function, local)?.semantic_id())?
        }
        MirPlaceBase::Temp(temp) => {
            modular_word_width(types, function.temp_ty(temp)?.semantic_id())?
        }
    };
    let MirValueKind::Operand(operand) = &value.kind else {
        return None;
    };
    Some((WrappingStoreSite::SlotAssign, width, operand))
}

/// Walk backward from a store operand, returning only reducible arithmetic definitions.
///
/// `store_index` identifies the root's consumer in `block`, and `uses` must describe the
/// same unchanged function. Each pending edge carries its immediate consumer's index,
/// not just the store's index, so every definition must precede the use it actually
/// supplies. An explicit stack gives consumer-first, left-before-right depth-first
/// order without recursive calls. The visited set prevents duplicate processing.
///
/// Read/write, ordering, type, and operation refusals stop only the affected branch.
/// Copies undergo the same checks but contribute no member; left shifts never enqueue
/// their count. An empty vector means the walk found no reducible arithmetic.
fn walk_chain(
    types: &TypeTable,
    uses: &TempUses,
    block: &MirBlock,
    store_index: usize,
    root: &MirOperand,
) -> Vec<MirTempId> {
    let mut claimed = Vec::new();
    let mut visited = FxHashSet::default();
    // Keep the immediate consumer with each edge: being before the final store
    // alone would not establish definition-before-use inside the chain.
    let mut pending: Vec<(&MirOperand, usize)> = vec![(root, store_index)];
    while let Some((operand, consumer)) = pending.pop() {
        let Some(temp) = chain_temp(operand) else {
            continue;
        };
        if !visited.insert(temp) {
            continue;
        }
        // Multiple consumers or a redefinition: the temporary's value is
        // observed or replaced elsewhere, so this analysis cannot justify reduction.
        if uses.read_count(temp) != 1 || uses.write_count(temp) != 1 {
            continue;
        }
        // Unsupported control flow: the definition must be this block's,
        // before the reading statement.
        let Some((def_block, def_index)) = uses.definition(temp) else {
            continue;
        };
        if def_block != block.id || def_index >= consumer {
            continue;
        }
        let Some(MirStatementKind::Assign { value, .. }) = block
            .statements
            .get(def_index)
            .map(|statement| &statement.kind)
        else {
            continue;
        };
        // Only exact-integer result types are covered by the ring proof. Policy,
        // raw-bits, decimal, and float result types require their normal semantics.
        if !is_exact_integer_ty(types, value.ty.semantic_id()) {
            continue;
        }
        match &value.kind {
            MirValueKind::Binary { op, lhs, rhs } if bin_op_reduces(*op) => {
                claimed.push(temp);
                // A shift count is not a ring element; reducing it would change
                // the operation rather than just its result's representation.
                if !matches!(op, MirBinOp::Shl) {
                    pending.push((rhs, def_index));
                }
                pending.push((lhs, def_index));
            }
            MirValueKind::Unary { op, operand } if un_op_reduces(*op) => {
                claimed.push(temp);
                pending.push((operand, def_index));
            }
            // A pure copy is transparent: nothing is reduced at the copy,
            // and the copied operand may still join the chain.
            MirValueKind::Operand(inner) => pending.push((inner, def_index)),
            // Not reducible arithmetic (a floor division or shift, a
            // comparison, a construct or call result): terminal leaf.
            MirValueKind::Binary { .. }
            | MirValueKind::Unary { .. }
            | MirValueKind::Closure(_)
            | MirValueKind::Option(_)
            | MirValueKind::TensorExtent { .. } => {}
        }
    }
    claimed
}

/// Extract a chain edge only from a direct temp or an unprojected temp place.
///
/// Constants and locals are leaves; projected reads lack a whole-temp edge. Value-ID
/// operands also return `None`: they contribute observations to `TempUses`, but this
/// walk does not follow them to claim a defining temporary.
fn chain_temp(operand: &MirOperand) -> Option<MirTempId> {
    match operand {
        MirOperand::Temp(temp) => Some(*temp),
        MirOperand::Place(place) => match place.base {
            MirPlaceBase::Temp(temp) if place.projections.is_empty() => Some(temp),
            _ => None,
        },
        MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

/// Resolve aliases to a plain modular word with a fixed signed or unsigned width.
///
/// `None` excludes ranged cells (their offset modulus need not be 2^W), saturating
/// cells (clamping is not ring reduction), `wrapping<inf>` (no fixed width), and all
/// other types. Alias chains must terminate, and every visited ID must be in `types`.
fn modular_word_width(types: &TypeTable, ty: TypeId) -> Option<NumericWidth> {
    let mut ty = ty;
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::ModularWord(width) => {
                return (width.is_signed_int() || width.is_unsigned_int()).then_some(*width);
            }
            _ => return None,
        }
    }
}

/// Test whether a defining value has the exact integer family after following aliases.
///
/// Bare `Numerus` and non-decimal `SizedNumeric(Numerus, width)` are accepted, including
/// `Inf`. Valid family/width combinations are a caller obligation, not rechecked here.
/// Word-policy, ranged, raw-bits, decimal, and float types are leaves even if their
/// carriers are integers. As in `modular_word_width`, aliases must terminate.
fn is_exact_integer_ty(types: &TypeTable, ty: TypeId) -> bool {
    let mut ty = ty;
    loop {
        match types.get(ty) {
            Type::Alias(_, inner) => ty = *inner,
            Type::Primitive(Primitive::Numerus) => return true,
            Type::SizedNumeric(Primitive::Numerus, width) => return !width.is_decimal(),
            _ => return false,
        }
    }
}

/// Whether a binary operation preserves the low `W` bits under reduction modulo 2^W.
///
/// Addition, subtraction, and multiplication are ring operations; bitwise operations
/// depend only on the low bits of the infinite two's-complement representation. Left
/// shift multiplies by a power of two only while its count stays exact and unchanged.
/// Floor division, remainder, and right shift can expose information from higher bits,
/// so their inputs cannot be reduced by this rule. Comparisons and boolean connectives
/// do not produce an integer ring result.
fn bin_op_reduces(op: MirBinOp) -> bool {
    matches!(
        op,
        MirBinOp::Add
            | MirBinOp::Sub
            | MirBinOp::Mul
            | MirBinOp::BitAnd
            | MirBinOp::BitOr
            | MirBinOp::BitXor
            | MirBinOp::Shl
    )
}

/// Whether a unary operation preserves reduction modulo 2^W.
///
/// Negation and bitwise complement (`-x - 1`) are ring expressions. Other operations
/// are not admitted, regardless of their operand type; the caller separately checks
/// that the defining value has an exact-integer result type.
fn un_op_reduces(op: MirUnOp) -> bool {
    matches!(op, MirUnOp::Neg | MirUnOp::BitNot)
}

/// Conservative syntactic temp-use counts, first definitions, and value-ID aliases.
///
/// Counts cover all blocks rather than feasible execution paths; only a count of one
/// can admit an edge. Shared read-analysis predicates answer presence, not the read and
/// write multiplicity or value-ID aliasing needed for this proof. Even syntactic read
/// counts can be overestimates: statement destination indices are visited in both the
/// destination-write pass and the statement-read pass.
struct TempUses {
    /// Counted operand observations, including aliases and projection indices;
    /// absent entries mean zero, not an unperformed scan.
    reads: FxHashMap<MirTempId, u32>,
    /// Destination occurrences, including projected writes and `TryCall` edges;
    /// absent entries mean zero.
    writes: FxHashMap<MirTempId, u32>,
    /// First unprojected assignment's block ID and zero-based statement index.
    /// Other write forms affect `writes` but cannot define a traversable edge.
    defs: FxHashMap<MirTempId, (MirBlockId, usize)>,
    /// Assignment value ID to its unprojected destination temp. This map assumes
    /// assignment value IDs are unique across the function, not merely per block.
    value_temp: FxHashMap<MirValueId, MirTempId>,
}

impl TempUses {
    /// Collect definitions and writes before the separate statement-read pass.
    ///
    /// Statement value-ID operands resolve through the completed `value_temp` map.
    /// Terminator reads are counted as each block finishes: valid MIR only refers to
    /// value IDs already defined in that block, so their aliases are available then.
    /// This relies on function-wide value-ID uniqueness; no block scope is kept here.
    /// Using the generic visitor alone would not supply definition locations, write
    /// context for places, or the value-ID-to-temp aliases required by the chain walk.
    fn collect(function: &MirFunction) -> Self {
        let mut uses = Self {
            reads: FxHashMap::default(),
            writes: FxHashMap::default(),
            defs: FxHashMap::default(),
            value_temp: FxHashMap::default(),
        };
        for block in &function.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                uses.count_destination_writes(statement);
                uses.record_definition(block.id, index, statement);
            }
            uses.count_terminator_writes(&block.terminator.kind);
            uses.count_terminator_reads(&block.terminator.kind);
        }
        for block in &function.blocks {
            for statement in &block.statements {
                uses.count_statement_reads(statement);
            }
        }
        uses
    }

    /// Reads of `temp` across the whole function, the chain edge included;
    /// one read means the edge is the temp's only observation.
    fn read_count(&self, temp: MirTempId) -> u32 {
        self.reads.get(&temp).copied().unwrap_or(0)
    }

    /// Writes of `temp`, counting statement destinations and `TryCall` edge
    /// writes alike; one write means single definition.
    fn write_count(&self, temp: MirTempId) -> u32 {
        self.writes.get(&temp).copied().unwrap_or(0)
    }

    /// The block and zero-based statement index of `temp`'s first unprojected
    /// assignment. `None` means no such definition exists; calls, constructors,
    /// projected assignments, and edge writes do not supply a chain definition.
    fn definition(&self, temp: MirTempId) -> Option<(MirBlockId, usize)> {
        self.defs.get(&temp).copied()
    }

    /// Record the first unprojected value definition of each temp and the
    /// value ids those statements define. A temp with a second write is
    /// refused later by the write count, so the first definition suffices.
    fn record_definition(&mut self, block: MirBlockId, index: usize, statement: &MirStatement) {
        let MirStatementKind::Assign { place, value } = &statement.kind else {
            return;
        };
        if let MirPlaceBase::Temp(temp) = place.base
            && place.projections.is_empty()
        {
            self.defs.entry(temp).or_insert((block, index));
            self.value_temp.insert(value.id, temp);
        }
    }

    /// Count statement destination writes, even through projections, so a partial
    /// mutation cannot appear to be a single whole-temp definition. Destination
    /// indices also contribute reads here; the statement-read pass revisits them.
    fn count_destination_writes(&mut self, statement: &MirStatement) {
        let destination = match &statement.kind {
            MirStatementKind::Assign { place, .. }
            | MirStatementKind::Construct {
                destination: place, ..
            } => Some(place),
            MirStatementKind::RuntimeCall { destination, .. }
            | MirStatementKind::Call { destination, .. } => destination.as_ref(),
        };
        if let Some(place) = destination {
            if let MirPlaceBase::Temp(temp) = place.base {
                *self.writes.entry(temp).or_insert(0) += 1;
            }
            self.count_place_index_reads(place);
        }
    }

    /// The read side of the walk: every operand position a statement can
    /// carry is an observation, so a missed form here would silently let a
    /// twice-observed temporary reduce. Destinations contribute only their
    /// index-projection reads; the base slot is a write, counted above.
    fn count_statement_reads(&mut self, statement: &MirStatement) {
        match &statement.kind {
            MirStatementKind::Assign { place, value } => {
                self.count_place_index_reads(place);
                self.count_value_reads(value);
            }
            MirStatementKind::Call {
                destination,
                callee,
                args,
            } => {
                if let Some(place) = destination {
                    self.count_place_index_reads(place);
                }
                self.count_callee_reads(callee);
                for arg in args {
                    self.count_operand_reads(arg);
                }
            }
            MirStatementKind::RuntimeCall { destination, call } => {
                if let Some(place) = destination {
                    self.count_place_index_reads(place);
                }
                self.count_runtime_call_reads(call);
            }
            MirStatementKind::Construct {
                destination,
                aggregate,
            } => {
                self.count_place_index_reads(destination);
                self.count_aggregate_reads(aggregate);
            }
        }
    }

    /// Include edge destinations in the write count even though they are not statements.
    /// Projected edge writes still invalidate a temp's single-definition proof; index
    /// operands are handled by `count_terminator_reads` instead.
    fn count_terminator_writes(&mut self, terminator: &MirTerminatorKind) {
        // A `TryCall` can redefine a temp on a CFG edge without any statement
        // destination naming that write, so statement-only counts are insufficient.
        let MirTerminatorKind::TryCall {
            destination,
            error_place,
            ..
        } = terminator
        else {
            return;
        };
        for place in destination.iter().chain([error_place]) {
            if let MirPlaceBase::Temp(temp) = place.base {
                *self.writes.entry(temp).or_insert(0) += 1;
            }
        }
    }

    /// Every operand a terminator carries is an observation outside the
    /// statement stream: a returned, branched-on, switched-on or tried-call
    /// operand that also feeds a store would be a second read of its temp.
    fn count_terminator_reads(&mut self, terminator: &MirTerminatorKind) {
        match terminator {
            MirTerminatorKind::Return(Some(operand))
            | MirTerminatorKind::ReturnError(operand)
            | MirTerminatorKind::Branch {
                condition: operand, ..
            }
            | MirTerminatorKind::Switch { value: operand, .. } => {
                self.count_operand_reads(operand);
            }
            MirTerminatorKind::TryCall {
                destination,
                callee,
                args,
                error_place,
                ..
            } => {
                if let Some(place) = destination {
                    self.count_place_index_reads(place);
                }
                self.count_place_index_reads(error_place);
                self.count_callee_reads(callee);
                for arg in args {
                    self.count_operand_reads(arg);
                }
            }
            MirTerminatorKind::Return(None)
            | MirTerminatorKind::ReturnThread
            | MirTerminatorKind::Goto(_)
            | MirTerminatorKind::Unreachable => {}
        }
    }

    /// Count arguments and the conversion's embedded recovery and struct-default inputs.
    /// Such optional inputs are possible observations even if a particular execution
    /// never selects them; the chain proof does not analyze conversion control flow.
    fn count_runtime_call_reads(&mut self, call: &MirRuntimeCall) {
        for arg in &call.args {
            self.count_operand_reads(arg);
        }
        if let MirIntrinsic::Convert(conversion) = &call.intrinsic {
            if let Some(recovery) = &conversion.recovery {
                self.count_operand_reads(recovery);
            }
            for defaults in &conversion.struct_defaults {
                for field in &defaults.fields {
                    self.count_operand_reads(&field.value);
                }
            }
        }
    }

    /// Count direct reads, projected-place reads, and known value-ID aliases uniformly.
    /// An unmapped value ID contributes nothing. A valid assignment result stored in a
    /// local, for example, has no entry in the temp-only alias map. This does not prove
    /// an unknown ID valid: unresolved IDs remain for MIR validation to reject.
    fn count_operand_reads(&mut self, operand: &MirOperand) {
        match operand {
            MirOperand::Temp(temp) => {
                *self.reads.entry(*temp).or_insert(0) += 1;
            }
            MirOperand::Place(place) => {
                if let MirPlaceBase::Temp(temp) = place.base {
                    *self.reads.entry(temp).or_insert(0) += 1;
                }
                self.count_place_index_reads(place);
            }
            // Reading a statement result by value ID is another observation of
            // its destination temp, even without a direct temp operand.
            MirOperand::Value(value) => {
                if let Some(temp) = self.value_temp.get(value).copied() {
                    *self.reads.entry(temp).or_insert(0) += 1;
                }
            }
            MirOperand::Constant(_) => {}
        }
    }

    /// An `Index` or `ProvenIndex` projection reads its operand, in operand
    /// positions and in destination places alike (the destination's base
    /// slot stays a write).
    fn count_place_index_reads(&mut self, place: &MirPlace) {
        for projection in &place.projections {
            if let MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) = projection
            {
                self.count_operand_reads(operand);
            }
        }
    }

    /// Count inputs of computations the chain walker may refuse as well as those it
    /// admits. Otherwise a temp observed by an option, closure, or extent computation
    /// could incorrectly appear private to a separate reducible chain.
    fn count_value_reads(&mut self, value: &MirValue) {
        match &value.kind {
            MirValueKind::Operand(operand)
            | MirValueKind::Unary { operand, .. }
            | MirValueKind::TensorExtent {
                tensor: operand, ..
            } => self.count_operand_reads(operand),
            MirValueKind::Closure(closure) => self.count_operand_reads(&closure.environment),
            MirValueKind::Binary { lhs, rhs, .. } => {
                self.count_operand_reads(lhs);
                self.count_operand_reads(rhs);
            }
            MirValueKind::Option(op) => self.count_option_reads(op),
        }
    }

    /// Treat all syntactic option inputs as possible observations, including both
    /// coalesce alternatives. No path or laziness proof permits excluding an input.
    fn count_option_reads(&mut self, op: &MirOptionOp) {
        match op {
            MirOptionOp::None => {}
            MirOptionOp::Some(operand)
            | MirOptionOp::IsNil(operand)
            | MirOptionOp::IsNotNil(operand)
            | MirOptionOp::Unwrap { value: operand, .. } => self.count_operand_reads(operand),
            MirOptionOp::Coalesce { value, fallback } => {
                self.count_operand_reads(value);
                self.count_operand_reads(fallback);
            }
            MirOptionOp::Chain { base, link } => {
                self.count_operand_reads(base);
                self.count_chain_link_reads(link);
            }
        }
    }

    /// Account for index and call inputs nested in an option chain. Field selectors
    /// carry metadata only; a call can also read a closure or value callee.
    fn count_chain_link_reads(&mut self, link: &MirOptionChainLink) {
        match link {
            MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => {}
            MirOptionChainLink::Index(index) => self.count_operand_reads(index),
            MirOptionChainLink::Call { callee, args } => {
                self.count_callee_reads(callee);
                for arg in args {
                    self.count_operand_reads(arg);
                }
            }
        }
    }

    /// Count a closure's captured environment or a value callee's operand as a read.
    /// Direct function and definition callees carry identity only, not temp operands.
    fn count_callee_reads(&mut self, callee: &MirCallee) {
        match callee {
            MirCallee::Function(_) | MirCallee::Definition { .. } => {}
            MirCallee::Closure(closure) => self.count_operand_reads(&closure.environment),
            MirCallee::Value(operand) => self.count_operand_reads(operand),
        }
    }

    /// Aggregate fields read their operands; a keyed aggregate reads its
    /// keys as well (a key is evaluated, so it observes its operand).
    fn count_aggregate_reads(&mut self, aggregate: &MirAggregate) {
        match &aggregate.fields {
            MirAggregateFields::Ordered(items) => {
                for item in items {
                    let (MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand)) =
                        item;
                    self.count_operand_reads(operand);
                }
            }
            MirAggregateFields::Named(fields) => {
                for field in fields {
                    self.count_operand_reads(&field.value);
                }
            }
            MirAggregateFields::Keyed(fields) => {
                for field in fields {
                    self.count_operand_reads(&field.key);
                    self.count_operand_reads(&field.value);
                }
            }
        }
    }
}
